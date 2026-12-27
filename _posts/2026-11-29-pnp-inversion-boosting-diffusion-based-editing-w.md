---
title: "PnP Inversion: Boosting Diffusion-based Editing with 3 Lines of Code"
seo_title: "PnP Inversion 논문 리뷰: 코드 세 줄로 개선하는 확산 편집"
date: 2026-11-29 04:07:42 +0900
permalink: /posts/pnp-inversion-boosting-diffusion-based-editing-w/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-editing, ddim, inversion]
description: "PnP Inversion은 DDIM 역변환으로 저장한 잠재 경로를 기준으로 이미지 편집 중 원본 분기를 보정한다. PIE-Bench에서 네 편집기의 구조·배경 보존과 프롬프트 반영을 비교한다."
related: [ddim, null-text-inversion]
paper:
  authors: "Xuan Ju, Ailing Zeng, Yuxuan Bian, Shaoteng Liu, Qiang Xu"
  venue: "ICLR 2024"
  presentation: "Poster"
  institutions: ["The Chinese University of Hong Kong", "International Digital Economy Academy"]
  code: "https://github.com/cure-lab/PnPInversion"
---

## DDIM 역변환과 샘플링의 한 스텝 오차

프롬프트로 이미지를 편집할 때 원본을 재구성하는 분기와 목표 프롬프트로 편집하는 분기는 같은 잡음 잠재 상태에서 출발한다. Prompt-to-Prompt(P2P)는 교차 어텐션을 제어해 두 분기 사이의 정보를 전달한다. 원본 분기의 경로가 이미지의 배치나 형태를 충분히 담아내지 못하면 목표 분기가 참조하는 정보도 달라진다. PnP Inversion은 [DDIM](/posts/ddim/) 역변환으로 원본의 잠재 경로를 구하고, 편집 중 각 스텝에서 그 경로와의 차이를 원본 분기에 적용한다.

$z_0$를 원본 잠재 상태, $z_t$를 $t$번째 잡음 잠재 상태, $T$를 전체 스텝 수로 둔다. 원문의 식 (1)은 $t=1,\ldots,T$에서 계수 $\alpha_t$로 원본과 가우시안 잡음 $\epsilon$의 혼합 비율을 정한다.

$$
z_t=\sqrt{\alpha_t}z_0+\sqrt{1-\alpha_t}\epsilon.
$$

잡음 제거기 $\epsilon_\theta$는 주어진 상태와 시점에서 잡음을 예측한다. $0<\alpha_t\leq 1$인 시점에서 $u_t=z_t/\sqrt{\alpha_t}$, $r_t=\sqrt{1/\alpha_t-1}$로 두면 식 (1)은 $u_t=z_0+r_t\epsilon$이 된다. 이 좌표에서 원문의 결정론적 DDIM 샘플링 식 (3)과 역변환 식 (4)를 정리하면 다음과 같다. 역변환 상태에는 $u_t^I=z_t^I/\sqrt{\alpha_t}$를 사용한다.

$$
\begin{aligned}
u_{t-1} &= u_t+(r_{t-1}-r_t)\epsilon_\theta(z_t,t),\\
u_t^I &= u_{t-1}^I+(r_t-r_{t-1})\epsilon_\theta(z_{t-1}^I,t-1).
\end{aligned}
$$

역변환으로 계산한 $z_t^I$를 샘플링에 넣어 돌아온 상태를 $u'_{t-1}$이라 두면, 두 식을 합성해 한 스텝의 왕복 오차를 구할 수 있다.

$$
u'_{t-1}-u_{t-1}^I
=
(r_t-r_{t-1})
\bigl[\epsilon_\theta(z_{t-1}^I,t-1)-\epsilon_\theta(z_t^I,t)\bigr].
$$

두 단계가 같은 잡음을 예측하면 부호가 반대인 증분이 상쇄된다. 실제로는 서로 다른 잠재 상태와 시점에서 잡음을 예측하므로 유한 스텝에서 오차가 남을 수 있다. 논문의 그림 2는 실제로 계산한 근사 역변환 경로를 $z_t^{Ip}$로 표기한다.

텍스트 조건을 넣는 분류기 없는 가이던스(classifier-free guidance, CFG)는 조건부 예측과 무조건부 예측을 결합한다. 원문의 식 (5)에서 $C$는 프롬프트 임베딩, $\oslash$는 빈 프롬프트 임베딩, $w$는 가이던스 스케일이다.

$$
\epsilon_\theta(z_t,t,C,\oslash)
=w\,\epsilon_\theta(z_t,t,C)+(1-w)\,\epsilon_\theta(z_t,t,\oslash).
$$

$w=1$이면 조건부 예측만 남는다. Negative-Prompt Inversion은 빈 조건 자리에 원본 프롬프트 임베딩을 넣는다. 두 조건이 같은 원본 분기에서는 가중치의 합이 $1$이므로 혼합 결과가 원본 조건부 예측과 같다.

[Null-Text Inversion](/posts/null-text-inversion/)은 식 (6)에서 우변 무조건부 예측의 빈 프롬프트 임베딩을 최적화할 변수로 바꾼다. 원본 분기의 출력이 DDIM 역변환 경로에 가까워지도록 이 변수를 갱신하고, 편집할 때는 학습한 값을 두 분기에 함께 사용한다. 따라서 원본 재구성에 맞춘 변수가 목표 분기의 잡음 예측에도 들어간다. PnP Inversion은 보정 위치를 임베딩 입력에서 원본 분기의 스텝 출력으로 옮긴다.

## 역변환 경로를 이용한 원본 분기의 잠재 보정

원본과 목표 프롬프트 임베딩을 각각 $C^{src}$와 $C^{tgt}$로 둔다. 알고리즘 1은 $z_0^{Ip}=z_0^{src}$에서 원본 조건으로 DDIM 역변환을 실행해 $z_1^{Ip}$부터 $z_T^{Ip}$까지 저장한다. 일부 편집기는 원본 조건에 빈 임베딩을 사용한다. 편집 시 두 분기는 같은 $z_T^{Ip}$에서 출발한다. 알고리즘 1의 7행과 12행에서 편집기는 잠재 상태 배치 $[z_t^{rec},z_t^{tgt}]$와 프롬프트 임베딩 배치 $[C^{src},C^{tgt}]$를 받는다. 알고리즘은 이 편집 연산을 $\mathrm{DDIM\_Forward}_{\mathrm{Editing\_Model}}$로 표기한다.

편집 루프는 $t=T,\ldots,1$ 순서로 진행한다. 매 스텝에서 저장된 $z_t^{Ip}$를 원본 조건으로 한 번 샘플링해 기준 출력 $\hat z_{t-1}^{src}$를 구한다. 알고리즘 1의 10~11행은 같은 시점 $t-1$에서 역변환 상태와 기준 출력의 차이를 계산한다.

$$
\begin{aligned}
\hat z_{t-1}^{src}
&=\operatorname{DDIMForward}(z_t^{Ip},t,C^{src}),\\
d_{t-1}^{rec}
&=z_{t-1}^{Ip}-\hat z_{t-1}^{src}.
\end{aligned}
$$

12행은 편집기가 계산한 원본·목표 출력 배치에 $[d_{t-1}^{rec},0]$을 더한다. 두 번째 항은 목표 잠재 상태와 같은 형태의 영 항이다. 마지막 스텝 $t=1$의 보정 기준은 처음에 저장한 $z_0^{Ip}=z_0^{src}$다.

편집기가 낸 보정 전 원본 출력을 $s_{t-1}$이라 하면, 보정 후 역변환 경로와의 차이는 다음과 같이 정리된다.

$$
\bigl(s_{t-1}+d_{t-1}^{rec}\bigr)-z_{t-1}^{Ip}
=
s_{t-1}-\hat z_{t-1}^{src}.
$$

편집기의 원본 출력과 기준 계산이 일치하면 그 스텝의 원본 상태가 저장된 역변환 경로로 돌아간다. 두 계산이 다르면 그 차이가 남는다. 이때 기준 계산은 현재 편집 분기의 상태와 구분되는 역변환 기록 $z_t^{Ip}$를 입력으로 사용한다. 다음 스텝에서 편집기가 보정된 원본 상태의 정보를 가져가면 목표 분기의 결과도 달라질 수 있다. 이 방식의 추가 작업은 역변환 상태 보관, 스텝별 원본 기준 샘플링, 잠재 차의 적용이다.

## PIE-Bench의 편집 마스크와 보존 지표

PIE-Bench는 객체 교체·추가·삭제, 자세·색·재질 변경, 배경 변경, 스타일 변환 등을 포함한 10개 편집 유형의 이미지 700장으로 구성된다. 자연 장면과 그림 같은 인공 장면을 포함하며, 각 이미지에는 원본 프롬프트, 목표 프롬프트, 편집 지시, 편집 대상, 사람이 표시한 편집 마스크가 붙는다. 무작위 편집 유형의 프롬프트와 지시는 자원자가 작성했다. 나머지 유형에서는 BLIP-2가 원본 프롬프트를, GPT-4가 목표 프롬프트와 편집 지시를 생성했고 사람이 교정했다.

구조 거리(Structure Distance)는 DINO-ViT 공간 특징의 자기 유사성을 사용해 원본과 결과의 구조를 비교한다. 배경 보존은 편집 마스크 바깥에서 PSNR·LPIPS·MSE·SSIM으로 측정한다. CLIP 유사도는 목표 프롬프트를 전체 편집 이미지와 비교하고, 마스크 밖을 검게 가린 편집 이미지와도 비교한다. 이 구분을 통해 변경이 필요한 영역의 프롬프트 부합도와 마스크 밖의 보존 정도를 각각 볼 수 있다.

## 네 편집기의 DDIM 기준선과 이미지당 추론 시간

표 1은 같은 편집기에서 역변환 방식을 바꿔 비교한다. 부록 D의 기본 실행 환경은 Stable Diffusion v1.4와 RTX 3090, 50스텝이다. 표 1의 Plug-and-Play 편집기는 Stable Diffusion v1.5를 사용했고, P2P와 결합한 Null-Text Inversion 결과는 A800과 RTX 3090에서 얻은 값의 평균이다. Plug-and-Play는 편집기 이름이며 PnP Inversion은 여기에 결합할 수 있는 보정 방식이다. 아래 수치는 원문 표의 표시 스케일을 따른다.

| 편집기 | 역변환 방식 | 구조 거리 $\times 10^3$ ↓ | 배경 PSNR ↑ | 배경 LPIPS $\times 10^3$ ↓ | 배경 MSE $\times 10^4$ ↓ | 배경 SSIM $\times 10^2$ ↑ | 전체 CLIP ↑ | 편집 영역 CLIP ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| P2P | DDIM | 69.43 | 17.87 | 208.80 | 219.88 | 71.14 | 25.01 | 22.44 |
| P2P | Null-Text Inversion | 13.44 | 27.03 | 60.67 | 35.86 | 84.11 | 24.75 | 21.86 |
| P2P | Negative-Prompt Inversion | 16.17 | 26.21 | 69.01 | 39.73 | 83.40 | 24.61 | 21.87 |
| P2P | StyleDiffusion | 11.65 | 26.05 | 66.10 | 38.63 | 83.42 | 24.78 | 21.72 |
| P2P | PnP Inversion | 11.65 | 27.22 | 54.55 | 32.86 | 84.76 | 25.02 | 22.10 |
| MasaCtrl | DDIM | 28.38 | 22.17 | 106.62 | 86.97 | 79.67 | 23.96 | 21.16 |
| MasaCtrl | PnP Inversion | 24.70 | 22.64 | 87.94 | 81.09 | 81.33 | 24.38 | 21.35 |
| Pix2Pix-Zero | DDIM | 61.68 | 20.44 | 172.22 | 144.12 | 74.67 | 22.80 | 20.54 |
| Pix2Pix-Zero | PnP Inversion | 49.22 | 21.53 | 138.98 | 127.32 | 77.05 | 23.31 | 21.05 |
| Plug-and-Play | DDIM | 28.22 | 22.28 | 113.46 | 83.64 | 79.05 | 25.41 | 22.55 |
| Plug-and-Play | PnP Inversion | 24.29 | 22.46 | 106.06 | 80.45 | 79.68 | 25.41 | 22.62 |

네 편집기 모두 PnP Inversion을 적용했을 때 DDIM 기준선보다 구조 거리가 작고 배경 보존 지표 네 가지가 개선됐다. 같은 비교에서 편집 영역 CLIP은 MasaCtrl·Pix2Pix-Zero·Plug-and-Play에서 올랐고, P2P에서는 22.44에서 22.10으로 낮아졌다. P2P에서 StyleDiffusion과 PnP Inversion의 구조 거리는 표의 표시 정밀도에서 같았으며, 배경 보존 지표와 두 CLIP 지표는 PnP Inversion 쪽이 높았다.

![케이크의 형태 변경과 객체·스타일 편집에 대한 방법별 비교](/assets/img/posts/pnp-inversion-boosting-diffusion-based-editing-w/figure4.jpg){: w="800" }
_그림 4. 여러 역변환 방식을 P2P에 결합한 결과와 Instruct-Pix2Pix, Blended Latent Diffusion의 결과를 비교한다. 첫 행의 확대 패널은 케이크 모양을 바꾸는 동안 주변의 사물과 질감이 어떻게 달라졌는지 보여 준다._

원본 프롬프트를 입력한 재구성 실험에서 PnP Inversion은 표 7의 표시 스케일로 구조 거리 2.95, PSNR 30.57을 기록했다. Null-Text Inversion의 두 값은 각각 3.30과 30.17이었다. 편집 실험인 표 8에서는 Null-Text Inversion과 Proximal Guidance 조합의 구조 거리가 3.51로 PnP Inversion과 P2P 조합보다 작았고, 편집 영역 CLIP은 20.23으로 더 낮았다.

AIDI는 고정점 반복으로 역변환 잠재 상태를 근사한다. 표 8에서 P2P에 PnP Inversion과 AIDI를 함께 적용했을 때, PnP Inversion 단독 적용 대비 구조 거리는 11.65에서 11.54로 낮아졌고 편집 영역 CLIP은 22.10에서 22.09로 낮아졌다. 역변환 경로를 개선하는 방식과 그 경로를 기준으로 샘플링을 보정하는 방식을 같은 편집기에 결합한 결과다.

표 2의 추론 시간은 각 역변환 방식을 P2P와 조합해 NVIDIA A800 80GB 한 대에서 이미지당 측정하고, 무작위 20회 실행을 평균한 값이다.

| 역변환 방식 | 이미지당 추론 시간(초) |
|---|---:|
| Negative-Prompt Inversion | 18.22 |
| Edit Friendly DDPM | 19.10 |
| AIDI | 35.41 |
| EDICT | 35.48 |
| Null-Text Inversion | 148.48 |
| StyleDiffusion | 382.98 |
| PnP Inversion | 28.17 |

Null-Text Inversion과 StyleDiffusion의 소요 시간은 각각 PnP Inversion의 약 5.3배와 13.6배였다. Negative-Prompt Inversion과 Edit Friendly DDPM은 이 실험에서 PnP Inversion보다 빨랐다.

## 원본 보정의 강도와 목표 분기에 더하는 값

표 4에서 Null-Text Inversion의 학습된 임베딩을 원본 분기에만 쓰는 NT-S로 바꾸자 편집 영역 CLIP은 21.86에서 22.11로 올랐고, 구조 거리는 13.44에서 14.25로 커졌다. Null-Latent Inversion(NL)은 Null-Text Inversion의 최적화 전략을 사용하면서 그 결과에 해당하는 잠재 상태의 차이를 원본 분기에 직접 더한다. NL의 구조 거리 12.05는 PnP Inversion 보정량의 0.4배를 더했을 때의 13.55와 0.8배를 더했을 때의 11.90 사이에 놓였다. 보정량을 전부 더했을 때 구조 거리는 11.65였고, 편집 영역 CLIP은 0.4배·0.8배·1배에서 각각 22.10·22.12·22.10이었다.

표 5는 같은 원본 분기 보정 아래 목표 분기의 가산 항을 비교한다. 목표 조건 차이 $d_{t-1}^{tgt}$는 알고리즘 1의 10행에서 $C^{src}$를 $C^{tgt}$로 바꿔 계산한다. 두 조건 모두 같은 역변환 상태 $z_{t-1}^{Ip}$를 차이 계산의 기준으로 사용한다.

| 목표 분기에 더한 값 | 구조 거리 $\times 10^3$ ↓ | 배경 PSNR ↑ | 배경 LPIPS $\times 10^3$ ↓ | 배경 MSE $\times 10^4$ ↓ | 배경 SSIM $\times 10^2$ ↑ | 전체 CLIP ↑ | 편집 영역 CLIP ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 원본 조건 차이 $d_{t-1}^{rec}$ | 19.30 | 26.15 | 63.70 | 46.45 | 83.67 | 24.93 | 21.88 |
| 목표 조건 차이 $d_{t-1}^{tgt}$ | 9.86 | 27.66 | 50.17 | 33.28 | 85.13 | 23.00 | 20.27 |
| $0$ | 11.65 | 27.22 | 54.55 | 32.86 | 84.76 | 25.02 | 22.10 |

목표 분기에 $0$을 더한 기본 설정을 기준으로, 목표 조건 차이를 더하면 구조 거리와 배경 PSNR·LPIPS·SSIM이 개선됐다. 배경 MSE는 32.86에서 33.28로 커졌고 두 CLIP 지표는 낮아졌다. 원본 조건 차이를 목표 분기에도 더한 경우에는 표의 일곱 지표가 모두 악화됐다.

## 가이던스 스케일과 스텝별 보정 간격

역변환의 CFG 스케일은 보정에 사용할 잠재 경로에 영향을 주고, 샘플링의 CFG 스케일은 편집 중 각 스텝의 잡음 예측에 영향을 준다. 부록 표 10에서 역변환 스케일을 1로 고정하고 샘플링 스케일을 1에서 7.5로 올리자 편집 영역 CLIP은 20.28에서 22.10으로 오르고 구조 거리는 4.77에서 11.65로 커졌다. 저자들은 시험한 조합 가운데 역변환 2.5와 샘플링 7.5가 보존과 편집의 균형을 가장 잘 맞췄다고 평가했다. 이 조합의 구조 거리와 편집 영역 CLIP은 각각 11.36과 22.15였으며, 역변환 7.5와 샘플링 1에서는 각각 97.45와 14.79였다.

P2P의 추론 스텝 수를 바꾼 표 11에서 20스텝을 500스텝으로 늘리자 구조 거리는 10.60에서 13.00으로 커졌고 편집 영역 CLIP은 21.75에서 22.42로 올랐다. 같은 편집기의 보정 빈도를 바꾼 표 12에서는 매 스텝 보정할 때와 49스텝 간격으로 보정할 때 구조 거리가 각각 11.65와 47.05였다. 두 간격의 편집 영역 CLIP은 각각 22.10과 22.22였다.

## 객체 삭제와 자세 변경에서 드러난 편집기의 한계

PnP Inversion을 적용한 P2P의 객체 삭제 실험은 표 13의 표시 스케일로 구조 거리 9.65를 기록했다. P2P의 10개 편집 유형 중 가장 낮은 값이었고 편집 영역 CLIP은 17.56이었다. 저자들은 P2P가 객체 추가·삭제나 자세 변경에서 원본을 거의 바꾸지 못하는 경우를 관찰했다. 변화가 작으면 요청한 편집을 놓친 경우에도 구조 거리에는 유리하다. 자세 변경의 전체 이미지 CLIP은 26.24로, 이 지표가 보고된 P2P 유형 중 가장 높았다. 저자들은 CLIP이 자세 차이에 둔감했을 가능성을 제시했다. MasaCtrl이 자세 변경과 객체 추가·삭제에서 더 큰 변화를 구현한 사례는 원본 분기의 질감과 목표 분기의 구조를 활용하는 상호 자기 어텐션과 연결해 설명했다. 스타일 변환은 이미지 전체가 편집 영역이므로 표 13은 배경 지표를 비우고 동일 영역을 평가하는 두 CLIP 지표 중 편집 영역 CLIP을 보고했다.

표 9에서 PIE-Bench의 정답 마스크를 입력으로 받은 Blended Latent Diffusion은 PnP Inversion과 P2P 조합보다 배경 PSNR과 편집 영역 CLIP이 높았다. 두 방법의 구조 거리는 각각 81.42와 11.65였다. 그림 7에서 Blended Latent Diffusion은 새 모양 로고를 X로 바꾸고 인물이 오른쪽을 바라보도록 편집했다. PnP Inversion을 붙인 네 편집기는 이 두 사례에서 요청한 변화를 구현하지 못했다.

![인물의 시선 방향과 로고 모양을 바꾸는 편집 사례](/assets/img/posts/pnp-inversion-boosting-diffusion-based-editing-w/figure7.jpg){: w="800" }
_그림 7. 정답 편집 마스크를 입력받은 Blended Latent Diffusion과 PnP Inversion을 적용한 네 편집기의 결과를 비교한다._

원본 잠재 경로를 보정한 뒤에도 편집할 영역을 찾고 그 안의 형태를 바꾸는 능력은 결합한 편집기에 달려 있다. 저자들은 개별 편집의 성공률을 높이고 이를 평가할 지표를 개선하는 일과 영상 편집으로의 확장을 후속 과제로 제시했다. 사적인 사진의 임의 변경과 기반 모델의 학습 데이터에 포함된 편향도 적용상의 위험으로 언급했다.
