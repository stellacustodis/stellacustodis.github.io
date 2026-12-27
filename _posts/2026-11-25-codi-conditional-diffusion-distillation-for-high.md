---
title: "CoDi: Conditional Diffusion Distillation for Higher-Fidelity and Faster Image Generation"
seo_title: "CoDi 논문 리뷰: 조건 추가와 증류를 함께 하는 확산 모델"
date: 2026-11-25 22:39:31 +0900
permalink: /posts/codi-conditional-diffusion-distillation-for-high/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-distillation, conditional-generation, consistency-models, controlnet]
description: "CoDi는 사전학습한 잠재 확산 모델에 이미지 조건을 추가하면서 샘플링 스텝을 줄인다. 두 시점의 노이즈 예측을 맞추는 학습 방법과 초해상도·인페인팅·깊이 맵 기반 생성·이미지 편집 결과를 살펴본다."
related: [dpm-solver, instructpix2pix]
paper:
  authors: "Kangfu Mei, Mauricio Delbracio, Hossein Talebi, Zhengzhong Tu, Vishal M. Patel, Peyman Milanfar"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Google Research", "Johns Hopkins University"]
  notable_authors: ["Vishal M. Patel"]
  url: "https://fast-codi.github.io"
---

## 이미지 조건을 추가하는 단일 단계 증류

기존 잠재 확산 모델(latent diffusion model, [LDM](/posts/ldm/))의 반복 샘플링은 저해상도 이미지나 깊이 맵을 조건으로 사용하는 작업에서도 여러 번의 잡음 제거를 거친다. CoDi는 사전학습한 텍스트 투 이미지 모델에 이미지 조건을 연결하고, 같은 학습 과정에서 생성에 필요한 샘플링 스텝을 줄인다. 논문은 초해상도·인페인팅·깊이 맵 기반 생성에 4스텝을, 텍스트 지시 기반 이미지 편집 사례에 1스텝을 사용했다. [CoDi 프로젝트 페이지](https://fast-codi.github.io)

논문이 배경으로 든 텍스트 투 이미지 LDM은 빠른 샘플러를 써도 시각 품질을 확보하는 데 보통 20~200회의 함수 평가가 필요했다. 점진적 증류(progressive distillation)는 교사의 두 스텝을 학생의 한 스텝으로 압축한 뒤 학생을 새 교사로 삼아 이 과정을 반복한다. 일관성 모델(consistency model, CM)은 같은 생성 궤적 위의 서로 다른 시점에서 최종 신호가 같아지도록 학습해 적은 평가 횟수로 샘플을 얻는다.

논문이 비교한 증류 우선 절차는 텍스트 투 이미지 모델을 먼저 증류하는 데 원래 학습 데이터를 사용한다. 미세조정 우선 절차는 새 조건에 모델을 맞춘 뒤 증류하며, 저자들은 첫 단계에서 사전학습으로 얻은 생성 사전지식이 약해질 수 있다고 지적한다. CoDi는 사전학습 가중치에서 출발해 새 작업의 조건·정답 쌍으로 조건 학습과 증류를 한 단계에서 수행한다. 논문에서 *unconditional*은 텍스트 프롬프트를 받는 사전학습 모델이 새 이미지 조건을 받기 전의 상태를 가리킨다.

U-Net에 조건을 연결할 때 CoDi는 인코더를 복제한다. $z_t$가 시각 $t$의 잠재 상태이고 $c$가 새 조건이면, 식 (12)는 기존 인코더 특징 $h_\theta(z_t)$와 조건 인코더 특징 $h_\eta(c)$를 다음과 같이 합친다.

$$
h_\theta(z_t)'=(1-\mu)h_\theta(z_t)+\mu h_\eta(c).
$$

학습 가능한 스칼라 $\mu$를 0으로 초기화하면 결합 특징이 기존 인코더의 출력에서 출발한다. 논문의 ControlNet 기반 PE-CoDi는 사전학습 백본을 동결하고 복제한 조건 인코더만 업데이트한다. 여러 작업을 지원할 때는 작업마다 조건 인코더를 학습하고 사전학습 백본을 공유할 수 있다.

## DDIM의 한 스텝을 신호와 노이즈로 나누기

분산 보존(variance-preserving, VP) 확산에서 $x$는 깨끗한 잠재 신호이고, $z_t$는 시각 $t\in[0,T]$에서 잡음이 섞인 잠재 상태다. 식 (1)의 순방향 분포는 표준 가우시안 노이즈 $\epsilon\sim\mathcal N(0,I)$를 뽑아 $z_t=\alpha_t x+\sigma_t\epsilon$으로 재매개변수화할 수 있다. 스칼라 $\alpha_t$와 $\sigma_t$가 신호와 노이즈의 비중을 정하며, VP 스케줄은 $\alpha_t^2+\sigma_t^2=1$을 만족한다.

속도 매개변수화(velocity parameterization)에서 모델은 $\alpha_t\epsilon-\sigma_t x$를 예측한다. 순방향 상태와 속도 정의를 연립하면 VP 스케줄의 제곱합 관계를 이용해 같은 모델 출력 $\hat v_\theta(z_t,t)$에서 신호와 노이즈를 각각 복원할 수 있다. 식 (8)은 이 계산을 다음과 같이 쓴다.

$$
\hat x=\alpha_t z_t-\sigma_t\hat v_\theta(z_t,t),
\qquad
\hat\epsilon=\alpha_t\hat v_\theta(z_t,t)+\sigma_t z_t.
$$

확률 흐름 상미분방정식(probability flow ODE, PF-ODE)은 주어진 시작 노이즈에서 샘플링 경로를 결정한다. 식 (9)의 [DDIM](/posts/ddim/) 갱신은 현재 상태 $\hat z_t$에서 얻은 신호와 노이즈를 이전 시각 $s<t$의 계수로 다시 조합한다. 예측에 시각을 아래첨자로 붙이면 갱신식은 $\hat z_s=\alpha_s\hat x_t+\sigma_s\hat\epsilon_t$다.

기존 일관성 모델의 식 (10)은 같은 PF-ODE 궤적 위의 시점에서 일관성 함수의 출력이 같아야 한다는 조건이다. 끝점에서는 $f_\phi(x,0)=x$를 요구한다. 식 (11)의 스킵 계수는 $c_{\mathrm{skip}}(0)=1$, $c_{\mathrm{out}}(0)=0$이므로 경계에서 스킵 항만 남는다.

CoDi의 Remark 1은 같은 궤적에서 노이즈 예측이 일관되면 신호 예측도 일관된다는 관계를 제시한다. 이를 DDIM 한 구간에서 검산하면, $\hat z_s$에서 얻은 두 예측은 식 (8)에 따라 $\alpha_s\hat x_s=\hat z_s-\sigma_s\hat\epsilon_s$를 만족한다. 여기에 DDIM 갱신식을 대입하면 다음 관계를 얻는다.

$$
\alpha_s(\hat x_s-\hat x_t)
=\sigma_s(\hat\epsilon_t-\hat\epsilon_s).
$$

같은 DDIM 갱신으로 연결한 두 상태에서 노이즈 예측이 같고 $\alpha_s\ne0$이면 신호 예측도 같다.

## 같은 노이즈로 두 학습 시점을 연결하는 CoDi

CoDi는 속도 예측 모델에 조건 인코더를 연결한 모델을 $\hat w_\theta$로 표기한다. 식 (13)은 이 적응 모델의 PF-ODE 궤적 위에서 같은 조건 $c$를 사용한 두 시점의 일관성 조건을 제시한다.

$$
\hat w_\theta(z_t,c,t)=\hat w_\theta(\hat z_s,c,s),
\qquad t,s\in[0,T].
$$

기존 일관성 증류에서 이전 상태를 구할 때는 동결된 모델로 PF-ODE를 한 스텝 진행한다. CoDi는 새 조건에 적응 중인 온라인 모델의 신호 예측으로 이전 상태 $\hat z_s$를 구성한다. 식 (14)에서 현재 상태 $z_t$의 신호는 정답 $x$이고, 이전 상태의 신호는 예측값 $\hat x_\theta(z_t,c,t)$이다. 두 상태에 같은 표준 가우시안 표본 $\epsilon$을 사용한다.

$$
z_t=\alpha_t x+\sigma_t\epsilon,
\qquad
\hat z_s=\alpha_s\hat x_\theta(z_t,c,t)+\sigma_s\epsilon.
$$

앞 절의 DDIM 갱신에서 $\hat\epsilon_t$는 모델이 예측한 노이즈다. CoDi의 식 (14)에서는 학습 입력 $z_t$에 섞어 둔 표본 노이즈 $\epsilon$이 이전 상태 구성에도 쓰인다.

식 (15)의 노이즈 거리 $d_\epsilon$은 시각 $t$의 온라인 노이즈 예측과 시각 $s$의 타깃 노이즈 예측을 맞춘다. 이전 상태는 온라인 모델에서 구하고, 그 상태에서 비교에 쓰이는 노이즈는 타깃 네트워크가 예측한다. 타깃 파라미터 $\theta^-$는 온라인 파라미터의 지수이동평균(exponential moving average, EMA)으로 유지한다. 노이즈 예측의 경계 조건에는 식 (11)과 같은 형태의 스킵 연결을 사용한다. 신호 거리 $d_x$는 온라인 모델의 신호 예측을 조건과 쌍을 이루는 정답 $x$에 직접 맞춘다. 이 신호 감독이 논문에서 말하는 조건 가이던스(conditional guidance, CG)다.

```text
입력으로 조건·정답 쌍 (c, x)의 배치와 미리 정한 시간쌍 (t, s)를 받는다.
시간쌍은 s < t이며 배치의 모든 샘플이 같은 t를 사용한다.

각 조건·정답 쌍 (c, x)에 대해 다음을 계산한다.
    표준 가우시안에서 ε을 뽑아 z_t = α_t x + σ_t ε을 만든다.
    온라인 모델에 (z_t, c, t)를 넣어 신호와 노이즈를 예측한다.
    이전 상태를 α_s × 온라인 신호 예측 + σ_s ε으로 만든다.
    EMA 타깃 모델에 이전 상태와 같은 조건 c, 시각 s를 넣어 노이즈를 예측한다.
    두 노이즈 예측 사이의 거리와 온라인 신호 예측의 정답 오차를 구한다.
```

### 신호 거리에 따른 흐림과 과포화

기본 신호 거리는 잠재 공간에서 계산하는 제곱 오차 $\|x-\hat x_\theta(z_t,c,t)\|_2^2$다. 재인코딩 제곱 오차는 예측을 디코딩한 뒤 다시 인코딩해 정답 잠재 신호와 비교한다. 픽셀 제곱 오차는 정답과 예측을 모두 디코딩한 뒤 비교한다. 이 두 설정에서는 여러 스텝을 거친 이미지가 더 매끄럽고 흐려졌다. 디코딩한 이미지 사이의 지각 거리 LPIPS를 신호 손실로 쓴 경우에는 여러 스텝에서 과포화가 관찰됐다. 그림 2의 거리 비교에서 기본 잠재 공간 오차를 사용한 4스텝 설정이 가장 낮은 FID를 기록했다.

![신호 거리별 LPIPS·FID와 앵무새 초해상도 결과](/assets/img/posts/codi-conditional-diffusion-distillation-for-high/figure2.jpg){: w="800" }
_그림 2. 왼쪽은 1·2·4·8스텝에서의 LPIPS와 FID다. 오른쪽은 거리 함수별 생성 결과로, 위는 1스텝이고 아래는 4스텝이다._

## DF2K·ImageNet·WebLI에서의 4스텝 비교

실험은 내부 텍스트·이미지 데이터로 사전학습한 LDM에서 출발한다. 논문은 이 모델을 Stable Diffusion v1.4와 비교할 만한 모델로 설명한다. 텍스트 투 이미지 사전학습을 포함해 논문에서 학습한 각 비교 방법은 64 TPU-v4 pods에서 8일간 독립적으로 학습했다고 보고한다.

Table 1의 CM-I는 일관성 모델을 먼저 증류한 뒤 조건부 미세조정을 적용하는 구성이다. 저자들은 증류한 일관성 모델에 기존 확산 손실로 미세조정하는 절차를 적용하기 어렵다고 설명하며 CM-I를 실험에서 제외했다. GD는 가이드 증류(guided distillation)를 뜻한다. 추론 비교에는 [DPM-Solver](/posts/dpm-solver/) 계열 샘플러를 적용한 기준선도 포함된다.

| 구성 | 1단계 | 2단계 | 실험 포함 |
|---|---|---|---|
| CM-I | 증류 | 조건부 미세조정 | 제외 |
| CM-II | 조건부 미세조정 | 증류 | 포함 |
| GD-I | 증류 | 조건부 미세조정 | 포함 |
| GD-II | 조건부 미세조정 | 증류 | 포함 |
| CoDi | 조건부 증류 | 해당 없음 | 포함 |

### DF2K 실제 환경 초해상도

저자들은 Real-ESRGAN 파이프라인으로 열화를 모사한 이미지 쌍 3,000개에서 초해상도를 평가했다. 비동결 CM-II는 ControlNet을 연결하고 잡음 제거 U-Net도 학습해 CoDi와 네트워크 구조 및 파라미터 수를 맞춘 비교군이다. 4스텝 CoDi는 이 CM-II와 두 가이드 증류 비교군보다 FID와 LPIPS가 모두 낮았다. Table 2의 DF2K 표에서 GD-I·GD-II와 두 CM-II 행의 샘플링 스텝은 미기재다.

같은 4스텝에서는 CoDi의 두 지표가 LDM과 DPM-Solver 계열을 적용한 LDM보다 낮았다. 50·250스텝 LDM에서는 두 지표가 4스텝 CoDi보다 더 낮았다. 백본을 동결한 4스텝 PE-CoDi의 두 지표는 4스텝 LDM보다 낮고 8스텝 LDM보다 높았다.

| 방법 | 샘플링 스텝 | FID ↓ | LPIPS ↓ |
|---|---:|---:|---:|
| RealESRGAN | 1 | 37.640 | 0.3112 |
| StableSR | 200 | 24.440 | 0.3114 |
| LDM | 250 | 19.200 | 0.2639 |
| LDM | 50 | 19.231 | 0.2603 |
| LDM | 8 | 24.493 | 0.2789 |
| LDM | 4 | 29.266 | 0.3014 |
| LDM + DPM-Solver | 4 | 28.936 | 0.3077 |
| LDM + DPM-Solver++ | 4 | 28.937 | 0.3073 |
| GD-I | — | 27.806 | 0.3202 |
| GD-II | — | 23.675 | 0.2796 |
| CM-II (frozen) | — | 28.088 | 0.3192 |
| CM-II | — | 27.810 | 0.3172 |
| PE-CoDi | 4 | 25.214 | 0.2941 |
| CoDi | 4 | 19.637 | 0.2656 |

### ImageNet 마스크 복원

학습과 테스트에는 무작위 마스크를 적용한 ImageNet 이미지를 사용했고, 저자들의 실험 해상도는 업스케일한 $512\times512$였다. 4스텝 PE-CoDi는 표의 4스텝 증류 비교군과 50스텝 ControlNet보다 두 지표가 낮았다. Palette는 $256\times256$ 설정을 사용했으므로 저자들은 평가 해상도를 맞춘 뒤에도 Palette의 수치를 참고용으로 다룬다.

| 방법 | 샘플링 스텝 | FID ↓ | LPIPS ↓ |
|---|---:|---:|---:|
| Palette | 1,000 | 13.151 | — |
| ControlNet | 50 | 14.895 | 0.2260 |
| ControlNet | 4 | 20.205 | 0.2635 |
| CM-II | 4 | 17.710 | 0.2580 |
| GD-II | 4 | 15.950 | 0.2452 |
| PE-CoDi | 4 | 14.700 | 0.2231 |

### WebLI 텍스트·깊이 맵 조건 생성

깊이 맵은 장면의 구조를 제공하고 텍스트가 생성 내용을 지정한다. PE-CoDi는 Table 2의 4스텝 비교에서 FID와 [CLIP](/posts/transferable-visual-models-from-natural-language/) 점수 모두 가장 좋은 결과를 냈다. 스텝 수를 늘린 250스텝 ControlNet은 PE-CoDi보다 FID가 낮고 CLIP 점수가 높았다.

| 방법 | 샘플링 스텝 | FID ↓ | CLIP ↑ |
|---|---:|---:|---:|
| ControlNet | 250 | 20.884 | 0.2910 |
| ControlNet | 4 | 29.780 | 0.2854 |
| ControlNet + DPM-Solver++ | 4 | 32.208 | 0.2834 |
| CM-II | 4 | 27.640 | 0.2869 |
| GD-II | 4 | 26.513 | 0.2870 |
| PE-CoDi | 4 | 23.047 | 0.2874 |

![같은 깊이 맵에서 생성한 ControlNet과 CoDi의 4스텝 샘플](/assets/img/posts/codi-conditional-diffusion-distillation-for-high/figure5.jpg){: w="800" }
_그림 5. 왼쪽의 깊이 맵을 조건으로 ControlNet과 CoDi가 각각 4스텝에서 생성한 이미지._

### 이미지 편집 지시를 따르는 1스텝 생성

텍스트 지시 기반 이미지 편집에서는 1스텝 CoDi와 200스텝 [InstructPix2Pix](/posts/instructpix2pix/)를 비교했다. 저자들은 그림 6의 편집 사례에서 두 모델 결과의 시각적 차이가 작았다고 보고했다. 이 관찰을 바탕으로 조건과 목표 이미지의 유사도가 증류 과정에서 조건 가이던스의 효과와 관련될 가능성을 제시했다.

![같은 편집 지시를 적용한 200스텝 InstructPix2Pix와 1스텝 CoDi](/assets/img/posts/codi-conditional-diffusion-distillation-for-high/figure6.jpg){: w="800" }
_그림 6. 입력 이미지와 편집 지시를 고정한 InstructPix2Pix와 CoDi의 결과 비교._

## 초해상도에서 PF-ODE와 노이즈 일관성을 바꾼 결과

초해상도 절제 실험은 ControlNet을 추가하고 U-Net까지 함께 학습한 기준선으로 네트워크 구조의 영향을 통제했다. 이 기준선은 4스텝 LDM에 비해 FID가 소폭 낮고 LPIPS가 높았다. 같은 구조의 전체 CoDi에서 PF-ODE의 이전 상태를 구하는 모델을 학습 중인 모델에서 동결 모델로 바꾸면 두 지표가 모두 높아졌다. 노이즈 일관성 항을 빼면 두 지표의 악화 폭이 더 컸다. 아래는 모두 4스텝으로 평가한 Table 3의 비교 설정이다.

| 4스텝 초해상도 설정 | 파라미터 | FID ↓ | LPIPS ↓ |
|---|---:|---:|---:|
| LDM + ControlNet | 1.22B | 28.951 | 0.3049 |
| CoDi에서 이전 상태 추정에 동결 모델 사용 | 1.22B | 20.307 | 0.2733 |
| CoDi에서 노이즈 일관성 항 제외 | 1.22B | 25.728 | 0.3252 |

그림 7에서 텍스트 투 이미지 사전학습 가중치로 시작한 모델은 무작위 초기화 모델보다 낮은 FID와 LPIPS를 보였다. 목표로 삼은 1~4스텝 구간에서는 배치에서 하나의 $t$를 공유한 학습 방식이 샘플마다 $t$를 뽑는 방식보다 두 지표에서 유리했다. 신호 거리를 0으로 두어 조건 가이던스를 제거한 실험에서는 생성 결과의 과포화가 관찰됐다.

전체 CoDi의 파라미터 규모는 1.22B다. PE-CoDi에 보고된 364M은 복제 인코더를 업데이트하는 작업별 학습 규모로 해석할 수 있다. 추론에는 공유 백본과 조건 인코더가 함께 참여한다. DF2K에서 같은 4스텝으로 비교하면 전체 CoDi의 FID와 LPIPS가 더 낮았고, PE-CoDi는 작업마다 학습하는 가중치의 범위를 줄였다.
