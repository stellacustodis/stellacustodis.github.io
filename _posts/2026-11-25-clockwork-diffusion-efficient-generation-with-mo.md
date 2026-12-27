---
title: "Clockwork Diffusion: Efficient Generation With Model-Step Distillation"
seo_title: "Clockwork Diffusion 논문 리뷰: 저해상도 연산을 재사용하는 확산"
date: 2026-11-25 22:33:41 +0900
permalink: /posts/clockwork-diffusion-efficient-generation-with-mo/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, distillation, unet, efficient-inference]
description: "Clockwork Diffusion은 직전 샘플링 스텝의 특징을 재사용해 일부 U-Net 패스의 저해상도 연산을 줄인다. 생성과 편집 실험에서 연산량 절감이 FID, CLIP 점수, 지연 시간에 어떻게 나타나는지 살펴본다."
related: [dpm-solver]
paper:
  authors: "Amirhossein Habibian, Amir Ghodrati, Noor Fathima, Guillaume Sautiere, Risheek Garrepalli, Fatih Porikli, Jens Petersen"
  venue: "CVPR 2024"
  presentation: "Highlight"
  institutions: ["Qualcomm AI Research"]
  notable_authors: ["Fatih Porikli"]
  code: "https://github.com/Qualcomm-AI-research/clockwork-diffusion"
---

## 스텝 수를 유지하는 모델-스텝 증류

텍스트-이미지 확산 모델은 샘플링 스텝마다 U-Net을 실행해 잡음 제거에 필요한 예측값을 얻는다. 빠른 솔버(solver)와 스텝 증류(step distillation)는 샘플링 스텝 수를 줄이고, 모델 증류(model distillation)와 경량 아키텍처는 스텝당 연산을 줄인다. Clockwork Diffusion은 스텝 수를 유지하면서 일부 스텝의 U-Net 저해상도 경로를 경량 어댑터(adaptor)로 대체한다. 논문은 경량 모듈에 직전 스텝의 내부 특징을 입력으로 주는 이 방식을 모델-스텝 증류(model-step distillation)라고 부른다.

8스텝 DPM++로 Stable Diffusion v1.5를 평가했을 때, 잠재 변수 생성에 드는 부동소수점 연산 수(FLOPs)가 32% 줄었다. 생성 이미지의 FID는 낮아졌고 프롬프트 정합도를 나타내는 [CLIP](/posts/transferable-visual-models-from-natural-language/) 점수는 소폭 하락했다.

## 저해상도 특징의 교란은 언제 최종 이미지에 남는가

저자들은 U-Net 내부에서 어느 해상도의 특징을 근사할 수 있는지 살피기 위해 특징맵을 가우시안 잡음(Gaussian noise)으로 교란했다. 실험에서는 원래 특징맵 $\mathbf f$의 분포가 평균 $\mu_f$, 분산 $\sigma_f^2$인 정규분포 $\mathcal N(\mu_f,\sigma_f^2)$를 따른다고 가정한다. 잡음 $\mathbf z$는 평균이 $0$이고 특징맵과 같은 분산을 갖는 $\mathcal N(0,\sigma_f^2)$에서 뽑는다. $\alpha\in[0,1]$은 원래 특징과 잡음의 혼합 비중을 정한다.

$$
\mathbf f \leftarrow
\mu_f+\sqrt{\alpha}\,(\mathbf f-\mu_f)+\sqrt{1-\alpha}\,\mathbf z
\tag{1}
$$

평균을 뺀 특징에 잡음을 섞은 뒤 $\mu_f$를 더해 평균 수준을 되돌린다. 두 혼합 계수의 제곱합은 $\alpha+(1-\alpha)=1$이다. 같은 분산의 잡음을 이 계수로 섞는 것은 활성값의 통계를 대략 유지하면서 특징의 내용을 교란하기 위한 설계다. 실험에서는 $\alpha=0.3$을 사용해 잡음 쪽에 더 큰 가중치를 줬다.

Stable Diffusion v1.5를 20스텝 DPM++로 실행하면서 세 업샘플링 층의 출력을 각각 교란했다. 초기 몇 스텝을 정상적으로 진행한 뒤에는 가장 낮은 해상도의 특징을 교란해도 최종 이미지의 변화가 작았다. 이 특징을 더 이른 시점부터 교란하자 장면의 의미나 배치가 달라졌다. 높은 해상도의 특징을 교란했을 때는 더 늦은 시점까지 고주파 아티팩트가 나타났다. 이 정성 비교를 근거로 저자들은 저해상도 경로를 근사 대상으로 골랐다.

![세 업샘플링 층의 해상도와 교란 시작 시점에 따른 최종 이미지 비교](/assets/img/posts/clockwork-diffusion-efficient-generation-with-mo/figure2.jpg){: w="800" }
_그림 2. 20스텝 DPM++에서 교란 시작 시점을 바꾼 결과다. 오른쪽 아래 삽입 이미지는 교란하지 않은 기준 결과다._

## 현재 입력과 직전 출력을 결합하는 저해상도 어댑터

샘플링은 가우시안 잡음 $x_T$에서 시작해 $x_0$으로 향한다. 이 표기에서 $t+1$은 스텝 $t$에 도달하기 직전에 실행한 스텝이다. 현재 잠재 변수 $x_t$를 받은 고해상도 입력 모듈 $\epsilon_H^{\mathrm{in}}$은 내부 표현 $\mathbf r_t^{\mathrm{in}}$을 만든다. 전체 U-Net을 실행할 때 저해상도 경로 $\epsilon_L$은 이를 받아 출력 표현 $\mathbf r_t^{\mathrm{out}}$을 만든다. 고해상도 출력 모듈 $\epsilon_H^{\mathrm{out}}$은 저해상도 출력과 스킵 연결(skip connection)로 전달된 현재 스텝의 고해상도 특징을 사용해 잡음이나 잡음을 제거한 샘플을 예측한다. 그 예측값으로 샘플러가 다음 잠재 변수 $x_{t-1}$을 계산한다.

가장 가벼운 어댑터는 직전 스텝의 $\mathbf r_{t+1}^{\mathrm{out}}$을 그대로 돌려주는 항등 사상(identity mapping)이다. 스텝 수가 적은 생성 실험에서는 학습형 어댑터 $\phi_\theta$를 사용한다. 이 어댑터는 현재 스텝의 $\mathbf r_t^{\mathrm{in}}$과 직전 스텝의 $\mathbf r_{t+1}^{\mathrm{out}}$을 이어 붙인다. 전자는 현재 잠재 변수의 정보를, 후자는 근사하려는 저해상도 출력의 이전 값을 전달한다. 스텝 임베딩 $\mathbf t_{\mathrm{emb}}$을 조건으로 주면 하나의 어댑터를 여러 스텝에서 쓸 수 있다. 프롬프트 임베딩 $\mathbf{text}_{\mathrm{emb}}$에는 OpenCLIP ViT-g/14의 풀링된 CLIP 임베딩을 사용한다.

학습형 어댑터의 주 경로는 어텐션 없이 합성곱으로 특징을 처리한다. 연결한 두 입력을 스트라이드 합성곱(strided convolution)으로 처리해 공간 해상도를 절반으로 낮추고, 프롬프트 임베딩의 선형 투영값을 더한다. 시간 조건을 더하는 [ResNet](/posts/deep-residual-learning/) 블록 두 개와 전치 합성곱(transposed convolution)을 거쳐 원래 해상도로 돌아온다. 잔차 연결은 직전 스텝의 출력 $\mathbf r_{t+1}^{\mathrm{out}}$을 최종 덧셈에 바로 전달한다.

![고해상도 경로 사이에 배치한 저해상도 어댑터와 두 학습 방식](/assets/img/posts/clockwork-diffusion-efficient-generation-with-mo/figure3.png){: w="800" }
_그림 3. 직전 전체 패스에서 나온 저해상도 출력이 다음 스텝의 어댑터로 전달된다._

## 전체 U-Net과 어댑터를 번갈아 실행하는 스케줄

어댑터를 쓴 스텝에서도 고해상도 입력·출력 경로는 현재 스텝에 대해 계산한다. 스케줄 $\mathcal C(t)\in\{0,1\}$은 고해상도 출력 모듈에 넘길 저해상도 표현 $\hat{\mathbf r}_t^{\mathrm{out}}$을 어느 경로에서 계산할지 정한다.

$$
\hat{\mathbf r}_t^{\mathrm{out}}=
\begin{cases}
\epsilon_L\!\left(
\mathbf r_t^{\mathrm{in}},\mathbf t_{\mathrm{emb}},
\mathbf{text}_{\mathrm{emb}}\right),
& \mathcal C(t)=0,\\[3pt]
\phi_\theta\!\left(
\mathbf r_t^{\mathrm{in}},\mathbf r_{t+1}^{\mathrm{out}},
\mathbf t_{\mathrm{emb}},\mathbf{text}_{\mathrm{emb}}\right),
& \mathcal C(t)=1.
\end{cases}
$$

논문에서 클록(clock)이 $N$이면 $N$스텝마다 전체 U-Net을 실행하고 사이의 스텝에서는 어댑터를 쓴다. 주로 8스텝 이하를 다룬 생성 실험의 기본 설정은 클록 2다. 첫 스텝에서 전체 U-Net을 실행해 저해상도 출력을 캐시에 저장한다. 이후 어댑터는 바로 앞 전체 패스의 저해상도 출력을 읽는다. 전체 패스가 현재 입력에 맞춰 저해상도 특징을 다시 계산하면서 연속 근사를 끊는다.

```text
새 샘플링 궤적을 시작할 때 저해상도 출력 캐시를 비운다.

잡음에서 이미지로 향하는 순서로 각 스텝을 방문한다.
    현재 잠재 변수와 텍스트·시간 조건으로 고해상도 입력 경로를 실행한다.
    저해상도 경로의 내부 입력과 고해상도 스킵 특징을 얻는다.

    전체 패스에서는 저해상도 출력을 계산해 캐시에 저장한다.
    어댑터 패스에서는 직전 전체 패스의 출력을 캐시에서 읽는다.
        항등 어댑터는 캐시된 출력을 그대로 쓴다.
        학습형 어댑터는 현재 내부 입력, 캐시된 출력,
        스텝·프롬프트 임베딩으로 이번 저해상도 출력을 근사한다.

    저해상도 출력과 스킵 특징을 텍스트·시간 조건과 함께
    고해상도 출력 모듈에 전달한다.
    샘플러가 이 모듈의 예측값으로 다음 잠재 변수를 계산한다.
```

## 잡음에서 전개한 교사 궤적으로 어댑터 학습하기

어댑터의 지도 신호는 교사 U-Net이 현재 스텝에서 만든 저해상도 출력이다. 교사가 같은 궤적에서 만든 현재 입력 $\mathbf r_t^{\mathrm{in}}$과 직전 출력 $\mathbf r_{t+1}^{\mathrm{out}}$을 어댑터에 주고, 그 예측을 현재 출력 $\mathbf r_t^{\mathrm{out}}$에 맞춘다. 어댑터 파라미터 $\theta$의 목적함수는 다음과 같다.

$$
\mathcal L =
\underset{t}{\mathbb E}
\left[
\left\|
\mathbf r_t^{\mathrm{out}}-
\phi_\theta\!\left(
\mathbf r_t^{\mathrm{in}},\mathbf r_{t+1}^{\mathrm{out}},
\mathbf t_{\mathrm{emb}},\mathbf{text}_{\mathrm{emb}}
\right)
\right\|_2
\right]
\tag{2}
$$

같은 위치에서 고해상도 출력 모듈에 들어갈 두 표현의 차이에 대해 $\ell_2$ 노름을 구하고, 스텝 $t$에 대한 기댓값을 취한다.

비교 대상으로 삼은 일반적인 증류 절차는 학습 이미지 $x_0$에 전방 확산으로 잡음을 더해 $x_t$를 만든다. Clockwork의 궤적 전개(generation unroll)는 프롬프트와 무작위 잡음 $x_T$에서 시작해 교사로 전체 샘플링 궤적을 만든다. 직전 스텝의 교사 특징을 얻을 수 있는 각 스텝이 별도의 학습 신호를 제공한다. 학습에 쓰는 잠재 변수는 교사가 생성하므로 데이터로는 캡션만 필요하다. 에폭마다 여러 궤적을 배치로 병렬 생성할 수 있다.

저자들은 LAION-5B에서 무작위로 고른 캡션 5만 개를 사용했다. 생성 스텝 수를 고정하고 클록 2에서 Adam으로 120에폭 학습했으며, 배치 크기는 16, 학습률은 $0.0001$이었다. 설정당 단일 NVIDIA Tesla V100에서 24시간 미만이 걸렸다고 보고했다.

## 8스텝 DPM++에서 세 U-Net의 연산량과 지연 시간

저자들은 Stable Diffusion v1.5의 SD UNet, 최고 해상도 층에서 자기 어텐션(self-attention)과 교차 어텐션(cross-attention)을 포함한 트랜스포머 블록을 제거한 Efficient UNet, 여기에 점진적 스텝 증류와 분류기 없는 가이던스(classifier-free guidance) 증류를 적용한 Distilled Efficient UNet을 비교했다. 그림 4는 각 백본에서 4·6·8스텝 DPM++로 실행한 Clockwork 적용 전후를 비교한다. 세 백본 모두에서 같은 스텝 수로 비교하면 Clockwork 쪽의 연산량이 적었다. 3스텝은 기준 모델에만 추가한 비교점이다.

![세 U-Net에서 DPM++ 스텝 수에 따른 FID·CLIP과 연산량 비교](/assets/img/posts/clockwork-diffusion-efficient-generation-with-mo/figure4.png){: w="700" }
_그림 4. 점선은 기본 U-Net, 실선은 Clockwork를 적용한 결과다. 가로축은 이미지 생성에 든 연산량이다._

FID(Fréchet Inception Distance)는 생성 이미지 품질의 지표로 낮을수록 좋고, CLIP 점수는 OpenCLIP ViT-g/14가 측정한 이미지와 캡션의 정합도로 높을수록 좋다. 표 1은 MS-COCO 2017 검증 세트의 캡션 5천 개로 $512\times512$ 이미지를 생성한 결과 중 주요 비교 행을 보여준다. InstaFlow는 1스텝을 사용했고 나머지 행은 8스텝 DPM++ 조건이다.

| 모델 | FID ↓ | CLIP ↑ | TFLOPs | GPU 지연 시간 (ms) | 휴대전화 지연 시간 (ms) |
|---|---:|---:|---:|---:|---:|
| SnapFusion | 24.20 | 0.300 | 4.0 | 185 | — |
| InstaFlow (1스텝) | 29.30 | 0.283 | 0.8 | 40 | — |
| SD UNet | 24.64 | 0.300 | 10.8 | 454 | 3968 |
| SD UNet + Clockwork | 24.11 | 0.295 | 7.3 | 341 | 3176 |
| Efficient UNet | 24.22 | 0.302 | 9.5 | 330 | 1960 |
| Efficient UNet + Clockwork | 23.21 | 0.296 | 5.9 | 213 | 1196 |
| Distilled Efficient UNet | 25.75 | 0.297 | 4.7 | 240 | 980 |
| Distilled Efficient UNet + Clockwork | 24.45 | 0.295 | 2.9 | 154 | 598 |

지연 시간은 텍스트 인코딩과 [VAE](/posts/auto-encoding-variational-bayes/) 디코딩을 제외한 잠재 변수 생성 구간의 시간이다. GPU 시간은 NVIDIA RTX 3080에서 PyTorch 벤치마크 도구로 측정했고, 휴대전화 측정에는 Samsung Galaxy S23을 사용했다. FLOPs는 DeepSpeed로 추정했다. 논문 그림 1의 GPU 시간 비교에서는 가이던스를 증류한 모델에 배치 크기 1을, 분류기 없는 가이던스를 실행한 모델에 배치 크기 2를 사용했다. 논문은 [SnapFusion](/posts/snapfusion-text-to-image-diffusion-model-on-mobi/)과 1스텝 InstaFlow의 품질 점수를 각 원 논문에서 가져왔고, 지연 시간과 연산량을 측정하기 위해 해당 아키텍처를 구현했다.

세 백본에서 Clockwork를 적용하면 FID와 CLIP 점수가 함께 낮아졌다. 증류형 백본에서도 FLOPs가 38% 줄어 이미 경량화한 모델에서 추가로 연산을 절감했다. 증류형에 Clockwork를 더한 모델은 SnapFusion보다 적은 연산으로 더 빨리 실행됐고, SnapFusion은 이 모델보다 낮은 FID와 높은 CLIP 점수를 기록했다. 1스텝 InstaFlow는 표에서 연산량과 GPU 지연 시간이 가장 작았으며, FID와 CLIP은 세 Clockwork 조합보다 불리했다.

MS-COCO 2014 검증 세트의 캡션 3만 개를 사용한 표 2에서도 세 백본의 적용 전후 지표가 같은 방향으로 변했다. 이 평가에서는 FID 계산 전에 이미지를 $256\times256$으로 리사이즈했다. 아래 행의 스텝 조건과 모델별 TFLOPs는 표 1과 같다.

| 모델 | FID ↓ | CLIP ↑ |
|---|---:|---:|
| SnapFusion | 14.00 | 0.300 |
| InstaFlow (1스텝) | 20.00 | — |
| SD UNet | 12.77 | 0.296 |
| SD UNet + Clockwork | 12.27 | 0.291 |
| Efficient UNet | 12.33 | 0.296 |
| Efficient UNet + Clockwork | 11.14 | 0.290 |
| Distilled Efficient UNet | 13.92 | 0.292 |
| Distilled Efficient UNet + Clockwork | 12.37 | 0.291 |

## Plug-and-Play의 DDIM 역전과 생성에 쓰는 항등 어댑터

Plug-and-Play(PnP)는 원본 이미지를 [DDIM](/posts/ddim/)으로 역전(inversion)하면서 일부 시점의 합성곱 특징과 어텐션 정보를 저장한다. 목표 프롬프트로 이미지를 생성할 때 대응하는 시점에 이 정보를 주입해 원본의 의미와 구조를 유지한다. 기본 설정에서 역전은 1,000스텝, 생성은 50스텝이므로 역전 구간에서 U-Net을 반복 실행하는 비용이 크다. 저자들은 SD UNet을 사용한 PnP의 역전과 생성 양쪽에 클록 2와 항등 어댑터를 적용했다.

ImageNet-R-TI2I의 실제 이미지 평가에는 10개 클래스의 클래스당 이미지 3개와 프롬프트 템플릿 5개를 조합한 150쌍을 사용했다. CLIP은 편집 결과와 목표 프롬프트의 정합도를, DINO 자기 유사도 거리(self-similarity distance)는 원본과 편집 결과 사이의 구조 차이를 측정한다. 그림 6 오른쪽의 정량 비교 캡션은 DDIM 역전 스텝 수로 25·50·100·500·1,000을 제시한다. 이 비교에서는 역전이 25스텝일 때 생성도 25스텝이고, 나머지 설정의 생성은 50스텝이다.

PnP 기본 설정에서 Clockwork는 연산량을 33% 줄였고 CLIP 점수를 높였다. 같은 설정의 DINO 지표에 대해 논문 5.3절은 소폭 악화를 보고한다. 낮을수록 좋은 DINO 거리를 그린 그림 6 오른쪽 아래에서는 각 곡선의 맨 오른쪽 점을 비교했을 때 Clockwork 쪽이 더 낮게 표시된다.

5.3절에 따르면 그림 6 왼쪽의 정성 비교는 첫 열의 역전 25스텝 예시를 포함해 생성 스텝을 50으로 고정했다. 저자들은 역전 스텝이 많을 때 기준 결과와의 차이가 작고 지연 시간이 약 25% 줄었다고 보고했다. 이 지연 시간에는 DDIM 역전과 생성 양쪽의 U-Net 순전파가 포함된다. 역전 스텝을 줄인 예시에서는 기준 결과와 다른 편집 결과가 나타났다.

## 어댑터의 연속 배치와 U-Net 분기점에 따른 품질 변화

표 3의 구성 요소 비교(ablation)는 MS-COCO 2017-5K에서 Efficient UNet으로 $512\times512$ 이미지를 생성한 결과다. 모든 행의 샘플링은 8스텝이다. GFLOPs는 U-Net 순전파 한 번 기준이며, 기준 행은 전체 패스의 비용, 나머지 행은 해당 설정의 어댑터 패스 비용이다. 스케줄 행의 집합은 어댑터를 적용한 위치를 나타낸다.

| 비교 | 설정 | FID ↓ | CLIP ↑ | GFLOPs/패스 |
|---|---|---:|---:|---:|
| 기준 | Efficient UNet 전체 패스 | 24.22 | 0.302 | 1187 |
| 어댑터 | 항등 사상 | 24.36 | 0.290 | 287 |
| 어댑터 | ResNet (14M 파라미터) | 23.21 | 0.296 | 301 |
| 어댑터 | UNet (152M 파라미터) | 23.18 | 0.296 | 324 |
| 어댑터 | UNet-light (3M 파라미터) | 23.87 | 0.294 | 289 |
| 스케줄 | 교대 $\{2,4,6,8\}$ | 23.21 | 0.296 | 301 |
| 스케줄 | 연속 $\{5,6,7,8\}$ | 28.07 | 0.286 | 301 |
| 스케줄 | 연속 $\{3,4,5,6\}$ | 33.10 | 0.271 | 301 |
| 분기점 | 스테이지 1 ($32\times32$) | 23.21 | 0.296 | 301 |
| 분기점 | 스테이지 2 ($16\times16$) | 24.49 | 0.296 | 734 |

항등 어댑터는 패스당 비용이 가장 낮지만 이 생성 조건에서는 학습형 ResNet보다 FID와 CLIP이 불리했다. 더 큰 UNet 어댑터는 ResNet과 CLIP이 같고 FID가 근접했지만 패스당 비용이 더 컸다. 어댑터를 쓰는 네 스텝의 위치만 바꾸자, 두 연속 배치 모두 교대 배치보다 FID가 높아지고 CLIP 점수는 낮아졌다. 저자들은 근사 오차의 전파를 가능한 설명으로 제시한다. 분기점을 첫 번째 다운샘플링 뒤에서 두 번째 다운샘플링 뒤로 옮기면 매번 계산하는 U-Net 구간이 늘어난다. 이 비교에서는 패스당 연산량이 늘고 FID도 악화돼 첫 번째 분기점을 채택했다.

같은 백본과 클록 2에서 학습 방식을 비교한 그림 7에서는 추론을 6·8·16스텝으로 실행할 때 교사 궤적 전개와 전방 확산 기반 증류의 성능이 비슷했다. 4스텝에서는 궤적 전개로 학습한 쪽의 FID와 CLIP이 더 좋았다. 저자들은 이 차이의 원인을 열린 문제로 남겼다. 학습형 어댑터가 보는 연속 스텝의 특징은 샘플러와 스텝 간격에 따라 달라지므로, 학습 때 정한 스케줄러나 스텝 수를 크게 바꾸면 성능이 달라질 수 있다. [ViT](/posts/image-is-worth-16x16-words-transformers-for-imag/) 기반 확산 모델에 같은 방식의 재사용을 적용할 수 있는지도 열린 문제다.
