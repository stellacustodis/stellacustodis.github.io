---
title: "Diffusion Models in Vision: A Survey"
seo_title: "비전 확산 모델 서베이 논문 리뷰: DDPM·NCSN·SDE 비교"
date: 2026-11-28 13:18:02 +0900
permalink: /posts/diffusion-models-in-vision-a-survey/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, score-matching, image-synthesis, sampling]
description: "DDPM, NCSN, 역시간 SDE가 학습하는 양과 샘플링 갱신을 비교하고, 비전 과제의 조건화와 반복 추론 비용을 줄이는 설계를 살펴본다."
related: [ddpm, improved-ddpm, ddim, score-sde, ldm]
paper:
  authors: "Florinel-Alin Croitoru, Vlad Hondru, Radu Tudor Ionescu, Mubarak Shah"
  venue: "IEEE TPAMI 2023"
  institutions: ["University of Bucharest", "University of Central Florida"]
  arxiv: "https://arxiv.org/abs/2209.04747v6"
---

## 순방향 확산과 역방향 생성

확산 모델(diffusion model)은 순방향 과정에서 데이터에 노이즈를 더하고, 그 변화를 되돌리는 역방향 과정을 학습해 노이즈에서 새 표본을 생성한다. 이 서베이는 가우시안 역전이를 학습하는 [DDPM](/posts/ddpm/), 노이즈 수준별 로그 밀도의 기울기를 학습하는 [NCSN](/posts/ncsn/), 두 접근을 연속 시간에서 다루는 확률미분방정식을 정리한다. 세 정식화의 차이는 어떤 양을 학습하고 그 예측을 샘플링 갱신에 어떻게 사용하는지에서 드러난다.

## DDPM의 순방향 직접 샘플링과 가우시안 역전이

잡음 제거 확산 확률 모델(denoising diffusion probabilistic model, DDPM)은 비평형 열역학에서 출발한 Sohl-Dickstein 등의 확산 과정을 따른다. 깨끗한 이미지 $x_0$를 $\mathbb R^d$의 벡터로 보면 $d$는 이미지 원소 수이고 $I$는 그 공간의 항등행렬이다. $T$는 확산 단계 수이고 $\beta_t$는 $t$단계의 순방향 분산을 정한다. 서베이는 분산 스케줄의 범위를 $0\le\beta_t<1$로 둔다. 식 (1)의 전이는 직전 상태에만 의존한다. 분산이 0인 단계에서는 직전 상태가 그대로 전달된다.

$$
p(x_t\mid x_{t-1})
=\mathcal N\!\left(x_t;\sqrt{1-\beta_t}\,x_{t-1},\,\beta_t I\right),
\qquad t=1,\ldots,T.
$$

$\alpha_t=1-\beta_t$, $\hat\beta_t=\prod_{i=1}^{t}\alpha_i$로 두고, 빈 곱인 $\hat\beta_0$는 1로 둔다. 식 (1)을 단계마다 전개하면 $x_0$에 곱해지는 계수는 $\sqrt{\hat\beta_t}$다. 직전 단계까지 쌓인 분산 계수 $1-\hat\beta_{t-1}$에 $\alpha_t$를 곱하고 새 분산 $\beta_t$를 더하면 $1-\hat\beta_t$가 된다. 이 평균과 공분산으로 식 (2)의 조건부 가우시안이 정해진다. 식 (3)은 표준 가우시안 표본 하나로 그 분포에서 $x_t$를 얻는 재매개변수화(reparameterization)다.

$$
x_t=\sqrt{\hat\beta_t}\,x_0+\sqrt{1-\hat\beta_t}\,z_t,
\qquad z_t\sim\mathcal N(0,I).
$$

학습에서는 $t$를 균등하게 뽑고 중간 상태를 거치지 않고도 입력 $x_t$와 회귀 목표 $z_t$를 얻는다. $z_t$는 $x_0$에서 $x_t$까지 누적된 섭동을 표준화한 값이다. $\hat\beta_T$가 0에 가까우면 $x_0$의 계수가 작아지고 공분산은 $I$에 가까워져 역방향 생성의 시작 분포로 $\pi(x_T)=\mathcal N(0,I)$를 쓸 수 있다. 서베이가 소개한 Ho 등의 설정은 $T=1000$이며, $\beta_t$는 $10^{-4}$에서 $2\cdot10^{-2}$까지 선형으로 증가한다.

### 순방향 경로 기댓값과 역전이별 KL 발산

생성 모델의 주변 우도(marginal likelihood) $p_\theta(x_0)$를 직접 구하려면 가능한 역방향 경로 $x_{1:T}$를 적분해야 한다. 부록 A의 식 (15) 마지막 줄은 이 적분을 순방향 경로 분포 $p(x_{1:T}\mid x_0)$에 대한 기댓값으로 나타낸다. 로그의 오목성을 이용한 젠센 부등식을 적용하고 부호를 바꾸면 식 (17)의 음의 로그 우도 상계를 얻는다.

$$
-\log p_\theta(x_0)
\le
\mathbb E_{x_{1:T}\sim p(\cdot\mid x_0)}
\left[\log\frac{p(x_{1:T}\mid x_0)}{p_\theta(x_{0:T})}\right].
$$

우변에 $\log p_\theta(x_0)$를 더하고 결합밀도를 분해하면, 상계와 음의 로그 우도의 차이는 $\mathrm{KL}\!\left(p(x_{1:T}\mid x_0)\,\|\,p_\theta(x_{1:T}\mid x_0)\right)$가 된다. 고정된 순방향 경로 분포와 모델의 경로 사후분포 사이의 KL 발산이 상계의 간극을 결정한다.

부록 A의 식 (18)–(23)은 두 경로의 마르코프 성질을 이용해 상계를 분해한다. 전이 확률의 곱에 로그를 취한 뒤 $t\ge 2$에서 베이즈 규칙을 적용하면, $p(x_t\mid x_{t-1})$는 $x_0$에 조건화된 역전이 $p(x_{t-1}\mid x_t,x_0)$와 주변밀도의 비 $p(x_t\mid x_0)/p(x_{t-1}\mid x_0)$의 곱이 된다. 이 비의 로그를 더하면 중간 단계의 주변밀도가 소거된다. 식 (4)의 세 항을 순방향 기댓값까지 명시해 쓰면 다음과 같다.

$$
\begin{aligned}
\mathcal L_{\mathrm{vlb}}(x_0)
={}&\mathbb E_{x_1\sim p(\cdot\mid x_0)}
       [-\log p_\theta(x_0\mid x_1)]\\
&+\mathrm{KL}\!\left(p(x_T\mid x_0)\,\|\,\pi(x_T)\right)\\
&+\sum_{t=2}^{T}\mathbb E_{x_t\sim p(\cdot\mid x_0)}
  \left[\mathrm{KL}\!\left(
    p(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)
  \right)\right].
\end{aligned}
$$

첫째 항은 마지막 역전이의 복원 비용이다. 둘째 항은 순방향 끝점의 조건부 분포와 생성의 시작 분포 사이의 KL 발산이며, 스케줄과 $\pi$가 고정되어 있으면 $\theta$에 의존하지 않는다. 셋째 항은 모델의 역전이를 순방향 과정에서 계산한 사후분포에 맞춘다. 학습할 때는 $x_0$를 알고 있으므로 $p(x_{t-1}\mid x_t,x_0)$를 가우시안 목표로 쓸 수 있다. 생성할 때 모델이 받는 정보는 현재 상태 $x_t$와 단계 $t$다.

### 고정 공분산과 노이즈 예측 오차

부록 B는 모델의 역전이 공분산을 단계별 $\sigma_t^2 I$로 고정한다. 서베이가 소개한 설정은 $\sigma_t^2=\beta_t$다. 식 (24)에서 $t\ge 2$인 역전이의 KL 발산은 실제 순방향 사후평균 $\tilde\mu$와 모델 평균 $\mu_\theta$의 가중 제곱거리, 그리고 $\theta$에 무관한 항의 합이다. 식 (25)와 (26)은 두 평균을 같은 형태로 쓰고 각각 $z_t$와 그 예측값 $z_\theta(x_t,t)$를 넣는다. 두 평균의 차에서 공통 입력 $x_t$를 소거하면 식 (27)에 나타난 매개변수 의존 항을 얻는다.

$$
\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\hat\beta_t)}
\left\|z_t-z_\theta(x_t,t)\right\|_2^2.
$$

앞의 계수는 같은 노이즈 예측 오차도 단계마다 손실에 다르게 반영한다. Ho 등의 단순화된 목적함수인 식 (6)과 (28)은 이 가중치를 제거하고, $1,\ldots,T$에서 균등하게 뽑은 단계의 노이즈 예측 제곱오차를 평균한다. 이 회귀 목표에는 $t=1$도 포함된다.

생성에서는 노이즈 예측값을 식 (5)에 넣어 역전이 평균을 계산한다. 알고리즘 1은 $t>1$에서 이 평균에 표준편차 $\sigma_t$의 가우시안 섭동을 더해 다음 상태를 만든다.

$$
\mu_\theta(x_t,t)=
\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{1-\alpha_t}{\sqrt{1-\hat\beta_t}}\,z_\theta(x_t,t)\right).
$$

```text
x_T를 표준 가우시안에서 뽑는다.
t = T, ..., 1에 대해:
    현재 x_t와 t로 노이즈를 예측하고 식 (5)의 평균을 계산한다.
    t > 1이면 새 표준 가우시안 z를 뽑고, t = 1이면 z를 0으로 둔다.
    x_{t-1}에 평균과 σ_t · z의 합을 저장한다.
x_0을 반환한다.
```

$\sigma_t^2=\beta_t$를 택한 경우 무작위 갱신의 계수는 $\sqrt{\beta_t}$다.

## NCSN의 잡음 제거 스코어 매칭과 랑주뱅 샘플링

스코어(score)는 입력에 대한 로그 밀도의 기울기 $\nabla_x\log p(x)$다. 식 (7)의 랑주뱅 동역학(Langevin dynamics)은 현재 상태를 스코어 방향으로 이동시키면서 가우시안 노이즈를 더한다. 갱신 크기 $\gamma$는 이동에 $\gamma/2$, 노이즈에 $\sqrt{\gamma}$로 들어간다. 원래 데이터 밀도의 스코어를 모르면 식 (8)의 직접적인 회귀 목표를 계산할 수 없다. Song과 Ermon은 데이터가 저차원 다양체(manifold)에 놓이면 스코어 추정도 불안정해질 수 있다고 지적했다.

노이즈 조건부 스코어 네트워크(noise-conditioned score network, NCSN)는 $0<\sigma_1<\cdots<\sigma_T$의 여러 수준에서 데이터를 섭동하고 하나의 네트워크 $s_\theta$에 노이즈 수준을 함께 입력한다. 이 절에서 $x$는 깨끗한 샘플이고 $x_t\mid x\sim\mathcal N(x,\sigma_t^2 I)$다. 학습 시에는 깨끗한 샘플과 섭동한 샘플을 모두 알고 있으므로 식 (9)의 조건부 스코어를 계산할 수 있다.

$$
\nabla_{x_t}\log p_{\sigma_t}(x_t\mid x)
=-\frac{x_t-x}{\sigma_t^2}.
$$

섭동된 주변밀도 $p_{\sigma_t}(x_t)=\int p_{\sigma_t}(x_t\mid x)\,p(\mathrm dx)$를 $x_t$로 미분하고 $p_{\sigma_t}(x_t)$로 나누면, 주변 스코어는 $x_t$가 주어졌을 때 가능한 깨끗한 $x$에 대해 조건부 스코어를 평균한 값이 된다. 따라서 관측한 $(x,x_t)$ 쌍으로 잡음 제거 스코어 매칭(denoising score matching)의 제곱오차를 최소화하면, $x_t$를 받는 예측기가 근사하는 양은 섭동된 주변밀도의 스코어다. 식 (11)에서 $\lambda(\sigma_t)$는 노이즈 수준별 손실의 가중치다.

$$
\mathcal L_{\mathrm{dsm}}=
\frac{1}{T}\sum_{t=1}^{T}\lambda(\sigma_t)
\mathbb E_{x\sim p}
\mathbb E_{x_t\sim p_{\sigma_t}(\cdot\mid x)}
\left\|s_\theta(x_t,\sigma_t)+\frac{x_t-x}{\sigma_t^2}\right\|_2^2.
$$

DDPM의 노이즈 예측도 같은 관계로 해석할 수 있다. 식 (2)의 조건부 가우시안을 로그 미분하고 식 (3)을 대입하면, 섭동 분산이 양수인 단계에서 조건부 스코어는 $-z_t/\sqrt{1-\hat\beta_t}$가 된다. 노이즈 예측값에 같은 계수를 적용하면 해당 단계의 주변 스코어 추정값을 얻는다.

알고리즘 2의 어닐링 랑주뱅 동역학(annealed Langevin dynamics)은 표준 가우시안에서 초기 상태를 뽑고, 큰 $\sigma_T$부터 작은 $\sigma_1$까지 내려오며 각 수준에서 $N$번 갱신한다. $x_t^{(i)}$를 수준 $t$에서 $i$번째 갱신을 마친 상태로 쓰면 한 번의 갱신은 다음과 같다.

$$
x_t^{(i)}
=x_t^{(i-1)}
+\frac{\gamma_t}{2}s_\theta(x_t^{(i-1)},\sigma_t)
+\sqrt{\gamma_t}\,\omega,
\qquad \omega\sim\mathcal N(0,I).
$$

매 갱신에서 $\omega$를 새로 뽑고, 각 수준의 마지막 상태 $x_t^{(N)}$를 다음 수준의 초기 상태로 넘긴다. 이 알고리즘은 표본 하나를 만들 때 스코어를 $TN$번 평가한다.

## 역시간 SDE의 스코어 보정과 수치 적분

확률미분방정식(stochastic differential equation, SDE) 정식화에서는 $t\in[0,T]$가 연속이고 $p_t$는 그 시간의 상태 밀도다. 식 (12)의 순방향 과정에서 드리프트(drift) $f(x,t)$는 평균적인 상태 변화를, 시간에 따른 확산 계수 $\sigma(t)$는 브라운 운동(Brownian motion) 증분의 크기를 정한다. 서베이는 이 두 함수를 고르는 틀 안에 DDPM과 NCSN의 확산 과정을 놓는다. 식 (13)은 역방향 드리프트에 $p_t$의 스코어를 넣는다.

$$
\partial x=
\left[f(x,t)-\sigma(t)^2\nabla_x\log p_t(x)\right]\partial t
+\sigma(t)\,\partial\hat\omega.
$$

$\hat\omega$는 시간을 $T$에서 0으로 거슬러 갈 때의 브라운 운동이다. 알고리즘 3의 오일러–마루야마(Euler–Maruyama) 갱신은 음의 시간 간격 $\Delta t<0$으로 드리프트에 적분을 적용한다. $s_\theta$를 스코어 추정값으로 넣으면 스코어 항은 상태를 $+\sigma(t)^2|\Delta t|\,s_\theta(x,t)$만큼 이동시킨다. 무작위 증분은 새 표준 가우시안 표본에 $\sigma(t)\sqrt{|\Delta t|}$를 곱해 얻는다. 고정 간격으로 0에 정확히 도달하려면 $T/|\Delta t|$가 정수여야 한다.

식 (14)는 식 (11)의 노이즈 수준별 평균을 연속 시간에 대한 기댓값으로 바꾼다. $t$를 $[0,T]$에서 균등하게 뽑고, $p_t(x_t\mid x_0)$에서 만든 입력의 조건부 스코어를 가중 회귀한다. 시간에만 의존하는 확산 계수와 상태에 대해 아핀(affine)인 드리프트를 쓰면 이 전이분포는 가우시안이므로 조건부 스코어를 계산할 수 있다. 전이분포의 스코어를 구하기 어려운 경우에 서베이는 슬라이스 스코어 매칭(sliced score matching)을 대안으로 소개한다.

연속 시간에서 학습한 스코어는 여러 수치 샘플러에 사용할 수 있다. 예측자–보정자(predictor–corrector) 샘플러는 역시간 SDE의 수치 갱신에 랑주뱅 동역학 같은 스코어 기반 보정을 이어 붙인다. 확률 흐름을 나타내는 상미분방정식(ordinary differential equation, ODE)을 이용하면 초기 상태가 주어졌을 때 결정론적으로 샘플링할 수 있다. Huang 등은 역방향 SDE의 주변 우도 하계와 스코어 기반 학습의 관계를 보이고 CIFAR-10과 MNIST에서 이미지 생성 실험을 수행했다.

## 잠재변수·가역 변환·생성 순서로 비교한 생성 모델

| 생성 모델 계열 | 확산 모델과 공유하는 계산 또는 설계상의 차이 |
|---|---|
| 변분 오토인코더(variational autoencoder, VAE) | 잠재변수를 두고 로그 우도 하계로 학습한다는 점이 DDPM과 연결된다. VAE의 학습 가능한 인코더는 원본 정보를 잠재 표현에 담는다. 기본 픽셀 DDPM의 고정된 순방향 전이는 원본과 같은 크기의 상태를 만들며 끝점으로 갈수록 원본 신호를 약화한다. |
| 자기회귀 모델(autoregressive model) | 이미지를 순서가 있는 원소의 열로 보고 앞서 생성한 원소에 조건화한다. ImageBART는 이 계산을 다항 확산의 개별 역전이에 넣고, 역과정에서 직전에 얻은 상태의 전역 정보를 자기회귀 모델에 제공한다. |
| 정규화 흐름(normalizing flow) | 결정론적 가역 변환과 계산 가능한 야코비안 행렬식으로 우도를 구한다. 두 계열을 연결하는 DiffFlow는 순방향과 역방향을 모두 학습 가능한 확률적 과정으로 둔다. |
| 에너지 기반 모델(energy-based model, EBM) | 비정규화 밀도의 정규화 상수는 로그 밀도를 입력으로 미분할 때 사라진다. 스코어 매칭과 스코어 기반 샘플링을 함께 쓰는 NCSN이 이 계열과 연결된다. |
| 생성적 적대 신경망(generative adversarial network, GAN) | 서베이는 GAN의 모드 붕괴(mode collapse) 문제와 확산 모델의 표본 다양성을 비교한다. 확산에서는 역전이마다 네트워크를 다시 평가해야 하므로 반복 갱신이 추론 비용에 영향을 준다. |

## 비전 과제별 역과정의 조건

서베이 표 1에서 비조건부 이미지 생성과 여러 조건부 과제를 보여 주는 여덟 사례를 발췌했다. 표는 과제, 잡음 제거 조건, 기반 구조, 데이터셋을 함께 기록한다. 대괄호의 번호는 서베이 참고문헌을 가리킨다.

| 연구 | 과제 | 잡음 제거 조건 | 기반 구조 | 데이터셋 |
|---|---|---|---|---|
| Austin 등 [78] | 이미지 생성 | 비조건부 | D3PM | CIFAR-10 |
| Ho와 Salimans [77] | 조건부 이미지 생성 | 비조건부, 분류기 없는 유도 | ADM | ImageNet 64×64, ImageNet 128×128 |
| Saharia 등 [12] | 텍스트→이미지 생성 | 텍스트 | Imagen | MS-COCO, DrawBench |
| Saharia 등 [18] | 초해상도 | 이미지 | DDPM++ | FFHQ, CelebA-HQ, ImageNet-1K |
| Lugmayr 등 [29] | 인페인팅 | 비조건부 | DDPM | CelebA-HQ, ImageNet |
| Amit 등 [42] | 이미지 분할 | 이미지 | Improved DDPM | Cityscapes, Vaihingen, MoNuSeg |
| Chung과 Ye [127] | 의료 영상 생성 | 측정값 | NCSN++ | fastMRI knee |
| Yang 등 [133] | 비디오 생성 | 비디오 표현 | RVD | BAIR, KTH Actions, Simulation, Cityscapes |

Dhariwal 등의 분류기 유도(classifier guidance)는 샘플링 도중 분류기의 기울기를 사용한다. Ho와 Salimans의 분류기 없는 유도(classifier-free guidance)는 한 모델에서 조건을 준 경우와 비운 경우를 함께 학습한 뒤 두 예측을 결합한다. 텍스트 조건을 전달하는 구조도 모델마다 다르다. [Imagen](/posts/photorealistic-text-to-image-diffusion-models-wi/)은 텍스트 임베딩을 조건으로 저해상도 이미지에서 고해상도 이미지로 이어지는 확산 모델을 구성한다. VQ-Diffusion은 이미지를 이산 토큰으로 표현하고 캡션 임베딩으로 잡음 제거를 조건화한다. 순방향 확산에서는 일부 토큰을 마스크 토큰으로 바꾼다. Rombach 등의 잠재 확산 모델(latent diffusion model, [LDM](/posts/ldm/))은 오토인코더의 잠재 공간에서 순방향과 역방향을 계산하고 교차 어텐션(cross-attention)으로 조건을 전달한다.

![서로 다른 텍스트 프롬프트로 생성한 Stable Diffusion 이미지 예시](/assets/img/posts/diffusion-models-in-vision-a-survey/fig2.jpg){: w="800" }
_그림 2. 서베이 저자들이 Stable Diffusion으로 생성한 정성 예시. 프롬프트에는 컴퓨터로 이메일을 읽는 토끼와 테니스를 치는 곰 우주비행사 등이 포함된다._

이미지→이미지 변환에서는 입력에서 어떤 정보를 보존할지가 중요하다. Palette는 색상화, 인페인팅(inpainting), 이미지 바깥 영역 확장, JPEG 복원에 같은 틀을 적용했다. 해당 연구의 $L_1$과 $L_2$ 비교에서 $L_2$로 학습한 모델이 더 다양한 표본을 생성했다. 국소 편집 연구에서는 원본과 편집 결과를 마지막에 합성했을 때 전체 이미지의 일관성이 떨어지는 사례가 있었다. Blended Diffusion은 역전이마다 마스크를 적용하고 해당 단계만큼 노이즈를 더한 원본을 합친다. RePaint는 표 1에서 비조건부로 분류된 DDPM으로 미관측 영역을 갱신하면서 관측 영역은 입력에서 얻은 표본으로 채운다. 이 갱신에서 빈 영역의 구조가 맞아도 의미가 어긋나는 사례가 있어, 같은 구간을 다시 섭동하고 복원하는 반복을 추가했다.

표 1에서 의료 영상 생성으로 분류된 Chung과 Ye의 연구는 가속 MRI의 측정값에서 영상을 복원한다. 비조건부로 학습한 스코어 모델의 예측자–보정자 갱신에 관측값과의 일관성을 맞추는 연산을 결합한다. 분할에서는 Amit 등의 사례처럼 분할 지도를 생성할 수도 있고, 잡음 제거기의 특징으로 픽셀을 분류할 수도 있다. Baranchuk 등은 U-Net 디코더의 여러 해상도에서 특징을 꺼내 같은 크기로 맞춘 뒤 픽셀 분류에 사용했고, 역방향 후반의 특징이 분할에 유용하다고 보고했다. 의료 영상 이상 탐지에 적용된 또 다른 방식은 정상 영상에 해당하는 복원 결과를 만든 뒤 입력과의 차이로 이상 영역 후보를 찾는다.

비디오에서는 조건이 프레임 사이의 문맥을 전달한다. Yang 등은 합성곱 순환 신경망의 문맥 벡터로 역과정을 조건화했다. 이 연구의 비교 실험에서는 프레임 잔차를 예측했을 때 다음 프레임 전체를 예측했을 때보다 좋은 결과를 얻었다. Harvey 등은 학습할 때 조건으로 줄 프레임과 잡음 제거할 프레임을 무작위로 골랐다. 긴 비디오를 생성할 때 유리한 샘플링 방식은 데이터셋에 따라 달랐다. 비디오 이외의 응용에서 PVD는 점과 복셀을 결합한 표현에 확산을 적용해 [ShapeNet](/posts/shapenet-an-information-rich-3d-model-repository/)과 PartNet에서 3D 형상 생성과 완성을 다뤘다. Zimmermann 등은 ODE 표현으로 클래스별 조건부 우도를 계산해 우도가 가장 큰 클래스를 고르는 분류 방식을 제시했다.

## 샘플링 비용을 바꾸는 전이·수치해법·표현 공간

| 설계 요소 | 서베이가 정리한 접근과 관찰 |
|---|---|
| 분산 스케줄과 역전이 | Nichol 등은 저해상도에서 선형 스케줄이 순방향 후반의 정보를 너무 빨리 없애는 문제를 지적했다. 스케줄을 바꾸고 역전이 분산을 학습했으며, 서베이는 이 연구에서 약 50단계 샘플링이 가능했다고 정리한다. DDIM은 비마르코프 순방향 과정을 사용해 생성 경로를 다시 구성하며, 보고된 이미지 생성 실험에서 품질 변화가 작은 상태로 샘플링을 단축했다. |
| 수치해법 | Karras 등은 보고된 실험에서 Heun 방법으로 프레셰 인셉션 거리(Fréchet Inception Distance, FID)를 유지하면서 신경망 평가 횟수를 줄였다. Liu 등은 일반적인 ODE 수치법을 적용했을 때 기존 접근보다 생성 품질이 낮아지는 사례를 보고했다. 이들은 상태를 옮기는 연산을 바꿔 갱신 결과가 목표 다양체에 가까워지도록 했다. |
| 증류 | Salimans와 Ho는 학생 모델이 결정론적 DDIM 교사의 연속 두 단계를 한 번에 수행하도록 학습했다. 서베이는 비조건부 및 클래스 조건부 이미지 생성을 다룬 이 연구에서 증류를 반복해 샘플링을 8192단계에서 4단계까지 줄였다고 정리한다. |
| 확산이 일어나는 표현 공간 | 잠재 확산은 오토인코더가 만든 표현에서 잡음 제거기를 반복 호출한다. Bond-Taylor 등의 이산 확산도 벡터 양자화로 압축한 공간에서 역과정을 계산한다. 압축 표현에서 반복 연산을 수행하는 설계에는 이미지와 잠재 표현 사이의 변환이 들어간다. |
| 역과정의 시작 상태 | Chung 등 [26]의 CCDF는 조건부 복원에서 입력을 섭동해 얻은 중간 상태부터 역과정을 실행한다. 비조건부 생성에서 순방향 과정을 일찍 끝내면 해당 시점의 분포를 표준 가우시안으로 근사하기 어려울 수 있다. Zheng 등은 이 중간 분포에 맞춘 별도의 생성 분포를 사용한다. |

스텝 수는 역과정에서 상태를 갱신하는 횟수다. 보정이나 중간 평가를 수행하면 한 스텝에 신경망을 여러 번 호출할 수 있고, 실제 생성 시간에는 각 호출에서 처리하는 표현의 크기도 영향을 준다. 표의 스텝 수와 품질 보고는 각 연구의 생성 설정에 속하므로, 비용을 비교할 때는 스텝 수와 신경망 평가 횟수를 구분하고 해당 설정의 생성 품질을 함께 봐야 한다.

서베이는 반복 추론을 주요 한계로 꼽고, 큰 스텝에서도 품질을 유지하는 갱신 규칙을 후속 연구로 제안한다. Ramesh 등의 모델은 이미지에 읽을 수 있는 글자를 그리는 데 어려움을 보였다. 해당 연구의 저자들은 사용한 [CLIP](/posts/transferable-visual-models-from-natural-language/) 임베딩에 철자 정보가 없다는 점을 원인으로 제시했다. 비디오에서는 긴 구간의 시간 관계와 객체 간 상호작용을 유지하는 문제가 남는다. 서베이는 장기 비디오 모델링과 함께 잡음 제거기의 표현을 판별 과제에 직접 활용하거나 생성 표본으로 학습 데이터를 보강하는 방향을 제안한다.
