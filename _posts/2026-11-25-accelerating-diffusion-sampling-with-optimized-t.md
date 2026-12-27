---
title: "Accelerating Diffusion Sampling with Optimized Time Steps"
seo_title: "확산 시간 격자 최적화 논문 리뷰: 적은 스텝의 샘플링 품질 높이기"
date: 2026-11-25 21:19:41 +0900
permalink: /posts/accelerating-diffusion-sampling-with-optimized-t/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, ode-solvers, sampling-schedules, inference]
description: "역방향 확산 ODE의 적분 가중치로 샘플링 시간 격자를 사전 최적화한다. 논문의 5 NFE 실험에서는 픽셀·잠재 확산 모델의 FID가 개선됐다."
related: [dpm-solver, dit]
paper:
  authors: "Shuchen Xue, Zhaoqiang Liu, Fei Chen, Shifeng Zhang, Tianyang Hu, Enze Xie, Zhenguo Li"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Chinese Academy of Sciences", "University of Electronic Science and Technology of China", "Huawei Noah's Ark Lab"]
  arxiv: "https://arxiv.org/abs/2402.17376"
  code: "https://github.com/scxue/DM-NonUniform"
---

## 반 로그 신호 대 잡음비로 쓴 역방향 ODE

확산 모델에서 신경망을 다섯 번 호출할 때, 같은 솔버를 써도 어느 시점에 호출하느냐에 따라 생성 품질이 달라진다. 이 논문은 역방향 상미분방정식(ODE)을 푸는 솔버와 시작·종료 시점을 고정하고, 각 시점의 예측 오차가 최종 결과에 전달되는 정도를 근사해 중간 시점을 배치한다. 실험에서는 같은 호출 예산에서 균등 격자보다 낮은 FID를 얻는 경우가 많았다.

[DPM-Solver](/posts/dpm-solver/) 계열은 확산 ODE의 준선형 구조를 이용해 고차 적분법을 구성하고, UniPC는 예측기와 보정기(predictor–corrector)를 결합한다. 논문의 시간 격자 탐색은 사전 학습 모델과 솔버를 고정한 상태에서 수행한다. 솔버의 적분 가중치와 시간별 오차 척도로 전체 격자를 계산한 뒤, 생성에 필요한 신경망 평가를 그 격자에서 수행한다.

순방향 확산에서 깨끗한 데이터 $\mathbf{x}_0$가 주어졌을 때, 시점 $t$의 상태 $\mathbf{x}_t\in\mathbb{R}^D$는 $\mathcal N(\alpha_t\mathbf{x}_0,\sigma_t^2I)$를 따른다. 양의 스칼라 $\alpha_t$와 $\sigma_t$는 각각 신호와 잡음의 크기를 정하고, $q_t$는 $\mathbf{x}_t$의 주변분포다. 스코어 추정치 $\mathbf{s}_\theta(\mathbf{x},t)$를 쓰면 데이터 예측값은 $\mathbf{x}_\theta(\mathbf{x},t)=(\sigma_t^2\mathbf{s}_\theta(\mathbf{x},t)+\mathbf{x})/\alpha_t$이다. 잡음 예측 모델의 출력 $\boldsymbol\epsilon_\theta(\mathbf{x},t)$을 사용할 때는 $\mathbf{x}_\theta(\mathbf{x},t)=(\mathbf{x}-\sigma_t\boldsymbol\epsilon_\theta(\mathbf{x},t))/\alpha_t$로 변환한다.

반 로그 신호 대 잡음비(half log-SNR)를 $\lambda_t=\log(\alpha_t/\sigma_t)$로 두면, 데이터 예측값을 사용하는 역방향 ODE인 식 (6)은 다음과 같다.

$$
\frac{d\mathbf{x}_t}{dt}
=
\frac{d\log\sigma_t}{dt}\mathbf{x}_t
+\alpha_t\frac{d\lambda_t}{dt}\mathbf{x}_\theta(\mathbf{x}_t,t).
$$

$\mathbf{x}_t/\sigma_t$를 미분하면 선형항이 소거된다. 남은 항에는 $\alpha_t/\sigma_t=e^{\lambda_t}$와 $d\lambda_t/dt$가 들어가므로 적분 변수를 $t$에서 $\lambda$로 바꿀 수 있다. $\lambda_t$는 $t$에 대해 엄격히 감소하고 역함수 $t_\lambda$를 갖는다. 따라서 $T=t_0>\cdots>t_N=\epsilon>0$으로 샘플링하면 $\lambda_n:=\lambda_{t_n}$은 $\lambda_0<\cdots<\lambda_N$을 만족한다. 논문은 작은 $t$에서의 수치 문제를 피하기 위해 종료 시점 $\epsilon$을 양수로 고정한다.

$\boldsymbol f(\lambda)=\mathbf{x}_\theta(\mathbf{x}_{t_\lambda(\lambda)},t_\lambda(\lambda))$로 쓰면, 논문이 제시한 식 (6)의 해는 다음과 같다.

$$
\mathbf{x}_\epsilon
=
\frac{\sigma_\epsilon}{\sigma_T}\mathbf{x}_T
+\sigma_\epsilon\int_{\lambda_T}^{\lambda_\epsilon}
e^\lambda\boldsymbol f(\lambda)\,d\lambda.
$$

첫 항은 가우시안에서 뽑은 초기값 $\mathbf{x}_T$의 기여다. 식 (13)은 두 번째 항의 적분을 $[\lambda_{n-1},\lambda_n]$에 걸친 구간별 적분의 합으로 나눈다. 구간의 경계를 정하는 기준 격자는 식 (7)–(9)에서 비교한다. Uniform-$t$는 $t$를, uniform-$\lambda$는 $\lambda_t$를, EDM 격자는 $\kappa_t=\sigma_t/\alpha_t$의 $1/\rho$ 거듭제곱을 균등 분할한다. 논문이 소개한 EDM 설정은 $\rho=7$이다.

## 이전 데이터 예측값에 곱하는 구간별 적분 가중치

논문의 최적화는 과거 신경망 출력을 식 (10) 형태의 국소 다항식으로 결합하는 명시적(explicit) 솔버에 적용된다. $n$번째 구간 $[\lambda_{n-1},\lambda_n]$에서 이 다항식은 이전 $k_n$개 시점의 출력으로 $\boldsymbol f$를 근사한다.

$$
\boldsymbol{\mathcal P}_{n;k_n-1}(\lambda)
=
\sum_{j=0}^{k_n-1}
\ell_{n;k_n,j}(\lambda)\,\boldsymbol f(\lambda_{n-k_n+j}),
\qquad 1\le k_n\le n.
$$

$\ell_{n;k_n,j}$는 스칼라 다항식이고, 각 $\boldsymbol f(\lambda_{n-k_n+j})$는 데이터 예측 벡터다. 마지막 참조 시점은 구간의 왼쪽 끝인 $\lambda_{n-1}$이다. 3차 방법은 이력이 쌓이는 처음 두 구간에서 각각 1차, 2차를 쓰고 이후 3차를 쓸 수 있다.

식 (11)의 라그랑주 보간(Lagrange interpolation)은 각 과거 노드에서 해당 노드의 기저만 1이 되도록 구성한다. 식 (12)의 테일러 전개(Taylor expansion)는 $\lambda_{n-1}$을 중심으로 하며, DPM-Solver++처럼 도함수를 과거 신경망 출력으로 근사하면 식 (10)의 형태가 된다. 논문은 보정기와 2차 특수 처리를 제외한 UniPC의 예측 계수를 라그랑주 형태와 연결한다.

식 (14)에서는 적분 안의 $\boldsymbol f$를 구간별 다항식 $\boldsymbol{\mathcal P}_{n;k_n-1}$로 근사한다. 식 (15)는 그 다항식을 식 (10)의 합으로 풀어 쓴 형태다. 각 예측값은 적분 변수 $\lambda$에 대해 상수이므로, 식 (18)은 $e^\lambda$와 기저 다항식의 곱을 적분해 예측값에 곱할 스칼라 가중치를 구한다.

$$
w_{n;k_n,j}
=
\int_{\lambda_{n-1}}^{\lambda_n}
e^\lambda\ell_{n;k_n,j}(\lambda)\,d\lambda.
$$

격자가 바뀌면 새 적분 경계로 가중치를 계산한다. 기저가 과거 노드 간격에 의존하면 기저도 다시 계산한다. 예를 들어 1차 라그랑주 근사에서는 기저가 상수 1이므로 적분 경계만 바뀐다. 근사가 상수 함수 $\boldsymbol f$를 정확히 재현하면, 식 (19)에 따라 한 구간의 가중치 합은 $e^{\lambda_n}-e^{\lambda_{n-1}}$이다.

## 같은 예측 시점의 가중치 합과 오차 상계

식 (16)의 가중 이중합은 식 (28)에서도 근사해의 출발점으로 쓰인다. 하나의 신경망 출력이 여러 구간에 쓰이므로, 같은 시점 $i$를 참조하는 항들을 묶어 계수 $a_i$를 정의할 수 있다. 이 표기로 근사해 $\tilde{\mathbf{x}}_\epsilon$을 쓰면 다음과 같다.

$$
a_i
=
\sum_{\substack{1\le n\le N,\ 0\le j<k_n\\n-k_n+j=i}}
w_{n;k_n,j},
\qquad
\tilde{\mathbf{x}}_\epsilon
=
\frac{\sigma_\epsilon}{\sigma_T}\mathbf{x}_T
+\sigma_\epsilon\sum_{i=0}^{N-1}a_i\boldsymbol f(\lambda_i).
$$

식 (26)에서 노드의 함수값은 $\boldsymbol f(\lambda_i)=\mathbf{x}_\theta(\mathbf{x}_{t_i},t_i)$다. 식 (29)는 이 값을 공통 기준 벡터 $\mathbf{x}_0$와 예측 오차 $\boldsymbol\xi_i=\boldsymbol f(\lambda_i)-\mathbf{x}_0$의 합으로 바꾼다. 오차항을 분리하면 $\sigma_\epsilon\sum_{i=0}^{N-1}a_i\boldsymbol\xi_i$가 남는다. 식 (31)은 공통 벡터 항의 구간별 가중치 합을 식 (19)의 $e^{\lambda_n}-e^{\lambda_{n-1}}$로 바꾼다. 구간을 모두 더하면 내부 경계에서 항이 상쇄되어 $e^{\lambda_\epsilon}-e^{\lambda_T}$가 남는다.

식 (33)처럼 삼각부등식을 적용하면 오차항의 노름은 $\sigma_\epsilon\sum_{i=0}^{N-1}|a_i|\|\boldsymbol\xi_i\|$ 이하가 된다. 같은 예측 오차에 곱해지는 가중치는 부호가 다르면 상쇄될 수 있다. 그래서 각 가중치의 절댓값을 더하는 대신, 같은 시점을 참조하는 가중치를 먼저 더해 $|a_i|$를 구한다. 각 노드에서 $\|\boldsymbol\xi_i\|\le\tilde\eta\,\tilde\varepsilon_{t_i}$가 성립한다는 조건 아래, 식 (25)의 형태를 얻는다.

$$
\begin{aligned}
\|\tilde{\mathbf{x}}_\epsilon-\mathbf{x}_0\|
&\le
\left\|
\frac{\sigma_\epsilon}{\sigma_T}\mathbf{x}_T
+\sigma_\epsilon(e^{\lambda_\epsilon}-e^{\lambda_T})\mathbf{x}_0
-\mathbf{x}_0
\right\|\\
&\quad+\sigma_\epsilon\tilde\eta
\sum_{i=0}^{N-1}\tilde\varepsilon_{t_i}|a_i|.
\end{aligned}
$$

초기값 $\mathbf{x}_T$, 기준 벡터 $\mathbf{x}_0$와 양 끝점을 고정하면 첫 항은 내부 격자와 무관하다. 두 번째 항에서 $\tilde\varepsilon_{t_i}$는 시점별 예측 오차의 크기를 제어하고, $|a_i|$는 그 오차가 최종 근사해에 반영되는 정도를 나타낸다.

논문의 이론 상계에서 $P_0\in(0,1)$은 허용 실패 확률이며, $\tilde\eta=\eta\sqrt{(N+1)/P_0}$, $\tilde\varepsilon_t=\varepsilon_t\sigma_t^2/\alpha_t$이다. 가정 1은 각 격자점에서 주변 스코어 $\nabla_{\mathbf{x}}\log q_t$의 평균 제곱 추정 오차가 $\eta^2\varepsilon_t^2$ 이하라고 둔다. 식 (20)은 오차 노름이 $u>0$을 넘는 사건을 제곱 노름이 $u^2$을 넘는 사건으로 쓴다. 식 (21)은 마르코프 부등식으로 그 확률을 $q_t$에서의 평균 제곱 오차를 $u^2$로 나눈 값으로 상계한다. 식 (22)의 상계에 시점별 문턱 $u_t=\tilde\eta\,\varepsilon_t$를 대입하면 각 시점의 초과 확률은 최대 $P_0/(N+1)$이다. 합집합 상계(union bound)를 적용하면, 각 $\mathbf{x}_t$가 주변분포 $q_t$를 따를 때 $N+1$개 시점의 스코어 오차가 모두 각자의 문턱 이내일 확률은 적어도 $1-P_0$이다.

보조정리 1의 증명은 $(\alpha_t\mathbf{x}_0-\mathbf{x}_t)/\sigma_t^2$를 $\nabla_{\mathbf{x}}\log q_t(\mathbf{x}_t)$와 등치한다. 이 분수는 순방향 가우시안 $q_{0t}(\cdot\mid\mathbf{x}_0)$의 조건부 스코어다. $\mathbf{x}_t$가 주어졌을 때의 $\mathbf{x}_0$에 대해 이 조건부 스코어를 평균하면 주변 스코어를 얻는다. 따라서 식 (6) 앞의 데이터 예측 변환에 정확한 주변 스코어를 넣으면 $\mathbb E[\mathbf{x}_0\mid\mathbf{x}_t]$가 된다. 이 관계로 가정 1의 확률 상계를 데이터 예측값과 조건부 평균 사이의 오차에 적용할 수 있다. 식 (25)에서 참조하는 개별 $\mathbf{x}_0$에 대한 오차까지 제어하려면 조건부 평균과 개별 표본 사이의 편차도 제어해야 한다.

## 고정된 양 끝점 사이의 시간 격자 최적화

식 (35)는 상계에서 내부 격자에 따라 달라지는 부분을 대리 목적함수로 삼는다. 최적화 변수는 $N-1$개의 내부 노드이며, 솔버의 가중치와 시간별 오차 척도를 후보 격자마다 계산한다.

$$
\begin{aligned}
\min_{\lambda_1,\ldots,\lambda_{N-1}}
&\quad \sum_{i=0}^{N-1}\tilde\varepsilon_{t_i}|a_i|\\
\text{subject to}
&\quad \lambda_{n+1}>\lambda_n,\qquad n=0,\ldots,N-1,\\
&\quad \lambda_0=\lambda_T,\qquad \lambda_N=\lambda_\epsilon.
\end{aligned}
$$

논문은 최적화에 사용할 오차 척도를 $\tilde\varepsilon_t=\sigma_t^p/\alpha_t$ 꼴로 둔다. 이론의 정의에 $\varepsilon_t=1/\sigma_t^2$ 또는 $\varepsilon_t=1$을 대입하면 각각 $p=0$과 $p=2$를 얻는다. $p=1$은 데이터 예측 학습에서 오차 노름에 $\alpha_t/\sigma_t$를 곱하는 방식에서 착안한 선택이다. 알고리즘 1은 고정된 양의 정수 $p$를 입력으로 받으며, 저자는 실험에서 픽셀 공간에 $p=1$, 잠재 공간에 $p=2$가 적합했다고 보고했다.

알고리즘 1과 식 (35)를 제약 신뢰영역법(constrained trust-region method)의 목적함수 평가 순서로 풀어 쓰면 다음과 같다.

```text
입력: 노이즈 스케줄, 솔버의 구간별 차수와 기저, N, T, ε,
      고정된 양의 정수 p, 초기 내부 λ 노드

양 끝 λ를 고정하고 내부 λ를 초기화한다.
순서 제약을 적용한 신뢰영역 탐색에서 각 후보 격자를 평가한다.
    i = 0, …, N−1에 대해 λ_i를 t_i로 변환하고 오차 척도를 계산한다.
    각 구간의 가중치를 식 (18)로 계산한다.
    같은 예측 시점을 참조하는 가중치를 부호를 유지해 합산한다.
    시점별 합의 절댓값에 해당 오차 척도를 곱한 뒤 모두 더한다.
탐색에서 얻은 내부 λ를 t로 변환해 샘플링 격자로 사용한다.
```

엄격한 증가 조건은 역방향 샘플링 순서를 보존한다. 라그랑주 기저를 사용할 때는 과거 노드의 좌표가 겹쳐 분모가 0이 되는 경우도 막는다.

## 5 NFE에서의 픽셀·잠재 이미지 생성 결과

주 실험은 3차 DPM-Solver++와 UniPC를 사용해 신경망 함수 평가 횟수(number of function evaluations, NFE) 5–15회에서 격자를 비교했다. FID는 낮을수록 좋으며, 별도 표기가 없는 평가는 생성 이미지 5만 장을 사용했다.

![UniPC의 여섯 이미지 생성 설정에서 시간 격자별 NFE와 FID 비교](/assets/img/posts/accelerating-diffusion-sampling-with-optimized-t/figure1.png){: w="800" }
_그림 1. UniPC의 NFE별 FID. CIFAR-10과 잠재 ImageNet 256×256에서는 호출 예산이 작을 때 격자에 따른 차이가 특히 크다._

아래 표는 5 NFE에서 실험 설정별로 보고된 기준 격자 중 가장 낮은 FID와 대표 최적화 결과를 비교한다. 최적화 열의 괄호는 탐색을 시작한 격자다. 잠재 ImageNet 실험에서는 KL-8 인코더·디코더의 잠재 공간에서 [DiT](/posts/dit/)-XL-2를 사용했으며, 분류기 없는 가이던스(classifier-free guidance, CFG) 강도는 $s=1.5$였다.

| 데이터와 모델 | 솔버 | 샘플링 구간 $T\to\epsilon$ | 미최적화 FID ↓ | 최적화 FID ↓ |
|---|---|---|---:|---:|
| CIFAR-10 32×32 · 무조건부 픽셀 Score-SDE | DPM-Solver++ | $1.0\to0.0005$ | 28.16 (uniform-$t$) | 12.91 (uniform-$\lambda$) |
| CIFAR-10 32×32 · 무조건부 픽셀 Score-SDE | UniPC | $1.0\to0.0005$ | 23.22 (uniform-$\lambda$) | 12.11 (uniform-$\lambda$) |
| ImageNet 64×64 · 조건부 픽셀 ADM | UniPC | $0.992\to0.001$ | 12.36 (uniform-$t$) | 10.47 (uniform-$\lambda$) |
| FFHQ 64×64 · 무조건부 픽셀 EDM | UniPC | $80\to0.002$ | 20.02 (uniform-$\lambda$) | 13.66 (uniform-$\lambda$) |
| AFHQv2 64×64 · 무조건부 픽셀 EDM | UniPC | $80\to0.002$ | 12.95 (uniform-$\lambda$) | 12.11 (uniform-$\lambda$) |
| ImageNet 256×256 · 조건부 잠재 DiT-XL-2 | UniPC | $1.0\to0.001$ | 23.48 (uniform-$t$) | 8.66 (uniform-$t$) |
| ImageNet 512×512 · 조건부 잠재 DiT-XL-2 | UniPC | $1.0\to0.001$ | 20.28 (uniform-$t$) | 11.40 (uniform-$t$) |

ImageNet 64×64의 코사인 스케줄에서는 $T=1.0$에서 $\lambda_T$가 발산하므로 $T=0.992$에서 시작했다. FFHQ와 AFHQv2의 EDM 모델에서는 uniform-$t$의 품질이 크게 떨어져 저자가 보고한 기준 격자는 uniform-$\lambda$와 EDM이었다. 잠재 ImageNet 512×512에서 저자가 평가한 기준 격자는 uniform-$t$와 uniform-$\lambda$다. 저자는 512×512의 생성 비용과 256×256에서 낮은 NFE로 EDM 격자를 평가한 결과를 근거로 이 범위를 정했다.

![같은 시드에서 DiT-XL-2와 UniPC로 생성한 5 NFE ImageNet 샘플](/assets/img/posts/accelerating-diffusion-sampling-with-optimized-t/figure2.jpg){: w="800" }
_그림 2. DiT-XL-2와 UniPC를 사용한 ImageNet 256×256 생성 비교. 각 클래스에서 같은 시드, CFG $s=1.5$, 5 NFE를 사용했다. 왼쪽부터 최적화 격자, uniform-$t$, EDM, uniform-$\lambda$다._

## 호출 예산에 따라 달라지는 격자 초기화의 효과

CIFAR-10의 표 1과 부록 표 3을 함께 보면, UniPC의 5 NFE FID 12.11은 uniform-$\lambda$에서 탐색을 시작한 결과다. 같은 조건에서 EDM으로 초기화하면 11.91이었다. 15 NFE에서는 uniform-$t$ 초기화가 2.78로 가장 낮았고, uniform-$\lambda$ 초기화는 3.13이었다. ImageNet 64×64에서는 미최적화 격자의 순위도 호출 예산에 따라 달라졌다. UniPC의 기준 격자 중 5·6 NFE에서는 uniform-$t$, 7·8·9·10·12·15 NFE에서는 uniform-$\lambda$의 FID가 가장 낮았다.

ImageNet 256×256의 UniPC 12 NFE에서는 uniform-$\lambda$에서 시작한 최적화 격자의 FID가 2.94로, 미최적화 uniform-$t$의 2.73보다 높았다. 같은 예산에서 uniform-$t$로 초기화한 최적화 격자는 2.55를 기록했다. 저자는 픽셀 공간에서는 uniform-$\lambda$, 잠재 공간에서는 uniform-$t$ 초기화가 좋은 경우가 많았다고 보고했다. 표 3–5에서는 같은 공간에서도 솔버와 호출 예산에 따라 초기화의 효과가 달라진다.

## PixArt-α의 텍스트 조건과 SciRE-Solver에서의 비교

텍스트 조건부 생성에서는 MS-COCO 검증 세트에서 무작위로 뽑은 프롬프트 3만 개로 PixArt-α-256을 평가했다. FID를 보고한 실험에서 생성에 사용한 체크포인트는 SAM으로 사전 학습한 뒤 COCO로 미세조정한 모델이다. 생성 이미지는 전체 검증 세트의 참조 표본과 비교했다. UniPC 샘플링의 CFG 강도는 $s=2.5$였으며, 예비 실험에서 가장 좋은 성능을 보인 기준 격자인 uniform-$t$를 비교 대상으로 삼았다. 5 NFE에서 FID는 uniform-$t$의 16.22에서 최적화 격자의 9.90으로 낮아졌다.

![MS-COCO 256×256에서 PixArt-α-256과 UniPC의 격자별 FID](/assets/img/posts/accelerating-diffusion-sampling-with-optimized-t/figure3.png){: w="700" }
_그림 3. MS-COCO 256×256에서 5–8 NFE로 평가한 uniform-$t$와 최적화 격자의 FID._

부록 표 9는 DiT-XL-2와 CFG $s=1.5$를 사용한 ImageNet 256×256에서 솔버를 SciRE-Solver로 바꾼 결과다. 각 호출 예산에서 가장 낮은 미최적화 FID를 기록한 uniform-$t$와 비교하면, 최적화 격자는 5 NFE에서 36.18을 16.07로, 8 NFE에서 4.48을 3.66으로 낮췄다.

## 격자 사전 계산 비용과 UniPC 보정기의 적용 범위

논문 표 2는 Intel Xeon Gold 6278C 2.60 GHz CPU에서 알고리즘 1로 격자를 탐색할 때 호출 예산별로 관측한 최장 시간을 보고한다.

| 샘플링 NFE | 5 | 6 | 7 | 8 | 9 | 10 | 12 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 격자 최적화 시간(초) | 1.9 | 2.3 | 5.3 | 5.9 | 7.8 | 8.8 | 11.0 | 14.1 |

호출 예산, 솔버와 구간별 차수, 노이즈 스케줄, 시작·종료 시점, 오차 척도가 같은 생성 작업에서는 사전에 계산한 격자를 재사용할 수 있다.

제약 신뢰영역법은 시간별 오차 척도와 노드별 집계 가중치로 구성한 대리 목적함수를 근사적으로 최소화한다. 저자는 더 정확한 목적함수를 구성할 여지가 있다고 결론짓는다. UniPC용 목적함수의 유도 범위는 명시적 예측기까지다. 암시적 보정기(implicit corrector)까지 사용하는 UniPC에서의 FID 개선은 샘플링 실험으로 확인했다.
