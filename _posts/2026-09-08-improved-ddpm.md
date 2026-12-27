---
title: "Improved Denoising Diffusion Probabilistic Models"
seo_title: "Improved DDPM 논문 리뷰: 코사인 스케줄과 분산 학습"
date: 2026-09-08 10:53:16 +0900
permalink: /posts/improved-ddpm/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-model, ddpm, generative-model, likelihood]
description: "역과정 분산 학습, 코사인 노이즈 스케줄, 하이브리드 목적함수를 통해 DDPM의 가능도와 샘플링 효율을 개선한 방법을 살펴본다."
related: [ddpm, ddim, variational-diffusion-models, diffusion-models-beat-gans, the-importance-of-noise-scheduling-for-diffusion]
paper:
  zotero_key: "H8RJ5S35"
  authors: "Alex Nichol, Prafulla Dhariwal"
  venue: "ICML 2021"
  presentation: "Spotlight"
  institutions: ["OpenAI"]
  code: "https://github.com/openai/improved-diffusion"
---

이 논문은 기존 [DDPM](/posts/ddpm/)의 낮은 로그 가능도(log-likelihood), 비효율적인 노이즈 스케줄, 수백 번에 이르는 샘플링 순전파 문제를 함께 다룬다. 핵심은 역과정 분산을 안정적인 범위에서 학습하고, 코사인 노이즈 스케줄과 하이브리드 목적함수를 사용하며, 단축된 시간축에 맞춰 분산을 다시 계산하는 것이다. 그 결과 샘플 품질을 유지하면서 경쟁력 있는 NLL을 얻고, 샘플링을 약 50~100스텝 수준으로 줄일 수 있음을 보인다.

## 낮은 NLL과 수백 번의 순차 순전파

확산 확률 모델(Denoising Diffusion Probabilistic Model, DDPM)은 데이터에 가우시안 노이즈를 조금씩 더하는 순방향 과정과, 그 과정을 신경망으로 역전하는 생성 과정으로 구성된다. 순방향 과정은 설계자가 정한 분포이므로 계산하기 쉽고, 어려운 문제는 노이즈가 섞인 상태 $x_t$에서 한 단계 덜 섞인 상태 $x_{t-1}$로 돌아가는 역전이를 학습하는 것이다.

Ho et al. (2020)의 DDPM은 CIFAR-10과 LSUN에서 높은 품질의 이미지를 생성했지만 세 가지 문제가 남아 있었다.

첫째, 샘플 품질과 로그 가능도가 같은 방향으로 움직이지 않았다. 고품질 이미지를 생성할 수는 있었지만, 자기회귀 모델이나 [VAE](/posts/auto-encoding-variational-bayes/)에 필적하는 로그 가능도를 달성하지 못했다. 생성된 일부 이미지가 좋아 보이는 것과 데이터 분포의 여러 모드를 폭넓게 포착하는 것은 다른 문제다. 이 간극 때문에 기존 DDPM이 분포 전체를 얼마나 잘 모델링하는지 판단하기 어려웠다.

둘째, 다양성이 높은 ImageNet 같은 데이터셋으로 잘 확장되는지 충분히 검증되지 않았다. CIFAR-10과 같은 작은 이미지에서 성공한 설계가 더 복잡한 분포에서도 그대로 통한다는 보장은 없다. 이 논문은 무조건부 및 클래스 조건부 ImageNet $64\times64$ 실험을 통해 이 부분을 확인한다.

셋째, 생성 비용이 컸다. DDPM의 샘플링은 $x_T$에서 시작해 $x_{T-1},x_{T-2},\dots,x_0$을 순차적으로 만들어야 한다. 한 단계를 계산하려면 신경망 순전파가 필요하므로, 수백 또는 수천 단계는 그대로 수백 또는 수천 번의 직렬 순전파가 된다. 병렬 배치 처리는 가능해도 한 샘플 내부의 시간축은 순차적이기 때문에 실제 배포에서 병목이 된다.

이 문제들은 역과정 분산과도 연결된다. 기존 DDPM은

$$
\sigma_t^2=\beta_t
$$

또는

$$
\sigma_t^2=\tilde{\beta}_t
$$

처럼 분산을 고정했다. 샘플 품질에 초점을 둔 $L_{\text{simple}}$은 노이즈 예측만 학습하므로 분산에는 학습 신호를 주지 않는다. 반대로 분산의 로그값을 신경망이 직접 예측하게 하면 학습이 불안정했다. 따라서 단순히 “분산도 출력한다”로는 부족하고, 분산의 표현 범위와 손실이 함께 설계되어야 한다.

노이즈 스케줄에도 낭비가 있었다. 기존 선형 스케줄은 $32\times32$와 $64\times64$ 이미지에서 후반부 정보를 지나치게 빠르게 파괴했다. 실제로 선형 스케줄에서는 큰 $t$에서 시작하는 역확산의 앞부분을 최대 20%까지 건너뛰어도 FID 변화가 크지 않았다. 순방향 노이징의 후반부가 역방향 생성에서는 앞부분이라는 점을 구분해야 한다. 이는 많은 확산 단계가 유효한 정보 변화를 담당하지 못한다는 뜻이다.

오디오 영역에서는 Chen et al. (2020b)이 적은 스텝의 확산 생성을 보였지만, mel-spectrogram이라는 강한 조건 신호가 없는 무조건부 이미지 생성에서도 같은 접근이 통하는지는 입증되지 않았다. 이 논문은 이러한 배경 위에서 품질, 가능도, 샘플링 속도를 하나의 설계 안에서 조정한다.

## 평균은 그대로, 분산과 시간축을 다시 설계

이 논문의 설계를 한 문장으로 압축하면 “역과정의 평균은 검증된 노이즈 예측 방식으로 유지하고, 분산과 시간축을 더 신중하게 설계한다”이다.

모델은 기존처럼 $\epsilon_\theta(x_t,t)$로 노이즈를 예측한다. 대신 역과정 분산은 완전히 자유로운 값으로 내놓지 않고, 순방향 전이 분산 $\beta_t$와 사후분산 $\tilde{\beta}_t$를 기준점으로 삼아 로그 공간에서 보간한다. 이 표현은 분산의 규모를 확산 과정 자체에서 유도된 두 값에 묶어 두면서도, 데이터와 시점에 따라 필요한 값을 모델이 선택하게 한다.

손실은 샘플 품질에 유리한 $L_{\text{simple}}$과 가능도에 직접 연결되는 $L_{\text{vlb}}$를 결합한다. 다만 작은 계수 $\lambda=0.001$을 사용하고, $L_{\text{vlb}}$에서는 평균 출력에 stop-gradient를 적용한다. 따라서 $L_{\text{simple}}$이 평균, 즉 노이즈 예측을 주도하고 $L_{\text{vlb}}$는 주로 분산을 훈련한다.

여기에 코사인 스케줄을 사용해 정보가 사라지는 속도를 시간축 전체에 더 고르게 배분한다. 가능도를 직접 최적화할 때는 시점별 손실 규모가 크게 다른 문제를 중요도 샘플링(importance sampling)으로 완화한다. 마지막으로 샘플링 단계 수를 줄일 때는 단순히 원래 전이 몇 개를 생략하는 대신, 선택한 부분 수열의 누적 신호량에 맞춰 새로운 $\beta$와 $\tilde{\beta}$를 계산한다.

이 요소들은 독립적인 요령이라기보다 다음과 같이 연결된다.

```text
노이즈 스케줄 개선
  → 시간축의 정보 변화를 더 고르게 배치
  → 각 단계가 담당하는 복원 문제를 덜 낭비하게 구성

분산 학습
  → 역전이의 불확실성을 데이터와 시점에 맞게 조정
  → 단축된 시간축에서도 재계산된 분산을 활용

하이브리드 손실
  → L_simple의 샘플 품질을 유지
  → L_vlb로 분산과 가능도를 보완

중요도 샘플링
  → 시점마다 크게 다른 VLB 항의 경사 노이즈를 완화
  → L_vlb 직접 최적화를 더 안정적으로 수행
```

## 순방향 체인과 사후분산의 유도

### 순방향 마르코프 체인

순방향 과정은 데이터 $x_0$에서 시작해 작은 가우시안 노이즈를 반복해서 더한다. 전체 결합분포는 Eq. 1과 같다.

$$
q(x_1,\ldots,x_T\mid x_0)
:=
\prod_{t=1}^{T}q(x_t\mid x_{t-1})
\tag{1}
$$

마르코프 가정 때문에 각 $x_t$는 바로 이전 상태 $x_{t-1}$에만 의존한다. 이 구조가 중요한 이유는 긴 확산 과정을 작은 조건부 전이의 곱으로 나누기 때문이다. 각 전이는 Eq. 2의 가우시안이다.

$$
q(x_t\mid x_{t-1})
:=
\mathcal{N}\left(
x_t;
\sqrt{1-\beta_t}x_{t-1},
\beta_t I
\right)
\tag{2}
$$

$\sqrt{1-\beta_t}$는 이전 신호를 줄이는 계수이고, $\beta_t I$는 새로 추가되는 노이즈의 공분산이다. $\beta_t\in(0,1)$이 커질수록 한 단계에서 더 많은 정보를 버린다. 이 항이 없다면 상태는 확산되지 않고, 반대로 너무 크면 인접한 두 상태 사이의 관계가 약해져 역전이 학습이 어려워진다.

$\alpha_t:=1-\beta_t$와 누적곱

$$
\bar{\alpha}_t:=\prod_{s=0}^{t}\alpha_s
$$

를 정의하면, $t$번의 전이를 하나씩 실행하지 않고도 $x_0$에서 $x_t$를 직접 뽑을 수 있다.

$$
q(x_t\mid x_0)
=
\mathcal{N}\left(
x_t;
\sqrt{\bar{\alpha}_t}x_0,
(1-\bar{\alpha}_t)I
\right)
\tag{8}
$$

이를 재매개변수화하면 학습에 사용하는 형태가 된다.

$$
x_t
=
\sqrt{\bar{\alpha}_t}x_0
+
\sqrt{1-\bar{\alpha}_t}\epsilon,
\qquad
\epsilon\sim\mathcal{N}(0,I)
$$

이 표현의 이점은 학습할 때 $x_1,\dots,x_{t-1}$을 순서대로 생성할 필요가 없다는 점이다. 임의의 $t$를 고른 뒤 $x_0$와 하나의 노이즈 $\epsilon$만으로 $x_t$를 만들 수 있다. 즉, 샘플링은 순차적이지만 학습 표본 구성은 임의 시점에서 직접 수행할 수 있다.

### 학습할 역과정

생성은 순방향의 반대 방향으로 진행된다. 실제 역조건부분포는 알 수 없으므로 신경망으로 평균과 공분산을 매개변수화한다.

$$
p_\theta(x_{t-1}\mid x_t)
:=
\mathcal{N}\left(
x_{t-1};
\mu_\theta(x_t,t),
\Sigma_\theta(x_t,t)
\right)
\tag{3}
$$

$\mu_\theta$는 현재의 noisy sample을 어느 방향으로 이동시킬지 결정한다. $\Sigma_\theta$는 그 이동에 어느 정도 무작위성을 남길지를 정한다. 평균만 정확해도 되는 결정적 복원 문제가 아니라 조건부 분포를 구성하는 일이므로 두 항 모두 필요하다.

학습 중에는 $x_0$를 알고 있기 때문에 실제 한 단계 사후분포 $q(x_{t-1}\mid x_t,x_0)$를 닫힌 형태로 계산할 수 있다. 그 분산은 Eq. 9다.

$$
\tilde{\beta}_t
:=
\frac{1-\bar{\alpha}_{t-1}}
     {1-\bar{\alpha}_t}
\beta_t
\tag{9}
$$

평균은 Eq. 10이다.

$$
\tilde{\mu}_t(x_t,x_0)
:=
\frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}
     {1-\bar{\alpha}_t}x_0
+
\frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})}
     {1-\bar{\alpha}_t}x_t
\tag{10}
$$

첫 번째 항은 알려진 원본 $x_0$의 기여이고, 두 번째 항은 현재 상태 $x_t$의 기여다. 시점별 누적 신호량에 따라 두 값의 가중치가 달라진다. 이 둘을 합치면 Eq. 11의 사후분포가 된다.

$$
q(x_{t-1}\mid x_t,x_0)
=
\mathcal{N}\left(
x_{t-1};
\tilde{\mu}_t(x_t,x_0),
\tilde{\beta}_t I
\right)
\tag{11}
$$

유도에서는 베이즈 정리를 사용해 Eq. 2의 한 단계 전이와 Eq. 8의 주변부분포를 결합한다. 두 분포가 가우시안이므로 지수부의 이차항과 일차항을 정리하면 분산 $\tilde{\beta}_t$와 평균 $\tilde{\mu}_t$가 남는다. 가우시안 구조를 선택한 덕분에 학습 목표가 계산 가능한 KL 발산으로 바뀌는 셈이다.

## VLB 분해와 L_simple 노이즈 예측

### VLB의 시점별 분해

확산 모델은 잠재변수 $x_1,\dots,x_T$를 가진 VAE로 해석할 수 있다. 음의 로그 가능도의 상한인 변분 목적함수는 Eq. 4처럼 시점별 항으로 분해된다.

$$
L_{\text{vlb}}
:=
L_0+L_1+\cdots+L_{T-1}+L_T
\tag{4}
$$

첫 항은 $x_1$에서 $x_0$를 복원하는 재구성 손실이다.

$$
L_0
:=
-\log p_\theta(x_0\mid x_1)
\tag{5}
$$

이미지는 이 항을 256개 픽셀 bin에 대한 가우시안 CDF로 계산한다. 연속 가우시안 출력과 이산 픽셀값 사이를 연결하는 항이다.

중간 항은 실제 사후분포와 모델의 역전이 사이의 KL 발산이다.

$$
L_{t-1}
:=
D_{\mathrm{KL}}\left(
q(x_{t-1}\mid x_t,x_0)
\parallel
p_\theta(x_{t-1}\mid x_t)
\right),
\qquad t=2,\ldots,T
\tag{6}
$$

이 항이 작아지려면 모델의 평균과 분산이 Eq. 11의 사후분포에 가까워져야 한다. 평균이 틀리면 복원 방향이 어긋나고, 분산이 틀리면 조건부 불확실성을 잘못 모델링한다.

마지막 항은 최종 순방향 분포가 사전분포에 얼마나 가까운지를 측정한다.

$$
L_T
:=
D_{\mathrm{KL}}\left(
q(x_T\mid x_0)
\parallel
p(x_T)
\right)
\tag{7}
$$

여기서 $p(x_T)=\mathcal{N}(0,I)$이며, 이 항은 $\theta$에 의존하지 않는다. 모델이 직접 줄일 수 있는 항은 아니지만, 전체 변분 상한을 구성할 때 필요하다. 노이즈 스케줄은 $q(x_T\mid x_0)$가 표준 가우시안에 가까워지도록 충분히 정보를 파괴해야 한다.

이 분해에서는 시점마다 손실의 규모가 크게 다르다. 초기 시점의 VLB 항이 전체 NLL의 큰 비중을 차지하며, 모든 $t$를 균등하게 뽑으면 드물게 등장하는 큰 손실이 경사 분산을 키울 수 있다.

![확산 시점별 VLB 손실 항의 크기 분포](/assets/img/posts/improved-ddpm/figure2.png){: w="700" }
_그림 1. 시점별 VLB 항의 규모가 균일하지 않기 때문에, 균등한 시점 추출이 곧 균일한 학습 신호를 뜻하지 않는다._

### 노이즈 예측 목적함수

모델은 노이즈 예측값을 사용해 역과정 평균을 다음과 같이 매개변수화한다.

$$
\mu_\theta(x_t,t)
=
\frac{1}{\sqrt{\alpha_t}}
\left(
x_t-
\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}
\epsilon_\theta(x_t,t)
\right)
\tag{12}
$$

현재 상태 $x_t$에서 모델이 추정한 노이즈를 제거하면 한 단계 이전 상태를 향하는 평균을 구할 수 있다. 따라서 모델이 $x_0$나 역과정 평균을 직접 예측하는 대신, $x_t$에 섞인 노이즈 $\epsilon$을 예측하도록 만들 수 있다. 학습 목적함수는 Eq. 13이다.

$$
L_{\text{simple}}
=
\mathbb{E}_{t,x_0,\epsilon}
\left[
\left\|
\epsilon-\epsilon_\theta(x_t,t)
\right\|^2
\right]
\tag{13}
$$

이 손실은 Eq. 6의 KL 항에서 시점별 가중치를 재조정한 형태다. 모든 시점에서 주입한 표준 가우시안 노이즈와 예측 노이즈의 평균제곱오차를 계산한다. 실제 노이즈라는 명확한 회귀 표적을 사용하므로 평균 경로를 안정적으로 학습할 수 있고, 기존 DDPM에서는 샘플 품질에 유리했다.

하지만 $L_{\text{simple}}$만으로는 $\Sigma_\theta$에 대한 학습 신호가 없다. 노이즈 예측은 역과정 평균을 정하는 데 사용되지만, 공분산의 정답을 직접 요구하지 않기 때문이다. 이 논문의 첫 번째 개선은 바로 이 빈 부분을 채운다.

## 방법 — 학습 가능한 역과정 분산

분산을 제약 없이 직접 예측하면 불안정할 수 있다. 저자들은 신경망이 차원별 벡터 $v$를 출력하도록 하고, 두 기준 분산 사이를 로그 공간에서 보간한다.

$$
\Sigma_\theta(x_t,t)
=
\exp\left(
v\log\beta_t
+
(1-v)\log\tilde{\beta}_t
\right)
\tag{14}
$$

$\beta_t$는 순방향 한 단계에서 넣은 노이즈 분산이고, $\tilde{\beta}_t$는 $x_0$까지 조건으로 주어졌을 때의 사후분산이다. 이 두 값은 기존 DDPM이 고정 분산으로 사용했던 선택지이기도 하다.

로그 공간을 사용하는 이유는 분산이 양수여야 하고 그 크기가 곱셈적 척도에서 움직이기 때문이다. $v=1$이면 $\Sigma_\theta=\beta_t$, $v=0$이면 $\Sigma_\theta=\tilde{\beta}_t$가 된다. 중간값에서는 두 분산의 기하학적 보간이 된다.

논문은 $v$에 별도의 인위적 제약을 두지 않는다. 따라서 Eq. 14는 두 값을 기준점으로 제공하지만, 수학적으로 반드시 그 사이에만 머물게 하는 hard constraint는 아니다. 구현할 때 $v$를 임의로 sigmoid에 통과시켜 $[0,1]$로 제한하면 Eq. 14의 설계와 달라진다는 점을 주의해야 한다.

분산을 학습시키기 위해 다음 하이브리드 손실을 사용한다.

$$
L_{\text{hybrid}}
=
L_{\text{simple}}
+
\lambda L_{\text{vlb}},
\qquad
\lambda=0.001
\tag{15}
$$

각 항의 역할은 분명히 나뉜다.

- $L_{\text{simple}}$은 노이즈 예측과 역과정 평균을 학습하며 샘플 품질을 주도한다.
- $L_{\text{vlb}}$는 모델 분포를 실제 사후분포와 맞추면서 분산에 학습 신호를 제공한다.
- $\lambda=0.001$은 VLB가 주 목적함수의 최적화를 압도하지 않도록 한다.
- $L_{\text{vlb}}$를 계산할 때 $\mu_\theta$에 stop-gradient를 적용해, 이 항의 경사가 평균 대신 분산을 주로 갱신하게 한다.

stop-gradient가 없으면 $L_{\text{simple}}$이 학습하는 평균에 $L_{\text{vlb}}$의 경사까지 동시에 작용한다. 두 목적함수가 샘플 품질과 가능도에서 서로 다른 선호를 보인다는 실험 결과를 고려하면, 평균 경로를 분리하지 않을 경우 $L_{\text{simple}}$이 확보한 장점이 흔들릴 수 있다. 하이브리드 목적은 두 손실을 단순히 더하는 데 그치지 않고 어느 출력이 어느 손실의 영향을 받는지까지 나눈다.

이 절에 쓰인 식의 유도는 [가우시안의 합, 곱, 조건부 분포](/posts/math-gaussian/)에서 다룬다.

## 방법 — 코사인 노이즈 스케줄

노이즈 스케줄은 모델이 각 시점에서 풀어야 할 복원 문제를 정의한다. 기존 선형 스케줄에서는 작은 해상도의 이미지 정보가 후반부에 너무 빨리 사라졌다. 저자들은 누적 신호량 $\bar{\alpha}_t$를 Eq. 16의 코사인 제곱으로 정의한다.

$$
\bar{\alpha}_t
=
\frac{f(t)}{f(0)},
\qquad
f(t)
=
\cos\left(
\frac{t/T+s}{1+s}\cdot\frac{\pi}{2}
\right)^2
\tag{16}
$$

여기서 $s=0.008$이다. 이 오프셋은 $\sqrt{\beta_0}$가 픽셀 bin 크기 $1/127.5$보다 약간 작아지도록 설정되었다. 시작점의 노이즈가 지나치게 작아 수치적으로 불필요한 단계를 만들지 않으면서도, 첫 단계에서 픽셀 이산화보다 과도한 변화를 주지 않도록 조정한 값이다.

코사인 스케줄은 과정 중간에서 $\bar{\alpha}_t$가 선형에 가깝게 감소하고, $t=0$과 $t=T$ 근처에서는 변화가 완만하다. 선형 $\beta_t$ 스케줄보다 이미지 정보가 시간축에 걸쳐 더 천천히 파괴된다.

![선형 및 코사인 스케줄에 따른 누적 신호량 변화](/assets/img/posts/improved-ddpm/figure5.png){: w="700" }
_그림 2. 코사인 스케줄은 양 끝에서 $\bar{\alpha}_t$의 변화를 늦춰, 유효한 정보 변화가 확산 과정 전체에 더 고르게 퍼지도록 한다._

실제 단일 단계의 $\beta_t$를 만들 때는 인접한 $\bar{\alpha}$의 비율을 사용해야 한다. 또한 특이점을 막기 위해 $\beta_t\le 0.999$로 클리핑한다. 이 클리핑을 누적곱을 계산한 뒤의 엉뚱한 위치에 적용하거나, $\bar{\alpha}_t$ 자체에 적용하면 Eq. 16이 정의한 전이와 달라질 수 있다.

## 방법 — VLB 중요도 샘플링

$L_{\text{vlb}}$는 모든 시점의 손실을 더하지만, 미니배치마다 모든 $t$를 계산하면 비용이 크다. 보통 하나의 $t$를 추출해 몬테카를로 추정량을 만든다. 문제는 시점별 $L_t$의 크기가 매우 다르다는 것이다. 균등 샘플링에서는 큰 항을 뽑았을 때 경사가 갑자기 커져 경사 노이즈가 증가한다.

논문은 Eq. 17처럼 시점을 비균등하게 뽑는다.

$$
L_{\text{vlb}}
=
\mathbb{E}_{t\sim p_t}
\left[
\frac{L_t}{p_t}
\right],
\qquad
p_t\propto\sqrt{\mathbb{E}[L_t^2]},
\qquad
\sum_t p_t=1
\tag{17}
$$

$p_t$가 큰 시점을 더 자주 뽑되, 손실을 $p_t$로 나누므로 전체 합에 대한 추정은 유지된다. $\sqrt{\mathbb{E}[L_t^2]}$가 큰 시점은 손실의 규모 또는 변동성이 크므로 더 자주 관측한다. 무엇을 버리는 근사가 아니라 같은 기대값을 더 낮은 분산으로 추정하려는 표본 배분이다.

각 $t$에 대해 최근 손실 10개를 기록하여 $\mathbb{E}[L_t^2]$을 근사한다. 학습 초기에는 이 이력이 없으므로, 모든 $t\in[0,T-1]$가 10회씩 추출될 때까지 균등 샘플링한다. 이 warm-up 없이 아직 관측되지 않은 시점에 임의의 작은 확률을 부여하면 그 시점의 손실 통계를 영영 충분히 모으지 못할 수 있다.

중요도 샘플링은 $L_{\text{vlb}}$ 직접 최적화의 경사 노이즈 문제를 완화하지만, 샘플 품질과 가능도 사이의 목적 불일치까지 없애지는 않는다. 실제로 $L_{\text{vlb}}$ 모델은 더 나은 NLL을 얻으면서도 FID가 크게 악화되었다. 즉, 최적화 안정성과 최적화 대상의 적합성은 구분해야 한다.

## 방법 — 단축된 시간축으로 빠르게 샘플링하기

전체 확산 단계 수는 기본 모델에서 $T=4000$이다. 학습은 Eq. 8 덕분에 임의 시점을 직접 구성할 수 있지만, 생성은 원칙적으로 4000번의 역전이를 순차 실행해야 한다. 빠른 샘플링에서는 원래 시간축의 부분 수열 $S$만 방문한다.

부분 수열은 1부터 $T$까지 균등 간격으로 $K$개의 실수를 선택한 뒤 반올림해 만든다. 중요한 점은 선택한 원래 시점의 $\beta_t$를 그대로 사용하는 것이 아니라, 건너뛴 구간 전체의 누적 변화가 한 전이에 반영되도록 새 분산을 계산하는 것이다.

$$
\beta_{S_t}
=
1-
\frac{\bar{\alpha}_{S_t}}
     {\bar{\alpha}_{S_{t-1}}},
\qquad
\tilde{\beta}_{S_t}
=
\frac{1-\bar{\alpha}_{S_{t-1}}}
     {1-\bar{\alpha}_{S_t}}
\beta_{S_t}
\tag{18}
$$

첫 식은 $S_{t-1}$과 $S_t$ 사이의 누적 신호량 비율을 하나의 전이로 압축한다. 두 번째 식은 그 압축된 전이에 맞는 사후분산을 Eq. 9와 같은 형태로 다시 계산한다.

단순히 중간 스텝을 생략하면 모델이 가정한 한 단계 변화량과 실제로 건너뛴 변화량이 불일치한다. Eq. 18은 이 불일치를 누적 $\bar{\alpha}$를 기준으로 보정한다. 학습된 $v$는 새로 계산한 $\beta_{S_t}$와 $\tilde{\beta}_{S_t}$ 사이에서 분산을 선택하므로, 모델을 다시 훈련하지 않고도 단축된 시간축에 맞춰 분산 규모를 조절할 수 있다.

## L_hybrid 학습 루프와 단축 샘플링 루프

### 학습 루프

학습에서는 전체 순방향 체인을 실행하지 않는다. 임의의 $t$에서 $x_t$를 직접 만들고 노이즈 예측 손실과 VLB 항을 계산한다. 다음은 수식에서 직접 옮긴 의사코드다.

```python
# x0: (B, C, H, W)
# alpha_bar: (T,)
# beta, beta_tilde: (T,)
# model output:
#   eps_pred: (B, C, H, W)
#   v:        (B, C, H, W)

t = sample_timestep()                         # (B,), 각 값은 [0, T-1]
eps = standard_normal_like(x0)               # (B, C, H, W)

a_bar = gather(alpha_bar, t)                 # (B, 1, 1, 1)
xt = sqrt(a_bar) * x0 \
   + sqrt(1.0 - a_bar) * eps                 # (B, C, H, W)

eps_pred, v = model(xt, t)                   # 각각 (B, C, H, W)

loss_simple = mean(square(eps - eps_pred))

b = gather(beta, t)                          # (B, 1, 1, 1)
# T >= 2. 첫 posterior variance는 0이므로 그대로 log를 취하지 않는다.
# 저자 코드는 첫 log-variance에 두 번째 posterior variance의 log를 사용한다.
log_beta_tilde_safe = log(concat([beta_tilde[1:2], beta_tilde[1:]]))
min_log = gather(log_beta_tilde_safe, t)       # (B, 1, 1, 1)
log_var = v * log(b) + (1.0 - v) * min_log
var = exp(log_var)                           # (B, C, H, W)

mu = mean_from_predicted_noise(
    xt, eps_pred, t
)                                             # (B, C, H, W)

loss_vlb = timestep_vlb(
    x0=x0,
    xt=xt,
    t=t,
    model_mean=stop_gradient(mu),
    model_variance=var,
)

loss = loss_simple + 0.001 * loss_vlb
update_model(loss)
```

이 의사코드에서 특히 조심할 부분은 다음과 같다.

첫째, $t$의 인덱스 정의를 일관되게 유지해야 한다. 수식은 $x_0$에서 $x_T$까지를 사용하고, 중요도 샘플링 설명은 $t\in[0,T-1]$의 손실 항을 관리한다. 코드 배열의 0 기반 인덱스와 논문의 확산 시점 표기를 섞으면 $\bar{\alpha}_{t-1}$을 잘못 참조할 수 있다.

둘째, $\bar{\alpha}_t$는 $\alpha_t$의 누적곱이다. 단일 $\alpha_t$나 $\beta_t$를 대신 사용하면 $x_t$의 신호 대 잡음 비율이 완전히 달라진다. 배열을 준비할 때 $\beta\rightarrow\alpha\rightarrow\bar{\alpha}\rightarrow\tilde{\beta}$ 순서를 분리해 두는 편이 안전하다.

셋째, $L_{\text{vlb}}$에서 stop-gradient를 적용할 대상은 평균 $\mu_\theta$다. 모델 전체 출력을 분리하면 분산 $v$까지 학습되지 않고, stop-gradient를 생략하면 VLB가 평균 경로에도 영향을 준다.

넷째, Eq. 14의 $v$에는 인위적 제약이 없다. 구현 편의를 이유로 sigmoid나 clipping을 추가하면 다른 매개변수화가 된다.

다섯째, $t=0$ 경계에서는 $\bar{\alpha}_{t-1}$ 참조와 $L_0$의 재구성 손실을 일반적인 중간 KL 항처럼 처리해서는 안 된다. Eq. 5, Eq. 6, Eq. 7은 역할이 서로 다르므로 경계별 분기가 필요하다.

여섯째, 이미지의 $L_0$는 256개 픽셀 bin에 대한 가우시안 CDF로 계산된다. 이를 단순한 연속 가우시안 NLL이나 MSE로 바꾸면 보고된 VLB 및 bits/dim 계산과 달라진다.

### 중요도 샘플링 상태

$L_{\text{vlb}}$를 직접 최적화할 때는 시점별 이력을 별도 상태로 관리해야 한다.

```python
# loss_history[t]: 시점 t의 최근 손실 최대 10개
# ready[t]: loss_history[t]가 10개인지 여부

if not all(ready):
    t = uniform_sample(0, T - 1)              # warm-up
else:
    second_moment = [
        mean(square(loss_history[t]))
        for t in range(T)
    ]                                         # (T,)

    weight = sqrt(second_moment)              # (T,)
    p = weight / sum(weight)                  # (T,)
    t = categorical_sample(p)                 # scalar 또는 (B,)

Lt = compute_vlb_term(t)
estimator = Lt / p[t] if all(ready) else Lt * T

append_recent(loss_history[t], Lt, limit=10)
```

최근 10개 값은 전체 학습 이력을 정확히 추정하려는 장치라기보다 현재 손실 규모를 따라가기 위한 제한된 통계다. warm-up 완료 조건을 전체 시점에 적용해야 하므로 $T=4000$에서는 이력 배열과 준비 상태가 정확해야 한다. 일부 시점만 준비된 상태에서 importance distribution으로 전환하면 확률이 불완전한 통계에 의해 결정된다.

### 샘플링 루프

학습 루프와 달리 샘플링은 시간 순서를 거꾸로 따라야 한다. 전체 시간축을 사용할 수도 있고, $K$개의 부분 수열을 만들 수도 있다.

```python
# 설명용 의사코드. S는 선택한 K개의 noisy 시점 인덱스이며 엄밀히 오름차순이다.
x = standard_normal((B, C, H, W))
for j in reversed(range(len(S))):
    s_now = S[j]
    a_now = alpha_bar[s_now]
    eps_pred, v = model(x, s_now)
    x0_pred = (x - sqrt(1.0 - a_now) * eps_pred) / sqrt(a_now)
    x0_pred = clip(x0_pred, -1.0, 1.0)  # 저자 코드의 기본 clip_denoised 설정
    if j == 0:
        x = x0_pred  # 마지막 clean endpoint에는 노이즈를 더하지 않는다.
        continue
    a_prev = alpha_bar[S[j - 1]]
    alpha_skip = a_now / a_prev
    beta_skip = 1.0 - alpha_skip
    beta_tilde_skip = (1.0 - a_prev) / (1.0 - a_now) * beta_skip
    mean = (
        sqrt(a_prev) * beta_skip / (1.0 - a_now) * x0_pred
        + sqrt(alpha_skip) * (1.0 - a_prev) / (1.0 - a_now) * x
    )
    log_var = v * log(beta_skip) + (1.0 - v) * log(beta_tilde_skip)
    x = mean + exp(0.5 * log_var) * standard_normal_like(x)
```

부분 수열을 만들 때는 균등 간격의 실수를 반올림하므로 중복 인덱스나 경계 처리를 확인해야 한다. 또한 $S_t$와 $S_{t-1}$의 순서를 뒤집으면 $\bar{\alpha}$의 비율이 잘못되어 $\beta_{S_t}$가 의도한 전이 분산이 되지 않는다.

위 의사코드는 선택한 noisy 시점 모두에서 총 $K$번 모델을 평가하고 마지막 clean endpoint까지 복원한다. 저자 코드처럼 최종 단계에는 노이즈를 추가하지 않고, `log(0)` 계산 전에 분기한다. `v`는 본문의 분산 보간 계수이며 공식 API의 원 출력과 변환 규약을 맞춰야 한다. 완전한 실행 검증된 sampler는 아니므로 Eq. 5의 경계와 실제 모델 API를 별도로 대조해야 한다.

학습과 샘플링의 비대칭은 이 논문의 핵심이다. 학습은 임의의 한 시점을 직접 구성하므로 순차 비용이 없지만, 생성은 역시간 순서에 묶인다. 따라서 학습 단계 수 $T$를 1000에서 4000으로 늘리는 것은 학습 표본 하나당 순전파를 4배로 만드는 변화는 아니지만, 전체 시간축 그대로 생성한다면 샘플링 순전파 횟수에는 직접 영향을 준다. Eq. 18이 필요한 이유가 여기에 있다.

## T=4000과 네 가지 채널 폭 설정

실험은 ImageNet $64\times64$와 CIFAR-10에서 수행되었다. 기본 모델의 전체 확산 단계는 $T=4000$이며, 기존 설정의 $T=1000$과 비교한다. 기본 모델은 첫 레이어 채널 128개와 약 120M 파라미터를 사용한다.

모델 용량 실험에서는 첫 레이어 채널 수를 64, 96, 128, 192로 바꾸며, 각각 약 30M, 68M, 120M, 270M 파라미터에 대응한다. 옵티마이저는 Adam이다. 128채널 모델의 기본 학습률은 0.0001이고, 다른 모델의 학습률은 $1/\sqrt{\text{channel multiplier}}$에 따라 스케일링한다.

클래스 조건부 모델은 시점 임베딩 $e_t$에 클래스 임베딩 $v_i$를 더한 뒤 네트워크의 잔차 블록에 전달한다. 즉, 클래스 조건은 별도 생성 단계를 추가하기보다 시간 조건과 결합되어 각 잔차 블록에 주입된다.

평가에는 NLL 또는 bits/dim, FID, Inception Score, precision, recall, gradient noise scale을 사용한다. Precision과 recall은 Inception-V3 특징과 $K=5$로 측정한다. 보통 10K개의 생성 샘플로 평가하고, 클래스 조건부 ImageNet $64\times64$에서는 50K개를 생성한다.

평가 샘플 수 자체도 FID에 영향을 준다. 10K에서 50K로 늘리면 추정 FID가 약 2포인트 감소하므로, 서로 다른 표의 FID를 비교할 때 샘플 수가 같은지 확인해야 한다.

학습 반복 수는 ImageNet $64\times64$에서 200K, 500K, 1.5M이 사용되었고, CIFAR-10에서는 200K와 500K가 사용되었다. 클래스 조건부 비교에서는 BigGAN-deep을 125K 반복 학습했으며, Improved Diffusion small은 1.7M, large는 250K 반복 학습했다. BigGAN-deep은 recall을 최대화하기 위해 샘플링에서 truncation을 사용하지 않았다.

계산량 스케일링은 $10^{17}$부터 $10^{20}$ FLOPs 범위에서 측정되었다.

## 스케줄·목적함수별 NLL·FID와 빠른 샘플링

### 스케줄과 목적함수 — ImageNet 64 × 64

| Iters | $T$ | Schedule | Objective | NLL | FID |
|---:|---:|---|---|---:|---:|
| 200K | 1K | linear | $L_{\text{simple}}$ | 3.99 | 32.5 |
| 200K | 4K | linear | $L_{\text{simple}}$ | 3.77 | 31.3 |
| 200K | 4K | linear | $L_{\text{hybrid}}$ | 3.66 | 32.2 |
| 200K | 4K | cosine | $L_{\text{simple}}$ | 3.68 | 27.0 |
| 200K | 4K | cosine | $L_{\text{hybrid}}$ | 3.62 | 28.0 |
| 200K | 4K | cosine | $L_{\text{vlb}}$ | 3.57 | 56.7 |
| 1.5M | 4K | cosine | $L_{\text{hybrid}}$ | 3.57 | 19.2 |
| 1.5M | 4K | cosine | $L_{\text{vlb}}$ | 3.53 | 40.1 |

여기서 먼저 읽어야 할 것은 단계 수, 스케줄, 목적함수가 서로 다른 축을 개선한다는 점이다. $T$를 1K에서 4K로 늘리면 같은 선형 스케줄과 $L_{\text{simple}}$ 조건에서 NLL은 3.99에서 3.77로, FID는 32.5에서 31.3으로 개선된다.

코사인 스케줄은 같은 4K 단계와 $L_{\text{simple}}$에서 NLL을 3.77에서 3.68로, FID를 31.3에서 27.0으로 개선한다. 시간축의 정보 파괴 방식을 바꾼 결과가 가능도와 샘플 품질 양쪽에 나타난다.

하이브리드 손실은 코사인 조건에서 NLL을 3.68에서 3.62로 낮추면서 FID를 27.0에서 28.0으로 비슷한 수준에 유지한다. 반면 $L_{\text{vlb}}$ 직접 최적화는 NLL 3.57을 얻지만 FID가 56.7로 악화된다.

학습을 1.5M 반복으로 늘려도 같은 패턴이 남는다. $L_{\text{hybrid}}$는 NLL 3.57과 FID 19.2를 얻지만, $L_{\text{vlb}}$는 NLL을 3.53으로 더 낮추는 대신 FID가 40.1이다. 가능도 최적화가 자동으로 지각적 샘플 품질 최적화가 되지 않는다는 근거다. 중요도 샘플링은 직접 최적화의 경사 노이즈를 줄이지만, 목적함수 자체의 이 트레이드오프를 없애지는 않는다.

### 스케줄과 목적함수 — CIFAR-10

| Iters | $T$ | Schedule | Objective | NLL | FID |
|---:|---:|---|---|---:|---:|
| 500K | 1K | linear | $L_{\text{simple}}$ | 3.73 | 3.29 |
| 500K | 4K | linear | $L_{\text{simple}}$ | 3.37 | 2.90 |
| 500K | 4K | linear | $L_{\text{hybrid}}$ | 3.26 | 3.07 |
| 500K | 4K | cosine | $L_{\text{simple}}$ | 3.26 | 3.05 |
| 500K | 4K | cosine | $L_{\text{hybrid}}$ | 3.17 | 3.19 |
| 500K | 4K | cosine | $L_{\text{vlb}}$ | 2.94 | 11.47 |

CIFAR-10에서도 $T=1000$에서 4000으로 늘리면 선형 $L_{\text{simple}}$의 NLL이 3.73에서 3.37로, FID가 3.29에서 2.90으로 개선된다. 코사인 $L_{\text{simple}}$은 NLL 3.26, FID 3.05를 기록한다.

하이브리드 손실은 코사인 스케줄에서 NLL을 3.17까지 낮추고 FID 3.19를 유지한다. $L_{\text{vlb}}$는 가장 좋은 NLL 2.94를 얻지만 FID는 11.47로 나빠진다. ImageNet에서 관찰한 가능도와 샘플 품질의 트레이드오프가 CIFAR-10에서도 반복된다.

### 다른 가능도 기반 모델과의 비교

| Model | ImageNet NLL | CIFAR NLL |
|---|---:|---:|
| Glow | 3.81 | 3.35 |
| Flow++ | 3.69 | 3.08 |
| PixelCNN | 3.57 | 3.14 |
| SPN | 3.52 | - |
| NVAE | - | 2.91 |
| Very Deep VAE | 3.52 | 2.87 |
| PixelSNAIL | 3.52 | 2.85 |
| Image Transformer | 3.48 | 2.90 |
| Sparse Transformer | 3.44 | 2.80 |
| Routing Transformer | 3.43 | - |
| DDPM | 3.77 | 3.70 |
| DDPM (cont flow) | - | 3.10 |
| Improved DDPM | 3.53 | 2.94 |

Improved DDPM은 기존 DDPM의 ImageNet NLL 3.77을 3.53으로, CIFAR NLL 3.70을 2.94로 개선한다. CIFAR-10에서는 NVAE 2.91, Very Deep VAE 2.87, [PixelSNAIL](/posts/pixelsnail-an-improved-autoregressive-generative/) 2.85, Sparse Transformer 2.80보다는 높지만 [Flow++](/posts/flow-improving-flow-based-generative-models-with/) 3.08, PixelCNN 3.14, 기존 DDPM 및 연속 흐름 DDPM 3.10보다 낮다.

ImageNet에서는 Glow 3.81과 Flow++ 3.69보다 낮고 PixelCNN 3.57과도 경쟁할 수 있는 3.53을 기록한다. SPN, Very Deep VAE, PixelSNAIL도 3.52로 비슷한 범위다. 그러나 Image Transformer 3.48, Sparse Transformer 3.44, Routing Transformer 3.43에는 미치지 못한다. 따라서 “모든 가능도 모델보다 우수하다”가 아니라, 합성곱 기반의 강한 모델들과 경쟁 가능한 수준으로 DDPM의 가능도를 끌어올렸다는 해석이 맞다.

### 클래스 조건부 ImageNet의 품질과 커버리지

| Model | FID | Precision | Recall |
|---|---:|---:|---:|
| BigGAN-deep | 4.06 | 0.86 | 0.59 |
| Improved Diffusion (small) | 6.92 | 0.77 | 0.72 |
| Improved Diffusion (large) | 2.92 | 0.82 | 0.71 |

Improved Diffusion large는 FID 2.92로 BigGAN-deep의 4.06보다 낮다. Precision은 0.82로 BigGAN-deep의 0.86보다 낮지만, recall은 0.71로 0.59보다 높다. 즉, 이 비교에서 large 모델은 BigGAN-deep보다 정밀도는 낮지만 더 넓은 분포 범위를 포착하고 더 낮은 FID를 기록한다.

small 모델은 FID 6.92와 precision 0.77로 BigGAN-deep보다 불리하지만 recall은 0.72로 높다. 모델 용량을 늘리면서 FID와 precision은 개선되지만 recall은 0.72에서 0.71로 비슷하게 유지된다.

이 수치는 평가 조건과 함께 읽어야 한다. BigGAN-deep은 recall을 최대화하기 위해 truncation을 사용하지 않았고, 클래스 조건부 평가는 50K 생성 샘플을 사용했다. 10K 대신 50K를 사용하면 추정 FID가 약 2포인트 낮아질 수 있으므로 다른 표의 FID와 숫자만 직접 대조해서는 안 된다.

### 빠른 샘플링

분산을 고정한 $L_{\text{simple}}$ 모델은 샘플링 스텝을 줄이면 FID가 빠르게 악화된다. $\sigma_t^2=\beta_t$와 $\sigma_t^2=\tilde{\beta}_t$ 중 어느 쪽을 택해도 감소한 시간축에 충분히 적응하지 못한다.

반면 분산을 학습한 $L_{\text{hybrid}}$ 모델은 100스텝만으로 완전 학습 체크포인트의 최적에 가까운 FID를 얻는다. 이는 단축된 부분 수열에 대해 Eq. 18로 분산을 재계산하고, 모델이 학습한 $v$로 그 규모를 조절할 수 있기 때문이다.

![샘플링 스텝 수에 따른 모델별 FID](/assets/img/posts/improved-ddpm/figure8.png){: w="700" }
_그림 3. 학습된 분산을 사용하는 하이브리드 모델은 시간축을 크게 줄여도 품질 저하가 완만하지만, 고정 분산 모델은 스텝 감소에 더 민감하다._

다만 50스텝 미만의 매우 짧은 구간에서는 [DDIM](/posts/ddim/)이 $L_{\text{hybrid}}$ 모델보다 더 나은 샘플 품질을 보인다. 따라서 학습된 분산이 모든 스텝 예산에서 최선이라는 결론은 지원되지 않는다. 이 논문의 강점은 약 50~100스텝 구간까지 기존 확산 샘플링을 크게 단축했다는 데 있다.

## 계산량에 따른 스케일링

논문은 ImageNet $64\times64$에서 약 30M, 68M, 120M, 270M 파라미터 모델을 사용해 $10^{17}$부터 $10^{20}$ FLOPs 범위의 스케일링을 측정한다. FID와 NLL의 추세선은 각각 다음과 같다.

$$
\operatorname{FID}(C)
=
4.00+
\left(
2.500\times10^{-25}\cdot C
\right)^{-0.22}
$$

$$
\operatorname{NLL}(C)
=
3.40+
\left(
3.000\times10^{-15}\cdot C
\right)^{-0.17}
$$

$C$는 학습 계산량이다. 두 식 모두 계산량이 늘어날수록 지표가 낮아지지만 상수항에 접근하는 형태다. 지수가 음수이므로 더 많은 계산량을 투입할수록 개선 폭은 줄어든다.

![학습 계산량에 따른 FID와 NLL의 스케일링](/assets/img/posts/improved-ddpm/figure10.png){: w="700" }
_그림 4. 모델 크기와 학습 계산량을 늘리면 FID와 NLL이 모두 개선되지만, 검증 NLL의 스케일링은 FID보다 덜 우호적이다._

저자들은 검증 NLL이 계산량 증가에 따라 FID보다 덜 우호적으로 스케일링된다고 밝힌다. 가능한 원인으로는 확산 모델의 환원 불가능한 손실(irreducible loss)이 예상보다 높거나, 훈련 분포에 과적합했을 가능성을 든다. 추세선은 관측 범위의 경험적 관계이므로, 제시된 FLOPs 범위를 넘어선 규모에서도 같은 형태가 유지된다고 단정할 수는 없다.

## 순전파 횟수와 분산 출력의 교환

### 학습 비용과 생성 비용은 다르다

전체 확산 단계가 $T=4000$이어도 학습 표본 하나를 만들기 위해 4000단계를 실행하지는 않는다. Eq. 8로 임의의 $x_t$를 직접 만들기 때문이다. 그러나 생성은 역과정을 순차 실행하므로 스텝 수가 곧 신경망 순전파 횟수다.

이 차이는 경량화 관점에서 중요하다. 파라미터 수를 줄이지 않더라도 샘플링 스텝을 4000에서 100으로 줄이면 샘플 하나가 거치는 직렬 순전파 수가 크게 감소한다. 반면 각 순전파의 네트워크 크기와 활성화 메모리는 그대로다. 이 방법은 주로 시간축의 계산량을 줄이는 것이지, 모델 자체를 압축하는 양자화나 가지치기 방식은 아니다.

### 분산 출력의 비용

학습 가능한 분산을 위해 모델은 노이즈 예측뿐 아니라 차원별 $v$를 출력해야 한다. 출력과 관련된 계산 및 메모리가 추가되고, 학습에서는 VLB 계산과 목적함수 조정도 필요하다.

그 대신 얻는 이익은 샘플링 스텝 감소에 대한 강건성이다. 고정 분산 모델은 시간축을 줄였을 때 품질이 급격히 나빠지지만, 학습된 분산 모델은 약 100스텝까지 최적에 가까운 FID를 유지한다.

### 품질과 가능도의 충돌

$L_{\text{vlb}}$ 직접 최적화는 가장 좋은 NLL을 만들지만 FID는 크게 악화된다. $L_{\text{simple}}$은 샘플 품질에 유리하지만 분산을 학습하지 못한다. $L_{\text{hybrid}}$는 두 목표 사이에서 절충한다.

따라서 이 논문의 개선은 하나의 지표를 공짜로 높인 결과가 아니다. 더 나은 가능도를 위해 VLB 신호를 추가하되 평균 경로에는 그 경사를 차단하고, 계수도 0.001로 작게 유지한다. 저자들이 최종 모델을 $L_{\text{vlb}}$가 아니라 $L_{\text{hybrid}}$로 훈련했기 때문에 이론적으로 가능한 최적 로그 가능도에는 도달하지 못했다.

### 시간축 단축의 한계

100스텝에서는 학습된 분산이 높은 품질을 유지하지만, 50스텝 미만에서는 DDIM이 더 우수하다. 스텝 수를 계속 줄인다고 같은 장점이 유지되지는 않는다. 빠른 샘플링의 선택은 목표 latency와 허용 가능한 품질 저하 사이의 트레이드오프다.

## CIFAR-10과 ImageNet 64×64 밖의 범위

이 방법은 CIFAR-10과 ImageNet $64\times64$에서 공통된 경향을 보인다. 두 데이터셋 모두 $T$ 증가가 NLL을 개선하고, 하이브리드 손실이 샘플 품질을 비교적 유지하면서 NLL을 낮추며, $L_{\text{vlb}}$ 직접 최적화가 NLL과 FID 사이의 충돌을 만든다. 적어도 서로 다른 두 이미지 데이터셋에서 설계의 방향성이 반복되었다는 근거는 있다.

또한 클래스 조건부 ImageNet에서는 시간 임베딩에 클래스 임베딩을 더하는 간단한 방식으로 조건부 생성까지 확장했다. large 모델은 FID 2.92, precision 0.82, recall 0.71을 기록해 BigGAN-deep과 비교 가능한 품질 및 더 높은 recall을 보였다.

하지만 오디오에서의 적은 스텝 생성이 강한 조건 신호 없이도 이미지에 적용되는지를 확인한 것이지, 이 논문의 방법이 오디오나 다른 모달리티에서 동일한 성능을 낸다는 실험 근거는 아니다. 이미지 해상도 역시 제시된 실험은 CIFAR-10과 ImageNet $64\times64$에 한정된다. 더 높은 해상도나 다른 모달리티에서 코사인 스케줄의 같은 오프셋, 50~100스텝의 품질, 하이브리드 계수 0.001이 그대로 유효한지는 이 논문에서 확인되지 않는다.

## Eq. 14·18 구현 검증 순서

구현 단계에서는 다음 순서로 검증하는 편이 안전하다.

1. $\beta_t$, $\alpha_t$, $\bar{\alpha}_t$, $\tilde{\beta}_t$ 배열의 shape과 인덱스를 먼저 고정한다.
2. Eq. 8로 만든 $x_t$가 $t$ 증가에 따라 원본 신호를 잃는지 확인한다.
3. 코사인 스케줄에서 $s=0.008$과 $\beta_t\le0.999$ 클리핑 위치를 확인한다.
4. 모델 출력에서 $\epsilon_\theta$와 $v$의 shape이 입력 이미지와 맞는지 확인한다.
5. Eq. 14는 로그 분산을 보간한 뒤 지수화하며, $v$에 별도 제약을 추가하지 않는다.
6. $L_{\text{simple}}$과 $L_{\text{vlb}}$의 경로를 분리하고, VLB 경로의 $\mu_\theta$에만 stop-gradient를 적용한다.
7. $L_0$, 중간 KL 항, $L_T$의 경계 처리를 나눈다.
8. importance sampling은 모든 $t$에서 최근 값 10개가 쌓이기 전까지 균등 샘플링한다.
9. 부분 수열 $S$를 만들 때 반올림으로 인한 인덱스 문제와 순서를 확인한다.
10. 단축 샘플링에서는 원래 $\beta_t$를 재사용하지 않고 Eq. 18로 $\beta_{S_t}$와 $\tilde{\beta}_{S_t}$를 다시 계산한다.
11. FID를 비교할 때 생성 샘플 수가 10K인지 50K인지 함께 기록한다.
12. NLL 개선과 FID 개선을 같은 의미로 해석하지 않는다.

## NLL 스케일링과 50스텝 미만 구간

저자들이 밝힌 첫 번째 한계는 검증 NLL의 스케일링이다. 계산량을 늘렸을 때 FID보다 덜 우호적으로 개선되며, 확산 모델에 예상보다 큰 환원 불가능한 손실이 있거나 훈련 분포에 과적합했을 가능성이 있다. 논문은 두 가능성을 제시하지만 어느 쪽이 원인인지 확정하지 않는다.

두 번째 한계는 목적함수의 절충이다. 고품질 샘플을 유지하려고 $L_{\text{vlb}}$가 아니라 $L_{\text{hybrid}}$를 사용했으므로, 이론적으로 도달 가능한 최적 로그 가능도에는 이르지 못했다. 실제 표에서도 $L_{\text{vlb}}$가 더 낮은 NLL을 기록하지만 FID가 크게 나빠진다.

세 번째로, ImageNet $64\times64$의 NLL은 강한 합성곱 기반 모델들과 경쟁할 수 있지만 완전 트랜스포머 기반 모델에는 미치지 못한다. Improved DDPM의 3.53 bits/dim은 Routing Transformer 3.43과 Sparse Transformer 3.44보다 높다.

네 번째로, 빠른 샘플링의 우위에도 범위가 있다. 학습된 분산을 사용하는 모델은 100스텝에서 최적에 가까운 FID를 유지하지만, 50스텝 미만에서는 DDIM이 더 나은 품질을 보인다.

이 논문의 중요한 의미는 확산 모델의 병목을 단순히 네트워크 용량 문제로만 보지 않았다는 데 있다. 노이즈가 시간축에 배치되는 방식, 평균과 분산에 전달되는 손실, 시점 표본의 분산, 단축 시간축의 재매개변수화를 함께 바꾸었다. 결과적으로 모델의 파라미터 수를 직접 압축하지 않고도 생성 과정의 순전파 횟수를 크게 줄였다.

더 높은 해상도, 다른 모달리티, 50스텝 미만의 극단적인 저지연 조건에서 같은 설정이 유지되는지는 논문의 범위 밖이다.
