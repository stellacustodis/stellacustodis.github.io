---
title: "FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models"
seo_title: "FFJORD 논문 리뷰: 구조 제약 없는 연속 정규화 흐름"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/ffjord-free-form-continuous-dynamics-for-scalabl/
categories:
  - AI
  - Paper Review
tags: [paper-review, normalizing-flow, neural-ode, density-estimation, generative-model]
description: "연속 정규화 흐름의 야코비안 트레이스를 Hutchinson 추정기로 편향 없이 O(D)에 추정해, 구조 제약이 없는 신경망으로 밀도 추정과 한 번의 샘플링을 함께 지원하는 FFJORD를 정리한다. 표 데이터·이미지·VAE 결과와 ODE 솔버 평가 횟수가 정하는 비용도 함께 다룬다."
related: [neural-ordinary-differential-equations, auto-encoding-variational-bayes]
paper:
  authors: "Will Grathwohl, Ricky T. Q. Chen, Jesse Bettencourt, Ilya Sutskever, David Duvenaud"
  venue: "ICLR 2019"
  presentation: "Oral"
  institutions: ["University of Toronto", "Vector Institute", "OpenAI"]
  notable_authors: ["Ilya Sutskever"]
  arxiv: "https://arxiv.org/abs/1810.01367"
---

FFJORD(Free-form Jacobian of Reversible Dynamics)는 상미분방정식(ordinary differential equation, ODE)으로 정의한 연속 정규화 흐름(continuous normalizing flow, CNF)의 로그밀도 계산에 Hutchinson 트레이스(trace) 추정기를 결합한 생성모델이다. 데이터 차원을 $D$라 하면, ODE 솔버가 동역학을 한 번 평가할 때마다 붙는 트레이스 계산 비용이 정확한 계산의 $O(D^2)$에서 $O(D)$로 줄고, 로그밀도는 편향 없는(unbiased) 확률적 추정값으로 얻는다. 이산 흐름이 행렬식 계산을 싸게 만들려고 두었던 구조 제약도 사라진다. 동역학을 제약 없는 신경망으로 두고도 데이터로 직접 학습하고, 한 번의 ODE 풀이로 샘플링할 수 있다. 논문은 이를 표 데이터·이미지 밀도 추정과 VAE의 변분 추론에서 검증하고, ODE 솔버의 함수 평가 횟수가 무엇에 따라 달라지는지 분석한다.

## 야코비 행렬식 비용 때문에 구조를 제한해 온 가역 생성모델

가역 생성모델의 학습 신호는 변수변환 공식(change of variables formula)에서 나온다. 정규화된 기저분포 $p_z(z)$를 가역함수 $f:\mathbb{R}^D\to\mathbb{R}^D$로 변형해 $x=f(z)$를 만들면, $x$의 로그밀도는 다음과 같다.

$$
\log p_x(x) = \log p_z(z) - \log \det \left| \frac{\partial f(z)}{\partial z} \right|
\tag{1}
$$

$\partial f(z)/\partial z$는 $f$의 야코비안(Jacobian)이다. 둘째 항은 $f$가 밀도를 국소적으로 얼마나 늘이거나 줄이는지를 보정한다. 일반적인 $D\times D$ 야코비안의 로그 행렬식은 $O(D^3)$이 들기 때문에, 기존 연구는 $f$의 구조를 제한해 이 항을 싸게 만들었다. 논문은 이를 세 계열로 정리한다.

| 계열 | 행렬식을 싸게 만드는 제약 | 남는 비용·제약 |
|---|---|---|
| 정규화 흐름(normalizing flow) (Rezende & Mohamed, 2015; Berg et al., 2018) | 함수 형태를 제한해 행렬식 항등식을 이용 | 다루기 쉬운 해석적 역함수가 없어, 데이터로 직접 학습하는 동시에 샘플링까지 할 수는 없다. 변분 추론의 근사 사후분포로 쓰인다 |
| 자기회귀 변환 (Kingma et al., 2016; Oliva et al., 2018) | 차원 순서를 정해 야코비안을 하삼각행렬로 만든다 | 표 데이터 밀도 추정에 강하지만, 역변환에 $f$를 $D$번 순차 평가해야 해 $D$가 크면 감당하기 어렵다 |
| 분할 변환 (Dinh et al., 2014; 2017) | 차원을 나누고 아핀 변환을 적용 | 행렬식과 역변환이 모두 싸고 합성곱 구조를 쓸 수 있어 이미지에 강하다. 그 대신 차원 분할이라는 구조 제약이 남는다 |

논문은 기저분포를 변수변환으로 옮기면서 밀도 추정과 샘플링을 모두 모델의 한 번 패스로 효율적으로 수행하는 모델을 가역 생성모델이라 부른다. 변수변환을 쓰지 않는 생성모델은 이 두 가지 중 하나를 갖추지 못한다. GAN은 닫힌 형태의 우도가 없어 판별기를 따로 학습해 분포 간 다이버전스(divergence)를 추정해야 한다. 자기회귀 모델은 샘플링에 최소 $O(D)$번의 평가가 필요하다. VAE는 주변우도의 하한만 효율적으로 제공한다.

[Chen et al.(2018)](/posts/neural-ordinary-differential-equations/)의 CNF는 변환을 ODE로 정의해 로그 행렬식을 트레이스 연산으로 바꿨고, 주된 계산 병목을 $O(D^3)$에서 $O(D^2)$로 낮췄다. 그 덕분에 더 표현력 있는 구조를 쓸 수 있게 되었다. 원래 정규화 흐름(Rezende & Mohamed, 2015)의 각 층은 은닉 유닛이 하나뿐인 1층 신경망이지만, 평면(planar) CNF의 순간 변환은 은닉 유닛이 많은 1층 신경망이다. 그래도 $O(D^2)$ 비용을 피하려면 여전히 제한된 구조군을 써야 했다. FFJORD는 남은 트레이스 비용을 $O(D)$ 추정으로 바꿔 이 구조 제한을 없앤다.

논문의 Table 1은 이 위치를 네 가지 능력으로 정리한다. 아래 표의 마지막 네 행(Normalizing Flows부터)이 변수변환 공식을 쓰는 방법이다.

| 방법 | 데이터로 학습 | 한 번 패스 샘플링 | 정확한 로그우도 | 자유 형태 야코비안 |
|---|:---:|:---:|:---:|:---:|
| Variational Autoencoders | ✓ | ✓ | ✗ | ✓ |
| Generative Adversarial Nets | ✓ | ✓ | ✗ | ✓ |
| Likelihood-based Autoregressive | ✓ | ✗ | ✓ | ✗ |
| Normalizing Flows | ✗ | ✓ | ✓ | ✗ |
| Reverse-NF, MAF, TAN | ✓ | ✗ | ✓ | ✗ |
| NICE, Real NVP, Glow, Planar CNF | ✓ | ✓ | ✓ | ✗ |
| FFJORD | ✓ | ✓ | ✓ | ✓ |

변수변환 계열 가운데 자유 형태 야코비안 칸까지 채운 것은 FFJORD뿐이다. 반대로 VAE와 GAN은 구조 제약이 없는 대신 정확한 로그우도를 주지 못한다.

이 절에 쓰인 식의 유도는 [야코비안과 변수변환, Hutchinson 대각합 추정](/posts/math-change-of-variables/)에서 다룬다.

## 로그 행렬식을 트레이스의 시간 적분으로 바꾼 연속 정규화 흐름

CNF의 생성 과정은 다음과 같다. 기저분포에서 $z_0\sim p_{z_0}(z_0)$를 뽑고, 매개변수 $\theta$를 가진 동역학 $f(z(t),t;\theta)$로 초기값 문제(initial value problem) $z(t_0)=z_0$, $\partial z(t)/\partial t=f(z(t),t;\theta)$를 푼다. 그 해 $z(t_1)$이 데이터 $x\in\mathbb{R}^D$다. 이 과정에서 로그밀도는 순간 변수변환 공식(instantaneous change of variables)을 따른다.

$$
\frac{\partial \log p(z(t))}{\partial t} = -\mathrm{Tr}\left(\frac{\partial f}{\partial z(t)}\right)
\tag{2}
$$

이를 시간 전체에 걸쳐 적분하면 총 변화량이 나온다.

$$
\log p(z(t_1)) = \log p(z(t_0)) - \int_{t_0}^{t_1} \mathrm{Tr}\left(\frac{\partial f}{\partial z(t)}\right) dt
\tag{3}
$$

식 (1)에서 로그 행렬식이 있던 자리에 동역학 야코비안의 트레이스를 시간으로 적분한 값이 들어간다. 트레이스가 양수인 구간에서는 로그밀도가 줄어든다. 트레이스는 대각 성분만 필요하므로, 정확히 계산해도 비용이 $O(D^3)$이 아니라 $O(D^2)$이다. 그 대신 수치 ODE 솔버를 도입해야 한다.

![기저분포가 학습된 연속 동역학을 따라 목표 분포로 바뀌는 과정](/assets/img/posts/ffjord-free-form-continuous-dynamics-for-scalabl/figure1.png){: w="400" }
_그림 1. 시작 시각의 단순한 기저분포가 학습된 동역학을 적분하는 동안 끝 시각의 목표 분포로 바뀐다. 식 (3)이 따라가는 경로다._

데이터 $x$의 로그우도를 평가하려면 $x$에서 거꾸로 $z_0$를 찾아야 하고, 트레이스도 그 궤적 위의 $z(t)$에서 평가해야 한다. 그래서 상태와 로그밀도 차이를 한 벡터로 묶어 $t_1$에서 $t_0$로 함께 적분한다.

$$
\underbrace{\begin{bmatrix} z_0 \\ \log p(x) - \log p_{z_0}(z_0) \end{bmatrix}}_{\text{solutions}}
= \underbrace{\int_{t_1}^{t_0} \begin{bmatrix} f(z(t), t; \theta) \\ -\mathrm{Tr}\left(\dfrac{\partial f}{\partial z(t)}\right) \end{bmatrix} dt}_{\text{dynamics}},
\qquad
\underbrace{\begin{bmatrix} z(t_1) \\ \log p(x) - \log p(z(t_1)) \end{bmatrix} = \begin{bmatrix} x \\ 0 \end{bmatrix}}_{\text{initial values}}
\tag{4}
$$

풀이의 첫 성분은 $x$를 생성하는 $z_0$이고, 둘째 성분은 로그밀도의 변화량이다. 둘째 성분에 $\log p_{z_0}(z_0)$를 더하면 $\log p(x)$가 된다.

둘째 성분의 부호는 식 (2)에서 다시 유도해 확인해 둘 필요가 있다. $\log p(x)$는 상수이므로, 식 (2)에서 $\log p(x)-\log p(z(t))$의 시간 미분은 $+\mathrm{Tr}(\partial f/\partial z(t))$다. 이를 $t_1$의 초기값 0에서 $t_0$까지 적분하면 $t_0$에서의 값은 $-\int_{t_0}^{t_1}\mathrm{Tr}(\partial f/\partial z(t))\,dt$가 되어 식 (3)과 일치한다. 인쇄된 식 (4)는 이 성분의 피적분 함수를 $-\mathrm{Tr}$로 적고 있어, 같은 구간 $\int_{t_1}^{t_0}$로 풀면 부호가 반대로 나온다. 구현할 때는 식 (2)·(3)을 기준으로 부호를 맞추는 편이 안전하다.

식 (4)의 해가 존재하고 유일하려면 $f$와 그 1계 도함수가 립시츠 연속(Lipschitz continuous)이어야 한다. 논문은 매끄러운 립시츠 활성함수를 쓴 신경망이면 실제로 이 조건을 만족시킬 수 있다고 본다. 실험에 쓰인 비선형 함수도 tanh와 softplus다.

학습은 식 (3)을 최대화하는 것이고, 이 목적함수는 $\theta$로 매개변수화된 초기값 문제의 해를 거친다. 해에 작용하는 스칼라 손실 $L(z(t_1))$(식 (5))에 대해, Pontryagin(1962)의 결과에 따르면 기울기도 또 하나의 초기값 문제로 주어진다.

$$
\frac{dL}{d\theta} = -\int_{t_1}^{t_0} \left(\frac{\partial L}{\partial z(t)}\right)^T \frac{\partial f(z(t), t; \theta)}{\partial \theta}\, dt
\tag{6}
$$

$-\partial L/\partial z(t)$를 ODE의 수반 상태(adjoint state)라 부른다. Chen et al.(2018)은 블랙박스 솔버로 $z(t_1)$을 구한다. 그다음 $\partial L/\partial z(t_1)$을 초기값으로 솔버를 한 번 더 호출해 식 (6)을 계산한다. 역전파의 연속 시간 대응물이며, FFJORD 실험도 이 수반 방법(adjoint method)으로 역전파한다.

## Hutchinson 추정기와 벡터-야코비안 곱으로 만든 O(D) 로그밀도 추정

$\mathrm{Tr}(\partial f/\partial z(t))$를 정확히 계산하려면 야코비안의 대각 성분마다 $f$의 미분을 따로 구해야 한다. 논문은 이 비용을 $O(D^2)$, 즉 $f$를 $D$번 평가하는 것과 비슷한 수준으로 적는다. FFJORD는 두 가지 사실을 결합해 이 비용을 피한다.

첫째, 역방향 자동미분(reverse-mode automatic differentiation)을 쓰면 벡터-야코비안 곱(vector-Jacobian product) $v^T\partial f/\partial z$를 $f$를 한 번 평가하는 것과 비슷한 비용으로 얻는다. 둘째, 행렬의 트레이스는 잡음 벡터로 만든 이차형식의 기댓값으로 쓸 수 있다.

$$
\mathrm{Tr}(A) = \mathbb{E}_{p(\epsilon)}\left[\epsilon^T A \epsilon\right]
\tag{7}
$$

식 (7)은 임의의 $D\times D$ 행렬 $A$와, $\mathbb{E}[\epsilon]=0$, $\mathrm{Cov}(\epsilon)=I$를 만족하는 $D$차원 분포 $p(\epsilon)$에 대해 성립한다. 성분으로 전개하면 $\mathbb{E}[\epsilon^T A\epsilon]=\sum_{i,j}A_{ij}\,\mathbb{E}[\epsilon_i\epsilon_j]$이다. 두 조건에서 $\mathbb{E}[\epsilon_i\epsilon_j]=\delta_{ij}$이므로 대각합만 남는다. 이 기댓값을 몬테카를로로 추정하는 것이 Hutchinson 트레이스 추정기이며, $\epsilon$은 보통 표준정규분포나 라데마허(Rademacher) 분포에서 뽑는다. 계산 순서는 이렇다. $\epsilon^T(\partial f/\partial z)$를 벡터-야코비안 곱 한 번으로 구하고, 이를 $\epsilon$과 내적한다. 그러면 트레이스 추정값 하나를 $f$ 한 번 평가에 가까운 비용으로 얻는다.

ODE 안에서는 $\epsilon$을 함수 평가마다 새로 뽑지 않고, 한 번의 풀이 동안 고정한다. 논문이 밝힌 목적은 솔버 호출 하나 안에서 동역학을 결정적으로 유지하는 것이다. 이렇게 해도 편향이 생기지 않는다는 것은 식 (8)이 보인다.

$$
\begin{aligned}
\log p(z(t_1)) &= \log p(z(t_0)) - \int_{t_0}^{t_1} \mathrm{Tr}\left(\frac{\partial f}{\partial z(t)}\right) dt \\
&= \log p(z(t_0)) - \int_{t_0}^{t_1} \mathbb{E}_{p(\epsilon)}\left[\epsilon^T \frac{\partial f}{\partial z(t)} \epsilon\right] dt \\
&= \log p(z(t_0)) - \mathbb{E}_{p(\epsilon)}\left[\int_{t_0}^{t_1} \epsilon^T \frac{\partial f}{\partial z(t)} \epsilon\, dt\right]
\end{aligned}
\tag{8}
$$

둘째 줄은 식 (7)을 적분 안에 대입한 것이고, 셋째 줄은 기댓값과 시간 적분의 순서를 바꾼 것이다. 셋째 줄에서 기댓값 안에 있는 것은 고정된 $\epsilon$ 하나에 대한 결정적 적분이다. 따라서 풀이마다 $\epsilon$을 하나 뽑아 적분하면 로그밀도의 편향 없는 추정값이 된다.

미니배치 전체 절차는 논문의 Algorithm 1과 같다. 아래 의사코드의 함수는 모두 추상 함수다. `vjp`와 `matrix_multiply`는 앞에서 설명한 트레이스 추정의 두 단계, 즉 벡터-야코비안 곱 $g=\epsilon^T(\partial f/\partial z)$와 $g$·$\epsilon$의 내적을 맡는다. `sample_unit_variance`는 단위 분산 잡음을 뽑고, `odeint`는 ODE를 풀며, `log_p_z0`는 기저분포의 로그밀도를 계산한다.

```python
def ffjord_log_density(f_theta, x, t0, t1):
    eps = sample_unit_variance(x.shape)       # 적분 밖에서 한 번 뽑아 고정, x와 같은 shape

    def f_aug(state, t):                      # 상태에 로그밀도 동역학을 덧붙인다
        z_t, _ = state
        f_t = f_theta(z_t, t)                 # 동역학 평가
        g = vjp(f_theta, z_t, t, eps)         # eps^T (df/dz) at z(t), 역방향 자동미분
        tr_est = matrix_multiply(g, eps)      # eps^T (df/dz) eps: 트레이스의 편향 없는 추정
        return [f_t, -tr_est]                 # 상태와 로그밀도의 동역학

    z, delta_logp = odeint(f_aug, [x, 0], t0, t1)
    return log_p_z0(z) - delta_logp           # 로그밀도 변화량을 더한다
```

Algorithm 1은 $x$를 $t_0$에 놓고 $t_1$까지 적분한 뒤, 끝점 $z$를 기저분포로 평가한다. 앞 절의 생성 과정은 $z_0$를 $t_0$에, 데이터를 $t_1$에 두므로 시간 축이 반대다. 이 규약에서는 식 (3)이 $\log p_{z_0}(z)=\log p(x)-\int_{t_0}^{t_1}\mathrm{Tr}\,dt$가 된다. 그래서 $-\mathrm{Tr}$ 동역학으로 얻은 $\Delta\log p$를 빼는 마지막 줄이 식 (3)과 정확히 맞는다. 구현에서는 생성 방향, 적분 방향, 로그밀도 성분의 부호를 한 규약으로 통일해야 한다.

실험의 구현 조건은 다음과 같다.

- **시간 입력**: 동역학 신경망 $f$는 현재 상태 $z(t)\in\mathbb{R}^D$와 시각 $t\in\mathbb{R}$를 입력으로 받는다. 하이퍼네트워크 등 여러 방식을 시도했지만, 모든 층의 입력에 $t$를 이어 붙이는 방식이 잘 동작해 모든 실험에 이 방식을 썼다.
- **솔버**: ODE는 Shampine(1986)의 계수표(tableau)를 쓴 Runge-Kutta 4(5) 적응형 솔버로 풀었다. GPU 기반 솔버와 수반 방법 구현을 사용했고, 수치 오차가 무시할 수준이 되도록 허용오차를 낮게 잡았다.
- **학습과 평가의 트레이스**: Hutchinson 추정기는 학습에 쓰고, 테스트 결과는 정확한 트레이스로 보고했다. 예외는 MNIST·CIFAR10 밀도 추정 모델이다. 이 둘은 정확한 트레이스 계산이 계산량 때문에 현실적이지 않아 추정기를 그대로 썼고, 추정기 때문에 생기는 검증 집합 로그우도의 분산은 $10^{-4}$ 미만이었다.

비용은 $f$를 한 번 평가하는 데 $O(DH)$가 든다고 가정하고 비교한다. 여기서 $H$는 $f$의 가장 큰 은닉 차원이다.

| 모델 | 우도 계산 비용 |
|---|---|
| 식 (1)을 쓰는 변환 $L$개를 쌓은 모델 | $O((DH+D^3)L)$ |
| CNF (정확한 트레이스) | $O((DH+D^2)\hat L)$ |
| FFJORD | $O((DH+D)\hat L)$ |

$L$은 쌓은 변환의 개수이고, $\hat L$은 ODE 솔버가 $f$를 평가한 횟수다. $\hat L$은 미리 정해지지 않는다. FFJORD가 줄인 것은 평가 한 번당 드는 트레이스 항이며, 전체 비용은 여전히 $\hat L$에 비례한다.

## 가장 좁은 은닉층으로 옮겨 계산하는 트레이스

Hutchinson 추정기로 $\mathrm{Tr}(A)$를 추정할 때 분산은 $\|A\|_F^2$를 따라 점근적으로 커진다(Hutchinson, 1989). 저자들은 이로부터 차원이 작을수록 분산이 줄 것이라고 추측한다. 동역학 신경망에 입력 차원 $D$보다 좁은 폭 $H$의 은닉층, 즉 병목(bottleneck)이 있으면 트레이스의 순환 성질을 쓸 수 있다. $f=g\circ h$로 나누고 $h(z)\in\mathbb{R}^H$로 두면, $\partial h/\partial z$는 $H\times D$, $\partial g/\partial h$는 $D\times H$ 행렬이다.

$$
\underbrace{\mathrm{Tr}\left(\frac{\partial f}{\partial z}\right)}_{D\times D}
= \underbrace{\mathrm{Tr}\left(\frac{\partial g}{\partial h}\frac{\partial h}{\partial z}\right)}_{D\times D}
= \underbrace{\mathrm{Tr}\left(\frac{\partial h}{\partial z}\frac{\partial g}{\partial h}\right)}_{H\times H}
= \mathbb{E}_{p(\epsilon)}\left[\epsilon^T \frac{\partial h}{\partial z}\frac{\partial g}{\partial h}\epsilon\right]
\tag{9}
$$

첫 등호는 연쇄법칙이고, 둘째 등호는 $\mathrm{Tr}(AB)=\mathrm{Tr}(BA)$다. 따라서 마지막 기댓값의 $\epsilon$은 $D$차원이 아니라 $H$차원이다. 은닉층이 여럿이면 그중 가장 작은 폭을 $H$로 고른다. 저자들은 이 변형이 행렬의 노름을 줄여 추정기의 분산을 낮추는 데 도움이 될 수 있다고 적는다. 이 절의 $H$는 가장 좁은 은닉 폭이며, 앞의 비용 식에서 가장 큰 은닉 차원을 뜻하던 $H$와 다르다.

효과는 MNIST에서 인코더-디코더 구조의 학습 손실로 비교했다(논문 Figure 4). 한쪽은 $D\times D$ 야코비안에 추정기를 직접 쓰고, 다른 쪽은 병목 트릭으로 $H\times H$로 줄였으며, 각각을 가우시안 잡음과 라데마허 잡음으로 학습했다. 병목 트릭은 $\epsilon$을 가우시안에서 뽑을 때 수렴을 빠르게 했지만, 라데마허 분포에서는 더 빠른 수렴이 관찰되지 않았다. Figure 4의 캡션은 병목 구조로 분산을 줄여 학습을 빠르게 할 수 있다고 요약하지만, 본문이 보고한 이득은 가우시안 잡음에 한정된다.

## 2차원 다봉·불연속 분포에서 Glow와 갈린 지점

2차원 데이터 실험에서는 등방성 가우시안을 변형해 다봉(multi-modal) 분포와 불연속 분포를 학습했다. 2차원 데이터셋 모두에서 ODE 솔버의 평가 횟수는 대략 70~100회였고, 그래서 비교 대상인 Glow는 이산 층 100개로 맞췄다.

결과는 두 모델이 봉우리 사이의 저확률 구간을 다루는 방식에서 갈린다. Glow는 단봉 기저분포를 늘려 여러 봉우리를 만들지만, 분리된 영역 사이의 저확률 구간을 표현하는 데 어려움을 겪었다. FFJORD는 분리된 봉우리를 표현했고, 불연속 밀도도 그럴듯하게 근사했다(그림 2의 가운데 행).

![2차원 분포에서 데이터, Glow, FFJORD가 학습한 밀도 비교](/assets/img/posts/ffjord-free-form-continuous-dynamics-for-scalabl/figure2.jpg){: w="500" }
_그림 2. 2차원 분포에서 데이터(왼쪽)와 Glow(가운데), FFJORD(오른쪽)가 학습한 밀도. 불연속 밀도는 가운데 행의 체커보드다._

## 표 데이터 5종과 MNIST·CIFAR10 음의 로그우도 비교

실제 데이터 실험은 두 묶음이다. 하나는 Papamakarios et al.(2017)의 방식으로 전처리한 표 데이터 5종(POWER, GAS, HEPMASS, MINIBOONE, BSDS300)이고, 다른 하나는 이미지 데이터 MNIST와 CIFAR10이다. 아래 표는 테스트 데이터의 음의 로그우도이며 낮을수록 좋다. 단위는 표 데이터가 nats, 이미지가 bits/dim이다.

| 모델 | POWER | GAS | HEPMASS | MINIBOONE | BSDS300 | MNIST | CIFAR10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real NVP | -0.17 | -8.33 | 18.71 | 13.55 | -153.28 | 1.06\* | 3.49\* |
| Glow | -0.17 | -8.15 | 18.92 | 11.35 | -155.07 | 1.05\* | 3.35\* |
| FFJORD | -0.46 | -8.59 | 14.92 | 10.43 | -157.40 | 0.99\* (1.05†) | 3.40\* |
| MADE | 3.08 | -3.56 | 20.98 | 15.59 | -148.85 | 2.04 | 5.67 |
| MAF | -0.24 | -10.08 | 17.70 | 11.75 | -155.69 | 1.89 | 4.31 |
| TAN | -0.48 | -11.19 | 15.12 | 11.01 | -157.03 | - | - |
| MAF-DDSF | -0.62 | -11.96 | 15.09 | 8.86 | -157.73 | - | - |

`*`는 멀티스케일 합성곱 구조, `†`는 합성곱 인코더-디코더 구조를 쓴 단일 흐름의 결과다.

표 데이터에서 가역 모델끼리 비교하면, FFJORD는 다섯 데이터셋 모두에서 Real NVP와 Glow보다 낮다. 예를 들어 HEPMASS에서 Real NVP는 18.71, Glow는 18.92이고 FFJORD는 14.92다.

자기회귀 모델과 비교하면 결과가 엇갈린다. FFJORD는 GAS(-8.59 대 MAF -10.08)를 제외한 네 데이터셋에서 MAF보다 낮다. TAN과의 비교에서 논문은 MINIBOONE(10.43 대 11.01)을 언급하지만, 표를 그대로 읽으면 HEPMASS(14.92 대 15.12)와 BSDS300(-157.40 대 -157.03)에서도 FFJORD가 TAN보다 낮고, POWER와 GAS에서는 TAN이 낮다. 가장 성능이 좋은 MAF-DDSF는 POWER, GAS, MINIBOONE, BSDS300에서 가장 낮은 값을 기록했다. HEPMASS에서는 FFJORD의 14.92가 표 안의 최저값이지만, 부록의 3회 실행 표준편차가 FFJORD ±0.08, MAF-DDSF(15.09) ±0.40이어서 두 값의 범위가 겹친다.

논문은 이 비교의 조건도 함께 적는다. 이들 자기회귀 모델은 샘플링에 $O(D)$번의 순차 계산이 필요하고, MAF-DDSF는 해석적으로 샘플링할 수 없다. 표 데이터에서 FFJORD보다 낮은 값을 낸 모델들은 모두 FFJORD가 유지하는 효율적 샘플링을 갖추지 않았다.

이미지에서는 두 가지 구조를 썼다. 신경망 하나로 정의한 단일 흐름 FFJORD는 MNIST에서 1.05 bits/dim으로, Glow(1.05)·Real NVP(1.06)와 같은 수준이다. Glow와 Real NVP는 여러 흐름을 합성해야 이 성능에 도달한다. FFJORD도 Glow·Real NVP처럼 여러 흐름을 멀티스케일로 쌓으면 MNIST에서 0.99로 낮아진다. CIFAR10에서는 3.40으로, Glow의 3.35보다 높고 Real NVP의 3.49보다 낮다. 논문은 이를 Glow와 비슷한 성능으로 기술하며, 이때 쓴 파라미터가 Glow의 2% 미만이라고 밝힌다. 비교 조건에도 차이가 하나 있다. Glow는 학습된 기저분포를 쓰고, FFJORD와 Real NVP는 고정된 가우시안을 쓴다.

부록에 따르면 단일 흐름 인코더-디코더 구조는 MNIST에는 맞았지만, CIFAR10과 Street View House Numbers처럼 더 복잡한 이미지 데이터는 학습하지 못했다. 표의 CIFAR10 값도 멀티스케일 구조(3.40)의 결과다. 두 구조의 구성은 다음과 같다.

- **단일 흐름**: 필터 수가 64→64→128→128인 합성곱 층 4개(두 층마다 stride 2로 다운샘플)와, 이를 대칭으로 되짚는 전치 합성곱 층 4개로 이루어진다.
- **멀티스케일**: Dinh et al.(2017)에서 착안했다. 흐름 $N$개, 공간 해상도를 줄이고 채널을 늘리는 squeeze 연산, 다시 흐름 $N$개로 이루어진 scale block을 쌓는다. MNIST는 scale block 3개, CIFAR10은 4개를 쓰고 $N=2$다. 각 흐름은 필터 64개, 커널 크기 3인 합성곱 층 3개로 이루어진다.

두 구조 모두 softplus를 쓴다.

![MNIST와 CIFAR10에 대한 FFJORD 샘플과 데이터](/assets/img/posts/ffjord-free-form-continuous-dynamics-for-scalabl/figure3.png){: w="800" }
_그림 3. MNIST(왼쪽)와 CIFAR10(오른쪽)에 대한 FFJORD 샘플(윗줄)과 실제 데이터(아랫줄)._

표 데이터 모델은 격자 탐색으로 구조를 골랐다. 탐색 범위는 흐름 수 1·2·5·10, 흐름당 은닉층 1~4개, 데이터 차원의 5·10·20배인 은닉 차원, tanh와 softplus이며, 데이터셋마다 가장 좋은 설정을 썼다.

비용 면에서 논문은 FFJORD가 일반적으로 경쟁 방법보다 느리다고 밝힌다. 대신 수반 방법의 메모리 효율 덕분에 훨씬 큰 배치를 쓸 수 있었다. 표 데이터에서는 최대 10,000, 이미지에서는 900이다. 이미지 모델은 Adam으로 500 에폭 학습했고, 학습률은 0.001에서 시작해 250 에폭 이후 0.0001로 낮췄다. 학습에는 GPU 6장으로 약 5일이 걸렸다.

## VAE 사후분포 흐름에 쓴 저랭크 가중치 갱신

변분 추론 실험에서는 VAE의 근사 사후분포에 FFJORD 흐름을 넣었다. 비교 대상은 흐름이 없는 VAE, Planar Flow, IAF(Inverse Autoregressive Flow), Sylvester 정규화 흐름이고, 데이터는 MNIST, Omniglot, Frey Faces, Caltech Silhouettes다. 공정한 비교를 위해 인코더·디코더 구조와 학습 설정은 Berg et al.(2018)을 그대로 따랐다. 같은 7층 인코더와 디코더, Adam, 학습률 0.001, 배치 크기 100을 썼고, 검증 성능이 100 에폭 동안 개선되지 않으면 멈추는 조기 종료도 같다. 바꾼 것은 근사 사후분포의 흐름뿐이다.

VAE에서는 인코더가 흐름의 매개변수를 입력 $x$의 함수로 출력하는 구성이 흔하다. 그러나 FFJORD에서 그렇게 하면 수치적으로 적분하기 너무 어려운 미분방정식이 나왔다고 논문은 보고한다. 그래서 인코더는 전역 가중치 행렬에 대한 저랭크 갱신과 입력 의존 편향만 출력하고, FFJORD 내부의 각 층은 다음 형태를 갖는다.

$$
\text{layer}(h; x, W, b) = \sigma\left(\left(\underbrace{W}_{D_{out}\times D_{in}} + \underbrace{\hat U(x)}_{D_{out}\times k}\,{\underbrace{\hat V(x)}_{D_{in}\times k}}^{T}\right) h + \underbrace{b}_{D_{out}\times 1} + \underbrace{\hat b(x)}_{D_{out}\times 1}\right)
\tag{10}
$$

$h$는 층 입력, $\sigma$는 원소별 활성함수, $D_{in}$과 $D_{out}$은 층의 입출력 차원이다. $W$와 $b$는 모든 입력이 공유하고, $\hat U(x)$, $\hat V(x)$, $\hat b(x)$는 인코더가 $x$마다 출력한다. $\hat U(x)\hat V(x)^T$는 $D_{out}\times D_{in}$ 행렬이지만 랭크가 $k$ 이하이므로, 입력에 따라 달라지는 부분은 랭크 $k$의 갱신과 편향으로 제한된다. 식 (10)의 shape로 세면 인코더가 층마다 내는 값은 $(D_{out}+D_{in})k+D_{out}$개로, 층의 가중치와 편향 전체를 내는 경우의 $D_{out}D_{in}+D_{out}$개보다 적으려면 $k<D_{out}D_{in}/(D_{out}+D_{in})$이어야 한다.

동역학 구조는 격자 탐색으로 골랐다.

- **탐색 범위**: 은닉층 1·2개, 은닉 차원 512·1024·2048, 흐름 단계 1·2·5, 갱신 랭크 1·20·64.
- **선택된 설정**: MNIST는 랭크 64(은닉층 2개, 은닉 차원 1024, 흐름 2단계)를 썼고, Omniglot·Frey Faces·Caltech Silhouettes는 랭크 20을 썼다. 활성함수는 Caltech Silhouettes만 tanh이고 나머지는 softplus다.
- **학습 비용**: GPU 한 장으로, 데이터셋에 따라 4시간에서 3일이 걸렸다.

| 모델 | MNIST | Omniglot | Frey Faces | Caltech Silhouettes |
|---|---:|---:|---:|---:|
| No Flow | 86.55 ± .06 | 104.28 ± .39 | 4.53 ± .02 | 110.80 ± .46 |
| Planar | 86.06 ± .31 | 102.65 ± .42 | 4.40 ± .06 | 109.66 ± .42 |
| IAF | 84.20 ± .17 | 102.41 ± .04 | 4.47 ± .05 | 111.58 ± .38 |
| Sylvester | 83.32 ± .06 | 99.00 ± .04 | 4.45 ± .04 | 104.62 ± .29 |
| FFJORD | 82.82 ± .01 | 98.33 ± .09 | 4.39 ± .01 | 104.03 ± .43 |

표는 테스트 데이터의 음의 ELBO로, 낮을수록 좋다. Frey Faces만 bits/dim이고 나머지는 nats이며, 3회 실행의 평균과 표준편차다.

논문은 실험한 모든 데이터셋에서 FFJORD가 다른 정규화 흐름보다 좋다고 정리하며, 실제로 FFJORD의 평균은 네 데이터셋 모두에서 가장 낮다. 간격의 크기는 데이터셋마다 다르다. MNIST(82.82±.01 대 Sylvester 83.32±.06)와 Omniglot(98.33±.09 대 Sylvester 99.00±.04)에서는 차이가 양쪽 표준편차보다 뚜렷이 크다. Frey Faces(4.39±.01 대 Planar 4.40±.06)에서는 간격이 Planar의 표준편차보다 작고, Caltech Silhouettes(104.03±.43 대 Sylvester 104.62±.29)에서는 간격이 두 표준편차와 같은 자릿수다. 이 두 데이터셋의 우위는 3회 실행의 변동에 비해 작다.

## NFE를 정하는 것은 데이터 차원보다 분포 변형의 난이도

순간 변수변환 식 (2)를 적분하는 전체 비용은 $O(DH\hat L)$이다. 여기서 $\hat L$은 적응형 솔버가 쓴 함수 평가 횟수(number of function evaluations, NFE)다. 모델을 한 번 평가하는 데 $O(DH)$가 들고, 실무에서는 $H$를 $D$에 가깝게 잡는다. 이산 변수변환 식 (1)의 일반형은 $O(D^3)$이 들기 때문에, $\hat L$ 자체가 $D$와 함께 커지는지가 문제가 된다.

논문은 잠재 차원 $D$를 16, 32, 48, 64로 늘려 가며 FFJORD 흐름을 쓴 VAE를 학습하고 학습 중 NFE를 기록했다(논문 Figure 5). 모든 모델에서 NFE는 학습이 진행될수록 커졌지만, $D$와 무관하게 같은 값으로 수렴했다. 저자들은 이를 사고 실험으로 뒷받침한다. 데이터 분포와 기저분포가 모두 $\mathbb{R}^D$의 등방성 가우시안이면, 최적의 미분방정식은 어떤 $D$에서도 0이고 평가 횟수도 0이다. 이로부터 저자들은 평가 횟수가 데이터 차원이 아니라 분포의 복잡도, 더 구체적으로는 그 밀도를 기저분포로 옮기기가 얼마나 어려운지에 달려 있다고 결론짓는다. 이 결론의 근거는 16~64차원 VAE 잠재 공간에서의 관찰과 하나의 극단적인 예이므로, 차원과 무관함을 일반적으로 증명한 결과가 아니라 이 범위에서 관찰된 경향으로 읽어야 한다.

이미지에서는 구조 선택이 NFE를 바꾼다. 멀티스케일 구조(Dinh et al., 2017)는 Real NVP와 Glow의 확장성에 핵심이었다. 논문은 MNIST에서 파라미터 수가 비슷한 단일 스케일 인코더-디코더 FFJORD와 멀티스케일 FFJORD를 비교하고, 순전파와 역전파를 합한 전체 NFE에 대해 손실을 그렸다(그림 4). 단일 스케일 모델은 멀티스케일 모델의 약 절반만 함수를 평가하지만 같은 성능에 도달하지 못했다. FFJORD에서 멀티스케일 구조는 더 낮은 bits/dim을 주는 대신 더 많은 솔버 평가를 요구한다.

![MNIST에서 단일 스케일과 멀티스케일 FFJORD의 NFE 대비 bits/dim](/assets/img/posts/ffjord-free-form-continuous-dynamics-for-scalabl/figure6.png){: w="500" }
_그림 4. MNIST에서 단일 스케일과 멀티스케일 FFJORD의 전체 NFE 대비 bits/dim. 멀티스케일이 더 많은 평가를 쓰고 더 낮은 값에 도달한다._

## 학습 중 커지는 NFE와 솔버 허용오차가 정하는 실제 비용

비용 식의 $\hat L$은 미리 정해지지 않으며, 데이터와 모델 구조, 모델 매개변수에 따라 달라진다. 저자들은 이 값이 학습이 진행될수록 커지는 경향이 있다고 밝힌다. 수반 방법 덕분에 메모리가 일정하게 유지되더라도, $\hat L$은 감당하기 어려울 만큼 커질 수 있다. 가중치 감쇠(weight decay)나 스펙트럴 정규화(spectral normalization, Miyato et al., 2018) 같은 정규화로 이 값을 줄일 수 있지만, 그러면 성능이 약간 떨어지는 경향이 있다.

둘째 한계는 솔버의 종류에서 온다. 해의 존재·유일성에 관한 약한 가정만 있으면 이론적으로는 어떤 미분방정식도 모델링할 수 있다. 그러나 범용 ODE 솔버에 의존하는 한, 효율적으로 풀리는 비경직(non-stiff) 방정식으로 범위가 제한된다. 경직(stiff) 동역학용 솔버도 있지만, 같은 오차를 얻는 데 $f$를 훨씬 많이 평가한다. 저자들은 작은 가중치 감쇠만으로도 ODE를 비경직으로 유지하기에 충분했다고 보고한다. 결론에서도 예측 성능을 해치지 않으면서 NFE를 줄이는 방법을 향후 과제로 꼽고, 이것이 더 높은 차원의 데이터로 확장하는 데 결정적이라고 본다.

보고된 로그밀도가 솔버의 출력이라는 점도 구현 조건에 해당한다. 적응형 솔버는 누적 오차를 예측해, 오차가 사용자가 정한 허용오차 아래로 내려가도록 스텝 크기를 조절한다. 부록에 따르면 허용오차가 너무 낮으면 기계 정밀도 오차에 부딪힌다. 반대로 너무 높으면 오차가 커져 학습 목적함수가 편향되고, 학습 동역학이 발산할 수 있다.

저자들은 이를 직접 측정했다. 그림 1의 예제로 학습한 모델의 밀도를 매우 촘촘한 격자에서 리만 합으로 적분하고, 허용오차에 따라 적분값과 1의 차이를 보았다(그림 5). atol과 rtol은 같은 값으로 설정했다. 수치 오차는 허용오차와 같은 자릿수를 따랐고, 학습 중에는 허용오차가 $10^{-5}$보다 크면 오차를 무시할 수 없었다. 대부분의 실험은 성능이 적당하면서 평가 횟수가 적은 $10^{-5}$를 썼고, 표 데이터 실험은 atol $10^{-8}$, rtol $10^{-6}$을 썼다. FFJORD의 로그우도 수치를 재현하거나 비교할 때는 허용오차도 실험 조건으로 함께 확인해야 한다.

![솔버 허용오차에 따른 모델 밀도 적분값의 오차](/assets/img/posts/ffjord-free-form-continuous-dynamics-for-scalabl/figure8.png){: w="800" }
_그림 5. 허용오차를 바꾸며 모델 밀도를 수치 적분한 결과. 같은 결과를 로그 축(왼쪽)과 선형 축(오른쪽)으로 그렸다._
