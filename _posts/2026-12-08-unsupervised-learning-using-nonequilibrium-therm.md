---
title: "Deep Unsupervised Learning using Nonequilibrium Thermodynamics"
seo_title: "확산 확률 모형 논문 리뷰: 비평형 열역학으로 만든 생성 모델"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/unsupervised-learning-using-nonequilibrium-therm/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-model, generative-model, variational-inference, density-estimation]
description: "데이터 분포의 구조를 작은 확산 단계로 지우는 전방 과정과 이를 되돌리도록 학습한 역방향 마르코프 연쇄로 생성 모형을 정의한 확산 확률 모형 논문을 정리한다. 로그 가능도 하한 K의 유도, 확산율 β 스케줄, r(x)를 곱한 사후분포 샘플링과 Table 1·2 결과의 해석 범위를 다룬다."
related: [ddpm, improved-ddpm, score-sde, variational-diffusion-models, auto-encoding-variational-bayes]
paper:
  authors: "Jascha Sohl-Dickstein, Eric A. Weiss, Niru Maheswaranathan, Surya Ganguli"
  venue: "ICML 2015"
  institutions: ["Stanford University", "UC Berkeley"]
  notable_authors: ["Jascha Sohl-Dickstein"]
  code: "https://github.com/Sohl-Dickstein/Diffusion-Probabilistic-Models"
---

Sohl-Dickstein 등의 이 논문은 먼저 데이터 분포의 구조를 작은 확산(diffusion) 단계로 천천히 지우는 전방 과정을 정한다. 그다음 그 과정을 거꾸로 되돌리는 마르코프 연쇄(Markov chain)를 학습해 생성 모형으로 쓴다. 모형을 역방향 연쇄의 끝점으로 직접 정의하므로 연쇄를 따라가면 샘플이 나온다. 각 전이의 확률을 해석적으로 계산할 수 있어 로그 가능도(log likelihood)의 하한도 KL 발산과 엔트로피 항으로 쓸 수 있다. 논문은 이 모형을 확산 확률 모형(diffusion probabilistic model)이라 부른다. 실험에서는 2차원 스위스 롤, 이진 시퀀스, MNIST, CIFAR-10, 나무껍질(bark), dead leaves 데이터로 모형을 학습해 로그 가능도(하한 또는 추정치)를 보고하고, 나무껍질 데이터에서는 사후분포 샘플링으로 인페인팅(inpainting)을 시연한다.

## 정규화 상수 Z 대신 확산 연쇄의 끝점으로 정의한 생성 모형

확률 모형에서는 다루기 쉬움(tractability)과 유연성(flexibility)이 서로 부딪쳐 왔다. 가우시안이나 라플라스 분포는 해석적으로 평가할 수 있고 데이터에 맞추기도 쉽지만, 풍부한 데이터셋의 구조를 제대로 기술하지 못한다. 반대로 임의의 음이 아닌 함수 $\phi(\mathbf{x})$로 $p(\mathbf{x}) = \phi(\mathbf{x})/Z$를 정의하면 임의의 데이터 구조에 맞출 수 있다. 대신 정규화 상수 $Z$를 계산하기가 일반적으로 어렵고, 평가·학습·샘플링에 대개 매우 값비싼 몬테카를로(Monte Carlo) 과정이 필요하다. 논문은 평균장 이론(mean field theory), 변분 베이즈(variational Bayes), contrastive divergence, score matching, pseudolikelihood 같은 근사가 이 상충을 완화할 뿐 없애지는 못한다는 데서 출발한다.

논문이 가져온 도구는 한 분포를 다른 분포로 서서히 바꾸는 마르코프 연쇄다. 비평형 통계물리의 Jarzynski 등식(Jarzynski, 1997)은 머신러닝에서 어닐드 중요도 샘플링(annealed importance sampling, AIS; Neal, 2001)으로 알려져 있으며, 이런 연쇄로 정규화 상수의 비율을 계산한다. 이때 연쇄는 따로 정의된 모형을 근사 평가하는 수단이다. 이 논문은 연쇄를 그렇게 쓰지 않고 연쇄 자체로 모형을 정의한다. 가우시안 같은 단순한 분포를 데이터 분포로 옮기는 생성 연쇄를 만들고, 그 연쇄의 끝점을 확률 모형으로 삼는다. 각 단계의 전이 확률을 해석적으로 평가할 수 있으면 연쇄 전체도 평가할 수 있고, 연쇄를 처음부터 끝까지 따라가는 샘플링이 곧 모형에서의 정확한 샘플링이 된다. 논문이 내세우는 네 가지 성질은 모형 구조의 유연성, 정확한 샘플링, 다른 분포와의 손쉬운 곱(사후분포 계산), 로그 가능도와 개별 상태 확률의 저렴한 평가다. 학습할 대상은 확산 과정에 가하는 작은 섭동(perturbation)이다. 저자들은 이 섭동을 추정하는 일이 해석적으로 정규화할 수 없는 단일 퍼텐셜 함수로 전체 분포를 기술하는 일보다 다루기 쉽다고 주장한다. 또 매끄러운 목표 분포라면 그 분포로 가는 확산 과정이 존재하므로 임의 형태의 데이터 분포를 담을 수 있다고 주장한다.

논문은 학습 목표의 변분 하한이 [Kingma & Welling (2013)](/posts/auto-encoding-variational-bayes/) 등 최근 변분 학습 연구와 Sminchisescu et al. (2006)의 하한과 비슷하다고 밝히면서도, 동기와 모형 형태는 다르다고 구분한다. 저자들이 드는 차이는 다섯 가지다. 변분 베이즈가 아니라 물리학의 준정적 과정과 AIS에서 틀을 가져왔다는 점, 학습한 분포에 다른 분포를 쉽게 곱할 수 있다는 점, 추론 모형 학습의 어려움을 다루는 방식, 몇 개가 아니라 수천 개의 층(시간 단계)을 학습한다는 점, 각 층(시간 단계)의 엔트로피 생성(entropy production)에 상·하한을 준다는 점이다. 셋째 항목에서 논문은 변분 추론에서는 추론 모형과 생성 모형 사이 목적함수의 비대칭 때문에 추론 모형 학습이 특히 어려울 수 있다고 본다. 이 논문은 전방(추론) 과정을 단순한 함수 형태로 제한해 역방향(생성) 과정이 같은 함수 형태를 갖게 하는 방식으로 이 어려움을 다룬다.

물리 쪽 배경으로 논문은 Kolmogorov 전방·후방 방정식(Feller, 1949)을 든다. 두 방정식은 전방 확산과 역방향 확산을 같은 함수 형태로 기술할 수 있음을 보여 준다. 그런데 시간 역전을 기술하는 후방 방정식(backward equation)을 쓰려면 시간에 따른 밀도 함수의 기울기를 알아야 한다. 이 논문의 알고리즘은 확산 과정의 유한 시간 역전을 데이터로 학습해 생성 모형으로 삼는다. 실험에서는 관련 연구 가운데 적대적 네트워크(adversarial networks)와 MCGSM을 직접 비교 대상으로 삼는다.

## 단위 공분산 가우시안으로 가는 전방 궤적과 같은 형태로 되돌리는 역방향 궤적

전방 과정은 데이터 분포 $q(\mathbf{x}^{(0)})$에서 출발해 해석적으로 다룰 수 있는 분포 $\pi$로 가는 마르코프 연쇄다. 아래 기호를 글 전체에서 쓴다. 확산 커널 $T_\pi$와 전체 단계 수 $T$는 같은 문자를 쓰지만 다른 대상이다.

| 기호 | 의미 |
|---|---|
| $\mathbf{x}^{(0)} \sim q(\mathbf{x}^{(0)})$ | 데이터 분포에서 뽑은 샘플 |
| $\mathbf{x}^{(t)},\ t=1,\dots,T$ | 확산 $t$단계 뒤의 상태, $T$는 전체 단계 수 |
| $\pi(\mathbf{y})$ | 해석적으로 다룰 수 있는 분포. 실험에서는 단위 공분산 가우시안 또는 독립 이항 분포 |
| $T_\pi(\mathbf{y}\mid\mathbf{y}';\beta)$ | $\pi$를 평형 분포로 갖는 마르코프 확산 커널, $\beta$는 확산율(diffusion rate) |
| $q(\cdot)$ | 전방(추론) 궤적의 분포 |
| $p(\cdot)$ | 학습되는 역방향(생성) 궤적의 분포 |
| $f_\mu,\ f_\Sigma$ / $f_b$ | 역방향 전이의 평균·공분산 / 비트 반전 확률을 내는 함수 |

$$
\pi(\mathbf{y}) = \int d\mathbf{y}'\, T_\pi(\mathbf{y}\mid\mathbf{y}';\beta)\,\pi(\mathbf{y}') \tag{1}
$$

$$
q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t-1)}) = T_\pi(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t-1)};\beta_t) \tag{2}
$$

$$
q(\mathbf{x}^{(0\cdots T)}) = q(\mathbf{x}^{(0)})\prod_{t=1}^{T} q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t-1)}) \tag{3}
$$

식 (1)은 커널 $T_\pi$를 한 번 적용해도 $\pi$가 바뀌지 않는다는 조건이다. 즉 $\pi$는 이 커널의 평형 분포다. 식 (2)는 $t$번째 전방 단계가 확산율 $\beta_t$를 쓰는 같은 커널이라는 정의이고, 식 (3)은 이 단계들을 곱해 전방 궤적 전체의 결합 분포를 만든다. 이 커널을 반복 적용하면 데이터 분포가 $\pi$로 점차 바뀐다. 실험에서 쓰는 커널은 단위 공분산 가우시안으로 가는 가우시안 확산과 독립 이항 분포로 가는 이항 확산, 두 가지다. 두 커널의 구체적인 식은 논문 부록 Table C.1에 있다. 전방 과정에는 데이터에 맞춰 학습하는 함수가 없고, 조정할 수 있는 것은 스케줄 $\beta_t$뿐이다.

생성 분포는 같은 궤적을 반대 방향으로 기술한다.

$$
p(\mathbf{x}^{(T)}) = \pi(\mathbf{x}^{(T)}) \tag{4}
$$

$$
p(\mathbf{x}^{(0\cdots T)}) = p(\mathbf{x}^{(T)})\prod_{t=1}^{T} p(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)}) \tag{5}
$$

역방향 연쇄는 $\pi$에서 출발하고(식 (4)), 학습된 전이 $p(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)})$를 $T$번 적용해 $\mathbf{x}^{(0)}$에 닿는다(식 (5)). 설계의 핵심은 각 전이를 어떤 분포족으로 두느냐다. 논문은 Feller(1949)를 근거로, 단계 크기 $\beta$가 작은 연속 확산의 극한에서는 가우시안 확산과 이항 확산 모두 역과정이 전방 과정과 같은 함수 형태를 갖는다고 말한다. $q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t-1)})$가 가우시안(이항)이고 $\beta_t$가 작으면 $q(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)})$도 가우시안(이항)이라는 뜻이다. 궤적이 길수록 $\beta$를 작게 잡을 수 있다. 따라서 단계 수를 늘리는 것이 역방향 전이를 단순한 분포족으로 두는 근거가 되고, 단계 수를 줄여 $\beta_t$를 키울수록 이 근거는 약해진다.

그 결과 학습할 대상은 함수 몇 개로 좁혀진다. 가우시안 역방향 전이에서는 평균 $f_\mu(\mathbf{x}^{(t)}, t)$와 공분산 $f_\Sigma(\mathbf{x}^{(t)}, t)$, 이항 전이에서는 비트 반전 확률 $f_b(\mathbf{x}^{(t)}, t)$다. 알고리즘의 계산 비용은 이 함수들의 평가 비용에 시간 단계 수를 곱한 값이다. 2.2절은 모든 결과에서 이 함수들을 다층 퍼셉트론(MLP)으로 정의했다고 적고, 비모수 방법을 포함한 다양한 회귀 기법도 쓸 수 있다고 덧붙인다. 그런데 3절 실험 서술에는 스위스 롤에 RBF(radial basis function) 네트워크를, 이미지에 멀티스케일 합성곱 구조를 썼다고 나온다. 재현할 때는 실험별 서술과 논문 부록 D를 기준으로 삼아야 한다.

식 (4)와 (5)를 순서대로 실행하면 가우시안 확산의 생성 과정이 된다.

```text
# 식 (4), (5)를 그대로 실행하는 생성 과정 (가우시안 확산)
x[T] ~ π                                            # 단위 공분산 가우시안
for t = T, T-1, ..., 1:
    x[t-1] ~ N( f_mu(x[t], t), f_Sigma(x[t], t) )   # 학습된 역방향 전이
return x[0]                                         # 비용: f_mu, f_Sigma 평가 × T
```

![스위스 롤 데이터의 전방 궤적, 학습된 역방향 궤적, 역방향 드리프트](/assets/img/posts/unsupervised-learning-using-nonequilibrium-therm/figure1.jpg){: w="700" }
_그림 1. 2차원 스위스 롤에서 학습한 모형. 열은 왼쪽부터 t=0, T/2, T다. 위 행은 데이터가 단위 공분산 가우시안으로 퍼지는 전방 궤적, 가운데 행은 학습된 평균·공분산 함수로 이를 되돌리는 역방향 궤적, 아래 행은 같은 역방향 과정의 드리프트 f_μ(x(t), t) − x(t)다._

이 절에 쓰인 식의 유도는 [가우시안의 합, 곱, 조건부 분포](/posts/math-gaussian/)에서 다룬다.

## 전방 궤적 위의 비율 평균으로 쓴 모형 확률과 준정적 극한

모형이 데이터에 주는 확률은 잠재 궤적 $\mathbf{x}^{(1\cdots T)}$ 전체를 적분한 값이다.

$$
p(\mathbf{x}^{(0)}) = \int d\mathbf{x}^{(1\cdots T)}\, p(\mathbf{x}^{(0\cdots T)}) \tag{6}
$$

이 적분은 단순하게는 계산할 수 없다. 논문은 AIS와 Jarzynski 등식에서 착안해, 피적분 함수에 전방 궤적 분포 $q(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})$를 곱하고 나눈 뒤(논문 식 (7)) 전방 궤적에 대한 평균 형태로 다시 쓴다.

$$
p(\mathbf{x}^{(0)}) = \int d\mathbf{x}^{(1\cdots T)}\, q(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})\,\frac{p(\mathbf{x}^{(0\cdots T)})}{q(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})} \tag{8}
$$

여기에 식 (3)과 (5)를 대입하면 단계별 전이 확률의 비로 표현된다.

$$
p(\mathbf{x}^{(0)}) = \int d\mathbf{x}^{(1\cdots T)}\, q(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})\cdot p(\mathbf{x}^{(T)})\prod_{t=1}^{T}\frac{p(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)})}{q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t-1)})} \tag{9}
$$

식 (9)는 다음 절차를 뜻한다. $\mathbf{x}^{(0)}$에서 시작한 전방 궤적을 뽑고, 그 궤적에서 역방향 전이 확률과 전방 전이 확률의 비를 단계마다 곱한 뒤 평균한다. 전방 궤적을 제안 분포로 쓰는 중요도 샘플링(importance sampling) 구조이며, 논문은 전방 궤적 샘플을 평균해 빠르게 평가할 수 있다고 말한다.

이 추정이 언제 정확해지는지는 식 (8)의 피적분 비율을 정의대로 나누어 보면 드러난다.

$$
\frac{p(\mathbf{x}^{(0\cdots T)})}{q(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})}
= p(\mathbf{x}^{(0)})\,\frac{p(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})}{q(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})}
$$

역방향 모형이 $\mathbf{x}^{(0)}$를 조건으로 궤적에 주는 분포가 전방 궤적 분포와 같다면, 이 비율은 어떤 궤적에서나 $p(\mathbf{x}^{(0)})$로 일정하다. 논문은 $\beta$가 무한히 작으면 두 궤적 분포를 같게 만들 수 있고, 그때는 전방 샘플 하나로 적분이 정확히 계산된다고 말한다. 위 식에 대입해 보면 이 주장을 확인할 수 있다. 통계물리에서는 이 경우를 준정적 과정(quasi-static process)이라 부른다. 같은 조건이 아래 학습 하한에서 등호 조건으로 다시 나온다.

## 젠슨 부등식에서 전방 사후분포 KL 합으로 정리되는 하한 K

학습은 데이터 분포에 대한 기대 로그 가능도를 최대화하는 문제다.

$$
L = \int d\mathbf{x}^{(0)}\, q(\mathbf{x}^{(0)})\log p(\mathbf{x}^{(0)}) \tag{10}
$$

식 (10)의 $\log p(\mathbf{x}^{(0)})$ 자리에 식 (9)를 넣으면 로그 안에 궤적 적분이 남는다(논문 식 (11)). 로그는 오목하므로 젠슨 부등식(Jensen's inequality)으로 로그를 적분 안으로 옮기면 하한이 된다.

$$
L \ge \int d\mathbf{x}^{(0\cdots T)}\, q(\mathbf{x}^{(0\cdots T)})\cdot\log\left[p(\mathbf{x}^{(T)})\prod_{t=1}^{T}\frac{p(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)})}{q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t-1)})}\right] \tag{12}
$$

젠슨 부등식이 무엇을 버렸는지 계산해 보면 이 하한의 성격이 분명해진다. 식 (3)과 (5)에 따라 식 (12)의 로그 안은 $p(\mathbf{x}^{(0\cdots T)})/q(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})$와 같다. 여기에 $p(\mathbf{x}^{(0\cdots T)}) = p(\mathbf{x}^{(0)})\,p(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})$를 넣으면 두 변의 차이는 다음과 같다.

$$
L - \mathrm{RHS}_{(12)} = \int d\mathbf{x}^{(0)}\,q(\mathbf{x}^{(0)})\,D_{KL}\!\left(q(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})\,\middle\|\,p(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})\right)
$$

$\mathrm{RHS}_{(12)}$는 식 (12)의 우변이고, $p(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})$는 역방향 모형이 $\mathbf{x}^{(0)}$를 관측했을 때 궤적에 주는 사후분포다. 버려진 양은 전방 궤적 분포와 모형의 사후 궤적 분포 사이의 KL이다. 이 KL은 두 분포가 같은 준정적 경우에 0이 되며, 논문이 그 경우 식 (13)의 부등호가 등호가 된다고 서술하는 것과 맞는다. 논문은 이 유도가 변분 베이즈의 로그 가능도 하한 유도와 나란하다고 밝힌다. 변분 방법과 대응시켜 보면, 추론 모형이 있던 자리에 $\beta$ 외에는 학습하지 않는 전방 과정이 들어간 구조로 읽을 수 있다.

논문 부록 B의 정리를 거치면 식 (12)는 다음 형태가 된다.

$$
L \ge K \tag{13}
$$

$$
K = -\sum_{t=2}^{T}\int d\mathbf{x}^{(0)}d\mathbf{x}^{(t)}\,q(\mathbf{x}^{(0)},\mathbf{x}^{(t)})\, D_{KL}\!\left(q(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)},\mathbf{x}^{(0)})\,\middle\|\,p(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)})\right) + H_q(\mathbf{X}^{(T)}\mid\mathbf{X}^{(0)}) - H_q(\mathbf{X}^{(1)}\mid\mathbf{X}^{(0)}) - H_p(\mathbf{X}^{(T)}) \tag{14}
$$

첫 항은 $t=2,\dots,T$ 각 단계의 KL 항이다. 학습된 역방향 전이 $p(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)})$를 전방 과정의 사후분포 $q(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)},\mathbf{x}^{(0)})$에 맞추며, 데이터와 $t$단계 상태의 쌍 $q(\mathbf{x}^{(0)},\mathbf{x}^{(t)})$에 대해 평균한다. 나머지 세 엔트로피 항은 전방 과정과 $p(\mathbf{x}^{(T)}) = \pi$(식 (4))만으로 정해지고 역방향 전이에는 의존하지 않는다. 따라서 $\beta$를 고정하면 다음 최대화는 KL 항들의 합을 최소화하는 것과 같다.

$$
\hat{p}(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)}) = \operatorname*{argmax}_{p(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)})} K \tag{15}
$$

논문은 이 KL과 엔트로피들이 해석적으로 계산된다고 밝힌다. 식 (14)의 적분 변수에는 $\mathbf{x}^{(t-1)}$이 없으므로, $\mathbf{x}^{(t-1)}$에 대한 기댓값은 KL 안에서 닫힌 형태로 처리되고 샘플로 추정할 변수는 $\mathbf{x}^{(0)}$와 $\mathbf{x}^{(t)}$뿐이다.

KL의 대상이 $\mathbf{x}^{(0)}$를 조건으로 둔 사후분포인 이유는 식 (12)의 로그 안을 전개하면 보인다. 식 (3)의 마르코프 성질에 따라 $t\ge2$에서 $q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t-1)})$에 $\mathbf{x}^{(0)}$를 조건으로 더해도 값은 같다. 여기에 베이즈 규칙을 적용하면 다음을 얻는다.

$$
q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t-1)}) = \frac{q(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)},\mathbf{x}^{(0)})\,q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(0)})}{q(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(0)})},\qquad t\ge 2
$$

이 식을 식 (12)의 $t\ge2$ 분모에 넣으면 $q(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(0)})/q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(0)})$ 인자들이 $t=2,\dots,T$에 걸쳐 망원(telescoping) 곱으로 소거되고, $q(\mathbf{x}^{(1)}\mid\mathbf{x}^{(0)})/q(\mathbf{x}^{(T)}\mid\mathbf{x}^{(0)})$만 남는다. 단계마다 남은 비 $p(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)})/q(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)},\mathbf{x}^{(0)})$의 로그를 $(\mathbf{x}^{(0)},\mathbf{x}^{(t)})$가 주어졌을 때 $\mathbf{x}^{(t-1)}$에 대해 평균하면 정확히 $-D_{KL}$이 된다. 또 $-\log q(\mathbf{x}^{(T)}\mid\mathbf{x}^{(0)})$의 기댓값은 $H_q(\mathbf{X}^{(T)}\mid\mathbf{X}^{(0)})$다. 이 밖에 $t=1$ 단계와 $p(\mathbf{x}^{(T)})$에 관한 항이 남으며, 이들을 포함해 식 (14)에 이르는 정리는 논문 부록 B를 따른다.

조건화가 필요한 이유는 계산 가능성으로 설명된다. 조건 없는 역과정 $q(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)})$는 베이즈 규칙상 주변분포 $q(\mathbf{x}^{(t-1)})$, 곧 데이터 분포 전체에 의존한다. 반면 $\mathbf{x}^{(0)}$를 조건으로 두면 $q(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)},\mathbf{x}^{(0)}) \propto q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t-1)})\,q(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(0)})$가 되어 전방 커널만으로 정해진다. 그래서 학습 신호가 알려진 분포에 대한 KL로 표현된다. 논문은 식 (15)로 확률 분포를 추정하는 일이 가우시안 열의 평균·공분산, 또는 베르누이 시행 열의 상태 반전 확률을 정하는 함수에 대한 회귀로 바뀐다고 정리한다. 각 확산 방식에서 추정할 구체적인 목표는 논문 부록 Table C.1에 있다.

식 (14)를 샘플로 추정해 최대화하는 한 가지 구성은 다음과 같다. 전방 궤적 하나에서 나온 각 $(\mathbf{x}^{(0)},\mathbf{x}^{(t)})$ 쌍은 $q(\mathbf{x}^{(0)},\mathbf{x}^{(t)})$의 샘플이므로, 궤적 하나로 모든 $t$의 KL 항을 함께 추정할 수 있다.

```text
# 식 (14)의 K를 최대화하는 학습 루프의 한 구성 (가우시안 확산)
repeat:
    x0 ← 학습 데이터에서 샘플                             # q(x(0))
    z[1..T] ← 노이즈를 뽑아 두고 미분하는 동안 고정        # frozen noise (다음 절)
    x[1..T] ← z와 β_1..T로 전방 커널을 순차 적용           # 식 (2), (3)
    K_hat ← − Σ_{t=2..T} KL( q(x(t-1) | x[t], x0) || N(f_mu(x[t], t), f_Sigma(x[t], t)) )
            + H_q(X(T)|X(0)) − H_q(X(1)|X(0)) − H_p(X(T))   # 닫힌 형태, 커널별 식은 논문 부록
    f_mu, f_Sigma의 파라미터와 β_2..T를 K_hat이 커지는 방향으로 갱신  # 논문의 최적화기는 SFO
    # β_1은 작은 상수로 고정
```

### 전방 과정이 정하는 역방향 단계의 조건부 엔트로피 경계

전방 과정을 알고 있으므로 역방향 각 단계의 조건부 엔트로피에도 상·하한을 줄 수 있다(2.6절).

$$
H_q(\mathbf{X}^{(t)}\mid\mathbf{X}^{(t-1)}) + H_q(\mathbf{X}^{(t-1)}\mid\mathbf{X}^{(0)}) - H_q(\mathbf{X}^{(t)}\mid\mathbf{X}^{(0)}) \le H_q(\mathbf{X}^{(t-1)}\mid\mathbf{X}^{(t)}) \le H_q(\mathbf{X}^{(t)}\mid\mathbf{X}^{(t-1)}) \tag{23}
$$

가운데 항은 전방 과정이 정하는 역방향 한 단계의 조건부 엔트로피다. 양 끝의 경계는 모두 조건부 전방 궤적 $q(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})$에만 의존하고 해석적으로 계산된다. 상한에 따르면 역방향 한 단계의 조건부 엔트로피는 같은 위치의 전방 단계 조건부 엔트로피를 넘지 않는다. 논문은 이 경계로 학습되는 역방향 전이를 제약할 수 있다고 적고 유도는 부록 A에 둔다. 3절 실험 서술에는 이 제약을 실제로 적용했는지가 나오지 않는다.

## 확산율 β의 학습: frozen noise와 고정된 첫 단계 분산

논문은 전방 궤적의 $\beta_t$ 선택이 학습된 모형의 성능에 중요하다고 보고 두 가지 유비를 든다. AIS에서는 중간 분포의 스케줄을 잘 잡으면 로그 분배 함수(log partition function) 추정의 정확도를 크게 높일 수 있다(Grosse et al., 2013). 열역학에서는 평형 분포 사이를 이동하는 스케줄이 잃는 자유 에너지의 양을 정한다.

가우시안 확산에서는 $\beta_{2\cdots T}$를 $K$에 대한 경사 상승(gradient ascent)으로 학습하고, 첫 단계의 분산 $\beta_1$은 과적합을 막기 위해 작은 상수로 고정한다. 그런데 $K$는 $q(\mathbf{x}^{(1\cdots T)}\mid\mathbf{x}^{(0)})$에서 뽑은 샘플에 대한 기댓값이어서, $\beta$가 바뀌면 적분하는 분포 자체가 바뀐다. 논문은 Kingma & Welling (2013)처럼 노이즈를 보조 변수로 두고 파라미터에 대한 편미분을 계산하는 동안 고정하는 'frozen noise'를 쓴다. 샘플을 $\beta$와 고정된 노이즈의 결정적 함수로 쓰는 재매개변수화(reparameterization) 방식이므로, 샘플이 $\beta$에 의존하는 경로가 명시적으로 드러나고 기울기가 샘플을 거쳐 $\beta$까지 전달된다.

이항 확산은 상태 공간이 이산이어서 frozen noise로 경사 상승을 할 수 없다. 대신 확산 단계마다 원래 신호의 일정 비율 $1/T$를 지우도록 스케줄을 $\beta_t = (T-t+1)^{-1}$로 고정한다. $\beta_t$를 직전 단계까지 남아 있던 신호 가운데 이번 단계에서 지우는 비율로 읽으면, $t$단계 뒤에 남는 신호의 비율은 망원 곱이 된다.

$$
\prod_{s=1}^{t}(1-\beta_s) = \prod_{s=1}^{t}\frac{T-s}{T-s+1} = \frac{T-t}{T}
$$

단계마다 원래 신호의 $1/T$씩 줄고, 마지막 단계에서는 $\beta_T = 1$이 되어 남은 신호가 모두 지워진다. 이 계산은 위 해석을 따른 보충 검산이며, $\beta_t$가 이항 커널에 들어가는 정확한 식은 논문 부록 Table C.1에 있다.

각주 2는 가우시안 확산에서도 이항 확산과 같은 고정 스케줄이 학습한 스케줄만큼 효과적이라는 최근 실험을 언급하지만, 그 실험의 수치는 적지 않는다. 그래서 $\beta$를 학습할지는 본문과 각주가 다르게 안내하는 구현 선택으로 남는다. 학습한다면 $\beta_1$ 고정과 frozen noise를 함께 갖춰야 한다.

## 단계마다 r(x)를 곱해 얻는 사후분포 샘플링과 나무껍질 인페인팅

잡음 제거나 결측값 추론처럼 사후분포가 필요한 작업에서는 모형 분포 $p(\mathbf{x}^{(0)})$에 두 번째 분포나 유계 양의 함수 $r(\mathbf{x}^{(0)})$를 곱한 $\tilde p(\mathbf{x}^{(0)}) \propto p(\mathbf{x}^{(0)})\,r(\mathbf{x}^{(0)})$를 다뤄야 한다. 논문은 변분 오토인코더(VAE), GSN, NADE와 대부분의 그래프 모형에서 이 곱이 비싸고 어렵다고 지적한다. 확산 모형에서는 $r$을 각 확산 단계의 작은 섭동으로 다루거나, 많은 경우 각 단계에 정확히 곱해 넣을 수 있다고 주장한다.

구성은 중간 분포마다 $r(\mathbf{x}^{(t)})$를 곱하는 데서 시작한다. 물결 표시는 이렇게 수정된 궤적에 속한 분포·전이를 뜻한다.

$$
\tilde q(\mathbf{x}^{(t)}) = \frac{1}{\tilde Z_t}\, q(\mathbf{x}^{(t)})\, r(\mathbf{x}^{(t)}) \tag{16}
$$

$\tilde Z_t$는 $t$번째 중간 분포의 정규화 상수다. 전방 연쇄는 인접한 두 상태의 결합분포를 두 방향으로 분해한 베이즈 관계를 만족한다. 수정된 연쇄도 수정된 주변분포에 대해 같은 관계를 만족해야 한다.

$$
q(\mathbf{x}^{(t+1)}\mid\mathbf{x}^{(t)})\, q(\mathbf{x}^{(t)}) = q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t+1)})\, q(\mathbf{x}^{(t+1)}) \tag{17}
$$

$$
\tilde q(\mathbf{x}^{(t+1)}\mid\mathbf{x}^{(t)})\, \tilde q(\mathbf{x}^{(t)}) = \tilde q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t+1)})\, \tilde q(\mathbf{x}^{(t+1)}) \tag{18}
$$

논문 부록 C의 유도에 따르면, 식 (18)을 만족하는 한 가지 방법은 각 전이에 도착 상태의 $r$을 곱하는 것이다.

$$
\tilde q(\mathbf{x}^{(t+1)}\mid\mathbf{x}^{(t)}) \propto q(\mathbf{x}^{(t+1)}\mid\mathbf{x}^{(t)})\, r(\mathbf{x}^{(t+1)}) \tag{19}
$$

$$
\tilde q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t+1)}) \propto q(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t+1)})\, r(\mathbf{x}^{(t)}) \tag{20}
$$

역방향 모형도 같은 방식으로 수정하면 $\tilde p$가 $\tilde q$에 대응한다.

$$
\tilde p(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t+1)}) \propto p(\mathbf{x}^{(t)}\mid\mathbf{x}^{(t+1)})\, r(\mathbf{x}^{(t)}) \tag{21}
$$

식 (21)을 적용하는 방법은 $r$의 성질에 따라 두 가지다. $r$이 충분히 매끄러우면 역방향 커널에 대한 작은 섭동으로 다룬다. 이때 $\tilde p$는 $p$와 같은 함수 형태를 유지하고, 가우시안 커널이면 평균과 공분산이, 이항 커널이면 반전 확률이 섭동된다. 섭동된 커널의 식은 논문 부록 Table C.1에 있다. $r$을 가우시안(또는 이항) 분포와 닫힌 형태로 곱할 수 있으면 섭동으로 근사할 필요 없이 역방향 커널에 직접 곱한다. 일부 좌표에 대한 델타 함수가 그런 경우이며, 인페인팅이 이에 해당한다.

$r$을 고를 때 논문은 궤적을 따라 천천히 변하는 함수를 권하고, 실험에서는 모든 단계에서 같은 $r$을 썼다.

$$
r(\mathbf{x}^{(t)}) = r(\mathbf{x}^{(0)}) \tag{22}
$$

논문이 제시하는 다른 선택은 $r(\mathbf{x}^{(t)}) = r(\mathbf{x}^{(0)})^{\frac{T-t}{T}}$이다. 지수가 $t=0$에서 1, $t=T$에서 0이므로 이 $r$은 $r(\mathbf{x}^{(0)})$에서 상수 1로 옮겨 가며, 역방향 궤적의 시작 분포에는 기여하지 않는다. 논문은 이 성질 덕분에 시작 샘플을 $\tilde p(\mathbf{x}^{(T)})$에서 뽑는 일이 여전히 쉽게 유지된다고 적는다.

나무껍질 인페인팅에서 $r(\mathbf{x}^{(0)})$은 알려진 픽셀에서는 관측값에 대한 델타 함수, 결측 픽셀에서는 상수다. 그림 5(b)에 따르면 역방향 궤적의 시작점 $\tilde p(\mathbf{x}^{(T)})$는 중앙 100×100 영역만 등방 가우시안 노이즈로 채우고 나머지 픽셀은 관측값으로 둔 이미지다. 식 (22)로 $r$을 모든 단계에서 같게 두었으므로 시작 분포에도 델타 함수가 곱해진 것으로 읽을 수 있다.

```text
# 인페인팅: r = 알려진 좌표에서는 관측값에 대한 델타 함수, 결측 좌표에서는 상수
# 식 (22)에 따라 모든 t에서 같은 r을 쓴다
x[T] ← 알려진 좌표 = 관측값, 결측 좌표 = 등방 가우시안 노이즈   # 그림 5(b)
for t = T-1, ..., 0:
    x[t] ~ p̃(x(t) | x[t+1]) ∝ p(x(t) | x[t+1]) · r(x(t))         # 식 (21)
    # 델타 함수가 알려진 좌표를 관측값에 고정하고,
    # 결측 좌표는 커널과 r의 곱을 닫힌 형태로 계산해 샘플한다
return x[0]
```

![나무껍질 이미지 인페인팅](/assets/img/posts/unsupervised-learning-using-nonequilibrium-therm/figure5.jpg){: w="800" }
_그림 5. (a) 나무껍질 원본 이미지(Lazebnik et al., 2005). (b) 중앙 100×100 영역을 등방 가우시안 노이즈로 바꾼 역방향 궤적의 시작점. (c) 나머지 이미지를 조건으로 사후분포에서 결측 영역을 샘플링한 결과. 논문은 인페인팅 영역 왼쪽으로 들어오는 균열처럼 장거리 공간 구조가 나타난다고 설명한다._

## 스위스 롤·이진 심박 시퀀스에서의 하한 K와 기준 분포 대비 개선량

모든 실험에서 목적함수와 기울기는 Theano로 계산했고, 학습에는 SFO(Sohl-Dickstein et al., 2014)를 썼다. Blocks 기반 참조 구현은 [GitHub](https://github.com/Sohl-Dickstein/Diffusion-Probabilistic-Models)에 공개되어 있다. Table 1은 각 모형의 로그 가능도 하한 $K$를 홀드아웃 세트에서 계산한 값이다. 오른쪽 열 $K - L_{null}$은 기준 대비 개선량이다. $L_{null}$은 확산의 끝 분포 $\pi(\mathbf{x}^{(0)})$, 즉 등방 가우시안이나 독립 이항 분포를 그대로 모형으로 썼을 때의 로그 가능도다.

| 데이터셋 | $K$ | $K - L_{null}$ |
|---|---|---|
| Swiss Roll | 2.35 bits | 6.45 bits |
| Binary Heartbeat | -2.414 bits/seq. | 12.024 bits/seq. |
| Bark | -0.55 bits/pixel | 1.5 bits/pixel |
| Dead Leaves | 1.489 bits/pixel | 3.536 bits/pixel |
| CIFAR-10 | 11.895 bits/pixel | 18.037 bits/pixel |
| MNIST | Table 2 참조 | |

단위가 bits, bits/seq., bits/pixel로 서로 다르므로 행끼리 비교하는 표가 아니다. 각 데이터셋에서 $K$가 기준 분포보다 얼마나 높은지를 읽어야 한다. 예를 들어 Bark의 $K$는 -0.55 bits/pixel로 음수다. 연속 데이터의 로그 밀도는 음수가 될 수 있고, 기준 대비 개선량은 1.5 bits/pixel로 양수다.

스위스 롤 실험에서는 2차원 스위스 롤 분포에 대해 RBF 네트워크로 $f_\mu$와 $f_\Sigma$를 만들었다. 그림 1이 학습된 역방향 궤적이다. 이진 심박(binary heartbeat) 데이터는 길이 20의 이진 시퀀스로, 다섯 칸마다 1이 오고 나머지는 0이다. 역방향 궤적의 베르누이 비율 $f_b$는 MLP로 만들었다. 원래 시퀀스에서 첫 펄스는 처음 다섯 칸에 균등하게 놓이므로, 참 분포에서 각 시퀀스의 로그 가능도는 $\log_2(1/5) = -2.322$ bits/seq.이다. 학습된 모형의 하한 $K$는 -2.414 bits/seq.로, 참 분포의 -2.322 bits/seq.보다 0.092 bits/seq. 낮다. 논문은 그림 2와 Table 1을 근거로 학습이 거의 완벽했다고 서술한다.

![이항 확산으로 학습한 심박 시퀀스 샘플링](/assets/img/posts/unsupervised-learning-using-nonequilibrium-therm/figure2.png){: w="800" }
_그림 2. 열은 왼쪽부터 t=0, T/2, T다. 오른쪽의 독립 이항 노이즈에서 시작해 학습된 비트 반전 확률을 가진 이항 확산으로 왼쪽 샘플에 이른다. 각 행은 독립 샘플이다. 보기 쉽게 첫 펄스가 첫 열에 오도록 이동해 그렸으며, 논문은 생성 샘플이 학습 데이터와 같다고 적는다._

## Dead leaves의 하한 K와 MNIST의 Parzen 추정 비교

이미지 실험은 모두 가우시안 확산을 쓰고, 공통으로 멀티스케일 합성곱 구조를 쓴다. 구조는 논문 부록 D.2.1과 Figure D.1에 있다. 다른 알고리즘과의 비교는 Table 2다.

| 데이터셋 | 모형 | 로그 가능도 |
|---|---|---|
| Dead Leaves | MCGSM | 1.244 bits/pixel |
| Dead Leaves | Diffusion | 1.489 bits/pixel |
| MNIST | Stacked CAE | 121 ± 1.6 bits |
| MNIST | DBN | 138 ± 2 bits |
| MNIST | Deep GSN | 214 ± 1.1 bits |
| MNIST | Diffusion | 220 ± 1.9 bits |
| MNIST | Adversarial net | 225 ± 2 bits |

두 데이터셋의 수치는 측정 방식이 다르다. Dead leaves 이미지는 멱법칙을 따르는 크기 분포에서 뽑은 원이 겹겹이 가려진 이미지다. 논문은 이 데이터가 구조를 해석적으로 다룰 수 있으면서도 자연 이미지의 통계적 복잡성을 많이 담고 있어 자연 이미지 모형의 시험대로 적합하다고 본다. 비교는 Theis et al. (2012)와 같은 학습·테스트 데이터로 했다. 확산 모형은 MCGSM의 1.244 bits/pixel에서 1.489 bits/pixel로 0.245 bits/pixel 높고, 논문은 이를 이 데이터셋의 최고 성능으로 보고한다. 확산 모형의 1.489는 Table 1의 $K$와 같은 값이므로 하한이다.

MNIST에서 확산 모형의 학습 알고리즘은 점근적으로 정확한 로그 가능도 하한을 준다. 하지만 기존 MNIST 결과 대부분은 모형 샘플로 계산한 Parzen 창(Parzen-window) 추정치다. 그래서 논문은 비교를 위해 Goodfellow et al. (2014)가 공개한 Parzen 창 코드로 로그 가능도를 추정했다. 확산 모형의 220 ± 1.9 bits는 Deep GSN의 214 ± 1.1 bits와 적대적 네트워크의 225 ± 2 bits 사이에 있고, 논문은 이를 최근 기법들과 비슷한 수준이라고 표현한다. 이 값은 샘플 기반 추정치이므로 Table 1의 $K$와 같은 축에서 읽을 수 없다.

![dead leaves 학습 이미지, MCGSM 샘플, 확산 모형 샘플](/assets/img/posts/unsupervised-learning-using-nonequilibrium-therm/figure4.jpg){: w="800" }
_그림 4. (a) dead leaves 학습 이미지, (b) 같은 데이터로 학습한 MCGSM(Theis et al., 2012)의 샘플, (c) 확산 모형의 샘플. 논문은 (c)가 비교적 일관된 가림 관계, 여러 스케일에 걸친 물체 크기 분포, 특히 작은 스케일의 원에 가까운 물체를 보인다고 설명한다._

CIFAR-10은 학습 이미지에 모형을 맞추고 샘플을 논문 그림 3에 보인다. Table 1의 $K$는 11.895 bits/pixel이고, 본문 표에 다른 모형과의 비교는 없다. 나무껍질 데이터는 Lazebnik et al. (2005)의 텍스처(T01–T04)로 학습했으며, 앞 절의 인페인팅 시연에 쓰였다.

## 수천 단계의 순차 샘플링과 작은 β 가정이 정하는 적용 범위

결론에서 저자들은 단계 수를 크게 하면 각 확산 단계의 역전 분포가 단순해져 추정하기 쉬워진다고 정리한다. 역방향 전이를 가우시안이나 이항 분포로 두는 근거도 $\beta_t$가 작다는 조건이다. 그 대가로 샘플을 하나 만들 때마다 $f_\mu, f_\Sigma$(또는 $f_b$)를 $T$번 순서대로 평가해야 하고, 논문은 수천 단계를 다룬다. 본문 3절에는 단계 수를 바꿔 가며 품질과 시간을 비교한 실험이 없으므로, 단계 수와 품질 사이의 교환 비율은 본문 실험으로는 정량적으로 확인되지 않는다.

평가에 대한 주장도 조건을 함께 읽어야 한다. 초록과 결론은 정확한 샘플링과 확률 평가를 강조하지만, 실험에서 보고된 확산 모형의 수치는 식 (13)의 하한 $K$(Table 1)이거나 MNIST처럼 샘플 기반 Parzen 추정치다. 이 하한은 전방과 역방향 궤적 분포가 같은 준정적 극한에서 등호가 된다. 유한한 $T$에서 $p(\mathbf{x}^{(0)})$ 자체를 추정하려면 식 (9)를 전방 궤적 샘플로 평균하는 경로가 있지만, 실험 표에는 그렇게 얻은 값이 보고되지 않는다.

일반화 근거의 범위도 제한적이다. 임의의 매끄러운 분포로 가는 확산 과정이 존재한다는 논증이 유연성 주장의 근거로 제시되지만, 실험은 2차원 스위스 롤, 길이 20 이진 시퀀스, MNIST, CIFAR-10, 나무껍질, dead leaves에 한정된다. 이산 데이터는 이항 확산을 쓴 장난감 과제 하나뿐이다. 다른 모형과 수치로 비교한 데이터셋은 dead leaves와 MNIST이고, MNIST 비교는 샘플 기반 Parzen 추정에 의존한다. 사후분포 계산에서도 실험은 모든 단계에서 같은 $r$을 쓰는 식 (22)의 선택만 썼으므로, 시작 분포에 기여하지 않는 다른 선택이 실제로 어떻게 동작하는지는 이 논문 본문에서 확인되지 않는다.
