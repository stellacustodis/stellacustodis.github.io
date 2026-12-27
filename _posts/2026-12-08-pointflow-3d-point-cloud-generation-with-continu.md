---
title: "PointFlow: 3D Point Cloud Generation with Continuous Normalizing Flows"
seo_title: "PointFlow 논문 리뷰: 연속 정규화 흐름으로 3D 점군 생성하기"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/pointflow-3d-point-cloud-generation-with-continu/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, normalizing-flow, vae, 3d-generation]
description: "PointFlow는 점 구름을 형태의 분포와 형태 위 점의 분포라는 두 층으로 보고, 두 층을 모두 연속 정규화 흐름으로 모델링해 변분 하한 하나로 학습한다. ShapeNet 생성 실험에서 기존 지표가 학습 세트보다 생성 모델에 더 좋은 점수를 주는 문제와 1-NNA 도입 근거, 재구성·표현 학습 결과를 정리한다."
related: [neural-ordinary-differential-equations, variational-lossy-autoencoder, auto-encoding-variational-bayes, pointgrow-autoregressively-learned-point-cloud-g]
paper:
  authors: "Guandao Yang, Xun Huang, Zekun Hao, Ming-Yu Liu, Serge Belongie, Bharath Hariharan"
  venue: "ICCV 2019"
  presentation: "Oral"
  institutions: ["Cornell University", "Cornell Tech", "NVIDIA"]
  notable_authors: ["Serge Belongie"]
  url: "https://www.guandaoyang.com/PointFlow/"
  code: "https://github.com/stevenygd/PointFlow"
---

PointFlow는 3D 점 구름(point cloud) 생성을 "분포들의 분포"를 배우는 문제로 정식화한다. 한 형태는 그 표면 위 점들의 분포로 보고, 한 범주는 형태들의 분포로 본다. 두 층은 모두 연속 정규화 흐름(continuous normalizing flow, CNF)으로 모델링한다. 흐름이 가역이어서 로그 우도를 계산할 수 있으므로, 모델 전체를 변분 하한(ELBO) 하나로 끝에서 끝까지(end-to-end) 학습한다. 이 과정에서 Chamfer 거리나 EMD 같은 집합 거리는 학습 목적함수에 쓰지 않는다.

## 점 구름을 고정 크기 N×3 행렬로 다룰 때 생기는 문제

많은 점 구름 합성 연구는 형태마다 미리 정한 N개의 점을 뽑아 N×3 행렬을 만들고, 여기에 기존 생성모델을 적용했다. Gadelha et al.은 변분 오토인코더(VAE)를, Zamorski et al.은 적대적 오토인코더(AAE)를 적용했다. Achlioptas et al.은 원 데이터 공간과 사전학습한 오토인코더의 잠재 공간 양쪽에서 GAN을 학습했고, 이 두 방식이 뒤 실험의 r-GAN과 l-GAN이다. 이 오토인코더들은 Chamfer 거리(CD)나 earth mover's distance(EMD)처럼 두 점 집합 사이의 거리를 재는 휴리스틱 손실로 학습된다. Sun et al.의 자기회귀 모델([PointGrow](/posts/pointgrow-autoregressively-learned-point-cloud-g/))은 이산 점 분포에서 한 번에 한 점씩 생성하는데, 이 모델도 형태당 점 수가 고정되어 있다.

저자들은 고정 크기 행렬 표현의 문제를 다음과 같이 정리한다.

- 생성할 수 있는 점 수가 고정된다. 점을 더 얻으려면 별도의 업샘플링 모델이 필요하다.
- 점 집합의 순열 불변성(permutation invariance)을 무시하므로 파라미터 효율이 떨어질 수 있다.
- 휴리스틱 집합 거리를 재구성 목적함수로 쓰면 VAE·AAE가 원래 갖던 확률적 해석이 성립하지 않는다.
- 정확한 EMD는 계산이 느리다. 근사하면 기울기가 편향되거나 잡음이 낄 수 있다.
- Achlioptas et al.은 CD가 주변 점 분포(marginal point distribution)의 모드에 과도하게 몰린 점 구름을 잘못 선호한다고 보고했다.

FoldingNet의 계단식(cascade) 디코더와 AtlasNet의 혼합(mixture) 디코더는 2차원 균등분포를 대상 점 분포로 보내는 방식으로 점 수 고정 문제를 피했다. 그러나 이 방법들도 확률적 보장이 없는 집합 거리에 의존한다. 또한 형태마다 점의 분포만 배우고 형태들의 분포는 배우지 않는다. Li et al.의 PC-GAN은 WGAN 손실의 변형과 EMD를 결합한 "sandwiching" 재구성 목적함수를 쓰고, 형태 분포는 잠재 공간에 따로 학습한 GAN으로 얻는다. PointFlow는 로그 우도의 변분 하한 하나를 끝에서 끝까지 최대화하므로 다단계 학습이 필요 없다. 저자들은 GAN 기반 방법에서 흔한 불안정성 문제도 없다고 주장한다.

생성모델 계열 가운데 흐름 기반 모델과 자기회귀 모델은 모두 정확한 우도를 평가할 수 있다. 저자들의 정리에 따르면 둘 중 흐름 기반 모델의 샘플링 효율이 훨씬 높다. 집합들의 집합을 다룬 선행 연구로는 Edwards and Storkey의 계층적 VAE인 Neural Statistician이 있다. 이 연구는 집합마다 표본이 몇 개뿐인 few-shot 상황을 주로 다루며, 집합 분류와 주어진 집합으로부터의 표본 생성에 초점을 둔다. PointFlow는 집합들의 분포 자체를 배우고 새 집합을 생성하는 데 초점을 둔다. 저자들은 재구성 우도와 사전 분포를 모두 정규화 흐름으로 모델링하므로 로그 우도에 대해 더 촘촘한(tighter) 하한을 쓴다고 설명한다.

## 형태의 분포와 형태 위 점의 분포라는 두 층

한 범주의 형태 집합을 $\mathcal{X} = \{X_i\}_{i=1}^N$으로, 각 형태를 3D 점 집합 $X_i = \{x^i_j\}_{j=1}^{M_i}$로 쓴다. 점 $x^i_j \in \mathbb{R}^3$은 형태별 점 분포 $Q^i(x)$의 표본이며, $Q^i$는 보통 물체 표면 위의 균등분포다. 형태 $X_i$는 그 범주의 형태들이 어떻게 생겼는지를 나타내는 분포 $Q(X)$의 표본이다. 형태마다 점 수 $M_i$가 다를 수 있다는 점에서 이 정식화는 고정 크기 행렬 표현과 다르다. 목표는 두 가지다. 새 형태를 샘플링할 수 있어야 하고, 한 형태에서 원하는 개수의 점을 샘플링할 수 있어야 한다.

점 수준에서는 3차원 유클리드 공간의 벡터장을 CNF로 둔다. 표준 가우시안 같은 사전 분포에서 점을 뽑아 이 벡터장을 따라 움직이면 형태 위의 점이 된다. 흐름이 가역이므로 데이터 점을 사전 분포 쪽으로 되돌려 정확한 우도도 계산할 수 있다. 이 CNF를 형태를 나타내는 잠재 변수 $z$로 조건화하면, 형태 분포를 모델링하는 문제가 $z$의 분포를 모델링하는 문제로 바뀐다. 저자들은 $z$의 분포도 사전 분포를 변환하는 CNF로 두었을 때 형태 모델의 표현력이 높아졌다고 보고한다. 따라서 전체 모델은 형태 분포를 맡는 CNF와, 형태가 주어졌을 때 점 분포를 맡는 CNF의 두 층으로 이루어진다.

![단순한 사전 분포에서 뽑은 점들이 연속 정규화 흐름을 거쳐 airplane, chair, car 점 구름으로 변환되는 과정](/assets/img/posts/pointflow-3d-point-cloud-generation-with-continu/figure1.jpg){: w="700" }
_그림 1. 단순한 사전 분포에서 뽑은 점들이 CNF를 따라 이동해 airplane, chair, car 형태의 점 구름이 된다 (원문 Figure 1). 저자들은 이처럼 생성 과정을 단계별로 들여다볼 수 있다는 점을 이 모델의 해석 가능성으로 든다._

## 연속 정규화 흐름: 로그 행렬식의 합에서 트레이스의 적분으로

정규화 흐름(normalizing flow)은 알려진 초기 분포에 가역 변환을 연쇄로 적용해 더 복잡한 분포를 만든다. 분포 $P(y)$를 따르는 변수 $y$에 가역 변환 $f_1, \dots, f_n$을 차례로 적용해 $x = f_n \circ f_{n-1} \circ \cdots \circ f_1(y)$를 얻으면, 출력의 밀도는 변수 변환 공식으로 주어진다.

$$
\log P(x) = \log P(y) - \sum_{k=1}^{n} \log \left| \det \frac{\partial f_k}{\partial y_{k-1}} \right| \tag{1}
$$

$y_{k-1}$은 $f_k$에 들어가는 중간 변수이고, $y$는 역흐름 $y = f_1^{-1} \circ \cdots \circ f_n^{-1}(x)$로 계산한다. 행렬식 항은 각 변환이 국소적으로 부피를 늘리거나 줄인 만큼 밀도를 보정한다. 실제로는 $f_1, \dots, f_n$을 보통 야코비안 행렬식을 쉽게 계산할 수 있는 구조의 신경망으로 둔다.

CNF는 이 이산 연쇄를 연속 시간 동역학 $\partial y(t)/\partial t = f(y(t), t)$로 일반화한다(Chen et al.의 [neural ODE](/posts/neural-ordinary-differential-equations/), Grathwohl et al.의 FFJORD). 여기서 $f$는 구조 제약이 없는 신경망이다. 시작 시각 $t_0$에서 사전 분포 $P(y)$를 갖는 CNF는 다음과 같다.

$$
\begin{aligned}
x &= y(t_0) + \int_{t_0}^{t_1} f(y(t), t)\,dt, \quad y(t_0) \sim P(y) \\
\log P(x) &= \log P(y(t_0)) - \int_{t_0}^{t_1} \operatorname{Tr}\left(\frac{\partial f}{\partial y(t)}\right) dt
\end{aligned} \tag{2}
$$

역방향 $y(t_0) = x + \int_{t_1}^{t_0} f(y(t), t)\,dt$는 같은 동역학을 시간 반대 방향으로 적분해 얻는다. 출력과 입력에 대한 기울기는 블랙박스 상미분방정식(ODE) solver로 추정한다.

식 (1)과 (2)를 비교하면 변환마다 빼던 로그 행렬식의 합이 궤적을 따라 적분한 야코비안 트레이스로 바뀌어 있고, 이산 흐름에서 행렬식 계산 때문에 두던 구조 제약도 $f$에는 없다. 데이터 점의 로그 밀도를 구할 때는 $x$에서 출발해 $t_1 \to t_0$ 방향으로 ODE를 풀어 $y(t_0)$를 얻고, 같은 궤적을 따라 트레이스를 누적한다.

> 식 (2)의 트레이스 적분은 $t_0 \to t_1$ 방향을 기준으로 정의되어 있다. 데이터에서 출발해 거꾸로 적분하면서 누적한 값은 이 정의에 맞게 부호를 맞춘 뒤 $\log P(y(t_0))$에서 빼야 한다.
{: .prompt-warning }

## 점 CNF와 형태 CNF를 하나로 묶는 ELBO

[VAE](/posts/auto-encoding-variational-bayes/)의 용어로 쓰면 PointFlow는 세 모듈로 구성된다.

| 모듈 | 역할 | 이 논문의 선택 |
|---|---|---|
| 인코더 $Q_\phi(z \mid X)$ | 점 구름을 형태 표현 $z$로 인코딩 | Achlioptas et al.의 구조를 따른 순열 불변 인코더 |
| 사전 분포 $P_\psi(z)$ | 형태 표현의 분포 | CNF $F_\psi$ |
| 디코더 $P_\theta(X \mid z)$ | 형태가 주어졌을 때 점의 분포 | $z$로 조건화한 CNF $G_\theta$ |

VAE는 이 세 모듈로 데이터 분포를 모델링한다. 인코더와 디코더는 관측의 로그 우도에 대한 다음 하한을 함께 최대화한다.

$$
\begin{aligned}
\log P_\theta(X) &\ge \log P_\theta(X) - D_{KL}(Q_\phi(z \mid X) \,\|\, P_\theta(z \mid X)) \\
&= \mathbb{E}_{Q_\phi(z \mid x)}[\log P_\theta(X \mid z)] - D_{KL}(Q_\phi(z \mid X) \,\|\, P_\psi(z)) \\
&\triangleq \mathcal{L}(X; \phi, \psi, \theta)
\end{aligned} \tag{3}
$$

첫 줄의 부등호는 KL 발산이 음이 아니라는 데서 나온다. 하한과 실제 로그 우도의 차이는 근사 사후분포와 실제 사후분포 사이의 KL이다. 둘째 줄은 같은 양을 재구성 항과 사전 분포에 대한 KL로 다시 쓴 것이다. 첫 항은 음의 재구성 오차로, 둘째 항은 잠재 공간 정칙화로 읽는다. 식 (3)·(6)·(8)의 기댓값 아래첨자에는 소문자로 쓴 $Q_\phi(z \mid x)$가 섞여 있다. 인코더는 점 구름 전체를 입력받으므로 이를 $Q_\phi(z \mid X)$와 같은 대상으로 읽으면 된다. 사후분포는 평균과 표준편차를 신경망이 예측하는 대각 가우시안 $\mathcal{N}(z \mid \mu_\phi(X), \sigma_\phi(X))$로 둔다. 표본은 $z = \mu_\phi(X) + \sigma_\phi(X) \cdot \epsilon$, $\epsilon \sim \mathcal{N}(0, I)$로 재매개변수화한다.

### 재구성 항: z로 조건화한 점 단위 CNF

재구성 로그 우도는 먼저 점마다의 로그 우도 합으로 분해한다.

$$
\log P_\theta(X \mid z) = \sum_{x \in X} \log P_\theta(x \mid z) \tag{4}
$$

식 (4)는 $z$가 주어지면 점들이 서로 독립이라는 분해다. 우도가 집합 원소에 대한 합이므로 점의 순서와 무관하고, 형태마다 점 수가 달라도 같은 식을 쓸 수 있다. 앞 절에서 지적한 점 수 고정과 순열 불변성 무시라는 두 문제가 이 분해에서는 생기지 않는다.

각 점 $x$는 사전 분포 $P(y) = \mathcal{N}(0, I)$에서 뽑은 점 $y(t_0)$를 $z$로 조건화한 CNF로 옮긴 결과다.

$$
x = G_\theta(y(t_0); z) \triangleq y(t_0) + \int_{t_0}^{t_1} g_\theta(y(t), t, z)\,dt, \quad y(t_0) \sim P(y)
$$

$g_\theta$는 흐름 $G_\theta$의 연속 시간 동역학이고, 역변환은 $y(t_1) = x$에서 출발하는 $G_\theta^{-1}(x; z) = x + \int_{t_1}^{t_0} g_\theta(y(t), t, z)\,dt$다. 재구성 우도는 식 (2)를 그대로 따른다.

$$
\log P_\theta(x \mid z) = \log P(G_\theta^{-1}(x; z)) - \int_{t_0}^{t_1} \operatorname{Tr}\left(\frac{\partial g_\theta}{\partial y(t)}\right) dt \tag{5}
$$

사전 분포가 가우시안이므로 첫 항 $\log P(G_\theta^{-1}(x; z))$는 닫힌 형태로 계산된다. $g_\theta$는 매 시각 $z$를 입력으로 받는다. 따라서 같은 형태의 모든 점은 같은 벡터장을 따라 움직이고, 형태가 바뀌면 벡터장 자체가 바뀐다. 상태가 $\mathbb{R}^3$의 점이므로 트레이스를 구하는 야코비안 $\partial g_\theta / \partial y(t)$는 3×3 행렬이다.

### 사전 항: 가우시안 대신 학습 가능한 CNF

형태 표현에 단순한 가우시안 사전을 쓸 수도 있다. 그러나 저자들은 제한된 사전 분포가 VAE 성능을 제한하는 경향이 있다는 선행 결과(Chen et al.의 [Variational Lossy Autoencoder](/posts/variational-lossy-autoencoder/))를 근거로, 사전 분포를 CNF로 매개변수화한다. 이를 위해 식 (3)의 KL 항을 다음과 같이 다시 쓴다.

$$
D_{KL}(Q_\phi(z \mid x) \,\|\, P_\psi(z)) = -\mathbb{E}_{Q_\phi(z \mid x)}[\log P_\psi(z)] - H[Q_\phi(z \mid X)] \tag{6}
$$

KL 발산의 정의를 풀어쓰면 $D_{KL}(Q \,\|\, P_\psi) = \mathbb{E}_Q[\log Q] - \mathbb{E}_Q[\log P_\psi]$다. 첫 항은 음의 엔트로피 $-H[Q]$이므로 식 (6)이 된다. 이렇게 나누면 사전 분포에 대해서는 표본 $z$에서의 로그 밀도만 평가하면 되고, 엔트로피는 가우시안 사후분포의 닫힌 형태로 계산된다. CNF 사전은 아래 식 (7)로 로그 밀도를 평가할 수 있으므로 이 분해에 그대로 들어간다.

사전 분포 $P_\psi(z)$는 단순한 가우시안 $P(w) = \mathcal{N}(0, I)$를 CNF로 변환해 얻는다.

$$
z = F_\psi(w(t_0)) \triangleq w(t_0) + \int_{t_0}^{t_1} f_\psi(w(t), t)\,dt, \quad w(t_0) \sim P(w)
$$

역변환은 $w(t_1) = z$에서 출발하는 $F_\psi^{-1}(z) = z + \int_{t_1}^{t_0} f_\psi(w(t), t)\,dt$이고, 사전의 로그 확률은 다음과 같다.

$$
\log P_\psi(z) = \log P\left(F_\psi^{-1}(z)\right) - \int_{t_0}^{t_1} \operatorname{Tr}\left(\frac{\partial f_\psi}{\partial w(t)}\right) dt \tag{7}
$$

$w$와 $z$는 같은 공간의 점이다. $z \in \mathbb{R}^d$라 하면 이 흐름의 야코비안은 $d \times d$다.

### 식 (8)의 세 항과 각 항의 역할

식 (4)~(7)을 식 (3)에 대입하면 점 집합 $X$ 하나의 ELBO가 된다.

$$
\begin{aligned}
\mathcal{L}(X; \phi, \psi, \theta) &= \mathbb{E}_{Q_\phi(z \mid x)}[\log P_\psi(z) + \log P_\theta(X \mid z)] + H[Q_\phi(z \mid X)] \\
&= \mathbb{E}_{Q_\phi(z \mid X)}\Big[\log P\left(F_\psi^{-1}(z)\right) - \int_{t_0}^{t_1} \operatorname{Tr}\left(\frac{\partial f_\psi}{\partial w(t)}\right) dt \\
&\qquad + \sum_{x \in X} \Big(\log P(G_\theta^{-1}(x; z)) - \int_{t_0}^{t_1} \operatorname{Tr}\left(\frac{\partial g_\theta}{\partial y(t)}\right) dt\Big)\Big] \\
&\quad + H[Q_\phi(z \mid X)]
\end{aligned} \tag{8}
$$

첫 줄은 식 (3)의 둘째 줄에 식 (6)을 대입해 KL을 두 항으로 펼친 것이다. 둘째 줄은 거기에 식 (7)과 식 (4)·(5)를 넣은 것이다. 모델은 데이터셋 전체의 ELBO 합을 최대화하도록 끝에서 끝까지 학습된다.

$$
\phi^*, \psi^*, \theta^* = \arg\max_{\phi, \psi, \theta} \sum_{X \in \mathcal{X}} \mathcal{L}(X; \phi, \psi, \theta) \tag{9}
$$

목적함수는 세 부분으로 읽는다.

**사전 항** $\mathcal{L}_{\text{prior}}(X; \psi, \phi) \triangleq \mathbb{E}_{Q_\phi(z \mid x)}[\log P_\psi(z)]$은 인코딩된 형태 표현이 사전 분포 아래에서 높은 확률을 갖도록 만든다. 기댓값은 재매개변수화한 Monte Carlo 추정으로 계산한다.

$$
\mathbb{E}_{Q_\phi(z \mid x)}[\log P_\psi(z)] \approx \frac{1}{L} \sum_{l=1}^{L} \log P_\psi(\mu + \epsilon_l \odot \sigma)
$$

$\mu$와 $\sigma$는 사후분포의 평균과 표준편차이고, $\epsilon_l \sim \mathcal{N}(0, I)$이며, 표본 수 $L$은 1이다. $z$를 $\mu + \epsilon \odot \sigma$로 쓰면 표본 추출의 확률성이 $\epsilon$으로 옮겨간다. 그 결과 $\log P_\psi$의 기울기가 사전 흐름의 $\psi$뿐 아니라 $\mu$, $\sigma$를 거쳐 인코더 $\phi$까지 전달된다.

**재구성 항** $\mathcal{L}_{\text{recon}}(X; \theta, \phi) \triangleq \mathbb{E}_{Q_\phi(z \mid x)}[\log P_\theta(X \mid z)]$은 식 (4)·(5)로 계산한 입력 점 집합의 재구성 로그 우도이고, 이 기댓값도 Monte Carlo로 추정한다.

**엔트로피 항** $\mathcal{L}_{\text{ent}}(X; \phi) \triangleq H[Q_\phi(z \mid X)]$은 대각 가우시안의 닫힌 형태로 계산된다.

$$
H[Q_\phi(z \mid X)] = \frac{d}{2}(1 + \ln(2\pi)) + \sum_{i=1}^{d} \ln \sigma_i
$$

이 항은 $\phi$에만 의존하며 $\sigma_i$에 대한 기울기가 $1/\sigma_i > 0$이다. 식 (8)에서 $\sigma_i \to 0$일 때 $-\infty$로 발산하는 항은 이것뿐이다. 따라서 이 항은 사후분포가 한 점으로 수축하는 것을 막는 역할로 해석할 수 있다.

식 (8)에서 사전 항과 엔트로피 항은 형태당 하나씩이지만, 재구성 항은 점 수만큼의 로그 우도를 더한 값이다. 식에 항 사이의 가중치가 없으므로, 학습에 쓰는 점 수를 바꾸면 세 항의 상대적 크기도 함께 바뀐다. 하이퍼파라미터와 모델 구조 같은 학습 세부는 보충자료로 넘겨져 있어, 이 균형을 어떻게 다뤘는지는 본문만으로 확인할 수 없다.

![학습 시 인코더와 두 역 CNF로 ELBO의 세 항을 계산하고, 테스트 시 두 정방향 CNF로 형태와 점을 샘플링하는 구조](/assets/img/posts/pointflow-3d-point-cloud-generation-with-continu/figure2.png){: w="800" }
_그림 2. 모델 구조 (원문 Figure 2). 학습 때는 $z$를 역 CNF $F_\psi^{-1}$로 보내 $\mathcal{L}_{\text{prior}}$를, 점들을 $z$로 조건화한 역 CNF $G_\theta^{-1}$로 보내 $\mathcal{L}_{\text{recon}}$을 계산한다. 샘플링 때는 같은 두 흐름을 정방향으로 쓴다._

## 가우시안 점을 형태 표면으로 옮기는 샘플링과 ELBO 계산 순서

샘플링은 두 단계다. 먼저 $\tilde{w} \sim \mathcal{N}(0, I)$를 뽑아 $\tilde{z} = F_\psi(\tilde{w})$로 형태 표현을 얻는다. 다음으로 $\tilde{y} \in \mathbb{R}^3$를 $\mathcal{N}(0, I)$에서 뽑고, $\tilde{z}$로 조건화한 $G_\theta$에 통과시켜 형태 위의 점을 만든다. 이를 $\tilde{M}$번 반복하면 $\tilde{M}$개 점으로 된 점 구름이 나온다.

$$
\tilde{X} = \{G_\theta(\tilde{y}_j; F_\psi(\tilde{w}))\}_{1 \le j \le \tilde{M}}, \quad \tilde{w} \sim \mathcal{N}(0, I), \quad \forall j,\ \tilde{y}_j \sim \mathcal{N}(0, I)
$$

모든 점이 같은 $\tilde{z}$를 공유하고 $\tilde{y}_j$만 다르다. 그래서 점 수 $\tilde{M}$은 학습 때의 점 수와 무관하게 정할 수 있다.

학습과 샘플링은 같은 두 흐름을 반대 방향으로 적분한다. 학습은 데이터에서 사전 분포 쪽으로($t_1 \to t_0$), 샘플링은 사전 분포에서 데이터 쪽으로($t_0 \to t_1$) 적분한다. 식 (8)을 계산 순서대로 풀어쓰면 다음과 같다.

```text
# 학습: 점 구름 X 하나의 ELBO (식 (8)), Monte Carlo 표본 수 L = 1
입력: X = {x_1, ..., x_M}, 각 x_j ∈ R^3

μ, σ ← Q_φ(X)                          # 순열 불변 인코더, μ, σ ∈ R^d
ε ~ N(0, I);  z ← μ + ε ⊙ σ            # 재매개변수화

# 사전 항 (식 (7)): z에서 출발해 f_ψ를 t1 → t0 방향으로 적분
w0, T_w ← z를 t0까지 되돌린 점, 궤적을 따라 누적한 ∫_{t0}^{t1} Tr(∂f_ψ/∂w(t)) dt
log_p_z ← log N(w0; 0, I) − T_w

# 재구성 항 (식 (4), (5)): 모든 점이 같은 z를 조건으로 공유
for each x_j in X:                      # z가 주어지면 점끼리 독립 → 점 축으로 묶어 계산 가능
    y0_j, T_j ← x_j를 g_θ(·, t, z)로 t0까지 되돌린 점, 누적한 ∫_{t0}^{t1} Tr(∂g_θ/∂y(t)) dt
    log_p_j ← log N(y0_j; 0, I) − T_j
log_p_X ← Σ_j log_p_j

# 엔트로피 항: 대각 가우시안의 닫힌 형태
H ← d/2 · (1 + ln 2π) + Σ_i ln σ_i

ELBO ← log_p_z + log_p_X + H            # 데이터셋 전체 합을 최대화 (식 (9))
```

```text
# 샘플링: 점 M̃개로 된 새 형태
w̃ ~ N(0, I);  z̃ ← F_ψ(w̃)              # f_ψ를 t0 → t1 방향으로 적분
for j = 1 .. M̃:
    ỹ_j ~ N(0, I), ỹ_j ∈ R^3
    x̃_j ← G_θ(ỹ_j; z̃)                  # g_θ(·, t, z̃)를 t0 → t1 방향으로 적분
```

식에서 바로 확인되는 구현상의 주의점은 세 가지다.

- 사전 항은 평균 $\mu$가 아니라 재매개변수화한 표본 $z$에서 평가해야 한다. 그래야 기댓값의 추정이 되고, 기울기가 $\sigma$까지 전달된다.
- 엔트로피 식의 $\sigma_i$는 표준편차다.
- 재구성 항은 형태 하나당 점 수만큼의 역방향 ODE 풀이와 트레이스 누적을 요구한다.

## 평균 형태에도 만점을 주는 JSD와 대안으로 쓰는 1-NNA

점 구름 사이의 유사도는 선행 연구를 따라 CD와 EMD로 잰다.

$$
\begin{aligned}
\mathrm{CD}(X, Y) &= \sum_{x \in X} \min_{y \in Y} \|x - y\|_2^2 + \sum_{y \in Y} \min_{x \in X} \|x - y\|_2^2 \\
\mathrm{EMD}(X, Y) &= \min_{\phi : X \to Y} \sum_{x \in X} \|x - \phi(x)\|_2
\end{aligned}
$$

$X$와 $Y$는 점 수가 같은 두 점 구름이다. EMD의 $\phi$는 두 점 구름 사이의 전단사이며, 인코더 파라미터 $\phi$와는 다른 기호다. 기존 방법 대부분은 CD나 EMD를 학습 목적함수에 쓰므로 같은 거리로 평가받으면 유리할 수 있다. PointFlow는 학습에 둘 다 쓰지 않는다.

생성 집합 $S_g$와 참조 집합 $S_r$의 크기는 같게 둔다($\lvert S_r \rvert = \lvert S_g \rvert$). 이 조건에서 Achlioptas et al.이 제안한 세 지표의 약점은 다음과 같다.

| 지표 | 무엇을 비교하는가 | 저자들이 지적한 약점 |
|---|---|---|
| JSD | 공간을 $28^3$개 복셀로 이산화해 두 집합의 주변 점 분포를 비교 | 개별 형태의 분포를 보지 않는다. 늘 "평균 형태"만 내는 모델도 완벽한 점수를 받을 수 있다 |
| COV | 생성 점 구름의 최근접 이웃으로 한 번 이상 선택된 참조 점 구름의 비율 | 모드 붕괴는 잡지만 품질은 평가하지 않는다. 거리가 임의로 커도 완벽한 점수가 가능하다 |
| MMD | 참조 점 구름마다 가장 가까운 생성 점 구름까지의 거리 평균 | 품질이 낮은 생성 표본은 매칭되지 않아 점수에 거의 반영되지 않는다 |

JSD는 $M = \frac{1}{2}(P_r + P_g)$에 대해 $\mathrm{JSD}(P_g, P_r) = \frac{1}{2} D_{KL}(P_r \,\|\, M) + \frac{1}{2} D_{KL}(P_g \,\|\, M)$로 정의된다. COV와 MMD의 약점은 두 식의 최근접 탐색 방향에서 드러난다.

$$
\mathrm{COV}(S_g, S_r) = \frac{\left|\{\arg\min_{Y \in S_r} D(X, Y) \mid X \in S_g\}\right|}{|S_r|}, \qquad
\mathrm{MMD}(S_g, S_r) = \frac{1}{|S_r|} \sum_{Y \in S_r} \min_{X \in S_g} D(X, Y)
$$

$D$는 CD 또는 EMD다. COV는 생성 → 참조 방향으로 최근접을 찾고, 어느 참조가 선택되었는지만 센다. 이 과정에서 거리의 크기 정보가 사라진다. MMD는 참조 → 생성 방향으로 최솟값만 취하므로, 어떤 참조에게도 가장 가깝지 않은 생성 표본은 식에 등장하지 않는다. 저자들은 극단적인 예를 든다. $S_g$가 대부분 품질이 낮은 점 구름이고 $S_r$의 모드마다 점 구름이 하나씩만 추가로 들어 있어도, MMD는 꽤 좋은 점수를 줄 수 있다.

대안으로 저자들은 Lopez-Paz and Oquab이 두 표본 검정(two-sample test)용으로 제안한 1-최근접 이웃 정확도(1-NNA)를 쓴다. $S_{-X} = S_r \cup S_g - \{X\}$에서 $X$의 최근접 이웃을 $N_X$라 하면, 1-NNA는 1-NN 분류기의 leave-one-out 정확도다.

$$
\text{1-NNA}(S_g, S_r) = \frac{\sum_{X \in S_g} \mathbb{I}[N_X \in S_g] + \sum_{Y \in S_r} \mathbb{I}[N_Y \in S_r]}{|S_g| + |S_r|}
$$

각 표본은 가장 가까운 표본의 레이블에 따라 $S_r$ 또는 $S_g$로 분류된다. 두 집합이 같은 분포에서 나왔다면 표본이 충분할 때 정확도는 50%로 수렴하고, 50%에 가까울수록 두 분포가 비슷하다는 뜻이다. 뒤의 표에 보고된 1-NNA 값은 모두 50%보다 높으므로 낮을수록 좋은 지표(↓)로 읽는다.

식의 두 합을 나누어 보면 이 지표가 다양성과 품질을 함께 반영하는 이유가 보인다. 생성 표본이 참조와 동떨어져 있으면 생성 표본끼리 서로의 최근접이 되기 쉬워 첫째 합이 커진다. 생성 집합이 참조의 일부 모드만 덮으면, 덮이지 않은 참조 표본끼리 서로의 최근접이 되어 둘째 합이 커진다. JSD와 달리 1-NNA는 주변 점 분포가 아니라 형태 분포의 유사도를 본다. 다만 최근접 이웃을 찾는 거리로 다시 CD나 EMD를 쓰므로, 표에는 1-NNA-CD와 1-NNA-EMD가 따로 보고된다.

## ShapeNet 세 범주 생성 실험에서 학습 세트를 앞서는 기존 지표

비교 대상은 r-GAN, l-GAN, PC-GAN이며, 공개되었거나 저자에게 받은 공식 구현을 사용했다. ShapeNet의 airplane, chair, car 세 범주 각각에 대해 모델을 학습한다. 점 구름은 메시 표면에서 균등하게 점을 뽑아 만들고, 범주별로 축마다 평균 0, 전역 분산 1이 되도록 정규화한다. 관례에 따라 학습과 평가 모두 형태당 2048점을 쓴다. 학습 세트에서 뽑은 점 구름의 점수도 함께 보고하는데, 대상 분포에서 나온 표본이므로 상한으로 간주한다.

아래 표는 원문 Table 1이다. Full은 모델 전체, Gen은 생성 경로의 파라미터 수다. 원문 캡션에 따라 MMD-CD는 $10^3$, MMD-EMD와 JSD는 $10^2$을 곱한 값이다. 굵은 글씨는 원문에서 강조한 모델 중 최고 점수이고, 기울임은 일부 생성 모델보다 나쁜 점수라서 원문에서 회색으로 표시된 학습 세트 칸이다.

| 범주 | 모델 | Full (M) | Gen (M) | JSD ($\times 10^2$, ↓) | MMD-CD ($\times 10^3$, ↓) | MMD-EMD ($\times 10^2$, ↓) | COV-CD (%, ↑) | COV-EMD (%, ↑) | 1-NNA-CD (%, ↓) | 1-NNA-EMD (%, ↓) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Airplane | r-GAN | 7.22 | 6.91 | 7.44 | 0.261 | 5.47 | 42.72 | 18.02 | 93.58 | 99.51 |
| | l-GAN (CD) | 1.97 | 1.71 | 4.62 | 0.239 | 4.27 | 43.21 | 21.23 | 86.30 | 97.28 |
| | l-GAN (EMD) | 1.97 | 1.71 | **3.61** | 0.269 | 3.29 | **47.90** | **50.62** | 87.65 | 85.68 |
| | PC-GAN | 9.14 | 1.52 | 4.63 | 0.287 | 3.57 | 36.46 | 40.94 | 94.35 | 92.32 |
| | PointFlow | **1.61** | **1.06** | 4.92 | **0.217** | **3.24** | 46.91 | 48.40 | **75.68** | **75.06** |
| | Training set | - | - | *6.61* | *0.226* | 3.08 | *42.72* | *49.14* | 70.62 | 67.53 |
| Chair | r-GAN | 7.22 | 6.91 | 11.5 | 2.57 | 12.8 | 33.99 | 9.97 | 71.75 | 99.47 |
| | l-GAN (CD) | 1.97 | 1.71 | 4.59 | 2.46 | 8.91 | 41.39 | 25.68 | 64.43 | 85.27 |
| | l-GAN (EMD) | 1.97 | 1.71 | 2.27 | 2.61 | **7.85** | 40.79 | 41.69 | 64.73 | 65.56 |
| | PC-GAN | 9.14 | 1.52 | 3.90 | 2.75 | 8.20 | 36.50 | 38.98 | 76.03 | 78.37 |
| | PointFlow | **1.61** | **1.06** | **1.74** | **2.42** | 7.87 | **46.83** | **46.98** | **60.88** | **59.89** |
| | Training set | - | - | 1.50 | 1.92 | 7.38 | 57.25 | 55.44 | 59.67 | 58.46 |
| Car | r-GAN | 7.22 | 6.91 | 12.8 | 1.27 | 8.74 | 15.06 | 9.38 | 97.87 | 99.86 |
| | l-GAN (CD) | 1.97 | 1.71 | 4.43 | 1.55 | 6.25 | 38.64 | 18.47 | 63.07 | 88.07 |
| | l-GAN (EMD) | 1.97 | 1.71 | 2.21 | 1.48 | 5.43 | 39.20 | 39.77 | 69.74 | 68.32 |
| | PC-GAN | 9.14 | 1.52 | 5.85 | 1.12 | 5.83 | 23.56 | 30.29 | 92.19 | 90.87 |
| | PointFlow | **1.61** | **1.06** | **0.87** | **0.91** | **5.22** | **44.03** | **46.59** | **60.65** | **62.36** |
| | Training set | - | - | 0.86 | *1.03* | *5.33* | 48.30 | 51.42 | 57.39 | 53.27 |

이 표에서 먼저 읽을 것은 기존 지표의 신뢰도다. 학습 세트는 대상 분포에서 나온 표본인데도 기존 지표에서는 일부 생성 모델보다 나쁜 점수를 받는다. Airplane에서는 학습 세트의 JSD 6.61이 l-GAN(EMD)의 3.61보다 높고, COV-EMD 49.14%는 l-GAN(EMD)의 50.62%보다 낮다. MMD에서도 Airplane MMD-CD(학습 세트 0.226, PointFlow 0.217)와 Car MMD-EMD(학습 세트 5.33, PointFlow 5.22)에서 같은 역전이 나타난다. 반면 1-NNA는 세 범주와 두 거리 모두에서 학습 세트에 어떤 모델보다 좋은 점수를 준다. 저자들은 이 결과를 근거로 기존 지표가 공정한 모델 비교를 보장하는지 의문을 제기하고, 1-NNA를 점 구름 생성모델 평가에 더 적합한 지표로 제시한다.

1-NNA 기준으로 PointFlow는 세 범주와 두 거리 모두에서 비교 모델 중 가장 좋다. Airplane 1-NNA-CD는 PointFlow 75.68%로, 다음으로 좋은 l-GAN(CD)의 86.30%보다 낮다. Chair에서는 PointFlow의 1-NNA-CD 60.88%, 1-NNA-EMD 59.89%가 학습 세트의 59.67%, 58.46%에 가깝다. 다른 지표에서는 저자들의 표현대로 "대부분의 경우" 최고이며, Airplane의 JSD·COV-CD·COV-EMD와 Chair의 MMD-EMD에서는 l-GAN(EMD)이 더 좋다. 파라미터 수는 PointFlow가 Full 1.61M, Gen 1.06M으로 비교 모델 중 가장 적다. 구성요소별 ablation은 보충자료로 넘겨져 있어 본문 표에는 없다.

![PointFlow가 생성한 airplane, chair, car 점 구름 예시](/assets/img/posts/pointflow-3d-point-cloud-generation-with-continu/figure3.jpg){: w="600" }
_그림 3. PointFlow가 생성한 점 구름 (원문 Figure 3). 위에서부터 airplane, chair, car._

## CD·EMD 없이 학습한 오토인코더의 재구성과 표현 품질

오토인코더 부분의 재구성 능력은 l-GAN, AtlasNet과 비교한다. 이 과제에서 가장 좋은 성능을 내던 AtlasNet의 설정을 따라 ShapeNet의 전체 형태로 학습하며, 목적함수는 재구성 우도 $\mathcal{L}_{\text{recon}}$ 하나만 쓴다. 테스트 때는 형태마다 4096점을 뽑아 2048점씩 입력 집합과 참조 집합으로 나눈다. 입력 집합을 재구성한 결과와 참조 집합 사이의 CD 또는 EMD를 잰다.

참조 집합을 따로 두는 데에는 저자들이 밝힌 이유가 있다. 오토인코더가 배워야 하는 것은 점의 분포다. 입력 점을 그대로 복원하는 것도 허용되는 동작이지만, 바탕이 되는 점 분포에서 점을 무작위로 뽑는 것보다 높은 점수를 받아서는 안 된다.

아래 표는 원문 Table 3이며, 굵은 글씨는 원문에서 강조한 값이다.

| 모델 | 학습에 쓴 거리 | 파라미터 (M) | CD ($\times 10^4$, ↓) | EMD ($\times 10^2$, ↓) |
|---|---|---:|---:|---:|
| l-GAN (CD) | CD | 1.77 | 7.12 | 7.95 |
| l-GAN (EMD) | EMD | 1.77 | 8.85 | 5.26 |
| AtlasNet | CD | 44.9 | **5.13** | 5.97 |
| PointFlow | 사용하지 않음 ($\mathcal{L}_{\text{recon}}$만 사용) | **1.30** | 7.54 | **5.18** |

EMD로 학습하지 않은 PointFlow가 EMD 5.18로 가장 좋다. EMD로 학습한 l-GAN(EMD)은 5.26, AtlasNet은 5.97이다. CD에서는 CD로 학습한 AtlasNet이 5.13으로 가장 좋고, l-GAN(CD)의 7.12도 PointFlow의 7.54보다 낮다. 파라미터 수는 AtlasNet 44.9M, PointFlow 1.30M이다.

![car 입력 점 구름과 PointFlow 오토인코더의 재구성 결과를 두 쌍 나란히 놓은 예시](/assets/img/posts/pointflow-3d-point-cloud-generation-with-continu/figure4.png){: w="700" }
_그림 4. 재구성 예시 중 car 행 (원문 Figure 4의 일부). 점선 양쪽에 한 쌍씩 있으며, 각 쌍의 왼쪽이 입력, 오른쪽이 재구성 결과다._

표현 학습 평가에서는 전체 ShapeNet으로 학습한 오토인코더의 잠재 표현을 추출한다. 그 위에 ModelNet10과 ModelNet40에 대한 선형 SVM 분류기를 학습해 정확도를 비교한다. 이 과제에서만 선행 연구를 따라 점 구름을 형태마다 따로 정규화한다(축별 평균 0, 전역 분산 1). 오토인코더를 학습할 때는 중력축을 기준으로 무작위 회전도 적용한다. 생성 실험이 범주 단위로 정규화했던 것과 다르므로, 결과를 재현할 때 두 설정을 구분해야 한다.

| 방법 | MN40 (%) | MN10 (%) |
|---|---:|---:|
| SPH | 68.2 | 79.8 |
| LFD | 75.5 | 79.9 |
| T-L Network | 74.4 | - |
| VConv-DAE | 75.5 | 80.5 |
| 3D-GAN | 83.3 | 91.0 |
| l-GAN (EMD) | 84.0 | 95.4 |
| l-GAN (CD) | 84.5 | 95.4 |
| PointGrow | 85.7 | - |
| MRTNet-VAE | 86.4 | - |
| FoldingNet | 88.4 | 94.4 |
| l-GAN (CD) † | 87.0 | 92.8 |
| l-GAN (EMD) † | 86.7 | 92.2 |
| PointFlow | 86.8 | 93.7 |

† 표시는 저자들이 l-GAN의 공식 코드를 PointFlow와 같은 인코더 구조와 같은 전처리 데이터로 다시 실행한 결과다. 저자들은 연구마다 인코더 구조, 파라미터 수, 전처리가 달라 선행 논문의 보고값을 그대로 비교하기 어렵다고 밝힌다. 그래서 공정한 비교는 † 행과의 비교다. ModelNet10에서 PointFlow는 93.7%로, l-GAN(EMD)†의 92.2%보다 1.5%p, l-GAN(CD)†의 92.8%보다 0.9%p 높다. ModelNet40에서는 PointFlow 86.8%, l-GAN(CD)† 87.0%, l-GAN(EMD)† 86.7%로 세 모델이 매우 가깝다.

선행 논문 보고값까지 포함하면 ModelNet40에서는 FoldingNet의 88.4%가, ModelNet10에서는 l-GAN 보고값 95.4%가 가장 높다. 같은 l-GAN(CD)라도 보고값(84.5%, 95.4%)과 재실행값(87.0%, 92.8%)이 다르다. 저자들이 지적한 인코더 구조와 전처리 차이가 수치에 영향을 줄 수 있다는 점이 표 안에서도 드러난다.

## 세 범주·2048점 실험이 보여주는 범위

생성 실험은 ShapeNet 세 범주에 대해 범주마다 따로 학습한 모델로 수행되었고, 학습과 평가 모두 형태당 2048점을 썼다. 임의 개수의 점을 샘플링할 수 있다는 것은 식 (4)의 분해와 샘플링 절차에서 나오는 구조적 성질이지만, 2048점이 아닌 점 수에서의 생성 품질은 본문 표로 정량화되어 있지 않다. CNF 사전이 가우시안 사전보다 형태 모델의 표현력을 높인다는 관찰도 본문에 수치로 제시되지 않는다. 구성요소별 효과를 보이는 ablation은 보충자료로 넘겨져 있어, 본문 수치만으로는 각 구성요소가 Table 1의 결과에 얼마나 기여했는지 나눌 수 없다.

비용 비교는 Table 1과 Table 3의 파라미터 수가 전부다. 이 방법은 학습 때 점마다 역방향 ODE를 풀며 트레이스를 누적하고, 샘플링 때도 점마다 정방향 ODE를 푼다. 따라서 파라미터 수가 적다는 사실이 학습이나 샘플링 시간이 짧다는 뜻인지는 이 표들로 판단할 수 없다. GAN 기반 방법보다 안정적으로 학습된다는 주장도 단일 하한을 최대화하는 목적함수 구조에 근거한 설명이다. 본문의 표와 그림에는 학습 안정성을 직접 비교한 결과가 없다. 저자들은 향후 과제로 단일 이미지에서 점 구름을 재구성하는 것 같은 다른 과제로의 적용을 든다.
