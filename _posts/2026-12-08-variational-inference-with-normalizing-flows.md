---
title: "Variational Inference with Normalizing Flows"
seo_title: "Normalizing Flows 변분 추론 논문 리뷰: 평면·방사 흐름의 원리"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/variational-inference-with-normalizing-flows/
categories:
  - AI
  - Paper Review
tags: [paper-review, normalizing-flow, variational-inference, vae, generative-model]
description: "Rezende와 Mohamed(ICML 2015)는 가역 변환을 연달아 적용하는 정규화 흐름으로 근사 사후분포를 정의하고, 로그 야코비안을 선형 시간에 계산하는 평면·방사 흐름을 상각 변분 추론에 결합했다. 식의 유도와 MNIST·CIFAR-10 실험 조건을 중심으로 정리한다."
related: [auto-encoding-variational-bayes, nice-non-linear-independent-components-estimatio, density-estimation-using-real-nvp, glow-generative-flow-with-invertible-1x1-convolu]
paper:
  authors: "Danilo Jimenez Rezende, Shakir Mohamed"
  venue: "ICML 2015"
  institutions: ["Google DeepMind"]
---

변분 추론(variational inference)에서 도달할 수 있는 최선의 근사는 근사 사후분포(approximate posterior)를 고르는 분포족이 정한다. 이 논문은 단순한 초기 밀도에 가역 변환을 연달아 적용하는 정규화 흐름(normalizing flow)으로 근사 사후분포를 정의한다. 로그 야코비안 행렬식을 잠재 차원에 선형인 시간에 계산하는 평면 흐름(planar flow)과 방사 흐름(radial flow)을 제안하고, 이를 추론망(inference network) 기반의 상각 변분 추론(amortized variational inference)에 붙인다. 실험에서는 흐름 길이를 늘릴수록 이진화 MNIST와 CIFAR-10 패치의 결과가 좋아짐을 보이고, NICE와 Hamiltonian 변분 근사를 같은 흐름의 틀로 정리한다.

## 평균장 근사족이 남기는 KL 간극과 혼합분포의 비용

변분 추론은 계산할 수 없는 사후분포를 알려진 분포족으로 근사하고, 그 족 안에서 참 사후분포에 가장 가까운 분포를 찾는다. 관측을 $\mathbf{x}$, 적분으로 없애야 할 잠재변수를 $\mathbf{z}$, 모형 모수를 $\theta$, 근사 사후분포를 $q_\phi(\mathbf{z}\mid\mathbf{x})$로 두면 논문은 주변우도의 하한을 다음과 같이 세운다.

$$
\begin{aligned}
\log p_\theta(\mathbf{x}) &= \log \int p_\theta(\mathbf{x}\mid\mathbf{z})\,p(\mathbf{z})\,d\mathbf{z} \qquad (1)\\
&= \log \int \frac{q_\phi(\mathbf{z}\mid\mathbf{x})}{q_\phi(\mathbf{z}\mid\mathbf{x})}\,p_\theta(\mathbf{x}\mid\mathbf{z})\,p(\mathbf{z})\,d\mathbf{z} \qquad (2)\\
&\ge -\mathbb{D}_{\mathrm{KL}}\big[q_\phi(\mathbf{z}\mid\mathbf{x})\,\Vert\,p(\mathbf{z})\big] + \mathbb{E}_q\big[\log p_\theta(\mathbf{x}\mid\mathbf{z})\big] = -\mathcal{F}(\mathbf{x}) \qquad (3)
\end{aligned}
$$

식 (2)는 적분 안에 $q_\phi/q_\phi = 1$을 곱한 것이다. 식 (3)에서는 Jensen 부등식으로 로그를 기댓값 안으로 넣으면서 등호가 부등호로 바뀐다. 오른쪽 첫 항은 근사 사후분포를 사전분포 $p(\mathbf{z})$ 쪽으로 당기는 정칙화(regularizer)이고, 둘째 항은 재구성 항이다. 하한 $-\mathcal{F}(\mathbf{x})$를 증거 하한(evidence lower bound, ELBO)이라 부르며, 이 목적함수 하나로 생성 모형의 $\theta$와 근사 분포의 $\phi$를 함께 학습한다. 학습은 $\mathcal{F}(\mathbf{x})$를 최소화하는 방향으로 진행한다.

Jensen 부등식에서 버린 양은 식 (3)을 다시 정리하면 드러난다. 식 (3)의 두 항을 하나의 기댓값으로 묶으면 $-\mathcal{F}(\mathbf{x}) = \mathbb{E}_{q_\phi}[\log p(\mathbf{x},\mathbf{z}) - \log q_\phi(\mathbf{z}\mid\mathbf{x})]$이다. 이는 4.2절 식 (15)의 첫 줄과 같은 형태다. 여기에 $\log p(\mathbf{x},\mathbf{z}) = \log p(\mathbf{z}\mid\mathbf{x}) + \log p(\mathbf{x})$를 대입하면 다음 관계를 얻는다.

$$
\log p(\mathbf{x}) = -\mathcal{F}(\mathbf{x}) + \mathbb{D}_{\mathrm{KL}}\big[q_\phi(\mathbf{z}\mid\mathbf{x})\,\Vert\,p(\mathbf{z}\mid\mathbf{x})\big]
$$

모형 $\theta$를 고정하면 $\mathcal{F}$를 줄이는 일은 참 사후분포와의 KL 발산을 줄이는 일과 같다. 3절이 지적하듯 이 KL은 $q_\phi(\mathbf{z}\mid\mathbf{x}) = p_\theta(\mathbf{z}\mid\mathbf{x})$일 때만 0이 된다. 독립 가우시안 같은 평균장(mean-field) 근사족에 참 사후분포가 없으면 KL을 0으로 만드는 해도 그 족 안에 없다. 논문은 이를 변분 추론에 대한 대표적 반론으로 소개한다. MCMC와 달리 점근 영역에서도 참 사후분포를 회복하지 못한다는 것이다.

제한된 근사족의 영향을 보여 주는 근거로 논문은 선행 연구를 인용한다. 평균장 근사를 쓰는 시그모이드 신뢰망(sigmoid belief network)과 비교하면, 자기회귀 의존 구조의 근사 사후분포를 쓰는 deep auto-regressive network가 성능을 뚜렷하게 높였다(Mnih & Gregor, 2014). Turner & Sahani(2011)는 흔히 겪는 두 가지 문제를 정리했다. 첫째, 사후분포의 분산을 과소추정해 예측을 나쁘게 하고 그 근사에 기반한 의사결정을 신뢰하기 어렵게 만든다. 둘째, 근사 사후분포의 제한된 용량 때문에 모형 모수의 MAP 추정에 편향이 생길 수 있으며, 시계열 모형이 그런 예다.

이를 개선하려는 기존 시도로는 근사 사후분포 안에 기본적인 의존성을 넣은 구조적 평균장 근사와 혼합 모형 근사가 있다. 논문은 혼합 근사의 확장성을 문제로 든다. 모수를 갱신할 때마다 혼합 성분별로 로그우도와 그 기울기를 평가해야 하므로 계산 비용이 크다는 것이다. 논문은 이 문제를 "계산 가능한 범위에서 가장 풍부한 근사 사후분포를 고르는 문제"로 정리하고 주제로 삼는다.

## 재매개변수화와 추론망 위에 놓인 심층 잠재 가우시안 모형

현재의 변분 추론은 미니배치와 확률적 경사하강으로 식 (3)을 최적화하며, 이 방식 덕분에 매우 큰 데이터셋으로 확장된다. 논문은 변분 접근을 제대로 쓰려면 두 문제를 풀어야 한다고 본다. 하나는 기대 로그우도의 기울기 $\nabla_\phi\mathbb{E}_{q_\phi(\mathbf{z})}[\log p_\theta(\mathbf{x}\mid\mathbf{z})]$를 효율적으로 계산하는 것이고, 다른 하나는 앞 절의 근사족 선택이다. 첫째 문제에는 몬테카를로 기울기 추정과 추론망을 함께 쓰며, 이 조합을 상각 변분 추론이라 부른다.

확률적 역전파(stochastic backpropagation)는 잠재변수를 알려진 기저 분포와 미분 가능한 변환으로 다시 쓴다. $q_\phi(z) = \mathcal{N}(z\mid\mu,\sigma^2)$, $\phi = \{\mu,\sigma^2\}$이면 다음과 같다.

$$
z \sim \mathcal{N}(z\mid\mu,\sigma^2) \;\Leftrightarrow\; z = \mu + \sigma\epsilon,\quad \epsilon\sim\mathcal{N}(0,1)
$$

$$
\nabla_\phi \mathbb{E}_{q_\phi(z)}[f_\theta(z)] \;\Leftrightarrow\; \mathbb{E}_{\mathcal{N}(\epsilon\mid 0,1)}\big[\nabla_\phi f_\theta(\mu+\sigma\epsilon)\big]
$$

표본을 뽑는 분포가 $\phi$에서 분리되므로, 미분을 기댓값 안으로 넣고 기저 분포의 표본으로 몬테카를로 근사를 할 수 있다. 확률성은 두 곳에서 들어온다. 하나는 미니배치이고 다른 하나는 기댓값의 몬테카를로 근사다. 그래서 이 추정을 이중 확률적(doubly-stochastic) 추정이라 부른다. 논문은 연속 잠재변수 모형에서 이 추정량의 분산이 경쟁 추정량 가운데 가장 낮다는 점을 장점으로 든다. 이산 잠재변수까지 다룰 수 있는 몬테카를로 제어변량(MCCV) 계열은 대안으로 언급한다. 뒤의 흐름 변환 $f_k$가 미분 가능하면 $\mathbf{z}_K$도 $\epsilon$의 미분 가능한 함수가 되므로, 정규화 흐름에도 이 재매개변수화를 그대로 적용할 수 있다.

추론망은 관측에서 잠재변수로 가는 역사상을 학습한다. 데이터 점마다 변분 모수를 따로 계산하지 않고, 학습과 테스트에 공통으로 쓰는 전역 모수 $\phi$로 모든 데이터 점의 사후분포 추정을 일반화한다. 이렇게 추론 비용을 상각한다. 가장 단순한 형태는 $q_\phi(\mathbf{z}\mid\mathbf{x}) = \mathcal{N}(\mathbf{z}\mid\boldsymbol{\mu}_\phi(\mathbf{x}), \mathrm{diag}(\boldsymbol{\sigma}^2_\phi(\mathbf{x})))$이며, 평균 함수와 표준편차 함수를 심층 신경망이 출력한다.

실험의 생성 모형은 심층 잠재 가우시안 모형(deep latent Gaussian model, DLGM)이다. 가우시안 잠재변수 층 $\mathbf{z}_l$이 $L$개 쌓이고, 각 층은 신경망을 통해 위층에 비선형으로 의존한다.

$$
p(\mathbf{x},\mathbf{z}_1,\dots,\mathbf{z}_L) = p\big(\mathbf{x}\mid f_0(\mathbf{z}_1)\big)\prod_{l=1}^{L} p\big(\mathbf{z}_l\mid f_l(\mathbf{z}_{l+1})\big) \tag{4}
$$

맨 위의 $L$번째 가우시안은 다른 확률변수에 의존하지 않는다. 잠재변수의 사전분포는 단위 가우시안 $\mathcal{N}(0,\mathbf{I})$이고, 관측 우도는 $\mathbf{z}_1$을 조건으로 하는 신경망 모수화 분포다. 논문은 이 모형족이 인자분석, PCA, 비선형 인자분석, 비선형 가우시안 신뢰망을 특수한 경우로 포함한다고 설명한다. 잠재변수가 연속이므로 식 (3)과 확률적 역전파를 그대로 적용할 수 있다. 식 (4)의 $f_l$은 생성 모형의 층별 신경망이다. 3절부터 나오는 흐름 변환 $f_k$와 기호는 같지만 다른 함수이며, 잠재층 첨자 $l$과 흐름 단계 첨자 $k$도 구별해야 한다.

DLGM과 추론망을 이으면 인코더-디코더 구조가 되고, Kingma & Welling(2014)은 이 조합을 [변분 오토인코더](/posts/auto-encoding-variational-bayes/)로 제시했다. 그 연구와 Rezende et al.(2014)의 추론망은 대각 또는 대각+저랭크 가우시안이었다. 저자들은 참 사후분포가 이 가정보다 복잡하며, 다봉(multi-modal)이거나 제약이 있는 사후분포 근사를 확장 가능한 방식으로 정의하는 일이 열린 문제로 남아 있다고 지적한다.

이 절에 쓰인 식의 유도는 [몬테카를로 추정과 중요도 표집, 재매개변수화 기울기](/posts/math-monte-carlo-gradient/)에서 다룬다.

## 변수 변환 공식을 K번 합성한 근사 사후분포

정규화 흐름은 가역 사상을 연달아 적용해 확률밀도를 변환한다. 매끄럽고 가역인 사상 $f:\mathbb{R}^d\to\mathbb{R}^d$와 그 역 $g = f^{-1}$을 생각하자. 분포 $q(\mathbf{z})$를 따르는 $\mathbf{z}$를 $\mathbf{z}' = f(\mathbf{z})$로 옮기면 $\mathbf{z}'$의 분포는 다음과 같다.

$$
q(\mathbf{z}') = q(\mathbf{z})\left\lvert \det \frac{\partial f^{-1}}{\partial \mathbf{z}'} \right\rvert = q(\mathbf{z})\left\lvert \det \frac{\partial f}{\partial \mathbf{z}} \right\rvert^{-1} \tag{5}
$$

두 번째 등호는 연쇄법칙(역함수 정리)에서 나오는 가역 함수 야코비안의 성질이다. 단순한 사상 여러 개를 합성하고 식 (5)를 차례로 적용하면 임의로 복잡한 밀도를 만들 수 있다. 분포 $q_0$를 따르는 $\mathbf{z}_0$를 변환 $K$개에 통과시키면 다음을 얻는다.

$$
\mathbf{z}_K = f_K \circ \cdots \circ f_2 \circ f_1(\mathbf{z}_0) \tag{6}
$$

$$
\ln q_K(\mathbf{z}_K) = \ln q_0(\mathbf{z}_0) - \sum_{k=1}^{K} \ln \det\left\lvert \frac{\partial f_k}{\partial \mathbf{z}_k} \right\rvert \tag{7}
$$

식 (7)은 식 (5)에 로그를 취해 단계별로 더한 것이다. 각 항은 해당 변환의 국소 부피 변화를 나타낸다. $\det\lvert\cdot\rvert$ 표기는 식 (12)에서 보듯 행렬식의 절댓값을 뜻한다. 논문은 $\mathbf{z}_k = f_k(\mathbf{z}_{k-1})$로 움직이는 확률변수의 경로를 흐름(flow)이라 하고, 이어지는 분포 $q_k$의 열을 정규화 흐름이라 부른다.

논문은 가역 흐름의 효과를 초기 밀도에 가해지는 팽창과 수축의 연속으로 설명한다. 팽창은 어떤 영역의 점들을 바깥으로 밀어 그 영역의 밀도를 낮추고 바깥의 밀도를 높인다. 수축은 점들을 영역 안쪽으로 모아 안쪽 밀도를 높이고 바깥 밀도를 낮춘다. 식 (5)로 보면 $\lvert\det\partial f/\partial\mathbf{z}\rvert > 1$인 곳이 팽창, $1$보다 작은 곳이 수축이다.

변환된 밀도 $q_K$를 명시적으로 몰라도 그 아래의 기댓값은 계산할 수 있다. 논문은 이를 무의식적 통계학자의 법칙(law of the unconscious statistician, LOTUS)이라 부른다.

$$
\mathbb{E}_{q_K}[h(\mathbf{z})] = \mathbb{E}_{q_0}\big[h(f_K \circ f_{K-1} \circ \cdots \circ f_1(\mathbf{z}_0))\big] \tag{8}
$$

식 (8)의 $h$는 임의의 함수이며 4절의 비선형 함수 $h$와는 다르다. $h$가 $q_K$에 의존하지 않으면, $q_0$에서 뽑은 표본을 흐름에 통과시키기만 해도 기댓값을 추정할 수 있어 로그 야코비안이 필요 없다. 하지만 변분 목적함수에는 $\log q_\phi$ 자체를 평가하는 항이 있다. 따라서 식 (7)의 행렬식 합을 피할 수 없고, 4절의 설계 문제는 여기서 생긴다. 논문은 적절한 변환을 고르면 독립 가우시안 같은 인수분해된 분포에서 출발해, 길이가 다른 흐름으로 점점 복잡하고 다봉인 분포를 얻을 수 있다고 정리한다.

## Langevin 흐름의 정상분포와 점근적 회복 논거

흐름 길이를 무한대로 보내면 유한한 변환의 열 대신 편미분방정식 $\partial_t q_t(\mathbf{z}) = \mathcal{T}_t[q_t(\mathbf{z})]$로 기술되는 무한소 흐름(infinitesimal flow)을 얻는다. 이 방정식은 초기 밀도 $q_0(\mathbf{z})$가 '시간'에 따라 어떻게 바뀌는지를 나타낸다. 논문이 드는 중요한 예는 Langevin 확률미분방정식이다.

$$
d\mathbf{z}(t) = \mathbf{F}(\mathbf{z}(t), t)\,dt + \mathbf{G}(\mathbf{z}(t), t)\,d\boldsymbol{\xi}(t) \tag{9}
$$

$d\boldsymbol{\xi}(t)$는 Wiener 과정, $\mathbf{F}$는 표류(drift) 벡터, $\mathbf{D} = \mathbf{G}\mathbf{G}^\top$은 확산 행렬이다. 초기 밀도 $q_0$에서 뽑은 표본을 이 흐름으로 옮기면, 시각 $t$의 밀도는 Fokker-Planck 방정식을 따른다.

$$
\frac{\partial}{\partial t} q_t(\mathbf{z}) = -\sum_i \frac{\partial}{\partial z_i}\big[F_i(\mathbf{z},t)\,q_t\big] + \frac{1}{2}\sum_{i,j}\frac{\partial^2}{\partial z_i\,\partial z_j}\big[D_{ij}(\mathbf{z},t)\,q_t\big]
$$

머신러닝에서 흔히 쓰는 설정은 $\mathbf{F}(\mathbf{z},t) = -\nabla_\mathbf{z}\mathcal{L}(\mathbf{z})$, $\mathbf{G}(\mathbf{z},t) = \sqrt{2}\,\delta_{ij}$이다. 논문은 $\mathcal{L}(\mathbf{z})$를 모형의 비정규화 로그밀도(unnormalised log-density)라고 부르고, 이 설정에서 정상해가 Boltzmann 분포 $q_\infty(\mathbf{z})\propto e^{-\mathcal{L}(\mathbf{z})}$라고 쓴다. 이 정상해가 참 사후분포라는 뒤의 서술과 부호를 맞추면, $\mathcal{L}$은 비정규화 로그 사후밀도에 음의 부호를 붙인 에너지 함수, 곧 $e^{-\mathcal{L}(\mathbf{z})}$가 목표 사후분포에 비례하도록 잡은 함수로 읽어야 한다. 이렇게 읽으면 표류 $-\nabla_\mathbf{z}\mathcal{L}$은 사후밀도가 커지는 방향을 가리킨다.

정상성은 위 식에 이 설정을 대입해 검산할 수 있다. $\mathbf{D} = 2\mathbf{I}$이므로 오른쪽은 다음과 같이 정리된다.

$$
\frac{\partial}{\partial t} q_t = \sum_i \frac{\partial}{\partial z_i}\Big[\frac{\partial \mathcal{L}}{\partial z_i}\,q_t + \frac{\partial q_t}{\partial z_i}\Big]
$$

$q\propto e^{-\mathcal{L}}$이면 $\partial q/\partial z_i = -(\partial\mathcal{L}/\partial z_i)\,q$이므로 괄호 안이 모든 $i$에서 0이 되고, $e^{-\mathcal{L}}$은 정상해가 된다. 이 계산은 정상성까지만 보인다. 표본이 이 분포로 간다는 서술은 논문의 것이다. 논문은 초기 밀도 $q_0$에서 출발한 표본을 Langevin SDE로 진화시키면 $\mathbf{z}_\infty$가 $q_\infty(\mathbf{z})\propto e^{-\mathcal{L}(\mathbf{z})}$, 곧 참 사후분포를 따른다고 설명하며, 이것이 서론의 점근적 회복 주장의 근거다. 이 방식은 복잡한 밀도에서 표본을 뽑는 데 이미 쓰여 왔다고 소개된다.

Hamiltonian Monte Carlo도 보조변수 $\boldsymbol{\omega}$를 덧붙인 확장 공간 $\tilde{\mathbf{z}} = (\mathbf{z},\boldsymbol{\omega})$ 위의 정규화 흐름으로 기술할 수 있다. 논문은 이 Hamiltonian 흐름을 5절에서 Salimans et al.(2015)의 Hamiltonian 변분 근사와 연결하는 데 쓴다.

## 행렬식 보조정리로 O(D)에 계산하는 평면 흐름과 방사 흐름

유한 흐름으로 확장 가능한 추론을 하려면 가역 변환의 족과 야코비안 행렬식을 효율적으로 계산하는 방법을 함께 정해야 한다. 가역 신경망처럼 일반적인 가역 모수 함수를 만들기는 쉽다. 그러나 논문에 따르면 이런 방식은 야코비안 행렬식 계산 비용이 대개 $O(LD^3)$이다(여기서 $D$는 은닉층 차원, $L$은 은닉층 수). 행렬식의 기울기 계산도 $O(LD^3)$의 추가 연산과 수치적으로 불안정할 수 있는 역행렬을 요구한다. 그래서 논문은 행렬식을 싸게 계산하거나 아예 필요로 하지 않는 흐름을 요구 조건으로 둔다.

평면 흐름의 한 단계는 다음과 같다.

$$
f(\mathbf{z}) = \mathbf{z} + \mathbf{u}\,h(\mathbf{w}^\top\mathbf{z} + b) \tag{10}
$$

모수는 $\lambda = \{\mathbf{w}\in\mathbb{R}^D, \mathbf{u}\in\mathbb{R}^D, b\in\mathbb{R}\}$이고, $h$는 도함수 $h'$를 갖는 매끄러운 원소별 비선형 함수다. 식 (10)을 $\mathbf{z}$로 미분하면 야코비안은 단위행렬에 랭크 1 행렬을 더한 $\mathbf{I} + \mathbf{u}\,\psi(\mathbf{z})^\top$이 된다. 논문은 행렬식 보조정리(matrix determinant lemma)로 이 행렬식을 내적 하나로 줄인다.

$$
\psi(\mathbf{z}) = h'(\mathbf{w}^\top\mathbf{z} + b)\,\mathbf{w} \tag{11}
$$

$$
\det\left\lvert\frac{\partial f}{\partial\mathbf{z}}\right\rvert = \big\lvert\det(\mathbf{I} + \mathbf{u}\,\psi(\mathbf{z})^\top)\big\rvert = \big\lvert 1 + \mathbf{u}^\top\psi(\mathbf{z})\big\rvert \tag{12}
$$

$D\times D$ 행렬의 행렬식 대신 길이 $D$인 벡터의 내적 하나만 계산하면 되므로 로그 행렬식 비용은 $O(D)$다. 이를 식 (7)에 넣으면 평면 흐름의 밀도는 다음과 같이 암묵적으로 주어진다. 여기서 $\mathbf{z}_K = f_K\circ f_{K-1}\circ\cdots\circ f_1(\mathbf{z})$이다.

$$
\ln q_K(\mathbf{z}_K) = \ln q_0(\mathbf{z}) - \sum_{k=1}^{K}\ln\big\lvert 1 + \mathbf{u}_k^\top\psi_k(\mathbf{z}_k)\big\rvert \tag{13}
$$

식 (10)에서 변위의 방향은 $\mathbf{u}$로 고정되고, 크기는 스칼라 $\mathbf{w}^\top\mathbf{z}+b$에만 의존한다. 논문은 이 변환이 초평면 $\mathbf{w}^\top\mathbf{z}+b = 0$에 수직인 방향으로 수축과 팽창을 반복해 $q_0$을 바꾼다고 설명하며, 그래서 평면 흐름이라는 이름이 붙었다. 단계당 모수는 $\mathbf{w}$, $\mathbf{u}$, $b$를 합쳐 $2D+1$개다.

방사 흐름은 기준점 주변의 밀도를 바꾼다.

$$
f(\mathbf{z}) = \mathbf{z} + \beta\,h(\alpha, r)\,(\mathbf{z} - \mathbf{z}_0) \tag{14}
$$

여기서 $r = \lvert\mathbf{z}-\mathbf{z}_0\rvert$, $h(\alpha,r) = 1/(\alpha+r)$이고, 모수는 $\lambda = \{\mathbf{z}_0\in\mathbb{R}^D, \alpha\in\mathbb{R}, \beta\in\mathbb{R}\}$이다. 이 $\mathbf{z}_0$는 흐름의 초기 표본이 아니라 방사 흐름이 중심으로 삼는 기준점이다. 식 (6)의 $\mathbf{z}_0$와 기호가 겹치므로 구현할 때 이름을 분리해야 한다. 이 변환은 기준점 주변에 방사 방향의 수축과 팽창을 가한다.

방사 흐름의 행렬식이 선형 시간에 계산되는 이유는 식 (14)를 직접 미분하면 드러난다(보충 유도). $\partial r/\partial\mathbf{z} = (\mathbf{z}-\mathbf{z}_0)/r$를 쓰면 야코비안은 단위행렬의 배수에 랭크 1 행렬을 더한 꼴이다.

$$
\frac{\partial f}{\partial\mathbf{z}} = [1+\beta h(\alpha,r)]\,\mathbf{I} + \frac{\beta\,h'(\alpha,r)}{r}\,(\mathbf{z}-\mathbf{z}_0)(\mathbf{z}-\mathbf{z}_0)^\top
$$

$\mathbf{z}-\mathbf{z}_0$에 수직인 $d-1$개 방향의 고유값은 $1+\beta h(\alpha,r)$이고, $\mathbf{z}-\mathbf{z}_0$ 방향의 고유값은 $1+\beta h(\alpha,r)+\beta h'(\alpha,r)\,r$이다. 따라서 행렬식은 $[1+\beta h(\alpha,r)]^{d-1}[1+\beta h(\alpha,r)+\beta h'(\alpha,r)\,r]$이고, $r$을 구하는 데 드는 $O(D)$ 외에는 스칼라 연산뿐이다. 논문에 인쇄된 행렬식도 첫 인자의 $(d-1)$제곱에 반경 방향 인자 하나를 곱한 같은 구조이지만, 둘째 인자의 $h'$ 항 앞에 $\beta$가 없는 형태로 적혀 있다. 구현할 때는 식 (14)를 미분한 위 형태를 기준으로 대조하는 편이 안전하다.

논문 Figure 1은 단위 가우시안과 균등분포를 초기 밀도 $q_0$로 두고 평면 흐름과 방사 흐름을 $K = 1, 2, 10$번 적용한 결과를 보여 준다. 논문은 이 시각화를 근거로, 두 번의 연속 변환만으로 구형 가우시안을 이봉 분포로 바꿀 수 있다고 설명한다.

식 (10)이나 (14) 꼴의 함수가 모두 가역인 것은 아니다. 논문은 가역 조건과, 그 조건을 수치적으로 안정하게 만족시키는 방법을 부록에서 다룬다고 밝힌다. 식 (12)만 보아도 $1+\mathbf{u}^\top\psi(\mathbf{z}) = 0$인 점에서는 로그 항이 발산한다. 가역 조건을 보장하는 제약 없이 자유 모수를 그대로 쓰면 식 (13)의 전제가 깨질 수 있다.

> 식 (7)과 (13)은 $k$번째 항을 $\partial f_k/\partial\mathbf{z}_k$, $\psi_k(\mathbf{z}_k)$로 적는다. 한편 3.1절은 $\mathbf{z}_k = f_k(\mathbf{z}_{k-1})$로 정의하고, 식 (12)의 $\psi(\mathbf{z})$는 변환 $f$에 들어가는 입력에서 계산된다. 식 (5)를 한 단계씩 적용한 결과와 일치시키려면 $k$번째 로그 행렬식은 $f_k$의 입력 $\mathbf{z}_{k-1}$에서 계산해야 한다. 구현에서는 $\mathbf{z}$를 갱신하기 전에 $\psi_k$를 먼저 구한다.
{: .prompt-warning }

이 절에 쓰인 식의 유도는 [야코비안과 변수변환, Hutchinson 대각합 추정](/posts/math-change-of-variables/)에서 다룬다.

## 로그 야코비안 합을 품은 자유 에너지와 Algorithm 1

길이 $K$인 흐름으로 근사 사후분포를 $q_\phi(\mathbf{z}\mid\mathbf{x}) := q_K(\mathbf{z}_K)$로 두면, 식 (3)의 자유 에너지를 초기 분포 $q_0$ 위의 기댓값으로 쓸 수 있다.

$$
\begin{aligned}
\mathcal{F}(\mathbf{x}) &= \mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}\big[\log q_\phi(\mathbf{z}\mid\mathbf{x}) - \log p(\mathbf{x},\mathbf{z})\big]\\
&= \mathbb{E}_{q_0(\mathbf{z}_0)}\big[\ln q_K(\mathbf{z}_K) - \log p(\mathbf{x},\mathbf{z}_K)\big]\\
&= \mathbb{E}_{q_0(\mathbf{z}_0)}\big[\ln q_0(\mathbf{z}_0)\big] - \mathbb{E}_{q_0(\mathbf{z}_0)}\big[\log p(\mathbf{x},\mathbf{z}_K)\big] - \mathbb{E}_{q_0(\mathbf{z}_0)}\Big[\sum_{k=1}^{K}\ln\big\lvert 1+\mathbf{u}_k^\top\psi_k(\mathbf{z}_k)\big\rvert\Big] \qquad (15)
\end{aligned}
$$

첫 줄은 식 (3)의 두 항을 결합분포 하나로 묶은 것이다. 둘째 줄은 식 (8)로 기댓값을 $q_0$ 위로 옮긴 것이고, 셋째 줄은 식 (13)을 대입한 것이다. 세 항은 의존하는 모수가 서로 다르다. 첫 항은 초기 밀도에만 의존하므로 흐름 모수 $\lambda$와 무관하다. 둘째 항은 흐름을 통과한 $\mathbf{z}_K$에서 결합 로그확률을 평가하며, 생성 모형 $\theta$를 만나는 유일한 항이다. 셋째 항은 단계별 부피 변화의 합이다.

따라서 $\lambda$는 둘째와 셋째 항에만 들어간다. 셋째 항을 빼면 $\lambda$에 대한 목적은 $-\mathbb{E}[\log p(\mathbf{x},\mathbf{z}_K)]$만 남고, 모든 표본을 결합밀도가 큰 곳으로 모으는 수축 변환을 막을 항이 없어진다. 수축하는 단계는 $\ln\lvert 1+\mathbf{u}_k^\top\psi_k\rvert < 0$이므로 셋째 항 앞의 음의 부호를 거쳐 $\mathcal{F}$를 키운다. 식에서 읽으면 로그 야코비안 합이 바로 이 수축에 대한 벌점 역할을 한다.

논문은 정규화 흐름과 이 하한을 일반화된 변분 EM을 포함한 어떤 변분 최적화 방식에도 쓸 수 있다고 밝힌다. 상각 추론에서는 심층 신경망이 관측 $\mathbf{x}$를 받아 초기 밀도 $q_0 = \mathcal{N}(\boldsymbol{\mu},\boldsymbol{\sigma})$의 모수($\boldsymbol{\mu},\boldsymbol{\sigma}\in\mathbb{R}^D$)와 흐름 모수 $\lambda$를 함께 출력한다. 흐름 모수도 데이터 점마다 추론망이 내는 값이므로, 평면 흐름이라면 추론망의 출력 차원이 $K$에 비례해 늘어난다.

![추론망이 관측에서 흐름 모수를 내고, 흐름을 통과한 표본을 생성 모형이 받는 구조 도식](/assets/img/posts/variational-inference-with-normalizing-flows/figure1.png){: w="700" }
_그림 1. 논문 Figure 2. 왼쪽 추론망은 관측을 결정적 층에 통과시켜 흐름의 모수로 옮기며, 위쪽 상자 안의 $w_1, u_1, \dots, w_K, u_K$ 단계가 흐름을 이룬다. 오른쪽 생성 모형은 학습 중에 추론망이 만든 사후분포 표본을 받는다. 둥근 용기는 확률변수 층, 사각 용기는 결정적 층이다._

Algorithm 1은 기존 DLGM 상각 추론 알고리즘을 조금 수정한 형태다. 미니배치 $\mathbf{x}$를 받아 $\mathbf{z}_0\sim q_0(\cdot\mid\mathbf{x})$를 뽑고, $\mathbf{z}_K = f_K\circ\cdots\circ f_1(\mathbf{z}_0)$를 계산한다. 그다음 $\mathcal{F}(\mathbf{x})\approx\mathcal{F}(\mathbf{x},\mathbf{z}_K)$로 근사하고, $\theta$와 $\phi$를 모두 $-\nabla\mathcal{F}(\mathbf{x})$에 비례하게 갱신한다. 추론망과 생성 모형이 하나의 계산 그래프로 이어지므로 두 쪽 모수의 기울기를 한 번에 얻는다. 아래는 6.1절 설정을 따라 평면 흐름과 $h = \tanh$로 데이터 점 하나의 $\mathcal{F}(\mathbf{x},\mathbf{z}_K)$를 계산하는 의사코드다.

```python
# 데이터 점 x 하나에 대한 F(x, z_K)의 단일 표본 추정 (Algorithm 1의 z0 표집, 흐름 적용, F 근사 단계)
# encoder: 추론망, log_joint: 생성 모형의 log p(x, z)
# mu, sigma, u_k, w_k: 길이 D 벡터 / b_k: 스칼라 / h = tanh
# 가역 조건을 보장하는 모수 제약은 이 스케치에 넣지 않았다
def free_energy_estimate(x, encoder, log_joint, beta=1.0):
    mu, sigma, flows = encoder(x)              # q0 = N(mu, sigma)의 모수와 [(u_1, w_1, b_1), ..., (u_K, w_K, b_K)]
    eps = standard_normal(len(mu))
    z = mu + sigma * eps                       # z_0 (재매개변수화)
    log_q = log_normal_density(z, mu, sigma)   # ln q0(z0)
    for u, w, b in flows:                      # k = 1, ..., K
        a = dot(w, z) + b                      # 이 시점의 z는 f_k의 입력 z_{k-1}
        psi = (1.0 - tanh(a) ** 2) * w         # 식 (11): h'(a) w
        log_q -= log(abs(1.0 + dot(u, psi)))   # 식 (13)의 k번째 항
        z = z + u * tanh(a)                    # 식 (10): z_k = f_k(z_{k-1})
    # log_q = ln q_K(z_K). beta < 1이면 식 (20)의 어닐링된 목적
    return log_q - beta * log_joint(x, z)
```

미니배치 평균의 기울기는 RMSprop이나 AdaGrad 같은 전처리된 확률적 경사 방법에 넣는다. 갱신식은 $(\theta^{t+1},\phi^{t+1})\leftarrow(\theta^{t},\phi^{t}) + \Gamma^{t}(g^{t}_\theta, g^{t}_\phi)$이며, 위첨자 $t$는 반복 인덱스, $\Gamma$는 기울기 크기를 적응적으로 조절하는 대각 전처리 행렬이다.

추론 모형에서 표본을 뽑고 로그 야코비안을 계산하는 비용은 $O(LN^2) + O(KD)$다. $L$은 데이터를 흐름 모수로 옮기는 결정적 층의 수, $N$은 평균 은닉층 크기, $K$는 흐름 길이, $D$는 잠재변수 차원이다. 첫 항은 추론망 계산에 해당하고, 흐름이 더하는 비용은 $K$와 $D$에 선형인 둘째 항이다. 앞의 가역 신경망 비용에서 $L$은 은닉층 수, 식 (4)에서는 잠재층 수였지만, 여기서는 추론망의 층 수를 가리킨다. 논문은 전체 알고리즘이 많아야 이차 비용이므로 실제 대규모 시스템과 견줄 만하다고 정리한다.

## NICE와 HVI를 부피 보존 흐름으로 다시 읽기

논문은 흐름 기반 사후분포를 야코비안을 다루는 방식에 따라 두 갈래로 나눈다. 일반 정규화 흐름은 행렬식을 계산하되 선형 시간에 계산되도록 변환을 고른다. 부피 보존 흐름(volume-preserving flow)은 야코비안 행렬식이 1이 되도록 변환을 설계한다. 두 갈래 모두 유한 흐름과 무한소 흐름이 가능하다. 논문이 각 범주에 배치한 방법은 다음과 같다.

| 방법 | 야코비안 처리 | 흐름 종류 | 논문이 밝힌 조건·비용 |
|---|---|---|---|
| 평면·방사 흐름 (4절) | 일반 흐름, 행렬식을 선형 시간에 계산 | 유한 | 단계마다 $O(D)$ 로그 행렬식 |
| NICE (Dinh et al., 2014) | 부피 보존, 행렬식 1 | 유한 | 모든 성분을 섞으려면 분할을 번갈아 바꿔야 함 |
| HVI (Salimans et al., 2015) | 부피 보존 | 무한소 | 반복마다 우도와 기울기를 한 번 이상 평가, 학습과 테스트 모두 |

[NICE](/posts/nice-non-linear-independent-components-estimatio/)(Non-linear Independent Components Estimation)의 변환은 역함수를 쉽게 계산할 수 있는 신경망이다.

$$
f(\mathbf{z}) = \big(\mathbf{z}_A,\ \mathbf{z}_B + h_\lambda(\mathbf{z}_A)\big) \tag{16}
$$

$$
g(\mathbf{z}') = \big(\mathbf{z}'_A,\ \mathbf{z}'_B - h_\lambda(\mathbf{z}'_A)\big) \tag{17}
$$

$\mathbf{z} = (\mathbf{z}_A,\mathbf{z}_B)$는 벡터를 임의로 둘로 나눈 것이고, $h_\lambda$는 모수 $\lambda$를 갖는 신경망이다. 식 (16)의 출력 $\mathbf{z}'_A = \mathbf{z}_A$는 $\mathbf{z}_B$에 의존하지 않으므로 $\partial\mathbf{z}'_A/\partial\mathbf{z}_B = 0$이고, 두 대각 블록이 단위행렬인 블록 삼각 야코비안이 된다. 논문 표현으로 윗삼각 부분이 0인 이 야코비안의 행렬식은 1이다. 따라서 표본이 흐름을 통과해도 밀도값은 바뀌지 않는다.

$$
\ln q_K(f_K\circ f_{K-1}\circ\cdots\circ f_1(\mathbf{z}_0)) = \ln q_0(\mathbf{z}_0) \tag{18}
$$

임의의 점 $\mathbf{z}'$의 밀도를 구할 때는 역변환 $g_1\circ g_2\circ\cdots\circ g_K$로 $\mathbf{z}_0$를 되찾아 $q_0$에서 값을 읽는다(식 19). 한 번의 변환은 $\mathbf{z}_A$를 그대로 두므로, 모든 성분을 섞으려면 단계마다 분할을 바꿔야 한다. Dinh et al.은 $\mathbf{z}_A = \mathbf{z}_{1:d}$, $\mathbf{z}_B = \mathbf{z}_{d+1:D}$ 꼴의 분할을 가정한다. 이 논문은 분할 전에 성분을 섞는 두 장치를 더해 비교 대상으로 삼는다. 무작위 순열을 쓰는 NICE-perm과 무작위 직교 변환을 쓰는 NICE-orth다. 무작위 직교 행렬은 성분이 독립 단위 가우시안인 행렬을 QR 분해해 얻은 Q 행렬이다. 순열 행렬과 직교 행렬은 행렬식의 절댓값이 1이므로 부피 보존 성질을 깨지 않는다.

Hamiltonian 변분 근사(HVI)는 보조변수 $\boldsymbol{\omega}$를 덧붙인 $q(\mathbf{z},\boldsymbol{\omega}\mid\mathbf{x})$를 근사 사후분포로 쓴다. $\mathbf{z}$와 $\boldsymbol{\omega}$가 독립이고 $(\mathbf{z}',\boldsymbol{\omega}') = f(\mathbf{z},\boldsymbol{\omega})$이면, 변수 변환 규칙에 따라 $q(\mathbf{z}',\boldsymbol{\omega}') = \lvert J\rvert\,q(\mathbf{z})\,q(\boldsymbol{\omega})$다. Salimans et al.은 MCMC 문헌의 전이 연산자, 특히 Langevin과 Hybrid Monte Carlo에서 부피 보존 가역 변환을 얻는다. 논문은 전이 함수의 반복 횟수가 무한대로 가면 $q(\mathbf{z}')$가 참 분포 $p(\mathbf{z}\mid\mathbf{x})$로 간다는 점을 들어, HVI를 3.2절의 Hamiltonian 무한소 흐름을 활용하는 또 다른 방식으로 해석한다. 표의 비용 항목은 이 방식의 대가다. 평면 흐름은 흐름 단계 안에서 우도를 평가하지 않는다. Algorithm 1에서 생성 모형이 쓰이는 곳은 $\mathcal{F}(\mathbf{x},\mathbf{z}_K)$를 계산하는 단계뿐이다.

## 고리·주기 띠 모양 2차원 에너지에서 흐름 길이 2·8·32 비교

정규화 흐름 기반 밀도 근사의 표현력을 보기 위해, 논문은 비정규화 2차원 밀도 $p(\mathbf{z})\propto\exp[-U(\mathbf{z})]$ 네 개를 근사 대상으로 둔다. $z_1$, $z_2$는 2차원 벡터 $\mathbf{z}$의 성분이다.

| | 퍼텐셜 $U(\mathbf{z})$ |
|---|---|
| 1 | $\frac{1}{2}\left(\frac{\lVert\mathbf{z}\rVert-2}{0.4}\right)^2 - \ln\left(e^{-\frac{1}{2}\left[\frac{z_1-2}{0.6}\right]^2} + e^{-\frac{1}{2}\left[\frac{z_1+2}{0.6}\right]^2}\right)$ |
| 2 | $\frac{1}{2}\left[\frac{z_2 - w_1(\mathbf{z})}{0.4}\right]^2$ |
| 3 | $-\ln\left(e^{-\frac{1}{2}\left[\frac{z_2 - w_1(\mathbf{z})}{0.35}\right]^2} + e^{-\frac{1}{2}\left[\frac{z_2 - w_1(\mathbf{z}) + w_2(\mathbf{z})}{0.35}\right]^2}\right)$ |
| 4 | $-\ln\left(e^{-\frac{1}{2}\left[\frac{z_2 - w_1(\mathbf{z})}{0.4}\right]^2} + e^{-\frac{1}{2}\left[\frac{z_2 - w_1(\mathbf{z}) + w_3(\mathbf{z})}{0.35}\right]^2}\right)$ |

_표 1. 논문 Table 1(시험용 에너지 함수). $w_1(\mathbf{z}) = \sin(2\pi z_1/4)$, $w_2(\mathbf{z}) = 3e^{-\frac{1}{2}[(z_1-1)/0.6]^2}$, $w_3(\mathbf{z}) = 3\sigma((z_1-1)/0.3)$, $\sigma(x) = 1/(1+e^{-x})$이다. 이 표의 $\sigma$는 시그모이드 함수다._

식을 그대로 읽으면, $U_1$의 첫 항은 $\lVert\mathbf{z}\rVert = 2$에서 최소가 되어 고리 모양을 만들고, 둘째 항은 $z_1 = \pm 2$ 근처의 두 봉우리를 겹친다. $U_2$부터 $U_4$까지는 $z_2$가 $w_1(\mathbf{z}) = \sin(2\pi z_1/4)$를 따라 흔들리는 띠다. $U_3$와 $U_4$에는 $w_2$(가우시안 봉우리)나 $w_3$(시그모이드 계단)만큼 어긋난 두 번째 띠가 더해진다. 논문은 이 분포들이 다봉성과 주기성처럼 흔히 쓰는 근사 사후분포로는 잡을 수 없는 특성을 가진다고 설명한다.

평면 흐름 쪽은 식 (10)의 비선형 함수로 $h(z) = \tanh(z)$를 쓰고, 초기 분포로 대각 가우시안 $q_0(\mathbf{z}) = \mathcal{N}(\mathbf{z}\mid\boldsymbol{\mu},\sigma^2\mathbf{I})$를 쓴다. 흐름 길이는 2, 8, 32로 바꾸며, 같은 변환 수의 NICE와 비교한다.

![2차원 에너지 함수 네 개에 대한 참 밀도와 평면 흐름, NICE 근사 비교](/assets/img/posts/variational-inference-with-normalizing-flows/figure3.png){: w="700" }
_그림 2. 논문 Figure 3. (a)는 표 1의 네 에너지 함수가 정의하는 참 밀도, (b)는 평면 흐름(식 13)의 근사, (c)는 NICE의 근사를 흐름 길이 $K = 2, 8, 32$에 대해 $(-4,4)^2$ 범위에서 그린 것이다. (d)는 논문 캡션에 따르면 처음 세 경우에 대해 참 밀도와 근사 밀도 사이의 KL 발산을 흐름 길이별로 비교한 결과이며, 그래프의 세로축 이름은 Variational Bound (nats)로 인쇄되어 있다. 범례의 RF 항목은 논문 본문에서 따로 설명되지 않는다._

논문은 Figure 3(b)에서 흐름 길이가 늘수록 근사 품질이 크게 좋아진다고 보고한다. Figure 3(d)는 평면 흐름과, 무작위 직교 행렬 또는 무작위 순열 행렬을 쓴 NICE의 요약 통계로 소개된다. 저자들은 흐름 길이를 키우면 NICE와 평면 흐름이 같은 점근 성능에 이를 수도 있지만, 평면 흐름은 훨씬 적은 모수를 쓴다고 보고한다. 그 이유는 추정의 형태로 제시된다. 평면 흐름의 모수는 모두 학습되는 반면, NICE에서 성분을 섞는 장치는 학습되지 않고 무작위로 초기화된다는 것이다. 무작위 직교 행렬과 무작위 순열 사이에는 뚜렷한 차이가 관찰되지 않았다.

## 이진화 MNIST와 CIFAR-10 패치에서 흐름 길이를 늘린 결과

결과 절 첫머리에 적힌 학습 방식은 다음과 같다. 식 (20)의 어닐링된 자유 에너지에 대한 몬테카를로 기울기로 $\theta$와 $\phi$를 학습하고, 기울기 추정에는 확률적 역전파를 쓴다. 몬테카를로 추정에는 모수를 갱신할 때마다 데이터 점 하나당 잠재변수 표본 하나를 쓴다. 식 (20)을 항별로 나눈 형태는 다음과 같다.

$$
\mathbb{E}_{q_0(\mathbf{z}_0)}\big[\ln q_0(\mathbf{z}_0)\big] - \beta_t\,\mathbb{E}_{q_0(\mathbf{z}_0)}\big[\log p(\mathbf{x},\mathbf{z}_K)\big] - \mathbb{E}_{q_0(\mathbf{z}_0)}\Big[\sum_{k=1}^{K}\ln\big\lvert 1+\mathbf{u}_k^\top\psi_k(\mathbf{z}_k)\big\rvert\Big]
$$

식 (15)와 달리 결합 로그확률 항에만 역온도(inverse temperature) $\beta_t\in[0,1]$가 곱해진다. $\beta_t$는 $\beta_t = \min(1,\,0.01 + t/10000)$을 따르며, 0.01에서 시작해 10000 반복 뒤 1이 된다. 나머지 두 항을 합하면 $\mathbb{E}[\ln q_K(\mathbf{z}_K)]$이므로, $\beta_t$가 작은 학습 초반에는 근사 분포의 엔트로피를 키우는 쪽의 비중이 상대적으로 크다고 해석할 수 있다. 논문이 밝힌 도입 이유는 이렇게 했을 때 결과가 더 좋았다는 관찰이다. $t$를 모수 갱신 횟수로 읽으면, 결과를 모은 500,000번 갱신 시점에는 $\beta_t = 1$이므로 최종 목적은 식 (15)와 같다.

확률변수 사이의 조건부 확률을 이루는 신경망은 은닉 유닛 400개의 결정적 층이며, 창 크기 4의 Maxout 비선형 함수를 쓴다. 미니배치 크기는 100이고, RMSprop(학습률 $1\times10^{-5}$, 모멘텀 0.9)으로 최적화한다. 결과는 500,000번 갱신 뒤에 수집한다. 각 실험은 서로 다른 시드로 100번 반복해 평균과 표준오차를 보고한다고 밝힌다. 참 주변우도는 추론망에서 뽑은 표본 200개로 중요도 표집(importance sampling)을 해서 추정한다.

MNIST는 0부터 9까지의 손글씨 숫자 이미지 데이터셋으로, 학습 이미지 60,000장과 테스트 이미지 10,000장이며 크기는 28×28이다. 논문은 Uria et al.(2014)의 이진화 데이터셋을 쓰고, 잠재변수 40개인 DLGM을 500,000번 갱신해 학습한다. 평면 정규화 흐름(DLGM+NF)과 부피 보존 방식인 NICE(DLGM+NICE)는 완전히 같은 모형에서 흐름 길이 $K$만 바꿔 비교한다.

![MNIST에서 흐름 길이에 따른 자유 에너지, KL 발산, 음의 로그우도](/assets/img/posts/variational-inference-with-normalizing-flows/figure4.png){: w="700" }
_그림 3. 논문 Figure 4. MNIST에서 흐름 길이에 따른 (a) 자유 에너지 $\mathcal{F}(\mathbf{x})$(그래프 표기는 Variational Bound, 값이 작을수록 좋다), (b) 근사 사후분포와 참 사후분포 사이의 KL 발산, (c) $-\ln p(\mathbf{x})$를 보여 준다. NF는 평면 흐름, NICE-perm은 무작위 순열을 쓴 NICE다._

논문은 Figure 4에서 흐름 길이가 늘수록 하한 $\mathcal{F}$가 일관되게 좋아지고(4a), 근사 사후분포 $q(\mathbf{z}\mid\mathbf{x})$와 참 사후분포 $p(\mathbf{z}\mid\mathbf{x})$ 사이의 KL 발산이 줄어들며(4b), 일반 정규화 흐름이 NICE보다 낫다고 정리한다. 더 넓은 비교는 Table 2에 있다.

| 모형 | $-\ln p(\mathbf{x})$ |
|---|---|
| DLGM diagonal covariance | $\le 89.9$ |
| DLGM+NF ($k = 10$) | $\le 87.5$ |
| DLGM+NF ($k = 20$) | $\le 86.5$ |
| DLGM+NF ($k = 40$) | $\le 85.7$ |
| DLGM+NF ($k = 80$) | $\le 85.1$ |
| DLGM+NICE ($k = 10$) | $\le 88.6$ |
| DLGM+NICE ($k = 20$) | $\le 87.9$ |
| DLGM+NICE ($k = 40$) | $\le 87.3$ |
| DLGM+NICE ($k = 80$) | $\le 87.2$ |
| DLGM + HVI (1 leapfrog step) — Salimans et al. (2015) | 88.08 |
| DLGM + HVI (4 leapfrog steps) — Salimans et al. (2015) | 86.40 |
| DLGM + HVI (8 leapfrog steps) — Salimans et al. (2015) | 85.51 |
| DARN $n_h = 500$ — Gregor et al. (2014) | 84.71 |
| DARN $n_h = 500$, adaNoise — Gregor et al. (2014) | 84.13 |

_표 2. 논문 Table 2. 이진화 MNIST 테스트 집합의 음의 로그확률(낮을수록 좋다). HVI와 DARN 행은 각각 표시한 논문에서 가져온 값이다._

같은 모형 안의 비교에서는 결론이 분명하다. 대각 공분산 DLGM의 89.9에 비해 평면 흐름은 $k$를 두 배씩 늘릴 때마다 87.5, 86.5, 85.7, 85.1로 내려가고, 내려가는 폭은 점점 줄어든다. NICE는 88.6, 87.9, 87.3, 87.2로 내려가며, $k = 40$과 $k = 80$의 값이 거의 같다. 평면 흐름 $k = 20$의 86.5는 이미 NICE $k = 80$의 87.2보다 낮다.

다른 방법과의 비교에는 조건이 붙는다. HVI 행에 대해 논문은 모형 명세가 다르므로 이 데이터에서 그 방식이 도달할 수 있는 성능을 가늠하는 지표로 제시한다고 밝힌다. Gregor et al.(2014)에서 가져온 DARN의 84.71과 84.13은 평면 흐름 $k = 80$의 85.1보다 낮다. 따라서 이 표에서 정규화 흐름이 다른 근사보다 낫다는 주장을 직접 받치는 것은 같은 모형에서 비교한 NICE 결과다. Table 2에는 표준오차가 적혀 있지 않으므로, NICE $k = 40$의 87.3과 $k = 80$의 87.2처럼 작은 차이가 반복 간 변동보다 큰지는 표만으로 판단하기 어렵다.

CIFAR-10은 3×32×32 크기의 RGB 자연 이미지로, 학습 이미지 50,000장과 테스트 이미지 10,000장이다. 논문은 여기서 3×8×8 무작위 패치를 잘라 쓴다. 색 값은 $\epsilon = 0.0001$을 두고 $[\epsilon, 1-\epsilon]$ 범위로 변환하며, MNIST와 비슷한 DLGM을 잠재변수 30개로 쓴다. 데이터가 이진이 아니므로 관측 우도는 logit-normal 분포다.

$$
p(\mathbf{x}\mid\boldsymbol{\mu},\boldsymbol{\alpha}) = \prod_i \frac{\mathcal{N}(\mathrm{logit}(x_i)\mid\mu_i,\alpha_i)}{x_i(1-x_i)},\qquad \mathrm{logit}(x) = \log\frac{x}{1-x}
$$

분모의 $x_i(1-x_i)$는 $\mathrm{logit}$의 도함수 $1/(x(1-x))$의 역수이며, 식 (5)를 1차원에 적용한 형태다. $[\epsilon, 1-\epsilon]$ 범위에서는 $\mathrm{logit}$이 유한한 값을 가진다.

| | $K = 0$ | $K = 2$ | $K = 5$ | $K = 10$ |
|---|---|---|---|---|
| $-\ln p(\mathbf{x})$ | -293.7 | -308.6 | -317.9 | -320.7 |

_표 3. 논문 Table 3. CIFAR-10 패치의 테스트 성능._

연속값에 대한 밀도는 1을 넘을 수 있으므로 $-\ln p(\mathbf{x})$가 음수로 나올 수 있으며, 값이 작을수록 좋다. 식 (6)에 비추어 보면 $K = 0$은 변환이 없는 경우, 곧 초기 가우시안만 쓴 경우로 읽을 수 있다. $K$가 0, 2, 5, 10으로 늘어날 때 값은 -293.7에서 -320.7까지 단조롭게 내려간다. 논문은 이를 흐름 길이 증가가 테스트 로그우도를 일관되게 개선하고 더 나은 사후분포 근사로 이어진다는 근거로 든다. 이 표에는 NICE와의 비교가 없다.

## 점근적 회복 주장과 유한 평면 흐름 사이의 간격

논문 결론은 두 가지를 결합한다. 하나는 어떤 정규화 흐름 족은 점근 영역에서 참 사후분포를 포함할 만큼 풍부하다는 점이고, 다른 하나는 특정 잠재변수 모형에서 최대우도 모수 추정의 국소 수렴과 일관성에 관한 결과(Wang & Titterington, 2004)다. 저자들은 이 둘을 합치면 변분 추론을 경쟁력 있는 기본 추론 방법으로 쓰는 데 대한 반론을 넘을 수 있다고 주장하고, 이 주장을 엄밀하게 만드는 일은 중요한 후속 연구로 남긴다.

점근 논거의 근거는 3.2절의 Langevin 흐름이다. 실험에서 제안 방법으로 쓴 것은 유한 길이의 평면 흐름이며, 이는 다른 변환 족이다. 따라서 Langevin 정상분포 논거가 평면 흐름으로 저절로 옮겨 가지는 않는다고 보는 편이 정확하다. 실험이 보여 주는 것은 정해진 설정에서 흐름 길이를 2·8·32(2차원 밀도), 10·20·40·80(MNIST), 0·2·5·10(CIFAR-10 패치)으로 늘릴 때 근사 품질과 테스트 로그우도가 좋아졌다는 경험적 경향이다.

흐름 길이만 늘려 실행 시점에 사후분포의 복잡도를 조절할 수 있다는 점은 논문이 결론에서 드는 실용적 성질이며, 추가 비용은 4.3절의 $O(KD)$로 흐름 길이에 선형이다. 그 대신 평면 변환 한 번이 만드는 변위는 방향이 $\mathbf{u}$로 고정되고 크기가 스칼라 $\mathbf{w}^\top\mathbf{z}+b$에만 의존한다(식 10). 이 구조는 단계당 비용을 $O(D)$로 낮추는 대신 단계 하나의 변형 자유도를 제한하는 교환으로 해석할 수 있다. 40차원 잠재변수의 MNIST에서 $k = 80$까지 $-\ln p(\mathbf{x})$가 계속 내려간 Table 2는 이 해석과 양립하지만, 단계 수와 표현력의 관계를 직접 검증한 실험은 아니다.

저자들은 식 (10)과 (14)가 쓸 수 있는 많은 사상 가운데 두 개일 뿐이라고 밝힌다. 지지 집합이 제한된 경우처럼 다른 제약이 필요한 사후분포에는 다른 변환을 설계할 수 있다는 것이다. 사후분포의 여러 특성을 허용하면서도 효율적인 선형 시간 계산을 유지하는 변환 족을 체계화하는 일을 중요한 후속 과제로 꼽는다.
