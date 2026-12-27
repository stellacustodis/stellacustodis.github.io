---
title: "Residual Flows for Invertible Generative Modeling"
seo_title: "Residual Flows 논문 리뷰: 편향 없는 추정으로 개선한 가역 생성 모델"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/residual-flows-for-invertible-generative-modelin/
categories:
  - AI
  - Paper Review
tags: [paper-review, normalizing-flow, invertible-network, density-estimation, unbiased-estimation]
description: "Residual Flows는 i-ResNet의 log-determinant 급수를 러시안 룰렛 추정량으로 비편향 추정하고, Neumann 급수 기울기와 backward-in-forward로 학습 메모리를 줄이며, LipSwish로 도함수 포화를 피한다. 밀도 추정·샘플 품질·하이브리드 모델링 실험 결과를 조건과 함께 정리한다."
related: [invertible-residual-networks, neural-ordinary-differential-equations, flow-improving-flow-based-generative-models-with, deep-residual-learning]
paper:
  authors: "Ricky T. Q. Chen, Jens Behrmann, David Duvenaud, Jörn-Henrik Jacobsen"
  venue: "NeurIPS 2019"
  presentation: "Spotlight"
  institutions: ["University of Toronto", "Vector Institute", "University of Bremen"]
---

Residual Flows는 invertible residual network(i-ResNet)를 편향 없이 최대우도로 학습하는 흐름 기반 생성모델로 바꾼 연구다. i-ResNet은 잔차 블록 $f(x) = x + g(x)$에 립시츠(Lipschitz) 조건만 걸어 가역성을 얻는다. Residual Flows는 변수 변환 공식에 필요한 log-determinant를 무한 거듭제곱 급수로 쓰고, 이 급수를 무작위로 정한 개수의 항에서 자르는 러시안 룰렛(Russian roulette) 추정량으로 비편향 추정한다. 여기에 기울기 계산의 메모리를 줄이는 두 기법과 도함수 포화를 피하는 LipSwish 활성화 함수를 더한다. 논문은 이 구성을 밀도 추정과 샘플 품질에서 다른 흐름 모델과 비교하고, 생성과 분류를 함께 학습하는 하이브리드 모델링에서 coupling 블록과 비교한다.

## 구조 대신 립시츠 조건으로 얻는 가역성과 i-ResNet의 고정 절단 편향

흐름 기반 생성모델(flow-based generative model, normalizing flow)은 가역 변환 $f$로 데이터 $x$를 단순한 기저 분포의 변수로 보낸다. 변수 변환 정리를 쓰면 로그 밀도를 정확히 계산할 수 있다.

$$
\log p(x) = \log p(f(x)) + \log\left|\det\frac{df(x)}{dx}\right| \tag{2}
$$

첫 항은 변환된 점에서 평가한 기저 분포(보통 표준정규)의 로그 밀도다. 둘째 항은 $f$가 국소적으로 부피를 얼마나 바꾸는지 보정한다. 식 (2)를 계산할 수 있으면 최대우도 목적을 직접 학습에 쓸 수 있다. 확률적 하한만 최적화하는 변분 오토인코더(VAE)나, 학습에 별도의 판별 네트워크가 필요한 GAN과 다른 점이다.

흐름 모델 설계의 핵심 제약은 둘째 항의 계산 비용이다. 기존 흐름 모델은 야코비안이 희소하거나 특정 구조를 갖도록 변환을 제한해서 로그 밀도를 효율적으로 계산했고, 그 대가로 아키텍처를 공들여 설계해야 했다. 논문 Figure 1은 확장 가능한 흐름을 만드는 경로를 각 경로가 강제하는 야코비안 구조로 구분한다.

| 설계 경로 | 강제되는 야코비안 구조 |
|---|---|
| 행렬식 항등식(determinant identities) | 저랭크(low rank) |
| 자기회귀(autoregressive) | 하삼각(lower triangular) |
| coupling | 구조적 희소성(structured sparsity) |
| 비편향 추정(unbiased estimation), Residual Flows | 자유형(free-form) |

고차원 데이터로 확장되는 변환은 coupling 블록이나 상미분방정식 풀이 같은 특수한 구조에 기댄다. 논문은 이런 방식의 귀납 편향(inductive bias)이 강해서, 생성과 판별 모두에 쓸 표현을 학습하는 과제처럼 다른 용도로의 적용을 어렵게 할 수 있다고 본다.

[i-ResNet](/posts/invertible-residual-networks/)(Behrmann et al., 2019)은 다른 경로를 택했다. 잔차 블록 $y = f(x) = x + g(x)$에서 $g$의 립시츠 상수가 1보다 작으면, 즉 $g$가 축소 사상이면 Banach 고정점 정리에 의해 $f$는 가역이다. $y = x + g(x)$를 $x = y - g(x)$로 다시 쓰면 역함수 값은 이 고정점 방정식의 해이고, $g$가 축소 사상이면 그 해가 유일하다. i-ResNet은 이 조건을 스펙트럼 정규화(spectral normalization)로 강제했다. 야코비안 구조를 제한하는 대신 립시츠 조건 하나로 가역성을 얻으므로, 판별 과제에서 성공한 [잔차 네트워크](/posts/deep-residual-learning/) 구조를 비지도 흐름 모델에 그대로 가져올 수 있다.

$x \in \mathbb{R}^d$이고 $g:\mathbb{R}^d \to \mathbb{R}^d$이므로 정의에서 바로 $\frac{df}{dx} = I + J_g(x)$가 나온다. 여기서 $J_g(x) = \frac{dg(x)}{dx} \in \mathbb{R}^{d\times d}$다. i-ResNet은 식 (2)의 log det 항을 다음 거듭제곱 급수의 대각합(trace)으로 바꿔 썼다.

$$
\log p(x) = \log p(f(x)) + \operatorname{tr}\left(\sum_{k=1}^{\infty}\frac{(-1)^{k+1}}{k}[J_g(x)]^k\right) \tag{3}
$$

행렬식을 직접 구할 필요가 없고, 야코비안 거듭제곱의 대각합만 있으면 된다. 대각합은 Skilling-Hutchinson 추정량으로 확률적으로 추정한다. 논문은 $J_g$의 스펙트럼 반지름(spectral radius)이 1보다 작게 제약되므로 이 급수가 지수적으로 수렴한다고 설명한다.

남는 문제는 무한 급수를 어디서 자르느냐다. i-ResNet은 고정된 개수(5~10항)에서 급수를 잘랐다. 이 절단의 편향은 $x$의 차원이 클수록, $g$의 립시츠 상수가 클수록 커진다. 두 요소 모두 급수의 수렴 속도에 영향을 주기 때문이다. 그래서 고정 절단 추정량은 편향과 표현력 사이에서 균형을 맞춰야 하고, 고차원 데이터로 확장하기 어렵다. 목적함수와 기울기 자체에 편향이 들어가므로 이 학습은 엄밀한 의미의 최대우도가 아니다. 논문은 목적과 추정 편향을 분리하지 않으면 i-ResNet이 실제 최대우도 목적은 개선하지 못하고 편향을 최적화하게 된다고 지적한다.

![CIFAR-10 학습 중 i-ResNet의 편향된 학습 추정치와 실제 테스트 bits/dim, Residual Flow의 비편향 학습 추정치와 실제 테스트 bits/dim 곡선](/assets/img/posts/residual-flows-for-invertible-generative-modelin/figure2.png){: w="550" }
_그림 1. (원문 Figure 2) CIFAR-10 학습 중 bits/dim의 학습 추정치와 실제 테스트 값이다. i-ResNet은 편향된 학습 추정치가 계속 내려가는 동안 실제 테스트 값이 크게 오르내리고, Residual Flow는 비편향 학습 추정치와 실제 테스트 값이 함께 내려간다._

이 절에 쓰인 식의 유도는 [립시츠 상수와 스펙트럼 노름](/posts/math-lipschitz/)에서 다룬다.

## 러시안 룰렛 추정량: 항 개수를 무작위로 뽑아 log det 급수를 비편향으로 자르기

확률적 경사하강으로 최대우도를 수행하려면 기울기의 비편향 추정량이면 충분하고, 로그 밀도 $\log p_\theta(x)$의 비편향 추정량이 있으면 기울기의 비편향 추정량도 곧바로 따라온다. 따라서 필요한 것은 식 (3)의 무한 급수를 유한 시간에 계산하면서 기댓값은 정확히 유지하는 추정량이다.

논문은 Kahn(1955)의 무작위 절단 아이디어를 동전 던지기로 설명한다. 급수 $\sum_k \Delta_k$의 첫 항 $\Delta_1$은 항상 계산한다. 그다음 $b \sim \mathrm{Bernoulli}(q)$를 뽑아 $b=1$이면 멈추고, $b=0$이면 나머지 항을 모두 계산하되 $1/(1-q)$로 가중한다.

$$
\Delta_1 + \mathbb{E}\left[\left(\frac{\sum_{k=2}^{\infty}\Delta_k}{1-q}\right)\mathbb{1}_{b=0} + (0)\,\mathbb{1}_{b=1}\right] = \Delta_1 + \frac{\sum_{k=2}^{\infty}\Delta_k}{1-q}(1-q) = \sum_{k=1}^{\infty}\Delta_k \tag{4}
$$

나머지를 계산할 확률 $1-q$와 가중치 $1/(1-q)$가 상쇄되므로 기댓값은 원래 급수와 같다. 이 과정을 한 번만 적용하면 추정량이 유한 시간에 끝날 확률은 $q$다. 남은 항에 같은 과정을 계속 적용하면 확률 1로 유한 시간에 끝난다. 계산할 항의 개수 $n$을 분포 $p(N)$에서 직접 뽑으면 러시안 룰렛 추정량이 된다.

$$
\sum_{k=1}^{\infty}\Delta_k = \mathbb{E}_{n\sim p(N)}\left[\sum_{k=1}^{n}\frac{\Delta_k}{\mathbb{P}(N\ge k)}\right] \tag{5}
$$

식 (5)의 괄호 안을 지시함수로 풀어쓰면 가중치의 역할이 드러난다.

$$
\sum_{k=1}^{n}\frac{\Delta_k}{\mathbb{P}(N\ge k)} = \sum_{k=1}^{\infty}\mathbb{1}_{n\ge k}\,\frac{\Delta_k}{\mathbb{P}(N\ge k)}
$$

기댓값과 무한합의 순서를 바꿀 수 있다면 $\mathbb{E}[\mathbb{1}_{n\ge k}] = \mathbb{P}(N\ge k)$가 분모와 상쇄되어 $\sum_k \Delta_k$가 남는다. $k$번째 항은 확률 $\mathbb{P}(N\ge k)$로만 합에 들어가므로, 그 확률의 역수로 가중해 기대 기여를 $\Delta_k$로 맞추는 것이다. 이 전개에서 다음 두 성질을 바로 읽을 수 있다.

- 모든 $k$에서 $\mathbb{P}(N\ge k) > 0$이어야 한다. 어떤 $K$ 이후 이 확률이 0이면 그 뒤의 항은 어떤 표본에도 들어가지 않는다.
- $N$이 항상 $K$인 점질량 분포면 $k \le K$에서 가중치가 모두 1이 되어 추정량은 $\sum_{k=1}^{K}\Delta_k$가 된다. 이것이 i-ResNet의 고정 절단이다. 고정 절단은 첫 번째 성질을 어긴 특수한 경우이고, 버려진 꼬리 $\sum_{k>K}\Delta_k$가 곧 기댓값의 편향이다.

순서를 바꾸려면 $\Delta_k$나 $p(N)$, 혹은 둘 다에 가정이 필요하다. 논문은 위 설명이 직관적 안내일 뿐 엄밀한 유도가 아니라고 밝히고, 결과를 정리로 정식화한다.

**정리 1 (비편향 로그 밀도 추정량).** $f(x) = x + g(x)$이고 $\mathrm{Lip}(g) < 1$이며, $N$이 양의 정수 전체에 지지(support)를 갖는 확률변수라고 하자. 그러면 다음이 성립한다.

$$
\log p(x) = \log p(f(x)) + \mathbb{E}_{n,v}\left[\sum_{k=1}^{n}\frac{(-1)^{k+1}}{k}\frac{v^T[J_g(x)^k]v}{\mathbb{P}(N\ge k)}\right] \tag{6}
$$

여기서 $n \sim p(N)$, $v \sim \mathcal{N}(0, I)$이고 $v \in \mathbb{R}^d$다.

식 (6)에는 무작위성이 두 군데 있다. $n$은 급수를 자르는 러시안 룰렛이고, $v$는 대각합을 이차형식으로 바꾸는 Skilling-Hutchinson 추정이다. $v$의 공분산이 $I$라는 정의를 쓰면 $\mathbb{E}_v[v^TAv] = \operatorname{tr}(A\,\mathbb{E}[vv^T]) = \operatorname{tr}(A)$이므로, $v^T J_g^k v$가 $\operatorname{tr}(J_g^k)$를 비편향으로 대신한다. 정리의 가정은 두 가지 역할을 한다. $\mathrm{Lip}(g) < 1$은 가역성과 급수의 빠른 수렴을 보장하고, $N$의 지지 조건은 위 전개에서 본 것처럼 모든 항이 표본에 들어갈 수 있게 한다.

선행 연구들(McLeish, 2011; Rhee and Glynn, 2015; Han et al., 2018)은 무작위 절단을 일반적인 무한 급수에 적용하기 위해 $p(N)$에 가정을 두었다. 논문은 정리 1·2의 급수가 충분히 빨리 수렴하므로 $p(N)$의 지지만 요구하는 다른 가정 집합을 쓸 수 있었다고 설명한다. 이 가정은 Bouchard-Côté(2018)를 따랐고, 증명은 논문 부록 B에 있다.

논문은 급수가 빠르게 수렴하면 러시안 룰렛 추정량의 분산이 작다는 선행 결과를 인용하고, 실제로 분산 감소를 위해 $p(N)$을 튜닝할 필요가 없었다고 보고한다. 실험에서는 앞의 두 항을 항상 계산하고, 나머지 항에만 $p(N) = \mathrm{Geom}(0.5)$에서 뽑은 표본 하나로 비편향 추정을 적용했다. 이때 기대 계산량은 4항으로, i-ResNet의 편향 추정량이 쓴 5~10항보다 적다. 식 (6)을 통해 역전파하면 비편향 기울기를 얻으므로, 편향 추정량으로는 학습이 실패하는 표현력 큰 네트워크도 학습할 수 있다. 그 대가로 로그 밀도 표본마다 급수 항 개수가 무작위로 정해지므로 계산량과 메모리가 표본마다 달라진다.

식 (6)의 각 항은 $v$에 $J_g$를 $k$번 곱한 결과와 $v$의 내적이다. 따라서 행벡터 $w^T \leftarrow w^T J_g(x)$를 반복하면서 항을 누적할 수 있다. 같은 정의를 계산 순서로 풀어쓰면 다음과 같다.

```text
# 한 잔차 블록에서 식 (6)의 log det 항을 표본 하나로 추정
# x ∈ R^d, v ~ N(0, I_d), n ~ p(N), tail(k) = P(N ≥ k)
w ← v
s ← 0
for k = 1 .. n:
    w^T ← w^T J_g(x)                         # w^T = v^T J_g(x)^k
    s ← s + (-1)^(k+1) / k · (w^T v) / tail(k)
return s                                     # 식 (2) log det 항의 비편향 추정
```

이 루프에서 짚을 점은 세 가지다.

- `tail(k)`는 $n$을 뽑은 바로 그 분포의 꼬리확률이어야 한다. 앞의 몇 항을 고정 계산하는 변형에서도 각 항을 그 항이 합에 포함될 확률로 나눠야 기댓값이 유지된다.
- 식 (6)은 한 표본 안의 모든 $k$항에 같은 $v$를 쓴다. 위 반복이 직전 항의 $w^T$를 그대로 이어 곱할 수 있는 것도 이 구조 덕분이다.
- 이 루프를 자동미분으로 그대로 역전파하면 $n$개 항의 계산 그래프가 모두 메모리에 남는다.

## log det 기울기를 Neumann 급수로 옮겨 O(n·m) 메모리를 끊기

러시안 룰렛에서 큰 $n$이 뽑히면 메모리가 부족해져 학습이 예기치 않게 멈출 수 있다. 식 (6)을 θ에 대해 그대로 미분하면(논문 식 (7)) $\partial/\partial\theta$가 $n$개 항 각각의 $v^T J_g(x,\theta)^k v$에 걸린다. 그래서 모든 항을 메모리에 저장해야 하고, 네트워크 전체의 잔차 블록이 $m$개면 메모리 비용은 $O(n\cdot m)$이 된다. 논문은 이 비용을 줄이는 두 기법을 제안한다.

첫째 기법은 기울기를 Neumann 급수에서 유도한 별도의 거듭제곱 급수로 표현하고(유도는 부록 C), 여기에 러시안 룰렛과 대각합 추정을 적용한다.

**정리 2 (비편향 log-determinant 기울기 추정량).** $\mathrm{Lip}(g) < 1$이고 $N$이 양의 정수 전체에 지지를 갖는 확률변수라고 하자. 그러면 다음이 성립한다.

$$
\frac{\partial}{\partial\theta}\log\det\left(I + J_g(x,\theta)\right) = \mathbb{E}_{n,v}\left[\left(\sum_{k=0}^{n}\frac{(-1)^k}{\mathbb{P}(N\ge k)}v^TJ(x,\theta)^k\right)\frac{\partial(J_g(x,\theta))}{\partial\theta}v\right] \tag{8}
$$

여기서 $n\sim p(N)$, $v\sim\mathcal{N}(0,I)$다. 원문은 괄호 안 거듭제곱의 행렬을 첨자 $g$ 없이 $J(x,\theta)$로 적었고, 이 글의 식과 의사코드도 그 표기를 따른다.

식 (6)과 달리 괄호 안의 거듭제곱 급수는 θ로 미분하지 않는 계수 행벡터 역할만 하고, θ에 대한 미분은 $\partial J_g/\partial\theta$ 한 번에만 걸린다. 따라서 $n$개 항의 계산 그래프를 보관할 필요가 없어 메모리 요구량이 $n$배 줄어든다. 비편향 추정량과 함께 쓰면 $p(N)$에서 몇 개의 항을 뽑든 메모리가 일정하다는 점이 특히 유용하다. 식 (6)과 비교하면 계수가 $\frac{(-1)^{k+1}}{k}$ 대신 $(-1)^k$이고, 합이 $k=0$에서 시작한다. $N$은 양의 정수에만 값을 가지므로 $\mathbb{P}(N\ge 0)=1$이고, $k=0$ 항은 $v^T$ 자체다.

식 (8)의 대괄호 안을 계산 순서로 풀어쓰면, 계수 벡터 $a$를 θ와 분리해 두고 이중선형식 하나만 미분하면 된다. $a$와 $v$를 상수로 두면 $\partial(a^TJ_gv)/\partial\theta = a^T(\partial J_g/\partial\theta)v$이기 때문이다.

```text
# 식 (8)의 기울기를 표본 하나로 추정
a^T  ← Σ_{k=0}^{n} (-1)^k / P(N ≥ k) · v^T J(x, θ)^k    # θ에 대해 미분하지 않는 계수
grad ← ∂/∂θ [ a^T J_g(x, θ) v ]                        # a, v는 상수로 취급
```

둘째 기법인 backward-in-forward는 log det 항이 스칼라라는 점을 이용한다.

$$
\frac{\partial\mathcal{L}}{\partial\theta} = \underbrace{\frac{\partial\mathcal{L}}{\partial\log\det(I+J_g(x,\theta))}}_{\text{scalar}}\;\underbrace{\frac{\partial\log\det(I+J_g(x,\theta))}{\partial\theta}}_{\text{vector}} \tag{9}
$$

둘째 인자는 목적함수 $\mathcal{L}$과 무관하게 블록 하나만으로 계산할 수 있다. 그래서 각 잔차 블록에서 순전파와 함께 $\partial\log\det(I+J_g)/\partial\theta$를 계산하고, 그 블록의 계산 그래프를 해제한다. 나중에 본 역전파에서 스칼라 $\partial\mathcal{L}/\partial\log\det(I+J_g)$만 곱하면 된다. 논문은 이 방식이 무시할 만한 오버헤드로 메모리를 다시 $m$배 줄여 $O(1)$로 만든다고 보고한다.

두 기법이 없애는 것은 log det 항을 거치는 역전파 비용뿐이다. $\log p(f(x))$에서 오는 경로별(path-wise) 미분에는 여전히 잔차 네트워크를 한 번 평가하는 만큼의 메모리가 필요하다. 논문이 측정한 미니배치당 메모리는 다음과 같다.

| 설정 | naive 역전파 | Neumann 급수 | backward-in-forward | 두 기법 결합 |
|---|---|---|---|---|
| MNIST | 192.1 | 31.2 | 19.8 | 13.6 |
| CIFAR10-small | 66.4 | 11.3 | 7.4 | 5.9 |
| CIFAR10-large | 263.5 | 40.8 | 26.1 | 18.0 |

_원문 Figure 3의 막대 값(GB). 64개 표본 미니배치에서 급수 항을 n=10개 계산할 때의 메모리이며, CIFAR10-small은 잔차 블록 앞에서 바로 다운샘플링하는 설정이다._

naive 역전파는 MNIST에서 192.1GB, CIFAR10-large에서 263.5GB를 쓰지만, 두 기법을 함께 쓰면 각각 13.6GB와 18.0GB로 줄어든다. 논문은 naive 역전파의 메모리 사용량이 매우 커서 이 방식으로는 큰 네트워크를 다룰 수 없었을 것이라고 설명한다.

## ELU의 이계도함수 소실과 비단조 활성화 LipSwish

로그 밀도는 야코비안 $J_g$를 통해 1계 도함수에 의존하므로, 학습 기울기는 2계 도함수에 의존한다. 그래서 립시츠 제약을 받는 활성화 함수에서는 포화(saturation)와 비슷한 도함수 포화(derivative saturation) 문제가 생길 수 있다. i-ResNet이 쓴 ELU는 $\mathrm{ELU}'(z)=1$일 때 립시츠 상수가 가장 크다. 그런데 이 조건이 성립하는 넓은 영역에서 2계 도함수가 정확히 0이다. 큰 립시츠 상수와 사라지지 않는 기울기 사이에 트레이드오프가 생긴다.

논문은 활성화 함수 $\varphi(z)$에 두 가지 성질을 요구한다.

1. 모든 $z$에서 1계 도함수가 $|\varphi'(z)| \le 1$로 유계일 것
2. $|\varphi'(z)|$가 1에 가까운 영역에서 2계 도함수가 점근적으로 사라지지 않을 것

많은 활성화 함수가 조건 1은 만족하지만 조건 2는 대부분 만족하지 않는다. softplus와 ELU는 단위 립시츠 영역에서 포화하면서 2계 도함수가 0으로 가고, 이것이 학습 중 기울기 소실로 이어질 수 있다. 논문은 조건 2를 만족하는 활성화 함수로 Swish처럼 매끄럽고 비단조인 함수를 든다. 다만 논문은 Swish 도함수의 최댓값을 $\max_z|\frac{d}{dz}\mathrm{Swish}(z)| \lesssim 1.1$로 적고, 이 때문에 기본 Swish는 조건 1을 만족하지 않는다고 설명한다. 그래서 1.1로 나눈다.

$$
\mathrm{LipSwish}(z) := \mathrm{Swish}(z)/1.1 = z\cdot\sigma(\beta z)/1.1 \tag{10}
$$

$\sigma$는 시그모이드 함수다. 논문은 이 스케일링으로 모든 β에서 $\max_z|\frac{d}{dz}\mathrm{LipSwish}(z)| \le 1$이 된다고 밝힌다. 상수 하나로 모든 β를 처리할 수 있는 이유는 식 (10)의 분자를 $z$로 미분하고 $u = \beta z$로 치환하면 드러난다.

$$
\frac{d}{dz}\,z\,\sigma(\beta z) = \sigma(\beta z) + \beta z\,\sigma'(\beta z) = \sigma(u) + u\,\sigma'(u)
$$

β > 0이면 $z$가 실수 전체를 지날 때 $u$도 실수 전체를 지난다. 따라서 도함수의 최댓값은 β와 무관한 하나의 상수다. 실험에서는 β를 softplus에 통과시켜 항상 양수가 되도록 파라미터화한다. 논문은 LipSwish가 비단조성 덕분에 립시츠 상수가 최대인 영역에서도 포화하지 않는다고 설명한다.

![Softplus, ELU, LipSwish 각각의 1계 도함수와 2계 도함수 그래프](/assets/img/posts/residual-flows-for-invertible-generative-modelin/figure4.png){: w="800" }
_그림 2. (원문 Figure 4) 흔한 매끄러운 립시츠 활성화 함수는 대개 φ′이 최대인 곳에서 φ″이 사라진다. LipSwish는 φ′이 1에 가까운 영역에서도 φ″이 사라지지 않는다._

## 다운샘플링 제거와 립시츠 상한 0.98로 얻은 bits/dim

아키텍처는 i-ResNet과 비슷하지만, 픽셀 수준에서 바로 적용하던 가역 다운샘플링(immediate invertible downsampling)을 뺐다. 그러면 매 층의 공간 차원이 커져 메모리 요구량이 크게 늘지만(원문 Figure 3, 앞 절의 메모리 표), 전체 성능은 좋아진다. 가중치 행렬마다 거는 립시츠 상한도 0.98로 높였다. i-ResNet은 편향 추정량의 오차를 줄이려고 이 상한을 0.90으로 두었으므로, 비편향 추정량이 이 제약을 풀어 준 것으로 해석할 수 있다. 아키텍처의 자세한 설명은 논문 부록 E에 있다.

학습은 표준 배치 크기 64로 진행했고, MNIST와 CIFAR-10에서 약 300~350 에폭에 수렴했다. 대부분의 설정은 GPU 한 장에 올라가지만, 학습 속도를 위해 GPU 4장을 썼다. CelebA-HQ에서는 비교 대상이 된 Glow가 GPU 40장에 GPU당 배치 1을 쓴 반면, Residual Flow는 GPU 4장에 GPU당 배치 3으로 학습했다. 논문은 이 차이를 더 작은 모델과 메모리 효율적인 역전파 덕분으로 설명한다.

평가할 때는 식 (3)의 급수에서 20항을 직접 계산하고, 나머지 항을 식 (6)의 비편향 추정량으로 추정했다. 논문은 이렇게 하면 테스트 bits/dim 추정치의 표준편차가 무시할 수준으로 줄어든다고 보고한다. Table 1의 지표는 데이터 차원당 비트 수(bits/dim)이고, 하이브리드 실험 표(Table 4·5)가 같은 지표를 BPD↓로 표기하듯 낮을수록 좋다.

| 모델 | MNIST | CIFAR-10 | ImageNet 32 | ImageNet 64 | CelebA-HQ 256 |
|---|---|---|---|---|---|
| Real NVP (Dinh et al., 2017) | 1.06 | 3.49 | 4.28 | 3.98 | — |
| Glow (Kingma and Dhariwal, 2018) | 1.05 | 3.35 | 4.09 | 3.81 | 1.03 |
| FFJORD (Grathwohl et al., 2019) | 0.99 | 3.40 | — | — | — |
| Flow++ (Ho et al., 2019) | — | 3.29 (3.09) | — (3.86) | — (3.69) | — |
| i-ResNet (Behrmann et al., 2019) | 1.05 | 3.45 | — | — | — |
| Residual Flow | 0.970 | 3.280 | 4.010 | 3.757 | 0.992 |

_원문 Table 1. 밀도 추정 결과(bits/dim). 괄호 안은 variational dequantization을 쓴 모델의 값이며, 논문은 이 값을 비교 대상에서 제외한다._

괄호 밖 수치만 보면 Residual Flow는 다섯 열 모두에서 가장 낮다. CIFAR-10에서는 [Flow++](/posts/flow-improving-flow-based-generative-models-with/)의 3.29와 Residual Flow의 3.280이 매우 가깝다. 괄호 안의 variational dequantization 수치(CIFAR-10 3.09, ImageNet 32 3.86, ImageNet 64 3.69)는 Residual Flow보다 낮다. 따라서 흐름 기반 모델 중 최고 성능이라는 주장은 variational dequantization을 쓴 모델을 제외한 비교에서 성립한다.

립시츠 조건은 임의의 p-노름과 혼합 행렬 노름(induced mixed norm)으로 일반화할 수 있다. 노름 차수를 모델과 함께 학습하면 CIFAR-10에서 스펙트럼 정규화보다 0.003 bits/dim 좋아졌다. 논문은 $p=\infty$ 같은 노름이 저차원 데이터에 더 적합한 제약이었다고 보고하며, 일반화 방법과 2차원 문제·이미지 데이터 실험을 부록 D에서 다룬다.

## i-ResNet + ELU에서 LipSwish까지 한 요소씩 바꾼 ablation

| 학습 설정 | MNIST | CIFAR-10† | CIFAR-10 |
|---|---|---|---|
| i-ResNet + ELU | 1.05 | 3.45 | 3.66∼4.78 |
| Residual Flow + ELU | 1.00 | 3.40 | 3.32 |
| Residual Flow + LipSwish | 0.97 | 3.39 | 3.28 |

_원문 Table 3. Ablation 결과(bits/dim). †는 잔차 블록 앞에서 바로 다운샘플링하는 설정이다._

논문은 Table 3을 비편향 추정량과 LipSwish에 대한 ablation으로 제시한다. 행 이름으로 보면 첫 행에서 둘째 행으로 가며 i-ResNet의 편향 추정이 Residual Flow의 비편향 추정으로 바뀌고, 둘째 행에서 셋째 행으로 가며 활성화 함수가 ELU에서 LipSwish로 바뀐다. 립시츠 상한처럼 행 사이에 달라질 수 있는 나머지 설정은 원문 5.3절에서 따로 밝히지 않는다.

비편향 추정량으로 바꾸면 MNIST에서 1.05에서 1.00으로, 다운샘플링을 쓴 CIFAR-10†에서 3.45에서 3.40으로 bits/dim이 낮아진다. 논문은 립시츠 상수와 편향이 비교적 낮은 설정에서도 비편향 추정량이 상당한 개선을 낸다고 서술한다.

더 큰 i-ResNet 모델을 CIFAR-10에 학습하면 편향 추정량이 실제 우도 목적을 사실상 무시한다. 학습 중 편향 추정치는 50 에폭까지 0.8 bits/dim 아래로 내려갔지만, 실제 bits/dim은 3.66 위에서 크게 진동했고 수렴하지 않는 것으로 보였다. 표의 CIFAR-10 열에서 i-ResNet 칸이 단일 값이 아닌 3.66∼4.78 범위로 적힌 것은 이 진동에 대응하는 것으로 읽힌다.

ELU를 LipSwish로 바꾸면 CIFAR-10에서 3.32에서 3.28로, MNIST에서 1.00에서 0.97로 bits/dim이 낮아진다. CIFAR-10†에서는 3.40에서 3.39로 차이가 작다. 논문은 CIFAR-10 학습 곡선(원문 Figure 8)을 근거로 LipSwish가 softplus나 ELU보다 훨씬 빨리 수렴하고 최종 성능도 좋으며, 그 차이가 립시츠 상수가 높은 설정에서 특히 크다고 보고한다. 원문 Figure 8에서 LipSwish 곡선은 0~300 에폭 구간 내내 softplus·ELU 곡선보다 아래에 있다.

## FID 46.37과 온도 조절 샘플링이 성립하지 않는 이유

| 모델 | CIFAR-10 FID |
|---|---|
| PixelCNN* | 65.93 |
| PixelIQN* | 49.46 |
| i-ResNet | 65.01 |
| Glow | 46.90 |
| Residual Flow | 46.37 |
| DCGAN* | 37.11 |
| WGAN-GP* | 36.40 |

_원문 Table 2. FID가 낮을수록 샘플 품질이 좋다. *는 Ostrovski et al.(2018)에서 가져온 값이다._

Residual Flow의 FID는 i-ResNet(65.01)과 PixelCNN(65.93)보다 크게 낮다. 논문이 층 수가 두 배라고 밝힌 공식 Glow 모델의 46.90보다도 약간 낮은 46.37이다. GAN 계열인 DCGAN(37.11)과 WGAN-GP(36.40)는 여전히 더 낮다.

![5비트 64×64 CelebA 실제 이미지와 Residual Flow 무작위 샘플](/assets/img/posts/residual-flows-for-invertible-generative-modelin/figure5.jpg){: w="800" }
_그림 3. (원문 Figure 5) 5비트 64×64 CelebA의 실제 이미지(왼쪽)와 이 데이터로 학습한 모델의 무작위 샘플(오른쪽)이다. 논문은 무작위 배치 5개 중 시각적으로 가장 좋은 샘플을 골랐다고 밝힌다._

![CIFAR-10 실제 데이터와 Residual Flow, PixelCNN, variational dequantization Flow++ 샘플 비교](/assets/img/posts/residual-flows-for-invertible-generative-modelin/figure6.jpg){: w="800" }
_그림 4. (원문 Figure 6) CIFAR-10 샘플 비교다. PixelCNN과 Flow++ 샘플은 Ho et al.(2019)에서 가져왔다. 논문은 Residual Flow의 우도가 두 모델보다 나쁜데도 샘플이 전역적으로 더 일관적이라고 설명한다._

논문은 시각적 품질과 로그 가능도가 서로를 반드시 대변하지 않는다는 점(Theis et al., 2015)을 인정하면서, 잔차 블록이 coupling 블록이나 자기회귀 구조보다 생성모델로서 더 나은 귀납 편향을 가질 수 있다는 견해를 밝힌다. 이 견해는 실험으로 검증한 결론이 아니라 저자들의 믿음(we believe)으로 제시된다.

Glow(Kingma and Dhariwal, 2018)는 $T<1$인 $[p(x)]^{T^2}$에서 샘플링하는 온도 조절(temperature annealing)로 분포의 최빈값(mode) 가까이에서 샘플을 얻어 아티팩트를 줄이고 더 매끄러운 이미지를 만들었다. 이 방식은 실제로는 샘플링 시 $p(z)$의 엔트로피를 줄여서 구현한다. 논문에 따르면 이것이 온도 조절과 같아지는 것은 로그 밀도 변화량이 샘플 자체에 의존하지 않을 때뿐이고, 직관적으로 이 가정은 $p(x)$와 $p(z)$의 최빈값이 같다는 뜻이다. 식 (2)에서 로그 밀도 변화량은 log det 항이며, Residual Flows에서는 식 (3)처럼 이 항이 $J_g(x)$를 통해 일반적으로 $x$에 따라 달라진다. 논문은 이 가정이 Residual Flows를 포함한 일반적인 흐름 모델에서 깨지므로 같은 기법으로 온도 조절 모델에서 효율적으로 샘플링할 수 없다고 설명한다. CelebA-HQ 256에서 엔트로피만 줄여 샘플링하면 머리카락과 배경이 검게 나오는 샘플이 생기고, 논문은 이를 샘플이 분포의 최빈값으로 수렴하지 않는다는 근거로 든다.

![CelebA-HQ 256에서 T=0.7, 0.8, 0.9, 1.0으로 엔트로피를 줄인 샘플](/assets/img/posts/residual-flows-for-invertible-generative-modelin/figure7.jpg){: w="800" }
_그림 5. (원문 Figure 7) 기저 분포의 엔트로피만 줄인 샘플링은 일반적인 흐름 모델에서 올바른 온도 조절과 같지 않다. 엔트로피를 줄인 샘플에서 검은 머리카락과 배경이 나타난다._

## λ 가중 우도에서 residual 블록과 coupling 블록의 생성·분류 겸용

데이터 $x$와 범주형 레이블 $y$를 함께 모델링하면 최대우도 목적은 $\log p(x,y) = \log p(x) + \log p(y\mid x)$로 나뉜다. $\log p(x)$는 흐름 모델이 맡고, $\log p(y\mid x)$는 흐름 모델이 학습한 특징을 공유하는 분류기가 맡는다. 이런 하이브리드 모델은 준지도 학습이나 분포 밖(out-of-distribution) 탐지 같은 후속 응용에 유용하다(Nalisnick et al., 2019). 정확도가 관심 지표이고 로그 가능도는 학습용 대리 목적일 뿐인 경우가 많으므로, Nalisnick et al.(2019)은 가중 최대우도 목적을 제안했다.

$$
\mathbb{E}_{(x,y)\sim p_{\mathrm{data}}}\left[\lambda\log p(x) + \log p(y\mid x)\right] \tag{11}
$$

$y$는 $x$보다 차원이 훨씬 낮으므로 $\lambda < 1$로 두면 분류 쪽 비중이 커진다. $\lambda = 0$이면 분류만 학습하는 모델이 되어 비교 기준으로 쓸 수 있다.

Nalisnick et al.(2019)은 근사 베이즈 추론을 쓰고 아키텍처도 다르다. 그래서 논문은 residual 블록, coupling 블록(Dinh et al., 2014), coupling 블록에 1×1 합성곱(Kingma and Dhariwal, 2018)을 더한 구성을 직접 비교했다. 밀도 추정 실험과 같은 아키텍처에 분류 가지를 붙였고, 이 가지는 여러 스케일의 최종 출력에서 특징을 받는다. 따라서 중간 블록의 특징도 분류에 쓸 수 있다. Nalisnick et al.은 전체 네트워크의 최종 출력만 분류에 썼다. coupling 블록 구현은 $g(x)$에 같은 아키텍처를 쓰되, ReLU 활성화를 쓰고 립시츠 상수를 제약하지 않는다.

| 데이터셋 | 블록 | λ=0 Acc↑ | λ=1/D BPD↓ | λ=1/D Acc↑ | λ=1 BPD↓ | λ=1 Acc↑ |
|---|---|---|---|---|---|---|
| MNIST | Nalisnick et al. (2019) | 99.33% | 1.26 | 97.78% | − | − |
| MNIST | Coupling | 99.50% | 1.18 | 98.45% | 1.04 | 95.42% |
| MNIST | + 1×1 Conv | 99.56% | 1.15 | 98.93% | 1.03 | 94.22% |
| MNIST | Residual | 99.53% | 1.01 | 99.46% | 0.99 | 98.69% |
| SVHN | Nalisnick et al. (2019) | 95.74% | 2.40 | 94.77% | − | − |
| SVHN | Coupling | 96.27% | 2.73 | 95.15% | 2.21 | 46.22% |
| SVHN | + 1×1 Conv | 96.72% | 2.61 | 95.49% | 2.17 | 46.58% |
| SVHN | Residual | 96.72% | 2.29 | 95.79% | 2.06 | 58.52% |
| CIFAR-10 | Coupling | 89.77% | 4.30 | 87.58% | 3.54 | 67.62% |
| CIFAR-10 | + 1×1 Conv | 90.82% | 4.09 | 87.96% | 3.47 | 67.38% |
| CIFAR-10 | Residual | 91.78% | 3.62 | 90.47% | 3.39 | 70.32% |

_원문 Table 4(MNIST, SVHN)와 Table 5(CIFAR-10)를 같은 열 구성으로 합친 표다._

분류만 학습하는 λ=0에서는 residual이 항상 가장 높지는 않다. MNIST에서는 coupling + 1×1 conv가 99.56%로 residual의 99.53%보다 높고, SVHN에서는 두 구성이 96.72%로 같다. 생성 목적이 들어가면 차이가 커진다. λ=1/D에서 residual 블록은 세 데이터셋 모두에서 BPD가 가장 낮고 정확도도 가장 높다. CIFAR-10을 예로 들면 coupling은 4.30·87.58%, residual은 3.62·90.47%다. λ=1에서는 coupling, + 1×1 conv, residual 세 구성 모두 분류 정확도가 λ=0보다 떨어진다. 그래도 세 데이터셋 모두에서 residual의 BPD가 가장 낮고 정확도가 가장 높으며, SVHN 정확도는 coupling 46.22%, + 1×1 conv 46.58%, residual 58.52%다.

논문은 coupling 블록이 λ=1/D에서는 bits/dim이 매우 높고 λ=1에서는 분류 성능이 낮다는 점을 들어, 유연성이 제한되어 한 번에 한 과제만 잘한다고 해석한다. 반면 MNIST에서는 모든 설정에서 괜찮은 분류기와 강한 밀도 모델을 함께 얻었다고 보고한다. residual 아키텍처는 Nalisnick et al.보다 순수 분류와 하이브리드 모델링 모두에서 수치가 좋지만, 두 쪽은 추론 방식과 아키텍처가 다르다. 블록 종류의 효과는 같은 아키텍처 안에서 비교한 coupling·residual 결과로 읽는 편이 적절하다. 그 비교에서도 coupling 쪽은 ReLU를 쓰고 립시츠 제약이 없으므로, 수치 차이에는 블록 구조와 이 설정 차이가 함께 반영된 것으로 해석할 수 있다.

## 무작위 절단 추정과 메모리 절약 역전파 사이에서 Residual Flows의 위치

무작위 절단(randomized truncation)으로 무한 급수를 추정하는 방식은 Kahn(1955) 이후 여러 분야에서 반복해서 재발견되었다. 확률미분방정식 풀이(McLeish, 2011; Rhee and Glynn, 2012, 2015), 빛의 경로를 추적하는 렌더링(Arvo and Kirk, 1990), 최적화 문제의 극한 거동 추정(Tallec and Ollivier, 2017; Beatson and Adams, 2019)이 그 예다. 대칭 행렬의 스펙트럼 함수를 Chebyshev 다항식으로 추정하는 연구들도 비슷한 양을 다룬다. 차이는 Residual Flows의 거듭제곱 급수에 들어가는 야코비안이 대칭이 아니라는 점이다.

메모리 절약 역전파 연구로는 coupling 기반 가역 잔차 네트워크(Gomez et al., 2017; Chang et al., 2018)와 잔차 네트워크의 연속 시간 대응물([Neural ODE](/posts/neural-ordinary-differential-equations/), Chen et al., 2018)이 있다. 이들은 네트워크 출력에서 오는 경로별 기울기를 다룬다. Residual Flows의 두 기법은 생성모델의 변수 변환 식에 있는 log det 항의 기울기만을 대상으로 한다. 논문은 수렴하는 동역학을 이용해 도함수를 바꾼다는 점에서 이 방법이 recurrent backpropagation과 닮았다고 설명한다.

흐름 모델 계보에서 보면, 대부분의 연구는 가역성과 계산 가능한 log det를 유지하면서 아키텍처의 표현력을 최대화하는 데 집중했다(NICE, Real NVP, Glow). Continuous Normalizing Flows는 변환을 상미분방정식으로 파라미터화한다는 조건에서 야코비안 행렬식 대신 야코비안 대각합을 쓴다. Residual Flows는 야코비안 구조를 제한하지 않는 대신 블록마다 $\mathrm{Lip}(g) < 1$을 요구하고, log det를 확률적으로 추정한다. 정리 1·2의 비편향성은 모두 이 립시츠 조건이 성립할 때의 보장이다. 결론에서 논문은 정확한 log det 계산에 의존하는 기존 방식과 다른 층 구조 제약을 제시했다고 정리하고, 표현력이 크면서 립시츠 제약을 받는 아키텍처의 설계 공간이 아직 탐색되지 않았다고 밝힌다. 본문 실험은 모두 이미지 데이터(MNIST, CIFAR-10, 다운샘플링한 ImageNet, CelebA-HQ, SVHN)에서 이루어졌다. 다른 모달리티에서도 같은 이점이 성립하는지는 이 논문 본문의 실험 범위 밖이다.
