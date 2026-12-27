---
title: "Expected Batch Optimal Transport Plans and Consequences for Flow Matching"
seo_title: "기대 배치 OT 논문 리뷰: 미니배치 최적 수송과 흐름 매칭"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/expected-batch-optimal-transport-plans-and-conse/
categories:
  - AI
  - Paper Review
tags: [paper-review, optimal-transport, flow-matching, minibatch-ot, generative-models]
description: "반복 미니배치 OT가 만드는 결합을 기대 배치 OT 계획으로 정식화하고, 가우시안→이산 설정에서 비용·계획 수렴 속도와 흐름 매칭 속도장의 정류 가능성을 증명한 뒤, OT 배치 크기와 NFE 사이의 비대칭을 이론과 실험으로 정량화한 논문을 정리한다."
related: [flow-matching, rectified-flow, flow-matching-guide-and-code, exploring-straighter-trajectories-of-flow-matchi]
paper:
  authors: "Samuel Boïté, Julie Delon, Kimia Nadjahi"
  venue: "NeurIPS 2026"
  presentation: "Poster"
  institutions: ["École Normale Supérieure", "Université Paris Cité", "CNRS"]
  arxiv: "https://arxiv.org/abs/2605.12174"
  code: "https://github.com/samuelbx/expected-batch-ot"
---

흐름 매칭(flow matching, FM)에서는 소스 분포와 데이터 분포를 짝짓는 결합(coupling)이 확률 경로와 목표 속도장을 함께 정한다. 대규모 학습에서는 정확한 최적 수송(optimal transport, OT)을 푸는 비용이 지나치게 크므로, 무작위 미니배치마다 OT를 풀어 얻은 짝을 대신 쓰는 경우가 많다. 이 논문은 이 반복 절차가 모집단 수준에서 만드는 결합을 기대 배치 OT 계획 $\bar\pi_k$로 정식화한다. $\bar\pi_k$는 크기 $k$ 배치의 경험적 OT 계획을 평균한 것이다.

논문은 먼저 큰 배치 일관성을 보이고, 가우시안 소스와 이산 타깃의 설정에서 비용 편향의 $O(k^{-1})$ 속도와 계획 수렴 $W_2^2(\bar\pi_k,\pi^\star)=O(k^{-1/2})$의 속도를 증명한다. 같은 설정에서 $\bar\pi_k$가 유도하는 FM 속도장이 소스에서 타깃으로 가는 유일한 흐름을 정의한다는 정류 가능성(rectifiability)도 증명한다. 마지막으로 OT 배치 크기 $k$와 함수 평가 횟수(number of function evaluations, NFE)의 관계를 정량화한다. 두 아톰 모델에서는 NFE를 늘리는 쪽이 $k$를 키우는 쪽보다 적분 오차를 훨씬 빠르게 줄인다는 것을 증명하고, 합성·이미지 실험에서도 $k$의 이득이 주로 낮은 NFE에서 나타나는 같은 방향의 비대칭을 관찰한다.

## 흐름 매칭의 결합 선택과 미니배치 OT에 남아 있던 질문

$\mu,\nu\in\mathcal{P}_2(\mathbb{R}^d)$와 결합 집합 $\Pi(\mu,\nu)$에 대해 이차 비용 OT 문제는 다음과 같다.

$$
W_2^2(\mu,\nu)=\inf_{\pi\in\Pi(\mu,\nu)}\int_{\mathbb{R}^d\times\mathbb{R}^d}\|x-y\|^2\,\mathrm{d}\pi(x,y) \tag{1}
$$

최소화자 $\pi^\star$를 OT 계획이라 한다. $\mu$가 절대연속이면 $\pi^\star$는 유일하고, OT 사상 $T^\star$에 대해 $\pi^\star=(\mathrm{id},T^\star)_\sharp\mu$로 쓸 수 있다. 두 측도가 각각 $k$개 점 위의 균등 측도이면 식 (1)은 할당 문제가 된다. 곧 $\frac1k\sum_i\|x_i-y_{\sigma(i)}\|^2$을 최소화하는 순열 $\sigma\in\mathfrak{S}_k$를 찾는 문제다. 미니배치 OT는 이 할당 문제를 작은 배치에서 반복해 풀고 그 해를 평균한다. Fatras et al.(2020)은 큰 경험 측도 사이의 OT 문제 하나를 직접 푸는 부담을 피하려고 이 방법을 도입했다.

FM에서는 결합 $\pi$에서 $(X_0,X_1)$을 뽑고, $X_t=(1-t)X_0+tX_1$의 법칙 $\rho^\pi_t$를 확률 경로로 삼는다. 목표 속도장은 $u^\pi_t(x)=\mathbb{E}[X_1-X_0\mid X_t=x]$이다. 이 값은 대개 닫힌 형태가 없으므로, 모델 $v^\theta_t$를 조건부 목표 $X_1-X_0$에 회귀시켜 학습한다($t\sim\mathrm{Unif}[0,1]$). 추론에서는 학습한 속도로 ODE를 오일러나 룽게-쿠타 방법으로 적분하고, 이때 쓰는 속도 평가 횟수가 NFE다. 따라서 결합을 어떻게 고르느냐에 따라 학습과 추론 사이의 거래 관계가 달라진다.

| 결합 | 얻는 것 | 대가 |
|---|---|---|
| 독립 결합 $\mu\otimes\nu$ | 구현이 단순하다 | 추론 비용이 클 수 있다 |
| OT 계획 $\pi^\star$ | 곧은 경로. $\mu$가 절대연속이면 $u^{\pi^\star}_0=T^\star-\mathrm{id}$이므로 오일러 한 스텝으로 $T^\star$를 복원한다 | 일반적으로 계산할 수 없다 |
| 미니배치 OT | 독립 결합보다 곧은 흐름(Pooladian et al., 2023a; Tong et al., 2024) | 정확한 OT보다 싸지만 배치마다 할당 문제를 풀어야 한다 |

논문은 다음 공백에서 출발한다. 우선 정확한 OT 대비 미니배치 OT의 편향이 수송 비용과 계획 어느 쪽에서도 정밀하게 정량화되지 않았다. 또 결합이 항상 정류 가능하지는 않으므로(Hertrich et al., 2025, Proposition 13(iii)), 미니배치 OT가 유도한 속도장이 잘 정의된(well-posed) 흐름을 주는지도 분명하지 않았다. 마지막으로 최근 벤치마크는 미니배치 OT-FM의 이점이 훨씬 큰 배치에서야 나타날 수 있다고 시사한다(Zhang et al., 2026). 반이산 OT도 FM 성능을 높일 수 있다(Mousavi-Hosseini et al., 2026). 두 전략 모두 학습 비용을 늘리므로, 학습 때 더 큰 수송 배치에 투자할지 샘플링 때 더 큰 추론 예산을 쓸지가 실무 질문으로 남는다.

## 기대 배치 OT 계획: 배치마다 최적 순열을 풀고 짝 하나를 고르는 결합

크기 $k$의 소스 배치 $\mathbf{x}_k=(x_1,\dots,x_k)$와 타깃 배치 $\mathbf{y}_k=(y_1,\dots,y_k)$의 경험 측도를 각각 $\hat\mu_{\mathbf{x}_k}=\frac1k\sum_i\delta_{x_i}$, $\hat\nu_{\mathbf{y}_k}=\frac1k\sum_j\delta_{y_j}$로 둔다. 배치를 $(\mathbf{X}_k,\mathbf{Y}_k)\sim\mu^{\otimes k}\otimes\nu^{\otimes k}$로 무작위로 뽑았을 때는 $\hat\mu_k,\hat\nu_k$로 줄여 쓴다.

할당 문제의 해는 여럿일 수 있다. 그래서 논문은 배치마다 최적 순열 하나 $\hat\sigma_{\mathbf{x}_k,\mathbf{y}_k}$를 돌려주는 가측(measurable) 풀이기를 고정한다. 그 출력 $\hat\pi_{\mathbf{x}_k,\mathbf{y}_k}=\frac1k\sum_i\delta_{(x_i,\,y_{\hat\sigma(i)})}$이 경험적 OT 계획이다. 이런 풀이기는 실제로 존재한다. $\mathfrak{S}_k$에 전순서를 정하고 최소화자 중 가장 작은 순열을 고르면 된다. 각 순열의 비용 $C_\sigma$가 연속이므로 이 선택 규칙은 보렐 가측이다. 이렇게 고정한 풀이기로 정의한 기대 배치 OT 계획 $\bar\pi_k$는 모든 유계 보렐 함수 $g$에 대해 다음을 만족하는 확률 측도다(Definition 3.1).

$$
\int g\,\mathrm{d}\bar\pi_k=\int_{(\mathbb{R}^d)^k\times(\mathbb{R}^d)^k}\Big(\int g\,\mathrm{d}\hat\pi_{\mathbf{x}_k,\mathbf{y}_k}\Big)\,\mathrm{d}(\mu^{\otimes k}\otimes\nu^{\otimes k})(\mathbf{x}_k,\mathbf{y}_k)
$$

안쪽 적분은 한 배치에서 매칭된 $k$개 짝에 대한 $g$의 평균이고, 바깥 적분은 배치 분포에 대한 평균이다. 따라서 $\bar\pi_k$는 다음 절차로 얻는 짝의 법칙이다(부록 A.1.2). 배치를 뽑아 두 경험 측도 사이의 OT를 푼다. 그다음 배치와 독립인 $I\sim\mathrm{Unif}\{1,\dots,k\}$로 짝 하나를 골라 $(X_I,Y_{\hat\sigma(I)})$를 출력한다. 완전 이산 경우 이 구성은 Fatras et al.(2021b)의 평균 미니배치 수송 행렬로 특수화된다. 또 Pooladian et al.(2023a)이 배치 OT-FM에서 쓴 주변화 미니배치 결합 $q^{(k)}$와도 일치한다.

부록 A.1은 세 가지 기본 성질을 보인다.

- **주변분포 보존.** 각 $\hat\pi_{\mathbf{x}_k,\mathbf{y}_k}$의 첫 주변분포는 $\hat\mu_{\mathbf{x}_k}$이고, 이를 배치에 대해 평균하면 $\mu$가 된다. 둘째 주변분포도 같은 논법이 성립하므로 $\bar\pi_k\in\Pi(\mu,\nu)$다.
- **$k=1$은 독립 결합.** $\bar\pi_1=\mu\otimes\nu$다.
- **풀이기 선택의 무관성.** 한쪽 주변분포가 절대연속이면 결과가 풀이기 선택에 의존하지 않는다. 서로 다른 경험 계획을 주는 두 순열 $\sigma,\tau$가 동점이려면 $\sum_i\langle x_i,y_{\sigma(i)}-y_{\tau(i)}\rangle=0$이어야 한다. 이 집합은 $(\mathbb{R}^d)^k$ 안의 비자명한 초평면이라 측도가 0이다. 그래서 최적 경험 계획은 거의 확실히 유일하고, 어떤 풀이기를 쓰든 같은 $\bar\pi_k$가 나온다.

정의를 그대로 옮긴 샘플러는 다음과 같다. 샘플링·할당 풀이·인덱스 추출 함수는 인자로 받고, `sq_norm`은 제곱 유클리드 노름이다.

```python
def sample_expected_batch_ot(sample_mu, sample_nu, k, solve_assignment, random_index):
    xs = sample_mu(k)                                   # 소스 k개
    ys = sample_nu(k)                                   # 타깃 k개
    C = [[sq_norm(x - y) for y in ys] for x in xs]      # k x k, C[i][j] = ||x_i - y_j||^2
    sigma = solve_assignment(C)                         # 고정된 규칙으로 고른 최적 순열 하나
    i = random_index(k)                                 # I ~ Unif{0, ..., k-1}
    return xs[i], ys[sigma[i]]
```

학습 손실로 옮길 때는 정의의 안쪽 적분 형태에서 바로 따르는 성질 하나를 알아 둘 만하다. 안쪽 적분이 $\frac1k\sum_i g(x_i,y_{\hat\sigma(i)})$이므로, 한 배치에서 매칭된 $k$개 짝 전체의 손실 평균은 $\bar\pi_k$ 아래 기대 손실의 불편 추정량이다. 같은 배치의 짝들은 하나의 할당 해를 공유하므로 서로 독립은 아니다. 동점 처리는 가우시안 소스에서는 확률 0의 사건이라 결과를 바꾸지 않는다.

![k에 따른 기대 배치 OT 계획과 엔트로피 정칙화 계획](/assets/img/posts/expected-batch-optimal-transport-plans-and-conse/figure1.png){: w="800" }
_그림 1. N(0,1)에서 대칭 가우시안 두 개의 혼합으로 가는 수송 계획. k=1, 100, 1000으로 갈수록 선으로 그린 OT 계획에 가까워지고, (d)는 ε=0.15의 엔트로피 정칙화 계획이다._

논문은 그림 1을 근거로, 미니배치 전략이 엔트로피 정칙화와 구별되는 형태의 정칙화를 유도한다고 정성적으로 해석한다. 이 효과의 정밀한 특성화는 이후 과제로 남겼다.

이 절에 쓰인 식의 유도는 [Wasserstein 거리와 Sinkhorn 알고리즘](/posts/math-optimal-transport/)에서 다룬다.

## 기대 배치 OT 비용의 단조성과 부호 있는 편향의 1/k 속도

$\bar\pi_k\in\Pi(\mu,\nu)$이므로 그 수송 비용은 $W_2^2(\mu,\nu)$ 이상이다. Proposition 3.2는 이 비용이 배치 OT 비용의 기대값과 같다는 것을 보인다.

$$
\int\|x-y\|^2\,\mathrm{d}\bar\pi_k(x,y)=\mathbb{E}\big[W_2^2(\hat\mu_k,\hat\nu_k)\big]
$$

Definition 3.1은 유계 함수에 대해서만 주어지므로 비유계인 이차 비용에는 바로 쓸 수 없다. 증명은 절단 비용 $g_n=\min(\|x-y\|^2,n)$에 정의를 적용하고 단조 수렴 정리를 양변에 쓴다. 안쪽에서는 $g_n$의 극한이 배치 하나의 최적 할당 비용 $W_2^2(\hat\mu_{\mathbf{x}_k},\hat\nu_{\mathbf{y}_k})$가 된다. 이 등식 덕분에 $\bar\pi_k$의 비용 분석은 경험 Wasserstein 비용의 표본 복잡도 문제로 바뀐다.

Proposition 3.3은 이 기대 비용의 거동을 두 단계로 정리한다.

1. $\mathbb{E}[W_2^2(\hat\mu_k,\hat\nu_k)]$는 $k$에 대해 증가하지 않는다. 어떤 $q>2$에 대해 $\mu,\nu\in\mathcal{P}_q(\mathbb{R}^d)$이면 이 값은 $W_2^2(\mu,\nu)$로 수렴한다.
2. $\mu=\mathcal{N}(0,I_d)$이고 $\nu$의 지지집합이 유한하면 $\mathbb{E}[W_2^2(\hat\mu_k,\hat\nu_k)]-W_2^2(\mu,\nu)=O(k^{-1})$이다.

단조성은 leave-one-out 논법으로 증명한다. 크기 $k+1$ 배치에서 $s$번째 소스와 $s$번째 타깃을 뺀 배치마다 OT 계획 $\pi_{-s}$를 구하고, 이 $k+1$개 계획을 평균한다. 푸시포워드는 선형이므로 평균 계획의 첫 주변분포는 $\frac{1}{k+1}\sum_s\hat\mu_{-s}=\hat\mu_{k+1}$이다. 각 점은 $k+1$개 leave-one-out 측도 중 $k$개에 가중치 $1/k$로 들어가므로 전체 가중치가 $1/(k+1)$이 된다. 따라서 평균 계획은 $\hat\mu_{k+1}$과 $\hat\nu_{k+1}$의 결합이다. 그 비용은 $W_2^2(\hat\mu_{k+1},\hat\nu_{k+1})$ 이상이고, 동시에 leave-one-out OT 비용들의 평균과 같다(식 (8)). 각 leave-one-out 배치는 크기 $k$ 배치와 같은 법칙을 따르므로 기대값을 취하면 단조성이 나온다. 논문은 이 성질을 Pooladian et al.(2023a, Theorem D.8)이 먼저 언급했으나 증명이 불완전했다고 적고, 위 논법으로 증명을 보완한다.

일관성은 삼각 부등식 $W_2(\hat\mu_k,\hat\nu_k)\le W_2(\hat\mu_k,\mu)+W_2(\mu,\nu)+W_2(\hat\nu_k,\nu)$에서 나온다. 이 부등식으로 편향은 $\mathbb{E}[W_2^2(\hat\mu_k,\mu)]$와 $\mathbb{E}[W_2^2(\hat\nu_k,\nu)]$로 묶인다. 두 항은 $q>2$ 차 모멘트 아래에서 0으로 간다(Fournier and Guillin, 2015).

속도 결과의 핵심은 편향에 부호를 남겨 두었다는 데 있다. 대부분의 표본 복잡도 결과는 절대 편차 $\mathbb{E}[\lvert W_2^2(\hat\mu_k,\hat\nu_k)-W_2^2(\mu,\nu)\rvert]$를 다룬다. 기존 결과(Hundrieser et al., 2024; Staudt and Hundrieser, 2025)로도 이 양의 $O(k^{-1/2})$ 속도를 얻을 수 있다. 이 논문은 부호 있는 기대값을 직접 다뤄 $O(k^{-1})$을 얻는다. 반이산 구조 덕분에 완전 이산 경우의 $d$에 대한 지수적 의존(Fournier and Guillin, 2015)도 피한다.

증명은 반이산 OT의 반쌍대(semi-dual) 형태를 쓴다. $\nu=\sum_{j=1}^M q_j\delta_{v_j}$에 대해 다음과 같이 둔다.

$$
\psi_\lambda(x)=\min_{1\le j\le M}\{\|x-v_j\|^2-\lambda_j\},\qquad H(\lambda)=\int\psi_\lambda\,\mathrm{d}\mu+\sum_j q_j\lambda_j
$$

$H_k$는 $H$에서 $\mu$를 $\hat\mu_k$로, $q_j$를 타깃 배치에서 $v_j$가 차지하는 비율 $\hat q_{k,j}$로 바꾼 것이다. 모든 $\lambda_j$에 같은 상수를 더해도 $H$는 변하지 않는다. 그래서 $\mathbf{1}_M$의 직교 보공간 $\Lambda$에서 $W_2^2(\mu,\nu)=\sup_{\lambda\in\Lambda}H(\lambda)$, $W_2^2(\hat\mu_k,\hat\nu_k)=\sup_{\lambda\in\Lambda}H_k(\lambda)$로 쓴다. $H$의 최대화자를 $\lambda^\star$라 하면 $\mathbb{E}[(H_k-H)(\lambda^\star)]=0$이다. 따라서 편향은 경험 최대화자가 $\lambda^\star$에서 벗어나며 얻는 이득의 기대값이 된다.

Lemma A.3은 이 이득을 $o(k^{-1})$ 오차 안에서 결정적 콤팩트 집합 $K$ 위의 $Z_k=\sup_{\lambda\in K}\{H_k(\lambda)-H_k(\lambda^\star)\}$로 줄인다. 경험 질량이 지나치게 작은 사건은 확률이 $Ce^{-ck}$ 이하라서 이 오차에 흡수된다. 이어서 식 (9)가 이득을 두 항으로 나눈다.

$$
H_k(\lambda)-H_k(\lambda^\star)=\underbrace{H(\lambda)-H(\lambda^\star)}_{\le\,-\kappa\|\lambda-\lambda^\star\|_\infty^2\ \text{(식 (10))}}+\underbrace{\int g_\lambda\,\mathrm{d}(P_k-P)}_{\text{국소 경험 과정}} \tag{9}
$$

첫 항은 곡률 항이다. Genans et al.(2025)의 Assumption A 또는 B 아래에서 $\lambda^\star$는 유일하고, $H$는 근방에서 $C^2$이며 헤시안이 $\Lambda$ 위에서 음의 정부호다. 그래서 $\lambda^\star$에서 멀어질수록 이차적으로 손해를 본다. 가우시안 $\mu$는 Assumption B를 만족한다. 둘째 항은 반경 $a$ 공 위의 상한 $S_k(a)$로 다룬다. Lemma A.2에 의해 $\lambda\mapsto\psi_\lambda(x)$는 sup 노름에서 1-립시츠이므로, $g_\lambda$의 함수족은 $\mathbb{R}^M$의 공처럼 덮인다. 그 결과 $\mathbb{E}[S_k(a)]\le Ca/\sqrt{k}$이고, McDiarmid 부등식에 의한 집중도 함께 성립한다(Lemma A.4).

두 항의 상계를 같은 반경 $a$에서 기대값 수준으로 합치면 $1/k$가 어디서 나오는지 보인다. 이득은 대략 $Ca/\sqrt{k}-\kappa a^2$이고, 이를 $a$에 대해 최대화하면 $a=C/(2\kappa\sqrt{k})$에서 값 $C^2/(4\kappa k)$를 얻는다. 고정된 $\lambda^\star$에서의 $O(k^{-1/2})$ 요동은 평균이 0이라 상쇄되고, 최대화자가 움직여 얻는 이득만 남는다. 이 이득이 곡률 때문에 $k^{-1}$ 크기로 묶이는 것이다. 위 계산은 기대값만 대입한 직관이다. 논문은 반경을 $a_\ell=A2^\ell/\sqrt{k}$로 나누는 껍질 벗기기(peeling)와 집중 부등식으로 $\mathbb{E}[Z_k]\le C/k$를 엄밀히 보인다(식 (11)). 논문은 이 속도가 가우시안을 넘어 Genans et al.(2025)의 Assumption A나 B를 만족하는 소스에서도 성립한다고 밝힌다.

## 비용 편향을 계획 거리로 옮길 때 생기는 제곱근 손실

이 절부터 $\mu$는 르베그 측도에 대해 절대연속이라고 가정한다. 따라서 $\pi^\star$는 유일하다. Proposition 3.4는 먼저 $\bar\pi_k$가 $\pi^\star$로 약수렴함을 보인다. 경험 측도는 거의 확실히 $W_2$에서 수렴한다. 따라서 경험 OT 계획 $\hat\pi_k$의 수열은 이차 비용이 유계이고 상대 콤팩트하며, 모든 극한점이 OT 계획이 된다. OT 계획이 유일하므로 $\hat\pi_k\rightharpoonup\pi^\star$가 거의 확실히 성립하고, 지배 수렴 정리로 이를 $\bar\pi_k$로 옮긴다. $\Pi(\mu,\nu)$의 모든 결합은 이차 모멘트가 같으므로 약수렴은 곧 $W_2$ 수렴이다. 정량 결과는 두 방향이다.

$$
W_2^2(\bar\pi_k,\pi^\star)\ \ge\ \tfrac12\Big(\big(\mathbb{E}[W_2^2(\hat\mu_k,\hat\nu_k)]\big)^{1/2}-W_2(\mu,\nu)\Big)^2
$$

$$
W_2^2(\bar\pi_k,\pi^\star)\ \le\ A_\nu\big(\mathbb{E}[W_2^2(\hat\mu_k,\hat\nu_k)]-W_2^2(\mu,\nu)\big)^{1/2}=O(k^{-1/2})\quad(\mu=\mathcal{N}(0,I_d),\ \nu\ \text{유한 지지})
$$

하계는 모든 $k\ge1$에서 성립한다. 변위 사상 $S(x,y)=y-x$는 $\sqrt2$-립시츠이므로 $W_2(S_\sharp\pi,S_\sharp\pi^\star)\le\sqrt2\,W_2(\pi,\pi^\star)$다. 반대쪽에서는 $L^2$ 노름의 역삼각 부등식으로 $W_2(S_\sharp\pi,S_\sharp\pi^\star)$가 두 결합의 변위 제곱평균의 제곱근 차 이상이 된다. 그 차가 곧 $\big(\int\|x-y\|^2\mathrm{d}\pi\big)^{1/2}-W_2(\mu,\nu)$다. 결국 기대 배치 OT 비용이 $W_2^2(\mu,\nu)$보다 많이 크면 $\bar\pi_k$는 반드시 $\pi^\star$에서 멀다.

역방향, 곧 비용이 가까우면 계획도 가깝다는 명제는 일반적으로 성립하지 않는다. Lemma A.6은 $\mathbb{R}^2$에서 반례를 만든다. $\mu_\varepsilon=\mathrm{Unif}([-\varepsilon,\varepsilon]\times[-1,1])$, $\nu=\mathrm{Unif}\{(-1,0),(1,0)\}$이면 OT는 $x_1$의 부호로 보낸다. 반면 $x_2$의 부호로 보내는 결합 $\pi_\varepsilon$은 초과 비용이 정확히 $\varepsilon$인데도 $W_2(\pi_\varepsilon,\pi^\star_\varepsilon)\ge1/\sqrt6$이다. 따라서 모든 쌍에 통하는 함수 $\omega$로 $W_2(\pi,\pi^\star)\le\omega(\text{초과 비용})$을 쓸 수는 없고, 계획 수렴에는 $\mu,\nu$에 대한 추가 가정이 필요하다. 이 반례에서는 $\mu_\varepsilon$의 질량 전체가 결정 경계 $\{x_1=0\}$로부터 $\varepsilon$ 안에 있다. 그래서 아래 식 (17)처럼 경계 근처 질량을 $\varepsilon$에 무관한 상수와 관 두께의 곱으로 묶을 수 없다고 해석할 수 있다.

가우시안→이산 상계의 증명(부록 A.4.3)은 그 추가 가정이 어디에 쓰이는지 보여 준다. 아톰 집합을 $\mathcal{Y}=\{v_1,\dots,v_M\}$라 하고, 서로 다른 두 아톰 사이의 최소 거리를 $\mathrm{sep}(\mathcal{Y})$, 최대 거리를 $\mathrm{diam}(\mathcal{Y})$로 둔다. 반이산 OT의 쌍대 가중치 $\lambda^\star$로 $P^\star_j(x)=\|x-v_j\|^2-\lambda^\star_j$를 정의하면, $T^\star$는 $P^\star_j$가 최소인 라게르 셀(Laguerre cell) $C_j$의 점을 $v_j$로 보낸다.

1. **오분류로 환원.** $(X,Y)\sim\pi$, $Y^\star=T^\star(X)$로 두면 $(X,Y^\star)\sim\pi^\star$이고, $W_2^2(\pi,\pi^\star)\le\mathbb{E}\|Y-Y^\star\|^2\le\mathrm{diam}(\mathcal{Y})^2\,\mathbb{P}(Y\ne Y^\star)$이다(식 (13)). 계획 거리는 소스를 틀린 아톰에 보내는 확률로 통제된다.
2. **초과 비용은 쌍대 여유의 기대값이다.** $\Delta(x,y)=\|x-y\|^2-(\min_m P^\star_m(x)+\lambda^\star(y))\ge0$으로 두면, 두 주변분포가 같으므로 $\mathbb{E}[\Delta(X,Y)]=\mathrm{Exc}(\pi)$다(식 (14)). $\mathrm{Exc}(\pi)$는 $\pi$의 비용에서 $W_2^2(\mu,\nu)$를 뺀 값이다.
3. **경계에서 먼 오분류는 비싸다.** 셀 경계는 초평면 $\{P^\star_j=P^\star_\ell\}$에 들어 있다. $h_{j\ell}=P^\star_\ell-P^\star_j$는 기울기가 $2(v_j-v_\ell)$인 아핀 함수이므로, 모든 경계에서 $\delta$보다 먼 점을 틀린 아톰에 보내면 $\Delta\ge2\,\mathrm{sep}(\mathcal{Y})\,\delta$다(식 (15)). 따라서 $\mathbb{P}(X\notin\Sigma^\star_\delta,\,Y\ne Y^\star)\le\mathrm{Exc}(\pi)/(2\,\mathrm{sep}(\mathcal{Y})\delta)$다(식 (16)). 여기서 $\Sigma^\star_\delta$는 경계의 $\delta$-근방이다.
4. **경계 근처 질량은 작다.** 표준 가우시안을 단위 법선에 사영하면 $\mathcal{N}(0,1)$이고 밀도가 $(2\pi)^{-1/2}$ 이하다. 따라서 초평면 하나의 $\delta$-관 질량은 $\sqrt{2/\pi}\,\delta$ 이하다. 초평면 최대 $M(M-1)/2$개에 합집합 상계를 쓰면 $\mathbb{P}(X\in\Sigma^\star_\delta)\le\alpha\delta$, $\alpha=\frac{M(M-1)}{2}\sqrt{2/\pi}$다(식 (17)).
5. **관 두께 최적화.** $\mathbb{P}(Y\ne Y^\star)\le\alpha\delta+\mathrm{Exc}(\pi)/(2\,\mathrm{sep}(\mathcal{Y})\delta)$를 $\delta$에 대해 최소화하면 $2\sqrt{\alpha/(2\,\mathrm{sep}(\mathcal{Y}))}\,\mathrm{Exc}(\pi)^{1/2}$를 얻는다(식 (18)).

식 (18)을 식 (13)에 넣으면 상수가 $A_\nu=2\,\mathrm{diam}(\mathcal{Y})^2\sqrt{\alpha/(2\,\mathrm{sep}(\mathcal{Y}))}$, 곧 논문 표기로 $A_\nu=2\,\mathrm{diam}(\mathcal{Y})^2\big(\tfrac{M(M-1)}{2\sqrt{2\pi}\,\mathrm{sep}(\mathcal{Y})}\big)^{1/2}$인 상계가 된다. 여기에 $\pi=\bar\pi_k$로 Proposition 3.2와 3.3을 적용하면 $O(k^{-1/2})$가 나온다. 제곱근은 5단계의 균형에서 생긴다. 경계에서 먼 오분류는 초과 비용으로 값을 치르지만, 경계 근처 두께 $\delta$의 띠 안에서는 오분류가 거의 공짜다. 대신 그 띠의 질량이 $\delta$에 비례하므로, 최적 $\delta$가 $\mathrm{Exc}^{1/2}$ 규모로 정해지면서 비용의 $k^{-1}$이 계획의 $k^{-1/2}$로 바뀐다.

1차원에서는 속도가 다르다. 한쪽 분위수 함수가 $L$-립시츠이면 $W_2^2(\bar\pi_k,\pi^\star)\le L^2/(3(k+1))$이다(Lemma A.7). 1차원 배치 OT는 순서통계량끼리 짝짓는다. 그래서 같은 무작위 순위에서 두 균등 순서통계량의 제곱 차를 평균하면 $1/(3(k+1))$이 된다. 다만 이 보조정리의 가정은 가우시안→이산 설정을 덮지 않는다. 가우시안의 분위수 함수는 $[0,1]$의 양 끝에서 기울기가 발산하고, 이산 $\nu$의 분위수 함수는 계단 함수라서 어느 쪽도 립시츠가 아니기 때문이다.

![가우시안→이산 설정에서 비용 편향과 계획 거리 상계의 수치 속도](/assets/img/posts/expected-batch-optimal-transport-plans-and-conse/figure2.png){: w="700" }
_그림 2. 왼쪽은 기대 배치 OT 비용 편향이 k^{-1} 기울기를, 오른쪽은 계획 거리의 계산 가능한 상계가 k^{-1/2} 기울기를 따르는지 본다. d는 10과 1000, 아톰 수 M은 5, 10, 50이다._

그림 2의 실험은 $\mu=\mathcal{N}(0,I_d)$와 $[0,1]^d$에서 균등하게 뽑아 고정한 $M$개 아톰을 쓴다. 비용 편향은 $O(k^{-1})$로 줄어 Proposition 3.3을 뒷받침한다. $W_2^2(\bar\pi_k,\pi^\star)$를 직접 추정하려면 $\mathbb{R}^d\times\mathbb{R}^d$ 위에서 이산 OT를 풀어야 하므로 계산·통계 양면에서 어렵다. 그래서 대신 $\mathbb{E}_{(X,Y)\sim\bar\pi_k}\|Y-T^\star(X)\|^2$을 추정한다. $((X,Y),(X,T^\star(X)))$가 $\bar\pi_k$와 $\pi^\star$의 결합이므로 이 값은 계획 거리의 상계이고, 실험에서 $O(k^{-1/2})$로 줄어든다. 논문은 유한 표본 구간의 감소가 점근 구간보다 느리게 보인다고 적는다.

구현에서 참고할 처리가 하나 있다. 논문은 $W_2^2(\mu,\nu)$를 확률적 반이산 풀이기 없이 얻으려고, Hundrieser et al.(2024)의 착안을 따라 $\mu$를 $N_{\mathrm{ref}}=2\times10^6$개 표본의 경험 측도로 이산화한다. 그런 다음 각 아톰의 가중치를 그 아톰이 최근접 이웃인 표본의 비율로 정한다. 이렇게 하면 최근접 이웃 사상이 기준 문제의 OT 사상이 되어 $T^\star$와 참값 비용을 바로 계산할 수 있다. 몬테카를로 반복은 2000회이고 $k$는 $2$부터 $2^{15}$까지다.

## 가우시안→이산 설정에서 사후 평균으로 쓴 속도장과 흐름의 정칙성

이후의 이론은 $\mu=\mathcal{N}(0,I_d)$, $\nu=\sum_{j=1}^M q_j\delta_{v_j}$($q_j>0$, 아톰은 서로 다름)인 설정에서, 결합이 유도하는 정확한 목표 속도장을 다룬다. 학습된 신경망 근사는 이미지 실험에서 따로 본다. Lemma 4.1은 속도장을 사후 평균으로 표현한다.

$$
u^\pi_t(x)=\frac{m^\pi_t(x)-x}{1-t},\qquad m^\pi_t(x)=\mathbb{E}_\pi[X_1\mid X_t=x]=\sum_{j=1}^M v_j\,\mathbb{P}_\pi(X_1=v_j\mid X_t=x) \tag{2}
$$

첫 식은 $X_1-X_0=(X_1-X_t)/(1-t)$라는 대수 관계에 $X_t=x$ 조건부 기대를 취해 얻는다. 사후 확률은 변수 변환과 베이즈 공식으로 구한다. $X_1=v_j$이면 $X_t=x$는 $X_0=(x-tv_j)/(1-t)$와 같기 때문이다. $\pi$의 밀도 $f_\pi$를 르베그 측도와 아톰 위 셈측도의 곱에 대해 잡으면 다음과 같다.

$$
\mathbb{P}_\pi(X_1=v_j\mid X_t=x)=\frac{f_\pi\big(\frac{x-tv_j}{1-t},\,v_j\big)}{\sum_{\ell=1}^M f_\pi\big(\frac{x-tv_\ell}{1-t},\,v_\ell\big)} \tag{3}
$$

속도장은 현재 위치에서 사후 평균을 향하고, 사후 평균은 항상 아톰들의 볼록 껍질 안에 있다. 할당 확률을 $\bar a^\pi_j(x_0)=\mathbb{P}_\pi(X_1=v_j\mid X_0=x_0)$로 두면 $f_\pi(x_0,v_j)=\varphi(x_0)\bar a^\pi_j(x_0)$이다($\varphi$는 표준 가우시안 밀도). 따라서 속도장은 할당 확률로 완전히 정해진다. 독립 결합에서는 $\bar a^\pi_j=q_j$이고 $\varphi\big(\frac{x-tv_j}{1-t}\big)\propto\exp\big(-\frac{\|x-tv_j\|^2}{2(1-t)^2}\big)$이다. 그래서 식 (3)은 로짓이 $-\frac{\|x-tv_j\|^2}{2(1-t)^2}+\log q_j$인 소프트맥스가 되고, $\nu$가 균등이면 논문이 적은 소프트맥스 형태와 같다.

$\bar\pi_k$의 할당 확률은 $\bar a_j$로 줄여 쓰며, 배치 OT의 평균 할당 확률로 계산된다(Lemma B.1). 배치의 $i$번째 소스를 $x$로 바꾸고 나머지 소스와 타깃은 그대로 둔다. 이때 $i$번째 위치가 짝지어지는 아톰을 $\hat Y^{(i)}(x)$라 한다. 그러면 $a^{(i)}_j(x)=\mathbb{P}(\hat Y^{(i)}(x)=v_j)$, $\bar a_j(x)=\frac1k\sum_i a^{(i)}_j(x)$이고, $\bar\pi_k$의 밀도는 $\varphi(x)\bar a_j(x)$다. 사후 가중치는 $x_{t,j}(z)=(z-tv_j)/(1-t)$에서 다음과 같다.

$$
w_j(t,z)=(1-t)^{-d}\,\varphi\big(x_{t,j}(z)\big)\,\bar a_j\big(x_{t,j}(z)\big),\qquad \mathbb{P}(\tilde Y=v_j\mid Z_t=z)=\frac{w_j(t,z)}{\sum_\ell w_\ell(t,z)}
$$

독립 결합의 사후 가중치와 비교하면, 배치 OT는 독립 결합에서 상수 $q_j$였던 인자를 $\bar a_j(x_{t,j}(z))$로 바꾼다. 이는 $z$의 역상 $x_{t,j}(z)$에 놓인 소스가 배치 OT에서 $v_j$에 할당될 확률이다. 공통 인자 $(1-t)^{-d}$는 정규화에서 상쇄된다.

결합이 절대연속 소스에서 왔다는 사실만으로 속도장이 연속이 되지는 않는다. Example B.3은 지지집합이 두 구간으로 나뉜 1차원 소스와 $\nu=\mathrm{Unif}\{-1,1\}$에서, 독립 결합의 속도장이 불연속인 경우를 보인다. Proposition 4.2는 가우시안→이산 설정에서 각 $k$마다 다음을 보인다.

1. **국소 립시츠성.** 콤팩트 $K$ 위에서 $(t,x)\mapsto u^{\bar\pi_k}_t(x)$는 연속이다. 또 임의의 $\tau<1$에 대해 $t\in[0,\tau]$에 균등하게 $x$에 대해 국소 립시츠다.
2. **종착 이전 흐름.** 모든 $x_0$에서 ODE $\dot x=u^{\bar\pi_k}_t(x)$, $x(0)=x_0$은 $[0,1)$에서 유일한 해 $\phi^{\bar\pi_k}_t(x_0)$를 가진다. $x_0\mapsto\phi^{\bar\pi_k}_t(x_0)$는 연속이고 $(\phi^{\bar\pi_k}_t)_\sharp\mu=\rho^{\bar\pi_k}_t$다.
3. **종착 흐름.** 보렐 사상 $\phi^{\bar\pi_k}:\mathbb{R}^d\to\{v_1,\dots,v_M\}$가 $\mu$-거의 모든 곳에서 $\phi^{\bar\pi_k}_t$의 $t\uparrow1$ 극한이고, $(\phi^{\bar\pi_k})_\sharp\mu=\nu$다.

논문은 이를 저자들이 아는 한 FM에서 미니배치 OT 결합에 대한 첫 정류 가능성 결과로 소개한다. 1번의 핵심은 Lemma B.2다. 이 보조정리에 따르면 $\bar a_j$는 전역 립시츠이고 상수는 $(k!)^2\,\mathrm{diam}(\mathcal{Y})/(\mathrm{sep}(\mathcal{Y})\sqrt{2\pi})$이며, 아래로 $\bar a_j\ge q_j^k$로 유계다.

립시츠성의 논법은 다음과 같다. 두 순열 $\sigma,\sigma'$을 고정하면, $i$번째 소스를 $z$에 놓았을 때의 배치 비용 차는 $\frac2k\langle Y_{\sigma'(i)}-Y_{\sigma(i)},z\rangle-U$ 꼴로 $z$에 대해 아핀이다. 여기서 $U=\frac2k\sum_{r\ne i}\langle Y_{\sigma(r)}-Y_{\sigma'(r)},X_r\rangle$는 타깃 배치를 조건으로 하면 평균 0인 가우시안이다. $i$번째 위치의 아톰이 서로 다르면 분산은 $(2\,\mathrm{sep}(\mathcal{Y})/k)^2$ 이상이다. $x$와 $x'$에서 풀이기의 선택이 바뀌려면 $U$가 길이 $\frac2k\mathrm{diam}(\mathcal{Y})\|x-x'\|$ 이하인 구간에 떨어져야 한다. 가우시안 누적분포함수가 $1/\sqrt{2\pi}$-립시츠이므로 그 확률은 $\mathrm{diam}(\mathcal{Y})\|x-x'\|/(\mathrm{sep}(\mathcal{Y})\sqrt{2\pi})$ 이하이고, 순열 쌍 $(k!)^2$개에 합집합 상계를 쓴다. 가우시안 소스의 무작위성이 이산적인 할당 결정을 부드럽게 만드는 셈이다. 하계는 타깃 배치 $k$개가 모두 $v_j$인 사건(확률 $q_j^k$)에서는 할당이 강제된다는 데서 나온다.

이 두 성질로 콤팩트 집합 위에서, $t\in[0,\tau]$인 동안 $w_j$가 양의 상수로 아래로 유계가 된다. 그러면 비율 $w_j/\sum_\ell w_\ell$이 립시츠가 되고, 식 (2)의 분모 $1-t$ 때문에 상수는 $t\to1$에서 커질 수 있다. 그래서 2번은 $[0,\tau]$에서 Pierret et al.(2026b)의 존재·유일성 정리를 적용하고 $\tau$를 임의로 둔다. 3번은 Wan et al.(2025)의 분석을 옮긴다. 아톰 $v_j$ 근처에서는 사후 가중치 비가 $w_i/w_j\le q_{\min}^{-k}\exp\big(-\mathrm{sep}(\mathcal{Y})^2/(8(1-t)^2)\big)$로 묶여 사후 평균이 $v_j$에 지수적으로 붙는다. 그래서 종착 시각 근처에 공 $B(v_j,\delta)$에 들어온 궤적은 $B(v_j,2\delta)$에 갇혀 $v_j$로 수렴한다. 아톰 근방 밖의 $\rho_t$ 질량은 0으로 가므로, 보렐-칸텔리 보조정리로 거의 모든 궤적이 어떤 공에 들어간다.

Proposition 4.2는 $k$를 하나 고정할 때마다 성립하는 결과다. 증명에 쓰인 Lemma B.2의 립시츠 상수에 든 $(k!)^2$과 하계 $q_j^k$는 $k$가 커질수록 급격히 나빠지므로, 이 논법에서 $k$에 균등한 정칙성을 얻지는 못한다. 극한 $\pi^\star=(\mathrm{id},T^\star)_\sharp\mu$에서는 할당 확률이 라게르 셀의 지시함수가 되어 셀 경계에서 끊긴다. 상수가 $k$와 함께 나빠지는 것은 이 극한과 맞물린 현상으로 해석할 수 있다.

## 종착 사상의 셀이 라게르 분할로 다가가는 방식과 그 한계

종착 사상 $\phi^{\bar\pi_k}$는 $\mathbb{R}^d$를 도착 아톰별 영역 $\Gamma_{k,j}=(\phi^{\bar\pi_k})^{-1}(\{v_j\})$로 나눈다. $k$가 커지면 이 영역은 반이산 OT 사상의 라게르 셀 $C^\star_j=(T^\star)^{-1}(\{v_j\})$로 다가간다. Corollary 4.3은 앞의 속도를 종착 사상으로 옮긴다.

1. 수송 비용: $0\le\int\|\phi^{\bar\pi_k}(x)-x\|^2\,\mathrm{d}\mu(x)-W_2^2(\mu,\nu)=O(k^{-1})$
2. FM 셀: $\mu(\{x:\phi^{\bar\pi_k}(x)\ne T^\star(x)\})=O(k^{-1/2})$, 따라서 대칭차 $\mu(\Gamma_{k,j}\triangle C^\star_j)=O(k^{-1/2})$

1번에서 핵심은 흐름의 종착 사상 비용이 결합 $\bar\pi_k$ 자체의 비용을 넘지 않는다는 부등식이다. 코시-슈바르츠 부등식으로 $\|\phi_\tau(x)-x\|^2\le\tau\int_0^\tau\|u_t(\phi_t(x))\|^2\mathrm{d}t$를 얻고 $x$에 대해 적분한다. $u_t(Z_t)=\mathbb{E}[Y-X\mid Z_t]$에 옌센 부등식을 쓰면 $\int\|u_t\|^2\mathrm{d}\rho_t\le\int\|x-y\|^2\mathrm{d}\bar\pi_k$가 되고, $\tau\uparrow1$에서 파투 보조정리를 쓴다(Liu et al., 2023, Theorem D.5의 논법). 2번은 $\pi=\mathrm{Law}(X,\phi^{\bar\pi_k}(X))$에 식 (18)을 적용해 얻는다.

![k에 따라 라게르 분할로 다가가는 종착 사상의 셀](/assets/img/posts/expected-batch-optimal-transport-plans-and-conse/figure3.png){: w="800" }
_그림 3. N(0, I_2)에서 고정된 7개 아톰으로 가는 흐름의 종착 사상이 만드는 셀. k=1(독립 결합), 25, 1000을 반이산 OT의 라게르 분할 (d)와 비교한다._

수렴은 두 측면에서 단조롭지도 균등하지도 않다. 첫째, 결합의 비용은 $k$에 대해 증가하지 않지만(Proposition 3.3) 종착 사상의 비용은 그렇지 않다. Proposition B.4에 따르면 $\mu,\nu$가 1차원 측도들의 곱이면 독립 결합의 FM 흐름이 좌표별 1차원 흐름으로 분리된다. 1차원에서 독립 FM 사상은 OT 사상이므로, 이때 $\phi^{\mu\otimes\nu}$가 곧 OT 사상이다. $\mu=\mathcal{N}(0,I_2)$, $\nu=(\tfrac12\delta_{-1}+\tfrac12\delta_1)\otimes(\tfrac{17}{20}\delta_{-1}+\tfrac{3}{20}\delta_1)$인 수치 반례에서 $k=1$의 종착 사상은 OT 사상이다. 반면 $k=2$의 종착 사상은 그림상 최적이 아니다. 결합 자체의 비용이 높아도 그 결합이 유도한 흐름의 종착 사상은 최적일 수 있다는 뜻이다.

둘째, 셀 수렴은 $\mu$-측도 수렴일 뿐 균등 수렴이 아니다. Pierret et al.(2026a)의 네 점 예에서는 정삼각형 꼭짓점 세 개와 원점에 아톰이 있다. 이때 중앙 셀 $\Gamma_{k,4}$는 모든 유한 $k$에서 무한히 뻗는 반직선 세 개를 포함하지만, 대응하는 라게르 셀 $C^\star_4$는 유계다.

## 두 아톰 모델에서 드러난 NFE와 OT 배치 크기의 비대칭

수치 적분과의 관계를 보기 전에, 경로가 언제 곧아지는지부터 확인한다. 식 (2)에서 사후 확률이 한 아톰 $v$에 몰리면 속도는 $(v-x)/(1-t)$에 가까워진다. 사후 평균이 정확히 상수 $v$인 ODE $\dot x=(v-x)/(1-t)$의 해는 $v$를 향하는 선분이고, 그 위에서 속도는 일정하다. 따라서 오일러 스텝은 이 구간에서 오차를 내지 않는다.

그림 4는 사후 집중도 $\mathbb{E}[\max_i\mathbb{P}(X_1=v_i\mid X_t)]$를 보여 준다. 이 값은 $M=100$개 아톰에서 $k$가 클수록($d=20$), 그리고 $k=1$에서 차원 $d$가 클수록 시간에 따라 더 빨리 1에 다가간다.

![OT 배치 크기와 차원에 따른 사후 집중](/assets/img/posts/expected-batch-optimal-transport-plans-and-conse/figure4.png){: w="700" }
_그림 4. 시간 t에 따른 사후 집중도. 왼쪽은 d=20에서 k를 바꾼 경우, 오른쪽은 k=1에서 d를 바꾼 경우이며, 아톰 100개는 [-1,1]^d에서 균등하게 뽑았다._

$k=1$의 차원 효과는 Bertrand et al.(2025)이 이미 관찰한 현상이고, 이 논문은 Proposition B.5로 이를 정량화한다. 독립 결합에서 $X\sim\mathcal{N}(0,I_d)$와 균등 $\nu$의 $Y$를 쓰면, 모든 $t\in[0,1)$에서 $1-\mathbb{E}[\max_j\mathbb{P}(Y=v_j\mid Z_t)]\le(M-1)\exp\big(-t^2\mathrm{sep}(\mathcal{Y})^2/(8(1-t)^2)\big)$이다. 아톰이 $[-1,1]^d$ 안에 있으면 이 집중이 곧 오일러 한 스텝의 정확도로 이어진다. $h\in[0,1-t]$에 대해 다음이 성립한다.

$$
W_2\big((\mathrm{id}+hu^{\mu\otimes\nu}_t)_\sharp\rho^{\mu\otimes\nu}_t,\ \rho^{\mu\otimes\nu}_{t+h}\big)\le\frac{2h\sqrt{d(M-1)}}{1-t}\exp\Big(-\frac{t^2\,\mathrm{sep}(\mathcal{Y})^2}{16(1-t)^2}\Big)
$$

증명은 먼저 오일러 한 스텝으로 옮긴 점 $\tilde Z_{t,h}=Z_t+hu^{\mu\otimes\nu}_t(Z_t)$와 $Z_{t+h}$를 결합으로 삼아, 왼쪽 $W_2^2$를 $\mathbb{E}\|\tilde Z_{t,h}-Z_{t+h}\|^2$로 상계한다(식 (23)). 식 (2)에 의해 그 차이는 $\tilde Z_{t,h}-Z_{t+h}=\frac{h}{1-t}\big(m^{\mu\otimes\nu}_t(Z_t)-Y\big)$이다. 이 차이의 제곱 기대를 $4d\big(1-\mathbb{E}[\max_j\mathbb{P}(Y=v_j\mid Z_t)]\big)$로 묶고(식 (24)), 첫 부등식을 대입한 뒤 제곱근을 취한다. 그래서 지수 분모의 8이 16으로 바뀐다. 아톰을 $[0,1]^d$에서 균등하게 뽑으면 평균 최소 간격은 대략 $M^{-2/d}$ 규모이므로 $d$가 클수록 커진다. 반면 $k$에 따른 집중 증가는 배치 OT 계획에 닫힌 형태가 없어서 증명하지 못했고, 논문은 이를 이후 과제로 둔다.

적분 오차를 정의하려면 식 (4)의 오일러 반복이 필요하다. 균등 시간 격자 $t_j=j/n$에서 다음과 같이 둔다.

$$
f^\pi_{0,n}=\mathrm{id},\qquad f^\pi_{j+1,n}=\Big(\mathrm{id}+\tfrac1n u^\pi_{t_j}\Big)\circ f^\pi_{j,n},\quad j\in\{0,\dots,n-1\} \tag{4}
$$

최종 사상은 $f^\pi_n=f^\pi_{n,n}$이다. 식 (2)를 넣어 한 스텝을 풀어쓰면 다음과 같다.

$$
x_{j+1}=x_j+\frac1n\cdot\frac{m_{t_j}(x_j)-x_j}{1-t_j}=x_j+\frac{m_{t_j}(x_j)-x_j}{n-j}
$$

$j$번째 스텝은 사후 평균 쪽으로 남은 거리의 $1/(n-j)$만큼 이동하고, 마지막 스텝($j=n-1$)의 출력은 사후 평균 그 자체다. 이 형태는 부록 Lemma B.8의 증명에 쓰인 점화식과 같다. 적분 오차는 같은 결합의 정확한 종착 사상을 기준으로 잰다.

$$
E_{n,k}=\mathbb{E}_{X_0\sim\mu}\big[\|f^{\bar\pi_k}_n(X_0)-\phi^{\bar\pi_k}(X_0)\|\big]
$$

정확한 목표 속도를 오일러로 적분하는 최소 구현은 다음과 같다. `log_abar`에는 $\log\bar a_j$를 넣는다. 독립 결합($k=1$)이면 $\log q_j$로 상수다. $k>1$이면 닫힌 형태가 없어서, 논문은 공통 무작위 배치 2,000개의 몬테카를로 평균으로 근사했다.

```python
import numpy as np

def velocity(x, t, atoms, log_abar):
    # x: (d,), atoms: (M, d), 0 <= t < 1
    M = atoms.shape[0]
    x0 = (x[None, :] - t * atoms) / (1 - t)            # (M, d): j번째 행이 x_{t,j}(x)
    logits = -0.5 * np.sum(x0 ** 2, axis=1)             # (M,): log φ(x_{t,j}(x)) + 상수
    logits = logits + np.array([log_abar(j, x0[j]) for j in range(M)])
    w = np.exp(logits - logits.max())                   # 로짓 크기가 (1-t)^{-2}로 커진다
    w = w / w.sum()                                     # (M,): P(X1 = v_j | X_t = x)
    m = w @ atoms                                       # (d,): 사후 평균
    return (m - x) / (1 - t)

def euler_map(x0, atoms, log_abar, n):
    x = x0
    for j in range(n):                                  # t_j = j/n, t = 1은 평가하지 않는다
        x = x + velocity(x, j / n, atoms, log_abar) / n
    return x
```

식 (4)의 격자는 $t=1$을 평가하지 않으므로 분모 $1-t$는 최소 $1/n$이다. 로짓 크기는 $(1-t)^{-2}$로 커지므로 지수를 취하기 전에 최대값을 빼야 한다.

비대칭은 $\mu=\mathcal{N}(0,1)$, $\nu=\mathrm{Unif}\{-1,1\}$인 두 아톰 모델에서 증명된다. 이 모델에서는 모든 $k$에 대해 $\phi^{\bar\pi_k}(X)=\mathrm{sign}(X)$다(1차원에서 Pierret et al., 2026b, Note 4.2). 즉 $k$는 샘플이 도착하는 곳을 바꾸지 않고 적분해야 하는 경로의 모양만 바꾼다. Proposition 4.4는 두 극단 경로에서 점근식을 준다.

$$
\log E_{n,1}\sim-\frac{2\pi}{\sqrt3}\,n^{2/3}\quad(n\to\infty),\qquad \log E_{1,k}\sim-\frac12\log k\quad(k\to\infty)
$$

**$k$ 쪽 ($n=1$).** 오일러 한 스텝의 출력은 $f^{\bar\pi_k}_1(x)=m_0(x)=\mathbb{E}[Y\mid X=x]$이므로, 오차는 순수하게 통계적이다. 곧 $E_{1,k}=2\,\mathbb{P}(Y\ne\mathrm{sign}(X))$다. 1차원 배치 OT는 정렬된 소스를 정렬된 타깃에 짝짓는다. 배치에서 음수 소스의 수를 $B$, $-1$ 타깃의 수를 $B'$라 하면, 부호가 어긋나는 순위는 정확히 $\lvert B-B'\rvert$개다. 따라서 $E_{1,k}=\frac2k\mathbb{E}\lvert B-B'\rvert$이다(식 (27)). $B,B'$는 독립인 $\mathrm{Bin}(k,\tfrac12)$이므로 중심극한정리로 $(B-B')/\sqrt k\to\mathcal{N}(0,\tfrac12)$이고, 그 절대값 기대는 $1/\sqrt\pi$다. 그러므로 $E_{1,k}\sim2/\sqrt{\pi k}$다. 배치 안의 음수 소스 수와 음수 타깃 수의 불균형이 $\sqrt k$ 규모로 남는다는 것이 $k^{-1/2}$의 출처다.

**$n$ 쪽 ($k=1$).** 독립 결합에서 사후 평균은 $m^{\mu\otimes\nu}_t(z)=\tanh\big(tz/(1-t)^2\big)$이다. 오일러 사상은 홀함수이고 $x\ge0$에서 증가하는 오목 시그모이드로, 부호 함수를 근사한다. 오차는 원점 근처 전이층의 가우시안 질량으로 정해진다. 전이층의 폭은 원점 기울기 $f'_{n,n}(0)$의 역수 규모다(Lemma B.13에서 $n^{2/3}$ 인자 안). 이 기울기는 $r=n-m$일 때 스텝마다 $c_r=1+(n^2-nr-r^2)/r^3$배가 된다(Lemma B.9). 곱을 로그 합으로 바꾸면 $\sum_r\log(1+n^2/r^3)$이 주항이다. 여기에 $r=n^{2/3}s$로 치환하면 $n^{2/3}\int_0^\infty\log(1+s^{-3})\,\mathrm{d}s=\frac{2\pi}{\sqrt3}n^{2/3}$이 된다(Lemma B.10). 논문은 전역 립시츠 상수에 기대는 고전적 오일러 오차 한계가 이 모델에 맞지 않는다고 지적한다. 오차를 지배하는 것은 원점 근처의 급격한 전이층이기 때문이다.

$k>1$의 사후 평균도 닫힌 형태로 쓸 수 있다. $s=t/(1-t)$, $\xi=z/(1-t)$, $q_k(x)=\mathbb{P}_{\bar\pi_k}(Y=-1\mid X=x)$로 두면 다음과 같다(Lemma B.7). 여기서 $q_k(\cdot)$는 아톰 가중치 $q_j$와 다른 함수다.

$$
m^{\bar\pi_k}_t(z)=\tanh\Big(s\xi+\tfrac12\log\frac{q_k(s-\xi)}{q_k(s+\xi)}\Big)
$$

독립 결합의 식은 $s\xi=tz/(1-t)^2$인 경우이고, 배치 OT는 로그비 보정항을 더한다. $q_k(x)$ 자체는 순위로 계산한다. $x$보다 작은 다른 소스가 $j$개이면 $x$는 $(j+1)$번째로 작은 타깃과 짝지어진다. 그 타깃이 $-1$일 확률은 배치의 $-1$ 타깃 수 $N_-\sim\mathrm{Bin}(k,\tfrac12)$가 $j+1$ 이상일 확률이다. 이를 $j\sim\mathrm{Bin}(k-1,\Phi(x))$에 대해 평균하면 $q_k(x)$가 된다(Lemma B.6). 그림 5는 몬테카를로 없이 이 닫힌 형태와 1차원 구적법으로 계산했다.

![두 아톰 모델에서 오일러 적분 오차의 등위선](/assets/img/posts/expected-batch-optimal-transport-plans-and-conse/figure5.png){: w="800" }
_그림 5. 두 아톰 모델의 (n, k) 평면에서 E_{n,k}의 등위선. 같은 오차를 유지하며 NFE를 줄일 때 필요한 k의 증가폭을 읽는다._

그림 5를 보면 이 비대칭은 점근 구간 밖에서도 뚜렷하다. NFE를 25에서 10으로 줄인 만큼을 보상하려면 OT 배치 크기를 1에서 90으로 늘려야 하는데, 이는 아톰 두 개짜리 지지집합보다 훨씬 크다. 부록의 수치 검증(Figure 12)에서 점근 등가식 $2/\sqrt{\pi k}$는 $E_{1,k}$ 값 자체를 잘 근사하고, $\exp(-(2\pi/\sqrt3)n^{2/3})$는 상수배 차이를 두고 $E_{n,1}$의 감쇠율을 맞춘다.

더 일반적인 반이산 예에서는 증명 없이 추측만 제시한다. $E_{n,k}$가 $1/n$과 $1/\sqrt k$로 줄어든다는 추측이다. 이 추측대로라면 오차를 절반으로 줄이는 데 두 길이 있다. NFE를 두 배로 늘려 추론 시간을 대략 두 배로 쓰거나, OT 배치를 4배로 키우는 것이다. 논문은 후자가 학습 중 OT 풀이 시간을 $4^3=64$배로 늘린다고 계산한다. 풀이 시간을 배치 크기의 세제곱으로 본 계산이다.

![100개 아톰, 20차원에서 n과 k에 따른 평균 적분 오차](/assets/img/posts/expected-batch-optimal-transport-plans-and-conse/figure6.png){: w="700" }
_그림 6. [-1,1]^20의 아톰 100개로 가는 기대 배치 OT 흐름의 평균 적분 오차. NFE n에 대해서는 1/n, OT 배치 크기 k에 대해서는 1/sqrt(k) 기울기와 비교한다._

그림 6은 $10^4$개 초기점에서 $n$스텝 오일러 사상을 NFE 200의 2차 룽게-쿠타 기준 사상과 비교한 결과다. 오차는 $1/n$, $1/\sqrt k$ 스케일링과 일치하는 모습을 보인다. 작은 $k$에서는 오차가 단조롭지 않게 보이는데, 논문은 이를 기대 수송 비용의 단조성(Proposition 3.3)이 그 결합이 유도하는 수치 오차의 단조성까지 보장하지는 않는다는 점이 드러난 것으로 설명한다.

## CIFAR-10·SVHN에서 OT 배치 크기를 8192까지 키운 결과

이미지 실험은 정확한 목표 속도가 아니라 학습된 신경망 속도장을 시험한다. 설정은 다음과 같다(부록 Table 3).

- **타깃.** $\nu$는 $[-1,1]^{3072}$로 정규화해 평탄화한 학습 이미지 위의 균등 경험 측도
- **모델·최적화.** torchcfm의 U-Net(Tong et al., 2024, 기본 채널 128). 400,000 스텝, Adam 학습률 $2\times10^{-4}$, 5,000 스텝 선형 워밍업 후 고정, 전역 그래디언트 노름 1.0 클리핑, EMA 감쇠 0.9999
- **결합.** 최적화 미니배치를 64로 고정하고 OT 배치 크기만 $k\in\{1,2,4,\dots,8192\}$로 바꿔 $k$마다 별도 모델을 학습. $k>1$은 POT로 정확한 OT를 풀고, $k=1$은 OT 없이 무작위로 짝짓는다
- **평가.** 전방 오일러, CIFAR-10은 NFE {10, 20, 50, 100}, SVHN은 NFE {5, 10, 50, 100}. 50,000장 생성, clean-fid로 FID, 학습 시드 6개

$k=8192$에서 멈춘 이유는 그보다 큰 정확한 OT 배치가 계산 예산을 넘었기 때문이다. 그림 7의 왼쪽은 $k$마다 크기 $k$의 OT 문제를 $\lceil 2^{20}/k\rceil$개 풀어 추정한 $\mathbb{E}[W_2^2(\hat\mu_k,\hat\nu_k)]$이다. 두 데이터셋 모두 $k=8192$까지 포화 없이 꾸준히 줄어든다. 논문은 Proposition 3.4(1)을 근거로, 비용이 아직 줄어들고 있는 이 계획을 사실상 수렴했다고 볼 수 없다고 읽는다.

![이미지 데이터셋에서 기대 배치 OT 비용과 FID](/assets/img/posts/expected-batch-optimal-transport-plans-and-conse/figure7.png){: w="700" }
_그림 7. 왼쪽은 OT 배치 크기 k에 따른 기대 배치 OT 비용, 오른쪽은 NFE별 FID다. 낮은 NFE와 높은 NFE에서 k의 효과가 어떻게 달라지는지 본다._

최종 체크포인트의 FID(Table 4 발췌, 시드 6개의 평균 ± 표준편차, 낮을수록 좋음)는 다음과 같다.

| CIFAR-10, k | NFE 10 | NFE 20 | NFE 50 | NFE 100 |
|---|---|---|---|---|
| 1 | 14.69 ± 0.27 | 9.05 ± 0.14 | 6.28 ± 0.10 | 5.34 ± 0.10 |
| 32 | 13.42 ± 0.22 | 9.24 ± 0.14 | 6.64 ± 0.07 | 5.68 ± 0.05 |
| 256 | 12.92 ± 0.16 | 9.09 ± 0.17 | 6.53 ± 0.16 | 5.57 ± 0.14 |
| 1024 | 12.67 ± 0.20 | 9.04 ± 0.21 | 6.50 ± 0.17 | 5.50 ± 0.14 |
| 2048 | 12.41 ± 0.15 | 8.95 ± 0.12 | 6.43 ± 0.10 | 5.46 ± 0.07 |
| 8192 | 12.06 ± 0.12 | 8.66 ± 0.11 | 6.24 ± 0.09 | 5.28 ± 0.08 |

| SVHN, k | NFE 5 | NFE 10 | NFE 50 | NFE 100 |
|---|---|---|---|---|
| 1 | 60.99 ± 0.89 | 31.34 ± 0.54 | 5.67 ± 0.14 | 3.42 ± 0.12 |
| 32 | 53.32 ± 0.89 | 29.91 ± 0.78 | 5.77 ± 0.28 | 3.48 ± 0.17 |
| 256 | 50.93 ± 0.59 | 29.47 ± 0.43 | 5.99 ± 0.18 | 3.69 ± 0.13 |
| 1024 | 49.82 ± 0.40 | 29.64 ± 0.35 | 6.52 ± 0.14 | 4.09 ± 0.10 |
| 2048 | 49.54 ± 0.64 | 29.84 ± 0.69 | 6.80 ± 0.23 | 4.39 ± 0.14 |
| 8192 | 50.10 ± 0.66 | 30.19 ± 0.60 | 7.06 ± 0.33 | 4.59 ± 0.21 |

표는 NFE별로 읽어야 한다. CIFAR-10의 NFE 10에서는 FID가 $k=1$의 14.69에서 $k=8192$의 12.06으로 대체로 꾸준히 낮아진다. 반면 NFE 100에서는 $k=1$의 5.34 ± 0.10, $k=32$의 5.68 ± 0.05, $k=8192$의 5.28 ± 0.08로 단조롭지 않다. SVHN의 NFE 5에서는 60.99에서 $k=2048$의 49.54까지 낮아진 뒤 $k=8192$에서 50.10이다. NFE 50과 100에서는 큰 $k$가 FID를 오히려 악화시켜, NFE 100에서 $k=1$의 3.42가 $k=8192$에서 4.59가 된다. 논문은 $k$의 개선 효과가 적분이 거칠 때(NFE 10) 주로 나타나고, 높은 NFE에서는 약해지거나 뒤집힌다고 요약한다. 이 경향은 부록의 생성 샘플(Figure 14~17)에서도 정성적으로 보인다. CIFAR-10에서는 $k$가 클수록 학습 손실과 NFE 10의 학습 중 FID도 낮다(Figure 13).

$k$는 학습 시간에, NFE는 추론 비용에 영향을 준다. 그래서 낮은 NFE에서의 개선은 학습 계산을 더 써서 저NFE 샘플링을 좋게 만드는 거래로 볼 수 있다. CIFAR-10에서 측정한 학습 비용은 다음과 같다(Table 2 발췌, 400,000 스텝, GPU 1개, 평균 ± 표준오차). 각 스텝 시간에는 짝 구성, 선형 보간, U-Net 순전파·역전파, 손실 계산, 클리핑, Adam 갱신, 스케줄러, EMA 갱신이 모두 들어 있다.

| k | 스텝 시간 (ms) | 학습 비용 (GPU-h) | k=1 대비 추가 비용 (GPU-h) |
|---|---|---|---|
| 1 | 180.79 ± 0.03 | 20.09 ± 0.00 | 0.00 |
| 1024 | 185.80 ± 0.02 | 20.64 ± 0.00 | 0.56 ± 0.00 |
| 2048 | 195.89 ± 0.18 | 21.77 ± 0.02 | 1.68 ± 0.02 |
| 4096 | 221.50 ± 0.25 | 24.61 ± 0.03 | 4.52 ± 0.03 |
| 8192 | 278.81 ± 0.17 | 30.98 ± 0.02 | 10.89 ± 0.02 |

논문 본문은 $k=1024$까지 학습 시간이 독립 결합 대비 약 3% 늘어나는 데 그치고, $k=8192$에서는 55% 늘어난다고 적는다. U-Net 함수 평가 1회는 이미지당 0.861 ± 0.0002 ms다. 논문은 이 하드웨어에서 400,000 스텝 학습을 기준으로, 추론 때 함수 평가를 $N$회 줄이면 추가 학습 비용이 약 $45.5/N$백만 장 생성 후 상쇄된다고 계산한다.

선행 실험과의 차이는 실험 축에 있다. Pooladian et al.(2023a)과 Tong et al.(2024)은 학습 배치 크기 $B$를 고정하고, 독립 짝짓기와 $k=B$인 미니배치 OT만 비교했다. Zhang et al.(2026)은 정확한 배치 OT가 아닌 엔트로피 OT로 훨씬 큰 배치를 다뤘다. 또 이 연구들은 $\mathbb{E}[W_2^2(\hat\mu_k,\hat\nu_k)]$를 $k$의 함수로 추적하지 않았다. 정확한 배치 OT와 엔트로피·슬라이스 변형의 비교는 이후 과제로 남겨 두었다.

## 정확한 목표 속도장에 대한 이론이 닿지 않는 범위

저자들이 밝힌 한계는 네 가지다.

- **반이산 설정 중심.** 기대 배치 OT 계획은 완전한 일반성에서 정의되지만, 정량 결과 대부분은 반이산 설정에서 얻었다. 더 일반적인 소스-타깃 구성으로 수렴 속도와 구조적 성질을 넓히는 일이 남아 있다.
- **정확한 속도장만 분석.** 이론은 결합이 유도하는 정확한 속도장을 다룬다. 실제 FM은 신경망 근사를 쓰므로, 결과가 학습된 속도로 어떻게 옮겨지는지가 다음 단계다.
- **비대칭의 증명 범위.** NFE와 $k$의 비교는 1차원 두 아톰 모델과 오일러 방법에서만 증명했다. 두 극단($k=1$과 $n=1$)의 점근식만 엄밀하고, 일반 $(n,k)$에 대한 한계와 다른 적분기는 열린 문제다. 고차원 다중 아톰의 $1/n$, $1/\sqrt k$ 스케일링은 추측이다.
- **다른 결합.** 기대 배치 OT는 독립 짝짓기와 정확한 OT 사이의 대리 결합 중 하나일 뿐이다. 엔트로피·슬라이스 변형에 대해서도 같은 정류 가능성 및 수치 적분 질문을 던질 수 있다.

본문에서 이후 과제로 미룬 항목도 있다. $k$에 따른 사후 집중 증가는 수치로만 확인되었고(4.3절), 미니배치 정칙화와 엔트로피 정칙화의 차이도 정성적 관찰에 머문다(3.3절). 저자들의 실무 결론도 이 범위 안에서 조건부다. 큰 OT 배치는 낮은 NFE 생성을 의미 있게 개선할 수 있다. 그러나 추론 때 정확한 적분이 필요하다는 사실을 없애지는 않으며, 그 이득은 추가 학습 OT 비용과 함께 따져야 한다.

다음 두 가지는 논문이 직접 다루지 않은 해석이다. 첫째, 이미지 실험의 $\nu$는 형식상 반이산 설정에 속한다. 그러나 식 (17)의 $\alpha$에는 $M(M-1)$이, Lemma B.2의 상수에는 $(k!)^2$이 들어간다. 학습 집합 크기의 $M$과 수천 단위의 $k$에서 이 상수들이 정량적으로 쓸모 있는 크기인지는 논문에서 확인되지 않는다. 따라서 이 규모에서 이론이 주는 것은 속도의 차수와 구조적 성질로 보는 것이 타당하다. 둘째, SVHN의 높은 NFE에서 큰 $k$가 FID를 악화시킨 관찰은 학습된 속도장에서 나온 결과다. 그래서 정확한 속도장에 대한 정리로 직접 설명되지 않는다.
