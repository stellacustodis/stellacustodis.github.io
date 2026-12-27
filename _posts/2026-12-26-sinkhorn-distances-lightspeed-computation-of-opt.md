---
title: "Sinkhorn Distances: Lightspeed Computation of Optimal Transport"
seo_title: "Sinkhorn 거리 논문 리뷰: 빠르게 푸는 최적 수송"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/sinkhorn-distances-lightspeed-computation-of-opt/
categories:
  - AI
  - Paper Review
tags: [paper-review, optimal-transport, sinkhorn, entropy-regularization, gpu]
description: "엔트로피 정규화로 최적수송 해를 diag(u) K diag(v) 꼴로 고정하고 Sinkhorn 반복으로 계산하는 과정을 유도한다. λ에 따른 근사 오차와 수렴 속도, 속도·MNIST 실험의 조건도 함께 정리한다."
related: [tree-wasserstein-distance-for-high-dimensional-d, expected-batch-optimal-transport-plans-and-conse]
paper:
  authors: "Marco Cuturi"
  venue: "NeurIPS 2013"
  presentation: "Spotlight"
  institutions: ["Kyoto University"]
---

최적수송(optimal transport, OT) 거리는 히스토그램의 빈(bin) 사이 거리까지 반영해 두 분포를 비교하지만, 값 하나를 얻으려면 선형계획을 풀어야 한다. 이 논문은 수송 문제에 엔트로피 항을 더해 해의 꼴을 `diag(u) K diag(v)`로 고정하고, Sinkhorn의 행렬 스케일링 반복으로 $u, v$를 구한다. 논문은 이 방식이 기존 수송 솔버보다 몇 자릿수(several orders of magnitude) 빠르고, MNIST 분류에서는 고전 OT 거리보다 오류가 낮았다고 보고한다.

## 네트워크 심플렉스의 세제곱 비용과 희소한 꼭짓점 해

$d$차원 확률 벡터의 집합을 $\Sigma_d$라 하고, 두 히스토그램 $r, c \in \Sigma_d$를 비교한다. 수송 행렬 $P$의 $p_{ij}$는 빈 $i$에서 빈 $j$로 옮기는 질량이다. 가능한 $P$의 집합은 행 합이 $r$, 열 합이 $c$인 비음 행렬로 이루어진 수송 다면체(transport polytope)다.

$$
U(r,c) := \{P \in \mathbb{R}_+^{d\times d} \mid P\mathbf{1}_d = r,\ P^T\mathbf{1}_d = c\}
$$

$U(r,c)$는 주변분포가 $r$과 $c$인 두 확률변수 $(X,Y)$의 결합확률 전체이기도 하다. 비용 행렬 $M$의 원소 $m_{ij}$가 빈 $i$와 $j$ 사이의 이동 비용이면 총 수송 비용은 $\langle P,M\rangle=\sum_{ij}p_{ij}m_{ij}$이고, OT 거리는 그 최솟값이다.

$$
d_M(r,c) := \min_{P\in U(r,c)} \langle P, M\rangle \tag{1}
$$

컴퓨터 비전에서는 이 거리를 EMD(earth mover's distance)라고도 부른다. $M$이 거리 행렬이면 $d_M$도 거리가 된다. 문제는 계산 비용이다. 일반적인 $M$에 대해 당시 가장 좋은 알고리즘의 최악 복잡도는 $O(d^3\log d)$이고, 실제 실행에서도 세제곱을 넘는다. 논문은 수백 개 점에 놓인 측도 한 쌍을 비교하는 데 단일 CPU로 몇 초 넘게 걸릴 수 있다고 설명한다.

확률공간을 저차원 $\mathbb{R}^n$에 넣을 수 있으면 사정이 낫다. $n=1$이면 $O(d\log d)$로 풀리고, $n\ge2$에서는 임베딩을 이용한 선형 시간 근사나 이차 시간으로 도는 네트워크 심플렉스 변형이 있다. 다만 임베딩의 왜곡과 $n$에 따른 지수적 비용 증가 때문에 $n$이 4를 넘으면 쓰기 어렵다. 이 논문은 $M$의 구조에 기대지 않고 식 (1) 자체를 바꾼다.

두 번째 동기는 해의 모양이다. 선형계획의 최적해는 다면체의 꼭짓점에서 나오며, $U(r,c)$의 꼭짓점은 0이 아닌 원소가 최대 $2d-1$개인 희소 행렬이다. 결합확률로 읽으면 $X$가 정해졌을 때 $Y$가 거의 정해지는 준결정적 분포다. 논문은 이런 극단적인 결합확률을 거리의 기준으로 삼는 대신, 충분히 매끄러운 결합확률 안에서 비용이 낮은 것을 찾자고 제안한다.

## 독립 결합을 중심으로 한 KL 공 안에서 수송하기

엔트로피를 $h(P)=-\sum_{ij}p_{ij}\log p_{ij}$, $h(r)=-\sum_i r_i\log r_i$로 두면, 주변분포가 $r, c$인 결합확률은 $h(P) \le h(r)+h(c)$를 만족하고 등호는 독립 결합 $rc^T$에서 성립한다. 그래서 매끄러움은 $rc^T$에서 얼마나 떨어져 있는지로 잴 수 있다. KL 발산의 정의에 $rc^T$를 넣어 전개하면 다음 관계가 나온다.

$$
\mathrm{KL}(P\Vert rc^T) = \sum_{ij}p_{ij}\log\frac{p_{ij}}{r_i c_j} = h(r)+h(c)-h(P)
$$

$\sum_j p_{ij}=r_i$, $\sum_i p_{ij}=c_j$이므로 분모의 두 로그 항이 각각 $h(r)$과 $h(c)$로 모인다. 이 값은 $X$와 $Y$의 상호정보량(mutual information)과 같다. 따라서 KL 상한을 두는 것, 엔트로피 하한을 두는 것, 상호정보량을 제한하는 것이 모두 같은 제약이다.

$$
U_\alpha(r,c) := \{P\in U(r,c)\mid \mathrm{KL}(P\Vert rc^T)\le\alpha\}
$$

$$
d_{M,\alpha}(r,c) := \min_{P\in U_\alpha(r,c)}\langle P,M\rangle
$$

$d_{M,\alpha}$가 논문이 정의한 Sinkhorn 거리다. $\alpha$는 $X$와 $Y$의 의존성을 얼마나 허용할지 정하며, 양 끝은 다음과 같다.

- **$\alpha$가 충분히 클 때**: $h(P)\ge\frac12(h(r)+h(c))$가 항상 성립한다. 따라서 $\alpha\ge\frac12(h(r)+h(c))$이면 제약이 아무것도 걸러내지 않고, $d_{M,\alpha}=d_M$이 된다.
- **$\alpha=0$일 때**: 허용되는 결합이 $rc^T$ 하나뿐이라 최적화 없이 $d_{M,0}=r^TMc$로 계산된다.

$\alpha=0$인 경우에는 커널로 쓸 수 있는 조건도 있다. $m_{ij}=\lVert\varphi_i-\varphi_j\rVert^2$로 쓸 수 있는 $M$(논문의 용어로 유클리드 거리 행렬)이면 $r$과 $c$의 합이 모두 1이라는 사실을 써서 다음처럼 분해된다.

$$
r^TMc = \sum_i (r_i+c_i)\lVert\varphi_i\rVert^2 - 2\sum_{ij} r_ic_j\langle\varphi_i,\varphi_j\rangle
$$

첫 항은 $r$과 $c$ 각각의 함수를 더한 것이고, 둘째 항은 양의 정부호 커널에 음수를 곱한 것이다. 둘 다 음의 정부호 커널이므로 $e^{-t\,d_{M,0}}$은 모든 $t>0$에서 양의 정부호이며, 논문은 이를 독립 커널(independence kernel)이라 부른다. 첫 항의 분리는 질량 합이 같다는 조건에 기대므로, 합이 다른 임의의 벡터에서는 이 성질이 유지되지 않는다.

## 이어 붙인 수송 계획이 같은 KL 공에 남는 이유

정리 1은 모든 $\alpha\ge0$과 거리 행렬 $M$에 대해 $d_{M,\alpha}$가 대칭이고 삼각부등식을 만족한다고 말한다. 대칭성은 $M$의 대칭성에서 바로 나온다. 삼각부등식은 고전 OT의 접합 보조정리(gluing lemma)를 엔트로피 제약에 맞게 확장해 증명한다.

$P\in U_\alpha(x,y)$와 $Q\in U_\alpha(y,z)$를 각각의 최적해라 하고, 중간 분포 $y$를 거쳐 이어 붙인다.

$$
s_{ik} := \sum_j \frac{p_{ij}q_{jk}}{y_j}
$$

$y_j=0$인 항은 0으로 둔다. $S$의 행 합과 열 합은 $x$와 $z$이므로 $S\in U(x,z)$이다. 엔트로피 제약까지 지키는지는 세 변수의 결합분포로 확인한다. 결합확률을 $p_{ij}q_{jk}/y_j$로 두면 $p(X,Y,Z)=p(X)p(Y\mid X)p(Z\mid Y)$로 분해되어 $X\to Y\to Z$가 마르코프 연쇄가 된다. 여기에 데이터 처리 부등식(data processing inequality)을 적용하면

$$
I(X;Z)\le I(X;Y)\le\alpha
$$

이고, 따라서 $S\in U_\alpha(x,z)$이다. $Y$가 주어졌을 때 $X$와 $Z$가 조건부 독립이 되도록 이어 붙였기 때문에 상호정보량이 늘지 않는다.

$S$가 허용 집합 안에 있으므로 최솟값은 $S$의 비용을 넘지 않는다.

$$
d_{M,\alpha}(x,z)\le\sum_{ik}m_{ik}s_{ik}\le\sum_{ijk}(m_{ij}+m_{jk})\frac{p_{ij}q_{jk}}{y_j}=d_{M,\alpha}(x,y)+d_{M,\alpha}(y,z)
$$

두 번째 부등호에서 $M$의 삼각부등식 $m_{ik}\le m_{ij}+m_{jk}$를 쓴다. 마지막 등호는 $\sum_k q_{jk}=y_j$와 $\sum_i p_{ij}=y_j$로 분모가 소거된 결과다. $M$이 거리 행렬이 아니면 두 번째 부등호를 쓸 수 없다.

거리 공리 가운데 $d(x,x)=0$은 성립하지 않을 수 있다. $M$이 거리 행렬이면 비용이 0인 계획은 $\mathrm{diag}(r)$뿐인데, 앞의 KL 식에 넣으면 $rc^T$와의 KL이 $h(r)$이다. $\alpha<h(r)$이면 이 계획이 제외되어 $d_{M,\alpha}(r,r)>0$이 된다. 논문은 $\mathbf{1}_{r\ne c}$를 곱한 함수가 세 공리를 모두 만족한다는 것까지 정리 1에 포함한다.

## 엔트로피 항이 해를 diag(u) K diag(v)로 고정하는 과정

실제 계산에서는 엔트로피 제약을 라그랑주 승수로 옮긴 문제를 푼다.

$$
d_M^\lambda(r,c) := \langle P^\lambda,M\rangle,\qquad P^\lambda=\operatorname*{argmin}_{P\in U(r,c)}\ \langle P,M\rangle-\frac1\lambda h(P) \tag{2}
$$

$\langle P,M\rangle$은 비용을 낮추고, $-\frac1\lambda h(P)$는 질량이 소수의 칸에 몰리지 않게 한다. $U(r,c)$가 유계이고 음의 엔트로피가 순볼록(strictly convex)이므로 $P^\lambda$는 존재하며 유일하다. 행 합과 열 합 제약에 쌍대 변수 벡터 $\alpha,\beta\in\mathbb{R}^d$를 붙이면(앞 절의 스칼라 $\alpha$와 다른 기호다) 라그랑지안은 다음과 같다.

$$
\mathcal{L}(P,\alpha,\beta)=\sum_{ij}\Big(\frac1\lambda p_{ij}\log p_{ij}+p_{ij}m_{ij}\Big)+\alpha^T(P\mathbf{1}_d-r)+\beta^T(P^T\mathbf{1}_d-c)
$$

$p_{ij}$로 미분하면 $\frac1\lambda(\log p_{ij}+1)+m_{ij}+\alpha_i+\beta_j=0$이고, 정리하면

$$
p_{ij}=e^{-\frac12-\lambda\alpha_i}\;e^{-\lambda m_{ij}}\;e^{-\frac12-\lambda\beta_j}
$$

이다. 로그 항의 미분이 비용과 두 쌍대 변수를 지수 안의 합으로 만들고, 이 합이 행 인자·비용 인자·열 인자의 곱으로 갈라진다. $K:=e^{-\lambda M}$을 원소별 지수로 두면 $P^\lambda=\mathrm{diag}(u)\,K\,\mathrm{diag}(v)$이다. 미지수는 $d\times d$ 행렬에서 벡터 두 개로 줄어든다. $u$에 상수를 곱하고 $v$를 같은 상수로 나누어도 $P^\lambda$는 같으므로, $u,v$는 곱셈 상수를 제외하고 유일하다.

$K$의 모든 원소가 양수이면 Sinkhorn 정리에 따라 주변합이 $r,c$인 이 꼴의 행렬이 하나로 정해진다. 행 합과 열 합을 번갈아 맞추는 고정점 반복이 그 행렬을 찾는다.

$$
u\leftarrow r./(Kv),\qquad v\leftarrow c./(K^Tu)
$$

$./$는 원소별 나눗셈이다. 같은 과정을 투영으로도 볼 수 있다. $\log K_{ij}=-\lambda m_{ij}$를 식 (2)의 목적함수에 대입하면

$$
\langle P,M\rangle-\frac1\lambda h(P)=\frac1\lambda\sum_{ij}p_{ij}\log\frac{p_{ij}}{K_{ij}}
$$

이므로, $P^\lambda$는 $U(r,c)$ 안에서 $K$와 KL 의미로 가장 가까운 행렬이다.

지금까지 나온 세 양은 최적화 대상과 보장되는 성질이 다르다. 그림 1은 각 최적해가 수송 다면체 안에서 놓이는 위치를, 그 아래 표는 정의와 성질을 비교한다.

![수송 다면체 안에서 독립 결합을 중심으로 한 KL 공과 정규화 경로](/assets/img/posts/sinkhorn-distances-lightspeed-computation-of-opt/figure1.png){: w="700" }
_그림 1. 수송 다면체 $U(r,c)$와 그 안에서 독립 결합 $rc^T$를 중심으로 한 KL 공. $\lambda$를 키우면 해 $P^\lambda$가 $rc^T$에서 꼭짓점 $P^\star$로 이어지는 경로를 따라 움직인다. $P^\star$가 유일하다고 가정한 그림이다._

| 양 | 최적화 문제 | 논문이 보인 성질 |
|---|---|---|
| $d_M$ | $U(r,c)$에서 비용 최소화 | $M$이 거리 행렬이면 거리 |
| $d_{M,\alpha}$ (Sinkhorn 거리) | $U_\alpha(r,c)$에서 비용 최소화 | $M$이 거리 행렬이면 모든 $\alpha\ge0$에서 대칭·삼각부등식 |
| $d_M^\lambda$ (dual-Sinkhorn 발산) | 비용에 $-\frac1\lambda h(P)$를 더해 최소화한 뒤 비용만 계산 | 쌍마다 $d_{M,\alpha}$와 값이 같은 $\lambda$가 존재 |

마지막 행의 대응은 $(r,c)$ 쌍마다 따로 성립한다. $\lambda$를 하나로 고정하고 여러 쌍을 비교하면 쌍마다 대응하는 $\alpha$가 달라질 수 있으므로, 고정 $\alpha$에 대한 정리 1만으로는 고정 $\lambda$에서의 삼각부등식이 따라 나오지 않는다. 특정 $\alpha$의 $d_{M,\alpha}$가 필요하면 $h(P^\lambda)$가 $\lambda$에 따라 단조 감소한다는 점을 이용해, 엔트로피가 $h(r)+h(c)-\alpha$에 이를 때까지 $\lambda$를 키우면 된다. 논문의 실험은 이 절차를 쓰지 않고 $d_M^\lambda$만 사용한다.

이 절에 쓰인 식의 유도는 [Wasserstein 거리와 Sinkhorn 알고리즘](/posts/math-optimal-transport/)에서 다룬다.

## 행렬 곱으로 히스토그램 N개를 한꺼번에 갱신하기

두 갱신을 합치면 $u\leftarrow r./(K(c./(K^Tu)))$ 하나가 된다. $\tilde K=\mathrm{diag}(1./r)K$를 미리 계산하면 $u\leftarrow 1./(\tilde K(c./(K^Tu)))$가 되어 반복마다 원소별 곱을 한 번 줄인다. 여기서 $c$를 열이 $N$개인 행렬 $C=[c_1,\dots,c_N]$으로 바꾸면 하나의 $r$과 $N$개 히스토그램 사이의 값을 동시에 구할 수 있다. 조건 분기가 많은 심플렉스 계열과 달리 반복 전체가 행렬 곱과 원소별 나눗셈이어서 GPU에 맞는다.

알고리즘 1을 고정 반복 횟수로 NumPy에 옮기면 다음과 같다.

```python
import numpy as np

def dual_sinkhorn(M, r, C, lam, n_iter=20):
    # M: (d, d), r: (d,), C: (d, N). C의 각 열이 비교 대상 히스토그램
    I = r > 0
    r, M = r[I], M[I, :]                        # r: (d',), M: (d', d)
    K = np.exp(-lam * M)                        # (d', d)
    K_tilde = K / r[:, None]                    # diag(1/r) K
    u = np.ones((r.size, C.shape[1])) / r.size  # (d', N)

    for _ in range(n_iter):
        u = 1.0 / (K_tilde @ (C / (K.T @ u)))   # (d', N)

    v = C / (K.T @ u)                           # (d, N)
    return np.sum(u * ((K * M) @ v), axis=0)    # (N,)
```

구현할 때 어긋나기 쉬운 지점은 네 곳이다.

- **0인 빈**: $\tilde K$를 만들 때 $r$로 나누므로 $r_i=0$인 행을 먼저 제거한다. $c_j=0$은 해당 $v_j$를 0으로 만들 뿐이라 따로 제거하지 않아도 된다.
- **반환값**: 돌려주는 값은 $\langle P^\lambda,M\rangle$이다. 식 (2)의 목적함수에 있는 엔트로피 항은 포함하지 않는다.
- **유한 반복의 주변합**: 마지막에 $v$를 갱신하므로 열 합은 $c$와 맞지만, 행 합은 수렴해야 $r$과 일치한다. 반복을 일찍 끊으면 결과 행렬이 $U(r,c)$에 정확히 속하지 않는다.
- **$M$의 눈금**: $\lambda$는 $\lambda M$으로만 계산에 들어가므로 $M$의 단위가 바뀌면 같은 $\lambda$의 의미도 바뀐다. 논문은 MNIST 실험에서 $\lambda$를 $M$ 중앙값의 역수 단위로 잡고, 속도 실험에서는 $M$의 중앙값을 1로 맞춘다.

## λ를 키우면 EMD에 가까워지고 수렴은 느려진다

유한한 $\lambda$에서 $P^\lambda$는 $U(r,c)$ 안의 한 점이므로 $d_M^\lambda\ge d_M$이다. 논문은 MNIST 이미지 $40^2$쌍에서 상대 오차 $(d_M^\lambda-d_M)/d_M$의 분포를 쟀고, 중앙값은 $\lambda=50$에서 3.4%, $\lambda=100$에서 1.2%였다.

![λ에 따른 dual-Sinkhorn 발산과 EMD의 상대 오차 분포](/assets/img/posts/sinkhorn-distances-lightspeed-computation-of-opt/figure3.png){: w="600" }
_그림 3. MNIST 부분집합에서 $\lambda$를 키울 때 dual-Sinkhorn 발산과 EMD의 상대 오차가 줄어드는 양상. 세로축 위쪽이 잘려 있어 $\lambda=1$의 분포는 일부만 보인다._

대신 수렴이 느려진다. 논문이 인용한 Franklin과 Lorenz의 결과에 따르면 $u,v$는 선형 수렴하고, 수렴률의 상계는 $\kappa(K)^2$이다. $\kappa(K)$는 다음과 같이 정의된다.

$$
\kappa(K)=\frac{\sqrt{\theta(K)}-1}{\sqrt{\theta(K)}+1}<1,\qquad \theta(K)=\max_{i,j,l,m}\frac{K_{il}K_{jm}}{K_{jl}K_{im}}
$$

$K=e^{-\lambda M}$을 대입하면 $\lambda$의 영향이 드러난다. $\Delta:=\max_{i,j,l,m}(m_{jl}+m_{im}-m_{il}-m_{jm})$으로 두면 $\theta(K)=e^{\lambda\Delta}$이고 $\kappa(K)=\tanh(\lambda\Delta/4)$이므로, 수렴률의 상계는 $\tanh^2(\lambda\Delta/4)$이다. $\Delta>0$일 때 $\lambda$가 커지면 이 값이 1에 가까워지고, 반복 한 번에 보장되는 오차 감소가 줄어든다.

수렴 횟수 실험도 같은 방향이다. 심플렉스에서 균일하게 뽑은 히스토그램에 대해 $e^{-\lambda M}$이 대각 우세에 가까워질수록 필요한 반복 횟수가 늘었다. 반면 차원 $d$에 따른 변화는 뚜렷하지 않았다.

![λ에 따른 수렴 반복 횟수](/assets/img/posts/sinkhorn-distances-lightspeed-computation-of-opt/figure5.png){: w="600" }
_그림 5. 심플렉스에서 균일하게 뽑은 히스토그램에서 $\lambda$가 수렴까지의 반복 횟수에 주는 영향(로그-로그 축)_

이 두 실험과 다음 절의 속도 실험은 $N$개 값의 벡터 $\mathbf d$를 매 반복 계산하고 $\lVert \mathbf d_t./\mathbf d_{t-1}-1\rVert_\infty<10^{-4}$이면 멈춘다. 연속한 두 반복의 변화량을 재는 기준이며, 행 합의 오차를 직접 재지는 않는다. 논문은 반복 횟수가 차원에 크게 좌우되지 않는다는 관찰을 근거로, 매번 $\mathbf d$를 계산하는 대신 횟수를 고정해도 잘 동작할 수 있다고 제안한다.

$\lambda$에는 수치적 상한도 있다. 이론상 $\lambda\to\infty$에서 $P^\star$로 수렴하지만, 문제마다 다른 $\lambda_{\max}$를 넘으면 $e^{-\lambda M}$의 일부 원소가 메모리에서 0이 된다. 그러면 $K$가 모두 양수라는 Sinkhorn 정리의 전제가 깨진다.

## 64차원부터 2048차원까지 잰 거리 한 개당 시간

속도 실험은 Rubner 등(1997)과 Pele·Werman(2009)의 공개 EMD 구현을 비교 대상으로 삼는다. $M$은 간선 존재 확률이 1/2이고 가중치가 0과 1 사이에서 균일한 무작위 그래프의 전체 쌍 최단거리 행렬이며, 히스토그램은 심플렉스에서 균일하게 뽑는다. EMD와 Sinkhorn CPU 버전은 2.66GHz Xeon 단일 코어에서, GPU 버전은 NVIDIA Quadro K5000에서 실행했다. $\lambda$는 1, 10, 50이다.

![히스토그램 차원에 따른 거리 한 개당 평균 실행 시간](/assets/img/posts/sinkhorn-distances-lightspeed-computation-of-opt/figure4.png){: w="650" }
_그림 4. 히스토그램 차원에 따른 거리 한 개당 평균 계산 시간(로그-로그 축). EMD 솔버 두 개와 $\lambda$별 Sinkhorn CPU·GPU 구현을 비교한다._

$d=64$에서는 $\lambda=50$의 CPU 구현이 Rubner 등의 구현보다 느리지만, 차원이 커질수록 Sinkhorn 쪽의 우위가 커진다. GPU는 여기에 자릿수 하나만큼(an additional order of magnitude)의 가속을 더했다. Rubner 등의 구현은 $d=512$를 넘는 히스토그램에서 실행할 수 없었다. Sinkhorn의 경험적 시간 복잡도는 $O(d^2)$이다. 반복 한 번의 주된 비용이 $d\times d$ 행렬과의 곱이므로, 반복 횟수가 차원에 따라 크게 늘지 않았다는 앞의 관찰로 이 결과를 설명할 수 있다.

이 그래프는 같은 값을 계산하는 두 솔버의 시간 비교가 아니다. $\lambda=1$에서는 $K$가 비교적 조밀하고 결과가 독립 커널과 비슷하다고 논문이 설명하므로, 이 설정의 시간을 EMD 근삿값을 얻는 시간으로 읽으면 안 된다. EMD 근삿값이 필요하면 $\lambda$를 키우면서 늘어나는 반복 횟수까지 비용에 넣어야 한다.

## MNIST 분류에서 EMD보다 낮았던 dual-Sinkhorn 발산의 오류

분류 실험은 MNIST 이미지를 $20\times20$ 격자의 밝기 벡터로 바꾸고 합이 1이 되도록 정규화한다. $M$은 격자 빈 사이의 유클리드 거리를 담은 $400\times400$ 행렬이다. 각 거리 $d$로 커널 $e^{-d/t}$를 만들어 SVM을 학습하며, 커널 행렬이 양의 정부호가 아니면 충분히 큰 대각항을 더한다. 데이터는 $3\times10^3$개부터 $25\times10^3$개까지 크기를 바꾼 부분집합이다. 부분집합마다 1/4로 학습하고 3/4로 평가하는 4겹 교차검증을 6번 반복해 총 24회의 결과를 평균한다.

비교 대상은 Hellinger, $\chi^2$, 전변동(total variation), 제곱 유클리드 거리, 독립 커널, EMD다. 마할라노비스 거리도 시도했지만 경쟁력 있는 결과가 나오지 않았다. dual-Sinkhorn 발산은 반복을 20회로 고정하고, $\lambda$는 $M$ 중앙값의 역수에 5, 7, 9, 11을 곱한 값 중에서 고른다.

![MNIST 부분집합에서 거리별 평균 테스트 오류](/assets/img/posts/sinkhorn-distances-lightspeed-computation-of-opt/figure2.png){: w="650" }
_그림 2. 거리별 평균 테스트 오류와 신뢰구간(24회 실험). 표시된 모든 데이터 크기에서 Sinkhorn의 평균 오류가 가장 낮다._

논문은 dual-Sinkhorn 발산이 EMD를 포함한 다른 모든 거리를 여유 있는 차이(safe margin)로 앞섰다고 보고한다. 대부분의 폴드에서 선택된 배수는 9였지만 모든 폴드에서 그런 것은 아니다.

결론에서도 저자는 적당히 작은 $\lambda$가 큰 $\lambda$보다 성능이 좋아 보인다고 쓴다. $\lambda$를 키울수록 EMD에 가까워지므로, 이 분류 결과의 이득은 EMD를 정밀하게 근사한 데서 나온 것이 아니라고 해석할 수 있다. 꼭짓점 해 대신 매끄러운 결합확률을 쓰자는 처음의 동기와는 맞지만, 어떤 성질이 오류를 낮췄는지를 따로 분리한 실험은 없다.

## 작은 λ의 이점이 확인된 범위

저자는 $\lambda$를 계산과 성능 양쪽을 고려해 조정해야 한다면서도, 둘 사이에 절충이 필요한 상황은 관찰하지 못했다고 적는다. 수렴이 빠른 작은 $\lambda$에서 분류 성능도 좋아 보였기 때문이다. 동시에 EMD보다 나쁘지 않고 응용에서 더 좋을 수 있다는 판단은 예비적 증거(preliminary evidence)에 근거한다고 한정한다.

분류 성능은 MNIST 하나에서 SVM으로 쟀고, $\lambda$ 후보는 앞의 네 배수뿐이다. 이보다 큰 $\lambda$에서 오류가 어떻게 변하는지는 논문 본문이 따로 보고하지 않으며, $\lambda\to\infty$의 극한에 해당하는 EMD와의 비교만 있다. 속도는 무작위 그래프에서 만든 $M$과 균일하게 뽑은 히스토그램으로 쟀다. 분류에 쓴 20회 반복은 저자가 임의로 정한 값이라고 밝힌 설정이다. 다른 데이터에 적용할 때는 $M$의 눈금을 맞춘 뒤 $\lambda$와 반복 횟수를 함께 검증해야 한다.

계산 방법 자체의 적용 범위는 더 넓다. 보조정리 2는 $K=e^{-\lambda M}$의 원소가 모두 양수라는 조건을 쓰고 $M$의 삼각부등식은 요구하지 않는다. 저차원 임베딩이 없는 비용 행렬에도 같은 반복을 쓸 수 있으며, 거리로서의 성질이 필요할 때만 $M$이 거리 행렬이어야 한다. 저자는 수송 문제를 완화하고 그래프 기반 노름으로 벌점을 준 Ferradans 등(2013)의 연구를 함께 언급하며, 엔트로피 외의 매끄러운 정규화도 탐색할 가치가 있다고 본다.
