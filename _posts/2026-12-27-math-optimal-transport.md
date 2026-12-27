---
title: "Wasserstein 거리와 Sinkhorn 알고리즘"
date: 2026-12-27 09:17:00 +0900
categories:
  - AI
  - Math
tags: [math, optimal-transport, wasserstein, sinkhorn, entropy-regularization]
description: "몽주·칸토로비치 문제와 쌍대에서 출발해 1차원·가우시안의 닫힌 식, 엔트로피 정규화 해의 형태, Sinkhorn 반복의 수렴률과 편향을 유도한다."
permalink: /posts/math-optimal-transport/
math: true
---

두 히스토그램을 비교할 때 빈마다 값의 차이만 보면, 질량이 바로 옆 칸으로 옮겨간 경우와 먼 칸으로 옮겨간 경우를 구별하지 못한다. 최적수송은 한 분포를 다른 분포로 바꾸는 데 드는 최소 이동 비용으로 이 차이를 잰다. [Sinkhorn Distances 리뷰](/posts/sinkhorn-distances-lightspeed-computation-of-opt/)는 이 최소 비용 문제에 엔트로피 항을 더한다. 그러면 해가 $\mathrm{diag}(u)\,K\,\mathrm{diag}(v)$ 꼴로 정해지고, $u\leftarrow r./(Kv)$와 $v\leftarrow c./(K^Tu)$만 번갈아 계산하면 풀린다.

이 글은 그 식이 나오는 과정을 처음부터 따라간다. 원래 문제와 쌍대를 세우고, 닫힌 식이 있는 두 경우를 유도한다. 그다음 엔트로피 항이 해의 꼴을 어떻게 고정하는지, 반복이 얼마나 빨리 수렴하는지, 정규화가 답을 얼마나 바꾸는지를 계산한다.

## 사상에서 결합으로: 몽주와 칸토로비치

확률측도 $\mu,\nu$와 비용 $c(\mathbf{x},\mathbf{y})\ge0$이 있다. 몽주 문제는 $\mathbf{x}$에 있는 질량을 모두 한 점 $T(\mathbf{x})$로 보내는 가측 사상 중에서 비용이 가장 작은 것을 찾는다.

$$
\inf_{T:\,T_\sharp\mu=\nu}\int c(\mathbf{x},T(\mathbf{x}))\,d\mu(\mathbf{x})
$$

$T_\sharp\mu=\nu$는 $\mathbf{x}\sim\mu$일 때 $T(\mathbf{x})\sim\nu$라는 뜻이다. 이 조건을 만족하는 사상이 없을 수도 있다. $\mu=\delta_0$이고 $\nu=\frac12\delta_{-1}+\frac12\delta_1$이면 한 점의 질량을 둘로 쪼개야 하는데, 사상은 그렇게 할 수 없다.

칸토로비치 문제는 질량을 쪼개도록 허용한다. 사상 대신 주변분포가 $\mu,\nu$인 결합분포 $\pi$를 찾는다. 이런 $\pi$의 집합을 $\Pi(\mu,\nu)$로 쓴다.

$$
\inf_{\pi\in\Pi(\mu,\nu)}\int c(\mathbf{x},\mathbf{y})\,d\pi(\mathbf{x},\mathbf{y})
$$

독립 결합 $\mu\otimes\nu$가 항상 들어 있으므로 $\Pi(\mu,\nu)$는 비지 않는다. 앞의 예에서는 독립 결합이 유일한 원소다.

두 분포가 유한한 점 위에 있으면 이 문제는 선형계획이 된다. $\mu=\sum_{i=1}^n a_i\delta_{\mathbf{x}_i}$, $\nu=\sum_{j=1}^m b_j\delta_{\mathbf{y}_j}$, $C_{ij}=c(\mathbf{x}_i,\mathbf{y}_j)$로 두고, $P_{ij}$를 $i$에서 $j$로 옮기는 질량이라 하자.

$$
\begin{aligned}
\mathrm{OT}(\mathbf{a},\mathbf{b})&=\min_{\mathbf{P}\in\Pi(\mathbf{a},\mathbf{b})}\langle\mathbf{C},\mathbf{P}\rangle,\qquad
\langle\mathbf{C},\mathbf{P}\rangle=\sum_{ij}C_{ij}P_{ij}\\
\Pi(\mathbf{a},\mathbf{b})&=\{\mathbf{P}\ge0:\ \mathbf{P}\mathbf{1}=\mathbf{a},\ \mathbf{P}^\top\mathbf{1}=\mathbf{b}\}
\end{aligned}
\tag{1}
$$

$\Pi(\mathbf{a},\mathbf{b})$는 닫혀 있고 유계이며 $\mathbf{a}\mathbf{b}^\top$을 포함한다. 연속함수인 비용은 이 집합에서 최솟값을 갖는다.

비용이 거리 $d$의 $p$제곱이고 $p\ge1$이면 **Wasserstein 거리**를 다음과 같이 정의한다. 일반 측도에서는 두 분포의 $p$차 모멘트가 유한하다고 가정한다.

$$
W_p(\mu,\nu)=\Big(\inf_{\pi\in\Pi(\mu,\nu)}\int d(\mathbf{x},\mathbf{y})^p\,d\pi\Big)^{1/p}
$$

이산 분포에서 거리의 조건을 확인하자. $\mathbf{P}$를 전치하면 반대 방향의 계획이 되므로 $W_p$는 대칭이다. 값이 0이면 $d>0$인 칸에 질량이 없으므로 두 분포가 같다. 삼각부등식은 두 계획을 이어 붙여 보인다. $\mathbf{P}\in\Pi(\mathbf{a},\mathbf{b})$와 $\mathbf{Q}\in\Pi(\mathbf{b},\mathbf{c})$를 각각 최적 계획이라 하고, $b_j>0$인 $j$에 대해 다음을 정의한다.

$$
R_{ijk}=\frac{P_{ij}Q_{jk}}{b_j}
$$

$\sum_kQ_{jk}=b_j$이므로 $\sum_kR_{ijk}=P_{ij}$다. 마찬가지로 $\sum_iR_{ijk}=Q_{jk}$다. 따라서 $S_{ik}=\sum_jR_{ijk}$는 $\Pi(\mathbf{a},\mathbf{c})$에 속한다. $b_j=0$인 $j$에서는 $P_{ij}=Q_{jk}=0$이라 빠뜨린 질량이 없다. 이제 비용을 비교한다.

$$
\begin{aligned}
W_p(\mathbf{a},\mathbf{c})
&\le\Big(\sum_{ijk}R_{ijk}\,d(\mathbf{x}_i,\mathbf{z}_k)^p\Big)^{1/p}
&&\text{(}\mathbf{S}\text{는 후보)}\\
&\le\Big(\sum_{ijk}R_{ijk}\,(d_{ij}+d_{jk})^p\Big)^{1/p}
&&\text{(}d\text{의 삼각부등식)}\\
&\le W_p(\mathbf{a},\mathbf{b})+W_p(\mathbf{b},\mathbf{c})
&&\text{(민코프스키)}
\end{aligned}
$$

$d_{ij}=d(\mathbf{x}_i,\mathbf{y}_j)$, $d_{jk}=d(\mathbf{y}_j,\mathbf{z}_k)$로 줄여 썼다. 민코프스키 부등식에 $p\ge1$이 필요하다.

## 쌍대 퍼텐셜과 Kantorovich-Rubinstein

식 (1)의 두 등식 제약에 승수 $\mathbf{f}\in\mathbb{R}^n$, $\mathbf{g}\in\mathbb{R}^m$을 붙인다. $\mathbf{P}\ge0$은 최소화 영역에 남겨 둔다.

$$
\begin{aligned}
L&=\langle\mathbf{C},\mathbf{P}\rangle+\mathbf{f}^\top(\mathbf{a}-\mathbf{P}\mathbf{1})
+\mathbf{g}^\top(\mathbf{b}-\mathbf{P}^\top\mathbf{1})\\
&=\mathbf{f}^\top\mathbf{a}+\mathbf{g}^\top\mathbf{b}
+\sum_{ij}P_{ij}\,(C_{ij}-f_i-g_j)
\end{aligned}
$$

$P_{ij}\ge0$에 대해 최소화하자. 괄호가 하나라도 음수이면 그 $P_{ij}$를 키워 $-\infty$로 보낼 수 있다. 괄호가 모두 0 이상이면 마지막 합의 최솟값은 0이다. 그래서 쌍대 문제는 다음과 같다.

$$
\max_{\mathbf{f},\mathbf{g}}\ \mathbf{f}^\top\mathbf{a}+\mathbf{g}^\top\mathbf{b}
\quad\text{단, 모든 }i,j\text{에서}\quad f_i+g_j\le C_{ij}
\tag{2}
$$

원문제가 실행 가능하고 최솟값이 유한한 선형계획이므로 강쌍대성이 성립한다. 상보성 조건에 따라 최적해에서 $P_{ij}>0$인 칸은 $f_i+g_j=C_{ij}$를 만족한다. 두 사실은 [라그랑주 쌍대와 KKT 조건](/posts/math-convex-duality/)의 결과다. $f_i$는 $i$에서 질량을 싣는 가격, $g_j$는 $j$에 내리는 가격으로 읽을 수 있다. 두 가격의 합은 직접 옮기는 비용을 넘지 못한다.

비용이 거리 자체인 $p=1$에서는 퍼텐셜이 하나로 줄어든다. 두 분포를 같은 점집합 위에 놓고(지지집합이 다르면 합집합을 쓰고 빈 곳의 질량을 0으로 둔다) $C_{ij}=d_{ij}$라 하자. 식 (2)의 제약을 만족하는 $(\mathbf{f},\mathbf{g})$에서 새 벡터를 만든다.

$$
h_i=\min_j\,(d_{ij}-g_j)
$$

세 가지를 차례로 확인한다.

- $f_i\le d_{ij}-g_j$가 모든 $j$에서 성립하므로 $f_i\le h_i$다.
- $j=i$를 넣으면 $h_i\le d_{ii}-g_i=-g_i$이므로 $g_i\le-h_i$다.
- $d_{ij}\le d_{ik}+d_{kj}$에서 $d_{ij}-g_j\le d_{ik}+(d_{kj}-g_j)$이다. 양변을 $j$로 최소화하면 $h_i\le d_{ik}+h_k$이므로 $\mathbf{h}$는 1-립시츠다.

$a_i,b_i\ge0$이므로 앞의 두 줄에서 $\mathbf{f}^\top\mathbf{a}+\mathbf{g}^\top\mathbf{b}\le\mathbf{h}^\top(\mathbf{a}-\mathbf{b})$가 나온다. 반대로 1-립시츠인 $\mathbf{h}$가 있으면 $h_i-h_j\le d_{ij}$이므로 $(\mathbf{h},-\mathbf{h})$가 식 (2)의 제약을 만족한다. 두 최댓값은 같다.

$$
W_1(\mathbf{a},\mathbf{b})=\max_{\mathbf{h}:\ \lvert h_i-h_j\rvert\le d_{ij}}\ \sum_ih_i\,(a_i-b_i)
\tag{3}
$$

이것이 Kantorovich-Rubinstein 공식이다. 1차 모멘트가 유한한 일반 측도에서는 $W_1=\sup_h\,\mathbb{E}_\mu[h]-\mathbb{E}_\nu[h]$이고, 상한은 [립시츠 상수](/posts/math-lipschitz/)가 1 이하인 함수에서 취한다. 유도에서 $d$의 삼각부등식과 $d_{ii}=0$을 썼으므로 제곱거리 비용에는 그대로 적용할 수 없다.

## 1차원과 가우시안의 닫힌 식

### 직선 위에서는 누적분포를 비교한다

점들을 $x_1<\dots<x_n$으로 정렬하고 $D_k=\sum_{i\le k}(a_i-b_i)$라 하자. $D_k$는 두 누적분포의 차이 $F-G$를 구간 $[x_k,x_{k+1})$에서 읽은 값이다. $D_0=D_n=0$이고 $a_i-b_i=D_i-D_{i-1}$이므로 식 (3)의 합을 부분합으로 바꿀 수 있다.

$$
\begin{aligned}
\sum_{i=1}^nh_i(D_i-D_{i-1})
&=-\sum_{k=1}^{n-1}(h_{k+1}-h_k)\,D_k
&&\text{(부분합)}\\
&\le\sum_{k=1}^{n-1}(x_{k+1}-x_k)\,\lvert D_k\rvert
&&\text{(1-립시츠)}
\end{aligned}
$$

$h_{k+1}-h_k=-\operatorname{sign}(D_k)(x_{k+1}-x_k)$로 고르면 등호가 된다. 직선에서는 이웃한 점 사이의 기울기가 모두 $\pm1$ 또는 0이면 전체도 1-립시츠이므로 이 선택은 허용된다. 따라서 다음을 얻는다.

$$
W_1(\mu,\nu)=\int_{-\infty}^{\infty}\lvert F(x)-G(x)\rvert\,dx
\tag{4}
$$

$\lvert D_k\rvert$는 구간 $[x_k,x_{k+1}]$을 반드시 건너야 하는 순질량이다. 구간을 트리의 간선으로 바꾸고 $D_k$를 부분트리의 질량 차이로 바꾸면 같은 논리로 트리 위의 $W_1$이 나온다.

$p\ge1$인 일반 비용에서는 교환 논법을 쓴다. $x_1\le x_2$, $y_1\le y_2$이면 다음이 성립한다.

$$
\lvert x_1-y_1\rvert^p+\lvert x_2-y_2\rvert^p
\le\lvert x_1-y_2\rvert^p+\lvert x_2-y_1\rvert^p
$$

네 차이 중 가장 작은 것은 $A=x_1-y_2$, 가장 큰 것은 $B=x_2-y_1$이다. $x_1-y_1$은 둘 사이에 있으므로 어떤 $\theta\in[0,1]$에 대해 $\theta A+(1-\theta)B$로 쓸 수 있다. $(x_1-y_1)+(x_2-y_2)=A+B$이므로 $x_2-y_2=(1-\theta)A+\theta B$다. 볼록함수 $\lvert z\rvert^p$에 두 볼록결합을 각각 넣고 더하면 부등식이 된다.

질량이 $1/N$씩인 $N$개 점끼리의 문제에서는 최적해 중 하나가 순열이다. 이중확률행렬 다면체의 꼭짓점이 순열행렬이라는 Birkhoff 정리에서 나온다. 순서가 뒤집힌 이웃 쌍을 바꾸면 위 부등식 때문에 비용은 늘지 않고 뒤집힌 쌍의 수는 하나 줄어든다. 유한 번 반복하면 정렬된 짝짓기에 도달하므로, 작은 것부터 순서대로 짝지으면 최적이다.

일반 분포에서는 $p$차 모멘트가 유한하다고 가정하고, 분위수 함수 $F^{-1}(s)=\inf\{x:F(x)\ge s\}$로 적는다.

$$
W_p^p(\mu,\nu)=\int_0^1\lvert F^{-1}(s)-G^{-1}(s)\rvert^p\,ds
\tag{5}
$$

먼저 좌변이 우변 이하임을 보인다. $U$가 $(0,1)$에서 균등하다고 하자. $F^{-1}(U)\le x$는 $U\le F(x)$와 같은 사건이므로 $F^{-1}(U)\sim\mu$다. 같은 이유로 $G^{-1}(U)\sim\nu$다. 따라서 $(F^{-1}(U),G^{-1}(U))$의 분포는 $\Pi(\mu,\nu)$에 속하고, 그 비용이 식 (5)의 우변이다.

반대 방향은 정렬 짝짓기의 최적성을 표본에 적용해 얻는다. 임의의 $\pi\in\Pi(\mu,\nu)$에서 독립 표본 $(X_i,Y_i)$를 $N$개 뽑고, $X_i$들과 $Y_i$들의 경험 누적분포를 $F_N,G_N$이라 하자. $F_N^{-1}$은 구간 $(\frac{i-1}N,\frac iN]$에서 $i$번째로 작은 $X$ 값을 가지므로, 아래 식의 좌변은 정렬 짝짓기의 비용이다. 우변은 뽑힌 순서대로 짝지은 비용이다.

$$
\int_0^1\lvert F_N^{-1}(s)-G_N^{-1}(s)\rvert^p\,ds
\le\frac1N\sum_{i=1}^N\lvert X_i-Y_i\rvert^p
$$

이제 $N\to\infty$로 보낸다.

- 우변: $\lvert x-y\rvert^p\le2^{p-1}(\lvert x\rvert^p+\lvert y\rvert^p)$이고 $p$차 모멘트가 유한하므로 비용은 적분 가능하다. 큰 수의 법칙에 따라 우변은 거의 확실히 $\int\lvert x-y\rvert^p\,d\pi$로 수렴한다.
- 좌변: Glivenko-Cantelli 정리에 따라 $F_N,G_N$은 거의 확실히 $F,G$로 균등수렴한다. 그러면 분위수 함수는 $F^{-1},G^{-1}$이 연속인 점에서 수렴한다. 단조함수의 불연속점은 많아야 가산 개이므로 거의 모든 $s$에서 수렴한다.

피적분함수가 0 이상이므로 파투 보조정리를 쓸 수 있다.

$$
\begin{aligned}
\int_0^1\lvert F^{-1}-G^{-1}\rvert^p\,ds
&\le\liminf_{N\to\infty}\int_0^1\lvert F_N^{-1}-G_N^{-1}\rvert^p\,ds
&&\text{(파투)}\\
&\le\int\lvert x-y\rvert^p\,d\pi
&&\text{(앞의 부등식)}
\end{aligned}
$$

$\pi$는 임의의 결합이었으므로 오른쪽에서 $\pi$에 대한 하한을 취하면 식 (5)의 우변이 $W_p^p$ 이하다. 두 방향을 합치면 등식이 되고, 같은 분위수끼리 짝짓는 결합이 최적이다.

1차원 가우시안의 분위수는 $F^{-1}(s)=m_1+\sigma_1\Phi^{-1}(s)$이다. $\Phi$는 표준정규 누적분포다. $z=\Phi^{-1}(s)$로 치환하면 $z\sim\mathcal{N}(0,1)$에 대한 기댓값이 된다.

$$
W_2^2=\mathbb{E}\big[(m_1-m_2+(\sigma_1-\sigma_2)z)^2\big]
=(m_1-m_2)^2+(\sigma_1-\sigma_2)^2
$$

### 다변량 가우시안은 공분산만의 문제가 된다

$\mu=\mathcal{N}(\mathbf{m}_1,\boldsymbol{\Sigma}_1)$, $\nu=\mathcal{N}(\mathbf{m}_2,\boldsymbol{\Sigma}_2)$이고 두 공분산이 양의 정부호라 하자. 결합 $(\mathbf{x},\mathbf{y})$의 교차 공분산을 $\mathbf{S}=\operatorname{Cov}(\mathbf{x},\mathbf{y})$로 두고 제곱을 전개한다.

$$
\mathbb{E}\lVert\mathbf{x}-\mathbf{y}\rVert^2
=\lVert\mathbf{m}_1-\mathbf{m}_2\rVert^2
+\operatorname{tr}(\boldsymbol{\Sigma}_1+\boldsymbol{\Sigma}_2)-2\operatorname{tr}\mathbf{S}
$$

비용은 $\mathbf{S}$에만 의존하므로 $\operatorname{tr}\mathbf{S}$를 최대화하면 된다. 가능한 $\mathbf{S}$는 전체 공분산이 양의 준정부호라는 조건으로 제한된다. 블록 소거로 이 조건을 바꾼다.

$$
\mathbf{L}^\top
\begin{pmatrix}\boldsymbol{\Sigma}_1&\mathbf{S}\\ \mathbf{S}^\top&\boldsymbol{\Sigma}_2\end{pmatrix}
\mathbf{L}
=\begin{pmatrix}\boldsymbol{\Sigma}_1&\mathbf{0}\\ \mathbf{0}&\boldsymbol{\Sigma}_2-\mathbf{S}^\top\boldsymbol{\Sigma}_1^{-1}\mathbf{S}\end{pmatrix},
\quad
\mathbf{L}=\begin{pmatrix}\mathbf{I}&-\boldsymbol{\Sigma}_1^{-1}\mathbf{S}\\ \mathbf{0}&\mathbf{I}\end{pmatrix}
$$

$\mathbf{L}$이 가역이므로 조건은 $\boldsymbol{\Sigma}_2-\mathbf{S}^\top\boldsymbol{\Sigma}_1^{-1}\mathbf{S}\succeq0$과 같다. $\mathbf{S}=\boldsymbol{\Sigma}_1^{1/2}\mathbf{M}\boldsymbol{\Sigma}_2^{1/2}$로 두면 이 식은 $\boldsymbol{\Sigma}_2^{1/2}(\mathbf{I}-\mathbf{M}^\top\mathbf{M})\boldsymbol{\Sigma}_2^{1/2}\succeq0$, 곧 $\lVert\mathbf{M}\rVert_2\le1$이 된다.

이제 $\mathbf{A}=\boldsymbol{\Sigma}_2^{1/2}\boldsymbol{\Sigma}_1^{1/2}$로 두고 [특잇값 분해](/posts/math-svd-low-rank/) $\mathbf{A}=\sum_i\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$을 쓴다.

$$
\begin{aligned}
\operatorname{tr}\mathbf{S}&=\operatorname{tr}(\mathbf{M}\mathbf{A})
&&\text{(순환 성질)}\\
&=\sum_i\sigma_i\,\mathbf{v}_i^\top\mathbf{M}\mathbf{u}_i
\le\sum_i\sigma_i
&&\text{(}\lVert\mathbf{M}\rVert_2\le1\text{)}\\
&=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})^{1/2}
=\operatorname{tr}(\boldsymbol{\Sigma}_1^{1/2}\boldsymbol{\Sigma}_2\boldsymbol{\Sigma}_1^{1/2})^{1/2}
\end{aligned}
$$

이 상한에 도달하는 결합도 있다. $\mathbf{B}=(\boldsymbol{\Sigma}_1^{1/2}\boldsymbol{\Sigma}_2\boldsymbol{\Sigma}_1^{1/2})^{1/2}$로 두고 다음 선형 사상을 쓴다.

$$
T(\mathbf{x})=\mathbf{m}_2+\boldsymbol{\Sigma}_1^{-1/2}\mathbf{B}\,\boldsymbol{\Sigma}_1^{-1/2}(\mathbf{x}-\mathbf{m}_1)
$$

$T(\mathbf{x})$의 공분산은 $\boldsymbol{\Sigma}_1^{-1/2}\mathbf{B}^2\boldsymbol{\Sigma}_1^{-1/2}=\boldsymbol{\Sigma}_2$이므로 $T_\sharp\mu=\nu$다. 교차 공분산의 대각합은 $\operatorname{tr}(\boldsymbol{\Sigma}_1^{1/2}\mathbf{B}\boldsymbol{\Sigma}_1^{-1/2})=\operatorname{tr}\mathbf{B}$로 상한과 같다. 이 경우에는 칸토로비치 문제의 해가 몽주 사상으로 주어진다.

$$
W_2^2=\lVert\mathbf{m}_1-\mathbf{m}_2\rVert^2
+\operatorname{tr}\big(\boldsymbol{\Sigma}_1+\boldsymbol{\Sigma}_2
-2(\boldsymbol{\Sigma}_1^{1/2}\boldsymbol{\Sigma}_2\boldsymbol{\Sigma}_1^{1/2})^{1/2}\big)
\tag{6}
$$

$\boldsymbol{\Sigma}_1\boldsymbol{\Sigma}_2=\boldsymbol{\Sigma}_2\boldsymbol{\Sigma}_1$이면 대각합 항이 $\lVert\boldsymbol{\Sigma}_1^{1/2}-\boldsymbol{\Sigma}_2^{1/2}\rVert_F^2$로 줄어든다. 교환하지 않는 공분산에 이 짧은 식을 쓰면 값이 틀린다. 상한 유도에는 평균과 공분산만 썼으므로, 가우시안이 아닌 분포에 식 (6)을 적용하면 일반적으로 $W_2^2$의 하한이 된다.

## 엔트로피 항이 해를 대각 스케일링으로 만든다

일반적인 비용의 식 (1)은 선형계획으로 풀어야 한다. 여기에 $\varepsilon>0$을 곱한 음의 엔트로피를 더한다. $0\log0=0$으로 약속한다.

$$
\min_{\mathbf{P}\in\Pi(\mathbf{a},\mathbf{b})}\
\langle\mathbf{C},\mathbf{P}\rangle+\varepsilon\sum_{ij}P_{ij}(\log P_{ij}-1)
\tag{7}
$$

$H(\mathbf{P})=-\sum_{ij}P_{ij}\log P_{ij}$로 쓰면 $\sum_{ij}P_{ij}=1$이므로 목적함수는 $\langle\mathbf{C},\mathbf{P}\rangle-\varepsilon H(\mathbf{P})-\varepsilon$이다. $-1$은 미분을 간단하게 만드는 상수일 뿐 해를 바꾸지 않는다. 리뷰의 $\lambda$나 역온도 $\beta$는 $1/\varepsilon$에 해당한다.

$x\log x-x$는 $x\ge0$에서 순볼록이고 $\Pi(\mathbf{a},\mathbf{b})$는 볼록 콤팩트 집합이므로 해 $\mathbf{P}_\varepsilon$은 존재하고 유일하다. 모든 $a_i,b_j$가 양수이면 해의 모든 칸도 양수다. 만약 $P_{ij}=0$인 칸이 있다면 $(1-t)\mathbf{P}_\varepsilon+t\,\mathbf{a}\mathbf{b}^\top$으로 조금 움직여 보자. 그 칸의 엔트로피 항은 $\varepsilon\,ta_ib_j(\log(ta_ib_j)-1)$이고, $t\to0^+$에서 기울기가 $-\infty$다. 양수인 칸의 기울기는 유한하므로 목적함수가 줄어든다. 이는 최적성에 모순이다.

따라서 $\mathbf{P}\ge0$ 제약은 작동하지 않고 등식 제약의 승수만 남는다. 라그랑지안을 $P_{ij}$로 미분한다.

$$
\begin{aligned}
0&=C_{ij}+\varepsilon\log P_{ij}-f_i-g_j\\
P_{ij}&=\exp\big((f_i+g_j-C_{ij})/\varepsilon\big)
=u_i\,K_{ij}\,v_j
\end{aligned}
\tag{8}
$$

여기서 $u_i=e^{f_i/\varepsilon}$, $K_{ij}=e^{-C_{ij}/\varepsilon}$, $v_j=e^{g_j/\varepsilon}$다. 로그의 미분이 비용과 두 승수를 지수 안의 합으로 만들고, 지수함수가 그 합을 곱으로 나눈다. 미지수는 $nm$개에서 $n+m$개로 줄어든다. $\mathbf{f}$에 상수를 더하고 $\mathbf{g}$에서 같은 상수를 빼도 $\mathbf{P}$는 같다.

식 (8)에서 $\varepsilon\log P_{ij}=f_i+g_j-C_{ij}$다. 이를 라그랑지안에 넣으면 $\langle\mathbf{C},\mathbf{P}\rangle$과 $\mathbf{f}^\top\mathbf{P}\mathbf{1}$, $\mathbf{g}^\top\mathbf{P}^\top\mathbf{1}$이 모두 상쇄되어 쌍대 목적함수가 나온다.

$$
\max_{\mathbf{f},\mathbf{g}}\ \mathbf{f}^\top\mathbf{a}+\mathbf{g}^\top\mathbf{b}
-\varepsilon\sum_{ij}\exp\big((f_i+g_j-C_{ij})/\varepsilon\big)
\tag{9}
$$

식 (2)의 딱딱한 제약 $f_i+g_j\le C_{ij}$가 지수 벌점으로 바뀐 꼴이다.

남은 일은 두 주변합 조건을 맞추는 것이다. 식 (8)을 넣으면 $u_i(\mathbf{K}\mathbf{v})_i=a_i$, $v_j(\mathbf{K}^\top\mathbf{u})_j=b_j$가 된다. 한쪽을 고정하면 다른 쪽이 바로 풀린다. $\oslash$는 원소별 나눗셈이다.

$$
\mathbf{u}\leftarrow\mathbf{a}\oslash(\mathbf{K}\mathbf{v}),\qquad
\mathbf{v}\leftarrow\mathbf{b}\oslash(\mathbf{K}^\top\mathbf{u})
\tag{10}
$$

이것이 Sinkhorn 반복이다. 식 (9)를 $f_i$로 미분해 0으로 두어도 $a_i=\sum_jP_{ij}$가 나오므로, 이 반복은 쌍대 목적함수를 $\mathbf{f}$와 $\mathbf{g}$에 대해 번갈아 정확히 최대화하는 좌표 상승이기도 하다. $K_{ij}>0$이고 $\mathbf{v}$의 초깃값이 양수이면 분모는 0이 되지 않는다.

## 반복이 수렴하는 속도

### 한 번의 갱신은 퍼텐셜의 폭을 줄인다

$\mathbf{f}$의 갱신을 퍼텐셜로 쓰면 $\mathbf{f}=\varepsilon\log\mathbf{a}+S(\mathbf{g})$다.

$$
S(\mathbf{g})_i=-\varepsilon\log\sum_j\exp\big((g_j-C_{ij})/\varepsilon\big)
$$

상수를 더하는 자유도를 무시하기 위해 오차를 $\operatorname{osc}(\mathbf{z})=\max_iz_i-\min_iz_i$로 잰다. $S$를 미분하면 $\partial S_i/\partial g_j=-W_{ij}$이고, $W_{ij}$는 행마다 합이 1인 [소프트맥스](/posts/math-softmax-temperature/)다.

$$
W_{ij}=\frac{K_{ij}e^{g_j/\varepsilon}}{\sum_lK_{il}e^{g_l/\varepsilon}}
$$

**1단계.** $\mathbf{W}$의 두 행을 $\mathbf{p},\mathbf{q}$라 하고 $\delta=\sum_j\max(p_j-q_j,0)$으로 두자. 둘 다 합이 1이므로 $p_j<q_j$인 쪽의 차이 합도 $\delta$다. 따라서 다음이 성립한다.

$$
\sum_j(p_j-q_j)z_j\le\delta\max_jz_j-\delta\min_jz_j=\delta\operatorname{osc}(\mathbf{z})
$$

모든 행 쌍에서 $\delta\le\kappa$이면 $\operatorname{osc}(\mathbf{W}\mathbf{z})\le\kappa\operatorname{osc}(\mathbf{z})$다.

**2단계.** $\delta$의 상한을 구한다. 두 행의 비 $p_j/q_j$의 최솟값과 최댓값을 $r_{\min}$, $r_{\max}$라 하자. 정규화 상수와 $e^{g_j/\varepsilon}$는 두 비를 나눌 때 상쇄되므로 $\mathbf{g}$와 무관한 상한이 있다.

$$
\frac{r_{\max}}{r_{\min}}\le\theta:=\max_{i,j,l,m}\frac{K_{il}K_{jm}}{K_{jl}K_{im}}
=e^{\Delta/\varepsilon},\quad
\Delta=\max_{i,j,l,m}(C_{jl}+C_{im}-C_{il}-C_{jm})
$$

$p_j\ge q_j$인 첨자의 집합을 $J$라 하고, 두 행이 $J$에 주는 질량을 $\alpha=\sum_{j\in J}p_j$, $\beta=\sum_{j\in J}q_j$로 두면 $\delta=\alpha-\beta$다. $\delta=0$이면 보일 것이 없다. $\delta>0$이면 $0<\beta<\alpha<1$이다. $\alpha\le r_{\max}\beta$이고 $1-\alpha\ge r_{\min}(1-\beta)$이므로 오즈비가 $\theta$를 넘지 못한다.

$$
\frac{\alpha/(1-\alpha)}{\beta/(1-\beta)}\le\frac{r_{\max}}{r_{\min}}\le\theta
$$

$\alpha$의 로짓을 $\ell$, $\beta$의 로짓을 $\ell-L$로 쓰면 $0<L\le\log\theta$다. 시그모이드가 $\frac12(1+\tanh(\ell/2))$임을 쓴다.

$$
\begin{aligned}
\delta&=\tfrac12\big[\tanh\tfrac{\ell}{2}-\tanh\tfrac{\ell-L}{2}\big]\\
&=\frac{\sinh(L/2)}{\cosh(\ell-L/2)+\cosh(L/2)}
&&\text{(합차 공식)}\\
&\le\frac{\sinh(L/2)}{1+\cosh(L/2)}=\tanh\frac L4
&&\text{(}\cosh\ge1\text{)}
\end{aligned}
$$

$\tanh$는 증가함수이므로 $\delta\le\kappa$이고, $\kappa$는 다음과 같다.

$$
\kappa=\tanh\frac{\Delta}{4\varepsilon}=\frac{\sqrt\theta-1}{\sqrt\theta+1}<1
\tag{11}
$$

**3단계.** 임의의 두 퍼텐셜 $\mathbf{g},\mathbf{g}'$에 미적분의 기본정리를 쓴다.

$$
S(\mathbf{g})-S(\mathbf{g}')
=-\int_0^1\mathbf{W}\big(\mathbf{g}'+s(\mathbf{g}-\mathbf{g}')\big)(\mathbf{g}-\mathbf{g}')\,ds
$$

$\operatorname{osc}$는 볼록하고 양의 상수배와 교환되므로 적분 안으로 넣을 수 있다. 결과는 $\operatorname{osc}(S(\mathbf{g})-S(\mathbf{g}'))\le\kappa\operatorname{osc}(\mathbf{g}-\mathbf{g}')$다. $\theta$는 $\mathbf{K}$를 전치해도 같으므로 $\mathbf{g}$의 갱신도 같은 비율로 줄어든다. 최적 퍼텐셜 $(\mathbf{f}^\ast,\mathbf{g}^\ast)$는 두 갱신의 고정점이다. 따라서 $\mathbf{u}$와 $\mathbf{v}$를 한 번씩 갱신한 한 회마다 오차는 $\kappa^2$배 이하가 된다.

$$
\operatorname{osc}(\mathbf{g}^{(k)}-\mathbf{g}^\ast)
\le\kappa^{2k}\operatorname{osc}(\mathbf{g}^{(0)}-\mathbf{g}^\ast)
$$

$\varepsilon$이 $\Delta$보다 훨씬 작으면 $1-\kappa^2\approx4e^{-\Delta/(2\varepsilon)}$이다. 보장되는 감소량이 지수적으로 작아진다. 이는 최악의 경우에 대한 상한이므로 실제 반복은 더 빠를 수 있다.

### 2×2 문제를 손으로 풀기

점 0과 1 위에 $\mathbf{a}=(\frac34,\frac14)$, $\mathbf{b}=(\frac56,\frac16)$을 두고 비용은 거리로 잡는다. $\varepsilon=1/\log2$로 고르면 $e^{-1/\varepsilon}=\frac12$이 되어 분수로 계산할 수 있다.

$$
\mathbf{C}=\begin{pmatrix}0&1\\1&0\end{pmatrix},\qquad
\mathbf{K}=\begin{pmatrix}1&\frac12\\[2pt]\frac12&1\end{pmatrix}
$$

$\mathbf{v}^{(0)}=(1,1)$에서 시작한 첫 회는 다음과 같다.

$$
\begin{aligned}
\mathbf{K}\mathbf{v}^{(0)}&=(\tfrac32,\tfrac32),
&\mathbf{u}^{(1)}&=(\tfrac12,\tfrac16)\\
\mathbf{K}^\top\mathbf{u}^{(1)}&=(\tfrac7{12},\tfrac5{12}),
&\mathbf{v}^{(1)}&=(\tfrac{10}7,\tfrac25)
\end{aligned}
$$

이때 계획은 $P_{11}=\frac57$, $P_{12}=\frac1{10}$, $P_{21}=\frac5{42}$, $P_{22}=\frac1{15}$이다. 열 합은 $(\frac56,\frac16)$으로 정확하지만 행 합은 $(\frac{57}{70},\frac{13}{70})$으로 아직 $\mathbf{a}$와 다르다. 둘째 회에서는 $\mathbf{K}\mathbf{v}^{(1)}=(\frac{57}{35},\frac{39}{35})$이므로 $\mathbf{u}^{(2)}=(\frac{35}{76},\frac{35}{156})$이다.

극한은 직접 구할 수 있다. 주변합을 맞춘 계획은 미지수 $p=P_{11}$ 하나로 정해진다. 식 (8)의 꼴에서는 $u,v$가 상쇄되어 $P_{11}P_{22}/(P_{12}P_{21})=K_{11}K_{22}/(K_{12}K_{21})=4$이다.

$$
p\,(p-\tfrac7{12})=4\,(\tfrac34-p)(\tfrac56-p)
\ \Longrightarrow\ 12p^2-23p+10=0
$$

근은 $\frac23$과 $\frac54$이고, $p\le\frac34$이므로 $p=\frac23$이다.

$$
\mathbf{P}_\varepsilon=\frac1{12}\begin{pmatrix}8&1\\2&1\end{pmatrix},\qquad
\langle\mathbf{C},\mathbf{P}_\varepsilon\rangle=\frac14
$$

$u_1:u_2=2:1$, $v_1:v_2=4:1$이다. 오차를 $e_k=\operatorname{osc}(\log\mathbf{v}^{(k)}-\log\mathbf{v}^\ast)$로 재면 $\lvert\log(v_1/v_2)-\log4\rvert$와 같다.

| 회 | $\mathbf{u}$ | $\mathbf{v}$ | $v_1/v_2$ | $e_k$ | $e_k/e_{k-1}$ |
|---|---|---|---|---|---|
| 0 | | $(1,1)$ | $1$ | 1.3863 | |
| 1 | $(\frac12,\frac16)$ | $(\frac{10}7,\frac25)$ | $\frac{25}7$ | 0.1133 | 0.0817 |
| 2 | $(\frac{35}{76},\frac{35}{156})$ | $(\frac{988}{679},\frac{988}{2695})$ | $\frac{385}{97}$ | 0.0078 | 0.0685 |

$\Delta=2$이므로 $\theta=e^{2\log2}=4$, $\kappa=\frac{2-1}{2+1}=\frac13$이다. 한 회의 감소 비율은 상한 $\kappa^2=\frac19\approx0.1111$보다 작다.

### 작은 ε에서는 로그로 계산한다

$C_{ij}/\varepsilon$이 크면 $K_{ij}$가 부동소수점에서 0으로 내려간다. 지수 $-z$에서 $z$가 대략 745를 넘으면 배정밀도로, 104를 넘으면 단정밀도로 $e^{-z}$를 표현할 수 없다. 코사인 거리의 최댓값 2와 $\varepsilon=10^{-2}$를 넣으면 $z=200$이어서 단정밀도에서는 이미 0이다. 한 행이 모두 0이 되면 $\mathbf{K}\mathbf{v}$로 나눌 수 없다.

식 (10)에 로그를 취하고 퍼텐셜로 쓰면 이 문제를 피할 수 있다. $\operatorname{LSE}_j(z_j)=\log\sum_je^{z_j}$다.

$$
\begin{aligned}
f_i&\leftarrow\varepsilon\log a_i-\varepsilon\operatorname{LSE}_j\big((g_j-C_{ij})/\varepsilon\big)\\
g_j&\leftarrow\varepsilon\log b_j-\varepsilon\operatorname{LSE}_i\big((f_i-C_{ij})/\varepsilon\big)
\end{aligned}
\tag{12}
$$

$\operatorname{LSE}$는 최댓값 $M=\max_jz_j$를 빼고 $M+\log\sum_je^{z_j-M}$으로 계산한다. 합 안에 $e^0=1$이 반드시 있으므로 로그 안이 0이 되지 않는다. 대신 반복마다 지수와 로그를 새로 계산해야 해서 행렬·벡터곱보다 비싸다.

$\varepsilon\to0$이면 $-\varepsilon\operatorname{LSE}_j((g_j-C_{ij})/\varepsilon)$는 $\min_j(C_{ij}-g_j)$로 간다. 식 (3)을 유도할 때 쓴 $h_i$와 같은 연산이다. 식 (12)는 그 최솟값을 매끄럽게 만든 것이다.

## 정규화가 답을 바꾸는 양

$\mathbf{P}_\varepsilon$은 $\Pi(\mathbf{a},\mathbf{b})$에 속하므로 수송 비용은 $\mathrm{OT}$ 이상이다. 위쪽 한계는 최적성에서 나온다. 식 (1)의 최적 계획을 $\mathbf{P}^\ast$라 하고 식 (7)의 값을 비교한다.

$$
\begin{aligned}
\langle\mathbf{C},\mathbf{P}_\varepsilon\rangle-\varepsilon H(\mathbf{P}_\varepsilon)
&\le\langle\mathbf{C},\mathbf{P}^\ast\rangle-\varepsilon H(\mathbf{P}^\ast)\\
\langle\mathbf{C},\mathbf{P}_\varepsilon\rangle-\mathrm{OT}
&\le\varepsilon\big(H(\mathbf{P}_\varepsilon)-H(\mathbf{P}^\ast)\big)
\end{aligned}
$$

결합 엔트로피는 독립일 때 가장 커서 $H(\mathbf{P}_\varepsilon)\le H(\mathbf{a})+H(\mathbf{b})$이고, 각 주변 엔트로피보다 작을 수 없어 $H(\mathbf{P}^\ast)\ge\max(H(\mathbf{a}),H(\mathbf{b}))$이다. 첫 부등식은 [KL 발산](/posts/math-kl-divergence/) $D_{\mathrm{KL}}(\mathbf{P}\,\Vert\,\mathbf{a}\mathbf{b}^\top)\ge0$과 같은 말이다. 두 부등식을 넣는다.

$$
0\le\langle\mathbf{C},\mathbf{P}_\varepsilon\rangle-\mathrm{OT}
\le\varepsilon\min\big(H(\mathbf{a}),H(\mathbf{b})\big)
\tag{13}
$$

비용은 $\varepsilon$에 대해 감소하지도 않는다. $\varepsilon_1<\varepsilon_2$의 해를 $\mathbf{P}_1,\mathbf{P}_2$라 하고 각자의 최적성 부등식을 적는다.

$$
\begin{aligned}
\langle\mathbf{C},\mathbf{P}_1\rangle-\varepsilon_1H(\mathbf{P}_1)
&\le\langle\mathbf{C},\mathbf{P}_2\rangle-\varepsilon_1H(\mathbf{P}_2)\\
\langle\mathbf{C},\mathbf{P}_2\rangle-\varepsilon_2H(\mathbf{P}_2)
&\le\langle\mathbf{C},\mathbf{P}_1\rangle-\varepsilon_2H(\mathbf{P}_1)
\end{aligned}
$$

둘을 더하면 $(\varepsilon_2-\varepsilon_1)(H(\mathbf{P}_1)-H(\mathbf{P}_2))\le0$이므로 $H(\mathbf{P}_1)\le H(\mathbf{P}_2)$다. 이를 첫 줄에 넣으면 $\langle\mathbf{C},\mathbf{P}_1\rangle\le\langle\mathbf{C},\mathbf{P}_2\rangle$이다. $\varepsilon\to\infty$에서는 엔트로피가 가장 큰 $\mathbf{a}\mathbf{b}^\top$으로 간다. 2×2 예에서 $W_1=\lvert\frac34-\frac56\rvert=\frac1{12}$, 정규화 해의 비용은 $\frac14$, 독립 결합의 비용은 $\frac13$으로 이 순서를 따른다.

### 자기 자신과의 비용이 0이 아니다

$\mathbf{a}=\mathbf{b}=(\frac12,\frac12)$이고 두 점의 거리가 1이면 대칭성 때문에 $P_{11}=P_{22}=p$, $P_{12}=P_{21}=\frac12-p$다. 식 (8)에서 $p/(\frac12-p)=e^{1/\varepsilon}$이므로 비용은 다음과 같다.

$$
\langle\mathbf{C},\mathbf{P}_\varepsilon\rangle=1-2p=\frac1{1+e^{1/\varepsilon}}>0
$$

$W_1(\mathbf{a},\mathbf{a})=0$과 다르다. 모든 칸이 양수라는 성질 때문에 제자리에 둘 수 있는 질량도 일부 옮긴다.

이 편향은 분포를 학습할 때 최적점을 옮긴다. 비용 $(x-y)^2$에서 $\mu=\mathcal{N}(0,\sigma^2)$를 고정하고 $\nu=\mathcal{N}(0,\tau^2)$의 $\tau^2$를 고른다고 하자. 벌점은 $\varepsilon D_{\mathrm{KL}}(\pi\,\Vert\,\mu\otimes\nu)$로 둔다. 공분산이 같은 결합 중에서는 가우시안의 미분 엔트로피가 가장 커 벌점이 가장 작으므로, 교차 공분산 $s$만 찾으면 된다.

$$
J(s,\tau^2)=\sigma^2+\tau^2-2s
-\frac\varepsilon2\log\Big(1-\frac{s^2}{\sigma^2\tau^2}\Big)
$$

$s$로 미분해 0으로 두면 $\varepsilon s=2(\sigma^2\tau^2-s^2)$이고, 양의 근은 다음과 같다.

$$
s=-\frac\varepsilon4+\sqrt{\frac{\varepsilon^2}{16}+\sigma^2\tau^2}
$$

최적 $s$에서는 $\partial J/\partial s=0$이므로 $\tau^2$에 대한 미분은 $s$를 고정하고 계산해도 된다.

$$
\frac{\partial J}{\partial\tau^2}
=1-\frac{\varepsilon s^2}{2\tau^2(\sigma^2\tau^2-s^2)}
=1-\frac{s}{\tau^2}
$$

둘째 등호에서 $\varepsilon s=2(\sigma^2\tau^2-s^2)$를 썼다. 따라서 $s=\tau^2$이고, 이를 $s$의 방정식에 넣으면 $\tau^2=\sigma^2-\varepsilon/2$다($\varepsilon<2\sigma^2$일 때). 목표와 같은 분산이 아니라 $\varepsilon/2$만큼 좁은 가우시안이 최적이 된다.

자기 비용을 빼는 Sinkhorn 발산은 이 편향을 줄이는 방법이다.

$$
\mathrm{SD}_\varepsilon(\mathbf{a},\mathbf{b})=\mathrm{OT}_\varepsilon(\mathbf{a},\mathbf{b})
-\tfrac12\mathrm{OT}_\varepsilon(\mathbf{a},\mathbf{a})-\tfrac12\mathrm{OT}_\varepsilon(\mathbf{b},\mathbf{b})
$$

$\mathrm{OT}_\varepsilon$은 KL 벌점을 포함한 최솟값이다. $\mathbf{a}=\mathbf{b}$이면 정의에서 바로 0이 된다. 0 이상이라는 성질에는 $e^{-c/\varepsilon}$가 양의 정부호 커널이라는 등의 추가 조건이 필요하며, 여기서는 증명하지 않는다.

### 선형계획과 일반 최적화로 확인하기

아래 코드는 직선 위의 두 이산 분포에서 식 (4)와 선형계획을 비교한다. 이어서 식 (12)로 구한 계획을, 식 (9)를 BFGS로 직접 최대화해 얻은 계획과 비교한다.

```python
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp

rng = np.random.default_rng(0)
n, m = 8, 10
x, y = rng.normal(0.0, 1.0, n), rng.normal(1.0, 0.5, m)
a, b = rng.dirichlet(np.full(n, 3.0)), rng.dirichlet(np.full(m, 3.0))
C = np.abs(x[:, None] - y[None, :])

def sinkhorn(eps, iters=3000):
    g = np.zeros(m)
    for _ in range(iters):
        f = eps * (np.log(a) - logsumexp((g - C) / eps, axis=1))
        g = eps * (np.log(b) - logsumexp((f[:, None] - C) / eps, axis=0))
    return np.exp((f[:, None] + g - C) / eps)

# 선형계획: 행 합 n개, 열 합 m개 제약 중 하나는 중복이라 뺀다
A = np.vstack([np.kron(np.eye(n), np.ones(m)), np.kron(np.ones(n), np.eye(m))])
lp = linprog(C.ravel(), A_eq=A[:-1], b_eq=np.concatenate([a, b])[:-1])

# 1차원 누적분포 공식
z = np.sort(np.concatenate([x, y]))
D = np.array([a[x <= t].sum() - b[y <= t].sum() for t in z[:-1]])
w1 = np.sum(np.abs(D) * np.diff(z))

def neg_dual(h, eps):
    f, g = h[:n], h[n:]
    P = np.exp((f[:, None] + g - C) / eps)
    grad = np.concatenate([P.sum(1) - a, P.sum(0) - b])
    return eps * P.sum() - f @ a - g @ b, grad

big, small = 0.5, 0.05
P_big, P_small = sinkhorn(big), sinkhorn(small)
h = minimize(neg_dual, np.zeros(n + m), args=(big,), jac=True,
             method="BFGS", options={"gtol": 1e-9}).x
P_bfgs = np.exp((h[:n, None] + h[n:] - C) / big)

print(f"W1 (linear program)      {lp.fun:.6f}")
print(f"W1 (CDF formula)         {w1:.6f}")
print(f"<C,P> at eps=0.05        {np.sum(C * P_small):.6f}")
print(f"<C,P> at eps=0.5         {np.sum(C * P_big):.6f}")
print(f"max |P_sink - P_bfgs|    {np.abs(P_big - P_bfgs).max():.2e}")
print(f"row-sum error, eps=0.05  {np.abs(P_small.sum(1) - a).max():.2e}")
```

```text
W1 (linear program)      0.317660
W1 (CDF formula)         0.317660
<C,P> at eps=0.05        0.321323
<C,P> at eps=0.5         0.435608
max |P_sink - P_bfgs|    6.42e-10
row-sum error, eps=0.05  1.11e-16
```

처음 두 값은 선형계획의 허용 오차 안에서 일치한다. 수렴한 해의 비용은 $\varepsilon$이 작을수록 선형계획 값에 가깝다. 다섯째 줄은 서로 다른 두 방법으로 구한 계획의 차이이고, 마지막 줄은 $\varepsilon=0.05$에서 반복이 얼마나 수렴했는지를 보여준다.

## KL과의 차이, 그리고 결과가 달라지는 실수

KL 발산은 같은 위치에서 두 확률의 비를 본다. 위치 사이의 거리는 식에 들어가지 않는다. 점 0, 1, 2 위에 $\mathbf{a}=(0.8,0.1,0.1)$을 두고 $\mathbf{b}=(0.1,0.8,0.1)$, $\mathbf{b}'=(0.1,0.1,0.8)$과 비교하자. $D_{\mathrm{KL}}(\mathbf{a}\,\Vert\,\mathbf{b})$와 $D_{\mathrm{KL}}(\mathbf{a}\,\Vert\,\mathbf{b}')$는 모두 $0.7\log8\approx1.4556$이다. $W_1$은 질량 0.7을 한 칸 옮기는 0.7과 두 칸 옮기는 1.4로 다르다.

분산이 같은 두 가우시안 $\mathcal{N}(m_1,\sigma^2)$, $\mathcal{N}(m_2,\sigma^2)$에서도 차이가 보인다. KL은 $(m_1-m_2)^2/(2\sigma^2)$이어서 $\sigma\to0$에서 발산하지만, $W_2^2=(m_1-m_2)^2$은 $\sigma$에 의존하지 않는다.

| 비교 항목 | $D_{\mathrm{KL}}(q\,\Vert\,p)$ | $W_p$ |
|---|---|---|
| 점 사이의 거리 | 쓰지 않는다 | 비용으로 쓴다 |
| 지지집합이 어긋날 때 | $p$가 0인 곳에 $q$의 질량이 있으면 무한대 | $p$차 모멘트가 유한하면 유한 |
| 대칭과 삼각부등식 | 일반적으로 성립하지 않는다 | 성립한다 |
| 두 분포에 같은 가역 변환 적용 | 값이 같다 | 거리가 바뀌면 값도 바뀐다 |

KL은 정규화 문제 안에서 다른 역할로 나온다. $C_{ij}=-\varepsilon\log K_{ij}$를 식 (7)에 넣으면 다음과 같다.

$$
\langle\mathbf{C},\mathbf{P}\rangle-\varepsilon H(\mathbf{P})
=\varepsilon\sum_{ij}P_{ij}\log\frac{P_{ij}}{K_{ij}}
$$

$\mathbf{P}_\varepsilon$은 주변합이 맞는 계획 가운데 KL 의미로 $\mathbf{K}$에 가장 가까운 것이다. 이때 KL은 두 입력 분포가 아니라 계획과 커널을 비교한다. $\mathbf{K}$의 합은 1이 아닐 수 있지만, 총질량 차이를 보정하는 항은 $\mathbf{P}$에 대해 상수다.

구현하거나 논문 식을 옮길 때 답이 달라지는 지점은 다음과 같다.

- **$\varepsilon$의 방향.** $\varepsilon$을 쓰는 식은 $\mathbf{K}=e^{-\mathbf{C}/\varepsilon}$, $\lambda$나 $\beta$를 쓰는 식은 $e^{-\lambda\mathbf{C}}$다. 한쪽 값을 다른 쪽에 그대로 넣으면 정규화의 세기가 뒤집힌다.
- **비용의 단위.** 해는 $\mathbf{C}/\varepsilon$에만 의존한다. 비용을 10배로 바꾸면 $\varepsilon$도 10배로 바꿔야 같은 계획이 나온다.
- **$W_p$와 $W_p^p$.** 삼각부등식은 $W_2$의 성질이다. $\delta_0,\delta_1,\delta_2$에서 $W_2^2(\delta_0,\delta_2)=4$는 $1+1$보다 크다.
- **비용과 목적함수 값.** $\langle\mathbf{C},\mathbf{P}_\varepsilon\rangle$과 $\langle\mathbf{C},\mathbf{P}_\varepsilon\rangle-\varepsilon H(\mathbf{P}_\varepsilon)$은 다르다. 2×2 예에서 앞의 값은 0.25, 뒤의 값은 약 $-1.1683$이다. 음수가 나왔다고 해서 반복이 틀린 것은 아니다.
- **벌점의 기준.** $\Pi(\mathbf{a},\mathbf{b})$ 위에서 $D_{\mathrm{KL}}(\mathbf{P}\,\Vert\,\mathbf{a}\mathbf{b}^\top)=H(\mathbf{a})+H(\mathbf{b})-H(\mathbf{P})$이므로 두 벌점의 최적 계획은 같다. 그러나 최솟값은 $\mathbf{a},\mathbf{b}$에 따라 다르게 이동한다. $\mathbf{b}$를 학습하면 기울기도 달라진다.
- **수렴 판정.** $\mathbf{v}$를 갱신한 직후의 열 합은 수렴 여부와 관계없이 맞는다. 행 합의 오차를 봐야 한다.
- **0인 질량.** $a_i=0$이면 $u_i=0$이고 $\log a_i$가 정의되지 않는다. 로그 영역에서는 그 점을 빼고 푼 뒤 0인 행으로 되돌린다.

## 이 식들이 쓰이는 리뷰

- [Sinkhorn Distances](/posts/sinkhorn-distances-lightspeed-computation-of-opt/): 식 (2)의 목적함수에 상수 $-\varepsilon$을 더하면 $\varepsilon=1/\lambda$로 둔 이 글의 식 (7)이 되므로 최적 계획이 같고, $\mathrm{diag}(u)K\mathrm{diag}(v)$ 꼴과 수렴률 상계 $\tanh^2(\lambda\Delta/4)$가 식 (8), (11)에 대응한다.
- [Convergence of potential-preserving annealed Sinkhorn algorithm](/posts/convergence-of-potential-preserving-annealed-sin/): 역온도 $\beta=1/\varepsilon$을 키워 갈 때 스케일링 $u$를 넘기는 방식과 퍼텐셜 $f=\beta^{-1}\log u$를 넘기는 방식이 서로 다른 알고리즘이 됨을 다룬다.
- [Tree-Wasserstein Distance](/posts/tree-wasserstein-distance-for-high-dimensional-d/): 식 (1)은 부분트리의 질량 차이에 간선 길이를 곱해 더하며, 이 글의 식 (4)를 직선에서 트리로 옮긴 꼴이다.
- [Extracting Clean and Balanced Subset](/posts/extracting-clean-and-balanced-subset-for-noisy-l/): 식 (4)에서 $\gamma=10^{-2}$인 엔트로피 정규화 문제를 Sinkhorn으로 풀고, 열 주변분포 $b$로 클래스별 의사 레이블의 질량을 조절한다.
- [Expected Batch Optimal Transport Plans](/posts/expected-batch-optimal-transport-plans-and-conse/): 식 (1)의 $W_2^2$를 배치마다 순열을 찾는 할당 문제로 풀고, 그 해를 평균한 결합을 [플로우 매칭](/posts/math-flow-matching/)에 쓴다.

## 참고문헌

- Gabriel Peyré, Marco Cuturi, *Computational Optimal Transport*, arXiv 2018. <https://arxiv.org/abs/1803.00567>
- Marco Cuturi, *Sinkhorn Distances: Lightspeed Computation of Optimal Transportation Distances*, arXiv 2013. <https://arxiv.org/abs/1306.0895>
