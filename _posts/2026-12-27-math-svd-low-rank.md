---
title: "특잇값 분해와 저랭크 근사"
date: 2026-12-27 09:06:00 +0900
categories:
  - AI
  - Math
tags: [math, linear-algebra, svd, low-rank, lora]
description: "특잇값 분해를 대칭행렬의 고유분해에서 유도하고, Eckart-Young 정리와 유사역행렬, LoRA 갱신의 랭크, 무작위 SVD의 오차까지 단계별로 계산한다."
permalink: /posts/math-svd-low-rank/
math: true
---

[LoRA](/posts/lora-low-rank-adaptation-of-large-language-model/)는 고정한 가중치 $\mathbf{W}_0$에 두 얇은 행렬의 곱을 더해 $\mathbf{h}=\mathbf{W}_0\mathbf{x}+\mathbf{B}\mathbf{A}\mathbf{x}$를 계산한다. $\mathbf{B}$의 열과 $\mathbf{A}$의 행이 $r$개뿐이므로 학습 파라미터가 크게 줄어든다. 이때 두 가지를 물을 수 있다. $\mathbf{B}\mathbf{A}$로 만들 수 있는 행렬은 어디까지인가? 원하는 변화량이 그 범위 밖에 있으면 오차는 적어도 얼마인가?

특잇값 분해(singular value decomposition, SVD)가 두 질문에 모두 답한다. SVD는 임의의 실수 행렬을 서로 직교하는 랭크 1 조각의 합으로 쓴다. 큰 조각 $k$개만 남긴 것이 랭크 $k$ 이하 행렬 가운데 가장 가까운 근사라는 사실이 Eckart-Young 정리다.

## 대칭행렬의 고유분해에서 특잇값 분해 만들기

$\mathbf{A}\in\mathbb{R}^{m\times n}$이고 $p=\min(m,n)$이라 하자. 보일 것은 다음 분해가 모든 실수 행렬에 존재한다는 사실이다.

$$
\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top
$$

$\mathbf{U}\in\mathbb{R}^{m\times m}$와 $\mathbf{V}\in\mathbb{R}^{n\times n}$은 직교행렬이다. $\boldsymbol{\Sigma}\in\mathbb{R}^{m\times n}$은 대각 성분 $\sigma_1\ge\cdots\ge\sigma_p\ge0$ 밖이 모두 0이다. $\sigma_i$를 **특잇값**, $\mathbf{U}$와 $\mathbf{V}$의 열 $\mathbf{u}_i,\mathbf{v}_i$를 각각 왼쪽, 오른쪽 특이벡터라고 한다.

전제로 쓰는 사실은 하나다. 실대칭 행렬은 서로 직교하고 길이가 1인 고유벡터로 전체 공간의 기저를 만들 수 있다(스펙트럼 정리). $\mathbf{A}$는 대칭이 아니고 정사각도 아닐 수 있지만, $\mathbf{A}^\top\mathbf{A}$는 항상 $n\times n$ 대칭행렬이다. 따라서 다음을 만족하는 직교정규 기저 $\mathbf{v}_1,\dots,\mathbf{v}_n$이 있다.

$$
\mathbf{A}^\top\mathbf{A}\mathbf{v}_i=\lambda_i\mathbf{v}_i,
\qquad
\lambda_1\ge\cdots\ge\lambda_n
$$

고윳값은 음수가 될 수 없다. 양변의 왼쪽에 $\mathbf{v}_i^\top$를 곱하고 $\mathbf{v}_i^\top\mathbf{v}_i=1$을 쓰면 알 수 있다.

$$
\lambda_i
=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_i
=\lVert\mathbf{A}\mathbf{v}_i\rVert^2
\ge0
$$

그래서 $\sigma_i=\sqrt{\lambda_i}=\lVert\mathbf{A}\mathbf{v}_i\rVert$로 정의할 수 있다. 양수인 $\sigma_i$의 개수를 $\rho$라 하면 $i>\rho$에서는 $\mathbf{A}\mathbf{v}_i=\mathbf{0}$이다.

다음으로 $\mathbf{A}\mathbf{v}_i$들의 내적을 계산한다. 고유벡터 식을 대입하고 $\mathbf{v}_i$의 직교정규성을 쓴다.

$$
(\mathbf{A}\mathbf{v}_i)^\top(\mathbf{A}\mathbf{v}_j)
=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_j
=\lambda_j\mathbf{v}_i^\top\mathbf{v}_j
=
\begin{cases}
\sigma_i^2 & i=j\\
0 & i\ne j
\end{cases}
$$

직교하는 $\mathbf{v}_i$들은 $\mathbf{A}$를 통과한 뒤에도 직교한다. $i\le\rho$에서는 $\sigma_i>0$이므로 나눌 수 있고, 다음 벡터들은 직교정규다.

$$
\mathbf{u}_i=\frac{\mathbf{A}\mathbf{v}_i}{\sigma_i},
\qquad i=1,\dots,\rho
$$

$\mathbf{A}$의 열공간은 $\mathbf{A}\mathbf{v}_1,\dots,\mathbf{A}\mathbf{v}_n$이 생성한다. 이 중 0이 아닌 것은 서로 직교하는 처음 $\rho$개뿐이므로 $\rho=\operatorname{rank}\mathbf{A}\le p$다. $\rho<m$이면 그람-슈미트 과정으로 $\mathbf{u}_{\rho+1},\dots,\mathbf{u}_m$을 덧붙여 $\mathbb{R}^m$의 직교정규 기저를 채운다.

이제 $\mathbf{A}\mathbf{V}$를 열마다 읽는다. $i\le\rho$인 열은 $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$이고 나머지 열은 $\mathbf{0}$이다. 이는 $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$와 같다. 오른쪽에 $\mathbf{V}^\top$를 곱하고 $\mathbf{V}\mathbf{V}^\top=\mathbf{I}$를 쓰면 분해가 나온다.

$$
\mathbf{A}
=\mathbf{A}\mathbf{V}\mathbf{V}^\top
=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top
=\sum_{i=1}^{\rho}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top
\tag{1}
$$

왼쪽 특이벡터는 반대편 곱 $\mathbf{A}\mathbf{A}^\top$의 고유벡터다. $i\le\rho$일 때 $\mathbf{A}^\top\mathbf{u}_i=\mathbf{A}^\top\mathbf{A}\mathbf{v}_i/\sigma_i=\sigma_i\mathbf{v}_i$이므로 $\mathbf{A}\mathbf{A}^\top\mathbf{u}_i=\sigma_i\mathbf{A}\mathbf{v}_i=\sigma_i^2\mathbf{u}_i$다.

특잇값은 $\mathbf{A}^\top\mathbf{A}$의 고윳값으로 정해지므로 유일하다. 특이벡터는 유일하지 않다. 서로 다른 양의 특잇값에서도 $(\mathbf{u}_i,\mathbf{v}_i)$를 $(-\mathbf{u}_i,-\mathbf{v}_i)$로 함께 바꿀 수 있다. 같은 특잇값이 여러 개면 그 안에서 $\mathbf{u}$들과 $\mathbf{v}$들을 같은 직교행렬로 섞어도 식 (1)이 유지된다.

### 좌표 읽기, 늘이기, 다시 놓기

식 (1)을 벡터 $\mathbf{x}$에 적용하면 다음과 같다.

$$
\mathbf{A}\mathbf{x}
=\sum_{i=1}^{\rho}\sigma_i(\mathbf{v}_i^\top\mathbf{x})\,\mathbf{u}_i
$$

$\mathbf{V}^\top$는 $\mathbf{x}$를 $\mathbf{v}_i$ 방향의 좌표로 읽고, $\boldsymbol{\Sigma}$는 좌표마다 $\sigma_i$를 곱하며, $\mathbf{U}$는 결과를 $\mathbf{u}_i$ 방향에 놓는다. 직교행렬은 길이를 보존하는 회전 또는 반사이므로 길이를 바꾸는 단계는 $\boldsymbol{\Sigma}$뿐이다.

단위벡터 $\mathbf{x}$의 좌표를 $c_i=\mathbf{v}_i^\top\mathbf{x}$라 하면 $\sum_{i=1}^n c_i^2=1$이다. 출력 좌표 $y_i=\sigma_ic_i$는 다음을 만족한다.

$$
\sum_{i=1}^{\rho}\frac{y_i^2}{\sigma_i^2}
=\sum_{i=1}^{\rho}c_i^2
\le1
$$

단위구면의 상은 반축 길이가 $\sigma_1,\dots,\sigma_\rho$인 타원체다. $\rho=n$이면 등호가 성립해 타원체의 표면만 나온다. $\rho<n$이면 사라지는 방향이 있어 속까지 채워진다.

### 두 노름을 특잇값으로 쓰기

스펙트럼 노름은 단위벡터가 가장 많이 늘어난 길이다. 위의 좌표를 그대로 쓰고 $\sigma_i\le\sigma_1$로 묶는다.

$$
\begin{aligned}
\lVert\mathbf{A}\rVert_2^2
&=\max_{\lVert\mathbf{x}\rVert=1}\lVert\mathbf{A}\mathbf{x}\rVert^2
&&\text{정의}\\
&=\max_{\sum c_i^2=1}\sum_{i=1}^{\rho}\sigma_i^2c_i^2
&&\mathbf{u}_i\text{ 직교정규}\\
&=\sigma_1^2
&&\mathbf{x}=\mathbf{v}_1\text{에서 달성}
\end{aligned}
$$

프로베니우스 노름은 원소 제곱합의 제곱근이다. $\mathbf{A}^\top\mathbf{A}$의 $j$번째 대각 성분이 $\mathbf{A}$의 $j$번째 열의 제곱합이므로 대각합으로 쓸 수 있다.

$$
\begin{aligned}
\lVert\mathbf{A}\rVert_F^2
&=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})
&&\text{열별 제곱합}\\
&=\operatorname{tr}(\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top)
&&\mathbf{U}^\top\mathbf{U}=\mathbf{I}\\
&=\operatorname{tr}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{V})
&&\text{대각합의 순환성}\\
&=\sum_{i=1}^{\rho}\sigma_i^2
&&\mathbf{V}^\top\mathbf{V}=\mathbf{I}
\end{aligned}
$$

따라서 $\lVert\mathbf{A}\rVert_2\le\lVert\mathbf{A}\rVert_F\le\sqrt{\rho}\,\lVert\mathbf{A}\rVert_2$다. $\mathbf{A}\ne\mathbf{0}$일 때 두 노름의 제곱비 $\lVert\mathbf{A}\rVert_F^2/\lVert\mathbf{A}\rVert_2^2$를 안정 랭크(stable rank)라고 하며, 값은 1과 $\rho$ 사이에 있다. 스펙트럼 노름이 함수의 민감도를 재는 데 쓰이는 방식은 [립시츠 상수와 스펙트럼 노름](/posts/math-lipschitz/)에서 다룬다.

## 랭크 k 근사가 피할 수 없는 오차

$0\le k<p$라 하고, 식 (1)에서 앞의 $k$개 항만 남긴 행렬을 $\mathbf{A}_k$라 하자. $\rho<i\le p$에서는 $\sigma_i=0$으로 둔다.

$$
\mathbf{A}_k=\sum_{i=1}^{k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top
$$

Eckart-Young 정리는 랭크가 $k$ 이하인 모든 $\mathbf{X}\in\mathbb{R}^{m\times n}$에 대해 다음이 성립하고, $\mathbf{X}=\mathbf{A}_k$가 두 하한을 모두 달성한다는 것이다.

$$
\lVert\mathbf{A}-\mathbf{X}\rVert_2\ge\sigma_{k+1},
\qquad
\lVert\mathbf{A}-\mathbf{X}\rVert_F
\ge\Bigl(\sum_{i=k+1}^{p}\sigma_i^2\Bigr)^{1/2}
\tag{2}
$$

달성 여부부터 확인한다. $\mathbf{A}-\mathbf{A}_k=\sum_{i=k+1}^{p}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$는 그 자체로 특잇값이 $\sigma_{k+1},\dots,\sigma_p$인 SVD다. 앞 절의 노름 공식을 적용하면 식 (2)의 우변이 나온다. 남은 일은 어떤 $\mathbf{X}$도 이보다 작은 오차를 낼 수 없음을 보이는 것이다.

### 스펙트럼 노름: 두 부분공간은 반드시 만난다

$\mathbf{X}$가 0으로 보내는 벡터의 공간 $\ker\mathbf{X}$는 차원이 $n-\operatorname{rank}\mathbf{X}\ge n-k$다. $\mathbf{v}_1,\dots,\mathbf{v}_{k+1}$이 생성하는 공간은 차원이 $k+1$이다. 두 차원의 합이 $n+1$ 이상이고 전체 공간은 $n$차원이므로 교집합의 차원은 1 이상이다. 교집합에서 단위벡터를 하나 고른다.

$$
\mathbf{z}=\sum_{i=1}^{k+1}c_i\mathbf{v}_i,
\qquad
\sum_{i=1}^{k+1}c_i^2=1,
\qquad
\mathbf{X}\mathbf{z}=\mathbf{0}
$$

이 벡터에서 $\mathbf{X}$는 $\mathbf{A}$를 전혀 흉내 내지 못한다.

$$
\begin{aligned}
\lVert\mathbf{A}-\mathbf{X}\rVert_2^2
&\ge\lVert(\mathbf{A}-\mathbf{X})\mathbf{z}\rVert^2
&&\text{노름의 정의}\\
&=\lVert\mathbf{A}\mathbf{z}\rVert^2
&&\mathbf{X}\mathbf{z}=\mathbf{0}\\
&=\sum_{i=1}^{k+1}\sigma_i^2c_i^2
&&\mathbf{u}_i\text{ 직교정규}\\
&\ge\sigma_{k+1}^2
&&\sigma_i\ge\sigma_{k+1}
\end{aligned}
$$

### 프로베니우스 노름: 스펙트럼 결과를 특잇값마다 적용

행렬 $\mathbf{M}$의 $i$번째 특잇값을 $\sigma_i(\mathbf{M})$으로 쓴다. 잔차를 $\mathbf{C}=\mathbf{A}-\mathbf{X}$로 두고, $\mathbf{C}$의 SVD에서 앞의 $i-1$개 항만 남긴 행렬을 $\mathbf{C}_{i-1}$이라 하자($\mathbf{C}_0=\mathbf{0}$). 합의 랭크는 랭크의 합을 넘지 않으므로 $\mathbf{X}+\mathbf{C}_{i-1}$의 랭크는 $k+i-1$ 이하다. $1\le i\le p-k$이면 이 값은 $p$보다 작으므로, 방금 증명한 스펙트럼 하한을 랭크 $k+i-1$에 적용할 수 있다.

$$
\begin{aligned}
\sigma_{k+i}(\mathbf{A})
&\le\lVert\mathbf{A}-(\mathbf{X}+\mathbf{C}_{i-1})\rVert_2
&&\text{스펙트럼 하한}\\
&=\lVert\mathbf{C}-\mathbf{C}_{i-1}\rVert_2
&&\mathbf{C}\text{의 정의}\\
&=\sigma_i(\mathbf{C})
&&\text{절단 오차}
\end{aligned}
\tag{3}
$$

랭크 $k$ 행렬을 빼도 특잇값의 순번은 많아야 $k$칸 밀린다는 뜻이다. 식 (3)을 제곱해 $i$에 대해 더한다.

$$
\lVert\mathbf{A}-\mathbf{X}\rVert_F^2
=\sum_{i=1}^{p}\sigma_i(\mathbf{C})^2
\ge\sum_{i=1}^{p-k}\sigma_i(\mathbf{C})^2
\ge\sum_{i=k+1}^{p}\sigma_i(\mathbf{A})^2
$$

두 노름 모두 증명이 끝났다. $\mathbf{A}\ne\mathbf{0}$이면 $\mathbf{A}_k$가 보존하는 제곱합의 비율은 $\sum_{i\le k}\sigma_i^2/\sum_{i\le p}\sigma_i^2$이고, 이 비율이 랭크를 고르는 기준으로 자주 쓰인다.

## 뒤집을 수 있는 방향만 뒤집는 유사역행렬

$\mathbf{A}\mathbf{x}=\mathbf{b}$는 해가 없을 수도, 무수히 많을 수도 있다. 이때는 $\lVert\mathbf{A}\mathbf{x}-\mathbf{b}\rVert$를 최소로 만드는 $\mathbf{x}$ 중 길이가 가장 짧은 것을 찾는다. SVD 좌표 $\mathbf{c}=\mathbf{V}^\top\mathbf{x}$, $\boldsymbol{\beta}=\mathbf{U}^\top\mathbf{b}$로 옮기면 문제가 성분별로 갈라진다.

$$
\begin{aligned}
\lVert\mathbf{A}\mathbf{x}-\mathbf{b}\rVert^2
&=\lVert\boldsymbol{\Sigma}\mathbf{c}-\boldsymbol{\beta}\rVert^2
&&\mathbf{U}^\top\text{는 길이 보존}\\
&=\sum_{i=1}^{\rho}(\sigma_ic_i-\beta_i)^2
+\sum_{i=\rho+1}^{m}\beta_i^2
&&\sigma_i=0\text{ 분리}
\end{aligned}
$$

둘째 합은 $\mathbf{x}$와 무관하다. 첫째 합은 $c_i=\beta_i/\sigma_i$($i\le\rho$)에서 0이 된다. 나머지 $c_{\rho+1},\dots,c_n$은 오차에 영향을 주지 않는다. $\lVert\mathbf{x}\rVert^2=\sum_ic_i^2$이므로 가장 짧은 해는 이 좌표를 모두 0으로 둔 것이다. 이 해를 주는 행렬이 **유사역행렬** $\mathbf{A}^+$다.

$$
\mathbf{x}^+=\mathbf{A}^+\mathbf{b},
\qquad
\mathbf{A}^+=\sum_{i=1}^{\rho}\frac{1}{\sigma_i}\mathbf{v}_i\mathbf{u}_i^\top
\tag{4}
$$

식 (1)과 곱하고 직교정규성을 쓰면 두 사영이 나온다.

$$
\mathbf{A}\mathbf{A}^+=\sum_{i=1}^{\rho}\mathbf{u}_i\mathbf{u}_i^\top,
\qquad
\mathbf{A}^+\mathbf{A}=\sum_{i=1}^{\rho}\mathbf{v}_i\mathbf{v}_i^\top
$$

앞은 열공간으로, 뒤는 행공간으로 내리는 직교사영이다. $\mathbf{A}$가 가역이면 둘 다 $\mathbf{I}$가 되어 $\mathbf{A}^+=\mathbf{A}^{-1}$이다.

익숙한 $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$는 열들이 선형독립($\rho=n$)일 때의 특수한 경우다. $\mathbf{U}_n$을 $\mathbf{U}$의 앞 $n$개 열, $\boldsymbol{\Sigma}_n$을 $n\times n$ 대각행렬이라 하면 다음과 같다.

$$
\begin{aligned}
(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top
&=(\mathbf{V}\boldsymbol{\Sigma}_n^{2}\mathbf{V}^\top)^{-1}
\mathbf{V}\boldsymbol{\Sigma}_n\mathbf{U}_n^\top
&&\text{SVD 대입}\\
&=\mathbf{V}\boldsymbol{\Sigma}_n^{-2}\mathbf{V}^\top
\mathbf{V}\boldsymbol{\Sigma}_n\mathbf{U}_n^\top
&&\sigma_n>0\\
&=\mathbf{V}\boldsymbol{\Sigma}_n^{-1}\mathbf{U}_n^\top
=\mathbf{A}^+
&&\mathbf{V}^\top\mathbf{V}=\mathbf{I}
\end{aligned}
$$

$\rho<n$이면 $\mathbf{A}^\top\mathbf{A}$의 역행렬이 없어 이 식을 쓸 수 없지만 식 (4)는 그대로 정의된다. 식 (4)는 작은 특잇값에 민감하다. $\sigma_i=10^{-6}$인 방향의 잡음은 $10^6$배로 커진다. 수치 계산에서 기준값보다 작은 특잇값을 버리는 것은 $\mathbf{A}^+$ 대신 $\mathbf{A}_k^+$를 쓰는 것과 같다.

## 2×2 행렬 하나를 끝까지 계산하기

$$
\mathbf{A}=\begin{pmatrix}3&0\\4&5\end{pmatrix},
\qquad
\mathbf{A}^\top\mathbf{A}=\begin{pmatrix}25&20\\20&25\end{pmatrix}
$$

특성방정식 $(25-\lambda)^2-400=0$에서 $25-\lambda=\pm20$이므로 $\lambda_1=45$, $\lambda_2=5$다. 특잇값은 $\sigma_1=3\sqrt5\approx6.708$, $\sigma_2=\sqrt5\approx2.236$이다. 고유벡터와 그 상은 다음과 같다.

$$
\begin{aligned}
\mathbf{v}_1&=\tfrac{1}{\sqrt2}\begin{pmatrix}1\\1\end{pmatrix},
&\mathbf{A}\mathbf{v}_1&=\tfrac{1}{\sqrt2}\begin{pmatrix}3\\9\end{pmatrix},
&\mathbf{u}_1&=\tfrac{1}{\sqrt{10}}\begin{pmatrix}1\\3\end{pmatrix}\\
\mathbf{v}_2&=\tfrac{1}{\sqrt2}\begin{pmatrix}1\\-1\end{pmatrix},
&\mathbf{A}\mathbf{v}_2&=\tfrac{1}{\sqrt2}\begin{pmatrix}3\\-1\end{pmatrix},
&\mathbf{u}_2&=\tfrac{1}{\sqrt{10}}\begin{pmatrix}3\\-1\end{pmatrix}
\end{aligned}
$$

$\mathbf{u}_1^\top\mathbf{u}_2=(3-3)/10=0$으로 직교한다. 원소 제곱합 $9+0+16+25=50$은 $\sigma_1^2+\sigma_2^2=45+5$와 같다.

랭크 1 근사의 계수는 $\sigma_1/(\sqrt{10}\sqrt2)=3\sqrt5/(2\sqrt5)=3/2$다.

$$
\mathbf{A}_1
=\frac32\begin{pmatrix}1\\3\end{pmatrix}\begin{pmatrix}1&1\end{pmatrix}
=\begin{pmatrix}1.5&1.5\\4.5&4.5\end{pmatrix},
\qquad
\mathbf{A}-\mathbf{A}_1
=\begin{pmatrix}1.5&-1.5\\-0.5&0.5\end{pmatrix}
$$

잔차의 제곱합은 $2.25+2.25+0.25+0.25=5=\sigma_2^2$이다. 보존한 제곱합의 비율은 $45/50=0.9$다. 비교를 위해 첫 행을 버리고 둘째 행 $(4,5)$만 남긴 랭크 1 행렬을 쓰면 오차의 제곱은 $3^2+0^2=9$로 5보다 크다.

유사역행렬도 같은 숫자로 구한다. $\mathbf{A}_1^+=\sigma_1^{-1}\mathbf{v}_1\mathbf{u}_1^\top$의 계수는 $1/(3\sqrt5\cdot\sqrt{20})=1/30$이다. $\mathbf{b}=(1,1)^\top$에 적용한다.

$$
\mathbf{A}_1^+=\frac1{30}\begin{pmatrix}1&3\\1&3\end{pmatrix},
\qquad
\mathbf{x}^+=\mathbf{A}_1^+\mathbf{b}=\begin{pmatrix}2/15\\2/15\end{pmatrix},
\qquad
\mathbf{A}_1\mathbf{x}^+=\begin{pmatrix}0.4\\1.2\end{pmatrix}
$$

잔차 $\mathbf{b}-\mathbf{A}_1\mathbf{x}^+=(0.6,-0.2)^\top$는 열공간 방향 $(1,3)^\top$과의 내적이 $0.6-0.6=0$이다. 같은 오차를 내는 해는 $x_1+x_2=4/15$인 직선 전체이고, 그중 원점에 가장 가까운 점이 $x_1=x_2$인 $\mathbf{x}^+$다.

## LoRA 갱신의 랭크와 파라미터 수

이 절의 $\mathbf{A}$는 앞의 일반 행렬이 아니라 LoRA의 인자다. $\mathbf{W}_0\in\mathbb{R}^{m\times n}$, $\mathbf{B}\in\mathbb{R}^{m\times r}$, $\mathbf{A}\in\mathbb{R}^{r\times n}$이고 $r\le\min(m,n)$이다. LoRA 리뷰의 표기로는 $m=d$, $n=k$다.

$\mathbf{B}\mathbf{A}$의 모든 열은 $\mathbf{B}$의 $r$개 열을 섞은 것이므로 $\operatorname{rank}(\mathbf{B}\mathbf{A})\le r$이다. 거꾸로 랭크가 $r$ 이하인 행렬 $\mathbf{M}$은 모두 이 꼴로 쓸 수 있다. $\mathbf{M}$의 SVD에서 앞의 $r$개 항을 모아 특잇값의 제곱근을 양쪽에 나누면 된다.

$$
\mathbf{M}
=\mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^\top
=\underbrace{\mathbf{U}_r\boldsymbol{\Sigma}_r^{1/2}}_{\mathbf{B}}
\,\underbrace{\boldsymbol{\Sigma}_r^{1/2}\mathbf{V}_r^\top}_{\mathbf{A}}
$$

따라서 $\mathbf{B}\mathbf{A}$가 표현하는 집합은 랭크 $r$ 이하 행렬 전체와 정확히 같다. 0이 아닌 배율 $\alpha/r$를 곱해도 이 집합은 변하지 않는다. 목표 변화량이 $\Delta\mathbf{W}^\star$일 때 식 (2)가 표현 오차의 최솟값을 준다.

$$
\min_{\mathbf{B},\mathbf{A}}
\lVert\Delta\mathbf{W}^\star-\mathbf{B}\mathbf{A}\rVert_F
=\Bigl(\sum_{i>r}\sigma_i(\Delta\mathbf{W}^\star)^2\Bigr)^{1/2}
$$

LoRA가 잘 맞는 조건은 $\mathbf{W}_0$의 특잇값이 빨리 줄어드는 것이 아니라 $\Delta\mathbf{W}^\star$의 특잇값이 빨리 줄어드는 것이다.

파라미터 수는 $mn$개에서 $r(m+n)$개로 바뀐다. 줄어들 조건은 $r<mn/(m+n)$이다. $m=n=d$이면 비율은 $2r/d$이고 조건은 $r<d/2$다. $d=1024$, $r=8$이면 $1{,}048{,}576$개가 $16{,}384$개로 줄어 비율은 $1/64$다.

실제 자유도는 $r(m+n)$보다 작다. 임의의 가역행렬 $\mathbf{G}\in\mathbb{R}^{r\times r}$에 대해 $(\mathbf{B}\mathbf{G})(\mathbf{G}^{-1}\mathbf{A})=\mathbf{B}\mathbf{A}$이므로 $r^2$개의 방향은 곱을 바꾸지 않는다. SVD로 세어도 같은 수가 나온다. 랭크가 정확히 $r$이고 특잇값이 서로 다른 행렬을 생각하자. 직교정규 조건은 $r$개 열에 $r(r+1)/2$개의 제약을 건다.

$$
\underbrace{mr-\tfrac{r(r+1)}2}_{\mathbf{U}_r}
+\underbrace{nr-\tfrac{r(r+1)}2}_{\mathbf{V}_r}
+\underbrace{r}_{\boldsymbol{\Sigma}_r}
=r(m+n-r)
$$

위의 예에서는 $8\times(2048-8)=16{,}320$이다.

학습 횟수를 늘려도 랭크 상한은 그대로다. $\mathbf{B}_0=\mathbf{0}$에서 시작하면 $t$번째 스텝까지 누적된 변화량은 $\mathbf{B}_t\mathbf{A}_t$ 하나이고 그 랭크는 $r$ 이하다. 반면 서로 다른 부분공간에서 얻은 저랭크 갱신을 $\mathbf{W}$에 직접 더해 가면, 랭크 $r$ 이하 갱신 $J$개의 합은 랭크가 $Jr$까지 커질 수 있다. [GaLore](/posts/galore-memory-efficient-llm-training-by-gradient/)의 누적식이 이 경우다.

병합한 가중치 $\mathbf{W}_0+\mathbf{B}\mathbf{A}$가 저랭크인 것도 아니다. 랭크는 $\mathbf{W}_0$의 랭크에서 위아래로 많아야 $r$만큼 움직인다.

## 무작위 벡터로 열공간 찾기

밀집 행렬의 SVD를 모두 구하는 비용은 $mn\min(m,n)$에 비례한다. 앞의 $k$개 항만 필요하면 $\mathbf{A}$의 열공간에서 중요한 방향을 먼저 찾고 그 안에서만 SVD를 풀면 된다. Halko, Martinsson, Tropp이 정리한 방법은 그 방향을 무작위 벡터로 찾는다. 여유분 $s\ge0$을 두고 $\ell=k+s\le p$라 하자.

1. 성분이 독립 표준정규인 $\boldsymbol{\Omega}\in\mathbb{R}^{n\times\ell}$을 뽑아 $\mathbf{Y}=\mathbf{A}\boldsymbol{\Omega}$를 계산한다.
2. $\mathbf{Y}$를 QR 분해해 열이 직교정규인 $\mathbf{Q}\in\mathbb{R}^{m\times\ell}$을 얻는다.
3. 작은 행렬 $\mathbf{H}=\mathbf{Q}^\top\mathbf{A}\in\mathbb{R}^{\ell\times n}$의 SVD $\tilde{\mathbf{U}}\tilde{\boldsymbol{\Sigma}}\tilde{\mathbf{V}}^\top$를 구한다.
4. $\mathbf{Q}\tilde{\mathbf{U}}$를 왼쪽 특이벡터로 쓴다. 이때 $\mathbf{A}\approx\mathbf{Q}\mathbf{Q}^\top\mathbf{A}$다.

주된 비용은 $mn\ell$에 비례하는 두 번의 행렬곱이다. $\mathbf{Y}$의 각 열은 $\sum_i\sigma_i(\mathbf{v}_i^\top\boldsymbol{\omega})\mathbf{u}_i$ 꼴이라 특잇값이 큰 방향이 자연히 강조된다. 오차를 계산해 보면 이 직관이 식으로 나온다.

SVD를 앞의 $k$개와 나머지로 나눠 $\mathbf{U}=[\mathbf{U}_1\ \mathbf{U}_2]$, $\mathbf{V}=[\mathbf{V}_1\ \mathbf{V}_2]$, 대각 블록 $\boldsymbol{\Sigma}_1,\boldsymbol{\Sigma}_2$로 쓴다. $\boldsymbol{\Omega}_1=\mathbf{V}_1^\top\boldsymbol{\Omega}$, $\boldsymbol{\Omega}_2=\mathbf{V}_2^\top\boldsymbol{\Omega}$로 둔다. $\boldsymbol{\Omega}$의 각 열은 $\mathcal{N}(\mathbf{0},\mathbf{I})$를 따르고 $\mathbf{V}^\top$를 곱한 뒤의 공분산은 $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$다. 그래서 $\boldsymbol{\Omega}_1$과 $\boldsymbol{\Omega}_2$도 성분이 독립 표준정규이고 서로 독립이다. $k\times\ell$ 행렬 $\boldsymbol{\Omega}_1$은 확률 1로 행들이 선형독립이므로 $\boldsymbol{\Omega}_1\boldsymbol{\Omega}_1^+=\mathbf{I}$다.

$\mathbf{Q}\mathbf{Q}^\top$는 $\mathbf{Q}$의 열공간으로 내리는 직교사영이다. $\mathbf{Y}\mathbf{M}$의 열은 어떤 $\mathbf{M}$을 골라도 이 공간 안에 있으므로 $\lVert\mathbf{A}-\mathbf{Q}\mathbf{Q}^\top\mathbf{A}\rVert_F\le\lVert\mathbf{A}-\mathbf{Y}\mathbf{M}\rVert_F$다. $\mathbf{M}=\boldsymbol{\Omega}_1^+\mathbf{V}_1^\top$를 고른다.

$$
\begin{aligned}
\mathbf{Y}\mathbf{M}
&=(\mathbf{U}_1\boldsymbol{\Sigma}_1\boldsymbol{\Omega}_1
+\mathbf{U}_2\boldsymbol{\Sigma}_2\boldsymbol{\Omega}_2)
\boldsymbol{\Omega}_1^+\mathbf{V}_1^\top
&&\text{블록 대입}\\
&=\mathbf{A}_k
+\mathbf{U}_2\boldsymbol{\Sigma}_2\boldsymbol{\Omega}_2
\boldsymbol{\Omega}_1^+\mathbf{V}_1^\top
&&\boldsymbol{\Omega}_1\boldsymbol{\Omega}_1^+=\mathbf{I}
\end{aligned}
$$

$\mathbf{A}-\mathbf{A}_k=\mathbf{U}_2\boldsymbol{\Sigma}_2\mathbf{V}_2^\top$이고 $\mathbf{V}_1^\top\mathbf{V}_2=\mathbf{0}$이므로 두 조각의 프로베니우스 내적은 0이다. 제곱합이 그대로 더해진다.

$$
\lVert\mathbf{A}-\mathbf{Q}\mathbf{Q}^\top\mathbf{A}\rVert_F^2
\le\lVert\boldsymbol{\Sigma}_2\rVert_F^2
+\lVert\boldsymbol{\Sigma}_2\boldsymbol{\Omega}_2\boldsymbol{\Omega}_1^+\rVert_F^2
\tag{5}
$$

첫 항은 Eckart-Young의 랭크 $k$ 오차이고, 둘째 항은 무작위로 찾은 대가다. $\rho\le k$이면 $\boldsymbol{\Sigma}_2=\mathbf{0}$이라 확률 1로 오차가 0이다.

둘째 항의 기댓값은 두 단계로 구한다. 먼저 $\boldsymbol{\Omega}_1$을 고정한다. $\boldsymbol{\Omega}_2$의 서로 다른 성분은 곱의 기댓값이 0이고 제곱의 기댓값이 1이므로 교차항이 사라진다.

$$
\mathbb{E}\bigl[
\lVert\boldsymbol{\Sigma}_2\boldsymbol{\Omega}_2\boldsymbol{\Omega}_1^+\rVert_F^2
\mid\boldsymbol{\Omega}_1\bigr]
=\lVert\boldsymbol{\Sigma}_2\rVert_F^2\,
\lVert\boldsymbol{\Omega}_1^+\rVert_F^2
$$

다음으로 $\boldsymbol{\Omega}_1^+$의 $i$번째 열 $\mathbf{h}_i$를 본다. $\boldsymbol{\Omega}_1\boldsymbol{\Omega}_1^+=\mathbf{I}$이므로 $\mathbf{h}_i$는 $\boldsymbol{\Omega}_1$의 다른 행들과 직교하고 $i$번째 행 $\mathbf{g}_i$와의 내적이 1이다. 또 $\mathbf{h}_i$는 $\boldsymbol{\Omega}_1$의 행공간 안에 있다. 그런 벡터는 $\mathbf{g}_i$에서 다른 행들의 성분을 뺀 $\mathbf{g}_i^\perp$로 $\mathbf{h}_i=\mathbf{g}_i^\perp/\lVert\mathbf{g}_i^\perp\rVert^2$이 유일하다. $\mathbf{g}_i^\perp$는 표준 가우시안을 독립적으로 정해진 $\ell-k+1$차원 공간에 사영한 것이므로 길이의 제곱은 자유도 $\nu=\ell-k+1=s+1$인 카이제곱분포를 따른다. $\nu>2$일 때 역수의 기댓값은 밀도를 적분해 얻는다.

$$
\mathbb{E}\Bigl[\frac1{\chi^2_\nu}\Bigr]
=\frac{\int_0^\infty x^{\nu/2-2}e^{-x/2}\,dx}
{2^{\nu/2}\,\Gamma(\nu/2)}
=\frac{\Gamma(\nu/2-1)}{2\,\Gamma(\nu/2)}
=\frac1{\nu-2}
$$

$k$개의 열을 더하면 $\mathbb{E}\lVert\boldsymbol{\Omega}_1^+\rVert_F^2=k/(s-1)$이고, 조건은 $s\ge2$다. 식 (5)에 넣는다.

$$
\mathbb{E}\lVert\mathbf{A}-\mathbf{Q}\mathbf{Q}^\top\mathbf{A}\rVert_F^2
\le\Bigl(1+\frac{k}{s-1}\Bigr)\sum_{i>k}\sigma_i^2
\tag{6}
$$

여유분을 $s=k+1$로만 잡아도 제곱 오차의 기댓값은 최적 랭크 $k$ 오차 제곱의 2배 이하다. 다만 $\mathbf{Q}\mathbf{Q}^\top\mathbf{A}$의 랭크는 $k$가 아니라 $\ell$까지 될 수 있다. 이를 다시 랭크 $k$로 자르면 오차가 더해지며 식 (6)은 그 뒤의 오차를 말하지 않는다. 특잇값이 천천히 줄면 우변의 합 자체가 크다. 이때는 왼쪽 특이벡터가 같고 특잇값이 $\sigma_i^{2q+1}$인 $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}$에 $\boldsymbol{\Omega}$를 곱해 방향 사이의 차이를 벌린다.

다음 코드는 특잇값을 미리 정한 행렬에서 식 (2)와 식 (6)을 확인한다. 랭크 $k$ 최적 오차는 절단 공식 대신 두 인자를 번갈아 푸는 최소제곱으로 구한다.

```python
import numpy as np

rng = np.random.default_rng(0)
m, n, k, s = 60, 40, 5, 5

# 특잇값을 미리 정한 행렬: 10, 8, 6.4, ...
U0, _ = np.linalg.qr(rng.standard_normal((m, n)))
V0, _ = np.linalg.qr(rng.standard_normal((n, n)))
sigma = 10 * 0.8 ** np.arange(n)
A = (U0 * sigma) @ V0.T


def tail(j):
    return np.sum(sigma[j:] ** 2)


# 1) A^T A의 고윳값에서 얻은 특잇값
lam = np.linalg.eigvalsh(A.T @ A)[::-1]
eig_err = np.max(np.abs(np.sqrt(lam) - sigma))

# 2) 교대 최소제곱으로 찾은 랭크 k 근사
L = rng.standard_normal((m, k))
for _ in range(200):
    R = np.linalg.solve(L.T @ L, L.T @ A)
    L = np.linalg.solve(R @ R.T, R @ A.T).T
E = A - L @ R

# 3) 거듭제곱법으로 구한 잔차의 스펙트럼 노름
x = rng.standard_normal(n)
for _ in range(300):
    x = E.T @ (E @ x)
    x /= np.linalg.norm(x)
spec = np.linalg.norm(E @ x)


# 4) 무작위 열공간의 제곱 오차
def sketch_error():
    Q, _ = np.linalg.qr(A @ rng.standard_normal((n, k + s)))
    return np.sum((A - Q @ (Q.T @ A)) ** 2)


mean_sq = np.mean([sketch_error() for _ in range(500)])
upper = (1 + k / (s - 1)) * tail(k)

print(f"고유분해 특잇값의 최대 오차: {eig_err:.2e}")
print(f"프로베니우스 오차: 식 {tail(k) ** 0.5:.6f}, 최소제곱 {np.linalg.norm(E):.6f}")
print(f"스펙트럼 오차: 식 {sigma[k]:.6f}, 거듭제곱법 {spec:.6f}")
print(f"무작위 SVD 평균 제곱 오차: {mean_sq:.4f}")
print(f"랭크 {k + s} 하한: {tail(k + s):.4f}, 식 (6) 상한: {upper:.4f}")
```

```text
고유분해 특잇값의 최대 오차: 5.14e-13
프로베니우스 오차: 식 5.461333, 최소제곱 5.461333
스펙트럼 오차: 식 3.276800, 거듭제곱법 3.276800
무작위 SVD 평균 제곱 오차: 16.3142
랭크 10 하한: 3.2026, 식 (6) 상한: 67.1089
```

두 노름에서 식의 값과 반복법의 값은 수렴 오차 안에서 일치한다. 무작위 SVD의 결과는 랭크가 $k+s$ 이하이므로 표본마다 랭크 $k+s$의 Eckart-Young 하한보다 작을 수 없고, 식 (6)은 그 기댓값의 상한이다.

## 인덱스, 노름, 부호에서 갈리는 결과

- **특잇값과 고윳값**: 앞의 예 $\begin{pmatrix}3&0\\4&5\end{pmatrix}$의 고윳값은 3과 5지만 특잇값은 $3\sqrt5$와 $\sqrt5$다. 대칭행렬에서는 특잇값이 고윳값의 절댓값과 같지만 일반 행렬에서는 그렇지 않다.
- **전치된 반환값**: `numpy.linalg.svd`는 $\mathbf{V}$가 아니라 $\mathbf{V}^\top$를 돌려준다. 랭크 $k$ 근사에는 앞의 $k$개 행 `Vh[:k]`를 써야 한다. 정사각 행렬에서 전치를 한 번 더 해도 모양 오류가 나지 않아 틀린 결과가 그대로 지나간다.
- **오차의 첨자**: 랭크 $k$ 근사의 스펙트럼 오차는 $\sigma_k$가 아니라 $\sigma_{k+1}$이다. 0부터 세는 배열에서는 `S[k]`다.
- **최적해의 유일성**: 스펙트럼 노름에서는 $\sigma_k>\sigma_{k+1}$이어도 최적 근사가 여럿일 수 있다. 앞의 예에서 $\mathbf{X}=\begin{pmatrix}1&1\\3&3\end{pmatrix}$을 쓰면 잔차 $\begin{pmatrix}2&-1\\1&2\end{pmatrix}$의 두 특잇값이 모두 $\sqrt5$다. 스펙트럼 오차는 $\mathbf{A}_1$과 같고 프로베니우스 오차는 $\sqrt{10}$으로 더 크다. 프로베니우스 노름에서도 $\sigma_k=\sigma_{k+1}>0$이면 유일하지 않다. $2\times2$ 단위행렬의 랭크 1 근사로 $\operatorname{diag}(1,0)$과 $\operatorname{diag}(0,1)$은 오차가 같다.
- **특이벡터의 부호**: 두 번 구한 SVD의 $\mathbf{u}_i$만 비교하면 같은 행렬에서도 부호가 반대로 나올 수 있다. 비교할 대상은 $\mathbf{u}_i\mathbf{v}_i^\top$이고, 특잇값이 겹치면 해당 항들의 합이다.
- **제곱으로 잃는 정밀도**: $\mathbf{A}^\top\mathbf{A}$는 존재 증명에는 좋지만 수치 계산에는 불리하다. 특잇값의 비가 $10^{-9}$이면 고윳값의 비는 $10^{-18}$이 되어 배정밀도의 상대 정밀도 약 $10^{-16}$ 아래로 내려간다. 라이브러리의 SVD는 이 곱을 만들지 않는다.
- **행렬 오차와 손실**: Eckart-Young 정리는 가중치 행렬 사이의 거리에 관한 결과다. 선형층의 출력 오차는 $\lVert(\mathbf{A}-\mathbf{A}_k)\mathbf{x}\rVert\le\sigma_{k+1}\lVert\mathbf{x}\rVert$로 묶이지만, 학습 손실을 최소로 만드는 랭크 $k$ 행렬이 $\mathbf{A}_k$라는 보장은 없다.

## 특잇값과 저랭크가 등장하는 리뷰

- [LoRA](/posts/lora-low-rank-adaptation-of-large-language-model/): 식 (3)의 $\Delta W=BA$가 랭크 $r$ 이하 갱신이며, 파라미터 수가 $dk$에서 $r(d+k)$로 줄고 정사각일 때 비율이 $2r/d_{\text{model}}$이라는 계산에 쓰인다.
- [SVDiff](/posts/svdiff-compact-parameter-space-for-diffusion-fin/): 식 (2)에서 사전학습 가중치의 $U$와 $V$를 고정하고 특잇값에 더할 이동량 $\min(M,N)$개만 학습하며, 변화량을 랭크 1 행렬의 합으로 전개한다.
- [GaLore](/posts/galore-memory-efficient-llm-training-by-gradient/): $T$ 스텝마다 그래디언트의 SVD에서 앞의 $r$개 왼쪽 특이벡터를 골라 투영 행렬로 쓰고, 식 (9)에서 그래디언트의 안정 랭크를 두 노름의 비로 묶는다.
- [Deletion Tuning](/posts/deleting-weights/): 변화량의 기하를 안정 랭크와 특잇값 벡터의 이동으로 비교하고, 주요 가중치 위치를 $W_0$의 최적 랭크 128 근사에서 고른다.
- [Personalized Residuals](/posts/personalized-residuals-for-concept-driven-text-t/): 출력 투영마다 $\Delta W_i=A_iB_i$를 더하며, $r_i=0.05m_i$일 때 $2m_ir_i$개의 파라미터가 해당 가중치 $m_i^2$개의 약 10%가 된다.

## 참고문헌

- Carl Eckart, Gale Young, *The Approximation of One Matrix by Another of Lower Rank*, Psychometrika 1936. <https://doi.org/10.1007/BF02288367>
- Nathan Halko, Per-Gunnar Martinsson, Joel A. Tropp, *Finding structure with randomness: Probabilistic algorithms for constructing approximate matrix decompositions*, arXiv 2009. <https://arxiv.org/abs/0909.4061>
- Edward J. Hu, Yelong Shen, Phillip Wallis 외, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv 2021. <https://arxiv.org/abs/2106.09685>
