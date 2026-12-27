---
title: "등변성과 구면조화"
date: 2026-12-27 09:23:00 +0900
categories:
  - AI
  - Math
tags: [math, equivariance, spherical-harmonics, group-theory, 3d-gaussian-splatting]
description: "합성곱, 순열 등변층, E(n) 등변층의 형태를 교환 조건에서 유도하고 구면조화의 직교성과 Wigner D, 등변 흐름이 만드는 불변 밀도를 계산한다."
permalink: /posts/math-equivariance/
math: true
---

[Deep Sets 리뷰](/posts/sets/)의 보조정리 3은 층 $\sigma(\boldsymbol{\Theta}\mathbf{x})$가 순열 등변이려면 $\boldsymbol{\Theta}=\lambda\mathbf{I}+\gamma\mathbf{1}\mathbf{1}^\top$이어야 한다고 말한다. 이 꼴이 순열과 교환된다는 사실은 곱셈 한 번으로 확인된다. 다른 꼴이 왜 없는지는 따로 유도해야 한다. 3D Gaussian Splatting의 색에도 비슷한 질문이 있다. 가우시안마다 저장한 구면조화 계수는 장면을 회전할 때 함께 바뀌어야 하는데, 그 변환이 어떤 행렬인지 알아야 한다.

두 질문은 모두 "입력을 변환하면 출력이 어떤 규칙으로 따라 변하는가"를 묻는다. 이 규칙을 식으로 적은 것이 등변성이다. 아래에서는 교환 조건 하나에서 합성곱, 순열 등변층, E(n) 등변층의 형태를 끌어낸다. 이어서 회전에 대한 등변 함수인 구면조화를 만들고, 등변 사상이 불변 밀도를 만드는 조건을 유도한다.

## 군 작용과 두 가지 조건

군 $G$는 결합법칙을 만족하는 곱, 항등원 $e$, 역원을 갖춘 집합이다. 순열 전체 $S_N$, 회전 전체 $SO(3)$, 평행이동 전체가 그 예다. 군의 원소 $g$마다 가역행렬 $\rho(g)$를 대응시키고 다음 두 식이 성립하면, $\rho$를 벡터공간 위의 선형 작용 또는 표현(representation)이라 한다.

$$
\rho(e)=\mathbf{I},\qquad \rho(gh)=\rho(g)\rho(h)
$$

입력 공간의 작용을 $\rho_X$, 출력 공간의 작용을 $\rho_Y$라 하자. 모든 $g\in G$와 모든 $\mathbf{x}$에 대해 다음이 성립할 때 $f$를 각각 **불변**(invariant), **등변**(equivariant)이라 한다.

$$
\begin{aligned}
\text{불변:}\quad & f(\rho_X(g)\mathbf{x})=f(\mathbf{x})\\
\text{등변:}\quad & f(\rho_X(g)\mathbf{x})=\rho_Y(g)f(\mathbf{x})
\end{aligned}
$$

불변은 $\rho_Y(g)=\mathbf{I}$인 등변이다. 평행이동 $\mathbf{x}\mapsto\mathbf{x}+\mathbf{t}$처럼 선형이 아닌 작용에도 같은 정의를 쓴다.

정의에서 두 가지가 바로 나온다. 첫째, 등변 함수의 합성은 등변이다. $f_1$의 출력 작용과 $f_2$의 입력 작용이 $\rho_Y$로 같다고 하자.

$$
\begin{aligned}
f_2(f_1(\rho_X(g)\mathbf{x}))
&=f_2(\rho_Y(g)f_1(\mathbf{x})) && (f_1\text{ 등변})\\
&=\rho_Z(g)f_2(f_1(\mathbf{x})) && (f_2\text{ 등변})
\end{aligned}
$$

$f_2$가 불변이면 $\rho_Z(g)=\mathbf{I}$이므로 전체도 불변이다. 등변층을 쌓고 마지막에 불변 풀링을 두는 구조의 근거다.

둘째, 등변성은 생성원에서만 확인하면 된다. $g$와 $h$에서 성립하면 $gh$에서도 성립하기 때문이다.

$$
\begin{aligned}
f(\rho_X(gh)\mathbf{x})
&=f(\rho_X(g)\rho_X(h)\mathbf{x}) && (\text{작용의 정의})\\
&=\rho_Y(g)f(\rho_X(h)\mathbf{x}) && (g\text{의 등변})\\
&=\rho_Y(g)\rho_Y(h)f(\mathbf{x}) && (h\text{의 등변})\\
&=\rho_Y(gh)f(\mathbf{x}) && (\text{작용의 정의})
\end{aligned}
$$

함수에도 군이 작용한다. 이때는 인자에 역원이 들어간다.

$$
(T_g f)(\mathbf{x})=f(g^{-1}\mathbf{x})
$$

역원을 써야 곱의 순서가 맞는다. $(T_gT_hf)(\mathbf{x})=(T_hf)(g^{-1}\mathbf{x})=f(h^{-1}g^{-1}\mathbf{x})=f((gh)^{-1}\mathbf{x})$이므로 $T_gT_h=T_{gh}$다. 그래프를 오른쪽으로 $a$만큼 옮긴 함수가 $f(x-a)$인 것과 같은 이유다.

층이 선형이고 $f(\mathbf{x})=\mathbf{W}\mathbf{x}$이면 등변 조건은 모든 $\mathbf{x}$에서 성립하는 행렬 등식이 된다.

$$
\mathbf{W}\rho_X(g)=\rho_Y(g)\mathbf{W}\qquad(\text{모든 }g\in G) \tag{1}
$$

식 (1)은 $\mathbf{W}$에 대한 연립일차방정식이다. 해공간의 차원이 등변 선형층의 자유 파라미터 수다.

## 교환 조건이 강제하는 가중치 공유

군이 좌표의 번호를 바꾸는 경우를 먼저 푼다. $\rho(g)\mathbf{e}_j=\mathbf{e}_{g\cdot j}$이면 $\rho(g)$는 순열 행렬이고 $\rho(g)^{-1}=\rho(g)^\top$다. 입력과 출력에 같은 작용을 쓰면 식 (1)은 $\mathbf{W}=\rho(g)^\top\mathbf{W}\rho(g)$가 된다. 이 식의 $(i,j)$ 원소를 읽는다.

$$
\begin{aligned}
W_{ij}
&=\mathbf{e}_i^\top\rho(g)^\top\mathbf{W}\rho(g)\mathbf{e}_j && (\text{식 (1)})\\
&=\mathbf{e}_{g\cdot i}^\top\,\mathbf{W}\,\mathbf{e}_{g\cdot j}=W_{g\cdot i,\,g\cdot j} && (\rho(g)\mathbf{e}_j=\mathbf{e}_{g\cdot j})
\end{aligned}
\tag{2}
$$

군이 번호 쌍 $(i,j)$를 $(i',j')$로 옮길 수 있으면 두 가중치는 같아야 한다. 가중치 공유의 모양은 번호 쌍의 궤도(orbit)가 정한다.

### 이동: 합성곱

길이 $K$인 신호의 번호를 $K$로 나눈 나머지로 보고, 이동 $a$가 $j\mapsto j+a$로 작용한다고 하자. 신호에는 $(T_a\mathbf{x})_i=x_{i-a}$로 작용한다. 식 (2)는 $W_{ij}=W_{i+a,\,j+a}$이고, $a=-j$를 넣으면 다음을 얻는다.

$$
W_{ij}=W_{i-j,\,0}=:k_{i-j},\qquad
(\mathbf{W}\mathbf{x})_i=\sum_{j}k_{i-j}\,x_j
$$

이동과 교환되는 선형층은 순환 합성곱뿐이다. 역으로 $k$를 어떻게 잡아도 등변이다.

$$
\begin{aligned}
(\mathbf{W}T_a\mathbf{x})_i
&=\sum_j k_{i-j}\,x_{j-a} && (T_a\text{의 정의})\\
&=\sum_{j'}k_{(i-a)-j'}\,x_{j'} && (j'=j-a)\\
&=(\mathbf{W}\mathbf{x})_{i-a}=(T_a\mathbf{W}\mathbf{x})_i
\end{aligned}
$$

자유 파라미터는 $K^2$개에서 $K$개로 줄어든다. 커널을 $3$칸이나 $5$칸으로 제한하는 것은 등변성에서 나온 결과가 아니라 국소성이라는 별도의 선택이다. 무한 격자에서도 커널의 절댓값 합과 신호의 상한이 유한하면 합의 순서를 바꿀 수 있어 두 번째 계산이 그대로 성립한다.

같은 구조를 군 전체로 넓힐 수 있다. 유한군 $G$ 위의 신호 $x$와 필터 $\psi$에 대해 다음과 같이 정의한다.

$$
(x\star\psi)(g)=\sum_{h\in G}x(h)\,\psi(g^{-1}h)
$$

입력을 $T_ux$로 바꾸면 출력도 $T_u$만큼 옮겨진다.

$$
\begin{aligned}
((T_ux)\star\psi)(g)
&=\sum_h x(u^{-1}h)\,\psi(g^{-1}h) && (T_u\text{의 정의})\\
&=\sum_{h'}x(h')\,\psi(g^{-1}uh') && (h=uh')\\
&=\sum_{h'}x(h')\,\psi((u^{-1}g)^{-1}h') && (\text{역원의 곱})\\
&=(x\star\psi)(u^{-1}g)=(T_u(x\star\psi))(g)
\end{aligned}
$$

Cohen과 Welling의 군 등변 합성곱망이 쓰는 구조다. $G$를 평행이동과 90도 회전으로 이루어진 군으로 잡으면 특징맵이 회전 방향을 나타내는 축을 하나 더 갖는다.

### 순열: 두 개의 숫자

집합 원소의 수를 $N$이라 하자. Deep Sets 리뷰에서는 $M$으로 적는다. 원소가 스칼라이면 $\mathbf{x}\in\mathbb{R}^N$이고, 식 (2)는 모든 순열 $\pi\in S_N$에 대해 $\Theta_{ij}=\Theta_{\pi(i)\pi(j)}$를 요구한다. $N\ge2$일 때 번호 쌍을 두 경우로 나눈다.

- 대각 $i=j$: $\pi(1)=i$인 순열이 있으므로 $\Theta_{ii}=\Theta_{11}$이다.
- 비대각 $i\ne j$: $\pi(1)=i$, $\pi(2)=j$인 순열이 있으므로 $\Theta_{ij}=\Theta_{12}$다.

순열은 일대일이라 대각 쌍을 비대각 쌍으로 옮기지 못한다. 두 값 사이에는 더 이상 제약이 없다. $\gamma=\Theta_{12}$, $\lambda=\Theta_{11}-\Theta_{12}$로 두면 비대각 원소는 $\gamma$, 대각 원소는 $\lambda+\gamma$가 되어 다음 형태만 남는다.

$$
\boldsymbol{\Theta}=\lambda\mathbf{I}+\gamma\mathbf{1}\mathbf{1}^\top,\qquad
(\boldsymbol{\Theta}\mathbf{x})_i=\lambda x_i+\gamma\sum_{j=1}^{N}x_j
$$

역으로 $\mathbf{P}\mathbf{1}=\mathbf{1}$, $\mathbf{1}^\top\mathbf{P}=\mathbf{1}^\top$이므로 이 행렬은 모든 순열 행렬 $\mathbf{P}$와 교환된다.

비선형 함수를 붙인 $\sigma(\boldsymbol{\Theta}\mathbf{x})$에서는 조건을 한 번 더 확인해야 한다. 원소별 $\sigma$는 순열과 교환되므로 등변 조건은 $\sigma(\boldsymbol{\Theta}\mathbf{P}\mathbf{x})=\sigma(\mathbf{P}\boldsymbol{\Theta}\mathbf{x})$다. $\sigma$가 시그모이드처럼 단사이면 $\sigma$를 벗겨 $\boldsymbol{\Theta}\mathbf{P}=\mathbf{P}\boldsymbol{\Theta}$를 얻는다. ReLU는 단사가 아니지만 결론은 같다. 한 행씩 보아 모든 $\mathbf{x}$에서 $\operatorname{ReLU}(\mathbf{a}^\top\mathbf{x})=\operatorname{ReLU}(\mathbf{b}^\top\mathbf{x})$라 하자. $\mathbf{a}\ne\mathbf{0}$이면 열린 반공간 $\mathbf{a}^\top\mathbf{x}>0$에서 두 일차함수가 같아 $\mathbf{a}=\mathbf{b}$다. $\mathbf{a}=\mathbf{0}$이면 모든 $\mathbf{x}$에서 $\mathbf{b}^\top\mathbf{x}\le0$이므로 $\mathbf{b}=\mathbf{0}$이다. 반면 $\sigma$가 상수 함수이면 어떤 $\boldsymbol{\Theta}$도 등변이 되어 필요조건이 깨진다.

원소가 $d$차원 벡터이고 $\mathbf{X}\in\mathbb{R}^{N\times d}$이면, 입력 채널 $b$에서 출력 채널 $a$로 가는 $N\times N$ 행렬마다 같은 논증을 적용한다. 입력의 $b$열만 0이 아니게 두고 출력의 $a$열만 읽으면 스칼라 경우와 같은 조건이 나오기 때문이다. 쌍마다 $\lambda_{ba}$, $\gamma_{ba}$가 생기고, 이를 행렬로 모으면 다음과 같다.

$$
\mathbf{Y}=\mathbf{X}\boldsymbol{\Lambda}+\mathbf{1}\mathbf{1}^\top\mathbf{X}\boldsymbol{\Gamma},
\qquad \boldsymbol{\Lambda},\boldsymbol{\Gamma}\in\mathbb{R}^{d\times d'}
$$

숫자로 확인한다. $\lambda=2$, $\gamma=0.5$, $\mathbf{x}=(1,3,-2)^\top$로 둔다.

1. 합은 $1+3-2=2$이고 $\gamma$를 곱하면 $1$이다.
2. $\lambda\mathbf{x}=(2,6,-4)^\top$에 $1$을 더하면 $(3,7,-3)^\top$이다.
3. 입력을 $(3,-2,1)^\top$로 섞으면 합은 그대로 $2$이고, 출력은 $(6,-4,2)^\top+\mathbf{1}=(7,-3,3)^\top$이다.

3의 출력은 2의 출력을 입력과 같은 순서로 섞은 것이다.

## 거리와 상대 벡터로 만드는 E(n) 등변층

$n$차원 공간의 점 $\mathbf{x}_1,\dots,\mathbf{x}_N\in\mathbb{R}^n$에 직교행렬 $\mathbf{Q}\in O(n)$과 평행이동 $\mathbf{t}$가 $\mathbf{x}_i\mapsto\mathbf{Q}\mathbf{x}_i+\mathbf{t}$로 작용한다. 이 변환 전체가 유클리드 군 $E(n)$이다. 반사를 빼고 $\det\mathbf{Q}=1$만 남기면 $SE(n)$이다. 회전행렬의 성질은 [SO(3)와 SE(3), 쿼터니언](/posts/math-rotations/)에서 다룬다.

점 두 개로 만들 수 있는 재료부터 정한다. 평행이동을 상쇄하려면 차 $\mathbf{r}=\mathbf{x}_i-\mathbf{x}_j$를 쓴다. $\mathbf{r}$은 $\mathbf{Q}\mathbf{r}$로 변한다. 이제 $\mathbf{g}(\mathbf{Q}\mathbf{r})=\mathbf{Q}\mathbf{g}(\mathbf{r})$을 모든 $\mathbf{Q}\in O(n)$에서 만족하는 벡터값 함수 $\mathbf{g}$의 형태를 구한다. $\mathbf{r}\ne\mathbf{0}$이고 $\hat{\mathbf{r}}=\mathbf{r}/\lVert\mathbf{r}\rVert$일 때 다음 행렬을 고른다.

$$
\mathbf{Q}_r=2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top-\mathbf{I}
$$

$\mathbf{Q}_r$은 대칭이고 $\mathbf{Q}_r^2=4\hat{\mathbf{r}}\hat{\mathbf{r}}^\top-4\hat{\mathbf{r}}\hat{\mathbf{r}}^\top+\mathbf{I}=\mathbf{I}$이므로 직교행렬이다. $\mathbf{r}$은 그대로 두고 $\mathbf{r}$에 수직인 성분의 부호를 뒤집는다. 따라서 $\mathbf{g}(\mathbf{r})=\mathbf{g}(\mathbf{Q}_r\mathbf{r})=\mathbf{Q}_r\mathbf{g}(\mathbf{r})$이고, $\mathbf{g}(\mathbf{r})$의 수직 성분은 자기 자신의 음수와 같아 0이다. 남는 것은 $\mathbf{g}(\mathbf{r})=c(\mathbf{r})\,\mathbf{r}$이다. 이를 등변 조건에 다시 넣는다.

$$
c(\mathbf{Q}\mathbf{r})\,\mathbf{Q}\mathbf{r}=\mathbf{Q}\,c(\mathbf{r})\,\mathbf{r}
\quad\Longrightarrow\quad c(\mathbf{Q}\mathbf{r})=c(\mathbf{r})
$$

길이가 같은 두 벡터는 어떤 직교행렬로 서로 옮겨지므로 $c$는 $\lVert\mathbf{r}\rVert$만의 함수다. $\mathbf{r}=\mathbf{0}$에서는 $\mathbf{Q}=-\mathbf{I}$를 넣어 $\mathbf{g}(\mathbf{0})=\mathbf{0}$을 얻는다. 두 점의 좌표와 불변 스칼라만 쓰는 등변 벡터는 "거리의 함수 곱하기 상대 벡터"가 전부다.

Satorras 등의 EGNN 층은 이 재료를 그대로 쓴다. $\mathbf{h}_i$는 회전과 이동에 변하지 않는 특징이고 $C$는 상수다.

$$
\begin{aligned}
\mathbf{m}_{ij}&=\phi_e\big(\mathbf{h}_i,\mathbf{h}_j,\lVert\mathbf{x}_i-\mathbf{x}_j\rVert^2\big)\\
\mathbf{x}_i'&=\mathbf{x}_i+C\sum_{j\ne i}(\mathbf{x}_i-\mathbf{x}_j)\,\phi_x(\mathbf{m}_{ij})\\
\mathbf{h}_i'&=\phi_h\Big(\mathbf{h}_i,\sum_{j\ne i}\mathbf{m}_{ij}\Big)
\end{aligned}
\tag{3}
$$

$\phi_x$의 출력은 스칼라다. 모든 점에 $\mathbf{Q}$, $\mathbf{t}$를 적용하고 순서대로 계산한다. 먼저 거리가 변하지 않는다.

$$
\begin{aligned}
\lVert(\mathbf{Q}\mathbf{x}_i+\mathbf{t})-(\mathbf{Q}\mathbf{x}_j+\mathbf{t})\rVert^2
&=\lVert\mathbf{Q}(\mathbf{x}_i-\mathbf{x}_j)\rVert^2 && (\mathbf{t}\text{ 상쇄})\\
&=(\mathbf{x}_i-\mathbf{x}_j)^\top\mathbf{Q}^\top\mathbf{Q}(\mathbf{x}_i-\mathbf{x}_j)\\
&=\lVert\mathbf{x}_i-\mathbf{x}_j\rVert^2 && (\mathbf{Q}^\top\mathbf{Q}=\mathbf{I})
\end{aligned}
$$

그러므로 $\mathbf{m}_{ij}$와 $\mathbf{h}_i'$은 불변이다. 좌표 갱신은 다음과 같다.

$$
\begin{aligned}
&\mathbf{Q}\mathbf{x}_i+\mathbf{t}
+C\sum_{j\ne i}\mathbf{Q}(\mathbf{x}_i-\mathbf{x}_j)\,\phi_x(\mathbf{m}_{ij})\\
&\quad=\mathbf{Q}\Big(\mathbf{x}_i
+C\sum_{j\ne i}(\mathbf{x}_i-\mathbf{x}_j)\,\phi_x(\mathbf{m}_{ij})\Big)+\mathbf{t}
=\mathbf{Q}\mathbf{x}_i'+\mathbf{t}
\end{aligned}
$$

첫 등호는 $\phi_x$가 스칼라라서 $\mathbf{Q}$를 합 밖으로 꺼낼 수 있다는 점만 쓴다. $\phi_e,\phi_x,\phi_h$는 어떤 신경망이어도 된다.

평면의 세 점 $\mathbf{x}_1=(0,0)$, $\mathbf{x}_2=(1,0)$, $\mathbf{x}_3=(0,2)$에서 $\phi_x=1/(1+\lVert\mathbf{x}_i-\mathbf{x}_j\rVert^2)$, $C=1/2$로 두고 첫 점을 갱신한다.

1. 제곱거리는 $1$과 $4$, 가중치는 $1/2$과 $1/5$이다.
2. 상대 벡터는 $(-1,0)$과 $(0,-2)$, 가중합은 $(-0.5,-0.4)$다.
3. $\mathbf{x}_1'=\tfrac12(-0.5,-0.4)=(-0.25,-0.2)$다.

이번에는 90도 회전 $(x,y)\mapsto(-y,x)$과 이동 $\mathbf{t}=(3,0)$을 먼저 적용한다. 세 점은 $(3,0)$, $(3,1)$, $(1,0)$이 된다. 제곱거리는 다시 $1$과 $4$이고, 상대 벡터는 $(0,-1)$과 $(2,0)$이다. 가중합 $(0.4,-0.5)$의 절반을 $(3,0)$에 더하면 $(3.2,-0.25)$다. 원래 결과를 회전하고 옮긴 값도 $(0.2,-0.25)+(3,0)=(3.2,-0.25)$로 같다.

## 조화다항식으로 정의하는 구면조화

EGNN의 특징은 불변 스칼라와 벡터뿐이다. 방향에 따라 더 복잡하게 변하는 양을 다루려면 단위구면 $S^2$ 위의 함수를 회전에 맞게 분해할 기저가 필요하다. 단위벡터를 $\mathbf{u}=(x,y,z)^\top$로, 극각을 $\vartheta$, 방위각을 $\varphi$로 적는다. 즉 $\mathbf{u}=(\sin\vartheta\cos\varphi,\ \sin\vartheta\sin\varphi,\ \cos\vartheta)^\top$다.

$\mathbb{R}^3$ 위의 $\ell$차 동차다항식 $p$ 가운데 $\Delta p=\partial_x^2p+\partial_y^2p+\partial_z^2p=0$인 것 전체를 $\mathcal{H}_\ell$이라 하자. **차수 $\ell$의 구면조화**(spherical harmonics)는 $\mathcal{H}_\ell$의 원소를 구면에 제한한 함수다. 조화 조건을 빼면 차수가 구분되지 않는다. 예를 들어 $x^2+y^2+z^2$은 2차 동차다항식이지만 구면에서는 상수 $1$과 같다. 이 다항식의 라플라시안은 $6$이므로 $\mathcal{H}_2$에 들지 않는다. $p(\mathbf{x})=\lVert\mathbf{x}\rVert^\ell p(\mathbf{x}/\lVert\mathbf{x}\rVert)$이므로 구면에서의 값이 $p$ 전체를 정하고, 제한하면서 잃는 정보는 없다.

### 차원은 $2\ell+1$이다

$p$를 $z$의 거듭제곱으로 정리한다. $q_k(x,y)$는 $\ell-k$차 동차다항식이고 $\Delta_2=\partial_x^2+\partial_y^2$이다.

$$
p=\sum_{k=0}^{\ell}\frac{z^k}{k!}\,q_k(x,y),\qquad
\Delta p=\sum_{k=0}^{\ell}\frac{z^k}{k!}\big(q_{k+2}+\Delta_2q_k\big)
$$

둘째 식은 $\partial_z^2(z^k/k!)=z^{k-2}/(k-2)!$을 쓰고 번호를 $2$만큼 옮긴 결과이며, $k>\ell$이면 $q_k=0$으로 둔다. $\Delta p=0$이면 $z$의 각 거듭제곱의 계수가 0이므로 $q_{k+2}=-\Delta_2q_k$다. $q_0$과 $q_1$을 자유롭게 고르면 나머지가 모두 정해진다. $k=\ell-1,\ell$에서는 1차 이하 다항식의 $\Delta_2$가 0이라 조건이 저절로 맞는다. 두 변수 $\ell$차 동차다항식은 $\ell+1$차원, $\ell-1$차는 $\ell$차원이므로 $\dim\mathcal{H}_\ell=(\ell+1)+\ell=2\ell+1$이다.

### 다른 차수는 직교한다

$p\in\mathcal{H}_\ell$, $q\in\mathcal{H}_k$라 하자. 다항식은 매끄러우므로 단위공 $B$에서 그린 항등식을 쓸 수 있다.

$$
\int_B(p\,\Delta q-q\,\Delta p)\,dV
=\int_{S^2}(p\,\partial_rq-q\,\partial_rp)\,dS
$$

두 함수 모두 조화이므로 좌변은 0이다. 동차성 $p(r\mathbf{u})=r^\ell p(\mathbf{u})$를 $r$로 미분하고 $r=1$을 넣으면 $\partial_rp=\ell p$이고, 같은 방법으로 $\partial_rq=kq$다. 우변에 넣는다.

$$
0=(k-\ell)\int_{S^2}p\,q\,dS
$$

$k\ne\ell$이면 적분이 0이다. 차수가 다른 구면조화는 기저를 어떻게 고르든 직교한다.

같은 차수 안에서는 정규직교기저를 하나 고른다. 이를 $Y_{\ell m}$, $m=-\ell,\dots,\ell$로 적는다.

$$
\int_{S^2}Y_{\ell m}\,Y_{\ell'm'}\,dS=\delta_{\ell\ell'}\,\delta_{mm'}
$$

실수값 함수의 표준적인 선택은 연관 르장드르 함수로 쓴다. 아래 식이 이 조건을 만족한다는 사실은 증명 없이 인용한다. $P_\ell$은 르장드르 다항식이고 $P_\ell^m(c)=(1-c^2)^{m/2}\,d^mP_\ell/dc^m$이다.

$$
\begin{aligned}
Y_{\ell m}&=N_{\ell m}\,P_\ell^{\lvert m\rvert}(\cos\vartheta)\cdot
\begin{cases}
\sqrt2\cos m\varphi & (m>0)\\
1 & (m=0)\\
\sqrt2\sin\lvert m\rvert\varphi & (m<0)
\end{cases}\\
N_{\ell m}&=\sqrt{\frac{2\ell+1}{4\pi}\,
\frac{(\ell-\lvert m\rvert)!}{(\ell+\lvert m\rvert)!}}
\end{aligned}
$$

2차까지 구면 위의 다항식으로 쓰면 다음과 같다.

| $\ell$ | $m$ | $Y_{\ell m}(\mathbf{u})$ | 계수 값 |
|---|---|---|---|
| 0 | 0 | $\sqrt{1/(4\pi)}$ | 0.2821 |
| 1 | $-1,0,1$ | $\sqrt{3/(4\pi)}\,y$, $\ \sqrt{3/(4\pi)}\,z$, $\ \sqrt{3/(4\pi)}\,x$ | 0.4886 |
| 2 | $-2,-1,1$ | $\sqrt{15/(4\pi)}\,xy$, $\ \sqrt{15/(4\pi)}\,yz$, $\ \sqrt{15/(4\pi)}\,xz$ | 1.0925 |
| 2 | 0 | $\sqrt{5/(16\pi)}\,(3z^2-1)$ | 0.3154 |
| 2 | 2 | $\sqrt{15/(16\pi)}\,(x^2-y^2)$ | 0.5463 |

계수는 적분 세 개로 손으로 확인할 수 있다.

$$
\begin{aligned}
\int_{S^2}x^2\,dS&=\frac{4\pi}{3} && (x^2+y^2+z^2=1\text{과 대칭})\\
\int_{S^2}z^4\,dS&=2\pi\int_{-1}^{1}c^4\,dc=\frac{4\pi}{5} && (c=\cos\vartheta)\\
\int_{S^2}x^2y^2\,dS&=\frac16\Big(4\pi-3\cdot\frac{4\pi}{5}\Big)=\frac{4\pi}{15} && ((x^2+y^2+z^2)^2=1)
\end{aligned}
$$

$3z^2-1$의 제곱 적분은 $9\cdot\frac{4\pi}{5}-6\cdot\frac{4\pi}{3}+4\pi=\frac{16\pi}{5}$이므로 정규화 계수가 $\sqrt{5/(16\pi)}$다. $x^2-y^2$은 $2\cdot\frac{4\pi}{5}-2\cdot\frac{4\pi}{15}=\frac{16\pi}{15}$에서 $\sqrt{15/(16\pi)}$를 얻는다.

구면조화의 유한 선형결합은 $L^2(S^2)$에서 조밀하다. 이 사실도 증명 없이 쓴다. 그러면 제곱적분 가능한 함수 $f$를 $f=\sum_{\ell,m}c_{\ell m}Y_{\ell m}$으로 전개할 수 있고, 양변에 $Y_{\ell m}$을 곱해 적분하면 직교성에서 $c_{\ell m}=\int_{S^2}f\,Y_{\ell m}\,dS$가 나온다. 등호는 $L^2$ 수렴의 의미다.

## 회전은 같은 차수 안에서만 계수를 섞는다

$p\in\mathcal{H}_\ell$을 회전한 $\tilde p(\mathbf{x})=p(\mathbf{R}\mathbf{x})$도 $\ell$차 동차다항식이다. 조화 조건도 유지되는지 연쇄법칙으로 확인한다.

$$
\begin{aligned}
\Delta\tilde p(\mathbf{x})
&=\operatorname{tr}\big(\mathbf{R}^\top\,\nabla^2p(\mathbf{R}\mathbf{x})\,\mathbf{R}\big) && (\text{헤시안의 연쇄법칙})\\
&=\operatorname{tr}\big(\nabla^2p(\mathbf{R}\mathbf{x})\,\mathbf{R}\mathbf{R}^\top\big) && (\text{대각합의 순환})\\
&=(\Delta p)(\mathbf{R}\mathbf{x})=0 && (\mathbf{R}\mathbf{R}^\top=\mathbf{I})
\end{aligned}
$$

따라서 $\tilde p\in\mathcal{H}_\ell$이고, 회전한 기저는 같은 차수의 기저로 다시 쓸 수 있다. $\mathbf{Y}_\ell(\mathbf{u})\in\mathbb{R}^{2\ell+1}$을 $Y_{\ell m}$을 $m$ 순서로 쌓은 벡터라 하면 다음을 만족하는 행렬 $\mathbf{D}^\ell(\mathbf{R})$이 있다.

$$
\mathbf{Y}_\ell(\mathbf{R}\mathbf{u})=\mathbf{D}^\ell(\mathbf{R})\,\mathbf{Y}_\ell(\mathbf{u}) \tag{4}
$$

이 행렬이 **Wigner D 행렬**의 실수 기저 형태다. 식 (4)는 $\mathbf{Y}_\ell$이 회전에 대해 등변이라는 진술이고, 출력 쪽 작용이 $\mathbf{D}^\ell$이다. 세 가지 성질이 따라온다.

첫째, 작용의 조건을 만족한다. $\mathbf{Y}_\ell(\mathbf{R}_1\mathbf{R}_2\mathbf{u})$에 식 (4)를 두 번 쓰면 $\mathbf{D}^\ell(\mathbf{R}_1)\mathbf{D}^\ell(\mathbf{R}_2)\mathbf{Y}_\ell(\mathbf{u})$이고, $\mathbf{Y}_\ell$의 성분은 일차독립이므로 $\mathbf{D}^\ell(\mathbf{R}_1\mathbf{R}_2)=\mathbf{D}^\ell(\mathbf{R}_1)\mathbf{D}^\ell(\mathbf{R}_2)$다.

둘째, 직교행렬이다. 구면의 넓이 요소가 회전에 변하지 않는다는 점과 정규직교성을 쓴다.

$$
\begin{aligned}
\mathbf{I}
&=\int_{S^2}\mathbf{Y}_\ell(\mathbf{R}\mathbf{u})\mathbf{Y}_\ell(\mathbf{R}\mathbf{u})^\top dS && (\mathbf{u}\to\mathbf{R}\mathbf{u}\text{ 치환})\\
&=\mathbf{D}^\ell\Big(\int_{S^2}\mathbf{Y}_\ell\mathbf{Y}_\ell^\top dS\Big)\mathbf{D}^{\ell\top}
=\mathbf{D}^\ell\mathbf{D}^{\ell\top} && (\text{식 (4)})
\end{aligned}
$$

셋째, 적분으로 구할 수 있다. 식 (4)의 오른쪽에 $\mathbf{Y}_\ell(\mathbf{u})^\top$를 곱해 적분하면 $\mathbf{D}^\ell(\mathbf{R})=\int_{S^2}\mathbf{Y}_\ell(\mathbf{R}\mathbf{u})\mathbf{Y}_\ell(\mathbf{u})^\top dS$다.

낮은 차수에서는 익숙한 행렬이 나온다. $\ell=0$이면 $\mathbf{D}^0=1$이다. $\ell=1$이면 $\mathbf{Y}_1(\mathbf{u})=\sqrt{3/(4\pi)}\,(y,z,x)^\top=\sqrt{3/(4\pi)}\,\boldsymbol{\Pi}\mathbf{u}$이고 $\boldsymbol{\Pi}$는 축 순서를 바꾸는 순열 행렬이다. 식 (4)와 비교하면 $\mathbf{D}^1(\mathbf{R})=\boldsymbol{\Pi}\mathbf{R}\boldsymbol{\Pi}^\top$다. 1차 성분은 축 순서만 다른 보통의 벡터다. $\ell=2$에서 $z$축으로 45도 돌리면 $\varphi$가 $\varphi+\pi/4$가 된다. $Y_{22}\propto\cos2\varphi$와 $Y_{2,-2}\propto\sin2\varphi$는 비례상수가 같고, $\cos(2\varphi+\pi/2)=-\sin2\varphi$, $\sin(2\varphi+\pi/2)=\cos2\varphi$이므로 $Y_{22}$는 $-Y_{2,-2}$로, $Y_{2,-2}$는 $Y_{22}$로 간다.

식 (4)는 등변 필터를 만드는 재료이기도 하다. 상대 벡터 $\mathbf{r}\ne\mathbf{0}$에 대해 $w(\lVert\mathbf{r}\rVert)\,\mathbf{Y}_\ell(\mathbf{r}/\lVert\mathbf{r}\rVert)$는 $w$가 어떤 함수든 회전하면 $\mathbf{D}^\ell(\mathbf{R})$만큼 변한다. Tensor field networks가 쓰는 필터가 이 형태다. $\ell=1$이면 "거리의 함수 곱하기 방향"이 되어 식 (3)의 재료와 같아진다.

### 시점에 따라 변하는 색

3DGS의 가우시안 하나에서 색 채널 하나의 값은 관측 방향 $\mathbf{u}$의 함수다. 최대 차수를 $L$로 두면 계수 벡터 $\mathbf{c}_\ell\in\mathbb{R}^{2\ell+1}$로 다음과 같이 쓴다.

$$
C(\mathbf{u})=\sum_{\ell=0}^{L}\mathbf{c}_\ell^\top\,\mathbf{Y}_\ell(\mathbf{u})
$$

계수의 수는 $\sum_{\ell=0}^{L}(2\ell+1)=(L+1)^2$이다. $L=3$이면 채널마다 16개, RGB에 48개다. $\ell=0$ 항은 방향과 무관한 색이고, 높은 차수가 방향에 따른 변화를 더한다. $\mathbf{u}$가 대원을 따라 움직이면 $C$는 각도의 $L$차 이하 삼각다항식이므로, $L$이 작으면 좁은 반사 하이라이트를 표현하기 어렵다.

장면 전체를 $\mathbf{R}$로 돌리면 중심은 $\mathbf{R}\boldsymbol{\mu}$, 공분산은 $\mathbf{R}\boldsymbol{\Sigma}\mathbf{R}^\top$가 된다. 색도 함께 돌아야 하므로 새 계수 $\mathbf{c}_\ell'$은 돌린 방향에서 원래 색을 내야 한다.

$$
\begin{aligned}
\mathbf{c}_\ell'^\top\mathbf{Y}_\ell(\mathbf{R}\mathbf{u})&=\mathbf{c}_\ell^\top\mathbf{Y}_\ell(\mathbf{u}) && (\text{모든 }\mathbf{u})\\
\mathbf{c}_\ell'^\top\mathbf{D}^\ell(\mathbf{R})&=\mathbf{c}_\ell^\top && (\text{식 (4), 일차독립})\\
\mathbf{c}_\ell'&=\mathbf{D}^\ell(\mathbf{R})\,\mathbf{c}_\ell && (\mathbf{D}^\ell\text{ 직교})
\end{aligned}
$$

차수별로 따로 변환되며 $\lVert\mathbf{c}_\ell\rVert$은 회전에 불변이다.

$L=1$에서 숫자를 넣는다. $c_{00}=1$, $\mathbf{c}_1=(0,0,0.5)^\top$이고 성분 순서는 $(y,z,x)$다.

1. $\mathbf{u}=(1,0,0)$에서 색은 $0.2821+0.4886\times0.5=0.5264$다.
2. $z$축 90도 회전은 $\mathbf{u}$를 $(0,1,0)$으로 보낸다. $(y,z,x)$가 $(x,z,-y)$로 바뀌므로 $\mathbf{D}^1$의 행은 $(0,0,1)$, $(0,1,0)$, $(-1,0,0)$이다.
3. $\mathbf{D}^1\mathbf{c}_1=(0.5,0,0)^\top$이고, 방향 $(0,1,0)$에서 색은 $0.2821+0.4886\times0.5=0.5264$다.
4. 계수를 돌리지 않으면 같은 방향의 색이 $0.2821$로 달라진다.

아래 코드는 2차까지의 기저에서 $\mathbf{D}$를 구면 구적으로 구하고, 구적점과 무관한 무작위 방향에서 색을 비교한다.

```python
import numpy as np

rng = np.random.default_rng(0)

def sh(u):
    # 열 순서: 1 | y, z, x | xy, yz, 3z^2-1, xz, x^2-y^2
    x, y, z = u.T
    c1, c2 = np.sqrt(3 / (4 * np.pi)), np.sqrt(15 / (4 * np.pi))
    c20 = np.sqrt(5 / (16 * np.pi))
    return np.stack([
        np.full_like(x, 0.5 / np.sqrt(np.pi)),
        c1 * y, c1 * z, c1 * x,
        c2 * x * y, c2 * y * z, c20 * (3 * z**2 - 1),
        c2 * x * z, 0.5 * c2 * (x**2 - y**2)], axis=1)

# 구면 구적: z는 가우스-르장드르, 방위각은 등간격
nodes, wz = np.polynomial.legendre.leggauss(8)
phi = 2 * np.pi * np.arange(16) / 16
Z, P = np.meshgrid(nodes, phi, indexing="ij")
S = np.sqrt(1 - Z**2)
U = np.stack([S * np.cos(P), S * np.sin(P), Z], axis=-1).reshape(-1, 3)
W = np.repeat(wz * 2 * np.pi / 16, 16)[:, None]

A, _ = np.linalg.qr(rng.normal(size=(3, 3)))
R = A * np.sign(np.linalg.det(A))      # det = +1인 회전

Y = sh(U)
gram = Y.T @ (W * Y)
D = sh(U @ R.T).T @ (W * Y)            # Y(Ru) Y(u)^T의 적분

off = D.copy()                         # 차수가 다른 블록만 남긴다
for b in (slice(0, 1), slice(1, 4), slice(4, 9)):
    off[b, b] = 0
Pi = np.eye(3)[[1, 2, 0]]              # (x, y, z) -> (y, z, x)

c = rng.normal(size=9)                 # 색 채널 하나의 계수
u = rng.normal(size=(1000, 3))
u /= np.linalg.norm(u, axis=1, keepdims=True)
color = sh(u) @ c

print(f"gram - I          : {np.abs(gram - np.eye(9)).max():.1e}")
print(f"cross-degree D    : {np.abs(off).max():.1e}")
print(f"D D^T - I         : {np.abs(D @ D.T - np.eye(9)).max():.1e}")
print(f"D1 - Pi R Pi^T    : {np.abs(D[1:4, 1:4] - Pi @ R @ Pi.T).max():.1e}")
print(f"color, c' = D c   : {np.abs(sh(u @ R.T) @ (D @ c) - color).max():.1e}")
print(f"color, c' = c     : {np.abs(sh(u @ R.T) @ c - color).max():.1e}")
```

```text
gram - I          : 4.0e-15
cross-degree D    : 1.8e-15
D D^T - I         : 2.3e-15
D1 - Pi R Pi^T    : 1.3e-15
color, c' = D c   : 3.6e-15
color, c' = c     : 2.5e+00
```

구적은 이 차수의 다항식에 대해 정확하므로 앞의 다섯 값은 반올림 오차 수준이다. 마지막 줄은 계수를 돌리지 않았을 때 생기는 색의 차이다.

## 등변 사상이 불변 밀도를 만드는 조건

생성 모델에서는 표본 하나의 등변성보다 분포의 불변성이 목표다. 분자의 방향이나 점군의 번호를 바꿔도 확률밀도가 같아야 한다. 등변 신경망과 불변 사전분포를 조합하면 이 성질을 얻는다.

군이 $\mathbb{R}^d$에 선형으로 작용하고 $\lvert\det\rho(g)\rvert=1$이라 하자. 회전, 반사, 순열은 모두 이 조건을 만족한다. 사전밀도는 $p_0(\rho(g)\mathbf{z})=p_0(\mathbf{z})$로 불변이고, $f$는 등변인 미분동형사상(역함수까지 연속 미분 가능한 가역 사상)이다. $\mathbf{x}=f(\mathbf{z})$의 밀도는 [변수변환 공식](/posts/math-change-of-variables/)으로 쓴다.

$$
p(\mathbf{x})=p_0(f^{-1}(\mathbf{x}))\,\lvert\det\mathbf{J}_{f^{-1}}(\mathbf{x})\rvert
$$

먼저 $f^{-1}$도 등변이다. $f(\rho(g)\mathbf{z})=\rho(g)f(\mathbf{z})$에 $\mathbf{z}=f^{-1}(\mathbf{x})$를 넣고 양변에 $f^{-1}$을 적용하면 $\rho(g)f^{-1}(\mathbf{x})=f^{-1}(\rho(g)\mathbf{x})$다. 이 식을 $\mathbf{x}$로 미분한다.

$$
\begin{aligned}
\mathbf{J}_{f^{-1}}(\rho(g)\mathbf{x})\,\rho(g)&=\rho(g)\,\mathbf{J}_{f^{-1}}(\mathbf{x}) && (\text{연쇄법칙})\\
\det\mathbf{J}_{f^{-1}}(\rho(g)\mathbf{x})&=\det\mathbf{J}_{f^{-1}}(\mathbf{x}) && (\det\rho(g)\ne0\text{ 약분})
\end{aligned}
$$

두 결과를 밀도에 넣는다.

$$
\begin{aligned}
p(\rho(g)\mathbf{x})
&=p_0(\rho(g)f^{-1}(\mathbf{x}))\,\lvert\det\mathbf{J}_{f^{-1}}(\mathbf{x})\rvert && (\text{위 두 결과})\\
&=p_0(f^{-1}(\mathbf{x}))\,\lvert\det\mathbf{J}_{f^{-1}}(\mathbf{x})\rvert=p(\mathbf{x}) && (p_0\text{ 불변})
\end{aligned}
$$

1차원의 부호 반전 군 $\{+1,-1\}$이 가장 작은 예다. $p_0=\mathcal{N}(0,1)$은 우함수이고 $f(z)=z^3+z$는 기함수이며 $f'(z)=3z^2+1>0$이라 가역이다. $x=2$이면 $z=1$이고 $p_0(1)=0.2420$, $f'(1)=4$이므로 $p(2)=0.2420/4=0.0605$다. $x=-2$이면 $z=-1$이고 $p_0(-1)$과 $f'(-1)$이 각각 같은 값이라 $p(-2)=0.0605$다.

### 연속 흐름

$f$가 ODE $d\mathbf{x}/dt=\mathbf{v}(\mathbf{x},t)$의 흐름이면 속도장만 등변으로 만들면 된다. $\mathbf{v}(\rho(g)\mathbf{x},t)=\rho(g)\mathbf{v}(\mathbf{x},t)$이고, $\mathbf{v}$와 $\partial\mathbf{v}/\partial\mathbf{x}$가 $(\mathbf{x},t)$에 대해 연속이라 하자. 또 구간 안의 어느 시각, 어느 점에서 출발해도 해가 앞뒤 시간 방향으로 구간 전체에서 존재한다고 하자. 그러면 해는 유일하고 흐름 사상은 초기값에 대해 연속 미분 가능하다. 상미분방정식의 표준 정리이며 증명 없이 쓴다. 시간을 거꾸로 푼 흐름이 역함수이고 같은 정리로 연속 미분 가능하므로, $f$는 미분동형사상이다. 해 $\mathbf{x}(t)$에 대해 $\mathbf{y}(t)=\rho(g)\mathbf{x}(t)$로 두면 다음이 성립한다.

$$
\frac{d\mathbf{y}}{dt}=\rho(g)\mathbf{v}(\mathbf{x},t)=\mathbf{v}(\rho(g)\mathbf{x},t)=\mathbf{v}(\mathbf{y},t)
$$

$\mathbf{y}$는 $\rho(g)\mathbf{x}(0)$에서 출발하는 해다. 해가 유일하므로 흐름 사상이 등변이고, 앞의 결과가 그대로 적용된다.

### 확률적 디코더

가역 사상이 아니라 조건부 분포로 생성할 때는 등변 조건이 $p(\rho(g)\mathbf{x}\mid\rho(g)\mathbf{z})=p(\mathbf{x}\mid\mathbf{z})$로 바뀐다. 사전분포가 불변이면 주변분포도 불변이다.

$$
\begin{aligned}
p(\rho(g)\mathbf{x})
&=\int p(\rho(g)\mathbf{x}\mid\mathbf{z})\,p(\mathbf{z})\,d\mathbf{z}\\
&=\int p(\rho(g)\mathbf{x}\mid\rho(g)\mathbf{z}')\,p(\rho(g)\mathbf{z}')\,d\mathbf{z}' && (\mathbf{z}=\rho(g)\mathbf{z}')\\
&=\int p(\mathbf{x}\mid\mathbf{z}')\,p(\mathbf{z}')\,d\mathbf{z}'=p(\mathbf{x}) && (\text{등변, 불변})
\end{aligned}
$$

둘째 줄에서 $\lvert\det\rho(g)\rvert=1$을 썼다.

### 불변 밀도의 스코어

반대 방향의 관계도 쓸모가 있다. $p$가 양수이고 미분 가능하며 불변이면 $\log p(\rho(g)\mathbf{x})=\log p(\mathbf{x})$를 $\mathbf{x}$로 미분해 $\rho(g)^\top\mathbf{s}(\rho(g)\mathbf{x})=\mathbf{s}(\mathbf{x})$를 얻는다. $\rho(g)$가 직교행렬이면 양변에 $\rho(g)$를 곱해 $\mathbf{s}(\rho(g)\mathbf{x})=\rho(g)\mathbf{s}(\mathbf{x})$다. 불변 분포의 [스코어](/posts/math-score-matching/)는 등변이므로, 이를 근사하는 신경망도 등변으로 설계하는 것이 자연스럽다.

## 부호와 방향, 군의 선택에서 어긋나는 곳

- **함수를 돌리는가, 좌표를 돌리는가.** 장면을 $\mathbf{R}$로 돌리면 계수는 $\mathbf{D}^\ell(\mathbf{R})\mathbf{c}_\ell$이다. 장면은 두고 좌표축을 $\mathbf{R}$로 돌리면 새 좌표에서 장면이 $\mathbf{R}^\top$로 돈 것과 같아 $\mathbf{D}^\ell(\mathbf{R})^\top\mathbf{c}_\ell$을 써야 한다. 문헌에서 자주 보는 $Y_{\ell m}(\mathbf{R}^\top\mathbf{u})=\sum_{m'}D^\ell_{m'm}(\mathbf{R})Y_{\ell m'}(\mathbf{u})$는 번호 위치가 달라 보이지만 식 (4)와 같은 행렬이다. 식 (4)에 $\mathbf{R}^\top$를 넣고 $\mathbf{D}^\ell(\mathbf{R}^\top)=\mathbf{D}^\ell(\mathbf{R})^\top$를 쓰면 된다.
- **관측 방향의 부호.** 동차성에서 $\mathbf{Y}_\ell(-\mathbf{u})=(-1)^\ell\mathbf{Y}_\ell(\mathbf{u})$다. 카메라에서 점으로 가는 방향으로 학습한 계수를 점에서 카메라로 가는 방향으로 평가하면 홀수 차수 항의 부호가 모두 뒤집힌다.
- **기저의 부호와 순서.** 구면조화의 정의에는 $(-1)^m$ 부호를 붙이는 관례(Condon-Shortley)와 복소수 기저가 함께 쓰인다. 복소수 기저에서 $\mathbf{D}^\ell$은 유니터리 행렬이다. 계수와 회전 행렬이 서로 다른 관례를 쓰면 색이 틀어진다.
- **$SO(n)$과 $O(n)$.** 외적 $\mathbf{r}_1\times\mathbf{r}_2$는 회전에는 등변이지만 반사 $-\mathbf{I}$에서는 부호가 그대로여서 $O(3)$ 등변이 아니다. 반대로 $O(3)$ 불변인 출력은 거울상을 구별하지 못한다. 평면에서는 두 점만으로도 차이가 난다. $SO(2)$만 요구하면 $\mathbf{r}$을 90도 돌린 벡터도 등변이라 "거리 곱하기 상대 벡터" 외의 항이 허용된다.
- **원소별 비선형 함수.** ReLU는 순열과 교환되지만 회전과는 교환되지 않는다. $\mathbf{v}=(1,0)$을 180도 돌린 뒤 ReLU를 적용하면 $(0,0)$이고, 먼저 적용하고 돌리면 $(-1,0)$이다. 벡터나 $\ell\ge1$ 계수에는 불변 스칼라를 곱하는 방식으로 비선형성을 넣는다.
- **합성곱의 경계와 보폭.** 순환 경계에서만 유한 길이의 이동 등변이 정확하다. 영 패딩은 경계를 넘는 항을 버리므로 가장자리에서 등식이 깨진다. 보폭이 $s$이면 입력을 $s$의 배수만큼 옮길 때만 출력이 정수 칸만큼 옮겨진다.
- **평행이동 불변 사전분포.** $\mathbb{R}^n$ 전체에서 모든 이동에 불변인 확률밀도는 없다. 불변이면 상수여야 하고, 상수의 적분은 0이거나 무한대다. 그래서 점들의 평균이 0인 부분공간 $\sum_i\mathbf{x}_i=\mathbf{0}$에서 가우시안을 정의하고 흐름도 그 안에 머물게 한다. 이 가우시안은 회전, 반사, 순열에 불변이다.

## 리뷰 속 등변성과 구면조화

- [Deep Sets](/posts/sets/): 보조정리 3의 $\boldsymbol{\Theta}=\lambda\mathbf{I}+\gamma\mathbf{1}\mathbf{1}^\top$가 식 (2)의 순열 경우이며, 식 (4)는 합을 최대 풀링으로 바꾼 등변층이다.
- [Set Transformer](/posts/set-transformer-a-framework-for-attention-based/): Definition 1의 순열 등변 조건 아래 등변인 SAB·ISAB 인코더와 불변인 PMA를 합성해 전체가 순열 불변이라는 Proposition 1을 얻는다.
- [SetVAE](/posts/setvae/): Eq. 16이 확률적 디코더의 불변성 계산과 같은 구조로, Eq. 8의 원소별로 분해된 사전분포와 등변 디코더에서 $p(\pi(x))=p(x)$를 끌어낸다.
- [DiffAssemble](/posts/diffassemble-a-unified-graph-diffusion-model-for/): 2D 조각에는 순환군 $Z_4$에 등변인 ResNet18을, 3D 파편에는 VN-DGCNN의 회전 등변 특징을 쓰며, 표 2에서 이를 비등변이나 불변 인코더로 바꾸면 세 지표가 모두 나빠진다.
- [3D Gaussian Splatting](/posts/3d-gaussian-splatting-for-real-time-radiance-fie/): 가우시안마다 중심, 공분산, 불투명도와 함께 구면조화 계수를 두어 관측 방향에 따른 색을 표현한다.

## 참고문헌

- Taco S. Cohen, Max Welling, *Group Equivariant Convolutional Networks*, arXiv 2016. <https://arxiv.org/abs/1602.07576>
- Nathaniel Thomas, Tess Smidt, Steven Kearnes 외, *Tensor field networks: Rotation- and translation-equivariant neural networks for 3D point clouds*, arXiv 2018. <https://arxiv.org/abs/1802.08219>
- Victor Garcia Satorras, Emiel Hoogeboom, Max Welling, *E(n) Equivariant Graph Neural Networks*, arXiv 2021. <https://arxiv.org/abs/2102.09844>
- Manzil Zaheer, Satwik Kottur, Siamak Ravanbakhsh 외, *Deep Sets*, arXiv 2017. <https://arxiv.org/abs/1703.06114>
