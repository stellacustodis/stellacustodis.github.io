---
title: "핀홀 카메라와 볼륨 렌더링"
date: 2026-12-27 09:24:00 +0900
categories:
  - AI
  - Math
tags: [math, volume-rendering, camera-model, nerf, gaussian-splatting]
description: "핀홀 투영에서 광선을 얻고, 투과율 ODE를 풀어 렌더링 적분과 알파 합성을 유도한 뒤 3D 가우시안의 화면 공분산까지 계산한다."
permalink: /posts/math-volume-rendering/
math: true
---

[3D Gaussian Splatting 리뷰](/posts/3d-gaussian-splatting-for-real-time-radiance-fie/)에서 렌더러를 움직이는 식은 둘이다. 하나는 3차원 공분산을 화면 타원으로 옮기는 $\boldsymbol{\Sigma}'=\mathbf{J}\mathbf{W}\boldsymbol{\Sigma}\mathbf{W}^\top\mathbf{J}^\top$이고, 다른 하나는 깊이순으로 겹친 스플랫의 색을 더하는 $\sum_i\mathbf{c}_i\alpha_i\prod_{j<i}(1-\alpha_j)$다. 첫 식의 $\mathbf{J}$는 무엇을 미분한 행렬이고, 둘째 식의 곱은 어디서 나오는가.

답은 서로 다른 곳에 있다. $\mathbf{J}$는 핀홀 카메라가 깊이로 나누는 연산을 미분한 것이고, 곱은 광선이 입자에 부딪히지 않을 확률의 ODE를 푼 결과다. 아래에서는 카메라 식으로 픽셀마다 광선을 만들고, 그 광선 위의 렌더링 적분을 합으로 바꾼 다음, 가우시안의 투영으로 돌아온다.

## 핀홀 투영과 픽셀에서 되돌린 광선

세계 좌표의 점 $\mathbf{x}\in\mathbb{R}^3$를 카메라 좌표로 옮기는 회전과 평행이동을 **외부 파라미터**라고 한다.

$$
\mathbf{x}_c=\mathbf{R}\mathbf{x}+\mathbf{t},\qquad \mathbf{R}\in SO(3)
$$

카메라 좌표축은 $x$가 오른쪽, $y$가 아래, $z$가 앞이다. $\mathbf{R}^{-1}=\mathbf{R}^\top$이고 이 변환의 역은 $(\mathbf{R}^\top,-\mathbf{R}^\top\mathbf{t})$다([SO(3)와 SE(3), 쿼터니언](/posts/math-rotations/)). 카메라 중심 $\mathbf{o}$는 카메라 좌표의 원점으로 가는 점이므로 $\mathbf{R}\mathbf{o}+\mathbf{t}=\mathbf{0}$에서 $\mathbf{o}=-\mathbf{R}^\top\mathbf{t}$다. $\mathbf{t}$ 자체는 카메라의 위치가 아니다.

카메라 좌표의 점 $(x,y,z)$, $z>0$과 원점을 잇는 직선은 $s(x,y,z)$로 쓸 수 있다. 이 직선이 평면 $z=f$와 만나려면 $sz=f$, 곧 $s=f/z$여야 하고, 만나는 점의 앞 두 좌표는 $(fx/z,\,fy/z)$다. 여기에 축별 픽셀 밀도를 곱해 초점 거리를 픽셀 단위 $f_x,f_y$로 바꾸고 주점 $(c_x,c_y)$를 더하면 픽셀 좌표가 된다.

$$
u=f_x\frac{x}{z}+c_x,\qquad v=f_y\frac{y}{z}+c_y
$$

양변에 $z$를 곱하면 $zu=f_xx+c_xz$, $zv=f_yy+c_yz$로 우변이 $(x,y,z)$에 대해 선형이다. $\tilde{\mathbf{u}}=(u,v,1)^\top$로 두면 두 식과 $z=z$를 행렬 하나로 묶을 수 있다.

$$
z\,\tilde{\mathbf{u}}=\mathbf{K}(\mathbf{R}\mathbf{x}+\mathbf{t}),\qquad
\mathbf{K}=\begin{pmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{pmatrix}
\tag{1}
$$

$\mathbf{K}$가 **내부 파라미터** 행렬이다. 두 픽셀 축이 직교한다고 보아 비틀림(skew) 성분은 0으로 두었다. 렌즈 왜곡도 없다고 가정한다.

### 역투영

픽셀 하나에서 3차원 점을 되찾으려면 식 (1)을 $\mathbf{x}$에 대해 푼다. $\det\mathbf{K}=f_xf_y\neq0$이므로 $\mathbf{K}$는 가역이다.

$$
\begin{aligned}
\mathbf{R}\mathbf{x}+\mathbf{t}&=z\,\mathbf{K}^{-1}\tilde{\mathbf{u}}
&&\text{왼쪽에 }\mathbf{K}^{-1}\\
\mathbf{x}&=\mathbf{R}^\top(z\,\mathbf{K}^{-1}\tilde{\mathbf{u}}-\mathbf{t})
&&\mathbf{R}^{-1}=\mathbf{R}^\top\\
&=\mathbf{o}+z\,\mathbf{R}^\top\mathbf{K}^{-1}\tilde{\mathbf{u}}
&&\mathbf{o}=-\mathbf{R}^\top\mathbf{t}
\end{aligned}
$$

깊이 $z$는 픽셀만으로 정해지지 않는다. $z>0$을 모두 허용하면 카메라 중심에서 나가는 반직선이 남는다. $\mathbf{K}^{-1}\tilde{\mathbf{u}}$를 풀어 쓰면 방향은 다음과 같다.

$$
\mathbf{d}_z=\mathbf{R}^\top
\begin{pmatrix}(u-c_x)/f_x\\(v-c_y)/f_y\\1\end{pmatrix},
\qquad
\mathbf{d}=\frac{\mathbf{d}_z}{\lVert\mathbf{d}_z\rVert}
\tag{2}
$$

$\mathbf{o}+z\mathbf{d}_z$에서 매개변수는 깊이이고, $\mathbf{r}(t)=\mathbf{o}+t\mathbf{d}$에서 매개변수는 거리다. 회전은 길이를 바꾸지 않으므로 $\lVert\mathbf{d}_z\rVert=\sqrt{1+(u-c_x)^2/f_x^2+(v-c_y)^2/f_y^2}\ge1$이고, 두 매개변수는 $t=z\lVert\mathbf{d}_z\rVert$로 이어진다. 스칼라 $t$는 광선 위의 거리이며 평행이동 $\mathbf{t}$와 다른 양이다.

## 투과율의 ODE와 적분인자

이제 광선 하나를 고정하고 단위 방향 $\mathbf{d}$를 쓴다. $\sigma(t)$는 $\sigma(\mathbf{r}(t))$의 줄임이며, 구간 $[t_n,t_f]$에서 0 이상이고 유계이며 조각별 연속이라고 가정한다. 이 글의 $\sigma$는 표준편차나 특잇값이 아니라 길이의 역수를 단위로 갖는 밀도다.

밀도의 뜻은 다음 가정에 들어 있다. $t$까지 부딪히지 않고 온 광선이 $(t,t+\Delta]$에서 부딪힐 조건부 확률은 $\sigma(t)\Delta+o(\Delta)$이고, $o(\Delta)$는 구간 안에서 고르게 작다. **투과율** $T(t)$는 $t_n$에서 $t$까지 한 번도 부딪히지 않을 확률이다. $t+\Delta$까지 살아남으려면 $t$까지 살아남고 다음 $\Delta$에서도 살아남아야 한다.

$$
\begin{aligned}
T(t+\Delta)&=T(t)\bigl(1-\sigma(t)\Delta-o(\Delta)\bigr)
&&\text{조건부 확률}\\
\frac{T(t+\Delta)-T(t)}{\Delta}&=-\sigma(t)T(t)-T(t)\frac{o(\Delta)}{\Delta}
&&\text{이항 후 나눔}
\end{aligned}
$$

$\Delta\to0$으로 보내면 $\sigma$가 연속인 점에서 다음 ODE를 얻는다. 길이 0인 구간에서는 부딪히지 않으므로 초깃값은 1이다.

$$
\frac{dT}{dt}=-\sigma(t)T(t),\qquad T(t_n)=1
\tag{3}
$$

$T$로 나누어 $d\log T$를 적분하려면 $T\neq0$을 먼저 알아야 한다. 적분인자를 쓰면 그 조건이 필요 없다. $\tau(t)=\int_{t_n}^{t}\sigma(s)\,ds$로 두자. $\tau$는 연속이고, $\sigma$가 연속인 점에서 $\tau'=\sigma$다.

$$
\begin{aligned}
\frac{d}{dt}\bigl(e^{\tau}T\bigr)
&=\tau'e^{\tau}T+e^{\tau}\frac{dT}{dt}&&\text{곱의 미분}\\
&=\sigma e^{\tau}T-e^{\tau}\sigma T&&\tau'=\sigma,\ \text{식 (3)}\\
&=0
\end{aligned}
$$

$e^{\tau}T$는 $\sigma$의 연속 구간마다 상수이고 전체에서 연속이므로 $[t_n,t_f]$ 전체에서 상수다. $t=t_n$에서 값이 $e^0\cdot1=1$이므로 해가 하나로 정해진다.

$$
T(t)=e^{-\tau(t)}=\exp\!\left(-\int_{t_n}^{t}\sigma(s)\,ds\right)
\tag{4}
$$

$\tau$를 광학적 두께라고 한다. $\sigma$가 유계이면 $\tau$가 유한하므로 $T(t)>0$이다. 완전히 불투명한 표면은 $\tau\to\infty$인 극한에서만 나온다. 또 적분은 구간별로 더해지므로 투과율은 구간별로 곱해진다. 합성식에 나타나는 곱은 이 성질에서 나온다.

## 첫 충돌 위치의 분포로 읽는 렌더링 적분

광선이 처음 부딪히는 위치를 확률변수 $S$라고 하자. $t_f$까지 부딪히지 않으면 $S>t_f$로 둔다. 투과율의 정의가 곧 $P(S>t)=T(t)$이므로 누적분포함수는 $1-T(t)$이고, 이를 미분하면 밀도가 나온다.

$$
p(t)=\frac{d}{dt}\bigl(1-T(t)\bigr)=-\frac{dT}{dt}=T(t)\sigma(t),
\qquad t\in[t_n,t_f]
\tag{5}
$$

$T(t)$는 $t$까지 도달할 확률이고 $\sigma(t)\,dt$는 도달한 광선이 그 자리에서 멈출 확률이다. $\sigma(t)$만으로는 조건부 비율일 뿐 $S$의 밀도가 아니다.

위치 $t$에서 부딪힌 광선이 색 $\mathbf{c}(t)$를 가져온다고 하자. $\mathbf{c}$는 유계이고 조각별 연속이라고 가정한다. 부딪히지 않은 광선에 0을 주면 기대 색은 다음 적분이다.

$$
\mathbf{C}=\int_{t_n}^{t_f}T(t)\sigma(t)\mathbf{c}(t)\,dt
=\mathbb{E}\bigl[\mathbf{c}(S)\,\mathbf{1}\{S\le t_f\}\bigr]
\tag{6}
$$

이것이 입자가 빛을 흡수하면서 방출하는 모형의 렌더링 적분이다. 가중치의 총량은 식 (5)를 적분해 얻는다.

$$
\int_{t_n}^{t_f}T\sigma\,dt=-\int_{t_n}^{t_f}\frac{dT}{dt}\,dt
=T(t_n)-T(t_f)=1-T(t_f)
$$

$\sigma$가 유계이면 이 값은 1보다 작다. 남은 $T(t_f)=P(S>t_f)$는 구간을 통과한 광선의 몫이다. 뒤에 배경색 $\mathbf{c}_{\mathrm{bg}}$가 있으면 $\mathbf{C}+T(t_f)\mathbf{c}_{\mathrm{bg}}$가 전체 기대 색이 된다. 반대로 부딪힌 광선만의 평균 색이 필요하면 $T(t_f)<1$일 때 $\mathbf{C}/(1-T(t_f))$로 나눈다.

색 대신 위치를 넣은 $\int T\sigma t\,dt$는 $\mathbb{E}[S\,\mathbf{1}\{S\le t_f\}]$다. 이 값도 총량이 $1-T(t_f)$인 가중치로 잰 깊이이므로, 투과율이 남는 광선에서는 부딪힌 위치의 평균보다 작다($t_n\ge0$이고 $T(t_f)<1$일 때).

식 (6)은 기댓값이므로 표본으로도 추정할 수 있다. 표본 추정의 분산과 중요도 표집은 [몬테카를로 추정과 중요도 표집](/posts/math-monte-carlo-gradient/)에서 다룬다.

## 구간별 상수 밀도가 만드는 알파 합성

$t_n=t_1<t_2<\dots<t_{N+1}=t_f$로 나누고 $\delta_i=t_{i+1}-t_i$로 둔다. 구간 $[t_i,t_{i+1})$에서 $\sigma(t)=\sigma_i$, $\mathbf{c}(t)=\mathbf{c}_i$로 상수라고 가정한다. 구간 시작점의 투과율은 식 (4)에서 $T_i=T(t_i)=\exp(-\sum_{j<i}\sigma_j\delta_j)$다. 구간 안에서는 $T(t)=T_ie^{-\sigma_i(t-t_i)}$이므로 구간 $i$의 기여를 정확히 적분할 수 있다.

$$
\begin{aligned}
\int_{t_i}^{t_{i+1}}T(t)\sigma_i\mathbf{c}_i\,dt
&=T_i\mathbf{c}_i\int_0^{\delta_i}\sigma_ie^{-\sigma_is}\,ds
&&s=t-t_i\\
&=T_i\mathbf{c}_i\bigl[-e^{-\sigma_is}\bigr]_0^{\delta_i}
&&\text{원시함수}\\
&=T_i\bigl(1-e^{-\sigma_i\delta_i}\bigr)\mathbf{c}_i
&&\text{양 끝 대입}
\end{aligned}
$$

$\sigma_i=0$이면 양변이 모두 0이라 따로 다룰 필요가 없다. $\alpha_i=1-e^{-\sigma_i\delta_i}$로 두면 $\alpha_i$는 구간 $i$에 도달한 광선이 그 안에서 멈출 조건부 확률이고, $e^{-\sigma_j\delta_j}=1-\alpha_j$다. 지수의 합을 곱으로 바꾸면 알파 합성식이 된다.

$$
\hat{\mathbf{C}}=\sum_{i=1}^{N}w_i\mathbf{c}_i,\qquad
w_i=T_i\alpha_i,\qquad T_i=\prod_{j=1}^{i-1}(1-\alpha_j)
\tag{7}
$$

첫 구간에서는 빈 곱이므로 $T_1=1$이다. 가중치의 합은 $T_{i+1}=T_i(1-\alpha_i)$를 써서 구한다.

$$
\begin{aligned}
w_i&=T_i-T_i(1-\alpha_i)=T_i-T_{i+1}&&\text{더하고 뺌}\\
\sum_{i=1}^{N}w_i&=T_1-T_{N+1}&&\text{망원 합}\\
&=1-\prod_{i=1}^{N}(1-\alpha_i)&&T_1=1
\end{aligned}
\tag{8}
$$

$w_i=T_i-T_{i+1}$은 $S$가 구간 $i$에 떨어질 확률이다. 식 (8)은 $\alpha_i$가 어떻게 만들어졌는지와 무관한 항등식이므로 $1-e^{-\sigma\delta}$에서 오지 않은 불투명도에도 성립한다. $\alpha_i\in[0,1]$이면 합은 1을 넘지 않는다.

같은 합을 뒤에서부터 계산할 수도 있다. $\mathbf{B}_{N+1}=\mathbf{c}_{\mathrm{bg}}$에서 시작해 $\mathbf{B}_i=\alpha_i\mathbf{c}_i+(1-\alpha_i)\mathbf{B}_{i+1}$을 반복한다. $\mathbf{B}_1$을 펼치면 $\mathbf{c}_i$에는 $\alpha_i$와 앞선 모든 $(1-\alpha_j)$가 곱해지고 $\mathbf{c}_{\mathrm{bg}}$에는 $T_{N+1}$이 곱해져 식 (7)에 배경 항을 더한 값과 같다.

### 근사가 들어가는 자리

식 (7)은 밀도와 색이 구간별 상수이면 정확하다. 매끄러운 $\sigma,\mathbf{c}$에서는 상수로 바꾼 만큼 오차가 생긴다. 두 함수가 두 번 연속미분 가능하고, 폭 $\delta$인 균일 구간의 중점 $m_i$에서 값을 읽는다고 하자. $e_i=T(t_i)-T_i$로 두면 적분과 합의 차이는 두 항으로 갈라진다.

$$
\mathbf{C}-\hat{\mathbf{C}}
=\sum_i\int_{t_i}^{t_{i+1}}p(t)\bigl(\mathbf{c}(t)-\mathbf{c}_i\bigr)dt
+\sum_i\mathbf{c}_i(e_i-e_{i+1})
$$

첫째 항에서 $\mathbf{c}(t)-\mathbf{c}_i=\mathbf{c}'(m_i)(t-m_i)+O(\delta^2)$이고 $p(t)=p(m_i)+O(\delta)$다. 가장 큰 항은 $\int(t-m_i)\,dt=0$으로 사라지고 구간마다 $O(\delta^3)$이 남아 합은 $O(\delta^2)$다. 둘째 항에서 $e_1=0$이므로 합의 순서를 바꾸면 $\sum_{i\ge2}(\mathbf{c}_i-\mathbf{c}_{i-1})e_i-\mathbf{c}_Ne_{N+1}$이 된다. 중점 규칙의 $\tau$ 오차가 $O(\delta^2)$이므로 $e_i=O(\delta^2)$이고, 색의 이웃 차이는 $O(\delta)$이며 항의 수는 $1/\delta$에 비례한다. 따라서 이 항도 $O(\delta^2)$다. 중점 대신 구간의 왼쪽 끝 값을 쓰면 상쇄가 없어 일반적으로 $O(\delta)$로 떨어진다.

## 3D 가우시안을 화면 타원으로 옮기는 국소 아핀 근사

세계 좌표의 가우시안 $\mathcal{N}(\boldsymbol{\mu},\boldsymbol{\Sigma})$를 화면으로 보낸다. $\boldsymbol{\Sigma}$는 양의 정부호라고 가정한다. 외부 파라미터는 아핀 변환이므로 카메라 좌표에서도 정확히 가우시안이다([가우시안의 합, 곱, 조건부 분포](/posts/math-gaussian/)). 3DGS 표기에 맞춰 뷰 변환의 선형 부분을 $\mathbf{W}=\mathbf{R}$로 쓴다.

$$
\mathbf{x}_c\sim\mathcal{N}(\boldsymbol{\mu}_c,\ \mathbf{W}\boldsymbol{\Sigma}\mathbf{W}^\top),
\qquad \boldsymbol{\mu}_c=\mathbf{W}\boldsymbol{\mu}+\mathbf{t}
$$

그다음 투영 $\pi(x,y,z)=(f_xx/z+c_x,\ f_yy/z+c_y)$는 $z$로 나누므로 아핀이 아니고, 결과도 가우시안이 아니다. 그래서 중심 $\boldsymbol{\mu}_c=(\mu_x,\mu_y,\mu_z)$, $\mu_z>0$에서 1차 테일러 전개로 바꾼다.

$$
\pi(\mathbf{x}_c)\approx\pi(\boldsymbol{\mu}_c)
+\mathbf{J}(\mathbf{x}_c-\boldsymbol{\mu}_c)
$$

$u=f_xx/z+c_x$의 편미분은 $\partial u/\partial x=f_x/z$, $\partial u/\partial y=0$, $\partial u/\partial z=-f_xx/z^2$이고 $v$도 마찬가지다. 중심에서 평가하면 야코비안은 다음과 같다.

$$
\mathbf{J}=\begin{pmatrix}
f_x/\mu_z&0&-f_x\mu_x/\mu_z^2\\
0&f_y/\mu_z&-f_y\mu_y/\mu_z^2
\end{pmatrix}
\tag{9}
$$

근사한 변환은 아핀이므로 화면 공분산은 정의에서 바로 나온다. $\boldsymbol{\Delta}=\mathbf{x}_c-\boldsymbol{\mu}_c$로 두면 $\mathbb{E}[\boldsymbol{\Delta}]=\mathbf{0}$이다.

$$
\begin{aligned}
\boldsymbol{\Sigma}_{\mathrm{2D}}
&=\mathbb{E}\bigl[(\mathbf{J}\boldsymbol{\Delta})(\mathbf{J}\boldsymbol{\Delta})^\top\bigr]
&&\text{공분산 정의}\\
&=\mathbf{J}\,\mathbb{E}[\boldsymbol{\Delta}\boldsymbol{\Delta}^\top]\,\mathbf{J}^\top
&&\text{상수 행렬}\\
&=\mathbf{J}\mathbf{W}\boldsymbol{\Sigma}\mathbf{W}^\top\mathbf{J}^\top
&&\text{카메라 공분산}
\end{aligned}
\tag{10}
$$

3DGS 리뷰의 식 (5)는 $\mathbf{J}$를 $3\times3$으로 두고 결과의 세 번째 행과 열을 버린다. $(a,b)$ 성분은 $\mathbf{J}$의 $a$행과 $b$행만 쓰므로 왼쪽 위 $2\times2$ 블록은 식 (10)과 같다. 또 $\mathbf{J}^\top\mathbf{v}$의 앞 두 성분이 $f_xv_1/\mu_z$, $f_yv_2/\mu_z$여서 $\mathbf{v}\neq\mathbf{0}$이면 0이 아니다. 따라서 $\boldsymbol{\Sigma}_{\mathrm{2D}}$도 양의 정부호이고 역행렬을 쓸 수 있다.

### 무시되는 방향과 근사 오차

식 (9)에 $\boldsymbol{\mu}_c$를 곱하면 첫 성분이 $f_x\mu_x/\mu_z-f_x\mu_x/\mu_z=0$이고 둘째도 0이다. $\mathbf{J}$가 지우는 방향은 카메라에서 가우시안 중심으로 가는 광선이다. 아핀 근사는 모든 픽셀의 광선을 이 중심 광선과 평행한 직선으로 바꾸고, 그 방향으로 3차원 가우시안을 적분해 화면 가우시안의 모양을 얻는 것과 같다. 3DGS는 꼭짓값이 1인 지수 부분만 쓰고, 여기에 학습한 불투명도를 곱해 픽셀의 $\alpha$로 삼는다.

오차의 크기도 정확히 계산된다. $u$ 방향에서 실제 변위를 통분한다.

$$
\begin{aligned}
f_x\Bigl(\frac{\mu_x+\Delta_x}{\mu_z+\Delta_z}-\frac{\mu_x}{\mu_z}\Bigr)
&=\frac{f_x(\mu_z\Delta_x-\mu_x\Delta_z)}{\mu_z(\mu_z+\Delta_z)}
&&\text{통분}\\
&=\frac{f_x(\mu_z\Delta_x-\mu_x\Delta_z)}{\mu_z^2}
\cdot\frac{\mu_z}{\mu_z+\Delta_z}
&&\mu_z\text{로 묶음}
\end{aligned}
$$

앞의 분수는 식 (9)의 첫 행이 주는 선형 변위 $(\mathbf{J}\boldsymbol{\Delta})_u$다. $v$도 같은 계산이므로 $\mu_z+\Delta_z>0$인 점에서 다음이 성립한다.

$$
\pi(\boldsymbol{\mu}_c+\boldsymbol{\Delta})-\pi(\boldsymbol{\mu}_c)
=\frac{\mu_z}{\mu_z+\Delta_z}\,\mathbf{J}\boldsymbol{\Delta}
\tag{11}
$$

방향은 정확하고 길이만 $\mu_z/(\mu_z+\Delta_z)$배 어긋난다. 깊이 변화가 없는 점($\Delta_z=0$)에서는 오차가 없고, 깊이 퍼짐이 중심 깊이에 견줘 클수록 오차가 커진다. 카메라 가까이 있거나 시선 방향으로 긴 가우시안이 문제가 된다. 가우시안의 지지집합은 전체 공간이라 $z\le0$에도 질량이 남고, 정확한 투영의 공분산은 $z=0$ 근처에서 적분이 발산해 정의되지 않는다. 식 (10)은 그 값의 근사가 아니라 중심 부근에서 선형화한 변환의 공분산이다.

## 카메라 한 대, 세 구간, 가우시안 하나

### 점의 투영과 역투영

$f_x=f_y=100$, $c_x=c_y=50$으로 두고 외부 파라미터는 $z$축 둘레 90도 회전과 평행이동으로 잡는다.

$$
\mathbf{R}=\begin{pmatrix}0&-1&0\\1&0&0\\0&0&1\end{pmatrix},\qquad
\mathbf{t}=\begin{pmatrix}0.5\\0\\2\end{pmatrix},\qquad
\mathbf{x}=\begin{pmatrix}1\\0\\2\end{pmatrix}
$$

$\mathbf{R}\mathbf{x}=(0,1,2)$이므로 $\mathbf{x}_c=(0.5,1,4)$다. 픽셀은 $u=100\cdot0.5/4+50=62.5$, $v=100\cdot1/4+50=75$다.

되돌릴 때는 $\mathbf{K}^{-1}\tilde{\mathbf{u}}=(0.125,0.25,1)$에서 시작한다. $\mathbf{R}^\top(a,b,c)=(b,-a,c)$이므로 $\mathbf{d}_z=(0.25,-0.125,1)$이고, $\mathbf{o}=-\mathbf{R}^\top\mathbf{t}=(0,0.5,-2)$다. 깊이 4를 넣으면 $\mathbf{o}+4\mathbf{d}_z=(1,0,2)$로 원래 점이 나온다. $\lVert\mathbf{d}_z\rVert=\sqrt{1.078125}\approx1.0383$이므로 카메라에서 점까지의 거리는 깊이 4가 아니라 약 4.1533이다.

### 세 구간의 합성

색을 스칼라로 두고 세 구간을 합성한다. 구간 경계는 0, 0.5, 1, 2다.

| $i$ | $\sigma_i$ | $\delta_i$ | $\sigma_i\delta_i$ | $\alpha_i$ | $T_i$ | $w_i$ | $c_i$ | $w_ic_i$ |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.2 | 0.5 | 0.1 | 0.0952 | 1.0000 | 0.0952 | 1.0 | 0.0952 |
| 2 | 1.0 | 0.5 | 0.5 | 0.3935 | 0.9048 | 0.3560 | 0.2 | 0.0712 |
| 3 | 3.0 | 1.0 | 3.0 | 0.9502 | 0.5488 | 0.5215 | 0.6 | 0.3129 |

색은 $0.0952+0.0712+0.3129=0.4793$이다. 가중치 합은 $0.9727$이고, 남은 투과율은 $T_4=e^{-3.6}\approx0.0273$이라 둘을 더하면 1이다. 밝기 1인 배경이 있으면 $0.4793+0.0273=0.5066$이 된다. 셋째 구간은 $\alpha_3$이 가장 크지만 앞의 두 구간이 광선의 약 45%를 막아 가중치는 0.5215에 그친다.

### 가우시안의 화면 공분산

같은 카메라로 중심 $\boldsymbol{\mu}=(1,0,2)$, 공분산 $\boldsymbol{\Sigma}=\operatorname{diag}(0.04,0.01,0.09)$인 가우시안을 본다. 회전이 세계 $x$축을 카메라 $y$축으로 보내므로 $\mathbf{W}\boldsymbol{\Sigma}\mathbf{W}^\top=\operatorname{diag}(0.01,0.04,0.09)$다. 중심의 카메라 좌표가 $(0.5,1,4)$이므로 식 (9)는 다음과 같다.

$$
\mathbf{J}=\begin{pmatrix}25&0&-3.125\\0&25&-6.25\end{pmatrix}
$$

식 (10)의 성분을 하나씩 계산한다.

$$
\begin{aligned}
(\boldsymbol{\Sigma}_{\mathrm{2D}})_{uu}&=25^2\cdot0.01+3.125^2\cdot0.09
=6.25+0.8789=7.1289\\
(\boldsymbol{\Sigma}_{\mathrm{2D}})_{vv}&=25^2\cdot0.04+6.25^2\cdot0.09
=25+3.5156=28.5156\\
(\boldsymbol{\Sigma}_{\mathrm{2D}})_{uv}&=(-3.125)(-6.25)\cdot0.09=1.7578
\end{aligned}
$$

카메라 좌표의 공분산은 대각인데 화면에서는 비대각 성분이 생겼다. 중심이 광축에서 벗어나 있어 깊이 변화가 $u$와 $v$를 함께 움직이기 때문이다.

픽셀 $(65,75)$는 중심에서 $(2.5,0)$만큼 떨어져 있다. $\det\boldsymbol{\Sigma}_{\mathrm{2D}}\approx200.1953$이므로 역행렬의 $uu$ 성분은 $28.5156/200.1953\approx0.1424$이고, 가우시안 값은 $\exp(-\tfrac12\cdot0.1424\cdot2.5^2)\approx0.6407$이다. 학습한 불투명도가 0.8이면 이 픽셀의 알파는 $0.8\cdot0.6407\approx0.5126$이다. 깊이가 1표준편차인 0.3만큼 먼 점에서는 식 (11)의 배율이 $4/4.3\approx0.9302$여서 선형 근사가 실제 변위를 약 7.5% 길게 잡는다.

### 표본과 ODE 수치해로 확인

아래 코드는 식 (4)를 쓰지 않고 정의에서 출발한다. 길이 $10^{-5}$인 미소 구간마다 확률 $\sigma\Delta$로 멈추는 광선을 뽑아 합성식과 비교하고, 매끄러운 밀도에서는 식 (3)의 수치해와 중점 구적을 비교한다. 마지막으로 3차원 표본을 정확한 핀홀 식으로 투영해 식 (10)과 견준다.

```python
import numpy as np
from scipy.integrate import solve_ivp

rng = np.random.default_rng(0)
n = 400_000

def composite(edges, sigma, color):
    alpha = 1 - np.exp(-sigma * np.diff(edges))
    trans = np.concatenate([[1.0], np.cumprod(1 - alpha)])
    w = trans[:-1] * alpha
    return w @ color, w.sum()

# 세 구간 광선: 미소 구간마다 확률 sigma*step으로 멈춘다
edges = np.array([0.0, 0.5, 1.0, 2.0])
sigma, color = np.array([0.2, 1.0, 3.0]), np.array([1.0, 0.2, 0.6])
step, seen, alive = 1e-5, np.zeros(n), np.ones(n, dtype=bool)
for s, d, c in zip(sigma, np.diff(edges), color):
    stop = alive & (rng.geometric(s * step, n) <= round(d / step))
    seen[stop] = c
    alive &= ~stop
print("합성식 [색, 가중치 합]:", np.round(composite(edges, sigma, color), 4))
print("표본   [색, 멈춘 비율]:", np.round([seen.mean(), 1 - alive.mean()], 4))

# 매끄러운 밀도: ODE 수치해와 중점 구적
sig = lambda t: 4 * np.exp(-(t - 1) ** 2 / 0.08)
col = lambda t: 0.5 + 0.4 * np.sin(3 * t)
ode = solve_ivp(lambda t, y: [-sig(t) * y[0], sig(t) * y[0] * col(t)],
                (0, 2), [1.0, 0.0], rtol=1e-10, atol=1e-12, max_step=0.05)
approx = []
for m in (8, 64):
    e = np.linspace(0, 2, m + 1)
    mid = (e[1:] + e[:-1]) / 2
    approx.append(composite(e, sig(mid), col(mid))[0])
print("색 [ODE, 구간 8개, 구간 64개]:", np.round([ode.y[1, -1], *approx], 5))

# 가우시안 투영: 표본은 정확한 핀홀 식으로 보낸다
R = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
t, mu = np.array([0.5, 0, 2]), np.array([1.0, 0, 2])
S, f = np.diag([0.04, 0.01, 0.09]), 100.0
x, y, z = R @ mu + t
J = np.array([[f / z, 0, -f * x / z**2], [0, f / z, -f * y / z**2]])
P = J @ R @ S @ R.T @ J.T
print("아핀 근사 [uu, uv, vv]:", np.round(P[[0, 0, 1], [0, 1, 1]], 4))
for eps in (0.1, 1.0):
    Xc = rng.multivariate_normal(mu, eps**2 * S, n) @ R.T + t
    Q = np.cov((f * Xc[:, :2] / Xc[:, 2:] + 50).T) / eps**2
    print(f"표본, 크기 {eps}배 [uu, uv, vv]:", np.round(Q[[0, 0, 1], [0, 1, 1]], 4))
```

```text
합성식 [색, 가중치 합]: [0.4793 0.9727]
표본   [색, 멈춘 비율]: [0.4793 0.9727]
색 [ODE, 구간 8개, 구간 64개]: [0.56652 0.55999 0.56642]
아핀 근사 [uu, uv, vv]: [ 7.1289  1.7578 28.5156]
표본, 크기 0.1배 [uu, uv, vv]: [ 7.1317  1.7304 28.53  ]
표본, 크기 1.0배 [uu, uv, vv]: [ 7.3178  1.8581 29.0825]
```

첫 두 줄은 표본 오차 안에서 일치한다. 셋째 줄에서는 구간을 잘게 나눈 값이 ODE 수치해에 가까워진다. 가우시안을 0.1배로 줄이고 공분산을 원래 크기로 환산한 표본은 식 (10)과 표본 오차 안에서 맞는다. 원래 크기에서는 $\Delta_z/\mu_z$의 표준편차가 0.075라 식 (11)의 배율이 만드는 차이가 더해진다. 이 예에서 $z=0$은 중심에서 13표준편차 넘게 떨어져 있어 발산을 일으키는 표본은 사실상 나오지 않는다.

## 규약과 길이 단위에서 어긋나는 곳

- **외부 파라미터의 방향.** 식 (1)의 $(\mathbf{R},\mathbf{t})$는 세계에서 카메라로 간다. 데이터가 카메라에서 세계로 가는 자세를 주면 그 회전은 $\mathbf{R}^\top$이고 평행이동은 $\mathbf{o}$다. 위 예에서 $\mathbf{o}=(0,0.5,-2)$인데 $-\mathbf{t}$나 $-\mathbf{R}\mathbf{t}$를 쓰면 다른 위치에서 광선이 출발한다.
- **카메라 축.** $y$가 위, $-z$가 앞인 규약에서는 카메라 좌표에 $\operatorname{diag}(1,-1,-1)$이 곱해진다. 역투영 방향은 $\bigl((u-c_x)/f_x,\,-(v-c_y)/f_y,\,-1\bigr)$로 바뀌고 식 (9)의 부호도 함께 바뀐다.
- **깊이 간격과 거리 간격.** 밀도는 단위 길이당 확률이므로 $\delta_i$는 거리여야 한다. $\mathbf{d}_z$처럼 정규화하지 않은 방향을 쓰면 매개변수 간격에 $\lVert\mathbf{d}_z\rVert$를 곱한다. 픽셀 $(62.5,75)$에서 이를 빠뜨리면 광학적 두께가 약 3.7% 작아지고, 화면 가장자리로 갈수록 차이가 커진다.
- **$1-e^{-\sigma\delta}$ 대신 $\sigma\delta$.** 둘은 $\sigma\delta$가 작을 때만 가깝다. 위 예에서 $T_i\sigma_i\delta_i$를 더하면 $0.1+0.4524+1.6464=2.1989$로 1을 넘는다.
- **투과율에 현재 구간을 넣는 실수.** $T_i$의 곱은 $j=i-1$에서 끝난다. 갱신한 투과율로 색을 더하면 구간마다 $(1-\alpha_i)$가 한 번 더 곱해지고, 위 예의 가중치 합은 0.9727이 아니라 0.3280이 된다.
- **순서.** 식 (8)의 합은 순서를 바꿔도 같지만 색은 다르다. 세 구간을 거꾸로 놓으면 색이 0.4793에서 0.5769로 바뀐다. 합성 전에 깊이순 정렬이 필요한 이유다.
- **구간 길이의 번호.** 이 글과 NeRF는 $\delta_i=t_{i+1}-t_i$를 쓰고, $\delta_i=t_i-t_{i-1}$로 적는 문헌도 있다. 앞의 것은 표본의 값을 그 뒤 구간에, 뒤의 것은 그 앞 구간에 배정한다. 균일하지 않은 표본에서는 두 결과가 다르다.

## 리뷰 속의 투영식과 합성식

- [NeRF](/posts/nerf-representing-scenes-as-neural-radiance-fiel/): 식 (1)이 이 글의 식 (6)이며, 식 (5)의 가중치 $w_i$를 합으로 나눠 fine 샘플을 뽑을 구간별 상수 PDF로 쓴다.
- [3D Gaussian Splatting](/posts/3d-gaussian-splatting-for-real-time-radiance-fie/): 식 (1)에서 (3)까지가 투과율을 $1-\alpha_j$의 곱으로 바꾸는 과정이고, 식 (5)가 화면 공분산 $\mathbf{J}\mathbf{W}\boldsymbol{\Sigma}\mathbf{W}^\top\mathbf{J}^\top$다.
- [2D Gaussian Splatting](/posts/2d-gaussian-splatting-for-geometrically-accurate/): 식 (12)의 합성 가중치 $\omega_i=a_i\prod_{j<i}(1-a_j)$를 색뿐 아니라 깊이 왜곡 손실과 법선 손실에도 쓰고, 식 (2)의 국소 아핀 변환이 중심에서 멀어질수록 어긋나는 점을 체적 가우시안의 투영 오차로 든다.
- [Text2NeRF](/posts/text2nerf-text-driven-3d-scene-generation-with-n/): 식 (1)과 (2)가 같은 가중치 $T\sigma$로 색과 깊이를 적분하며, 깊이를 가중치 총합 $1-T(t_f)$로 나누지 않는다.
- [Advances in 3D Generation](/posts/advances-in-3d-generation-a-survey/): NeRF를 정리한 식 (1)이 알파 합성식이고, $T_{i+1}=T_i(1-\alpha_i)$로 색을 먼저 누적한 뒤 투과율을 갱신하는 순서를 설명한다.

## 참고문헌

- Richard Hartley, Andrew Zisserman, *Multiple View Geometry in Computer Vision*, Cambridge University Press 2004. <https://doi.org/10.1017/CBO9780511811685>
- N. Max, *Optical models for direct volume rendering*, IEEE Transactions on Visualization and Computer Graphics 1995. <https://doi.org/10.1109/2945.468400>
- Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik 외, *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*, arXiv 2020. <https://arxiv.org/abs/2003.08934>
- Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler 외, *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, arXiv 2023. <https://arxiv.org/abs/2308.04079>
