---
title: "측지선과 지수사상, 리만 계량"
date: 2026-12-27 09:22:00 +0900
categories:
  - AI
  - Math
tags: [math, riemannian-geometry, geodesic, exponential-map, flow-matching]
description: "계량에서 측지선 방정식을 유도하고, 구면의 지수·로그사상과 리만 발산이 플로우 매칭의 보간점, 목표 속도, 우도 계산에 어떻게 들어가는지 따라간다."
permalink: /posts/math-riemannian/
math: true
---

단위 구면 위의 서로 다른 두 점 $\mathbf{x}_0,\mathbf{x}_1$을 직선 $(1-t)\mathbf{x}_0+t\mathbf{x}_1$로 이으면 중간 시각의 점은 구면 안쪽으로 들어간다. 지구 표면의 관측치나 회전처럼 휜 공간에 놓인 데이터에서는 이 보간을 그대로 쓸 수 없다. [리만 플로우 매칭](/posts/flow-matching-on-general-geometries/)은 직선 대신 다음 식으로 학습 중간점을 만든다.

$$
\mathbf{x}_t=\exp_{\mathbf{x}_1}\!\bigl(\kappa(t)\log_{\mathbf{x}_1}(\mathbf{x}_0)\bigr),
\qquad \kappa(0)=1,\quad \kappa(1)=0.
\tag{1}
$$

여기서 $\exp$와 $\log$는 스칼라 지수·로그 함수가 아니라 접벡터와 점을 오가는 사상이다. 두 사상은 측지선에서 나오고, 측지선은 계량에서 나온다. 아래에서는 계량, 길이와 에너지, 측지선 방정식, 구면의 지수·로그사상 순서로 식 (1)까지 간다. 시간은 플로우 매칭 방향을 따른다. $t=0$이 노이즈 $\mathbf{x}_0$, $t=1$이 데이터 $\mathbf{x}_1$이며 확산 모델 글의 시간과 반대다.

## 점마다 내적을 하나씩 두는 계량

$d$차원 다양체 $\mathcal{M}$은 각 점 근처를 좌표 $\mathbf{z}=(z^1,\dots,z^d)\in U\subset\mathbb{R}^d$로 매끄럽게 적을 수 있는 공간이다. $z^i$의 위첨자는 거듭제곱이 아니라 성분 번호다. 점 $\mathbf{x}$를 지나는 매끄러운 곡선들의 속도를 모으면 벡터공간이 되고, 이것이 **접공간** $T_{\mathbf{x}}\mathcal{M}$이다.

단위 구면 $S^d\subset\mathbb{R}^{d+1}$에서는 접공간을 바로 적을 수 있다. 구면 위의 곡선은 $\boldsymbol{\gamma}^\top\boldsymbol{\gamma}=1$을 만족하므로 양변을 미분하면 $\boldsymbol{\gamma}^\top\dot{\boldsymbol{\gamma}}=0$이다. 접벡터는 위치 벡터에 수직이다.

$$
T_{\mathbf{x}}S^d=\{\mathbf{v}\in\mathbb{R}^{d+1}\mid \mathbf{x}^\top\mathbf{v}=0\},
\qquad
\mathbf{P}_{\mathbf{x}}=\mathbf{I}-\mathbf{x}\mathbf{x}^\top.
$$

$\mathbf{P}_{\mathbf{x}}$는 임의의 벡터를 이 접공간으로 보내는 직교 사영이다.

**리만 계량** $g$는 점마다 접공간에 내적을 하나씩 정한 것이다. 좌표로는 $\mathbf{z}$에 매끄럽게 의존하는 대칭 양의 정부호 행렬 $\mathbf{G}(\mathbf{z})$로 적는다.

$$
\langle\mathbf{u},\mathbf{w}\rangle_g=\mathbf{u}^\top\mathbf{G}(\mathbf{z})\,\mathbf{w},
\qquad
\lVert\mathbf{u}\rVert_g=\sqrt{\mathbf{u}^\top\mathbf{G}(\mathbf{z})\,\mathbf{u}}.
$$

### 야코비안이 만드는 유도 계량

다양체가 매개화 $\mathbf{x}=f(\mathbf{z})\in\mathbb{R}^n$으로 주어지면 유클리드 공간의 길이를 그대로 물려받을 수 있다. 곡선 $\mathbf{x}(t)=f(\mathbf{z}(t))$에 연쇄법칙을 쓰면 $\dot{\mathbf{x}}=\mathbf{J}_f\dot{\mathbf{z}}$이다. 속도의 제곱 노름은 다음과 같다.

$$
\lVert\dot{\mathbf{x}}\rVert^2
=(\mathbf{J}_f\dot{\mathbf{z}})^\top(\mathbf{J}_f\dot{\mathbf{z}})
=\dot{\mathbf{z}}^\top\mathbf{J}_f^\top\mathbf{J}_f\,\dot{\mathbf{z}}.
$$

따라서 $\mathbf{G}=\mathbf{J}_f^\top\mathbf{J}_f$이다. 이를 유도 계량 또는 풀백(pullback) 계량이라 부른다. $\mathbf{u}^\top\mathbf{G}\mathbf{u}=\lVert\mathbf{J}_f\mathbf{u}\rVert^2$이므로 양의 정부호가 되려면 $\mathbf{J}_f$의 열이 일차독립이어야 한다. $f$가 단사인 것만으로는 부족하다. $f(z)=z^3$은 단사지만 $f'(0)=0$이라 원점에서 계량이 0이 된다.

2차원 구면을 여위도 $\vartheta\in(0,\pi)$와 경도 $\varphi$로 매개화하면 다음과 같다.

$$
f=\begin{pmatrix}\sin\vartheta\cos\varphi\\ \sin\vartheta\sin\varphi\\ \cos\vartheta\end{pmatrix},
\quad
\mathbf{J}_f=\begin{pmatrix}
\cos\vartheta\cos\varphi & -\sin\vartheta\sin\varphi\\
\cos\vartheta\sin\varphi & \sin\vartheta\cos\varphi\\
-\sin\vartheta & 0
\end{pmatrix}.
$$

첫 열의 제곱합은 $\cos^2\vartheta+\sin^2\vartheta=1$, 둘째 열의 제곱합은 $\sin^2\vartheta$이고 두 열의 내적은 서로 지워져 0이다.

$$
\mathbf{G}(\vartheta,\varphi)=\begin{pmatrix}1&0\\0&\sin^2\vartheta\end{pmatrix}.
$$

같은 경도 변화라도 극에 가까울수록 실제 이동 거리가 짧다는 사실이 $\sin^2\vartheta$에 들어 있다. 극에서는 $\sin\vartheta=0$이라 이 좌표를 쓸 수 없다. 구면이 아니라 좌표가 퇴화하는 것이다.

### 계량이 바꾸는 기울기

리만 기울기 $\operatorname{grad}_g h$는 모든 접벡터 $\mathbf{u}$에 대해 $\langle\operatorname{grad}_g h,\mathbf{u}\rangle_g=\nabla h^\top\mathbf{u}$를 만족하는 접벡터로 정의한다. 좌표로 쓰면 $\mathbf{G}\operatorname{grad}_g h=\nabla h$이므로 다음 식을 얻는다.

$$
\operatorname{grad}_g h=\mathbf{G}^{-1}\nabla h.
$$

$\mathbf{G}$에 피셔 정보 행렬을 넣은 경우가 [자연경사](/posts/math-second-order/)다. 유도 계량을 쓰는 구면에서는 $\nabla h^\top\mathbf{u}=(\mathbf{P}_{\mathbf{x}}\nabla h)^\top\mathbf{u}$이므로, 주변 공간에서 구한 기울기를 접공간에 사영하면 리만 기울기가 된다.

## 길이는 매개화에 무관하고 에너지는 등속을 고른다

곡선 $\boldsymbol{\gamma}:[0,1]\to\mathcal{M}$의 속력을 $s(t)=\lVert\dot{\boldsymbol{\gamma}}(t)\rVert_g$로 두고 길이와 에너지를 정의한다.

$$
L(\boldsymbol{\gamma})=\int_0^1 s(t)\,dt,
\qquad
E(\boldsymbol{\gamma})=\frac12\int_0^1 s(t)^2\,dt.
$$

$h(0)=0$, $h(1)=1$이고 $h'\ge0$인 매끄러운 함수로 시간을 바꾸어 $\tilde{\boldsymbol{\gamma}}(\tau)=\boldsymbol{\gamma}(h(\tau))$로 두자. 속력은 $h'(\tau)s(h(\tau))$가 되고, $t=h(\tau)$로 치환하면 길이는 그대로다. 에너지는 달라진다. $s$가 상수 $L$인 곡선을 $h(\tau)=\tau^2$로 다시 매개화하면 $2E=\int_0^1(2\tau L)^2d\tau=\tfrac43L^2$로 커진다.

두 양의 차이는 속력의 분산이다. $L=\int_0^1 s\,dt$가 평균 속력이라는 점을 쓰면 다음을 얻는다.

$$
2E-L^2=\int_0^1 s^2\,dt-L^2=\int_0^1\bigl(s(t)-L\bigr)^2dt\ \ge\ 0.
$$

$s$가 연속이면 등호는 속력이 일정할 때만 성립한다. 속력이 0이 되지 않는 곡선끼리 비교하면 에너지 최소화가 길이 최소화로 이어진다. $\boldsymbol{\gamma}$가 에너지를 최소화하고 $\mathbf{c}$가 끝점이 같은 다른 곡선이라고 하자. $\mathbf{c}$를 등속으로 다시 매개화한 곡선을 $\tilde{\mathbf{c}}$라 하면 다음이 성립한다.

$$
L(\boldsymbol{\gamma})^2\le 2E(\boldsymbol{\gamma})\le 2E(\tilde{\mathbf{c}})
=L(\tilde{\mathbf{c}})^2=L(\mathbf{c})^2.
$$

차례로 위 부등식, $\boldsymbol{\gamma}$의 최소성, 등속일 때의 등호, 길이의 재매개화 불변을 썼다. $\mathbf{c}=\boldsymbol{\gamma}$를 넣으면 모든 부등호가 등호가 되므로 $\boldsymbol{\gamma}$는 등속이다. 에너지에는 제곱근이 없어 미분하기 쉽고, 최소점은 등속 최단 경로다. 그래서 유도에는 에너지를 쓴다.

## 에너지의 정류 조건에서 나오는 측지선 방정식

한 좌표 조각 안에 놓인 $C^2$ 곡선 $\mathbf{z}(t)$를 양 끝을 고정한 채 흔든다. $\boldsymbol{\eta}(0)=\boldsymbol{\eta}(1)=\mathbf{0}$인 매끄러운 $\boldsymbol{\eta}$에 대해 $\mathbf{z}+\varepsilon\boldsymbol{\eta}$를 생각한다. 한 항에 같은 지표가 두 번 나오면 1부터 $d$까지 합하고, $\partial_k=\partial/\partial z^k$로 적는다.

$$
E(\varepsilon)=\frac12\int_0^1
G_{ij}(\mathbf{z}+\varepsilon\boldsymbol{\eta})
(\dot z^i+\varepsilon\dot\eta^i)(\dot z^j+\varepsilon\dot\eta^j)\,dt.
$$

피적분함수가 유한 구간에서 매끄러우므로 미분을 적분 안으로 넣을 수 있다. $G_{ij}=G_{ji}$를 쓰면 속도를 미분해 나온 두 항이 같아져 $\tfrac12$이 사라진다.

$$
\frac{dE}{d\varepsilon}\Big\vert_{0}
=\int_0^1\Bigl[\tfrac12\,\partial_kG_{ij}\,\eta^k\dot z^i\dot z^j
+G_{kj}\,\dot\eta^k\dot z^j\Bigr]dt.
$$

둘째 항을 부분적분한다. 경계항은 $\boldsymbol{\eta}$가 양 끝에서 0이라 사라진다.

$$
\int_0^1 G_{kj}\dot z^j\,\dot\eta^k\,dt
=\bigl[G_{kj}\dot z^j\eta^k\bigr]_0^1
-\int_0^1\frac{d}{dt}\bigl(G_{kj}\dot z^j\bigr)\eta^k\,dt.
$$

정류점에서는 모든 $\boldsymbol{\eta}$에 대해 $dE/d\varepsilon=0$이다. $\eta^k$에 곱해진 연속함수가 어느 시각에 0이 아니라면, 그 근처에서만 같은 부호를 갖는 $\eta^k$를 골라 적분을 0이 아니게 만들 수 있다. 따라서 그 함수는 모든 시각에서 0이다.

$$
\frac{d}{dt}\bigl(G_{kj}\dot z^j\bigr)
=\frac12\,\partial_kG_{ij}\,\dot z^i\dot z^j,
\qquad k=1,\dots,d.
\tag{2}
$$

좌변을 곱의 미분으로 펼치면 $G_{kj}\ddot z^j+\partial_iG_{kj}\dot z^i\dot z^j$이다. 둘째 항은 $\dot z^i\dot z^j$가 $i,j$에 대칭이므로 지표 이름을 바꾼 식과 평균할 수 있다.

$$
\partial_iG_{kj}\,\dot z^i\dot z^j
=\tfrac12\bigl(\partial_iG_{kj}+\partial_jG_{ki}\bigr)\dot z^i\dot z^j.
$$

이를 식 (2)에 넣고 역행렬 성분 $G^{mk}=(\mathbf{G}^{-1})_{mk}$를 곱해 $k$로 합하면 **측지선 방정식**이 된다.

$$
\begin{aligned}
&\ddot z^m+\Gamma^m_{ij}\,\dot z^i\dot z^j=0,\\
&\Gamma^m_{ij}=\tfrac12G^{mk}
\bigl(\partial_iG_{kj}+\partial_jG_{ki}-\partial_kG_{ij}\bigr).
\end{aligned}
\tag{3}
$$

$\Gamma^m_{ij}$는 크리스토펠 기호다. $\mathbf{G}$가 상수면 $\Gamma^m_{ij}=0$이고 해는 직선이다. 여러 좌표 조각을 지나는 곡선에는 조각마다 식 (3)을 적용한다.

이 방정식의 해는 속력이 일정하다. $p_k=G_{kj}\dot z^j$, $S=G_{ij}\dot z^i\dot z^j=p_k\dot z^k$로 두고 $S$를 두 방법으로 미분한다.

$$
\begin{aligned}
\dot S&=\dot G_{ij}\dot z^i\dot z^j+2p_k\ddot z^k
&&\text{(대칭성)}\\
\dot S&=\dot p_k\dot z^k+p_k\ddot z^k
&&\text{(곱의 미분)}\\
&=\tfrac12\dot G_{ij}\dot z^i\dot z^j+p_k\ddot z^k
&&\text{(식 (2))}
\end{aligned}
$$

첫 줄은 마지막 줄의 두 배다. $\dot S=2\dot S$이므로 $\dot S=0$이다.

구면 계량을 식 (2)에 넣으면 두 방정식이 나온다. $k=\vartheta$에서는 $\ddot\vartheta=\tfrac12\partial_\vartheta(\sin^2\vartheta)\dot\varphi^2$, $k=\varphi$에서는 $\frac{d}{dt}(\sin^2\vartheta\,\dot\varphi)=0$이다. 둘째 식을 펼쳐 $\sin^2\vartheta\ne0$으로 나누면 다음과 같다.

$$
\ddot\vartheta=\sin\vartheta\cos\vartheta\,\dot\varphi^2,
\qquad
\ddot\varphi=-2\cot\vartheta\,\dot\vartheta\dot\varphi.
$$

위도선은 $\vartheta$가 일정하고 $\dot\varphi\ne0$인 곡선이다. 첫 식을 만족하려면 $\sin\vartheta\cos\vartheta=0$이어야 하므로, 위도선 중 측지선은 적도 $\vartheta=\pi/2$뿐이다.

## 구면에서 지수사상과 로그사상 구하기

점 $\mathbf{x}$와 접벡터 $\mathbf{v}$를 초기 조건으로 주면 식 (3)의 해 $\boldsymbol{\gamma}$가 하나 정해진다. **지수사상**은 그 해의 시각 1의 위치 $\exp_{\mathbf{x}}(\mathbf{v})=\boldsymbol{\gamma}(1)$이다. 시간을 $c$배로 재면 초기 속도 $c\mathbf{v}$의 해가 되므로 $\exp_{\mathbf{x}}(t\mathbf{v})=\boldsymbol{\gamma}(t)$이다. 미분방정식의 국소 해는 $\mathbf{v}$가 작을 때만 시각 1까지의 존재를 보장한다. 모든 $\mathbf{v}$에서 정의되려면 다양체가 완비여야 한다. 구면은 완비지만, 피셔 계량을 준 확률 심플렉스의 내부는 측지선이 유한한 길이로 경계에 닿으므로 완비가 아니다.

### 좌표를 쓰지 않는 유도

$S^d$에서는 주변 공간의 좌표로 푸는 편이 간단하다. $\boldsymbol{\eta}(t)\in T_{\boldsymbol{\gamma}(t)}S^d$이고 양 끝에서 0인 변분장을 잡아 $\boldsymbol{\gamma}_\varepsilon=(\boldsymbol{\gamma}+\varepsilon\boldsymbol{\eta})/\lVert\boldsymbol{\gamma}+\varepsilon\boldsymbol{\eta}\rVert$로 둔다. 단위벡터에서 정규화의 미분은 $\mathbf{P}_{\boldsymbol{\gamma}}$이므로 $\partial_\varepsilon\boldsymbol{\gamma}_\varepsilon\vert_0=\mathbf{P}_{\boldsymbol{\gamma}}\boldsymbol{\eta}=\boldsymbol{\eta}$이다. 에너지를 미분하고 부분적분한다.

$$
\frac{dE}{d\varepsilon}\Big\vert_0
=\int_0^1\dot{\boldsymbol{\gamma}}^\top\dot{\boldsymbol{\eta}}\,dt
=-\int_0^1\ddot{\boldsymbol{\gamma}}^\top\boldsymbol{\eta}\,dt.
$$

구간 안에서 양수이고 끝에서 0인 $\rho(t)$로 $\boldsymbol{\eta}=\rho\,\mathbf{P}_{\boldsymbol{\gamma}}\ddot{\boldsymbol{\gamma}}$를 고르면 우변은 $-\int\rho\lVert\mathbf{P}_{\boldsymbol{\gamma}}\ddot{\boldsymbol{\gamma}}\rVert^2dt$가 된다. 정류점이면 이 값이 0이므로 가속도의 접선 성분이 없다. 곧 $\ddot{\boldsymbol{\gamma}}=\lambda(t)\boldsymbol{\gamma}$이다.

$\boldsymbol{\gamma}^\top\dot{\boldsymbol{\gamma}}=0$을 한 번 더 미분하면 $\lVert\dot{\boldsymbol{\gamma}}\rVert^2+\boldsymbol{\gamma}^\top\ddot{\boldsymbol{\gamma}}=0$이고, 여기에 $\ddot{\boldsymbol{\gamma}}=\lambda\boldsymbol{\gamma}$를 넣으면 $\lambda=-\lVert\dot{\boldsymbol{\gamma}}\rVert^2$이다. 측지선의 속력은 일정하므로 $r=\lVert\mathbf{v}\rVert$로 두면 $\ddot{\boldsymbol{\gamma}}=-r^2\boldsymbol{\gamma}$가 된다. $\boldsymbol{\gamma}(0)=\mathbf{x}$, $\dot{\boldsymbol{\gamma}}(0)=\mathbf{v}$인 해는 $\boldsymbol{\gamma}(t)=\cos(rt)\mathbf{x}+\sin(rt)\mathbf{v}/r$이다. $t=1$을 넣는다.

$$
\exp_{\mathbf{x}}(\mathbf{v})
=\cos r\,\mathbf{x}+\frac{\sin r}{r}\,\mathbf{v},
\qquad r=\lVert\mathbf{v}\rVert.
\tag{4}
$$

$r=0$에서는 $\sin r/r$를 극한값 1로 두어 $\exp_{\mathbf{x}}(\mathbf{0})=\mathbf{x}$로 쓴다.

**로그사상** $\log_{\mathbf{x}}(\mathbf{y})$는 $\exp_{\mathbf{x}}(\mathbf{v})=\mathbf{y}$를 만족하는 가장 짧은 접벡터다. $\mathbf{y}\ne-\mathbf{x}$라 하고 식 (4)에 $\mathbf{x}^\top$를 곱하면 $\mathbf{x}^\top\mathbf{v}=0$이므로 $\mathbf{x}^\top\mathbf{y}=\cos r$이다. 가장 짧은 해는 $r=\arccos(\mathbf{x}^\top\mathbf{y})\in[0,\pi)$를 준다. $\cos r\,\mathbf{x}$를 옮기면 $\mathbf{y}-\cos r\,\mathbf{x}=(\sin r/r)\mathbf{v}$이고, $0<r<\pi$에서 $\sin r\ne0$이므로 나눌 수 있다.

$$
\log_{\mathbf{x}}(\mathbf{y})
=\frac{r}{\sin r}\bigl(\mathbf{y}-\cos r\,\mathbf{x}\bigr),
\qquad \lVert\log_{\mathbf{x}}(\mathbf{y})\rVert=r.
\tag{5}
$$

$\mathbf{y}=\mathbf{x}$면 값은 $\mathbf{0}$이다. 수치 계산에서는 $r=\operatorname{arctan2}(\lVert\mathbf{P}_{\mathbf{x}}\mathbf{y}\rVert,\ \mathbf{x}^\top\mathbf{y})$를 쓴다. $\arccos$는 인자가 $\pm1$에 가까울 때 반올림 오차를 크게 키운다.

$r$가 실제로 최단 거리인지는 따로 확인해야 한다. 정류점은 최소점이 아닐 수 있기 때문이다. $\mathbf{x}$에서 $\mathbf{y}$로 가는 임의의 곡선 $\boldsymbol{\gamma}$에 대해 $\vartheta=\arccos(\mathbf{x}^\top\boldsymbol{\gamma})$로 두면, $\boldsymbol{\gamma}\ne\pm\mathbf{x}$인 곳에서 다음이 성립한다.

$$
\lvert\dot\vartheta\rvert
=\frac{\lvert\mathbf{x}^\top\dot{\boldsymbol{\gamma}}\rvert}{\sin\vartheta}
=\frac{\lvert(\mathbf{P}_{\boldsymbol{\gamma}}\mathbf{x})^\top\dot{\boldsymbol{\gamma}}\rvert}{\sin\vartheta}
\le\lVert\dot{\boldsymbol{\gamma}}\rVert.
$$

둘째 등호는 $\dot{\boldsymbol{\gamma}}\perp\boldsymbol{\gamma}$, 부등호는 코시-슈바르츠 부등식과 $\lVert\mathbf{P}_{\boldsymbol{\gamma}}\mathbf{x}\rVert=\sin\vartheta$에서 나온다. 적분하면 $L\ge\int\lvert\dot\vartheta\rvert dt\ge r$이다. 곡선이 $\pm\mathbf{x}$를 다시 지나면 마지막으로 $\mathbf{x}$를 떠난 뒤부터 $-\mathbf{x}$에 처음 닿을 때까지(닿지 않으면 끝까지)만 보아도 같은 하한을 얻는다. 식 (4)의 호는 길이가 $r$이므로 최단이고, 측지 거리는 $d_g(\mathbf{x},\mathbf{y})=r$이다.

거리 제곱의 기울기도 로그사상으로 적힌다. $h(\mathbf{x})=\tfrac12\arccos^2(\mathbf{x}^\top\mathbf{y})$를 주변 공간에서 미분하면 $-\frac{r}{\sin r}\mathbf{y}$이고, 접공간에 사영하면 $\mathbf{P}_{\mathbf{x}}\mathbf{y}=\mathbf{y}-\cos r\,\mathbf{x}$이므로 다음과 같다.

$$
\operatorname{grad}_{\mathbf{x}}\,\tfrac12d_g(\mathbf{x},\mathbf{y})^2
=-\log_{\mathbf{x}}(\mathbf{y}),
\qquad 0<r<\pi.
$$

거리가 줄어드는 방향이 $\log_{\mathbf{x}}(\mathbf{y})$다. 회전군에서도 구조는 같다. 양쪽 불변 계량을 준 $SO(3)$의 측지선은 $\mathbf{R}\exp(t[\boldsymbol{\omega}]_\times)$이며, 행렬 지수의 닫힌 식은 [SO(3)와 SE(3), 쿼터니언](/posts/math-rotations/)에 있다.

### 위도 45도의 두 점

여위도가 모두 $\pi/4$이고 경도가 0과 $\pi/2$인 두 점을 잡는다.

$$
\mathbf{x}_0=(0.7071,\,0,\,0.7071),\qquad
\mathbf{x}_1=(0,\,0.7071,\,0.7071).
$$

1. 내적은 $\mathbf{x}_0^\top\mathbf{x}_1=0.5$이므로 $r=\pi/3=1.0472$, $\sin r=0.8660$이다.
2. 접선 성분은 $\mathbf{x}_1-0.5\,\mathbf{x}_0=(-0.3536,\,0.7071,\,0.3536)$이고 노름은 $0.8660$으로 $\sin r$와 같다.
3. 배율 $r/\sin r=1.2092$를 곱하면 $\log_{\mathbf{x}_0}(\mathbf{x}_1)=(-0.4275,\,0.8550,\,0.4275)$이다. 노름은 $1.0472$다.
4. 중간점은 $\cos(\pi/6)\,\mathbf{x}_0+\sin(\pi/6)\,\mathbf{e}$다. 단위 방향이 $\mathbf{e}=(-0.4082,\,0.8165,\,0.4082)$이므로 $(0.4082,\,0.4082,\,0.8165)$를 얻는다.

위도와 경도를 각각 선형 보간하면 $\vartheta=\pi/4$인 위도선을 따라간다. 이 곡선의 속력은 $\sin(\pi/4)\cdot\pi/2=1.1107$로 일정하다. 세 경로를 비교하면 다음과 같다.

| 경로 | $t=1/2$의 점 | 점의 노름 | 길이 | 에너지 |
|---|---|---:|---:|---:|
| 측지선 | $(0.4082, 0.4082, 0.8165)$ | 1 | 1.0472 | 0.5483 |
| 위도선 | $(0.5, 0.5, 0.7071)$ | 1 | 1.1107 | 0.6169 |
| 직선 | $(0.3536, 0.3536, 0.7071)$ | 0.8660 | 1 | 0.5 |

직선은 더 짧지만 구면을 벗어난다. 측지선의 중간점은 위도선보다 극에 가깝다. 두 구면 경로는 모두 등속이라 에너지가 $L^2/2$와 같다.

## 부피 요소와 리만 발산

좌표에서 변의 길이가 $dz^1,\dots,dz^d$인 작은 상자는 $\mathbf{J}_f$의 열들이 만드는 평행다면체로 옮겨진다. $\mathbf{J}_f=\mathbf{Q}\mathbf{B}$로 QR 분해하면 $\mathbf{Q}$의 열은 정규직교라 부피를 보존하고, 부피 배율은 $\lvert\det\mathbf{B}\rvert$이다. $\mathbf{Q}^\top\mathbf{Q}=\mathbf{I}$에서 $\det(\mathbf{J}_f^\top\mathbf{J}_f)=\det(\mathbf{B}^\top\mathbf{B})=(\det\mathbf{B})^2$이므로 다음과 같다.

$$
d\mathrm{vol}_g=\sqrt{\det\mathbf{G}(\mathbf{z})}\;d\mathbf{z}.
$$

이 값은 좌표 선택에 의존하지 않는다. $\mathbf{z}=h(\mathbf{y})$이고 $\mathbf{A}=\mathbf{J}_h$가 가역이면 새 좌표의 계량은 $\mathbf{A}^\top\mathbf{G}\mathbf{A}$이다. 제곱근 행렬식은 $\lvert\det\mathbf{A}\rvert$배가 되고, 이는 [변수변환](/posts/math-change-of-variables/)의 $d\mathbf{z}=\lvert\det\mathbf{A}\rvert\,d\mathbf{y}$와 맞는다. 구면에서는 $d\mathrm{vol}_g=\sin\vartheta\,d\vartheta\,d\varphi$이고 전체를 적분하면 $4\pi$다.

같은 확률분포라도 좌표에 대한 밀도 $p$와 부피에 대한 밀도 $\hat p$는 다르다. $p\,d\mathbf{z}=\hat p\,d\mathrm{vol}_g$이므로 $p=\hat p\sqrt{\det\mathbf{G}}$이다. 구면의 균등분포는 $\hat p=1/(4\pi)$지만 $\vartheta$의 밀도는 $\tfrac12\sin\vartheta$로 균등하지 않다.

리만 발산은 기울기와 짝을 이루는 부분적분으로 정의한다. 좌표 조각 안에서만 0이 아닌 모든 매끄러운 $\phi$에 대해 $\int\phi\operatorname{div}_g\mathbf{v}\,d\mathrm{vol}_g=-\int\langle\mathbf{v},\operatorname{grad}_g\phi\rangle_g\,d\mathrm{vol}_g$를 요구한다. $\langle\mathbf{v},\operatorname{grad}_g\phi\rangle_g=v^i\partial_i\phi$이므로 우변을 좌표로 옮긴다.

$$
\begin{aligned}
-\int v^i\,\partial_i\phi\,\sqrt{\det\mathbf{G}}\,d\mathbf{z}
&=\int\phi\,\partial_i\bigl(\sqrt{\det\mathbf{G}}\,v^i\bigr)d\mathbf{z}
&&\text{(부분적분)}\\
&=\int\phi\,\frac{\partial_i(\sqrt{\det\mathbf{G}}\,v^i)}{\sqrt{\det\mathbf{G}}}\,d\mathrm{vol}_g.
&&\text{(부피 요소)}
\end{aligned}
$$

경계항은 $\phi$가 경계 근처에서 0이라 없다. 모든 $\phi$에 대해 성립해야 하므로 발산이 정해진다.

$$
\operatorname{div}_g\mathbf{v}
=\frac{1}{\sqrt{\det\mathbf{G}}}\,
\partial_i\bigl(\sqrt{\det\mathbf{G}}\,v^i\bigr).
\tag{6}
$$

높이 함수 $\cos\vartheta$의 기울기장을 예로 든다. $\mathbf{G}^{-1}$을 곱하면 좌표 성분은 $(v^\vartheta,v^\varphi)=(-\sin\vartheta,0)$이다. 식 (6)은 $\frac{1}{\sin\vartheta}\partial_\vartheta(-\sin^2\vartheta)=-2\cos\vartheta$를 준다. 좌표 성분만 미분하면 $-\cos\vartheta$가 나와 값이 절반이 된다.

우도 계산에는 발산이 직접 들어간다. 좌표 밀도는 [연속방정식](/posts/math-fokker-planck/) $\partial_tp+\partial_i(pv^i)=0$을 따른다. $p=\hat p\sqrt{\det\mathbf{G}}$를 넣고 시간에 무관한 $\sqrt{\det\mathbf{G}}>0$으로 나누면 $\partial_t\hat p+\operatorname{div}_g(\hat p\,\mathbf{v})=0$이다. 식 (6)에 곱의 미분을 쓰면 $\operatorname{div}_g(\hat p\mathbf{v})=v^i\partial_i\hat p+\hat p\operatorname{div}_g\mathbf{v}$이다. 흐름 $\dot{\mathbf{x}}_t=\mathbf{v}(\mathbf{x}_t,t)$를 따라 $\hat p_t>0$인 곳에서 로그를 미분하면 다음 식을 얻는다.

$$
\frac{d}{dt}\log\hat p_t(\mathbf{x}_t)
=\frac{\partial_t\hat p_t+v^i\partial_i\hat p_t}{\hat p_t}
=-\operatorname{div}_g\mathbf{v}(\mathbf{x}_t,t).
$$

유클리드 연속 정규화 흐름의 식에서 $\nabla\cdot\mathbf{v}$가 $\operatorname{div}_g\mathbf{v}$로 바뀐 형태다.

## 측지 보간의 속도가 회귀 목표가 된다

$\mathbf{x}_0$와 $\mathbf{x}_1$을 잇는 최단 측지선이 하나뿐이라고 하자. $\mathbf{x}_0$에서 출발하는 표현은 $\boldsymbol{\gamma}(s)=\exp_{\mathbf{x}_0}(s\log_{\mathbf{x}_0}(\mathbf{x}_1))$이다. 식 (1)은 같은 측지선을 $\mathbf{x}_1$ 쪽에서 잰 것이므로 $\mathbf{x}_t=\boldsymbol{\gamma}(1-\kappa(t))$와 같다. 연쇄법칙으로 $\dot{\mathbf{x}}_t=-\dot\kappa(t)\,\boldsymbol{\gamma}'(1-\kappa(t))$를 얻는다.

남은 구간을 보면 $\boldsymbol{\gamma}'$를 현재 점의 로그사상으로 바꿀 수 있다. $s=1-\kappa$에서 속도 $\boldsymbol{\gamma}'(s)$로 시간 $\kappa$만큼 더 가면 $\mathbf{x}_1$에 닿으므로 $\exp_{\mathbf{x}_t}(\kappa\boldsymbol{\gamma}'(s))=\mathbf{x}_1$이다. 유일한 최단 측지선의 일부도 유일한 최단 측지선이라 $\kappa\boldsymbol{\gamma}'(s)=\log_{\mathbf{x}_t}(\mathbf{x}_1)$이다. $\kappa(t)>0$인 시각에 나누면 목표 속도가 나온다.

$$
\dot{\mathbf{x}}_t
=-\frac{\dot\kappa(t)}{\kappa(t)}\log_{\mathbf{x}_t}(\mathbf{x}_1),
\qquad
\kappa=1-t\ \Rightarrow\
\dot{\mathbf{x}}_t=\frac{\log_{\mathbf{x}_t}(\mathbf{x}_1)}{1-t}.
\tag{7}
$$

앞의 두 점에 $\kappa=1-t$, $t=1/2$을 넣어 본다. $\mathbf{x}_t=(0.4082,0.4082,0.8165)$와 $\mathbf{x}_1$의 내적은 $0.8660$이므로 남은 각은 $\pi/6=0.5236$이다. 접선 성분 $\mathbf{x}_1-0.8660\,\mathbf{x}_t=(-0.3536,0.3536,0)$에 $0.5236/0.5=1.0472$를 곱하면 로그사상 $(-0.3702,0.3702,0)$이 되고, $1-t=0.5$로 나누면 $\dot{\mathbf{x}}_t=(-0.7405,0.7405,0)$이다. 노름은 $1.0472$로 전체 거리와 같다. 등속으로 단위 시간에 길이 $r$를 가기 때문이다.

구면에서 $\kappa=1-t$면 $\dot{\mathbf{x}}_t=r(-\sin(tr)\,\mathbf{x}_0+\cos(tr)\,\mathbf{e})$로 바로 미분해도 된다. 이 식을 쓰면 $t\to1$에서 작은 수를 작은 수로 나누지 않는다.

학습은 $\mathbb{E}\lVert\mathbf{v}_{\boldsymbol{\theta}}(\mathbf{x}_t,t)-\dot{\mathbf{x}}_t\rVert_g^2$를 줄인다. $\mathbf{x}_t=\mathbf{x}$를 고정하면 여러 끝점 쌍의 목표가 모두 같은 접공간 $T_{\mathbf{x}}\mathcal{M}$에 있어 평균을 낼 수 있다. $\mathbb{E}\lVert\dot{\mathbf{x}}_t\rVert_g^2<\infty$일 때 예측값 $\mathbf{a}$로 미분하면 다음과 같다.

$$
\nabla_{\mathbf{a}}\,
\mathbb{E}\bigl[(\mathbf{a}-\dot{\mathbf{x}}_t)^\top\mathbf{G}(\mathbf{a}-\dot{\mathbf{x}}_t)
\mid\mathbf{x}_t=\mathbf{x}\bigr]
=2\mathbf{G}\bigl(\mathbf{a}-\mathbb{E}[\dot{\mathbf{x}}_t\mid\mathbf{x}_t=\mathbf{x}]\bigr).
$$

$\mathbf{G}(\mathbf{x})$가 가역이므로 최소점은 조건부 평균이고 계량에 의존하지 않는다. 이 평균이 주변 확률 경로를 만드는 이유는 [플로우 매칭과 조건부 기댓값](/posts/math-flow-matching/)과 같은 논리이며, 발산만 식 (6)으로 바꾼다. 계량은 보간 경로를 정하고, 유한한 모델이 오차를 어느 위치와 방향에 배분할지에 영향을 준다.

샘플링의 한 스텝은 $\mathbf{x}_{k+1}=\exp_{\mathbf{x}_k}(h\,\mathbf{v}_{\boldsymbol{\theta}}(\mathbf{x}_k,t_k))$로 둔다. 구면에서 접벡터를 그냥 더하면 $\lVert\mathbf{x}+h\mathbf{v}\rVert^2=1+h^2\lVert\mathbf{v}\rVert^2$이라 스텝마다 구면 밖으로 밀려난다.

### 유도식과 독립 계산의 비교

다음 코드는 식 (4)를 좌표 측지선 방정식의 수치 해와, 식 (7)을 유한차분과, 식 (6)을 작은 면적의 변화율과 비교한다.

```python
import numpy as np
from scipy.integrate import solve_ivp

def exp_map(x, v):
    r = np.linalg.norm(v)
    return np.cos(r) * x + np.sinc(r / np.pi) * v  # np.sinc(a) = sin(pi a)/(pi a)

def log_map(x, y):
    c, p = x @ y, y - (x @ y) * x
    s = np.linalg.norm(p)
    if s < 1e-12:
        if c < 0:
            raise ValueError("대척점에서는 로그사상이 정해지지 않는다")
        return np.zeros_like(x)
    return np.arctan2(s, c) / s * p

def chart(a):
    return np.array([np.sin(a[0]) * np.cos(a[1]), np.sin(a[0]) * np.sin(a[1]), np.cos(a[0])])

def geodesic_rhs(t, s):  # 식 (3)을 구면 좌표에 적용
    th, ph, dth, dph = s
    return [dth, dph, np.sin(th) * np.cos(th) * dph**2, -2 * dth * dph / np.tan(th)]

def log_area(a, h, eps=1e-5):  # 벡터장을 따라 h만큼 옮긴 뒤의 면적 배율
    field = lambda x: np.array([0.0, 0.0, 1.0]) - x[2] * x
    move = lambda b: exp_map(chart(b), h * field(chart(b)))
    D = np.stack([(move(a + e) - move(a - e)) / (2 * eps) for e in eps * np.eye(2)], axis=1)
    return 0.5 * np.log(np.linalg.det(D.T @ D))

a0, a1 = np.array([np.pi / 4, 0.0]), np.array([np.pi / 4, np.pi / 2])
x0, x1 = chart(a0), chart(a1)
v0 = log_map(x0, x1)
J = np.stack([(chart(a0 + e) - chart(a0 - e)) / 2e-6 for e in 1e-6 * np.eye(2)], axis=1)
w0 = np.linalg.solve(J.T @ J, J.T @ v0)  # 접벡터의 좌표 성분
ts = np.array([0.25, 0.5, 0.75, 1.0])
sol = solve_ivp(geodesic_rhs, (0, 1), [*a0, *w0], t_eval=ts, rtol=1e-10, atol=1e-12)
gap = max(np.linalg.norm(chart(sol.y[:2, i]) - exp_map(x0, t * v0)) for i, t in enumerate(ts))

path = lambda t: exp_map(x1, (1 - t) * log_map(x1, x0))
t, h = 0.3, 1e-5
fd = (path(t + h) - path(t - h)) / (2 * h)
vel_gap = np.linalg.norm(fd - log_map(path(t), x1) / (1 - t))

b, h = np.array([1.0, 0.4]), 1e-3
rate = (log_area(b, h) - log_area(b, -h)) / (2 * h)
print(f"측지선 ODE와 exp의 최대 차이: {gap:.2e}")
print(f"속도 유한차분과 식 (7)의 차이: {vel_gap:.2e}")
print(f"측지 거리: {np.linalg.norm(v0):.6f}, 위도선 길이: {np.sin(a0[0]) * np.pi / 2:.6f}")
print(f"면적 변화율: {rate:.6f}, 리만 발산: {-2 * np.cos(b[0]):.6f}")
print(f"좌표 성분만 미분한 값: {-np.cos(b[0]):.6f}")
```

```text
측지선 ODE와 exp의 최대 차이: 4.51e-11
속도 유한차분과 식 (7)의 차이: 9.83e-12
측지 거리: 1.047198, 위도선 길이: 1.110721
면적 변화율: -1.080605, 리만 발산: -1.080605
좌표 성분만 미분한 값: -0.540302
```

앞의 두 차이는 수치 적분과 유한차분의 오차 수준이다. 면적 변화율은 식 (6)의 값과 유한차분 오차 안에서 일치하고, 좌표 성분만 미분한 값은 그 절반이다.

## 컷 로커스에서 로그사상이 끊긴다

완비이고 연결된 다양체에서 $\mathbf{x}$를 떠난 측지선은 어느 점을 지나면 더는 최단 경로가 아닐 수 있다. 측지선마다 최단성이 끝나는 점을 컷 포인트라 하고, 이를 모은 집합이 **컷 로커스** $\operatorname{Cut}(\mathbf{x})$다. 이 집합 밖에서는 최단 측지선이 유일하고 로그사상이 매끄럽다. 식 (1)과 식 (7)에 둔 가정은 $\mathbf{x}_0\notin\operatorname{Cut}(\mathbf{x}_1)$로 적을 수 있다.

| 공간 | $\mathbf{x}$의 컷 로커스 |
|---|---|
| 유클리드 공간, 쌍곡 공간 | 없음 |
| 구면 $S^d$ | 대척점 $-\mathbf{x}$ |
| 평탄 토러스 | 어느 한 좌표의 각도 차가 $\pi$인 점들 |
| $SO(3)$ | 상대 회전각이 $\pi$인 회전들 |

구면의 대척점에서는 식 (4)에 $r=\pi$를 넣으면 방향과 무관하게 $\exp_{\mathbf{x}}(\mathbf{v})=-\mathbf{x}$이다. 되돌릴 방향이 정해지지 않고, 식 (5)의 분모 $\sin r$도 0이 된다.

근처에서는 값이 크게 뛴다. $\mathbf{x}=(1,0,0)$과 $\mathbf{y}_\pm=(-\cos\delta,\pm\sin\delta,0)$을 잡으면 $\log_{\mathbf{x}}(\mathbf{y}_\pm)=(0,\pm(\pi-\delta),0)$이다. $\delta=0.01$이면 두 점의 거리는 $0.02$인데 로그사상은 $(0,\pm3.1316,0)$으로 $6.2632$만큼 떨어진다.

지수사상의 부피 배율로도 이 퇴화가 보인다. $S^2$의 접평면을 극좌표 $\mathbf{v}=r\,\mathbf{u}(\omega)$, $r>0$으로 쓰면 $\exp_{\mathbf{x}}(\mathbf{v})=\cos r\,\mathbf{x}+\sin r\,\mathbf{u}(\omega)$이다. $r$ 방향 미분의 노름은 1이고, $\omega$ 방향 미분의 노름은 접평면에서 $r$, 구면에서 $\lvert\sin r\rvert$이다. 두 방향은 직교하므로 면적 배율은 $\lvert\sin r\rvert/r$이다. $S^d$에서는 각도 방향이 $d-1$개라 $(\lvert\sin r\rvert/r)^{d-1}$이 되고, $d\ge2$이면 $r\to\pi$에서 0으로 간다. 절댓값은 $r>\pi$에서 필요하다. 접공간에서 뽑은 가우시안을 지수사상으로 옮긴 감싼 가우시안의 밀도에는 이 배율의 역수가 곱해지고, $\lVert\mathbf{v}\rVert>\pi$에서 같은 점으로 오는 벡터들의 기여도 더해진다.

배율의 퇴화가 유일한 원인은 아니다. 원 $S^1$에서는 배율이 1로 유지되지만, 각도 차가 $\pi$를 넘는 순간 짧은 쪽이 반대로 바뀌어 로그사상이 끊긴다.

컷 로커스의 부피는 0이다. 고정한 $\mathbf{x}_1$에 대해 $\mathbf{x}_0$의 분포가 부피에 대한 밀도를 가지면 문제가 되는 쌍이 뽑힐 확률은 0이고, 학습 손실은 정의된다. 그래도 대척점에 가까운 쌍에서는 $\mathbf{x}_0$의 작은 변화가 목표 방향을 뒤집는다. 구현에서는 $\sin r$로 나누기 전에 $r$가 $\pi$에 가까운지 확인해야 한다.

### 부호와 좌표 때문에 결과가 달라지는 곳

- $\log_{\mathbf{x}}(\mathbf{y})$는 $T_{\mathbf{x}}\mathcal{M}$에, $\log_{\mathbf{y}}(\mathbf{x})$는 $T_{\mathbf{y}}\mathcal{M}$에 있다. 서로 다른 접공간의 벡터라 그대로 더하거나 뺄 수 없다. 식 (7)에서 기준점은 현재 점 $\mathbf{x}_t$다.
- 거리 제곱의 기울기는 $-\log_{\mathbf{x}}(\mathbf{y})$다. 부호를 빠뜨리면 목표에서 멀어지는 속도장이 된다.
- 직선 보간을 정규화하면 구면에서 같은 대원 위를 지나지만 속력이 다르다. 앞의 두 점에서 $t=1/4$일 때 측지 보간은 15도, 정규화한 직선은 13.90도를 간다. 식 (7)의 목표와 섞어 쓰면 위치와 속도가 맞지 않는다.
- 유도 계량의 측지 거리와 $\lVert f(\mathbf{z})-f(\mathbf{z}')\rVert$는 다르다. 앞의 예에서 측지 거리는 1.0472, 현의 길이는 1이다.
- 측지선이라고 해서 최단인 것은 아니다. 같은 대원을 반대로 도는 길이 $2\pi-r=5.2360$의 호도 식 (3)을 만족한다.
- 에너지에 $\tfrac12$을 붙이지 않는 문헌이 있다. 최소 곡선은 같지만 최솟값은 $L^2/2$가 아니라 $L^2$이다.

## 리뷰에서 만나는 측지선과 리만 계량

- [Flow Matching on General Geometries](/posts/flow-matching-on-general-geometries/): 식 (15)가 이 글의 식 (1)이고, 부록 C는 $\nabla_x(\tfrac12d_g^2)=-\log_x(y)$와 $\lVert\log_x(y)\rVert_g=d_g(x,y)$로 조건부 경로가 등속 최단 경로임을 보인다.
- [Riemannian Score-Based Generative Modelling](/posts/riemannian-score-based-generative-modelling/): 알고리즘 1은 접공간에서 합한 드리프트와 노이즈를 지수사상으로 옮기고, 식 (8)은 짧은 시간의 전이 스코어를 컷 로커스 밖에서 역지수사상으로 근사한다.
- [Categorical Flow Matching on Statistical Manifolds](/posts/categorical-flow-matching-on-statistical-manifol/): 식 (5)의 $x_i=\sqrt{\mu_i}$가 피셔 계량을 $1/4$배의 구면 계량으로 옮기며, 식 (19)와 (20)의 구면 지수·로그사상으로 보간점과 회귀 표적을 계산한다.
- [Riemannian Metric Learning](/posts/riemannian-metric-learning-closer-to-you-than-yo/): 식 (4.4)의 풀백 계량이 $\mathbf{J}^\top\mathbf{G}\mathbf{J}$이고, 식 (4.5)의 사상 유도 거리는 측지 거리의 국소 근사로 구분된다.
- [Metric Flow Matching](/posts/metric-flow-matching-for-smooth-interpolations-o/): 식 (5)의 운동 에너지를 줄여 데이터 계량의 측지선에 가까운 보간기를 학습하고, 부록 B.1은 $\sqrt{\det\mathbf{G}}$로 르베그 밀도와 리만 부피에 대한 밀도를 바꾼다.

## 참고문헌

- Nicolas Boumal, *An Introduction to Optimization on Smooth Manifolds*, Cambridge University Press 2023. <https://doi.org/10.1017/9781009166164>
- Ricky T. Q. Chen, Yaron Lipman, *Flow Matching on General Geometries*, arXiv 2023. <https://arxiv.org/abs/2302.03660>
- Valentin De Bortoli, Emile Mathieu, Michael Hutchinson 외, *Riemannian Score-Based Generative Modelling*, arXiv 2022. <https://arxiv.org/abs/2202.02763>
