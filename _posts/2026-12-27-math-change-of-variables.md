---
title: "야코비안과 변수변환, Hutchinson 대각합 추정"
date: 2026-12-27 09:07:00 +0900
categories:
  - AI
  - Math
tags: [math, linear-algebra, jacobian, normalizing-flow, trace-estimation]
description: "밀도의 변수변환에서 로그 행렬식이 나오는 이유를 유도하고 결합층, 행렬식 보조정리, 순간 변수변환, Hutchinson 추정의 평균과 분산까지 잇는다."
permalink: /posts/math-change-of-variables/
math: true
---

[Real NVP](/posts/density-estimation-using-real-nvp/)의 식 (3)은 데이터의 로그밀도를 두 항의 합으로 쓴다.

$$
\log p_X(\mathbf{x})=\log p_Z\big(f(\mathbf{x})\big)
+\log\lvert\det\mathbf{J}_f(\mathbf{x})\rvert
$$

첫 항은 $\mathbf{x}$를 잠재 공간으로 보낸 점의 밀도다. 둘째 항이 왜 붙는지, 왜 빼지 않고 더하는지는 변수변환 공식을 유도해야 보인다. 계산 비용도 문제다. 일반적인 $d\times d$ 행렬식은 $O(d^3)$이 든다. 흐름 기반 모델은 야코비안을 삼각으로 만들거나, 단위행렬에 랭크 1을 더한 꼴로 만들거나, 행렬식을 대각합의 적분으로 바꿔 이 비용을 피한다. 아래에서는 공식과 이 세 가지 방법을 차례로 유도하고, 대각합을 무작위 벡터로 추정할 때의 분산까지 계산한다.

## 확률 질량을 보존하면 행렬식이 나온다

$\mathcal{X},\mathcal{Z}\subset\mathbb{R}^d$를 열린집합, $f:\mathcal{X}\to\mathcal{Z}$를 전단사라 하자. $f$와 역함수 $g=f^{-1}$가 모두 연속 미분 가능하다고 가정한다. 두 공간의 차원은 같아야 한다. 확률변수 $\mathbf{x}$의 밀도를 $p_X$, $\mathbf{z}=f(\mathbf{x})$의 밀도를 $p_Z$로 쓴다. 야코비안은 $(\mathbf{J}_f)_{ij}=\partial f_i/\partial x_j$다.

먼저 선형 사상 $\mathbf{A}$가 부피를 몇 배로 바꾸는지 본다. [특잇값 분해](/posts/math-svd-low-rank/)로 $\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$라 쓴다. 직교행렬 $\mathbf{V}^\top$와 $\mathbf{U}$는 부피를 바꾸지 않는다. 대각행렬 $\boldsymbol{\Sigma}$는 $i$번째 축을 $\sigma_i$배로 늘린다. 따라서 부피 배율은 $\prod_i\sigma_i$다. 직교행렬의 행렬식은 $\pm1$이므로 이 값은 $\lvert\det\mathbf{A}\rvert$와 같다.

이제 $\mathbf{x}$를 한 꼭짓점으로 하고 한 변이 $h$인 정육면체 $Q_h$를 잡는다. 미분 가능성에서 $f(\mathbf{x}+\boldsymbol{\delta})=f(\mathbf{x})+\mathbf{J}_f(\mathbf{x})\boldsymbol{\delta}+o(\lVert\boldsymbol{\delta}\rVert)$이므로, $f(Q_h)$의 부피는 $\lvert\det\mathbf{J}_f(\mathbf{x})\rvert h^d+o(h^d)$다. $f$가 전단사이므로 $\mathbf{x}\in Q_h$와 $\mathbf{z}\in f(Q_h)$는 같은 사건이다. 밀도가 그 점에서 연속이면 두 확률은 다음과 같다.

$$
\begin{aligned}
P(\mathbf{x}\in Q_h)&=p_X(\mathbf{x})\,h^d+o(h^d)\\
P(\mathbf{z}\in f(Q_h))&=p_Z\big(f(\mathbf{x})\big)\,
\lvert\det\mathbf{J}_f(\mathbf{x})\rvert\,h^d+o(h^d)
\end{aligned}
$$

두 값을 같다고 놓고 $h^d$로 나눈 뒤 $h\to0$을 취하면 변수변환 공식이 된다.

$$
p_X(\mathbf{x})=p_Z\big(f(\mathbf{x})\big)\,
\lvert\det\mathbf{J}_f(\mathbf{x})\rvert
\tag{1}
$$

밀도가 연속이 아닐 때는 다변수 적분의 치환 정리를 쓴다. 이 정리는 증명 없이 가정한다. 임의의 가측집합 $A\subset\mathcal{X}$에 대해 다음이 성립한다.

$$
\begin{aligned}
\int_A p_X(\mathbf{x})\,d\mathbf{x}
&=\int_{f(A)}p_Z(\mathbf{z})\,d\mathbf{z}
&&\text{(같은 사건)}\\
&=\int_A p_Z\big(f(\mathbf{x})\big)\,
\lvert\det\mathbf{J}_f(\mathbf{x})\rvert\,d\mathbf{x}
&&\text{(치환 정리)}
\end{aligned}
$$

모든 $A$에서 적분이 같으므로 피적분함수도 거의 모든 점에서 같다. 이것이 식 (1)이다. 로그를 취한 도입부의 식은 $p_Z(f(\mathbf{x}))>0$인 점에서 쓴다. 행렬식이 0이 아니라는 조건은 가정에서 따라온다. $g(f(\mathbf{x}))=\mathbf{x}$를 미분하면 연쇄 법칙으로 다음을 얻는다.

$$
\mathbf{J}_g\big(f(\mathbf{x})\big)\,\mathbf{J}_f(\mathbf{x})=\mathbf{I}
\quad\Longrightarrow\quad
\det\mathbf{J}_g(\mathbf{z})\cdot\det\mathbf{J}_f(\mathbf{x})=1
$$

두 행렬식의 곱이 1이므로 어느 쪽도 0이 아니고 서로 역수다. 그래서 생성 방향 $\mathbf{x}=g(\mathbf{z})$의 야코비안을 쓰면 부호가 뒤집힌다.

$$
\log p_X(\mathbf{x})=\log p_Z(\mathbf{z})
-\log\lvert\det\mathbf{J}_g(\mathbf{z})\rvert,
\qquad \mathbf{z}=f(\mathbf{x})
$$

부호는 1차원 예로 확인할 수 있다. $z=2x$이고 $z\sim\mathcal{N}(0,1)$이면 $x\sim\mathcal{N}(0,1/4)$이다. $x$는 $z$보다 두 배 좁은 곳에 모여 있으므로 밀도가 두 배 높다. $f$가 공간을 늘린 배율만큼 $p_X$가 커진다.

## 합성은 합으로, 결합층은 대각 원소만으로

$f=f_K\circ\cdots\circ f_1$이라 하고 중간값을 $\mathbf{h}_0=\mathbf{x}$, $\mathbf{h}_k=f_k(\mathbf{h}_{k-1})$, $\mathbf{h}_K=\mathbf{z}$로 둔다. 각 $f_k$는 앞 절의 가정을 만족한다. 연쇄 법칙을 적용하고 $\det(\mathbf{A}\mathbf{B})=\det\mathbf{A}\det\mathbf{B}$를 쓴다.

$$
\begin{aligned}
\mathbf{J}_f(\mathbf{x})
&=\mathbf{J}_{f_K}(\mathbf{h}_{K-1})\cdots\mathbf{J}_{f_1}(\mathbf{h}_0)
&&\text{(연쇄 법칙)}\\
\lvert\det\mathbf{J}_f(\mathbf{x})\rvert
&=\prod_{k=1}^{K}\lvert\det\mathbf{J}_{f_k}(\mathbf{h}_{k-1})\rvert
&&\text{(곱의 행렬식)}\\
\log\lvert\det\mathbf{J}_f(\mathbf{x})\rvert
&=\sum_{k=1}^{K}\log\lvert\det\mathbf{J}_{f_k}(\mathbf{h}_{k-1})\rvert
&&\text{(로그)}
\end{aligned}
\tag{2}
$$

$k$번째 야코비안은 그 층의 입력 $\mathbf{h}_{k-1}$에서 계산한다. 층마다 행렬식이 싸면 전체도 싸다.

**결합층**은 입력을 $\mathbf{x}_a\in\mathbb{R}^m$과 $\mathbf{x}_b\in\mathbb{R}^{d-m}$으로 나누고 한쪽만 바꾼다. $\odot$는 원소별 곱이다.

$$
\mathbf{y}_a=\mathbf{x}_a,\qquad
\mathbf{y}_b=\mathbf{x}_b\odot\exp\big(s(\mathbf{x}_a)\big)+t(\mathbf{x}_a)
$$

$s,t:\mathbb{R}^m\to\mathbb{R}^{d-m}$이 미분 가능하면 야코비안은 네 블록으로 나뉜다. $\mathbf{y}_a$는 $\mathbf{x}_b$에 의존하지 않으므로 오른쪽 위가 0이다. $\mathbf{y}_b$의 $j$번째 성분은 $\mathbf{x}_b$ 중 $j$번째 성분에만 의존하므로 오른쪽 아래는 대각이다.

$$
\mathbf{J}=
\begin{bmatrix}
\mathbf{I} & \mathbf{0}\\
\mathbf{C} & \mathbf{D}
\end{bmatrix},
\quad
\mathbf{C}=\frac{\partial\mathbf{y}_b}{\partial\mathbf{x}_a},
\quad
\mathbf{D}=\operatorname{diag}\big(\exp(s(\mathbf{x}_a))\big)
$$

삼각행렬의 행렬식이 대각 원소의 곱인 이유는 행렬식의 정의에서 나온다.

$$
\det\mathbf{A}=\sum_{\pi}\operatorname{sgn}(\pi)\prod_{i=1}^{d}A_{i\pi(i)}
$$

하삼각이면 $\pi(i)>i$인 항이 0이다. 살아남으려면 모든 $i$에서 $\pi(i)\le i$여야 한다. $\pi(1)=1$이 먼저 정해지고, 1이 이미 쓰였으므로 $\pi(2)=2$이며, 이렇게 끝까지 가면 항등 치환만 남는다. $\mathbf{D}$가 대각이므로 위의 $\mathbf{J}$는 하삼각이고 다음이 성립한다.

$$
\log\lvert\det\mathbf{J}\rvert
=\log\prod_{j}\exp\big(s_j(\mathbf{x}_a)\big)
=\sum_{j=1}^{d-m}s_j(\mathbf{x}_a)
$$

지수함수가 양수라서 절댓값은 필요 없다. $s$와 $t$의 미분은 $\mathbf{C}$에만 들어가고 행렬식에는 나타나지 않는다. 역변환은 $\mathbf{x}_a=\mathbf{y}_a$로 $s,t$를 다시 계산해 $\mathbf{x}_b=(\mathbf{y}_b-t(\mathbf{x}_a))\odot\exp(-s(\mathbf{x}_a))$로 구한다. $s$와 $t$는 가역일 필요가 없다.

$s,t$가 ReLU 신경망처럼 일부 점에서 미분되지 않아도 이 층의 밀도 공식은 유지된다. $\mathbf{x}_a$를 고정하면 $\mathbf{x}_b\mapsto\mathbf{y}_b$는 아핀 사상이고 부피 배율은 $\exp(\sum_j s_j)$다. $\mathbf{x}_b$에 대해 먼저 치환하고 $\mathbf{x}_a$에 대해 적분하면(푸비니 정리) 같은 식이 나온다. 이때는 $s,t$의 가측성만 쓴다.

한 층은 $\mathbf{x}_a$를 그대로 두므로 다음 층에서 역할을 바꾸거나 성분을 섞는다. 성분의 순서만 바꾸는 치환행렬은 행렬식이 $\pm1$이라 식 (2)에 0을 더한다.

## 랭크 1을 더한 행렬의 행렬식

평면 흐름은 $f(\mathbf{z})=\mathbf{z}+\mathbf{u}\,h(\mathbf{w}^\top\mathbf{z}+b)$다. $h$는 미분 가능한 스칼라 함수다. 이 야코비안은 삼각이 아니지만 단위행렬에 랭크 1 행렬을 더한 꼴이다. 이런 행렬식은 내적 하나로 줄어든다. $\mathbf{u},\mathbf{v}\in\mathbb{R}^d$에 대해 다음 블록 등식을 본다.

$$
\begin{bmatrix}\mathbf{I}&\mathbf{0}\\ \mathbf{v}^\top&1\end{bmatrix}
\begin{bmatrix}\mathbf{I}+\mathbf{u}\mathbf{v}^\top&\mathbf{u}\\ \mathbf{0}^\top&1\end{bmatrix}
\begin{bmatrix}\mathbf{I}&\mathbf{0}\\ -\mathbf{v}^\top&1\end{bmatrix}
=
\begin{bmatrix}\mathbf{I}&\mathbf{u}\\ \mathbf{0}^\top&1+\mathbf{v}^\top\mathbf{u}\end{bmatrix}
$$

왼쪽부터 곱해 확인한다. 앞의 두 행렬을 곱하면 첫 행은 $(\mathbf{I}+\mathbf{u}\mathbf{v}^\top,\ \mathbf{u})$이고 둘째 행은 $(\mathbf{v}^\top+\mathbf{v}^\top\mathbf{u}\mathbf{v}^\top,\ \mathbf{v}^\top\mathbf{u}+1)$이다. 여기에 셋째 행렬을 곱하면 첫 열의 두 블록이 다음과 같이 바뀌고 둘째 열은 그대로다.

$$
\begin{aligned}
\mathbf{I}+\mathbf{u}\mathbf{v}^\top-\mathbf{u}\mathbf{v}^\top&=\mathbf{I}\\
\mathbf{v}^\top+(\mathbf{v}^\top\mathbf{u})\mathbf{v}^\top
-(\mathbf{v}^\top\mathbf{u}+1)\mathbf{v}^\top&=\mathbf{0}^\top
\end{aligned}
$$

양변의 행렬식을 취한다. 왼쪽의 첫째와 셋째 행렬은 대각이 1인 삼각행렬이라 행렬식이 1이다. 가운데 행렬은 마지막 행이 $(\mathbf{0}^\top,1)$이므로 그 행으로 전개하면 $\det(\mathbf{I}+\mathbf{u}\mathbf{v}^\top)$이다. 오른쪽은 삼각행렬이라 $1+\mathbf{v}^\top\mathbf{u}$다. 따라서 $\det(\mathbf{I}+\mathbf{u}\mathbf{v}^\top)=1+\mathbf{v}^\top\mathbf{u}$다. $\mathbf{A}$가 가역이면 $\mathbf{A}$를 묶어내 일반형을 얻는다.

$$
\begin{aligned}
\det(\mathbf{A}+\mathbf{u}\mathbf{v}^\top)
&=\det\mathbf{A}\,\det(\mathbf{I}+\mathbf{A}^{-1}\mathbf{u}\mathbf{v}^\top)
&&\text{(묶어내기)}\\
&=(1+\mathbf{v}^\top\mathbf{A}^{-1}\mathbf{u})\,\det\mathbf{A}
&&\text{(위 결과)}
\end{aligned}
\tag{3}
$$

식 (3)이 **행렬식 보조정리**다. 숫자로 $\mathbf{u}=(1,2)^\top$, $\mathbf{v}=(3,-1)^\top$이면 $\mathbf{v}^\top\mathbf{u}=3-2=1$이다. 직접 만든 행렬은 $\mathbf{I}+\mathbf{u}\mathbf{v}^\top=\begin{bmatrix}4&-1\\6&-1\end{bmatrix}$이고 행렬식은 $-4+6=2=1+1$이다.

평면 흐름에서 $c=\mathbf{w}^\top\mathbf{z}+b$라 두면 야코비안은 $\mathbf{I}+h'(c)\,\mathbf{u}\mathbf{w}^\top$이고 행렬식은 $1+h'(c)\,\mathbf{w}^\top\mathbf{u}$다. 비용은 $O(d)$다. $h=\tanh$이면 $0<h'\le1$이므로, $\mathbf{w}^\top\mathbf{u}>-1$일 때 행렬식은 모든 점에서 양수다. 이 조건에서는 $\mathbf{w}^\top f(\mathbf{z})$가 $\mathbf{w}^\top\mathbf{z}$의 증가함수이고 $\tanh$가 유계라 실수 전체를 덮으므로 $f$가 전단사가 된다.

방사 흐름은 $f(\mathbf{z})=\mathbf{z}+\beta h(r)(\mathbf{z}-\mathbf{c})$, $r=\lVert\mathbf{z}-\mathbf{c}\rVert$다. $r>0$에서 $\partial r/\partial\mathbf{z}=(\mathbf{z}-\mathbf{c})^\top/r$이므로 야코비안은 $a\mathbf{I}+\frac{\beta h'(r)}{r}(\mathbf{z}-\mathbf{c})(\mathbf{z}-\mathbf{c})^\top$이고, 여기서 $a=1+\beta h(r)$다. $a\neq0$이면 식 (3)에 $\mathbf{A}=a\mathbf{I}$를 넣어 다음을 얻는다.

$$
\det\mathbf{J}_f
=a^d\Big(1+\frac{\beta h'(r)}{a\,r}\,r^2\Big)
=a^{d-1}\big(a+\beta h'(r)\,r\big)
$$

## 층을 잘게 쪼개면 대각합만 남는다

이번에는 변환을 상미분방정식의 해로 정의한다.

$$
\frac{d\mathbf{x}(t)}{dt}=\mathbf{v}(\mathbf{x}(t),t),\qquad t\in[t_0,t_1]
$$

$\mathbf{v}$와 $\mathbf{J}_v=\partial\mathbf{v}/\partial\mathbf{x}$가 $(\mathbf{x},t)$에 대해 연속이고, $\mathbf{v}$가 $\mathbf{x}$에 대해 $t$와 무관한 상수로 [립시츠](/posts/math-lipschitz/)라고 가정한다. 그러면 해가 구간 전체에서 하나로 정해지고, 초깃값을 $\mathbf{x}(t)$로 보내는 사상과 그 역사상(시간을 거꾸로 푼 것)이 모두 연속 미분 가능하다. 이 사실은 상미분방정식의 표준 정리로 가정한다.

초깃값에 대한 야코비안을 $\mathbf{M}(t)=\partial\mathbf{x}(t)/\partial\mathbf{x}(t_0)$라 하자. $\mathbf{M}(t_0)=\mathbf{I}$이고, 역사상도 미분 가능하므로 $\mathbf{M}(t)$는 가역이다. 방정식의 양변을 $\mathbf{x}(t_0)$로 미분하면 연쇄 법칙으로 다음이 된다.

$$
\frac{d\mathbf{M}(t)}{dt}=\mathbf{J}_v(\mathbf{x}(t),t)\,\mathbf{M}(t)
$$

행렬식의 시간 변화를 구하려면 $\det(\mathbf{I}+h\mathbf{B})$의 1차 전개가 필요하다. 앞 절의 치환 합에서 항등 치환은 $\prod_i(1+hB_{ii})=1+h\operatorname{tr}\mathbf{B}+O(h^2)$를 준다. 항등이 아닌 치환은 적어도 두 자리를 옮기므로 비대각 원소 $hB_{ij}$가 두 개 이상 곱해져 $O(h^2)$다.

$$
\det(\mathbf{I}+h\mathbf{B})=1+h\operatorname{tr}\mathbf{B}+O(h^2)
\tag{4}
$$

이것을 짧은 시간 $h$에 적용한다.

$$
\begin{aligned}
\mathbf{M}(t+h)&=\big(\mathbf{I}+h\mathbf{J}_v+o(h)\big)\mathbf{M}(t)
&&\text{(위 미분식)}\\
\det\mathbf{M}(t+h)&=\big(1+h\operatorname{tr}\mathbf{J}_v+o(h)\big)\det\mathbf{M}(t)
&&\text{(식 (4))}\\
\frac{d}{dt}\det\mathbf{M}(t)&=\operatorname{tr}\mathbf{J}_v\cdot\det\mathbf{M}(t)
&&\text{($h\to0$)}
\end{aligned}
$$

마지막 줄은 스칼라 선형 방정식이고 초깃값은 $\det\mathbf{M}(t_0)=1$이다. 해는 지수함수다.

$$
\det\mathbf{M}(t)=\exp\Big(\int_{t_0}^{t}
\operatorname{tr}\mathbf{J}_v(\mathbf{x}(\tau),\tau)\,d\tau\Big)>0
$$

행렬식이 양수이므로 절댓값이 사라진다. $\mathbf{x}(t_0)\mapsto\mathbf{x}(t)$에 식 (1)을 쓰면 $p_{t_0}(\mathbf{x}(t_0))=p_t(\mathbf{x}(t))\det\mathbf{M}(t)$다. $p_{t_0}(\mathbf{x}(t_0))>0$일 때 로그를 취하고 정리하면 다음과 같다.

$$
\log p_t(\mathbf{x}(t))=\log p_{t_0}(\mathbf{x}(t_0))
-\int_{t_0}^{t}\operatorname{tr}\mathbf{J}_v(\mathbf{x}(\tau),\tau)\,d\tau
\tag{5}
$$

양변을 $t$로 미분한 것이 **순간 변수변환 공식**이다.

$$
\frac{d}{dt}\log p_t(\mathbf{x}(t))
=-\operatorname{tr}\mathbf{J}_v(\mathbf{x}(t),t)
=-\nabla\cdot\mathbf{v}(\mathbf{x}(t),t)
$$

둘째 등호는 $\operatorname{tr}\mathbf{J}_v=\sum_i\partial v_i/\partial x_i$라는 정의다. 속도장이 한 점 근처에서 퍼져 나가면 발산이 양수이고, 그 궤적을 따라 밀도가 낮아진다. 행렬식이 대각합으로 바뀌었으므로 $\mathbf{J}_v$의 구조를 삼각이나 랭크 1로 제한할 이유가 줄어든다. [확률 흐름 ODE](/posts/math-reverse-sde/)의 로그우도도 해당 속도장이 위 가정을 만족하면 식 (5)로 계산한다.

## Hutchinson 추정: 평균은 대각합, 분산은 비대각 성분

대각합을 정확히 구하려면 $\mathbf{J}_v$의 대각 원소가 필요하다. 구조에 제약이 없는 신경망에서 역방향 자동미분은 한 번에 벡터-야코비안 곱 $\boldsymbol{\epsilon}^\top\mathbf{J}_v$ 하나를 주므로, 대각 전체에는 $d$번이 든다. Hutchinson 추정은 무작위 벡터 하나로 이 일을 한 번에 줄인다.

### 불편성

$\mathbf{B}\in\mathbb{R}^{d\times d}$를 고정된 행렬, $\boldsymbol{\epsilon}$을 $\mathbb{E}[\boldsymbol{\epsilon}\boldsymbol{\epsilon}^\top]=\mathbf{I}$인 확률 벡터라 하자. 평균이 0이고 공분산이 $\mathbf{I}$이면 이 조건을 만족한다.

$$
\begin{aligned}
\mathbb{E}[\boldsymbol{\epsilon}^\top\mathbf{B}\boldsymbol{\epsilon}]
&=\sum_{i,j}B_{ij}\,\mathbb{E}[\epsilon_i\epsilon_j]
&&\text{(선형성)}\\
&=\sum_{i}B_{ii}=\operatorname{tr}\mathbf{B}
&&\text{($i\ne j$는 0)}
\end{aligned}
\tag{6}
$$

$\mathbf{B}$가 대칭일 필요도, 성분이 독립일 필요도 없다. 다만 $\mathbf{B}$가 $\boldsymbol{\epsilon}$에 의존하면 첫 줄에서 $B_{ij}$를 기댓값 밖으로 꺼낼 수 없다.

식 (5)에 넣을 때는 $\boldsymbol{\epsilon}$ 하나를 뽑아 풀이 내내 고정할 수 있다. 궤적 $\mathbf{x}(\tau)$는 $\boldsymbol{\epsilon}$과 무관하고, $\lvert\boldsymbol{\epsilon}^\top\mathbf{J}_v\boldsymbol{\epsilon}\rvert\le\lVert\mathbf{J}_v\rVert_2\lVert\boldsymbol{\epsilon}\rVert^2$이며 $\mathbb{E}\lVert\boldsymbol{\epsilon}\rVert^2=d$다. $\mathbf{J}_v$는 유한 구간의 궤적 위에서 연속이므로 유계다. 절댓값의 적분이 유한하니 푸비니 정리로 순서를 바꿀 수 있다.

$$
\mathbb{E}\Big[\int_{t_0}^{t_1}\boldsymbol{\epsilon}^\top\mathbf{J}_v\boldsymbol{\epsilon}\,d\tau\Big]
=\int_{t_0}^{t_1}\operatorname{tr}\mathbf{J}_v\,d\tau
$$

고정된 $\boldsymbol{\epsilon}$을 쓰면 적분 안의 이차형식은 $\boldsymbol{\epsilon}^\top\bar{\mathbf{B}}\boldsymbol{\epsilon}$, $\bar{\mathbf{B}}=\int_{t_0}^{t_1}\mathbf{J}_v\,d\tau$로 합쳐진다. 아래의 분산 식에 $\mathbf{B}=\bar{\mathbf{B}}$를 넣으면 로그밀도 추정의 분산이 된다.

### 분산

이제 성분 $\epsilon_i$가 서로 독립이고 평균 0, 분산 1, 유한한 4차 모멘트 $m_4=\mathbb{E}[\epsilon_i^4]$를 갖는다고 가정한다. 스칼라는 전치해도 같으므로 $\boldsymbol{\epsilon}^\top\mathbf{B}\boldsymbol{\epsilon}=\boldsymbol{\epsilon}^\top\mathbf{B}^\top\boldsymbol{\epsilon}$이고, 이차형식에는 대칭 부분 $\mathbf{S}=\frac12(\mathbf{B}+\mathbf{B}^\top)$만 남는다. $\operatorname{tr}\mathbf{S}=\operatorname{tr}\mathbf{B}$이므로 평균을 뺀 값은 다음과 같다.

$$
\boldsymbol{\epsilon}^\top\mathbf{B}\boldsymbol{\epsilon}-\operatorname{tr}\mathbf{B}
=\sum_i S_{ii}(\epsilon_i^2-1)+2\sum_{i<j}S_{ij}\,\epsilon_i\epsilon_j
$$

오른쪽의 모든 항은 평균이 0이다. 제곱해서 기댓값을 취할 때 서로 다른 항의 곱은 모두 사라진다.

- $i\ne j$이면 $(\epsilon_i^2-1)$과 $(\epsilon_j^2-1)$은 독립이고 평균이 0이다.
- $(\epsilon_i^2-1)\,\epsilon_j\epsilon_k$에서 $j<k$이면 $j,k$ 중 하나는 $i$와 다르다. 그 성분이 1차로 한 번만 나타나므로 기댓값이 0이다.
- $\epsilon_i\epsilon_j\,\epsilon_k\epsilon_l$에서 두 쌍이 다르면 한 번만 나타나는 첨자가 있어 기댓값이 0이다.

남는 것은 각 항의 제곱이다. $\mathbb{E}[(\epsilon_i^2-1)^2]=m_4-2+1=m_4-1$이고, $i\neq j$에서 $\mathbb{E}[\epsilon_i^2\epsilon_j^2]=1$이다. $4\sum_{i<j}S_{ij}^2=2\sum_{i\ne j}S_{ij}^2$를 쓰면 다음 식이 된다.

$$
\operatorname{Var}(\boldsymbol{\epsilon}^\top\mathbf{B}\boldsymbol{\epsilon})
=(m_4-1)\sum_i S_{ii}^2+2\sum_{i\ne j}S_{ij}^2
\tag{7}
$$

표준 가우시안의 4차 모멘트는 부분적분으로 구한다. 표준정규밀도 $\varphi$는 $\varphi'(x)=-x\varphi(x)$를 만족하고 $x^3\varphi(x)$는 무한대에서 0으로 가므로 $m_4=\int x^3\cdot x\varphi\,dx=3\int x^2\varphi\,dx=3$이다. 라데마허 분포는 $\pm1$을 확률 $\frac12$씩 가지므로 $m_4=1$이다.

$$
\begin{aligned}
\text{가우시안:}\quad
\operatorname{Var}&=2\sum_{i,j}S_{ij}^2=2\lVert\mathbf{S}\rVert_F^2
=\lVert\mathbf{B}\rVert_F^2+\operatorname{tr}(\mathbf{B}^2)\\
\text{라데마허:}\quad
\operatorname{Var}&=2\sum_{i\ne j}S_{ij}^2
=2\lVert\mathbf{S}\rVert_F^2-2\sum_i B_{ii}^2
\end{aligned}
\tag{8}
$$

가우시안 줄의 마지막 등호는 $\lVert\mathbf{S}\rVert_F^2=\frac14\big(\lVert\mathbf{B}\rVert_F^2+\lVert\mathbf{B}^\top\rVert_F^2+2\operatorname{tr}(\mathbf{B}^2)\big)$를 전개한 것이다. 라데마허 줄은 $S_{ii}=B_{ii}$를 썼다. 두 분산의 차이는 $2\sum_i B_{ii}^2\ge0$이다. $m_4-1=\operatorname{Var}(\epsilon_i^2)\ge0$이므로, 성분이 독립이고 평균 0, 분산 1인 분포 가운데 라데마허의 분산이 가장 작다. 독립인 $\boldsymbol{\epsilon}$을 $N$개 뽑아 평균하면 분산은 [표본평균](/posts/math-monte-carlo-gradient/)의 일반 규칙대로 $1/N$배가 된다.

## 숫자로 따라가기

### 결합층 하나의 로그밀도

$d=2$, $s(x_a)=x_a/2$, $t(x_a)=x_a^2$, $p_Z=\mathcal{N}(\mathbf{0},\mathbf{I})$로 두고 $\mathbf{x}=(1,-1)$의 밀도를 구한다.

1. $s=0.5$, $e^{s}=1.6487$, $t=1$이다.
2. $y_a=1$, $y_b=-1\times1.6487+1=-0.6487$이다.
3. $\partial y_b/\partial x_a=x_b\cdot\frac12e^{s}+2x_a=-0.8244+2=1.1756$이다. 야코비안은 $\begin{bmatrix}1&0\\1.1756&1.6487\end{bmatrix}$이고 행렬식은 $1.6487$, 로그 행렬식은 $0.5$다.
4. $\log p_Z(\mathbf{y})=-\log 2\pi-\frac12(1+0.4208)=-1.8379-0.7104=-2.5483$이다.
5. $\log p_X(\mathbf{x})=-2.5483+0.5=-2.0483$이다.

3번의 $1.1756$은 어디에도 쓰이지 않는다.

### 선형 흐름과 대각합 추정

$\mathbf{v}(\mathbf{x})=\mathbf{B}\mathbf{x}$, $\mathbf{B}=\begin{bmatrix}1&2\\0&3\end{bmatrix}$를 $t=0$에서 $t=\frac12$까지 푼다. 둘째 성분은 $x_2(t)=e^{3t}x_2(0)$이고, 이를 첫째 식 $\dot x_1=x_1+2x_2$에 넣으면 $x_1(t)=e^{t}x_1(0)+(e^{3t}-e^{t})x_2(0)$이다.

$$
\mathbf{M}\big(\tfrac12\big)=
\begin{bmatrix}e^{1/2}&e^{3/2}-e^{1/2}\\0&e^{3/2}\end{bmatrix}
=\begin{bmatrix}1.6487&2.8330\\0&4.4817\end{bmatrix}
$$

행렬식은 $e^{1/2}e^{3/2}=e^2$이고 로그는 2다. 식 (5)의 적분은 $\frac12\operatorname{tr}\mathbf{B}=\frac12\cdot4=2$로 같다. $p_0=\mathcal{N}(\mathbf{0},\mathbf{I})$, $\mathbf{x}(0)=(0,1)$이면 $\log p_0=-1.8379-0.5=-2.3379$다. 도착점 $(2.8330,\,4.4817)$에서는 $\log p_{1/2}=-2.3379-2=-4.3379$다.

같은 $\mathbf{B}$의 대각합을 라데마허 벡터로 추정하면 $\boldsymbol{\epsilon}^\top\mathbf{B}\boldsymbol{\epsilon}=\epsilon_1^2+2\epsilon_1\epsilon_2+3\epsilon_2^2=4+2\epsilon_1\epsilon_2$다.

| $\epsilon_1$ | $\epsilon_2$ | $\boldsymbol{\epsilon}^\top\mathbf{B}\boldsymbol{\epsilon}$ | 평균과의 차의 제곱 |
|---:|---:|---:|---:|
| $1$ | $1$ | $6$ | $4$ |
| $1$ | $-1$ | $2$ | $4$ |
| $-1$ | $1$ | $2$ | $4$ |
| $-1$ | $-1$ | $6$ | $4$ |

평균은 4, 분산도 4다. 대칭 부분은 $\mathbf{S}=\begin{bmatrix}1&1\\1&3\end{bmatrix}$이므로 식 (8)은 $2(1^2+1^2)=4$를 준다. 가우시안이면 $2(1+1+1+9)=24$다. $\lVert\mathbf{B}\rVert_F^2+\operatorname{tr}(\mathbf{B}^2)=14+10=24$로도 같다. 두 분산의 차이 20은 $2(1^2+3^2)$이다.

### 유한차분과 표본으로 확인하기

아래 코드는 세 가지를 독립적인 방법과 비교한다. 결합층과 평면 흐름을 이은 변환의 로그 행렬식은 중심차분 야코비안으로 확인한다. 비선형 속도장 $\mathbf{v}(\mathbf{x},t)=\mathbf{U}\tanh(\mathbf{W}\mathbf{x}+t)$에서는 대각합 적분을 흐름 전체의 중심차분 야코비안과 비교한다. 식 (8)의 분산은 표본분산과 비교한다.

```python
import numpy as np
from scipy.integrate import solve_ivp

rng = np.random.default_rng(0)
d, n = 4, 400_000
W, U = 0.6 * rng.normal(size=(2, d, d))
w = np.array([0.5, -1.0, 0.8, 0.3])
u = np.array([1.0, 0.4, 0.5, -0.6])
x0 = rng.normal(size=d)

def fd_logdet(f, x, h=1e-4):  # 중심차분 야코비안의 로그 행렬식
    cols = [(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(d)]
    return np.linalg.slogdet(np.stack(cols, axis=1))[1]

def layers(x):  # 결합층 뒤에 평면 흐름, 로그 행렬식은 유도한 식
    a, b = x[:2], x[2:]
    s, t = np.tanh(W[:2, :2] @ a), np.sin(U[:2, :2] @ a)
    y = np.concatenate([a, b * np.exp(s) + t])
    c = w @ y + 0.3
    planar = np.log(abs(1 + (1 - np.tanh(c) ** 2) * (w @ u)))
    return y + u * np.tanh(c), s.sum() + planar

def jac_v(x, t):  # v(x, t) = U tanh(W x + t)의 야코비안
    return U @ np.diag(1 - np.tanh(W @ x + t) ** 2) @ W

def flow(x):  # 상태 x와 대각합의 적분을 함께 푼다
    def rhs(t, y):
        z = y[:d]
        return np.append(U @ np.tanh(W @ z + t), np.trace(jac_v(z, t)))
    sol = solve_ivp(rhs, (0, 1), np.append(x, 0.0), method="DOP853",
                    rtol=1e-11, atol=1e-12)
    return sol.y[:, -1]

print(f"층 합성: 유도식 {layers(x0)[1]:.5f}, "
      f"유한차분 {fd_logdet(lambda x: layers(x)[0], x0):.5f}")
print(f"연속 흐름: 대각합 적분 {flow(x0)[d]:.5f}, "
      f"유한차분 {fd_logdet(lambda x: flow(x)[:d], x0):.5f}")

B = jac_v(x0, 0.0)
S = (B + B.T) / 2
off = S - np.diag(np.diag(S))
print(f"대각합 참값: {np.trace(B):.4f}")
cases = [("가우시안", rng.normal(size=(n, d)), 2 * np.sum(S**2)),
         ("라데마허", rng.choice([-1.0, 1.0], size=(n, d)), 2 * np.sum(off**2))]
for name, eps, var in cases:
    q = np.sum((eps @ B) * eps, axis=1)
    print(f"{name}: 평균 {q.mean():.4f}, 표본분산 {q.var():.4f}, 식 {var:.4f}")
```

```text
층 합성: 유도식 0.38888, 유한차분 0.38888
연속 흐름: 대각합 적분 0.19986, 유한차분 0.19986
대각합 참값: 0.3199
가우시안: 평균 0.3201, 표본분산 4.9140, 식 4.9242
라데마허: 평균 0.3210, 표본분산 1.7307, 식 1.7287
```

앞의 두 줄에서는 유도식과 유한차분이 수치 오차 안에서 일치한다. 뒤의 두 줄에서는 평균이 대각합 참값과, 표본분산이 식 (8)과 표본 오차 안에서 일치한다.

## 부호와 평가 지점, 대칭화에서 틀리는 곳

**방향이 부호를 정한다.** 데이터에서 잠재로 가는 $f$의 야코비안이면 로그 행렬식을 더하고, 잠재에서 데이터로 가는 $g$의 야코비안이면 뺀다. Real NVP의 식 (3)은 앞의 형태이고 FFJORD의 식 (1)은 뒤의 형태다. 두 식은 같은 내용이며, $f$라는 글자가 가리키는 방향이 반대다.

**층의 야코비안은 입력에서 계산한다.** 식 (2)의 $k$번째 항은 $\mathbf{h}_{k-1}$에서 평가한다. 평면 흐름에서 $\mathbf{z}$를 먼저 갱신한 뒤 $h'(\mathbf{w}^\top\mathbf{z}+b)$를 구하면 다른 값이 나온다. 결합층은 $\mathbf{y}_a=\mathbf{x}_a$라서 이 실수가 드러나지 않는다.

**$\mathbf{s}$가 로그 배율인지 배율인지 확인한다.** Real NVP의 $s$는 지수함수에 들어가므로 로그 행렬식이 $\sum_j s_j$다. Glow의 $\mathbf{s}$는 곱해지는 배율 자체라서 $\sum_j\log\lvert s_j\rvert$다.

**식 (5)는 궤적을 따라간 변화다.** 고정된 위치에서 본 변화 $\partial_t\log p_t(\mathbf{x})$와 다르다. $p_t$가 양수이고 미분 가능하면 전미분을 전개해 두 양의 관계를 얻는다.

$$
\partial_t\log p_t(\mathbf{x})
+\mathbf{v}(\mathbf{x},t)\cdot\nabla_{\mathbf{x}}\log p_t(\mathbf{x})
=-\nabla\cdot\mathbf{v}(\mathbf{x},t)
$$

양변에 $p_t$를 곱하고 정리하면 [연속방정식](/posts/math-fokker-planck/) $\partial_tp_t=-\nabla\cdot(p_t\mathbf{v})$가 된다.

**가우시안 분산 $2\lVert\mathbf{B}\rVert_F^2$는 대칭행렬에서만 맞다.** 신경망의 $\mathbf{J}_v$는 보통 대칭이 아니므로 $\mathbf{S}$를 써야 한다. 앞의 예에서 $2\lVert\mathbf{B}\rVert_F^2=28$이지만 실제 분산은 24다. 라데마허도 마찬가지로 $\mathbf{B}$의 비대각 원소를 그대로 쓰면 8이 나오고, 실제 값은 4다.

**라데마허의 이득은 좌표계에 달려 있다.** 대각행렬이면 라데마허 추정의 분산은 0이다. 같은 행렬을 직교행렬로 회전하면 비대각 원소가 생겨 분산이 커질 수 있다. 가우시안의 분산 $2\lVert\mathbf{S}\rVert_F^2$는 회전해도 변하지 않는다.

**로그밀도의 불편 추정은 밀도의 불편 추정이 아니다.** 지수함수가 볼록하므로 [옌센 부등식](/posts/math-kl-divergence/)에 따라 추정값에 지수를 취한 평균은 참 밀도 이상이다. 앞의 선형 흐름에서 $\frac12\boldsymbol{\epsilon}^\top\mathbf{B}\boldsymbol{\epsilon}$은 1과 3을 절반씩 가지며 평균은 참값 2다. 그러나 밀도에 곱해지는 배율의 평균은 $\frac12(e^{-1}+e^{-3})=0.2088$이고, 참 배율은 $e^{-2}=0.1353$이다.

## 흐름 기반 모델 리뷰에서 만나는 자리

- [Real NVP](/posts/density-estimation-using-real-nvp/): 식 (2)와 (3)이 변수변환 공식이고, 식 (6)의 블록 하삼각 야코비안에서 로그 행렬식 $\sum_j s(x_{1:d})_j$를 얻는다.
- [NICE](/posts/nice-non-linear-independent-components-estimatio/): 덧셈 결합층의 오른쪽 아래 블록이 단위행렬이라 행렬식이 1이고, 맨 위의 대각 스케일 층이 목적함수에 $\sum_i\log\lvert S_{ii}\rvert$를 더한다.
- [Glow](/posts/glow-generative-flow-with-invertible-1x1-convolu/): 식 (6)에서 (7)로 갈 때 합성의 로그 행렬식을 층별 합으로 나누고, 식 (8)에서 삼각 야코비안의 대각 원소만 더한다.
- [Variational Inference with Normalizing Flows](/posts/variational-inference-with-normalizing-flows/): 평면 흐름의 식 (12)가 행렬식 보조정리로 로그 행렬식을 $O(D)$에 계산하고, 식 (13)이 이를 $K$단계에 걸쳐 뺀다.
- [FFJORD](/posts/ffjord-free-form-continuous-dynamics-for-scalabl/): 식 (7)이 Hutchinson 추정의 불편성이고, 식 (8)이 고정된 $\epsilon$ 하나로 순간 변수변환의 적분을 추정해도 편향이 없음을 보인다.
- [Invertible Residual Networks](/posts/invertible-residual-networks/): Lemma 7의 증명이 로그 행렬식을 블록별 합으로 나누고, 평가에서는 거듭제곱 급수의 대각합을 Hutchinson 추정량으로 구하며 표준오차가 기준 아래로 내려가도록 표본을 평균한다.

## 참고문헌

- George Papamakarios, Eric Nalisnick, Danilo Jimenez Rezende 외, *Normalizing Flows for Probabilistic Modeling and Inference*, arXiv 2019. <https://arxiv.org/abs/1912.02762>
- Will Grathwohl, Ricky T. Q. Chen, Jesse Bettencourt 외, *FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models*, arXiv 2018. <https://arxiv.org/abs/1810.01367>
- M.F. Hutchinson, *A stochastic estimator of the trace of the influence matrix for laplacian smoothing splines*, Communications in Statistics - Simulation and Computation 1990. <https://doi.org/10.1080/03610919008812866>
