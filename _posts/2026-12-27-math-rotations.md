---
title: "SO(3)와 SE(3), 쿼터니언"
date: 2026-12-27 09:21:00 +0900
categories:
  - AI
  - Math
tags: [math, rotation, so3, quaternion, lie-group, 3d-vision]
description: "회전 행렬의 조건에서 출발해 로드리게스 공식, 로그 사상, 쿼터니언, 6D 표현, SVD 사영, slerp를 단계별로 유도하고 숫자로 확인한다."
permalink: /posts/math-rotations/
math: true
---

로봇 손끝의 현재 방향이 $\mathbf{R}_0$이고 목표 방향이 $\mathbf{R}_t$일 때, 둘의 차이를 어떤 숫자로 적어야 하는가. [SLA 리뷰](/posts/sla-scaling-spatial-language-action-model-via-co/)의 행동 타깃은 $\Delta\mathbf{R}_t=\mathbf{R}_t\mathbf{R}_0^\top$을 구한 뒤 로그 사상으로 세 개의 수를 얻는다. 오일러 각을 직접 빼면 $179^\circ$와 $-179^\circ$의 차이가 $358^\circ$로 나온다. 실제 회전은 $2^\circ$ 차이다. 행렬을 곱하고 로그를 취하는 절차는 이 문제를 피한다.

이 글은 회전 행렬의 조건에서 시작해 로드리게스 공식, 로그 사상, 쿼터니언, 6D 표현, SVD 사영을 차례로 유도한다. 벡터는 열벡터이고, 회전은 좌표축이 아니라 점을 움직이는 능동 회전 $\mathbf{x}'=\mathbf{R}\mathbf{x}+\mathbf{t}$로 쓴다. 쿼터니언은 해밀턴 규약을 따르며 스칼라를 먼저 적는다.

## 회전 행렬과 강체 변환이 만족하는 조건

선형 변환 $\mathbf{R}\in\mathbb{R}^{3\times3}$이 모든 벡터의 길이를 보존한다고 하자. 모든 $\mathbf{x}$에 대해 $\lVert\mathbf{R}\mathbf{x}\rVert^2=\lVert\mathbf{x}\rVert^2$이므로 다음이 성립한다.

$$
\mathbf{x}^\top(\mathbf{R}^\top\mathbf{R}-\mathbf{I})\mathbf{x}=0
\qquad\text{(모든 }\mathbf{x}\text{)}
$$

괄호 안의 행렬 $\mathbf{B}=\mathbf{R}^\top\mathbf{R}-\mathbf{I}$는 대칭이다. $\mathbf{x}=\mathbf{e}_i$를 넣으면 $B_{ii}=0$이고, $\mathbf{x}=\mathbf{e}_i+\mathbf{e}_j$를 넣으면 $B_{ii}+B_{jj}+2B_{ij}=0$에서 $B_{ij}=0$이다. 따라서 $\mathbf{R}^\top\mathbf{R}=\mathbf{I}$다. 정사각행렬이므로 $\mathbf{R}^{-1}=\mathbf{R}^\top$이고 $\mathbf{R}\mathbf{R}^\top=\mathbf{I}$도 성립한다.

양변의 행렬식을 취하면 $(\det\mathbf{R})^2=1$이라 $\det\mathbf{R}=\pm1$이다. $\det\mathbf{R}=-1$인 $\operatorname{diag}(1,1,-1)$은 길이를 보존하지만 오른손 좌표계를 왼손 좌표계로 뒤집는 반사다. 회전만 남기려면 행렬식 조건을 더해야 한다.

$$
SO(3)=\{\mathbf{R}\in\mathbb{R}^{3\times3}:
\mathbf{R}^\top\mathbf{R}=\mathbf{I},\ \det\mathbf{R}=1\}
$$

성분은 아홉 개이고, 대칭인 등식 $\mathbf{R}^\top\mathbf{R}=\mathbf{I}$가 독립인 조건 여섯 개를 준다. 남는 자유도는 셋이다. 두 회전의 곱도 $(\mathbf{R}_1\mathbf{R}_2)^\top\mathbf{R}_1\mathbf{R}_2=\mathbf{R}_2^\top\mathbf{R}_2=\mathbf{I}$이고 행렬식이 $1$이므로 $SO(3)$에 속한다. 반면 두 회전의 합이나 평균은 일반적으로 속하지 않는다.

회전에 평행이동을 붙인 강체 변환의 집합이 $SE(3)$다. 동차좌표로 쓰면 행렬곱 하나로 다룰 수 있다.

$$
\mathbf{T}=\begin{bmatrix}\mathbf{R}&\mathbf{t}\\ \mathbf{0}^\top&1\end{bmatrix},
\qquad
\mathbf{T}\begin{bmatrix}\mathbf{x}\\1\end{bmatrix}
=\begin{bmatrix}\mathbf{R}\mathbf{x}+\mathbf{t}\\1\end{bmatrix}
$$

$\mathbf{T}_2$를 먼저, $\mathbf{T}_1$을 나중에 적용하면 합성 규칙이 나온다.

$$
\begin{aligned}
\mathbf{R}_1(\mathbf{R}_2\mathbf{x}+\mathbf{t}_2)+\mathbf{t}_1
&=\mathbf{R}_1\mathbf{R}_2\mathbf{x}+(\mathbf{R}_1\mathbf{t}_2+\mathbf{t}_1)
&&\text{(분배법칙)}
\end{aligned}
$$

나중에 적용한 회전이 먼저 한 평행이동까지 돌린다. 역변환은 $\mathbf{x}'=\mathbf{R}\mathbf{x}+\mathbf{t}$를 $\mathbf{x}$에 대해 풀면 된다. $\mathbf{t}$를 빼고 $\mathbf{R}^\top$을 왼쪽에 곱하면 $\mathbf{x}=\mathbf{R}^\top\mathbf{x}'-\mathbf{R}^\top\mathbf{t}$다.

$$
\mathbf{T}_1\mathbf{T}_2=
\begin{bmatrix}\mathbf{R}_1\mathbf{R}_2&\mathbf{R}_1\mathbf{t}_2+\mathbf{t}_1\\ \mathbf{0}^\top&1\end{bmatrix},
\qquad
\mathbf{T}^{-1}=
\begin{bmatrix}\mathbf{R}^\top&-\mathbf{R}^\top\mathbf{t}\\ \mathbf{0}^\top&1\end{bmatrix}
$$

## 반대칭 행렬에서 로드리게스 공식까지

$\theta$에 대해 미분 가능한 회전의 곡선 $\mathbf{R}(\theta)$를 생각한다. $\mathbf{R}\mathbf{R}^\top=\mathbf{I}$를 $\theta$로 미분하면 곱의 미분법에 따라 다음과 같다.

$$
\mathbf{R}'\mathbf{R}^\top+\mathbf{R}\mathbf{R}'^\top=\mathbf{0}
\quad\Longrightarrow\quad
(\mathbf{R}'\mathbf{R}^\top)^\top=-\mathbf{R}'\mathbf{R}^\top
$$

즉 $\mathbf{R}'\mathbf{R}^\top$은 반대칭 행렬이다. $3\times3$ 반대칭 행렬은 세 개의 수로 정해지며, 벡터 $\mathbf{a}=(a_1,a_2,a_3)$의 외적과 대응한다.

$$
[\mathbf{a}]_\times=
\begin{bmatrix}0&-a_3&a_2\\ a_3&0&-a_1\\ -a_2&a_1&0\end{bmatrix},
\qquad
[\mathbf{a}]_\times\mathbf{v}=\mathbf{a}\times\mathbf{v}
$$

반대칭 행렬에서 벡터를 꺼내는 역연산은 $(\cdot)^\vee$로 적는다. $([\mathbf{a}]_\times)^\vee=\mathbf{a}$다.

이제 단위벡터 $\mathbf{n}$을 축으로 일정하게 도는 경우를 본다. $\mathbf{K}=[\mathbf{n}]_\times$로 두면 $\mathbf{R}'(\theta)=\mathbf{K}\mathbf{R}(\theta)$, $\mathbf{R}(0)=\mathbf{I}$이고, 이 선형 미분방정식의 유일한 해는 행렬 지수다.

$$
\mathbf{R}(\theta)=\exp(\theta\mathbf{K})
=\sum_{k=0}^{\infty}\frac{\theta^k}{k!}\mathbf{K}^k
$$

이 급수는 모든 정사각행렬에서 절대수렴하므로 항의 순서를 바꿔도 된다. 급수를 닫으려면 $\mathbf{K}$의 거듭제곱을 알아야 한다. 벡터 삼중곱 $\mathbf{n}\times(\mathbf{n}\times\mathbf{v})=\mathbf{n}(\mathbf{n}^\top\mathbf{v})-\mathbf{v}(\mathbf{n}^\top\mathbf{n})$과 $\lVert\mathbf{n}\rVert=1$을 쓰면 다음을 얻는다.

$$
\begin{aligned}
\mathbf{K}^2&=\mathbf{n}\mathbf{n}^\top-\mathbf{I}
&&\text{(삼중곱)}\\
\mathbf{K}^3&=(\mathbf{K}\mathbf{n})\mathbf{n}^\top-\mathbf{K}
&&\text{(왼쪽에 }\mathbf{K}\text{)}\\
&=-\mathbf{K}
&&(\mathbf{n}\times\mathbf{n}=\mathbf{0})
\end{aligned}
$$

세제곱마다 부호가 바뀌어 돌아오므로 $m\ge0$에 대해 $\mathbf{K}^{2m+1}=(-1)^m\mathbf{K}$, $\mathbf{K}^{2m+2}=(-1)^m\mathbf{K}^2$이다. 급수를 $k=0$, 홀수, 2 이상의 짝수로 나누어 대입한다.

$$
\begin{aligned}
\exp(\theta\mathbf{K})
&=\mathbf{I}
+\left(\sum_{m\ge0}\frac{(-1)^m\theta^{2m+1}}{(2m+1)!}\right)\mathbf{K}
+\left(\sum_{m\ge0}\frac{(-1)^m\theta^{2m+2}}{(2m+2)!}\right)\mathbf{K}^2
\end{aligned}
$$

첫 괄호는 $\sin\theta$의 급수다. 둘째 괄호는 $\theta^2/2!-\theta^4/4!+\cdots$이며, $\cos\theta=1-\theta^2/2!+\theta^4/4!-\cdots$와 비교하면 $1-\cos\theta$다. 이것이 로드리게스 공식이다.

$$
\exp(\theta\mathbf{K})=\mathbf{I}+\sin\theta\,\mathbf{K}+(1-\cos\theta)\,\mathbf{K}^2
\tag{1}
$$

$\mathbf{K}^2=\mathbf{n}\mathbf{n}^\top-\mathbf{I}$를 대입하고 $\mathbf{v}$에 적용하면 기하학적 의미가 드러난다.

$$
\mathbf{R}\mathbf{v}=\cos\theta\,\mathbf{v}+\sin\theta\,(\mathbf{n}\times\mathbf{v})
+(1-\cos\theta)\,\mathbf{n}(\mathbf{n}^\top\mathbf{v})
\tag{2}
$$

축 방향 성분은 그대로 남고, 축에 수직인 성분은 평면 안에서 $\theta$만큼 돈다. 결과가 $SO(3)$에 속하는지도 바로 확인된다. $\mathbf{K}^\top=-\mathbf{K}$이므로 $\exp(\theta\mathbf{K})^\top=\exp(-\theta\mathbf{K})$이고, 둘은 교환되므로 곱이 $\exp(\mathbf{0})=\mathbf{I}$다. 행렬식은 $\det\exp(\mathbf{A})=e^{\operatorname{tr}\mathbf{A}}$에서 $e^0=1$이다.

축과 각도를 묶은 $\boldsymbol{\phi}=\theta\mathbf{n}$을 회전 벡터라 하고, 벡터를 받는 지수 사상을 $\operatorname{Exp}(\boldsymbol{\phi})=\exp([\boldsymbol{\phi}]_\times)$로 쓴다. $\theta=\lVert\boldsymbol{\phi}\rVert>0$이면 식 (1)은 다음과 같다.

$$
\operatorname{Exp}(\boldsymbol{\phi})=\mathbf{I}
+\frac{\sin\theta}{\theta}[\boldsymbol{\phi}]_\times
+\frac{1-\cos\theta}{\theta^2}[\boldsymbol{\phi}]_\times^2
$$

$\theta\to0$에서 두 계수의 극한은 $1$과 $1/2$이므로, 구현에서는 $\theta$가 작을 때 나눗셈 대신 테일러 전개를 쓴다.

### 모든 회전에는 축이 있다

식 (1)이 $SO(3)$의 원소를 만든다는 것과 모든 원소를 만든다는 것은 다른 명제다. 후자를 보이려면 임의의 $\mathbf{R}\in SO(3)$에 고정된 축이 있음을 확인하면 된다.

$$
\begin{aligned}
\det(\mathbf{R}-\mathbf{I})
&=\det(\mathbf{R}-\mathbf{R}\mathbf{R}^\top)
&&(\mathbf{R}\mathbf{R}^\top=\mathbf{I})\\
&=\det\mathbf{R}\,\det(\mathbf{I}-\mathbf{R}^\top)
&&\text{(묶어 냄)}\\
&=\det(\mathbf{I}-\mathbf{R})
&&(\det\mathbf{R}=1,\text{ 전치})\\
&=-\det(\mathbf{R}-\mathbf{I})
&&(3\times3\text{의 부호})
\end{aligned}
$$

따라서 $\det(\mathbf{R}-\mathbf{I})=0$이고 $\mathbf{R}\mathbf{n}=\mathbf{n}$인 단위벡터 $\mathbf{n}$이 있다. $\mathbf{R}^\top\mathbf{n}=\mathbf{n}$이기도 하므로, $\mathbf{n}^\top\mathbf{v}=0$이면 $\mathbf{n}^\top\mathbf{R}\mathbf{v}=(\mathbf{R}^\top\mathbf{n})^\top\mathbf{v}=0$이다. $\mathbf{n}$에 수직인 평면은 자기 자신으로 옮겨진다.

이 평면의 단위벡터 $\mathbf{u}$와 $\mathbf{m}=\mathbf{n}\times\mathbf{u}$를 기저로 잡으면, 평면 위에서 $\mathbf{R}$은 행렬식이 $1$인 $2\times2$ 직교행렬이다. 그래서 어떤 $\theta\in[0,2\pi)$에 대해 $\mathbf{R}\mathbf{u}=\cos\theta\,\mathbf{u}+\sin\theta\,\mathbf{m}$, $\mathbf{R}\mathbf{m}=-\sin\theta\,\mathbf{u}+\cos\theta\,\mathbf{m}$이다. 식 (2)에 $\mathbf{u}$, $\mathbf{m}$, $\mathbf{n}$을 넣은 결과와 모두 같으므로 $\mathbf{R}=\operatorname{Exp}(\theta\mathbf{n})$이다. 이 범위에서 $\theta>\pi$이면 $(\mathbf{n},\theta)$를 같은 회전인 $(-\mathbf{n},2\pi-\theta)$로 바꾼다. $2\pi-\theta$는 $(0,\pi)$에 들어가므로 각도를 $\theta\in[0,\pi]$로 둘 수 있다.

### 로그 사상: 행렬에서 회전 벡터로

식 (1)에서 각도와 축을 거꾸로 꺼낸다. 각도는 대각합에 들어 있다. $\operatorname{tr}\mathbf{K}=0$이고 $\operatorname{tr}\mathbf{K}^2=\operatorname{tr}(\mathbf{n}\mathbf{n}^\top)-3=-2$이므로 다음과 같다.

$$
\operatorname{tr}\mathbf{R}=3-2(1-\cos\theta)=1+2\cos\theta
\tag{3}
$$

축은 반대칭 부분에 들어 있다. $\mathbf{I}$와 $\mathbf{K}^2$은 대칭이라 $\mathbf{R}-\mathbf{R}^\top$에서 사라지고 $\mathbf{K}-\mathbf{K}^\top=2\mathbf{K}$만 남는다. 즉 $\mathbf{R}-\mathbf{R}^\top=2\sin\theta\,\mathbf{K}$다. $0<\theta<\pi$이면 $\sin\theta\neq0$으로 나눌 수 있다.

$$
\operatorname{Log}(\mathbf{R})=\theta\mathbf{n}
=\frac{\theta}{2\sin\theta}\,(\mathbf{R}-\mathbf{R}^\top)^\vee
\qquad(0<\theta<\pi)
\tag{4}
$$

두 끝점은 따로 다룬다.

- $\theta=0$이면 $\mathbf{R}=\mathbf{I}$이고 $\operatorname{Log}(\mathbf{I})=\mathbf{0}$이다. 근처에서 계수는 $1/2$로 수렴한다.
- $\theta=\pi$이면 $\mathbf{R}-\mathbf{R}^\top=\mathbf{0}$이라 식 (4)를 쓸 수 없다. 식 (1)에서 $\mathbf{R}=2\mathbf{n}\mathbf{n}^\top-\mathbf{I}$이므로 $\mathbf{n}\mathbf{n}^\top=(\mathbf{R}+\mathbf{I})/2$에서 축을 구한다. $\mathbf{n}$과 $-\mathbf{n}$이 같은 행렬을 주므로 $\pi\mathbf{n}$과 $-\pi\mathbf{n}$ 중 하나로 정해지지 않는다.

각도를 $\arccos((\operatorname{tr}\mathbf{R}-1)/2)$로 구하면 $0$과 $\pi$ 근처에서 오차가 커진다. $\arccos$의 도함수가 그곳에서 발산하기 때문이다. $\lVert(\mathbf{R}-\mathbf{R}^\top)^\vee\rVert=2\sin\theta$와 $\operatorname{tr}\mathbf{R}-1=2\cos\theta$를 함께 쓰는 $\operatorname{atan2}$가 안정적이다.

식 (3)은 두 회전의 거리도 준다. 상대 회전 $\mathbf{A}=\mathbf{R}_1^\top\mathbf{R}_2$의 각도를 $\theta$라 하면, 직교행렬을 곱해도 프로베니우스 노름은 변하지 않으므로 다음이 성립한다.

$$
\begin{aligned}
\lVert\mathbf{R}_1-\mathbf{R}_2\rVert_F^2
&=\lVert\mathbf{A}-\mathbf{I}\rVert_F^2
&&(\mathbf{R}_1^\top\text{ 곱})\\
&=6-2\operatorname{tr}\mathbf{A}
&&\text{(제곱 전개)}\\
&=4-4\cos\theta=8\sin^2(\theta/2)
&&\text{(식 (3), 반각)}
\end{aligned}
\tag{5}
$$

스펙트럼 노름으로 재면 값이 다르다. $\mathbf{A}-\mathbf{I}$는 축 방향 벡터를 $\mathbf{0}$으로 보낸다. 축에 수직인 $\mathbf{v}$에 대해서는 $\lVert\mathbf{A}\mathbf{v}-\mathbf{v}\rVert^2=2\lVert\mathbf{v}\rVert^2-2\mathbf{v}^\top\mathbf{A}\mathbf{v}=(2-2\cos\theta)\lVert\mathbf{v}\rVert^2$이고, 결과도 축에 수직이다. 따라서 특잇값은 $2\sin(\theta/2)$ 두 개와 $0$이며, $\lVert\mathbf{R}_1-\mathbf{R}_2\rVert_2^2=4\sin^2(\theta/2)$로 식 (5)의 절반이다.

## 단위 쿼터니언은 반각으로 회전한다

쿼터니언을 스칼라부와 벡터부로 나누어 $\mathbf{q}=(w,\mathbf{v})$, $\mathbf{v}=(x,y,z)$로 쓴다. 해밀턴 곱과 켤레는 다음과 같다.

$$
\begin{aligned}
\mathbf{q}_1\otimes\mathbf{q}_2
&=(w_1w_2-\mathbf{v}_1^\top\mathbf{v}_2,\;
w_1\mathbf{v}_2+w_2\mathbf{v}_1+\mathbf{v}_1\times\mathbf{v}_2)\\
\mathbf{q}^*&=(w,-\mathbf{v})
\end{aligned}
$$

이 곱은 결합법칙을 만족하지만, 외적 항 때문에 교환법칙은 성립하지 않는다. 정의에 대입하면 $\mathbf{q}\otimes\mathbf{q}^*=(\lVert\mathbf{q}\rVert^2,\mathbf{0})$이고 $(\mathbf{p}\otimes\mathbf{q})^*=\mathbf{q}^*\otimes\mathbf{p}^*$다. 두 식을 합치면 $\lVert\mathbf{p}\otimes\mathbf{q}\rVert=\lVert\mathbf{p}\rVert\lVert\mathbf{q}\rVert$이므로 단위 쿼터니언의 곱도 단위 쿼터니언이다.

단위 쿼터니언으로 벡터 $\mathbf{x}$를 양쪽에서 감싸는 연산 $\mathbf{q}\otimes(0,\mathbf{x})\otimes\mathbf{q}^*$를 계산한다. 왼쪽 곱은 $(-\mathbf{v}^\top\mathbf{x},\;w\mathbf{x}+\mathbf{v}\times\mathbf{x})$다. 여기에 $(w,-\mathbf{v})$를 곱하면 스칼라부는 다음과 같이 사라진다.

$$
-w\,\mathbf{v}^\top\mathbf{x}+(w\mathbf{x}+\mathbf{v}\times\mathbf{x})^\top\mathbf{v}=0
\qquad(\mathbf{v}\times\mathbf{x}\perp\mathbf{v})
$$

벡터부는 곱의 정의를 그대로 전개한다.

$$
\begin{aligned}
\mathbf{x}'
&=\mathbf{v}(\mathbf{v}^\top\mathbf{x})+w(w\mathbf{x}+\mathbf{v}\times\mathbf{x})
-(w\mathbf{x}+\mathbf{v}\times\mathbf{x})\times\mathbf{v}\\
&=\mathbf{v}(\mathbf{v}^\top\mathbf{x})+w^2\mathbf{x}+2w\,\mathbf{v}\times\mathbf{x}
+\mathbf{v}\times(\mathbf{v}\times\mathbf{x})
&&\text{(외적 반대칭)}\\
&=(w^2-\lVert\mathbf{v}\rVert^2)\mathbf{x}+2w\,\mathbf{v}\times\mathbf{x}
+2\mathbf{v}(\mathbf{v}^\top\mathbf{x})
&&\text{(삼중곱)}
\end{aligned}
\tag{6}
$$

$w^2+\lVert\mathbf{v}\rVert^2=1$이므로 어떤 각도 $\theta$와 단위벡터 $\mathbf{n}$으로 $w=\cos(\theta/2)$, $\mathbf{v}=\sin(\theta/2)\mathbf{n}$이라 쓸 수 있다. 배각 공식에 따라 세 계수는 차례로 $\cos\theta$, $\sin\theta$, $1-\cos\theta$가 되고, 식 (6)은 식 (2)와 같아진다. $\mathbf{q}$가 왼쪽과 오른쪽에서 한 번씩 작용하므로 각각이 절반씩 담당한다고 볼 수 있다.

$$
\mathbf{q}=\left(\cos\tfrac{\theta}{2},\;\sin\tfrac{\theta}{2}\,\mathbf{n}\right)
\quad\longleftrightarrow\quad
\mathbf{R}(\mathbf{q})=\operatorname{Exp}(\theta\mathbf{n})
$$

식 (6)을 행렬로 적으면 $\mathbf{R}(\mathbf{q})=(w^2-\lVert\mathbf{v}\rVert^2)\mathbf{I}+2w[\mathbf{v}]_\times+2\mathbf{v}\mathbf{v}^\top$이고, 노름이 $1$이라는 조건으로 대각 성분을 바꾸면 흔히 보는 형태가 된다.

$$
\mathbf{R}(\mathbf{q})=
\begin{bmatrix}
1-2(y^2+z^2)&2(xy-wz)&2(xz+wy)\\
2(xy+wz)&1-2(x^2+z^2)&2(yz-wx)\\
2(xz-wy)&2(yz+wx)&1-2(x^2+y^2)
\end{bmatrix}
$$

네트워크나 최적화기가 내놓은 $\tilde{\mathbf{q}}$는 단위 노름이 아니므로 $\tilde{\mathbf{q}}\neq\mathbf{0}$일 때 $\mathbf{q}=\tilde{\mathbf{q}}/\lVert\tilde{\mathbf{q}}\rVert$로 정규화한 뒤 넣는다. 합성은 $\mathbf{p}\otimes(\mathbf{q}\otimes(0,\mathbf{x})\otimes\mathbf{q}^*)\otimes\mathbf{p}^*$에 결합법칙과 켤레의 순서 반전을 적용하면 $\mathbf{R}(\mathbf{p}\otimes\mathbf{q})=\mathbf{R}(\mathbf{p})\mathbf{R}(\mathbf{q})$로, 행렬곱과 순서가 같다.

### 하나의 회전에 쿼터니언 두 개

식 (6)의 모든 항은 $\mathbf{q}$의 이차식이므로 $\mathbf{R}(-\mathbf{q})=\mathbf{R}(\mathbf{q})$다. 이 둘 말고 다른 것은 없다. $\mathbf{R}(\mathbf{q})=\mathbf{R}(\mathbf{q}')$이라 하고 $\mathbf{r}=\mathbf{q}'^*\otimes\mathbf{q}=(w_r,\mathbf{v}_r)$로 두면 $\mathbf{R}(\mathbf{r})=\mathbf{I}$다. 식 (6)의 대각합은 $3(w_r^2-\lVert\mathbf{v}_r\rVert^2)+2\lVert\mathbf{v}_r\rVert^2=4w_r^2-1$이고 이것이 $3$이어야 하므로 $w_r=\pm1$, $\mathbf{v}_r=\mathbf{0}$이다. 따라서 $\mathbf{q}=\pm\mathbf{q}'$이다. 단위 쿼터니언의 구면이 $SO(3)$를 정확히 두 겹으로 덮는다는 뜻에서 **이중 덮개**라 부른다.

그래서 쿼터니언 사이의 거리를 잴 때는 부호를 없애야 한다. $\mathbf{q}_1^*\otimes\mathbf{q}_2$의 스칼라부가 $w_1w_2+\mathbf{v}_1^\top\mathbf{v}_2=\langle\mathbf{q}_1,\mathbf{q}_2\rangle$이므로 상대 회전각 $\theta\in[0,\pi]$는 다음과 같다.

$$
\cos\tfrac{\theta}{2}=\lvert\langle\mathbf{q}_1,\mathbf{q}_2\rangle\rvert
$$

$\mathbf{q}_1$과 $\mathbf{q}_2$의 차이를 그대로 손실로 쓰면 같은 회전인 $\mathbf{q}$와 $-\mathbf{q}$에 가장 큰 벌점을 준다.

### 구면 선형 보간

두 단위 쿼터니언 $\mathbf{q}_0,\mathbf{q}_1$ 사이를 일정한 각속도로 잇는 식이 slerp다. $\cos\Omega=\langle\mathbf{q}_0,\mathbf{q}_1\rangle$이고 $0<\Omega<\pi$라 하자. $\mathbf{q}_1$에서 $\mathbf{q}_0$ 방향 성분을 빼면 $\lVert\mathbf{q}_1-\cos\Omega\,\mathbf{q}_0\rVert^2=1-\cos^2\Omega=\sin^2\Omega$이므로 $\mathbf{u}=(\mathbf{q}_1-\cos\Omega\,\mathbf{q}_0)/\sin\Omega$는 $\mathbf{q}_0$에 수직인 단위벡터다. 두 벡터가 이루는 평면에서 $s\Omega$만큼 돈 점을 적는다.

$$
\begin{aligned}
\mathbf{q}(s)
&=\cos(s\Omega)\,\mathbf{q}_0+\sin(s\Omega)\,\mathbf{u}\\
&=\frac{\sin\Omega\cos(s\Omega)-\cos\Omega\sin(s\Omega)}{\sin\Omega}\,\mathbf{q}_0
+\frac{\sin(s\Omega)}{\sin\Omega}\,\mathbf{q}_1
&&(\mathbf{u}\text{ 대입})\\
&=\frac{\sin((1-s)\Omega)}{\sin\Omega}\,\mathbf{q}_0
+\frac{\sin(s\Omega)}{\sin\Omega}\,\mathbf{q}_1
&&\text{(사인 뺄셈)}
\end{aligned}
\tag{7}
$$

이중 덮개 때문에 $\mathbf{q}_1$과 $-\mathbf{q}_1$은 같은 회전이지만 경로는 다르다. $\langle\mathbf{q}_0,\mathbf{q}_1\rangle<0$이면 $\mathbf{q}_1$의 부호를 뒤집어 짧은 쪽을 고른다. $\Omega$가 $0$에 가까우면 $\sin\Omega$로 나누는 대신 선형 보간 후 정규화한다.

식 (7)은 회전 행렬 쪽의 보간과 일치한다. 단위 쿼터니언 $\mathbf{q}_0^*$를 왼쪽에 곱하는 연산은 선형이며, $\mathbf{q}_0$을 $(1,\mathbf{0})$으로, $\mathbf{q}_1$을 $(\cos\Omega,\sin\Omega\,\mathbf{n})$으로 보낸다. 식 (7)에 적용하면 스칼라부는 $[\sin((1-s)\Omega)+\sin(s\Omega)\cos\Omega]/\sin\Omega=\cos(s\Omega)$, 벡터부는 $\sin(s\Omega)\mathbf{n}$이다. 이는 축 $\mathbf{n}$에 대한 각도 $2s\Omega$의 회전이다. 부호를 맞춘 뒤 상대 회전각 $\theta=2\Omega$가 $\pi$보다 작으면 다음과 같다.

$$
\mathbf{R}(s)=\mathbf{R}_0\operatorname{Exp}\!\big(s\operatorname{Log}(\mathbf{R}_0^\top\mathbf{R}_1)\big)
\tag{8}
$$

각도가 $s$에 비례하므로 각속도가 일정하다. 이 곡선이 최단 경로가 되는 이유는 [측지선과 지수사상](/posts/math-riemannian/)에서 다루는 측지선의 특수한 경우다.

## 연속인 표현에는 다섯 개 이상의 수가 필요하다

네트워크가 회전을 출력하게 하려면 회전을 벡터로 적어야 한다. Zhou 등은 이를 두 함수의 쌍으로 정의한다. 인코더 $g$는 $SO(3)$를 표현 공간으로 보내고, 디코더 $f$는 표현을 회전으로 되돌리며, 모든 $\mathbf{R}$에서 $f(g(\mathbf{R}))=\mathbf{R}$이다. $g$가 연속이면 연속 표현이라 부른다. $g$가 불연속이면 거의 같은 두 회전의 학습 타깃이 멀리 떨어지고, 연속함수인 네트워크가 그 도약을 흉내 내야 한다.

회전 벡터는 $\theta=\pi$에서 끊어진다. $z$축으로 $\pi$를 조금 넘게 돌면 $\operatorname{Log}$의 값이 $\pi\mathbf{e}_z$ 근처에서 $-\pi\mathbf{e}_z$ 근처로 건너뛴다. 쿼터니언은 부호를 잘 고르면 연속이 될 것 같지만 불가능하다. 연속인 $g$가 있다고 하고, 축 $\mathbf{n}$을 고정한 한 바퀴 회전 $\mathbf{R}(\theta)$, $\theta\in[0,2\pi]$를 따라가 보자. $\mathbf{q}(\theta)=(\cos(\theta/2),\sin(\theta/2)\mathbf{n})$이라 하면 $g(\mathbf{R}(\theta))=\varepsilon(\theta)\mathbf{q}(\theta)$이고 $\varepsilon(\theta)\in\{1,-1\}$이다. $\varepsilon$은 연속이면서 두 값만 가지므로 상수다. 그런데 $\mathbf{R}(0)=\mathbf{R}(2\pi)$인 반면 $\mathbf{q}(2\pi)=-\mathbf{q}(0)$이므로 모순이다.

Zhou 등은 더 일반적으로, 4차원 이하의 유클리드 공간에는 3D 회전의 연속 표현이 없음을 보이고 5차원과 6차원의 연속 표현을 제시한다. 6D 표현의 인코더는 회전 행렬의 첫 두 열을 그대로 꺼내므로 연속이다. 디코더는 그람-슈미트 직교화다. 네트워크 출력을 $\mathbf{a}_1,\mathbf{a}_2\in\mathbb{R}^3$라 하면 다음과 같다.

$$
\begin{aligned}
\mathbf{b}_1&=\mathbf{a}_1/\lVert\mathbf{a}_1\rVert
&&\text{(정규화)}\\
\tilde{\mathbf{b}}_2&=\mathbf{a}_2-(\mathbf{b}_1^\top\mathbf{a}_2)\mathbf{b}_1
&&(\mathbf{b}_1\text{ 성분 제거})\\
\mathbf{b}_2&=\tilde{\mathbf{b}}_2/\lVert\tilde{\mathbf{b}}_2\rVert
&&\text{(정규화)}\\
\mathbf{b}_3&=\mathbf{b}_1\times\mathbf{b}_2
&&\text{(오른손 방향)}
\end{aligned}
\tag{9}
$$

$\mathbf{a}_1$과 $\mathbf{a}_2$가 선형독립이면 두 분모가 모두 $0$이 아니다. $\mathbf{R}=[\mathbf{b}_1\ \mathbf{b}_2\ \mathbf{b}_3]$의 열은 정규직교이고, $\det\mathbf{R}=(\mathbf{b}_1\times\mathbf{b}_2)^\top\mathbf{b}_3=1$이다. 이미 회전 행렬인 $\mathbf{R}$의 첫 두 열을 넣으면 정규화와 성분 제거가 아무것도 바꾸지 않고, 셋째 열은 $\mathbf{r}_1\times\mathbf{r}_2=\mathbf{r}_3$으로 복원되므로 $f(g(\mathbf{R}))=\mathbf{R}$이다.

| 표현 | 수의 개수 | 유효한 값의 조건 | 인코더가 끊어지는 곳 |
|---|---:|---|---|
| 오일러 각 | 3 | 각도 범위 | 각도가 감기는 경계 등 |
| 회전 벡터 | 3 | $\lVert\boldsymbol{\phi}\rVert\le\pi$ | $\theta=\pi$ |
| 쿼터니언($w\ge0$로 고정) | 4 | $\lVert\mathbf{q}\rVert=1$ | $\theta=\pi$ |
| 6D | 6 | 두 벡터가 선형독립 | 없음 |
| 회전 행렬 | 9 | 직교, 행렬식 1 | 없음 |

연속성은 학습 타깃에 도약이 없다는 성질이고, 성능 순위를 정해 주지는 않는다. 회전 벡터도 $\theta<\pi$인 영역 안에서는 연속이므로, 데이터가 경계에서 떨어져 있으면 불연속이 문제가 되지 않는다. SLA의 RoboTwin 비교에서는 회전 벡터의 평균 성공률이 79.2%, Rot6D가 62.9%였다.

## 아무 행렬이나 가장 가까운 회전으로 보내기

네트워크가 아홉 개의 수를 자유롭게 출력했거나 수치 오차로 직교성이 깨졌다면, 그 행렬 $\mathbf{M}$에 가장 가까운 회전을 찾으면 된다. 프로베니우스 노름의 제곱을 전개한다.

$$
\lVert\mathbf{R}-\mathbf{M}\rVert_F^2
=3-2\operatorname{tr}(\mathbf{R}^\top\mathbf{M})+\lVert\mathbf{M}\rVert_F^2
\qquad(\lVert\mathbf{R}\rVert_F^2=\operatorname{tr}\mathbf{I}=3)
$$

$\mathbf{R}$에 의존하는 항은 하나뿐이므로 $\operatorname{tr}(\mathbf{R}^\top\mathbf{M})$을 최대화하는 문제가 된다. [특잇값 분해](/posts/math-svd-low-rank/) $\mathbf{M}=\mathbf{U}\mathbf{S}\mathbf{V}^\top$, $\mathbf{S}=\operatorname{diag}(\sigma_1,\sigma_2,\sigma_3)$, $\sigma_1\ge\sigma_2\ge\sigma_3\ge0$을 대입하고 $\mathbf{Z}=\mathbf{U}^\top\mathbf{R}\mathbf{V}$로 둔다.

$$
\begin{aligned}
\operatorname{tr}(\mathbf{R}^\top\mathbf{U}\mathbf{S}\mathbf{V}^\top)
&=\operatorname{tr}(\mathbf{V}^\top\mathbf{R}^\top\mathbf{U}\mathbf{S})
&&\text{(순환 성질)}\\
&=\operatorname{tr}(\mathbf{Z}^\top\mathbf{S})
=\sum_{i=1}^{3}\sigma_iZ_{ii}
&&(\mathbf{S}\text{는 대각})
\end{aligned}
$$

$\mathbf{Z}$는 직교행렬이고 행렬식은 $\delta=\det(\mathbf{U}\mathbf{V}^\top)\in\{1,-1\}$로 고정된다. 직교행렬의 성분은 절댓값이 $1$ 이하이므로 $\delta=1$이면 $\mathbf{Z}=\mathbf{I}$에서 최댓값 $\sigma_1+\sigma_2+\sigma_3$을 얻는다.

$\delta=-1$이면 $\mathbf{Z}=\mathbf{I}$를 고를 수 없다. 이때 $-\mathbf{Z}$는 $\det(-\mathbf{Z})=1$인 회전이므로 식 (3)에서 $\operatorname{tr}(-\mathbf{Z})\ge-1$, 즉 $\operatorname{tr}\mathbf{Z}\le1$이다. 합에서 $\sigma_3$을 묶어 낸 뒤 이 부등식을 쓴다.

$$
\begin{aligned}
\sum_i\sigma_iZ_{ii}
&=\sigma_3\operatorname{tr}\mathbf{Z}
+(\sigma_1-\sigma_3)Z_{11}+(\sigma_2-\sigma_3)Z_{22}\\
&\le\sigma_3+(\sigma_1-\sigma_3)+(\sigma_2-\sigma_3)
=\sigma_1+\sigma_2-\sigma_3
\end{aligned}
$$

등호는 $\mathbf{Z}=\operatorname{diag}(1,1,-1)$에서 성립한다. 두 경우를 합치고 $\mathbf{R}=\mathbf{U}\mathbf{Z}\mathbf{V}^\top$으로 되돌리면 사영 공식이 된다.

$$
\mathbf{R}^\star=\mathbf{U}\,\operatorname{diag}\!\big(1,1,\det(\mathbf{U}\mathbf{V}^\top)\big)\,\mathbf{V}^\top
\tag{10}
$$

최적해가 하나로 정해질 조건은 $\sigma_2+\delta\sigma_3>0$이다. $\delta=1$이면 $\sigma_2>0$, $\delta=-1$이면 $\sigma_2>\sigma_3$이 필요하다. 이 조건이 깨지는 행렬 근처에서는 입력이 조금만 바뀌어도 사영 결과가 크게 달라진다. 식 (9)는 $\mathbf{a}_1$의 방향을 그대로 보존하고 어긋남을 $\mathbf{a}_2$ 쪽에서 고치지만, 식 (10)은 세 열을 대등하게 다룬다.

### 두 점군을 맞추는 강체 변환

대응하는 점 $\mathbf{p}_k,\mathbf{y}_k$, $k=1,\dots,N$이 있을 때 $\sum_k\lVert\mathbf{R}\mathbf{p}_k+\mathbf{t}-\mathbf{y}_k\rVert^2$을 최소화하는 문제도 식 (10)으로 풀린다. $\mathbf{t}$에 대한 기울기를 $\mathbf{0}$으로 두면 $\mathbf{t}=\bar{\mathbf{y}}-\mathbf{R}\bar{\mathbf{p}}$다. 막대는 평균이다. 이를 대입하고 중심을 뺀 점을 $\tilde{\mathbf{p}}_k,\tilde{\mathbf{y}}_k$로 쓴다.

$$
\begin{aligned}
\sum_k\lVert\mathbf{R}\tilde{\mathbf{p}}_k-\tilde{\mathbf{y}}_k\rVert^2
&=\sum_k\big(\lVert\tilde{\mathbf{p}}_k\rVert^2+\lVert\tilde{\mathbf{y}}_k\rVert^2\big)
-2\sum_k\tilde{\mathbf{y}}_k^\top\mathbf{R}\tilde{\mathbf{p}}_k\\
\sum_k\tilde{\mathbf{y}}_k^\top\mathbf{R}\tilde{\mathbf{p}}_k
&=\operatorname{tr}(\mathbf{R}^\top\mathbf{H}),
\qquad\mathbf{H}=\sum_k\tilde{\mathbf{y}}_k\tilde{\mathbf{p}}_k^\top
\end{aligned}
$$

둘째 줄은 스칼라를 대각합으로 보고 전치와 순환 성질을 쓴 것이다. 최대화할 양이 앞과 같은 꼴이므로 $\mathbf{M}=\mathbf{H}$로 두고 식 (10)을 적용한 뒤 $\mathbf{t}$를 구한다. 이 절차가 Kabsch 알고리즘이다.

## 120도 회전 하나를 손으로 따라가기

축 $\mathbf{n}=(1,1,1)/\sqrt3$, 각도 $\theta=2\pi/3$을 택한다. $\cos\theta=-1/2$, $\sin\theta=\sqrt3/2$이므로 식 (2)의 세 계수에 해당하는 행렬은 다음과 같다.

$$
\begin{aligned}
\mathbf{R}
&=-\frac12\mathbf{I}
+\frac12\begin{bmatrix}0&-1&1\\1&0&-1\\-1&1&0\end{bmatrix}
+\frac12\begin{bmatrix}1&1&1\\1&1&1\\1&1&1\end{bmatrix}
=\begin{bmatrix}0&0&1\\1&0&0\\0&1&0\end{bmatrix}
\end{aligned}
$$

가운데 계수는 $\sin\theta/\sqrt3=1/2$, 마지막 계수는 $(1-\cos\theta)/3=1/2$이다. $\mathbf{e}_1\to\mathbf{e}_2\to\mathbf{e}_3\to\mathbf{e}_1$로 축을 순환시키는 회전이다.

**로그.** $\operatorname{tr}\mathbf{R}=0$에서 $\cos\theta=-1/2$, $\theta=2\pi/3\approx2.0944$다. $(\mathbf{R}-\mathbf{R}^\top)^\vee=(1,1,1)$이고 계수는 $\theta/(2\sin\theta)=2\pi/(3\sqrt3)\approx1.2092$이므로 회전 벡터는 $(1.2092,1.2092,1.2092)$다. 노름은 $1.2092\sqrt3\approx2.0944$로 각도와 같다.

**쿼터니언.** 반각은 $60^\circ$이므로 $\mathbf{q}=(\frac12,\frac{\sqrt3}{2}\cdot\frac{1}{\sqrt3}(1,1,1))=(\frac12,\frac12,\frac12,\frac12)$이다. $\mathbf{x}=\mathbf{e}_1$에 식 (6)을 적용하면 세 항은 $(-\frac12,0,0)$, $(0,\frac12,-\frac12)$, $(\frac12,\frac12,\frac12)$이고 합은 $(0,1,0)=\mathbf{e}_2$다.

**보간.** 항등 회전 $(1,0,0,0)$에서 $\mathbf{q}$까지의 중간점은 $\cos\Omega=1/2$, $\Omega=60^\circ$이고 두 계수가 모두 $\sin30^\circ/\sin60^\circ\approx0.5774$다. 결과는 $0.5774\,(1.5,0.5,0.5,0.5)\approx(0.8660,0.2887,0.2887,0.2887)$이며 $(\cos30^\circ,\sin30^\circ\,\mathbf{n})$, 곧 $60^\circ$ 회전이다.

**강체 변환.** $\mathbf{t}=(1,2,3)$이면 $\mathbf{x}=(1,0,0)$은 $(0,1,0)+(1,2,3)=(1,3,3)$으로 간다. $\mathbf{R}^\top\mathbf{t}=(2,3,1)$이므로 역변환의 평행이동은 $(-2,-3,-1)$이다. $\mathbf{R}^\top(1,3,3)^\top=(3,3,1)$에 더하면 $(1,0,0)$으로 돌아온다.

**6D 표현.** $\mathbf{a}_1=(0,2,0)$, $\mathbf{a}_2=(0,1,3)$이면 $\mathbf{b}_1=(0,1,0)$, $\mathbf{b}_1^\top\mathbf{a}_2=1$, $\tilde{\mathbf{b}}_2=(0,0,3)$, $\mathbf{b}_2=(0,0,1)$, $\mathbf{b}_3=(1,0,0)$이다. 열로 세우면 위와 같은 $\mathbf{R}$이 나온다.

**사영.** $\mathbf{M}=\operatorname{diag}(3,2,-1)$의 특잇값은 $3,2,1$이고 $\mathbf{U}=\operatorname{diag}(1,1,-1)$, $\mathbf{V}=\mathbf{I}$로 둘 수 있다. $\mathbf{U}\mathbf{V}^\top$은 반사이므로 셋째 부호를 뒤집어 $\mathbf{R}^\star=\mathbf{I}$를 얻는다. 거리의 제곱은 $4+1+4=9$이고, 공식으로도 $3-2(3+2-1)+14=9$다. 다른 회전 $\operatorname{diag}(1,-1,-1)$은 $4+9+0=13$으로 더 멀다. 반사 $\operatorname{diag}(1,1,-1)$은 $5$로 더 가깝지만 $SO(3)$의 원소가 아니다.

아래 코드는 임의의 축과 행렬에서 같은 관계를 확인한다. 로드리게스 공식과 쿼터니언은 급수 기반 행렬 지수 `expm`과, slerp는 행렬 로그 `logm`으로 만든 식 (8)과, SVD 사영은 쿼터니언 위의 수치 최적화와 비교한다.

```python
import numpy as np
from scipy.linalg import expm, logm
from scipy.optimize import minimize

rng = np.random.default_rng(0)

def hat(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])

def rodrigues(phi):                        # 노름이 0보다 큰 입력
    th = np.linalg.norm(phi)
    K = hat(phi / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

def log_so3(R):                            # 0 < theta < pi
    A = R - R.T
    a = np.array([A[2, 1], A[0, 2], A[1, 0]])
    th = np.arctan2(np.linalg.norm(a), np.trace(R) - 1)
    return th / (2 * np.sin(th)) * a

def quat_to_R(q):
    w, v = q[0], q[1:]
    return (w * w - v @ v) * np.eye(3) + 2 * w * hat(v) + 2 * np.outer(v, v)

def slerp(q0, q1, s):
    q1 = q1 if q0 @ q1 >= 0 else -q1       # 짧은 경로
    c = q0 @ q1
    if c > 1 - 1e-8:                       # sin(om)이 0에 가까운 경우
        q = (1 - s) * q0 + s * q1
        return q / np.linalg.norm(q)
    om = np.arccos(c)
    return (np.sin((1 - s) * om) * q0 + np.sin(s * om) * q1) / np.sin(om)

def project(M):
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt

n, th = rng.normal(size=3), 2.0
n /= np.linalg.norm(n)
R = expm(th * hat(n))
q = np.r_[np.cos(th / 2), np.sin(th / 2) * n]
print("max|rodrigues - expm| :", np.abs(rodrigues(th * n) - R).max())
print("max|quaternion - expm|:", np.abs(quat_to_R(q) - R).max())
print("max|log - theta*n|    :", np.abs(log_so3(R) - th * n).max())

q0, q1 = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 4)))
R0, R1 = quat_to_R(q0), quat_to_R(q1)
geo = R0 @ expm(0.3 * np.real(logm(R0.T @ R1)))
print("max|slerp - geodesic| :", np.abs(quat_to_R(slerp(q0, q1, 0.3)) - geo).max())

M = rng.normal(size=(3, 3))
M = M if np.linalg.det(M) < 0 else -M      # 반사 보정이 필요한 경우
loss = lambda p: np.sum((quat_to_R(p / np.linalg.norm(p)) - M) ** 2)
best = min(minimize(loss, rng.normal(size=4)).fun for _ in range(10))
print("distance^2 by SVD     :", np.sum((project(M) - M) ** 2))
print("distance^2 by search  :", best)
```

```text
max|rodrigues - expm| : 2.220446049250313e-16
max|quaternion - expm|: 2.220446049250313e-16
max|log - theta*n|    : 2.220446049250313e-16
max|slerp - geodesic| : 7.771561172376096e-16
distance^2 by SVD     : 6.580069673101306
distance^2 by search  : 6.5800696731018276
```

앞의 네 값은 같은 행렬이나 벡터를 두 방법으로 구한 차이이므로 부동소수점 오차 수준이어야 한다. 마지막 두 값은 최적화 허용 오차 안에서 일치한다.

## 순서, 부호, 경계에서 달라지는 결과

- **상대 회전의 좌우.** $\mathbf{R}_1\mathbf{R}_0^\top$은 왼쪽에 곱하는 차이이고 $\mathbf{R}_0^\top\mathbf{R}_1$은 오른쪽에 곱하는 차이다. 회전은 외적을 보존하므로 $\mathbf{R}[\mathbf{a}]_\times\mathbf{R}^\top=[\mathbf{R}\mathbf{a}]_\times$이고, $\theta<\pi$에서 $\operatorname{Log}(\mathbf{R}_1\mathbf{R}_0^\top)=\mathbf{R}_0\operatorname{Log}(\mathbf{R}_0^\top\mathbf{R}_1)$이다. 각도는 같지만 축을 적는 좌표계가 고정 좌표계와 물체 좌표계로 다르다. 한쪽으로 만든 타깃을 다른 쪽으로 복원하면 틀린 자세가 된다.
- **회전 벡터의 덧셈.** $\operatorname{Exp}(\boldsymbol{\phi}_1)\operatorname{Exp}(\boldsymbol{\phi}_2)$는 두 축이 평행하지 않으면 일반적으로 $\operatorname{Exp}(\boldsymbol{\phi}_1+\boldsymbol{\phi}_2)$와 다르다. $y$축 $90^\circ$ 뒤에 $x$축 $90^\circ$를 적용하면 앞 절의 $(1,1,1)$축 $120^\circ$ 회전이 된다. 회전 벡터를 더하면 $(1,1,0)$축으로 약 $127.3^\circ$ 도는 회전이 나온다.
- **평행이동의 차이.** $\mathbf{T}_t\mathbf{T}_0^{-1}$의 평행이동은 $\mathbf{t}_t-\mathbf{R}_t\mathbf{R}_0^\top\mathbf{t}_0$이며 $\mathbf{t}_t-\mathbf{t}_0$이 아니다. 위치와 회전의 차이를 따로 정의했다면 복원도 따로 해야 한다.
- **쿼터니언의 성분 순서.** 항등 회전 $(w,x,y,z)=(1,0,0,0)$을 $(x,y,z,w)$ 순서로 읽으면 $x$축 $180^\circ$ 회전이 된다. 노름이 여전히 $1$이라 정규화 검사로는 잡히지 않는다.
- **6D의 행과 열.** 첫 두 열로 만든 표현을 첫 두 행으로 읽으면 $\mathbf{R}^\top$, 곧 반대 방향 회전이 나온다.
- **SVD의 반사.** $\mathbf{U}\mathbf{V}^\top$만 쓰면 $\det\mathbf{M}<0$일 때 반사가 나온다. 점군이 한 평면에 놓여 $\sigma_3=0$이면 $\mathbf{U}\mathbf{V}^\top$의 부호가 SVD 구현의 선택에 따라 달라지므로, 식 (10)의 보정을 늘 넣는다.

## 리뷰에서 만나는 회전

- [SLA](/posts/sla-scaling-spatial-language-action-model-via-co/): 식 (9)의 $\mathbf{R}_t\mathbf{R}_0^\top$에 식 (10)의 로그 사상을 적용해 회전 행동 타깃을 만들고, 실행할 때는 지수 사상으로 되돌린 회전을 $\mathbf{R}_0$의 왼쪽에 곱한다. 리뷰의 $\mathrm{Log}(\cdot)^\vee$가 이 글의 $\operatorname{Log}$다.
- [3D Gaussian Splatting](/posts/3d-gaussian-splatting-for-real-time-radiance-fie/): 식 (6)의 공분산 $RSS^\top R^\top$에서 $R$을 정규화한 쿼터니언으로 만들어, 경사 하강 중에도 회전이 유효하게 유지되도록 한다.
- [DiffAssemble](/posts/diffassemble-a-unified-graph-diffusion-model-for/): 회전 손실이 정답 회전의 전치와 예측 회전의 곱을 항등행렬과 비교한다. 상대 회전각이 $\theta$인 조각의 손실은 리뷰의 표기 $\lVert\cdot\rVert_2^2$을 이 글처럼 스펙트럼 노름으로 읽으면 $4\sin^2(\theta/2)$이고, 성분 제곱합인 프로베니우스 노름으로 읽으면 이 글의 식 (5)인 $8\sin^2(\theta/2)$이다. 3D에서는 쿼터니언에 가우시안 잡음을 더하면 단위 노름이 깨질 수 있어 $SO(3)$ 위에서 확산시킨다.
- [Register Any Point](/posts/register-any-point-scaling-3d-point-cloud-regist/): 식 (3)의 뷰별 사영이 매 스텝 Kabsch로 최적 강체 변환을 구해 추정점을 입력 점군의 $SE(3)$ 궤도로 되돌리며, 이때 SVD 해에서 반사를 배제해야 한다.

## 참고문헌

- Joan Solà, *Quaternion kinematics for the error-state Kalman filter*, arXiv 2017. <https://arxiv.org/abs/1711.02508>
- Joan Solà, Jeremie Deray, Dinesh Atchuthan, *A micro Lie theory for state estimation in robotics*, arXiv 2018. <https://arxiv.org/abs/1812.01537>
- Yi Zhou, Connelly Barnes, Jingwan Lu 외, *On the Continuity of Rotation Representations in Neural Networks*, arXiv 2018. <https://arxiv.org/abs/1812.07035>
