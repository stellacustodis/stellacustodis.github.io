---
title: "연속방정식과 Fokker-Planck 방정식"
date: 2026-12-27 09:10:00 +0900
categories:
  - AI
  - Math
tags: [math, fokker-planck, continuity-equation, sde, diffusion, score-function]
description: "질량 보존에서 연속방정식을, 이토 공식과 부분적분에서 Fokker-Planck 방정식을 유도하고 확산항을 score 속도로 바꿔 OU 과정의 정상분포까지 계산한다."
permalink: /posts/math-fokker-planck/
math: true
---

[Score SDE 리뷰](/posts/score-sde/)의 probability flow ODE는 SDE에서 잡음을 없애고 드리프트를 $\mathbf{f}-\frac12g(t)^2\nabla_{\mathbf{x}}\log p_t$로 바꾼 식이다. 시각마다의 주변분포가 원래 SDE와 같다고 하는데, 입자 하나의 경로를 들여다보아서는 계수가 왜 $\frac12$인지 알 수 없다. 잡음이 밀도 $p_t$를 어떻게 바꾸는지를 방정식으로 적어야 한다.

속도장을 따라 움직이는 입자의 밀도는 연속방정식을 만족하고, SDE를 따르는 입자의 밀도는 Fokker-Planck 방정식을 만족한다. 두 번째 식을 첫 번째 식의 꼴로 다시 쓰면 score가 들어간 속도장이 나오고, 계수 $\frac12$도 그 과정에서 정해진다.

## 상자를 드나드는 질량과 연속방정식

입자가 $\dot{\mathbf{x}}_t=\mathbf{v}(\mathbf{x}_t,t)$를 따라 움직이고 시각 $t$의 밀도가 $p_t(\mathbf{x})$라고 하자. $p$와 $\mathbf{v}$는 $(\mathbf{x},t)$에 대해 연속 미분 가능하다고 가정한다.

공간에 고정된 유계 영역 $\Omega$를 잡고, 매끄러운 경계의 바깥쪽 단위 법선을 $\mathbf{n}$이라 하자. 짧은 시간 $dt$ 동안 면적 요소 $dS$를 통과하는 입자는 높이가 $\mathbf{v}\cdot\mathbf{n}\,dt$인 기둥 안에 있던 입자다. 그 질량은 $p_t\,\mathbf{v}\cdot\mathbf{n}\,dS\,dt$이고, 부호가 음이면 들어오는 양이다. 단위 시간에 단위 면적을 지나는 질량인 **플럭스**를 $\mathbf{j}=p_t\mathbf{v}$로 정의하면, 질량이 생기거나 사라지지 않는다는 조건은 다음과 같다.

$$
\frac{d}{dt}\int_\Omega p_t\,d\mathbf{x}
=-\oint_{\partial\Omega}\mathbf{j}\cdot\mathbf{n}\,dS.
\tag{1}
$$

왼쪽은 $\Omega$가 고정되어 있고 $\partial_tp_t$가 연속이므로 미분을 적분 안으로 넣을 수 있다. 오른쪽에는 발산정리를 쓴다.

$$
\int_\Omega\left(\partial_tp_t+\nabla\cdot\mathbf{j}\right)d\mathbf{x}=0.
$$

이 식은 모든 $\Omega$에서 성립한다. 피적분함수가 어떤 점에서 양수라면 연속성 때문에 그 점을 둘러싼 작은 공에서도 양수다. 그 공을 $\Omega$로 잡으면 적분이 양수가 되어 모순이다. 음수인 경우도 같다. 따라서 피적분함수는 모든 점에서 0이고, 이것이 연속방정식이다.

$$
\partial_tp_t=-\nabla\cdot(p_t\mathbf{v}).
\tag{2}
$$

1차원 구간 $[a,b]$에서 식 (1)은 "질량의 증가율은 $j(a)-j(b)$"라는 말이 된다. 뒤의 손 계산에서 이 꼴을 쓴다.

식 (2)는 고정된 위치에서 본 변화율이다. 움직이는 입자 위에서 본 로그밀도도 여기서 나온다. $p_t>0$인 곳에서 곱의 미분으로 발산을 전개하고 $p_t$로 나눈다.

$$
\partial_t\log p_t
=-\nabla\cdot\mathbf{v}-\mathbf{v}\cdot\nabla\log p_t.
$$

궤적을 따라 전미분하면 연쇄법칙으로 $\dot{\mathbf{x}}_t\cdot\nabla\log p_t=\mathbf{v}\cdot\nabla\log p_t$가 더해져 둘째 항이 상쇄된다.

$$
\frac{d}{dt}\log p_t(\mathbf{x}_t)=-\nabla\cdot\mathbf{v}(\mathbf{x}_t,t).
$$

[야코비안과 변수변환](/posts/math-change-of-variables/)에서 $\log\det$의 시간 미분으로 얻는 식과 같다.

### 시험함수로 다시 쓰기

SDE의 경로는 미분할 수 없어서 $\mathbf{v}$를 바로 적을 수 없다. 대신 매끄러운 함수의 기댓값이 변하는 속도는 계산할 수 있다. 그래서 식 (2)를 기댓값만으로 얻는 방법을 먼저 본다.

**시험함수** $\varphi$는 무한히 미분 가능하고, 어떤 유계 집합 밖에서 0인 함수다. $F$가 연속 미분 가능하면 $\partial_i(\varphi F)=F\,\partial_i\varphi+\varphi\,\partial_iF$이다. $\varphi F$는 충분히 먼 곳에서 0이므로 왼쪽을 $x_i$ 방향으로 적분하면 0이다. 따라서

$$
\int F\,\partial_i\varphi\,d\mathbf{x}
=-\int\varphi\,\partial_iF\,d\mathbf{x}.
\tag{3}
$$

경계항은 $\varphi$가 없애므로 $F$가 먼 곳에서 0으로 간다는 가정은 필요 없다.

궤적 위에서 연쇄법칙을 쓰면 $\frac{d}{dt}\varphi(\mathbf{x}_t)=\nabla\varphi(\mathbf{x}_t)\cdot\mathbf{v}(\mathbf{x}_t,t)$이다. 기댓값을 밀도로 쓰고 식 (3)을 $F=p_tv_i$에 적용한다.

$$
\begin{aligned}
\int\varphi\,\partial_tp_t\,d\mathbf{x}
&=\int\nabla\varphi\cdot\mathbf{v}\,p_t\,d\mathbf{x}
&&\text{(연쇄법칙)}\\
&=-\int\varphi\,\nabla\cdot(p_t\mathbf{v})\,d\mathbf{x}
&&\text{(부분적분)}
\end{aligned}
$$

모든 $\varphi$에 대해 $\int\varphi\,q\,d\mathbf{x}=0$이고 $q$가 연속이면 $q=0$이다. $q$가 양수인 작은 공 안에서만 양수인 $\varphi$를 고르면 적분이 양수가 되기 때문이다. $q=\partial_tp_t+\nabla\cdot(p_t\mathbf{v})$에 적용하면 식 (2)가 다시 나온다.

## 이토 공식에서 Fokker-Planck 방정식으로

확산 계수가 상태에 의존하는 경우까지 포함해 다음 SDE를 둔다.

$$
d\mathbf{x}_t=\mathbf{f}(\mathbf{x}_t,t)\,dt
+\mathbf{G}(\mathbf{x}_t,t)\,d\mathbf{w}_t,
\qquad \mathbf{A}=\mathbf{G}\mathbf{G}^\top.
$$

가정은 다음과 같다.

- $\mathbf{f}$와 $\mathbf{G}$는 $(\mathbf{x},t)$에 대해 연속이고, 구간 $[0,T]$에서 폭발하지 않는 해가 있다. 해 $\mathbf{x}_t$는 브라운 운동의 정보에 적응하고 경로가 연속이다.
- $\mathbf{f}$는 $\mathbf{x}$로 한 번, $\mathbf{A}$는 두 번 연속 미분 가능하다.
- 밀도 $p_t$가 존재하고, $t$로 한 번, $\mathbf{x}$로 두 번 연속 미분 가능하다.

[이토 공식](/posts/math-ito-calculus/)을 $\varphi(\mathbf{x}_t)$에 적용한다. $dx_i\,dx_j=A_{ij}\,dt$이므로 이차 테일러 항의 계수 $\frac12$이 남는다.

$$
\begin{aligned}
d\varphi(\mathbf{x}_t)
&=(\mathcal{L}_t\varphi)(\mathbf{x}_t)\,dt
+\nabla\varphi(\mathbf{x}_t)^\top\mathbf{G}(\mathbf{x}_t,t)\,d\mathbf{w}_t,\\
\mathcal{L}_t\varphi
&=\sum_if_i\,\partial_i\varphi
+\frac12\sum_{i,j}A_{ij}\,\partial_i\partial_j\varphi.
\end{aligned}
$$

이 식을 $t$에서 $t+\Delta t$까지 적분하고 기댓값을 취한다. 이토 적분의 피적분함수 $\nabla\varphi^\top\mathbf{G}$는 적응된 연속 과정이라 가측이다. $\varphi$가 유계 집합 밖에서 0이고 $\mathbf{G}$가 연속이므로 유계이기도 하다. 그러면 $\mathbb{E}\int\lVert\mathbf{G}^\top\nabla\varphi\rVert^2ds<\infty$이고 이토 적분의 기댓값은 0이다.

$$
\mathbb{E}[\varphi(\mathbf{x}_{t+\Delta t})]
-\mathbb{E}[\varphi(\mathbf{x}_t)]
=\int_t^{t+\Delta t}
\mathbb{E}[(\mathcal{L}_s\varphi)(\mathbf{x}_s)]\,ds.
$$

$\mathcal{L}_s\varphi$도 유계이고 연속이라 기댓값과 시간 적분의 순서를 바꿀 수 있고, 적분 안의 기댓값은 $s$에 대해 연속이다. $\Delta t$로 나누고 $\Delta t\to0$으로 보내면

$$
\int\varphi\,\partial_tp_t\,d\mathbf{x}
=\int\Big(\sum_if_i\,\partial_i\varphi
+\frac12\sum_{i,j}A_{ij}\,\partial_i\partial_j\varphi\Big)
p_t\,d\mathbf{x}.
$$

이제 $\varphi$에 걸린 미분을 식 (3)으로 옮긴다. 드리프트 항은 한 번, 확산 항은 두 번 옮긴다.

$$
\begin{aligned}
\int f_ip_t\,\partial_i\varphi\,d\mathbf{x}
&=-\int\varphi\,\partial_i(f_ip_t)\,d\mathbf{x},\\
\int A_{ij}p_t\,\partial_i\partial_j\varphi\,d\mathbf{x}
&=-\int\partial_j(A_{ij}p_t)\,\partial_i\varphi\,d\mathbf{x}
&&\text{(첫 번째)}\\
&=\int\varphi\,\partial_i\partial_j(A_{ij}p_t)\,d\mathbf{x}
&&\text{(두 번째)}
\end{aligned}
$$

부호는 한 번 옮길 때마다 바뀌므로 드리프트 항은 음, 확산 항은 양이다. 모든 $\varphi$에 대해 성립하므로 앞 절의 논법으로 적분을 벗긴다. 이것이 Fokker-Planck 방정식이며 Kolmogorov 전방 방정식이라고도 부른다.

$$
\partial_tp_t=-\sum_i\partial_i(f_ip_t)
+\frac12\sum_{i,j}\partial_i\partial_j(A_{ij}p_t).
\tag{4}
$$

$\mathbf{G}=g(t)\mathbf{I}$이면 $A_{ij}=g(t)^2\delta_{ij}$이고 $\mathbf{x}$에 의존하지 않으므로 미분 밖으로 나온다.

$$
\partial_tp_t=-\nabla\cdot(\mathbf{f}p_t)
+\frac12g(t)^2\Delta p_t.
$$

## 확산 플럭스를 score 속도로 바꾸기

식 (4)의 두 항에서 바깥 미분 $\partial_i$를 묶으면 연속방정식과 같은 꼴이 된다.

$$
\partial_tp_t=-\nabla\cdot\mathbf{j},
\qquad
j_i=f_ip_t-\frac12\sum_j\partial_j(A_{ij}p_t).
\tag{5}
$$

$\mathbf{A}=g^2\mathbf{I}$이면 확산이 만드는 플럭스는 $-\frac12g^2\nabla p_t$이다. 밀도가 높은 쪽에서 낮은 쪽으로 흐르고, 크기는 밀도의 기울기에 비례한다.

$p_t(\mathbf{x})>0$인 곳에서는 $\partial_jp_t=p_t\,\partial_j\log p_t=p_ts_j$이다. 곱의 미분으로 식 (5)의 확산 항을 전개한다.

$$
\begin{aligned}
\sum_j\partial_j(A_{ij}p_t)
&=p_t\sum_j\partial_jA_{ij}+\sum_jA_{ij}\,\partial_jp_t\\
&=p_t\left[\nabla\cdot\mathbf{A}+\mathbf{A}\mathbf{s}\right]_i,
\qquad
[\nabla\cdot\mathbf{A}]_i=\sum_j\partial_jA_{ij}.
\end{aligned}
$$

따라서 $\mathbf{j}=p_t\mathbf{v}$로 쓸 수 있고 속도장은 다음과 같다.

$$
\mathbf{v}=\mathbf{f}-\frac12\nabla\cdot\mathbf{A}
-\frac12\mathbf{A}\mathbf{s}
\quad\xrightarrow{\ \mathbf{A}=g^2\mathbf{I}\ }\quad
\mathbf{v}=\mathbf{f}-\frac12g(t)^2\mathbf{s}.
\tag{6}
$$

score 앞의 $\frac12$은 이토 공식의 이차항 계수가 그대로 내려온 것이다.

이 속도장으로 $\dot{\mathbf{x}}=\mathbf{v}(\mathbf{x},t)$를 풀면 SDE와 같은 주변분포를 얻는다. $p_0$에서 출발한 ODE 입자의 밀도를 $q_t$라 하자. $q_t$는 $\partial_tq_t=-\nabla\cdot(q_t\mathbf{v})$를 만족하고, 식 (5)에 의해 $p_t$도 같은 $\mathbf{v}$에 대해 같은 식을 만족한다. $\mathbf{v}$가 $\mathbf{x}$에 대해 국소 [립시츠](/posts/math-lipschitz/)이고 궤적이 유한 시간에 무한대로 달아나지 않으면 이 방정식의 해는 초기 밀도로 유일하게 정해지므로 $q_t=p_t$이다. 유일성이 없으면 같은 방정식을 만족한다는 사실만으로 두 밀도가 같다고 할 수 없다.

잡음을 일부만 남길 수도 있다. $\rho\ge0$에 대해 다음 SDE를 보자.

$$
d\mathbf{x}=\Big[\mathbf{f}-\frac{1-\rho^2}{2}g^2\mathbf{s}\Big]dt
+\rho\,g\,d\mathbf{w}.
$$

$p_t$를 넣어 플럭스를 계산하면 score 항이 $-\frac{1-\rho^2}{2}g^2\nabla p_t$를, 잡음이 $-\frac{\rho^2}{2}g^2\nabla p_t$를 낸다. 합은 $\rho$와 무관하게 $-\frac12g^2\nabla p_t$이다. 따라서 $p_t$는 모든 $\rho$에서 이 SDE의 Fokker-Planck 방정식을 만족하고, 그 해가 초기 밀도로 유일하게 정해지면 주변분포도 $p_t$로 같다. $\rho=1$은 원래 SDE이고 $\rho=0$은 ODE다. 시간을 거꾸로 돌리는 SDE는 [역시간 SDE와 확률 흐름 ODE](/posts/math-reverse-sde/)에서 다룬다.

$p_t=0$인 곳에서는 score가 정의되지 않으므로 식 (6)도 쓸 수 없다. 데이터가 저차원 집합에 몰려 있으면 $t=0$이 그런 경우다. 플럭스 식 (5)는 $p_t$로 나누지 않으므로 밀도가 매끄럽기만 하면 0인 점에서도 뜻이 있다.

## 부분적분의 경계항이 사라질 조건

식 (4)의 유도에서는 시험함수가 경계항을 없앴다. 전체 질량($\psi=1$)이나 이차 모멘트($\psi=\lVert\mathbf{x}\rVert^2$)처럼 먼 곳에서 0이 아닌 $\psi$를 쓰면 사정이 다르다. 반지름 $R$인 공 $B_R$에서 $\nabla\cdot(\psi\mathbf{j})=\nabla\psi\cdot\mathbf{j}+\psi\nabla\cdot\mathbf{j}$를 적분하고 발산정리를 쓰면

$$
\int_{B_R}\psi\,\partial_tp_t\,d\mathbf{x}
=\int_{B_R}\nabla\psi\cdot\mathbf{j}\,d\mathbf{x}
-\oint_{\partial B_R}\psi\,\mathbf{j}\cdot\mathbf{n}\,dS.
\tag{7}
$$

마지막 항이 $R\to\infty$에서 0으로 가야 $\frac{d}{dt}\mathbb{E}[\psi]=\int\nabla\psi\cdot\mathbf{j}\,d\mathbf{x}$라고 쓸 수 있다. $\psi$가 유계일 때는 다음 두 조건이면 충분하다.

- $\int\lVert\mathbf{j}\rVert\,d\mathbf{x}<\infty$이고 $\nabla\psi\cdot\mathbf{j}$도 적분 가능하다.
- $t$ 근방의 모든 시각에서 $\vert\psi\,\partial_tp_t\vert$가 시각과 무관한 적분 가능한 함수 하나를 넘지 않는다.

첫 조건의 $\int\lVert\mathbf{j}\rVert\,d\mathbf{x}$를 반지름별로 나누면 $\int_0^\infty\big(\oint_{\partial B_R}\lVert\mathbf{j}\rVert\,dS\big)dR$이다. 음이 아닌 함수의 적분이 유한하므로 괄호 안이 0으로 가는 반지름의 열 $R_k\to\infty$가 있고, $\psi$가 유계이므로 식 (7)의 경계항도 이 열을 따라 0으로 간다. 여기까지는 열 $R_k$에서만 성립하는 결론이다. 한편 식 (7)의 나머지 두 적분은 피적분함수가 적분 가능하므로 $R\to\infty$에서 각각 수렴한다. 그러면 두 적분의 차이인 경계항도 극한을 가지고, 그 극한은 $R_k$를 따라 얻은 값인 0과 같아야 한다. 둘째 조건은 왼쪽의 극한 $\int\psi\,\partial_tp_t\,d\mathbf{x}$에서 미분을 적분 밖으로 꺼내 $\frac{d}{dt}\mathbb{E}[\psi]$로 쓰는 데에도 필요하다.

$\psi$가 다항식으로 커지면 $\mathbb{E}[\vert\psi\vert]<\infty$를 더하고, 첫 조건의 $\int\lVert\mathbf{j}\rVert\,d\mathbf{x}$를 $\int\lVert\psi\mathbf{j}\rVert\,d\mathbf{x}$로 바꾼다. $p_t$가 평균과 공분산이 시간에 따라 매끄럽게 변하는 비퇴화 가우시안이고 $\mathbf{f}$, $\mathbf{A}$, $\mathbf{A}$의 일계 미분이 다항식 이하로 커지면 이 조건을 모두 만족한다. 가우시안 꼬리가 어떤 다항식의 증가보다 빨리 줄어들기 때문이다.

조건이 깨지는 예로 1차원 속도장 $v(x)=1+x^2$과 밀도 $p(x)=\frac{1}{\pi(1+x^2)}$를 보자. $j=pv=\frac1\pi$이 상수이므로 $\partial_tp=0$이고 연속방정식은 모든 점에서 성립한다. $\psi=\tanh$를 넣으면 왼쪽은 0인데 $\int\psi'j\,dx=\frac2\pi$이다. 차이는 경계항 $[\psi j]_{-\infty}^{\infty}=\frac2\pi$가 메운다. 실제 입자는 $x_t=\tan(t+c)$를 따라 유한 시간에 $+\infty$로 달아나고, 이 밀도는 같은 양이 $-\infty$에서 들어온다고 가정한 해다.

영역에 벽이 있으면 경계조건을 따로 정해야 한다.

| 경계 | 조건 | 전체 질량 |
|---|---|---|
| 전체 공간 | 먼 구면을 지나는 플럭스 적분이 0으로 감 | 보존 |
| 반사벽 | $\mathbf{j}\cdot\mathbf{n}=0$ | 보존 |
| 흡수벽 | $p_t=0$ | 늘지 않음 |
| 주기 경계 | 마주 보는 면에서 $p_t$와 $\mathbf{j}$가 일치 | 보존 |

반사벽의 조건은 플럭스가 0이라는 것이지 밀도의 법선 미분이 0이라는 것이 아니다. $\mathbf{A}=g^2\mathbf{I}$이면 $p_t\,\mathbf{f}\cdot\mathbf{n}=\frac12g^2\,\partial_{\mathbf{n}}p_t$이고, 벽에서 $\mathbf{f}\cdot\mathbf{n}=0$일 때만 두 조건이 같다. 흡수벽에서는 $p_t=0$이라 $\nabla p_t=-\lVert\nabla p_t\rVert\,\mathbf{n}$이고, 식 (5)에서 $\mathbf{j}\cdot\mathbf{n}=\frac12\lVert\nabla p_t\rVert\,\mathbf{n}^\top\mathbf{A}\mathbf{n}\ge0$이 되어 질량이 밖으로만 나간다.

## OU 과정의 정상분포

1차원 Ornstein-Uhlenbeck(OU) 과정은 원점으로 당기는 선형 드리프트에 일정한 잡음을 더한 SDE다.

$$
dx=-\kappa x\,dt+g\,dw,\qquad \kappa>0,\ g>0.
$$

정상분포는 $\partial_tp=0$인 밀도다. 식 (5)에서 $\partial_xj=0$이므로 $j$는 $x$와 무관한 상수 $c$다.

$$
-\kappa xp-\frac{g^2}{2}p'=c.
$$

양변에 $-\frac{2}{g^2}e^{\kappa x^2/g^2}$을 곱하면 왼쪽이 곱의 미분으로 묶인다.

$$
\frac{d}{dx}\left(p\,e^{\kappa x^2/g^2}\right)
=-\frac{2c}{g^2}\,e^{\kappa x^2/g^2}.
$$

0에서 $x$까지 적분하면

$$
p(x)=e^{-\kappa x^2/g^2}
\left[p(0)-\frac{2c}{g^2}\int_0^xe^{\kappa y^2/g^2}dy\right].
$$

$c>0$이면 $x\to\infty$에서, $c<0$이면 $x\to-\infty$에서 대괄호가 $-\infty$로 가서 $p$가 음수가 된다. 밀도는 음수일 수 없으므로 $c=0$이다. 남은 $e^{-\kappa x^2/g^2}$을 $e^{-x^2/(2V)}$와 비교하면 분산이 정해진다.

$$
p_\infty=\mathcal{N}\!\left(0,\frac{g^2}{2\kappa}\right).
$$

$j=0$이므로 정상분포에서 식 (6)의 속도는 0이다. probability flow ODE의 입자는 멈추지만 SDE의 입자는 계속 움직이며, 드리프트 플럭스와 확산 플럭스가 상쇄되어 밀도만 유지된다. 같은 상쇄를 일반 밀도 $\pi$에 요구해 $\mathbf{f}=\frac12g^2\nabla\log\pi$로 두면 [랑주뱅 동역학](/posts/math-langevin/)이 된다.

정상분포로 가는 도중의 밀도도 구할 수 있다. 초기분포가 $\mathcal{N}(m_0,V_0)$이면 해가 $\mathcal{N}(m(t),V(t))$ 꼴이라고 두고 대입한다. $f=-\kappa x$이고 $p'=ps$, $p''=p(s'+s^2)$이므로 식 (4)를 $p$로 나누면

$$
\partial_t\log p=\kappa+\kappa xs+\frac{g^2}{2}(s'+s^2).
$$

$u=x-m$이라 하면 $s=-u/V$, $s'=-1/V$, $x=u+m$이다. 양변을 $u$로 적는다.

$$
\begin{aligned}
\text{좌변}&=-\frac{\dot V}{2V}+\frac{\dot m}{V}u
+\frac{\dot V}{2V^2}u^2,\\
\text{우변}&=\Big(\kappa-\frac{g^2}{2V}\Big)-\frac{\kappa m}{V}u
+\Big(\frac{g^2}{2V^2}-\frac{\kappa}{V}\Big)u^2.
\end{aligned}
$$

상수항과 $u^2$의 계수는 둘 다 $\dot V=-2\kappa V+g^2$을 주고, $u$의 계수는 $\dot m=-\kappa m$을 준다. 세 조건이 서로 모순되지 않으므로, 이 두 식을 따르는 $m$과 $V$를 넣은 가우시안은 식 (4)와 초기조건을 만족한다. $V-\frac{g^2}{2\kappa}$에 대한 식으로 바꾸면 지수함수로 풀린다.

$$
m(t)=m_0e^{-\kappa t},\qquad
V(t)=\frac{g^2}{2\kappa}
+\Big(V_0-\frac{g^2}{2\kappa}\Big)e^{-2\kappa t}.
\tag{8}
$$

대입으로 확인한 것은 이 가우시안이 방정식의 해라는 점까지다. SDE의 밀도가 실제로 이 해인지는 SDE를 직접 풀어 확인한다. $e^{\kappa t}x_t$에 이토 공식을 적용하면 $\kappa e^{\kappa t}x_t\,dt$와 드리프트 $-\kappa e^{\kappa t}x_t\,dt$가 상쇄되어 $d(e^{\kappa t}x_t)=g\,e^{\kappa t}dw_t$만 남는다. 0에서 $t$까지 적분하고 $e^{-\kappa t}$을 곱한다.

$$
x_t=e^{-\kappa t}x_0+g\int_0^te^{-\kappa(t-s)}\,dw_s.
$$

피적분함수가 확률적이지 않고 $[0,t]$에서 유계이므로 이토 적분은 평균이 0인 가우시안이다. $x_0$가 브라운 운동과 독립이면 두 항도 독립이고, 독립인 가우시안의 합인 $x_t$도 가우시안이다. 평균은 $m_0e^{-\kappa t}$이고, 분산은 이토 등거리로 계산한다.

$$
\begin{aligned}
\operatorname{Var}(x_t)
&=V_0e^{-2\kappa t}+g^2\int_0^te^{-2\kappa(t-s)}\,ds\\
&=V_0e^{-2\kappa t}+\frac{g^2}{2\kappa}\left(1-e^{-2\kappa t}\right).
\end{aligned}
$$

식 (8)의 $V(t)$와 같으므로 식 (8)의 가우시안이 SDE의 밀도다.

$t\to\infty$에서 $m\to0$, $V\to\frac{g^2}{2\kappa}$이다. $\kappa=\frac12\beta(t)$, $g^2=\beta(t)$처럼 계수가 시간에 따라 변해도 비율 $\frac{g^2}{2\kappa}=1$이 일정하면 매 시각 $j=0$이 되어 $\mathcal{N}(0,1)$이 유지된다.

### 구간 [1, 2]의 질량을 손으로 계산하기

$\kappa=1$, $g^2=2$로 두면 정상분포는 $\mathcal{N}(0,1)$이다. 어떤 순간의 밀도가 $\mathcal{N}(1,2)$라고 하자. $m=1$, $V=2$이고 score는 $s(x)=-\frac{x-1}{2}$이다. 식 (6)의 속도는

$$
v(x)=-x-\frac12\cdot2\cdot\Big(-\frac{x-1}{2}\Big)
=-\frac{x+1}{2}.
$$

| 양 | $x=1$ | $x=2$ |
|---|---|---|
| 드리프트 $f=-x$ | $-1$ | $-2$ |
| score $s$ | $0$ | $-0.5$ |
| 확산의 속도 $-\frac12g^2s$ | $0$ | $0.5$ |
| 속도 $v$ | $-1$ | $-1.5$ |
| 밀도 $p$ | $0.2821$ | $0.2197$ |
| 플럭스 $j=pv$ | $-0.2821$ | $-0.3295$ |

밀도는 $\frac{1}{\sqrt{4\pi}}=0.2821$과 $0.2821\times e^{-1/4}=0.2821\times0.7788=0.2197$이다. 두 끝에서 질량이 모두 왼쪽으로 흐른다. $x=2$로 0.3295가 들어오고 $x=1$로 0.2821이 나가므로 구간의 질량은 단위 시간당

$$
j(1)-j(2)=-0.2821+0.3295=0.0474
$$

만큼 늘어난다.

누적분포로 같은 값을 얻을 수 있다. 구간 끝 $x$의 표준화 좌표를 $a=(x-m)/\sqrt V$라 하면 $\dot a=-\frac{\dot m}{\sqrt V}-\frac{(x-m)\dot V}{2V^{3/2}}$이다. 이 순간 $\dot m=-1$, $\dot V=-2\cdot2+2=-2$이다.

- $x=2$: $a=0.7071$, $\dot a=0.7071+0.3536=1.0607$, 표준정규 밀도 $0.3107$, 곱은 $0.3295$
- $x=1$: $a=0$, $\dot a=0.7071$, 표준정규 밀도 $0.3989$, 곱은 $0.2821$

차이는 $0.0474$로 플럭스 계산과 같다.

한 점에서도 맞춰 본다. $x=2$에서 $u=1$이므로 식 (8)을 얻을 때의 좌변은 $\frac{2}{4}-\frac12-\frac{2}{8}=-\frac14$이다. 연속방정식 쪽은 $-v'-vs=\frac12-(-1.5)(-0.5)=-\frac14$이다.

score의 계수를 $\frac12$ 대신 1로 두면 $v(2)=-1$, $v(1)=-1$이 되고 질량 변화율은 $-0.2821+0.2197=-0.0624$이다. 늘어나야 할 구간이 줄어드는 것으로 부호까지 바뀐다.

## 이중 우물에서 격자, SDE, ODE 비교

드리프트가 $f(x)=x-x^3$이면 밀도가 두 봉우리로 갈라지고 $p_t$를 식 (8)처럼 적을 수 없다. 세 방법으로 시각 $T=1$의 분포를 구해 비교한다. 첫째는 식 (5)의 플럭스를 셀 경계마다 계산하고 양 끝 플럭스를 0으로 둔 격자 해다. 둘째는 SDE를 직접 모의한 표본이다. 셋째는 격자 해에서 얻은 score를 식 (6)에 넣은 ODE 입자다. 마지막으로 score 계수를 1로 바꾼 ODE도 함께 돌린다. 표본으로 구한 값에는 표준오차 `se`를 함께 찍는다.

```python
import numpy as np

rng = np.random.default_rng(0)
g, T, dt, N = 1.0, 1.0, 1e-3, 40_000


def f(x):
    return x - x * x * x


# 격자: 셀 중심 c에 밀도, 셀 경계 edges에 플럭스를 둔다
edges = np.linspace(-3.0, 3.0, 151)
dx = edges[1] - edges[0]
c = 0.5 * (edges[1:] + edges[:-1])
p = np.exp(-0.5 * ((c - 0.5) / 0.3) ** 2)
p /= p.sum() * dx

x0 = 0.5 + 0.3 * rng.standard_normal(N)
x_sde, x_half, x_one = x0.copy(), x0.copy(), x0.copy()

for _ in range(round(T / dt)):
    score = np.gradient(np.log(p), dx)
    s_half = np.interp(x_half, c, score)
    s_one = np.interp(x_one, c, score)
    x_half += dt * (f(x_half) - 0.5 * g**2 * s_half)
    x_one += dt * (f(x_one) - g**2 * s_one)
    x_sde += dt * f(x_sde) + g * np.sqrt(dt) * rng.standard_normal(N)
    j = np.zeros(len(edges))  # 양 끝은 반사벽: 플럭스 0
    j[1:-1] = f(edges[1:-1]) * 0.5 * (p[1:] + p[:-1])
    j[1:-1] -= 0.5 * g**2 * (p[1:] - p[:-1]) / dx
    p = p - dt * np.diff(j) / dx


def row(name, y):
    a, b, r = y > 0, y**2, np.sqrt(N)
    print(f"{name:<20} P(x>0)={a.mean():.4f} (se {a.std() / r:.4f})"
          f"  E[x^2]={b.mean():.4f} (se {b.std() / r:.4f})")


print(f"{'grid total mass':<20} {p.sum() * dx:.10f}")
print(f"{'Fokker-Planck grid':<20} P(x>0)={p[c > 0].sum() * dx:.4f}"
      f"{'':<14}E[x^2]={(p * c * c).sum() * dx:.4f}")
row("SDE samples", x_sde)
row("ODE, score coef 1/2", x_half)
row("ODE, score coef 1", x_one)
```

```text
grid total mass      1.0000000000
Fokker-Planck grid   P(x>0)=0.7080              E[x^2]=0.8394
SDE samples          P(x>0)=0.7067 (se 0.0023)  E[x^2]=0.8374 (se 0.0038)
ODE, score coef 1/2  P(x>0)=0.7087 (se 0.0023)  E[x^2]=0.8487 (se 0.0039)
ODE, score coef 1    P(x>0)=0.5320 (se 0.0025)  E[x^2]=11.1575 (se 0.0451)
```

격자 해의 전체 질량은 1로 유지된다. 한 셀에서 빠진 플럭스가 이웃 셀에 그대로 들어가고 양 끝에서는 0이기 때문이다. SDE 표본과 계수 $\frac12$의 ODE에서 구한 두 통계량은 격자 해와 표준오차의 3배 안에서 맞는다. 격자 간격과 시간 간격을 한 가지로 고정한 비교이므로, 남은 차이 중 이산화 오차가 얼마인지는 이 출력만으로 가를 수 없다. 계수 1의 ODE는 바깥으로 미는 속도가 두 배라 다른 분포로 간다.

## 결과가 달라지는 부호와 계수

- score 계수 $\frac12$과 1은 서로 다른 식의 계수다. probability flow ODE는 $\frac12$이고, 역시간 SDE는 잡음을 함께 넣으면서 1을 쓴다. $f=0$, $g$가 상수, $p_0=\mathcal{N}(0,V_0)$이면 $V_t=V_0+g^2t$이다. 계수 $\frac12$의 ODE는 $x(t)=x(0)\sqrt{V_t/V_0}$이므로 분산이 $V_t$이고, 계수 1의 ODE는 $x(t)=x(0)V_t/V_0$이므로 분산이 $V_t^2/V_0$이다.
- $\mathbf{A}$가 $\mathbf{x}$에 의존하면 이계 미분 안에 있어야 한다. $dx=x\,dw$의 확산 항은 $\frac12(x^2p)''$이다. 이를 $\frac12x^2p''$으로 쓰면, 꼬리가 충분히 빨리 줄어드는 $p$에서 두 번 부분적분한 전체 적분이 $\int p\,dx=1$이 되어 질량이 저절로 늘어난다.
- $\mathcal{L}_t$와 식 (4)의 연산자는 다르다. $\mathcal{L}_t$는 함수의 기댓값에 쓰고 드리프트 항이 $+\mathbf{f}\cdot\nabla\varphi$이다. 밀도에 쓰는 식은 $-\nabla\cdot(\mathbf{f}p)$이고 $\mathbf{f}$까지 미분한다.
- 식 (6)의 score는 그 시각 그 과정의 주변밀도 $p_t$의 것이다. 다른 과정의 score를 넣으면 $p_t\mathbf{s}=\nabla p_t$가 성립하지 않아 확산 항이 상쇄되지 않는다.
- 차원이 2 이상이면 정상분포에서 $\nabla\cdot\mathbf{j}=0$이어도 $\mathbf{j}=\mathbf{0}$이 아닐 수 있다. 반대칭 행렬 $\mathbf{S}$로 $\mathbf{f}=-\kappa\mathbf{x}+\mathbf{S}\mathbf{x}$를 만들면 정상분포는 $\mathcal{N}(\mathbf{0},\frac{g^2}{2\kappa}\mathbf{I})$ 그대로인데 $\mathbf{j}=p\,\mathbf{S}\mathbf{x}$가 남는다. $\operatorname{tr}\mathbf{S}=0$이고 $\mathbf{x}^\top\mathbf{S}\mathbf{x}=0$이라 이 플럭스의 발산이 0이기 때문이다.
- 잡음을 $\sqrt{2D}\,d\mathbf{w}$로 쓰는 글에서는 $g^2=2D$이므로 확산 항이 $D\Delta p$이고 score 속도가 $-D\mathbf{s}$이다. $\frac12$이 없어진 것이 아니라 $D$에 들어 있다.
- 주변분포가 같다는 말은 경로의 분포가 같다는 뜻이 아니다. 정상 상태의 OU 과정에서 ODE 입자는 제자리에 있지만, SDE 입자는 두 시각 사이의 상관이 $e^{-\kappa\tau}$로 줄어든다($\tau$는 시간 간격).

## 이 방정식을 쓰는 리뷰

- [Score-Based Generative Modeling through SDEs](/posts/score-sde/): Eq. 35의 Kolmogorov forward equation에서 확산 항을 드리프트로 옮겨 Eq. 37의 Liouville equation을 얻고, 이로부터 Eq. 13과 Eq. 17의 probability flow ODE에 계수 $\frac12$이 붙는 이유를 확인한다.
- [Flow Matching for Generative Modeling](/posts/flow-matching/): Theorem 1에서 조건부 플럭스를 데이터분포로 합쳐 주변 연속방정식을 만들고, Eq. 39의 Fokker-Planck 방정식을 Eq. 40의 결정론적 벡터장으로 바꾼다.
- [Rectified Flow](/posts/rectified-flow/): Theorem D.3에서 시험함수의 기댓값을 미분한 Eq. 12를 연속방정식 Eq. 13으로 바꾸고, 해의 유일성으로 $Z_t$와 $X_t$의 주변분포가 같다고 결론 낸다.
- [An Introduction to Flow Matching and Diffusion Models](/posts/introduction-to-flow-matching-and-diffusion-mode/): 정리 17에서 ODE에 잡음을 더할 때, 드리프트에 넣은 score 보정이 식 (49)의 라플라시안 항을 상쇄해 같은 주변 경로가 유지됨을 보인다.
- [Rectified SDE 이미지 반전과 편집](/posts/semantic-image-inversion-and-editing-using-recti/): 정리 3.4에서 score 보정의 기여와 확산 항 $D_\gamma\Delta r$이 상쇄되어 제어된 SDE와 ODE의 밀도 진화가 같아진다.

## 참고문헌

- Hannes Risken, *The Fokker-Planck Equation: Methods of Solution and Applications*, Springer Series in Synergetics 1996. <https://doi.org/10.1007/978-3-642-61544-3>
- Simo Särkkä, Arno Solin, *Applied Stochastic Differential Equations*, Cambridge University Press 2019. <https://doi.org/10.1017/9781108186735>
- Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma 외, *Score-Based Generative Modeling through Stochastic Differential Equations*, arXiv 2020. <https://arxiv.org/abs/2011.13456>
