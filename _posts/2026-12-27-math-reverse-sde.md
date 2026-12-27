---
title: "역시간 SDE와 확률 흐름 ODE"
date: 2026-12-27 09:13:00 +0900
categories:
  - AI
  - Math
tags: [math, sde, diffusion, score-based, probability-flow-ode, ddim]
description: "Fokker-Planck 방정식에서 역시간 SDE와 확률 흐름 ODE를 유도하고, 잡음 세기를 바꾼 SDE 가족과 DDIM 갱신의 관계를 가우시안 예로 확인한다."
permalink: /posts/math-reverse-sde/
math: true
---

[Score-SDE 리뷰](/posts/score-sde/)에는 생성 과정을 나타내는 식이 두 개 나온다. 하나는 score에 $g(t)^2$를 곱하고 잡음을 더하는 역시간 SDE이고, 다른 하나는 score에 $\frac12 g(t)^2$를 곱하고 잡음을 더하지 않는 ODE(Eq. 13)다. 두 식은 같은 시간별 주변분포를 갖는다. 그런데 계수가 왜 하나는 $1$이고 하나는 $\frac12$인지, 잡음만 지우면 왜 안 되는지는 식만 보아서는 알기 어렵다.

두 식은 모두 밀도의 시간 변화식 하나에서 나온다. 이 글은 [Fokker-Planck 방정식](/posts/math-fokker-planck/)에서 출발해 역시간 SDE와 확률 흐름 ODE를 유도하고, 둘을 양 끝으로 포함하는 SDE 가족을 만든다. 이어서 DDIM 갱신이 이 ODE의 어떤 이산화인지 확인한다. 시간은 $t=0$이 데이터, $t=T$가 노이즈다.

## 출발점이 되는 밀도 방정식과 조건

전방 SDE는 다음과 같다.

$$
d\mathbf{x}=\mathbf{f}(\mathbf{x},t)\,dt+g(t)\,d\mathbf{w}
$$

$\mathbf{x}_t$의 밀도를 $p_t$라 하면 Fokker-Planck 방정식이 성립한다.

$$
\partial_t p_t
=-\nabla\cdot(\mathbf{f}\,p_t)+\frac12 g(t)^2\Delta p_t
\tag{1}
$$

이 글 전체에서 다음을 가정한다.

- $\mathbf{f}$는 가측이고 $\mathbf{x}$에 대해 국소 립시츠이며 선형 증가 조건을 $[0,T]$에서 고르게 만족한다. $g$는 연속이고 $\mathbf{x}$에 의존하지 않는다.
- $\mathbf{x}_0$는 $\mathbf{w}$와 독립이고 2차 모멘트가 유한하다.
- $p_t(\mathbf{x})>0$이고, $p_t$는 $\mathbf{x}$로 두 번, $t$로 한 번 연속 미분 가능하다.
- $\mathbf{f}p_t$와 $\nabla p_t$는 무한대에서 충분히 빨리 0으로 간다.
- 아래에서 만드는 SDE와 ODE는 해가 있고, 대응하는 밀도 방정식은 초기 밀도가 주어지면 해가 유일하다.

데이터가 저차원 집합에 몰려 있으면 $t=0$에서 밀도가 없고 score가 발산할 수 있다. 그때는 구간을 $[t_{\min},T]$, $t_{\min}>0$으로 줄여 읽는다.

유도에서 반복해 쓰는 도구는 하나다. score $\mathbf{s}(\mathbf{x},t)=\nabla\log p_t(\mathbf{x})$에 연쇄법칙을 쓰면 $\mathbf{s}=\nabla p_t/p_t$이고, $p_t>0$이므로 양변에 $p_t$를 곱할 수 있다. 여기에 발산을 취하면 다음을 얻는다.

$$
\nabla p_t=p_t\,\mathbf{s},
\qquad
\Delta p_t=\nabla\cdot(p_t\,\mathbf{s})
\tag{2}
$$

확산항 $\Delta p_t$를 속도 $\mathbf{s}$로 밀도를 옮기는 이동항처럼 바꿔 쓸 수 있다는 뜻이다. 아래의 모든 계수는 확산항 가운데 얼마를 이동항으로 바꾸는지에 따라 정해진다.

## 시간을 뒤집으면 확산의 부호가 바뀐다

$\tau=T-t$로 두고 $\mathbf{y}_\tau=\mathbf{x}_{T-\tau}$의 밀도를 $q_\tau=p_{T-\tau}$라 하자. $\tau$는 0에서 $T$까지 증가하므로 $\mathbf{y}_\tau$는 노이즈에서 데이터로 간다. 우변의 $p_t,\mathbf{f},g,\mathbf{s}$는 모두 $t=T-\tau$에서 계산한다.

$$
\begin{aligned}
\partial_\tau q_\tau
&=-\partial_t p_t
&&\text{(연쇄법칙)}\\
&=\nabla\cdot(\mathbf{f}p_t)-\tfrac12 g^2\Delta p_t
&&\text{(식 1)}
\end{aligned}
$$

확산항의 계수가 $-\frac12g^2$이다. SDE의 확산항은 계수가 $\frac12(\text{잡음 세기})^2\ge0$이어야 하므로, 이 식은 그대로는 어떤 SDE의 Fokker-Planck 방정식도 아니다. 그래서 $\frac12g^2\Delta p_t$를 더하고 빼서 양의 확산항을 만들고, 남는 $-g^2\Delta p_t$를 식 (2)로 이동항에 넣는다.

$$
\begin{aligned}
\partial_\tau q_\tau
&=\nabla\cdot(\mathbf{f}p_t)-g^2\Delta p_t+\tfrac12g^2\Delta p_t
&&\text{(더하고 빼기)}\\
&=\nabla\cdot(\mathbf{f}p_t)-\nabla\cdot(g^2\mathbf{s}\,p_t)
+\tfrac12g^2\Delta p_t
&&\text{(식 2)}\\
&=-\nabla\cdot\big((-\mathbf{f}+g^2\mathbf{s})\,q_\tau\big)
+\tfrac12g^2\Delta q_\tau
&&\text{(발산을 묶음)}
\end{aligned}
$$

둘째 줄에서 $g^2$를 발산 안으로 넣을 수 있는 것은 $g$가 $\mathbf{x}$에 의존하지 않기 때문이다. 마지막 줄은 드리프트가 $-\mathbf{f}+g^2\mathbf{s}$, 확산 계수가 $g$인 SDE의 Fokker-Planck 방정식이다.

$$
d\mathbf{y}_\tau
=\big[-\mathbf{f}+g^2\mathbf{s}\big]\,d\tau
+g\,d\bar{\mathbf{w}}_\tau,
\qquad d\tau>0
$$

$dt=-d\tau$를 대입하면 드리프트의 부호가 통째로 바뀌고, 문헌에서 흔히 보는 **역시간 SDE**가 된다.

$$
d\mathbf{x}
=\big[\mathbf{f}(\mathbf{x},t)-g(t)^2\mathbf{s}(\mathbf{x},t)\big]\,dt
+g(t)\,d\bar{\mathbf{w}},
\qquad dt<0
\tag{3}
$$

$\bar{\mathbf{w}}$는 $t$가 $T$에서 0으로 줄어드는 방향으로 진행하는 브라운 운동이고, 출발점 $\mathbf{x}_T$와 독립이다. 잡음항의 부호는 바꾸지 않아도 된다. 가우시안 증분은 부호를 바꾸어도 분포가 같다.

## 역시간 SDE는 전이밀도까지 맞는다

앞 절에서 맞춘 것은 시점별 밀도뿐이다. Anderson의 결과는 이보다 강하다. 식 (3)의 해는 전방 과정을 거꾸로 재생한 것과 경로 분포가 같다. 이를 보려면 두 시점의 결합밀도가 필요하다.

나중 시점 $r>t$와 위치 $\mathbf{y}$를 고정하고, 전방 전이밀도를 출발점의 함수로 본다.

$$
u(\mathbf{x},t)=p(\mathbf{x}_r=\mathbf{y}\mid\mathbf{x}_t=\mathbf{x})
$$

마르코프 성질과 전체 기댓값 법칙에서 $u(\mathbf{x}_t,t)=\mathbb{E}[u(\mathbf{x}_{t+h},t+h)\mid\mathbf{x}_t]$이다. 즉 $u(\mathbf{x}_t,t)$는 평균 증분이 0이다. $u$가 $\mathbf{x}$로 두 번, $t$로 한 번 연속 미분 가능하고 $g\nabla u(\mathbf{x}_t,t)$가 적응 과정이며 제곱적분 가능하다고 하자. [이토 공식](/posts/math-ito-calculus/)을 쓰면 $d\mathbf{w}$ 항의 평균이 0이므로 $dt$ 항도 0이어야 한다.

$$
\partial_t u+\mathbf{f}\cdot\nabla u+\tfrac12g^2\Delta u=0
$$

이제 결합밀도 $\pi(\mathbf{x},t)=p_t(\mathbf{x})\,u(\mathbf{x},t)$를 $t$로 미분한다.

$$
\begin{aligned}
\partial_t\pi
&=u\,\partial_tp_t+p_t\,\partial_tu
&&\text{(곱의 미분)}\\
&=-u\nabla\cdot(\mathbf{f}p_t)-p_t\,\mathbf{f}\cdot\nabla u\\
&\quad+\tfrac12g^2\big(u\Delta p_t-p_t\Delta u\big)
&&\text{(두 식 대입)}\\
&=-\nabla\cdot(\mathbf{f}\pi)
+\tfrac12g^2\big(u\Delta p_t-p_t\Delta u\big)
&&\text{(발산의 곱)}
\end{aligned}
$$

괄호 안은 다음처럼 정리된다.

$$
\begin{aligned}
u\Delta p_t-p_t\Delta u
&=\nabla\cdot(u\nabla p_t-p_t\nabla u)
&&\text{(교차항 상쇄)}\\
&=\nabla\cdot\big(2u\nabla p_t-\nabla(p_tu)\big)
&&\text{(곱의 미분)}\\
&=2\nabla\cdot(\pi\,\mathbf{s})-\Delta\pi
&&\text{(식 2)}
\end{aligned}
$$

두 결과를 합치면 다음 식이 된다.

$$
\partial_t\pi
=-\nabla\cdot\big((\mathbf{f}-g^2\mathbf{s})\pi\big)
-\tfrac12g^2\Delta\pi
$$

$p_r(\mathbf{y})>0$은 $\mathbf{x},t$에 대해 상수이므로 양변을 나눌 수 있고, 그러면 $\pi$는 $p(\mathbf{x}_t=\mathbf{x}\mid\mathbf{x}_r=\mathbf{y})$로 바뀐다. $\tau=T-t$로 옮기면 이 식은 식 (3)의 Fokker-Planck 방정식이다. $t\to r$일 때 두 전이밀도는 모두 $\mathbf{y}$에 집중되므로 초기 조건도 같고, 해의 유일성 가정 아래 역방향 전이밀도가 일치한다. 과거와 미래의 조건부 독립은 시간을 뒤집어도 유지되므로 역과정도 마르코프다. 따라서 $p_T$에서 출발하면 유한개 시점의 결합분포가 모두 같다.

## 잡음을 줄인 만큼 score 계수도 줄어든다

이번에는 시간을 뒤집지 않고 식 (1)의 확산항을 전부 이동항으로 바꾼다.

$$
\begin{aligned}
\partial_tp_t
&=-\nabla\cdot(\mathbf{f}p_t)
+\nabla\cdot\big(\tfrac12g^2\mathbf{s}\,p_t\big)
&&\text{(식 2)}\\
&=-\nabla\cdot\big((\mathbf{f}-\tfrac12g^2\mathbf{s})p_t\big)
&&\text{(발산을 묶음)}
\end{aligned}
$$

확산항이 없는 연속방정식이다. 이 속도장을 따르는 상미분방정식이 **확률 흐름 ODE**다.

$$
\frac{d\mathbf{x}}{dt}=\mathbf{v}(\mathbf{x},t),
\qquad
\mathbf{v}=\mathbf{f}-\tfrac12g^2\mathbf{s}
\tag{4}
$$

식 (3)의 계수 $1$은 두 몫의 합이다. $\frac12$은 원래의 확산이 만든 밀도 변화를 되돌리는 데 쓰이고, 나머지 $\frac12$은 역방향에서 새로 넣는 잡음을 상쇄하는 데 쓰인다. 잡음을 넣지 않으면 뒤의 $\frac12$이 필요 없다.

새로 넣는 잡음의 세기는 $g$와 같을 필요가 없다. 연속이고 음이 아닌 함수 $\gamma(t)$를 골라 $\tau$ 방향 SDE의 확산 계수로 쓰고, 그 드리프트 $\mathbf{b}$를 구해 보자. 맞춰야 할 밀도 변화는 $\partial_\tau q_\tau=\nabla\cdot(\mathbf{v}q_\tau)$이다.

$$
\begin{aligned}
\nabla\cdot(\mathbf{v}q_\tau)
&=\nabla\cdot(\mathbf{v}q_\tau)
-\tfrac12\gamma^2\Delta q_\tau+\tfrac12\gamma^2\Delta q_\tau
&&\text{(더하고 빼기)}\\
&=-\nabla\cdot\big((-\mathbf{v}+\tfrac12\gamma^2\mathbf{s})q_\tau\big)
+\tfrac12\gamma^2\Delta q_\tau
&&\text{(식 2)}
\end{aligned}
$$

그러므로 $\mathbf{b}=-\mathbf{v}+\frac12\gamma^2\mathbf{s}$로 잡으면 된다. $dt=-d\tau$로 되돌리면 역시간 가족이 나온다.

$$
d\mathbf{x}
=\big[\mathbf{v}-\tfrac12\gamma(t)^2\mathbf{s}\big]dt
+\gamma(t)\,d\bar{\mathbf{w}},
\qquad dt<0
\tag{5}
$$

시간을 뒤집지 않고 같은 계산을 하면 score 항의 부호만 다른 전방 가족이 된다.

$$
d\mathbf{x}
=\big[\mathbf{v}+\tfrac12\gamma(t)^2\mathbf{s}\big]dt
+\gamma(t)\,d\mathbf{w},
\qquad dt>0
\tag{6}
$$

$\gamma=0$이면 둘 다 식 (4)다. $\gamma=g$이면 식 (6)은 원래의 전방 SDE로, 식 (5)는 역시간 SDE (3)으로 돌아간다. 두 식의 score 항은 진행 방향으로 보면 모두 밀도가 높은 쪽을 향한다. $\frac12\gamma^2\mathbf{s}$와 $\gamma\,d\mathbf{w}$의 쌍은 $p_t$를 바꾸지 않는 [랑주뱅 동역학](/posts/math-langevin/)이고, 이 가족은 확률 흐름 ODE에 그 동역학을 얹은 것이다.

걸음 크기 $h>0$과 $\mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$로 $t$에서 $t-h$로 가는 Euler 계열 갱신을 쓰면 부호가 분명해진다.

| 역방향 과정 | $dt<0$일 때의 드리프트 | $\mathbf{x}_{t-h}$ |
|---|---|---|
| 역시간 SDE | $\mathbf{f}-g^2\mathbf{s}$ | $\mathbf{x}-h\mathbf{f}+hg^2\mathbf{s}+g\sqrt{h}\,\mathbf{z}$ |
| 확률 흐름 ODE | $\mathbf{f}-\frac12g^2\mathbf{s}$ | $\mathbf{x}-h\mathbf{f}+\frac12hg^2\mathbf{s}$ |
| 세기 $\gamma$인 SDE | $\mathbf{f}-\frac12(g^2+\gamma^2)\mathbf{s}$ | $\mathbf{x}-h\mathbf{f}+\frac12h(g^2+\gamma^2)\mathbf{s}+\gamma\sqrt{h}\,\mathbf{z}$ |

식 (5)가 같은 주변분포를 갖는 과정을 모두 포함하지는 않는다. $\nabla\cdot(\mathbf{r}p_t)=0$인 벡터장 $\mathbf{r}$를 드리프트에 더해도 밀도 방정식은 그대로다. 2차원 이상에서는 등방 가우시안을 원점 둘레로 회전시키는 속도장이 그런 예다.

## 가우시안 데이터에서는 경로의 차이까지 계산된다

1차원에서 $x_0\sim\mathcal{N}(m_0,V_0)$이고 드리프트가 $a(t)x$라고 하자. 그러면 $x_t\sim\mathcal{N}(m_t,V_t)$이고 다음이 성립한다. 뒤의 식은 $(x_t-m_t)^2$에 이토 공식을 쓰고 기댓값을 취한 것이다.

$$
\dot m_t=a\,m_t,
\qquad
\dot V_t=2a\,V_t+g^2,
\qquad
s(x,t)=-\frac{x-m_t}{V_t}
$$

중심을 뺀 좌표 $y=x-m_t$에서 확률 흐름 ODE를 푼다.

$$
\begin{aligned}
\dot y
&=ax+\frac{g^2}{2V_t}(x-m_t)-a\,m_t
&&\text{(식 4)}\\
&=\frac{2aV_t+g^2}{2V_t}\,y
=\frac{\dot V_t}{2V_t}\,y
&&\text{(분산식 대입)}
\end{aligned}
$$

따라서 $\frac{d}{dt}(y/\sqrt{V_t})=0$이다. ODE는 표준화한 위치를 보존한다.

$$
x_{t'}=m_{t'}+\sqrt{\frac{V_{t'}}{V_t}}\,(x_t-m_t)
\tag{7}
$$

식 (5)의 가족에서는 드리프트에 $\frac{\gamma^2}{2V_t}y$가 더 붙는다. 잡음의 조건부 평균은 0이므로 $x_T$를 고정한 평균은 이 드리프트만으로 정해진다. $T$에서 $t$로 풀면 다음과 같다.

$$
\mathbb{E}[y_t\mid y_T]
=\sqrt{\frac{V_t}{V_T}}\;
\exp\!\Big(-\int_t^T\frac{\gamma(r)^2}{2V_r}dr\Big)\,y_T
$$

양변에 $y_T$를 곱해 평균을 내면 공분산이 되고, $\sqrt{V_tV_T}$로 나누면 상관계수가 된다.

$$
\operatorname{Corr}(x_t,x_T)
=\exp\!\Big(-\int_t^T\frac{\gamma(r)^2}{2V_r}dr\Big)
\tag{8}
$$

주변분산 $V_t$는 $\gamma$와 무관하지만 두 시점의 상관은 $\gamma$에 따라 달라진다. 주변분포가 같아도 경로 분포는 다르다는 말의 구체적인 모습이다. 다차원에서도 드리프트가 $a(t)\mathbf{x}$이고 잡음이 등방이면 공분산의 고유벡터가 시간에 따라 바뀌지 않으므로, 이 계산을 고유방향마다 적용할 수 있다.

### 숫자로 따라가기

$a=0$, $g=1$, $T=3$이고 $x_0\sim\mathcal{N}(1,1)$이라 하자. 그러면 $m_t=1$, $V_t=1+t$이고 $V_0=1$, $V_3=4$이다. 잡음 세기는 상수 $\gamma=\lambda$로 둔다. 식 (8)의 적분은 $\int_0^3\frac{\lambda^2}{2(1+r)}dr=\frac{\lambda^2}{2}\log4$이므로 상관계수는 $4^{-\lambda^2/2}=2^{-\lambda^2}$이다.

$x_3=5$에서 출발하면 $y_3=4$이고, 조건부 평균은 $1+\sqrt{1/4}\cdot2^{-\lambda^2}\cdot4=1+2\cdot2^{-\lambda^2}$이다. 조건부 분산은 시각 $r$에 넣은 잡음이 0까지 오면서 $(1+r)^{-(1+\lambda^2)/2}$배로 줄어드는 것을 제곱해 더한 값이다.

$$
\int_0^3\lambda^2(1+r)^{-(1+\lambda^2)}dr
=1-4^{-\lambda^2}
$$

| $\lambda$ | $\mathbb{E}[x_0\mid x_3=5]$ | $\operatorname{Var}[x_0\mid x_3]$ | $\operatorname{Var}[x_0]$ | $\operatorname{Corr}(x_0,x_3)$ |
|---|---|---|---|---|
| 0 | $3$ | $0$ | $1$ | $1$ |
| 1 | $2$ | $3/4$ | $1$ | $1/2$ |
| 2 | $9/8$ | $255/256$ | $1$ | $1/16$ |

네 번째 열은 전체 분산의 법칙으로 확인된다. $\lambda=1$이면 평균의 분산이 $(1/4)^2\cdot4=1/4$이고 여기에 $3/4$를 더해 1이다. $\lambda=2$이면 $(1/32)^2\cdot4=1/256$에 $255/256$을 더해 1이다.

전방 과정에서는 $x_3=x_0+w_3$이므로 $\operatorname{Cov}(x_0,x_3)=\operatorname{Var}(x_0)=1$이고 상관은 $1/\sqrt{1\cdot4}=1/2$이다. 표에서 이 값과 맞는 것은 $\lambda=1$뿐이다. 경로를 잘게 나누어 증분의 제곱을 더한 제곱변동도 $\int_0^3\lambda^2dt=3\lambda^2$로 수렴하므로, $\lambda$가 다르면 경로 하나만 보아도 구분된다.

### 표본으로 확인하기

아래 코드는 정확한 $p_3$ 표본에서 출발해 역방향 과정을 작은 걸음으로 모의실험한다. 괄호 안은 유도한 값이다. 마지막 두 줄은 score 계수와 잡음을 일부러 어긋나게 짝지은 경우다.

```python
import numpy as np

rng = np.random.default_rng(0)
N, steps, T, m = 50_000, 1500, 3.0, 1.0
h = T / steps


def score(x, t):
    return -(x - m) / (1.0 + t)  # p_t = N(1, 1 + t)


def reverse(x_T, coef, lam):
    # dx = -coef * s dt + lam dw_bar  (f = 0, g = 1, t: T -> 0)
    x = x_T.copy()
    for k in range(steps):
        x = x + h * coef * score(x, T - k * h)
        if lam > 0:
            x = x + lam * np.sqrt(h) * rng.standard_normal(N)
    return x


def report(name, x0, xT, var, corr):
    r = np.corrcoef(x0, xT)[0, 1]
    print(f"{name}: var={x0.var():.4f} ({var:.4f}), "
          f"corr={r:.4f} ({corr:.4f})")


x0 = m + rng.standard_normal(N)
xT = x0 + np.sqrt(T) * rng.standard_normal(N)
report("forward", x0, xT, 1.0, 0.5)

for lam in (0.0, 1.0, 2.0):
    x = reverse(xT, (1 + lam**2) / 2, lam)
    report(f"reverse lam={lam:.0f}", x, xT, 1.0, 2.0 ** (-lam**2))

wide = 1 + np.log(4)
report("coef 1, no noise", reverse(xT, 1.0, 0.0), xT, 0.25, 1.0)
report("coef 1/2, noise 1", reverse(xT, 0.5, 1.0), xT, wide, wide**-0.5)
```

```text
forward: var=1.0028 (1.0000), corr=0.5023 (0.5000)
reverse lam=0: var=1.0011 (1.0000), corr=1.0000 (1.0000)
reverse lam=1: var=0.9935 (1.0000), corr=0.4969 (0.5000)
reverse lam=2: var=1.0010 (1.0000), corr=0.0684 (0.0625)
coef 1, no noise: var=0.2502 (0.2500), corr=1.0000 (1.0000)
coef 1/2, noise 1: var=2.3767 (2.3863), corr=0.6474 (0.6473)
```

세 $\lambda$의 분산은 표본 오차와 시간 이산화 오차 안에서 모두 1과 일치하고, 상관은 $2^{-\lambda^2}$를 따라 갈라진다. 전방 과정의 상관을 재현하는 것은 $\lambda=1$이다.

## DDIM은 노이즈 대 신호 비율 좌표의 Euler 한 걸음이다

확산 모델은 보통 SDE 계수 대신 $\mathbf{x}_t=\alpha_t\mathbf{x}_0+\sigma_t\boldsymbol{\epsilon}$의 $\alpha_t,\sigma_t$를 정한다. $\alpha_t>0$이고 두 함수가 미분 가능하다고 하고 $\mathbf{f}=a(t)\mathbf{x}$로 둔다. $\mathbf{x}_0$를 고정했을 때 평균은 $\dot\alpha_t=a\alpha_t$, 좌표별 분산은 $\frac{d}{dt}\sigma_t^2=2a\sigma_t^2+g^2$를 만족해야 한다. $\rho_t=\sigma_t/\alpha_t$로 두면 $\dot\rho_t=(\dot\sigma_t-\frac{\dot\alpha_t}{\alpha_t}\sigma_t)/\alpha_t$이므로 계수는 다음과 같다.

$$
a=\frac{\dot\alpha_t}{\alpha_t},
\qquad
g^2=2\sigma_t\Big(\dot\sigma_t-\frac{\dot\alpha_t}{\alpha_t}\sigma_t\Big)
=2\alpha_t\sigma_t\dot\rho_t
$$

$g^2\ge0$이려면 $\rho_t$가 줄어들지 않아야 한다. 이 절에서는 $\rho_t$가 순증가한다고 둔다. $\sigma_t>0$일 때 score는 노이즈의 조건부 평균 $\boldsymbol{\epsilon}^\star(\mathbf{x},t)=\mathbb{E}[\boldsymbol{\epsilon}\mid\mathbf{x}_t=\mathbf{x}]$로 쓸 수 있다. $\mathbf{s}=-\boldsymbol{\epsilon}^\star/\sigma_t$이고, 증명은 [스코어 함수와 Tweedie 공식](/posts/math-score-matching/)에 있다. 이를 식 (4)에 넣는다.

$$
\begin{aligned}
\dot{\mathbf{x}}
&=\frac{\dot\alpha_t}{\alpha_t}\mathbf{x}
+\frac{g^2}{2\sigma_t}\boldsymbol{\epsilon}^\star
=\frac{\dot\alpha_t}{\alpha_t}\mathbf{x}
+\alpha_t\dot\rho_t\,\boldsymbol{\epsilon}^\star
&&\text{(계수 대입)}\\
\frac{d}{dt}\Big(\frac{\mathbf{x}}{\alpha_t}\Big)
&=\frac{\dot{\mathbf{x}}}{\alpha_t}
-\frac{\dot\alpha_t}{\alpha_t^2}\mathbf{x}
=\dot\rho_t\,\boldsymbol{\epsilon}^\star
&&\text{(몫의 미분)}
\end{aligned}
$$

선형 드리프트가 사라지고 $d(\mathbf{x}/\alpha)=\boldsymbol{\epsilon}^\star\,d\rho$만 남는다. $t$에서 $t'<t$로 적분하면서 $\boldsymbol{\epsilon}^\star$를 출발점의 값으로 고정하면 다음을 얻는다.

$$
\frac{\mathbf{x}_{t'}}{\alpha_{t'}}
=\frac{\mathbf{x}_t}{\alpha_t}
+(\rho_{t'}-\rho_t)\,\boldsymbol{\epsilon}^\star(\mathbf{x}_t,t)
\tag{9}
$$

$\alpha_{t'}$를 곱해 $\boldsymbol{\epsilon}^\star$ 항을 나누면 익숙한 DDIM 형태가 된다.

$$
\mathbf{x}_{t'}
=\alpha_{t'}\,
\frac{\mathbf{x}_t-\sigma_t\boldsymbol{\epsilon}^\star}{\alpha_t}
+\sigma_{t'}\boldsymbol{\epsilon}^\star
$$

실제 샘플러는 $\boldsymbol{\epsilon}^\star$ 자리에 학습한 예측기를 넣는다. 갱신식의 적분은 정확하고, 근사는 한 걸음 동안 $\boldsymbol{\epsilon}^\star$를 고정한 데서만 생긴다. 같은 ODE를 $\rho^2$ 좌표로 쓰면 $d(\mathbf{x}/\alpha)=\frac{1}{2\rho}\boldsymbol{\epsilon}^\star\,d(\rho^2)$이고, 이를 Euler로 풀면 다른 갱신이 된다. [DDIM 리뷰](/posts/ddim/)의 Eq. 13과 Eq. 15의 차이가 이것이다.

앞의 숫자 예에서는 $\alpha_t=1$, $\sigma_t=\rho_t=\sqrt t$이고 $\epsilon^\star(x,t)=\sqrt t\,(x-1)/(1+t)$이다. $x_3=5$에서 정확한 ODE의 답은 식 (7)로 $x_0=3$이다.

- DDIM 한 걸음: $\epsilon^\star=\sqrt3\cdot4/4=\sqrt3$이고 $x_0=5+(0-\sqrt3)\sqrt3=2$이다.
- $t=1$을 거치는 DDIM 두 걸음: $x_1=5+(1-\sqrt3)\sqrt3=2+\sqrt3\approx3.7321$이다. 정확한 값은 $1+4\sqrt{2/4}\approx3.8284$이다. 이어서 $\epsilon^\star=(1+\sqrt3)/2\approx1.3660$이고 $x_0\approx3.7321-1.3660=2.3660$이다.
- $\rho^2=t$ 좌표의 Euler 한 걸음: 속도가 $\frac{4}{2\cdot4}=0.5$이므로 $x_0=5-3\cdot0.5=3.5$이다.

한 걸음 DDIM의 값 2는 $\mathbb{E}[x_0\mid x_3=5]$와 같다. $\sigma_{t'}=0$, $\alpha_{t'}=1$이면 갱신식에 $(\mathbf{x}_t-\sigma_t\boldsymbol{\epsilon}^\star)/\alpha_t=\mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t]$만 남기 때문이다. 걸음을 줄이면 두 방식 모두 3으로 수렴한다. 수렴 차수와 고차 방법은 [샘플링 ODE의 수치해법](/posts/math-ode-solvers/)에서 다룬다.

잡음을 넣는 DDIM도 식 (5)와 이어진다. 한 걸음의 잡음 표준편차를 $c$, $0\le c\le\sigma_{t'}$라 하면 갱신은 다음과 같다. $\hat{\mathbf{x}}_0$는 $(\mathbf{x}_t-\sigma_t\boldsymbol{\epsilon}^\star)/\alpha_t$이다.

$$
\mathbf{x}_{t'}
=\alpha_{t'}\hat{\mathbf{x}}_0
+\sqrt{\sigma_{t'}^2-c^2}\;\boldsymbol{\epsilon}^\star
+c\,\mathbf{z}
$$

$t'=t-h$, $c^2=\gamma^2h+o(h)$로 두고 제곱근을 1차까지 전개하면 $\sqrt{\sigma_{t'}^2-c^2}=\sigma_{t'}-\frac{\gamma^2h}{2\sigma_t}+o(h)$이다. $c=0$인 걸음은 ODE의 1차 근사 $\mathbf{x}_t-h\mathbf{v}+o(h)$이므로 나머지를 더한다.

$$
\begin{aligned}
\mathbf{x}_{t-h}
&=\mathbf{x}_t-h\mathbf{v}
-\frac{\gamma^2h}{2\sigma_t}\boldsymbol{\epsilon}^\star
+\gamma\sqrt h\,\mathbf{z}+o(h)
&&\text{(전개 대입)}\\
&=\mathbf{x}_t-h\big[\mathbf{v}-\tfrac12\gamma^2\mathbf{s}\big]
+\gamma\sqrt h\,\mathbf{z}+o(h)
&&\text{(score로 변환)}
\end{aligned}
$$

잡음의 $c\,\mathbf{z}$에서 생기는 오차는 표준편차 기준으로 $o(\sqrt h)$이다. 이 식은 식 (5)를 $t$에서 $t-h$로 한 걸음 옮긴 것과 같다. $\alpha_t^2+\sigma_t^2=1$인 경우 DDIM은 $c=\eta\frac{\sigma_{t'}}{\sigma_t}\sqrt{1-\alpha_t^2/\alpha_{t'}^2}$로 잡는다. 여기서 $\eta$는 학습률이 아니라 잡음 비율이다. $1-\alpha_t^2/\alpha_{t'}^2=-2h\dot\alpha_t/\alpha_t+o(h)$이고, $\sigma_t\dot\sigma_t=-\alpha_t\dot\alpha_t$를 위의 $g^2$에 넣으면 $g^2=-2\dot\alpha_t/\alpha_t$이다. 따라서 $c^2=\eta^2g^2h+o(h)$, 즉 $\gamma=\eta g$다. $\eta=0$은 확률 흐름 ODE, $\eta=1$은 역시간 SDE에 대응한다.

## 부호와 계수가 어긋나면 생기는 일

**score 계수와 잡음의 짝.** 숫자 예에서 역시간 SDE의 잡음만 지우고 계수 $1$을 남기면 $x_0-1=(x_3-1)/4$가 되어 분산이 $4/16=1/4$로 줄어든다. 반대로 계수를 $\frac12$로 두고 세기 1의 잡음을 넣으면 분산이 $1+\int_0^3\frac{dr}{1+r}=1+\log4\approx2.386$으로 커진다. 코드의 마지막 두 줄이 이 경우다.

**$dt$의 부호.** 식 (3)의 드리프트에 있는 $-g^2\mathbf{s}$는 $dt<0$과 곱해진다. 코드에서 걸음 크기를 양수로 쓰면 $+hg^2\mathbf{s}$가 되어 밀도가 높은 쪽으로 움직인다. $t=0$을 노이즈로 두는 [플로우 매칭](/posts/math-flow-matching/) 표기에서는 생성 방향이 $dt>0$이므로 식 (6)처럼 $+\frac12\gamma^2\mathbf{s}$를 쓴다.

**전방 잡음의 재사용.** $\bar{\mathbf{w}}$는 $\mathbf{x}_T$와 독립인 새 잡음이다. 전방에서 쓴 $\mathbf{w}$의 증분은 $\mathbf{x}_T$와 상관이 있다. 숫자 예에서 $\operatorname{Cov}(w_3,x_3)=3$이다. 그 증분을 거꾸로 꺼내 식 (3)의 잡음 자리에 넣으면 유도의 전제가 깨진다.

**출발 분포.** 주변분포가 같다는 결론은 정확한 score를 쓰고 $p_T$에서 출발할 때의 것이다. 숫자 예에서 score는 그대로 두고 $\mathcal{N}(1,4)$ 대신 $\mathcal{N}(1,3)$에서 출발하면 $x_0$의 분산은 $\lambda=0,1,2$에서 각각 $3/4$, $15/16$, $1023/1024$가 된다. 이 경우 출발점의 오차는 잡음을 많이 넣을수록 작게 남는다. 학습된 score의 오차와 이산화 오차가 더해지면 이 순서가 유지된다는 보장은 없다.

**상태에 의존하는 확산 계수.** $g$ 대신 행렬 $\mathbf{G}(\mathbf{x},t)$를 쓰면 이를 발산 밖으로 꺼낼 수 없다. 이때 역시간 SDE의 드리프트에는 $-\nabla\cdot(\mathbf{G}\mathbf{G}^\top)$가, ODE에는 그 절반이 추가된다.

**같은 글자, 다른 뜻.** DDIM 논문의 $\alpha_t$는 이 글의 $\alpha_t^2$이고, 그 논문의 전이 표준편차 $\sigma_t$는 이 글의 $c$다. REPA의 $w_t$는 브라운 운동이 아니라 $\gamma(t)^2$에 해당한다.

## 리뷰에서 이 식이 나오는 자리

- [Score-SDE](/posts/score-sde/): Eq. 13이 식 (4)의 확률 흐름 ODE이고, Eq. 16·17과 Eq. 35~37은 상태에 의존하는 확산 행렬까지 포함해 $\frac12$ 계수를 유도한다.
- [DDIM](/posts/ddim/): Eq. 13이 식 (9)의 갱신이고, Eq. 14는 그 연속 극한, Eq. 15는 비교 대상인 확률 흐름 ODE의 Euler 갱신이다.
- [REPA](/posts/repa/): Eq. 5가 $w_t=\gamma^2$로 쓴 식 (5)이며, 실험에서는 $w_t=\sigma_t$로 두고 Euler–Maruyama로 샘플링한다.
- [EDM](/posts/edm/): Eq. 14의 ODE에서 Eq. 4의 일반형을 얻고, Eq. 6은 $\gamma=\sqrt{2\beta(t)}\,\sigma(t)$로 놓은 식 (5)와 식 (6)을 $\pm$로 묶어 쓴다.
- [Flow Matching](/posts/flow-matching/): Eq. 39의 Fokker-Planck 방정식에서 Eq. 40의 벡터장을 얻어 확산 경로를 플로우의 한 경우로 연결한다.
- [생성 확산 모델 서베이](/posts/survey-on-generative-diffusion-models/): Eq. 12의 역시간 SDE와 Eq. 14의 확률 흐름 ODE가 각 시점의 주변분포를 공유한다는 설명에 쓰인다.

## 참고문헌

- Brian D.O. Anderson, *Reverse-time diffusion equation models*, Stochastic Processes and their Applications 1982. <https://doi.org/10.1016/0304-4149(82)90051-5>
- Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma 외, *Score-Based Generative Modeling through Stochastic Differential Equations*, arXiv 2020. <https://arxiv.org/abs/2011.13456>
- Jiaming Song, Chenlin Meng, Stefano Ermon, *Denoising Diffusion Implicit Models*, arXiv 2020. <https://arxiv.org/abs/2010.02502>
