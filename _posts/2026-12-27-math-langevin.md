---
title: "랑주뱅 동역학과 MCMC"
date: 2026-12-27 09:12:00 +0900
categories:
  - AI
  - Math
tags: [math, langevin-dynamics, mcmc, mala, score-based-model, sampling]
description: "과감쇠 랑주뱅 SDE의 정상분포를 Fokker-Planck로 확인하고, 이산화 편향과 MALA 보정, 다봉분포의 느린 혼합과 담금질을 가우시안 예로 계산한다."
permalink: /posts/math-langevin/
math: true
---

[NCSN](/posts/ncsn/)은 노이즈 수준 $\sigma_i$마다 $\tilde{\mathbf{x}}\leftarrow\tilde{\mathbf{x}}+\frac{\alpha_i}{2}\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}},\sigma_i)+\sqrt{\alpha_i}\,\mathbf{z}$를 반복해 표본을 만든다. 스코어 앞의 계수는 $\alpha_i/2$인데 잡음 앞의 계수는 $\sqrt{\alpha_i}$다. 두 계수의 관계가 어긋나면 갱신은 여전히 돌아가지만 다른 분포의 표본이 나온다.

이 글은 그 관계가 어디서 오는지 확인하고, 스텝을 유한하게 잡을 때 생기는 편향을 가우시안에서 정확히 계산한다. 이어서 편향을 없애는 채택·기각 단계와, 봉우리가 여러 개일 때 사슬이 느려지는 정도를 유도한다. 여기서 $t$는 랑주뱅 동역학을 돌리는 시간이고 확산 모델의 노이즈 시간이 아니다. $\mathbf{x}_k$의 첨자도 반복 횟수를 뜻한다.

## 플럭스가 0이 되는 분포

목표 밀도를 다음과 같이 쓴다.

$$
p_*(\mathbf{x})=\frac{e^{-U(\mathbf{x})}}{Z},
\qquad
Z=\int_{\mathbb{R}^d}e^{-U(\mathbf{x})}\,d\mathbf{x}<\infty
$$

$U$는 두 번 연속 미분 가능하다고 둔다. $p_*$는 모든 점에서 양수이므로 로그를 취할 수 있고, $Z$는 $\mathbf{x}$와 무관하므로 스코어에서 사라진다.

$$
\mathbf{s}(\mathbf{x})
=\nabla\log p_*(\mathbf{x})
=-\nabla U(\mathbf{x})
$$

**과감쇠 랑주뱅 SDE**(overdamped Langevin SDE)는 이 스코어를 드리프트로 쓰는 방정식이다.

$$
d\mathbf{x}=\mathbf{s}(\mathbf{x})\,dt+\sqrt{2}\,d\mathbf{w}
\tag{1}
$$

$\nabla U$가 립시츠 연속이면 해가 유일하게 존재하고 유한 시간에 발산하지 않는다. 아래 계산은 이 조건과 함께, 밀도 $p_t$가 양수이고 충분히 매끄러우며 $p_t$와 그 플럭스가 무한대에서 0으로 간다고 가정한다.

[Fokker-Planck 방정식](/posts/math-fokker-planck/)에 따르면 $d\mathbf{x}=\mathbf{f}\,dt+g\,d\mathbf{w}$의 밀도는 $\partial_t p_t=-\nabla\cdot(\mathbf{f}p_t)+\frac{g^2}{2}\Delta p_t$를 만족한다. $\mathbf{f}=\mathbf{s}$, $g=\sqrt2$를 넣는다.

$$
\begin{aligned}
\partial_t p_t
&=-\nabla\cdot(p_t\,\mathbf{s})+\Delta p_t
&&(g^2/2=1)\\
&=-\nabla\cdot\left(p_t\,\mathbf{s}-\nabla p_t\right)
&&(\Delta=\nabla\cdot\nabla)\\
&=\nabla\cdot\left(p_t\nabla\log\frac{p_t}{p_*}\right)
&&(\nabla p=p\nabla\log p)
\end{aligned}
\tag{2}
$$

둘째 줄의 괄호가 확률 플럭스다. $p_t=p_*$를 넣으면 $p_*\nabla\log p_*-\nabla p_*=\mathbf{0}$이므로 우변은 0이고, $p_*$는 정상분포다. 플럭스의 발산만 0인 것이 아니라 플럭스 자체가 모든 점에서 0이다. 드리프트가 안쪽으로 옮기는 질량과 확산이 바깥으로 퍼뜨리는 질량이 점마다 상쇄된다.

### 계수가 어긋나면 온도가 바뀐다

상수 $\kappa>0$, $g>0$에 대해 $d\mathbf{x}=\kappa\,\mathbf{s}\,dt+g\,d\mathbf{w}$를 생각한다. 플럭스가 0인 양의 밀도 $p$를 찾는다.

$$
\begin{aligned}
\mathbf{0}
&=\kappa\,p\,\mathbf{s}-\frac{g^2}{2}\nabla p
&&\text{(플럭스 0)}\\
\nabla\log p
&=\frac{2\kappa}{g^2}\,\nabla\log p_*
&&(p\text{로 나눔})\\
p
&\propto p_*^{\,\beta},
\qquad \beta=\frac{2\kappa}{g^2}
&&\text{(적분)}
\end{aligned}
\tag{3}
$$

$p_*^{\,\beta}$가 적분 가능할 때 이것이 정상분포다. $\beta=1$이 되려면 $g^2=2\kappa$여야 한다. NCSN의 계수는 $\kappa=1/2$, $g=1$에 해당하므로 이 조건을 만족한다.

### KL 발산의 감소와 수렴 조건

$p_*$가 정상분포라는 사실만으로는 다른 초기 분포가 그쪽으로 간다는 결론이 나오지 않는다. 먼저 [KL 발산](/posts/math-kl-divergence/)의 시간 미분을 구한다. 초기 분포의 KL 발산이 유한하고, 미분과 적분을 바꿀 수 있으며, 경계항이 0이라고 가정한다.

$$
\begin{aligned}
\frac{d}{dt}D_{\mathrm{KL}}(p_t\,\Vert\,p_*)
&=\int \partial_t p_t\,\log\frac{p_t}{p_*}\,d\mathbf{x}
+\int\partial_t p_t\,d\mathbf{x}
&&\text{(곱의 미분)}\\
&=\int \nabla\cdot\left(p_t\nabla\log\frac{p_t}{p_*}\right)
\log\frac{p_t}{p_*}\,d\mathbf{x}
&&\text{(질량 보존, 식 2)}\\
&=-\int p_t\left\lVert\nabla\log\frac{p_t}{p_*}\right\rVert^2
d\mathbf{x}\le 0
&&\text{(부분적분)}
\end{aligned}
\tag{4}
$$

우변이 0이면 $\log(p_t/p_*)$의 기울기가 모든 곳에서 0이다. 두 밀도의 적분이 모두 1이므로 이때 $p_t=p_*$다. KL 발산은 $p_*$에 도달하기 전까지 계속 줄어든다.

줄어든다는 사실만으로 극한이 0이라고 할 수는 없다. 식 (4)의 우변이 KL 발산에 비해 지나치게 작아지지 않는다는 조건이 더 필요하다. 어떤 $\nu>0$이 있어 모든 매끄러운 밀도 $p$에 대해 다음 로그 소볼레프 부등식(log-Sobolev inequality)이 성립한다고 하자.

$$
D_{\mathrm{KL}}(p\,\Vert\,p_*)
\le\frac{1}{2\nu}\int p\left\lVert\nabla\log\frac{p}{p_*}\right\rVert^2
d\mathbf{x}
$$

이를 식 (4)에 넣으면 $\frac{d}{dt}D_{\mathrm{KL}}\le-2\nu D_{\mathrm{KL}}$이다. 그러면 $e^{2\nu t}D_{\mathrm{KL}}(p_t\,\Vert\,p_*)$의 미분이 0 이하이므로 KL 발산은 지수적으로 0에 수렴한다.

$$
D_{\mathrm{KL}}(p_t\,\Vert\,p_*)
\le e^{-2\nu t}\,D_{\mathrm{KL}}(p_0\,\Vert\,p_*)
$$

모든 점에서 $\nabla^2U\succeq\nu\mathbf{I}$이면 이 부등식이 성립한다는 것이 알려져 있고, 여기서는 증명 없이 쓴다. $\mathcal{N}(\boldsymbol{\mu},\sigma^2\mathbf{I})$라면 $\nu=1/\sigma^2$이다. 봉우리가 멀리 떨어진 분포에서는 부등식이 성립하더라도 $\nu$가 매우 작아, 식 (4)의 우변이 0에 가까운 채로 오래 머물 수 있다.

## 유한한 스텝이 남기는 분산

컴퓨터에서는 식 (1)을 스텝 $h>0$으로 끊는다. 드리프트를 구간 시작점의 값으로 고정하고, 브라운 운동의 증분이 $\mathcal{N}(\mathbf{0},h\mathbf{I})$라는 사실을 쓰면 다음 갱신을 얻는다.

$$
\mathbf{x}_{k+1}
=\mathbf{x}_k+h\,\mathbf{s}(\mathbf{x}_k)
+\sqrt{2h}\,\boldsymbol{\epsilon}_k,
\qquad
\boldsymbol{\epsilon}_k\sim\mathcal{N}(\mathbf{0},\mathbf{I})
\tag{5}
$$

이것이 비보정 랑주뱅 알고리즘(unadjusted Langevin algorithm, ULA)이다. $\boldsymbol{\epsilon}_k$는 서로 독립이고 $\mathbf{x}_k$와도 독립이다.

목표가 1차원 가우시안 $\mathcal{N}(\mu,\sigma^2)$이면 정상분포를 정확히 계산할 수 있다. 스코어는 $-(x-\mu)/\sigma^2$이다. 상대 스텝 $a=h/\sigma^2$와 수축률 $r=1-a$를 두면 식 (5)는 선형이다.

$$
x_{k+1}-\mu=r\,(x_k-\mu)+\sqrt{2h}\,\epsilon_k
$$

평균 $m_k$와 분산 $v_k$는 다음 점화식을 따른다. 분산에서는 $x_k$와 $\epsilon_k$의 독립성을 썼다.

$$
m_{k+1}-\mu=r\,(m_k-\mu),
\qquad
v_{k+1}=r^2v_k+2h
\tag{6}
$$

$\lvert r\rvert<1$, 곧 $0<h<2\sigma^2$이면 분산의 고정점 $v_h$가 존재한다.

$$
\begin{aligned}
v_h
&=\frac{2h}{1-r^2}
&&(v=r^2v+2h)\\
&=\frac{2h}{a(2-a)}
&&(1-r^2=a(2-a))\\
&=\frac{2\sigma^2}{2-a}
&&(h=a\sigma^2)\\
&=\frac{\sigma^2}{1-h/(2\sigma^2)}
&&\text{(2로 나눔)}
\end{aligned}
\tag{7}
$$

식 (6)에서 고정점 식을 빼면 $v_{k+1}-v_h=r^2(v_k-v_h)$이고, 이를 반복하면 $v_k-v_h=r^{2k}(v_0-v_h)$다. 초기값의 영향은 기하급수로 사라지지만 사슬은 $\sigma^2$가 아니라 $v_h$로 간다. 평균에는 편향이 없고, 분산은 상대적으로 $a/(2-a)\approx a/2$만큼 크다.

$h=2\sigma^2$이면 $r=-1$이라 분산이 매번 $2h$씩 늘고, $h>2\sigma^2$이면 기하급수로 발산한다. 안정한 범위 안에서는 편향과 속도가 맞바뀐다. 작은 $a$에서 평균의 초기 오차를 $\delta$배로 줄이는 데 약 $a^{-1}\log(1/\delta)$번이 필요하다. 편향을 10분의 1로 줄이려고 $a$를 10분의 1로 잡으면 반복 횟수는 약 10배가 된다.

### 방향마다 폭이 다를 때

목표가 $\mathcal{N}(\boldsymbol{\mu},\boldsymbol{\Sigma})$이고 $\boldsymbol{\Sigma}$가 양의 정부호이면 고윳값 분해 $\boldsymbol{\Sigma}=\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$을 쓴다. $\mathbf{y}=\mathbf{Q}^\top(\mathbf{x}-\boldsymbol{\mu})$로 좌표를 돌리면 드리프트는 $-\boldsymbol{\Lambda}^{-1}\mathbf{y}$가 되고, 직교행렬을 곱한 잡음 $\mathbf{Q}^\top\boldsymbol{\epsilon}$은 여전히 $\mathcal{N}(\mathbf{0},\mathbf{I})$다. 좌표가 분리되므로 식 (7)을 좌표마다 적용할 수 있다.

$$
v_{h,i}=\frac{\lambda_i}{1-h/(2\lambda_i)},
\qquad
0<h<2\lambda_{\min}
\tag{8}
$$

스텝의 상한은 가장 좁은 방향이 정한다. 반면 가장 넓은 방향의 수축률은 $1-h/\lambda_{\max}$다. $h$를 $\lambda_{\min}$ 정도로 잡으면 필요한 반복 횟수는 조건수 $\lambda_{\max}/\lambda_{\min}$에 비례한다.

가우시안이 아닌 목표에는 식 (7)을 그대로 쓸 수 없다. Durmus와 Moulines는 일정한 스텝과 줄어드는 스텝 각각에 대해 ULA와 목표분포 사이의 총변동 거리 상한을 유한 반복에서 제시한다. 꼬리가 가벼우면 안정성부터 문제가 된다. $U(x)=x^4/4$이면 드리프트 이동 뒤의 크기가 $\lvert x\rvert\,\lvert 1-hx^2\rvert$이므로, $hx^2>2$인 곳에서는 한 번 움직일 때마다 원점에서 더 멀어진다. 이 $U$의 기울기는 립시츠 연속이 아니다. Roberts와 Tweedie는 연속시간 과정이 지수적으로 수렴해도 이산화한 사슬은 그렇지 않을 수 있음을 보였다.

### 스텝 0.5로 네 번 움직이기

목표를 $\mathcal{N}(0,1)$, 스텝을 $h=0.5$, 시작점을 $x_0=3$으로 고정한다. $a=0.5$, $r=0.5$, $r^2=0.25$, $2h=1$이다. 식 (6)은 $m_{k+1}=0.5\,m_k$, $v_{k+1}=0.25\,v_k+1$이 된다.

| $k$ | $m_k$ | $v_k$ 계산 | $v_k$ |
|---|---|---|---|
| 0 | 3 | 시작점이 상수 | 0 |
| 1 | 1.5 | $0.25\times0+1$ | 1 |
| 2 | 0.75 | $0.25\times1+1$ | 1.25 |
| 3 | 0.375 | $0.25\times1.25+1$ | 1.3125 |
| 4 | 0.1875 | $0.25\times1.3125+1$ | 1.328125 |

극한은 $v_h=1/(1-0.25)=4/3$이다. 네 번 만에 거의 도달하지만 목표 분산 1보다 3분의 1이 크다. 반복을 늘려도 이 차이는 줄지 않는다.

## 상세균형으로 편향을 없애는 MALA

편향을 없애려면 유한한 스텝의 전이 자체가 $p_*$를 보존해야 한다. 전이 밀도 $K(\mathbf{x},\mathbf{y})$가 다음을 만족하면 **상세균형**(detailed balance)이 성립한다고 한다.

$$
p_*(\mathbf{x})K(\mathbf{x},\mathbf{y})
=p_*(\mathbf{y})K(\mathbf{y},\mathbf{x})
\tag{9}
$$

$\mathbf{x}$에서 $\mathbf{y}$로 가는 질량과 되돌아오는 질량이 모든 쌍에서 같다는 뜻이다.

제안 밀도 $q(\mathbf{y}\mid\mathbf{x})>0$에서 후보 $\mathbf{y}$를 뽑고 확률 $A(\mathbf{x},\mathbf{y})$로 채택한다. 기각하면 $\mathbf{x}$에 머문다. Metropolis–Hastings의 채택 확률은 다음과 같다.

$$
A(\mathbf{x},\mathbf{y})=\min(1,\Lambda(\mathbf{x},\mathbf{y})),
\qquad
\Lambda(\mathbf{x},\mathbf{y})
=\frac{p_*(\mathbf{y})\,q(\mathbf{x}\mid\mathbf{y})}
{p_*(\mathbf{x})\,q(\mathbf{y}\mid\mathbf{x})}
\tag{10}
$$

분모는 $p_*>0$, $q>0$이므로 0이 아니다. 채택되어 움직이는 질량을 계산하면 대칭인 식이 나온다.

$$
\begin{aligned}
&p_*(\mathbf{x})\,q(\mathbf{y}\mid\mathbf{x})\,A(\mathbf{x},\mathbf{y})\\
&\quad=\min\left(
p_*(\mathbf{x})q(\mathbf{y}\mid\mathbf{x}),\;
p_*(\mathbf{y})q(\mathbf{x}\mid\mathbf{y})
\right)
\end{aligned}
\tag{11}
$$

우변은 $\mathbf{x}$와 $\mathbf{y}$를 바꿔도 같으므로 움직이는 부분은 상세균형을 만족한다. 머무는 부분까지 합쳐 $p_*$가 보존되는지 확인한다. 기각 확률을 $R(\mathbf{x})=1-\int q(\mathbf{y}\mid\mathbf{x})A(\mathbf{x},\mathbf{y})\,d\mathbf{y}$라 하면, $p_*$에서 출발해 한 번 움직인 뒤 집합 $B$에 있을 확률은 다음과 같다.

$$
\begin{aligned}
&\int_B\!\int p_*(\mathbf{x})q(\mathbf{y}\mid\mathbf{x})
A(\mathbf{x},\mathbf{y})\,d\mathbf{x}\,d\mathbf{y}
+\int_B p_*(\mathbf{x})R(\mathbf{x})\,d\mathbf{x}\\
&=\int_B p_*(\mathbf{y})\!\int q(\mathbf{x}\mid\mathbf{y})
A(\mathbf{y},\mathbf{x})\,d\mathbf{x}\,d\mathbf{y}
+\int_B p_*(\mathbf{x})R(\mathbf{x})\,d\mathbf{x}\\
&=\int_B p_*(\mathbf{y})\,(1-R(\mathbf{y}))\,d\mathbf{y}
+\int_B p_*(\mathbf{x})R(\mathbf{x})\,d\mathbf{x}\\
&=\int_B p_*(\mathbf{x})\,d\mathbf{x}
\end{aligned}
$$

둘째 줄은 식 (11)의 대칭성을, 셋째 줄은 $R$의 정의를 썼다. $B$가 임의의 가측집합이므로 $p_*$는 불변분포다.

Metropolis 보정 랑주뱅 알고리즘(Metropolis-adjusted Langevin algorithm, MALA)은 ULA의 한 스텝을 제안으로 쓴다. 제안은 $q(\mathbf{y}\mid\mathbf{x})=\mathcal{N}(\mathbf{y};\mathbf{x}+h\mathbf{s}(\mathbf{x}),2h\mathbf{I})$이고, 정규화 상수는 두 방향이 같아 약분된다.

$$
\begin{aligned}
\log\Lambda(\mathbf{x},\mathbf{y})
&=U(\mathbf{x})-U(\mathbf{y})\\
&\quad-\frac{\lVert\mathbf{x}-\mathbf{y}-h\mathbf{s}(\mathbf{y})\rVert^2}{4h}
+\frac{\lVert\mathbf{y}-\mathbf{x}-h\mathbf{s}(\mathbf{x})\rVert^2}{4h}
\end{aligned}
\tag{12}
$$

$Z$는 필요 없지만 $U$의 차이는 필요하다. 스코어만 출력하는 모델에서는 이 값을 바로 얻을 수 없다.

상세균형이 보장하는 것은 불변성이다. 아무 초기 분포에서나 $p_*$로 수렴하려면 사슬이 모든 영역에 도달할 수 있고 주기에 갇히지 않아야 한다. $p_*$가 연속이고 모든 점에서 양수이면 가우시안 제안을 쓰는 MALA는 이 조건을 만족한다. 수렴이 기하급수인지는 꼬리의 모양에 달린 별개의 문제다.

### 가우시안에서 무엇이 기각되는가

목표가 $\mathcal{N}(0,\sigma^2)$이면 제안 평균은 $rx$다. 제안 항의 차이를 먼저 계산한다. 교차항 $-2rxy$는 양쪽에서 같아 사라진다.

$$
(x-ry)^2-(y-rx)^2=(1-r^2)(x^2-y^2)
$$

이를 식 (12)에 넣고 $1-r^2=\frac{h}{\sigma^2}\left(2-\frac{h}{\sigma^2}\right)$를 쓴다.

$$
\begin{aligned}
\log\Lambda
&=-\frac{y^2-x^2}{2\sigma^2}+\frac{(1-r^2)(y^2-x^2)}{4h}
&&\text{(대입)}\\
&=(y^2-x^2)\left[-\frac{1}{2\sigma^2}+\frac{1}{2\sigma^2}
-\frac{h}{4\sigma^4}\right]
&&\text{(괄호 전개)}\\
&=-\frac{h}{4\sigma^4}\,(y^2-x^2)
\end{aligned}
\tag{13}
$$

안쪽으로 가는 제안($y^2\le x^2$)은 모두 채택되고, 바깥으로 가는 제안만 일부 기각된다. ULA가 분산을 키우는 만큼을 이 기각이 깎아 낸다. $h\to0$이면 $\Lambda\to1$이라 기각이 사라진다.

숫자로 확인한다. $\sigma=1$, $h=0.5$에서 $x=0$, $y=2$라 하자.

- 밀도비의 로그: $-(4-0)/2=-2$
- 앞 방향 제안: 평균 $0.5\times0=0$, 지수 $-(2-0)^2/2=-2$
- 되돌아오는 제안: 평균 $0.5\times2=1$, 지수 $-(0-1)^2/2=-0.5$
- $\log\Lambda=-2+(-0.5)-(-2)=-0.5$

채택 확률은 $e^{-0.5}\approx0.607$이고, 식 (13)의 $-\frac{0.5}{4}\times4=-0.5$와 같다. 반대 방향 $2\to0$은 $\log\Lambda=0.5>0$이라 항상 채택된다. 공통 상수를 빼고 질량의 지수를 비교하면 $0\to2$는 $0-2-0.5=-2.5$, $2\to0$은 $-2-0.5+0=-2.5$로 같다.

## 봉우리 사이를 건너는 시간

MALA는 스텝에서 생긴 편향을 없앤다. 봉우리 사이를 오가는 속도는 다른 문제이고, 연속시간의 식 (1)에서도 느릴 수 있다.

가중치가 같고 평균이 $\pm c$($c>0$), 분산이 $\tau^2$인 1차원 가우시안 혼합을 본다.

$$
\begin{aligned}
p_*(x)
&=\tfrac12\mathcal{N}(x;c,\tau^2)+\tfrac12\mathcal{N}(x;-c,\tau^2)\\
&=\frac{e^{-(x^2+c^2)/(2\tau^2)}}{\sqrt{2\pi\tau^2}}
\cosh\frac{cx}{\tau^2}
\end{aligned}
$$

둘째 줄은 두 제곱을 전개해 공통 인자를 묶고 $\frac12(e^u+e^{-u})=\cosh u$를 쓴 것이다. 상수를 버리면 퍼텐셜은 다음과 같다.

$$
U(x)=\frac{x^2}{2\tau^2}-\log\cosh\frac{cx}{\tau^2},
\qquad
\rho=\frac{c^2}{\tau^2}
$$

두 번 미분하면 $U''(x)=\frac{1}{\tau^2}\left(1-\rho\,\mathrm{sech}^2\frac{cx}{\tau^2}\right)$이다. $\rho\le1$이면 $U''\ge0$이라 봉우리가 하나이고, $\rho>1$이면 $x=0$이 $U$의 극대점, 곧 장벽이 된다. 장벽 높이는 $U(0)-U(c)=\log\cosh\rho-\rho/2$다.

### 평균 도달 시간

$x<c$에서 출발해 처음 $c$에 닿는 시각을 $H$라 하고 $M(x)=\mathbb{E}[H]$를 구한다. 다음 경계값 문제의 해를 $M$이라 두고, 그것이 평균 도달 시간임을 확인한다.

$$
M''(x)-U'(x)M'(x)=-1,
\qquad
M(c)=0
\tag{14}
$$

[이토 공식](/posts/math-ito-calculus/)을 $M(x_t)$에 적용하면 $dt$ 항이 식 (14)의 좌변이 된다.

$$
dM(x_t)
=\left(M''-U'M'\right)dt+\sqrt2\,M'(x_t)\,dw_t
=-dt+\sqrt2\,M'(x_t)\,dw_t
$$

피적분함수 $M'(x_t)$는 $x_t$의 연속함수라 가측이고 적응되어 있다. 아래에서 구할 $M'$은 $(-\infty,c]$에서 유계이므로 제곱적분 가능하고, 확률적분의 기댓값은 0이다. $H_n=\min(H,n)$까지 적분한 뒤 기댓값을 취한다.

$$
\begin{aligned}
M(x_{H_n})
&=M(x)-H_n+\sqrt2\int_0^{H_n}M'(x_t)\,dw_t\\
\mathbb{E}[M(x_{H_n})]
&=M(x)-\mathbb{E}[H_n]
\end{aligned}
$$

아래에서 구할 $M$은 음이 아니므로 $\mathbb{E}[H_n]\le M(x)$이고, 단조수렴 정리로 $\mathbb{E}[H]\le M(x)<\infty$다. 따라서 $H$는 확률 1로 유한하고, $n\to\infty$에서 $M(x_{H_n})\to M(c)=0$이다.

이 극한을 기댓값에도 적용하려면 $M(x_{H_n})$이 균등적분 가능해야 한다. $\lvert M'\rvert\le K$라 하면 이토 등거리성에 따라 첫 줄의 $\sqrt2$를 포함한 확률적분 항은 제곱의 기댓값이 $n$과 무관하게 $2K^2\,\mathbb{E}[H]$ 이하다. $H_n$은 적분 가능한 $H$ 이하다. 두 항이 모두 균등적분 가능하므로 $M(x_{H_n})$도 그렇다. 둘째 줄의 좌변은 0으로 가고 $M(x)=\mathbb{E}[H]$를 얻는다.

이제 식 (14)를 푼다. 왼쪽 끝에서 $e^{-U}M'\to0$이라는 조건을 쓴다.

$$
\begin{aligned}
\left(e^{-U}M'\right)'
&=-e^{-U}
&&(e^{-U}\text{ 곱함})\\
M'(y)
&=-e^{U(y)}\int_{-\infty}^{y}e^{-U(z)}\,dz
&&\text{(적분)}\\
M(x)
&=\int_x^c e^{U(y)}\int_{-\infty}^{y}e^{-U(z)}\,dz\,dy
&&(M(c)=0)
\end{aligned}
\tag{15}
$$

셋째 줄의 피적분함수가 양수이므로 $x\le c$에서 $M\ge0$이다. $y\to-\infty$이면 $U'(y)\to-\infty$이고, 로피탈 정리로 $M'(y)$의 극한은 $1/U'(y)$의 극한과 같은 0이다. $M'$은 연속이므로 $(-\infty,c]$에서 유계다. 앞에서 쓴 두 성질이 모두 성립한다.

출발점을 반대쪽 봉우리 $x=-c$로 잡으면 $U$가 우함수라는 점을 쓸 수 있다. 안쪽 적분을 $\int_{-\infty}^0+\int_0^y$로 나누면 둘째 조각은 $y$의 기함수다. 여기에 우함수 $e^{U(y)}$를 곱해 $[-c,c]$에서 적분하면 0이 된다. 따라서 이중적분이 두 적분의 곱으로 갈라진다.

$$
M(-c)
=\left(\int_{-\infty}^{0}e^{-U(z)}\,dz\right)
\left(\int_{-c}^{c}e^{U(y)}\,dy\right)
$$

첫 인자는 전체 적분의 절반이다. 가우시안의 적률생성함수 $\mathbb{E}[e^{\lambda z}]=e^{\lambda^2\tau^2/2}$에 $\lambda=\pm c/\tau^2$를 넣으면 $\frac12\sqrt{2\pi}\,\tau\,e^{\rho/2}$다. 둘째 인자는 $u=cy/\tau^2$로 치환한다.

$$
\int_{-c}^{c}e^{U(y)}\,dy
=\frac{\tau^2}{c}\,I(\rho),
\qquad
I(\rho)=\int_{-\rho}^{\rho}\frac{e^{u^2/(2\rho)}}{\cosh u}\,du
$$

둘을 곱하고 $\tau/c=1/\sqrt\rho$를 쓰면 정확한 식을 얻는다.

$$
\frac{M(-c)}{\tau^2}
=\sqrt{\frac{\pi}{2}}\;\frac{e^{\rho/2}}{\sqrt{\rho}}\;I(\rho)
\tag{16}
$$

$\lvert u\rvert\le\rho$에서 피적분함수는 $2e^{-\lvert u\rvert/2}$ 이하다. 지배수렴 정리로 $\rho\to\infty$일 때 $I(\rho)\to\int_{-\infty}^{\infty}du/\cosh u=\pi$다. 큰 $\rho$에서는 $M(-c)\approx3.94\,\tau^2e^{\rho/2}/\sqrt\rho$로 읽을 수 있다. $e^{u^2/(2\rho)}$를 한 차수 더 전개하고 $\int u^2/\cosh u\,du=\pi^3/4$를 쓰면 다음 항의 상대 크기는 $\pi^2/(8\rho)$다.

건너는 시간은 봉우리 간격의 제곱에 대해 지수적으로 늘어난다. NCSN 부록의 혼합은 평균이 $(-5,-5)$와 $(5,5)$, 공분산이 $\mathbf{I}$다. 두 평균을 잇는 축과 수직인 좌표는 독립인 가우시안으로 분리되므로 축 방향만 보면 된다. $c=\sqrt{50}$, $\rho=50$이고, 가중치가 같다고 놓으면 건너는 시간은 약 $4.0\times10^{10}$이다.

### 스코어는 먼 봉우리의 비중을 거의 모른다

가중치가 $w_i$이고 공분산이 $\tau^2\mathbf{I}$로 같은 혼합의 스코어는 책임도 $\gamma_i(\mathbf{x})$의 가중평균이다.

$$
\nabla\log p_*(\mathbf{x})
=\sum_i\gamma_i(\mathbf{x})\,
\frac{\boldsymbol{\mu}_i-\mathbf{x}}{\tau^2},
\qquad
\gamma_i(\mathbf{x})
=\frac{w_i\mathcal{N}(\mathbf{x};\boldsymbol{\mu}_i,\tau^2\mathbf{I})}
{\sum_j w_j\mathcal{N}(\mathbf{x};\boldsymbol{\mu}_j,\tau^2\mathbf{I})}
$$

NCSN의 $1:4$ 혼합에서 $\mathbf{x}=(5,5)$에 서면 두 책임도의 비는 $\frac14e^{-200/2}=\frac14e^{-100}\approx9\times10^{-45}$이다. 가중치를 $1:1$로 바꿔도 이 자리의 스코어는 사실상 같다. 사슬이 봉우리 사이를 여러 번 오가기 전에는 표본의 비율이 $1:4$가 아니라 초기 위치에 따라 정해진다.

## 노이즈로 장벽을 낮추는 담금질

식 (16)의 지수에는 $\rho=c^2/\tau^2$만 들어 있다. $\tau^2$를 키우면 장벽이 낮아진다. 데이터에 $\sigma\boldsymbol{\epsilon}$을 더하면 [독립인 가우시안의 합](/posts/math-gaussian/)에서 각 성분의 분산만 $\tau_0^2+\sigma^2$로 바뀐다.

$$
p_\sigma(\mathbf{x})
=\sum_i w_i\,
\mathcal{N}\left(\mathbf{x};\boldsymbol{\mu}_i,
(\tau_0^2+\sigma^2)\mathbf{I}\right)
\tag{17}
$$

성분의 가중치 $w_i$는 그대로다. $c=5$, $\tau_0=1$, 상대 스텝 $a=h/\tau^2=0.1$일 때 식 (16)에서 $I(\rho)$를 $\pi$로 바꾼 값은 다음과 같다. 반복 횟수는 시간을 $h$로 나눈 어림값이다.

| $\sigma$ | $\tau^2$ | $\rho$ | 장벽 높이 | $M(-c)/\tau^2$ | 반복 횟수 |
|---|---|---|---|---|---|
| 0 | 1 | 25 | 11.81 | $2.11\times10^5$ | $2.1\times10^6$ |
| 1 | 2 | 12.5 | 5.56 | 577 | $5.8\times10^3$ |
| 2 | 5 | 5 | 1.81 | 21.5 | $2.1\times10^2$ |

마지막 행은 $\rho$가 작아 $\pi^2/(8\rho)\approx25\%$ 정도의 보정이 더 붙는다. 가중치가 같은 이 예에서는 $\sigma^2\ge c^2-\tau_0^2=24$이면 봉우리가 하나로 합쳐진다.

담금질 랑주뱅(annealed Langevin dynamics)은 큰 $\sigma$에서 시작해 한 수준의 마지막 상태를 다음 수준의 초기값으로 넘긴다. 장벽이 낮은 수준에서 봉우리별 질량이 정해지고, 장벽이 높아진 뒤에는 봉우리 안의 모양만 다듬는다. 수준마다 필요한 스코어 $\nabla\log p_\sigma$는 [디노이징 스코어 매칭](/posts/math-score-matching/)으로 학습할 수 있다.

수준별 스텝은 식 (7)에서 정해진다. 편향과 수축률은 $h$가 아니라 $a=h/\sigma^2$에 의존한다. 성분의 폭이 $\sigma_i$ 정도라면 $h_i\propto\sigma_i^2$로 잡아야 모든 수준에서 $a$가 같아진다.

수준마다 $T$번만 움직이면 두 가지 오차가 남는다. 이전 수준의 분산 $\sigma_{i-1}^2$에서 출발한 가우시안이라면 식 (6)을 풀어 다음을 얻는다.

$$
\frac{v_T}{\sigma_i^2}
=(1-a)^{2T}\left(\frac{\sigma_{i-1}^2}{\sigma_i^2}-\frac{2}{2-a}\right)
+\frac{2}{2-a}
\tag{18}
$$

첫 항은 덜 잊힌 초기값이고 둘째 항은 이산화 편향이다. 수준마다 MALA를 쓰면 이산화 편향은 없앨 수 있지만, 유한한 $T$에서 남는 첫 번째 종류의 오차는 그대로다.

### 온도를 올리는 방법과의 차이

장벽은 식 (3)처럼 $p_*^{\,\beta}$, $\beta<1$을 표본화해도 낮아진다. 이 방법은 봉우리의 비중을 바꾼다. 봉우리가 충분히 떨어져 있고 공분산이 같으면 $i$번째 봉우리의 질량은 $\int(w_i\mathcal{N}_i)^\beta d\mathbf{x}\propto w_i^{\beta}$다. $\beta=1/2$이면 $1:4$가 $1:2$가 된다. 노이즈를 더하는 식 (17)에서는 성분 가중치가 $1:4$로 남는다.

## 표본으로 비교하기

아래 코드는 두 부분으로 되어 있다. 앞부분은 $\mathcal{N}(0,1)$에서 $h=0.5$로 ULA와 MALA를 돌려 표본 분산을 식 (7)과 비교한다. 뒷부분은 평균 $\pm5$, 오른쪽 가중치 0.8인 혼합에서 노이즈가 없는 고정 사슬과 담금질 사슬을 같은 초기값, 같은 반복 횟수로 비교한다. 스텝은 성분의 분산 $1+\sigma^2$에 비례하게 잡았다.

```python
import numpy as np

rng = np.random.default_rng(0)

# 1) 목표 N(0, 1): ULA와 MALA의 정상 분산
h, n, steps = 0.5, 100_000, 200
r = 1 - h
ula = np.full(n, 3.0)
mala = np.full(n, 3.0)
accept = 0.0
for _ in range(steps):
    after_drift = r * ula
    ula = after_drift + np.sqrt(2 * h) * rng.standard_normal(n)
    y = r * mala + np.sqrt(2 * h) * rng.standard_normal(n)
    log_forward = -((y - r * mala) ** 2) / (4 * h)
    log_backward = -((mala - r * y) ** 2) / (4 * h)
    log_ratio = (mala**2 - y**2) / 2 + log_backward - log_forward
    take = np.log(1 - rng.random(n)) < log_ratio
    mala = np.where(take, y, mala)
    accept += take.mean() / steps

# 2) 평균 ±c, 오른쪽 가중치 w인 혼합: 고정 사슬과 담금질 사슬
c, w, a, per_level = 5.0, 0.8, 0.1, 100
start = 10.0 * rng.standard_normal(20_000)

def mixture_score(x, var):
    u = c * x / var + 0.5 * np.log(w / (1 - w))
    return (c * np.tanh(u) - x) / var

def right_mass(levels):
    x = start.copy()
    for sigma in levels:
        var = 1.0 + sigma**2
        step = a * var
        for _ in range(per_level):
            noise = rng.standard_normal(x.size)
            x = x + step * mixture_score(x, var) + np.sqrt(2 * step) * noise
    return np.mean(x > 0)

v_h = 1 / (1 - h / 2)
print(f"ULA 분산        식 {v_h:.4f}  표본 {ula.var():.4f}")
print(f"드리프트 직후   식 {r**2 * v_h:.4f}  표본 {after_drift.var():.4f}")
print(f"MALA 분산       목표 1.0000  표본 {mala.var():.4f}")
print(f"MALA 평균 채택률 {accept:.4f}")
print(f"오른쪽 질량 고정   {right_mass(np.zeros(20)):.4f}  (목표 0.8)")
print(f"오른쪽 질량 담금질 {right_mass(np.geomspace(10, 0.1, 20)):.4f}  (목표 0.8)")
```

```text
ULA 분산        식 1.3333  표본 1.3401
드리프트 직후   식 0.3333  표본 0.3338
MALA 분산       목표 1.0000  표본 1.0097
MALA 평균 채택률 0.9213
오른쪽 질량 고정   0.5058  (목표 0.8)
오른쪽 질량 담금질 0.7969  (목표 0.8)
```

ULA의 표본 분산은 식 (7)과, MALA의 표본 분산은 목표 분산 1과 표본 오차 안에서 일치한다. 고정 사슬이 움직인 총 시간은 $2000\times0.1=200$이다. 가중치가 달라지면 식 (16)의 상수만 바뀌고 지수 $e^{\rho/2}$는 남으므로, 200은 건너는 시간에 크게 못 미친다. 그래서 고정 사슬의 오른쪽 질량은 좌우 대칭인 초기 분포가 정한 절반 근처에 머문다. 담금질 사슬은 장벽이 낮은 수준에서 질량을 옮기므로 0.8에 가까워진다.

## 계수, 순서, 기각에서 생기는 오류

**잡음 계수에서 2를 빠뜨린다.** 드리프트를 $h\,\mathbf{s}$로 두고 잡음을 $\sqrt{h}\,\boldsymbol{\epsilon}$으로 쓰면 식 (3)에서 $\kappa=1$, $g=1$이라 $\beta=2$다. $h\to0$에서도 $p_*$가 아니라 $p_*^2$에 비례하는 분포로 가고, 가우시안이면 분산이 절반이 된다. 드리프트를 $\frac h2\mathbf{s}$, 잡음을 $\sqrt{2h}\,\boldsymbol{\epsilon}$으로 쓰면 반대로 $\beta=1/2$이다.

**논문마다 스텝의 정의가 다르다.** 같은 숫자를 옮겨 쓰면 상대 스텝이 두 배까지 달라진다. 표의 마지막 열은 분산이 $\sigma^2$인 가우시안에서 ULA가 안정한 범위다.

| 리뷰의 표기 | 드리프트 계수 | 잡음 계수 | 이 글의 $h$ | 안정 조건 |
|---|---|---|---|---|
| NCSN, 점구름 생성 | $\alpha/2$ | $\sqrt{\alpha}$ | $\alpha/2$ | $\alpha<4\sigma^2$ |
| NCSNv2 | $\alpha$ | $\sqrt{2\alpha}$ | $\alpha$ | $\alpha<2\sigma^2$ |
| Score SDE | $\epsilon_i$ | $\sqrt{2\epsilon_i}$ | $\epsilon_i$ | $\epsilon_i<2\sigma^2$ |
| 합성 생성 MCMC | $\eta^2/2$ | $\eta$ | $\eta^2/2$ | $\eta^2<4\sigma^2$ |

**드리프트와 잡음의 순서를 같은 것으로 본다.** 잡음을 먼저 더하고 그 자리에서 드리프트를 적용하면 가우시안의 분산 점화식은 $v=r^2(v+2h)$이고, 고정점은 다음과 같다.

$$
\frac{2h\,r^2}{1-r^2}=r^2v_h=\frac{2\sigma^2(1-a)^2}{2-a}
\tag{19}
$$

ULA 사슬을 잡음 직후가 아니라 드리프트 직후에 관측한 것과 같다. $a=0.5$, $\sigma=1$이면 $4/3$ 대신 $1/3$이다. 작은 $a$에서는 $\sigma^2(1-\frac32a)$에 가까워 목표보다 좁다.

**제안 확률의 비를 빼거나 뒤집는다.** 랑주뱅 제안은 $q(\mathbf{y}\mid\mathbf{x})\ne q(\mathbf{x}\mid\mathbf{y})$이므로 $p_*(\mathbf{y})/p_*(\mathbf{x})$만으로 채택하면 식 (11)의 대칭성이 깨진다. 분자에 들어가는 것은 되돌아오는 방향 $q(\mathbf{x}\mid\mathbf{y})$이고, 이때 드리프트는 $\mathbf{y}$에서 계산한다.

**기각된 스텝을 표본에서 지운다.** 불변성 증명의 $R(\mathbf{x})$ 항은 머무른 상태를 한 번 더 세는 항이다. 채택된 상태만 모으면 기각이 잦은 영역이 실제보다 적게 나온다.

**MALA가 다봉 문제까지 해결한다고 본다.** 채택·기각은 불변분포를 맞출 뿐 식 (16)의 지수를 줄이지 않는다. 한 봉우리에 갇힌 사슬도 채택률은 높을 수 있다.

## 리뷰에서 만나는 자리

- [NCSN](/posts/ncsn/): Annealed Langevin dynamics 절에서 $\alpha_i=\epsilon\sigma_i^2/\sigma_L^2$로 두어 상대 스텝을 모든 수준에서 같게 하고, $1:4$ 가우시안 혼합으로 일반 랑주뱅과 담금질 랑주뱅의 봉우리 비중을 비교한다.
- [NCSNv2](/posts/ncsnv2/): Technique 4에서 식 (18)과 같은 상대 분산 식(Eq. 4)을 유도해 수준당 반복 횟수 $T$와 스텝 $\epsilon$을 정한다.
- [Score SDE](/posts/score-sde/): Eq. 2가 $\epsilon_i$, $\sqrt{2\epsilon_i}$ 계수의 담금질 랑주뱅이고, Predictor-Corrector 샘플러는 스코어 기반 MCMC를 corrector로 붙여 각 시각의 주변분포를 목표로 추가 갱신한다.
- [Reduce, Reuse, Recycle](/posts/reduce-reuse-recycle-compositional-generation-wi/): 잡음 수준마다 합성 분포를 표적으로 ULA와 MALA를 반복하며, 식 (10)의 밀도비를 계산하려고 스코어 대신 에너지를 매개변수화한 모델을 쓴다.
- [Learning Gradient Fields for Shape Generation](/posts/gradient-fields-for-shape-generation/): 식 (9)·(10)에서 잡음을 먼저 더한 뒤 기울기를 적용하는 담금질 랑주뱅으로 점을 표면에 옮기며, 이 순서는 앞 절의 식 (19)에 해당한다.

## 참고문헌

- Gareth O. Roberts, Richard L. Tweedie, *Exponential Convergence of Langevin Distributions and Their Discrete Approximations*, Bernoulli 1996. <https://doi.org/10.2307/3318418>
- Alain Durmus, Eric Moulines, *Non-asymptotic convergence analysis for the Unadjusted Langevin Algorithm*, arXiv 2015. <https://arxiv.org/abs/1507.05021>
- Yang Song, Stefano Ermon, *Generative Modeling by Estimating Gradients of the Data Distribution*, arXiv 2019. <https://arxiv.org/abs/1907.05600>
