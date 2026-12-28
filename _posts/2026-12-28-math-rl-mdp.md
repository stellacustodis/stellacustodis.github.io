---
title: "강화학습의 문제 설정: 에이전트와 보상, MDP"
date: 2026-12-28 06:00:00 +0900
categories:
  - AI
  - Math
tags: [math, reinforcement-learning, mdp, discount-factor, reward-shaping, pomdp]
description: "강화학습의 상태·행동·보상·정책을 청소 로봇 예로 정의하고, 궤적 확률과 할인된 수익, 목적함수, 방문분포, 퍼텐셜 보상 변형을 단계별로 유도한다."
permalink: /posts/math-rl-mdp/
math: true
---

[π*0.6 리뷰](/posts/0-6-a-vla-that-learns-from-experience/)의 로봇은 매 스텝 $-1$을 받는다. 작업에 성공하면 마지막 스텝의 보상이 $0$이고, 실패하면 $-C_{\text{fail}}$이다. 시점 $t$부터 에피소드 끝 $T$까지 더하면 성공한 에피소드의 합은 $-(T-t)$, 곧 남은 스텝 수에 음의 부호를 붙인 값이 된다. 이 숫자에는 팔을 어느 쪽으로 움직여야 하는지가 적혀 있지 않다. 그래도 합을 키우는 쪽으로 행동을 바꾸면 실패를 피하고 빨리 끝내려는 압력이 생긴다.

이런 문제를 적는 틀이 마르코프 결정 과정(Markov decision process, MDP)이다. 이 글은 작은 로봇 예 하나로 용어를 정의하고, 궤적의 확률, 할인된 수익, 목적함수 $J(\pi)$, 상태 방문분포를 차례로 유도한다. 가치함수와 벨만 방정식은 [가치함수와 벨만 방정식, 정책 반복과 가치 반복](/posts/math-rl-dynamic-programming/)에서 이어진다.

따로 말하지 않으면 상태와 행동의 집합은 유한하고, 보상은 $\lvert r(s,a)\rvert\le r_{\max}$로 유계이며, $0\le\gamma<1$이다. 연속 공간에서는 합을 적분으로 바꾸고, $r$은 유계 가측 함수, 전이와 정책은 조건부 확률분포(확률 커널)라고 가정하면 같은 계산이 성립한다.

## 청소 로봇 한 대로 보는 용어

배터리가 충분한 상태를 $H$, 부족한 상태를 $L$이라 하자. 로봇은 매 시점 청소와 충전 중 하나를 고른다. 세 스텝 동안의 기록이 다음과 같다고 하자.

| 시점 $t$ | 상태 $s_t$ | 행동 $a_t$ | 보상 $r_t$ | 다음 상태 $s_{t+1}$ |
|---|---|---|---|---|
| 0 | $H$ | 청소 | 2 | $H$ |
| 1 | $H$ | 청소 | 2 | $L$ |
| 2 | $L$ | 충전 | 0 | $H$ |

이 표에 강화학습의 기본 용어가 모두 들어 있다.

- 청소와 충전 중 하나를 고르는 제어 프로그램이 **에이전트**(agent)다. 행동을 선택하는 주체를 뜻한다.
- 배터리, 바닥, 충전기는 **환경**(environment)이다. 행동을 받아 다음 상태와 보상을 돌려주는 쪽이며, 에이전트가 마음대로 바꿀 수 없는 것은 로봇 몸체 안에 있어도 환경에 속한다. 그래서 배터리도 환경이다.
- $H$와 $L$은 **상태**(state) $s_t$다. 다음에 일어날 일을 정하는 데 필요한 정보를 담는다.
- 청소와 충전은 **행동**(action) $a_t$다.
- 숫자 2와 0은 **보상**(reward) $r_t=r(s_t,a_t)$다. $a_t$ 직후에 받는 스칼라다.
- "$H$이면 청소하고, $L$이면 동전을 던져 정한다"는 규칙은 **정책**(policy) $\pi(a\mid s)$다. 상태마다 행동의 확률분포를 하나씩 준다.
- 표 전체를 한 줄로 이은 $\tau=(s_0,a_0,s_1,a_1,s_2,a_2,s_3)$은 **궤적**(trajectory)이다. 보상은 $s_t$와 $a_t$로 정해지므로 따로 적지 않아도 된다.

환경의 규칙은 상태와 행동의 조합마다 보상과 다음 상태의 확률을 적으면 끝난다.

| 상태 | 행동 | 보상 | 다음 상태의 확률 |
|---|---|---|---|
| $H$ | 청소 | $2$ | $H$로 $3/4$, $L$로 $1/4$ |
| $H$ | 충전 | $0$ | $H$로 $1$ |
| $L$ | 청소 | $-1$ | $L$로 $1$ |
| $L$ | 충전 | $0$ | $H$로 $1$ |

배터리가 부족한데 청소하면 로봇이 멈추고 사람이 손을 대야 하므로 $-1$을 준다. 배터리 상태가 둘인 구도는 Sutton과 Barto의 재활용 로봇 예제와 같고, 행동과 숫자는 계산하기 쉽게 바꾼 것이다. 이 글의 손 계산은 모두 $s_0=H$, $\gamma=0.8$과 다음 정책을 쓴다.

$$
\pi(\text{청소}\mid H)=1,\qquad
\pi(\text{청소}\mid L)=\pi(\text{충전}\mid L)=\tfrac12
$$

### 지도학습과 다른 점

$L$에서 청소를 골라 $-1$을 받았다고 하자. 이 신호는 고른 행동이 얼마나 나빴는지만 알려 준다. 충전이 더 나았다는 사실은 충전을 해 봐야 안다. 충전의 보상도 $0$이라서 그 순간에는 좋은 행동으로 보이지 않는다. 이득은 $H$로 돌아가 다시 청소한 뒤에 나타난다. 정답 라벨이 없고, 평가는 늦게 온다.

데이터의 출처도 다르다. 지도학습의 손실은 고정된 분포에 대한 기댓값이고, 강화학습의 목적함수는 정책이 만든 궤적에 대한 기댓값이다. 궤적의 할인된 보상 합을 $G_0(\tau)$라 하면 두 식은 다음과 같다. $G_0$의 정의는 뒤에서 다시 적는다.

$$
\begin{aligned}
\mathcal{L}(\boldsymbol{\theta})
&=\mathbb{E}_{(\mathbf{x},y)\sim p_{\text{data}}}
\big[\ell(f_{\boldsymbol{\theta}}(\mathbf{x}),y)\big]
&&\text{지도학습}\\
J(\boldsymbol{\theta})
&=\mathbb{E}_{\tau\sim p_{\boldsymbol{\theta}}}
\big[G_0(\tau)\big]
&&\text{강화학습}
\end{aligned}
$$

첫 식에서 $\boldsymbol{\theta}$는 기댓값 안의 함수에만 있다. 둘째 식에서는 $\boldsymbol{\theta}$가 기댓값을 취하는 분포에 있다. 정책을 바꾸면 방문하는 상태가 달라지고, $L$에서 충전하지 않는 정책은 $(L,\text{충전})$의 결과를 한 번도 기록하지 못한다. 탐험이 필요한 이유가 여기서 나온다.

## 마르코프성은 상태를 적는 방식에 달려 있다

직선 위를 구르는 공의 위치만 상태로 적었다고 하자. 지금 위치가 $1$이고 힘을 주지 않는다. 직전 위치가 $0$이었다면 다음 위치는 $2$이고, 직전 위치가 $2$였다면 다음 위치는 $0$이다. 지금 위치가 같은데 다음 위치가 과거에 따라 갈린다. 이 상태로는 예측에 필요한 정보가 모자란다.

**마르코프성**(Markov property)은 이런 일이 없다는 조건이다. 양의 확률로 일어나는 모든 과거에 대해 다음이 성립하면 상태가 마르코프성을 가진다고 한다.

$$
\begin{aligned}
&\Pr(s_{t+1}=s'\mid s_0,a_0,\dots,s_{t-1},a_{t-1},s_t,a_t)\\
&\qquad=P(s'\mid s_t,a_t)
\end{aligned}
\tag{1}
$$

지금 상태와 행동을 알면 더 먼 과거는 다음 상태의 분포를 바꾸지 않는다는 뜻이다. MDP는 이 조건을 만족하는 $(\mathcal{S},\mathcal{A},P,r,p_0,\gamma)$로 정의한다. 차례로 상태 집합, 행동 집합, 전이 확률, 보상 함수, 초기분포, 할인율이다. $P(\cdot\mid s,a)$는 $s'$에 대해 더하면 $1$이다.

공의 예는 상태를 늘리면 고쳐진다. 시간 간격을 $\Delta$, 가속도를 $a_t$라 하고 운동을 다음처럼 적는다.

$$
x_{t+1}=x_t+\Delta v_t,\qquad v_{t+1}=v_t+\Delta a_t
$$

$(x_t,v_t)$를 상태로 쓰면 오른쪽이 현재 값만으로 정해지므로 식 (1)이 성립한다. 속도를 재지 못할 때는 위치 두 개로 대신할 수 있다.

$$
\begin{aligned}
x_{t+1}
&=x_t+\Delta v_t
&&\text{위치 식}\\
&=x_t+\Delta(v_{t-1}+\Delta a_{t-1})
&&\text{속도 식}\\
&=x_t+(x_t-x_{t-1})+\Delta^2a_{t-1}
&&\Delta v_{t-1}\text{ 대입}\\
&=2x_t-x_{t-1}+\Delta^2a_{t-1}
&&\text{동류항}
\end{aligned}
$$

셋째 줄은 한 스텝 앞의 위치 식 $x_t=x_{t-1}+\Delta v_{t-1}$을 $\Delta v_{t-1}$에 대해 푼 것이다. 따라서 $(x_t,x_{t-1},a_{t-1})$도 마르코프 상태가 된다. 연속한 관측 몇 장을 쌓아 입력하는 방식이 이 원리를 쓴다.

과거 전체 $(s_0,a_0,\dots,s_t)$를 상태로 삼으면 식 (1)은 정의상 성립한다. 대신 상태의 수가 시간에 따라 지수적으로 늘고 같은 상태를 다시 만나지 못한다. 상태 설계는 예측에 필요한 것은 남기고 나머지는 버리는 일이다. 보상도 $r(s,a)$로 적혀야 하므로, "세 번 연속 청소하면 보너스" 같은 규칙이 있으면 연속 횟수까지 상태에 넣어야 한다.

### 상태를 직접 볼 수 없을 때: POMDP

배터리 센서가 부정확해서 실제 상태를 $0.8$의 확률로만 맞힌다고 하자. 로봇은 $s_t$가 아니라 관측 $o_t$를 본다. 관측이 $O(o\mid s)$에서 나온다는 규칙을 MDP에 더한 것이 부분 관측 MDP(partially observable MDP, POMDP)다. 관측열 자체는 일반적으로 마르코프성을 갖지 않는다.

이때 상태를 대신하는 것이 믿음 상태(belief state)다. 지금까지의 관측과 행동이 주어졌을 때 실제 상태의 조건부 확률을 뜻한다.

$$
b_t(s)=\Pr(s_t=s\mid o_{\le t},a_{<t})
$$

행동 $a_t$를 과거의 관측과 행동만 보고(필요하면 독립인 난수를 더해) 골랐다면, $a_t$를 조건에 추가해도 $s_t$의 확률은 $b_t(s)$ 그대로다. 이 가정 아래 다음 상태와 관측의 결합확률을 구한다.

$$
\begin{aligned}
&\Pr(s_{t+1}=s',o_{t+1}=o\mid o_{\le t},a_{\le t})\\
&\quad=O(o\mid s')\,\Pr(s_{t+1}=s'\mid o_{\le t},a_{\le t})
&&\text{관측 규칙}\\
&\quad=O(o\mid s')\sum_{s}P(s'\mid s,a_t)\,b_t(s)
&&\text{전확률 공식}
\end{aligned}
$$

이 값을 $s'$에 대한 합으로 나누면 조건부 확률의 정의에 따라 갱신식이 나온다. 분모는 실제로 관측된 $o$의 확률이므로 $0$이 아니다.

$$
b_{t+1}(s')=
\frac{O(o\mid s')\sum_{s}P(s'\mid s,a_t)\,b_t(s)}
{\sum_{s''}O(o\mid s'')\sum_{s}P(s''\mid s,a_t)\,b_t(s)}
\tag{2}
$$

$b_0(H)=1$에서 청소를 했고 센서가 "부족"을 표시했다고 하자. 전이만 반영한 예측은 $(3/4,1/4)$이다. 관측 확률을 곱하면 $H$는 $0.2\times0.75=0.15$, $L$은 $0.8\times0.25=0.2$다. 합 $0.35$로 나누면 $b_1=(3/7,4/7)$이다. 센서가 부족하다고 표시했지만 정말 부족할 확률은 약 $0.571$에 그친다.

식 (2)에서 $b_{t+1}$은 $b_t$, $a_t$, $o_{t+1}$만의 함수이고, $o_{t+1}$의 분포인 분모도 $b_t$와 $a_t$로 정해진다. 그래서 믿음 상태를 상태로 삼고 보상을 $\sum_s b(s)r(s,a)$로 두면 POMDP는 연속 상태를 가진 MDP가 된다. 여기서는 에이전트가 받은 보상값을 따로 관측으로 쓰지 않는다고 두었다. 보상이 상태를 드러낸다면 그 값도 $o_t$에 포함해야 한다.

## 궤적의 확률은 정책과 전이의 곱이다

앞의 세 스텝 기록이 나올 확률을 구해 보자. $H$에서 청소를 고를 확률 $1$, $H$로 갈 확률 $3/4$, 다시 청소를 고를 확률 $1$, $L$로 갈 확률 $1/4$, 충전을 고를 확률 $1/2$, $H$로 갈 확률 $1$을 곱하면 $3/32=0.09375$다.

일반식은 확률의 연쇄 법칙에서 나온다. $\tau_T=(s_0,a_0,\dots,s_{T-1},a_{T-1},s_T)$라 하고, 시점 $t$까지의 과거를 $h_t=(s_0,a_0,\dots,s_t)$로 적는다.

$$
\begin{aligned}
p_\pi(\tau_T)
&=p_0(s_0)\prod_{t=0}^{T-1}\Pr(a_t\mid h_t)\,
\Pr(s_{t+1}\mid h_t,a_t)
&&\text{연쇄 법칙}\\
&=p_0(s_0)\prod_{t=0}^{T-1}\pi(a_t\mid s_t)\,
P(s_{t+1}\mid s_t,a_t)
&&\text{정책, 식 (1)}
\end{aligned}
\tag{3}
$$

둘째 줄의 $\pi(a_t\mid s_t)$는 정책이 현재 상태만 본다는 가정에서, $P(s_{t+1}\mid s_t,a_t)$는 마르코프성에서 나왔다. 확률이 $0$인 과거에서는 조건부 확률이 정의되지 않지만, 그 앞의 인수가 이미 $0$이므로 곱을 $0$으로 두면 된다. 무한히 긴 궤적의 확률은 식 (3)의 유한 길이 확률들이 서로 어긋나지 않는다는 사실로 정해진다(Ionescu-Tulcea 정리).

곱의 모양에서 중요한 성질이 하나 나온다. 정책이 $\pi_{\boldsymbol{\theta}}$이고 확률이 양수인 궤적이라면 로그를 취할 수 있다.

$$
\begin{aligned}
\log p_{\boldsymbol{\theta}}(\tau_T)
&=\log p_0(s_0)
+\sum_{t=0}^{T-1}\log\pi_{\boldsymbol{\theta}}(a_t\mid s_t)\\
&\quad+\sum_{t=0}^{T-1}\log P(s_{t+1}\mid s_t,a_t)
\end{aligned}
$$

$p_0$와 $P$에는 $\boldsymbol{\theta}$가 없다. $\pi_{\boldsymbol{\theta}}(a\mid s)>0$이고 $\boldsymbol{\theta}$에 대해 미분 가능하면 두 항의 기울기는 $0$이고 정책 항만 남는다.

$$
\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(\tau_T)
=\sum_{t=0}^{T-1}
\nabla_{\boldsymbol{\theta}}\log\pi_{\boldsymbol{\theta}}(a_t\mid s_t)
$$

환경의 전이 확률을 몰라도 궤적 로그확률의 기울기를 계산할 수 있다는 뜻이다. [몬테카를로 추정과 중요도 표집, 재매개변수화 기울기](/posts/math-monte-carlo-gradient/)의 로그 미분 공식 $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[f]=\mathbb{E}_{p_{\boldsymbol{\theta}}}[f\,\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}]$에 이 식을 넣는 과정은 [벨만 방정식에서 정책 경사, PPO, DPO까지](/posts/math-policy-gradient/)에서 다룬다.

## 할인율: 유한한 수익, 유효 지평, 끝날 확률

위 기록의 보상은 $2,2,0$이다. $\gamma=0.8$로 할인해 더하면 $2+0.8\times2+0.64\times0=3.6$이다. 시점 $t$ 이후의 보상을 이렇게 더한 값을 **수익**(return)이라 한다.

$$
G_t=\sum_{k=0}^{\infty}\gamma^kr_{t+k}
\tag{4}
$$

$\gamma^0=1$로 두며, $\gamma=0$이면 $G_t=r_t$다. 할인율의 역할은 세 가지로 읽을 수 있다.

### 무한히 더해도 유계다

기하급수의 부분합을 $S_K=\sum_{k=0}^{K-1}\gamma^k$라 하자. $S_K$에서 $\gamma S_K$를 빼면 가운데 항이 모두 지워진다.

$$
\begin{aligned}
S_K-\gamma S_K&=1-\gamma^K
&&\text{중간 항 소거}\\
S_K&=\frac{1-\gamma^K}{1-\gamma}
&&\gamma\ne1\\
\lim_{K\to\infty}S_K&=\frac{1}{1-\gamma}
&&0\le\gamma<1
\end{aligned}
$$

보상이 유계이면 수익도 유계다.

$$
\lvert G_t\rvert
\le\sum_{k=0}^{\infty}\gamma^k\lvert r_{t+k}\rvert
\le\frac{r_{\max}}{1-\gamma}
$$

첫 부등식은 삼각부등식이고, 둘째는 $\lvert r_{t+k}\rvert\le r_{\max}$와 기하급수다. 로봇 예에서는 $r_{\max}=2$이므로 수익의 절댓값은 $10$을 넘지 않는다.

### 유효 지평 1/(1-γ)

처음 $K$스텝 뒤에 남는 가중치의 비율은 다음과 같다. $K$는 스텝 수이므로 $0$ 이상의 정수다.

$$
\frac{\sum_{k\ge K}\gamma^k}{\sum_{k\ge0}\gamma^k}
=\frac{\gamma^K/(1-\gamma)}{1/(1-\gamma)}
=\gamma^K
$$

분자는 $\gamma^K$를 묶어 낸 기하급수다. $1/(1-\gamma)$를 유효 지평(effective horizon)이라 부른다. 이 값은 정수가 아닐 수 있으므로, 먼저 지수를 실수로 넓힌 거듭제곱 $\gamma^{1/(1-\gamma)}$의 크기를 본다. $0<\gamma<1$에서 로그를 취하면 $\log\gamma/(1-\gamma)$가 된다. $\log\gamma\le\gamma-1$이므로 이 값은 $-1$ 이하다. $\log$의 $1$에서의 미분계수가 $1$이므로 $\gamma\to1$일 때 $-1$로 간다.

$$
\gamma^{1/(1-\gamma)}\le e^{-1},\qquad
\lim_{\gamma\to1}\gamma^{1/(1-\gamma)}=e^{-1}\approx0.3679
$$

$1/(1-\gamma)$가 정수이면 이 거듭제곱이 그만큼의 스텝 뒤에 남은 비율과 같다. 정수가 아니면 올림한 스텝 수 $K=\lceil1/(1-\gamma)\rceil$를 쓴다. 올림은 지수를 $1$보다 적게 늘리므로, 실제로 남은 비율 $\gamma^K$는 다음 범위에 있다.

$$
\gamma\cdot\gamma^{1/(1-\gamma)}
<\gamma^K
\le\gamma^{1/(1-\gamma)}
$$

$\gamma\to1$이면 양 끝이 모두 $e^{-1}$로 가므로 $\gamma^K$도 $e^{-1}$로 간다.

$\gamma=0.8$이면 유효 지평은 $5$이고 $0.8^5=0.32768$이다. $\gamma=0.99$이면 $100$이고 $0.99^{100}\approx0.3660$이다. $\gamma=0.7$이면 유효 지평이 $10/3$이라 $K=4$이고, 네 스텝 뒤에 남은 비율은 $0.7^4=0.2401$이다. $\gamma$가 $1$에 가까울 때 유효 지평은 그 뒤를 무시해도 되는 경계가 아니라 가중치의 약 $3$분의 $1$이 아직 남아 있는 지점이다. $\gamma=0.99$에서 남은 비율이 $1\%$ 아래로 내려가려면 $459$스텝이 필요하다.

### 매 스텝 확률 1-γ로 끝나는 과정

할인 없이 더하되, 보상을 받을 때마다 확률 $1-\gamma$로 과정이 끝난다고 하자. 끝날지는 궤적과 독립으로 정한다. 끝날 때까지 받은 보상의 개수를 $N$이라 하면, $k$를 첨자로 갖는 보상을 받으려면 그 전에 $k$번 살아남아야 하므로 $\Pr(N>k)=\gamma^k$다.

$$
\begin{aligned}
\mathbb{E}\Big[\sum_{k=0}^{N-1}r_k\Big]
&=\mathbb{E}\Big[\sum_{k=0}^{\infty}\mathbf{1}\{N>k\}\,r_k\Big]
&&\text{지시함수}\\
&=\sum_{k=0}^{\infty}\mathbb{E}\big[\mathbf{1}\{N>k\}\,r_k\big]
&&\text{합·기댓값 교환}\\
&=\sum_{k=0}^{\infty}\Pr(N>k)\,\mathbb{E}[r_k]
&&\text{독립}\\
&=\mathbb{E}\Big[\sum_{k=0}^{\infty}\gamma^kr_k\Big]
&&\Pr(N>k)=\gamma^k
\end{aligned}
$$

합과 기댓값의 교환은 절댓값의 합이 $\sum_k\gamma^kr_{\max}<\infty$로 유한하기 때문에 허용된다(푸비니 정리). 마지막 줄도 같은 이유로 교환했다. 모든 보상을 $1$로 두면 $\mathbb{E}[N]=1/(1-\gamma)$이므로, 유효 지평은 이 과정의 평균 길이이기도 하다.

### 유한 지평과 흡수 상태

바둑 한 판이나 물건 집기처럼 끝이 있는 과제는 에피소드라고 부른다. 종료를 무한 지평의 식에 넣으려면 흡수 상태(absorbing state) $s_\bot$를 둔다. $P(s_\bot\mid s_\bot,a)=1$이고 $r(s_\bot,a)=0$이다. 끝난 뒤에는 $0$만 더해지므로 식 (4)를 그대로 쓸 수 있다. 흡수까지 걸리는 시간 $T_e$의 기댓값이 유한하면 $\mathbb{E}\lvert G_0\rvert\le r_{\max}\mathbb{E}[T_e]$이므로 $\gamma=1$도 허용된다. 도입의 $-(T-t)$가 $\gamma=1$인 수익이다.

지평이 고정된 $T$이면 좋은 행동이 남은 시간에 따라 달라질 수 있다. 상태 $A$에서 행동 $x$는 보상 $1$을 받고 $A$에 머물고, 행동 $y$는 보상 $0$을 받고 $B$로 가며, $B$에서는 매 스텝 $10$을 받는다고 하자. $\gamma=1$일 때 한 스텝이 남았으면 $x$가 $1$로 낫다. 두 스텝이 남았으면 $x$를 두 번 고른 합은 $2$이고 $y$로 시작한 합은 $10$이다. 이 경우 정책을 $\pi_t(a\mid s)$로 쓰거나 남은 시간을 상태에 넣어야 한다.

## 목적함수 J(π)와 할인된 상태 방문분포

강화학습의 목적함수는 수익의 기댓값이다.

$$
J(\pi)=\mathbb{E}_{\tau\sim p_\pi}[G_0]
=\mathbb{E}_{\tau\sim p_\pi}
\Big[\sum_{t=0}^{\infty}\gamma^tr(s_t,a_t)\Big]
\tag{5}
$$

$J$를 최대로 만드는 정책이 최적 정책 $\pi^\ast$다. 유한 MDP의 할인 문제에는 현재 상태만 보는 결정론적 최적 정책이 존재한다는 것이 알려져 있다(Puterman). 과거를 더 보거나 무작위로 고르는 정책까지 허용해도 최댓값은 커지지 않는다.

### 궤적을 모두 나열한 세 스텝 계산

처음 세 보상만 더한 $J_3(\pi)=\mathbb{E}[r_0+\gamma r_1+\gamma^2r_2]$를 손으로 구해 보자. 확률이 양수인 $(s_0,a_0,s_1,a_1,s_2,a_2)$는 여섯 개다. $s_3$은 세 보상에 영향을 주지 않으므로 더해 없앴다.

| 궤적 | 확률 | 할인된 합 | 곱 |
|---|---|---|---|
| $H$ 청소, $H$ 청소, $H$ 청소 | $0.5625$ | $2+1.6+1.28=4.88$ | $2.745$ |
| $H$ 청소, $H$ 청소, $L$ 청소 | $0.09375$ | $2+1.6-0.64=2.96$ | $0.2775$ |
| $H$ 청소, $H$ 청소, $L$ 충전 | $0.09375$ | $2+1.6+0=3.6$ | $0.3375$ |
| $H$ 청소, $L$ 청소, $L$ 청소 | $0.0625$ | $2-0.8-0.64=0.56$ | $0.035$ |
| $H$ 청소, $L$ 청소, $L$ 충전 | $0.0625$ | $2-0.8+0=1.2$ | $0.075$ |
| $H$ 청소, $L$ 충전, $H$ 청소 | $0.125$ | $2+0+1.28=3.28$ | $0.41$ |

확률의 합은 $1$이고 마지막 열의 합은 $J_3=3.88$이다. 상태가 많거나 $T$가 길면 궤적의 수가 지수적으로 늘어 이 방법은 쓸 수 없다.

### 시점마다 상태의 분포만 따라가기

보상은 그 시점의 상태와 행동에만 의존하므로 궤적 전체를 나열할 필요가 없다. 이 정책 아래에서 $H$는 $3/4$의 확률로 $H$에 남고, $L$은 충전할 확률 $1/2$로 $H$에 간다. $\Pr(s_t=H)$는 다음과 같다.

$$
\begin{aligned}
\Pr(s_1=H)&=0.75\times1=0.75\\
\Pr(s_2=H)&=0.75\times0.75+0.5\times0.25=0.6875
\end{aligned}
$$

상태별 기대 보상은 $H$에서 $2$, $L$에서 $\frac12(-1)+\frac12(0)=-0.5$다. 시점별 기대 보상은 $2$, $0.75\times2-0.25\times0.5=1.375$, $0.6875\times2-0.3125\times0.5=1.21875$이고, 할인해 더하면 $2+1.1+0.78=3.88$이다. 표와 같은 값이다.

같은 일을 무한 지평에서 일반식으로 적는다.

$$
\begin{aligned}
J(\pi)
&=\sum_{t\ge0}\gamma^t\,\mathbb{E}[r(s_t,a_t)]
&&\text{교환}\\
&=\sum_{t\ge0}\gamma^t\sum_{s,a}
\Pr(s_t=s)\,\pi(a\mid s)\,r(s,a)
&&\text{기댓값 정의}\\
&=\sum_{s}\Big[\sum_{t\ge0}\gamma^t\Pr(s_t=s)\Big]
\sum_a\pi(a\mid s)\,r(s,a)
&&\text{합의 순서}
\end{aligned}
$$

첫 줄과 셋째 줄에서 순서를 바꿀 수 있는 이유는 앞과 같이 절댓값의 합이 $r_{\max}/(1-\gamma)$ 이하이기 때문이다. 대괄호 안의 양이 **할인된 상태 방문분포**다.

$$
d^\pi(s)=\sum_{t=0}^{\infty}\gamma^t\Pr(s_t=s),\qquad
J(\pi)=\sum_sd^\pi(s)\sum_a\pi(a\mid s)\,r(s,a)
\tag{6}
$$

이름은 분포지만 합은 $1$이 아니다. $\sum_s\Pr(s_t=s)=1$이므로 $\sum_sd^\pi(s)=\sum_t\gamma^t=1/(1-\gamma)$다. 확률분포가 필요하면 $(1-\gamma)d^\pi$를 쓴다. 이것은 매 스텝 확률 $1-\gamma$로 끝나는 과정에서 마지막으로 머문 상태의 분포다. 시점 $t$에서 끝날 확률이 $\gamma^t(1-\gamma)$이기 때문이다.

### 무한합 대신 연립방정식

$d^\pi$는 무한합을 직접 더하지 않고도 구할 수 있다. 정책 아래의 전이 확률을 $P_\pi(s'\mid s)=\sum_a\pi(a\mid s)P(s'\mid s,a)$라 하자.

$$
\begin{aligned}
d^\pi(s')
&=p_0(s')+\sum_{t\ge1}\gamma^t\Pr(s_t=s')
&&t=0\text{ 분리}\\
&=p_0(s')+\gamma\sum_{t\ge0}\gamma^t\Pr(s_{t+1}=s')
&&\text{첨자 이동}\\
&=p_0(s')+\gamma\sum_{t\ge0}\gamma^t
\sum_s\Pr(s_t=s)P_\pi(s'\mid s)
&&\text{전확률 공식}\\
&=p_0(s')+\gamma\sum_sd^\pi(s)\,P_\pi(s'\mid s)
&&d^\pi\text{의 정의}
\end{aligned}
\tag{7}
$$

$(s,s')$ 성분이 $P_\pi(s'\mid s)$인 행렬을 $\mathbf{P}_\pi$라 하면 $(\mathbf{I}-\gamma\mathbf{P}_\pi^\top)\mathbf{d}=\mathbf{p}_0$다. 확률행렬의 고윳값은 절댓값이 $1$ 이하이므로 $\gamma\mathbf{P}_\pi^\top$의 고윳값은 절댓값이 $\gamma<1$ 이하이고, 괄호 안의 행렬은 역행렬을 가진다.

로봇 예에서 $d^\pi(H)=u$, $d^\pi(L)=w$로 두고 식 (7)을 쓴다.

$$
\begin{aligned}
u&=1+0.8\,(0.75u+0.5w)=1+0.6u+0.4w\\
w&=0+0.8\,(0.25u+0.5w)=0.2u+0.4w
\end{aligned}
$$

둘째 식에서 $0.6w=0.2u$, 곧 $w=u/3$이다. 첫 식에 넣으면 $u(1-0.6-0.4/3)=1$이므로 $u=3.75$, $w=1.25$다. 합은 $5=1/(1-0.8)$로 맞는다. 식 (6)에 넣으면 목적함수가 나온다.

$$
J(\pi)=3.75\times2+1.25\times(-0.5)=6.875
$$

세 스텝에서 자른 $3.88$과의 차이는 $2.995$다. 잘린 부분의 상한 $\gamma^3r_{\max}/(1-\gamma)=0.512\times2\times5=5.12$ 안에 있다.

$L$에서 충전만 하도록 바꾸면 $w=0.2u$이고 $u=1+0.6u+0.8w$이므로 $u=1/0.24\approx4.1667$, $w\approx0.8333$, $J=2u\approx8.3333$이다. 나머지 결정론적 정책은 두 상태 모두 청소가 $2.5$, $H$에서 충전하는 두 정책이 $0$이다. 그래서 $H$에서 청소하고 $L$에서 충전하는 정책이 최적이다. 정책을 바꾸자 보상만이 아니라 방문분포도 $(3.75,1.25)$에서 $(4.1667,0.8333)$으로 옮겨 갔다.

## 보상을 바꿔도 최적 정책이 같은 경우

최적 정책을 정하는 것은 $J$의 절대적인 값이 아니라 정책들 사이의 순서다. 순서를 지키는 보상 변환은 두 가지가 대표적이다.

### 양의 상수배와 이동

$c>0$과 상수 $m$으로 $r'(s,a)=c\,r(s,a)+m$을 만든다. 종료가 없는 무한 지평에서는 다음과 같다.

$$
\begin{aligned}
J'(\pi)
&=\mathbb{E}\Big[\sum_{t\ge0}\gamma^t(c\,r_t+m)\Big]
&&\text{정의}\\
&=c\,J(\pi)+m\sum_{t\ge0}\gamma^t
&&\text{선형성}\\
&=c\,J(\pi)+\frac{m}{1-\gamma}
&&\text{기하급수}
\end{aligned}
$$

둘째 항에 $\pi$가 없으므로 순서가 유지된다. $c<0$이면 순서가 뒤집힌다. 지평이 고정된 $T$일 때도 둘째 항이 $m\sum_{t<T}\gamma^t$로 모든 정책에 같아서 결론이 같다.

종료 시점이 정책에 따라 달라지면 이동은 안전하지 않다. 종료 전 스텝에만 $m$을 더하면 둘째 항은 $m\,\mathbb{E}_\pi\big[\sum_{t<T_e}\gamma^t\big]$이고, $T_e$의 분포가 $\pi$에 달려 있다. $\gamma=1$에서 정책 A는 두 스텝에 $0,1$을 받고 끝나고, 정책 B는 열 스텝 동안 $0$만 받고 끝난다고 하자. 합은 $1$과 $0$으로 A가 낫다. 매 스텝 $1$을 더하면 $3$과 $10$이 되어 B가 이긴다. 끝내지 않고 버티는 것이 이득이 된 것이다.

도입의 매 스텝 $-1$은 이 효과를 반대 방향으로 쓴다. $-1$이 없으면 성공한 에피소드의 수익은 길이와 관계없이 모두 $0$이고, $-1$을 더해야 빠른 성공이 느린 성공보다 높아진다.

비선형 변환도 순서를 보장하지 않는다. $\gamma=1$에서 보상열 $(0,10)$의 합은 $10$, $(1,1)$의 합은 $2$다. 보상을 $1$에서 자르면 합은 $1$과 $2$가 되어 순서가 바뀐다.

### 퍼텐셜 기반 보상 변형

충전의 보상이 $0$이라 학습 신호가 늦게 온다면, 배터리가 찬 상태로 갈 때 보너스를 주고 싶어진다. 보너스를 그냥 더하면 문제가 생긴다. 다음 상태가 $H$일 때마다 $10$을 더해 보자. $H$에서 충전만 하는 정책은 매 스텝 $10$을 받아 $10/(1-0.8)=50$이 된다. 원래 최적이던 정책은 $H$의 기대 보상이 $2+0.75\times10=9.5$, $L$의 보상이 $10$이므로 $4.1667\times9.5+0.8333\times10\approx47.92$다. 로봇은 청소를 그만둔다.

상태의 함수 $\Phi$를 하나 정하고 보너스를 할인된 차이로 주면 이런 일이 생기지 않는다.

$$
\tilde r(s,a,s')=r(s,a)+\gamma\Phi(s')-\Phi(s)
\tag{8}
$$

$\Phi$를 퍼텐셜(potential)이라 하고, 유계라고 가정한다. 보너스만 $T$스텝까지 할인해 더하면 이웃한 항이 지워진다.

$$
\begin{aligned}
&\sum_{t=0}^{T-1}\gamma^t
\big[\gamma\Phi(s_{t+1})-\Phi(s_t)\big]\\
&\quad=\sum_{t=1}^{T}\gamma^t\Phi(s_t)
-\sum_{t=0}^{T-1}\gamma^t\Phi(s_t)
&&\text{첨자 이동}\\
&\quad=\gamma^T\Phi(s_T)-\Phi(s_0)
&&\text{공통 항 소거}
\end{aligned}
\tag{9}
$$

$\Phi$가 유계이고 $\gamma<1$이면 $T\to\infty$에서 $\gamma^T\Phi(s_T)\to0$이다. 양변에 기댓값을 취하면 다음을 얻는다.

$$
\tilde J(\pi)=J(\pi)-\mathbb{E}_{s_0\sim p_0}[\Phi(s_0)]
\tag{10}
$$

뺀 양은 초기 상태에만 의존하고 정책과 무관하다. 따라서 $J$의 순서와 최적 정책이 그대로 남는다. 이 증명은 상태나 행동의 개수, 전이의 모양을 쓰지 않았다.

로봇 예에서 $\Phi(H)=1$, $\Phi(L)=0$으로 두고 확인해 보자. 다음 상태에 대해 평균한 보상은 다음과 같다.

- $H$에서 청소: $2+0.8\times0.75-1=1.6$
- $L$에서 청소: $-1+0-0=-1$
- $L$에서 충전: $0+0.8\times1-0=0.8$

정책 $\pi$의 상태별 기대 보상은 $H$에서 $1.6$, $L$에서 $\frac12(-1)+\frac12(0.8)=-0.1$이다. 전이와 정책이 그대로이므로 방문분포도 그대로다. $\tilde J=3.75\times1.6+1.25\times(-0.1)=5.875$이고, 이는 $6.875-\Phi(H)$와 같다. 충전은 이제 곧바로 $0.8$을 받지만 최적 정책은 바뀌지 않는다.

### 코드로 맞춰 보기

아래 코드는 $J_3$을 궤적 나열로, $d^\pi$와 $J$를 연립방정식으로 구한다. 그리고 할인한 합, 확률 $1-\gamma$로 끝나는 과정의 할인 없는 합, 퍼텐셜로 바꾼 보상의 합을 표본으로 추정한다.

표본 궤적은 $80$스텝에서 자른다. 할인한 합에서 잘린 부분은 궤적마다 절댓값이 $10\times0.8^{80}$ 이하다. 퍼텐셜로 바꾼 합에는 식 (9)의 $\gamma^{80}\Phi(s_{80})\le0.8^{80}$만 더 붙는다. 무작위 종료의 합은 할인하지 않으므로 $80$스텝 뒤에도 살아남은 궤적 하나의 나머지는 이 상한을 넘을 수 있다. 다만 살아남을 확률이 $0.8^{80}$이고, 그 뒤에 받는 보상은 평균 $5$개이며 각각 절댓값이 $2$ 이하다. 따라서 잘린 부분의 절댓값은 기댓값으로 $10\times0.8^{80}$ 이하다. 세 평균 모두 자르기 때문에 생기는 편향은 표본 오차에 비해 무시할 수 있다.

```python
import itertools
import numpy as np

rng = np.random.default_rng(0)
gamma = 0.8
# 상태 0=H, 1=L / 행동 0=청소, 1=충전
P = np.array([[[0.75, 0.25], [1.0, 0.0]],
              [[0.0, 1.0], [1.0, 0.0]]])
r = np.array([[2.0, 0.0], [-1.0, 0.0]])
pi = np.array([[1.0, 0.0], [0.5, 0.5]])
p0 = np.array([1.0, 0.0])
phi = np.array([1.0, 0.0])

# 1) 궤적을 모두 나열한 세 스텝 기댓값
J3 = 0.0
for s0, a0, s1, a1, s2, a2 in itertools.product(range(2), repeat=6):
    prob = (p0[s0] * pi[s0, a0] * P[s0, a0, s1]
            * pi[s1, a1] * P[s1, a1, s2] * pi[s2, a2])
    J3 += prob * (r[s0, a0] + gamma * r[s1, a1] + gamma**2 * r[s2, a2])

# 2) 방문분포의 연립방정식
P_pi = np.einsum("sa,sap->sp", pi, P)
r_pi = (pi * r).sum(axis=1)
d = np.linalg.solve(np.eye(2) - gamma * P_pi.T, p0)

# 3) 표본 궤적: 할인한 합, 무작위 종료, 퍼텐셜 변형
N = 200_000
s = np.zeros(N, dtype=int)
alive = np.ones(N, dtype=bool)
disc, term, shaped = np.zeros(N), np.zeros(N), np.zeros(N)
for t in range(80):
    a = (rng.random(N) < pi[s, 1]).astype(int)
    s_next = (rng.random(N) < P[s, a, 1]).astype(int)
    disc += gamma**t * r[s, a]
    term += alive * r[s, a]
    shaped += gamma**t * (r[s, a] + gamma * phi[s_next] - phi[s])
    alive &= rng.random(N) < gamma
    s = s_next

def show(name, x):
    print(f"{name}: {x.mean():.4f} +- {x.std() / np.sqrt(N):.4f}")

print(f"J_3 enumeration: {J3:.4f}")
print(f"d(H), d(L): {d[0]:.4f}, {d[1]:.4f}")
print(f"J from visitation: {d @ r_pi:.4f}")
show("J discounted samples", disc)
show("J random termination", term)
show("J shaped samples", shaped)
```

```text
J_3 enumeration: 3.8800
d(H), d(L): 3.7500, 1.2500
J from visitation: 6.8750
J discounted samples: 6.8694 +- 0.0046
J random termination: 6.8887 +- 0.0138
J shaped samples: 5.8694 +- 0.0046
```

할인한 합과 무작위 종료의 평균은 방문분포로 구한 $J$와 표본 오차 안에서 일치한다. 무작위 종료 쪽은 종료 시점의 무작위성이 더해지므로 분산이 할인한 합보다 작아지지 않는다. 퍼텐셜로 바꾼 합은 식 (9)에 따라 궤적마다 $\Phi(s_0)=1$만큼 작고, 자른 지점의 $\gamma^{80}\Phi(s_{80})$만 차이로 남는다.

## 부호와 첨자에서 답이 달라지는 곳

- **보상의 첨자.** 이 글의 $r_t$는 Sutton과 Barto의 $R_{t+1}$이다. 두 표기를 섞어 $\sum_t\gamma^{t+1}r_t$로 더하면 할인이 한 번 더 들어가 로봇 예의 $J$가 $6.875$에서 $5.5$로 줄어든다.
- **방문분포의 정규화.** 어떤 글은 $d^\pi$를 합이 $1$이 되게 정의한다. 그 정의를 식 (6)에 그대로 넣으면 $(1-\gamma)J=1.375$가 나온다. 정규화한 분포를 쓰면 앞에 $1/(1-\gamma)$를 붙여야 한다.
- **상태를 스텝마다 똑같이 세기.** 긴 궤적에서 모은 상태를 가중치 없이 세면 로봇 예의 비율은 정상분포 $(2/3,1/3)$에 가까워진다. $(1-\gamma)d^\pi=(3/4,1/4)$와 다른 분포다. 할인된 분포가 필요하면 시점 $t$의 표본에 $\gamma^t$를 곱해야 한다.
- **시간 제한과 종료.** 시뮬레이터가 최대 길이에서 에피소드를 끊은 것은 흡수 상태에 들어간 것과 다르다. 원래 과제가 계속된다면 끊긴 뒤의 보상은 $0$이 아니다. 로봇 예를 세 스텝에서 끊고 종료로 취급하면 $6.875$ 대신 $3.88$을 배운다.
- **마지막 상태의 퍼텐셜.** 식 (9)의 $\gamma^T\Phi(s_T)$는 에피소드가 유한하면 사라지지 않는다. 종료 상태에서 $\Phi=0$으로 두지 않으면 어떤 상태에서 끝났는지에 따라 정책의 순서가 바뀔 수 있다.
- **퍼텐셜 차이의 할인율.** $\gamma\Phi(s')-\Phi(s)$에서 $\gamma$를 빼면 이웃한 항이 지워지지 않고 $(1-\gamma)\gamma^t\Phi(s_{t+1})$이 매 스텝 남는다. 이 합은 정책에 의존한다.

## 리뷰 네 편에서 쓰이는 자리

- [π*0.6: a VLA That Learns From Experience](/posts/0-6-a-vla-that-learns-from-experience/): 식 (5)의 보상을 할인 없이 끝까지 더해 성공은 $-(T-t)$, 실패는 $-(T-t)-C_{\text{fail}}$인 수익을 만들고, 가치 함수가 이 수익의 분포를 예측한다.
- [TD-MPC2](/posts/td-mpc2-scalable-robust-world-models-for-continu/): 식 (7)에서 할인율을 $1-5/T$로 두고 $[0.95,0.995]$로 잘라, 자르기 전의 유효 지평 $1/(1-\gamma)$이 에피소드 길이의 5분의 1인 $T/5$가 되게 한다. $T=500$이면 $\gamma=0.99$다.
- [Demystifying Reinforcement Learning Post-Training of Language Models](/posts/demystifying-reinforcement-learning-post-trainin/): 토큰 생성을 유한 지평 MDP로 적는다. 상태는 프롬프트와 지금까지의 토큰, 전이는 토큰을 뒤에 붙이는 결정적 단계이고 보상은 시퀀스 끝에만 있다. 전이 확률이 $1$이므로 식 (3)에서 프롬프트의 확률과 정책의 곱만 남는다. 이 리뷰의 sparse 보상과 dense 보상은 최적 응답부터 달라서, 최적 정책을 보존하는 보상 변형에 해당하지 않는다.
- [Learning Latent Dynamics for Planning from Pixels](/posts/latent-dynamics-for-planning-from-pixels/): 식 (3)의 인코더 $q(s_t\mid o_{\le t},a_{<t})$가 과거의 관측과 행동으로 현재 상태를 추정하는 필터링 사후분포이며, 이 글의 믿음 상태를 신경망으로 근사한 것에 해당한다.

## 참고문헌

- Richard S. Sutton, Andrew G. Barto, *Reinforcement Learning: An Introduction, 2nd ed.*, MIT Press 2018. <https://openlibrary.org/books/OL27372328M>
- Martin L. Puterman, *Markov Decision Processes*, Wiley Series in Probability and Statistics 1994. <https://doi.org/10.1002/9780470316887>
