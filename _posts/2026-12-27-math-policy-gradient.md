---
title: "벨만 방정식에서 정책 경사, PPO, DPO까지"
date: 2026-12-27 09:25:00 +0900
categories:
  - AI
  - Math
tags: [math, reinforcement-learning, policy-gradient, ppo, dpo, grpo]
description: "벨만 방정식과 축약사상에서 출발해 정책 경사 정리, GAE, PPO 클리핑, GRPO 기준선, KL 벌점의 최적 정책과 DPO 손실까지 한 줄씩 유도한다."
permalink: /posts/math-policy-gradient/
math: true
---

[DeepSeek-R1 리뷰](/posts/deepseek-r1-incentivizes-reasoning-in-llms-throu/)의 GRPO 목적함수에는 확률비 $\pi_{\boldsymbol{\theta}}/\pi_{\text{old}}$, $\min$과 $\mathrm{clip}$, 그룹 평균을 뺀 보상 $A_i$, KL 벌점이 한 줄에 모여 있다. [DPO 리뷰](/posts/direct-preference-optimization-your-language-mod/)의 손실에는 보상도 가치함수도 없고 두 응답의 로그비만 시그모이드 안에 남는다. 생김새는 다르지만 두 식은 모두 기대 보상을 최대화하는 문제에서 나온다.

이 글은 그 사이를 순서대로 잇는다. 가치함수가 만족하는 벨만 방정식에서 정책 경사 정리를 얻고, 기준선과 확률비를 더해 PPO와 GRPO에 도달한다. 이어서 KL 벌점이 붙은 보상의 최적 정책을 구하고, 그 식을 뒤집어 DPO 손실을 얻는다.

상태, 행동, 보상 같은 말이 처음이면 [강화학습의 문제 설정](/posts/math-rl-mdp/)부터 읽는 편이 쉽다. 벨만 방정식을 작은 예로 천천히 따라가는 글은 [가치함수와 벨만 방정식](/posts/math-rl-dynamic-programming/)이다.

## 가치함수와 벨만 방정식

상태 집합과 행동 집합이 유한한 마르코프 결정 과정(Markov decision process, MDP)을 생각한다. 구성 요소는 다음과 같다.

- 초기 상태 분포 $p_0(s)$와 전이 확률 $P(s'\mid s,a)$
- 유계인 보상 $r(s,a)$. $t$시점의 보상을 $r_t=r(s_t,a_t)$로 줄여 쓴다
- 할인율 $\gamma\in[0,1)$
- 시간에 따라 변하지 않는 정책 $\pi(a\mid s)$

할인된 수익은 $G_t=\sum_{k=0}^{\infty}\gamma^k r_{t+k}$다. 보상이 유계이고 $\gamma<1$이므로 이 급수는 절대수렴하고, 기댓값과 합의 순서를 바꿀 수 있다. **가치함수** $V^\pi$, **행동가치함수** $Q^\pi$, **어드밴티지** $A^\pi$는 다음과 같이 정의한다.

$$
\begin{aligned}
V^\pi(s)&=\mathbb{E}_\pi[G_t\mid s_t=s]\\
Q^\pi(s,a)&=\mathbb{E}_\pi[G_t\mid s_t=s,\,a_t=a]\\
A^\pi(s,a)&=Q^\pi(s,a)-V^\pi(s)
\end{aligned}
$$

$Q^\pi(s,a)$는 지금 $a$를 고르고 그 뒤로 $\pi$를 따를 때의 값이다. $a$를 $\pi$로 평균하면 $V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$이므로, 어드밴티지의 정책 평균은 0이다.

수익의 정의에서 첫 항을 떼면 $G_t=r_t+\gamma G_{t+1}$이다. 이 식을 $Q^\pi$에 넣는다.

$$
\begin{aligned}
Q^\pi(s,a)
&=r(s,a)+\gamma\,\mathbb{E}_\pi[G_{t+1}\mid s,a]
&&\text{(선형성)}\\
&=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\,
\mathbb{E}_\pi[G_{t+1}\mid s,a,s']
&&\text{(}s'\text{로 조건화)}\\
&=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\,V^\pi(s')
&&\text{(마르코프성)}
\end{aligned}
$$

마지막 줄은 $s_{t+1}=s'$가 주어지면 그 이후의 수익이 $s,a$와 무관하다는 성질을 썼다. 양변을 $\pi(a\mid s)$로 평균하면 **벨만 방정식**이 된다.

$$
V^\pi(s)=\sum_a\pi(a\mid s)\Big[r(s,a)
+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\Big]
\tag{1}
$$

상태마다 값을 하나씩 모은 벡터를 $\mathbf{v}$라 하고 $\mathbf{r}_\pi(s)=\sum_a\pi(a\mid s)r(s,a)$, $\mathbf{P}_\pi(s,s')=\sum_a\pi(a\mid s)P(s'\mid s,a)$로 두면 식 (1)은 선형 연립방정식이다.

$$
\mathbf{v}=\mathbf{r}_\pi+\gamma\mathbf{P}_\pi\mathbf{v}
\quad\Longrightarrow\quad
\mathbf{v}=(\mathbf{I}-\gamma\mathbf{P}_\pi)^{-1}\mathbf{r}_\pi
$$

$\mathbf{P}_\pi$는 각 행의 합이 1인 확률행렬이라 고윳값의 크기가 1 이하다. $\gamma<1$이면 $\mathbf{I}-\gamma\mathbf{P}_\pi$의 고윳값은 0이 될 수 없고 역행렬이 존재한다.

### 반복 대입이 수렴하는 이유

벨만 방정식의 우변을 연산자 $\mathcal{T}^\pi\mathbf{v}=\mathbf{r}_\pi+\gamma\mathbf{P}_\pi\mathbf{v}$로 본다. 최대 노름 $\lVert\mathbf{v}\rVert_\infty=\max_s\lvert v(s)\rvert$에서 두 벡터 $\mathbf{u},\mathbf{v}$의 거리가 어떻게 변하는지 계산한다.

$$
\begin{aligned}
\lvert(\mathcal{T}^\pi\mathbf{u}-\mathcal{T}^\pi\mathbf{v})(s)\rvert
&=\gamma\,\Big\lvert\sum_{s'}\mathbf{P}_\pi(s,s')\,(u-v)(s')\Big\rvert
&&\text{(}\mathbf{r}_\pi\text{ 소거)}\\
&\le\gamma\sum_{s'}\mathbf{P}_\pi(s,s')\,\lvert(u-v)(s')\rvert
&&\text{(삼각부등식)}\\
&\le\gamma\,\lVert\mathbf{u}-\mathbf{v}\rVert_\infty
&&\text{(행의 합 1)}
\end{aligned}
$$

한 번 적용할 때마다 거리가 $\gamma$배 이하로 줄어드는 **축약사상**이다. $V^\pi$는 $\mathcal{T}^\pi$의 고정점이므로 $\mathbf{u}=\mathbf{v}_k$, $\mathbf{v}=V^\pi$를 넣고 반복하면 $\lVert\mathbf{v}_k-V^\pi\rVert_\infty\le\gamma^k\lVert\mathbf{v}_0-V^\pi\rVert_\infty$를 얻는다. 고정점이 둘이면 둘 사이 거리가 자기 자신의 $\gamma$배 이하여야 하므로 거리는 0이고, 고정점은 하나뿐이다.

정책을 고정하지 않고 최댓값을 취하는 연산자도 같은 성질을 가진다.

$$
(\mathcal{T}^*\mathbf{v})(s)=\max_a\Big[r(s,a)
+\gamma\sum_{s'}P(s'\mid s,a)v(s')\Big]
$$

두 함수 $f,g$에 대해 $f(a)\le g(a)+\max_b\lvert f(b)-g(b)\rvert$다. 양변에 $\max_a$를 취하고 $f,g$를 바꾼 식과 합치면 $\lvert\max f-\max g\rvert\le\max\lvert f-g\rvert$가 된다. 대괄호 안의 두 식에 이를 적용하면 보상은 소거되고 앞의 계산이 그대로 이어져 $\mathcal{T}^*$도 $\gamma$-축약이다. 유한 차원 공간은 완비이므로 바나흐 고정점 정리에 따라 고정점 $V^*$가 하나 존재한다.

$V^*$가 최적 가치인 이유는 두 단계로 확인한다. 먼저 평균은 최댓값 이하이므로 임의의 $\pi$에서 $V^\pi=\mathcal{T}^\pi V^\pi\le\mathcal{T}^*V^\pi$다. $\mathcal{T}^*$는 성분별 순서를 보존하므로 반복해서 적용하면 $V^\pi\le(\mathcal{T}^*)^nV^\pi\to V^*$가 된다. 다음으로 각 상태에서 최댓값을 내는 행동만 고르는 정책 $\pi^*$는 $\mathcal{T}^{\pi^*}V^*=\mathcal{T}^*V^*=V^*$를 만족한다. 고정점의 유일성에서 $V^{\pi^*}=V^*$다.

$\gamma=1$이면 이 논증은 쓸 수 없다. 언어모델의 강화학습처럼 길이가 $H$로 유한한 문제에서는 같은 상태라도 남은 단계 수에 따라 가치가 달라지므로 시점 첨자를 붙인다. 마지막 단계 뒤의 값을 0으로 두고 뒤에서부터 계산한다.

$$
\begin{aligned}
V_H^\pi(s)&=0\\
V_t^\pi(s)&=\sum_a\pi(a\mid s)\Big[r(s,a)
+\gamma\sum_{s'}P(s'\mid s,a)V_{t+1}^\pi(s')\Big]
\end{aligned}
$$

유한 번의 대입으로 끝나므로 $\gamma=1$에서도 값이 정해진다. 언어모델에서는 상태가 프롬프트와 지금까지 생성한 토큰열이라 시점 $t$가 상태에 이미 들어 있고, 첨자 없이 $V^\pi(s)$로 써도 된다.

## 정책 경사 정리의 유도

정책이 매개변수 $\boldsymbol{\theta}$를 가진다고 하자. 목적함수는 초기 상태에서 본 가치의 평균이다.

$$
J(\boldsymbol{\theta})=\sum_s p_0(s)\,V^{\pi_{\boldsymbol{\theta}}}(s)
$$

조건은 세 가지다. $\pi_{\boldsymbol{\theta}}(a\mid s)$는 $\boldsymbol{\theta}$에 대해 미분 가능하고, 모든 $s,a$에서 $\pi_{\boldsymbol{\theta}}(a\mid s)>0$이며, $p_0,P,r$은 $\boldsymbol{\theta}$에 의존하지 않는다. 이때 $(\mathbf{I}-\gamma\mathbf{P}_\pi)^{-1}\mathbf{r}_\pi$가 미분 가능한 성분들의 유리식이므로 $V^\pi$도 미분 가능하다. 아래에서 $\pi$는 $\pi_{\boldsymbol{\theta}}$, $\nabla$는 $\boldsymbol{\theta}$에 대한 기울기다.

$V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$를 곱의 미분으로 전개한다.

$$
\begin{aligned}
\nabla V^\pi(s)
&=\sum_a\big[\nabla\pi(a\mid s)\,Q^\pi(s,a)
+\pi(a\mid s)\,\nabla Q^\pi(s,a)\big]\\
\nabla Q^\pi(s,a)
&=\gamma\sum_{s'}P(s'\mid s,a)\,\nabla V^\pi(s')
\end{aligned}
$$

둘째 줄은 $r$과 $P$가 $\boldsymbol{\theta}$와 무관하다는 조건을 썼다. $\mathbf{g}(s)=\sum_a\nabla\pi(a\mid s)Q^\pi(s,a)$로 두고 둘째 줄을 첫 줄에 넣으면 기울기에 대한 벨만 방정식이 나온다.

$$
\nabla V^\pi(s)=\mathbf{g}(s)
+\gamma\sum_{s'}\mathbf{P}_\pi(s,s')\,\nabla V^\pi(s')
$$

우변의 $\nabla V^\pi(s')$에 같은 식을 $n$번 대입한다. $\mathbf{P}_\pi$를 $t$번 곱한 행렬의 성분은 $s$에서 출발해 $t$단계 뒤 $x$에 있을 확률이다.

$$
\begin{aligned}
\nabla V^\pi(s)
&=\sum_{t=0}^{n-1}\gamma^t\sum_x\Pr(s_t=x\mid s_0=s)\,\mathbf{g}(x)\\
&\quad+\gamma^n\sum_x\Pr(s_n=x\mid s_0=s)\,\nabla V^\pi(x)
\end{aligned}
$$

상태가 유한하므로 고정된 $\boldsymbol{\theta}$에서 $\nabla V^\pi$는 유계이고, 둘째 줄은 $n\to\infty$에서 0으로 간다. $s$를 $p_0$로 평균하고 할인된 방문 가중치를 정의한다.

$$
d^\pi(s)=\sum_{t=0}^{\infty}\gamma^t\Pr(s_t=s),
\qquad \sum_s d^\pi(s)=\frac{1}{1-\gamma}
$$

합이 1이 아니므로 $d^\pi$는 정규화된 확률분포가 아니다. 정책의 확률이 양수이므로 $\nabla\pi=\pi\,\nabla\log\pi$로 바꾸면 **정책 경사 정리**가 된다.

$$
\begin{aligned}
\nabla J
&=\sum_s d^\pi(s)\sum_a\nabla\pi(a\mid s)\,Q^\pi(s,a)\\
&=\sum_s d^\pi(s)\sum_a\pi(a\mid s)\,
Q^\pi(s,a)\,\nabla\log\pi(a\mid s)\\
&=\mathbb{E}_{\pi}\Big[\sum_{t=0}^{\infty}\gamma^t\,
Q^\pi(s_t,a_t)\,\nabla\log\pi(a_t\mid s_t)\Big]
\end{aligned}
\tag{2}
$$

정책을 바꾸면 방문하는 상태의 분포도 바뀌지만, 식 (2)에는 $\nabla d^\pi$가 없다. 그 효과는 $\nabla V^\pi(s')$를 펼치는 과정에서 이미 $d^\pi$와 $Q^\pi$ 안으로 들어갔다. 환경의 전이 확률을 몰라도 궤적만 뽑을 수 있으면 추정할 수 있다는 점이 이 식의 쓸모다.

궤적 전체의 확률에서 출발해도 같은 결과를 얻는다. [몬테카를로 추정과 중요도 표집, 재매개변수화 기울기](/posts/math-monte-carlo-gradient/)의 로그미분 추정량을 길이 $H$인 궤적 $\tau$에 쓰면 $\nabla\mathbb{E}[R(\tau)]=\mathbb{E}[R(\tau)\nabla\log p(\tau)]$다. $\log p(\tau)$에서 $\boldsymbol{\theta}$에 의존하는 항은 $\sum_t\log\pi(a_t\mid s_t)$뿐이다. $k<t$인 과거 보상 $r_k$는 $s_t$까지의 기록이 주어지면 상수이고 $\sum_a\nabla\pi(a\mid s_t)=\nabla 1=\mathbf{0}$이므로, 곱의 기댓값이 0이다. 남는 것은 $t$ 이후의 보상이다.

$$
\nabla J_H=\mathbb{E}_{\pi}\Big[\sum_{t=0}^{H-1}\gamma^t\,
\Big(\sum_{k=t}^{H-1}\gamma^{k-t}r_k\Big)\,
\nabla\log\pi(a_t\mid s_t)\Big]
\tag{3}
$$

괄호 안을 $s_t,a_t$로 조건화해 평균하면 남은 구간의 $Q$가 되어 식 (2)와 같은 꼴이다. 길이가 유한하면 $\gamma=1$에서도 성립한다.

## 기준선과 어드밴티지, GAE

행동에 의존하지 않는 함수 $b(s)$를 $Q^\pi$에서 빼도 기울기는 변하지 않는다.

$$
\sum_a\pi(a\mid s)\,b(s)\,\nabla\log\pi(a\mid s)
=b(s)\,\nabla\sum_a\pi(a\mid s)=\mathbf{0}
$$

$b=V^\pi$로 고르면 식 (2)의 $Q^\pi$가 $A^\pi$로 바뀐다.

$$
\nabla J=\mathbb{E}_{\pi}\Big[\sum_{t=0}^{\infty}\gamma^t\,
A^\pi(s_t,a_t)\,\nabla\log\pi(a_t\mid s_t)\Big]
\tag{4}
$$

평균은 같지만 분산은 달라진다. 상태 하나, 단계 하나인 문제에서 기울기의 한 성분을 $u=\partial\log\pi(a)/\partial\theta_j$로 쓰면 추정량 $u(Q-b)$의 분산은 다음과 같다.

$$
\operatorname{Var}[u(Q-b)]
=\mathbb{E}[u^2(Q-b)^2]-\big(\mathbb{E}[uQ]\big)^2
$$

둘째 항은 $\mathbb{E}[u]=0$ 때문에 $b$와 무관하다. 첫 항을 $b$로 미분해 0으로 두면 $-2\,\mathbb{E}[u^2(Q-b)]=0$이고, $\mathbb{E}[u^2]>0$일 때 최소점은 다음과 같다.

$$
b^*=\frac{\mathbb{E}[u^2Q]}{\mathbb{E}[u^2]}
$$

$u^2$과 $Q$가 상관이 없으면 $b^*=\mathbb{E}[Q]=V$다. 일반적으로 $V$는 분산을 최소로 만드는 기준선이 아니지만, 추정하기 쉽고 보상의 공통 크기를 제거해 주므로 널리 쓰인다.

### TD 오차를 지수적으로 더하기

실제로는 $A^\pi$를 모르고 가치함수의 근사 $V$만 있다. 한 단계 차이인 TD 오차를 정의한다.

$$
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)
$$

$V=V^\pi$이면 $\mathbb{E}[\delta_t\mid s_t,a_t]=Q^\pi(s_t,a_t)-V^\pi(s_t)=A^\pi(s_t,a_t)$다. $k$단계의 TD 오차를 할인해 더하면 중간의 $V$가 차례로 지워진다.

$$
\begin{aligned}
\hat{A}_t^{(k)}
&=\sum_{l=0}^{k-1}\gamma^l\delta_{t+l}\\
&=\sum_{l=0}^{k-1}\gamma^l r_{t+l}
+\sum_{l=0}^{k-1}\big[\gamma^{l+1}V(s_{t+l+1})-\gamma^lV(s_{t+l})\big]\\
&=\sum_{l=0}^{k-1}\gamma^l r_{t+l}+\gamma^kV(s_{t+k})-V(s_t)
\end{aligned}
$$

$k$가 작으면 $V$의 오차에 의존하고, 크면 많은 보상의 잡음이 들어온다. GAE(generalized advantage estimation)는 $0\le\lambda<1$로 모든 $k$를 섞는다.

$$
\begin{aligned}
\hat{A}_t
&=(1-\lambda)\sum_{k=1}^{\infty}\lambda^{k-1}\hat{A}_t^{(k)}\\
&=(1-\lambda)\sum_{l=0}^{\infty}\gamma^l\delta_{t+l}
\sum_{k=l+1}^{\infty}\lambda^{k-1}
&&\text{(합의 순서 교환)}\\
&=\sum_{l=0}^{\infty}(\gamma\lambda)^l\,\delta_{t+l}
&&\text{(등비급수)}
\end{aligned}
\tag{5}
$$

둘째 줄에서 $\delta_{t+l}$은 $k\ge l+1$인 항에만 들어 있다는 점을, 셋째 줄에서 안쪽 합이 $\lambda^l/(1-\lambda)$라는 점을 썼다. $V$가 유계이면 $\delta$도 유계라 급수가 절대수렴하고 순서를 바꿀 수 있다. 계산은 뒤에서부터 $\hat{A}_t=\delta_t+\gamma\lambda\hat{A}_{t+1}$로 한다.

양 끝은 익숙한 식이다. $\lambda=0$이면 $\delta_t$이고, 식 (5)의 마지막 줄에 $\lambda=1$을 넣으면 $G_t-V(s_t)$다. $\lambda=1$에서 $V$는 상태에만 의존하는 기준선으로 남으므로 $V$가 부정확해도 기울기의 평균은 맞다. $\lambda<1$에서는 $V\ne V^\pi$일 때 일반적으로 편향이 생긴다. $V=V^\pi$이면 $l\ge1$에서 $\mathbb{E}[\delta_{t+l}\mid s_t,a_t]=0$이므로 어떤 $\lambda$를 써도 평균은 $A^\pi(s_t,a_t)$다.

TD 오차가 어디서 나오는지는 [몬테카를로와 TD](/posts/math-rl-monte-carlo-td/)에서 다룬다.

## 중요도비와 PPO 클리핑, GRPO의 그룹 기준선

식 (4)의 기댓값은 현재 정책이 만든 궤적에 대한 것이다. 한 번 뽑은 궤적으로 여러 번 갱신하려면 이전 정책 $\pi_{\text{old}}$의 표본으로 새 정책 $\pi$를 평가하는 식이 필요하다. 새 정책의 궤적 위에서 이전 정책의 어드밴티지를 더해 본다. $\delta$를 더할 때와 같은 소거가 일어난다.

$$
\begin{aligned}
\mathbb{E}_{\pi}\Big[\sum_t\gamma^tA^{\text{old}}(s_t,a_t)\Big]
&=\mathbb{E}_{\pi}\Big[\sum_t\gamma^t
\big(r_t+\gamma V^{\text{old}}(s_{t+1})-V^{\text{old}}(s_t)\big)\Big]\\
&=\mathbb{E}_{\pi}\big[G_0-V^{\text{old}}(s_0)\big]\\
&=J(\pi)-J(\pi_{\text{old}})
\end{aligned}
$$

첫 줄의 괄호 안은 표본마다 $A^{\text{old}}(s_t,a_t)$와 같은 것이 아니라, $s_t,a_t$가 주어졌을 때의 조건부 기댓값이 $A^{\text{old}}(s_t,a_t)$다. 전이 확률은 정책과 무관하므로 $\pi$의 궤적에서도 이 관계가 성립하고, 바깥 기댓값을 취하면 양변이 같다. 둘째 줄은 이웃한 $V^{\text{old}}$ 항의 소거를, 마지막 줄은 $s_0$의 분포가 정책과 무관하다는 점을 썼다. 방문 가중치로 고쳐 쓰면 정확한 등식이다.

$$
J(\pi)-J(\pi_{\text{old}})
=\sum_s d^{\pi}(s)\sum_a\pi(a\mid s)\,A^{\text{old}}(s,a)
\tag{6}
$$

$d^{\pi}$는 새 정책을 굴려야 알 수 있다. 이를 $d^{\text{old}}$로 바꾸고, 행동의 합은 [중요도 표집](/posts/math-monte-carlo-gradient/)으로 옮긴다. $\pi_{\boldsymbol{\theta}}(a\mid s)>0$인 곳에서 $\pi_{\text{old}}(a\mid s)>0$이어야 한다.

$$
L(\boldsymbol{\theta})
=\sum_s d^{\text{old}}(s)\sum_a\pi_{\text{old}}(a\mid s)\,
\rho\,A^{\text{old}}(s,a),
\qquad
\rho=\frac{\pi_{\boldsymbol{\theta}}(a\mid s)}{\pi_{\text{old}}(a\mid s)}
$$

PPO 논문은 이 비를 $r_t(\theta)$로 쓰지만 여기서는 보상과 겹치지 않게 $\rho$로 쓴다. $\nabla\rho=\rho\,\nabla\log\pi_{\boldsymbol{\theta}}$이고 $\boldsymbol{\theta}=\boldsymbol{\theta}_{\text{old}}$에서 $\rho=1$이므로, 그 점에서 $\nabla L$은 식 (4)의 $\nabla J$와 같다. 정책이 멀어지면 $d^{\pi}$를 $d^{\text{old}}$로 바꾼 오차가 커진다. $\rho$는 상태가 주어졌을 때의 행동 분포만 보정하고 상태 분포는 보정하지 않는다.

### 클리핑이 끄는 기울기와 남기는 기울기

PPO는 표본마다 다음 값을 쓴다. $0<\epsilon<1$이다.

$$
\ell(\rho,A)=\min\big(\rho A,\ \mathrm{clip}(\rho,1-\epsilon,1+\epsilon)\,A\big)
\tag{7}
$$

$A>0$이면 $A$를 밖으로 꺼낼 때 $\min$이 유지된다. $\rho<1-\epsilon$에서 클립된 값 $1-\epsilon$은 $\rho$보다 크므로 $\min$은 $\rho$를 고르고, 구간 안에서는 둘이 같으며, $\rho>1+\epsilon$에서만 $1+\epsilon$이 선택된다. $A<0$이면 음수를 꺼내면서 $\min$이 $\max$로 바뀌고 같은 논리가 반대쪽에 적용된다.

$$
\ell(\rho,A)=
\begin{cases}
A\,\min(\rho,\,1+\epsilon) & (A>0)\\
A\,\max(\rho,\,1-\epsilon) & (A<0)
\end{cases}
$$

$\nabla\rho=\rho\nabla\log\pi_{\boldsymbol{\theta}}$를 쓰면 기울기는 $\rho A\,\nabla\log\pi_{\boldsymbol{\theta}}$이거나 0이다. 꺾이는 점 $\rho=1\pm\epsilon$은 제외한다.

| $A$의 부호 | $\rho<1-\epsilon$ | $1-\epsilon<\rho<1+\epsilon$ | $\rho>1+\epsilon$ |
|---|---|---|---|
| $A>0$ | 기울기 유지 | 기울기 유지 | 0 |
| $A<0$ | 0 | 기울기 유지 | 기울기 유지 |

기울기가 꺼지는 것은 좋은 행동의 확률이 이미 충분히 올랐거나, 나쁜 행동의 확률이 이미 충분히 내려간 경우다. 좋은 행동의 확률이 잘못 내려간 칸($A>0$, $\rho<1-\epsilon$)에서는 되돌리는 기울기가 살아 있다. $\mathrm{clip}$만 쓰고 $\min$을 빼면 이 복구 신호까지 사라진다.

클리핑은 $\rho$를 구간 안에 가두는 제약이 아니다. 구간을 벗어난 표본의 기울기가 0이 될 뿐이고, 다른 표본의 기울기나 옵티마이저의 모멘텀으로 $\rho$는 더 멀어질 수 있다.

### 그룹 평균을 기준선으로 쓸 때

언어모델에서 응답 전체를 행동 하나로 보면 문제는 한 단계로 끝난다. 상태는 질문 $q$이고 그 분포는 정책과 무관하므로 식 (6)에서 $d^{\pi}$를 바꾸는 근사가 필요 없다. 남는 과제는 $V(q)$의 추정이다. GRPO는 가치 네트워크를 두지 않고 같은 질문에서 뽑은 출력 $o_1,\dots,o_G$의 보상으로 기준선을 만든다.

$$
A_i=\frac{r_i-\bar{r}}{\mathrm{std}(r_1,\dots,r_G)},
\qquad \bar{r}=\frac{1}{G}\sum_{j=1}^{G}r_j
$$

그룹 평균 $\bar{r}$에는 $r_i$ 자신이 들어 있어 행동에 의존한다. 앞의 기준선 증명을 그대로 쓸 수 없으므로 기댓값을 직접 계산한다. $\mathbf{u}_i=\nabla\log\pi(o_i\mid q)$라 하고, 출력들이 $q$가 주어졌을 때 독립이며 $\boldsymbol{\theta}=\boldsymbol{\theta}_{\text{old}}$라고 둔다.

$$
\begin{aligned}
\mathbb{E}[(r_i-\bar{r})\,\mathbf{u}_i]
&=\Big(1-\frac{1}{G}\Big)\mathbb{E}[r_i\mathbf{u}_i]
-\frac{1}{G}\sum_{j\ne i}\mathbb{E}[r_j\mathbf{u}_i]
&&\text{(}\bar{r}\text{ 분리)}\\
&=\Big(1-\frac{1}{G}\Big)\mathbb{E}[r_i\mathbf{u}_i]
-\frac{1}{G}\sum_{j\ne i}\mathbb{E}[r_j]\,\mathbb{E}[\mathbf{u}_i]
&&\text{(독립)}\\
&=\frac{G-1}{G}\,\nabla J_q
&&\text{(}\mathbb{E}[\mathbf{u}_i]=\mathbf{0}\text{)}
\end{aligned}
\tag{8}
$$

$J_q=\mathbb{E}_{o\sim\pi}[r(q,o)]$는 질문 $q$의 기대 보상이다. 평균만 뺀 추정량은 방향이 맞고 크기만 $(G-1)/G$배다. 자기 자신을 뺀 나머지의 평균을 기준선으로 쓰면 $r_i-\bar{r}_{-i}=\frac{G}{G-1}(r_i-\bar{r})$이므로 이 배율도 없어진다.

표준편차로 나누는 단계는 성질이 다르다. 분모도 표본에 따라 변하는 확률변수라서, 나눈 뒤의 기댓값은 일반적으로 $\nabla J_q$에 비례하지 않는다. $G=2$이고 두 보상이 다르면 $A_i$는 보상 차이의 크기와 상관없이 $+1$과 $-1$이 된다. 차이의 크기 대신 그룹 안의 상대 위치가 신호로 남는다.

보상이 $(1,0,0,0)$인 그룹을 계산하면 평균은 $0.25$, 분산은 $0.25\times0.75=0.1875$, 표준편차는 $0.4330$이다. 정답의 $A_i$는 $0.75/0.4330=1.7321$, 오답은 $-0.25/0.4330=-0.5774$다. 분산을 $G-1$로 나누는 표본 표준편차는 $0.5$이고, 이때 값은 $1.5$와 $-0.5$다.

PPO가 정책의 변화를 제한하는 근거는 [성능 차이 보조정리에서 TRPO와 PPO까지](/posts/math-rl-trust-region/)에서, 그룹 평균과 표준편차가 기울기의 크기를 바꾸는 정도는 [추론 모델과 확산 모델의 강화학습](/posts/math-rl-generative/)에서 유도한다.

## KL 벌점이 붙은 보상의 최적 정책과 DPO 손실

이제 응답 $y$ 하나를 행동으로 보고 기준 정책 $\pi_{\text{ref}}$에서 멀어지는 비용을 넣는다. 고정된 프롬프트 $x$에서 다음을 최대화한다.

$$
F(\pi)=\mathbb{E}_{y\sim\pi}[r(x,y)]
-\beta\,D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\,\Vert\,\pi_{\text{ref}}(\cdot\mid x)\big)
\tag{9}
$$

$\beta>0$이고, 응답 집합은 유한하며 $\pi_{\text{ref}}(y\mid x)>0$이라고 둔다. 응답이 가산 무한이어도 아래의 $Z(x)$가 유한하고 관련 기댓값이 유한하면 대입 논증은 그대로 통한다. 이하에서 $x$ 조건은 식이 길 때 생략한다.

먼저 해의 모양을 찾는다. 합이 1이라는 제약에 승수 $\nu$를 붙여 $\pi(y)$로 미분한다. 제약이 있는 최적화의 일반론은 [라그랑주 쌍대와 KKT 조건](/posts/math-convex-duality/)에 있다.

$$
\begin{aligned}
0&=r(y)-\beta\Big(\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}+1\Big)-\nu\\
\pi(y)&=\pi_{\text{ref}}(y)\,e^{r(y)/\beta}\cdot e^{-1-\nu/\beta}
\end{aligned}
$$

둘째 인자는 $y$와 무관하므로 합이 1이 되도록 정하면 된다.

$$
\pi^*(y\mid x)=\frac{\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}}{Z(x)},
\qquad
Z(x)=\sum_y\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}
\tag{10}
$$

이 점이 전역 최댓값인지는 대입으로 확인한다. 식 (10)에 로그를 취하면 $r=\beta\log(\pi^*/\pi_{\text{ref}})+\beta\log Z$다. 이를 식 (9)에 넣는다.

$$
\begin{aligned}
F(\pi)
&=\beta\,\mathbb{E}_{\pi}\Big[\log\frac{\pi^*}{\pi_{\text{ref}}}
-\log\frac{\pi}{\pi_{\text{ref}}}\Big]+\beta\log Z(x)
&&\text{(}r\text{ 대입)}\\
&=\beta\log Z(x)-\beta\,D_{\mathrm{KL}}(\pi\,\Vert\,\pi^*)
&&\text{(}\pi_{\text{ref}}\text{ 소거)}
\end{aligned}
\tag{11}
$$

[KL 발산은 0 이상이고 두 분포가 같을 때만 0](/posts/math-kl-divergence/)이므로 최댓값은 $\beta\log Z(x)$이고 $\pi=\pi^*$에서만 달성된다. $\beta$가 크면 $e^{r/\beta}$의 차이가 줄어 $\pi_{\text{ref}}$에 가까워지고, 작으면 보상이 큰 응답에 확률이 몰린다. $\pi_{\text{ref}}$가 균등하면 식 (10)은 [온도](/posts/math-softmax-temperature/)가 $\beta$인 소프트맥스다.

### 보상을 정책으로 바꿔 쓰기

사람의 선호를 Bradley-Terry 모델로 둔다. $y_w$가 $y_l$보다 선호될 확률은 보상의 지수값에 비례하고, 분자로 분모를 나누면 시그모이드 $\sigma(h)=1/(1+e^{-h})$가 된다.

$$
\begin{aligned}
P(y_w\succ y_l\mid x)
&=\frac{e^{r(x,y_w)}}{e^{r(x,y_w)}+e^{r(x,y_l)}}\\
&=\sigma\big(r(x,y_w)-r(x,y_l)\big)
\end{aligned}
$$

식 (10)을 뒤집은 $r=\beta\log(\pi^*/\pi_{\text{ref}})+\beta\log Z(x)$를 두 응답에 각각 넣고 뺀다. $Z(x)$는 $y$에 의존하지 않으므로 사라진다.

$$
r(x,y_w)-r(x,y_l)
=\beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
-\beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}
$$

모든 응답에 대한 합인 $Z(x)$를 계산할 필요가 없어졌다. 미지의 $\pi^*$ 자리에 학습할 $\pi_{\boldsymbol{\theta}}$를 놓고 관찰된 선호의 음의 로그우도를 쓰면 DPO 손실이다.

$$
\begin{aligned}
h_{\boldsymbol{\theta}}
&=\beta\log\frac{\pi_{\boldsymbol{\theta}}(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
-\beta\log\frac{\pi_{\boldsymbol{\theta}}(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\\
\mathcal{L}_{\mathrm{DPO}}(\boldsymbol{\theta})
&=-\mathbb{E}_{(x,y_w,y_l)}\big[\log\sigma(h_{\boldsymbol{\theta}})\big]
\end{aligned}
\tag{12}
$$

$\sigma'(h)=\sigma(h)\sigma(-h)$이므로 $\frac{d}{dh}\log\sigma(h)=\sigma(-h)$다. $\pi_{\text{ref}}$는 고정이라 기울기에는 학습 정책의 항만 남는다.

$$
\nabla\mathcal{L}_{\mathrm{DPO}}
=-\mathbb{E}\Big[\beta\,\sigma(-h_{\boldsymbol{\theta}})\,
\nabla\log\frac{\pi_{\boldsymbol{\theta}}(y_w\mid x)}{\pi_{\boldsymbol{\theta}}(y_l\mid x)}\Big]
\tag{13}
$$

이미 선호 순서를 크게 맞힌 쌍은 $h$가 커서 가중치 $\sigma(-h)$가 작고, 틀린 쌍은 가중치가 1에 가깝다.

### 손실의 최소점이 최적 정책과 같아지는 조건

한 쌍 $(y_1,y_2)$에서 $y_1$이 선호될 확률이 $p$라면 기대 손실은 $-p\log\sigma(h)-(1-p)\log\sigma(-h)$다. $h$로 미분하면 $-p\,\sigma(-h)+(1-p)\,\sigma(h)=\sigma(h)-p$이고, $h$에 대해 볼록하므로 $\sigma(h)=p$에서 최소다. 선호가 보상 $r^*$의 Bradley-Terry 모델을 따르면 이 조건은 $h=r^*(x,y_1)-r^*(x,y_2)$다.

비교 쌍이 모든 응답을 연결하고 $\pi_{\boldsymbol{\theta}}$가 임의의 분포를 표현할 수 있으면, 모든 쌍의 조건을 동시에 만족하는 해는 $\log(\pi_{\boldsymbol{\theta}}/\pi_{\text{ref}})=r^*/\beta+c(x)$다. 합이 1이라는 조건이 $c(x)=-\log Z(x)$를 정하므로 해는 식 (10)의 $\pi^*$와 같다. 유한한 데이터와 제한된 모델에서는 이 일치가 보장되지 않는다.

선호 비교에서 보상 모델을 배우는 과정과 IPO, KTO는 [보상 모델과 RLHF](/posts/math-rl-reward-model/)에서 이어진다.

## 상태 두 개와 응답 세 개로 따라가는 계산

상태 A와 B, 행동 '머무름'과 '이동'이 있는 결정적 MDP를 쓴다. 보상은 $r(A,\text{머무름})=0$, $r(A,\text{이동})=1$, $r(B,\text{머무름})=2$, $r(B,\text{이동})=0$이다. $\gamma=0.5$이고 A에서 출발한다. 정책은 $\pi(\text{이동}\mid s)=\sigma(\theta_s)$이며 $\theta_A=\theta_B=0$이라 모든 행동의 확률이 $0.5$다.

**가치.** 식 (1)은 $V_A=0.5+0.25(V_A+V_B)$, $V_B=1+0.25(V_A+V_B)$다. 둘을 더하면 $V_A+V_B=1.5+0.5(V_A+V_B)$이므로 합은 $3$이고, $V_A=1.25$, $V_B=1.75$다. 영벡터에서 시작해 식 (1)의 우변을 반복하면 $(0.5,1)$, $(0.875,1.375)$, $(1.0625,1.5625)$가 된다. 최대 노름 오차는 $1.75$, $0.75$, $0.375$, $0.1875$로, 매번 절반 이하로 줄어든다.

**어드밴티지.** 행동가치와 어드밴티지는 다음과 같다.

| 상태, 행동 | $Q^\pi$ | $A^\pi$ |
|---|---:|---:|
| A, 머무름 | $0+0.5\times1.25=0.625$ | $-0.625$ |
| A, 이동 | $1+0.5\times1.75=1.875$ | $0.625$ |
| B, 머무름 | $2+0.5\times1.75=2.875$ | $1.125$ |
| B, 이동 | $0+0.5\times1.25=0.625$ | $-1.125$ |

**정책 경사.** $t\ge1$에서 두 상태에 있을 확률은 각각 $0.5$이고 $\sum_{t\ge1}0.5^t=1$이므로 $d(A)=1+0.5=1.5$, $d(B)=0.5$다. 합은 $2=1/(1-\gamma)$다. $\partial\log\pi/\partial\theta_s$는 이동에서 $1-0.5=0.5$, 머무름에서 $-0.5$다.

$$
\begin{aligned}
\frac{\partial J}{\partial\theta_A}
&=1.5\,\big[0.5(0.5)(0.625)+0.5(-0.5)(-0.625)\big]=0.46875\\
\frac{\partial J}{\partial\theta_B}
&=0.5\,\big[0.5(0.5)(-1.125)+0.5(-0.5)(1.125)\big]=-0.28125
\end{aligned}
$$

A에서는 이동을, B에서는 머무름을 늘리는 방향이다.

**GAE.** 궤적이 A에서 이동, B에서 머무름, B에서 이동을 거쳐 A에 도착해 잘렸다고 하자. TD 오차는 $\delta_0=1+0.875-1.25=0.625$, $\delta_1=2+0.875-1.75=1.125$, $\delta_2=0+0.625-1.75=-1.125$다. $\lambda=0.5$이면 $\gamma\lambda=0.25$이고 뒤에서부터 계산한다.

$$
\begin{aligned}
\hat{A}_2&=-1.125\\
\hat{A}_1&=1.125+0.25(-1.125)=0.84375\\
\hat{A}_0&=0.625+0.25(0.84375)=0.8359375
\end{aligned}
$$

**클리핑.** $\epsilon=0.2$일 때 식 (7)의 값과 $\log\pi$에 대한 기울기는 다음과 같다.

| $A$ | $\rho$ | $\rho A$ | 클립된 항 | $\ell$ | 기울기 |
|---:|---:|---:|---:|---:|---:|
| $0.625$ | $1.3$ | $0.8125$ | $0.75$ | $0.75$ | $0$ |
| $0.625$ | $0.7$ | $0.4375$ | $0.5$ | $0.4375$ | $0.4375$ |
| $-0.625$ | $1.3$ | $-0.8125$ | $-0.75$ | $-0.8125$ | $-0.8125$ |
| $-0.625$ | $0.7$ | $-0.4375$ | $-0.5$ | $-0.5$ | $0$ |

**KL 벌점의 최적 정책.** 응답 세 개에 $\pi_{\text{ref}}=(0.5,0.3,0.2)$, $r=(0,1,2)$, $\beta=1$을 둔다. 가중치는 $0.5$, $0.3e=0.8155$, $0.2e^2=1.4778$이고 $Z=2.7933$이다. 나누면 $\pi^*=(0.1790,0.2919,0.5291)$이다. 최댓값은 $\log Z=1.0272$이고, $\pi^*$에서 직접 계산한 기대 보상 $1.3501$에서 KL $0.3228$을 뺀 값과 반올림 오차 안에서 같다. $\pi_{\text{ref}}$를 그대로 쓰면 목적함수는 $0.7$이다.

셋째와 둘째 응답의 로그비는 $\log(\pi^*/\pi_{\text{ref}})=0.9728$과 $-0.0272$다. 차이는 보상 차이와 같은 $1$이고 선호 확률은 $\sigma(1)=0.7311$이다. 두 로그비에 공통으로 들어 있던 $-\log Z$가 뺄셈에서 사라졌다.

### 궤적 표본과 수치 최적화로 확인

아래 코드는 식 (4)로 구한 기울기를 유한차분, 그리고 궤적 표본 평균과 비교한다. 이어서 식 (10)의 분포를 DPO 손실의 수치 최소점과 비교한다. 궤적은 30단계에서 자르며, 남는 부분은 $0.5^{30}$ 규모라 무시할 수 있다.

```python
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(0)
gamma = 0.5
R = np.array([[0.0, 1.0], [2.0, 0.0]])  # 행: 상태 A, B / 열: 머무름, 이동
nxt = np.array([[0, 1], [1, 0]])        # 결정적 전이의 다음 상태

def solve_v(theta):
    p = 1 / (1 + np.exp(-theta))
    pi = np.stack([1 - p, p], axis=1)
    P = np.array([[1 - p[0], p[0]], [p[1], 1 - p[1]]])
    return np.linalg.solve(np.eye(2) - gamma * P, (pi * R).sum(1)), pi, P

theta = np.zeros(2)
V, pi, P = solve_v(theta)
A = R + gamma * V[nxt] - V[:, None]
d = np.linalg.solve(np.eye(2) - gamma * P.T, np.array([1.0, 0.0]))
dlog = np.stack([-pi[:, 1], pi[:, 0]], axis=1)  # d log pi(a|s) / d theta_s
grad = d * (pi * dlog * A).sum(1)
h = 1e-5
fd = np.array([(solve_v(theta + h * e)[0][0] - solve_v(theta - h * e)[0][0])
               / (2 * h) for e in np.eye(2)])

N, T, hist = 200_000, 30, []
s = np.zeros(N, dtype=int)
for _ in range(T):
    a = (rng.random(N) < pi[s, 1]).astype(int)
    hist.append((s, a))
    s = nxt[s, a]
G, raw, base = np.zeros(N), np.zeros(N), np.zeros(N)
for t in reversed(range(T)):
    s, a = hist[t]
    G = R[s, a] + gamma * G
    u = np.where(s == 0, dlog[0, a], 0.0)  # theta_A 성분만
    raw += gamma**t * u * G
    base += gamma**t * u * (G - V[0])

ref, r, beta = np.array([0.5, 0.3, 0.2]), np.array([0.0, 1.0, 2.0]), 1.0
star = ref * np.exp(r / beta)
star /= star.sum()
pref = 1 / (1 + np.exp(r[None, :] - r[:, None]))  # pref[i, j] = P(y_i > y_j)

def dpo_loss(z):
    implicit = beta * (z - np.log(np.exp(z).sum()) - np.log(ref))
    return (pref * np.log1p(np.exp(implicit[None, :] - implicit[:, None]))).sum()

z = minimize(dpo_loss, np.zeros(3)).x
print("정책 경사 정리 (A, B):", np.round(grad, 5))
print("유한차분 (A, B):", np.round(fd, 5))
print(f"표본, 기준선 없음: 평균 {raw.mean():.4f}, 표준편차 {raw.std():.4f}")
print(f"표본, 기준선 V: 평균 {base.mean():.4f}, 표준편차 {base.std():.4f}")
print("KL 벌점의 최적 정책:", np.round(star, 4))
print("DPO 손실의 최소점:", np.round(np.exp(z) / np.exp(z).sum(), 4))
```

```text
정책 경사 정리 (A, B): [ 0.46875 -0.28125]
유한차분 (A, B): [ 0.46875 -0.28125]
표본, 기준선 없음: 평균 0.4704, 표준편차 0.6001
표본, 기준선 V: 평균 0.4687, 표준편차 0.2741
KL 벌점의 최적 정책: [0.179  0.2919 0.5291]
DPO 손실의 최소점: [0.179  0.2919 0.5291]
```

정책 경사 정리와 유한차분은 손으로 구한 $(0.46875,-0.28125)$와 일치한다. 두 표본 평균은 표본 오차 안에서 $\theta_A$ 성분과 같고, 기준선은 평균을 바꾸지 않은 채 표준편차만 바꾼다. DPO 손실에는 $Z$도 보상값도 직접 들어가지 않지만, 선호 확률만으로 구한 최소점이 식 (10)의 분포와 만난다.

## 부호와 조건에서 결과가 달라지는 곳

- **$\gamma^t$를 빼면 할인된 $J$의 기울기가 아니다.** 식 (2)와 (4)에는 $\gamma^t$가 붙는다. 이를 생략하고 어드밴티지에만 $\gamma$를 쓰는 구현은 뒤쪽 시점의 가중치가 더 크다. $\gamma=1$인 유한 길이 문제에서는 차이가 없다.
- **최대화와 최소화의 부호.** 식 (7)과 (9)는 최대화할 값이고 식 (12)는 최소화할 손실이다. 경사 하강 옵티마이저에는 식 (7)의 부호를 바꿔 넣는다. $A$와 $\pi_{\text{old}}$는 상수로 취급하며 이쪽으로 기울기를 흘리지 않는다.
- **$\pi_{\text{old}}$와 $\pi_{\text{ref}}$는 다른 정책이다.** 앞의 것은 표본을 만든 정책으로 확률비의 분모에 들어가고 롤아웃마다 바뀐다. 뒤의 것은 KL 벌점의 기준점이다.
- **KL의 인자 순서.** 식 (9)에서 $D_{\mathrm{KL}}(\pi_{\text{ref}}\,\Vert\,\pi)$를 쓰면 정류 조건이 $r+\beta\pi_{\text{ref}}/\pi=\nu$로 바뀌어 해는 $\pi=\beta\pi_{\text{ref}}/(\nu-r)$이다. 로그비의 차이가 보상의 차이로 떨어지지 않으므로 DPO 유도가 성립하지 않는다.
- **확률비의 단위.** 응답 전체의 비는 토큰별 비의 곱이다. 토큰마다 비가 $1.02$이면 $\epsilon=0.2$의 토큰 단위 클리핑에는 걸리지 않지만, 100토큰을 곱한 비는 약 $7.24$라 응답 단위로는 크게 벗어난다.
- **궤적의 끝 처리.** 에피소드가 실제로 끝났으면 $V(s_T)=0$으로 두고, 길이 제한으로 잘렸으면 $V(s_T)$를 남긴다. 둘을 섞으면 마지막 $\delta$부터 틀리고, 재귀를 따라 앞 시점까지 번진다.
- **GRPO의 분모.** 그룹의 보상이 모두 같으면 표준편차가 0이라 $A_i$가 정의되지 않는다. 분모에 작은 양수를 더하면 분자가 0이므로 $A_i=0$이 된다. 표준편차를 $G$로 나누어 구하는지 $G-1$로 나누어 구하는지에 따라 값의 크기도 달라진다.

## 이 식들이 나오는 리뷰

- [DeepSeek-R1](/posts/deepseek-r1-incentivizes-reasoning-in-llms-throu/): 식 (1)이 이 글의 식 (7)에 KL 벌점을 붙인 GRPO 목적함수이고, 식 (3)이 그룹 평균과 표준편차로 표준화한 이점이다. 1차 RL 단계의 $\epsilon=10$에서는 $1-\epsilon=-9$라서 음의 이점 쪽 클리핑이 작동하지 않는다.
- [DPO](/posts/direct-preference-optimization-your-language-mod/): 식 (3)의 KL 벌점 목적함수에서 식 (4)의 최적 정책을 얻고, 식 (5)에서 보상에 대해 뒤집어 $Z(x)$를 분리한다.
- [Llama 2](/posts/llama-2-open-foundation-and-fine-tuned-chat-mode/): 식 (3)과 (4)가 가공한 보상에서 $\beta D_{\mathrm{KL}}$을 뺀 값을 최대화하는 PPO 목적이고, 클리핑 임곗값은 $0.2$다. 보상 모델의 식 (1)은 두 응답의 점수 차이에 $-\log\sigma$를 적용한다.
- [InstructGPT](/posts/training-language-models-to-follow-instructions/): 응답 하나로 에피소드가 끝나는 밴딧 환경에서 SFT 정책 기준의 토큰별 KL 벌점을 넣어 PPO를 돌린다. 보상 모델 손실인 식 (1)은 Bradley-Terry 확률의 음의 로그우도다.
- [Tülu 3](/posts/tulu-3-pushing-frontiers-in-open-language-model/): 식 (6)은 이 글의 식 (12)에 있는 두 로그비를 각 응답의 길이로 나눈 손실이다. RLVR 단계는 $\gamma=1.0$, $\lambda=0.95$인 GAE와 $\epsilon=0.2$인 PPO 클리핑을 쓴다.

## 참고문헌

- Richard S. Sutton, Andrew G. Barto, *Reinforcement Learning: An Introduction, 2nd ed.*, MIT Press 2018. <https://openlibrary.org/books/OL27372328M>
- John Schulman, Philipp Moritz, Sergey Levine 외, *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, arXiv 2015. <https://arxiv.org/abs/1506.02438>
- John Schulman, Filip Wolski, Prafulla Dhariwal 외, *Proximal Policy Optimization Algorithms*, arXiv 2017. <https://arxiv.org/abs/1707.06347>
- Rafael Rafailov, Archit Sharma, Eric Mitchell 외, *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, arXiv 2023. <https://arxiv.org/abs/2305.18290>
