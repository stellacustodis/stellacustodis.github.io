---
title: "탐험과 이용, SARSA와 Q-learning"
date: 2026-12-28 06:03:00 +0900
categories:
  - AI
  - Math
tags: [math, reinforcement-learning, q-learning, sarsa, exploration]
description: "V 대신 Q를 배우는 이유부터 ε-탐욕 개선 정리, SARSA와 Q-learning의 타깃, 중요도비가 빠지는 조건, 최대화 편향과 Double Q-learning까지 유도한다."
permalink: /posts/math-rl-q-learning/
math: true
---

[FlashSAC](/posts/flashsac-fast-and-stable-off-policy-reinforcemen/) 리뷰의 식 (5)는 critic이 맞혀야 할 타깃을 이렇게 적는다.

$$
y=r+\gamma\Bigl(\min_{j=1,2}Q_{\bar\phi_j}(s',a')-\alpha\log\pi_\theta(a'\mid s')\Bigr),
\quad a'\sim\pi_\theta(\cdot\mid s')
$$

엔트로피 항 $\alpha\log\pi_\theta$를 빼고 보아도 세 가지가 궁금해진다. 왜 상태가치 $V$가 아니라 $Q$를 배우는가. 데이터는 과거 정책이 모았는데 왜 $a'$만 현재 정책에서 새로 뽑는가. 왜 두 추정 중 작은 값을 쓰는가. 세 답은 모두 표 형식의 SARSA와 Q-learning에서 나온다.

출발점은 [몬테카를로와 TD](/posts/math-rl-monte-carlo-td/)의 한 스텝 갱신 $\hat{V}(s_t)\leftarrow\hat{V}(s_t)+\eta\,[r_t+\gamma\hat{V}(s_{t+1})-\hat{V}(s_t)]$이다. 아래에서는 상태와 행동이 유한하고, 보상이 유계이며, $0\le\gamma<1$이라고 가정한다. 종료 상태의 가치는 0이다. 보상에 잡음이 있으면 $r(s,a)$를 $r_t$의 조건부 평균으로 읽는다. 행동의 개수는 $m$으로 적는다.

## 상태의 가치만으로는 행동을 고를 수 없다

상태 $s$에서 두 행동이 가능하고 $\gamma=0.9$라고 하자.

| 행동 | 보상 | 다음 상태 | 다음 상태의 가치 |
|---|---:|---|---:|
| 왼쪽 | 0 | A | 10 |
| 오른쪽 | 5 | B | 4 |

왼쪽은 $0+0.9\cdot10=9$, 오른쪽은 $5+0.9\cdot4=8.6$이므로 왼쪽이 낫다. 이 계산에는 가치 10과 4 말고도 각 행동의 보상과 도착 상태가 쓰였다. TD는 모델 없이 $V(A)=10$, $V(B)=4$를 배울 수 있지만, 행동을 고르는 순간에는 모델이 다시 필요하다.

두 숫자 9와 8.6을 직접 저장해 두면 이 문제가 사라진다. 상태 $s$에서 행동 $a$를 하고 그 뒤로 정책 $\pi$를 따를 때의 기대 수익이 **행동가치함수** $Q^\pi(s,a)$다.

$$
\begin{aligned}
Q^\pi(s,a)&=\mathbb{E}_\pi[G_t\mid s_t=s,a_t=a]\\
&=\mathbb{E}[r_t+\gamma V^\pi(s_{t+1})\mid s_t=s,a_t=a]\\
&=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')
\end{aligned}
$$

둘째 줄은 $G_t=r_t+\gamma G_{t+1}$과 마르코프 성질을 썼고, 셋째 줄은 기댓값을 전이 확률로 풀었다. 첫 행동까지 정책으로 평균하면 $V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$다. 가장 좋아 보이는 행동을 고르는 식을 나란히 놓으면 차이가 드러난다.

$$
\begin{aligned}
V\text{로 고르기}:&\quad\arg\max_a\Bigl[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')\Bigr]\\
Q\text{로 고르기}:&\quad\arg\max_a Q(s,a)
\end{aligned}
$$

$Q$를 쓰면 $r$과 $P$가 식에서 빠진다. 대신 표가 $m$배로 커지고, 모든 $(s,a)$를 실제로 해 봐야 칸이 채워진다. 정책이 결정론적이면 상태마다 한 칸만 채워지므로 다른 행동과 비교할 수 없다.

## 탐험을 섞어도 정책이 나아지는 이유

행동 1은 매번 1을 주고, 행동 2는 절반의 확률로 0 또는 4를 준다고 하자. 행동 2의 평균은 2로 더 좋다. 두 행동을 한 번씩 했는데 행동 2에서 0이 나왔다면 추정값은 $(1,0)$이다. 이때부터 추정값이 큰 행동만 고르면 행동 2는 다시 선택되지 않고, 틀린 추정도 고쳐지지 않는다. 지금까지의 추정을 쓰는 것을 이용(exploitation), 추정을 고치려고 다른 행동을 해 보는 것을 탐험(exploration)이라 한다.

가장 단순한 절충은 확률 $\varepsilon$으로 $m$개 행동 중 하나를 균등하게 뽑고, 나머지 확률로 탐욕 행동 $a^\ast(s)=\arg\max_aQ(s,a)$를 고르는 것이다. 이것이 **ε-탐욕 정책**이다.

$$
\pi'(a\mid s)=
\begin{cases}
1-\varepsilon+\varepsilon/m & a=a^\ast(s)\\
\varepsilon/m & a\ne a^\ast(s)
\end{cases}
$$

균등 추첨에서도 탐욕 행동이 뽑히므로 첫 줄에 $\varepsilon/m$이 더해진다. $m=4$, $\varepsilon=0.1$이면 탐욕 행동이 0.925, 나머지는 각각 0.025다.

일부러 엉뚱한 행동을 섞어도 정책이 나아지는지 확인하자. 모든 $s,a$에서 $\pi(a\mid s)\ge\varepsilon/m$인 정책을 ε-소프트 정책이라 하고 $0<\varepsilon<1$로 둔다. $\pi$가 ε-소프트이고 $\pi'$가 $Q^\pi$에 대한 ε-탐욕 정책이면, 모든 상태에서 $V^{\pi'}(s)\ge V^\pi(s)$다.

먼저 첫 행동만 $\pi'$로 바꾼 값을 계산한다. 가중치 $w(a)=\dfrac{\pi(a\mid s)-\varepsilon/m}{1-\varepsilon}$를 두면, ε-소프트 조건에서 $w(a)\ge0$이고 $\sum_aw(a)=\dfrac{1-\varepsilon}{1-\varepsilon}=1$이다.

$$
\begin{aligned}
\sum_a\pi'(a\mid s)Q^\pi(s,a)
&=\frac{\varepsilon}{m}\sum_aQ^\pi(s,a)+(1-\varepsilon)\max_aQ^\pi(s,a)\\
&\ge\frac{\varepsilon}{m}\sum_aQ^\pi(s,a)+(1-\varepsilon)\sum_aw(a)Q^\pi(s,a)\\
&=\sum_a\pi(a\mid s)Q^\pi(s,a)=V^\pi(s)
\end{aligned}
$$

둘째 줄은 최댓값이 가중평균보다 작지 않다는 사실이고, 셋째 줄은 $w$의 정의를 넣어 $\varepsilon/m$ 항을 지운 것이다. 예를 들어 $Q^\pi(s,\cdot)=(3,1)$, $\pi=(0.5,0.5)$, $\varepsilon=0.2$이면 $V^\pi(s)=2$이고 $\pi'=(0.9,0.1)$의 값은 $2.8$이다.

이제 첫 행동뿐 아니라 이후 모든 행동을 $\pi'$로 바꾼다. 정책 $\pi'$의 벨만 연산자는 다음과 같다.

$$
(\mathcal{T}^{\pi'}V)(s)=\sum_a\pi'(a\mid s)
\Bigl[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')\Bigr]
$$

방금 보인 부등식은 $V^\pi\le\mathcal{T}^{\pi'}V^\pi$다. $V$에 곱해지는 계수가 모두 0 이상이므로 $V\le W$이면 $\mathcal{T}^{\pi'}V\le\mathcal{T}^{\pi'}W$다. 이 단조성을 양변에 거듭 적용한다.

$$
V^\pi\le\mathcal{T}^{\pi'}V^\pi\le(\mathcal{T}^{\pi'})^2V^\pi\le\cdots\longrightarrow V^{\pi'}
$$

극한이 $V^{\pi'}$인 것은 $\mathcal{T}^{\pi'}$가 $\gamma$-축약이고 고정점이 $V^{\pi'}$이기 때문이다. 축약 성질은 [벨만 방정식과 정책 반복](/posts/math-rl-dynamic-programming/)에서 다룬다.

개선이 멈추는 곳은 최적 정책 $\pi^\ast$가 아니라 ε-소프트 정책 중 가장 좋은 정책이다. 확률 $\varepsilon$으로 행동이 멋대로 바뀌는 환경에서 최적으로 행동하는 문제와 같기 때문이다. 이 차이가 뒤의 절벽 예에서 정책을 가른다.

## SARSA: 다음에 실제로 할 행동으로 배운다

$Q^\pi$의 정의에 $V^\pi(s')=\sum_{a'}\pi(a'\mid s')Q^\pi(s',a')$를 넣으면 $Q$만으로 닫힌 벨만 방정식이 된다.

$$
\begin{aligned}
Q^\pi(s,a)
&=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\sum_{a'}\pi(a'\mid s')Q^\pi(s',a')\\
&=\mathbb{E}\bigl[r_t+\gamma Q^\pi(s_{t+1},a_{t+1})\mid s_t=s,a_t=a\bigr]
\end{aligned}
$$

둘째 줄의 기댓값은 $s_{t+1}\sim P$, $a_{t+1}\sim\pi$에 대한 것이다. 기댓값을 표본 하나로, $Q^\pi$를 현재 추정 $\hat{Q}$로 바꾸면 SARSA가 된다.

$$
\hat{Q}(s_t,a_t)\leftarrow\hat{Q}(s_t,a_t)
+\eta\bigl[r_t+\gamma\hat{Q}(s_{t+1},a_{t+1})-\hat{Q}(s_t,a_t)\bigr]
$$

이름은 갱신에 쓰는 다섯 값 $(s_t,a_t,r_t,s_{t+1},a_{t+1})$에서 왔다. 데이터를 만드는 정책과 평가하고 개선하는 정책이 같으므로 **온폴리시**(on-policy) 방법이다. 제어 문제에서는 $\pi$를 현재 $\hat{Q}$에 대한 ε-탐욕 정책으로 두고, 갱신과 정책 개선을 매 스텝 번갈아 한다.

숫자로 한 번 갱신해 보자. $\hat{Q}(s,a)=2$, $r=-1$, $\gamma=0.9$, $\eta=0.5$이고 다음 상태의 추정은 $\hat{Q}(s',\cdot)=(4,0)$이다. $\varepsilon=0.2$, $m=2$이면 다음 행동의 확률은 $(0.9,0.1)$이다.

- 다음 행동이 첫째면 타깃은 $-1+0.9\cdot4=2.6$, 새 값은 $2+0.5\,(2.6-2)=2.3$이다.
- 다음 행동이 둘째면 타깃은 $-1+0.9\cdot0=-1$, 새 값은 $2+0.5\,(-1-2)=0.5$다.

같은 전이인데 다음 행동을 어떻게 뽑았는지에 따라 2.3과 0.5로 갈린다. 정책의 확률은 이미 알고 있으므로 이 잡음은 평균을 직접 계산해 없앨 수 있다. 그것이 기대 SARSA(Expected SARSA)다.

$$
y^{\text{exp}}=r_t+\gamma\sum_{a'}\pi(a'\mid s_{t+1})\hat{Q}(s_{t+1},a')
$$

위 예에서는 $\sum_{a'}\pi\hat{Q}=0.9\cdot4+0.1\cdot0=3.6$, 타깃 $-1+0.9\cdot3.6=2.24$, 새 값 $2+0.5\cdot0.24=2.12$다. SARSA 타깃의 평균 $0.9\cdot2.6+0.1\cdot(-1)=2.24$와 같다.

분산은 전체 분산 공식으로 비교한다. $\hat{Q}$를 고정하고, $a_{t+1}$이 $s_{t+1}$이 주어졌을 때 $r_t$와 독립이라고 하자. SARSA 타깃을 $y$라 하면 $(r_t,s_{t+1})$을 조건으로 한 $y$의 평균이 $y^{\text{exp}}$이므로, $(s_t,a_t)$가 주어졌을 때 다음이 성립한다.

$$
\operatorname{Var}(y)=\operatorname{Var}(y^{\text{exp}})
+\gamma^2\,\mathbb{E}_{s_{t+1}}\Bigl[
\operatorname{Var}_{a'\sim\pi(\cdot\mid s_{t+1})}\hat{Q}(s_{t+1},a')\Bigr]
$$

둘째 항은 0 이상이므로 기대 SARSA의 타깃 분산은 SARSA보다 크지 않다. 예에서 둘째 항은 $0.81\cdot(0.9\cdot0.1\cdot4^2)=1.1664$다. 대가는 다음 상태의 모든 행동을 더하는 계산이다.

## Q-learning: 다음에 할 수 있는 최선으로 배운다

앞의 예에서 Q-learning은 다음 행동이 무엇이든 타깃을 $-1+0.9\max(4,0)=2.6$으로 잡고 2.3으로 갱신한다.

$$
\hat{Q}(s_t,a_t)\leftarrow\hat{Q}(s_t,a_t)
+\eta\Bigl[r_t+\gamma\max_{a'}\hat{Q}(s_{t+1},a')-\hat{Q}(s_t,a_t)\Bigr]
$$

이 타깃은 최적 행동가치 $Q^\ast$의 벨만 방정식에서 나온다. 벨만 최적 연산자를 다음과 같이 두면 $Q^\ast=\mathcal{T}Q^\ast$다.

$$
(\mathcal{T}Q)(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}Q(s',a')
$$

### 최댓값이 기댓값 안에 있어야 표본을 쓸 수 있다

같은 최적성을 $V$로 쓰면 $V^\ast(s)=\max_a\mathbb{E}[r_t+\gamma V^\ast(s_{t+1})\mid s_t=s,a_t=a]$다. 최댓값이 기댓값 바깥에 있어서, 행동 하나를 해 보고 얻은 표본으로는 우변의 비편향 추정을 만들 수 없다. $Q$로 쓴 식은 기댓값이 가장 바깥에 있다. 고정된 $\hat{Q}$에 대해

$$
\mathbb{E}\Bigl[r_t+\gamma\max_{a'}\hat{Q}(s_{t+1},a')\Bigm| s_t=s,a_t=a\Bigr]
=(\mathcal{T}\hat{Q})(s,a)
$$

이므로 전이 하나로 만든 타깃이 $\mathcal{T}\hat{Q}$의 비편향 추정이다. $Q$를 배우는 두 번째 이유다.

연산자 $\mathcal{T}$는 최대 노름 $\lVert Q\rVert_\infty=\max_{s,a}\lvert Q(s,a)\rvert$에서 $\gamma$-축약이다. 임의의 $a'$에서 $Q_1(s',a')\le Q_2(s',a')+\max_{b}\lvert Q_1(s',b)-Q_2(s',b)\rvert$이고, 양변에 최댓값을 취한 뒤 $Q_1$과 $Q_2$를 바꿔 한 번 더 쓰면 최댓값끼리의 차이가 차이의 최댓값을 넘지 않는다. 따라서 다음을 얻는다.

$$
\begin{aligned}
\lvert\mathcal{T}Q_1-\mathcal{T}Q_2\rvert(s,a)
&\le\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}\lvert Q_1-Q_2\rvert(s',a')\\
&\le\gamma\lVert Q_1-Q_2\rVert_\infty
\end{aligned}
$$

첫 줄은 삼각부등식과 방금의 부등식, 둘째 줄은 확률의 합이 1이라는 사실을 썼다.

### 행동 정책과 목표 정책

실제로 행동을 뽑아 데이터를 만드는 정책을 **행동 정책** $b$, 가치를 배우려는 대상 정책을 **목표 정책** $\pi$라 한다. SARSA는 둘 다 ε-탐욕 정책이다. Q-learning은 $b$가 ε-탐욕이어도 $\pi$는 $\hat{Q}$에 대한 탐욕 정책이다. 최댓값이 곧 탐욕 정책으로 평균한 값이므로, Q-learning은 $\pi$를 탐욕 정책으로 둔 기대 SARSA이기도 하다. 둘이 다른 방법을 **오프폴리시**(off-policy)라 한다.

### 1-스텝에 중요도비가 없는 이유

다른 정책의 표본으로 기댓값을 구할 때는 보통 [중요도 표집](/posts/math-monte-carlo-gradient/)의 비율 $\pi/b$를 곱한다. 1-스텝 Q-learning에는 이 비율이 없다. $s_t=s$가 주어졌을 때 $(a_t,s_{t+1})$의 결합확률을 $a_t$의 확률로 나누면 이유가 보인다.

$$
\Pr_b(s_{t+1}=s'\mid s_t=s,a_t=a)
=\frac{b(a\mid s)\,P(s'\mid s,a)}{b(a\mid s)}=P(s'\mid s,a)
$$

조건은 $b(a\mid s)>0$이다. $a_t$는 $\hat{Q}(s_t,a_t)$의 조건으로 들어가 있고, $s_{t+1}$은 환경이 정한다. 그다음 행동은 표본이 아니라 $\max$나 $\pi$의 평균으로 계산한다. 타깃 안에 $b$가 뽑은 확률변수가 하나도 없으니 보정할 것도 없다. 과거 정책이 모은 전이를 재사용할 수 있는 근거가 이것이다. 연속 행동에서는 합을 계산하기 어려워 $a'\sim\pi$ 표본으로 바꾸는데, 이때도 $a'$는 저장된 행동이 아니라 목표 정책에서 뽑아야 한다. 도입의 두 번째 질문에 대한 답이다.

반대로 타깃의 평균에 $b$가 뽑은 행동이 섞이면 비율이 필요하다. $V$를 배울 때는 $\mathbb{E}_b[\,\cdot\mid s_t=s]$가 $a_t\sim b$까지 평균하므로 $\pi(a_t\mid s_t)/b(a_t\mid s_t)$를 곱해야 한다. 2-스텝 $Q$ 타깃에서는 $r_{t+1}$이 $b$가 뽑은 $a_{t+1}$에 달려 있다.

두 경우 모두 $\pi(a\mid s)>0$이면 $b(a\mid s)>0$이라는 지지집합 조건이 있어야 한다. 목표 정책이 고르는 행동을 $b$가 전혀 하지 않으면 그 행동의 표본이 없으므로 비율을 곱해도 보정할 수 없다. 이 조건 아래 $\rho_{t+1}=\pi(a_{t+1}\mid s_{t+1})/b(a_{t+1}\mid s_{t+1})$을 두고 2-스텝 타깃을 이렇게 쓴다.

$$
y^{(2)}=r_t+\gamma\rho_{t+1}\Bigl[r_{t+1}+\gamma\max_{a''}\hat{Q}(s_{t+2},a'')\Bigr]
$$

대괄호의 조건부 평균을 $g(s',a')$라 하면 $s_{t+1}=s'$에서

$$
\sum_{a':\,b(a'\mid s')>0}b(a'\mid s')\frac{\pi(a'\mid s')}{b(a'\mid s')}\,g(s',a')
=\sum_{a'}\pi(a'\mid s')\,g(s',a')
$$

가 되어 목표 정책의 평균이 나온다. 등호는 지지집합 조건에서 나온다. $b(a'\mid s')=0$인 행동은 $\pi(a'\mid s')=0$이라 우변에서도 빠지기 때문이다. 앞의 예에서 $s'$의 두 행동이 각각 보상 4와 0을 주고 끝난다고 하자. 비율을 빼면 평균은 $-1+0.9\cdot3.6=2.24$로, 탐욕 정책이 아니라 $b$를 평가한 값이다. 비율을 넣으면 첫째 행동의 가중치가 $1/0.9$, 둘째는 0이 되어 $-1+0.9\cdot(0.9\cdot\tfrac{1}{0.9}\cdot4)=2.6$이다.

비율이 필요 없다는 말이 데이터의 분포와 무관하다는 뜻은 아니다. $b$는 어느 칸이 얼마나 자주 갱신되는지를 정한다. 표에서는 칸끼리 독립이라 방문이 충분하면 문제가 없지만, 함수 근사에서는 이 분포가 발산의 원인이 될 수 있다. 이 내용은 [함수 근사와 DQN](/posts/math-rl-dqn/)에서 이어진다.

### 표가 Q*로 수렴하는 조건

Watkins와 Dayan의 정리는 상태와 행동이 유한하고 보상이 유계이며 $0\le\gamma<1$일 때, 다음 조건에서 $\hat{Q}$가 확률 1로 $Q^\ast$에 수렴한다고 말한다. $\eta_n(s,a)\in[0,1)$은 $(s,a)$를 $n$번째 갱신할 때의 학습률이다.

$$
\text{모든 }(s,a)\text{에서}\quad
\sum_{n=1}^{\infty}\eta_n(s,a)=\infty,\qquad
\sum_{n=1}^{\infty}\eta_n(s,a)^2<\infty
$$

첫 조건은 모든 쌍을 무한히 방문해야 성립한다. 각 조건의 역할은 오차 $\Delta=\hat{Q}-Q^\ast$의 갱신식에서 읽을 수 있다. 표본 타깃을 $y=(\mathcal{T}\hat{Q})(s,a)+w$로 쓰면 잡음 $w$의 조건부 평균은 0이다. $Q^\ast=\mathcal{T}Q^\ast$를 빼면 다음과 같다.

$$
\Delta_{\text{new}}(s,a)=(1-\eta)\Delta(s,a)
+\eta\bigl[(\mathcal{T}\hat{Q}-\mathcal{T}Q^\ast)(s,a)+w\bigr]
$$

대괄호의 첫 항은 축약 성질에 의해 크기가 $\gamma\lVert\Delta\rVert_\infty$ 이하이므로 오차를 줄인다.

- **합이 무한**: 초기 오차에 곱해지는 $\prod_n(1-\eta_n)\le\exp(-\sum_n\eta_n)$이 0으로 간다. 합이 유한하면 초기값의 영향이 남을 수 있다.
- **제곱합이 유한**: 잡음이 누적된 분산을 0으로 보낸다. 고정된 평균과 분산 $\sigma^2$인 타깃을 상수 $\eta$로 따라가면 분산은 $v\leftarrow(1-\eta)^2v+\eta^2\sigma^2$를 따르고, 고정점은 $v=\eta\sigma^2/(2-\eta)$다. $\eta=0.1$이면 $\sigma^2/19$가 끝까지 남는다.
- **유계 보상**: $\lvert r\rvert\le R$이고 $B=\max(\lVert\hat{Q}_0\rVert_\infty,\,R/(1-\gamma))$라 하자. 표가 $B$ 이하이면 새 값은 $(1-\eta)B+\eta(R+\gamma B)\le B$ 이하다. 추정이 유계이므로 잡음의 분산도 유계다.

이 세 관찰을 수렴 증명으로 완성하려면 칸마다 다른 시점에 갱신되는 확률 근사의 수렴 정리가 필요하다. 여기서는 그 정리를 가정했다. $\eta_n=1/(n+1)$은 두 조건을 모두 만족한다. 조건은 충분조건이다. 전이와 보상이 결정론적이면 $w=0$이라 상수 학습률로도 축약만으로 수렴한다.

SARSA가 $Q^\ast$로 가려면 조건이 하나 더 있다. 타깃에 행동 정책이 들어 있으므로 그 정책이 탐욕 정책으로 가야 한다. Singh 등은 모든 쌍을 무한히 방문하면서 극한에서 탐욕적이 되는 조건을 GLIE(greedy in the limit with infinite exploration)라 부르고, 이 조건과 위의 학습률 조건 아래 SARSA의 수렴을 보였다. 모든 상태를 무한히 방문하는 환경이라면 상태 $s$의 방문 횟수 $n(s)$에 대해 $\varepsilon=c/n(s)$, $0<c<1$로 줄이는 방식이 한 예다.

Q-learning의 타깃에는 행동 정책이 없으므로 $\varepsilon$을 0으로 줄일 필요가 없다. 모든 쌍을 무한히 방문하고 학습률 조건을 지키면 $\varepsilon$을 고정해도 $\hat{Q}$는 $Q^\ast$로 수렴한다. 다만 고정한 $\varepsilon>0$이 무한 방문을 저절로 보장하지는 않는다. 무한히 방문하는 상태에서 모든 행동을 무한히 시도하게 할 뿐이고, 모든 상태에 무한히 도달하는지는 환경의 전이와 초기 상태에 달려 있다.

## 최댓값을 고르는 순간 생기는 낙관

두 행동의 참값이 모두 0이고, 추정에는 독립인 잡음 $\pm1$이 절반씩 붙는다고 하자. 두 추정의 최댓값은 $(1,1),(1,-1),(-1,1)$에서 1, $(-1,-1)$에서 $-1$이다. 평균은 $\tfrac34\cdot1+\tfrac14\cdot(-1)=\tfrac12$이다. 각 추정은 편향이 없는데 최댓값은 참값 0보다 평균 0.5만큼 크다.

일반적으로 상태 하나를 고정하고 참값을 $q(a)$, 추정을 $\hat{Q}(a)$, $\mathbb{E}[\hat{Q}(a)]=q(a)$라 하자. 최댓값은 볼록함수다. $\lambda\in[0,1]$에 대해 $\lambda x_a+(1-\lambda)y_a\le\lambda\max_bx_b+(1-\lambda)\max_by_b$가 모든 $a$에서 성립하기 때문이다. [옌센 부등식](/posts/math-kl-divergence/)을 쓰면 다음과 같다.

$$
\mathbb{E}\Bigl[\max_a\hat{Q}(a)\Bigr]\ge\max_a\mathbb{E}[\hat{Q}(a)]=\max_aq(a)
$$

이 차이가 **최대화 편향**(maximization bias)이다. 등호는 $q$를 최대화하는 어떤 행동 $a^\ast$의 추정이 확률 1로 최댓값일 때만 성립한다. $\max_a\hat{Q}(a)-\hat{Q}(a^\ast)$는 0 이상이고, 평균이 0이면 확률 1로 0이어야 하기 때문이다.

크기도 계산할 수 있다. 참값이 0으로 같은 두 행동의 추정 $X,Y$가 독립인 $\mathcal{N}(0,\sigma^2)$라 하자. $\max(X,Y)=\tfrac12(X+Y)+\tfrac12\lvert X-Y\rvert$이고 $X-Y\sim\mathcal{N}(0,2\sigma^2)$이다. $Z\sim\mathcal{N}(0,c^2)$의 절댓값 평균은

$$
\mathbb{E}\lvert Z\rvert=2\int_0^\infty\frac{z}{\sqrt{2\pi}\,c}\,e^{-z^2/(2c^2)}dz
=\frac{2c}{\sqrt{2\pi}}=c\sqrt{\frac{2}{\pi}}
$$

이므로 $c=\sqrt2\,\sigma$를 넣어

$$
\mathbb{E}\max(X,Y)=0+\frac12\cdot\sqrt2\,\sigma\cdot\sqrt{\frac2\pi}
=\frac{\sigma}{\sqrt\pi}\approx0.564\,\sigma
$$

를 얻는다. 추정의 표준편차에 비례하는 낙관이다.

앞에서 Q-learning의 타깃이 비편향이라고 한 것과 모순은 아니다. 타깃은 고정된 $\hat{Q}$에 대해 $\mathcal{T}\hat{Q}$의 비편향 추정이다. $\hat{Q}$ 자체가 $Q^\ast$ 주위에서 흔들리면 $\mathbb{E}[\mathcal{T}\hat{Q}]\ge\mathcal{T}Q^\ast$이고, 이 차이가 부트스트랩을 거쳐 앞쪽 상태로 전해진다. 수렴 조건을 만족하는 표에서는 흔들림이 0으로 가므로 편향도 사라진다. 학습 도중이거나 상수 학습률, 함수 근사를 쓰면 남을 수 있다. ε-탐욕으로 행동하는 기대 SARSA도 타깃에 $(1-\varepsilon)\max_a\hat{Q}$가 들어 있어 그만큼 같은 편향을 받는다.

원인은 같은 잡음으로 행동을 고르고 그 값까지 읽는 데 있다. Double Q-learning은 추정표 $\hat{Q}^A,\hat{Q}^B$를 따로 두고 선택과 평가를 나눈다. $\hat{Q}^A$를 갱신할 때는 다음과 같다.

$$
\begin{aligned}
\tilde{a}&=\arg\max_{a'}\hat{Q}^A(s_{t+1},a')\\
\hat{Q}^A(s_t,a_t)&\leftarrow\hat{Q}^A(s_t,a_t)\\
&\quad+\eta\bigl[r_t+\gamma\hat{Q}^B(s_{t+1},\tilde{a})-\hat{Q}^A(s_t,a_t)\bigr]
\end{aligned}
$$

매 스텝 동전을 던져 어느 표를 갱신할지 정하고, $\hat{Q}^B$를 갱신할 때는 역할을 바꾼다. 두 추정이 독립이고 $\hat{Q}^B$가 비편향이라면, $\hat{Q}^A$를 조건으로 한 뒤 바깥 평균을 취해

$$
\mathbb{E}\bigl[\hat{Q}^B(\tilde{a})\bigr]
=\mathbb{E}\Bigl[\mathbb{E}\bigl[\hat{Q}^B(\tilde{a})\mid\hat{Q}^A\bigr]\Bigr]
=\mathbb{E}[q(\tilde{a})]\le\max_aq(a)
$$

가 된다. 과대추정은 사라지지만 과소추정이 생길 수 있다. 참값이 $(1,0)$이고 잡음이 $\pm1$이면 $\hat{Q}^A$가 둘째 행동을 고르는 경우는 추정이 $(0,1)$일 때뿐이고 확률은 $\tfrac14$다. 이중 추정의 평균은 $\tfrac34\cdot1+\tfrac14\cdot0=\tfrac34$이고, 단일 최댓값의 평균은 $\tfrac14(2+2+1+0)=\tfrac54$다. 참값 1에서 반대 방향으로 $\tfrac14$씩 벗어난다. 실제 학습에서는 두 표가 서로의 타깃에 들어가므로 독립은 근사다. van Hasselt 등의 Double DQN은 온라인 네트워크로 행동을 고르고 타깃 네트워크로 평가한다.

도입의 $\min_j Q_{\bar\phi_j}(s',a')$는 다른 처방이다. 두 critic으로 같은 행동을 평가하고 작은 값을 쓴다. 최솟값은 오목하므로 고정된 $a'$에서 두 추정이 비편향이면 평균은 참값 이하다. 잡음이 $\pm1$이고 참값이 0이면 $\tfrac14\cdot1+\tfrac34\cdot(-1)=-\tfrac12$이다. $a'$를 뽑는 정책이 critic의 값을 키우도록 학습되어 낙관적인 쪽으로 치우치므로, 반대 방향의 치우침으로 누르는 셈이다.

## 절벽 옆 갈림길에서 두 정책이 갈린다

Sutton과 Barto의 절벽 걷기는 격자에서 한 걸음마다 $-1$, 절벽에 떨어지면 $-100$을 받는 문제다. $\varepsilon=0.1$로 학습하면 Q-learning은 절벽에 붙은 최단 경로를, SARSA는 절벽에서 떨어진 안전한 경로를 배운다. 같은 현상을 손으로 풀 수 있게 갈림길 하나로 줄여 보자. $\gamma=0.9$, $\varepsilon=0.2$이고 행동은 상태마다 둘이다.

| 상태 | 행동 0 | 행동 1 |
|---|---|---|
| 갈림길 S | 지름길: 보상 0, C로 | 우회로: 보상 0, D로 |
| 절벽 옆 C | 직진: 보상 10, 종료 | 헛디딤: 보상 $-100$, 종료 |
| 안전한 길 D | 보상 6, 종료 | 보상 6, 종료 |

**Q-learning의 고정점.** C와 D에서는 다음이 종료이므로 $Q^\ast(C,\cdot)=(10,-100)$, $Q^\ast(D,\cdot)=(6,6)$이다. 갈림길에서는 $Q^\ast(S,\text{지름길})=0.9\cdot10=9$, $Q^\ast(S,\text{우회로})=0.9\cdot6=5.4$다. 탐욕 정책은 지름길이다.

**SARSA의 고정점.** C와 D의 값은 같다. 달라지는 것은 C의 상태가치다. ε-탐욕 정책은 C에서 0.9의 확률로 직진하고 0.1의 확률로 헛디딘다.

$$
\begin{aligned}
V(C)&=0.9\cdot10+0.1\cdot(-100)=-1\\
Q(S,\text{지름길})&=0.9\cdot(-1)=-0.9\\
Q(S,\text{우회로})&=0.9\cdot6=5.4
\end{aligned}
$$

탐욕 행동은 우회로다. SARSA는 자신이 가끔 헛디딘다는 사실을 가치에 넣고, Q-learning은 다음부터 실수하지 않는다고 가정한다.

어느 쪽이 좋은지는 무엇을 재는지에 달려 있다. $\varepsilon=0.2$로 행동하는 동안의 평균 수익은 Q-learning이 $0.9\cdot(-0.9)+0.1\cdot5.4=-0.27$, SARSA가 $0.9\cdot5.4+0.1\cdot(-0.9)=4.77$이다. 학습을 마치고 탐험을 끄면 Q-learning은 9, SARSA는 5.4다.

일반적인 $\varepsilon$에서는 $V(C)=(1-\varepsilon)\cdot10+\varepsilon\cdot\tfrac{10-100}{2}=10-55\varepsilon$이다. 이 값이 6보다 크면, 즉 $\varepsilon<4/55\approx0.073$이면 SARSA도 지름길을 고른다. 탐험을 줄이면 SARSA의 목적지가 $Q^\ast$로 옮겨 가는 GLIE의 작은 사례다.

아래 코드는 세 방법을 표본으로 학습시켜 고정점과 비교하고, 가우시안 잡음의 최대화 편향을 표본으로 확인한다. 학습률은 $1/n$이다. 첫 방문의 $\eta=1$은 초기값을 첫 타깃으로 바꾸는 것뿐이므로 수렴 조건은 그다음 갱신부터 적용하면 된다.

```python
import numpy as np

# 상태 0 갈림길, 1 절벽 옆, 2 안전한 길, 3 종료. 행동은 0과 1.
nxt = np.array([[1, 2], [3, 3], [3, 3]])
rew = np.array([[0.0, 0.0], [10.0, -100.0], [6.0, 6.0]])
gamma, eps = 0.9, 0.2


def act(q, rng):
    if rng.random() < eps:
        return int(rng.integers(2))
    return int(np.argmax(q))


def learn(kind, episodes=100_000, seed=0):
    rng = np.random.default_rng(seed)
    Q, n = np.zeros((4, 2)), np.zeros((4, 2))
    for _ in range(episodes):
        s, a = 0, act(Q[0], rng)
        while s != 3:
            r, s2 = rew[s, a], int(nxt[s, a])
            a2 = act(Q[s2], rng)
            if kind == "SARSA":
                boot = Q[s2, a2]
            elif kind == "기대 SARSA":
                boot = (1 - eps) * Q[s2].max() + eps * Q[s2].mean()
            else:
                boot = Q[s2].max()
            n[s, a] += 1
            Q[s, a] += (r + gamma * boot - Q[s, a]) / n[s, a]
            s, a = s2, a2
    return Q


print("유도한 Q(S,.): ε-탐욕 (-0.9, 5.4), 최적 (9.0, 5.4)")
for kind in ("SARSA", "기대 SARSA", "Q-learning"):
    Q = learn(kind)
    print(f"{kind}: 지름길 {Q[0, 0]:.3f}, 우회로 {Q[0, 1]:.3f}")

rng = np.random.default_rng(1)
A, B = rng.standard_normal((2, 400_000, 2))
double = B[np.arange(len(B)), A.argmax(axis=1)].mean()
print(f"단일 최댓값 평균: 표본 {A.max(axis=1).mean():.4f}, 유도 {np.pi ** -0.5:.4f}")
print(f"이중 추정 평균: 표본 {double:.4f}, 유도 0")
```

```text
유도한 Q(S,.): ε-탐욕 (-0.9, 5.4), 최적 (9.0, 5.4)
SARSA: 지름길 -0.839, 우회로 5.400
기대 SARSA: 지름길 -0.886, 우회로 5.400
Q-learning: 지름길 9.000, 우회로 5.399
단일 최댓값 평균: 표본 0.5630, 유도 0.5642
이중 추정 평균: 표본 0.0021, 유도 0
```

SARSA와 기대 SARSA는 ε-탐욕 고정점으로, Q-learning은 최적 고정점으로 다가간다. SARSA의 지름길 값에는 표본 오차가 가장 크게 남는다. 타깃이 9와 $-90$을 오가므로 표준편차가 $99\sqrt{0.9\cdot0.1}=29.7$이고, 지름길은 열 번에 한 번꼴로만 선택되어 약 1만 번 평균한 오차가 0.3 수준이다. 기대 SARSA는 같은 고정점으로 가면서 이 잡음이 없다.

## 타깃이 바뀌는 네 가지 실수

**종료 뒤의 부트스트랩.** 종료 전이의 타깃은 $r_t$뿐이다. 환경이 자동으로 초기화되어 $s_{t+1}$ 자리에 다음 에피소드의 시작 상태가 들어오면, C에서 직진한 타깃이 10이 아니라 $10+0.9\cdot9=18.1$이 된다. 시간 제한으로 잘린 경우는 다르다. 상태가 끝난 것이 아니므로 잘리기 직전에 도달한 실제 다음 상태로 부트스트랩한다.

**저장된 다음 행동의 재사용.** 리플레이 버퍼에 있는 $a_{t+1}$을 SARSA 타깃에 넣으면 현재 정책이 아니라 그 행동을 뽑은 옛 정책을 평가한다. 앞의 예에서 옛 정책이 $(0.5,0.5)$였다면 타깃 평균은 2.24가 아니라 $-1+0.9\cdot2=0.8$이다. 다음 행동은 현재 목표 정책으로 평균하거나 새로 뽑는다.

**최댓값과 기댓값의 순서.** $\mathcal{T}$는 다음 상태마다 최댓값을 취한 뒤 평균한다. 다음 상태가 절반씩 두 곳이고 행동가치가 $(4,0)$과 $(0,4)$라면 $\mathbb{E}[\max]=4$지만 $\max\mathbb{E}=2$다. 뒤쪽은 다음 상태를 보지 않고 행동을 정하는 문제의 답이다.

**선택과 평가에 같은 표 쓰기.** Double Q-learning에서 $\hat{Q}^B$로 고르고 $\hat{Q}^B$로 평가하면 표가 두 개여도 $\max_a\hat{Q}^B$와 같다. $\pm1$ 예의 편향 $\tfrac12$이 그대로 돌아온다.

표기에서는 보상의 첨자를 확인해야 한다. 여기서는 $a_t$ 직후의 보상이 $r_t$이고, Sutton과 Barto의 책에서는 같은 값이 $R_{t+1}$이다. 책의 학습률 $\alpha$는 여기서 $\eta$다.

## 리뷰에서 만나는 Q 타깃

- [FlashSAC](/posts/flashsac-fast-and-stable-off-policy-reinforcemen/): 식 (1)은 리플레이 버퍼의 전이로 $r+\gamma Q_\theta(s',a')$를 맞히는 오프폴리시 critic 손실이고, 식 (5)는 $a'$를 현재 정책에서 뽑은 뒤 두 타깃 critic의 최솟값을 써서 낙관적인 추정이 타깃에 들어가는 것을 줄인다.
- [MuZero](/posts/mastering-atari-go-chess-and-shogi-by-planning-w/): Ms. Pacman 비교 실험에서 학습 목적함수를 R2D2의 Q-learning 목적함수로 바꾼 변형이 더 느리게 배우고 최종 점수도 낮았으며, 저자들은 탐색 기반 정책 개선이 편향과 분산이 큰 Q-learning 타깃보다 강한 학습 신호를 준다고 추측한다.
- [TD-MPC2](/posts/td-mpc2-scalable-robust-world-models-for-continu/): MPPI가 최대화하는 목적함수의 마지막 항 $\gamma^HQ(\mathbf{z}_{t+H},\mathbf{a}_{t+H})$가 행동가치로 $H$ 이후의 수익을 대신하는 부트스트랩이다.

## 참고문헌

- Richard S. Sutton, Andrew G. Barto, *Reinforcement Learning: An Introduction, 2nd ed.*, MIT Press 2018. <https://openlibrary.org/books/OL27372328M>
- Christopher J. C. H. Watkins, Peter Dayan, *Q-learning*, Machine Learning 1992. <https://doi.org/10.1007/BF00992698>
- Satinder Singh, Tommi Jaakkola, Michael L. Littman 외, *Convergence Results for Single-Step On-Policy Reinforcement-Learning Algorithms*, Machine Learning 2000. <https://doi.org/10.1023/A:1007678930559>
- Hado van Hasselt, Arthur Guez, David Silver, *Deep Reinforcement Learning with Double Q-learning*, arXiv 2015. <https://arxiv.org/abs/1509.06461>
