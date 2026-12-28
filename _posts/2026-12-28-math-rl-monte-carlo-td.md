---
title: "몬테카를로와 TD: 표본으로 가치 추정하기"
date: 2026-12-28 06:02:00 +0900
categories:
  - AI
  - Math
tags: [math, reinforcement-learning, monte-carlo, temporal-difference, value-function]
description: "전이 확률을 모를 때 표본으로 가치를 배우는 몬테카를로와 TD(0)를 유도하고, 편향과 분산, 배치 학습의 답, n-스텝과 λ-수익의 재귀식을 작은 예로 확인한다."
permalink: /posts/math-rl-monte-carlo-td/
math: true
---

[Dreamer](/posts/dream-to-control-learning-behaviors-by-latent-im/)는 세계 모델이 상상한 궤적에서 다음 값을 계산하고, 이를 가치 모델 $v_\psi$의 학습 목표로 쓴다.

$$
V_\lambda(s_\tau)=r_\tau+\gamma\big((1-\lambda)\,v_\psi(s_{\tau+1})+\lambda\,V_\lambda(s_{\tau+1})\big)
$$

괄호 안의 첫 항은 다음 상태부터의 보상을 현재 추정값으로 대신한다. 둘째 항은 궤적에서 나온 보상을 한 스텝 더 따라간다. 앞의 방식만 쓰면 TD(0), 뒤의 방식으로 에피소드 끝까지 가면 몬테카를로다. 이 글은 두 방법을 작은 예에서 따로 유도하고, 둘을 섞는 위의 재귀식까지 이어 간다.

## 전이 확률이 없으면 궤적으로 배운다

상태가 A와 B 둘뿐인 게임을 생각한다. A에서 정책은 "머묾"과 "이동"을 확률 $1/2$씩 고른다. 머물면 보상 1을 받고 A에 남는다. 이동하면 보상 0을 받고 B로 간다. B에서는 두 행동을 $1/2$씩 고르는데, 하나는 보상 4, 다른 하나는 보상 0을 주고 게임이 끝난다.

한 판을 해 보니 A → A → B → 끝이었고 보상은 차례로 1, 0, 4였다. 이런 한 판을 **에피소드**(episode)라 하고, 게임이 끝난 뒤의 상태를 **종료 상태**라 한다. 할인하지 않고 더한 보상은 $1+0+4=5$다. 할인율 $0\le\gamma\le1$까지 넣은 합이 **수익**(return)이다. 종료 상태에 도달한 시각을 $T$라 하면 다음과 같다.

$$
G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k}=r_t+\gamma G_{t+1},
\qquad G_T=0
$$

다시 게임을 하면 수익은 달라진다. 정책 $\pi$의 가치는 이 수익의 평균이다.

$$
V^\pi(s)=\mathbb{E}_\pi[G_t\mid s_t=s],\qquad V^\pi(\text{종료})=0
$$

이 글에서는 상태와 행동이 유한하고, 보상이 유계이며, 정책과 전이가 시각에 따라 변하지 않는다고 둔다. 끝나지 않을 수 있는 과제에서는 $\gamma<1$로 두고, 종료하지 않는 궤적은 $T=\infty$로 읽는다. 보상이 유계이므로 이때의 무한합은 수렴한다. $\gamma=1$을 쓸 때는 어느 상태에서 출발해도 확률 1로 종료한다고 가정한다. 유한 상태에서는 이때 에피소드 길이의 꼬리가 지수적으로 줄어 수익의 평균과 분산이 유한하다.

확률을 모두 안다면 [벨만 방정식](/posts/math-rl-dynamic-programming/)을 풀면 된다. $\gamma=1$에서 계산하면 다음과 같다.

$$
\begin{aligned}
V^\pi(B)&=\tfrac12\cdot4+\tfrac12\cdot0=2\\
V^\pi(A)&=\tfrac12\big(1+V^\pi(A)\big)+\tfrac12\big(0+V^\pi(B)\big)
=\tfrac32+\tfrac12V^\pi(A)
\end{aligned}
$$

둘째 식에서 $\tfrac12V^\pi(A)$를 왼쪽으로 옮기면 $V^\pi(A)=3$이다.

이 계산에는 "A에서 머물 확률 $1/2$", "머물면 A로 돌아온다" 같은 정보가 들어갔다. 실제 문제에서는 전이 확률 $P(s'\mid s,a)$를 모르고, 정책을 실행해 얻은 상태와 보상의 기록만 있는 경우가 많다. 이 기록에서 $V^\pi$를 추정하는 일이 표본 기반 **정책 평가**다. 아래에서는 참값 $V^\pi(A)=3$, $V^\pi(B)=2$를 정답으로 두고 추정 방법을 비교한다.

## 첫 방문의 수익을 평균하면 편향이 없다

앞의 에피소드 A → A → B → 끝에서 A는 두 번 나온다. $\gamma=1$이면 시각 0에서의 수익은 5, 시각 1에서의 수익은 4다. 첫 방문의 5만 표본으로 쓰는 방법이 **첫 방문 몬테카를로**(first-visit Monte Carlo)이고, 5와 4를 모두 쓰는 방법이 모든 방문 몬테카를로(every-visit Monte Carlo)다.

상태 $s$를 처음 방문한 시각을 $\kappa_s=\min\{t:s_t=s\}$로 쓰고, 방문하지 않으면 $\kappa_s=\infty$로 둔다. 독립인 에피소드 $N$개 중 $s$를 방문한 것이 $N_s\ge1$개이고, 그 첫 방문 수익이 $g_1,\dots,g_{N_s}$라면 추정량은 다음과 같다.

$$
\hat V(s)=\frac{1}{N_s}\sum_{i=1}^{N_s}g_i
$$

표본 하나의 평균부터 구한다. 사건 $\kappa_s=t$는 "$s_0,\dots,s_{t-1}$은 $s$가 아니고 $s_t=s$"라는 뜻이므로 시각 $t$까지의 상태만으로 정해진다. 마르코프 성질에 따라 $s_t=s$를 알면 그 이전의 상태는 $G_t$의 분포에 영향을 주지 않는다.

$$
\begin{aligned}
&\mathbb{E}[G_{\kappa_s}\mid\kappa_s<\infty]\\
&=\sum_{t\ge0}\Pr(\kappa_s=t\mid\kappa_s<\infty)\,
\mathbb{E}[G_t\mid\kappa_s=t]
&&\text{방문 시각별}\\
&=\sum_{t\ge0}\Pr(\kappa_s=t\mid\kappa_s<\infty)\,
\mathbb{E}[G_t\mid s_t=s]
&&\text{마르코프 성질}\\
&=V^\pi(s)
&&\text{확률의 합 1}
\end{aligned}
$$

에피소드가 서로 독립이므로 $N_s=n$이 주어지면 $g_1,\dots,g_n$은 독립이고 분포가 같다. 수익의 분산을 $\sigma^2(s)=\operatorname{Var}(G_t\mid s_t=s)$로 쓰면 평균과 분산은 다음과 같다.

$$
\begin{aligned}
\mathbb{E}[\hat V(s)\mid N_s=n]&=\frac1n\cdot nV^\pi(s)=V^\pi(s)
&&\text{선형성}\\
\operatorname{Var}(\hat V(s)\mid N_s=n)&=\frac{1}{n^2}\cdot n\sigma^2(s)
=\frac{\sigma^2(s)}{n}
&&\text{독립성}
\end{aligned}
$$

추정량의 평균과 참값의 차이를 편향(bias)이라 한다. 첫 방문 추정은 $N_s\ge1$인 조건에서 편향이 0이다.

예제에서 숫자를 확인한다. A에서 머문 횟수를 $K$, B에서 받은 보상을 $X$라 하면 첫 방문 수익은 $K+X$다. 첫 행동으로 나누어 계산하면 $K$의 모멘트가 나온다.

$$
\begin{aligned}
\mathbb{E}[K]&=\tfrac12\cdot0+\tfrac12\big(1+\mathbb{E}[K]\big)
&&\Rightarrow\ \mathbb{E}[K]=1\\
\mathbb{E}[K^2]&=\tfrac12\big(1+2\mathbb{E}[K]+\mathbb{E}[K^2]\big)
&&\Rightarrow\ \mathbb{E}[K^2]=3
\end{aligned}
$$

따라서 $\operatorname{Var}(K)=3-1^2=2$다. $X$는 4 또는 0이므로 평균 2, 분산 4다. $K$와 $X$는 독립이니 수익의 평균은 $1+2=3$, 분산은 $\sigma^2(A)=2+4=6$이다. 에피소드 24개를 평균하면 분산은 $6/24=0.25$, 표준편차는 0.5다. 600개를 모으면 표준편차가 0.1로 준다.

모든 방문을 쓰면 결과가 다르다. A의 $j$번째 방문($j=0,\dots,K$)에서 수익은 $(K-j)+X$다. 에피소드 하나 안에서 이를 평균하면 다음과 같다.

$$
\frac{1}{K+1}\sum_{j=0}^{K}\big((K-j)+X\big)
=\frac{1}{K+1}\cdot\frac{K(K+1)}{2}+X=\frac K2+X
$$

기댓값은 $\tfrac12+2=2.5$로 참값 3보다 작다. 방문 횟수 $K+1$이 수익과 함께 변하는데 그 값으로 나누었기 때문이다. 에피소드를 많이 모아 전체 수익 합을 전체 방문 횟수로 나누면 이 편향은 사라진다. 에피소드당 수익 합의 평균은 $\mathbb{E}[K(K+1)/2]+\mathbb{E}[K+1]\,\mathbb{E}[X]=2+4=6$, 방문 횟수의 평균은 2이므로 비율이 $6/2=3$으로 수렴한다.

## 평균을 하나씩 고치면 학습률이 나온다

A의 첫 방문 수익이 차례로 4, 2, 6이었다고 하자. 평균은 4, 3, 4로 바뀐다. 새 평균을 구하려고 이전 수익을 모두 저장할 필요는 없다.

$$
\begin{aligned}
\hat V_n&=\frac1n\Big(g_n+\sum_{i=1}^{n-1}g_i\Big)
&&\text{마지막 분리}\\
&=\frac1n\big(g_n+(n-1)\hat V_{n-1}\big)
&&\text{이전 평균}\\
&=\hat V_{n-1}+\frac1n\big(g_n-\hat V_{n-1}\big)
&&\text{항 재배열}
\end{aligned}
$$

셋째 표본에서는 $3+\tfrac13(6-3)=4$가 된다. 이 식은 "이전 값 + 비율 × (목표 − 이전 값)" 꼴이다. 비율 $1/n$을 일반적인 학습률 $\eta$로 바꾸면 몬테카를로 갱신이 된다.

$$
V(s_t)\leftarrow V(s_t)+\eta\,\big(G_t-V(s_t)\big)
$$

$0<\eta<1$인 상수를 쓰면 오래된 표본의 비중이 줄어든다. $V_n=(1-\eta)V_{n-1}+\eta g_n$을 $V_0$까지 반복해서 대입하면 다음과 같다.

$$
V_n=(1-\eta)^nV_0+\sum_{i=1}^{n}\eta(1-\eta)^{n-i}g_i
$$

가중치의 합은 등비급수로 $(1-\eta)^n+\big(1-(1-\eta)^n\big)=1$이다. 앞의 수익 4, 2, 6에 $V_0=0$, $\eta=1/2$를 쓰면 추정값은 2, 2, 4로 움직인다. 식으로 직접 계산해도 $\tfrac18\cdot4+\tfrac14\cdot2+\tfrac12\cdot6=4$다.

상수 학습률은 최근 데이터에 반응하지만 표본 잡음을 끝까지 남긴다. $g_i$가 독립이고 분산이 $\sigma^2$이면 가중치의 제곱을 더해 극한 분산을 얻는다.

$$
\lim_{n\to\infty}\operatorname{Var}(V_n)
=\sigma^2\eta^2\sum_{j\ge0}(1-\eta)^{2j}
=\frac{\eta^2\sigma^2}{1-(1-\eta)^2}
=\frac{\eta}{2-\eta}\,\sigma^2
$$

$\sigma^2=6$, $\eta=0.1$이면 $6/19\approx0.316$이다. 에피소드를 더 모아도 이 아래로 내려가지 않는다.

확률 근사(stochastic approximation)의 표준적인 수렴 정리는 학습률에 다음 두 조건을 둔다.

$$
\sum_{n=1}^{\infty}\eta_n=\infty,\qquad
\sum_{n=1}^{\infty}\eta_n^2<\infty
\tag{1}
$$

첫 조건은 초깃값이 아무리 멀어도 목표까지 갈 수 있게 한다. $\eta_n=1/(n+1)^2$은 이 조건을 어긴다. $M$번 갱신한 뒤 $V_0$에 남는 가중치를 계산하면 다음과 같다.

$$
\prod_{n=1}^{M}\Big(1-\frac{1}{(n+1)^2}\Big)
=\prod_{n=1}^{M}\frac{n}{n+1}\cdot\frac{n+2}{n+1}
=\frac{1}{M+1}\cdot\frac{M+2}{2}
\longrightarrow\frac12
$$

표본이 무한히 많아도 초깃값의 절반이 남는다. 둘째 조건은 잡음의 누적을 막으며, 상수 학습률이 이를 어긴다. $\eta_n=1/n$이나 $\eta_n=n^{-0.7}$은 두 조건을 모두 만족한다.

식 (1)은 학습률에 대한 조건일 뿐이고, 이것만으로 수렴이 보장되지는 않는다. 잡음의 조건부 평균이 0이고 분산이 제어되는지, 평균적인 갱신이 목표를 향하는지도 문제마다 따로 확인해야 한다. 독립이고 분포가 같으며 분산이 유한한 수익 $g_i$를 평균하는 지금의 갱신은 이 가정을 만족하므로, 식 (1)을 지키면 확률 1로 $V^\pi(s)$에 수렴한다. TD(0)에 필요한 가정은 다음 절에서 적는다.

## 다음 상태의 추정값을 목표에 넣는 TD(0)

이번에는 학습 중인 표가 $V(A)=4$, $V(B)=2$이고 $\gamma=1/2$, $\eta=1/2$라고 하자. A에서 보상 1을 받고 A에 남았다. 몬테카를로 갱신은 에피소드가 끝나 $G_t$를 알 때까지 기다린다. 그런데 표에는 이미 다음 상태의 추정값 4가 있다. 이를 쓰면 지금 바로 목표 $1+\tfrac12\cdot4=3$을 만들 수 있다. 목표와 현재 값의 차이는 $3-4=-1$이고, $V(A)$는 $4+\tfrac12(-1)=3.5$가 된다.

근거는 가치의 두 가지 표현이다.

$$
V^\pi(s)=\mathbb{E}_\pi[G_t\mid s_t=s]
=\mathbb{E}_\pi[r_t+\gamma V^\pi(s_{t+1})\mid s_t=s]
$$

몬테카를로는 첫 기댓값의 표본 $G_t$를 목표로 쓴다. TD(0)는 둘째 기댓값의 표본을 쓰되, 모르는 $V^\pi$ 자리에 현재 추정 $V$를 넣는다. 목표와 현재 값의 차이가 **TD 오차**(temporal-difference error)다.

$$
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),\qquad
V(s_t)\leftarrow V(s_t)+\eta\,\delta_t
$$

추정값을 고칠 목표에 다른 추정값을 넣는 일을 **부트스트랩**(bootstrap)이라 한다. 통계학에서 데이터를 복원 추출하는 부트스트랩과는 다른 용어다. 표본을 쓰는지와 부트스트랩을 하는지는 별개의 성질이다.

| 방법 | 전이 확률 | 목표 | 부트스트랩 | 갱신 시점 |
|---|---|---|---|---|
| 동적계획법 | 필요 | 모든 다음 상태에 대한 기댓값 | 함 | 모델로 계산할 때 |
| 몬테카를로 | 불필요 | 끝까지 관측한 $G_t$ | 안 함 | 에피소드가 끝난 뒤 |
| TD(0) | 불필요 | 표본 하나의 $r_t+\gamma V(s_{t+1})$ | 함 | 한 스텝 뒤 |

$V=V^\pi$이면 벨만 방정식에 따라 $\mathbb{E}_\pi[\delta_t\mid s_t=s]=0$이다. TD 오차 하나하나가 0이라는 뜻은 아니다. $\gamma=1$인 예제에 참값 $V=(3,2)$를 넣으면 A에서 머물 때 $\delta=1+3-3=1$, 이동할 때 $\delta=0+2-3=-1$이고 평균이 0이다. 반대로 모든 상태에서 평균 TD 오차가 0이면 $V$는 벨만 방정식을 만족하고, 앞의 가정에서 그 해는 $V^\pi$ 하나다.

표 형태의 TD(0)는 다음 조건에서 확률 1로 $V^\pi$에 수렴한다. 여기서는 증명 없이 적는다.

- 상태가 유한하고 보상이 유계다.
- 모든 상태를 무한히 자주 방문한다.
- 상태마다 방문 횟수로 센 학습률이 식 (1)을 만족한다.
- $\gamma<1$이거나, $\gamma=1$이면서 종료가 보장된다.

가치를 신경망으로 표현하면 이 보장을 그대로 쓸 수 없다. 그 경우는 [함수 근사와 DQN](/posts/math-rl-dqn/)에서 다룬다.

### 몬테카를로 오차는 TD 오차의 할인합이다

에피소드 동안 표 $V$를 고정하고 $V(s_T)=0$으로 둔다. 그러면 두 방법의 오차 사이에 등식이 성립한다.

$$
\begin{aligned}
G_t-V(s_t)
&=r_t+\gamma G_{t+1}-V(s_t)
&&\text{수익의 재귀}\\
&=\delta_t+\gamma\big(G_{t+1}-V(s_{t+1})\big)
&&\gamma V(s_{t+1})\text{ 가감}\\
&=\delta_t+\gamma\delta_{t+1}
+\gamma^2\big(G_{t+2}-V(s_{t+2})\big)
&&\text{같은 식 대입}\\
&=\sum_{k=0}^{T-t-1}\gamma^k\delta_{t+k}
&&G_T=V(s_T)=0
\end{aligned}
\tag{2}
$$

끝나지 않는 과제라면 $\gamma<1$이고 $V$가 유계일 때 남는 항이 0으로 가므로 무한합으로 성립한다.

에피소드 A → A → B → 끝, 보상 1, 0, 4에 $V(A)=4$, $V(B)=2$, $\gamma=1/2$를 넣는다.

$$
\begin{aligned}
\delta_0&=1+\tfrac12\cdot4-4=-1\\
\delta_1&=0+\tfrac12\cdot2-4=-3\\
\delta_2&=4+\tfrac12\cdot0-2=2
\end{aligned}
$$

할인합은 $-1+\tfrac12(-3)+\tfrac14\cdot2=-2$다. 수익은 $G_0=1+0+\tfrac14\cdot4=2$이므로 $G_0-V(A)=-2$와 같다.

매 스텝 $V$를 고치면 식 (2)는 깨진다. $\eta=1/2$로 갱신하며 진행하면 $V(A)$가 3.5로 바뀐 뒤 둘째 TD 오차가 $0+1-3.5=-2.5$가 된다. 셋째는 그대로 2다. 할인합은 $-1-1.25+0.5=-1.75$로 $-2$와 다르다. 시각 $t$의 표를 $V_t$라 하고 $\delta_t$를 $V_t$로 계산하면, 한 스텝의 관계는 다음과 같이 바뀐다.

$$
\begin{aligned}
G_t-V_t(s_t)=\delta_t
&+\gamma\big(V_{t+1}(s_{t+1})-V_t(s_{t+1})\big)\\
&+\gamma\big(G_{t+1}-V_{t+1}(s_{t+1})\big)
\end{aligned}
$$

빠졌던 항은 첫 스텝의 $\tfrac12(3.5-4)=-0.25$이고, 이를 더하면 $-2$가 된다.

## 편향을 받아들이고 분산을 줄인다

$V$를 고정된 표로 보고 목표 하나의 평균을 구한다. 몬테카를로 목표 $G_t$의 조건부 평균은 $V^\pi(s)$다. TD 목표의 편향은 벨만 방정식을 빼서 얻는다.

$$
\begin{aligned}
&\mathbb{E}_\pi[r_t+\gamma V(s_{t+1})\mid s_t=s]-V^\pi(s)\\
&\qquad=\gamma\,\mathbb{E}_\pi[V(s_{t+1})-V^\pi(s_{t+1})\mid s_t=s]
\end{aligned}
$$

다음 상태의 추정이 틀린 만큼 $\gamma$배로 줄어 들어온다. 표가 정확하면 편향이 없고, 학습 초기에는 클 수 있다.

분산은 $V=V^\pi$인 경우를 비교하면 관계가 분명하다. 이때의 TD 오차를 $\delta_t^\pi$로 쓰면 식 (2)의 둘째 줄에서 다음을 얻는다.

$$
G_t-V^\pi(s_t)=\delta_t^\pi+\gamma\big(G_{t+1}-V^\pi(s_{t+1})\big)
$$

양변을 제곱해 조건부 평균을 취한다. 교차항은 $s_t,a_t,r_t,s_{t+1}$을 먼저 고정하면 사라진다. 이 네 값이 정해지면 $\delta_t^\pi$는 상수다. 또 마르코프 성질에 따라 $s_{t+1}$을 알면 $s_t,a_t,r_t$는 $G_{t+1}$의 분포에 영향을 주지 않으므로 $G_{t+1}$의 평균은 $V^\pi(s_{t+1})$이다.

$$
\mathbb{E}_\pi\big[\delta_t^\pi\,
\mathbb{E}_\pi[G_{t+1}-V^\pi(s_{t+1})\mid s_t,a_t,r_t,s_{t+1}]
\,\big\vert\,s_t=s\big]=0
$$

$\delta_t^\pi$의 조건부 평균은 0이므로 그 제곱의 평균은 TD 목표의 분산이다. 따라서 수익의 분산은 두 부분으로 나뉜다.

$$
\sigma^2(s)=\operatorname{Var}_\pi\big(r_t+\gamma V^\pi(s_{t+1})\mid s_t=s\big)
+\gamma^2\,\mathbb{E}_\pi[\sigma^2(s_{t+1})\mid s_t=s]
$$

첫 항은 다음 한 스텝의 무작위성이고, 둘째 항은 그 뒤에 남은 무작위성이다. 참값으로 부트스트랩하는 TD 목표에는 첫 항만 있다. $\gamma=1$인 예제의 A에서 TD 목표는 $1+3=4$ 또는 $0+2=2$이므로 분산이 1이다. 둘째 항은 $\tfrac12\cdot6+\tfrac12\cdot4=5$이고, 합은 앞에서 구한 6과 맞는다.

표가 틀리면 편향까지 함께 따져야 한다. A에서 목표 하나가 참값 3에서 벗어나는 정도는 다음과 같다. 제곱오차는 편향의 제곱과 분산의 합이다.

| 목표 | 평균 | 편향 | 분산 | 평균제곱오차 |
|---|---:|---:|---:|---:|
| 몬테카를로 $G_t$ | 3 | 0 | 6 | 6 |
| TD, $V(A)=3,\ V(B)=2$ | 3 | 0 | 1 | 1 |
| TD, $V(A)=2,\ V(B)=1$ | 2 | −1 | 1 | 2 |
| TD, $V(A)=0,\ V(B)=0$ | 0.5 | −2.5 | 0.25 | 6.5 |
| TD, $V(A)=10,\ V(B)=0$ | 5.5 | 2.5 | 30.25 | 36.5 |

표가 조금 틀린 셋째 줄에서는 편향을 감수한 TD 목표의 오차가 더 작다. 모두 0인 표에서는 몬테카를로가 낫다. 마지막 줄처럼 상태 사이의 값 차이를 크게 잘못 추정하면 TD 목표의 분산이 몬테카를로보다 커진다. "TD의 분산이 더 작다"는 위의 분해가 보장하는 $V=V^\pi$ 근처의 성질이지, 임의의 $V$에 대한 정리가 아니다.

## 같은 네 에피소드에서 답이 갈리는 이유

데이터가 에피소드 네 개뿐이라고 하자. $\gamma=1$이다.

```text
에피소드 1:  A, 보상 0 → B, 보상 0 → 끝
에피소드 2:  B, 보상 1 → 끝
에피소드 3:  B, 보상 1 → 끝
에피소드 4:  B, 보상 1 → 끝
```

B의 수익은 0, 1, 1, 1이므로 $V(B)=3/4$이 자연스럽다. A의 값은 두 가지로 답할 수 있다. A에서 관측한 수익은 0 하나뿐이니 0이라고 할 수 있다. A는 보상 0을 받고 B로 갔으니 B와 같은 $3/4$이라고 할 수도 있다. 앞이 몬테카를로의 답이고, 뒤가 TD의 답이다.

이를 확인하기 위해 **배치 갱신**을 쓴다. 고정된 데이터 전체에서 $V$를 바꾸지 않고 증분을 모두 더한 뒤 한 번에 반영하고, 이를 수렴할 때까지 반복한다. 학습률은 수렴할 만큼 작다고 둔다. 수렴한 지점에서는 상태마다 증분의 합이 0이다.

몬테카를로에서는 $\sum(G_t-V(s))=0$이므로 $V(s)$가 관측 수익의 평균이다. 이 값은 데이터에 대한 제곱오차 $\sum(G_t-V(s_t))^2$을 최소화한다. 예에서는 $V(A)=0$, $V(B)=3/4$이다.

TD에서는 전이 횟수로 묶는다. $s$에서 $s'$로 간 횟수를 $n(s,s')$, 합을 $N(s)=\sum_{s'}n(s,s')>0$, $s$에서 받은 보상의 평균을 $\hat r(s)$로 쓴다. $s'$에는 종료 상태도 포함한다.

$$
\begin{aligned}
0&=\sum_{t:\,s_t=s}\big(r_t+\gamma V(s_{t+1})-V(s)\big)\\
&=N(s)\hat r(s)+\gamma\sum_{s'}n(s,s')V(s')-N(s)V(s)
\end{aligned}
$$

$N(s)$로 나누면 벨만 방정식이 나온다.

$$
V(s)=\hat r(s)+\gamma\sum_{s'}\hat P(s'\mid s)V(s'),
\qquad \hat P(s'\mid s)=\frac{n(s,s')}{N(s)}
$$

$\hat P$는 관측한 전이의 최대우도 추정이다. 정책을 고정했을 때 상태 사이의 전이 확률을 $P^\pi(s'\mid s)$라 하면, 이에 의존하는 로그우도는 $\sum_{s,s'}n(s,s')\log P^\pi(s'\mid s)$다. 확률의 합이 1이라는 제약에 [라그랑주 승수](/posts/math-convex-duality/) $\mu_s$를 두고, $n(s,s')>0$인 항을 미분한다.

$$
\frac{n(s,s')}{P^\pi(s'\mid s)}-\mu_s=0
\quad\Rightarrow\quad
P^\pi(s'\mid s)=\frac{n(s,s')}{\mu_s}
$$

관측하지 않은 전이에 확률을 나누어 주면 관측한 전이의 확률만 줄어 우도가 낮아지므로 그 확률은 0이다. 나머지의 합이 1이어야 하니 $\mu_s=N(s)$다. 로그우도가 오목하므로 이 정류점이 최댓값이다.

배치 TD는 데이터로 최대우도 모델을 만들고 그 모델의 가치를 정확히 계산한 것과 같은 답을 낸다. 모든 에피소드가 끝까지 기록되어 있으면 관측한 상태마다 종료로 이어지는 경로가 $\hat P$에 있어 $\gamma=1$에서도 해가 하나다. 예에서는 $\hat P(B\mid A)=1$, $\hat r(A)=0$이므로 $V(A)=0+V(B)=3/4$이다.

데이터에 대한 제곱오차는 몬테카를로가 $3\cdot(\tfrac14)^2+(\tfrac34)^2=\tfrac34$로 더 작다. TD에는 A의 오차 $(\tfrac34)^2$이 더해져 $\tfrac{21}{16}$이다. 과정이 실제로 마르코프라면 TD는 B에서 시작한 에피소드의 정보까지 A의 추정에 쓴다. 상태가 필요한 정보를 다 담지 못하면 이 장점이 오류가 된다. A를 거쳐 온 B의 보상이 언제나 0이고 B에서 바로 시작했을 때만 1이라면, 데이터를 아무리 모아도 몬테카를로의 $V(A)=0$이 맞고 TD의 답은 틀린다.

## n-스텝 수익을 λ로 섞는다

TD(0)는 보상을 하나만 보고, 몬테카를로는 끝까지 본다. 그 사이에서 보상 $n$개를 보고 나머지를 추정값으로 채울 수 있다. 앞의 에피소드(보상 1, 0, 4, $V(A)=4$, $V(B)=2$, $\gamma=1/2$)에서 시각 0의 목표는 세 가지다.

$$
\begin{aligned}
G_0^{(1)}&=1+\tfrac12V(A)=3\\
G_0^{(2)}&=1+\tfrac12\cdot0+\tfrac14V(B)=1.5\\
G_0^{(3)}&=1+\tfrac12\cdot0+\tfrac14\cdot4=2
\end{aligned}
$$

일반적인 **n-스텝 수익**은 다음과 같다. 종료 뒤의 보상과 가치는 0으로 두므로 $n\ge T-t$이면 $G_t^{(n)}=G_t$다.

$$
G_t^{(n)}=\sum_{k=0}^{n-1}\gamma^kr_{t+k}+\gamma^nV(s_{t+n}),
\qquad G_t^{(0)}=V(s_t)
$$

벨만 방정식을 $n$번 펼치면 $V^\pi(s)=\mathbb{E}_\pi[\sum_{k<n}\gamma^kr_{t+k}+\gamma^nV^\pi(s_{t+n})\mid s_t=s]$다. 이를 빼면 편향이 나온다.

$$
\mathbb{E}_\pi[G_t^{(n)}\mid s_t=s]-V^\pi(s)
=\gamma^n\,\mathbb{E}_\pi[V(s_{t+n})-V^\pi(s_{t+n})\mid s_t=s]
$$

절댓값은 $\gamma^n\max_{s'}\lvert V(s')-V^\pi(s')\rvert$를 넘지 않는다. $\gamma<1$이면 이 상한은 $n$과 함께 줄어든다. 분산은 $V=V^\pi$에서 $\sum_{k<n}\gamma^{2k}\mathbb{E}_\pi[(\delta_{t+k}^\pi)^2\mid s_t=s]$다. 앞 절의 교차항 계산이 서로 다른 시각의 $\delta^\pi$에도 적용되기 때문이다. 각 항이 0 이상이므로 $n$이 커질 때 분산은 줄지 않는다. $\gamma=1$인 예제의 A에서는 $n=1$일 때 1, $n=2$일 때 $1+\tfrac12\cdot1+\tfrac12\cdot4=3.5$이고, 끝까지 가면 6이다.

### 가중치의 합은 1이다

$n$을 하나로 고르는 대신 모든 $n$을 평균할 수 있다. $0\le\lambda<1$에서 **λ-수익**은 가중치를 $\lambda$배씩 줄여 가며 섞은 값이다.

$$
G_t^\lambda=(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}G_t^{(n)},
\qquad
(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}=\frac{1-\lambda}{1-\lambda}=1
$$

종료까지 $L=T-t$ 스텝이 남았으면 $n\ge L$인 항은 모두 $G_t$다. 그 가중치를 모으면 $(1-\lambda)\sum_{n\ge L}\lambda^{n-1}=\lambda^{L-1}$이므로 유한한 식이 된다.

$$
G_t^\lambda=(1-\lambda)\sum_{n=1}^{L-1}\lambda^{n-1}G_t^{(n)}
+\lambda^{L-1}G_t
\tag{3}
$$

가중치의 합은 $(1-\lambda^{L-1})+\lambda^{L-1}=1$이다. 식 (3)은 $\lambda=1$에서도 정의되며 이때 $G_t$가 된다. $\lambda=0$이면 $0^0=1$로 읽어 $G_t^{(1)}$, 곧 TD(0)의 목표가 된다. 예에서 $\lambda=1/2$이면 가중치가 $\tfrac12,\tfrac14,\tfrac14$이고 $G_0^\lambda=1.5+0.375+0.5=2.375$다.

### 뒤에서 한 번 훑는 재귀식

$n\ge1$이면 정의에서 $G_t^{(n)}=r_t+\gamma G_{t+1}^{(n-1)}$이다. 이를 λ-수익에 넣는다.

$$
\begin{aligned}
G_t^\lambda
&=(1-\lambda)\sum_{n\ge1}\lambda^{n-1}
\big(r_t+\gamma G_{t+1}^{(n-1)}\big)
&&\text{첫 보상 분리}\\
&=r_t+\gamma(1-\lambda)\sum_{n\ge1}\lambda^{n-1}G_{t+1}^{(n-1)}
&&\text{가중치 합 1}\\
&=r_t+\gamma(1-\lambda)V(s_{t+1})\\
&\qquad+\gamma\lambda(1-\lambda)\sum_{m\ge1}\lambda^{m-1}G_{t+1}^{(m)}
&&m=n-1\\
&=r_t+\gamma\big((1-\lambda)V(s_{t+1})+\lambda G_{t+1}^\lambda\big)
&&\text{λ-수익 정의}
\end{aligned}
\tag{4}
$$

도입에 나온 Dreamer의 식과 같은 꼴이다. 예에서는 뒤에서부터 $G_2^\lambda=4$, $G_1^\lambda=0+\tfrac12(\tfrac12\cdot2+\tfrac12\cdot4)=1.5$, $G_0^\lambda=1+\tfrac12(\tfrac12\cdot4+\tfrac12\cdot1.5)=2.375$로 가중 평균과 일치한다.

식 (4)에서 $V(s_t)$를 빼고 $V$를 고정하면 식 (2)를 일반화한 관계가 나온다.

$$
\begin{aligned}
G_t^\lambda-V(s_t)
&=\delta_t+\gamma\lambda\big(G_{t+1}^\lambda-V(s_{t+1})\big)
&&\delta_t\text{로 묶음}\\
&=\sum_{k=0}^{T-t-1}(\gamma\lambda)^k\delta_{t+k}
&&\text{반복 대입}
\end{aligned}
$$

숫자로는 $-1+\tfrac14(-3)+\tfrac1{16}\cdot2=-1.625$이고 $4-1.625=2.375$다. 우변의 합은 GAE(generalized advantage estimation)가 쓰는 이득 추정이다. 정책의 기울기에 이 값을 쓰는 이유는 [정책 경사 글](/posts/math-policy-gradient/)에서 이어진다.

## 표본으로 확인하고 경계를 점검한다

아래 코드는 벨만 방정식의 해를 첫 방문 몬테카를로, TD(0)의 결과와 비교한다. λ-수익은 재귀식, 가중 평균, TD 오차의 합으로 각각 계산한다. 배치 TD의 결과는 최대우도 모델에서 푼 해와 나란히 놓는다.

```python
import numpy as np

rng = np.random.default_rng(0)

def episode():
    states, rewards = [0], []            # 0 = A, 1 = B, 2 = 종료
    while states[-1] == 0:
        stay = rng.random() < 0.5
        rewards.append(1.0 if stay else 0.0)
        states.append(0 if stay else 1)
    rewards.append(4.0 if rng.random() < 0.5 else 0.0)
    return states, rewards

P = np.array([[0.5, 0.5], [0.0, 0.0]])
exact = np.linalg.solve(np.eye(2) - P, np.array([0.5, 2.0]))

first, every = [], []
V, visits = np.zeros(3), np.zeros(3)     # V[2]는 갱신되지 않아 0
for _ in range(20000):
    s, rew = episode()
    G = np.cumsum(rew[::-1])[::-1]       # gamma = 1인 수익
    first.append(G[0])
    every.append(G[:-1].mean())          # 마지막 원소만 B의 수익
    for t, nxt in enumerate(s[1:] + [2]):
        visits[s[t]] += 1
        eta = visits[s[t]] ** -0.7
        V[s[t]] += eta * (rew[t] + V[nxt] - V[s[t]])

rew, v, gamma, lam = [1.0, 0.0, 4.0], [4.0, 4.0, 2.0, 0.0], 0.5, 0.5
rec = v[3]
for t in reversed(range(3)):
    rec = rew[t] + gamma * ((1 - lam) * v[t + 1] + lam * rec)
nstep = [sum(gamma**k * rew[k] for k in range(n)) + gamma**n * v[n]
         for n in (1, 2, 3)]
avg = (1 - lam) * (nstep[0] + lam * nstep[1]) + lam**2 * nstep[2]
delta = [rew[t] + gamma * v[t + 1] - v[t] for t in range(3)]
tds = v[0] + sum((gamma * lam)**k * delta[k] for k in range(3))

data = [(0, 0.0, 1), (1, 0.0, 2)] + [(1, 1.0, 2)] * 3
W = np.zeros(3)
for _ in range(2000):
    step = np.zeros(3)
    for s0, x, s1 in data:
        step[s0] += x + W[s1] - W[s0]
    W += 0.05 * step
model = np.linalg.solve(np.array([[1.0, -1.0], [0.0, 1.0]]), [0.0, 0.75])

print("벨만 방정식 V(A), V(B):", np.round(exact, 4))
print("첫 방문 MC의 평균, 분산:", np.round([np.mean(first), np.var(first)], 4))
print("에피소드별 모든 방문 평균:", np.round(np.mean(every), 4))
print("TD(0) V(A), V(B):", np.round(V[:2], 4))
print("λ-수익 재귀, 가중 평균, TD 합:", np.round([rec, avg, tds], 4))
print("배치 TD와 최대우도 모델:", np.round(W[:2], 4), np.round(model, 4))
```

```text
벨만 방정식 V(A), V(B): [3. 2.]
첫 방문 MC의 평균, 분산: [3.     5.9651]
에피소드별 모든 방문 평균: 2.5022
TD(0) V(A), V(B): [3.0128 1.9907]
λ-수익 재귀, 가중 평균, TD 합: [2.375 2.375 2.375]
배치 TD와 최대우도 모델: [0.75 0.75] [0.75 0.75]
```

첫 방문 몬테카를로의 평균과 분산은 표본 오차 안에서 3과 6에 맞는다. 에피소드마다 모든 방문을 평균한 값은 표본을 늘려도 3이 아니라 2.5로 모인다. TD(0)는 전이 확률을 쓰지 않고 벨만 방정식의 해에 가까워진다. 마지막 두 줄은 표본 오차가 없는 계산이라 서로 일치한다.

### 종료와 시간 제한은 다르다

종료 상태에서는 $V=0$으로 둔다. 시간 제한 때문에 기록이 잘린 경우에는 다음 상태의 가치가 남아 있다. $\gamma=1$, $V(A)=3$일 때 A에서 보상 1을 받고 A에 남은 직후 잘렸다면 목표는 $1+3=4$다. 이를 종료로 처리하면 목표가 1이 되어 가치를 낮게 배운다.

### 부트스트랩하는 상태의 보상은 합에 넣지 않는다

n-스텝 수익의 보상은 $r_{t+n-1}$에서 끝난다. $r_{t+n}$은 $V(s_{t+n})$에 이미 들어 있다. 앞의 에피소드에서 $G_1^{(1)}=0+\tfrac12\cdot2=1$인데, B의 보상까지 더하면 $0+\tfrac12\cdot4+\tfrac12\cdot2=3$으로 B의 보상을 두 번 센다.

### 잘린 궤적에서는 λ=1도 부트스트랩한다

궤적이 $H$ 스텝에서 잘리고 $V(s_{t+H})$로 재귀를 시작하면, $\lambda=1$의 결과는 $\sum_{k<H}\gamma^kr_{t+k}+\gamma^HV(s_{t+H})$다. 종료까지 간 수익이 아니므로 $V$의 편향이 $\gamma^H$배로 남는다.

### 표본은 평가하려는 정책에서 나와야 한다

이 글의 기댓값은 모두 $\pi$를 따른 궤적에 대한 것이다. A에서 언제나 이동하고 B에서는 그대로 행동하는 정책의 가치는 $\gamma=1$에서 $V(A)=0+2=2$다. 절반씩 고르는 정책의 에피소드를 평균하면 3으로 수렴한다. 다른 정책의 데이터를 쓰려면 [중요도 표집](/posts/math-monte-carlo-gradient/)으로 보정하거나, [Q-learning](/posts/math-rl-q-learning/)처럼 행동가치를 배우는 방법이 필요하다.

## 상상 궤적과 리플레이에서 쓰는 가치 목표

- [Dream to Control](/posts/dream-to-control-learning-behaviors-by-latent-im/): 식 (5)의 $\mathrm{V}_{\mathrm{N}}^k$가 n-스텝 수익이고 식 (6)의 $\mathrm{V}_\lambda$가 이 글의 식 (3)에 해당하며, 상상의 지평 끝에서는 종료 수익 대신 $v_\psi(s_{t+H})$로 부트스트랩한다.
- [Mastering Atari with Discrete World Models](/posts/mastering-atari-with-discrete-world-models/): 식 (4)의 λ-target은 이 글의 식 (4)에 스텝마다 예측한 할인율 $\hat\gamma_t$를 넣은 재귀식이고, critic은 $\lambda=0.95$로 계산한 이 값에 제곱 오차로 회귀한다.
- [MuZero](/posts/mastering-atari-go-chess-and-shogi-by-planning-w/): 아타리의 가치 타깃 $z_t$는 $n=10$인 n-스텝 수익으로 탐색 가치 $\nu_{t+n}$에서 부트스트랩하고, 보드게임은 최종 결과를 그대로 타깃으로 쓴다. 이 리뷰의 $u_{t+1}$이 이 글의 $r_t$다.

## 참고문헌

- Richard S. Sutton, Andrew G. Barto, *Reinforcement Learning: An Introduction, 2nd ed.*, MIT Press 2018. <https://openlibrary.org/books/OL27372328M>
- Richard S. Sutton, *Learning to predict by the methods of temporal differences*, Machine Learning 1988. <https://doi.org/10.1007/BF00115009>
- John Schulman, Philipp Moritz, Sergey Levine 외, *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, arXiv 2015. <https://arxiv.org/abs/1506.02438>
