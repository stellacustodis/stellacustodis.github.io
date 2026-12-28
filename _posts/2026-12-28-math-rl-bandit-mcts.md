---
title: "밴딧과 UCB, 몬테카를로 트리 탐색"
date: 2026-12-28 06:05:00 +0900
categories:
  - AI
  - Math
tags: [math, reinforcement-learning, bandit, ucb, mcts]
description: "후회를 틈으로 분해하고 호에프딩 부등식으로 UCB1의 로그 상계를 유도한 뒤 UCT, PUCT, 방문 횟수 표적, 부호와 할인을 반영한 역전파까지 잇는다."
permalink: /posts/math-rl-bandit-mcts/
math: true
---

[MuZero](/posts/mastering-atari-go-chess-and-shogi-by-planning-w/)의 탐색은 트리의 각 노드에서 다음 점수가 가장 큰 행동을 고른다. 리뷰의 식 (2)이다.

$$
\hat{Q}(s,a)+P(s,a)\,\frac{\sqrt{\sum_b N(s,b)}}{1+N(s,a)}
\left(c_1+\log\frac{\sum_b N(s,b)+c_2+1}{c_2}\right)
$$

$\hat{Q}$는 지금까지 본 평균 가치, $N$은 방문 횟수, $P$는 정책 네트워크가 준 사전 확률이다. 첫 항은 이용이고 둘째 항은 탐험 보너스다. 이런 보너스의 원형은 밴딧 문제의 UCB1이며, 거기서는 보너스의 크기가 확률 부등식에서 정해진다. 아래에서는 UCB1의 신뢰 폭과 후회 상계를 유도하고, 같은 규칙을 트리에 옮긴 UCT와 위 식의 PUCT가 그 유도에서 무엇을 물려받고 무엇을 잃는지 따진다.

## 후회의 분해와 탐욕 정책의 선형 후회

팔이 $K\ge2$개 있다. 팔 $a$를 $i$번째로 당겼을 때의 보상을 $X_{a,i}\in[0,1]$로 쓴다. 같은 팔의 보상 $X_{a,1},X_{a,2},\dots$는 독립이고 평균 $\mu_a$인 같은 분포를 따르며, 서로 다른 팔의 보상도 독립이라고 둔다. 라운드 $t$에 팔 $a_t$를 골라 보상 $r_t$를 받는다. $a_t$는 이전 라운드까지의 선택과 보상 $\mathcal{F}_{t-1}$만 보고 정한다. 무작위로 고를 때는 그 난수가 보상과 독립이어야 한다.

$$
\mu^\ast=\max_a\mu_a,\qquad
\Delta_a=\mu^\ast-\mu_a,\qquad
N_a(n)=\sum_{t=1}^n\mathbf{1}\lbrace a_t=a\rbrace
$$

$\Delta_a\ge0$를 팔 $a$의 틈(gap)이라 한다. **후회**(regret)는 매번 최선의 팔을 당겼을 때의 기대 보상과 실제 기대 보상의 차이다. 보상이 유계이므로 아래 기댓값은 모두 존재한다.

$$
\begin{aligned}
\mathcal{R}_n
&=n\mu^\ast-\mathbb{E}\Big[\sum_{t=1}^n r_t\Big]
&&\text{정의}\\
&=n\mu^\ast-\sum_{t=1}^n
\mathbb{E}\big[\mathbb{E}[r_t\mid\mathcal{F}_{t-1},a_t]\big]
&&\text{조건부 기댓값}\\
&=\mathbb{E}\Big[\sum_{t=1}^n(\mu^\ast-\mu_{a_t})\Big]
&&\text{안쪽은 }\mu_{a_t}\\
&=\mathbb{E}\Big[\sum_{t=1}^n\sum_{a=1}^K
\Delta_a\mathbf{1}\lbrace a_t=a\rbrace\Big]
&&\text{팔별로 나눔}\\
&=\sum_{a=1}^K\Delta_a\,\mathbb{E}[N_a(n)]
&&\text{합의 순서 교환}
\end{aligned}
\tag{1}
$$

셋째 줄은 새로 당긴 보상이 과거와 독립이라는 조건을 쓴다. 식 (1)에 따라 후회를 묶는 일은 나쁜 팔을 당긴 횟수를 묶는 일이 된다.

탐욕 정책은 이 횟수를 묶지 못할 수 있다. 팔마다 한 번씩 당긴 뒤 표본평균이 가장 큰 팔만 고른다고 하자. 두 팔의 보상이 평균 $\mu_1=0.7$, $\mu_2=0.4$인 베르누이 분포라면 다음 사건을 생각할 수 있다.

- 팔 1의 첫 보상이 0이고 팔 2의 첫 보상이 1이다. 확률은 $(1-0.7)\times0.4=0.12$다.
- 이후 팔 2를 $m$번 당긴 시점의 표본평균은 첫 보상 덕분에 $1/m$ 이상이다. 항상 0보다 크다.
- 팔 1의 표본평균은 0에 머문다. 따라서 팔 1은 다시 선택되지 않고 $N_2(n)=n-1$이다.

다른 사건의 기여를 0 이상으로만 두면 하한이 나온다.

$$
\mathcal{R}_n\ge\Delta_2\times0.12\,(n-1)
=0.3\times0.12\,(n-1)=0.036\,(n-1)
$$

$n=1000$이면 $35.964$ 이상이고 $n$에 비례해 커진다. 보상이 결정적이면 한 번씩만 당겨도 최선을 알 수 있으므로, 탐욕 정책의 후회가 모든 문제에서 선형인 것은 아니다. 표본에 잡음이 있을 때 선형이 되는 문제가 존재한다는 뜻이다.

[탐험과 이용, SARSA와 Q-learning](/posts/math-rl-q-learning/)에서 다룬 $\varepsilon$-탐욕도 $\varepsilon$을 상수로 두면 선형이다. 매 라운드 각 팔이 확률 $\varepsilon/K$ 이상으로 뽑히므로 $\mathcal{R}_n\ge(\varepsilon/K)\,n\sum_a\Delta_a$다. 탐험을 하되, 이미 나쁘다고 확인된 팔에는 덜 해야 한다.

## 호에프딩 부등식이 정하는 신뢰 폭

팔 하나를 $s$번 당긴 표본평균 $\hat{\mu}_s=\frac1s\sum_{i=1}^sX_i$가 참 평균 $\mu$에서 얼마나 벗어날 수 있는지 묶는다. 먼저 $X\in[0,1]$ 하나의 로그 적률생성함수를 본다.

$$
\psi(\lambda)=\log\mathbb{E}\big[e^{\lambda(X-\mu)}\big]
$$

$X$가 유계이므로 기댓값은 모든 $\lambda$에서 유한한 양수이고, 미분과 기댓값의 순서를 바꿀 수 있다. 원래 분포에 $e^{\lambda(X-\mu)}/\mathbb{E}[e^{\lambda(X-\mu)}]$를 곱해 다시 가중한 분포의 기댓값과 분산을 $\mathbb{E}_\lambda$, $\operatorname{Var}_\lambda$로 쓴다.

$$
\begin{aligned}
\psi'(\lambda)
&=\frac{\mathbb{E}[(X-\mu)e^{\lambda(X-\mu)}]}
{\mathbb{E}[e^{\lambda(X-\mu)}]}
=\mathbb{E}_\lambda[X-\mu]
&&\text{로그의 미분}\\
\psi''(\lambda)
&=\mathbb{E}_\lambda[(X-\mu)^2]-(\mathbb{E}_\lambda[X-\mu])^2
&&\text{몫의 미분}\\
&=\operatorname{Var}_\lambda(X)
&&\text{분산의 정의}\\
&\le\mathbb{E}_\lambda\big[(X-\tfrac12)^2\big]\le\tfrac14
&&X\in[0,1]
\end{aligned}
$$

마지막 줄의 첫 부등호는 제곱 편차의 기댓값이 평균을 중심으로 잡을 때 가장 작다는 사실이고, 둘째는 $X$와 $\tfrac12$의 거리가 $\tfrac12$ 이하라는 사실이다. $\psi(0)=0$, $\psi'(0)=\mathbb{E}[X-\mu]=0$이므로 테일러 전개의 나머지항에서 $0$과 $\lambda$ 사이의 어떤 $\xi$에 대해 다음이 성립한다.

$$
\psi(\lambda)=\frac{\lambda^2}{2}\psi''(\xi)\le\frac{\lambda^2}{8}
$$

이제 $u>0$, $\lambda>0$으로 꼬리 확률을 묶는다.

$$
\begin{aligned}
\Pr(\hat{\mu}_s-\mu\ge u)
&=\Pr\big(e^{\lambda\sum_i(X_i-\mu)}\ge e^{\lambda su}\big)
&&\text{지수는 증가}\\
&\le e^{-\lambda su}\,
\mathbb{E}\big[e^{\lambda\sum_i(X_i-\mu)}\big]
&&\text{마르코프}\\
&=e^{-\lambda su}\prod_{i=1}^s
\mathbb{E}\big[e^{\lambda(X_i-\mu)}\big]
&&\text{독립}\\
&\le\exp\big(-\lambda su+s\lambda^2/8\big)
&&\text{위의 상계}
\end{aligned}
$$

지수는 $\lambda$의 볼록 이차식이다. 미분해서 0으로 두면 $-su+s\lambda/4=0$, 즉 $\lambda=4u$다. 대입하면 $-4su^2+2su^2=-2su^2$이다.

$$
\Pr(\hat{\mu}_s-\mu\ge u)\le e^{-2su^2},\qquad
\Pr(\hat{\mu}_s-\mu\le-u)\le e^{-2su^2}
\tag{2}
$$

둘째 식은 $1-X_i\in[0,1]$에 첫째 식을 적용한 것이다. 이것이 호에프딩 부등식이며, 쓴 조건은 독립과 $[0,1]$ 유계뿐이다.

허용할 실패 확률을 $\delta\in(0,1)$로 정하고 $e^{-2su^2}=\delta$를 풀면 폭은 $u=\sqrt{\log(1/\delta)/(2s)}$다. UCB1은 라운드 $t$에서 $\delta=t^{-4}$를 쓴다.

$$
c_{t,s}=\sqrt{\frac{\log t^4}{2s}}=\sqrt{\frac{2\log t}{s}}
\tag{3}
$$

처음 $K$라운드에는 팔마다 한 번씩 당기고, $t>K$에서는 표본평균에 이 폭을 더한 상한이 가장 큰 팔을 고른다.

$$
a_t=\arg\max_a\left[\hat{\mu}_a(t-1)
+\sqrt{\frac{2\log t}{N_a(t-1)}}\right]
\tag{4}
$$

$\hat{\mu}_a(t-1)$은 $t-1$라운드까지 팔 $a$에서 얻은 보상의 평균이다. Auer 등의 원래 표기는 로그 안에 지금까지의 총 선택 횟수를 쓴다. 여기서는 증명의 첨자를 맞추려고 이번 라운드 번호를 썼고 차이는 1이다.

세 팔을 6번, 3번, 1번 당겨 성공이 4번, 1번, 0번 나왔다고 하자. 다음은 $t=11$이고 $2\log11=4.7958$이다.

| 팔 | 횟수 | 표본평균 | 보너스 | 점수 |
|---|---:|---:|---:|---:|
| 1 | 6 | 0.6667 | $\sqrt{4.7958/6}=0.8940$ | 1.5607 |
| 2 | 3 | 0.3333 | $\sqrt{4.7958/3}=1.2644$ | 1.5977 |
| 3 | 1 | 0.0000 | $\sqrt{4.7958/1}=2.1899$ | 2.1899 |

UCB1은 성공이 한 번도 없던 팔 3을 고른다. 표본 하나로는 그 팔이 나쁘다고 판단할 근거가 부족하기 때문이다.

## 하위 팔의 선택 횟수가 로그로 묶이는 이유

$\Delta_a>0$인 팔 $a$를 하나 고정하고 $\mathbb{E}[N_a(n)]$을 묶는다. 최선의 팔이 여럿이면 그중 하나를 $\ast$로 정한다. 양의 정수 $\ell$에 대해, 이미 당긴 횟수가 $\ell$보다 작을 때 일어난 선택은 많아야 $\ell$번이다.

$$
N_a(n)\le\ell+\sum_{t=K+1}^n
\mathbf{1}\lbrace a_t=a,\ N_a(t-1)\ge\ell\rbrace
\tag{5}
$$

라운드 $t$에 팔 $a$가 뽑혔고, 그때까지의 횟수가 $N_a(t-1)=s$, $N_\ast(t-1)=s'$라고 하자. 팔 $a$의 점수가 최선 팔의 점수 이상이므로 다음이 성립한다.

$$
\hat{\mu}_{a,s}+c_{t,s}\ge\hat{\mu}_{\ast,s'}+c_{t,s'}
$$

그러면 아래 세 사건 중 적어도 하나가 일어난다.

1. $\hat{\mu}_{\ast,s'}\le\mu^\ast-c_{t,s'}$: 최선 팔이 크게 과소평가되었다.
2. $\hat{\mu}_{a,s}\ge\mu_a+c_{t,s}$: 팔 $a$가 크게 과대평가되었다.
3. $\mu^\ast<\mu_a+2c_{t,s}$: 폭이 아직 틈보다 넓다.

셋 다 아니라고 가정하면 차례로 1, 3, 2의 부정을 써서 모순이 나온다.

$$
\hat{\mu}_{\ast,s'}+c_{t,s'}>\mu^\ast
\ge\mu_a+2c_{t,s}>\hat{\mu}_{a,s}+c_{t,s}
$$

3번은 횟수가 충분하면 일어날 수 없다. $2c_{t,s}\le\Delta_a$를 제곱해 풀면 다음 조건이 된다.

$$
\frac{8\log t}{s}\le\Delta_a^2
\quad\Longleftrightarrow\quad
s\ge\frac{8\log t}{\Delta_a^2}
$$

그래서 $\ell=\lceil8\log n/\Delta_a^2\rceil$로 잡는다. $t\le n$이고 $s\ge\ell$이면 3번은 배제되고 1번이나 2번만 남는다.

여기서 주의할 점이 있다. $N_a(t-1)$은 과거 보상에 의존하는 확률변수라 식 (2)의 $s$ 자리에 바로 넣을 수 없다. 대신 가능한 모든 고정된 $s$와 $s'$에 대해 확률을 더한다. $s$를 고정하면 $\hat{\mu}_{a,s}$는 처음 $s$개 보상의 평균이므로 식 (2)가 적용되고, 각 확률은 $e^{-2s\cdot2\log t/s}=t^{-4}$ 이하다.

$$
\begin{aligned}
&\Pr(a_t=a,\ N_a(t-1)\ge\ell)\\
&\quad\le\sum_{s'=1}^{t-1}t^{-4}+\sum_{s=\ell}^{t-1}t^{-4}
&&\text{합집합 상계}\\
&\quad\le2t\cdot t^{-4}=2t^{-3}\le2t^{-2}
&&\text{항은 }t\text{개 미만}
\end{aligned}
$$

합집합 상계는 사건 사이의 독립을 요구하지 않는다. 식 (5)에 기댓값을 취하고 $\lceil x\rceil\le x+1$과 $\sum_{t\ge1}t^{-2}=\pi^2/6$을 쓴다.

$$
\mathbb{E}[N_a(n)]\le\frac{8\log n}{\Delta_a^2}+1+\frac{\pi^2}{3}
\tag{6}
$$

$2t^{-3}$을 그대로 더하면 상수가 더 작아진다. $2t^{-2}$로 느슨하게 둔 것은 Auer 등의 정리와 같은 상수를 얻기 위해서다. 식 (6)에 $\Delta_a$를 곱해 식 (1)에 넣으면 UCB1의 후회 상계가 된다.

$$
\mathcal{R}_n\le\sum_{a:\Delta_a>0}\frac{8\log n}{\Delta_a}
+\left(1+\frac{\pi^2}{3}\right)\sum_{a=1}^K\Delta_a
\tag{7}
$$

$\delta=t^{-4}$를 고른 이유도 드러난다. 라운드마다 약 $2t$개의 사건을 더해도 전체 합이 유한할 만큼 실패 확률이 빨리 줄어야 한다.

앞의 두 팔 문제에서 $\Delta_2=0.3$, $n=10000$이면 첫 항은 $8\times9.2103/0.3=245.609$, 둘째 항은 $4.2899\times0.3=1.287$이다. 상계는 $246.896$이고, 같은 $n$에서 탐욕 정책의 하한은 $0.036\times9999=359.964$다.

## 노드마다 밴딧을 놓는 트리 탐색

몬테카를로 트리 탐색(Monte Carlo tree search, MCTS)은 현재 상태를 루트로 두고 트리를 조금씩 키운다. 각 엣지 $(s,a)$에 방문 횟수 $N(s,a)$와 평균 가치 $\hat{Q}(s,a)$를 저장하고, 시뮬레이션마다 네 단계를 거친다.

1. 선택: 루트에서 시작해 노드마다 점수가 가장 큰 행동을 따라 내려간다.
2. 확장: 트리에 없는 상태에 닿으면 새 노드로 추가한다.
3. 평가: 새 노드의 가치를 추정한다. 고전적인 방법은 끝까지 무작위로 진행한 수익을 쓰고, AlphaZero 계열은 가치 네트워크의 출력을 쓴다.
4. 역전파: 지나온 엣지의 $N$과 $\hat{Q}$를 갱신한다.

UCT는 선택 단계에서 노드 하나를 밴딧 하나로 보고 UCB1을 적용한다. $N(s)=\sum_bN(s,b)$이고, 방문하지 않은 행동의 점수는 무한대로 둔다.

$$
a=\arg\max_a\left[\hat{Q}(s,a)
+c\sqrt{\frac{\log N(s)}{N(s,a)}}\right]
\tag{8}
$$

수익이 $[0,1]$에 있을 때 $c=\sqrt2$가 식 (3)의 폭에 해당한다.

트리 안에서는 UCB1의 전제가 깨진다. 엣지 $(s,a)$로 내려가 얻는 수익은 그 아래 노드가 무엇을 고르는지에 달려 있고, 아래 노드의 선택은 방문이 쌓일수록 바뀐다. 자식 노드 아래에 값이 0과 1로 고정된 두 리프가 있다고 하자. 0인 리프부터 한 번씩 보고 나면 UCB1은 셋째와 넷째 방문에서 1을 고른다. 부모 엣지가 받는 수익은 $0,1,1,1$이고 평균은 $0,\ 0.5,\ 0.667,\ 0.75$로 움직인다. 같은 분포에서 나온 독립 표본이 아니다. Kocsis와 Szepesvári는 평균이 표류하지만 수렴하는 밴딧으로 분석을 확장해, 추가 가정 아래에서 시뮬레이션 수가 늘면 루트에서 틀린 행동을 고를 확률이 0으로 간다는 것을 보였다. 식 (7)을 노드마다 그대로 적용한 결과가 아니다.

### 한 사람 환경의 할인 역전파

이번 시뮬레이션의 경로를 $s_0,a_0,r_0,s_1,\dots,s_l$로 쓰고 리프의 추정 가치를 $v_l$이라 하자. 리프에서 루트로 올라가며 수익을 계산한다.

$$
G_l=v_l,\qquad G_k=r_k+\gamma G_{k+1}
\quad(k=l-1,\dots,0)
\tag{9}
$$

점화식을 펼치면 $G_k=\sum_{j=0}^{l-k-1}\gamma^jr_{k+j}+\gamma^{l-k}v_l$이다. 엣지 $(s_k,a_k)$에는 $G_k$를 평균에 넣는다. 이전 수익의 합이 $N\hat{Q}$이므로 새 평균은 다음과 같다.

$$
\hat{Q}\leftarrow\frac{N\hat{Q}+G_k}{N+1}
=\hat{Q}+\frac{G_k-\hat{Q}}{N+1},\qquad N\leftarrow N+1
$$

$\gamma=0.9$, $l=2$, $r_0=1$, $r_1=0$, $v_2=2$로 계산하면 다음과 같다.

| 엣지 | 수익 | 갱신 전 횟수와 평균 | 갱신 후 평균 |
|---|---|---|---|
| $(s_1,a_1)$ | $0+0.9\times2=1.8$ | 1회, 1.0 | $(1+1.8)/2=1.4$ |
| $(s_0,a_0)$ | $1+0.9\times1.8=2.62$ | 3회, 2.0 | $(6+2.62)/4=2.155$ |

### 두 사람 게임의 부호 바꿈

두 사람이 번갈아 두는 영합 게임에서는 한쪽의 가치가 $v$면 상대의 가치는 $-v$다. 중간 보상이 없고 $\gamma=1$이며, $v_l$은 $s_l$에서 둘 차례인 쪽의 관점이라고 하자. 엣지 $(s_k,a_k)$의 통계는 $s_k$에서 둘 차례인 쪽의 관점으로 저장한다. 한 수마다 관점이 바뀌므로 부호도 한 번씩 바뀐다.

$$
G_l=v_l,\qquad G_k=-G_{k+1}
\quad\Longrightarrow\quad G_k=(-1)^{l-k}v_l
\tag{10}
$$

$l=3$, $v_3=0.6$이면 $(s_2,a_2)$, $(s_1,a_1)$, $(s_0,a_0)$에 차례로 $-0.6$, $0.6$, $-0.6$이 들어간다. 이렇게 저장하면 누구의 차례든 선택 단계는 같은 $\arg\max$를 쓴다. 가치를 $[0,1]$의 승률로 나타내면 부호 대신 $G_k=1-G_{k+1}$이다.

## PUCT의 사전분포와 방문 횟수 표적

AlphaGo Zero와 AlphaZero의 선택 규칙은 정책 네트워크의 확률 $P(s,a)$를 보너스에 곱한다. 여기서 $P(s,a)$는 전이확률이 아니라 행동의 사전분포다.

$$
a=\arg\max_a\left[\hat{Q}(s,a)
+c\,P(s,a)\frac{\sqrt{\sum_bN(s,b)}}{1+N(s,a)}\right]
\tag{11}
$$

MuZero는 상수 $c$를 $c_1+\log\frac{\sum_bN(s,b)+c_2+1}{c_2}$로 바꾼다. $c_1=1.25$, $c_2=19652$에서 방문 합이 800이면 이 값은 약 $1.290$이라 $c_1$과 거의 같다.

앞의 세 팔에 사전분포 $(0.5,0.3,0.2)$와 $c=1.25$를 넣어 본다. $\sqrt{10}=3.1623$이다.

| 행동 | 횟수 | 평균 | 보너스 | 점수 |
|---|---:|---:|---:|---:|
| 1 | 6 | 0.6667 | $1.25\times0.5\times3.1623/7=0.2823$ | 0.9490 |
| 2 | 3 | 0.3333 | $1.25\times0.3\times3.1623/4=0.2965$ | 0.6298 |
| 3 | 1 | 0.0000 | $1.25\times0.2\times3.1623/2=0.3953$ | 0.3953 |

통계는 같지만 UCB1은 팔 3을, PUCT는 행동 1을 고른다. UCB1은 먼저 모든 팔을 한 번씩 당겨야 하지만, PUCT는 사전 확률이 낮은 행동을 건너뛸 수 있다. MuZero 리뷰에는 Ms. Pacman의 행동 8개보다 적은 6회 시뮬레이션으로도 학습이 되었다는 결과가 나온다. UCB1이라면 초기화도 끝나지 않는 횟수다.

### 방문 비율이 푸는 최적화 문제

노드 하나만 보고 $\hat{Q}$가 고정된 값 $Q_a$라고 하자. 모든 $P_a>0$이고 $N=\sum_aN_a$다. 식 (11)에서 뽑힌 행동은 분모가 커져 점수가 내려가고, 나머지는 $\sqrt{N}$이 커져 점수가 올라간다. 반복하면 점수들이 공통의 값 $m$ 근처에 모인다. 방문 횟수가 정수라 정확히 같지는 않으므로 아래는 근사다.

$$
\begin{aligned}
Q_a+\frac{cP_a\sqrt{N}}{1+N_a}&\approx m
&&\text{점수가 같음}\\
1+N_a&\approx\frac{cP_a\sqrt{N}}{m-Q_a}
&&N_a\text{로 풂}\\
\pi_a=\frac{N_a}{N}&\approx\frac{\beta P_a}{m-Q_a},
\quad\beta=\frac{c}{\sqrt{N}}
&&1/N\text{ 무시}
\end{aligned}
\tag{12}
$$

$m>\max_aQ_a$는 $\sum_a\pi_a=1$에서 정해진다. 이 식은 다음 문제의 해와 같다. MCTS를 정규화된 정책 최적화로 읽는 알려진 해석이다.

$$
\max_{\boldsymbol{\pi}}\ J(\boldsymbol{\pi})
=\sum_a\pi_aQ_a-\beta D_{\mathrm{KL}}(P\,\Vert\,\boldsymbol{\pi}),
\qquad\sum_a\pi_a=1
\tag{13}
$$

$-D_{\mathrm{KL}}(P\,\Vert\,\boldsymbol{\pi})=\sum_aP_a\log\pi_a-\sum_aP_a\log P_a$는 $\boldsymbol{\pi}$에 대해 강오목하다. 어느 $\pi_a$든 0으로 가면 $-\infty$가 되므로 최댓점은 내부에 하나뿐이고, 등식 제약만 [라그랑주 승수](/posts/math-convex-duality/) $m$으로 처리하면 된다.

$$
\frac{\partial}{\partial\pi_a}\Big[J-m\Big(\sum_b\pi_b-1\Big)\Big]
=Q_a+\frac{\beta P_a}{\pi_a}-m=0
\ \Longrightarrow\ \pi_a=\frac{\beta P_a}{m-Q_a}
$$

방문 비율을 정책 표적으로 쓰는 이유가 여기서 나온다. 최댓점 $\boldsymbol{\pi}^\star$의 목적값은 $\boldsymbol{\pi}=P$에서의 값보다 작지 않고, $D_{\mathrm{KL}}(P\,\Vert\,P)=0$이다.

$$
\sum_a\pi_a^\star Q_a
\ge\sum_aP_aQ_a+\beta D_{\mathrm{KL}}(P\,\Vert\,\boldsymbol{\pi}^\star)
\ge\sum_aP_aQ_a
$$

둘째 부등호는 [KL 발산의 비음성](/posts/math-kl-divergence/)이다. 고정된 $Q_a$로 잰 기대 가치는 사전분포보다 나빠지지 않으며, $Q_a$가 모두 같을 때만 $\boldsymbol{\pi}^\star=P$다. 이 개선은 탐색이 추정한 $Q_a$에 대한 것이라 추정이 틀리면 실제 가치의 개선까지 보장하지는 않는다.

$P=(0.5,0.5)$, $Q=(0.6,0.4)$, $c=1.5$, $N=100$이면 $\beta=0.15$다. $x=m-0.5$로 두고 합이 1이라는 조건을 정리한다.

$$
\begin{aligned}
\frac{0.075}{x-0.1}+\frac{0.075}{x+0.1}&=1
&&\text{합의 조건}\\
0.15x&=x^2-0.01
&&\text{분모를 곱함}\\
x&=\frac{0.15+\sqrt{0.0225+0.04}}{2}=0.2
&&x>0.1\text{인 근}
\end{aligned}
$$

$m=0.7$이고 $\pi_1=0.075/0.1=0.75$, $\pi_2=0.075/0.3=0.25$다. 기대 가치는 $0.5$에서 $0.55$로 오른다. $D_{\mathrm{KL}}(P\,\Vert\,\boldsymbol{\pi}^\star)=0.143841$이므로 목적값은 $0.55-0.15\times0.143841=0.528424$로, $P$에서의 값 $0.5$보다 크다.

AlphaGo Zero는 루트의 방문 횟수를 온도 $\tau>0$으로 바꿔 정책을 만든다.

$$
\pi(a\mid s)=\frac{N(s,a)^{1/\tau}}{\sum_bN(s,b)^{1/\tau}}
$$

네트워크 $p_{\boldsymbol{\theta}}$는 교차 엔트로피 $-\sum_a\pi(a\mid s)\log p_{\boldsymbol{\theta}}(a\mid s)$로 이 분포를 따라간다. 개선된 분포가 다음 탐색의 사전분포가 되고, 같은 개선이 반복된다.

$\hat{Q}$가 가장 큰 행동을 표적으로 삼으면 적게 방문한 행동의 잡음에 끌려간다. 식 (2)에서 $\delta=0.05$인 단측 폭은 표본 1개일 때 $1.2239$로 보상 범위 전체보다 넓고, 6개일 때 $0.4996$이다. 한 번 방문해 우연히 1을 얻은 행동은 $\hat{Q}$로는 1등이지만 방문 비율로는 작은 몫만 받는다.

### UCB1의 후회 보장이 넘어오지 않는 이유

PUCT의 보너스는 식 (2)에서 나온 신뢰 폭이 아니다. 독립이고 $[0,1]$에 있는 보상을 가정해도 증명의 한 단계가 끊긴다. 폭 $u=cP\sqrt{t}/(1+s)$를 식 (2)에 넣으면 실패 확률의 상계는 다음과 같다.

$$
e^{-2su^2}=\exp\left(-2c^2P^2\frac{s\,t}{(1+s)^2}\right)
$$

$s$가 $t$에 비례해 $s=\rho t$이면 $t\to\infty$에서 $\exp(-2c^2P^2/\rho)$로 간다. $cP=0.5$, $\rho=0.5$면 $e^{-1}\approx0.368$이다. UCB1의 $t^{-4}$와 달리 0으로 줄지 않으므로 라운드에 대해 더한 합이 유한하다는 논증을 쓸 수 없다.

잡음이 없는 경우에도 증가 속도가 다르다. $m=\max_bQ_b+\beta$를 넣으면 식 (12)의 분모가 모두 $\beta$ 이상이라 합이 1 이하이고, 합은 $m$에 대해 감소한다. 따라서 $0<m-\max_bQ_b\le\beta$이고 $N\to\infty$에서 $m\to\max_bQ_b$다. $\Delta_a=\max_bQ_b-Q_a>0$인 행동의 방문은 다음처럼 는다.

$$
N_a\approx\frac{cP_a\sqrt{N}}{m-Q_a}
\approx\frac{cP_a}{\Delta_a}\sqrt{N}
$$

식 (6)의 $\log N$이 아니라 $\sqrt{N}$이다. 사전 확률이 0이면 문제가 더 직접적이다. 최선의 행동에 $P_a=0$이 붙고 초기값이 $\hat{Q}=0$이면, 다른 행동의 평균이 양수로 유지되는 한 그 행동은 한 번도 선택되지 않는다. 이때 후회는 선형이다.

이 논의는 식 (7)의 보장이 옮겨 오지 않는다는 뜻이지, PUCT가 실제 탐색에서 나쁘다는 뜻은 아니다. 사전분포가 좋으면 적은 시뮬레이션을 유망한 행동에 모을 수 있고, AlphaZero 계열은 그 이점을 쓴다.

## 시뮬레이션으로 확인하는 후회와 방문 비율

첫 부분은 두 팔 베르누이 문제에서 후회를 두 방법으로 잰다. 하나는 식 (1)의 틈 분해이고, 다른 하나는 실제로 받은 보상의 합이다. 둘째 부분은 고정된 $Q$로 PUCT를 반복한 방문 비율과 식 (13)의 해를 비교한다.

```python
import math
import numpy as np
from scipy.optimize import brentq

mu = np.array([0.7, 0.4])
gap = mu.max() - mu
n, runs = 10_000, 1_000
rng = np.random.default_rng(0)
rows = np.arange(runs)

def play(bonus):
    count, total = np.zeros((runs, 2)), np.zeros((runs, 2))
    for t in range(1, n + 1):
        if t <= 2:
            a = np.full(runs, t - 1)              # 팔마다 한 번씩
        else:
            a = np.argmax(total / count + bonus(t, count), axis=1)
        count[rows, a] += 1
        total[rows, a] += rng.random(runs) < mu[a]
    by_gap = (count.mean(axis=0) * gap).sum()     # 식 (1)
    by_reward = n * mu.max() - total.sum(axis=1).mean()
    return by_gap, by_reward

def puct_share(q, prior, c, sims):
    visits = np.zeros(len(q))
    for _ in range(sims):
        score = q + c * prior * math.sqrt(visits.sum()) / (1 + visits)
        visits[np.argmax(score)] += 1
    return visits / sims

def regularized(q, prior, beta):                  # 식 (13)의 해
    excess = lambda m: np.sum(beta * prior / (m - q)) - 1
    m = brentq(excess, q.max() + 1e-9, q.max() + beta + 1e-6)
    return beta * prior / (m - q)

greedy = play(lambda t, count: 0.0)
ucb1 = play(lambda t, count: np.sqrt(2 * math.log(t) / count))
upper = 8 * math.log(n) / 0.3 + (1 + math.pi**2 / 3) * 0.3
print(f"greedy  gap={greedy[0]:.1f} reward={greedy[1]:.1f} lower={0.036*(n-1):.1f}")
print(f"ucb1    gap={ucb1[0]:.1f} reward={ucb1[1]:.1f} upper={upper:.1f}")

q, prior = np.array([0.7, 0.5, 0.2]), np.array([0.2, 0.5, 0.3])
c, sims = 1.25, 3200
share = puct_share(q, prior, c, sims)
print("puct visit share  ", np.round(share, 4))
print("regularized policy", np.round(regularized(q, prior, c / math.sqrt(sims)), 4))
print(f"mean Q: prior={prior @ q:.4f} visits={share @ q:.4f}")
```

```text
greedy  gap=479.9 reward=479.2 lower=360.0
ucb1    gap=47.4 reward=46.5 upper=246.9
puct visit share   [0.9331 0.0538 0.0131]
regularized policy [0.9329 0.054  0.0131]
mean Q: prior=0.4500 visits=0.6827
```

두 방법으로 잰 후회는 표본 오차 안에서 일치한다. 탐욕 정책의 후회는 한 사건만 센 하한보다 크고, UCB1의 후회는 식 (7)의 상계보다 작다. PUCT의 방문 비율은 식 (13)의 해와 정수 방문에서 오는 $K/N$ 정도의 오차로 맞고, 방문 비율로 잰 평균 $Q$는 사전분포로 잰 값보다 크다.

## 조건과 표기에 따라 결과가 달라지는 곳

**보상 범위.** 식 (3)은 보상이 $[0,1]$에 있을 때의 폭이다. 범위가 $[b,b+R]$이면 $(X-b)/R$에 식 (2)를 적용한 뒤 되돌려야 하므로 폭은 $R\sqrt{2\log t/N_a}$다. 승패를 $\pm1$로 두면 $R=2$라 보너스도 두 배여야 한다. MuZero가 $\hat{Q}$를 트리 안의 최솟값과 최댓값으로 정규화하는 것은 사전분포 항과 크기를 맞추는 처리이며, 이 정규화로 UCB1의 조건이 채워지지는 않는다.

**상계가 의미를 갖는 구간.** 어떤 정책이든 후회는 $n\max_a\Delta_a$ 이하다. $\Delta_2=0.3$, $n=100$이면 식 (7)의 값은 $124.091$이지만 최악의 후회는 $30$이다. 이 구간의 상계는 아무 정보도 주지 않는다. 틈이 작을수록 필요한 $n$은 $1/\Delta_a^2$에 비례해 커진다.

**MuZero의 첨자.** MuZero는 $s^{k-1}$에서 고른 행동과 그 보상을 $a^k$, $r^k$로 적는다. 이 글의 $a_{k-1}$, $r_{k-1}$이다. 리뷰의 식 (3)은 $s^k$ 이후의 수익 $G^k$를 정의하고 식 (4)는 그 값을 엣지 $(s^{k-1},a^k)$의 평균에 넣는다. 적힌 대로 읽으면 이 평균에는 $r^k$가 들어 있지 않다. 행동 가치로 비교하려면 $r^k+\gamma G^k$의 평균이 필요하다. 식 (9)는 처음부터 이 값을 엣지에 넣는다.

**부호를 바꾸는 횟수.** 식 (10)은 네트워크가 둘 차례인 쪽의 가치를 낸다고 가정한다. 방금 둔 쪽의 가치를 내는 네트워크라면 리프에서 부호를 한 번 더 바꿔야 한다. 이를 놓치면 모든 엣지의 부호가 뒤집혀 탐색이 지는 수를 고른다.

**방문이 없는 노드.** 식 (11)에서 $\sum_bN(s,b)=0$이면 모든 보너스가 0이라 첫 선택에 사전분포가 반영되지 않는다. 방문하지 않은 행동의 초기값 $\hat{Q}=0$도 범위에 따라 뜻이 다르다. $[-1,1]$에서는 무승부이고 $[0,1]$에서는 패배다. 뒤의 경우 새 행동을 시도하는 빈도가 줄어든다.

## MuZero의 탐색식과 RLVR의 문맥 밴딧

- [MuZero](/posts/mastering-atari-go-chess-and-shogi-by-planning-w/): 식 (2)의 pUCT로 은닉 상태 트리의 행동을 고르고, 식 (3)과 (4)로 할인된 예측 보상과 리프 가치를 역전파하며, 식 (5)로 $\hat{Q}$를 $[0,1]$로 정규화한다.
- [Demystifying RL Post-Training](/posts/demystifying-reinforcement-learning-post-trainin/): 전이가 결정적이고 보상이 끝에만 주어지는 RLVR을 문맥 밴딧으로 보아, 프롬프트를 문맥으로 두고 응답 전체를 팔 하나로 다루는 목적함수를 쓴다.

## 참고문헌

- Richard S. Sutton, Andrew G. Barto, *Reinforcement Learning: An Introduction, 2nd ed.*, MIT Press 2018. <https://openlibrary.org/books/OL27372328M>
- Peter Auer, Nicolò Cesa-Bianchi, Paul Fischer, *Finite-time Analysis of the Multiarmed Bandit Problem*, Machine Learning 2002. <https://doi.org/10.1023/A:1013689704352>
- Levente Kocsis, Csaba Szepesvári, *Bandit Based Monte-Carlo Planning*, Lecture Notes in Computer Science 2006. <https://doi.org/10.1007/11871842_29>
- David Silver, Julian Schrittwieser, Karen Simonyan 외, *Mastering the game of Go without human knowledge*, Nature 2017. <https://doi.org/10.1038/nature24270>
- Julian Schrittwieser, Ioannis Antonoglou, Thomas Hubert 외, *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*, arXiv 2019. <https://arxiv.org/abs/1911.08265>
- Cameron B. Browne, Edward Powley, Daniel Whitehouse 외, *A Survey of Monte Carlo Tree Search Methods*, IEEE Transactions on Computational Intelligence and AI in Games 2012. <https://doi.org/10.1109/TCIAIG.2012.2186810>
