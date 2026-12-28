---
title: "최대 엔트로피 강화학습과 SAC, 결정론적 정책 경사"
date: 2026-12-28 06:07:00 +0900
categories:
  - AI
  - Math
tags: [math, reinforcement-learning, maximum-entropy, sac, ddpg, td3]
description: "엔트로피를 더한 목적함수에서 볼츠만 정책과 log-sum-exp 가치를 유도하고, SAC의 손실과 온도 조절, 결정론적 정책 경사와 TD3까지 단계별로 잇는다."
permalink: /posts/math-rl-max-entropy/
math: true
---

[FlashSAC](/posts/flashsac-fast-and-stable-off-policy-reinforcemen/) 리뷰의 크리틱 타깃은 $y=r+\gamma(\min_j Q_{\bar{\boldsymbol{\phi}}_j}(s',a')-\alpha\log\pi_{\boldsymbol{\theta}}(a'\mid s'))$이고, 정책 손실에는 부호가 반대인 $+\alpha\log\pi_{\boldsymbol{\theta}}(a\mid s)$가 들어 있다. 보통의 벨만 타깃에는 없는 항이다. 이 항은 학습을 돕는 임의의 벌점이 아니라, 목적함수에 정책의 엔트로피를 더했을 때 벨만 방정식에서 따라 나오는 항이다.

이 글은 그 목적함수에서 출발해 최적 정책이 볼츠만 분포임을 유도하고, SAC의 손실 세 개(크리틱, 액터, 온도)를 얻는다. 이어서 엔트로피를 없애고 정책의 분산을 0으로 보낸 쪽에 있는 결정론적 정책 경사와 DDPG, TD3를 다룬다. 행동은 $a$로 적고, 성분별 계산이 필요한 곳에서만 벡터 $\mathbf{a}\in\mathbb{R}^d$로 적는다.

## 엔트로피를 더한 목적함수와 soft 벨만 연산자

상태 $s$에서 정책의 엔트로피는 다음과 같다.

$$
\mathcal{H}(\pi(\cdot\mid s))=-\mathbb{E}_{a\sim\pi(\cdot\mid s)}[\log\pi(a\mid s)]
$$

**최대 엔트로피 목적함수**는 매 시점의 보상에 엔트로피를 온도 $\alpha>0$만큼 더한 것이다.

$$
J(\pi)=\mathbb{E}_{\tau\sim\pi}\Big[\sum_{t\ge0}\gamma^t
\big(r_t+\alpha\,\mathcal{H}(\pi(\cdot\mid s_t))\big)\Big]
$$

$0\le\gamma<1$, 보상은 유계, $\sup_s\mathbb{E}_{a\sim\pi}\lvert\log\pi(a\mid s)\rvert<\infty$라고 가정한다. 그러면 급수가 절대수렴하고 기댓값과 합의 순서를 바꿀 수 있다. 보상과 $\alpha$를 함께 $c>0$배 하면 $J$도 $c$배가 될 뿐이므로 최적 정책은 그대로다. 정책을 정하는 것은 보상과 $\alpha$의 비율이다.

행동이 유한 개면 $0\le\mathcal{H}\le\log n$이다($n$은 행동 수). 연속 행동에서는 $\pi$가 밀도이고 $\mathcal{H}$는 미분 엔트로피이므로 음수가 될 수 있다. 1차원 가우시안의 엔트로피는 $\frac12\log(2\pi e\sigma^2)$이고, $\sigma<1/\sqrt{2\pi e}\approx0.2420$이면 음수다. $\sigma=0.15$에서는 약 $-0.4782$다. 행동 집합이 $[-1,1]^d$이면 위로는 $d\log2$를 넘지 못하지만 아래로는 한계가 없다. 정책이 한 점에 몰릴수록 $-\infty$로 간다.

### 가치함수의 재귀식

이 글의 $V^\pi$와 $Q^\pi$는 엔트로피를 포함한 soft 가치다. $\alpha=0$이면 보통의 가치함수로 돌아간다. 엔트로피를 표본의 로그확률로 바꿔 적으면

$$
V^\pi(s)=\mathbb{E}_\pi\Big[\sum_{t\ge0}\gamma^t
\big(r_t-\alpha\log\pi(a_t\mid s_t)\big)\,\Big|\,s_0=s\Big]
$$

이다. $t=0$ 항을 떼어 내고 나머지에서 $\gamma$를 하나 묶는다. 나머지 합은 마르코프 성질에 따라 $s_1$만의 함수 $V^\pi(s_1)$이 된다.

$$
\begin{aligned}
V^\pi(s)&=\mathbb{E}_{a\sim\pi}\big[r(s,a)-\alpha\log\pi(a\mid s)
+\gamma\,\mathbb{E}_{s'\sim P}[V^\pi(s')]\big]\\
&=\mathbb{E}_{a\sim\pi}\big[Q^\pi(s,a)-\alpha\log\pi(a\mid s)\big]
\end{aligned}
\tag{1}
$$

여기서 $Q^\pi$를 다음과 같이 정의했다.

$$
Q^\pi(s,a)=r(s,a)+\gamma\,\mathbb{E}_{s'\sim P(\cdot\mid s,a)}[V^\pi(s')]
\tag{2}
$$

$Q^\pi(s,a)$에는 지금 고른 행동 $a$의 $-\alpha\log\pi(a\mid s)$가 들어 있지 않다. 다음 상태부터의 엔트로피만 들어 있다. 식 (1)을 식 (2)에 넣으면 $Q$만의 방정식이 되고, 그 우변이 soft 벨만 연산자다.

$$
(\mathcal{T}^\pi Q)(s,a)=r(s,a)+\gamma\,
\mathbb{E}_{s'\sim P,\,a'\sim\pi}\big[Q(s',a')-\alpha\log\pi(a'\mid s')\big]
$$

### 축약

유계인 두 함수 $Q_1,Q_2$에 연산자를 적용해 빼면 $r$과 $\alpha\log\pi$는 두 식에서 같으므로 사라진다.

$$
\begin{aligned}
\lvert(\mathcal{T}^\pi Q_1-\mathcal{T}^\pi Q_2)(s,a)\rvert
&=\gamma\,\lvert\mathbb{E}_{s',a'}[Q_1(s',a')-Q_2(s',a')]\rvert\\
&\le\gamma\,\mathbb{E}_{s',a'}\lvert Q_1(s',a')-Q_2(s',a')\rvert\\
&\le\gamma\,\lVert Q_1-Q_2\rVert_\infty
\end{aligned}
$$

둘째 줄은 옌센 부등식, 셋째 줄은 평균이 상한을 넘지 못한다는 사실이다. 따라서 $\mathcal{T}^\pi$는 $\gamma$-축약이고, 유계함수 공간에서 유일한 고정점 $Q^\pi$를 가지며, 반복 오차는 매번 $\gamma$배 이하로 준다. 엔트로피 항은 보상에 더해진 상수처럼 행동할 뿐 축약을 깨지 않는다. 축약에서 수렴을 얻는 논증은 [가치함수와 벨만 방정식, 정책 반복과 가치 반복](/posts/math-rl-dynamic-programming/)과 같다. 이 결론은 표 형태의 $Q$에 대한 것이고, 신경망으로 $Q$를 근사하면 [함수 근사와 DQN](/posts/math-rl-dqn/)에서 본 발산 조건이 다시 적용된다.

## 볼츠만 정책과 log-sum-exp 가치

### 한 상태에서의 변분

상태를 고정하고 $Q(a)$가 주어졌을 때 식 (1)의 우변을 가장 크게 만드는 밀도를 찾는다.

$$
F(\pi)=\int\pi(a)\big(Q(a)-\alpha\log\pi(a)\big)\,da,
\qquad\int\pi(a)\,da=1
$$

유한한 행동이면 적분을 합으로 읽는다. $Z=\int\exp(Q(a)/\alpha)\,da$가 유한한 양수라고 가정한다. 제약에 승수 $\lambda$를 붙이고, $\pi>0$인 밀도를 임의의 방향 $h$로 $\varepsilon$만큼 흔든다. $\varepsilon$에 대한 미분과 적분을 바꿀 수 있다고 가정하면, $\frac{d}{d\varepsilon}(\pi+\varepsilon h)\log(\pi+\varepsilon h)$가 $\varepsilon=0$에서 $h\log\pi+h$이므로 다음을 얻는다.

$$
\frac{d}{d\varepsilon}\Big[F+\lambda\Big(1-\int\pi\Big)\Big]_{\varepsilon=0}
=\int h(a)\big(Q(a)-\alpha\log\pi(a)-\alpha-\lambda\big)\,da
$$

이 값이 모든 $h$에 대해 0이려면 괄호가 0이어야 한다. $\log\pi$에 대해 풀고 지수를 취한다.

$$
\begin{aligned}
\log\pi(a)&=\frac{Q(a)}{\alpha}-1-\frac{\lambda}{\alpha}\\
\pi(a)&=\exp\Big(\frac{Q(a)}{\alpha}\Big)\exp\Big(-1-\frac{\lambda}{\alpha}\Big)
\end{aligned}
$$

둘째 인자는 $a$와 무관하므로 정규화 조건으로 정해지고 $1/Z$이 된다. 최적 후보는 볼츠만 분포다.

$$
\pi^\ast(a)=\frac{\exp(Q(a)/\alpha)}{Z},\qquad Z=\int\exp(Q(a)/\alpha)\,da
\tag{3}
$$

정류점이라는 사실만으로는 최댓값인지 알 수 없다. 식 (3)의 로그를 취하면 $Q(a)=\alpha\log\pi^\ast(a)+\alpha\log Z$이고, 이를 $F$에 넣는다.

$$
\begin{aligned}
F(\pi)&=\mathbb{E}_\pi[\alpha\log\pi^\ast(a)+\alpha\log Z-\alpha\log\pi(a)]\\
&=\alpha\log Z-\alpha\,D_{\mathrm{KL}}(\pi\,\Vert\,\pi^\ast)
\end{aligned}
\tag{4}
$$

KL 발산은 0 이상이고 두 분포가 거의 어디서나 같을 때만 0이다([엔트로피와 KL 발산, 옌센 부등식](/posts/math-kl-divergence/)). 따라서 $\pi^\ast$는 유일한 최대점이고 최댓값은 log-sum-exp다.

$$
V(s)=\alpha\log\int\exp\big(Q(s,a)/\alpha\big)\,da,
\qquad\pi^\ast(a\mid s)=\exp\Big(\frac{Q(s,a)-V(s)}{\alpha}\Big)
\tag{5}
$$

행동이 유한 개면 $\pi^\ast$는 [온도가 있는 소프트맥스](/posts/math-softmax-temperature/)다.

### 온도를 0으로 보내면 max가 된다

행동이 $n$개이고 $M=\max_i Q_i$라 하자. 지수의 합은 가장 큰 항 하나보다 크거나 같고, 가장 큰 항의 $n$배보다 작거나 같다.

$$
e^{M/\alpha}\le\sum_{i=1}^n e^{Q_i/\alpha}\le n\,e^{M/\alpha}
$$

로그를 취하고 $\alpha>0$을 곱한다.

$$
M\le\alpha\log\sum_{i=1}^n e^{Q_i/\alpha}\le M+\alpha\log n
$$

$\alpha\to0$이면 양끝이 $M$으로 모인다. 정책에서는 최댓값이 아닌 행동의 비율 $\exp((Q_i-M)/\alpha)$가 0으로 가므로, 확률은 최대 행동들에 균등하게 모인다. $\alpha\to\infty$이면 모든 비율 $\exp((Q_i-Q_j)/\alpha)$가 1로 가서 균등분포가 된다.

연속 행동에서는 왼쪽 부등식이 성립하지 않을 수 있다. $Q(a)=-\frac{k}{2}(a-b)^2$, $k>0$이고 행동이 실수 전체라면 식 (3)은 평균 $b$, 분산 $\alpha/k$인 가우시안이고, 가우시안 적분 $Z=\sqrt{2\pi\alpha/k}$에서

$$
V=\alpha\log Z=\frac{\alpha}{2}\log\frac{2\pi\alpha}{k}
$$

이다. $k=4$, $\alpha=0.5$를 넣으면 $V=0.25\log(\pi/4)\approx-0.0604$로 $\max_a Q=0$보다 작다. 정책의 미분 엔트로피가 음수여서 생기는 일이다.

극한 자체는 상자 모양의 유계 행동 집합 $\mathcal{A}$와 연속인 $Q$에서도 $\max$다. 부피를 $\operatorname{vol}$로 적으면 위로는 $V\le M+\alpha\log\operatorname{vol}(\mathcal{A})$이다. 아래로는 임의의 $\varepsilon>0$에 대해 $\{a:Q(a)>M-\varepsilon\}$의 부피 $v_\varepsilon$이 양수이므로 $V\ge M-\varepsilon+\alpha\log v_\varepsilon$이다. $\alpha\to0$ 다음 $\varepsilon\to0$을 취하면 된다.

### soft 최적 벨만 방정식

각 상태에서 식 (5)를 쓰면 soft 최적 연산자가 나온다.

$$
(\mathcal{T}^\ast Q)(s,a)=r(s,a)+\gamma\,\mathbb{E}_{s'\sim P}
\Big[\alpha\log\int\exp\big(Q(s',a')/\alpha\big)\,da'\Big]
$$

행동 집합이 유한하거나 부피가 유한하다고 가정한다. $\varepsilon=\lVert Q_1-Q_2\rVert_\infty$라 두면 $Q_1\le Q_2+\varepsilon$이고, 지수함수와 로그가 증가함수이므로

$$
\begin{aligned}
\alpha\log\int e^{Q_1/\alpha}\,da'
&\le\alpha\log\Big(e^{\varepsilon/\alpha}\int e^{Q_2/\alpha}\,da'\Big)\\
&=\alpha\log\int e^{Q_2/\alpha}\,da'+\varepsilon
\end{aligned}
$$

이다. $Q_1$과 $Q_2$를 바꿔도 같으므로 log-sum-exp의 차이는 $\varepsilon$ 이하이고, $\mathcal{T}^\ast$도 $\gamma$-축약이다. 유일한 고정점을 $Q^\ast$라 한다.

$Q^\ast$가 모든 정책의 상한이라는 것도 같은 재료로 나온다. 식 (4)에서 임의의 $\pi$에 대해 $\mathcal{T}^\pi Q^\ast\le\mathcal{T}^\ast Q^\ast=Q^\ast$이다. $\mathcal{T}^\pi$는 $Q_1\le Q_2$이면 $\mathcal{T}^\pi Q_1\le\mathcal{T}^\pi Q_2$인 단조 연산자이므로, 양변에 거듭 적용하면 $(\mathcal{T}^\pi)^kQ^\ast\le Q^\ast$이고 극한에서 $Q^\pi\le Q^\ast$다. $Q^\ast$로 만든 볼츠만 정책에서는 첫 부등식이 등식이므로 $Q^{\pi^\ast}=Q^\ast$다.

### 제한된 정책족에서의 정책 개선

연속 행동에서 볼츠만 분포를 그대로 표집하기는 어렵다. SAC은 가우시안처럼 다루기 쉬운 정책족 $\Pi$ 안에서 볼츠만 분포에 가장 가까운 정책을 고른다.

$$
\pi_{\text{new}}(\cdot\mid s)=\arg\min_{\pi'\in\Pi}
D_{\mathrm{KL}}\Big(\pi'(\cdot\mid s)\,\Big\Vert\,
\frac{\exp(Q^{\pi_{\text{old}}}(s,\cdot)/\alpha)}{Z(s)}\Big)
\tag{6}
$$

$\pi_{\text{old}}\in\Pi$이면 새 정책의 KL은 이전 정책의 KL 이하다. 식 (4)에서 KL이 작을수록 $F$가 크므로 모든 $s$에서 다음이 성립한다.

$$
\mathbb{E}_{a\sim\pi_{\text{new}}}
\big[Q^{\pi_{\text{old}}}(s,a)-\alpha\log\pi_{\text{new}}(a\mid s)\big]
\ge V^{\pi_{\text{old}}}(s)
$$

이 부등식을 식 (2)의 $V^{\pi_{\text{old}}}(s')$에 넣으면 $Q^{\pi_{\text{old}}}\le\mathcal{T}^{\pi_{\text{new}}}Q^{\pi_{\text{old}}}$이다. $\mathcal{T}^{\pi_{\text{new}}}$의 단조성을 반복해서 쓰고, 축약으로 수렴하는 극한을 취한다.

$$
Q^{\pi_{\text{old}}}\le\mathcal{T}^{\pi_{\text{new}}}Q^{\pi_{\text{old}}}
\le(\mathcal{T}^{\pi_{\text{new}}})^2Q^{\pi_{\text{old}}}
\le\cdots\to Q^{\pi_{\text{new}}}
$$

평가와 개선을 번갈아 하면 $Q$는 위로 유계인 단조열이라 수렴한다. 극한 정책이 식 (6)의 최소 조건을 만족한다고 가정하면, 모든 $\pi\in\Pi$에 대해 $\mathcal{T}^\pi Q^\infty\le Q^\infty$이고 앞 절과 같은 논증으로 $Q^\pi\le Q^\infty$다. 이 증명은 부등식이 모든 상태에서 성립할 것을 요구한다. 신경망이 매개변수를 공유하면서 리플레이 상태의 평균 KL만 줄이면 일부 상태에서는 KL이 늘 수 있고, 그때 단조 개선은 보장되지 않는다.

## SAC의 크리틱·액터 손실과 tanh 로그밀도

### 크리틱

식 (2)의 고정점 조건을 제곱 오차로 바꾸면 크리틱 손실이다. $\mathcal{D}$는 리플레이 버퍼, $\bar{\boldsymbol{\phi}}_j$는 이동 평균으로 따라가는 타깃 매개변수다.

$$
\begin{aligned}
\mathcal{L}_Q(\boldsymbol{\phi}_i)&=\mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}
\big[\tfrac12\big(Q_{\boldsymbol{\phi}_i}(s,a)-y\big)^2\big]\\
y&=r+\gamma\Big(\min_{j=1,2}Q_{\bar{\boldsymbol{\phi}}_j}(s',a')
-\alpha\log\pi_{\boldsymbol{\theta}}(a'\mid s')\Big)
\end{aligned}
$$

$y$는 상수로 취급해 기울기를 끊는다. $s'$이 종료 상태면 괄호 전체를 0으로 둔다. $r$과 $s'$은 환경이 $(s,a)$에서 정하는 값이라 과거 정책이 모은 것을 써도 되지만, $a'$은 $\mathcal{T}^\pi$의 정의대로 현재 정책에서 새로 뽑아야 한다. 최솟값은 $\mathcal{T}^\pi$에는 없는 장치로, TD3 절에서 다룬다.

이 한 스텝 회귀에는 중요도 가중치가 필수가 아니다. 제곱 오차를 $(s,a)$마다 따로 최소화하면 답은 조건부 평균 $\mathbb{E}[y\mid s,a]$이고, 이 값은 버퍼가 그 쌍을 얼마나 자주 담는지와 무관하기 때문이다. 조건은 두 가지다. 버퍼가 현재 정책을 따라 도달하는 상태·행동 쌍까지 포함해야 하고, $Q$가 쌍마다 값을 따로 맞출 수 있어야 한다. 버퍼에 없는 $(s',a')$에서는 크리틱의 값을 바로잡을 표본이 없어 그 오차가 타깃으로 들어간다([오프라인 강화학습과 모방학습: 분포 이동](/posts/math-rl-offline-imitation/)). 표현력이 제한된 신경망에서는 버퍼의 분포가 어느 쌍의 오차를 더 줄일지를 정하므로 해도 그 분포에 따라 달라진다.

### 액터

식 (6)의 KL을 정의대로 풀면

$$
D_{\mathrm{KL}}=\mathbb{E}_{a\sim\pi_{\boldsymbol{\theta}}}
\big[\log\pi_{\boldsymbol{\theta}}(a\mid s)-Q(s,a)/\alpha+\log Z(s)\big]
$$

이다. $\log Z(s)$는 $\boldsymbol{\theta}$와 무관하므로 버리고, 양수 $\alpha$를 곱해도 최소점은 같다. 상태를 버퍼에서 뽑아 평균하면 액터 손실이 된다.

$$
\mathcal{L}_\pi(\boldsymbol{\theta})=\mathbb{E}_{s\sim\mathcal{D},\,a\sim\pi_{\boldsymbol{\theta}}}
\Big[\alpha\log\pi_{\boldsymbol{\theta}}(a\mid s)
-\min_{i=1,2}Q_{\boldsymbol{\phi}_i}(s,a)\Big]
\tag{7}
$$

표본의 분포가 $\boldsymbol{\theta}$에 의존하므로 $\mathbf{a}=f_{\boldsymbol{\theta}}(\boldsymbol{\epsilon};s)$, $\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$로 무작위성을 분리한다([재매개변수화 기울기](/posts/math-monte-carlo-gradient/)). $f_{\boldsymbol{\theta}}$, $\log\pi_{\boldsymbol{\theta}}$, $Q$가 미분 가능하고 미분과 기댓값을 바꿀 수 있다고 가정한다. $\boldsymbol{\theta}$는 밀도의 매개변수로 한 번, 표본 $\mathbf{a}$를 통해 또 한 번 들어가므로 연쇄 법칙은 두 항을 낸다. $\mathbf{J}_f=\partial f_{\boldsymbol{\theta}}/\partial\boldsymbol{\theta}$이고, 최솟값으로 고른 크리틱을 $Q$로 적는다.

$$
\begin{aligned}
\nabla_{\boldsymbol{\theta}}\mathcal{L}_\pi=\mathbb{E}_{s,\boldsymbol{\epsilon}}\Big[
&\alpha\nabla_{\boldsymbol{\theta}}\log\pi_{\boldsymbol{\theta}}(\mathbf{a}\mid s)\\
&+\mathbf{J}_f^\top\big(\alpha\nabla_{\mathbf{a}}\log\pi_{\boldsymbol{\theta}}(\mathbf{a}\mid s)
-\nabla_{\mathbf{a}}Q(s,\mathbf{a})\big)\Big]_{\mathbf{a}=f_{\boldsymbol{\theta}}(\boldsymbol{\epsilon};s)}
\end{aligned}
\tag{8}
$$

첫 항의 $\nabla_{\boldsymbol{\theta}}$는 $\mathbf{a}$를 고정한 미분이다. 기댓값은 $\int\nabla_{\boldsymbol{\theta}}\pi_{\boldsymbol{\theta}}\,d\mathbf{a}=\nabla_{\boldsymbol{\theta}}1=\mathbf{0}$이므로, 이 항을 빼도 추정량은 편향되지 않고 분산만 달라진다. 자동미분으로 $\log\pi_{\boldsymbol{\theta}}(f_{\boldsymbol{\theta}}(\boldsymbol{\epsilon};s)\mid s)$를 미분하면 두 항이 모두 들어간다.

앞의 이차 예로 식 (7)이 볼츠만 분포를 찾는지 볼 수 있다. $\pi=\mathcal{N}(\mu,\sigma^2)$, $Q=-\frac{k}{2}(a-b)^2$이면 $\mathbb{E}[(a-b)^2]=(\mu-b)^2+\sigma^2$이므로

$$
\mathcal{L}_\pi=-\frac{\alpha}{2}\log(2\pi e\sigma^2)
+\frac{k}{2}\big((\mu-b)^2+\sigma^2\big)
$$

이다. $\mu$로 미분한 $k(\mu-b)=0$에서 $\mu=b$, $\sigma$로 미분한 $-\alpha/\sigma+k\sigma=0$에서 $\sigma^2=\alpha/k$다. 이 경우에는 볼츠만 분포가 정책족 안에 있으므로 식 (3)과 정확히 같은 답이 나온다.

### tanh 압축의 보정

행동 범위가 $[-1,1]^d$이면 가우시안 표본 $\mathbf{u}\sim\rho(\cdot\mid s)=\mathcal{N}(\boldsymbol{\mu},\operatorname{diag}(\boldsymbol{\sigma}^2))$을 $\mathbf{a}=\tanh(\mathbf{u})$로 누른다. 성분별 tanh는 $\mathbb{R}^d$에서 $(-1,1)^d$로 가는 미분 가능한 일대일 함수이고, 야코비안은 $\operatorname{diag}(1-\tanh^2u_i)$로 유한한 $\mathbf{u}$에서 모든 대각 성분이 양수다. [변수변환](/posts/math-change-of-variables/) 공식으로 밀도를 행동식 절댓값으로 나누고 로그를 취한다.

$$
\log\pi(\mathbf{a}\mid s)=\log\rho(\mathbf{u}\mid s)
-\sum_{i=1}^d\log\big(1-\tanh^2u_i\big)
\tag{9}
$$

$\lvert u_i\rvert$가 크면 $1-\tanh^2u_i$가 부동소수점에서 0이 된다. 이를 피하려고 지수로 풀어 쓴다.

$$
\begin{aligned}
1-\tanh^2u&=\frac{4}{(e^u+e^{-u})^2}
=\frac{4e^{-2u}}{(1+e^{-2u})^2}\\
\log(1-\tanh^2u)&=2\big(\log2-u-\log(1+e^{-2u})\big)
\end{aligned}
$$

첫 줄의 둘째 등호는 분모에서 $e^{2u}$를 묶어 낸 것이다. 마지막 식도 적힌 순서대로 계산하면 $u$가 큰 음수일 때 $e^{-2u}$가 오버플로한다. 구현에서는 $\log(1+e^{-2u})$를 $\operatorname{softplus}(-2u)$, numpy라면 `np.logaddexp(0, -2 * u)`로 한 번에 계산한다. 그러면 양쪽 꼬리에서 모두 $2\log2-2\lvert u\rvert$에 가까운 유한한 값이 나온다.

$\mu=0$, $\sigma=1$, $u=1$이면 $\log\rho=-0.918939-0.5=-1.418939$, $\log(1-\tanh^21)=-0.867562$이므로 $\log\pi=-0.551377$이다.

식 (9)에 음수를 붙여 평균하면 $\mathcal{H}(\pi)=\mathcal{H}(\rho)+\mathbb{E}[\sum_i\log(1-\tanh^2u_i)]$이다. 로그 안이 1 이하이므로 압축된 정책의 엔트로피는 가우시안의 엔트로피보다 작다. $\frac12\log(2\pi e\sigma^2)$는 누르기 전의 값이다.

## 온도는 엔트로피 제약의 쌍대변수

$\alpha$를 손으로 정하는 대신 원하는 엔트로피 $\bar{\mathcal{H}}$를 정하고, 보상만 최대화하는 문제를 세운다.

$$
\max_\pi\ \mathbb{E}\Big[\sum_{t\ge0}\gamma^tr_t\Big]
\quad\text{s.t.}\quad
\mathbb{E}\Big[\sum_{t\ge0}\gamma^t
\big(\mathcal{H}(\pi(\cdot\mid s_t))-\bar{\mathcal{H}}\big)\Big]\ge0
$$

SAC 논문은 유한 지평에서 시점마다 제약을 두고 뒤에서부터 풀어 시점별 온도를 얻는다. 여기서는 할인된 합 하나로 제약을 묶었다. 시점별 제약보다 약하지만, 구현에서 쓰는 단일 $\alpha$가 바로 나온다. 승수 $\alpha\ge0$을 붙인 라그랑주 함수는 다음과 같다.

$$
\begin{aligned}
L(\pi,\alpha)&=\mathbb{E}\Big[\sum_{t\ge0}\gamma^t
\big(r_t+\alpha\mathcal{H}(\pi(\cdot\mid s_t))-\alpha\bar{\mathcal{H}}\big)\Big]\\
&=J(\pi)-\frac{\alpha\bar{\mathcal{H}}}{1-\gamma}
\end{aligned}
$$

$\alpha>0$을 고정하고 $\pi$로 최대화하는 문제가 앞 절들의 최대 엔트로피 강화학습이다. 쌍대함수 $g(\alpha)=\max_\pi L(\pi,\alpha)$는 $\alpha$에 대한 일차함수들의 최댓값이므로 볼록하다.

쌍대 문제 $\min_{\alpha\ge0}g(\alpha)$의 값이 원래 문제와 같으려면 강쌍대성이 필요하다. 변수를 $\rho(s,a)=d^\pi(s)\pi(a\mid s)$로 바꾸면 가능한 $\rho$의 집합은 선형 제약으로 정해지고, 보상은 $\rho$에 선형이며, 엔트로피의 합 $-\int\rho\log(\rho/\int\rho\,da)$는 $\rho$에 오목하다. 그래서 $\bar{\mathcal{H}}$보다 엔트로피가 엄격히 큰 정책이 있으면 슬레이터 조건으로 강쌍대성이 성립한다([라그랑주 쌍대와 KKT 조건](/posts/math-convex-duality/)). 신경망 매개변수 $\boldsymbol{\theta}$에 대해서는 볼록 문제가 아니므로 이 결론은 정책 공간 전체에서의 것이다.

최대화하는 정책 $\pi_\alpha$가 유일하고 포락선 정리의 조건이 성립한다고 가정하면, $g$의 미분은 $\pi_\alpha$를 고정하고 $L$을 $\alpha$로 미분한 값이다.

$$
g'(\alpha)=\int d^{\pi_\alpha}(s)\,
\big(\mathcal{H}(\pi_\alpha(\cdot\mid s))-\bar{\mathcal{H}}\big)\,ds
$$

$\gamma=0$이고 상태가 하나인 경우에는 직접 계산할 수 있다. 식 (5)에서 $g(\alpha)=\alpha\log Z(\alpha)-\alpha\bar{\mathcal{H}}$이고, 곱의 미분과 $Z'(\alpha)=-\int e^{Q/\alpha}Q/\alpha^2\,da$를 쓴다.

$$
\begin{aligned}
g'(\alpha)&=\log Z-\frac{1}{\alpha}\mathbb{E}_{\pi_\alpha}[Q]-\bar{\mathcal{H}}
=\mathcal{H}(\pi_\alpha)-\bar{\mathcal{H}}\\
g''(\alpha)&=\frac{1}{\alpha^3}\operatorname{Var}_{\pi_\alpha}(Q)\ge0
\end{aligned}
$$

첫 줄의 둘째 등호는 $-\log\pi_\alpha=\log Z-Q/\alpha$를 평균한 것이다. 둘째 줄은 $(\log Z)'=-\mathbb{E}[Q]/\alpha^2$과 $(\mathbb{E}[Q])'=-\operatorname{Var}(Q)/\alpha^2$을 넣으면 $\mathbb{E}[Q]/\alpha^2$ 항이 상쇄되어 남는다. $Q$를 고정하면 온도가 높을수록 엔트로피가 커진다는 뜻이기도 하다.

SAC은 $\pi_\alpha$를 현재 정책으로, 상태분포를 버퍼로 바꾼 손실을 경사하강으로 줄인다.

$$
\mathcal{L}(\alpha)=\mathbb{E}_{s\sim\mathcal{D},\,a\sim\pi_{\boldsymbol{\theta}}}
\big[-\alpha\big(\log\pi_{\boldsymbol{\theta}}(a\mid s)+\bar{\mathcal{H}}\big)\big]
$$

기울기는 평균 엔트로피에서 $\bar{\mathcal{H}}$를 뺀 값이다. 엔트로피가 목표보다 작으면 기울기가 음수이고 $\alpha$는 커진다. 양수를 유지하려고 $\log\alpha$를 매개변수로 쓰면 기울기에 양수 $\alpha$가 곱해질 뿐 방향은 같다.

SAC의 기본 목표는 $\bar{\mathcal{H}}=-d$, 곧 차원당 $-1$이다. 가우시안의 표준편차로 환산하면 $e^{-1}/\sqrt{2\pi e}\approx0.0890$이다. FlashSAC은 거꾸로 표준편차 0.15를 정해 두고 차원당 약 $-0.4782$를 목표로 삼는다. 두 목표 모두 음수이며, 미분 엔트로피에서는 정상적인 값이다.

## 결정론적 정책 경사에서 DDPG와 TD3로

### 정리의 유도

이 절에서는 $\alpha=0$이고 정책은 행동 하나를 내는 함수 $\mathbf{a}=\boldsymbol{\mu}_{\boldsymbol{\theta}}(s)$다. $r$, $P(s'\mid s,\mathbf{a})$, $\boldsymbol{\mu}_{\boldsymbol{\theta}}$와 그 미분이 연속이고 유계이며, 미분과 적분을 바꿀 수 있다고 가정한다. 확률이 없으므로 $V^{\boldsymbol{\mu}}(s)=Q^{\boldsymbol{\mu}}(s,\boldsymbol{\mu}_{\boldsymbol{\theta}}(s))$다. $\mathbf{J}_\mu(s)=\partial\boldsymbol{\mu}_{\boldsymbol{\theta}}(s)/\partial\boldsymbol{\theta}$로 적고 벨만 방정식을 미분한다.

$$
\begin{aligned}
\nabla_{\boldsymbol{\theta}}V^{\boldsymbol{\mu}}(s)
&=\nabla_{\boldsymbol{\theta}}\Big[r(s,\boldsymbol{\mu}_{\boldsymbol{\theta}}(s))
+\gamma\int P(s'\mid s,\boldsymbol{\mu}_{\boldsymbol{\theta}}(s))V^{\boldsymbol{\mu}}(s')\,ds'\Big]\\
&=\mathbf{J}_\mu^\top\nabla_{\mathbf{a}}\Big[r(s,\mathbf{a})
+\gamma\int P(s'\mid s,\mathbf{a})V^{\boldsymbol{\mu}}(s')\,ds'\Big]\\
&\quad+\gamma\int P(s'\mid s,\boldsymbol{\mu}_{\boldsymbol{\theta}}(s))
\nabla_{\boldsymbol{\theta}}V^{\boldsymbol{\mu}}(s')\,ds'
\end{aligned}
$$

둘째 줄은 행동을 거치는 경로이고 $\mathbf{a}=\boldsymbol{\mu}_{\boldsymbol{\theta}}(s)$에서 계산한다. 셋째 줄은 다음 상태의 가치가 $\boldsymbol{\theta}$에 의존하는 경로다. 둘째 줄의 대괄호는 $Q^{\boldsymbol{\mu}}(s,\mathbf{a})$이므로

$$
\nabla_{\boldsymbol{\theta}}V^{\boldsymbol{\mu}}(s)
=\mathbf{J}_\mu(s)^\top\nabla_{\mathbf{a}}Q^{\boldsymbol{\mu}}(s,\mathbf{a})
+\gamma\,\mathbb{E}_{s'}[\nabla_{\boldsymbol{\theta}}V^{\boldsymbol{\mu}}(s')]
$$

이다. 우변의 $\nabla_{\boldsymbol{\theta}}V^{\boldsymbol{\mu}}(s')$에 같은 식을 $K$번 대입하면 남는 항은 $\gamma^K\mathbb{E}[\nabla_{\boldsymbol{\theta}}V^{\boldsymbol{\mu}}(s_K)]$이고, 유계 가정에서 0으로 간다. 초기분포 $p_0$가 $\boldsymbol{\theta}$와 무관하므로 $s_0\sim p_0$로 평균하고 $\sum_t\gamma^t\Pr(s_t=s)=d^{\boldsymbol{\mu}}(s)$로 묶는다.

$$
\nabla_{\boldsymbol{\theta}}J=\int d^{\boldsymbol{\mu}}(s)\,
\mathbf{J}_\mu(s)^\top\nabla_{\mathbf{a}}Q^{\boldsymbol{\mu}}(s,\mathbf{a})
\big\vert_{\mathbf{a}=\boldsymbol{\mu}_{\boldsymbol{\theta}}(s)}\,ds
\tag{10}
$$

[확률적 정책 경사](/posts/math-policy-gradient/)와 달리 행동에 대한 적분과 $\nabla\log\pi$가 없다. 대신 $Q$가 행동에 대해 미분 가능해야 하므로 이산 행동에는 그대로 쓸 수 없다. 식 (8)에서 $\alpha=0$으로 두고 $f_{\boldsymbol{\theta}}(\boldsymbol{\epsilon};s)=\boldsymbol{\mu}_{\boldsymbol{\theta}}(s)$로 바꾸면 $-\mathbf{J}_\mu^\top\nabla_{\mathbf{a}}Q$만 남는다. 식 (8)은 최소화하는 손실의 기울기이고 식 (10)은 최대화하는 목적 $J$의 기울기라서 부호가 반대다. 상태분포의 차이를 빼면, SAC 액터의 손실 기울기에서 엔트로피와 노이즈를 제거하고 부호를 뒤집은 것이 결정론적 정책 경사다. 손실을 경사하강으로 줄이는 것과 $J$를 경사상승으로 키우는 것은 같은 방향의 갱신이다.

### DDPG가 바꾸는 부분

DDPG는 DQN의 리플레이 버퍼와 타깃 네트워크를 가져오고, 연속 행동에서 풀기 어려운 $\max_{a'}$를 타깃 액터의 출력으로 대신한다.

$$
\begin{aligned}
y&=r+\gamma\,Q_{\bar{\boldsymbol{\phi}}}\big(s',\boldsymbol{\mu}_{\bar{\boldsymbol{\theta}}}(s')\big)\\
\nabla_{\boldsymbol{\theta}}J&\approx\mathbb{E}_{s\sim\mathcal{D}}
\big[\mathbf{J}_\mu(s)^\top\nabla_{\mathbf{a}}Q_{\boldsymbol{\phi}}(s,\mathbf{a})
\big\vert_{\mathbf{a}=\boldsymbol{\mu}_{\boldsymbol{\theta}}(s)}\big]
\end{aligned}
$$

타깃 매개변수는 $\bar{\boldsymbol{\phi}}\leftarrow\kappa\boldsymbol{\phi}+(1-\kappa)\bar{\boldsymbol{\phi}}$로 천천히 따라간다. 리뷰와 원논문은 이 비율을 $\tau$로 적는다. 결정론적 정책은 스스로 탐색하지 않으므로 데이터를 모을 때만 행동에 노이즈를 더한다.

둘째 줄은 식 (10)의 $d^{\boldsymbol{\mu}}$를 버퍼의 분포로 바꾼 근사다. 버퍼 상태의 평균 가치 $\mathbb{E}_{s\sim\mathcal{D}}[Q^{\boldsymbol{\mu}}(s,\boldsymbol{\mu}_{\boldsymbol{\theta}}(s))]$를 정확히 미분하면 $\nabla_{\boldsymbol{\theta}}Q^{\boldsymbol{\mu}}(s,\mathbf{a})$라는 항이 하나 더 나온다. DDPG는 이 항을 버린다. $Q$를 고정하고 행동만 개선하는 정책 개선 단계로 읽으면 자연스럽지만, 식 (10)과 같은 기울기는 아니다.

### TD3의 세 수정

첫째 문제는 과대추정이다. 크리틱의 오차가 모든 행동에서 평균 0이어도, 액터가 오차가 양수인 쪽을 골라 올라가면 고른 행동의 추정값은 위로 치우친다. 참값이 $Q(a)=-\frac{k}{2}a^2$이고 추정값이 $\hat{Q}(a)=Q(a)+ga$, $g\sim\mathcal{N}(0,\varsigma^2)$라 하자. $\hat{Q}$를 최대화하는 행동은 $-ka+g=0$에서 $\hat{a}=g/k$이고, 두 함수에 넣어 평균하면

$$
\mathbb{E}[\hat{Q}(\hat{a})]=\frac{\mathbb{E}[g^2]}{2k}=\frac{\varsigma^2}{2k},
\qquad\mathbb{E}[Q(\hat{a})]=-\frac{\varsigma^2}{2k}
$$

이다. $k=2$, $\varsigma=0.6$이면 추정은 $0.09$, 실제는 $-0.09$다. TD3는 크리틱 두 개를 두고 작은 쪽을 타깃에 쓴다. $\min(x_1,x_2)=\frac12(x_1+x_2-\lvert x_1-x_2\rvert)$이므로 두 추정이 독립이고 $\mathcal{N}(m,\varsigma^2)$를 따르면, $X_1-X_2\sim\mathcal{N}(0,2\varsigma^2)$의 절댓값 평균 $2\varsigma/\sqrt{\pi}$에서

$$
\mathbb{E}[\min(X_1,X_2)]=m-\frac{\varsigma}{\sqrt{\pi}}\approx m-0.5642\,\varsigma
$$

를 얻는다. 편향이 사라지는 것이 아니라 아래로 바뀐다. 최솟값은 타깃에만 들어가고, 액터는 최솟값이 아니라 첫 크리틱 $Q_{\boldsymbol{\phi}_1}$의 기울기를 따라 올라간다. 그래도 아래쪽 편향을 택하는 근거는 두 편향이 퍼지는 방식의 차이다. 이 타깃으로 학습한 크리틱에서 어떤 행동의 값이 높게 잡히면 액터가 그쪽으로 옮겨 가고, 그 행동의 값이 다시 타깃에 들어가 오차가 커진다. 값이 낮게 잡힌 행동 쪽으로는 액터가 올라가지 않으므로 이 되먹임이 생기지 않는다. 두 크리틱의 오차가 완전히 같으면 최솟값은 아무 효과가 없다.

둘째 문제는 오차의 누적이다. 추정한 $\hat{Q}$의 평균 TD 오차를 $\delta(s,a)=r(s,a)+\gamma\mathbb{E}[\hat{Q}(s',a')]-\hat{Q}(s,a)$라 하면 $\hat{Q}(s,a)=r(s,a)-\delta(s,a)+\gamma\mathbb{E}[\hat{Q}(s',a')]$이다. 이 식을 자신에게 거듭 대입한다.

$$
\hat{Q}(s_0,a_0)=\mathbb{E}\Big[\sum_{t\ge0}\gamma^t
\big(r_t-\delta(s_t,a_t)\big)\Big]
$$

모든 곳에서 $\delta=-0.1$이고 $\gamma=0.99$이면 $\hat{Q}$는 $0.1/(1-0.99)=10$만큼 높다. 작은 잔차도 남아 있으면 크게 쌓인다. 액터가 매번 바뀌면 크리틱은 움직이는 정책을 평가하느라 잔차를 줄일 시간이 없다. TD3는 크리틱을 두 번 갱신할 때 액터와 타깃 네트워크를 한 번 갱신한다.

셋째 문제는 크리틱의 좁은 봉우리다. 결정론적 타깃은 $Q$를 한 점에서만 읽으므로 그 점에 생긴 잘못된 봉우리가 그대로 타깃이 된다. TD3는 타깃 행동에 잘린 노이즈를 더한다.

$$
\begin{aligned}
\tilde{\mathbf{a}}&=\operatorname{clip}\big(\boldsymbol{\mu}_{\bar{\boldsymbol{\theta}}}(s')
+\operatorname{clip}(\tilde{\boldsymbol{\epsilon}},-c,c),\,-1,\,1\big),
\quad\tilde{\boldsymbol{\epsilon}}\sim\mathcal{N}(\mathbf{0},\tilde{\sigma}^2\mathbf{I})\\
y&=r+\gamma\min_{j=1,2}Q_{\bar{\boldsymbol{\phi}}_j}(s',\tilde{\mathbf{a}})
\end{aligned}
$$

클리핑이 드물게 걸리고 $Q$가 충분히 매끄러우면, 테일러 전개에서 일차항은 노이즈의 평균이 0이라 사라지고 이차항이 남는다.

$$
\mathbb{E}[Q(s',\mathbf{a}+\tilde{\boldsymbol{\epsilon}})]
\approx Q(s',\mathbf{a})+\frac{\tilde{\sigma}^2}{2}
\operatorname{tr}\nabla_{\mathbf{a}}^2Q(s',\mathbf{a})
$$

봉우리에서는 헤시안의 대각합이 음수이고 뾰족할수록 절댓값이 크므로 타깃이 더 많이 깎인다. SAC은 $a'$을 확률적 정책에서 뽑으므로 별도의 노이즈 없이 비슷한 평균을 취한다.

| | DDPG | TD3 | SAC |
|---|---|---|---|
| 정책 | 결정론적 | 결정론적 | 확률적 |
| 타깃의 다음 행동 | 타깃 액터의 출력 | 타깃 액터의 출력과 잘린 노이즈 | 현재 정책의 새 표본 |
| 타깃의 가치 | 크리틱 하나 | 두 크리틱의 최솟값 | 두 크리틱의 최솟값에서 $\alpha\log\pi$를 뺀 값 |
| 액터가 받는 신호 | $\nabla_{\mathbf{a}}Q$ | 첫 크리틱의 $\nabla_{\mathbf{a}}Q$, 두 번에 한 번 | $\nabla_{\mathbf{a}}Q$와 엔트로피 기울기 |
| 탐색 | 행동에 더한 노이즈 | 행동에 더한 노이즈 | 정책 자체의 표본 |

## 두 행동 예와 코드

상태가 하나이고 어떤 행동을 해도 제자리로 돌아온다. 보상은 $r=(1,0)$, $\gamma=0.5$, $\alpha=1$이다. $Q_i=r_i+\gamma V$를 식 (5)에 넣으면 공통 항 $\gamma V$가 로그 밖으로 빠진다.

$$
V=\gamma V+\alpha\log\sum_ie^{r_i/\alpha}
\quad\Rightarrow\quad
V=\frac{\alpha\log\sum_ie^{r_i/\alpha}}{1-\gamma}
$$

$\log(e+1)=1.313262$이므로 $V^\ast=2.626523$, $Q^\ast=(2.313262,\,1.313262)$이다. 정책은 $Q$의 차이 1에서 $e/(e+1)=0.731059$와 $0.268941$이고, 엔트로피는 $0.731059\times0.313262+0.268941\times1.313262=0.582203$이다. 식 (1)로 되돌려 계산하면 $\mathbb{E}[Q]=2.044321$에 $\alpha\mathcal{H}=0.582203$을 더해 같은 값이 나온다.

$V_0=0$에서 soft 가치 반복을 하면 $V_1=1.313262$, $V_2=1.969893$, $V_3=2.298208$이다. $V^\ast$와의 차이는 $2.626523$, $1.313262$, $0.656631$, $0.328315$로 매번 $\gamma=0.5$배가 된다. 균등 정책의 가치는 $(0.5+\log2)/0.5=2.386294$이고, 그 $Q$의 차이도 1이라 정책 개선 한 번에 최적 정책이 되어 $2.626523$으로 오른다.

온도를 바꾸면 다음과 같다. 마지막 열은 같은 정책이 얻는 보상만의 가치다.

| $\alpha$ | $\pi(a_1)$ | $\mathcal{H}$ | $V^\ast$ | $\mathbb{E}[r]/(1-\gamma)$ |
|---:|---:|---:|---:|---:|
| 0.1 | 0.999955 | 0.000499 | 2.000009 | 1.999909 |
| 1 | 0.731059 | 0.582203 | 2.626523 | 1.462117 |
| 2 | 0.622459 | 0.662847 | 3.896308 | 1.244919 |

$\alpha$가 작아지면 $V^\ast$는 보통의 최적 가치 2로 간다. $\alpha$가 커지면 $V^\ast$는 오르지만 보상은 줄어든다. 서로 다른 온도의 soft 가치를 성능으로 비교할 수 없는 이유다.

목표 엔트로피를 $\bar{\mathcal{H}}=0.5$로 두고 $\alpha=1$에서 시작하면 온도 기울기는 $0.582203-0.5=0.082203$이다. 학습률 $\eta=0.5$로 한 번 내려가면 $\alpha=0.958898$이 되고, 엔트로피가 정확히 0.5가 되는 점은 $\alpha\approx0.7204$다.

다음 코드는 세 가지를 비교한다. log-sum-exp 값과 로짓을 직접 최적화한 값, tanh 밀도의 적분과 1, 그리고 식 (8)의 표본 평균과 행동 공간에서 수치 적분한 액터 손실의 유한차분이다. 코드의 $Q(a)=1.2a-2a^2$은 임의로 고른 함수다.

```python
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp

rng = np.random.default_rng(0)
alpha = 0.3

# 1) 이산 행동 5개: 닫힌 식과 로짓에 대한 직접 최적화
q = np.array([1.0, 0.2, -0.5, 0.8, 0.0])

def neg_objective(logits):
    logp = log_softmax(logits)
    return -np.sum(np.exp(logp) * (q - alpha * logp))

best = minimize(neg_objective, np.zeros(5), method="BFGS")
print(f"soft 가치: log-sum-exp {alpha * logsumexp(q / alpha):.5f}, 직접 최적화 {-best.fun:.5f}")

# 2) tanh 가우시안 정책의 액터 손실을 행동 공간에서 수치 적분
def log_pi(a, mu, log_sigma):
    u = np.arctanh(a)
    z = (u - mu) / np.exp(log_sigma)
    log_rho = -0.5 * z**2 - log_sigma - 0.5 * np.log(2 * np.pi)
    return log_rho - np.log(1 - a**2)

def actor_loss(mu, log_sigma):
    def f(a):
        lp = log_pi(a, mu, log_sigma)
        return np.exp(lp) * (alpha * lp - (1.2 * a - 2.0 * a**2))
    return quad(f, -1, 1, epsabs=1e-10, epsrel=1e-10, limit=200)[0]

mu, ls, h = 0.4, np.log(0.6), 1e-4
mass = quad(lambda a: np.exp(log_pi(a, mu, ls)), -1, 1)[0]
fd_mu = (actor_loss(mu + h, ls) - actor_loss(mu - h, ls)) / (2 * h)
fd_ls = (actor_loss(mu, ls + h) - actor_loss(mu, ls - h)) / (2 * h)
print(f"tanh 밀도의 적분: {mass:.6f}")

# 3) 재매개변수화 기울기: a = tanh(mu + sigma * eps)
eps = rng.standard_normal(400_000)
noise = np.exp(ls) * eps
a = np.tanh(mu + noise)
common = 2 * alpha * a - (1.2 - 4.0 * a) * (1 - a**2)
g_mu, g_ls = common, -alpha + common * noise
for name, fd, g in [("mu", fd_mu, g_mu), ("log sigma", fd_ls, g_ls)]:
    se = g.std() / np.sqrt(len(g))
    print(f"d/d {name}: 유한차분 {fd:.4f}, 표본 {g.mean():.4f} (표준오차 {se:.4f})")
```

```text
soft 가치: log-sum-exp 1.14571, 직접 최적화 1.14571
tanh 밀도의 적분: 1.000000
d/d mu: 유한차분 -0.0851, 표본 -0.0852 (표준오차 0.0021)
d/d log sigma: 유한차분 0.4167, 표본 0.4183 (표준오차 0.0012)
```

`common`의 $2\alpha a$는 tanh 보정에서 온다. $-\log(1-\tanh^2u)$를 $u$로 미분하면 $2\tanh u=2a$이기 때문이다. 식 (9)의 부호가 맞으면 밀도의 적분은 1이고, 두 기울기는 표본 오차 안에서 일치한다.

## 부호와 밀도, 기울기 경로에서 결과가 갈리는 곳

- 타깃과 손실의 부호. 타깃에는 $-\alpha\log\pi$가, 최소화하는 액터 손실에는 $+\alpha\log\pi$가 들어간다. 둘 다 엔트로피를 키우는 방향이다. 최대화하는 목적으로 적으면 $Q-\alpha\log\pi$이고, 엔트로피 기호로 쓰면 $Q+\alpha\mathcal{H}$다.
- 엔트로피를 가치에 넣는지 여부. 최대 엔트로피 강화학습에서는 미래의 엔트로피가 $Q$에 들어 있어서, 엔트로피가 높은 상태로 가는 행동도 가치가 오른다. 액터 손실에만 현재 상태의 엔트로피를 더하고 수익은 보상으로만 계산하면, 상태별 최적 정책은 보통의 $Q$에 대한 볼츠만 분포이고 식 (5)의 고정점과 다르다.
- tanh 보정의 누락. $\log\rho(\mathbf{u})$를 $\log\pi(\mathbf{a})$ 대신 쓰면 엔트로피 항은 $\sum_i\log\sigma_i$에 상수를 더한 값이라 위로 한계가 없다. $Q$는 유계인 행동 집합에서 유계이므로 $\boldsymbol{\sigma}$를 끝없이 키우는 쪽이 손실을 줄인다. 실제 행동은 $\pm1$에 몰린다. 보정을 넣으면 엔트로피는 $d\log2$를 넘지 못한다.
- 행동의 단위와 종료. $\mathbf{a}$를 $c$배로 늘리면 로그밀도에서 $d\log c$를 더 빼야 하고, 미분 엔트로피는 $d\log c$만큼 커진다. 에피소드 길이가 정책과 무관하면 이 이동은 상수라 최적 정책을 바꾸지 않는다. 정책이 종료 시점을 바꿀 수 있으면 매 시점 더해지는 상수가 오래 버티기나 빨리 끝내기를 유리하게 만든다. 엔트로피가 음수인 구간에서는 매 시점이 비용이 된다.
- 끊을 곳과 이을 곳. 크리틱 손실에서는 $y$ 전체의 기울기를 끊는다. 액터 손실에서는 $\boldsymbol{\phi}$를 갱신하지 않되 $Q$의 행동 입력으로 가는 기울기는 이어 두어야 한다. $Q$ 값을 통째로 끊으면 식 (8)에서 $\nabla_{\mathbf{a}}Q$가 사라지고 엔트로피만 남는다.
- 온도 갱신의 방향. $\mathcal{L}(\alpha)$의 부호를 뒤집으면 엔트로피가 모자랄 때 $\alpha$가 줄어 정책이 더 좁아진다. 제약을 어길수록 더 어기는 되먹임이 된다.

## 리뷰에서 이 식이 놓인 자리

- [FlashSAC](/posts/flashsac-fast-and-stable-off-policy-reinforcemen/): 식 (2)와 식 (5)가 이 글의 액터 손실과 크리틱 타깃이고, 식 (7)은 목표 엔트로피를 행동 표준편차 0.15로 환산해 행동 차원이 다른 과제에 함께 쓴다.
- [TD-MPC2](/posts/td-mpc2-scalable-robust-world-models-for-continu/): 최대 엔트로피 확률 정책을 정책 사전으로 학습하며, 식 (4)에 적힌 $-\beta\mathcal{H}$의 부호가 최대화 방향과 맞지 않는 문제를 리뷰에서 다룬다.
- [DreamerV3](/posts/mastering-diverse-control-tasks-through-world-mo/): 액터 손실에 고정 가중치의 엔트로피를 더하고 수익은 보상과 가치로만 계산하며, 목표 엔트로피를 고정한 제약 최적화는 희소 보상에서 탐색이 느리다고 비교한다.
- [Dreamer](/posts/dream-to-control-learning-behaviors-by-latent-im/): 식 (3)의 행동 모델이 tanh로 변환한 가우시안의 재매개변수화 표본이고, 비교표에서 DDPG와 SAC의 정책 기울기가 $Q$를 통과하고 전이는 통과하지 않는다고 구분한다.

## 참고문헌

- Tuomas Haarnoja, Haoran Tang, Pieter Abbeel 외, *Reinforcement Learning with Deep Energy-Based Policies*, arXiv 2017. <https://arxiv.org/abs/1702.08165>
- Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel 외, *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*, arXiv 2018. <https://arxiv.org/abs/1801.01290>
- Tuomas Haarnoja, Aurick Zhou, Kristian Hartikainen 외, *Soft Actor-Critic Algorithms and Applications*, arXiv 2018. <https://arxiv.org/abs/1812.05905>
- Timothy P. Lillicrap, Jonathan J. Hunt, Alexander Pritzel 외, *Continuous control with deep reinforcement learning*, arXiv 2015. <https://arxiv.org/abs/1509.02971>
- Scott Fujimoto, Herke van Hoof, David Meger, *Addressing Function Approximation Error in Actor-Critic Methods*, arXiv 2018. <https://arxiv.org/abs/1802.09477>
