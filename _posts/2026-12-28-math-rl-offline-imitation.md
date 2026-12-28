---
title: "오프라인 강화학습과 모방학습: 분포 이동"
date: 2026-12-28 06:08:00 +0900
categories:
  - AI
  - Math
tags: [math, reinforcement-learning, offline-rl, imitation-learning, dagger, iql]
description: "행동 복제의 εT² 오류 누적, 데이터 밖 행동의 과대추정, 중요도비의 분산을 유도하고 AWR, CQL, IQL의 최적해와 성립 조건을 계산한다."
permalink: /posts/math-rl-offline-imitation/
math: true
---

[Foundation Models in Robotics 리뷰](/posts/foundation-models-in-robotics-applications-chall/)의 식 (9)는 시연 데이터에서 $\sum_t\log\pi_{\boldsymbol{\theta}}(a_t\mid s_t,l)$의 평균을 키운다. 보상 없이 시연 행동의 확률만 높이는 목적함수다. 같은 리뷰는 이 식에 따라오는 문제로 폐루프 분포 이동을 든다. 정책이 낸 행동이 로봇을 시연이 덮지 않는 상태로 데려가면 성능이 떨어진다.

보상이 달린 고정 데이터로 Q 함수를 배워도 비슷한 문제가 생긴다. 이번에는 상태뿐 아니라 벨만 목표 안의 행동이 데이터를 벗어난다. 아래에서는 두 분포 이동이 만드는 손실의 크기를 유도하고, AWR, CQL, IQL이 각각 어떤 최적화 문제의 해인지 계산한다. 데이터를 모은 행동 정책은 $\pi_\beta$, 데이터는 $\mathcal{D}$로 쓴다. 상태와 행동은 유한하다고 두며, 연속이면 적분이 존재한다는 조건 아래 합을 적분으로 바꾼다.

## 행동 복제: 최대우도에서 εT²까지

### 전이확률이 사라지는 조건부 최대우도

길이 $T$인 궤적 $\tau=(s_0,a_0,\dots,s_{T-1},a_{T-1})$의 확률은 초기분포, 정책, 전이확률의 곱이다. 데이터에 나온 항이 모두 양수라면 로그를 취할 수 있다.

$$
\begin{aligned}
\log p_{\boldsymbol{\theta}}(\tau)
&=\log p_0(s_0)+\sum_{t=0}^{T-2}\log P(s_{t+1}\mid s_t,a_t)\\
&\quad+\sum_{t=0}^{T-1}\log\pi_{\boldsymbol{\theta}}(a_t\mid s_t)
\end{aligned}
$$

첫 줄에는 $\boldsymbol{\theta}$가 없다. 따라서 궤적 우도를 최대화하는 문제와 $\sum_t\log\pi_{\boldsymbol{\theta}}(a_t\mid s_t)$를 최대화하는 문제는 해가 같다. **행동 복제**(behavioral cloning)는 이 조건부 최대우도 추정이며, 전이확률을 몰라도 된다.

표본이 충분히 많을 때 무엇을 맞추는지는 $\log\pi_\beta$를 더하고 빼면 드러난다. 데이터의 상태 분포를 $d^{\mathcal{D}}(s)$라 한다.

$$
\begin{aligned}
&\mathbb{E}_{s\sim d^{\mathcal{D}},\,a\sim\pi_\beta}[-\log\pi_{\boldsymbol{\theta}}(a\mid s)]\\
&=\mathbb{E}\left[-\log\pi_\beta(a\mid s)\right]
+\mathbb{E}\left[\log\frac{\pi_\beta(a\mid s)}{\pi_{\boldsymbol{\theta}}(a\mid s)}\right]\\
&=\mathbb{E}_{s\sim d^{\mathcal{D}}}\left[H(\pi_\beta(\cdot\mid s))
+D_{\mathrm{KL}}(\pi_\beta\,\Vert\,\pi_{\boldsymbol{\theta}})\right]
\end{aligned}
$$

엔트로피 $H$는 $\boldsymbol{\theta}$와 무관하므로 행동 복제는 $D_{\mathrm{KL}}(\pi_\beta\,\Vert\,\pi_{\boldsymbol{\theta}})$를 줄인다. KL의 성질은 [엔트로피와 KL 발산](/posts/math-kl-divergence/)에 있다. 기댓값이 $d^{\mathcal{D}}$에 대해서만 걸린다는 점이 뒤의 문제를 만든다. 데이터에 없는 상태에서 정책이 무엇을 하든 이 손실은 바뀌지 않는다.

전문가가 결정론적이고 그 행동이 $a^E(s)$라면, $\log x\le x-1$에 $x=\pi(a^E(s)\mid s)>0$을 넣어 다음을 얻는다.

$$
1-\pi(a^E(s)\mid s)\le-\log\pi(a^E(s)\mid s)
$$

좌변은 전문가와 다른 행동을 낼 확률이다. 이산 행동에서는 음의 로그우도가 작으면 불일치 확률도 작다.

### 첫 오류 뒤를 모두 잃는다고 보면 T²이 나온다

걸음 수는 $T$, 할인은 없고, 보상은 $0\le r\le1$이라 하자. $J(\pi)=\mathbb{E}_\pi[\sum_{t=0}^{T-1}r_t]$이고, 전문가 $\pi^E$는 결정론적이다. 시각 $t$의 상태 분포를 $p_t^E$, $p_t^\pi$로 쓴다. 오류는 전문가가 방문하는 상태에서 잰다.

$$
\epsilon_t=\sum_s p_t^E(s)\left(1-\pi(a^E(s)\mid s)\right),
\qquad
\epsilon=\frac{1}{T}\sum_{t=0}^{T-1}\epsilon_t
$$

$\pi$를 실행했을 때 시각 $t$ 전까지 모든 행동이 전문가와 같았고 $s_t=s$일 확률을 $m_t(s)$라 하자. 먼저 $m_t(s)\le p_t^E(s)$를 귀납법으로 보인다. $t=0$에서는 둘 다 $p_0$이다. $t$에서 성립하면 다음이 따른다.

$$
\begin{aligned}
m_{t+1}(s')
&=\sum_s m_t(s)\,\pi(a^E(s)\mid s)\,P(s'\mid s,a^E(s))\\
&\le\sum_s p_t^E(s)\,P(s'\mid s,a^E(s))
&&\text{(귀납 가정)}\\
&=p_{t+1}^E(s')
\end{aligned}
$$

둘째 줄에서는 $\pi(a^E(s)\mid s)\le1$도 썼다. 시각 $t$에서 처음 틀릴 확률은 $\sum_s m_t(s)(1-\pi(a^E(s)\mid s))$이고, 방금 보인 부등식 때문에 $\epsilon_t$ 이하다. 처음 $t$걸음 안에 한 번이라도 틀릴 확률을 $e_t$라 하면, 첫 오류가 나는 시각은 서로 배타적이므로 확률을 더할 수 있다.

$$
e_t\le\sum_{k=0}^{t-1}\epsilon_k
$$

이제 시각 $t$의 기대 보상 차이를 묶는다. $\pi$ 쪽에서는 $t$까지 한 번도 틀리지 않은 경우의 보상만 남기고 나머지를 0으로 내린다. 보상이 음수가 아니므로 차이는 커지기만 한다.

$$
\begin{aligned}
&\mathbb{E}_{\pi^E}[r_t]-\mathbb{E}_\pi[r_t]\\
&\le\sum_s\left[p_t^E(s)-m_t(s)\pi(a^E(s)\mid s)\right]r(s,a^E(s))\\
&\le1-\sum_s m_t(s)\pi(a^E(s)\mid s)
&&\text{(}r\le1\text{)}\\
&=1-(1-e_{t+1})=e_{t+1}
\end{aligned}
$$

셋째 줄에서 $r\le1$로 바꿀 수 있는 것은 대괄호가 음수가 아니기 때문이다. 마지막 줄의 합은 $t$걸음까지 모두 맞을 확률이다. 모든 $t$에 대해 더하고 합의 순서를 바꾼다.

$$
\begin{aligned}
J(\pi^E)-J(\pi)
&\le\sum_{t=0}^{T-1}\sum_{k=0}^{t}\epsilon_k\\
&=\sum_{k=0}^{T-1}(T-k)\,\epsilon_k
&&\text{(순서 교환)}\\
&\le T\sum_{k=0}^{T-1}\epsilon_k=\epsilon T^2
\end{aligned}
\tag{1}
$$

$T-k$는 시각 $k$에 처음 틀렸을 때 남은 걸음의 수다. 그 뒤의 보상을 전부 잃는다고 본 것이 제곱의 원인이다.

이 차수는 실제로 나온다. 옳은 행동을 하면 보상 1을 받고 제자리에 남고, 한 번 틀리면 보상 0인 상태에 갇히는 절벽 문제를 보자. 걸음마다 틀릴 확률이 $\epsilon$이면 $J(\pi)=\sum_{t=1}^{T}(1-\epsilon)^t$다. $T=3$, $\epsilon=0.1$에서 $J(\pi)=0.9+0.81+0.729=2.439$이고 손실은 $0.561$이다. 식 (1)의 둘째 줄은 $(3+2+1)\times0.1=0.6$, 마지막 상계는 $0.9$다. $\epsilon T$가 작으면 손실은 $\epsilon T(T+1)/2$에 가까우므로 $T$에 대한 차수를 더 낮출 수 없다.

연속 행동에서는 전문가와 정확히 같은 행동을 낼 확률이 보통 0이라 이 정의의 $\epsilon$이 1이 된다. 그때는 행동 사이의 거리와 동역학의 [립시츠 상수](/posts/math-lipschitz/) 같은 다른 조건으로 상계를 세워야 한다.

### DAgger의 εT에는 회복 가능성이 필요하다

이번에는 오류를 학습한 정책이 직접 방문하는 상태에서 잰다.

$$
\epsilon'=\frac{1}{T}\sum_{t=0}^{T-1}\sum_s
p_t^\pi(s)\left(1-\pi(a^E(s)\mid s)\right)
$$

시각 $t$부터 전문가를 따를 때의 가치를 $V_t^E$, $Q_t^E$라 하고 $V_T^E=0$으로 둔다. $\pi$의 궤적 위에서 $V_t^E$의 차이를 더하면 양 끝만 남아 $\mathbb{E}_\pi[\sum_t(V_{t+1}^E(s_{t+1})-V_t^E(s_t))]=-J(\pi^E)$다. 이것을 $J(\pi)$에 더한다.

$$
\begin{aligned}
J(\pi)-J(\pi^E)
&=\sum_{t=0}^{T-1}\mathbb{E}_\pi\left[r_t+V_{t+1}^E(s_{t+1})-V_t^E(s_t)\right]\\
&=\sum_{t=0}^{T-1}\mathbb{E}_\pi\left[Q_t^E(s_t,a_t)-V_t^E(s_t)\right]
\end{aligned}
\tag{2}
$$

둘째 줄은 $(s_t,a_t)$를 고정한 조건부 기댓값이다. $a_t=a^E(s_t)$이면 대괄호는 0이다. 틀린 행동 하나의 대가가 모든 $t,s,a$에서 $V_t^E(s)-Q_t^E(s,a)\le u$로 묶이고 $u\ge0$이면 다음이 나온다.

$$
J(\pi^E)-J(\pi)\le u\sum_{t=0}^{T-1}\Pr_\pi(a_t\ne a^E(s_t))=u\,T\,\epsilon'
$$

$u$가 $T$와 무관한 상수일 때, 곧 한 번 틀려도 전문가가 금방 만회할 수 있을 때 $O(\epsilon' T)$다. 절벽 문제에서는 $t=0$의 오류 하나가 $T$를 잃게 하므로 $u=T$이고, 상계는 다시 $T^2$에 비례한다.

DAgger는 $\epsilon'$을 작게 만드는 절차다. $i$번째 정책 $\pi_i$로 상태를 모으고, 그 상태에 전문가의 행동을 라벨로 붙여 데이터에 합친 뒤 $\pi_{i+1}$을 학습한다. $\pi_i$가 방문한 상태에서의 손실을 $\ell_i(\pi)$라 하고, 이 손실이 불일치 확률의 상계라고 하자. 합친 데이터로 학습하는 규칙의 평균 후회가 $\xi_N$ 이하라면 다음이 성립한다.

$$
\begin{aligned}
\min_{i\le N}\ell_i(\pi_i)
&\le\frac{1}{N}\sum_{i=1}^{N}\ell_i(\pi_i)
&&\text{(최소}\le\text{평균)}\\
&\le\min_\pi\frac{1}{N}\sum_{i=1}^{N}\ell_i(\pi)+\xi_N
&&\text{(후회의 정의)}
\end{aligned}
$$

우변 첫 항을 $\epsilon_N$이라 하면 반복 가운데 적어도 한 정책은 손실이 $uT(\epsilon_N+\xi_N)$ 이하다. 여기서는 반복마다 표본이 충분하고 전문가를 섞지 않고 $\pi_i$만으로 상태를 모은다고 가정했다. $\xi_N\to0$은 손실이 강볼록이고 기울기가 유계인 경우처럼 후회가 없는 온라인 학습 규칙에서 보장된다. 신경망 손실에는 이 보장이 그대로 적용되지 않는다. 정책 모형이 모인 상태에서 전문가를 흉내 낼 수 없으면 $\epsilon_N$ 자체도 크다.

## 고정된 데이터에서 max와 중요도비가 무너지는 과정

### 데이터 밖 행동의 과대추정은 고쳐지지 않는다

여기부터는 할인율 $0\le\gamma<1$인 무한 지평을 쓴다. 고정된 데이터로 Q-learning을 하면 회귀 손실은 다음과 같다.

$$
\mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}
\left[\left(Q(s,a)-r-\gamma\max_{a'}\hat{Q}(s',a')\right)^2\right]
$$

$(s,a)$는 데이터에서 나오지만 $a'$은 모든 행동을 훑는다. $\hat{Q}=Q^\ast+e$로 쓰고 아무 행동 $\tilde{a}$를 하나 고르면, 최댓값은 그 행동의 값 이상이다.

$$
\begin{aligned}
&\max_{a'}\hat{Q}(s',a')-\max_{a'}Q^\ast(s',a')\\
&\ge\hat{Q}(s',\tilde{a})-V^\ast(s')\\
&=e(s',\tilde{a})-\left(V^\ast(s')-Q^\ast(s',\tilde{a})\right)
\end{aligned}
$$

행동 하나의 오차가 그 행동의 손해보다 크기만 하면 목표값이 과대추정된다. 오차의 평균이 0이어도 편향은 위쪽이다. 최댓값은 볼록함수이므로 옌센 부등식에서 $\mathbb{E}[\max_a\hat{Q}]\ge\max_a\mathbb{E}[\hat{Q}]$다. 참값이 둘 다 0이고 오차가 독립적으로 $\pm1$을 반반 확률로 가지면, 최댓값은 확률 $3/4$로 1, $1/4$로 $-1$이어서 평균이 $0.5$다.

온라인 학습에서는 과대추정된 행동이 탐욕 정책에 뽑혀 실행되고, 관측된 보상이 그 값을 끌어내린다. 고정 데이터에는 이 되먹임이 없다. 표 형태의 $\hat{Q}$라면 데이터에 없는 칸은 초깃값에 머물고, 그 값이 벨만 목표를 타고 앞 상태로 $\gamma$배씩 전파된다.

함수 근사에서는 값이 스스로 커질 수도 있다. 제자리로 돌아오는 상태 하나, 보상이 모두 0인 두 행동을 두면 $Q^\ast=0$이다. 근사는 $\hat{Q}(a_1)=w$, $\hat{Q}(a_2)=\phi w$이고 $\phi>1$, $w>0$이라 하자. 데이터에 $a_1$만 있으면 준기울기 갱신은 다음과 같다.

$$
w\leftarrow w+\eta\left(\gamma\phi w-w\right)
=\left(1+\eta(\gamma\phi-1)\right)w
$$

목표의 $\gamma\phi w$는 데이터에 없는 $a_2$가 최댓값으로 뽑힌 결과다. $\gamma\phi>1$이면 발산한다. $\gamma=0.9$, $\phi=1.2$, $\eta=0.1$이면 배율이 $1.008$이고 500번 뒤에는 약 54배가 된다. 탐욕 행동 $a_2$를 실행한 표본으로 갱신하면 특징 $\phi$가 기울기에 곱해져 $w\leftarrow(1-\eta\phi^2(1-\gamma))w$, 배율은 $0.9856$으로 줄어든다. 함수 근사와 부트스트랩이 만나는 일반적인 조건은 [함수 근사와 DQN](/posts/math-rl-dqn/)에서 다룬다.

### 중요도비의 분산은 지평에 지수적으로 커진다

부트스트랩을 피하고 궤적 전체를 재가중할 수도 있다. 행동 정책의 궤적 확률로 나누면 초기분포와 전이확률이 약분된다.

$$
\rho_{0:T-1}=\prod_{t=0}^{T-1}\frac{\pi(a_t\mid s_t)}{\pi_\beta(a_t\mid s_t)}
$$

방문하는 상태마다 $\pi(a\mid s)>0$이면 $\pi_\beta(a\mid s)>0$이라는 조건에서 $\mathbb{E}_{\pi_\beta}[\rho_{0:T-1}G_0]$은 $\pi$의 기대 수익과 같다. 기본 원리는 [중요도 표집](/posts/math-monte-carlo-gradient/)에 있다.

문제는 분산이다. 한 걸음의 2차 모멘트를 정의한다.

$$
C(s)=\mathbb{E}_{a\sim\pi_\beta}\left[\frac{\pi(a\mid s)^2}{\pi_\beta(a\mid s)^2}\right]
=\sum_a\frac{\pi(a\mid s)^2}{\pi_\beta(a\mid s)}
\tag{3}
$$

합은 $\pi_\beta>0$인 행동에 대해 취한다. 시각 $t$까지의 이력을 고정하고 $a_t$에 대해 먼저 기댓값을 취하면 다음을 얻는다.

$$
\begin{aligned}
\mathbb{E}[\rho_{0:t}^2]
&=\mathbb{E}\left[\rho_{0:t-1}^2\,
\mathbb{E}\left[\frac{\pi(a_t\mid s_t)^2}{\pi_\beta(a_t\mid s_t)^2}\,\middle\vert\,s_t\right]\right]\\
&=\mathbb{E}\left[\rho_{0:t-1}^2\,C(s_t)\right]
\end{aligned}
$$

$C(s)$가 모든 상태에서 같은 값 $C$라면 이 식을 $T$번 써서 $\mathbb{E}[\rho^2]=C^T$다. $\mathbb{E}[\rho]=1$이므로 분산은 $C^T-1$이다. 상태마다 다르면 $C(s)$의 최솟값과 최댓값의 $T$제곱 사이에 놓인다. 코시-슈바르츠 부등식에서 $C(s)\ge1$이고, 등호는 $\pi=\pi_\beta$일 때만 성립한다.

$\pi_\beta=(0.5,0.5)$, $\pi=(0.9,0.1)$이면 $C=(0.81+0.01)/0.5=1.64$다. $T=10$에서 $\mathbb{E}[\rho^2]=1.64^{10}\approx140.75$, 분산은 약 $139.75$다. 지평이 길어질 때 필요한 표본 수도 지수적으로 는다.

### 데이터에 없는 행동은 어떤 방법도 판별하지 못한다

상태 하나와 행동 두 개가 있고, 매 걸음 제자리로 돌아온다. 데이터에는 $a_1$만 있으며 보상은 $1/2$이다. 두 문제 $\mathcal{M}_+$, $\mathcal{M}_-$는 $a_2$의 보상만 각각 1과 0으로 다르다. $a_2$가 데이터에 나오지 않으므로 두 문제의 데이터 분포는 같고, 어떤 알고리즘이든 같은 데이터에서 같은 정책을 낸다. 그 정책이 $a_2$를 고를 확률을 $p$라 하면 최적값과의 차이는 다음과 같다.

$$
\Delta_+=\frac{1-p}{2(1-\gamma)},\qquad
\Delta_-=\frac{p}{2(1-\gamma)}
$$

두 값의 합이 $p$와 무관하게 $1/(2(1-\gamma))$이므로 둘 중 큰 값은 그 절반 이상이다.

$$
\max(\Delta_+,\Delta_-)\ge\frac{1}{4(1-\gamma)}
$$

표본 수가 식에 없다. $a_1$의 데이터를 아무리 늘려도 이 하한은 줄지 않는다. 알고리즘이 확률적이면 $p$ 자리에 그 기댓값을 넣으면 된다.

그래서 오프라인 방법의 보장은 데이터가 덮는 정책과 비교하는 형태가 된다. 정규화한 방문분포 $\bar{d}^\pi(s,a)=(1-\gamma)d^\pi(s)\pi(a\mid s)$와 데이터 분포 $d^{\mathcal{D}}(s,a)$의 비가 $c^\pi$ 이하로 묶이면, 음이 아닌 오차 $f$에 대해 $\mathbb{E}_{\bar{d}^\pi}[f]\le c^\pi\,\mathbb{E}_{d^{\mathcal{D}}}[f]$다. 데이터에서 작은 오차가 $\pi$의 방문 상태에서도 작다고 말하려면 $c^\pi$가 유한해야 한다. 아래 세 방법은 정책이나 가치를 데이터 쪽에 묶어 이 조건에서 벗어나지 않으려 한다.

## AWR: KL 제약 정책 개선의 닫힌 해

행동 정책보다 나으면서 멀어지지 않는 정책을 찾는다. 행동 정책의 어드밴티지 $A^\beta=Q^{\pi_\beta}-V^{\pi_\beta}$를 알고 있다고 하자.

$$
\begin{aligned}
\max_\pi\quad&\sum_s d^{\mathcal{D}}(s)\sum_a\pi(a\mid s)A^\beta(s,a)\\
\text{조건}\quad&\sum_s d^{\mathcal{D}}(s)\,
D_{\mathrm{KL}}(\pi(\cdot\mid s)\,\Vert\,\pi_\beta(\cdot\mid s))\le\delta\\
&\sum_a\pi(a\mid s)=1
\end{aligned}
$$

정확한 성능 차이에는 $\pi$의 방문분포가 들어간다. 이를 데이터의 분포로 바꾼 근사는 두 정책이 가까울 때 정당하며, 오차는 [성능 차이 보조정리에서 TRPO와 PPO까지](/posts/math-rl-trust-region/)의 주제다.

목적함수는 $\pi$에 선형이고 KL은 $\pi$에 볼록하므로 [라그랑주 쌍대](/posts/math-convex-duality/)를 쓸 수 있다. KL 제약의 승수를 $\lambda>0$, 정규화 제약의 승수를 $\nu(s)$라 하고, $d^{\mathcal{D}}(s)>0$인 상태에서 $\pi(a\mid s)$로 미분해 0으로 둔다.

$$
\begin{aligned}
0&=d^{\mathcal{D}}(s)\left[A^\beta(s,a)
-\lambda\left(\log\frac{\pi(a\mid s)}{\pi_\beta(a\mid s)}+1\right)\right]-\nu(s)\\
\log\frac{\pi(a\mid s)}{\pi_\beta(a\mid s)}
&=\frac{A^\beta(s,a)}{\lambda}-1-\frac{\nu(s)}{\lambda\,d^{\mathcal{D}}(s)}
\end{aligned}
$$

둘째 줄은 $\lambda d^{\mathcal{D}}(s)$로 나눈 것이다. 마지막 두 항은 행동과 무관하므로 정규화 상수로 들어간다.

$$
\pi^\ast(a\mid s)=\frac{\pi_\beta(a\mid s)}{Z(s)}
\exp\left(\frac{A^\beta(s,a)}{\lambda}\right),\quad
Z(s)=\sum_a\pi_\beta(a\mid s)\,e^{A^\beta(s,a)/\lambda}
\tag{4}
$$

$\pi_\beta(a\mid s)=0$인 행동은 KL이 유한하려면 확률이 0이어야 하고, 식 (4)도 0을 준다. 이 해가 전역 최적이라는 것은 $\pi^\ast$의 로그를 KL에 넣으면 확인된다. $d^{\mathcal{D}}(s)>0$인 상태마다 다음 항등식이 성립한다.

$$
\begin{aligned}
\lambda D_{\mathrm{KL}}(\pi\,\Vert\,\pi^\ast)
&=\lambda\sum_a\pi\left[\log\frac{\pi}{\pi_\beta}-\frac{A^\beta}{\lambda}+\log Z\right]\\
&=\lambda D_{\mathrm{KL}}(\pi\,\Vert\,\pi_\beta)-\sum_a\pi A^\beta+\lambda\log Z
\end{aligned}
$$

이항하면 $\sum_a\pi A^\beta-\lambda D_{\mathrm{KL}}(\pi\Vert\pi_\beta)=\lambda\log Z-\lambda D_{\mathrm{KL}}(\pi\Vert\pi^\ast)$이다. 우변은 $\pi=\pi^\ast$에서만 최대다. $\pi=\pi_\beta$를 넣은 좌변은 0이므로 최댓값은 0 이상이고, $\sum_a\pi^\ast A^\beta\ge\lambda D_{\mathrm{KL}}(\pi^\ast\Vert\pi_\beta)\ge0$이다.

정확한 $A^\beta$를 쓰면 $d^{\mathcal{D}}(s)>0$인 상태마다 어드밴티지의 평균이 음수가 아니다. 이것이 성능 보장이 되려면 $\pi_\beta$가 도달할 수 있는 모든 상태에서 $d^{\mathcal{D}}(s)>0$이어야 한다. $\pi^\ast$는 $\pi_\beta$가 고르지 않는 행동을 고르지 않으므로, 이 조건에서는 $\pi^\ast$가 도달하는 상태도 모두 여기에 든다. 성능 차이는 $\pi^\ast$가 방문한 상태의 어드밴티지 평균을 더한 값이라 음수가 되지 않는다. $d^{\mathcal{D}}(s)=0$인 상태의 정책은 위의 최적화 문제가 정하지 않는다. 그런 상태에 도달할 수 있으면 성능이 나빠질 수도 있다.

$\lambda$는 $\delta$가 정한다. $b=1/\lambda$, $\Lambda(b)=\log Z$라 하면 $\Lambda'(b)=\mathbb{E}_{\pi^\ast}[A^\beta]$, $\Lambda''(b)=\operatorname{Var}_{\pi^\ast}(A^\beta)$다. KL은 $b\Lambda'(b)-\Lambda(b)$이므로 곱의 미분에서 다음을 얻는다.

$$
\frac{d}{db}D_{\mathrm{KL}}(\pi^\ast\,\Vert\,\pi_\beta)
=\Lambda'+b\Lambda''-\Lambda'=b\operatorname{Var}_{\pi^\ast}(A^\beta)\ge0
$$

$\lambda$를 줄일수록 행동 정책에서 멀어진다. $\delta$가 충분히 커서 제약이 걸리지 않으면 $\lambda=0$이고, 해는 데이터 지지집합 안의 탐욕 정책이다.

신경망 정책은 $\pi^\ast$로 사영한다. $D_{\mathrm{KL}}(\pi^\ast\Vert\pi_{\boldsymbol{\theta}})$에서 $\boldsymbol{\theta}$가 든 항만 남기고 식 (4)를 넣는다.

$$
\begin{aligned}
&-\mathbb{E}_{s\sim d^{\mathcal{D}}}\sum_a\pi^\ast(a\mid s)\log\pi_{\boldsymbol{\theta}}(a\mid s)\\
&=-\mathbb{E}_{s\sim d^{\mathcal{D}},\,a\sim\pi_\beta}\left[
\frac{e^{A^\beta(s,a)/\lambda}}{Z(s)}\log\pi_{\boldsymbol{\theta}}(a\mid s)\right]
\end{aligned}
$$

기댓값이 $\pi_\beta$로 바뀌었으므로 데이터 표본만으로 계산되고, $\pi_\beta$의 밀도를 몰라도 된다. 행동 복제 손실에 가중치를 곱한 이 식이 **어드밴티지 가중 회귀**(advantage-weighted regression, AWR)다. 구현에서는 $Z(s)$를 흔히 생략한다. 상태별 가중치가 $d^{\mathcal{D}}(s)Z(s)$로 바뀌지만, 정책 모형이 상태마다 자유롭게 $\pi^\ast$를 표현할 수 있으면 최적해는 같다. 표현력이 제한되면 해가 달라진다.

## CQL: 벌점의 최적해와 하한이 되는 조건

CQL은 정책 대신 Q 함수를 보수적으로 만든다. 논문의 벌점 계수 $\alpha$를 여기서는 $\kappa>0$로, 벌점에 쓰는 행동 분포 $\mu$를 $\nu(a\mid s)$로 쓴다. 정책 $\pi$의 벨만 목표를 $y_k(s,a)=r(s,a)+\gamma\,\mathbb{E}_{s'\sim P,\,a'\sim\pi}[\hat{Q}_k(s',a')]$라 하면 $k+1$번째 회귀는 다음과 같다.

$$
\begin{aligned}
\min_Q\ &\kappa\,\mathbb{E}_{s\sim d^{\mathcal{D}}}\left[
\mathbb{E}_{a\sim\nu}[Q(s,a)]-\mathbb{E}_{a\sim\pi_\beta}[Q(s,a)]\right]\\
&+\frac{1}{2}\mathbb{E}_{s\sim d^{\mathcal{D}},\,a\sim\pi_\beta}
\left[(Q(s,a)-y_k(s,a))^2\right]
\end{aligned}
$$

$Q$의 각 칸이 자유롭다고 하자. $d^{\mathcal{D}}(s)\pi_\beta(a\mid s)>0$인 칸에서 $Q(s,a)$로 미분해 0으로 두고, $d^{\mathcal{D}}(s)\pi_\beta(a\mid s)$로 나눈다.

$$
\begin{aligned}
0&=d^{\mathcal{D}}(s)\left[\kappa(\nu-\pi_\beta)+\pi_\beta(Q-y_k)\right]\\
\hat{Q}_{k+1}(s,a)&=y_k(s,a)
-\kappa\left(\frac{\nu(a\mid s)}{\pi_\beta(a\mid s)}-1\right)
\end{aligned}
\tag{5}
$$

이 칸들에서 목적함수는 $Q$에 볼록한 이차식이고 이차항의 계수가 양수이므로, 이 점이 유일한 최소다. 나머지 칸은 두 경우로 나뉜다.

- $d^{\mathcal{D}}(s)>0$인 상태에서 $\pi_\beta=0$이고 $\nu>0$인 행동에는 이차항이 없어서 $Q\to-\infty$로 보내면 목적함수가 끝없이 내려간다. 최소가 존재하려면 $\nu$의 지지집합이 $\pi_\beta$의 지지집합에 들어 있어야 한다.
- $\pi_\beta=\nu=0$인 행동과 $d^{\mathcal{D}}(s)=0$인 상태의 $Q$는 목적함수에 나타나지 않는다. 식 (5)는 이 칸의 값을 정하지 않으며, 표 형태라면 초깃값이 남는다.

식 (5)는 $\nu<\pi_\beta$인 행동의 값을 오히려 올린다. 행동별 하한은 아니다. 대신 $\nu=\pi$로 두고 $\pi$로 평균하면 부호가 정해진다. $\pi_\beta=\pi=0$인 행동은 가중치가 0이라 정해지지 않은 $Q$ 값이 이 평균에 들어오지 않는다.

$$
\begin{aligned}
\sum_a\pi\left(\frac{\pi}{\pi_\beta}-1\right)
&=\sum_a\frac{\pi^2}{\pi_\beta}-1=C(s)-1\\
&=\sum_a\frac{(\pi-\pi_\beta)^2}{\pi_\beta}\ge0
\end{aligned}
$$

셋째 식을 전개하면 $\sum_a(\pi^2/\pi_\beta-2\pi+\pi_\beta)$이고 확률의 합이 1이므로 앞의 식과 같다. $C(s)$는 식 (3)의 한 걸음 중요도비 2차 모멘트다. 중요도 표집의 분산을 키우던 양이 CQL에서는 벌점의 크기가 된다.

이제 $d^{\mathcal{D}}(s)>0$인 상태만 모으고, 이 상태들에서 $\pi$를 따르면 그 밖으로 나가지 않는다고 하자. 상태별 값을 벡터로 모아 $\hat{\mathbf{v}}$, $\mathbf{v}^\pi$, $\mathbf{r}^\pi$라 하고, $\mathbf{g}$의 성분을 $C(s)-1$, $\mathbf{P}^\pi$를 $\pi$ 아래의 전이행렬이라 하자. 반복은 $\gamma$-축약이므로 고정점으로 수렴한다.

$$
\begin{aligned}
\hat{\mathbf{v}}&=\mathbf{r}^\pi+\gamma\mathbf{P}^\pi\hat{\mathbf{v}}-\kappa\mathbf{g}\\
\hat{\mathbf{v}}&=(\mathbf{I}-\gamma\mathbf{P}^\pi)^{-1}(\mathbf{r}^\pi-\kappa\mathbf{g})\\
&=\mathbf{v}^\pi-\kappa(\mathbf{I}-\gamma\mathbf{P}^\pi)^{-1}\mathbf{g}
\end{aligned}
\tag{6}
$$

역행렬은 $\sum_{k\ge0}\gamma^k(\mathbf{P}^\pi)^k$이고 모든 성분이 음수가 아니다. 따라서 모아 둔 모든 상태에서 $\hat{V}(s)\le V^\pi(s)$다. 여기에 쓴 조건은 다섯 가지다. $\nu=\pi$이고, $\pi$가 고르는 행동이 상태마다 $\pi_\beta$의 지지집합 안에 있으며, $\pi$가 도달하는 상태가 모두 데이터에 있고, $Q$의 표현에 제한이 없고, 벨만 목표에 표본 오차가 없다.

유한한 표본에서 추정한 벨만 목표의 오차가 $\varepsilon(s,a)\ge0$ 이하라고 하자. 식 (6)의 $\kappa\mathbf{g}$ 자리에 최악의 경우 $\kappa(C(s)-1)-\sum_a\pi(a\mid s)\varepsilon(s,a)$가 들어간다. 이 값이 모아 둔 모든 상태에서 음수가 아니면 하한이 유지된다.

$$
\kappa\ge\max_s\frac{\sum_a\pi(a\mid s)\,\varepsilon(s,a)}{C(s)-1}
$$

분모가 0이 아닌 상태에 대한 조건이다. $\pi=\pi_\beta$인 상태에서는 벌점이 0이라 표본 오차를 덮지 못하고, 그 상태의 $\varepsilon$이 0이 아니면 $\kappa$를 키워도 보장이 생기지 않는다.

실제 구현에서는 $\nu$를 따로 정하지 않고 $\mathbb{E}_\nu[Q]+H(\nu)$를 최대화하는 분포를 쓰기도 한다. 식 (4)의 항등식에서 기준 분포를 균등하게, $\lambda=1$로 두면 $\sum_a\nu Q+H(\nu)=\log\sum_a e^{Q}-D_{\mathrm{KL}}(\nu\Vert\operatorname{softmax}(Q))$이므로 최댓값은 $\log\sum_a e^{Q(s,a)}$다. 벌점은 $\kappa\,\mathbb{E}_s[\log\sum_a e^{Q(s,a)}-\mathbb{E}_{\pi_\beta}[Q]]$가 된다. 이때 $\nu$가 $\pi$와 다르면 식 (6)의 하한은 그대로 적용되지 않는다.

## IQL: 기대분위수로 데이터 안의 최댓값에 다가가기

IQL은 데이터에 없는 행동의 Q를 아예 묻지 않는다. 논문의 분위 수준 $\tau$는 궤적 기호와 겹치므로 $\omega\in(0,1)$로 쓴다. 비대칭 제곱 손실과 그 최소점은 다음과 같다.

$$
\begin{aligned}
L_\omega(x)&=\begin{cases}\omega x^2&x\ge0\\(1-\omega)x^2&x<0\end{cases}\\
v_\omega(s)&=\arg\min_v\ \mathbb{E}_{a\sim\pi_\beta}\left[L_\omega(Q(s,a)-v)\right]
\end{aligned}
$$

$v_\omega$를 **기대분위수**(expectile)라 한다. $L_\omega$는 미분 가능하고 볼록하다. $\mathbb{E}[Q^2]<\infty$이면 미분과 기댓값을 바꿀 수 있고, $(x)_+=\max(x,0)$로 쓰면 최적 조건이 나온다.

$$
\begin{aligned}
0&=-2\omega\,\mathbb{E}[(Q-v)_+]+2(1-\omega)\,\mathbb{E}[(v-Q)_+]\\
\omega\,\mathbb{E}[(Q-v)_+]&=(1-\omega)\,\mathbb{E}[(v-Q)_+]
\end{aligned}
\tag{7}
$$

$h(v)=\omega\mathbb{E}[(Q-v)_+]-(1-\omega)\mathbb{E}[(v-Q)_+]$는 연속이고 감소하며, $Q$가 상수가 아니면 강하게 감소한다. 따라서 해는 하나다. $\omega=1/2$이면 식 (7)은 $\mathbb{E}[Q-v]=0$이므로 평균이다. $v$를 고정하고 $h$를 $\omega$로 미분하면 $\mathbb{E}[\lvert Q-v\rvert]\ge0$이므로, $\omega$를 키우면 해가 커진다.

$\omega\to1$의 극한을 보자. 지지집합 안의 최댓값과 최솟값을 $M$, $m$이라 하고, $Q=M$일 확률을 $p_M>0$이라 한다. $h(M)=-(1-\omega)\mathbb{E}[M-Q]\le0$이므로 $v_\omega\le M$이다. 반대쪽은 식 (7)의 양변을 각각 묶는다.

$$
\begin{aligned}
\omega\,p_M(M-v_\omega)
&\le\omega\,\mathbb{E}[(Q-v_\omega)_+]
&&\text{(}Q=M\text{만 남김)}\\
&=(1-\omega)\,\mathbb{E}[(v_\omega-Q)_+]
&&\text{(식 (7))}\\
&\le(1-\omega)(M-m)
\end{aligned}
$$

나누면 수렴 속도까지 나온다.

$$
0\le M-v_\omega\le\frac{1-\omega}{\omega}\cdot\frac{M-m}{p_M}
\tag{8}
$$

$\omega\to1$이면 $v_\omega\to M=\max_{a:\pi_\beta(a\mid s)>0}Q(s,a)$다. 최댓값은 데이터 지지집합 안에서만 잡힌다. 좋은 행동이 드물어 $p_M$이 작으면 $\omega$를 1에 더 가깝게 두어야 한다. 연속 행동에서 $Q$가 유계이면 $M$을 본질적 상한으로 바꾸고, $M$ 근처 구간의 확률로 같은 논증을 하면 극한은 유지된다.

학습에서는 두 손실을 나눈다. $V$는 데이터의 $(s,a)$에서 $L_\omega(\hat{Q}(s,a)-V(s))$를 줄이고, $Q$는 보통의 제곱 오차로 $r+\gamma V(s')$에 맞춘다. $r+\gamma\hat{Q}(s',a')$에 기대분위수를 바로 적용하면 좋은 행동뿐 아니라 운 좋게 나온 $s'$에도 위쪽 가중치가 붙는다. 제곱 오차는 $s'$에 대해 평균을 내므로 이 편향이 없다. 다음 상태 $s'$도 모두 $d^{\mathcal{D}}(s')>0$이어서 $V(s')$이 학습된다면, $\omega\to1$에서 고정점은 다음 식을 따른다.

$$
Q(s,a)=r(s,a)+\gamma\,\mathbb{E}_{s'}\left[
\max_{a':\pi_\beta(a'\mid s')>0}Q(s',a')\right]
$$

정책은 $\hat{Q}-V$를 어드밴티지로 넣은 가중 회귀로 뽑는다.

## 행동 네 개짜리 문제로 따라가는 계산

한 걸음으로 끝나는 상태 하나를 둔다. $a_4$는 데이터에 없고, 회귀가 엉뚱하게 외삽한 값이 10이라 하자.

| 행동 | $\pi_\beta$ | 참 보상 | $\hat{Q}$ |
|---|---:|---:|---:|
| $a_1$ | 0.5 | 1 | 1 |
| $a_2$ | 0.4 | 2 | 2 |
| $a_3$ | 0.1 | 4 | 4 |
| $a_4$ | 0 | 0 | 10 |

모든 행동에 대한 최댓값은 10이고 탐욕 정책은 $a_4$를 골라 보상 0을 받는다.

**AWR.** $V^{\pi_\beta}=0.5+0.8+0.4=1.7$이고 세 행동의 어드밴티지는 $(-0.7,0.3,2.3)$이다. $\lambda=1$이면 지수 가중치는 $(0.4966,1.3499,9.9742)$다. $\pi_\beta$를 곱하면 $(0.2483,0.5399,0.9974)$, 합 $Z=1.7857$이다. 나누면 $\pi^\ast=(0.139,0.302,0.559)$이고 $a_4$는 0이다. $\mathbb{E}_{\pi^\ast}[A^\beta]=1.278$, KL은 $1.278-\log1.7857=0.698$이다.

**CQL.** 평가할 정책을 $\pi=(0.2,0.3,0.5,0)$, $\kappa=0.1$로 둔다. $\pi/\pi_\beta-1$은 데이터에 있는 세 행동에서 $(-0.6,-0.25,4)$이고, 식 (5)의 해는 $(1.06,2.025,3.6)$이다. $a_1$과 $a_2$는 참값보다 커졌다. $\pi$로 평균하면 $0.212+0.6075+1.8=2.6195$이고 참값은 $0.2+0.6+2=2.8$이다. 차이 $0.1805$는 $\kappa(C-1)=0.1\times1.805$와 같다.

**IQL.** $\omega=0.9$이고 $2\le v\le4$라고 두면 식 (7)은 $0.9\times0.1(4-v)=0.1(0.5(v-1)+0.4(v-2))$다. 전개하면 $0.36-0.09v=0.09v-0.13$, 해는 $v=0.49/0.18\approx2.722$로 가정한 구간 안에 있다. 다른 $\omega$도 같은 방식으로 푼다.

| $\omega$ | $v_\omega$ | $M-v_\omega$ | 식 (8)의 상계 |
|---:|---:|---:|---:|
| 0.5 | 1.700 | 2.300 | 30.000 |
| 0.7 | 1.980 | 2.020 | 12.857 |
| 0.9 | 2.722 | 1.278 | 3.333 |
| 0.99 | 3.787 | 0.213 | 0.303 |

값은 10이 아니라 데이터 안의 최댓값 4로 다가간다. 아래 코드는 닫힌 식을 표본 평균과 수치 최적화에 맞춰 본다.

```python
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax

rng = np.random.default_rng(0)
beta = np.array([0.5, 0.4, 0.1])  # 데이터에 있는 세 행동
q = np.array([1.0, 2.0, 4.0])
adv = q - beta @ q

# 절벽 문제: 궤적 표본과 식 (1)의 둘째 줄
T, eps, N = 20, 0.05, 200_000
alive = np.cumprod((rng.random((N, T)) >= eps).astype(int), axis=1)
loss_mc = (T - alive.sum(axis=1)).mean()
loss_eq = T - sum((1 - eps) ** t for t in range(1, T + 1))
bound = eps * T * (T + 1) / 2

# 중요도비의 2차 모멘트
b2, p2, H = np.array([0.5, 0.5]), np.array([0.9, 0.1]), 5
acts = rng.integers(0, 2, size=(N, H))
rho_sq = np.prod((p2 / b2)[acts], axis=1) ** 2
C = np.sum(p2**2 / b2)

# AWR: KL 벌점 목적함수를 로짓으로 직접 최대화
def neg_objective(z, lam=1.0):
    p = softmax(z)
    return -(p @ adv - lam * (p @ np.log(p / beta)))

awr_num = softmax(minimize(neg_objective, np.zeros(3), tol=1e-8).x)
awr_eq = beta * np.exp(adv) / np.sum(beta * np.exp(adv))

# CQL: 벌점이 붙은 회귀를 직접 최소화
kappa, pi = 0.1, np.array([0.2, 0.3, 0.5])
cql = lambda Q: kappa * ((pi - beta) @ Q) + 0.5 * (beta @ (Q - q) ** 2)
cql_num = minimize(cql, np.zeros(3), tol=1e-8).x
cql_eq = q - kappa * (pi / beta - 1)

print(f"절벽 손실: 표본 {loss_mc:.3f}, 식 {loss_eq:.3f}, 상계 {bound:.3f}")
print(f"E[rho^2]: 표본 {rho_sq.mean():.3f}, 식 {C**H:.3f}")
print("AWR 정책: 최적화", awr_num.round(3), "식", awr_eq.round(3))
print("CQL의 Q: 최적화", cql_num.round(3), "식", cql_eq.round(3))
for w in (0.9, 0.99):  # IQL: 비대칭 손실의 최소점과 식 (7)의 해
    f = lambda v: beta @ (np.where(q >= v, w, 1 - w) * (q - v) ** 2)
    num = minimize_scalar(f, bounds=(1, 4), method="bounded").x
    eq = (w * 0.4 + (1 - w) * 1.3) / (w * 0.1 + (1 - w) * 0.9)
    print(f"기대분위수 w={w}: 최적화 {num:.3f}, 식 {eq:.3f}")
```

```text
절벽 손실: 표본 7.801, 식 7.811, 상계 10.500
E[rho^2]: 표본 12.001, 식 11.864
AWR 정책: 최적화 [0.139 0.302 0.559] 식 [0.139 0.302 0.559]
CQL의 Q: 최적화 [1.06  2.025 3.6  ] 식 [1.06  2.025 3.6  ]
기대분위수 w=0.9: 최적화 2.722, 식 2.722
기대분위수 w=0.99: 최적화 3.787, 식 3.787
```

절벽 손실과 중요도비는 표본 오차 안에서 식과 맞고, 손실은 상계보다 작다. AWR, CQL, 기대분위수는 수치 최적화의 오차 안에서 닫힌 식과 일치한다.

## 부호와 조건이 바꾸는 결과

**KL의 방향.** 행동 복제는 $D_{\mathrm{KL}}(\pi_\beta\Vert\pi_{\boldsymbol{\theta}})$를 줄인다. 시연 행동이 $-1$과 $+1$에 절반씩 있는데 정책이 단봉 가우시안이면 최적 평균은 0이다. 아무도 하지 않은 행동이 평균이 된다. AWR의 제약은 $D_{\mathrm{KL}}(\pi\Vert\pi_\beta)$로 방향이 반대이고, 이 방향 때문에 $\pi_\beta=0$인 행동의 확률이 0으로 묶인다.

**ε을 재는 분포.** 식 (1)의 $\epsilon$은 전문가의 상태 분포에서, DAgger의 $\epsilon'$은 학습한 정책의 상태 분포에서 잰다. 시연으로 만든 검증 집합의 오류율은 $\epsilon$이다. 이것을 $uT\epsilon'$에 넣으면 근거 없는 보장이 된다.

**온도와 역온도.** AWR 논문의 $\beta$는 어드밴티지를 나누는 온도이고 이 글의 $\lambda$에 해당한다. IQL 논문의 $\beta$는 어드밴티지에 곱하는 역온도로 $1/\lambda$에 해당한다. 값을 그대로 옮기면 가중의 세기가 뒤집힌다.

**CQL 하한의 대상.** 하한은 $\pi$로 평균한 $V$에 대한 것이다. 위의 예에서 $\hat{Q}(a_1)=1.06$은 참값 1보다 크다. 벌점 분포 $\nu$와 평가 정책 $\pi$가 다르면 $V$의 하한도 깨질 수 있다. $\pi_\beta=(0.5,0.5)$, $\nu=(0.9,0.1)$, $\pi=(0.1,0.9)$이면 $\sum_a\pi(\nu/\pi_\beta-1)=0.08-0.72=-0.64$라서 값이 올라간다.

**기대분위수와 분위수.** 분위수는 절댓값 손실의, 기대분위수는 제곱 손실의 비대칭 버전이다. 위의 예에서 $\omega=0.95$이면 분위수는 4이고 기대분위수는 $0.445/0.14\approx3.179$다. 분위수는 확률만 보고 기대분위수는 떨어진 거리까지 본다.

**지지집합 안의 최댓값.** $\omega\to1$인 IQL도 데이터에 없는 행동이 더 좋은지는 알려 주지 않는다. 앞의 $\mathcal{M}_+$에서는 $a_1$의 값 쪽으로 수렴하고 $a_2$의 이득을 놓친다.

## 로봇 정책과 계획 리뷰에서 만나는 식

- [Foundation Models in Robotics](/posts/foundation-models-in-robotics-applications-chall/): 식 (9)의 언어 조건 모방 목적이 조건부 최대우도이며, 이어지는 설명에서 정책이 데이터 밖 상태로 밀려나는 폐루프 분포 이동을 문제로 든다.
- [CACTI](/posts/cacti-a-framework-for-scalable-multi-task-multi/): 목표 조건 가우시안 정책을 행동 복제로 학습하는 절에서 로그가능도 최대화 식을 쓰고, 대각 가우시안의 음의 로그가능도로 풀어낸다.
- [π*0.6](/posts/0-6-a-vla-that-learns-from-experience/): 정책 추출을 다루는 절에서 AWR류 가중 회귀의 한계를 짚고, 식 (2)의 유도는 KL로 정규화한 정책 개선의 해가 어드밴티지의 지수 가중이라는 식 (4)의 형태를 출발점으로 언급한다.
- [RoboTTT](/posts/robottt-context-scaling-for-robot-policies/): DAgger 절에서 정책이 스스로 만든 실패 궤적에 사람의 교정을 붙이고, 손실은 교정 행동에만 걸면서 실패한 행동은 맥락으로 남긴다.
- [Planning with Diffusion](/posts/planning-with-diffusion-for-flexible-behavior-sy/): D4RL 보행 표에서 CQL과 IQL을, 블록 쌓기 표에서 CQL을 고정 데이터로 학습한 비교군으로 둔다.

## 참고문헌

- Sergey Levine, Aviral Kumar, George Tucker 외, *Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems*, arXiv 2020. <https://arxiv.org/abs/2005.01643>
- Stephane Ross, Geoffrey J. Gordon, J. Andrew Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*, arXiv 2010. <https://arxiv.org/abs/1011.0686>
- Aviral Kumar, Aurick Zhou, George Tucker 외, *Conservative Q-Learning for Offline Reinforcement Learning*, arXiv 2020. <https://arxiv.org/abs/2006.04779>
- Ilya Kostrikov, Ashvin Nair, Sergey Levine, *Offline Reinforcement Learning with Implicit Q-Learning*, arXiv 2021. <https://arxiv.org/abs/2110.06169>
- Xue Bin Peng, Aviral Kumar, Grace Zhang 외, *Advantage-Weighted Regression: Simple and Scalable Off-Policy Reinforcement Learning*, arXiv 2019. <https://arxiv.org/abs/1910.00177>
