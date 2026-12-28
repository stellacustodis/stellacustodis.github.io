---
title: "성능 차이 보조정리에서 TRPO와 PPO까지"
date: 2026-12-28 06:06:00 +0900
categories:
  - AI
  - Math
tags: [math, reinforcement-learning, trpo, ppo, natural-gradient, kl-divergence]
description: "성능 차이 보조정리를 증명하고, 방문분포 오차의 상계에서 TRPO의 KL 제약과 자연경사 걸음, PPO 클리핑이 보장하지 않는 것까지 유도한다."
permalink: /posts/math-rl-trust-region/
math: true
---

[Llama 2 리뷰](/posts/llama-2-open-foundation-and-fine-tuned-chat-mode/)의 PPO 설정에는 정책을 붙들어 두는 장치가 두 개 나온다. 하나는 보상에서 빼는 $\beta D_{\mathrm{KL}}(\pi_{\boldsymbol{\theta}}\,\Vert\,\pi_0)$ 항이고, 거리를 재는 기준은 기준 정책 $\pi_0$다. 다른 하나는 클리핑 임곗값 0.2이고, 기준은 방금 데이터를 만든 옛 정책이다. 이 글은 두 번째 장치를 다룬다. 데이터를 만든 정책 근처에 왜 머물러야 하는지, 얼마나 멀리 가도 되는지, 클리핑이 그 거리를 지켜 주는지가 질문이다.

출발점은 두 정책의 성능 차이를 정확히 적는 등식이다. 이 등식에는 새 정책의 방문분포가 들어 있어 옛 데이터로 계산할 수 없다. 방문분포를 옛것으로 바꾸면 계산 가능한 대리 목적함수가 되고, 그 교체 오차를 상계로 누르면 TRPO의 KL 제약이 나온다. 정책 경사 정리와 클리핑의 경우별 기울기는 [벨만 방정식에서 정책 경사, PPO, DPO까지](/posts/math-policy-gradient/)에 있으므로 여기서는 결과만 쓴다.

## 새 정책의 성능을 옛 advantage로 재는 등식

상태와 행동은 유한하고, 보상은 $\vert r(s,a)\vert\le R_{\max}$로 유계이며, $0\le\gamma<1$이라고 둔다. 전이 $P$와 초기분포 $p_0$는 정책에 의존하지 않는다. 연속 공간에서는 합을 적분으로 바꾸고 정책과 advantage의 가측성·유계성을 추가로 가정한다. 정책의 성능은 다음과 같다.

$$
J(\pi)=\mathbb{E}_{s_0\sim p_0}\big[V^\pi(s_0)\big]
=\mathbb{E}_{\tau\sim\pi}\Big[\sum_{t\ge0}\gamma^t r_t\Big]
$$

**할인된 상태 방문분포**는 $d^\pi(s)=\sum_{t\ge0}\gamma^t\Pr(s_t=s)$다. 확률은 $\pi$를 따를 때의 확률이다. 합이 $1/(1-\gamma)$이므로 확률분포가 필요하면 $\bar d^\pi=(1-\gamma)d^\pi$를 쓴다. 유계 함수 $f$의 할인 합은 절대수렴하므로 시간과 상태의 합 순서를 바꿀 수 있다.

$$
\mathbb{E}_{\tau\sim\pi}\Big[\sum_{t\ge0}\gamma^t f(s_t)\Big]
=\sum_{t\ge0}\gamma^t\sum_s\Pr(s_t=s)f(s)
=\sum_s d^\pi(s)f(s)
$$

**성능 차이 보조정리**는 임의의 두 정책 $\pi$, $\pi'$에 대해 다음이 성립한다는 것이다.

$$
J(\pi')-J(\pi)=\sum_s d^{\pi'}(s)\sum_a\pi'(a\mid s)A^\pi(s,a)
\tag{1}
$$

증명은 $Q^\pi$의 벨만 식에서 시작한다. $Q^\pi(s,a)=r(s,a)+\gamma\,\mathbb{E}_{s'}[V^\pi(s')]$이므로 advantage는 다음과 같다.

$$
A^\pi(s,a)=\mathbb{E}_{s'\sim P(\cdot\mid s,a)}
\big[r(s,a)+\gamma V^\pi(s')-V^\pi(s)\big]
$$

이 값을 새 정책 $\pi'$의 궤적을 따라 $T$스텝까지 더한다.

$$
\begin{aligned}
&\mathbb{E}_{\tau\sim\pi'}\Big[\sum_{t=0}^{T-1}\gamma^tA^\pi(s_t,a_t)\Big]\\
&=\mathbb{E}_{\tau\sim\pi'}\Big[\sum_{t=0}^{T-1}\gamma^t
\big(r_t+\gamma V^\pi(s_{t+1})-V^\pi(s_t)\big)\Big]\\
&=\mathbb{E}_{\tau\sim\pi'}\Big[\sum_{t=0}^{T-1}\gamma^tr_t\Big]
+\mathbb{E}_{\tau\sim\pi'}\big[\gamma^TV^\pi(s_T)\big]
-\mathbb{E}_{s_0\sim p_0}\big[V^\pi(s_0)\big]
\end{aligned}
$$

첫 등호는 $(s_t,a_t)$를 조건으로 한 기댓값의 반복 법칙이다. 둘째 등호는 $\gamma^{t+1}V^\pi(s_{t+1})$과 $-\gamma^{t+1}V^\pi(s_{t+1})$이 이웃한 항끼리 지워진 결과다.

이제 $T\to\infty$로 보낸다. $\vert V^\pi\vert\le R_{\max}/(1-\gamma)$이고 $\gamma^T\to0$이므로 가운데 항은 0으로 간다. 첫 항은 $J(\pi')$가 된다. 마지막 항은 $s_0$의 분포가 정책과 무관하므로 $J(\pi)$다. 좌변은 $s_t$를 조건으로 $a_t\sim\pi'(\cdot\mid s_t)$에 대한 평균을 먼저 취하고 위의 방문분포 식을 쓰면 식 (1)의 우변이 된다.

유한 MDP에서 $A^\pi(s,a)$는 $\pi(a\mid s)=0$인 행동에서도 정의된다. 그래서 식 (1)에는 지지집합 조건이 없다. 모든 상태에서 $\sum_a\pi'(a\mid s)A^\pi(s,a)\ge0$이면 $J(\pi')\ge J(\pi)$라는 사실도 바로 읽힌다. [정책 반복](/posts/math-rl-dynamic-programming/)의 개선 단계가 이 조건을 만든다.

## 방문분포를 옛것으로 바꾼 대리 목적함수

새 정책으로 바꿨을 때의 상태별 평균 advantage를 다음과 같이 적는다.

$$
\bar A_{\pi'}(s)=\sum_a\pi'(a\mid s)A^\pi(s,a)
$$

$\pi'=\pi$이면 $\sum_a\pi Q^\pi-V^\pi=0$이므로 모든 상태에서 $\bar A_\pi(s)=0$이다. 식 (1)의 $d^{\pi'}$는 새 정책을 실행해야 알 수 있다. 이것을 $d^\pi$로 바꾼 것이 대리 목적함수다.

$$
L_\pi(\pi')=J(\pi)+\sum_sd^\pi(s)\bar A_{\pi'}(s)
\tag{2}
$$

행동에 대한 합은 옛 정책의 표본으로 추정할 수 있다. $\pi(a\mid s)=0$이면 $\pi'(a\mid s)=0$이라는 조건에서 비율 $\rho(s,a)=\pi'(a\mid s)/\pi(a\mid s)$를 써서 [중요도 표집](/posts/math-monte-carlo-gradient/)으로 바꾼다.

$$
L_\pi(\pi')=J(\pi)+\frac{1}{1-\gamma}\,
\mathbb{E}_{s\sim\bar d^\pi,\,a\sim\pi}\big[\rho(s,a)A^\pi(s,a)\big]
$$

PPO 논문은 이 비율을 $r_t(\boldsymbol{\theta})$로 쓴다. 여기서는 $r_t$가 보상이므로 $\rho$로 쓴다. 비율은 행동에만 붙는다. 상태분포의 차이는 보정되지 않은 채 남는다.

이 교체가 1차까지 무해하다는 것을 확인한다. 정책을 $\pi=\pi_{\boldsymbol{\theta}}$, $\pi'=\pi_{\boldsymbol{\theta}'}$로 두고 $\pi_{\boldsymbol{\theta}'}(a\mid s)$가 $\boldsymbol{\theta}'$에 대해 미분 가능하다고 가정한다. 상태 전이 행렬을 $[\mathbf{P}_\pi]_{ss'}=\sum_a\pi(a\mid s)P(s'\mid s,a)$라 하면 방문분포의 벡터 $\mathbf{d}_\pi$는 다음 식을 만족한다.

$$
\mathbf{d}_\pi=\sum_{t\ge0}\gamma^t(\mathbf{P}_\pi^\top)^t\mathbf{p}_0
\quad\Longrightarrow\quad
\mathbf{d}_\pi=\mathbf{p}_0+\gamma\mathbf{P}_\pi^\top\mathbf{d}_\pi
\tag{3}
$$

$\mathbf{P}_\pi$의 고윳값은 크기가 1 이하이므로 $\mathbf{I}-\gamma\mathbf{P}_\pi^\top$은 역행렬을 가진다. 따라서 $\mathbf{d}_{\pi'}=(\mathbf{I}-\gamma\mathbf{P}_{\pi'}^\top)^{-1}\mathbf{p}_0$도 $\boldsymbol{\theta}'$에 대해 미분 가능하다. 식 (1)에 곱의 미분을 적용한다.

$$
\nabla J(\pi')=\sum_s\bar A_{\pi'}(s)\,\nabla d^{\pi'}(s)
+\sum_sd^{\pi'}(s)\,\nabla\bar A_{\pi'}(s)
$$

$\boldsymbol{\theta}'=\boldsymbol{\theta}$에서는 $\bar A_\pi(s)=0$이라 첫 합이 사라지고 $d^{\pi'}=d^\pi$가 된다. 남은 것은 식 (2)의 기울기와 같다.

$$
\nabla J(\pi')\big\vert_{\boldsymbol{\theta}'=\boldsymbol{\theta}}
=\sum_sd^\pi(s)\sum_a\nabla\pi_{\boldsymbol{\theta}}(a\mid s)A^\pi(s,a)
=\nabla L_\pi(\pi')\big\vert_{\boldsymbol{\theta}'=\boldsymbol{\theta}}
$$

값도 $L_\pi(\pi)=J(\pi)$로 같다. 정책 경사 정리는 이 일치의 다른 표현이다. 정책이 두 번 미분 가능할 때 같은 방법으로 한 번 더 미분하면 2차에서 생기는 차이가 보인다. $\bar A_\pi=0$이 곱해진 $\nabla^2d^{\pi'}$ 항은 사라지고, $d^\pi\nabla^2\bar A$ 항은 $L_\pi$에도 똑같이 있으므로 교차항만 남는다.

$$
\big(\nabla^2J-\nabla^2L_\pi\big)\big\vert_{\boldsymbol{\theta}'=\boldsymbol{\theta}}
=\sum_s\big(\nabla d\,\nabla\bar A^\top+\nabla\bar A\,\nabla d^\top\big)
$$

$\nabla d$와 $\nabla\bar A$는 상태 $s$에서 $\boldsymbol{\theta}'=\boldsymbol{\theta}$일 때의 기울기다. 정책이 바뀌면서 방문분포가 움직이는 효과가 대리 목적함수에 없다는 뜻이다. 그래서 걸음이 커지면 $L_\pi$가 올라도 $J$가 내려갈 수 있다.

## 방문분포가 움직인 만큼 하한을 낮춘다

### 방문분포 차이의 상계

총변동 거리를 $D_{\mathrm{TV}}(p,q)=\frac12\sum_a\vert p(a)-q(a)\vert$로 정의하고, 상태 $s$에서 두 정책의 거리를 $D_{\mathrm{TV}}(s)$로 줄여 쓴다. 식 (3)을 두 정책에 대해 쓰고 뺀 뒤 $\gamma\mathbf{P}_{\pi'}^\top\mathbf{d}_\pi$를 더하고 뺀다.

$$
\begin{aligned}
\mathbf{d}_{\pi'}-\mathbf{d}_\pi
&=\gamma\mathbf{P}_{\pi'}^\top\mathbf{d}_{\pi'}-\gamma\mathbf{P}_\pi^\top\mathbf{d}_\pi\\
&=\gamma\mathbf{P}_{\pi'}^\top(\mathbf{d}_{\pi'}-\mathbf{d}_\pi)
+\gamma(\mathbf{P}_{\pi'}-\mathbf{P}_\pi)^\top\mathbf{d}_\pi
\end{aligned}
$$

$\mathbf{P}_{\pi'}$의 각 행은 합이 1인 음이 아닌 수이므로 $\lVert\mathbf{P}_{\pi'}^\top\mathbf{x}\rVert_1\le\sum_s\vert x(s)\vert\sum_{s'}[\mathbf{P}_{\pi'}]_{ss'}=\lVert\mathbf{x}\rVert_1$이다. 삼각부등식과 함께 쓰고 첫 항을 좌변으로 옮긴다.

$$
\begin{aligned}
(1-\gamma)\lVert\mathbf{d}_{\pi'}-\mathbf{d}_\pi\rVert_1
&\le\gamma\lVert(\mathbf{P}_{\pi'}-\mathbf{P}_\pi)^\top\mathbf{d}_\pi\rVert_1\\
&\le\gamma\sum_sd^\pi(s)\sum_a\vert\pi'(a\mid s)-\pi(a\mid s)\vert\\
&=2\gamma\sum_sd^\pi(s)D_{\mathrm{TV}}(s)
\end{aligned}
$$

둘째 줄은 $\sum_{s'}P(s'\mid s,a)=1$을 썼다. 셋째 줄은 총변동의 정의다. $1-\gamma>0$으로 나누면 다음을 얻는다.

$$
\lVert\mathbf{d}_{\pi'}-\mathbf{d}_\pi\rVert_1
\le\frac{2\gamma}{1-\gamma}\sum_sd^\pi(s)D_{\mathrm{TV}}(s)
=\frac{2\gamma}{(1-\gamma)^2}\,
\mathbb{E}_{s\sim\bar d^\pi}\big[D_{\mathrm{TV}}(s)\big]
$$

상수는 더 줄일 수 없다. 시작 상태에서 옛 정책은 흡수 상태 1로, 새 정책은 흡수 상태 2로 확률 1로 가는 MDP를 생각한다. 좌변은 $2\gamma/(1-\gamma)$이고, 우변도 시작 상태의 $d^\pi=1$, $D_{\mathrm{TV}}=1$에서 같은 값이 된다.

### 성능의 하한

식 (1)에서 식 (2)를 빼면 오차는 방문분포 차이와 $\bar A_{\pi'}$의 곱이다. $M_{\pi'}=\max_s\vert\bar A_{\pi'}(s)\vert$로 두고 묶는다.

$$
\begin{aligned}
\vert J(\pi')-L_\pi(\pi')\vert
&=\Big\vert\sum_s\big(d^{\pi'}(s)-d^\pi(s)\big)\bar A_{\pi'}(s)\Big\vert\\
&\le M_{\pi'}\lVert\mathbf{d}_{\pi'}-\mathbf{d}_\pi\rVert_1
\end{aligned}
$$

방문분포의 상계를 넣으면 CPO 논문 형태의 하한이 된다. CPO의 $\epsilon^{\pi'}$가 여기의 $M_{\pi'}$다.

$$
J(\pi')\ge L_\pi(\pi')-\frac{2\gamma M_{\pi'}}{(1-\gamma)^2}\,
\mathbb{E}_{s\sim\bar d^\pi}\big[D_{\mathrm{TV}}(s)\big]
\tag{4}
$$

$M_{\pi'}$도 정책 사이의 거리로 누를 수 있다. $\sum_a\pi(a\mid s)A^\pi(s,a)=0$을 빼 주고, $A_{\max}=\max_{s,a}\vert A^\pi(s,a)\vert$로 둔다.

$$
\vert\bar A_{\pi'}(s)\vert
=\Big\vert\sum_a\big(\pi'(a\mid s)-\pi(a\mid s)\big)A^\pi(s,a)\Big\vert
\le2D_{\mathrm{TV}}(s)A_{\max}
$$

$D_{\max}=\max_sD_{\mathrm{TV}}(s)$라 하면 식 (4)의 평균도 $D_{\max}$ 이하이므로 TRPO 논문의 하한이 나온다. TRPO의 $\epsilon$이 $A_{\max}$다.

$$
J(\pi')\ge L_\pi(\pi')-\frac{4\gamma A_{\max}}{(1-\gamma)^2}\,D_{\max}^2
\tag{5}
$$

대리 목적함수의 이득은 걸음에 대해 1차이고 벌점은 2차다. 충분히 작은 걸음에서 이득이 이긴다.

### 총변동을 KL로 바꾸기

KL로 옮기려면 Pinsker 부등식 $D_{\mathrm{KL}}(p\,\Vert\,q)\ge2D_{\mathrm{TV}}(p,q)^2$이 필요하다. $p=q$이면 양변이 0이고, $p(a)>0$인데 $q(a)=0$인 행동이 있으면 좌변이 무한대이므로 나머지 경우만 본다.

$B=\{a:p(a)\ge q(a)\}$, $x=\sum_{a\in B}p(a)$, $y=\sum_{a\in B}q(a)$로 두면 $D_{\mathrm{TV}}(p,q)=x-y$이고 $0<y<x\le1$이다. $-\log$의 볼록성에 [옌센 부등식](/posts/math-kl-divergence/)을 $B$ 안에서 적용한다. 합은 $p(a)>0$인 행동에서 취한다.

$$
\sum_{a\in B}p(a)\log\frac{p(a)}{q(a)}
\ge-x\log\sum_{a\in B}\frac{p(a)}{x}\frac{q(a)}{p(a)}
\ge x\log\frac{x}{y}
$$

여집합에서도 같다($x=1$이면 그 항은 0이다). 따라서 KL은 두 점 분포의 KL 이상이고, 다음 함수가 음이 아님을 보이면 된다.

$$
h(y)=x\log\frac xy+(1-x)\log\frac{1-x}{1-y}-2(x-y)^2
$$

$y$로 미분하고 앞의 두 항을 통분한다.

$$
h'(y)=-\frac xy+\frac{1-x}{1-y}+4(x-y)
=(y-x)\Big(\frac{1}{y(1-y)}-4\Big)
$$

$y(1-y)\le1/4$이므로 괄호는 음이 아니다. $y<x$에서 $h'\le0$이고 $h$의 $y\to x$ 극한이 0이므로 $h(y)\ge0$이다.

이 결과를 식 (5)에 넣으면 $D_{\max}^2\le\frac12\max_sD_{\mathrm{KL}}$이다. 총변동은 대칭이므로 KL의 어느 방향에도 쓸 수 있고, TRPO는 옛 정책을 첫 인자에 둔다.

$$
J(\pi')\ge L_\pi(\pi')-C\max_sD_{\mathrm{KL}}(\pi\,\Vert\,\pi')[s],
\quad C=\frac{2\gamma A_{\max}}{(1-\gamma)^2}
\tag{6}
$$

TRPO 논문의 상수는 $4\gamma A_{\max}/(1-\gamma)^2$이다. $D_{\mathrm{TV}}^2\le D_{\mathrm{KL}}$이라는 두 배 느슨한 부등식을 썼기 때문이며, 하한으로는 둘 다 맞다.

### 단조 개선과 상수의 크기

식 (6)의 우변을 $M(\pi')$로 부르면 $M(\pi)=L_\pi(\pi)-0=J(\pi)$다. $M$을 최대화한 정책을 $\pi_{\text{new}}$라 한다.

$$
J(\pi_{\text{new}})\ge M(\pi_{\text{new}})\ge M(\pi)=J(\pi)
$$

첫 부등호는 하한이고 둘째는 최대화다. 이 보장에는 정확한 $A^\pi$와 정확한 $d^\pi$, 그리고 $M(\pi_{\text{new}})\ge M(\pi)$인 갱신이 필요하다.

그대로 쓰기에는 상수가 크다. $\gamma=0.99$, $A_{\max}=1$이면 $C=2\cdot0.99/10^{-4}=19800$이다. 대리 목적함수의 이득이 1이어도 최대 KL이 $1/19800\approx5\times10^{-5}$을 넘으면 식 (6)은 개선을 보장하지 못한다.

## 평균 KL 제약에서 자연경사 걸음까지

### 벌점 대신 반지름을 정한다

TRPO는 벌점을 제약으로 바꾸고, 모든 상태의 최대 KL을 방문분포에 대한 평균으로 바꾼다. TRPO 논문은 최대에서 평균으로 가는 교체를 경험적 근사로 도입했다.

$$
\max_{\boldsymbol{\theta}'}L_\pi(\pi_{\boldsymbol{\theta}'})
\quad\text{s.t.}\quad
\bar D(\boldsymbol{\theta}')=\mathbb{E}_{s\sim\bar d^\pi}
\big[D_{\mathrm{KL}}(\pi_{\boldsymbol{\theta}}\,\Vert\,\pi_{\boldsymbol{\theta}'})[s]\big]
\le\delta
$$

식 (4)는 평균 거리로 적혀 있어서 이 제약에 바로 쓸 수 있다. Pinsker 부등식과 제곱근의 오목성을 차례로 적용한다.

$$
\mathbb{E}_{\bar d^\pi}[D_{\mathrm{TV}}(s)]
\le\mathbb{E}_{\bar d^\pi}\Big[\sqrt{\tfrac12D_{\mathrm{KL}}[s]}\Big]
\le\sqrt{\tfrac12\bar D}\le\sqrt{\delta/2}
$$

제약을 지키고 대리 목적함수의 이득이 0 이상이면 다음이 남는다.

$$
J(\pi')-J(\pi)\ge-\frac{\sqrt{2\delta}\,\gamma M_{\pi'}}{(1-\gamma)^2}
$$

우변이 음수이므로 단조 개선의 보장은 아니다. 한 번의 갱신에서 성능이 떨어질 수 있는 폭의 상한이다.

### KL의 2차 근사와 피셔 행렬

상태 $s$를 고정하고 $k(\boldsymbol{\theta}')=D_{\mathrm{KL}}(\pi_{\boldsymbol{\theta}}\,\Vert\,\pi_{\boldsymbol{\theta}'})[s]$를 $\boldsymbol{\theta}$ 근처에서 전개한다. 모든 행동에서 $\pi_{\boldsymbol{\theta}}(a\mid s)>0$이고 정책이 세 번 연속 미분 가능하다고 가정한다. 우선 $k(\boldsymbol{\theta})=0$이다. 기울기는 $\sum_a\pi_{\boldsymbol{\theta}'}=1$을 미분한 값이라 0이다.

$$
\nabla k\big\vert_{\boldsymbol{\theta}}
=-\sum_a\pi_{\boldsymbol{\theta}}\nabla\log\pi_{\boldsymbol{\theta}}
=-\nabla\sum_a\pi_{\boldsymbol{\theta}}(a\mid s)=\mathbf{0}
$$

2차 미분에는 몫의 미분에서 나오는 $\nabla^2\log\pi=\nabla^2\pi/\pi-\nabla\log\pi\,\nabla\log\pi^\top$을 쓴다.

$$
\begin{aligned}
\nabla^2k\big\vert_{\boldsymbol{\theta}}
&=-\sum_a\pi_{\boldsymbol{\theta}}\nabla^2\log\pi_{\boldsymbol{\theta}}\\
&=-\nabla^2\sum_a\pi_{\boldsymbol{\theta}}
+\sum_a\pi_{\boldsymbol{\theta}}
\nabla\log\pi_{\boldsymbol{\theta}}\nabla\log\pi_{\boldsymbol{\theta}}^\top
\end{aligned}
$$

첫 항은 상수 1의 2차 미분이므로 0이다. $\bar d^\pi$는 옛 정책의 값으로 고정되어 있어 미분에 참여하지 않는다. 상태에 대해 평균하면 $\boldsymbol{\Delta}=\boldsymbol{\theta}'-\boldsymbol{\theta}$에 대한 전개를 얻는다.

$$
\bar D(\boldsymbol{\theta}+\boldsymbol{\Delta})
=\tfrac12\boldsymbol{\Delta}^\top\mathbf{F}\boldsymbol{\Delta}
+O(\lVert\boldsymbol{\Delta}\rVert^3)
$$

$$
\mathbf{F}=\mathbb{E}_{s\sim\bar d^\pi,\,a\sim\pi_{\boldsymbol{\theta}}}
\big[\nabla\log\pi_{\boldsymbol{\theta}}(a\mid s)
\nabla\log\pi_{\boldsymbol{\theta}}(a\mid s)^\top\big]
$$

$\mathbf{F}$는 피셔 정보 행렬이다. 매개변수 공간의 거리 대신 분포의 변화를 재는 계량이라는 해석은 [헤시안과 자연경사, Muon의 직교화](/posts/math-second-order/)에서 다룬다.

### 걸음 크기는 KKT 조건이 정한다

목적함수는 1차, 제약은 2차까지 남긴다. $\mathbf{g}=\nabla L_\pi$는 $\boldsymbol{\theta}$에서의 기울기이고 앞 절의 결과로 $\nabla J$와 같다. $\mathbf{F}$가 양의 정부호이고 $\mathbf{g}\ne\mathbf{0}$, $\delta>0$이라고 가정한다.

$$
\max_{\boldsymbol{\Delta}}\ \mathbf{g}^\top\boldsymbol{\Delta}
\quad\text{s.t.}\quad
\tfrac12\boldsymbol{\Delta}^\top\mathbf{F}\boldsymbol{\Delta}\le\delta
$$

최소화 문제로 바꾼 라그랑지안은 $-\mathbf{g}^\top\boldsymbol{\Delta}+\lambda(\frac12\boldsymbol{\Delta}^\top\mathbf{F}\boldsymbol{\Delta}-\delta)$, $\lambda\ge0$이다. 볼록 문제이고 $\boldsymbol{\Delta}=\mathbf{0}$이 제약을 엄격히 만족하므로 [KKT 조건](/posts/math-convex-duality/)이 최적의 필요충분조건이다.

정상성은 $\lambda\mathbf{F}\boldsymbol{\Delta}=\mathbf{g}$다. $\mathbf{g}\ne\mathbf{0}$이므로 $\lambda=0$일 수 없고, $\boldsymbol{\Delta}=\mathbf{F}^{-1}\mathbf{g}/\lambda$다. $\lambda>0$이면 상보성에서 제약이 등호로 성립한다.

$$
\delta=\tfrac12\boldsymbol{\Delta}^\top\mathbf{F}\boldsymbol{\Delta}
=\frac{\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}}{2\lambda^2}
\quad\Longrightarrow\quad
\lambda=\sqrt{\frac{\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}}{2\delta}}
$$

이 $\lambda$를 되돌려 넣는다.

$$
\boldsymbol{\Delta}^\ast
=\sqrt{\frac{2\delta}{\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}}}\;
\mathbf{F}^{-1}\mathbf{g},
\qquad
\mathbf{g}^\top\boldsymbol{\Delta}^\ast
=\sqrt{2\delta\,\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}}
\tag{7}
$$

방향은 자연경사 $\mathbf{F}^{-1}\mathbf{g}$다. 고정 학습률 $\eta$를 쓰는 자연경사와 달리 앞의 계수가 매번 계산되고, 사람이 정하는 값은 KL 반지름 $\delta$다.

### 켤레기울기로 역행렬을 피한다

매개변수가 $d$개면 $\mathbf{F}$의 원소는 $d^2$개다. 신경망에서는 저장할 수 없으므로 $\mathbf{F}\mathbf{x}=\mathbf{g}$를 행렬-벡터 곱만으로 푼다. 곱은 $\mathbf{F}\mathbf{v}=\mathbb{E}[\nabla\log\pi\,(\nabla\log\pi^\top\mathbf{v})]$이거나, $\nabla\bar D^\top\mathbf{v}$를 한 번 더 미분한 값이다.

켤레기울기법은 $\phi(\mathbf{x})=\frac12\mathbf{x}^\top\mathbf{F}\mathbf{x}-\mathbf{g}^\top\mathbf{x}$를 줄인다. $\mathbf{x}_0=\mathbf{0}$, 잔차 $\mathbf{u}_0=\mathbf{g}$, 방향 $\mathbf{c}_0=\mathbf{g}$에서 시작한다. $\phi(\mathbf{x}_k+\kappa\mathbf{c}_k)$를 $\kappa$로 미분해 0으로 두면 $\kappa_k=\mathbf{c}_k^\top\mathbf{u}_k/(\mathbf{c}_k^\top\mathbf{F}\mathbf{c}_k)$이고, 잔차는 $\mathbf{u}_{k+1}=\mathbf{u}_k-\kappa_k\mathbf{F}\mathbf{c}_k$로 바뀐다. 다음 방향은 $\mathbf{c}_{k+1}=\mathbf{u}_{k+1}+\omega_k\mathbf{c}_k$로 두고 $\mathbf{c}_k^\top\mathbf{F}\mathbf{c}_{k+1}=0$이 되게 $\omega_k$를 정한다.

$$
\omega_k=-\frac{\mathbf{c}_k^\top\mathbf{F}\mathbf{u}_{k+1}}
{\mathbf{c}_k^\top\mathbf{F}\mathbf{c}_k}
$$

두 계수는 잔차의 노름으로 간단해진다. $\kappa_k$의 정의에서 $\mathbf{u}_{k+1}^\top\mathbf{c}_k=0$이다. 한 단계 앞의 같은 식과 $\mathbf{c}_k=\mathbf{u}_k+\omega_{k-1}\mathbf{c}_{k-1}$에서 $\mathbf{c}_k^\top\mathbf{u}_k=\lVert\mathbf{u}_k\rVert^2$이다. 또 $\mathbf{u}_k=\mathbf{c}_k-\omega_{k-1}\mathbf{c}_{k-1}$과 켤레 조건에서 $\mathbf{c}_k^\top\mathbf{F}\mathbf{u}_k=\mathbf{c}_k^\top\mathbf{F}\mathbf{c}_k$이므로 이웃한 잔차는 직교한다.

$$
\mathbf{u}_{k+1}^\top\mathbf{u}_k
=\lVert\mathbf{u}_k\rVert^2-\kappa_k\mathbf{c}_k^\top\mathbf{F}\mathbf{c}_k=0
$$

$\mathbf{F}\mathbf{c}_k=(\mathbf{u}_k-\mathbf{u}_{k+1})/\kappa_k$를 $\omega_k$의 분자에 넣고 이 직교성을 쓴다.

$$
\kappa_k=\frac{\lVert\mathbf{u}_k\rVert^2}{\mathbf{c}_k^\top\mathbf{F}\mathbf{c}_k},
\qquad
\omega_k=\frac{\lVert\mathbf{u}_{k+1}\rVert^2}{\lVert\mathbf{u}_k\rVert^2}
$$

새 방향은 직전 방향뿐 아니라 이전 방향 전부와 켤레이고, 정확한 산술에서는 많아야 $d$번에 끝난다. 이 귀납적 사실은 증명 없이 쓴다. 실제로는 훨씬 적은 반복에서 멈추고, 그때의 $\mathbf{x}$로 걸음을 만든다.

$$
\boldsymbol{\Delta}=\sqrt{\frac{2\delta}{\mathbf{x}^\top\mathbf{F}\mathbf{x}}}\;\mathbf{x}
$$

이렇게 두면 $\mathbf{x}$가 정확한 해가 아니어도 $\frac12\boldsymbol{\Delta}^\top\mathbf{F}\boldsymbol{\Delta}=\delta$다. 신경망의 $\mathbf{F}$는 양의 준정부호에 그치거나 조건수가 나쁠 수 있어 작은 $\zeta>0$으로 $\mathbf{F}+\zeta\mathbf{I}$를 쓰는 구현이 많다.

### 선 탐색이 확인하는 두 조건

식 (7)은 근사 문제의 해다. 실제 KL은 $\delta$를 넘을 수 있고 대리 목적함수가 줄 수도 있다. $0<\xi<1$에 대해 $\xi^j\boldsymbol{\Delta}$를 $j=0,1,2,\dots$ 순서로 시험하고, 다음 두 조건을 처음 만족하는 걸음을 택한다.

$$
L_\pi(\pi_{\boldsymbol{\theta}+\xi^j\boldsymbol{\Delta}})>L_\pi(\pi_{\boldsymbol{\theta}}),
\qquad
\bar D(\boldsymbol{\theta}+\xi^j\boldsymbol{\Delta})\le\delta
$$

정확한 기댓값을 쓰고 $\mathbf{F}$가 양의 정부호라면 유한한 $j$에서 멈춘다. 이득은 $\xi^j\mathbf{g}^\top\boldsymbol{\Delta}+O(\xi^{2j})$이고 KL은 $\xi^{2j}\delta+O(\xi^{3j})$이기 때문이다. $\mathbf{g}^\top\boldsymbol{\Delta}>0$은 켤레기울기를 중간에 멈춰도 성립한다. $\phi(\mathbf{x})<\phi(\mathbf{0})=0$에서 $\mathbf{g}^\top\mathbf{x}>\frac12\mathbf{x}^\top\mathbf{F}\mathbf{x}>0$이 나온다. 선 탐색이 확인하는 것은 $L_\pi$의 개선이지 $J$의 개선이 아니다.

## PPO가 제약 대신 남긴 것

PPO는 피셔 행렬과 선 탐색 없이 미니배치 1차 갱신을 여러 번 한다. 옛 정책에서 멀어지는 것은 목적함수 안에서 다룬다.

### 벌점형: 계수를 KL에 맞춰 바꾼다

벌점형은 $L_\pi-\beta\bar D$를 최대화한다. 같은 근사를 쓰면 $\mathbf{g}^\top\boldsymbol{\Delta}-\frac\beta2\boldsymbol{\Delta}^\top\mathbf{F}\boldsymbol{\Delta}$이고, 미분을 0으로 두면 다음을 얻는다.

$$
\boldsymbol{\Delta}=\frac1\beta\mathbf{F}^{-1}\mathbf{g},
\qquad
\bar D\approx\frac{\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}}{2\beta^2}
$$

$\beta=\lambda$이면 제약형의 해와 같다. 그런데 $\lambda$는 $\mathbf{g}$에 따라 달라진다. $\beta$를 고정하면 학습 단계나 보상 척도에 따라 실제 KL이 달라지고, KL을 고정하려면 $\beta$를 움직여야 한다. PPO는 갱신 후 잰 KL이 목표의 1.5배를 넘으면 $\beta$를 두 배로, 목표의 1/1.5보다 작으면 절반으로 바꾼다. 어긋난 KL은 다음 반복에서 보정되므로 이번 갱신의 KL을 막는 장치는 아니다.

PPO의 표본 평균은 $\bar d^\pi$에 대한 기댓값에 해당해 $L_\pi-J(\pi)$의 $(1-\gamma)$배다. 그 척도에서 대응하는 계수는 $(1-\gamma)\lambda$다.

### 클리핑형: 범위 밖의 이득을 지운다

클리핑형 목적함수는 다음과 같다.

$$
L^{\text{CLIP}}=\mathbb{E}_{s\sim\bar d^\pi,\,a\sim\pi}
\big[\min\big(\rho A^\pi,\ 
\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A^\pi\big)\big]
$$

$\min$이 있으므로 $L^{\text{CLIP}}\le\mathbb{E}[\rho A^\pi]$다. 이것은 대리 목적함수의 하한이고, 식 (4)~(6)처럼 $J$의 하한은 아니다. $\boldsymbol{\theta}'=\boldsymbol{\theta}$에서는 $\rho=1$이 구간 안쪽에 있어 기울기가 클리핑하지 않은 목적함수와 같다. 첫 갱신에는 클리핑이 아무 영향도 주지 않는다. $A^\pi>0$이고 $\rho>1+\epsilon$이거나, $A^\pi<0$이고 $\rho<1-\epsilon$이면 그 표본의 기울기는 0이다. 경우별 유도는 [선행 글](/posts/math-policy-gradient/)에 있다.

비율이 실제로 모든 행동에서 $[1-\epsilon,1+\epsilon]$ 안에 있다면 KL도 제한된다. 상태를 고정하고 $\pi(a\mid s)>0$이라 하면 $\mathbb{E}_\pi[\rho]=1$이다. 볼록함수 $-\log\rho$는 구간의 양 끝을 잇는 현보다 아래에 있다.

$$
-\log\rho\le\frac{(1+\epsilon-\rho)\log\frac{1}{1-\epsilon}
+(\rho-1+\epsilon)\log\frac{1}{1+\epsilon}}{2\epsilon}
$$

$\pi$로 평균하고 $\mathbb{E}_\pi[\rho]=1$을 넣으면 두 가중치가 모두 $1/2$이 된다.

$$
D_{\mathrm{KL}}(\pi\,\Vert\,\pi')=\mathbb{E}_\pi[-\log\rho]
\le-\tfrac12\log(1-\epsilon^2)
$$

$\epsilon=0.2$이면 0.0204다. 문제는 클리핑이 이 전제를 강제하지 않는다는 데 있다. 상태 하나, 행동 두 개에서 $\pi=(\frac12,\frac12)$, $A^\pi=(1,-1)$이라 한다. 첫 행동의 새 확률을 $p$라 하면 $\rho=(2p,\,2-2p)$이고, $p\ge0.6$인 모든 정책에서 목적함수 값이 같다.

$$
L^{\text{CLIP}}=\tfrac12(1.2)(1)+\tfrac12(0.8)(-1)=0.2
$$

$p=0.6$의 KL은 0.0204이고 $p=0.99$의 KL은 $-\frac12\log(4\cdot0.99\cdot0.01)\approx1.614$다. 둘 다 최댓값 0.2를 내므로 목적함수만으로는 두 정책을 구별할 수 없다.

경사상승이 경계를 넘는 것도 쉽다. $p=1/(1+e^{-\theta})$로 두고 $\theta=0$에서 시작하면 기울기는 $\frac12\cdot\frac12\cdot1+\frac12\cdot(-\frac12)\cdot(-1)=\frac12$이다. 학습률 $\eta=2$로 한 걸음 가면 $\theta=1$, $p\approx0.731$이고 KL은 $\log\cosh(1/2)\approx0.120$이다. 두 비율 모두 범위 밖이고 두 표본의 기울기가 모두 0이라 돌아오는 힘도 없다. 신경망에서는 다른 상태의 표본이 공유 매개변수를 움직여 이미 범위를 벗어난 비율을 더 밀어낼 수도 있다. 그래서 KL을 따로 재고 목표를 넘으면 그 배치의 갱신을 멈추는 구현이 있다.

| 방법 | 이동을 다루는 방식 | 갱신 방법 | 갱신마다 지켜지는 것 |
|---|---|---|---|
| 식 (6)의 최대화 | 최대 KL에 고정 계수 $C$ | 하한을 최대화 | 정확한 $A^\pi$에서 $J$의 단조 개선 |
| TRPO | 평균 KL을 $\delta$ 이하로 제약 | 켤레기울기와 선 탐색 | 표본으로 잰 평균 KL과 대리 목적함수 개선 |
| PPO 벌점형 | 평균 KL에 적응 계수 $\beta$ | 1차 갱신 여러 번 | 없음. 다음 반복에서 $\beta$를 보정 |
| PPO 클리핑형 | 비율이 범위를 벗어나는 이득을 제거 | 1차 갱신 여러 번 | 없음. 비율과 KL 모두 넘을 수 있음 |

## 상태 두 개짜리 MDP로 모든 값 구하기

상태는 0과 1, 행동도 0과 1이다. 행동 $a$를 고르면 다음 상태는 $a$가 된다. 보상은 $r(s,a)=s$, 시작 상태는 0, $\gamma=\frac12$이다.

### 등식과 하한

옛 정책은 두 상태 모두에서 행동을 반반 고른다. $m=\frac12(V^\pi(0)+V^\pi(1))$로 두면 $V^\pi(0)=\frac12m$, $V^\pi(1)=1+\frac12m$이다. 두 식을 평균하면 $m=\frac12+\frac12m$이므로 $m=1$이고 $V^\pi=(\frac12,\frac32)$, $J(\pi)=\frac12$이다. $Q^\pi(s,a)=s+\frac12V^\pi(a)$에서 $V^\pi(s)$를 빼면 두 상태 모두 $A^\pi(s,0)=-\frac14$, $A^\pi(s,1)=\frac14$이다.

새 정책은 상태 0에서만 행동 1의 확률을 $\frac34$으로 올린다. 그러면 $\bar A_{\pi'}(0)=\frac14\cdot(-\frac14)+\frac34\cdot\frac14=\frac18$, $\bar A_{\pi'}(1)=0$이다. 방문분포는 식 (3)으로 구한다.

- 옛 정책: $d^\pi(1)=\frac12\cdot\frac12\big(d^\pi(0)+d^\pi(1)\big)=\frac14\cdot2=\frac12$, $d^\pi(0)=2-\frac12=\frac32$
- 새 정책: $d^{\pi'}(1)=\frac12\big(\frac34d^{\pi'}(0)+\frac12d^{\pi'}(1)\big)$에서 $d^{\pi'}(1)=\frac12d^{\pi'}(0)$이고, 합이 2이므로 $d^{\pi'}=(\frac43,\frac23)$

식 (1)의 우변은 $\frac43\cdot\frac18=\frac16$이다. 직접 확인하면 새 정책의 벨만 식 $V(0)=\frac12(\frac14V(0)+\frac34V(1))$에서 $V(1)=\frac73V(0)$이다. 이를 $V(1)=1+\frac12(\frac12V(0)+\frac12V(1))$에 넣으면 $V(0)=\frac23$이다. $\frac23-\frac12=\frac16$으로 같다. 옛 방문분포를 쓴 대리 목적함수의 이득은 $\frac32\cdot\frac18=\frac3{16}$으로 조금 크다.

방문분포의 차이는 $\frac16+\frac16=\frac13$이다. 상계는 $\frac{2\gamma}{1-\gamma}\sum_sd^\pi D_{\mathrm{TV}}=2\cdot\frac32\cdot\frac14=\frac34$이다. $M_{\pi'}=\frac18$, $A_{\max}=\frac14$, $D_{\max}=\frac14$이고, 상태 0의 KL은 $\frac12\log\frac{1/2}{1/4}+\frac12\log\frac{1/2}{3/4}=\frac12\log\frac43\approx0.1438$이다.

| 양 | 계산 | 값 |
|---|---|---|
| $J(\pi)$ | $1/2$ | 0.5000 |
| $J(\pi')$ | $2/3$ | 0.6667 |
| $L_\pi(\pi')$ | $1/2+3/16$ | 0.6875 |
| 식 (4)의 하한 | $11/16-(1/8)(3/4)$ | 0.5938 |
| 식 (5)의 하한 | $11/16-1/8$ | 0.5625 |
| 식 (6)의 하한, $C=1$ | $11/16-0.1438$ | 0.5437 |
| TRPO 상수, $C=2$ | $11/16-0.2877$ | 0.3998 |

실제로 성능이 오른 갱신이다. 앞의 세 하한은 0.5보다 커서 개선을 보증하고, 마지막 하한은 0.5보다 작아 보증하지 못한다.

### 자연경사 걸음과 켤레기울기 두 번

같은 옛 정책을 상태별 로짓으로 매개변수화한다. $\pi(1\mid s)=1/(1+e^{-\theta_s})$, $\boldsymbol{\theta}=\mathbf{0}$이다. $\partial\pi(1\mid s)/\partial\theta_s=\frac14$이므로 기울기 성분은 $d^\pi(s)\cdot\frac14\cdot(\frac14+\frac14)=d^\pi(s)/8$이다. 피셔 행렬의 대각 성분은 $\bar d^\pi(s)\cdot\frac14$이고 $\bar d^\pi=(\frac34,\frac14)$이다.

$$
\mathbf{g}=\frac1{16}\begin{pmatrix}3\\1\end{pmatrix},
\qquad
\mathbf{F}=\frac1{16}\begin{pmatrix}3&0\\0&1\end{pmatrix},
\qquad
\mathbf{F}^{-1}\mathbf{g}=\begin{pmatrix}1\\1\end{pmatrix}
$$

$\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}=\frac14$이다. $\delta=0.02$이면 계수는 $\sqrt{0.04/0.25}=0.4$, $\boldsymbol{\Delta}^\ast=(0.4,0.4)$, $\lambda=2.5$, 예측 이득은 $\sqrt{0.04\cdot0.25}=0.1$이다. 실제 KL은 $\log\cosh(0.2)\approx0.01987$로 $\delta$보다 작고, 성능은 0.5에서 0.5987로 0.0987 오른다. 선 탐색은 첫 시도를 받아들인다. 같은 2차 KL 예산을 일반 기울기 방향에 쓰면 예측 이득은 $\lVert\mathbf{g}\rVert^2\sqrt{2\delta/(\mathbf{g}^\top\mathbf{F}\mathbf{g})}\approx0.0945$로 줄어든다.

켤레기울기는 두 번에 같은 방향을 찾는다.

| 단계 | $\kappa_k$ | $\mathbf{x}_{k+1}$ | $\mathbf{u}_{k+1}$ | $\omega_k$ |
|---|---|---|---|---|
| $k=0$ | $40/7$ | $(15/14,\ 5/14)$ | $(-3/224,\ 9/224)$ | $9/196$ |
| $k=1$ | $224/15$ | $(1,\ 1)$ | $(0,\ 0)$ | 필요 없음 |

첫 계수는 $\lVert\mathbf{g}\rVert^2=\frac{10}{256}$과 $\mathbf{g}^\top\mathbf{F}\mathbf{g}=\frac{28}{4096}$의 비다. 두 번째 방향은 $\mathbf{c}_1=\mathbf{u}_1+\frac9{196}\mathbf{g}=(-15,\,135)/3136$이다.

### 무작위 MDP에서 확인

아래 코드는 상태 4개, 행동 3개의 무작위 MDP를 쓴다. 성능 차이는 벨만 방정식의 해와 새 정책의 궤적 표본으로, 기울기는 유한차분으로, 걸음은 범용 제약 최적화로 따로 구해 비교한다.

```python
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(0)
S, A, gamma, delta, N = 4, 3, 0.9, 0.01, 20000
P = rng.dirichlet(np.ones(S), size=(S, A))      # P[s, a, s']
R, p0 = rng.normal(size=(S, A)), np.full(S, 1 / S)

def policy(th):                                 # 마지막 행동의 로짓은 0
    e = np.exp(np.c_[th.reshape(S, A - 1), np.zeros(S)])
    return e / e.sum(axis=1, keepdims=True)

def solve(pi):                                  # V와 d의 선형방정식
    M = np.eye(S) - gamma * np.einsum("sa,sax->sx", pi, P)
    return np.linalg.solve(M, (pi * R).sum(1)), np.linalg.solve(M.T, p0)

def draw(prob):                                 # 행마다 범주형 표본 하나
    k = (rng.random((len(prob), 1)) > prob.cumsum(1)).sum(1)
    return np.minimum(k, prob.shape[1] - 1)

theta = rng.normal(size=S * (A - 1))
pi, pi2 = policy(theta), policy(theta + 0.5 * rng.normal(size=theta.size))
(V, d), (V2, _) = solve(pi), solve(pi2)
Adv = R + gamma * P @ V - V[:, None]
s, total = draw(np.tile(p0, (N, 1))), np.zeros(N)
for t in range(150):                            # 새 정책으로 굴린다
    a = draw(pi2[s])
    total += gamma**t * Adv[s, a]
    s = draw(P[s, a])
print(f"성능 차이: 벨만 {p0 @ (V2 - V):.4f}, 표본 {total.mean():.4f} ± {total.std() / N**0.5:.4f}")

abar, tv = (pi2 * Adv).sum(1), 0.5 * np.abs(pi2 - pi).sum(1)
low = p0 @ V + d @ abar - 2 * gamma / (1 - gamma) * np.abs(abar).max() * (d @ tv)
print(f"J(새 정책) {p0 @ V2:.4f}, 식 (4)의 하한 {low:.4f}")

g, h = (d[:, None] * pi * Adv)[:, :-1].ravel(), 1e-5
J = lambda th: p0 @ solve(policy(th))[0]
fd = [(J(theta + h * e) - J(theta - h * e)) / (2 * h) for e in np.eye(g.size)]
print(f"대리 기울기와 J 유한차분의 최대 차이 {np.abs(g - fd).max():.1e}")

F = np.zeros((g.size, g.size))
for i in range(S):
    k, p = slice(i * (A - 1), (i + 1) * (A - 1)), pi[i, :-1]
    F[k, k] = (1 - gamma) * d[i] * (np.diag(p) - np.outer(p, p))
x = np.linalg.solve(F, g)
step = np.sqrt(2 * delta / (g @ x)) * x
con = {"type": "ineq", "fun": lambda z: delta - 0.5 * z @ F @ z}
res = minimize(lambda z: -g @ z, 0.01 * g, constraints=con, options={"ftol": 1e-12, "maxiter": 500})
kl = (1 - gamma) * d @ (pi * np.log(pi / policy(theta + step))).sum(1)
print(f"예측 이득: 식 (7) {g @ step:.6f}, SLSQP {-res.fun:.6f}, 실제 KL {kl:.5f} (반지름 {delta})")

for p in (0.6, 0.99):                           # 클리핑 반례
    rho, adv = 2 * np.array([p, 1 - p]), np.array([1.0, -1.0])
    clip = 0.5 * np.minimum(rho * adv, np.clip(rho, 0.8, 1.2) * adv).sum()
    print(f"p={p}: 클리핑 목적함수 {clip:.4f}, KL {-0.5 * np.log(rho).sum():.4f}")
```

```text
성능 차이: 벨만 0.2438, 표본 0.2540 ± 0.0092
J(새 정책) -0.0497, 식 (4)의 하한 -4.9231
대리 기울기와 J 유한차분의 최대 차이 1.4e-11
예측 이득: 식 (7) 0.844008, SLSQP 0.844008, 실제 KL 0.00930 (반지름 0.01)
p=0.6: 클리핑 목적함수 0.2000, KL 0.0204
p=0.99: 클리핑 목적함수 0.2000, KL 1.6145
```

벨만 방정식의 해와 표본 평균은 표본 오차 범위에서 같다. 식 (4)의 하한은 $J(\pi')$를 넘지 않는다. 식 (7)의 예측 이득은 제약 최적화의 수치 해와 일치하고, 실제 KL은 반지름과 3차 항만큼 다르다. 마지막 두 줄은 목적함수 값이 같은데 KL이 다르다.

## 계수와 방향이 어긋나는 지점

**어느 정책의 방문분포인가.** 식 (1)은 $d^{\pi'}$를 쓸 때만 등식이다. $d^\pi$를 쓰면 1차까지만 맞는다. 위 예에서 두 값은 $\frac16$과 $\frac3{16}$이었다.

**방문분포의 정규화.** 이 글의 $d^\pi$는 합이 $1/(1-\gamma)$이고 CPO 논문의 것은 합이 1이다. 하한을 옮겨 적을 때 $1/(1-\gamma)$ 하나가 자리를 바꾼다. 식 (7)에서 $\mathbf{g}$에 양수를 곱해도 $\boldsymbol{\Delta}^\ast$는 그대로다. $\mathbf{F}$를 정규화하지 않은 $d^\pi$로 만들면 걸음이 $\sqrt{1-\gamma}$배로 줄고, $\gamma=0.99$이면 10분의 1이 된다.

**총변동의 1/2.** $D_{\mathrm{TV}}$를 $\ell_1$ 거리 전체로 정의하면 식 (4)의 계수 2가 1로 바뀌고 Pinsker 부등식의 2는 $\frac12$이 된다. 정의와 계수를 섞어 쓰면 거짓 부등식이 나온다.

**KL의 방향.** TRPO와 PPO의 제약은 옛 정책이 첫 인자인 $D_{\mathrm{KL}}(\pi\,\Vert\,\pi')$다. 두 방향은 2차 근사까지 같지만 걸음이 크면 갈라진다. $(\frac12,\frac12)$에서 $(0.99,0.01)$로 가면 1.614이고, 인자를 바꾸면 0.637이다.

**기준 정책이 다른 두 KL.** 신뢰 영역의 KL은 직전 정책을 기준으로 하고 기준이 갱신마다 바뀐다. RLHF에서 보상에 붙는 KL은 SFT 모델 같은 기준 정책에서 잰다. 앞의 KL을 매번 작게 유지해도 여러 번 갱신한 뒤 기준 정책에서 멀어지는 것은 막지 못한다.

**표본의 상태 가중치와 advantage.** 식은 $\bar d^\pi$에서 뽑은 상태를 전제한다. 궤적의 모든 시점을 $\gamma^t$ 없이 똑같이 평균하는 구현은 다른 상태분포를 쓰는 것이다. 또 하한들은 정확한 $A^\pi$에 대한 것이다. TD 오차의 지수 가중합인 GAE 같은 추정량을 넣으면 추정 오차만큼 보장이 약해진다.

## 리뷰에서 만나는 PPO

- [InstructGPT](/posts/training-language-models-to-follow-instructions/): 3단계에서 보상 모델의 점수를 PPO로 최대화하고 토큰마다 SFT 정책 기준의 KL 페널티를 더하므로, 갱신마다 기준이 바뀌는 신뢰 영역과 별개의 KL이 함께 쓰인다.
- [Llama 2](/posts/llama-2-open-foundation-and-fine-tuned-chat-mode/): 식 (4)의 보상에서 기준 정책과의 KL을 빼고, 그 보상을 클리핑 임곗값 0.2의 PPO로 최대화한다.
- [FlashSAC](/posts/flashsac-fast-and-stable-off-policy-reinforcemen/): PPO를 비교 대상으로 두며, 중요도 샘플링으로 과거 데이터를 재사용하면 고차원 연속 행동에서 가중치의 분산이 지나치게 커진다고 지적한다.
- [SuperMimic](/posts/supermimic-scaling-humanoid-whole-body-control-w/): 시뮬레이터와 월드 모델에서 각각 돌린 PPO를 비교 대상으로 두며, 표본 행동의 advantage로 $\nabla\log\pi$를 가중하는 PPO의 갱신을 월드 모델을 통과하는 역전파와 대비한다.

## 참고문헌

- John Schulman, Sergey Levine, Philipp Moritz 외, *Trust Region Policy Optimization*, arXiv 2015. <https://arxiv.org/abs/1502.05477>
- Joshua Achiam, David Held, Aviv Tamar 외, *Constrained Policy Optimization*, arXiv 2017. <https://arxiv.org/abs/1705.10528>
- John Schulman, Filip Wolski, Prafulla Dhariwal 외, *Proximal Policy Optimization Algorithms*, arXiv 2017. <https://arxiv.org/abs/1707.06347>
- John Schulman, Philipp Moritz, Sergey Levine 외, *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, arXiv 2015. <https://arxiv.org/abs/1506.02438>
