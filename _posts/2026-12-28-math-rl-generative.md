---
title: "추론 모델과 확산 모델의 강화학습: GRPO에서 Flow-GRPO까지"
date: 2026-12-28 06:11:00 +0900
categories:
  - AI
  - Math
tags: [math, reinforcement-learning, grpo, diffusion, flow-matching]
description: "GRPO의 그룹 평균·표준편차·길이 정규화가 정책 경사에 남기는 배율을 유도하고, DDPO와 Flow-GRPO, DiffusionNFT가 확산 모델에 보상을 전달하는 식을 비교한다."
permalink: /posts/math-rl-generative/
math: true
---

[MemAgent](/posts/memagent-reshaping-long-context-llm-with-multi-c/) 리뷰의 식 (1)은 응답 $i$의 이득(advantage)을 보상에서 그룹 평균을 뺀 값으로 둔다. [DeepSeek-R1](/posts/deepseek-r1-incentivizes-reasoning-in-llms-throu/)의 GRPO는 여기에 표준화를 더한다. 두 방법 모두 가치 네트워크 대신 같은 질문에서 뽑은 응답 $G$개의 통계를 쓴다. 그런데 그 평균에는 자기 자신의 보상이 들어 있고, 표준편차도 같은 표본에서 나온다. 이 통계가 정책 경사의 크기와 방향을 어떻게 바꾸는지는 식으로 정확히 계산할 수 있다.

같은 목적함수를 이미지 생성 모델에 쓰려면 문제가 하나 더 생긴다. 확률비를 계산할 대상이 토큰이 아니라 디노이징 스텝이고, 결정론적 샘플러에는 스텝별 확률밀도가 없다. 이 글은 토큰 쪽의 배율을 먼저 유도하고, 같은 정책 경사를 가우시안 전이로 옮긴다. 확산 시간은 $t=0$이 데이터, $t=1$이 노이즈다. [플로우 매칭과 조건부 기댓값](/posts/math-flow-matching/)의 시간과는 방향이 반대다. 그룹 크기 $G$는 수익 $G_t$와 다른 기호다.

## 토큰 생성이 한 번의 선택으로 줄어드는 조건

프롬프트를 $x\sim p_0$, 응답을 $y=(a_1,\dots,a_T)$라 하자. 상태는 지금까지의 토큰열이다. $s_1=x$이고 $s_{t+1}=s_t\oplus a_t$다. $a_T$는 종료 토큰이거나 최대 길이에 닿은 토큰이다. 궤적의 확률은 다음과 같다.

$$
\begin{aligned}
p_{\boldsymbol{\theta}}(\tau)
&=p_0(x)\prod_{t=1}^{T}\pi_{\boldsymbol{\theta}}(a_t\mid s_t)\,P(s_{t+1}\mid s_t,a_t)\\
&=p_0(x)\prod_{t=1}^{T}\pi_{\boldsymbol{\theta}}(a_t\mid s_t)
&&\text{(전이 확률 1)}\\
&=p_0(x)\,\pi_{\boldsymbol{\theta}}(y\mid x)
&&\text{(연쇄법칙)}
\end{aligned}
$$

보상이 끝에만 있으면 $t<T$에서 $r_t=0$, $r_T=R(x,y)$다. 첫 상태의 수익은 $\gamma^{T-1}R(x,y)$이므로 목적함수는 다음과 같다.

$$
J(\boldsymbol{\theta})
=\mathbb{E}_{x\sim p_0}\,
\mathbb{E}_{y\sim\pi_{\boldsymbol{\theta}}(\cdot\mid x)}
\big[\gamma^{T-1}R(x,y)\big]
$$

문맥 $x$를 보고 행동 $y$를 한 번 고른 뒤 보상을 받는 문맥 밴딧의 목적함수다. 이렇게 줄어들려면 세 조건이 필요하다.

- **전이가 결정적이다.** 도구의 실행 결과처럼 환경이 확률적으로 만든 토큰이 문맥에 끼면 궤적 확률에 $P$가 남는다. $P$가 $\boldsymbol{\theta}$와 무관하면 정책 경사에서는 사라진다. 그래도 뒤 토큰은 환경의 출력을 본 다음에 정해지므로 $y$ 전체를 한 번에 고른 행동으로 볼 수 없다.
- **누적 보상이 $(x,y)$만의 함수다.** 보상이 끝에만 있으면 만족한다. $0<\gamma<1$이어도 밴딧이지만 보상이 $\gamma^{T-1}R$로 바뀐다. 두 응답의 $R$이 같은 양수라면 짧은 응답이 더 큰 값을 받는다. 아래에서는 $\gamma=1$로 둔다.
- **최대 길이가 유한하다.** 어휘가 유한하면 가능한 응답도 유한하므로 합과 미분의 순서를 바꿀 수 있다.

줄어드는 것은 목적함수의 형태다. 행동의 개수는 길이에 대해 지수적으로 늘기 때문에 탐색은 쉬워지지 않는다.

토큰 단위의 구조도 남아 있다. $V^\pi(s)=\mathbb{E}[R\mid s]$라 하고 완성된 응답에서는 $V^\pi(s_{T+1})=R(x,y)$로 정한다. 중간 보상이 0이고 전이가 결정적이므로 $Q^\pi(s_t,a_t)=V^\pi(s_{t+1})$이다. 토큰별 이득을 더하면 이웃한 항이 지워진다.

$$
\begin{aligned}
\sum_{t=1}^{T}A^\pi(s_t,a_t)
&=\sum_{t=1}^{T}\big[V^\pi(s_{t+1})-V^\pi(s_t)\big]\\
&=R(x,y)-V^\pi(x)
\end{aligned}
$$

GRPO는 이 합을 토큰에 나누지 않고 모든 토큰에 같은 값으로 준다. 모르는 $V^\pi(x)$ 자리에는 그룹 평균을 넣는다.

### 정답 확률의 기울기를 로그우도로 쓰기

보상이 정답 여부 $R\in\lbrace0,1\rbrace$이면 프롬프트 $x$에서의 기대 보상은 성공확률이다.

$$
p_{\boldsymbol{\theta}}(x)=\sum_y R(x,y)\,\pi_{\boldsymbol{\theta}}(y\mid x)
$$

프롬프트를 고정하고 $p$로 줄여 쓴다. $\mathbf{u}(y)=\nabla_{\boldsymbol{\theta}}\log\pi_{\boldsymbol{\theta}}(y\mid x)$라 하면, 연쇄법칙에 따라 $\mathbf{u}(y)=\sum_t\nabla_{\boldsymbol{\theta}}\log\pi_{\boldsymbol{\theta}}(a_t\mid s_t)$다. 소프트맥스 정책은 $\pi_{\boldsymbol{\theta}}>0$이므로 로그를 취할 수 있다.

$$
\begin{aligned}
\nabla p
&=\sum_y R\,\nabla\pi_{\boldsymbol{\theta}}(y\mid x)
&&\text{(유한합 미분)}\\
&=\sum_y R\,\pi_{\boldsymbol{\theta}}(y\mid x)\,\mathbf{u}(y)
&&\text{(로그 미분)}\\
&=\mathbb{E}_{\pi_{\boldsymbol{\theta}}}[R\,\mathbf{u}]
\end{aligned}
$$

$p>0$이면 정답이라는 조건을 건 분포는 베이즈 규칙으로 $\pi_{\boldsymbol{\theta}}(y\mid x,R=1)=R\,\pi_{\boldsymbol{\theta}}(y\mid x)/p$다. 위 식을 $p$로 나누면 로그우도 형태가 나온다.

$$
\nabla\log p=\frac{\nabla p}{p}
=\mathbb{E}_{\pi_{\boldsymbol{\theta}}(y\mid x,R=1)}[\mathbf{u}(y)]
=:\mathbf{u}_+
$$

우변은 현재 정책이 만든 정답 응답만 모아 최대우도로 학습할 때의 첫 기울기다. 따라서 한 프롬프트 안에서는 정책 경사와 정답 응답의 최대우도 학습이 같은 방향을 가리킨다. 프롬프트를 섞으면 달라진다. $\nabla p=p\,\mathbf{u}_+$이므로 기대 정답률의 기울기에서는 $\mathbf{u}_+$ 앞에 성공확률 $p$가 붙는다. $p=0.0048$인 프롬프트의 계수는 $p=0.5$인 프롬프트의 약 $1/104$이다.

오답 쪽 평균 $\mathbf{u}_-=\mathbb{E}[\mathbf{u}\mid R=0]$까지 쓰면 뒤에서 필요한 형태가 된다. 확률의 합이 1이므로 $\mathbb{E}[\mathbf{u}]=\sum_y\nabla\pi_{\boldsymbol{\theta}}=\nabla1=\mathbf{0}$이다. $0<p<1$에서 이를 정답과 오답으로 나눈다.

$$
\begin{aligned}
\mathbf{0}&=p\,\mathbf{u}_++(1-p)\,\mathbf{u}_-
&&\text{(전체 기댓값)}\\
\mathbf{u}_+-\mathbf{u}_-
&=\mathbf{u}_++\frac{p}{1-p}\mathbf{u}_+
=\frac{\mathbf{u}_+}{1-p}
&&(\mathbf{u}_-\text{ 대입})\\
\nabla p&=p\,\mathbf{u}_+
=p(1-p)\,(\mathbf{u}_+-\mathbf{u}_-)
\end{aligned}
\tag{1}
$$

## 그룹 평균, 표준편차, 길이가 기울기에 남기는 배율

GRPO의 목적함수는 두 항으로 되어 있다. [PPO](/posts/math-rl-trust-region/)의 clip 목적함수에 그룹 통계로 만든 이득 $A_i$를 넣은 보상 항과, 기준 정책에서 멀어지는 정도에 주는 벌점 $-\beta D_{\mathrm{KL}}(\pi_{\boldsymbol{\theta}}\,\Vert\,\pi_{\text{ref}})$이다. 표본을 뽑은 정책 $\boldsymbol{\theta}_{\text{old}}$에서 확률비는 1이고, 1은 clip 구간의 안쪽이다. $\min$ 안의 두 값이 그 근방에서 같으므로 보상 항의 첫 기울기는 $\frac1G\sum_iA_i\mathbf{u}_i$다. 여기서 $\mathbf{u}_i=\mathbf{u}(y_i)$이고 $y_1,\dots,y_G$는 같은 $x$에서 독립으로 뽑는다.

전체 목적함수의 첫 기울기에는 $-\beta\nabla_{\boldsymbol{\theta}}D_{\mathrm{KL}}(\pi_{\boldsymbol{\theta}}\,\Vert\,\pi_{\text{ref}})$를 $\boldsymbol{\theta}_{\text{old}}$에서 구한 값이 더해진다. 이 항은 이득 $A_i$와 무관하고, $\pi_{\boldsymbol{\theta}_{\text{old}}}=\pi_{\text{ref}}$이면 KL 발산이 최솟값 0이라 기울기도 0이다. 아래 계산은 모두 $\boldsymbol{\theta}_{\text{old}}$에서 구한 보상 항의 기울기에 대한 것이다.

### 자신을 포함한 평균은 1-1/G를 남긴다

$\bar R=\frac1G\sum_jR_j$를 빼는 추정량의 기댓값을 구한다. $\bar R$에서 자신의 몫과 나머지를 나눈다.

$$
\begin{aligned}
\mathbb{E}[\bar R\,\mathbf{u}_i]
&=\tfrac1G\mathbb{E}[R_i\mathbf{u}_i]
+\tfrac1G\sum_{j\ne i}\mathbb{E}[R_j\mathbf{u}_i]\\
&=\tfrac1G\mathbb{E}[R_i\mathbf{u}_i]
+\tfrac1G\sum_{j\ne i}\mathbb{E}[R_j]\,\mathbb{E}[\mathbf{u}_i]
&&\text{(독립)}\\
&=\tfrac1G\nabla J
&&(\mathbb{E}[\mathbf{u}_i]=\mathbf{0})
\end{aligned}
$$

여기서 $\nabla J=\mathbb{E}[R\,\mathbf{u}]$는 이 프롬프트의 정책 경사다. $\mathbb{E}[R_i\mathbf{u}_i]=\nabla J$에서 위 값을 빼면 다음을 얻는다.

$$
\mathbb{E}\Big[\frac1G\sum_{i=1}^{G}(R_i-\bar R)\,\mathbf{u}_i\Big]
=\Big(1-\frac1G\Big)\nabla J
\tag{2}
$$

이 결과에는 보상이 이진이라는 가정이 필요 없다. $G$가 모든 프롬프트에서 같으면 배율은 상수이므로 방향은 그대로이고 학습률로 흡수된다. 배율까지 없애려면 자신을 뺀 평균 $b_i=\frac{1}{G-1}\sum_{j\ne i}R_j$를 쓴다. $G\bar R=R_i+(G-1)b_i$이므로 두 이득은 상수배 관계다.

$$
R_i-b_i
=R_i-\frac{G\bar R-R_i}{G-1}
=\frac{G}{G-1}(R_i-\bar R)
$$

### 표준편차로 나누면 프롬프트마다 배율이 다르다

그룹에 정답이 $K$개 있고 $\hat p=K/G$라 하자. 이진 보상은 $R_i^2=R_i$이므로 그룹 표준편차는 다음과 같다.

$$
S=\sqrt{\tfrac1G\textstyle\sum_iR_i^2-\bar R^2}
=\sqrt{\hat p-\hat p^2}
=\sqrt{\hat p(1-\hat p)}
$$

$0<K<G$일 때 표준화한 이득은 정답이 $(1-\hat p)/S$, 오답이 $-\hat p/S$다. 보상의 배열을 알 때 정답 응답은 $\pi_{\boldsymbol{\theta}}(\cdot\mid x,R=1)$에서, 오답 응답은 $\pi_{\boldsymbol{\theta}}(\cdot\mid x,R=0)$에서 독립으로 나온 표본이다. 그래서 $K$를 조건으로 한 기댓값을 바로 쓸 수 있다.

$$
\begin{aligned}
\mathbb{E}\Big[\frac1G\sum_i\frac{R_i-\bar R}{S}\mathbf{u}_i\,\Big\vert\,K\Big]
&=\hat p\,\frac{1-\hat p}{S}\,\mathbf{u}_+
-(1-\hat p)\,\frac{\hat p}{S}\,\mathbf{u}_-\\
&=\sqrt{\hat p(1-\hat p)}\,(\mathbf{u}_+-\mathbf{u}_-)
\end{aligned}
$$

$K=0$이나 $K=G$에서는 $S=0$이라 나눗셈이 정의되지 않는다. 분모에 작은 상수를 더하는 구현에서는 분자가 0이므로 값이 0이고, 마지막 식의 값과 맞는다. $K$에 대해 기댓값을 취하고 식 (1)의 $\mathbf{u}_+-\mathbf{u}_-=\nabla p/[p(1-p)]$를 넣는다.

$$
\mathbb{E}\big[\widehat{\nabla J}_{\text{std}}\big]=c_G(p)\,\nabla p,
\qquad
c_G(p)=\frac{\mathbb{E}\big[\sqrt{\hat p(1-\hat p)}\big]}{p(1-p)}
\tag{3}
$$

기댓값은 $K\sim\mathrm{Binomial}(G,p)$에 대한 유한합이다. 같은 계산에서 $S$로 나누지 않으면 분자가 $\mathbb{E}[\hat p(1-\hat p)]=(1-\frac1G)p(1-p)$가 되어 식 (2)로 돌아간다.

이진 보상에서는 한 프롬프트 안의 방향이 보존된다. 달라지는 것은 프롬프트 사이의 가중치다. 여러 프롬프트를 평균하면 $\mathbb{E}_x[c_G(p_{\boldsymbol{\theta}}(x))\nabla p_{\boldsymbol{\theta}}(x)]$가 되어 기대 정답률의 기울기와 어긋난다. $c_G$의 성질은 다음과 같다.

- $G=2$에서는 $K=1$일 때만 0이 아니다. 그 확률은 $2p(1-p)$이고 $S=\frac12$이므로 $c_2=1$이다. $G=3$에서는 $K=1,2$의 $S$가 모두 $\sqrt2/3$이고 두 확률의 합이 $3p(1-p)$라서 $c_3=\sqrt2$다. 두 경우에는 배율이 $p$에 의존하지 않는다.
- $p\to0$이면 $K=1$ 항만 1차로 남는다. $Gp\cdot\sqrt{G-1}/G$를 $p$로 나누므로 $c_G(p)\to\sqrt{G-1}$이다. 정답과 오답을 바꾸어도 식이 같아 $p\to1$에서도 같은 값이다.
- $\sqrt{q(1-q)}$는 $q$에 대해 오목하므로 옌센 부등식으로 $c_G(p)\le1/\sqrt{p(1-p)}$이다. $G\to\infty$이면 $\hat p\to p$라서 등호에 다가간다.

$G=16$이면 $p\to0$에서 배율이 $\sqrt{15}\approx3.87$에 다가가고 $p=0.5$에서는 2를 넘지 못한다. 표준편차 나눔은 아주 어렵거나 아주 쉬운 프롬프트의 비중을 키운다. $G\to\infty$의 배율 $1/\sqrt{p(1-p)}$는 $2\arcsin\sqrt p$의 도함수다. 이 극한에서 기울기는 기대 정답률 $\mathbb{E}_x[p]$가 아니라 $\mathbb{E}_x[2\arcsin\sqrt{p}]$를 올리는 방향이 된다.

보상이 세 값 이상이면 한 프롬프트 안에서도 방향이 바뀔 수 있다. $G=2$에서 표준화한 이득은 $\operatorname{sign}(R_1-R_2)$와 그 반대 부호다. 보상의 크기는 사라지고 순위만 남는다. 응답 세 개의 보상이 $0,1,10$이고 정책이 균등하면, 로짓에 대한 정책 경사는 $\pi_k(R_k-\bar r)$에서 $\frac19(-11,-8,19)$다. 여기서 $\bar r=11/3$은 기대 보상이다. 표준화한 추정량의 기댓값은 $\frac19(-2,0,2)$로 평행하지 않다. DeepSeek-R1처럼 정확도 보상과 형식 보상을 더한 값을 표준화하면 이진 보상의 결과를 그대로 적용할 수 없다.

### 네 응답으로 따라가는 계산

$G=4$이고 첫 응답만 정답이라 하자. $\bar R=0.25$, $S=\sqrt{0.25\cdot0.75}=0.4330$이다.

| 응답 | $R_i$ | $R_i-\bar R$ | 표준화 | 자신을 뺀 기준선 |
|---|---:|---:|---:|---:|
| 1 | 1 | 0.75 | 1.7321 | 1 |
| 2, 3, 4 | 0 | -0.25 | -0.5774 | -0.3333 |

마지막 열은 셋째 열의 $4/3$배다. 이제 $p=0.25$에서 $c_4$를 구한다. $K=1,2,3$의 확률은 $0.421875$, $0.2109375$, $0.046875$이고 $S$는 차례로 $0.4330$, $0.5$, $0.4330$이다.

$$
\begin{aligned}
\mathbb{E}[S]&=0.46875\cdot0.43301+0.2109375\cdot0.5
=0.30844\\
c_4(0.25)&=0.30844/0.1875=1.6450
\end{aligned}
$$

$p=0.5$에서는 $K=1,2,3$의 확률이 $0.25$, $0.375$, $0.25$다. $\mathbb{E}[S]=0.40401$이고 $c_4(0.5)=1.6160$이다. $G=4$에서는 두 배율이 거의 같다. 프롬프트 사이의 왜곡은 그룹이 클 때 뚜렷해진다.

### 모두 맞거나 모두 틀린 그룹

$K=0$이나 $K=G$이면 $R_i-\bar R=0$이므로 보상 항의 기울기가 정확히 0이다. KL 벌점이 있으면 그 항만 남는다. 이런 그룹이 나올 확률은 다음과 같다.

$$
\Pr(K\in\lbrace0,G\rbrace)=p^G+(1-p)^G
$$

$p=0.0048$은 [언어 모델 RL 후학습 분석](/posts/demystifying-reinforcement-learning-post-trainin/)에서 Qwen3-1.7B 기본 모델이 목표 문자열을 낼 사전 확률로 나온 값이다. $G=16$으로 두면 이 확률은 $0.9952^{16}\approx0.926$이다. 그룹 열 개 중 아홉 개 이상이 보상 신호를 내지 않는다.

기울기 0은 편향이 아니다. 식 (2)와 (3)의 기댓값에는 이 그룹들이 이미 들어 있다. 반대로 이런 그룹을 버리고 섞인 그룹이 나올 때까지 다시 뽑으면 기댓값이 $1/[1-p^G-(1-p)^G]$배가 된다. 이 배율도 $p$에 의존하므로 프롬프트의 가중치가 바뀐다.

### 응답 길이로 나누면 보상이 바뀐다

DeepSeekMath의 GRPO 목적함수는 토큰별 항을 응답 길이 $L_i$로 평균한다. 그러면 $\mathbf{u}_i$ 앞의 계수는 $(R_i-\bar R)/L_i$다. $L_i\ge1$이고 $L_i$는 $y_i$의 함수다. 식 (2)와 같은 방식으로 자신의 몫을 나눈다.

$$
\begin{aligned}
\mathbb{E}\Big[\bar R\,\frac{\mathbf{u}_i}{L_i}\Big]
&=\frac1G\,\mathbb{E}\Big[\frac{R_i\mathbf{u}_i}{L_i}\Big]
+\frac{G-1}{G}\,\bar r\;\mathbb{E}\Big[\frac{\mathbf{u}_i}{L_i}\Big]
&&\text{(독립)}\\
\mathbb{E}\Big[\frac{R_i-\bar R}{L_i}\mathbf{u}_i\Big]
&=\Big(1-\frac1G\Big)\mathbb{E}\Big[\frac{R-\bar r}{L}\,\mathbf{u}\Big]
\end{aligned}
$$

$\bar r=\mathbb{E}[R]$은 갱신 시점의 정책 $\boldsymbol{\theta}_{\text{old}}$에서 구한 기대 보상이고, 미분할 때는 그 값에 고정한 상수로 둔다. 그러면 로그 미분을 거꾸로 써서 우변의 기댓값을 $\nabla\,\mathbb{E}[(R-\bar r)/L]$로 적을 수 있다. $\bar r$까지 $\boldsymbol{\theta}$의 함수로 보고 미분하면 $-\mathbb{E}[1/L]\,\nabla\bar r$이 더 붙으므로, 이 등식은 $\bar r$을 고정한 한 갱신 지점의 국소 기울기에 대한 것이다. 그 지점에서는 최적화하는 보상이 $R$에서 $(R-\bar r)/L$로 바뀐 셈이다. $\mathbb{E}[\mathbf{u}/L]$은 일반적으로 0이 아니어서 기준선도 결과에 영향을 준다. 이진 보상이고 $0<p<1$이면 정답의 $(1-p)/L$은 짧을수록 크고, 오답의 $-p/L$은 길수록 크다. 길이만 놓고 보면 정답은 짧게, 오답은 길게 만드는 압력이 생긴다.

앞의 네 응답의 길이가 $(4,2,8,2)$라면 계수는 $(0.1875,-0.125,-0.03125,-0.125)$다. 똑같이 틀렸는데 길이 8인 응답의 토큰이 받는 음의 계수는 길이 2인 응답의 토큰이 받는 계수의 $1/4$이다.

DAPO와 MemAgent의 식 (2)는 그룹의 전체 토큰 수 $\sum_jL_j$로 나눈다. 이 예에서는 $16$이고 계수는 $(0.046875,-0.015625,-0.015625,-0.015625)$다. 분모가 공통이므로 그룹 안에서 토큰별 계수의 비율은 이득만으로 정해진다. $\mathbf{u}_i$는 토큰 $L_i$개의 항을 더한 것이므로 응답 전체의 기여에는 토큰 수가 그대로 반영된다. 다만 분모가 표본에 의존하기 때문에 기댓값이 일반적으로 $\nabla J$에 정확히 비례하지는 않으며, 응답이 긴 그룹은 토큰별 계수가 작아진다. 모든 응답의 길이가 같으면 두 방식 모두 상수배만 남긴다.

## 디노이징 스텝을 행동으로 보는 DDPO

확산 샘플러의 시점을 $1=t_0>t_1>\dots>t_N=0$이라 하고 프롬프트를 $c$라 하자. DDPO는 디노이징을 다음 MDP로 본다.

| 요소 | 토큰 생성 | 디노이징 |
|---|---|---|
| 상태 | 지금까지의 토큰열 | $(\mathbf{x}_{t_k},t_k,c)$ |
| 행동 | 다음 토큰 | 다음 표본 $\mathbf{x}_{t_{k+1}}$ |
| 정책 | 소프트맥스 | $\mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\theta}},n_k^2\mathbf{I})$ |
| 전이 | 토큰을 이어 붙임 | 행동이 곧 다음 상태 |
| 보상 | 완성된 응답 | $r(\mathbf{x}_0,c)$ |

샘플링의 무작위성은 모두 정책 안에 있고 전이는 결정적이다. 토큰 생성과 다른 점은 결과의 우도다. 응답 $y$는 모든 중간 상태를 담고 있어 $\log\pi_{\boldsymbol{\theta}}(y\mid x)$를 토큰별 로그확률의 합으로 계산한다. 이미지 $\mathbf{x}_0$에는 중간 표본이 남지 않으므로 $p_{\boldsymbol{\theta}}(\mathbf{x}_0\mid c)$는 중간 표본에 대한 적분이다. DDPO는 이 적분 대신 경로 전체의 확률을 쓴다.

$$
p_{\boldsymbol{\theta}}(\text{경로}\mid c)
=\mathcal{N}(\mathbf{x}_{t_0};\mathbf{0},\mathbf{I})
\prod_{k=0}^{N-1}\pi_{\boldsymbol{\theta}}(\mathbf{x}_{t_{k+1}}\mid\mathbf{x}_{t_k},c)
$$

미분과 적분의 순서를 바꿀 수 있고 $r\,\nabla\log p_{\boldsymbol{\theta}}$가 적분 가능하다고 하자. 로그 미분을 적용하면 초기 노이즈의 밀도는 $\boldsymbol{\theta}$와 무관해 사라진다.

$$
\nabla J=\mathbb{E}\Big[r(\mathbf{x}_0,c)\sum_{k=0}^{N-1}
\nabla_{\boldsymbol{\theta}}\log\pi_{\boldsymbol{\theta}}
(\mathbf{x}_{t_{k+1}}\mid\mathbf{x}_{t_k},c)\Big]
$$

보상은 값만 쓰이고 $\mathbf{x}_0$로 미분되지 않는다. 한 스텝의 입력을 $\mathbf{x}_t$, 출력을 $\mathbf{x}_s$ ($s<t$), 표준편차를 $n>0$이라 하자. $n$이 $\boldsymbol{\theta}$와 무관하면 로그확률과 기울기는 다음과 같다.

$$
\begin{aligned}
\log\pi_{\boldsymbol{\theta}}(\mathbf{x}_s\mid\mathbf{x}_t)
&=-\frac{\lVert\mathbf{x}_s-\boldsymbol{\mu}_{\boldsymbol{\theta}}\rVert^2}{2n^2}
-\frac d2\log(2\pi n^2)\\
\nabla_{\boldsymbol{\theta}}\log\pi_{\boldsymbol{\theta}}
&=\Big(\frac{\partial\boldsymbol{\mu}_{\boldsymbol{\theta}}}
{\partial\boldsymbol{\theta}}\Big)^{\!\top}
\frac{\mathbf{x}_s-\boldsymbol{\mu}_{\boldsymbol{\theta}}}{n^2}
&&\text{(연쇄법칙)}
\end{aligned}
\tag{4}
$$

같은 표본으로 여러 번 갱신하려면 확률비 $\rho$가 필요하다. $\mathbf{x}_s=\boldsymbol{\mu}_{\text{old}}+n\boldsymbol{\epsilon}$, $\mathbf{d}=\boldsymbol{\mu}_{\boldsymbol{\theta}}-\boldsymbol{\mu}_{\text{old}}$로 두면 정규화 상수가 지워진다.

$$
\begin{aligned}
\log\rho
&=\frac{\lVert n\boldsymbol{\epsilon}\rVert^2
-\lVert n\boldsymbol{\epsilon}-\mathbf{d}\rVert^2}{2n^2}\\
&=\frac{\boldsymbol{\epsilon}^\top\mathbf{d}}{n}
-\frac{\lVert\mathbf{d}\rVert^2}{2n^2}
&&\text{(제곱 전개)}
\end{aligned}
\tag{5}
$$

$\boldsymbol{\epsilon}$에 대한 평균에 부호를 바꾸면 $D_{\mathrm{KL}}(\pi_{\text{old}}\,\Vert\,\pi_{\boldsymbol{\theta}})=\lVert\mathbf{d}\rVert^2/(2n^2)$이다. 두 전이의 공분산이 같아서 인자의 순서를 바꾸어도 값이 같다. 이 $\rho$를 PPO의 clip 목적함수에 넣으면 토큰 모델과 같은 방식으로 학습할 수 있다.

로봇 제어처럼 생성한 행동이 다시 환경에 들어가는 경우에는 바깥 전이가 확률적일 수 있다. Diffusion Policy Policy Optimization은 환경의 MDP 안에 디노이징 MDP를 넣어 이 구조를 다룬다. 이때는 디노이징의 마지막 보상을 환경의 이득으로 바꾸어야 하며, 전체 문제가 문맥 밴딧으로 줄어들지 않는다.

## 결정론적 ODE를 같은 주변분포의 SDE로 바꾸기

플로우 매칭 모델은 보통 ODE를 풀어 샘플링한다. Euler 스텝은 $\mathbf{x}_{t-h}=\mathbf{x}_t-h\,\mathbf{v}_{\boldsymbol{\theta}}(\mathbf{x}_t,t)$이고 노이즈가 없다. 식 (5)에서 $\mathbf{d}\ne\mathbf{0}$을 고정하고 $n\to0$으로 보내면 둘째 항이 첫째 항보다 빨리 커져 $\log\rho\to-\infty$다. KL 발산도 무한대로 간다. $n=0$에서는 두 정책이 서로 다른 점에 놓인 디랙 분포라서 옛 정책의 표본에 새 정책이 주는 확률이 0이다. 탐색도 초기 노이즈에서만 생긴다.

퇴화하는 것은 스텝별 조건부 확률이다. ODE가 정의하는 최종 분포의 로그밀도는 속도장의 발산을 시간으로 적분해 구할 수 있다. 그 식은 [야코비안과 변수변환](/posts/math-change-of-variables/)에 있다. Flow-GRPO는 이 적분을 쓰지 않고 스텝마다 노이즈가 있는 SDE로 샘플러를 바꾼다.

선형 경로 $\mathbf{x}_t=(1-t)\mathbf{x}_0+t\boldsymbol{\epsilon}$에서 속도장은 $\mathbf{v}(\mathbf{x},t)=\mathbb{E}[\boldsymbol{\epsilon}-\mathbf{x}_0\mid\mathbf{x}_t=\mathbf{x}]$다. 노이즈 세기를 $g_t$로 적는다. Flow-GRPO 논문의 $\sigma_t$에 해당한다. [역시간 SDE와 확률 흐름 ODE](/posts/math-reverse-sde/)의 결과를 이 경로에 쓰면, 시간을 1에서 0으로 거꾸로 푸는 다음 SDE가 ODE와 같은 주변분포 $p_t$를 가진다.

$$
d\mathbf{x}=\Big[\mathbf{v}(\mathbf{x},t)
-\frac{g_t^2}{2}\mathbf{s}(\mathbf{x},t)\Big]dt
+g_t\,d\bar{\mathbf{w}}_t,\qquad dt<0
\tag{6}
$$

$\tau=1-t$, $q_\tau=p_{1-\tau}$로 두면 [Fokker-Planck 방정식](/posts/math-fokker-planck/)으로 확인할 수 있다. $p_t$가 양수이고 매끄러우며 드리프트가 해의 유일성을 보장할 만큼 정칙이라고 가정한다.

$$
\begin{aligned}
\partial_\tau q
&=\nabla\cdot(\mathbf{v}q)
&&\text{(연속방정식)}\\
&=\nabla\cdot(\mathbf{v}q)
-\tfrac{g^2}{2}\nabla\cdot(\mathbf{s}q)
+\tfrac{g^2}{2}\nabla\cdot\nabla q
&&(\mathbf{s}q=\nabla q)\\
&=-\nabla\cdot\big[(-\mathbf{v}+\tfrac{g^2}{2}\mathbf{s})q\big]
+\tfrac{g^2}{2}\nabla\cdot\nabla q
\end{aligned}
$$

마지막 줄은 $\tau$ 방향 드리프트가 $-\mathbf{v}+\frac{g^2}{2}\mathbf{s}$이고 확산 계수가 $g$인 SDE의 식이다. $d\tau=-dt$로 되돌리면 식 (6)이다.

스코어는 속도장에서 얻는다. $\hat{\mathbf{x}}_0=\mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t]$, $\hat{\boldsymbol{\epsilon}}=\mathbb{E}[\boldsymbol{\epsilon}\mid\mathbf{x}_t]$라 하면 $\mathbf{x}_t=(1-t)\hat{\mathbf{x}}_0+t\hat{\boldsymbol{\epsilon}}$이고 $\mathbf{v}=\hat{\boldsymbol{\epsilon}}-\hat{\mathbf{x}}_0$다.

$$
\begin{aligned}
\mathbf{x}_t+(1-t)\mathbf{v}
&=(1-t)\hat{\mathbf{x}}_0+t\hat{\boldsymbol{\epsilon}}
+(1-t)(\hat{\boldsymbol{\epsilon}}-\hat{\mathbf{x}}_0)
=\hat{\boldsymbol{\epsilon}}\\
\mathbf{s}(\mathbf{x}_t,t)
&=-\frac{\hat{\boldsymbol{\epsilon}}}{t}
=-\frac{\mathbf{x}_t+(1-t)\mathbf{v}}{t},
\qquad 0<t\le1
\end{aligned}
$$

둘째 줄의 첫 등식은 [Tweedie 공식](/posts/math-score-matching/)이다. 이를 식 (6)에 넣고 $t$에서 $s=t-h$로 Euler-Maruyama 한 스텝을 가면 전이가 가우시안이 된다.

$$
\begin{aligned}
\mathbf{x}_s&=l\,\mathbf{x}_t-m\,\mathbf{v}_{\boldsymbol{\theta}}(\mathbf{x}_t,t)
+n\,\boldsymbol{\epsilon},\\
l&=1-\frac{h g_t^2}{2t},\quad
m=h\Big(1+\frac{g_t^2(1-t)}{2t}\Big),\quad
n=g_t\sqrt h
\end{aligned}
\tag{7}
$$

이제 $\boldsymbol{\mu}_{\boldsymbol{\theta}}=l\mathbf{x}_t-m\mathbf{v}_{\boldsymbol{\theta}}$, $n>0$이므로 식 (4)와 (5)를 그대로 쓸 수 있다. 두 속도장 사이의 스텝별 KL 발산은 $\frac{m^2}{2n^2}\lVert\mathbf{v}_{\boldsymbol{\theta}}-\mathbf{v}_{\text{ref}}\rVert^2$이다.

주변분포가 같다는 결론에는 조건이 있다. 연속시간의 결과이므로 유한한 스텝에서는 이산화 오차가 생긴다. $1/t$ 때문에 $g_t^2/t$가 유계가 되도록 $g_t$를 잡아야 $t\to0$에서 계수가 발산하지 않는다. 또 스코어 변환은 $\mathbf{v}$가 선형 경로의 조건부 기댓값일 때 성립한다. 강화학습으로 바뀐 $\mathbf{v}_{\boldsymbol{\theta}}$는 이 관계를 정확히 지킨다는 보장이 없으므로, 학습 때의 SDE 샘플과 평가 때의 ODE 샘플이 같은 분포라고 단정할 수 없다.

## 이득으로 가중한 노이즈와 순방향 과정의 회귀

식 (4)에 식 (7)을 넣는다. $\boldsymbol{\theta}=\boldsymbol{\theta}_{\text{old}}$에서 $\mathbf{x}_s-\boldsymbol{\mu}_{\boldsymbol{\theta}}=n\boldsymbol{\epsilon}$이고 $\partial\boldsymbol{\mu}_{\boldsymbol{\theta}}/\partial\boldsymbol{\theta}=-m\,\partial\mathbf{v}_{\boldsymbol{\theta}}/\partial\boldsymbol{\theta}$다.

$$
\nabla_{\boldsymbol{\theta}}\log\pi_{\boldsymbol{\theta}}(\mathbf{x}_s\mid\mathbf{x}_t)
=-\frac mn\Big(\frac{\partial\mathbf{v}_{\boldsymbol{\theta}}}
{\partial\boldsymbol{\theta}}\Big)^{\!\top}\boldsymbol{\epsilon}
$$

표본 $N$개의 이득 $A_i$를 곱해 평균하면 이 스텝에서 보상을 올리는 방향이 나온다.

$$
\widehat{\nabla J}
=-\frac mn\,\nabla_{\boldsymbol{\theta}}
\Big[\frac1N\sum_{i=1}^{N}A_i\,
\boldsymbol{\epsilon}_i^\top\mathbf{v}_{\boldsymbol{\theta}}(\mathbf{x}_t^{(i)},t)\Big]
\tag{8}
$$

[DiffusionNFT](/posts/diffusionnft-online-diffusion-reinforcement-with/) 리뷰의 식 (22)는 최소화할 손실의 기울기라서 부호가 반대다. 보상을 높인 노이즈가 있으면 $\mathbf{x}_s$의 평균을 그 노이즈 쪽으로 옮기며, 평균이 $-m\mathbf{v}_{\boldsymbol{\theta}}$에 의존하므로 속도는 반대쪽으로 움직인다.

1차원에서 $\mathbf{x}_t=1$, $t=0.5$, $h=0.1$, $g_t=1$, $\mathbf{v}=0.4$라 하자. $l=0.9$, $m=0.15$, $n=\sqrt{0.1}=0.3162$이고 평균은 $0.9-0.06=0.84$다. 노이즈가 $(1,0.5,-0.5,-1)$이고 첫 표본만 보상 1을 받으면 이득은 $(0.75,-0.25,-0.25,-0.25)$다.

$$
\begin{aligned}
\tfrac14\textstyle\sum_iA_i\epsilon_i
&=\tfrac14(0.75-0.125+0.125+0.25)=0.25\\
\frac{\partial \hat J}{\partial v}
&=-\frac{0.15}{0.3162}\cdot0.25=-0.1186
\end{aligned}
$$

속도를 낮추면 $\mathbf{x}_s$의 평균이 커진다. 정답이 나온 $\epsilon=1$ 쪽이다.

### 스타인 항등식으로 본 보상의 기울기

$r_s(\mathbf{x}_s)$를 $\mathbf{x}_s$에서 샘플링을 마쳤을 때의 기대 보상이라 하고, 옛 정책으로 고정한 함수로 본다. 표준 가우시안 밀도 $\varphi$는 $\nabla\varphi(\boldsymbol{\epsilon})=-\boldsymbol{\epsilon}\varphi(\boldsymbol{\epsilon})$을 만족한다. $f(\boldsymbol{\epsilon})=r_s(\boldsymbol{\mu}+n\boldsymbol{\epsilon})$이 미분 가능하고 $f\varphi$가 무한대에서 0으로 가며 양변이 적분 가능하면 부분적분을 쓸 수 있다.

$$
\begin{aligned}
\mathbb{E}[\boldsymbol{\epsilon}f(\boldsymbol{\epsilon})]
&=-\int f\,\nabla\varphi\,d\boldsymbol{\epsilon}
=\int\varphi\,\nabla f\,d\boldsymbol{\epsilon}
&&\text{(부분적분)}\\
&=n\,\mathbb{E}\big[\nabla r_s(\boldsymbol{\mu}+n\boldsymbol{\epsilon})\big]
&&\text{(연쇄법칙)}
\end{aligned}
$$

식 (8)의 이득을 $r_s-b$로 두면 상수 $b$의 몫은 $\mathbb{E}[\boldsymbol{\epsilon}]=\mathbf{0}$이라 사라지고, $1/n$이 위의 $n$과 지워진다.

$$
\begin{aligned}
\mathbb{E}\big[\widehat{\nabla J}\big]
&=-m\Big(\frac{\partial\mathbf{v}_{\boldsymbol{\theta}}}
{\partial\boldsymbol{\theta}}\Big)^{\!\top}
\mathbb{E}\big[\nabla r_s(\boldsymbol{\mu}_{\boldsymbol{\theta}}+n\boldsymbol{\epsilon})\big]\\
&=\nabla_{\boldsymbol{\theta}}\,
\mathbb{E}\big[r_s(l\mathbf{x}_t-m\mathbf{v}_{\boldsymbol{\theta}}+n\boldsymbol{\epsilon})\big]
\end{aligned}
$$

노이즈를 가중하는 추정량이 보상을 역전파한 기울기와 같은 기댓값을 가진다. $r_s$가 미분되지 않아도 유계이면 가우시안으로 평활한 기대 보상은 미분 가능하고, 첫 식과 마지막 식은 여전히 같다. 이득을 전역 표준편차로 나누면 전체에 그 역수가 곱해진다. 그룹 표준편차로 나누면 앞에서 본 것처럼 배율이 표본에 의존한다.

### 확률비 없이 학습하는 DiffusionNFT

DiffusionNFT는 샘플링 경로를 쓰지 않는다. 최종 표본 $\mathbf{x}_0\sim\pi_{\text{old}}$와 보상 $r\in[0,1]$만 남기고, 새 노이즈로 $\mathbf{x}_t=(1-t)\mathbf{x}_0+t\boldsymbol{\epsilon}$을 만든다. 표본별 속도를 $\mathbf{z}=\boldsymbol{\epsilon}-\mathbf{x}_0$, 잔차를 $\mathbf{e}=\mathbf{z}-\mathbf{v}_{\text{old}}(\mathbf{x}_t,t)$, 학습할 변화를 $\boldsymbol{\delta}=\mathbf{v}_{\boldsymbol{\theta}}-\mathbf{v}_{\text{old}}$라 하자. $\beta>0$일 때 손실은 다음과 같다.

$$
\mathcal{L}=\mathbb{E}\big[
r\lVert\beta\boldsymbol{\delta}-\mathbf{e}\rVert^2
+(1-r)\lVert\beta\boldsymbol{\delta}+\mathbf{e}\rVert^2\big]
$$

첫 항은 $\mathbf{v}_{\text{old}}+\beta\boldsymbol{\delta}$를, 둘째 항은 $\mathbf{v}_{\text{old}}-\beta\boldsymbol{\delta}$를 $\mathbf{z}$에 맞춘다. $r+(1-r)=1$을 써서 전개하고 $\mathbf{x}_t$를 고정한 채 $\boldsymbol{\delta}$로 최소화한다.

$$
\begin{aligned}
\mathcal{L}(\mathbf{x}_t)
&=\beta^2\lVert\boldsymbol{\delta}\rVert^2
-2\beta\,\boldsymbol{\delta}^\top\mathbb{E}[(2r-1)\mathbf{e}\mid\mathbf{x}_t]
+\mathbb{E}[\lVert\mathbf{e}\rVert^2\mid\mathbf{x}_t]\\
\boldsymbol{\delta}^\ast
&=\frac1\beta\,\mathbb{E}[(2r-1)\mathbf{e}\mid\mathbf{x}_t]
&&\text{(기울기 0)}\\
&=\frac2\beta\,\mathbb{E}[r\,\mathbf{e}\mid\mathbf{x}_t]
&&(\mathbb{E}[\mathbf{e}\mid\mathbf{x}_t]=\mathbf{0})
\end{aligned}
\tag{9}
$$

마지막 줄은 $\mathbf{v}_{\text{old}}$가 $\pi_{\text{old}}$의 정확한 조건부 기댓값일 때 성립한다. $\alpha(\mathbf{x}_t)=\mathbb{E}[r\mid\mathbf{x}_t]>0$이고 $\mathbf{v}^+$가 $r$로 다시 가중한 분포의 속도장이면 $\mathbf{v}^+=\mathbb{E}[r\mathbf{z}\mid\mathbf{x}_t]/\alpha(\mathbf{x}_t)$다. 따라서 $\mathbb{E}[r\mathbf{e}\mid\mathbf{x}_t]=\alpha(\mathbf{x}_t)(\mathbf{v}^+-\mathbf{v}_{\text{old}})$이고, 이것이 리뷰의 식 (4)에 나온 개선 방향 $\boldsymbol{\Delta}$다. 리뷰의 식 (3)은 강도를 $1/\beta$로 적는다. 이 손실의 최소점은 방향이 같고 계수가 $2/\beta$다.

작은 예로 $t=0.5$, $\mathbf{x}_t=0.1$에서 사후확률이 $\mathbf{x}_0=1$은 $0.6$, $\mathbf{x}_0=-1$은 $0.4$이고 보상이 각각 1과 0이라 하자. $\mathbf{z}$는 $-1.8$과 $2.2$, $\mathbf{v}_{\text{old}}=-0.2$, 잔차는 $-1.6$과 $2.4$다. $\boldsymbol{\Delta}=0.6\cdot(-1.6)=-0.96$이다. $\beta=2$이면 최소점의 속도는 $-1.16$, $\beta=1$이면 $-2.12$다. 보상 1인 표본만 학습했을 때의 속도가 $-1.8$이므로 $\beta=1$에서는 그 점을 지나쳐 외삽한다.

두 방법의 첫 기울기를 나란히 놓으면 차이가 드러난다.

| 비교 | Flow-GRPO | DiffusionNFT |
|---|---|---|
| 신호 | 이득 $\times$ 주입 노이즈 $\boldsymbol{\epsilon}_i$ | 이득 $\times$ 잔차 $\mathbf{z}-\mathbf{v}_{\text{old}}$ |
| 저장할 것 | 스텝별 $\mathbf{x}_t,\mathbf{x}_s$와 로그확률 | 최종 표본 $\mathbf{x}_0$와 보상 |
| 샘플러 | 스텝마다 $n>0$ | 결정론적 샘플러도 가능 |
| 목표 | 기대 보상의 정책 경사 | 보상으로 가중한 속도장으로의 회귀 |

오른쪽 열에서 이득이라 부를 수 있는 이유는 식 (9)에 있다. $\mathbb{E}[\mathbf{e}\mid\mathbf{x}_t]=\mathbf{0}$이면 상수 $b$를 써서 $(2r-1)\mathbf{e}$를 $2(r-b)\mathbf{e}$로 바꾸어도 기댓값이 같다. DiffusionNFT의 갱신은 정책 경사의 추정값이 아니다. 두 방법이 같은 점으로 수렴한다는 결론은 이 식에서 나오지 않는다.

## 열거, 유한차분, 표본으로 확인하기

첫 부분은 응답 네 개짜리 정책에서 가능한 그룹 256개를 모두 열거해 식 (2), (3)의 배율을 유한차분 기울기와 비교한다. 둘째 부분은 데이터 분포가 $\mathcal{N}(1.5,0.25)$일 때의 정확한 속도장으로 ODE와 SDE를 푼다. $g_t^2=2t$로 두어 $g_t^2/t$를 유계로 만들었다. 셋째 부분은 미분되지 않는 보상 $\mathbf{1}[\mathbf{x}_s>1]$에서 식 (8)을 확인한다.

```python
import itertools
import math
import numpy as np

rng = np.random.default_rng(0)

# 1) 응답 4개짜리 소프트맥스 정책에서 크기 4인 그룹을 모두 열거
G, R = 4, np.array([1.0, 0.0, 0.0, 1.0])
z = np.array([0.2, -0.4, 0.5, 0.0])
def probs(z):
    return np.exp(z) / np.exp(z).sum()
pi = probs(z)
p = pi @ R
grad_p = np.array([(probs(z + 1e-5 * e) @ R - probs(z - 1e-5 * e) @ R) / 2e-5
                   for e in np.eye(4)])
score = np.eye(4) - pi                       # y행 = 로짓에 대한 grad log pi(y)
g_mean, g_std = np.zeros(4), np.zeros(4)
for ys in itertools.product(range(4), repeat=G):
    ys = np.array(ys)
    A, w = R[ys] - R[ys].mean(), pi[ys].prod()
    g_mean += w * (A @ score[ys]) / G
    if A.std() > 0:
        g_std += w * ((A / A.std()) @ score[ys]) / G
c = sum(math.comb(G, k) * p**k * (1 - p)**(G - k) * math.sqrt(k * (G - k)) / G
        for k in range(G + 1)) / (p * (1 - p))

# 2) 데이터 N(1.5, 0.25)의 정확한 속도장으로 ODE와 SDE를 푼다
def vel(x, t):
    var = (1 - t)**2 * 0.25 + t**2
    return -1.5 + (t - (1 - t) * 0.25) / var * (x - (1 - t) * 1.5)
steps, h = 400, 1 / 400
xo = rng.standard_normal(100_000)
xs = xo.copy()
for k in range(steps):
    t = 1 - k * h
    xo = xo - h * vel(xo, t)
    v = vel(xs, t)                           # g_t^2 = 2t
    xs = xs - h * (v + xs + (1 - t) * v) + math.sqrt(2 * t * h) * rng.standard_normal(xs.size)

# 3) 한 스텝의 보상 1[x_s > 1]
l, m, n, x_t, v0 = 0.9, 0.15, math.sqrt(0.1), 1.0, 0.4
def success(v):
    return 0.5 * math.erfc((1 - (l * x_t - m * v)) / (n * math.sqrt(2)))
eps = rng.standard_normal(1_000_000)
r = (l * x_t - m * v0 + n * eps > 1).astype(float)

print("1-1/G:", 1 - 1 / G, "| 열거/유한차분:", np.round(g_mean / grad_p, 5))
print("c_G(p):", round(c, 5), "| 열거/유한차분:", np.round(g_std / grad_p, 5))
print("ODE 평균, 표준편차:", round(xo.mean(), 4), round(xo.std(), 4))
print("SDE 평균, 표준편차:", round(xs.mean(), 4), round(xs.std(), 4))
print("dJ/dv 유한차분:", round((success(v0 + 1e-5) - success(v0 - 1e-5)) / 2e-5, 5))
print("dJ/dv 이득 가중 노이즈:", round(-(m / n) * np.mean((r - r.mean()) * eps), 5))
```

```text
1-1/G: 0.75 | 열거/유한차분: [0.75 0.75 0.75 0.75]
c_G(p): 1.61608 | 열거/유한차분: [1.61608 1.61608 1.61608 1.61608]
ODE 평균, 표준편차: 1.4995 0.4982
SDE 평균, 표준편차: 1.5001 0.5
dJ/dv 유한차분: -0.1665
dJ/dv 이득 가중 노이즈: -0.16632
```

앞의 두 줄에서는 네 성분의 비율이 모두 같은 배율이어서 이진 보상에서 방향이 보존됨을 보여 준다. ODE와 SDE의 평균과 표준편차는 이산화 오차와 표본 오차 안에서 목표값 $1.5$, $0.5$와 맞는다. 마지막 두 줄도 표본 오차 안에서 일치한다.

## 결과가 달라지는 부호와 조건

- **시간의 방향**: 이 글의 $\mathbf{v}$는 데이터에서 노이즈로 향하므로 샘플링 스텝이 $-m\mathbf{v}$다. 노이즈에서 데이터로 향하는 규약에서는 속도의 부호가 바뀌고 식 (8)의 앞 부호도 바뀐다. 스코어 항의 부호를 그대로 옮기면 주변분포가 달라진다.
- **두 배율의 차이**: $1-1/G$는 $G$가 고정되면 학습률로 흡수된다. $c_G(p)$는 $G\ge4$에서 프롬프트의 성공확률에 의존하므로 학습률 하나로 흡수되지 않는다.
- **표준편차의 정의**: 제곱합을 $G-1$로 나누는 표본 표준편차를 쓰면 이득이 $\sqrt{(G-1)/G}$배가 된다. 상수배라서 방향은 같다. 분모에 더하는 작은 상수는 다르다. 연속 보상에서 그룹의 $S$가 그 상수와 비슷하게 작으면 배율이 그룹마다 달라진다.
- **시퀀스 확률비와 토큰 확률비**: $\boldsymbol{\theta}_{\text{old}}$에서는 길이 정규화를 빼면 두 형태의 보상 항 기울기가 같다. 갱신을 이어 가면 토큰마다 자르는 clip과 시퀀스 전체를 한 번에 자르는 clip이 다른 항을 멈춘다.
- **차원에 대한 합과 평균**: 식 (5)의 로그확률은 $d$개 성분의 합이다. 평균으로 구현하면 $\log\rho$가 $1/d$배가 되어 같은 clip 범위가 훨씬 느슨한 제약이 된다.
- **기울기 0의 의미**: 모두 틀린 그룹의 보상 항이 0인 것은 최적점이라는 뜻이 아니다. $p>0$이면 $\nabla p=p\,\mathbf{u}_+$는 0이 아닐 수 있고, 그 그룹의 표본에서 드러나지 않았을 뿐이다.

## 이 식이 나오는 리뷰

- [DeepSeek-R1](/posts/deepseek-r1-incentivizes-reasoning-in-llms-throu/): 식 (1)의 GRPO 목적함수에 그룹 보상으로 만든 $A_i$가 들어가며, 정확도 보상과 형식 보상을 더한 값이 표준화된다.
- [Demystifying RL Post-Training](/posts/demystifying-reinforcement-learning-post-trainin/): 토큰 MDP를 다룬 절에서 결정적 전이와 끝에만 있는 보상으로 목적함수를 문맥 밴딧으로 줄이고, 5.2절의 결과에서 사전 확률이 낮은 행동을 sparse 보상과 dense 보상으로 학습할 때의 차이를 비교한다.
- [MemAgent](/posts/memagent-reshaping-long-context-llm-with-multi-c/): 식 (1)에서 표준편차로 나누지 않은 그룹 평균 기준선을 쓰고, 식 (2)에서 모든 대화의 전체 토큰 수로 손실을 정규화한다.
- [DiffusionNFT](/posts/diffusionnft-online-diffusion-reinforcement-with/): 식 (18)~(26)에서 FlowGRPO의 기울기를 이득으로 가중한 노이즈와 보상의 기울기로 다시 쓰고, 식 (3)과 (4)에서 보상으로 나눈 분포의 속도장 차이를 개선 방향으로 삼는다.
- [Reasoning with Sampling](/posts/reasoning-with-sampling-your-base-model-is-smart/): 우도 분포와 pass@k를 다룬 절, 네 벤치마크 표에서 GRPO로 사후학습한 모델을 파워 샘플링의 비교 기준으로 쓴다.

## 참고문헌

- Zhihong Shao, Peiyi Wang, Qihao Zhu 외, *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, arXiv 2024. <https://arxiv.org/abs/2402.03300>
- DeepSeek-AI, Daya Guo, Dejian Yang 외, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, arXiv 2025. <https://arxiv.org/abs/2501.12948>
- Qiying Yu, Zheng Zhang, Ruofei Zhu 외, *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, arXiv 2025. <https://arxiv.org/abs/2503.14476>
- Kevin Black, Michael Janner, Yilun Du 외, *Training Diffusion Models with Reinforcement Learning*, arXiv 2023. <https://arxiv.org/abs/2305.13301>
- Allen Z. Ren, Justin Lidard, Lars L. Ankile 외, *Diffusion Policy Policy Optimization*, arXiv 2024. <https://arxiv.org/abs/2409.00588>
- Jie Liu, Gongye Liu, Jiajun Liang 외, *Flow-GRPO: Training Flow Matching Models via Online RL*, arXiv 2025. <https://arxiv.org/abs/2505.05470>
- Kaiwen Zheng, Huayu Chen, Haotian Ye 외, *DiffusionNFT: Online Diffusion Reinforcement with Forward Process*, arXiv 2025. <https://arxiv.org/abs/2509.16117>
