---
title: "월드 모델과 상상 속 학습: RSSM과 λ-수익"
date: 2026-12-28 06:09:00 +0900
categories:
  - AI
  - Math
tags: [math, reinforcement-learning, world-model, rssm, elbo, lambda-return]
description: "순차 잠재변수 모델의 ELBO에서 RSSM과 KL balancing을, 상상 궤적에서 λ-수익 재귀와 정책 기울기를 유도하고 모델 오차의 상계를 구한다."
permalink: /posts/math-rl-world-models/
math: true
---

[Dreamer 리뷰](/posts/dream-to-control-learning-behaviors-by-latent-im/)에는 다음 재귀식이 나온다.

$$
\mathrm{V}_\lambda(s_\tau)=r_\tau+\gamma\big((1-\lambda)\,v_\psi(s_{\tau+1})+\lambda\,\mathrm{V}_\lambda(s_{\tau+1})\big)
$$

여기서 $s_{\tau+1}$과 $r_\tau$는 환경이 아니라 학습한 모델이 낸 값이다. 정책은 이 값을 키우는 방향으로 갱신되고, 기울기는 모델의 전이를 거슬러 행동까지 흐른다. 이 식을 읽으려면 네 가지를 알아야 한다. 잠재 상태를 어떤 손실로 배우는가, 여러 길이의 수익이 왜 한 줄 재귀로 줄어드는가, 기울기가 어떤 경로로 정책에 닿는가, 모델이 틀리면 값이 얼마나 어긋나는가.

이 글은 관측을 $\mathbf{o}_t$, 결정적 상태를 $\mathbf{h}_t$, 확률적 잠재변수를 $\mathbf{z}_t$로 쓰고, 둘을 묶은 모델 상태를 $\mathbf{m}_t=(\mathbf{h}_t,\mathbf{z}_t)$로 쓴다. PlaNet의 $s_t$는 여기의 $\mathbf{z}_t$이고, Dreamer와 DreamerV3의 $s_t$는 $\mathbf{m}_t$다.

## 모델 없는 갱신과 모델 기반 갱신

[몬테카를로와 TD](/posts/math-rl-monte-carlo-td/)에서 본 TD(0) 갱신은 다음과 같다.

$$
\hat{V}(s_t)\leftarrow\hat{V}(s_t)+\eta\big(r_t+\gamma\hat{V}(s_{t+1})-\hat{V}(s_t)\big)
$$

$s_{t+1}\sim P(\cdot\mid s_t,a_t)$은 환경이 뽑아 준다. 갱신에 필요한 것은 표본뿐이고 $P$의 식은 필요 없다. 이런 방법을 모델 없는(model-free) 방법이라고 한다.

모델 기반(model-based) 방법은 같은 전이 기록으로 $\hat{P}(s'\mid s,a)$와 $\hat{r}(s,a)$를 먼저 배운다. 배운 모델의 쓰임은 크게 두 가지다.

- **계획**: 후보 행동열을 모델에서 펼쳐 보고 예측 수익이 큰 것을 고른다.
- **상상**: 모델에서 뽑은 궤적으로 가치함수와 정책을 갱신한다.

가치함수가 있느냐로 두 방법이 갈리지는 않는다. Dreamer 계열은 모델과 가치함수를 함께 쓴다. 차이는 갱신에 들어가는 전이를 누가 뽑느냐에 있다. 실제 MDP를 $M$, 학습한 모델을 $\hat{M}$이라 하면, 상상 궤적만으로 배우는 가치함수가 향하는 곳은 $V^\pi_M$이 아니라 $V^\pi_{\hat{M}}$이다. 환경 표본을 아끼는 대가로 두 함수의 차이를 떠안는다.

관측이 이미지이면 문제가 하나 더 있다. 이미지 한 장은 속도나 가려진 물체를 담지 못하므로 마르코프 상태가 아니다. 그래서 전이 모델을 세우기 전에 과거를 요약하는 잠재 상태부터 배워야 한다.

## 순차 잠재변수 모델의 ELBO

초기 상태 $\mathbf{z}_0$와 $a_0$를 고정하고, 관측열이 다음 과정으로 생긴다고 둔다.

$$
p(\mathbf{o}_{1:T},\mathbf{z}_{1:T}\mid a_{0:T-1})
=\prod_{t=1}^{T}p(\mathbf{o}_t\mid\mathbf{z}_t)\,p(\mathbf{z}_t\mid\mathbf{z}_{t-1},a_{t-1})
$$

행동열은 주어진 입력으로 다룬다. 행동이 과거의 관측과 행동에만 의존하면 정책의 확률은 모델 매개변수와 무관한 인자로 떨어져 나가기 때문이다. 아래에서는 바깥의 행동 조건을 표기에서 생략한다.

근사 사후분포는 시점 $t$까지의 정보만 쓰는 필터링 형태로 고른다.

$$
q(\mathbf{z}_{1:T}\mid\mathbf{o}_{1:T})
=\prod_{t=1}^{T}q(\mathbf{z}_t\mid\mathbf{z}_{t-1},a_{t-1},\mathbf{o}_t)
$$

[ELBO](/posts/math-elbo/)의 일반식을 전체 열에 적용하면 다음과 같다. $q$가 양인 곳에서 $p(\mathbf{o}_{1:T},\mathbf{z}_{1:T})$도 양이고, 두 로그의 차가 $q$에 대해 적분 가능하다고 가정한다.

$$
\log p(\mathbf{o}_{1:T})\ge
\mathbb{E}_q\big[\log p(\mathbf{o}_{1:T},\mathbf{z}_{1:T})-\log q(\mathbf{z}_{1:T}\mid\mathbf{o}_{1:T})\big]
$$

양변의 차이는 $D_{\mathrm{KL}}(q(\mathbf{z}_{1:T}\mid\mathbf{o}_{1:T})\,\Vert\,p(\mathbf{z}_{1:T}\mid\mathbf{o}_{1:T}))$이다.

### 시점별 항으로 나누기

$q_t=q(\mathbf{z}_t\mid\mathbf{z}_{t-1},a_{t-1},\mathbf{o}_t)$, $p_t=p(\mathbf{z}_t\mid\mathbf{z}_{t-1},a_{t-1})$로 줄여 쓴다. 두 곱을 대입하고 곱의 로그를 합으로 바꾼다.

$$
\begin{aligned}
&\log p(\mathbf{o}_{1:T},\mathbf{z}_{1:T})-\log q(\mathbf{z}_{1:T}\mid\mathbf{o}_{1:T})\\
&\quad=\sum_{t=1}^{T}\big(\log p(\mathbf{o}_t\mid\mathbf{z}_t)+\log p_t-\log q_t\big)
\end{aligned}
$$

$t$번째 항에는 $\mathbf{z}_{t-1}$과 $\mathbf{z}_t$만 들어 있다. 그 뒤의 변수는 $\mathbf{z}_T$부터 거꾸로 적분해 없앤다. $q_T$는 $\mathbf{z}_T$에 대해 정규화되어 있고 앞선 인자들은 $\mathbf{z}_T$를 포함하지 않으므로 적분이 1이다. $\mathbf{z}_{T-1}$부터 $\mathbf{z}_{t+1}$까지 같은 계산을 반복한다.

$$
\int q_{t+1}\,q_{t+2}\cdots q_T\;d\mathbf{z}_{t+1:T}=1
$$

앞쪽 변수를 적분하면 $\mathbf{z}_{t-1}$의 주변분포가 남는다. 이것을 $\bar{q}_{t-1}(\mathbf{z}_{t-1})$로 쓴다. 필터링 형태이므로 $\bar{q}_{t-1}$은 $\mathbf{o}_{\le t-1}$과 $a_{<t-1}$에만 의존한다. 이제 전이 쪽 두 로그를 묶는다.

$$
\begin{aligned}
\mathbb{E}_q[\log p_t-\log q_t]
&=\mathbb{E}_{\bar{q}_{t-1}}\Big[\int q_t(\log p_t-\log q_t)\,d\mathbf{z}_t\Big] && \text{반복 기댓값}\\
&=-\mathbb{E}_{\bar{q}_{t-1}}\big[D_{\mathrm{KL}}(q_t\,\Vert\,p_t)\big] && \text{KL의 정의}
\end{aligned}
$$

모든 시점을 더하면 재구성 항과 전이 KL로 나뉜 하한을 얻는다.

$$
\log p(\mathbf{o}_{1:T})\ge\sum_{t=1}^{T}\Big(
\mathbb{E}_{\bar{q}_t}[\log p(\mathbf{o}_t\mid\mathbf{z}_t)]
-\mathbb{E}_{\bar{q}_{t-1}}\big[D_{\mathrm{KL}}(q_t\,\Vert\,p_t)\big]\Big)
\tag{1}
$$

재구성 항은 $\mathbf{z}_t$에 관측 정보를 담게 한다. KL 항은 관측을 본 $q_t$가 관측을 보지 않은 예측 $p_t$에서 벗어난 만큼 비용을 매긴다. $p_t$가 $q_t$에 가까워지면 관측 없이도 다음 상태를 뽑을 수 있고, 이것이 상상의 근거가 된다.

### 필터링이라는 조건의 대가

정확한 사후분포를 같은 방식으로 분해하면 미래 관측이 남는다.

$$
p(\mathbf{z}_{1:T}\mid\mathbf{o}_{1:T})=\prod_{t=1}^{T}p(\mathbf{z}_t\mid\mathbf{z}_{t-1},\mathbf{o}_{t:T})
$$

$\mathbf{z}_{t-1}$이 주어지면 마르코프 성질로 과거 관측은 빠지지만, $\mathbf{o}_{t+1:T}$는 여전히 $\mathbf{z}_t$에 대한 정보를 준다. 필터링 $q_t$는 앞부분이 같은 두 관측열에 같은 분포를 내야 하므로 일반적으로 이 분포와 일치할 수 없다. 식 (1)의 부등식은 그대로 성립하지만, $q$의 표현력을 아무리 키워도 틈이 남을 수 있다. 그래도 필터링을 쓰는 이유는 행동하는 시점에 미래 관측이 없기 때문이다.

## RSSM의 두 상태와 KL balancing

### 결정적 경로와 확률적 경로

식 (1)의 전이가 모두 확률적이면 기억이 어렵다. 한 성분이 $z_t=z_{t-1}+\sigma\epsilon_t$로 값을 넘긴다면, $k$스텝 뒤에는 분산 $k\sigma^2$의 잡음이 쌓인다. 값을 보존하려면 $\sigma$를 0으로 보내야 한다. 반대로 전이가 모두 결정적이면 같은 시작 상태와 행동열에서 잠재 궤적이 하나만 나온다. 다음 값이 $+1$과 $-1$ 가운데 반반으로 정해지는 환경에서 제곱 오차로 배운 결정적 예측은 평균인 0이 되는데, 0은 실제로 나오지 않는 값이다.

RSSM(recurrent state-space model)은 두 경로를 한 상태에 둔다.

$$
\begin{aligned}
\mathbf{h}_t&=f(\mathbf{h}_{t-1},\mathbf{z}_{t-1},a_{t-1}) && \text{결정적 상태}\\
\mathbf{z}_t&\sim p(\mathbf{z}_t\mid\mathbf{h}_t) && \text{사전분포}\\
\mathbf{z}_t&\sim q(\mathbf{z}_t\mid\mathbf{h}_t,\mathbf{o}_t) && \text{사후분포}\\
\mathbf{o}_t&\sim p(\mathbf{o}_t\mid\mathbf{h}_t,\mathbf{z}_t) && \text{디코더}
\end{aligned}
$$

$\mathbf{h}_t$는 새로운 확률변수가 아니다. 재귀를 풀면 $(\mathbf{z}_{1:t-1},a_{0:t-1})$의 함수다. 따라서 적분 변수는 여전히 $\mathbf{z}_{1:T}$뿐이고, 식 (1)의 유도에서 $(\mathbf{z}_{t-1},a_{t-1})$이라는 조건을 $\mathbf{h}_t$로 바꾸면 된다. 유도에 쓴 성질, 곧 $t$번째 항이 $\mathbf{z}_{>t}$를 포함하지 않고 각 $q_t$가 정규화되어 있다는 점도 그대로다. 보상을 $\mathbf{m}_t$가 주어졌을 때 $\mathbf{o}_t$와 조건부 독립인 또 하나의 관측으로 더하면 목적함수는 다음과 같다.

$$
\begin{aligned}
\sum_{t=1}^{T}\mathbb{E}_q\big[&\log p(\mathbf{o}_t\mid\mathbf{h}_t,\mathbf{z}_t)+\log p(r_t\mid\mathbf{h}_t,\mathbf{z}_t)\\
&-D_{\mathrm{KL}}(q(\mathbf{z}_t\mid\mathbf{h}_t,\mathbf{o}_t)\,\Vert\,p(\mathbf{z}_t\mid\mathbf{h}_t))\big]
\end{aligned}
\tag{2}
$$

$\mathbf{h}_t$는 $p$와 $q$가 같은 함수 $f$로 계산하므로 KL을 만들지 않는다. 여기서 구현 제약이 하나 나온다. $\mathbf{o}_t$의 정보는 $\mathbf{z}_t$의 표본을 거쳐서만 디코더로 가야 한다. $\mathbf{o}_t$를 $f$의 입력에 직접 넣으면 KL이 비용을 매기지 못하는 통로가 생긴다.

### 한 KL을 두 기울기로 나누기

KL을 줄이는 방법은 두 가지다. 사전분포가 사후분포를 따라가거나, 사후분포가 정보를 버리고 사전분포 쪽으로 내려온다. 전이 모델이 덜 배워진 초기에 두 번째가 우세하면 표현이 관측 정보를 잃는다. DreamerV2의 KL balancing은 두 방향의 속도를 따로 정한다.

기울기 정지 연산을 $\operatorname{sg}(x)=x$, $\partial\operatorname{sg}(x)/\partial x=0$으로 정의한다. 사후분포와 사전분포의 매개변수를 $\boldsymbol{\psi}_q$, $\boldsymbol{\psi}_p$로 나누고 $K=D_{\mathrm{KL}}(q\,\Vert\,p)$라 하면, $0<\kappa<1$에 대해 손실은 다음과 같다.

$$
\mathcal{L}_{\mathrm{bal}}
=\kappa\,D_{\mathrm{KL}}(\operatorname{sg}(q)\,\Vert\,p)
+(1-\kappa)\,D_{\mathrm{KL}}(q\,\Vert\,\operatorname{sg}(p))
$$

순전파에서 $\operatorname{sg}$는 항등이므로 값은 $\kappa K+(1-\kappa)K=K$다. 기울기는 다르다. $\boldsymbol{\psi}_p$는 첫 항에만, $\boldsymbol{\psi}_q$는 둘째 항에만 미분 가능한 형태로 남는다.

$$
\nabla_{\boldsymbol{\psi}_p}\mathcal{L}_{\mathrm{bal}}=\kappa\,\nabla_{\boldsymbol{\psi}_p}K,
\qquad
\nabla_{\boldsymbol{\psi}_q}\mathcal{L}_{\mathrm{bal}}=(1-\kappa)\,\nabla_{\boldsymbol{\psi}_q}K
$$

$q=\mathcal{N}(\mu_q,1)$, $p=\mathcal{N}(\mu_p,1)$이면 [KL 발산](/posts/math-kl-divergence/)은 $K=(\mu_q-\mu_p)^2/2$다. $\mu_q=1$, $\mu_p=0$에서 $K=0.5$, $\partial K/\partial\mu_q=1$, $\partial K/\partial\mu_p=-1$이다. 학습률 $\eta=0.5$로 한 번 내려가면 다음과 같다.

| 손실 | 새 $\mu_q$ | 새 $\mu_p$ |
|---|---|---|
| $K$ | $1-0.5\cdot1=0.5$ | $0+0.5\cdot1=0.5$ |
| $\kappa=0.8$ balancing | $1-0.5\cdot0.2=0.9$ | $0+0.5\cdot0.8=0.4$ |

KL balancing은 학습 속도만 바꾸는 장치가 아니다. $\boldsymbol{\psi}_q$에는 재구성 항 $\mathcal{R}$의 기울기도 들어온다. 두 매개변수가 분리되어 있고 $\mathcal{R}$이 $\boldsymbol{\psi}_p$에 의존하지 않는다면, 정지점의 조건은 다음과 같다.

$$
\nabla_{\boldsymbol{\psi}_q}\mathcal{R}=(1-\kappa)\nabla_{\boldsymbol{\psi}_q}K,
\qquad
\nabla_{\boldsymbol{\psi}_p}K=\mathbf{0}
$$

이는 $\mathcal{R}-(1-\kappa)K$의 정지점 조건과 같다. 사후분포 쪽에서는 KL의 가중치를 $1-\kappa$로 낮춘 셈이다. 실제 RSSM에서는 $p$와 $q$가 $\mathbf{h}_t$를 공유하므로, 이 분리는 분포의 매개변수(평균이나 logit) 수준에서 성립하고 $f$는 두 항의 기울기를 함께 받는다.

## 상상 궤적의 λ-수익과 역방향 재귀

경험에서 얻은 모델 상태 $\mathbf{m}_0$에서 출발해, 정책과 사전분포만으로 $H$스텝을 펼친다. 보상 예측은 $\hat{r}_t$, 가치 예측은 $v_t=\hat{V}(\mathbf{m}_t)$로 쓴다. 시점 $t$에서 지평까지 남은 길이를 $N=H-t$라 하면, $1\le n\le N$에 대한 $n$-스텝 수익은 다음과 같다.

$$
G_t^{(n)}=\sum_{k=0}^{n-1}\gamma^k\hat{r}_{t+k}+\gamma^n v_{t+n}
$$

$n$이 작으면 $\hat{V}$의 오차에, 크면 긴 궤적의 분산과 모델 오차에 더 노출된다. λ-수익은 여러 $n$을 섞는다.

$$
G_t^\lambda=(1-\lambda)\sum_{n=1}^{N-1}\lambda^{n-1}G_t^{(n)}+\lambda^{N-1}G_t^{(N)},
\qquad 0\le\lambda\le1
\tag{3}
$$

$\lambda=0$에서는 $0^0=1$로 읽는다. 등비급수 합으로 가중치를 더하면 $(1-\lambda^{N-1})+\lambda^{N-1}=1$이다.

Dreamer 논문의 정의는 시작점과 상관없이 $n=H$까지 더하고, 지평을 넘는 $n$은 $G_t^{(N)}$으로 자른다. $n\ge N$인 항이 모두 같은 값이므로 그 가중치를 모으면 식 (3)의 마지막 가중치가 된다.

$$
(1-\lambda)\sum_{n=N}^{H-1}\lambda^{n-1}+\lambda^{H-1}
=(\lambda^{N-1}-\lambda^{H-1})+\lambda^{H-1}=\lambda^{N-1}
$$

### 재귀식의 유도

$n\ge2$인 수익에서 첫 보상을 떼면 $G_t^{(n)}=\hat{r}_t+\gamma G_{t+1}^{(n-1)}$이고, $n=1$이면 $G_t^{(1)}=\hat{r}_t+\gamma v_{t+1}$이다. $N\ge2$일 때 식 (3)에 대입한다. 가중치 합이 1이므로 $\hat{r}_t$의 계수는 1이고, 나머지는 $m=n-1$로 바꿔 정리한다.

$$
\begin{aligned}
G_t^\lambda-\hat{r}_t
&=\gamma(1-\lambda)v_{t+1}+\gamma(1-\lambda)\sum_{n=2}^{N-1}\lambda^{n-1}G_{t+1}^{(n-1)}
+\gamma\lambda^{N-1}G_{t+1}^{(N-1)}\\
&=\gamma(1-\lambda)v_{t+1}\\
&\quad+\gamma\lambda\Big[(1-\lambda)\sum_{m=1}^{N-2}\lambda^{m-1}G_{t+1}^{(m)}+\lambda^{N-2}G_{t+1}^{(N-1)}\Big]
\end{aligned}
$$

대괄호 안은 남은 길이가 $N-1$인 식 (3), 곧 $G_{t+1}^\lambda$다.

$$
G_t^\lambda=\hat{r}_t+\gamma\big[(1-\lambda)v_{t+1}+\lambda G_{t+1}^\lambda\big],
\qquad G_H^\lambda=v_H
\tag{4}
$$

$N=1$이면 우변은 $\hat{r}_t+\gamma v_H$로 $G_t^{(1)}$과 같다. 모든 $n$-스텝 수익을 따로 만들지 않고 뒤에서 앞으로 한 번 훑으면 모든 시점의 값이 나온다. 에피소드가 이어질 확률 $\hat{c}_t$를 예측하는 모델은 $\gamma$를 $\gamma\hat{c}_t$로 바꾼다.

식 (4)의 양변에서 $v_t$를 빼고 $\gamma\lambda v_{t+1}$을 묶으면 TD 오차 $\delta_t=\hat{r}_t+\gamma v_{t+1}-v_t$로도 쓸 수 있다.

$$
\begin{aligned}
G_t^\lambda-v_t&=\delta_t+\gamma\lambda\big(G_{t+1}^\lambda-v_{t+1}\big) && \text{식 (4)}\\
&=\sum_{k=0}^{N-1}(\gamma\lambda)^k\delta_{t+k} && G_H^\lambda-v_H=0
\end{aligned}
$$

### 세 스텝을 손으로 계산하기

$H=3$, $\gamma=0.9$, $\lambda=0.5$, $\hat{r}=(1,0,2)$, $(v_0,v_1,v_2,v_3)=(3,2,1,4)$로 둔다. 뒤에서부터 식 (4)를 적용한다.

$$
\begin{aligned}
G_3^\lambda&=4\\
G_2^\lambda&=2+0.9(0.5\cdot4+0.5\cdot4)=5.6\\
G_1^\lambda&=0+0.9(0.5\cdot1+0.5\cdot5.6)=2.97\\
G_0^\lambda&=1+0.9(0.5\cdot2+0.5\cdot2.97)=3.2365
\end{aligned}
$$

정의인 식 (3)으로 다시 계산한다. $G_0^{(1)}=1+0.9\cdot2=2.8$, $G_0^{(2)}=1+0+0.81\cdot1=1.81$, $G_0^{(3)}=1+0+0.81\cdot2+0.729\cdot4=5.536$이고 가중치는 $0.5$, $0.25$, $0.25$다. 합은 $1.4+0.4525+1.384=3.2365$로 같다. TD 오차로는 $\delta=(-0.2,-1.1,4.6)$이고 $-0.2-0.45\cdot1.1+0.2025\cdot4.6=0.2365=G_0^\lambda-v_0$이다.

상상 궤적의 행동은 현재 정책이 고른 것이므로 중요도 보정이 필요 없다. 가치함수는 $\tfrac12\sum_{t}(\hat{V}(\mathbf{m}_t)-\operatorname{sg}(G_t^\lambda))^2$을 줄이도록 배운다.

## 가치 기울기가 정책에 닿는 경로

정책의 목표는 $\mathbb{E}[G_0^\lambda]$를 키우는 것이다. 기댓값은 모델과 정책이 만드는 궤적에 대해 취하며, $\hat{V}$와 모델은 정책 매개변수 $\boldsymbol{\theta}$에 의존하지 않는다고 둔다.

### 동역학을 통과하는 역전파

연속 행동을 벡터 $\mathbf{a}_t$로 쓰고, 무작위성을 $\boldsymbol{\theta}$와 무관한 잡음으로 분리한다.

$$
\mathbf{a}_t=\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{m}_t,\boldsymbol{\epsilon}_t),
\qquad
\mathbf{m}_{t+1}=\mathbf{F}(\mathbf{m}_t,\mathbf{a}_t,\boldsymbol{\xi}_t)
$$

$\mathbf{u}_{\boldsymbol{\theta}}$, $\mathbf{F}$, $\hat{r}$, $\hat{V}$가 미분 가능하고 미분이 적분 가능한 함수로 지배되면 미분과 기댓값을 바꿀 수 있어 $\nabla_{\boldsymbol{\theta}}\mathbb{E}[G_0^\lambda]=\mathbb{E}[\nabla_{\boldsymbol{\theta}}G_0^\lambda]$다. 이것이 [재매개변수화 기울기](/posts/math-monte-carlo-gradient/)다.

한 궤적의 기울기는 식 (4)를 미분해서 얻는다. $\mathbf{g}_t=\partial G_t^\lambda/\partial\mathbf{m}_t$로 두면 식 (4)의 대괄호를 $\mathbf{m}_{t+1}$로 미분한 값은 $\mathbf{b}_{t+1}=(1-\lambda)\nabla\hat{V}(\mathbf{m}_{t+1})+\lambda\mathbf{g}_{t+1}$이다. 야코비안을 아래첨자로 $\mathbf{F}_{\mathbf{m}}$, $\mathbf{F}_{\mathbf{a}}$, $\mathbf{U}_{\mathbf{m}}$, $\mathbf{U}_{\boldsymbol{\theta}}$처럼 쓰고 연쇄법칙을 적용한다.

$$
\begin{aligned}
\mathbf{d}_t&=\nabla_{\mathbf{a}}\hat{r}+\gamma\mathbf{F}_{\mathbf{a}}^\top\mathbf{b}_{t+1} && \text{행동}\\
\mathbf{g}_t&=\nabla_{\mathbf{m}}\hat{r}+\gamma\mathbf{F}_{\mathbf{m}}^\top\mathbf{b}_{t+1}+\mathbf{U}_{\mathbf{m}}^\top\mathbf{d}_t && \text{상태}\\
\nabla_{\boldsymbol{\theta}}G_t^\lambda&=\mathbf{U}_{\boldsymbol{\theta}}^\top\mathbf{d}_t+\gamma\lambda\nabla_{\boldsymbol{\theta}}G_{t+1}^\lambda && \text{매개변수}
\end{aligned}
\tag{5}
$$

시작값은 $\mathbf{g}_H=\nabla\hat{V}(\mathbf{m}_H)$, $\nabla_{\boldsymbol{\theta}}G_H^\lambda=\mathbf{0}$이다. 셋째 줄의 $\nabla_{\boldsymbol{\theta}}G_{t+1}^\lambda$는 $\mathbf{m}_{t+1}$을 고정한 미분이다. $\mathbf{a}_t$가 $\mathbf{m}_{t+1}$을 바꾸는 효과는 이미 $\mathbf{d}_t$에 들어 있다. 둘째 줄의 마지막 항은 상태가 바뀌면 정책의 행동도 바뀐다는 효과다.

첫 줄을 둘째 줄에 넣으면 $\mathbf{g}_t$는 $\gamma\lambda(\mathbf{F}_{\mathbf{m}}+\mathbf{F}_{\mathbf{a}}\mathbf{U}_{\mathbf{m}})^\top\mathbf{g}_{t+1}$을 포함한다. 괄호 안 야코비안의 스펙트럼 노름이 $L$ 이하이면 $k$스텝 뒤에서 온 기울기의 크기는 $(\gamma\lambda L)^k$에 비례하는 값으로 눌린다. $\gamma\lambda L<1$이면 먼 미래의 신호가 사라지고, 1보다 크면 이 상계가 지평에 따라 지수적으로 커진다. 야코비안 곱의 크기는 [립시츠 상수](/posts/math-lipschitz/) 글에서 다룬다.

### REINFORCE와의 비교

같은 기울기를 동역학의 미분 없이 구할 수도 있다. 상상 궤적의 밀도는 초기분포, $\pi_{\boldsymbol{\theta}}(a_t\mid\mathbf{m}_t)$, $\hat{P}(\mathbf{m}_{t+1}\mid\mathbf{m}_t,a_t)$의 곱이고, 로그를 $\boldsymbol{\theta}$로 미분하면 정책 인자만 남는다. 정책의 밀도가 양이고 지지집합이 $\boldsymbol{\theta}$에 따라 변하지 않으며 미분과 적분을 바꿀 수 있으면 [정책 경사](/posts/math-policy-gradient/)의 결과로 다음이 성립한다.

$$
\nabla_{\boldsymbol{\theta}}\mathbb{E}[G_0^\lambda]
=\mathbb{E}\Big[(G_0^\lambda-B)\sum_{t=0}^{H-1}\nabla_{\boldsymbol{\theta}}\log\pi_{\boldsymbol{\theta}}(a_t\mid\mathbf{m}_t)\Big]
\tag{6}
$$

$B$는 행동에 의존하지 않는 기준선이다. 구현에서는 보통 시점마다 $\operatorname{sg}(G_t^\lambda-\hat{V}(\mathbf{m}_t))$를 곱하는 어드밴티지 형태로 바꿔 쓴다.

| 항목 | 동역학 역전파 | REINFORCE |
|---|---|---|
| 모델에 요구하는 것 | 상태와 행동에 대한 미분 | 표본 |
| 이산 행동, 이산 잠재변수 | 별도 근사가 필요 | 그대로 사용 |
| 지평이 길 때 | 야코비안 곱이 커지거나 사라짐 | 로그확률 기울기 합의 분산이 커짐 |
| 추정 대상 | 모델 안의 목적함수 기울기 | 같음 |

한 스텝 예로 두 추정량을 비교한다. $H=1$, $m_0=1$, $F=m+a$, $a=\theta m+\sigma\epsilon$, $\hat{r}=-a^2$, $\hat{V}(m)=-m^2$, $\gamma=0.9$, $\theta=-0.5$, $\sigma=0.1$이다. $G=-a^2-0.9(1+a)^2$를 $a=-0.5+0.1\epsilon$에서 전개하면 $G=-0.475+0.01\epsilon-0.019\epsilon^2$이다.

동역학 역전파는 식 (5)로 $d_0=-2a+0.9\cdot(-2m_1)$이고 $m_1=0.5+0.1\epsilon$이다. $U_\theta=m_0=1$이므로 기울기는 $0.1-0.38\epsilon$이다. 평균은 $0.1$, 분산은 $0.38^2=0.1444$다.

REINFORCE의 로그확률 기울기는 $(a-\theta m_0)m_0/\sigma^2=10\epsilon$이다. $\mathbb{E}[\epsilon^2]=1$, $\mathbb{E}[\epsilon^4]=3$, $\mathbb{E}[\epsilon^6]=15$를 쓰고 홀수 차수의 기댓값은 0으로 둔다.

- 기준선이 없으면 추정량은 $-4.75\epsilon+0.1\epsilon^2-0.19\epsilon^3$이다. 평균은 $0.1$, 제곱의 기댓값은 $22.5625+0.03+0.5415+5.415=28.549$, 분산은 $28.539$다.
- 기준선이 $B=\mathbb{E}[G]=-0.494$이면 $0.19\epsilon+0.1\epsilon^2-0.19\epsilon^3$이다. 평균은 $0.1$, 제곱의 기댓값은 $0.0361+0.03+0.5415-0.2166=0.391$, 분산은 $0.381$이다.

세 추정량의 평균은 같고 분산만 다르다. 이 순서는 매끄러운 한 스텝 문제의 결과다. 지평이 길고 야코비안 곱이 커지는 모델에서는 역전파 쪽의 분산도 커진다. 또한 두 방법 모두 모델 안의 기울기를 추정하므로, 모델이 틀린 만큼은 표본을 늘려도 없어지지 않는다.

### 이산 잠재변수와 straight-through의 편향

$\mathbf{z}_t$가 범주형이면 표본을 logit으로 미분할 수 없어 식 (5)의 $\mathbf{F}_{\mathbf{m}}$이 정의되지 않는다. straight-through는 순전파에서 one-hot 표본을, 역전파에서 확률을 쓴다.

$$
\tilde{\mathbf{z}}=\mathbf{z}+\mathbf{p}-\operatorname{sg}(\mathbf{p}),
\qquad
\mathbf{z}\sim\operatorname{Cat}(\mathbf{p}),\quad\mathbf{p}=\operatorname{softmax}(\boldsymbol{\ell})
$$

뒤쪽 계산을 미분 가능한 함수 $L(\mathbf{z})$로 쓰고 정확한 기울기와 비교한다. [소프트맥스](/posts/math-softmax-temperature/)의 야코비안은 $\mathbf{S}=\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$로 대칭이다. $\mathbf{e}_k$를 $k$번째 one-hot 벡터라 하면 $\mathbb{E}[L(\mathbf{z})]=\sum_kp_kL(\mathbf{e}_k)$이므로 다음과 같다.

$$
\begin{aligned}
\nabla_{\boldsymbol{\ell}}\mathbb{E}[L(\mathbf{z})]
&=\mathbf{S}\,\big(L(\mathbf{e}_1),\dots,L(\mathbf{e}_K)\big)^\top && \text{정확한 값}\\
\mathbb{E}[\mathbf{S}\,\nabla L(\mathbf{z})]
&=\mathbf{S}\sum_{k}p_k\nabla L(\mathbf{e}_k) && \text{ST의 평균}
\end{aligned}
$$

정확한 기울기는 꼭짓점에서의 함수값을, straight-through는 꼭짓점에서의 기울기를 쓴다. $L(\mathbf{z})=\mathbf{c}^\top\mathbf{z}+c_0$이면 $\mathbf{S}\mathbf{1}=\mathbf{0}$이라 상수 $c_0$가 사라지고 둘 다 $\mathbf{S}\mathbf{c}$가 된다. $L$이 굽어 있으면 일반적으로 둘은 다르다.

부호까지 달라지는 예가 있다. $x\sim\operatorname{Bernoulli}(p)$, $p=\operatorname{sigmoid}(\ell)$, $L(x)=(x-0.4)^2$로 두면 $dp/d\ell=p(1-p)$다. $p=0.2$에서 계산한다.

$$
\begin{aligned}
\text{정확한 값}&:\;(L(1)-L(0))\,p(1-p)=(0.36-0.16)\cdot0.16=0.032\\
\text{ST의 평균}&:\;(0.2\cdot1.2+0.8\cdot(-0.8))\cdot0.16=-0.064
\end{aligned}
$$

$L(0)<L(1)$이므로 손실을 줄이려면 $p$를 낮춰야 하는데, straight-through는 평균적으로 $p$를 올린다. $p=0.5$에서는 두 값이 $0.05$로 같다. 편향이 있다는 말은 모든 점에서 틀린다는 뜻이 아니라, 평균이 정확한 기울기와 같다는 보장이 없다는 뜻이다.

## 모델 오차가 지평에 따라 쌓이는 상계

### 오차의 정확한 분해

상태와 행동이 유한하고 $0\le\gamma<1$, $0\le r\le R_{\max}$라고 하자. 같은 정책 $\pi$를 모델에서 $k$스텝 굴리고 끝을 유계 함수 $v$로 채운 값을 $W_k$로 쓴다.

$$
W_0=v,\qquad
W_k(s)=\mathbb{E}_{a\sim\pi}\Big[\hat{r}(s,a)+\gamma\sum_{s'}\hat{P}(s'\mid s,a)W_{k-1}(s')\Big]
$$

$V=V^\pi_M$으로 두고 $(PV)(s,a)=\sum_{s'}P(s'\mid s,a)V(s')$로 줄여 쓴다.

$$
\begin{aligned}
V-W_k&=\mathbb{E}_a\big[r-\hat{r}+\gamma PV-\gamma\hat{P}W_{k-1}\big] && \text{벨만 방정식}\\
&=\mathbb{E}_a[e]+\gamma\,\mathbb{E}_a\big[\hat{P}(V-W_{k-1})\big] && \gamma\hat{P}V\text{ 더하고 뺌}
\end{aligned}
$$

여기서 $e$는 한 스텝의 국소 오차다.

$$
e(s,a)=r(s,a)-\hat{r}(s,a)+\gamma\sum_{s'}\big(P(s'\mid s,a)-\hat{P}(s'\mid s,a)\big)V(s')
$$

둘째 항은 모델에서 한 스텝 이동한 뒤의 같은 차이다. $H$번 풀면 등식이 나온다.

$$
V(s_0)-W_H(s_0)=\mathbb{E}_{\hat{M},\pi}\Big[\sum_{k=0}^{H-1}\gamma^ke(s_k,a_k)+\gamma^H\big(V(s_H)-v(s_H)\big)\Big]
\tag{7}
$$

기댓값은 모델이 만든 궤적에 대한 것이다. $v=\hat{V}$로 두면 λ-수익의 기댓값은 $W_1,\dots,W_H$를 식 (3)의 가중치로 평균한 값이므로, 그 오차도 식 (7)의 가중 평균이다.

### 시뮬레이션 보조정리

$\max_{s,a}\vert r-\hat{r}\vert\le\varepsilon_r$, $\max_{s,a}\tfrac12\sum_{s'}\vert P-\hat{P}\vert\le\varepsilon_P$, $\max_s\vert V-v\vert\le\varepsilon_v$라고 하자. $\sum_{s'}(P-\hat{P})=0$이므로 $V$에서 상수를 빼도 $e$는 같다. 상수를 $V$의 최댓값과 최솟값의 중간으로 고르면 남은 크기는 범위의 절반이고, 범위는 $R_{\max}/(1-\gamma)$ 이하다.

$$
\Big\vert\sum_{s'}(P-\hat{P})V\Big\vert
\le2\varepsilon_P\cdot\frac{R_{\max}}{2(1-\gamma)}
=\frac{\varepsilon_PR_{\max}}{1-\gamma}
$$

따라서 $\vert e\vert\le c$이고 $c=\varepsilon_r+\gamma\varepsilon_PR_{\max}/(1-\gamma)$다. 식 (7)에 넣고 등비급수를 더한다.

$$
\vert V(s_0)-W_H(s_0)\vert\le\frac{1-\gamma^H}{1-\gamma}\,c+\gamma^H\varepsilon_v
\tag{8}
$$

$H\to\infty$이면 $\varepsilon_r/(1-\gamma)+\gamma\varepsilon_PR_{\max}/(1-\gamma)^2$가 된다. 이것이 시뮬레이션 보조정리다. $\gamma=0.9$, $\varepsilon_r=0$, $\varepsilon_P=0.01$, $R_{\max}=1$이면 $c=0.09$이고, 모델 오차 항은 $H=5$에서 $0.3686$, $H=15$에서 $0.7147$, 극한에서 $0.9$다.

할인이 없는 $H$스텝 합에서는 더 빨리 쌓인다. 식 (7)의 $V$ 자리에 남은 $H-k-1$스텝의 가치가 들어가고 그 범위는 $(H-k-1)R_{\max}$ 이하이므로, 전이 오차의 합은 $\varepsilon_PR_{\max}H(H-1)/2$ 이하다. 이 제곱 증가는 실제로 나타난다. 실제 환경은 보상 1인 상태에 계속 머물고, 모델은 매 스텝 확률 $0.01$로 보상 0인 흡수 상태에 빠진다고 하자. $H=10$에서 두 합의 차이는 $\sum_{k=0}^{9}(1-0.99^k)=0.4382$이고 상계는 $0.45$다.

### 짧은 롤아웃을 쓰는 이유

식 (8)은 $c/(1-\gamma)+\gamma^H(\varepsilon_v-c/(1-\gamma))$로 다시 쓸 수 있어 $H$에 대해 단조롭다. 오차 $c$가 깊이와 무관하다면 끝까지 굴리거나 아예 굴리지 않는 쪽이 상계를 가장 작게 한다. 중간 길이가 유리해지는 것은 깊어질수록 모델이 나빠질 때다. 상상 상태는 학습 데이터에서 출발해 점점 멀어지므로 깊이 $k$의 오차 $c_k=\mathbb{E}_{\hat{M},\pi}\vert e(s_k,a_k)\vert$는 커지기 쉽다. 식 (7)에서 상계는 $B_H=\sum_{k<H}\gamma^kc_k+\gamma^H\varepsilon_v$이고, 한 스텝 늘릴 때의 변화는 다음과 같다.

$$
B_{H+1}-B_H=\gamma^Hc_H+\gamma^{H+1}\varepsilon_v-\gamma^H\varepsilon_v
=\gamma^H\big(c_H-(1-\gamma)\varepsilon_v\big)
$$

$c_H<(1-\gamma)\varepsilon_v$인 동안만 늘리는 것이 이득이다. $\gamma=0.9$, $\varepsilon_v=0.5$, $c_k=0.01\cdot2^k$이면 기준값은 $0.05$이고 $c_0,c_1,c_2=0.01,0.02,0.04$까지만 이보다 작다.

| $H$ | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| $B_H$ | 0.5000 | 0.4600 | 0.4330 | 0.4249 | 0.4468 |

$H=3$에서 상계가 가장 작다. 이 길이는 상계의 최솟점이지 실제 오차의 최솟점은 아니다. 그래도 선택의 방향은 알려 준다. 가치함수가 부정확하면 길게, 모델이 데이터 밖에서 빨리 나빠지면 짧게 굴린다. MBPO는 실제 데이터의 상태에서 가지를 치듯 짧은 롤아웃을 시작한다. 시작점이 데이터 분포 안에 있으면 얕은 깊이의 $c_k$가 작게 유지된다.

### 플래너가 오차를 찾아내는 문제

식 (8)은 모든 $(s,a)$에서 오차가 작다고 가정했다. 학습으로 얻는 것은 데이터 분포에서의 평균 오차가 작다는 사실뿐이다. 최적화는 이 차이를 파고든다.

계획 $i$의 실제 수익을 $J_i$, 모델의 예측을 $\hat{J}_i=J_i+\zeta_i$, $\mathbb{E}[\zeta_i]=0$이라 하고, 유한한 후보 가운데 예측이 가장 큰 $\hat{\imath}$를 고른다. 모든 $j$에서 $\max_i\hat{J}_i\ge\hat{J}_j$이므로 기댓값을 취하면 $\mathbb{E}[\max_i\hat{J}_i]\ge J_j$이고, 가장 큰 $J_j$를 고르면 다음이 나온다.

$$
\mathbb{E}[\hat{J}_{\hat{\imath}}-J_{\hat{\imath}}]
\ge\max_jJ_j-\mathbb{E}[J_{\hat{\imath}}]\ge0
$$

예측 하나하나는 편향이 없어도 고른 계획의 예측은 평균적으로 낙관적이거나 같다. 실제 수익이 모두 0인 계획 두 개에 독립인 $\mathcal{N}(0,1)$ 오차가 붙으면, $\max(X,Y)=(X+Y+\vert X-Y\vert)/2$와 $X-Y\sim\mathcal{N}(0,2)$에서 고른 계획의 예측은 평균 $1/\sqrt{\pi}\approx0.564$다. 실제 수익은 0이다.

반면 탐색 범위 전체에서 $\vert\hat{J}_i-J_i\vert\le\varepsilon$이면 손해가 제한된다. 최적 계획을 $i^\ast$라 하고 두 예측을 더하고 빼면 다음과 같다.

$$
J_{i^\ast}-J_{\hat{\imath}}
=(J_{i^\ast}-\hat{J}_{i^\ast})+(\hat{J}_{i^\ast}-\hat{J}_{\hat{\imath}})+(\hat{J}_{\hat{\imath}}-J_{\hat{\imath}})
\le\varepsilon+0+\varepsilon
$$

상상 속에서 정책을 배울 때도 같은 압력이 있다. 식 (7)에서 $W_H$를 키우는 정책은 실제 가치가 큰 곳뿐 아니라 $e<0$인 곳, 곧 모델이 낙관적으로 틀린 곳으로도 끌린다. 바뀐 정책으로 환경 데이터를 다시 모아 모델을 고치는 반복과 짧은 지평이 이 효과를 줄인다.

## 재귀식과 기울기를 수치로 대조하기

아래 코드는 1차원 선형 모델에서 λ-수익 재귀를 정의식과, 식 (5)의 역전파를 유한차분 및 REINFORCE와 비교한다. 마지막 두 줄은 베르누이 예의 straight-through 평균과 정확한 값이다.

```python
import numpy as np

rng = np.random.default_rng(0)
gamma, lam, H, N = 0.9, 0.8, 5, 200_000
A, B, sigma, theta = 0.9, 0.5, 0.3, -0.4
V = lambda m: -m**2

def rollout(th, eps, xi):                 # 상상 궤적과 보상
    m, a, r = [np.ones(N)], [], []
    for t in range(H):
        a.append(th * m[t] + sigma * eps[t])
        r.append(-m[t]**2 - 0.1 * a[t]**2)
        m.append(A * m[t] + B * a[t] + 0.1 * xi[t])
    return m, a, r

def recursion(m, r):                      # 식 (4)
    G = V(m[H])
    for t in reversed(range(H)):
        G = r[t] + gamma * ((1 - lam) * V(m[t + 1]) + lam * G)
    return G

def mixture(m, r):                        # 식 (3)
    G = 0.0
    for n in range(1, H + 1):
        w = lam**(n - 1) * (1.0 if n == H else 1 - lam)
        rewards = sum(gamma**k * r[k] for k in range(n))
        G = G + w * (rewards + gamma**n * V(m[n]))
    return G

eps, xi = rng.normal(size=(2, H, N))
m, a, r = rollout(theta, eps, xi)
G = recursion(m, r)
g, path = -2 * m[H], 0.0                  # 식 (5)
for t in reversed(range(H)):
    b = (1 - lam) * (-2 * m[t + 1]) + lam * g
    d = -0.2 * a[t] + gamma * B * b
    path = m[t] * d + gamma * lam * path
    g = -2 * m[t] + gamma * A * b + theta * d
h = 1e-4
up, down = (recursion(*rollout(theta + s, eps, xi)[::2]) for s in (h, -h))
score = sum(eps[t] * m[t] for t in range(H)) / sigma
rf = (G - G.mean()) * score               # 식 (6)
x = rng.random(N) < 0.2                   # 베르누이 잠재변수
print(f"lambda-return max gap : {np.abs(G - mixture(m, r)).max():.2e}")
print(f"backprop gradient     : {path.mean():.5f}")
print(f"finite difference     : {np.mean(up - down) / (2 * h):.5f}")
print(f"REINFORCE gradient    : {rf.mean():.5f} +/- {rf.std() / N**0.5:.5f}")
print(f"straight-through mean : {0.16 * np.mean(2 * (x - 0.4)):.5f}")
print(f"exact discrete grad   : {0.16 * (0.36 - 0.16):.5f}")
```

```text
lambda-return max gap : 1.78e-15
backprop gradient     : -1.43257
finite difference     : -1.43257
REINFORCE gradient    : -1.42831 +/- 0.00670
straight-through mean : -0.06431
exact discrete grad   : 0.03200
```

재귀와 정의식은 부동소수점 오차 안에서 같다. 역전파와 유한차분은 같은 잡음을 쓰므로 차분 오차 안에서 일치하고, REINFORCE는 표본 오차 안에서 같은 기울기를 추정한다. straight-through의 평균은 표본을 늘려도 정확한 값으로 가지 않는다.

## 리뷰의 식과 맞춰 볼 때

### 결과가 달라지는 지점

- **부트스트랩의 시점**: $\hat{r}_t$ 뒤에 오는 가치는 $v_{t+1}$이다. 손 계산 예에서 $v_t$를 쓰면 $G_0^\lambda$가 $3.2365$ 대신 $3.6156$이 된다. DreamerV3 리뷰의 λ-수익 식은 논문 표기대로 $v_t$로 적혀 있어 구현할 때 인덱스를 확인해야 한다.
- **지평 끝의 보상**: $G_H^\lambda=v_H$다. $v_H$가 이미 시점 $H$ 이후의 보상을 추정하므로 $\hat{r}_H$를 더하면 같은 보상을 두 번 센다.
- **$\operatorname{sg}$의 위치**: 가치 손실의 목표와 REINFORCE의 가중치에는 $\operatorname{sg}$를 건다. 동역학 역전파에서 $G_t^\lambda$에 $\operatorname{sg}$를 걸면 정책 기울기가 0이 된다.
- **KL balancing의 방향**: 사전분포를 가르치는 항은 $D_{\mathrm{KL}}(\operatorname{sg}(q)\,\Vert\,p)$이고 여기에 큰 가중치를 준다. 두 항의 가중치를 바꾸면 사후분포가 더 빨리 사전분포 쪽으로 끌려간다. DreamerV2 논문은 $\kappa$를 $\alpha$로 적는다.
- **전이 오차의 정의**: 식 (8)의 $\varepsilon_P$에는 $\tfrac12$이 들어 있다. $\sum_{s'}\vert P-\hat{P}\vert$로 재면 전이 오차 항의 계수가 절반이 된다.
- **식 (7)의 짝**: 궤적은 모델에서, 가치는 실제 환경에서 가져온다. 둘을 서로 바꾸면 또 다른 등식이 되지만, 실제 궤적에 실제 가치를 짝지으면 성립하지 않는다.

### 식이 쓰이는 자리

- [PlaNet 리뷰](/posts/latent-dynamics-for-planning-from-pixels/): 식 (4)의 RSSM 정의와 그 아래 목적함수가 이 글의 식 (2)이고, latent overshooting은 전이 KL을 여러 스텝 예측으로 넓힌다.
- [Dreamer 리뷰](/posts/dream-to-control-learning-behaviors-by-latent-im/): 식 (5)와 (6)의 정의에서 λ-수익 재귀를 얻고, 식 (3)의 재매개변수화된 행동으로 기울기를 보상과 가치에서 상태, 행동, 정책 순서로 흘린다.
- [DreamerV2 리뷰](/posts/mastering-atari-with-discrete-world-models/): 식 (4)의 λ-target으로 critic을 학습하고, 범주형 잠재변수의 표본에 straight-through 기울기를 쓴다.
- [DreamerV3 리뷰](/posts/mastering-diverse-control-tasks-through-world-mo/): 크리틱 손실의 목표 $R_t^\lambda$에 지속 여부 $c_t$를 곱한 λ-수익을 쓰고, 이산 표현의 기울기를 straight-through로 통과시킨다.
- [IRIS 리뷰](/posts/transformers-are-sample-efficient-world-models/): 식 (4)의 λ-return에서 $1-\hat{d}_t$가 이 글의 $\hat{c}_t$ 역할을 하고, 식 (6)의 정책 손실은 가치를 기준선으로 둔 REINFORCE다.
- [TD-MPC2 리뷰](/posts/td-mpc2-scalable-robust-world-models-for-continu/): 관측을 복원하지 않고 식 (3)의 결합 임베딩 예측에서 목표 쪽 인코더에 $\operatorname{sg}$를 건다. 이 식의 $\lambda^t$는 먼 시점의 손실을 줄이는 가중치이며 λ-수익의 $\lambda$가 아니다.

## 참고문헌

- Danijar Hafner, Timothy Lillicrap, Ian Fischer 외, *Learning Latent Dynamics for Planning from Pixels*, arXiv 2018. <https://arxiv.org/abs/1811.04551>
- Danijar Hafner, Timothy Lillicrap, Jimmy Ba 외, *Dream to Control: Learning Behaviors by Latent Imagination*, arXiv 2019. <https://arxiv.org/abs/1912.01603>
- Danijar Hafner, Timothy Lillicrap, Mohammad Norouzi 외, *Mastering Atari with Discrete World Models*, arXiv 2020. <https://arxiv.org/abs/2010.02193>
- Danijar Hafner, Jurgis Pasukonis, Jimmy Ba 외, *Mastering Diverse Domains through World Models*, arXiv 2023. <https://arxiv.org/abs/2301.04104>
- Michael Janner, Justin Fu, Marvin Zhang 외, *When to Trust Your Model: Model-Based Policy Optimization*, arXiv 2019. <https://arxiv.org/abs/1906.08253>
