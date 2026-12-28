---
title: "함수 근사와 DQN: 부트스트랩이 발산하는 조건"
date: 2026-12-28 06:04:00 +0900
categories:
  - AI
  - Math
tags: [math, reinforcement-learning, dqn, function-approximation, td-learning]
description: "선형 TD(0)가 온폴리시에서 수렴하는 이유와 w→2w 예에서 발산하는 조건을 손으로 계산하고, DQN의 리플레이와 타깃 네트워크가 바꾸는 것을 구분한다."
permalink: /posts/math-rl-dqn/
math: true
---

[FlashSAC](/posts/flashsac-fast-and-stable-off-policy-reinforcemen/) 리뷰의 식 (1)은 가치를 추정하는 네트워크(critic) $Q_{\boldsymbol{\theta}}$를 다음 손실로 학습한다. $\mathcal{D}$는 과거에 모은 전이 $(s,a,r,s')$를 쌓아 둔 리플레이 버퍼다.

$$
\mathcal{L}_Q=\mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}
\left[\left(Q_{\boldsymbol{\theta}}(s,a)
-\left(r+\gamma Q_{\boldsymbol{\theta}}(s',a')\right)\right)^2\right]
$$

평범한 회귀처럼 보이지만 맞혀야 할 목표 안에 $Q_{\boldsymbol{\theta}}$ 자신이 들어 있다. 매개변수를 한 번 고치면 목표도 함께 움직인다. 그래서 같은 리뷰의 타깃은 $\tau=0.01$로 천천히 따라오는 복사본 네트워크로 계산한다. 이 글은 목표가 움직이는 회귀가 언제 수렴하고 언제 발산하는지를 상태 두 개짜리 예로 계산하고, DQN의 장치들이 그중 무엇을 바꾸는지 확인한다. 상태마다 값을 따로 저장하는 표 방식의 Q-learning은 [탐험과 이용, SARSA와 Q-learning](/posts/math-rl-q-learning/)에서 다뤘다.

## 표를 대신하는 함수와 준기울기

### 한 칸을 고치면 다른 칸도 움직인다

길이가 1000칸인 복도를 생각한다. 표를 쓰면 숫자 1000개를 저장하고, 500번 칸의 값을 고쳐도 501번 칸은 그대로다. 표 대신 두 숫자만 쓰는 함수를 둘 수 있다.

$$
\hat{V}_{\boldsymbol{\theta}}(s)=\theta_1+\theta_2\,\frac{s}{1000}
=\mathbf{x}(s)^\top\boldsymbol{\theta},
\qquad
\mathbf{x}(s)=\begin{pmatrix}1\\ s/1000\end{pmatrix}
$$

$\boldsymbol{\theta}=(0,0)$에서 시작해 500번 칸의 목표가 1이고 학습률이 $\eta=0.1$이라고 하자. 뒤에서 유도할 최소제곱 갱신은 오차 1에 $\eta\,\mathbf{x}(500)=(0.1,0.05)$를 곱해 더한다. 갱신 뒤의 값은 다음과 같다.

| 칸 | 계산 | 갱신 뒤의 값 |
|---|---|---:|
| 500 | $0.1+0.05\times0.5$ | 0.125 |
| 501 | $0.1+0.05\times0.501$ | 0.12505 |
| 1000 | $0.1+0.05\times1$ | 0.15 |

들른 적 없는 1000번 칸이 가장 많이 변했다. 이렇게 상태마다 숫자를 두지 않고 매개변수 $\boldsymbol{\theta}$를 공유하는 함수로 가치를 나타내는 것을 **함수 근사**(function approximation)라 한다. $\mathbf{x}(s)$는 상태의 **특징**(feature)이고, 위처럼 $\boldsymbol{\theta}$에 대해 일차식이면 선형 근사다. 신경망은 비선형 근사다.

함수 근사는 선택이 아니라 필요인 경우가 많다. DQN의 입력은 256단계 회색조 $84\times84$ 화면 4장이다. 가능한 입력은 $256^{84\times84\times4}$가지로 약 $10^{67970}$이다. 표를 만들 수도 없고, 같은 입력을 두 번 볼 일도 거의 없다. 비슷한 상태에서 배운 것을 옮겨 쓰는 일반화가 필요하다. 한편 고치지 않은 상태의 값이 따라 움직이는 이 성질이 뒤에서 발산의 재료가 된다.

### 참값을 안다면 최소제곱이다

정책 $\pi$를 고정하고 그 가치 $V^\pi$를 맞히는 문제부터 본다. 상태가 여러 개인데 매개변수가 적으면 모든 상태를 정확히 맞힐 수 없으므로 어느 상태를 더 중시할지 정해야 한다. $s_2$를 $s_1$보다 두 배 자주 들른다면 $s_2$의 오차에 두 배의 가중치를 주는 식이다. 가중치를 확률분포 $\mu(s)$로 쓰면 가치 오차는 다음과 같다.

$$
J(\boldsymbol{\theta})=\frac12\sum_s\mu(s)
\left(V^\pi(s)-\hat{V}_{\boldsymbol{\theta}}(s)\right)^2
$$

상태가 유한하고 $\hat{V}_{\boldsymbol{\theta}}(s)$가 $\boldsymbol{\theta}$로 미분 가능하다고 하자. $V^\pi(s)$는 $\boldsymbol{\theta}$와 무관하므로 연쇄법칙에서 안쪽 미분은 $-\nabla\hat{V}_{\boldsymbol{\theta}}(s)$만 남는다.

$$
\nabla J(\boldsymbol{\theta})=-\sum_s\mu(s)
\left(V^\pi(s)-\hat{V}_{\boldsymbol{\theta}}(s)\right)
\nabla\hat{V}_{\boldsymbol{\theta}}(s)
$$

$s_t\sim\mu$를 하나 뽑아 이 합을 대신하면 확률적 경사하강이 된다.

$$
\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}
+\eta\left(V^\pi(s_t)-\hat{V}_{\boldsymbol{\theta}}(s_t)\right)
\nabla\hat{V}_{\boldsymbol{\theta}}(s_t)
$$

$V^\pi(s_t)$는 모르는 값이므로 목표 $U_t$로 바꿔야 한다. 실제로 끝까지 진행해 얻은 수익 $G_t$는 $\mathbb{E}[G_t\mid s_t=s]=V^\pi(s)$이고 $\boldsymbol{\theta}$와 무관하다. 따라서 $U_t=G_t$를 넣으면 갱신의 기댓값이 $-\eta\nabla J$와 같다. 기울기의 불편추정이므로, 수익의 분산이 유한하면 [SGD의 수렴 분석](/posts/math-adam-convergence/)이 다루는 상황에 들어간다.

### 목표를 상수로 취급하는 준기울기

보상이 1이고 다음 상태의 추정값이 4, $\gamma=0.9$이면 현재 상태의 목표를 $1+0.9\times4=4.6$으로 잡을 수 있다. 이렇게 추정값으로 다른 추정값의 목표를 만드는 것을 **부트스트랩**(bootstrapping)이라 한다. [TD(0)](/posts/math-rl-monte-carlo-td/)의 목표가 이것이다.

$$
U_t=r_t+\gamma\hat{V}_{\boldsymbol{\theta}}(s_{t+1}),
\qquad
\delta_t=U_t-\hat{V}_{\boldsymbol{\theta}}(s_t)
$$

이번에는 $U_t$가 $\boldsymbol{\theta}$에 의존한다. $\frac12\delta_t^2$를 제대로 미분하면 항이 두 개 나온다.

$$
\nabla\,\tfrac12\delta_t^2
=\delta_t\left(\gamma\nabla\hat{V}_{\boldsymbol{\theta}}(s_{t+1})
-\nabla\hat{V}_{\boldsymbol{\theta}}(s_t)\right)
$$

TD(0)는 이 가운데 목표 쪽 항을 버리고 다음처럼 갱신한다.

$$
\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}
+\eta\,\delta_t\nabla\hat{V}_{\boldsymbol{\theta}}(s_t)
$$

목표를 상수로 놓고 미분한 이 방향을 **준기울기**(semi-gradient)라 한다. 버린 항은 사소하지 않다. 특징이 하나이고 $\hat{V}(s_1)=w$, $\hat{V}(s_2)=2w$, 보상 0, $\gamma=0.9$, $w=1$인 전이 $s_1\to s_2$를 보자. $\delta=0.9\times2-1=0.8$이다.

- 준기울기 방향은 $\delta\cdot1=+0.8$이다. $w$를 키운다.
- $\frac12\delta^2$의 경사하강 방향은 $-\delta(0.9\times2-1)=-0.64$다. $w$를 줄인다.

두 방향의 부호가 반대다. 준기울기는 TD 오차 제곱을 줄이는 방향이라는 보장이 없으므로, 수렴을 말하려면 경사하강과 다른 논증이 필요하다.

## 온폴리시 선형 TD(0)의 고정점과 수렴

### 오래 굴린 연쇄의 방문 비율

계속 쓸 예를 정한다. $s_1$에서는 $s_2$로만 가고, $s_2$에서는 절반의 확률로 $s_1$, 절반의 확률로 $s_2$로 간다. $s_2$를 떠날 때 보상 1, $s_1$을 떠날 때 보상 0을 받는다.

$$
\mathbf{P}=\begin{pmatrix}0&1\\ 0.5&0.5\end{pmatrix},\qquad
\mathbf{r}=\begin{pmatrix}0\\1\end{pmatrix},\qquad
\mathbf{X}=\begin{pmatrix}1\\2\end{pmatrix}
$$

오래 굴리면 방문 비율이 더 변하지 않는 값에 이른다. $s_1$로 들어오는 길은 $s_2$에서 절반뿐이므로 $\mu(s_1)=0.5\,\mu(s_2)$이고, 합이 1이므로 $\mu=(1/3,\,2/3)$이다. 이렇게 한 스텝 뒤에도 그대로인 분포를 **정상분포**(stationary distribution)라 한다.

$$
\sum_s\mu(s)P(s'\mid s)=\mu(s')\qquad\text{모든 }s'
\tag{1}
$$

일반적인 설정은 다음과 같다. 상태는 $n$개로 유한하고, 정책 $\pi$를 따르는 연쇄는 모든 상태를 오갈 수 있으며 주기가 없다. 그러면 정상분포가 하나뿐이고 모든 $\mu(s)>0$이다. $\mathbf{X}\in\mathbb{R}^{n\times d}$의 행은 $\mathbf{x}(s)^\top$이고 열들은 일차독립이다. $\mathbf{D}=\operatorname{diag}(\mu)$이고, $\mathbf{r}$의 성분은 $\mathbb{E}[r_t\mid s_t=s]$다. 보상은 모든 $s$에서 $\mathbb{E}[r_t^2\mid s_t=s]<\infty$라고 가정한다. 그러면 평균과 분산이 모두 유한하다. 할인율은 $0\le\gamma<1$이다. 평가하려는 정책을 그대로 따라 모은 데이터로 배우는 것이 **온폴리시**(on-policy)이고, 이때 상태는 오래 지나면 $\mu$의 비율로 나타난다.

### 평균 갱신은 일차식이다

선형 근사에서는 $\nabla\hat{V}_{\boldsymbol{\theta}}(s)=\mathbf{x}(s)$다. $s_t\sim\mu$일 때 갱신의 기댓값을 구한다.

$$
\begin{aligned}
\mathbb{E}[\delta_t\mathbf{x}(s_t)]
&=\sum_s\mu(s)\mathbf{x}(s)\Big(r(s)
+\gamma\sum_{s'}P(s'\mid s)\mathbf{x}(s')^\top\boldsymbol{\theta}
-\mathbf{x}(s)^\top\boldsymbol{\theta}\Big)\\
&=\mathbf{X}^\top\mathbf{D}\left(\mathbf{r}
+\gamma\mathbf{P}\mathbf{X}\boldsymbol{\theta}
-\mathbf{X}\boldsymbol{\theta}\right)
\qquad\text{(행렬로 묶음)}\\
&=\mathbf{b}-\mathbf{A}\boldsymbol{\theta}
\end{aligned}
$$

$$
\mathbf{A}=\mathbf{X}^\top\mathbf{D}(\mathbf{I}-\gamma\mathbf{P})\mathbf{X},
\qquad
\mathbf{b}=\mathbf{X}^\top\mathbf{D}\mathbf{r}
\tag{2}
$$

두 상태 예에서 $\gamma=0.9$로 계산한다. 다음 상태의 평균 특징은 $\mathbf{P}\mathbf{X}=(2,\,1.5)^\top$이다.

$$
\begin{aligned}
s_1\text{의 몫}&:\ \tfrac13\cdot1\cdot(1-0.9\times2)=-0.2667\\
s_2\text{의 몫}&:\ \tfrac23\cdot2\cdot(2-0.9\times1.5)=0.8667\\
A&=-0.2667+0.8667=0.6\\
b&=\tfrac13\cdot1\cdot0+\tfrac23\cdot2\cdot1=1.3333
\end{aligned}
$$

평균 갱신은 $w\leftarrow w+\eta(1.3333-0.6w)$이고, 멈추는 점은 $w^\ast=1.3333/0.6=2.2222$다. $s_1$의 몫은 음수라 $w$를 키우는 쪽으로 밀지만, $s_2$의 몫이 더 커서 전체는 양수다.

식 (2)에서 준기울기의 성격도 드러난다. $\mathbf{b}-\mathbf{A}\boldsymbol{\theta}$가 두 번 연속 미분 가능한 어떤 함수 $F$의 $-\nabla F$라면 $\mathbf{A}=\nabla^2F$이므로 대칭이어야 한다. 그런데 $s_1\to s_2\to s_3\to s_1$로만 도는 세 상태 연쇄에 표($\mathbf{X}=\mathbf{I}$)를 쓰면 $\mathbf{A}=\frac13(\mathbf{I}-0.9\,\mathbf{P})$이고 $A_{12}=-0.3$, $A_{21}=0$이다. 대칭이 아니므로 이 갱신은 어떤 손실의 경사하강도 아니다.

### 정상분포 노름에서 전이는 늘어나지 않는다

벡터의 크기를 방문 비율로 재는 노름을 쓴다.

$$
\lVert\mathbf{v}\rVert_{\mathbf{D}}^2
=\sum_s\mu(s)v(s)^2=\mathbf{v}^\top\mathbf{D}\mathbf{v}
$$

이 노름에서 $\mathbf{P}$를 곱해도 크기가 커지지 않는다.

$$
\begin{aligned}
\lVert\mathbf{P}\mathbf{v}\rVert_{\mathbf{D}}^2
&=\sum_s\mu(s)\Big(\sum_{s'}P(s'\mid s)v(s')\Big)^2\\
&\le\sum_s\mu(s)\sum_{s'}P(s'\mid s)v(s')^2
\qquad\text{(옌센)}\\
&=\sum_{s'}\Big(\sum_s\mu(s)P(s'\mid s)\Big)v(s')^2
\qquad\text{(합 순서 교환)}\\
&=\sum_{s'}\mu(s')v(s')^2=\lVert\mathbf{v}\rVert_{\mathbf{D}}^2
\qquad\text{(식 (1))}
\end{aligned}
\tag{3}
$$

둘째 줄은 제곱이 볼록하다는 [옌센 부등식](/posts/math-kl-divergence/)이고, 마지막 줄에서 $\mu$가 정상분포라는 사실을 썼다. $\mathbf{v}=(1,2)$로 확인하면 $\lVert\mathbf{v}\rVert_{\mathbf{D}}^2=\frac13+\frac83=3$, $\lVert\mathbf{P}\mathbf{v}\rVert_{\mathbf{D}}^2=\frac13\cdot4+\frac23\cdot2.25=2.8333$이다.

### 사영을 붙여도 축약이다

벨만 연산자 $\mathcal{T}\mathbf{v}=\mathbf{r}+\gamma\mathbf{P}\mathbf{v}$를 적용한 결과는 $\mathbf{X}\boldsymbol{\theta}$ 꼴이 아닐 수 있다. 앞의 예에서 표현할 수 있는 벡터는 $(w,2w)$뿐이다. 그래서 $\mathbf{D}$ 노름으로 가장 가까운 표현 가능한 벡터로 옮긴다. 이것이 **사영** $\boldsymbol{\Pi}$다. $\lVert\mathbf{v}-\mathbf{X}\boldsymbol{\theta}\rVert_{\mathbf{D}}^2$를 $\boldsymbol{\theta}$로 미분해 0으로 놓으면 다음을 얻는다.

$$
\begin{aligned}
\mathbf{X}^\top\mathbf{D}(\mathbf{v}-\mathbf{X}\boldsymbol{\theta})&=\mathbf{0}
\qquad\text{(정규방정식)}\\
\boldsymbol{\Pi}\mathbf{v}
&=\mathbf{X}(\mathbf{X}^\top\mathbf{D}\mathbf{X})^{-1}
\mathbf{X}^\top\mathbf{D}\mathbf{v}
\end{aligned}
\tag{4}
$$

$\mathbf{X}$의 열이 일차독립이고 $\mu(s)>0$이므로 역행렬이 있다. 정규방정식은 나머지 $\mathbf{v}-\boldsymbol{\Pi}\mathbf{v}$가 $\mathbf{X}$의 열공간과 $\mathbf{D}$ 내적으로 직교한다는 뜻이다. 따라서 피타고라스 정리가 성립하고 사영도 크기를 키우지 않는다.

$$
\lVert\mathbf{v}\rVert_{\mathbf{D}}^2
=\lVert\boldsymbol{\Pi}\mathbf{v}\rVert_{\mathbf{D}}^2
+\lVert\mathbf{v}-\boldsymbol{\Pi}\mathbf{v}\rVert_{\mathbf{D}}^2
\ge\lVert\boldsymbol{\Pi}\mathbf{v}\rVert_{\mathbf{D}}^2
$$

두 성질을 이어 붙인다.

$$
\begin{aligned}
\lVert\boldsymbol{\Pi}\mathcal{T}\mathbf{u}
-\boldsymbol{\Pi}\mathcal{T}\mathbf{v}\rVert_{\mathbf{D}}
&=\gamma\lVert\boldsymbol{\Pi}\mathbf{P}(\mathbf{u}-\mathbf{v})
\rVert_{\mathbf{D}}
\qquad\text{(}\mathbf{r}\text{ 소거)}\\
&\le\gamma\lVert\mathbf{P}(\mathbf{u}-\mathbf{v})\rVert_{\mathbf{D}}
\qquad\text{(사영)}\\
&\le\gamma\lVert\mathbf{u}-\mathbf{v}\rVert_{\mathbf{D}}
\qquad\text{(식 (3))}
\end{aligned}
$$

$\gamma<1$이므로 $\boldsymbol{\Pi}\mathcal{T}$는 축약이고 고정점이 하나뿐이다. 고정점 $\mathbf{X}\boldsymbol{\theta}=\boldsymbol{\Pi}\mathcal{T}\mathbf{X}\boldsymbol{\theta}$는 정규방정식에 $\mathbf{v}=\mathcal{T}\mathbf{X}\boldsymbol{\theta}$를 넣은 $\mathbf{X}^\top\mathbf{D}(\mathbf{r}+\gamma\mathbf{P}\mathbf{X}\boldsymbol{\theta}-\mathbf{X}\boldsymbol{\theta})=\mathbf{0}$과 같고, 이것은 $\mathbf{A}\boldsymbol{\theta}=\mathbf{b}$다. TD(0)의 평균 갱신이 멈추는 점이 사영된 벨만 방정식의 해라는 뜻이다. 이 해를 $\boldsymbol{\theta}^\ast$로 쓴다.

### 평균 갱신이 고정점으로 가는 이유

고정점이 있어도 갱신이 그쪽으로 간다는 것은 따로 보여야 한다. $\boldsymbol{\theta}\neq\mathbf{0}$이고 $\mathbf{v}=\mathbf{X}\boldsymbol{\theta}$라 하자.

$$
\begin{aligned}
\boldsymbol{\theta}^\top\mathbf{A}\boldsymbol{\theta}
&=\mathbf{v}^\top\mathbf{D}\mathbf{v}
-\gamma\,\mathbf{v}^\top\mathbf{D}\mathbf{P}\mathbf{v}\\
&\ge\lVert\mathbf{v}\rVert_{\mathbf{D}}^2
-\gamma\lVert\mathbf{v}\rVert_{\mathbf{D}}
\lVert\mathbf{P}\mathbf{v}\rVert_{\mathbf{D}}
\qquad\text{(코시–슈바르츠)}\\
&\ge(1-\gamma)\lVert\mathbf{v}\rVert_{\mathbf{D}}^2>0
\qquad\text{(식 (3))}
\end{aligned}
\tag{5}
$$

$\mathbf{X}^\top\mathbf{D}\mathbf{X}$의 최소 고윳값을 $\lambda_{\min}>0$이라 하면 $\lVert\mathbf{v}\rVert_{\mathbf{D}}^2\ge\lambda_{\min}\lVert\boldsymbol{\theta}\rVert^2$이다. $m=(1-\gamma)\lambda_{\min}$, $L=\lVert\mathbf{A}\rVert_2$로 놓는다. 오차 $\mathbf{e}_k=\boldsymbol{\theta}_k-\boldsymbol{\theta}^\ast$는 $\mathbf{b}=\mathbf{A}\boldsymbol{\theta}^\ast$를 쓰면 $\mathbf{e}_{k+1}=(\mathbf{I}-\eta\mathbf{A})\mathbf{e}_k$를 따른다.

$$
\begin{aligned}
\lVert\mathbf{e}_{k+1}\rVert^2
&=\lVert\mathbf{e}_k\rVert^2
-2\eta\,\mathbf{e}_k^\top\mathbf{A}\mathbf{e}_k
+\eta^2\lVert\mathbf{A}\mathbf{e}_k\rVert^2
\qquad\text{(전개)}\\
&\le(1-2\eta m+\eta^2L^2)\lVert\mathbf{e}_k\rVert^2
\qquad\text{(식 (5)와 }L\text{)}
\end{aligned}
$$

$0<\eta<2m/L^2$이면 괄호 안이 1보다 작아 오차가 기하급수로 준다. 예에서는 $\eta=0.1$일 때 한 번에 $1-0.1\times0.6=0.94$배가 된다.

여기까지는 평균 갱신에 대한 증명이다. 실제 TD(0)는 표본 하나씩으로 갱신하고 표본들은 한 궤적 위에서 이어진다. 이때는 평균뿐 아니라 표본 잡음의 크기도 문제가 되므로, 앞의 설정에서 보상의 이차 모멘트가 유한하다는 가정이 필요하다. Tsitsiklis와 Van Roy는 이 가정과 온폴리시 표본 아래에서, 미리 정한 양의 비증가 학습률이 $\sum_t\eta_t=\infty$, $\sum_t\eta_t^2<\infty$를 만족하면 확률 1로 $\boldsymbol{\theta}^\ast$에 수렴함을 증명했다.

### 고정점은 최소제곱해가 아니다

$\mathbf{X}\boldsymbol{\theta}^\ast$는 $V^\pi$에 가장 가까운 벡터 $\boldsymbol{\Pi}V^\pi$와 일반적으로 다르다. 차이의 한계는 피타고라스 정리에서 나온다. $V^\pi=\mathcal{T}V^\pi$와 $\mathbf{X}\boldsymbol{\theta}^\ast=\boldsymbol{\Pi}\mathcal{T}\mathbf{X}\boldsymbol{\theta}^\ast$를 쓴다.

$$
\begin{aligned}
\lVert V^\pi-\mathbf{X}\boldsymbol{\theta}^\ast\rVert_{\mathbf{D}}^2
&=\lVert V^\pi-\boldsymbol{\Pi}V^\pi\rVert_{\mathbf{D}}^2
+\lVert\boldsymbol{\Pi}\mathcal{T}V^\pi
-\boldsymbol{\Pi}\mathcal{T}\mathbf{X}\boldsymbol{\theta}^\ast
\rVert_{\mathbf{D}}^2\\
&\le\lVert V^\pi-\boldsymbol{\Pi}V^\pi\rVert_{\mathbf{D}}^2
+\gamma^2\lVert V^\pi-\mathbf{X}\boldsymbol{\theta}^\ast
\rVert_{\mathbf{D}}^2
\qquad\text{(축약)}
\end{aligned}
$$

오른쪽 둘째 항을 넘기고 $1-\gamma^2>0$으로 나눈 뒤 제곱근을 취한다.

$$
\lVert V^\pi-\mathbf{X}\boldsymbol{\theta}^\ast\rVert_{\mathbf{D}}
\le\frac{1}{\sqrt{1-\gamma^2}}
\lVert V^\pi-\boldsymbol{\Pi}V^\pi\rVert_{\mathbf{D}}
\tag{6}
$$

예에서 확인한다. 벨만 방정식 $V_1=0.9V_2$, $V_2=1+0.45V_1+0.45V_2$를 풀면 $V_2=1/0.145=6.8966$, $V_1=6.2069$다. 최소제곱 계수는 식 (4)에서 $(\frac13\cdot6.2069+\frac43\cdot6.8966)/3=3.7548$이다.

| 벡터 | $s_1$ | $s_2$ | $V^\pi$와의 거리($\mathbf{D}$ 노름) |
|---|---:|---:|---:|
| $V^\pi$ | 6.2069 | 6.8966 | 0 |
| $\boldsymbol{\Pi}V^\pi$ | 3.7548 | 7.5096 | 1.5016 |
| $\mathbf{X}\boldsymbol{\theta}^\ast$ | 2.2222 | 4.4444 | 3.0498 |

식 (6)의 상한은 $1.5016/\sqrt{0.19}=3.4449$이고, 3.0498은 그 안에 있다. $\gamma$가 1에 가까울수록 이 상한은 느슨해진다.

## w에서 2w로: 세 조건이 겹칠 때의 발산

### 네 번의 갱신을 손으로

같은 연쇄에서 보상을 모두 0으로 바꾼다. 참값은 모든 상태에서 0이고 $w=0$이면 정확히 표현된다. 근사 오차가 전혀 없는 쉬운 문제다. 이제 데이터에 전이 $s_1\to s_2$만 들어 있다고 하자.

$$
w_{k+1}=w_k+\eta\left(0+\gamma\cdot2w_k-w_k\right)\cdot1
=\left(1+\eta(2\gamma-1)\right)w_k
\tag{7}
$$

$\gamma=0.9$, $\eta=0.1$, $w_0=1$이면 배율은 $1+0.1\times0.8=1.08$이다.

| $k$ | $w_k$ | 목표 $1.8w_k$ | $\delta_k$ | $w_{k+1}$ |
|---:|---:|---:|---:|---:|
| 0 | 1.0000 | 1.8000 | 0.8000 | 1.0800 |
| 1 | 1.0800 | 1.9440 | 0.8640 | 1.1664 |
| 2 | 1.1664 | 2.0995 | 0.9331 | 1.2597 |
| 3 | 1.2597 | 2.2675 | 1.0078 | 1.3605 |

$w$를 목표 쪽으로 옮길 때마다 목표가 $1.8$배로 더 멀리 달아난다. TD 오차도 커진다. 100번 갱신하면 $1.08^{100}\approx2200$이다.

식 (7)의 배율은 $\gamma>1/2$이고 $w_0\neq0$이면 어떤 $\eta>0$에서도 1보다 크다. 학습률을 줄여 가는 방법도 통하지 않는다. $c=2\gamma-1>0$일 때 $\prod_k(1+\eta_kc)\ge1+c\sum_k\eta_k$이므로, $\sum_k\eta_k=\infty$이면 곱도 발산한다.

### 데이터 비율이 부호를 정한다

온폴리시 증명의 어디가 깨졌는지 보자. 데이터에서 상태가 나타나는 비율을 $\rho=(\rho_1,\rho_2)$라 하면 식 (2)의 $\mathbf{D}$가 $\operatorname{diag}(\rho)$로 바뀐다. 다른 부분은 그대로다.

$$
A(\rho)=\rho_1\cdot1\cdot(1-2\gamma)+\rho_2\cdot2\cdot(2-1.5\gamma)
=-0.8\rho_1+1.3\rho_2
$$

| 데이터 비율 $(\rho_1,\rho_2)$ | $A(\rho)$ | 평균 갱신의 배율 |
|---|---:|---|
| $(1/3,\,2/3)$, 정상분포 | $0.6$ | $1-0.6\eta$, 줄어든다 |
| $(0.8,\,0.2)$ | $-0.38$ | $1+0.38\eta$, 커진다 |
| $(1,\,0)$ | $-0.8$ | $1+0.8\eta$, 식 (7) |

$\rho_2=1-\rho_1$을 넣으면 $A=1.3-2.1\rho_1$이고, $\rho_1>13/21\approx0.619$에서 음수가 된다. 온폴리시에서는 $s_1$을 떠나면 반드시 $s_2$를 들르고, $s_2$에서의 갱신이 부풀린 값을 도로 끌어내린다. $s_2$의 데이터가 모자라면 이 교정이 빠진다.

평가하려는 정책과 데이터를 모은 정책이 다른 학습을 **오프폴리시**(off-policy)라 한다. 이때 $\rho$는 평가하려는 정책의 정상분포와 다를 수 있고, 식 (3)의 마지막 등호가 깨진다. $\rho=(1,0)$, $\mathbf{v}=(1,2)$이면 $\lVert\mathbf{v}\rVert_\rho^2=1$인데 $\lVert\mathbf{P}\mathbf{v}\rVert_\rho^2=4$다. $\gamma$를 곱해도 노름이 1.8배로 늘어난다.

### 셋 중 하나를 빼면

이 예에는 부트스트랩, 함수 근사, 오프폴리시가 모두 들어 있다. Sutton과 Barto는 이 조합을 죽음의 삼각형(deadly triad)이라 부른다. $0<\eta\le1$에서 하나씩 빼 본다.

| 뺀 조건 | 갱신 | 결과 |
|---|---|---|
| 부트스트랩 | 목표를 실제 수익 0으로 두어 $w\leftarrow(1-\eta)w$ | 0으로 수렴 |
| 함수 근사 | $V(s_1)\leftarrow V(s_1)+\eta(\gamma V(s_2)-V(s_1))$, $V(s_2)$는 불변 | $\gamma V(s_2)$로 수렴 |
| 오프폴리시 | $\rho=\mu$로 두어 평균적으로 $w\leftarrow(1-0.6\eta)w$ | 0으로 수렴 |

이 표를 일반 법칙으로 읽으면 두 군데서 틀린다. 첫째, 셋이 겹치면 발산할 수 있다는 것이지 늘 발산한다는 뜻이 아니다. $\rho_1=0.5$이면 오프폴리시여도 $A=0.25>0$이라 수렴한다. 둘째, 온폴리시의 수렴 증명은 선형 근사로 고정된 정책을 평가할 때의 결과다. Tsitsiklis와 Van Roy는 비선형 근사를 쓴 온폴리시 TD가 발산하는 예도 제시했다.

## DQN의 손실과 타깃을 만드는 네트워크

Q-learning의 목표에는 $\max_{a'}Q(s',a')$가 있다. 가장 큰 값을 고르는 탐욕 정책을 평가하면서 데이터는 탐험이 섞인 정책으로 모으므로 오프폴리시다. 여기에 신경망과 부트스트랩을 쓰면 세 조건이 모두 갖춰진다. DQN(Deep Q-Network)은 이 조합을 유지한 채 다음 손실을 쓴다.

$$
\begin{aligned}
L(\boldsymbol{\theta})&=\tfrac12\,
\mathbb{E}_{(s,a,r,s',c)\sim\mathcal{D}}
\left[\left(y-Q_{\boldsymbol{\theta}}(s,a)\right)^2\right]\\
y&=r+\gamma\,c\,\max_{a'}Q_{\boldsymbol{\theta}^-}(s',a')
\end{aligned}
\tag{8}
$$

$c$는 에피소드가 $s'$에서 끝났으면 0, 이어지면 1이다. $\boldsymbol{\theta}^-$는 따로 보관한 옛 매개변수로, 이것을 쓰는 네트워크가 **타깃 네트워크**다. $y$는 $\boldsymbol{\theta}$에 의존하지 않으므로, $\boldsymbol{\theta}^-$를 고정한 동안에는 다음이 식 (8)의 진짜 기울기다.

$$
\nabla L(\boldsymbol{\theta})=-\mathbb{E}_{\mathcal{D}}
\left[\left(y-Q_{\boldsymbol{\theta}}(s,a)\right)
\nabla Q_{\boldsymbol{\theta}}(s,a)\right]
$$

학습은 네 단계를 되풀이한다.

1. $\varepsilon$-탐욕 정책으로 행동하고 전이 $(s,a,r,s',c)$를 버퍼에 넣는다.
2. 버퍼에서 전이 $N$개를 균등하게 뽑는다.
3. 식 (8)의 기울기로 $\boldsymbol{\theta}$를 한 번 갱신한다.
4. 갱신 $K$번마다 $\boldsymbol{\theta}^-\leftarrow\boldsymbol{\theta}$로 복사한다.

2013년 논문은 경험 리플레이를 도입했고, 2015년 논문은 일정 횟수마다 복사하는 타깃 네트워크를 더했다.

### 경험 리플레이는 표본의 상관과 분포를 바꾼다

게임에서 이어지는 32개 프레임은 거의 같은 장면이다. 32개를 평균 내도 정보는 몇 개 분량이다. 표본별 기울기 한 성분의 분산이 모두 $\sigma^2$이고 서로 다른 두 표본의 상관계수가 모두 $\kappa$라고 단순화하면 평균의 분산은 다음과 같다.

$$
\begin{aligned}
\operatorname{Var}\Big(\frac1N\sum_{i=1}^Ng_i\Big)
&=\frac{1}{N^2}\left(N\sigma^2+N(N-1)\kappa\sigma^2\right)
\quad\text{(분산과 공분산)}\\
&=\frac{\sigma^2}{N}\left(1+(N-1)\kappa\right)
\end{aligned}
$$

$N=32$, $\kappa=0.5$이면 괄호가 16.5이므로 독립 표본 $32/16.5=1.94$개를 쓴 것과 같다. 큰 버퍼에서 무작위로 뽑으면 $\kappa$가 작아지고, 전이 하나를 여러 번 쓸 수도 있다. 이것이 **경험 리플레이**(experience replay)다.

대신 데이터 분포 $\rho$가 과거 여러 정책의 혼합이 된다. 앞 절의 말로 하면 리플레이는 오프폴리시를 없애지 않고 오히려 만들어 낸다. DQN이 리플레이를 쓸 수 있는 것은 Q-learning의 목표가 데이터를 모은 정책의 다음 행동을 요구하지 않기 때문이다.

### 타깃 네트워크는 되먹임을 늦춘다

$w\to2w$ 예에 타깃 네트워크를 넣는다. 고정된 $w^-$로 목표 $2\gamma w^-$를 만들고 $K$번 갱신한다. $w_{j+1}=w_j+\eta(2\gamma w^--w_j)$의 양변에서 $2\gamma w^-$를 빼면 오차가 매번 $(1-\eta)$배가 된다.

$$
\begin{aligned}
w_{j+1}-2\gamma w^-&=(1-\eta)(w_j-2\gamma w^-)\\
w_K&=2\gamma w^-+(1-\eta)^K(w^--2\gamma w^-)
\qquad(w_0=w^-)\\
&=c_K\,w^-,\qquad c_K=2\gamma+(1-\eta)^K(1-2\gamma)
\end{aligned}
\tag{9}
$$

$K$번 뒤 $w^-$에 $w_K$를 복사하므로 한 주기마다 $c_K$배가 된다. 다시 묶으면 $c_K-1=(2\gamma-1)\left(1-(1-\eta)^K\right)$이다. $\gamma>1/2$, $0<\eta\le1$이면 $K$를 어떻게 골라도 양수다.

| $K$ | $c_K$ | 갱신 한 번당 $c_K^{1/K}$ |
|---:|---:|---:|
| 1 | 1.0800 | 1.0800 |
| 10 | 1.5211 | 1.0428 |
| 100 | 1.8000 | 1.0059 |

타깃 네트워크는 발산을 늦췄을 뿐 막지 못했다. **타깃 네트워크는 수렴을 보장하지 않는다.** 고정점도 옮기지 않는다. $\boldsymbol{\theta}=\boldsymbol{\theta}^-=\boldsymbol{\theta}^\ast$이면 평균 갱신이 여전히 0이다.

바뀌는 것은 시간 구조다. $K$번 동안 목표가 고정되어 안쪽 문제가 보통의 회귀가 되고, $Q(s,a)$를 올린 결과가 곧바로 다음 목표를 끌어올리는 되먹임이 지연된다. 2015년 DQN 논문도 이 지연이 발산과 진동을 덜 일어나게 한다고 설명한다. 보장이 아니라 경험적으로 유용한 장치다.

### EMA 타깃

$K$번마다 한꺼번에 복사하는 대신 매번 조금씩 섞는 방식도 널리 쓰인다. 지수이동평균(EMA)이다. 여기의 $\tau$는 궤적이 아니라 섞는 비율이다.

$$
\boldsymbol{\theta}^-\leftarrow\tau\boldsymbol{\theta}
+(1-\tau)\boldsymbol{\theta}^-,\qquad0<\tau\le1
$$

되풀이해 대입하면 $j$번 전의 $\boldsymbol{\theta}$가 무게 $\tau(1-\tau)^j$로 들어 있다. $q=1-\tau$로 두고 $\sum_{j\ge0}jq^j=q/(1-q)^2$을 쓰면 평균 나이는 $\tau(1-\tau)/\tau^2=(1-\tau)/\tau$다. $\tau=0.01$이면 평균 99번 전의 매개변수를 본다.

$w\to2w$ 예는 두 수 $(w,w^-)$의 일차 점화식이 된다. $w'=(1-\eta)w+2\gamma\eta w^-$를 $w^{-\prime}=\tau w'+(1-\tau)w^-$에 대입한다.

$$
\begin{pmatrix}w'\\ w^{-\prime}\end{pmatrix}
=\underbrace{\begin{pmatrix}
1-\eta & 2\gamma\eta\\
\tau(1-\eta) & 1-\tau+2\gamma\eta\tau
\end{pmatrix}}_{\mathbf{M}}
\begin{pmatrix}w\\ w^-\end{pmatrix}
$$

특성다항식 $p(\lambda)=\lambda^2-(\operatorname{tr}\mathbf{M})\lambda+\det\mathbf{M}$에 필요한 값과 $p(1)$을 구한다.

$$
\begin{aligned}
\operatorname{tr}\mathbf{M}&=2-\eta-\tau+2\gamma\eta\tau\\
\det\mathbf{M}&=(1-\eta)(1-\tau+2\gamma\eta\tau)
-2\gamma\eta\tau(1-\eta)=(1-\eta)(1-\tau)\\
p(1)&=1-(2-\eta-\tau+2\gamma\eta\tau)+(1-\eta-\tau+\eta\tau)\\
&=\eta\tau(1-2\gamma)
\end{aligned}
$$

$\gamma>1/2$이면 $p(1)<0$이고 $\lambda\to\infty$에서 $p>0$이므로 1보다 큰 실수 고윳값이 있다. $0<\eta<1$, $0<\tau<1$에서는 $\mathbf{M}$의 성분이 모두 양수라, $w=w^->0$에서 출발하면 이 고윳값 방향의 성분이 남아 자란다. $\eta=0.1$, $\tau=0.01$, $\gamma=0.9$를 넣으면 다음과 같다.

$$
\begin{aligned}
\operatorname{tr}\mathbf{M}&=1.8918,\qquad\det\mathbf{M}=0.891\\
\lambda_1&=\frac{1.8918+\sqrt{1.8918^2-4\times0.891}}{2}
\approx1.00695
\end{aligned}
$$

매번 1.08배이던 성장이 1.00695배로 느려졌다. 부호는 그대로다.

### Double DQN은 고르는 값과 평가하는 값을 나눈다

식 (8)의 $\max$에는 발산과 별개의 문제가 있다. 두 행동의 참값이 모두 0이고, 추정값은 각각 독립으로 $+1$ 또는 $-1$이 절반씩 나온다고 하자. 네 조합의 최댓값은 $1,1,1,-1$이므로 평균은 $0.5$다. 추정 하나하나는 치우치지 않았는데 최댓값은 위로 치우친다. $\max$가 볼록하므로 옌센 부등식에서 $\mathbb{E}[\max_a\hat{Q}(a)]\ge\max_a\mathbb{E}[\hat{Q}(a)]$이고, 부트스트랩이 이 편향을 앞 상태로 나른다.

독립인 두 추정 $\hat{Q}_A,\hat{Q}_B$가 있고 $\mathbb{E}[\hat{Q}_B(a)]=q(a)$라 하자. $a^\ast=\arg\max_a\hat{Q}_A(a)$로 고르고 $\hat{Q}_B$로 평가하면 다음과 같다.

$$
\begin{aligned}
\mathbb{E}[\hat{Q}_B(a^\ast)]
&=\sum_a\Pr(a^\ast=a)\,\mathbb{E}[\hat{Q}_B(a)]
\qquad\text{(독립)}\\
&=\sum_a\Pr(a^\ast=a)\,q(a)\le\max_aq(a)
\qquad\text{(가중평균)}
\end{aligned}
$$

위로 치우치는 편향은 없어지지만 아래로 치우칠 수 있다. 참값이 $(0.3,0)$이고 잡음이 같은 $\pm1$이면 첫 행동을 고를 확률이 $3/4$이라 기댓값은 $0.225$다. 참 최댓값은 $0.3$, 한 추정으로 고르고 평가한 값의 평균은 $0.725$다.

Double DQN은 이미 있는 두 네트워크를 이 역할에 배정한다. 행동은 현재 네트워크가 고르고 값은 타깃 네트워크가 매긴다.

$$
y^{\text{double}}=r+\gamma\,c\,
Q_{\boldsymbol{\theta}^-}\left(s',\,
\arg\max_{a'}Q_{\boldsymbol{\theta}}(s',a')\right)
$$

$r=1$, $\gamma=0.9$, $c=1$이고 행동 세 개의 값이 $Q_{\boldsymbol{\theta}}(s',\cdot)=(2.0,3.0,2.5)$, $Q_{\boldsymbol{\theta}^-}(s',\cdot)=(3.6,2.8,2.4)$라 하자. DQN의 타깃은 $1+0.9\times3.6=4.24$다. Double DQN은 둘째 행동을 골라 $1+0.9\times2.8=3.52$를 쓴다. $\boldsymbol{\theta}^-$는 $\boldsymbol{\theta}$의 과거 값이라 두 추정이 독립이 아니다. 따라서 위의 부등식이 그대로 적용되지는 않으며, 과대추정을 줄이는 근사로 보아야 한다.

## 벨만 잔차 최소화와 이중 표본

준기울기가 문제라면 버린 항을 되살려 진짜 기울기를 쓰면 되지 않는가. $w\to2w$ 예에서는 실제로 통한다. $\frac12\delta^2=\frac12(2\gamma-1)^2w^2$의 경사하강은 $w\leftarrow\left(1-\eta(2\gamma-1)^2\right)w$이고, $\eta=0.1$에서 배율은 $1-0.064=0.936$이다. Baird가 제안한 잔차 기울기(residual gradient)가 이 방향이다.

문제는 전이가 확률적일 때 생긴다. 줄이고 싶은 것은 상태마다 평균을 낸 벨만 잔차의 제곱이다.

$$
J_{\mathrm{BR}}(\boldsymbol{\theta})
=\frac12\sum_s\mu(s)\left(\mathbb{E}[\delta\mid s]\right)^2
$$

그런데 표본 하나로 계산한 $\delta^2$의 기댓값은 이것과 다르다. $\mathbb{E}[X^2]=(\mathbb{E}[X])^2+\operatorname{Var}(X)$이고, 기울기에서는 곱의 기댓값이 공분산만큼 어긋난다.

$$
\begin{aligned}
\mathbb{E}[\delta^2\mid s]
&=\left(\mathbb{E}[\delta\mid s]\right)^2+\operatorname{Var}(\delta\mid s)\\
\mathbb{E}[\delta\,\nabla\delta\mid s]
&=\mathbb{E}[\delta\mid s]\,\mathbb{E}[\nabla\delta\mid s]
+\operatorname{Cov}(\delta,\nabla\delta\mid s)
\end{aligned}
\tag{10}
$$

$\operatorname{Var}(\delta\mid s)$에는 $\gamma\hat{V}_{\boldsymbol{\theta}}(s')$의 흩어짐이 들어 있어 $\boldsymbol{\theta}$에 의존한다. 표본 잔차를 줄이면 다음 상태들의 값을 서로 비슷하게 만드는 쪽으로도 점수를 얻는다.

작은 예로 확인한다. $s_0$에서 절반의 확률로 $A$ 또는 $B$로 간다. $A$에서는 보상 1, $B$에서는 보상 0을 받고 끝난다. 두 스텝에 끝나므로 $\gamma=1$로 두어도 수익이 유한하다. 참값은 $v_A=1$, $v_B=0$, $v_0=0.5$다. 값마다 숫자를 따로 두어 함수 근사의 한계도 없앤다. 에피소드당 표본 TD 오차 제곱합의 기댓값은 다음과 같다.

$$
F=\tfrac12\left[(v_A-v_0)^2+(1-v_A)^2\right]
+\tfrac12\left[(v_B-v_0)^2+(0-v_B)^2\right]
$$

각 변수로 미분해 0으로 놓는다.

$$
\begin{aligned}
\partial F/\partial v_0=0&:\quad v_0=(v_A+v_B)/2\\
\partial F/\partial v_A=0&:\quad v_A=(1+v_0)/2\\
\partial F/\partial v_B=0&:\quad v_B=v_0/2
\end{aligned}
$$

둘째와 셋째를 첫째에 넣으면 $v_0=(1+2v_0)/4$이므로 $v_0=0.5$, $v_A=0.75$, $v_B=0.25$다. $F$의 값은 참값에서 $0.25$, 이 점에서 $0.125$다. 표를 썼는데도 표본 잔차의 최소점은 참값이 아니다. TD(0)의 고정점은 같은 표에서 $(0.5,1,0)$으로 참값과 같다.

식 (10)의 공분산을 없애려면 같은 $s$에서 다음 상태를 독립으로 두 번 뽑아 하나는 $\delta$에, 다른 하나는 $\nabla\delta$에 쓰면 된다. 독립이면 곱의 기댓값이 기댓값의 곱이 되기 때문이다. 이것이 **이중 표본**(double sampling) 문제다. 실제 환경에서 한 번 지나온 상태로 돌아가 다시 전이를 뽑기는 어렵다. 같은 상태로 되돌릴 수 있는 시뮬레이터가 있거나, 전이와 보상이 결정적이어서 공분산이 0이면 이 문제가 없다.

## 고정점과 성장률을 표본과 반복으로 대조하기

아래 코드는 네 가지를 비교한다. 온폴리시 고정점은 식 (2)로 푼 값과 한 궤적을 따라가는 표본 TD(0)를, 타깃 네트워크의 배율은 식 (9)와 실제 반복을, EMA의 성장률은 $\mathbf{M}$의 고윳값과 실제 반복을 맞춰 본다. 마지막 두 줄은 $s_0\to A,B$ 예에서 표본 잔차 기울기와 준기울기가 각각 어디로 가는지 보인다.

```python
import numpy as np

rng = np.random.default_rng(0)
gamma, eta, tau = 0.9, 0.1, 0.01
P = np.array([[0.0, 1.0], [0.5, 0.5]])
r, x = np.array([0.0, 1.0]), np.array([1.0, 2.0])

# 온폴리시 고정점: 행렬로 푼 값과 한 궤적 위의 TD(0)
mu = np.linalg.matrix_power(P, 60)[0]
A = mu @ (x * (x - gamma * P @ x))
b = mu @ (x * r)
theta, s = 0.0, 0
for k, u in enumerate(rng.random(300_000)):
    s_next = 1 if u < P[s, 1] else 0
    delta = r[s] + gamma * x[s_next] * theta - x[s] * theta
    theta += 5.0 / (k + 100) * delta * x[s]
    s = s_next
print(f"TD 고정점: 식 {b / A:.4f}, 표본 {theta:.4f}")

# w -> 2w, K번마다 복사하는 타깃 네트워크의 주기당 배율
for K in (1, 10):
    w = w_bar = 1.0
    for _ in range(5):
        for _ in range(K):
            w += eta * (gamma * 2 * w_bar - w)
        w_bar = w
    c = 2 * gamma + (1 - eta) ** K * (1 - 2 * gamma)
    print(f"복사 주기 K={K}: 식 {c:.6f}, 반복 {w ** (1 / 5):.6f}")

# w -> 2w, EMA 타깃의 갱신당 배율
w = w_bar = 1.0
for _ in range(2000):
    w += eta * (gamma * 2 * w_bar - w)
    prev, w_bar = w_bar, tau * w + (1 - tau) * w_bar
M = np.array([[1 - eta, 2 * gamma * eta],
              [tau * (1 - eta), 1 - tau + 2 * gamma * eta * tau]])
top = np.max(np.linalg.eigvals(M).real)
print(f"EMA 타깃: 고윳값 {top:.6f}, 반복 {w_bar / prev:.6f}")

# s0 -> A 또는 B: 표본 잔차 기울기와 준기울기의 도착점 (v0, vA, vB)
for name, full in (("잔차 기울기", 1.0), ("준기울기", 0.0)):
    v = np.zeros(3)
    for k, i in enumerate(rng.integers(1, 3, size=50_000)):
        d1, d2 = v[i] - v[0], (1.0 if i == 1 else 0.0) - v[i]
        lr = 5.0 / (k + 50)
        v[0] += lr * d1
        v[i] += lr * (d2 - full * d1)
    print(f"{name}: {np.round(v, 3)}")
```

```text
TD 고정점: 식 2.2222, 표본 2.2247
복사 주기 K=1: 식 1.080000, 반복 1.080000
복사 주기 K=10: 식 1.521057, 반복 1.521057
EMA 타깃: 고윳값 1.006948, 반복 1.006948
잔차 기울기: [0.499 0.749 0.249]
준기울기: [0.497 1.    0.   ]
```

첫 줄의 두 값은 표본 오차 안에서 일치하고, 배율은 식과 반복이 같다. $K=1$, $K=10$, EMA의 배율이 모두 1보다 크므로 타깃 네트워크를 써도 이 예는 발산한다. 잔차 기울기는 $(0.5,0.75,0.25)$ 근처로, 준기울기는 참값 $(0.5,1,0)$ 근처로 간다.

## 구현에서 결과가 달라지는 곳

- **타깃으로 기울기를 흘리는 경우.** 자동 미분에서 $y$에 stop-gradient를 걸지 않고 같은 $\boldsymbol{\theta}$로 타깃을 만들면 준기울기가 아니라 단일 표본 잔차 기울기가 된다. $w=1$의 예에서 방향이 $+0.8$에서 $-0.64$로 뒤집히고, 확률적 전이에서는 $0.75$와 $0.25$ 같은 틀린 값으로 간다.
- **종료 표시를 빠뜨리는 경우.** 마지막 보상이 1이고 네트워크가 종료 상태에 4를 출력하면 옳은 타깃은 1인데 $1+0.9\times4=4.6$이 된다. 반대로 시간 제한으로 잘린 에피소드는 상태가 끝난 것이 아니므로 $c=1$로 두고 부트스트랩해야 한다. 시간 제한 자체가 문제의 일부로 정의된 경우는 예외다.
- **Double DQN의 두 역할을 바꾸는 경우.** 앞의 숫자에서 타깃 네트워크로 고르고 현재 네트워크로 평가하면 첫째 행동을 골라 $1+0.9\times2.0=2.8$이 된다. $3.52$와 다를 뿐 아니라 타깃 값이 다시 현재 매개변수를 따라 움직인다.
- **$\tau$의 규약.** 이 글의 $\tau$는 새 매개변수의 무게다. 옛 매개변수의 무게를 적는 코드에서는 같은 설정이 0.99다. 거꾸로 넣으면 타깃이 거의 매번 복사되어 타깃 네트워크를 쓰지 않은 것에 가깝다.
- **축약을 재는 노름.** 표 방식에서 쓰는 [최대 노름의 축약](/posts/math-rl-dynamic-programming/)은 사영을 붙이면 깨진다. 정상분포로 가중한 사영도 $\mathbf{v}=(1,1)$을 $(5/9,\,10/9)$로 보내 최대 노름을 1에서 약 1.11로 키운다. 온폴리시 증명이 정상분포 노름을 쓰는 이유다.

## 리뷰에서 타깃 네트워크가 놓이는 자리

- [FlashSAC](/posts/flashsac-fast-and-stable-off-policy-reinforcemen/): 식 (1)이 리플레이 버퍼 위의 부트스트랩 손실이고, 식 (3)의 EMA 타깃($\tau=0.01$)을 식 (5)에서 두 타깃 critic의 최솟값으로 결합해 낙관적인 추정이 타깃에 들어가는 것을 줄인다.
- [TD-MPC2](/posts/td-mpc2-scalable-robust-world-models-for-continu/): 식 (3)의 가치 예측 항이 $q_t=r_t+\gamma\bar{Q}(\mathbf{z}'_t,p(\mathbf{z}'_t))$를 타깃으로 쓰며, $\bar{Q}$는 $Q$의 EMA이고 앙상블에서 무작위로 고른 두 개의 최솟값을 쓴다.
- [MuZero](/posts/mastering-atari-go-chess-and-shogi-by-planning-w/): Reanalyze의 가치 타깃이 $n$스텝 보상 뒤에 타깃 네트워크의 가치 $v^-_{t+n}$을 붙여 부트스트랩한다. 이 리뷰의 $u_{t+1}$이 이 글의 $r_t$에 해당한다.
- [Dreamer](/posts/mastering-diverse-control-tasks-through-world-mo/): 크리틱이 $\lambda$-리턴으로 부트스트랩하면서, 자기 매개변수의 EMA가 낸 출력도 함께 예측하도록 정규화한다. 타깃 네트워크와 비슷하지만 리턴 계산에는 현재 크리틱을 쓸 수 있다는 점이 다르다.

## 참고문헌

- Richard S. Sutton, Andrew G. Barto, *Reinforcement Learning: An Introduction, 2nd ed.*, MIT Press 2018. <https://openlibrary.org/books/OL27372328M>
- Volodymyr Mnih, Koray Kavukcuoglu, David Silver 외, *Human-level control through deep reinforcement learning*, Nature 2015. <https://doi.org/10.1038/nature14236>
- Volodymyr Mnih, Koray Kavukcuoglu, David Silver 외, *Playing Atari with Deep Reinforcement Learning*, arXiv 2013. <https://arxiv.org/abs/1312.5602>
- Hado van Hasselt, Arthur Guez, David Silver, *Deep Reinforcement Learning with Double Q-learning*, arXiv 2015. <https://arxiv.org/abs/1509.06461>
- J.N. Tsitsiklis, B. Van Roy, *An analysis of temporal-difference learning with function approximation*, IEEE Transactions on Automatic Control 1997. <https://doi.org/10.1109/9.580874>
- Leemon Baird, *Residual Algorithms: Reinforcement Learning with Function Approximation*, Machine Learning Proceedings 1995. <https://doi.org/10.1016/B978-1-55860-377-6.50013-X>
