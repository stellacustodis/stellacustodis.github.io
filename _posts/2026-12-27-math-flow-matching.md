---
title: "플로우 매칭과 조건부 기댓값"
date: 2026-12-27 09:15:00 +0900
categories:
  - AI
  - Math
tags: [math, flow-matching, conditional-expectation, continuity-equation, score-function, generative-model]
description: "조건부 속도를 제곱 손실로 회귀하면 주변 속도장이 나오는 이유를 유도하고, 스코어와의 관계, 궤적이 휘는 원인, 가이던스가 깨는 성질을 계산한다."
permalink: /posts/math-flow-matching/
math: true
---

[Rectified Flow](/posts/rectified-flow/)의 학습 손실은 잡음 표본 $\mathbf{x}_0$와 데이터 표본 $\mathbf{x}_1$을 잇는 직선의 속도를 회귀한다.

$$
\min_{\mathbf{v}}\int_0^1
\mathbb{E}\,\lVert(\mathbf{x}_1-\mathbf{x}_0)-\mathbf{v}(\mathbf{x}_t,t)\rVert^2\,dt,
\qquad
\mathbf{x}_t=(1-t)\mathbf{x}_0+t\mathbf{x}_1
$$

표적 $\mathbf{x}_1-\mathbf{x}_0$는 표본 쌍마다 다르지만 모델이 보는 입력은 $(\mathbf{x}_t,t)$뿐이다. 여러 직선이 같은 위치를 지나면 한 입력에 여러 정답이 붙는다. 이때 제곱 손실이 고르는 답은 조건부 기댓값 $\mathbb{E}[\mathbf{x}_1-\mathbf{x}_0\mid\mathbf{x}_t=\mathbf{x}]$다. 이 평균 속도로 ODE를 풀어도 각 시각의 분포가 보존된다는 사실이 플로우 매칭(flow matching)의 근거다.

이 글의 시간은 $t=0$이 잡음 $\mathbf{x}_0$, $t=1$이 데이터 $\mathbf{x}_1$이다. 확산 모델 글과 방향이 반대이고 $\mathbf{x}_0$가 가리키는 대상도 다르다. 조건부 속도는 $\mathbf{u}(\mathbf{x},t\mid\mathbf{x}_1)$, 주변 속도장은 $\mathbf{v}(\mathbf{x},t)$, 모델은 $\mathbf{v}_{\boldsymbol{\theta}}(\mathbf{x},t)$로 쓴다. Flow Matching 논문의 $u_t(x\mid x_1)$, $u_t(x)$, $v_t(x)$가 차례로 여기에 대응한다.

## 조건부 경로에서 주변 속도장으로

### 데이터 점 하나를 고정한 경로

$\mathbf{x}_0\sim\mathcal{N}(\mathbf{0},\mathbf{I})$가 $\mathbf{x}_1$과 독립이라고 하고 두 표본을 다음처럼 섞는다.

$$
\mathbf{x}_t=\alpha_t\mathbf{x}_1+\sigma_t\mathbf{x}_0,
\qquad
(\alpha_0,\sigma_0)=(0,1),\quad(\alpha_1,\sigma_1)=(1,0)
$$

$\alpha_t,\sigma_t$는 미분 가능하고 $t<1$에서 $\sigma_t>0$이다. $\mathbf{x}_1$을 고정하면 조건부 밀도는 $p_t(\mathbf{x}\mid\mathbf{x}_1)=\mathcal{N}(\alpha_t\mathbf{x}_1,\sigma_t^2\mathbf{I})$다. 점의 속도 $\dot{\mathbf{x}}_t=\dot\alpha_t\mathbf{x}_1+\dot\sigma_t\mathbf{x}_0$에 $\mathbf{x}_0=(\mathbf{x}-\alpha_t\mathbf{x}_1)/\sigma_t$를 대입하면 현재 위치의 함수인 조건부 속도를 얻는다.

$$
\mathbf{u}(\mathbf{x},t\mid\mathbf{x}_1)
=\dot\alpha_t\mathbf{x}_1
+\frac{\dot\sigma_t}{\sigma_t}(\mathbf{x}-\alpha_t\mathbf{x}_1)
\tag{1}
$$

선형 경로 $\alpha_t=t$, $\sigma_t=1-t$에서는 다음과 같다.

$$
\mathbf{u}(\mathbf{x},t\mid\mathbf{x}_1)
=\mathbf{x}_1-\frac{\mathbf{x}-t\mathbf{x}_1}{1-t}
=\frac{\mathbf{x}_1-\mathbf{x}}{1-t},
\qquad 0\le t<1
$$

식 (1)이 조건부 밀도를 실제로 운반하는지는 [연속방정식](/posts/math-fokker-planck/) $\partial_t p=-\nabla\cdot(p\mathbf{u})$로 확인한다. $p>0$이므로 양변을 $p$로 나누면 로그 형태가 된다.

$$
\partial_t\log p=-\nabla\cdot\mathbf{u}-\mathbf{u}\cdot\nabla\log p
\tag{2}
$$

$\mathbf{r}=\mathbf{x}-\alpha_t\mathbf{x}_1$로 두면 $\log p_t(\mathbf{x}\mid\mathbf{x}_1)=-d\log\sigma_t-\lVert\mathbf{r}\rVert^2/(2\sigma_t^2)+\text{상수}$다. $\partial_t\mathbf{r}=-\dot\alpha_t\mathbf{x}_1$을 써서 좌변을 계산한다.

$$
\partial_t\log p_t
=-d\frac{\dot\sigma_t}{\sigma_t}
+\frac{\dot\alpha_t\,\mathbf{x}_1\cdot\mathbf{r}}{\sigma_t^2}
+\frac{\dot\sigma_t\lVert\mathbf{r}\rVert^2}{\sigma_t^3}
$$

우변에는 $\nabla\cdot\mathbf{u}=d\dot\sigma_t/\sigma_t$와 $\nabla\log p_t=-\mathbf{r}/\sigma_t^2$를 넣는다.

$$
-\nabla\cdot\mathbf{u}-\mathbf{u}\cdot\nabla\log p_t
=-d\frac{\dot\sigma_t}{\sigma_t}
+\Bigl(\dot\alpha_t\mathbf{x}_1+\frac{\dot\sigma_t}{\sigma_t}\mathbf{r}\Bigr)
\cdot\frac{\mathbf{r}}{\sigma_t^2}
$$

괄호를 풀면 좌변과 항마다 같다.

### 조건부 유량을 더한 뒤 주변 밀도로 나누기

데이터 분포를 $p_{\text{data}}$라 하면 주변 밀도는 조건부 밀도의 혼합이다.

$$
p_t(\mathbf{x})
=\int p_t(\mathbf{x}\mid\mathbf{x}_1)\,p_{\text{data}}(\mathbf{x}_1)\,d\mathbf{x}_1
$$

$p_t(\mathbf{x})>0$인 곳에서 **주변 속도장**을 조건부 속도의 사후평균으로 정의한다.

$$
\begin{aligned}
\mathbf{v}(\mathbf{x},t)
&=\int\mathbf{u}(\mathbf{x},t\mid\mathbf{x}_1)
\frac{p_t(\mathbf{x}\mid\mathbf{x}_1)p_{\text{data}}(\mathbf{x}_1)}
{p_t(\mathbf{x})}\,d\mathbf{x}_1\\
&=\mathbb{E}\bigl[\mathbf{u}(\mathbf{x}_t,t\mid\mathbf{x}_1)
\mid\mathbf{x}_t=\mathbf{x}\bigr]
\end{aligned}
\tag{3}
$$

두 번째 등호는 분수가 베이즈 규칙으로 $p_t(\mathbf{x}_1\mid\mathbf{x})$와 같기 때문이다. 이 정의에서 바로 $p_t\mathbf{v}=\int p_t(\mathbf{x}\mid\mathbf{x}_1)\,\mathbf{u}\,p_{\text{data}}\,d\mathbf{x}_1$이 나온다. 주변 유량은 조건부 유량의 합이라는 뜻이다. 이제 주변 밀도를 시간으로 미분한다.

$$
\begin{aligned}
\partial_t p_t(\mathbf{x})
&=\int\partial_t p_t(\mathbf{x}\mid\mathbf{x}_1)\,
p_{\text{data}}(\mathbf{x}_1)\,d\mathbf{x}_1
&&\text{미분 교환}\\
&=-\int\nabla\cdot\bigl(p_t(\mathbf{x}\mid\mathbf{x}_1)\mathbf{u}\bigr)
p_{\text{data}}(\mathbf{x}_1)\,d\mathbf{x}_1
&&\text{조건부 식}\\
&=-\nabla\cdot\int p_t(\mathbf{x}\mid\mathbf{x}_1)\,\mathbf{u}\,
p_{\text{data}}(\mathbf{x}_1)\,d\mathbf{x}_1
&&\text{발산 교환}\\
&=-\nabla\cdot\bigl(p_t(\mathbf{x})\,\mathbf{v}(\mathbf{x},t)\bigr)
&&\text{식 (3)}
\end{aligned}
\tag{4}
$$

첫째와 셋째 줄의 교환에는 $\partial_t p_t(\mathbf{x}\mid\mathbf{x}_1)$과 $\nabla\cdot(p_t(\mathbf{x}\mid\mathbf{x}_1)\mathbf{u})$가 $(\mathbf{x},t)$ 근방에서 $\mathbf{x}_1$에 대해 적분 가능한 함수로 눌린다는 가정이 필요하다. 데이터가 이산분포면 적분을 합으로 바꾸면 된다.

식 (4)는 $\mathbf{v}$와 $p_t$가 짝이 맞는다는 진술이다. ODE $\dot{\mathbf{x}}=\mathbf{v}(\mathbf{x},t)$를 $p_0$에서 출발시킨 해의 분포가 $p_t$라고 말하려면 두 가지가 더 필요하다. 해가 도중에 무한대로 달아나지 않아야 하고, 출발점마다 해가 하나여야 한다. *Flow Matching Guide and Code*에도 실린 질량 보존 정리가 이를 보장한다. 여기서는 증명 없이 다음 조건 아래의 결과만 쓴다.

- $p_t$가 $t$에 대해 약하게 연속이고 식 (4)를 만족한다.
- $[0,1)\times\mathbb{R}^d$의 콤팩트 집합마다 $\mathbf{v}$가 유계이고, $\mathbf{x}$에 대해 $t$와 무관한 상수로 립시츠다.
- $\int_0^1\mathbb{E}\lVert\mathbf{v}(\mathbf{x}_t,t)\rVert dt<\infty$다.

이때 $p_0$에 대해 거의 모든 출발점에서 해가 $[0,1)$ 전체에 유일하게 존재하고, 그 분포가 $p_t$다. 국소 립시츠 조건은 해의 유일성만 주며, 폭주를 막는 것은 $p_t$를 따라 잰 속도의 적분 조건이다. 선형 경로에서는 옌센 부등식으로 $\mathbb{E}\lVert\mathbf{v}(\mathbf{x}_t,t)\rVert\le\mathbb{E}\lVert\mathbf{x}_1-\mathbf{x}_0\rVert$이므로, 두 끝점의 1차 모멘트가 유한하면 셋째 조건이 성립한다.

### 표본 쌍을 조건으로 둘 때

쌍 $(\mathbf{x}_0,\mathbf{x}_1)$을 모두 고정하면 $\mathbf{x}_t$는 점 하나여서 조건부 밀도가 없다. 이 경우에는 시험함수로 같은 결론을 얻는다. $h$를 콤팩트 지지집합을 가진 매끄러운 함수라 하고 $\mathbb{E}\lVert\dot{\mathbf{x}}_t\rVert$가 $t$의 근방에서 유계라고 하자.

$$
\begin{aligned}
\frac{d}{dt}\mathbb{E}[h(\mathbf{x}_t)]
&=\mathbb{E}[\nabla h(\mathbf{x}_t)\cdot\dot{\mathbf{x}}_t]
&&\text{연쇄법칙}\\
&=\mathbb{E}\bigl[\nabla h(\mathbf{x}_t)\cdot
\mathbb{E}[\dot{\mathbf{x}}_t\mid\mathbf{x}_t]\bigr]
&&\text{반복 기댓값}\\
&=\int\nabla h\cdot\mathbf{v}\,p_t\,d\mathbf{x}
&&\mathbf{v}=\mathbb{E}[\dot{\mathbf{x}}_t\mid\mathbf{x}_t]\\
&=-\int h\,\nabla\cdot(p_t\mathbf{v})\,d\mathbf{x}
&&\text{부분적분}
\end{aligned}
\tag{5}
$$

$h$의 지지집합이 유계라서 부분적분의 경계항은 0이다. 좌변은 $\int h\,\partial_t p_t\,d\mathbf{x}$이고 $h$가 임의이므로 다시 $\partial_t p_t=-\nabla\cdot(p_t\mathbf{v})$다. 이 유도에는 $\mathbf{x}_0$가 가우시안이라는 가정도, $\mathbf{x}_0$와 $\mathbf{x}_1$이 독립이라는 가정도 쓰지 않았다.

식 (3)과 (5)의 $\mathbf{v}$는 같다. $\mathbf{x}_t=\mathbf{x}$와 $\mathbf{x}_1$이 정해지면 $t<1$에서 $\mathbf{x}_0$도 정해져 $\dot{\mathbf{x}}_t=\mathbf{u}(\mathbf{x}_t,t\mid\mathbf{x}_1)$이기 때문이다. 선형 경로에서는 $\mathbf{v}(\mathbf{x},t)=\mathbb{E}[\mathbf{x}_1-\mathbf{x}_0\mid\mathbf{x}_t=\mathbf{x}]$가 된다.

## 제곱 손실의 최소해와 기울기

### 최소해는 조건부 기댓값이다

$\mathbf{y}$를 $\mathbb{E}\lVert\mathbf{y}\rVert^2<\infty$인 표적이라 하고 $\mathbf{m}(\mathbf{x}_t)=\mathbb{E}[\mathbf{y}\mid\mathbf{x}_t]$로 둔다. 예측 함수 $\mathbf{f}$는 가측이고 $\mathbb{E}\lVert\mathbf{f}(\mathbf{x}_t)\rVert^2<\infty$라고 하자. $\mathbf{y}-\mathbf{f}=(\mathbf{y}-\mathbf{m})+(\mathbf{m}-\mathbf{f})$로 나누어 제곱을 전개한다.

$$
\begin{aligned}
\mathbb{E}\lVert\mathbf{y}-\mathbf{f}\rVert^2
&=\mathbb{E}\lVert\mathbf{y}-\mathbf{m}\rVert^2
+\mathbb{E}\lVert\mathbf{m}-\mathbf{f}\rVert^2\\
&\quad+2\,\mathbb{E}\bigl[(\mathbf{y}-\mathbf{m})\cdot(\mathbf{m}-\mathbf{f})\bigr]
\end{aligned}
$$

옌센 부등식으로 $\mathbb{E}\lVert\mathbf{m}\rVert^2\le\mathbb{E}\lVert\mathbf{y}\rVert^2$이므로 교차항은 코시-슈바르츠 부등식에 의해 유한하다. $\mathbf{m}-\mathbf{f}$는 $\mathbf{x}_t$만의 함수라 안쪽 조건부 기댓값 밖으로 나온다.

$$
\mathbb{E}\bigl[(\mathbf{y}-\mathbf{m})\cdot(\mathbf{m}-\mathbf{f})\bigr]
=\mathbb{E}\bigl[
\underbrace{\mathbb{E}[\mathbf{y}-\mathbf{m}\mid\mathbf{x}_t]}_{=\,\mathbf{0}}
\cdot(\mathbf{m}-\mathbf{f})\bigr]
=0
$$

따라서 다음이 성립한다.

$$
\mathbb{E}\lVert\mathbf{y}-\mathbf{f}(\mathbf{x}_t)\rVert^2
=\mathbb{E}\lVert\mathbf{y}-\mathbf{m}(\mathbf{x}_t)\rVert^2
+\mathbb{E}\lVert\mathbf{m}(\mathbf{x}_t)-\mathbf{f}(\mathbf{x}_t)\rVert^2
\tag{6}
$$

첫 항은 $\mathbf{f}$와 무관하고 둘째 항은 $\mathbf{f}=\mathbf{m}$일 때만 0이다. 등호는 $p_t$에 대해 거의 모든 곳에서만 요구된다. $p_t(\mathbf{x})=0$인 영역의 값은 손실이 정해 주지 않는다.

### 두 손실은 상수만큼 다르다

$t$를 $[0,1]$에서 균일하게 뽑고 $\mathbf{y}=\mathbf{u}(\mathbf{x}_t,t\mid\mathbf{x}_1)$로 둔다. 이때 $\mathbf{m}=\mathbf{v}(\mathbf{x}_t,t)$다. 두 손실을 다음과 같이 정의한다.

$$
\begin{aligned}
\mathcal{L}_{\text{FM}}(\boldsymbol{\theta})
&=\mathbb{E}\lVert\mathbf{v}_{\boldsymbol{\theta}}(\mathbf{x}_t,t)
-\mathbf{v}(\mathbf{x}_t,t)\rVert^2\\
\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta})
&=\mathbb{E}\lVert\mathbf{v}_{\boldsymbol{\theta}}(\mathbf{x}_t,t)
-\mathbf{u}(\mathbf{x}_t,t\mid\mathbf{x}_1)\rVert^2
\end{aligned}
$$

식 (6)을 각 $t$에 적용하고 $t$로 평균하면 둘의 차이는 조건부 분산이다.

$$
\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta})
=\mathcal{L}_{\text{FM}}(\boldsymbol{\theta})
+\underbrace{\mathbb{E}\bigl[\operatorname{tr}
\operatorname{Cov}(\mathbf{u}\mid\mathbf{x}_t,t)\bigr]}_{C}
\tag{7}
$$

$C$에는 $\boldsymbol{\theta}$가 없으므로 기울기가 같다. 기울기를 직접 계산하면 무엇이 평균되는지 보인다. $\mathbf{J}_{\boldsymbol{\theta}}=\partial\mathbf{v}_{\boldsymbol{\theta}}/\partial\boldsymbol{\theta}$라 하고, 미분과 기댓값을 바꿀 수 있도록 피적분함수의 기울기가 $\boldsymbol{\theta}$의 근방에서 적분 가능한 함수로 눌린다고 가정한다.

$$
\begin{aligned}
\nabla_{\boldsymbol{\theta}}\mathcal{L}_{\text{CFM}}
&=2\,\mathbb{E}\bigl[\mathbf{J}_{\boldsymbol{\theta}}^\top
(\mathbf{v}_{\boldsymbol{\theta}}-\mathbf{u})\bigr]
&&\text{연쇄법칙}\\
&=2\,\mathbb{E}\bigl[\mathbf{J}_{\boldsymbol{\theta}}^\top
(\mathbf{v}_{\boldsymbol{\theta}}
-\mathbb{E}[\mathbf{u}\mid\mathbf{x}_t,t])\bigr]
&&\text{반복 기댓값}\\
&=2\,\mathbb{E}\bigl[\mathbf{J}_{\boldsymbol{\theta}}^\top
(\mathbf{v}_{\boldsymbol{\theta}}-\mathbf{v})\bigr]
=\nabla_{\boldsymbol{\theta}}\mathcal{L}_{\text{FM}}
&&\text{식 (3)}
\end{aligned}
\tag{8}
$$

같은 것은 기댓값이다. 표본 하나의 기울기 $2\mathbf{J}_{\boldsymbol{\theta}}^\top(\mathbf{v}_{\boldsymbol{\theta}}-\mathbf{u})$는 $(\mathbf{x}_t,t)$를 고정해도 공분산이 $4\mathbf{J}_{\boldsymbol{\theta}}^\top\operatorname{Cov}(\mathbf{u}\mid\mathbf{x}_t,t)\mathbf{J}_{\boldsymbol{\theta}}$만큼 남는다. 사후분포를 적분하지 않는 대가가 이 분산이다.

시간 표집 밀도를 $\omega(t)>0$으로 바꿔도 각 $t$에서 식 (6)이 따로 성립하므로 최소해 $\mathbf{v}$는 그대로다. 모델이 $\mathbf{v}$를 정확히 표현하지 못할 때는 $\omega$가 어느 시각의 오차를 먼저 줄일지를 바꾼다.

## 가우시안 잡음에서 속도와 스코어

$\mathbf{x}_0$가 표준 가우시안이고 $\mathbf{x}_1$과 독립이면 주변 속도는 스코어 $\mathbf{s}(\mathbf{x},t)=\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$로 쓸 수 있다. 주변 밀도의 기울기를 $p_t$로 나누면 식 (3)과 같은 사후평균이 나온다.

$$
\begin{aligned}
\mathbf{s}(\mathbf{x},t)
&=\int\nabla\log p_t(\mathbf{x}\mid\mathbf{x}_1)\,
p_t(\mathbf{x}_1\mid\mathbf{x})\,d\mathbf{x}_1\\
&=-\frac{\mathbf{x}-\alpha_t\mathbb{E}[\mathbf{x}_1\mid\mathbf{x}_t=\mathbf{x}]}
{\sigma_t^2}
\end{aligned}
\tag{9}
$$

$\alpha_t\neq0$이면 데이터의 사후평균에 대해 풀 수 있다. 이것이 [Tweedie 공식](/posts/math-score-matching/)이다.

$$
\mathbb{E}[\mathbf{x}_1\mid\mathbf{x}_t=\mathbf{x}]
=\frac{\mathbf{x}+\sigma_t^2\mathbf{s}(\mathbf{x},t)}{\alpha_t}
$$

식 (1)은 $\mathbf{x}_1$에 대해 일차식이므로 사후평균을 취하면 $\mathbf{x}_1$ 자리에 $\mathbb{E}[\mathbf{x}_1\mid\mathbf{x}_t=\mathbf{x}]$가 들어간다. 첫 항에는 Tweedie 공식을, 둘째 항에는 식 (9)에서 얻은 $\mathbf{x}-\alpha_t\mathbb{E}[\mathbf{x}_1\mid\mathbf{x}]=-\sigma_t^2\mathbf{s}$를 넣는다.

$$
\begin{aligned}
\mathbf{v}(\mathbf{x},t)
&=\dot\alpha_t\frac{\mathbf{x}+\sigma_t^2\mathbf{s}}{\alpha_t}
-\dot\sigma_t\sigma_t\mathbf{s}\\
&=\frac{\dot\alpha_t}{\alpha_t}\mathbf{x}
+\Bigl(\frac{\dot\alpha_t\sigma_t^2}{\alpha_t}
-\dot\sigma_t\sigma_t\Bigr)\mathbf{s}(\mathbf{x},t)
\end{aligned}
\tag{10}
$$

선형 경로에서는 $\dot\alpha_t=1$, $\dot\sigma_t=-1$이다. 스코어의 계수는 $(1-t)^2/t+(1-t)=\frac{1-t}{t}\bigl((1-t)+t\bigr)=\frac{1-t}{t}$로 줄어든다.

$$
\mathbf{v}(\mathbf{x},t)
=\frac{\mathbf{x}+(1-t)\,\mathbf{s}(\mathbf{x},t)}{t},
\qquad
\mathbf{s}(\mathbf{x},t)
=\frac{t\,\mathbf{v}(\mathbf{x},t)-\mathbf{x}}{1-t}
\tag{11}
$$

두 식은 $0<t<1$에서만 쓴다. $t=0$에서는 식 (11)이 $0/0$ 꼴이지만 속도는 멀쩡히 정의된다. $\mathbf{x}_t=\mathbf{x}_0$이고 $\mathbf{x}_1$은 이와 독립이므로 $\mathbf{v}(\mathbf{x},0)=\mathbb{E}[\mathbf{x}_1]-\mathbf{x}$다.

일반 스케줄에서 $\alpha_t>0$이면 식 (10)의 스코어 계수는 $c_t=\sigma_t^2\frac{d}{dt}\log(\alpha_t/\sigma_t)$로 묶인다. $c_t\neq0$인 시각에는 스코어를 알면 속도를 알고 그 역도 성립한다.

$0<t<1$에서 $\alpha_t>0$이고 $\alpha_t/\sigma_t$가 감소하지 않으면, 즉 $c_t\ge0$이면 플로우 매칭 ODE는 같은 $\alpha_t,\sigma_t$를 쓰는 확산 모델의 [확률 흐름 ODE](/posts/math-reverse-sde/)를 시간 방향만 뒤집어 쓴 것이다. 확산 시간을 $\tau=1-t$라 하고, 데이터에서 잡음으로 가는 SDE를 스칼라 계수 $f,g$로 $d\mathbf{x}=f\mathbf{x}\,d\tau+g\,d\mathbf{w}$라 두자. 조건부 평균의 계수가 $\alpha_t$, 분산이 $\sigma_t^2$가 되려면 $d\alpha_t/d\tau=f\alpha_t$와 $d\sigma_t^2/d\tau=2f\sigma_t^2+g^2$가 필요하다. $d/d\tau=-d/dt$를 넣어 풀면 두 계수가 정해진다.

$$
f=-\frac{\dot\alpha_t}{\alpha_t},
\qquad
g^2=2\Bigl(\frac{\dot\alpha_t\sigma_t^2}{\alpha_t}
-\dot\sigma_t\sigma_t\Bigr)=2c_t
$$

이 SDE의 확률 흐름 ODE에 대입하면 식 (10)의 부호를 뒤집은 속도가 나온다.

$$
\frac{d\mathbf{x}}{d\tau}
=f\mathbf{x}-\frac{1}{2}g^2\mathbf{s}
=-\frac{\dot\alpha_t}{\alpha_t}\mathbf{x}-c_t\mathbf{s}
=-\mathbf{v}(\mathbf{x},t)
$$

$\alpha_t/\sigma_t$가 감소하는 구간이 있으면 $g^2<0$이 되어 이런 SDE가 없다. 식 (10)은 그 구간에서도 성립한다. 선형 경로는 $\alpha_t/\sigma_t=t/(1-t)$가 증가하므로 조건을 만족하고 $g^2=2(1-t)/t$다.

$\mathbf{x}_0$가 가우시안이 아니면 식 (9)의 둘째 줄이 깨지므로 식 (10), (11)도 쓸 수 없다. 이때도 식 (5)와 (6)은 유효하다.

## 직선을 평균한 궤적이 휘는 이유

선형 경로에서 $\mathbf{y}=\mathbf{x}_1-\mathbf{x}_0$로 두면 쌍마다 가속도는 0이다. 주변 ODE의 해를 따라가면 가속도는 다음과 같다.

$$
\mathbf{a}(\mathbf{x},t)
=\frac{d}{dt}\mathbf{v}(\mathbf{x}(t),t)
=\partial_t\mathbf{v}+\mathbf{J}_{\mathbf{v}}\mathbf{v},
\qquad
\mathbf{J}_{\mathbf{v}}=\frac{\partial\mathbf{v}}{\partial\mathbf{x}}
$$

이 값을 조건부 분포로 표현한다. $\mathbb{E}\lVert\mathbf{y}\rVert^2<\infty$이고 $p_t>0$, $p_t$와 아래 조건부 모멘트가 연속 미분 가능하다고 하자. $\mathbf{M}=\mathbb{E}[\mathbf{y}\mathbf{y}^\top\mid\mathbf{x}_t=\mathbf{x}]$, $\boldsymbol{\Sigma}_t(\mathbf{x})=\operatorname{Cov}(\mathbf{y}\mid\mathbf{x}_t=\mathbf{x})$라 두면 $\mathbf{M}=\mathbf{v}\mathbf{v}^\top+\boldsymbol{\Sigma}_t$다.

식 (5)의 계산을 $h(\mathbf{x}_t)$ 대신 $h(\mathbf{x}_t)y_i$에 적용한다. $y_i$는 시간에 따라 변하지 않으므로 미분은 $h$에만 걸린다.

$$
\frac{d}{dt}\mathbb{E}[h(\mathbf{x}_t)y_i]
=\mathbb{E}\Bigl[\sum_j\partial_jh(\mathbf{x}_t)\,y_iy_j\Bigr]
=-\int h\sum_j\partial_j(p_tM_{ij})\,d\mathbf{x}
$$

좌변은 $\int h\,\partial_t(p_tv_i)\,d\mathbf{x}$이므로 $\partial_t(p_tv_i)=-\sum_j\partial_j(p_tM_{ij})$다. 양변을 각각 전개한다.

$$
\begin{aligned}
\partial_t(p_tv_i)
&=p_t\,\partial_tv_i-v_i\sum_j\partial_j(p_tv_j)
&&\text{식 (4)}\\
\sum_j\partial_j(p_tM_{ij})
&=v_i\sum_j\partial_j(p_tv_j)
+p_t\sum_jv_j\partial_jv_i
&&\text{곱 미분}\\
&\quad+\sum_j\partial_j(p_t\Sigma_{ij})
\end{aligned}
$$

두 식을 등식에 넣으면 $v_i\sum_j\partial_j(p_tv_j)$가 양쪽에서 지워진다. 남은 항을 $p_t$로 나누면 다음을 얻는다.

$$
a_i(\mathbf{x},t)
=-\frac{1}{p_t(\mathbf{x})}
\sum_j\partial_j\bigl(p_t(\mathbf{x})\,\Sigma_{t,ij}(\mathbf{x})\bigr)
\tag{12}
$$

가속도의 원천은 같은 위치를 지나는 직선들의 속도 공분산이다. 한 위치를 한 방향의 직선만 지나면 $\boldsymbol{\Sigma}_t=\mathbf{0}$이고 궤적은 등속 직선이다.

반대 방향도 확인할 수 있다. 식 (12)에 $\mathbf{x}$를 내적해 $p_t$로 적분하고, $p_t\boldsymbol{\Sigma}_t\mathbf{x}$가 무한대에서 경계 적분이 사라질 만큼 빨리 0으로 간다고 하자. 부분적분에서 $\partial_jx_i$는 $i=j$일 때만 1이다.

$$
\begin{aligned}
\mathbb{E}[\mathbf{x}_t\cdot\mathbf{a}(\mathbf{x}_t,t)]
&=-\int\sum_{i,j}x_i\,\partial_j(p_t\Sigma_{t,ij})\,d\mathbf{x}\\
&=\int p_t\operatorname{tr}\boldsymbol{\Sigma}_t\,d\mathbf{x}
=\mathbb{E}[\operatorname{tr}\boldsymbol{\Sigma}_t(\mathbf{x}_t)]
\end{aligned}
\tag{13}
$$

어떤 시각에 속도의 조건부 분산이 남아 있으면 그 시각의 가속도가 모든 곳에서 0일 수는 없다. 식 (13)의 우변을 시간으로 적분한 값이 식 (7)의 $C$다. 선형 경로에서 줄일 수 없는 학습 손실과 궤적의 휨은 같은 조건부 분산에서 나온다. $\alpha_t,\sigma_t$가 비선형이면 식 (12)에 $\mathbb{E}[\ddot{\mathbf{x}}_t\mid\mathbf{x}_t=\mathbf{x}]$가 더해진다.

1차원에서 $x_0,x_1$이 독립인 $\mathcal{N}(0,1)$이면 궤적을 끝까지 풀 수 있다. $s_t^2=\operatorname{Var}(x_t)=(1-t)^2+t^2$이고 $\operatorname{Cov}(x_1-x_0,x_t)=t-(1-t)=2t-1$이다. [가우시안의 조건부 평균](/posts/math-gaussian/)은 공분산을 분산으로 나눈 계수로 정해진다.

$$
v(x,t)=\frac{2t-1}{s_t^2}\,x=\frac{\dot s_t}{s_t}\,x
\quad\Longrightarrow\quad
x(t)=s_t\,x(0)
$$

두 번째 등호는 $\frac{d}{dt}s_t^2=2(2t-1)=2s_t\dot s_t$에서 나온다. $x(0)=1$에서 출발한 점은 $t=1/2$에 $\sqrt{1/2}\approx0.707107$까지 들어왔다가 $t=1$에 1로 돌아온다. 시작점과 끝점이 같은데도 중간에 움직인다. 이 ODE가 만든 쌍 $(x(0),x(1))$은 $x(1)=x(0)$이므로, 이 쌍을 다시 직선으로 이으면 속도가 0으로 일정하고 $\Sigma_t=0$이다. 결합을 바꾸면 휨이 사라진다는 reflow의 가장 단순한 예다. 비용이 작은 결합을 직접 구하는 문제는 [최적수송](/posts/math-optimal-transport/)에서 다룬다.

휨은 샘플러의 오차로 나타난다. 독립 결합에서 $t=0$부터 크기 1의 Euler 스텝을 한 번 밟으면 $\mathbf{x}+\mathbf{v}(\mathbf{x},0)=\mathbb{E}[\mathbf{x}_1]$이 되어 모든 잡음이 데이터 평균 한 점에 떨어진다. 스텝 수와 오차의 관계는 [샘플링 ODE의 수치해법](/posts/math-ode-solvers/)에 있다.

## 가이던스가 깨는 성질

조건 $y$(프롬프트나 클래스)를 준 주변 밀도를 $p_t(\mathbf{x}\mid y)$, 그 속도와 스코어를 $\mathbf{v}_y,\mathbf{s}_y$라 하자. $y$ 없이 얻은 것은 $p_t,\mathbf{v},\mathbf{s}$다. 분류기 없는 가이던스(classifier-free guidance, CFG)는 추론에서 두 예측을 섞는다.

$$
\tilde{\mathbf{v}}
=(1-w)\,\mathbf{v}+w\,\mathbf{v}_y
$$

$w=1$이면 조건부 속도 그대로다. 두 예측은 각각 식 (6)의 최소해이고 각자의 밀도와 식 (4)를 만족한다. 문제는 섞은 뒤에 생긴다.

첫째, $\tilde{\mathbf{v}}$는 사후평균이 아니다. $\mathbf{u}(\mathbf{x},t\mid\mathbf{x}_1)$이 $y$에 의존하지 않는 설정에서 $\tilde{\mathbf{v}}$가 각 $\mathbf{x}_1$에 주는 가중치는 다음과 같다.

$$
(1-w)\,p_t(\mathbf{x}_1\mid\mathbf{x})
+w\,p_t(\mathbf{x}_1\mid\mathbf{x},y)
$$

합은 1이지만 $w>1$이면 음수가 될 수 있다. 그래서 $\tilde{\mathbf{v}}$는 조건부 속도들의 볼록 껍질 밖으로 나갈 수 있다.

둘째, $\tilde{\mathbf{v}}$와 짝이 맞을 것처럼 보이는 밀도가 실제로는 맞지 않는다. 식 (11)은 스코어에 대해 일차식이고 $\mathbf{x}$의 계수 합이 1이므로, $\tilde{\mathbf{v}}$는 $\hat{\mathbf{s}}=(1-w)\mathbf{s}+w\mathbf{s}_y$를 식 (11)에 넣은 것과 같다. $\hat{\mathbf{s}}$는 다음 밀도의 스코어다.

$$
\hat p_t(\mathbf{x})
=\frac{p_t(\mathbf{x})^{1-w}\,p_t(\mathbf{x}\mid y)^{w}}{Z_t},
\qquad
Z_t=\int p_t(\mathbf{x})^{1-w}p_t(\mathbf{x}\mid y)^{w}\,d\mathbf{x}
$$

여기서 두 밀도는 양수이고 $Z_t$는 유한하며 $t$에 대해 미분 가능하다고 둔다. $\tilde{\mathbf{v}}$가 $\hat p_t$를 운반하는지는 식 (2)의 잔차로 판정한다.

$$
R_t(\mathbf{x})
=\partial_t\log\hat p_t+\nabla\cdot\tilde{\mathbf{v}}
+\tilde{\mathbf{v}}\cdot\hat{\mathbf{s}}
$$

$\log\hat p_t$를 미분하고 $p_t$와 $p_t(\cdot\mid y)$에 각각 식 (2)를 쓴다.

$$
\partial_t\log\hat p_t
=-\nabla\cdot\tilde{\mathbf{v}}
-(1-w)\,\mathbf{v}\cdot\mathbf{s}
-w\,\mathbf{v}_y\cdot\mathbf{s}_y
-\frac{d}{dt}\log Z_t
$$

$\boldsymbol{\delta}_v=\mathbf{v}_y-\mathbf{v}$, $\boldsymbol{\delta}_s=\mathbf{s}_y-\mathbf{s}$로 두면 $\tilde{\mathbf{v}}=\mathbf{v}+w\boldsymbol{\delta}_v$, $\hat{\mathbf{s}}=\mathbf{s}+w\boldsymbol{\delta}_s$다. 두 내적을 전개한다.

$$
\begin{aligned}
\tilde{\mathbf{v}}\cdot\hat{\mathbf{s}}
&=\mathbf{v}\cdot\mathbf{s}
+w(\mathbf{v}\cdot\boldsymbol{\delta}_s+\boldsymbol{\delta}_v\cdot\mathbf{s})
+w^2\boldsymbol{\delta}_v\cdot\boldsymbol{\delta}_s\\
(1-w)\mathbf{v}\cdot\mathbf{s}+w\mathbf{v}_y\cdot\mathbf{s}_y
&=\mathbf{v}\cdot\mathbf{s}
+w(\mathbf{v}\cdot\boldsymbol{\delta}_s+\boldsymbol{\delta}_v\cdot\mathbf{s})
+w\,\boldsymbol{\delta}_v\cdot\boldsymbol{\delta}_s
\end{aligned}
$$

빼면 $(w^2-w)\boldsymbol{\delta}_v\cdot\boldsymbol{\delta}_s$만 남는다. 식 (11)에서 $\boldsymbol{\delta}_v=\frac{1-t}{t}\boldsymbol{\delta}_s$이고, 베이즈 규칙에서 $p(y)$가 $\mathbf{x}$와 무관하므로 $\boldsymbol{\delta}_s=\nabla\log p_t(y\mid\mathbf{x})$다.

$$
R_t(\mathbf{x})
=w(w-1)\frac{1-t}{t}
\lVert\nabla_{\mathbf{x}}\log p_t(y\mid\mathbf{x})\rVert^2
-\frac{d}{dt}\log Z_t
\tag{14}
$$

$w=0$과 $w=1$에서는 $Z_t=1$이라 잔차가 0이다. 그 밖의 $w$에서 둘째 항은 $\mathbf{x}$와 무관하므로, $\lVert\nabla\log p_t(y\mid\mathbf{x})\rVert$가 위치에 따라 달라지면 상쇄할 수 없다. 이때 CFG의 ODE는 $\hat p_t$를 따라가지 않으며, 끝점 분포를 $p_{\text{data}}(\mathbf{x})^{1-w}p_{\text{data}}(\mathbf{x}\mid y)^{w}$에 비례한다고 말할 근거도 없다. ODE 자체는 여전히 어떤 분포를 만든다. 그 분포가 학습 목적이나 거듭제곱 밀도로 지정되지 않을 뿐이다.

학습 손실은 이 과정에서 바뀌지 않는다. 조건부 기댓값이라는 성질은 두 네트워크 출력에 남아 있고, 추론에서 상수 $w$로 외삽하는 순간 없어진다.

## 두 점 데이터로 따라가는 숫자

1차원에서 $x_1$이 $+1$과 $-1$을 확률 $1/2$씩 갖고 $x_0\sim\mathcal{N}(0,1)$이 독립이라고 하자. 선형 경로의 $t=1/2$, $x=1/2$에서 모든 양을 계산한다. 조건부 평균은 $tx_1=\pm1/2$, 조건부 분산은 $(1-t)^2=1/4$이다.

| $x_1$ | 지수 $-(x-tx_1)^2/(2(1-t)^2)$ | 지수함수 값 | 사후확률 | $u=(x_1-x)/(1-t)$ |
|---|---|---|---|---|
| $+1$ | $0$ | $1$ | $1/(1+e^{-2})=0.880797$ | $1$ |
| $-1$ | $-2$ | $0.135335$ | $0.119203$ | $-3$ |

**주변 속도.** 사후확률로 평균한다.

$$
v=0.880797\cdot1+0.119203\cdot(-3)=0.523188
$$

**스코어.** 데이터의 사후평균은 $0.880797-0.119203=0.761594$다. 식 (9)와 (11)에 차례로 넣는다.

$$
\begin{aligned}
s&=-\frac{0.5-0.5\cdot0.761594}{0.25}=-0.476812\\
v&=\frac{0.5+0.5\cdot(-0.476812)}{0.5}=0.523188
\end{aligned}
$$

**손실과 기울기.** 이 위치에서 모델이 $a=0$을 예측한다고 하자. 조건부 손실은 $0.880797\cdot1^2+0.119203\cdot3^2=1.953623$이다. 조건부 분산은 두 속도의 차이가 4이므로 $4^2\cdot0.880797\cdot0.119203=1.679897$이고, 주변 손실은 $0.523188^2=0.273726$이다. 둘의 합이 조건부 손실과 같다. $a$에 대한 기울기도 두 방법이 일치한다.

$$
\begin{aligned}
\text{조건부}&:\;0.880797\cdot2(0-1)+0.119203\cdot2(0+3)=-1.046377\\
\text{주변}&:\;2(0-0.523188)=-1.046377
\end{aligned}
$$

**가속도.** 두 사후확률의 비는 $e^{2tx/(1-t)^2}$이므로 이 예의 사후평균은 일반적으로 $m(x,t)=\tanh\bigl(tx/(1-t)^2\bigr)$이다. $x_1^2=1$이라 $\operatorname{Var}(x_1\mid x)=1-m^2$이고, $y=(x_1-x)/(1-t)$에서 다음을 얻는다.

$$
\Sigma_t=\frac{1-m^2}{(1-t)^2}=1.679897,
\qquad
\partial_xm=(1-m^2)\frac{t}{(1-t)^2}=0.839949
$$

$\partial_x\Sigma_t=-2m\,\partial_xm/(1-t)^2=-5.117600$이다. 식 (12)를 1차원에서 풀면 $a=-(s\Sigma_t+\partial_x\Sigma_t)$다.

$$
a=-(-0.476812\cdot1.679897-5.117600)=5.918595
$$

이 위치를 지나는 두 직선의 가속도는 모두 0인데 평균 궤적의 가속도는 0이 아니다.

**가이던스.** $y$를 "$x_1=+1$"이라는 조건으로 두면 $v_y=1$이다. $w=2$에서 $\tilde v=-0.523188+2=1.476812$다. 이 값은 $x_1=+1$에 $1.119203$, $x_1=-1$에 $-0.119203$의 가중치를 준 합이고, 조건부 속도의 범위 $[-3,1]$을 벗어난다. 식 (14)의 첫 항은 $s_y=0$에서 $2\cdot1\cdot0.476812^2=0.454699$다. 같은 시각의 $x=0$에서는 $s=0$, $s_y=2$라서 $2\cdot1\cdot2^2=8$이 된다. 위치마다 값이 다르므로 $\frac{d}{dt}\log Z_t$ 하나로 지울 수 없다.

다음 코드는 같은 예를 표본 평균, 유한차분으로 계산해 유도한 식과 비교한다.

```python
import numpy as np

rng = np.random.default_rng(0)
t, x, h = 0.5, 0.5, 1e-5

def density(x, t):
    s = 1.0 - t
    plus = np.exp(-((x - t) ** 2) / (2 * s**2))
    minus = np.exp(-((x + t) ** 2) / (2 * s**2))
    return (plus + minus) / (2 * s * np.sqrt(2 * np.pi))

def mean_x1(x, t):
    return np.tanh(t * x / (1.0 - t) ** 2)

def velocity(x, t):
    return (mean_x1(x, t) - x) / (1.0 - t)

def flux(x, t):
    return density(x, t) * velocity(x, t)

def spread(x, t):  # p_t * Sigma_t
    return density(x, t) * (1 - mean_x1(x, t) ** 2) / (1.0 - t) ** 2

# 표본: 위치 x 근처를 지나는 직선들의 속도를 평균한다
n = 2_000_000
x0 = rng.standard_normal(n)
x1 = rng.choice([-1.0, 1.0], size=n)
xt, y = (1 - t) * x0 + t * x1, x1 - x0
near = np.abs(xt - x) < 0.02

# 유한차분: 스코어, 연속방정식, 궤적을 따라간 가속도
score = (np.log(density(x + h, t)) - np.log(density(x - h, t))) / (2 * h)
g = np.linspace(-2.0, 2.0, 201)
dp_dt = (density(g, t + h) - density(g, t - h)) / (2 * h)
div = (flux(g + h, t) - flux(g - h, t)) / (2 * h)
v0 = velocity(x, t)
accel = (velocity(x + h * v0, t + h) - velocity(x - h * v0, t - h)) / (2 * h)
stress = -(spread(x + h, t) - spread(x - h, t)) / (2 * h) / density(x, t)

# 선형 모델 0.3 - 0.2 x 의 두 기울기
pred = 0.3 - 0.2 * xt
grad = lambda e: np.round([2 * e.mean(), 2 * (e * xt).mean()], 4)

print(f"v, posterior mean      : {v0:.6f}")
print(f"v, sample mean near x  : {y[near].mean():.6f}")
print(f"v, from score          : {(x + (1 - t) * score) / t:.6f}")
print(f"max continuity residual: {np.abs(dp_dt + div).max():.2e}")
print("grad CFM / grad FM     :", grad(pred - y), grad(pred - velocity(xt, t)))
print(f"acceleration / Eq. 12  : {accel:.6f} / {stress:.6f}")
```

```text
v, posterior mean      : 0.523188
v, sample mean near x  : 0.532744
v, from score          : 0.523188
max continuity residual: 1.16e-09
grad CFM / grad FM     : [ 0.5989 -0.1998] [ 0.5994 -0.1988]
acceleration / Eq. 12  : 5.918595 / 5.918595
```

표본 평균은 표본 오차와 구간 폭의 영향 안에서 사후평균과 일치한다. 스코어로 구한 속도와 식 (12)의 가속도는 유한차분 오차 안에서 직접 계산한 값과 같다. 두 기울기는 같은 $x_t$ 표본을 쓰므로, 차이는 표적 $y$에 남은 조건부 분산에서만 온다.

## 부호와 조건에서 틀리기 쉬운 곳

- **시간 방향.** 데이터를 $t=0$, 잡음을 $t=1$에 두는 표기에서는 선형 경로의 표적이 잡음에서 데이터를 뺀 값이다. 같은 위치에서 이 글의 $\mathbf{v}$와 부호가 반대이고 시간은 $1-t$로 바뀐다. 표적의 부호, 모델에 넣는 시간, 적분 방향을 함께 바꿔야 한다.
- **평균의 가중치.** 식 (3)의 가중치는 사후확률 $p_t(\mathbf{x}_1\mid\mathbf{x})$다. 위 예에서 $p_{\text{data}}$로 평균하면 $(1-3)/2=-1$이 되어 $0.523188$과 부호부터 다르고, 연속방정식도 만족하지 않는다.
- **표적과 입력의 짝.** $\mathbf{x}_1-\mathbf{x}_0$의 $\mathbf{x}_0$는 $\mathbf{x}_t$를 만든 바로 그 표본이어야 한다. 새로 뽑은 잡음을 넣으면 최소해가 $\mathbb{E}[\mathbf{x}_1\mid\mathbf{x}_t=\mathbf{x}]-\mathbb{E}[\mathbf{x}_0]$로 바뀐다.
- **손실의 종류.** 조건부 기댓값이 나오는 이유는 제곱 손실이다. 절댓값 손실의 최소해는 조건부 중앙값이며, 위 예에서는 사후확률이 절반을 넘는 $+1$ 쪽 속도인 $1$이다. 이 값에는 식 (4)의 논증이 적용되지 않는다.
- **손실의 바닥.** $\mathcal{L}_{\text{CFM}}$의 최솟값은 0이 아니라 $C$다. 결합이나 $\alpha_t,\sigma_t$를 바꾸면 $C$도 바뀌므로, 설정이 다른 두 모델의 손실값으로 $\mathbf{v}$에 대한 근사 오차를 비교할 수 없다.
- **스코어 변환의 조건.** 식 (11)은 $\mathbf{x}_0$가 표준 가우시안이고 $\mathbf{x}_1$과 독립일 때의 식이다. reflow로 만든 쌍은 독립이 아니므로 이 변환을 그대로 쓸 수 없다.
- **가이던스 계수.** $\mathbf{v}_y+w'(\mathbf{v}_y-\mathbf{v})$로 적는 표기에서는 $w'=0$이 가이던스가 없는 경우이고 $w=1+w'$다.

## 리뷰에서 이 식이 놓인 자리

- [Flow Matching for Generative Modeling](/posts/flow-matching/): 식 (8)이 주변 벡터장의 사후평균 정의이고, 식 (9)의 조건부 손실에 식 (20)의 조건부 OT 경로를 넣어 식 (23)의 회귀 표적 $x_1-(1-\sigma_{\min})x_0$를 얻는다.
- [Rectified Flow](/posts/rectified-flow/): 식 (2)가 $\mathbb{E}[X_1-X_0\mid X_t=x]$를 최적해로 제시하고, 식 (D1)과 (D2)가 조건부 분산 분해를, 식 (12)가 시험함수로 주변분포 보존을 보이는 출발점을 적는다.
- [Scaling Rectified Flow Transformers](/posts/sd3/): 식 (24)–(26)이 주변 벡터장의 연속방정식을, 식 (27)–(33)이 두 손실이 상수만큼 다르다는 사실을 전개하며, $t=0$이 데이터인 반대 방향의 시간을 쓴다.
- [An Introduction to Flow Matching and Diffusion Models](/posts/introduction-to-flow-matching-and-diffusion-mode/): 정리 9와 12가 주변 벡터장과 손실 관계를, 식 (41)–(42)가 이 글의 식 (10)에 해당하는 속도와 스코어의 변환을 주고, 이 변환으로 CFG의 두 속도 차이를 $\nabla_x\log p_t(y\mid x)$에 연결한다.
- [Flow Matching Guide and Code](/posts/flow-matching-guide-and-code/): 식 (4.8)–(4.10)과 정리 3이 일반 조건 변수에 대한 주변화와 그 정칙성 조건을 정리하고, 정리 6이 아핀 경로에서 조건부 평균 속도가 경로를 생성하는 조건을 다룬다.

## 참고문헌

- Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu 외, *Flow Matching for Generative Modeling*, arXiv 2022. <https://arxiv.org/abs/2210.02747>
- Xingchao Liu, Chengyue Gong, Qiang Liu, *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*, arXiv 2022. <https://arxiv.org/abs/2209.03003>
- Yaron Lipman, Marton Havasi, Peter Holderrieth 외, *Flow Matching Guide and Code*, arXiv 2024. <https://arxiv.org/abs/2412.06264>
