---
title: "스코어 함수와 Tweedie 공식, 디노이징 스코어 매칭"
date: 2026-12-27 09:11:00 +0900
categories:
  - AI
  - Math
tags: [math, score-matching, denoising, tweedie, diffusion]
description: "정규화 상수 없이 밀도를 다루는 score의 정의에서 출발해 score matching, 디노이징 손실의 등가성, Tweedie 공식, 예측 변환표를 단계별로 유도한다."
permalink: /posts/math-score-matching/
math: true
---

[DDPM 리뷰](/posts/ddpm/)에는 노이즈를 맞히도록 학습한 네트워크를 $-\sqrt{1-\bar\alpha_t}$로 나눠 score로 읽는 대목이 있다. 학습할 때 쓰는 표적은 원본 $\mathbf{x}_0$를 알고 있을 때의 조건부 score인데, 생성에 필요한 것은 $\mathbf{x}_0$를 모르는 주변분포의 score다. 둘은 다른 함수다. 그런데도 앞의 것을 회귀하면 뒤의 것이 나온다.

[DPS 리뷰](/posts/diffusion-posterior-sampling/)에서는 같은 score로 원본의 조건부 평균 $\hat{\mathbf{x}}_0$를 한 번에 계산한다. 두 식은 모두 가우시안 노이즈를 섞은 분포를 미분한 결과에서 나온다. 아래에서는 score의 정의부터 두 식까지 차례로 유도하고, 노이즈·원본·속도·score 예측을 서로 바꾸는 표로 정리한다.

## 정규화 상수를 지우는 기울기

$\mathbb{R}^d$ 전체에서 양수이고 연속 미분 가능한 밀도 $p$에 대해, **score**(스코어)는 로그밀도를 입력으로 미분한 벡터장이다.

$$
\mathbf{s}(\mathbf{x})=\nabla_{\mathbf{x}}\log p(\mathbf{x})
=\frac{\nabla_{\mathbf{x}}p(\mathbf{x})}{p(\mathbf{x})}
$$

$p(\mathbf{x})$로 나누므로 $p(\mathbf{x})>0$인 곳에서만 정의된다. 방향은 현재 위치에서 로그밀도가 가장 빠르게 커지는 쪽이다.

score가 유용한 이유는 정규화 상수가 사라지기 때문이다. $p(\mathbf{x})=\tilde p(\mathbf{x})/Z$이고 $Z=\int\tilde p(\mathbf{x})\,d\mathbf{x}$가 유한한 양수라고 하자.

$$
\begin{aligned}
\nabla_{\mathbf{x}}\log p(\mathbf{x})
&=\nabla_{\mathbf{x}}\left[\log\tilde p(\mathbf{x})-\log Z\right]
&&\text{(로그의 성질)}\\
&=\nabla_{\mathbf{x}}\log\tilde p(\mathbf{x})
&&\text{(}Z\text{는 상수)}
\end{aligned}
$$

고차원에서 계산하기 어려운 적분 $Z$를 몰라도 score는 구할 수 있다. 가우시안 $\mathcal{N}(\boldsymbol{\mu},\boldsymbol{\Sigma})$에서는 지수의 이차식만 미분하면 된다. $\boldsymbol{\Sigma}$가 양의 정부호일 때 결과는 다음과 같다.

$$
\nabla_{\mathbf{x}}\log\mathcal{N}(\mathbf{x};\boldsymbol{\mu},\boldsymbol{\Sigma})
=-\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})
\tag{1}
$$

상수를 지웠다고 밀도의 정보를 잃은 것은 아니다. $p$가 $\mathbb{R}^d$ 전체에서 양수이면 원점에서 $\mathbf{x}$까지 직선을 따라 score를 적분해 로그밀도의 차이를 되찾는다.

$$
\log p(\mathbf{x})-\log p(\mathbf{0})
=\int_0^1\mathbf{s}(\tau\mathbf{x})^\top\mathbf{x}\,d\tau
$$

남은 상수 $\log p(\mathbf{0})$는 적분이 1이라는 조건으로 정해진다. 지지집합이 서로 떨어진 두 조각이면 조각 사이를 잇는 적분 경로가 없으므로 두 조각의 상대적인 비중은 score만으로 정해지지 않는다.

## 부분적분으로 모르는 score를 없애기

모델 $\mathbf{s}_{\boldsymbol{\theta}}$를 데이터 분포 $p$의 score에 맞추는 직접적인 목적함수는 제곱오차다. 이것을 명시적 score matching(explicit score matching, ESM)이라 부른다.

$$
J_{\mathrm{ESM}}(\boldsymbol{\theta})
=\frac12\mathbb{E}_{p}\left[
\lVert\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})
-\mathbf{s}(\mathbf{x})\rVert^2\right]
$$

표본만 있으면 $\mathbf{s}(\mathbf{x})$를 알 수 없어 그대로는 계산하지 못한다. 제곱을 전개해 어느 항이 문제인지 본다.

$$
\begin{aligned}
J_{\mathrm{ESM}}(\boldsymbol{\theta})
={}&\frac12\mathbb{E}_p\lVert\mathbf{s}_{\boldsymbol{\theta}}\rVert^2
-\mathbb{E}_p\left[\mathbf{s}_{\boldsymbol{\theta}}^\top\mathbf{s}\right]
+\frac12\mathbb{E}_p\lVert\mathbf{s}\rVert^2
\end{aligned}
$$

첫 항은 표본으로 계산된다. 셋째 항은 $\boldsymbol{\theta}$와 무관하다. 교차항만 처리하면 된다. 다음을 가정한다.

- $p$는 양수이고 연속 미분 가능하며, $\mathbf{s}_{\boldsymbol{\theta}}$는 $\mathbf{x}$에 대해 연속 미분 가능하다.
- $\mathbb{E}_p\lVert\mathbf{s}_{\boldsymbol{\theta}}\rVert^2$, $\mathbb{E}_p\lVert\mathbf{s}\rVert^2$, $\mathbb{E}_p\lvert\partial_i s_{\boldsymbol{\theta},i}\rvert$가 유한하다.
- 각 좌표 $x_i\to\pm\infty$에서 $p(\mathbf{x})\,s_{\boldsymbol{\theta},i}(\mathbf{x})\to0$이다.

둘째 조건과 코시-슈바르츠 부등식에서 $p\,s_{\boldsymbol{\theta},i}s_i$가 적분 가능하므로 좌표별로 나눠 적분할 수 있다. $\mathbf{x}_{\setminus i}$는 $i$번째를 뺀 나머지 좌표다.

$$
\begin{aligned}
\mathbb{E}_p[s_{\boldsymbol{\theta},i}\,s_i]
&=\int p\,s_{\boldsymbol{\theta},i}\,\partial_i\log p\,d\mathbf{x}
&&\text{(정의)}\\
&=\int s_{\boldsymbol{\theta},i}\,\partial_i p\,d\mathbf{x}
&&\text{(}p\,\partial_i\log p=\partial_i p\text{)}\\
&=\int\Big[s_{\boldsymbol{\theta},i}\,p\Big]_{x_i=-\infty}^{x_i=\infty}
d\mathbf{x}_{\setminus i}
-\int p\,\partial_i s_{\boldsymbol{\theta},i}\,d\mathbf{x}
&&\text{(부분적분)}\\
&=-\mathbb{E}_p[\partial_i s_{\boldsymbol{\theta},i}]
&&\text{(경계항 0)}
\end{aligned}
$$

$i=1,\dots,d$에 대해 더하면 $\sum_i\partial_i s_{\boldsymbol{\theta},i}=\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$이고, 이는 야코비안의 대각합이다. 교차항 앞의 음수와 부분적분의 음수가 상쇄되어 다음 관계를 얻는다.

$$
J_{\mathrm{ESM}}(\boldsymbol{\theta})
=\underbrace{\mathbb{E}_p\left[
\frac12\lVert\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\rVert^2
+\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})
\right]}_{J_{\mathrm{ISM}}(\boldsymbol{\theta})}
+\frac12\mathbb{E}_p\lVert\mathbf{s}\rVert^2
\tag{2}
$$

$J_{\mathrm{ISM}}$이 암묵적 score matching(implicit score matching, ISM) 목적함수다. 데이터의 score가 식에서 사라졌고, 두 목적함수의 차이는 $\boldsymbol{\theta}$와 무관하다. $J_{\mathrm{ISM}}$은 제곱오차에서 상수를 뺀 값이라 음수가 될 수 있다.

1차원 모델 $s(x)=-\lambda(x-m)$으로 작동을 확인한다. 도함수는 $-\lambda$이므로 목적함수는 다음과 같다.

$$
J_{\mathrm{ISM}}(m,\lambda)
=\frac{\lambda^2}{2}\mathbb{E}_p[(x-m)^2]-\lambda
$$

$\lambda\neq0$이면 $m$에 대한 최소는 $m=\mathbb{E}_p[x]$다. 그 $m$에서 $\lambda$로 미분하면 $\lambda\operatorname{Var}(x)-1=0$이므로 $\lambda=1/\operatorname{Var}(x)$다. $p$가 가우시안이 아니어도 분산이 유한한 양수이고 경계 조건이 맞으면, 밀도를 모른 채 평균과 분산에 맞는 가우시안 score를 얻는다.

경계 조건은 장식이 아니다. $x\ge0$의 지수분포 $p(x)=e^{-x}$에서 score는 $-1$이다. 상수 모델 $s_\theta(x)=-\theta$를 쓰면 $J_{\mathrm{ESM}}=\frac12(\theta-1)^2$이고 최소해는 $\theta=1$이다. 반면 도함수가 0이므로 $J_{\mathrm{ISM}}=\frac12\theta^2$이고 최소해는 $\theta=0$이다. $x=0$에서 $p(0)s_\theta(0)=-\theta$가 0이 아니어서 버린 경계항이 답을 바꿨다.

식 (2)의 다른 부담은 계산량이다. $\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$를 정확히 구하려면 야코비안의 대각 성분 $d$개가 필요하고, 자동 미분으로는 좌표마다 한 번씩 다시 미분한다. 무작위 방향으로 이 대각합을 추정하는 방법은 [Hutchinson 대각합 추정](/posts/math-change-of-variables/)에서 다룬다. 다음 절은 대각합 자체를 없애는 길이다.

## 조건부 score를 회귀해도 되는 이유

원본에 가우시안 노이즈를 섞는다.

$$
\mathbf{x}_t=\alpha_t\mathbf{x}_0+\sigma_t\boldsymbol{\epsilon},
\qquad
q_t(\mathbf{x}\mid\mathbf{x}_0)
=\mathcal{N}(\mathbf{x};\alpha_t\mathbf{x}_0,\sigma_t^2\mathbf{I})
$$

$\mathbf{x}_0\sim p_{\text{data}}$와 $\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$는 독립이고 $\sigma_t>0$이다. DDPM의 $\bar\alpha_t$는 여기서 $\alpha_t^2$, $1-\bar\alpha_t$는 $\sigma_t^2$다. 조건부 score는 식 (1)에서 바로 나온다.

$$
\mathbf{u}
:=\nabla_{\mathbf{x}_t}\log q_t(\mathbf{x}_t\mid\mathbf{x}_0)
=-\frac{\mathbf{x}_t-\alpha_t\mathbf{x}_0}{\sigma_t^2}
=-\frac{\boldsymbol{\epsilon}}{\sigma_t}
\tag{3}
$$

마지막 등호는 $\mathbf{x}_t-\alpha_t\mathbf{x}_0=\sigma_t\boldsymbol{\epsilon}$을 넣은 것이다.

### 주변 score는 조건부 score의 사후 평균이다

주변밀도는 $p_t(\mathbf{x})=\int p_{\text{data}}(\mathbf{x}_0)q_t(\mathbf{x}\mid\mathbf{x}_0)\,d\mathbf{x}_0$다. 이것을 미분하려면 미분과 적분의 순서를 바꿔야 한다. $r=\lVert\mathbf{x}-\alpha_t\mathbf{x}_0\rVert$라 두면 $r\,e^{-r^2/(2\sigma_t^2)}$는 $r=\sigma_t$에서 최대이므로 다음 상한이 있다.

$$
\lVert\nabla_{\mathbf{x}}q_t(\mathbf{x}\mid\mathbf{x}_0)\rVert
=\frac{r}{\sigma_t^2}\,q_t(\mathbf{x}\mid\mathbf{x}_0)
\le\frac{e^{-1/2}}{\sigma_t(2\pi\sigma_t^2)^{d/2}}
$$

상한이 $\mathbf{x}$와 $\mathbf{x}_0$에 무관하므로 지배수렴 정리로 순서를 바꿀 수 있다. 데이터가 밀도를 갖지 않고 몇 개의 점에 몰려 있어도 적분을 $\mathbf{x}_0$에 대한 기댓값으로 바꿔 읽으면 같은 논증이 성립한다.

$$
\begin{aligned}
\nabla p_t(\mathbf{x})
&=\int p_{\text{data}}(\mathbf{x}_0)\,
\nabla_{\mathbf{x}}q_t(\mathbf{x}\mid\mathbf{x}_0)\,d\mathbf{x}_0
&&\text{(순서 교환)}\\
&=\int p_{\text{data}}(\mathbf{x}_0)\,q_t(\mathbf{x}\mid\mathbf{x}_0)\,
\nabla_{\mathbf{x}}\log q_t\,d\mathbf{x}_0
&&\text{(}\nabla q=q\nabla\log q\text{)}
\end{aligned}
$$

$\sigma_t>0$이면 $p_t(\mathbf{x})$는 모든 $\mathbf{x}$에서 양수다. 양변을 $p_t(\mathbf{x})$로 나누면 베이즈 정리로 $p_{\text{data}}(\mathbf{x}_0)q_t(\mathbf{x}\mid\mathbf{x}_0)/p_t(\mathbf{x})$가 사후분포 $p(\mathbf{x}_0\mid\mathbf{x}_t=\mathbf{x})$가 된다.

$$
\mathbf{s}(\mathbf{x},t)
=\nabla_{\mathbf{x}}\log p_t(\mathbf{x})
=\mathbb{E}\left[\mathbf{u}\mid\mathbf{x}_t=\mathbf{x}\right]
\tag{4}
$$

### 두 손실의 차이는 상수다

디노이징 score matching(denoising score matching, DSM)은 조건부 score를 표적으로 쓴다. 한 시각 $t$에서 두 손실을 나란히 적는다.

$$
\begin{aligned}
J_{\mathrm{DSM}}(\boldsymbol{\theta})
&=\frac12\mathbb{E}_{\mathbf{x}_0,\boldsymbol{\epsilon}}\left[
\lVert\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t,t)-\mathbf{u}\rVert^2
\right]\\
J_{\mathrm{ESM},t}(\boldsymbol{\theta})
&=\frac12\mathbb{E}_{p_t}\left[
\lVert\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t,t)
-\mathbf{s}(\mathbf{x}_t,t)\rVert^2\right]
\end{aligned}
$$

$\mathbb{E}\lVert\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t,t)\rVert^2<\infty$를 가정한다. 식 (3)에서 $\mathbb{E}\lVert\mathbf{u}\rVert^2=\mathbb{E}\lVert\boldsymbol{\epsilon}\rVert^2/\sigma_t^2=d/\sigma_t^2$이므로 유한하고, 식 (4)와 옌센 부등식에서 $\mathbb{E}\lVert\mathbf{s}\rVert^2\le d/\sigma_t^2$다. 따라서 전개한 모든 항이 유한하다.

두 손실의 첫 항 $\frac12\mathbb{E}\lVert\mathbf{s}_{\boldsymbol{\theta}}\rVert^2$은 같다. 교차항을 비교한다.

$$
\begin{aligned}
\mathbb{E}\left[\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t,t)^\top\mathbf{u}\right]
&=\mathbb{E}\left[\mathbb{E}\left[
\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t,t)^\top\mathbf{u}
\mid\mathbf{x}_t\right]\right]
&&\text{(반복 기댓값)}\\
&=\mathbb{E}\left[
\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t,t)^\top
\mathbb{E}[\mathbf{u}\mid\mathbf{x}_t]\right]
&&\text{(}\mathbf{x}_t\text{의 함수)}\\
&=\mathbb{E}_{p_t}\left[
\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t,t)^\top
\mathbf{s}(\mathbf{x}_t,t)\right]
&&\text{(식 (4))}
\end{aligned}
$$

교차항도 같으므로 차이는 마지막 제곱항에만 남는다.

$$
J_{\mathrm{DSM}}(\boldsymbol{\theta})-J_{\mathrm{ESM},t}(\boldsymbol{\theta})
=\frac12\left(\frac{d}{\sigma_t^2}
-\mathbb{E}_{p_t}\lVert\mathbf{s}(\mathbf{x}_t,t)\rVert^2\right)
\tag{5}
$$

오른쪽에는 $\boldsymbol{\theta}$가 없다. 그래서 두 손실은 기울기가 같고, 모델이 참 score를 표현하지 못하는 제한된 함수족이어도 최소해의 집합이 같다. 모델이 참 score를 표현할 수 있으면 최소해는 $p_t$에 대해 거의 모든 점에서 $\mathbf{s}(\mathbf{x},t)$다. 이 증명은 부분적분을 쓰지 않으므로 식 (2)의 경계 조건이 필요 없고, 야코비안의 대각합도 나오지 않는다.

식 (5)의 상수는 뜻이 있다. 위 교차항 계산에서 $\mathbf{s}_{\boldsymbol{\theta}}$ 자리에 $\mathbf{s}$를 넣으면 $\mathbb{E}[\mathbf{s}^\top\mathbf{u}]=\mathbb{E}\lVert\mathbf{s}\rVert^2$이고, 따라서 상수는 $\frac12\mathbb{E}\lVert\mathbf{u}-\mathbf{s}\rVert^2$와 같다. 같은 $\mathbf{x}_t$를 만들 수 있는 원본이 여럿이라 생기는 표적의 분산이다. 참 score를 정확히 맞혀도 DSM 손실에는 이만큼이 남는다.

### 노이즈 회귀로 바꿔 쓰기

$\mathbf{s}_{\boldsymbol{\theta}}=-\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma_t$로 모델을 다시 매개변수화하고 식 (3)을 넣는다.

$$
\lVert\mathbf{s}_{\boldsymbol{\theta}}-\mathbf{u}\rVert^2
=\left\lVert
-\frac{\boldsymbol{\epsilon}_{\boldsymbol{\theta}}}{\sigma_t}
+\frac{\boldsymbol{\epsilon}}{\sigma_t}\right\rVert^2
=\frac{1}{\sigma_t^2}
\lVert\boldsymbol{\epsilon}_{\boldsymbol{\theta}}-\boldsymbol{\epsilon}\rVert^2
$$

시각별 가중치 $\lambda(t)=\sigma_t^2$을 곱하면 계수가 없어지고 노이즈 제곱오차만 남는다. $\lambda(t)>0$인 가중 평균에서도 식 (5)의 차이는 $\boldsymbol{\theta}$와 무관하다. 네트워크가 모든 시각의 score를 동시에 표현할 수 있으면 $\lambda$는 최소해를 바꾸지 않는다. 표현력이 부족하면 어느 시각의 오차를 먼저 줄일지를 $\lambda$가 정한다.

## Tweedie 공식: 사후 평균과 공분산

식 (4)에 식 (3)의 가운데 표현을 넣는다. $\mathbf{x}_t=\mathbf{x}$가 주어졌으므로 $\mathbf{x}$는 기댓값 밖으로 나온다.

$$
\mathbf{s}(\mathbf{x},t)
=-\frac{\mathbf{x}-\alpha_t\,\mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t=\mathbf{x}]}
{\sigma_t^2}
$$

$\alpha_t\neq0$일 때 조건부 평균에 대해 풀면 Tweedie 공식의 평균 부분이 된다.

$$
\hat{\mathbf{x}}_0(\mathbf{x},t)
:=\mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t=\mathbf{x}]
=\frac{\mathbf{x}+\sigma_t^2\,\mathbf{s}(\mathbf{x},t)}{\alpha_t}
\tag{6}
$$

사전분포 $p_{\text{data}}$를 몰라도 주변분포의 score만 알면 사후 평균이 나온다. 필요한 조건은 노이즈가 가우시안이고 $\sigma_t>0$, $\alpha_t\neq0$이라는 것이다. 이때 고정된 $\mathbf{x}$에서 $\lVert\mathbf{x}_0\rVert^k q_t(\mathbf{x}\mid\mathbf{x}_0)$가 $\mathbf{x}_0$에 대해 유계이므로 사후 적률은 데이터 분포와 무관하게 유한하다. 노이즈 공분산이 등방이 아닌 양의 정부호 행렬 $\mathbf{C}_t$이면 같은 계산으로 $\alpha_t\hat{\mathbf{x}}_0=\mathbf{x}+\mathbf{C}_t\mathbf{s}$를 얻는다.

공분산은 $\hat{\mathbf{x}}_0$를 $\mathbf{x}$로 한 번 더 미분해서 얻는다. $\hat x_{0,i}$를 분수로 쓰고 몫의 미분을 적용한다. 적분과 미분의 순서 교환은 $x_{0,i}\nabla_{\mathbf{x}}q_t$가 $\mathbf{x}$의 유계 영역에서 고르게 유계라는 사실로 정당화된다.

$$
\begin{aligned}
\hat x_{0,i}(\mathbf{x})
&=\frac{1}{p_t}\int x_{0,i}\,p_{\text{data}}\,q_t\,d\mathbf{x}_0\\
\frac{\partial\hat x_{0,i}}{\partial x_j}
&=\frac{1}{p_t}\int x_{0,i}\,p_{\text{data}}\,q_t\,u_j\,d\mathbf{x}_0
-\hat x_{0,i}\,\frac{\partial_j p_t}{p_t}
&&\text{(몫의 미분)}\\
&=\mathbb{E}[x_{0,i}u_j\mid\mathbf{x}]
-\hat x_{0,i}\,s_j
&&\text{(베이즈 정리)}\\
&=\operatorname{Cov}(x_{0,i},u_j\mid\mathbf{x})
&&\text{(}s_j=\mathbb{E}[u_j\mid\mathbf{x}]\text{)}\\
&=\frac{\alpha_t}{\sigma_t^2}
\operatorname{Cov}(x_{0,i},x_{0,j}\mid\mathbf{x})
&&\text{(식 (3))}
\end{aligned}
$$

마지막 줄은 $u_j=(\alpha_t x_{0,j}-x_j)/\sigma_t^2$에서 $x_j$가 조건부 상수라 공분산에 기여하지 않는다는 사실을 썼다. 한편 식 (6)을 직접 미분하면 야코비안은 $(\mathbf{I}+\sigma_t^2\nabla^2\log p_t)/\alpha_t$다. 두 표현을 같게 놓고 $\sigma_t^2/\alpha_t$를 곱한다.

$$
\operatorname{Cov}[\mathbf{x}_0\mid\mathbf{x}_t=\mathbf{x}]
=\frac{\sigma_t^2}{\alpha_t}\mathbf{J}_{\hat{\mathbf{x}}_0}
=\frac{\sigma_t^2}{\alpha_t^2}
\left(\mathbf{I}+\sigma_t^2\nabla^2_{\mathbf{x}}\log p_t(\mathbf{x})\right)
\tag{7}
$$

평균에는 score가, 공분산에는 score의 야코비안이 들어간다. 디노이저 $\hat{\mathbf{x}}_0$의 입력 야코비안에 $\sigma_t^2/\alpha_t$를 곱하면 복원의 조건부 공분산이 된다. 공분산은 양의 준정부호이므로 $\nabla^2\log p_t\succeq-\mathbf{I}/\sigma_t^2$라는 하한도 따라온다.

1차원 가우시안 사전분포 $x_0\sim\mathcal{N}(\mu,v)$로 식 (6)을 점검한다. $p_t=\mathcal{N}(\alpha_t\mu,S)$이고 $S=\alpha_t^2v+\sigma_t^2$이므로 score는 $-(x-\alpha_t\mu)/S$다.

$$
\begin{aligned}
\hat x_0
&=\frac{1}{\alpha_t}\left(x-\frac{\sigma_t^2(x-\alpha_t\mu)}{S}\right)
&&\text{(식 (6))}\\
&=\frac{(S-\sigma_t^2)x+\alpha_t\sigma_t^2\mu}{\alpha_t S}
&&\text{(통분)}\\
&=\frac{\alpha_t v\,x+\sigma_t^2\mu}{\alpha_t^2v+\sigma_t^2}
&&\text{(}S-\sigma_t^2=\alpha_t^2v\text{)}
\end{aligned}
$$

[가우시안의 조건부 분포](/posts/math-gaussian/) 공식이 주는 사후 평균 $\mu+\alpha_t v(x-\alpha_t\mu)/S$를 통분한 것과 같다. 이처럼 $\hat x_0$가 $x$의 일차식이 되는 것은 사전분포가 가우시안일 때의 모습이고, 일반적인 데이터에서는 비선형 함수다.

## 노이즈, 원본, 속도, score 사이의 변환

$\hat{\boldsymbol{\epsilon}}=\mathbb{E}[\boldsymbol{\epsilon}\mid\mathbf{x}_t=\mathbf{x}]$라 두자. 식 (3)과 (4)에서 $\mathbf{s}=-\hat{\boldsymbol{\epsilon}}/\sigma_t$다. 또 $\mathbf{x}_t=\alpha_t\mathbf{x}_0+\sigma_t\boldsymbol{\epsilon}$의 양변에 조건부 기댓값을 취하면 $\mathbf{x}=\alpha_t\hat{\mathbf{x}}_0+\sigma_t\hat{\boldsymbol{\epsilon}}$이다.

속도는 $\mathbf{x}_0$와 $\boldsymbol{\epsilon}$을 고정하고 시간으로 미분한 값의 조건부 기댓값이다. $\alpha_t$와 $\sigma_t$가 미분 가능하다고 하고 점으로 시간 미분을 적는다.

$$
\mathbf{v}(\mathbf{x},t)
=\mathbb{E}[\dot\alpha_t\mathbf{x}_0+\dot\sigma_t\boldsymbol{\epsilon}
\mid\mathbf{x}_t=\mathbf{x}]
=\dot\alpha_t\hat{\mathbf{x}}_0+\dot\sigma_t\hat{\boldsymbol{\epsilon}}
$$

두 관계식을 묶으면 $(\hat{\mathbf{x}}_0,\hat{\boldsymbol{\epsilon}})$에 대한 연립일차방정식이다.

$$
\begin{pmatrix}\mathbf{x}\\ \mathbf{v}\end{pmatrix}
=\begin{pmatrix}\alpha_t\mathbf{I}&\sigma_t\mathbf{I}\\
\dot\alpha_t\mathbf{I}&\dot\sigma_t\mathbf{I}\end{pmatrix}
\begin{pmatrix}\hat{\mathbf{x}}_0\\ \hat{\boldsymbol{\epsilon}}\end{pmatrix},
\qquad
W_t=\alpha_t\dot\sigma_t-\sigma_t\dot\alpha_t
$$

$W_t$는 $2\times2$ 계수의 행렬식이다. $\alpha_t\neq0$이면 $W_t=\alpha_t^2\,\frac{d}{dt}(\sigma_t/\alpha_t)$이므로, 노이즈 대 신호 비의 시간 미분이 0이 아닌 시각에서 속도로부터 나머지를 되찾을 수 있다. $2\times2$ 역행렬을 적용하면 속도 행이 나오고, 다른 행은 $\mathbf{x}=\alpha_t\hat{\mathbf{x}}_0+\sigma_t\hat{\boldsymbol{\epsilon}}$으로 한 변수를 소거해 얻는다. 아래 표에서는 첨자 $t$를 생략한다.

| 아는 값 | 원본 $\hat{\mathbf{x}}_0$ | 노이즈 $\hat{\boldsymbol{\epsilon}}$ | score $\mathbf{s}$ | 속도 $\mathbf{v}$ |
|---|---|---|---|---|
| $\hat{\mathbf{x}}_0$ | 그대로 | $(\mathbf{x}-\alpha\hat{\mathbf{x}}_0)/\sigma$ | $(\alpha\hat{\mathbf{x}}_0-\mathbf{x})/\sigma^2$ | $(\dot\sigma\mathbf{x}-W\hat{\mathbf{x}}_0)/\sigma$ |
| $\hat{\boldsymbol{\epsilon}}$ | $(\mathbf{x}-\sigma\hat{\boldsymbol{\epsilon}})/\alpha$ | 그대로 | $-\hat{\boldsymbol{\epsilon}}/\sigma$ | $(\dot\alpha\mathbf{x}+W\hat{\boldsymbol{\epsilon}})/\alpha$ |
| $\mathbf{s}$ | $(\mathbf{x}+\sigma^2\mathbf{s})/\alpha$ | $-\sigma\mathbf{s}$ | 그대로 | $(\dot\alpha\mathbf{x}-\sigma W\mathbf{s})/\alpha$ |
| $\mathbf{v}$ | $(\dot\sigma\mathbf{x}-\sigma\mathbf{v})/W$ | $(\alpha\mathbf{v}-\dot\alpha\mathbf{x})/W$ | $(\dot\alpha\mathbf{x}-\alpha\mathbf{v})/(\sigma W)$ | 그대로 |

분모에 있는 $\alpha$, $\sigma$, $W$는 0이 아니어야 한다. 예를 들어 $\hat{\boldsymbol{\epsilon}}$ 행의 속도는 $\dot\alpha(\mathbf{x}-\sigma\hat{\boldsymbol{\epsilon}})/\alpha+\dot\sigma\hat{\boldsymbol{\epsilon}}$에서 $\hat{\boldsymbol{\epsilon}}$의 계수를 $(\alpha\dot\sigma-\sigma\dot\alpha)/\alpha=W/\alpha$로 묶은 것이다.

자주 쓰는 두 경로에서는 표가 단순해진다.

- $\alpha_t=\cos\varphi$, $\sigma_t=\sin\varphi$이고 각도 $\varphi$를 시간으로 쓰면 $\dot\alpha=-\sigma$, $\dot\sigma=\alpha$, $W=1$이다. 속도는 $\alpha\hat{\boldsymbol{\epsilon}}-\sigma\hat{\mathbf{x}}_0$이고, 역으로 $\hat{\mathbf{x}}_0=\alpha\mathbf{x}-\sigma\mathbf{v}$다. 흔히 v-prediction이라 부르는 표적이다.
- $\alpha_t=1$, $\sigma_t=t$이면 $\dot\alpha=0$, $\dot\sigma=1$, $W=1$이다. 속도는 $(\mathbf{x}-\hat{\mathbf{x}}_0)/t$로 $\hat{\boldsymbol{\epsilon}}$과 같다.

$\alpha\neq0$이고 $\sigma W/\alpha\ge0$인 구간에서는 score 행의 속도 $(\dot\alpha\mathbf{x}-\sigma W\mathbf{s})/\alpha$가 전방 SDE $d\mathbf{x}=f\mathbf{x}\,dt+g\,d\mathbf{w}$에 대응하는 [확률 흐름 ODE](/posts/math-reverse-sde/)의 우변과 같다. $f=\dot\alpha/\alpha$, $g^2=2\sigma W/\alpha$로 두면 $f\mathbf{x}-\frac12g^2\mathbf{s}$가 된다. $g^2=\alpha^2\frac{d}{dt}(\sigma^2/\alpha^2)$이므로 부호 조건은 $\sigma^2/\alpha^2$이 시간에 따라 줄지 않는다는 뜻이다. 이 비가 줄어드는 구간에서도 표의 변환식은 성립하지만, $g^2<0$이 되어 이 꼴의 전방 SDE는 없다.

네 예측은 정보가 같지만 학습 손실은 같지 않다. 같은 $\mathbf{x}_t$에서 노이즈 예측의 오차가 $\boldsymbol{\delta}$일 때, 표의 $\hat{\boldsymbol{\epsilon}}$ 행에서 다른 예측의 오차는 원본이 $-(\sigma/\alpha)\boldsymbol{\delta}$, score가 $-\boldsymbol{\delta}/\sigma$, 속도가 $(W/\alpha)\boldsymbol{\delta}$다. 제곱손실은 각각 $\sigma^2/\alpha^2$, $1/\sigma^2$, $W^2/\alpha^2$배가 된다. 표적을 바꾸면서 가중치를 그대로 두면 시각별 비중이 달라진다. $\alpha_t$가 0에 가까운 끝에서는 노이즈에서 원본을 구하는 나눗셈이 오차를 키우고, $\sigma_t$가 0에 가까운 끝에서는 원본에서 노이즈나 score를 구하는 나눗셈이 오차를 키운다.

## 두 점 데이터로 따라가는 계산

$x_0$가 $-1$과 $+1$을 확률 $1/2$씩 갖는다고 하자. $\alpha=0.8$, $\sigma=0.6$이고 관측은 $x=0.45$다. $\sigma^2=0.36$이다.

먼저 사후확률을 구한다. 두 조건부 밀도의 로그 비는 $2\alpha x/\sigma^2=2\cdot0.8\cdot0.45/0.36=2$다.

$$
P(x_0=1\mid x)=\frac{1}{1+e^{-2}}=0.880797,
\qquad
P(x_0=-1\mid x)=0.119203
$$

다음으로 조건부 score를 식 (3)으로 구한다.

$$
\begin{aligned}
u_+&=-(0.45-0.8)/0.36=0.972222\\
u_-&=-(0.45+0.8)/0.36=-3.472222
\end{aligned}
$$

식 (4)대로 사후확률로 평균하면 주변 score다.

$$
s=0.880797\cdot0.972222-0.119203\cdot3.472222
=0.856330-0.413899=0.442431
$$

이제 식 (6)의 사후 평균을 score로 계산한다.

$$
\hat x_0=\frac{0.45+0.36\cdot0.442431}{0.8}
=\frac{0.609275}{0.8}=0.761594
$$

사후확률로 직접 평균한 $0.880797-0.119203=0.761594$와 같다. $\hat x_0$는 데이터가 실제로 갖는 값 $\pm1$ 중 어느 것도 아니다. 사후 평균은 가능한 원본들의 평균이지 원본의 표본이 아니다.

노이즈와 속도는 표에서 읽는다. $0.8^2+0.6^2=1$이므로 속도는 각도 매개변수화를 쓴다.

$$
\begin{aligned}
\hat\epsilon&=-0.6\cdot0.442431=-0.265459\\
v&=0.8\cdot(-0.265459)-0.6\cdot0.761594=-0.669324
\end{aligned}
$$

되돌리면 $\alpha x-\sigma v=0.36+0.401594=0.761594$로 $\hat x_0$가 다시 나온다.

공분산도 확인한다. $x_0^2=1$이므로 사후 분산은 $1-0.761594^2=0.419974$다. 식 (7)에는 score의 도함수가 필요하다. 이 데이터에서 $\hat x_0=\tanh(\alpha x/\sigma^2)$이므로 $s(x)=(\alpha\tanh(\alpha x/\sigma^2)-x)/\sigma^2$이고, 미분하면 다음과 같다.

$$
\begin{aligned}
s'(x)&=\frac{1}{\sigma^2}\left(
\frac{\alpha^2}{\sigma^2}\left(1-\tanh^2(\alpha x/\sigma^2)\right)-1\right)\\
&=\frac{1}{0.36}\left(\frac{0.64}{0.36}\cdot0.419974-1\right)
=-0.703830
\end{aligned}
$$

식 (7)은 $\frac{0.36}{0.64}(1-0.36\cdot0.703830)=0.419974$를 준다. 이 지점에서 표적 $u$의 조건부 분산은 $(\alpha^2/\sigma^4)\cdot0.419974=2.073947$이다. 모델이 참 score $0.442431$을 정확히 출력해도 $x=0.45$에서 $\lVert s_\theta-u\rVert^2$의 평균은 이 값으로 남는다.

### 세 목적함수의 최소해 비교

같은 데이터로 모델 $s_{\boldsymbol{\theta}}(x)=\theta_1x+\theta_2\tanh x$를 맞춘다. 참 score에는 $\tanh(\alpha x/\sigma^2)$가 들어 있어 이 함수족은 정답을 포함하지 않는다. 특징 벡터를 $\boldsymbol{\phi}(x)=(x,\tanh x)^\top$라 하면 세 손실은 모두 $\boldsymbol{\theta}$의 이차식이고, 기울기를 0으로 두면 $\mathbb{E}[\boldsymbol{\phi}\boldsymbol{\phi}^\top]\boldsymbol{\theta}=\mathbf{b}$다. 오른쪽 벡터는 ESM이 $\mathbb{E}[\boldsymbol{\phi}\,s]$, DSM이 $\mathbb{E}[\boldsymbol{\phi}\,u]$, ISM이 $-\mathbb{E}[\boldsymbol{\phi}']$다.

아래 코드는 ESM을 격자 적분과 유한차분 score로, DSM과 ISM을 표본으로 푼다. 사후 평균과 분산은 $x_t$가 $0.45$ 근처인 표본의 $x_0$를 모아 식 (6), (7)과 비교한다.

```python
import numpy as np

rng = np.random.default_rng(0)
alpha, sigma, n = 0.8, 0.6, 2_000_000

x0 = rng.choice([-1.0, 1.0], size=n)
eps = rng.standard_normal(n)
xt = alpha * x0 + sigma * eps
u = -eps / sigma  # 조건부 score

def feat(x):
    return np.stack([x, np.tanh(x)])

def dfeat(x):
    return np.stack([np.ones_like(x), 1 - np.tanh(x) ** 2])

def log_pt(x):
    a = np.exp(-(x - alpha) ** 2 / (2 * sigma**2))
    b = np.exp(-(x + alpha) ** 2 / (2 * sigma**2))
    return np.log((a + b) / (2 * np.sqrt(2 * np.pi) * sigma))

def score(x, h=1e-4):  # log p_t의 유한차분
    return (log_pt(x + h) - log_pt(x - h)) / (2 * h)

# ESM: 격자 적분
grid = np.linspace(-6, 6, 4001)
w = np.exp(log_pt(grid)) * (grid[1] - grid[0])
F = feat(grid)
th_esm = np.linalg.solve((F * w) @ F.T, (F * w) @ score(grid))

# DSM, ISM: 표본 평균
P = feat(xt)
G = P @ P.T / n
th_dsm = np.linalg.solve(G, P @ u / n)
th_ism = np.linalg.solve(G, -dfeat(xt).mean(axis=1))

# Tweedie: x_t가 x 근처인 표본과 비교
x, h = 0.45, 1e-3
near = x0[np.abs(xt - x) < 0.02]
hess = (log_pt(x + h) - 2 * log_pt(x) + log_pt(x - h)) / h**2
mean_tw = (x + sigma**2 * score(x)) / alpha
var_tw = sigma**2 / alpha**2 * (1 + sigma**2 * hess)

print("theta ESM (quadrature):", np.round(th_esm, 3))
print("theta DSM (samples)   :", np.round(th_dsm, 3))
print("theta ISM (samples)   :", np.round(th_ism, 3))
print(f"posterior mean  samples {near.mean():.4f}  Tweedie {mean_tw:.4f}")
print(f"posterior var   samples {near.var():.4f}  Tweedie {var_tw:.4f}")
```

```text
theta ESM (quadrature): [-4.081  4.746]
theta DSM (samples)   : [-4.083  4.75 ]
theta ISM (samples)   : [-4.075  4.735]
posterior mean  samples 0.7580  Tweedie 0.7616
posterior var   samples 0.4255  Tweedie 0.4200
```

세 $\boldsymbol{\theta}$는 표본 오차 안에서 일치한다. 모델이 참 score를 담지 못해도 최소해가 같다는 식 (2)와 (5)의 결론이다. 사후 평균과 분산도 근처 표본의 통계와 표본 오차 안에서 맞고, Tweedie 쪽 값은 손 계산과 같다.

## 부호와 스케일에서 갈리는 지점

**표준편차와 분산.** 노이즈를 score로 바꿀 때는 $\sigma_t$로 나누고, Tweedie 공식에서는 score에 $\sigma_t^2$를 곱한다. DDPM 표기로는 앞이 $\sqrt{1-\bar\alpha_t}$, 뒤가 $1-\bar\alpha_t$다. 위 예에서 $\sigma^2$ 대신 $\sigma$를 곱하면 $\hat x_0$가 $0.761594$가 아니라 $0.894324$가 된다.

**부호.** 노이즈는 데이터에서 멀어지는 쪽, score는 밀도가 커지는 쪽을 가리키므로 서로 반대다. 부호를 놓쳐 $x-\sigma^2s$로 계산하면 같은 예에서 $0.363406$이 나온다.

**조건부와 주변.** $\mathbf{u}$는 $\mathbf{x}_0$를 알아야 계산되는 학습 표적이고, 샘플러에 넣는 것은 그 조건부 기댓값 $\mathbf{s}$다. 둘이 모든 점에서 같으려면 $\mathbf{x}_t$가 $\mathbf{x}_0$를 하나로 정해야 한다. 위 예처럼 한 관측에 두 원본이 가능하면 값이 갈린다.

**어느 분포의 score인가.** DSM이 배우는 것은 $p_{\text{data}}$가 아니라 노이즈를 섞은 $p_t$의 score다. $\sigma_t$를 줄이면 원본에 가까워지지만 표적의 제곱 크기 $d/\sigma_t^2$가 커진다.

**손실값 읽기.** DSM 손실의 최솟값은 일반적으로 0이 아니라 식 (5)의 상수다. 이 상수는 $t$와 데이터에 따라 다르므로 손실이 크다는 사실만으로 그 시각의 score가 부정확하다고 판단할 수 없다.

**평균을 함수에 넣기.** 식 (6)은 $\mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t]$를 준다. 비선형 함수 $h$에 대해 $\mathbb{E}[h(\mathbf{x}_0)\mid\mathbf{x}_t]$와 $h(\hat{\mathbf{x}}_0)$는 일반적으로 다르다. 위 예에서 $h(x)=x^2$이면 앞은 $1$, 뒤는 $0.580026$이다.

**이름과 시간 방향.** 통계학에서 score는 로그가능도를 매개변수 $\boldsymbol{\theta}$로 미분한 값을 가리키는 경우가 많다. 여기서는 입력 $\mathbf{x}$로 미분한다. 또 이 글의 속도는 $t=0$이 데이터인 방향이라 노이즈 쪽을 향한다. [플로우 매칭](/posts/math-flow-matching/)은 $t=1$을 데이터로 두므로 시간을 뒤집으면 속도의 부호가 바뀐다.

## 리뷰 속의 score 식

- [NCSN 리뷰](/posts/ncsn/): 기본 score matching 목적함수를 식 (2)와 같은 부분적분으로 유도하고, 마지막 노이즈 $\sigma_L=0.01$에서도 배우는 것은 교란된 분포의 score라고 짚는다.
- [DDPM 리뷰](/posts/ddpm/): denoising score matching 절에서 $\mathbb{E}[\epsilon\mid x_t]$와 주변 score의 관계인 식 (4)를 써서 $L_{\text{simple}}$의 최적해를 score로 읽는다.
- [Sliced Score Matching 리뷰](/posts/sliced-score-matching/): Eq. 1에서 Eq. 2로 가는 과정이 ESM에서 ISM으로 가는 유도이고, 남은 Hessian 대각합의 비용을 무작위 방향으로 줄인다.
- [Score SDE 리뷰](/posts/score-sde/): Eq. 7이 연속시간 DSM이며, 조건부 기댓값의 직교분해로 최적해가 주변 score임을 보이고, Eq. 19에서는 ISM의 발산을 무작위 사영으로 추정한다.
- [DPS 리뷰](/posts/diffusion-posterior-sampling/): Eq. 9가 식 (6)에 $\alpha_t=\sqrt{\bar\alpha(t)}$를 넣은 Tweedie 공식이고, 이 평균을 우도에 대입해 $p(y\mid x_t)$를 근사한다.
- [EDM 리뷰](/posts/edm/): Eq. 3의 $(D(x;\sigma)-x)/\sigma^2$가 변환표에서 $\alpha=1$인 원본 행이며, $D$가 데이터 점들의 사후 가중평균이라는 Eq. 57에서 유도된다.

## 참고문헌

- Aapo Hyvärinen, *Estimation of Non-Normalized Statistical Models by Score Matching*, JMLR 2005. <https://jmlr.org/papers/v6/hyvarinen05a.html>
- Pascal Vincent, *A Connection Between Score Matching and Denoising Autoencoders*, Neural Computation 2011. <https://doi.org/10.1162/NECO_a_00142>
- Bradley Efron, *Tweedie’s Formula and Selection Bias*, Journal of the American Statistical Association 2011. <https://doi.org/10.1198/jasa.2011.tm11181>
- Yang Song, Stefano Ermon, *Generative Modeling by Estimating Gradients of the Data Distribution*, arXiv 2019. <https://arxiv.org/abs/1907.05600>
