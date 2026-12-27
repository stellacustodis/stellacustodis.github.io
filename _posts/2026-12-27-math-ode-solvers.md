---
title: "Euler, Heun, 지수 적분기로 푸는 샘플링 ODE"
date: 2026-12-27 09:14:00 +0900
categories:
  - AI
  - Math
tags: [math, ode, diffusion, sampling, numerical-methods, ddim]
description: "샘플링 ODE를 푸는 Euler와 Heun의 국소·전역 오차 차수를 유도하고, 상수변화법에서 출발해 DPM-Solver-1이 DDIM과 같은 식임을 보인다."
permalink: /posts/math-ode-solvers/
math: true
---

[DPM-Solver](/posts/dpm-solver/) 논문의 Table 1에는 NFE(신경망 평가 횟수) 12에서 잰 2차 솔버가 세 개 있다. RK2를 시간 $t$로 적용하면 FID가 16.40, 로그 SNR 시간 $\lambda$로 적용하면 107.81이고, DPM-Solver-2는 5.28이다. 셋 다 2차이고 모델을 부르는 횟수도 같다. 이 표를 읽으려면 차수가 무엇을 보장하는지, 시간 변수와 선형 항의 처리가 왜 결과를 바꾸는지 알아야 한다.

세 솔버가 푸는 식은 [확률 흐름 ODE](/posts/math-reverse-sde/)다. 전방 SDE의 드리프트가 $f(t)\mathbf{x}$로 선형일 때 다음과 같다.

$$
\frac{d\mathbf{x}}{dt}
=\mathbf{v}(\mathbf{x},t)
=f(t)\mathbf{x}-\frac{g(t)^2}{2}\,\mathbf{s}(\mathbf{x},t)
\tag{1}
$$

샘플링은 이 식을 노이즈 쪽($t=1$)에서 데이터 쪽($t=0$)으로 적분하는 일이다. 먼저 일반적인 $\mathbf{v}$에 대해 오차의 차수를 유도하고, 이어서 (1)의 선형 항을 따로 다루는 방법을 본다.

## 한 스텝의 오차와 끝까지 쌓인 오차

격자를 $t_0>t_1>\cdots>t_N$으로 잡고 $h_n=t_{n+1}-t_n$이라 하자. 샘플링 방향에서는 $h_n<0$이다. 정확한 해를 $\mathbf{x}(t_n)$, 수치해를 $\hat{\mathbf{x}}_n$으로 쓴다. 한 스텝 방법은 현재 상태만으로 다음 상태를 만든다.

$$
\hat{\mathbf{x}}_{n+1}
=\hat{\mathbf{x}}_n+h_n\,\Phi(\hat{\mathbf{x}}_n,t_n,h_n)
$$

Euler는 $\Phi=\mathbf{v}(\mathbf{x},t)$인 경우다. 오차는 두 가지로 나누어 정의한다.

**국소 절단 오차**는 정확한 해 위에서 출발해 한 스텝만 갔을 때 생기는 오차다.

$$
\boldsymbol{\ell}_{n+1}
=\mathbf{x}(t_{n+1})-\mathbf{x}(t_n)
-h_n\Phi(\mathbf{x}(t_n),t_n,h_n)
$$

**전역 오차**는 처음부터 수치해를 따라왔을 때의 차이 $\mathbf{e}_n=\mathbf{x}(t_n)-\hat{\mathbf{x}}_n$이다. $\lVert\boldsymbol{\ell}_{n+1}\rVert\le C\lvert h_n\rvert^{p+1}$인 상수 $C$가 있으면 그 방법을 $p$차라고 부른다. 국소 오차를 $h$로 나눈 값으로 정의하는 책도 있으므로 지수를 비교할 때는 정의부터 확인해야 한다.

전역 오차의 점화식을 만든다. $\Phi$의 인자 중 $t_n,h_n$은 줄여 쓴다.

$$
\begin{aligned}
\mathbf{e}_{n+1}
&=\mathbf{x}(t_{n+1})-\hat{\mathbf{x}}_{n+1}\\
&=\mathbf{x}(t_n)+h_n\Phi(\mathbf{x}(t_n))+\boldsymbol{\ell}_{n+1}
&&\text{(정의 대입)}\\
&\quad-\hat{\mathbf{x}}_n-h_n\Phi(\hat{\mathbf{x}}_n)\\
&=\mathbf{e}_n
+h_n\{\Phi(\mathbf{x}(t_n))-\Phi(\hat{\mathbf{x}}_n)\}
+\boldsymbol{\ell}_{n+1}
\end{aligned}
$$

여기서 $\Phi$가 $\mathbf{x}$에 대해 [립시츠 연속](/posts/math-lipschitz/)이고, 그 상수 $\Lambda>0$를 모든 $t_n$과 사용하는 모든 $h_n$에 공통으로 잡을 수 있다고 가정한다. 삼각부등식과 $1+u\le e^u$를 차례로 쓴다.

$$
\begin{aligned}
\lVert\mathbf{e}_{n+1}\rVert
&\le(1+\lvert h_n\rvert\Lambda)\lVert\mathbf{e}_n\rVert
+C\lvert h_n\rvert^{p+1}\\
&\le e^{\Lambda\lvert h_n\rvert}\lVert\mathbf{e}_n\rVert
+C\lvert h_n\rvert^{p+1}
\end{aligned}
$$

출발점이 같아 $\mathbf{e}_0=\mathbf{0}$이라 하고 이 부등식을 $N$번 펼친다. $n$번째 스텝에서 생긴 오차에는 그 뒤 스텝들의 배율이 모두 곱해진다. 지수의 합은 남은 거리 $\lvert t_N-t_{n+1}\rvert$이다.

$$
\lVert\mathbf{e}_N\rVert
\le C\sum_{n=0}^{N-1}
e^{\Lambda\lvert t_N-t_{n+1}\rvert}\,\lvert h_n\rvert^{p+1}
$$

최대 스텝을 $H=\max_n\lvert h_n\rvert$라 하면 $\lvert h_n\rvert^{p+1}\le H^p\lvert h_n\rvert$이다. 한 칸 안의 시각 $t$는 $t_{n+1}$보다 끝점에서 멀거나 같으므로 $e^{\Lambda\lvert t_N-t_{n+1}\rvert}\le e^{\Lambda\lvert t_N-t\rvert}$이다. 그래서 합을 적분으로 덮을 수 있다. 전체 길이를 $\tau=\lvert t_N-t_0\rvert$라 하자.

$$
\begin{aligned}
\lVert\mathbf{e}_N\rVert
&\le CH^p\sum_{n=0}^{N-1}
\lvert h_n\rvert\,e^{\Lambda\lvert t_N-t_{n+1}\rvert}\\
&\le CH^p\int_0^{\tau}e^{\Lambda u}\,du
=CH^p\,\frac{e^{\Lambda\tau}-1}{\Lambda}
\end{aligned}
\tag{2}
$$

국소 오차가 $p+1$차이면 전역 오차는 $p$차다. 스텝 수가 $1/H$에 비례해 늘어나므로 $H^{p+1}$짜리 오차가 $1/H$번 쌓이고, 지수가 하나 줄어든다.

식 (2)는 상한이다. $e^{\Lambda\tau}$는 실제 오차보다 훨씬 클 수 있다. 또 (2)는 주어진 $\mathbf{v}$의 정확한 해와 수치해의 차이만 다룬다. 신경망이 스코어를 잘못 근사해 생긴 오차는 $H$를 줄여도 사라지지 않는다.

## Euler는 1차, Heun은 2차

### Euler

$\mathbf{v}$가 $(\mathbf{x},t)$에 대해 한 번 연속 미분 가능하다고 하자. 해를 따라 $\mathbf{v}(\mathbf{x}(t),t)$를 연쇄법칙으로 미분하면 해의 2계 미분이 나온다.

$$
\mathbf{x}''(t)
=\partial_t\mathbf{v}+\mathbf{J}_v\mathbf{v}
=:\mathbf{a}
$$

$\mathbf{x}(t+h)-\mathbf{x}(t)=\int_t^{t+h}\mathbf{x}'(r)\,dr$에서 1의 원시함수를 $r-t-h$로 잡아 부분적분한다.

$$
\begin{aligned}
\int_t^{t+h}\mathbf{x}'(r)\,dr
&=\big[(r-t-h)\mathbf{x}'(r)\big]_{r=t}^{r=t+h}\\
&\quad-\int_t^{t+h}(r-t-h)\,\mathbf{x}''(r)\,dr\\
&=h\,\mathbf{x}'(t)
+\int_t^{t+h}(t+h-r)\,\mathbf{x}''(r)\,dr
\end{aligned}
$$

첫 항이 Euler의 증분이므로 남은 적분이 국소 오차다. 구간에서 $\lVert\mathbf{x}''\rVert\le M_2$이면 다음을 얻는다.

$$
\lVert\boldsymbol{\ell}\rVert
\le M_2\left\lvert\int_t^{t+h}\lvert t+h-r\rvert\,dr\right\rvert
=\frac{M_2}{2}h^2
$$

국소 오차가 2차이므로 식 (2)에서 $p=1$이다. 이때 $\Lambda$는 $\mathbf{v}$의 립시츠 상수 $L$이고 $C=M_2/2$다.

### Heun

Heun은 Euler로 예측점을 만들고, 그 점의 기울기와 출발점의 기울기를 평균한다.

$$
\begin{aligned}
\mathbf{d}&=\mathbf{v}(\hat{\mathbf{x}}_n,t_n)\\
\mathbf{d}'&=\mathbf{v}(\hat{\mathbf{x}}_n+h\mathbf{d},\,t_n+h)\\
\hat{\mathbf{x}}_{n+1}
&=\hat{\mathbf{x}}_n+\frac{h}{2}(\mathbf{d}+\mathbf{d}')
\end{aligned}
$$

국소 오차를 구하기 위해 정확한 해 위의 점 $\mathbf{z}=\mathbf{x}(t)$에서 출발한다. $\mathbf{v}$가 세 번 연속 미분 가능하다고 하고, 예측 방향의 직선 위에서 속도를 $r$의 함수로 본다.

$$
\mathbf{q}(r)=\mathbf{v}(\mathbf{z}+r\mathbf{v},\,t+r),
\qquad \mathbf{v}=\mathbf{v}(\mathbf{z},t)
$$

$r=0$에서의 값과 미분은 연쇄법칙으로 나온다. $D^2\mathbf{v}[\mathbf{v},\mathbf{v}]$는 $\mathbf{x}$에 대한 2계 미분에 $\mathbf{v}$를 두 번 넣은 벡터다.

$$
\begin{aligned}
\mathbf{q}(0)&=\mathbf{v}\\
\mathbf{q}'(0)&=\partial_t\mathbf{v}+\mathbf{J}_v\mathbf{v}=\mathbf{a}\\
\mathbf{q}''(0)&=\partial_{tt}\mathbf{v}
+2(\partial_t\mathbf{J}_v)\mathbf{v}
+D^2\mathbf{v}[\mathbf{v},\mathbf{v}]=:\mathbf{b}
\end{aligned}
$$

$\mathbf{d}'=\mathbf{q}(h)$를 전개해 Heun의 식에 넣는다.

$$
\begin{aligned}
\text{Heun}
&=\mathbf{z}+\frac{h}{2}
\left(2\mathbf{v}+h\mathbf{a}+\frac{h^2}{2}\mathbf{b}\right)
+O(h^4)\\
&=\mathbf{z}+h\mathbf{v}+\frac{h^2}{2}\mathbf{a}
+\frac{h^3}{4}\mathbf{b}+O(h^4)
\end{aligned}
$$

정확한 해의 3계 미분은 $\mathbf{x}''=\partial_t\mathbf{v}+\mathbf{J}_v\mathbf{v}$를 해를 따라 다시 미분한 것이다. 바깥에 곱해진 $\mathbf{v}$도 미분되므로 $\mathbf{b}$ 외에 항이 하나 더 생긴다.

$$
\mathbf{x}'''
=\mathbf{b}+\mathbf{J}_v(\partial_t\mathbf{v}+\mathbf{J}_v\mathbf{v})
=\mathbf{b}+\mathbf{J}_v\mathbf{a}
$$

따라서 $\mathbf{x}(t+h)=\mathbf{z}+h\mathbf{v}+\frac{h^2}{2}\mathbf{a}+\frac{h^3}{6}(\mathbf{b}+\mathbf{J}_v\mathbf{a})+O(h^4)$이다. 여기서 Heun을 빼면 $h$와 $h^2$ 항이 지워진다.

$$
\boldsymbol{\ell}
=h^3\left(-\frac{1}{12}\mathbf{b}
+\frac{1}{6}\mathbf{J}_v\mathbf{a}\right)+O(h^4)
\tag{3}
$$

식 (2)를 쓰려면 Heun의 $\Phi$도 립시츠여야 한다. $\mathbf{v}$의 립시츠 상수가 $L$이면 예측점 $\mathbf{x}+h\mathbf{v}(\mathbf{x},t)$의 립시츠 상수는 $1+\lvert h\rvert L$ 이하이다. 두 기울기의 평균에 대해서는 다음이 성립한다.

$$
\Lambda\le\frac{1}{2}\{L+L(1+\lvert h\rvert L)\}
=L\left(1+\frac{\lvert h\rvert L}{2}\right)
$$

$h$가 유계이면 $\Lambda$도 유계이므로 Heun의 전역 오차는 2차다. 마지막 한 스텝만 Euler로 바꿔도 차수는 유지된다. 그 스텝의 $O(h^2)$ 국소 오차가 한 번만 더해지기 때문이다.

### 2단계 2차 방법의 계열

두 번째 평가를 꼭 구간 끝에서 할 필요는 없다. 위치를 $ch$($c\ne0$), 가중치를 $w$로 두자.

$$
\hat{\mathbf{x}}_{n+1}
=\hat{\mathbf{x}}_n+h\{(1-w)\mathbf{q}(0)+w\,\mathbf{q}(ch)\}
$$

$\mathbf{q}(ch)=\mathbf{v}+ch\,\mathbf{a}+\frac{c^2h^2}{2}\mathbf{b}+O(h^3)$을 넣으면 $h^2$의 계수는 $wc\,\mathbf{a}$다. 정확한 해의 계수 $\frac{1}{2}\mathbf{a}$와 맞으려면 $w=\frac{1}{2c}$여야 한다. 이때 $h^3$의 계수는 $\frac{wc^2}{2}\mathbf{b}=\frac{c}{4}\mathbf{b}$이므로 남는 오차는 다음과 같다.

$$
\boldsymbol{\ell}
=h^3\left\{\left(\frac{1}{6}-\frac{c}{4}\right)\mathbf{b}
+\frac{1}{6}\mathbf{J}_v\mathbf{a}\right\}+O(h^4)
$$

$c=1$이 Heun, $c=\frac{1}{2}$이 중점법이다. $c=\frac{2}{3}$에서는 $\mathbf{b}$ 항이 사라지지만 $\mathbf{J}_v\mathbf{a}$ 항은 $c$로 없앨 수 없다. 계열 안에서 어느 $c$가 가장 정확한지는 $\mathbf{v}$에 따라 달라진다.

### 가우시안 데이터에서 손으로 계산하기

1차원 데이터가 $\mathcal{N}(0,1)$이고 $\alpha_t=1$, 시간 변수가 노이즈 표준편차 $\sigma$ 자체라고 하자. 노이즈가 섞인 분포는 $\mathcal{N}(0,1+\sigma^2)$이고 스코어는 $-x/(1+\sigma^2)$이다. 식 (1)에 $f=0$, $g^2=d\sigma^2/d\sigma=2\sigma$를 넣는다.

$$
\frac{dx}{d\sigma}=\frac{\sigma x}{1+\sigma^2},
\qquad
x(\sigma)=x(0)\sqrt{1+\sigma^2}
$$

$\sigma=\frac{3}{4}$, $x=\frac{5}{4}$에서 $\sigma=0$까지 간다. $\sqrt{1+9/16}=\frac{5}{4}$이므로 정답은 $x(0)=1$이다.

한 스텝이면 $h=-0.75$다. 출발점의 기울기는 $d=\frac{0.75\cdot1.25}{1.5625}=0.6$이다.

- Euler: $1.25-0.75\cdot0.6=0.8$. 오차의 크기는 0.2다.
- Heun: 예측점은 $0.8$이고 $\sigma=0$에서의 기울기는 $d'=0$이다. $1.25-0.75\cdot\frac{0.6+0}{2}=1.025$이고 오차의 크기는 0.025다.

두 스텝이면 $h=-0.375$이고 중간 격자점은 $\sigma=0.375$, 분모는 $1+\sigma^2=1.140625$다.

| 방법 | 첫 스텝의 기울기 | 중간 상태 | 둘째 스텝의 기울기 | 끝 상태 | 오차 크기 |
|---|---|---:|---|---:|---:|
| Euler | $0.6$ | 1.025000 | $0.336986$ | 0.898630 | 0.101370 |
| Heun | $0.6$, $0.336986$ | 1.074315 | $0.353199$, $0$ | 1.008090 | 0.008090 |

스텝을 절반으로 줄이자 Euler의 오차는 약 $1/1.97$, Heun의 오차는 약 $1/3.09$이 됐다. 차수가 예측하는 값은 각각 $1/2$과 $1/4$이다. 스텝이 아직 커서 Heun에서는 $h$의 더 높은 차수 항이 보인다. 평가 횟수를 2로 맞춰 비교하면 Euler 두 스텝의 오차가 0.101, Heun 한 스텝의 오차가 0.025다.

## 상수변화법과 로그 SNR 시간

Euler와 Heun은 $\mathbf{v}$ 전체를 근사한다. 그런데 식 (1)의 $f(t)\mathbf{x}$는 신경망 없이도 정확히 풀 수 있다. 노이즈 예측 $\boldsymbol{\epsilon}_\theta(\mathbf{x},t)=-\sigma_t\mathbf{s}(\mathbf{x},t)$로 식을 바꿔 쓰면 선형 항과 비선형 항이 나뉜다. $\sigma_t>0$인 구간에서만 쓰는 식이다.

$$
\frac{d\mathbf{x}}{dt}
=f(t)\mathbf{x}
+\frac{g(t)^2}{2\sigma_t}\boldsymbol{\epsilon}_\theta(\mathbf{x},t)
\tag{4}
$$

이렇게 선형 항에 비선형 항이 더해진 식을 준선형(semi-linear) ODE라고 부른다.

### 적분인자로 선형 항 없애기

시각 $s$에서 $t$로 간다고 하고 $\mu(\tau)=\exp(-\int_s^\tau f(r)\,dr)$을 곱한다. $f$가 연속이면 $\mu'=-f\mu$다. 비선형 항을 $\mathbf{n}(\tau)$로 줄여 쓴다.

$$
\begin{aligned}
\frac{d}{d\tau}(\mu\mathbf{x})
&=\mu'\mathbf{x}+\mu\mathbf{x}'
&&\text{(곱의 미분)}\\
&=-f\mu\mathbf{x}+\mu(f\mathbf{x}+\mathbf{n})
&&\text{(식 (4))}\\
&=\mu\,\mathbf{n}
\end{aligned}
$$

$s$부터 $t$까지 적분하고 $\mu(s)=1$을 쓴 뒤 $\mu(t)$로 나눈다. $\mu(\tau)/\mu(t)=\exp(\int_\tau^t f(r)\,dr)$이다.

$$
\mathbf{x}_t
=e^{\int_s^t f(r)dr}\,\mathbf{x}_s
+\int_s^t e^{\int_\tau^t f(r)dr}\,
\frac{g(\tau)^2}{2\sigma_\tau}
\boldsymbol{\epsilon}_\theta(\mathbf{x}_\tau,\tau)\,d\tau
\tag{5}
$$

이것이 **상수변화법**이다. 등식이므로 근사는 아직 들어가지 않았다. 적분 안에 미지의 $\mathbf{x}_\tau$가 남아 있어 그대로 계산할 수는 없다.

### 계수를 신호와 노이즈의 비로 정리하기

$f$와 $g$를 $\alpha_t,\sigma_t$로 바꾼다. 선형 SDE $d\mathbf{x}=f\mathbf{x}\,dt+g\,d\mathbf{w}$에서 $\mathbf{x}_0$을 고정하면 조건부 평균은 $\mathbf{m}'=f\mathbf{m}$, 성분별 분산은 $V'=2fV+g^2$를 따른다. $g^2$는 [이토 공식](/posts/math-ito-calculus/)의 이차 변분 항에서 온다. $\mathbf{m}=\alpha_t\mathbf{x}_0$과 $V=\sigma_t^2$를 넣는다.

$$
f(t)=\frac{\alpha_t'}{\alpha_t}=\frac{d\log\alpha_t}{dt},
\qquad
g(t)^2=2\sigma_t\sigma_t'-2\frac{\alpha_t'}{\alpha_t}\sigma_t^2
$$

여기서 $\alpha_t>0$, $\sigma_t>0$이고 둘 다 미분 가능하다고 가정한다. 로그 SNR의 절반을 시간으로 쓸 변수로 정의한다. 공통 기호의 고윳값 $\lambda_i$와는 관계가 없다.

$$
\lambda_t=\log\frac{\alpha_t}{\sigma_t}
=\frac{1}{2}\log\frac{\alpha_t^2}{\sigma_t^2}
$$

$\lambda_t'=\alpha_t'/\alpha_t-\sigma_t'/\sigma_t$이므로 $g^2$를 $\sigma_t^2$로 묶으면 $\lambda_t'$이 나타난다.

$$
g(t)^2
=-2\sigma_t^2
\left(\frac{\alpha_t'}{\alpha_t}-\frac{\sigma_t'}{\sigma_t}\right)
=-2\sigma_t^2\,\lambda_t'
$$

$\lambda_t$는 $t$가 커질수록 줄어들어 $\lambda_t'<0$이므로 $g^2>0$과 맞는다. 식 (5)의 지수 인자는 $\exp(\int_\tau^t f(r)\,dr)=\alpha_t/\alpha_\tau$이고, 비선형 항의 계수는 $g^2/(2\sigma)=-\sigma\lambda'$이다. 둘을 대입한다.

$$
\begin{aligned}
\mathbf{x}_t
&=\frac{\alpha_t}{\alpha_s}\mathbf{x}_s
-\alpha_t\int_s^t
\frac{\sigma_\tau}{\alpha_\tau}\,
\boldsymbol{\epsilon}_\theta(\mathbf{x}_\tau,\tau)\,
\lambda_\tau'\,d\tau\\
&=\frac{\alpha_t}{\alpha_s}\mathbf{x}_s
-\alpha_t\int_{\lambda_s}^{\lambda_t}
e^{-\lambda}\,\hat{\boldsymbol{\epsilon}}(\lambda)\,d\lambda
\end{aligned}
\tag{6}
$$

둘째 줄은 $\sigma/\alpha=e^{-\lambda}$와 치환 $d\lambda=\lambda_\tau'd\tau$를 썼다. $\lambda_t$가 순단조여야 시간 변수로 바꿀 수 있다. $\hat{\boldsymbol{\epsilon}}(\lambda)$는 정확한 해를 따라 잰 신경망 출력이다.

식 (6)에서 스케줄은 $\alpha_t/\alpha_s$와 $e^{-\lambda}$라는 알려진 함수로만 남는다. 근사할 대상은 $\hat{\boldsymbol{\epsilon}}(\lambda)$ 하나다. 상수변화법의 적분에서 비선형 항만 근사하고 지수 가중치는 정확히 적분하는 방법을 **지수 적분기**(exponential integrator)라고 한다.

## 신경망 출력을 고정하면 DDIM이 된다

가장 단순한 근사는 $\hat{\boldsymbol{\epsilon}}(\lambda)$를 스텝 시작점의 값으로 고정하는 것이다. $h=\lambda_t-\lambda_s$라 하면 샘플링 방향에서 $h>0$이다. 남은 적분은 바로 계산된다.

$$
\begin{aligned}
\alpha_t\int_{\lambda_s}^{\lambda_t}e^{-\lambda}\,d\lambda
&=\alpha_t\left(e^{-\lambda_s}-e^{-\lambda_t}\right)\\
&=\alpha_te^{-\lambda_t}\left(e^{h}-1\right)
=\sigma_t\left(e^{h}-1\right)
\end{aligned}
$$

이 값을 식 (6)에 넣으면 DPM-Solver-1이 된다.

$$
\hat{\mathbf{x}}_t
=\frac{\alpha_t}{\alpha_s}\mathbf{x}_s
-\sigma_t(e^{h}-1)\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_s,s)
\tag{7}
$$

### 같은 스텝의 세 가지 표기

결정론적 DDIM은 현재 상태에서 데이터를 추정한 뒤 시각 $t$의 노이즈 수준으로 다시 섞는다.

$$
\hat{\mathbf{x}}_0
=\frac{\mathbf{x}_s-\sigma_s\boldsymbol{\epsilon}_\theta}{\alpha_s},
\qquad
\hat{\mathbf{x}}_t
=\alpha_t\hat{\mathbf{x}}_0+\sigma_t\boldsymbol{\epsilon}_\theta
$$

앞 식을 뒤 식에 대입하고 $\boldsymbol{\epsilon}_\theta$의 계수를 모은다.

$$
\begin{aligned}
\hat{\mathbf{x}}_t
&=\frac{\alpha_t}{\alpha_s}\mathbf{x}_s
-\alpha_t\left(\frac{\sigma_s}{\alpha_s}
-\frac{\sigma_t}{\alpha_t}\right)\boldsymbol{\epsilon}_\theta\\
&=\frac{\alpha_t}{\alpha_s}\mathbf{x}_s
-\alpha_t\left(e^{-\lambda_s}-e^{-\lambda_t}\right)
\boldsymbol{\epsilon}_\theta
\end{aligned}
$$

괄호는 앞에서 계산한 적분과 같으므로 식 (7)과 정확히 일치한다. $h\to0$의 극한이 아니라 모든 유한한 스텝에서 성립하는 등식이다.

셋째 표기는 좌표를 바꾼 Euler다. $\mathbf{y}_t=\mathbf{x}_t/\alpha_t$, $r_t=\sigma_t/\alpha_t=e^{-\lambda_t}$로 두고 식 (4)를 쓴다.

$$
\begin{aligned}
\frac{d\mathbf{y}}{dt}
&=\frac{1}{\alpha_t}(\mathbf{x}'-f\mathbf{x})
&&\text{(}f=\alpha'/\alpha\text{)}\\
&=-\frac{\sigma_t}{\alpha_t}\lambda_t'\,\boldsymbol{\epsilon}_\theta
&&\text{(}g^2=-2\sigma^2\lambda'\text{)}\\
&=\frac{dr_t}{dt}\,\boldsymbol{\epsilon}_\theta
&&\text{(}r'=-r\lambda'\text{)}
\end{aligned}
$$

즉 $d\mathbf{y}/dr=\boldsymbol{\epsilon}_\theta$다. 여기에 Euler를 쓰면 $\hat{\mathbf{y}}_t=\mathbf{y}_s+(r_t-r_s)\boldsymbol{\epsilon}_\theta$이고, $\alpha_t$를 곱하면 위의 DDIM 식이 된다. [DDIM](/posts/ddim/) 논문의 $\alpha$는 이 글의 $\alpha_t^2$이고, 그 논문의 $\sigma=\sqrt{(1-\alpha)/\alpha}$가 이 글의 $r_t$다.

이 대응 덕분에 DDIM의 전역 차수를 따로 증명할 필요가 없다. $\boldsymbol{\epsilon}_\theta$가 $\mathbf{y}$에 대해 립시츠이고 해를 따라 연속 미분 가능하며 $r$의 구간이 유한하면, 식 (2)가 $p=1$로 그대로 적용된다.

### 고정에서 생기는 오차

$\lambda=\lambda_s+q$로 두면 $\alpha_te^{-\lambda}=\sigma_te^{h-q}$이다. 구간에서 $\lVert d\hat{\boldsymbol{\epsilon}}/d\lambda\rVert\le M$이면 $\lVert\hat{\boldsymbol{\epsilon}}(\lambda_s+q)-\hat{\boldsymbol{\epsilon}}(\lambda_s)\rVert\le Mq$이므로 다음을 얻는다.

$$
\begin{aligned}
\lVert\mathbf{x}_t-\hat{\mathbf{x}}_t\rVert
&\le\sigma_tM\int_0^h e^{h-q}\,q\,dq\\
&=\sigma_tM\left\{\big[-e^{h-q}q\big]_0^h
+\int_0^he^{h-q}dq\right\}
&&\text{(부분적분)}\\
&=\sigma_tM\,(e^h-1-h)
\end{aligned}
\tag{8}
$$

$e^h-1-h=\frac{h^2}{2}+O(h^3)$이므로 국소 오차는 2차다. 오차의 크기를 정하는 양은 $\mathbf{x}$의 변화율이 아니라 해를 따라 $\boldsymbol{\epsilon}_\theta$가 변하는 속도다. 데이터가 한 점 $\boldsymbol{\mu}$뿐이면 $\hat{\boldsymbol{\epsilon}}=(\mathbf{x}_t-\alpha_t\boldsymbol{\mu})/\sigma_t$가 궤적에서 상수이므로 한 스텝으로도 정확하다.

### 중점을 하나 더 쓰면 2차가 된다

DPM-Solver-2는 $\lambda_m=\lambda_s+\frac{h}{2}$인 시각 $m$까지 식 (7)로 간 상태 $\mathbf{u}$에서 신경망을 다시 평가하고, 그 값을 구간 전체에 쓴다.

$$
\hat{\mathbf{x}}_t
=\frac{\alpha_t}{\alpha_s}\mathbf{x}_s
-\sigma_t(e^h-1)\,\boldsymbol{\epsilon}_\theta(\mathbf{u},m)
$$

$\hat{\boldsymbol{\epsilon}}$이 두 번 연속 미분 가능하다고 하고 중점에서 전개한다. 1차 항이 남기는 적분은 식 (8)의 결과를 다시 쓰면 계산된다.

$$
\begin{aligned}
\int_0^he^{h-q}\left(q-\frac{h}{2}\right)dq
&=(e^h-1-h)-\frac{h}{2}(e^h-1)\\
&=\left(\frac{h^2}{2}+\frac{h^3}{6}\right)
-\left(\frac{h^2}{2}+\frac{h^3}{4}\right)+O(h^4)\\
&=-\frac{h^3}{12}+O(h^4)
\end{aligned}
$$

$h^2$ 항이 지워진다. 전개의 2차 항은 크기 $O(h^2)$인 함수를 길이 $h$의 구간에서 적분하므로 $O(h^3)$이다. $\mathbf{u}$와 정확한 $\mathbf{x}_m$의 차이는 식 (8)에 따라 $O(h^2)$이고, $\boldsymbol{\epsilon}_\theta$가 립시츠이면 여기에 $e^h-1=O(h)$가 곱해져 역시 $O(h^3)$이다. 국소 오차가 3차이므로 이 방법은 2차다.

### 숫자로 따라가기

데이터가 $\mathcal{N}(0,1)$이고 $\alpha_t^2+\sigma_t^2=1$이면 모든 시각의 분포가 $\mathcal{N}(0,1)$이다. 스코어는 $-x$, 노이즈 예측은 $\epsilon=\sigma_tx$다. $f=\alpha'/\alpha$와 $g^2=-2f$를 식 (1)에 넣으면 $\mathbf{v}=fx-fx=0$이므로 정확한 해는 상수다.

$(\alpha_s,\sigma_s)=(0.6,0.8)$에서 $(\alpha_t,\sigma_t)=(0.8,0.6)$으로, $x_s=1$에서 출발한다.

- 노이즈 예측: $\epsilon=0.8\cdot1=0.8$
- DDIM: $\hat{x}_0=\frac{1-0.8\cdot0.8}{0.6}=0.6$이고 $\hat{x}_t=0.8\cdot0.6+0.6\cdot0.8=0.96$
- 식 (7): $e^h=\frac{0.8/0.6}{0.6/0.8}=\frac{16}{9}$, $h\approx0.5754$. $\hat{x}_t=\frac{4}{3}-0.6\cdot\frac{7}{9}\cdot0.8=1.333333-0.373333=0.96$

두 값이 같고 정답 1과의 차이는 0.04다. 다음으로 DPM-Solver-2를 계산한다. $\lambda_m=0$이므로 $\alpha_m=\sigma_m=\frac{1}{\sqrt2}$이고 $e^{h/2}=\frac{4}{3}$이다.

- 중점 상태: $u=\frac{1}{\sqrt2}\left(\frac{1}{0.6}-\frac{1}{3}\cdot0.8\right)=\frac{1.4}{\sqrt2}\approx0.989949$
- 중점의 노이즈 예측: $\sigma_mu=\frac{1.4}{2}=0.7$
- 끝 상태: $\frac{4}{3}-0.6\cdot\frac{7}{9}\cdot0.7=1.333333-0.326667=1.006667$

오차의 크기는 0.0067이다. 같은 중간점을 거치는 DDIM 두 스텝도 평가를 두 번 쓰는데, 각 스텝의 배율이 $\frac{1.4}{\sqrt2}$이므로 결과는 $0.98$이고 오차는 0.02다.

## 곡률이 큰 곳에 스텝을 모은다

스텝 수 $N$이 정해졌을 때 격자를 어디에 촘촘히 놓을지도 국소 오차에서 나온다. $p$차 방법의 국소 오차를 $\lvert h_n\rvert^{p+1}\kappa_n$으로 근사하자. Euler라면 $\kappa=\frac{1}{2}\lVert\mathbf{x}''\rVert$다. 여기서는 $\kappa$가 구간에서 연속이고 양수이며, 뒤 스텝으로 전파될 때의 배율은 1이라고 단순화한다.

$a_n=\lvert h_n\rvert\kappa_n^{1/(p+1)}$로 두면 오차의 합은 $\sum_na_n^{p+1}$이다. $u^{p+1}$은 $u\ge0$에서 볼록하므로 [옌센 부등식](/posts/math-kl-divergence/)을 쓴다.

$$
\begin{aligned}
\sum_{n=1}^{N}a_n^{p+1}
&\ge N\left(\frac{1}{N}\sum_{n=1}^{N}a_n\right)^{p+1}\\
&\approx N^{-p}
\left(\int\kappa(t)^{1/(p+1)}\,dt\right)^{p+1}
\end{aligned}
$$

$\sum_na_n$은 $\kappa^{1/(p+1)}$의 리만 합이라 $N$이 크면 격자 배치와 거의 무관하다. 등호는 모든 $a_n$이 같을 때 성립한다.

$$
\lvert h_n\rvert\propto\kappa(t_n)^{-1/(p+1)}
$$

이 배치에서는 스텝마다 국소 오차가 같다. Euler라면 스텝을 $\lVert\mathbf{x}''\rVert^{-1/2}$에 비례하게 잡는다.

앞의 가우시안 예에서 데이터 표준편차를 $\sigma_{\text{data}}$로 일반화하면 해는 $x(\sigma)=K\sqrt{\sigma^2+\sigma_{\text{data}}^2}$이다. 두 번 미분한다.

$$
\begin{aligned}
x'(\sigma)&=K\sigma(\sigma^2+\sigma_{\text{data}}^2)^{-1/2}\\
x''(\sigma)&=K\{(\sigma^2+\sigma_{\text{data}}^2)
-\sigma^2\}(\sigma^2+\sigma_{\text{data}}^2)^{-3/2}\\
&=K\sigma_{\text{data}}^2
(\sigma^2+\sigma_{\text{data}}^2)^{-3/2}
\end{aligned}
$$

곡률은 $\sigma\lesssim\sigma_{\text{data}}$에 몰려 있다. $\sigma_{\text{data}}=0.5$이면 $\sigma=0$의 2계 미분은 $\sigma=5$보다 $(25.25/0.25)^{3/2}=101^{3/2}\approx1015$배 크다. Euler의 등오차 스텝은 $(\sigma^2+\sigma_{\text{data}}^2)^{3/4}$에 비례하므로 $\sigma=5$에서 $\sigma=0$보다 약 32배 큰 스텝을 쓸 수 있다.

$\sigma^{1/\rho}$를 등간격으로 자르는 배치와 비교해 보자. $\sigma=w^\rho$에서 $d\sigma/dw=\rho\,\sigma^{1-1/\rho}$이므로 스텝은 $\sigma^{1-1/\rho}$에 비례한다. $\rho=1$이면 균등 배치이고, [EDM](/posts/edm/)이 쓰는 $\rho=7$이면 $\sigma^{6/7}$이다. $\rho\to\infty$에서는 스텝이 $\sigma$에 비례하는데, $\alpha_t=1$이면 $\lambda=-\log\sigma$이므로 $\lambda$ 균등 배치와 같다. 가우시안 하나에서 얻은 $\frac{3}{4}$ 지수를 실제 데이터에 옮길 수는 없다. 봉우리가 여럿이면 곡률이 커지는 위치도 달라진다.

곡률이 0이면 배치도 필요 없다. $\mathbf{x}''=\mathbf{0}$이면 Euler의 나머지 적분이 사라져 한 스텝이 정확하다. [Rectified Flow](/posts/rectified-flow/)가 궤적을 직선으로 펴는 이유가 여기에 있다.

## 관측 차수 재기

전역 오차가 $CH^p$처럼 줄면 스텝을 절반으로 줄였을 때의 비에서 차수를 읽을 수 있다.

$$
\log_2\frac{\lVert\mathbf{e}(H)\rVert}{\lVert\mathbf{e}(H/2)\rVert}
\approx\log_2\frac{CH^p}{C(H/2)^p}=p
$$

아래 코드는 봉우리가 둘인 1차원 가우시안 혼합의 정확한 노이즈 예측을 쓴다. 스케줄은 $\alpha_t=\cos\frac{\pi t}{2}$, $\sigma_t=\sin\frac{\pi t}{2}$이고, 식 (4)는 $\frac{\pi}{2\alpha_t}(\boldsymbol{\epsilon}_\theta-\sigma_t\mathbf{x})$가 된다. 기준해는 네 방법과 무관한 적응형 8차 Runge–Kutta로 구한다.

```python
import math
import numpy as np
from scipy.integrate import solve_ivp

W, M, S = np.array([0.3, 0.7]), np.array([-1.0, 1.0]), 0.5

def sched(t):
    return math.cos(math.pi * t / 2), math.sin(math.pi * t / 2)

def lam(t):
    a, s = sched(t)
    return math.log(a / s)

def time_of(l):
    return 2 / math.pi * math.atan(math.exp(-l))

def eps(x, t):
    a, s = sched(t)
    var = (a * S) ** 2 + s ** 2
    diff = a * M[:, None] - x[None, :]
    w = W[:, None] * np.exp(-diff ** 2 / (2 * var))
    return -s * (w / w.sum(axis=0) * diff).sum(axis=0) / var

def v(x, t):
    a, s = sched(t)
    return math.pi / (2 * a) * (eps(x, t) - s * x)

def euler(x, s, t):
    return x + (t - s) * v(x, s)

def heun(x, s, t):
    d = v(x, s)
    return x + (t - s) / 2 * (d + v(x + (t - s) * d, t))

def expo(x, s, t, e):
    return sched(t)[0] / sched(s)[0] * x - sched(t)[1] * math.expm1(lam(t) - lam(s)) * e

def ddim(x, s, t):
    return expo(x, s, t, eps(x, s))

def dpm2(x, s, t):
    m = time_of((lam(s) + lam(t)) / 2)
    return expo(x, s, t, eps(ddim(x, s, m), m))

x_start = np.linspace(-2, 2, 9)
ref = solve_ivp(lambda t, x: v(x, t), (0.95, 0.05), x_start,
                method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]

def error(step, n):
    grid = [time_of(l) for l in np.linspace(lam(0.95), lam(0.05), n + 1)]
    x = x_start
    for s, t in zip(grid[:-1], grid[1:]):
        x = step(x, s, t)
    return np.abs(x - ref).max()

for name, step, nfe in [("Euler", euler, 1), ("DDIM", ddim, 1),
                        ("Heun", heun, 2), ("DPM-Solver-2", dpm2, 2)]:
    order = math.log2(error(step, 160) / error(step, 320))
    print(f"{name:12s} error(NFE=64)={error(step, 64 // nfe):.2e} order={order:.3f}")
```

```text
Euler        error(NFE=64)=1.19e-02 order=0.984
DDIM         error(NFE=64)=2.63e-02 order=0.982
Heun         error(NFE=64)=4.97e-04 order=1.994
DPM-Solver-2 error(NFE=64)=2.55e-03 order=2.007
```

`order`는 Euler와 DDIM에서 1, Heun과 DPM-Solver-2에서 2에 가깝다. NFE 64에서의 오차는 차수뿐 아니라 상수에도 좌우되므로, 그 순위는 이 분포와 이 격자에 대한 결과로만 읽어야 한다.

## 결과가 실제로 달라지는 지점

**스텝의 부호.** $t$로 적분하면 $h=t_{n+1}-t_n<0$이고, $\lambda$로 적분하면 $h=\lambda_t-\lambda_s>0$이다. 식 (7)의 $-\sigma_t(e^h-1)$은 후자의 부호를 전제한다. 두 규약을 섞으면 노이즈를 빼야 할 곳에서 더하게 된다.

**$\lambda$는 로그 SNR의 절반이다.** SNR을 $\alpha_t^2/\sigma_t^2$로 정의하고 그 로그를 식 (7)에 넣으면 $e^h$가 제곱된다. 앞의 예에서 계수 $0.6(\frac{16}{9}-1)\approx0.467$이 $0.6(\frac{256}{81}-1)\approx1.296$으로 바뀐다.

**$\sigma_t=0$인 끝점.** 이때 $\lambda_t=\infty$이므로 식 (7)을 그대로 계산하면 $0\cdot\infty$가 된다. 같은 스텝을 DDIM 형태로 쓰면 $\alpha_t\hat{\mathbf{x}}_0$으로 유한하다. Heun에서는 끝점의 기울기 $(\mathbf{x}-D_\theta)/\sigma$가 문제다. 여기서 $D_\theta$는 디노이저, 즉 데이터 추정값이다. 손 계산에서 $\sigma=0$의 기울기를 쓸 수 있었던 것은 가우시안의 식 $\sigma x/(1+\sigma^2)$에서 $\sigma$로 나누는 부분이 약분됐기 때문이다.

**시간 변수를 바꾸면 다른 솔버가 된다.** 연속시간의 해는 같아도 유한 스텝은 다르다. $d\mathbf{y}/dr=\boldsymbol{\epsilon}_\theta$를 $r^2$로 다시 쓰면 $d\mathbf{y}/d(r^2)=\boldsymbol{\epsilon}_\theta/(2r)$이다. 여기에 Euler를 쓰면 $\boldsymbol{\epsilon}_\theta$의 계수가 $(r_t-r_s)$에서 $(r_t-r_s)\frac{r_t+r_s}{2r_s}$로 바뀐다. $r_s=0.75$에서 $r_t=0$으로 한 번에 가면 $-0.75$와 $-0.375$로 두 배 차이가 난다.

**지수 적분기의 오차가 늘 더 작은 것은 아니다.** $\mathcal{N}(0,1)$ 데이터와 $\alpha_t^2+\sigma_t^2=1$에서는 선형 항과 비선형 항이 정확히 상쇄되어 $\mathbf{v}=\mathbf{0}$이다. $\mathbf{v}$ 전체에 쓴 Euler는 오차가 0이지만, 선형 항만 정확히 푼 DDIM은 0.96을 냈다. 반대로 데이터가 한 점이면 DDIM이 정확하고 $t$에 대한 Euler에는 오차가 생긴다. 이득은 해를 따라 $\hat{\boldsymbol{\epsilon}}$이 $\mathbf{v}$보다 천천히 변할 때 나온다.

**차수는 큰 스텝의 순위를 정하지 않는다.** 차수는 $H\to0$에서 오차가 줄어드는 기울기다. DPM-Solver 논문의 Table 1에서도 NFE 12의 FID는 2차가 5.28, 3차가 6.03이고, NFE 18에서는 각각 3.43과 2.90으로 순서가 바뀐다. FID는 생성 분포의 지표라서 전역 오차와 같은 양도 아니다.

## 리뷰에서 이 식이 쓰이는 곳

- [EDM](/posts/edm/): Algorithm 1이 Heun 스텝을 쓰고, $\sigma=0$에 닿는 마지막 전이만 Euler로 처리해 NFE가 $2N-1$이 된다. 식 (270)은 위의 2단계 계열에서 $c$를 $\alpha$로 쓴 것이다.
- [DPM-Solver](/posts/dpm-solver/): Eq. (3.1)이 식 (5)의 상수변화법이고, Eq. (3.7)이 식 (7), Eq. (4.1)이 같은 스텝의 DDIM 표기다.
- [DDIM](/posts/ddim/): Eq. 13과 14가 $(\mathbf{y},r)$ 좌표의 Euler 스텝과 그 연속 극한이고, Eq. 15의 계수는 $r^2$를 시간으로 쓴 Euler와 같다.
- [Rectified Flow](/posts/rectified-flow/): 식 (D12)가 한 스텝 Euler의 오차를 $\int_0^1[v(Z_t,t)-v(Z_0,0)]dt$로 적고, reflow는 궤적을 펴서 이 값을 줄인다. 이 논문의 시간은 $t=0$이 출발 분포, $t=1$이 목표 분포라 이 글과 방향이 반대다.
- [PeRFlow](/posts/perflow-piecewise-rectified-flow-as-universal-pl/): 매개변수화 B의 식 (8)이 DDIM 한 구간 갱신의 두 계수를 가져와, 구간 시작점에서의 Euler 한 스텝을 교사의 DDIM 갱신과 일치시킨다.

## 참고문헌

- Tero Karras, Miika Aittala, Timo Aila 외, *Elucidating the Design Space of Diffusion-Based Generative Models*, arXiv 2022. <https://arxiv.org/abs/2206.00364>
- Cheng Lu, Yuhao Zhou, Fan Bao 외, *DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps*, arXiv 2022. <https://arxiv.org/abs/2206.00927>
- Marlis Hochbruck, Alexander Ostermann, *Exponential integrators*, Acta Numerica 2010. <https://doi.org/10.1017/S0962492910000048>
