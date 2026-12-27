---
title: "SGD와 Adam의 모멘트, 수렴 분석"
date: 2026-12-27 09:19:00 +0900
categories:
  - AI
  - Math
tags: [math, optimization, sgd, adam, convergence, weight-decay]
description: "L-매끄러운 함수에서 SGD의 수렴 상계를 유도하고, Adam의 편향 보정과 갱신량 상한, 수렴 반례, 분리된 가중치 감쇠를 숫자 예와 함께 계산한다."
permalink: /posts/math-adam-convergence/
math: true
---

[Adam 리뷰](/posts/adam-a-method-for-stochastic-optimization/)의 갱신식은 기울기의 이동평균을 제곱 기울기 이동평균의 제곱근으로 나눈다. 이 한 줄에 여러 질문이 겹쳐 있다. 왜 $1-\beta^t$로 나누는가, 학습률이 정말 한 걸음의 상한인가, 이렇게 나누어도 최적점으로 가는가. 답하려면 나누지 않는 경우, 즉 GD와 SGD가 무엇을 보장하는지부터 알아야 한다.

이 글에서 학습률은 $\eta$이며 Adam 원논문의 $\alpha$에 해당한다. $\mathbf{g}_t$는 $\boldsymbol{\theta}_{t-1}$에서 계산한 $t$번째 기울기이고 $t$는 1부터 센다. $\mathbf{m}_t$와 $\mathbf{v}_t$는 1차·2차 모멘트의 추정값이다. Adam 식에서 벡터의 제곱, 제곱근, 나눗셈은 모두 원소별 연산이다.

## L-매끄러움이 보장하는 GD의 감소량

$f:\mathbb{R}^d\to\mathbb{R}$가 연속 미분 가능하고 기울기가 립시츠 상수 $L>0$을 갖는다고 하자.

$$
\lVert\nabla f(\mathbf{x})-\nabla f(\mathbf{y})\rVert
\le L\lVert\mathbf{x}-\mathbf{y}\rVert
\quad\text{(모든 }\mathbf{x},\mathbf{y}\text{)}
$$

이 성질을 $L$-매끄러움이라 한다. 두 번 연속 미분 가능하면 모든 점에서 $\lVert\nabla^2 f\rVert_2\le L$이라는 조건과 같다. 립시츠 상수와 스펙트럼 노름의 관계는 [립시츠 상수와 스펙트럼 노름](/posts/math-lipschitz/)에 있다.

$\mathbf{u}=\mathbf{y}-\mathbf{x}$로 두고 $s\mapsto f(\mathbf{x}+s\mathbf{u})$에 미적분학의 기본정리와 연쇄법칙을 쓴다. 이어서 $\nabla f(\mathbf{x})$를 더하고 뺀 뒤, 코시-슈바르츠 부등식과 $L$-매끄러움을 차례로 적용한다.

$$
\begin{aligned}
f(\mathbf{y})-f(\mathbf{x})
&=\int_0^1\nabla f(\mathbf{x}+s\mathbf{u})^\top\mathbf{u}\,ds \\
&=\nabla f(\mathbf{x})^\top\mathbf{u}
+\int_0^1\bigl[\nabla f(\mathbf{x}+s\mathbf{u})
-\nabla f(\mathbf{x})\bigr]^\top\mathbf{u}\,ds \\
&\le\nabla f(\mathbf{x})^\top\mathbf{u}
+\int_0^1 Ls\lVert\mathbf{u}\rVert^2\,ds
\end{aligned}
$$

마지막 적분에서 $\int_0^1 s\,ds=1/2$이므로 다음 이차 상계를 얻는다.

$$
f(\mathbf{x}+\mathbf{u})\le f(\mathbf{x})
+\nabla f(\mathbf{x})^\top\mathbf{u}
+\frac{L}{2}\lVert\mathbf{u}\rVert^2
\tag{1}
$$

GD의 한 걸음 $\mathbf{u}=-\eta\nabla f(\boldsymbol{\theta}_{t-1})$을 넣으면 일차항은 $-\eta\lVert\nabla f\rVert^2$, 이차항은 $\frac{L\eta^2}{2}\lVert\nabla f\rVert^2$이 된다.

$$
f(\boldsymbol{\theta}_t)\le f(\boldsymbol{\theta}_{t-1})
-\eta\Bigl(1-\frac{L\eta}{2}\Bigr)
\lVert\nabla f(\boldsymbol{\theta}_{t-1})\rVert^2
\tag{2}
$$

$0<\eta<2/L$이면 기울기가 0이 아닌 한 손실이 줄어든다. 보장되는 감소량은 $\eta(1-L\eta/2)$가 가장 큰 $\eta=1/L$에서 최대다.

이제 $f$가 아래로 유계라고 가정하고 하한을 $f_{\inf}$, $\Delta=f(\boldsymbol{\theta}_0)-f_{\inf}$라 하자. $0<\eta\le1/L$이면 $1-L\eta/2\ge1/2$이다. 식 (2)를 $t=1,\dots,T$에 대해 더하면 중간의 $f(\boldsymbol{\theta}_t)$가 소거되고, 남은 $f(\boldsymbol{\theta}_T)$는 $f_{\inf}$ 이상이다.

$$
\min_{1\le t\le T}\lVert\nabla f(\boldsymbol{\theta}_{t-1})\rVert^2
\le\frac{1}{T}\sum_{t=1}^{T}
\lVert\nabla f(\boldsymbol{\theta}_{t-1})\rVert^2
\le\frac{2\Delta}{\eta T}
$$

첫 부등식은 최솟값이 평균을 넘지 않는다는 사실이다. 볼록성을 쓰지 않았으므로 이 결과가 말하는 것은 기울기가 작은 점을 지난다는 것뿐이다. 그 점이 전역 최솟값이라는 보장은 없다.

## SGD의 분산 항과 학습률 감소

SGD는 $\nabla f$ 대신 미니배치 기울기 $\mathbf{g}_t$를 써서 $\boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta_t\mathbf{g}_t$로 움직인다. $\mathcal{F}_{t-1}$을 $t-1$번째 스텝까지의 정보라 하고 다음을 가정한다.

- $\boldsymbol{\theta}_0$는 고정된 값, $\eta_t>0$는 확률적이지 않은 수열이다. 따라서 $\boldsymbol{\theta}_{t-1}$은 $\mathcal{F}_{t-1}$-가측이다.
- 불편성: $\mathbb{E}[\mathbf{g}_t\mid\mathcal{F}_{t-1}]=\nabla f(\boldsymbol{\theta}_{t-1})$.
- 분산 상한: $\mathbb{E}[\lVert\mathbf{g}_t-\nabla f(\boldsymbol{\theta}_{t-1})\rVert^2\mid\mathcal{F}_{t-1}]\le\sigma^2$.

식 (2)에 $\eta=1/L$을 넣으면 $\lVert\nabla f(\boldsymbol{\theta})\rVert^2\le2L(f(\boldsymbol{\theta})-f_{\inf})$이다. 그래서 $f(\boldsymbol{\theta}_{t-1})$이 적분 가능하면 기울기의 제곱도 적분 가능하고, 아래 기댓값은 귀납적으로 모두 유한하다.

$\mathbf{g}_t$를 평균과 잡음으로 나누어 제곱하면 교차항은 불편성 때문에 0이 된다.

$$
\mathbb{E}\bigl[\lVert\mathbf{g}_t\rVert^2\mid\mathcal{F}_{t-1}\bigr]
\le\lVert\nabla f(\boldsymbol{\theta}_{t-1})\rVert^2+\sigma^2
$$

식 (1)에 $\mathbf{u}=-\eta_t\mathbf{g}_t$를 넣고 조건부 기댓값을 취한다. 일차항에는 불편성을, 이차항에는 바로 위의 부등식을 쓴다. $\eta_t\le1/L$이면 $\eta_t-L\eta_t^2/2\ge\eta_t/2$이다.

$$
\begin{aligned}
\mathbb{E}[f(\boldsymbol{\theta}_t)\mid\mathcal{F}_{t-1}]
&\le f(\boldsymbol{\theta}_{t-1})
-\Bigl(\eta_t-\frac{L\eta_t^2}{2}\Bigr)
\lVert\nabla f(\boldsymbol{\theta}_{t-1})\rVert^2
+\frac{L\eta_t^2\sigma^2}{2} \\
&\le f(\boldsymbol{\theta}_{t-1})
-\frac{\eta_t}{2}\lVert\nabla f(\boldsymbol{\theta}_{t-1})\rVert^2
+\frac{L\eta_t^2\sigma^2}{2}
\end{aligned}
$$

전체 기댓값을 취해 $t=1,\dots,T$로 더하면 손실 항이 소거된다.

$$
\sum_{t=1}^{T}\eta_t\,
\mathbb{E}\lVert\nabla f(\boldsymbol{\theta}_{t-1})\rVert^2
\le2\Delta+L\sigma^2\sum_{t=1}^{T}\eta_t^2
\tag{3}
$$

학습률이 상수 $\eta$이면 양변을 $\eta T$로 나눈다.

$$
\frac{1}{T}\sum_{t=1}^{T}
\mathbb{E}\lVert\nabla f(\boldsymbol{\theta}_{t-1})\rVert^2
\le\frac{2\Delta}{\eta T}+L\eta\sigma^2
\tag{4}
$$

첫 항은 $T$를 늘리면 사라지지만 둘째 항은 남는다. 첫 항은 큰 $\eta$를, 둘째 항은 작은 $\eta$를 원한다.

**반복 수를 미리 아는 경우.** $\sigma>0$, $\Delta>0$일 때 두 항이 같아지는 값과 $1/L$ 중 작은 쪽, $\eta=\min\{1/L,\sqrt{2\Delta/(L\sigma^2T)}\}$를 고른다. $1/\min\{a,b\}\le1/a+1/b$를 첫 항에 쓰면 $2L\Delta/T+\sqrt{2L\Delta\sigma^2/T}$가 되고, 둘째 항은 $\sqrt{2L\Delta\sigma^2/T}$ 이하이다.

$$
\frac{1}{T}\sum_{t=1}^{T}
\mathbb{E}\lVert\nabla f(\boldsymbol{\theta}_{t-1})\rVert^2
\le\frac{2L\Delta}{T}+2\sqrt{\frac{2L\Delta\sigma^2}{T}}
$$

잡음이 있으면 $1/T$ 대신 $1/\sqrt{T}$가 지배한다. $\sigma=0$이면 식 (4)에 분산 항이 없으므로 허용된 가장 큰 값 $\eta=1/L$을 골라 상계 $2L\Delta/T$를 얻는다. $\Delta=0$이면 시작점이 이미 전역 최소점이라 두 항의 균형을 맞출 $\eta>0$이 없다. 이때는 $0<\eta\le1/L$인 학습률마다 식 (4)의 $L\eta\sigma^2$만 상계로 남는다.

**학습률을 줄이는 경우.** 모든 스텝에서 $0<\eta_t\le1/L$이라 하자. 식 (3)을 $\sum_t\eta_t$로 나누면 가중 평균의 상계는 $(2\Delta+L\sigma^2\sum\eta_t^2)/\sum\eta_t$이다. 여기에 더해 $\sum\eta_t=\infty$이고 $\sum\eta_t^2<\infty$이면 0으로 간다. $0<\eta_0\le1/L$인 $\eta_t=\eta_0/\sqrt{t}$는 제곱합이 발산하지만 여전히 0으로 간다. $T$개의 항이 모두 $1/\sqrt{T}$ 이상이므로 $\sum_{t\le T}t^{-1/2}\ge\sqrt{T}$이고, 적분과 비교하면 $\sum_{t\le T}t^{-1}\le1+\log T$이다. 따라서 상계는 $(\log T)/\sqrt{T}$ 차수다.

분산 항이 증명의 부산물인지는 정확히 풀리는 예로 확인할 수 있다. $f(\theta)=h\theta^2/2$ ($h>0$), $g_t=h\theta_{t-1}+\xi_t$이고, $\xi_t$는 과거와 독립이며 평균 0, 분산 $\sigma^2$이라 하자. $\theta_t=(1-\eta h)\theta_{t-1}-\eta\xi_t$를 제곱하면 교차항의 기댓값이 0이므로 $M_t=\mathbb{E}[\theta_t^2]$는 다음을 따른다.

$$
M_t=(1-\eta h)^2M_{t-1}+\eta^2\sigma^2
$$

$0<\eta h<2$이면 $(1-\eta h)^2<1$이어서 고정점으로 수렴한다. $1-(1-\eta h)^2=\eta h(2-\eta h)$로 나누면 다음과 같다.

$$
M_\infty=\frac{\eta\sigma^2}{h(2-\eta h)}
\tag{5}
$$

$h=\sigma=1$, $M_0=4$, $\eta=0.5$이면 $M_1=0.25\cdot4+0.25=1.25$, $M_2=0.5625$, $M_3=0.390625$로 내려가 $1/3$에 멈춘다. $\eta=0.25$로 낮추면 바닥은 $1/7\approx0.143$으로 내려가지만 $M_1=2.3125$로 초반이 느리다. 기울기 제곱의 바닥 $h^2M_\infty=\eta h\sigma^2/(2-\eta h)$는 $L=h$, $\eta h\le1$일 때 식 (4)의 $L\eta\sigma^2$과 같은 차수이고 $\eta h=1$에서는 값도 같다. 상수 학습률의 분산 항은 실제로 존재하는 바닥이다.

## 모멘텀의 유효 창과 편향 보정

모멘텀은 기울기의 지수 이동평균을 갱신 방향으로 쓴다. $0\le\beta<1$에 대해 $\mathbf{m}_t=\beta\mathbf{m}_{t-1}+(1-\beta)\mathbf{g}_t$이고, 우변의 $\mathbf{m}_{t-1}$에 같은 식을 반복해서 넣으면 다음이 된다.

$$
\mathbf{m}_t=\beta^t\mathbf{m}_0
+(1-\beta)\sum_{i=1}^{t}\beta^{t-i}\mathbf{g}_i
\tag{6}
$$

$k$ 스텝 전 기울기의 가중치는 $(1-\beta)\beta^k$이다. 이 평균이 몇 스텝을 기억하는지는 무엇을 재느냐에 따라 달라진다. $t$가 충분히 커서 $\beta^t$를 무시할 수 있다고 하자.

- 시간 상수: $\beta$가 1에 가까우면 $\log\beta\approx-(1-\beta)$이므로 $n=1/(1-\beta)$일 때 $\beta^n\approx e^{-1}$이다.
- 평균 나이: $\sum_{k\ge0}k\beta^k=\beta/(1-\beta)^2$에 $(1-\beta)$를 곱하면 $\beta/(1-\beta)$이다.
- 분산 기준 표본 수: 좌표별 $g_i$가 독립이고 분산이 같으면 이동평균의 분산은 $(1-\beta)^2\sum_k\beta^{2k}=(1-\beta)/(1+\beta)$배가 된다. 독립 표본 $(1+\beta)/(1-\beta)$개를 단순 평균한 것과 같다.

| 재는 양 | 식 | $\beta=0.9$ | $\beta=0.999$ |
|---|---|---:|---:|
| 시간 상수 | $1/(1-\beta)$ | 10 | 1000 |
| 평균 나이 | $\beta/(1-\beta)$ | 9 | 999 |
| 분산 기준 표본 수 | $(1+\beta)/(1-\beta)$ | 19 | 1999 |

$\mathbf{m}_t$의 분산이 줄어도 매개변수의 흔들림이 같은 비율로 줄지는 않는다. $\mathbf{g}_i$ 하나는 이후 스텝에 나뉘어 들어가고 그 가중치의 총합은 $(1-\beta)\sum_k\beta^k=1$이다. 이웃한 $\mathbf{m}_t$끼리 상관되어 있으므로, 오래 누적하면 잡음의 총량은 SGD와 같다.

Adam은 $\mathbf{m}_0=\mathbf{v}_0=\mathbf{0}$에서 두 이동평균을 만든다.

$$
\begin{aligned}
\mathbf{m}_t&=\beta_1\mathbf{m}_{t-1}+(1-\beta_1)\mathbf{g}_t \\
\mathbf{v}_t&=\beta_2\mathbf{v}_{t-1}+(1-\beta_2)\mathbf{g}_t^2
\end{aligned}
$$

좌표 하나의 2차 모멘트 $\mathbb{E}[g_i^2]$이 유한하다고 하자. 식 (6)을 $v_t$에 적용해 기댓값을 취하고, $\mathbb{E}[g_i^2]$을 $\mathbb{E}[g_t^2]$과 그 차이로 나눈다. 등비급수의 합은 $\sum_{i=1}^{t}\beta_2^{t-i}=(1-\beta_2^t)/(1-\beta_2)$이다.

$$
\begin{aligned}
\mathbb{E}[v_t]
&=(1-\beta_2)\sum_{i=1}^{t}\beta_2^{t-i}\,\mathbb{E}[g_i^2] \\
&=(1-\beta_2^t)\,\mathbb{E}[g_t^2]+\zeta_t \\
\zeta_t&=(1-\beta_2)\sum_{i=1}^{t}\beta_2^{t-i}
\bigl(\mathbb{E}[g_i^2]-\mathbb{E}[g_t^2]\bigr)
\end{aligned}
$$

2차 모멘트가 시간에 따라 변하지 않으면 $\zeta_t=0$이고, 편향은 가중치의 합이 1보다 작다는 사실 하나에서만 나온다. $t\ge1$이고 $\beta_2<1$이면 $1-\beta_2^t>0$이므로 나눌 수 있다. $\mathbf{m}_t$에도 같은 계산이 성립한다.

$$
\hat{\mathbf{m}}_t=\frac{\mathbf{m}_t}{1-\beta_1^t},\qquad
\hat{\mathbf{v}}_t=\frac{\mathbf{v}_t}{1-\beta_2^t}
\tag{7}
$$

$\hat v_t$가 추정하는 것은 분산이 아니라 중심화하지 않은 $\mathbb{E}[g^2]$이다. 또 보정은 $\hat v_t$의 편향만 없앤다. 제곱근은 오목하므로 [옌센 부등식](/posts/math-kl-divergence/)에 따라 $\mathbb{E}[\sqrt{\hat v_t}]\le\sqrt{\mathbb{E}[\hat v_t]}$이고, 갱신량 자체가 불편추정량이 되는 것은 아니다.

보정을 빼면 비율 $m_t/\sqrt{v_t}$는 보정한 비율의 $c_t=(1-\beta_1^t)/\sqrt{1-\beta_2^t}$배가 된다. $\beta_1=0.9$, $\beta_2=0.999$에서 $c_1\approx3.16$이고 $t=12$에서 최대 약 6.57까지 커진 뒤 $t=1000$에서 약 1.26으로 내려온다. 보정이 없으면 학습 초반의 걸음이 몇 배로 커진다.

초기값이 0이 아니면 결론이 바뀐다. $\mathbb{E}[g_i^2]=q$로 일정하고 $\mathbb{E}[v_0]=q$이면, 식 (6)의 첫 항이 부족분을 채워 $\mathbb{E}[v_t]=\beta_2^tq+(1-\beta_2^t)q=q$이다. 이미 편향이 없는 값을 $1-\beta_2^t$로 또 나누면 분모의 규모가 $1/\sqrt{1-\beta_2^t}$배로 커지고, 걸음은 $\sqrt{1-\beta_2^t}$배로 줄어든다.

## Adam 한 걸음의 상한

Adam의 갱신은 좌표마다 다음과 같다. $\epsilon>0$은 분모가 0이 되는 것을 막는다.

$$
\theta_t=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

$v_t>0$이면 $\epsilon$은 걸음을 줄이기만 하므로 $\lvert\hat m_t\rvert/\sqrt{\hat v_t}$의 상한을 구하면 충분하다. $0<\beta_2<1$이고 $\gamma=\beta_1^2/\beta_2$라 하자. 식 (6)의 가중치 $\beta_1^{t-i}$을 $(\beta_1/\sqrt{\beta_2})^{t-i}\cdot\beta_2^{(t-i)/2}$로 쪼갠 뒤 코시-슈바르츠 부등식을 쓴다. 마지막 줄은 $v_t=(1-\beta_2)\sum_i\beta_2^{t-i}g_i^2$을 대입한 것이다.

$$
\begin{aligned}
\lvert m_t\rvert
&\le(1-\beta_1)\sum_{i=1}^{t}
\Bigl(\frac{\beta_1}{\sqrt{\beta_2}}\Bigr)^{t-i}
\beta_2^{(t-i)/2}\lvert g_i\rvert \\
&\le(1-\beta_1)\Bigl(\sum_{k=0}^{t-1}\gamma^k\Bigr)^{1/2}
\Bigl(\sum_{i=1}^{t}\beta_2^{t-i}g_i^2\Bigr)^{1/2} \\
&=\frac{1-\beta_1}{\sqrt{1-\beta_2}}
\Bigl(\sum_{k=0}^{t-1}\gamma^k\Bigr)^{1/2}\sqrt{v_t}
\end{aligned}
$$

식 (7)의 보정을 양쪽에 넣으면 상한 $B_t$가 나온다.

$$
\frac{\lvert\hat m_t\rvert}{\sqrt{\hat v_t}}\le B_t
=\frac{(1-\beta_1)\sqrt{1-\beta_2^t}}
{(1-\beta_1^t)\sqrt{1-\beta_2}}
\Bigl(\sum_{k=0}^{t-1}\gamma^k\Bigr)^{1/2}
\tag{8}
$$

$\beta_1<\sqrt{\beta_2}$이면 $\gamma<1$이고 등비합이 수렴하므로 $B_t\to(1-\beta_1)/\sqrt{(1-\beta_2)(1-\gamma)}$이다. $\gamma\ge1$이면 등비합이 발산해 $t$와 무관한 상한이 없다. 좌표마다 식 (8)이 성립하므로 갱신 벡터의 노름은 $\eta\sqrt{d}\,B_t$ 이하이다.

$\beta_1>0$일 때 등호는 코시-슈바르츠의 두 수열이 비례하는 경우, 곧 $g_i$가 매 스텝 $\beta_2/\beta_1$배로 커지는 경우에 성립한다. $\beta_1=0.9$, $\beta_2=0.999$를 넣어 세 가지 기울기 열을 비교하면 다음과 같다.

| 한 좌표의 기울기 열 | $t\to\infty$에서 $\lvert\hat m_t\rvert/\sqrt{\hat v_t}$ | 값 |
|---|---|---:|
| 0이 아닌 상수 | $1$ | 1 |
| 0이 이어지다 마지막에 한 번 0이 아님 | $(1-\beta_1)/\sqrt{1-\beta_2}$ | 3.16 |
| 매 스텝 $\beta_2/\beta_1$배로 증가 | $(1-\beta_1)/\sqrt{(1-\beta_2)(1-\gamma)}$ | 7.27 |

원논문이 $1-\beta_1>\sqrt{1-\beta_2}$일 때의 상한으로 적은 값은 둘째 줄이다. 이는 희소한 기울기에 해당하는 값이며, 기울기가 계속 커지는 열까지 포함한 최악값은 셋째 줄이다. 보통의 학습에서 걸음이 $\eta$ 안팎인 이유는 따로 있다. 기울기의 분포가 천천히 변하면 $\hat m_t\approx\mathbb{E}[g]$, $\hat v_t\approx\mathbb{E}[g^2]$이고, 분산이 음수가 아니므로 $\lvert\mathbb{E}[g]\rvert\le\sqrt{\mathbb{E}[g^2]}$이다.

손으로 계산해 보자. $\beta_1=0.5$, $\beta_2=0.99$, $\epsilon=0$이고 한 좌표의 기울기가 차례로 $2,0,-4$이다.

| $t$ | $g_t$ | $m_t$ | $v_t$ | $\hat m_t$ | $\hat v_t$ | $\hat m_t/\sqrt{\hat v_t}$ | $B_t$ | $m_t/\sqrt{v_t}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 1 | 0.04 | 2 | 4 | 1 | 1 | 5 |
| 2 | 0 | 0.5 | 0.0396 | 0.6667 | 1.9899 | 0.4726 | 1.0525 | 2.5126 |
| 3 | −4 | −1.75 | 0.1992 | −2 | 6.7070 | −0.7723 | 1.1299 | −3.9209 |

셋째 줄은 $m_3=0.5\cdot0.5+0.5\cdot(-4)=-1.75$, $v_3=0.99\cdot0.0396+0.01\cdot16=0.199204$이고, 나누는 수는 $1-0.5^3=0.875$와 $1-0.99^3=0.029701$이다. $\gamma=0.25/0.99\approx0.2525$이므로 $B_3$의 등비합은 $1+0.2525+0.0638=1.3163$이다. 보정한 비율은 모두 $B_t$ 안에 있고, 보정하지 않은 마지막 열은 처음부터 5배로 출발한다.

## 큰 기울기를 잊으면 반대로 가는 반례

걸음이 유계라고 해서 방향까지 옳은 것은 아니다. Reddi 등은 볼록 문제에서도 Adam이 최적점으로 가지 않는 예를 제시했다. 그 구조를 주기 $n$으로 일반화해 적는다.

$\theta\in[-1,1]$에서 $t$를 $n$으로 나눈 나머지가 1이면 손실이 $C\theta$, 그 밖에는 $-\theta$라고 하자($n\ge2$). $C>n-1$이면 한 주기의 손실 합 $(C-(n-1))\theta$는 $\theta=-1$에서 최소다. Adam은 $\beta_1=0$, $0<\beta_2<1$, $\epsilon=0$으로 두고 매 스텝 구간 안으로 사영한다. 편향 보정 계수는 1로 수렴하므로 긴 시간의 거동에 영향을 주지 않아 생략한다.

기울기는 $C$ 한 번과 $-1$이 $n-1$번 반복된다. $C$를 받은 직후의 $v$를 $V$라 하자. 기울기가 $-1$이면 $v-1$이 $\beta_2$배가 되므로 $j$번 뒤의 값은 $1+\beta_2^j(V-1)$이다. $n-1$번 뒤에 다시 $C$를 받아 $V$로 돌아온다는 조건을 쓰고 양변에서 1을 뺀다.

$$
\begin{aligned}
V&=\beta_2\bigl[1+\beta_2^{n-1}(V-1)\bigr]+(1-\beta_2)C^2 \\
V-1&=\beta_2^n(V-1)+(1-\beta_2)(C^2-1) \\
V&=1+\frac{(1-\beta_2)(C^2-1)}{1-\beta_2^n}
\end{aligned}
\tag{9}
$$

다른 $v_0$에서 출발해도 이 주기와의 차이는 주기마다 $\beta_2^n$배로 줄어든다. 학습률이 $\eta$로 일정하고 사영이 걸리지 않을 때 한 주기의 이동량은 다음과 같다.

$$
D=\eta\Bigl(-\frac{C}{\sqrt{V}}
+\sum_{j=1}^{n-1}\frac{1}{\sqrt{1+\beta_2^j(V-1)}}\Bigr)
\tag{10}
$$

$n=3$, $C=3$, $\beta_2=1/(1+C^2)=0.1$을 넣는다. $V-1=0.9\cdot8/0.999=7.2072$이고, 세 스텝의 $v$는 $8.2072$, $1.7207$, $1.0721$이다. 이동량은 $\eta$ 단위로 $-1.0472$, $+0.7623$, $+0.9658$이고 합은 $+0.6809$이다. 평균 기울기는 $(3-1-1)/3=1/3>0$이라 내려가야 하지만 Adam은 올라간다. 같은 주기에서 SGD는 $-\eta$만큼 움직인다.

$\eta_t=\eta_0/\sqrt{t}$로 줄여도 달라지지 않는다. 한 주기 안에서 학습률의 비는 1로 가므로 이동량은 결국 $0.68\eta_t$에 가까운 양수가 되고, $\sum\eta_t=\infty$이므로 $\theta$는 $1$에 닿는다. 이후에는 $1$에서 약 $1.05\eta_t$ 이상 벗어나지 못한다. 극한 $\theta=1$은 평균 손실이 가장 큰 점이다.

$\beta_2=0.999$로 바꾸면 같은 문제에서 이동량은 약 $-0.521\eta$로 방향이 맞는다. 그러나 $\beta_2$를 먼저 고정하면 그 값에 맞는 반례를 다시 만들 수 있다. $\beta_1=0$이고 $C=n$이라 하자.

1. 내려가는 양: $V\ge(1-\beta_2)C^2$이므로 $C/\sqrt{V}\le1/\sqrt{1-\beta_2}$이다. $n$과 무관하다.
2. 분모의 감쇠: $1-\beta_2^n\ge1-\beta_2$이므로 식 (9)에서 $V-1\le n^2$이다. $J=\lceil2\log n/\log(1/\beta_2)\rceil$이면 $j\ge J$에서 $\beta_2^j(V-1)\le1$이다.
3. 올라가는 양: $J\le j\le n-1$인 스텝마다 분모가 $\sqrt2$ 이하이므로 합은 $(n-J)/\sqrt2$ 이상이다. $J$는 $\log n$ 차수라 이 값은 $n$과 함께 발산한다.

따라서 $n$을 충분히 크게 잡으면 $D>0$이다. Reddi 등은 $\beta_1<\sqrt{\beta_2}$인 임의의 상수 $\beta_1,\beta_2\in[0,1)$에 대해 이런 볼록 문제가 있음을 보였다.

원인은 분자와 분모가 같은 $g_t$를 공유한다는 데 있다. 드물게 오는 큰 기울기는 자기 자신이 키운 분모로 나뉘고, 그 기억이 사라진 뒤의 작은 기울기는 작은 분모로 나뉜다. AMSGrad는 $\tilde v_t=\max(\tilde v_{t-1},v_t)$로 최댓값을 기억한다. 그러면 학습률이 증가하지 않는 한 $\sqrt{\tilde v_t}/\eta_t$가 줄어들지 않는다. 위 주기에서는 분모가 $\sqrt{V}$로 고정되어 이동량이 $-\eta(C-(n-1))/\sqrt{V}$가 되고, 앞의 숫자로는 $-0.3491\eta$로 부호가 맞는다.

이 반례는 상수 $\beta_1,\beta_2$를 쓰는 Adam에 모든 볼록 문제를 포괄하는 수렴 보장이 없다는 뜻이다. 특정 문제에서 Adam이 실패한다는 예측은 아니다.

## L2 정규화와 분리된 감쇠가 갈라지는 지점

손실에 $\frac{\lambda'}{2}\lVert\boldsymbol{\theta}\rVert^2$을 더하는 것이 L2 정규화이고, 갱신할 때 가중치를 직접 $(1-\lambda)$배로 줄이는 것이 분리된 가중치 감쇠다. 여기서 $\lambda,\lambda'$은 고윳값이 아니라 감쇠 계수다. 기울기에 고정된 행렬 $\mathbf{M}$을 곱하는 갱신에서 둘을 나란히 적는다.

$$
\begin{aligned}
\text{L2:}\quad\boldsymbol{\theta}_t
&=\boldsymbol{\theta}_{t-1}
-\eta\mathbf{M}(\mathbf{g}_t+\lambda'\boldsymbol{\theta}_{t-1}) \\
&=(\mathbf{I}-\eta\lambda'\mathbf{M})\boldsymbol{\theta}_{t-1}
-\eta\mathbf{M}\mathbf{g}_t \\
\text{분리:}\quad\boldsymbol{\theta}_t
&=(1-\lambda)\boldsymbol{\theta}_{t-1}-\eta\mathbf{M}\mathbf{g}_t
\end{aligned}
\tag{11}
$$

모멘텀이 없는 SGD는 $\mathbf{M}=\mathbf{I}$이므로 $\lambda=\eta\lambda'$이면 두 식이 같다. 일반적으로 모든 $\boldsymbol{\theta}$에서 같으려면 $\eta\lambda'\mathbf{M}=\lambda\mathbf{I}$여야 한다. $\lambda>0$이고 $\mathbf{M}$이 단위행렬의 상수배가 아니면 이를 만족하는 $\lambda'$은 없다.

Adam에서 $\beta_1=0$이고 $\hat{\mathbf{v}}_t$를 고정된 값으로 보면 $\mathbf{M}$은 대각 성분이 $1/(\sqrt{\hat v_j}+\epsilon)$인 행렬이다. L2의 축소율은 좌표마다 $\eta\lambda'/(\sqrt{\hat v_j}+\epsilon)$으로 달라진다. $\lambda'=0.1$, $\epsilon=0$이고 두 좌표의 $\sqrt{\hat v_j}$가 $10$과 $0.1$이면 축소율은 $0.01\eta$와 $\eta$로 100배 차이가 난다. 기울기가 큰 좌표일수록 덜 줄어든다.

실제 Adam에서는 $\lambda'\boldsymbol{\theta}$가 $\hat{\mathbf{v}}_t$에도 들어간다. 첫 스텝에서 손실의 기울기가 0인 좌표를 보자. $\lambda'>0$, $\theta_j\ne0$, $\epsilon=0$이면 $\hat m_1=\lambda'\theta_j$, $\hat v_1=(\lambda'\theta_j)^2$이고 갱신량은 $\eta\operatorname{sign}(\theta_j)$이다. 정규화 계수가 약분되어 사라진다. AdamW는 감쇠를 모멘트 밖에 둔다.

$$
\boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}
-\eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}
-\lambda\boldsymbol{\theta}_{t-1}
$$

고정된 대각 전처리에서는 분리된 감쇠도 어떤 정규화 항에 대응한다. $\mathbf{M}$의 대각 성분을 $1/s_j$ ($s_j>0$)라 하고 손실에 $\frac{\lambda}{2\eta}\sum_js_j\theta_j^2$을 더하면, 그 기울기 $\frac{\lambda}{\eta}s_j\theta_j$에 $\eta/s_j$가 곱해져 $\lambda\theta_j$가 남는다. 기울기 규모가 큰 좌표를 그만큼 강하게 규제하는 L2인 셈이다. 전처리 행렬을 곡률의 근사로 보는 관점은 [헤시안과 자연경사, Muon의 직교화](/posts/math-second-order/)에서 이어진다.

## 시뮬레이션 비교와 옮겨 쓸 때의 주의점

아래 코드는 세 식을 유도와 다른 방법으로 확인한다. 식 (5)는 독립적인 SGD 궤적 20만 개의 표본 평균과 비교한다. 식 (8)은 Adam의 재귀식을 블랙박스로 두고 기울기 열 전체를 수치 최적화한 최댓값과 비교한다. 식 (10)은 반례를 직접 실행한 이동량과 비교하고, 학습률을 줄이며 사영까지 넣은 Adam과 AMSGrad의 마지막 위치도 출력한다.

```python
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(0)

# 식 (5): 이차함수 위 SGD의 정상 상태
h, eta, sigma, n = 1.0, 0.5, 1.0, 200_000
theta = np.full(n, 2.0)
for _ in range(60):
    theta -= eta * (h * theta + sigma * rng.standard_normal(n))
floor = eta * sigma**2 / (h * (2 - eta * h))
se = (theta**2).std() / np.sqrt(n)
print(f"SGD floor    formula={floor:.5f} sample={np.mean(theta**2):.5f} se={se:.5f}")

# 식 (8): 재귀식으로 만든 비율을 기울기 열에 대해 최대화
def ratio(g, b1=0.9, b2=0.999):
    m = v = 0.0
    for x in g:
        m, v = b1 * m + (1 - b1) * x, b2 * v + (1 - b2) * x**2
    return m / (1 - b1**len(g)) / np.sqrt(v / (1 - b2**len(g)))

def bound(t, b1=0.9, b2=0.999):
    geo = sum((b1**2 / b2) ** k for k in range(t))
    front = (1 - b1) / (1 - b1**t) * np.sqrt((1 - b2**t) / (1 - b2))
    return front * np.sqrt(geo)

starts = np.abs(rng.standard_normal((5, 10)))
best = max(-minimize(lambda g: -ratio(g), s).fun for s in starts)
print(f"step bound   formula={bound(10):.5f} numeric max={best:.5f}")

# 식 (10): 기울기 3, -1, -1이 반복되는 반례
def run(T, lr, lim, ams=False, C=3.0, b2=0.1):
    th = v = vmax = 0.0
    for t in range(1, T + 1):
        g = C if t % 3 == 1 else -1.0
        v = b2 * v + (1 - b2) * g * g
        vmax = max(vmax, v)
        th -= lr(t) * g / np.sqrt(vmax if ams else v)
        th = min(lim, max(-lim, th))
    return th

V = 1 + 0.9 * (3**2 - 1) / (1 - 0.1**3)
drift = -3 / np.sqrt(V) + sum(1 / np.sqrt(1 + 0.1**j * (V - 1)) for j in (1, 2))
sim = run(93, lambda t: 1.0, 1e9) - run(90, lambda t: 1.0, 1e9)
print(f"cycle drift  formula={drift:.5f} simulated={sim:.5f}")
decay = lambda t: 0.5 / np.sqrt(t)
print(f"final theta  Adam={run(30000, decay, 1.0):.4f}",
      f"AMSGrad={run(30000, decay, 1.0, ams=True):.4f}")
```

```text
SGD floor    formula=0.33333 sample=0.33442 se=0.00105
step bound   formula=1.04311 numeric max=1.04311
cycle drift  formula=0.68095 simulated=0.68095
final theta  Adam=1.0000 AMSGrad=-0.9980
```

첫 줄의 두 값은 표본 오차 안에서, 둘째와 셋째 줄의 두 값은 수치 오차 안에서 일치한다. 마지막 줄에서 Adam은 최악점 $1$ 쪽에, AMSGrad는 최적점 $-1$ 쪽에 있다.

식을 코드나 다른 논문으로 옮길 때 결과가 달라지는 지점은 다음과 같다.

- **모멘텀의 $(1-\beta)$**: $\mathbf{u}_t=\beta\mathbf{u}_{t-1}+\mathbf{g}_t$로 쓰는 구현은 $\mathbf{u}_0=\mathbf{0}$일 때 $\mathbf{u}_t=\mathbf{m}_t/(1-\beta)$이다. $\beta=0.9$에서 같은 학습률을 넣으면 걸음이 10배가 되므로 학습률에 $(1-\beta)$를 곱해 옮긴다.
- **$2/L$과 $1/L$**: GD의 손실 감소는 $\eta<2/L$까지 성립하지만, 식 (3)과 (4)의 상수는 $\eta_t\le1/L$을 썼다.
- **평균과 마지막 반복점**: 식 (4)는 궤적 전체의 평균 기울기에 대한 상계다. $\boldsymbol{\theta}_T$의 기울기나 손실에 대한 상계로 읽을 수 없다.
- **보정에 쓰는 $t$**: $t=0$이면 0으로 나눈다. 모멘트는 유지한 채 $t$만 1로 되돌리면 이미 편향이 없는 값을 다시 나누게 되어, $\beta_1=0.9$, $\beta_2=0.999$에서 첫 걸음이 약 $1/c_1\approx0.32$배로 줄어든다.
- **감쇠 계수의 단위**: 감쇠 항에 학습률을 곱해 $\eta\lambda\boldsymbol{\theta}$로 쓰는 구현의 $\lambda$는 식 (11)의 $\lambda$를 $\eta$로 나눈 값이다. 같은 숫자를 옮기면 감쇠 세기가 달라진다.

## 리뷰에서 이 식들이 놓이는 자리

- [Adam: A Method for Stochastic Optimization](/posts/adam-a-method-for-stochastic-optimization/): 리뷰의 식 (1), (3), (4)가 이 글의 편향 보정 유도와 같은 내용이고, 기호표에서 "한 번에 움직이는 거리의 대략적인 상한"으로 적은 $\alpha$의 정확한 배율이 식 (8)이다.
- [Why Warmup the Learning Rate?](/posts/why-warmup-the-learning-rate-underlying-mechanis/): GI-Adam은 $v_0=g_0^2$으로 시작하면서 보정을 그대로 두며, 그 결과로 나오는 $\eta_t=\eta_{\text{trgt}}\sqrt{1-\beta_2^t}$가 초기값이 0이 아닐 때의 계산이다.
- [Decoupled Weight Decay Regularization](/posts/decoupled-weight-decay-regularization/): SGDW와 AdamW 알고리즘에서 감쇠 항을 더하는 위치의 차이가 식 (11)의 두 갱신이고, 리뷰의 등가 조건 $\lambda'=\lambda/\alpha$는 $\mathbf{M}=\mathbf{I}$인 경우다.
- [The Road Less Scheduled](/posts/road-less-scheduled/): 정리 1은 매끄러움 대신 볼록성과 $G$-Lipschitz 조건을 쓰고 스텝을 $D/(G\sqrt{T})$로 두어 $DG/\sqrt{T}$ 상계를 얻는다. 반복 수에 맞춰 스텝을 줄이면 $1/\sqrt{T}$가 나온다는 점이 식 (4) 뒤의 선택과 같다.
- [Why Gradient Clipping Accelerates Training](/posts/why-gradient-clipping-accelerates-training-a-the/): 리뷰의 식 (1)이 이 글의 $L$-매끄러움이며, 논문은 이를 $L_0+L_1\lVert\nabla f\rVert$로 완화해 고정 스텝 $1/L$보다 클리핑이 유리한 조건을 찾는다.

## 참고문헌

- Diederik P. Kingma, Jimmy Ba, *Adam: A Method for Stochastic Optimization*, arXiv 2014. <https://arxiv.org/abs/1412.6980>
- Léon Bottou, Frank E. Curtis, Jorge Nocedal, *Optimization Methods for Large-Scale Machine Learning*, arXiv 2016. <https://arxiv.org/abs/1606.04838>
- Sashank J. Reddi, Satyen Kale, Sanjiv Kumar, *On the Convergence of Adam and Beyond*, arXiv 2019. <https://arxiv.org/abs/1904.09237>
- Ilya Loshchilov, Frank Hutter, *Decoupled Weight Decay Regularization*, arXiv 2017. <https://arxiv.org/abs/1711.05101>
