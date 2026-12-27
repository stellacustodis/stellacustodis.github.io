---
title: "이산 확산과 연속시간 마르코프 연쇄"
date: 2026-12-27 09:16:00 +0900
categories:
  - AI
  - Math
tags: [math, discrete-diffusion, markov-chain, ctmc, masked-diffusion, elbo]
description: "전이 행렬과 사후분포에서 전이율 행렬, 역시간 확률비까지 유도하고 마스크 확산의 ELBO가 가중 교차 엔트로피로 줄어드는 과정을 따라간다."
permalink: /posts/math-discrete-diffusion/
math: true
---

[LLaDA](/posts/llada/)의 사전학습 손실은 마스크된 토큰의 교차 엔트로피를 더한 뒤 $1/t$를 곱한다. $t$는 각 토큰을 가린 확률이고 $m$은 마스크 토큰이다.

$$
-\mathbb{E}_{t,\mathbf{x}_0,\mathbf{x}_t}\Bigl[\frac{1}{t}\sum_{l=1}^{L}
\mathbb{1}[x_t^l=m]\log p_{\boldsymbol{\theta}}(x_0^l\mid\mathbf{x}_t)\Bigr]
$$

빈칸 맞히기 손실에 $1/t$를 곱하면 왜 음의 로그우도의 상한이 되는가. 답은 토큰을 가리는 마르코프 연쇄의 사후분포에 있다. 이 글은 전이 행렬에서 출발해 연속시간 전이율과 역시간 전이율을 구하고, 마지막에 이 가중치를 유도한다.

시간은 $t=0$이 데이터, $t=1$(이산 단계면 $T$)이 노이즈다. 전이 확률 행렬은 $\mathbf{P}$, 전이율 행렬은 $\mathbf{Q}$로 쓴다. D3PM 계열 논문의 $\mathbf{Q}_t$는 여기서 $\mathbf{P}_t$이고, MDLM의 $\alpha_t$는 여기서 $a_t$다. $\mathbf{e}_i$는 $i$번째 원소만 1인 벡터, $\mathbf{1}$은 모든 원소가 1인 벡터다.

## 전이 행렬의 곱과 두 가지 커널

상태가 유한 집합 $\{1,\dots,K\}$에 있다고 하자. 한 단계 전이를 행렬로 적는다.

$$
[\mathbf{P}_t]_{ij}=q(x_t=j\mid x_{t-1}=i),\qquad
[\mathbf{P}_t]_{ij}\ge 0,\qquad \mathbf{P}_t\mathbf{1}=\mathbf{1}
$$

행이 출발 상태, 열이 도착 상태다. 두 단계 전이는 중간 상태를 합해서 얻는다.

$$
\begin{aligned}
q(x_2=j\mid x_0=k)
&=\sum_i q(x_2=j,\,x_1=i\mid x_0=k) && \text{주변화}\\
&=\sum_i q(x_2=j\mid x_1=i)\,q(x_1=i\mid x_0=k) && \text{마르코프 성질}\\
&=\sum_i[\mathbf{P}_1]_{ki}[\mathbf{P}_2]_{ij}=[\mathbf{P}_1\mathbf{P}_2]_{kj} && \text{행렬곱의 정의}
\end{aligned}
$$

같은 계산을 반복하면 누적 전이는 $\bar{\mathbf{P}}_t=\mathbf{P}_1\mathbf{P}_2\cdots\mathbf{P}_t$다. 앞선 시각의 행렬이 왼쪽에 온다. 분포를 열벡터 $\mathbf{p}_t$로 쓰면 $\mathbf{p}_t^\top=\mathbf{p}_0^\top\bar{\mathbf{P}}_t$다. $\bar{\mathbf{P}}_t$를 알면 중간 단계를 거치지 않고 $x_0$에서 $x_t$를 바로 뽑을 수 있다.

### 교체 분포 하나로 묶기

자주 쓰는 두 커널은 같은 꼴이다. 확률 $1-\beta_t$로 제자리에 남고, 확률 $\beta_t$로 고정된 분포 $\boldsymbol{\pi}$에서 새 상태를 뽑는다. $0\le\beta_t\le1$이고 $\boldsymbol{\pi}^\top\mathbf{1}=1$이다.

$$
\mathbf{P}_t=(1-\beta_t)\mathbf{I}+\beta_t\boldsymbol{\Pi},\qquad
\boldsymbol{\Pi}=\mathbf{1}\boldsymbol{\pi}^\top
$$

- 균일 커널은 $\boldsymbol{\pi}=\mathbf{1}/K$다.
- 흡수(마스크) 커널은 $K$개 토큰에 $m$을 더한 $K+1$개 상태에서 $\boldsymbol{\pi}=\mathbf{e}_m$이다. $m$에서 출발하는 행은 $(1-\beta_t)\mathbf{e}_m^\top+\beta_t\mathbf{e}_m^\top=\mathbf{e}_m^\top$이므로 한 번 $m$이 되면 빠져나오지 않는다.

$\boldsymbol{\Pi}$는 제곱해도 자신이다.

$$
\boldsymbol{\Pi}^2=\mathbf{1}(\boldsymbol{\pi}^\top\mathbf{1})\boldsymbol{\pi}^\top
=\mathbf{1}\boldsymbol{\pi}^\top=\boldsymbol{\Pi}
$$

이 성질로 두 행렬의 곱을 전개한다. $a$, $b$는 $[0,1]$의 스칼라다.

$$
\begin{aligned}
&\bigl(a\mathbf{I}+(1-a)\boldsymbol{\Pi}\bigr)\bigl(b\mathbf{I}+(1-b)\boldsymbol{\Pi}\bigr)\\
&=ab\,\mathbf{I}+\bigl[a(1-b)+(1-a)b+(1-a)(1-b)\bigr]\boldsymbol{\Pi} && \boldsymbol{\Pi}^2=\boldsymbol{\Pi}\\
&=ab\,\mathbf{I}+(1-ab)\boldsymbol{\Pi} && \text{괄호 전개}
\end{aligned}
$$

곱해도 꼴이 유지되고 유지 계수만 곱해진다. $t$에 대한 귀납법으로 다음을 얻는다.

$$
\bar{\mathbf{P}}_t=a_t\mathbf{I}+(1-a_t)\boldsymbol{\Pi},\qquad
a_t=\prod_{s=1}^{t}(1-\beta_s)
$$

$a_t$는 $t$단계 동안 교체가 한 번도 일어나지 않을 확률이다. 원소로 쓰면 $q(x_t=j\mid x_0=k)=a_t\delta_{jk}+(1-a_t)\pi_j$다. 마스크 커널에서는 토큰 $k$가 확률 $a_t$로 남고 확률 $1-a_t$로 $m$이 된다. 다른 토큰으로 바뀔 확률은 0이다.

$a_s>0$이면 $s$에서 $t$까지의 전이도 같은 꼴이고, 유지 확률은 $a_t/a_s$다. $\beta_t=1/(T-t+1)$을 넣으면 $a_t=\prod_{s=1}^{t}\frac{T-s}{T-s+1}=1-t/T$가 되어 가려진 비율이 단계마다 똑같이 늘어난다.

## 사후분포는 전방 확률 세 개로 정해진다

역과정을 학습하려면 $x_0$를 알 때 한 단계 전 상태의 분포가 필요하다. $s<t$이고 $q(x_t=j\mid x_0=k)>0$이라고 하자.

$$
\begin{aligned}
&q(x_s=i\mid x_t=j,\,x_0=k)\\
&=\frac{q(x_t=j\mid x_s=i,\,x_0=k)\,q(x_s=i\mid x_0=k)}{q(x_t=j\mid x_0=k)} && \text{베이즈 규칙}\\
&=\frac{q(x_t=j\mid x_s=i)\,q(x_s=i\mid x_0=k)}{q(x_t=j\mid x_0=k)} && \text{마르코프 성질}
\end{aligned}
\tag{1}
$$

세 인자가 모두 전방 전이 행렬의 원소이므로 학습할 것이 없다.

### 균일 커널의 손 계산

$K=4$, $\beta_1=0.2$, $\beta_2=0.5$로 둔다. $a_1=0.8$, $a_2=0.8\times0.5=0.4$다. $x_0=1$, $x_2=2$일 때 $x_1$의 분포를 구한다.

- $q(x_1\mid x_0=1)$: 제자리는 $0.8+0.2/4=0.85$, 나머지는 각각 $0.05$다.
- $q(x_2=2\mid x_1)$: $x_1=2$이면 $0.5+0.5/4=0.625$, 나머지는 각각 $0.125$다.
- $q(x_2=2\mid x_0=1)=(1-0.4)/4=0.15$다.

| $x_1$ | $q(x_1\mid x_0)$ | $q(x_2\mid x_1)$ | 곱 | 사후확률 |
|---|---:|---:|---:|---:|
| 1 | 0.85 | 0.125 | 0.10625 | 17/24 ≈ 0.7083 |
| 2 | 0.05 | 0.625 | 0.03125 | 5/24 ≈ 0.2083 |
| 3 | 0.05 | 0.125 | 0.00625 | 1/24 ≈ 0.0417 |
| 4 | 0.05 | 0.125 | 0.00625 | 1/24 ≈ 0.0417 |

곱의 합은 $0.15$로 분모와 같다. 두 끝점이 아닌 상태 3, 4에도 확률이 남는다.

### 마스크 커널에서는 두 점만 남는다

$x_0=k\ne m$이라고 하자. $x_t=j\ne m$이면 $j=k$이고 그동안 가려진 적이 없으므로 $x_s=k$가 확률 1이다. $x_t=m$이면 $0\le a_t<a_s$라는 조건에서 식 (1)에 두 경우를 대입한다.

$$
\begin{aligned}
q(x_s=m\mid x_t=m,x_0=k)&=\frac{1\cdot(1-a_s)}{1-a_t}\\
q(x_s=k\mid x_t=m,x_0=k)&=\frac{(1-a_t/a_s)\,a_s}{1-a_t}=\frac{a_s-a_t}{1-a_t}
\end{aligned}
\tag{2}
$$

두 값의 합은 1이다. $a_s=0.8$, $a_t=0.4$이면 $m$으로 남아 있을 확률은 $0.2/0.6=1/3$, 토큰이었을 확률은 $0.4/0.6=2/3$다.

### 신경망이 들어가는 자리

생성할 때는 $x_0$를 모른다. 전확률 법칙으로 $x_0$를 지운다. 합은 $q(x_0=k\mid x_t=j)>0$인 $k$에 대해 취한다.

$$
q(x_s=i\mid x_t=j)=\sum_k q(x_s=i\mid x_t=j,x_0=k)\,q(x_0=k\mid x_t=j)
$$

모르는 것은 마지막 인자뿐이다. 이것을 신경망 출력으로 바꾸면 역전이 $p_{\boldsymbol{\theta}}(x_s\mid x_t)$가 된다.

## 단계를 잘게 쪼개면 전이율 행렬이 남는다

이제 시간을 연속으로 둔다. $[\mathbf{P}(s,t)]_{ij}=q(x_t=j\mid x_s=i)$라고 쓰면 $\mathbf{P}(s,s)=\mathbf{I}$이고, 앞의 두 단계 계산과 같은 이유로 $s\le t\le u$에서 $\mathbf{P}(s,u)=\mathbf{P}(s,t)\mathbf{P}(t,u)$다. 상태는 유한하고, 연속인 행렬 $\mathbf{Q}(t)$가 있어 짧은 구간의 전이가 다음과 같이 전개된다고 가정한다. 나머지 $o(h)$는 $t$에 대해 균등하게 작다고 둔다.

$$
\mathbf{P}(t,t+h)=\mathbf{I}+h\,\mathbf{Q}(t)+o(h),\qquad h\downarrow0
$$

이 $\mathbf{Q}(t)$가 **전이율 행렬**(생성 행렬)이다. $i\ne j$이면 $[\mathbf{P}(t,t+h)]_{ij}\ge0$을 $h$로 나눈 극한이므로 $Q_{ij}(t)\ge0$이다. $\mathbf{P}(t,t+h)\mathbf{1}=\mathbf{1}$에 전개를 넣으면 $h\mathbf{Q}(t)\mathbf{1}+o(h)=\mathbf{0}$이므로 행의 합은 0이다. 따라서 $Q_{ii}(t)=-\sum_{j\ne i}Q_{ij}(t)$이고, $-Q_{ii}(t)$는 상태 $i$를 떠나는 총 전이율이다. 전이율은 단위 시간당 양이므로 1보다 클 수 있다.

### Kolmogorov 방정식

끝 시각을 조금 늘린다.

$$
\begin{aligned}
\mathbf{P}(s,t+h)-\mathbf{P}(s,t)
&=\mathbf{P}(s,t)\bigl[\mathbf{P}(t,t+h)-\mathbf{I}\bigr] && \text{구간 합성}\\
&=\mathbf{P}(s,t)\bigl[h\,\mathbf{Q}(t)+o(h)\bigr] && \text{전개 대입}
\end{aligned}
$$

$h$로 나누고 극한을 취하면 전방 방정식이다. 시작 시각을 $s-h$로 당기면 $\mathbf{P}(s-h,t)=\mathbf{P}(s-h,s)\mathbf{P}(s,t)$이고, $\mathbf{Q}$가 연속이므로 $\mathbf{P}(s-h,s)=\mathbf{I}+h\mathbf{Q}(s)+o(h)$다. 이때 $\mathbf{P}(s,t)-\mathbf{P}(s-h,t)=-[h\mathbf{Q}(s)+o(h)]\mathbf{P}(s,t)$에서 후방 방정식이 나온다.

$$
\begin{aligned}
\partial_t\mathbf{P}(s,t)&=\mathbf{P}(s,t)\,\mathbf{Q}(t) && \text{전방}\\
\partial_s\mathbf{P}(s,t)&=-\mathbf{Q}(s)\,\mathbf{P}(s,t) && \text{후방}
\end{aligned}
$$

전방 방정식의 왼쪽에 $\mathbf{p}_0^\top$를 곱하면($s=0$) $\frac{d}{dt}\mathbf{p}_t^\top=\mathbf{p}_t^\top\mathbf{Q}(t)$다. 원소로 풀고 $Q_{jj}=-\sum_{i\ne j}Q_{ji}$를 넣는다.

$$
\begin{aligned}
\frac{d}{dt}p_t(j)
&=\sum_{i\ne j}p_t(i)Q_{ij}(t)+p_t(j)Q_{jj}(t) && \text{대각 분리}\\
&=\sum_{i\ne j}\bigl[p_t(i)Q_{ij}(t)-p_t(j)Q_{ji}(t)\bigr] && \text{행 합이 0}
\end{aligned}
\tag{3}
$$

들어오는 확률에서 나가는 확률을 뺀 식이다. 연속 상태에서 [연속방정식](/posts/math-fokker-planck/)이 하는 일을 이산 상태에서 한다.

### 행렬지수로 풀기

$\mathbf{Q}$가 시간에 무관하면 해는 행렬지수다.

$$
e^{t\mathbf{Q}}=\sum_{n=0}^{\infty}\frac{t^n}{n!}\mathbf{Q}^n,\qquad
\frac{d}{dt}e^{t\mathbf{Q}}=\sum_{n=1}^{\infty}\frac{t^{n-1}}{(n-1)!}\mathbf{Q}^{n}=e^{t\mathbf{Q}}\mathbf{Q}
$$

유한 행렬에서 이 급수는 절대수렴하므로 항별로 미분할 수 있다. 해는 하나뿐이다. $\mathbf{P}(t)$가 $\dot{\mathbf{P}}=\mathbf{P}\mathbf{Q}$, $\mathbf{P}(0)=\mathbf{I}$를 만족하면 $\frac{d}{dt}[\mathbf{P}(t)e^{-t\mathbf{Q}}]=\mathbf{P}\mathbf{Q}e^{-t\mathbf{Q}}-\mathbf{P}\mathbf{Q}e^{-t\mathbf{Q}}=\mathbf{0}$이므로 $\mathbf{P}(t)e^{-t\mathbf{Q}}=\mathbf{I}$다.

전이율이 $\mathbf{Q}(t)=\beta(t)\mathbf{Q}$처럼 스칼라 배로만 변하면 $B=\int_s^t\beta(u)\,du$로 두고 $\mathbf{P}(s,t)=e^{B\mathbf{Q}}$다. 연쇄법칙으로 미분하면 $\beta(t)e^{B\mathbf{Q}}\mathbf{Q}$가 되어 전방 방정식을 만족한다. 서로 다른 시각의 $\mathbf{Q}(t)$가 교환되지 않으면 $\exp(\int\mathbf{Q}(u)du)$가 해라는 보장이 없다.

앞의 두 커널에 대응하는 전이율은 $\mathbf{Q}=\boldsymbol{\Pi}-\mathbf{I}$다. $\boldsymbol{\Pi}^2=\boldsymbol{\Pi}$를 쓰면 $\mathbf{Q}^2=\boldsymbol{\Pi}-2\boldsymbol{\Pi}+\mathbf{I}=-\mathbf{Q}$이고, 반복하면 $n\ge1$에서 $\mathbf{Q}^n=(-1)^{n-1}\mathbf{Q}$다.

$$
\begin{aligned}
e^{B\mathbf{Q}}
&=\mathbf{I}+\sum_{n=1}^{\infty}\frac{(-1)^{n-1}B^n}{n!}\mathbf{Q} && \text{거듭제곱 대입}\\
&=\mathbf{I}+(1-e^{-B})\mathbf{Q} && \text{지수 급수}\\
&=e^{-B}\mathbf{I}+(1-e^{-B})\boldsymbol{\Pi} && \mathbf{Q}=\boldsymbol{\Pi}-\mathbf{I}
\end{aligned}
$$

이산 단계의 누적곱과 같은 꼴이고 유지 확률만 바뀌었다.

$$
a_t=\exp\Bigl(-\int_0^t\beta(u)\,du\Bigr),\qquad
\beta(t)=-\frac{\dot a_t}{a_t}\quad(a_t>0)
$$

$a_t=1-t$이면 $\beta(t)=1/(1-t)$다. 전이율은 $t\to1$에서 발산하므로 방정식은 $[0,1)$에서 쓰고, $a_1=0$은 극한으로 얻는다.

## 시간을 뒤집으면 전이율에 확률비가 붙는다

마르코프 성질은 현재가 주어지면 과거와 미래가 독립이라는 뜻이라 시간 방향에 대칭이다. 그래서 뒤집은 과정도 마르코프 연쇄다. $p_t(j)>0$이고 $i\ne j$일 때 짧은 역방향 전이를 베이즈 규칙으로 쓴다.

$$
\begin{aligned}
q(x_{t-h}=i\mid x_t=j)
&=\frac{p_{t-h}(i)\,[\mathbf{P}(t-h,t)]_{ij}}{p_t(j)} && \text{베이즈 규칙}\\
&=\frac{p_{t-h}(i)}{p_t(j)}\bigl[h\,Q_{ij}(t)+o(h)\bigr] && i\ne j\\
&=h\,\frac{p_t(i)}{p_t(j)}Q_{ij}(t)+o(h) && p_t\text{의 연속성}
\end{aligned}
$$

$h$의 계수가 역시간 전이율 $\tilde{\mathbf{Q}}(t)$다.

$$
\tilde Q_{ji}(t)=\frac{p_t(i)}{p_t(j)}\,Q_{ij}(t)\quad(i\ne j),\qquad
\tilde Q_{jj}(t)=-\sum_{i\ne j}\tilde Q_{ji}(t)
\tag{4}
$$

이 전이율이 주변분포를 거꾸로 되돌리는지 확인하자. 모든 상태에서 $p_t>0$이라고 둔다.

$$
\begin{aligned}
\sum_j p_t(j)\tilde Q_{ji}(t)
&=\sum_{j\ne i}p_t(j)\tilde Q_{ji}(t)-p_t(i)\sum_{j\ne i}\tilde Q_{ij}(t) && \text{대각 분리}\\
&=\sum_{j\ne i}\bigl[p_t(i)Q_{ij}(t)-p_t(j)Q_{ji}(t)\bigr] && \text{식 (4)}\\
&=-\frac{d}{dt}p_t(i) && \text{식 (3)}
\end{aligned}
$$

시간이 줄어드는 방향의 변화율과 같다. 연속 상태의 [역시간 SDE](/posts/math-reverse-sde/)에서 $\nabla\log p_t$가 하던 역할을 여기서는 확률비 $p_t(i)/p_t(j)$가 맡는다. 이산 상태에는 미분할 방향이 없으므로 이웃 상태와의 비를 쓴다.

확률비는 조건부 비의 평균이기도 하다. $p_0(k)\,q(x_t=i\mid x_0=k)>0$인 모든 $k$에서 $q(x_t=j\mid x_0=k)>0$이면 분자와 분모에 같은 값을 곱할 수 있다.

$$
\begin{aligned}
\frac{p_t(i)}{p_t(j)}
&=\sum_k\frac{p_0(k)\,q(x_t=j\mid x_0=k)}{p_t(j)}\cdot
\frac{q(x_t=i\mid x_0=k)}{q(x_t=j\mid x_0=k)}\\
&=\mathbb{E}_{q(x_0\mid x_t=j)}\left[
\frac{q(x_t=i\mid x_0)}{q(x_t=j\mid x_0)}\right]
\end{aligned}
$$

끝점을 고정한 전이율을 사후분포로 평균하면 전체 전이율이 된다. [플로우 매칭](/posts/math-flow-matching/)에서 조건부 속도를 평균해 주변 속도를 얻는 것과 같은 구조이고, 이산 플로우 매칭이 이 구조를 쓴다.

### 마스크된 시퀀스의 역전이율

길이 $L$인 시퀀스 $\mathbf{x}_0\sim p_{\text{data}}$의 각 위치를 독립으로 가린다고 하자. 데이터에는 $m$이 없다. 시간 $h$ 안에 두 위치가 함께 바뀔 확률은 $h^2$ 차수이므로, 전이율이 0이 아닌 이동은 한 위치만 바꾼다.

$\mathbf{x}$에서 보이는 위치의 집합을 $U$라 하자. $\mathbf{x}$가 나오려면 $U$의 토큰이 데이터와 일치하면서 남고 나머지는 모두 가려져야 한다.

$$
p_t(\mathbf{x})=a_t^{\vert U\vert}(1-a_t)^{L-\vert U\vert}\,
p_{\text{data}}(\mathbf{x}_0^U=\mathbf{x}^U)
$$

$x^l=m$인 위치에 토큰 $i$를 넣은 시퀀스를 $\mathbf{x}^{l\leftarrow i}$라 하면 보이는 위치가 하나 늘어난다. $0<a_t<1$, $p_t(\mathbf{x})>0$에서 비를 구하고 $\beta(t)=-\dot a_t/a_t$를 곱한다.

$$
\begin{aligned}
\frac{p_t(\mathbf{x}^{l\leftarrow i})}{p_t(\mathbf{x})}
&=\frac{a_t}{1-a_t}\,p_{\text{data}}(x_0^l=i\mid\mathbf{x}_0^U=\mathbf{x}^U)\\
\beta(t)\,\frac{p_t(\mathbf{x}^{l\leftarrow i})}{p_t(\mathbf{x})}
&=\frac{-\dot a_t}{1-a_t}\,p_{\text{data}}(x_0^l=i\mid\mathbf{x}_0^U=\mathbf{x}^U)
\end{aligned}
\tag{5}
$$

시간은 앞의 계수에만 들어 있다. 토큰 분포는 보이는 토큰만으로 정해지므로, 신경망에 $t$를 넣지 않아도 정답을 표현할 수 있다.

토큰 하나($L=1$)로 확인하자. $p_0=(0.7,0.3)$, $a_t=1-t$, $t=0.6$이면 $p_t=(0.28,\,0.12,\,0.6)$이고 마지막이 $m$이다. $\beta=1/0.4=2.5$다. $m\to1$의 역전이율은 $(0.28/0.6)\times2.5=7/6$, $m\to2$는 $(0.12/0.6)\times2.5=0.5$다. 합은 $5/3=1/t$이고 비율은 $0.7:0.3$이다.

## 마스크 확산의 ELBO에서 교차 엔트로피만 남는다

격자 $0=t_0<t_1<\dots<t_T=1$을 잡고, $a_t$는 순감소하며 $a_0=1$, $a_1=0$이라고 하자. [ELBO](/posts/math-elbo/)에서 얻는 상한을 결과만 적는다.

$$
\begin{aligned}
-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0)
\le{}&D_{\mathrm{KL}}\bigl(q(\mathbf{x}_{t_T}\mid\mathbf{x}_0)\,\Vert\,p(\mathbf{x}_{t_T})\bigr)
+\sum_{n=1}^{T}\mathbb{E}_{q(\mathbf{x}_{t_n}\mid\mathbf{x}_0)}[D_n]\\
D_n={}&D_{\mathrm{KL}}\bigl(q(\mathbf{x}_{t_{n-1}}\mid\mathbf{x}_{t_n},\mathbf{x}_0)
\,\Vert\,p_{\boldsymbol{\theta}}(\mathbf{x}_{t_{n-1}}\mid\mathbf{x}_{t_n})\bigr)
\end{aligned}
$$

$n=1$ 항에서는 $\mathbf{x}_{t_0}=\mathbf{x}_0$라서 첫 인자가 점질량이다. 이때 $D_1=-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0\mid\mathbf{x}_{t_1})$이므로 흔히 따로 적는 복원 항이 합 안에 들어 있다. $a_1=0$이면 $\mathbf{x}_{t_T}$는 확률 1로 전부 $m$이고, 사전분포도 전부 $m$으로 두면 첫 KL은 0이다.

### 한 위치의 KL

모델에는 세 가지를 가정한다. 역전이는 $\mathbf{x}_t$가 주어지면 위치별로 독립이다. 위치 $l$의 예측 $f_{\boldsymbol{\theta}}^l(\cdot\mid\mathbf{x}_t)$는 $m$에 확률을 주지 않는다. 이미 보이는 위치에서는 예측을 그 토큰의 점질량으로 고정한다. 전방 사후분포도 위치별로 독립이므로 시퀀스의 KL은 위치별 KL의 합이다.

$s=t_{n-1}$, $t=t_n$, $\rho=(1-a_s)/(1-a_t)$로 줄여 쓴다. 보이는 위치에서는 두 분포가 같은 점질량이라 KL이 0이다. 가려진 위치에서는 식 (2)에 따라 다음과 같다.

| 사건 | 전방 사후분포 | 모델 |
|---|---|---|
| $x_s^l=m$ | $\rho$ | $\rho$ |
| $x_s^l=x_0^l$ | $1-\rho$ | $(1-\rho)f_{\boldsymbol{\theta}}^l(x_0^l\mid\mathbf{x}_t)$ |

전방 사후분포가 0인 토큰은 [KL 발산](/posts/math-kl-divergence/)에 기여하지 않는다. $f_{\boldsymbol{\theta}}^l(x_0^l\mid\mathbf{x}_t)>0$이라고 하고, $\rho=0$이면 $0\log0=0$으로 읽는다.

$$
\begin{aligned}
D_{\mathrm{KL}}
&=\rho\log\frac{\rho}{\rho}+(1-\rho)\log\frac{1-\rho}{(1-\rho)f_{\boldsymbol{\theta}}^l(x_0^l\mid\mathbf{x}_t)} && \text{KL의 정의}\\
&=-(1-\rho)\log f_{\boldsymbol{\theta}}^l(x_0^l\mid\mathbf{x}_t) && \text{약분}\\
&=\frac{a_s-a_t}{1-a_t}\,c^l(\mathbf{x}_t) && c^l=-\log f_{\boldsymbol{\theta}}^l
\end{aligned}
$$

$m$으로 남을 확률이 모델과 정확히 같아서 그 항이 사라지고, 토큰을 맞히는 항만 남는다. 전체 상한은 다음과 같다.

$$
\mathcal{L}_T=\sum_{n=1}^{T}\frac{a_{t_{n-1}}-a_{t_n}}{1-a_{t_n}}\,
\mathbb{E}\Bigl[\sum_{l=1}^{L}\mathbb{1}[x_{t_n}^l=m]\,c^l(\mathbf{x}_{t_n})\Bigr]
\tag{6}
$$

### 연속시간 극한과 $1/t$

위치 $l$이 가려질 확률은 $1-a_t$이므로 기댓값에서 이 인자를 꺼낼 수 있다.

$$
\mathbb{E}\bigl[\mathbb{1}[x_t^l=m]\,c^l(\mathbf{x}_t)\bigr]
=(1-a_t)\,\mathbb{E}\bigl[c^l(\mathbf{x}_t)\mid x_t^l=m\bigr]
$$

$g(t)=\sum_l\mathbb{E}[c^l(\mathbf{x}_t)\mid x_t^l=m]$로 두면 $\mathcal{L}_T=\sum_n(a_{t_{n-1}}-a_{t_n})\,g(t_n)$이다. $g$가 $[0,1]$에서 연속이고 $a_t$가 연속 미분 가능하면, 격자를 잘게 할 때 이 합은 적분으로 수렴한다.

$$
\begin{aligned}
\mathcal{L}_\infty
&=\int_0^1(-\dot a_t)\,g(t)\,dt\\
&=\int_0^1\frac{-\dot a_t}{1-a_t}\,
\mathbb{E}\Bigl[\sum_{l=1}^{L}\mathbb{1}[x_t^l=m]\,c^l(\mathbf{x}_t)\Bigr]dt
\end{aligned}
$$

가중치는 식 (5)의 역전이율 계수와 같다. $a_t=1-t$를 넣으면 $-\dot a_t/(1-a_t)=1/t$가 되어 도입의 손실이 나온다.

$f_{\boldsymbol{\theta}}$가 $t$를 입력으로 받지 않으면 $g$는 가림 확률 $u=1-a_t$로만 정해진다. $du=-\dot a_t\,dt$로 치환하면 스케줄이 식에서 사라진다. 이때 연속시간 상한은 $a_t$를 어떻게 고르든 같다.

### 가린 개수로 바꿔 쓰기

$f_{\boldsymbol{\theta}}$가 $t$를 받지 않으면 $u$에 대한 적분을 손으로 할 수 있다. 가려진 위치의 집합을 $M$, 그 개수를 $k=\vert M\vert$, 손실 합을 $S(M)=\sum_{l\in M}c^l$이라 하자.

$$
\begin{aligned}
&\int_0^1\frac{1}{u}\sum_{M\ne\emptyset}u^{k}(1-u)^{L-k}S(M)\,du\\
&=\sum_{M\ne\emptyset}S(M)\int_0^1u^{k-1}(1-u)^{L-k}\,du && \text{유한합 교환}\\
&=\sum_{M\ne\emptyset}\frac{(k-1)!\,(L-k)!}{L!}\,S(M) && \text{베타 적분}\\
&=\frac{1}{L}\sum_{k=1}^{L}\frac{L}{k}\Bigl[\tbinom{L}{k}^{-1}\sum_{\vert M\vert=k}S(M)\Bigr] && \text{개수별로 묶음}
\end{aligned}
$$

마지막 줄은 $k$를 $\{1,\dots,L\}$에서 균등하게 뽑고, 정확히 $k$개를 비복원으로 가린 뒤 $L/k$를 곱한 기댓값이다.

### 토큰 두 개로 세어 보기

데이터가 $(A,A)$와 $(B,B)$ 두 가지이고 확률이 각각 $1/2$이라고 하자. 예측은 참 조건부 분포로 둔다. 한쪽이 보이면 다른 쪽을 확률 1로 맞히므로 손실은 0이다. 둘 다 가려지면 위치마다 $\log2$씩, 합해서 $2\log2$다. 가림 확률이 $u$이면 둘 다 가려질 확률은 $u^2$이므로 식 (6)의 기댓값은 $2u^2\log2$다.

- 연속시간: $\int_0^1\frac{1}{u}\cdot2u^2\log2\,du=\log2\approx0.6931$.
- $T$단계, $a_{t_n}=1-n/T$: 가중치는 $\frac{1/T}{n/T}=\frac{1}{n}$이고, 합은 $\sum_{n=1}^{T}\frac{1}{n}\cdot\frac{2n^2}{T^2}\log2=\bigl(1+\frac{1}{T}\bigr)\log2$다.

$T=1$이면 $1.3863$, $T=2$이면 $1.0397$, $T=4$이면 $0.8664$다. 데이터의 음의 로그확률은 $\log2$이므로 연속시간 상한은 이 예에서 등호가 된다. $T=1$에서 두 배가 되는 까닭은 두 위치를 한꺼번에 독립으로 뽑기 때문이다. 이 모델은 데이터에 없는 $(A,B)$도 확률 $1/4$로 만든다.

연속시간 극한에서는 한 번에 한 토큰만 열린다. 여는 순서가 무작위인 자기회귀 분해를 순서에 대해 평균한 것과 같다. 예측이 참 조건부 분포이면 어느 순서에서나 확률의 연쇄 법칙으로 합이 $-\log p_{\text{data}}(\mathbf{x}_0)$가 된다.

## 미분방정식, 역방향 표본, 엔트로피로 맞춰 보기

아래 코드는 세 가지를 비교한다. 첫째, 전방 방정식을 수치로 푼 행렬과 닫힌 식을 비교한다. 둘째, $p_1$에서 뽑은 표본을 식 (4)의 전이율로 되돌려 $p_0$와 비교한다. 셋째, 토큰 세 개의 임의 결합분포에서 식 (6)의 평균을 구해 데이터 엔트로피와 비교한다.

```python
from itertools import product
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

rng = np.random.default_rng(0)
K = 4
Q = np.full((K, K), 1 / K) - np.eye(K)         # 균일 커널: Pi - I
beta = lambda t: 0.5 + 3.0 * t
a = lambda t: np.exp(-(0.5 * t + 1.5 * t**2))  # exp(-beta의 적분)

# 1) Kolmogorov 전방 방정식의 수치 해와 닫힌 식
rhs = lambda t, y: (y.reshape(K, K) @ (beta(t) * Q)).ravel()
ode = solve_ivp(rhs, (0, 1), np.eye(K).ravel(), rtol=1e-10, atol=1e-12)
closed = a(1) * np.eye(K) + (1 - a(1)) / K
gap = np.abs(ode.y[:, -1].reshape(K, K) - closed).max()
print(f"전방 방정식과 닫힌 식의 최대 차이: {gap:.1e}")

# 2) 확률비로 만든 역전이율로 p_1 표본을 되돌린다
p0 = np.array([0.5, 0.3, 0.15, 0.05])
marginal = lambda t: a(t) * p0 + (1 - a(t)) / K
n, steps = 100_000, 200
x = rng.choice(K, size=n, p=marginal(1))
for i in range(steps, 0, -1):
    t = (i - 0.5) / steps
    pt = marginal(t)
    R = beta(t) * Q.T * pt[None, :] / pt[:, None]  # R[j, i] = Q[i, j] p(i) / p(j)
    np.fill_diagonal(R, 0.0)
    np.fill_diagonal(R, -R.sum(axis=1))
    cum = expm(R / steps).cumsum(axis=1)
    x = (rng.random(n)[:, None] > cum[x, :-1]).sum(axis=1)
print("데이터 분포 p_0:", p0)
print("역시간 표본 빈도:", np.round(np.bincount(x, minlength=K) / n, 3))

# 3) 참 조건부 분포를 쓴 마스크 ELBO와 데이터 엔트로피
L, V = 3, 3
p = rng.dirichlet(np.ones(V**L)).reshape((V,) * L)
def masked_ce(u):
    total = 0.0
    for mask in product([0, 1], repeat=L):
        M = [l for l in range(L) if mask[l]]
        weight = u ** len(M) * (1 - u) ** (L - len(M))
        visible = p.sum(axis=tuple(M), keepdims=True)
        for l in M:
            joint = p.sum(axis=tuple(k for k in M if k != l), keepdims=True)
            total -= weight * (p * np.log(joint / visible)).sum()
    return total
bounds = [sum(masked_ce(i / T) / i for i in range(1, T + 1)) for T in (1, 8, 512)]
print("T=1, 8, 512의 상한:", np.round(bounds, 4))
print("데이터 엔트로피:", round(float(-(p * np.log(p)).sum()), 4))
```

```text
전방 방정식과 닫힌 식의 최대 차이: 1.4e-11
데이터 분포 p_0: [0.5  0.3  0.15 0.05]
역시간 표본 빈도: [0.502 0.299 0.149 0.05 ]
T=1, 8, 512의 상한: [3.244  3.1471 3.1308]
데이터 엔트로피: 3.1305
```

첫 줄의 차이는 적분기의 오차 수준이다. 역시간 표본의 빈도는 표본 오차 안에서 $p_0$와 일치한다. 마스크 ELBO의 상한은 격자를 잘게 나눌수록 내려가 데이터 엔트로피에 가까워진다. 보이는 토큰이 많을수록 조건부 엔트로피가 커지지 않으므로 $g$는 가림 확률에 대해 감소하지 않고, 오른쪽 끝값으로 만든 합은 적분보다 작아지지 않는다.

## 결과가 달라지는 실수

**행과 열의 규약.** 이 글의 식은 $\mathbf{p}_t^\top=\mathbf{p}_0^\top\bar{\mathbf{P}}_t$다. 균일 커널은 대칭 행렬이라 전치를 빠뜨려도 티가 나지 않는다. 마스크 커널에서 $\bar{\mathbf{P}}_t\mathbf{p}_0$를 계산하면 합이 1인 분포가 나온다는 보장이 없다.

**역전이율의 방향.** $j\to i$ 역전이율에는 반대 방향인 $i\to j$의 전방 전이율이 들어간다. 마스크 커널에서 $Q_{mi}$를 쓰면 값이 0이라 토큰이 하나도 열리지 않는다. 확률비의 분자는 도착 상태의 확률이다.

**균일 커널의 $\beta_t$.** $\beta_t$는 새로 뽑을 확률이고, 뽑은 결과가 원래 상태일 수도 있다. 실제로 바뀔 확률은 $\beta_t(K-1)/K$다. $K=4$, $\beta_t=0.5$이면 $0.375$다. 바뀔 확률을 $\beta_t$로 정의한 코드에 이 글의 $a_t$를 그대로 넣으면 노이즈 양이 달라진다.

**$x_0$ 예측을 평균하는 위치.** 식 (1)의 사후분포를 예측 확률로 평균하는 것과, 정규화하기 전의 분자를 평균한 뒤 정규화하는 것은 다르다. 앞의 균일 커널 예에서 $x_2=2$이고 예측이 $x_0=1$과 $x_0=2$에 $1/2$씩이라고 하자. $x_1=1$의 확률은 첫 방법에서 $0.360$, 둘째 방법에서 $0.161$이다. 둘째 방법은 $q(x_t\mid x_0=k)$를 가중치로 한 번 더 곱한다. 마스크 커널에서 $x_t=m$이면 이 값이 모든 토큰에서 $1-a_t$로 같아 두 방법이 일치한다.

**끝점의 $a_1$.** 사전분포를 전부 $m$으로 두었는데 $a_1>0$이면, $q$가 확률을 주는 시퀀스에 사전분포가 0을 준다. 첫 KL이 무한대가 된다. $a_1=0$을 정확히 맞추거나 사전분포를 바꿔야 상한이 의미를 갖는다.

**$1/t$ 추정량의 분산.** 기댓값이 유한해도 분산은 무한대일 수 있다. 위치 $l$ 하나만 가려진 경우의 이차 모멘트는 $\int_0^1u^{-2}\cdot u(1-u)^{L-1}\,\mathbb{E}[(c^l)^2]\,du$이다. 나머지가 다 보여도 $c^l$이 0이 아니면 $u\to0$에서 $1/u$로 발산한다. 개수 $k$를 뽑는 형태는 가중치가 $L$을 넘지 않으므로, $c^l$이 유계이면 분산이 유한하다.

## 이 식들이 나오는 리뷰

- [D3PM](/posts/structured-denoising-diffusion-models-in-discret/): uniform과 absorbing 전이 행렬을 정의하고, 흡수 상태에서 $\beta_t=(T-t+1)^{-1}$의 누적 유지 확률이 $1-t/T$가 됨을 상호정보량 스케줄과 연결한다.
- [MDLM](/posts/simple-and-effective-masked-diffusion-language-m/): 식 (6)이 이 글의 식 (2)이고, 식 (9)에서 `[MASK]` 예측 확률을 0으로 두어 얻는 식 (8)이 가중 교차 엔트로피 (6)이다.
- [LLaDA](/posts/llada/): 식 (10)의 $s/t$와 $(t-s)/t$는 식 (2)에 $a_t=1-t$를 넣은 값이고, 식 (3)의 $1/t$와 식 (14)의 $L/l$은 같은 적분의 두 형태다.
- [Discrete Flow Matching](/posts/discrete-flow-matching/): 시간 방향이 반대라 $\kappa_{1-t}=a_t$로 읽으면, 식 (24)의 계수 $\dot\kappa_t/(1-\kappa_t)$가 식 (5)의 $-\dot a_t/(1-a_t)$에 대응한다.
- [Pyramid Diffusion](/posts/pyramid-diffusion-for-fine-3d-large-scene-genera/): 식 (1)에서 복셀 레이블에 균등 전이의 누적곱을 적용하고, 식 (2)에서 사후분포를 예측한 $\tilde{\mathbf{X}}_0$로 평균해 역전이를 만든다.

## 참고문헌

- Jacob Austin, Daniel D. Johnson, Jonathan Ho 외, *Structured Denoising Diffusion Models in Discrete State-Spaces*, arXiv 2021. <https://arxiv.org/abs/2107.03006>
- Andrew Campbell, Joe Benton, Valentin De Bortoli 외, *A Continuous Time Framework for Discrete Denoising Models*, arXiv 2022. <https://arxiv.org/abs/2205.14987>
- Itai Gat, Tal Remez, Neta Shaul 외, *Discrete Flow Matching*, arXiv 2024. <https://arxiv.org/abs/2407.15595>
- J. R. Norris, *Markov Chains*, Cambridge University Press 1997. <https://doi.org/10.1017/CBO9780511810633>
