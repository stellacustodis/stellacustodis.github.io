---
title: "브라운 운동과 이토 공식"
date: 2026-12-27 09:09:00 +0900
categories:
  - AI
  - Math
tags: [math, sde, brownian-motion, ito-calculus, diffusion]
description: "브라운 운동의 이차변동에서 이토 적분과 이토 공식을 유도하고, 선형 SDE의 평균·분산 방정식으로 VP·VE 전이분포를 계산한다."
permalink: /posts/math-ito-calculus/
math: true
---

[Score SDE 리뷰](/posts/score-sde/)의 식 (29)에는 전이 커널 세 개가 나온다. 그중 VP SDE $d\mathbf{x}=-\tfrac12\beta(t)\mathbf{x}\,dt+\sqrt{\beta(t)}\,d\mathbf{w}$의 커널은 평균이 $e^{-\frac12\int_0^t\beta(s)ds}\,\mathbf{x}_0$이고 좌표별 분산이 $1-e^{-\int_0^t\beta(s)ds}$인 가우시안이다. 평균은 노이즈 항을 지운 ODE를 풀어도 나온다. 분산은 그렇지 않다. $x^2$을 보통의 연쇄법칙으로 미분하면 $2x\,dx$뿐이고, 여기에는 분산을 키우는 항이 없다.

빠진 항은 테일러 전개의 2차항 $\tfrac12\cdot2\cdot(dx)^2=\beta(t)\,dt$다. 브라운 운동의 증분은 크기가 $\sqrt{dt}$라서 제곱해도 $dt$ 차수로 남는다. 아래에서는 $dw^2=dt$의 정확한 뜻에서 출발해 이토 적분과 이토 공식을 유도하고, VP와 VE의 전이분포까지 계산한다. 시간은 $t=0$이 데이터, $t=T$가 노이즈다.

## 브라운 운동과 이차변동

**브라운 운동** $w_t$는 다음 네 조건을 만족하는 확률과정이다.

1. $w_0=0$이다.
2. 겹치지 않는 구간의 증분은 서로 독립이다.
3. $s<t$이면 $w_t-w_s\sim\mathcal{N}(0,t-s)$다.
4. 경로 $t\mapsto w_t$는 확률 1로 연속이다.

$d$차원 브라운 운동 $\mathbf{w}_t$는 각 좌표가 서로 독립인 1차원 브라운 운동이다. 서로 다른 시각의 공분산은 $s<t$일 때 $w_t=w_s+(w_t-w_s)$로 나누어 구한다.

$$
\begin{aligned}
\mathbb{E}[w_sw_t]
&=\mathbb{E}[w_s^2]+\mathbb{E}[w_s(w_t-w_s)] && \text{(전개)}\\
&=s+\mathbb{E}[w_s]\,\mathbb{E}[w_t-w_s] && \text{(조건 3, 조건 2)}\\
&=s=\min(s,t) && \text{(평균이 0)}
\end{aligned}
$$

구간 $[0,T]$를 길이 $h=T/n$인 소구간 $n$개로 나누고 $t_k=kh$, $\Delta w_k=w_{t_{k+1}}-w_{t_k}$로 쓴다. $\Delta w_k$의 표준편차는 $\sqrt h$다. 차분몫 $\Delta w_k/h$의 분산은 $h/h^2=1/h$이므로 $h\to0$에서 발산한다. 따라서 $dw/dt$를 보통의 도함수로 다룰 수 없고, SDE는 적분식으로 정의해야 한다.

증분 제곱의 합 $Q_n=\sum_{k=0}^{n-1}\Delta w_k^2$의 극한을 **이차변동**이라 한다. 평균은 조건 3에서 바로 나온다.

$$
\mathbb{E}[Q_n]=\sum_{k=0}^{n-1}h=nh=T
$$

분산에는 가우시안의 4차 적률이 필요하다. $z\sim\mathcal{N}(0,1)$의 밀도를 $\varphi(z)$라 하면 $z\varphi(z)=-\varphi'(z)$이고, 경계에서 $z^3\varphi(z)\to0$이므로 부분적분으로 다음을 얻는다.

$$
\mathbb{E}[z^4]=\int z^3\cdot z\varphi(z)\,dz
=\bigl[-z^3\varphi(z)\bigr]_{-\infty}^{\infty}+3\int z^2\varphi(z)\,dz=3
$$

$\Delta w_k=\sqrt h\,z$이므로 $\mathbb{E}[\Delta w_k^4]=3h^2$이다. 증분이 독립이라 분산은 더해진다.

$$
\begin{aligned}
\operatorname{Var}(Q_n)
&=\sum_{k=0}^{n-1}\left(\mathbb{E}[\Delta w_k^4]-\mathbb{E}[\Delta w_k^2]^2\right) && \text{(독립인 항의 분산 합)}\\
&=n(3h^2-h^2)=2nh^2=\frac{2T^2}{n} && (h=T/n)
\end{aligned}
$$

$n\to\infty$에서 분산이 0이므로 $Q_n$은 상수 $T$로 제곱평균 수렴한다. 미분 가능한 함수는 다르다. 도함수의 크기가 $C$ 이하인 함수 $u$에서는 $\sum_k(\Delta u_k)^2\le nC^2h^2=C^2T^2/n\to0$이다.

이토 공식에서는 가중치가 붙은 합이 필요하다. $c_t$가 시각 $t$까지의 정보로만 정해지고(이 성질을 **적응**이라 한다) 연속이며 $\vert c_t\vert\le C$라고 하자. $M_n=\sum_kc_k(\Delta w_k^2-h)$의 제곱평균을 계산한다. $j<k$인 교차항에서 $c_j(\Delta w_j^2-h)c_k$는 시각 $t_k$까지의 정보로 정해지므로 $\Delta w_k^2-h$와 독립이고, 뒤 인자의 평균이 0이라 교차항은 사라진다. 대각항만 남는다.

$$
\mathbb{E}[M_n^2]=\sum_{k=0}^{n-1}\mathbb{E}[c_k^2]\cdot2h^2\le 2C^2Th\to0
$$

$\sum_kc_kh$는 리만 합이므로 다음 극한을 얻는다.

$$
\sum_{k=0}^{n-1}c_k\,\Delta w_k^2\;\longrightarrow\;\int_0^Tc_t\,dt
\tag{1}
$$

$dw^2=dt$는 식 (1)의 줄임말이다. 증분 하나가 $\Delta w_k^2=h$라는 뜻이 아니다. $\Delta w_k^2$의 표준편차는 $\sqrt2\,h$로 평균 $h$보다 크다. 많은 항을 더할 때 요동이 상쇄되어 평균만 남는다.

다른 곱도 같은 방법으로 센다. $\sum_kh\,\Delta w_k$는 평균이 0이고 분산이 $nh^2\cdot h=Th^2\to0$이다. 독립인 두 브라운 운동에 대해 $\sum_k\Delta w_k^{(i)}\Delta w_k^{(j)}$는 평균이 0이고 분산이 $nh^2=T^2/n\to0$이다. 그래서 곱셈 규칙은 다음과 같다.

$$
dt\,dt=0,\qquad dt\,dw_i=0,\qquad dw_i\,dw_j=\delta_{ij}\,dt
$$

## 이토 적분은 왼쪽 끝점에서 계산한다

$\int_0^Tc_t\,dw_t$를 정의한다. $c_t$는 시각 $t$와 표본점 $\omega$(브라운 경로 하나를 고르는 변수)의 함수로서 $(t,\omega)$에 대해 가측이고, 적응이며, $\mathbb{E}\int_0^Tc_t^2\,dt<\infty$라고 가정한다. 먼저 $c_t$가 각 소구간에서 상수 $c_k$인 계단 과정일 때 다음 합으로 정의한다.

$$
I=\sum_{k=0}^{n-1}c_k\,\Delta w_k
$$

피적분함수를 구간의 왼쪽 끝점에서 평가하므로 $c_k$는 $\Delta w_k$와 독립이다. 여기서 두 성질이 나온다. 첫째, 평균은 0이다.

$$
\mathbb{E}[I]=\sum_k\mathbb{E}[c_k]\,\mathbb{E}[\Delta w_k]=0
$$

둘째, 제곱의 기댓값은 다음과 같다.

$$
\begin{aligned}
\mathbb{E}[I^2]
&=\sum_k\mathbb{E}[c_k^2\Delta w_k^2]+2\sum_{j<k}\mathbb{E}[c_j\Delta w_j\,c_k\,\Delta w_k] && \text{(제곱의 전개)}\\
&=\sum_k\mathbb{E}[c_k^2]\,h+2\sum_{j<k}\mathbb{E}[c_j\Delta w_j\,c_k]\,\mathbb{E}[\Delta w_k] && \text{(}\Delta w_k\text{는 }t_k\text{까지의 정보와 독립)}\\
&=\sum_k\mathbb{E}[c_k^2]\,h && (\mathbb{E}[\Delta w_k]=0)
\end{aligned}
$$

마지막 합은 계단 과정의 시간 적분이다. 이것이 **이토 등거리성**이다.

$$
\mathbb{E}\left[\left(\int_0^Tc_t\,dw_t\right)^2\right]=\mathbb{E}\int_0^Tc_t^2\,dt
\tag{2}
$$

일반적인 $c_t$는 계단 과정 $c^{(m)}$으로 근사한다. 위의 가측성, 적응, 제곱적분 가능성 아래 $\mathbb{E}\int(c-c^{(m)})^2dt\to0$인 적응 계단 과정이 존재한다는 사실은 Øksendal의 책에 있는 결과를 받아들인다. 적분의 차에 식 (2)를 적용하면 $\mathbb{E}[(I_m-I_l)^2]=\mathbb{E}\int(c^{(m)}-c^{(l)})^2dt\to0$이다. 따라서 $I_m$은 제곱평균의 뜻에서 코시 수열이고, 그 극한을 이토 적분으로 정의한다. 평균 0과 식 (2)는 극한에서도 유지된다.

$c_t$가 결정론적 함수이면 계단 합은 독립인 가우시안의 합이다. [독립인 가우시안의 합은 가우시안](/posts/math-gaussian/)이고, 가우시안의 제곱평균 극한도 가우시안이다. 그러므로 다음이 성립한다.

$$
\int_0^Tc(t)\,dw_t\sim\mathcal{N}\left(0,\int_0^Tc(t)^2\,dt\right)
$$

피적분함수가 확률적인 예로 $\int_0^Tw\,dw$를 정의대로 계산한다. $w_{k+1}=w_k+\Delta w_k$를 제곱하면 $w_{k+1}^2-w_k^2=2w_k\Delta w_k+\Delta w_k^2$이다. $k$에 대해 더하면 좌변은 망원합으로 $w_T^2$이 된다.

$$
\sum_kw_k\Delta w_k=\frac12\left(w_T^2-\sum_k\Delta w_k^2\right)
\;\longrightarrow\;
\int_0^Tw_t\,dw_t=\frac12w_T^2-\frac12T
$$

보통의 적분이라면 $\tfrac12w_T^2$이다. $-\tfrac12T$는 이차변동에서 왔다. 평균은 $\tfrac12(T-T)=0$이고, 분산은 $\tfrac14\operatorname{Var}(w_T^2)=\tfrac14\cdot2T^2=\tfrac12T^2$이다. 식 (2)로 계산한 $\int_0^T\mathbb{E}[w_t^2]\,dt=\int_0^Tt\,dt=\tfrac12T^2$과 같다.

## 이토 공식의 유도

$x_t$가 $dx=f_t\,dt+g_t\,dw$를 따른다고 하자. 이 표기는 $x_t=x_0+\int_0^tf_s\,ds+\int_0^tg_s\,dw_s$라는 적분식의 줄임말이다. 함수 $\phi(x,t)$에 대해 $\phi(x_t,t)$의 미분을 구한다.

유도에서는 $\phi$의 3차까지의 편미분이 연속이고 유계이며, $f_t$와 $g_t$가 가측이고 적응이며 유계라고 가정한다. 또 $f_t,g_t$가 소구간마다 상수 $f_k,g_k$인 경우를 계산한다. 일반적인 계수는 이토 적분을 정의할 때처럼 계단 과정으로 근사해 극한을 취한다.

결과 자체는 더 약한 조건에서 성립한다. $f_t,g_t$가 가측이고 적응이며 확률 1로 $\int_0^T\vert f_t\vert\,dt<\infty$, $\int_0^Tg_t^2\,dt<\infty$이고, $\phi$가 $x$로 두 번, $t$로 한 번 연속 미분 가능하면 된다. 이 확장은 증명 없이 받아들인다. 이때 $dw$ 적분은 피적분함수 제곱의 시간 적분이 정해진 수준에 닿는 시각에서 잘라 정의하고 그 수준을 올린 극한이다. 평균 0과 식 (2)는 피적분함수가 앞 절의 제곱적분 조건을 만족할 때만 쓴다.

$\Delta x_k=f_kh+g_k\Delta w_k$이고, 테일러 정리로 한 스텝의 변화를 전개한다. 모든 편미분은 $(x_k,t_k)$에서 평가한다.

$$
\Delta\phi_k=\phi_t\,h+\phi_x\,\Delta x_k+\tfrac12\phi_{xx}\,\Delta x_k^2+\phi_{xt}\,h\,\Delta x_k+\tfrac12\phi_{tt}\,h^2+R_k
$$

나머지는 $\vert R_k\vert\le C(h+\vert\Delta x_k\vert)^3$을 만족한다. 2차항의 $\Delta x_k^2$을 펼치면 다음과 같다.

$$
\Delta x_k^2=f_k^2h^2+2f_kg_k\,h\,\Delta w_k+g_k^2\,\Delta w_k^2
$$

$\Delta w_k$의 크기는 $h^{1/2}$이고 스텝 수는 $n=T/h$다. 각 항의 크기와 합의 극한은 다음 표와 같다.

| 항 | 한 스텝의 크기 | 모두 더한 뒤 |
|---|---|---|
| $\phi_t\,h$ | $h$ | $\int\phi_t\,dt$ |
| $\phi_x f_k\,h$ | $h$ | $\int\phi_x f\,dt$ |
| $\phi_x g_k\,\Delta w_k$ | $h^{1/2}$ | $\int\phi_x g\,dw$ |
| $\tfrac12\phi_{xx}g_k^2\,\Delta w_k^2$ | $h$ | $\tfrac12\int\phi_{xx}g^2\,dt$, 식 (1) |
| $h\,\Delta w_k$가 붙은 항 | $h^{3/2}$ | $O(h^{1/2})\to0$ |
| $h^2$이 붙은 항 | $h^2$ | $O(h)\to0$ |
| $R_k$ | $h^{3/2}$ | $O(h^{1/2})\to0$ |

셋째 줄은 크기가 $h^{1/2}$인 항을 $T/h$개 더하지만 발산하지 않는다. 각 항의 평균이 0이고 서로 상관이 없어 분산이 $n\cdot h=T$ 차수로 쌓이기 때문이다. 넷째 줄은 $c_k=\phi_{xx}g_k^2$으로 두고 식 (1)을 적용했다. 남은 네 항을 모으면 **이토 공식**이다.

$$
d\phi=\left(\phi_t+f\,\phi_x+\tfrac12g^2\,\phi_{xx}\right)dt+g\,\phi_x\,dw
\tag{3}
$$

보통의 연쇄법칙과 다른 점은 $\tfrac12g^2\phi_{xx}\,dt$ 하나다. $\phi$가 $x$에 대해 1차식이면 이 항은 0이다.

양변에 기댓값을 취한다. $\mathbb{E}\int(g\phi_x)^2dt<\infty$이면 이토 적분의 평균이 0이므로 $dw$ 항이 사라진다. $dt$ 항의 계수도 절대적분 가능하고 그 기댓값이 $t$에 대해 연속이면 다음이 성립한다.

$$
\frac{d}{dt}\mathbb{E}[\phi(x_t,t)]=\mathbb{E}\left[\phi_t+f\,\phi_x+\tfrac12g^2\,\phi_{xx}\right]
$$

이 식의 미분을 부분적분으로 밀도에 옮기면 [Fokker-Planck 방정식](/posts/math-fokker-planck/)이 된다.

벡터 SDE $d\mathbf{x}=\mathbf{f}\,dt+\mathbf{G}\,d\mathbf{w}$에서는 2차항만 새로 계산하면 된다. $\mathbf{H}=\nabla_{\mathbf{x}}^2\phi$라 하고 곱셈 규칙을 쓴다.

$$
\begin{aligned}
\tfrac12\,d\mathbf{x}^\top\mathbf{H}\,d\mathbf{x}
&=\tfrac12\sum_{i,j}H_{ij}\sum_{k,l}G_{ik}G_{jl}\,dw_k\,dw_l && (dt\text{가 붙은 곱은 0})\\
&=\tfrac12\sum_{i,j}H_{ij}\sum_kG_{ik}G_{jk}\,dt && (dw_k\,dw_l=\delta_{kl}\,dt)\\
&=\tfrac12\operatorname{tr}\left(\mathbf{G}\mathbf{G}^\top\mathbf{H}\right)dt && (\mathbf{H}\text{가 대칭})
\end{aligned}
$$

따라서 다변수 이토 공식은 다음과 같다.

$$
d\phi=\left(\phi_t+\mathbf{f}^\top\nabla\phi+\tfrac12\operatorname{tr}(\mathbf{G}\mathbf{G}^\top\nabla^2\phi)\right)dt+(\nabla\phi)^\top\mathbf{G}\,d\mathbf{w}
$$

$\mathbf{G}=g(t)\mathbf{I}$이면 2차항은 $\tfrac12g^2\nabla^2\phi$의 대각합, 즉 라플라시안에 $\tfrac12g^2$을 곱한 값이다. $\phi(x,y)=xy$를 넣으면 $\phi_{xy}=1$이므로 곱의 미분 $d(xy)=x\,dy+y\,dx+dx\,dy$를 얻는다.

## 기하 브라운 운동과 스트라토노비치 적분

### 로그를 취하면 나오는 보정항

기하 브라운 운동은 노이즈의 크기가 상태에 비례하는 SDE다. $a,b$는 상수이고 $x_0>0$이다.

$$
dx=a\,x\,dt+b\,x\,dw
$$

$x>0$에서 $\phi=\log x$로 두면 $\phi_x=1/x$, $\phi_{xx}=-1/x^2$이다. 식 (3)에 $f=ax$, $g=bx$를 넣는다.

$$
d\log x=\left(ax\cdot\frac1x-\frac12b^2x^2\cdot\frac1{x^2}\right)dt+bx\cdot\frac1x\,dw=\left(a-\tfrac12b^2\right)dt+b\,dw
$$

우변의 계수가 상수라 바로 적분된다.

$$
x_t=x_0\exp\left(\left(a-\tfrac12b^2\right)t+b\,w_t\right)
$$

$\log x$는 $x\le0$에서 정의되지 않으므로 반대 방향으로 확인한다. $y=(a-\tfrac12b^2)t+bw$에 $\phi(y)=x_0e^y$를 적용하면 $\phi_y=\phi_{yy}=\phi$다. 식 (3)은 $d\phi=\phi\,(a-\tfrac12b^2)\,dt+\tfrac12b^2\phi\,dt+b\phi\,dw=a\phi\,dt+b\phi\,dw$를 준다. 원래 SDE를 만족하고 항상 양수다. 계수가 립시츠라 해가 유일하므로 이것이 그 해다.

평균에는 $\mathbb{E}[e^{bw_t}]$가 필요하다. 지수를 완전제곱으로 바꾸면 $bw-\frac{w^2}{2t}=-\frac{(w-bt)^2}{2t}+\frac{b^2t}{2}$이다. 첫 항은 $\mathcal{N}(bt,t)$ 밀도의 지수라 적분하면 1이 되고, $\mathbb{E}[e^{bw_t}]=e^{b^2t/2}$이 남는다. 따라서 $\mathbb{E}[x_t]=x_0e^{at}$이다. 반면 $w_t$의 중앙값은 0이므로 $x_t$의 중앙값은 $x_0e^{(a-b^2/2)t}$이다. $a=0.5$, $b=0.6$, $t=1$, $x_0=1$이면 평균은 $e^{0.5}=1.6487$, 중앙값은 $e^{0.32}=1.3771$이다.

### 양 끝점의 평균을 쓰면

스트라토노비치 적분은 피적분함수를 양 끝점의 평균으로 평가하고 $\circ\,dw$로 적는다.

$$
\int_0^Tc(x_t)\circ dw_t=\lim_{n\to\infty}\sum_k\tfrac12\bigl(c(x_k)+c(x_{k+1})\bigr)\Delta w_k
$$

$c$가 두 번 연속 미분 가능하고 $dx=f\,dt+g\,dw$일 때 이토 합과의 차이를 계산한다.

$$
\begin{aligned}
\sum_k\tfrac12\bigl(c(x_{k+1})-c(x_k)\bigr)\Delta w_k
&=\sum_k\tfrac12c'(x_k)\,\Delta x_k\,\Delta w_k+O(h^{1/2}) && \text{(1차 전개)}\\
&=\sum_k\tfrac12c'(x_k)\bigl(f_kh\,\Delta w_k+g_k\Delta w_k^2\bigr)+O(h^{1/2}) && (\Delta x_k\text{ 대입})\\
&\longrightarrow\tfrac12\int_0^Tc'(x_t)\,g_t\,dt && \text{(식 (1))}
\end{aligned}
$$

SDE의 확산 계수 $g(x,t)$에 $c=g$로 적용하면 변환식이 나온다.

$$
dx=f\,dt+g\circ dw
\quad\Longleftrightarrow\quad
dx=\left(f+\tfrac12g\,\partial_xg\right)dt+g\,dw
\tag{4}
$$

벡터의 경우 $i$번째 드리프트 보정은 $\tfrac12\sum_{j,k}G_{jk}\,\partial_{x_j}G_{ik}$다.

스트라토노비치 표기에서는 보통의 연쇄법칙이 성립한다. 식 (4)의 이토 형태에 식 (3)을 적용하면 $dt$ 항은 $\phi_t+f\phi_x+\tfrac12g\,g_x\,\phi_x+\tfrac12g^2\phi_{xx}$다. 한편 $(g\phi_x)\circ dw=g\phi_x\,dw+\tfrac12g\,\partial_x(g\phi_x)\,dt$이고, 이 식의 $dt$ 항은 $\tfrac12g\,g_x\,\phi_x+\tfrac12g^2\phi_{xx}$다. 두 보정이 정확히 상쇄되어 $d\phi=(\phi_t+f\phi_x)\,dt+(g\phi_x)\circ dw$가 된다. $dx=ax\,dt+bx\circ dw$의 해가 $x_0e^{at+bw_t}$인 것도 이 때문이다.

$g$가 시간에만 의존하면 $\partial_xg=0$이므로 두 해석은 같은 SDE다. VP와 VE가 여기에 해당한다.

### 네 구간으로 계산하기

$T=1$, $h=0.25$이고 증분이 $0.5,-0.3,0.4,0.2$인 경로로 $\int w\,dw$의 두 합을 비교한다.

| $k$ | $w_k$ | $\Delta w_k$ | $w_k\Delta w_k$ | $\tfrac12(w_k+w_{k+1})\Delta w_k$ | $\Delta w_k^2$ |
|---|---|---|---|---|---|
| 0 | 0 | 0.5 | 0 | 0.125 | 0.25 |
| 1 | 0.5 | -0.3 | -0.15 | -0.105 | 0.09 |
| 2 | 0.2 | 0.4 | 0.08 | 0.16 | 0.16 |
| 3 | 0.6 | 0.2 | 0.12 | 0.14 | 0.04 |
| 합 | | 0.8 | 0.05 | 0.32 | 0.54 |

왼쪽 끝점 합은 $\tfrac12(0.8^2-0.54)=0.05$, 평균 합은 $\tfrac12\cdot0.8^2=0.32$로 위의 항등식과 맞는다. 오른쪽 끝점을 쓰면 $\tfrac12(0.8^2+0.54)=0.59$다. 이 경로의 이차변동 0.54는 극한값 1과 차이가 크다. $n=4$일 때 $Q_n$의 표준편차가 $\sqrt{2/4}\approx0.707$이므로 드문 값이 아니다. 구간을 잘게 나누면 $Q_n$은 1로 모이지만, 왼쪽 합과 오른쪽 합의 차이는 $Q_n$과 같으므로 0이 되지 않는다. 리만 적분과 달리 평가 지점이 적분값을 바꾼다.

## 선형 SDE의 평균·분산 방정식과 VP, VE

확산 모델의 전방 과정은 드리프트가 상태에 선형이고 확산 계수가 시간만의 함수다. 등방 노이즈이므로 한 좌표만 계산한다. $a(t)$와 $g(t)$는 연속이라고 가정한다.

$$
dx=a(t)\,x\,dt+g(t)\,dw
$$

$A(t)=\int_0^ta(s)\,ds$로 두고 $\phi(x,t)=e^{-A(t)}x$에 식 (3)을 적용한다. $x$에 대해 1차식이라 $\phi_{xx}=0$이다.

$$
\begin{aligned}
d\left(e^{-A}x\right)&=\left(-a\,e^{-A}x+a\,x\,e^{-A}\right)dt+e^{-A}g\,dw=e^{-A}g\,dw && \text{(드리프트 상쇄)}\\
x_t&=e^{A(t)}x_0+\int_0^te^{A(t)-A(s)}g(s)\,dw_s && \text{(적분하고 }e^{A(t)}\text{를 곱함)}
\end{aligned}
$$

$x_0$를 고정하면 둘째 항은 결정론적 함수의 이토 적분이므로 $x_t$는 가우시안이다. 평균과 분산만 알면 전이분포가 정해진다.

평균 $m(t)=\mathbb{E}[x_t]$는 SDE의 기댓값에서 $m'=a\,m$이다. 분산은 $\phi=x^2$을 쓴다. $\phi_x=2x$, $\phi_{xx}=2$이므로 다음과 같다.

$$
d(x^2)=\left(2a\,x^2+g^2\right)dt+2g\,x\,dw
$$

기댓값을 취하면 $\frac{d}{dt}\mathbb{E}[x^2]=2a\,\mathbb{E}[x^2]+g^2$이다. $v=\mathbb{E}[x^2]-m^2$을 미분하고 $(m^2)'=2m\,m'=2a\,m^2$을 뺀다.

$$
m'(t)=a(t)\,m(t),\qquad v'(t)=2a(t)\,v(t)+g(t)^2
\tag{5}
$$

$g^2$은 이토 보정항에서 왔다. 이 항이 없으면 $v(0)=0$에서 출발한 분산은 계속 0이다.

행렬 계수 $d\mathbf{x}=\mathbf{F}(t)\mathbf{x}\,dt+\mathbf{G}(t)\,d\mathbf{w}$에서는 편차 $\mathbf{e}=\mathbf{x}-\mathbf{m}$이 $d\mathbf{e}=\mathbf{F}\mathbf{e}\,dt+\mathbf{G}\,d\mathbf{w}$를 따른다. 곱의 미분 $d(\mathbf{e}\mathbf{e}^\top)=d\mathbf{e}\,\mathbf{e}^\top+\mathbf{e}\,d\mathbf{e}^\top+d\mathbf{e}\,d\mathbf{e}^\top$에 기댓값을 취하면 공분산 $\mathbf{P}$의 방정식은 $\mathbf{P}'=\mathbf{F}\mathbf{P}+\mathbf{P}\mathbf{F}^\top+\mathbf{G}\mathbf{G}^\top$이다.

### VP SDE

$a=-\tfrac12\beta(t)$, $g^2=\beta(t)$이고 $B(t)=\int_0^t\beta(s)\,ds$라 하자. 평균은 $m(t)=e^{-B(t)/2}x_0$다. 분산 방정식은 $v'=-\beta v+\beta=\beta(1-v)$이다. $u=1-v$로 바꾸면 $u'=-\beta u$이므로 $u(t)=u(0)e^{-B(t)}$이고, 다음을 얻는다.

$$
v(t)=1+\bigl(v(0)-1\bigr)e^{-B(t)}
$$

$x_0$가 주어지면 $v(0)=0$이라 전이분포가 정해진다.

$$
p(\mathbf{x}_t\mid\mathbf{x}_0)=\mathcal{N}\left(e^{-B(t)/2}\mathbf{x}_0,\;\left(1-e^{-B(t)}\right)\mathbf{I}\right)
$$

$\mathbf{x}_t=\alpha_t\mathbf{x}_0+\sigma_t\boldsymbol{\epsilon}$ 표기로는 $\alpha_t=e^{-B(t)/2}$, $\sigma_t^2=1-e^{-B(t)}$이고 $\alpha_t^2+\sigma_t^2=1$이다. 데이터의 분산이 $v(0)=1$이면 모든 $t$에서 $v(t)=1$이다. variance preserving이라는 이름이 여기서 나온다. $\beta(t)=\beta_{\min}+t(\beta_{\max}-\beta_{\min})$이면 $B(t)=\beta_{\min}t+\tfrac12t^2(\beta_{\max}-\beta_{\min})$이다.

### VE SDE

$a=0$이고, 증가하는 노이즈 함수 $\sigma(t)$에 대해 $g^2=\frac{d}{dt}\sigma^2(t)$로 둔다. 식 (5)는 $m'=0$, $v'=\frac{d}{dt}\sigma^2(t)$가 되어 바로 적분된다.

$$
p(\mathbf{x}_t\mid\mathbf{x}_0)=\mathcal{N}\left(\mathbf{x}_0,\;\left[\sigma^2(t)-\sigma^2(0)\right]\mathbf{I}\right)
$$

기하 스케줄 $\sigma(t)=\sigma_{\min}(\sigma_{\max}/\sigma_{\min})^t$에서는 $\frac{d}{dt}\sigma^2=2\sigma\sigma'=2\sigma^2\log(\sigma_{\max}/\sigma_{\min})$이므로 $g(t)=\sigma(t)\sqrt{2\log(\sigma_{\max}/\sigma_{\min})}$이다.

### 스케줄에서 SDE로

반대로 $\alpha_t$와 $\sigma_t$를 먼저 정하고 SDE 계수를 구할 수 있다. 다루는 시간 구간에서 $\alpha_t>0$이고 $\alpha_t$와 $\sigma_t^2$이 연속 미분 가능하다고 가정한다. $\alpha_0=1$, $\sigma_0=0$일 때 $m=\alpha_tx_0$를 $m'=am$에 넣으면 $a=\alpha_t'/\alpha_t$이고, $v=\sigma_t^2$을 식 (5)의 둘째 식에 넣어 $g^2$에 대해 푼다.

$$
a(t)=\frac{d\log\alpha_t}{dt},\qquad g(t)^2=\frac{d\sigma_t^2}{dt}-2\,\frac{d\log\alpha_t}{dt}\,\sigma_t^2
\tag{6}
$$

$g^2\ge0$이려면 $\sigma_t^2/\alpha_t^2$이 감소하지 않아야 한다. $g^2=\alpha_t^2\,\frac{d}{dt}(\sigma_t^2/\alpha_t^2)$으로 묶이기 때문이다. 끝 시각에서 $\alpha_t=0$이 되는 스케줄은 $a(t)$가 그 시각에서 발산하므로 식 (6)을 끝 시각 직전까지만 쓸 수 있다.

## Euler-Maruyama로 두 스텝 계산하기

일반적인 SDE $dx=f(x,t)\,dt+g(x,t)\,dw$는 한 스텝 동안 계수를 왼쪽 끝점 값으로 고정해 이산화한다. $z_k\sim\mathcal{N}(0,1)$이다.

$$
x_{k+1}=x_k+f(x_k,t_k)\,h+g(x_k,t_k)\,\sqrt h\,z_k
\tag{7}
$$

노이즈에 $h$가 아니라 $\sqrt h$가 곱해지는 것은 $\Delta w_k$의 분산이 $h$이기 때문이다.

오차는 고정한 계수가 스텝 안에서 변하는 데서 생긴다. 엄밀한 증명은 오차의 누적을 그론월 부등식으로 묶지만, 여기서는 립시츠이고 매끄러운 계수를 가정하고 한 스텝의 오차 크기만 센다. $g(x_s)-g(x_k)\approx g\,\partial_xg\,(w_s-w_{t_k})$이므로 확산 항에서 버린 양은 앞에서 구한 $\int w\,dw$의 결과로 계산된다.

$$
g\,\partial_xg\int_{t_k}^{t_{k+1}}(w_s-w_{t_k})\,dw_s=\tfrac12\,g\,\partial_xg\left(\Delta w_k^2-h\right)
$$

제곱평균 크기는 $h$ 차수다. 평균이 0이고 스텝끼리 상관이 없으므로 $n$개를 더하면 $\sqrt n\,h=\sqrt{Th}$ 차수가 된다. 같은 브라운 경로 위에서 잰 오차가 $h^{1/2}$로 줄어드는 셈이고, 이를 강수렴 차수 $1/2$이라 한다. $g$가 $x$에 의존하지 않으면 이 항이 없어지고 다음 크기의 오차가 남아 강수렴 차수는 1이다. 기댓값 $\mathbb{E}[\phi(x_T)]$의 오차로 재는 약수렴 차수는 매끄러운 계수와 $\phi$에 대해 1이다.

선형 SDE에서는 평균과 분산의 오차를 정확히 추적할 수 있다. 식 (7)에 $f=ax$를 넣고 $z_k$가 $x_k$와 독립임을 쓴다.

$$
m_{k+1}=(1+a_kh)\,m_k,\qquad v_{k+1}=(1+a_kh)^2v_k+g_k^2h=v_k+h\left(2a_kv_k+g_k^2\right)+a_k^2h^2v_k
$$

식 (5)를 Euler 방법으로 적분한 식에 $a_k^2h^2v_k$가 더 붙은 모양이다. 스텝당 $O(h^2)$이므로 전체 오차는 $O(h)$다.

숫자를 넣는다. VP에서 $\beta=2$로 일정하고 $x_0=1.5$, $t=0.5$라 하자. $B=1$이므로 정확한 평균은 $1.5e^{-1/2}=0.90980$, 분산은 $1-e^{-1}=0.63212$다. 스텝이 $h=0.25$이면 $1-\tfrac12\beta h=0.75$, $\beta h=0.5$다.

$$
\begin{aligned}
m&:\;1.5\to0.75\cdot1.5=1.125\to0.75\cdot1.125=0.84375\\
v&:\;0\to0.5625\cdot0+0.5=0.5\to0.5625\cdot0.5+0.5=0.78125
\end{aligned}
$$

$h=0.125$이면 계수는 $0.875$와 $0.25$이고, 분산은 $0.25\to0.44141\to0.58795\to0.70015$로 간다.

| 방법 | 평균 | 분산 | 평균 오차 | 분산 오차 |
|---|---|---|---|---|
| 2스텝, $h=0.25$ | 0.84375 | 0.78125 | 0.06605 | 0.14913 |
| 4스텝, $h=0.125$ | 0.87927 | 0.70015 | 0.03053 | 0.06803 |
| 정확한 값 | 0.90980 | 0.63212 | | |

스텝을 반으로 줄이면 두 오차가 절반 가까이 줄어 약수렴 차수 1과 맞는다.

DDPM의 전방 스텝 $x_{k+1}=\sqrt{1-\beta_kh}\,x_k+\sqrt{\beta_kh}\,z_k$는 식 (7)과 조금 다르다. $\sqrt{1-\beta_kh}=1-\tfrac12\beta_kh+O(h^2)$이라 $h\to0$의 극한은 같은 VP SDE다. 대신 $v_k=1$이면 $(1-\beta_kh)+\beta_kh=1$이 되어 유한한 $h$에서도 분산이 정확히 보존된다.

다음 코드는 하나의 브라운 경로 묶음으로 이차변동, 이토 적분, VP 전이분포, 기하 브라운 운동의 공식을 표본과 비교한다.

```python
import numpy as np

rng = np.random.default_rng(0)
N, n, T = 40000, 500, 1.0          # 경로 수, 스텝 수, 끝 시각
h = T / n
t = np.arange(n) * h               # 왼쪽 끝점

x0, bmin, bmax = 1.5, 0.1, 8.0     # VP: beta(t) = bmin + t (bmax - bmin)
beta = bmin + t * (bmax - bmin)
a, b = 0.5, 0.6                    # 기하 브라운 운동

w = np.zeros(N)
quad = np.zeros(N)
left = np.zeros(N)                 # 이토 합
avg = np.zeros(N)                  # 스트라토노비치 합
x = np.full(N, x0)
y = np.ones(N)

for k in range(n):
    dw = np.sqrt(h) * rng.standard_normal(N)
    quad += dw**2
    left += w * dw
    avg += 0.5 * (w + (w + dw)) * dw
    x += -0.5 * beta[k] * x * h + np.sqrt(beta[k]) * dw
    y += a * y * h + b * y * dw
    w += dw

B = bmin * T + 0.5 * T**2 * (bmax - bmin)
y_exact = np.exp((a - 0.5 * b**2) * T + b * w)
rms = lambda e: np.sqrt(np.mean(e**2))

print(f"이차변동 평균/표준편차: {quad.mean():.4f} / {quad.std():.4f}, 공식 {T:.4f} / {np.sqrt(2 * T**2 / n):.4f}")
print(f"이토 합 평균/분산: {left.mean():.4f} / {left.var():.4f}, 공식 0 / {T**2 / 2:.4f}")
print(f"RMS 차이: 이토 {rms(left - 0.5 * (w**2 - T)):.4f}, 스트라토노비치 {rms(avg - 0.5 * w**2):.1e}")
print(f"VP 평균: 표본 {x.mean():.4f}, 공식 {x0 * np.exp(-B / 2):.4f}")
print(f"VP 분산: 표본 {x.var():.4f}, 공식 {1 - np.exp(-B):.4f}")
print(f"GBM 평균: 표본 {y.mean():.4f}, 공식 {np.exp(a * T):.4f}, 경로별 RMS 오차 {rms(y - y_exact):.4f}")
```

```text
이차변동 평균/표준편차: 0.9995 / 0.0629, 공식 1.0000 / 0.0632
이토 합 평균/분산: 0.0004 / 0.4973, 공식 0 / 0.5000
RMS 차이: 이토 0.0314, 스트라토노비치 1.2e-15
VP 평균: 표본 0.2023, 공식 0.1980
VP 분산: 표본 0.9915, 공식 0.9826
GBM 평균: 표본 1.6498, 공식 1.6487, 경로별 RMS 오차 0.0222
```

표본값과 공식은 표본 오차와 $O(h)$ 이산화 오차 안에서 일치한다. 이토 합과 $\tfrac12(w_T^2-T)$의 차이는 $\tfrac12(T-Q_n)$이므로 RMS가 $T/\sqrt{2n}$ 근처이고 $n$을 늘리면 줄어든다. 스트라토노비치 합은 망원합이라 $n$과 무관하게 반올림 오차만 남는다.

## 계수와 기준점에서 생기는 오류

- **노이즈에 $h$를 곱한다.** 식 (7)에서 $g\,h\,z_k$를 쓰면 주입되는 총분산이 $n\,g^2h^2=g^2Th$라 스텝을 줄일수록 노이즈가 사라지고 ODE의 해로 수렴한다.
- **VP의 지수에서 $\tfrac12$을 섞는다.** 평균 계수는 $e^{-B/2}$, 분산은 $1-e^{-B}$다. DDPM의 $\bar\alpha_t$는 평균 계수가 아니라 그 제곱인 $\alpha_t^2=e^{-B}$에 대응한다.
- **조건부 분산과 주변 분산을 바꿔 쓴다.** 식 (5)는 둘 다에 성립하고 초깃값만 다르다. 전이분포는 $v(0)=0$, 주변분포는 $v(0)=\operatorname{Var}(x_0)$에서 출발한다.
- **로그의 드리프트로 평균을 계산한다.** 기하 브라운 운동에서 $e^{(a-b^2/2)t}$는 중앙값이다. 평균은 $e^{at}$이다.
- **상태에 의존하는 확산 계수에 Heun 방법을 그대로 쓴다.** 같은 $\Delta w_k$로 양 끝점의 $g$를 평균하면 스트라토노비치 해로 수렴한다. 이토 SDE를 풀려면 드리프트에서 $\tfrac12g\,\partial_xg$를 먼저 빼야 한다. $g=g(t)$이면 이 문제가 없다.
- **$dt$의 부호만 바꿔 역과정을 만든다.** 시간을 거꾸로 보면 직전 증분 $w_t-w_{t-h}$는 현재 상태 $x_t$와 독립이 아니다. 이토 적분의 평균이 0이라는 근거가 없어지고, 드리프트에 스코어 항이 필요하다. 유도는 [역시간 SDE와 확률 흐름 ODE](/posts/math-reverse-sde/)에 있다.

## 전이 커널과 샘플러에서의 쓰임

- [Score-Based Generative Modeling through SDEs](/posts/score-sde/): 식 (29)의 VE, VP 커널이 식 (5)의 해다. sub-VP의 분산 $(1-e^{-B(t)})^2$은 같은 방정식에 $g^2=\beta(t)(1-e^{-2B(t)})$를 넣고 적분인자를 곱해 얻는다.
- [DPM-Solver](/posts/dpm-solver/): 식 (2.3)의 잡음 스케줄과 SDE 계수의 일치 조건이 식 (6)이다. 그 리뷰의 $f(t)$가 여기의 $a(t)$다.
- [이미지 초해상도 확산 모델 서베이](/posts/diffusion-models-image-super-resolution-and-ever/): 식 (25)의 확산 계수 $\sqrt{d[\sigma(t)^2]/dt}$는 VE의 분산 방정식 $v'=g^2$에서 정해진다.
- [Strong Stochastic Flow Maps](/posts/strong-stochastic-flow-maps/): 식 (12)에서 르장드르 계수의 분산이 $(t-s)/(2n+1)$인 것은 식 (2)의 등거리성으로 나온다. 명제 3.2의 증명은 흐름 맵에 이토 공식을 적용한 뒤 $s\to t$ 극한을 취한다.
- [Riemannian Score-Based Generative Modelling](/posts/riemannian-score-based-generative-modelling/): 측지 무작위 보행은 접공간에서 드리프트에 $\gamma$, 노이즈에 $\sqrt\gamma$를 곱해 식 (7)과 같은 증분을 만들고, 지수사상으로 다양체 위의 점에 옮긴다.

## 참고문헌

- Bernt Øksendal, *Stochastic Differential Equations*, Universitext 2003. <https://doi.org/10.1007/978-3-642-14394-6>
- Simo Särkkä, Arno Solin, *Applied Stochastic Differential Equations*, Cambridge University Press 2019. <https://doi.org/10.1017/9781108186735>
- Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma 외, *Score-Based Generative Modeling through Stochastic Differential Equations*, arXiv 2020. <https://arxiv.org/abs/2011.13456>
