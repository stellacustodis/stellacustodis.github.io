---
title: "엔트로피와 KL 발산, 옌센 부등식"
date: 2026-12-27 09:02:00 +0900
categories:
  - AI
  - Math
tags: [math, kl-divergence, entropy, information-theory, jensen-inequality]
description: "옌센 부등식을 지지직선으로 증명해 KL 발산의 비음성을 얻고, 방향에 따른 최적해 차이와 가우시안 KL, 연쇄법칙, 상호정보량을 단계별로 유도한다."
permalink: /posts/math-kl-divergence/
math: true
---

[DDPM](/posts/ddpm/)의 변분 상한에는 시간 단계마다 $D_{\mathrm{KL}}(q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)\,\Vert\,p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1}\mid\mathbf{x}_t))$ 꼴의 항이 있다. 이 식을 읽으려면 세 가지를 알아야 한다. 음의 로그 우도의 상한이 왜 옌센 부등식에서 나오는지, 두 가우시안 사이의 KL이 왜 표본 없이 계산되는지, 그리고 왜 $q$가 앞에 오는지다.

세 질문의 답은 모두 로그의 볼록성과 "첫 인자에 대한 기댓값"이라는 정의에서 나온다. 아래에서는 엔트로피에서 출발해 옌센 부등식, KL의 비음성, 방향에 따른 차이, 가우시안 닫힌 식, 연쇄법칙과 상호정보량을 차례로 유도한다.

## 부호 길이로 읽는 엔트로피와 교차 엔트로피

이산 분포 $p$의 **엔트로피**는 $-\log p(x)$의 평균이다.

$$
H(p)=-\sum_x p(x)\log p(x)=\mathbb{E}_p[-\log p(X)]
$$

$u\to0^+$에서 $u\log u\to0$이므로 $p(x)=0$인 항은 0으로 둔다. 각 항이 0 이상이므로 $H(p)\ge0$이다. 연속 분포에서는 합을 적분으로 바꾼 미분 엔트로피 $h(p)=-\int p(\mathbf{x})\log p(\mathbf{x})\,d\mathbf{x}$를 쓴다. 이 값은 음수가 될 수 있다.

기댓값은 $p$로 취하되 로그 안에 다른 분포 $q$를 넣으면 **교차 엔트로피**가 된다.

$$
H(p,q)=-\sum_x p(x)\log q(x)=\mathbb{E}_p[-\log q(X)]
$$

$H(p)$가 유한할 때 둘의 차이가 **KL 발산**이다.

$$
\begin{aligned}
H(p,q)-H(p)
&=\mathbb{E}_p[-\log q(X)]+\mathbb{E}_p[\log p(X)]\\
&=\mathbb{E}_p[\log p(X)-\log q(X)]\\
&=D_{\mathrm{KL}}(p\,\Vert\,q)
\end{aligned}
$$

$p(x)>0$인데 $q(x)=0$인 $x$가 있으면 $-\log q(x)=+\infty$이므로 $D_{\mathrm{KL}}(p\,\Vert\,q)=+\infty$로 둔다. $p$가 데이터 분포로 고정되어 있으면 $H(p)$는 상수다. 그래서 교차 엔트로피를 $q$에 대해 최소화하는 일과 $D_{\mathrm{KL}}(p\,\Vert\,q)$를 최소화하는 일은 같다. 분류기에서 이 손실의 기울기는 [소프트맥스와 온도, 교차 엔트로피의 기울기](/posts/math-softmax-temperature/)에서 다룬다.

밑이 2인 로그를 쓰면 이 양들은 비트 수가 된다. 기호 네 개를 예로 든다.

| 기호 | $p$ | $q$ | $-\log_2 p$ | $-\log_2 q$ |
|---|---:|---:|---:|---:|
| A | 1/2 | 1/8 | 1 | 3 |
| B | 1/4 | 1/2 | 2 | 1 |
| C | 1/8 | 1/4 | 3 | 2 |
| D | 1/8 | 1/8 | 3 | 3 |

$p$에 맞춘 부호 0, 10, 110, 111의 길이는 정확히 $-\log_2 p$다. $p$에서 나온 기호를 각자의 부호표로 적을 때 평균 길이는 다음과 같다.

$$
\begin{aligned}
H_2(p)&=\tfrac12\cdot1+\tfrac14\cdot2+\tfrac18\cdot3+\tfrac18\cdot3=1.75\\
H_2(p,q)&=\tfrac12\cdot3+\tfrac14\cdot1+\tfrac18\cdot2+\tfrac18\cdot3=2.375
\end{aligned}
$$

차이 $0.625$비트가 $D_{\mathrm{KL}}(p\,\Vert\,q)$이고, 잘못된 부호표를 쓴 대가다. 자연로그 단위로는 $0.625\log 2\approx0.4332$다. 반대로 $q$에서 나온 기호를 $p$의 부호표로 적으면 $H_2(q,p)=2.25$, $H_2(q)=1.75$이므로 $D_{\mathrm{KL}}(q\,\Vert\,p)=0.5$비트다. 두 방향의 값이 다르다.

## 지지직선으로 증명하는 옌센 부등식

구간 $I$에서 정의된 실함수 $\varphi$가 볼록이라는 것은 모든 $a,b\in I$와 $\lambda\in[0,1]$에 대해 $\varphi(\lambda a+(1-\lambda)b)\le\lambda\varphi(a)+(1-\lambda)\varphi(b)$라는 뜻이다. $X$가 $I$에서 값을 갖고 $\mathbb{E}\lvert X\rvert<\infty$이면 다음이 성립한다.

$$
\varphi(\mathbb{E}[X])\le\mathbb{E}[\varphi(X)]
$$

### 지지직선이 있다는 것

$m=\mathbb{E}[X]$라 하자. $m$이 $I$의 끝점이면 $X$는 한쪽으로만 벗어날 수 있는데 평균이 $m$이므로 확률 1로 $X=m$이고, 등호가 성립한다. 이제 $m$이 내부점이라 하고 $a<m<b$를 잡는다. $\lambda=\frac{b-m}{b-a}$로 두면 $m=\lambda a+(1-\lambda)b$이고 $1-\lambda=\frac{m-a}{b-a}$다.

$$
\begin{aligned}
\varphi(m)&\le\lambda\varphi(a)+(1-\lambda)\varphi(b)
&&\text{(볼록성)}\\
\lambda(\varphi(m)-\varphi(a))&\le(1-\lambda)(\varphi(b)-\varphi(m))
&&\text{(좌우로 이항)}\\
\frac{\varphi(m)-\varphi(a)}{m-a}&\le\frac{\varphi(b)-\varphi(m)}{b-m}
&&\text{(양수로 나눔)}
\end{aligned}
$$

둘째 줄은 $\varphi(m)=\lambda\varphi(m)+(1-\lambda)\varphi(m)$으로 나눠 옮긴 것이다. 셋째 줄에서 나눈 양은 $\frac{(b-m)(m-a)}{b-a}>0$이다. 왼쪽 기울기는 어떤 $b$를 골라도 오른쪽 기울기를 넘지 못한다. 따라서 왼쪽 기울기들의 상한 $c$는 유한하고, 모든 왼쪽 기울기 이상이며 모든 오른쪽 기울기 이하다. 두 경우를 각각 풀면 $x<m$과 $x>m$에서 모두 다음을 얻는다.

$$
\varphi(x)\ge\varphi(m)+c\,(x-m),\qquad x\in I
\tag{1}
$$

$\varphi$가 $m$에서 미분 가능하면 $c=\varphi'(m)$이고 우변은 접선이다. 미분 가능하지 않은 점에서도 이런 직선은 존재한다.

### 기댓값을 취하기

식 (1)에 $x=X$를 넣고 기댓값을 취한다. 우변이 적분 가능하므로 좌변의 기댓값은 유한하거나 $+\infty$로 잘 정의된다.

$$
\mathbb{E}[\varphi(X)]\ge\varphi(m)+c\,(\mathbb{E}[X]-m)=\varphi(\mathbb{E}[X])
$$

### 등호 조건

$\varphi$가 강볼록(strictly convex)이면, 즉 $a\ne b$, $0<\lambda<1$에서 부등호가 엄격하면, 등호는 $X$가 확률 1로 상수일 때만 성립한다. 어떤 $x_0\ne m$에서 식 (1)이 등호라고 해 보자. 중점 $\frac{x_0+m}{2}$에서 $\varphi$는 강볼록성 때문에 $\frac{\varphi(x_0)+\varphi(m)}{2}$보다 작다. 그런데 이 평균은 중점에서의 직선 값이므로 식 (1)에 모순이다. 따라서 $x\ne m$이면 식 (1)은 엄격한 부등식이다. $\varphi(X)-\varphi(m)-c(X-m)$은 0 이상이므로, 기댓값이 0이면 확률 1로 0이고 $X=m$이다.

강볼록이 아니면 상수가 아닌 $X$에서도 등호가 난다. $\varphi(x)=\lvert x\rvert$이고 $X$가 1과 3을 반반으로 가지면 양변이 모두 2다.

$-\log$는 $(0,\infty)$에서 이계도함수가 $1/x^2>0$이므로 강볼록이다. 부호를 바꾸면 $\mathbb{E}[\log X]\le\log\mathbb{E}[X]$다. $X$가 1과 4를 반반으로 가지면 좌변은 $\frac12\log4=\log2\approx0.6931$, 우변은 $\log2.5\approx0.9163$이고 간극은 $\log1.25\approx0.2231$이다.

## KL 발산의 비음성과 등호 조건

이제부터 밀도 표기로 쓴다. 이산 분포에서는 적분을 합으로 읽는다. $q$와 $p$가 정규화된 밀도이고, $q(\mathbf{x})>0$인 곳에서 거의 어디서나 $p(\mathbf{x})>0$이라고 하자. 이 조건이 깨지면 $D_{\mathrm{KL}}(q\,\Vert\,p)=+\infty$이므로 비음성은 자명하다.

$S=\{\mathbf{x}:q(\mathbf{x})>0\}$ 위에서 $r(\mathbf{x})=p(\mathbf{x})/q(\mathbf{x})$를 정의한다. 분모는 $S$에서 0이 아니다. $r$의 기댓값은 유한하다.

$$
\mathbb{E}_q[r]=\int_S q(\mathbf{x})\frac{p(\mathbf{x})}{q(\mathbf{x})}\,d\mathbf{x}
=\int_S p(\mathbf{x})\,d\mathbf{x}\le1
$$

$\varphi=-\log$에 옌센 부등식을 적용한다.

$$
\begin{aligned}
D_{\mathrm{KL}}(q\,\Vert\,p)
&=\mathbb{E}_q[-\log r(\mathbf{x})]
&&\text{(정의)}\\
&\ge-\log\mathbb{E}_q[r(\mathbf{x})]
&&\text{(옌센)}\\
&=-\log\int_S p(\mathbf{x})\,d\mathbf{x}\ge0
&&\text{(적분}\le1\text{)}
\end{aligned}
\tag{2}
$$

부등호가 두 번 나오므로 등호 조건도 두 개다. 첫째는 $r$이 $S$에서 상수일 것, 둘째는 $\int_S p=1$일 것이다. 둘이 함께 성립하면 그 상수는 $\mathbb{E}_q[r]=1$이므로 거의 어디서나 $p=q$다. 첫째만으로는 부족하다. $p=(\frac12,\frac14,\frac14)$이고 $q=(\frac23,\frac13,0)$이면 $r$은 $S$에서 $\frac34$로 일정하지만 $D_{\mathrm{KL}}(q\,\Vert\,p)=-\log\frac34\approx0.2877$이다.

식 (2)에서 두 결과가 따라온다. 첫째, $H(p)$가 유한하면 $H(p,q)\ge H(p)$다. 교차 엔트로피 손실은 데이터 엔트로피 아래로 내려갈 수 없다. 둘째, $n$개 값 위의 균등분포 $u$를 넣으면 엔트로피의 상한이 나온다.

$$
0\le D_{\mathrm{KL}}(p\,\Vert\,u)=\sum_x p(x)\log\frac{p(x)}{1/n}=\log n-H(p)
$$

## 인자 순서가 바꾸는 최적해

목표 분포를 $p$, 맞추려는 분포를 $q$라 하자. $D_{\mathrm{KL}}(p\,\Vert\,q)$를 forward KL, $D_{\mathrm{KL}}(q\,\Vert\,p)$를 reverse KL이라 부른다. $q$의 후보군이 $p$를 포함하면 두 방향의 최솟값은 모두 0이고 최적해도 $q=p$로 같다. 차이는 후보군이 $p$를 담지 못할 때 생긴다.

- forward KL은 $p$로 평균을 낸다. $p$가 큰 곳에서 $q$가 0에 가까우면 $\log(p/q)$가 커진다. 그래서 $q$는 $p$의 질량이 있는 곳을 모두 덮으려 한다(mode covering).
- reverse KL은 $q$로 평균을 낸다. $q$가 질량을 두지 않은 곳은 비용에 들어오지 않는다. 대신 $p$가 작은 곳에 $q$를 두면 비용이 크다. 그래서 $q$는 일부 봉우리에 몰릴 수 있다(mode seeking).

### forward KL의 가우시안 최적해는 모멘트 맞추기

$q=\mathcal{N}(m,s^2)$이고 $p$의 분산이 양수이며 유한하고 $h(p)$도 유한하다고 하자.

$$
D_{\mathrm{KL}}(p\,\Vert\,q)
=-h(p)+\tfrac12\log(2\pi s^2)+\frac{\mathbb{E}_p[(X-m)^2]}{2s^2}
$$

$m$에 대한 미분은 $-(\mathbb{E}_p[X]-m)/s^2$이고, $m$의 이차함수이므로 최소점은 $m=\mathbb{E}_p[X]$다. 이를 넣고 $v=s^2$, $V=\operatorname{Var}_p(X)$로 두면 $v$에 의존하는 부분은 $\frac12\log v+\frac{V}{2v}$다. 도함수는 $\frac{v-V}{2v^2}$로 $v<V$에서 음수, $v>V$에서 양수이므로 최소점은 $v=V$다. 최적해는 $p$의 평균과 분산을 그대로 가져간다.

### 두 봉우리에서 순위가 뒤집히는 예

$p=\frac12\mathcal{N}(-a,1)+\frac12\mathcal{N}(a,1)$이라 하자. 평균은 0이고, 분산은 성분 안의 분산 1과 성분 평균의 분산 $a^2$을 더한 $1+a^2$이다. 후보 둘을 비교한다. 모멘트를 맞춘 $q_0=\mathcal{N}(0,1+a^2)$과 오른쪽 봉우리만 맡은 $q_1=\mathcal{N}(a,1)$이다.

**$q_1$의 reverse KL.** $p$는 두 양수의 합이므로 $p(x)\ge\frac12q_1(x)$다. 따라서 $\log(q_1/p)\le\log2$이고 다음이 성립한다.

$$
D_{\mathrm{KL}}(q_1\,\Vert\,p)\le\log2
$$

**$q_1$의 forward KL.** 먼저 교차 엔트로피를 구한다. $X$가 오른쪽 성분에서 오면 $\mathbb{E}[(X-a)^2]=1$, 왼쪽 성분에서 오면 $1+4a^2$이다. 평균하면 $1+2a^2$이므로 교차 엔트로피는 $\frac12\log(2\pi)+\frac12+a^2$이다. 다음으로 $h(p)$의 상한이 필요하다. $p(x)\ge\frac12\mathcal{N}(x;\pm a,1)$에서 $-\log p(x)\le\log2-\log\mathcal{N}(x;\pm a,1)$이고, 성분별로 기댓값을 취하면 $h(p)\le\log2+\frac12\log(2\pi)+\frac12$이다. 둘을 빼면 다음과 같다.

$$
D_{\mathrm{KL}}(p\,\Vert\,q_1)\ge a^2-\log2
$$

**$q_0$의 forward KL.** 교차 엔트로피는 $\frac12\log(2\pi(1+a^2))+\frac12$이다. 하한에는 위의 $h(p)$ 상한을 쓴다. 상한에는 $p(x)\le(2\pi)^{-1/2}$에서 나오는 $h(p)\ge\frac12\log(2\pi)$를 쓴다.

$$
\tfrac12\log(1+a^2)-\log2\le D_{\mathrm{KL}}(p\,\Vert\,q_0)
\le\tfrac12\log(1+a^2)+\tfrac12
$$

**$q_0$의 reverse KL.** 제곱을 전개하면 $p(x)=(2\pi)^{-1/2}e^{-(x^2+a^2)/2}\cosh(ax)$이고 $\cosh u\le e^{\lvert u\rvert}$이다. $q_0$ 아래에서 $\mathbb{E}[X^2]=1+a^2$, $\mathbb{E}\lvert X\rvert=\sqrt{2(1+a^2)/\pi}$이고 $-h(q_0)=-\frac12\log(2\pi(1+a^2))-\frac12$이므로 다음을 얻는다.

$$
\begin{aligned}
D_{\mathrm{KL}}(q_0\,\Vert\,p)
&=-h(q_0)-\mathbb{E}_{q_0}[\log p(X)]\\
&\ge-h(q_0)+\tfrac12\log(2\pi)+\tfrac{1+2a^2}{2}
-a\,\mathbb{E}\lvert X\rvert\\
&=a^2-\tfrac12\log(1+a^2)-a\sqrt{2(1+a^2)/\pi}
\end{aligned}
$$

$a=4$를 넣는다. $a^2-\log2\approx15.307$, $\frac12\log17\approx1.4166$이고, 마지막 하한은 $16-1.4166-13.1590\approx1.424$다.

| 후보 | $D_{\mathrm{KL}}(p\,\Vert\,q)$ | $D_{\mathrm{KL}}(q\,\Vert\,p)$ |
|---|---|---|
| $q_0=\mathcal{N}(0,17)$ | 0.72 이상 1.92 이하 | 1.42 이상 |
| $q_1=\mathcal{N}(4,1)$ | 15.30 이상 | 0.70 이하 |

forward KL은 두 봉우리를 넓게 덮는 $q_0$을, reverse KL은 봉우리 하나에 붙은 $q_1$을 고른다. $q_0$은 $p$의 밀도가 매우 낮은 $x=0$ 근처에 가장 큰 밀도를 둔다. 다만 이 성향은 봉우리가 충분히 떨어져 있을 때의 이야기다. $a$가 0에 가까우면 $p$ 자체가 가우시안에 가까워져 두 방향의 해도 가까워진다.

어느 방향을 쓸지는 무엇을 표본으로 뽑고 평가할 수 있는지에도 달려 있다. 최대우도 학습은 데이터 $p$의 표본과 $\log q$만 필요하므로 forward다. 변분 추론은 사후분포에서 표본을 뽑을 수 없고 $q$에서는 뽑을 수 있으므로 reverse를 쓴다. 이 경로는 [ELBO: 주변우도의 하한과 두 가지 유도](/posts/math-elbo/)로 이어진다.

## 다변량 가우시안 사이의 KL

$q=\mathcal{N}(\boldsymbol{\mu}_q,\boldsymbol{\Sigma}_q)$, $p=\mathcal{N}(\boldsymbol{\mu}_p,\boldsymbol{\Sigma}_p)$이고 두 공분산이 $d\times d$ 양의 정부호라고 하자. 역행렬이 존재하고 행렬식이 양수이므로 로그를 취할 수 있다. 밀도의 형태는 [가우시안의 합, 곱, 조건부 분포](/posts/math-gaussian/)의 것을 쓴다. 정규화 상수의 $(2\pi)^{d/2}$는 서로 지워진다.

$$
\begin{aligned}
\log q(\mathbf{x})-\log p(\mathbf{x})
=\tfrac12\Big[&\log\frac{\det\boldsymbol{\Sigma}_p}{\det\boldsymbol{\Sigma}_q}
-(\mathbf{x}-\boldsymbol{\mu}_q)^\top\boldsymbol{\Sigma}_q^{-1}(\mathbf{x}-\boldsymbol{\mu}_q)\\
&+(\mathbf{x}-\boldsymbol{\mu}_p)^\top\boldsymbol{\Sigma}_p^{-1}(\mathbf{x}-\boldsymbol{\mu}_p)\Big]
\end{aligned}
$$

$\mathbf{u}=\mathbf{x}-\boldsymbol{\mu}_q$, $\boldsymbol{\delta}=\boldsymbol{\mu}_q-\boldsymbol{\mu}_p$로 두면 $\mathbf{x}\sim q$일 때 $\mathbb{E}[\mathbf{u}]=\mathbf{0}$, $\mathbb{E}[\mathbf{u}\mathbf{u}^\top]=\boldsymbol{\Sigma}_q$다. 임의의 대칭행렬 $\mathbf{A}$에 대해 다음을 계산한다.

$$
\begin{aligned}
\mathbb{E}[\mathbf{u}^\top\mathbf{A}\mathbf{u}]
&=\mathbb{E}[\operatorname{tr}(\mathbf{A}\mathbf{u}\mathbf{u}^\top)]
&&\text{(대각합 순환)}\\
&=\operatorname{tr}(\mathbf{A}\,\mathbb{E}[\mathbf{u}\mathbf{u}^\top])
&&\text{(선형성)}\\
&=\operatorname{tr}(\mathbf{A}\boldsymbol{\Sigma}_q)
&&\text{(공분산)}
\end{aligned}
$$

첫 번째 이차형식은 $\mathbf{A}=\boldsymbol{\Sigma}_q^{-1}$이므로 기댓값이 $\operatorname{tr}\mathbf{I}=d$다. 두 번째는 $\mathbf{x}-\boldsymbol{\mu}_p=\mathbf{u}+\boldsymbol{\delta}$를 넣고 전개한다.

$$
\begin{aligned}
\mathbb{E}[(\mathbf{u}+\boldsymbol{\delta})^\top\boldsymbol{\Sigma}_p^{-1}(\mathbf{u}+\boldsymbol{\delta})]
&=\mathbb{E}[\mathbf{u}^\top\boldsymbol{\Sigma}_p^{-1}\mathbf{u}]
+2\boldsymbol{\delta}^\top\boldsymbol{\Sigma}_p^{-1}\mathbb{E}[\mathbf{u}]
+\boldsymbol{\delta}^\top\boldsymbol{\Sigma}_p^{-1}\boldsymbol{\delta}\\
&=\operatorname{tr}(\boldsymbol{\Sigma}_p^{-1}\boldsymbol{\Sigma}_q)
+\boldsymbol{\delta}^\top\boldsymbol{\Sigma}_p^{-1}\boldsymbol{\delta}
\end{aligned}
$$

가운데 항은 $\mathbb{E}[\mathbf{u}]=\mathbf{0}$이라 사라진다. 세 결과를 모으면 닫힌 식이 된다.

$$
D_{\mathrm{KL}}(q\,\Vert\,p)=\tfrac12\Big[
\operatorname{tr}(\boldsymbol{\Sigma}_p^{-1}\boldsymbol{\Sigma}_q)
+\boldsymbol{\delta}^\top\boldsymbol{\Sigma}_p^{-1}\boldsymbol{\delta}
-d+\log\frac{\det\boldsymbol{\Sigma}_p}{\det\boldsymbol{\Sigma}_q}\Big]
\tag{3}
$$

역행렬이 붙는 쪽은 두 번째 인자 $p$다. 평균 차이도 $p$의 공분산으로 잰다.

### 자주 쓰는 두 특수형

$p=\mathcal{N}(\mathbf{0},\mathbf{I})$이고 $q$의 공분산이 대각행렬 $\operatorname{diag}(\sigma_1^2,\dots,\sigma_d^2)$이면 대각합은 $\sum_j\sigma_j^2$, 행렬식의 로그는 $\sum_j\log\sigma_j^2$이다.

$$
D_{\mathrm{KL}}(q\,\Vert\,p)=\tfrac12\sum_{j=1}^{d}
\left(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2\right)
$$

두 공분산이 각각 $\tau_q^2\mathbf{I}$, $\tau_p^2\mathbf{I}$($\tau_q,\tau_p>0$)이면 다음과 같다.

$$
D_{\mathrm{KL}}(q\,\Vert\,p)=\frac{\lVert\boldsymbol{\delta}\rVert^2}{2\tau_p^2}
+\frac d2\Big(\frac{\tau_q^2}{\tau_p^2}-1-\log\frac{\tau_q^2}{\tau_p^2}\Big)
$$

두 분산이 고정되어 있으면 둘째 항은 상수다. 이때 KL 최소화는 평균의 제곱 오차 최소화와 같다. 확산 모델의 시간별 KL이 제곱 오차 손실로 바뀌는 계산이 이것이다.

### 2차원 예를 손으로 계산하기

$$
\boldsymbol{\mu}_q=\begin{pmatrix}1\\0\end{pmatrix},\;
\boldsymbol{\Sigma}_q=\begin{pmatrix}2&1\\1&2\end{pmatrix},\;
\boldsymbol{\mu}_p=\begin{pmatrix}0\\1\end{pmatrix},\;
\boldsymbol{\Sigma}_p=\begin{pmatrix}2&0\\0&4\end{pmatrix}
$$

행렬식은 $\det\boldsymbol{\Sigma}_q=3$, $\det\boldsymbol{\Sigma}_p=8$이고 $\boldsymbol{\delta}=(1,-1)^\top$이다. 역행렬은 다음과 같다.

$$
\boldsymbol{\Sigma}_p^{-1}=\begin{pmatrix}\tfrac12&0\\0&\tfrac14\end{pmatrix},\qquad
\boldsymbol{\Sigma}_q^{-1}=\frac13\begin{pmatrix}2&-1\\-1&2\end{pmatrix}
$$

| 항 | $D_{\mathrm{KL}}(q\,\Vert\,p)$ | $D_{\mathrm{KL}}(p\,\Vert\,q)$ |
|---|---|---|
| 대각합 | $\frac12\cdot2+\frac14\cdot2=1.5$ | $\frac23\cdot2+\frac23\cdot4=4$ |
| 평균 차이 | $\frac12+\frac14=0.75$ | $\frac13(2+2+2)=2$ |
| $-d$ | $-2$ | $-2$ |
| 로그 행렬식 비 | $\log\frac83\approx0.9808$ | $\log\frac38\approx-0.9808$ |
| 합의 절반 | $0.6154$ | $1.5096$ |

### 표본 평균과 수치 적분으로 확인하기

아래 코드는 식 (3)을 $\log q-\log p$의 표본 평균과 비교하고, 앞 절의 두 봉우리 예를 격자 적분으로 계산한다.

```python
import numpy as np
from scipy.stats import norm, multivariate_normal as mvn


def kl_gauss(mq, Sq, mp, Sp):
    """식 (3): KL(N(mq, Sq) || N(mp, Sp))"""
    A, delta = np.linalg.inv(Sp), mq - mp
    logdet = np.linalg.slogdet(Sp)[1] - np.linalg.slogdet(Sq)[1]
    return 0.5 * (np.trace(A @ Sq) + delta @ A @ delta - len(mq) + logdet)


def kl_mc(mq, Sq, mp, Sp, rng, n=400_000):
    """첫 인자에서 뽑은 표본으로 로그 밀도비를 평균한다."""
    x = rng.multivariate_normal(mq, Sq, size=n)
    w = mvn(mq, Sq).logpdf(x) - mvn(mp, Sp).logpdf(x)
    return w.mean(), w.std(ddof=1) / np.sqrt(n)


rng = np.random.default_rng(0)
q = (np.array([1.0, 0.0]), np.array([[2.0, 1.0], [1.0, 2.0]]))
p = (np.array([0.0, 1.0]), np.array([[2.0, 0.0], [0.0, 4.0]]))
for name, f, g in [("KL(q||p)", q, p), ("KL(p||q)", p, q)]:
    mean, se = kl_mc(*f, *g, rng)
    print(f"{name}: closed={kl_gauss(*f, *g):.4f}  MC={mean:.4f} +- {se:.4f}")

# 두 봉우리 혼합과 가우시안 후보 두 개
a = 4.0
x = np.linspace(-60, 60, 240_001)
dx = x[1] - x[0]
log_mix = np.logaddexp(norm.logpdf(x, -a), norm.logpdf(x, a)) - np.log(2)


def kl_grid(log_f, log_g):
    return np.sum(np.exp(log_f) * (log_f - log_g)) * dx


for name, m, s in [("N(0,17)", 0.0, np.sqrt(1 + a**2)), ("N(4,1)", a, 1.0)]:
    log_c = norm.logpdf(x, m, s)
    fwd, rev = kl_grid(log_mix, log_c), kl_grid(log_c, log_mix)
    print(f"{name}: forward={fwd:.4f}  reverse={rev:.4f}")
```

```text
KL(q||p): closed=0.6154  MC=0.6141 +- 0.0012
KL(p||q): closed=1.5096  MC=1.5084 +- 0.0046
N(0,17): forward=0.7236  reverse=2.0976
N(4,1): forward=15.3069  reverse=0.6931
```

두 방향 모두 닫힌 식과 표본 평균은 표본 오차 안에서 일치한다. 혼합 분포의 네 값은 앞 절 표의 범위에 들어가고, 두 후보의 순위는 방향에 따라 뒤집힌다.

## 연쇄법칙과 상호정보량

### 결합분포의 KL을 단계별로 나누기

결합밀도를 $q(\mathbf{x},\mathbf{y})=q(\mathbf{x})\,q(\mathbf{y}\mid\mathbf{x})$로 쓴다. 조건부는 $q(\mathbf{x})>0$인 곳에서 정의한다. $q(\mathbf{x},\mathbf{y})>0$이면 $p(\mathbf{x},\mathbf{y})>0$이라고 가정한다.

$$
\begin{aligned}
&D_{\mathrm{KL}}(q(\mathbf{x},\mathbf{y})\,\Vert\,p(\mathbf{x},\mathbf{y}))\\
&=\mathbb{E}_{q(\mathbf{x},\mathbf{y})}\Big[
\log\frac{q(\mathbf{x})}{p(\mathbf{x})}
+\log\frac{q(\mathbf{y}\mid\mathbf{x})}{p(\mathbf{y}\mid\mathbf{x})}\Big]\\
&=D_{\mathrm{KL}}(q(\mathbf{x})\,\Vert\,p(\mathbf{x}))
+\mathbb{E}_{q(\mathbf{x})}\big[
D_{\mathrm{KL}}(q(\mathbf{y}\mid\mathbf{x})\,\Vert\,p(\mathbf{y}\mid\mathbf{x}))\big]
\end{aligned}
\tag{4}
$$

둘째 줄은 곱의 로그를 합으로 나눈 것이다. 셋째 줄의 첫 항은 $\mathbf{y}$를 적분해 없앴고, 둘째 항은 $\mathbf{y}\mid\mathbf{x}$에 대한 기댓값을 먼저 취했다. 두 항은 0 이상이거나 $+\infty$이므로 나눠 쓴 합이 부정형이 되지 않는다. 바깥 기댓값의 분포는 $p(\mathbf{x})$가 아니라 $q(\mathbf{x})$다.

식 (4)의 둘째 항이 0 이상이므로 변수를 주변화하면 KL은 늘지 않는다.

$$
D_{\mathrm{KL}}(q(\mathbf{x})\,\Vert\,p(\mathbf{x}))
\le D_{\mathrm{KL}}(q(\mathbf{x},\mathbf{y})\,\Vert\,p(\mathbf{x},\mathbf{y}))
$$

두 과정이 모두 $\mathbf{x}_T$에서 $\mathbf{x}_0$ 방향으로 마르코프이면 식 (4)를 반복해 다음을 얻는다. 각 단계의 조건부가 직전 상태에만 의존하기 때문이다.

$$
\begin{aligned}
D_{\mathrm{KL}}(q(\mathbf{x}_{0:T})\,\Vert\,p(\mathbf{x}_{0:T}))
&=D_{\mathrm{KL}}(q(\mathbf{x}_T)\,\Vert\,p(\mathbf{x}_T))\\
&\;+\sum_{t=1}^{T}\mathbb{E}_{q(\mathbf{x}_t)}\big[
D_{\mathrm{KL}}(q(\mathbf{x}_{t-1}\mid\mathbf{x}_t)\,\Vert\,p(\mathbf{x}_{t-1}\mid\mathbf{x}_t))\big]
\end{aligned}
$$

엔트로피에도 같은 규칙이 있다. $-\log p(x,y)=-\log p(x)-\log p(y\mid x)$의 기댓값을 취하면 $H(X,Y)=H(X)+H(Y\mid X)$다. 여기서 $H(Y\mid X)=\mathbb{E}_{p(x,y)}[-\log p(Y\mid X)]$는 조건부 엔트로피다.

### 독립에서 떨어진 정도

**상호정보량**은 결합분포와 주변분포의 곱 사이의 KL이다.

$$
I(X;Y)=D_{\mathrm{KL}}(p(x,y)\,\Vert\,p(x)p(y))
$$

식 (2)에서 $I(X;Y)\ge0$이고, 등호는 $X$와 $Y$가 독립일 때만 성립한다. 이산 변수이고 엔트로피가 유한하면 로그를 나눠 엔트로피로 쓸 수 있다.

$$
\begin{aligned}
I(X;Y)
&=\mathbb{E}[\log p(X,Y)-\log p(X)-\log p(Y)]\\
&=H(X)+H(Y)-H(X,Y)
&&\text{(정의 대입)}\\
&=H(X)-H(X\mid Y)
&&\text{(연쇄법칙)}
\end{aligned}
$$

$I\ge0$이므로 $H(X\mid Y)\le H(X)$다. 조건을 붙이면 엔트로피는 평균적으로 늘지 않는다.

다음 결합확률표로 계산한다.

| | $b_1$ | $b_2$ | 행 합 |
|---|---:|---:|---:|
| $a_1$ | 0.2 | 0.5 | 0.7 |
| $a_2$ | 0.25 | 0.05 | 0.3 |
| 열 합 | 0.45 | 0.55 | 1 |

| 칸 | 주변확률의 곱 | 로그 비 | 결합확률 × 로그 비 |
|---|---:|---:|---:|
| $(a_1,b_1)$ | 0.315 | −0.4543 | −0.0909 |
| $(a_1,b_2)$ | 0.385 | 0.2614 | 0.1307 |
| $(a_2,b_1)$ | 0.135 | 0.6162 | 0.1540 |
| $(a_2,b_2)$ | 0.165 | −1.1939 | −0.0597 |

반올림 전 값으로 더하면 $I\approx0.1342$, 비트로는 약 $0.1936$이다. 엔트로피로 계산해도 $0.6109+0.6881-1.1648\approx0.1342$로 같다. 칸별 로그 비는 음수일 수 있지만 그 평균은 0 이상이다.

"평균적으로"라는 말도 이 표에서 확인된다. $Y=b_1$일 때 $X$의 조건부 확률은 $(\frac49,\frac59)$이고 엔트로피는 약 $0.6870$으로 $H(X)\approx0.6109$보다 크다. $Y=b_2$일 때는 약 $0.3046$이다. 가중평균 $0.45\cdot0.6870+0.55\cdot0.3046\approx0.4767$이 $H(X\mid Y)$이고, $H(X)$에서 빼면 다시 $0.1342$다.

연속 변수의 예로 분산이 1이고 상관계수가 $\rho$($\lvert\rho\rvert<1$)인 2차원 가우시안을 식 (3)에 넣는다. $\boldsymbol{\Sigma}_p=\mathbf{I}$, $\operatorname{tr}\boldsymbol{\Sigma}_q=2$, $\det\boldsymbol{\Sigma}_q=1-\rho^2$이므로 다음과 같다.

$$
I(X;Y)=\tfrac12\left[2+0-2-\log(1-\rho^2)\right]=-\tfrac12\log(1-\rho^2)
$$

## 조건과 표기에 따라 달라지는 값

**지지집합.** $q$가 $[0,1]$ 위의 균등분포, $p$가 $[0,2]$ 위의 균등분포이면 $D_{\mathrm{KL}}(q\,\Vert\,p)=\log2$지만 $D_{\mathrm{KL}}(p\,\Vert\,q)=+\infty$다. 지지집합이 같아도 유한하다는 보장은 없다. $q$가 코시 분포이고 $p$가 가우시안이면 $\mathbb{E}_q[X^2]=\infty$라서 KL이 발산한다. Jensen-Shannon 발산은 $p$와 $q$를 각각 중간 분포 $m=\frac12(p+q)$와 비교한 KL의 평균이다. $p\le2m$, $q\le2m$이므로 $\log2$를 넘지 않는다. GAN 원논문은 판별기가 최적일 때 생성기의 목적이 이 발산의 2배에서 $\log4$를 뺀 값임을 보인다.

**정규화.** 식 (2)는 $\int p=1$을 썼다. 정규화되지 않은 $\tilde p=2q$를 넣으면 $\mathbb{E}_q[\log(q/\tilde p)]=-\log2<0$이다. 이때는 보정항이 필요하다. $\log u\le u-1$에 $u=\tilde p/q$를 넣고 $q$를 곱하면 $q\log(q/\tilde p)\ge q-\tilde p$이다. $S$에서 적분한 뒤 $S$ 밖의 $\int\tilde p\ge0$을 더하면 다음을 얻는다.

$$
\int q\log\frac{q}{\tilde p}\,d\mathbf{x}+\int(\tilde p-q)\,d\mathbf{x}\ge0
$$

$\tilde p=2q$이면 좌변은 $1-\log2\approx0.3069$다.

**미분 엔트로피.** $[0,\frac12]$ 위의 균등분포에서 $h=\log\frac12<0$이다. 또 0이 아닌 상수 $c$에 대해 $h(cX)=h(X)+\log\lvert c\rvert$이므로 단위를 바꾸면 값이 변한다. KL은 두 밀도에 같은 $\lvert c\rvert$가 붙어 지워지므로 변하지 않는다. 일반적인 가역 변환에서의 밀도 변화는 [야코비안과 변수변환, Hutchinson 대각합 추정](/posts/math-change-of-variables/)에서 다룬다.

**분산과 표준편차.** 식 (3)에 들어가는 것은 공분산이다. $q=\mathcal{N}(0,2^2)$, $p=\mathcal{N}(0,1)$이면 $\frac12(4-1-\log4)\approx0.8069$다. 분산 자리에 표준편차 2를 넣으면 $\frac12(2-1-\log2)\approx0.1534$가 나온다.

**로그와 기댓값의 순서.** 양수인 추정량 $\hat Z$가 $\mathbb{E}[\hat Z]=Z$를 만족해도 $\mathbb{E}[\log\hat Z]\le\log Z$다. $\hat Z$가 상수가 아니면 로그를 취한 값은 평균적으로 작다. 표본 평균에 로그를 씌우는 추정에서 생기는 편향이며, 표본 추정 자체는 [몬테카를로 추정과 중요도 표집, 재매개변수화 기울기](/posts/math-monte-carlo-gradient/)에서 다룬다.

**같은 모양의 두 기호.** $H(p,q)$는 한 변수에 대한 두 분포의 교차 엔트로피이고 $H(X,Y)$는 두 변수의 결합 엔트로피다. 앞의 것은 인자를 바꾸면 일반적으로 값이 달라지고 뒤의 것은 같다.

## 리뷰 속 엔트로피와 KL

- [A primer on information theory, with applications to neuroscience](/posts/primer-on-information-theory-with-applications-t/): 식 (4.9)가 상호정보량을 결합분포와 주변분포 곱 사이의 KL로 바꾸고, 보조정리 4.3의 $H\le\log n$을 균등분포에 대한 KL의 비음성으로 읽는다.
- [Auto-Encoding Variational Bayes](/posts/auto-encoding-variational-bayes/): 식 (1)의 분해에서 KL이 0 이상이라는 사실로 식 (2)의 하한을 얻고, 식 (24)의 두 정규화 합은 대각 가우시안과 표준 가우시안 사이 KL의 음수다.
- [Denoising Diffusion Probabilistic Models](/posts/ddpm/): 식 (3)의 변분 상한은 $-\log$에 옌센 부등식을 적용한 것이고, 식 (26)은 이를 종점의 KL, 시점별 조건부 KL의 합, 데이터 엔트로피로 나눈다.
- [Scaling Laws for Autoregressive Generative Modeling](/posts/scaling-laws-for-autoregressive-generative-model/): 식 (3.1)의 교차 엔트로피 분해를 근거로 비환원 손실을 데이터 엔트로피에, 줄어드는 항을 참 분포와 모델 사이의 KL에 대응시킨다.
- [Learning in Implicit Generative Models](/posts/in-implicit-generative-models/): f-발산에 $f(u)=u\log u$를 넣어 KL 목적함수를 얻고, 식 (13)에서는 정규화되지 않은 밀도를 위한 보정항이 붙은 KL을 쓴다.

## 참고문헌

- Thomas M. Cover, Joy A. Thomas, *Elements of Information Theory*, Wiley 2005. <https://doi.org/10.1002/047174882X>
- Ian J. Goodfellow, Jean Pouget-Abadie, Mehdi Mirza 외, *Generative Adversarial Networks*, arXiv 2014. <https://arxiv.org/abs/1406.2661>
