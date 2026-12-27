---
title: "몬테카를로 추정과 중요도 표집, 재매개변수화 기울기"
date: 2026-12-27 09:04:00 +0900
categories:
  - AI
  - Math
tags: [math, monte-carlo, importance-sampling, reparameterization, variance-reduction]
description: "몬테카를로 분산 1/N에서 출발해 중요도 표집, 점수함수 추정과 기준선, 재매개변수화 기울기를 유도하고 두 기울기 추정량의 분산을 같은 예로 비교한다."
permalink: /posts/math-monte-carlo-gradient/
math: true
---

[Auto-Encoding Variational Bayes](/posts/auto-encoding-variational-bayes/)에서 인코더를 학습하려면 $\nabla_\phi\mathbb{E}_{q_\phi(z)}[f(z)]$를 구해야 한다. 미분할 매개변수 $\phi$가 피적분함수가 아니라 표본을 뽑는 분포 안에 있다. 그 논문은 $f(z)\nabla_\phi\log q_\phi(z)$를 평균하는 추정량의 분산이 매우 크다고 보고, $z=g_\phi(\epsilon,x)$로 바꿔 쓴 추정량을 택한다. 두 추정량은 같은 기울기를 겨냥하지만 표본 하나가 흔들리는 폭이 다르다.

이 차이를 계산하려면 표본평균의 분산, 분포를 바꿔 뽑는 중요도 표집, 기댓값의 미분이 차례로 필요하다. 아래에서는 확률변수를 $\mathbf{x}$, 분포의 매개변수를 $\boldsymbol{\theta}$, 표본 수를 $N$으로 쓴다. 위 논문의 $z$, $\phi$, $L$에 해당한다.

## 표본평균의 분산은 표본 수에 반비례한다

구하려는 값은 밀도 $p$ 아래의 기댓값 $I=\mathbb{E}_p[f(\mathbf{x})]$이다. 독립 표본 $\mathbf{x}_1,\dots,\mathbf{x}_N\sim p$를 뽑고 $f_i=f(\mathbf{x}_i)$로 두면 **몬테카를로 추정량**은 표본평균이다.

$$
\hat I_N=\frac1N\sum_{i=1}^N f_i
$$

$\mathbb{E}_p[\lvert f\rvert]<\infty$이면 기댓값의 선형성에서 $\mathbb{E}[\hat I_N]=I$다. 즉 불편 추정량이다. 나아가 $\mathbb{E}_p[f^2]<\infty$이면 분산을 계산할 수 있다.

$$
\begin{aligned}
\operatorname{Var}(\hat I_N)
&=\mathbb{E}\Big[\Big(\frac1N\sum_i (f_i-I)\Big)^2\Big]
&&\text{분산의 정의}\\
&=\frac1{N^2}\sum_i\sum_j\mathbb{E}[(f_i-I)(f_j-I)]
&&\text{제곱 전개}\\
&=\frac1{N^2}\sum_i\mathbb{E}[(f_i-I)^2]
&&\text{독립}\\
&=\frac{\operatorname{Var}_p(f)}{N}
&&\text{같은 분포}
\end{aligned}
\tag{1}
$$

셋째 줄에서 $i\ne j$인 항은 독립성 때문에 $\mathbb{E}[f_i-I]\,\mathbb{E}[f_j-I]=0$이 된다. 표준오차는 $\sqrt{\operatorname{Var}_p(f)/N}$이므로 오차를 10분의 1로 줄이려면 표본이 100배 필요하다. 감소 속도 $1/\sqrt N$에는 차원 $d$가 들어가지 않는다. 다만 분자 $\operatorname{Var}_p(f)$는 $d$에 따라 커질 수 있다.

$\operatorname{Var}_p(f)$를 모르면 같은 표본으로 추정한다. $f_i-\hat I_N=(f_i-I)-(\hat I_N-I)$를 제곱해 더하고 $\sum_i(f_i-I)=N(\hat I_N-I)$를 쓰면 다음을 얻는다.

$$
\sum_i(f_i-\hat I_N)^2=\sum_i(f_i-I)^2-N(\hat I_N-I)^2
$$

우변의 기댓값은 식 (1)에 의해 $N\operatorname{Var}_p(f)-\operatorname{Var}_p(f)$다. 그래서 $N$이 아니라 $N-1$로 나누어야 불편 추정이 된다($N\ge2$).

식 (1)을 개선하는 길은 두 가지다. $N$을 늘리거나, 기댓값은 그대로 두고 분산이 작은 다른 확률변수를 평균하는 것이다. 이후의 내용은 모두 두 번째 길이다.

## 다른 분포에서 뽑고 비율로 보정한다

$p$ 대신 **제안분포** $q$에서 표본을 뽑는다. 조건은 $f(\mathbf{x})p(\mathbf{x})\ne0$인 곳에서 $q(\mathbf{x})>0$인 것이다. 가중치를 $w(\mathbf{x})=p(\mathbf{x})/q(\mathbf{x})$로 두면 다음이 성립한다.

$$
\begin{aligned}
\mathbb{E}_q[w f]
&=\int_{q>0}\frac{p(\mathbf{x})}{q(\mathbf{x})}f(\mathbf{x})\,q(\mathbf{x})\,d\mathbf{x}
&&\text{기댓값의 정의}\\
&=\int_{q>0}f(\mathbf{x})p(\mathbf{x})\,d\mathbf{x}
&&q\text{ 약분}\\
&=\int f(\mathbf{x})p(\mathbf{x})\,d\mathbf{x}=I
&&q=0\text{이면 }fp=0
\end{aligned}
\tag{2}
$$

따라서 $\hat I_{\mathrm{IS}}=\frac1N\sum_i w(\mathbf{x}_i)f(\mathbf{x}_i)$, $\mathbf{x}_i\sim q$는 불편 추정량이다. 식 (1)을 $wf$에 적용하면 분산은 $\frac1N\operatorname{Var}_q(wf)$이고, 표본 하나의 분산은 다음과 같다.

$$
\operatorname{Var}_q(wf)=\int_{q>0}\frac{f(\mathbf{x})^2p(\mathbf{x})^2}{q(\mathbf{x})}\,d\mathbf{x}-I^2
\tag{3}
$$

$q$가 분모에 있다. $\lvert f\rvert p$가 큰데 $q$가 작은 영역이 있으면 분산이 커진다.

### 분산을 가장 작게 하는 제안분포

$0<\mathbb{E}_p[\lvert f\rvert]<\infty$라고 하자. 확률변수 $w\lvert f\rvert$의 분산이 0 이상이라는 사실만으로 하한이 나온다.

$$
\begin{aligned}
\mathbb{E}_q[w^2f^2]
&\ge\big(\mathbb{E}_q[w\lvert f\rvert]\big)^2
&&\text{분산}\ge0\\
&=\big(\mathbb{E}_p[\lvert f\rvert]\big)^2
&&\text{식 (2)}
\end{aligned}
$$

우변은 $q$와 무관하다. 등호는 $w\lvert f\rvert$가 상수일 때, 즉 $q\propto\lvert f\rvert p$일 때 성립한다.

$$
q^*(\mathbf{x})=\frac{\lvert f(\mathbf{x})\rvert p(\mathbf{x})}{\mathbb{E}_p[\lvert f\rvert]},
\qquad
\operatorname{Var}_{q^*}(wf)=\big(\mathbb{E}_p[\lvert f\rvert]\big)^2-I^2
\tag{4}
$$

$f\ge0$이면 최소 분산은 0이다. 그러나 이때 $q^*$의 정규화 상수 $\mathbb{E}_p[\lvert f\rvert]$가 바로 구하려던 $I$다. $f$의 부호가 섞이면 정규화 상수는 $I$와 다르지만, 역시 $p$에 대한 적분이라 따로 구해야 한다. 어느 쪽이든 $q^*$를 그대로 쓰기는 어렵다. 식 (4)는 $\lvert f\rvert p$가 큰 곳에 표본을 몰아야 한다는 설계 기준으로 읽는다.

상태가 세 개인 분포로 확인한다. 제안분포는 균등분포 $q=1/3$이다.

| 상태 | $p$ | $f$ | $fp$ | $w=3p$ | $wf$ |
|---|---|---|---|---|---|
| 1 | 0.5 | 1 | 0.5 | 1.5 | 1.5 |
| 2 | 0.3 | 2 | 0.6 | 0.9 | 1.8 |
| 3 | 0.2 | 10 | 2.0 | 0.6 | 6.0 |

참값은 $I=0.5+0.6+2.0=3.1$이다.

- $p$에서 직접 뽑으면 $\mathbb{E}_p[f^2]=0.5+1.2+20=21.7$이고 분산은 $21.7-9.61=12.09$다.
- 균등분포에서 뽑으면 평균은 $(1.5+1.8+6.0)/3=3.1$로 같다. 제곱평균은 $(2.25+3.24+36)/3=13.83$이고 분산은 $13.83-9.61=4.22$다.
- $q^*=(5/31,\,6/31,\,20/31)$이면 $wf=fp/q^*$가 세 상태에서 모두 3.1이다. 분산은 0이다.

### 정규화 상수를 모르면 편향이 생긴다

$p=\tilde p/Z$에서 $\tilde p$만 계산할 수 있고 $Z>0$를 모르는 경우가 많다. 이때는 $\tilde w=\tilde p/q=Zw$를 쓰고 가중치의 합으로 나눈다.

$$
\hat I_{\mathrm{SN}}=\frac{\sum_i\tilde w_i f_i}{\sum_i\tilde w_i}=\frac{\sum_i w_i f_i}{\sum_i w_i}
$$

$Z$는 분자와 분모에서 약분된다. 대신 조건이 강해진다. 분모가 $\mathbb{E}_q[w]=1$을 추정해야 하므로 $f$와 상관없이 $p>0$인 모든 곳에서 $q>0$이어야 한다. 이 조건만으로는 분모가 양수라는 보장이 없다. $q$가 $p=0$인 영역에도 확률을 두면 뽑힌 표본이 모두 그 영역에 들어갈 확률이 양수이고, 그때는 가중치의 합이 0이라 추정량이 정의되지 않는다. 아래 전개에서는 $q>0$인 곳에서 $w$가 두 양의 상수 사이에 있고 $f$가 유계라고 가정한다. 그러면 $q>0$인 곳에서 $p>0$이므로 분모는 확률 1로 양수다.

비율의 기댓값은 기댓값의 비율이 아니므로 편향이 생긴다. $B=\frac1N\sum_i w_i$, $C=\frac1N\sum_i w_i(f_i-I)$로 두면 $\mathbb{E}[B]=1$, $\mathbb{E}[C]=0$이고 $\hat I_{\mathrm{SN}}-I=C/B$다. 여기에 항등식 $\frac1B=1-(B-1)+\frac{(B-1)^2}{B}$를 넣는다. 양변에 $B$를 곱하면 확인되는 식이다.

$$
\hat I_{\mathrm{SN}}-I=C-C(B-1)+\frac{C(B-1)^2}{B}
$$

첫 항의 기댓값은 0이다. 셋째 항은 $B$가 양의 상수보다 크므로 코시-슈바르츠 부등식에서 $\sqrt{\mathbb{E}[C^2]\,\mathbb{E}[(B-1)^4]}$의 상수배 이하이고, 크기는 $O(N^{-1/2}\cdot N^{-1})=O(N^{-3/2})$다. 남는 것은 둘째 항이다.

$$
\begin{aligned}
-\mathbb{E}[C(B-1)]
&=-\frac1N\mathbb{E}_q[w(f-I)(w-1)]
&&i\ne j\text{는 0}\\
&=-\frac1N\mathbb{E}_q[w^2(f-I)]
&&\mathbb{E}_q[w(f-I)]=0\\
&=-\frac1N\mathbb{E}_p[w(f-I)]
&&wq=p\\
&=-\frac1N\operatorname{Cov}_p(w,f)
&&\mathbb{E}_p[f-I]=0
\end{aligned}
\tag{5}
$$

편향은 $1/N$ 크기다. 분산의 주된 항은 $C$에서 나오는 $\frac1N\mathbb{E}_q[w^2(f-I)^2]$이다. 평균제곱오차에 들어가는 편향의 제곱은 $1/N^2$이므로 $N$이 크면 분산이 오차를 지배한다.

앞의 표로 계산하면 $\operatorname{Cov}_p(w,f)$는 다음과 같다.

$$
0.75(-2.1)+0.27(-1.1)+0.12(6.9)=-1.044
$$

편향의 근사값은 $1.044/N$이다. 정확한 값도 손으로 구할 수 있다. $N=1$이면 가중치가 완전히 약분되어 추정값이 $f(x_1)$이고, 기댓값은 $\mathbb{E}_q[f]=13/3\approx4.333$이다. 보정이 전혀 되지 않는다. $N=2$이면 아홉 가지 순서쌍의 확률이 같다. 같은 상태가 두 번 나오면 추정값은 1, 2, 10이다. 섞인 쌍의 값은 다음과 같다.

- 상태 1, 2: $(1.5+1.8)/2.4=1.375$
- 상태 1, 3: $(1.5+6.0)/2.1\approx3.5714$
- 상태 2, 3: $(1.8+6.0)/1.5=5.2$

평균은 $\{13+2(1.375+3.5714+5.2)\}/9\approx3.6992$이고 편향은 약 0.599다. 근사값 $1.044/2=0.522$와 같은 부호, 비슷한 크기다.

## 밀도를 미분하는 점수함수 추정

이제 분포가 매개변수에 의존하는 $J(\boldsymbol{\theta})=\mathbb{E}_{p_{\boldsymbol{\theta}}}[f(\mathbf{x})]$를 미분한다. $f$는 $\boldsymbol{\theta}$에 의존하지 않는다고 둔다.

$$
\begin{aligned}
\nabla_{\boldsymbol{\theta}}J
&=\int f(\mathbf{x})\,\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(\mathbf{x})\,d\mathbf{x}
&&\text{미분·적분 교환}\\
&=\int f(\mathbf{x})\,p_{\boldsymbol{\theta}}(\mathbf{x})\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(\mathbf{x})\,d\mathbf{x}
&&\nabla p=p\nabla\log p\\
&=\mathbb{E}_{p_{\boldsymbol{\theta}}}\big[f(\mathbf{x})\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(\mathbf{x})\big]
\end{aligned}
\tag{6}
$$

첫 줄의 교환에는 두 조건이 필요하다. 거의 모든 $\mathbf{x}$에서 $p_{\boldsymbol{\theta}}(\mathbf{x})$가 $\boldsymbol{\theta}$의 한 근방 전체에서 미분 가능해야 한다. 그리고 그 근방에서 $\lvert f\,\partial_{\theta_j}p_{\boldsymbol{\theta}}\rvert$보다 크고 $\boldsymbol{\theta}$와 무관한 적분 가능 함수가 있어야 한다. 둘째 줄의 로그는 $p_{\boldsymbol{\theta}}(\mathbf{x})>0$인 곳에서만 쓴다. $p_{\boldsymbol{\theta}}(\mathbf{x})=0$인 점은 0 이상인 함수의 최솟값이므로 그곳의 기울기가 0이고 적분에 기여하지 않는다.

$f$에 대한 미분은 나오지 않는다. $f$가 불연속이거나 값만 돌려주는 블랙박스여도 되고, $\mathbf{x}$가 이산이면 적분을 합으로 바꾸면 된다. 이 추정량을 **점수함수 추정량** 또는 REINFORCE라고 부른다. 강화학습의 기울기로 이어지는 과정은 [정책 경사](/posts/math-policy-gradient/)에서 다룬다.

$f$가 $\boldsymbol{\theta}$에도 의존하면 곱의 미분에서 $\mathbb{E}[\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(\mathbf{x})]$가 더해진다. [ELBO](/posts/math-elbo/)의 $f_{\boldsymbol{\theta}}=\log p(\mathbf{y},\mathbf{x})-\log p_{\boldsymbol{\theta}}(\mathbf{x})$에서는($\mathbf{y}$는 관측) 이 항이 $-\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(\mathbf{x})]$이고, 다음에 보일 식 (7) 때문에 0이다.

### 기준선은 기댓값을 바꾸지 않는다

식 (6)에 $f\equiv1$을 넣으면 $J=1$이므로 좌변이 0이다.

$$
\mathbb{E}_{p_{\boldsymbol{\theta}}}\big[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(\mathbf{x})\big]=\nabla_{\boldsymbol{\theta}}1=\mathbf{0}
\tag{7}
$$

그래서 표본 $\mathbf{x}$에 의존하지 않는 **기준선** $b$를 $f$에서 빼도 기댓값은 그대로다. 분산은 달라진다. 매개변수가 스칼라 $\theta$일 때 $S(x)=\partial_\theta\log p_\theta(x)$로 줄여 쓰고, $\mathbb{E}[f^2S^2]<\infty$와 $0<\mathbb{E}[S^2]<\infty$를 가정한다.

$$
\begin{aligned}
\operatorname{Var}((f-b)S)
&=\mathbb{E}[(f-b)^2S^2]-(J')^2\\
&=\mathbb{E}[f^2S^2]-2b\,\mathbb{E}[fS^2]\\
&\quad+b^2\,\mathbb{E}[S^2]-(J')^2
\end{aligned}
$$

$b$에 대한 아래로 볼록한 이차식이다. $b$로 미분한 $-2\mathbb{E}[fS^2]+2b\,\mathbb{E}[S^2]$을 0으로 두면 최적 기준선이 나온다.

$$
b^*=\frac{\mathbb{E}[fS^2]}{\mathbb{E}[S^2]},
\qquad
b^*-J=\frac{\operatorname{Cov}(f,S^2)}{\mathbb{E}[S^2]}
\tag{8}
$$

흔히 쓰는 $b=J=\mathbb{E}[f]$는 $f$와 $S^2$의 공분산이 0일 때만 최적이다. $\boldsymbol{\theta}$가 벡터이고 좌표별 분산의 합을 줄이려면 $S^2$ 자리에 $\lVert\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}\rVert^2$을 넣는다.

## 표본 경로를 미분하는 재매개변수화

표본을 $\mathbf{x}=g_{\boldsymbol{\theta}}(\boldsymbol{\epsilon})$으로 만들 수 있고 $\boldsymbol{\epsilon}$의 분포 $p(\boldsymbol{\epsilon})$이 $\boldsymbol{\theta}$와 무관하다고 하자. 그러면 $J=\mathbb{E}_{\boldsymbol{\epsilon}}[f(g_{\boldsymbol{\theta}}(\boldsymbol{\epsilon}))]$이고, 매개변수는 분포가 아니라 피적분함수 안에만 있다.

$$
\begin{aligned}
\nabla_{\boldsymbol{\theta}}J
&=\mathbb{E}_{\boldsymbol{\epsilon}}\big[\nabla_{\boldsymbol{\theta}}f(g_{\boldsymbol{\theta}}(\boldsymbol{\epsilon}))\big]
&&\text{교환}\\
&=\mathbb{E}_{\boldsymbol{\epsilon}}\Big[\Big(\frac{\partial g_{\boldsymbol{\theta}}(\boldsymbol{\epsilon})}{\partial\boldsymbol{\theta}}\Big)^\top\nabla_{\mathbf{x}}f(\mathbf{x})\Big\vert_{\mathbf{x}=g_{\boldsymbol{\theta}}(\boldsymbol{\epsilon})}\Big]
&&\text{연쇄법칙}
\end{aligned}
\tag{9}
$$

$g_{\boldsymbol{\theta}}(\boldsymbol{\epsilon})$은 $\boldsymbol{\theta}$로, $f$는 $\mathbf{x}$로 미분 가능해야 한다. 교환을 위해 $\nabla_{\boldsymbol{\theta}}f(g_{\boldsymbol{\theta}}(\boldsymbol{\epsilon}))$의 크기가 $\boldsymbol{\theta}$ 근방에서 적분 가능한 함수로 눌려 있다고 가정한다. 점수함수 추정과 달리 $f$의 기울기가 필요하다.

가우시안에서는 [가우시안의 아핀 변환](/posts/math-gaussian/) 결과에 따라 $\boldsymbol{\mu}+\mathbf{L}\boldsymbol{\epsilon}\sim\mathcal{N}(\boldsymbol{\mu},\mathbf{L}\mathbf{L}^\top)$이다. 1차원에서 $x=\mu+\sigma\epsilon$($\sigma>0$)으로 두면 $\partial x/\partial\mu=1$, $\partial x/\partial\sigma=\epsilon$이므로 다음과 같다.

$$
\frac{\partial J}{\partial\mu}=\mathbb{E}[f'(\mu+\sigma\epsilon)],
\qquad
\frac{\partial J}{\partial\sigma}=\mathbb{E}[f'(\mu+\sigma\epsilon)\,\epsilon]
$$

같은 $\partial J/\partial\mu$를 식 (6)으로 쓰면 $\partial_\mu\log p=(x-\mu)/\sigma^2$이 곱해진다. 두 식이 같은 값이라는 것은 부분적분으로 직접 확인된다. $f$가 미분 가능하고, $\lvert x\rvert\to\infty$에서 $f(x)p(x)\to0$이며, 양쪽 기댓값이 유한하다고 둔다.

$$
\begin{aligned}
\mathbb{E}\Big[f(x)\frac{x-\mu}{\sigma^2}\Big]
&=-\int f(x)\,p'(x)\,dx
&&p'=-\tfrac{x-\mu}{\sigma^2}p\\
&=-\big[f(x)p(x)\big]_{-\infty}^{\infty}+\int f'(x)p(x)\,dx
&&\text{부분적분}\\
&=\mathbb{E}[f'(x)]
&&\text{경계항 0}
\end{aligned}
\tag{10}
$$

식 (10)에 $\mu=0$, $\sigma=1$, $f(\epsilon)=\epsilon^n$을 넣으면 $\mathbb{E}[\epsilon^{n+1}]=n\,\mathbb{E}[\epsilon^{n-1}]$이다. 여기서 $\mathbb{E}[\epsilon^2]=1$, $\mathbb{E}[\epsilon^4]=3$, $\mathbb{E}[\epsilon^6]=15$가 차례로 나오고, 홀수 차수는 대칭성 때문에 0이다. 이 값을 다음 계산에 쓴다.

## 이차함수 하나로 두 분산을 비교한다

$f(x)=x^2$, $x\sim\mathcal{N}(\mu,\sigma^2)$로 둔다. $J=\mu^2+\sigma^2$이고 $\partial J/\partial\mu=2\mu$다. 표본 하나로 만든 두 추정량을 $\epsilon$으로 쓴다. 점수함수는 $S=(x-\mu)/\sigma^2=\epsilon/\sigma$다.

$$
\begin{aligned}
G_{\mathrm{score}}
&=(\mu+\sigma\epsilon)^2\frac{\epsilon}{\sigma}
=\frac{\mu^2}{\sigma}\epsilon+2\mu\epsilon^2+\sigma\epsilon^3\\
G_{\mathrm{rep}}
&=2(\mu+\sigma\epsilon)
\end{aligned}
$$

둘의 평균은 모두 $2\mu$다. $G_{\mathrm{rep}}$의 분산은 $4\sigma^2$이다. $G_{\mathrm{score}}$는 제곱해서 짝수 차수만 남긴다.

$$
\begin{aligned}
\mathbb{E}[G_{\mathrm{score}}^2]
&=\frac{\mu^4}{\sigma^2}\mathbb{E}[\epsilon^2]+(4\mu^2+2\mu^2)\mathbb{E}[\epsilon^4]+\sigma^2\mathbb{E}[\epsilon^6]\\
&=\frac{\mu^4}{\sigma^2}+18\mu^2+15\sigma^2\\
\operatorname{Var}(G_{\mathrm{score}})
&=\frac{\mu^4}{\sigma^2}+14\mu^2+15\sigma^2
\end{aligned}
\tag{11}
$$

첫 줄의 $4\mu^2$은 $2\mu\epsilon^2$의 제곱에서, $2\mu^2$은 첫 항과 셋째 항의 교차곱에서 나왔다. 마지막 줄은 $(2\mu)^2$을 뺀 것이다.

최적 기준선은 식 (8)로 구한다. $\mathbb{E}[S^2]=1/\sigma^2$이고 $\mathbb{E}[fS^2]=\mathbb{E}[(\mu+\sigma\epsilon)^2\epsilon^2]/\sigma^2=(\mu^2+3\sigma^2)/\sigma^2$이므로 $b^*=\mu^2+3\sigma^2$이다. 기준선이 줄이는 분산은 $(\mathbb{E}[fS^2])^2/\mathbb{E}[S^2]=(\mu^2+3\sigma^2)^2/\sigma^2$이고, 식 (11)에서 빼면 $8\mu^2+6\sigma^2$이 남는다. 평균 $b=J$를 쓰면 $(J-b^*)^2\,\mathbb{E}[S^2]=4\sigma^2$만큼 더 커서 $8\mu^2+10\sigma^2$이다.

$\mu=1$, $\sigma=0.5$를 넣는다. 참 기울기는 2다.

| 추정량 | 분산 식 | 대입 | 값 |
|---|---|---|---|
| 점수함수, 기준선 없음 | $\mu^4/\sigma^2+14\mu^2+15\sigma^2$ | $4+14+3.75$ | 21.75 |
| 점수함수, $b=J=1.25$ | $8\mu^2+10\sigma^2$ | $8+2.5$ | 10.5 |
| 점수함수, $b^*=1.75$ | $8\mu^2+6\sigma^2$ | $8+1.5$ | 9.5 |
| 재매개변수화 | $4\sigma^2$ | $4\times0.25$ | 1 |

식 (1)에 따라 같은 정밀도를 얻으려면 기준선 없는 점수함수 추정은 재매개변수화보다 표본이 21.75배 필요하다. $\sigma\to0$이면 차이가 더 벌어진다. $\mu\ne0$일 때 식 (11)은 $\mu^4/\sigma^2$ 때문에 발산하고 $4\sigma^2$은 0으로 간다.

차원도 영향을 준다. $f(\mathbf{x})=\lVert\mathbf{x}\rVert^2$이고 각 좌표가 독립으로 $\mathcal{N}(\mu,\sigma^2)$를 따른다고 하자. 첫 좌표의 평균에 대한 점수함수 추정량은 $f\epsilon_1/\sigma$다. 나머지 좌표의 합 $R=\sum_{k\ge2}x_k^2$은 $\epsilon_1$과 독립이고 $f\ge R\ge0$이므로 분산의 하한이 나온다.

$$
\operatorname{Var}\Big(\frac{f\epsilon_1}{\sigma}\Big)
\ge\frac{\mathbb{E}[R^2]}{\sigma^2}-4\mu^2
\ge\frac{(d-1)^2(\mu^2+\sigma^2)^2}{\sigma^2}-4\mu^2
$$

첫 좌표와 무관한 값이 모두 곱해져 $d^2$ 크기의 잡음이 된다. $b=J=d(\mu^2+\sigma^2)$를 빼면 $R$의 평균이 사라지고 흔들림 $\operatorname{Var}(R)=(d-1)(4\mu^2\sigma^2+2\sigma^4)$만 남아, 분산은 $8\mu^2+10\sigma^2+(d-1)(4\mu^2+2\sigma^2)$이 된다. 재매개변수화 추정량은 $\partial f/\partial x_1=2x_1$만 보므로 $d$와 무관하게 $4\sigma^2$이다.

### 재매개변수화의 분산이 더 큰 경우

위 순서는 $f$의 성질에 달려 있다. $f(x)=\sin(kx)$, $\mu=0$, $\sigma=1$로 바꿔 본다. 필요한 기댓값은 $\mathbb{E}[\cos(t\epsilon)]=e^{-t^2/2}$과, 이를 $t$로 두 번 미분해 얻는 $\mathbb{E}[\epsilon^2\cos(t\epsilon)]=(1-t^2)e^{-t^2/2}$이다. 제곱을 배각공식으로 풀고 $t=2k$를 넣는다.

$$
\begin{aligned}
\mathbb{E}[G_{\mathrm{rep}}^2]
&=k^2\,\mathbb{E}[\cos^2(k\epsilon)]
=\frac{k^2}{2}\big(1+e^{-2k^2}\big)\\
\mathbb{E}[G_{\mathrm{score}}^2]
&=\mathbb{E}[\sin^2(k\epsilon)\,\epsilon^2]
=\frac12\big(1-(1-4k^2)e^{-2k^2}\big)
\end{aligned}
$$

두 추정량의 평균이 같으므로 제곱평균의 차이가 곧 분산의 차이다. $k=5$이면 지수항은 $e^{-50}$ 수준이라 각각 약 12.5와 0.5다. 이번에는 점수함수 추정량의 분산이 작다. 점수함수 추정은 $f$의 크기에, 재매개변수화 추정은 $f$의 기울기에 비례해 흔들린다. 값은 작고 빠르게 진동하는 함수에서는 뒤쪽이 불리하다.

## 학습 시각을 고르게 뽑지 않을 때의 손실

확산 모델과 플로우 모델의 손실은 시각 $t\in(0,1)$에 대한 적분이다. 시각별 손실을 $\ell(t)$, 표집 밀도를 $\pi(t)$, 표본에 곱하는 가중치를 $w(t)$라고 하면 다음이 성립한다.

$$
\mathbb{E}_{t\sim\pi}[w(t)\ell(t)]=\int_0^1\pi(t)\,w(t)\,\ell(t)\,dt
\tag{12}
$$

기댓값은 곱 $\pi(t)w(t)$에만 의존한다. 이 곱을 **유효 가중치**라고 하자. 표집 밀도를 바꾸는 일은 $w$를 어떻게 하느냐에 따라 두 가지로 갈린다.

- $w$를 그대로 두면 유효 가중치가 바뀐다. 최소화하는 목적함수 자체가 달라진다.
- 목표 가중치 $\lambda(t)$를 정하고 $w=\lambda/\pi$로 보정하면 목적함수는 같고 분산만 달라진다. 이것이 식 (2)의 중요도 표집이다. $\lambda(t)\ell(t)\ne0$인 곳에서 $\pi(t)>0$이어야 한다.

$\ell(t)=t^2$으로 손 계산을 해 본다. 목표는 $\lambda=1$, 즉 $\int_0^1t^2dt=1/3$이다.

| $\pi(t)$ | $w(t)$ | 기댓값 | 제곱평균 | 분산 |
|---|---|---|---|---|
| $1$ | $1$ | $\int_0^1t^2dt=1/3$ | $\int_0^1t^4dt=1/5$ | $1/5-1/9=4/45$ |
| $2t$ | $1/(2t)$ | $\int_0^1 2t\cdot\frac t2\,dt=1/3$ | $\int_0^1 2t\cdot\frac{t^2}{4}dt=1/8$ | $1/8-1/9=1/72$ |
| $2t$ | $1$ | $\int_0^1 2t^3dt=1/2$ | $\int_0^1 2t^5dt=1/3$ | $1/3-1/4=1/12$ |

둘째 줄은 같은 값을 더 작은 분산으로 추정한다. 셋째 줄은 다른 값을 추정한다.

### 기울기 분산을 줄이는 시각 분포

학습에서 평균하는 것은 손실값이 아니라 기울기다. 시각 외의 무작위성(데이터, 노이즈)을 $\boldsymbol{\xi}$로 묶고, 표본 기울기 $\mathbf{g}(t,\boldsymbol{\xi})$의 조건부 제곱평균을 $m(t)=\mathbb{E}[\lVert\mathbf{g}(t,\boldsymbol{\xi})\rVert^2\mid t]$라고 하자. $\lambda\ge0$이고 $0<\int_0^1\lambda\sqrt m\,dt<\infty$라고 가정한다. 보정한 추정량 $\mathbf{G}=\frac{\lambda(t)}{\pi(t)}\mathbf{g}(t,\boldsymbol{\xi})$의 제곱평균은 다음과 같다.

$$
\begin{aligned}
\mathbb{E}\lVert\mathbf{G}\rVert^2
&=\int_0^1\pi\,\frac{\lambda^2}{\pi^2}\,m\,dt
=\int_0^1\frac{\lambda^2m}{\pi}\,dt\\
&=\int_0^1\frac{\lambda^2m}{\pi}\,dt\int_0^1\pi\,dt
&&\textstyle\int\pi=1\\
&\ge\Big(\int_0^1\lambda\sqrt m\,dt\Big)^2
&&\text{코시-슈바르츠}
\end{aligned}
$$

등호는 $\pi^*(t)\propto\lambda(t)\sqrt{m(t)}$일 때 성립한다. $\mathbf{G}$의 평균은 $\pi$와 무관하므로 좌표별 분산의 합도 이때 가장 작다. 식 (4)에서 $\lvert f\rvert$가 기울기의 제곱평균제곱근으로 바뀐 형태다.

### 두 리뷰의 시각 분포

[Scaling Rectified Flow Transformers](/posts/sd3/)는 $r\sim\mathcal{N}(m,s^2)$를 뽑아 $t=\operatorname{sigmoid}(r)$로 둔다. $dr/dt=1/\{t(1-t)\}$이므로 [변수변환](/posts/math-change-of-variables/)에서 밀도가 나온다. 여기서 $m$은 앞 절의 $m(t)$가 아니라 위치 매개변수다.

$$
\pi(t)=\frac{1}{s\sqrt{2\pi}\,t(1-t)}
\exp\Big(-\frac{(\operatorname{logit}t-m)^2}{2s^2}\Big)
\tag{13}
$$

이 논문의 가중치 $w_t^\pi=\frac{t}{1-t}\pi(t)$에는 밀도 $\pi(t)$가 그대로 곱해져 있다. $1/\pi$로 되돌리지 않으므로 식 (12)의 첫 번째 경우, 곧 목적함수를 바꾸는 선택이다.

[EDM](/posts/edm/)은 $\ln\sigma\sim\mathcal{N}(P_{mean},P_{std}^2)$로 노이즈 수준을 뽑고 손실 가중치를 $\lambda(\sigma)c_{out}(\sigma)^2=1$이 되게 정한다. 네트워크 출력 $F_\theta$의 오차에 붙는 표본 가중치가 1이므로, 그 공간의 유효 가중치는 표집 밀도 자체다. 균등 표집과 가중치 $\lambda$를 쓰던 코드에서 표집만 $\pi\propto\lambda$로 바꾸고 $\lambda$를 지우지 않으면 유효 가중치가 $\lambda^2$에 비례하게 된다.

### 세 예를 표본으로 확인하기

아래 코드는 이차함수의 기울기 추정량 세 개, $N=2$의 자기정규화 추정, 시각 표집 세 가지를 표본으로 계산한다. 기울기의 기준값은 표본을 쓰지 않고 수치 적분한 $J$의 중앙차분으로 구한다.

```python
import numpy as np
from scipy.integrate import quad

rng = np.random.default_rng(0)
mu, sigma, M = 1.0, 0.5, 1_000_000


def J(m):  # 표본을 쓰지 않는 수치 적분
    c = sigma * np.sqrt(2 * np.pi)
    dens = lambda x: np.exp(-(x - m) ** 2 / (2 * sigma**2)) / c
    return quad(lambda x: x**2 * dens(x), m - 10 * sigma, m + 10 * sigma)[0]


h = 1e-4
print(f"finite difference dJ/dmu = {(J(mu + h) - J(mu - h)) / (2 * h):.4f}")

x = mu + sigma * rng.standard_normal(M)
S = (x - mu) / sigma**2          # 평균 mu에 대한 점수함수
b = mu**2 + 3 * sigma**2         # 최적 기준선
rows = [
    ("score", x**2 * S, mu**4 / sigma**2 + 14 * mu**2 + 15 * sigma**2),
    ("score-b*", (x**2 - b) * S, 8 * mu**2 + 6 * sigma**2),
    ("reparam", 2 * x, 4 * sigma**2),
]
for name, g, var in rows:
    se = g.std(ddof=1) / np.sqrt(M)
    print(f"{name:8s} mean = {g.mean():.4f} (se {se:.4f})",
          f"var = {g.var(ddof=1):.3f} formula = {var:.3f}")

p, f = np.array([0.5, 0.3, 0.2]), np.array([1.0, 2.0, 10.0])
k = rng.integers(0, 3, size=(M, 2))   # q = 1/3, 표본 2개씩
w = 3 * p[k]
snis = (w * f[k]).sum(axis=1) / w.sum(axis=1)
print(f"SNIS N=2 mean = {snis.mean():.4f}  target I = {(p * f).sum():.4f}")

u = rng.random(M)
t = np.sqrt(1.0 - u)                  # 밀도 2t, 0은 나오지 않는다
print(f"time uniform = {(u**2).mean():.4f}",
      f"weighted = {(t**2 / (2 * t)).mean():.4f}",
      f"unweighted = {(t**2).mean():.4f}")
```

```text
finite difference dJ/dmu = 2.0000
score    mean = 2.0055 (se 0.0047) var = 21.822 formula = 21.750
score-b* mean = 2.0020 (se 0.0031) var = 9.526 formula = 9.500
reparam  mean = 2.0010 (se 0.0010) var = 1.001 formula = 1.000
SNIS N=2 mean = 3.6982  target I = 3.1000
time uniform = 0.3332 weighted = 0.3334 unweighted = 0.5000
```

세 기울기 추정량의 평균은 중앙차분과 표본 오차 안에서 일치하고, 표본분산은 유도한 식과 맞는다. 자기정규화 추정의 평균은 참값 3.1이 아니라 앞에서 손으로 구한 3.6992를 따른다. 시각 표집에서는 가중치를 곱한 경우만 균등 표집과 같은 값으로 모인다.

## 조건이 깨지면 다른 값을 추정한다

**점수함수의 미분 변수.** 식 (6)은 매개변수로 미분한 $\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(\mathbf{x})$를 쓴다. [스코어 매칭](/posts/math-score-matching/)의 스코어는 $\nabla_{\mathbf{x}}\log p(\mathbf{x})$다. 가우시안에서 $\partial_\mu\log p=(x-\mu)/\sigma^2$이고 $\partial_x\log p=-(x-\mu)/\sigma^2$이므로, 둘을 바꿔 쓰면 기울기의 부호가 뒤집힌다.

**지지집합이 움직이는 분포.** $x\sim\mathcal{U}(0,\theta)$, $f(x)=x$이면 $J=\theta/2$이고 $J'=1/2$이다. 그런데 $\partial_\theta\log p_\theta=-1/\theta$를 식 (6)에 넣으면 $\mathbb{E}[x\cdot(-1/\theta)]=-1/2$이 나온다. $J=\frac1\theta\int_0^\theta f(x)\,dx$를 직접 미분하면 $-J/\theta$ 외에 적분 구간의 끝에서 $f(\theta)/\theta=1$이 더해지는데, 점수함수 추정에는 이 항이 없다. $x=\theta u$, $u\sim\mathcal{U}(0,1)$로 재매개변수화하면 $\mathbb{E}[f'(\theta u)u]=\mathbb{E}[u]=1/2$로 맞는다.

**불연속인 $f$.** $f(x)=\mathbf{1}[x>0]$, $x\sim\mathcal{N}(\mu,\sigma^2)$이면 $f'$은 0을 제외한 모든 점에서 0이다. 재매개변수화 추정값은 0이다. 실제 기울기는 점수함수 추정으로 얻는 $\int_0^\infty\frac{x-\mu}{\sigma^2}p(x)\,dx=-[p(x)]_0^\infty=p(0)>0$이다. ReLU처럼 연속이고 꺾인 점만 있는 함수에서는 이 문제가 생기지 않는다.

**같은 배치로 만든 기준선.** $b$를 그 배치의 평균 $\bar f=\frac1N\sum_jf_j$로 두면 $\bar f$ 안에 $f_i$가 들어 있어 $b$가 표본에 의존한다. $j\ne i$이면 독립성과 식 (7)에서 $\mathbb{E}[f_jS_i]=0$이므로 $\mathbb{E}[\bar fS_i]=J'/N$이고, 추정량의 기댓값은 $(1-\frac1N)J'$으로 줄어든다. $N=1$이면 0이다. $i$번째 표본을 뺀 나머지의 평균을 쓰면 편향이 없다($N\ge2$).

**꼬리가 얇은 제안분포.** $p=\mathcal{N}(0,1)$, $q=\mathcal{N}(0,s^2)$에서 가중치의 제곱평균은 다음과 같다.

$$
\mathbb{E}_q[w^2]=\int\frac{p^2}{q}\,dx
=\frac{s}{\sqrt{2\pi}}\int e^{-\left(1-\frac{1}{2s^2}\right)x^2}dx
=\frac{s^2}{\sqrt{2s^2-1}}
$$

마지막 등호는 $s^2>1/2$일 때만 성립하고, $s^2\le1/2$이면 적분이 발산한다. 추정량은 여전히 불편이지만 분산이 무한대라 식 (1)의 표준오차를 쓸 수 없다. 시각 표집에서도 같은 일이 생긴다. 식 (13)에서 뽑고 $1/\pi(t)$로 균등 가중치를 되살리면 제곱평균은 $\int_0^1\ell(t)^2/\pi(t)\,dt$다. $r=\operatorname{logit}t$로 치환하면 $r\to-\infty$에서 $1/\pi$와 $dt$가 합쳐져 $e^{2r+(r-m)^2/(2s^2)}$에 비례하며 발산한다. 끝점 근처에서 $\lvert\ell(t)\rvert$가 양의 상수보다 크면 분산이 무한대다.

**로그를 취한 중요도 표집.** 주변우도를 $\hat p(\mathbf{x})=\frac1N\sum_ip(\mathbf{x},\mathbf{z}_i)/q(\mathbf{z}_i\mid\mathbf{x})$로 추정하면 $\mathbb{E}[\hat p(\mathbf{x})]=p(\mathbf{x})$다. 그러나 [옌센 부등식](/posts/math-kl-divergence/)에서 $\mathbb{E}[\log\hat p(\mathbf{x})]\le\log p(\mathbf{x})$이므로 로그우도로 보고하는 값은 평균적으로 낮다. $\hat p$가 상수일 때만 등호가 성립한다.

## 리뷰에서 이 식이 나타나는 자리

- [Auto-Encoding Variational Bayes](/posts/auto-encoding-variational-bayes/): Eq. 4와 5에서 $\tilde z=g_\phi(\epsilon,x)$로 치환해 식 (9)의 추정량을 만들고, 점수함수 형태의 추정량은 분산이 커서 피할 대상으로 제시한다.
- [Variational Inference with Normalizing Flows](/posts/variational-inference-with-normalizing-flows/): 확률적 역전파라는 이름으로 $z=\mu+\sigma\epsilon$을 쓰며, 데이터 점 하나당 잠재변수 표본 하나로 학습하고 주변우도는 표본 200개의 중요도 표집으로 추정한다.
- [Neural Variational Inference and Learning in Belief Networks](/posts/neural-variational-inference-and-learning-in-bel/): 잠재변수가 이산이어도 성립하는 식 (6)을 추론 네트워크의 기울기 식 (4)와 (6)으로 쓰고, 학습 신호에서 $c$와 $C_\psi(x)$를 기준선으로 뺀다.
- [Elucidating the Design Space of Diffusion-Based Generative Models](/posts/edm/): 유효 가중치를 $w(\sigma)=\lambda(\sigma)c_{out}(\sigma)^2=1$로 맞추고, 노이즈 수준별 비중은 로그 정규 표집 분포가 정한다.
- [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](/posts/sd3/): 식 (D4)에서 비균등 시각 표집을 균등 표집의 가중치로 바꿔 쓰고, 식 (19)의 logit-normal 분포로 중간 시각을 더 자주 뽑는다.

## 참고문헌

- Shakir Mohamed, Mihaela Rosca, Michael Figurnov 외, *Monte Carlo Gradient Estimation in Machine Learning*, arXiv 2019. <https://arxiv.org/abs/1906.10652>
- Ronald J. Williams, *Simple statistical gradient-following algorithms for connectionist reinforcement learning*, Machine Learning 1992. <https://doi.org/10.1007/BF00992696>
- Diederik P Kingma, Max Welling, *Auto-Encoding Variational Bayes*, arXiv 2013. <https://arxiv.org/abs/1312.6114>
