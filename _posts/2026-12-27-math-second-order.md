---
title: "헤시안과 자연경사, Muon의 직교화"
date: 2026-12-27 09:20:00 +0900
categories:
  - AI
  - Math
tags: [math, optimization, hessian, natural-gradient, fisher-information, muon]
description: "뉴턴법과 안정한 학습률 2/L, KL 발산의 이차항에서 나오는 자연경사, 스펙트럼 노름 최급강하로 본 Muon과 Newton-Schulz 반복을 단계별로 유도한다."
permalink: /posts/math-second-order/
math: true
---

[Muon과 AdamW의 미세조정 격차를 다룬 리뷰](/posts/pretraining-data-scale-reverses-the-muon-adamw-f/)에는 $\mathbf{W}_{t+1}=\mathbf{W}_t-\eta\,\operatorname{polar}(\nabla\mathcal{L}(\mathbf{W}_t))$라는 갱신식이 나온다. 기울기를 특잇값 분해한 뒤 특잇값을 모두 1로 바꾼 행렬을 빼는 식이다. [통계 다양체 위의 플로우 매칭 리뷰](/posts/categorical-flow-matching-on-statistical-manifol/)에서는 손실이 가장 가파르게 줄어드는 방향이 $-\mathbf{G}^{-1}\nabla\mathcal{L}$이고, 여기서 $\mathbf{G}$는 피셔 행렬이다. 경사하강법의 방향은 $-\nabla\mathcal{L}$이다.

같은 손실에서 가장 가파른 방향이 여러 개인 이유는 한 걸음의 크기를 재는 자가 다르기 때문이다. 유클리드 노름으로 재면 경사하강법, KL 발산으로 재면 자연경사, 스펙트럼 노름으로 재면 Muon이 나온다. 아래에서는 손실을 $\mathcal{L}$, 기울기의 립시츠 상수를 $L$, 피셔 행렬을 $\mathbf{F}$로 쓴다. $\mathbf{G}$는 행렬 매개변수에 대한 기울기다.

## 이차 근사에서 나오는 뉴턴 스텝

손실 $\mathcal{L}:\mathbb{R}^d\to\mathbb{R}$이 두 번 연속 미분 가능하다고 하자. $\mathbf{g}=\nabla\mathcal{L}(\boldsymbol{\theta})$, $\mathbf{H}=\nabla^2\mathcal{L}(\boldsymbol{\theta})$로 둔다. **헤시안** $\mathbf{H}$의 성분은 $H_{ij}=\partial^2\mathcal{L}/\partial\theta_i\partial\theta_j$이고, 이차 미분이 연속이므로 미분 순서를 바꿀 수 있어 대칭이다.

변위 $\boldsymbol{\delta}$를 고정하고 $\psi(r)=\mathcal{L}(\boldsymbol{\theta}+r\boldsymbol{\delta})$라는 한 변수 함수를 만든다. 연쇄법칙을 두 번 쓰면 다음과 같다.

$$
\begin{aligned}
\psi'(r)&=\nabla\mathcal{L}(\boldsymbol{\theta}+r\boldsymbol{\delta})^\top\boldsymbol{\delta},\\
\psi''(r)&=\boldsymbol{\delta}^\top
\nabla^2\mathcal{L}(\boldsymbol{\theta}+r\boldsymbol{\delta})\,
\boldsymbol{\delta}.
\end{aligned}
$$

테일러 정리에서 $\psi(1)=\psi(0)+\psi'(0)+\tfrac12\psi''(r)$인 $r\in(0,1)$이 있다. 헤시안이 연속이므로 $\boldsymbol{\theta}+r\boldsymbol{\delta}$에서의 헤시안을 $\mathbf{H}$로 바꿀 때 생기는 오차는 $o(\lVert\boldsymbol{\delta}\rVert^2)$이다.

$$
\mathcal{L}(\boldsymbol{\theta}+\boldsymbol{\delta})
=\mathcal{L}(\boldsymbol{\theta})+\mathbf{g}^\top\boldsymbol{\delta}
+\tfrac12\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta}
+o(\lVert\boldsymbol{\delta}\rVert^2)
\tag{1}
$$

나머지를 버린 이차 모형을 $q(\boldsymbol{\delta})$라 하자. $\mathbf{H}$가 대칭이므로 $\nabla(\tfrac12\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta})=\tfrac12(\mathbf{H}+\mathbf{H}^\top)\boldsymbol{\delta}=\mathbf{H}\boldsymbol{\delta}$이고, $\nabla q=\mathbf{g}+\mathbf{H}\boldsymbol{\delta}$다. $\mathbf{H}$가 양의 정부호이면 역행렬이 있고 정류점은 하나다.

$$
\boldsymbol{\delta}_{\mathrm{N}}=-\mathbf{H}^{-1}\mathbf{g}
$$

이 점이 최솟값인지는 완전제곱으로 확인한다. $\mathbf{g}=-\mathbf{H}\boldsymbol{\delta}_{\mathrm{N}}$을 $q$에 넣고 묶는다.

$$
\begin{aligned}
q(\boldsymbol{\delta})
&=\mathcal{L}(\boldsymbol{\theta})
-\boldsymbol{\delta}_{\mathrm{N}}^\top\mathbf{H}\boldsymbol{\delta}
+\tfrac12\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta}\\
&=\mathcal{L}(\boldsymbol{\theta})
-\tfrac12\boldsymbol{\delta}_{\mathrm{N}}^\top\mathbf{H}\boldsymbol{\delta}_{\mathrm{N}}
+\tfrac12(\boldsymbol{\delta}-\boldsymbol{\delta}_{\mathrm{N}})^\top
\mathbf{H}(\boldsymbol{\delta}-\boldsymbol{\delta}_{\mathrm{N}})\\
&=\mathcal{L}(\boldsymbol{\theta})
-\tfrac12\mathbf{g}^\top\mathbf{H}^{-1}\mathbf{g}
+\tfrac12(\boldsymbol{\delta}-\boldsymbol{\delta}_{\mathrm{N}})^\top
\mathbf{H}(\boldsymbol{\delta}-\boldsymbol{\delta}_{\mathrm{N}}).
\end{aligned}
$$

마지막 항은 양의 정부호 이차형식이라 $\boldsymbol{\delta}=\boldsymbol{\delta}_{\mathrm{N}}$에서만 0이다. 손실이 정확히 이차식이면 뉴턴 스텝 한 번으로 최소점에 도달한다.

양의 정부호 조건이 빠지면 결론도 바뀐다. $\mathcal{L}(x,y)=\tfrac12(x^2-y^2)$의 점 $(1,1)$에서 $\mathbf{g}=(1,-1)^\top$, $\mathbf{H}=\operatorname{diag}(1,-1)$이다. 뉴턴 스텝은 $-\mathbf{H}^{-1}\mathbf{g}=(-1,-1)^\top$이고 도착점은 안장점 $(0,0)$이다. 이때 $\mathbf{g}^\top\boldsymbol{\delta}_{\mathrm{N}}=0$이므로 하강 방향도 아니다.

## 고윳값이 정하는 학습률 상한

최소점이 $\boldsymbol{\theta}^\star$인 이차 손실 $\mathcal{L}=\tfrac12(\boldsymbol{\theta}-\boldsymbol{\theta}^\star)^\top\mathbf{H}(\boldsymbol{\theta}-\boldsymbol{\theta}^\star)$를 보자. $\mathbf{H}$는 대칭 양의 정부호이고 고윳값은 $\lambda_1\ge\cdots\ge\lambda_d>0$이다. 오차를 $\mathbf{e}_t=\boldsymbol{\theta}_t-\boldsymbol{\theta}^\star$로 두면 기울기는 $\mathbf{H}\mathbf{e}_t$다. 고유분해 $\mathbf{H}=\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$와 $\mathbf{z}_t=\mathbf{Q}^\top\mathbf{e}_t$를 쓰면 방향별로 분리된다.

$$
\begin{aligned}
\mathbf{e}_{t+1}&=(\mathbf{I}-\eta\mathbf{H})\mathbf{e}_t
&&\text{(경사하강)}\\
\mathbf{z}_{t+1}&=(\mathbf{I}-\eta\boldsymbol{\Lambda})\mathbf{z}_t
&&\text{(}\mathbf{Q}^\top\text{를 곱함)}\\
z_{t,i}&=(1-\eta\lambda_i)^t z_{0,i}
&&\text{(성분별 반복)}
\end{aligned}
$$

모든 초기값에서 0으로 수렴하려면 모든 $i$에서 $\lvert 1-\eta\lambda_i\rvert<1$, 곧 $0<\eta\lambda_i<2$여야 한다. 가장 빡빡한 조건은 가장 큰 고윳값에서 나온다.

$$
0<\eta<\frac{2}{\lambda_1}
\tag{2}
$$

수렴 속도는 $\rho(\eta)=\max_i\lvert 1-\eta\lambda_i\rvert$가 정한다. $1-\eta\lambda_i$는 모두 $1-\eta\lambda_1$과 $1-\eta\lambda_d$ 사이에 있으므로 $\rho(\eta)=\max(1-\eta\lambda_d,\;\eta\lambda_1-1)$이다. 앞의 것은 $\eta$에 대해 감소하고 뒤의 것은 증가하므로 둘이 같아지는 점에서 최소가 된다.

$$
\eta^\star=\frac{2}{\lambda_1+\lambda_d},\qquad
\rho(\eta^\star)=\frac{\lambda_1-\lambda_d}{\lambda_1+\lambda_d}
=\frac{\kappa-1}{\kappa+1},\qquad
\kappa=\frac{\lambda_1}{\lambda_d}
$$

$\kappa$가 **조건수**다. $\kappa$가 크면 $\log\frac{\kappa+1}{\kappa-1}\approx 2/\kappa$이므로 오차를 $\varepsilon$배로 줄이는 데 약 $\tfrac{\kappa}{2}\log(1/\varepsilon)$번이 든다.

$\mathbf{H}=\operatorname{diag}(10,1)$, $\mathbf{e}_0=(1,1)^\top$이면 상한은 $2/10=0.2$다.

| $\eta$ | 방향별 배율 | 10번 뒤 $\mathbf{z}$의 크기 |
|---|---|---|
| 0.19 | $-0.9,\ 0.81$ | 0.3487, 0.1216 |
| 0.21 | $-1.1,\ 0.79$ | 2.5937, 0.0947 |

최적 학습률은 $2/11\approx0.1818$이고 이때 배율은 $9/11\approx0.8182$다. $\eta=0.21$에서도 두 번째 방향은 줄어든다. 발산은 곡률이 가장 큰 방향에서만 일어난다.

### 이차식이 아닌 손실

헤시안의 스펙트럼 노름이 모든 곳에서 $L$ 이하라고 하자. 기울기가 $L$-[립시츠](/posts/math-lipschitz/)라는 조건과 같다. 테일러 정리의 나머지항을 $\tfrac{L}{2}\lVert\boldsymbol{\delta}\rVert^2$로 누르고 $\boldsymbol{\delta}=-\eta\mathbf{g}$를 넣는다.

$$
\begin{aligned}
\mathcal{L}(\boldsymbol{\theta}-\eta\mathbf{g})
&\le\mathcal{L}(\boldsymbol{\theta})-\eta\lVert\mathbf{g}\rVert^2
+\tfrac{L}{2}\eta^2\lVert\mathbf{g}\rVert^2\\
&=\mathcal{L}(\boldsymbol{\theta})
-\eta\left(1-\tfrac{\eta L}{2}\right)\lVert\mathbf{g}\rVert^2.
\end{aligned}
$$

$0<\eta<2/L$이고 $\mathbf{g}\ne\mathbf{0}$이면 손실이 줄어든다. 일반 손실에서 이것은 감소를 보장하는 충분조건이다. 현재 위치의 $2/\lambda_1$을 넘겨도 이동한 곳의 곡률이 작으면 발산하지 않을 수 있다. 확률적 기울기에서의 분석은 [SGD와 Adam의 모멘트, 수렴 분석](/posts/math-adam-convergence/)에서 다룬다.

### 전처리는 헤시안을 바꾼다

대칭 양의 정부호 행렬 $\mathbf{P}$를 고정하고 $\boldsymbol{\theta}_{t+1}=\boldsymbol{\theta}_t-\eta\mathbf{P}^{-1}\nabla_{\boldsymbol{\theta}}\mathcal{L}$로 갱신한다. $\boldsymbol{\phi}=\mathbf{P}^{1/2}\boldsymbol{\theta}$로 두면 $\boldsymbol{\theta}=\mathbf{P}^{-1/2}\boldsymbol{\phi}$이고, 연쇄법칙에서 $\nabla_{\boldsymbol{\phi}}\mathcal{L}=\mathbf{P}^{-1/2}\nabla_{\boldsymbol{\theta}}\mathcal{L}$이다. 갱신식 양변에 $\mathbf{P}^{1/2}$을 곱한다.

$$
\begin{aligned}
\boldsymbol{\phi}_{t+1}
&=\boldsymbol{\phi}_t-\eta\mathbf{P}^{-1/2}\nabla_{\boldsymbol{\theta}}\mathcal{L}
=\boldsymbol{\phi}_t-\eta\nabla_{\boldsymbol{\phi}}\mathcal{L},\\
\nabla_{\boldsymbol{\phi}}^2\mathcal{L}
&=\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}
=\mathbf{P}^{1/2}(\mathbf{P}^{-1}\mathbf{H})\mathbf{P}^{-1/2}.
\end{aligned}
$$

마지막 등식은 이 헤시안이 $\mathbf{P}^{-1}\mathbf{H}$와 닮은 행렬임을 보여 준다. 두 행렬의 고윳값이 같으므로 식 (2)의 상한은 $2/\lambda_{\max}(\mathbf{P}^{-1}\mathbf{H})$로 바뀐다. $\mathbf{P}=\mathbf{H}$로 두면 고윳값이 모두 1이고 조건수도 1이다. 뉴턴법은 조건수를 1로 만드는 전처리다.

## KL 발산의 이차항은 피셔 정보다

확률모형 $p_{\boldsymbol{\theta}}(\mathbf{x})$에서는 매개변수의 거리보다 분포가 얼마나 달라졌는지가 중요할 때가 많다. 지지집합이 $\boldsymbol{\theta}$에 의존하지 않고 그 위에서 $p_{\boldsymbol{\theta}}>0$이며, $\boldsymbol{\theta}$에 대해 두 번 연속 미분 가능하고, 미분과 적분을 바꿀 수 있다고 가정한다. **피셔 정보 행렬**은 다음과 같다. 스코어의 제곱이 적분 가능해야 정의된다.

$$
\mathbf{F}(\boldsymbol{\theta})
=\mathbb{E}_{p_{\boldsymbol{\theta}}}\!\left[
\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(\mathbf{x})\,
\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(\mathbf{x})^\top
\right]
$$

여기서 스코어는 매개변수에 대한 미분이다. 확산 모형에서 쓰는 $\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$와 미분하는 변수가 다르다. 두 가지 항등식이 필요하다. 첫째, 스코어의 평균은 0이다.

$$
\mathbb{E}_{p_{\boldsymbol{\theta}}}[\nabla\log p_{\boldsymbol{\theta}}]
=\int p_{\boldsymbol{\theta}}
\frac{\nabla p_{\boldsymbol{\theta}}}{p_{\boldsymbol{\theta}}}\,d\mathbf{x}
=\nabla\int p_{\boldsymbol{\theta}}\,d\mathbf{x}
=\nabla 1=\mathbf{0}
$$

둘째, $\nabla\log p_{\boldsymbol{\theta}}=\nabla p_{\boldsymbol{\theta}}/p_{\boldsymbol{\theta}}$를 몫의 미분법으로 한 번 더 미분하고 기댓값을 취한다.

$$
\begin{aligned}
\nabla^2\log p_{\boldsymbol{\theta}}
&=\frac{\nabla^2p_{\boldsymbol{\theta}}}{p_{\boldsymbol{\theta}}}
-\nabla\log p_{\boldsymbol{\theta}}\,
\nabla\log p_{\boldsymbol{\theta}}^\top,\\
\mathbb{E}_{p_{\boldsymbol{\theta}}}[\nabla^2\log p_{\boldsymbol{\theta}}]
&=\nabla^2\!\int p_{\boldsymbol{\theta}}\,d\mathbf{x}-\mathbf{F}
=-\mathbf{F}.
\end{aligned}
$$

이제 $K(\boldsymbol{\delta})=D_{\mathrm{KL}}(p_{\boldsymbol{\theta}}\,\Vert\,p_{\boldsymbol{\theta}+\boldsymbol{\delta}})$를 $\boldsymbol{\delta}=\mathbf{0}$에서 전개한다. 기댓값을 취하는 분포 $p_{\boldsymbol{\theta}}$는 $\boldsymbol{\delta}$와 무관하므로 미분은 로그 안에만 걸린다.

$$
\begin{aligned}
K(\mathbf{0})&=0,\\
\nabla K(\mathbf{0})
&=-\mathbb{E}_{p_{\boldsymbol{\theta}}}[\nabla\log p_{\boldsymbol{\theta}}]
=\mathbf{0},&&\text{(첫 항등식)}\\
\nabla^2K(\mathbf{0})
&=-\mathbb{E}_{p_{\boldsymbol{\theta}}}[\nabla^2\log p_{\boldsymbol{\theta}}]
=\mathbf{F}.&&\text{(둘째 항등식)}
\end{aligned}
$$

식 (1)을 $K$에 적용하면 다음을 얻는다.

$$
D_{\mathrm{KL}}(p_{\boldsymbol{\theta}}\,\Vert\,
p_{\boldsymbol{\theta}+\boldsymbol{\delta}})
=\tfrac12\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})
\boldsymbol{\delta}+o(\lVert\boldsymbol{\delta}\rVert^2)
\tag{3}
$$

인자의 순서를 바꾼 $\tilde K(\boldsymbol{\delta})=D_{\mathrm{KL}}(p_{\boldsymbol{\theta}+\boldsymbol{\delta}}\,\Vert\,p_{\boldsymbol{\theta}})$는 이차항까지 같다. $p'=p_{\boldsymbol{\theta}+\boldsymbol{\delta}}$로 줄여 쓰고 곱의 미분법을 적용한다.

$$
\begin{aligned}
\nabla\tilde K&=\int\nabla p'\,\log\frac{p'}{p_{\boldsymbol{\theta}}}\,d\mathbf{x}
+\int\nabla p'\,d\mathbf{x}
=\int\nabla p'\,\log\frac{p'}{p_{\boldsymbol{\theta}}}\,d\mathbf{x},\\
\nabla^2\tilde K&=\int\nabla^2p'\,\log\frac{p'}{p_{\boldsymbol{\theta}}}\,d\mathbf{x}
+\int\frac{\nabla p'\,\nabla p'^\top}{p'}\,d\mathbf{x}.
\end{aligned}
$$

$\boldsymbol{\delta}=\mathbf{0}$에서는 로그가 0이므로 $\nabla\tilde K=\mathbf{0}$이고, $\nabla^2\tilde K$에는 둘째 적분인 $\mathbf{F}$만 남는다. [KL 발산](/posts/math-kl-divergence/)은 비대칭이지만 그 비대칭은 삼차항부터 나타난다.

### 일차원 가우시안의 피셔 행렬

$\mathcal{N}(m,s^2)$에서 $\boldsymbol{\theta}=(m,s)$로 두고 $z=(x-m)/s$라 하자. 로그밀도 $-\log s-(x-m)^2/(2s^2)+\text{상수}$를 미분하면 스코어는 $\partial_m\log p=z/s$, $\partial_s\log p=(z^2-1)/s$다. 표준 가우시안의 $\mathbb{E}[z^2]=1$, $\mathbb{E}[z]=\mathbb{E}[z^3]=0$, $\mathbb{E}[z^4]=3$을 넣는다.

$$
\mathbf{F}=\frac{1}{s^2}
\begin{pmatrix}
\mathbb{E}[z^2]&\mathbb{E}[z^3-z]\\
\mathbb{E}[z^3-z]&\mathbb{E}[z^4-2z^2+1]
\end{pmatrix}
=\begin{pmatrix}1/s^2&0\\0&2/s^2\end{pmatrix}
$$

$s=2$에서 $s$만 0.1 늘려 보자. 이차 근사는 $\tfrac12\cdot\tfrac{2}{4}\cdot0.1^2=0.0025$다. 정확한 값은 다음과 같다.

$$
\begin{aligned}
D_{\mathrm{KL}}(\mathcal{N}(0,2^2)\,\Vert\,\mathcal{N}(0,2.1^2))
&=\log\tfrac{2.1}{2}+\tfrac{4}{2\cdot4.41}-\tfrac12\approx0.002305,\\
D_{\mathrm{KL}}(\mathcal{N}(0,2.1^2)\,\Vert\,\mathcal{N}(0,2^2))
&=\log\tfrac{2}{2.1}+\tfrac{4.41}{2\cdot4}-\tfrac12\approx0.002460.
\end{aligned}
$$

## KL로 잰 최급강하, 자연경사

손실의 일차 근사를 줄이되 분포가 KL로 $\varepsilon$보다 멀리 가지 않도록 제한한다. $\varepsilon$이 작다고 보고 제약을 식 (3)의 이차항으로 바꾼다. $\mathbf{F}$는 양의 정부호, $\mathbf{g}\ne\mathbf{0}$으로 가정한다.

$$
\min_{\boldsymbol{\delta}}\ \mathbf{g}^\top\boldsymbol{\delta}
\quad\text{단,}\quad
\tfrac12\boldsymbol{\delta}^\top\mathbf{F}\boldsymbol{\delta}\le\varepsilon
$$

$\mathbf{F}^{-1/2}\mathbf{F}^{1/2}=\mathbf{I}$를 끼워 넣고 코시-슈바르츠 부등식을 쓴다.

$$
\begin{aligned}
\mathbf{g}^\top\boldsymbol{\delta}
&=(\mathbf{F}^{-1/2}\mathbf{g})^\top(\mathbf{F}^{1/2}\boldsymbol{\delta})\\
&\ge-\lVert\mathbf{F}^{-1/2}\mathbf{g}\rVert\,
\lVert\mathbf{F}^{1/2}\boldsymbol{\delta}\rVert
&&\text{(코시-슈바르츠)}\\
&\ge-\sqrt{\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}}\,\sqrt{2\varepsilon}.
&&\text{(제약)}
\end{aligned}
$$

등호는 $\mathbf{F}^{1/2}\boldsymbol{\delta}$가 $-\mathbf{F}^{-1/2}\mathbf{g}$와 같은 방향이고 제약의 경계에 있을 때 성립한다. 양변에 $\mathbf{F}^{-1/2}$을 곱하면 해가 나온다.

$$
\boldsymbol{\delta}^\star
=-\sqrt{\frac{2\varepsilon}{\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}}}\;
\mathbf{F}^{-1}\mathbf{g}
\tag{4}
$$

방향 $\mathbf{F}^{-1}\mathbf{g}$가 **자연경사**다. 제약 대신 벌점을 써서 $\mathbf{g}^\top\boldsymbol{\delta}+\tfrac{1}{2\eta}\boldsymbol{\delta}^\top\mathbf{F}\boldsymbol{\delta}$를 최소화하면 뉴턴 스텝과 같은 계산으로 $\boldsymbol{\delta}=-\eta\mathbf{F}^{-1}\mathbf{g}$가 된다. 방향은 같고 걸음의 크기를 정하는 방식이 다르다. Amari는 이 방향을 피셔 계량을 가진 공간의 최급강하 방향으로 제시했다. 계량이 있는 공간의 거리와 직선은 [측지선과 지수사상, 리만 계량](/posts/math-riemannian/)에서 다룬다.

$\mathbf{F}$는 $\mathbf{a}^\top\mathbf{F}\mathbf{a}=\mathbb{E}[(\mathbf{a}^\top\nabla\log p_{\boldsymbol{\theta}})^2]\ge0$이라 양의 준정부호까지만 보장된다. 예를 들어 소프트맥스 확률 $\mathbf{p}$를 로짓으로 매개화하면 $\mathbf{F}=\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$이고, 모든 로짓에 같은 수를 더하는 방향에서 0이다. 이때는 $\gamma>0$을 더한 $(\mathbf{F}+\gamma\mathbf{I})^{-1}\mathbf{g}$를 쓸 수 있다. 벌점에 $\tfrac{\gamma}{2\eta}\lVert\boldsymbol{\delta}\rVert^2$을 더한 것과 같다.

### 좌표를 바꿔도 같은 방향이 나온다

$\boldsymbol{\theta}=\boldsymbol{\theta}(\boldsymbol{\xi})$가 미분 가능하고 야코비안 $\mathbf{J}=\partial\boldsymbol{\theta}/\partial\boldsymbol{\xi}$가 가역이라고 하자. 연쇄법칙에서 $\nabla_{\boldsymbol{\xi}}=\mathbf{J}^\top\nabla_{\boldsymbol{\theta}}$이므로 기울기와 피셔 행렬은 다음처럼 바뀐다.

$$
\mathbf{g}_{\boldsymbol{\xi}}=\mathbf{J}^\top\mathbf{g}_{\boldsymbol{\theta}},
\qquad
\mathbf{F}_{\boldsymbol{\xi}}
=\mathbb{E}[\mathbf{J}^\top\nabla_{\boldsymbol{\theta}}\log p\,
(\mathbf{J}^\top\nabla_{\boldsymbol{\theta}}\log p)^\top]
=\mathbf{J}^\top\mathbf{F}_{\boldsymbol{\theta}}\mathbf{J}
$$

$\boldsymbol{\xi}$에서 계산한 자연경사 스텝을 $\boldsymbol{\theta}$의 변화로 옮긴다. 일차까지 $\Delta\boldsymbol{\theta}=\mathbf{J}\Delta\boldsymbol{\xi}$다.

$$
\begin{aligned}
\mathbf{J}\Delta\boldsymbol{\xi}
&=-\eta\,\mathbf{J}
(\mathbf{J}^\top\mathbf{F}_{\boldsymbol{\theta}}\mathbf{J})^{-1}
\mathbf{J}^\top\mathbf{g}_{\boldsymbol{\theta}}\\
&=-\eta\,\mathbf{J}\mathbf{J}^{-1}\mathbf{F}_{\boldsymbol{\theta}}^{-1}
\mathbf{J}^{-\top}\mathbf{J}^\top\mathbf{g}_{\boldsymbol{\theta}}
&&\text{(곱의 역행렬)}\\
&=-\eta\,\mathbf{F}_{\boldsymbol{\theta}}^{-1}\mathbf{g}_{\boldsymbol{\theta}}.
\end{aligned}
$$

보통 기울기로 같은 일을 하면 $-\eta\mathbf{J}\mathbf{J}^\top\mathbf{g}_{\boldsymbol{\theta}}$가 되어 좌표에 따라 달라진다. 뉴턴법은 그 중간이다. 곱의 미분법을 쓰면 $\mathbf{H}_{\boldsymbol{\xi}}=\mathbf{J}^\top\mathbf{H}_{\boldsymbol{\theta}}\mathbf{J}+\sum_k(\mathbf{g}_{\boldsymbol{\theta}})_k\nabla_{\boldsymbol{\xi}}^2\theta_k$이고, 둘째 항은 좌표변환이 아핀이면 사라진다. 뉴턴 스텝은 아핀 변환에서는 불변이지만 일반적인 비선형 변환에서는 그렇지 않다.

가우시안에서 확인한다. $(m,s)=(0,2)$, 손실은 $\mathcal{L}=m+s$로 두어 $\mathbf{g}_{\boldsymbol{\theta}}=(1,1)^\top$이다. 다른 좌표는 $\boldsymbol{\xi}=(m,\log s)$이고 $\mathbf{J}=\operatorname{diag}(1,s)=\operatorname{diag}(1,2)$다.

| 양 | $(m,s)$ 좌표 | $(m,\log s)$ 좌표 |
|---|---|---|
| 기울기 | $(1,\,1)$ | $(1,\,2)$ |
| 피셔 대각 | $(1/4,\,1/2)$ | $(1/4,\,2)$ |
| 자연경사 | $(4,\,2)$ | $(4,\,1)$ |
| 자연경사를 $(m,s)$로 옮김 | $(4,\,2)$ | $(4,\,2)$ |
| 보통 기울기를 $(m,s)$로 옮김 | $(1,\,1)$ | $(1,\,4)$ |

이 불변성은 걸음이 무한히 작을 때의 성질이다. $\eta=0.1$로 한 번 갱신하면 첫 좌표에서는 $s=2-0.2=1.8$이고, 둘째 좌표에서는 $s=2e^{-0.1}\approx1.8097$이다. 차이는 $\eta^2$에 비례한다.

## 제약 노름이 갱신의 모양을 정한다

가중치 행렬 $\mathbf{W}\in\mathbb{R}^{m\times n}$의 기울기를 $\mathbf{G}=\nabla_{\mathbf{W}}\mathcal{L}\ne\mathbf{0}$이라 하고, 내적을 $\langle\mathbf{G},\mathbf{D}\rangle=\operatorname{tr}(\mathbf{G}^\top\mathbf{D})=\sum_{ij}G_{ij}D_{ij}$로 둔다. 일차 근사의 감소량을 최대화하는 문제는 다음과 같다.

$$
\min_{\lVert\mathbf{D}\rVert\le\eta}\langle\mathbf{G},\mathbf{D}\rangle
=-\eta\,\lVert\mathbf{G}\rVert_{\mathrm{dual}},
\qquad
\lVert\mathbf{G}\rVert_{\mathrm{dual}}
=\max_{\lVert\mathbf{T}\rVert\le1}\langle\mathbf{G},\mathbf{T}\rangle
\tag{5}
$$

우변의 $\lVert\cdot\rVert_{\mathrm{dual}}$이 **쌍대 노름**이다. 어떤 노름을 고르는지에 따라 최적의 $\mathbf{D}$가 달라진다.

**Frobenius 노름.** 코시-슈바르츠에서 $\langle\mathbf{G},\mathbf{D}\rangle\ge-\lVert\mathbf{G}\rVert_F\lVert\mathbf{D}\rVert_F\ge-\eta\lVert\mathbf{G}\rVert_F$이고, 등호는 $\mathbf{D}=-\eta\mathbf{G}/\lVert\mathbf{G}\rVert_F$에서 성립한다. 정규화한 경사하강법이다.

**성분별 최댓값.** 모든 $\lvert D_{ij}\rvert\le\eta$라는 제약은 성분마다 따로 걸린다. $G_{ij}D_{ij}\ge-\eta\lvert G_{ij}\rvert$를 더하면 하한은 $-\eta\sum_{ij}\lvert G_{ij}\rvert$이고, $\mathbf{D}=-\eta\operatorname{sign}(\mathbf{G})$가 이 값을 얻는다. $G_{ij}=0$인 성분은 제약 안의 아무 값이어도 된다. 편향 보정을 한 Adam의 첫 스텝은 $-\eta g/(\lvert g\rvert+\epsilon)$이므로, 기울기 성분이 $\epsilon$보다 충분히 크면 부호 갱신과 거의 같다.

**스펙트럼 노름.** 계수가 $r$인 $\mathbf{G}$의 [특잇값 분해](/posts/math-svd-low-rank/)를 $\mathbf{G}=\sum_{i=1}^r\sigma_i\mathbf{u}_i\mathbf{v}_i^\top=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$로 쓴다. $\boldsymbol{\Sigma}$에는 양의 특잇값만 담는다.

$$
\begin{aligned}
\langle\mathbf{G},\mathbf{D}\rangle
&=\sum_{i=1}^r\sigma_i\operatorname{tr}(\mathbf{v}_i\mathbf{u}_i^\top\mathbf{D})
=\sum_{i=1}^r\sigma_i\,\mathbf{u}_i^\top\mathbf{D}\mathbf{v}_i
&&\text{(대각합 순환)}\\
&\ge-\sum_{i=1}^r\sigma_i\lVert\mathbf{D}\rVert_2
&&\text{(단위벡터)}\\
&\ge-\eta\sum_{i=1}^r\sigma_i.
&&\text{(제약)}
\end{aligned}
$$

둘째 줄은 $\lvert\mathbf{u}^\top\mathbf{D}\mathbf{v}\rvert\le\lVert\mathbf{u}\rVert\,\lVert\mathbf{D}\mathbf{v}\rVert\le\lVert\mathbf{D}\rVert_2$를 썼다. $\mathbf{D}=-\eta\mathbf{U}\mathbf{V}^\top$이면 $\mathbf{u}_i^\top\mathbf{D}\mathbf{v}_i=-\eta$이고 $\lVert\mathbf{D}\rVert_2=\eta$이므로 모든 부등식이 등호가 된다. 이것이 Muon의 직교화다. 쌍대 노름은 특잇값의 합, 곧 핵 노름 $\lVert\mathbf{G}\rVert_{\ast}$이다.

등호가 성립하려면 모든 $i\le r$에서 $\mathbf{D}\mathbf{v}_i=-\eta\mathbf{u}_i$이고 $\mathbf{D}^\top\mathbf{u}_i=-\eta\mathbf{v}_i$여야 한다. $r=\min(m,n)$이면 $\mathbf{v}_i$나 $\mathbf{u}_i$ 중 한쪽이 전체 공간의 기저이므로 해가 하나다. 계수가 모자라면 나머지 방향에서 값을 고를 자유가 남는다.

| 걸음을 재는 노름 | 단위 크기의 $-\mathbf{D}$ | 쌍대 노름 | 방법 |
|---|---|---|---|
| Frobenius | $\mathbf{G}/\lVert\mathbf{G}\rVert_F$ | $\lVert\mathbf{G}\rVert_F$ | 정규화한 SGD |
| 성분별 최댓값 | $\operatorname{sign}(\mathbf{G})$ | $\sum_{ij}\lvert G_{ij}\rvert$ | 부호 갱신 |
| 스펙트럼 | $\mathbf{U}\mathbf{V}^\top$ | $\sum_i\sigma_i$ | Muon |
| $\sqrt{\boldsymbol{\delta}^\top\mathbf{F}\boldsymbol{\delta}}$ | $\mathbf{F}^{-1}\mathbf{g}/\sqrt{\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}}$ | $\sqrt{\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}}$ | 자연경사 |

제약을 벌점으로 바꾸면 크기까지 정해진다. 단위 노름의 최적 방향을 $\mathbf{T}$라 하고 $\mathbf{D}=-c\mathbf{T}$를 $\langle\mathbf{G},\mathbf{D}\rangle+\tfrac{1}{2\eta}\lVert\mathbf{D}\rVert^2$에 넣으면 $-c\lVert\mathbf{G}\rVert_{\mathrm{dual}}+c^2/(2\eta)$이고, 최소는 $c=\eta\lVert\mathbf{G}\rVert_{\mathrm{dual}}$이다. Frobenius 노름에서는 $\mathbf{D}=-\eta\mathbf{G}$라는 보통의 경사하강법이 된다. 부호 갱신과 Muon은 이 쌍대 노름 인수를 곱하지 않은 제약형이므로 기울기의 크기를 버린다.

Bernstein과 Newhouse는 여러 옵티마이저를 이런 노름별 최급강하로 정리했고, 그중 하나가 Shampoo다. Shampoo는 $\mathbf{G}\mathbf{G}^\top$와 $\mathbf{G}^\top\mathbf{G}$를 누적한 행렬의 $-1/4$제곱을 기울기 양쪽에 곱한다. 누적과 안정화 항을 없애고 $\mathbf{G}$가 가역이라고 두면 Muon과 같은 방향이 된다.

$$
\begin{aligned}
(\mathbf{G}\mathbf{G}^\top)^{-1/4}\,\mathbf{G}\,
(\mathbf{G}^\top\mathbf{G})^{-1/4}
&=\mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^\top\,
\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\,
\mathbf{V}\boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top\\
&=\mathbf{U}\mathbf{V}^\top
\end{aligned}
$$

식 (5)는 일차 근사에서 어떤 방향이 최적인지만 말한다. 어느 노름이 실제 학습에 더 나은지는 정해 주지 않는다.

## 극분해와 Newton-Schulz 반복

$\mathbf{A}\in\mathbb{R}^{m\times n}$이 $m\ge n$이고 계수가 $n$이라고 하자. $\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$에서 $\mathbf{V}$는 $n\times n$ 직교행렬이므로 가운데에 $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$를 넣을 수 있다.

$$
\mathbf{A}
=\underbrace{\mathbf{U}\mathbf{V}^\top}_{\mathbf{O}}\,
\underbrace{\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top}_{\mathbf{S}},
\qquad
\mathbf{O}^\top\mathbf{O}=\mathbf{I},\quad
\mathbf{S}=(\mathbf{A}^\top\mathbf{A})^{1/2}
$$

이것이 **극분해**이고 $\operatorname{polar}(\mathbf{A})=\mathbf{O}$다. $\mathbf{S}$가 양의 정부호이므로 $\mathbf{O}=\mathbf{A}\mathbf{S}^{-1}$로 유일하게 정해진다. $m<n$이면 전치에 적용한다.

$\mathbf{O}$는 열이 정규직교인 행렬 중 $\mathbf{A}$에 가장 가깝다. $\mathbf{Z}^\top\mathbf{Z}=\mathbf{I}$이면 $\lVert\mathbf{A}-\mathbf{Z}\rVert_F^2=\lVert\mathbf{A}\rVert_F^2+n-2\langle\mathbf{A},\mathbf{Z}\rangle$이다. $\lVert\mathbf{Z}\rVert_2=1$이므로 앞 절의 부등식에서 $\langle\mathbf{A},\mathbf{Z}\rangle\le\sum_i\sigma_i$이고, 등호는 $\mathbf{Z}=\mathbf{U}\mathbf{V}^\top$에서 성립한다.

### 나눗셈 없는 뉴턴 반복

특잇값을 1로 보내는 스칼라 반복부터 만든다. 양수 $y$에 대해 $h(y)=y^{-2}-1$의 근은 $y=1$이다. $h'(y)=-2y^{-3}$을 뉴턴 반복에 넣는다.

$$
y-\frac{h(y)}{h'(y)}
=y+\frac{y^{-2}-1}{2y^{-3}}
=y+\tfrac12(y-y^3)
=\tfrac12y(3-y^2)=:f(y)
$$

나눗셈이 사라지고 홀수 다항식이 남는다. 행렬 형태는 다음과 같다.

$$
\mathbf{X}_{k+1}
=\tfrac12\mathbf{X}_k(3\mathbf{I}-\mathbf{X}_k^\top\mathbf{X}_k),
\qquad
\mathbf{X}_0=\mathbf{A}/\lVert\mathbf{A}\rVert_F
\tag{6}
$$

$\mathbf{X}_k=\mathbf{U}\boldsymbol{\Sigma}_k\mathbf{V}^\top$를 넣으면 $\mathbf{X}_k^\top\mathbf{X}_k=\mathbf{V}\boldsymbol{\Sigma}_k^2\mathbf{V}^\top$이므로 $\mathbf{X}_{k+1}=\mathbf{U}\,\tfrac12(3\boldsymbol{\Sigma}_k-\boldsymbol{\Sigma}_k^3)\,\mathbf{V}^\top$이다. 특이벡터는 그대로이고 각 특잇값에 $f$가 적용된다. 수렴은 스칼라 $f$만 보면 된다.

$$
f(y)-y=\tfrac12y(1-y^2),\qquad
1-f(y)=\tfrac12(1-y)^2(2+y)
$$

$0<y<1$이면 첫 식에서 값이 커지고 둘째 식에서 1을 넘지 않는다. 증가하면서 위로 유계인 수열은 수렴하며, 극한은 $f(y)=y$를 만족하는 양수인 1이다. $1<y<\sqrt3$이면 한 번 만에 $(0,1)$로 들어온다. $\lVert\mathbf{A}\rVert_2\le\lVert\mathbf{A}\rVert_F$이므로 식 (6)의 초기화는 모든 특잇값을 $(0,1]$에 넣는다.

둘째 식은 1 근처에서 오차가 제곱으로 줄어든다는 뜻이다. 반대로 $y$가 0에 가까우면 $f(y)\approx\tfrac32y$라서 한 번에 1.5배씩만 커진다. 작은 특잇값이 반복 횟수를 정한다. Muon의 실제 구현은 모멘텀으로 누적한 기울기에 이런 다항식 반복을 정해진 횟수만 적용하므로, 결과는 정확한 $\mathbf{U}\mathbf{V}^\top$가 아니라 근사다. 행렬곱만 쓰기 때문에 SVD보다 가속기에서 돌리기 쉽다.

### 2×2 행렬로 따라가기

$\mathbf{G}=\begin{pmatrix}3&0\\4&5\end{pmatrix}$로 계산한다. $\mathbf{G}^\top\mathbf{G}=\begin{pmatrix}25&20\\20&25\end{pmatrix}$의 고윳값은 45와 5이므로 $\sigma_1=3\sqrt5$, $\sigma_2=\sqrt5$다. 고유벡터 $\mathbf{v}_1=(1,1)^\top/\sqrt2$, $\mathbf{v}_2=(1,-1)^\top/\sqrt2$에서 $\mathbf{u}_i=\mathbf{G}\mathbf{v}_i/\sigma_i$를 구하면 $\mathbf{u}_1=(1,3)^\top/\sqrt{10}$, $\mathbf{u}_2=(3,-1)^\top/\sqrt{10}$이다.

$$
\mathbf{O}=\mathbf{u}_1\mathbf{v}_1^\top+\mathbf{u}_2\mathbf{v}_2^\top
=\frac{1}{\sqrt{20}}\begin{pmatrix}4&-2\\2&4\end{pmatrix}
\approx\begin{pmatrix}0.8944&-0.4472\\0.4472&0.8944\end{pmatrix}
$$

$\eta=1$에서 일차 감소량을 비교하면 다음과 같다.

- Frobenius 공: $\lVert\mathbf{G}\rVert_F=\sqrt{50}\approx7.0711$
- 성분별 최댓값 공: $3+4+5=12$
- 스펙트럼 공: $3(0.8944)+4(0.4472)+5(0.8944)\approx8.9443=4\sqrt5=\sigma_1+\sigma_2$

세 공은 모양과 부피가 다르므로 이 숫자의 크기로 방법의 우열을 가릴 수 없다. $G_{12}=0$인데도 Muon 갱신의 해당 성분은 0이 아니라는 점은 눈여겨볼 만하다. 직교화는 성분별 연산이 아니라 행렬 전체의 특이벡터에 작용한다.

식 (6)의 첫 반복은 $\mathbf{X}_0^\top\mathbf{X}_0=\mathbf{G}^\top\mathbf{G}/50=\begin{pmatrix}0.5&0.4\\0.4&0.5\end{pmatrix}$에서 시작한다.

$$
\mathbf{X}_1=\frac{1}{2\sqrt{50}}
\begin{pmatrix}3&0\\4&5\end{pmatrix}
\begin{pmatrix}2.5&-0.4\\-0.4&2.5\end{pmatrix}
\approx\begin{pmatrix}0.5303&-0.0849\\0.5657&0.7707\end{pmatrix}
$$

두 특잇값은 $3/\sqrt{10}$과 $1/\sqrt{10}$에서 출발해 다음처럼 움직인다.

| $k$ | 큰 특잇값 | 작은 특잇값 |
|---|---|---|
| 0 | 0.9487 | 0.3162 |
| 1 | 0.9961 | 0.4585 |
| 2 | 1.0000 | 0.6396 |
| 3 | 1.0000 | 0.8286 |
| 4 | 1.0000 | 0.9584 |
| 5 | 1.0000 | 0.9974 |
| 6 | 1.0000 | 1.0000 |

아래 코드는 지금까지의 식을 다른 방법으로 확인한다. 피셔 행렬은 스코어의 표본 평균과 KL 수치 적분의 유한차분으로 각각 구한다. 스펙트럼 공의 최적값은 2×2 직교행렬을 각도로 훑어 찾는다. 선형함수의 최댓값은 공의 극점에서 나오고, 정사각행렬의 스펙트럼 노름 공에서는 직교행렬이 극점이기 때문이다.

```python
import numpy as np
from scipy.integrate import quad

rng = np.random.default_rng(0)
m, s = 0.0, 2.0

# 피셔 행렬 1: 스코어 외적의 표본 평균
x = rng.normal(m, s, 400_000)
score = np.stack([(x - m) / s**2, -1 / s + (x - m) ** 2 / s**3])
F_mc = score @ score.T / x.size

# 피셔 행렬 2: KL 수치 적분의 유한차분 헤시안
def logpdf(x, m, s):
    return -0.5 * np.log(2 * np.pi) - np.log(s) - (x - m) ** 2 / (2 * s**2)

def kl(d):
    def f(x):
        lp = logpdf(x, m, s)
        return np.exp(lp) * (lp - logpdf(x, m + d[0], s + d[1]))
    return quad(f, m - 12 * s, m + 12 * s, epsabs=1e-12)[0]

h = 1e-2
E = h * np.eye(2)
F_fd = np.array([[(kl(a + b) - kl(a - b) - kl(b - a) + kl(-a - b)) / (4 * h * h)
                  for b in E] for a in E])

# 극분해: SVD와 Newton-Schulz
G = np.array([[3.0, 0.0], [4.0, 5.0]])
U, S, Vt = np.linalg.svd(G)
X = G / np.linalg.norm(G)
for _ in range(8):
    X = 0.5 * X @ (3 * np.eye(2) - X.T @ X)

# 스펙트럼 공의 최적값: 회전과 반사를 각도로 탐색
a = np.linspace(0, 2 * np.pi, 200_001)
c, sn = np.cos(a), np.sin(a)
rot = G[0, 0] * c - G[0, 1] * sn + G[1, 0] * sn + G[1, 1] * c
ref = G[0, 0] * c + G[0, 1] * sn + G[1, 0] * sn - G[1, 1] * c

def gd_norm(eta, H=np.diag([10.0, 1.0]), steps=300):
    e = np.ones(2)
    for _ in range(steps):
        e = e - eta * H @ e
    return np.linalg.norm(e)

print("피셔 대각 (스코어 표본):", np.round(np.diag(F_mc), 4))
print("피셔 대각 (KL 유한차분):", np.round(np.diag(F_fd), 4))
print("Newton-Schulz와 SVD의 최대 차이:", f"{np.abs(X - U @ Vt).max():.1e}")
print("핵 노름, 각도 탐색 최댓값:", round(S.sum(), 6), round(max(rot.max(), ref.max()), 6))
print("GD 오차, 0.99*2/L과 1.01*2/L:", f"{gd_norm(0.198):.2e}", f"{gd_norm(0.202):.2e}")
```

```text
피셔 대각 (스코어 표본): [0.2507 0.5025]
피셔 대각 (KL 유한차분): [0.25   0.5001]
Newton-Schulz와 SVD의 최대 차이: 3.3e-16
핵 노름, 각도 탐색 최댓값: 8.944272 8.944272
GD 오차, 0.99*2/L과 1.01*2/L: 2.33e-03 3.80e+02
```

두 피셔 추정은 표본 오차와 차분 오차 안에서 $(1/s^2,\,2/s^2)$와 일치한다. 각도 탐색의 최댓값은 핵 노름과 같고, 학습률이 상한의 아래인지 위인지에 따라 경사하강법의 오차가 줄거나 커진다.

## 계산 결과가 달라지는 지점

**피셔의 기댓값은 모형 분포로 취한다.** 데이터 레이블을 그대로 넣은 외적 평균은 경험적 피셔라고 부르며 일반적으로 다른 행렬이다. Martens의 논문도 둘을 구분한다. 확률 $p=0.9$를 로짓으로 매개화한 베르누이 모형에서 스코어는 $y-p$다. 모형 분포로 평균하면 $0.9\cdot0.1^2+0.1\cdot0.9^2=0.09$이고, 관측 레이블 $y=1$만 넣으면 $0.1^2=0.01$이다. 손실 기울기 $-0.1$을 나눈 결과는 각각 약 $-1.11$과 $-10$으로 아홉 배 차이가 난다.

**헤시안과 피셔는 같은 행렬이 아니다.** 음의 로그가능도 손실의 헤시안은 데이터 분포에 대한 $-\nabla^2\log p_{\boldsymbol{\theta}}$의 평균이다. 피셔는 같은 양을 모형 분포로 평균한다. 두 분포가 같거나 $\nabla^2\log p_{\boldsymbol{\theta}}$가 관측값에 의존하지 않으면 일치한다. 부호도 확인해야 한다. $\mathbf{F}=-\mathbb{E}[\nabla^2\log p_{\boldsymbol{\theta}}]$에서 음수를 빠뜨리면 갱신이 손실을 키우는 쪽으로 향한다.

**모멘텀이 있으면 상한이 $2/\lambda_1$이 아니다.** $\boldsymbol{\theta}_{t+1}=\boldsymbol{\theta}_t-\eta\mathbf{g}_t+\beta(\boldsymbol{\theta}_t-\boldsymbol{\theta}_{t-1})$, $0\le\beta<1$을 이차 손실에 쓰면 고유방향별로 다음 점화식과 특성방정식이 나온다.

$$
z_{t+1}=(1+\beta-\eta\lambda)z_t-\beta z_{t-1},
\qquad
r^2-(1+\beta-\eta\lambda)r+\beta=0
$$

실계수 이차식 $r^2-ar+b$의 두 근이 모두 단위원 안에 있을 조건은 $\lvert b\rvert<1$, $\lvert a\rvert<1+b$다. 여기서는 $\lvert1+\beta-\eta\lambda\rvert<1+\beta$, 곧 $0<\eta\lambda<2(1+\beta)$가 된다. $\beta=0$이면 식 (2)로 돌아간다.

**Newton-Schulz는 시작 크기를 맞춰야 한다.** 특잇값이 2인 채로 시작하면 $f(2)=\tfrac12\cdot2\cdot(3-4)=-1$이고, $-1$도 $f$의 고정점이라 부호가 뒤집힌 방향에 머문다. $\sqrt5$보다 크면 절댓값이 계속 커져 발산한다. 0인 특잇값은 몇 번을 반복해도 0이다.

**$\mathbf{V}$와 $\mathbf{V}^\top$를 혼동하기 쉽다.** `numpy.linalg.svd`의 세 번째 반환값은 이미 $\mathbf{V}^\top$다. 극인자는 `U @ Vt`이며 한 번 더 전치하면 다른 직교행렬이 된다. 노름은 1로 같기 때문에 크기만 보아서는 오류가 드러나지 않는다.

**제약형 갱신은 최소점 근처에서 작아지지 않는다.** 경사하강법의 걸음은 기울기에 비례해 줄지만, 부호 갱신과 Muon의 걸음은 학습률이 정한다. 학습률을 고정하면 최소점 주위를 $\eta$ 규모로 오가므로, 수렴시키려면 학습률을 줄여야 한다.

## 리뷰 속의 같은 식

- [Pretraining Data Scale Reverses the Muon–AdamW Fine-Tuning Gap](/posts/pretraining-data-scale-reverses-the-muon-adamw-f/): Muon을 정확한 극인자 $\operatorname{polar}(\nabla\mathcal{L})$로 정의하고, 한 스텝 뒤의 평균 마진이 GD에서는 Frobenius 노름의 제곱, Muon에서는 핵 노름으로 정해진다는 것을 $\langle\mathbf{O},\mathbf{G}\rangle=\operatorname{tr}\boldsymbol{\Sigma}$에서 얻는다.
- [Why Warmup the Learning Rate? Underlying Mechanisms and Improvements](/posts/why-warmup-the-learning-rate-underlying-mechanis/): 식 (2)의 전처리 갱신을 $\boldsymbol{\phi}=\mathbf{P}^{1/2}\boldsymbol{\theta}$로 바꿔 $\lambda_{\max}(\mathbf{P}^{-1}\nabla^2\mathcal{L})$을 추적하며, 학습 후반의 임계 기준 $(2+2\beta_1)/(\eta_t(1-\beta_1))$은 $\beta_1=0$에서 $2/\eta_t$가 된다.
- [Categorical Flow Matching on Statistical Manifolds](/posts/categorical-flow-matching-on-statistical-manifol/): 식 (10)에서 KL 발산을 목표 분포 주변에서 전개해 이차항의 헤시안이 피셔 행렬임을 보이고, 이를 자연경사 방향 $-\mathbf{G}^{-1}\nabla\mathcal{L}$과 연결한다.
- [A Statistical Manifold Framework for Point Cloud Data](/posts/statistical-manifold-framework-for-point-cloud-d/): 식 (7)과 (8)에서 점군의 좌표를 밀도의 매개변수로 보고 피셔 정보로 두 변형의 내적을 정의한다. 이 리뷰의 $H$는 헤시안이 아니라 피셔 계량이다.
- [Sliced Score Matching: A Scalable Approach to Density and Score Estimation](/posts/sliced-score-matching/): 식 (24)에서 일차 조건을 참값 주변에서 전개한 뒤 헤시안의 역행렬로 매개변수 오차를 푼다. 뉴턴 스텝의 $-\mathbf{H}^{-1}\mathbf{g}$와 같은 구조가 점근 분산에 나타난다.

## 참고문헌

- James Martens, *New insights and perspectives on the natural gradient method*, arXiv 2014. <https://arxiv.org/abs/1412.1193>
- Shun-ichi Amari, *Natural Gradient Works Efficiently in Learning*, Neural Computation 1998. <https://doi.org/10.1162/089976698300017746>
- Jeremy Bernstein, Laker Newhouse, *Old Optimizer, New Norm: An Anthology*, arXiv 2024. <https://arxiv.org/abs/2409.20325>
- Vineet Gupta, Tomer Koren, Yoram Singer, *Shampoo: Preconditioned Stochastic Tensor Optimization*, arXiv 2018. <https://arxiv.org/abs/1802.09568>
