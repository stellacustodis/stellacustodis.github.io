---
title: "보상 모델과 RLHF: 선호에서 보상을 배우기"
date: 2026-12-28 06:10:00 +0900
categories:
  - AI
  - Math
tags: [math, rlhf, reward-model, bradley-terry, dpo, reinforcement-learning]
description: "쌍별 선호로 보상을 배우는 Bradley-Terry 모델에서 출발해 KL 정규화 최적 정책, 과최적화, best-of-n의 KL, DPO·IPO·KTO 손실까지 단계별로 유도한다"
permalink: /posts/math-rl-reward-model/
math: true
---

InstructGPT의 라벨러는 응답에 점수를 매기지 않는다. 같은 프롬프트에서 나온 응답 4~9개를 좋은 순서로 늘어놓을 뿐이다. 그런데 보상 모델은 응답마다 스칼라 하나를 내놓고, 그 값이 PPO의 보상이 된다. 순서와 스칼라를 잇는 것은 다음 손실이다. $y_w$는 선호된 응답, $y_l$은 그렇지 않은 응답이다.

$$
-\frac{1}{\binom{K}{2}}\,
\mathbb{E}\left[\log\sigma\bigl(
r_{\boldsymbol{\theta}}(x,y_w)-r_{\boldsymbol{\theta}}(x,y_l)
\bigr)\right]
$$

아래에서는 이 손실이 보상의 무엇을 정하고 무엇을 정하지 못하는지, 해가 언제 존재하는지, 그렇게 얻은 보상을 최적화하면 정책이 어디로 가는지를 차례로 유도한다. $\sigma(z)=1/(1+e^{-z})$는 로지스틱 함수이고, 표준편차는 $s$로 쓴다. 따로 밝히지 않으면 프롬프트 $x$의 응답 집합은 유한하고 보상도 유한하다고 가정한다.

## 보상 차이로 쓰는 선호 확률

Bradley-Terry 모델은 비교 대상마다 양수인 세기 $w_i>0$를 두고, $i$가 $j$를 이길 확률을 $w_i/(w_i+w_j)$로 놓는다. $r_i=\log w_i$로 바꾸면 보상의 차이만 남는다.

$$
\begin{aligned}
P(y_i\succ y_j\mid x)
&=\frac{e^{r_i}}{e^{r_i}+e^{r_j}} && w_i=e^{r_i}\\
&=\frac{1}{1+e^{-(r_i-r_j)}} && \text{분자로 나눔}\\
&=\sigma(r_i-r_j)
\end{aligned}
\tag{1}
$$

이 모델은 동점이 없고, 보상이 주어지면 각 비교가 서로 독립이라고 가정한다. 식 (1)에서 승산(odds)은 $e^{r_i-r_j}$다. 따라서 세 응답을 한 바퀴 도는 승산의 곱은 $e^{(r_1-r_2)+(r_2-r_3)+(r_3-r_1)}=1$이다. 1이 2를, 2가 3을, 3이 1을 각각 확률 $2/3$로 이기는 선호는 승산의 곱이 $2^3=8$이므로 어떤 보상으로도 나타낼 수 없다.

### 비교 하나의 우도와 기울기

$\Delta=r_i-r_j$로 두고, $i$가 선호된 정도를 라벨 $\mu\in[0,1]$로 적는다. 한쪽을 고른 비교는 $\mu\in\{0,1\}$이고, 여러 번 비교한 승률이나 소프트 라벨은 그 사이 값이다. 음의 로그우도는 교차 엔트로피다.

$$
\ell(\Delta)=-\mu\log\sigma(\Delta)-(1-\mu)\log\sigma(-\Delta)
$$

먼저 $\sigma$를 미분한다.

$$
\begin{aligned}
\sigma'(\Delta)
&=\frac{e^{-\Delta}}{(1+e^{-\Delta})^2} && \text{몫의 미분}\\
&=\frac{1}{1+e^{-\Delta}}\cdot\frac{e^{-\Delta}}{1+e^{-\Delta}}
 && \text{두 인수로 분리}\\
&=\sigma(\Delta)\,\sigma(-\Delta)
\end{aligned}
$$

$\sigma>0$이므로 로그를 미분할 수 있고, $(\log\sigma(\Delta))'=\sigma(-\Delta)$, $(\log\sigma(-\Delta))'=-\sigma(\Delta)$다. 이를 손실에 넣는다.

$$
\begin{aligned}
\ell'(\Delta)
&=-\mu\,\sigma(-\Delta)+(1-\mu)\,\sigma(\Delta) && \text{위 두 미분}\\
&=-\mu+\mu\,\sigma(\Delta)+(1-\mu)\,\sigma(\Delta)
 && \sigma(-\Delta)=1-\sigma(\Delta)\\
&=\sigma(\Delta)-\mu
\end{aligned}
\tag{2}
$$

한 번 더 미분하면 $\ell''(\Delta)=\sigma(\Delta)\sigma(-\Delta)>0$이므로 $\ell$은 $\Delta$에 대해 엄격히 볼록하다. 양 끝에서 곡률이 0으로 줄어들기 때문에 강볼록은 아니다. $0<\mu<1$이면 최솟값은 $\sigma(\Delta)=\mu$, 곧 $\Delta^\ast=\log\frac{\mu}{1-\mu}$에 있다. $\mu$가 0이나 1이면 식 (2)를 0으로 만드는 유한한 $\Delta$가 없다. 이 사실이 뒤에서 발산의 원인이 된다.

식 (1)은 선택지가 둘인 소프트맥스이고, 식 (2)는 [소프트맥스와 온도, 교차 엔트로피의 기울기](/posts/math-softmax-temperature/)에서 얻은 "예측 확률 빼기 라벨"의 두 항짜리 경우다.

### 프롬프트마다 하나씩 남는 상수

$\sigma$는 순증가 함수라서 선호 확률을 정확히 알면 비교한 쌍의 $r_i-r_j$가 하나로 정해진다. 그 이상은 정해지지 않는다. 응답을 꼭짓점으로, 비교한 쌍을 변으로 하는 그래프를 생각하자. 두 보상 $r$과 $r'$가 모든 변에서 같은 선호 확률을 주면 다음이 성립한다.

$$
r'_i-r'_j=r_i-r_j
\quad\Longleftrightarrow\quad
r'_i-r_i=r'_j-r_j
$$

즉 $c_i=r'_i-r_i$는 변으로 이어진 두 꼭짓점에서 같다. 그래프가 연결되어 있으면 경로를 따라가며 모든 $c_i$가 같아지고, 두 보상은 상수 하나만큼 다르다. 연결되어 있지 않으면 연결 성분마다 상수가 따로 남는다.

RLHF의 비교는 같은 프롬프트의 응답끼리 이루어진다. 서로 다른 프롬프트는 서로 다른 연결 성분에 속하므로, 선호 데이터는 $r(x,y)$와 $r(x,y)+c(x)$를 구별하지 못한다. 매개변수를 공유하는 신경망은 그중 하나를 출력하지만, 그 선택은 함수족과 초기화에서 온 것이다.

배율은 다르다. 보상을 $a>0$배 하면 확률이 $\sigma(a\Delta)$로 바뀌므로 상수와 달리 데이터가 배율을 정한다. 식 (1)이 로지스틱 함수의 기울기를 1로 고정해 둔 결과다.

## 선형 보상의 볼록성과 발산하는 최대우도 해

보상이 특징의 선형 함수 $r_{\boldsymbol{\theta}}(x,y)=\boldsymbol{\theta}^\top\boldsymbol{\phi}(x,y)$라고 하자. $n$번째 비교의 특징 차이를 $\mathbf{z}_n=\boldsymbol{\phi}(x_n,y_{w,n})-\boldsymbol{\phi}(x_n,y_{l,n})$으로 두면 손실은 다음과 같다.

$$
L(\boldsymbol{\theta})
=\frac1N\sum_{n=1}^{N}-\log\sigma(\boldsymbol{\theta}^\top\mathbf{z}_n)
$$

프롬프트에만 의존하는 특징은 $\mathbf{z}_n$에서 상쇄된다. 앞 절의 $c(x)$가 학습되지 않는다는 말과 같다. $\mu=1$인 식 (2)와 연쇄 법칙을 쓰면 기울기와 헤시안이 나온다.

$$
\begin{aligned}
\nabla L
&=-\frac1N\sum_{n}\sigma(-\boldsymbol{\theta}^\top\mathbf{z}_n)\,\mathbf{z}_n
 && \sigma-1=-\sigma(-\cdot)\\
\nabla^2 L
&=\frac1N\sum_{n}\sigma(\boldsymbol{\theta}^\top\mathbf{z}_n)\,
\sigma(-\boldsymbol{\theta}^\top\mathbf{z}_n)\,\mathbf{z}_n\mathbf{z}_n^\top
 && \sigma'\text{ 대입}
\end{aligned}
\tag{3}
$$

임의의 벡터 $\mathbf{u}$에 대해 이차형식을 계산한다.

$$
\mathbf{u}^\top\nabla^2L\,\mathbf{u}
=\frac1N\sum_n
\sigma(\boldsymbol{\theta}^\top\mathbf{z}_n)\,
\sigma(-\boldsymbol{\theta}^\top\mathbf{z}_n)\,
(\mathbf{u}^\top\mathbf{z}_n)^2\ \ge 0
$$

따라서 $L$은 볼록하다. $\mathbf{z}_1,\dots,\mathbf{z}_N$이 $\mathbb{R}^d$ 전체를 생성하면 $\mathbf{u}\ne\mathbf{0}$에서 적어도 한 항이 양수이므로 엄격히 볼록하고, 최솟값이 존재한다면 하나뿐이다.

이 결론은 보상이 $\boldsymbol{\theta}$에 선형일 때의 것이다. 신경망 보상에서는 응답별 보상을 모은 벡터 $\mathbf{r}$와 그 야코비안 $\mathbf{J}=\partial\mathbf{r}/\partial\boldsymbol{\theta}$에 대해 다음이 된다. 보상은 두 번 미분 가능하다고 둔다.

$$
\nabla^2_{\boldsymbol{\theta}}L
=\mathbf{J}^\top\bigl(\nabla^2_{\mathbf{r}}L\bigr)\mathbf{J}
+\sum_i\frac{\partial L}{\partial r_i}\,\nabla^2_{\boldsymbol{\theta}}r_i
$$

첫 항은 양의 준정부호지만 둘째 항은 부호가 정해지지 않는다. 손실은 보상값에 대해서는 볼록하고, 가중치에 대해서는 일반적으로 볼록하지 않다.

### 분리된 데이터에는 최솟값이 없다

모든 $n$에서 $\mathbf{u}^\top\mathbf{z}_n\ge0$이고 적어도 하나는 양수인 방향 $\mathbf{u}$가 있다고 하자. 모두 양수이면 **완전 분리**다. 어떤 유한한 $\boldsymbol{\theta}$에서도 식 (3)에서 다음을 얻는다.

$$
\mathbf{u}^\top\nabla L
=-\frac1N\sum_n
\underbrace{\sigma(-\boldsymbol{\theta}^\top\mathbf{z}_n)}_{>0}\,
\mathbf{u}^\top\mathbf{z}_n\ <\ 0
$$

미분 가능한 함수가 유한한 점에서 최소가 되려면 기울기가 $\mathbf{0}$이어야 하는데, 그런 점이 없다. 완전 분리라면 $\boldsymbol{\theta}=c\,\mathbf{u}$로 갈 때 $L=\frac1N\sum_n\log(1+e^{-c\,\mathbf{u}^\top\mathbf{z}_n})\to0$이다. 하한 0은 $c\to\infty$에서만 가까워지고 도달하지 못한다.

반대로 그런 방향이 없으면 최솟값이 존재한다. $\mathbf{z}_n$들이 생성하는 부분공간을 $S$라 하자. $S$ 안의 단위벡터 $\mathbf{u}$에서는 $\mathbf{u}^\top\mathbf{z}_n$이 모두 0일 수 없고, 가정에 따라 적어도 하나가 음수다. $\min_n\mathbf{u}^\top\mathbf{z}_n$은 $\mathbf{u}$의 연속함수이고 $S$의 단위구면은 콤팩트하므로, 이 값은 구면 전체에서 어떤 $-\delta<0$ 이하다. $\log(1+e^{s})\ge s$를 쓰면 $L(c\,\mathbf{u})\ge c\,\delta/N$이 되어 모든 방향에서 손실이 무한대로 커진다. 따라서 $S$ 안에 최소점이 있고, $S$에 수직인 성분은 손실을 바꾸지 않는다.

발산은 느리다. $\mathbf{z}=1$인 비교 하나를 연속시간 경사하강으로 학습하면 다음과 같다.

$$
\begin{aligned}
\frac{d\theta}{dt}&=\sigma(-\theta)=\frac{1}{1+e^{\theta}}
 && \text{식 (3)}\\
(1+e^{\theta})\,d\theta&=dt && \text{변수 분리}\\
\theta+e^{\theta}&=t+1 && \theta(0)=0\text{으로 적분}
\end{aligned}
$$

$t=1000$에서 $\theta\approx6.90$, $t=10^6$에서 $\theta\approx13.82$다. 로그 속도로 커지기 때문에 학습을 일찍 멈추면 발산이 눈에 띄지 않는다. 남는 보상의 크기는 데이터가 아니라 멈춘 시점이 정한다.

응답마다 보상을 자유롭게 둘 수 있는 모델에서 응답 두 개를 한 번만 비교했다면 그 자체로 완전 분리다. 흔한 대처의 효과는 서로 다르다.

- $\ell_2$ 벌점 $\frac{\lambda}{2}\lVert\boldsymbol{\theta}\rVert^2$($\lambda>0$)을 더하면 $L\ge0$이므로 목적함수가 무한대로 커지고 강볼록해져 유한한 해가 하나 생긴다.
- 라벨을 $0<\mu<1$로 두면 쌍마다 최적의 차이가 $\log\frac{\mu}{1-\mu}$로 유한하다. 라벨을 0.4~0.6으로 자르면 그 크기가 $\log1.5\approx0.405$를 넘지 않는다.
- 응답 오류를 섞은 확률 $(1-\epsilon)\sigma(\Delta)+\epsilon/2$는 잘못된 라벨 하나의 손실을 $-\log(\epsilon/2)$로 제한한다. 그러나 이 확률도 $\Delta$의 증가함수이므로 완전 분리된 데이터에서는 여전히 $\Delta$가 끝없이 커진다.

## K개 순위에서 나온 쌍은 독립이 아니다

순위 하나에서는 $\binom K2$개의 쌍이 나온다. 이 쌍들을 독립 표본처럼 더한 것이 처음에 본 손실이다. 이 처리가 무엇을 지키고 무엇을 잃는지 보려면 순위 전체의 확률 모델이 필요하다.

응답 $i$에 서로 독립인 도착 시각 $T_i$를 주자. $T_i$는 밀도 $w_ie^{-w_it}$인 지수분포를 따르고 $w_i=e^{r_i}$다. 먼저 도착한 응답을 높은 순위로 둔다. 두 응답만 보면 다음과 같다.

$$
\begin{aligned}
P(T_i<T_j)
&=\int_0^\infty w_ie^{-w_it}\,P(T_j>t)\,dt && T_i=t\text{로 조건화}\\
&=\int_0^\infty w_ie^{-(w_i+w_j)t}\,dt && P(T_j>t)=e^{-w_jt}\\
&=\frac{w_i}{w_i+w_j}
\end{aligned}
$$

모든 쌍이 Bradley-Terry 모델을 따른다. 같은 적분에서 $w_j$를 나머지 세기의 합으로 바꾸면, 집합 안에서 $i$가 가장 먼저 도착할 확률은 $w_i$를 집합 전체의 합으로 나눈 값이다. 지수분포에는 기억이 없으므로 1등이 도착한 뒤 남은 응답끼리 같은 경쟁을 다시 시작한다. 따라서 순위 $1\succ2\succ\cdots\succ K$의 확률은 다음 곱이고, 이를 Plackett-Luce 모델이라 한다.

$$
P(1\succ2\succ\cdots\succ K)
=\prod_{k=1}^{K-1}\frac{e^{r_k}}{\sum_{j=k}^{K}e^{r_j}}
$$

이 값은 쌍별 확률의 곱과 다르다. $K=3$이고 보상이 모두 같으면 순위 하나의 확률은 $1/6$인데 쌍별 곱은 $(1/2)^3=1/8$이다. 독립인 세 비교의 결과 8가지 가운데 2가지는 순환이어서 순위로 나타날 수 없기 때문이다. 쌍별 손실은 순위의 로그우도가 아니라 쌍의 주변우도를 더한 합성 우도다.

그래도 각 쌍의 주변확률은 맞다. $B_{ij}$를 $i\succ j$이면 1, 아니면 0인 변수로 두면 참인 보상에서 $\mathbb{E}[\sigma(r_i-r_j)-B_{ij}]=0$이다. 기울기의 기댓값이 0이므로 순위 수가 늘어날 때 추정의 중심은 어긋나지 않는다. 달라지는 것은 분산이다.

### 같은 순위에서 나온 쌍의 공분산

보상이 모두 같아 $K!$개 순위가 같은 확률로 나오는 경우를 계산한다. 이때 $\mathbb{E}[B_{ij}]=1/2$이고 $\operatorname{Var}(B_{ij})=1/4$다.

$$
\begin{aligned}
\operatorname{Cov}(B_{12},B_{13})
&=P(1\text{이 셋 중 첫째})-\tfrac14=\tfrac13-\tfrac14=\tfrac1{12}\\
\operatorname{Cov}(B_{12},B_{23})
&=P(1\succ2\succ3)-\tfrac14=\tfrac16-\tfrac14=-\tfrac1{12}
\end{aligned}
$$

상관계수로는 각각 $1/3$과 $-1/3$이다. 응답을 공유하지 않는 두 쌍은 상관이 0이다.

이 상관이 기울기에 미치는 영향은 승수 $W_i=\sum_{j\ne i}B_{ij}$로 드러난다. 쌍별 손실의 합을 $r_i$로 미분하면 식 (2)에서 $\sum_{j\ne i}(\sigma(r_i-r_j)-B_{ij})=\frac{K-1}{2}-W_i$가 된다. $W_i$는 $\{0,1,\dots,K-1\}$ 위의 균등분포를 따른다.

$$
\begin{aligned}
\operatorname{Var}(W_i)
&=\frac{(K-1)(2K-1)}{6}-\frac{(K-1)^2}{4} && \text{제곱합 공식}\\
&=\frac{(K-1)\{2(2K-1)-3(K-1)\}}{12} && \text{통분}\\
&=\frac{(K-1)(K+1)}{12}
\end{aligned}
$$

쌍이 독립이었다면 분산은 $(K-1)/4$다. 실제 분산은 그 $(K+1)/3$배다.

이 비율은 $r_i$ 하나에만 해당하지 않는다. $\mathbf{1}$을 모든 성분이 1인 벡터라 하자. 쌍별 손실 합의 헤시안은 $\mathbf{H}=\frac14(K\mathbf{I}-\mathbf{1}\mathbf{1}^\top)$이다. $\sum_iW_i$는 상수라서 $\mathbf{W}$의 공분산 행렬 $\mathbf{C}$는 각 행의 합이 0이다. 대칭성에 따라 비대각 성분이 모두 같으므로 그 값은 $-\frac{K+1}{12}$이고, 다음이 성립한다.

$$
\mathbf{C}=\frac{K+1}{12}\bigl(K\mathbf{I}-\mathbf{1}\mathbf{1}^\top\bigr)
=\frac{K+1}{3}\,\mathbf{H}
$$

순위 $M$개로 추정한 보상의 오차는 기울기를 1차 전개하면 $-\mathbf{H}^{+}$에 평균 기울기를 곱한 값이다. $\mathbf{H}^{+}$는 의사역행렬이고, 상수 이동 방향은 제외된다. 따라서 오차의 공분산은 $\frac1M\mathbf{H}^{+}\mathbf{C}\mathbf{H}^{+}=\frac{K+1}{3M}\mathbf{H}^{+}$로, 독립을 가정한 $\frac1M\mathbf{H}^{+}$보다 $(K+1)/3$배 크다. 보상이 비슷한 응답에서 $K=4$의 6쌍은 독립인 쌍 $6\cdot\frac35=3.6$개, $K=9$의 36쌍은 $36\cdot\frac3{10}=10.8$개만큼의 정보를 준다. 보상 차이가 크면 비율도 달라진다.

## KL 벌점 아래의 최적 정책과 log Z

보상 $r(x,y)$를 얻은 뒤에는 기준 정책 $\pi_{\mathrm{ref}}$에서 멀어지는 비용을 빼고 보상을 최대화한다. $x$를 고정하면 목적함수는 다음과 같다.

$$
J(\pi)=\mathbb{E}_{\pi}[r(x,y)]
-\beta\,D_{\mathrm{KL}}(\pi\,\Vert\,\pi_{\mathrm{ref}}),
\qquad \beta>0
$$

$\pi_{\mathrm{ref}}(y\mid x)=0$인 응답에 확률을 주면 KL이 무한대가 되므로 $\pi_{\mathrm{ref}}$의 지지집합 안에 있는 $\pi$만 본다. 후보 정책과 분배함수를 정의한다.

$$
\pi^\ast(y\mid x)=\frac{\pi_{\mathrm{ref}}(y\mid x)\,e^{r(x,y)/\beta}}{Z(x)},
\qquad
Z(x)=\mathbb{E}_{\pi_{\mathrm{ref}}}\bigl[e^{r(x,y)/\beta}\bigr]
\tag{4}
$$

연속인 응답이나 무한집합에서는 $Z(x)<\infty$가 조건으로 추가된다. 이제 $J$를 $\pi^\ast$로 다시 쓴다.

$$
\begin{aligned}
J(\pi)
&=\beta\,\mathbb{E}_{\pi}\bigl[r/\beta+\log\pi_{\mathrm{ref}}-\log\pi\bigr]
 && \text{KL의 정의}\\
&=\beta\,\mathbb{E}_{\pi}\bigl[\log(\pi_{\mathrm{ref}}\,e^{r/\beta})-\log\pi\bigr]
 && \text{로그로 묶음}\\
&=\beta\,\mathbb{E}_{\pi}\bigl[\log Z+\log\pi^\ast-\log\pi\bigr]
 && \text{식 (4)}\\
&=\beta\log Z(x)-\beta\,D_{\mathrm{KL}}(\pi\,\Vert\,\pi^\ast)
\end{aligned}
\tag{5}
$$

KL은 0 이상이고 두 분포가 같을 때만 0이다([엔트로피와 KL 발산, 옌센 부등식](/posts/math-kl-divergence/)). 따라서 최적 정책은 $\pi^\ast$ 하나이고 최적값은 $\beta\log Z(x)$다. 보상에 $c(x)$를 더하면 $Z$가 $e^{c(x)/\beta}$배가 되어 $\pi^\ast$에서는 약분되고 최적값만 $c(x)$만큼 오른다. 선호 데이터가 정하지 못한 상수는 최적 정책에 영향을 주지 않는다. 또 $\pi^\ast$는 $r/\beta$에만 의존하므로 보상을 $a$배 하는 것과 $\beta$를 $a$로 나누는 것은 같은 정책을 준다.

### 벌점을 줄일 때의 변화

$\kappa=1/\beta$로 두고 식 (4)의 정책을 $\pi_\kappa$, 분배함수를 $Z_\kappa$로 쓴다. 응답의 임의의 함수 $g(y)$에 대해 다음을 얻는다. 응답 집합이 유한하면 미분과 합을 바꿀 수 있고, 연속인 경우에는 관련 지수 적률이 유한해야 한다.

$$
\begin{aligned}
\frac{d}{d\kappa}\mathbb{E}_{\pi_\kappa}[g]
&=\frac{d}{d\kappa}\,
\frac{\mathbb{E}_{\pi_{\mathrm{ref}}}[g\,e^{\kappa r}]}{Z_\kappa}\\
&=\frac{\mathbb{E}_{\pi_{\mathrm{ref}}}[g\,r\,e^{\kappa r}]}{Z_\kappa}
-\frac{\mathbb{E}_{\pi_{\mathrm{ref}}}[g\,e^{\kappa r}]}{Z_\kappa}\,
\frac{Z_\kappa'}{Z_\kappa} && \text{몫의 미분}\\
&=\mathbb{E}_{\pi_\kappa}[g\,r]
-\mathbb{E}_{\pi_\kappa}[g]\,\mathbb{E}_{\pi_\kappa}[r]
 && Z_\kappa'/Z_\kappa=\mathbb{E}_{\pi_\kappa}[r]\\
&=\operatorname{Cov}_{\pi_\kappa}(g,r)
\end{aligned}
\tag{6}
$$

$g=r$이면 우변은 분산이므로, $\beta$를 낮출수록 최적화 대상인 보상의 기댓값은 줄지 않는다. KL은 $D_{\mathrm{KL}}(\pi_\kappa\Vert\pi_{\mathrm{ref}})=\kappa\,\mathbb{E}_{\pi_\kappa}[r]-\log Z_\kappa$이고, 이를 미분하면 $\kappa\operatorname{Var}_{\pi_\kappa}(r)\ge0$이라 함께 커진다. 이 단조성은 최적화한 그 보상에만 성립한다. 다른 $g$에서는 공분산이 음수가 될 수 있다.

### 세 응답으로 끝까지 계산하기

한 프롬프트의 응답 A, B, C를 비교해 A가 B를 4번 중 3번, B가 C를 3번 중 2번 이겼다고 하자. A와 C는 비교하지 않았다. $\Delta_{AB}$와 $\Delta_{BC}$는 따로 움직일 수 있으므로 식 (2)를 쌍마다 0으로 놓는다.

$$
\Delta_{AB}=\log\frac{3/4}{1/4}=\log3,
\qquad
\Delta_{BC}=\log\frac{2/3}{1/3}=\log2
$$

남는 상수를 $r_C=0$으로 고정하면 $r_B=\log2$, $r_A=\log6$이다. 비교한 적 없는 A와 C의 선호 확률도 $\sigma(\log6)=6/7\approx0.857$로 정해진다. 그래프가 B를 거쳐 연결되어 있기 때문이다. $\beta=1$이고 기준 정책이 $(0.2,0.3,0.5)$이면 다음 표가 나온다.

| 응답 | $r$ | $e^{r}$ | $\pi_{\mathrm{ref}}$ | $\pi_{\mathrm{ref}}e^{r}$ | $\pi^\ast$ |
|---|---:|---:|---:|---:|---:|
| A | 1.7918 | 6 | 0.2 | 1.2 | 0.5217 |
| B | 0.6931 | 2 | 0.3 | 0.6 | 0.2609 |
| C | 0 | 1 | 0.5 | 0.5 | 0.2174 |
| 합 | | | 1 | $Z=2.3$ | 1 |

$\pi^\ast$의 기대 보상은 $0.5217\cdot1.7918+0.2609\cdot0.6931=1.1157$이고, KL은 $0.2827$이다. 차이 $0.8329$는 $\log2.3$과 같다. 기준 정책을 그대로 쓰면 $J=0.5663$이고, A만 출력하면 $J=1.7918-\log5=0.1823$이다. 보상이 가장 높은 정책이 KL 벌점 아래에서는 기준 정책보다도 나쁘다.

## 대리 보상은 오르는데 진짜 보상이 꺾이는 지점

학습한 보상 $\hat r$은 진짜 보상 $r$의 대리일 뿐이다. 정책은 $\hat r$로 최적화하고 $r$로 평가한다. 식 (6)에서 최적화 대상을 $\hat r$, 관찰 대상을 $g=r$로 두면 다음이 된다.

$$
\frac{d}{d\kappa}\mathbb{E}_{\pi_\kappa}[r]
=\operatorname{Cov}_{\pi_\kappa}(r,\hat r)
$$

진짜 보상은 현재 정책의 표본에서 두 보상의 공분산이 양수인 동안 오르고, 음수가 되면 떨어진다. $\pi_{\mathrm{ref}}$에서 측정한 상관이 높아도 옮겨 간 정책에서의 상관은 다를 수 있다.

### 가우시안 기준 정책에서의 유도

응답을 실수 특징 $y$ 하나로 줄이고 $\pi_{\mathrm{ref}}=\mathcal{N}(0,1)$로 둔다. 진짜 보상은 어느 지점부터 줄어드는 이차함수다.

$$
r(y)=a\,y-\frac b2y^2,\qquad a>0,\ b>0
$$

대리 보상은 $\pi_{\mathrm{ref}}$의 표본에 맞춘 최소제곱 직선이라고 하자. $\mathbb{E}[y]=\mathbb{E}[y^3]=0$, $\mathbb{E}[y^2]=1$이므로 기울기는 $\operatorname{Cov}(y,r)/\operatorname{Var}(y)=a$, 절편은 $\mathbb{E}[r]=-b/2$다. 즉 $\hat r(y)=a\,y-b/2$이고, 기준 정책에서 두 보상의 평균은 같다. $\hat r$을 KL 벌점과 함께 최적화한 정책은 식 (4)에서 나온다.

$$
\begin{aligned}
\pi_\kappa(y)
&\propto\exp\Bigl(-\tfrac12y^2+\kappa a\,y\Bigr) && \text{상수 생략}\\
&=\exp\Bigl(-\tfrac12(y-\kappa a)^2+\tfrac12\kappa^2a^2\Bigr)
 && \text{완전제곱}
\end{aligned}
$$

따라서 $\pi_\kappa=\mathcal{N}(m,1)$이고 $m=\kappa a=a/\beta$다. KL은 다음과 같다.

$$
D=D_{\mathrm{KL}}(\pi_\kappa\,\Vert\,\pi_{\mathrm{ref}})
=\mathbb{E}_{\pi_\kappa}\Bigl[-\tfrac12(y-m)^2+\tfrac12y^2\Bigr]
=\mathbb{E}_{\pi_\kappa}\Bigl[my-\tfrac12m^2\Bigr]=\tfrac12m^2
$$

$\mathbb{E}_{\pi_\kappa}[y^2]=m^2+1$을 써서 기준 정책($m=0$)에서의 증가량을 구한다. $d=\sqrt D$이면 $m=\sqrt2\,d$다.

$$
\begin{aligned}
\text{대리 보상 증가}&=a\,m=\sqrt2\,a\,d\\
\text{진짜 보상 증가}&=a\,m-\tfrac b2m^2=\sqrt2\,a\,d-b\,d^2
\end{aligned}
\tag{7}
$$

두 값의 차이는 $b\,d^2=b\,D$로, KL에 정확히 비례한다. 진짜 보상은 $m=a/b$, 곧 $\beta=b$에서 최대 $\frac{a^2}{2b}$만큼 오르고, $m=2a/b$에서 원래 값으로 돌아온 뒤 그 아래로 내려간다. $a=1$, $b=1/2$이면 다음과 같다.

| $\beta$ | $m$ | KL | 대리 보상 증가 | 진짜 보상 증가 |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0.5 | 1 | 0.75 |
| 1/2 | 2 | 2 | 2 | 1 |
| 1/4 | 4 | 8 | 4 | 0 |
| 1/6 | 6 | 18 | 6 | −3 |

Gao 등은 초기 정책과의 KL의 제곱근을 $d$로 놓고, 진짜 보상 역할을 하는 gold 보상 모델의 점수를 best-of-n에서는 $d(c_1-c_2d)$, 강화학습에서는 $d(c_1-c_2\log d)$ 꼴로 맞췄다. 식 (7)은 앞의 꼴과 같다. 다만 이 예가 언어 모델의 곡선을 증명하는 것은 아니며, 이차항 하나로 같은 모양이 생긴다는 것을 보일 뿐이다.

### 독립인 잡음만으로는 꺾이지 않는다

비교를 위해 $\hat r=r+e$이고, $\pi_{\mathrm{ref}}$ 아래에서 $r\sim\mathcal{N}(\mu_r,s_r^2)$와 $e\sim\mathcal{N}(0,s_e^2)$이 독립이라고 하자. $e^{\kappa(r+e)}$를 곱하면 두 밀도가 따로 기울고, 위와 같은 완전제곱으로 평균만 이동한다.

$$
\mathbb{E}_{\pi_\kappa}[r]=\mu_r+\kappa s_r^2,
\qquad
\mathbb{E}_{\pi_\kappa}[\hat r]=\mu_r+\kappa(s_r^2+s_e^2)
$$

진짜 보상은 대리 보상이 오른 양의 $s_r^2/(s_r^2+s_e^2)$배만 오르지만 떨어지지는 않는다. 이 설정에서는 공분산이 모든 $\kappa$에서 $s_r^2$로 일정하다. 하락은 앞의 예처럼 정책이 옮겨 가면서 $r$과 $\hat r$의 관계가 바뀔 때 생긴다.

### best-of-n이 쓰는 KL

정책을 학습하지 않고 $\pi_{\mathrm{ref}}$에서 $n$개를 독립으로 뽑아 $\hat r$이 가장 큰 응답을 고르는 방법도 최적화다. 먼저 $\pi_{\mathrm{ref}}$ 아래에서 $\hat r(y)$의 분포함수 $F$가 연속이어서 동점의 확률이 0이라고 하자. 뽑힌 응답이 $y$이려면 $n$개 중 하나가 $y$이고 나머지 $n-1$개의 점수가 모두 그보다 낮아야 한다.

$$
\pi_n(y\mid x)=n\,F(\hat r(y))^{n-1}\,\pi_{\mathrm{ref}}(y\mid x)
$$

$F$가 연속이면 $U=F(\hat r(y))$는 $\pi_{\mathrm{ref}}$에서 균등분포를 따르고, $\pi_n$에서는 균등 표본 $n$개의 최댓값이므로 밀도가 $nu^{n-1}$이다.

$$
\begin{aligned}
D_{\mathrm{KL}}(\pi_n\,\Vert\,\pi_{\mathrm{ref}})
&=\log n+(n-1)\,\mathbb{E}_{\pi_n}[\log U] && \text{밀도비의 로그}\\
&=\log n+(n-1)\int_0^1nu^{n-1}\log u\,du\\
&=\log n+(n-1)\Bigl(\bigl[u^n\log u\bigr]_0^1-\int_0^1u^{n-1}du\Bigr)
 && \text{부분적분}\\
&=\log n-\frac{n-1}{n}
\end{aligned}
\tag{8}
$$

경계항은 $u\to0$에서 $u^n\log u\to0$이라 사라진다. 이 값은 보상 모델의 품질과 무관하다.

토큰열처럼 응답이 이산적이면 동점이 생기고, 식 (8)은 등식이 아니라 상계가 된다. $V$를 $y$와 독립인 $[0,1]$ 균등 변수로 두고 다음을 정의한다. $y'$는 $\pi_{\mathrm{ref}}$에서 따로 뽑은 응답이다.

$$
U=P(\hat r(y')<\hat r(y))+V\,P(\hat r(y')=\hat r(y))
$$

$U$는 $\pi_{\mathrm{ref}}$에서 균등분포를 따르고, $U$가 가장 큰 표본을 고르는 것은 점수가 가장 높은 표본을 동점이면 무작위로 고르는 것과 같다. 밀도비는 $\pi_n/\pi_{\mathrm{ref}}=\mathbb{E}_V[nU^{n-1}\mid y]$다. $\varphi(w)=w\log w$가 볼록하므로 옌센 부등식을 쓴다.

$$
\begin{aligned}
D_{\mathrm{KL}}(\pi_n\,\Vert\,\pi_{\mathrm{ref}})
&=\mathbb{E}_{\pi_{\mathrm{ref}}}\bigl[\varphi(\mathbb{E}_V[nU^{n-1}\mid y])\bigr]\\
&\le\mathbb{E}\bigl[\varphi(nU^{n-1})\bigr]
=\log n-\frac{n-1}{n}
\end{aligned}
$$

두 응답의 기준 확률이 $1/2$씩이고 $n=2$이면 좋은 응답이 뽑힐 확률은 $3/4$다. KL은 $\frac34\log\frac32+\frac14\log\frac12=0.1308$로 상계 $\log2-\frac12=0.1931$보다 작다. 이런 유한한 경우에는 $n\to\infty$여도 KL이 최고 점수 응답들의 기준 확률 합에 음의 로그를 취한 값으로 수렴하고, 상계만 계속 커진다.

| $n$ | 2 | 4 | 16 | 128 |
|---|---:|---:|---:|---:|
| $\log n-(n-1)/n$ | 0.1931 | 0.6363 | 1.8351 | 3.8598 |

KL이 같은 정책끼리 비교하면 식 (5)에 따라 $\pi_\kappa$의 기대 대리 보상이 가장 크다. 따라서 best-of-n이 같은 KL의 $\pi_\kappa$보다 높은 대리 보상을 얻을 수는 없다.

## DPO, IPO, KTO가 로그비를 미는 방식

식 (4)를 보상에 대해 풀어 Bradley-Terry 우도에 넣으면 보상 모델 없이 정책을 학습하는 DPO가 나온다. 이 유도는 [벨만 방정식에서 정책 경사, PPO, DPO까지](/posts/math-policy-gradient/)에 있다. 여기서는 결과만 쓴다. 응답별 로그비와 그 차이를 다음과 같이 둔다.

$$
g(y)=\log\frac{\pi_{\boldsymbol{\theta}}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)},
\qquad
h=g(y_w)-g(y_l),
\qquad
\ell_{\mathrm{DPO}}=-\log\sigma(\beta h)
$$

$y_1$이 $y_2$를 확률 $p$로 이기고 $h$를 자유롭게 고를 수 있으면, 식 (2)에서 최적의 로그비 차이는 $h=\frac1\beta\log\frac{p}{1-p}$다. $p\to1$이면 $\beta$가 얼마든 $h\to\infty$이고, 정책은 진 응답의 확률을 0으로 보낸다. 완전 분리에서 보상이 발산하던 현상이 정책으로 옮겨 온 것이다. DPO 손실에는 KL 항이 따로 없고, KL 벌점의 계수였던 $\beta$는 로그비 차이에 곱하는 배율로 남는다. 이 배율은 $p<1$일 때 최적 차이의 크기를 조절하지만, 분리된 선호에서는 유한한 최적 차이를 만들지 못한다.

### IPO: 보상 대신 승률을 최대화한다

IPO는 무한히 커질 수 있는 보상 대신 승률을 목적함수에 넣는다. 비교 데이터의 응답이 분포 $\mu(\cdot\mid x)$에서 독립으로 나온다고 하고, $p(y,y')=P(y\succ y'\mid x)$, $p(y,y)=1/2$로 둔다.

$$
\max_\pi\ \mathbb{E}_{\pi}[u(y)]
-\tau\,D_{\mathrm{KL}}(\pi\,\Vert\,\pi_{\mathrm{ref}}),
\qquad
u(y)=\mathbb{E}_{y'\sim\mu}[p(y,y')]\in[0,1]
$$

식 (4)에서 $r$을 $u$로, $\beta$를 $\tau$로 바꾸면 최적해는 $g(y)=u(y)/\tau-\log Z$다. $u$가 0과 1 사이에 있으므로 로그비의 차이는 크기가 $1/\tau$를 넘지 않는다. IPO의 표본 손실은 다음 제곱 손실이고, 같은 해를 갖는다.

$$
\ell_{\mathrm{IPO}}=\Bigl(h-\frac{1}{2\tau}\Bigr)^2
$$

확인해 보자. $q=\frac{1}{2\tau}$로 두고, 쌍 $(y,y')$의 로그비 차이를 $h=g(y)-g(y')$로 쓴다. $y$가 이기면 손실은 $(h-q)^2$, $y'$가 이기면 $(-h-q)^2$이다.

$$
\begin{aligned}
&p\,(h-q)^2+(1-p)\,(-h-q)^2\\
&\quad=h^2-2q(2p-1)h+q^2 && \text{전개}\\
&\quad=\Bigl(h-\frac{p-\frac12}{\tau}\Bigr)^2+\text{상수}
 && q(2p-1)=\tfrac{p-1/2}{\tau}
\end{aligned}
$$

이것을 $y,y'\sim\mu$에 대해 평균하고 $g(y)$로 미분한다. $y$는 쌍의 앞자리와 뒷자리에 모두 나오는데, $h$와 $p-\frac12$가 자리를 바꾸면 부호만 바뀌므로 두 기여가 같다. $\mu(y)>0$인 응답에서 미분을 0으로 놓는다.

$$
\begin{aligned}
0&=4\mu(y)\,\mathbb{E}_{y'\sim\mu}\Bigl[
g(y)-g(y')-\frac{p(y,y')-\frac12}{\tau}\Bigr]\\
g(y)&=\frac{u(y)}{\tau}+\text{($y$와 무관한 항)}
 && u\text{의 정의}
\end{aligned}
$$

남은 상수는 $\sum_y\pi(y\mid x)=1$이 정한다. 위 목적함수의 해와 일치한다. 손실에 $1/\tau$가 아니라 $1/(2\tau)$가 들어가는 이유도 이 전개에서 나온다.

### KTO: 쌍 없이 응답마다 라벨 하나

KTO의 데이터는 쌍이 아니라 "바람직함" 또는 "바람직하지 않음"이 붙은 응답이다. 기준점 $z_0=D_{\mathrm{KL}}(\pi_{\boldsymbol{\theta}}\Vert\pi_{\mathrm{ref}})=\mathbb{E}_{\pi_{\boldsymbol{\theta}}}[g(y)]$를 두고 $v=\beta(g(y)-z_0)$로 쓰면, 가중치 $\lambda_D,\lambda_U>0$에 대해 응답 하나의 손실은 다음과 같다.

$$
\ell_{\mathrm{KTO}}=
\begin{cases}
\lambda_D\,(1-\sigma(v))=\lambda_D\,\sigma(-v), & \text{바람직한 응답}\\
\lambda_U\,(1-\sigma(-v))=\lambda_U\,\sigma(v), & \text{바람직하지 않은 응답}
\end{cases}
$$

로그가 없으므로 손실의 크기가 $\lambda_D$, $\lambda_U$로 제한된다. $z_0$를 상수로 두고 바람직한 응답의 손실을 $g$로 미분하면 $-\lambda_D\beta\,\sigma(v)\sigma(-v)$다. $v$가 아주 크거나 아주 작으면 모두 0에 가까워진다. 같은 응답에 "바람직함"이 비율 $\rho$로 붙으면 평균 손실은 다음과 같다.

$$
\rho\lambda_D\,\sigma(-v)+(1-\rho)\lambda_U\,\sigma(v)
=\rho\lambda_D+\{(1-\rho)\lambda_U-\rho\lambda_D\}\,\sigma(v)
$$

$v$에 대해 단조이므로, 가중한 다수 쪽으로 끝까지 밀린다. DPO처럼 승률에 맞는 유한한 차이에서 멈추지 않는다. 이 결론은 $z_0$를 고정하고 $g(y)$를 자유롭게 둘 때의 것이다.

세 손실의 기울기를 $\beta=\lambda_D=1$, $\tau=1/2$에서 비교하면 다음과 같다. DPO와 IPO는 $h$로, KTO는 바람직한 응답의 $g$로 미분했다. 열의 $-5,0,5$는 각각 $h$와 $g-z_0$의 값이다.

| 손실 | 기울기 식 | $-5$ | $0$ | $5$ | 이기기만 한 데이터 |
|---|---|---:|---:|---:|---|
| DPO | $-\beta\,\sigma(-\beta h)$ | −0.9933 | −0.5 | −0.0067 | $h\to\infty$ |
| IPO | $2h-1/\tau$ | −12 | −2 | 8 | $h=1/(2\tau)$ |
| KTO | $-\lambda_D\beta\,\sigma(v)\,\sigma(-v)$ | −0.0066 | −0.25 | −0.0066 | $g-z_0\to\infty$ |

크게 틀린 예에서 DPO의 기울기는 $\beta$로 포화하고 IPO는 계속 커지며 KTO는 거의 사라진다. 이미 크게 맞힌 예에서는 IPO만 부호가 바뀌어 차이를 목표로 되돌린다.

## 수치로 맞춰 보기와 헷갈리는 조건

아래 코드는 유도한 식 여섯 개를 다른 방법과 비교한다. 보상 추정과 최적값은 수치 최적화로, 순위의 분산은 전수 나열로, 가우시안 예는 격자 적분으로 구한다. best-of-n은 점수가 모두 다른 응답 10만 개가 같은 확률을 갖는 이산 분포에서 선택 확률을 직접 계산한다.

```python
import itertools
import numpy as np
from scipy.optimize import minimize, minimize_scalar

softplus = lambda z: np.logaddexp(0.0, z)        # -log sigma(-z), 오버플로 없음

# 1. 비교 횟수만 넣고 보상을 찾는다 (A=0, B=1, C=2)
wins = {(0, 1): 3, (1, 0): 1, (1, 2): 2, (2, 1): 1}
nll = lambda r: sum(c * softplus(r[j] - r[i]) for (i, j), c in wins.items())
r_hat = minimize(nll, np.zeros(3)).x
print("r_A, r_B  최적화:", np.round(r_hat[:2] - r_hat[2], 4),
      " 식:", np.round(np.log([6, 2]), 4))

# 2. 정책을 softmax로 두고 J를 직접 최대화한다
ref, r = np.array([0.2, 0.3, 0.5]), np.log([6.0, 2.0, 1.0])
def neg_j(u):
    p = np.exp(u - np.logaddexp.reduce(u))
    return -(p @ r - p @ np.log(p / ref))
best = -minimize(neg_j, np.zeros(3)).fun
print(f"최적값 J   최적화: {best:.4f}  log Z: {np.log(ref @ np.exp(r)):.4f}")

# 3. 순위 4!개를 나열해 승수의 분산을 독립 쌍과 비교한다
K = 4
w = [K - 1 - p.index(0) for p in itertools.permutations(range(K))]
print(f"분산 비    나열: {np.var(w) / ((K - 1) / 4):.4f}  식: {(K + 1) / 3:.4f}")

# 4. 대리 보상으로 기울인 정책에서 진짜 보상의 증가 (a=1, b=1/2)
y = np.linspace(-15, 25, 40001)
true_r, proxy = y - 0.25 * y**2, y - 0.25
def true_mean(k):
    logw = -0.5 * y**2 + k * proxy
    p = np.exp(logw - logw.max())
    return p @ true_r / p.sum()
ks = np.array([1, 2, 4, 6])
gain = np.array([true_mean(k) - true_mean(0) for k in ks])
print("진짜 보상  적분:", np.round(gain, 4) + 0.0, " 식:", ks - 0.25 * ks**2)

# 5. best-of-16의 KL
M, n = 100_000, 16
p = np.diff((np.arange(M + 1) / M) ** n)         # k번째 순위가 최댓값일 확률
print(f"BoN KL     이산: {p @ np.log(p * M):.4f}  식: {np.log(n) - (n - 1) / n:.4f}")

# 6. 승률 3/4인 쌍에서 최적 로그비 차이 (beta = tau = 1)
q = 0.75
dpo = minimize_scalar(lambda h: q * softplus(-h) + (1 - q) * softplus(h)).x
ipo = minimize_scalar(lambda h: q * (h - 0.5)**2 + (1 - q) * (-h - 0.5)**2).x
print(f"DPO, IPO   최적화: {dpo:.4f}, {ipo:.4f}  식: {np.log(3):.4f}, {q - 0.5:.4f}")
```

```text
r_A, r_B  최적화: [1.7918 0.6932]  식: [1.7918 0.6931]
최적값 J   최적화: 0.8329  log Z: 0.8329
분산 비    나열: 1.6667  식: 1.6667
진짜 보상  적분: [ 0.75  1.    0.   -3.  ]  식: [ 0.75  1.    0.   -3.  ]
BoN KL     이산: 1.8351  식: 1.8351
DPO, IPO   최적화: 1.0986, 0.2500  식: 1.0986, 0.2500
```

각 줄의 두 값은 최적화와 적분의 수치 오차 안에서 일치한다. 넷째 줄의 진짜 보상은 $\beta$를 낮추면 오르다가 0을 지나 음수가 된다.

### 결과가 달라지는 부호와 조건

- **승률이 아니라 승산의 로그다.** 4번 중 3번 이긴 쌍의 보상 차이는 $\log\frac34$가 아니라 $\log\frac{3/4}{1/4}=\log3$이다. 앞의 값은 음수여서 순서까지 뒤집힌다.
- **KL의 방향이 바뀌면 해의 모양이 바뀐다.** 벌점이 $\beta D_{\mathrm{KL}}(\pi_{\mathrm{ref}}\Vert\pi)$이면 합이 1이라는 제약의 승수 $\nu$에 대해 정상점 조건이 $r+\beta\,\pi_{\mathrm{ref}}/\pi=\nu$가 되고, $\pi=\beta\,\pi_{\mathrm{ref}}/(\nu-r)$를 얻는다. 지수 꼴도, $\beta\log Z$도 나오지 않는다. $\pi_{\mathrm{ref}}>0$이고 $\nu>\max_yr$인 경우다.
- **$\beta$의 역할은 식마다 다르다.** RLHF 목적함수의 $\beta$는 KL 벌점의 계수이고, DPO 손실에서는 같은 $\beta$가 로그비 차이의 배율로 나타난다. IPO에서는 $\tau$가 KL 벌점의 계수다. KTO의 $\beta$는 로지스틱 함수의 기울기를 조절한다. 같은 숫자를 옮겨 써도 같은 세기의 제약이 되지 않는다.
- **마진은 최적점을 옮길 뿐 발산을 막지 않는다.** 손실이 $-\log\sigma(\Delta-m)$이고 승률이 $p$이며 두 방향에 각각 마진이 붙지 않고 $\Delta-m$ 하나로 확률을 쓴다면 최적점은 $\Delta=m+\log\frac{p}{1-p}$다. $p=1$이면 여전히 무한대다.
- **합과 평균은 다른 모델이다.** 길이 $k$인 구간의 보상을 합 대신 평균으로 비교하면 $\Delta$가 $1/k$배가 되어 같은 보상에서 선호 확률이 $1/2$ 쪽으로 이동한다.
- **서로 다른 프롬프트의 보상을 그대로 비교하지 않는다.** $r(x_1,y_1)>r(x_2,y_2)$는 자유 상수 $c(x_1)-c(x_2)$에 따라 뒤집힐 수 있다.

## 리뷰에서 만나는 자리

- [Training language models to follow instructions with human feedback](/posts/training-language-models-to-follow-instructions/): 식 (1)이 응답 4~9개의 순위를 $\binom K2$개 쌍의 로지스틱 손실로 바꾸고, PPO 단계에서 SFT 모델 기준의 토큰별 KL 벌점을 쓴다.
- [Deep Reinforcement Learning from Human Preferences](/posts/reinforcement-learning-from-human-preferences/): 식 (1)이 구간 보상의 합에 Bradley-Terry 모델을 적용하고, 정해지지 않는 보상의 위치를 평균 0 정규화로 처리하며, 10% 무작위 응답을 확률에 섞는다.
- [Llama 2](/posts/llama-2-open-foundation-and-fine-tuned-chat-mode/): 식 (2)가 선호 등급에 따른 마진을 보상 차이에서 빼고, 식 (4)가 보상에서 기준 정책과의 KL 벌점을 뺀다.
- [Direct Preference Optimization](/posts/direct-preference-optimization-your-language-mod/): 식 (1)~(4)가 Bradley-Terry 모델, 보상 손실, KL 정규화 목적함수, 최적 정책에 차례로 대응하고, 실험의 비교 대상에 Best of 128이 있다.
- [Constitutional AI](/posts/constitutional-ai-harmlessness-from-ai-feedback/): 피드백 모델의 정규화 확률을 소프트 라벨로 쓰고, CoT를 쓸 때는 이를 40~60%로 잘라 선호의 세기를 제한한다.
- [Tülu 3](/posts/tulu-3-pushing-frontiers-in-open-language-model/): 식 (4)가 KL 벌점이 붙은 목적함수이고 식 (6)은 로그비를 응답 길이로 나눈 DPO이며, 강화학습 실험에서는 $\beta$를 낮출수록 KL이 커지고 평균 점수가 대체로 떨어지는 현상을 과최적화로 설명한다.

## 참고문헌

- Ralph Allan Bradley, Milton E. Terry, *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons*, Biometrika 1952. <https://doi.org/10.2307/2334029>
- Paul Christiano, Jan Leike, Tom B. Brown 외, *Deep reinforcement learning from human preferences*, arXiv 2017. <https://arxiv.org/abs/1706.03741>
- Long Ouyang, Jeff Wu, Xu Jiang 외, *Training language models to follow instructions with human feedback*, arXiv 2022. <https://arxiv.org/abs/2203.02155>
- Leo Gao, John Schulman, Jacob Hilton, *Scaling Laws for Reward Model Overoptimization*, arXiv 2022. <https://arxiv.org/abs/2210.10760>
- Rafael Rafailov, Archit Sharma, Eric Mitchell 외, *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, arXiv 2023. <https://arxiv.org/abs/2305.18290>
- Mohammad Gheshlaghi Azar, Mark Rowland, Bilal Piot 외, *A General Theoretical Paradigm to Understand Learning from Human Preferences*, arXiv 2023. <https://arxiv.org/abs/2310.12036>
- Kawin Ethayarajh, Winnie Xu, Niklas Muennighoff 외, *KTO: Model Alignment as Prospect Theoretic Optimization*, arXiv 2024. <https://arxiv.org/abs/2402.01306>
