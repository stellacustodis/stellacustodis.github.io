---
title: "가치함수와 벨만 방정식, 정책 반복과 가치 반복"
date: 2026-12-28 06:01:00 +0900
categories:
  - AI
  - Math
tags: [math, reinforcement-learning, dynamic-programming, bellman-equation, mdp]
description: "V와 Q의 정의에서 벨만 방정식을 유도하고, γ-축약으로 해의 유일성과 수렴 속도를 증명한 뒤 정책 반복과 가치 반복을 세 칸짜리 예로 계산한다."
permalink: /posts/math-rl-dynamic-programming/
math: true
---

[Transformers are Sample-Efficient World Models 리뷰](/posts/transformers-are-sample-efficient-world-models/)의 식 (4)에서 $\lambda=0$으로 두면 가치 함수의 학습 목표는 $\hat r_t+\gamma(1-\hat d_t)V(\hat x_{t+1})$이 된다. $V$를 배우려는데 목표 안에 $V$가 다시 들어 있다. 모르는 값으로 모르는 값을 정하는 이 식이 왜 말이 되는지, 이 식을 되풀이하면 왜 맞는 값으로 가는지를 설명하는 것이 벨만 방정식이다.

이 글은 유한한 상태와 행동을 가진 MDP에서 벨만 방정식을 유도하고, 그 위에서 정책 반복과 가치 반복이 왜 최적 정책에 닿는지 증명한다. 상태, 행동, 보상, 정책, 할인율의 뜻은 [강화학습의 문제 설정: 에이전트와 보상, MDP](/posts/math-rl-mdp/)에서 다룬다. 글 전체에서 상태 집합 $\mathcal{S}$와 행동 집합 $\mathcal{A}$는 유한하고, 매 시각 실제로 받는 보상은 $\vert r_t\vert\le r_{\max}$로 유계이며, $0\le\gamma<1$이라고 가정한다. 보상이 확률적이면 $r(s,a)$는 조건부 평균 $\mathbb{E}[r_t\mid s_t=s,a_t=a]$를 뜻한다. 평균의 절댓값은 절댓값의 평균을 넘지 않으므로 $\vert r(s,a)\vert\le r_{\max}$도 성립한다.

## 세 칸짜리 길에서 정의하는 V와 Q

칸 1, 2, 3이 일렬로 놓여 있다. 각 칸에서 할 수 있는 행동은 정지와 전진 둘이다. 정지하면 그 칸의 상금을 받고 끝난다. 전진은 확률 $3/4$로 성공하고 $1/4$로 제자리에 남는다. 칸 3에서 전진에 성공하면 상금 16을 받고 끝난다. 할인율은 $\gamma=0.8$이다.

| 칸 | 정지 | 전진 |
|---|---|---|
| 1 | 상금 10, 종료 | 3/4로 칸 2, 1/4로 칸 1 |
| 2 | 상금 4, 종료 | 3/4로 칸 3, 1/4로 칸 2 |
| 3 | 상금 4, 종료 | 3/4로 상금 16과 종료, 1/4로 칸 3 |

끝난 뒤는 종료 상태 $e$로 나타낸다. $e$에서는 무엇을 해도 $e$에 남고 보상이 0이다. 이렇게 두면 끝나는 문제도 끝나지 않는 문제와 같은 식으로 쓸 수 있다.

칸 3에서 전진할 때의 보상은 성공 여부에 따라 16이거나 0이다. 가치는 기댓값이므로 기댓값의 선형성에 따라 보상을 조건부 평균으로 바꿔도 값이 같다. 그래서 $r(3,\text{전진})=\frac34\cdot16=12$로 적는다. 칸 1과 2의 전진 보상은 0이다.

이제 "칸 3에서 항상 전진하면 평균 얼마를 받는가"를 계산해 본다. 첫 시도에서 평균 12를 받는다. 확률 $1/4$로 남아 한 번 더 시도하면 할인 0.8이 붙으므로 $0.8\cdot\frac14=0.2$배를 받는다. 세 번째 시도는 $0.2^2$배다.

$$
12\,(1+0.2+0.2^2+\cdots)=\frac{12}{1-0.2}=15
$$

이 15가 항상 전진하는 정책 아래에서 칸 3의 가치다. 일반적으로 정책 $\pi$의 **상태가치함수**는 상태 $s$에서 출발해 $\pi$를 따를 때 받는 수익의 기댓값이다.

$$
V^\pi(s)=\mathbb{E}_\pi[G_t\mid s_t=s],\qquad
G_t=\sum_{k\ge0}\gamma^k r_{t+k}
$$

$\mathbb{E}_\pi$는 행동을 $\pi(a\mid s)$에서, 다음 상태를 $P(s'\mid s,a)$에서 뽑는 기댓값이다. 실제로 받는 보상이 $\vert r_{t+k}\vert\le r_{\max}$이므로 $\vert G_t\vert\le\sum_{k\ge0}\gamma^kr_{\max}=r_{\max}/(1-\gamma)$이다. 따라서 급수는 절대수렴하고 기댓값도 유한하다. 정책과 전이 확률이 시각에 따라 변하지 않으므로 오른쪽 값은 $t$에 의존하지 않는다.

행동의 좋고 나쁨을 따지려면 양이 하나 더 필요하다. 칸 3에서 정지와 전진을 반반으로 고르는 정책을 보자. 칸 3에 있을 때마다 평균 보상은 $\frac12\cdot4+\frac12\cdot12=8$이고, 다음에도 칸 3에 있을 확률은 $\frac12\cdot\frac14=\frac18$이다. 할인까지 곱하면 $0.1$이므로 가치는 다음과 같다.

$$
V^\pi(3)=\frac{8}{1-0.1}=\frac{80}{9}\approx8.89
$$

이 정책을 쓰되 이번 한 번만 행동을 지정하면 값이 갈린다. 정지를 지정하면 4다. 전진을 지정하면 $12+0.8\cdot\frac14\cdot\frac{80}{9}=\frac{124}{9}\approx13.78$이다. 이렇게 첫 행동을 $a$로 지정하고 그 뒤로 $\pi$를 따르는 수익의 기댓값이 **행동가치함수**다.

$$
Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid s_t=s,\,a_t=a]
$$

여기서 $a_t=a$는 $\pi$가 $a$를 뽑은 경우만 모은다는 뜻이 아니라, 첫 행동을 $a$로 고정하고 $a_{t+1}$부터 $\pi$에서 뽑는다는 뜻이다. $\pi(a\mid s)>0$이면 보통의 조건부 기댓값과 값이 같다. $\pi(a\mid s)=0$이면 확률 0인 사건을 조건으로 거는 셈이라 보통의 조건부 기댓값으로는 정해지지 않지만, 행동을 고정하는 이 정의로는 $Q^\pi$가 정해진다.

$V^\pi$는 첫 행동을 $\pi$에서 뽑는 경우다. 첫 행동으로 나누어 전체 기댓값의 법칙을 쓰면 둘의 관계가 나온다. 확률이 0인 행동은 합에 기여하지 않는다.

$$
V^\pi(s)=\sum_a\pi(a\mid s)\,Q^\pi(s,a)
\tag{1}
$$

위의 예에서 $\frac12\cdot4+\frac12\cdot\frac{124}{9}=\frac{80}{9}$로 식 (1)이 맞는다. 차이 $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$는 어드밴티지(advantage)라고 하며, 이번 행동이 정책의 평균보다 얼마나 나은지를 잰다.

## 한 걸음을 떼어 내면 벨만 기대 방정식이 된다

칸 3의 가치 15는 무한급수로 구했다. 같은 값을 $V=12+0.2V$라는 식으로도 얻을 수 있다. 첫 시도 뒤에 칸 3에 남으면 처음과 똑같은 상황이 되기 때문이다. 이 관찰을 일반 상태로 옮긴다.

먼저 수익에서 첫 보상을 떼어 낸다.

$$
\begin{aligned}
G_t&=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots\\
&=r_t+\gamma\,(r_{t+1}+\gamma r_{t+2}+\cdots)
&&\text{(γ로 묶음)}\\
&=r_t+\gamma G_{t+1}
&&\text{(수익의 정의)}
\end{aligned}
$$

첫 상태와 첫 행동을 $s_t=s$, $a_t=a$로 고정하고 양변에 기댓값을 취한다.

$$
\begin{aligned}
Q^\pi(s,a)
&=r(s,a)+\gamma\,\mathbb{E}_\pi[G_{t+1}\mid s_t=s,a_t=a]
\quad\text{(선형성)}\\
&=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\\
&\qquad\times\mathbb{E}_\pi[G_{t+1}\mid s_t=s,a_t=a,s_{t+1}=s']
\quad\text{(}s'\text{로 분할)}
\end{aligned}
$$

합은 $P(s'\mid s,a)>0$인 $s'$에 대해서만 의미가 있다. 마르코프 성질에 따라 $s_{t+1}=s'$이 주어지면 그 이후의 분포는 $s_t$, $a_t$와 무관하다. 따라서 마지막 기댓값은 $\mathbb{E}_\pi[G_{t+1}\mid s_{t+1}=s']=V^\pi(s')$이다.

$$
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\,V^\pi(s')
\tag{2}
$$

식 (2)를 식 (1)에 넣으면 $V^\pi$만으로 닫힌 **벨만 기대 방정식**이 된다.

$$
V^\pi(s)=\sum_a\pi(a\mid s)\Big[r(s,a)
+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\Big]
\tag{3}
$$

반대로 식 (1)을 식 (2)의 $V^\pi(s')$에 넣으면 $Q^\pi$만의 식이 된다.

$$
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)
\sum_{a'}\pi(a'\mid s')Q^\pi(s',a')
$$

### 선형계로 한 번에 풀기

정책이 정해지면 식 (3)은 미지수가 $\vert\mathcal{S}\vert$개인 일차 연립방정식이다. 상태별 평균 보상 $[\mathbf{r}^\pi]_s=\sum_a\pi(a\mid s)r(s,a)$와 전이 행렬 $[\mathbf{P}^\pi]_{ss'}=\sum_a\pi(a\mid s)P(s'\mid s,a)$를 쓰면 다음과 같다.

$$
\mathbf{v}^\pi=\mathbf{r}^\pi+\gamma\mathbf{P}^\pi\mathbf{v}^\pi
\;\Longleftrightarrow\;
(\mathbf{I}-\gamma\mathbf{P}^\pi)\,\mathbf{v}^\pi=\mathbf{r}^\pi
$$

이 행렬은 $\gamma<1$이면 역행렬을 가진다. $(\mathbf{I}-\gamma\mathbf{P}^\pi)\mathbf{x}=\mathbf{0}$이라 하자. $\mathbf{P}^\pi$의 각 행은 음이 아니고 합이 1이므로 $\mathbf{P}^\pi\mathbf{x}$의 성분은 $\mathbf{x}$ 성분들의 가중 평균이다. 그래서 다음이 성립한다.

$$
\max_s\vert x_s\vert
=\gamma\max_s\vert[\mathbf{P}^\pi\mathbf{x}]_s\vert
\le\gamma\max_s\vert x_s\vert
$$

$\gamma<1$이므로 $\max_s\vert x_s\vert=0$, 곧 $\mathbf{x}=\mathbf{0}$이다.

항상 전진하는 정책을 풀어 본다. $V^\pi(e)=0$이므로 종료 상태의 행과 열을 빼고 세 칸만 남긴다. 남을 때의 계수는 $0.8\cdot\frac14=0.2$, 앞으로 갈 때의 계수는 $0.8\cdot\frac34=0.6$이다.

$$
\begin{pmatrix}0.8&-0.6&0\\0&0.8&-0.6\\0&0&0.8\end{pmatrix}
\begin{pmatrix}V(1)\\V(2)\\V(3)\end{pmatrix}
=\begin{pmatrix}0\\0\\12\end{pmatrix}
$$

아래 행부터 풀면 된다.

$$
\begin{aligned}
V(3)&=12/0.8=15\\
V(2)&=0.6\cdot15/0.8=11.25\\
V(1)&=0.6\cdot11.25/0.8=8.4375
\end{aligned}
$$

### 반복해서 대입하기

밀집 행렬을 소거법으로 풀면 계산량이 $\vert\mathcal{S}\vert^3$에 비례한다. 상태가 많으면 아무 값에서 시작해 식 (3)의 오른쪽에 되풀이해 넣는 방법을 쓴다.

$$
\mathbf{v}_{k+1}=\mathbf{r}^\pi+\gamma\mathbf{P}^\pi\mathbf{v}_k
$$

$\mathbf{v}_0=\mathbf{0}$에서 시작하면 $\mathbf{v}_k=\sum_{j=0}^{k-1}\gamma^j(\mathbf{P}^\pi)^j\mathbf{r}^\pi$이다. 앞으로 $k$걸음 동안의 보상만 센 값이라는 뜻이다. 항상 전진하는 정책에서는 $V_{k+1}(3)=12+0.2V_k(3)$이고, 칸 1과 2에서는 $V_{k+1}(s)=0.2V_k(s)+0.6V_k(s+1)$이다. 세 번째 대입의 칸 2를 예로 들면 $0.2\cdot7.2+0.6\cdot14.4=1.44+8.64=10.08$이다.

| $k$ | 칸 1 | 칸 2 | 칸 3 | 가장 큰 오차 | $15\cdot0.8^k$ |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 15 | 15 |
| 1 | 0 | 0 | 12 | 11.25 | 12 |
| 2 | 0 | 7.2 | 14.4 | 8.4375 | 9.6 |
| 3 | 4.32 | 10.08 | 14.88 | 4.1175 | 7.68 |
| 4 | 6.912 | 10.944 | 14.976 | 1.5255 | 6.144 |

상금의 정보가 칸 3에서 칸 2, 칸 1로 한 번에 한 칸씩 퍼진다. 오차는 매번 $0.8$배 이하로 줄어든 값 안에 있다. 이것이 우연이 아니라는 것은 γ-축약을 다루는 절에서 증명한다.

## 평균 대신 최댓값: 벨만 최적 방정식

지금까지는 정책이 주어졌다. 이제 가장 좋은 정책을 찾는다. 칸 2에서 정지하면 당장 4를 받고, 전진하면 당장은 0이다. 하지만 전진한 뒤에도 계속 잘 행동한다면 11.25를 기대할 수 있으므로 전진이 낫다. 당장의 보상이 아니라 "이번 행동의 보상 + 그 뒤로 최선을 다한 가치"를 비교해야 한다.

최적 가치를 다음과 같이 정의한다.

$$
V^\ast(s)=\sup_\pi V^\pi(s),\qquad
Q^\ast(s,a)=\sup_\pi Q^\pi(s,a)
$$

정의만 보면 상태마다 다른 정책이 최댓값을 줄 수도 있다. 모든 상태에서 동시에 $V^\ast$를 달성하는 정책이 있다는 사실은 다음 절에서 증명한다. 우선 식의 모양을 보면, 식 (3)에서 정책으로 평균하던 자리에 행동에 대한 최댓값이 들어간다. 이것이 **벨만 최적 방정식**이다.

$$
V^\ast(s)=\max_a\Big[r(s,a)
+\gamma\sum_{s'}P(s'\mid s,a)V^\ast(s')\Big]
\tag{4}
$$

대괄호 안이 $Q^\ast(s,a)$이고 $V^\ast(s)=\max_aQ^\ast(s,a)$이므로 $Q^\ast$만으로도 쓸 수 있다.

$$
Q^\ast(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)
\max_{a'}Q^\ast(s',a')
\tag{5}
$$

세 칸의 예에서 $(10,\,11.25,\,15)$가 식 (4)를 만족하는지 대입해 본다. 앞의 값이 정지, 뒤의 값이 전진이다.

$$
\begin{aligned}
V(3)&=\max(4,\;12+0.2\cdot15)=\max(4,\,15)=15\\
V(2)&=\max(4,\;0.2\cdot11.25+0.6\cdot15)=\max(4,\,11.25)=11.25\\
V(1)&=\max(10,\;0.2\cdot10+0.6\cdot11.25)=\max(10,\,8.75)=10
\end{aligned}
$$

최적 정책은 칸 1에서 정지하고 칸 2와 3에서 전진한다. 칸 1의 전진 값 8.75는 항상 전진하는 정책의 $V^\pi(1)=8.4375$와 다르다. $Q^\ast(1,\text{전진})$은 이번 한 번 전진한 뒤 최적으로 행동하는 값이라, 실패해서 칸 1에 남으면 정지해 10을 받는다.

답은 할인율에도 달려 있다. $\gamma=0.9$로 올리면 칸 1에서 계속 전진하는 가치가 약 11.75가 되어 10을 넘고, 최적 행동이 전진으로 바뀐다.

식 (4)는 $\max$ 때문에 선형계가 아니다. 앞 절처럼 행렬 방정식을 한 번 푸는 것으로 끝나지 않으며, 해가 있는지와 몇 개인지부터 따져야 한다.

## γ-축약이 해의 유일성과 수렴 속도를 준다

식 (3)과 (4)의 오른쪽을 함수 $V$를 받아 새 함수를 내놓는 연산으로 본다.

$$
\begin{aligned}
(\mathcal{T}^\pi V)(s)&=\sum_a\pi(a\mid s)\Big[r(s,a)
+\gamma\sum_{s'}P(s'\mid s,a)V(s')\Big]\\
(\mathcal{T}V)(s)&=\max_a\Big[r(s,a)
+\gamma\sum_{s'}P(s'\mid s,a)V(s')\Big]
\end{aligned}
$$

벨만 방정식은 각각 $V=\mathcal{T}^\pi V$, $V=\mathcal{T}V$이다. 넣은 것이 그대로 나오는 고정점을 찾는 문제가 된다. 두 함수의 거리는 가장 크게 어긋난 상태에서 잰다. 이것이 최대노름이다.

$$
\lVert V\rVert_\infty=\max_s\vert V(s)\vert
$$

### 한 번 적용할 때마다 거리가 γ배 이하가 된다

임의의 두 함수 $U$, $V$에 $\mathcal{T}^\pi$를 적용한다. 보상 항은 같아서 지워진다.

$$
\begin{aligned}
&\vert(\mathcal{T}^\pi U)(s)-(\mathcal{T}^\pi V)(s)\vert\\
&=\gamma\,\Big\vert\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)
\,(U(s')-V(s'))\Big\vert\\
&\le\gamma\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)
\,\vert U(s')-V(s')\vert
&&\text{(삼각부등식)}\\
&\le\gamma\,\lVert U-V\rVert_\infty
&&\text{(확률의 합 1)}
\end{aligned}
$$

$\mathcal{T}$에는 최댓값이 있으므로 보조 부등식이 필요하다. 유한한 행동 위의 두 함수 $f$, $g$에 대해 다음이 성립한다.

$$
\Big\vert\max_af(a)-\max_ag(a)\Big\vert\le\max_a\vert f(a)-g(a)\vert
$$

$f$를 최대로 만드는 행동을 $a_f$라 하자. $\max_ag(a)\ge g(a_f)$이므로 $\max_af-\max_ag\le f(a_f)-g(a_f)\le\max_a\vert f-g\vert$이다. $f$와 $g$를 바꾸면 반대쪽도 같은 상계를 얻는다. 이제 $f$, $g$에 $U$, $V$로 만든 대괄호 안의 값을 넣고, 한 행동에 대해 위와 같은 계산을 하면 결과가 같다.

$$
\lVert\mathcal{T}U-\mathcal{T}V\rVert_\infty\le\gamma\,\lVert U-V\rVert_\infty,
\qquad
\lVert\mathcal{T}^\pi U-\mathcal{T}^\pi V\rVert_\infty\le\gamma\,\lVert U-V\rVert_\infty
\tag{6}
$$

이렇게 두 점의 거리를 1보다 작은 상수 $\gamma$배 이하로 줄이는 사상을 **γ-축약**이라 한다. 립시츠 상수가 $\gamma$ 이하라는 말과 같다([립시츠 상수와 스펙트럼 노름](/posts/math-lipschitz/)). 상수 $\gamma$는 더 줄일 수 없다. 모든 상태에서 $U=V+c$이면 두 부등식 모두 등식이 된다.

### 바나흐 고정점 정리

$\mathcal{T}$가 γ-축약이면 고정점이 정확히 하나이고, 어디서 시작해도 반복이 그 점으로 간다. $\mathcal{T}^\pi$에도 같은 증명이 통한다.

유일성부터 본다. $U=\mathcal{T}U$이고 $W=\mathcal{T}W$이면 $\lVert U-W\rVert_\infty=\lVert\mathcal{T}U-\mathcal{T}W\rVert_\infty\le\gamma\lVert U-W\rVert_\infty$이다. 그러면 $(1-\gamma)\lVert U-W\rVert_\infty\le0$이고 $1-\gamma>0$이므로 $U=W$이다.

존재는 $V_{k+1}=\mathcal{T}V_k$로 만든 수열에서 나온다. 식 (6)을 $k$번 쓰면 $\lVert V_{k+1}-V_k\rVert_\infty\le\gamma^k\lVert V_1-V_0\rVert_\infty$이다. $m>k$에 대해 중간 항을 끼워 넣는다.

$$
\begin{aligned}
\lVert V_m-V_k\rVert_\infty
&\le\sum_{j=k}^{m-1}\lVert V_{j+1}-V_j\rVert_\infty
&&\text{(삼각부등식)}\\
&\le\sum_{j=k}^{m-1}\gamma^j\,\lVert V_1-V_0\rVert_\infty
&&\text{(위 부등식)}\\
&\le\frac{\gamma^k}{1-\gamma}\,\lVert V_1-V_0\rVert_\infty
&&\text{(등비급수)}
\end{aligned}
$$

오른쪽이 0으로 가므로 코시 수열이다. 유한 차원 공간 $\mathbb{R}^{\vert\mathcal{S}\vert}$는 최대노름에서 완비이므로 극한 $U$가 있다. 이 극한이 고정점인지는 $V_{k+1}=\mathcal{T}V_k$를 끼워 확인한다.

$$
\begin{aligned}
\lVert\mathcal{T}U-U\rVert_\infty
&\le\lVert\mathcal{T}U-\mathcal{T}V_k\rVert_\infty+\lVert V_{k+1}-U\rVert_\infty\\
&\le\gamma\,\lVert U-V_k\rVert_\infty+\lVert V_{k+1}-U\rVert_\infty\to0
\end{aligned}
$$

수렴 속도는 $U=\mathcal{T}U$에 식 (6)을 $k$번 써서 얻는다.

$$
\lVert V_k-U\rVert_\infty\le\gamma^k\,\lVert V_0-U\rVert_\infty
\tag{7}
$$

앞 표의 마지막 열이 이 상계다. 처음 오차를 $1/100$로 줄이는 것을 보장하려면 $\gamma^k\le0.01$이어야 한다. $\gamma=0.8$이면 21번, $\gamma=0.99$이면 459번이다. 할인율이 1에 가까울수록 보장되는 속도가 느려진다.

### 고정점이 정말 최적 가치인가

$\mathcal{T}$의 유일한 고정점 $U$가 $V^\ast$와 같다는 것을 보인다. 두 가지 성질을 쓴다. 첫째, 확률이 음이 아니므로 모든 상태에서 $V\le W$이면 $\mathcal{T}^\pi V\le\mathcal{T}^\pi W$이다(단조성). 둘째, 평균은 최댓값을 넘지 못하므로 $\mathcal{T}^\pi V\le\mathcal{T}V$이다.

임의의 정책 $\pi$에 대해 $U=\mathcal{T}U\ge\mathcal{T}^\pi U$이다. 양변에 $\mathcal{T}^\pi$를 거듭 적용하면 단조성에 따라 다음과 같다.

$$
U\ge\mathcal{T}^\pi U\ge(\mathcal{T}^\pi)^2U\ge\cdots\to V^\pi
$$

극한이 $V^\pi$인 이유는 $V^\pi$가 식 (3)의 해, 곧 $\mathcal{T}^\pi$의 유일한 고정점이기 때문이다. 따라서 $U$는 모든 정책의 가치 이상이다.

반대로 $U$에 대해 대괄호 안을 최대로 만드는 행동을 고르는 정책을 $\pi_U$라 하자. 정의에 따라 $\mathcal{T}^{\pi_U}U=\mathcal{T}U=U$이므로 $U$는 $\mathcal{T}^{\pi_U}$의 고정점이고, 유일성에 따라 $U=V^{\pi_U}$이다. 모든 정책의 상계가 한 정책의 가치로 달성되었으므로 $U=V^\ast$이다. 결정론적 정책 $\pi_U$ 하나가 모든 상태에서 동시에 최적이라는 것도 함께 증명되었다.

여기서 비교한 정책은 현재 상태만 보고 시각에 따라 바뀌지 않는 정책이다. 과거 전체를 보고 행동하는 정책까지 넓혀도 최적 가치가 같다는 사실은 Puterman의 책에서 다룬다.

## 정책 개선 정리와 정책 반복

모든 칸에서 정지하는 정책 $\pi_0$의 가치는 $(10,4,4)$이다. 칸 3에서 이번 한 번만 전진하고 다시 $\pi_0$로 돌아가면 $Q^{\pi_0}(3,\text{전진})=12+0.2\cdot4=12.8$로 4보다 크다. 그렇다면 칸 3에 있을 때마다 전진하도록 정책을 바꾸면 어떨까. 한 번 바꾼 이득은 확인했지만 매번 바꿔도 이득이라는 보장은 따로 증명해야 한다.

**정책 개선 정리**: 모든 상태에서 $\sum_a\pi'(a\mid s)Q^\pi(s,a)\ge V^\pi(s)$이면 모든 상태에서 $V^{\pi'}(s)\ge V^\pi(s)$이다.

식 (2)에 따라 가정의 왼쪽은 $(\mathcal{T}^{\pi'}V^\pi)(s)$와 같다. 가정을 한 번 쓰고, 다음 상태의 $V^\pi(s_{t+1})$에 다시 가정을 쓴다.

$$
\begin{aligned}
V^\pi(s)
&\le\mathbb{E}_{\pi'}[r_t+\gamma V^\pi(s_{t+1})\mid s_t=s]
&&\text{(가정)}\\
&\le\mathbb{E}_{\pi'}[r_t+\gamma r_{t+1}+\gamma^2V^\pi(s_{t+2})\mid s_t=s]
&&\text{(}s_{t+1}\text{에 적용)}\\
&\le\cdots\\
&\le\mathbb{E}_{\pi'}\Big[\sum_{k=0}^{n-1}\gamma^kr_{t+k}
+\gamma^nV^\pi(s_{t+n})\,\Big\vert\,s_t=s\Big]
&&\text{(}n\text{번 적용)}
\end{aligned}
$$

$\vert V^\pi\vert\le r_{\max}/(1-\gamma)$이므로 마지막 항은 $n\to\infty$에서 0으로 간다. 남는 것은 $\pi'$를 계속 따른 수익의 기댓값, 곧 $V^{\pi'}(s)$이다. 연산자로 쓰면 $V^\pi\le\mathcal{T}^{\pi'}V^\pi\le(\mathcal{T}^{\pi'})^2V^\pi\le\cdots\to V^{\pi'}$이다.

이 사슬에서 $V^{\pi'}\ge\mathcal{T}^{\pi'}V^\pi\ge V^\pi$도 읽을 수 있다. 어떤 상태에서 가정의 부등호가 엄격하면 그 상태의 가치도 엄격하게 커진다. 칸 3에서는 $V^{\pi'}(3)=15\ge12.8>4$이다. 한 번 바꾼 값 12.8보다 매번 바꾼 값 15가 더 크다.

$Q^\pi(s,a)$를 최대로 만드는 행동을 고르는 탐욕(greedy) 정책은 가정을 만족한다. 식 (1)에서 $V^\pi(s)$는 $Q^\pi(s,\cdot)$의 평균이고 최댓값은 평균 이상이다. 그래서 다음 두 단계를 되풀이하는 **정책 반복**이 가능하다.

1. 평가: 현재 정책의 $V^\pi$를 선형계로 푼다.
2. 개선: 각 상태에서 $Q^\pi(s,a)$가 현재 행동보다 엄격하게 큰 행동이 있으면 가장 큰 것으로 바꾼다. 어느 상태도 바뀌지 않으면 끝낸다.

### 유한 번에 끝나는 이유

결정론적 정책에서 시작한다. 어느 상태도 바뀌지 않았다면 모든 $s$에서 $V^\pi(s)=\max_aQ^\pi(s,a)$이다. 식 (2)를 넣으면 $V^\pi=\mathcal{T}V^\pi$이고, 고정점은 하나뿐이므로 $V^\pi=V^\ast$이다. 멈췄다면 최적이다.

바뀐 상태가 있다면 가치는 모든 상태에서 줄지 않고 적어도 한 상태에서 엄격하게 커진다. 그러므로 지나온 정책으로 되돌아갈 수 없다. 결정론적 정책은 $\vert\mathcal{A}\vert^{\vert\mathcal{S}\vert}$개로 유한하므로 반복은 그 횟수 안에 끝난다.

세 칸의 예에서 $\pi_0$부터 따라가 본다. 정지의 $Q$ 값은 언제나 $(10,4,4)$이다. 전진의 $Q$ 값은 칸 1과 2에서 $0.2V(s)+0.6V(s+1)$, 칸 3에서 $12+0.2V(3)$이다.

| 반복 | 정책 (칸 1, 2, 3) | $V^\pi$ | 전진의 $Q^\pi$ | 바뀌는 칸 |
|---|---|---|---|---|
| 0 | 정지, 정지, 정지 | 10, 4, 4 | 4.4, 3.2, 12.8 | 3 |
| 1 | 정지, 정지, 전진 | 10, 4, 15 | 4.4, 9.8, 15 | 2 |
| 2 | 정지, 전진, 전진 | 10, 11.25, 15 | 8.75, 11.25, 15 | 없음 |

여덟 개의 결정론적 정책 가운데 셋만 평가하고 끝났다. 칸 2의 전진 값은 처음에 3.2로 정지보다 낮았다가, 칸 3의 가치가 4에서 15로 오른 뒤 9.8이 되어 판단이 뒤집혔다. 개선 한 번으로는 부족하고 평가와 개선을 번갈아야 하는 이유다.

## 가치 반복은 언제 멈춰도 되는가

정책 반복은 매번 선형계를 푼다. **가치 반복**은 정책을 따로 두지 않고 최적 방정식의 오른쪽을 바로 되풀이한다.

$$
V_{k+1}(s)=\max_a\Big[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V_k(s')\Big]
$$

식 (7)에 따라 $V_k$는 어떤 $V_0$에서 시작해도 $V^\ast$로 간다. $V_0=0$에서 시작하면 첫 결과는 보상의 최댓값인 $(10,4,12)$이다. 두 번째는 다음과 같다.

$$
\begin{aligned}
V_2(1)&=\max(10,\;0.2\cdot10+0.6\cdot4)=\max(10,\,4.4)=10\\
V_2(2)&=\max(4,\;0.2\cdot4+0.6\cdot12)=\max(4,\,8)=8\\
V_2(3)&=\max(4,\;12+0.2\cdot12)=\max(4,\,14.4)=14.4
\end{aligned}
$$

이어서 계산한 값을 $V^\ast=(10,11.25,15)$와 비교한다. 변화량은 $\lVert V_k-V_{k-1}\rVert_\infty$이고, 상계는 바로 아래에서 유도한다.

| $k$ | $V_k$ (칸 1, 2, 3) | 변화량 | 실제 오차 | 오차 상계 |
|---|---|---|---|---|
| 1 | 10, 4, 12 | 12 | 7.25 | 48 |
| 2 | 10, 8, 14.4 | 4 | 3.25 | 16 |
| 3 | 10, 10.24, 14.88 | 2.24 | 1.01 | 8.96 |
| 4 | 10, 10.976, 14.976 | 0.736 | 0.274 | 2.944 |

중간의 $V_k$가 어떤 정책의 가치일 필요는 없다. 결정론적 정책에서 칸 3의 가치는 정지면 4, 전진이면 15인데 $V_2(3)=14.4$는 둘 다 아니다.

### 변화량으로 오차를 묶기

실제 문제에서는 $V^\ast$를 모르므로 실제 오차를 볼 수 없다. 볼 수 있는 것은 변화량이다. 둘을 잇는 부등식을 유도한다.

$$
\begin{aligned}
\lVert V_{k+1}-V^\ast\rVert_\infty
&=\lVert\mathcal{T}V_k-\mathcal{T}V^\ast\rVert_\infty
&&\text{(고정점)}\\
&\le\gamma\,\lVert V_k-V^\ast\rVert_\infty
&&\text{(축약)}\\
&\le\gamma\,\lVert V_k-V_{k+1}\rVert_\infty
+\gamma\,\lVert V_{k+1}-V^\ast\rVert_\infty
&&\text{(삼각부등식)}
\end{aligned}
$$

오른쪽 마지막 항을 왼쪽으로 옮기고 $1-\gamma>0$으로 나눈다.

$$
\lVert V_{k+1}-V^\ast\rVert_\infty
\le\frac{\gamma}{1-\gamma}\,\lVert V_{k+1}-V_k\rVert_\infty
\tag{8}
$$

$\gamma=0.8$이면 계수가 4다. $0<\gamma<1$에서 오차를 $\varepsilon$ 이하로 보장하려면 변화량이 $\varepsilon(1-\gamma)/\gamma$ 이하일 때 멈춘다. 변화량이 $\varepsilon$ 이하라고 바로 멈추면 안 된다. 상태가 하나이고 매번 보상 1을 받으며 제자리로 돌아오는 문제에서 $V_0=0$으로 시작하면 $V_k=(1-\gamma^k)/(1-\gamma)$이다. 변화량은 $\gamma^{k-1}$이고 오차는 $\gamma^k/(1-\gamma)$이므로 식 (8)이 등식이 된다. $\gamma=0.99$이면 오차가 변화량의 99배다.

### 멈춘 뒤 고른 정책의 손해

최종적으로 쓰는 것은 $V_{k+1}$에 대한 탐욕 정책 $\pi$이다. 이 정책은 $\mathcal{T}^\pi V_{k+1}=\mathcal{T}V_{k+1}$을 만족한다. 실제 가치 $V^\pi$와 $V_{k+1}$의 차이를 먼저 묶는다.

$$
\begin{aligned}
\lVert V^\pi-V_{k+1}\rVert_\infty
&\le\lVert\mathcal{T}^\pi V^\pi-\mathcal{T}^\pi V_{k+1}\rVert_\infty
+\lVert\mathcal{T}V_{k+1}-\mathcal{T}V_k\rVert_\infty\\
&\le\gamma\,\lVert V^\pi-V_{k+1}\rVert_\infty
+\gamma\,\lVert V_{k+1}-V_k\rVert_\infty
\end{aligned}
$$

첫 줄은 $V^\pi=\mathcal{T}^\pi V^\pi$와 $V_{k+1}=\mathcal{T}V_k$를 쓰고 $\mathcal{T}^\pi V_{k+1}=\mathcal{T}V_{k+1}$을 끼운 삼각부등식이다. 둘째 줄은 식 (6)이다. 첫 항을 왼쪽으로 옮기면 $\lVert V^\pi-V_{k+1}\rVert_\infty$도 식 (8)과 같은 상계를 가진다. 두 상계를 더하면 정책의 손해가 나온다.

$$
\lVert V^\ast-V^\pi\rVert_\infty
\le\frac{2\gamma}{1-\gamma}\,\lVert V_{k+1}-V_k\rVert_\infty
\tag{9}
$$

이 값은 최악의 경우에 대한 보장이라 실제 손해는 훨씬 작을 수 있다. 표의 $V_1=(10,4,12)$는 오차가 7.25나 되지만, 이 값으로 계산한 전진의 값은 $(4.4,\,8,\,14.4)$이다. 정지의 값 $(10,4,4)$와 비교하면 정지, 전진, 전진이 뽑히고 이는 이미 최적 정책이다. 행동 사이의 순서만 맞으면 가치가 부정확해도 정책은 맞다.

다음 코드는 선형계로 푼 정책 가치를 실제 상금으로 굴린 표본 평균과 비교하고, 가치 반복의 결과를 여덟 정책의 전수 비교와 맞춰 본다.

```python
import itertools
import numpy as np

gamma, p, goal = 0.8, 0.75, 16.0
prize = np.array([10.0, 4.0, 4.0])      # 칸 1, 2, 3의 정지 상금
idx = np.arange(3)
P = np.zeros((2, 3, 3))                 # P[행동, s, s'], 0은 정지, 1은 전진
for s in range(3):
    P[1, s, s] = 1 - p
    if s < 2:
        P[1, s, s + 1] = p
r = np.array([prize, [0.0, 0.0, p * goal]])

def solve(pi):                          # (I - gamma P) v = r
    pi = np.asarray(pi)
    return np.linalg.solve(np.eye(3) - gamma * P[pi, idx], r[pi, idx])

def rollout(s, rng):                    # 항상 전진하며 실제 상금 16을 할인
    discount = 1.0
    while True:
        if rng.random() < p:
            if s == 2:
                return discount * goal
            s += 1
        discount *= gamma

rng = np.random.default_rng(0)
G = np.array([[rollout(s, rng) for _ in range(50_000)] for s in range(3)])

v, gap = np.zeros(3), np.inf
while gap > 1e-3:                       # 가치 반복
    new = (r + gamma * P @ v).max(axis=0)
    gap, v = np.abs(new - v).max(), new
policies = itertools.product((0, 1), repeat=3)
best = np.max([solve(pi) for pi in policies], axis=0)

np.set_printoptions(precision=4, suppress=True)
print("항상 전진, 선형계   :", solve((1, 1, 1)))
print("항상 전진, 표본 평균:", G.mean(axis=1))
print("표본 평균의 표준오차:", G.std(axis=1) / np.sqrt(G.shape[1]))
print("가치 반복           :", v)
print("정책 8개 중 최댓값  :", best)
print("실제 오차, 상계     :", np.abs(v - best).max(), gamma / (1 - gamma) * gap)
```

```text
항상 전진, 선형계   : [ 8.4375 11.25   15.    ]
항상 전진, 표본 평균: [ 8.4459 11.2492 14.9829]
표본 평균의 표준오차: [0.0083 0.009  0.0085]
가치 반복           : [10.     11.2498 15.    ]
정책 8개 중 최댓값  : [10.   11.25 15.  ]
실제 오차, 상계     : 0.00020287999999979434 0.00278527999999767
```

첫 두 줄은 표본 오차 안에서 일치한다. 가치 반복의 결과와 전수 비교의 차이는 마지막 줄의 상계를 넘지 않는다.

## 전제가 어긋나면 달라지는 결과

### 전이 확률을 알아야 한다

지금까지의 모든 갱신은 $P(s'\mid s,a)$와 $r(s,a)$를 모든 상태와 행동에 대해 안다고 가정했다. 이렇게 모델이 있는 상태에서 벨만 방정식을 푸는 방법을 동적 계획법이라 한다. 모델이 틀리면 계산이 정확해도 답이 틀린다.

세 칸의 예에서 전진이 언제나 성공한다고 잘못 믿었다고 하자. 그러면 $V(3)=16$, $V(2)=0.8\cdot16=12.8$이고 칸 1의 전진 값은 $0.8\cdot12.8=10.24$이다. 정지 상금 10보다 크므로 칸 1에서도 전진을 고른다. 실제 성공 확률은 $3/4$이므로 이 정책이 칸 1에서 실제로 얻는 가치는 8.4375이고, 정지했을 때보다 1.5625를 잃는다.

$V^\ast$를 알아도 모델이 없으면 행동을 고를 수 없다. 행동을 비교하려면 식 (4)의 대괄호를 계산해야 하고 거기에 $P$가 들어 있다. $Q^\ast$를 알면 $\arg\max_aQ^\ast(s,a)$만 보면 된다. 모델이 없는 방법이 $Q$를 자주 배우는 이유다.

표본만 있을 때 길이 열리는 곳도 벨만 방정식에서 보인다. 식 (3)의 오른쪽은 기댓값이므로 $a_t\sim\pi$로 얻은 표본 $r_t+\gamma V(s_{t+1})$의 평균으로 추정할 수 있다. 이것이 [몬테카를로와 TD: 표본으로 가치 추정하기](/posts/math-rl-monte-carlo-td/)의 출발점이다. 식 (5)는 $\max$가 기댓값 안쪽에 있어 역시 전이 표본으로 추정할 수 있고, [탐험과 이용, SARSA와 Q-learning](/posts/math-rl-q-learning/)으로 이어진다. 식 (4)는 $\max$가 기댓값 바깥에 있어 표본 하나로 바꿔 넣을 수 없다.

상태의 수도 제약이다. 밀집된 전이에서 가치 반복 한 번의 계산량은 $\vert\mathcal{S}\vert^2\vert\mathcal{A}\vert$에 비례하고, 모든 상태의 값을 표로 들고 있어야 한다. 표를 신경망으로 바꾸면 γ-축약의 보장을 그대로 쓸 수 없는데, 이 문제는 [함수 근사와 DQN: 부트스트랩이 발산하는 조건](/posts/math-rl-dqn/)에서 다룬다.

### 종료, 할인율, 동점, 갱신 순서

- **종료 상태의 가치는 0이다.** 구현에서 에피소드가 끝난 뒤의 다음 상태에 새 에피소드의 첫 상태를 넣고 그 가치를 더하는 실수가 생긴다. 세 칸의 예에서 종료 뒤의 가치를 10으로 두면 항상 전진하는 정책의 칸 3은 $V=12+0.2V+0.6\cdot10$에서 15가 아니라 22.5가 된다.
- **첫 보상에는 할인이 붙지 않는다.** Sutton과 Barto의 $R_{t+1}$은 이 글의 $r_t$와 같은 양이다. 첨자의 1을 보고 $\gamma$를 한 번 더 곱하면 항상 전진하는 정책의 칸 3은 15가 아니라 12가 된다.
- **$\gamma=1$이면 축약 논증이 성립하지 않는다.** 보상 0으로 제자리에 머무는 상태에서 $\gamma=1$이면 식은 $V=V$가 되어 모든 수가 해다. 할인 없는 문제에서는 유한한 시간 안에 끝난다는 조건 같은 다른 근거가 필요하다.
- **동점이면 원래 행동을 유지한다.** 가치가 같은 두 정책이 있을 때 동점을 아무렇게나 깨면 "정책이 그대로인가"라는 종료 조건이 두 정책 사이를 오가며 충족되지 않을 수 있다. 엄격한 개선만 받아들이거나 가치의 변화로 판정한다.
- **제자리 갱신은 중간 값이 다르다.** 앞의 표는 $V_k$ 전체를 고정하고 $V_{k+1}$을 계산했다. 배열 하나를 칸 3, 2, 1 순서로 덮어쓰면 항상 전진하는 정책의 첫 훑기에서 이미 칸 1, 2, 3이 $(4.32,\,7.2,\,12)$가 된다. 갱신되는 성분마다 오차가 그때까지의 최대 오차의 $\gamma$배 이하이므로 극한은 같다.

## 리뷰에서 벨만 방정식을 만나는 자리

- [Transformers are Sample-Efficient World Models](/posts/transformers-are-sample-efficient-world-models/): 식 (4)에서 $\lambda=0$인 목표 $\hat r_t+\gamma(1-\hat d_t)V(\hat x_{t+1})$은 벨만 기대 방정식의 오른쪽을 표본 하나로 쓴 것이고, $(1-\hat d_t)$가 종료 상태의 가치를 0으로 만드는 역할을 한다.
- [Dream to Control](/posts/dream-to-control-learning-behaviors-by-latent-im/): $\mathrm{V}_\lambda(s_\tau)=r_\tau+\gamma\big((1-\lambda)v_\psi(s_{\tau+1})+\lambda\mathrm{V}_\lambda(s_{\tau+1})\big)$라는 역방향 재귀가 한 걸음을 떼어 내는 식과 같은 구조이며, 상상 지평 너머의 보상은 가치 모델 $v_\psi$가 대신한다.
- [π*0.6: a VLA That Learns From Experience](/posts/0-6-a-vla-that-learns-from-experience/): 가치 함수는 데이터를 모은 행동 정책의 가치, 곧 $V^\pi$를 몬테카를로로 추정한다. $N$걸음의 보상 합에 뒤쪽 가치를 더하고 현재 가치를 뺀 어드밴티지로 어떤 행동 쪽으로 정책을 개선할지 정한다.
- [Direct Preference Optimization](/posts/direct-preference-optimization-your-language-mod/): 식 (10)의 정규화 항 $\beta\log\sum_y\pi_{\mathrm{ref}}\exp(r_\phi/\beta)$는 기준 정책의 소프트 가치 함수로 해석된다. 응답 하나로 끝나는 문제라 다음 상태의 항이 없고, 최적 방정식의 $\max$ 자리에 로그-합-지수가 놓인 꼴이다. 이런 부드러운 최댓값은 [최대 엔트로피 강화학습과 SAC, 결정론적 정책 경사](/posts/math-rl-max-entropy/)에서 다룬다.

벨만 방정식에서 정책의 기울기로 넘어가는 유도는 [벨만 방정식에서 정책 경사, PPO, DPO까지](/posts/math-policy-gradient/)로 이어진다. 모델을 데이터에서 배워 그 안에서 가치를 계산하는 방법은 [월드 모델과 상상 속 학습: RSSM과 λ-수익](/posts/math-rl-world-models/)에 있다.

## 참고문헌

- Richard S. Sutton, Andrew G. Barto, *Reinforcement Learning: An Introduction, 2nd ed.*, MIT Press 2018. <https://openlibrary.org/books/OL27372328M>
- Martin L. Puterman, *Markov Decision Processes*, Wiley Series in Probability and Statistics 1994. <https://doi.org/10.1002/9780470316887>
