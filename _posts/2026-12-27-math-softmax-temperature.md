---
title: "소프트맥스와 온도, 교차 엔트로피의 기울기"
date: 2026-12-27 09:03:00 +0900
categories:
  - AI
  - Math
tags: [math, softmax, temperature, cross-entropy, knowledge-distillation, attention]
description: "소프트맥스를 엔트로피 정규화 최대화의 해로 유도하고 온도 극한, 야코비안, 교차 엔트로피 기울기 p-y, 증류의 τ², 어텐션의 √d, log-sum-exp까지 잇는다."
permalink: /posts/math-softmax-temperature/
math: true
---

트랜스포머의 어텐션(attention)은 질의와 키의 내적을 $\sqrt{d_k}$로 나눈 뒤 소프트맥스(softmax)에 넣는다.

$$
\operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}
$$

[Attention Is All You Need 리뷰](/posts/attention-is-all-you-need/)에서 이 배율은 소프트맥스가 기울기가 극히 작은 영역으로 밀려나는 것을 막는 장치로 나온다. 이 설명을 식으로 확인하려면 세 가지를 알아야 한다. 로짓(logit)을 상수로 나누면 분포가 어떻게 바뀌는가, 소프트맥스의 미분은 언제 0에 가까워지는가, 그 미분이 교차 엔트로피와 만나면 무엇이 남는가.

로짓을 나누는 상수를 **온도(temperature)** 라 하고 $\tau>0$으로 쓴다. Hinton 등과 Guo 등의 논문은 같은 양을 $T$로 적는다. 로짓은 성분이 모두 유한한 벡터 $\mathbf{z}\in\mathbb{R}^K$($K\ge 2$)이고, 소프트맥스는 다음과 같다.

$$
p_i=\frac{e^{z_i/\tau}}{\sum_{j=1}^{K}e^{z_j/\tau}}
\tag{1}
$$

지수함수는 양수이므로 분모는 0이 아니고 모든 $p_i$가 0보다 크다. 아래에서 로그를 취하거나 $p_i$로 나누는 계산은 이 성질에 기댄다.

## 엔트로피를 더한 선형 최대화의 해

확률벡터의 집합을 $\Delta=\{\mathbf{q}\in\mathbb{R}^K:\,q_i\ge 0,\ \sum_i q_i=1\}$로 둔다. 점수의 평균 $\sum_i q_iz_i$만 최대화하면 가장 큰 로짓에 확률을 전부 몰아주면 된다. 여기에 엔트로피를 $\tau$배로 더해 한곳에 몰리는 것을 억제한다.

$$
F(\mathbf{q})=\sum_i q_iz_i+\tau H(\mathbf{q}),
\qquad
H(\mathbf{q})=-\sum_i q_i\log q_i
\tag{2}
$$

$0\log 0=0$으로 약속한다. 먼저 모든 $q_i>0$인 내부에서 후보를 찾는다. 제약 $\sum_i q_i=1$에 승수 $\nu$를 붙여 $q_i$로 미분하고 0으로 둔다. 승수법의 일반론은 [라그랑주 쌍대와 KKT 조건](/posts/math-convex-duality/)에 있다.

$$
\begin{aligned}
0&=z_i-\tau(\log q_i+1)-\nu
&&\text{(정류 조건)}\\
\log q_i&=\frac{z_i}{\tau}-1-\frac{\nu}{\tau}
&&\text{($\tau>0$으로 나눔)}\\
q_i&=e^{z_i/\tau}\,e^{-1-\nu/\tau}
&&\text{(지수를 취함)}
\end{aligned}
$$

둘째 인수는 $i$와 무관한 상수다. 합이 1이라는 조건이 이 상수를 $1/\sum_j e^{z_j/\tau}$로 정하므로 후보는 식 (1)의 $\mathbf{p}$다.

정류 조건만으로는 경계까지 포함한 최댓값인지 알 수 없다. $Z=\sum_j e^{z_j/\tau}$로 두고 식 (1)에 로그를 취하면 $z_i=\tau\log p_i+\tau\log Z$다. 이것을 $F$에 대입한다.

$$
\begin{aligned}
F(\mathbf{q})
&=\sum_i q_i(\tau\log p_i+\tau\log Z)-\tau\sum_i q_i\log q_i
&&\text{($z_i$ 대입)}\\
&=\tau\log Z-\tau\sum_i q_i(\log q_i-\log p_i)
&&\text{($\textstyle\sum_i q_i=1$)}\\
&=\tau\log Z-\tau D_{\mathrm{KL}}(\mathbf{q}\,\Vert\,\mathbf{p})
&&\text{(KL의 정의)}
\end{aligned}
\tag{3}
$$

모든 $p_i>0$이므로 $\Delta$의 경계에서도 KL은 유한하다. [엔트로피와 KL 발산, 옌센 부등식](/posts/math-kl-divergence/)에서 보인 대로 $D_{\mathrm{KL}}\ge 0$이고 등호는 $\mathbf{q}=\mathbf{p}$일 때만 성립한다. 따라서 소프트맥스는 식 (2)의 유일한 최대점이고, 최댓값은 다음과 같다.

$$
\max_{\mathbf{q}\in\Delta}F(\mathbf{q})=\tau\log\sum_j e^{z_j/\tau}
\tag{4}
$$

온도의 역할도 여기서 보인다. $\tau$는 평균 점수와 엔트로피를 맞바꾸는 비율이다.

### 온도를 0과 무한대로 보내기

식 (1)의 분자와 분모에 같은 수 $e^{c/\tau}$를 곱해도 값은 변하지 않는다. 로짓 전체에 상수 $c$를 더해도 분포가 같다는 뜻이다. $c=-m$, $m=\max_j z_j$로 고른다.

$$
p_i=\frac{e^{(z_i-m)/\tau}}{\sum_j e^{(z_j-m)/\tau}}
$$

지수는 모두 0 이하이고, 최댓값을 갖는 성분에서만 0이다. 최댓값을 갖는 인덱스의 집합을 $M$, 그 개수를 $\lvert M\rvert$라 하자.

- $\tau\to 0^+$: $z_j<m$인 항은 $e^{-\infty}\to 0$이고 $z_j=m$인 항은 1이다. 그래서 $i\in M$이면 $p_i\to 1/\lvert M\rvert$, 아니면 $p_i\to 0$이다. 최댓값이 하나뿐일 때만 극한이 원-핫(one-hot)이다.
- $\tau\to\infty$: 모든 지수가 0으로 가므로 모든 항이 1이 되고 $p_i\to 1/K$다.

같은 식에서 분모는 1 이상 $K$ 이하다. $\tau\log$를 취하고 $m$을 더하면 식 (4)의 값이 최댓값과 얼마나 떨어져 있는지 나온다.

$$
m\le\tau\log\sum_j e^{z_j/\tau}\le m+\tau\log K
$$

두 성분의 비는 $p_i/p_j=e^{(z_i-z_j)/\tau}$다. 온도는 로그 확률비를 $1/\tau$배로 늘리거나 줄일 뿐 순서는 바꾸지 않는다. 확률 $\pi_i>0$이 먼저 있고 $z_i=\log\pi_i$로 두면 온도는 거듭제곱이 된다.

$$
\operatorname{softmax}(\log\boldsymbol{\pi}/\tau)_i
=\frac{\pi_i^{1/\tau}}{\sum_j\pi_j^{1/\tau}}
$$

로짓의 범위가 제한된 경우에는 온도가 분포의 뾰족함에 상한을 건다. 대조 학습처럼 길이 1로 정규화한 임베딩의 내적을 로짓으로 쓰면 $z_i\in[-1,1]$이다. 정답 하나가 $1$, 나머지 $K-1$개가 $-1$인 가장 유리한 경우에도 정답 확률은 $1/(1+(K-1)e^{-2/\tau})$에 그친다. $K=1000$, $\tau=1$이면 약 $0.0073$이다. 정규화한 유사도에 1보다 작은 온도를 함께 쓰는 이유 중 하나다.

### 온도가 오르면 엔트로피도 오른다

두 극한 사이에서 엔트로피가 단조롭게 변하는지도 확인할 수 있다. $\beta=1/\tau$, $A(\beta)=\log\sum_j e^{\beta z_j}$로 두면 $\log p_i=\beta z_i-A(\beta)$다. $\mathbb{E}_{\mathbf{p}}[z]=\sum_i p_iz_i$로 쓰고 차례로 미분한다.

$$
\begin{aligned}
A'(\beta)&=\frac{\sum_j z_je^{\beta z_j}}{\sum_j e^{\beta z_j}}
=\mathbb{E}_{\mathbf{p}}[z]
&&\text{(로그 미분)}\\
\frac{dp_i}{d\beta}&=p_i\frac{d\log p_i}{d\beta}
=p_i\big(z_i-\mathbb{E}_{\mathbf{p}}[z]\big)
&&\text{($p_i>0$)}\\
A''(\beta)&=\sum_i z_ip_i\big(z_i-\mathbb{E}_{\mathbf{p}}[z]\big)
=\operatorname{Var}_{\mathbf{p}}(z)
&&\text{(윗줄 대입)}
\end{aligned}
$$

엔트로피는 $H=-\sum_i p_i(\beta z_i-A)=A(\beta)-\beta A'(\beta)$다. 곱의 미분을 쓰면 $A'$이 소거된다.

$$
\begin{aligned}
\frac{dH}{d\beta}&=A'-A'-\beta A''=-\beta\operatorname{Var}_{\mathbf{p}}(z)\\
\frac{dH}{d\tau}&=\frac{dH}{d\beta}\cdot\left(-\frac{1}{\tau^2}\right)
=\frac{\operatorname{Var}_{\mathbf{p}}(z)}{\tau^3}\ge 0
\end{aligned}
$$

분산이 0인 경우는 모든 로짓이 같을 때뿐이다. 그 밖에는 온도를 올릴수록 엔트로피가 0보다 큰 속도로 증가한다.

## 야코비안 diag(p) − ppᵀ와 교차 엔트로피의 p − y

$p_i$를 직접 미분하면 몫의 미분이 나온다. $\log p_i=z_i/\tau-\log Z$를 거치면 계산이 짧다. $\delta_{ij}$는 $i=j$일 때 1, 아니면 0이다.

$$
\begin{aligned}
\frac{\partial\log Z}{\partial z_j}
&=\frac{1}{Z}\cdot\frac{1}{\tau}e^{z_j/\tau}=\frac{p_j}{\tau}
&&\text{(연쇄법칙)}\\
\frac{\partial\log p_i}{\partial z_j}
&=\frac{1}{\tau}(\delta_{ij}-p_j)
&&\text{(두 항의 차)}\\
\frac{\partial p_i}{\partial z_j}
&=p_i\frac{\partial\log p_i}{\partial z_j}
=\frac{1}{\tau}(p_i\delta_{ij}-p_ip_j)
&&\text{($p_i$를 곱함)}
\end{aligned}
$$

행렬로 모으면 다음과 같다.

$$
\mathbf{J}=\frac{\partial\mathbf{p}}{\partial\mathbf{z}}
=\frac{1}{\tau}\big(\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top\big)
\tag{5}
$$

첫 줄에 $\tau$를 곱하면 $\nabla_{\mathbf{z}}(\tau\log Z)=\mathbf{p}$다. 식 (4)의 최댓값을 로짓으로 미분하면 소프트맥스가 나오고, 한 번 더 미분하면 $\mathbf{J}$가 나온다. $\mathbf{J}$의 성질은 임의의 $\mathbf{u}\in\mathbb{R}^K$에 대한 이차형식에서 읽을 수 있다.

$$
\mathbf{u}^\top\mathbf{J}\mathbf{u}
=\frac{1}{\tau}\Big(\sum_i p_iu_i^2-\big(\sum_i p_iu_i\big)^2\Big)
=\frac{1}{\tau}\operatorname{Var}_{\mathbf{p}}(u)\ge 0
$$

$\mathbf{J}$는 대칭인 양의 준정부호 행렬이고, 따라서 $\tau\log Z$는 $\mathbf{z}$에 대해 볼록하다. 모든 $p_i>0$이므로 분산이 0이 되는 방향은 $\mathbf{u}\propto\mathbf{1}$뿐이다. 랭크는 $K-1$이고, 빠진 한 방향은 로짓 전체에 상수를 더하는 방향이다.

$\mathbf{J}$의 성분은 $p_i(1-p_i)$와 $-p_ip_j$를 $\tau$로 나눈 값이다. $\tau$를 고정한 채 $\mathbf{p}$가 원-핫에 가까워지면 모든 성분이 0으로 간다. 이 상태를 포화(saturation)라 한다.

### 로짓으로 미분한 교차 엔트로피

목표 분포 $\mathbf{y}$가 $\sum_i y_i=1$, $y_i\ge 0$을 만족하고 $\mathbf{z}$에 의존하지 않는다고 하자. 원-핫 라벨과 부드러운 라벨을 모두 포함한다. 손실 $L=-\sum_i y_i\log p_i$를 미분할 때는 위의 둘째 줄만 있으면 된다.

$$
\begin{aligned}
\frac{\partial L}{\partial z_j}
&=-\sum_i y_i\cdot\frac{1}{\tau}(\delta_{ij}-p_j)
&&\text{(로그 미분 대입)}\\
&=\frac{1}{\tau}\Big(-y_j+p_j\sum_i y_i\Big)
&&\text{(합을 나눔)}\\
&=\frac{1}{\tau}(p_j-y_j)
&&\text{($\textstyle\sum_i y_i=1$)}
\end{aligned}
\tag{6}
$$

$\tau=1$이면 기울기는 $\mathbf{p}-\mathbf{y}$다. $\log$의 미분에서 나온 $1/p_i$가 야코비안의 $p_i$를 지웠기 때문에 포화의 영향이 남지 않는다.

제곱오차와 비교하면 차이가 분명하다. $\frac12\lVert\mathbf{p}-\mathbf{y}\rVert^2$의 기울기는 $\mathbf{J}(\mathbf{p}-\mathbf{y})$여서 야코비안이 그대로 남는다. $\mathbf{z}=(10,0)$, $\mathbf{y}=(0,1)$, $\tau=1$로 크게 틀린 예측을 놓아 보자. 교차 엔트로피의 기울기는 약 $(1,-1)$이다. 제곱오차의 기울기는 $2p_1^2p_2\,(1,-1)$이고 $2p_1^2p_2\approx 9.08\times 10^{-5}$다. 틀렸는데도 거의 움직이지 않는다.

식 (6)을 한 번 더 미분하면 $\mathbf{J}/\tau$이므로 손실은 로짓에 대해 볼록하다. 로짓이 신경망의 출력이면 매개변수에 대한 볼록성까지 따라오지는 않는다.

### 온도 하나를 검증 데이터에 맞추기

학습이 끝난 모델의 로짓을 고정하고 온도만 조절하면 정확도를 유지한 채 확신의 정도를 바꿀 수 있다. Guo 등이 다룬 temperature scaling은 이 스칼라 하나를 검증 집합의 음의 로그우도로 정한다. 정답 클래스가 $y$인 표본 하나의 손실을 $\beta=1/\tau$로 쓰면 $L(\beta)=A(\beta)-\beta z_y$이고, 앞 절의 $A'$과 $A''$을 그대로 쓸 수 있다.

$$
\frac{dL}{d\beta}=\mathbb{E}_{\mathbf{p}}[z]-z_y,
\qquad
\frac{d^2L}{d\beta^2}=\operatorname{Var}_{\mathbf{p}}(z)\ge 0
$$

손실은 $\beta$에 대해 볼록하다. 최적 온도에서는 검증 집합에서 평균한 정답 로짓과 평균한 $\mathbb{E}_{\mathbf{p}}[z]$가 같다. 유한한 최소점이 없는 경우도 있다. 모든 검증 표본에서 정답 로짓이 유일한 최댓값이면 도함수가 계속 음수여서 $\beta$를 키울수록 손실이 줄어든다.

## 증류 손실에 τ²를 곱하는 이유

지식 증류(knowledge distillation)는 교사 로짓 $\mathbf{v}$로 만든 분포를 학생의 목표로 쓴다. 교사와 학생에 같은 온도를 적용한다.

$$
\mathbf{r}=\operatorname{softmax}(\mathbf{v}/\tau),\qquad
\mathbf{p}=\operatorname{softmax}(\mathbf{z}/\tau),\qquad
C=-\sum_i r_i\log p_i
$$

$\mathbf{r}$은 $\mathbf{z}$와 무관하고 합이 1이므로 식 (6)을 그대로 쓸 수 있다. $\partial C/\partial z_i=(p_i-r_i)/\tau$이고 여기까지는 근사가 없다. $1/\tau$가 하나 더 나오는 곳은 $p_i-r_i$다. $\mathbf{z}$를 고정하고 $\tau\to\infty$로 보내며 전개한다. $\bar z=\frac1K\sum_j z_j$다.

$$
\begin{aligned}
e^{z_i/\tau}&=1+\frac{z_i}{\tau}+O(\tau^{-2})
&&\text{(테일러 전개)}\\
\sum_j e^{z_j/\tau}&=K\Big(1+\frac{\bar z}{\tau}+O(\tau^{-2})\Big)
&&\text{($j$로 합)}\\
p_i&=\frac1K\Big(1+\frac{z_i}{\tau}\Big)\Big(1-\frac{\bar z}{\tau}\Big)+O(\tau^{-2})
&&\text{($\tfrac{1}{1+x}\approx 1-x$)}\\
&=\frac1K+\frac{z_i-\bar z}{K\tau}+O(\tau^{-2})
&&\text{(곱을 전개)}
\end{aligned}
$$

교사도 같은 꼴이다. 두 식을 빼면 $1/K$이 소거된다. 결과를 $\tau$로 나누면 기울기가 된다.

$$
\frac{\partial C}{\partial z_i}
=\frac{1}{K\tau^2}\big[(z_i-\bar z)-(v_i-\bar v)\big]+O(\tau^{-3})
\tag{7}
$$

$1/\tau$ 하나는 연쇄법칙에서, 다른 하나는 두 분포가 함께 균등분포로 다가가는 데서 나온다. 그래서 손실에 $\tau^2$을 곱하면 기울기가 0이 아닌 극한을 갖는다. 그 극한은 평균을 뺀 로짓끼리의 제곱오차 $\frac{1}{2K}\sum_i[(z_i-\bar z)-(v_i-\bar v)]^2$의 기울기와 같다. Hinton 등의 논문은 로짓의 평균이 0이라는 가정 아래 같은 결론을 적는다.

실제 라벨과 함께 쓰는 손실은 $0\le w\le 1$에 대해 다음 꼴이 된다. $\mathrm{CE}(\mathbf{y},\mathbf{p})=-\sum_i y_i\log p_i$다.

$$
\begin{aligned}
L&=(1-w)\,\mathrm{CE}\big(\mathbf{y},\operatorname{softmax}(\mathbf{z})\big)\\
&\quad+w\,\tau^2\,\mathrm{CE}\big(\mathbf{r},\operatorname{softmax}(\mathbf{z}/\tau)\big)
\end{aligned}
$$

첫 항에는 온도가 없으므로 기울기의 크기가 $\tau$와 무관하다. 둘째 항에 $\tau^2$이 없으면 온도를 2에서 10으로 바꾸는 것만으로 증류 항의 비중이 25분의 1 가까이 줄고, 온도의 효과와 가중치의 효과가 섞인다.

$\tau^2$은 고온에서의 배율이다. 유한한 온도에서 $\tau^2C$의 기울기는 정확히 $\tau(\mathbf{p}-\mathbf{r})$이고, 각 성분의 크기는 $\tau$를 넘지 못한다. 온도가 1보다 많이 낮으면 이 배율은 오히려 증류 항을 줄인다. $C$ 대신 $D_{\mathrm{KL}}(\mathbf{r}\,\Vert\,\mathbf{p})$를 써도 기울기는 같다. 둘의 차이인 $H(\mathbf{r})$이 $\mathbf{z}$와 무관하기 때문이다.

## 어텐션 점수를 √d로 나누면 맞춰지는 것

이 절에서 $\mathbf{q}\in\mathbb{R}^d$는 질의 벡터, $\mathbf{k}_1,\dots,\mathbf{k}_n\in\mathbb{R}^d$는 키 벡터다. 모든 성분이 서로 독립이고 평균 0, 분산 1이라고 가정한다. 점수 $s_j=\mathbf{q}^\top\mathbf{k}_j$의 평균은 0이고, 두 점수의 곱의 기댓값은 다음과 같다.

$$
\begin{aligned}
\mathbb{E}[s_js_l]
&=\sum_{a,b}\mathbb{E}[q_aq_b]\,\mathbb{E}[k_{ja}k_{lb}]
&&\text{(질의·키 독립)}\\
&=\sum_a\mathbb{E}[k_{ja}k_{la}]
&&\text{($\mathbb{E}[q_aq_b]=\delta_{ab}$)}\\
&=d\,\delta_{jl}
&&\text{(키끼리 독립)}
\end{aligned}
$$

점수 하나의 분산은 $d$이고 서로 다른 키의 점수는 상관이 없다. 다만 같은 $\mathbf{q}$를 공유하므로 독립이라고 할 수는 없다. 소프트맥스가 보는 것은 점수의 차이다. 그 분산은 $\operatorname{Var}(s_j-s_l)=d+d=2d$다. 온도 $\tau$에서 로그 확률비 $\log(p_j/p_l)=(s_j-s_l)/\tau$의 표준편차는 $\sqrt{2d}/\tau$가 된다.

$d=64$에서 배율이 없으면($\tau=1$) 이 값은 $\sqrt{128}\approx 11.3$이다. 로그 확률비가 표준편차 하나만큼이면 두 키의 확률은 $e^{\sqrt{128}}\approx 8.2\times 10^4$배 차이 난다. $\tau=\sqrt d$로 나누면 표준편차는 $d$와 무관하게 $\sqrt2\approx 1.41$이고, 같은 기준의 확률비는 $e^{\sqrt2}\approx 4.11$이다. 분산이 1인 점수 $s_j/\sqrt d$를 기준으로 보면, 배율이 없는 어텐션은 온도 $1/\sqrt d$로 소프트맥스를 취하는 것과 같다. $d$가 커질수록 앞에서 본 $\tau\to 0^+$ 극한에 다가간다.

가장 큰 점수가 하나뿐이면 이 극한에서는 $\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$이 0에 가까워져 질의와 키로 돌아가는 기울기도 작아진다. $\tau=\sqrt d$에서는 식 (5)에 $1/\sqrt d$가 붙지만 이것이 기울기를 없애지는 않는다. 질의에 대한 미분은 키를 행으로 쌓은 $\mathbf{K}\in\mathbb{R}^{n\times d}$를 써서 다음과 같이 적는다.

$$
\frac{\partial\mathbf{p}}{\partial\mathbf{q}}
=\frac{1}{\sqrt d}\big(\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top\big)\mathbf{K}
$$

$\mathbb{E}\lVert\mathbf{k}_j\rVert^2=d$이므로 $\mathbf{K}$의 행 길이가 $\sqrt d$ 정도이고, 앞의 $1/\sqrt d$와 상쇄된다.

독립과 단위 분산은 초기 상태를 설명하는 가정이다. 학습된 질의와 키는 서로 상관되거나 길이가 달라질 수 있고, 그때 점수의 분산은 $d$가 아니다. $\sqrt d$는 출발점의 척도를 차원과 무관하게 맞춘다.

## log-sum-exp를 넘치지 않게 계산하기

식 (1)을 그대로 코드로 옮기면 $e^x$가 표현 범위를 벗어난다. 넘치는 경계는 float64에서 $x\approx 709.8$, float32에서 $88.7$, float16에서 $11.1$이다. $m=\max_j z_j$를 밖으로 빼면 이 문제가 사라진다.

$$
\begin{aligned}
\operatorname{lse}(\mathbf{z})=\log\sum_j e^{z_j}
&=\log\Big(e^{m}\sum_j e^{z_j-m}\Big)
&&\text{($e^m$을 묶음)}\\
&=m+\log\sum_j e^{z_j-m}
&&\text{(곱의 로그)}
\end{aligned}
\tag{8}
$$

남은 지수는 모두 0 이하이고 하나는 0이다. 로그 안의 합은 1 이상 $K$ 이하이므로 무한대도 0도 되지 않는다. $m$보다 훨씬 작은 항은 0으로 반올림되지만 합이 1 이상이어서 영향이 없다. 로짓이 모두 매우 작은 경우도 해결된다. $\mathbf{z}=(-1000,-1001)$을 그대로 계산하면 $\log 0$이 되고, 식 (8)로는 $-1000+\log(1+e^{-1})\approx-999.6867$이다.

로그 확률은 소프트맥스를 구한 뒤 로그를 취하지 말고 한 번에 계산한다.

$$
\log p_i=\frac{z_i}{\tau}-\operatorname{lse}\!\left(\frac{\mathbf{z}}{\tau}\right)
$$

$\mathbf{z}=(0,-800)$, $\tau=1$이면 $p_2=e^{-800}$은 float64에서 0이 되어 로그가 $-\infty$로 나온다. 위 식은 $-800$을 준다. 라벨이 $y$인 교차 엔트로피도 $\operatorname{lse}(\mathbf{z}/\tau)-z_y/\tau$로 계산하면 된다.

로짓을 여러 블록으로 나눠 처리할 때도 같은 이동을 쓴다. 블록 $b$의 최댓값을 $m_b$, 이동한 지수합을 $\ell_b=\sum_i e^{x^{(b)}_i-m_b}$라 하면, 전체 최댓값 $m=\max_b m_b$를 기준으로 옮긴 합은 다음과 같다.

$$
\ell=\sum_b e^{m_b-m}\,\ell_b,\qquad
\operatorname{lse}(\mathbf{x})=m+\log\ell
$$

$e^{x^{(b)}_i-m}=e^{m_b-m}e^{x^{(b)}_i-m_b}$에서 바로 나온다. 보정 계수 $e^{m_b-m}$은 1 이하라 넘치지 않는다. [FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/)은 이 두 스칼라만 넘겨서 소프트맥스를 블록 단위로 정확하게 계산한다.

## 로짓 (log 4, log 2, 0)으로 따라가기

$\mathbf{z}=(2\log 2,\ \log 2,\ 0)$으로 두면 $\tau=1$에서 $e^{z_i}$가 $4,2,1$이 되어 손으로 계산하기 쉽다.

| $\tau$ | $e^{z_i/\tau}$ | 합 $Z$ | $\mathbf{p}$ | $H(\mathbf{p})$ |
|---|---|---|---|---|
| $1/2$ | $16,\ 4,\ 1$ | $21$ | $(0.7619,\ 0.1905,\ 0.0476)$ | $0.6680$ |
| $1$ | $4,\ 2,\ 1$ | $7$ | $(0.5714,\ 0.2857,\ 0.1429)$ | $0.9557$ |
| $2$ | $2,\ 1.4142,\ 1$ | $4.4142$ | $(0.4531,\ 0.3204,\ 0.2265)$ | $1.0597$ |

엔트로피는 온도와 함께 오르고 상한은 $\log 3\approx 1.0986$이다.

$\tau=1$에서 식 (4)를 확인한다. 평균 점수는 $\frac47\cdot 2\log 2+\frac27\log 2=\frac{10}{7}\log 2\approx 0.9902$이고, 여기에 엔트로피 $0.9557$을 더하면 $1.9459=\log 7$이다. 균등분포를 넣으면 $\log 2+\log 3=\log 6\approx 1.7918$, 첫 성분에 전부 몰면 $2\log 2\approx 1.3863$으로 둘 다 작다. 균등분포와의 차이 $\log\frac76\approx 0.1542$가 식 (3)의 KL이다.

같은 온도에서 야코비안은 다음과 같다. 대각 성분은 $\frac47\cdot\frac37=\frac{12}{49}$처럼, 비대각 성분은 $-\frac47\cdot\frac27=-\frac{8}{49}$처럼 구한다.

$$
\mathbf{J}=\frac{1}{49}
\begin{pmatrix}
12&-8&-4\\
-8&10&-2\\
-4&-2&6
\end{pmatrix}
$$

각 행의 합은 0이다. 정답이 두 번째 클래스이면 손실은 $-\log\frac27=\log 3.5\approx 1.2528$이고, 기울기는 $\mathbf{p}-\mathbf{y}=(\frac47,-\frac57,\frac17)$이다.

증류는 교사 로짓을 $\mathbf{v}=(0,\ 2\log 2,\ 0)$으로 둔다. $\tau=2$에서 $e^{v_i/2}$는 $1,2,1$이므로 $\mathbf{r}=(0.25,0.5,0.25)$다. $\mathbf{p}-\mathbf{r}=(0.2031,-0.1796,-0.0235)$를 2로 나누면 기울기이고, 여기에 $\tau^2=4$를 곱한 값이 아래 표의 둘째 행이다.

| $\tau$ | 첫 성분의 $\partial C/\partial z_1$ | $\tau^2$을 곱한 기울기 |
|---|---|---|
| $1$ | $0.4048$ | $(0.4048,\ -0.3810,\ -0.0238)$ |
| $2$ | $0.1015$ | $(0.4062,\ -0.3592,\ -0.0469)$ |
| $10$ | $0.0039$ | $(0.3909,\ -0.3202,\ -0.0708)$ |
| $\infty$ | $0$ | $(0.3851,\ -0.3081,\ -0.0770)$ |

마지막 행은 식 (7)에서 온다. $\mathbf{z}-\mathbf{v}=(2,-1,0)\log 2$의 평균은 $\frac13\log 2$이고, 평균을 빼면 $(\frac53,-\frac43,-\frac13)\log 2$다. 이것을 $K=3$으로 나눈 값이다. 배율이 없는 기울기는 온도 10에서 100분의 1 수준으로 줄지만, $\tau^2$을 곱한 값은 같은 크기를 유지한다.

아래 코드는 유도한 식을 다른 방법과 비교한다. 소프트맥스는 제약 최적화의 수치해와, 야코비안과 기울기는 중앙차분과, 점수의 분산은 표본과 맞춰 본다.

```python
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

def softmax(z, tau=1.0):
    a = np.asarray(z) / tau
    e = np.exp(a - a.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def num_jac(f, x, h=1e-5):  # 중앙차분. 마지막 축이 미분 방향
    cols = [(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(x.size)]
    return np.stack(cols, axis=-1)

def ce(a, target, t):  # 합이 1인 목표와 softmax(a/t)의 교차 엔트로피
    return logsumexp(a / t) - target @ a / t

z = np.array([2 * np.log(2), np.log(2), 0.0])  # 학생 로짓
v = np.array([0.0, 2 * np.log(2), 0.0])        # 교사 로짓
tau, p = 2.0, softmax(z, 2.0)

neg_F = lambda q: -(q @ z) + tau * np.sum(q * np.log(q))
opt = minimize(neg_F, np.full(3, 1 / 3), method="SLSQP", bounds=[(1e-6, 1)] * 3,
               constraints={"type": "eq", "fun": lambda q: q.sum() - 1},
               options={"ftol": 1e-12})
print("최대화 해와 softmax의 차이:", np.abs(opt.x - p).max())

J = (np.diag(p) - np.outer(p, p)) / tau
print("야코비안과 중앙차분의 차이:", np.abs(J - num_jac(lambda a: softmax(a, tau), z)).max())

y = np.array([0.0, 1.0, 0.0])
print("p-y와 중앙차분의 차이:", np.abs(softmax(z) - y - num_jac(lambda a: ce(a, y, 1.0), z)).max())

t, r = 100.0, softmax(v, 100.0)
g = t**2 * num_jac(lambda a: ce(a, r, t), z)
limit = ((z - z.mean()) - (v - v.mean())) / 3
print("tau=100의 tau^2배 기울기, 극한:", g.round(4), limit.round(4))

rng, d = np.random.default_rng(0), 64
q, k = rng.standard_normal((5000, d)), rng.standard_normal((5000, 10, d))
s = np.einsum("bd,bnd->bn", q, k)
spread = [np.mean(1 - (softmax(s, c) ** 2).sum(-1)) for c in (1.0, d**0.5)]
print("Var(s)/d, 평균 1-sum p^2 (tau=1, sqrt d):", round(s.var() / d, 3), np.round(spread, 3))

big = np.array([1000.0, 999.0])
with np.errstate(over="ignore"):
    naive = np.log(np.exp(big).sum())
print("lse 직접 계산, 최댓값 이동:", naive, big.max() + np.log(np.exp(big - big.max()).sum()))
```

```text
최대화 해와 softmax의 차이: 1.0608867839767555e-08
야코비안과 중앙차분의 차이: 3.2284869222465318e-12
p-y와 중앙차분의 차이: 1.0087708446349097e-11
tau=100의 tau^2배 기울기, 극한: [ 0.3857 -0.3093 -0.0764] [ 0.3851 -0.3081 -0.077 ]
Var(s)/d, 평균 1-sum p^2 (tau=1, sqrt d): 1.008 [0.186 0.805]
lse 직접 계산, 최댓값 이동: inf 1000.3132616875182
```

앞의 세 줄은 최적화와 차분의 오차 수준이어야 한다. 넷째 줄의 두 벡터는 $1/\tau$ 차수의 차이만 남는다. 다섯째 줄의 $1-\sum_i p_i^2$은 $\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$의 대각합이다. 배율이 없는 쪽이 더 작으며, 이것이 포화의 크기를 보여 준다. 마지막 줄에서 직접 계산은 넘치고 식 (8)은 유한한 값을 준다.

## 온도와 로짓을 섞어 쓸 때 어긋나는 곳

- **온도와 역온도.** 식 (1)은 로짓을 $\tau$로 나눈다. 구현이 배율 $\beta=1/\tau$를 곱하는 방식이면 값을 키울수록 분포가 뾰족해진다. 온도 0.07은 배율 약 14.3과 같다.
- **소프트맥스를 두 번 적용하기.** 로짓을 받는 손실 함수에 이미 정규화한 확률을 넣으면 로그 확률비가 1을 넘지 못한다. $K=10$에서 정답에 확률 1을 준 완벽한 예측도 손실이 $\log(1+9e^{-1})\approx 1.461$에서 멈춘다. 로그 확률을 넣는 것은 괜찮다. $\operatorname{softmax}(\log\mathbf{p})=\mathbf{p}$이기 때문이다.
- **무엇으로 미분했는가.** $\mathbf{p}-\mathbf{y}$는 로짓에 대한 기울기다. 확률을 자유 변수로 보고 미분하면 $-y_i/p_i$이고, 여기에 $\mathbf{J}$를 곱해야 $\mathbf{p}-\mathbf{y}$가 된다. 이때 비대각 성분을 버리고 $p_i(1-p_i)$만 곱하면 원-핫 라벨에서 정답이 아닌 로짓의 기울기가 모두 0이 된다.
- **합이 1이 아닌 목표.** 식 (6)의 마지막 줄은 $\sum_i y_i=1$을 썼다. 라벨을 부드럽게 만들다 합이 어긋나면 기울기는 $\mathbf{p}\sum_i y_i-\mathbf{y}$이고, 최소점이 $\mathbf{y}$ 자체가 아니라 $\mathbf{y}/\sum_i y_i$로 옮겨 간다.
- **목표에도 기울기가 흐르는 경우.** 교사와 학생이 매개변수를 공유하면 $\mathbf{r}$도 미분 대상이 되어 식 (6)에 항이 추가된다. $\mathbf{r}$을 상수로 취급해야 $(\mathbf{p}-\mathbf{r})/\tau$다.
- **최댓값이 여러 개일 때의 저온 극한.** $\mathbf{p}$는 원-핫이 아니라 최댓값들 위의 균등분포로 간다. 이때 최댓값 성분 사이의 야코비안 크기는 $1/(\lvert M\rvert^2\tau)$로 발산한다. 최댓값이 하나면 지수적 감소가 $1/\tau$를 이겨 야코비안이 0으로 간다.
- **$\sqrt d$의 $d$.** 멀티헤드 어텐션에서는 내적을 취하는 헤드의 차원이다. 헤드 차원이 64인데 모델 차원 512를 쓰면 점수의 표준편차가 1이 아니라 $8/\sqrt{512}\approx 0.354$로 줄어 분포가 필요 이상으로 평평해진다.
- **마스크 값.** 금지된 위치의 로짓을 0으로 채우면 $e^0=1$의 가중치가 남는다. $-\infty$로 채워야 제거된다. 한 행이 모두 $-\infty$이면 식 (8)의 $m$도 $-\infty$가 되어 결과가 정의되지 않는다.

## 리뷰에서 만나는 소프트맥스와 온도

- [Attention Is All You Need](/posts/attention-is-all-you-need/): 식 (1)이 점수를 $\sqrt{d_k}$로 나누며, 성분이 독립이고 평균 0, 분산 1이라는 가정에서 내적의 분산이 $d_k$임을 계산한다. 디코더는 금지된 위치의 소프트맥스 입력을 $-\infty$로 바꾼다.
- [FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/): 최댓값 $m(x)$와 이동한 지수합 $\ell(x)$로 소프트맥스를 분해하고, Algorithm 1에서 블록마다 보정 계수를 곱해 두 값을 갱신한다.
- [SimCLR](/posts/simple-framework-for-contrastive-learning-of-vis/): NT-Xent 손실이 정규화한 임베딩과 온도를 쓴다. CIFAR-10 실험에서는 수렴할 만큼 학습했을 때 $\{0.1,0.5,1.0\}$ 가운데 0.5가 최적이다.
- [CLIP](/posts/transferable-visual-models-from-natural-language/): 근중복 탐지기를 온도 0.07로 고정한 n-pair/InfoNCE 손실로 학습한다. 프롬프트 앙상블에서는 점수의 평균과 확률의 평균이 다르다는 점이 임베딩 공간에서 합치는 계산과 연결된다.
- [Reasoning with Sampling](/posts/reasoning-with-sampling-your-base-model-is-smart/): 식 (3)의 저온도 샘플링이 다음 토큰 확률을 $\alpha$제곱해 정규화한 분포이고 온도 $\tau=1/\alpha$에 해당한다. 토큰마다 적용한 이 분포는 시퀀스 전체를 $\alpha$제곱한 분포와 다르다.

## 참고문헌

- Geoffrey Hinton, Oriol Vinyals, Jeff Dean, *Distilling the Knowledge in a Neural Network*, arXiv 2015. <https://arxiv.org/abs/1503.02531>
- Chuan Guo, Geoff Pleiss, Yu Sun 외, *On Calibration of Modern Neural Networks*, arXiv 2017. <https://arxiv.org/abs/1706.04599>
- Ashish Vaswani, Noam Shazeer, Niki Parmar 외, *Attention Is All You Need*, arXiv 2017. <https://arxiv.org/abs/1706.03762>
