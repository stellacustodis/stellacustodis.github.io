---
title: "가우시안의 합, 곱, 조건부 분포"
date: 2026-12-27 09:01:00 +0900
categories:
  - AI
  - Math
tags: [math, gaussian, probability, bayesian-inference, diffusion]
description: "가우시안의 아핀변환과 합, 밀도의 곱, 조건부 분포를 단계별로 유도하고, 선형 가우시안 사후분포로 DDPM 역방향 평균과 분산을 계산한다."
permalink: /posts/math-gaussian/
math: true
---

DDPM은 노이즈가 섞인 상태 $\mathbf{x}_t$와 원본 $\mathbf{x}_0$가 함께 주어졌을 때 한 단계 전 상태 $\mathbf{x}_{t-1}$의 분포를 식 하나로 적는다. [DDPM 리뷰](/posts/ddpm/)의 식 (7)이다. 분산은 $\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$이고, 평균은 $\mathbf{x}_0$와 $\mathbf{x}_t$의 가중합이다. 분모에 왜 $1-\bar\alpha_t$가 오는지, 분산이 왜 $\beta_t$보다 작은지는 결과식만 봐서는 드러나지 않는다.

이 식을 만드는 재료는 세 가지다. 독립인 가우시안을 더하면 공분산이 더해진다. 가우시안 밀도를 곱하면 공분산의 역행렬이 더해진다. 결합 가우시안에서 일부를 고정하면 나머지는 다시 가우시안이다. 세 결과를 차례로 유도하고, 이를 묶은 선형 가우시안 모델의 사후분포에 DDPM의 계수를 대입한다.

## 로그밀도의 이차항과 일차항이 분포를 정한다

$\mathbf{x}\in\mathbb{R}^d$이고 $\boldsymbol{\Sigma}$가 대칭 양의 정부호일 때 가우시안 밀도는 다음과 같다.

$$
\mathcal{N}(\mathbf{x};\boldsymbol{\mu},\boldsymbol{\Sigma})
=\frac{1}{\sqrt{(2\pi)^d\det\boldsymbol{\Sigma}}}
\exp\left(-\tfrac12(\mathbf{x}-\boldsymbol{\mu})^\top
\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)
$$

앞의 상수는 적분을 1로 만드는 값이다. 촐레스키 분해 $\boldsymbol{\Sigma}=\mathbf{L}\mathbf{L}^\top$로 $\mathbf{x}=\boldsymbol{\mu}+\mathbf{L}\mathbf{z}$라 두면 지수는 $-\tfrac12\lVert\mathbf{z}\rVert^2$가 되고, 부피 요소에는 $\det\mathbf{L}=\sqrt{\det\boldsymbol{\Sigma}}$가 곱해진다. 남는 것은 $\int e^{-z^2/2}dz=\sqrt{2\pi}$를 $d$번 곱한 값이다. 부피 요소가 바뀌는 규칙은 [야코비안과 변수변환](/posts/math-change-of-variables/)에서 다룬다.

공분산의 역행렬 $\boldsymbol{\Lambda}=\boldsymbol{\Sigma}^{-1}$을 **정밀도 행렬**이라 부른다. 로그밀도를 전개하고 $\mathbf{x}$와 무관한 항을 $C$로 모으면 다음과 같다. $\boldsymbol{\Lambda}$가 대칭이므로 두 교차항은 같고, 합쳐서 하나가 된다.

$$
\log\mathcal{N}(\mathbf{x};\boldsymbol{\mu},\boldsymbol{\Sigma})
=-\tfrac12\mathbf{x}^\top\boldsymbol{\Lambda}\mathbf{x}
+\mathbf{x}^\top\boldsymbol{\Lambda}\boldsymbol{\mu}+C
$$

거꾸로 읽는 방향이 더 자주 쓰인다. 어떤 밀도가 대칭 양의 정부호 $\boldsymbol{\Lambda}$와 벡터 $\mathbf{h}$로 $\exp(-\tfrac12\mathbf{x}^\top\boldsymbol{\Lambda}\mathbf{x}+\mathbf{x}^\top\mathbf{h})$에 비례한다고 하자. $\boldsymbol{\mu}=\boldsymbol{\Lambda}^{-1}\mathbf{h}$로 두고 완전제곱을 전개한다.

$$
\begin{aligned}
-\tfrac12(\mathbf{x}-\boldsymbol{\mu})^\top
\boldsymbol{\Lambda}(\mathbf{x}-\boldsymbol{\mu})
&=-\tfrac12\mathbf{x}^\top\boldsymbol{\Lambda}\mathbf{x}
+\mathbf{x}^\top\boldsymbol{\Lambda}\boldsymbol{\mu}
-\tfrac12\boldsymbol{\mu}^\top\boldsymbol{\Lambda}\boldsymbol{\mu}
&&\text{(전개)}\\
&=-\tfrac12\mathbf{x}^\top\boldsymbol{\Lambda}\mathbf{x}
+\mathbf{x}^\top\mathbf{h}
-\tfrac12\boldsymbol{\mu}^\top\boldsymbol{\Lambda}\boldsymbol{\mu}
&&(\boldsymbol{\Lambda}\boldsymbol{\mu}=\mathbf{h})
\end{aligned}
$$

마지막 항은 $\mathbf{x}$와 무관하므로 정규화 상수에 흡수된다. 따라서 다음이 성립한다.

$$
p(\mathbf{x})\propto
\exp\left(-\tfrac12\mathbf{x}^\top\boldsymbol{\Lambda}\mathbf{x}
+\mathbf{x}^\top\mathbf{h}\right)
\;\Longrightarrow\;
p=\mathcal{N}(\boldsymbol{\Lambda}^{-1}\mathbf{h},
\boldsymbol{\Lambda}^{-1})
\tag{1}
$$

이차항의 계수가 정밀도를, 정밀도의 역행렬과 일차항의 계수가 평균을 정한다. 양의 정부호 조건은 빠질 수 없다. $\boldsymbol{\Lambda}$에 0 이하의 고윳값이 있으면 그 방향으로 적분이 발산해 확률밀도가 되지 못한다.

## 아핀변환과 독립인 합은 공분산으로 계산한다

합과 아핀변환에는 특성함수 $\varphi_{\mathbf{x}}(\mathbf{u})=\mathbb{E}[e^{i\mathbf{u}^\top\mathbf{x}}]$가 편하다. 공분산이 특이행렬이라 밀도가 없는 경우까지 한 번에 처리되기 때문이다. 특성함수가 같으면 분포가 같다는 유일성 정리는 증명 없이 쓴다.

먼저 $z\sim\mathcal{N}(0,1)$의 밀도를 $p(z)$라 하자. $p'(z)=-z\,p(z)$다.

$$
\begin{aligned}
\varphi'(u)
&=\int iz\,e^{iuz}p(z)\,dz &&\text{(적분 안 미분)}\\
&=-i\int e^{iuz}p'(z)\,dz &&(zp=-p')\\
&=i\int (iu)\,e^{iuz}p(z)\,dz &&\text{(부분적분)}\\
&=-u\,\varphi(u) &&(i^2=-1)
\end{aligned}
$$

첫 줄에서 미분과 적분을 바꿀 수 있는 것은 $\mathbb{E}\lvert z\rvert$가 유한해서다. 셋째 줄의 경계항은 $\lvert z\rvert\to\infty$에서 $p(z)\to0$이므로 사라진다. 이 결과로 $\frac{d}{du}\left[e^{u^2/2}\varphi(u)\right]=0$이고 $\varphi(0)=1$이므로 $\varphi(u)=e^{-u^2/2}$다.

이제 성분이 서로 독립인 표준 가우시안 $\mathbf{z}$로 $\mathbf{x}=\boldsymbol{\mu}+\mathbf{L}\mathbf{z}$를 만들고 $\boldsymbol{\Sigma}=\mathbf{L}\mathbf{L}^\top$라 두자.

$$
\begin{aligned}
\varphi_{\mathbf{x}}(\mathbf{u})
&=e^{i\mathbf{u}^\top\boldsymbol{\mu}}
\prod_j\varphi\big((\mathbf{L}^\top\mathbf{u})_j\big)
&&\text{(성분 독립)}\\
&=\exp\left(i\mathbf{u}^\top\boldsymbol{\mu}
-\tfrac12\lVert\mathbf{L}^\top\mathbf{u}\rVert^2\right)
&&\text{(지수의 합)}\\
&=\exp\left(i\mathbf{u}^\top\boldsymbol{\mu}
-\tfrac12\mathbf{u}^\top\boldsymbol{\Sigma}\mathbf{u}\right)
&&(\boldsymbol{\Sigma}=\mathbf{L}\mathbf{L}^\top)
\end{aligned}
\tag{2}
$$

$\mathbf{L}$이 가역이면 이 $\mathbf{x}$의 밀도는 앞 절의 식이다. $\boldsymbol{\Sigma}$가 양의 준정부호에 그치면 식 (2)를 가우시안의 정의로 삼는다.

임의의 $k\times d$ 행렬 $\mathbf{A}$와 벡터 $\mathbf{b}$로 $\mathbf{y}=\mathbf{A}\mathbf{x}+\mathbf{b}$를 만들면 지수의 $\mathbf{v}^\top\mathbf{A}\mathbf{x}$를 $(\mathbf{A}^\top\mathbf{v})^\top\mathbf{x}$로 읽을 수 있다.

$$
\begin{aligned}
\varphi_{\mathbf{y}}(\mathbf{v})
&=e^{i\mathbf{v}^\top\mathbf{b}}\,
\varphi_{\mathbf{x}}(\mathbf{A}^\top\mathbf{v})
&&\text{(정의)}\\
&=\exp\left(i\mathbf{v}^\top(\mathbf{A}\boldsymbol{\mu}+\mathbf{b})
-\tfrac12\mathbf{v}^\top
\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top\mathbf{v}\right)
&&\text{(식 (2) 대입)}
\end{aligned}
$$

이것은 다시 식 (2)의 모양이다.

$$
\mathbf{A}\mathbf{x}+\mathbf{b}\sim
\mathcal{N}(\mathbf{A}\boldsymbol{\mu}+\mathbf{b},\;
\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top)
\tag{3}
$$

$\mathbf{x}_1\sim\mathcal{N}(\boldsymbol{\mu}_1,\boldsymbol{\Sigma}_1)$과 $\mathbf{x}_2\sim\mathcal{N}(\boldsymbol{\mu}_2,\boldsymbol{\Sigma}_2)$가 독립이면 $e^{i\mathbf{u}^\top(\mathbf{x}_1+\mathbf{x}_2)}$의 기댓값이 두 특성함수의 곱으로 나뉜다. 지수끼리 더하면 평균과 공분산이 각각 더해진다.

$$
\mathbf{x}_1+\mathbf{x}_2\sim
\mathcal{N}(\boldsymbol{\mu}_1+\boldsymbol{\mu}_2,\;
\boldsymbol{\Sigma}_1+\boldsymbol{\Sigma}_2)
\qquad(\mathbf{x}_1,\mathbf{x}_2\ \text{독립})
\tag{4}
$$

독립이 아니어도 $(\mathbf{x}_1,\mathbf{x}_2)$가 결합 가우시안이면 식 (3)에 $\mathbf{A}=[\mathbf{I}\ \mathbf{I}]$를 넣어 합이 가우시안임을 안다. 이때 공분산에는 교차항 $\operatorname{Cov}(\mathbf{x}_1,\mathbf{x}_2)+\operatorname{Cov}(\mathbf{x}_2,\mathbf{x}_1)$이 더 붙는다. 결합 가우시안이라는 조건마저 없으면 합이 가우시안이라는 보장이 없다. $x\sim\mathcal{N}(0,1)$과 독립인 부호 $s=\pm1$을 반반으로 뽑아 $y=sx$로 두면 $y$도 $\mathcal{N}(0,1)$이지만, $x+y$는 확률 $1/2$로 정확히 0이다.

## 밀도의 곱은 정밀도를 더한다

이번에는 같은 변수 $\mathbf{x}$에 대한 두 밀도를 곱한다. 두 공분산은 모두 양의 정부호이고 $\boldsymbol{\Lambda}_j=\boldsymbol{\Sigma}_j^{-1}$이다. 로그를 취하면 곱이 합이 되고, 이차항과 일차항이 따로 모인다.

$$
\begin{aligned}
&\log\mathcal{N}(\mathbf{x};\boldsymbol{\mu}_1,\boldsymbol{\Sigma}_1)
+\log\mathcal{N}(\mathbf{x};\boldsymbol{\mu}_2,\boldsymbol{\Sigma}_2)\\
&\quad=-\tfrac12\mathbf{x}^\top
(\boldsymbol{\Lambda}_1+\boldsymbol{\Lambda}_2)\mathbf{x}
+\mathbf{x}^\top(\boldsymbol{\Lambda}_1\boldsymbol{\mu}_1
+\boldsymbol{\Lambda}_2\boldsymbol{\mu}_2)+C
\end{aligned}
$$

양의 정부호 행렬의 합은 양의 정부호이므로 식 (1)을 쓸 수 있다.

$$
\begin{aligned}
\mathcal{N}(\mathbf{x};\boldsymbol{\mu}_1,\boldsymbol{\Sigma}_1)\,
\mathcal{N}(\mathbf{x};\boldsymbol{\mu}_2,\boldsymbol{\Sigma}_2)
&=Z\,\mathcal{N}(\mathbf{x};\boldsymbol{\mu},\boldsymbol{\Sigma}),\\
\boldsymbol{\Sigma}^{-1}
&=\boldsymbol{\Sigma}_1^{-1}+\boldsymbol{\Sigma}_2^{-1},\\
\boldsymbol{\mu}
&=\boldsymbol{\Sigma}\left(
\boldsymbol{\Sigma}_1^{-1}\boldsymbol{\mu}_1
+\boldsymbol{\Sigma}_2^{-1}\boldsymbol{\mu}_2\right)
\end{aligned}
\tag{5}
$$

1차원에서 분산을 $v_1,v_2$로 쓰면 $v=\frac{v_1v_2}{v_1+v_2}$, $\mu=\frac{v_2\mu_1+v_1\mu_2}{v_1+v_2}$다. $\mu_1$에 곱해지는 것은 상대편의 분산 $v_2$다. 분산이 작은 쪽, 곧 더 확실한 쪽으로 평균이 끌린다. 결과 분산 $v$는 $v_1$과 $v_2$ 어느 쪽보다도 작다.

두 밀도의 곱은 적분이 1이 아니므로 상수 $Z$가 붙는다. 행렬식을 직접 정리하지 않고 합의 공식으로 구할 수 있다. 서로 독립인 $\mathbf{x}\sim\mathcal{N}(\boldsymbol{\mu}_2,\boldsymbol{\Sigma}_2)$와 $\mathbf{e}\sim\mathcal{N}(\mathbf{0},\boldsymbol{\Sigma}_1)$을 더한 $\mathbf{y}=\mathbf{x}+\mathbf{e}$의 밀도를 $\boldsymbol{\mu}_1$에서 계산한다.

$$
\begin{aligned}
p_{\mathbf{y}}(\boldsymbol{\mu}_1)
&=\int\mathcal{N}(\boldsymbol{\mu}_1-\mathbf{x};
\mathbf{0},\boldsymbol{\Sigma}_1)\,
\mathcal{N}(\mathbf{x};\boldsymbol{\mu}_2,\boldsymbol{\Sigma}_2)
\,d\mathbf{x}
&&\text{(합성곱)}\\
&=\int\mathcal{N}(\mathbf{x};
\boldsymbol{\mu}_1,\boldsymbol{\Sigma}_1)\,
\mathcal{N}(\mathbf{x};\boldsymbol{\mu}_2,\boldsymbol{\Sigma}_2)
\,d\mathbf{x}
&&\text{(부호 대칭)}\\
&=Z &&\text{(식 (5) 적분)}
\end{aligned}
$$

식 (4)에 따르면 $\mathbf{y}\sim\mathcal{N}(\boldsymbol{\mu}_2,\boldsymbol{\Sigma}_1+\boldsymbol{\Sigma}_2)$이므로 상수가 정해진다.

$$
Z=\mathcal{N}(\boldsymbol{\mu}_1;\,\boldsymbol{\mu}_2,\,
\boldsymbol{\Sigma}_1+\boldsymbol{\Sigma}_2)
\tag{6}
$$

두 평균이 멀수록 $Z$는 작다. 곱의 모양에서는 정밀도가 더해지고, 곱의 크기에서는 공분산이 더해진다.

## 상관을 걷어내면 조건부 분포가 나온다

결합 가우시안을 두 블록으로 나눈다.

$$
\begin{pmatrix}\mathbf{x}_a\\ \mathbf{x}_b\end{pmatrix}
\sim\mathcal{N}\left(
\begin{pmatrix}\boldsymbol{\mu}_a\\ \boldsymbol{\mu}_b\end{pmatrix},
\begin{pmatrix}
\boldsymbol{\Sigma}_{aa}&\boldsymbol{\Sigma}_{ab}\\
\boldsymbol{\Sigma}_{ba}&\boldsymbol{\Sigma}_{bb}
\end{pmatrix}\right),
\qquad
\boldsymbol{\Sigma}_{ba}=\boldsymbol{\Sigma}_{ab}^\top
$$

주변분포는 식 (3)에 $\mathbf{A}=[\mathbf{I}\ \mathbf{0}]$을 넣으면 바로 나온다. $\mathbf{x}_a\sim\mathcal{N}(\boldsymbol{\mu}_a,\boldsymbol{\Sigma}_{aa})$이고, 해당 블록만 읽으면 된다.

조건부는 $\mathbf{x}_a$에서 $\mathbf{x}_b$와 상관된 성분을 빼서 구한다. $\boldsymbol{\Sigma}_{bb}$가 가역이라고 가정하고 $\mathbf{G}=\boldsymbol{\Sigma}_{ab}\boldsymbol{\Sigma}_{bb}^{-1}$, $\mathbf{r}=\mathbf{x}_a-\mathbf{G}\mathbf{x}_b$로 둔다. $\mathbf{G}\boldsymbol{\Sigma}_{bb}=\boldsymbol{\Sigma}_{ab}$이므로 $\mathbf{r}$과 $\mathbf{x}_b$의 공분산은 0이다.

$$
\operatorname{Cov}(\mathbf{r},\mathbf{x}_b)
=\boldsymbol{\Sigma}_{ab}-\mathbf{G}\boldsymbol{\Sigma}_{bb}
=\mathbf{0}
$$

$\mathbf{r}$ 자신의 공분산은 네 항을 전개해 얻는다.

$$
\begin{aligned}
\operatorname{Cov}(\mathbf{r})
&=\boldsymbol{\Sigma}_{aa}-\mathbf{G}\boldsymbol{\Sigma}_{ba}
-\boldsymbol{\Sigma}_{ab}\mathbf{G}^\top
+\mathbf{G}\boldsymbol{\Sigma}_{bb}\mathbf{G}^\top
&&\text{(전개)}\\
&=\boldsymbol{\Sigma}_{aa}-\mathbf{G}\boldsymbol{\Sigma}_{ba}
&&\text{(뒤 두 항 상쇄)}\\
&=\boldsymbol{\Sigma}_{aa}
-\boldsymbol{\Sigma}_{ab}\boldsymbol{\Sigma}_{bb}^{-1}
\boldsymbol{\Sigma}_{ba}
&&(\mathbf{G}\ \text{대입})
\end{aligned}
$$

$(\mathbf{r},\mathbf{x}_b)$는 $(\mathbf{x}_a,\mathbf{x}_b)$의 선형변환이므로 식 (3)에 따라 결합 가우시안이다. 교차 공분산이 0이면 식 (2)의 지수에서 두 블록을 잇는 항이 사라져 특성함수가 각 블록의 곱으로 나뉜다. 유일성 정리에 따라 $\mathbf{r}$과 $\mathbf{x}_b$는 독립이다.

그러므로 $\mathbf{x}_b$를 고정해도 $\mathbf{r}$의 분포는 그대로이고, $\mathbf{x}_a=\mathbf{r}+\mathbf{G}\mathbf{x}_b$는 $\mathbf{r}$을 상수만큼 옮긴 것이다. $\mathbb{E}[\mathbf{r}]=\boldsymbol{\mu}_a-\mathbf{G}\boldsymbol{\mu}_b$를 넣으면 조건부가 완성된다.

$$
\begin{aligned}
\mathbf{x}_a\mid\mathbf{x}_b
&\sim\mathcal{N}(\boldsymbol{\mu}_{a\mid b},
\boldsymbol{\Sigma}_{a\mid b}),\\
\boldsymbol{\mu}_{a\mid b}
&=\boldsymbol{\mu}_a+\boldsymbol{\Sigma}_{ab}
\boldsymbol{\Sigma}_{bb}^{-1}(\mathbf{x}_b-\boldsymbol{\mu}_b),\\
\boldsymbol{\Sigma}_{a\mid b}
&=\boldsymbol{\Sigma}_{aa}-\boldsymbol{\Sigma}_{ab}
\boldsymbol{\Sigma}_{bb}^{-1}\boldsymbol{\Sigma}_{ba}
\end{aligned}
\tag{7}
$$

$\boldsymbol{\Sigma}_{a\mid b}$를 $\boldsymbol{\Sigma}_{bb}$의 **슈어 보수**라 한다. 평균은 관측한 $\mathbf{x}_b$에 선형으로 움직이지만 공분산은 $\mathbf{x}_b$의 값과 무관하다.

전체 공분산이 양의 정부호이면 정밀도 행렬 $\boldsymbol{\Lambda}$로도 같은 분포를 쓸 수 있다. $\boldsymbol{\Lambda}$를 같은 방식으로 나누고 결합 로그밀도에서 $\mathbf{x}_a$가 들어간 항만 남긴다.

$$
-\tfrac12\mathbf{x}_a^\top\boldsymbol{\Lambda}_{aa}\mathbf{x}_a
+\mathbf{x}_a^\top\left(
\boldsymbol{\Lambda}_{aa}\boldsymbol{\mu}_a
-\boldsymbol{\Lambda}_{ab}(\mathbf{x}_b-\boldsymbol{\mu}_b)\right)
+C(\mathbf{x}_b)
$$

$\boldsymbol{\Lambda}_{aa}$는 양의 정부호 행렬의 대각 블록이므로 역시 양의 정부호다. 식 (1)을 적용하면 조건부 공분산은 $\boldsymbol{\Lambda}_{aa}^{-1}$, 평균은 $\boldsymbol{\mu}_a-\boldsymbol{\Lambda}_{aa}^{-1}\boldsymbol{\Lambda}_{ab}(\mathbf{x}_b-\boldsymbol{\mu}_b)$다. 식 (7)과 비교하면 두 표현의 대응이 정해진다.

$$
\boldsymbol{\Lambda}_{aa}^{-1}
=\boldsymbol{\Sigma}_{aa}-\boldsymbol{\Sigma}_{ab}
\boldsymbol{\Sigma}_{bb}^{-1}\boldsymbol{\Sigma}_{ba},
\qquad
-\boldsymbol{\Lambda}_{aa}^{-1}\boldsymbol{\Lambda}_{ab}
=\boldsymbol{\Sigma}_{ab}\boldsymbol{\Sigma}_{bb}^{-1}
$$

주변분포는 공분산의 블록을 그대로 읽고, 조건부 분포는 정밀도의 블록을 그대로 읽는다.

## 선형 관측 하나를 얹은 사후분포

사전분포가 가우시안인 $\mathbf{x}$를 선형으로 관측하고 독립인 가우시안 잡음이 더해지는 모델을 생각한다.

$$
\mathbf{x}\sim\mathcal{N}(\boldsymbol{\mu},\boldsymbol{\Sigma}),
\qquad
\mathbf{y}=\mathbf{A}\mathbf{x}+\mathbf{b}+\mathbf{n},
\qquad
\mathbf{n}\sim\mathcal{N}(\mathbf{0},\boldsymbol{\Gamma})
$$

$\boldsymbol{\Sigma}$와 $\boldsymbol{\Gamma}$는 양의 정부호이고 $\mathbf{n}$은 $\mathbf{x}$와 독립이다. $\mathbf{A}$는 $k\times d$ 행렬이며 가역일 필요가 없다. 베이즈 정리에서 $p(\mathbf{y})$는 양수이고 $\mathbf{x}$와 무관하므로 상수로 보낼 수 있다.

$$
\begin{aligned}
\log p(\mathbf{x}\mid\mathbf{y})
&=-\tfrac12(\mathbf{x}-\boldsymbol{\mu})^\top
\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\\
&\quad-\tfrac12(\mathbf{y}-\mathbf{b}-\mathbf{A}\mathbf{x})^\top
\boldsymbol{\Gamma}^{-1}
(\mathbf{y}-\mathbf{b}-\mathbf{A}\mathbf{x})+C\\
&=-\tfrac12\mathbf{x}^\top\left(\boldsymbol{\Sigma}^{-1}
+\mathbf{A}^\top\boldsymbol{\Gamma}^{-1}\mathbf{A}\right)\mathbf{x}\\
&\quad+\mathbf{x}^\top\left(\boldsymbol{\Sigma}^{-1}\boldsymbol{\mu}
+\mathbf{A}^\top\boldsymbol{\Gamma}^{-1}
(\mathbf{y}-\mathbf{b})\right)+C'
\end{aligned}
$$

$\mathbf{A}^\top\boldsymbol{\Gamma}^{-1}\mathbf{A}$는 양의 준정부호이고 여기에 양의 정부호인 $\boldsymbol{\Sigma}^{-1}$이 더해지므로 이차항의 계수는 양의 정부호다. 식 (1)을 적용한다.

$$
\begin{aligned}
\boldsymbol{\Sigma}_{\text{post}}
&=\left(\boldsymbol{\Sigma}^{-1}
+\mathbf{A}^\top\boldsymbol{\Gamma}^{-1}\mathbf{A}\right)^{-1},\\
\boldsymbol{\mu}_{\text{post}}
&=\boldsymbol{\Sigma}_{\text{post}}\left(
\boldsymbol{\Sigma}^{-1}\boldsymbol{\mu}
+\mathbf{A}^\top\boldsymbol{\Gamma}^{-1}
(\mathbf{y}-\mathbf{b})\right)
\end{aligned}
\tag{8}
$$

$\mathbf{A}=\mathbf{I}$, $\mathbf{b}=\mathbf{0}$이면 식 (5)의 곱과 같다. 관측은 정밀도 $\mathbf{A}^\top\boldsymbol{\Gamma}^{-1}\mathbf{A}$를 보태는 일이다.

같은 분포를 식 (7)로도 구할 수 있다. $(\mathbf{x},\mathbf{y})$는 독립인 두 가우시안 $(\mathbf{x},\mathbf{n})$의 아핀변환이므로 결합 가우시안이다. $\operatorname{Cov}(\mathbf{x},\mathbf{y})=\boldsymbol{\Sigma}\mathbf{A}^\top$이고, 식 (3)과 (4)에서 $\mathbf{y}\sim\mathcal{N}(\mathbf{A}\boldsymbol{\mu}+\mathbf{b},\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top+\boldsymbol{\Gamma})$다. 이를 식 (7)에 넣는다.

$$
\begin{aligned}
\mathbf{K}
&=\boldsymbol{\Sigma}\mathbf{A}^\top\left(
\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top
+\boldsymbol{\Gamma}\right)^{-1},\\
\boldsymbol{\mu}_{\text{post}}
&=\boldsymbol{\mu}+\mathbf{K}
(\mathbf{y}-\mathbf{A}\boldsymbol{\mu}-\mathbf{b}),\\
\boldsymbol{\Sigma}_{\text{post}}
&=\boldsymbol{\Sigma}-\mathbf{K}\mathbf{A}\boldsymbol{\Sigma}
\end{aligned}
\tag{9}
$$

식 (8)과 (9)가 같다는 것은 행렬 계산으로도 확인된다. 먼저 다음 등식을 본다.

$$
\begin{aligned}
\left(\boldsymbol{\Sigma}^{-1}
+\mathbf{A}^\top\boldsymbol{\Gamma}^{-1}\mathbf{A}\right)
\boldsymbol{\Sigma}\mathbf{A}^\top
&=\mathbf{A}^\top+\mathbf{A}^\top\boldsymbol{\Gamma}^{-1}
\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top
&&\text{(분배)}\\
&=\mathbf{A}^\top\boldsymbol{\Gamma}^{-1}\left(
\boldsymbol{\Gamma}+\mathbf{A}\boldsymbol{\Sigma}
\mathbf{A}^\top\right)
&&\text{(묶기)}
\end{aligned}
$$

왼쪽에 $\boldsymbol{\Sigma}_{\text{post}}$를, 오른쪽에 $(\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top+\boldsymbol{\Gamma})^{-1}$을 곱하면 $\mathbf{K}=\boldsymbol{\Sigma}_{\text{post}}\mathbf{A}^\top\boldsymbol{\Gamma}^{-1}$이다. 또 $\boldsymbol{\Sigma}_{\text{post}}(\boldsymbol{\Sigma}^{-1}+\mathbf{A}^\top\boldsymbol{\Gamma}^{-1}\mathbf{A})=\mathbf{I}$의 오른쪽에 $\boldsymbol{\Sigma}$를 곱하면 $\boldsymbol{\Sigma}_{\text{post}}+\mathbf{K}\mathbf{A}\boldsymbol{\Sigma}=\boldsymbol{\Sigma}$가 되어 식 (9)의 공분산이 나온다.

식 (8)은 $d\times d$ 행렬을, 식 (9)는 $k\times k$ 행렬을 뒤집는다. 관측 차원이 작으면 식 (9)가 싸다. 적용 범위도 다르다. 식 (8)에는 $\boldsymbol{\Gamma}^{-1}$이 필요하지만, 식 (7)을 거친 식 (9)의 유도는 $\mathbf{y}$의 공분산 $\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top+\boldsymbol{\Gamma}$가 가역이라는 조건만 쓴다. 따라서 $\boldsymbol{\Gamma}$의 가정을 양의 준정부호로 넓혀 잡음이 없는 관측 방향을 허용해도, 이 공분산이 가역이면 식 (9)는 그대로 성립한다.

### 스칼라 관측으로 따라가는 계산

$x\sim\mathcal{N}(1,4)$이고 $y=2x+1+n$, $n\sim\mathcal{N}(0,4)$이며 $y=6$을 관측했다고 하자. 식 (8)로 계산한다.

- 정밀도: $\frac14+\frac{2^2}{4}=0.25+1=1.25$
- 사후 분산: $1/1.25=0.8$
- 일차항: $\frac{1}{4}+\frac{2(6-1)}{4}=0.25+2.5=2.75$
- 사후 평균: $0.8\times2.75=2.2$

식 (9)로 같은 값을 얻는다.

- $\operatorname{Cov}(x,y)=4\times2=8$, $\operatorname{Var}(y)=2^2\times4+4=20$, $\mathbb{E}[y]=2\times1+1=3$
- $K=8/20=0.4$
- 사후 평균: $1+0.4\,(6-3)=2.2$
- 사후 분산: $4-0.4\times2\times4=0.8$

관측만 믿으면 $x=(6-1)/2=2.5$이고 사전 평균은 1이다. 사후 평균 2.2는 정밀도 1과 0.25의 비율대로 관측 쪽에 가깝다. $y$가 다른 값이었어도 사후 분산은 0.8이다.

## DDPM 역방향 사후분포에 대입하기

DDPM의 전방 과정은 한 단계마다 신호를 줄이고 독립 잡음을 더한다. $a_t=\sqrt{1-\beta_t}$, $0<\beta_t<1$로 두면 다음과 같다.

$$
\mathbf{x}_t=a_t\mathbf{x}_{t-1}+\sqrt{\beta_t}\,\boldsymbol{\epsilon}_t,
\qquad
\boldsymbol{\epsilon}_t\sim\mathcal{N}(\mathbf{0},\mathbf{I})
$$

$\boldsymbol{\epsilon}_t$는 $\mathbf{x}_0$와 이전 잡음에 독립이다. 여기서는 $\alpha_t=\prod_{s=1}^{t}a_s$, $\sigma_t^2=1-\alpha_t^2$로 쓴다. 논문마다 $\alpha_t$의 뜻이 달라 대응을 먼저 적는다.

| 이 글 | DDPM, Improved DDPM | DDIM |
|---|---|---|
| $a_t$ | $\sqrt{\alpha_t}$ | $\sqrt{\alpha_t/\alpha_{t-1}}$ |
| $\alpha_t$ | $\sqrt{\bar\alpha_t}$ | $\sqrt{\alpha_t}$ |
| $\sigma_t^2$ | $1-\bar\alpha_t$ | $1-\alpha_t$ |
| $\beta_t$ | $\beta_t$ | $1-\alpha_t/\alpha_{t-1}$ |

두 논문에서 $\sigma_t^2$는 역방향 전이의 분산을 가리키므로 이 글의 $\sigma_t^2$와도 다르다.

먼저 $\mathbf{x}_t\mid\mathbf{x}_0\sim\mathcal{N}(\alpha_t\mathbf{x}_0,\sigma_t^2\mathbf{I})$를 귀납으로 보인다. $t=0$에서는 $\alpha_0=1$, $\sigma_0=0$으로 성립한다. $t-1$에서 성립한다고 하면 식 (3)에 따라 $a_t\mathbf{x}_{t-1}$의 평균은 $a_t\alpha_{t-1}\mathbf{x}_0=\alpha_t\mathbf{x}_0$, 분산은 $a_t^2\sigma_{t-1}^2$이다. 여기에 독립 잡음을 더하므로 식 (4)로 분산을 더한다.

$$
\begin{aligned}
a_t^2\sigma_{t-1}^2+\beta_t
&=a_t^2(1-\alpha_{t-1}^2)+(1-a_t^2) &&\text{(정의 대입)}\\
&=1-a_t^2\alpha_{t-1}^2 &&(a_t^2\ \text{상쇄})\\
&=1-\alpha_t^2=\sigma_t^2 &&(\alpha_t=a_t\alpha_{t-1})
\end{aligned}
$$

이제 $\mathbf{x}_0$를 고정하고 $\mathbf{x}_{t-1}$을 미지수, $\mathbf{x}_t$를 관측으로 본다. 전방 과정이 마르코프이므로 $q(\mathbf{x}_t\mid\mathbf{x}_{t-1},\mathbf{x}_0)=q(\mathbf{x}_t\mid\mathbf{x}_{t-1})$이다. 앞 절의 모델과 짝지으면 다음과 같다.

$$
\boldsymbol{\mu}=\alpha_{t-1}\mathbf{x}_0,\quad
\boldsymbol{\Sigma}=\sigma_{t-1}^2\mathbf{I},\quad
\mathbf{A}=a_t\mathbf{I},\quad
\mathbf{b}=\mathbf{0},\quad
\boldsymbol{\Gamma}=\beta_t\mathbf{I}
$$

$\sigma_{t-1}^2$으로 나누므로 $t\ge2$라고 둔다. 사후 분산을 $\tilde\beta_t$라 하면 그 역수는 식 (8)의 정밀도 합이다.

$$
\begin{aligned}
\frac{1}{\tilde\beta_t}
&=\frac{1}{\sigma_{t-1}^2}+\frac{a_t^2}{\beta_t}
&&\text{(정밀도 합)}\\
&=\frac{\beta_t+a_t^2\sigma_{t-1}^2}{\beta_t\sigma_{t-1}^2}
&&\text{(통분)}\\
&=\frac{\sigma_t^2}{\beta_t\sigma_{t-1}^2}
&&\text{(전방 분산)}
\end{aligned}
$$

분모에 있던 $1-\bar\alpha_t$의 정체가 여기서 드러난다. 두 정밀도를 통분한 분자가 한 단계 뒤의 누적 분산 $\sigma_t^2$와 같다. 평균은 일차항에 $\tilde\beta_t$를 곱해 얻는다.

$$
\begin{aligned}
\tilde{\boldsymbol{\mu}}_t
&=\frac{\beta_t\sigma_{t-1}^2}{\sigma_t^2}\left(
\frac{\alpha_{t-1}}{\sigma_{t-1}^2}\mathbf{x}_0
+\frac{a_t}{\beta_t}\mathbf{x}_t\right)
&&\text{(식 (8))}\\
&=\frac{\alpha_{t-1}\beta_t}{\sigma_t^2}\mathbf{x}_0
+\frac{a_t\sigma_{t-1}^2}{\sigma_t^2}\mathbf{x}_t
&&\text{(약분)}
\end{aligned}
$$

정리한 결과는 다음과 같다.

$$
\begin{aligned}
q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)
&=\mathcal{N}(\mathbf{x}_{t-1};
\tilde{\boldsymbol{\mu}}_t,\tilde\beta_t\mathbf{I}),\\
\tilde{\boldsymbol{\mu}}_t
&=\frac{\alpha_{t-1}\beta_t\,\mathbf{x}_0
+a_t\sigma_{t-1}^2\,\mathbf{x}_t}{\sigma_t^2},
\qquad
\tilde\beta_t=\frac{\sigma_{t-1}^2}{\sigma_t^2}\beta_t
\end{aligned}
\tag{10}
$$

대응표대로 바꾸면 도입부의 $\tilde\beta_t$와 DDPM 식 (7)의 평균이 된다. $\alpha_t$가 $t$에 따라 줄어 $\sigma_{t-1}^2<\sigma_t^2$이므로 $\tilde\beta_t<\beta_t$다. 식 (9)의 형태로 쓰면 평균의 뜻이 더 분명하다. $a_t\alpha_{t-1}=\alpha_t$를 쓰면

$$
\tilde{\boldsymbol{\mu}}_t
=\alpha_{t-1}\mathbf{x}_0
+\frac{a_t\sigma_{t-1}^2}{\sigma_t^2}
\left(\mathbf{x}_t-\alpha_t\mathbf{x}_0\right)
$$

이다. $\mathbf{x}_0$만 알 때의 예측 $\alpha_{t-1}\mathbf{x}_0$에서 출발해, $\mathbf{x}_t$가 자기 평균에서 벗어난 만큼을 일정 비율로 반영한다.

숫자를 넣어 보자. 1차원에서 $\alpha_{t-1}=0.8$, $a_t=0.9$, $x_0=1$, $x_t=0.5$로 둔다.

- $\sigma_{t-1}^2=1-0.64=0.36$, $\beta_t=1-0.81=0.19$
- $\alpha_t=0.72$, $\sigma_t^2=1-0.5184=0.4816$. 재귀로도 $0.81\times0.36+0.19=0.4816$
- 정밀도: $\frac{1}{0.36}+\frac{0.81}{0.19}=2.777778+4.263158=7.040936$
- 일차항: $\frac{0.8}{0.36}+\frac{0.9\times0.5}{0.19}=2.222222+2.368421=4.590643$
- $\tilde\beta_t=0.19\times0.36/0.4816\approx0.142027$. 정밀도의 역수와 같다
- $x_0$의 계수는 $0.152/0.4816\approx0.315615$, $x_t$의 계수는 $0.324/0.4816\approx0.672757$
- $\tilde\mu_t=(0.152\times1+0.324\times0.5)/0.4816\approx0.651993$

두 계수의 합은 1이 아니다. $\mathbf{x}_0$와 $\mathbf{x}_t$는 신호의 배율이 서로 다르기 때문이다.

### 수치 적분과 조건부 표본으로 확인하기

같은 숫자로 세 가지 계산을 비교한다. 첫째는 식 (8), 둘째는 베이즈 정리의 분자를 직접 적분한 평균과 분산이다. 셋째는 전방 과정의 표본 가운데 $x_t$가 0.5에서 0.01 이내인 것만 남긴 통계다.

```python
import math
import numpy as np
from scipy.integrate import quad


def pdf(x, mean, var):
    return math.exp(-0.5 * (x - mean) ** 2 / var) / math.sqrt(2 * math.pi * var)


def posterior(mu, var, a, b, gamma, y):
    """x ~ N(mu, var), y | x ~ N(a x + b, gamma)의 사후 평균과 분산"""
    precision = 1 / var + a**2 / gamma
    h = mu / var + a * (y - b) / gamma
    return h / precision, 1 / precision


alpha_prev, a_t = 0.8, 0.9
x0, xt = 1.0, 0.5
var_prev, beta = 1 - alpha_prev**2, 1 - a_t**2
alpha_t = a_t * alpha_prev
var_t = 1 - alpha_t**2

mean, var = posterior(alpha_prev * x0, var_prev, a_t, 0.0, beta, xt)


def joint(u):
    return pdf(u, alpha_prev * x0, var_prev) * pdf(xt, a_t * u, beta)


lo, hi = -6.0, 8.0
evidence = quad(joint, lo, hi)[0]
mean_int = quad(lambda u: u * joint(u), lo, hi)[0] / evidence
var_int = quad(lambda u: (u - mean_int) ** 2 * joint(u), lo, hi)[0] / evidence

rng = np.random.default_rng(0)
n = 4_000_000
x_prev = alpha_prev * x0 + math.sqrt(var_prev) * rng.standard_normal(n)
x_next = a_t * x_prev + math.sqrt(beta) * rng.standard_normal(n)
kept = x_prev[np.abs(x_next - xt) < 0.01]
stderr = kept.std() / math.sqrt(kept.size)

print(f"유도한 식    평균 {mean:.6f}  분산 {var:.6f}")
print(f"수치 적분    평균 {mean_int:.6f}  분산 {var_int:.6f}")
print(f"조건부 표본  평균 {kept.mean():.4f}  분산 {kept.var():.4f}")
print(f"표본 평균의 표준오차 {stderr:.4f}  (남은 표본 {kept.size}개)")
print(f"x_t의 밀도   식 {pdf(xt, alpha_t * x0, var_t):.6f}  적분 {evidence:.6f}")
```

```text
유도한 식    평균 0.651993  분산 0.142027
수치 적분    평균 0.651993  분산 0.142027
조건부 표본  평균 0.6540  분산 0.1412
표본 평균의 표준오차 0.0018  (남은 표본 43976개)
x_t의 밀도   식 0.546693  적분 0.546693
```

식과 수치 적분은 적분 오차 안에서, 조건부 표본은 표본 오차 안에서 일치한다. 표본을 고르는 창의 반폭 0.01은 $x_t$의 표준편차 약 0.69보다 훨씬 작아 창이 만드는 편향은 표본 오차에 묻힌다. 마지막 줄은 정규화 상수도 $\mathcal{N}(x_t;\alpha_tx_0,\sigma_t^2)$와 맞는지 본다.

## 합과 곱, 주변과 조건부를 바꿔 쓰는 실수

**확률변수의 합, 밀도의 곱, 밀도의 합은 서로 다르다.** 독립인 $\mathcal{N}(0,1)$과 $\mathcal{N}(3,1)$로 비교하면 확률변수의 합은 $\mathcal{N}(3,2)$이고, 밀도의 곱을 정규화하면 $\mathcal{N}(1.5,0.5)$다. 두 밀도를 반씩 더한 것은 봉우리가 둘인 혼합분포로 가우시안이 아니다.

**두 번째 인자는 분산이다.** $\mathcal{N}(\mathbf{0},\beta_t\mathbf{I})$에서 표본을 만들 때 곱하는 값은 $\sqrt{\beta_t}$다. `numpy`의 `normal(loc, scale)`은 표준편차를 받으므로 $\beta_t$를 그대로 넣으면 잡음이 지나치게 작아진다.

**$\boldsymbol{\Lambda}_{aa}^{-1}$은 주변 공분산이 아니다.** 정밀도의 대각 블록을 뒤집으면 조건부 공분산이 나온다. 이것이 $\boldsymbol{\Sigma}_{aa}$와 같은 것은 $\boldsymbol{\Sigma}_{ab}=\mathbf{0}$일 때뿐이다. 평균의 부호도 표현에 따라 다르다. 공분산으로 쓰면 $+\boldsymbol{\Sigma}_{ab}\boldsymbol{\Sigma}_{bb}^{-1}$, 정밀도로 쓰면 $-\boldsymbol{\Lambda}_{aa}^{-1}\boldsymbol{\Lambda}_{ab}$다.

**상관이 0이라고 독립인 것은 아니다.** 이 추론은 결합 가우시안일 때만 맞다. 앞의 $y=sx$는 $x$와 상관이 0이지만 $\lvert y\rvert=\lvert x\rvert$이므로 독립이 아니다.

**버린 상수가 정말 상수인지 확인해야 한다.** 식 (6)의 $Z$는 $\mathbf{x}$와 무관하지만 $\boldsymbol{\mu}_1,\boldsymbol{\mu}_2$와 두 공분산에는 의존한다. $\mathbf{x}$의 분포만 구할 때는 버려도 되고, 평균이나 분산을 학습하거나 모델끼리 우도를 비교할 때는 남겨야 한다.

**$\mathbf{x}_0$를 조건에서 빼면 결론이 달라진다.** 식 (10)은 데이터 분포가 무엇이든 정확하다. $\mathbf{x}_0$를 고정했으므로 남은 무작위성이 가우시안 잡음뿐이기 때문이다. 반면 $q(\mathbf{x}_{t-1}\mid\mathbf{x}_t)$는 식 (10)을 $q(\mathbf{x}_0\mid\mathbf{x}_t)$로 평균한 혼합이다. 데이터가 가우시안이면 이것도 가우시안이지만 일반적으로는 그렇지 않다.

**$t=1$은 따로 다룬다.** $\sigma_0^2=0$이므로 $\tilde\beta_1=0$이고, $\mathbf{x}_0$를 조건으로 두었으니 사후분포는 $\mathbf{x}_0$에 모인 점질량이다. $\log\tilde\beta_1$은 정의되지 않으므로 로그 분산을 쓰는 구현에는 첫 단계 처리가 필요하다.

## 확산 모델 리뷰에서 만나는 자리

- [DDPM](/posts/ddpm/): "정방향 posterior의 closed form" 절에서 두 가우시안의 로그밀도를 더하고 이차항과 일차항을 모아 식 (7)의 $\tilde\mu_t$와 $\tilde\beta_t$를 얻는다.
- [Improved DDPM](/posts/improved-ddpm/): 같은 사후분포의 분산과 평균이 식 (9)와 (10)이며, 식 (14)는 $\beta_t$와 $\tilde\beta_t$를 로그 공간에서 보간해 역과정 분산을 매개변수화한다.
- [DDIM](/posts/ddim/): Lemma 1에서 표준화 잔차와 새 노이즈가 독립이라는 조건으로 공분산을 더해, $x_{t-1}\mid x_0$의 주변분포가 보존됨을 보인다.
- [Understanding Diffusion Models](/posts/understanding-diffusion-models-a-unified-perspec/): 식 (69)–(70)에서 두 단계의 잡음 분산을 합쳐 누적곱을 만들고, 식 (84)–(85)에서 완전제곱으로 역전이의 평균과 분산을 구한다.
- [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](/posts/unsupervised-learning-using-nonequilibrium-therm/): 식 (14)의 하한 $K$에서 각 단계의 KL 첫 인자가 전방 사후분포 $q(\mathbf{x}^{(t-1)}\mid\mathbf{x}^{(t)},\mathbf{x}^{(0)})$이며, 가우시안 확산에서는 선형 가우시안 모델의 사후분포에 해당한다.

이 사후분포와 학습할 역전이 사이의 KL이 평균 오차로 줄어드는 과정은 [엔트로피와 KL 발산](/posts/math-kl-divergence/)에, 그 KL들이 우도의 하한을 이루는 과정은 [ELBO](/posts/math-elbo/)에 이어진다.

## 참고문헌

- Christopher M. Bishop, *Pattern Recognition and Machine Learning*, Springer New York 2006. <https://doi.org/10.1007/978-0-387-45528-0>
- Jascha Sohl-Dickstein, Eric A. Weiss, Niru Maheswaranathan 외, *Deep Unsupervised Learning using Nonequilibrium Thermodynamics*, arXiv 2015. <https://arxiv.org/abs/1503.03585>
- Jonathan Ho, Ajay Jain, Pieter Abbeel, *Denoising Diffusion Probabilistic Models*, arXiv 2020. <https://arxiv.org/abs/2006.11239>
