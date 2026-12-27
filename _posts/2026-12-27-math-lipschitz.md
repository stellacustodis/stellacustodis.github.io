---
title: "립시츠 상수와 스펙트럼 노름"
date: 2026-12-27 09:08:00 +0900
categories:
  - AI
  - Math
tags: [math, lipschitz, spectral-norm, fixed-point, optimization]
description: "립시츠 상수를 야코비안의 스펙트럼 노름으로 계산하고, 합성 상계와 거듭제곱법, 잔차 블록의 가역성, ODE 해의 유일성, 하강 보조정리를 차례로 유도한다."
permalink: /posts/math-lipschitz/
math: true
---

[i-ResNet](/posts/invertible-residual-networks/)의 잔차 블록은 $\mathbf{y}=\mathbf{x}+g(\mathbf{x})$다. 출력 $\mathbf{y}$에서 입력 $\mathbf{x}$를 되찾으려면 $\mathbf{x}=\mathbf{y}-g(\mathbf{x})$를 풀어야 하는데, 미지수가 우변의 신경망 안에도 들어 있다. 논문은 $\operatorname{Lip}(g)<1$이라는 조건 하나로 이 방정식의 해가 정확히 하나 있고, 단순 반복으로 그 해에 도달한다고 말한다. 역함수가 거리를 최대 $1/(1-L)$배까지만 늘린다는 결과도 같은 조건에서 나온다.

여기서 $\operatorname{Lip}(g)$는 함수가 두 점 사이의 거리를 늘리는 최대 비율이다. 이 수를 야코비안에서 계산하는 방법, 신경망에서 상계로 묶는 방법, 1보다 작을 때 역함수가 생기는 이유를 차례로 유도한다. 같은 상수를 벡터장에 적용하면 ODE 해의 유일성이, 기울기에 적용하면 경사하강법의 학습률 조건이 나온다.

## 거리 비율의 상한과 야코비안 노름

### 정의와 선형 함수의 경우

정의역을 $\Omega\subseteq\mathbb{R}^d$, 함수를 $f:\Omega\to\mathbb{R}^m$이라 하자. 어떤 유한한 $L\ge0$이 모든 $\mathbf{x},\mathbf{y}\in\Omega$에서 다음을 만족하면 $f$는 **립시츠 연속**이다.

$$
\lVert f(\mathbf{x})-f(\mathbf{y})\rVert\le L\,\lVert\mathbf{x}-\mathbf{y}\rVert
$$

이 부등식을 만족하는 가장 작은 $L$이 **립시츠 상수**다.

$$
\operatorname{Lip}(f)=\sup_{\mathbf{x}\ne\mathbf{y}}
\frac{\lVert f(\mathbf{x})-f(\mathbf{y})\rVert}{\lVert\mathbf{x}-\mathbf{y}\rVert}
$$

정의에는 미분이 나오지 않는다. 따라서 ReLU처럼 꺾인 함수에도 그대로 쓴다. 반대로 연속이라고 해서 모두 립시츠인 것은 아니다.

| 함수 | 정의역 | 립시츠 상수 | 근거 |
|---|---|---|---|
| $\max(x,0)$ | $\mathbb{R}$ | $1$ | 기울기가 0 또는 1인 두 직선을 이은 함수 |
| $x^2$ | $[-R,R]$ | $2R$ | $x^2-y^2=(x+y)(x-y)$ |
| $x^2$ | $\mathbb{R}$ | 없음 | $\lvert x+y\rvert$에 상한이 없다 |
| $\sqrt{x}$ | $[0,1]$ | 없음 | $y=0$이면 비율이 $1/\sqrt{x}$다 |

선형 함수 $f(\mathbf{x})=\mathbf{A}\mathbf{x}+\mathbf{b}$에서는 $\mathbf{b}$가 상쇄되고 비율이 차이 $\mathbf{z}=\mathbf{x}-\mathbf{y}$에만 의존한다. [특잇값 분해](/posts/math-svd-low-rank/)의 오른쪽 특이벡터 $\mathbf{v}_i$로 $\mathbf{z}$를 전개하면 다음과 같다.

$$
\begin{aligned}
\lVert\mathbf{A}\mathbf{z}\rVert^2
&=\sum_i\sigma_i^2(\mathbf{v}_i^\top\mathbf{z})^2
&&\text{(직교 전개)}\\
&\le\sigma_1^2\sum_i(\mathbf{v}_i^\top\mathbf{z})^2
=\sigma_1^2\lVert\mathbf{z}\rVert^2
&&(\sigma_i\le\sigma_1)
\end{aligned}
$$

$\mathbf{z}=\mathbf{v}_1$에서 등호가 성립한다. 그러므로 $\operatorname{Lip}(f)=\sigma_1=\lVert\mathbf{A}\rVert_2$다. 스펙트럼 노름은 선형 함수의 립시츠 상수다.

### 미분 가능한 함수로 넓히기

$\Omega$가 열린 볼록집합이고 $f$가 연속 미분 가능하면 다음이 성립한다. 상한이 없으면 양변이 모두 $\infty$라고 읽는다.

$$
\operatorname{Lip}(f)=\sup_{\mathbf{x}\in\Omega}\lVert\mathbf{J}_f(\mathbf{x})\rVert_2
\tag{1}
$$

먼저 좌변이 우변 이하임을 보인다. 우변을 $M$이라 두고 두 점을 잇는 선분 $\boldsymbol{\gamma}(s)=\mathbf{x}+s(\mathbf{y}-\mathbf{x})$, $s\in[0,1]$를 잡는다. $\Omega$가 볼록이므로 선분 전체가 $\Omega$ 안에 있다. 연쇄 법칙으로 $\frac{d}{ds}f(\boldsymbol{\gamma}(s))=\mathbf{J}_f(\boldsymbol{\gamma}(s))(\mathbf{y}-\mathbf{x})$이고, 이 함수는 $s$에 대해 연속이므로 적분할 수 있다.

$$
\begin{aligned}
&\lVert f(\mathbf{y})-f(\mathbf{x})\rVert\\
&=\Big\lVert\int_0^1\mathbf{J}_f(\boldsymbol{\gamma}(s))(\mathbf{y}-\mathbf{x})\,ds\Big\rVert
&&\text{(기본정리)}\\
&\le\int_0^1\lVert\mathbf{J}_f(\boldsymbol{\gamma}(s))(\mathbf{y}-\mathbf{x})\rVert\,ds
&&\text{(삼각부등식)}\\
&\le\int_0^1\lVert\mathbf{J}_f(\boldsymbol{\gamma}(s))\rVert_2\,ds\;\lVert\mathbf{y}-\mathbf{x}\rVert
&&\text{(노름의 정의)}\\
&\le M\,\lVert\mathbf{y}-\mathbf{x}\rVert
&&\text{(상한 대입)}
\end{aligned}
$$

반대 방향은 가까운 두 점을 비교한다. 단위벡터 $\mathbf{v}$와 충분히 작은 $h>0$에 대해 립시츠 상수의 정의가 다음을 준다.

$$
\frac{\lVert f(\mathbf{x}+h\mathbf{v})-f(\mathbf{x})\rVert}{h}\le\operatorname{Lip}(f)
$$

$h\to0$으로 보내면 좌변은 방향미분의 노름 $\lVert\mathbf{J}_f(\mathbf{x})\mathbf{v}\rVert$가 된다. 모든 단위벡터 $\mathbf{v}$에 대한 상한을 취하면 $\lVert\mathbf{J}_f(\mathbf{x})\rVert_2\le\operatorname{Lip}(f)$이고, $\mathbf{x}$는 임의이므로 식 (1)이 완성된다.

증명에 평균값 정리 대신 적분을 쓴 이유가 있다. 출력이 벡터이면 $f(b)-f(a)=f'(c)(b-a)$를 만족하는 한 점 $c$가 없을 수 있다. $f(t)=(\cos t,\sin t)$는 $f(2\pi)-f(0)=\mathbf{0}$이지만 $\lVert f'(t)\rVert$는 모든 $t$에서 1이다.

볼록 조건도 필요하다. $(0,1)$에서 0, $(2,3)$에서 1인 함수는 도함수가 어디서나 0이지만, 1과 2 근처의 두 점을 잡으면 비율이 1에 가까워져 립시츠 상수가 1이다.

ReLU 신경망에는 미분할 수 없는 점이 있다. 증명 없이 결과만 적으면, 국소 립시츠 함수는 거의 모든 점에서 미분 가능하고(Rademacher 정리), 열린 볼록집합에서는 식 (1)의 상한을 미분 가능한 점들의 본질적 상한으로 바꿔 쓸 수 있다. 국소 립시츠라는 가정은 뺄 수 없다. 칸토어 함수는 거의 모든 점에서 도함수가 0이지만 상수가 아니다.

### 가우시안 밀도의 립시츠 상수

식 (1)을 1차원 가우시안 밀도 $\phi(x)=\frac{1}{\sqrt{2\pi}\,\sigma}e^{-(x-\mu)^2/(2\sigma^2)}$에 적용해 보자. $\sigma>0$이고, 여기서 $\sigma$는 특잇값이 아니라 표준편차다.

$$
\begin{aligned}
\phi'(x)&=-\frac{x-\mu}{\sigma^2}\,\phi(x)
&&\text{(연쇄 법칙)}\\
\phi''(x)&=\frac{1}{\sigma^2}\Big(\frac{(x-\mu)^2}{\sigma^2}-1\Big)\phi(x)
&&\text{(곱의 미분)}
\end{aligned}
$$

$\phi'$은 $x\to\pm\infty$에서 0으로 가므로 $\lvert\phi'\rvert$의 최댓값은 $\phi''=0$인 점, 곧 $\lvert x-\mu\rvert=\sigma$에서 나온다.

$$
\operatorname{Lip}(\phi)=\frac{\sigma}{\sigma^2}\cdot\frac{e^{-1/2}}{\sqrt{2\pi}\,\sigma}
=\frac{e^{-1/2}}{\sqrt{2\pi}\,\sigma^2}
\tag{2}
$$

$\sigma=1$이면 0.2420, $\sigma=2$이면 0.0605, $\sigma=0.5$이면 0.9679다. 지수 안에는 $\sigma$가 남지 않는다.

## 층별 노름의 곱과 거듭제곱법

### 합성의 상계

신경망 전체에서 식 (1)의 상한을 직접 구하려면 모든 입력을 훑어야 한다. 대신 층마다 상수를 구해 곱한다. $f$와 $g$가 립시츠이고 합성이 정의되면 정의를 두 번 적용한다.

$$
\begin{aligned}
&\lVert f(g(\mathbf{x}))-f(g(\mathbf{y}))\rVert\\
&\le\operatorname{Lip}(f)\,\lVert g(\mathbf{x})-g(\mathbf{y})\rVert
&&(f\text{의 정의})\\
&\le\operatorname{Lip}(f)\operatorname{Lip}(g)\,\lVert\mathbf{x}-\mathbf{y}\rVert
&&(g\text{의 정의})
\end{aligned}
$$

따라서 $\operatorname{Lip}(f\circ g)\le\operatorname{Lip}(f)\operatorname{Lip}(g)$다. 합에는 삼각부등식을 써서 $\operatorname{Lip}(f+g)\le\operatorname{Lip}(f)+\operatorname{Lip}(g)$를 얻는다.

활성화 함수 $\varphi$가 원소별로 작용하고 $\operatorname{Lip}(\varphi)\le1$이면, 좌표마다 $(\varphi(x_i)-\varphi(y_i))^2\le(x_i-y_i)^2$이다. 이를 더하면 벡터 함수로서의 상수도 1 이하다. 그래서 선형 층 $K$개와 이런 활성화로 이루어진 신경망은 다음 상계를 갖는다. 편향은 상수에 영향을 주지 않는다.

$$
\operatorname{Lip}(f)\le\prod_{k=1}^{K}\lVert\mathbf{W}_k\rVert_2
\tag{3}
$$

가중치를 $\mathbf{W}_k/\lVert\mathbf{W}_k\rVert_2$로 바꾸는 스펙트럼 정규화(spectral normalization)는 식 (3)의 우변을 1로 만든다. $\mathbf{W}_k\ne\mathbf{0}$이어야 나눌 수 있다. 목표값 $c<1$이 필요하면 여기에 $c$를 곱한다.

### 상계가 느슨해지는 이유

식 (3)의 등호는 드물다. 0이 아닌 두 행렬의 곱 $\mathbf{W}_2\mathbf{W}_1$에서 등호가 성립하려면 단위벡터 $\mathbf{z}$ 하나가 두 층에서 모두 최대로 늘어나야 한다. 먼저 $\mathbf{z}$가 $\mathbf{W}_1$의 최대 특잇값에 대응하는 방향이어야 하고, 그 출력 $\mathbf{W}_1\mathbf{z}$가 다시 $\mathbf{W}_2$의 최대 특잇값에 대응하는 오른쪽 특이벡터 방향이어야 한다. 두 방향이 어긋나면 곱의 노름은 상계보다 작다.

$$
\mathbf{W}_1=\begin{pmatrix}2&0\\0&\tfrac12\end{pmatrix},\quad
\mathbf{W}_2=\begin{pmatrix}\tfrac12&0\\0&2\end{pmatrix},\quad
\mathbf{W}_2\mathbf{W}_1=\mathbf{I}
$$

각 층의 노름은 2이므로 상계는 4지만 실제 상수는 1이다. 비선형 층이 끼면 활성화의 기울기가 1보다 작은 좌표에서 추가로 줄어든다. 층이 깊어지면 이런 간격이 곱해지므로, 층마다 노름을 1로 맞춘 신경망의 실제 상수는 1보다 훨씬 작을 수 있다. 가역성처럼 $\operatorname{Lip}(g)<1$만 필요한 곳에서는 느슨한 상계도 안전하다. 대신 허용된 범위보다 표현력을 더 많이 잃는다.

### 특잇값 분해 없이 $\sigma_1$ 구하기

층마다 필요한 것은 $\sigma_1$ 하나다. 거듭제곱법(power iteration)은 행렬-벡터 곱만으로 이 값을 구한다. 0이 아닌 $\mathbf{A}\in\mathbb{R}^{m\times d}$의 오른쪽 특이벡터 $\mathbf{v}_1,\ldots,\mathbf{v}_d$는 $\mathbf{A}^\top\mathbf{A}\mathbf{v}_i=\sigma_i^2\mathbf{v}_i$를 만족한다. $m<d$이면 남는 $\sigma_i$를 0으로 둔다. 단위벡터 $\mathbf{z}_0=\sum_i a_i\mathbf{v}_i$에서 시작해 다음을 반복한다.

$$
\mathbf{z}_{k+1}=\frac{\mathbf{A}^\top\mathbf{A}\mathbf{z}_k}{\lVert\mathbf{A}^\top\mathbf{A}\mathbf{z}_k\rVert},
\qquad
\hat\sigma_k=\lVert\mathbf{A}\mathbf{z}_k\rVert
$$

$\mathbf{A}^\top\mathbf{A}$를 한 번 곱할 때마다 $\mathbf{v}_i$ 성분에 $\sigma_i^2$이 붙는다. $a_1\ne0$이면 분모가 0이 되지 않고, $k$번 뒤의 방향은 다음에 비례한다.

$$
\mathbf{z}_k\;\propto\;
a_1\mathbf{v}_1+\sum_{i\ge2}a_i\Big(\frac{\sigma_i}{\sigma_1}\Big)^{2k}\mathbf{v}_i
$$

$\sigma_1>\sigma_2$이면 둘째 항이 사라지고 $\mathbf{z}_k$는 부호를 제외하고 $\mathbf{v}_1$로 간다. 추정값의 오차는 $\sum_i a_i^2=1$을 써서 계산한다.

$$
\begin{aligned}
\hat\sigma_k^2
&=\frac{\sum_i a_i^2\sigma_i^{4k}\,\sigma_i^2}{\sum_i a_i^2\sigma_i^{4k}}
&&\text{(직교 전개)}\\
\sigma_1^2-\hat\sigma_k^2
&=\frac{\sum_{i\ge2}a_i^2\sigma_i^{4k}(\sigma_1^2-\sigma_i^2)}{\sum_i a_i^2\sigma_i^{4k}}
&&(i=1\text{ 상쇄})\\
&\le\sigma_1^2\,\frac{1-a_1^2}{a_1^2}\Big(\frac{\sigma_2}{\sigma_1}\Big)^{4k}
&&\text{(아래 설명)}
\end{aligned}
$$

마지막 줄은 분모를 $a_1^2\sigma_1^{4k}$로 줄이고, 분자에서 $\sigma_i\le\sigma_2$와 $\sigma_1^2-\sigma_i^2\le\sigma_1^2$를 썼다. 둘째 줄의 모든 항은 0 이상이므로 $\hat\sigma_k\le\sigma_1$이다. 거듭제곱법은 아래쪽에서 $\sigma_1$에 다가간다.

$\mathbf{A}=\begin{pmatrix}3&0\\4&5\end{pmatrix}$와 $\mathbf{z}_0=(1,0)^\top$로 따라가 보자. $\mathbf{A}^\top\mathbf{A}=\begin{pmatrix}25&20\\20&25\end{pmatrix}$의 고윳값은 45와 5이므로 정답은 $\sigma_1=\sqrt{45}\approx6.7082$다.

| $k$ | $\mathbf{z}_k$ | $\mathbf{A}\mathbf{z}_k$ | $\hat\sigma_k^2$ | $\hat\sigma_k$ |
|---|---|---|---|---|
| 0 | $(1,0)$ | $(3,4)$ | $25$ | 5.0000 |
| 1 | $(5,4)/\sqrt{41}$ | $(15,40)/\sqrt{41}$ | $1825/41$ | 6.6717 |
| 2 | $(41,40)/\sqrt{3281}$ | $(123,364)/\sqrt{3281}$ | $147625/3281$ | 6.7077 |

시작점은 $\mathbf{v}_1=(1,1)/\sqrt2$와 $\mathbf{v}_2=(1,-1)/\sqrt2$를 같은 비율로 섞은 벡터다. $\sigma_2^2/\sigma_1^2=1/9$이므로 $\hat\sigma_k^2=(45\cdot81^k+5)/(81^k+1)$이고, 표의 값이 이 식에서도 나온다.

추정값이 $\sigma_1$보다 작다는 사실은 정규화에서 문제가 된다. $k=1$의 추정값으로 나눈 $\mathbf{A}/\hat\sigma_1$의 실제 노름은 $6.7082/6.6717\approx1.0055$로 1을 넘는다. $\operatorname{Lip}(g)<1$이 필요하면 반복을 충분히 하거나, 추정 오차까지 덮도록 목표값 $c$를 1보다 작게 잡아야 한다.

## 수축 사상의 고정점과 $\mathbf{x}+g(\mathbf{x})$의 역함수

### 바나흐 고정점 정리

$S\subseteq\mathbb{R}^d$가 비어 있지 않은 닫힌집합이고, $T:S\to S$가 $\operatorname{Lip}(T)\le c<1$을 만족한다고 하자. 이런 $T$를 **수축 사상**이라 한다. 그러면 $T(\mathbf{x}^\ast)=\mathbf{x}^\ast$인 점이 정확히 하나 있고, 임의의 $\mathbf{x}_0\in S$에서 시작한 반복 $\mathbf{x}_{k+1}=T(\mathbf{x}_k)$가 그 점으로 수렴한다.

이웃한 두 반복의 간격은 한 번마다 $c$배 이하로 줄어 $\lVert\mathbf{x}_{k+1}-\mathbf{x}_k\rVert\le c^k\lVert\mathbf{x}_1-\mathbf{x}_0\rVert$다. $m>k$인 두 반복은 중간 단계로 나누어 비교한다.

$$
\begin{aligned}
\lVert\mathbf{x}_m-\mathbf{x}_k\rVert
&\le\sum_{j=k}^{m-1}\lVert\mathbf{x}_{j+1}-\mathbf{x}_j\rVert
&&\text{(삼각부등식)}\\
&\le\sum_{j=k}^{m-1}c^j\,\lVert\mathbf{x}_1-\mathbf{x}_0\rVert
&&\text{(간격의 상한)}\\
&\le\frac{c^k}{1-c}\,\lVert\mathbf{x}_1-\mathbf{x}_0\rVert
&&\text{(등비급수)}
\end{aligned}
$$

우변이 $k\to\infty$에서 0으로 가므로 $\{\mathbf{x}_k\}$는 코시 수열이다. $\mathbb{R}^d$는 완비이고 $S$는 닫혀 있으므로 극한 $\mathbf{x}^\ast$가 $S$ 안에 있다. $T$는 립시츠라서 연속이고, 따라서 $T(\mathbf{x}^\ast)=\lim T(\mathbf{x}_k)=\lim\mathbf{x}_{k+1}=\mathbf{x}^\ast$다.

고정점이 둘이라고 하고 $\mathbf{x}^\ast,\mathbf{y}^\ast$로 두면 $\lVert\mathbf{x}^\ast-\mathbf{y}^\ast\rVert=\lVert T(\mathbf{x}^\ast)-T(\mathbf{y}^\ast)\rVert\le c\lVert\mathbf{x}^\ast-\mathbf{y}^\ast\rVert$다. $1-c>0$이므로 두 점의 거리는 0이다.

위 부등식에서 $m\to\infty$로 보내면 $k$번 반복한 뒤의 오차 상한도 얻는다.

$$
\lVert\mathbf{x}_k-\mathbf{x}^\ast\rVert\le\frac{c^k}{1-c}\,\lVert\mathbf{x}_1-\mathbf{x}_0\rVert
\tag{4}
$$

이 증명은 거리의 삼각부등식과 완비성만 썼다. 그래서 유클리드 공간 대신 완비 노름 공간에서도 그대로 성립하며, 뒤의 ODE 절에서 이 점을 쓴다.

조건은 하나의 $c<1$이 모든 쌍을 묶는다는 뜻이다. 두 점마다 거리가 줄기만 해서는 부족하다. $T(x)=\sqrt{1+x^2}$는 모든 점에서 $\lvert T'(x)\rvert<1$이지만 그 상한이 1이고, $T(x)>\lvert x\rvert$이므로 고정점이 없다.

### 잔차 블록에 적용하기

$g:\mathbb{R}^d\to\mathbb{R}^d$가 $\operatorname{Lip}(g)\le L<1$을 만족하고 $F(\mathbf{x})=\mathbf{x}+g(\mathbf{x})$라 하자. 출력 $\mathbf{y}$를 하나 고정하고 $T_{\mathbf{y}}(\mathbf{x})=\mathbf{y}-g(\mathbf{x})$를 정의한다. $T_{\mathbf{y}}$의 고정점은 $F(\mathbf{x})=\mathbf{y}$의 해와 같다. 두 점의 차이에서 $\mathbf{y}$가 상쇄되므로 $\operatorname{Lip}(T_{\mathbf{y}})=\operatorname{Lip}(g)\le L$이다.

바나흐 정리에 따르면 모든 $\mathbf{y}$에 대해 해가 존재하고(전사), 그 해는 하나뿐이다(단사). 따라서 $F$는 $\mathbb{R}^d$ 전체에서 가역이고, 역함수 값은 $\mathbf{x}_{k+1}=\mathbf{y}-g(\mathbf{x}_k)$로 계산한다. $g$의 야코비안이 특정 구조를 가질 필요는 없다.

$g(x)=\frac12\sin x$, $y=1$로 계산해 보자. $\lvert g'(x)\rvert=\frac12\lvert\cos x\rvert\le\frac12$이므로 $L=\frac12$다. $x_0=y=1$에서 시작하면 $\lvert x_1-x_0\rvert=0.4207$이고, 식 (4)의 상한은 $2\cdot0.5^k\cdot0.4207$이다. 정답은 $x^\ast\approx0.6840$이다.

| $k$ | $x_k$ | $g(x_k)$ | 오차 $\lvert x_k-x^\ast\rvert$ | 식 (4)의 상한 |
|---|---|---|---|---|
| 0 | 1.0000 | 0.4207 | 0.3160 | 0.8415 |
| 1 | 0.5793 | 0.2737 | 0.1048 | 0.4207 |
| 2 | 0.7263 | 0.3321 | 0.0423 | 0.2104 |
| 3 | 0.6679 | 0.3097 | 0.0161 | 0.1052 |
| 4 | 0.6903 | 0.3184 | 0.0063 | 0.0526 |

오차는 상한보다 빨리 줄어든다. 고정점 근처의 축소율은 $L$이 아니라 $\lvert g'(x^\ast)\rvert=\frac12\cos x^\ast\approx0.39$이기 때문이다.

### 역함수의 립시츠 상수

벡터 $\mathbf{a},\mathbf{b}$에 대해 $\lVert\mathbf{a}\rVert\le\lVert\mathbf{a}+\mathbf{b}\rVert+\lVert\mathbf{b}\rVert$이므로 $\lVert\mathbf{a}+\mathbf{b}\rVert\ge\lVert\mathbf{a}\rVert-\lVert\mathbf{b}\rVert$다. $\mathbf{a}=\mathbf{x}-\mathbf{x}'$, $\mathbf{b}=g(\mathbf{x})-g(\mathbf{x}')$를 넣는다.

$$
\begin{aligned}
\lVert F(\mathbf{x})-F(\mathbf{x}')\rVert
&\ge\lVert\mathbf{x}-\mathbf{x}'\rVert-\lVert g(\mathbf{x})-g(\mathbf{x}')\rVert\\
&\ge(1-L)\,\lVert\mathbf{x}-\mathbf{x}'\rVert
\end{aligned}
$$

$\mathbf{x}=F^{-1}(\mathbf{y})$, $\mathbf{x}'=F^{-1}(\mathbf{y}')$로 두고 양수 $1-L$로 나누면 역함수의 상한이 나온다. 순방향은 삼각부등식에서 바로 $1+L$이다.

$$
\operatorname{Lip}(F)\le1+L,\qquad
\operatorname{Lip}(F^{-1})\le\frac{1}{1-L}
\tag{5}
$$

$g(\mathbf{x})=-L\mathbf{x}$이면 $F(\mathbf{x})=(1-L)\mathbf{x}$라서 둘째 부등식이 등호가 된다. $g(\mathbf{x})=+L\mathbf{x}$이면 역함수의 실제 상수는 $1/(1+L)$이다. 식 (5)는 $L$만 알 때의 최악의 경우다. 블록을 여러 개 쌓으면 합성의 상계에 따라 전체 역함수의 상한은 $\prod_k 1/(1-L_k)$가 된다.

$g$가 연속 미분 가능하면 로그 행렬식에서 절댓값도 뗄 수 있다. $\mathbf{J}_g$의 고윳값은 모두 $\lvert\lambda\rvert\le\lVert\mathbf{J}_g\rVert_2\le L<1$이다. 실수 고윳값은 $1+\lambda>0$이고, 켤레 복소수 쌍은 $\lvert1+\lambda\rvert^2>0$을 만든다. 그래서 $\det(\mathbf{I}+\mathbf{J}_g)>0$이다. 이 행렬식을 밀도 계산에 쓰는 과정은 [야코비안과 변수변환](/posts/math-change-of-variables/)에서 다룬다.

$L<1$은 충분조건이다. $g(x)=2x$는 $L=2$지만 $F(x)=3x$는 가역이다. 다만 $L=1$을 허용하면 보장이 깨진다. $g(x)=-x$에서 $F$는 0으로 고정된 함수다.

## 벡터장의 립시츠 조건과 ODE 해의 유일성

연속시간 생성 모델은 $\frac{d\mathbf{x}}{dt}=\mathbf{v}(\mathbf{x},t)$를 풀어 표본을 옮긴다. 이 이동이 가역이려면 한 점을 지나는 해가 하나이고, 모든 종점에 그 점으로 오는 시작점이 있어야 한다. $\mathbf{v}$가 $\mathbb{R}^d\times[t_0,t_1]$에서 연속이고, 모든 $t$에 공통인 상수 $L$로 다음을 만족한다고 하자.

$$
\lVert\mathbf{v}(\mathbf{x},t)-\mathbf{v}(\mathbf{y},t)\rVert\le L\,\lVert\mathbf{x}-\mathbf{y}\rVert
$$

### 존재: 적분방정식의 고정점

초깃값 $\mathbf{x}(t_0)=\mathbf{x}_0$인 ODE를 적분하면 경로 전체에 대한 고정점 방정식이 된다.

$$
\mathbf{x}(t)=(\Phi\mathbf{x})(t),\qquad
(\Phi\mathbf{x})(t)=\mathbf{x}_0+\int_{t_0}^{t}\mathbf{v}(\mathbf{x}(s),s)\,ds
$$

$[t_0,t_0+h]$ 위의 연속 경로를 모으고 $\lVert\mathbf{x}\rVert_\infty=\max_t\lVert\mathbf{x}(t)\rVert$로 거리를 재면 완비 노름 공간이 된다. 이 공간에서 두 경로의 상을 비교한다.

$$
\begin{aligned}
&\lVert(\Phi\mathbf{x})(t)-(\Phi\mathbf{y})(t)\rVert\\
&\le\int_{t_0}^{t}\lVert\mathbf{v}(\mathbf{x}(s),s)-\mathbf{v}(\mathbf{y}(s),s)\rVert\,ds
&&\text{(삼각부등식)}\\
&\le Lh\,\lVert\mathbf{x}-\mathbf{y}\rVert_\infty
&&\text{(립시츠 조건)}
\end{aligned}
$$

$Lh<1$이 되도록 $h$를 잡으면 $\Phi$는 수축 사상이고, 바나흐 정리가 이 구간의 해를 하나 준다. 허용되는 $h$는 시작점과 무관하므로 같은 길이의 구간을 이어 붙여 $t_1$까지 갈 수 있다.

### 유일성과 거리의 변화

두 해 $\mathbf{x}(t),\mathbf{y}(t)$의 거리 제곱을 $u(t)=\lVert\mathbf{x}(t)-\mathbf{y}(t)\rVert^2$라 두고 미분한다.

$$
\begin{aligned}
\lvert u'(t)\rvert
&=2\,\big\lvert(\mathbf{x}-\mathbf{y})^\top(\mathbf{v}(\mathbf{x},t)-\mathbf{v}(\mathbf{y},t))\big\rvert
&&\text{(곱의 미분)}\\
&\le2\,\lVert\mathbf{x}-\mathbf{y}\rVert\,\lVert\mathbf{v}(\mathbf{x},t)-\mathbf{v}(\mathbf{y},t)\rVert
&&\text{(코시-슈바르츠)}\\
&\le2L\,u(t)
&&\text{(립시츠 조건)}
\end{aligned}
$$

$u'\le2Lu$이므로 $\frac{d}{dt}\big(e^{-2L(t-t_0)}u\big)=e^{-2L(t-t_0)}(u'-2Lu)\le0$이다. $u'\ge-2Lu$에도 같은 방법을 쓰면 $e^{2L(t-t_0)}u$가 줄지 않는다. 두 결과의 제곱근을 취한다.

$$
e^{-L(t-t_0)}\le
\frac{\lVert\mathbf{x}(t)-\mathbf{y}(t)\rVert}{\lVert\mathbf{x}(t_0)-\mathbf{y}(t_0)\rVert}
\le e^{L(t-t_0)}
\tag{6}
$$

분모가 0이 아닐 때의 표기다. 시작점이 같으면 $u(t_0)=0$이고, 위 단조성에서 $u(t)=0$이므로 두 해가 일치한다. 왼쪽 부등식은 서로 다른 점에서 출발한 두 해가 유한한 시간 안에 만나지 않는다는 뜻이다.

여기까지는 시작점을 종점으로 보내는 사상 $\mathbf{x}(t_0)\mapsto\mathbf{x}(t_1)$이 단사라는 결과다. 전사는 시간을 뒤집어 얻는다. $r=t_0+t_1-t$로 바꾸면 벡터장은 $-\mathbf{v}(\mathbf{x},t_0+t_1-r)$가 되고, 연속성과 상수 $L$은 그대로 유지된다. 앞의 존재 증명을 이 벡터장에 적용하면 $t_1$에서 어떤 점을 고르더라도 그 점에서 $t_0$까지 거슬러 가는 해가 있다. 따라서 이 사상은 $\mathbb{R}^d$ 전체에서 가역이다.

립시츠 조건이 없으면 해가 여러 개일 수 있다. $x'=2\sqrt{\lvert x\rvert}$, $x(0)=0$은 $x(t)=0$과 $x(t)=t^2$를 모두 해로 갖는다($t\ge0$). 우변의 기울기가 $x\to0^+$에서 $1/\sqrt{x}\to\infty$라 원점 근처에서 유한한 $L$을 잡을 수 없다. 이 조건도 충분조건이다. $x'=1+\sqrt{\lvert x\rvert}$는 립시츠가 아니지만 우변이 양수라서 변수분리로 해가 하나로 정해진다.

Euler 방법의 한 걸음 $\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{v}(\mathbf{x}_n,t_n)$은 $g=h\mathbf{v}$인 잔차 블록이고, $hL<1$이면 가역이다. 시간 길이 $\tau$를 $n$걸음으로 나누면 식 (5)에 따른 역방향 상한은 $(1-L\tau/n)^{-n}$이고, $n\to\infty$에서 식 (6)의 $e^{L\tau}$가 된다. 이산화 방법과 오차는 [샘플링 ODE의 풀이법](/posts/math-ode-solvers/)에서, 벡터장을 학습하는 방법은 [플로우 매칭](/posts/math-flow-matching/)에서 이어진다.

## 기울기의 립시츠 상수와 하강 보조정리

최적화에서는 손실 $f:\mathbb{R}^d\to\mathbb{R}$ 자체보다 기울기 $\nabla f$의 립시츠 상수를 쓴다. $f$가 연속 미분 가능하고 다음을 만족하면 **$L$-매끄럽다**고 한다.

$$
\lVert\nabla f(\mathbf{x})-\nabla f(\mathbf{y})\rVert\le L\,\lVert\mathbf{x}-\mathbf{y}\rVert
$$

$f$가 두 번 연속 미분 가능하면 $\nabla f$의 야코비안이 헤시안이다. 식 (1)에 따라 이 조건은 모든 점에서 $\lVert\nabla^2f(\mathbf{x})\rVert_2\le L$인 것과 같다. 헤시안은 대칭이므로 이 노름은 고윳값 절댓값의 최댓값이다.

### 이차 상한의 유도

$\mathbf{d}=\mathbf{y}-\mathbf{x}$로 두고 선분 $\mathbf{x}+s\mathbf{d}$를 따라 적분한 뒤, 일차 근사를 뺀다.

$$
\begin{aligned}
&f(\mathbf{y})-f(\mathbf{x})-\nabla f(\mathbf{x})^\top\mathbf{d}\\
&=\int_0^1\big(\nabla f(\mathbf{x}+s\mathbf{d})-\nabla f(\mathbf{x})\big)^\top\mathbf{d}\,ds
&&\text{(기본정리)}\\
&\le\int_0^1\lVert\nabla f(\mathbf{x}+s\mathbf{d})-\nabla f(\mathbf{x})\rVert\,\lVert\mathbf{d}\rVert\,ds
&&\text{(코시-슈바르츠)}\\
&\le\int_0^1Ls\,\lVert\mathbf{d}\rVert^2\,ds
=\frac{L}{2}\lVert\mathbf{d}\rVert^2
&&\text{(매끄러움)}
\end{aligned}
$$

이것이 하강 보조정리다. 볼록성은 쓰지 않았다. 부호를 바꾼 양에도 같은 계산이 통하므로 좌변의 절댓값도 $\frac{L}{2}\lVert\mathbf{d}\rVert^2$ 이하다.

경사하강법 $\mathbf{x}^+=\mathbf{x}-\eta\nabla f(\mathbf{x})$를 넣으면 $\mathbf{d}=-\eta\nabla f(\mathbf{x})$이므로 다음을 얻는다.

$$
f(\mathbf{x}^+)\le f(\mathbf{x})-\eta\Big(1-\frac{L\eta}{2}\Big)\lVert\nabla f(\mathbf{x})\rVert^2
\tag{7}
$$

이제 $L>0$이라 하자. $0<\eta<2/L$이고 $\nabla f(\mathbf{x})\ne\mathbf{0}$이면 손실이 줄어든다. 감소량 하한의 계수 $\eta-L\eta^2/2$는 $\eta=1/L$에서 최대이고, 이때 감소량은 $\lVert\nabla f(\mathbf{x})\rVert^2/(2L)$ 이상이다. $f$가 아래로 유계라서 $f\ge f_{\inf}$라고 하자. $\eta=1/L$로 $n$걸음을 진행한 부등식을 더하면 중간의 손실 값이 상쇄된다.

$$
\min_{0\le k<n}\lVert\nabla f(\mathbf{x}_k)\rVert^2
\le\frac{1}{n}\sum_{k=0}^{n-1}\lVert\nabla f(\mathbf{x}_k)\rVert^2
\le\frac{2L\,(f(\mathbf{x}_0)-f_{\inf})}{n}
$$

비볼록 함수에서 이 결과가 보장하는 것은 기울기가 작아지는 반복이 나온다는 사실이다. 전역 최솟값에 도달한다는 뜻은 아니다. 확률적 기울기를 쓰는 경우는 [SGD와 Adam의 수렴 분석](/posts/math-adam-convergence/)에서 다룬다.

### 학습률 세 개로 확인하기

$f(\mathbf{x})=\frac12(4x_1^2+x_2^2)$의 헤시안은 $\operatorname{diag}(4,1)$이므로 $L=4$다. $\mathbf{x}=(1,1)^\top$에서 $f=2.5$, $\nabla f=(4,1)^\top$, $\lVert\nabla f\rVert^2=17$이다.

| $\eta$ | $\mathbf{x}^+$ | $f(\mathbf{x}^+)$ | 식 (7)의 우변 |
|---|---|---|---|
| $1/L=0.25$ | $(0,\,0.75)$ | 0.28125 | 0.375 |
| $2/L=0.5$ | $(-1,\,0.5)$ | 2.125 | 2.5 |
| $0.6$ | $(-1.4,\,0.4)$ | 4.0 | 4.54 |

$\eta=0.6$에서는 $x_1$에 매번 $1-4\eta=-1.4$가 곱해지므로 반복할수록 멀어진다. 곡률이 가장 큰 방향이 학습률의 한계를 정한다. 방향마다 다른 곡률을 보정하는 방법은 [헤시안과 자연경사](/posts/math-second-order/)에서 이어진다.

하나의 전역 $L$이 없는 함수도 있다. $f(x)=x^3$은 $f''(x)=6x$라 $L$-매끄럽지 않다. [기울기 클리핑 분석](/posts/why-gradient-clipping-accelerates-training-a-the/)은 상수 $L$을 $L_0+L_1\lVert\nabla f(\mathbf{x})\rVert$로 바꾼 가정에서 식 (7)에 해당하는 하강 부등식을 다시 세운다.

## 두 층 잔차 블록에서 비교하는 상계와 표본 비율

$g(\mathbf{x})=\mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x})$의 두 가중치를 거듭제곱법의 추정값으로 나누어 노름을 각각 0.9에 맞춘다. 추정값은 $\sigma_1$ 이하이므로 정규화한 행렬의 실제 노름은 0.9를 조금 넘을 수 있다. 그래서 상계 $L$은 목표값의 곱 0.81로 두지 않고, 정규화한 두 행렬의 노름을 특잇값 분해로 다시 구해 곱한다. 거듭제곱법은 특잇값 분해와, 고정점 반복으로 얻은 역함수는 일반 방정식 풀이기와 비교한다. 립시츠 상수의 상계는 표본 쌍의 거리 비율과 비교한다.

```python
import numpy as np
from scipy.optimize import root

rng = np.random.default_rng(0)

def power_norm(A, steps=300):
    z = rng.standard_normal(A.shape[1])
    for _ in range(steps):
        z = A.T @ (A @ z)
        z /= np.linalg.norm(z)
    return np.linalg.norm(A @ z)

d, width, c = 6, 16, 0.9
W1 = rng.standard_normal((width, d))
W2 = rng.standard_normal((d, width))
estimate, exact = power_norm(W1), np.linalg.norm(W1, 2)
W1 *= c / power_norm(W1)
W2 *= c / power_norm(W2)
# 추정값은 하계이므로 상계는 정규화한 행렬의 특잇값으로 계산
L = np.linalg.norm(W1, 2) * np.linalg.norm(W2, 2)

def g(X):
    return np.tanh(X @ W1.T) @ W2.T

def jac_norm(x):
    slope = 1.0 - np.tanh(W1 @ x) ** 2
    return np.linalg.norm(W2 @ (slope[:, None] * W1), 2)

def inverse(Z, steps=200):
    X = Z.copy()
    for _ in range(steps):
        X = Z - g(X)
    return X

X = rng.standard_normal((4000, d)) * rng.uniform(0.01, 2.0, (4000, 1))
Y = X + 0.01 * rng.standard_normal(X.shape)
gap = np.linalg.norm(X - Y, axis=1)
pair_g = (np.linalg.norm(g(X) - g(Y), axis=1) / gap).max()
jac_g = max(jac_norm(x) for x in X)

IX, IY = inverse(X), inverse(Y)
pair_inv = (np.linalg.norm(IX - IY, axis=1) / gap).max()
solver = np.array([root(lambda x: x + g(x) - z, z, tol=1e-12).x for z in X[:50]])

print(f"norm of W1: power {estimate:.8f}, svd {exact:.8f}")
print(f"product bound on Lip(g): {L:.4f}")
print(f"max sampled Jacobian norm: {jac_g:.4f}")
print(f"max sampled pair ratio of g: {pair_g:.4f}")
print(f"max pair ratio of inverse: {pair_inv:.4f}, bound {1 / (1 - L):.4f}")
print(f"fixed point vs solver: {np.abs(IX[:50] - solver).max():.2e}")
```

```text
norm of W1: power 6.01690580, svd 6.01690580
product bound on Lip(g): 0.8100
max sampled Jacobian norm: 0.4275
max sampled pair ratio of g: 0.4157
max pair ratio of inverse: 1.2957, bound 5.2632
fixed point vs solver: 1.42e-14
```

거듭제곱법과 특잇값 분해는 수치 오차 안에서 같은 값을 준다. 표본에서 얻은 야코비안 노름과 거리 비율은 $\operatorname{Lip}(g)$를 아래에서 어림하므로 곱 상계를 넘지 않는다. 역함수의 비율은 $1/(1-L)$ 이하이고, 고정점 반복의 결과는 풀이기의 해와 풀이기의 허용 오차 수준에서 일치한다.

## 노름과 조건을 바꿔 쓰면 달라지는 결론

- **상계와 하계의 방향.** 식 (3)의 곱은 상계고, 거듭제곱법의 중간 추정값과 표본 쌍의 비율은 하계다. $\operatorname{Lip}(g)<1$을 보장하려면 상계가 1보다 작아야 한다. 표본에서 비율이 모두 1보다 작았다는 관찰은 가역성의 증명이 아니다.
- **스펙트럼 노름과 프로베니우스 노름.** $\lVert\mathbf{A}\rVert_F^2=\sum_i\sigma_i^2$이므로 $\lVert\mathbf{A}\rVert_2\le\lVert\mathbf{A}\rVert_F$다. 앞의 $2\times2$ 예에서는 6.7082와 7.0711로 가깝지만, $d\times d$ 단위행렬에서는 1과 $\sqrt{d}$로 벌어진다. 프로베니우스 노름으로 나누면 상수가 필요 이상으로 작아진다.
- **스펙트럼 노름과 스펙트럼 반지름.** $\begin{pmatrix}0&2\\0&0\end{pmatrix}$의 고윳값은 모두 0이지만 노름은 2다. 노름이 1보다 작으면 반지름도 1보다 작으나 역은 성립하지 않는다. 비선형 $g$에서 점마다 잰 $\mathbf{J}_g$의 반지름이 1보다 작다는 사실만으로는 바나흐 정리의 가정이 나오지 않는다.
- **합성곱 커널의 노름.** 커널을 행렬로 펴서 잰 노름은 합성곱 연산자의 노름과 다르다. 채널이 하나인 1차원 순환 합성곱에서 커널이 $(1,1)$이면 펼친 행렬의 노름은 $\sqrt2$지만, 상수 신호가 두 배가 되므로 연산자 노름은 2다. $\sqrt2$로 나눠도 연산자의 립시츠 상수는 $\sqrt2$로 남는다. 거듭제곱법의 $\mathbf{A}$와 $\mathbf{A}^\top$ 자리에 합성곱과 그 수반 연산을 넣으면 연산자 노름을 얻는다.
- **함수의 립시츠와 기울기의 립시츠.** $x^2$은 2-매끄럽지만 $\mathbb{R}$에서 립시츠가 아니다. $\lvert x\rvert$는 1-립시츠지만 0에서 미분할 수 없어 매끄럽지 않다. 최적화 논문의 $L$은 대개 둘째 뜻이므로 어느 함수의 상수인지 확인해야 한다.
- **가우시안 밀도 상수의 지수.** 식 (2)의 지수는 $-1/2$이고 $\sigma$가 들어가지 않는다. $e^{-1/(2\sigma^2)}/\sqrt{2\pi\sigma^2}$로 쓰면 $\sigma=1$에서만 값이 같다. $\sigma=0.5$에서는 0.1080이 되어 실제 상수 0.9679보다 작으므로 상한 역할을 하지 못한다.

## 리뷰에서 이 상수가 쓰이는 곳

- [Invertible Residual Networks](/posts/invertible-residual-networks/): 식 (6)의 고정점 반복으로 잔차 블록을 되돌릴 때 $\operatorname{Lip}(g)<1$을 수렴 조건으로 쓰고, Lemma 2에서 역함수의 상한 $1/(1-L)$을 얻는다.
- [Residual Flows](/posts/residual-flows-for-invertible-generative-modelin/): 식 (10)의 LipSwish는 도함수의 절댓값이 1을 넘지 않도록 Swish를 1.1로 나눈 활성화 함수이며, 1차원에서 립시츠 상수가 도함수 절댓값의 상한이라는 관계를 쓴다.
- [Diffusion Posterior Sampling](/posts/diffusion-posterior-sampling/): Lemma 2(식 34~38)가 가우시안 밀도의 립시츠 상수를 구해 Jensen gap의 상한에 넣는다. 리뷰는 원문 식 (38)의 상수를 이 글의 식 (2)와 같은 값으로 바로잡는다.
- [Sliced Score Matching](/posts/sliced-score-matching/): Lemma 2에서 표본별 목적함수가 파라미터 $\boldsymbol{\theta}$에 대해 립시츠임을 보이고, 이를 Lemma 3의 균등수렴 경계(식 18)에 쓴다.
- [Why Gradient Clipping Accelerates Training](/posts/why-gradient-clipping-accelerates-training-a-the/): 식 (1)의 $L$-매끄러움을 식 (2)의 $(L_0,L_1)$ 조건으로 완화하고, 보조정리 9로 이동 거리를 제한해 하강 부등식을 다시 얻는다.

## 참고문헌

- Takeru Miyato, Toshiki Kataoka, Masanori Koyama 외, *Spectral Normalization for Generative Adversarial Networks*, arXiv 2018. <https://arxiv.org/abs/1802.05957>
- Jens Behrmann, Will Grathwohl, Ricky T. Q. Chen 외, *Invertible Residual Networks*, arXiv 2018. <https://arxiv.org/abs/1811.00995>
- Ricky T. Q. Chen, Jens Behrmann, David Duvenaud 외, *Residual Flows for Invertible Generative Modeling*, arXiv 2019. <https://arxiv.org/abs/1906.02735>
