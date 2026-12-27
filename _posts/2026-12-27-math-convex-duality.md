---
title: "라그랑주 쌍대와 KKT 조건"
date: 2026-12-27 09:18:00 +0900
categories:
  - AI
  - Math
tags: [math, convex-optimization, lagrangian-duality, kkt, proximal-operator]
description: "라그랑지안의 하한에서 약쌍대성과 강쌍대성, KKT 조건을 차례로 유도하고 물 채우기, 단체 위 사영, 소프트맥스, 근접 연산을 같은 방법으로 푼다."
permalink: /posts/math-convex-duality/
math: true
---

KV 캐시를 압축하는 [RDKV](/posts/rdkv/)는 단위 $u$마다 비트 수 $b_u$를 정한다. 왜곡의 합 $\sum_u w_u\sigma_u2^{-b_u}$를 줄이되 비트의 합을 예산 $B$ 이하로 묶는 문제이고, 해는 다음과 같다.

$$
b_u^\star=\left[\log_2\frac{\ln 2\cdot w_u\sigma_u}{\lambda}\right]_+,
\qquad [a]_+=\max(a,0)
$$

원래 문제에 없던 $\lambda$가 해에 들어 있고, 음수가 된 값은 0으로 잘린다. $\lambda$는 예산 제약에 붙인 라그랑주 승수이고, 0으로 자르는 연산은 KKT 조건의 상보성에서 나온다. 이 글은 두 사실을 처음부터 유도한 뒤 같은 방법으로 단체 위 사영, 소프트맥스, 근접 연산을 푼다. $\lambda_i$는 이 글에서 고윳값이 아니라 부등식 제약의 승수이고, $\nu_j$는 등식 제약의 승수다.

## 볼록집합과 볼록함수

집합 $\mathcal{C}\subseteq\mathbb{R}^d$의 임의의 두 점 $\mathbf{x},\mathbf{y}$와 $s\in[0,1]$에 대해 $s\mathbf{x}+(1-s)\mathbf{y}\in\mathcal{C}$이면 $\mathcal{C}$는 **볼록집합**이다. 함수 $f$의 정의역이 볼록집합이고 다음 부등식이 성립하면 $f$는 **볼록함수**다.

$$
f(s\mathbf{x}+(1-s)\mathbf{y})\le s f(\mathbf{x})+(1-s)f(\mathbf{y}),
\qquad s\in[0,1]
$$

$\mathbf{x}\ne\mathbf{y}$이고 $0<s<1$일 때 부등호가 항상 엄격하면 순볼록이다. 순볼록함수의 최소점은 있다면 하나뿐이다. 서로 다른 두 점이 모두 최솟값을 준다면 그 중점의 값이 최솟값보다 작아져 모순이기 때문이다.

정의식에 음이 아닌 수를 곱해 더해도 부등호가 유지되므로, 볼록함수에 음이 아닌 계수를 곱한 합은 볼록하다. 아핀 함수 $\mathbf{a}^\top\mathbf{x}-b$는 정의식을 등호로 만족하므로 음수를 곱해도 볼록하다. 뒤에서 부등식 승수에만 부호 제한이 붙는 것과 이어지는 성질이다.

최적화에서 자주 쓰는 것은 접선에 관한 조건이다. $f$가 열린 볼록집합에서 미분 가능하면, $f$가 볼록하다는 것은 정의역의 모든 $\mathbf{x},\mathbf{y}$에서 다음이 성립한다는 것과 같다.

$$
f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})
\tag{1}
$$

먼저 볼록성에서 식 (1)을 얻는다. $0<s\le1$에 대해 볼록성의 정의를 쓰고 $f(\mathbf{x})$를 옮긴 뒤 양수 $s$로 나눈다.

$$
\frac{f(\mathbf{x}+s(\mathbf{y}-\mathbf{x}))-f(\mathbf{x})}{s}
\le f(\mathbf{y})-f(\mathbf{x})
$$

$s\to0^+$에서 좌변은 방향미분 $\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$로 수렴한다. 이것이 식 (1)이다.

반대 방향은 $\mathbf{z}=s\mathbf{x}+(1-s)\mathbf{y}$에서 그은 접선을 쓴다. 식 (1)을 $\mathbf{z}$에서 $\mathbf{x}$로, $\mathbf{z}$에서 $\mathbf{y}$로 두 번 적용하고 각각 $s$와 $1-s$를 곱해 더한다.

$$
\begin{aligned}
s f(\mathbf{x})+(1-s)f(\mathbf{y})
&\ge f(\mathbf{z})
+\nabla f(\mathbf{z})^\top\left(s\mathbf{x}+(1-s)\mathbf{y}-\mathbf{z}\right)\\
&=f(\mathbf{z})
\end{aligned}
$$

괄호 안이 $\mathbf{z}$의 정의에 의해 $\mathbf{0}$이므로 볼록성의 정의가 나온다.

식 (1)에 $\nabla f(\mathbf{x})=\mathbf{0}$을 넣으면 모든 $\mathbf{y}$에서 $f(\mathbf{y})\ge f(\mathbf{x})$다. 볼록함수에서는 기울기가 0인 점이 곧 전역 최소점이다. KKT 조건이 충분조건이 되는 이유가 이 한 줄이다.

두 번 연속 미분 가능한 함수는 헤시안으로 볼록성을 확인할 수 있다. 적분형 나머지를 쓴 테일러 전개는 다음과 같다.

$$
\begin{aligned}
f(\mathbf{y})={}&f(\mathbf{x})+\nabla f(\mathbf{x})^\top\mathbf{h}\\
&+\int_0^1(1-s)\,\mathbf{h}^\top\nabla^2 f(\mathbf{x}+s\mathbf{h})\,\mathbf{h}\,ds,
\qquad \mathbf{h}=\mathbf{y}-\mathbf{x}
\end{aligned}
$$

정의역 전체에서 $\nabla^2 f\succeq0$이면 적분이 0 이상이므로 식 (1)이 성립하고 $f$는 볼록하다.

## 라그랑지안이 주는 하한과 Slater 조건

다음 문제를 원문제(primal)라 하고 최적값을 $p^\star$로 쓴다.

$$
\begin{aligned}
p^\star=\inf_{\mathbf{x}\in\mathcal{D}}\ & f_0(\mathbf{x})\\
\text{s.t.}\ & f_i(\mathbf{x})\le0,\quad i=1,\dots,m\\
& h_j(\mathbf{x})=0,\quad j=1,\dots,q
\end{aligned}
\tag{2}
$$

$\mathcal{D}$는 모든 함수가 정의되는 집합이다. 부등식마다 $\lambda_i$, 등식마다 $\nu_j$를 붙여 더한 함수가 **라그랑지안**이고, 이를 $\mathbf{x}$에 대해 최소화한 것이 **쌍대함수**다.

$$
\begin{aligned}
\mathcal{L}(\mathbf{x},\boldsymbol{\lambda},\boldsymbol{\nu})
&=f_0(\mathbf{x})+\sum_{i=1}^m\lambda_if_i(\mathbf{x})
+\sum_{j=1}^q\nu_jh_j(\mathbf{x})\\
g(\boldsymbol{\lambda},\boldsymbol{\nu})
&=\inf_{\mathbf{x}\in\mathcal{D}}
\mathcal{L}(\mathbf{x},\boldsymbol{\lambda},\boldsymbol{\nu})
\end{aligned}
$$

$g$는 $-\infty$가 될 수 있다. 쌍대함수를 계산할 때는 제약을 빼고 $\mathcal{D}$ 전체에서 최소화한다.

### 약쌍대성

$\boldsymbol{\lambda}\ge\mathbf{0}$이고 $\tilde{\mathbf{x}}$가 식 (2)의 제약을 만족한다고 하자.

$$
\begin{aligned}
g(\boldsymbol{\lambda},\boldsymbol{\nu})
&\le\mathcal{L}(\tilde{\mathbf{x}},\boldsymbol{\lambda},\boldsymbol{\nu})
&&\text{하한의 정의}\\
&=f_0(\tilde{\mathbf{x}})+\sum_i\lambda_if_i(\tilde{\mathbf{x}})
&&h_j(\tilde{\mathbf{x}})=0\\
&\le f_0(\tilde{\mathbf{x}})
&&\lambda_i\ge0,\ f_i\le0
\end{aligned}
$$

모든 실행 가능한 $\tilde{\mathbf{x}}$에 대해 하한을 취하면 $g(\boldsymbol{\lambda},\boldsymbol{\nu})\le p^\star$다. 가장 좋은 하한을 찾는 문제가 쌍대문제(dual)이고, 그 값은 $p^\star$를 넘지 못한다.

$$
d^\star=\sup_{\boldsymbol{\lambda}\ge\mathbf{0},\,\boldsymbol{\nu}}
g(\boldsymbol{\lambda},\boldsymbol{\nu})\le p^\star
\tag{3}
$$

이것이 약쌍대성이다. 유도에 볼록성, 미분 가능성, 연속성을 쓰지 않았으므로 정수 변수나 비볼록 문제에서도 성립한다. $p^\star-d^\star$를 쌍대 간극이라 한다.

쌍대함수는 원문제가 비볼록이어도 오목하다. 고정된 $\mathbf{x}$에서 $\mathcal{L}$은 $(\boldsymbol{\lambda},\boldsymbol{\nu})$의 아핀 함수다. 두 승수 쌍 $\mathbf{m}_1,\mathbf{m}_2$를 $s:(1-s)$로 섞으면 다음이 성립한다.

$$
\begin{aligned}
\mathcal{L}(\mathbf{x},s\mathbf{m}_1+(1-s)\mathbf{m}_2)
&=s\mathcal{L}(\mathbf{x},\mathbf{m}_1)
+(1-s)\mathcal{L}(\mathbf{x},\mathbf{m}_2)\\
&\ge s\,g(\mathbf{m}_1)+(1-s)\,g(\mathbf{m}_2)
\end{aligned}
$$

좌변에 $\mathbf{x}$에 대한 하한을 취하면 $g$가 오목하다는 부등식이 된다.

### 강쌍대성

$d^\star=p^\star$이면 강쌍대성이 성립한다고 한다. 이를 보장하는 대표적인 충분조건이 **Slater 조건**이다. $f_0,\dots,f_m$이 볼록하고 등식이 아핀, 즉 $\mathbf{A}\mathbf{x}=\mathbf{b}$일 때, $\mathcal{D}$의 상대적 내부에 다음을 만족하는 점 $\bar{\mathbf{x}}$가 있어야 한다.

$$
f_i(\bar{\mathbf{x}})<0\quad(i=1,\dots,m),
\qquad \mathbf{A}\bar{\mathbf{x}}=\mathbf{b}
$$

이 조건이 성립하고 $p^\star$가 유한하면 $d^\star=p^\star$이고 쌍대 최적해가 존재한다. 먼저 $\bar{\mathbf{x}}$가 $\mathcal{D}$의 내부에 있고 $\mathbf{A}$의 행이 일차독립인 경우를 증명하고, 일반적인 경우를 이 경우로 옮긴다. 볼록집합의 분리 초평면 정리는 증명 없이 쓴다.

달성할 수 있는 제약값과 목적함수값을 모은 집합과, 최적값보다 작은 값을 모은 집합을 놓는다.

$$
\begin{aligned}
\mathcal{G}&=\{(\mathbf{u},\mathbf{v},t):\exists\,\mathbf{x}\in\mathcal{D},\
f_i(\mathbf{x})\le u_i,\\
&\qquad\qquad\mathbf{A}\mathbf{x}-\mathbf{b}=\mathbf{v},\
f_0(\mathbf{x})\le t\}\\
\mathcal{B}&=\{(\mathbf{0},\mathbf{0},r):r<p^\star\}
\end{aligned}
$$

$f_0,\dots,f_m$이 볼록하고 등식이 아핀이므로 $\mathcal{G}$는 볼록하다. 두 집합은 만나지 않는다. $(\mathbf{0},\mathbf{0},r)\in\mathcal{G}$라면 $f_0(\mathbf{x})\le r<p^\star$인 실행 가능한 점이 있어 $p^\star$의 정의에 어긋난다. 따라서 모두 0은 아닌 $(\boldsymbol{\lambda}',\boldsymbol{\nu}',\kappa)$와 상수 $\alpha$가 존재해 다음이 성립한다.

$$
\begin{aligned}
\boldsymbol{\lambda}'^\top\mathbf{u}+\boldsymbol{\nu}'^\top\mathbf{v}+\kappa t
&\ge\alpha &&(\mathbf{u},\mathbf{v},t)\in\mathcal{G}\\
\kappa r&\le\alpha && r<p^\star
\end{aligned}
$$

$\mathcal{G}$의 점은 $u_i$나 $t$를 키워도 $\mathcal{G}$에 남는다. 해당 계수가 음수라면 첫 줄의 좌변이 $-\infty$로 가서 $\alpha$로 막을 수 없으므로 $\boldsymbol{\lambda}'\ge\mathbf{0}$, $\kappa\ge0$이다. 둘째 줄에서 $r\to p^\star$로 보내면 $\kappa p^\star\le\alpha$다. 첫 줄에 $u_i=f_i(\mathbf{x})$, $\mathbf{v}=\mathbf{A}\mathbf{x}-\mathbf{b}$, $t=f_0(\mathbf{x})$를 넣어 합치면 모든 $\mathbf{x}\in\mathcal{D}$에서 다음을 얻는다.

$$
\sum_i\lambda_i'f_i(\mathbf{x})
+\boldsymbol{\nu}'^\top(\mathbf{A}\mathbf{x}-\mathbf{b})
+\kappa f_0(\mathbf{x})\ge\kappa p^\star
\tag{4}
$$

$\kappa>0$이면 식 (4)를 $\kappa$로 나눈다. 모든 $\mathbf{x}$에서 $\mathcal{L}(\mathbf{x},\boldsymbol{\lambda}'/\kappa,\boldsymbol{\nu}'/\kappa)\ge p^\star$이므로 $g(\boldsymbol{\lambda}'/\kappa,\boldsymbol{\nu}'/\kappa)\ge p^\star$다. 약쌍대성과 합치면 등호이고, 이 승수가 쌍대 최적해다.

$\kappa=0$인 경우는 Slater 조건이 배제한다. 식 (4)에 $\bar{\mathbf{x}}$를 넣으면 $\sum_i\lambda_i'f_i(\bar{\mathbf{x}})\ge0$인데, $f_i(\bar{\mathbf{x}})<0$이고 $\lambda_i'\ge0$이므로 $\boldsymbol{\lambda}'=\mathbf{0}$이다. 그러면 $\boldsymbol{\nu}'\ne\mathbf{0}$이고, 아핀 함수 $\boldsymbol{\nu}'^\top(\mathbf{A}\mathbf{x}-\mathbf{b})$는 $\mathcal{D}$에서 0 이상이면서 내부의 점 $\bar{\mathbf{x}}$에서 0이다. 내부에서 최소가 되는 아핀 함수의 기울기는 0이므로 $\mathbf{A}^\top\boldsymbol{\nu}'=\mathbf{0}$이다. 이는 $\mathbf{A}$의 행이 일차독립이라는 가정에 어긋난다.

$\bar{\mathbf{x}}$가 상대적 내부에만 있거나 $\mathbf{A}$의 행이 일차종속이면 변수를 바꾼다. $\mathcal{D}$를 포함하는 가장 작은 아핀 집합을 $\mathbf{x}=\bar{\mathbf{x}}+\mathbf{F}\mathbf{z}$로 쓴다. $\mathbf{F}$의 열은 일차독립으로 잡는다. $\mathcal{D}$가 한 점이면 $g(\mathbf{0},\mathbf{0})=f_0(\bar{\mathbf{x}})=p^\star$이므로 바꿀 변수 없이 끝난다. 그 밖의 경우 $\mathbf{z}$의 공간에서는 다음이 성립한다.

- 상대적 내부의 점 $\bar{\mathbf{x}}$는 $\mathbf{z}=\mathbf{0}$에 대응하고, 이 점은 새 정의역의 내부에 있다. 아핀 변환을 합성해도 $f_0,\dots,f_m$은 볼록하고 $f_i(\bar{\mathbf{x}})<0$도 그대로다.
- $\mathbf{A}\bar{\mathbf{x}}=\mathbf{b}$이므로 등식은 $\mathbf{A}\mathbf{F}\mathbf{z}=\mathbf{0}$이 된다. 우변이 0이어서 다른 행의 일차결합인 행은 지워도 같은 제약이고, 일차독립인 행만 남길 수 있다.

바뀐 문제는 앞에서 증명한 경우이므로 쌍대 최적 승수가 있다. 지운 행의 승수를 0으로 두면 $\mathcal{D}$의 모든 점에서 두 문제의 라그랑지안 값이 같다. 따라서 $g$의 값과 $p^\star$도 같고, 원래 문제에서 $d^\star=p^\star$와 쌍대 최적해의 존재를 얻는다.

부등식 제약 중 아핀인 것은 엄격한 부등호 없이 만족하기만 해도 같은 결론이 성립한다. 이 확장은 증명 없이 적는다. 선형 제약만 있는 문제에서 Slater 조건을 따로 확인하는 일이 드문 이유다.

볼록성이 없으면 간극이 남을 수 있다. $x\in\lbrace0,1\rbrace$에서 $x\le\frac12$ 아래 $-x$를 최소화하는 문제를 보자. 실행 가능한 점은 $x=0$뿐이라 $p^\star=0$이다. 쌍대함수는 두 점의 값 중 작은 쪽이다.

$$
g(\lambda)=\min\left\{-\frac{\lambda}{2},\ -1+\frac{\lambda}{2}\right\}
$$

두 직선이 만나는 $\lambda=1$에서 최대이고 $d^\star=-\frac12$다. 간극은 $\frac12$이며 $\lambda$를 어떻게 골라도 없어지지 않는다.

## KKT 조건과 상보성

강쌍대성이 성립하고 $\mathbf{x}^\star$가 원문제의, $(\boldsymbol{\lambda}^\star,\boldsymbol{\nu}^\star)$가 쌍대문제의 최적해라고 하자. 약쌍대성의 부등식을 최적해에서 다시 쓴다.

$$
\begin{aligned}
f_0(\mathbf{x}^\star)
&=g(\boldsymbol{\lambda}^\star,\boldsymbol{\nu}^\star)
&&\text{강쌍대성}\\
&\le\mathcal{L}(\mathbf{x}^\star,\boldsymbol{\lambda}^\star,\boldsymbol{\nu}^\star)
&&\text{하한의 정의}\\
&=f_0(\mathbf{x}^\star)+\sum_i\lambda_i^\star f_i(\mathbf{x}^\star)
&&h_j(\mathbf{x}^\star)=0\\
&\le f_0(\mathbf{x}^\star)
&&\lambda_i^\star f_i\le0
\end{aligned}
$$

양 끝이 같으므로 두 부등호가 모두 등호다. 여기서 두 가지가 나온다.

- 마지막 부등호가 등호이므로 $\sum_i\lambda_i^\star f_i(\mathbf{x}^\star)=0$이다. 각 항이 0 이하이므로 항마다 $\lambda_i^\star f_i(\mathbf{x}^\star)=0$이다. 이것이 **상보성**이다.
- 첫 부등호가 등호이므로 $\mathbf{x}^\star$는 $\mathcal{L}(\cdot,\boldsymbol{\lambda}^\star,\boldsymbol{\nu}^\star)$의 최소점이다. $\mathbf{x}^\star$가 $\mathcal{D}$의 내부에 있고 모든 함수가 그 점에서 미분 가능하면 기울기가 0이다.

원래의 제약과 승수의 부호까지 모은 것이 KKT 조건이다.

$$
\begin{aligned}
&\nabla f_0(\mathbf{x})+\sum_i\lambda_i\nabla f_i(\mathbf{x})
+\sum_j\nu_j\nabla h_j(\mathbf{x})=\mathbf{0}
&&\text{정상성}\\
&f_i(\mathbf{x})\le0,\quad h_j(\mathbf{x})=0
&&\text{원 실행가능성}\\
&\lambda_i\ge0
&&\text{쌍대 실행가능성}\\
&\lambda_if_i(\mathbf{x})=0
&&\text{상보성}
\end{aligned}
\tag{5}
$$

반대로 $(\hat{\mathbf{x}},\hat{\boldsymbol{\lambda}},\hat{\boldsymbol{\nu}})$가 식 (5)를 만족하고, 목적함수 $f_0$와 제약함수 $f_1,\dots,f_m$이 모두 볼록하며 $h_j$가 아핀이라고 하자. $\hat{\lambda}_i\ge0$이므로 $\mathcal{L}(\cdot,\hat{\boldsymbol{\lambda}},\hat{\boldsymbol{\nu}})$는 볼록함수다. 정상성에 의해 기울기가 0이므로 식 (1)에서 $\hat{\mathbf{x}}$가 라그랑지안의 전역 최소점이다.

$$
\begin{aligned}
g(\hat{\boldsymbol{\lambda}},\hat{\boldsymbol{\nu}})
&=\mathcal{L}(\hat{\mathbf{x}},\hat{\boldsymbol{\lambda}},\hat{\boldsymbol{\nu}})
&&\text{최소점 대입}\\
&=f_0(\hat{\mathbf{x}})
&&\text{상보성, 등식}
\end{aligned}
$$

$\hat{\mathbf{x}}$가 실행 가능하므로 $f_0(\hat{\mathbf{x}})\ge p^\star\ge d^\star\ge g(\hat{\boldsymbol{\lambda}},\hat{\boldsymbol{\nu}})=f_0(\hat{\mathbf{x}})$이고 모두 같다. 따라서 $\hat{\mathbf{x}}$와 $(\hat{\boldsymbol{\lambda}},\hat{\boldsymbol{\nu}})$는 각각 최적이다. 이 방향에는 Slater 조건을 쓰지 않았다.

| 방향 | 쓰는 가정 |
|---|---|
| 최적해이면 KKT를 만족 | 강쌍대성, 쌍대 최적해의 존재, 내부에서 미분 가능 |
| KKT를 만족하면 최적해 | $f_0$와 $f_1,\dots,f_m$ 볼록, $h_j$ 아핀, 미분 가능 |

$f_0,\dots,f_m$이 볼록하고 $h_j$가 아핀인 문제에 Slater 조건을 더하면 첫 행의 강쌍대성과 쌍대 최적해의 존재가 보장된다. 이때 표의 미분 가능성까지 갖추면 KKT는 필요충분조건이 된다. Slater 조건이 빠지면 필요성이 깨질 수 있다. $x^2\le0$ 아래에서 $x$를 최소화하면 해는 $x=0$인데, 정상성 $1+2\lambda x=0$은 $x=0$에서 어떤 $\lambda$로도 성립하지 않는다. 쌍대함수는 $\lambda>0$에서 $g(\lambda)=-\frac{1}{4\lambda}$이므로 상한 0에 다가갈 뿐 도달하지 못한다.

### 상보성을 고정점 식으로 쓰기

$s_i=-f_i(\mathbf{x})$를 제약의 여유라 하자. 임의의 $\eta>0$에 대해 다음 두 조건은 같다.

$$
\lambda_i\ge0,\ s_i\ge0,\ \lambda_is_i=0
\quad\Longleftrightarrow\quad
\lambda_i=[\lambda_i-\eta s_i]_+
\tag{6}
$$

왼쪽이 성립하면 $\lambda_i>0,\ s_i=0$이거나 $\lambda_i=0,\ s_i\ge0$이다. 앞의 경우 우변은 $[\lambda_i]_+=\lambda_i$, 뒤의 경우 $[-\eta s_i]_+=0$이므로 오른쪽이 성립한다. 거꾸로 오른쪽이 성립하면 $[\cdot]_+$의 값이므로 $\lambda_i\ge0$이다. $\lambda_i>0$이면 $\lambda_i=\lambda_i-\eta s_i$에서 $s_i=0$이고, $\lambda_i=0$이면 $-\eta s_i\le0$에서 $s_i\ge0$이다.

곱 $\lambda_is_i=0$은 이차식이고 부호 조건을 따로 요구한다. 식 (6)의 오른쪽은 조각별 선형인 식 하나에 세 조건을 모두 담으므로 잔차로 쓰기 좋다.

### 승수는 제약의 가격

부등식의 한계를 $f_i(\mathbf{x})\le u_i$로 바꾼 문제의 최적값을 $p^\star(\mathbf{u})$라 하자. 강쌍대성이 성립하고 쌍대 최적해 $(\boldsymbol{\lambda}^\star,\boldsymbol{\nu}^\star)$가 있으면, 바뀐 제약을 만족하는 모든 $\mathbf{x}$에서 다음이 성립한다.

$$
\begin{aligned}
p^\star(\mathbf{0})=g(\boldsymbol{\lambda}^\star,\boldsymbol{\nu}^\star)
&\le f_0(\mathbf{x})+\sum_i\lambda_i^\star f_i(\mathbf{x})\\
&\le f_0(\mathbf{x})+\boldsymbol{\lambda}^{\star\top}\mathbf{u}
\end{aligned}
$$

$\mathbf{x}$에 대해 하한을 취하면 $p^\star(\mathbf{u})+\boldsymbol{\lambda}^{\star\top}\mathbf{u}\ge p^\star(\mathbf{0})$이다. 좌변은 $\mathbf{u}=\mathbf{0}$에서 최소이므로, $p^\star$가 그 점에서 미분 가능하면 기울기가 0이고 $\partial p^\star/\partial u_i=-\lambda_i^\star$다. 제약을 한 단위 늦출 때 줄어드는 비용이 $\lambda_i^\star$이며, 이를 그림자 가격(shadow price)이라 부른다.

## 상보성으로 푸는 물 채우기와 단체 위 사영

두 문제 모두 상보성이 좌표를 "양수인 좌표"와 "0인 좌표"로 나누고, 남은 미지수 하나를 합 제약으로 정한다.

### 비트 예산 나누기

$c_u=w_u\sigma_u>0$, $B>0$으로 두고 도입부의 문제를 푼다. 예산 제약의 승수를 $\lambda$, $b_u\ge0$의 승수를 $\mu_u$로 쓴다.

$$
\mathcal{L}=\sum_uc_u2^{-b_u}+\lambda\left(\sum_ub_u-B\right)-\sum_u\mu_ub_u
$$

$2^{-b}$의 이계도함수 $(\ln2)^22^{-b}$가 양수이므로 목적함수는 볼록하고 제약은 아핀이다. 정상성은 다음과 같다.

$$
-\ln2\cdot c_u2^{-b_u}+\lambda-\mu_u=0
$$

$\lambda=\mu_u+\ln2\cdot c_u2^{-b_u}$이고 $\mu_u\ge0$, $c_u>0$이므로 $\lambda>0$이다. 상보성 $\lambda(\sum_ub_u-B)=0$에서 예산은 남김없이 쓰인다. 이제 좌표를 나눈다.

- $b_u>0$이면 $\mu_u=0$이다. $2^{-b_u}=\lambda/(\ln2\cdot c_u)$에서 $b_u=\log_2(\ln2\cdot c_u/\lambda)$이고, 이 값이 양수이려면 $\ln2\cdot c_u>\lambda$여야 한다.
- $b_u=0$이면 $\mu_u=\lambda-\ln2\cdot c_u\ge0$이므로 $\ln2\cdot c_u\le\lambda$다.

두 경우를 합치면 $b_u=[\log_2(\ln2\cdot c_u/\lambda)]_+$가 된다. $\sum_ub_u$는 $\lambda$에 대해 연속이고 증가하지 않으므로, 합이 $B$가 되는 $\lambda$를 이분법으로 찾으면 된다.

$\mathbf{c}=(8,2,0.25)$, $B=4$로 계산해 보자. 앞의 두 좌표만 비트를 받는다고 놓고 기준 높이를 $\ell=\lambda/\ln2$로 쓴다.

$$
\log_2\frac{8}{\ell}+\log_2\frac{2}{\ell}=3+1-2\log_2\ell=4
\quad\Rightarrow\quad \ell=1
$$

$\mathbf{b}=(3,1,0)$, $\lambda=\ln2\approx0.6931$이다. 셋째 좌표는 $c_3=0.25<\ell$이므로 0비트라는 가정과 맞고, $\mu_3=\ln2\,(1-0.25)\approx0.5199\ge0$이다. 왜곡의 합은 $8/8+2/2+0.25=2.25$다.

승수의 의미도 확인된다. 두 좌표가 활성인 범위에서 최적값은 $p^\star(B)=8\cdot2^{-B/2}+0.25$이고, 미분하면 $-4\ln2\cdot2^{-B/2}$다. $B=4$를 넣으면 $-\ln2=-\lambda$다.

### 단체 위 사영

확률 단체는 $\mathbf{x}\ge\mathbf{0}$, $\mathbf{1}^\top\mathbf{x}=1$인 점의 집합이다. $\mathbf{y}\in\mathbb{R}^d$에서 가장 가까운 점을 찾는다.

$$
\min_{\mathbf{x}}\ \frac12\lVert\mathbf{x}-\mathbf{y}\rVert^2
\quad\text{s.t. } -x_i\le0,\ \mathbf{1}^\top\mathbf{x}=1
$$

$\mathbf{x}=\mathbf{1}/d$에서 부등식이 엄격하게 성립하므로 Slater 조건을 만족한다. 연속이고 순볼록인 목적함수를 유계 닫힌 집합에서 최소화하므로 해는 존재하고 유일하다. 라그랑지안과 정상성은 다음과 같다.

$$
\begin{aligned}
\mathcal{L}&=\frac12\lVert\mathbf{x}-\mathbf{y}\rVert^2
-\boldsymbol{\lambda}^\top\mathbf{x}+\nu(\mathbf{1}^\top\mathbf{x}-1)\\
0&=x_i-y_i-\lambda_i+\nu
\end{aligned}
$$

$x_i>0$이면 $\lambda_i=0$이므로 $x_i=y_i-\nu$다. $x_i=0$이면 $\lambda_i=\nu-y_i\ge0$이므로 $y_i\le\nu$다. 따라서 해는 모든 좌표에서 같은 값을 빼고 음수를 자른 것이다.

$$
x_i=[y_i-\nu]_+,\qquad \lambda_i=[\nu-y_i]_+
\tag{7}
$$

남은 $\nu$는 $\varphi(\nu)=\sum_i[y_i-\nu]_+=1$에서 정한다. $\varphi$는 연속이고 증가하지 않으며, 값이 양수인 구간에서는 엄격히 감소한다. $\nu\to-\infty$에서 무한대로 가고 $\nu\ge\max_iy_i$에서 0이므로 근은 하나다.

정렬하면 근을 바로 얻는다. $y_{(1)}\ge\dots\ge y_{(d)}$, $S_k=\sum_{i\le k}y_{(i)}$라 하자. 양수로 남는 좌표가 $\rho$개라면 $S_\rho-\rho\nu=1$에서 $\nu=(S_\rho-1)/\rho$다. $\rho$는 $y_{(k)}>(S_k-1)/k$를 만족하는 $k$의 개수다. 이 조건은 다음과 같이 바꿔 쓸 수 있다.

$$
\begin{aligned}
y_{(k)}>\frac{S_k-1}{k}
&\iff S_k-ky_{(k)}<1 &&k>0\text{을 곱함}\\
&\iff \varphi(y_{(k)})<\varphi(\nu) &&\varphi(\nu)=1\\
&\iff y_{(k)}>\nu &&\varphi\text{의 단조성}
\end{aligned}
$$

둘째 줄은 $\varphi(y_{(k)})=\sum_{i\le k}(y_{(i)}-y_{(k)})=S_k-ky_{(k)}$를 썼다. 셋째 줄은 $\varphi(\nu)=1>0$이어서 $\nu$ 오른쪽으로 가면 $\varphi$가 곧바로 1보다 작아진다는 사실을 썼다. 마지막 조건은 식 (7)에서 $x_{(k)}>0$과 같으므로 $\rho$는 양수로 남는 좌표의 수다.

$\mathbf{y}=(1.2,0.8,0.1)$을 넣는다.

| $k$ | $y_{(k)}$ | $S_k$ | $(S_k-1)/k$ | $y_{(k)}$가 더 큰가 |
|---|---|---|---|---|
| 1 | 1.2 | 1.2 | 0.2 | 예 |
| 2 | 0.8 | 2.0 | 0.5 | 예 |
| 3 | 0.1 | 2.1 | 0.3667 | 아니오 |

$\rho=2$, $\nu=0.5$이고 $\mathbf{x}=(0.7,0.3,0)$, $\boldsymbol{\lambda}=(0,0,0.4)$다. 원문제의 값은 $\frac12(0.25+0.25+0.01)=0.255$다.

쌍대함수로도 같은 값이 나오는지 본다. $\mathbf{w}=\boldsymbol{\lambda}-\nu\mathbf{1}$로 두면 $\mathcal{L}=\frac12\lVert\mathbf{x}-\mathbf{y}\rVert^2-\mathbf{w}^\top\mathbf{x}-\nu$이고, 최소점은 $\mathbf{x}=\mathbf{y}+\mathbf{w}$다. 대입하면 다음을 얻는다.

$$
\begin{aligned}
g(\boldsymbol{\lambda},\nu)
&=\frac12\lVert\mathbf{w}\rVert^2-\mathbf{w}^\top(\mathbf{y}+\mathbf{w})-\nu\\
&=-\frac12\lVert\mathbf{w}\rVert^2-\mathbf{w}^\top\mathbf{y}-\nu
\end{aligned}
\tag{8}
$$

최적 승수에서 $\mathbf{w}=(-0.5,-0.5,-0.1)$이므로 $g=-0.255+1.01-0.5=0.255$로 원문제의 값과 같다. 최적이 아닌 $\boldsymbol{\lambda}=\mathbf{0}$, $\nu=0.5$를 넣으면 $g=-0.375+1.05-0.5=0.175$이고, 약쌍대성이 말하는 대로 0.255보다 작다.

## 켤레함수와 엔트로피 정규화

쌍대함수를 계산할 때마다 "선형 항을 더한 함수의 최소값"이 나온다. 이 계산에 이름을 붙인 것이 **켤레함수**다.

$$
f^\ast(\mathbf{y})=\sup_{\mathbf{x}\in\operatorname{dom}f}
\left(\mathbf{y}^\top\mathbf{x}-f(\mathbf{x})\right)
$$

$\mathbf{y}$의 아핀 함수들의 상한이므로 $f$가 볼록하지 않아도 $f^\ast$는 볼록하다. 정의에서 바로 Fenchel 부등식 $\mathbf{x}^\top\mathbf{y}\le f(\mathbf{x})+f^\ast(\mathbf{y})$가 나온다. 등식 제약만 있는 문제의 쌍대함수는 켤레함수로 적힌다.

$$
\begin{aligned}
g(\boldsymbol{\nu})
&=\inf_{\mathbf{x}}\left(f_0(\mathbf{x})
+\boldsymbol{\nu}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})\right)\\
&=-\mathbf{b}^\top\boldsymbol{\nu}
-\sup_{\mathbf{x}}\left((-\mathbf{A}^\top\boldsymbol{\nu})^\top\mathbf{x}
-f_0(\mathbf{x})\right)\\
&=-\mathbf{b}^\top\boldsymbol{\nu}-f_0^\ast(-\mathbf{A}^\top\boldsymbol{\nu})
\end{aligned}
$$

둘째 줄은 $\inf(a)=-\sup(-a)$를 썼다.

이차식이 기본 예다. $\mathbf{H}$가 대칭 양의 정부호이고 $f(\mathbf{x})=\frac12\mathbf{x}^\top\mathbf{H}\mathbf{x}$이면, 상한 안의 오목함수를 미분해 $\mathbf{y}-\mathbf{H}\mathbf{x}=\mathbf{0}$, 즉 $\mathbf{x}=\mathbf{H}^{-1}\mathbf{y}$를 얻는다. 대입하면 $f^\ast(\mathbf{y})=\frac12\mathbf{y}^\top\mathbf{H}^{-1}\mathbf{y}$다. Fenchel 부등식에 $\mathbf{y}=\eta\mathbf{g}$를 넣으면 다음이 된다.

$$
\eta\,\mathbf{x}^\top\mathbf{g}
\le\frac12\mathbf{x}^\top\mathbf{H}\mathbf{x}
+\frac{\eta^2}{2}\mathbf{g}^\top\mathbf{H}^{-1}\mathbf{g}
$$

이동량은 $\mathbf{H}$로, 기울기는 $\mathbf{H}^{-1}$로 재는 쌍대 노름이 여기서 나온다.

### 소프트맥스

점수 $\mathbf{z}\in\mathbb{R}^d$와 온도 $\tau>0$이 있을 때, 단체 위에서 기대 점수와 엔트로피의 합을 최대화한다.

$$
\max_{\mathbf{p}\ge\mathbf{0},\,\mathbf{1}^\top\mathbf{p}=1}\
\mathbf{z}^\top\mathbf{p}-\tau\sum_ip_i\log p_i,
\qquad 0\log0=0
\tag{9}
$$

부호를 바꿔 최소화 문제로 만들고 우선 $\mathcal{D}=\lbrace\mathbf{p}:p_i>0\rbrace$에서 푼다. 목적함수의 이계도함수가 $\tau/p_i>0$이므로 볼록하고, 남는 제약은 등식 하나다.

$$
\begin{aligned}
\mathcal{L}&=\sum_i\left(-z_ip_i+\tau p_i\log p_i\right)
+\nu\left(\sum_ip_i-1\right)\\
0&=-z_i+\tau(\log p_i+1)+\nu &&p_i\text{로 미분}\\
p_i&=e^{-\nu/\tau-1}\,e^{z_i/\tau} &&p_i\text{에 대해 풂}
\end{aligned}
$$

앞 인자는 $i$와 무관하다. 합이 1이라는 제약에서 $e^{-\nu/\tau-1}=1/Z$, $Z=\sum_je^{z_j/\tau}$이고 해는 소프트맥스다.

$$
p_i^\star=\frac{e^{z_i/\tau}}{\sum_je^{z_j/\tau}},
\qquad \nu=\tau\log Z-\tau
$$

경계 $p_i=0$까지 포함해도 이 해가 최적인지는 직접 확인할 수 있다. $z_i=\tau(\log p_i^\star+\log Z)$를 식 (9)의 목적함수에 넣으면, 단체의 모든 $\mathbf{p}$에서 다음이 성립한다.

$$
\tau\log Z-\left(\mathbf{z}^\top\mathbf{p}-\tau\sum_ip_i\log p_i\right)
=\tau D_{\mathrm{KL}}(\mathbf{p}\,\Vert\,\mathbf{p}^\star)\ge0
$$

부등호는 [KL 발산이 음수가 아니라는 성질](/posts/math-kl-divergence/)이고 등호는 $\mathbf{p}=\mathbf{p}^\star$일 때만 성립한다. 따라서 식 (9)의 최댓값은 $\tau\log Z$다. $\tau=1$로 두면, 정의역을 단체로 제한한 음의 엔트로피의 켤레함수가 log-sum-exp라는 뜻이다. 온도에 따른 성질과 기울기는 [소프트맥스와 온도](/posts/math-softmax-temperature/)에서 다룬다.

$\mathbf{z}=(\log6,\log3,0)$으로 확인한다. $\tau=1$이면 $Z=6+3+1=10$, $\mathbf{p}^\star=(0.6,0.3,0.1)$이고 최댓값은 $\log10\approx2.3026$이다. $\tau=\frac12$이면 지수가 두 배가 되어 $Z=36+9+1=46$, $\mathbf{p}^\star\approx(0.7826,0.1957,0.0217)$이고 최댓값은 $\frac12\log46\approx1.9143$이다.

엔트로피 대신 이차 벌점 $-\frac12\lVert\mathbf{p}\rVert^2$을 쓰면 결과의 모양이 달라진다. $\mathbf{z}^\top\mathbf{p}-\frac12\lVert\mathbf{p}\rVert^2$은 상수를 빼면 $-\frac12\lVert\mathbf{p}-\mathbf{z}\rVert^2$이므로 해는 $\mathbf{z}$의 단체 위 사영이다. 같은 $\mathbf{z}$에서 $\nu\approx0.9452$이고 해는 $(0.8466,0.1534,0)$으로, 셋째 좌표가 정확히 0이다. $p\log p$의 미분은 $p\to0^+$에서 $-\infty$로 가므로 유한한 점수로는 좌표를 0에 붙일 수 없다. 이차 벌점의 미분은 0에서 유한하므로 상보성이 좌표를 0으로 만들 수 있다.

수송 행렬에 엔트로피를 더하고 행 합과 열 합 제약에 승수를 붙이면 같은 계산이 행 인자와 열 인자의 곱을 준다. 그 뒤의 알고리즘은 [Wasserstein 거리와 Sinkhorn 알고리즘](/posts/math-optimal-transport/)에 있다.

## 근접 연산과 Moreau 분해

$f$가 닫힌 진볼록 함수, 즉 하반연속이고 $-\infty$를 취하지 않으며 적어도 한 점에서 유한한 볼록함수라고 하자. $\eta>0$에 대한 **근접 연산**은 다음과 같다.

$$
\operatorname{prox}_{\eta f}(\mathbf{v})
=\operatorname*{argmin}_{\mathbf{x}}
\left\{f(\mathbf{x})+\frac{1}{2\eta}\lVert\mathbf{x}-\mathbf{v}\rVert^2\right\}
$$

닫힌 진볼록 함수는 아핀 함수로 아래에서 눌리므로 이차항을 더하면 무한대에서 발산하고, 최소점이 존재한다. 이차항이 순볼록이므로 최소점은 하나다. $f$가 볼록집합 $\mathcal{C}$에서 0, 밖에서 $+\infty$인 지시함수이면 근접 연산은 $\mathcal{C}$로의 사영이 된다. 단체 위 사영은 그 한 예다.

$f$가 미분 불가능할 수 있으므로 기울기 대신 부분기울기 집합을 쓴다. $\partial f(\mathbf{x})$는 모든 $\mathbf{y}$에서 $f(\mathbf{y})\ge f(\mathbf{x})+\mathbf{s}^\top(\mathbf{y}-\mathbf{x})$를 만족하는 $\mathbf{s}$의 집합이다. 근접 연산의 최적성 조건은 다음과 같다.

$$
\mathbf{x}=\operatorname{prox}_{\eta f}(\mathbf{v})
\iff \frac{\mathbf{v}-\mathbf{x}}{\eta}\in\partial f(\mathbf{x})
\tag{10}
$$

이차항을 $Q(\mathbf{x})=\frac{1}{2\eta}\lVert\mathbf{x}-\mathbf{v}\rVert^2$로 쓴다. 오른쪽이 성립하면 부분기울기 부등식과 $Q$에 대한 식 (1)을 더한다. 두 선형 항 $\frac{1}{\eta}(\mathbf{v}-\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$와 $\frac{1}{\eta}(\mathbf{x}-\mathbf{v})^\top(\mathbf{y}-\mathbf{x})$가 상쇄되어 $f(\mathbf{y})+Q(\mathbf{y})\ge f(\mathbf{x})+Q(\mathbf{x})$를 얻는다.

왼쪽이 성립하면 $\mathbf{y}_s=\mathbf{x}+s(\mathbf{y}-\mathbf{x})$, $0<s\le1$에서 다음을 쓴다.

$$
\begin{aligned}
f(\mathbf{x})+Q(\mathbf{x})
&\le f(\mathbf{y}_s)+Q(\mathbf{y}_s) &&\text{최소점}\\
&\le(1-s)f(\mathbf{x})+sf(\mathbf{y})+Q(\mathbf{y}_s) &&f\text{의 볼록성}
\end{aligned}
$$

옮겨 적고 $s$로 나누면 $f(\mathbf{x})-f(\mathbf{y})\le(Q(\mathbf{y}_s)-Q(\mathbf{x}))/s$다. $s\to0^+$에서 우변은 $\frac1\eta(\mathbf{x}-\mathbf{v})^\top(\mathbf{y}-\mathbf{x})$가 되고, 정렬하면 오른쪽 조건의 부분기울기 부등식이다.

### 연성 임계값

$f(\mathbf{x})=\kappa\sum_i\lvert x_i\rvert$, $\kappa>0$이면 좌표마다 따로 풀 수 있다. $\kappa\lvert x\rvert$의 부분기울기는 $x>0$에서 $\kappa$, $x<0$에서 $-\kappa$, $x=0$에서 구간 $[-\kappa,\kappa]$다. 식 (10)에 넣는다.

- $x>0$: $x=v-\eta\kappa$이고 $v>\eta\kappa$여야 한다.
- $x<0$: $x=v+\eta\kappa$이고 $v<-\eta\kappa$여야 한다.
- $x=0$: $v/\eta\in[-\kappa,\kappa]$, 즉 $\lvert v\rvert\le\eta\kappa$다.

세 경우를 합치면 $\operatorname{prox}_{\eta f}(\mathbf{v})_i=\operatorname{sign}(v_i)\,[\lvert v_i\rvert-\eta\kappa]_+$다.

### Moreau 분해

닫힌 진볼록 함수는 켤레를 두 번 취하면 원래 함수로 돌아온다($f^{\ast\ast}=f$). 이 사실은 분리 초평면 정리에서 나오며 여기서는 결과만 쓴다. $\mathbf{y}\in\partial f(\mathbf{x})$는 $\mathbf{x}$가 $\mathbf{y}^\top\mathbf{x}'-f(\mathbf{x}')$를 최대화한다는 말과 같고, 이는 $f(\mathbf{x})+f^\ast(\mathbf{y})=\mathbf{x}^\top\mathbf{y}$와 같다. $f^{\ast\ast}=f$이므로 이 등식은 $f$와 $f^\ast$의 자리를 바꿔도 같은 식이고, 따라서 $\mathbf{x}\in\partial f^\ast(\mathbf{y})$와도 같다. $\eta=1$에서 식 (10)과 함께 쓴다.

$$
\begin{aligned}
\mathbf{x}=\operatorname{prox}_f(\mathbf{v})
&\iff\mathbf{v}-\mathbf{x}\in\partial f(\mathbf{x})\\
&\iff\mathbf{x}\in\partial f^\ast(\mathbf{v}-\mathbf{x})\\
&\iff\mathbf{v}-\mathbf{x}=\operatorname{prox}_{f^\ast}(\mathbf{v})
\end{aligned}
$$

마지막 줄은 $\mathbf{x}=\mathbf{v}-(\mathbf{v}-\mathbf{x})$로 보고 식 (10)을 $f^\ast$에 적용한 것이다. 결론은 $\mathbf{v}=\operatorname{prox}_f(\mathbf{v})+\operatorname{prox}_{f^\ast}(\mathbf{v})$다.

$f=\kappa\lVert\cdot\rVert_1$의 켤레는 $\max_i\lvert y_i\rvert\le\kappa$에서 0, 밖에서 $+\infty$인 지시함수다. $\lvert y_i\rvert\le\kappa$이면 $y_ix_i-\kappa\lvert x_i\rvert\le0$이어서 상한이 0이고, 한 좌표라도 넘으면 그 방향으로 $x_i$를 키워 무한대가 되기 때문이다. $\kappa=1$, $\mathbf{v}=(1.5,-0.3)$에서 연성 임계값은 $(0.5,0)$, 상자 $[-1,1]^2$로의 사영은 $(1,-0.3)$이고 둘을 더하면 $\mathbf{v}$다.

### 수치 최적화와 비교

아래 코드는 식 (7)과 (8), 소프트맥스, 연성 임계값을 승수를 모르는 일반 최적화 루틴의 답과 비교한다.

```python
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp


def project_simplex(y):
    s = np.sort(y)[::-1]
    nu_k = (np.cumsum(s) - 1) / np.arange(1, len(y) + 1)
    nu = nu_k[np.count_nonzero(s > nu_k) - 1]
    return np.maximum(y - nu, 0), nu


def solve_on_simplex(fun, grad, d):
    con = {"type": "eq", "fun": lambda p: p.sum() - 1,
           "jac": lambda p: np.ones(d)}
    res = minimize(fun, np.full(d, 1 / d), jac=grad, method="SLSQP",
                   bounds=[(1e-12, 1)] * d, constraints=con,
                   options={"ftol": 1e-15, "maxiter": 1000})
    return res.x, res.fun


rng = np.random.default_rng(0)
y = rng.normal(size=5)

x, nu = project_simplex(y)
w = np.maximum(nu - y, 0) - nu
dual = -0.5 * w @ w - w @ y - nu
x_num, primal = solve_on_simplex(
    lambda p: 0.5 * np.sum((p - y) ** 2), lambda p: p - y, 5)

tau = 0.5
p = np.exp(y / tau - logsumexp(y / tau))
p_num, neg_value = solve_on_simplex(
    lambda q: -y @ q + tau * np.sum(q * np.log(q)),
    lambda q: -y + tau * (np.log(q) + 1), 5)

eta, kappa = 0.4, 1.5
v = 2 * rng.normal(size=5)
soft = np.sign(v) * np.maximum(np.abs(v) - eta * kappa, 0)
prox = np.array([minimize_scalar(
    lambda a: kappa * abs(a) + (a - vi) ** 2 / (2 * eta),
    bounds=(-10, 10), method="bounded", options={"xatol": 1e-10}).x for vi in v])

print(f"사영 최대 차이: {np.max(np.abs(x - x_num)):.1e}")
print(f"원문제 값: {primal:.8f}, 쌍대함수 값: {dual:.8f}")
print(f"소프트맥스 최대 차이: {np.max(np.abs(p - p_num)):.1e}")
print(f"엔트로피 문제 최댓값: {-neg_value:.8f}")
print(f"tau * log Z: {tau * logsumexp(y / tau):.8f}")
print(f"연성 임계값 최대 차이: {np.max(np.abs(soft - prox)):.1e}")
```

```text
사영 최대 차이: 1.0e-12
원문제 값: 0.15496791, 쌍대함수 값: 0.15496791
소프트맥스 최대 차이: 8.5e-09
엔트로피 문제 최댓값: 0.98907643
tau * log Z: 0.98907643
연성 임계값 최대 차이: 1.2e-08
```

원문제 값은 수치 최적화가, 쌍대함수 값은 식 (7)의 승수를 식 (8)에 넣은 계산이 준다. 강쌍대성에 따라 두 값은 수치 오차 안에서 일치한다. 엔트로피 문제의 최댓값과 $\tau\log Z$도 같은 이유로 일치한다.

## 부호와 조건에서 결과가 갈리는 곳

**부등식의 방향.** 약쌍대성은 $f_i\le0$과 $\lambda_i\ge0$의 짝에 기대고 있다. $x\ge1$ 아래에서 $x^2$을 최소화할 때 제약은 $1-x\le0$으로 써야 한다. $\mathcal{L}=x^2+\lambda(1-x)$의 최소점은 $x=\lambda/2$이고 $g(\lambda)=\lambda-\lambda^2/4$는 $\lambda=2$에서 $p^\star=1$에 닿는다. 부호를 뒤집어 $x^2+\lambda(x-1)$로 쓰면 $g(\lambda)=-\lambda-\lambda^2/4$이므로 $\lambda\ge0$에서 얻는 가장 큰 하한은 0이고, 정상성을 $x=1$에 맞추려면 $\lambda=-2$가 필요하다. 등식 승수는 부호 제한이 없어 $\nu$를 $-\nu$로 써도 해가 같다.

**상보성의 역.** $f_i(\mathbf{x})<0$이면 $\lambda_i=0$이지만, $f_i(\mathbf{x})=0$이라고 $\lambda_i>0$인 것은 아니다. $x\le0$ 아래에서 $x^2$을 최소화하면 $x=0$에서 제약이 등호인데 $\lambda=0$이다. 비트 할당에서 $\ln2\cdot c_u=\lambda$인 단위도 $b_u=\mu_u=0$이다. 활성 좌표를 승수의 부호만으로 판정하면 이런 좌표를 놓친다.

**비볼록 문제의 KKT 점.** $-1\le x\le1$에서 $-x^2$을 최소화하면 $x=0$은 두 승수를 0으로 두고 KKT 조건을 모두 만족한다. 그러나 이 점은 구간 안의 최대점이고 최솟값 $-1$은 $x=\pm1$에 있다. 제약은 모두 아핀이고 목적함수만 볼록하지 않은 예다. 볼록성이 없으면 KKT 점은 후보일 뿐이다.

**승수와 정규화 계수의 관계.** 정규화 계수가 $\frac1\lambda$로 적히면 $\lambda$는 식 (9)의 $\tau$의 역수다. 이때 $\lambda$를 키우면 엔트로피 항이 약해지고 해는 뾰족해진다. $\tau$를 키우는 것과 반대 방향이다.

**근접 연산의 문턱.** 벌점 계수가 $\kappa$이고 스텝이 $\eta$이면 문턱은 $\kappa$가 아니라 $\eta\kappa$다. 스텝을 바꾸면서 문턱을 그대로 두면 다른 문제를 푸는 셈이 된다.

## 리뷰 수식에서 승수가 하는 일

- [RDKV](/posts/rdkv/): Theorem 3.3은 KKT 조건으로 비트 할당의 닫힌 해와 0비트 단위(eviction)를 얻고, 비트 폭을 이산화한 식 (6)에서는 약쌍대성이 최적값의 하한을 준다(Proposition A.3).
- [AdaGrad](/posts/adaptive-subgradient-methods-for-online-learning/): 가중 $\ell_1$ 공 투영의 해 $[v_i-\theta^\ast a_i]_+$는 단체 위 사영과 같은 구조이고, 한 스텝 분석(Lemma 16)은 이차식의 Fenchel 부등식으로 기울기의 쌍대 노름 항을 만든다.
- [Sinkhorn Distances](/posts/sinkhorn-distances-lightspeed-computation-of-opt/): 식 (2)의 라그랑지안을 $p_{ij}$로 미분해 해를 행 인자, $e^{-\lambda m_{ij}}$, 열 인자의 곱으로 분해한다.
- [PDQP](/posts/practical-and-optimal-first-order-method-for-lar/): 상보성 조건을 식 (6)과 같은 꼴의 고정점 조건 $y-[y-\eta(b-Ax)]_+=0$으로 바꿔 척도화된 KKT 잔차 $F_\xi(z)$를 정의하고, 이 잔차로 수렴 속도를 정하는 성장 상수를 해석한다.

## 참고문헌

- Stephen Boyd, Lieven Vandenberghe, *Convex Optimization*, Cambridge University Press 2004. <https://web.stanford.edu/~boyd/cvxbook/>
- Gabriel Peyré, Marco Cuturi, *Computational Optimal Transport*, arXiv 2018. <https://arxiv.org/abs/1803.00567>
