---
title: "Scale-Sensitive Shattering: Learnability and Evaluability at Optimal Scale"
seo_title: "Scale-Sensitive Shattering 논문 리뷰: 실수값 학습 이론의 최적 스케일"
date: 2026-12-25 08:05:00 +0900
permalink: /posts/scale-sensitive-shattering/
categories:
  - AI
  - Paper Review
tags: [paper-review, learning-theory, fat-shattering, covering-number, generative-model-evaluation]
description: "실수값 함수 클래스의 균등 수렴과 학습 가능성이 정확히 어느 스케일에서 fat-shattering 차원과 일치하는지 증명한 논문을 정리한다. 패킹을 우회한 커버링 증명과, 생성 모델 평가 지표가 추정 가능하거나 3배 오차에 묶인다는 이분법을 따라간다."
related: [in-implicit-generative-models, assessing-generative-models-via-precision-and-re, tree-wasserstein-distance-for-high-dimensional-d]
paper:
  authors: "Shashaank Aiyer, Yishay Mansour, Shay Moran, Han Shao, Tom Waknine"
  venue: "NeurIPS 2026"
  presentation: "Oral"
  institutions: ["University of Maryland", "Tel Aviv University", "Google Research", "Technion"]
  url: "https://openreview.net/forum?id=qoanAQUemS"
  arxiv: "https://arxiv.org/abs/2605.13684"
---

이진 분류에서는 VC 차원이 유한한 것, 균등 수렴이 성립하는 것, 학습할 수 있는 것이 모두 같은 말이다. 출력이 실수인 함수 클래스에서도 비슷한 정리가 있지만, 스케일 $\gamma$가 끼어들고 조건과 결론 사이에 상수배 손실이 남아 있었다. 이 논문은 균등 수렴에 남아 있던 2배의 손실을 없앤다. 상수를 다듬는 일처럼 보이지만, 그 2배가 사라지면서 생성 모델 평가에 관한 새로운 이분법이 증명된다. NeurIPS 2026 Main Track의 Best Paper 가운데 하나다.

## 폭 γ로 흩뜨리기: VC 차원의 실수값 버전

점 $x_1,\dots,x_d$와 기준값 $r_1,\dots,r_d$가 있다고 하자. 부호를 어떻게 배정하든 다음을 만족하는 $f\in\mathcal F$가 있으면 이 점들은 $\gamma$-흩뜨려진다(shattered).

$$
f(x_i)\ge r_i+\tfrac{\gamma}{2}\ \ (b_i=+1),\qquad
f(x_i)\le r_i-\tfrac{\gamma}{2}\ \ (b_i=-1)
$$

이런 점의 최대 개수가 $\gamma$-fat-shattering 차원 $\mathrm{fat}_\gamma(\mathcal F)$다. 위아래로 벌어진 폭이 $\gamma$라는 점에 주의해야 한다. 문헌에 따라 $\pm\gamma$로 정의하기도 하므로, 다른 논문의 상수와 비교할 때는 이 관례부터 맞춰야 한다. $\{0,1\}$ 값 함수에 $\gamma<1$을 쓰면 VC 차원과 같아진다.

비교할 두 성질도 스케일을 가진다.

- **$\gamma$-균등 수렴**: 표본이 충분하면 모든 $f$에서 표본 평균과 기댓값의 차이가 동시에 $\gamma+\varepsilon$ 이하다.
- **$\gamma$-학습 가능성**: 절대 오차 기준으로 클래스 안의 최선보다 $\gamma+\varepsilon$ 이내로 나쁜 예측기를 표본에서 얻을 수 있다.

표본을 늘리면 $\varepsilon$은 줄지만 $\gamma$는 남는다. 따라서 $\gamma$ 앞의 상수는 데이터로 없앨 수 없는 오차의 크기를 정한다.

## 세 조건이 만나는 정확한 스케일

유계인 $\mathcal F\subset[-R,R]^{\mathcal X}$와 $\gamma>0$에 대해 다음 세 조건은 동치다(정리 1).

1. $\mathcal F$는 $\gamma/2$-학습 가능하다.
2. $\mathcal F$는 $\gamma$-균등 수렴을 만족한다.
3. 모든 $\gamma'>\gamma$에서 $\mathrm{fat}_{\gamma'}(\mathcal F)<\infty$다.

1에서 3, 2에서 3으로 가는 방향은 Bartlett과 Long이 이미 보였다. 3에서 1로 가는 방향도 Long의 2001년 결과다. 새로 증명한 것은 3에서 2로 가는 방향이다.

| 결과 | fat-shattering 차원이 스케일 γ에서 유한할 때 보장하는 것 |
|---|---|
| Alon 등 (1997) | $c\gamma$-균등 수렴, $c\ge10$ |
| Bartlett·Long (1998) | 모든 $c>2$에서 $c\gamma$-균등 수렴 |
| Long (2001) | $\gamma/2$보다 큰 모든 스케일에서 학습 가능, 표본 수 $\tilde O(d/\varepsilon^3)$ |
| 이 논문 | $\gamma$-균등 수렴과 $\gamma/2$-학습 가능, 표본 수 $\tilde O(d/\varepsilon^2)$ |

$\varepsilon^{-2}$은 로그 인자를 빼면 최적이다. 로그 인자를 없앨 수 있는지는 열려 있다.

## 패킹을 거치면 2배를 잃는다

균등 수렴 증명은 함수 클래스를 유한 개의 대표로 덮는 문제로 바뀐다. 점 $n$개 위에서 모든 $f$를 $\ell_\infty$ 거리 $\gamma$ 이내로 덮는 데 필요한 함수의 수를 $N(\mathcal F,\gamma,n)$, 그 로그를 엔트로피 $H(\mathcal F,\gamma,n)$이라 하자. 보조정리 3은 다음을 보인다.

$$
H(\mathcal F,\tfrac{\gamma}{2}+\varepsilon,n)=o(n)\ \ (\forall\varepsilon>0)
\quad\Longrightarrow\quad
\gamma\text{-균등 수렴}
$$

$\gamma/2$가 $\gamma$로 커지는 까닭은 대칭화에 있다. 진짜 기댓값을 두 번째 표본의 평균으로 바꾸면 함수마다 두 평균이 나오고, 각각을 덮개로 근사할 때 오차가 한 번씩 붙는다.

기존 증명은 덮개 대신 패킹, 곧 서로 $\gamma$ 넘게 떨어진 함수의 최대 개수를 셌다. 패킹은 조합론으로 다루기 쉽고, 최대 패킹은 저절로 같은 반지름의 덮개가 된다. 그러나 이렇게 얻은 덮개의 반지름은 $\gamma$다. 필요한 $\gamma/2$의 두 배이므로 결론도 $2\gamma$-균등 수렴에 머문다. 이 손실을 피하려면 덮개를 직접 만들어야 하고, 덮개의 중심은 $\mathcal F$에 속하지 않는 함수일 수도 있다.

## 중간 영역을 비워 두고 덮개를 반복해서 좁힌다

증명은 실수값 함수를 세 값의 부분 함수로 바꾸는 데서 시작한다. $\mathcal F\subset[-\frac r2,\frac r2]^{\mathcal X}$, $\mathrm{fat}_\gamma(\mathcal F)=d$라 하자.

$$
h_f(x)=
\begin{cases}
1 & f(x)\ge \gamma/2\\
-1 & f(x)\le -\gamma/2\\
\text{undefined} & \text{otherwise}
\end{cases}
$$

$h_f$들이 어떤 점들을 흩뜨린다면 $\mathcal F$도 기준값 0으로 그 점들을 $\gamma$-흩뜨린다. 그래서 이 부분 개념 클래스의 VC 차원은 $d$ 이하다. 여기에 Alon, Hanneke, Holzman, Moran의 정리를 쓰면, 비어 있는 곳을 적당히 채운 완전한 $\pm1$ 함수 $n^{7d\log n}$개로 모든 $h_f$를 나타낼 수 있다.

$h(x)=1$이면 $f(x)$는 $-\gamma/2$ 이하일 수 없으므로 $(-\frac\gamma2,\frac r2]$에 있다. $h(x)=-1$이면 $[-\frac r2,\frac\gamma2)$에 있다. 두 구간의 길이는 모두 $\frac{r+\gamma}{2}$이므로, 구간의 중점을 대표값으로 고르면 오차는 $\frac{r+\gamma}{4}$ 이하다. 처음 값의 범위는 반지름 $\frac r2$인 공이었고, 부호 한 번으로 거의 절반이 됐다.

반지름 $\rho$인 공마다 같은 작업을 반복하면 $r=2\rho$이므로 반지름은 다음처럼 바뀐다.

$$
\rho\ \longmapsto\ \frac{2\rho+\gamma}{4}=\frac{\rho}{2}+\frac{\gamma}{4}
$$

이 점화식의 고정점은 $\rho=\gamma/2$이고, 고정점과의 차이는 매번 절반이 된다. 반복할 때마다 덮개의 크기에 $n^{7d\log n}$이 곱해지므로, $\gamma/2+\varepsilon$에 도달하는 데 필요한 약 $\log(R/\varepsilon)$번을 모두 합하면 다음을 얻는다.

$$
H(\mathcal F,\tfrac\gamma2+\varepsilon,n)\le 14\,d\,\log\frac{2R}{\varepsilon}\,\log^2 n
$$

$n$보다 훨씬 느리게 커지므로 보조정리 3의 조건을 만족한다. 고정점이 정확히 $\gamma/2$라는 사실이 최적 스케일을 만든다.

## 엔트로피의 세 구간과 남은 빈칸

임계 스케일을 $\gamma^\star=\inf\{\gamma>0:\mathrm{fat}_\gamma(\mathcal F)<\infty\}$라 하면 덮개의 크기는 세 구간으로 나뉜다(정리 2).

$$
H(\mathcal F,\gamma,n)=
\begin{cases}
\Theta(n) & \gamma\in(0,\gamma^\star/2)\\
O(\log^2 n) & \gamma\in(\gamma^\star/2,\,2\gamma^\star]\\
O(\log n) & \gamma\in(2\gamma^\star,R)
\end{cases}
$$

Alon 등은 1997년에 $\log^2 n$을 $\log n$으로 줄일 수 있는지 물었다. 답은 스케일에 따라 갈린다. $2\gamma^\star$보다 크면 언제나 가능하다. $\gamma^\star$보다 작으면 $\Omega(\log^{2-o(1)}n)$이 필요한 클래스가 있어 일반적으로는 불가능하다.

$\log n$ 상한은 표본 압축으로 얻는다. 정리 1을 $\mathcal F$에 한 번, 함수와 점의 역할을 바꾼 쌍대 클래스에 한 번 적용하면, 표본의 크기와 무관한 상수 개의 점만으로 $f$를 $2\gamma+\varepsilon$ 이내로 복원할 수 있다. 균등 수렴을 두 번 쓰므로 $\gamma$가 두 번 더해진다. 상수 $k$개의 점과 이산화한 함숫값을 고르는 방법은 $n$의 다항식 개수이고, 그 로그가 $O(\log n)$이다.

모든 스케일에서 $\mathrm{fat}_\gamma$가 유한하면 $\gamma^\star=0$이므로, 고정된 모든 $\gamma$가 세 번째 구간에 들어간다. VC 차원이 유한한 이진 클래스에서 Sauer–Shelah 보조정리가 주는 $O(\log n)$과 맞아떨어진다.

경계 $\gamma=\gamma^\star/2$에서는 클래스에 따라 엔트로피가 0일 수도, $\Omega(n/\log n)$일 수도 있다. $\gamma^\star<\gamma\le2\gamma^\star$에서 $\log^2 n$이 실제로 필요한지는 모른다.

## 생성 모델 평가: 값을 추정하거나, 3배 오차를 받아들이거나

생성 모델 $q$와 실제 분포 $q^\star$의 차이를 재는 적분 확률 거리(integral probability metric, IPM)는 시험 함수 클래스 $\mathcal F$로 정의한다.

$$
d_{\mathcal F}(q,q^\star)=\sup_{f\in\mathcal F}\left|\mathbb E_q[f]-\mathbb E_{q^\star}[f]\right|
$$

$[0,1]$ 값의 모든 가측 함수를 쓰면 전변동 거리, 1-립시츠 함수를 쓰면 [Wasserstein-1 거리](/posts/tree-wasserstein-distance-for-high-dimensional-d/)다. $q^\star$에서는 표본만 얻을 수 있다고 할 때 두 가지를 물을 수 있다.

- **추정 가능(estimable)**: 표본으로 $d_{\mathcal F}(q,q^\star)$의 값을 $\varepsilon$ 이내로 알 수 있는가?
- **$c$-약평가 가능($c$-weakly evaluable)**: 두 모델 중 하나를 골랐을 때, 그 거리가 다른 모델 거리의 $c$배 $+\,\varepsilon$ 이내임을 보장할 수 있는가?

정리 3에 따르면 유계 IPM은 두 종류뿐이다. 모든 스케일에서 fat-shattering 차원이 유한하면 값을 추정할 수 있다. 어떤 스케일에서 무한하면 $c=3$은 항상 가능하지만 $c<3$은 불가능하다. 1과 3 사이의 배수가 최적인 지표는 없다.

$c=3$이 왜 항상 가능한지는 짧게 확인할 수 있다. 두 후보 $q_1,q_2$를 가장 잘 구분하는 시험 함수 $f$ 하나를 고르고, $q^\star$ 표본에서 잰 $f$의 평균에 더 가까운 모델을 택한다. $q_1$을 택했다면 추정 오차를 무시할 때

$$
d_{\mathcal F}(q_1,q_2)\approx|\mathbb E_{q_1}f-\mathbb E_{q_2}f|
\le 2\,|\mathbb E_{q_2}f-\mathbb E_{q^\star}f|
\le 2\,d_{\mathcal F}(q_2,q^\star)
$$

이고, 삼각부등식에서 $d_{\mathcal F}(q_1,q^\star)\le d_{\mathcal F}(q_1,q_2)+d_{\mathcal F}(q_2,q^\star)\le 3\,d_{\mathcal F}(q_2,q^\star)$를 얻는다. 함수 하나의 평균만 재면 되므로 $\mathcal F$가 아무리 복잡해도 통한다.

## 2배 손실이 있으면 이분법이 증명되지 않는 이유

어려운 쪽은 3보다 나은 배수가 없다는 증명이다. 전변동 거리에서는 이미 알려진 구성이 있다.

![두 후보 분포와 그로부터 만든 실제 분포의 예](/assets/img/posts/scale-sensitive-shattering/figure1.png){: w="600" }
_그림 1. 위의 두 줄은 후보 q₁과 q₂, 아래 두 줄은 실제 분포의 예다. 진한 막대는 블록마다 무작위로 하나 고른 원소에 질량을 몰아준 것이다. 논문 Figure 1._

실제 분포는 $q_1$이나 $q_2$에서 출발해 블록마다 원소 하나를 무작위로 골라 질량을 몰아주고, 반대쪽 블록에서는 고른 원소를 비워 만든다. 블록이 표본 수의 제곱보다 충분히 많으면 한 블록에서 표본이 두 번 나올 일이 드물다. 어느 원소가 선택됐는지 표본으로 알 수 없으므로 두 출발점을 구분하지 못하고, 적어도 $1/3$의 확률로 틀린 쪽을 고른다. 이때 거리의 비는 $\frac{3-\beta}{1+\beta}$이고, 구성 변수 $\beta$를 0으로 보내면 3에 가까워진다.

논문은 이 전변동 문제를 임의의 $d_{\mathcal F}$ 안에 심는다. $\gamma^\star$ 바로 아래 스케일 $\gamma^-$에서 흩뜨려지는 큰 집합을 잡고, 서로 겹치지 않는 표본 묶음의 균등분포 $P_1,\dots,P_n$을 원소로 쓴다. 이 분포들을 섞은 $P_\alpha,P_\beta$ 사이에는 다음이 성립한다.

$$
\gamma^-\cdot\mathrm{TV}(\alpha,\beta)\ \lesssim\ d_{\mathcal F}(P_\alpha,P_\beta)\ \lesssim\ \gamma^+\cdot\mathrm{TV}(\alpha,\beta)
$$

왼쪽은 흩뜨리기에서 바로 나온다. 오른쪽은 묶음끼리의 거리가 $\gamma^+$를 넘지 않는다는 사실, 곧 스케일 $\gamma^+$의 균등 수렴이 필요하다. $\gamma^-$와 $\gamma^+$를 모두 $\gamma^\star$로 보내면 $d_{\mathcal F}$는 전변동 거리에 상수를 곱한 것과 같아지고, 거리의 비 3이 그대로 옮겨진다.

기존 정리를 쓰면 오른쪽 상수가 $2\gamma^+$다. 위아래 상수의 비가 2이면 거리의 비 3은 $3/2$까지만 보장되므로 최적성을 말할 수 없다. 스케일의 상수를 정확히 맞춰야 정성적인 이분법이 나온다는 논문의 주장은 여기서 확인된다.

## 유한한 데이터와 실제 지표로 옮길 때

이 정리는 불가능성의 원인을 $\mathcal F$의 풍부함에서 찾는다. 시험 함수가 너무 많으면 실제 분포의 표본만으로는 거리의 값을 알 수 없고, 두 모델의 순위도 거리가 3배 넘게 차이 날 때만 보장된다. 다음 조건은 따로 확인해야 한다.

- **무한한 정의역**: 원소가 $N$개인 정의역에서는 모든 유계 IPM을 $O(N/\varepsilon^2)$개의 표본으로 추정할 수 있다. 실제 데이터에서는 가능과 불가능의 문제가 표본 수의 문제로 바뀐다. $c$가 3에서 1로 줄 때 필요한 표본이 어떻게 늘어나는지는 저자들도 열린 문제로 남겼다.
- **최악의 분포**: 하한은 알고리즘을 속이도록 만든 분포에서 나온다. 자연 이미지처럼 구조가 있는 분포에서도 3배 오차가 생긴다는 뜻은 아니다.
- **모델에 대한 접근**: 후보 모델의 기댓값은 계산할 수 있다고 가정하고, 표본 오차는 $q^\star$ 쪽에만 둔다.
- **지표의 종류**: 정리는 유계 IPM에 관한 것이다. FID처럼 IPM이 아닌 지표에는 바로 적용되지 않는다.

그래도 평가 지표를 설계할 때 쓸 수 있는 기준은 남는다. 시험 함수 클래스를 늘리면 더 많은 차이를 잡아낼 수 있지만, 모든 스케일에서 fat-shattering 차원이 유한한 범위를 넘는 순간 값을 추정할 수 없다. 판별자를 시험 함수로 쓰는 [암묵적 생성 모델의 학습](/posts/in-implicit-generative-models/)이나 [정밀도와 재현율로 나눈 생성 모델 평가](/posts/assessing-generative-models-via-precision-and-re/)를 볼 때도, 지표가 무엇을 구분하는지와 함께 유한한 표본으로 그 값을 알 수 있는지를 물어야 한다.
