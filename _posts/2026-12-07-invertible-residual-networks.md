---
title: "Invertible Residual Networks"
seo_title: "i-ResNet 논문 리뷰: ResNet을 되돌릴 수 있게 만드는 조건"
date: 2026-12-07 10:00:00 +0900
permalink: /posts/invertible-residual-networks/
categories:
  - AI
  - Paper Review
tags: [paper-review, invertible-network, normalizing-flow, spectral-normalization, lipschitz]
description: "잔차 함수의 립시츠 상수를 1 미만으로 묶어 ResNet 블록을 고정점 반복으로 되돌리는 i-ResNet의 부록 증명과 실험 세부를 정리한다. 역변환 조건, 로그 행렬식의 범위, 거듭제곱 급수 절단의 편향·기울기 오차 상한과 역변환·학습 시간을 다룬다."
related: [deep-residual-learning, neural-ordinary-differential-equations]
paper:
  venue: "ICML 2019"
  presentation: "Oral"
  institutions: ["University of Bremen", "Vector Institute", "University of Toronto"]
---

Invertible Residual Networks는 잔차 블록 $F=I+g$에서 잔차 함수 $g$의 립시츠 상수(Lipschitz constant)를 1 미만으로 묶는다. 이 조건으로 ResNet 블록을 고정점 반복(fixed-point iteration)으로 되돌릴 수 있게 만든 모델이 i-ResNet이다. 같은 조건은 야코비안 행렬식의 부호와 크기를 제한하고, 로그 행렬식을 거듭제곱 급수(power series)로 잘라 추정할 때 생기는 편향과 기울기 오차에도 상한을 준다.

이 글은 논문 부록 A~E를 따라 이 성질들의 증명과 실험 세부를 정리한다. 역변환 가능성은 CIFAR10에서 학습한 모델의 층별 특잇값, CIFAR10과 MNIST에서의 역변환 재구성, CIFAR10 모델에서 고정점 반복 횟수에 따른 재구성 오차로 확인한다. 이와 별도로 Glow 대비 순전파·역전파 시간 비교와 로그 행렬식 추정량의 편향 측정도 함께 본다.

## 잔차 블록을 후진 오일러 고정점 반복으로 되돌리는 조건

ResNet $F_\theta$는 블록 $F^t_\theta=I+g_{\theta_t}$의 합성이므로, 블록마다 역변환이 가능하면 전체도 역변환이 가능하다. 블록의 입력을 $x_t$, 출력을 $x_{t+1}=x_t+g_{\theta_t}(x_t)$라 하면 입력을 되찾는 식은 다음과 같다.

$$x_t = x_{t+1}-g_{\theta_t}(x_t)$$

이 식에서는 미지수 $x_t$가 우변의 $g_{\theta_t}$ 안에도 들어 있다. Theorem 1의 증명은 $g_{\theta_t}=hf_{\theta_t}$로 두고 이 식을 후진 오일러(backward Euler) 이산화 $x_t=x_{t+1}-hf_{\theta_t}(x_t)$로 읽은 뒤, 반복식으로 바꾼다.

$$x_t^0 := x_{t+1}, \qquad x_t^{k+1} := x_{t+1}-g_{\theta_t}(x_t^k) \tag{6}$$

반복이 수렴하면 극한 $x_t=\lim_{k\to\infty}x_t^k$가 고정점이다. 증명은 $g_{\theta_t}:\mathbb{R}^d\to\mathbb{R}^d$를 바나흐 공간 위의 연산자로 보고, 수축(contraction) 조건 $\operatorname{Lip}(g_{\theta_t})<1$이면 바나흐 고정점 정리(Banach fixed point theorem)에 의해 수렴이 보장된다고 결론짓는다. 반복 사상 $x\mapsto x_{t+1}-g_{\theta_t}(x)$에서 두 점의 상의 차이는 $g_{\theta_t}$ 값의 차이와 부호만 다르다. 따라서 이 사상의 립시츠 상수는 $g_{\theta_t}$의 립시츠 상수와 같고, 조건은 잔차 함수 하나에만 걸린다.

같은 조건은 Zhao et al. (2019)의 부록 D에도 나온다. 논문의 Remark 5에 따르면 그 증명은 역함수를 수렴하는 노이만 급수(Neumann series)로 주기 때문에, 잔차 블록의 정의역을 유계 집합으로 제한하고 선형 $g$에만 적용된다. 바나흐 고정점 논법은 $g$의 선형성을 쓰지 않으므로 비선형 잔차 블록에도 그대로 적용된다.

식 (6)을 코드로 옮기면 블록 하나의 역변환은 출력값을 초기값으로 둔 반복이다. 전체 네트워크는 순방향의 역순으로 블록을 하나씩 되돌린다.

```python
def invert_block(g, y, n_iter):
    # y = x + g(x)를 만족하는 x를 찾는다 (식 (6))
    x = y                     # x^0 := x_{t+1}
    for _ in range(n_iter):
        x = y - g(x)          # x^{k+1} := x_{t+1} - g(x^k)
    return x

def invert(gs, y, n_iter):
    # gs: 순방향에서 적용한 순서대로 나열한 잔차 함수
    for g in reversed(gs):
        y = invert_block(g, y, n_iter)
    return y
```

반복 1회에 $g$를 한 번 평가하므로 역변환 비용은 반복 횟수에 비례한다. 실험에서 쓴 반복 횟수와 실제 소요 시간은 뒤의 역변환 검증과 Figure 8 결과에서 다룬다.

> 수렴 보장은 학습이 끝난 뒤에도 각 블록이 $\operatorname{Lip}(g)<1$을 지킬 때만 성립한다. 이 조건을 강제하지 않은 블록에서는 반복 횟수를 늘려도 수렴이 보장되지 않는다.
{: .prompt-warning }

## 역함수의 립시츠 상한 1/(1−L)과 단사성

$L=\operatorname{Lip}(g)<1$인 잔차 층 $F=I+g$에 대해 Lemma 2의 증명은 순방향과 역방향의 립시츠 상수를 함께 묶는다. 순방향 상한 $\operatorname{Lip}(F)\le 1+L$은 립시츠 상수의 덧셈에서 바로 나온다고만 적혀 있다. 삼각부등식으로 풀어 쓰면 다음과 같다.

$$\lVert F(x)-F(y)\rVert_2 \le \lVert x-y\rVert_2+\lVert g(x)-g(y)\rVert_2 \le (1+L)\lVert x-y\rVert_2$$

역방향은 $F(x)-F(y)=(x-y)-\big(-g(x)+g(y)\big)$로 묶은 데서 출발한다. 여기에 식 (7)의 역삼각부등식(reverse triangle inequality)과 $g$의 립시츠 상수를 차례로 적용하고 사슬을 줄이면 다음과 같다.

$$\lVert F(x)-F(y)\rVert_2 \ge \lVert x-y\rVert_2-\lVert g(x)-g(y)\rVert_2 \ge (1-L)\lVert x-y\rVert_2$$

$F^{-1}$이 전사이므로 임의의 $z,w\in\mathbb{R}^d$에 대해 $x=F^{-1}(z)$, $y=F^{-1}(w)$로 둘 수 있다. 이를 대입하면 모든 $z,w$에서 다음이 성립한다.

$$\frac{1}{1-L}\lVert z-w\rVert_2 \ge \lVert F^{-1}(z)-F^{-1}(w)\rVert_2$$

하한 $(1-L)\lVert x-y\rVert_2$는 $F$가 서로 다른 두 입력을 얼마나 가깝게 붙일 수 있는지를 제한한다. $1-L>0$이면 이 부등식에서 $F(x)=F(y)$는 곧바로 $x=y$를 뜻하므로, 하한 자체가 단사성을 준다. 역함수의 상한 $1/(1-L)$은 출력 공간의 거리가 입력 공간에서 최대 몇 배로 벌어질 수 있는지를 나타낸다.

이 절에 쓰인 식의 유도는 [립시츠 상수와 스펙트럼 노름](/posts/math-lipschitz/)에서 다룬다.

## Lip(g)<1이 야코비안 행렬식을 양수로 고정하는 방식

$x\in\mathbb{R}^d$에서 $g$의 $d\times d$ 야코비안을 $J_g(x)$라 하면 잔차 층의 야코비안은 $J_F(x)=I+J_g(x)$다. Lemma 6은 $\operatorname{Lip}(g)<1$일 때 모든 $x$에서 $\lvert\det J_F(x)\rvert=\det J_F(x)$임을 보인다. 증명의 첫 단계에서 고윳값은 $\lambda_i(J_F)=\lambda_i(J_g)+1$로 1만큼 이동한다. 다음으로 $\operatorname{Lip}(g)<1$이므로 모든 $x$에서 $\lVert J_g(x)\rVert_2<1$이고, 스펙트럼 반경(spectral radius)은 스펙트럼 노름을 넘지 않으므로 $\lvert\lambda_i(J_g)\rvert<1$이다. 그러면 $\operatorname{Re}(\lambda_i(J_F))>0$이 되고, 증명은 이로부터 $\det J_F=\prod_i(\lambda_i(J_g)+1)>0$을 결론짓는다.

보조정리의 문장은 고윳값이 양수라고 쓰지만, 증명이 직접 보이는 것은 고윳값의 실수부가 양수라는 점이다. 실수부만으로 행렬식의 부호가 정해지는 이유는 다음처럼 보충할 수 있다. $J_F$는 실수 행렬이므로 복소 고윳값은 켤레쌍으로 나오고, 한 쌍의 곱 $\lambda\bar\lambda=\lvert\lambda\rvert^2$은 양수다. 실수 고윳값은 실수부가 곧 값이므로 그대로 양수다.

이 결과로 로그 행렬식을 절댓값 없이 $\ln\det(I+J_g)$로 쓸 수 있다. Lemma 7의 증명은 이 양수성을 써서 로그를 블록별 합으로 나누고, 아래의 거듭제곱 급수도 절댓값 없는 $\ln\det(I+J_g)$를 대상으로 한다.

$T$개 블록 $F^t_\theta=I+g_{\theta_t}$를 합성한 $F_\theta=F^1_\theta\circ\cdots\circ F^T_\theta$를 보자. Lemma 7은 모든 $x\in\mathbb{R}^d$에서 다음 범위를 준다.

$$d\sum_{t=1}^{T}\ln\big(1-\operatorname{Lip}(g_t)\big) \le \ln\lvert\det J_F(x)\rvert \le d\sum_{t=1}^{T}\ln\big(1+\operatorname{Lip}(g_t)\big)$$

증명은 합성 함수의 야코비안이 블록 야코비안의 곱이라는 점에서 시작한다. Lemma 6의 양수성 덕분에 로그를 블록별 합으로 나눌 수 있다.

$$\ln\lvert\det J_F(x)\rvert=\ln\Big(\prod_{t=1}^{T}\det J_{F^t}(x)\Big)=\sum_{t=1}^{T}\ln\det J_{F^t}(x)$$

각 블록의 행렬식은 특잇값(singular value)으로 위아래를 막는다. 행렬 $A$의 최대 특잇값을 $\sigma_1$, 최소 특잇값을 $\sigma_d$라 하면 다음이 성립한다.

$$\sigma_d(A)^d \le \prod_i\sigma_i(A)=\lvert\det A\rvert \le \sigma_1(A)^d$$

증명은 여기에 블록 야코비안의 특잇값 경계를 넣고 로그를 취해 결론을 얻는다. 논문의 증명에는 이 경계가 $\sigma_i(J_{F^t})\le 1+\operatorname{Lip}(g_t)$, $\sigma_d(J_{F^t})\le 1-\operatorname{Lip}(g_t)$로 인쇄되어 있다. Lemma 7의 하한에 필요한 것은 최소 특잇값의 하한 $\sigma_d(J_{F^t})\ge 1-\operatorname{Lip}(g_t)$이고, 이 방향은 Lemma 2의 두 부등식에서 보충 유도할 수 있다. 야코비안이 존재한다는 전제에서 $y=x+\epsilon v$로 두고 $\epsilon\to0$을 취하면, 순방향 상한은 모든 단위벡터 $v$에 대해 $\lVert J_{F^t}v\rVert_2\le 1+\operatorname{Lip}(g_t)$를, 역삼각부등식의 하한은 $\lVert J_{F^t}v\rVert_2\ge 1-\operatorname{Lip}(g_t)$를 준다. 즉 $\sigma_1(J_{F^t})\le 1+\operatorname{Lip}(g_t)$이고 $\sigma_d(J_{F^t})\ge 1-\operatorname{Lip}(g_t)$다. 이를 위 부등식에 넣고 로그를 취하면 블록마다 다음 범위가 나오고, $t$에 대해 더한 것이 Lemma 7이다.

$$d\ln\big(1-\operatorname{Lip}(g_t)\big)\le\ln\det J_{F^t}(x)\le d\ln\big(1+\operatorname{Lip}(g_t)\big)$$

블록 하나가 만드는 로그 부피 변화는 이처럼 립시츠 상수와 차원으로 제한된다. 큰 부피 변화는 여러 블록에 나눠 누적해야 한다고 해석할 수 있다.

이 절에 쓰인 식의 유도는 [야코비안과 변수변환, Hutchinson 대각합 추정](/posts/math-change-of-variables/)에서 다룬다.

## 로그 행렬식 거듭제곱 급수를 n항에서 자를 때의 편향 상한

Theorem 4의 증명은 $\ln\det(I+J_g)$를 다음 급수로 놓고 미분한다.

$$\ln\det\big(I+J_g\big)=\sum_{k=1}^{\infty}(-1)^{k+1}\frac{\operatorname{tr}(J_g^k)}{k}$$

Theorem 3 증명의 식 (8) 첫 줄에서 근사 오차는 $k=n+1$부터의 꼬리다. 따라서 $PS(J_g,n)$은 이 급수의 첫 $n$항 합으로 읽힌다. 증명은 근사 대상을 $\operatorname{tr}\ln(J_g)$로 표기하는데, 오차가 위 급수의 꼬리와 같으므로 위 급수의 값 $\ln\det(I+J_g)$를 가리키는 것으로 읽힌다. 오차의 상한은 꼬리의 각 항에서 부호를 지우고 대각합(trace)을 위에서 막는 순서로 얻는다.

$$\lvert PS(J_g,n)-\operatorname{tr}\ln(J_g)\rvert=\Big\lvert\sum_{k=n+1}^{\infty}(-1)^{k+1}\frac{\operatorname{tr}(J_g^k)}{k}\Big\rvert \le d\sum_{k=n+1}^{\infty}\frac{\operatorname{Lip}(g)^k}{k}$$

마지막 부등호(식 (8))는 식 (9)의 논법인 다음 대각합 상한에서 온다.

$$\lvert\operatorname{tr}(J_g^k)\rvert \le \sum_{i}\lvert\lambda_i(J_g^k)\rvert \le d\,\rho(J_g^k) \le d\lVert J_g^k\rVert_2 \le d\lVert J_g\rVert_2^k \le d\operatorname{Lip}(g)^k$$

대각합은 고윳값 $d$개의 합이다. 각 고윳값의 크기는 스펙트럼 반경 이하이고, 스펙트럼 반경은 스펙트럼 노름 이하다. 거듭제곱의 노름은 노름의 거듭제곱 이하이고, 야코비안의 노름은 립시츠 상수 이하다. 차원 $d$는 고윳값의 개수로 상한에 들어온다.

전체 급수 $\sum_{k=1}^{\infty}\operatorname{Lip}(g)^k/k=-\ln(1-\operatorname{Lip}(g))$에서 첫 $n$항을 빼면 꼬리가 닫힌 형태가 된다.

$$\lvert PS(J_g,n)-\operatorname{tr}\ln(J_g)\rvert \le -d\Big(\ln\big(1-\operatorname{Lip}(g)\big)+\sum_{k=1}^{n}\frac{\operatorname{Lip}(g)^k}{k}\Big)$$

부호를 정리하면 이 상한은 무한 급수 $-\ln(1-\operatorname{Lip}(g))$와 첫 $n$항 부분합의 차이에 $d$를 곱한 값이다. 그래서 $n$이 커질수록 상한은 0으로 간다. 무한 급수는 $\operatorname{Lip}(g)<1$에서만 유한하므로 급수 근사도 수축 조건에 기댄다. 상한이 $d$, $\operatorname{Lip}(g)$, $n$만으로 정해지므로 네트워크를 실행하지 않고 필요한 항 수를 정하는 데 쓸 수 있는 형태다.

실험에서 이 근사를 쓰는 방식은 모델마다 다르다. toy 밀도 실험은 전체 야코비안을 구성해 학습과 시각화 모두에서 로그 밀도 변화를 정확히 계산했다. MNIST·CIFAR10 생성 모델은 학습 내내 로그 행렬식을 거듭제곱 급수 근사로 추정하며, MNIST 모델은 10항, CIFAR10 모델은 5항을 쓴다. 평가에서는 먼저 논문 본문 3.3절에 제시된 경계로 편향이 .0001 bit/dim 미만이 되는 항 수를 정한다. 그다음 확률적 대각합 추정에 쓰는 Hutchinson 추정량(Hutchinson's estimator)의 표본을 표준오차가 .0001 bit/dim 미만이 될 만큼 평균한다. 절단 편향과 확률적 추정의 분산을 이렇게 나눠 통제해, 저자들은 보고하는 bit/dim이 .0002 허용오차 안에서 정확하다고 밝힌다.

부록 E는 학습에 쓴 추정량의 편향을 수치로 측정한다. 전수 계산(brute-force)한 참값과 추정량의 평균·표준편차를 급수 항 수를 늘려가며 비교했고, 결과는 테스트 예제 1000개의 평균이다. 10항 이후 편향은 무시할 수준이고, 20항 이후에는 수치적으로 0이다.

![급수 항 수에 따른 로그 행렬식 추정값과 참값](/assets/img/posts/invertible-residual-networks/figure9.png){: w="700" }
_그림 1. 원문 Figure 9. 거듭제곱 급수 항 수에 따른 로그 행렬식 추정값(bits/dim)의 평균±표준편차(주황)와 전수 계산한 참값(검은 선). 항 수가 늘수록 평균이 참값에 붙고, 남는 폭은 확률적 대각합 추정의 분산이다._

이 측정에서 편향이 무시할 수준이 된 것은 10항 이후였으므로, 5항으로 자르는 CIFAR10 학습 목적함수에는 절단 편향이 남을 수 있다. 보고 수치의 편향은 앞의 평가 절차에서 항 수를 따로 정해 통제한다.

## 절단한 급수의 기울기 오차가 c^n으로 줄어드는 조건과 ELU

생성 모델은 로그 행렬식 추정량을 매개변수로 미분해 학습하므로, 값의 절단 오차와 별도로 기울기의 절단 오차를 따져야 한다. Theorem 4의 증명은 급수를 미분하고 대각합의 선형성을 써서 다음을 얻는다.

$$\frac{\partial}{\partial\theta_i}\ln\det\big(I+J_g(x,\theta)\big)=\operatorname{tr}\Big(\sum_{k=0}^{\infty}(-1)^k J_g^k(x,\theta)\frac{\partial J_g(x,\theta)}{\partial\theta_i}\Big)$$

$J_g^k$를 미분할 때 나오는 계수 $k$가 분모의 $k$와 상쇄된다. 그래서 기울기 급수에는 값의 급수에 있던 $1/k$ 감쇠가 없다. 기울기 오차는 매개변수 $p$개에 대한 $\infty$-노름, 즉 좌표별 오차의 최댓값으로 잰다.

$$\lVert\nabla_\theta PS(J_g(\theta),\infty)-\nabla_\theta PS(J_g(\theta),n)\rVert_\infty=\max_{i=1,\ldots,p}\Big\lvert\frac{\partial}{\partial\theta_i}PS(J_g(\theta),\infty)-\frac{\partial}{\partial\theta_i}PS(J_g(\theta),n)\Big\rvert$$

임의의 좌표 $i$를 고정하고 식 (9)와 같은 논법을 쓰면, 식 (10)이 꼬리의 각 항을 $d\operatorname{Lip}(g)^k\lVert\partial J_g(x,\theta)/\partial\theta_i\rVert_2$로 묶는다. 이제 $\lVert\partial J_g/\partial\theta_i\rVert_2$가 유계임을 보여야 하고, 이 단계에서 잔차 블록의 설계가 들어온다. 증명은 블록이 원소별로 작용하는 축소적 활성화 $\phi$(따라서 $\phi'(\cdot)<1$)와 선형 층 $N$개 $W_1,\ldots,W_N$으로 이루어진다고 가정한다. 그러면 야코비안은 행렬곱으로 쓸 수 있다.

$$J_g(x,\theta)=W_N^TD_N\cdots W_1^TD_1,\qquad D_i=\operatorname{diag}\big(\phi'(z_{i-1})\big)$$

여기서 $z_{i-1}\in\mathbb{R}^d$는 사전 활성화(pre-activation)다. 이 곱을 가중치로 다시 미분해야 하므로 이중 역전파(double backpropagation; Drucker & Lecun, 1992)가 필요하다. 상한에는 다섯 종류의 항이 나타나고, 증명은 각각을 다음처럼 묶는다.

| 식 | 대상 | 경계 |
|---|---|---|
| (11) | 가중치 $\lVert W_i^T\rVert_2$ | $\le \operatorname{Lip}(g)$ |
| (12) | 활성화 도함수 $\lVert D_i\rVert_2$ | $\le$ const |
| (13) | $\lVert D_i^*\rVert_2:=\lVert\operatorname{diag}(\phi''(z_{i-1}))\rVert_2$ | $\le$ const |
| (14) | 입력 $\lVert x\rVert_2$ | $\le$ const |
| (15) | $\lVert(\partial W_i/\partial\theta_i)^T\rVert_2$ | $\le \lVert W_i\rVert_F+s$ |

(12)는 활성화 함수가 립시츠라는 가정에서, (13)은 활성화의 도함수가 립시츠라는 가정에서 나온다. 증명은 연속 미분 가능한 활성화를 쓴다고 명시하고, ELU·softplus·tanh 같은 함수에서 이 가정이 성립한다고 적는다. ReLU는 여기서 제외된다. (14)는 입력이 유계이고 네트워크가 립시츠라는 가정에서 나온다. (15)의 $s$는 $\theta_i$가 공유되는 정도다. 예를 들어 $\theta_i$가 합성곱 커널의 한 원소라면, 공간 너비 $w$와 높이 $h$에 대해 $s=w\cdot h$다. $\partial W_{lm}/\partial\theta_i$는 $W_{lm}=\theta_i$인 위치에서만 1이고 나머지에서는 0이기 때문이다.

각 항이 유계이므로 증명은 매개변수, $g$의 구현, 입력 $x$에 의존하는 유한한 상수 $a(g,\theta,x)<\infty$를 둔다. $c:=\operatorname{Lip}(g)$로 쓰면 다음을 얻는다.

$$\Big\lvert\frac{\partial}{\partial\theta_i}PS(J_g(\theta),\infty)-\frac{\partial}{\partial\theta_i}PS(J_g(\theta),n)\Big\rvert \le d\,a(g,\theta,x)\sum_{k=n+1}^{\infty}c^k=\tilde a(d,g,\theta,x)\Big(\frac{1}{1-c}-\Big(\frac{1-c^n}{1-c}+c^n\Big)\Big)$$

괄호 안을 정리하면 $c^{n+1}/(1-c)$다. 따라서 이 상한을 $c^n$으로 나눈 비는 $n\to\infty$에서 유한한 상수로 수렴하고, 기울기 오차는 $c^n$ 차수로 줄어든다. 저자들은 $\lVert\partial J_g/\partial\theta_i\rVert_2$의 정확한 상한은 주지 않고, 수렴 증명에 필요한 상한의 존재만 보인다고 밝힌다. 따라서 이 결과는 수렴 속도의 차수를 보장하지만, 주어진 $n$에서 기울기 오차가 얼마인지 계산하는 데는 쓸 수 없다. 상한의 존재도 활성화와 입력에 대한 위 가정에 기댄다.

부록 C.3의 비선형성 선택은 같은 요구를 구현 쪽에서 다룬다. 로그 행렬식 추정량을 미분하려면 신경망 출력의 2계 도함수가 필요하다. ReLU처럼 도함수가 불연속인 비선형성에서는 일부 영역에서 이 값이 정의되지 않고, 최적화가 불안정해질 수 있다. 저자들은 ELU(Clevert et al., 2015)나 softplus처럼 도함수가 연속인 비선형성을 권하고, 모든 실험에 ELU를 썼다.

## 층별 최대 특잇값과 CIFAR10·MNIST 역변환 재구성

일반 ResNet과 층별 립시츠 계수 $c\in\{0.3, 0.5, 0.7, 0.9\}$의 i-ResNet을 학습한 뒤, Sedghi et al. (2019)의 방법으로 각 층 선형 사상의 최대 특잇값을 계산했다. Figure 6의 모델은 CIFAR10에서 학습한 것이다. 일반(vanilla) ResNet과 BatchNorm ResNet에는 특잇값이 1을 넘는 층이 많았다. 캡션에 따르면 대략 3분의 2의 층이 1을 상당히 넘어 블록이 수축이 아니게 되며, 저자들은 이 때문에 기준 ResNet이 역변환 불가능할 가능성이 높다고 쓴다. 스펙트럴 정규화(spectral normalization)를 적용한 i-ResNet 네 가지는 모든 특잇값이 1 미만이었고 대략 $c$와 같았으며, 모든 경우에 블록이 수축으로 남았다.

![CIFAR10에서 학습한 ResNet들의 층별 최대 특잇값](/assets/img/posts/invertible-residual-networks/figure6.png){: w="800" }
_그림 2. 원문 Figure 6. CIFAR10에서 학습한 ResNet들의 층별 합성곱 연산자 최대 특잇값. 왼쪽은 일반(Vanilla)·BatchNorm ResNet, 오른쪽은 계수 c별로 스펙트럴 정규화를 적용한 i-ResNet 네 가지이고, 가로 점선이 특잇값 1이다._

역변환은 수렴을 확보하려고 잔차 연결마다 고정점 반복을 100회 돌려 계산했다. CIFAR10에서 일반 ResNet의 재구성은 완전히 실패했고, $c=0.9$인 i-ResNet의 재구성은 저자들의 표현으로 정성적·정량적으로 정확했다. MNIST에서는 결과가 달랐다. 립시츠 상수를 명시적으로 강제하지 않은 일반 ResNet도 학습 후 역변환이 가능했고, 두 모델의 재구성이 모두 정확에 가까웠다.

![CIFAR10과 MNIST에서 i-ResNet과 일반 ResNet의 역변환 재구성](/assets/img/posts/invertible-residual-networks/figure7.jpg){: w="700" }
_그림 3. 원문 Figure 7. 위 세 줄은 CIFAR10, 아래 세 줄은 MNIST이며 각각 원본, c=0.9 i-ResNet의 재구성, 일반 ResNet의 재구성 순서다. CIFAR10에서 일반 ResNet의 재구성에는 원본의 형태가 남지 않는다._

Theorem 1의 조건은 고정점 반복의 수렴을 보장하는 충분조건이다. MNIST 결과는 제약 없는 ResNet도 데이터에 따라 고정점 반복으로 역변환이 가능할 수 있음을 보인다. CIFAR10에서는 그렇지 않았다. 스펙트럴 정규화는 이 성질을 학습된 가중치에 맡기지 않고 수축 조건으로 묶어 두는 장치로 읽을 수 있다.

## 역변환 5~20회 반복과 Glow 대비 순전파·역전파 시간

부록 D는 CIFAR10에서 학습한 i-ResNet을 정규화 계수별로 나눠, 고정점 반복 횟수에 따른 재구성 오차를 로그 축으로 측정했다. 오차는 빠르게 줄어들고, 계수에 따라 5~20회 반복이면 시각적으로 완전한 재구성을 얻는다. 그림에서도 $c$가 클수록 오차가 바닥 수준에 닿기까지 더 많은 반복이 필요하다. 반복 1회가 순전파 1회의 시간에 해당하므로 역변환은 추론보다 약 5~20배 느리다. CIFAR10 이미지 100장 배치 기준으로 5~20회 반복에는 0.15~0.75초가 걸리고, 앞 절의 검증에 쓴 100회 반복에는 4.3초가 걸린다.

![고정점 반복 횟수에 따른 재구성 오차](/assets/img/posts/invertible-residual-networks/figure8.png){: w="600" }
_그림 4. 원문 Figure 8. CIFAR10에서 학습한 i-ResNet의 정규화 계수 c별로, 고정점 반복 횟수에 따른 정규화 L2 재구성 오차(로그 축)._

Table 5는 순전파와 역전파 1회의 시간을 비교한다. Glow는 차원 분할(dimension splitting) 기준선으로, 모든 i-ResNet과 층 수·채널 수가 같고 배치 크기도 같다.

| Glow | i-ResNet | i-ResNet SN | i-ResNet SN LogDet |
|---|---|---|---|
| 0.72 sec | 0.31 sec | 0.57 sec | 1.88 sec |

i-ResNet은 아무것도 더하지 않은(plain) 형태, SN은 스펙트럴 정규화를 더한 형태, SN LogDet은 여기에 로그 행렬식 추정까지 더한 형태다. 스펙트럴 정규화는 시간을 0.31초에서 0.57초로 늘리고, 로그 행렬식 추정은 0.57초에서 1.88초로 늘린다. 표에서 가장 큰 증가는 로그 행렬식 추정 단계에서 생긴다. 저자들은 판별(discriminative) i-ResNet이 차원 분할 기준선보다 약 1.2~2.1배 빠르고 생성(generative) i-ResNet은 약 2.6배 느리다고 요약하며, 이를 근거로 벽시계 시간 차이가 어떤 경우에도 두 배를 크게 넘지 않는다고 결론짓는다. 표의 값으로 직접 나누면 Glow 0.72초 대비 SN 판 0.57초는 약 1.26배로 캡션의 하한 1.2배와 가깝지만, 제약 없는 i-ResNet 0.31초는 약 2.3배로 캡션의 상한 2.1배보다 크다.

## 39블록 분류기와 3단 스케일 생성 모델의 구성

| 항목 | 분류 모델 | MNIST·CIFAR10 생성 모델 |
|---|---|---|
| 블록 구성 | pre-activation bottleneck 블록 39개 | 스케일 블록 3개, 스케일 블록마다 i-ResNet 블록 32개 |
| 블록 내부 합성곱 | 3x3, 1x1, 3x3 | 3x3, 1x1, 3x3 (필터 수는 MNIST 32개, CIFAR10 512개) |
| 해상도 축소 | 13번째와 26번째 블록 뒤 squeeze | 마지막을 제외한 각 스케일 블록 뒤 squeeze |
| 최적화 | momentum SGD, 학습률 0.1, weight decay 5e-4, 60·120·160 epoch 뒤 0.2배로 감소 | Adamax, 학습률 .003 |
| 학습 기간 | 200 epoch | 200 epoch |

squeeze는 공간 해상도를 각 방향으로 절반으로 줄이고 채널을 4배로 늘리는 역변환 가능한 다운샘플링이다. 정규화 층의 배치는 실험마다 다르게 기술되어 있다. 부록 C.2의 분류 실험에서 BatchNorm 판은 모든 비선형성 앞에 batch normalization을 두고, 역변환 가능한 분류 모델은 각 잔차 블록 앞에 ActNorm(Kingma & Dhariwal, 2018)을 둔다. 부록 C.3의 toy 밀도 모델은 잔차 블록 100개로 이루어지고, 각 잔차 연결은 상태 크기 2-64-64-64-2에 ELU를 쓴 다층 퍼셉트론이며, ActNorm을 각 블록 뒤에 둔다. 분류 모델은 데이터를 8x8x256 텐서로 바꾼 뒤 BatchNorm, 비선형성, 평균 풀링을 거쳐 256차원 벡터를 만들고, 그 위에 선형 분류기를 올린다.

역변환 가능한 모델은 잠재 표현의 차원을 늘릴 수 없다. 일반 모델은 보통 입력단에서 ResNet이 아닌 합성곱으로 데이터를 더 높은 차원에 투영한다. 저자들은 분류 실험에서 같은 역할을 단사 패딩(injective padding; Jacobsen et al., 2018)으로 처리한다. 입력에 값이 0인 채널을 이어 붙여 변환할 텐서를 키우는 방식이라 되돌릴 수 있다. 부록 C.2는 실험한 모든 분류 모델에 0 채널 13개를 더하고, 그 결과 첫 잔차 블록의 입력이 32x32x16 텐서가 된다고 쓴다. 두 번의 squeeze는 해상도를 줄인 만큼 채널을 늘리므로 이 입력과 분류 직전의 8x8x256 텐서는 원소 수가 같다. 블록 구성상 분류 모델에서 차원이 커지는 곳은 패딩 단계뿐이다. 이 단계를 빼면 CIFAR10 모델의 정확도가 약 2% 떨어졌다.

## 잔차 함수의 립시츠 상수가 1에 다가갈 때 함께 커지는 상한

앞의 상한들은 모두 잔차 함수의 립시츠 상수 $L=\operatorname{Lip}(g)$에 의존한다. Theorem 4의 증명은 같은 값을 $c$로 쓴다. 각 식에서 $L$이 들어가는 자리를 나란히 놓으면, $L$을 1에 가깝게 둘 때 함께 움직이는 양이 보인다.

| 근거 | $L$이 들어가는 자리 | $L\to1$에서 |
|---|---|---|
| Lemma 7 | 블록당 로그 행렬식 하한 $d\ln(1-L)$ | 하한이 $-\infty$로 내려가 허용 범위가 넓어진다 |
| Lemma 2 | 역함수의 립시츠 상한 $1/(1-L)$ | 상한이 발산한다 |
| Theorem 3 증명 | 절단 편향 상한의 $-\ln(1-L)$ | 같은 $n$에서 상한이 커진다 |
| Theorem 4 증명 | 기울기 꼬리의 인자 $c^{n+1}/(1-c)$ | 같은 $n$에서 인자가 커지고 $c^n$의 감소가 느려진다 |

$L$을 1에 가깝게 두면 Lemma 7이 허용하는 블록당 로그 행렬식 범위가 넓어지는 동시에, 역함수의 민감도와 급수 근사의 오차 상한도 커진다. 구현에서는 계수를 바꾸면 같은 편향 허용치를 지키는 데 필요한 급수 항 수가 위 상한에 따라 달라지고, 역변환에 필요한 반복 횟수도 Figure 8에서처럼 정규화 계수가 클수록 늘어난다.
