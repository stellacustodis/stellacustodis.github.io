---
title: "Adam: A Method for Stochastic Optimization"
seo_title: "Adam 논문 리뷰: 모멘트 추정으로 정하는 학습률"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/adam-a-method-for-stochastic-optimization/
categories:
  - AI
  - Paper Review
tags: [paper-review, optimization, adam, sgd, deep-learning]
description: "기울기의 1차·2차 모멘트 추정으로 파라미터별 스텝을 만드는 Adam의 갱신 규칙, 편향 보정, 후회 상계와 실험 결과를 정리하고 이론과 실험의 적용 범위를 구분한다."
related: [decoupled-weight-decay-regularization, auto-encoding-variational-bayes]
paper:
  authors: "Diederik P. Kingma, Jimmy Lei Ba"
  venue: "ICLR 2015"
  institutions: ["University of Amsterdam", "OpenAI", "University of Toronto"]
  notable_authors: ["Diederik P. Kingma", "Jimmy Ba"]
  arxiv: "https://arxiv.org/abs/1412.6980"
---

Adam은 기울기의 1차 모멘트와 2차 모멘트를 지수이동평균(exponential moving average)으로 추정하고, 그 비율로 파라미터마다 다른 스텝을 만드는 1차 최적화 알고리즘이다. 이름도 적응적 모멘트 추정(adaptive moment estimation)에서 왔다. 논문은 이 갱신 규칙의 스텝 크기 성질, 0 초기화가 만드는 편향의 보정, 볼록 온라인 학습에서의 후회 상계(regret bound)를 제시하고, 로지스틱 회귀·다층 신경망·CNN·VAE 실험으로 동작을 확인한다.

## AdaGrad의 희소 기울기와 RMSProp의 비정상 목적함수

대상은 미니배치 추출이나 드롭아웃(dropout) 때문에 매 스텝 값이 달라지는 확률적 목적함수 $f(\theta)$이고, 목표는 기댓값 $\mathbb{E}[f(\theta)]$의 최소화다. 파라미터 차원이 높으면 고차 최적화는 적합하지 않으므로 논문은 1차 방법으로 범위를 한정한다.

출발점은 두 가지 적응적 방법이다. AdaGrad는 희소한 기울기에서 잘 동작하고, RMSProp은 온라인·비정상(non-stationary) 설정에서 잘 동작한다. Adam은 두 장점을 결합하도록 설계됐다. 준뉴턴 계열의 SFO(Sum-of-Functions Optimizer)도 비교 대상인데, 데이터셋의 미니배치 분할 수에 비례하는 메모리가 필요해 GPU처럼 메모리가 제한된 환경에서는 쓰기 어려운 경우가 많다. Adam이 추가로 유지하는 상태는 $\theta$와 같은 크기의 벡터 $m$, $v$ 두 개다.

## 기울기 평균을 제곱평균의 제곱근으로 나눈 스텝

시점 $t$의 목적함수 실현을 $f_t$, 그 기울기를 $g_t = \nabla_\theta f_t(\theta_{t-1})$라 하자. $\theta, g_t, m_t, v_t$는 모두 같은 차원의 벡터이고 연산은 전부 원소별이다. Algorithm 1의 갱신은 다음과 같다.

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)\, g_t, & v_t &= \beta_2 v_{t-1} + (1-\beta_2)\, g_t^2 \\
\hat m_t &= \frac{m_t}{1-\beta_1^t}, & \hat v_t &= \frac{v_t}{1-\beta_2^t} \\
\theta_t &= \theta_{t-1} - \alpha\, \frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
\end{aligned}
$$

| 기호 | 역할 | 논문의 기본값 |
|---|---|---|
| $\alpha$ | 스텝 크기. 한 번에 움직이는 거리의 대략적인 상한 | 0.001 |
| $\beta_1$ | 1차 모멘트(평균) 추정의 감쇠율 | 0.9 |
| $\beta_2$ | 2차 원시 모멘트(중심화하지 않은 분산) 추정의 감쇠율 | 0.999 |
| $\epsilon$ | 분모가 0에 가까워지는 것을 막는 상수 | $10^{-8}$ |

분자 $\hat m_t$는 미니배치 잡음을 평균해 방향을 정하고, 분모 $\sqrt{\hat v_t}$는 좌표별 기울기 크기로 그 방향을 정규화한다. 어떤 좌표의 기울기에 상수 $c > 0$를 곱하면 $\hat m_t$는 $c$, $\hat v_t$는 $c^2$으로 커지므로 $\epsilon = 0$일 때 비율에서 $c$가 소거된다. 기울기의 대각 스케일 변화에 갱신이 불변이라는 성질이 여기서 나온다.

논문은 $\hat v_t$를 피셔 정보 행렬(Fisher information matrix) 대각 성분의 근사로도 해석한다. 역행렬 대신 역행렬의 제곱근을 전처리기로 쓰기 때문에 자연 경사 하강법(natural gradient descent)보다 보수적으로 적응한다.

## 스텝 크기가 α 근처에 묶이는 조건

$\epsilon=0$으로 두면 유효 스텝은 $\Delta_t = \alpha\,\hat m_t/\sqrt{\hat v_t}$이고, 논문은 두 가지 상한을 제시한다.

$$
\lvert\Delta_t\rvert \le
\begin{cases}
\alpha\,\dfrac{1-\beta_1}{\sqrt{1-\beta_2}} & \text{if } (1-\beta_1) > \sqrt{1-\beta_2} \\
\alpha & \text{otherwise}
\end{cases}
$$

첫 번째 상한은 현재 시점을 뺀 모든 과거 기울기가 0인 극단적인 희소성에서만 나타난다. 이 상황을 갱신식에 직접 대입하면 이유가 보인다.

$$
\frac{\hat m_t}{\sqrt{\hat v_t}} = \mathrm{sign}(g_t)\cdot\frac{1-\beta_1}{\sqrt{1-\beta_2}}\cdot\frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t}
$$

$t$가 커지면 마지막 인수가 1로 가면서 첫 번째 상한에 접근한다. 기본값 $\beta_1=0.9$, $\beta_2=0.999$는 $(1-\beta_1) > \sqrt{1-\beta_2}$에 해당하므로, 오랫동안 0이던 좌표에 갑자기 기울기가 들어오면 스텝이 $\alpha$를 넘을 수 있다.

더 흔한 상황에서는 $\lvert\mathbb{E}[g]/\sqrt{\mathbb{E}[g^2]}\rvert \le 1$이므로 $\lvert\Delta_t\rvert \lessapprox \alpha$가 된다. 논문은 이를 현재 파라미터 주변에 신뢰 영역(trust region)을 두는 것으로 설명한다. 좋은 해가 파라미터 공간의 어느 범위에 있을지 대략 안다면, 정해진 반복 수 안에 도달할 수 있는 $\alpha$의 자릿수를 미리 가늠할 수 있다.

논문은 $\hat m_t/\sqrt{\hat v_t}$를 신호 대 잡음비(SNR)라고 부른다. 기울기의 부호와 크기가 일정하면 비율의 크기가 1에 가깝고, 부호가 뒤섞이면 분자만 상쇄되어 0에 가까워진다. 최적점 근처에서는 보통 SNR이 작아지므로 별도 스케줄 없이도 스텝이 줄어드는 자동 담금질(annealing) 효과가 생긴다.

## 0으로 시작한 이동평균을 1−β₂ᵗ로 나누는 이유

$v_0=0$에서 재귀식을 풀면 $v_t$는 과거 제곱 기울기의 가중합이다.

$$
v_t = (1-\beta_2)\sum_{i=1}^{t}\beta_2^{t-i}\, g_i^2 \tag{1}
$$

양변에 기댓값을 취하고 $\mathbb{E}[g_i^2]$을 현재 시점의 $\mathbb{E}[g_t^2]$으로 바꾸면서 생기는 오차를 $\zeta$로 모으면, 남은 등비급수의 합이 편향 계수가 된다.

$$
\mathbb{E}[v_t] = \mathbb{E}[g_t^2]\cdot(1-\beta_2)\sum_{i=1}^{t}\beta_2^{t-i} + \zeta \tag{3}
$$

$$
\phantom{\mathbb{E}[v_t]} = \mathbb{E}[g_t^2]\cdot(1-\beta_2^t) + \zeta \tag{4}
$$

가중치의 합이 1이 아니라 $1-\beta_2^t$이기 때문에 $v_t$는 초기에 0 쪽으로 치우친다. $\hat v_t = v_t/(1-\beta_2^t)$는 이 부족분을 되돌린다. $\zeta$는 2차 모멘트가 정상(stationary)이면 0이고, 그렇지 않으면 오래된 기울기의 가중치가 작도록 감쇠율을 골라 작게 유지한다. $m_t$의 보정도 같은 방식으로 유도된다.

보정을 빼면 어떻게 되는지는 같은 정의로 계산할 수 있다. $\epsilon=0$에서

$$
\frac{m_t}{\sqrt{v_t}} = \frac{1-\beta_1^t}{\sqrt{1-\beta_2^t}}\cdot\frac{\hat m_t}{\sqrt{\hat v_t}}
$$

이다. $\beta_2$가 1에 가까울수록 초기의 $\sqrt{1-\beta_2^t}$가 작아져 스텝이 커진다. 희소한 기울기에서 2차 모멘트를 안정적으로 추정하려면 많은 기울기를 평균해야 하고, 그러려면 $\beta_2$를 1에 가깝게 두어야 한다. 보정이 가장 필요한 설정이 바로 이 경우다.

> 원문 3절을 함께 읽을 때 주의할 표기가 두 곳 있다. $\zeta$를 설명하는 문장은 감쇠율을 $\beta_1$로 적지만 식 (1)의 가중치를 정하는 것은 $\beta_2$다. 또 희소 기울기에 "small value of β2"가 필요하다고 적혀 있으나, 5절과 6.4절은 1에 가까운 $\beta_2$가 필요하다고 쓰며 식 (1)과 맞는 것도 이쪽이다.
{: .prompt-info }

이 절에 쓰인 식의 유도는 [SGD와 Adam의 모멘트, 수렴 분석](/posts/math-adam-convergence/)에서 다룬다.

## AdaGrad로 이어지는 극한과 RMSProp에 없는 항

편향 보정은 AdaGrad와의 관계도 결정한다. 식 (1)을 $1-\beta_2^t$로 나눈 뒤 $\beta_2 \to 1$로 보내면 $(1-\beta_2)/(1-\beta_2^t) \to 1/t$이므로 $\hat v_t \to t^{-1}\sum_{i=1}^{t} g_i^2$이 된다. 여기에 $\beta_1=0$과 $\alpha_t = \alpha t^{-1/2}$을 넣으면 $t$가 소거된다.

$$
\theta_t - \alpha t^{-1/2}\frac{g_t}{\sqrt{t^{-1}\sum_{i=1}^{t} g_i^2}} = \theta_t - \alpha\frac{g_t}{\sqrt{\sum_{i=1}^{t} g_i^2}}
$$

우변이 AdaGrad의 갱신이다. 원문 5절은 합 안의 항을 $g_t^2$으로 표기하지만 합의 첨자가 $i$이므로, 여기서는 식 (1)과 같이 $g_i^2$으로 적었다. 보정이 없으면 같은 극한에서 $v_t$가 0으로 가고 갱신은 무한히 커지므로 이 대응이 성립하지 않는다.

모멘텀을 쓰는 RMSProp과는 두 가지가 다르다. RMSProp은 재조정된 기울기에 모멘텀을 적용하지만, Adam은 1차·2차 모멘트의 이동평균을 따로 구한 뒤 나눈다. 또한 RMSProp에는 편향 보정 항이 없어서 $\beta_2$가 1에 가까울 때 스텝이 지나치게 커지고 발산하는 일이 잦다고 논문은 설명한다.

## Algorithm 1을 옮길 때 어긋나기 쉬운 t와 ε

```python
import numpy as np

def adam_step(theta, m, v, t, grad_fn,
              alpha=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    # theta, m, v, g: 모두 같은 shape. m과 v는 0, t는 0으로 초기화
    t = t + 1                               # 보정 분모를 계산하기 전에 증가
    g = grad_fn(theta, t)                   # 갱신 전 파라미터에서 f_t의 기울기
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g     # 원소별 제곱
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    theta = theta - alpha * m_hat / (np.sqrt(v_hat) + eps)
    return theta, m, v, t
```

- **$t$의 시작값**: $t=0$으로 보정하면 $1-\beta^0=0$으로 나누게 된다. 체크포인트에서 $m$, $v$만 복원하고 $t$를 초기화하면 이미 누적된 추정치를 다시 크게 보정하는 문제도 생긴다.
- **$\epsilon$의 위치**: Algorithm 1에서 $\epsilon$은 제곱근 바깥에 더한다.
- **효율적인 계산 순서**: 논문은 마지막 세 줄을 $\alpha_t = \alpha\sqrt{1-\beta_2^t}/(1-\beta_1^t)$와 $\theta_t = \theta_{t-1} - \alpha_t m_t/(\sqrt{v_t}+\hat\epsilon)$로 바꾸는 방법도 제시한다. Algorithm 1의 식을 정리하면 두 형태가 정확히 같아지는 조건은 $\hat\epsilon = \epsilon\sqrt{1-\beta_2^t}$다. $\hat\epsilon$을 상수로 두면 초기 스텝에서 $\epsilon$의 상대적 크기가 달라지므로, 구현 간 결과를 비교할 때는 어느 형태인지 확인해야 한다.

## β₁을 지수적으로 줄일 때의 O(√T) 후회 상계

이론 분석은 볼록 함수열 $f_1,\dots,f_T$가 미리 알려지지 않은 온라인 학습 틀에서 이루어진다. 성능 척도는 고정된 최적 파라미터 $\theta^\ast$와의 누적 차이인 후회다.

$$
R(T) = \sum_{t=1}^{T}\left[f_t(\theta_t) - f_t(\theta^\ast)\right] \tag{5}
$$

이 절의 기울기는 Algorithm 1과 시점 표기가 달라 $g_t \triangleq \nabla f_t(\theta_t)$로 정의된다. Theorem 4.1의 가정은 다음과 같다.

- 기울기가 유계다: $\lVert\nabla f_t(\theta)\rVert_2 \le G$, $\lVert\nabla f_t(\theta)\rVert_\infty \le G_\infty$
- Adam이 만드는 파라미터 사이의 거리가 유계다: $\lVert\theta_n-\theta_m\rVert_2 \le D$, $\lVert\theta_m-\theta_n\rVert_\infty \le D_\infty$
- $\gamma \triangleq \beta_1^2/\sqrt{\beta_2} < 1$
- $\alpha_t = \alpha/\sqrt{t}$, $\beta_{1,t} = \beta_1\lambda^{t-1}$, $\lambda\in(0,1)$

이때 모든 $T \ge 1$에 대해 다음이 성립한다고 제시한다. $g_{1:T,i}$는 $i$번째 좌표의 기울기를 시점 $T$까지 모은 벡터다.

$$
R(T) \le \frac{D^2}{2\alpha(1-\beta_1)}\sum_{i=1}^{d}\sqrt{T\hat v_{T,i}}
+ \frac{\alpha(1+\beta_1)G_\infty}{(1-\beta_1)\sqrt{1-\beta_2}(1-\gamma)^2}\sum_{i=1}^{d}\lVert g_{1:T,i}\rVert_2
+ \sum_{i=1}^{d}\frac{D_\infty^2 G_\infty\sqrt{1-\beta_2}}{2\alpha(1-\beta_1)(1-\lambda)^2}
$$

증명은 볼록성으로 $f_t(\theta_t)-f_t(\theta^\ast) \le g_t^\top(\theta_t-\theta^\ast)$를 얻는 데서 시작한다. 갱신식에서 $\theta^\ast$를 빼고 제곱하면 우변을 이루는 항이 세 종류로 나뉜다.

1. **거리의 차분**: $(\theta_{t,i}-\theta^\ast_{,i})^2-(\theta_{t+1,i}-\theta^\ast_{,i})^2$ 꼴이다. 시점에 대해 합치면 $\sqrt{T\hat v_{T,i}}$가 있는 첫 항이 된다.
2. **스텝의 제곱**: $\hat m_{t,i}^2/\sqrt{t\hat v_{t,i}}$의 합이다. Lemma 10.4가 $\gamma<1$인 급수로 과거 기울기의 영향을 묶고, Lemma 10.3의 $\sum_t \sqrt{g_{t,i}^2/t} \le 2G_\infty\lVert g_{1:T,i}\rVert_2$를 적용해 둘째 항을 만든다. $\gamma \ge 1$이면 이 급수를 $T$와 무관한 값으로 묶을 수 없다.
3. **과거 모멘텀과의 교차항**: Young 부등식이 이 항을 다시 둘로 나눈다. $m_{t-1,i}^2/\sqrt{\hat v_{t-1,i}}$ 쪽은 둘째 항에 합쳐져 계수 $1+\beta_1$을 만들고, $\beta_{1,t}$가 곱해진 거리 항은 셋째 항이 된다. $\beta_{1,t}$가 $\lambda^{t-1}$로 줄어들기 때문에 이 합은 $T$와 무관한 값으로 묶인다.

셋째 항은 $\beta_1$ 감쇠가 왜 필요한지 보여준다. $\beta_{1,t}$를 상수로 두면 같은 논법에서 $\sum_t\sqrt{t}$가 남아 $T^{3/2}$ 규모로 자라고, 평균 후회가 0으로 간다는 결론을 얻을 수 없다. 이는 이 증명의 상계가 쓸모없어진다는 뜻이며 고정 $\beta_1$이 실제로 실패한다는 뜻은 아니다. 감쇠를 아주 느리게 잡을 때도 비용이 있다. 논문이 예로 든 $\lambda = 1-10^{-8}$처럼 $\lambda$가 1에 가까우면 셋째 항은 $T$와 무관하더라도 분모의 $(1-\lambda)^2$ 때문에 매우 큰 상수가 된다.

$\sum_i\lVert g_{1:T,i}\rVert_2 \le dG_\infty\sqrt{T}$를 대입하면 Corollary 4.2의 $R(T)/T = O(1/\sqrt{T})$가 나온다. 특성이 희소하면 $\sum_i\lVert g_{1:T,i}\rVert_2$와 $\sum_i\sqrt{T\hat v_{T,i}}$가 $dG_\infty\sqrt{T}$보다 훨씬 작을 수 있다. 논문은 이런 경우 적응적 방법이 $O(\log d\,\sqrt{T})$를 달성할 수 있으며, 이는 비적응적 방법의 $O(\sqrt{dT})$보다 개선된 결과라고 설명한다.

부록을 따라가며 검산할 때는 다음 세 곳을 확인할 필요가 있다.

- Lemma 10.4의 진술은 계수가 $\frac{2}{(1-\gamma)\sqrt{1-\beta_2}}$이지만 증명의 마지막 줄은 $\frac{2G_\infty}{(1-\gamma)^2\sqrt{1-\beta_2}}$이다. 정리에 들어간 것은 뒤의 형태다.
- 정리 증명의 마지막 줄은 셋째 항의 분모를 $2\alpha\beta_1(1-\lambda)^2$으로 적는다. 바로 앞 단계의 상계를 대입하면 정리의 진술과 같은 $2\alpha(1-\beta_1)(1-\lambda)^2$이 나온다.
- 첫 항을 얻으려면 $\sqrt{\hat v_{t,i}}/\alpha_t - \sqrt{\hat v_{t-1,i}}/\alpha_{t-1}$에 곱해진 거리 제곱을 $D^2$으로 바꿔야 하는데, 이 치환은 차분이 음수가 아닐 때 유효하다. 그런데 $v_{t-1,i}>0$인 좌표에서 $g_{t,i}=0$이면 갱신식으로 계산했을 때 모든 $t \ge 2$에서 $t\,\hat v_{t,i} < (t-1)\,\hat v_{t-1,i}$가 되어 차분이 음수다. 기울기가 희소한 좌표에서는 이런 시점이 반복된다. 정리의 가정에는 이 단조성이 들어 있지 않으므로, 상계를 인용하려면 이 조건을 따로 따져야 한다고 해석할 수 있다.

## 로지스틱 회귀와 다층 신경망의 학습 비용

모든 비교는 같은 초기값에서 시작하고, 학습률과 모멘텀 같은 하이퍼파라미터를 조밀한 격자로 탐색해 가장 좋은 설정의 결과를 보고한다. 따라서 아래 결과는 각 방법을 조정한 뒤의 비교이며 기본값끼리의 비교가 아니다.

볼록 문제는 로지스틱 회귀로 비교하며, 이론과 맞추어 $\alpha_t=\alpha/\sqrt{t}$로 감쇠한다. L2 정규화를 넣은 MNIST 다중 클래스 분류에서는 784차원 이미지 벡터와 미니배치 128을 썼고, Adam은 Nesterov 모멘텀 SGD와 비슷하게 수렴했으며 둘 다 AdaGrad보다 빨랐다. 10,000차원 단어 가방(bag-of-words) 특성을 쓰는 IMDB 리뷰에서는 순서가 달라진다. 특성이 매우 희소한 이 조건에서는 드롭아웃 잡음의 유무와 관계없이 AdaGrad가 Nesterov SGD를 큰 차이로 앞섰고, Adam은 AdaGrad만큼 빠르게 수렴했다. 두 데이터셋 모두에서 앞선 쪽과 비슷한 속도를 낸 셈이다.

![MNIST와 IMDB 로지스틱 회귀의 학습 비용 곡선](/assets/img/posts/adam-a-method-for-stochastic-optimization/figure1.png){: w="700" }
_그림 1. MNIST 이미지와 희소한 IMDB 단어 가방 특성에서 비교한 로지스틱 회귀의 학습 음의 로그 가능도. IMDB 곡선은 드롭아웃을 적용한 조건이다_

비볼록 문제로는 1000개 ReLU 유닛의 은닉층 두 개를 가진 완전연결망을 MNIST에서 미니배치 128로 학습한다. 드롭아웃을 넣은 조건에서 Adam은 비교한 다른 1차 방법보다 좋은 수렴을 보였다. L2 가중치 감쇠만 쓴 결정적 목적함수에서는 SFO와 비교했는데, Adam이 반복 수와 실제 시간 모두에서 더 빨리 진행했다. SFO는 곡률 정보 갱신 때문에 반복당 5~10배 느렸고, 결정적 부분함수를 가정하므로 확률적 정규화가 있는 비용에서는 수렴하지 못했다.

![MNIST 다층 신경망의 최적화 방법별 학습 곡선](/assets/img/posts/adam-a-method-for-stochastic-optimization/figure2.png){: w="700" }
_그림 2. MNIST 다층 신경망 학습. (a)는 드롭아웃을 쓴 경우, (b)는 결정적 비용 함수에서 SFO와 비교한 경우로 위는 반복 수, 아래는 정규화한 실제 시간이 가로축이다_

## CNN에서 v̂가 0에 가까워진 뒤의 Adam

CIFAR-10 실험은 5×5 합성곱과 보폭 2의 3×3 최대 풀링을 세 번 반복하고 1000개 ReLU 유닛의 완전연결층을 붙인 c64-c64-c128-1000 구조를 쓴다. 입력은 백색화(whitening)하고, 드롭아웃을 쓰는 조건에서는 입력층과 완전연결층에 적용한다.

초반에는 Adam과 AdaGrad가 모두 비용을 빠르게 낮췄지만, 45 epoch까지 보면 Adam과 SGD가 AdaGrad보다 상당히 빠르게 수렴했다. 논문은 몇 epoch 뒤 $\hat v_t$가 0에 가까워져 분모를 $\epsilon$이 지배한다고 관찰한다. 이 네트워크에서는 2차 모멘트가 비용 함수의 기하를 잘 근사하지 못하고, 1차 모멘트로 미니배치 분산을 줄이는 것이 더 중요하다는 해석이다.

![CIFAR-10 CNN의 초반 3 epoch와 45 epoch 학습 비용](/assets/img/posts/adam-a-method-for-stochastic-optimization/figure3.png){: w="700" }
_그림 3. CIFAR-10 CNN의 학습 비용. 왼쪽은 초반 3 epoch, 오른쪽은 45 epoch까지의 곡선이며 각 방법을 드롭아웃 유무로 나누어 표시한다_

갱신식에서 $\sqrt{\hat v_t} \ll \epsilon$이면 스텝은 $(\alpha/\epsilon)\,\hat m_t$에 가까워진다. 좌표별 정규화와 스케일 불변성이 사라지고 모멘텀 SGD와 같은 꼴이 되는 것이다. 이 도출은 Adam의 개선이 모멘텀 SGD 대비 근소했다는 보고와 양립한다. 이 구간에서는 $\epsilon$이 수치 안정용 상수를 넘어 $\alpha$와 함께 실효 학습률 $\alpha/\epsilon$을 정하므로 그 값도 조정 대상이 될 수 있다. 논문이 이 실험에서 꼽는 이점은 층별 학습률을 손으로 고르지 않아도 된다는 점이다.

## VAE에서 편향 보정을 제거했을 때

보정 항의 효과는 softplus 은닉 유닛 500개와 50차원 구형 가우시안 잠재 변수를 가진 VAE(Variational Auto-Encoder)로 확인한다. 구조는 [VAE를 제안한 논문](/posts/auto-encoding-variational-bayes/)과 같다. $\beta_1$은 0과 0.9, $\beta_2$는 0.99, 0.999, 0.9999, $\log_{10}\alpha$는 −5에서 −1까지 바꾼다. 보정을 제거한 Adam은 모멘텀을 쓰는 RMSProp의 한 형태가 된다.

$\beta_2$가 1에 가까울 때 보정이 없으면 학습이 불안정해졌고, 이 현상은 특히 초반 몇 epoch에서 나타났다. 가장 좋은 결과는 작은 $1-\beta_2$와 보정을 함께 쓴 경우였다. 이 차이는 은닉 유닛이 특정 패턴에 특화되어 기울기가 희소해지는 최적화 후반에 더 뚜렷했다.

![편향 보정 유무에 따른 VAE 손실](/assets/img/posts/adam-a-method-for-stochastic-optimization/figure4.png){: w="800" }
_그림 4. 편향 보정을 쓴 경우(빨간 선)와 쓰지 않은 경우(초록 선)의 VAE 손실. 왼쪽은 10 epoch, 오른쪽은 100 epoch 이후이며 가로축은 스텝 크기의 로그값_

논문은 하이퍼파라미터 설정과 무관하게 Adam이 RMSProp과 같거나 더 나았다고 정리한다. 그림 4에서 각 패널의 최저 손실끼리 비교하면 보정을 쓴 쪽이 비슷하거나 더 낮아 이 정리와 맞는다. 반면 $\beta_2=0.9999$의 100 epoch 패널에서는 가장 작은 $\alpha$에서 보정이 없는 쪽의 손실이 더 낮으므로, 같은 $\alpha$를 놓고 모든 점에서 우위라는 뜻으로 읽기는 어렵다.

## L2 노름을 무한대 노름으로 바꾼 AdaMax

Adam의 분모는 현재와 과거 기울기의 가중 $L_2$ 노름으로 볼 수 있다. 이를 $L_p$로 일반화하고 감쇠율을 $\beta_2^p$로 다시 매개변수화하면 다음과 같다.

$$
v_t = \beta_2^p v_{t-1} + (1-\beta_2^p)\lvert g_t\rvert^p \tag{6}
$$

$p$가 크면 대체로 수치적으로 불안정하지만 $p\to\infty$ 극한은 단순하다. $u_t = \lim_{p\to\infty}(v_t)^{1/p}$로 두면 앞의 계수 $(1-\beta_2^p)^{1/p}$는 1로 가고, 나머지 합은 가장 큰 항만 남는다.

$$
u_t = \max\left(\beta_2^{t-1}\lvert g_1\rvert,\ \beta_2^{t-2}\lvert g_2\rvert,\ \dots,\ \beta_2\lvert g_{t-1}\rvert,\ \lvert g_t\rvert\right) \tag{11}
$$

$$
u_t = \max(\beta_2 \cdot u_{t-1},\ \lvert g_t\rvert) \tag{12}
$$

갱신은 $\theta_t = \theta_{t-1} - \frac{\alpha}{1-\beta_1^t}\cdot\frac{m_t}{u_t}$이고 기본값은 $\alpha=0.002$, $\beta_1=0.9$, $\beta_2=0.999$다. 식 (11)에는 초기값 0이 가중 평균으로 섞이지 않으므로 $u_t$에는 편향 보정이 필요 없고, $m_t$만 보정한다.

논문은 스텝 상한도 $\lvert\Delta_t\rvert \le \alpha$로 더 간단해진다고 설명한다. 갱신식으로 검산하면 이 상한은 근사로 읽는 편이 안전하다. $0<\beta_1<\beta_2<1$이고 기울기가 같은 부호로 매 시점 $\beta_2$배씩 줄어드는 경우를 대입하면 $\lvert\Delta_t\rvert/\alpha$는 $(1-\beta_1)/(1-\beta_1/\beta_2)$에 접근하는데, 이 값은 1보다 크다. $\beta_2$가 1에 가까우면 초과분은 작다.

Algorithm 2의 분모에는 $\epsilon$이 없다. 첫 스텝부터 기울기가 계속 0인 좌표에서는 $m_t$와 $u_t$가 모두 0이어서 0으로 나누게 되므로, 희소 특성에 적용할 때는 이 경우를 처리해야 한다.

논문은 마지막 반복값의 잡음을 줄이는 방법으로 파라미터의 지수이동평균 $\bar\theta_t = \beta_2\bar\theta_{t-1} + (1-\beta_2)\theta_t$도 제안한다. $\bar\theta_0=0$에서 시작하므로 여기서도 $1-\beta_2^t$로 나누어 편향을 보정한다.

## 볼록 정리와 비볼록 실험 사이의 간극

저자들은 수렴 분석이 비볼록 문제에 적용되지 않는다고 명시한다. 정리의 설정은 $\alpha_t$와 $\beta_{1,t}$를 모두 줄이지만 Algorithm 1은 상수 $\alpha$, $\beta_1$을 쓰므로, 볼록 문제에서도 기본 설정의 Adam에 상계를 그대로 옮길 수는 없다. 다층 신경망과 CNN에서의 이점은 경험적 결과로 읽어야 한다.

결과의 크기도 조건에 따라 다르다. Adam은 희소한 IMDB 특성에서 Nesterov SGD보다, 드롭아웃을 쓴 완전연결망에서 비교한 다른 1차 방법보다 빨랐다. 그러나 MNIST 로지스틱 회귀에서는 Nesterov SGD와 비슷했고 CNN에서는 모멘텀 SGD 대비 개선이 근소했다. 그림 1부터 그림 3까지 비교하는 값은 모두 학습 비용이므로 일반화 성능의 우열은 이 곡선들로 판단할 수 없다. AdaMax는 6절의 비교 실험에 포함되지 않아, 이 논문 안에서 Adam 대신 선택할 근거는 유도 과정과 $\alpha$에 가까운 단순한 스텝 상한에 한정된다.
