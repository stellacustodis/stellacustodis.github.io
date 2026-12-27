---
title: "Decoupled Weight Decay Regularization"
seo_title: "AdamW 논문 리뷰: 가중치 감쇠와 L2 정규화의 분리"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/decoupled-weight-decay-regularization/
categories:
  - AI
  - Paper Review
tags: [paper-review, adamw, optimizer, weight-decay, regularization]
description: "L2 정규화와 가중치 감쇠가 SGD에서는 같지만 Adam에서는 달라지는 이유를 증명하고, 감쇠를 그래디언트 갱신에서 분리한 SGDW와 AdamW를 CIFAR-10과 ImageNet32x32에서 검증한 논문이다."
related: [pretraining-data-scale-reverses-the-muon-adamw-f, road-less-scheduled, why-warmup-the-learning-rate-underlying-mechanis]
paper:
  authors: "Ilya Loshchilov, Frank Hutter"
  venue: "ICLR 2019"
  presentation: "Poster"
  institutions: ["University of Freiburg"]
  notable_authors: ["Frank Hutter"]
  arxiv: "https://arxiv.org/abs/1711.05101"
  code: "https://github.com/loshchil/AdamW-and-SGDW"
---

L2 정규화와 가중치 감쇠(weight decay)는 흔히 같은 뜻으로 쓰인다. 이 논문은 두 방법이 일반 SGD에서는 학습률로 계수를 재조정하면 같아지지만, Adam 같은 적응형 그래디언트 방법에서는 같아질 수 없음을 보인다. 해법은 감쇠 항을 손실 그래디언트의 갱신 경로에서 떼어내는 것이며, 이를 적용한 변형이 SGDW와 AdamW다. 기본 학습률 0.001에서 AdamW는 L2 정규화를 쓴 Adam보다 CIFAR-10과 ImageNet32x32의 테스트 오류를 상대 비율로 15% 줄였다.

## 일반 SGD에서 L2와 가중치 감쇠가 같아지는 조건

적응형 방법은 신경망 학습의 기본 선택지로 자리 잡았지만, 논문 발표 시점의 CIFAR-10·CIFAR-100 최고 성능은 여전히 모멘텀 SGD로 얻은 것이었다. Wilson et al. (2017)은 여러 과제에서 적응형 방법의 일반화가 모멘텀 SGD보다 나쁘다고 보고했고, 날카로운 지역 최솟값이나 적응형 방법 자체의 문제가 원인 후보로 거론됐다. 이 논문은 정규화의 구현 방식에 주목한다. 널리 쓰이는 딥러닝 라이브러리가 원래의 가중치 감쇠가 아닌 L2 정규화만 구현했고, L2 정규화는 Adam에서 SGD만큼 효과를 내지 못한다는 것이다.

Hanson & Pratt (1988)의 가중치 감쇠는 매 스텝 가중치를 일정 비율로 줄인다.

$$
\theta_{t+1} = (1-\lambda)\theta_t - \alpha \nabla f_t(\theta_t) \tag{1}
$$

$\theta_t \in \mathbb{R}^n$은 파라미터, $\nabla f_t$는 $t$번째 배치의 그래디언트, $\alpha$는 학습률, $\lambda$는 스텝당 감쇠율이다. 반면 L2 정규화는 갱신식이 아니라 손실을 바꾼다. 손실을 $f_t^{reg}(\theta) = f_t(\theta) + \frac{\lambda'}{2}\lVert\theta\rVert_2^2$로 두고 SGD를 한 스텝 적용하면 다음과 같다.

$$
\theta_{t+1} \leftarrow \theta_t - \alpha\nabla f_t(\theta_t) - \alpha\lambda'\theta_t \tag{5}
$$

두 식은 $\alpha\lambda' = \lambda$, 즉 $\lambda' = \lambda/\alpha$일 때 일치한다(명제 1). 이 조건에는 SGD에서도 자주 간과되는 결과가 딸려 있다. 가장 좋은 감쇠율 $\lambda$가 하나로 정해져 있다면, 그에 대응하는 L2 계수 $\lambda'$의 최적값은 학습률을 바꿀 때마다 함께 움직인다. L2로 구현한 SGD에서 학습률과 정규화 계수를 따로 튜닝하기 어려운 이유가 여기에 있다.

## Adam의 전처리기가 L2 항까지 나눌 때

적응형 방법은 그래디언트에 전처리 행렬 $M_t \in \mathbb{R}^{n\times n}$을 곱해 좌표마다 스텝 크기를 바꾼다. L2 정규화에서는 정규화 항의 그래디언트 $\lambda'\theta_t$도 손실 그래디언트에 더해진 채 $M_t$를 통과한다. 가중치 감쇠에서는 $M_t$가 손실 그래디언트에만 곱해진다.

$$
\theta_{t+1} \leftarrow \theta_t - \alpha\lambda' M_t\theta_t - \alpha M_t\nabla f_t(\theta_t) \tag{7}
$$

$$
\theta_{t+1} \leftarrow (1-\lambda)\theta_t - \alpha M_t\nabla f_t(\theta_t) \tag{8}
$$

손실 그래디언트 항은 양쪽이 같으므로 소거되고, 두 갱신이 모든 $\theta_t$에서 같으려면 $\lambda\theta_t = \alpha\lambda' M_t\theta_t$가 남는다. 이 등식이 임의의 벡터에서 성립하려면 $M_t$가 항등행렬의 상수배 $kI$여야 한다. 따라서 $M_t \neq kI$인 옵티마이저에서는 어떤 $\lambda'$를 골라도 L2 정규화로 가중치 감쇠를 재현할 수 없다(명제 2). 가정의 역할은 반대 경우를 보면 드러난다. $M_t = kI$이고 $k \neq 0$이면 $\lambda' = \lambda/(\alpha k)$로 등식을 맞출 수 있고, $k=1$이 앞의 SGD다.

차이의 방향은 전처리기를 $M_t = \mathrm{diag}(s)^{-1}$, $s_i > 0$으로 고정하면 읽기 쉽다. $s_i$는 Adam에서 과거 그래디언트가 컸던 좌표일수록 커지는 값에 해당한다. 식 (7)과 (8)에 이 행렬을 대입해 좌표 $i$의 갱신량을 비교하면 다음과 같다.

| 방식 | 손실 그래디언트 항 | 감쇠 항 |
|---|---|---|
| L2 정규화 | $-\alpha\,\partial_i f_t / s_i$ | $-\alpha\lambda'\theta_i / s_i$ |
| 분리된 가중치 감쇠 | $-\alpha\,\partial_i f_t / s_i$ | $-\lambda\theta_i$ |

L2 정규화에서는 그래디언트가 컸던 가중치일수록 감쇠가 $s_i$로 나뉘어 약해진다. 분리된 감쇠는 모든 가중치를 같은 비율로 줄인다.

명제 3은 같은 관계를 손실 함수 쪽에서 본다. 고정 전처리기 아래에서 가중치 감쇠는 아래의 스케일 조정 L2 손실을 최적화하는 것과 같은 스텝을 밟는다.

$$
f_t^{sreg}(\theta) = f_t(\theta) + \frac{\lambda'}{2}\left\lVert \theta\odot\sqrt{s}\right\rVert_2^2, \qquad \lambda' = \frac{\lambda}{\alpha}
$$

정규화 항의 그래디언트는 $\lambda'\theta\odot s$이고, 전처리기가 이를 $s$로 나누면 $s$가 소거된다. 여기에 $\alpha$를 곱하면 $\alpha\lambda'\theta = \lambda\theta$가 되어 식 (8)의 감쇠 항과 일치한다. $\sqrt{s}$는 전처리기가 나눌 몫을 미리 곱해 두는 보정인 셈이다. 논문 본문의 식 (2)는 정규화 계수를 $\lambda'/(2\alpha)$로 적지만, 부록의 증명은 위와 같이 $\lambda'/2$를 쓴다. $\lambda' = \lambda/\alpha$를 유지한 채 검산이 맞는 쪽은 부록의 계수다.

이 명제는 실제 Adam에 그대로 적용되지 않는다. Adam의 전처리기는 매 스텝 바뀌기 때문이다. 저자들도 각 스텝에서 최적화되는 등가 손실에 대한 직관을 주는 결과로 한정한다.

## 감쇠 항을 모멘트 밖으로 옮긴 SGDW와 AdamW

논문의 알고리즘은 L2 변형과 분리 변형을 한 의사코드에 겹쳐 적는다. 두 변형은 $\lambda\theta_{t-1}$을 더하는 위치만 다르다. 알고리즘에서는 두 변형의 계수를 모두 $\lambda$로 쓰므로, L2 변형의 $\lambda$는 앞 절의 $\lambda'$에 해당한다.

모멘텀 SGD(알고리즘 1)의 L2 변형은 6행에서 $g_t \leftarrow \nabla f_t(\theta_{t-1}) + \lambda\theta_{t-1}$을 만들고, SGDW는 9행에서 가중치를 직접 줄인다.

$$
m_t \leftarrow \beta_1 m_{t-1} + \eta_t\alpha g_t, \qquad
\theta_t \leftarrow \theta_{t-1} - m_t - \eta_t\lambda\theta_{t-1}
$$

$\beta_1$은 모멘텀 계수, $\eta_t$는 $\alpha$와 $\lambda$를 함께 스케줄링하는 배율이다. 명제 1의 증명에 쓰인 두 갱신식에는 모멘텀이 없다. 모멘텀이 있으면 L2 항은 $m_t$에 누적되어 이후 스텝에도 영향을 주지만, SGDW의 감쇠는 현재 스텝의 $\theta_{t-1}$에만 작용한다.

AdamW(알고리즘 2)는 12행에서 감쇠를 더한다.

$$
\theta_t \leftarrow \theta_{t-1} - \eta_t\left(\frac{\alpha\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon} + \lambda\theta_{t-1}\right)
$$

$\hat{m}_t$와 $\hat{v}_t$는 편향 보정된 1차·2차 모멘트다. L2 변형에서는 $\lambda\theta_{t-1}$이 $g_t$를 거쳐 두 모멘트에 모두 들어가므로, 정규화 항이 분자에 섞이는 동시에 분모의 크기도 바꾼다. AdamW의 모멘트에는 손실 그래디언트만 남는다. 알고리즘 2를 두 변형이 구분되도록 옮기면 다음과 같다.

```python
def adam_step(theta, grad, m, v, t, alpha, lam, eta, decoupled,
              beta1=0.9, beta2=0.999, eps=1e-8):
    # theta, grad, m, v는 같은 shape이고 모든 연산은 원소별이다. t는 1부터 센다.
    g = grad if decoupled else grad + lam * theta   # 6행: L2 변형만 더한다
    m = beta1 * m + (1 - beta1) * g                 # 7행
    v = beta2 * v + (1 - beta2) * g**2              # 8행
    m_hat = m / (1 - beta1**t)                      # 9행
    v_hat = v / (1 - beta2**t)                      # 10행
    update = alpha * m_hat / (v_hat**0.5 + eps)
    if decoupled:
        update = update + lam * theta               # 12행: 갱신 전 theta를 쓴다
    return theta - eta * update, m, v
```

구현에서 어긋나기 쉬운 지점은 세 곳이다.

- **감쇠의 중복 적용**: 6행과 12행의 $\lambda\theta_{t-1}$은 둘 중 하나만 켜야 한다. 손실에 L2 항을 남겨 둔 채 AdamW를 쓰면 두 정규화가 동시에 걸린다.
- **$\alpha$와 $\eta_t$의 적용 범위**: 스케줄 배율 $\eta_t$는 그래디언트 항과 감쇠 항에 모두 곱해지지만, 초기 학습률 $\alpha$는 그래디언트 항에만 곱해진다. 감쇠 항에도 $\alpha$를 곱하는 구현이라면 논문의 $\lambda$ 값을 그대로 옮길 수 없다.
- **감쇠 대상**: 12행의 감쇠는 갱신 전 $\theta_{t-1}$에 걸린다. 그래디언트 갱신을 마친 값에 $(1-\eta_t\lambda)$를 곱하면 적응형 스텝까지 같은 비율로 줄어 12행과 다른 식이 된다.

더하는 위치만 바뀌므로 Adam에 비해 추가로 저장할 상태 벡터는 없다.

이 절에 쓰인 식의 유도는 [SGD와 Adam의 모멘트, 수렴 분석](/posts/math-adam-convergence/)에서 다룬다.

## 베이지안 필터링에서 감쇠가 놓이는 자리

논문은 Aitchison (2018)의 이론을 빌려 분리된 감쇠를 정당화한다. 이 이론은 확률적 최적화를, 다른 파라미터가 변하는 동안 각 파라미터의 최적값 분포를 추적하는 베이지안 필터링으로 본다. 가우시안 상태 전이와 근사 켤레 가능도를 가정하면 평균의 갱신은 다음과 같다.

$$
\mu_{post} = \mu_{prior} + \Sigma_{post}\times g \tag{3}
$$

$g$는 미니배치 로그 가능도의 그래디언트이고, 사후 불확실성 $\Sigma_{post}$가 전처리기 역할을 한다. 불확실한 파라미터는 크게, 확실한 파라미터는 작게 움직인다. Aitchison은 Adam과 RMSprop을 이 틀의 특수한 경우로 설명한다.

상태 전이는 데이터와 무관하게 최적값이 천천히 변한다는 사전 가정이다.

$$
P(\theta_{t+1}\mid\theta_t) = \mathcal{N}\left((I-A)\theta_t,\, Q\right) \tag{4}
$$

$Q$는 가중치 섭동의 공분산이고, $A$는 값이 끝없이 커지는 것을 막는 정규화 항이다. $A = \lambda I$로 두면 매 스텝 평균에 $(1-\lambda)$가 곱해져 식 (1)의 감쇠와 같아진다. 이 축소는 식 (3)의 $\mu_{prior}$ 쪽에서 일어나므로 $\Sigma_{post}$의 영향을 받지 않는다. L2 정규화처럼 감쇠를 $g$에 넣으면 $\Sigma_{post}$가 곱해져 파라미터별 불확실성에 따라 세기가 달라진다.

## 대각선으로 놓인 α–λ 최적 영역이 분리되는 과정

실험은 Gastaldi (2017)의 Shake-Shake 정규화 코드를 기반으로 하고, 배치 크기 128과 CIFAR용 일반 데이터 증강을 쓴다. 네트워크는 파라미터 11.6M개의 26 2x64d ResNet과 25.6M개의 26 2x96d ResNet이다. 데이터셋은 CIFAR-10과, ImageNet을 32×32로 줄인 120만 장 규모의 ImageNet32x32다.

첫 실험은 26 2x64d ResNet을 CIFAR-10에서 100 에폭 학습하며 초기 학습률 $\alpha$와 $\lambda$의 격자를 훑는다. 고정 학습률, 30·60·80 에폭에서 떨어뜨리는 계단식 감소, 코사인 어닐링(cosine annealing)의 세 스케줄 모두에서 AdamW가 L2를 쓴 Adam보다 나았고, 좋은 스케줄일수록 격차가 컸다. 좌표별로 학습률을 조정하는 Adam에도 전역 스케줄이 도움이 되며, 그중 코사인 어닐링이 가장 좋았다. 이후 실험은 코사인 어닐링을 쓴다.

![고정·계단식·코사인 학습률 스케줄에서 Adam과 AdamW의 테스트 오류 격자](/assets/img/posts/decoupled-weight-decay-regularization/figure1.jpg){: w="700" }
_그림 1. 위 행은 L2 정규화를 쓴 Adam, 아래 행은 AdamW다. 왼쪽부터 고정, 계단식 감소, 코사인 어닐링 스케줄이며 CIFAR-10에서 100 에폭 학습한 결과다._

두 번째 격자 실험은 $\alpha$와 $\lambda$의 결합을 직접 확인한다. L2를 쓴 SGD에서는 좋은 설정이 모인 영역이 어느 축과도 나란하지 않고 대각선으로 놓였다. 예를 들어 $\alpha = 1/2$, $\lambda = 1/8 \times 0.001$에서는 하나만 바꾸면 결과가 나빠지고, 둘을 함께 바꿔야 개선될 여지가 있다. $\lambda' = \lambda/\alpha$라는 등가 조건에서 예상되는 모양이다. SGDW에서는 학습률이 1/1024로 덜 맞춰진 상태여도 그 값을 고정하고 감쇠 계수만 최적화하면 좋은 값인 $1/4 \times 0.001$을 찾을 수 있었다.

Adam에서는 분리 여부가 최고 성능까지 바꿨다. L2를 쓴 Adam의 최고 설정은 SGD의 최고 설정보다 뚜렷이 나빴고, 0이 아닌 L2 계수로 얻은 최고 결과도 $\lambda = 0$일 때와 비슷했다. L2 정규화의 이득이 관찰되지 않은 것이다. AdamW의 최고 설정은 Adam보다 상당히 좋았고 SGD·SGDW와 견줄 수준이었다.

![SGD, SGDW, Adam, AdamW의 학습률과 감쇠 계수에 따른 테스트 오류](/assets/img/posts/decoupled-weight-decay-regularization/figure2.jpg){: w="700" }
_그림 2. 26 2x64d ResNet을 CIFAR-10에서 100 에폭 학습한 뒤의 Top-1 테스트 오류다. 왼쪽 열은 L2 정규화(SGD, Adam), 오른쪽 열은 분리된 감쇠(SGDW, AdamW)다. 검은 원은 상위 10개 설정이며, 왼쪽 위 SGD에서 최적 영역이 대각선으로 놓인다._

## 학습 손실이 비슷할 때도 남는 AdamW의 테스트 오류 차이

100 에폭 결과만으로는 AdamW가 더 빨리 수렴한 것인지, 더 잘 일반화한 것인지 구분하기 어렵다. 논문은 26 2x96d ResNet을 CIFAR-10에서 1800 에폭 학습하며, 초기 학습률을 0.001로 고정하고 Adam의 L2 계수 12개와 AdamW의 정규화된 감쇠(normalized weight decay) 계수 7개를 비교했다. 정규화된 감쇠 계수는 배치 통과 횟수에 맞춰 크기를 조정한 값으로, 정의는 다음 절에서 다룬다.

학습 전반부에는 두 방법의 곡선이 겹치는 경우가 많았지만, 이후 AdamW가 더 낮은 학습 손실과 테스트 오류에 도달하는 경우가 많았다. 각 방법의 최고 설정을 비슷한 학습 손실에서 비교해도 AdamW의 테스트 오류가 더 낮았다. 저자들은 이를 근거로 개선이 수렴 속도만의 결과가 아니라고 본다. ImageNet32x32에서도 정성적으로 같은 결과가 나왔다.

![CIFAR-10에서 Adam과 AdamW의 학습 곡선과 일반화 결과](/assets/img/posts/decoupled-weight-decay-regularization/figure3.jpg){: w="700" }
_그림 3. 위 행은 학습 손실과 테스트 오류 곡선, 아래 행은 일반화 결과다. 오른쪽 아래에서 비슷한 학습 손실에 대응하는 테스트 오류를 비교한다._

학습을 길게 하면 스케줄과 분리된 감쇠가 필요 없어지는지도 확인했다. 고정 학습률과 L2를 쓴 기존 Adam으로 26 2x96d ResNet을 1800 에폭 학습한 결과는, 더 작은 네트워크를 AdamW로 100 에폭만 학습한 결과와 잘해야 비슷했다. 에폭 수로는 18배 차이다. 다만 1800 에폭 학습의 계산 비용 때문에 기존 Adam의 탐색은 4×4 로그 격자에 그쳤다.

## 배치 통과 횟수에 맞춘 감쇠 계수와 AdamWR

감쇠를 분리해도 $\lambda$가 학습 길이와 무관해지지는 않는다. 총 에폭 수가 늘수록 최적 $\lambda$는 작아졌다. 식 (1)의 감쇠가 매 스텝 적용되므로, 스텝이 많을수록 같은 $\lambda$의 누적 축소가 커진다는 점과 부합한다. 논문은 $\lambda$ 대신 정규화된 감쇠 계수 $\lambda_{norm}$을 튜닝하고, 실제 $\lambda$는 다음 식으로 정하자고 제안한다.

$$
\lambda = \lambda_{norm}\sqrt{\frac{b}{BT}}
$$

$b$는 배치 크기, $B$는 전체 학습 데이터 수, $T$는 총 에폭 수다. $BT/b$가 전체 배치 통과 횟수이므로 $\lambda$는 통과 횟수의 제곱근에 반비례한다. 통과 횟수가 1이면 $\lambda = \lambda_{norm}$이 되고, 논문도 $\lambda_{norm}$을 배치를 한 번만 통과시킬 때 쓸 감쇠 계수로 해석한다. $b$가 식에 들어가는 것은 같은 에폭 수에서 배치가 작을수록 감쇠의 축소 효과가 두드러진다는 Li et al. (2017)의 관찰과도 맞는다.

ImageNet32x32의 한 에폭은 CIFAR-10보다 24배 길다. 배치 크기와 에폭 수가 같다면 위 식이 주는 $\lambda$는 CIFAR-10의 $1/\sqrt{24}$이다. 이 보정 없이 CIFAR-10의 $\lambda$를 그대로 썼다면 대략 5배 큰 값이 되어 성능이 크게 나빠졌을 것이라는 저자들의 설명이 여기서 나온다. 반면 $\lambda_{norm}$의 최적값은 학습 길이, 두 데이터셋, SGDW와 AdamW 사이에서 비슷하게 유지됐고, 0.025와 0.05가 그 예로 제시된다.

이 보정은 웜 리스타트(warm restart)를 결합한 AdamWR의 전제이기도 하다. 저자들의 초기 Adam 웜 리스타트는 L2 정규화가 SGD에서만큼 잘 작동하지 않아 SGD 웜 리스타트에 미치지 못했다. AdamWR은 AdamW에 다음 스케줄을 적용한다.

$$
\eta_t = 0.5 + 0.5\cos(\pi T_{cur}/T_i) \tag{15}
$$

$T_i$는 $i$번째 구간의 에폭 수, $T_{cur}$는 마지막 재시작 이후 지난 에폭 수다. $T_{cur}$는 배치마다 갱신되므로 정수가 아니어도 된다. $T_{cur}$가 $T_i$에 도달하면 0으로 되돌리고, 가중치 $\theta_t$는 유지한 채 $\eta_t$만 1로 올린다. 첫 구간이 100 에폭이고 구간 배율 $T_{mult}$가 2이면 다음 구간은 200 에폭이 된다. 논문은 $\eta_t$가 0이 되는 재시작 직전의 가중치를 해로 쓰도록 권한다. 정규화된 감쇠 식의 $T$에는 전체 학습이 아니라 현재 구간의 총 에폭 수를 넣는다. 구간마다 길이가 다르므로 $\lambda$도 구간에 따라 달라진다.

![CIFAR-10과 ImageNet32x32에서 옵티마이저별 테스트 오류 곡선](/assets/img/posts/decoupled-weight-decay-regularization/figure4.png){: w="700" }
_그림 4. 왼쪽은 CIFAR-10의 Top-1 오류, 오른쪽은 ImageNet32x32의 Top-5 오류다. 첫 재시작 시점에서 AdamWR과 AdamW의 차이를 볼 수 있다._

AdamWR은 AdamW와 같은 수준의 개선을 얻으면서, 학습 도중 어느 시점에 멈춰도 쓸 만한 해를 내는 성능(anytime performance)은 훨씬 좋았다. 첫 재시작 시점의 결과를 보면 AdamW를 최대 10배까지 가속했다. CIFAR-10에서는 이 개선으로 Adam과 SGDWR 사이의 격차가 대부분 좁혀졌고, ImageNet32x32에서는 SGDWR과 비슷한 성능이 나왔다.

## 이미지 분류 밖에서 확인된 범위

저자들의 체계적인 비교는 CIFAR-10과 ImageNet32x32 이미지 분류에 집중되어 있다. 다른 영역에서 Adam과 AdamW를 맞비교한 수치로는, Völker et al. (2018)의 저자들이 별도로 제공한 결과가 실려 있다. 두개내 뇌전도(intracranial EEG)에서 오류 관련 뇌 신호를 분류하는 과제이며, 두 옵티마이저의 하이퍼파라미터 설정은 같다.

| 네트워크 | Adam 테스트 정확도 | AdamW 테스트 정확도 |
|---|---:|---:|
| Deep4Net | 71.37% | 73.68% |
| ResNet 변형 | 61.34% | 72.04% |

두 네트워크 모두 AdamW가 높았고, 논문이 통계적으로 유의하다고 명시한 것은 ResNet 쪽이다. Zhang et al. (2018)도 SGD, Adam, K-FAC을 CIFAR에서 비교해, L2와 가중치 감쇠가 달라지는 경우에는 분리된 감쇠가 일관되게 나았다고 보고했다. Radford et al. (2018)은 AdamW로 트랜스포머(Transformer)를 학습했지만, 이 논문이 전하는 것은 채택 사실과 벤치마크 성과이며 옵티마이저만 바꾼 비교는 아니다.

적용할 때는 다음 조건을 함께 봐야 한다.

- **과제의 범위**: 저자들은 이미지 분류 결과를 더 넓은 과제, 특히 정규화가 중요할 것으로 예상되는 과제에서 검증해야 한다고 적었다. AdaGrad와 AMSGrad에서도 비슷한 결과가 나오리라는 것은 저자들의 예상이며 실험 결과가 아니다.
- **분리의 정도**: SGDW와 AdamW는 $\alpha$와 $\lambda$의 명시적 결합을 없애지만, 문제에 따른 암묵적 결합은 남을 수 있다. 감쇠 계수의 최적값이 학습 길이에 따라 달라지는 문제도 $\lambda_{norm}$으로 따로 다뤄야 한다.
- **제곱근 스케일링의 근거**: 이 규칙은 CIFAR-10의 초기 실험에서 나와 ImageNet32x32에서 재확인됐다. 저자들은 실험이 포괄적이지 않으며 더 나은 규칙이 있을 가능성이 크다고 밝힌다.

논문이 증명한 것은 L2 정규화와 가중치 감쇠가 적응형 방법에서 서로 다른 갱신이라는 점까지다. 분리된 감쇠가 더 잘 일반화한다는 주장은 위 실험들의 조건에 기대고 있다. 따라서 Adam 설정을 AdamW로 옮길 때는 기존 L2 계수를 그대로 재사용하지 말고 $\lambda$를 새로 탐색하는 편이 명제 2와 맞는다.
