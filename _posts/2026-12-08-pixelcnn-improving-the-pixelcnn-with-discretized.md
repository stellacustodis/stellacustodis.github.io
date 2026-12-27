---
title: "PixelCNN++: Improving the PixelCNN with Discretized Logistic Mixture Likelihood and Other Modifications"
seo_title: "PixelCNN++ 논문 리뷰: 로지스틱 혼합 우도로 PixelCNN 개선하기"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/pixelcnn-improving-the-pixelcnn-with-discretized/
categories:
  - AI
  - Paper Review
tags: [paper-review, pixelcnn, autoregressive-model, generative-model, density-estimation]
description: "PixelCNN의 256-way softmax를 이산화 로지스틱 혼합 우도로 바꾸고 픽셀 단위 조건화, 다운샘플링, short-cut, dropout을 더해 CIFAR-10에서 2.92 bits/sub-pixel을 보고한 PixelCNN++를 수식과 ablation 중심으로 정리한다."
related: [pixelsnail-an-improved-autoregressive-generative, density-estimation-using-real-nvp, auto-encoding-variational-bayes]
paper:
  authors: "Tim Salimans, Andrej Karpathy, Xi Chen, Diederik P. Kingma"
  venue: "ICLR 2017"
  presentation: "Poster"
  institutions: ["OpenAI"]
  notable_authors: ["Diederik P. Kingma", "Xi Chen", "Tim Salimans"]
  code: "https://github.com/openai/pixel-cnn"
---

PixelCNN은 계산 가능한(tractable) 우도(likelihood)를 갖는 이미지 생성 모델이다. 이미지의 확률을 sub-pixel(한 픽셀의 색 채널 하나) 단위 조건부 확률의 곱으로 인수분해하고, 각 조건부를 합성곱 신경망으로 표현한다. 이 논문은 저자들이 PixelCNN을 자체 구현하면서 넣은 다섯 가지 수정을 설명하고, 구현을 [github.com/openai/pixel-cnn](https://github.com/openai/pixel-cnn)에 공개한다. 다섯 가지 수정은 다음과 같다.

- 256-way softmax를 대신하는 이산화 로지스틱 혼합(discretized logistic mixture) 우도
- R/G/B sub-pixel 대신 픽셀 전체를 단위로 하는 조건화
- 여러 해상도의 구조를 효율적으로 잡기 위한 다운샘플링
- 최적화를 더 빠르게 하는 추가 short-cut 연결
- dropout을 이용한 정규화

저자들은 이 수정을 모두 넣은 모델로 CIFAR-10에서 sub-pixel당 2.92비트의 테스트 음의 로그우도를 보고한다. 3.4절의 ablation은 이 가운데 세 가지만 하나씩 제거해 확인한다. 이산화 로지스틱 혼합 우도는 softmax로 되돌린 실험과 이산화를 없앤 실험 두 가지로 확인하고, 나머지 둘은 short-cut 연결과 dropout이다. 픽셀 단위 조건화와 다운샘플링은 따로 제거한 비교 실험이 없다.

## 256-way softmax를 반올림된 연속 강도의 로지스틱 혼합으로 바꾼 출력 분포

PixelCNN(van den Oord et al., 2016b)은 이미지 $x$의 밀도를 모든 sub-pixel에 대해 $p(x)=\prod_i p(x_i \mid x_{<i})$로 완전히 인수분해한다. 조건부 분포들은 합성곱 신경망으로 파라미터화되며 모두 파라미터를 공유한다. 관측된 이미지가 주어지면 모든 조건부를 GPU에서 병렬로 평가할 수 있어 계산도 효율적이다. 원래 모델은 각 sub-pixel의 조건부를 256-way softmax로 둔다. 이 방식은 유연성이 크지만, 논문은 다음 문제를 지적한다.

- 메모리 비용이 크다.
- 특히 학습 초기에 네트워크 파라미터에 대한 그래디언트가 매우 희소해질 수 있다.
- 표준 파라미터화에서는 모델이 128이 127, 129와 가깝다는 사실을 모른다. 이 관계를 먼저 학습해야 상위 구조로 넘어갈 수 있다.
- 어떤 sub-pixel 값이 한 번도 관측되지 않는 극단적인 경우, 모델은 그 값에 확률 0을 주도록 학습한다.
- 관측값이 보통의 8비트보다 정밀한 데이터에서는 문제가 특히 커진다. 극단적으로 정밀한 값이 관측되면 지금 형태의 PixelCNN은 감당하기 어려운 메모리와 계산을 요구하고 학습도 매우 느려진다.

PixelCNN++는 관측된 sub-pixel 값 $x\in\{0,\dots,255\}$ 뒤에 연속 분포를 따르는 잠재 색 강도 $\nu$가 있다고 가정한다. $\nu$를 가장 가까운 8비트 값으로 반올림한 것이 $x$다. Kingma et al. (2016)의 VAE와 같은 가정이다. $\nu$의 분포는 $K$개 로지스틱 분포의 혼합으로 둔다.

$$
\nu \sim \sum_{i=1}^{K} \pi_i \,\mathrm{logistic}(\mu_i, s_i) \tag{1}
$$

$\pi_i$는 성분 가중치이고, $\mu_i$와 $s_i$는 성분 $i$의 위치와 스케일이다. 반올림 가정 아래에서 $x$의 확률은 $\nu$가 구간 $[x-0.5,\,x+0.5]$에 떨어질 확률이다. 로지스틱 분포의 누적분포함수는 시그모이드 $\sigma((t-\mu_i)/s_i)$이므로, 이 확률은 구간 양 끝에서의 누적분포함수 값의 차로 바로 계산된다. 0과 255를 제외한 $x$에서는 다음과 같다.

$$
P(x\mid\pi,\mu,s) = \sum_{i=1}^{K}\pi_i\left[\sigma\!\left(\frac{x+0.5-\mu_i}{s_i}\right) - \sigma\!\left(\frac{x-0.5-\mu_i}{s_i}\right)\right] \tag{2}
$$

$\sigma$는 로지스틱 시그모이드 함수다. 경계에서는 $x=0$일 때 $x-0.5$를 $-\infty$로, $x=255$일 때 $x+0.5$를 $+\infty$로 바꾼다.

이 경계 규칙을 식 (2)에 대입하면 $\sigma(-\infty)=0$, $\sigma(+\infty)=1$이므로 다음을 얻는다.

$$
P(0)=\sum_{i=1}^{K}\pi_i\,\sigma\!\left(\frac{0.5-\mu_i}{s_i}\right),\qquad
P(255)=\sum_{i=1}^{K}\pi_i\left[1-\sigma\!\left(\frac{254.5-\mu_i}{s_i}\right)\right]
$$

0은 $\nu\le 0.5$인 질량을 전부 받고, 255는 $\nu>254.5$인 질량을 전부 받는다. 같은 정의로 $x=0,\dots,255$의 확률을 모두 더하면 인접 구간이 공유하는 경계 항이 서로 소거된다. 성분마다 $\sigma(+\infty)-\sigma(-\infty)=1$이 남으므로, 혼합 가중치가 음이 아니고 합이 1이면 전체 합도 1이다.

이 방식은 기존의 연속 혼합 모델(Domke et al., 2008; Theis et al., 2012; Uria et al., 2013; Theis & Bethge, 2015)을 따르되, $\nu$가 $x$로 반올림되는 과정을 명시적으로 모델링한다. 논문은 그 덕분에 유효 범위 [0, 255] 밖의 값에 확률 질량을 배정하지 않고, 경계값 0과 255에 이웃 값보다 큰 확률을 자연스럽게 준다고 설명한다. 그림 1의 CIFAR-10 분포에서 255는 이웃 값보다 훨씬 자주 나타나므로 이 성질이 데이터와 잘 맞는다. 논문은 연속 분포나 절단(truncated) 분포로는 이런 경계 질량을 모델링하기 더 어렵다고 본다.

![CIFAR-10 전체 sub-pixel 값의 주변 분포](/assets/img/posts/pixelcnn-improving-the-pixelcnn-with-discretized/figure1.png){: w="700" }
_그림 1. CIFAR-10 전체 sub-pixel 값의 주변 분포. 가로축은 sub-pixel 값(0~255), 세로축은 빈도다. 오른쪽 끝의 255가 이웃 값보다 훨씬 자주 나타난다._

식 (2)의 형태에서 앞에서 든 softmax의 문제 가운데 몇 가지에 대응하는 성질이 나온다.

- $s_i>0$이고 $\sigma$가 순증가하므로 모든 값이 양의 확률을 받는다.
- 이웃한 값은 같은 누적분포의 인접 구간이다. 그래서 $\mu_i$가 움직이면 확률 질량이 주변 값으로 연속적으로 옮겨 가고, 값 사이의 가까움이 분포의 형태에 이미 들어 있다.
- sub-pixel 하나의 분포는 성분마다 $(\pi_i,\mu_i,s_i)$ 세 값으로 정해진다. 출력 크기는 성분 수 $K$에 따라 정해지고, 값의 단계 수와는 무관하다.

저자들은 5개 정도의 적은 성분이면 픽셀의 조건부 분포를 정확히 모델링하기에 충분하다고 실험적으로 보고한다. 네트워크 출력의 차원이 크게 낮아지면서 손실의 그래디언트가 훨씬 조밀해졌고, 실험에서 최적화 수렴이 특히 학습 초기에 크게 빨라졌다고 한다. 다만 원래 아키텍처(van den Oord et al., 2016c)와 다른 변경도 함께 들어갔다. 그래서 저자들은 같은 효과가 원래 PixelCNN에도 나타난다고는 확신할 수 없다는 단서를 붙인다.

식 (2)와 경계 규칙을 계산 순서대로 풀어쓰면 다음과 같다.

```python
import math

def sigmoid(t):
    if t >= 0:
        return 1.0 / (1.0 + math.exp(-t))
    e = math.exp(t)
    return e / (1.0 + e)

def discretized_logistic_mixture_prob(x, pi, mu, s):
    # x: 0~255 정수 sub-pixel 값
    # pi, mu, s: 길이 K인 혼합 가중치, 위치, 스케일 (식 2)
    p = 0.0
    for k in range(len(pi)):
        upper = 1.0 if x == 255 else sigmoid((x + 0.5 - mu[k]) / s[k])  # 255: x+0.5 -> +inf
        lower = 0.0 if x == 0 else sigmoid((x - 0.5 - mu[k]) / s[k])    # 0:   x-0.5 -> -inf
        p += pi[k] * (upper - lower)
    return p
```

식 (2)가 확률이 되려면 $\pi_i$가 음이 아니고 합이 1이며, $s_i>0$이어야 한다. 네트워크 출력을 이 조건에 맞추는 변환은 논문 본문에 적혀 있지 않다.

식 (2)는 두 시그모이드 값의 차다. $x$가 $\mu_i$에서 $s_i$ 단위로 멀리 떨어지면 두 값이 함께 0이나 1 쪽에 붙어서 차이가 매우 작아진다. 위 코드처럼 확률을 먼저 계산한 뒤 로그를 취하면, 이 영역에서 부동소수점 차이가 0으로 떨어져 로그가 발산할 수 있다. 따라서 손실로 쓰는 로그 확률은 별도로 안정화해서 계산해야 한다. 논문은 식 (2)의 로그를 수치적으로 안정되게 계산하는 구현이 공개 코드에 들어 있다고 밝힌다.

## 혼합 성분을 공유하고 R→G→B 순서로 평균만 옮기는 픽셀 단위 분포

원래 PixelCNN은 한 픽셀의 R, G, B 세 sub-pixel까지 순서대로 인수분해한다. 이 방식은 일반적인 의존 구조를 허용하지만 모델을 복잡하게 만든다. 네트워크는 특징 맵의 공간 위치를 추적하는 것에 더해, 모든 특징 맵을 현재 위치의 R/G/B를 볼 수 있는지에 따라 세 그룹으로 나눠 관리해야 한다.

PixelCNN++는 이미지에서 위쪽과 왼쪽에 있는 온전한 픽셀에만 조건화하고, 예측할 픽셀의 세 채널에 대한 결합 분포를 한 번에 출력한다. 저자들은 sub-pixel 단위 인수분해가 더하는 복잡성이 불필요해 보인다고 판단한다. 한 픽셀 안 색 채널 사이의 의존성은 비교적 단순할 가능성이 크고, 이를 모델링하는 데 깊은 네트워크가 필요하지 않다는 이유다.

결합 분포는 픽셀 안에서 작은 인수분해 모델로 정의된다. 위치 $(i,j)$의 픽셀을 $(r_{i,j},g_{i,j},b_{i,j})$라 하고, 혼합 지시 변수와 이전 픽셀로 이루어진 문맥을 $C_{i,j}$라 하자. 식 (3)의 첫 두 관계는 다음과 같다.

$$
\begin{aligned}
p(r_{i,j},g_{i,j},b_{i,j}\mid C_{i,j}) &= P(r_{i,j}\mid \mu_r(C_{i,j}), s_r(C_{i,j})) \times P(g_{i,j}\mid \mu_g(C_{i,j}, r_{i,j}), s_g(C_{i,j})) \\
&\quad \times P(b_{i,j}\mid \mu_b(C_{i,j}, r_{i,j}, g_{i,j}), s_b(C_{i,j})) \\
\mu_g(C_{i,j}, r_{i,j}) &= \mu_g(C_{i,j}) + \alpha(C_{i,j})\, r_{i,j}
\end{aligned}
$$

세 채널은 다음 순서로 예측한다.

1. red는 앞 절의 이산화 로지스틱 혼합 형태로 예측한다.
2. green도 같은 형태이지만, 혼합 성분의 평균이 이미 정해진 red 값에 선형으로 의존한다.
3. blue도 같은 방식으로 모델링한다. 평균은 red와 green 값에만 선형으로 의존하고, 그 계수가 $\beta$, $\gamma$다.

식 (3)의 셋째 줄은 blue 평균을 $\mu_b(C_{i,j}, r_{i,j}, g_{i,j}) = \mu_b(C_{i,j}) + \beta(C_{i,j})\,r_{i,j} + \gamma(C_{i,j})\,b_{i,j}$로 적는다. 좌변의 인자는 $(C_{i,j}, r_{i,j}, g_{i,j})$이고, 본문도 blue가 red와 green 채널에만 선형으로 의존한다고 설명한다. 따라서 마지막 항은 $\gamma(C_{i,j})\,g_{i,j}$로 읽어야 앞뒤가 맞는다. 인쇄된 식대로라면 blue의 평균이 아직 뽑지 않은 blue 자신에 의존하게 되므로, 식을 구현으로 옮길 때 이 항을 확인해야 한다.

$\alpha,\beta,\gamma$는 혼합 성분과 이전 픽셀에 따라 정해지는 스칼라 계수다. 같은 기호 $\mu_g$가 두 번 쓰이는 점에 주의해야 한다. 좌변의 $\mu_g(C_{i,j}, r_{i,j})$는 red를 반영한 평균이고, 우변의 $\mu_g(C_{i,j})$는 문맥만으로 정한 기본 평균으로 읽힌다. 또 스케일 $s_g$, $s_b$는 $C_{i,j}$만의 함수다. 따라서 앞 채널의 값은 뒤 채널 분포의 평균만 옮기고 퍼짐은 바꾸지 않는다. $C_{i,j}$에는 현재 픽셀의 채널이 들어가지 않으므로, 이전 픽셀에 대한 네트워크 계산 한 번으로 픽셀의 계수를 모두 얻을 수 있다. 채널 사이에는 선형 보정만 남는다.

혼합 지시 변수는 세 채널이 공유한다. 생성 모델은 픽셀마다 혼합 성분 하나를 먼저 뽑고, 그 성분에서 색 채널을 하나씩 뽑는다. 다음과 같이 기호를 정하자.

- $x_{<(i,j)}$: 위치 $(i,j)$ 이전의 픽셀
- $P_k$: 성분 $k$의 위치와 스케일만 쓰는 단일 성분 이산화 로지스틱

공유 지시 변수를 주변화하면 픽셀 우도는 다음처럼 풀어쓸 수 있다(위치 첨자는 생략한다).

$$
p(r,g,b\mid x_{<(i,j)})=\sum_{k=1}^{K}\pi_k\,P_k(r)\,P_k(g\mid r)\,P_k(b\mid r,g)
$$

성분에 대한 합이 세 채널 확률의 곱 바깥에 있다. 채널마다 식 (2)의 혼합 확률을 따로 계산해서 곱하면, 채널별로 성분을 독립적으로 고르는 다른 모델이 된다. 구현할 때는 합과 곱의 순서를 지켜야 한다.

저자들은 로지스틱 대신 이산화 단변량 가우시안을 썼다면, 이 구조가 전체 공분산(full covariance)을 갖는 (이산화) 3차원 가우시안 혼합으로 픽셀 전체를 예측하는 것과 정확히 같았을 것이라고 설명한다. 로지스틱과 가우시안이 매우 비슷하므로 실제 모델도 이에 아주 가깝다고 본다. 즉 성분을 공유한 채 평균만 선형으로 옮기는 구조가, 한 성분 안에서 채널 간 상관을 표현하는 방식이라고 읽을 수 있다.

## stride 2 다운샘플링과 대칭 short-cut으로 32×32·16×16·8×8을 오가는 6블록 구조

원래 PixelCNN은 수용 영역(receptive field)이 작은 합성곱만 쓴다. 이런 합성곱은 국소 의존성은 잘 잡지만 장거리 구조를 모델링하는 데는 반드시 유리하지 않다. 저자들은 좋은 로그우도를 얻는 데는 짧은 범위의 의존성만으로 충분한 경우가 많다고 본다(Table 2). 한편 장거리 의존성을 명시적으로 잡게 하면 생성 이미지의 지각 품질이 좋아질 수 있다고 본다(그림 3과 그림 5 비교).

네트워크가 여러 해상도에서 구조를 다루게 하는 한 가지 방법은 확장 합성곱(dilated convolution)을 넣는 것으로, van den Oord et al. (2016a)와 Kalchbrenner et al. (2016b)가 제안했다. PixelCNN++는 대신 stride 2 합성곱으로 다운샘플링한다. 논문의 설명은 다음과 같다. 확장 합성곱은 zero padding 때문에 점점 커지는 입력 위에서 연산한다. 반면 다운샘플링은 두 공간 차원 모두 stride 2이므로 한 번 할 때마다 입력 크기를 4분의 1로 줄이고, 같은 다해상도 처리를 더 적은 계산으로 수행한다. 대가는 다운샘플링에서 잃는 정보다. 저자들은 추가 short-cut 연결로 이를 보완하면 다운샘플링이 확장 합성곱과 같은 성능을 냈다고 보고하지만, 이 비교의 수치는 제시하지 않는다.

뼈대는 van den Oord et al. (2016c)의 Gated PixelCNN처럼 downward 스트림과 downward+rightward 스트림, 두 개의 합성곱 스트림에 residual 연결을 쓴다. 32×32 입력에서 모델은 ResNet 층 5개로 된 블록 6개로 이루어진다.

- 블록 1–2, 2–3 사이에서는 strided 합성곱으로 해상도를 줄인다.
- 블록 4–5, 5–6 사이에서는 전치 strided 합성곱(transposed strided convolution)으로 해상도를 되돌린다.

stride가 2이므로, 그림 2에 표시된 것처럼 블록 해상도는 32×32, 16×16, 8×8, 8×8, 16×16, 32×32로 바뀐다. 다운샘플링과 업샘플링에서 잃는 정보를 아래층에서 되찾을 수 있도록 short-cut을 추가한다. 블록 1의 ResNet 층을 블록 6의 대응 층에 잇고, 같은 방식으로 블록 2를 5에, 블록 3을 4에 잇는다. 그림 2의 캡션은 이를 "전체 층 수가 $K$일 때 $k$번째 층이 $(K-k)$번째 층에 직접 입력을 준다"고 표현한다. 여기서 $K$는 식 (1)의 혼합 성분 수와 다른 기호다. 저자들은 이 구조가 top-down 추론을 쓰는 Kingma et al. (2016)의 VAE, 그리고 이미지 분할용 U-net(Ronneberger et al., 2015)과 닮았다고 설명한다.

블록당 층 수는 표기가 엇갈린다. 본문은 ResNet 층 5개로 적고, 그림 2의 캡션과 범례는 6개 층 묶음(sequence)으로 나눈다고 적는다. 논문은 완전한 세부를 공개 코드에 맡기므로, 층 단위 연결을 그대로 재현하려면 코드의 구성을 기준으로 삼아야 한다.

![PixelCNN++의 두 스트림 구조와 다운·업샘플링, 장거리 skip 연결](/assets/img/posts/pixelcnn-improving-the-pixelcnn-with-discretized/figure2.png){: w="800" }
_그림 2. 두 스트림 residual 구조에 다운샘플링·업샘플링과 대칭 블록 간 장거리 skip 연결을 더한 PixelCNN++ 구조. 위쪽 숫자는 각 블록의 해상도다._

CIFAR-10 실험의 구성은 다음과 같다.

- 인코딩 부분: residual 층 5개짜리 ResNet 블록 3개를 2×2 다운샘플링으로 잇는다.
- 디코딩 부분: 같은 구조에 다운샘플링 대신 업샘플링을 쓴다.
- 모든 residual 층: 특징 맵 192개, dropout 비율 0.5.

dropout은 과적합(overfitting) 때문에 넣는다. PixelCNN은 학습 데이터에 과적합할 만큼 표현력이 크다. 저자들은 과적합된 모델이 학습 이미지를 그대로 재현하는 데 그치지 않고, 지각 품질이 낮은 이미지를 만든다고 보고한다. PixelCNN++는 residual 경로의 첫 번째 합성곱 뒤에 표준 binary dropout을 적용한다. wide residual network(Zagoruyko & Komodakis, 2016)에서 dropout을 적용하는 방식과 비슷하다.

## CIFAR-10 테스트 2.92 bits/sub-pixel과 클래스 조건부 모델의 과적합

위 수정을 모두 넣은 모델의 CIFAR-10 무조건부 생성 결과가 Table 1이다. 수치는 sub-pixel 하나당 음의 로그우도를 비트로 나타낸 값이며, 낮을수록 좋다. 논문은 3.4.2절에서 Table 1의 2.92를 bits per dimension으로도 부르므로, 이 글에서도 두 표현을 같은 뜻으로 쓴다.

| Model | Bits per sub-pixel |
|---|---:|
| Deep Diffusion (Sohl-Dickstein et al., 2015) | 5.40 |
| NICE (Dinh et al., 2014) | 4.48 |
| DRAW (Gregor et al., 2015) | 4.13 |
| Deep GMMs (van den Oord & Dambre, 2015) | 4.00 |
| Conv DRAW (Gregor et al., 2016) | 3.58 |
| Real NVP (Dinh et al., 2016) | 3.49 |
| PixelCNN (van den Oord et al., 2016b) | 3.14 |
| VAE with IAF (Kingma et al., 2016) | 3.11 |
| Gated PixelCNN (van den Oord et al., 2016c) | 3.03 |
| PixelRNN (van den Oord et al., 2016b) | 3.00 |
| **PixelCNN++** | **2.92** |

_Table 1. CIFAR-10 생성 모델의 음의 로그우도(bits per sub-pixel)._

PixelCNN++의 2.92가 표에서 가장 낮고, PixelRNN의 3.00과 Gated PixelCNN의 3.03이 그다음이다. 저자들은 이를 CIFAR-10 테스트 로그우도의 state-of-the-art 결과로 제시한다. 나머지 행은 논문이 비교를 위해 함께 실은 기존 모델의 값이다.

![CIFAR-10으로 학습한 PixelCNN++의 무조건부 샘플](/assets/img/posts/pixelcnn-improving-the-pixelcnn-with-discretized/figure3.jpg){: w="600" }
_그림 3. CIFAR-10으로 학습한 PixelCNN++의 무조건부 샘플. 작은 수용 영역 모델의 샘플(그림 5)과 비교되는 기준이다._

클래스 조건부 생성은 van den Oord et al. (2016c)를 따라 모델을 CIFAR-10 클래스 레이블에 조건화한 것이다. 클래스 레이블의 one-hot 인코딩을 선형 사영해서, 네트워크의 각 합성곱 유닛마다 클래스에 따라 달라지는 별도의 bias 벡터로 쓴다. 저자들은 클래스 조건부로 만들면 학습 데이터에 대한 과적합을 피하기가 더 어려워졌다고 보고하며, 이 경우의 최선 테스트 값으로 2.94를 제시한다. 원문은 이 값을 "test log-likelihood"라고만 부르고 단위를 적지 않는다. Table 1과 같은 bits per sub-pixel 음의 로그우도로 읽으면, 클래스 정보를 추가로 받은 모델이 무조건부 모델의 2.92보다 나쁜 값에 머물렀다는 뜻이다. 그림 4의 샘플은 열마다 정성적으로 다르게 보이며, 저자들은 여러 열에서 클래스 레이블을 분명히 알아볼 수 있다고 설명한다.

![클래스 조건부 샘플과 실제 CIFAR-10 이미지](/assets/img/posts/pixelcnn-improving-the-pixelcnn-with-discretized/figure4.jpg){: w="800" }
_그림 4. 클래스 조건부 PixelCNN++ 샘플(왼쪽, 1~10열이 CIFAR-10의 10개 클래스)과 비교용 실제 CIFAR-10 이미지(오른쪽)._

## 11x5·15x8 수용 영역으로 제한한 Small PixelCNN의 우도와 샘플

van den Oord et al. (2016b)은 수용 영역의 크기와 수용 영역 안의 맹점(blind spot) 제거가 PixelCNN의 성능에 중요하다는 가설을 세웠다. 이어 van den Oord et al. (2016c)은 이전 모델에 있던 맹점을 없애는 개선을 도입했다. 이 논문은 이와 다른 관찰을 보고한다. 수용 영역이 꽤 작아도 용량이 충분하면 CIFAR-10에서 경쟁력 있는 생성 모델링 성능을 낼 수 있다는 것이다.

실험은 PixelCNN++에서 다운샘플링 블록을 빼고 층 수를 줄여 수용 영역을 11x5와 15x8로 제한한다. 수용 영역이 11x5라는 것은 한 픽셀의 조건부 분포가 그 픽셀 위쪽의 11x5 크기 직사각형, 그리고 왼쪽의 $(11-1)/2=5$, 즉 5x1 블록에 의존한다는 뜻이다. 수용 영역을 제한하면 층이 크게 줄어 네트워크 용량도 함께 떨어진다. 그래서 저자들은 깊이만 줄인 "Plain" Small PixelCNN 외에, 수용 영역을 키우지 않고 표현력을 높이는 두 변형을 둔다.

- **NIN(Network in Network)**: 수용 영역을 키우는 일반 합성곱 블록 사이에 1x1 합성곱으로 된 gated ResNet 블록을 추가한다. 이 실험에서는 한 층 걸러 NIN 블록 3개를 넣었다.
- **Autoregressive Channel**: 1x1 합성곱 gated ResNet 블록을 통해 채널 집합 사이에 skip 연결을 둔다.

| Model | Bits per sub-pixel |
|---|---:|
| Field=11x5, Plain | 3.11 |
| Field=11x5, NIN | 3.09 |
| Field=11x5, Autoregressive Channel | 3.07 |
| Field=15x8, Plain | 3.07 |
| Field=15x8, NIN | 3.04 |
| Field=15x8, Autoregressive Channel | 3.03 |

_Table 2. Small PixelCNN의 CIFAR-10 bits per sub-pixel._

표에서 읽을 수 있는 내용은 다음과 같다.

- 같은 수용 영역에서는 Plain, NIN, Autoregressive Channel 순으로 값이 낮아진다.
- 같은 변형끼리 비교하면 15x8이 11x5보다 낮다.
- 11x5의 Autoregressive Channel과 15x8의 Plain은 둘 다 3.07이다. 이 범위에서는 용량을 늘린 작은 수용 영역이 더 큰 수용 영역의 기본 모델과 같은 값에 닿는다.
- 가장 작은 설정인 11x5 Plain의 3.11도 Table 1에서 맹점이 있던 원래 PixelCNN의 3.14보다 낮다.
- 15x8 Autoregressive Channel의 3.03은 Table 1의 Gated PixelCNN과 같은 값이다.

다만 논문은 Small PixelCNN을 다운샘플링 블록을 빼고 층 수를 줄인 PixelCNN++로 설명한다. 이산화 로지스틱 혼합 우도 같은 다른 수정은 남아 있는 것으로 읽히므로, 3.14와의 비교가 수용 영역과 맹점만의 효과를 분리한 것은 아니다.

우도와 샘플은 다른 결과를 보인다. 저자들은 작은 수용 영역 모델이 좋은 우도 점수를 얻지만 샘플에는 전역 구조가 부족하다고 설명한다.

![3.03 bits/dim Small PixelCNN의 샘플](/assets/img/posts/pixelcnn-improving-the-pixelcnn-with-discretized/figure5.jpg){: w="600" }
_그림 5. 3.03 bits/dim Small PixelCNN의 샘플. 우도는 Gated PixelCNN과 같은 값이지만, 논문은 이 샘플에 전역 구조가 부족하다고 설명한다._

## softmax 대체·균등 노이즈 역양자화·short-cut 제거·dropout 제거 ablation

3.4절은 CIFAR-10 실험에서 수정을 하나씩 제거한 재실험 네 가지를 보고한다. 앞의 두 실험은 모두 이산화 로지스틱 혼합 우도에 관한 것이다. 하나는 출력 분포를 softmax로 바꾸고, 다른 하나는 이산화를 없애고 연속 모델로 바꾼다.

### 픽셀당 1536개 값을 출력하는 softmax 우도

출력 분포를 256-way softmax로 바꾸되, 각 sub-pixel의 logit 256개가 앞선 sub-pixel의 관측값에 선형으로 의존하게 하고 그 계수도 모델이 출력하게 한다. 논문은 그래서 이 softmax 모델이 logistic mixture 모델보다 엄밀히 더 유연하다고 설명한다. 다만 파라미터화는 van den Oord et al. (2016c)과 상당히 다르다. 모델은 픽셀마다 1536개 숫자를 출력한다. sub-pixel별로 256개 값의 logit, 그리고 sub-pixel 간 의존 계수다.

논문은 그림 6의 학습 곡선으로 이 모델이 원래 모델보다 느리게 학습된다는 것을 보이고, 저자들의 TensorFlow 구현에서 epoch당 실행 시간도 상당히 길었다고 보고한다. 저자들은 자신들의 아키텍처에서는 logistic mixture가 확실히 낫다고 결론짓는다. 아키텍처가 다른 점이 있으므로 van den Oord et al. (2016c)의 모델에도 같은 결론이 성립하는지는 말할 수 없다고 덧붙인다.

![logistic mixture 우도와 softmax 우도의 학습 곡선](/assets/img/posts/pixelcnn-improving-the-pixelcnn-with-discretized/figure6.png){: w="700" }
_그림 6. logistic mixture 우도 모델(original)과 softmax 우도 모델의 학습 곡선. 세로축은 bits per dim이며, 그래프 범위 내내 original 곡선이 softmax 곡선보다 아래에 있다._

### 균등 노이즈로 역양자화한 연속 혼합: 같은 설정에서 3.11 bits/dim

이산값을 직접 모델링하는 대신, 표준 균등분포의 노이즈를 더해 역양자화(de-quantization)한 뒤 연속 데이터로 모델링하는 방법도 있다(Uria et al., 2013 등). 논문은 이것을 변분 오토인코더([Kingma & Welling, 2013](/posts/auto-encoding-variational-bayes/); Rezende et al., 2014)로 해석한다.

- 역양자화된 픽셀 $z$가 잠재 코드이고, 모델은 그 사전분포를 잡는다.
- $z$에서 원래 이산 픽셀 $x$를 완벽히 복원할 수 있으므로, 변분 하한(variational lower bound)에서 재구성 항이 사라진다.
- 표준 균등분포의 엔트로피가 0이므로, 남는 항은 역양자화된 픽셀의 로그우도다.

연속 밀도를 $p$, 각 sub-pixel 값에 더하는 표준 균등 노이즈를 $u$로 쓰고 이 서술을 식으로 옮기면 다음과 같다.

$$
\log P(x)\ \ge\ \mathbb{E}_{u}\big[\log p(x+u)\big]
$$

Table 1의 2.92 결과와 같은 모델 설정에서 우도의 이산화만 제거하고, 이미지 데이터에 표준 균등 노이즈를 더해 다시 학습한다. 그러면 Theis et al. (2012), Uria et al. (2013), Theis & Bethge (2015) 등과 같은 계열의 연속 혼합 모델이 된다. 최적화 후 이 모델이 주는 데이터 로그우도의 변분 하한은 3.11 bits per dimension이다. 저자들은 2.92와의 차이를 우도 모델에서 이산화를 쓰는 이점으로 해석한다.

두 숫자를 비교할 때는 성격이 다르다는 점을 고려해야 한다. 3.11은 로그우도의 하한에서 나온 값이므로, 비트 단위로는 VAE 해석에서 이 모델이 이산 데이터에 주는 음의 로그우도의 상한이다. 반면 2.92는 이산 우도를 직접 계산한 값이다. 따라서 두 수의 차이에는 하한이 느슨한 정도가 섞여 있을 수 있으며, 논문은 이 차이를 나눠서 측정하지 않는다.

### short-cut 연결 제거: 학습 실패

2.4절에서 추가한 short-cut 연결을 제거하고 무조건부 CIFAR-10 실험을 다시 돌리면, 그림 7처럼 모델이 학습에 실패한다. 그림 7에서 short-cut이 없는 모델의 곡선은 그래프 범위 내내 원래 모델의 곡선보다 크게 높은 곳에 머문다. 저자들은 그 이유를 서브샘플링으로 추정한다. 서브샘플링이 버린 정보는 다른 경로로 쉽게 복구할 수 없다는 것이다. 다운샘플링이 확장 합성곱과 같은 성능을 냈다는 2.3절의 보고도 이 연결이 있다는 조건에서 나온 결과다.

3.4.3절 본문은 제거한 연결을 그림 2의 점선이라고 가리킨다. 그런데 그림 2의 범례에서 점선은 identity (skip) 연결이고 두 8×8 블록 사이에만 그려져 있으며, 블록 사이를 멀리 잇는 연결은 실선 곡선(convolutional connection)으로 그려져 있다. 그림만으로는 제거 대상이 정확히 어느 연결인지 확정하기 어려우므로, 앞의 층 수 표기와 마찬가지로 재현할 때는 공개 코드를 기준으로 삼아야 한다.

![short-cut 연결 유무에 따른 학습 곡선](/assets/img/posts/pixelcnn-improving-the-pixelcnn-with-discretized/figure7.png){: w="700" }
_그림 7. short-cut 연결이 있는 모델(original)과 없는 모델(no short-cuts)의 학습 곡선._

### dropout 제거: 학습 집합 2.0 미만, 테스트 6.0 초과

dropout 없이 다시 학습하면 학습 집합에서는 sub-pixel당 2.0비트 아래까지 내려가지만, 최종 테스트 값은 6.0비트를 넘는다. 학습 도중 어느 시점에도 테스트 값이 3.0비트 아래로 내려가지 않았다. 따라서 학습을 어느 시점에서 멈추더라도 테스트 값은 dropout을 쓴 모델의 2.92에 미치지 못한다. 과적합된 모델이 만든 이미지의 지각 품질도 좋지 않다(그림 8).

앞의 Small PixelCNN 결과와 함께 보면, 이 논문의 두 사례에서는 비트 값과 샘플 품질이 함께 움직이지 않았다. Small PixelCNN은 테스트 값이 3.03까지 내려갔지만 샘플에 전역 구조가 부족했고, 과적합 모델은 학습 집합에서 2.0비트 아래까지 내려갔지만 샘플의 지각 품질이 낮았다. 논문은 두 경우의 지각 품질을 샘플 이미지로만 비교하고 정량 지표는 쓰지 않는다.

![의도적으로 과적합시킨 PixelCNN의 샘플](/assets/img/posts/pixelcnn-improving-the-pixelcnn-with-discretized/figure8.jpg){: w="600" }
_그림 8. 의도적으로 과적합시킨 모델의 샘플. 논문 캡션에 따르면 학습 로그우도는 2.0 bits per dimension이며, 학습 집합의 비트 값이 낮아도 지각 품질은 좋지 않다._

## CIFAR-10 32×32 밖에서 검증되지 않은 가정과 순차 샘플링

보고된 실험은 모두 CIFAR-10(32×32)이다. 결론은 공개 코드를 다른 데이터셋에 쉽게 적용할 수 있다고 하지만, 다른 해상도나 데이터에서의 결과는 제시하지 않는다. 이산화 로지스틱 혼합을 도입한 동기 중 하나인 8비트보다 정밀한 데이터도 실험으로 확인한 조건은 아니다.

다섯 가지 수정 가운데 3.4절의 ablation 대상이 아닌 두 가지는 실험으로 분리해 확인되지 않은 설계 가정으로 남는다.

- 픽셀 단위 조건화가 sub-pixel 조건화를 대신해도 된다는 점. 그 근거인 "채널 간 의존성은 비교적 단순하다"는 판단도 저자들 스스로 가능성으로 표현한다.
- 다운샘플링과 확장 합성곱의 성능이 같다는 점.

비용 근거도 정성적이다. softmax 모델의 epoch당 시간이 더 길다는 것, 다운샘플링이 확장 합성곱보다 계산이 적다는 것 외에 학습 시간, GPU 자원, 파라미터 수는 제시되지 않는다.

생성 비용은 인수분해의 구조에서 따라 나온다. 관측된 이미지의 우도는 모든 조건부를 병렬로 평가할 수 있다. 하지만 $p(x)=\prod_i p(x_i\mid x_{<i})$를 따라 샘플을 만들려면, 앞선 픽셀이 정해진 뒤에야 다음 픽셀의 분포를 계산할 수 있다. PixelCNN++에서는 픽셀 안에서도 혼합 성분, red, green, blue 순서로 값을 뽑는다. 이 단계는 이전 픽셀만 보고 네트워크가 출력한 계수에 채널 간 선형 보정을 적용하는 계산이다. 따라서 합성곱 신경망 평가를 순차적으로 반복해야 하는 단위는 sub-pixel이 아니라 픽셀이다. 샘플링에 걸리는 시간은 보고되지 않는다.
