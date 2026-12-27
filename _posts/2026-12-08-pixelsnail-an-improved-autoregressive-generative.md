---
title: "PixelSNAIL: An Improved Autoregressive Generative Model"
seo_title: "PixelSNAIL 논문 리뷰: 셀프 어텐션을 더한 자기회귀 이미지 모델"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/pixelsnail-an-improved-autoregressive-generative/
categories:
  - AI
  - Paper Review
tags: [paper-review, autoregressive-model, self-attention, density-estimation, pixelcnn]
description: "인과 합성곱과 셀프 어텐션을 교차 배치한 자기회귀 이미지 모델 PixelSNAIL을 정리한다. 마스크 어텐션 식과 블록 구성, 기울기 수용 영역 진단, CIFAR-10 2.85·ImageNet 32×32 3.80·64×64 3.52 bits/dim 비교의 조건을 다룬다."
related: [image-transformer, variational-lossy-autoencoder]
paper:
  authors: "Xi Chen, Nikhil Mishra, Mostafa Rohaninejad, Pieter Abbeel"
  venue: "ICML 2018"
  presentation: "Oral"
  institutions: ["Covariant", "UC Berkeley"]
  notable_authors: ["Pieter Abbeel", "Xi Chen"]
  code: "https://github.com/neocxi/pixelsnail-public"
---

PixelSNAIL은 화소를 하나씩 예측하는 자기회귀(autoregressive) 이미지 모델로, 인과 합성곱(causal convolution)과 셀프 어텐션(self-attention)을 교차 배치한다. 저자들은 자기회귀 모델의 병목을 조건부를 계산하는 네트워크가 장거리 의존성, 곧 멀리 떨어진 과거 원소의 정보를 얼마나 다룰 수 있느냐로 본다. 같은 병목을 겪는 메타 강화학습에서 SNAIL(Mishra et al., 2017)이 합성곱과 어텐션을 결합해 성능을 개선했고, 저자들은 이 결합을 PixelCNN 계열의 이미지 밀도 추정 모델에 옮겼다. 이 구조로 보고한 음의 로그우도는 CIFAR-10 2.85, ImageNet 32×32 3.80, ImageNet 64×64 3.52 bits/dim이다.

## RNN·인과 합성곱·셀프 어텐션이 과거 화소에 접근하는 방식

고차원 데이터 $\mathbf{x}=(x_1,\dots,x_n)$의 결합분포는 조건부의 곱으로 분해된다.

$$
p(\mathbf{x}) = p(x_1,\dots,x_n) = \prod_{i=1}^{n} p(x_i \mid x_1,\dots,x_{i-1})
$$

신경망은 각 조건부 $p(x_i\mid x_{1:i-1})$를 표현한다. 클래스 레이블 같은 전역 정보 $h$가 있으면 조건부를 $p(x_i\mid x_{1:i-1},h)$로 바꾼다. 로그를 취하면 $\log p(\mathbf{x})=\sum_{i=1}^{n}\log p(x_i\mid x_{1:i-1})$이다. 따라서 각 조건부를 정확히 평가할 수 있으면 전체 우도도 정확히 계산된다. 원문은 GAN과 비교할 때 이 점을 장점으로 든다. 우도 계산이 다루기 쉽고(tractable) 학습도 쉽다는 것이다.

설계의 핵심은 조건부를 계산하는 네트워크가 시퀀스 앞부분을 얼마나 쉽게 참조하느냐다. 원문은 세 후보를 이렇게 비교한다.

| 구조 | 과거 원소에 접근하는 방식 | 원문이 지적한 약점 |
|---|---|---|
| RNN (GRU, LSTM) | 은닉 상태에 정보를 담아 한 스텝씩 전달 | 시간 방향의 선형 의존 경로가 장거리 관계 모델링을 크게 제약 |
| 인과 합성곱 | 마스크나 시프트로 이전 원소만 보는 합성곱. 앞부분에 높은 대역폭(high-bandwidth)으로 접근 | 수용 영역(receptive field)이 유한하고, 먼 원소일수록 영향이 눈에 띄게 감쇠 |
| 셀프 어텐션 | 시퀀스를 내용으로 조회하는 순서 없는 key-value 저장소로 다룸. 수용 영역 제한이 없고 먼 정보도 감쇠 없이 접근 | 한 번에 소량의 정보만 집어오는(pinpoint) 접근이고, 위치 정보를 넣는 별도 장치가 필요 |

논문의 출발점은 둘째와 셋째 행의 장단점이 서로 보완적이라는 관찰이다. 합성곱은 유한한 문맥에서 많은 정보를 가져오고, 어텐션은 문맥 크기 제한 없이 필요한 위치를 조회한다. 저자들의 설명에 따르면 두 연산을 교차시킬 때 합성곱은 정보를 모아 문맥을 만들고, 어텐션은 그 문맥에서 조회한다. 근거로는 SNAIL을 든다. 메타 학습에서는 에이전트가 과거 경험에 맞춰 행동을 바꿔야 해서 장기 의존성이 중요하고, SNAIL은 이런 과제들에서 같은 결합으로 성능을 개선했다. PixelSNAIL은 이 결합을 당시 최고 성능 계열인 PixelCNN(van den Oord et al., 2016b; Salimans et al., 2017) 위에 얹는다.

## 마스크·시프트 합성곱의 사각지대와 래스터 순서의 문맥 낭비

이미지는 Height × Width × 3(RGB) 확률변수다. 위의 분해를 쓰려면 순서를 먼저 정해야 한다. 기존 연구 대부분은 래스터 스캔(raster scan) 순서를 쓴다. 한 행 안에서는 왼쪽 화소가, 행 사이에서는 위 행이 먼저 온다.

![래스터 스캔 순서](/assets/img/posts/pixelsnail-an-improved-autoregressive-generative/figure1.png){: w="400" }
_그림 1. 래스터 스캔 순서(원문 Figure 1). 원문의 PixelSNAIL 밀도 추정 결과는 모두 이 순서에서 나왔다._

인과 합성곱 모델은 입력 이미지 전체를 합성곱 층에 통과시켜 Height × Width × Channels 텐서를 만든다. 위치 $(x,y)$에는 길이 Channels의 벡터가 있고, 이 벡터는 $i=x\cdot\text{Width}+y$번째 조건부 $p(x_i\mid x_{\le i-1})$의 충분통계량이다. 이 인덱스 식에서 $x$는 행, $y$는 열 좌표이며 이미지 $\mathbf{x}$와는 다른 기호다. 확률 모델이 유효하려면 $x_i$의 조건부는 $i$ 이전 화소에만 의존해야 한다. 이 제약을 강제하는 방식은 두 가지다.

- 마스크 합성곱(masked convolution): 일반 합성곱을 쓰되, 필터에서 현재 위치와 래스터 순서상 그 뒤 위치의 가중치를 0으로 둔다. 그 뒤 위치는 같은 행의 오른쪽과 아래 행들이다. van den Oord et al.(2016b)은 이 방식이 수용 영역 안에 사각지대(blind spot)를 만들어 표현력을 제한한다고 지적했다.
- 시프트 기반 합성곱(shift-based convolution): 각 층에 일반 합성곱을 적용한 뒤 특징 맵 전체를 밀어서 인과성을 유지한다. 사각지대 문제의 해법으로 도입됐다.

![마스크된 5×5 필터 예시](/assets/img/posts/pixelsnail-an-improved-autoregressive-generative/figure2.png){: w="450" }
_그림 2. 마스크된 5×5 필터(원문 Figure 2). 필터 중심이 현재 화소이며, 1인 칸의 가중치만 남고 현재 위치와 그 뒤 위치는 0이다._

인과 합성곱 구조에서는 이미지 한 장의 모든 조건부가 순전파 한 번에 병렬로 계산된다. 최적화된 합성곱 연산을 그대로 쓰므로 고차원 밀도 추정으로 확장하기 쉽다. 반면 합성곱은 정보를 국소적으로만 모으므로, 장거리 의존성을 잡으려면 합성곱을 반복해 수용 영역을 키워야 한다. 수용 영역을 더 빨리 키우려고 두 방법이 나왔다. 팽창 합성곱(dilated convolution, van den Oord et al., 2016a)과, 스트라이드 합성곱에 대응하는 업샘플링을 붙인 방식(Salimans et al., 2017)이다. 이 방법들은 밀도 추정 성능을 끌어올렸고, 저자들은 이를 장거리 의존성 모델링이 핵심이라는 근거로 읽는다. 그래도 팽창이나 스트라이드를 쓴 경우에도 각 합성곱이 제한된 문맥에서만 동작하므로, 먼 화소의 정보는 여러 중간 위치를 거쳐 전달(relay)되어야 한다.

순서 선택도 문제로 다뤄진다. 어떤 순서를 택해도 결합분포는 조건부의 곱으로 표현되므로 표현력은 같다. 그러나 순서에 따라 합성곱 네트워크가 표현하기 어려운 조건부가 생길 수 있다. 화소의 조건부는 주로 이웃 화소의 영향을 받는다(Salimans et al., 2017). 그런데 래스터 순서의 문맥 $x_1,\dots,x_{i-1}$에 들어오는 이웃은 왼쪽과 위쪽뿐이고, 문맥의 대부분은 먼 오른쪽 위 구석처럼 현재 화소와 상관이 낮을 수 있는 영역에 쓰인다. 저자들은 대안으로 지그재그(zigzag) 순서를 제시하면서, 이 순서를 마스크·시프트 합성곱과 결합하면 사각지대가 생긴다고 덧붙인다. 저자들은 이 두 문제를 동기로 PixelSNAIL 모델군을 제안한다. 지금까지의 인과 합성곱 구조를 훨씬 넓고 유연한 수용 영역으로 일반화한 모델군이다.

![지그재그 순서](/assets/img/posts/pixelsnail-an-improved-autoregressive-generative/figure3.png){: w="350" }
_그림 3. 지그재그 순서(원문 Figure 3). 좌상단에서 시작해 반대각선을 따라 진행 방향을 번갈아 바꾸며 우하단까지 화소를 방문한다._

## j<i 마스크 하나로 순서를 강제하는 어텐션 블록

어텐션 블록은 각 공간 위치의 특징 벡터마다 key-value 조회를 한 번 수행하고, 모든 위치의 조회를 GPU에서 병렬로 처리한다. 타입이 $H\times W\times C_1 \to H\times W\times C_2$인 블록은 특징 벡터에 작용하는 함수 세 개를 정의한다.

| 함수 | 정의역 → 공역 | 식에서의 역할 |
|---|---|---|
| $f_{\text{key}}$ | $C_1 \to \text{Dim}_{\text{key}}$ | 문맥 위치 $j$의 특징을 쿼리와 내적할 공간으로 사상 |
| $f_{\text{query}}$ | $C_1 \to \text{Dim}_{\text{key}}$ | 현재 위치 $i$의 특징을 같은 공간으로 사상 |
| $f_{\text{value}}$ | $C_1 \to C_2$ | 가중합으로 실제 전달되는 값 |

2D 특징 맵 $y$의 벡터를 자기회귀 순서대로 $y_1,\dots,y_N$이라 하자. $H\times W$ 특징 맵이면 $N=HW$다. 출력 $z=\text{attention}(y)$는 다음과 같이 정의된다.

$$
z_i = \sum_{j<i} p_{ij}\, f_{\text{value}}(y_j)
$$

$$
p_i = \text{softmax}\big([\,f_{\text{key}}(y_1)^T f_{\text{query}}(y_i),\ \cdots,\ f_{\text{key}}(y_{i-1})^T f_{\text{query}}(y_i)\,]\big)
$$

$i\ge 2$이면 $p_i$는 점수 $i-1$개에 대한 softmax이므로 $p_{ij}>0$이고 $\sum_{j<i}p_{ij}=1$이다. 즉 $z_i$는 이전 위치 값들의 볼록 결합이며, 합의 범위가 문맥 전체 $j<i$에 걸쳐 있어 합성곱처럼 중간 위치를 거치지 않고 문맥의 어느 위치든 한 층에서 참조할 수 있다. 저자들도 사용 가능한 문맥 전체에 걸친 합 $\sum_{j<i}$를 근거로, 먼 화소에 쉽게 접근할 수 있으니 장거리 통계의 모델링이 개선된다고 설명한다. 한편 점수 $f_{\text{key}}(y_j)^T f_{\text{query}}(y_i)$에는 $i$와 $j$의 거리를 나타내는 항이 없다. 이 성질은 Introduction에서 셀프 어텐션의 약점으로 꼽은 위치 정보 문제와 맞닿아 있다. 첫 위치 $i=1$은 아래 구현 주의점에서 따로 다룬다.

순서는 합의 범위 $j<i$에만 들어간다. 그래서 저자들은 구현에서 더하지 말아야 할 항을 마스크로 지우기만 하면 연산이 인과적이 된다고 쓰고, 이 마스킹 방식이 유연해서 앞에서 본 지그재그 순서도 허용한다고 덧붙인다.

같은 정의를 위치 쌍 전체에 대해 풀어쓰면 다음과 같다. 점수를 $S_{ij}=f_{\text{key}}(y_j)^T f_{\text{query}}(y_i)$로 두면 $S$는 $N\times N$ 행렬이고, 가중치는 엄격한 하삼각 영역에서만 정의된다.

$$
p_{ij} = \frac{\exp(S_{ij})}{\sum_{l<i}\exp(S_{il})}\quad (j<i), \qquad p_{ij}=0 \quad (j\ge i)
$$

원문 Figure 4(b)는 이 블록을 1×1 합성곱 세 개로 구현한다. 쿼리와 키에는 각각 $K$개 필터, 값에는 $V$개 필터를 쓰고 출력 shape은 [B, H, W, V]다. 1×1 합성곱은 각 위치의 채널 벡터에 같은 선형 사상을 적용하므로 $f$들의 위치별 정의와 맞는다. 원문에서 $K$는 두 가지 뜻으로 쓰인다. Figure 4(b)에서는 키 크기이고, Figure 5에서는 혼합 성분 수다. 혼동을 피하려고 이 글은 키 크기를 $d_k$(=16), 값 크기를 $d_v$(=128)로 표기한다. 아래 코드는 두 식을 래스터 순서로 그대로 계산하는 참고 구현이며, 인덱스는 0부터 센다.

```python
import numpy as np

def causal_attention(y, w_q, w_k, w_v):
    """z_i = sum_{j<i} p_ij f_value(y_j) 를 래스터 순서로 계산한다.
    y: [B, H, W, D], w_q, w_k: [D, d_k], w_v: [D, d_v]
    """
    B, H, W, D = y.shape
    N = H * W
    y = y.reshape(B, N, D)                     # 행 r, 열 c -> 위치 r*W + c
    query = y @ w_q                            # [B, N, d_k]  1x1 conv = 위치별 선형 사상 (편향 생략)
    key = y @ w_k                              # [B, N, d_k]
    value = y @ w_v                            # [B, N, d_v]
    s = query @ key.transpose(0, 2, 1)         # [B, N, N], s[b, i, j] = f_key(y_j)^T f_query(y_i)
    allowed = np.tril(np.ones((N, N), dtype=bool), k=-1)   # j < i 만 True, 대각선 제외
    s = np.where(allowed, s, -np.inf)
    row_max = s.max(axis=-1, keepdims=True)    # [B, N, 1]; 첫 행은 -inf
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)
    e = np.exp(s - row_max)                    # 마스크된 칸은 exp(-inf) = 0
    denom = e.sum(axis=-1, keepdims=True)      # 첫 행은 0
    p = np.divide(e, denom, out=np.zeros_like(e), where=denom > 0)
    z = p @ value                              # [B, N, d_v]; 첫 행은 0 벡터
    return z.reshape(B, H, W, -1)
```

이 식을 구현할 때 틀리기 쉬운 지점이 세 곳 있다. 모두 위 정의에서 바로 따라 나온다.

첫째, 첫 위치에서는 $j<i$인 항이 없다. 이때 softmax의 인자는 빈 벡터이고, 식은 $z_1$의 값을 정하지 않는다. 위 코드는 이 행을 0 벡터로 두었다. 이는 해설용 선택이며, 원문이 이 경우를 어떻게 처리했는지는 본문의 식에서 확인되지 않는다.

> 마스크된 칸을 $-\infty$ 대신 유한한 큰 음수 $-C$로 채우면 문제가 생긴다. 첫 행은 자기 자신을 포함해 모든 칸이 가려지므로 점수가 전부 $-C$가 되고, softmax가 모든 위치에 $1/N$을 주어 $z_1$이 현재와 미래 위치 값 전체의 평균이 된다. 인과성이 깨지는 것이다. 허용 칸이 하나라도 있는 행에서는 $C$가 충분히 크면 가려진 칸의 가중치가 사실상 0이 되므로, 이 문제는 완전히 가려진 행에서만 드러난다.
{: .prompt-warning }

둘째, $z_i$는 쿼리 $f_{\text{query}}(y_i)$를 통해 $y_i$에도 의존한다. 마스크는 키·값 쪽의 $j\ge i$만 막는다. 따라서 $z_i$가 $x_i$ 이후 화소에 의존하지 않으려면 블록 입력 $y_i$ 자체가 이미 $x_{<i}$에만 의존해야 한다. 어텐션 블록 하나만으로는 전체 모델의 인과성이 보장되지 않는다.

셋째, 어텐션 연산에서 순서를 바꾸려면 `allowed[i, j]`의 조건을 "새 순서에서 $j$의 순위가 $i$의 순위보다 앞선다"로 바꾸면 된다. 원문은 지그재그 실험에서 코드 두 줄만 바꿨다고 밝히지만, 그 두 줄이 어디인지는 원문에서 확인되지 않는다. 저자들이 지그재그 순서와 결합하면 사각지대가 생긴다고 지적한 합성곱 부분을 어떻게 다뤘는지도 마찬가지다.

## 게이트 잔차 블록과 어텐션 블록을 12번 교차시킨 PixelSNAIL

모델은 두 가지 블록으로 구성된다. 잔차 블록(residual block)은 2D 합성곱 여러 개를 잔차 연결과 함께 적용하며, 이 합성곱들은 마스크되거나 시프트되어 현재 화소가 왼쪽과 위쪽 화소에만 접근한다. 활성화는 Gated PixelCNN·WaveNet과 비슷한 게이트 방식이다. Figure 4(a)의 반복 단위에서 입력은 잔차 덧셈으로 곧장 가는 스킵 경로와 주 경로로 나뉜다. 주 경로는 ELU, D개 필터의 2×2 인과 합성곱, ELU를 차례로 거친 뒤 2×2 인과 합성곱 두 개로 갈라진다. 한쪽 출력에 sigmoid를 씌워 다른 쪽 출력에 원소별로 곱하고(게이트), 그 결과를 스킵 경로와 더한다. 따라서 반복 단위 하나에는 2×2 인과 합성곱 세 개, ELU 두 개, sigmoid 게이트 하나가 들어 있다. 이 단위가 R번 반복되고, 입력과 출력 shape은 모두 [B, H, W, D]다.

어텐션 블록은 key-value 조회를 한 번 수행한다. 입력을 더 낮은 차원으로 투영해 키와 값을 만든 뒤 softmax 어텐션을 적용하며, 현재 화소가 이전에 생성된 화소에만 주의하도록 마스크한다.

![PixelSNAIL의 잔차 블록과 어텐션 블록](/assets/img/posts/pixelsnail-an-improved-autoregressive-generative/figure4.png){: w="700" }
_그림 4. (a) 게이트 잔차 블록과 (b) 어텐션 블록(원문 Figure 4). (b)의 세 1×1 합성곱이 앞 절의 $f_{\text{query}}$, $f_{\text{key}}$, $f_{\text{value}}$에 해당한다._

전체 구조(Figure 5)는 입력 [B, H, W, 3]에 2×2 인과 합성곱(256 필터)을 먼저 적용한 뒤, 잔차 블록과 어텐션 블록을 묶은 블록을 M번 반복한다. 도식에서 반복 블록 하나의 연결은 다음과 같다. 잔차 블록의 출력은 두 경로로 나뉜다. 한 경로는 ELU, 1×1 합성곱(256 필터), ELU를 거친다. 다른 경로는 채널 방향 concat을 거쳐 어텐션 블록으로 들어가고, 그 출력이 다시 ELU, 1×1 합성곱(256 필터), ELU를 거친다. 두 경로는 덧셈으로 합쳐지고, 한 번 더 ELU, 1×1 합성곱(256 필터), ELU를 지나 블록 출력이 된다. concat에는 모델 입력 [B, H, W, 3]에서 곡선 화살표로 그려진 경로가 함께 들어간다. 앞 절에서 본 것처럼 어텐션 블록의 입력은 $x_{<i}$에만 의존해야 하는데, 이 경로에서 그 조건을 어떻게 맞추는지는 도식과 본문에 나타나 있지 않다.

마지막에는 1×1 합성곱이 위치마다 $10\cdot K$개 채널을 내보낸다. 출력 shape은 [B, H, W, 10·K]이고, $K$는 혼합 성분 수다. 출력 분포는 Salimans et al.(2017)의 이산화 로지스틱 혼합(discretized mixture of logistics)이며, RGB 부화소 값 예측에도 같은 논문의 선형 자기회귀 파라미터화를 그대로 쓴다.

![PixelSNAIL 전체 구조](/assets/img/posts/pixelsnail-an-improved-autoregressive-generative/figure5.png){: w="800" }
_그림 5. 전체 구조(원문 Figure 5). 그림 4의 두 블록을 교차시킨 단위를 M번 반복하고, 위치마다 혼합 로지스틱 분포의 파라미터를 출력한다._

원문이 밝힌 설정은 아래와 같다. 원문은 ImageNet 설정을 해상도별로 나누지 않고 "ImageNet" 하나로 묶어 기술한다.

| 설정 | CIFAR-10 | ImageNet |
|---|---|---|
| 반복 블록 수 M | 12 | 12 |
| 잔차 블록 | 256 필터, 반복 4회 | 256 필터, 반복 4회 |
| 어텐션 블록 | 키 16, 값 128 | 키 16, 값 128 |
| 드롭아웃 | 모든 잔차 블록의 첫 합성곱 뒤에 0.5 | 사용하지 않음 |
| Polyak averaging의 지수이동평균 가중치 | 0.9995 | 0.9997 |
| 혼합 로지스틱 성분 수 K | 10 | 32 |

잔차 블록의 4는 Figure 4 캡션의 "4 repeats"에서 왔다. 원문 본문은 이 설정을 "블록당 합성곱 4개(4 convolutions per block)"로 적는데, 도식의 반복 단위 하나에는 2×2 인과 합성곱이 세 개 있다. 본문의 "합성곱 4개"가 반복 단위 4개를 가리키는지는 원문만으로 확정되지 않는다.

드롭아웃은 CIFAR-10의 과적합을 막으려고 넣었고, ImageNet에서는 데이터셋이 훨씬 커서 쓰지 않았다고 원문은 밝힌다. 두 데이터셋 모두 Salimans et al.(2017)을 따라 학습 파라미터에 Polyak averaging을 적용했다. 나쁜 초기화 문제를 줄이려고 모든 실험에서 weight normalization(Salimans & Kingma, 2016)을 데이터 의존 초기화와 함께 썼다. 어텐션 블록의 키(16)와 값(128)은 잔차 블록의 256 채널보다 작으며, 원문이 말하는 "더 낮은 차원으로의 투영"은 이 크기 차이를 가리킨다. 원문은 구현 코드를 [neocxi/pixelsnail-public](https://github.com/neocxi/pixelsnail-public)에 공개한다고 밝힌다.

## 무작위 초기화 모델에서 (15,15) 화소의 기울기가 닿는 범위

저자들의 가설은 어텐션 블록이 인과 합성곱보다 넓은 문맥의 정보에 쉽게 접근하게 한다는 것이다. 이를 간단한 진단 실험으로 살핀다. 원문이 이미지 중앙이라고 부르는 위치의 조건부 $p(x_{(15,15)}\mid\cdots)$를 고르고, 무작위 초기화된 모델에서 그 로그 확률의 입력 이미지에 대한 기울기를 계산한다.

$$
\nabla_{\mathbf{x}} \log p(x_{(15,15)} \mid \cdots)
$$

이 값은 조건부와 문맥 화소 사이의 1차 의존성을 보여준다. 조건부에 영향을 주는 화소에서는 기울기가 0이 아니어야 한다. 그림에서 노란 점은 검사 대상 화소이고, 짙은 보라 점은 기울기 크기가 0.001보다 큰 위치다.

| 모델 | 구성 | 원문의 관찰 |
|---|---|---|
| Gated PixelCNN (시프트 기반) | gated resnet 블록 7개, 파라미터 6M | 수용 영역이 제한되고, 이론적 수용 영역 안에도 구멍(holes)이 있음 |
| PixelCNN++ | 같은 수의 resnet 블록 | 스트라이드 합성곱이 수용 영역을 넓히지만 여전히 구멍이 있음 |
| PixelSNAIL | 블록 7개 (시프트 합성곱 4, 어텐션 3) | 같은 층 수에서 유효 수용 영역이 훨씬 크고 구멍이 적음 |

![Gated PixelCNN의 기울기 수용 영역](/assets/img/posts/pixelsnail-an-improved-autoregressive-generative/figure6.png){: w="300" }
_그림 6. Gated PixelCNN(원문 Figure 6). 노란 점의 조건부에 대해 기울기 크기가 0.001을 넘는 위치가 짙은 보라로 표시된다._

![PixelCNN++의 기울기 수용 영역](/assets/img/posts/pixelsnail-an-improved-autoregressive-generative/figure7.png){: w="300" }
_그림 7. PixelCNN++(원문 Figure 7). 스트라이드 합성곱으로 범위는 넓어졌지만 이론적 한계 안에 구멍이 남는다._

![PixelSNAIL의 기울기 수용 영역](/assets/img/posts/pixelsnail-an-improved-autoregressive-generative/figure8.png){: w="300" }
_그림 8. PixelSNAIL(원문 Figure 8). 오른쪽 끝 열의 위쪽 일부를 빼면 검사 화소 위의 행 전체와 같은 행의 왼쪽까지 기울기가 닿는다._

앞 절의 식으로 이 관찰을 해석할 수 있다. 점수가 유한하면 softmax 가중치 $p_{ij}$는 모든 $j<i$에서 양수이므로, 어텐션 층에서는 문맥의 모든 위치에서 $z_i$로 가는 1차 경로가 생긴다. 합성곱 스택에서는 먼 위치의 영향이 중간 위치들을 거쳐야 한다. 원문은 그림 6과 7의 구멍을 그 전달 과정이 어렵다는 증거로 해석한다.

저자들은 이 실험의 한계를 직접 밝힌다. 기울기 신호가 있다고 해서 수렴한 PixelSNAIL이 문맥 전체를 실제로 쓴다는 뜻은 아니며, 경사하강이 원리상 장거리 의존성을 학습하도록 이끌 수 있다는 정도를 보여줄 뿐이다. 또한 이 테스트는 결정적(conclusive)이지 않다. 다른 모델에는 기울기 크기로 드러나지 않는 고차 의존성이 있을 수 있고, 학습 중에 유효 수용 영역이 바뀔 수도 있다. 그럼에도 저자들은 이 실험이 구조별 귀납 편향(inductive bias)을 보여준다고 본다.

같은 진단을 지그재그 순서의 PixelSNAIL에도 적용했다. 원문에 따르면 이 변경에는 코드 두 줄만 필요했고, 문맥 모양이 래스터 순서와 크게 다른데도 기울기는 이론적 수용 영역 한계에 가까운 범위까지 닿았다.

![지그재그 순서 PixelSNAIL의 기울기 수용 영역](/assets/img/posts/pixelsnail-an-improved-autoregressive-generative/figure9.png){: w="300" }
_그림 9. 지그재그 순서를 쓴 PixelSNAIL(원문 Figure 9). 기울기가 닿는 영역이 검사 화소를 지나는 반대각선의 왼쪽 위 전체로 퍼져 있다._

## CIFAR-10 2.85, ImageNet 32×32 3.80, 64×64 3.52 bits/dim의 비교 조건

원문 Table 1은 차원당 비트(bits per dim) 단위의 평균 음의 로그우도이며, 값이 낮을수록 좋다. 비교 대상에는 자기회귀 모델 외에 Conv DRAW, Real NVP, IAF를 쓴 VAE도 포함되어 있다. 원문이 강조하는 비교 축은 세 가지다. LSTM 기반 PixelRNN, 인과 합성곱만 쓰는 PixelCNN·PixelCNN++, 어텐션만 쓰는 [Image Transformer](/posts/image-transformer/)(Anonymous, 2018)다. PixelSNAIL의 결과는 기존 연구와의 일관성을 위해 모두 래스터 순서로 얻었다.

| 방법 | CIFAR-10 | ImageNet 32×32 | ImageNet 64×64 |
|---|---|---|---|
| Conv DRAW (Gregor et al., 2016) | 3.5 | 4.40 | 4.10 |
| Real NVP (Dinh et al., 2016) | 3.49 | 4.28 | 3.98 |
| VAE with IAF (Kingma et al., 2016) | 3.11 | – | – |
| PixelRNN (Oord et al., 2016b) | 3.00 | 3.86 | 3.63 |
| Gated PixelCNN (van den Oord et al., 2016b) | 3.03 | 3.83 | 3.57 |
| Image Transformer (Anonymous, 2018) | 2.98 | 3.81 | – |
| PixelCNN++ (Salimans et al., 2017) | 2.92 | – | – |
| Block Sparse PixelCNN++ (OpenAI, 2017) | 2.90 | – | – |
| PixelSNAIL | **2.85** | **3.80** | **3.52** |

PixelSNAIL은 세 열 모두에서 표의 최저값이지만, 열마다 차이의 크기가 다르다. CIFAR-10에서 PixelSNAIL은 2.85로, PixelCNN++의 2.92보다 0.07 bits/dim 낮고 Block Sparse PixelCNN++의 2.90보다도 낮다. ImageNet 32×32에서는 Image Transformer가 3.81, PixelSNAIL이 3.80으로 차이가 0.01 bits/dim이다. ImageNet 64×64에서는 3.52로, Gated PixelCNN의 3.57보다 0.05 bits/dim 낮으며 Image Transformer의 64×64 칸은 비어 있다. Related Work에서 저자들은 PixelSNAIL이 Image Transformer를 크게(significantly) 앞선다고 쓴다. 표의 수치는 CIFAR-10에서 2.98 대 2.85, ImageNet 32×32에서 3.81 대 3.80이다.

저자들은 이 우위가 인과 합성곱과 어텐션이 모두 필수 요소임을 시사한다(suggests)고 해석한다. 그러나 Table 1은 구조와 학습 설정이 다른 모델끼리의 비교이고, 같은 PixelSNAIL에서 어텐션 블록만 뺀 통제 비교는 아니다. 따라서 이 결론은 표에서 직접 측정된 사실이 아니라 해석으로 읽어야 한다. 어텐션의 효과를 직접 겨냥한 근거는 학습 전 모델의 1차 기울기를 본 앞 절의 진단 실험이다.

ImageNet 결과에는 조건이 두 가지 붙는다. 첫째, 저자들은 제출 시점에도 ImageNet 32×32와 64×64 성능이 계속 개선되고 있었다고 밝힌다. 둘째, 계산 자원 제약으로 이 모델들을 4 GPU에서만 학습했지만, 32 GPU로 학습한 이전 최고 모델(van den Oord et al., 2016b)을 앞섰다고 적는다.

![CIFAR-10 모델 샘플](/assets/img/posts/pixelsnail-an-improved-autoregressive-generative/figure10.jpg){: w="500" }
_그림 10. CIFAR-10 모델에서 뽑은 샘플(원문 Figure 10)._

## 순차 샘플링과 N×N 어텐션 점수 행렬이 남기는 비용

학습과 평가에서는 모든 조건부를 순전파 한 번에 계산한다. 인과 합성곱이 병렬로 돌고, 어텐션도 마스크와 함께 모든 위치를 한꺼번에 처리하기 때문이다. 샘플링은 다르다. 분해식에서 $x_i$를 뽑으려면 $x_{<i}$가 먼저 정해져 있어야 하므로 위치를 하나씩 순서대로 생성해야 한다. 저자들은 결론에서 느린 샘플링을 자기회귀 생성모델의 두드러진 단점으로 꼽는다. PixelSNAIL의 샘플링 속도는 기존 자기회귀 모델과 비슷하며, 성능을 잃지 않으면서 샘플링을 빠르게 하는 설계는 열린 문제로 남는다고 쓴다. Related Work에서는 생성 시간을 줄이려고 자기회귀 순서에 병렬 생성을 섞은 Reed et al.(2017)을 언급한다.

어텐션의 비용 구조는 앞의 식에서 직접 나온다. Figure 4와 5의 shape 표기대로 블록들이 [B, H, W, ·]를 유지한다고 하면, 어텐션 블록은 이미지 한 장마다 $N=HW$개 위치에 대해 $N\times N$ 점수 행렬을 만든다. 32×32 입력이면 $N=1024$, 64×64 입력이면 $N=4096$이다. 고정 크기 커널을 쓰는 합성곱의 비용은 위치 수 $N$에 비례하지만, 점수 행렬의 원소 수는 $N^2$에 비례한다. 따라서 해상도를 올리면 어텐션 블록의 메모리와 연산량이 합성곱 층보다 빠르게 늘어난다.

적용 범위에 대해 저자들은 두 가지 전망을 내놓는다. 첫째, 이 구조 개선이 행렬식을 다루기 쉬운 가역 변환을 쓰는 모델(flow)에도 똑같이 적용될 수 있다고 보고, 이를 향후 연구 주제로 꼽는다. 둘째, CNN 기반 GAN은 국소 질감은 사실적이지만 전역 일관성이 부족한데, PixelSNAIL 방식의 구조가 이를 개선할 가능성이 있다고 쓴다. 두 전망 모두 이 논문의 실험으로 검증되지 않았다. 실험은 자기회귀 이미지 모델에 한정되고, 지그재그 순서도 수용 영역 진단에만 쓰였을 뿐 Table 1의 우도 비교에는 포함되지 않았다.
