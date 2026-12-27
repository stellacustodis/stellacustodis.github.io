---
title: "TokenLearner: Adaptive Space-Time Tokenization for Videos"
seo_title: "TokenLearner 논문 리뷰: 토큰 8개로 줄이는 비디오 Transformer"
date: 2026-12-05 10:00:00 +0900
permalink: /posts/tokenlearner-adaptive-space-time-tokenization-fo/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-transformer, tokenization, efficient-attention, action-recognition]
description: "프레임마다 시그모이드 공간 맵으로 8~16개 토큰을 학습해 비디오 Transformer의 계산량을 줄이는 TokenLearner와, 처리된 토큰을 원래 격자로 되돌리는 TokenFuser를 식과 Kinetics·Charades·AViD 실험으로 정리한다."
related: [token-merging-your-vit-but-faster, dynamicvit-efficient-vision-transformers-with-dy, evit-expediting-vision-transformers-via-token-re]
paper:
  authors: "Michael S. Ryoo, AJ Piergiovanni, Anurag Arnab, Mostafa Dehghani, Anelia Angelova"
  venue: "NeurIPS 2021"
  presentation: "Poster"
  institutions: ["Google Research", "Stony Brook University"]
  code: "https://github.com/google-research/scenic/tree/main/scenic/projects/token_learner"
---

TokenLearner는 비디오 Transformer의 중간 표현에서, 정규 격자로 나뉜 토큰 대신 입력에 따라 달라지는 소수의 토큰을 학습해 뒤 층에 넘기는 모듈이다. 프레임마다 공간 가중치 맵 S장을 계산하고, 각 프레임을 S개의 토큰 벡터로 요약한다. ViViT 실험을 예로 들면, 앞쪽 층은 16×16×2 정규 격자로 자른 토큰을 그대로 처리하고, 중간에 넣은 TokenLearner가 프레임당 수백 개였던 토큰을 8~16개로 줄여 뒤따르는 셀프 어텐션(self-attention) 층의 계산량을 낮춘다. 필요하면 TokenFuser가 처리된 토큰을 원래 공간 해상도로 되돌린다. 논문은 이 모듈을 ViViT와 X(2+1)D 기반 Bottleneck Transformer에 넣어 Kinetics-400·600, Charades, AViD에서 평가한다. Kinetics와 AViD 결과표는 정확도와 GFLOPS를 함께 보고하고, Charades 비교표는 mAP만 보고한다. X(2+1)D 백본에서는 이와 별도로 모듈 단위 GFLOPs와 파라미터 수를 비교한다.

## 정규 격자 튜블릿이 만드는 프레임당 수백 개의 토큰

ViT는 이미지를 16×16 같은 공간 패치로 잘라 토큰열로 다룬다. ViViT와 TimeSformer는 이 방식을 비디오로 옮겨, 정규 격자 위에서 2D 공간 패치나 3D 시공간 큐브(튜블릿, tubelet)를 잘라 토큰으로 쓴다. 이 분할은 입력 내용과 무관하게 고정되어 있고, 토큰 수는 프레임 수에 비례해 늘어난다. 논문은 비디오 토큰 수의 예로 14×14×64를 든다. 또 3D 격자 분할을 쓰는 96프레임 모델이 대략 25k개의 토큰을 다룬다고 적는다. 셀프 어텐션의 계산량은 토큰 수의 제곱에 비례하므로, 긴 비디오일수록 토큰 수가 비용을 정한다.

관련 연구 절은 영역 제안 네트워크(region proposal network)가 검출한 사람·물체 후보를 토큰으로 쓰는 Video Action Transformer Network[16]도 언급한다. TokenLearner는 검출기를 따로 두지 않고, 네트워크 중간 특징맵에서 어느 위치를 모아 토큰을 만들지를 인식 과제와 함께 학습한다. 논문은 프레임당 200~500개 토큰을 유지하는 대신 8~16개 토큰만 중간 표현으로 써도 전체 FLOPS를 절반으로 줄이면서 분류 정확도를 유지하거나 오히려 높일 수 있다고 주장한다.

## 식 (1): 시그모이드 공간 맵 S장으로 프레임을 S개 벡터로 요약하는 TokenLearner

입력 텐서는 $X \in \mathbb{R}^{T\times H\times W\times C}$이다. T는 프레임 수, $H\times W$는 공간 크기, C는 채널 수다. 프레임 t의 시간 슬라이스를 $X_t \in \mathbb{R}^{H\times W\times C}$로 쓰며, 이미지는 $T=1$인 경우다. X는 원본 픽셀이 아니라 네트워크 중간 표현이어도 된다. TokenLearner는 각 프레임에서 S개 토큰 $Z_t = [z_i]_{i=1}^{S} \in \mathbb{R}^{S\times C}$를 만든다. S는 $H\times W$보다 작게 잡는다(예: $S=8$, $H\times W = 14\times 14$). 토큰 하나를 만드는 함수 $z_i = A_i(X_t)$는 $\mathbb{R}^{H\times W\times C} \to \mathbb{R}^{C}$ 사상이다.

$$
z_i = A_i(X_t) = \rho(X_t \odot A_{iw}) = \rho\big(X_t \odot \gamma(\alpha_i(X_t))\big) \tag{1}
$$

| 기호 | 정의 | 식 (1)에서의 역할 |
|---|---|---|
| $\alpha_i(X_t)$ | $H\times W\times 1$ 공간 가중치 맵 | 토큰 $i$가 어느 위치를 얼마나 모을지 정한다 |
| $\gamma(\cdot)$ | 브로드캐스팅 함수 | 맵을 채널 방향으로 넓혀 $A_{iw}\in\mathbb{R}^{H\times W\times C}$를 만든다 |
| $\odot$ | Hadamard 곱 | 위치별로 특징에 가중치를 곱한다 |
| $\rho(\cdot)$ | 공간 전역 평균 풀링 | $H\times W$ 축을 없애 $\mathbb{R}^{C}$ 벡터를 남긴다 |

S개의 $\alpha_i$는 따로 구현하지 않는다. 출력 채널이 S인 합성곱 층을 하나 또는 여러 개 쌓고 시그모이드를 붙인 뒤, 출력 $H\times W\times S$의 i번째 채널을 $\alpha_i$의 맵으로 쓴다. 맵은 $X_t$ 자신으로부터 계산되어 다시 $X_t$에 곱해지며, 논문은 이 전체 과정을 원소별 공간 셀프 어텐션(element-wise spatial self-attention)의 한 형태로 본다. 비디오에서는 프레임별 $Z_t$를 모아 $Z \in \mathbb{R}^{ST\times C}$를 만든다.

같은 정의를 계산 순서로 풀어쓰면 연산의 성격이 드러난다. 공간 위치를 $p=1,\dots,HW$로 펼친다. 위치 p의 특징을 $x_{t,p}\in\mathbb{R}^C$, 맵 $\alpha_i(X_t)$의 위치 p 값을 $a_{i,p}$라 하면 다음과 같다.

$$
z_i = \frac{1}{HW}\sum_{p=1}^{HW} a_{i,p}\, x_{t,p},
\qquad
Z_t = \frac{1}{HW} A_t^{\top} \tilde{X}_t
$$

$A_t\in\mathbb{R}^{HW\times S}$는 $(A_t)_{p,i}=a_{i,p}$인 행렬이고, $\tilde{X}_t\in\mathbb{R}^{HW\times C}$는 $X_t$를 위치 축으로 펼친 행렬이다. 곱의 크기는 $(S\times HW)(HW\times C)=S\times C$로 $Z_t$와 맞는다. 이 형태에서 각 항의 역할을 읽을 수 있다.

- $\alpha_i$를 빼고 모든 $a_{i,p}$를 같은 상수 $c$로 두면 $z_i = \frac{c}{HW}\sum_{p} x_{t,p}$가 되어, S개 토큰이 모두 프레임 평균 벡터의 상수배로 같아진다. 토큰을 서로 다르게 만드는 것은 위치별 가중치뿐이다.
- $\gamma$는 한 위치의 모든 채널에 같은 가중치를 곱한다. 토큰이 고르는 대상은 위치이고, 채널은 고르지 않는다.
- $\rho$ 뒤에 남는 토큰 수는 S이며 $H\times W$와 무관하다. TokenLearner 뒤 층의 토큰 수는 입력 공간 해상도가 아니라 S가 정한다.
- 시그모이드 출력은 위치마다 독립적으로 $(0,1)$ 범위에 있다. 소프트맥스(softmax)와 달리 위치 전체의 합이 1이 되는 제약이 없다. 따라서 $z_i$의 크기는 맵이 활성화한 위치의 양에 따라 달라진다.
- 식 (1)에는 S개 맵이 서로 다른 영역을 보도록 강제하는 항이 없다. 맵이 서로 달라지는지는 출력 채널별 합성곱 가중치가 어떻게 학습되는지에 달려 있다.

![TokenLearner 모듈: 입력 텐서에서 S개의 공간 맵을 계산하고 각 맵으로 가중 풀링한 토큰을 만드는 과정](/assets/img/posts/tokenlearner-adaptive-space-time-tokenization-fo/figure1.png){: w="700" }
_그림 1. 한 프레임에 적용한 TokenLearner. 맵 $\alpha_i(x)$마다 Hadamard 곱과 공간 풀링을 거쳐 $1\times1\times C$ 토큰 하나가 나온다._

학습된 토큰 Z는 MHSA 같은 뒤 층으로 넘어간다. 뒤 층은 프레임당 S개 토큰만 처리한다. 논문은 TokenLearner를 네트워크 어느 위치에나 넣을 수 있다고 설명한다. 또 토큰 수 차이가 크기 때문에 TokenLearner 뒤 Transformer 층의 상대적 계산량은 거의 무시할 만해진다고 쓴다.

## TokenFuser: 토큰 축 선형층과 식 (2)로 토큰을 H×W 격자에 되돌려 쓰기

TokenLearner 뒤의 Transformer 층(예: MHSA)이 토큰을 처리하면 출력은 $Y\in\mathbb{R}^{ST\times C}$다. TokenFuser는 두 일을 한다. 토큰들 사이에 정보를 섞고, 표현을 원래 공간 해상도로 되돌린다. 원래 텐서 모양이 필요할 때 쓰며, 생략할 수 있다.

첫 단계는 채널이 아니라 토큰 축에 거는 선형층이다.

$$
Y \leftarrow (Y^{\top} M)^{\top}, \qquad M\in\mathbb{R}^{ST\times ST}
$$

$Y^\top M$의 크기는 $(C\times ST)(ST\times ST)=C\times ST$이고, 다시 전치하면 $ST\times C$로 돌아온다. 같은 M을 모든 채널에 독립적으로 적용하므로, 채널마다 모든 프레임의 토큰이 섞인다. 저자들은 토큰 방향 선형층이 유익하다는 동시대 연구 MLP-Mixer의 관찰과 이 설계가 연관된다고 본다. M의 크기는 $ST\times ST$로 정의되어 있다. 따라서 이 층의 파라미터는 프레임 수 T와 토큰 수 S에 묶이고, 원소 수는 $(ST)^2$로 늘어난다.

두 번째 단계는 프레임별로 $Y_t\in\mathbb{R}^{S\times C}$를 $H\times W\times C$로 되돌린다.

$$
X_t^{j+1} = B(Y_t, X_t^{j}) = B_w Y_t + X_t^{j} = \beta_i(X_t^{j})\, Y_t + X_t^{j} \tag{2}
$$

$X_t^{j}$는 앞선 TokenLearner 모듈에 들어갔던 잔차 입력이고, $X_t^{j+1}$은 출력이다. $B_w\in\mathbb{R}^{HW\times S}$는 함수 $\beta_i$로 계산하는 중간 가중치다. $\beta_i$는 선형층 하나에 시그모이드를 붙여 구현한다. 곱 $B_wY_t$의 크기는 $(HW\times S)(S\times C)=HW\times C$이고, 이를 $H\times W\times C$로 되돌려 잔차에 더한다.

위치 p의 출력은 S개 토큰을 $B_w$의 p번째 행으로 가중합한 벡터에 원래 특징 $x_{t,p}$를 더한 값이다. 가중치 $B_w$는 Transformer 출력 Y가 아니라 토큰화 이전 특징 $X_t^j$에서 계산되므로, 처리된 토큰을 각 위치에 얼마나 되돌려 쓸지는 $X_t^j$가 정한다. 논문 본문은 $\beta_i$를 선형층과 시그모이드로 구현한다는 점과 출력 크기만 밝히고, 이 선형층이 위치마다 따로 작용하는지 공간 축 전체에 걸리는지는 적지 않는다. 잔차 항을 빼면 $B_wY_t$는 계수(rank)가 S 이하인 $HW\times C$ 행렬이어서, 모든 위치가 S개 벡터의 선형결합으로만 표현된다. $X_t^j$를 더하면 이 제약과 별개로 위치별 원래 정보가 출력에 남는다. 식 (1)과 나란히 놓으면 TokenLearner는 $A_t^\top$($S\times HW$)로 위치에서 토큰을 읽고, TokenFuser는 $B_w$($HW\times S$)로 토큰을 위치에 다시 쓴다. 두 행렬 모두 시그모이드를 거친 가중치지만, 합성곱 기반의 $\alpha$와 선형층 기반의 $\beta$라는 서로 다른 함수가 계산한다.

![TokenFuser 모듈: Transformer 출력 토큰을 HW×S 가중치로 H×W×C 격자에 되돌리고 입력에 더하는 과정](/assets/img/posts/tokenlearner-adaptive-space-time-tokenization-fo/figure2.png){: w="700" }
_그림 2. 프레임마다 적용하는 TokenFuser. 그림에서는 토큰 축 선형층을 생략했다. $\beta(\cdot)$가 만든 $HW\times S$ 가중치로 $S\times C$ 토큰을 $H\times W\times C$로 되돌린 뒤 입력에 더한다._

세 구성 요소를 이어 붙이면 그림 3의 비디오 모듈이 된다. TokenLearner가 프레임당 S개, 모두 ST개의 토큰을 만든다. Transformer 층은 이 ST개 토큰의 시공간 관계를 함께 모델링한다. 마지막으로 TokenFuser가 텐서 모양을 되돌리는데, 이 단계는 선택 사항이다. 이 조합 자체를 모듈로 삼아 여러 번 쌓을 수 있다. TokenFuser가 $H\times W$ 격자를 복원하면 다음 모듈의 TokenLearner가 그 특징에서 토큰을 다시 뽑는다. 이 반복 구조는 논문이 2장 서두에서 든 세 번째 성질, 즉 뒤 층마다 서로 다른 시공간 토큰화에 의존하도록 학습할 수 있다는 성질과 맞물린다.

![TokenLearner, Transformer, TokenFuser를 결합한 비디오 표현 학습 구조](/assets/img/posts/tokenlearner-adaptive-space-time-tokenization-fo/figure3.png){: w="800" }
_그림 3. 프레임 t=1…T마다 S개 토큰을 뽑아 ST개 토큰에 어텐션을 적용하고, TokenFuser로 프레임별 격자를 복원하는 전체 흐름._

식 (1)·(2)를 실행 순서대로 옮기면 다음과 같다.

```python
# 기호는 식 (1)·(2)를 따른다. alpha, beta, transformer, M은 학습되는 층·가중치다.
# X: 길이 T의 리스트, X[t]의 shape (H, W, C). 이미지는 T = 1.

def token_learner(X_t):                         # (H, W, C) -> (S, C)
    A_t = reshape(alpha(X_t), (H * W, S))       # 합성곱 층(들) + sigmoid, 출력 채널 S
    X_flat = reshape(X_t, (H * W, C))
    return A_t.T @ X_flat / (H * W)             # 식 (1): 위치 가중 후 공간 평균

def token_fuser(Y, X):                          # Y: (S*T, C)
    Y = (Y.T @ M).T                             # M: (S*T, S*T), 토큰 축 선형층
    out = []
    for t in range(T):
        Y_t = rows_of_frame(Y, t)               # Z를 쌓은 순서대로 프레임 t의 S개 행: (S, C)
        B_w = beta(X[t])                        # 선형층 + sigmoid: (H * W, S)
        out.append(reshape(B_w @ Y_t, (H, W, C)) + X[t])   # 식 (2)
    return out                                  # 길이 T, 각 (H, W, C)

def tokenlearner_block(X):
    Z = concat([token_learner(X[t]) for t in range(T)])    # (S*T, C)
    Y = transformer(Z)                                     # 예: MHSA, Vector Transformer
    return token_fuser(Y, X)                               # 생략하면 Y를 그대로 다음 층에 넘긴다
```

이 코드에서 어긋나기 쉬운 곳은 축과 입력이다.

- M은 $Y^\top$에 곱한다. 채널 축 선형층으로 바꾸면 채널끼리만 섞이고 토큰 사이의 혼합이 사라진다.
- $\beta$의 입력은 Transformer 출력 Y가 아니라 TokenLearner에 들어갔던 $X_t^j$다.
- $Y_t$는 Z를 쌓은 프레임 순서대로 골라야 한다. 그래야 식 (2)의 잔차 $X_t^j$와 프레임이 맞는다.
- TokenFuser를 생략하는 구성(그림 4의 (a))에서는 뒤 층들이 계속 ST개 토큰을 처리하며, 격자로 돌아오지 않는다.

## ViViT-L에서 TokenLearner를 끼운 위치와 Kinetics 결과

첫 실험의 백본은 ViViT다. ViViT는 ViT를 비디오로 확장한 모델로 시공간 튜블릿을 토큰으로 쓰며, 튜블릿 크기는 보통 16×16×2다. 기본 백본은 Transformer 24층의 ViViT-L/16이고, 처음 토큰 수가 더 많은 L/14와 L/10에도 TokenLearner를 적용한다. L/14와 L/10은 층을 늘려(예: 24층 대신 35층) 쓰는데, 논문은 늘어난 층이 TokenLearner 뒤에서 프레임당 8개나 16개 토큰만 처리하므로 추가 계산이 작다고 설명한다. 입력 해상도는 224×224다. 이를 16×16 공간 크기 튜블릿으로 나누면 시간 인덱스마다 14×14=196개 토큰이 된다. 그림 4도 TokenLearner 앞을 196\*T, 뒤를 8\*T 토큰으로 표기한다.

그림 4의 (a)는 네트워크 중간, 예를 들어 24층 가운데 12번째 층 뒤에 TokenLearner를 한 번 넣는 구성이다. (b)는 앞의 MHSA 12층을 유지하고, 나머지 12층을 TokenLearner-Transformer-TokenFuser 모듈 12회 반복으로 바꾼다. 공간 어텐션 함수 α는 3×3 합성곱 네 층이고 층 사이에 GELU를 둔다. 채널 수는 토큰 수 S와 같다. S는 8, 16, 32를 시험했고 8과 16을 기본값으로 쓴다.

![ViViT 구조에 TokenLearner만 넣은 구성과 TokenLearner·TokenFuser를 함께 넣은 구성](/assets/img/posts/tokenlearner-adaptive-space-time-tokenization-fo/figure4.png){: w="500" }
_그림 4. (a) 중간 층 뒤에 TokenLearner를 넣어 196\*T 토큰을 8\*T로 줄이는 구성과 (b) TokenLearner-Transformer-TokenFuser를 반복하며 모듈마다 196\*T 토큰으로 되돌리는 구성._

학습은 ViViT를 따라 JFT 사전학습에서 시작한다. 이미지 패치용 초기 합성곱 가중치는 ViViT의 3D 초기화 방식으로 16×16×2 비디오 패치용으로 바꾼다. Transformer와 TokenLearner 층의 가중치는 그대로 물려받는다. TokenLearner 가중치까지 물려받는다는 서술은, TokenLearner가 이미지 사전학습 단계의 모델에 이미 들어 있었다는 뜻으로 읽힌다. 데이터는 약 10초 길이 클립으로 이루어진 Kinetics-400(학습 샘플 약 240k)과 Kinetics-600(약 390k)이며, 검증 세트 정확도를 보고한다.

Table 1은 같은 설정과 사전학습 데이터를 쓴 ViViT와 ViViT + TokenLearner를 Kinetics-400에서 비교한다. 이름의 "16at12"는 12번째 Transformer 층 뒤에서 16개 토큰을 학습한다는 뜻이다.

| Method | Top-1 | Top-5 | # params | GFLOPS (뷰당) |
|---|---:|---:|---:|---:|
| ViViT-L/16 [2] | 82.8 | 95.5 | 308M | 1446 |
| ViViT-L/16 320 [2] | 83.5 | 95.5 | 308M | 3992 |
| ViViT-H/14 [2] | 84.8 | 95.8 | 654M | 3981 |
| ViViT-L/16 (our run) | 83.4 | 95.6 | 308M | 1446 |
| TokenLearner 16at12 + L/16 | 83.5 | 95.6 | 308M | 766 |
| TokenLearner 8at18 + L/16 | 84.5 | 96.1 | 383M | 1105 |
| TokenLearner 16at18 + L/14 | 84.7 | 96.1 | 447M | 1621 |
| TokenLearner 16at18 + L/10 | 85.4 | 96.3 | 450M | 4076 |

기준선으로는 ViViT 논문이 보고한 82.8보다, 저자들이 직접 학습한 ViViT-L/16(our run)의 83.4를 쓰는 편이 보수적이다. 16at12는 Top-1을 83.4에서 83.5로 유지하면서 뷰당 GFLOPS를 1446에서 766으로 줄인다. 논문 표현으로는 거의 절반이다. 8at18은 Top-1이 84.5로 더 높고, GFLOPS는 1105로 여전히 기준보다 낮다.

16at12와 8at18은 삽입 위치와 S가 함께 다르고, 파라미터도 308M과 383M으로 다르다. 캡션은 TokenLearner 모델 간 파라미터 차이를 TokenLearner 뒤에 쓴 층 수의 차이로 설명한다. 논문은 18번째 층 뒤에 넣은 구성의 결과를 토큰의 적응성 덕분으로 설명하지만, 이 두 행만으로는 위치, 토큰 수, 층 수 각각의 효과를 분리할 수 없다. 8at18의 GFLOPS가 더 큰 것은 196\*T 토큰을 처리하는 층이 TokenLearner 앞에 12개 대신 18개 있는 구조와 양립한다. 가장 높은 85.4는 L/10 백본에서 나왔다. 이 구성의 GFLOPS는 4076으로 ViViT-H/14의 3981보다 크고, 파라미터는 450M으로 ViViT-H/14의 654M보다 적다. TokenLearner로 아낀 계산을 더 잘게 나눈 튜블릿(L/10)과 추가 층에 다시 쓴 구성으로 볼 수 있다.

최고 기록과의 비교(Table 2, Kinetics-400)는 조건이 섞여 있다. 캡션에 따르면 TimeSformer와 Swin은 ImageNet-21K로, ViViT와 TokenLearner는 JFT로 사전학습했다. GFLOPS 뒤의 곱셈은 추론에 쓴 뷰 수(예: 4×3=12)다. 이 조건에서 TokenLearner 16at18(L/10)은 85.4(4076×12)를 기록했다. Swin-L(384)의 84.6(2107×12)과 84.9(2107×50), ViViT-H/14의 84.8(3981×12)보다 높다. 저자들은 85.4를 지금까지 보고된 최고치로 본다. Table 2는 뷰를 6개로 줄인 결과도 싣는다. 16at12(L/16)는 82.1(766×6), 8at18(L/16)은 83.2(1105×6)다. 8at18은 6뷰에서도 ViViT 논문이 보고한 ViViT-L/16의 82.8(1446×12)보다 높다.

Kinetics-600(Table 3)도 경향이 비슷하다. 8at18(L/16)은 86.0(1105×12)으로 ViViT-H/14의 85.8(3981×12)보다 높다. 16at18(L/10)은 86.1(4076×12)로 Swin-L(384)의 50뷰 결과 86.1(2107×50)과 같다. TokenFuser를 더한 16at18 w. Fuser(L/10)는 86.3(4100×12)으로 표에서 가장 높다. Table 1~3에서 TokenFuser 사용을 명시해 유무를 나란히 놓은 행은 이 쌍(86.1과 86.3)뿐이다.

## X(2+1)D 마지막 블록을 TokenLearner 모듈로 바꾼 Charades·AViD 실험

두 번째 실험은 Bottleneck Transformer 방식을 따른다. 백본으로는 Charades에서 좋은 결과를 낸 X3D를 쓴다. 저자들은 X3D를 더 효율적으로 고쳤다. 3D XYT 합성곱은 2D 합성곱과 1D 합성곱 한 쌍으로 바꾸고, Squeeze-and-Excitation 층과 swish 활성화는 없앴다. 이 백본을 X(2+1)D라 부르며, 채널 크기와 층 수는 X3D-M과 같다.

마지막 블록의 시공간 합성곱 층은 TokenLearner, Transformer, TokenFuser가 차례로 이어지는 잔차 모듈로 바꾼다. 이 모듈은 블록 안에서 여러 번 반복된다. 모듈 앞에는 선택적으로 2D 3×3 합성곱(표의 Conv2D)을 둔다. 여기서 α는 conv2d 층 하나다. Transformer 층으로는 MHSA 대신 Vector Transformer를 쓴다. 논문은 이를 헤드 수가 채널 수와 같은 MHSA로 볼 수 있다고 설명하고, 세부는 부록으로 넘긴다.

입력은 학습 시 224×224×64, 테스트 시 256×256×64 비디오다. 논문은 세 번째 잔차 블록 뒤 TokenLearner에 들어가는 텐서를 8×8×64로 적고, 토큰 수는 S=8을 쓴다. 64프레임을 쓴 것은 장기 시간 정보를 잡기 위해서라고 밝힌다.

Charades는 사람들이 물체와 상호작용하는 행동 시퀀스를 연기한 영상을 모은 다중 레이블 데이터셋이다. 학습 8000개, 검증 1686개 영상으로 이루어지며, 평균 길이는 30초이고 행동 클래스는 157개다. 평가는 v1 classification 설정의 mAP(%)이며, 6fps와 12fps로 추출한 두 설정을 쓴다. AViD는 6개 대륙 여러 나라에서 올라온 영상으로 구성되며, 887개 클래스에 약 450k개 영상(학습 410k, 테스트 40k)을 담고 있다. 영상 길이는 3~15초이고, 887개 클래스에 대한 분류 정확도를 보고한다.

Charades 12fps(Table 4)에서 TokenLearner 모델은 사전학습 없이 RGB 입력만으로 mAP 66.3을 얻는다. 같은 백본 X(2+1)D-M은 62.7, 사전학습이 없는 MoViNets는 63.2다. Kinetics로 사전학습한 모델 가운데 Multiscale ViT는 47.7이다. 표에는 RGB+Flow 입력의 AssembleNet 계열(AssembleNet-101 58.6 등)도 함께 있어, 행마다 입력 모달리티와 사전학습 조건이 다르다. 저자들은 66.3을 Charades 분류의 새 최고 기록으로 제시한다.

AViD(Table 5)의 이전 방법 결과는 AViD 데이터셋 논문[27]에서 가져온 값이며, 모두 RGB만으로 처음부터 학습했다. 그 가운데 가장 높은 값은 SlowFast-101 16x4의 50.8(213×30)이다. 표에는 이와 별도로 같은 X(2+1)D 백본을 쓴 기준선 두 개가 있다. 백본 X(2+1)D-M은 48.6(532×1)이고, 같은 백본에 TimeSformer식으로 분리된(disjoint) 공간·시간 Transformer를 붙인 재구현은 50.6(493×1)이다. TokenLearner 모델은 정확도 53.8을 487×1 GFLOPS로 얻어, 세 모델보다 정확도가 높고 GFLOPS는 백본의 532보다도 낮다.

## 4096개 격자 토큰과 512개 학습 토큰: 모듈 단위 비교와 토큰화 대안

같은 X(2+1)D 백본 안에서 TokenLearner 모듈을 표준 토큰화의 joint space-time Transformer 모듈과 맞바꿔 비교한다. 이 백본에서 TokenLearner가 만드는 토큰은 $S\times T = 8\times 64 = 512$개다. 격자 토큰화를 쓰는 joint 모듈은 $H\times W\times T = 8\times8\times64 = 4096$개 토큰을 다룬다. 어텐션 행렬로 보면 4096×4096과 512×512의 차이다. 비교 대상은 TokenLearner + Vector Transformer + TokenFuser와, 헤드 8개의 표준 MHSA를 쓰는 joint 모듈이다. 따라서 토큰화 외에 어텐션 형태와 TokenFuser 유무도 함께 다르다. 표의 GFLOPs와 파라미터는 64프레임 입력에서 모듈 하나를 잰 값이며, 전체 네트워크 값이 아니다. Charades 열은 mAP, AViD 열은 정확도다.

| Module | Char-6fps | Char-12fps | AViD | GFLOPs | # params |
|---|---:|---:|---:|---:|---:|
| Joint space-time MHSA | 57.9 | 64.0 | 53.3 | 22.0 | 0.30M |
| Conv2D + Joint space-time MHSA | 58.6 | 62.5 | 52.5 | 35.8 | 1.98M |
| Ours (TokenLearner) | 58.8 | 63.4 | 53.8 | 3.4 | 0.81M |
| Ours (Conv2D + TokenLearner) | 59.6 | 66.3 | 53.7 | 17.2 | 2.49M |

TokenLearner 모듈은 joint MHSA보다 GFLOPs가 작고(3.4 대 22.0) 파라미터는 많다(0.81M 대 0.30M). 정확도는 Charades 6fps(58.8 대 57.9)와 AViD(53.8 대 53.3)에서 TokenLearner가 높고, Charades 12fps에서는 joint MHSA가 64.0으로 TokenLearner의 63.4보다 높다. Conv2D를 앞에 둔 쌍에서는 세 열 모두 TokenLearner 쪽이 높고(59.6·66.3·53.7 대 58.6·62.5·52.5), GFLOPs는 17.2 대 35.8이다. 저자들은 계산이 더 큰 joint 모듈의 성능이 약간 낮은 것을 토큰 적응성의 이점으로 해석하고, 표준 Transformer가 행동과 무관한 토큰을 잡음이나 방해 요소로 떠안을 수 있다고 추정한다. 표는 대부분의 열에서 이 경향을 보이지만 Conv2D 없는 12fps 비교는 예외다. Conv2D를 더한 효과도 열마다 방향이 달라, TokenLearner의 AViD 결과는 53.8에서 53.7로 내려간다.

공간 정보와 시간 정보를 담당하는 층을 짝짓는 방식은 R(2+1)D나 TimeSformer 같은 비디오 모델에서 흔히 쓰인다. Table 7은 이런 조합과 TokenLearner를 Charades 6fps에서 모듈 단위로 비교한다. GFLOPs는 64프레임 설정에서 모듈 하나를 기준으로 추정한 값이고, 공간·시간 Transformer는 표준 MHSA로 구현했다.

| Module | Charades-6fps (%) | GFLOPs | # params |
|---|---:|---:|---:|
| Conv2D + Conv1D | 56.6 | 18.3 | 2.24M |
| Conv2D + MLPMixer [36] | 57.0 | 13.8 | 2.06M |
| Conv2D + Temporal transformer | 58.4 | 16.5 | 1.98M |
| Spatial + Temporal transformer | 58.8 | 5.5 | 0.59M |
| Conv2D + Spatial + Temporal transformer | 58.0 | 19.2 | 2.27M |
| Ours (TokenLearner) | 58.8 | 3.4 | 0.81M |
| Ours (SpatialT + TokenLearner) | 58.9 | 6.2 | 1.11M |
| Ours (Conv2D + TokenLearner) | 59.6 | 17.2 | 2.49M |

Conv2D + TokenLearner가 59.6으로 가장 높다. Conv2D를 포함한 다른 조합은 Conv2D + Temporal transformer가 58.4(16.5 GFLOPs), Conv2D + Spatial + Temporal transformer가 58.0(19.2 GFLOPs)이다. Conv2D 없는 TokenLearner는 58.8로 Spatial + Temporal transformer와 같고, GFLOPs는 3.4 대 5.5로 작지만 파라미터는 0.81M 대 0.59M으로 많다. 논문은 TokenLearner가 다른 조합보다 정확하다고 쓰지만, 표에서 모든 조합을 앞서는 것은 Conv2D를 더한 구성이다. 같은 표 안에서 Conv2D는 TokenLearner의 정확도를 58.8에서 59.6으로 올리는 대신 GFLOPs를 3.4에서 17.2로 늘린다. 저자들이 드는 구조적 장점은 따로 있다. TokenLearner 모듈은 분리된 공간·시간 Transformer와 달리 시공간을 함께 보는 joint 모듈인데도 512개 토큰만 다룬다는 점이다.

토큰을 만드는 방식 자체의 대안도 비교한다. Vector Transformer와 TokenFuser는 같게 두고 세 방법을 시험했다.

1. 각 프레임을 고정 격자로 8개 토큰으로 나눈다.
2. $T\times H\times W\times C$ 입력에서 $T\times S\times C$ 텐서를 바로 내는 전결합(dense) 층을 쓴다.
3. 프레임별 공간 전역 평균 풀링 뒤 MLP로 여러 토큰을 만든다.

Charades 점수는 각각 58.8, 56.6, 58.6이고 TokenLearner는 59.6이다. 논문은 이 비교의 fps 설정을 따로 적지 않지만, 59.6은 Table 6·7의 6fps Conv2D + TokenLearner 값과 같다. 저자들은 이 결과를 공간 어텐션이 토큰 학습에 중요하다는 근거로 든다. 식 (1)과 비교하면 (3)은 순서가 반대다. (3)은 공간 위치 정보를 평균으로 먼저 없앤 뒤 토큰을 갈라내고, 식 (1)은 위치별 가중치를 먼저 곱한 뒤 평균한다.

## 프레임별 공간 토큰 설계가 남긴 범위

저자들이 밝힌 남은 과제는 완전한 시공간 토큰 학습이다. 현재 TokenLearner는 프레임 시퀀스 위에서 프레임마다 공간 토큰을 찾는다. 결론은 이를 시공간 볼륨에서 직접 토큰을 찾아내는 방향으로 확장할 수 있다고 적는다. 식 (1)이 프레임 단위로 정의되어 있으므로 토큰 수는 S·T로 프레임 수에 비례한다. 따라서 S가 고정되어 있어도 그 뒤 joint 어텐션의 비용은 T의 제곱으로 늘어난다. TokenFuser의 M도 $ST\times ST$ 크기로 T에 묶여 있다.

보고된 결과를 읽을 때는 다음 조건을 함께 봐야 한다.

- 비용은 GFLOPS와 파라미터 수로만 보고된다. 논문이 "더 빠르다"고 쓴 비교에서 표가 제시하는 근거도 GFLOPS이며, Table 1~7에는 실측 지연 시간이나 메모리 열이 없다.
- S=32도 시험했다고 밝히지만, Table 1~3에는 S=8과 16 설정만 실려 있다.
- X(2+1)D 실험에서 TokenLearner 모듈은 TokenFuser를 포함한 채 비교된다. 따라서 이 백본에서 TokenFuser만의 기여는 Table 6·7에서 따로 드러나지 않는다.
- 초록은 이미지와 비디오 모두에 적용 가능하다고 쓰지만, 3·4장 실험은 모두 비디오 분류 벤치마크다.
