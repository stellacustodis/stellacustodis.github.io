---
title: "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"
seo_title: "Swin Transformer 논문 리뷰: 이동 창 어텐션과 계층 구조"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/swin-transformer-hierarchical-vision-transformer/
categories:
  - AI
  - Paper Review
tags: [paper-review, vision-transformer, self-attention, backbone, object-detection]
description: "겹치지 않는 지역 창 안에서만 셀프 어텐션을 계산하고 연속한 블록마다 창 분할을 옮기는 Swin Transformer를 계층 구조, 복잡도 식, 순환 이동 구현, ImageNet·COCO·ADE20K 결과와 비교 조건 중심으로 정리한다."
related: [deep-residual-learning, exploring-plain-vision-transformer-backbones-for, paper-review-transformer]
paper:
  authors: "Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo"
  venue: "ICCV 2021"
  institutions: ["Microsoft Research", "University of Science and Technology of China", "Xi'an Jiaotong University", "Tsinghua University"]
  notable_authors: ["Han Hu", "Stephen Lin", "Baining Guo", "Yue Cao"]
  code: "https://github.com/microsoft/Swin-Transformer"
---

Swin Transformer는 트랜스포머(Transformer)를 분류뿐 아니라 검출·분할에도 쓸 수 있는 범용 비전 백본(backbone)으로 만들려는 논문이다. 셀프 어텐션(self-attention)은 겹치지 않는 $M\times M$ 창(window) 안에서만 계산하고, 연속한 두 블록 사이에서 창 분할의 위치를 옮긴다. 창 하나의 패치 수가 고정되므로 어텐션 비용은 이미지 크기에 선형으로 는다. Stage 2부터는 단계마다 패치 병합(patch merging)이 해상도를 각 축 절반으로 줄여 CNN과 같은 계층형 특징 맵을 만든다. 논문은 이 구조에 ImageNet-22K 사전학습을 더해 ImageNet-1K top-1 87.3%, COCO test-dev 58.7 box AP / 51.1 mask AP(다중 스케일 테스트), ADE20K val 53.5 mIoU를 보고한다.

## ViT의 단일 해상도 특징 맵과 전역 어텐션이 밀집 예측에서 막히는 지점

저자들은 언어용 트랜스포머를 비전으로 옮기기 어려운 이유를 두 모달리티의 차이로 설명한다. 첫 번째 차이는 스케일이다. 언어 트랜스포머의 처리 단위인 단어 토큰과 달리 이미지 속 대상은 크기 변화가 크다. 기존 트랜스포머 모델[58, 19]은 모든 토큰이 고정된 스케일이므로, 물체 검출처럼 스케일 변화를 다뤄야 하는 과제에 맞지 않는다. 두 번째 차이는 해상도다. 의미 분할(semantic segmentation)처럼 픽셀 단위의 밀집 예측(dense prediction)이 필요한 과제에서는 고해상도 이미지를 다뤄야 한다. 셀프 어텐션의 비용은 이미지 크기에 이차로 늘어나므로 고해상도 입력에서는 감당하기 어렵다.

ViT[19]는 겹치지 않는 중간 크기 패치에 트랜스포머를 그대로 적용해, 이미지 분류에서 컨볼루션 네트워크보다 좋은 속도-정확도 균형을 보였다. ViT가 잘 동작하려면 JFT-300M 같은 대규모 학습 데이터가 필요했지만, DeiT[57]는 여러 학습 전략을 도입해 더 작은 ImageNet-1K에서도 ViT가 효과적으로 학습되게 했다. 그러나 이 계열은 단일 저해상도 특징 맵을 내고 복잡도가 이미지 크기에 이차다. 그래서 논문은 이 구조가 밀집 예측 과제나 고해상도 입력에서 범용 백본으로 쓰기에 적합하지 않다고 본다. ViT를 업샘플링이나 디컨볼루션으로 검출·분할에 연결한 시도[2, 73]는 상대적으로 낮은 성능을 보였다. 동시기 연구[60]도 다중 해상도 특징 맵을 만들지만, 복잡도는 여전히 이미지 크기에 이차다.

지역 창 안에서 어텐션을 계산하는 발상 자체는 이전에도 있었다. ResNet의 공간 컨볼루션 일부 또는 전부를 픽셀별 지역 창 셀프 어텐션으로 바꾼 연구[30, 46, 72]는 정확도/FLOPs 균형에서 ResNet보다 약간 나았다. 하지만 메모리 접근 비용 때문에 실제 지연 시간은 컨볼루션 네트워크보다 크게 길었다[30]. 슬라이딩 창(sliding window) 방식에서는 질의(query) 픽셀마다 키(key) 집합이 달라진다. 컨볼루션은 특징 맵 전체에서 커널 가중치를 공유하므로 범용 하드웨어에서도 슬라이딩 창을 효율적으로 구현할 수 있다. 반면 저자들은 슬라이딩 창 셀프 어텐션이 실제로 효율적인 메모리 접근을 얻기 어렵다고 설명한다. Swin은 겹치지 않는 창을 써서 한 창 안의 모든 질의 패치가 같은 키 집합을 공유하게 하고, 이것이 하드웨어의 메모리 접근을 돕는다. 그 대가로 생기는 창 사이의 단절은 다음 블록에서 창 경계를 옮겨 메운다.

![Swin의 계층형 특징 맵과 ViT의 단일 해상도 특징 맵 비교](/assets/img/posts/swin-transformer-hierarchical-vision-transformer/figure1.jpg){: w="700" }
_그림 1. (a) Swin은 깊은 층으로 갈수록 패치(회색)를 병합하고, 지역 창(빨간색) 안에서만 어텐션을 계산한다. (b) ViT는 단일 저해상도 특징 맵에서 전역 어텐션을 계산한다. (원문 Figure 1)_

## 4×4 패치에서 1/32 해상도까지 이어지는 네 단계 계층

입력 RGB 이미지 $H\times W\times 3$을 겹치지 않는 4×4 패치로 나누면, 패치 하나의 원시 RGB 값을 이어 붙인 4×4×3=48차원 벡터가 토큰이 된다. 선형 임베딩(linear embedding)이 이 벡터를 임의의 차원 $C$로 사상한다. 이어지는 여러 Swin Transformer 블록은 토큰 수 $\frac{H}{4}\times\frac{W}{4}$를 유지한다. 여기까지를 Stage 1이라 부른다.

Stage 2부터는 블록 앞에 패치 병합 층이 붙는다. 이 층은 이웃한 2×2 패치의 특징을 이어 붙여 $4C$차원 벡터를 만들고, 선형 층으로 $2C$차원으로 줄인다. 토큰 수는 4분의 1로 줄고 해상도는 $\frac{H}{8}\times\frac{W}{8}$가 된다. 같은 절차가 Stage 3과 Stage 4에서 반복되어 각각 $\frac{H}{16}\times\frac{W}{16}$, $\frac{H}{32}\times\frac{W}{32}$ 해상도의 특징을 낸다. 원문 Figure 3(a)에 표기된 단계별 채널 수는 $C$, $2C$, $4C$, $8C$다. 정의를 연산 관점으로 다시 보면, 겹치지 않는 2×2 이웃을 이어 붙인 뒤 선형 사상하는 연산은 2×2 커널과 stride 2를 쓰는 선형 연산과 같다. 패치 분할과 선형 임베딩도 같은 방식으로 4×4 커널, stride 4 연산으로 볼 수 있다.

1/4에서 1/32로 이어지는 해상도 계열은 VGG나 ResNet 같은 전형적인 CNN과 같다. 그래서 저자들은 기존 검출·분할 방법의 백본 자리에 Swin을 손쉽게 넣을 수 있다고 본다. 실제로 뒤의 COCO 실험에서 Swin과 ResNe(X)t는 모든 프레임워크에 바로 들어간다. 반면 단일 해상도 특징만 내는 DeiT는 디컨볼루션 층을 덧붙여 계층형 특징 맵을 만든 뒤에야 비교할 수 있었다.

블록 내부는 표준 트랜스포머 블록에서 다중 헤드 셀프 어텐션(multi-head self-attention, MSA) 모듈만 이동 창 기반 모듈로 바꾸고 나머지 층은 그대로 둔 형태다. 각 MSA와 MLP 앞에는 LayerNorm(LN)이 있고, 각 모듈 뒤에는 잔차 연결이 붙는다. MLP는 두 층 사이에 GELU 비선형을 둔 2층 구조다.

![Swin-T의 전체 구조와 연속한 두 Swin Transformer 블록](/assets/img/posts/swin-transformer-hierarchical-vision-transformer/figure3.png){: w="800" }
_그림 2. (a) 패치 분할, 선형 임베딩, 패치 병합으로 이어지는 Swin-T의 네 단계와 단계별 블록 수 2·2·6·2. (b) W-MSA 블록과 SW-MSA 블록이 이어지는 블록 쌍. (원문 Figure 3)_

모델 변형은 채널 수 $C$와 단계별 블록 수로 구분한다. 파라미터 수와 FLOPs는 ImageNet 분류 기준(Table 1)이다.

| 변형 | $C$ | 단계별 블록 수 | 입력 | #param. | FLOPs |
|---|---|---|---|---|---|
| Swin-T | 96 | {2, 2, 6, 2} | 224² | 29M | 4.5G |
| Swin-S | 96 | {2, 2, 18, 2} | 224² | 50M | 8.7G |
| Swin-B | 128 | {2, 2, 18, 2} | 224² | 88M | 15.4G |
| Swin-L | 192 | {2, 2, 18, 2} | 384² | 197M | 103.9G |

Swin-L은 Table 1에 384² 입력 값만 있으므로, 이 행만 입력 조건이 다르다. Swin-B는 ViT-B/DeiT-B와 비슷한 모델 크기와 계산량을 갖도록 만든 기본 모델이고, 논문은 T, S, L을 Swin-B의 약 0.25배, 0.5배, 2배 규모로 소개한다. Swin-T와 Swin-S의 복잡도는 각각 ResNet-50(DeiT-S), ResNet-101과 비슷하다. 표에서 보듯 T와 S는 Stage 3의 블록 수만 다르고, S, B, L은 $C$만 다르다. 창 크기는 기본값 $M=7$이고, 헤드당 query 차원 $d=32$와 MLP 확장 비율 $\alpha=4$는 모든 실험에서 같다.

## 식 (1)·(2): 전역 MSA의 (hw)² 항이 창 분할로 M²hw가 되는 계산

$h\times w$ 패치로 이루어진 특징 맵이 $C$채널을 가지고, 각 창에 $M\times M$ 패치가 들어간다고 하자. 논문은 전역 MSA와 창 기반 MSA(W-MSA)의 복잡도를 다음처럼 적는다. SoftMax 계산은 두 식 모두에서 제외했다.

$$
\Omega(\text{MSA}) = 4hwC^2 + 2(hw)^2C, \tag{1}
$$

$$
\Omega(\text{W-MSA}) = 4hwC^2 + 2M^2hwC, \tag{2}
$$

두 식은 첫 항 $4hwC^2$를 공유한다. 이 항은 토큰 수 $hw$에 선형이고 채널 수에 이차이며, 창 분할과 상관없이 같다. 따라서 전역 어텐션과 창 어텐션의 차이는 모두 두 번째 항에 있다. 두 번째 항끼리의 비를 구하면 다음과 같다.

$$
\frac{2(hw)^2C}{2M^2hwC} = \frac{hw}{M^2}
$$

$h, w$가 $M$의 배수일 때 이 비는 창의 개수와 같다. 같은 결과를 창 단위로 세어 확인할 수 있다. 창 하나에는 토큰 $M^2$개가 있으므로 창 안의 토큰 쌍은 $M^2\cdot M^2$개다. 창이 $hw/M^2$개이므로 전체 쌍의 수는 $M^2hw$가 된다. 전역 어텐션의 $(hw)^2$ 쌍과 비교하면, 토큰 하나가 상대하는 키의 수가 $hw$개에서 $M^2$개로 줄어든 것이다.

$M$을 7로 고정하면 식 (2)는 $hw$에 선형이다. 식 (2)를 $hw$로 나눈 토큰당 비용 $4C^2+2M^2C$는 이미지 크기와 무관한 상수다. 논문이 말하는 "이미지 크기에 선형"은 이런 뜻이다. 해상도를 키우면 창의 개수만 늘고 창 하나의 비용은 그대로다.

두 식에서 하나 더 읽을 수 있다. $2M^2hwC < 4hwC^2$, 곧 $M^2 < 2C$이면 W-MSA 모듈의 비용에서 공통 항이 토큰 쌍에 비례하는 항보다 크다. $M=7$($M^2=49$)과 Swin-T 첫 단계의 $C=96$에서는 이 조건이 성립한다. 따라서 창 분할 이후에는 어텐션의 토큰 쌍 항이 MSA 모듈 비용의 대부분을 차지하지 않는다고 해석할 수 있다. 이 판단은 SoftMax와 MLP를 제외한 식 (1)·(2)의 범위 안에서만 성립한다.

## ⌊M/2⌋ 이동 분할과 식 (3)의 W-MSA·SW-MSA 블록 쌍

창 기반 어텐션만 쌓으면 창 사이에 연결이 없어 모델링 능력이 제한된다. Swin은 겹치지 않는 창의 계산 효율을 유지하면서 창 사이를 연결하기 위해, 연속한 블록에서 두 가지 분할 구성을 번갈아 쓴다. 첫 블록은 왼쪽 위 픽셀에서 시작하는 정규 분할을 쓴다. 다음 블록은 정규 분할의 창을 $(\lfloor M/2\rfloor, \lfloor M/2\rfloor)$만큼 옮긴 분할을 쓴다. 원문 Figure 2의 예에서는 8×8 특징 맵을 4×4 크기의 창 2×2개로 나누고($M=4$), 다음 층에서 창을 2칸씩 옮긴다. 기본값 $M=7$에서는 이동량이 $\lfloor 7/2\rfloor=3$이다. 옮겨진 창은 이전 층의 창 경계를 가로지르므로, 이전 층에서 서로 다른 창에 있던 패치가 같은 창 안에서 어텐션을 주고받는다.

![층 l의 정규 창 분할과 층 l+1의 이동 창 분할](/assets/img/posts/swin-transformer-hierarchical-vision-transformer/figure2.png){: w="700" }
_그림 3. 층 $l$에서는 정규 분할의 창 안에서 어텐션을 계산한다. 층 $l+1$에서는 창 분할을 옮겨, 새 창이 이전 층의 창 경계를 가로지르게 한다. (원문 Figure 2)_

연속한 두 블록은 다음과 같이 계산된다.

$$
\begin{aligned}
\hat{\mathbf{z}}^{l} &= \text{W-MSA}\left(\text{LN}\left(\mathbf{z}^{l-1}\right)\right) + \mathbf{z}^{l-1}, \\
\mathbf{z}^{l} &= \text{MLP}\left(\text{LN}\left(\hat{\mathbf{z}}^{l}\right)\right) + \hat{\mathbf{z}}^{l}, \\
\hat{\mathbf{z}}^{l+1} &= \text{SW-MSA}\left(\text{LN}\left(\mathbf{z}^{l}\right)\right) + \mathbf{z}^{l}, \\
\mathbf{z}^{l+1} &= \text{MLP}\left(\text{LN}\left(\hat{\mathbf{z}}^{l+1}\right)\right) + \hat{\mathbf{z}}^{l+1},
\end{aligned} \tag{3}
$$

$\hat{\mathbf{z}}^l$과 $\mathbf{z}^l$은 블록 $l$의 (S)W-MSA 출력과 MLP 출력이다. W-MSA와 SW-MSA는 각각 정규 분할과 이동 분할 구성을 쓰는 창 기반 다중 헤드 셀프 어텐션이다. 두 블록 모두 모듈 앞에서 LN을 적용하고 모듈 뒤에서 입력을 더한다. 블록 $l$의 출력 $\mathbf{z}^l$이 블록 $l+1$의 입력이 되므로, 정규 분할 창에서 섞인 정보가 이동 분할 창에서 다시 이웃 창의 정보와 섞인다. 모든 변형의 단계별 블록 수({2, 2, 6, 2}, {2, 2, 18, 2})는 짝수다. 이는 각 단계에서 정규 분할 블록과 이동 분할 블록이 같은 횟수로 번갈아 들어가는 구성과 양립한다.

## 순환 이동과 마스크로 이동 분할의 창 개수를 유지하는 배치 계산

이동 분할을 그대로 구현하면 창의 개수가 $\lceil h/M\rceil\times\lceil w/M\rceil$에서 $(\lceil h/M\rceil+1)\times(\lceil w/M\rceil+1)$로 늘고, 일부 창은 $M\times M$보다 작아진다. 단순한 해법은 작은 창을 $M\times M$으로 패딩하고, 어텐션을 계산할 때 패딩 위치를 마스킹하는 것이다. 하지만 정규 분할의 창 수가 적으면 이 방법의 추가 계산이 상당하다. 정규 분할이 2×2 창이면 이동 후 3×3 창이 되어 계산량이 2.25배가 된다.

Swin은 특징 맵을 왼쪽 위 방향으로 순환 이동(cyclic shift)한 뒤 정규 분할을 적용한다. 순환 이동 후에는 한 배치 창 안에 원래 특징 맵에서 인접하지 않은 하위 창 여러 개가 섞일 수 있다. 그래서 마스크로 어텐션을 각 하위 창 내부로 제한한다. 이렇게 하면 배치 창의 개수가 정규 분할과 같게 유지된다. 어텐션을 계산한 뒤에는 역순환 이동(reverse cyclic shift)으로 토큰을 원래 위치로 되돌린다.

원문 Figure 4의 흐름을 좌표로 풀어 보면 순환 이동량과 마스크가 필요한 위치가 정해진다. 이동 분할의 창 경계는 $\lfloor M/2\rfloor + kM$ 위치에 있다. 특징 맵을 위쪽과 왼쪽으로 $\lfloor M/2\rfloor$만큼 순환 이동하면 이 경계가 정규 분할의 경계 $kM$과 겹친다. 그러면 이동 분할에서 온전한 크기였던 창은 정규 격자의 창 하나에 그대로 들어간다. 원래 위쪽·왼쪽 가장자리에 있던 조각은 아래쪽·오른쪽 끝으로 넘어가, 마지막 행과 열의 창에서 다른 조각과 한 창을 이룬다. 마스크는 바로 이 마지막 행과 열의 창들을 위해 필요하다.

![이동 분할에서 순환 이동·창 분할·마스크 MSA·역순환 이동으로 이어지는 배치 계산](/assets/img/posts/swin-transformer-hierarchical-vision-transformer/figure4.png){: w="700" }
_그림 4. 순환 이동 뒤 정규 분할을 적용하고, 마스크 MSA로 하위 창 사이의 어텐션을 막은 다음, 역순환 이동으로 위치를 되돌린다. (원문 Figure 4)_

식 (3)의 블록 쌍을 이 배치 계산과 합쳐 실행 순서로 적으면 다음과 같다.

```text
# z: (h, w, C) 특징 맵, C는 현재 단계의 채널 수
# h, w가 M의 배수가 아니면 특징 맵의 오른쪽·아래쪽을 패딩한다
# s = ⌊M/2⌋

SwinBlockPair(z):
    # 블록 l — 정규 분할 (식 (3)의 1~2행)
    x     = LN(z)
    win   = partition(x, M)                    # (창 개수, M², C)
    win   = MSA(win, bias=B)                   # 창마다 식 (4)
    z_hat = merge(win, h, w) + z
    z     = MLP(LN(z_hat)) + z_hat

    # 블록 l+1 — 이동 분할 (식 (3)의 3~4행)
    x     = LN(z)
    x     = cyclic_shift(x, up=s, left=s)      # 왼쪽 위 방향 순환 이동
    win   = partition(x, M)                    # 창 개수는 정규 분할과 같다
    win   = MSA(win, bias=B, mask=sub_window_mask)
                                               # 같은 하위 창이 아닌 토큰 쌍의 어텐션을 막는다
    x     = merge(win, h, w)
    x     = cyclic_shift(x, down=s, right=s)   # 역순환 이동
    z_hat = x + z
    z     = MLP(LN(z_hat)) + z_hat
    return z
```

이 순서에서 한 단계를 빠뜨렸을 때 무엇이 어긋나는지도 정의에서 바로 나온다. 마스크를 빼면 마지막 행·열의 창에서 원래 특징 맵의 반대쪽 가장자리에 있던 패치끼리 어텐션을 주고받는다. 역순환 이동을 빼면 어텐션 출력이 식 (3)의 잔차 $\mathbf{z}^l$과 다른 위치에 더해진다. 특징 맵 크기가 창 크기로 나누어떨어지지 않으면 오른쪽·아래쪽에 패딩을 먼저 넣어야 한다.

## 식 (4)의 상대 위치 편향 B와 (2M−1)×(2M−1) 파라미터 테이블

창 안의 어텐션은 선행 연구[45, 1, 29, 30]를 따라, 각 헤드의 유사도 계산에 상대 위치 편향(relative position bias) $B\in\mathbb{R}^{M^2\times M^2}$를 더한다.

$$
\text{Attention}(Q, K, V) = \text{SoftMax}(QK^T / \sqrt{d} + B)V, \tag{4}
$$

$Q, K, V\in\mathbb{R}^{M^2\times d}$는 창 하나의 query, key, value 행렬이고, $M^2$은 창 안의 패치 수, $d$는 query/key 차원이다($d=32$). $QK^T/\sqrt{d}$와 $B$는 모두 $M^2\times M^2$ 행렬이므로 원소별로 더해진다. 앞 항은 입력 내용에서 나오는 유사도이고, $B$는 두 패치의 상대 위치만으로 정해지는 가산 항이다.

창 안 두 패치의 축별 좌표 차는 $[-M+1, M-1]$ 범위에 있으므로 축마다 $2M-1$가지 값만 나온다. 그래서 더 작은 행렬 $\hat{B}\in\mathbb{R}^{(2M-1)\times(2M-1)}$만 파라미터로 두고, $B$의 각 원소는 해당 좌표 차에 맞는 $\hat{B}$의 원소에서 가져온다. $M=7$이면 13×13 테이블로 49×49 행렬 $B$를 채우는 셈이다. 창 안의 어느 자리에 있든 상대 위치가 같은 패치 쌍은 같은 편향을 공유한다. 구현에서는 $[-M+1, M-1]$ 범위의 좌표 차를 0부터 시작하는 테이블 인덱스로 바꾸는 조회 단계가 필요하다.

상대 위치 편향을 쓰는 상태에서 ViT처럼 입력에 절대 위치 임베딩까지 더하면 성능이 조금 떨어졌고, 그래서 Swin 구현은 절대 위치 임베딩을 쓰지 않는다. 사전학습에서 학습한 상대 위치 편향은 bi-cubic 보간으로 다른 창 크기에 맞춰 미세조정 모델을 초기화하는 데에도 쓸 수 있다.

## Table 4·5·6: 창 이동과 위치 편향의 기여, V100에서 잰 속도

설계 요소의 기여는 Swin-T로 세 과제에서 측정했다. ImageNet-1K 분류, COCO 검출(Cascade Mask R-CNN), ADE20K 분할(UperNet)이다.

| 설정 (Swin-T) | ImageNet top-1 | ImageNet top-5 | COCO box AP | COCO mask AP | ADE20K mIoU |
|---|---|---|---|---|---|
| w/o shifting | 80.2 | 95.1 | 47.7 | 41.5 | 43.3 |
| shifted windows | 81.3 | 95.6 | 50.5 | 43.7 | 46.1 |
| no pos. | 80.1 | 94.9 | 49.2 | 42.6 | 43.8 |
| abs. pos. | 80.5 | 95.2 | 49.0 | 42.4 | 43.2 |
| abs.+rel. pos. | 81.3 | 95.6 | 50.2 | 43.4 | 44.0 |
| rel. pos. w/o app. | 79.3 | 94.7 | 48.2 | 41.9 | 44.1 |
| rel. pos. | 81.3 | 95.6 | 50.5 | 43.7 | 46.1 |

"w/o shifting"은 모든 어텐션 모듈이 정규 분할만 쓰는 설정이다. "rel. pos."는 상대 위치 편향을 쓰는 기본 설정이며, "shifted windows" 행과 값이 같다. "abs. pos."는 ViT의 절대 위치 임베딩, "app."은 식 (4)의 첫 항 $QK^T/\sqrt{d}$를 가리킨다.

창 이동을 넣으면 정확도가 세 과제 모두에서 오른다. ImageNet top-1은 80.2%에서 81.3%로 1.1%p, COCO는 box AP가 47.7에서 50.5로 2.8, mask AP가 41.5에서 43.7로 2.2, ADE20K mIoU는 43.3에서 46.1로 2.8 높아진다.

상대 위치 편향은 위치 인코딩이 없는 설정과 절대 위치 임베딩 설정보다 모든 열에서 높다. 위치 인코딩이 없는 설정(no pos.) 대비 top-1이 80.1%에서 81.3%로 1.2%p, 절대 위치 임베딩(abs. pos.) 대비 80.5%에서 81.3%로 0.8%p 높다. ADE20K에서도 43.8과 43.2에서 46.1로, 각각 2.3, 2.9 mIoU 높다.

절대 위치 임베딩은 과제에 따라 효과의 방향이 다르다. 위치 인코딩 없는 설정에 더하면 분류 정확도는 80.1%에서 80.5%로 0.4%p 오른다. 그러나 COCO box AP는 49.2에서 49.0으로, mask AP는 42.6에서 42.4로 각각 0.2 떨어지고, ADE20K mIoU는 43.8에서 43.2로 0.6 떨어진다. 상대 위치 편향에 절대 위치 임베딩을 함께 쓴 설정(abs.+rel. pos.)도 top-1은 81.3%로 같지만, COCO box AP는 50.5에서 50.2로, ADE20K mIoU는 46.1에서 44.0으로 낮다. 분류 정확도만 보고 위치 인코딩을 고르면 밀집 예측 성능의 변화가 드러나지 않는다는 것을 이 비교에서 확인할 수 있다.

"rel. pos. w/o app."은 식 (4)에서 $QK^T/\sqrt{d}$를 빼고 $\text{SoftMax}(B)V$만 남긴 설정이다. 이때 어텐션 가중치는 입력과 무관하게 상대 위치만으로 정해진다. 이 설정은 표에서 가장 낮은 top-1 79.3%를 기록한다.

속도 비교(Table 5)는 V100 GPU에서 측정했다. 단계별 MSA 시간은 ms 단위이고, 전체 구조의 처리량은 FPS 단위다.

| 방법 | S1 (ms) | S2 (ms) | S3 (ms) | S4 (ms) | Swin-T (FPS) | Swin-S (FPS) | Swin-B (FPS) |
|---|---|---|---|---|---|---|---|
| sliding window (naive) | 122.5 | 38.3 | 12.1 | 7.6 | 183 | 109 | 77 |
| sliding window (kernel) | 7.6 | 4.7 | 2.7 | 1.8 | 488 | 283 | 187 |
| Performer [14] | 4.8 | 2.8 | 1.8 | 1.5 | 638 | 370 | 241 |
| window (w/o shifting) | 2.8 | 1.7 | 1.2 | 0.9 | 770 | 444 | 280 |
| shifted window (padding) | 3.3 | 2.3 | 1.9 | 2.2 | 670 | 371 | 236 |
| shifted window (cyclic) | 3.0 | 1.9 | 1.3 | 1.0 | 755 | 437 | 278 |

표에서 읽을 비교는 세 가지다.

첫째, 순환 이동 구현과 패딩 구현의 차이다. 순환 이동 구현은 패딩 구현보다 Swin-T에서 670에서 755 FPS로, Swin-S에서 371에서 437 FPS로, Swin-B에서 236에서 278 FPS로 빨라진다. 논문은 이를 각각 13%, 18%, 18% 속도 향상으로 정리한다. 차이는 깊은 단계에서 커진다. S4에서 패딩 구현은 2.2 ms로, 순환 이동 구현의 1.0 ms와 이동 없는 창의 0.9 ms보다 길다.

둘째, 창 이동의 추가 비용이다. 이동 없는 창 대비 순환 이동 구현의 Swin-T 처리량은 770에서 755 FPS로 줄어드는 정도에 그친다.

셋째, 슬라이딩 창과의 차이다. 이동 창 기반 어텐션 모듈은 슬라이딩 창의 naive/kernel 구현보다 S1에서 40.8×/2.5×, S2에서 20.2×/2.5×, S3에서 9.3×/2.1×, S4에서 7.6×/1.8× 효율적이다. 전체 구조로 보면 Swin-T, Swin-S, Swin-B에서 naive/kernel 구현 대비 각각 4.1/1.5, 4.0/1.5, 3.6/1.5배 빠르다.

정확도(Table 6)는 거의 같다. 슬라이딩 창을 쓴 Swin-T는 ImageNet top-1 81.4, top-5 95.6, COCO box/mask AP 50.2/43.5, ADE20K mIoU 45.8이다. 이동 창을 쓴 Swin-T는 81.3, 95.6, 50.5/43.7, 46.1이다. 저자들은 두 방식의 시각 모델링 정확도가 비슷하다고 정리한다. 따라서 이동 창을 고르는 근거는 정확도보다 하드웨어 효율에 있다. Performer[14]와 비교하면 이동 창 기반 Swin 구조는 약간 더 빠르다(Swin-T 기준 638 대 755 FPS). 정확도는 Performer를 쓴 Swin-T의 ImageNet top-1 79.0%보다 81.3%로 2.3%p 높다.

## ImageNet-1K·COCO·ADE20K에서의 성능과 비교 조건

### ImageNet-1K 분류

ImageNet-1K(학습 1.28M장, 검증 50K장, 1,000 클래스)에서 단일 crop top-1 정확도를 보고한다. ImageNet-1K 단독 학습은 대체로 DeiT[57]의 설정을 따른다. AdamW로 300 epoch 학습하고, cosine 감쇠와 20 epoch 선형 warm-up, 배치 1024, 초기 학습률 0.001, weight decay 0.05를 쓴다. DeiT의 증강·정규화 기법은 대부분 그대로 쓰지만, repeated augmentation과 EMA는 성능을 높이지 않아 뺐다. 논문은 이 점이 repeated augmentation이 ViT 학습 안정화에 결정적이었던 DeiT와 반대라고 적는다.

| 모델 | 입력 | #param. | FLOPs | throughput (image/s) | top-1 (%) |
|---|---|---|---|---|---|
| RegNetY-4G | 224² | 21M | 4.0G | 1156.7 | 80.0 |
| RegNetY-8G | 224² | 39M | 8.0G | 591.6 | 81.7 |
| RegNetY-16G | 224² | 84M | 16.0G | 334.7 | 82.9 |
| DeiT-S | 224² | 22M | 4.6G | 940.4 | 79.8 |
| DeiT-B | 384² | 86M | 55.4G | 85.9 | 83.1 |
| Swin-T | 224² | 29M | 4.5G | 755.2 | 81.3 |
| Swin-S | 224² | 50M | 8.7G | 436.9 | 83.0 |
| Swin-B | 384² | 88M | 47.0G | 84.7 | 84.5 |

위 표는 Table 1(a)에서 고른 행이다. 모두 ImageNet-1K 단독 학습 결과이고, throughput은 V100 GPU에서 측정했다.

DeiT와 비교하면 비슷한 FLOPs(4.5G 대 4.6G)에서 Swin-T가 DeiT-S의 79.8%보다 81.3%로 1.5%p 높다. 다만 throughput은 Swin-T가 755.2로 DeiT-S의 940.4보다 낮다. 384² 입력에서는 Swin-B가 DeiT-B의 83.1%보다 84.5%로 1.4%p 높고, FLOPs는 47.0G 대 55.4G로 더 작다.

RegNet[44]과 비교하면 Swin-S는 83.0%로 RegNetY-16G의 82.9%와 비슷하면서 throughput이 436.9로 RegNetY-16G의 334.7보다 높다. Swin-T는 RegNetY-8G보다 throughput이 높지만(755.2 대 591.6) 정확도는 81.3% 대 81.7%로 조금 낮다. 저자들은 Swin의 속도-정확도 균형이 RegNet보다 약간 낫다고 평가한다. 아울러 RegNet은 철저한 구조 탐색으로 얻은 모델이고 Swin은 표준 트랜스포머를 손으로 변형한 모델이므로, Swin에 개선 여지가 있다고 덧붙인다.

ImageNet-22K(14.2M장, 22K 클래스) 사전학습은 AdamW로 90 epoch 학습하고, cosine 스케줄과 5 epoch 선형 warm-up, 배치 4096, 초기 학습률 0.001, weight decay 0.01을 쓴다. ImageNet-1K 미세조정은 30 epoch, 배치 1024, 고정 학습률 $10^{-5}$, weight decay $10^{-8}$이다. 384² Swin-B는 ImageNet-1K 단독 학습의 84.5%에서 22K 사전학습 후 86.4%가 된다. 이는 비슷한 throughput(84.7 대 85.9 image/s)과 더 작은 FLOPs(47.0G 대 55.4G)에서 22K 사전학습 ViT-B/16의 84.0%보다 2.4%p 높은 값이다. Swin-L은 87.3%로 Swin-B의 86.4%보다 0.9%p 높다.

### COCO 검출·인스턴스 분할

COCO 2017(학습 118K, 검증 5K, test-dev 20K)에서 실험한다. 구성 요소 비교는 검증 세트에서, 시스템 수준 비교는 test-dev에서 수행한다. 백본 비교에는 mmdetection의 Cascade Mask R-CNN, ATSS, RepPoints v2, Sparse RCNN 네 프레임워크를 쓰고 학습 설정을 통일했다. 다중 스케일 학습은 짧은 변을 480~800, 긴 변을 최대 1333으로 맞춘다. 최적화는 AdamW(초기 학습률 0.0001, weight decay 0.05, 배치 16)와 3x 스케줄(36 epoch)이다. 비교할 때는 백본만 바꾸고 나머지 설정은 그대로 둔다.

원문 Table 2(a)는 네 프레임워크에서 ResNet-50(R-50)과 Swin-T를 비교한다.

| 프레임워크 | 백본 | box AP | #param. | FLOPs | FPS |
|---|---|---|---|---|---|
| Cascade Mask R-CNN | R-50 | 46.3 | 82M | 739G | 18.0 |
| Cascade Mask R-CNN | Swin-T | 50.5 | 86M | 745G | 15.3 |
| ATSS | R-50 | 43.5 | 32M | 205G | 28.3 |
| ATSS | Swin-T | 47.2 | 36M | 215G | 22.3 |
| RepPointsV2 | R-50 | 46.5 | 42M | 274G | 13.6 |
| RepPointsV2 | Swin-T | 50.0 | 45M | 283G | 12.0 |
| Sparse R-CNN | R-50 | 44.5 | 106M | 166G | 21.0 |
| Sparse R-CNN | Swin-T | 47.9 | 110M | 172G | 18.4 |

논문은 Swin-T가 네 프레임워크 모두에서 ResNet-50보다 box AP가 3.4~4.2 높고, 모델 크기·FLOPs·지연 시간은 약간 더 크다고 정리한다.

모델 규모를 키운 비교(원문 Table 2(b), Cascade Mask R-CNN)에서도 Swin이 앞선다. Swin-B는 51.9 box AP / 45.0 mask AP로, 모델 크기·FLOPs·지연 시간이 비슷한 ResNeXt101-64x4d의 48.3 / 41.7보다 3.6 / 3.3 높다. 개선된 HTC 프레임워크(HTC++)의 mini-val에서도 X101-64의 52.3 / 46.0 대비 Swin-B가 56.4 / 49.1로 4.1 / 3.1 높다.

DeiT-S는 디컨볼루션 층으로 계층형 특징을 만들어 붙였다. 이 DeiT-S 대비 Swin-T는 비슷한 모델 크기(86M 대 80M)에서 box AP가 48.0에서 50.5로 2.5, mask AP가 41.4에서 43.7로 2.3 높고, 속도도 10.4에서 15.3 FPS로 빠르다. 저자들은 DeiT의 낮은 추론 속도가 주로 입력 이미지 크기에 대한 이차 복잡도 때문이라고 설명한다.

시스템 수준 비교(원문 Table 2(c))에는 HTC++를 쓴다. HTC++는 HTC에 instaboost, 더 강한 다중 스케일 학습, 6x 스케줄(72 epoch), soft-NMS를 더한 설정이며, 백본은 ImageNet-22K 사전학습 가중치로 초기화한다. 여기에 다중 스케일 테스트(표의 * 표시)까지 적용한 Swin-L은 test-dev에서 58.7 box AP / 51.1 mask AP를 얻는다. 이는 외부 데이터를 쓰지 않은 Copy-paste[23]의 56.0 box AP보다 2.7, DetectoRS*[42]의 48.5 mask AP보다 2.6 높은 값이다. 표의 표기로는 Copy-paste 행에 * 표시가 없고, * 없이 같은 Swin-L(HTC++)은 test-dev 57.7 / 50.2를 얻는다. 따라서 box AP 2.7 차이는 테스트 방식이 다른 두 행을 비교한 값이다. Swin 쪽 결과는 HTC++ 설정과 ImageNet-22K 사전학습을 함께 쓴 결과이므로, 백본만의 효과는 프레임워크와 학습 설정을 고정한 Table 2(a)·(b)에서 읽는 편이 정확하다.

### ADE20K 의미 분할

ADE20K는 150개 의미 범주, 총 25K장(학습 20K, 검증 2K, 테스트 3K)의 데이터셋이다. 기본 프레임워크로는 mmseg의 UperNet[63]을 쓴다. Swin-S는 계산 비용이 비슷한 DeiT-S(1038G 대 1099G FLOPs)보다 49.3 대 44.0으로 5.3 mIoU 높다. 원문 Table 3에서 Swin-S의 49.3은 UperNet+ResNet-101의 44.9보다 4.4, DLab.v3+ +ResNeSt-101의 46.9보다 2.4 높고, 이는 논문이 ResNet-101·ResNeSt-101 대비로 보고한 차이와 같다. ImageNet-22K로 사전학습한 Swin-L은 val 53.5 mIoU로, 이전 최고였던 SETR[73] (50.3, 역시 22K 사전학습)보다 3.2 높다. 파라미터는 SETR이 308M으로 Swin-L의 234M보다 많다. test 점수는 Swin-L 62.8, SETR 61.7이다. 다만 UperNet+Swin-L은 3230G FLOPs, 6.2 FPS로, Table 3에서 FLOPs와 FPS가 기재된 행 가운데 가장 무겁고 느린 설정이다.

## 선형 복잡도와 측정 속도가 성립하는 범위

식 (2)가 보이는 선형성은 창 크기 $M$을 고정했을 때 SoftMax를 뺀 연산량이 토큰 수에 비례한다는 뜻이고, 실제 속도는 이 식과 별개로 구현에 좌우된다. 앞의 Table 2(a) 발췌에서 Swin-T의 FPS는 네 프레임워크 모두 ResNet-50보다 낮다. 추론 속도에 대해 저자들은 ResNe(X)t가 고도로 최적화된 cuDNN 함수로 만들어진 반면, Swin은 모두 잘 최적화되어 있지는 않은 PyTorch 기본 함수로 구현되었다는 차이를 짚는다. 커널 수준 최적화는 이 논문의 범위 밖이라고 밝힌다. 따라서 Table 5에서 이동 창이 슬라이딩 창보다 빠르다는 결과도, 저자들이 V100에서 해당 구현들을 측정해 비교한 결과로 읽어야 한다.

본문에서 보고한 실험은 ImageNet-1K 분류, COCO 검출·인스턴스 분할, ADE20K 의미 분할의 세 비전 과제다. 저자들은 서론과 결론에서 비전과 언어를 같은 구조로 모델링하면 두 분야 모두에 이롭다는 믿음을 밝히고, Swin의 성능이 그 방향을 북돋기를 기대한다. 이 기대 자체는 이 논문의 실험으로 검증되지 않는다.
