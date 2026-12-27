---
title: "Exploring Plain Vision Transformer Backbones for Object Detection"
seo_title: "ViTDet 논문 리뷰: 평범한 ViT를 객체 검출 백본으로 쓰기"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/exploring-plain-vision-transformer-backbones-for/
categories:
  - AI
  - Paper Review
tags: [paper-review, object-detection, vision-transformer, window-attention, mae]
description: "계층 구조 없는 원래 ViT를 그대로 검출 백본으로 쓰는 ViTDet 논문을 정리한다. 마지막 1/16 맵에서 만든 단순 특징 피라미드와 소수의 전파 블록을 더한 창 어텐션을 파인튜닝 단계에서만 넣는 설계와, 이를 뒷받침하는 COCO·LVIS 실험을 조건과 함께 읽는다."
related: [beit-bert-pre-training-of-image-transformers, deep-residual-learning, bert-pre-training-of-deep-bidirectional-transfor]
paper:
  authors: "Yanghao Li, Hanzi Mao, Ross Girshick, Kaiming He"
  venue: "ECCV 2022"
  institutions: ["Meta AI"]
  notable_authors: ["Ross Girshick", "Kaiming He"]
  code: "https://github.com/facebookresearch/detectron2/tree/main/projects/ViTDet"
---

이 논문은 계층 구조가 없는 원래의 [Vision Transformer](/posts/image-is-worth-16x16-words-transformers-for-imag/)(ViT)를 객체 검출(object detection) 백본(backbone)으로 그대로 쓸 수 있는지 검증한다. 사전학습 구조는 그대로 두고, 검출을 위한 조정은 모두 파인튜닝 단계에서 넣는다. 핵심 조정은 두 가지다. 하나는 마지막 1/16 특징 맵에서 만드는 단순 특징 피라미드이고, 다른 하나는 shift 없는 창 어텐션(window attention)과 소수의 창 간 전파 블록이다. 이 검출기 ViTDet은 ImageNet-1K(IN-1K)에서 레이블 없이 마스크 오토인코더(Masked Autoencoder, MAE)로 사전학습한 ViT-H로 COCO multi-scale test APbox 61.3을 보고한다. 이 수치는 Cascade Mask R-CNN 프레임워크에서 파인튜닝 때 백본에 넣은 상대 위치 편향(relative position bias), soft-NMS, 1280 입력을 함께 쓴 시스템 수준 설정의 결과이고, MAE 사전학습의 효과도 함께 들어 있다. 따라서 두 핵심 조정의 효과를 따로 본 ablation과는 구분해서 읽어야 한다.

## 계층형 백본과 FPN을 전제로 굳어진 검출기 구조

현대 객체 검출기는 두 부분으로 나뉜다. 하나는 검출 과제와 무관한 백본이고, 다른 하나는 검출 특화 사전지식을 담은 넥(neck)·헤드(head)다. 넥·헤드에는 RoI 연산, RPN·앵커(anchor), 특징 피라미드 네트워크(Feature Pyramid Network, FPN) 같은 구성 요소가 들어간다. 논문은 두 부분이 분리되어 있었기 때문에 범용 백본과 검출 전용 모듈이 각자 발전할 수 있었다고 본다. 그러나 백본은 오랫동안 ConvNet식 다중 스케일·계층 구조였다. 그래서 여러 크기의 물체를 다루는 넥·헤드 설계, 대표적으로 FPN이 이 계층 구조를 전제로 만들어졌다.

원래 ViT는 처음부터 끝까지 한 스케일의 특징 맵을 유지하는 평탄한(plain) 구조다. 이 구조를 검출에 쓰려면 두 질문에 답해야 한다. 첫째, 사전학습된 평탄한 백본으로 여러 스케일의 물체를 어떻게 다룰 것인가. 둘째, 고해상도 검출 입력에서 ViT가 지나치게 비효율적이지 않은가. Swin, MViT, PVT, PiT 같은 계층형 [Transformer](/posts/attention-is-all-you-need/)는 백본에 계층 구조를 다시 넣는 방식으로 답했다. 이들은 합성곱·풀링·슬라이딩 창 같은 평행이동 등변(translation-equivariant) 사전지식도 함께 들여왔기 때문에 ConvNet 기반 검출기 설계를 물려받을 수 있다. 이 논문은 반대로 평탄한 백본만 쓰는 방향을 택한다. 검출을 위한 조정은 파인튜닝 단계로 한정해, 사전학습 설계를 검출의 요구와 분리하려 한다. 논문에서 백본은 사전학습에서 물려받을 수 있는 구성 요소를 가리키고, 평탄은 비계층·단일 스케일이라는 성질을 가리킨다.

논문이 드는 가장 최근의 평탄한 백본 검출 연구는 검출용 단일 스케일 Transformer인 UViT다. UViT는 평탄한 ViT 백본의 폭·깊이·입력 해상도를 검출 지표로 분석했고, 고해상도 입력을 위해 점진적 창 어텐션 전략을 제안했다. 다만 UViT는 사전학습 단계에서 구조를 바꾼다. ViTDet은 검출을 미리 고려하지 않은 원래 ViT 구조를 대상으로 한다는 점에서 다르다. 또 UViT는 검출 헤드에 단일 스케일 맵을 넣지만, ViTDet은 단일 스케일 백본 위에 피라미드를 쌓는다. 논문은 검출기 전체가 단일 스케일일 필요는 없다고 본다. UViT도 Cascade Mask R-CNN 기반이라 RPN·RoIAlign 같은 다중 스케일 사전지식을 이미 갖고 있다는 점도 지적한다. Trident Networks와 YOLOF도 단일 스케일 특징 맵을 다시 다뤘지만, 이들은 계층형 백본에서 꺼낸 한 스케일을 쓴다.

평탄한 백본을 택하는 근거로 논문은 데이터 양의 비대칭을 든다. 백본처럼 과제와 무관한 부분은 ImageNet 같은 비검출 데이터로 대규모 학습이나 자기지도(self-supervised) 학습을 할 수 있다. 따라서 귀납적 편향(inductive bias)을 줄여도 된다. 반면 데이터가 상대적으로 적은 검출 전용 구성 요소는 편향의 도움을 계속 받을 수 있다. 원래 ViT 논문은 평행이동 등변성에 대한 편향을 줄였다. 이 논문은 백본에서 스케일 등변성(scale equivariance)에 대한 편향을 줄이거나 없애고, 평탄한 백본이 이를 데이터에서 배운다는 가설을 세운다. 헤드의 편향까지 줄이는 일은 범위 밖에 둔다. 논문은 [DETR](/posts/end-to-end-object-detection-with-transformers/)처럼 편향이 적은 헤드가 학습하기 어렵고 여전히 검출 사전지식의 덕을 본다고 지적한다. 목표가 실현 가능성을 보이는 것이므로, 헤드로는 표준 Mask R-CNN과 그 확장을 쓴다.

![계층형 백본과 FPN을 쓰는 검출기, 평탄한 백본과 단순 특징 피라미드를 쓰는 검출기의 비교](/assets/img/posts/exploring-plain-vision-transformer-backbones-for/figure1.png){: w="700" }
_그림 1. 왼쪽은 계층형 백본의 단계별 맵(1/4~1/32)에 FPN을 붙인 구조, 오른쪽은 백본 전체가 1/16 해상도를 유지하는 평탄한 백본의 마지막 맵 하나에서 네 스케일(1/32~1/4)을 병렬로 만드는 ViTDet 구조다. 갈색은 백본, 회청색은 넥·헤드다._

## 1/16 맵 하나에서 병렬로 갈라지는 단순 특징 피라미드

계층형 백본에서 FPN의 동기는 앞 단계의 고해상도 특징과 뒤 단계의 더 강한 특징을 결합하는 데 있다. FPN은 이 결합을 top-down 경로와 lateral 연결로 구현한다. 평탄한 백본에서는 모든 블록의 특징 맵 해상도가 같으므로 이 동기의 전제가 성립하지 않는다. ViTDet은 백본의 마지막 특징 맵 하나만 쓴다. 논문은 이 맵이 가장 강한 특징을 가질 것으로 본다. 이 맵 위에 컨볼루션 또는 디컨볼루션(deconvolution)을 병렬로 적용해 다중 스케일 맵을 만든다. ViT 기본 특징 맵의 스케일은 1/16(stride 16)이다. 논문이 나열한 연산 stride와 출력 스케일의 대응을 한 식으로 쓰면 다음과 같다.

$$
\frac{1}{16}\cdot\frac{1}{r},\qquad r\in\left\{2,\ 1,\ \tfrac12,\ \tfrac14\right\}\ \Longrightarrow\ \left\{\tfrac{1}{32},\ \tfrac{1}{16},\ \tfrac18,\ \tfrac14\right\}
$$

$r$은 각 갈래 연산의 stride이고, 1보다 작은 분수이면 디컨볼루션을 뜻한다. 따라서 1/8 맵과 1/4 맵은 1/16 맵을 각각 2배, 4배로 업샘플링한 결과다. 논문은 이 구조를 단순 특징 피라미드(simple feature pyramid)라고 부른다.

한 맵에서 여러 스케일을 만든다는 점은 SSD와 닮았다. 차이는 입력 맵에 있다. SSD는 더 얕은 층의 맵을 꺼내 쓰고, ViTDet은 깊고 해상도가 낮은 맵을 업샘플링한다. 계층형 백본에서는 이런 업샘플링을 lateral 연결이 돕는 경우가 많다. 논문은 평탄한 ViT에서는 lateral 연결 없이 디컨볼루션만으로 충분하다는 것을 실험으로 보이고, 그 이유를 두 가지로 추정한다. 첫째, ViT는 위치 임베딩(positional embedding)으로 위치를 부호화할 수 있다. 둘째, 고차원 패치 임베딩이 정보를 반드시 버리는 것은 아니다. 둘째 근거에 대해 각주는 16×16 패치와 3개 색 채널을 기준으로 설명한다. 은닉 차원이 768 이상(ViT-B 이상)이면 필요할 때 패치의 정보를 모두 보존할 수 있다는 것이다.

비교 대상으로 평탄한 백본 위에 FPN 변형 두 가지를 만든다. (a)는 백본을 인위적으로 여러 단계로 나눠 계층형 백본의 단계를 흉내 내고, 그 위에 top-down·lateral 연결을 붙인다. (b)는 같은 연결 구조를 쓰되, 나눈 단계 대신 마지막 맵만 입력으로 쓴다. 세 구조 모두 스케일이 바뀌는 곳에서는 stride가 있는 컨볼루션·디컨볼루션을 쓴다. 따라서 세 구조의 차이는 단계 분할과 top-down·lateral 연결의 유무에 있다. 각주에 따르면 논문에서 FPN은 원래 FPN 논문의 구체적인 구조를 가리킨다. 네트워크 안에서 특징 피라미드를 만든다는 넓은 취지는 단순 피라미드도 따른다.

![평탄한 백본 위에 특징 피라미드를 만드는 세 가지 방식](/assets/img/posts/exploring-plain-vision-transformer-backbones-for/figure2.png){: w="700" }
_그림 2. 왼쪽부터 (a) 백본을 인위적으로 단계로 나눈 FPN, (b) 마지막 맵만 쓰는 FPN, (c) top-down 연결 없이 마지막 맵에서 병렬로 갈라지는 단순 특징 피라미드. 뒤의 Table 1에서 (a)~(c) 행과 대응한다._

본문 방법 절은 갈래마다 stride만 규정한다. 아래 의사코드도 갈래 구조와 stride만 나타내며, 채널 수·정규화·활성화 같은 갈래 내부 구성은 담지 않는다.

```python
# 의사코드: conv/deconv는 stride만 지정한 개념 연산이다
# F: ViT 마지막 블록의 출력, 스케일 1/16 (H/16 × W/16 격자)
def simple_feature_pyramid(F):
    P32 = conv(F, stride=2)          # 1/32
    P16 = conv(F, stride=1)          # 1/16
    P8  = deconv(F, upsample=2)      # stride 1/2 → 1/8
    P4  = deconv(F, upsample=4)      # stride 1/4 → 1/4
    # 네 갈래는 F에서 병렬로 갈라지며, 갈래끼리 더하거나 이어 붙이지 않는다
    return [P4, P8, P16, P32]        # RPN·RoI 헤드가 스케일별 레벨로 사용
```

## 사전학습 때의 전역 어텐션을 14×14 창으로 나누는 백본 조정

검출기는 고해상도 입력에서 이득을 본다. 하지만 백본 전체에서 전역 자기어텐션(global self-attention)을 계산하면 메모리 부담이 지나치게 크고 속도가 느리다. Swin과 MViT는 사전학습 단계부터 어텐션 계산 방식을 바꾸는 쪽을 택했다. ViTDet은 전역 자기어텐션으로 사전학습한 백본을 파인튜닝 단계에서 고해상도 입력에 맞게 고치는 상황을 다룬다.

파인튜닝 중에는 고해상도 특징 맵을 겹치지 않는 규칙적인 창으로 나누고, 각 창 안에서만 자기어텐션을 계산한다. 원래 Transformer 논문에서 restricted self-attention이라고 부른 형태다. 창 크기의 기본값은 사전학습 특징 맵 크기인 14×14다. 따라서 창 하나의 어텐션이 다루는 토큰 배치는 사전학습 때 전역 어텐션이 다루던 맵과 같은 크기가 된다. Swin과 달리 층마다 창을 shift하지 않는다.

창 사이의 정보 전달은 소수의 블록이 맡으며, 기본값은 4개다. 사전학습된 블록을 4개 부분집합으로 균등하게 나누고, 각 부분집합의 마지막 위치에서 전파를 수행한다. 24블록인 ViT-L이라면 부분집합마다 6블록이다. 전파 방식은 두 가지다.

- 전역 전파(global propagation): 각 부분집합의 마지막 블록에서 창 어텐션 대신 전역 자기어텐션을 계산한다. 블록을 새로 추가하지 않고, 전역 블록 수가 적어 메모리와 계산량이 감당 가능한 수준에 머문다. MViTv2가 FPN과 함께 쓴 hybrid window attention과 비슷하다.
- 합성곱 전파(convolutional propagation): 각 부분집합 뒤에 합성곱 블록을 하나씩 추가한다. 이 블록은 하나 이상의 합성곱과 항등 지름길(identity shortcut)로 이루어진 잔차 블록이다.

합성곱 전파 블록의 출력을 잔차 형태로 쓰면 다음과 같다.

$$
\mathbf{y} = \mathbf{x} + \mathcal{F}(\mathbf{x})
$$

$\mathbf{x}$는 블록 입력, $\mathcal{F}$는 블록 안의 합성곱 경로다. 논문은 $\mathcal{F}$의 마지막 층을 0으로 초기화한다. 그러면 학습을 시작하는 시점에 $\mathcal{F}(\mathbf{x}) = 0$이고 $\mathbf{y} = \mathbf{x}$가 된다. 이 블록을 사전학습된 백본의 어느 위치에 끼워 넣어도, 파인튜닝 시작 시점의 백본 출력은 끼워 넣기 전과 같다. 논문은 이 성질을 근거로, 사전학습 백본의 초기 상태를 깨지 않고 어디에든 블록을 넣을 수 있다고 설명한다.

```python
# 의사코드: blk(x, attention=...)은 사전학습된 ViT 블록 하나를 지정한 어텐션 범위로 실행하는 개념 연산
# blocks: 사전학습된 ViT 블록 리스트 (ViT-L이면 24개 → 부분집합당 6개)
def adapted_backbone(x, blocks, mode):            # mode: "global" | "conv"
    k = len(blocks) // 4                           # 4개 부분집합으로 균등 분할
    for i, blk in enumerate(blocks):
        end_of_subset = (i + 1) % k == 0
        if mode == "global" and end_of_subset:
            x = blk(x, attention="global")         # 부분집합 마지막 블록만 전역 어텐션
        else:
            x = blk(x, attention="window")         # 비중첩 창, 기본 14×14, shift 없음
        if mode == "conv" and end_of_subset:
            x = x + conv_branch[i // k](x)         # 추가 잔차 블록, 마지막 층 0 초기화
    return x                                       # 스케일 1/16 맵 → 단순 특징 피라미드 입력
```

입력이 1024×1024이고 패치 크기가 16이면 백본 특징 맵은 한 변이 64(1024/16) 토큰이고, 64는 14로 나누어떨어지지 않는다. 방법 절은 이 경계의 처리 방식을 따로 기술하지 않으므로, 위 의사코드는 맵이 창 크기로 나누어떨어지는 경우만 나타낸다.

## COCO ablation: lateral 연결을 빼도 유지되는 피라미드 이득

백본은 vanilla ViT-B, ViT-L, ViT-H이고, 모두 패치 크기 16(특징 맵 스케일 1/16)을 쓴다. 헤드는 Mask R-CNN 또는 Cascade Mask R-CNN이다. 입력은 1024×1024이며, 학습 중에는 large-scale jittering을 적용한다. 논문은 이 강한 정규화 때문에 COCO에서 최대 100 epoch까지 파인튜닝한다고 밝힌다. 최적화기는 AdamW이고, 하이퍼파라미터는 기준 버전으로 탐색한다. ablation은 COCO train2017에서 학습하고 val2017에서 평가한다. 지표는 바운딩 박스 검출의 APbox와 인스턴스 분할(instance segmentation)의 APmask다. 기본 구성은 단순 특징 피라미드, 균등하게 배치한 전역 전파 블록 4개, 그리고 IN-1K에서 레이블 없이 학습한 MAE 초기화다. 이 절의 ablation에는 상대 위치 편향을 쓰지 않는다.

| pyramid design | ViT-B APbox | ViT-B APmask | ViT-L APbox | ViT-L APmask |
|---|---|---|---|---|
| no feature pyramid | 47.8 | 42.5 | 51.2 | 45.4 |
| (a) FPN, 4-stage | 50.3 (+2.5) | 44.9 (+2.4) | 54.4 (+3.2) | 48.4 (+3.0) |
| (b) FPN, last-map | 50.9 (+3.1) | 45.3 (+2.8) | 54.6 (+3.4) | 48.5 (+3.1) |
| (c) simple feature pyramid | 51.2 (+3.4) | 45.5 (+3.0) | 54.6 (+3.4) | 48.6 (+3.2) |

_Table 1. Mask R-CNN, COCO. 괄호는 피라미드 없는 기준선 대비 차이(원문 표기)._

기준선은 피라미드 없이 RPN과 RoI 헤드를 1/16 맵 하나에 붙인 구성으로, FPN 이전의 Faster R-CNN에 가깝다. 단일 스케일 맵을 쓴다고 검출기가 단일 스케일이 되는 것은 아니다. RPN 앵커와 RoI 영역은 이미 여러 스케일을 갖는다. 그런데도 세 피라미드 모두 기준선보다 높고, 논문은 그 폭을 최대 3.4포인트로 적는다. 계층형 백본에서 FPN 논문이 관찰한 결과와 같은 방향이다.

FPN을 흉내 낸 두 변형은 단순 피라미드보다 낫지 않다. ViT-B의 APbox는 (a) 50.3, (b) 50.9, (c) 51.2이고, ViT-L에서는 54.4, 54.6, 54.6이다. 논문은 원래 FPN이 저해상도의 강한 맵과 고해상도의 약한 맵을 결합하려는 동기에서 나왔다는 점을 근거로 든다. 고해상도 맵이 없는 평탄한 백본에서는 이 전제가 사라지므로 단순 피라미드로 충분하다는 설명이다.

더 극단적인 변형도 시험한다. 디컨볼루션으로 가장 촘촘한 1/4 맵 하나만 만들고, 나머지 1/8, 1/16, 1/32 맵은 이 맵에서 strided average pooling으로 병렬 서브샘플링한다. 스케일 비로 따지면 pooling stride는 각각 2, 4, 8이다. 스케일마다 따로 두는 파라미터가 전혀 없지만, ViT-L에서 54.5 AP를 얻어 피라미드 없는 기준선보다 3.3 높다. 단순 피라미드의 54.6과 거의 같은 수준이다. 모든 피라미드 변형에서 RPN 앵커와 RoI 영역은 FPN과 같은 방식으로 크기에 따라 해당 피라미드 레벨에 배정된다. 논문은 top-down·lateral 연결이 아니라 이 명시적인 스케일 등변 배정이 피라미드 이득의 주된 원인이라는 가설을 낸다. 이 해석에 따르면, 피라미드에서 유지해야 할 것은 레벨 간 연결 구조보다 레벨 배정 규칙이다.

## 창 간 전파: 블록 종류보다 위치가 결과를 가른 ablation

Table 2의 조건은 ViT-L, Mask R-CNN, COCO다. 전파 방식이 바꾸지 않는 블록은 모두 창 어텐션을 쓴다. 논문은 ViT-B에서도 관찰이 비슷하다고 하며 부록을 가리킨다. 네 하위 표의 기준선(none)은 모두 52.9 / 47.2로 같으므로 한 행으로 합쳤다.

| 비교 축 | 설정 | APbox | APmask |
|---|---|---|---|
| 기준선 | none (창 어텐션만) | 52.9 | 47.2 |
| (a) 전파 방식 | 4 global blocks | 54.6 (+1.7) | 48.6 (+1.4) |
| | 4 conv blocks | 54.8 (+1.9) | 48.8 (+1.6) |
| | shifted win. | 54.0 (+1.1) | 47.9 (+0.7) |
| (b) conv 블록 종류 (4개) | naïve (3×3 하나) | 54.3 (+1.4) | 48.3 (+1.1) |
| | basic (3×3 두 개) | 54.8 (+1.9) | 48.8 (+1.6) |
| | bottleneck (1×1→3×3→1×1) | 54.6 (+1.7) | 48.6 (+1.4) |
| (c) global 블록 위치 | first 4 blocks | 52.9 (+0.0) | 47.1 (–0.1) |
| | last 4 blocks | 54.3 (+1.4) | 48.3 (+1.1) |
| | evenly 4 blocks | 54.6 (+1.7) | 48.6 (+1.4) |
| (d) global 블록 수 | 2 | 54.4 (+1.5) | 48.5 (+1.3) |
| | 4 | 54.6 (+1.7) | 48.6 (+1.4) |
| | 24† | 55.1 (+2.2) | 48.9 (+1.7) |

_Table 2. ViT-L, Mask R-CNN, COCO. †: 메모리 최적화가 필요하다._

전파가 전혀 없는 기준선 52.9도 낮은 수치가 아니다. 논문은 백본 뒤의 단순 특징 피라미드, RPN, RoI 헤드가 창 사이의 통신을 일부 만들어 내기 때문이라고 설명한다.

(a)에서 전역 전파와 합성곱 전파는 기준선보다 각각 1.7, 1.9 높다. shifted window 행은 Swin의 방식 중 한 블록 걸러 창 격자를 창 크기의 절반만큼 옮기는 부분만 떼어 와, 평탄한 ViT에 파인튜닝 단계에서만 적용한 것이다. 따라서 Swin 구조 자체와 비교한 결과가 아니다. 이 변형도 1.1 오르지만 두 전파 방식보다는 낮다.

(b)에서 블록 구조에 따른 차이는 작다. 세 종류 모두 기준선보다 높고, APbox는 54.3~54.8 범위에 있다. 합성곱은 국소 연산인데도 전역 전파와 비슷하게 작동한다. 논문은 수용 영역(receptive field)이 인접한 두 창에 걸치기만 하면 된다고 설명한다. 합성곱이 두 창의 경계를 잇고, 이어지는 블록에서 각 창 안의 자기어텐션이 그 정보를 창 전체로 퍼뜨리므로 원리상 두 창의 모든 화소가 연결된다.

(c)에서는 위치가 결과를 크게 바꾼다. 전역 블록 4개를 앞쪽 4블록에 두면 APbox가 52.9로 기준선과 같다. 이 배치에서는 그 뒤의 블록에서 창 사이 전파가 전혀 일어나지 않는다. 마지막 4블록에 두면 54.3으로 균등 배치의 54.6에 가깝다. 논문은 이 결과를 원래 ViT 논문의 관찰과 연결한다. ViT는 뒤쪽 블록일수록 더 먼 거리에 주의를 두고, 앞쪽 블록에서는 더 국소적으로 작동한다는 관찰이다. 구현에서 전파 블록을 배치할 때는 앞쪽에 몰지 않아야 한다는 점이 이 표에서 직접 따라 나온다.

(d)에서 전역 블록 2개만으로도 54.4를 얻어 기준선보다 분명히 높다. 24블록 모두 전역 어텐션을 쓰면 55.1로, 기본값 4블록의 54.6보다 0.5포인트 높다. 그러나 이 변형은 학습에 메모리 체크포인팅(memory checkpointing) 같은 특수한 메모리 최적화가 필요하고, 논문은 이 요구 때문에 ViT-H 같은 더 큰 모델로의 확장이 비실용적이라고 본다.

비용은 Table 3에 정리되어 있다. 백본은 ViT-L이다. 학습 메모리는 배치 크기 1에서 GPU당, 테스트 시간은 A100 GPU에서 이미지당 측정했다.

| prop. strategy | APbox | # params | train mem | test time |
|---|---|---|---|---|
| none | 52.9 | 1.00× (331M) | 1.00× (14.6G) | 1.00× (88ms) |
| 4 conv (bottleneck) | 54.6 (+1.7) | 1.04× | 1.05× | 1.04× |
| 4 global | 54.6 (+1.7) | 1.00× | 1.39× | 1.16× |
| 24 global | 55.1 (+2.2) | 1.00× | 3.34×† | 1.86× |

_Table 3. †: 3.34×(49G)는 같은 학습 구현을 쓸 수 있다고 가정한 추정치다. 실제로는 특수한 메모리 최적화가 필요하고, 그 결과 학습이 기준선보다 2.2배 느려진다._

이 표의 합성곱 전파 행은 bottleneck 블록이며, Table 2 (b)의 bottleneck 행과 같은 54.6이다. 합성곱 전파는 메모리와 시간을 5% 이하로 늘리고 파라미터를 4% 늘린다. 전역 전파 4블록은 파라미터 수를 바꾸지 않는 대신 학습 메모리 1.39×, 테스트 시간 1.16×를 쓴다. 두 방식의 APbox가 54.6으로 같으므로, 이 표의 수치로는 파라미터 수를 고정해야 하면 전역 전파가, 학습 메모리와 지연 시간이 제약이면 합성곱 전파가 맞는다. 논문은 합성곱 전파를 가장 실용적인 방식으로 꼽는다. 24블록 전역 어텐션은 APbox 55.1을 얻는 대신 학습 메모리 3.34×, 테스트 시간 1.86×를 쓰며, 논문은 이 구성을 실용적이지 않다고 정리한다.

## 지도 사전학습과 MAE 사전학습이 갈린 Table 4

| pre-train | ViT-B APbox | ViT-B APmask | ViT-L APbox | ViT-L APmask |
|---|---|---|---|---|
| none (random init.) | 48.1 | 42.6 | 50.0 | 44.2 |
| IN-1K, supervised | 47.6 (–0.5) | 42.4 (–0.2) | 49.6 (–0.4) | 43.8 (–0.4) |
| IN-21K, supervised | 47.8 (–0.3) | 42.6 (+0.0) | 50.6 (+0.6) | 44.8 (+0.6) |
| IN-1K, MAE | 51.2 (+3.1) | 45.5 (+2.9) | 54.6 (+4.6) | 48.6 (+4.4) |

_Table 4. Mask R-CNN, COCO. 괄호는 무작위 초기화 대비 차이(원문 표기)._

IN-1K 지도 사전학습은 무작위 초기화보다 조금 낮다. ViT-B는 48.1에서 47.6으로, ViT-L은 50.0에서 49.6으로 내려간다. 논문은 이 결과가 Copy-Paste 연구의 관찰과 비슷하다고 적는다. IN-21K 지도 사전학습은 ViT-L에서만 무작위 초기화보다 조금 높다(50.0에서 50.6으로). 반면 IN-1K MAE는 레이블 없이 APbox를 ViT-B에서 3.1, ViT-L에서 4.6 올린다.

논문의 가설은 다음과 같다. 귀납적 편향이 적은 vanilla ViT가 평행이동·스케일 등변 특징을 배우려면 더 큰 용량이 필요할 수 있다. 그런데 용량이 큰 모델은 과적합하기 쉽고, MAE 사전학습이 이 문제를 덜어 준다는 것이다. Table 4만으로는 이 인과를 분리할 수 없다. 표가 보여주는 것은, 같은 검출 설정에서 MAE 초기화가 지도 초기화와 무작위 초기화보다 높았다는 관찰이다.

계층형 백본에 MAE를 적용하는 문제는 좋은 학습 레시피를 찾아야 하므로 논문 범위 밖이다. 그래도 논문은 MViTv2에 MAE를 단순 확장해 적용한 결과를 하나 제시한다. MViTv2-L은 이 IN-1K MAE 사전학습에서 IN-21K 지도 사전학습보다 1.3 높다(APbox 54.9 대 53.6). 논문은 평탄한 백본에서 같은 차이가 4포인트라고 적으며, Table 4의 ViT-L 값(IN-21K 지도 50.6, MAE 54.6)이 이 차이에 해당한다. 이를 근거로 논문은 평탄한 백본이 MAE의 덕을 더 많이 보며, 스케일에 대한 편향 부족을 MAE의 자기지도 학습이 보완할 수 있다고 해석한다. 다만 두 차이는 서로 다른 설정에서 나왔다. MViTv2-L의 53.6은 상대 위치 편향을 쓰는 Table 5의 Mask R-CNN 값과 같고, ViT-L의 두 값은 상대 위치 편향이 없는 Table 4의 값이다. 논문도 서론에서 강한 결과의 일부가 MAE 사전학습의 효과일 수 있다고 인정한다.

## 같은 Mask R-CNN·Cascade 구현에서 Swin·MViTv2와 비교한 Table 5

계층형 백본과의 비교에서는 세부 구현 차이를 줄이기 위해 Swin과 MViTv2 백본을 같은 구현에 넣었다. 모든 백본에 같은 Mask R-CNN과 Cascade Mask R-CNN 구현을 쓰고, 계층형 백본에는 FPN을 붙이며, 하이퍼파라미터는 백본마다 따로 탐색한다. 이렇게 얻은 Swin 결과는 원 논문보다 높다. 예를 들어 IN-1K, Cascade Mask R-CNN 조건의 Swin-B는 공식 저장소에 APbox 51.9로 보고되었는데, 이 구현에서는 52.7이다. MViTv2 결과는 원 논문과 같거나 높다. Swin과 MViTv2가 상대 위치 편향을 쓰므로 ViT에도 파인튜닝 단계에서만 상대 위치 편향을 넣었다. 논문은 이 변경이 AP를 약 1포인트 올린다고 적는다.

| backbone | pre-train | Mask R-CNN APbox | Mask R-CNN APmask | Cascade Mask R-CNN APbox | Cascade Mask R-CNN APmask |
|---|---|---|---|---|---|
| *hierarchical-backbone detectors* | | | | | |
| Swin-B | 21K, sup | 51.4 | 45.4 | 54.0 | 46.5 |
| Swin-L | 21K, sup | 52.4 | 46.2 | 54.8 | 47.3 |
| MViTv2-B | 21K, sup | 53.1 | 47.4 | 55.6 | 48.1 |
| MViTv2-L | 21K, sup | 53.6 | 47.5 | 55.7 | 48.3 |
| MViTv2-H | 21K, sup | 54.1 | 47.7 | 55.8 | 48.3 |
| *plain-backbone detectors* | | | | | |
| ViT-B | 1K, MAE | 51.6 | 45.9 | 54.0 | 46.7 |
| ViT-L | 1K, MAE | 55.6 | 49.2 | 57.6 | 49.8 |
| ViT-H | 1K, MAE | 56.7 | 50.1 | 58.7 | 50.9 |

_Table 5. COCO. 모든 행을 같은 구현으로 직접 학습·평가했다._

평탄한 백본이 계층형 백본을 모두 앞서는 것은 L·H 크기에서다. B 크기에서는 Mask R-CNN APbox 기준으로 ViT-B 51.6이 Swin-B 51.4와 비슷하고 MViTv2-B 53.1보다 낮다. L 크기에서는 ViT-L 55.6이 MViTv2-L 53.6을 넘고, H 크기에서는 ViT-H 56.7이 MViTv2-H 54.1을 넘는다. 논문은 이 마지막 차이를 2.6으로 적는다. B에서 H로 갈 때 MViTv2는 53.1, 53.6, 54.1로 오르고, ViT는 51.6, 55.6, 56.7로 오른다. 논문은 이를 더 나은 스케일링 거동(scaling behavior)이라고 부른다.

그림 3은 같은 비교를 파라미터 수, FLOPs, 실제 테스트 시간 축에 놓는다. 오른쪽 그래프에서 ViT-H는 MViTv2-H보다 테스트 시간 축에서 왼쪽, APbox 축에서 위에 있다. 논문은 이를 근거로 평탄한 ViT의 실측 시간(wall-clock) 성능이 더 낫다고 하며, 블록 구조가 단순해 하드웨어 친화적이기 때문이라고 설명한다. 캡션은 Cascade Mask R-CNN과 one-stage 검출기 RetinaNet에서도 비슷한 경향이 보인다고 적는다.

![파라미터 수, FLOPs, 테스트 시간에 대한 APbox 트레이드오프](/assets/img/posts/exploring-plain-vision-transformer-backbones-for/figure3.png){: w="800" }
_그림 3. Mask R-CNN 기준 APbox를 파라미터 수(왼쪽), FLOPs(가운데), 실제 테스트 시간(오른쪽)에 대해 그린 그래프. 가로축은 모두 로그 스케일이다. ViT는 IN-1K MAE, Swin·MViTv2는 IN-1K/21K 지도 사전학습이다._

논문도 명시하듯 이 비교에는 백본 구조와 사전학습 방식이라는 두 요인이 섞여 있다. Table 5에서 ViT 행은 모두 IN-1K MAE이고, 계층형 행은 모두 IN-21K 지도 사전학습이다. 또 계층형 백본에는 Swin의 shifted window attention이나 MViT의 pooling attention처럼 개선된 자기어텐션 블록이 들어 있다. 논문은 이런 블록을 평탄한 백본에 적용하면 정확도와 파라미터 효율이 좋아질 수 있다고 본다. 그런 개선 없이도 경쟁력이 있다는 것이 논문의 입장이다.

> 같은 ViT-L·Mask R-CNN·IN-1K MAE 조합이라도 APbox가 Table 1·2·4에서는 54.6, Table 5에서는 55.6이다. Table 5부터는 상대 위치 편향을 파인튜닝에 넣고 하이퍼파라미터를 백본마다 따로 탐색했다. Table 6은 여기에 soft-NMS와 1280 입력을 더한다. 설정이 다르므로 표 사이의 수치를 직접 빼서 비교하면 안 된다.
{: .prompt-warning }

## soft-NMS·1280 입력을 더한 COCO·LVIS 시스템 수준 비교

시스템 수준 비교는 각 논문이 보고한 최고 결과와 나란히 놓는 비교라 쓰인 기법이 제각각이다. 논문도 완전히 통제된 비교는 일반적으로 불가능하다고 밝힌다. 조건을 맞추기 위해 경쟁 방법을 따라 두 가지를 바꾼다. 표의 모든 경쟁 방법이 쓰는 soft-NMS를 적용하고, 입력 크기를 1024에서 1280으로 키운다. 상대 위치 편향도 유지한다. 비교 대상은 ImageNet(1K 또는 21K)만 쓴 결과로 한정했고, 추가 데이터를 써서 더 높게 보고된 결과는 표에서 제외했다.

| method | framework | pre-train | single-scale APbox | single-scale APmask | multi-scale APbox | multi-scale APmask |
|---|---|---|---|---|---|---|
| *hierarchical-backbone detectors* | | | | | | |
| Swin-L | HTC++ | 21K, sup | 57.1 | 49.5 | 58.0 | 50.4 |
| MViTv2-L | Cascade | 21K, sup | 56.9 | 48.6 | 58.7 | 50.5 |
| MViTv2-H | Cascade | 21K, sup | 57.1 | 48.8 | 58.4 | 50.1 |
| CBNetV2† | HTC | 21K, sup | 59.1 | 51.0 | 59.6 | 51.8 |
| SwinV2-L | HTC++ | 21K, sup | 58.9 | 51.2 | 60.2 | 52.1 |
| *plain-backbone detectors* | | | | | | |
| UViT-S | Cascade | 1K, sup | 51.9 | 44.5 | - | - |
| UViT-B | Cascade | 1K, sup | 52.5 | 44.8 | - | - |
| ViTDet, ViT-B | Cascade | 1K, MAE | 56.0 | 48.0 | 57.3 | 49.4 |
| ViTDet, ViT-L | Cascade | 1K, MAE | 59.6 | 51.1 | 60.4 | 52.2 |
| ViTDet, ViT-H | Cascade | 1K, MAE | 60.4 | 52.0 | 61.3 | 53.1 |

_Table 6. COCO, 각 논문이 보고한 수치. Cascade는 Cascade Mask R-CNN, HTC는 Hybrid Task Cascade다. †: Swin-L 백본 두 개를 결합한다._

single-scale test에서 ViTDet ViT-H의 APbox 60.4는 표의 계층형 시스템 중 가장 높은 CBNetV2의 59.1보다 높다. multi-scale test의 61.3도 SwinV2-L의 60.2보다 높다. ViT-L도 single-scale APbox 59.6을 기록한다. 다만 행마다 프레임워크(Cascade 대 HTC·HTC++), 사전학습 데이터와 방식(IN-1K MAE 대 IN-21K 지도), 백본 수(CBNetV2는 Swin-L 두 개)가 다르다. 같은 평탄한 백본 계열인 UViT-B는 IN-1K 지도 사전학습으로 single-scale APbox 52.5다. 두 연구는 목표가 다르다. UViT는 검출에 맞는 새로운 평탄한 백본을 설계하려 하고, ViTDet은 원래 ViT를 포함한 범용 ViT 백본을 지원하려 한다.

LVIS는 1203개 클래스에 대해 약 2M개의 인스턴스 분할 주석을 담은 롱테일(long-tailed) 데이터셋이다. COCO와 달리 클래스 분포가 크게 불균형하고, 학습 예시가 10개 미만인 클래스도 많다. 설정은 COCO 시스템 비교와 같은 모델·학습 조건에 LVIS에서 흔히 쓰는 두 기법, 즉 federated loss와 repeat factor sampling을 더한 것이다. v1 train에서 100 epoch 파인튜닝하고 v1 val에서 평가하며, test-time augmentation은 쓰지 않는다.

| method | pre-train | APmask | APmask rare | APbox |
|---|---|---|---|---|
| *hierarchical-backbone detectors* | | | | |
| Copy-Paste, Eff-B7 FPN | none (random init) | 36.0 | 29.7 | 39.2 |
| Detic, Swin-B | 21K, sup; CLIP | 41.7 | 41.7 | - |
| competition winner 2021 baseline† | 21K, sup | 43.1 | 34.3 | - |
| competition winner 2021 full† | 21K, sup | 49.2 | 45.4 | - |
| *plain-backbone detectors* | | | | |
| ViTDet, ViT-L | 1K, MAE | 46.0 | 34.3 | 51.2 |
| ViTDet, ViT-H | 1K, MAE | 48.1 | 36.9 | 53.4 |

_Table 7. LVIS v1 val, 각 논문이 보고한 수치. †: Swin-L 백본 두 개를 결합한 CBNetV2를 쓴다. Detic은 사전학습된 CLIP 텍스트 임베딩을 쓴다._

ViTDet ViT-H의 APmask 48.1은 2021 대회 우승팀 baseline의 43.1보다 높다. 논문은 이 차이를 5.0포인트로 적는다. 그러나 우승팀 full 시스템의 49.2보다는 낮다. 희귀 클래스 APmask(rare)는 36.9로, full 시스템의 45.4와 [CLIP](/posts/transferable-visual-models-from-natural-language/) 텍스트 임베딩을 쓴 Detic의 41.7보다 낮다. 논문은 롱테일 문제를 범위 밖에 둔다. CLIP 텍스트 임베딩 같은 롱테일 전용 기법은 희귀 클래스 AP를 크게 올려 전체 AP도 높일 수 있으며, 이 방법과 직교하므로 함께 쓸 수 있다고 본다.

## 패치 16과 Mask R-CNN 계열 헤드 안에서 확인된 결론

모든 실험은 ViT-B, ViT-L, ViT-H에 같은 패치 크기 16을 쓴다. 각주는 stride를 바꾸면 스케일 분포가 달라지고 크기가 다른 물체마다 정확도 변화도 다르게 나타난다고 하며, 이 주제를 범위 밖에 둔다. 단순 특징 피라미드의 stride 집합 {2, 1, 1/2, 1/4}는 1/16 입력 맵을 전제로 한 값이다. 따라서 패치 크기가 다르면 같은 네 스케일을 얻기 위해 이 집합부터 다시 정해야 한다. 창 크기 기본값 14×14도 사전학습 특징 맵 크기를 따라 정해진 값이다.

백본에서는 스케일 편향을 덜어냈지만, 헤드는 여전히 다중 스케일 앵커를 쓰는 RPN과 여러 스케일의 영역을 다루는 RoI 헤드다. 피라미드 레벨 배정 규칙도 FPN의 것을 그대로 쓴다. 평탄한 백본이 스케일 등변성을 데이터에서 배운다는 주장은 논문이 가설로 제시한 것이다. 본문 실험은 COCO와 LVIS의 AP로 결과를 비교할 뿐, 백본 특징의 스케일 등변성을 따로 측정하지는 않는다. 헤드의 귀납적 편향을 더 줄이는 방향은 논문이 향후 과제로 남겼다.

결론에서 논문이 강조하는 것은 범용 백본과 과제별 설계의 독립성이다. 검출 사전지식을 파인튜닝 단계에만 넣으면, ConvNet 기반 연구에서는 유지되었지만 Transformer 기반 연구에서는 깨져 있던 이 독립성을 대체로 지킬 수 있다는 것이다. 서론에서는 같은 이유로 블록 설계, 자기지도 학습, 스케일링 같은 ViT 쪽의 발전을 계층 제약 없이 검출기에 가져올 수 있다고 설명한다. 논문은 자연어 처리에서 사전학습과 파인튜닝의 분리가 연구 공동체에 도움이 되었다는 점을 들며, 같은 분리가 비전 분야에도 이로울 것으로 기대한다.
