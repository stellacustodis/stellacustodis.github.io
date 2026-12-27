---
title: "Is Space-Time Attention All You Need for Video Understanding?"
seo_title: "TimeSformer 논문 리뷰: 비디오 시공간 어텐션의 학습 설정과 실험"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/is-space-time-attention-all-you-need-for-video-u/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-understanding, vision-transformer, action-recognition, attention]
description: "TimeSformer(ICML 2021) 보충자료를 정리한다. 학습·추론 레시피, I3D·SlowFast 비교군의 학습 조건, 모델 크기·패치 크기·어텐션 순서 소거 실험, Attention Rollout 시각화를 다룬다."
related: [videomamba-state-space-model-for-efficient-video, tokenlearner-adaptive-space-time-tokenization-fo]
paper:
  authors: "Gedas Bertasius, Heng Wang, Lorenzo Torresani"
  venue: "ICML 2021"
  presentation: "Spotlight"
  institutions: ["Facebook AI", "Dartmouth College"]
---

TimeSformer는 ViT 블록 안에서 시간 어텐션(temporal attention)과 공간 어텐션(spatial attention)을 차례로 적용해 영상을 분류하는 모델이다. 저자들은 이 구성을 분리형 시공간 어텐션(Divided Space-Time Attention)이라고 부른다. 이 글은 ICML 2021 논문 본문이 아니라 보충자료(Supplementary Materials)를 다룬다. 보충자료는 구현 세부(Implementation Details), 추가 소거 실험(Additional Ablations), 추가 정성 결과(Additional Qualitative Results)의 세 부분으로 이루어져 있고, 모델 수식과 주 결과표는 담고 있지 않다. 따라서 아래 내용은 재현에 필요한 학습·추론 조건과, 기본 구성을 기준으로 한 변형 실험의 서술 수치에 한정된다.

## ViT 어텐션 가중치로 초기화한 15 에폭 학습

구현은 PySlowFast(Fan et al., 2020)와 pytorch-image-models(Wightman, 2019) 패키지를 바탕으로 한다. 따로 언급하지 않으면 백본은 ViT의 "Base" 구성(Dosovitskiy et al., 2020)이다. 각 블록의 시간 어텐션 층과 공간 어텐션 층은 ViT에서 대응하는 어텐션 층의 가중치로 똑같이 초기화된다.

원문 표현은 "같은 가중치로 초기화한다(initialized with the same weights)"이다. 초기화라는 말대로 읽으면 두 층은 같은 값에서 출발하고 학습 중에는 각자 갱신된다. 구현에서 같은 모듈 객체를 두 자리에 넣으면 파라미터가 묶이는(weight tying) 다른 모델이 되므로, 이 해석을 따르려면 값을 복사해 독립된 층 두 개를 만들어야 한다.

```text
for 각 블록 b:
    W ← ViT에서 블록 b에 대응하는 어텐션 층의 가중치
    temporal_attn[b] ← copy(W)
    spatial_attn[b]  ← copy(W)
```

최적화 설정은 다음과 같다.

| 항목 | 값 |
|---|---|
| 학습 기간 | 15 에폭 |
| 학습률 | 초기 0.005, 11·14 에폭에서 각각 10으로 나눔 |
| 최적화 | 32개 GPU의 동기화 SGD(synchronized SGD) |
| 모멘텀 / 가중치 감쇠(weight decay) | 0.9 / 0.0001 |
| 배치 크기 | 16 |

배치 크기 16이 전체 배치인지 GPU당 배치인지는 원문만으로 정해지지 않는다. 전체 배치로 읽으면 GPU 수 32보다 작은 값이 된다. 학습률 0.005는 이 배치 크기와 함께 쓰인 값이므로, 재현할 때 어느 해석을 택하느냐에 따라 학습률과 실제 배치의 관계가 달라진다.

공간 증강은 영상의 짧은 변을 [256, 320] 구간의 무작위 값으로 리사이즈한 뒤 224×224 크롭을 무작위로 잘라내는 방식이다. 고해상도 변형인 TimeSformer-HR은 리사이즈 구간을 [448, 512]로, 크롭 크기를 448×448로 바꾼다. 시간 방향으로는 전체 길이 영상에서 1/32의 프레임 레이트(frame rate of 1/32)로 클립을 무작위 샘플링한다. 클립 하나에 들어가는 프레임 수는 보충자료에 나오지 않는다.

## 중앙 클립 1개와 공간 크롭 3개의 softmax 평균

추론에서는 논문 본문에서 설명한 대로 영상 중앙에서 시간 클립 하나만 뽑고, 다음 순서로 예측을 만든다.

1. 짧은 공간 변을 224픽셀(HR은 448)로 맞춘다.
2. 224×224(HR은 448×448) 크롭 세 개를 잘라낸다.
3. 크롭별 softmax 점수를 평균해 최종 예측을 낸다.

크롭을 여러 개 쓰는 목적은 클립 안의 더 넓은 공간 범위를 덮기 위해서라고 원문은 밝힌다. 3단계를 식으로 옮기면 아래와 같다.

$$
\hat{p} = \frac{1}{3}\sum_{k=1}^{3} \mathrm{softmax}(z_k)
$$

$z_k \in \mathbb{R}^C$는 $k$번째 크롭에 대한 softmax 이전 클래스 점수(로짓), $C$는 클래스 수, $\hat{p}$는 최종 예측에 쓰는 클래스 확률 벡터다. 이 식에서 평균은 확률 공간에서 이루어진다. 로짓을 먼저 평균한 뒤 softmax를 적용하는 $\mathrm{softmax}\big(\frac{1}{3}\sum_k z_k\big)$는 softmax가 비선형이므로 일반적으로 다른 값을 낸다. 원문 절차를 따르려면 크롭마다 softmax를 먼저 계산한 뒤 평균한다.

학습과 추론의 전처리를 나란히 놓으면, 물체가 입력에서 차지하는 픽셀 크기의 관계가 해상도 변형마다 다르다.

**기본 해상도.** 추론에서는 짧은 변과 크롭 변이 모두 224다. 따라서 각 크롭은 짧은 변 전체를 덮고, 세 크롭의 위치는 긴 변 방향으로만 달라질 수 있다. 학습에서는 짧은 변을 [256, 320]으로 맞춘 뒤 224를 잘라내므로 크롭이 짧은 변의 일부만 덮는다. 그래서 추론 입력의 물체는 학습 때보다 작은 픽셀 크기로 들어온다.

**TimeSformer-HR.** 학습 리사이즈 구간 [448, 512]의 하한이 크롭 변 448과 같다. 하한 값이 뽑히면 학습 크롭도 짧은 변 전체를 덮고, 물체 픽셀 크기가 추론과 같아진다. 따라서 HR에서는 추론 입력의 물체 크기가 학습 때보다 작거나 같다.

이 크기 차이가 정확도에 주는 영향은 보충자료에서 다루지 않는다.

## 원 논문 레시피로 학습한 I3D·SlowFast 비교군

비교 모델인 I3D(Carreira & Zisserman, 2017)와 SlowFast(Feichtenhofer et al., 2019)는 각 원 논문의 학습 프로토콜을 따른다. ImageNet 가중치로 초기화한 SlowFast는 I3D와 똑같은 프로토콜을 쓰고, 처음부터 학습하는 SlowFast는 원 저자들이 기술한 프로토콜을 쓴다. 세 설정 모두 Goyal et al.(2017a)의 선형 스케일링(linear scaling) 레시피를 적용한다.

| 항목 | TimeSformer | I3D, SlowFast(ImageNet 초기화) | SlowFast(scratch) |
|---|---|---|---|
| 초기화 | 시간·공간 어텐션을 ViT 어텐션 가중치로 | I3D는 2D ImageNet CNN, SlowFast는 ImageNet 가중치 | 처음부터 학습(from scratch) |
| 에폭 | 15 | 118 | 196 |
| 학습률 | 초기 0.005, 11·14 에폭에서 1/10 | 기본 0.01, 44·88 에폭에서 1/10 | 초기 0.1, cosine 스케줄, 처음 34 에폭은 0.01에서 시작하는 선형 웜업(warm-up) |
| 배치 크기 | 16 | 64 | 64 |
| 모멘텀 / 가중치 감쇠 | 0.9 / 0.0001 | 0.9 / 0.0001 | 0.9 / 0.0001 |
| 기타 | 32 GPU 동기화 SGD | 32 GPU 동기화 SGD | 최종 분류층 앞 dropout 0.5 |

이 조건표는 비교 결과를 읽을 때 두 요인을 구분하게 해 준다. 첫째는 출발점이다. TimeSformer는 ViT 어텐션 가중치에서, I3D는 2D ImageNet CNN에서 출발하므로 두 모델의 성능 차이에는 구조 차이와 초기화 차이가 함께 들어 있다. 둘째는 학습 비용이다. 에폭 수는 15, 118, 196으로 다르지만 배치 크기와 반복당 연산이 모델마다 다르므로 에폭 수만으로 학습 계산량을 비교할 수는 없다.

## Kinetics-400·600, Something-Something-V2, Diving-48의 분할 규모

평가에 쓰는 네 데이터셋의 규모는 다음과 같고, 네 데이터셋 모두 주 지표는 표준 분류 정확도다.

| 데이터셋 | 학습 영상 | 평가 영상 | 클래스 |
|---|---|---|---|
| Kinetics-400 | 240K | 20K (validation) | 400개 사람 행동 |
| Kinetics-600 | 392K | 30K (validation) | 600개 행동 |
| Something-Something-V2 | 170K | 25K (validation) | 174개 행동 |
| Diving-48 | 16K | 3K (test) | 48개 세분화된 다이빙 동작 |

## Base ViT·패치 16·시간 우선 분리형 어텐션을 바꾼 다섯 가지 소거 실험

보충자료의 추가 소거 실험은 표 없이 본문 서술로만 보고된다. 기준 구성은 Base ViT 백본, 패치 크기 $P=16$, 시간 어텐션을 먼저 두는 분리형 어텐션이다. 아래 표의 정확도 변화는 원문 표기를 그대로 옮겼다.

| 변형 | 비교 기준 | 데이터셋 | 보고된 정확도 변화 |
|---|---|---|---|
| ViT "Large" | "Base" | Kinetics-400, Something-Something-V2 | 1% 낮음 |
| ViT "Small" | "Base" | 명시되지 않음 | 약 5% 낮음 |
| 패치 크기 $P=32$ | $P=16$ | 명시되지 않음 | 약 3% 낮음 |
| 공간 → 시간 순서 | 시간 → 공간 (분리형) | Kinetics-400, Something-Something-V2 | 0.5% 하락 |
| 병렬 시공간 셀프 어텐션(self-attention) | 분리형 | 명시되지 않음 | 0.4% 낮음 |

**모델 크기.** Base 구성은 이미 121M 파라미터다. 저자들은 Large가 더 낮게 나온 원인을 현재 데이터셋이 모델 용량을 더 늘릴 만큼 크지 않기 때문이라고 추측한다(suspect). 보충자료에는 데이터셋 규모를 바꿔 이 추측을 검증한 결과가 없고, Large에 맞춰 학습 설정을 따로 조정했는지도 적혀 있지 않다. 따라서 1% 하락을 용량 과잉 하나로 설명하기에는 보충자료의 근거가 부족하며, 이 실험 조건에서 확인되는 사실은 세 크기 중 Base가 가장 높았다는 것이다.

**패치 크기.** 저자들은 $P=32$에서 정확도가 떨어진 이유를 공간 세밀도(spatial granularity)가 줄어든 탓으로 추정한다(conjecture). 반대로 $P$가 16보다 작은 모델은 계산 비용이 훨씬 크다는 이유로 학습하지 않았다. 따라서 $P=16$은 정확도가 가장 높은 지점으로 확인된 값이 아니라, 계산 비용 때문에 그보다 작은 값을 시험하지 않은 실험 범위 안의 최소 패치다. 더 작은 패치에서 정확도가 계속 오르는지는 이 결과로 판단할 수 없다.

**어텐션 순서와 병렬 배치.** 분리형 어텐션은 시간 어텐션을 먼저, 공간 어텐션을 다음에 적용한다. 순서를 뒤집은 변형은 0.5%, 병렬 변형은 0.4% 낮았으며, 이 하락폭은 모델 크기(1%, 약 5%)나 패치 크기(약 3%) 변형보다 작다. 병렬 변형이 두 어텐션의 출력을 어떻게 합치는지는 보충자료에 적혀 있지 않아, 이 서술만으로는 병렬 변형을 그대로 구현할 수 없다.

이 소거 실험들에는 기준 구성의 절대 정확도, 반복 실행 수와 분산, 그리고 보고된 %가 절대 정확도 차이(%p)인지 상대 비율인지가 함께 적혀 있지 않다. 그래서 0.5%, 0.4% 수준인 순서·병렬 변형의 차이가 실행 간 변동보다 큰지는 이 자료만으로 판단하기 어렵다.

## Attention Rollout으로 본 손 형태와 물체에 대한 주의

저자들은 Something-Something-V2 영상에 TimeSformer를 적용해 시공간 어텐션을 시각화한다. 학습된 어텐션은 Abnar & Zuidema(2020)의 Attention Rollout 방식으로 출력 토큰에서 입력 공간까지 추적한다. 저자들이 예로 든 관찰은 모델이 손이 보일 때는 손의 형태(configuration)에, 손이 보이지 않을 때는 물체에만 주의를 둔다는 것이다. 저자들은 이를 TimeSformer가 복잡한 시공간 추론에 필요한 관련 영역에 주의를 두도록 학습된다는 근거로 제시한다.

![Something-Something-V2 영상 다섯 개에 대한 TimeSformer 시공간 어텐션 시각화](/assets/img/posts/is-space-time-attention-all-you-need-for-video-u/figure1.jpg){: w="700" }
_그림 1. Something-Something-V2 영상 다섯 개에 대해 출력 토큰에서 입력 공간으로 향하는 시공간 어텐션을 Attention Rollout으로 시각화한 결과. 영상마다 위 행은 원본 프레임 8장, 아래 행은 같은 프레임에 어텐션 시각화를 겹친 결과다._

이 시각화는 한 데이터셋의 영상 다섯 개에 대한 정성 결과이며 정량적인 위치 지표가 함께 제시되지 않는다. 저자들도 결과가 관련 영역에 대한 주의를 "시사한다(suggest)"는 수준으로 표현하므로, 모델이 관련 영역을 본다는 서술은 그 수준의 관찰로 읽는 것이 맞다.
