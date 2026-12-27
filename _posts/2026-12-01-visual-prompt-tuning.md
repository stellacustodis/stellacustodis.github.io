---
title: "Visual Prompt Tuning"
seo_title: "Visual Prompt Tuning 논문 리뷰: 프롬프트만 학습하는 ViT 튜닝"
date: 2026-12-01 00:00:00 +0900
permalink: /posts/visual-prompt-tuning/
categories:
  - AI
  - Paper Review
tags: [paper-review, visual-prompt-tuning, vision-transformer, parameter-efficient-fine-tuning, transfer-learning]
description: "동결된 비전 트랜스포머에 학습 가능한 프롬프트를 추가하는 방법을 살펴본다. ViT-B/16의 저장량과 분류 정확도를 비교하고, Swin과 자기지도 사전학습 백본에서 결과가 어떻게 달라지는지 정리한다."
related: [image-is-worth-16x16-words-transformers-for-imag, difffit-unlocking-transferability-of-large-diffu, diffusion-model-patching-via-mixture-of-prompts, visual-prompting-via-image-inpainting]
paper:
  authors: "Menglin Jia, Luming Tang, Bor-Chun Chen, Claire Cardie, Serge Belongie, Bharath Hariharan, and Ser-Nam Lim"
  venue: "ECCV 2022"
  institutions: ["Cornell University", "Meta AI", "University of Copenhagen"]
  code: "https://github.com/kmnp/vpt"
---

## 동결된 ViT에 학습 가능한 프롬프트 토큰을 추가한다

사전학습한 비전 트랜스포머를 여러 과제에 전체 미세조정(full fine-tuning)하면 과제마다 백본 가중치를 한 벌씩 저장해야 한다. Visual Prompt Tuning(VPT)은 백본을 공유하고, 이미지 패치와 함께 인코더에 들어가는 연속 벡터와 분류 헤드만 과제별로 학습한다. 이 방식의 정확도는 프롬프트를 넣는 층, 백본의 구조, 사전학습 방식에 따라 달라진다.

분류 헤드만 학습하는 선형 탐사(linear probing)는 고정된 특징에 새 결정 경계를 맞춘다. 편향 튜닝(bias tuning)은 백본의 편향을 갱신하고, 어댑터(adapter)는 인코더 내부에 학습 가능한 모듈을 추가한다. VPT는 언어 모델에서 연속 프롬프트를 경사로 학습하던 접근을 이미지 인코더에 적용한다. 프롬프트가 패치와 함께 자기 어텐션(self-attention)에 들어가므로, 고정된 인코더에서도 헤드로 전달되는 이미지 표현이 과제에 따라 달라진다.

비전 트랜스포머(Vision Transformer, ViT)의 인코더 층을 $L_1,\ldots,L_N$이라 하자. 이미지를 높이 $h$, 너비 $w$인 패치 $m$개로 나누면 각 패치는 $I_j\in\mathbb{R}^{3\times h\times w}$이다. 식 (1)의 $\operatorname{Embed}$는 패치를 위치 정보가 포함된 $d$차원 벡터로 바꾼다.

$$
\mathbf e_0^j=\operatorname{Embed}(I_j),
\qquad
\mathbf e_0^j\in\mathbb R^d,\quad j=1,\ldots,m.
\tag{1}
$$

$\mathbf E_i\in\mathbb R^{m\times d}$는 $i$번째 층을 지난 패치 표현이고, $\mathbf x_i\in\mathbb R^d$는 같은 지점의 분류 토큰 `[CLS]` 표현이다. 인덱스 $0$은 첫 층에 들어가기 전을 가리킨다. 대괄호는 토큰 축의 연결을 뜻하므로 기본 ViT의 층 입력 $[\mathbf x_{i-1},\mathbf E_{i-1}]$은 $(1+m)\times d$이다. 인코더는 분류 토큰과 패치 표현을 함께 갱신하고, 헤드는 마지막 분류 토큰에서 클래스 확률분포 $\mathbf y$를 얻는다.

$$
[\mathbf x_i,\mathbf E_i]
=L_i([\mathbf x_{i-1},\mathbf E_{i-1}]),
\qquad i=1,\ldots,N.
\tag{2}
$$

$$
\mathbf y=\operatorname{Head}(\mathbf x_N).
\tag{3}
$$

## Shallow는 프롬프트 출력을 넘기고 Deep은 층마다 교체한다

프롬프트 하나의 차원은 패치 임베딩과 같은 $d$다. 프롬프트 $p$개를 연결하면 층 입력은 $(1+p+m)\times d$가 된다. ViT에서 프롬프트를 붙이는 시점은 패치 위치 인코딩 이후다. 논문은 이 조건에서 프롬프트 묶음을 패치 시퀀스 앞이나 뒤에 놓아도 최종 `[CLS]` 표현이 같다고 설명한다.

**VPT-Shallow**는 학습 가능한 프롬프트 $\mathbf P\in\mathbb R^{p\times d}$를 첫 층에 한 번 넣는다. 첫 층이 계산한 프롬프트 출력 $\mathbf Z_1$은 분류 토큰 및 패치 출력과 함께 다음 층으로 넘어간다. 이후 층은 직전 층에서 받은 프롬프트 표현 $\mathbf Z_{i-1}\in\mathbb R^{p\times d}$를 입력으로 사용한다.

$$
[\mathbf x_1,\mathbf Z_1,\mathbf E_1]
=L_1([\mathbf x_0,\mathbf P,\mathbf E_0]).
\tag{4}
$$

$$
[\mathbf x_i,\mathbf Z_i,\mathbf E_i]
=L_i([\mathbf x_{i-1},\mathbf Z_{i-1},\mathbf E_{i-1}]),
\qquad i=2,\ldots,N.
\tag{5}
$$

**VPT-Deep**은 각 층 $L_i$에 그 층 전용 프롬프트 $\mathbf P_{i-1}$를 넣는다. 식 (7)의 밑줄은 다음 층에 전달하지 않는 프롬프트 출력을 가리킨다. 다음 층은 현재 층의 `[CLS]`와 패치 출력에 자기 층의 프롬프트를 연결해 입력을 구성한다.

$$
[\mathbf x_i,\underline{\hspace{0.3cm}},\mathbf E_i]
=L_i([\mathbf x_{i-1},\mathbf P_{i-1},\mathbf E_{i-1}]),
\qquad i=1,\ldots,N.
\tag{7}
$$

식 (7) 직전의 집합 정의에는 프롬프트 인덱스의 상한이 $m$으로 적혀 있다. 같은 절의 저장량 예시는 패치 수 $m$과 층당 프롬프트 수 $p$를 구분한다. 이 예시처럼 층마다 프롬프트를 $p$개씩 넣고 교체하면 각 층의 입력 길이는 $1+m+p$로 유지된다.

두 변형의 분류 출력은 각각 식 (6), (8)에 해당하며, 식 (3)과 같이 마지막 `[CLS]`를 선형 헤드에 넣는다. 학습에서는 백본과 초기 `[CLS]`를 동결하고 프롬프트와 헤드의 파라미터를 갱신한다. 손실의 경사는 동결된 인코더의 연산을 거쳐 프롬프트까지 전달된다. 추론에서는 해당 과제의 프롬프트와 헤드를 함께 사용한다.

![각 층에 프롬프트를 삽입하는 Deep과 첫 층에 프롬프트를 삽입하는 Shallow](/assets/img/posts/visual-prompt-tuning/fig2.png){: w="800" }
_그림 2. 파란색은 동결한 구성 요소, 붉은색은 과제별로 학습하는 프롬프트와 헤드를 나타낸다._

프롬프트 파라미터만 세면 Shallow는 $pd$개, Deep은 $Npd$개를 추가한다. $d=768$인 12층 ViT-Base에 층당 프롬프트 50개를 두면 각각 38,400개와 460,800개다. 논문은 약 86M개인 ViT-Base 파라미터 대비 이 비중을 각각 0.04%와 0.53%로 보고한다. 과제별 저장분에는 프롬프트와 분류 헤드가 들어가며, 순전파에서는 추가 토큰도 인코더의 자기 어텐션에 참여한다.

## ViT-B/16 한 벌을 공유해 24개 분류 과제에 적응시킨다

주 실험은 ImageNet-21k에서 지도학습으로 사전학습한 ViT-B/16을 사용한다. 세부 시각 분류(Fine-Grained Visual Classification, FGVC)에는 CUB-200-2011, NABirds, Oxford Flowers, Stanford Dogs, Stanford Cars가 포함된다. 학습 세트와 테스트 세트만 공개된 경우에는 학습 세트의 10%를 검증에 사용했다. VTAB-1k의 19개 과제는 자연 영상(Natural) 7개, 의료·위성 영상 등을 다루는 특수 영상(Specialized) 4개, 객체 수 세기처럼 구조적 이해를 요구하는 과제(Structured) 8개로 구성된다. VTAB-1k는 과제당 1,000개의 학습 예제를 제공한다. 저자들은 학습 800개·검증 200개 분할로 하이퍼파라미터를 정한 뒤, 전체 학습 예제로 모델을 훈련하고 세 번의 실행에서 얻은 테스트 정확도를 평균했다.

Full은 백본과 헤드를 모두 갱신한다. Linear는 선형 헤드만 학습하고, Partial-1은 마지막 백본 층과 헤드를 학습한다. Mlp-3은 분류 헤드를 3층 다층 퍼셉트론(multilayer perceptron, MLP)으로 바꾼다. Sidetune은 별도로 학습하는 네트워크의 특징을 사전학습 백본의 특징과 선형 보간한 뒤 헤드에 전달한다.

논문 표 1의 총 파라미터는 24개 과제를 함께 운용할 때 필요한 파라미터 수를 ViT-B/16 백본 한 벌(85.8M개) 기준의 배수로 표시한다. 각 과제군의 값은 평균 테스트 정확도(%)이며, 괄호는 Full을 앞선 개별 과제 수다.

| 튜닝 방식 | 총 파라미터 | FGVC (5) | Natural (7) | Specialized (4) | Structured (8) |
|---|---:|---:|---:|---:|---:|
| Full | 24.02× | 88.54 | 75.88 | 83.36 | 47.64 |
| Linear | 1.02× | 79.32 (0) | 68.93 (1) | 77.16 (1) | 26.84 (0) |
| Partial-1 | 3.00× | 82.63 (0) | 69.44 (2) | 78.53 (0) | 34.17 (0) |
| Mlp-3 | 1.35× | 79.80 (0) | 67.80 (2) | 72.83 (0) | 30.62 (0) |
| Sidetune | 3.69× | 78.35 (0) | 58.21 (0) | 68.12 (0) | 23.41 (0) |
| Bias | 1.05× | 88.41 (3) | 73.30 (3) | 78.25 (0) | 44.09 (2) |
| Adapter | 1.23× | 85.66 (2) | 70.39 (4) | 77.11 (0) | 33.43 (0) |
| VPT-Shallow | 1.04× | 84.62 (1) | 76.81 (4) | 79.66 (0) | 46.98 (4) |
| VPT-Deep | 1.18× | 89.11 (4) | 78.48 (6) | 82.43 (2) | 54.98 (8) |

VPT-Deep은 네 과제군 모두에서 파라미터 효율적 방식 중 평균 정확도가 가장 높았다. Full과 비교하면 24개 개별 과제 중 20개, 네 과제군 중 FGVC·Natural·Structured의 평균에서 앞섰다. Structured에서는 여덟 과제 모두에서 앞서 평균 격차가 7.34%p였다. Specialized에서는 네 과제 중 두 과제에서 Deep이 앞섰고, 과제군 평균에서는 Full이 0.93%p 높았다. Shallow는 Deep보다 총 저장 파라미터가 적으면서 네 과제군 평균 모두에서 Linear, Partial-1, Mlp-3을 앞섰다.

## FGVC 학습 데이터 비율과 VTAB-1k의 ViT 백본 크기

같은 사전학습 ViT-B를 사용해 FGVC 학습 데이터 비율을 10%에서 80% 사이로 바꾼 실험에서, VPT-Deep은 비교한 모든 데이터 비율에서 가장 높은 과제 평균 정확도를 기록했다. 데이터가 적을 때는 Linear와 Adapter도 Full보다 높았고, 데이터가 늘어나자 Full이 두 방식을 앞섰다. Bias는 데이터 비율이 달라져도 VPT-Deep에 가까운 성능을 보였다.

VTAB-1k에서 백본을 ViT-B/16, ViT-L/16, ViT-H/14로 바꿔도 VPT-Deep은 세 백본과 세 과제군에서 Linear와 VPT-Shallow보다 높은 평균 정확도를 기록했다. Full과 비교하면 Natural과 Structured에서 Deep의 우위가 이어졌고, Specialized에서는 두 방식의 성능이 비슷했다.

![세 ViT 백본 크기에서 VTAB-1k 과제군별 튜닝 방식 비교](/assets/img/posts/visual-prompt-tuning/fig4.png){: w="800" }
_그림 4. 가로축은 백본 파라미터 수이며, 표식의 크기는 로그 척도로 나타낸 학습 가능 파라미터 비율에 비례한다._

## 프롬프트를 넣는 층과 분류 헤드가 읽는 토큰

논문은 ImageNet-21k에서 지도학습으로 사전학습한 ViT-Base를 사용해 VTAB-1k에서 프롬프트의 삽입 위치, 길이, 깊이와 헤드 입력을 비교했다.

| 설계 선택 | VTAB-1k에서 관찰한 결과 |
|---|---|
| 프롬프트를 결합하는 방식 | 패치 임베딩에 프롬프트를 원소별로 더하는 Add는 시퀀스 길이를 유지한다. Shallow와 Deep 모두 임베딩 시퀀스에 토큰을 연결하는 기본 방식(Prepend)의 평균 정확도가 Add보다 높았다. 패치 투영 전 픽셀 공간에 프롬프트를 넣거나 입력 채널을 추가하는 Shallow 변형도 기본 방식보다 낮았다. |
| 층당 프롬프트 수 | 가장 높은 정확도를 내는 길이는 과제마다 달랐다. 층당 프롬프트를 하나만 둔 VPT-Deep도 이 비교에서 Adapter와 MLP를 앞섰고, Natural과 Structured에서는 Full에 근접하거나 앞섰다. |
| 삽입하는 층의 범위 | 각 배치에서 검증 세트로 프롬프트 길이를 골랐을 때, 프롬프트를 넣는 층이 많을수록 정확도가 대체로 높아졌다. 출력 쪽 층부터 프롬프트를 배치하는 경우에는 정확도가 낮아지는 경향도 관찰됐다. |
| 헤드에 전달하는 토큰 | Specialized의 평균 정확도는 최종 `[CLS]`를 사용하면 82.4%, 이미지 패치 출력만 평균하면 82.3%였다. 프롬프트 출력만 평균하거나 평균에 프롬프트 출력을 포함한 경우에는 정확도가 약 8%p까지 낮아진 사례가 있었다. |

그림 5에서 Shallow의 VTAB-Natural 평균 정확도는 기본 Prepend에서 76.8%, Prepend-pixel에서 71.5%였다. 표시값 기준으로 5.3%p 차이이며, 기본 Prepend 대비 상대 하락률은 약 6.9%다.

![기본 임베딩 연결과 원소별 덧셈 및 픽셀 공간 변형 비교](/assets/img/posts/visual-prompt-tuning/fig5.png){: w="700" }
_그림 5. 두 파란색 점선은 기본 Prepend를 사용한 VPT-Deep과 VPT-Shallow의 정확도다._

앞선 층에서 프롬프트가 패치와 `[CLS]` 표현에 영향을 주면 헤드는 그 결과를 기존 `[CLS]` 경로로 읽을 수 있다. 테스트 세트의 최종 `[CLS]`를 t-SNE로 투영한 정성 비교에서는 CLEVR의 객체 수 세기 과제에서 물체 수에 따른 배열이 VPT-Deep과 Full에 나타났다.

## Swin에서는 프롬프트가 윈도 어텐션에 참여한다

Swin은 이동 윈도(shifted window) 안에서 자기 어텐션을 계산하고 깊은 층에서 패치 표현을 병합한다. 논문의 Swin 구현은 프롬프트를 윈도 내부 어텐션에 참여시키고, 패치 병합은 이미지 패치에만 수행한다. Swin의 분류 헤드는 마지막 패치 표현을 전역 풀링한 결과를 읽는다.

논문 표 2는 ImageNet-21k에서 지도학습으로 사전학습한 Swin-B를 VTAB-1k에 적응시킨 결과다. 총 파라미터는 19개 과제에 필요한 파라미터 수를 백본 한 벌 기준의 배수로 나타낸다. 각 과제군의 값은 평균 테스트 정확도(%)이며, 괄호는 Full을 앞선 개별 과제 수다.

| 튜닝 방식 | 총 파라미터 | Natural (7) | Specialized (4) | Structured (8) |
|---|---:|---:|---:|---:|
| Full | 19.01× | 79.10 | 86.21 | 59.65 |
| Linear | 1.01× | 73.52 (5) | 80.77 (0) | 33.52 (0) |
| Mlp-3 | 1.47× | 73.56 (5) | 75.21 (0) | 35.69 (0) |
| Partial | 3.77× | 73.11 (4) | 81.70 (0) | 34.96 (0) |
| Bias | 1.06× | 74.19 (2) | 80.14 (0) | 42.42 (0) |
| VPT-Shallow | 1.01× | 79.85 (6) | 82.45 (0) | 37.75 (0) |
| VPT-Deep | 1.05× | 76.78 (6) | 84.53 (0) | 53.35 (0) |

파라미터 효율적 튜닝 방식 중 Natural의 평균 정확도는 Shallow가, Specialized와 Structured의 평균 정확도는 Deep이 가장 높았다. Natural에서는 두 VPT 변형 모두 일곱 과제 중 여섯 과제에서 Full을 앞섰으며, 과제군 평균에서는 Shallow만 Full보다 높았다. Specialized와 Structured에서는 Full의 평균이 가장 높았고, 두 VPT 변형 모두 Full을 앞선 개별 과제가 없었다. Structured에서 Deep이 여덟 과제 모두에서 Full을 앞선 ViT-B/16과 비교하면, Swin-B에서는 같은 과제군에서 두 방식의 순위가 뒤집혔다.

## MAE와 MoCo v3에서는 기준선의 순위가 달라진다

논문 표 4는 자기지도 방식인 MAE와 MoCo v3로 각각 사전학습한 ViT-B/16을 VTAB-1k에 적응시킨 결과를 비교한다. 다음은 Linear와 두 VPT 변형의 과제군별 평균 테스트 정확도(%)다.

| 사전학습 | 튜닝 방식 | Natural (7) | Specialized (4) | Structured (8) |
|---|---|---:|---:|---:|
| MAE | Linear | 18.87 | 53.72 | 23.70 |
| MAE | VPT-Shallow | 39.96 | 69.65 | 27.50 |
| MAE | VPT-Deep | 36.02 | 60.61 | 26.57 |
| MoCo v3 | Linear | 67.46 | 81.08 | 30.33 |
| MoCo v3 | VPT-Shallow | 67.34 | 82.26 | 37.55 |
| MoCo v3 | VPT-Deep | 70.27 | 83.04 | 42.38 |

MAE에서는 두 VPT 변형 모두 세 과제군 평균에서 Linear를 앞섰다. Shallow가 세 과제군 모두에서 Deep보다 높았고, Partial-1은 두 VPT 변형보다 높았다. 예를 들어 Structured의 평균 테스트 정확도는 Partial-1이 47.64%, Full이 53.82%로 두 VPT 변형의 26~28%보다 높았다.

MoCo v3에서는 Deep이 세 과제군 평균 모두에서 Linear와 Shallow를 앞섰다. Shallow는 Specialized와 Structured에서 Linear보다 높았고, Natural에서는 67.34%로 Linear의 67.46%를 밑돌았다. 파라미터 효율적 방식 중 과제군별 평균이 가장 높았던 것은 Natural의 Adapter, Specialized의 Partial-1, Structured의 Bias였다. 저자들은 사전학습 방식에 따라 전이 순위가 달라지는 이유를 열린 문제로 남겼다.

## ADE20K 분할과 ConvNet 입력으로 확장한 결과

시맨틱 분할(semantic segmentation) 실험에서는 ViT-L/16과 합성곱 헤드를 사용하는 SETR-PUP을 ADE20K에서 평가했다. 논문 표 3은 검증 세트의 평균 교집합 대 합집합 비율(mean Intersection over Union, mIoU)을 단일 스케일과 다중 스케일 추론으로 나눠 보고한다.

| 백본과 튜닝 방식 | 단일 스케일 mIoU | 다중 스케일 mIoU | 학습 가능 파라미터 (M) |
|---|---:|---:|---:|
| ViT-L/16 Full | 48.31 | 50.07 | 318.31 |
| ViT-L/16 Head Only | 35.12 | 37.46 | 13.18 |
| ViT-L/16 Bias | 43.40 | 45.33 | 13.46 |
| ViT-L/16 VPT-Deep | 42.11 | 44.06 | 13.43 |
| ViT-L/16 VPT+Bias | 44.04 | 45.63 | 15.79 |
| ResNet-101 Full | 45.47 | 46.27 | 63.0 |

두 추론 설정에서 VPT-Deep은 헤드만 학습한 방식보다 높은 mIoU를 기록했다. 편향도 함께 갱신한 VPT+Bias는 같은 ViT-L/16의 파라미터 효율적 튜닝 방식 중 가장 높았고, 전체 비교에서는 ViT-L/16 Full이 가장 높았다. ResNet-101 Full과 비교하면 ViT-L/16의 VPT+Bias는 학습 가능 파라미터를 약 4분의 1 사용했고, mIoU는 단일 스케일에서 1.43점, 다중 스케일에서 0.64점 낮았다.

합성곱 신경망(convolutional neural network, ConvNet) 실험에서는 입력 이미지의 높이와 너비에 학습 가능한 픽셀 패딩을 추가했다. 논문 표 5에서 ImageNet-21k로 사전학습한 ConvNeXt-Base에 이 방식을 적용하면 VTAB-1k의 19개 과제 중 8개에서 Full을 앞섰다. Natural 평균은 VPT가 78.48%, Full이 77.97%였고, Structured 평균은 VPT가 44.64%, Full이 60.41%였다. ImageNet-1k로 사전학습한 ResNet-50에서도 Natural 평균은 VPT가 Full보다 높았으며, Specialized에서는 Partial-1이, Structured에서는 Full이 가장 높았다. 두 ConvNet 비교에서는 백본의 구조와 크기, 사전학습 데이터셋이 함께 달라진다.
