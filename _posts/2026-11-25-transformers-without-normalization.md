---
title: "Transformers without Normalization"
seo_title: "Dynamic Tanh 논문 리뷰: 정규화 층 없는 Transformer"
date: 2026-11-25 17:51:02 +0900
permalink: /posts/transformers-without-normalization/
categories:
  - AI
  - Paper Review
tags: [paper-review, transformer, normalization, layer-norm, activation-functions]
description: "층 정규화가 극단 활성값을 압축하는 모습에서 출발해, 토큰별 통계 집계 없이 작동하는 Dynamic Tanh를 제안한 논문이다. 모델별 교체 결과와 ViT-L·LLaMA의 초기화 조건을 살펴본다."
related: [paper-review-transformer, dit]
paper:
  authors: "Jiachen Zhu, Xinlei Chen, Kaiming He, Yann LeCun, Zhuang Liu"
  venue: "CVPR 2025"
  presentation: "Poster"
  institutions: ["Meta AI", "New York University", "MIT", "Princeton University"]
  notable_authors: ["Yann LeCun", "Kaiming He"]
---

## 토큰별 직선이 겹쳐 만든 S자 곡선

트랜스포머의 층 정규화(Layer Normalization, LN)는 토큰마다 활성값의 통계를 계산한다. 저자들은 학습된 모델에서 LN이 극단 활성값을 압축하는 모습을 관찰하고, 이 효과를 원소별 연산으로 구현하는 동적 tanh(Dynamic Tanh, DyT)를 제안했다. 정규화 층을 둔 모델과 DyT를 적용한 모델을 각각 학습해 비교했다.

배치 정규화(Batch Normalization, BN)가 도입된 뒤 정규화 층은 깊은 모델의 학습을 안정화하는 데 널리 쓰였다. 이전에는 가중치 초기화, 가중치 정규화, 적응형 그래디언트 클리핑을 조합해 활성값 정규화 층 없이 [ResNet](/posts/deep-residual-learning/)을 학습하거나, 사전학습된 트랜스포머에서 LN을 한 층씩 제거하면서 미세조정하는 접근도 있었다.

입력 $x$의 모양을 $(B,T,C)$로 둔다. $B$는 배치 크기, $T$는 샘플당 토큰 수, $C$는 토큰당 임베딩 차원이다. $x_{ijk}$는 샘플 $i$의 토큰 $j$에 있는 채널 $k$의 활성값이다. LN은 한 토큰의 $C$개 채널에서 평균 $\mu_{ij}$와 분산 $\sigma_{ij}^{2}$를 계산한다. 이를 논문의 정규화 식 (1)에 대입하면 채널별 출력은 다음과 같다.

$$
\operatorname{LN}(x)_{ijk}
= \gamma_k \frac{x_{ijk}-\mu_{ij}}{\sqrt{\sigma_{ij}^{2}+\epsilon}}+\beta_k.
$$

$\epsilon$은 수치 안정성을 위한 작은 상수이고, $\gamma_k$와 $\beta_k$는 학습하는 채널별 스케일과 이동량이다. 제곱평균제곱근 정규화(Root Mean Square Normalization, RMSNorm)는 평균을 빼는 단계를 생략하고, 같은 토큰의 채널 제곱평균을 나눗수 계산에 사용한다.

관측한 토큰 $(i,j)$에서 아핀 변환 직전의 출력을 $y$라고 두자. 나눗수 $d_{ij}=\sqrt{\sigma_{ij}^{2}+\epsilon}$와 평균 $\mu_{ij}$가 해당 토큰의 모든 채널에 공통이므로, 두 채널 $k$와 $\ell$의 출력 차이를 구하면 평균이 소거된다.

$$
y_{ijk}-y_{ij\ell}
= \frac{x_{ijk}-x_{ij\ell}}{d_{ij}}.
$$

따라서 한 토큰에서 관측한 채널별 입출력 점은 기울기가 $1/d_{ij}$인 직선 위에 놓인다. 저자들은 ImageNet-1K로 학습한 ViT-B와 DiT-XL, LibriSpeech로 학습한 wav2vec 2.0 Large에 미니배치를 입력하고, LN 직전의 원소와 아핀 변환 직전의 원소를 짝지어 그렸다. 논문의 그림 2에서 세 모델의 초기 층은 대체로 직선에 가까웠고, 조사한 깊은 층 대부분에서는 완전하거나 부분적인 S자 형태가 나타났다.

그림 3은 [ViT](/posts/image-is-worth-16x16-words-transformers-for-imag/)의 LN 15층과 20층의 산점도를 토큰별로, 또 채널별로 묶어 보여준다. 입력 범위가 좁은 토큰은 분산이 작아 더 가파른 직선을 이루는 경향이 있었다. 여러 토큰의 직선을 함께 그리자 0 근처에서는 대체로 선형이고, 극단값 구간에서는 기울기가 완만한 형태가 드러났다. 채널별로 묶었을 때는 큰 절댓값이 일부 채널에 집중됐다. 저자들은 이 극단값을 비선형적으로 압축하는 효과가 LN의 역할 일부를 설명한다고 가정했다.

## 통계 집계 자리에 놓는 학습형 tanh

DyT는 층마다 학습하는 스칼라 $\alpha$로 입력을 스케일링한 뒤, 원소별로 tanh를 적용한다. 논문의 식 (2)를 채널별로 쓰면 다음과 같다.

$$
\operatorname{DyT}(x)_{ijk}=\gamma_k\tanh(\alpha x_{ijk})+\beta_k.
$$

$|\alpha x_{ijk}|$가 작으면 tanh는 입력에 거의 선형으로 반응하고, 커지면 포화 경계에 가까워진다. $|\alpha|$가 클수록 같은 포화 수준에 도달하는 데 필요한 입력 절댓값이 작아진다. tanh는 값을 $-1$과 $1$ 사이로 압축하며, 층의 최종 출력 범위는 이어지는 채널별 스케일 $\gamma_k$와 이동량 $\beta_k$에 따라 달라진다.

층 하나의 $\alpha$를 배치·토큰·채널 전체에 공유한다. 길이 $C$인 채널별 스케일 벡터는 모든 원소를 1로, 이동 벡터는 모든 원소를 0으로 초기화한다. 두 벡터는 tanh를 적용한 뒤 배치와 토큰 축에 브로드캐스트한다. 출력 모양은 $(B,T,C)$이며 순전파는 원소별 연산으로 이루어진다. 저자들은 어텐션(attention) 블록과 피드포워드 네트워크(feed-forward network, FFN) 블록의 정규화 층, 최종 선형 투영 앞의 정규화 층을 각각 DyT로 교체했다. GELU나 ReLU 등 각 모델에 쓰이던 활성화 함수는 그대로 적용했다.

## 항등함수에서 발산한 ViT와 학습형 스케일의 역할

스케일만으로 극단값을 감당할 수 있는지 확인하기 위해 저자들은 학습형 입력 스케일을 둔 채 tanh를 항등함수로 바꿨다. 기존 LN 모델과 같은 ImageNet-1K 학습 설정에서 ViT-S와 ViT-B 모두 발산했다. tanh, hardtanh, sigmoid를 적용한 모델은 학습을 마쳤고, 두 모델 모두 tanh에서 정확도가 가장 높았다. 저자들은 tanh의 매끄러움과 영점 중심 성질을 가능한 이유로 제시한다. 다음 표는 논문의 표 7과 표 8을 함께 보여준다.

| 모델 | 입력 스케일 설정 | 항등함수 | tanh | hardtanh | sigmoid |
|---|---|---:|---:|---:|---:|
| ViT-S | 학습형 스케일 사용 | 58.5% 도달 후 발산 | 80.3% | 79.9% | 79.6% |
| ViT-B | 학습형 스케일 사용 | 61.0% 도달 후 발산 | 82.5% | 82.2% | 81.6% |
| ViT-B | 학습형 스케일 제거 | — | 81.1% | 80.7% | 80.7% |

ViT-B에서는 학습형 스케일을 제거하자 세 포화 함수 모두에서 정확도가 낮아졌다. 논문의 그림 7에서 ViT-B의 두 층을 추적한 결과, $\alpha$는 학습 중 입력 활성값 표준편차의 역수와 비슷한 추세를 보였다. 학습을 마친 ViT-B와 ConvNeXt-B에서도 표준편차의 역수가 큰 층은 대체로 $\alpha$가 컸다. 이 상관관계는 학습형 스케일이 층의 전반적인 입력 범위에 적응한다는 해석을 뒷받침한다.

## 지도학습 ViT-L에서 좁아지는 초기화 범위

저자들은 대규모 언어 모델(large language model, LLM) 이외의 실험에서 입력 스케일의 기본 초기값 $\alpha_0$를 0.5로 잡았다. 논문의 그림 8에 제시된 여러 과제에서는 0.5에서 1.2 사이의 초기값이 대체로 양호했고, 초기값을 바꾼 영향은 주로 학습 초반에 나타났다. 기존 학습 설정을 따른 지도학습 ViT-L은 $\alpha_0$가 0.6을 넘을 때 발산했다. 이 경우 학습률을 낮추면 안정성을 회복할 수 있었다.

논문의 그림 9는 ImageNet-1K 지도학습에서 ViT의 폭·깊이·학습률을 바꾸며 학습 완료 여부를 비교한다. 큰 모델일수록 LN과 DyT 양쪽에서 학습 실패가 더 자주 나타났다. DyT는 학습률이나 $\alpha_0$를 낮췄을 때 안정적인 설정이 늘었고, $\alpha_0=0.5$에서는 LN과 비슷한 안정성 패턴을 보였다.

## ImageNet 분류 정확도와 DiT 생성 품질

저자들은 각 모델의 공개 학습·평가 절차를 따르고 정규화 기준선의 하이퍼파라미터를 주요 비교의 기본값으로 재사용했다. ImageNet-1K 지도학습에서는 어텐션을 쓰는 ViT와 합성곱을 쓰는 ConvNeXt의 top-1 정확도를 측정했다. 자기지도 학습(self-supervised learning)에서는 마스크드 오토인코더(Masked Autoencoder, MAE)의 복원 손실과 DINO의 공동 임베딩 손실을 각각 사용해 레이블 없이 사전학습한 뒤, 분류 층을 붙여 레이블로 미세조정했다. 다음 표는 논문의 표 1과 표 2를 합친 것이다.

| ImageNet-1K 학습 설정 | 모델 | LN 정확도 | DyT 정확도 | 변화(%p) |
|---|---|---:|---:|---:|
| 지도학습 | ViT-B | 82.3% | 82.5% | +0.2 |
| 지도학습 | ViT-L | 83.1% | 83.6% | +0.5 |
| 지도학습 | ConvNeXt-B | 83.7% | 83.7% | 0 |
| 지도학습 | ConvNeXt-L | 84.3% | 84.4% | +0.1 |
| MAE | ViT-B | 83.2% | 83.2% | 0 |
| MAE | ViT-L | 85.5% | 85.4% | −0.1 |
| DINO | ViT-B, 패치 크기 16 | 83.2% | 83.4% | +0.2 |
| DINO | ViT-B, 패치 크기 8 | 84.1% | 84.5% | +0.4 |

ViT-B에서는 두 방식의 학습 손실 곡선이 거의 겹쳤다. ConvNeXt-B에서는 초기에 DyT의 손실이 더 높았고, 학습이 진행되면서 격차가 줄었다.

![지도학습 ViT-B와 ConvNeXt-B의 에폭별 LN 및 DyT 학습 손실](/assets/img/posts/transformers-without-normalization/figure4.png){: w="700" }
_그림 4. 위는 ViT-B, 아래는 ConvNeXt-B의 지도학습 손실이다. 두 패널에서 빨간색은 DyT, 파란색은 LN을 나타낸다._

확산 트랜스포머(Diffusion Transformer, [DiT](/posts/dit/))에서는 클래스 조건을 전달하는 기존 아핀 경로를 사용하고, 그 앞의 정규화 연산을 $\tanh(\alpha x)$로 교체했다. ImageNet-1K로 학습하고 표준 ImageNet 참조 배치로 프레셰 인셉션 거리(Fréchet Inception Distance, FID)를 평가했다. FID는 낮을수록 좋다.

| 모델 | 패치 크기 | LN FID | DyT FID | 변화 |
|---|---:|---:|---:|---:|
| DiT-B | 4 | 64.9 | 63.9 | −1.0 |
| DiT-L | 4 | 45.9 | 45.7 | −0.2 |
| DiT-XL | 2 | 19.9 | 20.8 | +0.9 |

## LLaMA의 어텐션과 FFN에 배정한 초기 스케일

저자들은 [LLaMA](/posts/llama-open-and-efficient-foundation-language-mod/)의 DyT 버전에 초기 임베딩 뒤 학습형 스칼라를 하나 추가했다. 이와 별도로 각 DyT 층의 $\alpha_0$를 조정하기 위해 모델 크기마다 300억 토큰으로 사전학습해 손실을 비교했다. 어텐션 블록의 DyT에는 더 큰 초기값을, FFN 블록 내부와 최종 선형 투영 직전의 DyT에는 더 작은 초기값을 배정한 조합이 유리했다.

| LLaMA 모델 | 어텐션 블록의 $\alpha_0$ | FFN 블록 내부 및 최종 투영 직전의 $\alpha_0$ |
|---|---:|---:|
| 7B | 0.8 | 0.2 |
| 13B | 0.6 | 0.15 |
| 34B | 0.2 | 0.05 |
| 70B | 0.2 | 0.05 |

최종 비교에서는 The Pile의 2,000억 토큰으로 네 크기의 모델을 사전학습했다. 표의 점수는 `lm-eval` 15개 제로샷(zero-shot) 과제의 평균이고, 손실은 사전학습 종료 시점의 값이다.

| LLaMA 모델 | RMSNorm 평균 점수 | DyT 평균 점수 | RMSNorm 학습 손실 | DyT 학습 손실 |
|---|---:|---:|---:|---:|
| 7B | 0.513 | 0.513 | 1.59 | 1.60 |
| 13B | 0.529 | 0.529 | 1.53 | 1.54 |
| 34B | 0.536 | 0.536 | 1.50 | 1.50 |
| 70B | 0.549 | 0.549 | 1.45 | 1.45 |

논문의 그림 5에서 누적 처리 토큰 수에 따른 학습 손실은 네 크기 모두 두 방식이 비슷한 추이를 보였다. 최종 학습 손실은 7B와 13B에서 DyT가 각각 0.01 높았고, 제로샷 평균은 표의 정밀도에서 네 크기 모두 같았다.

## 음성·DNA 벤치마크와 ResNet에서 드러난 교체 범위

LibriSpeech의 wav2vec 2.0 실험에서는 입력 데이터 정규화에 쓰이는 첫 그룹 정규화(group normalization) 층을 유지하고, 트랜스포머의 LN을 DyT로 교체했다.

| 모델 | LN 최종 검증 손실 | DyT 최종 검증 손실 | 변화 |
|---|---:|---:|---:|
| wav2vec 2.0 Base | 1.95 | 1.95 | 0 |
| wav2vec 2.0 Large | 1.92 | 1.91 | −0.01 |

인간 참조 유전체로 사전학습한 HyenaDNA와 Caduceus에서는 GenomicBenchmarks의 데이터셋별 분류 정확도를 평균했다.

| 모델 | LN 평균 정확도 | DyT 평균 정확도 |
|---|---:|---:|
| HyenaDNA | 85.2% | 85.2% |
| Caduceus | 86.9% | 86.9% |

시험한 LN·RMSNorm 모델에서 DyT는 토큰별 통계 집계를 생략하면서 대체로 정규화 기준선에 가까운 성능을 보였다. DiT-XL의 FID 상승은 같은 교체가 모델 설정에 따라 다른 결과를 낼 수 있음을 보여준다. BN은 채널마다 배치와 토큰 축에서 통계를 계산한다. 저자들의 ResNet 예비 실험에서는 이 층을 DyT로 직접 교체하기 어려웠다.
