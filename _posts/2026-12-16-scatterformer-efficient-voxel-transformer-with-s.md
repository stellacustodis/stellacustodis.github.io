---
title: "ScatterFormer: Efficient Voxel Transformer with Scattered Linear Attention"
seo_title: "ScatterFormer 논문 리뷰: 선형 어텐션으로 LiDAR 3D 객체 검출"
date: 2026-12-16 00:00:00 +0900
permalink: /posts/scatterformer-efficient-voxel-transformer-with-s/
categories:
  - AI
  - Paper Review
tags: [paper-review, linear-attention, voxel-transformer, point-cloud, 3d-object-detection]
description: "ScatterFormer는 복셀 수가 다른 윈도를 패딩 없이 처리한다. 윈도별 키·값 집계와 축 방향 합성곱으로 LiDAR 포인트 클라우드의 3D 객체를 검출한다."
related: [center-based-3d-object-detection-and-tracking, pv-rcnn-point-voxel-feature-set-abstraction-with, point-transformer-v3-simpler-faster-stronger, swin-transformer-hierarchical-vision-transformer, fast-weight-programmers]
paper:
  authors: "Chenhang He, Ruihuang Li, Guowen Zhang, and Lei Zhang"
  venue: "ECCV 2024"
  presentation: "Poster"
  institutions: ["The Hong Kong Polytechnic University", "OPPO Research"]
  url: "https://doi.org/10.1007/978-3-031-73397-0_5"
  code: "https://github.com/skyhehe123/ScatterFormer"
---

## 고정 길이 복셀 집합의 정렬과 패딩

LiDAR 포인트 클라우드를 격자로 나누면 센서와의 거리에 따라 점 밀도가 달라져 같은 크기의 윈도도 서로 다른 수의 점유 복셀을 담는다. ScatterFormer는 장면의 복셀을 한 행렬에 담고, 산재 선형 어텐션(Scattered Linear Attention, SLA)으로 각 윈도의 키와 값을 고정 크기 상태에 집계한다. 윈도 안에서는 여러 질의가 이 상태를 공유하고, 윈도 사이에서는 축 방향 합성곱으로 특징을 교환한다.

SECOND 같은 희소 합성곱(sparse convolution) 검출기는 점유된 복셀에서 효율적으로 특징을 계산한다. 작은 커널의 수용 영역(receptive field)은 국소적이므로, 더 넓은 문맥을 포착하려는 복셀 트랜스포머는 Swin Transformer에서처럼 윈도 단위로 어텐션을 적용한다. 복셀이 $m$개인 윈도의 어텐션 행렬은 $m\times m$이므로, 윈도마다 복셀 수가 다르면 연산량과 메모리 배치도 달라진다.

SST와 SWFormer는 윈도 내 복셀을 여러 배치로 나눠 직렬 계산과 병렬 계산을 섞는다. DSVT와 FlatFormer는 복셀을 고정 길이 집합으로 나눠 병렬화한다. 이런 집합 기반 방식에서는 정렬과 패딩이 추가 비용을 만든다. ScatterFormer는 윈도 좌표를 기준으로 복셀을 정렬해 같은 윈도의 행을 메모리에서 연속하게 배치한다. 각 윈도 구간은 원래의 복셀 수를 유지한다.

![고정 길이 복셀 집합과 가변 길이 윈도 구간의 비교](/assets/img/posts/scatterformer-efficient-voxel-transformer-with-s/fig1.png){: w="700" }
_그림 1. 색이 같은 복셀은 같은 윈도에 속한다. 고정 길이 집합 방식의 십자 표시는 패딩이다._

## 복셀 임베딩에서 BEV 검출 맵까지

복셀 특징 인코딩(Voxel Feature Encoding, VFE) 계층이 격자에 배정된 점을 복셀 임베딩으로 바꾸고, 얕은 합성곱 네트워크가 조건부 위치 인코딩(Conditional Positional Encoding, CPE)을 적용한다. 백본에는 여섯 개의 ScatterFormer 블록이 있으며, 각 블록은 SLA, 윈도 간 상호작용(Cross-Window Interaction, CWI), 순전파 네트워크(Feed-Forward Network, FFN)에 배치 정규화와 잔차 연결을 사용한다. 세 번째 블록 뒤에는 희소 합성곱으로 복셀 특징을 다운샘플링한다.

![조건부 위치 인코딩과 여섯 ScatterFormer 블록으로 이루어진 백본](/assets/img/posts/scatterformer-efficient-voxel-transformer-with-s/fig2.png){: w="800" }
_그림 2. 한 블록에서 윈도 내부 문맥은 SLA가 계산하고, 윈도 경계를 넘는 특징 교환은 CWI가 담당한다._

백본의 희소 특징은 필러(pillar) 특징으로 변환한 뒤 공간 위치에 다시 배치한다. 빈 위치를 0으로 채운 조감도(Bird’s-Eye View, BEV) 특징 맵은 여러 스트라이드의 합성곱 블록을 거쳐 검출 헤드에 전달된다. Waymo에서는 DSVT의 설계를 따라 히트맵 추정과 3D 경계 상자 회귀를 학습하고, 신뢰도 보정에 IoU 손실을 사용한다. nuScenes에서는 TransFusion의 검출 헤드 구조를 따른다.

## 윈도별 키–값 상태와 질의 정규화

비어 있지 않은 윈도가 $M$개이고 $j$번째 윈도의 복셀이 $m^j$개라면, 장면 전체 복셀 수는 $N=\sum_{j=1}^{M}m^j$다. 행이 복셀이고 열이 특징 채널인 입력 $X\in\mathbb{R}^{N\times d}$에 모든 윈도가 공유하는 투영 계층을 적용해 질의(query) $Q$, 키(key) $K$, 값(value) $V$를 만든다. 각 행렬에서 윈도 $j$에 속한 연속 구간을 $Q^j,K^j,V^j$라고 두면, 식 (2)는 각 구간의 선형 어텐션(linear attention, LA) 결과를 복셀 행 방향으로 이어 붙인다.

$$
\operatorname{SLA}(Q,K,V)
=
\operatorname{Concat}\!\left[\operatorname{LA}(Q^j,K^j,V^j)\right]_{j=1}^{M}.
\tag{2}
$$

소프트맥스(softmax) 어텐션은 윈도 안의 모든 질의–키 쌍에 대해 점수를 계산한다. 선형 어텐션은 질의와 키를 커널 함수 $\phi$로 각각 변환한 뒤 내적해 점수를 구성한다. 점수가 질의 쪽과 키 쪽으로 인수분해되므로, 윈도 안의 모든 질의가 공유하는 키–값 곱의 합을 먼저 구할 수 있다. 식 (3)에서 $O^j$는 윈도 $j$의 출력이고, $Q$는 해당 윈도의 질의 행렬이다. $K_i$와 $V_i$는 같은 윈도에 속한 $i$번째 키와 값의 행이다.

$$
O^j =
\frac{\displaystyle \phi(Q)\sum_{i=1}^{m^j}\phi(K_i)^\top V_i}
     {\displaystyle \phi(Q)\sum_{i=1}^{m^j}\phi(K_i)^\top}.
\tag{3}
$$

식 (3)에서 질의에 무관한 항을 묶으면 윈도마다 두 집계량을 얻는다.

$$
S_j=\sum_{i=1}^{m^j}\phi(K_i)^\top V_i,
\qquad
z_j=\sum_{i=1}^{m^j}\phi(K_i)^\top.
$$

커널 변환을 거친 질의와 키의 행 폭을 $d_\phi$, 값의 행 폭을 $d_v$라 하면, $S_j$는 $d_\phi\times d_v$ 행렬이고 $z_j$는 $d_\phi\times1$ 열벡터다. 한 질의 행 $q$의 분자 $\phi(q)S_j$는 키와의 유사도로 가중한 값 벡터의 합이다. 분모 $\phi(q)z_j$는 해당 질의의 가중치 합이다. 분모가 0이 아닌 행에서 분자의 모든 값 채널을 이 스칼라로 나누면 정규화된 가중치의 합이 1이 된다.

두 집계량의 크기는 윈도의 복셀 수와 무관하다. 특징 폭을 고정하면 집계와 출력 계산은 각각 $m^j$에 비례한다. 윈도별 어텐션 연산량은 모든 윈도의 복셀 쌍을 세는 $\sum_j(m^j)^2$에 비례하던 형태에서 전체 복셀 수 $\sum_jm^j$에 비례하는 형태로 바뀐다.

## Triton의 윈도별 누적과 질의 청크

키–값 상태를 구하는 한 가지 방법은 복셀마다 외적을 저장한 뒤 스캐터(scatter) 연산으로 윈도별 합을 내는 것이다. 이 경우 복셀마다 중간 행렬이 하나씩 생긴다. ScatterFormer의 Triton 구현은 펼친 행렬을 일정한 길이의 청크(chunk)로 나눠 GPU 전역 메모리(HBM)에서 공유 메모리(SRAM)로 읽고, 청크 안의 키와 값을 행렬곱으로 집계한다. 청크는 GPU에서 행렬곱을 처리하는 단위이며 각 윈도는 원래의 복셀 수로 계산한다. 원문의 식 (1)은 청크 $t$의 키–값 곱 $k_t^\top v_t$를 이전 상태 $S_{t-1}$에 더하고, 누적 상태 $S_t$를 질의 $q_t$에 적용해 출력 $o_t$를 구하는 형태를 보여 준다.

$$
o_t=q_t S_t,\qquad S_t=S_{t-1}+k_t^\top v_t.
\tag{1}
$$

SLA는 같은 윈도의 키·값 청크를 모두 합산한 뒤 질의 청크를 처리한다. 따라서 윈도 앞부분의 질의도 뒷부분의 키와 값을 반영한다. 식 (3)의 정규화를 포함한 계산 흐름은 다음과 같다.

```text
각 윈도를 병렬로 처리한다
    윈도의 키·값 상태와 키 합을 0으로 초기화한다
    해당 윈도의 키·값 청크마다
        변환된 키의 전치와 값의 행렬곱을 키·값 상태에 더한다
        변환된 키 행의 합을 전치해 키 합에 더한다

각 질의 청크를 병렬로 처리한다
    해당 윈도에서 완성된 키·값 상태와 키 합을 읽는다
    변환된 질의에 두 집계량을 각각 곱해 분자와 분모를 구한다
    분모가 0이 아닌 각 질의 행의 분자를 그 행의 분모로 나눈다
```

펼친 행렬에서는 서로 다른 윈도의 복셀도 이웃한 행에 놓인다. 식 (2)의 윈도별 계산을 유지하려면 키–값 상태와 정규화에 쓰는 키 합을 모두 해당 윈도의 행 범위에서 구해야 한다. 논문이 비교한 긴 시퀀스에서는 청크 구현이 복셀별 외적을 저장하는 스캐터 구현보다 빠르고 메모리를 적게 썼다.

![스캐터 구현과 청크 구현의 실행 시간 및 메모리 사용량 비교](/assets/img/posts/scatterformer-efficient-voxel-transformer-with-s/fig4.png){: w="700" }
_그림 4. 시퀀스 길이에 따른 두 구현의 실행 시간과 메모리 사용량._

## 윈도 경계를 넘는 축 방향 합성곱

윈도 이동(window shifting)은 경계를 바꿔 서로 다른 윈도에 있던 복셀이 다음 블록에서 정보를 교환하게 한다. 이때 윈도 좌표를 다시 계산하고 복셀 행을 재배열한다. 논문의 프로파일링에서 부분집합 인덱스 계산과 복셀 행렬 재배열은 DSVT 백본 지연의 24%를 차지했다.

![DSVT와 ScatterFormer의 백본 실행 시간 분해](/assets/img/posts/scatterformer-efficient-voxel-transformer-with-s/fig5.png){: w="700" }
_그림 5. 백본별 실행 시간 비중. ScatterFormer의 오프셋 생성은 펼친 행렬에서 각 청크의 시작 주소를 계산하는 작업이다._

CWI는 윈도 배치를 유지한 채 복셀 격자에서 특징을 섞는다. 윈도 크기를 $(S_w,S_h)$라 하고 입력 $X$의 $4c$개 채널을 $c$개씩 나누면, 식 (4)는 세 합성곱 분기와 한 항등 분기의 결과를 채널 축으로 이어 붙인다. $X^{a:b}$는 입력의 채널 구간을 뜻한다.

$$
X'=\operatorname{Concat}(X_k,X_w,X_h,X^{3c:4c}).
\tag{4}
$$

$$
\begin{aligned}
X_k &= \operatorname{DWConv}_{(S_h+1)\times1\times1}(X^{:c}) && \text{(5)}\\
X_w &= \operatorname{DWConv}_{1\times(S_w+1)\times1}(X^{c:2c}) && \text{(6)}\\
X_h &= \operatorname{DWConv}_{3\times3\times3}(X^{2c:3c}) && \text{(7)}
\end{aligned}
$$

두 축 방향 분기는 각각 해당 축의 윈도 폭보다 한 칸 긴 깊이별 합성곱(depthwise convolution) 커널로 이웃 윈도의 특징을 받아들인다. $3\times3\times3$ 분기는 가까운 복셀을 세 축에서 함께 처리하고, 항등 분기는 해당 채널을 그대로 전달한다. 저자들은 깊이별 합성곱을 지원하는 Spconv 수정판을 공개했다. [Spconv 수정판](https://github.com/skyhehe123/spconv)

## Waymo의 프레임별 mAPH와 nuScenes의 검출 점수

저자들은 OpenPCDet에서 ScatterFormer를 구현하고 어텐션 헤드 4개를 사용했다. 두 데이터셋 모두 RTX A6000 GPU 8개와 배치 크기 32로 학습했으며, 각 학습의 마지막 4에포크에는 정답 샘플링(ground-truth sampling) 증강을 껐다.

| 데이터셋 | 복셀 크기 (m) | 윈도 크기 $(S_w,S_h)$ | 학습 에포크 | 학습률 |
|---|---:|---:|---:|---:|
| Waymo Open Dataset | $(0.32,\ 0.32,\ 0.1875)$ | $(12,\ 12)$ | 24 | 0.006 |
| nuScenes | $(0.3,\ 0.3,\ 8)$ | $(20,\ 20)$ | 20 | 0.004 |

### Waymo의 단일·다중 프레임 비교

Waymo는 평균 정밀도(mAP)와 방향 추정 정확도로 가중한 평균 정밀도(mAPH)를 사용한다. 논문은 LiDAR 점이 5개를 초과하는 객체를 L1, 1개 이상인 객체를 L2로 설명한다. Waymo 검증 세트에서 단일 프레임 ScatterFormer의 전체 3D mAPH(L2)는 73.8이었다. Table 1에서 단일 프레임 ScatterFormer는 HEDNet과 차량·보행자 APH가 같았고, 자전거 이용자 APH가 1.2점 높았다. 4프레임에서는 ScatterFormer의 전체 mAPH가 DSVT보다 1.1점 높았다. 시간 모델링을 사용하는 8프레임 MSF는 차량 APH에서 ScatterFormer-4f를 앞섰다.

| 모델 | 입력 프레임 | 전체 3D mAPH (L2) | 차량 APH (L2) | 보행자 APH (L2) | 자전거 이용자 APH (L2) |
|---|---:|---:|---:|---:|---:|
| DSVT-1f | 1 | 72.1 | 71.0 | 71.5 | 73.7 |
| HEDNet-1f | 1 | 73.4 | 72.7 | 72.6 | 74.9 |
| ScatterFormer | 1 | 73.8 | 72.7 | 72.6 | 76.1 |
| PillarNext-3f | 3 | 74.5 | 72.4 | 75.2 | 75.7 |
| ScatterFormer-3f | 3 | 76.0 | 74.1 | 76.1 | 77.7 |
| DSVT-4f | 4 | 75.6 | 73.6 | 75.9 | 77.3 |
| ScatterFormer-4f | 4 | 76.7 | 74.7 | 76.6 | 78.1 |
| MSF | 8 | 75.46 | 75.31 | 75.61 | 75.47 |

별도의 Waymo 테스트 세트(Table 2)에서 ScatterFormer-4f는 논문의 비교 모델 가운데 L1과 L2 모두 전체 3D mAPH와 세 클래스의 APH가 가장 높았다. 각 칸의 값은 L1, L2 순서다.

| 모델 | 전체 3D mAPH | 차량 APH | 보행자 APH | 자전거 이용자 APH |
|---|---:|---:|---:|---:|
| HEDNet | 79.05 / 73.77 | 83.39 / 75.96 | 78.98 / 73.25 | 74.78 / 72.09 |
| PillarNext-3f | 79.00 / 74.09 | 82.83 / 75.76 | 81.44 / 75.98 | 72.73 / 70.55 |
| ScatterFormer-4f | 80.71 / 75.84 | 85.13 / 78.07 | 81.64 / 76.32 | 75.35 / 73.13 |

그림 6에서 ScatterFormer의 가로축 위치는 약 22 FPS이며, 처리율은 NVIDIA A100에서 측정했다. 논문 초록은 검출 처리율로 23 FPS를 보고한다.

![Waymo 검증 세트의 검출 성능과 처리율 산점도](/assets/img/posts/scatterformer-efficient-voxel-transformer-with-s/fig6.png){: w="700" }
_그림 6. Waymo 검증 세트에서 검출 성능과 처리율을 비교한다. 원문의 세로축 표기는 mAP@L2, 캡션 표기는 mAPH/L2다._

### nuScenes의 NDS와 트레일러 AP

nuScenes의 mAP는 0.5, 1, 2, 4 m 거리 임계값을 사용한다. nuScenes 검출 점수(NDS)는 mAP에 위치·크기·방향·속도·속성에 대한 참양성 예측 지표를 결합한다. 검증 세트(Table 3)에서 ScatterFormer는 HEDNet보다 NDS가 1.0점, mAP가 1.6점 높았다. 트레일러 AP에서는 HEDNet이 앞섰다.

| 모델 | NDS | mAP | 트레일러 AP |
|---|---:|---:|---:|
| HEDNet | 71.4 | 66.7 | 50.7 |
| ScatterFormer | 72.4 | 68.3 | 45.4 |

## SLA·CWI 제거와 윈도 크기별 APH

구성 요소 비교에는 Waymo 학습 데이터와 검증 데이터의 20%씩을 사용했다. 각 모델은 기본 설정으로 24에포크 동안 학습했다. Table 4에서 SLA를 제거했을 때 세 클래스 모두 L2 APH 하락 폭이 가장 컸다. CWI를 윈도 이동으로 교체하면 CWI를 제거한 경우보다 세 클래스의 점수가 높았고, CWI를 사용한 기본 구성에서 더 높았다. CPE 제거의 영향은 보행자에서 가장 컸다.

| 구성 | 차량 APH (L2) | 보행자 APH (L2) | 자전거 이용자 APH (L2) |
|---|---:|---:|---:|
| 기본 구성 | 71.1 | 70.9 | 73.1 |
| SLA 제거 | 68.0 | 67.0 | 69.9 |
| CWI 제거 | 69.2 | 69.9 | 71.1 |
| CWI를 윈도 이동으로 교체 | 69.5 | 70.4 | 72.4 |
| CPE 제거 | 69.8 | 67.2 | 70.5 |

Table 5에서 보행자와 자전거 이용자의 APH는 윈도 한 변이 12복셀일 때 가장 높았다. 차량의 최고점은 14복셀에서 나왔다. 저자들은 윈도가 커져 토큰이 많아지면 선형 어텐션이 특정 복셀에 집중하기 어려워질 수 있다고 추정했다.

| 윈도 한 변 (복셀) | 영역 한 변 (m) | 차량 APH (L2) | 보행자 APH (L2) | 자전거 이용자 APH (L2) |
|---|---:|---:|---:|---:|
| 10 | 3.20 | 70.2 | 69.2 | 71.0 |
| 12 | 3.84 | 71.1 | 70.9 | 73.1 |
| 14 | 4.48 | 71.3 | 69.9 | 72.5 |
| 16 | 5.12 | 71.0 | 69.2 | 72.3 |

### CWI 커널 구성에 따른 지연

Table 6에서 길이 13의 1D 커널 두 분기를 사용한 구성은 지연이 가장 짧았고 자전거 이용자 APH가 가장 높았다. $7\times7$ 커널은 이 구성보다 차량과 보행자 APH가 각각 0.4점, 0.1점 높았으며 지연은 18 ms 길었다. $5\times5$ 커널의 팽창률(dilation rate)을 1에서 2로 높였을 때 보고된 지연은 49 ms로 같았고 세 클래스의 APH가 모두 올랐다.

| CWI 커널 | 지연 | 차량 APH (L2) | 보행자 APH (L2) | 자전거 이용자 APH (L2) |
|---|---:|---:|---:|---:|
| 길이 13의 1D 커널 두 분기 | 47 ms | 71.1 | 70.9 | 73.1 |
| 2D $5\times5$, 팽창률 1 | 49 ms | 69.5 | 69.0 | 71.1 |
| 2D $5\times5$, 팽창률 2 | 49 ms | 70.7 | 70.4 | 72.8 |
| 2D $7\times7$, 팽창률 1 | 65 ms | 71.5 | 71.0 | 72.5 |

### Efficient Attention과 XCA의 클래스별 차이

Table 7에서 교차 공분산 어텐션(Cross-Covariance Attention, XCA)은 차량 APH가 가장 높았고, Efficient Attention은 보행자와 자전거 이용자에서 가장 높았다. Focused Linear Attention은 추가 계산을, Gated Linear Attention은 추가 학습 파라미터를 요구했다. 이 두 방식의 APH는 세 클래스 모두 Efficient Attention보다 낮았다.

| 선형 어텐션 | 차량 APH (L2) | 보행자 APH (L2) | 자전거 이용자 APH (L2) |
|---|---:|---:|---:|
| Efficient Attention | 71.1 | 70.9 | 73.1 |
| Gated Linear Attention | 69.9 | 69.0 | 72.5 |
| Focused Linear Attention | 70.4 | 69.5 | 72.3 |
| XCA | 71.5 | 70.4 | 72.8 |

## 차량용 TensorRT에 필요한 사용자 정의 연산

Triton 청크 구현의 속도와 메모리 이점은 논문이 비교한 GPU 실행 조건에서 얻은 결과다. 저자들은 차량 탑재 장치에 배포하기 위한 과제로 사용자 정의 연산의 TensorRT 플러그인 구현을 꼽았다. GPU 아키텍처에 맞춰 행렬의 청크 분할을 조정하고 TensorCore를 활용하는 방안도 후속 최적화로 제시했다.
