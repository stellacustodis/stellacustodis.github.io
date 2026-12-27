---
title: "Geodesic Self-Attention for 3D Point Clouds"
seo_title: "Point-GT 논문 리뷰: 측지 거리로 계산하는 3D 점군 어텐션"
date: 2026-11-30 00:12:32 +0900
permalink: /posts/geodesic-self-attention-for-3d-point-clouds/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, self-attention, geodesic-distance, transformer]
description: "Point-GT는 블록별 이웃 그래프 또는 오블리크 매니폴드에서 계산한 거리로 자기 어텐션의 가중치를 정한다. 두 거리 방식의 분류·분할 성능과 어텐션 구성별 연산량을 살펴본다."
related: [paper-review-transformer, point-transformer-v3-simpler-faster-stronger]
paper:
  authors: "Zhengyu Li, Xuan Tang, Zihao Xu, Xihao Wang, Hui Yu, Mingsong Chen, Xian Wei"
  venue: "NeurIPS 2022"
  presentation: "Poster"
  institutions: ["East China Normal University", "Technical University of Munich", "Fujian Institute of Research on the Structure of Matter, Chinese Academy of Sciences"]
---

## 표면 경로를 따라 형성되는 패치 간 관계

측지 거리(geodesic distance)는 매니폴드 위에서 두 점을 잇는 최단 경로의 길이다. 그림 1의 두 점 쌍은 유클리드 거리(Euclidean distance)가 비슷해도 물체 표면을 따라 이동할 때의 경로 길이가 다르다. 포인트 클라우드(point cloud)는 표면에서 샘플링한 이산 좌표로 주어지며, 표면 자체는 암묵적이다.

![직선거리가 비슷한 두 점 쌍의 표면 경로 비교](/assets/img/posts/geodesic-self-attention-for-3d-point-clouds/figure1.png){: w="700" }
_그림 1. 왼쪽의 확대 영역은 두 점 쌍의 표면 경로를, 오른쪽은 FPS로 뽑은 중심점과 두 쌍의 직선거리를 보여 준다._

[PointNet++](/posts/pointnet-deep-hierarchical-feature-learning-on-p/)는 이웃점의 기하 정보를 계층적으로 집계하고, [DGCNN](/posts/dynamic-graph-cnn-for-learning-on-point-clouds/)은 동적 그래프의 간선 특징을 학습한다. PCT는 간선 특징에 자기 어텐션을 결합한다. 이 논문의 저자들은 표준 자기 어텐션에서 투영된 패치 특징의 내적만으로는 암묵적 표면을 따라 형성되는 장거리 관계를 충분히 포착하기 어려울 수 있다고 보았다. 이를 검토하기 위해 Point Geodesic Transformer(Point-GT)는 패치 임베딩을 거친 특징 쌍에 측지 거리 점수를 정의하고, 이 점수로 전역 정보 집계의 가중치를 정한다.

## FPS로 뽑은 중심과 주변점이 패치 토큰을 만든다

입력은 $N$개의 3차원 좌표다. 최원점 샘플링(farthest point sampling, FPS)으로 중심 $g$개를 고른 뒤, 각 중심의 $k$개 최근접 이웃을 모아 정규화한다. 식 (1)의 $\mathbf{X}$는 한 패치의 정규화된 이웃점 집합이다. 다층 퍼셉트론(multilayer perceptron, MLP) $f_{\Theta}$가 이웃점의 특징을 만들고, 집계 연산 $\oplus$가 이를 패치 특징 $\mathbf{X}'$로 모은다.

$$
\mathbf{X}' = \oplus f_{\Theta}(\mathbf{X}).
\tag{1}
$$

집계에는 최대 풀링(max pooling)을 써서 패치 안에서 이웃점의 순서를 바꿔도 같은 특징을 얻는다. 이웃점 정규화는 패치 내부의 형상과 패치 간 위치 관계를 분리한다. 패치 중심의 좌표는 별도 MLP를 거쳐 패치 특징에 위치 정보를 제공한다. 이렇게 만든 토큰을 트랜스포머 블록에 넣고, 블록 안에서 측지 자기 어텐션(geodesic self-attention, GSA)을 적용한다.

![Point-GT의 패치 임베딩과 측지 자기 어텐션 흐름](/assets/img/posts/geodesic-self-attention-for-3d-point-clouds/figure2.png){: w="700" }
_그림 2. 왼쪽은 분류용 Point-GT의 전체 구조다. 오른쪽은 거리 점수에서 어텐션 가중치를 구하는 경로와 값 변환 경로가 행렬곱에서 합쳐지는 과정을 보여 준다._

## 블록별 이웃 그래프와 단위 노름 사영이 거리 점수를 만든다

**그래프형(G)**은 Isomap의 이웃 그래프와 최단 경로 계산에서 출발한다. 매니폴드가 국소적으로 유클리드 공간과 비슷하다는 가정 아래, 알고리즘 1은 블록의 입력 특징 $g$개에 대해 다음 순서로 측지 거리 점수(Geodesic Distance Score, GDS)를 추정한다.

```text
이웃 수 K ← ⌊√g⌋
각 특징 j에 대해 K개의 최근접 이웃을 찾는다
각 쌍 (i, j)의 초기 거리 ← i가 j의 이웃이면 두 특징 사이의 유클리드 거리, 그 외에는 ∞
거리 점수 행렬 ← Floyd 알고리즘으로 모든 쌍의 최단 경로 길이를 구한다
```

입력 패치를 만들 때의 최근접 이웃은 원래 점 좌표에서 구한다. 그래프형 GSA의 최근접 이웃은 각 블록에 들어온 특징에서 구한다. 앞선 블록에서 특징이 달라지면 다음 블록의 그래프와 최단 경로도 달라질 수 있다.

**데이터 매니폴드형(DM)**은 위치 정보가 반영된 패치 특징을 오블리크 매니폴드(oblique manifold, OM)에 사영한다. 식 (2)에서 $\mathbf{P}$는 패치 특징을 열로 배열한 행렬이다. $\operatorname{diag}$는 대각 성분만 남긴 행렬이고, $\mathbf{I}_g$는 $g$차원 단위행렬이다. $\mathbf{P}^{\top}\mathbf{P}$의 각 대각 성분은 해당 열의 유클리드 노름의 제곱이므로, 이 조건은 모든 열의 노름을 1로 제한한다.

$$
\mathcal{OM}(n,g) =
\left\{\mathbf{P}\in\mathbb{R}^{n\times g}\mathrel{\Big|}
\operatorname{diag}(\mathbf{P}^{\top}\mathbf{P})=\mathbf{I}_g\right\}.
\tag{2}
$$

식 (3)은 패치 특징을 열별로 사영한 뒤 한 행렬로 이어 붙인다. 저자들은 이 사영이 특징의 상대적 기하 구조를 보존한다고 가정하고, 사영 공간에서 계산한 거리를 패치 간 어텐션 점수에 사용한다. 식 (4)의 거리 계산은 사영된 두 입력의 대응 열 내적을 대각 성분으로 취하는 데서 시작한다. 각 성분에 역코사인(arccosine)을 적용해 각도를 구하고, 각도의 제곱합에 제곱근을 취한다.

## 음의 거리 점수가 값 벡터의 집계 비중을 정한다

거리 점수 계산에 들어가는 토큰이 $m$개라면, 입력 특징 행렬 $X$와 값 행렬 $V=W_V(X)$는 각각 토큰당 한 행을 갖는다. $\operatorname{GDS}(X)$는 $m\times m$ 거리 점수 행렬이다. 행 $i$는 출력을 갱신할 토큰이고, 열 $j$는 그 출력에 기여할 값 벡터 $V_j$를 가리킨다. GSA는 거리 점수에 음의 부호를 붙인 뒤 소프트맥스(softmax)로 가중치를 구한다.

$$
\operatorname{Attention}(X)
=
\operatorname{softmax}\!\left(-\operatorname{GDS}(X)\right)W_V(X).
\tag{8}
$$

식 (8)을 행 단위로 전개하면, $D=\operatorname{GDS}(X)$일 때 토큰 $i$가 값 벡터 $V_j$에 부여하는 가중치 $A_{ij}$와 출력 $Y_i$는 다음과 같다.

$$
A_{ij}
=
\frac{\exp(-D_{ij})}{\sum_{\ell=1}^{m}\exp(-D_{i\ell})},
\qquad
Y_i=\sum_{j=1}^{m}A_{ij}V_j.
$$

한 행에서 분모는 공통이므로 거리가 짧을수록 해당 값 벡터의 가중치가 커진다. 소프트맥스는 참조할 값 벡터를 나열한 열 축을 따라 적용해 한 행의 가중치 합을 1로 맞춘다. 그래프형에서 경로가 없어 $D_{ij}=\infty$이면, 그 행에 유한한 거리가 하나라도 있을 때 $A_{ij}$는 0이다.

## 거리의 부호와 질의·키 투영을 비교한 절제 실험

저자들은 ModelNet40에서 입력점 1,024개를 사용하고 테스트 투표(voting)를 적용하지 않은 상태로 점수 변환을 비교했다. 데이터 매니폴드형 GSA에서 정규화(Norm.)는 92.5%, 역수(Inv.)는 92.3%, 음수화(Neg.)는 92.8%의 분류 정확도를 기록했다. 이 조건에서는 거리에 음의 부호만 붙인 설정의 정확도가 가장 높았다.

![거리 점수 변환과 어텐션 종류별 정확도 및 손실 곡선](/assets/img/posts/geodesic-self-attention-for-3d-point-clouds/figure3.png){: w="800" }
_그림 3. 왼쪽은 거리 점수 변환 세 가지, 오른쪽은 내적 어텐션과 GSA의 검증 정확도 및 학습 손실 곡선이다._

같은 평가 조건에서 어텐션 구성도 바꿔 비교했다. $W_Q$와 $W_K$는 각각 질의(query)와 키(key)의 선형 투영이고, $d_k$는 내적을 스케일링하는 데 쓰는 키 특징의 차원이다. 표준 내적 어텐션(Dot.)은 투영된 질의와 키의 내적을 $\sqrt{d_k}$로 나눈다.

$$
\operatorname{Attention}(X)
=
\operatorname{softmax}\!\left(
\frac{W_Q(X)W_K(X)^\top}{\sqrt{d_k}}
\right)W_V(X).
\tag{5}
$$

Dot.-less는 질의·키 투영을 생략하고 입력 특징 벡터끼리 직접 내적해 점수를 구한다. 식 (6)의 $XX^\top$에서 내적은 특징 축을 따라 계산하며, 값 변환 $W_V$는 식 (5)와 같은 자리에 있다. Non.은 토큰마다 값 변환만 적용하는 비교군이다.

$$
\operatorname{Attention}(X)
=
\operatorname{softmax}\!\left(
\frac{XX^\top}{\sqrt{d_k}}
\right)W_V(X).
\tag{6}
$$

$$
\operatorname{Output}=W_V(X).
\tag{7}
$$

| 어텐션 구성 | 정확도 (%) | 파라미터 수 | FLOPs |
| --- | ---: | ---: | ---: |
| Dot. | 91.7 | 22.1M | 4.8G |
| Dot.-less | 92.1 | 18.5M | 4.1G |
| Non. | 92.3 | 18.5M | 3.9G |
| GSA-DM | 92.8 | 18.5M | 4.3G |

표 5에서 질의·키 투영을 제거한 Dot.-less는 Dot.보다 높은 정확도를 기록했고, 토큰별 변환만 하는 Non.도 Dot.-less를 앞섰다. GSA-DM은 Dot.-less와 파라미터 수가 같고 FLOPs와 정확도는 모두 더 높았다. 저자들은 일반 선형 투영이 입력 특징의 기하 구조를 포착하는 데 불리할 수 있다고 해석했다.

그래프형에는 블록마다 이웃 그래프를 만들고 모든 쌍의 최단 경로를 구하는 비용이 든다. 저자들은 Numba로 CUDA 연산자를 구현해 그래프 계산을 가속했다. 가속 후에도 계산 부담이 커서 논문에 보고한 Point-GT-MAE는 모두 매니폴드형 GSA를 사용했다.

## CAD 분류에서는 입력점 수에 따라 MAE 모델의 순위가 바뀐다

ModelNet40 실험은 CAD 모델 9,843개를 학습에, 2,468개를 검증에 사용했다. 학습 중에는 무작위 스케일링과 평행이동을 적용했다. Point-GT는 처음부터 학습한 모델이고, Point-GT-MAE는 마스킹 오토인코더(masked autoencoder, MAE) 방식으로 사전학습한 모델이다. 저자들은 표 1에 실린 제안 모델을 표준 테스트 투표 방식으로 평가했다.

| 모델 | 입력점 수 | 정확도 (%) |
| --- | ---: | ---: |
| PCT | 1,024 | 93.2 |
| PCT-GSA-DM | 1,024 | 93.3 |
| Transformer | 1,024 | 91.4 |
| Point-GT-DM | 1,024 | 93.3 |
| Point-BERT | 1,024 | 93.2 |
| Point-MAE | 1,024 | 93.8 |
| Point-GT-MAE | 1,024 | 93.6 |
| Point-BERT | 8,192 | 93.8 |
| Point-MAE | 8,192 | 94.0 |
| Point-GT-MAE | 8,192 | 94.1 |

표 1에서 Point-GT-DM과 [Transformer](/posts/attention-is-all-you-need/)의 정확도 차이는 1.9%p였고, PCT-GSA-DM과 PCT의 차이는 0.1%p였다. MAE 사전학습 모델끼리 비교하면 입력점 1,024개에서는 Point-MAE가 앞섰고, 8,192개에서는 Point-GT-MAE가 앞섰다. 별도로 처음부터 학습한 그래프형 Point-GT는 투표 없이 92.6%를 기록했다.

저자들은 [BERT](/posts/bert-pre-training-of-deep-bidirectional-transfor/) 방식의 사전학습에서도 실험했으며, Point-GT와 다른 포인트 클라우드 Transformer에서 비슷한 손실 수렴 문제를 관찰했다고 보고했다.

## 실제 스캔과 소수샷 분류에서 두 거리 방식의 순위가 엇갈린다

ScanObjectNN은 잡음과 가림이 있는 실제 스캔 데이터다. 표 2에서 처음부터 학습한 Point-GT의 결과는 테스트 투표 없이 얻었다.

| 모델 | OBJ-BG 정확도 (%) | OBJ-ONLY 정확도 (%) | PB-T50-RS 정확도 (%) |
| --- | ---: | ---: | ---: |
| Transformer | 79.9 | 80.6 | 77.2 |
| Point-GT-G | 86.6 | 88.3 | 80.2 |
| Point-GT-DM | 87.6 | 88.6 | 81.7 |
| Point-BERT | 87.4 | 88.1 | 83.1 |
| Point-MAE | 90.0 | 88.3 | 85.2 |
| Point-GT-MAE | 90.7 | 89.5 | 85.7 |

실제 스캔 분류에서는 처음부터 학습한 DM이 세 변형 모두에서 G보다 높았다. Point-GT-MAE도 각 변형에서 표에 제시된 사전학습 비교군보다 높은 정확도를 기록했다.

ModelNet40의 소수샷 분류(few-shot classification)에서 $K$-way $N$-shot은 무작위로 고른 $K$개 클래스에서 클래스당 $N$개씩 뽑은 지원 집합(support set)으로 학습하고, 같은 클래스에서 별도로 뽑은 쿼리(query)로 평가하는 설정이다. 쿼리 표본 수는 선택한 클래스 수의 20배다. 표 3의 각 셀은 해당 설정에서 독립 실험 10회로 얻은 평균 정확도(%)를 표시하며, `±` 뒤의 값은 표준편차(%p)다.

| 모델 | 5-way 10-shot | 5-way 20-shot | 10-way 10-shot | 10-way 20-shot |
| --- | ---: | ---: | ---: | ---: |
| Transformer-rand | 87.8 ± 5.2 | 93.3 ± 4.3 | 84.6 ± 5.5 | 89.4 ± 6.3 |
| Point-GT-G-rand | 95.4 ± 2.5 | 96.7 ± 2.4 | 90.2 ± 5.4 | 93.0 ± 4.4 |
| Point-GT-DM-rand | 93.1 ± 3.9 | 96.1 ± 3.4 | 90.1 ± 5.6 | 92.5 ± 4.9 |
| Point-MAE | 96.3 ± 2.5 | 97.8 ± 1.8 | 92.6 ± 4.1 | 95.0 ± 3.0 |
| Point-GT-MAE | 96.3 ± 2.3 | 98.2 ± 1.5 | 92.8 ± 4.6 | 95.1 ± 3.6 |

처음부터 학습한 두 변형을 비교하면 G가 네 설정 모두에서 DM보다 높은 평균을 기록했다. MAE 사전학습 모델끼리는 5-way 10-shot에서 평균이 같았고, 나머지 설정에서 Point-GT-MAE의 평균이 0.1~0.4%p 높았다.

## 부품 분할은 범주 평균과 인스턴스 평균에서 다른 순위를 보인다

ShapeNetPart는 16개 범주의 16,881개 인스턴스로 구성된다. 실험에서는 인스턴스당 2,048개 점을 입력으로 사용했다. 분할 헤드는 4·8·12번째 트랜스포머 블록의 특징을 이어 붙인다. 연결한 특징에 평균 풀링과 최대 풀링을 각각 적용해 두 전역 특징을 만들고, 연결 특징을 입력점 수까지 업샘플링해 점별 라벨 예측에 쓴다.

표 4의 $\mathrm{mIoU}_C$는 범주별 IoU를 평균한 값이고, $\mathrm{mIoU}_I$는 인스턴스별 IoU를 평균한 값이다.

| 모델 | $\mathrm{mIoU}_C$ (%) | $\mathrm{mIoU}_I$ (%) | earphone IoU (%) |
| --- | ---: | ---: | ---: |
| Transformer | 83.42 | 85.1 | 80.8 |
| Point-BERT | 84.11 | 85.6 | 81.7 |
| Point-GT-G | 83.94 | 85.9 | 77.0 |
| Point-GT-DM | 84.15 | 85.8 | 78.1 |

두 Point-GT 변형은 모두 Point-BERT보다 인스턴스 평균이 높았다. 범주 평균에서는 DM이 Point-BERT를 앞섰고 G는 그 아래였다. earphone 범주에서는 Point-BERT가 두 변형보다 높았다. 거리 점수가 원래 3차원 표면의 경로 길이와 얼마나 일치하는지는 별도의 검증 문제다.
