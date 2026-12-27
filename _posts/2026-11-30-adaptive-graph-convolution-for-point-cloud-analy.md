---
title: "Adaptive Graph Convolution for Point Cloud Analysis"
seo_title: "AdaptConv 논문 리뷰: 점군을 위한 적응형 그래프 합성곱"
date: 2026-11-30 03:01:06 +0900
permalink: /posts/adaptive-graph-convolution-for-point-cloud-analy/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, graph-convolution, dynamic-kernel, segmentation]
description: "AdaptConv는 점 쌍의 특징에서 간선별 커널을 생성하고 좌표 쌍 벡터와 내적한다. ModelNet40 분류, ShapeNetPart 부위 분할, S3DIS Area 5 장면 분할의 결과를 비교한다."
related: [point-cloud-based-scene-segmentation-a-survey, point-transformer-v2-grouped-vector-attention-an]
paper:
  authors: "Haoran Zhou, Yidan Feng, Mingsheng Fang, Mingqiang Wei, Jing Qin, Tong Lu"
  venue: "ICCV 2021"
  institutions: ["Nanjing University", "Nanjing University of Aeronautics and Astronautics", "The Hong Kong Polytechnic University"]
  arxiv: "https://arxiv.org/abs/2108.08035v2"
  code: "https://github.com/hrzhou2/AdaptConv-master"
---

## 고정 그래프 커널과 점 쌍의 관계

포인트 클라우드(point cloud)에서는 중심점으로부터 비슷한 거리에 있는 이웃도 서로 다른 물체 부위에 속할 수 있다. 적응형 그래프 합성곱(Adaptive Graph Convolution, AdaptConv)은 중심점과 각 이웃의 특징을 바탕으로 간선마다 커널을 생성한다. 논문은 이 연산을 물체 분류, 물체 부위 분할, 실내 장면 분할에 적용한다.

복셀화(voxelization)는 불규칙한 점들을 격자로 옮겨 기존 합성곱을 적용할 수 있게 하지만, 메모리 비용이 커지고 세밀한 형상 정보가 손실될 수 있다. [PointNet](/posts/pointnet-deep-learning-on-point-sets-for-3d-clas/)은 점별 다층 퍼셉트론(multilayer perceptron, MLP)과 대칭 집계 함수로 점 집합을 직접 처리한다. [PointNet++](/posts/pointnet-deep-hierarchical-feature-learning-on-p/)는 이 연산을 국소 영역에 계층적으로 적용한다. [DGCNN](/posts/dynamic-graph-cnn-for-learning-on-point-clouds/)은 특징 공간에서 가까운 점을 이웃으로 연결하고 EdgeConv로 간선 특징을 계산한다.

표준 그래프 합성곱은 여러 간선에 같은 가중치 함수를 적용한다. 이 논문에서 비교하는 어텐션(attention) 방식은 공유 커널로 얻은 응답에 이웃별 또는 채널별 가중치를 준다. AdaptConv에서는 중심점과 이웃점의 현재 특징이 좌표 내적에 들어갈 계수를 결정한다. 논문에서 소개한 좌표 기반 동적 커널은 공간 좌표로 가중치 함수를 구성하며, AdaptConv의 커널 생성에는 학습된 특징이 쓰인다.

![고정 커널, 어텐션 가중치, AdaptConv의 간선별 커널 비교](/assets/img/posts/adaptive-graph-convolution-for-point-cloud-analy/figure1.png){: w="700" }
_그림 1. 표준 그래프 합성곱 (a), 어텐션 가중치 (b), AdaptConv 커널 (c)의 비교._

## 특징 쌍에서 커널을 만들고 좌표 쌍과 내적한다

점 $N$개의 좌표를 $X\in\mathbb{R}^{N\times3}$, 현재 층의 입력 특징을 $F\in\mathbb{R}^{N\times D}$로 둔다. $x_i\in\mathbb{R}^{3}$와 $f_i\in\mathbb{R}^{D}$는 같은 점 $i$에 대응한다. $k$-최근접 이웃($k$-nearest neighbors, KNN)으로 방향 그래프를 만들고, 중심점 $i$의 이웃 인덱스 집합을 $\mathcal{N}(i)$로 표기한다. 이 집합에는 자기 루프(self-loop)에 해당하는 $i$도 들어간다. 출력 채널은 $m=1,\ldots,M$이다.

식 (1)은 중심점 특징과 이웃의 상대 특징을 이어 붙인 $\Delta f_{ij}=[f_i,f_j-f_i]\in\mathbb{R}^{2D}$에서 채널 $m$의 커널을 생성한다. 앞부분은 중심점의 현재 특징을 담고, 뒷부분은 중심점에서 이웃으로 갈 때 특징이 어떻게 달라지는지 나타낸다.

$$
\hat e_{ijm}=g_m(\Delta f_{ij}),\qquad j\in\mathcal{N}(i).
\tag{1}
$$

한 층 안에서 간선들은 같은 함수 $g_m$을 공유한다. 입력 $\Delta f_{ij}$가 달라지면 생성되는 커널 $\hat e_{ijm}$도 달라질 수 있다. 저자들은 커널 생성 함수를 잔차 연결(residual connection)이 있는 2층 MLP로 구현했다.

식 (2)의 좌표 쌍 벡터 $\Delta x_{ij}=[x_i,x_j-x_i]\in\mathbb{R}^{6}$은 중심점 좌표와 상대 변위를 각각 세 성분씩 담는다. 커널은 이 벡터와 내적하므로 길이가 같아야 한다. 따라서 기본 설정에서 $g_m:\mathbb{R}^{2D}\to\mathbb{R}^{6}$이다. 두 벡터를 내적한 스칼라에 비선형 활성화 $\sigma$를 적용하면 출력 채널 하나의 간선 응답을 얻는다.

$$
h_{ijm}=\sigma\big(\langle\hat e_{ijm},\Delta x_{ij}\rangle\big).
\tag{2}
$$

식 (2)에서 상대 변위가 같은 간선도 중심점 좌표에 따라 다른 응답을 낼 수 있다. 자기 루프에서는 상대 특징과 상대 좌표가 모두 0이 되며, 각 입력 벡터의 앞부분에는 중심점 특징과 좌표가 남는다.

모든 채널의 응답을 이어 붙인 간선 특징은 $h_{ij}=[h_{ij1},\ldots,h_{ijM}]\in\mathbb{R}^{M}$이다. 식 (3)은 이웃 축에서 채널별 최댓값을 취해 중심점의 새 특징 $f'_i$를 계산한다. 채널마다 최대 응답을 낸 이웃이 다를 수 있다. 집계를 마치면 점 수는 유지되고 층 출력은 $F'\in\mathbb{R}^{N\times M}$이 된다.

$$
f'_i=\max_{j\in\mathcal{N}(i)}h_{ij}.
\tag{3}
$$

![점 쌍의 특징으로 커널을 만들고 좌표 내적과 이웃 풀링을 수행하는 AdaptConv](/assets/img/posts/adaptive-graph-convolution-for-point-cloud-analy/figure2.png){: w="800" }
_그림 2. 채널별 내적 응답을 모아 간선 특징을 구성하고, 이웃 풀링으로 중심점의 출력 특징을 얻는다._

이웃을 특징 공간에서 골랐더라도 내적에는 같은 인덱스 $i,j$에 대응하는 입력 좌표를 사용한다. 의사코드의 배열은 0부터 인덱싱한다. 커널 함수 배열 `g`에 $g_1,\ldots,g_M$을 순서대로 담으면 수식의 채널 $m$은 배열의 `m - 1`에 대응한다.

```text
for i in 0..N-1:
    edge = array(shape=(len(neighbors[i]), M))  # 이웃 × 출력 채널
    for slot, j in enumerate(neighbors[i]):
        feature_pair = concat(F[i], F[j] - F[i])  # 2D 성분
        coord_pair = concat(X[i], X[j] - X[i])    # 6 성분
        for m in 1..M:
            kernel = g[m - 1](feature_pair)
            edge[slot, m - 1] = sigma(dot(kernel, coord_pair))
    F_next[i] = max_over_neighbors(edge)          # M 성분
```

## 분류는 특징으로 이웃을 갱신하고 분할은 해상도를 복원한다

분류 모델은 점 수를 유지하면서 층마다 현재 특징을 기준으로 KNN을 다시 계산한다. 공간적으로 떨어진 점도 표현이 비슷해지면 이후 층에서 이웃이 될 수 있다. 여러 층의 특징을 연결한 뒤 1,024차원 공유 완전연결층을 적용하고, 점 전체에 대한 최대 풀링(max pooling)으로 물체 단위 특징을 얻는다.

분할 인코더는 합성곱층 다섯 개를 사용하며 마지막 층은 고정 커널의 GraphConv다. 그래프 풀링(graph pooling)에서는 최원점 샘플링(furthest point sampling)으로 점 수를 단계마다 약 4분의 1로 줄이고, 선택된 점에 대응하는 그래프를 다시 구성한다. 새 그래프의 점 특징은 이웃의 최대 풀링이나 AdaptConv로 집계할 수 있다. 깊은 층의 특징은 최근접 업샘플링(nearest upsampling)으로 원래 점 위치에 대응시킨다. 각 해상도에서 가져온 특징을 점별로 이어 붙여 분할 디코더에 전달한다.

![하단 왼쪽의 분류 경로와 오른쪽의 분할 디코더](/assets/img/posts/adaptive-graph-convolution-for-point-cloud-analy/figure3.png){: w="800" }
_그림 3. 하단 왼쪽은 분류 경로, 오른쪽은 분할 디코더다. 상단의 그래프 풀링으로 얻은 여러 해상도의 특징은 오른쪽 분할 경로에 전달된다._

## ModelNet40 분류 정확도와 파라미터 수

ModelNet40 분류 실험은 40개 범주의 CAD 모델 12,311개를 사용한다. 학습 모델은 9,843개, 평가 모델은 2,468개다. 물체마다 점 1,024개를 균일하게 샘플링해 $xyz$ 좌표를 입력하고, 이동·스케일 변경·점 위치 교란으로 학습 데이터를 증강한다. 기본 설정에서 모든 층의 이웃 수는 $k=20$이다. 학습은 모멘텀 0.9의 SGD와 배치 크기 32를 사용하며, 코사인 어닐링(cosine annealing)으로 학습률을 0.1에서 0.001까지 내린다.

아래는 논문의 표 1과 표 6에서 고른 비교다. mAcc는 클래스별 정확도의 평균, OA는 전체 정확도다. `—`는 해당 비교표에 값이 보고되지 않은 경우다.

| 방법 | 입력 | 점 수 | mAcc (%) | OA (%) | 파라미터 수 |
|---|---|---:|---:|---:|---:|
| PointNet | 좌표 | 1k | 86.0 | 89.2 | 3.5M |
| PointNet++ | 좌표, 법선 | 5k | — | 91.9 | 1.48M |
| DGCNN | 좌표 | 1k | 90.2 | 92.9 | 1.81M |
| SO-Net | 좌표, 법선 | 5k | — | 93.4 | — |
| KPConv | 좌표 | 6.8k | — | 92.9 | 14.3M |
| AdaptConv | 좌표 | 1k | 90.7 | 93.4 | 1.85M |

AdaptConv의 mAcc는 표 1에 보고된 값 중 가장 높았고, OA는 더 많은 점과 법선을 사용한 SO-Net과 공동으로 가장 높았다. 입력 속성과 점 수가 같은 DGCNN과 비교하면 mAcc와 OA가 각각 0.5%p 높고, 표 6의 보고값 기준으로 파라미터가 약 4만 개 더 많다. 실행 비용에는 층별 KNN 검색과 간선별 커널 생성도 들어간다.

## ShapeNetPart의 인스턴스별·범주별 IoU

ShapeNetPart의 물체는 16개 범주에 속하며 전체 부위 라벨은 50종이다. 실험은 물체당 2,048점을 샘플링하고 좌표와 법선을 입력한다. 물체 범주의 원-핫 벡터(one-hot vector)는 점별 특징에 결합한다. 식 (2)의 기본 내적 입력 $\Delta x_{ij}$는 공간 좌표로 구성한다.

평가에서는 한 물체에 속한 부위의 교집합 대 합집합 비율(intersection over union, IoU)을 평균해 물체별 IoU를 구한다. 표 2의 mIoU는 평가 인스턴스 전체를 평균한 값이고, mcIoU는 물체 범주별로 구한 IoU를 평균한 값이다.

| 방법 | mcIoU (%) | mIoU (%) |
|---|---:|---:|
| DGCNN | 82.3 | 85.2 |
| PointCNN | — | 86.1 |
| PointASNL | — | 86.1 |
| KPConv | 85.1 | 86.4 |
| AdaptConv | 83.4 | 86.4 |

AdaptConv와 [KPConv](/posts/kpconv-flexible-and-deformable-convolution-for-p/)의 인스턴스 평균은 같고, 범주별 평균에서는 KPConv가 1.7%p 높다. 이어폰의 IoU는 AdaptConv가 80.9%, KPConv가 77.8%이고, 로켓은 AdaptConv가 61.0%, KPConv가 69.0%다.

논문은 분할 모델이 학습한 표현을 보기 위해 비행기의 서로 다른 부위에 속한 두 점을 기준으로 잡는다. 두 점은 좌표 공간에서 가깝지만, 중간층에서는 기준점이 속한 부위에 따라 특징이 가까운 영역이 달라진다. 그림 6의 둘째 행에서는 공간적으로 떨어진 날개 위의 점들이 특징 공간에서 가까워지는 사례도 볼 수 있다.

![두 기준점에서 다른 점까지의 좌표 및 특징 거리와 부위 분할 결과](/assets/img/posts/adaptive-graph-convolution-for-point-cloud-analy/figure6.jpg){: w="800" }
_그림 6. 각 행의 별은 기준점이다. (a)–(e)의 빨간색과 노란색은 각각 기준점에서 가까운 점과 먼 점을 나타낸다. (f)는 분할 예측, (g)는 정답 라벨이다._

## S3DIS Area 5의 실내 장면 분할

S3DIS는 건물 세 곳의 실내 구역 여섯 개에 걸쳐 271개 방을 포함하며, 점마다 13종의 의미 라벨 중 하나가 붙는다. 논문은 나머지 구역과 다른 건물에 있는 Area 5를 평가에 사용한다. 학습 시 구형 영역을 무작위로 골라 점 수가 서로 다른 부분 점군을 배치로 묶는다. 평가 시 장면에서 구형 영역을 균일하게 선택하고, 한 점을 여러 차례 평가해 투표(voting)로 예측을 모은다. 입력 속성에는 RGB와 원래 높이가 포함된다.

표 4의 mIoU는 의미 클래스별 IoU의 평균이고, mAcc는 클래스별 정확도의 평균이다.

| 방법 | OA (%) | mAcc (%) | mIoU (%) |
|---|---:|---:|---:|
| GAC | 87.7 | — | 62.8 |
| PointASNL | 87.7 | 68.5 | 62.6 |
| KPConv | — | 72.8 | 67.1 |
| AdaptConv | 90.0 | 73.2 | 67.9 |

AdaptConv는 표 4에 보고된 값 중 세 종합 지표에서 각각 가장 높았다. 테이블 IoU는 AdaptConv가 91.5%, KPConv가 81.5%였고, 의자 IoU는 AdaptConv가 81.2%, KPConv가 91.0%였다. 들보(beam) IoU는 두 모델 모두 0.0%였다.

## ShapeNetPart에서 커널과 내적 입력을 바꾼 결과

표 3의 고정 커널 비교는 같은 ShapeNetPart 분할 네트워크에서 AdaptConv 층을 교체하고 $\Delta f_{ij}$ 입력과 나머지 구조를 유지한다. 내적 입력 비교에서는 특징 쌍을 바탕으로 간선별 커널을 생성하는 구조를 유지하며 식 (2)에 적용할 입력과 커널의 출력 차원을 함께 바꾼다.

| 설정 | 교체한 연산 또는 내적 입력 | mcIoU (%) | mIoU (%) |
|---|---|---:|---:|
| GraphConv | 공유 고정 커널 | 81.9 | 85.5 |
| Attention Point | 고정 커널과 이웃별 가중치 | 78.0 | 83.3 |
| Attention Channel | 고정 커널과 채널별 가중치 | 77.9 | 83.0 |
| Feature | 현재 층의 특징 쌍 | 82.2 | 85.9 |
| Normal | 법선 쌍 | 83.2 | 86.2 |
| Initial attributes | 좌표와 법선을 결합한 쌍 | 83.2 | 86.1 |
| AdaptConv | 좌표 쌍 | 83.4 | 86.4 |

이 구성에서 두 어텐션 변형은 GraphConv보다 두 지표가 낮았다. 기본 AdaptConv는 GraphConv 대비 mcIoU가 1.5%p, mIoU가 0.9%p 높았다. 내적 입력을 바꾼 비교에서는 좌표를 사용한 설정의 두 평균이 가장 높았고, 법선만 내적에 사용한 설정과의 차이는 두 지표에서 각각 0.2%p였다.

식 (2)의 내적에 좌표와 법선을 함께 쓰면 중심점과 상대 성분에 각각 여섯 값이 들어가므로 출력 채널당 커널은 12차원이다. $\Delta f_{ij}$를 내적에 쓰는 Feature에서는 $g_m:\mathbb{R}^{2D}\to\mathbb{R}^{2D}$가 된다. 간선 하나에서 출력 채널 $M$개 각각에 기본형은 커널 성분 6개를, Feature는 $2D$개를 만든다. Feature의 커널 크기는 층의 특징 차원 $D$에 따라 커진다. 저자들은 이 변형이 커널 생성에 쓰인 특징을 내적에서 다시 사용하며, 고차원 특징을 사용하면 학습 계산 그래프가 커져 메모리와 연산 부담이 증가한다고 설명한다.

## ModelNet40의 점 누락·잡음 실험과 이웃 수 비교

강건성 비교에서 AdaptConv, GraphConv, 점별 어텐션 모델은 모두 약 1,000점과 $k=20$으로 학습한다. 밀도 실험은 평가 시 점을 무작위로 제거하고, 잡음 실험은 점군 반지름에 맞춰 표준편차를 정한 가우시안 잡음(Gaussian noise)을 추가한다. 그림 5에서 입력 점 수가 크게 줄거나 잡음 수준이 높아질수록 세 모델 모두 OA가 떨어진다. 이 구간에서 AdaptConv는 두 비교 모델보다 높은 OA를 유지한다.

![ModelNet40에서 입력 점 수와 잡음 수준을 바꾼 전체 정확도 비교](/assets/img/posts/adaptive-graph-convolution-for-point-cloud-analy/figure5.png){: w="700" }
_그림 5. 왼쪽은 평가에 남긴 점 수, 오른쪽은 가우시안 잡음 수준에 따른 전체 정확도다._

표 5는 분류 모델의 이웃 수 $k$를 바꿔 비교한 결과다.

| 이웃 수 $k$ | mAcc (%) | OA (%) |
|---:|---:|---:|
| 5 | 89.4 | 92.8 |
| 10 | 90.7 | 93.2 |
| 20 | 90.7 | 93.4 |
| 40 | 90.4 | 93.0 |

각 점에 이웃이 $k$개씩 있으면 식 (2)는 층당 $NkM$번의 내적을 수행한다. 같은 점 수와 출력 채널 수에서 $k=10$은 $k=20$의 절반만큼 내적하며, mAcc는 같고 OA는 0.2%p 낮았다. $k=40$에서는 $k=20$보다 두 지표가 낮았다. 저자들은 점 밀도가 주어진 상태에서 이웃 범위를 지나치게 넓히면 집계 결과에서 국소 정보가 희석될 수 있다고 설명한다.
