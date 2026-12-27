---
title: "Point Transformer"
seo_title: "Point Transformer 논문 리뷰: 벡터 어텐션으로 3D 점군 처리"
date: 2026-12-05 10:00:00 +0900
permalink: /posts/point-transformer/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, self-attention, semantic-segmentation, transformer]
description: "3D 점군의 kNN 이웃 안에서 채널별 벡터 어텐션과 학습형 상대 위치 인코딩을 계산하는 Point Transformer를 식 (1)~(4), U-Net형 백본, S3DIS·ModelNet40·ShapeNetPart 결과와 S3DIS Area 5 통제 실험 순으로 정리한다."
related: [point-transformer-v2-grouped-vector-attention-an, point-transformer-v3-simpler-faster-stronger]
paper:
  authors: "Hengshuang Zhao, Li Jiang, Jiaya Jia, Philip Torr, Vladlen Koltun"
  venue: "ICCV 2021"
  institutions: ["University of Oxford", "The University of Hong Kong", "The Chinese University of Hong Kong", "Intel Labs"]
  notable_authors: ["Philip H. S. Torr", "Vladlen Koltun", "Jiaya Jia"]
---

Point Transformer는 3D 점군(point cloud)을 3D 좌표가 붙은 특징 벡터의 집합으로 다룬다. 각 점의 k-최근접 이웃(k nearest neighbors, kNN) 안에서 자기 어텐션(self-attention)을 계산하는 층을 설계하고, 어텐션 가중치는 채널마다 따로 만드는 벡터 어텐션(vector attention) 방식으로 만든다. 두 점의 좌표 차는 학습형 MLP로 인코딩해, 가중치를 만드는 갈래와 집계되는 특징 갈래 양쪽에 더한다. 논문은 이 층과 점별 변환·풀링으로 합성곱 없는 분할·분류 백본을 구성하고, S3DIS Area 5 의미 분할(semantic segmentation)에서 mIoU 70.4%, ModelNet40 형상 분류에서 OA 93.7%, ShapeNetPart 부품 분할에서 instance mIoU 86.6%를 보고한다.

## 전역 스칼라 어텐션이 대규모 점군 장면에서 막힌 지점

점군은 정규 격자 위의 픽셀과 다르다. 연속 공간에 흩어진 순서 없는 점의 집합이어서 이산 합성곱(discrete convolution)을 그대로 적용할 수 없다. 논문은 이 문제에 대한 기존 접근을 세 계열로 나눈다.

- **투영 기반 방법**: 점군을 여러 이미지 평면에 투영한 뒤 2D CNN으로 특징을 뽑는다. 투영 단계에서 점군 내부의 기하 정보가 평면으로 뭉개지고, 투영 평면 선택과 3D 가림(occlusion)이 정확도를 좌우할 수 있다.
- **복셀 기반 방법**: 3D 복셀화 뒤 3D 합성곱을 적용한다. 해상도에 따라 복셀 수가 세제곱으로 늘어나는 비용은 점유된 복셀에서만 커널을 계산하는 희소 합성곱(sparse convolution)으로 줄였지만, 복셀 격자로 양자화하면서 기하 세부를 잃을 수 있다.
- **점 기반 방법**: 점을 직접 입력으로 받는다. [PointNet](/posts/pointnet-deep-learning-on-point-sets-for-3d-clas/)은 점별 MLP와 풀링으로 집합 특징을 모으고, [PointNet++](/posts/pointnet-deep-hierarchical-feature-learning-on-p/)는 이를 계층적 공간 구조 안에서 적용한다. [DGCNN](/posts/dynamic-graph-cnn-for-learning-on-point-clouds/) 같은 그래프 계열은 kNN 그래프 위에서 메시지를 전달한다. [KPConv](/posts/kpconv-flexible-and-deformable-convolution-for-p/)·PointConv 같은 연속 합성곱(continuous convolution) 계열은 입력 좌표로부터 합성곱 가중치를 만든다.

자기 어텐션에 주목한 이유로 논문은 두 가지를 든다. 하나는 트랜스포머와 자기 어텐션 네트워크가 시퀀스와 2D 이미지에서 합성곱 네트워크에 맞먹거나 앞서는 결과를 냈다는 점이다. 다른 하나는 연산자의 형태다. 자기 어텐션은 원소들의 집합 위에서 정의되는 집합 연산자이고, 위치 정보는 각 원소의 속성으로 주어진다. 점군은 위치 속성을 가진 점의 집합이므로 이 구조와 그대로 맞물린다. 점군에 어텐션을 적용한 선행 연구도 있었다. 논문은 그 한계를 세 축으로 정리하고 각 축에 대응하는 설계를 내놓는다.

| 설계 축 | 기존 점군 어텐션 연구 (A-SCN, Point2Sequence, PAT, Set Transformer) | Point Transformer |
|---|---|---|
| 어텐션 범위 | 점군 전체에 전역(global) 적용. 계산량이 커서 대규모 장면에 쓰기 어려움 | 각 점의 kNN 이웃 안에서만 적용 |
| 가중치 형태 | 스칼라 내적(scalar dot-product). 모든 채널이 같은 집계 가중치를 공유 | 채널마다 다른 벡터 가중치 |
| 위치 정보 | 논문은 선행 접근이 위치 정보를 생략했다고 지적 | 학습형 상대 위치 인코딩 |

어텐션 범위의 차이는 합의 범위를 세면 비용 차이로 드러난다. 뒤의 식 (1)처럼 합을 전체 집합에 대해 취하면 점 $N$개에 대해 $N^2$개의 점 쌍을 평가해야 한다. 식 (3)처럼 각 점의 이웃을 $k$개로 제한하면 $Nk$개로 줄어든다. 이 셈에는 kNN 이웃을 찾는 비용이 들어 있지 않다.

어텐션을 국소 이웃 안에서 계산하는 방식은 이미지 연구의 관행을 따른 것이다. Hu et al., Ramachandran et al., Zhao et al.이 국소 이미지 패치 안에서 어텐션을 계산했다. 채널별 가중치는 Zhao et al.이 이미지 인식용으로 제안한 벡터 자기 어텐션을 기반으로 한다.

## 내적 대신 뺄셈: 식 (1)에서 식 (3)으로 이어지는 벡터 어텐션

세 식에 공통으로 쓰이는 기호는 다음과 같다.

| 기호 | 정의 |
|---|---|
| $\mathcal{X}=\{\mathbf{x}_i\}_i$ | 특징 벡터의 집합. 점 $i$의 특징이 $\mathbf{x}_i$ |
| $\mathbf{p}_i$ | 점 $i$의 3D 좌표 |
| $\mathbf{y}_i$ | 점 $i$의 출력 특징 |
| $\varphi, \psi, \alpha$ | 점별 특징 변환. 일반형에서는 선형 투영이나 MLP이고, point transformer 층(논문 Figure 2)에서는 선형 |
| $\delta$ | 위치 인코딩 함수 |
| $\rho$ | softmax 같은 정규화 함수 |
| $\beta$ | 관계 함수 (예: 뺄셈) |
| $\gamma$ | 관계를 어텐션 벡터로 바꾸는 매핑. point transformer 층에서는 선형층 2개와 ReLU 1개로 된 MLP |
| $\mathcal{X}(i)$ | $\mathbf{x}_i$의 국소 이웃, 구체적으로 k-최근접 이웃. $\mathcal{X}(i) \subseteq \mathcal{X}$ |

$$
\mathbf{y}_i = \sum_{\mathbf{x}_j \in \mathcal{X}} \rho\big(\varphi(\mathbf{x}_i)^\top \psi(\mathbf{x}_j) + \delta\big)\, \alpha(\mathbf{x}_j) \tag{1}
$$

식 (1)은 스칼라 어텐션(scalar attention)이다. $\varphi(\mathbf{x}_i)^\top \psi(\mathbf{x}_j)$는 점 쌍 $(i, j)$마다 숫자 하나다. 정규화된 이 숫자가 $\alpha(\mathbf{x}_j)$ 벡터 전체에 곱해지므로, 이웃 $j$의 특징은 모든 채널이 같은 비율로 섞인다. 논문은 기존 점군 어텐션에서 "채널들이 같은 집계 가중치를 공유한다"고 지적하는데, 이 곱이 바로 그 성질이다.

식 (2)의 벡터 어텐션은 가중치를 만드는 경로를 바꾼다.

$$
\mathbf{y}_i = \sum_{\mathbf{x}_j \in \mathcal{X}} \rho\big(\gamma(\beta(\varphi(\mathbf{x}_i), \psi(\mathbf{x}_j)) + \delta)\big) \odot \alpha(\mathbf{x}_j) \tag{2}
$$

관계 함수 $\beta$가 두 변환 특징의 관계를 벡터로 내놓고, 매핑 $\gamma$가 그 벡터를 어텐션 벡터로 바꾼다. 곱이 원소별 곱 $\odot$이므로 가중치는 $\alpha(\mathbf{x}_j)$의 채널마다 따로 작용한다.

식 (3)의 point transformer 층은 식 (2)를 세 군데에서 바꾼 형태다. $\beta$를 뺄셈으로 정하고, 합의 범위를 $\mathbf{x}_i$의 kNN 이웃 $\mathcal{X}(i)$로 줄이고, 위치 인코딩 $\delta$를 어텐션 갈래와 특징 갈래 양쪽에 더한다.

$$
\mathbf{y}_i = \sum_{\mathbf{x}_j \in \mathcal{X}(i)} \rho\big(\gamma(\varphi(\mathbf{x}_i) - \psi(\mathbf{x}_j) + \delta)\big) \odot \big(\alpha(\mathbf{x}_j) + \delta\big) \tag{3}
$$

같은 정의를 채널 단위로 풀어쓰면 각 항의 역할이 갈라진다. 식 (4)에서 $\delta$는 점 쌍 $(i, j)$마다 정해지므로 $\boldsymbol{\delta}_{ij}$로 쓴다. 식 (3)의 표기를 따라 어텐션 벡터를 $\mathbf{w}_{ij} = \rho\big(\gamma(\varphi(\mathbf{x}_i) - \psi(\mathbf{x}_j) + \boldsymbol{\delta}_{ij})\big)$로 두면, 출력의 $c$번째 채널은 다음과 같다.

$$
y_{i,c} = \sum_{\mathbf{x}_j \in \mathcal{X}(i)} w_{ij,c}\,\big(\alpha(\mathbf{x}_j)_c + \delta_{ij,c}\big)
$$

식 (1)에서는 $w_{ij,c}$ 자리에 채널 $c$와 무관한 스칼라 하나가 들어가고, 값 쪽에는 $\delta$가 더해지지 않는다. 이 전개에서 각 항은 다음 일을 맡는다.

- $\varphi(\mathbf{x}_i) - \psi(\mathbf{x}_j)$: 기준 점 $i$와 이웃 $j$의 특징 관계다. 내적은 이 관계를 숫자 하나로 접는다. 뺄셈은 벡터 차원을 유지하므로 $\gamma$가 채널 수만큼의 가중치를 만들 입력이 남는다.
- $\boldsymbol{\delta}_{ij}$: 두 점의 상대 위치다. 첫째 갈래에서는 가중치가 특징 차뿐 아니라 상대 위치에도 의존하게 한다. 둘째 갈래에서는 집계되는 값 자체에 상대 위치 정보를 싣는다.
- $\gamma$: 관계 벡터를 채널별 가중치로 바꾸는 비선형 매핑이다.
- $\rho$: 가중치를 정규화한다. 논문은 softmax 같은 정규화 함수라고만 정의하며, 어느 축으로 정규화하는지는 아래 구현 절에서 다룬다.
- $\odot$와 $\sum$: 채널별 가중치로 이웃 값을 모은다.

식 (3)이 정의되려면 벡터 차원이 맞아야 한다.

- $\varphi(\mathbf{x}_i) - \psi(\mathbf{x}_j) + \boldsymbol{\delta}_{ij}$에서 세 벡터는 같은 차원이어야 한다.
- 같은 $\boldsymbol{\delta}_{ij}$가 $\alpha(\mathbf{x}_j)$에도 더해지므로 $\alpha$의 출력도 그 차원이어야 한다.
- $\odot$ 때문에 $\gamma$의 출력도 같은 차원이어야 한다.

이 공통 차원을 $d$라 하면 각 변환의 입출력이 정해진다. $\varphi, \psi, \alpha$는 입력 특징을 $d$차원으로, 식 (4)의 $\theta$는 3차원 좌표 차를 $d$차원으로, $\gamma$는 $d$차원을 $d$차원으로 보낸다. 식이 정하는 것은 이 일치 조건까지이고 $d$의 값은 아니다.

$\mathbf{y}_i$는 $\mathcal{X}(i)$의 원소에 대한 합이므로 이웃이 나열되는 순서와 무관하다. 같은 $\varphi, \psi, \alpha, \gamma, \theta$가 원소마다 적용되므로 이웃 수가 달라도 식이 그대로 정의된다. 논문이 이 층을 순열(permutation)과 원소 수(cardinality)에 불변이라고 부르는 성질은 이 구조와 대응한다.

![Point transformer 층의 구성](/assets/img/posts/point-transformer/figure2.png){: w="500" }
_그림 1. 논문 Figure 2. 입력 (x, p)에 φ·ψ·α 선형 변환과 δ·γ MLP를 적용해 출력 (y, p)를 내는 point transformer 층으로, 식 (3)의 계산 경로와 대응한다._

## 좌표 차를 MLP로 바꾸는 위치 인코딩과 두 갈래 주입

시퀀스나 이미지 격자의 위치 인코딩은 사인·코사인 함수나 정규화된 범위 값처럼 손으로 설계된다. 3D 점군에서는 좌표 자체가 위치 인코딩의 후보가 된다. 논문은 여기서 더 나아가 좌표 차를 학습형 함수에 통과시킨다.

$$
\delta = \theta(\mathbf{p}_i - \mathbf{p}_j) \tag{4}
$$

$\theta$는 선형층 2개와 ReLU 1개로 된 MLP이고, 다른 하위 네트워크와 함께 종단간(end-to-end)으로 학습된다.

$\theta$의 입력은 $\mathbf{p}_i - \mathbf{p}_j$뿐이다. 모든 점을 같은 벡터 $\mathbf{t}$만큼 옮겨도 $(\mathbf{p}_i + \mathbf{t}) - (\mathbf{p}_j + \mathbf{t}) = \mathbf{p}_i - \mathbf{p}_j$이므로 $\boldsymbol{\delta}_{ij}$는 바뀌지 않는다. 다만 이 성질은 위치 인코딩 항에 한정된다. 네트워크 전체의 거동은 입력 특징 $\mathbf{x}$에 무엇이 들어가는지에 따라 달라지므로, 식 (4)만으로 네트워크가 평행이동에 불변이라고 할 수는 없다.

같은 $\delta$를 두 갈래에 모두 더한 근거로 논문은 실험 결과를 든다. 위치 인코딩이 어텐션 생성 갈래와 특징 변환 갈래 모두에서 중요하다는 것을 확인했기 때문에 식 (3)이 양쪽에 넣는다는 설명이다. 한쪽 갈래에만 넣은 변형의 수치(Table 6)는 통제 실험 절의 표에 함께 정리했다.

## 이웃 축 k가 붙는 (N, k, d) 텐서로 옮긴 point transformer 층

식 (3)을 점 $N$개에 대해 한꺼번에 계산하면, 쌍마다 정의되는 중간 값에 모두 이웃 축이 붙는다. 아래 의사코드는 식 (3)·(4)의 정의를 계산 순서로 풀어쓴 것이다. kNN 탐색은 층 밖에서 끝났다고 보고 이웃 인덱스를 입력으로 받는다.

```python
# x:   (N, C_in)  점별 입력 특징
# p:   (N, 3)     점별 3D 좌표
# idx: (N, k)     점마다 k-최근접 이웃의 인덱스 (논문 설정 k = 16)
# phi, psi, alpha: 점별 선형 변환, C_in -> d
# theta: 3 -> d, gamma: d -> d   (각각 선형층 2개 + ReLU 1개)

def point_transformer_layer(x, p, idx):
    q = phi(x)                                   # (N, d)
    kn = psi(x)[idx]                             # (N, k, d)  psi(x_j), x_j in X(i)
    v = alpha(x)[idx]                            # (N, k, d)  alpha(x_j)
    delta = theta(p[:, None, :] - p[idx])        # (N, k, d)  식 (4), 점 쌍마다 하나
    logits = gamma(q[:, None, :] - kn + delta)   # (N, k, d)  식 (3)의 어텐션 갈래
    w = rho(logits, axis=1)                      # (N, k, d)  이웃 축 정규화
    y = (w * (v + delta)).sum(axis=1)            # (N, d)     같은 delta를 특징 갈래에도 더함
    return y
```

식을 코드로 옮길 때 확인할 지점은 네 가지다.

**정규화 축.** 논문이 $\rho$에 주는 정의는 "softmax 같은 정규화 함수"까지다. 식 (3)의 합이 이웃 $j$에 대해 취해지므로 위 코드는 이웃 축(`axis=1`)으로 정규화했다. 이렇게 하면 각 채널 $c$에서 $\sum_j w_{ij,c} = 1$이 되어, $y_{i,c}$는 이웃 값들의 채널별 가중 평균이 된다. 이 축 선택은 식의 합 방향에 맞춘 해석이다. 채널 축으로 정규화하면 식 (3)과 표기는 같아도 다른 연산이 된다.

**위치 인코딩 공유.** 식 (3)의 두 $\delta$는 같은 기호이므로 $\theta$의 출력 하나를 두 갈래에 함께 쓴다. 갈래마다 별도의 인코더를 두면 식 (3)과 다른 모델이 된다.

**중간 텐서 크기.** 스칼라 어텐션은 쌍마다 가중치가 하나라서 가중치 텐서가 $(N, k)$다. 식 (3)에서는 로짓·가중치·위치 인코딩이 모두 $(N, k, d)$다. 채널별 가중치의 대가가 이 텐서에 있다. 논문이 실험에서 수치로 제시하는 비용 지표는 파라미터 수이므로, 이 텐서가 실제 학습 메모리에 주는 부담은 논문 근거로 가늠할 수 없다.

**이웃 수 공유.** 3.5절은 전이 다운 모듈의 kNN 그래프도 3.2절과 같은 $k$를 쓰며, 전 구간에서 $k = 16$이라고 밝힌다.

## 다섯 단계 인코더와 FPS·보간 전이 모듈로 짠 U-Net형 백본

잔차 point transformer 블록은 point transformer 층, 선형 투영, 잔차 연결(residual connection)로 구성된다. 논문 Figure 4(a)에서 주 경로는 선형층 → point transformer 층 → 선형층 순서이고, 블록 입력이 두 번째 선형층의 출력에 더해져 블록 출력이 된다. 논문은 이 선형 투영이 차원을 줄여 처리를 가속할 수 있다고 설명한다. 잔차 합이 정의되려면 두 번째 선형층은 블록 입력과 같은 차원으로 출력해야 한다. 블록의 입력은 3D 좌표 $\mathbf{p}$가 딸린 특징 $\mathbf{x}$이고, 출력은 같은 좌표 $\mathbf{p}$ 위의 새 특징 $\mathbf{y}$다. 논문은 전처리나 보조 갈래에도 합성곱을 쓰지 않으며, 네트워크 전체가 point transformer 층, 점별 변환, 풀링으로 이루어진다고 밝힌다.

분할과 분류의 특징 인코더는 점 집합을 점차 줄여 가는 다섯 단계로 구성된다. 단계별 다운샘플링 비율은 [1, 4, 4, 4, 4]다.

| 단계 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 점 수 | $N$ | $N/4$ | $N/16$ | $N/64$ | $N/256$ |
| 특징 차원 (논문 Figure 3 표기) | 32 | 64 | 128 | 256 | 512 |

논문 Figure 3에서 첫 단계는 MLP 뒤에 point transformer 블록이 오고, 이후 인코더 단계는 전이 다운 뒤에 point transformer 블록이 붙는다. 분할 구조는 가장 낮은 해상도($N/256$, 512)에서 MLP와 point transformer 블록을 한 번 더 거친 뒤, 전이 업과 point transformer 블록으로 된 디코더 단계를 지난다. 단계마다 블록을 몇 번 반복하는지는 그림과 본문 어디에도 숫자로 적혀 있지 않다. 논문은 단계 수와 다운샘플링 비율을 응용에 따라 바꿀 수 있고, 예를 들어 빠른 처리를 위한 경량 백본을 만들 수 있다고 적지만, 그런 변형의 실험 결과는 보고하지 않는다.

![분할·분류용 point transformer 네트워크](/assets/img/posts/point-transformer/figure3.jpg){: w="800" }
_그림 2. 논문 Figure 3. 위는 의미 분할용 U-Net형 구조, 아래는 같은 인코더 뒤에 전역 평균 풀링을 붙인 분류 구조로, 단계별 점 수와 특징 차원 표기를 확인할 수 있다._

**전이 다운(transition down)** 은 점 집합 $P_1$에서 더 작은 집합 $P_2$로 넘어간다. 먼저 $P_1$에서 최원점 샘플링(farthest point sampling, FPS)으로 고르게 퍼진 부분집합 $P_2 \subset P_1$을 필요한 크기만큼 고른다. 이어 $P_1$ 위에 kNN 그래프를 만든다. 각 입력 특징은 선형 변환, 배치 정규화(batch normalization), ReLU를 거친다. 마지막으로 $P_2$의 각 점마다 $P_1$에 있는 $k$개 이웃의 특징을 최대 풀링(max pooling)한다.

**전이 업(transition up)** 은 의미 분할 같은 밀집 예측을 위해 인코더에 대칭 디코더를 붙인 U-Net 설계에서 쓰인다. 3.5절 본문 표기로는 다운샘플된 집합 $P_2$의 특징을 상위 집합 $P_1 \supset P_2$로 옮기는 모듈이다. 입력 점 특징은 선형층, 배치 정규화, ReLU를 거친 뒤 삼선형 보간(trilinear interpolation)으로 $P_1$에 옮겨지고, 스킵 연결(skip connection)로 들어온 대응 인코더 단계의 특징과 합산된다. 보간 가중치를 계산하는 구체적인 방식은 이 절에 적혀 있지 않다. 논문 Figure 4(c)를 읽을 때는 두 가지를 본문과 구분해야 한다. 그림에는 스킵 연결로 들어오는 인코더 특징 쪽에도 별도의 선형층이 그려져 있지만, 3.5절 본문은 선형층·배치 정규화·ReLU를 보간되는 특징의 처리 순서로만 서술한다. 또 그림은 보간 전 저해상도 집합을 p1, 출력 쪽 고해상도 집합을 p2로 표기해 본문의 $P_1$·$P_2$와 이름이 반대다.

![point transformer 블록과 전이 모듈의 세부 구조](/assets/img/posts/point-transformer/figure4.png){: w="700" }
_그림 3. 논문 Figure 4. 왼쪽부터 (a) 선형층–point transformer 층–선형층에 잔차 연결을 더한 블록, (b) FPS·kNN·국소 최대 풀링으로 된 전이 다운, (c) 보간과 합산으로 된 전이 업이다. 점 수가 바뀌는 지점은 (b)와 (c)다._

출력부는 과제마다 다르다. 의미 분할은 마지막 디코더 단계의 점별 특징에 MLP를 적용해 점별 로짓을 얻는다. 분류는 점별 특징을 전역 평균 풀링(global average pooling)해 점 집합 전체의 특징 벡터 하나를 만들고, MLP로 클래스 로짓을 얻는다.

## S3DIS Area 5에서 mIoU 70%를 넘긴 결과와 클래스별 예외

S3DIS는 세 건물, 여섯 구역(area)에 걸친 방 271개의 스캔이다. 각 점에 천장·바닥·테이블 등 13개 범주 중 하나의 레이블이 붙는다. 평가는 두 방식으로 한다. 하나는 Area 5를 학습에서 빼고 시험에 쓰는 방식이고, 다른 하나는 6-fold 교차 검증이다. 지표는 클래스별 IoU의 평균(mIoU), 클래스별 정확도의 평균(mAcc), 점 단위 전체 정확도(OA)다.

구현은 PyTorch다. 옵티마이저는 SGD이고 모멘텀 0.9, 가중치 감쇠 0.0001을 쓴다. S3DIS에서는 40K 반복을 학습한다. 초기 학습률 0.5를 24K와 32K 스텝에서 각각 10배씩 낮춘다.

| 방법 (Table 1에서 발췌, Area 5) | OA (%) | mAcc (%) | mIoU (%) |
|---|---|---|---|
| PointNet | – | 49.0 | 41.1 |
| PointWeb | 87.0 | 66.6 | 60.3 |
| HPEIN | 87.2 | 68.3 | 61.9 |
| MinkowskiNet | – | 71.7 | 65.4 |
| KPConv | – | 72.8 | 67.1 |
| Point Transformer | 90.8 | 76.5 | 70.4 |

Area 5에서 Point Transformer의 mIoU는 KPConv의 67.1%에서 70.4%로 3.3%p 높다. 논문은 이 모델이 70% mIoU를 처음 넘겼다고 적는다. Table 1의 비교 대상은 여러 계열을 포함한다. MLP 기반(PointNet), 복셀 기반(SegCloud), 그래프 기반(SPGraph), 어텐션 기반(PAT), 희소 합성곱([MinkowskiNet](/posts/4d-spatio-temporal-convnets-minkowski-convolutio/)), 연속 합성곱(KPConv)이 모두 들어 있다.

OA·mAcc·mIoU 세 지표에서는 값을 보고한 모든 비교 방법보다 높다. 클래스별 IoU로 내려가면 ceiling, wall, door, table, bookcase, board, clutter의 7개 클래스에서는 표의 모든 방법보다 높지만, 나머지 6개 클래스에서는 더 높은 값을 보고한 방법이 있다.

| 클래스 | Point Transformer IoU (%) | 더 높은 값을 보고한 방법 (Table 1) |
|---|---|---|
| floor | 98.5 | MinkowskiNet 98.7 |
| beam | 0.0 | PAT 1.0, PCCN 0.3, PointNet 0.1 |
| column | 38.0 | SPGraph 42.8, PAT 41.5 |
| window | 63.4 | PAT 85.1, PCCN 69.5, HPEIN 65.3 |
| chair | 82.4 | KPConv 91.0, MinkowskiNet 89.8, PointWeb 88.3, HPEIN 87.7, PAT 83.6 |
| sofa | 74.3 | KPConv 75.4 |

beam은 표의 모든 방법이 1.0 이하로, Area 5 평가에서 표에 실린 어떤 방법도 거의 분할하지 못한 클래스다.

| 방법 (Table 2에서 발췌, 6-fold) | OA (%) | mAcc (%) | mIoU (%) |
|---|---|---|---|
| PointWeb | 87.3 | 76.2 | 66.7 |
| RandLA-Net | 88.0 | 82.0 | 70.0 |
| KPConv | – | 79.1 | 70.6 |
| Point Transformer | 90.2 | 81.9 | 73.5 |

6-fold 교차 검증에서 mIoU는 KPConv의 70.6%에서 73.5%로 2.9%p 높다. 본문은 두 평가 방식의 모든 지표에서 이전 모델보다 높다고 적는다. 그러나 Table 2의 mAcc 열에서는 RandLA-Net이 82.0, Point Transformer가 81.9다.

파라미터 수는 Point Transformer가 4.9M이다. 논문이 함께 제시한 KPConv는 14.9M, SparseConv는 30.1M이다. 이 비교에는 연산량이나 실행 시간이 함께 제시되지 않는다.

![S3DIS 의미 분할 시각화](/assets/img/posts/point-transformer/figure5.jpg){: w="800" }
_그림 4. 논문 Figure 5. 좌우 두 묶음이 각각 왼쪽부터 입력, 정답, Point Transformer 예측을 나란히 둔 S3DIS 장면이고, 아래 범례가 13개 클래스의 색을 나타낸다. 논문은 의자 다리, 게시판 윤곽, 출입구 테두리 같은 세부 구조를 예측이 따라간다고 서술한다._

## ModelNet40 OA 93.7%와 ShapeNetPart에서 엇갈린 두 mIoU

ModelNet40은 40개 범주의 CAD 모델 12,311개로, 학습 9,843개와 시험 2,468개로 나뉜다. 데이터 준비는 Qi et al.(PointNet++)의 절차를 따른다. 각 CAD 모델에서 점을 균일하게 샘플링하고 메시의 법선 벡터를 함께 쓴다. 지표는 범주별 정확도의 평균(mAcc)과 전체 정확도(OA)다. 학습은 200 에폭이며, 초기 학습률 0.05를 120, 160 에폭에서 각각 10배씩 낮춘다. ShapeNetPart도 같은 스케줄을 쓴다.

| 방법 (Table 3에서 발췌) | 입력 | mAcc (%) | OA (%) |
|---|---|---|---|
| MVCNN | image | – | 90.1 |
| PointNet | point | 86.2 | 89.2 |
| DGCNN | point | 90.2 | 92.2 |
| Point2Sequence | point | 90.4 | 92.6 |
| KPConv | point | – | 92.9 |
| InterpCNN | point | – | 93.0 |
| Point Transformer | point | 90.6 | 93.7 |

OA는 표의 모든 방법보다 높다. mAcc는 값을 보고한 방법끼리만 비교된다. KPConv, InterpCNN을 포함한 여러 방법은 표에서 mAcc가 '–'로 표시되어 있고, 값이 있는 방법 중에서는 Point2Sequence 90.4, DGCNN 90.2보다 높다. Table 3의 입력 열은 voxel·image·point만 구분한다. 비교 방법이 법선 벡터를 함께 썼는지는 표에 표시되지 않으므로, 입력 구성이 같은 조건의 비교인지는 이 표만으로 판단할 수 없다.

학습된 표현은 형상 검색으로도 확인한다. 출력 특징 공간에서 최근접 이웃을 찾는 방식이다(논문 Figure 6). 논문은 검색된 형상이 질의와 매우 비슷하고, 다를 때도 책상 다리처럼 의미상 덜 두드러진 측면에서 다르다고 서술한다. 이는 정성적 관찰이며 검색 정확도 수치는 제시되지 않는다.

ShapeNetPart는 16개 범주의 3D 모델 16,880개로, 학습 14,006개와 시험 2,874개로 나뉜다. 범주당 부품 수는 2~6개이고 전체 부품은 50종이다. 기존 연구와 맞추기 위해 Qi et al.이 만든 샘플링 점 집합을 쓰고, category mIoU와 instance mIoU를 보고한다.

| 방법 (Table 4에서 발췌) | cat. mIoU (%) | ins. mIoU (%) |
|---|---|---|
| PointNet | 80.4 | 83.7 |
| PointCNN | 84.6 | 86.1 |
| InterpCNN | 84.0 | 86.3 |
| KPConv | 85.1 | 86.4 |
| Point Transformer | 83.7 | 86.6 |

instance mIoU는 KPConv의 86.4보다 높은 86.6으로 표에서 가장 높다. category mIoU는 83.7로 KPConv 85.1, PointCNN 84.6, InterpCNN 84.0보다 낮다. 논문은 학습에 손실 균형(loss-balancing)을 쓰지 않았고, 이를 쓰면 category mIoU가 오를 수 있다고 주석을 단다. 이 주석은 가능성의 제시이며, 손실 균형을 적용한 결과는 Table 4에 없다. 부품 분할의 시각화(논문 Figure 7)에 대해 논문은 예측이 정답에 가깝고 깔끔하다고 서술한다.

## 식 (3)의 항을 하나씩 바꾼 S3DIS Area 5 통제 실험

모든 통제 실험은 S3DIS Area 5를 시험 구역으로 둔 의미 분할에서 수행되었다. 식 (3)의 항에 대응시켜 정리하면 다음과 같다.

| 바꾼 부분 (식 3 기준) | 설정 | mIoU (%) | mAcc (%) | OA (%) | 출처 |
|---|---|---|---|---|---|
| 없음 (기준 모델) | 벡터 어텐션, 두 갈래 상대 위치 인코딩, softmax, $k=16$ | 70.4 | 76.5 | 90.8 | Table 5~7 |
| $\rho$ | softmax 정규화 제거 | 66.5 | 72.8 | 89.3 | 4.4절 본문 |
| $\delta$ 유무 | 위치 인코딩 없음 | 64.6 | 71.9 | 88.2 | Table 6 |
| $\delta$ 형태 | 절대(absolute) 위치 인코딩 | 66.5 | 73.2 | 88.9 | Table 6 |
| $\delta$ 주입 위치 | 상대 인코딩을 어텐션 갈래에만 | 67.0 | 73.0 | 89.3 | Table 6 |
| $\delta$ 주입 위치 | 상대 인코딩을 특징 갈래에만 | 68.7 | 74.4 | 90.4 | Table 6 |
| 가중치 형태 | 스칼라 어텐션 (식 1 형태) | 64.6 | 71.9 | 88.4 | Table 7 |
| 층 전체 | 점별 MLP 뒤 kNN 이웃 최대 풀링 | 63.7 | 71.0 | 87.8 | Table 7 |
| 층 전체 | 점별 MLP | 61.7 | 68.6 | 87.1 | Table 7 |

**가중치 형태.** 벡터 어텐션과 스칼라 어텐션의 mIoU는 70.4% 대 64.6%로, 논문은 5.8%p의 차이를 보고한다. 반면 어텐션 없이 이웃 최대 풀링만 하는 기준선(63.7%)과 스칼라 어텐션(64.6%)의 차이는 0.9%p다. 이 설정에서는 어텐션의 도입보다 가중치를 채널별로 만드는 쪽의 차이가 더 크게 나타난다. 논문은 이를 벡터 어텐션이 전체 특징 벡터뿐 아니라 개별 채널을 적응적으로 조절할 수 있는 표현력으로 설명하고, 이 표현력이 3D 데이터 처리에 크게 유리해 보인다고 해석한다.

**위치 인코딩.** 상대 위치 인코딩을 두 갈래 모두에 넣은 기준 모델이 가장 높다. 한쪽 갈래에만 넣으면 어텐션 갈래 쪽이 67.0%, 특징 갈래 쪽이 68.7%로 둘 다 낮아진다. 논문은 이를 근거로 두 갈래 모두에 넣는 것이 중요하다고 결론짓는다. 위치 인코딩이 없을 때(64.6%)보다는 절대 위치 인코딩(66.5%)이 높고, 상대 위치 인코딩(70.4%)이 가장 높다. 이 결과를 설명하는 문단은 상대 인코딩이 절대 인코딩보다 높은 원인을 분석하지 않으며, 절대 인코딩의 구체적 형태도 정의하지 않는다. 따라서 식 (4)의 평행이동 성질을 이 차이의 원인으로 연결할 근거는 없다.

**정규화 $\rho$.** softmax를 빼면 mIoU가 70.4%에서 66.5%로 낮아진다. 논문은 이 결과가 이 설정에서 정규화가 필수적임을 시사한다고 쓴다. softmax를 뺀 자리에 어떤 연산을 두었는지는 서술되지 않는다.

이웃 수 $k$의 영향은 Table 5에 따로 정리되어 있다.

| $k$ | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| mIoU (%) | 59.6 | 67.7 | 70.4 | 68.3 | 67.7 |
| mAcc (%) | 66.0 | 73.8 | 76.5 | 75.0 | 74.1 |
| OA (%) | 86.0 | 89.9 | 90.8 | 89.8 | 89.9 |

$k = 16$에서 세 지표가 모두 가장 높다. mIoU와 mAcc는 16에서 멀어질수록 낮아지고, OA는 $k = 32$(89.8%)보다 $k = 64$(89.9%)가 조금 높다. 가장 큰 하락은 $k = 4$에서 나타난다(mIoU 59.6%). 논문은 두 방향의 하락을 각각 해석한다. 이웃이 적으면 예측에 필요한 맥락이 부족할 수 있다. 이웃이 많으면 멀고 관련이 적은 점이 많이 섞여 잡음이 늘 수 있다. 두 해석 모두 가능성으로 제시되며 별도 실험으로 확인되지는 않았다.

## 세 벤치마크와 분산 없이 보고된 단일 값이 덮는 범위

실험 근거는 실내 장면 S3DIS와 객체 단위 ModelNet40·ShapeNetPart에 한정된다. 결론은 3D 객체 검출 같은 다른 과제로의 적용을 후속 연구 방향으로 제시하며, 해당 실험은 포함하지 않는다.

설계 선택을 검증한 통제 실험은 모두 S3DIS Area 5 한 설정에서 수행되었다. 따라서 $k = 16$이나 두 갈래 위치 인코딩이 분류·부품 분할에서도 같은 우열을 보이는지는 이 논문 안에서 확인되지 않는다. 관계 함수로 뺄셈을 고른 선택과 $\gamma$·$\theta$의 구조도 4.4절의 통제 실험 항목에 들어 있지 않다.

결과 표는 설정마다 값 하나를 보고하고 반복 실행의 분산을 싣지 않는다. ShapeNetPart instance mIoU(86.4 대 86.6)나 S3DIS 6-fold mAcc(81.9 대 82.0)처럼 소수점 첫째 자리에서 갈리는 비교는 이 조건을 감안해 읽어야 한다.

비용 근거도 제한적이다. 논문은 관련 연구 절에서 국소 어텐션 덕분에 수백만 점 규모의 장면으로 확장할 수 있다고 쓴다. 그러나 실험 표에는 처리한 점 수, 실행 시간, 메모리를 적은 열이 없다. 비용 쪽 근거로 남는 것은 S3DIS 비교에서 제시된 파라미터 수(4.9M), 그리고 식 (3)에서 셀 수 있는 $Nk$개의 점 쌍과 $(N, k, d)$ 텐서다. 파라미터 수가 적다는 사실을 연산량이나 메모리가 적다는 뜻으로 읽을 근거는 없다.

재현에 필요한 정보도 일부만 있다. 구현 세부 문단은 프레임워크, 옵티마이저, 학습 스케줄을 밝히지만 배치 크기, 샘플당 입력 점 수, 데이터 증강은 적지 않는다. 서론은 전체 구현과 학습된 모델을 논문 채택 후 공개하겠다고 적는다.
