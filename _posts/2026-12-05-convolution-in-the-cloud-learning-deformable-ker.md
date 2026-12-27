---
title: "Convolution in the Cloud: Learning Deformable Kernels in 3D Graph Convolution Networks for Point Cloud Analysis"
seo_title: "3D-GCN 논문 리뷰: 변형 가능한 커널로 점군 합성곱하기"
date: 2026-12-05 10:00:00 +0900
permalink: /posts/convolution-in-the-cloud-learning-deformable-ker/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, graph-convolution, 3d-vision, invariance]
description: "3D-GCN은 점 구름 합성곱 커널의 방향과 가중치를 함께 학습하고, 이웃의 상대 방향을 코사인으로 비교해 이동·크기 변화에 불변인 특징을 노린다. 식의 구성과 불변성이 성립하는 조건, ModelNet40·ShapeNetPart 결과를 정리한다."
related: [adaptive-graph-convolution-for-point-cloud-analy, learning-for-3d-point-clouds-a-survey, point-transformer]
paper:
  authors: "Zhi-Hao Lin, Sheng-Yu Huang, Yu-Chiang Frank Wang"
  venue: "CVPR 2020"
  presentation: "Poster"
  institutions: ["National Taiwan University", "ASUS Intelligent Cloud Services"]
  code: "https://github.com/j1a0m0e4sNTU/3dgcn"
---

점 구름(point cloud)은 순서가 없는 3D 좌표의 집합이다. 그래서 격자의 고정 오프셋마다 가중치를 두는 2D 합성곱을 그대로 적용할 수 없다. 이 논문의 3D Graph Convolution Network(3D-GCN)는 커널을 학습되는 방향 벡터와 가중치 벡터의 집합으로 정의한다. 합성곱은 이웃 특징과 커널 가중치의 내적에, 중심점에서 이웃으로 향하는 방향과 커널 방향 사이의 코사인 유사도를 곱해 계산한다. 커널 방향마다 이 값이 가장 큰 이웃 하나를 골라 합하고 중심점 자신의 항을 더한 것이 출력이다. 여기에 수용 영역 단위의 그래프 최대 풀링으로 점 수를 줄여 여러 스케일의 특징을 만든다. 절대 좌표 대신 길이를 버린 상대 방향만 쓰므로 평행 이동과 크기 변화에 불변이라는 것이 논문의 핵심 주장이다. ModelNet40 분류에서는 0.89M 파라미터로 92.1% 정확도를 보고한다.

## 전역 좌표와 고정 반경에 기대는 기존 점 구름 모델

[PointNet](/posts/pointnet-deep-learning-on-point-sets-for-3d-clas/)은 점마다 공유 완전연결층(fully connected layer)을 적용한 뒤 채널별 최대 풀링(max-pooling)으로 물체 전체의 특징을 만든다. 점의 순서와 무관하게 동작한다는 장점이 있지만, 저자들은 PointNet이 사실상 입력 물체의 핵심 점(key point) 표현을 학습한다고 본다. 국소 기하 정보가 직접 인코딩되지 않고, 입력의 평행 이동과 크기 변화에도 민감하다는 것이 저자들의 지적이다.

점을 정렬해 순서를 만드는 접근도 있다. RS-Net은 여러 축을 따라 점을 정렬한 뒤 RNN에 넣는다. Kd-Net과 [MRTNet](/posts/multiresolution-tree-networks-for-3d-point-cloud/)은 kd-tree로 점을 1D 목록으로 바꾼 뒤 1D CNN을 쓴다. 논문은 3D 점 집합을 1D 목록으로 정렬하는 일이 자명하지 않고, 그 목록에서는 국소 기하가 보존되기 어렵다고 본다. 다른 대안의 걸림돌도 짚는다. 복셀(voxel) 변환은 해상도가 부족하고 메모리 비용이 크다. 여러 시점의 2D 투영은 분할이나 복원으로 확장하기 어렵다.

3D-GCN의 직접 비교 대상은 점 구름을 국소 영역으로 나눠 영역마다 특징을 뽑는 계열이다. 각 방법의 방식은 다음과 같다.

- [PointNet++](/posts/pointnet-deep-hierarchical-feature-learning-on-p/): 점 구름을 여러 공(ball) 영역으로 나누고 영역마다 PointNet을 적용한다.
- [DGCNN](/posts/dynamic-graph-cnn-for-learning-on-point-clouds/): 특징 공간에서 최근접 이웃을 찾아 국소 그래프를 만든 뒤 EdgeConv로 특징을 뽑는다.
- KCNet: 특징을 모으는 과정에서 기하 정보를 함께 학습한다.
- RS-CNN: 두 점의 기하 관계를 MLP에 넣어 얻은 가중치로 이웃 특징을 가중합한다.

저자들은 이들이 점의 정확한 좌표나 거리 벡터를 입력 특징으로 쓰기 때문에 이동·크기 변화가 성능에 영향을 준다고 본다. 이웃을 고르는 방식도 문제로 짚는다. PointNet++와 [KPConv](/posts/kpconv-flexible-and-deformable-convolution-for-p/)는 미리 정한 반경 r 안의 점을 이웃으로 삼는다. r을 조정하면 국소 구조를 잘 잡을 수 있지만 크기 변화에는 대응하지 못한다는 것이 논문의 주장이다.

정규화로 이동·크기 차이를 줄이는 방법도 저자들은 불변성을 제한하는 요인으로 본다. 원문 Figure 5의 설명에 따르면 PointNet 같은 모델은 평균 0 정규화(zero-mean normalization) 같은 전처리가 필요하고, 이 처리는 잡음이 섞인 입력 점에 민감할 수 있다. 그림의 오른쪽 예에서는 멀리 떨어진 잡음 점 하나 때문에 단위 구 안에 맞춘 비행기가 왼쪽보다 훨씬 작아진다. 중심과 크기를 모든 점으로 정하는 정규화에서는 소수의 이상점이 나머지 점 전체의 정규화된 좌표를 바꿀 수 있다는 뜻으로 읽을 수 있다.

![정규화한 물체와 잡음 점이 섞인 채 정규화한 물체](/assets/img/posts/convolution-in-the-cloud-learning-deformable-ker/figure5.png){: w="600" }
_그림 1. 원문 Figure 5. 왼쪽은 정규화한 물체, 오른쪽은 잡음 점이 섞인 채로 정규화한 같은 물체다. 잡음 점 하나 때문에 물체가 단위 구 안에서 작게 축소된다._

뒤에서 볼 3D-GCN의 세 가지 정의는 이 지적과 하나씩 짝을 이룬다. 수용 영역은 반경 대신 k-최근접 이웃(kNN)으로 정한다. 입력은 절대 좌표 대신 중심점에서 이웃으로 향하는 방향 벡터를 쓴다. 방향을 비교할 때는 길이를 버리는 코사인 유사도를 쓴다.

## 학습되는 방향 벡터로 이루어진 3D 그래프 커널

이 연구에서 점은 좌표만 가진다. 논문은 법선 벡터나 RGB 색도 점의 속성이 될 수 있다고 적는다. 그러나 실험 입력은 $\mathbf{p}_n=(x_n,y_n,z_n)$뿐이므로 물체 하나는 $N\times 3$ 행렬이다. 분류에서는 관심 클래스마다 점수를 낸다. 의미 분할에서는 점마다 분류를 하므로 클래스 수를 c라 할 때 출력이 $N\times c$다. 이후 식에 쓰는 기호는 다음과 같다.

| 기호 | 정의 |
|---|---|
| $\mathcal{P}=\lbrace\mathbf{p}_n\rbrace_{n=1}^{N}$, $\mathbf{p}_n\in\mathbb{R}^3$ | 물체 표면의 점 N개 |
| $\mathbf{f}(\mathbf{p})\in\mathbb{R}^D$ | 점 $\mathbf{p}$의 D차원 특징 |
| $\mathcal{N}(\mathbf{p}_n, M)$ | 거리 $\lVert\mathbf{p}_m-\mathbf{p}_n\rVert$ 기준 최근접 이웃 M개 |
| $\mathbf{d}_{m,n}=\mathbf{p}_m-\mathbf{p}_n$ | 중심점에서 이웃으로 향하는 방향 벡터 |
| $K^S$, $S$ | 커널과 그 커널의 서포트(support) 개수 |
| $\mathbf{k}_C=(0,0,0)$, $\mathbf{k}_s\in\mathbb{R}^3$ | 커널 중심과 s번째 서포트 |
| $\mathbf{w}(\mathbf{k})\in\mathbb{R}^D$ | 커널 점 $\mathbf{k}$마다 두는 가중치 벡터 |
| $L$ | 한 층의 커널 수이자 출력 채널 수 |

점 $\mathbf{p}_n$의 수용 영역(receptive field)은 자기 자신과 좌표 거리 기준 최근접 이웃 M개로 이루어진다.

$$
R_n^M = \lbrace \mathbf{p}_n, \mathbf{p}_m \mid \forall \mathbf{p}_m \in \mathcal{N}(\mathbf{p}_n, M) \rbrace \tag{1}
$$

수용 영역은 물체마다 한 번만 구한다. 풀링으로 점이 줄어든 뒤에는 그 스케일의 점으로 다시 구한다. 이웃을 좌표 거리로 고른다는 점에서, 특징 공간에서 이웃을 찾는 DGCNN과 다르다.

커널은 중심과 서포트 S개를 합한 S+1개의 3D 점으로 이루어진다.

$$
K^S = \lbrace \mathbf{k}_C, \mathbf{k}_1, \mathbf{k}_2, \dots, \mathbf{k}_S \rbrace \tag{2}
$$

중심 $\mathbf{k}_C$는 원점에 고정되어 있다. 따라서 서포트의 상대 위치 $\mathbf{k}_s-\mathbf{k}_C$는 $\mathbf{k}_s$ 자체가 되고, 이것이 서포트가 가리키는 방향이다. 커널 점마다 가중치 벡터 $\mathbf{w}(\mathbf{k})$가 붙는다. 학습 대상은 $\lbrace\mathbf{w}(\mathbf{k}_C), (\mathbf{k}_s, \mathbf{w}(\mathbf{k}_s)) \mid s=1,\dots,S\rbrace$이며, 각 원소가 모두 학습으로 정해진다.

2D 커널과 비교하면 차이가 드러난다. 2D 커널은 가중치가 놓이는 격자 오프셋이 고정되어 있고, 같은 패턴을 모든 이미지 패치에 공유한다. 3D-GCN 커널에서는 오프셋에 해당하는 방향 $\mathbf{k}_s$도 학습 변수다. 논문이 이 커널을 변형 가능(deformable)하다고 부르는 것은 학습 중에 모양과 가중치가 함께 바뀐다는 뜻이다. 뒤의 식 (5)에서 커널에는 점 인덱스 n이 들어 있지 않다. 따라서 학습이 끝난 커널은 모든 점에 같은 모양으로 공유되며, 점마다 다른 모양을 만들지는 않는다.

서포트의 개수와 방향이 각 점의 실제 이웃 배치와 맞는다는 보장은 없다. 그래서 이웃 M개 중 어느 것을 어느 서포트에 대응시킬지 정하는 규칙이 필요하다.

![점 p_n의 수용 영역과 중심·서포트로 이루어진 커널](/assets/img/posts/convolution-in-the-cloud-learning-deformable-ker/figure2.png){: w="650" }
_그림 2. 원문 Figure 2. 점 $\mathbf{p}_n$의 수용 영역 $R_n^M$과, 중심 $\mathbf{k}_C$·서포트 S개로 이루어진 커널 $K^S$를 보여 준다(그림의 예는 M=5, S=3). 방향 벡터 $\mathbf{d}_{m,n}$과 $\mathbf{k}_s$가 식 (4)의 코사인에 들어간다._

## 이웃–서포트 쌍의 최대 유사도로 정의한 3D 그래프 합성곱

2D 합성곱은 커널과 이미지 패치의 유사도를 계산하는 연산으로 볼 수 있다. 출력이 클수록 패치가 커널 패턴과 닮았다는 뜻이다. 3D-GCN은 이 해석을 따라 합성곱을 수용 영역 $R_n^M$과 커널 $K^S$의 유사도로 정의한다. 이웃과 서포트 사이에는 정해진 대응이 없으므로 가능한 모든 $(\mathbf{p}_m,\mathbf{k}_s)$ 쌍을 고려한다.

$$
\mathrm{Conv}(R_n^M, K^S) = \langle \mathbf{f}(\mathbf{p}_n), \mathbf{w}(\mathbf{k}_C) \rangle + g(\mathcal{A}) \tag{3}
$$

여기서 $\langle\cdot,\cdot\rangle$은 내적이다. $\mathcal{A}=\lbrace\mathrm{sim}(\mathbf{p}_m,\mathbf{k}_s) \mid \forall m\in(1,M), \forall s\in(1,S)\rbrace$는 M×S개 쌍의 유사도 집합이다. 쌍의 유사도는 다음과 같다.

$$
\mathrm{sim}(\mathbf{p}_m, \mathbf{k}_s) = \langle \mathbf{f}(\mathbf{p}_m), \mathbf{w}(\mathbf{k}_s) \rangle \, \frac{\langle \mathbf{d}_{m,n}, \mathbf{k}_s \rangle}{\lVert \mathbf{d}_{m,n} \rVert \, \lVert \mathbf{k}_s \rVert} \tag{4}
$$

첫 인수는 이웃의 특징이 서포트 가중치에 얼마나 반응하는지를 나타낸다. 둘째 인수인 코사인은 이웃의 방향이 서포트 방향과 얼마나 일치하는지를 나타낸다. 유사도는 이 둘의 곱이다. 함수 g는 서포트마다 M개 이웃 중 최대 유사도를 골라 더한다. 이를 대입하면 최종 정의가 나온다.

$$
\mathrm{Conv}(R_n^M, K^S) = \langle \mathbf{f}(\mathbf{p}_n), \mathbf{w}(\mathbf{k}_C) \rangle + \sum_{s=1}^{S} \max_{m \in (1, M)} \lbrace \mathrm{sim}(\mathbf{p}_m, \mathbf{k}_s) \rbrace \tag{5}
$$

중심 항 $\langle \mathbf{f}(\mathbf{p}_n), \mathbf{w}(\mathbf{k}_C)\rangle$은 2D 커널의 중앙 가중치처럼 점 자신의 특징을 반영한다. $\mathbf{k}_C$는 원점이고 자기 자신으로 향하는 방향 벡터도 영벡터라 코사인을 정의할 수 없다. 식 (3)은 이 항을 코사인 없이 따로 계산한다.

서포트 항의 $\max_m$은 서포트마다 이웃 하나를 고르는 대응 규칙이다. 최대 연산은 이웃의 순서와 무관하므로 순서 없는 집합 위에서 잘 정의된다. 이웃이 어떻게 배치되어 있든 결과는 서포트 S개 항의 합이라는 같은 형태가 된다. 고르는 기준은 특징 응답과 코사인의 곱이다. 그래서 방향이 서포트에 가장 가까운 이웃이 항상 뽑히지는 않는다. 서포트에 대한 합 $\sum_s$는 2D 합성곱에서 커널 위치별 곱을 더하는 단계에 해당한다. 논문은 M과 S를 2D CNN의 커널 크기에 해당하는 하이퍼파라미터로 둔다.

식 (4)의 두 인수는 모두 부호를 가진다. 방향이 반대인 이웃은 코사인이 음수인데, 특징 응답도 음수면 곱이 큰 양수가 되어 최대값으로 뽑힐 수 있다. 논문의 식과 층 구성 설명에는 합성곱 층 사이의 활성화 함수가 나오지 않으므로, 특징의 부호를 어떻게 다루는지는 공개 코드에서 확인할 부분이다.

![서포트마다 이웃 중 최대 유사도를 고르고 중심 항과 더하는 3D 그래프 합성곱](/assets/img/posts/convolution-in-the-cloud-learning-deformable-ker/figure3.jpg){: w="600" }
_그림 3. 원문 Figure 3. 서포트마다 이웃 중 sim이 가장 큰 값을 고르고, 중심 항 $\langle\mathbf{f}(\mathbf{p}_n),\mathbf{w}(\mathbf{k}_C)\rangle$과 더해 식 (5)의 출력을 만든다. M=2, S=2인 예에서 $\mathbf{k}_1$은 100, $\mathbf{k}_2$는 40을 고르고, 중심 항 60과 합쳐 200이 된다._

코사인 인수의 역할은 ModelNet10 분류 ablation(Table 4)에서 확인할 수 있다. 서포트 수를 S=3으로 고정하고 세 가지 변형을 비교했다.

- A: 식 (4)를 $\mathrm{sim}(\mathbf{p}_m,\mathbf{k}_s)=\langle\mathbf{f}(\mathbf{p}_m),\mathbf{w}(\mathbf{k}_s)\rangle$로 바꿔 기하 정보를 뺀다.
- B: 좌표축 방향 단위 벡터 세 개(예: x축의 (1, 0, 0))를 학습하지 않는 $\mathbf{k}_s$로 쓴다.
- C: 학습되는 $\mathbf{k}_s$를 쓴다.

| 방향 벡터 | A: 방향 정보 없음 | B: 축 방향 단위 벡터 고정 | C: 학습형 $\mathbf{k}_s$ |
|---|---|---|---|
| 정확도(%) | 89.5 | 92.2 | 93.9 |

A에서는 코사인 인수가 사라진다. 이웃 집합은 여전히 좌표 거리 기준 kNN으로 정해지지만, 그 안에서 각 이웃이 어느 방향에 있는지는 유사도 계산에 들어가지 않는다. 서포트 s는 이웃 특징을 $\mathbf{w}(\mathbf{k}_s)$에 사영한 값 중 최대를 고르는 연산이 된다. 방향을 고정한 B는 A의 89.5%에서 92.2%로 2.7%p 높다. 방향을 학습한 C는 B의 92.2%에서 93.9%로 1.7%p 더 높다. 저자들은 이 결과를 두 가지로 해석한다. 방향 정보가 기하 정보 추출에 중요하고, 학습형 $\mathbf{k}_s$가 커널을 물체에 맞게 변형시켜 인식 성능이 오른다는 것이다. 이 비교는 ModelNet10과 S=3에서 이루어졌다. 주 실험은 ModelNet40과 S=1을 쓰므로 Table 1의 수치와 직접 맞대어 볼 수 없다.

## 상대 방향과 kNN 이웃에서 나오는 이동·크기 불변성

논문이 드는 근거는 두 가지다. 첫째, 식 (5)는 전역 좌표 대신 수용 영역 안의 방향 벡터 $\mathbf{d}_{m,n}$을 쓰므로 이동에 불변이다. 둘째, 식 (4)는 $\mathbf{d}_{m,n}$과 $\mathbf{k}_s$의 길이와 무관한 코사인만 계산하므로 크기에도 불변이다. 같은 정의를 변환 $\mathbf{p}\mapsto a\mathbf{p}+\mathbf{t}$(양의 배율 $a$, 이동 $\mathbf{t}$)에 대해 단계별로 따라가면 한 가지가 더 드러난다. 이 성질이 성립하려면 이웃 선택과 첫 층 입력까지 함께 맞물려야 한다.

**이웃 선택.** 변환 후 거리는 $\lVert(a\mathbf{p}_m+\mathbf{t})-(a\mathbf{p}_n+\mathbf{t})\rVert = a\lVert\mathbf{p}_m-\mathbf{p}_n\rVert$로, 모든 쌍에서 똑같이 a배가 된다. 따라서 거리 순위가 바뀌지 않고 $\mathcal{N}(\mathbf{p}_n, M)$도 그대로다. 단, 거리가 같은 점 사이의 순위 처리는 별도로 따져야 한다. 반경 r 안의 점을 고르는 방식에서는 a가 바뀌면 공 안에 드는 점이 달라진다. 반경 기반 모델이 크기 변화에 대응하지 못한다는 논문의 지적은 이 단계에 해당한다.

**방향과 코사인.** 방향 벡터에서는 $\mathbf{t}$가 소거되고 a배만 남는다. 코사인은 양의 배율에 대해 변하지 않는다.

$$
\mathbf{d}_{m,n} \mapsto a\,\mathbf{d}_{m,n},
\qquad
\frac{\langle a\mathbf{d}_{m,n}, \mathbf{k}_s\rangle}{\lVert a\mathbf{d}_{m,n}\rVert\,\lVert \mathbf{k}_s\rVert}
= \frac{\langle \mathbf{d}_{m,n}, \mathbf{k}_s\rangle}{\lVert \mathbf{d}_{m,n}\rVert\,\lVert \mathbf{k}_s\rVert}
\quad (a>0)
$$

**첫 층 입력.** 논문은 첫 입력 층에서 모든 점에 $\mathbf{f}(\mathbf{p})=1$, 모든 커널 점에 $\mathbf{w}(\mathbf{k})=1$을 둔다. 방향 정보만으로 연산을 시작한다는 뜻이다. 그러면 식 (4)의 특징 내적은 점과 무관한 상수가 되고, 첫 층 출력은 이웃 집합과 코사인에만 의존한다. 앞의 두 단계에 따라 둘 다 변하지 않는다. 이 서술만으로는 첫 층의 $\mathbf{w}$가 1로 고정되는지, 초기값일 뿐인지 구분되지 않는다. 어느 쪽이든 $\mathbf{w}$는 좌표에 의존하지 않으므로 결론은 같다. 반대로 첫 층 특징에 좌표처럼 변환에 따라 바뀌는 값을 넣으면 이 단계에서 불변성이 사라진다.

**이후 층.** 입력 특징, 이웃 집합, 코사인이 모두 그대로이므로 다음 층의 출력도 그대로다. 같은 논법을 층마다 반복하면 모든 합성곱 출력이 불변이다.

**풀링과 출력.** 그래프 최대 풀링의 채널별 최대는 변하지 않은 수용 영역 위에서 계산된다. 이어지는 무작위 샘플링은 좌표와 무관하게 부분집합을 고른다. 분류 헤드의 전역 최대 풀링과 MLP는 좌표를 입력받지 않는다. 분할에서 스케일을 잇는 식 (8)은 거리를 최소화하는 점을 고르므로, a배 확대와 이동 뒤에도 같은 점을 고른다.

정리하면, 거리 동점이 없고 풀링에서 같은 부분집합이 뽑힌다는 조건에서 균일한 양의 배율과 평행 이동 전후의 출력은 같다. 다만 추론 때도 무작위로 샘플링한다면, 변환과 무관하게 실행마다 출력이 달라질 수 있다.

> 이 논법은 회전에는 적용되지 않는다. 회전 행렬 $R$을 가하면 방향 벡터는 $R\mathbf{d}_{m,n}$이 된다. 그러나 학습된 $\mathbf{k}_s$는 고정되어 있으므로 $\langle R\mathbf{d}_{m,n}, \mathbf{k}_s\rangle$은 일반적으로 $\langle\mathbf{d}_{m,n}, \mathbf{k}_s\rangle$과 다르다. 축마다 배율이 다른 비균일 크기 변화도 방향을 바꾼다. 논문은 위쪽 축 기준 회전에서 3D-GCN의 불변성이 더 나았다고 보고하지만, 이는 식에서 따라 나오는 성질이 아니라 실험 관찰이다.
{: .prompt-warning }

## 커널 L개를 한 번에 계산하는 합성곱 층과 구현 시 걸리는 지점

3D Graph Convolution 층은 서포트 수가 같은 커널 L개 $\lbrace K_i^S \mid i=1,\dots,L\rbrace$로 이루어진다. 층은 좌표 $\mathcal{P}\in\mathbb{R}^{N\times 3}$와 특징 $\mathcal{F}^{in}\in\mathbb{R}^{N\times D}$를 받아 커널마다 식 (5)를 적용한다. 그 결과를 채널로 쌓아 $\mathcal{F}^{out}\in\mathbb{R}^{N\times L}$을 낸다.

$$
\mathrm{ConvLayer}((\mathcal{P}, \mathcal{F}^{in}), K_i^S) = (\mathcal{P}, \mathcal{F}_i^{out}) \tag{6}
$$

$\mathcal{F}_i^{out}\in\mathbb{R}^{N}$은 i번째 채널이다. 좌표 집합 $\mathcal{P}$는 합성곱 층을 지나도 바뀌지 않으며, 점 수를 줄이는 일은 풀링 층이 맡는다.

커널 정의에 나오는 학습 변수만 세어 보자. 커널 하나에는 D차원 가중치 벡터 S+1개와 3차원 방향 벡터 S개가 있다. 따라서 층 하나의 파라미터 수는 다음과 같다.

$$
L\,\big[(S+1)D + 3S\big]
$$

이웃 수 M은 이 식에 나타나지 않는다. 즉 M은 계산량에만 영향을 주고 파라미터 수는 바꾸지 않는다. 논문의 두 실험 구성은 모두 S=1이므로, 커널 하나가 가진 방향은 하나이고 파라미터는 $2D+3$개다.

계산 순서를 짤 때는 식 (4)의 특징 내적 $\langle\mathbf{f}(\mathbf{p}_m),\mathbf{w}(\mathbf{k}_s)\rangle$이 중심점 n과 무관하다는 점을 이용할 수 있다. 점마다 한 번 계산해 두고 이웃 인덱스로 모아 쓰면 된다. 식 (4)~(6)을 이 순서로 풀어쓴 의사코드는 다음과 같다.

```python
# 3D Graph Convolution 층의 계산 순서 (의사코드, 식 (4)~(6))
# dot(A, B): A의 마지막 축과 B의 첫 축을 축약한다
# unit(x)  : 3차원 좌표 축 기준으로 길이 1로 정규화한다
# 입력  P    : (N, 3)     좌표
#       F_in : (N, D)     특징
# 학습  W_C  : (D, L)     커널마다 중심 가중치 w(k_C)
#       W_S  : (D, L, S)  서포트 가중치 w(k_s)
#       K    : (3, L, S)  서포트 방향 k_s
idx  = knn_indices(P, M)            # (N, M)        자신을 뺀 최근접 이웃 M개
d    = P[idx] - P[:, None, :]       # (N, M, 3)     d_{m,n} = p_m - p_n
cos  = dot(unit(d), unit(K))        # (N, M, L, S)  식 (4)의 코사인 인수
resp = dot(F_in, W_S)               # (N, L, S)     <f(p_m), w(k_s)>, 중심점 n과 무관
sim  = resp[idx] * cos              # (N, M, L, S)  식 (4)
F_out = dot(F_in, W_C) + sim.max(axis=1).sum(axis=-1)   # (N, L)  커널 L개에 식 (5) 적용 = 식 (6)
```

이렇게 한 번에 계산하면 크기 $N\times M\times L\times S$의 중간값이 생긴다. 이 밖에 구현에서 걸리는 지점은 다음과 같다.

- **자기 자신과 중복 좌표.** 이웃 집합에 $\mathbf{p}_n$ 자신이나 같은 좌표의 점이 섞이면 $\mathbf{d}_{m,n}=\mathbf{0}$이 되어 식 (4)의 분모가 0이 된다. 식 (1)은 중심점과 이웃을 따로 나열하고, 식 (3)은 중심을 별도 항으로 계산한다. 따라서 이웃 M개는 자신을 뺀 집합으로 읽는 것이 식과 일관된다. 학습되는 $\lVert\mathbf{k}_s\rVert$도 분모에 들어가므로, 같은 이유로 0 근처 값을 다루는 처리가 필요하다.
- **스케일마다 다시 구하는 수용 영역.** 이웃은 좌표로 정하고 좌표는 합성곱 층에서 바뀌지 않는다. 따라서 같은 스케일의 합성곱 층들은 한 번 구한 이웃 인덱스를 공유할 수 있다. 풀링으로 점이 줄면 그 스케일의 좌표로 kNN을 다시 구한다.
- **최대 연산의 기울기.** max는 (점, 커널, 서포트)마다 선택된 이웃 하나로만 기울기를 보낸다. 방향 $\mathbf{k}_s$도 그렇게 선택된 이웃들의 코사인을 통해서만 갱신된다.

## 그래프 최대 풀링과 스케일 간 최근접 점 연결

3D Graph Max-Pooling 층은 두 단계로 동작한다. 먼저 각 점의 수용 영역 $R_n^M$ 안 특징에 채널별 최대 풀링을 적용한다. 그다음 비율 r로 점의 부분집합을 무작위 샘플링한다.

$$
\mathrm{PoolLayer}_r(\mathcal{P}^{in}, \mathcal{F}^{in}) = (\mathcal{P}^{out}, \mathcal{F}^{out}) \tag{7}
$$

크기는 $\mathcal{P}^{in}\in\mathbb{R}^{N\times 3}$, $\mathcal{F}^{in}\in\mathbb{R}^{N\times D}$에서 $\mathcal{P}^{out}\in\mathbb{R}^{\frac{N}{r}\times 3}$, $\mathcal{F}^{out}\in\mathbb{R}^{\frac{N}{r}\times D}$로 줄어든다. 최대 풀링이 샘플링보다 먼저 일어난다. 따라서 버려지는 점의 특징도, 그 점을 이웃으로 둔 남는 점의 최대값에 반영될 수 있다. 저자들은 이 층 덕분에 여러 스케일의 특징을 학습할 수 있고 학습과 계산도 효율적이 된다고 설명한다.

![수용 영역 안 채널별 최대 풀링 뒤 비율 r로 점을 샘플링하는 그래프 최대 풀링](/assets/img/posts/convolution-in-the-cloud-learning-deformable-ker/figure4.png){: w="600" }
_그림 4. 원문 Figure 4. 각 점의 수용 영역 안에서 채널별 최대 풀링을 한 뒤 비율 r로 점을 무작위 샘플링하는 그래프 최대 풀링이다._

분류에서는 합성곱 층과 풀링 층을 여러 번 쌓은 뒤 MLP로 클래스를 예측하고, 소프트맥스 손실과 역전파로 학습한다. 분할에서는 점마다 라벨이 필요하다. 그래서 여러 스케일의 특징을 모아 공유 MLP로 점별 분류를 한다. 이때 스케일 j와 j+1은 점 수가 다르다. 스케일 j의 각 점에 대해 다음 스케일에서 가장 가까운 점을 찾는다.

$$
\mathbf{p}_{\tilde{n}}^{j+1} = \arg\min_{\mathbf{p}} \lbrace \lVert \mathbf{p} - \mathbf{p}_n^j \rVert \mid \forall \mathbf{p} \in \mathcal{P}^{j+1} \rbrace \tag{8}
$$

그리고 두 특징을 이어 붙인 $[\mathbf{f}(\mathbf{p}_n^j), \mathbf{f}(\mathbf{p}_{\tilde n}^{j+1})]$를 쓴다. 풀링은 부분집합을 고르므로 $\mathcal{P}^{j+1}\subset\mathcal{P}^j$이다. 따라서 남은 점은 자기 자신에, 버려진 점은 가장 가까운 남은 점에 대응한다. 식 (8)은 거친 스케일의 특징을 최근접 점 기준으로 원래 점들에 복사하는 연산이다.

두 실험의 구성은 다음과 같다.

| 항목 | 분류 (ModelNet40) | 부품 분할 (ShapeNetPart) |
|---|---|---|
| 입력 | 표면에서 균일 샘플링한 1024점, 학습·평가 모두 정규화 없음 | 모델마다 1024점 샘플링 |
| 합성곱 층의 커널 수 | 32, 64, 128, 256, 1024 | 128, 128, 256, 256, 512 |
| 서포트 S / 이웃 M | 1 / 25 | 1 / 50 |
| 그래프 최대 풀링 | 3개, r=4 | 2개, r=4 |
| 헤드 | 마지막 합성곱 출력에 전역 최대 풀링(1024차원) 후 2층 MLP, 첫 층 뒤 BatchNorm과 Dropout 0.3 | 스케일별 특징 연결과 물체 종류 one-hot 벡터 후 공유 MLP 3층 |
| 최적화 | Adam, 배치 8, 학습률 0.0001(10 epoch마다 절반) | Adam, 학습률 0.001(10 epoch마다 절반) |

![분류와 부품 분할용 3D-GCN 구조](/assets/img/posts/convolution-in-the-cloud-learning-deformable-ker/figure6.png){: w="900" }
_그림 5. 원문 Figure 6. (a) 분류, (b) 부품 분할 구조다. 회색 블록은 점, 노란 블록은 특징이고, 초록 화살표가 3D 그래프 합성곱 층, 초록 삼각형이 그래프 최대 풀링 층이다._

분류 구성에서 본문은 그래프 최대 풀링 층을 3개(r=4)라고 적는다. 그런데 Figure 6a에서는 점 수가 1024에서 256, 다시 64로 두 번 줄고, 세 번째 Pool 삼각형 다음에는 곧바로 1024차원 전역 특징이 나온다. 세 번째 풀링 층과 전역 최대 풀링이 어떻게 대응하는지는 따로 설명되어 있지 않다. 분할 구조(Figure 6b)는 본문대로 두 번의 풀링으로 점 수가 1024에서 256, 64로 줄고, 다섯 층의 출력(128+128+256+256+512채널)을 1024개 점에 모은 뒤 one-hot 벡터와 함께 공유 MLP에 넣는다.

## ModelNet40 분류: 1024점 xyz 입력, 92.1%, 0.89M 파라미터

ModelNet40은 40개 범주의 CAD 모델 12,311개로 이루어지며, 9,843개를 학습에, 2,468개를 평가에 쓴다. 이동·크기 변화가 없는 평가 데이터에서의 결과는 다음과 같다.

| 방법 | 입력 | 점 수 | 정확도(%) |
|---|---|---|---|
| ECC | xyz | 1k | 87.4 |
| PointNet | xyz | 1k | 89.2 |
| Kd-Net (depth=10) | xyz | 1k | 90.6 |
| PointNet++ | xyz | 1k | 90.7 |
| KCNet | xyz | 1k | 91.0 |
| MRTNet | xyz | 1k | 91.2 |
| DGCNN | xyz | 1k | 92.9 |
| SO-Net | xyz | 2k | 90.9 |
| KPConv rigid | xyz | 6.8k | 92.9 |
| PointNet++ | xyz, normal | 5k | 91.9 |
| SO-Net | xyz, normal | 5k | 93.4 |
| 3D-GCN | xyz | 1k | 92.1 |

같은 xyz 1k 입력 모델 중에서 3D-GCN(92.1%)은 DGCNN(92.9%)보다 0.8%p 낮다. PointNet++(90.7%), KCNet(91.0%), MRTNet(91.2%)보다는 높다. 점을 더 쓰는 KPConv rigid(6.8k, 92.9%)와 법선까지 쓰는 SO-Net(5k, 93.4%)도 3D-GCN보다 높다. 논문은 이 결과를 여러 최신 모델과 비슷하거나 나은 수준으로 정리한다.

불변성 비교는 조건이 다르다. 1024점을 평균 0·단위 구로 정규화하고 데이터 증강 없이 쓴 설정에서 PointNet, PointNet++, DGCNN, KPConv와 비교한다. 시험 조건은 좌표 이동, 크기 변화, 위쪽 축 기준 회전 세 가지이며, 결과는 원문 Figure 7의 그래프로 제시된다.

- **이동:** 저자들은 PointNet과 DGCNN의 정확도가 크게 떨어졌다고 보고하고, 그 원인을 전역 좌표에서 특징을 뽑는 구조로 설명한다. 그래프에서는 PointNet++도 이동 거리가 커질수록 점차 떨어지는 반면, KPConv와 3D-GCN의 곡선은 거의 평평하다.
- **크기:** 본문은 3D-GCN만 만족스러운 인식 성능을 유지했다고 적는다. 그림 설명에 따르면 DGCNN은 [0.5, 1.5] 범위의 크기 변화가 들어간 물체로 사전 학습되었지만, 보지 못한 배율에는 대응하지 못했다. 그래프에서 DGCNN은 축소 쪽(0.1, 0.3)에서 크게 떨어지고, 확대 쪽(5.0, 10.0)에서는 하락 폭이 그보다 작다.
- **회전:** 3D-GCN의 불변성이 더 나았다고 보고된다. 그래프에서 3D-GCN의 정확도도 회전 각이 커질수록 내려가며, 다른 모델보다 덜 떨어질 뿐이다. 앞 절에서 보았듯이 회전 불변성은 식이 보장하는 성질이 아니다.

이웃 수의 영향은 ModelNet40 분류에서 이웃 비율을 바꾼 Table 3으로 본다. 논문은 비율 5%의 예로 $M = 100\times 0.05 = 5$를 든다.

| 이웃 비율(%) | 5 | 10 | 30 |
|---|---|---|---|
| 정확도(%) | 63.3 | 86.8 | 85.1 |

정확도는 비율 5%의 63.3%에서 10%의 86.8%로 23.5%p 오르고, 30%에서는 85.1%로 1.7%p 내려간다. 저자들은 이웃이 너무 적으면 수용 영역이 국소 구조를 표현하지 못한다고 해석한다. 이웃이 많아지는 쪽에서는 학습형 커널 덕분에 성능이 덜 민감하다고 본다. 다만 예시의 100이 입력 점 수 1024와 어떤 관계인지, 비율 외에 어떤 설정을 썼는지는 4.3절에 적혀 있지 않다. 따라서 이 표의 86.8%를 Table 1의 92.1%와 같은 조건의 값으로 볼 근거는 없다.

파라미터 수 비교는 다음과 같다.

| 방법 | 파라미터 수 | 정확도(%) |
|---|---|---|
| PointNet | 3.5M | 89.2 |
| PointNet++ | 1.48M | 91.9 |
| DGCNN | 1.81M | 92.9 |
| KPConv | 14.3M | 92.9 |
| 3D-GCN | 0.89M | 92.1 |

3D-GCN은 0.89M으로 표에서 가장 적은 파라미터를 쓴다. Table 1에서 같은 xyz 1k 입력이었던 DGCNN(1.81M, 92.9%)과 비교하면 파라미터는 약 절반이고 정확도는 92.1%다. Table 5의 정확도가 Table 1의 어느 행에 해당하는지는 표기되어 있지 않다. PointNet++의 91.9%는 Table 1에서 xyz·normal 5k 입력 행과 같은 값이다(xyz 1k 행은 90.7%). KPConv의 92.9%는 KPConv rigid(xyz 6.8k) 행과 같은 값이다. 따라서 파라미터 수도 그 변형 기준일 수 있다는 점을 감안해 읽어야 한다.

## ShapeNetPart 부품 분할과 이동 100·10배 확대 시각화

ShapeNetPart는 16개 물체 종류의 CAD 모델 16,881개로 이루어지며, 점마다 부품 라벨이 붙어 있다. 부품 범주는 모두 50개이고, 물체 종류마다 2~6개다. 평가 지표는 mIoU이며 세 단계로 평균한다.

- 형상 하나의 mIoU: 그 물체 종류에 속한 부품 종류별 IoU의 평균
- class mIoU: 16개 범주별 mIoU의 평균
- instance mIoU: 모든 형상 mIoU의 평균

원문 Table 2는 16개 범주별 IoU도 제시하며, 아래 표는 두 평균 열만 옮긴 것이다.

| 방법 | class mIoU | instance mIoU |
|---|---|---|
| Kd-Net | 77.4 | 82.3 |
| MRTNet | 79.3 | 83.0 |
| PointNet | 80.4 | 83.7 |
| KCNet | 82.2 | 84.7 |
| RS-Net | 81.4 | 84.9 |
| SO-Net | 81.0 | 84.9 |
| PointNet++ | 81.9 | 85.1 |
| DGCNN | 82.3 | 85.2 |
| KPConv deform | 85.1 | 86.4 |
| 3D-GCN | 82.1 | 85.1 |

3D-GCN(class 82.1, instance 85.1)은 PointNet++(81.9, 85.1), DGCNN(82.3, 85.2)과 비슷한 위치다. KPConv deform(85.1, 86.4)보다는 class mIoU가 3.0, instance mIoU가 1.3 낮다. 범주별 열에서는 motorbike(KPConv deform 78.1, 3D-GCN 66.8)와 rocket(69.0, 59.6)의 차이가 크다. 저자들은 전역 좌표를 쓰지 않고도 최근 방법과 비슷하거나 나은 결과를 냈다고 정리한다. Table 2 설명에서는 모델 복잡도가 다른 모델보다 훨씬 낮다고 덧붙이지만, 4.4절이 제시하는 파라미터 수(Table 5)는 ModelNet40 분류 모델 기준이다.

변환 강건성은 분할에서 정량 표 대신 시각화로 제시된다. 각 물체의 좌표를 100만큼 이동하고 크기를 10배 키운 입력을 쓴다. 저자들은 이 두 경우 모두 KPConv와 PointNet++가 부품을 제대로 나누지 못했고, 3D-GCN은 이동·크기 변화와 무관하게 분할을 유지했다고 보고한다. 그림에서 확인되는 실패 정도는 열마다 다르다. 이동 입력에서 KPConv와 PointNet++는 물체 대부분을 한 가지 부품 라벨로 칠한다. 반면 KPConv의 확대 입력 결과는 의자처럼 정답과 거의 같은 경우도 있다. 3D-GCN 열은 네 물체 모두 정답과 비슷한 라벨 배치를 유지한다.

![ShapeNetPart 부품 분할 결과와 이동·확대 입력에서의 비교](/assets/img/posts/convolution-in-the-cloud-learning-deformable-ker/figure8.jpg){: w="900" }
_그림 6. 원문 Figure 8. 비행기·의자·오토바이·램프의 분할 결과를 정답(GT), KPConv, PointNet++, 3D-GCN 순으로 비교하고, 각 모델마다 이동(100)과 확대(10배)를 가한 입력의 결과를 함께 보여 준다._

4.4절은 ShapeNetPart 분할에서 층마다 응답이 큰 점을 색으로 표시한다. Layer 1에서는 물체 전체에 응답이 퍼져 있고, Layer 4에서는 비행기 꼬리, 의자 다리, 램프 받침처럼 특정 부품에 응답이 모인다. 논문은 이를 지배적 응답이 점 수준에서 부품 수준으로 옮겨 간 것으로 설명하고, 2D CNN이 이미지를 다루는 방식과 같은 성질로 해석한다.

![층별 커널 응답이 점 단위에서 부품 단위로 옮겨 가는 예시](/assets/img/posts/convolution-in-the-cloud-learning-deformable-ker/figure9.png){: w="600" }
_그림 7. 원문 Figure 9. ShapeNetPart 분할 모델의 Layer 1, 2, 4 커널 응답이다. 진한 빨강일수록 응답이 크며, 낮은 층에서 물체 전체에 퍼진 응답이 높은 층에서는 특정 부품으로 모인다._

## CAD 물체 벤치마크와 파라미터 수가 뒷받침하는 범위

실험은 ModelNet40·ShapeNetPart의 CAD 물체 데이터와 ablation용 ModelNet10에서 이루어졌고, 입력은 좌표뿐이다. 관련 연구 절은 장면 분할(scene segmentation)이나 다중 물체 검출(multi-object detection) 같은 응용에서 이동·크기 불변성이 필요하다는 점을 동기로 들지만, 그런 장면 단위 데이터는 실험에 포함되지 않는다.

불변성의 정량 근거는 ModelNet40 분류 그래프(원문 Figure 7)이고, 분할에서는 물체 네 개의 시각화(Figure 8)로 제시된다. 다룬 변환은 이동·크기·회전 세 가지다. Figure 5 설명은 정규화가 잡음 점에 민감하다는 점을 4절에서 확인한다고 적지만, 4절에 잡음 점을 섞은 입력의 평가는 따로 없다. Table 3·4의 ablation과 주 결과는 모두 단일 수치로 제시되어 실행 간 편차를 알 수 없고, 풀링의 무작위 샘플링이 결과에 주는 변동도 보고되지 않는다.

논문에서 효율의 근거로 제시된 것은 4.4절의 파라미터 수 비교다. 앞에서 본 층별 파라미터 식에는 M이 들어가지 않는다. 그러나 스케일마다 다시 구하는 kNN과, 식 (5)를 한 번에 계산할 때 생기는 $N\times M\times L\times S$ 크기의 중간값은 실행 비용에 그대로 들어간다. 4.4절의 비교 항목은 파라미터 수와 정확도뿐이므로, 결론의 "계산 효율이 더 높다"는 주장을 추론 시간이나 메모리 측면에서 판단할 근거는 이 표에 없다.
