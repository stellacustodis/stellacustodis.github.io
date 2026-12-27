---
title: "DiffAssemble: A Unified Graph-Diffusion Model for 2D and 3D Reassembly"
seo_title: "DiffAssemble 논문 리뷰: 2D 퍼즐과 3D 파편을 확산으로 재조립"
date: 2026-11-25 23:36:47 +0900
permalink: /posts/diffassemble-a-unified-graph-diffusion-model-for/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-model, graph-neural-network, pose-estimation, shape-reassembly]
description: "DiffAssemble은 2D 이미지 패치와 3D 파편을 그래프로 표현하고, 확산 모델로 각 조각의 위치와 방향을 복원한다. 조각 누락과 그래프 규모가 달라질 때 재조립 정확도와 비용이 어떻게 달라지는지 살펴본다."
related: [structdiffusion-language-guided-creation-of-phys, ddpm, ddim, dynamic-graph-cnn-for-learning-on-point-clouds, sets]
paper:
  authors: "Gianluca Scarpellini, Stefano Fiorini, Francesco Giuliari, Pietro Morerio, Alessio Del Bue"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Istituto Italiano di Tecnologia"]
  code: "https://github.com/IIT-PAVIS/DiffAssemble"
---

## 정사각 패치와 파손 조각을 잇는 자세 그래프

이미지 퍼즐과 파손 물체를 재조립하려면 각 조각의 이동과 회전을 함께 구해야 한다. DiffAssemble은 조각을 그래프의 노드로 놓고, 조각의 특징과 현재 자세를 이용해 각 노드의 자세를 반복적으로 갱신한다. 이미지 패치와 3D 파편에는 각각의 인코더와 회전 표현을 사용하고, 그래프의 자세를 잡음 제거(denoising)로 복원하는 설계를 공유한다.

정사각형 이미지 패치는 격자 칸과 방향의 조합으로 다룰 수 있다. 기존 최적화 방식은 패치 경계의 시각 정보를 대조해 맞물리는 조각을 찾는다. 논문이 검토한 선행 학습 방식은 외형이 변형된 입력에 비교적 강했으며, 주로 이동만 있는 퍼즐을 다뤘다. 저자들은 자신들이 파악한 선행 연구 범위에서 DiffAssemble이 이동과 회전을 함께 다루는 첫 학습 기반 2D 시각 퍼즐 풀이 방법이라고 설명한다. 불규칙한 3D 파편은 연속 공간에서 자세를 맞춰야 하며, Breaking Bad 벤치마크의 파편에는 부품의 역할을 나타내는 의미 레이블이 없다.

조각마다 노드를 하나씩 두므로 같은 그래프 표현으로 조각 수가 서로 다른 퍼즐을 다룰 수 있다. 조각 수를 $M$, 조립 공간의 차원을 $n$이라 두면, 조각 $m$의 노드에는 특징 벡터 $h^m\in\mathbb R^d$와 이동 벡터 $s^m\in\mathbb R^n$, 회전 벡터 $r^m$을 이어 붙여 넣는다. $d$는 인코더의 특징 차원이다. 회전 행렬 $R^m\in SO(n)$은 회전 벡터를 변환하는 함수 $f_r$로 구한다.

특징은 각 조각의 중심을 원점으로 옮긴 뒤 추출한다. 회전 등변(rotation-equivariant) 인코더는 조각을 회전했을 때 특징에도 그 회전에 대응하는 변환이 일어나도록 한다. 따라서 특징을 통해 조각의 방향에 관한 단서를 전달할 수 있다. 기본 모델은 모든 노드 쌍을 연결하는 완전 그래프에서 출발한다. 통합 메시지 전달(Unified Message Passing, UniMP) 층의 멀티헤드 어텐션(multi-head attention)은 각 노드를 갱신할 때 이웃 조각의 정보에 부여할 가중치를 계산한다.

## 임의 자세에서 조립 상태로 돌아오는 확산

조각 $m$의 정답 자세 $x_0^m$은 이동 벡터 $s_0^m$과 회전 벡터 $r_0^m$을 이어 붙인 벡터다. 조립된 전체 자세는 $X_0=\{x_0^m\}_{m=1}^M$로 쓴다.

2D 입력 패치의 초기 회전은 $\{0,\pi/2,\pi,3\pi/2\}$ 중 하나이며, 특징 추출에는 이 네 회전이 이루는 순환군 $Z_4$에 등변인 ResNet18을 사용한다. 모델은 회전을 $r^m=[\cos(\theta^m),\sin(\theta^m)]^\top$으로 표현하고 각도 $\theta^m$을 연속 영역에서 최적화한다. 기본 순방향 과정은 이동 성분과 회전 벡터 성분을 이어 붙인 자세에 가우시안 잡음(Gaussian noise)을 더한다. 시각 $t$에서 잡음이 섞인 조각 자세 $x_t^m$의 조건부 분포는 논문의 식 (1)과 같다.

$$
q(x_t^m\mid x_0^m)
=
\mathcal{N}\!\left(x_t^m;\sqrt{\bar\alpha_t}\,x_0^m,(1-\bar\alpha_t)I\right).
$$

단계별 잡음 분산 $\beta_t$는 선형 스케줄을 따르며, $\bar\alpha_t=\prod_{c=1}^t(1-\beta_c)$는 시각 $t$까지의 누적 계수다. 평균은 이 계수의 제곱근으로 정답 자세를 축소한 값이고, 공분산은 항등행렬 $I$에 $1-\bar\alpha_t$를 곱한 값이다.

3D에서는 이동에 가우시안 순방향 과정을 적용하고, 회전은 리 군(Lie group) $SO(3)$ 위에서 확산시킨다. 3D 회전을 나타내는 네 성분의 단위 사원수(unit quaternion)에 가우시안 잡음을 직접 더하면 단위 노름 $\lvert q^m\rvert=1$이 깨질 수 있기 때문이다.

학습 목표는 잡음이 섞인 자세 집합 $X_t$, 조각 특징의 집합 $H=\{h^m\}_{m=1}^M$, 시각 $t$를 입력받아 정답 자세의 추정값 $\hat X_0$을 얻는 것이다. 추론은 무작위 자세 $X_T$에서 시작한다. 논문이 기본 역방향 과정으로 제시한 식 (2)에서 $\alpha_t=1-\beta_t$는 한 단계의 계수다. 잡음 추정값 $\epsilon_\theta(X_t,H,t)$에 곱하는 계수는 $(1-\alpha_t)/\sqrt{1-\bar\alpha_t}$이고, 그 항을 $X_t$에서 뺀 결과에 곱하는 계수는 $1/\sqrt{\alpha_t}$다. 이 갱신이 한 단계 전의 자세 $\hat X_{t-1}$을 구하며, 추론은 조각 특징을 조건으로 유지하면서 $t=0$까지 자세를 갱신한다.

![조각 특징과 현재 자세를 입력받아 자세를 갱신하는 DiffAssemble](/assets/img/posts/diffassemble-a-unified-graph-diffusion-model-for/figure2.jpg){: w="800" }
_그림 2. 3D 조립 예시에서 순방향 과정은 조각의 위치와 방향을 흐트러뜨리고, 역방향 과정은 조각 특징을 조건으로 자세를 복원한다._

이동 손실은 복원한 이동 벡터 $\hat s_0^m$과 정답 $s_0^m$ 사이의 제곱 거리를 조각별로 평균한다.

$$
\mathcal L_{\mathrm{tr}}
=
\frac{1}{M}\sum_{m=1}^{M}
\left\lVert s_0^m-\hat s_0^m \right\rVert_2^2.
$$

회전 손실은 정답 회전 벡터 $r_0^m$과 예측 회전 벡터 $\hat r_0^m$을 각각 행렬로 변환한 뒤, 상대 회전이 항등행렬 $I$에서 얼마나 벗어났는지 측정한다.

$$
\mathcal L_{\mathrm{rt}}
=
\frac{1}{M}\sum_{m=1}^{M}
\left\lVert f_r(r_0^m)^\top f_r(\hat r_0^m)-I \right\rVert_2^2.
$$

회전 행렬의 전치는 역행렬이다. 정답 회전의 전치를 왼쪽에서 곱하면 예측 회전을 정답 기준으로 표현할 수 있다. 두 회전 행렬이 같으면 행렬 곱이 $I$가 되어 해당 조각의 회전 손실은 0이다.

이 절에 쓰인 식의 유도는 [SO(3)와 SE(3), 쿼터니언](/posts/math-rotations/)에서 다룬다.

## Breaking Bad의 이동·회전 오차와 조각 정확도

Breaking Bad의 일상 물체 부분집합에는 병, 접시, 잔 등 20개 클래스가 있다. 데이터셋은 2~100개 파편으로 나뉜 물체를 제공하며, 논문은 2~20개 파편으로 구성된 물체로 학습하고 평가했다. 파편의 중심을 원점으로 옮기고 무작위로 회전시킨 상태에서 각 파편을 물체의 기준 자세로 되돌리는 것이 목표다. 파편은 1,000점의 점군(point cloud)으로 표현하며, VN-DGCNN이 반환하는 특징 중 회전 등변 특징을 사용한다.

평가에서는 회전과 이동의 평균제곱근 오차(root mean squared error, RMSE)를 따로 측정한다. 조각 정확도(part accuracy, PA)는 조립한 조각과 정답 조각 사이의 챔퍼 거리(Chamfer distance)가 0.01 미만인 조각의 비율이다.

| 방법 | 회전 RMSE ↓ (°) | 이동 RMSE ↓ ($\times 10^{-2}$) | PA ↑ (%) |
|---|---:|---:|---:|
| Global | 81.6 | 15.2 | 17.5 |
| DGL | 81.4 | 14.9 | 25.4 |
| LSTM | 87.4 | 15.8 | 11.3 |
| NSM 다중 조각 변형 | 83.3 | 15.3 | 10.6 |
| SE(3)-Equiv | 77.9 | 16.7 | 8.1 |
| DiffAssemble | **73.3** | **14.8** | **27.5** |

표 1의 비교군에서는 SE(3)-Equiv가 회전 RMSE에서, DGL이 이동 RMSE와 PA에서 가장 좋은 성능을 냈다. DiffAssemble은 이 실험에서 세 지표 모두 비교군의 최고 성능을 넘어섰다. 그림 3에서는 와인잔 몸통과 병의 큰 파편이 전체 형태에 가깝게 배치됐지만, 와인잔 줄기의 작은 파편 사이에는 틈이 남았다.

![Breaking Bad의 와인잔과 병에서 DiffAssemble과 SE(3)-Equiv의 조립 결과 비교](/assets/img/posts/diffassemble-a-unified-graph-diffusion-model-for/figure3.png){: w="700" }
_그림 3. 각각 네 조각으로 파손된 와인잔과 병의 조립 결과를 같은 기준 좌표계에서 가로로 띄워 비교한다._

표 2의 구성 변경 실험(ablation)은 특징의 회전 성질, 확산 설계, 메시지 전달 방식이 세 지표에 미치는 영향을 비교한다.

| 변경 | 회전 RMSE ↓ (°) | 이동 RMSE ↓ ($\times 10^{-2}$) | PA ↑ (%) |
|---|---:|---:|---:|
| 비등변 인코더 | 81.68 | 17.04 | 18.32 |
| 회전 불변 인코더 | 77.06 | 18.09 | 14.27 |
| 6차원 회전 표현에 가우시안 잡음 적용 | 75.60 | 18.80 | 18.50 |
| 챔퍼 거리 손실 제외 | **72.75** | **14.78** | 24.10 |
| 챔퍼 거리 손실 포함 | 73.34 | 14.82 | **27.48** |
| 확산 없이 단일 단계로 자세 예측 | 83.60 | 17.12 | 3.10 |
| UniMP를 표준 GCN으로 교체 | 74.56 | 15.79 | 21.33 |

단일 단계로 자세를 예측한 변형에서 조각 정확도가 가장 낮았다. 회전 등변 특징을 비등변 또는 불변 특징으로 바꾸거나, UniMP를 모든 노드가 연결된 표준 그래프 합성곱 네트워크(graph convolutional network, GCN)로 바꿨을 때도 기본 모델보다 세 지표가 악화됐다. 6차원 회전 변형에서는 회전 표현과 잡음 주입 방식이 함께 바뀌었다. 이동·회전 손실에 챔퍼 거리 손실을 추가한 변형에서는 PA가 높아졌고 회전과 이동 RMSE는 소폭 커졌다.

## 연속 자세를 격자로 평가한 얼굴과 회화 퍼즐

표준 2D 실험에서는 겹치지 않는 정사각형 패치 36~144개를 좌표 범위가 $[-1,1]$인 2차원 공간에 배치한다. 평가 시에는 각 패치에 연속 이동과 회전의 예측값을 적용한 뒤 위치를 가장 가까운 격자 칸에, 방향을 가장 가까운 $\pi/2$의 배수에 맞춘다. 직접 비교 지표(direct comparison metric)는 정답 칸과 정답 방향을 모두 맞힌 패치의 비율이다.

조각이 모두 주어진 표 3에서는 격자 크기별 최적화 방식의 최고 정확도와 DiffAssemble의 세 구성을 비교했다. 수치는 정확도(%)다.

| 데이터셋 | 격자 | 최적화 방식 최고 | 확산 제외 | 회전 등변 인코더 제외 | DiffAssemble |
|---|---|---:|---:|---:|---:|
| PuzzleCelebA | 6×6 | 98.63 (Yu) | 99.43 | 96.12 | **99.51** |
| PuzzleCelebA | 8×8 | **97.45 (Huroyan)** | 79.84 | 71.62 | 87.66 |
| PuzzleCelebA | 10×10 | 98.65 (Huroyan) | 99.05 | 91.98 | **99.30** |
| PuzzleCelebA | 12×12 | 97.08 (Huroyan) | 91.28 | 64.15 | **97.76** |
| PuzzleWikiArts | 6×6 | **94.62 (Yu)** | 73.07 | 25.31 | 90.65 |
| PuzzleWikiArts | 8×8 | **92.95 (Yu)** | 54.70 | 14.63 | 72.79 |
| PuzzleWikiArts | 10×10 | **90.99 (Yu)** | 22.68 | 8.19 | 63.33 |
| PuzzleWikiArts | 12×12 | **89.88 (Yu)** | 18.27 | 4.96 | 53.08 |

DiffAssemble은 PuzzleCelebA의 네 크기 중 세 크기에서 가장 높았고 8×8에서는 Huroyan 방식이 앞섰다. 저자들은 비슷한 자세의 얼굴이 반복되는 CelebA에서 얼굴의 구조가 패치 배치의 단서가 된다고 해석했다. 구도와 화풍이 다양한 PuzzleWikiArts에서는 패치 경계를 직접 맞추는 최적화 방식인 Yu가 네 크기 모두에서 앞섰으며, DiffAssemble의 정확도는 격자가 커질수록 내려갔다. 확산을 뺀 모델과 회전 등변 인코더를 뺀 모델은 두 데이터셋의 모든 격자 크기에서 기본 모델보다 정확도가 낮았다.

표 4는 조각의 30%를 무작위로 제거한 뒤 측정한 정확도다.

| 방법 | CelebA 6×6 (%) | CelebA 12×12 (%) | WikiArts 6×6 (%) | WikiArts 12×12 (%) |
|---|---:|---:|---:|---:|
| 최적화 비교군 최고 | 33.45 | 21.78 | 32.53 | 24.65 |
| DiffAssemble | **96.92** | **76.49** | **51.21** | **27.09** |

조각이 빠졌을 때 DiffAssemble과 최적화 비교군 사이의 정확도 차이는 얼굴 퍼즐에서 더 컸다. WikiArts 12×12에서는 DiffAssemble의 정확도가 27.09%에 머물러, 회화 퍼즐에서는 누락 조건에서의 상대적 우위와 재조립 정확도를 함께 봐야 한다.

## 가상 노드로 연결한 900조각 그래프

완전 그래프에서는 각 조각이 다른 모든 조각과 연결되므로 조각 수가 늘수록 어텐션이 처리하는 간선 수가 빠르게 증가한다. 논문은 Exphormer의 희소 어텐션(sparse attention)을 적용해 확장 그래프(expander graph)로 간선을 줄이고 가상 노드(virtual node)로 전역 연결성을 유지했다. 대형 PuzzleCelebA 실험에서는 학습 중 완전 그래프 간선의 80%를 제거하고 가상 노드 8개를 도입했다.

논문의 그림 5는 24GB NVIDIA GeForce RTX 4090의 메모리 용량을 기준선으로 표시한다. 900조각에서 희소화한 모델의 메모리 요구량은 이 기준선 아래로 내려갔다. 저자들은 희소화 조건에서 정확도가 유지됐다고 보고했다. 30×30 퍼즐 한 개를 푸는 데 DiffAssemble은 5초가 걸렸고 정확도는 95%였다. 같은 크기에서 가장 빠른 최적화 비교군인 Gallagher 방식은 55초와 58%를 기록했다. 저자들은 희소화 이후에도 높은 메모리 사용량을 한계로 들었고, 실제 스캔 데이터를 활용한 재조립을 후속 과제로 제시했다.
