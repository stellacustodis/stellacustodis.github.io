---
title: "Deep Learning for 3D Point Clouds: A Survey"
seo_title: "3D 점군 딥러닝 서베이 논문 리뷰: 분류·검출·분할 총정리"
date: 2026-11-30 03:30:31 +0900
permalink: /posts/learning-for-3d-point-clouds-a-survey/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, 3d-vision, object-detection, semantic-segmentation]
description: "3D 포인트 클라우드의 형상 분류, 객체 검출·추적, 분할을 입력 표현과 이웃 집계 방식으로 살펴보고 ModelNet, KITTI, 의미 분할 벤치마크의 평가 조건을 비교한다."
related: [point-cloud-based-scene-segmentation-a-survey, point-transformer-v3-simpler-faster-stronger, pv-rcnn-point-voxel-feature-set-abstraction-with]
paper:
  authors: "Yulan Guo, Hanyun Wang, Qingyong Hu, Hao Liu, Li Liu, and Mohammed Bennamoun"
  venue: "IEEE TPAMI 2021"
  institutions: ["Sun Yat-sen University", "Information Engineering University", "University of Oxford", "National University of Defense Technology", "University of Oulu", "University of Western Australia"]
  arxiv: "https://arxiv.org/abs/1912.12033v2"
---

## 포인트 클라우드에 격자·시점·이웃을 부여하는 방법

포인트 클라우드(point cloud)는 3차원 좌표를 격자에 양자화하지 않고 기록한다. 저장 순서에는 공간적 의미가 없으므로, 이웃을 명시적으로 사용하는 연산은 좌표나 특징에 따라 점 사이의 관계를 구성한다. Guo 등의 서베이는 형상 전체의 클래스, 장면 속 객체의 박스와 움직임, 점별 레이블을 예측하는 방법을 정리한다. 이 글의 비교는 2020년 6월 공개된 arXiv v2를 기준으로 한다. [서베이 프로젝트 페이지](https://github.com/QingyongHu/SoTA-Point-Cloud)

다중 시점(multi-view) 방식은 3D 형상을 여러 2D 영상으로 투영해 시점별 특징을 추출한다. MVCNN은 시점 축의 최댓값으로 전역 특징을 만들고, View-GCN은 시점 사이의 관계를 그래프로 모델링한 뒤 특징을 모은다. 볼륨 기반 방식은 공간을 복셀(voxel)로 나눠 3D 합성곱을 적용한다. 같은 공간을 세 축에서 각각 $r$칸으로 나누면 밀집 격자에 $r^3$개의 셀이 생긴다. OctNet은 정규 격자와 얕은 옥트리(octree)를 결합해 고해상도 입력의 메모리와 실행 비용을 줄인다. 점 기반 방식은 점의 원래 좌표를 입력으로 사용한다.

서베이 표 1의 데이터셋은 과제마다 입력을 얻는 조건이 어떻게 달라지는지 보여 준다. 합성 메시에서 얻은 형상 분류 점수를 실측 데이터에 적용해 해석할 때는 가림과 배경 잡음의 영향을 고려해야 한다. 검출용 데이터에서도 실내 RGB-D와 실외 주행 LiDAR는 센서와 장면의 점 밀도가 다르다.

| 과제 | 데이터셋 | 데이터 유형 또는 장면 | 표현 또는 센서 |
|---|---|---|---|
| 형상 분류 | ModelNet40 | 합성 | 메시 |
| 형상 분류 | ScanObjectNN | 실측 | 포인트 클라우드 |
| 객체 검출·추적 | ScanNetV2 | 실내 | RGB-D 및 메시 |
| 객체 검출·추적 | KITTI | 도심 주행 | RGB 및 LiDAR |

## PointNet의 채널별 최댓값과 PointNet++의 이웃 집계

[PointNet](/posts/pointnet-deep-learning-on-point-sets-for-3d-clas/)은 각 점에 같은 다층 퍼셉트론(multilayer perceptron, MLP)을 적용한 뒤 점 축에서 최대 풀링(max pooling)을 수행한다. 그림 3의 계산을 수식으로 풀어 쓰면, $n$은 입력 점 수이고 $M$은 점별 특징 채널 수다. $i=1,\ldots,n$에 대해 $x_i\in\mathbb{R}^3$은 점 하나의 좌표이고, 공유 MLP $\phi\colon\mathbb{R}^3\to\mathbb{R}^M$는 이를 특징 벡터로 바꾼다.

$$
H_{i,j}=\phi(x_i)_j,\qquad
 g_j=\max_{1\le i\le n} H_{i,j},\qquad j=1,\ldots,M.
$$

$H$는 $n\times M$인 점별 특징 배열이고, $g$는 $1\times M$인 형상 전체의 특징이다. 점 순서를 바꾸면 $H$의 행만 재배열되므로 각 열의 최댓값과 최종 분류 입력은 그대로다. 채널마다 최댓값을 제공하는 점은 다를 수 있다.

![점별 공유 MLP와 점 축 최대 풀링으로 구성된 PointNet](/assets/img/posts/learning-for-3d-point-clouds-a-survey/fig3.png){: w="700" }
_그림 3. 좌표를 입력으로 사용하는 PointNet의 간략화된 구조._

공유 MLP가 계산하는 점별 특징에는 이웃 점 사이의 관계가 직접 들어가지 않는다. [PointNet++](/posts/pointnet-deep-hierarchical-feature-learning-on-p/)는 대표점을 샘플링하고 주변 점을 묶은 뒤, 각 그룹에 PointNet을 적용한다. 이 집합 추상화(set abstraction)를 반복하면 좁은 영역의 기하 특징을 더 넓은 영역의 표현으로 모을 수 있다. 점의 표본 밀도가 불균일할 때는 같은 반경 안에 들어오는 점 수가 달라진다. PointNet++의 다중 스케일 및 다중 해상도 그룹화는 이런 밀도 차이를 다루기 위한 설계다.

## 상대 위치에 가중치를 주는 커널과 특징 공간의 이웃 그래프

점 합성곱(point convolution)은 중심점 주변의 특징을 가중합한다. 연속 커널은 중심에 대한 이웃의 상대 위치에 따라 가중치를 계산한다. RS-CNN은 상대 위치와 거리 같은 관계를 MLP에 입력한다. [KPConv](/posts/kpconv-flexible-and-deformable-convolution-for-p/)는 이웃과 커널점 사이의 유클리드 거리로 가중치를 정한다. 이산 커널은 이웃을 중심 주변의 셀에 배정한다. Hua 등의 Pointwise-CNN은 같은 셀에 속한 점의 특징을 먼저 평균하고, 셀별 가중치를 적용해 합친다. 셀 경계와 공간 해상도가 어떤 점들이 가중치를 공유할지 결정한다.

PointConv는 연속 합성곱을 중요도 표본추출(importance sampling)에 따른 몬테카를로 추정으로 구성한다. 위치에 따른 가중치 함수는 이웃 특징을 얼마나 반영할지 정하고, 밀도 항은 점이 고르지 않게 표본화된 조건을 계산에 반영한다. 서베이는 이 연산을 행렬곱과 2D 합성곱으로 재구성했을 때 같은 파라미터 설정에서 메모리 사용량이 약 64분의 1로 줄었다고 보고한다.

그래프 방식에서는 점이 정점이고 이웃 관계가 간선이다. [DGCNN](/posts/dynamic-graph-cnn-for-learning-on-point-clouds/)은 특징 공간에서 그래프를 구성하고 층을 지날 때마다 갱신한다. EdgeConv는 이웃 간선의 특징을 MLP로 계산하고, 중심점마다 채널별 대칭 연산으로 이 특징들을 모은다. 다음 층의 이웃은 새로 계산한 특징에 따라 달라질 수 있다. 스펙트럼 방식은 그래프 라플라시안의 고유벡터를 이용해 신호를 필터링한다. 서베이는 그래프 구조가 달라질 때 스펙트럼 연산을 확장하는 문제를 이 계열의 과제로 꼽는다. Kd-Net과 같은 계층 자료구조 기반 방식은 트리의 자식 노드 특징을 위로 전달해 루트에서 전역 표현을 얻는다.

## ModelNet에서 입력과 파라미터 수가 달라지는 경우

전체 정확도(overall accuracy, OA)는 모든 테스트 표본을 기준으로 집계한다. 평균 클래스 정확도(mean class accuracy, mAcc)는 클래스별 정확도에 같은 비중을 준다. 서베이 표 2의 점 기반 형상 분류 결과 중 대표 행을 옮겼다. 표의 `—`는 보고값이 없는 항목이다.

| 모델 | 입력 | 파라미터 수(백만) | ModelNet40 OA(%) | ModelNet40 mAcc(%) | ModelNet10 OA(%) |
|---|---|---:|---:|---:|---:|
| PointNet | 좌표 | 3.48 | 89.2 | 86.2 | — |
| PointNet++ | 좌표 | 1.48 | 90.7 | — | — |
| DGCNN | 좌표 | 1.84 | 92.2 | 90.2 | — |
| RS-CNN | 좌표 | — | 93.6 | — | — |
| DensePoint | 좌표 | 0.53 | 93.2 | — | 96.6 |
| Grid-GCN | 좌표 | — | 93.1 | 91.3 | 97.5 |
| KPConv rigid | 좌표 | — | 92.9 | — | — |
| KPConv deform | 좌표 | — | 92.7 | — | — |
| PointASNL | 좌표 | — | 92.9 | — | 95.7 |
| PointASNL | 좌표와 법선 | — | 93.2 | — | 95.9 |

DensePoint와 Grid-GCN의 OA 순서는 ModelNet40과 ModelNet10에서 바뀐다. KPConv의 고정 커널은 변형 커널보다 표의 ModelNet40 OA가 높다. PointASNL은 좌표만 쓴 결과와 법선(normal)을 함께 쓴 결과를 따로 보고했다. 표의 정확도와 파라미터 수는 모델별 보고 결과이며, 연산자 하나의 효과를 비교하려면 입력과 평가 조건을 맞춰야 한다.

## 3D 박스 후보를 만드는 위치와 보정 비용

후보 영역(region proposal) 기반 검출기는 장면에서 객체가 있을 만한 곳을 찾고, 후보마다 특징을 모아 클래스와 박스를 보정한다. MV3D는 조감도(bird’s-eye view, BEV)에서 만든 후보를 LiDAR 정면 뷰와 RGB 영상 등의 특징 맵에 투영해 융합한다. PointRCNN은 포인트 클라우드에서 전경 점을 분리해 3D 후보를 만든다. Frustum PointNets는 2D 검출기가 내놓은 박스를 3D 절두체(frustum)로 확장하고 그 안의 점을 처리한다. 해당 물체의 2D 박스가 검출되지 않으면 그 박스로부터 시작하는 3D 후보도 생성되지 않는다.

PV-RCNN은 희소 3D 합성곱으로 후보를 만들고, 복셀 특징을 소수의 키포인트에 모아 후보 영역의 박스 보정에 활용한다. VoteNet은 관측된 표면 점에서 객체의 가상 중심으로 투표하고, 그 투표를 모아 후보를 만든다. 서베이에 따르면 VoteNet은 ScanNet과 SUN RGB-D 두 실내 벤치마크에서 기하 정보만으로 선행 방법보다 높은 검출 성능을 보였다. 물체 일부가 가려지면 가상 중심의 추정이 불안정해질 수 있다.

단일 단계(single-stage) 검출기는 클래스 점수와 박스를 한 단계에서 예측한다. BEV 입력을 쓰는 PIXOR는 장면을 일정 간격의 셀로 나누고 반사 강도도 격자에 표현한 뒤, 완전 합성곱 네트워크로 객체의 위치와 방향각을 추정한다. 이산화 기반 PointPillars는 수직 기둥에 들어온 점을 PointNet 계열 인코더로 처리하고, 학습한 기둥 특징을 2D 의사 이미지에 배치해 박스를 예측한다. 점 기반 3DSSD는 공간 거리와 특징 거리에 따른 최원점 샘플링(farthest point sampling, FPS)을 함께 사용한다. 그렇게 남긴 대표점을 활용해 PointRCNN에 있던 특징 전파와 박스 정제 단계를 덜어낸다.

서베이 표 3과 표 4는 KITTI 테스트의 3D 검출과 BEV 검출을 각각 집계한다. 평균 정밀도(average precision, AP)는 정밀도-재현율 곡선 아래 면적이다. 두 표가 명시한 교집합 대 합집합 비율(intersection over union, IoU) 임계값은 자동차 0.7, 보행자와 자전거 이용자 0.5다. 아래 값은 보통 난이도(Moderate)에서의 AP와 서베이에 보고된 처리 속도다.

| 모델 | 입력 | 속도(fps) | 자동차 3D AP(%) | 자동차 BEV AP(%) | 보행자 3D AP(%) | 자전거 이용자 3D AP(%) |
|---|---|---:|---:|---:|---:|---:|
| MV3D | LiDAR와 영상 | 2.8 | 63.63 | 78.93 | — | — |
| PointRCNN | LiDAR | 10.0 | 75.64 | 87.39 | 39.37 | 58.82 |
| F-ConvNet | LiDAR와 영상 | 2.1 | 76.39 | 85.84 | 43.38 | 65.07 |
| PV-RCNN | LiDAR | 12.5 | 81.43 | 90.65 | — | — |
| PointPillars | LiDAR | 62.0 | 74.31 | 86.56 | 41.92 | 58.65 |
| SA-SSD | LiDAR | 25.0 | 79.79 | 91.03 | — | — |
| 3DSSD | LiDAR | 25.0 | 79.57 | 89.02 | 44.27 | 64.10 |

서베이는 당시 KITTI의 3D와 BEV 검출에서 후보 기반 계열이 전반적으로 앞섰다고 정리한다. 보통 난이도에서 PV-RCNN과 SA-SSD를 비교하면 자동차 3D AP는 PV-RCNN이, 자동차 BEV AP는 SA-SSD가 높다. LiDAR를 쓰는 3DSSD와 PointRCNN을 비교하면 3DSSD가 표의 세 클래스에서 더 높은 3D AP를 기록했고 보고 속도도 빨랐다.

장거리 검출과 영상 텍스처 활용은 서베이가 꼽은 과제다. LaserNet++는 3D 점을 영상에 투영해 대응 픽셀과 연결하고, 이 대응으로 RGB 특징을 결합한다. 서베이는 50~70 m 구간을 장거리 검출 성능이 개선된 예로 든다. MMF는 2D 검출, 지면 추정, 깊이 완성을 함께 학습해 센서 간 표현을 만드는 다중 과제 접근을 보여 준다.

## 객체 박스의 추적과 점별 장면 흐름

단일 객체 추적은 첫 프레임에서 주어진 객체의 위치를 바탕으로 이후 프레임의 상태를 추정한다. Giancola 등의 샴 네트워크(siamese network)는 칼만 필터로 후보를 만들고, 템플릿과 후보의 특징을 코사인 유사도로 비교한다. P2B는 탐색 영역의 점 특징에 목표 객체의 특징을 결합한 뒤 허프 투표(Hough voting)로 잠재 중심을 찾는다. 서베이에 인용된 실험에서 P2B는 Giancola 등의 방식보다 높은 추적 성능을 보이며 실시간으로 동작했다.

다중 객체 추적의 사례인 Complexer-YOLO는 2D 영상의 의미 정보를 결합한 복셀 표현을 만들고, 프레임 간 시간 정보를 이용해 여러 객체를 추적한다. 서베이는 단일 객체 추적에는 Precision과 Success, 다중 객체 추적에는 AMOTA와 AMOTP가 주로 쓰인다고 정리한다.

장면 흐름(scene flow)은 두 포인트 클라우드 $\mathcal{X}$와 $\mathcal{Y}$ 사이의 움직임을 점별 변위로 표현한다. $N$은 $\mathcal{X}$의 점 수, $x_i$는 그중 한 점, $x'_i$는 $\mathcal{Y}$에서 그 점에 대응하는 위치다. 서베이는 각 점의 3차원 변위 $d_i$를 모은 장면 흐름 $D$와 대응 위치를 다음과 같이 정의한다.

$$
D=\{d_i\}^{N},\qquad x'_i=x_i+d_i.
$$

같은 첨자 $i$는 출발점과 그 점의 대응 위치를 연결한다.

![KITTI의 연속한 두 포인트 클라우드와 출발점 집합을 이동한 결과](/assets/img/posts/learning-for-3d-point-clouds-a-survey/fig9.jpg){: w="700" }
_그림 9. 빨간색은 출발 프레임의 점 집합, 녹색은 다음 프레임의 점 집합, 파란색은 출발점 집합을 이동한 결과다._

FlowNet3D는 연속한 두 포인트 클라우드를 받아 점 특징과 움직임 특징을 학습하며, 흐름 임베딩(flow embedding)으로 두 프레임의 정보를 연결한다. 서베이는 일부 예측 벡터의 방향 오차와 변형 객체가 많은 장면에서의 어려움을 짚는다. 후속 연구는 코사인 거리로 방향 차이를 줄이고, 점과 평면 사이의 거리로 표면에 대한 위치 오차를 반영한다.

Mittal 등은 정답 변위가 없는 대규모 데이터에서 이동시킨 점의 최근접점을 임시 대응으로 삼아 학습한다. 최근접점이 실제 대응과 다를 수 있으므로 역방향 흐름도 추정하고, 점이 원위치로 돌아오도록 순환 일관성(cycle consistency) 손실로 제약한다. 서베이에 인용된 실험에서는 이 자기지도(self-supervised) 방식이 비교 대상인 지도학습 방식보다 높은 성능을 보였다.

## 의미 분할의 역투영, 복셀 해상도, 점별 수용영역

의미 분할(semantic segmentation)은 장면의 각 점에 클래스 레이블을 붙인다. 투영 기반 방식은 2D 영상에서 픽셀별 점수를 계산해 원래 3D 점에 옮긴다. 여러 시점을 쓰는 경우에는 점으로 되돌린 점수를 합치며, 시점 선택과 가림에 따라 활용할 수 있는 정보가 달라진다. LiDAR의 구면 거리 영상에서 예측하는 RangeNet++는 점으로 레이블을 되돌린 뒤 최근접 이웃을 이용한 후처리로 이산화와 경계 부근의 오류를 줄인다.

복셀 해상도가 낮으면 클래스 경계 양쪽의 점들이 한 복셀에 들어가기 쉽다. 복셀 단위 예측을 그대로 옮기면 그 점들이 같은 레이블을 받아 경계의 세부 정보가 사라진다. 복셀을 작게 하면 경계를 더 세밀하게 구분할 수 있고, 같은 공간을 덮는 밀집 격자의 셀 수가 늘어 메모리와 연산 비용이 커진다. SEGCloud는 거친 복셀 예측을 삼선형 보간(trilinear interpolation)으로 점에 옮긴 뒤, 완전 연결 조건부 랜덤 필드(conditional random field, CRF)로 점별 레이블의 공간적 일관성을 반영한다.

서브매니폴드 희소 합성곱(submanifold sparse convolution)은 출력 위치를 이미 점유된 복셀로 제한해 빈 공간에 드는 메모리와 연산을 줄인다. SPLATNet은 점을 희소 격자에 보간하고 점유된 부분에서 합성곱을 실행한 뒤, 출력을 다시 점에 보간한다. 3DMV 같은 혼합 방식은 영상 특징을 3D로 역투영해 기하 특징과 합친다.

점 기반 분할에서는 각 점의 특징에 어느 범위까지 문맥을 담을지가 중요하다. KPConv는 반경으로 이웃을 정해 물리적 공간에서 수용영역(receptive field)의 크기를 유지하고, 격자 기반 부분 표본추출로 밀도 변화에 대응한다. Engelmann 등은 수용영역이 이웃 집계 방식의 분할 성능에 미치는 영향을 실험으로 비교했다. 이들이 제안한 DPC(dilated point convolution)는 간격을 둔 이웃의 특징을 집계해 수용영역을 넓힌다.

순환 신경망(recurrent neural network, RNN) 계열은 공간을 자르거나 블록으로 나눠 특징에 처리 순서를 부여한다. 슈퍼포인트 그래프(superpoint graph)는 기하적으로 동질적인 점들을 먼저 묶고, 묶음 사이의 관계를 그래프로 처리한다.

서베이 표 5에서 발췌한 평균 IoU(mean IoU, mIoU)는 클래스별 IoU의 평균이다. 데이터셋 안에서도 평가에 쓰인 부분집합이나 분할에 따라 비교 대상이 달라진다.

| 데이터셋과 평가 분할 | 모델별 mIoU(%) |
|---|---|
| S3DIS Area 5 | PointNet 41.1, KPConv 67.1 |
| Semantic3D semantic-8 | SnapNet 67.4, ConvPoint 76.5 |
| Semantic3D reduced-8 | SnapNet 59.1, KPConv 74.6 |
| ScanNet v2 | 3DMV 48.4, MinkowskiNet 73.6 |
| SemanticKITTI | RangeNet++ 52.2, LatticeNet 52.2, RandLA-Net 55.9 |

SemanticKITTI에서 같은 mIoU를 보고한 RangeNet++와 LatticeNet은 각각 구면 투영과 희소 격자를 사용한다. 이 점수만으로는 두 표현에서 생기는 정보 손실이나 처리 비용을 비교할 수 없다. 점 기반 RandLA-Net은 무작위 샘플링으로 점 선택 비용을 낮추고 지역 특징 집계로 기하 정보를 보존한다. 서베이 저자들은 Semantic3D reduced-8에서 RandLA-Net의 집계 성능이 높은 경우에도 소수 클래스인 hardscape의 IoU는 41.1%에 그쳤다고 지적한다. 클래스 불균형의 영향은 개별 클래스의 IoU에서 드러난다.

서베이는 대규모 분할에서 최근접 이웃 검색과 반경 질의의 비용을 지적한다. 작은 입력 블록을 처리할 때의 성능만으로는 센서가 획득한 전체 장면을 처리하는 비용을 알기 어렵다. 점과 복셀을 함께 쓰는 표현, 일부 점이나 영역에만 레이블을 주는 약한 지도(weak supervision), 연속 프레임의 시공간 정보를 활용하는 방법은 각각 이웃 구성 비용, 주석 비용, 문맥 범위를 다루는 연구 방향이다.

## 같은 클래스의 객체를 가르고, 한 객체를 부품으로 나누기

인스턴스 분할(instance segmentation)은 같은 클래스에 속하는 객체도 서로 다른 점 마스크로 구분한다. 후보 기반 3D-SIS는 RGB-D 스캔에서 박스와 클래스, 인스턴스 마스크를 예측한다. 이 계열에서는 후보별 처리와 중복 후보 제거가 비용이 될 수 있다. 3D-BoNet은 박스를 직접 회귀하고 점별 이진 분류기로 각 인스턴스의 소속을 정하는 단일 단계 설계를 보여 준다.

후보 없이 분할하는 방법은 점별 특징을 학습해 같은 객체의 점을 군집으로 묶는다. SGPN처럼 $n$개 점의 모든 쌍에 대한 유사도를 행렬로 다루면 행렬에는 $n^2$개의 칸이 생긴다. 서베이는 이 메모리 부담을 SGPN의 확장성 제약으로 지적한다. PointGroup은 의미 분할과 오프셋 예측을 함께 사용하고, 두 점 집합에서 군집을 구성해 그룹의 점수를 매긴다. 서베이는 경계를 명시적으로 검출하지 않는 군집화 방식에서 객체성(objectness), 즉 묶인 점들이 하나의 객체에 해당하는 정도가 낮을 수 있다고 지적한다.

부품 분할(part segmentation)에서는 같은 부품 레이블 아래에서도 형상이 크게 달라지고, 같은 종류의 객체라도 부품 수가 달라질 수 있다. SyncSpecCNN은 구조가 다른 형상 그래프 사이에서 스펙트럼 특징을 공유하도록 변환을 학습한다. Yu 등의 PartNet은 재귀적 이진 분할로 분해를 이어가 형상의 구조에 따라 부품 수를 정한다. BAE-NET은 형상 재구성 손실을 이용해 분기별 표현과 점의 좌표로 부품 소속을 예측하도록 학습한다. 서베이는 BAE-NET이 형상 의미 정보를 통합하지 않는 점과 초기 파라미터에 민감한 점을 안정적인 부품 추정을 어렵게 하는 요인으로 지적한다.
