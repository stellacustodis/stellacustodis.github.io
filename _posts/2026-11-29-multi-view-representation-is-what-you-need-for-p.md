---
title: "MULTI-VIEW REPRESENTATION IS WHAT YOU NEED FOR POINT-CLOUD PRE-TRAINING"
seo_title: "MVNet 논문 리뷰: 다중 시점 표현으로 점군 사전학습하기"
date: 2026-11-29 00:17:59 +0900
permalink: /posts/multi-view-representation-is-what-you-need-for-p/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, multi-view, knowledge-transfer, pre-training]
description: "MVNet은 포인트 클라우드에서 계산한 점별 특징을 두 카메라 뷰에 투영해 2D 교사 모델의 특징과 정렬하고, 뷰 사이의 픽셀 대응을 예측한다. 두 학습 신호가 ScanNet 의미 분할에서 어떻게 기여하는지 살펴본다."
related: [harnessing-text-to-image-diffusion-models-for-po, unsupervised-point-cloud-representation-learning, pointnet-deep-hierarchical-feature-learning-on-p, point-transformer]
paper:
  authors: "Siming Yan, Chen Song, Youkang Kong, Qixing Huang"
  venue: "ICLR 2024"
  presentation: "Poster"
  institutions: ["UT Austin", "Microsoft Research Asia"]
---

## 두 RGB-D 뷰에 다시 펼치는 점별 특징장

MVNet은 포인트 클라우드에서 계산한 3D 특징을 두 카메라 뷰에 투영해 사전학습한다. 각 뷰에서는 동결된 이미지 모델의 중간 특징을 학습 목표로 삼고, 두 뷰 사이에서는 같은 3D 위치를 관측하는 픽셀의 대응 관계를 예측한다. 두 과제를 함께 적용해 이미지 모델의 표현을 활용하면서 점별 특징에 기하 단서를 남기는 것이 목적이다.

실내 장면의 포인트 클라우드는 2D 이미지보다 공개 데이터가 적고, 과업별 3D 주석을 얻는 비용도 높다. 형상 단위 사전학습에서는 일부 점을 가린 뒤 원래 형상을 복원하는 과제가 널리 쓰였다. 장면 단위의 PointContrast는 여러 뷰에서 관측한 3D 점 쌍으로 대조 학습(contrastive learning)을 수행한다. 논문은 장면 단위 대조 학습을 폭넓게 적용하는 데 큰 배치와 신중한 양성·음성 쌍 구성이 부담이 된다고 지적한다. 다중 뷰를 활용한 기존 3D 인식에서는 뷰별 2D 예측을 집계하거나 2D 특징을 3D로 옮기는 접근도 쓰였다. MVNet에서 다중 뷰는 3D 네트워크가 만든 특징을 학습시키는 데 쓰인다.

같은 장면의 두 RGB-D 스캔을 $(I_1,D_1)$, $(I_2,D_2)$로 둔다. $I_i$는 RGB 이미지, $D_i$는 깊이 맵이다. 카메라 파라미터와 깊이로 각 스캔의 픽셀을 3D로 역투영하고 두 스캔의 점을 이어 붙이면 $P\in\mathbb{R}^{M\times 6}$을 얻는다. $M$은 합친 점의 수이며, 각 행은 3D 좌표 세 성분과 RGB 세 성분을 담는다. 특징 인코딩 네트워크는 입력 점마다 길이 $C$의 벡터를 만들어 $F_P\in\mathbb{R}^{M\times C}$를 출력한다.

![두 RGB-D 스캔에서 점별 특징을 만들고 두 뷰로 투영하는 MVNet의 구조](/assets/img/posts/multi-view-representation-is-what-you-need-for-p/figure2.png){: w="800" }
_그림 2. 투영 특징은 뷰별로 RGB 이미지의 교사 특징과 정렬되며, 두 뷰의 픽셀 대응을 예측하는 데에도 쓰인다._

장면 실험의 특징 인코딩 네트워크는 Sparse Residual U-Net(SR-UNet)이다. 인코더는 합성곱 21층, 디코더는 13층이며 두 경로 사이에 스킵 연결(skip connection)을 둔다. 먼저 한 변이 0.05 m인 격자로 $P$를 복셀화한다. $M'$개 복셀을 나타내는 $V\in\mathbb{R}^{M'\times 6}$에서 복셀별 특징 $F_V\in\mathbb{R}^{M'\times C}$를 계산한 뒤, 거리에 기반한 $k$-최근접 이웃 보간으로 원래 $M$개 점의 특징 $F_P$를 얻는다. 각 픽셀은 $P$를 구성할 때 그 픽셀에서 얻은 점과 일대일로 대응한다. 이 대응을 따라 보간을 마친 원래 점의 특징을 각 픽셀에 배치하면 두 뷰의 특징 맵 $F_1,F_2$가 된다. 각 맵의 크기는 $H\times W\times C$이며, $H\times W$는 입력 뷰의 해상도다.

## 세 번째 블록부터 맞추는 DINOv2 특징

같은 뷰에서 교사 $f_p$에는 RGB 이미지 $I_i$를, 학습할 네트워크 $f_k$에는 3D 특징을 투영한 $F_i$를 넣는다. 두 네트워크는 ViT-B 구조를 사용하며, $f_k$의 첫 층은 $C$채널 입력을 받도록 확장한다. 교사는 [DINOv2](/posts/dinov2-learning-robust-visual-features-without-s/) 사전학습 가중치를 고정한 상태에서 목표 특징을 계산한다. 정렬 손실로 $f_k$와 투영 특징을 만든 3D 네트워크를 함께 갱신한다.

![동결된 RGB 교사와 투영 특징 네트워크의 대응 블록 출력을 비교하는 구조](/assets/img/posts/multi-view-representation-is-what-you-need-for-p/figure3.png){: w="700" }
_그림 3. 동결된 RGB 교사와 투영 특징 네트워크에서 세 번째 블록부터 서로 대응하는 출력을 맞춘다._

$N$을 두 네트워크의 블록 수, $B_j^{\text{pre-trained}}$를 교사의 $j$번째 블록 출력, $B_j^{\text{2D}}$를 $f_k$의 같은 블록 출력으로 둔다. 한 뷰에 적용하는 지식 전이 손실은 대응 블록 출력의 차이에 대한 제곱 $L_2$ 노름을 더한 값이다.

$$
\mathcal{L}_{2d} =
\sum_{j=3}^{N}
\left\|B_j^{\text{pre-trained}}-B_j^{\text{2D}}\right\|_2^2 .
\tag{1}
$$

ScanNet 의미 분할 검증에서는 세 번째 블록부터 정렬했을 때 mIoU가 가장 높았다(그림 6). 첫 번째나 두 번째 블록에서 시작한 설정과 네 번째 블록 이후에서 시작한 설정의 점수는 모두 그보다 낮았다. 저자들은 앞쪽 블록을 정렬할 때 성능이 낮아진 이유로 RGB와 투영 특징의 입력 차이를 제안한다.

교사 모델 비교에서 [ViT](/posts/image-is-worth-16x16-words-transformers-for-imag/)는 ImageNet-1K 분류로 사전학습한 모델을 가리킨다. 저자들은 이 ViT를 [CLIP](/posts/transferable-visual-models-from-natural-language/), SAM, DINOv2를 사용한 설정과 비교했다(그림 5). 비교한 설정은 모두 ScanNet에서 무작위 초기화로 학습한 기준값 72.2 mIoU를 넘었다. 작은 모델과 큰 모델을 함께 비교한 계열에서는 큰 쪽의 점수가 높았고, 전체 비교에서는 DINOv2-B의 점수가 가장 높았다.

## 같은 3D 위치를 가리키는 픽셀과 왕복 오차

지식 전이 손실은 뷰마다 독립적으로 계산되므로 뷰 사이의 픽셀 대응을 직접 제약하지 않는다. MVNet은 보정된 카메라로 찍은 두 이미지의 픽셀 대응이 3D 기하 복원에 쓰일 수 있다는 점에 착안해, 투영 특징에서 실제 대응을 예측하는 보조 과제를 둔다.

$x$를 첫 번째 이미지 $I_1$의 질의 픽셀 좌표, $x^{gt}$를 두 번째 이미지 $I_2$의 정답 대응 좌표, $x'$를 그 이미지에 대한 예측 좌표로 둔다. $F_1\oplus F_2$는 두 특징 맵을 가로로 나란히 붙인 문맥 특징 맵이다. 각 맵의 크기가 $H\times W\times C$이므로 연결한 맵의 크기는 $H\times 2W\times C$다. 이 문맥과 질의 $x$를 교차 어텐션(cross-attention) 트랜스포머 디코더에 넣고, 디코더 출력에 완전연결층을 적용해 $x'$를 얻는다. 식 (2)의 $\mathcal{D}$는 이 예측 경로를 나타낸다.

$$
x'=\mathcal{F}_m(x\mid F_1,F_2)
=\mathcal{D}(x,F_1\oplus F_2).
\tag{2}
$$

![가로로 연결한 두 뷰의 특징과 질의 픽셀을 사용하는 대응 예측 모듈](/assets/img/posts/multi-view-representation-is-what-you-need-for-p/figure4.png){: w="500" }
_그림 4. 첫 번째 뷰의 질의 픽셀과 두 뷰의 특징을 사용해 두 번째 뷰의 대응 좌표를 예측한다._

$$
\mathcal{L}_m =
\left\|x^{gt}-x'\right\|_2^2
+
\left\|x-\mathcal{F}_m(x'\mid F_1,F_2)\right\|_2^2 .
\tag{3}
$$

첫째 항은 $I_2$에서 예측과 정답 사이의 좌표 오차를 줄인다. 둘째 항은 예측 좌표 $x'$를 다시 질의해 $I_1$의 원래 좌표 $x$를 회복하도록 하는 순환 일관성(cycle consistency) 항이다. 왕복이 성립하는지만으로는 도착점이 정답인지 판별할 수 없으므로 첫째 항이 정답 좌표를 직접 제약한다. 두 호출은 식에서 같은 $(F_1,F_2)$를 조건으로 쓰며, 순방향과 역방향에서 비교하는 좌표는 각각 $I_2$와 $I_1$에 속한다.

$$
\mathcal{L}=\mathcal{L}_{2d}+\lambda\mathcal{L}_m,
\qquad \lambda=0.5 .
\tag{4}
$$

$\lambda$는 전체 목적함수에서 다중 뷰 일관성 손실에 곱하는 가중치다. 두 손실은 투영 전의 3D 특징에 학습 신호를 보낸다. 사전학습 후에는 특징 인코딩 네트워크의 가중치로 다운스트림 과업의 네트워크를 초기화하고, 과업별 라벨로 미세조정한다.

## ScanNet 프레임 쌍과 형상 렌더링의 선택 조건

장면 사전학습에는 약 250만 RGB-D 스캔과 1,513개 실내 장면을 포함한 ScanNet을 사용했다. 학습 세트의 영상 시퀀스 1,200개에서 스캔 19만 개를 뽑았다. 각 첫 프레임에 대해 겹침 비율이 40~80%인 프레임 다섯 개를 두 번째 뷰의 후보로 골랐다. 대응 예측의 입력은 첫 번째 뷰와 후보 중 하나가 이루는 쌍이다. 형상 사전학습에는 Objaverse와 [ShapeNet](/posts/shapenet-an-information-rich-3d-model-repository/)을 각각 사용했다. 물체마다 Blender에서 카메라 각도가 60도 간격인 뷰 여섯 개를 렌더링하고, 매 학습 스텝에 서로 이웃한 뷰 두 개를 무작위로 골랐다.

보고된 사전학습 설정은 32 GB NVIDIA V100 여덟 대, 배치 크기 64, 200 에폭이다. AdamW의 학습률은 $10^{-3}$, 가중치 감쇠는 $10^{-4}$다.

## 실내 장면 분할과 검출로 옮긴 SR-UNet 인코더

의미 분할은 ScanNet의 원래 학습·검증 분할과 S3DIS의 Area 5 및 6겹 교차검증으로 평가했다. SR-UNet에 점의 의미 범주를 예측하는 헤드를 붙였다. 저자 실험에서는 인코더에만 사전학습 가중치를 이식한 설정이 인코더와 디코더 모두에 이식한 설정보다 성능이 높았다. 아래는 논문 표 1의 주요 비교 행에서 공통 지표인 평균 교집합 대 합집합 비율(mIoU)을 정리한 것이다. 괄호 안은 3회 실행 평균이다.

| 사전학습 방법 | 백본 | S3DIS Area 5 mIoU | S3DIS 6겹 mIoU | ScanNet 검증 mIoU |
|---|---|---:|---:|---:|
| OcCo | DGCNN | 55.4 | 58.5 | — |
| MM-3DScene | PointTrans | 71.9 | — | 72.8 |
| PointContrast | SR-UNet | 70.9 | — | 74.1 |
| SceneContext | SR-UNet | 72.2 | — | 73.8 |
| MVNet | SR-UNet | 73.8 (73.3) | 78.3 (78.1) | 75.6 (75.2) |

같은 SR-UNet 백본에서 괄호 밖 보고값을 비교하면 MVNet은 ScanNet에서 PointContrast보다 1.5점, S3DIS Area 5에서 SceneContext보다 1.6점 높다.

3D 물체 검출에서는 사전학습 가중치로 초기화한 SR-UNet 인코더에 VoteNet 또는 CAGroup3D의 검출 디코더를 붙였다. 논문 표 2는 3D IoU 임곗값 0.25와 0.5에서 클래스별 평균 정밀도(AP)를 구해 다시 평균한 mAP를 보고한다. 아래에는 주요 비교 행을 실었으며, 괄호 안은 3회 실행 평균이다.

| 사전학습 방법 | 검출 구조 | ScanNet mAP@0.25 | ScanNet mAP@0.5 | SUN RGB-D mAP@0.25 | SUN RGB-D mAP@0.5 |
|---|---|---:|---:|---:|---:|
| MaskPoint | 3DETR | 63.4 | 40.6 | — | — |
| MM-3DScene | VoteNet | 63.1 | 41.5 | 60.6 | 37.3 |
| 4DContrast | VoteNet | — | 40.0 | — | 38.2 |
| MVNet | VoteNet | 64.0 (63.4) | 41.5 (41.0) | 62.0 (61.7) | 39.6 (39.2) |
| MVNet | CAGroup3D | 76.0 (75.7) | 62.4 (61.8) | 67.6 (67.2) | 51.7 (51.2) |

VoteNet을 사용한 행끼리 비교하면 MVNet은 SUN RGB-D의 두 임곗값과 ScanNet의 IoU 0.25에서 괄호 밖 보고값이 가장 높다. ScanNet의 IoU 0.5에서는 MVNet과 MM-3DScene이 41.5로 같다. CAGroup3D 행은 검출 디코더와 미세조정의 학습률 일정이 함께 달라지는 별도 설정이다.

## 형상 사전학습 데이터와 트랜스포머 규모 비교

형상 단위의 MVNet-B는 12층, 특징 차원 384, 어텐션 헤드 6개의 트랜스포머다. 3D 형상 분류는 실측 물체의 ScanObjectNN에서 평가했고, 세 분할 중 PB-T50-RS가 가장 어려운 설정으로 제시된다. 부위 분할은 ShapeNetPart에서 형상당 2,048점을 샘플링해 평가했다. `ins. mIoU`는 인스턴스 단위 평균, `cls. mIoU`는 클래스 단위 평균이다. 논문 표 3에서 MVNet-B, 무작위 초기화 트랜스포머, 선행 방법의 비교에는 같은 트랜스포머 백본 구조를 사용했다.

| 방법 | 사전학습 데이터 | OBJ-BG | OBJ-ONLY | PB-T50-RS | ins. mIoU | cls. mIoU |
|---|---|---:|---:|---:|---:|---:|
| Transformer, 무작위 초기화 | — | 79.9 | 80.6 | 77.2 | 85.1 | 83.4 |
| MaskSurfel | ShapeNet | 91.2 | 89.2 | 85.7 | 86.1 | 84.4 |
| ULIP | ShapeNet | 91.3 | 89.4 | 86.4 | — | — |
| MVNet-B | ShapeNet | 91.4 | 89.7 | 86.7 | 86.1 | 84.8 |
| MVNet-B | Objaverse | 91.5 | 90.1 | 87.8 | 86.2 | 84.8 |
| MVNet-L | Objaverse | 95.2 | 94.2 | 91.0 | 86.8 | 85.2 |

ShapeNet 조건에서 MVNet-B는 같은 백본을 사용한 선행 방법보다 분류 세 분할에서 높은 점수를 얻었고, 부위 분할의 인스턴스 mIoU에서는 MaskSurfel과 86.1로 같았다. 백본을 MVNet-B로 고정하고 사전학습 데이터를 Objaverse로 바꾸면 PB-T50-RS는 86.7에서 87.8로 올랐고 클래스 mIoU는 84.8로 같았다. Objaverse를 고정한 비교에서는 특징 차원을 768로, 헤드 수를 12로 함께 늘린 MVNet-L이 다섯 지표에서 모두 높은 점수를 얻었다.

## 두 손실의 기여와 뷰 겹침의 영향

논문 표 4는 ScanNet 검증 세트의 최고 mIoU를 보고한다. 표 4a에서 두 보조 과제는 각각 성능을 높였고, 결합했을 때 75.6으로 가장 높았다.

| 2D 지식 전이 | 다중 뷰 일관성 | ScanNet 검증 mIoU |
|---|---|---:|
| 미적용 | 미적용 | 72.2 |
| 적용 | 미적용 | 74.7 |
| 미적용 | 적용 | 73.6 |
| 적용 | 적용 | 75.6 |

두 번째 뷰 후보를 하나만 둔 실험(표 4c)에서 겹침 비율이 20%일 때의 mIoU는 74.7로, 다중 뷰 일관성 손실을 적용하지 않은 기준값과 같았다. 겹침을 40%, 60%, 80%로 설정했을 때는 각각 75.1, 75.3, 75.4였다. 저자들은 겹침이 작을 때 대응점이 희소해져 얻을 수 있는 기하 신호가 제한된다고 해석한다. 후보 수 실험(표 4d)에서 후보를 하나에서 다섯으로 늘리면 지식 전이만 적용한 점수는 74.5에서 74.7로, 일관성 손실만 적용한 점수는 72.9에서 73.6으로 올랐다. 저자들은 후보를 더 늘리면 첫 뷰와 겹침이 작은 프레임이 포함되는 사례를 관찰해 다섯 개까지만 실험했다.

입력 마스킹은 RGB 이미지를 규칙적인 비중첩 패치로 나눈 뒤, 남긴 패치에 대응하는 점을 입력으로 쓰는 사전학습 증강이다. 표 4b의 마스킹 비율 10%, 30%, 60%, 80% 중 30%에서 mIoU가 75.6으로 가장 높았고, 80%에서는 73.5였다. 저자들은 NYUv2 같은 추가 사전학습 데이터, 특징 인코딩 네트워크의 규모 확대, 실외 장면으로의 확장을 후속 과제로 제시했다.
