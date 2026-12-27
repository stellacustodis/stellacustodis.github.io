---
title: "SGFormer: Satellite-Ground Fusion for 3D Semantic Scene Completion"
seo_title: "SGFormer 논문 리뷰: 위성과 지상 영상을 합친 3D 의미 장면 완성"
date: 2026-11-25 16:36:13 +0900
permalink: /posts/sgformer-satellite-ground-fusion-for-3d-semantic/
categories:
  - AI
  - Paper Review
tags: [paper-review, semantic-scene-completion, satellite-imagery, cross-view-fusion, deformable-attention]
description: "SGFormer는 지상 복셀 특징으로 위성 조감도 특징을 읽을 위치를 조정하고, 두 시점의 단서를 복셀과 채널마다 다르게 결합한다. SemanticKITTI와 SSCBench-KITTI-360의 결과를 통해 도로·건물 복원의 개선과 위치 오차의 영향을 살펴본다."
related: [sdformer-vision-based-3d-semantic-scene-completi]
paper:
  authors: "Xiyue Guo, Jiarui Hu, Junjie Hu, Hujun Bao, Guofeng Zhang"
  venue: "CVPR 2025"
  presentation: "Poster"
  institutions: ["Zhejiang University", "The Chinese University of Hong Kong, Shenzhen"]
  code: "https://github.com/gxytcrc/SGFormer"
---

## 지상 시야 밖의 도로 배치를 위성 영상으로 보완한다

3D 의미 장면 완성(semantic scene completion, SSC)은 센서에서 가려진 영역까지 포함해 각 복셀(voxel)의 점유 여부와 의미 클래스를 예측한다. SGFormer는 지상 영상에서 3D 복셀 특징을 만들고, 위성 영상에서 도로와 건물의 배치를 담은 조감도(bird’s-eye view, BEV) 특징을 만든다. 지상 특징으로 위성 영상에서 정보를 읽을 위치를 조정한 뒤, 복셀과 채널마다 두 분기의 기여도를 계산한다.

같은 지상 영상 영역에 여러 3D 복셀이 겹쳐 투영되면, 그 영상 특징을 어느 깊이의 복셀에 배정할지 모호해진다. MonoScene은 영상 특징을 시선 방향으로 3D에 투영하고, OccFormer는 깊이 분포를 이용해 투영한다. VoxFormer는 추정 깊이로 희소한 복셀 후보를 구성해 영상 특징을 읽을 위치를 좁힌다. 깊이 추정은 지상 영상에 보이는 표면의 위치를 좁혀 준다. 가림 너머로 이어지는 도로를 복원하려면 시야 밖의 배치도 추론해야 한다.

위성·지상 영상을 맞추는 선행 연구는 주로 차량 위치 추정에 이 조합을 썼다. SGFormer는 위성 영상에 드러난 수평 배치를 3D 장면 완성에 이용한다. 위치 추정 오차가 있으면 위성 영상 패치와 지상 격자의 대응이 어긋나며, 위에서 내려다보는 영상에도 가림이 생긴다. 위성 영상은 지상 영상과 촬영 시점이 다를 수 있고, 표지판처럼 작은 물체나 일시적으로 주차한 차량을 파악하기 어렵다.

## 깊이 후보에서 3D 복셀 특징을 전파한다

지상 분기는 EfficientNet-B7, 위성 분기는 ResNet-50으로 영상 특징을 추출한다. 두 백본 뒤에는 특징 피라미드 네트워크(feature pyramid network, FPN)를 둔다. 지상 영상 특징 $F_g^{2D}$와 위성 영상 특징 $F_s^{2D}$의 크기는 각각 $H'_g\times W'_g\times D$, $H'_s\times W'_s\times D$다. $H'$와 $W'$는 각 영상 특징의 공간 해상도를 이루는 두 축의 크기이고 $D$는 특징 채널 수다. 복셀 격자의 수평 크기는 $H\times W$, 높이 축의 크기는 $Z$로 둔다.

![지상 영상의 깊이 기반 복셀 후보와 위성 영상의 BEV 쿼리가 융합 모듈로 이어지는 구조](/assets/img/posts/sgformer-satellite-ground-fusion-for-3d-semantic/figure2.jpg){: w="800" }
_그림 2. 지상 분기에서 만든 복셀 특징은 위성 BEV 쿼리를 갱신할 때 먼저 쓰이고, 이후 위성 특징과 함께 최종 융합에 들어간다._

두 분기는 변형 가능 어텐션(deformable attention, DA)으로 좌표가 다른 특징 맵에서 정보를 읽는다. 쿼리 $q$가 읽을 대상 특징을 $v$, 대상 특징 공간의 참조점을 $p$라고 두면, 변형 가능 어텐션은 $K$개의 샘플링 항을 합산한다.

$$
\mathrm{DA}(q,p,v)=\sum_{k=1}^{K}A_k Wv(p+\Delta p).
\tag{1}
$$

$v(p+\Delta p)$는 참조점에 학습 가능한 오프셋 $\Delta p$를 더한 위치에서 읽은 특징이다. $W$는 특징을 변환하는 투영 가중치이며, $A_k$는 합에 들어가는 각 항의 기여를 조절한다.

지상 분기는 사전 학습된 MobileStereoNet으로 깊이를 추정하고, 깊이 점을 복셀 격자에 투영한다. 한 복셀에 들어간 점의 수가 임계값을 초과하면 1, 그 외에는 0으로 표시한다. VoxFormer는 이진 점유를 별도 단계에서 정제한다. SGFormer는 복셀화한 깊이로 얻은 이진 마스크를 영상 특징 조회의 후보로 바로 사용한다.

모델은 전체 격자에 학습 가능한 복셀 쿼리 $Q_v\in\mathbb R^{H\times W\times Z\times D}$를 두고, 후보 위치의 쿼리 $Q_p$에 교차 어텐션(cross-attention)을 적용한다. $\mathcal P(p,g)$는 복셀의 참조점 $p$를 지상 영상의 특징 좌표로 투영한다.

$$
Q_p=\mathrm{DA}\bigl(Q_p,\mathcal P(p,g),F_g^{2D}\bigr).
\tag{2}
$$

교차 어텐션을 여러 층 적용한 뒤, 갱신된 $Q_p$를 해당 복셀 위치에 넣고 나머지 위치는 $Q_v$의 쿼리로 채워 $F_g^{3D}$를 구성한다. 이어서 3D 격자 내 참조점 $p_v$를 기준으로 자기 어텐션(self-attention)을 적용해 후보에서 읽은 정보를 전체 격자로 전파한다. 식 (2)와 식 (3)의 좌변은 각 어텐션 연산으로 갱신된 값이다.

$$
F_g^{3D}=\mathrm{DA}\bigl(F_g^{3D},p_v,F_g^{3D}\bigr).
\tag{3}
$$

## 지상 BEV로 위성 특징을 읽는 위치를 조정한다

위성 분기는 학습 가능한 BEV 쿼리 $Q_{\mathrm{bev}}\in\mathbb R^{H\times W\times D}$를 초기화한다. 지상 분기의 $F_g^{3D}$를 높이 축으로 최대 풀링(max pooling)해 $F_g^{\mathrm{BEV}}$를 만든 뒤, 현재 쿼리와 결합해 $v_{\mathrm{hybrid}}$를 구성한다. BEV 참조점을 $p_{\mathrm{bev}}$로 두면, 먼저 자기 어텐션으로 쿼리에 지상 관측을 반영한다.

$$
Q_{\mathrm{bev}}=\mathrm{DA}\bigl(Q_{\mathrm{bev}},p_{\mathrm{bev}},v_{\mathrm{hybrid}}\bigr).
\tag{4}
$$

이렇게 갱신한 쿼리를 위성 특징을 읽는 교차 어텐션에 넣는다. $\mathcal P(p,s)$는 BEV 격자의 참조점 $p$를 위성 영상 좌표로 투영한다.

$$
Q_{\mathrm{bev}}=\mathrm{DA}\bigl(Q_{\mathrm{bev}},\mathcal P(p,s),F_s^{2D}\bigr).
\tag{5}
$$

식 (4)에서 지상 정보를 받은 쿼리가 식 (5)의 오프셋 예측에 쓰이므로, 위성 특징을 샘플링할 위치가 지상 관측의 영향을 받는다. 이 두 연산을 여러 번 적용해 $F_s^{\mathrm{BEV}}$를 얻는다. 융합 직전에는 지상 복셀 특징을 3D U-Net으로, 위성 BEV 특징을 2D U-Net으로 처리해 각 격자의 이웃 정보를 반영한다.

## 수평 위치와 채널 가중치를 복셀마다 합친다

위성 BEV는 도로와 건물의 수평 배치를 넓게 담는다. 지상 복셀 특징은 카메라에 보이는 범위에서 높이별 점유와 소형·동적 물체의 단서를 보완한다. 융합 모듈은 두 분기가 제공하는 단서가 위치와 채널에 따라 달라지는 점을 반영해 결합 가중치를 계산한다.

채널 경로에서는 강화된 위성 특징 $F_s^{\prime\mathrm{BEV}}$를 3D로 올려 $F_s^{\prime 3D}$를 만들고, 강화된 지상 특징 $F_g^{\prime 3D}$와 이어 붙인다. 이 결합 특징 $F_c^{\prime 3D}$를 채널 어텐션 $\mathrm C$에 넣으면 채널마다 하나의 가중치를 담은 $W_c\in\mathbb R^{D\times1\times1\times1}$을 얻는다. 공간 경로에서는 지상 복셀 특징을 높이 축으로 압축해 위성 BEV 특징과 이어 붙인다. 이 결합 특징 $F_c^{\prime\mathrm{BEV}}$를 공간 어텐션 $\mathrm S$에 넣으면 수평 위치마다 하나의 가중치를 담은 $W_s\in\mathbb R^{1\times H\times W}$를 얻는다.

두 가중치와 결합 복셀 특징에서 계산한 다층 퍼셉트론(multilayer perceptron, MLP)의 출력을 더하면 $W_a\in\mathbb R^{D\times H\times W\times Z}$가 된다.

$$
W_a=\mathrm{MLP}(F_c^{\prime 3D})
\oplus\mathrm C(F_c^{\prime 3D})
\oplus\mathrm S(F_c^{\prime\mathrm{BEV}}).
\tag{6}
$$

식 (6)의 덧셈에서 $W_c$의 채널별 값은 해당 채널의 모든 복셀 위치에 공유된다. $W_s$의 수평 위치별 값은 같은 $(h,w)$의 모든 채널과 높이에 공유된다. 이렇게 얻은 $W_a$를 지상 특징에, 보완 계수 $1-W_a$를 위성 특징에 원소별로 곱해 융합 특징 $F_f^{3D}$를 구한다.

$$
F_f^{3D}=W_a\cdot F_g^{\prime 3D}+(1-W_a)\cdot F_s^{\prime 3D}.
\tag{7}
$$

공간 어텐션을 포함한 확률망은 이렇게 합친 특징에서 복셀별 점유 확률을 근사한다. 융합 모듈은 그 출력을 결합 특징에 복셀별로 곱해 빈 복셀의 영향을 줄인다.

![3D 채널 경로와 BEV 공간 경로가 융합 가중치를 만들고 확률망이 복셀 점유를 추정하는 구조](/assets/img/posts/sgformer-satellite-ground-fusion-for-3d-semantic/figure3.png){: w="700" }
_그림 3. 위성·지상 특징을 결합하는 가중치 모듈과, 결합한 특징에서 복셀별 점유를 추정하는 확률망._

## 엔트로피가 높은 복셀에서 지상 영상을 다시 읽는다

융합 특징에서 $L_{\mathrm{coarse}}\in\mathbb R^{N\times H\times W\times Z}$ 형태의 중간 클래스 예측을 만든다. $N$은 클래스 수이며, 각 복셀에서 클래스 예측의 엔트로피를 계산한다. 엔트로피가 가장 높은 $k$개 복셀에서 변형 가능 교차 어텐션으로 지상 영상 특징 $F_g^{2D}$를 다시 읽는다. 정제된 특징은 업샘플링과 의미 분할 헤드를 거쳐 전체 출력 격자의 복셀별 예측으로 이어진다.

학습은 최종 예측에 쓰는 가중 교차 엔트로피 $\mathcal L_{\mathrm{ce}}$와 기하·의미 장면 클래스 친화도 손실(scene class affinity loss) $\mathcal L_{\mathrm{scal}}^{\mathrm{geo}}$, $\mathcal L_{\mathrm{scal}}^{\mathrm{sem}}$에 두 보조 손실을 더한다.

$$
\mathcal L=
\mathcal L_{\mathrm{scal}}^{\mathrm{geo}}
+\mathcal L_{\mathrm{scal}}^{\mathrm{sem}}
+\mathcal L_{\mathrm{ce}}
+\lambda_{\mathrm{bev}}\mathcal L_{\mathrm{bev}}
+\lambda_{\mathrm{co}}\mathcal L_{\mathrm{co}}.
\tag{8}
$$

$\mathcal L_{\mathrm{bev}}$는 위성 분기의 $L_{\mathrm{BEV}}\in\mathbb R^{N\times H\times W}$를 높이 축으로 압축한 정답과 비교하는 교차 엔트로피다. $\mathcal L_{\mathrm{co}}$는 $L_{\mathrm{coarse}}$를 다운샘플링한 3D 정답과 비교하는 교차 엔트로피다. 두 보조 항의 가중치는 각각 $\lambda_{\mathrm{bev}}$와 $\lambda_{\mathrm{co}}$이며, $\lambda_{\mathrm{co}}$는 $0.25$다.

## SemanticKITTI와 SSCBench-KITTI-360의 점유·의미 성능

두 벤치마크는 라벨을 붙인 포인트 클라우드를 복셀화해 정답으로 쓴다. 출력 범위는 $51.2\,\mathrm{m}\times51.2\,\mathrm{m}\times6.4\,\mathrm{m}$, 정답 격자는 $256\times256\times32$이며 한 복셀의 변 길이는 $0.2\,\mathrm{m}$다. 위성 영상은 두 데이터셋 모두 $512\times512$ 픽셀이고 공간 해상도는 픽셀당 $0.2\,\mathrm{m}$다.

| 평가 데이터 | 지상 영상 크기 | 학습·평가 조건 |
| --- | --- | --- |
| SemanticKITTI | $1226\times370$ 픽셀 | GPS 정보가 없는 03번 시퀀스를 제외한 10개 시퀀스로 학습하고 검증 세트에서 평가 |
| SSCBench-KITTI-360 | $1480\times376$ 픽셀 | 제공된 정답 포즈를 기준으로 Google Maps에서 위성 영상을 수집하고 7개 시퀀스로 학습한 뒤 테스트 세트에서 평가 |

저자들은 NVIDIA 3090 GPU 3대에서 배치 크기 3으로 25에폭을 학습했다. 특징 차원은 128이며, AdamW의 초기 학습률은 $4\times10^{-4}$, 가중치 감쇠는 $0.01$이다. 학습률은 코사인 스케줄로 줄였고, 배치당 GPU 메모리 사용량은 약 20 GB로 보고했다.

점유 IoU(intersection over union)는 점유 여부를 평가하고, 의미 mIoU(mean IoU)는 클래스별 IoU를 평균한다. 저자들은 깊이 품질을 맞춰 비교하기 위해 SGFormer에 사용한 추정 깊이로 VoxFormer와 Symphonies를 다시 평가했다. 나머지 비교 결과는 선행 연구에서 가져왔다.

| 평가 데이터 | 지표 | SGFormer | 카메라 기반 비교군 최고 | LiDAR 기반 비교군 최고 |
| --- | --- | ---: | ---: | ---: |
| SemanticKITTI 검증 | 점유 IoU | 45.01% | 44.05% (VoxFormer) | 38.98% (JS3C-Net) |
| SemanticKITTI 검증 | 의미 mIoU | 16.68% | 14.89% (Symphonies) | 10.31% (JS3C-Net) |
| SSCBench-KITTI-360 테스트 | 의미 mIoU | 18.30% | 17.82% (Symphonies) | 16.95% (SSCNet) |

SSCBench-KITTI-360 테스트에서 SGFormer의 점유 IoU는 카메라 기반 비교군 가운데 가장 높았던 Symphonies의 43.41%를 웃돌았고, LiDAR 기반 SSCNet의 53.58%보다 낮았다. SGFormer의 도로와 건물 IoU는 각각 61.04%와 43.05%로, Symphonies의 57.30%와 39.20%를 앞섰다. 같은 테스트의 자전거 IoU는 SGFormer가 0.91%, Symphonies가 4.21%였다. 배치 구조물에서도 클래스별 차이가 있었다. SemanticKITTI 검증 세트의 주차 영역 IoU는 SGFormer가 19.32%, SurroundOcc가 21.42%였다.

SemanticKITTI 정성 비교에서 저자들은 SGFormer가 복잡한 교차로의 도로 배치를 더 완전하게 복원한 사례를 제시한다. 세부 복원 결과를 비교하며 VoxFormer에서는 방사형 아티팩트가, Symphonies에서는 가림으로 복잡해진 영역이 관찰됐다고 설명한다. SGFormer의 결과에서는 의미 클래스 사이의 경계가 더 뚜렷했다고 보고한다.

![SemanticKITTI의 지상·위성 영상 쌍, VoxFormer·Symphonies·SGFormer의 복원 결과, 정답 GT 열](/assets/img/posts/sgformer-satellite-ground-fusion-for-3d-semantic/figure4.jpg){: w="800" }
_그림 4. 왼쪽 두 열은 지상·위성 영상 쌍이며, 노란 화살표는 차량의 진행 방향이다. 오른쪽에는 세 모델의 복원 결과와 정답(GT)이 나란히 놓인다._

## 위성 분기만 추가하면 점유 IoU가 내려간다

SemanticKITTI 구성요소 제거 실험(ablation)에서 `Global`은 도로·건물 같은 배치 구조물의 mIoU, `Detail`은 나머지 클래스에 대한 mIoU다. `Detail`에는 소형·동적 물체 클래스가 포함된다.

| 구성 | 점유 IoU (%) | 의미 mIoU (%) | Global (%) | Detail (%) | 파라미터 (백만 개) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 지상 분기 | 44.53 | 14.80 | 26.13 | 8.21 | 93.49 |
| 지상 + 위성 | 44.00 | 15.01 | 26.54 | 8.26 | 126.43 |
| 지상 + 위성 + 위성 보정 | 43.90 | 15.59 | 28.43 | 8.10 | 126.53 |
| 지상 + 위성 + 적응형 융합 | 44.74 | 15.81 | 27.50 | 9.01 | 126.89 |
| 지상 + 위성 + 위성 보정 + 적응형 융합 | 45.01 | 16.68 | 29.31 | 9.29 | 126.99 |

위성 분기를 추가하면 지상 단독 구성보다 Global은 소폭 오르고 점유 IoU는 낮아졌다. 두 분기를 갖춘 구성에 위성 보정만 더하면 Global이 더 오르고 Detail은 내려갔다. 적응형 융합만 더했을 때는 점유 IoU와 Detail이 함께 올랐다. 두 모듈을 함께 쓴 구성이 표의 네 성능 지표에서 모두 가장 높았다. 전체 구성에서 늘어난 파라미터 3,350만 개 중 위성 분기를 추가할 때의 증가분은 3,294만 개였다.

## ±5 m 위치 오차에서 위성 보정은 배치 mIoU 하락을 줄였다

SemanticKITTI 위치 오차 실험에서 저자들은 위도와 경도 두 방향에 각각 $\pm5\,\mathrm{m}$의 무작위 오차를 넣고 위성 보정 유무에 따라 성능을 비교했다.

| 위성 보정 | 위치 오차 | 점유 IoU (%) | 의미 mIoU (%) | Global (%) | Detail (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 미사용 | 없음 | 44.74 | 15.81 | 27.50 | 9.01 |
| 미사용 | ±5 m | 44.83 | 15.10 | 26.08 | 8.70 |
| 사용 | 없음 | 45.01 | 16.68 | 29.31 | 9.29 |
| 사용 | ±5 m | 45.24 | 15.96 | 28.75 | 8.53 |

각 구성을 자체 무오차 조건과 비교하면, 오차 주입 후 두 구성 모두 점유 IoU는 소폭 오르고 의미 mIoU는 약 0.7%p 하락했다. Global의 하락 폭은 보정을 사용했을 때 1.42%p에서 0.56%p로 줄었다. Detail의 하락 폭은 0.31%p에서 0.76%p로 커졌다.

같은 ±5 m 오차 조건에서 보정을 사용한 구성은 점유 IoU, 의미 mIoU, Global이 더 높았고 Detail은 더 낮았다. 보정을 사용하지 않은 구성의 Global은 26.08%로, 앞선 지상 단독 구성의 26.13%를 밑돌았다.
