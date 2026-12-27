---
title: "Disentangling Instance and Scene Contexts for 3D Semantic Scene Completion"
seo_title: "DISC 논문 리뷰: 개체와 장면을 나눈 3D 의미 장면 완성"
date: 2026-11-24 03:19:49 +0900
permalink: /posts/disentangling-instance-and-scene-contexts-for-3d/
categories:
  - AI
  - Paper Review
tags: [paper-review, semantic-scene-completion, bev, 3d-perception, attention]
description: "DISC는 조감도에서 개체 후보점과 장면 패치를 별도 쿼리로 처리하고, 그룹별 높이 가중치로 3차원 장면을 복원한다. 두 스트림의 설계와 벤치마크 결과를 살펴본다."
related: [sgformer-satellite-ground-fusion-for-3d-semantic, vlscene-vision-language-guidance-distillation-fo, soap-vision-centric-3d-semantic-scene-completion, vishall3d-monocular-semantic-scene-completion-fr, sdformer-vision-based-3d-semantic-scene-completi]
paper:
  authors: "Enyu Liu, En Yu, Sijia Chen, Wenbing Tao"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["Huazhong University of Science and Technology"]
  code: "https://github.com/Enyu-Liu/DISC"
---

## 같은 조감도 셀에 겹치는 보행자와 도로

3차원 의미 장면 완성(semantic scene completion, SSC)은 제한된 관측으로 각 복셀의 점유 여부와 의미 범주를 예측한다. 가려진 자전거를 복원하려면 영상에 남은 작은 단서를 모아야 하고, 시야 밖으로 이어지는 도로를 복원하려면 멀리 떨어진 영역의 관계를 파악해야 한다. DISC는 카메라 영상에서 두 종류의 단서를 얻기 위해 조감도(bird’s-eye view, BEV) 위에서 개체와 장면을 별도 쿼리로 처리한다.

VoxFormer는 희소한 복셀 쿼리에서 시작해 조밀한 장면 표현을 만든다. DISC의 저자들은 복셀을 공통 상호작용 단위로 삼는 방식에서 범주 그룹에 따라 다른 오류를 관찰했다. 개체 범주에서는 가림과 투영 오차 때문에 물체가 누락되거나 범주가 혼동된다. 장면 범주에서는 넓은 영역의 관계를 놓쳐 지형 한가운데 도로가 나타나는 등 배치가 어긋날 수 있다. 논문은 자동차·자전거·교통 표지판을 개체 범주의 예로, 도로·보도·건물을 장면 범주의 예로 든다.

BEV에서는 쿼리의 참조점을 수평 격자에 둘 수 있다. 같은 셀에 보행자와 도로가 투영되면 서로 다른 높이의 특성이 겹친다. DISC는 쿼리 생성과 디코딩에서 두 범주 그룹의 표현을 나누고, 최종 복원에서 그룹별 높이 분포를 예측한다. 개체 스트림은 디코딩 중에 장면 특성을 참조하므로 보도처럼 개체의 범주를 판단하는 데 도움이 되는 주변 문맥도 이용할 수 있다.

![영상 특성에서 개체 및 장면 쿼리를 만들고 두 스트림을 3차원에서 융합하는 DISC 구조](/assets/img/posts/disentangling-instance-and-scene-contexts-for-3d/figure3.jpg){: w="800" }
_그림 3. 쿼리 생성에서 디코딩과 3차원 예측까지 이어지는 두 스트림의 구조._

## 표면 복셀을 보정하고 개체 후보점과 장면 패치를 고른다

2D 백본이 다중 스케일 이미지 특성 $F^{2D}$를 추출한다. 사전학습된 MobileStereoNet의 깊이 추정값은 깊이 예측의 감독 신호로 쓰이며, 픽셀 좌표에서 3차원 위치를 구하는 데도 사용된다. 판별적 쿼리 생성기(Discriminative Query Generator, DQG)는 깊이를 이용해 보정한 BEV 특성으로 두 종류의 쿼리를 초기화한다.

거친-정밀 BEV 생성(Coarse-to-fine BEV Generation)은 Lift-Splat-Shoot의 리프팅으로 복셀 특성 $V_{\mathrm{coarse}}\in\mathbb{R}^{C\times X\times Y\times Z}$를 만든다. $X,Y$는 수평 격자 크기, $Z$는 높이 격자 크기이며, 차원 표기에서 $C$는 채널 수다. 깊이로 찾은 표면 복셀에 $F^{2D}$의 정보를 융합해 같은 크기의 $V_{\mathrm{fine}}$을 얻는다. 이어 $Z$축으로 최대 풀링해 BEV 특성 맵 $C\in\mathbb{R}^{C\times X\times Y}$를 만든다. 투영 오차를 줄이기 위한 표면 보정은 높이축을 풀링하기 전에 이루어진다.

개체 쿼리는 영상 분할로 찾은 후보 픽셀에서 시작한다. 후보를 BEV에 투영하고 $k\times k$ 격자 블록 $B^i_{k\times k}$마다 확률이 가장 높은 격자를 하나씩 남긴다. 식 (1)의 $\mathrm{Max}$는 블록의 대표 후보 격자를 반환한다. $s$개 블록의 대표 후보 중 확률이 높은 격자를 고르고, 각 격자 $g_n$의 중심 $\mathrm{CT}(g_n)$을 참조점으로 삼는다.

$$
X_{\mathrm{ins}} = \left\{\mathrm{CT}(g_n) \;\middle|\; g_n \in \mathrm{Top}\text{-}N\left(\left\{\mathrm{Max}(B^i_{k\times k})\right\}_{i=1}^{s}\right)\right\}.
$$

블록마다 후보를 하나만 남기므로 같은 블록의 여러 격자가 전체 상위 후보를 차지하는 일을 막을 수 있다. 선택한 $N_{\mathrm{ins}}$개 위치의 BEV 특성을 읽어 $Q_{\mathrm{ins}}=C[X_{\mathrm{ins}}]$로 초기화한다.

장면 쿼리는 BEV를 같은 크기의 패치로 나누고 각 패치의 중심을 참조점으로 쓴다. 패치 안의 특성을 합성곱으로 처리해 공간 크기가 $1\times1$인 초기 특성을 얻는다. 논문은 이 변환을 식 (2)에서 $Q_{\mathrm{scn}}=\mathrm{UpSample}(C)$로 표기한다. 두 쿼리 텐서의 크기는 각각 $N_{\mathrm{ins}}\times C$와 $N_{\mathrm{scn}}\times C$이며, 첫 축은 개체 후보점이나 장면 패치를 나타낸다. 두 쿼리 모두 BEV 위치 임베딩을 포함한다.

## 개체의 높이별 영상 샘플링과 장면 패치의 전역 어텐션

이중 어텐션 클래스 디코더(Dual-Attention Class Decoder, DACD)는 적응형 개체 층(Adaptive Instance Layer, AIL)과 전역 장면 층(Global Scene Layer, GSL)으로 구성된다. AIL의 선형층은 개체 쿼리 $q_{\mathrm{ins}}$마다 이산 높이 후보의 확률을 예측한다. 확률이 높은 $N$개의 높이 $h_j$를 골라 같은 BEV 참조점 $x_{\mathrm{ins}}$와 결합하면 높이별 3차원 참조점이 생긴다. 식 (3)의 $\mathcal{T}^{WI}$는 이 참조점을 월드 좌표계에서 영상 공간으로 투영한다. 변형 교차 어텐션(deformable cross-attention)이 투영점 주변의 영상 특성을 읽고, 각 높이의 응답에 샘플링 가중치 $w_j$를 곱해 더한 값으로 개체 쿼리를 갱신한다. 식 (1)의 상위 선택은 개체 쿼리를 둘 수평 위치를 정하고, AIL의 상위 선택은 각 위치에서 조사할 높이를 정한다.

영상으로 갱신한 개체 쿼리는 이어서 GSL이 만든 장면 특성 맵 $C_{\mathrm{scn}}$을 읽는다. 식 (4)의 $\mathrm{DA}$는 변형 어텐션이며, 이 단계에서는 BEV 참조점 $x_{\mathrm{ins}}$가 샘플링 기준이 된다.

$$
q_{\mathrm{ins}} = \mathrm{DA}(q_{\mathrm{ins}},C_{\mathrm{scn}},x_{\mathrm{ins}}).
$$

이후 식 (5)의 자기 어텐션(self-attention)이 개체 쿼리 사이의 관계를 반영한다. U-Net 계열 네트워크는 갱신한 개체 특성을 BEV 전체로 전파해 $C_{\mathrm{ins}}$를 만든다.

GSL은 가장 작은 스케일의 이미지 특성에서 장면 쿼리와 같은 방식으로 영상 쿼리 $Q_{\mathrm{img}}$를 만든다. 무작위 마스크로 영상 쿼리 일부를 제거해 가림으로 인한 관측 손실을 모사한다. 식 (6)의 교차 어텐션(cross-attention)은 마스크를 적용한 영상 쿼리를 키와 값으로 사용해 장면 쿼리에 전역 의미 정보를 모은다. 이어 식 (7)의 자기 어텐션이 멀리 떨어진 장면 패치를 연결해 관측된 영역의 정보를 시야 밖 영역으로 전달할 수 있게 한다. 갱신된 쿼리를 참조점 위치에 맞춰 배치하고 업샘플링하면 $C_{\mathrm{scn}}$이 된다.

## 그룹별 높이 가중치로 3차원 복셀 특성을 복원한다

합성곱 네트워크는 개체와 장면의 높이 분포 $H_{\mathrm{ins}},H_{\mathrm{scn}}\in[0,1]^{X\times Y\times Z}$를 각각 예측한다. 식 (8)의 $\otimes$는 브로드캐스트 원소별 곱을 뜻한다. 이를 채널 $c$와 복셀 좌표 $(x,y,z)$에 대해 풀어 쓰면 다음과 같다.

$$
V_{c,x,y,z} = (C_{\mathrm{ins}})_{c,x,y}(H_{\mathrm{ins}})_{x,y,z} + (C_{\mathrm{scn}})_{c,x,y}(H_{\mathrm{scn}})_{x,y,z}.
$$

각 스트림에서 한 복셀의 높이 가중치는 모든 특성 채널에 공통으로 적용된다. 개체와 장면에 별도 가중치가 있으므로 같은 수평 셀의 보행자와 도로가 서로 다른 높이의 복셀에 기여할 수 있다. 융합한 볼륨은 동적 융합을 포함한 지역·전역 집계기를 거쳐 예측 헤드에 들어간다. 전역 집계기에는 좌측과 정면 뷰를 사용한다.

학습에서는 최종 복셀 예측과 중간 BEV 표현에 각각 손실을 적용한다. 식 (9)의 $L_{\mathrm{scal}}^{\mathrm{geo}}$와 $L_{\mathrm{scal}}^{\mathrm{sem}}$은 MonoScene의 장면·클래스 친화도 손실(Scene-Class Affinity Loss)을 기하와 의미 예측에 적용한 항이다. 두 항은 정밀도, 재현율, 특이도를 함께 최적화한다. $L_{\mathrm{ce}}$는 클래스 빈도로 가중한 교차 엔트로피다.

$$
L_{\mathrm{ssc}} = L_{\mathrm{scal}}^{\mathrm{geo}} + L_{\mathrm{scal}}^{\mathrm{sem}} + L_{\mathrm{ce}}.
$$

식 (10)의 $L_{\mathrm{seg}}$는 교차 엔트로피와 Dice 손실을 결합한 BEV 분할 손실이며, $L_{\mathrm{height}}$는 높이 예측에 적용하는 초점 손실(focal loss)이다. 이 보조 손실을 두 스트림의 각 디코더 층에 적용한다. 마지막 층에는 전체 가중치를, 앞선 층에는 절반을 적용한다.

$$
L_{\mathrm{aug}} = L_{\mathrm{seg}} + \lambda_h L_{\mathrm{height}}.
$$

식 (11)은 복셀 손실과 BEV 보조 손실에 깊이 예측을 직접 지도하는 $L_d$를 더한다. 논문의 가중치는 $\lambda_1=\lambda_2=1$, $\lambda_h=5$, $\lambda_d=0.01$이다.

$$
L_{\mathrm{total}} = \lambda_1 L_{\mathrm{ssc}} + \lambda_2 L_{\mathrm{aug}} + \lambda_d L_d.
$$

## SemanticKITTI와 SSCBench-KITTI-360의 평가 결과

논문은 ResNet-50 백본과 이미지 인코더를 사전학습된 MaskDINO 가중치로 초기화한다. AdamW로 20에포크를 학습하며, 초기 학습률은 $2\times10^{-4}$, 가중치 감쇠는 $10^{-4}$다. 12번째 에포크에서 학습률을 기존 값의 0.1배로 낮춘다.

점유 IoU는 예측에서 점유된 복셀과 정답에서 점유된 복셀의 교집합을 합집합으로 나눈 값이다. mIoU는 의미 범주별 IoU의 평균이며, InsM과 ScnM은 각각 개체 범주와 장면 범주에 한정한 평균 IoU다.

*표 1. SemanticKITTI 비공개 테스트의 주요 비교.*

| 방법 | 입력 | InsM (%) | ScnM (%) | mIoU (%) |
|---|---|---:|---:|---:|
| CGFormer | 단일 프레임 | 6.15 | 28.24 | 16.63 |
| MonoOcc-L | 단일 프레임 | 6.95 | 25.29 | 15.63 |
| HTCL | 다중 프레임 | 6.48 | **28.86** | 17.09 |
| DISC | 단일 프레임 | **7.25** | 28.56 | **17.35** |

DISC는 단일 프레임으로 다중 프레임 방식인 HTCL의 mIoU와 InsM을 앞섰으며, ScnM은 0.30%포인트 낮았다. InsM의 상대 증가율은 CGFormer 대비 17.9%, HTCL 대비 11.9%다. 원문 표에서 기존 단일 프레임 방법 중 InsM이 가장 높은 MonoOcc-L을 기준으로 하면 약 4.3%다.

*표 2. SSCBench-KITTI-360 테스트의 주요 비교.*

| 방법 | 입력 방식 | IoU (%) | InsM (%) | mIoU (%) |
|---|---|---:|---:|---:|
| SSCNet | LiDAR | **53.58** | 4.96 | 16.95 |
| Symphonies | 카메라 | 44.12 | 13.11 | 18.58 |
| CGFormer | 카메라 | 48.07 | 12.08 | 20.05 |
| DISC | 카메라 | 47.35 | **13.47** | **20.55** |

SSCBench-KITTI-360에서 DISC의 mIoU와 InsM은 논문이 비교한 카메라·LiDAR 방법 중 가장 높았다. 점유 IoU에서는 카메라 방식인 CGFormer와 LiDAR 방식인 SSCNet이 DISC보다 높았다.

## 개체 스트림의 InsM과 두 스트림을 결합한 mIoU

구조 제거 실험의 기준 모델은 2D 백본, 거친-정밀 BEV 생성, BEV 인코더, 3D 지역·전역 인코더로 구성된다.

*표 3. 기준 모델에 추가한 스트림별 성능.*

| 구성 | IoU (%) | InsM (%) | ScnM (%) | mIoU (%) |
|---|---:|---:|---:|---:|
| 기준 모델 | 20.05 | 6.06 | 19.14 | 12.69 |
| 개체 스트림만 추가 | 45.12 | **9.79** | 24.73 | 16.86 |
| 장면 스트림만 추가 | 45.85 | 8.55 | 25.80 | 16.73 |
| DISC | **45.93** | 8.75 | **26.27** | **17.05** |

두 스트림을 결합한 구성은 점유 IoU, mIoU, ScnM에서 가장 높았다. 개체 스트림만 추가한 구성의 InsM은 9.79였고 두 스트림을 결합한 구성에서는 8.75였다.

*표 4. 쿼리 생성 방식에 따른 성능.*

| 구성 | InsM (%) | ScnM (%) | mIoU (%) |
|---|---:|---:|---:|
| 거친-정밀 BEV 생성 제외 | 8.56 | 25.74 | 16.70 |
| 영상 기반 후보 탐색 제외 | 8.44 | 25.75 | 16.64 |
| 격자 블록 선택을 고정 임계값으로 대체 | 8.67 | 26.00 | 16.88 |
| DISC의 개체 쿼리 생성 | **8.75** | **26.27** | **17.05** |

세 변형 중 영상 기반 후보 탐색을 제외했을 때 InsM과 mIoU가 가장 크게 내려갔다. 장면 쿼리의 패치 크기는 논문이 비교한 설정 중 4에서 mIoU와 ScnM이 가장 높았다.

*표 5. 적응형 개체 층에서 사용한 어텐션 조합.*

| 개체 자기 어텐션 | 개체–영상 교차 어텐션 | 개체–장면 교차 어텐션 | InsM (%) | mIoU (%) |
|:---:|:---:|:---:|---:|---:|
| × | × | × | 8.55 | 16.73 |
| ✓ | × | × | 8.62 | 16.69 |
| ✓ | ✓ | × | 8.73 | 16.98 |
| ✓ | × | ✓ | 8.69 | 16.86 |
| ✓ | ✓ | ✓ | **8.75** | **17.05** |

개체 자기 어텐션을 유지하고 교차 어텐션을 하나씩 추가했을 때, 영상 특성을 참조한 구성에서 장면 특성을 참조한 구성보다 InsM과 mIoU가 높았다. 자기 어텐션만 사용하면 세 모듈을 모두 제거한 구성보다 InsM은 오르고 mIoU는 내려갔다.

*표 6. 전역 장면 층에서 사용한 어텐션 조합.*

| 장면 자기 어텐션 | 장면–영상 교차 어텐션 | ScnM (%) | mIoU (%) |
|:---:|:---:|---:|---:|
| × | × | 24.73 | 16.86 |
| ✓ | × | 25.99 | 17.01 |
| × | ✓ | 25.96 | 16.85 |
| ✓ | ✓ | **26.27** | **17.05** |

장면 층에서 두 어텐션 모듈을 각각 추가했을 때 ScnM은 비슷하게 개선됐다. 자기 어텐션만 추가한 구성에서는 mIoU도 올랐고, 두 모듈을 함께 사용한 구성에서 두 지표가 모두 가장 높았다.

논문의 그림 5는 SemanticKITTI 검증 세트에서 Symphonies, CGFormer, DISC의 예측을 비교한다. 저자들은 DISC가 도로와 지형이 교차하는 오류를 줄이고, 도로의 연속성과 개체의 세부 형태를 더 잘 복원한 사례를 제시한다.
