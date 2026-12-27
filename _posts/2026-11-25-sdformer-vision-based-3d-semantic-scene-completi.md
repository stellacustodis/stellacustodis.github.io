---
title: "SDFormer: Vision-based 3D Semantic Scene Completion via SAM-assisted Dual-channel Voxel Transformer"
seo_title: "SDFormer 논문 리뷰: SAM을 활용한 비전 기반 3D 의미 장면 완성"
date: 2026-11-25 16:16:46 +0900
permalink: /posts/sdformer-vision-based-3d-semantic-scene-completi/
categories:
  - AI
  - Paper Review
tags: [paper-review, semantic-scene-completion, stereo-matching, segment-anything, voxel-transformer]
description: "SDFormer는 스테레오 깊이와 SAM 형상 단서로 기하 복셀과 의미 복셀을 구성한 뒤 교차 어텐션으로 융합한다. SemanticKITTI와 SSCBench-KITTI-360의 비교 결과를 점유 IoU와 클래스 mIoU로 나누어 살펴본다."
related: [soap-vision-centric-3d-semantic-scene-completion, vlscene-vision-language-guidance-distillation-fo, disentangling-instance-and-scene-contexts-for-3d, vishall3d-monocular-semantic-scene-completion-fr]
paper:
  authors: "Yujie Xue, Huilong Pi, Jiapeng Zhang, Yunchuan Qin, Zhuo Tang, Kenli Li, Ruihui Li"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["Hunan University"]
---

## 가려진 깊이에 같은 영상 특징이 전달되는 문제

시맨틱 장면 완성(semantic scene completion, SSC)은 관측한 영상으로 가려진 공간까지 포함한 3D 장면의 점유와 의미 클래스를 추정하는 과제다. SDFormer는 좌우 RGB 영상 $I_l,I_r$를 받아 높이·너비·깊이가 각각 $H,W,Z$인 복셀(voxel) 격자의 레이블을 예측한다. 각 복셀의 레이블은 빈 공간 $c_0$ 또는 의미 클래스 $c_1,\ldots,c_N$ 중 하나다.

MonoScene은 영상 특징을 3D 격자에 투영한 뒤 3D U-Net으로 장면을 완성한다. VoxFormer는 가시 영역에서 복셀을 먼저 구성하고 비가시 영역으로 정보를 전달한다. BRGScene은 조감도(bird’s-eye view, BEV) 표현과 스테레오 매칭(stereo matching)을 결합해 투영 과정의 기하 모호성을 줄인다. SDFormer가 짚는 문제는 한 영상 픽셀의 의미 특징이 물체 뒤의 가려진 깊이까지 전달될 수 있다는 점이다. 이 경우 실제로는 서로 다른 클래스에 속하는 복셀이 같은 영상 단서를 공유할 수 있다.

SDFormer는 두 복셀 표현을 따로 만든다. 의미 복셀 구성기(Semantic Constructor, SC)는 왼쪽 영상과 Segment Anything Model(SAM) 특징의 대응을 깊이 후보별로 모델링한다. 기하 복셀 보정기(Geometric Refiner, GR)는 좌우 영상에서 얻은 깊이 단서에 왼쪽 영상의 형상 정보를 결합한다. 두 표현은 교차 어텐션(cross-attention)으로 융합한다.

![기하 복셀 경로와 의미 복셀 경로를 결합하는 SDFormer 구조](/assets/img/posts/sdformer-vision-based-3d-semantic-scene-completi/figure2.jpg){: w="800" }
_그림 2. 위쪽 GR은 시점 변환의 문맥 특징과 SAM 형상 마스크를 결합한다. 아래쪽 SC는 영상과 SAM 임베딩의 관계를 인코딩해 의미 복셀을 구성한다._

## SCA가 정렬한 의미 특징을 후보 깊이마다 투영하기

영상 특징과 SAM 특징은 픽셀에 대응하는 수용장이 달라 바로 합치면 공간 대응이 어긋날 수 있다. 의미 보정 친화도(Semantic Calibration Affinity, SCA)는 두 표현의 관계를 인코딩해 투영에 사용할 상대 위치 계수를 예측한다. 왼쪽 영상을 처리하는 SAM 이미지 인코더의 층은 고정하고, 합성곱과 쌍선형 보간(bilinear interpolation)으로 SAM 특징의 크기를 영상 쪽 표현에 맞춘다.

얕은 합성곱 인코딩을 거친 특징은 $F_{\mathrm{in}}\in\mathbb{R}^{N\times D}$로 배열한다. 여기서 $N$은 토큰 수, $D$는 토큰당 특징 차원이다. 식 (1)의 $T$는 자기 어텐션(self-attention)으로 토큰 사이의 관계를 반영하는 트랜스포머 층이며, $O$는 그 출력이다.

$$
O = T_{F_{\mathrm{in}}} = \operatorname{Attention}(F_{\mathrm{in}})
\tag{1}
$$

SCA는 합성곱으로 특징을 업샘플링하고 확장된 스케일에서 트랜스포머로 관계를 다시 인코딩한다. 논문은 8헤드 자기 어텐션, 순전파망, 잔차 연결, 층 정규화로 이루어진 같은 구조의 층 6개를 사용한다고 설명한다. 마지막 선형 다운샘플링은 출력 크기를 $F_{\mathrm{in}}$에 맞추면서 계산 부담을 줄이기 위한 설계다. 식 (2)의 변환 $\varphi_{\mathrm{Trans}}$는 왼쪽 영상 $I_l$과 SAM의 의미 입력 $I_{\mathrm{sam}}$에서 투영 계수 $T_{s-l}$을 계산한다.

$$
T_{s-l} = \varphi_{\mathrm{Trans}}(I_l,I_{\mathrm{sam}})
\tag{2}
$$

![트랜스포머와 스케일 변환으로 영상과 SAM 특징의 관계를 인코딩하는 SCA](/assets/img/posts/sdformer-vision-based-3d-semantic-scene-completi/figure3.png){: w="700" }
_그림 3. 합성곱으로 처리한 영상과 SAM 특징을 패치 토큰으로 바꾼 뒤, 업샘플링 전후에 트랜스포머를 적용한다._

식 (3)에서 $P_l$은 왼쪽 영상 픽셀의 투영 좌표, $K$는 카메라 파라미터, $D_l(I_l)$은 왼쪽 영상의 가설 깊이 맵에 해당하는 항이다. $P_s$는 해당 깊이에서 의미 특징을 조회할 투영 좌표다.

$$
P_s = K T_{s-l} D_l(I_l) K^{-1}P_l
\tag{3}
$$

우변을 오른쪽부터 읽으면 $P_l$에 $K^{-1}$을 적용하고, 후보 깊이와 상대 위치 계수를 차례로 반영한 뒤 $K$를 적용한다. SC는 왼쪽 영상의 같은 위치도 깊이 후보마다 투영한다. 얻어진 위치에서 의미 특징을 반복 샘플링해 워핑(warping)하고, 그 특징을 기준 공간에 모아 의미 복셀 $V_S$를 구성한다.

## 스테레오 시차와 SAM 형상으로 기하 복셀 만들기

GR은 사전학습된 EfficientNetB7으로 좌우 특징 맵 $F_l,F_r\in\mathbb{R}^{C\times H\times W}$를 추출한다. 여기서 $C$는 채널 수, $H,W$는 영상 특징 맵의 높이와 너비다. $f_L(x,y)$와 $f_R(x,y)$는 각 맵의 위치 $(x,y)$에 있는 특징 벡터다. 식 (4)의 매칭 함수 $G$는 에피폴라 제약(epipolar constraint)에 따라 왼쪽 특징과 같은 행에서 시차(disparity) $d$만큼 이동한 오른쪽 특징을 비교해 비용 볼륨 $C_{\mathrm{3D}}$를 구성한다.

$$
C_{\mathrm{3D}}(d,x,y)=G\bigl(f_L(x,y),f_R(x-d,y)\bigr)
\tag{4}
$$

이 단계에서 비용 볼륨의 후보 축은 시차다. GR은 시차 볼륨을 깊이 볼륨으로 변환해 깊이 분포를 추정한다. 기하 볼륨을 구성할 때는 BRGScene을 따라 BEV 표현과 볼륨 매칭을 결합하며, SDFormer는 여기에 SAM의 형상 단서를 활용하는 LMG와 SSI를 추가한다.

학습 가능 마스크 생성(Learnable Mask Generation, LMG)은 왼쪽 영상과 무작위 박스 프롬프트로 SAM의 예측 마스크 $M$을 얻는다. 논문 본문은 마스크에 소프트맥스(softmax)를 적용해 중요도 맵 $M_{\mathrm{map}}$을 만들고, 영상 임베딩 $F_{\mathrm{seg}}$와 곱한 결과에 합성곱을 적용해 형상 마스크 특징 $F_{\mathrm{mask}}$를 얻는다고 설명한다. 그림 4(a)는 중요도 맵에서 영상 임베딩과의 곱셈으로 이어지는 경로에도 합성곱을 표시한다.

형상 분할 상호작용(Shape Segments Interactive, SSI)은 시점 변환으로 얻은 문맥 특징 $F_c$와 형상 마스크 특징 $F_{\mathrm{mask}}$를 결합한다. 식 (5)의 $\operatorname{Sum}$은 두 특징을 요소별로 더해 $F_{\mathrm{sum}}$을 구한다.

$$
F_{\mathrm{sum}} = \operatorname{Sum}(F_c,F_{\mathrm{mask}})
\tag{5}
$$

SSI는 채널 축의 최대 풀링과 평균 풀링 결과를 이어 붙이고 $7\times7$ 합성곱으로 처리한다. 최대와 평균은 각각 강한 채널 응답과 채널 전반의 응답을 요약한다. 이어지는 잔차 구조는 요소별 곱과 덧셈을 사용하며, 융합 특징의 변환에는 GELU가 쓰인다. GR은 앞서 구한 깊이 분포로 이렇게 보정한 의미 임베딩을 조회해 기하 복셀 $V_G$를 구성한다.

![예측 마스크를 처리하는 LMG와 문맥 특징을 융합하는 SSI의 도식](/assets/img/posts/sdformer-vision-based-3d-semantic-scene-completi/figure4.png){: w="700" }
_그림 4. 위쪽 (a)의 곱셈 노드에서 마스크 경로와 영상 임베딩 경로가 만난다. 아래쪽 (b)의 원 안에 표시된 c는 두 풀링 결과를 이어 붙이는 연산이다._

## 기하 복셀이 질의하는 교차 어텐션과 깊이 감독

최종 융합에서는 기하 복셀 $V_G$를 질의(query)로, 의미 복셀 $V_S$를 키(key)와 값(value)으로 사용한다. 식 (8)의 첫 항은 기하 복셀이 조회한 의미 정보를 전달하고, 두 번째 항은 기하 복셀 특징을 출력까지 직접 전달한다. $\theta_1,\theta_2$는 각 항에 곱하는 학습 계수다. 합산한 복셀 표현 $V$를 SSC 분할 헤드에 입력한다.

$$
V=\theta_1\operatorname{CrossAtt}(V_G,V_S,V_S)+\theta_2 V_G
\tag{8}
$$

학습 목적함수에는 MonoScene을 따르는 의미 친화도 손실 $\mathcal{L}_{\mathrm{scal}}^{\mathrm{sem}}$, 기하 손실 $\mathcal{L}_{\mathrm{scal}}^{\mathrm{geo}}$, 클래스 가중 손실 $\mathcal{L}_{\mathrm{ce}}$가 들어간다. 의미와 기하 손실은 각각 복셀의 클래스와 점유 예측을 감독한다. $\mathcal{L}_{\mathrm{depth}}$는 깊이 네트워크가 추정한 깊이 확률을 감독하며, $\lambda_{\mathrm{ce}}$는 클래스 가중 손실 항의 비중을 조절한다.

$$
\mathcal{L}
= \mathcal{L}_{\mathrm{depth}}
+ \mathcal{L}_{\mathrm{scal}}^{\mathrm{sem}}
+ \mathcal{L}_{\mathrm{scal}}^{\mathrm{geo}}
+ \lambda_{\mathrm{ce}}\mathcal{L}_{\mathrm{ce}}
\tag{9}
$$

## SemanticKITTI와 SSCBench-KITTI-360의 점유·클래스 순위

두 벤치마크는 $51.2\,\mathrm{m}\times51.2\,\mathrm{m}\times6.4\,\mathrm{m}$의 장면을 한 변이 $0.2\,\mathrm{m}$인 복셀로 나누어 $256\times256\times32$ 격자로 평가한다. 입력 RGB 영상 해상도는 SemanticKITTI에서 $1226\times370$, SSCBench-KITTI-360에서 $1408\times376$이다. 점유 IoU(Intersection over Union)는 정답과 예측에서 점유된 복셀의 교집합을 합집합으로 나눈 값이다. 클래스 mIoU는 의미 클래스별 IoU의 평균이다.

저자들은 두 데이터셋에서 Tesla A100으로 30에폭, 배치 크기 2로 학습했다. 무작위 좌우 반전과 AdamW를 사용했으며, 초기 학습률은 $2\times10^{-4}$, 가중치 감쇠는 $0.01$이다. 20번째 에폭에 학습률을 기존의 $0.1$배로 낮췄다. SAM은 파라미터 규모를 줄이기 위해 사전학습된 ViT-B 가중치를 사용했다.

**SemanticKITTI 비공개 테스트 세트 (표 1의 주요 비교)**

| 모델 | 점유 IoU (%) | 클래스 mIoU (%) |
|---|---:|---:|
| BRGScene | 43.34 | 15.36 |
| CGFormer | 44.41 | 16.63 |
| HTCL-S | 44.23 | 17.09 |
| SDFormer | **45.30** | **17.42** |

SDFormer는 원문 표 1의 비교 모델 중 두 집계 지표에서 가장 높았다. 클래스별로는 도로 IoU가 64.97%로 가장 높았고, 트럭 IoU는 3.92%로 HTCL-S의 10.80%보다 낮았다.

**SSCBench-KITTI-360 테스트 세트 (표 3의 주요 비교)**

| 모델 | 입력 방식 | 점유 IoU (%) | 클래스 mIoU (%) |
|---|---|---:|---:|
| SSCNet | LiDAR | 53.58 | 16.95 |
| BRGScene | 카메라 | 45.73 | 17.56 |
| CGFormer | 카메라 | 48.07 | 20.05 |
| SDFormer | 카메라 | 46.99 | **20.59** |

SDFormer는 원문 표 3에서 가장 높은 mIoU를 기록했다. 점유 IoU는 카메라 기반 CGFormer와 LiDAR 기반 SSCNet보다 낮았다. 클래스별로는 울타리 IoU가 8.86%로 표에서 가장 높았고, 사람 IoU는 5.96%로 Symphonies의 8.20%보다 낮았다.

## 거리별 모델 순위와 가려진 차량의 복원 사례

표 2는 SemanticKITTI 검증 세트에서 평가 범위를 12.8 m, 25.6 m, 51.2 m로 바꾼 비교다.

| 모델 | 입력 | 12.8 m IoU (%) | 25.6 m IoU (%) | 51.2 m IoU (%) | 12.8 m mIoU (%) | 25.6 m mIoU (%) | 51.2 m mIoU (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| JS3CNet | LiDAR 점군 | 63.47 | 63.40 | 53.09 | 30.55 | 28.12 | 22.67 |
| BRGScene | RGB | 65.70 | 56.84 | 43.66 | 23.27 | 21.15 | 15.24 |
| CGFormer | RGB | 66.67 | 58.49 | 45.99 | 25.50 | 22.94 | 16.87 |
| HTCL-S | RGB 5프레임 | 65.82 | 58.09 | 45.51 | 27.37 | 23.77 | 17.13 |
| SDFormer | 좌우 RGB 영상 쌍 | 65.85 | 58.13 | 45.65 | 26.45 | 23.85 | 17.18 |

SDFormer의 mIoU는 BRGScene보다 12.8 m와 25.6 m에서 각각 3.18%p, 2.70%p 높았다. HTCL-S와 비교하면 12.8 m에서는 0.92%p 낮고, 25.6 m와 51.2 m에서는 각각 0.08%p, 0.05%p 높았다. CGFormer의 점유 IoU와 JS3CNet의 mIoU는 각각 세 범위 모두에서 SDFormer보다 높았다.

저자들은 그림 5에 제시한 사례에서 VoxFormer-T와 BRGScene의 예측에 가려진 도로와 차량의 클래스 누락이나 오류가 나타났고, SDFormer가 해당 영역의 레이블을 더 정확하게 예측했다고 보고한다.

![카메라 영상, VoxFormer-T·BRGScene·SDFormer의 예측, 정답 복셀을 나란히 놓은 정성 비교](/assets/img/posts/sdformer-vision-based-3d-semantic-scene-completi/figure5.jpg){: w="800" }
_그림 5. 위에서부터 가려진 영역, 원거리 영역, 차량 분할의 세부, 카메라 시야 밖 영역을 비교한다._

논문의 그림 6은 노출 문제가 있는 영상의 원거리 차량과 어두운 구간의 보행자를 보여준다. 저자들은 이 두 장면의 복원 결과를 SAM이 차량과 보행자의 외곽 형상을 분리한 결과와 연결해 해석했다.

## SC 추가와 GR 보정에 따른 지표 변화

표 4는 SemanticKITTI 검증 세트에서 스테레오 재구성으로 기하 복셀을 만든 GR을 기준으로 두 구조 변경을 비교한다. GR 단독 대비 SC를 추가하면 점유 IoU와 mIoU가 각각 1.04%p, 0.69%p 높아졌다. SC 없이 LMG와 SSI로 GR을 보정하면 각각 1.25%p, 0.58%p 높아졌다.

| GR | SC | LMG | SSI | 점유 IoU (%) | 클래스 mIoU (%) |
|:---:|:---:|:---:|:---:|---:|---:|
| ✓ | — | — | — | 43.85 | 15.43 |
| ✓ | ✓ | — | — | 44.89 | 16.12 |
| ✓ | — | ✓ | ✓ | 45.10 | 16.01 |

표 5는 두 복셀을 모두 쓰는 상태에서 GR의 LMG·SSI와 SC의 SCA를 조합한 결과다. 전체 구성에서 LMG를 빼면 점유 IoU와 mIoU가 각각 0.39%p, 0.81%p 하락했고, SSI를 빼면 각각 0.36%p, 0.60%p 하락했다. GR의 두 모듈을 유지한 채 SCA를 빼면 점유 IoU는 0.16%p, mIoU는 0.75%p 하락했다.

| LMG | SSI | SCA | 점유 IoU (%) | 클래스 mIoU (%) |
|:---:|:---:|:---:|---:|---:|
| ✓ | — | — | 45.12 | 16.17 |
| — | ✓ | — | 44.97 | 16.05 |
| ✓ | — | ✓ | 45.29 | 16.58 |
| — | ✓ | ✓ | 45.26 | 16.37 |
| ✓ | ✓ | — | 45.49 | 16.43 |
| ✓ | ✓ | ✓ | 45.65 | 17.18 |

표 6은 같은 검증 세트에서 GR의 문맥 특징과 형상 특징을 결합하는 연산을 바꾼 결과다.

| 융합 방식 | 점유 IoU (%) | 클래스 mIoU (%) |
|---|---:|---:|
| Add-Conv Fusion | 44.87 | 15.94 |
| Cat-Conv Fusion | 45.06 | 16.34 |
| Attention Fusion | 45.19 | 16.43 |
| Shape Segments Interactive | **45.65** | **17.18** |
