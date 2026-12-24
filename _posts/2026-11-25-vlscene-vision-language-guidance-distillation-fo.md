---
title: "VLScene: Vision-Language Guidance Distillation for Camera-Based 3D Semantic Scene Completion"
seo_title: "VLScene 논문 리뷰: 시각언어 지식 증류로 3D 의미 장면 완성"
date: 2026-11-25 20:59:54 +0900
permalink: /posts/vlscene-vision-language-guidance-distillation-fo/
categories:
  - AI
  - Paper Review
tags: [paper-review, semantic-scene-completion, vision-language, knowledge-distillation, sparse-convolution]
description: "VLScene은 스테레오 영상의 2D 의미 특징에 시각언어 지식을 증류하고, 3D 복셀 공간에서 이웃 기하와 방향별 문맥을 결합한다. 두 테스트 세트의 점유·분류 결과와 구성요소별 효과를 살펴본다."
related: [sdformer-vision-based-3d-semantic-scene-completi, soap-vision-centric-3d-semantic-scene-completion]
paper:
  authors: "Meng Wang, Huilong Pi*, Ruihui Li, Yunchuan Qin, Zhuo Tang*, Kenli Li"
  venue: "The Thirty-Ninth AAAI Conference on Artificial Intelligence (AAAI-25)"
  code: "https://github.com/willemeng/VLScene"
---

## 가림과 원근 왜곡으로 모호해진 3D 구조

시맨틱 장면 완성(semantic scene completion, SSC)은 제한된 관측으로 3D 격자의 각 복셀이 비어 있는지, 점유돼 있다면 어떤 클래스에 속하는지 예측하는 문제다. 카메라 영상에서는 가림이 물체의 일부를 숨기고, 원근 왜곡은 영상에 나타난 형태로부터 실제 3D 구조를 추정하기 어렵게 한다. 저자들은 기존 카메라 기반 방법에서 물체 간 의미 관계를 명시적으로 모델링하는 경우가 드물어, 주변 물체의 문맥을 활용하는 데에도 한계가 있다고 지적한다.

VLScene은 시각언어 모델이 포착한 의미 정보를 3D 투영에 앞서 2D 문맥 네트워크의 특징에 증류한다. 투영 뒤에는 이웃 복셀로 특징을 전파하고 방향별 문맥을 결합해 관측이 부족한 영역을 보완한다.

## 스테레오 깊이와 의미 특징을 결합하는 복셀 투영

MonoScene은 단안 RGB에서 밀집된 3D 기하와 의미를 추론하는 접근을 제시했다. VLScene의 기준선인 BRGScene은 스테레오 정합으로 깊이 단서를 얻는다. 시각언어 모델을 활용한 연구에서는 LSeg가 픽셀 특징을 텍스트 클래스 임베딩과 정렬했고, OpenScene은 픽셀별 시각언어 특징을 3D 점에 연결했다. VLScene은 LSeg를 학습 단계의 교사로 사용한다.

입력은 좌우 RGB 영상 $I_{\mathrm{stereo}}=\{I_l,I_r\}$다. 출력 $\mathbf{Y}\in\mathbb{R}^{X\times Y\times Z\times(M+1)}$에서 $X,Y,Z$는 높이·너비·깊이 방향의 격자 크기다. 마지막 축은 빈 공간 $C_0$과 점유 복셀의 의미 클래스 $C_1,\ldots,C_M$에 대응한다. 모델은 각 복셀에 이 중 하나의 레이블을 할당한다.

RepViT와 특징 피라미드 네트워크(feature pyramid network, FPN)로 얻은 이미지 특징 $F_{\mathrm{image}}$에서 깊이 네트워크는 이산 깊이 $D$를, 문맥 네트워크는 의미 특징 $F_{\mathrm{sem}}$을 각각 산출한다. 시각언어 유도 증류(vision-language guidance distillation, VLGD)는 학습 중 문맥 경로의 의미 특징에 적용된다. 논문 그림 3의 추론 경로에서는 $D$와 증류로 학습한 문맥 경로의 출력을 곱해 복셀 풀링(voxel pooling)에 전달한다. BRGScene의 뷰 변환을 따르는 이 LSS 방식으로 얻은 복셀 특징 $V$는 기하·의미 희소 인식(geometric-semantic sparse awareness, GSSA)을 거쳐 $V_{\mathrm{fine}}$으로 정제된다. 업샘플링과 선형 투영은 이 특징을 밀집된 복셀 예측으로 바꾼다.

## 클래스 이름으로 만든 픽셀 지도를 활용하는 특징·로짓 증류

VLGD는 좌영상 $I_l$에서 LSeg의 시각 특징 $F_{\mathrm{vision}}$을 얻는다. LSeg의 텍스트 인코더에는 클래스 이름을 프롬프트로 넣어 $F_{\mathrm{text}}\in\mathbb{R}^{Q\times C}$를 만든다. $Q$는 프롬프트에 사용한 클래스 수이고, $C$는 시각 특징과 텍스트를 비교하는 특징 채널 수다. 식 (1)은 두 특징을 비교해 픽셀별 의미 지도를 만든다.

$$
F_{\mathrm{logits}}=
\operatorname{softmax}_{q\in\{1,\ldots,Q\}}
\left(
\frac{F_{\mathrm{vision}}\otimes F_{\mathrm{text}}^\top}
{\lVert F_{\mathrm{vision}}\rVert\lVert F_{\mathrm{text}}\rVert}
\right).
\tag{1}
$$

$\otimes$는 행렬 곱이다. 각 픽셀의 시각 벡터와 클래스별 텍스트 벡터의 내적을 해당 두 벡터의 노름 곱으로 나누면 코사인 유사도(cosine similarity)가 된다. 식 (1)의 소프트맥스(softmax)는 각 픽셀의 클래스 축에 적용되므로 픽셀마다 $Q$개의 정규화된 점수가 남는다.

특징 증류(feature distillation)에서는 $F_{\mathrm{sem}}$, $F_{\mathrm{vision}}$, $F_{\mathrm{logits}}$를 이어 붙이고 두 합성곱 층으로 초기 융합 특징 $\hat F_{\mathrm{vision}}$을 만든다. 이어서 $\hat F_{\mathrm{vision}}$ 경로와 학생의 $F_{\mathrm{sem}}$ 경로에 각각 채널 가중치를 계산한다. 식 (2)는 다층 퍼셉트론(multilayer perceptron, MLP)의 출력을 전역 평균 풀링(global average pooling, GAP)으로 공간 축에서 집계하고, 시그모이드 $\sigma$로 채널별 가중치를 구하는 형태다.

$$
\begin{aligned}
\hat F_{\mathrm{vision}}^{\mathrm{weight}}
&=\sigma\!\left[\mathrm{GAP}\!\left(\mathrm{MLP}(\hat F_{\mathrm{vision}})\right)\right],\\
F_{\mathrm{sem}}^{\mathrm{weight}}
&=\sigma\!\left[\mathrm{GAP}\!\left(\mathrm{MLP}(F_{\mathrm{sem}})\right)\right].
\end{aligned}
\tag{2}
$$

$$
\begin{aligned}
F_{\mathrm{fuse}}={}&
\hat F_{\mathrm{vision}}^{\mathrm{weight}} * \mathrm{MLP}(\hat F_{\mathrm{vision}})\\
&+F_{\mathrm{sem}}^{\mathrm{weight}} * \mathrm{MLP}(F_{\mathrm{sem}}).
\end{aligned}
\tag{3}
$$

식 (3)의 $*$는 채널별 가중치를 해당 채널의 각 공간 위치에 곱하는 연산이다. 두 가중치를 별도의 시그모이드로 구하므로 같은 채널에서 두 경로가 동시에 높은 가중치를 받을 수 있다. 세 입력을 이어 붙이려면 공간 위치가 서로 대응해야 하며, 두 경로의 가중합과 이후 픽셀별 비교에서는 특징 채널도 맞아야 한다. 그림 4의 가중치 경로에는 GAP와 시그모이드 사이에 MLP가 한 층 더 그려져 있다. 특징 증류의 손실은 융합한 $F_{\mathrm{fuse}}$와 학생의 $F_{\mathrm{sem}}$ 사이의 픽셀별 $L_1$ 차이다.

$$
\mathcal L_{\mathrm{kd\_feat}}=\lVert F_{\mathrm{sem}}-F_{\mathrm{fuse}}\rVert_1.
\tag{4}
$$

![학생 특징과 시각언어 특징을 채널별로 가중해 융합하는 특징 증류 구조](/assets/img/posts/vlscene-vision-language-guidance-distillation-fo/figure4.png){: w="700" }
_그림 4. 두 경로의 채널별 출력을 가중합해 증류에 사용할 융합 특징을 만든다._

로짓 증류(logits distillation)에서는 잔차 블록으로 구성된 이미지 분할 헤드가 $F_{\mathrm{sem}}$을 $Q$개 클래스의 픽셀 예측 $F_{\mathrm{pred}}$로 변환한다. 식 (5)는 분할 예측을 첫 번째 인자로, 시각언어 모델에서 얻은 의사 레이블(pseudo-label) $F_{\mathrm{logits}}$를 목표 인자로 표기한 교차 엔트로피(cross-entropy) 손실이다.

$$
\mathcal L_{\mathrm{kd\_logits}}=\operatorname{CrossEntropyLoss}(F_{\mathrm{pred}},F_{\mathrm{logits}}).
\tag{5}
$$

## 이웃 기하를 전파한 뒤 활성 복셀을 희소화

저자들은 뷰 변환 뒤에도 약 절반의 복셀에 투영된 특징이 없다고 보고한다. 시야 밖, 가려진 곳, 먼 곳에 이런 공백이 많다. 이 위치의 점유도 주변에서 전파된 특징을 바탕으로 최종 단계에서 예측한다.

이웃 기하 전파(neighborhood geometry propagation, NGP)는 $7\times7\times7$ 밀집 합성곱으로 넓은 이웃의 특징을 모으고, $3\times3\times3$ 밀집 합성곱으로 더 작은 범위에서 특징을 처리한다. 넓은 커널은 자동차·트럭과 시야 경계 주변의 특징 전파에 쓰이고, 작은 커널은 기둥·보행자처럼 작은 물체의 국소 구조를 다룬다. $\delta$는 ReLU 활성화 함수다.

$$
V_{\mathrm{com}}
=
V+\delta\!\left(
\mathrm{Conv}_{3\times3\times3}\!\left(
\delta\!\left(\mathrm{Conv}_{7\times7\times7}(V)\right)
\right)
\right).
\tag{6}
$$

잔차 연결은 $V$가 출력에 직접 전달되는 경로를 제공한다. 저자들은 NGP 합성곱의 편향과 배치 정규화(batch normalization)를 제거해 계산 비용을 줄이고 후속 희소 합성곱의 효율을 유지하도록 설계했다. 식 (6)에서 전파 경로가 참조하는 입력 특징이 모두 0이면 편향 없는 합성곱과 ReLU의 출력도 0이다. 빈 위치에 더해지는 특징은 이 경로가 참조하는 이웃의 입력에 의존한다.

희소 의미 상호작용(sparse semantic interaction, SSI)은 전파를 마친 $V_{\mathrm{com}}$에서 특징이 있는 복셀을 골라 좌표 형식으로 저장한다. 식 (7)의 $P$는 각 활성 복셀의 $(x,y,z)$ 좌표, $F\in\mathbb{R}^{N\times C}$는 같은 순서로 저장한 특징이다. $N$은 선택된 복셀 수이고 여기서 $C$는 복셀 특징의 채널 수다. 투영 직후의 $V$에서 좌표를 고정하면 NGP가 새로 채운 위치가 SSI 입력에서 빠진다.

SSI는 Cylinder3D를 따라 희소 합성곱을 수직·수평 방향의 직교 커널로 분해한다. 병렬 비대칭 커널은 주행 장면에서 서로 다른 방향으로 분포하는 복셀의 문맥을 처리한다. 이어 세 개의 랭크 1(rank-1) 희소 커널로 저랭크 특징을 추출해 집계하면 $V_{\mathrm{fine}}$을 얻는다.

![큰 커널과 작은 커널을 쓰는 이웃 기하 전파와 방향별 희소 의미 상호작용](/assets/img/posts/vlscene-vision-language-guidance-distillation-fo/figure5.png){: w="700" }
_그림 5. NGP가 특징이 닿는 영역을 넓히고 SSI가 활성 복셀의 방향별 문맥을 결합한다._

## 장면 완성과 2D 증류를 결합하는 학습 손실

식 (8)의 장면 완성 손실 $\mathcal L_{\mathrm{ssc}}$는 의미·기하 장면 클래스 친화도(scene-class affinity) 손실, $\mathcal L_{\mathrm{ce}}$ 항, 깊이 손실을 더한 값이다. MonoScene에서 가져온 친화도 손실은 정밀도, 재현율, 특이도를 함께 최적화한다. 의미 항은 복셀의 클래스 예측에, 기하 항은 점유 예측에 대응한다.

$$
\mathcal L_{\mathrm{ssc}}
=
\mathcal L_{\mathrm{scal}}^{\mathrm{sem}}
+
\mathcal L_{\mathrm{scal}}^{\mathrm{geo}}
+
\mathcal L_{\mathrm{ce}}
+
\mathcal L_{\mathrm{depth}}.
\tag{8}
$$

식 (9)의 증류 손실 $\mathcal L_{\mathrm{kd}}$는 특징 증류와 로짓 증류의 손실을 더한 값이다.

$$
\mathcal L_{\mathrm{kd}}=\mathcal L_{\mathrm{kd\_feat}}+\mathcal L_{\mathrm{kd\_logits}}.
\tag{9}
$$

식 (10)의 두 계수는 장면 완성과 증류가 전체 학습 목적에 기여하는 비중을 조절한다.

$$
\mathcal L
=
\lambda_{\mathrm{ssc}}\mathcal L_{\mathrm{ssc}}
+
\lambda_{\mathrm{kd}}\mathcal L_{\mathrm{kd}}.
\tag{10}
$$

## SemanticKITTI와 SSCBench-KITTI-360의 점유 및 클래스별 결과

논문의 표 1은 SemanticKITTI 비공개 테스트 세트, 표 2는 SSCBench-KITTI-360 테스트 세트의 결과다. 점유 IoU는 예측 점유 영역과 정답 점유 영역의 교집합을 합집합으로 나눈 값이고, mIoU는 의미 클래스별 IoU의 평균이다.

| 테스트 세트 | 방법 | 점유 IoU (%) | mIoU (%) |
|---|---|---:|---:|
| SemanticKITTI | Symphonize | 42.19 | 15.04 |
| SemanticKITTI | BRGScene | 43.34 | 15.36 |
| SemanticKITTI | VLScene | **45.14** | **17.52** |
| SSCBench-KITTI-360 | Symphonies | 44.12 | 18.58 |
| SSCBench-KITTI-360 | VLScene | **46.08** | **19.10** |

VLScene은 두 테스트의 비교표에서 점유 IoU와 mIoU가 가장 높았다. SemanticKITTI의 스테레오 기준선 BRGScene과 비교하면 점유 IoU는 1.80%p, mIoU는 2.16%p 높다. 클래스별로 보면 SemanticKITTI의 `person` IoU는 VLScene이 2.8%, BRGScene이 2.9%, Symphonize가 3.2%였다. SSCBench-KITTI-360에서는 VLScene의 `traf.-sign` IoU가 18.8%로 Symphonies의 9.6%보다 높았고, `truck`은 18.3%로 Symphonies의 25.1%보다 낮았다.

논문 그림 6은 SemanticKITTI 검증 장면에서 VoxFormer, BRGScene, VLScene의 예측을 정답과 비교한다. 저자들은 원거리 차량의 재구성, 작은 보행자의 위치와 세부 구조, 자동차·트럭의 윤곽을 개선 사례로 제시했다.

## SemanticKITTI의 평가 범위별 mIoU와 추론 시간

논문의 표 3에서 VLScene은 SemanticKITTI 검증 세트의 세 평가 범위 모두에서 가장 높은 mIoU를 기록했다. 스테레오 기준선인 BRGScene과 VLScene 모두 평가 범위가 넓어질수록 mIoU가 낮아진다.

| 표 3의 비교 방법 | 12.8 m mIoU (%) | 25.6 m mIoU (%) | 51.2 m mIoU (%) |
|---|---:|---:|---:|
| BRGScene | 23.27 | 21.15 | 15.24 |
| VLScene | **26.51** | **24.37** | **17.83** |

표 4는 같은 검증 세트에서 전체 모델의 추론 시간과 파라미터 수를 비교한다. VLScene은 표에 포함된 방법 가운데 두 값이 모두 가장 낮았다.

| 표 4의 주요 비교 방법 | mIoU (%) | 추론 시간 (초) | 전체 파라미터 (M) |
|---|---:|---:|---:|
| VoxFormer | 13.35 | 0.256 | 57.9 |
| BRGScene | 15.43 | 0.285 | 161.4 |
| VLScene | **17.83** | **0.233** | **47.4** |

## NGP와 SSI의 조합에 따라 달라지는 점유 IoU와 mIoU

논문의 표 5는 BRGScene을 기준으로 RepViT, VLGD, NGP, SSI의 조합을 비교한다. NGP와 SSI를 하나씩 적용한 두 행은 RepViT와 VLGD를 공통으로 사용한다.

| 구성 | 점유 IoU (%) | mIoU (%) | 파라미터 (M) |
|---|---:|---:|---:|
| BRGScene 기준선 | 43.54 | 15.43 | 161.4 |
| RepViT | 43.13 | 15.59 | 120.0 |
| RepViT + VLGD | 44.02 | 16.58 | 120.0 |
| RepViT + VLGD + NGP | 44.58 | 16.43 | **35.6** |
| RepViT + VLGD + SSI | 44.03 | 17.21 | 45.9 |
| RepViT + NGP + SSI | 44.15 | 16.66 | 47.4 |
| RepViT + VLGD + NGP + SSI | **44.69** | **17.83** | 47.4 |

RepViT로 인코더를 교체한 행은 기준선보다 파라미터가 41.4M 적고 점유 IoU는 0.41%p 낮다. RepViT와 VLGD를 공통으로 둔 비교에서 NGP를 적용한 행은 점유 IoU가 0.56%p 오르고 mIoU는 0.15%p 내려간다. 같은 기준에서 SSI를 적용한 행은 mIoU가 0.63%p 오른다.

표 6에서는 로짓 증류와 특징 증류를 각각 적용한 설정 모두 기준선 대비 두 지표가 올랐다. 두 증류를 사용하는 VLGD 행의 보고값은 표 5의 전체 모델과 같다. RepViT·NGP·SSI를 공통으로 둔 표 5의 마지막 두 행에서 VLGD를 포함한 구성의 mIoU는 1.17%p 높다. 저자들은 VLGD로 인한 추가 추론 시간이나 연산 오버헤드가 없었다고 보고한다.

| 표 6의 증류 설정 | 점유 IoU (%) | mIoU (%) |
|---|---:|---:|
| 기준선 | 43.54 | 15.43 |
| 로짓 증류 | 43.75 | 16.32 |
| 특징 증류 | 43.88 | 16.54 |
| VLGD | **44.69** | **17.83** |

표 7의 파라미터 열은 비교 대상인 3D 모듈의 크기다. 이 실험에서 GSSA는 가장 적은 모듈 파라미터로 가장 높은 점유 IoU와 mIoU를 기록했다.

| 표 7의 3D 모듈 | 점유 IoU (%) | mIoU (%) | 모듈 파라미터 (M) |
|---|---:|---:|---:|
| 3D Swin | 44.18 | 15.87 | 82.3 |
| 3D ResNet | 44.03 | 15.66 | 37.4 |
| GSSA | **44.69** | **17.83** | **13.3** |
