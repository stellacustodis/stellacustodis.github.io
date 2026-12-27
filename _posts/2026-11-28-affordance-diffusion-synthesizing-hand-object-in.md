---
title: "Affordance Diffusion: Synthesizing Hand-Object Interactions"
seo_title: "Affordance Diffusion 논문 리뷰: 물체를 잡는 손 이미지 합성하기"
date: 2026-11-28 17:26:12 +0900
permalink: /posts/affordance-diffusion-synthesizing-hand-object-in/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, affordance, hand-object-interaction, image-synthesis]
description: "물체의 RGB 이미지 한 장에서 손의 위치·크기·접근 방향을 샘플링하고, 그 배치를 조건으로 손–물체 상호작용을 합성한다. 논문은 실제 물체 사진에서의 합성 결과와 합성 이미지에서 복원한 3D 손 자세를 평가한다."
related: [ddpm, ldm]
paper:
  authors: "Yufei Ye, Xueting Li, Abhinav Gupta, Shalini De Mello, Stan Birchfield, Jiaming Song, Shubham Tulsiani, Sifei Liu"
  venue: "CVPR 2023"
  institutions: ["Carnegie Mellon University", "NVIDIA"]
  url: "https://judyye.github.io/affordiffusion-www"
---

## 접촉 위치에서 손가락의 파지 형태까지

같은 머그라도 손잡이를 집을 때와 몸통을 감쌀 때 손이 놓이는 위치와 손가락의 모양이 달라진다. 접촉 히트맵은 이런 시각적 행동 가능성(visual affordance) 가운데 물체의 어느 부분에 손이 닿을지를 나타낸다. 그 지점에 어느 방향으로 접근하고 손가락을 어떻게 굽힐지는 물체의 국소 형상과 접촉 위치에 따라 달라진다. 특정 물체의 RGB 이미지에서 손–물체 상호작용(hand–object interaction, HOI)을 합성하려면 손의 자세와 크기뿐 아니라 손이 가리는 부분과 그대로 보이는 부분도 맞춰야 한다.

Affordance Diffusion은 배치와 외형을 두 단계에 걸쳐 생성한다. LayoutNet은 물체 이미지를 조건으로 손의 위치, 크기, 접근 방향을 샘플링한다. ContentNet은 물체 이미지와 그 배치를 받아 손가락 모양, 손목 방향, 물체의 가려짐이 드러나는 상호작용 이미지를 합성한다. 두 모델을 연결하는 손 프록시(hand proxy)는 관절과 외형을 생략하고 배치에 필요한 정보만 담는다. 배치를 다시 샘플링하면 같은 물체 사진에서 여러 상호작용 후보를 얻을 수 있다.

## LayoutNet의 손 프록시 투영과 두 학습 손실

LayoutNet이 생성하는 최종 레이아웃은 $\mathbf l_0=(a,x,y,b_1,b_2)$다. 손 프록시에서 손바닥 크기는 $a^2$로 표현하며, 레이아웃 벡터에는 $a$를 넣는다. $(x,y)$는 이미지에서 손의 위치를, $(b_1,b_2)$는 접근 방향을 표현한다. 손바닥 크기와 전완 폭의 비율은 학습 세트의 평균으로 고정한다. 학습용 위치와 크기는 손 검출에서 얻고, 방향은 손과 전완의 분할 결과에서 구한다.

마스크 함수 $M$은 공간 변환 네트워크(spatial transformer network)로 표준 손 프록시 마스크에 유사 변환을 적용한다. 역확산의 각 단계에서 노이즈가 섞인 레이아웃 벡터 $\mathbf l_t$로부터 $M(\mathbf l_t)$를 만든다. U-Net의 영상 입력은 같은 픽셀 격자에 놓인 물체 RGB 이미지 3채널, 배치 마스크 1채널, 마스크를 물체 이미지와 혼합한 3채널로 구성된다. 노이즈가 섞인 레이아웃 벡터는 교차 어텐션(cross-attention)을 통해 U-Net 병목의 공간 특징을 참조한다. 마스크를 물체 이미지와 같은 격자에 놓으면 손 프록시가 물체의 어느 부분에 겹치는지 공간 특징에 반영할 수 있다.

![LayoutNet과 ContentNet을 연결하는 손 프록시와 두 모델의 역확산 과정](/assets/img/posts/affordance-diffusion-synthesizing-hand-object-in/figure2.jpg){: w="800" }
_그림 2. 왼쪽의 LayoutNet은 레이아웃 벡터를 갱신하고, 오른쪽의 ContentNet은 최종 레이아웃 마스크와 물체 이미지를 조건으로 HOI 이미지를 생성한다._

논문은 조건부 확산 손실을 식 (1)로 표기한다. $\mathbf x$는 깨끗한 학습 데이터, $\mathbf c$는 확산 과정에서 고정하는 조건, $t$는 노이즈 단계다. $\mathbf x_t$는 $\mathbf x$와 가우스 노이즈 $\epsilon$의 선형 결합이며, $\mathbf I$는 단위행렬이다. 식 (1)은 디노이저 $D_\theta$의 출력을 깨끗한 $\mathbf x$와 비교한다.

$$
\mathcal L_{\mathrm{DDPM}}[\mathbf x;\mathbf c]
=
\mathbb E_{(\mathbf x,\mathbf c),\,\epsilon\sim\mathcal N(0,\mathbf I),\,t}
\left\|\mathbf x-D_\theta(\mathbf x_t,t,\mathbf c)\right\|_2^2
\qquad (1)
$$

식 (1)에 깨끗한 레이아웃 $\mathbf l_0$과 물체 이미지 $I^{\mathrm{obj}}$를 넣으면 파라미터 공간 손실 $\mathcal L_{\mathrm{para}}$가 된다. $a$의 부호만 바꾸거나 접근 방향의 두 성분에 같은 양의 상수를 곱하면 벡터는 달라져도 같은 마스크가 나올 수 있다. 파라미터 공간에서는 이런 차이에도 오차가 생긴다. ContentNet이 받는 배치 표현은 마스크이므로, 논문은 예측 벡터 $\hat{\mathbf l}_0=D_\theta(\mathbf l_t,t,I^{\mathrm{obj}})$와 정답 벡터를 같은 격자에 투영해 식 (2)로 비교한다.

$$
\mathcal L_{\mathrm{mask}}
=
\mathbb E_{(\mathbf l_0,I^{\mathrm{obj}}),\,\epsilon\sim\mathcal N(0,\mathbf I),\,t}
\left\|M(\mathbf l_0)-M(\hat{\mathbf l}_0)\right\|_2^2
\qquad (2)
$$

두 벡터가 같은 마스크를 만들면 식 (2)에서 해당 샘플의 픽셀 차이 제곱합은 0이 된다. 레이아웃에 노이즈가 많이 섞인 단계에서는 마스크 비교만으로 얻는 학습 신호가 약해진다. 실제 학습에서는 $\lambda$로 가중한 파라미터 복원 항을 더해 $\mathcal L_{\mathrm{mask}}+\lambda\mathcal L_{\mathrm{para}}$를 사용한다.

## ContentNet의 손 합성과 손을 지운 학습 입력

LayoutNet의 역확산이 끝나면 ContentNet은 최종 마스크 $M(\mathbf l_0)$와 물체 이미지 $I^{\mathrm{obj}}$를 조건으로 고정한다. 각 단계에서 노이즈가 섞인 HOI 표현과 두 조건을 채널 방향으로 결합해 잠재 공간(latent space)에서 디노이징한다. 같은 배치에서도 손가락의 굽힘과 손목 방향, 손의 외형은 달라질 수 있다. ContentNet은 대규모 데이터로 사전학습한 인페인팅(inpainting) 모델에서 시작해, 손과 전완을 그리면서 가려지지 않은 물체 부분의 외관을 유지하도록 미세조정한다.

학습에는 같은 물체를 같은 시점과 조명에서 담은 물체 단독 이미지와 HOI 이미지가 필요하다. 두 이미지는 손 영역 바깥에서 픽셀 단위로 정렬되어야 한다. 저자들은 HOI4D의 1인칭 영상에서 물체 중심 크롭을 만들고 손을 분할한 뒤, 손이 가렸던 영역을 인페인팅했다. 손이 제거됐는지 등을 자동으로 검사해 물체 단독 입력과 원래 HOI 이미지로 구성된 HO3Pairs 36만 4천 쌍을 구축했다.

인페인팅은 마스크 경계나 흐릿한 영역에 손이 있던 위치의 단서를 남긴다. 저자들은 SDEdit으로 전체 확산 과정의 5% 지점에 해당하는 노이즈를 더한 뒤 디노이징해 편집 영역과 주변의 이질감을 줄였다. 이 편집은 마스크 밖의 물체 표면도 바꾸고 이미지 전체를 흐리게 할 수 있다. 학습에는 인페인팅 직후의 이미지와 SDEdit을 추가로 적용한 이미지를 함께 쓴다.

![원래 HOI 이미지에서 손을 분할하고 인페인팅과 SDEdit을 적용한 예](/assets/img/posts/affordance-diffusion-synthesizing-hand-object-in/figure3.jpg){: w="700" }
_그림 3. 인페인팅 후 남은 마스크 경계와 SDEdit 적용 후의 변화를 오른쪽 확대 패널에서 비교한다._

## 실제 물체 사진에서의 접촉 성능과 증강 효과

평가 입력은 영상에서 손이 없는 프레임을 골라 만든 실제 물체 이미지다. 실험실 환경의 HOI4D에서는 전체 주석이 공개된 10개 범주를 쓰고 범주마다 물체 인스턴스 5개를 평가용으로 분리해 테스트 이미지 126장을 모았다. 배경이 더 복잡한 EPIC-KITCHEN에서는 클립마다 프레임 10장을 무작위로 뽑아 물체 단독 이미지 500장을 구성했다. EPIC-KITCHEN 평가에는 HOI4D에서 학습한 모델을 추가 미세조정 없이 적용했다.

접촉 재현율(contact recall, CR)은 기존 손 검출기가 생성된 손을 접촉 상태로 판정한 비율이다. FID는 입력마다 생성한 샘플 10장과 테스트 세트에서 뽑은 참조 HOI 이미지 1,000장을 사용해 이미지 집합 간 거리를 평가한다. 사용자 비교에서는 무작위로 고른 두 방법의 이미지를 보여주고 더 그럴듯한 쪽을 선택하게 했다. HOI4D에서 200개, EPIC-KITCHEN에서 240개의 응답을 모았다.

_Table 1. 실제 물체 입력에서의 HOI 합성 결과. HOI4D의 CR은 논문 표에 보고된 `mean` 열 값이다._

| 방법 | HOI4D CR ↑ (%) | HOI4D FID ↓ | HOI4D 선택률 ↑ (%) | EPIC-KITCHEN CR ↑ (%) | EPIC-KITCHEN FID ↓ | EPIC-KITCHEN 선택률 ↑ (%) |
|---|---:|---:|---:|---:|---:|---:|
| LDM | 64.44 | 105.26 | 27.5 | 76.56 | 118.15 | 23.3 |
| Pix2Pix | 73.02 | 107.09 | 15.5 | 70.00 | 125.62 | 13.3 |
| VAE–ContentNet | 83.49 | **98.19** | 23.0 | 82.03 | **115.86** | 27.9 |
| Affordance Diffusion | **87.14** | 99.00 | **34.0** | **86.56** | 117.22 | **35.4** |

잠재 확산 모델(LDM)은 하나의 네트워크에서 배치와 외형을 함께 생성한다. Pix2Pix에는 제안 모델의 LayoutNet 마스크를 제공했고, VAE–ContentNet은 같은 ContentNet에 변분 오토인코더(VAE)가 생성한 배치를 전달했다. Affordance Diffusion은 두 데이터셋에서 집계 접촉 재현율과 사용자 선택률이 가장 높았고, VAE–ContentNet은 두 데이터셋에서 FID가 가장 낮았다. HOI4D의 머그에서는 VAE–ContentNet의 접촉 재현율이 73.00%, Affordance Diffusion은 60.00%로 집계 순위와 달랐다. EPIC-KITCHEN의 정성 예시에는 학습에서 보지 않은 가위와 캐비닛 손잡이도 포함된다.

![HOI4D와 EPIC-KITCHEN에서 네 방법의 합성 결과 비교](/assets/img/posts/affordance-diffusion-synthesizing-hand-object-in/figure4.jpg){: w="800" }
_그림 4. 왼쪽은 HOI4D, 오른쪽은 EPIC-KITCHEN 결과다. 왼쪽 위 LDM 예시에서 생성된 손은 머그에 닿지 않는다._

_Table 2. HOI4D에서 학습용 증강을 바꾼 뒤 실제 물체 입력과 인페인팅 입력에서 각각 평가한 결과._

| 학습용 증강 | 실제 입력 CR ↑ (%) | 실제 입력 FID ↓ | 인페인팅 입력 CR ↑ (%) | 인페인팅 입력 FID ↓ |
|---|---:|---:|---:|---:|
| 없음 | 39.37 | 113.93 | 89.05 | 89.38 |
| 일반 증강 | 79.52 | 99.12 | 93.81 | 89.01 |
| 일반 증강과 SDEdit | 87.14 | 99.00 | 94.29 | 88.50 |

증강 없이 학습한 모델은 인페인팅 입력보다 실제 입력에서 접촉 재현율이 크게 떨어졌다. 가우스 블러와 가우스 노이즈를 쓰는 일반 증강으로 두 입력 사이의 격차가 줄었고, SDEdit을 더했을 때 실제 입력의 접촉 재현율이 한 번 더 올랐다. 증강이 없는 설정에서 나타난 격차는 인페인팅 입력으로만 평가할 때 실제 물체 사진에서의 성능을 과대평가할 수 있음을 보여준다.

LayoutNet의 제거 실험에서 공간 입력에 투영 마스크를 쓴 설정은 접촉 재현율이 87.14%였고, 그 자리에 다섯 배치 파라미터를 쓴 설정은 78.10%였다. 마스크는 유지하고 마스크 공간의 확산 손실을 뺀 비교에서는 83.96%였다. 두 비교는 각각 배치를 모델에 어떻게 보여주는지와 배치의 복원 오차를 어느 공간에서 계산하는지의 영향을 측정한다.

## 합성 이미지에서 복원한 3D 손 자세

3D 손 자세가 필요하면 합성된 HOI 이미지에 기존 단안 손 자세 추정기인 FrankMocap을 적용한다. 저자들은 물체 이미지에서 파지 유형을 고르고 기본 자세를 보정하는 GANHand와 3D 자세를 직접 확산하는 모델을 비교 기준으로 삼았다. GANHand는 HO3Pairs에서 정답 3D 자세로 미세조정했다. 직접 확산 모델은 손 자세 48개 성분에 크기와 위치를 나타내는 3개 성분을 더한 51개 변수를 확산한다. LayoutNet에서 손 프록시를 마스크로 투영하는 자리에 MANO 손 모델을 사용해 자세를 이미지로 렌더링한다.

_Table 3. 물체 이미지에 렌더링한 손 메시를 겹쳐 보여준 3D 자세 사용자 비교. HOI4D에서 400개, EPIC-KITCHEN에서 380개의 응답을 수집했다._

| 방법 | HOI4D 선택률 ↑ (%) | EPIC-KITCHEN 선택률 ↑ (%) |
|---|---:|---:|
| GANHand | 23.8 | 23.53 |
| 3D 자세 확산 | 27.9 | 34.1 |
| 합성 이미지에서 자세 복원 | **48.2** | **42.4** |

두 데이터셋에서 합성 이미지로부터 복원한 자세의 선택률이 가장 높았다. 정성 비교에서 GANHand는 파지 유형을 잘못 고르면 자세도 어긋났고, 직접 자세 확산은 관절이 지나치게 꺾인 예를 보였다. 제안 모델은 왼손과 오른손을 모두 생성했으며, 저자들은 이를 접근 방향과 어느 쪽 손을 쓰는지 사이의 관계를 학습한 결과로 설명한다.

![직접 예측한 손 자세와 합성 이미지에서 복원한 손 자세의 시각적 비교](/assets/img/posts/affordance-diffusion-synthesizing-hand-object-in/figure5.jpg){: w="800" }
_그림 5. 왼쪽의 HOI4D와 오른쪽의 EPIC-KITCHEN에서 각 방법의 손 메시를 물체 이미지에 겹쳐 비교한다._

사용자 비교는 화면에 렌더링한 손 자세의 시각적 개연성을 평가한다. 손과 물체의 충돌이나 파지 힘의 안정성을 판단하려면 별도의 물리 검증이 필요하다. 저자들은 합성 이미지의 품질과 복원한 3D 자세가 그 이미지와 얼마나 일치하는지에도 개선 여지가 있다고 밝힌다.

## 프록시 편집과 위치·크기 유도

LayoutNet은 물체 이미지를 조건으로 학습한다. 테스트 시 위치 $(x,y)$나 손 크기를 지정하면, 역확산의 각 단계가 끝날 때 해당 성분을 그 단계의 노이즈 수준에 맞춘 조건값으로 덮어써 재학습 없이 배치를 유도한다. 프록시의 위치와 방향을 점진적으로 편집한 머그 예시에서는 접근 방향이 오른쪽에서 왼쪽으로 바뀌면서 손잡이를 집는 모양이 몸통을 넓게 감싸는 모양으로 변했다.

![배치 위치와 방향의 보간에 따른 손–물체 상호작용 합성 결과](/assets/img/posts/affordance-diffusion-synthesizing-hand-object-in/figure6.jpg){: w="700" }
_그림 6. 각 예시에서 위 행은 보간한 레이아웃, 아래 행은 그 레이아웃을 조건으로 합성한 이미지다._

접촉 히트맵이 주어지면 그 분포에서 점을 뽑아 LayoutNet의 위치 조건으로 사용한다. LayoutNet은 그 위치에 맞는 나머지 배치 변수를 샘플링하고, ContentNet은 배치에 맞는 상호작용 이미지를 합성한다.

![히트맵에서 뽑은 위치로 배치와 HOI 이미지를 생성하고 3D 손 자세를 복원하는 예](/assets/img/posts/affordance-diffusion-synthesizing-hand-object-in/figure7.jpg){: w="700" }
_그림 7. 히트맵에서 뽑은 위치를 빨간 점으로 표시했다. 오른쪽 세 열은 그 위치에 맞춰 생성한 배치, 합성 이미지, 복원한 손 자세다._

여러 물체가 있는 장면에서는 공통 손 크기를 정하고 각 물체 크롭에서의 상대 크기로 환산해 LayoutNet의 조건에 넣는다. 크롭 크기를 기준으로 한 이 환산은 물체들이 카메라에서 비슷한 깊이에 있다는 가정에 의존한다. 각 물체의 상호작용을 따로 합성한 뒤 복원한 손 메시를 원래 장면에 옮긴다.

![서로 다른 물체의 크롭에서 복원한 손 메시를 원래 장면에 배치한 결과](/assets/img/posts/affordance-diffusion-synthesizing-hand-object-in/figure8.jpg){: w="700" }
_그림 8. 여러 물체의 파지 후보를 같은 장면에 표시한 결과다._

## 새 물체 범주에서 비교한 32개 샘플 미세조정

저자들은 HOI4D의 새 범주인 양동이, 가위, 스테이플러에서 32개 학습 샘플을 쓰는 미세조정 설정을 비교하고, 새 인스턴스에서 평가했다. 제안 모델의 LayoutNet과 ContentNet은 HOI4D 기반 HOI 체크포인트에서 시작했고, 비교 모델은 대규모 이미지 데이터에서 인페인팅으로 사전학습한 모델에서 시작했다.

_Table 4. 새 범주로 미세조정한 뒤의 접촉 재현율(%)._

| 초기화 | 양동이 | 가위 | 스테이플러 | 평균 |
|---|---:|---:|---:|---:|
| HOI 사전학습 사용 | **92.0** | **95.0** | **70.0** | **85.7** |
| 일반 인페인팅 사전학습에서 시작 | 90.0 | 68.8 | 34.0 | 64.3 |

양동이에서는 두 설정의 접촉 재현율이 비슷했다. HOI 사전학습을 사용한 설정의 개선 폭은 가위와 스테이플러에서 더 컸다.
