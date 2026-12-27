---
title: "SceneCompleter: Dense 3D Scene Completion for Generative Novel View Synthesis"
seo_title: "SceneCompleter 논문 리뷰: 새 시점 합성을 위한 3D 장면 완성"
date: 2026-11-25 16:14:11 +0900
permalink: /posts/scenecompleter-dense-3d-scene-completion-for-gen/
categories:
  - AI
  - Paper Review
tags: [paper-review, novel-view-synthesis, latent-diffusion, depth-estimation, scene-completion]
description: "SceneCompleter는 목표 시점에 투영한 부분 RGB와 깊이를 조건으로 두 정보를 함께 생성한다. 예측 깊이를 기존 장면에 정합하는 과정과, 깊이 단서 및 장면 임베딩이 새 시점 합성에 미치는 영향을 살펴본다."
related: [difix3d-improving-3d-reconstructions-with-single, rgb2point-3d-point-cloud-generation-from-single]
paper:
  authors: "Weiliang Chen, Jiayi Bi, Yuanhui Huang, Wenzhao Zheng, Yueqi Duan"
  venue: "arXiv 2025"
  institutions: ["Tsinghua University"]
  arxiv: "https://arxiv.org/abs/2506.10981v1"
---

## 강당 의자의 팔걸이가 주는 기하 단서

새 시점 합성(novel view synthesis, NVS)은 소수의 입력 영상으로 장면의 외관 $A$와 기하 $G$를 추론하고, 지정된 카메라 자세에서 보이는 영상을 생성하는 문제다. 장면별 최적화 방식은 여러 시점에서 촬영한 영상으로 3D 표현을 맞춘다. 회귀 방식은 학습된 장면 사전 지식으로 희소 입력에서 3D 표현을 직접 예측해 인접 시점의 보간을 빠르게 처리한다. 입력이 한 장이면 여러 장면 구조가 같은 관측과 양립하며, 카메라가 크게 움직일수록 기준 영상에 보이지 않던 표면까지 추론해야 한다.

ViewCrafter와 ReconX는 입력을 목표 시점으로 투영해 카메라 움직임의 척도를 반영한 다음, 비디오 생성 모델로 빠진 RGB를 채운다. 원문 Figure 1의 강당 예에서 의자 팔걸이는 등받이보다 적은 픽셀을 차지한다. 저자들은 생성 모델이 등받이를 매끄럽게 이어 그리는 과정에서 의자의 3D 형태를 드러내는 팔걸이를 놓칠 수 있다고 설명한다. SceneCompleter는 투영 깊이도 조건으로 사용하고 RGB와 깊이를 함께 예측한다. 합성한 깊이를 기존 기하에 맞추면 새로 생성한 표면을 점지도(pointmap)에 추가하고 다음 시점으로 투영할 수 있다. [논문 프로젝트 페이지](https://chen-wl20.github.io/SceneCompleter/)

## 점지도를 목표 카메라의 RGB와 깊이로 투영하기

Dust3R는 시각적 내용이 겹치는 입력 영상 쌍의 점지도를 추정하고, 전역 정합으로 공통 장면 기하를 구성한다. 점지도를 생성 모델에 직접 주면 3D 좌표계의 차이와 RGB 픽셀과의 대응을 함께 다뤄야 한다. SceneCompleter는 점지도를 목표 카메라에 투영해 RGB와 깊이를 같은 영상 격자에 놓는다. 모델은 관측된 색과 기하를 픽셀 위치별로 대응시킬 수 있다.

목표 카메라 $i$의 내부 파라미터를 $K_i$, 회전과 이동을 각각 $R_i$, $T_i$로 둔다. 식 (1)에서 $\mathbf{X}_i$는 점지도의 한 점을 동차좌표로 표현한 것이며, $\mathbf{p}_i$는 동차좌표를 픽셀 좌표로 나누기 전의 투영 벡터다. 논문은 그 $z$ 성분의 역수를 깊이 단서로 정의한다.

$$
\mathbf{p}_i=K_i[R_i\mid T_i]\mathbf{X}_i.
\tag{1}
$$

$$
d=\frac{1}{p_i^z}.
\tag{2}
$$

투영 결과는 목표 시점의 부분 영상 $I_p$와 부분 깊이 $d_p$다. 유효 마스크(valid mask)는 관측된 점이 투영된 위치를 표시한다. 확산 모델은 이 마스크를 바탕으로 보완할 영역을 구분한다. 기하 정합 단계에서도 깊이 마스크를 사용해 같은 픽셀의 투영 깊이와 예측 깊이를 비교한다.

![기준 영상의 점지도 투영, RGB·깊이 이중 스트림 확산, 장면 임베더와 정합 갱신을 연결한 구조도](/assets/img/posts/scenecompleter-dense-3d-scene-completion-for-gen/figure2.jpg){: w="800" }
_그림 2. 목표 시점의 투영 결과가 픽셀 단위 조건을 제공하고, 기준 영상에서 얻은 장면 임베딩이 전역 문맥을 제공한다._

## 사전학습 VAE로 RGB와 깊이를 같은 확산 과정에 넣기

SceneCompleter는 Stable Diffusion 2의 변분 오토인코더(variational autoencoder, VAE)를 미세조정 없이 사용한다. RGB와 깊이는 가중치를 공유하는 두 경로에서 각각 인코딩하고 디코딩한다. 깊이 맵은 같은 값을 세 채널에 복제해 사전학습 VAE의 입력 형식에 맞추고, 수치 범위는 Marigold에서 사용한 백분위수 정규화로 조정한다.

깊이 맵 $d$의 2번째와 98번째 백분위수를 각각 $d_2$, $d_{98}$이라 하면, 정규화된 깊이 $d_n$은 다음과 같다.

$$
d_n=2\left(\frac{d-d_2}{d_{98}-d_2}-0.5\right).
\tag{3}
$$

두 백분위수가 서로 다를 때 식 (3)에 $d_2$와 $d_{98}$을 대입하면 각각 $-1$과 $1$이 된다. 백분위수 밖의 값은 식의 선형 변환에 따라 이 범위를 벗어난다. 깊이와 두 백분위수에 같은 양의 배율과 오프셋을 적용하면 각 차에서 오프셋이 사라지고, 분자와 분모의 배율이 상쇄된다.

공유 인코더 $\mathcal{E}$와 디코더 $\mathcal{D}$는 정규화한 깊이와 RGB 영상 $I$를 각각 잠재 코드 $z_d$와 $z_i$로 변환하고, 복원값 $\hat d$와 $\hat I$를 얻는다. 여기서 $z_i$의 아래첨자는 영상 경로를 가리킨다.

$$
z_d=\mathcal{E}(d_n), \qquad \hat d=\mathcal{D}(z_d).
\tag{4}
$$

$$
z_i=\mathcal{E}(I), \qquad \hat I=\mathcal{D}(z_i).
\tag{5}
$$

학습에서는 목표 RGB와 깊이의 잠재 코드를 이어 붙여 $z_0$를 만든다. 전체 확산 단계 수를 $T$, 단계별 분산 스케줄을 $\{\beta_1,\ldots,\beta_T\}$라 두면, $t\in\{1,\ldots,T\}$에서의 누적 계수는 $\hat\alpha_t=\prod_{s=1}^{t}(1-\beta_s)$다. $\epsilon$은 표준 가우시안 잡음이다.

$$
z_t=\sqrt{\hat\alpha_t}\,z_0+\sqrt{1-\hat\alpha_t}\,\epsilon.
\tag{6}
$$

식 (6)의 두 계수는 확산 단계 $t$에서 RGB·깊이 신호와 잡음에 각각 곱해진다. 기하·외관 이중 스트림 U-Net의 조건 $z_c$는 부분 영상과 깊이의 잠재 코드 $z_{i,p}$, $z_{d,p}$ 및 잠재 해상도로 보간한 유효 마스크 $z_{i,m}$, $z_{d,m}$를 결합한 것이다. 마스크는 투영 단서가 유효한 위치를 알려 주며, 학습 목표는 주입한 잡음과 U-Net이 예측한 잡음 사이의 제곱 오차를 줄이는 것이다. §3.3은 부분 잠재 코드를 잡음이 섞인 $z_t$에 이어 붙인다고 설명한다. 식 (7)은 잡음 예측기의 인자에 $z_0$을, 기댓값의 아래첨자에 $d_0$을 적는다. 이 표기만으로 잡음 예측기의 정확한 입력과 $d_0$의 역할을 확정하기 어렵다.

## 투영에서 사라진 문맥을 기준 영상에서 가져오기

카메라가 크게 움직이면 기준 영상에서 목표 시점으로 투영되는 영역이 줄어들 수 있다. 장면 임베더(Scene Embedder)는 기준 영상 전체에서 생성에 필요한 단서를 가져온다. 사전학습된 CLIP 이미지 인코더에서 기준 영상 특징 $f_{\mathrm{ref}}$를 얻고, 학습 가능한 임베딩 $f_{\mathrm{emb}}$에서 만든 쿼리로 교차 어텐션(cross-attention)을 계산한다.

$$
f_{\mathrm{scene}}
=
\operatorname{CrossAttn}
\left(
W_q(f_{\mathrm{emb}}),
W_k(f_{\mathrm{ref}}),
W_v(f_{\mathrm{ref}})
\right).
\tag{8}
$$

$W_q$, $W_k$, $W_v$는 각각 쿼리, 키, 값으로 변환하는 사영이다. U-Net은 교차 어텐션에서 이 장면 조건 $f_{\mathrm{scene}}$을 사용한다. 목표 시점의 투영 단서가 관측된 표면의 위치를 제약하는 동안, 장면 임베딩은 빈 영역을 보완하는 데 쓸 기준 영상의 문맥을 전달한다.

## 공통으로 보이는 픽셀에서 예측 깊이 정합하기

백분위수 정규화로 깊이의 스케일과 오프셋이 달라지므로, 생성한 깊이를 기존 점지도에 합치려면 척도를 맞춰야 한다. SceneCompleter는 부분 깊이의 유효 마스크 $M_{d_p}$로 대응 픽셀을 고르고, 그 위치의 투영 깊이 $d_p$와 예측 깊이 $\hat d_p$를 비교해 최소제곱으로 스케일과 오프셋을 추정한다. 회귀 입력으로 쓰는 깊이가 유효 영역 전체에서 일정하면 두 계수를 별도로 식별할 수 없다. 원문의 식 (9)는 투영 깊이에서 예측 깊이로 가는 변환을 적합하고, 식 (10)은 그 계수를 예측 깊이에 적용한다. 이 두 표기만으로는 예측 깊이를 원래 척도로 되돌리는 데 쓰인 변환을 확정하기 어렵다.

식 (11)은 동차 픽셀 좌표에 $K_i^{-1}$을 적용해 얻은 광선에 정합 깊이 $\hat d_{\mathrm{aligned}}$를 곱한다. 식 (1)의 투영 관계에서 동차 픽셀 좌표를 $\mathbf{p}_i/p_i^z$로 두면 광선에 필요한 배율은 $p_i^z$다. 정합 값이 식 (2)의 역깊이 표현을 유지한다면 그 역수를 취해야 한다. 식 (2)의 역깊이와 식 (11)의 정합 깊이 사이의 변환은 §3.5의 표기만으로 확정하기 어렵다.

정합과 역투영을 마친 새 영역은 기존 장면에 추가되며, 갱신된 장면은 다음 시점의 투영에 쓰인다. 원문 Figure 5는 단일 영상에서 시작해 장면을 반복해서 보완한 예를 보여 준다. 다섯 장면 각각에서 초기 상태 $T_0$와 보완 단계 $T_1$, $T_2$, $T_n$을 위에서 아래로 비교하며, 저자들은 (d)를 카메라 회전의 예로 제시한다.

## 영상 품질과 카메라 회전 오차의 순위가 갈리는 경우

학습에는 DL3DV-10K와 RealEstate-10K를 사용했다. 장면에서 프레임 다섯 장을 무작위로 샘플링하고, 프레임 간격으로 1, 2, 4, 8을 사용해 다양한 시점 차이를 만든다. Dust3R로 다섯 프레임의 깊이, 카메라 자세, 내부 파라미터를 추정한다. 다섯 프레임 중 하나를 무작위로 골라 현재 프레임의 시점으로 투영한 결과를 입력으로, 현재 프레임을 목표로 삼는다. 흐림에 대응하기 위해 현재 프레임 자체를 투영하는 경우도 포함했다. 학습은 50,000회 반복, 유효 배치 크기 32, 학습률 $3\times10^{-5}$로 진행했다.

제로샷 평가는 두 학습 데이터셋의 테스트 분할과 분포 밖 데이터셋인 Tanks-and-Temples, Co3D에서 수행했다. 비교군은 Dust3R, MotionCtrl, ViewCrafter다. 영상 품질 지표는 LPIPS, PSNR, SSIM이며, 기하 일관성을 평가하는 데는 생성 결과에서 추정한 카메라 자세와 정답 자세의 차이를 사용한다. $i=1,\dots,n$은 비교하는 자세 쌍의 인덱스이며, $\mathrm{gen}$과 $\mathrm{gt}$는 각각 추정값과 정답을 뜻한다.

$$
R_{\mathrm{dist}}
=\sum_{i=1}^{n}\arccos\left(
\frac{\operatorname{tr}\left(R_{\mathrm{gen}}^i(R_{\mathrm{gt}}^i)^\top\right)-1}{2}
\right).
\tag{12}
$$

$$
T_{\mathrm{dist}}
=\sum_{i=1}^{n}\left\|T_{\mathrm{gt}}^i-T_{\mathrm{gen}}^i\right\|_2.
\tag{13}
$$

$R_{\mathrm{dist}}$는 각 자세 쌍에서 회전 행렬로 구한 상대 회전각을 합산하고, $T_{\mathrm{dist}}$는 이동 벡터 사이의 유클리드 거리를 합산한다. 두 지표가 측정하는 범위는 카메라 자세 정확도다. 가려진 표면의 완성 결과는 원문 Figure 5의 반복 생성 사례에서 정성적으로 제시한다.

Table 1의 hard set에서 목표 시점으로 투영한 뒤 생성하는 두 방법을 비교했다. 각 칸은 **SceneCompleter / ViewCrafter** 순서다.

| 데이터셋 | LPIPS ↓ | PSNR ↑ | SSIM ↑ | $R_{\mathrm{dist}}$ ↓ | $T_{\mathrm{dist}}$ ↓ |
|---|---:|---:|---:|---:|---:|
| Tanks-and-Temples | 0.247 / 0.273 | 19.80 / 18.50 | 0.555 / 0.554 | 0.496 / 0.514 | 1.037 / 1.200 |
| RealEstate-10K | 0.118 / 0.161 | 25.94 / 22.01 | 0.868 / 0.802 | 0.031 / 0.030 | 0.143 / 0.149 |
| DL3DV-10K | 0.271 / 0.426 | 21.25 / 18.49 | 0.660 / 0.472 | 0.368 / 0.821 | 0.640 / 0.951 |
| Co3D | 0.374 / 0.548 | 15.07 / 14.54 | 0.306 / 0.121 | 2.330 / 2.610 | 0.607 / 0.968 |

Table 1의 easy와 hard를 합친 여덟 조건에서 SceneCompleter는 비교한 네 방법 중 모두 가장 높은 PSNR과 SSIM, 가장 낮은 $T_{\mathrm{dist}}$를 기록했다. RealEstate-10K의 두 분할에서는 MotionCtrl의 LPIPS가 더 낮다. Easy와 hard 순서로 SceneCompleter는 0.121과 0.118, MotionCtrl은 0.102와 0.117이다. 회전 오차에서는 ViewCrafter가 RealEstate-10K의 두 분할에서 앞서고, Co3D easy에서는 Dust3R가 0.163으로 SceneCompleter의 0.168보다 낮다. 저자들은 생성된 세부 구조가 카메라 자세 오차 계산에 영향을 줄 가능성을 든다.

정성 비교에서 논문은 Dust3R로는 채우지 못한 영역, MotionCtrl에서 목표보다 작게 나타난 시점 변화, ViewCrafter에서 다른 시점과 맞지 않는 구조를 예로 든다. ViewCrafter가 탁자 위에 와인병을 추가한 사례는 한 프레임에서 그럴듯한 사물도 다른 시점에서 관측한 배치와 어긋날 수 있음을 보여 준다.

![네 데이터셋에서 입력 영상, 세 비교군, SceneCompleter, 정답 영상을 나란히 놓은 결과](/assets/img/posts/scenecompleter-dense-3d-scene-completion-for-gen/figure3.jpg){: w="800" }
_그림 3. 목표 시점에서 빠진 영역을 채운 결과와 정답 영상의 물체 배치를 비교한다. 아래에서 두 번째 행의 ViewCrafter 결과에는 탁자 위 와인병이 추가됐다._

## 깊이 단서와 장면 임베딩을 뺐을 때 남는 오류

Table 2는 테스트 세트에서 깊이 유도를 제거한 `w/o depth`, 장면 임베더를 제거한 `w/o SE`, 두 구성 요소를 모두 사용한 `Full`을 비교한다.

| 데이터셋 | 구성 | LPIPS ↓ | PSNR ↑ | SSIM ↑ | $R_{\mathrm{dist}}$ ↓ | $T_{\mathrm{dist}}$ ↓ |
|---|---|---:|---:|---:|---:|---:|
| Tanks-and-Temples | w/o depth | 0.727 | 18.82 | 0.431 | 2.805 | 0.920 |
| Tanks-and-Temples | w/o SE | 0.305 | 21.66 | 0.798 | 2.802 | 0.896 |
| Tanks-and-Temples | Full | 0.275 | 23.19 | 0.826 | 2.790 | 0.752 |
| RealEstate-10K | w/o depth | 0.726 | 10.92 | 0.224 | 0.592 | 1.246 |
| RealEstate-10K | w/o SE | 0.404 | 15.44 | 0.484 | 0.373 | 1.000 |
| RealEstate-10K | Full | 0.391 | 15.56 | 0.510 | 0.369 | 0.752 |
| DL3DV-10K | w/o depth | 0.810 | 14.83 | 0.128 | 1.993 | 0.960 |
| DL3DV-10K | w/o SE | 0.459 | 18.28 | 0.456 | 2.086 | 0.948 |
| DL3DV-10K | Full | 0.387 | 19.97 | 0.506 | 1.785 | 0.824 |
| Co3D | w/o depth | 0.586 | 18.20 | 0.277 | 0.387 | 0.794 |
| Co3D | w/o SE | 0.341 | 18.18 | 0.373 | 0.111 | 0.287 |
| Co3D | Full | 0.328 | 19.11 | 0.420 | 0.101 | 0.287 |

네 데이터셋 모두에서 깊이 유도를 제거했을 때 장면 임베더를 제거했을 때보다 LPIPS가 더 많이 오르고 SSIM이 더 많이 떨어진다. DL3DV-10K의 회전 오차는 장면 임베더를 제거했을 때 더 크게 증가한다. Co3D의 이동 오차는 장면 임베더를 제거해도 표의 정밀도에서 전체 모델과 같은 0.287이다.

Figure 4의 `w/o Depth` 행에는 평면에 잡음이 남고 가구 앞의 빈 영역에 그림자가 떠 보이는 사례가 있다. `w/o Image` 행에서는 보의 날카로운 모서리가 흐려지고 자전거의 구조가 흐트러진다. 저자들은 이런 세부 구조를 보존하는 데 장면 임베더가 제공하는 전역 문맥이 도움이 된다고 설명한다.

![깊이와 영상 조건을 제거한 행에서 전체 모델 및 정답과 표면과 사물의 형태를 비교한 결과](/assets/img/posts/scenecompleter-dense-3d-scene-completion-for-gen/figure4.jpg){: w="750" }
_그림 4. 같은 장면에서 입력, 가려진 영역이 있는 투영, 두 제거 조건, 전체 모델, 정답을 위에서 아래로 비교한다._
