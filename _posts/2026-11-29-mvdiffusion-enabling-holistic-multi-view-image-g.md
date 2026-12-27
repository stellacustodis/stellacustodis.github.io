---
title: "MVDiffusion: Enabling Holistic Multi-view Image Generation with Correspondence-Aware Diffusion"
seo_title: "MVDiffusion 논문 리뷰: 픽셀 대응으로 일관된 다중 시점 생성"
date: 2026-11-29 01:23:45 +0900
permalink: /posts/mvdiffusion-enabling-holistic-multi-view-image-g/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, multi-view, panorama, attention]
description: "MVDiffusion은 카메라 기하로 얻은 픽셀 대응을 이용해 디노이징 중 여러 뷰의 특징을 교환한다. 파노라마 생성과 깊이 조건 RGB 생성에서 대응 인식 어텐션의 구조와 뷰 일관성 평가를 살펴본다."
related: [ldm, multidiffusion, ddim]
paper:
  authors: "Shitao Tang, Fuyang Zhang, Jiacheng Chen, Peng Wang, Yasutaka Furukawa"
  venue: "NeurIPS 2023"
  presentation: "Spotlight"
  institutions: ["Simon Fraser University", "ByteDance"]
  url: "https://mvdiffusion.github.io/"
---

## 여덟 투시 뷰를 같은 단계에서 디노이징한다

여러 시점에서 같은 공간을 생성하려면 각 이미지의 품질과 겹치는 영역의 일관성을 함께 맞춰야 한다. SceneScape와 Text2Room 계열의 순차 생성은 앞에서 만든 이미지를 다음 시점으로 워핑(warping)하고 빈 곳을 인페인팅(inpainting)한다. 앞쪽 뷰의 오류가 이후 생성의 조건에 들어가므로 시퀀스를 따라 누적될 수 있다. 360도 파노라마에서는 마지막 뷰와 첫 뷰가 만나는 접합부까지 맞아야 한다.

[MultiDiffusion](/posts/multidiffusion/)과 DiffCollage는 카메라 투영 모델 없이 360도 이미지를 합성한다. MVDiffusion은 카메라 투영으로 파노라마를 이루는 투시 뷰 사이의 픽셀 대응(pixel correspondence)을 정한다. 첫 뷰와 마지막 뷰가 겹치는 영역도 이 대응으로 연결된다. [MVDiffusion 프로젝트 페이지](https://mvdiffusion.github.io/)

파노라마 생성 모듈은 같은 카메라 중심에서 방향을 45°씩 바꾼 여덟 뷰를 사용한다. 각 뷰의 수평 시야각은 90°이고, 인접 뷰는 45°를 공유한다. 모델은 뷰별 프롬프트를 조건으로 여덟 장의 $512 \times 512$ 투시 이미지를 생성한다. 뷰별 U-Net 분기는 가중치를 공유하며, 각 U-Net 블록의 마지막 ResNet 블록 뒤에 삽입된 대응 인식 어텐션(correspondence-aware attention, CAA)이 디노이징 도중 분기 사이에서 특징을 전달한다.

![가중치를 공유하는 U-Net 분기와 뷰 사이에 삽입된 CAA](/assets/img/posts/mvdiffusion-enabling-holistic-multi-view-image-g/figure2.png){: w="800" }
_그림 2. 각 분기가 한 뷰를 처리하고, CAA가 카메라 대응으로 연결된 위치의 특징을 모은다._

기반 모델인 [잠재 확산 모델](/posts/ldm/)(latent diffusion model, LDM)은 $x \in \mathbb{R}^{H \times W \times 3}$을 변분 오토인코더(variational autoencoder, VAE)의 인코더 $\mathcal E$로 압축해 $Z=\mathcal E(x) \in \mathbb{R}^{h \times w \times c}$를 얻는다. Stable Diffusion에서 공간 축의 축소율은 $H/h=W/w=8$이다. $Z_t$는 확산 단계 $t$에서 노이즈가 섞인 잠재 표현이고, $y$는 프롬프트 등의 조건, $\tau_\theta(y)$는 그 인코딩이다. 식 (1)은 $t$를 $1$부터 $T$까지 균등하게 뽑아 노이즈 $\epsilon$과 U-Net의 예측 $\epsilon_\theta$ 사이의 제곱 오차의 기댓값을 최소화한다.

$$
L_{\mathrm{LDM}}
:=
\mathbb{E}_{\mathcal E(x),\,y,\,\epsilon\sim\mathcal N(0,1),\,t}
\left[
\left\|\epsilon-\epsilon_\theta(Z_t,t,\tau_\theta(y))\right\|_2^2
\right].
$$

MVDiffusion에서도 역확산은 잠재 공간에서 진행한다. 뷰 사이의 특징 교환은 U-Net에서 일어나며, 샘플링이 끝나면 고정된 VAE 디코더가 각 뷰의 잠재 표현을 이미지로 변환한다.

## 대응점 주변의 아홉 후보를 소스 좌표에서 비교한다

한 CAA 블록은 $N$개의 특징 맵을 동시에 받는다. 현재 갱신할 소스 뷰 $i$의 맵을 $F$, 나머지 $N-1$개 타깃 뷰 가운데 뷰 $l$의 맵을 $F^l$이라 하자. 소스 위치 $s$를 타깃 뷰 $l$로 옮긴 대응점이 $t^l$이다. 이 점에 $(d_x,d_y)\in\{-1,0,1\}^2$의 오프셋을 더해 $3\times3$ 이웃 $\mathcal N(t^l)$을 만든다. 대응점이 정수 좌표 사이에 놓일 수 있으므로 각 후보 $t_*^l$의 특징은 쌍선형 보간(bilinear interpolation)으로 읽는다.

후보 $t_*^l$에 대응하는 소스 좌표를 $s_*^l$이라 하면, 식 (3)은 다음과 같다.

$$
\bar F(s)=F(s)+\gamma(0),
\qquad
\bar F^l(t_*^l)=F^l(t_*^l)+\gamma(s_*^l-s).
$$

$\gamma$는 2차원 변위의 가로·세로 성분을 각각 주파수 인코딩한 뒤 이어 붙인다. 소스 토큰에는 변위 0의 인코딩을 더한다. 타깃 토큰에는 후보를 소스 좌표계에 대응시켜 얻은 변위의 인코딩을 더한다. 이웃을 만드는 오프셋은 타깃 좌표에서 정의하고, 위치 인코딩에 쓰는 $s_*^l-s$는 두 위치를 소스 좌표계에 놓고 계산한다.

식 (2)에서 $W_Q\bar F(s)$는 질의(query), $W_K\bar F^l(t_*^l)$는 키(key)다. 두 벡터의 내적을 후보 점수로 삼고, 소프트맥스로 얻은 가중치를 값 투영 $W_V\bar F^l(t_*^l)$에 곱한다. 이렇게 가중한 값들을 합해 소스 위치로 전달할 메시지를 얻는다. 모든 타깃 뷰에 대응점이 있고 각 이웃의 아홉 후보를 사용할 수 있다면, 한 소스 위치에서 점수를 계산할 후보는 $9(N-1)$개다.

파노라마 학습에서는 기존 Stable Diffusion의 가중치를 고정하고 CAA를 학습한다. 저자들은 트랜스포머 블록의 마지막 선형층과 잔차 블록의 마지막 합성곱층을 0으로 초기화해 학습 시작 시 기존 모델의 동작을 보존했다. 식 (4)는 각 뷰에 넣은 노이즈와 예측한 노이즈 사이의 제곱 오차를 합한 뒤 기댓값을 취한다. 입력 잠재 표현 집합의 인덱스를 $j$, 오차를 계산할 출력 분기의 인덱스를 $i$로 구분하면 손실은 다음과 같이 쓸 수 있다.

$$
L_{\mathrm{MVDiffusion}} = \mathbb E\left[
\sum_{i=1}^{N}
\left\|
\epsilon^i -
\epsilon_\theta^i\!\left(
\{Z_t^j\}_{j=1}^{N},\,t,\,\tau_\theta(y)
\right)
\right\|_2^2
\right].
$$

기댓값은 학습 샘플과 조건, 뷰별 표준 가우시안 노이즈 $\epsilon^i$, 확산 단계 $t$에 대해 취한다. 각 분기는 해당 뷰의 노이즈를 예측하며, CAA를 통해 다른 뷰의 특징도 예측에 활용한다.

## 기준 사진 한 장을 나머지 일곱 뷰로 확장한다

사진을 조건으로 쓰는 파노라마 확장에는 Stable Diffusion 인페인팅 모델을 사용한다. 기준 뷰와 생성할 일곱 뷰의 확산 잠재 표현은 모두 표준 가우시안 노이즈로 초기화한다. 이미지 조건으로는 기준 분기에 RGB 사진과 값이 1인 마스크를 붙인 4채널 입력을 주고, 생성 분기에는 검은 RGB 이미지와 값이 0인 마스크를 붙여 준다. 기준 분기는 사진의 내용을 보존하도록 조건을 받고, 다른 분기는 뷰별 프롬프트와 픽셀 대응을 이용해 투시 이미지를 생성한다.

![주방 사진과 텍스트를 조건으로 생성한 파노라마](/assets/img/posts/mvdiffusion-enabling-holistic-multi-view-image-g/figure5.jpg){: w="800" }
_그림 5. 왼쪽의 투시 사진과 위쪽의 텍스트를 조건으로 오른쪽의 파노라마를 생성했다._

## 깊이 재투영으로 키프레임을 연결하고 중간 뷰를 채운다

카메라 중심이 움직이는 장면에서는 깊이와 카메라 자세를 사용해 대응 위치를 구한다. 소스 픽셀을 깊이로 3차원에 역투영(unprojection)한 뒤 타깃 카메라로 재투영하면, 같은 장면 지점이 타깃 뷰의 어느 위치에 대응하는지 계산할 수 있다. 생성 모듈은 깊이 조건 Stable Diffusion과 CAA를 사용해 $192\times256$ 키프레임의 RGB 이미지를 병렬로 생성한다.

보간 모듈은 이미 생성한 두 키프레임 사이의 뷰를 채운다. 키프레임과 중간 프레임의 잠재 표현을 모두 가우시안 노이즈로 초기화한다. 이미지 조건으로는 키프레임 분기에 생성된 RGB와 값이 1인 마스크를 주고, 중간 분기에 검은 RGB와 값이 0인 마스크를 준다. 영 초기화 합성곱(zero convolution)으로 이 조건을 각 U-Net 블록의 특징 크기에 맞춰 블록 입력에 더한다. 마스크가 1인 분기는 조건으로 주어진 키프레임을 재생성하고, 마스크가 0인 분기는 주어진 깊이에 맞춰 중간 이미지를 생성하도록 학습한다.

![양쪽 키프레임의 깊이 및 RGB와 그 사이에 생성된 중간 뷰 네 장](/assets/img/posts/mvdiffusion-enabling-holistic-multi-view-image-g/figure7.jpg){: w="800" }
_그림 7. 양 끝은 키프레임이며 두 번째부터 다섯 번째까지는 보간 결과다. 위쪽은 입력 깊이, 아래쪽은 RGB 이미지다._

깊이 조건 학습은 두 단계로 진행한다. 먼저 ScanNet 투시 이미지로 단일 뷰 U-Net을 식 (1)에 따라 미세조정한다. 그다음 미세조정한 U-Net을 고정하고, 생성 모듈의 CAA와 보간 모듈에 쓰이는 이미지 조건 계층 등 새로 추가된 파라미터를 식 (4)의 다중 뷰 손실로 학습한다. 두 번째 단계에서는 인접 프레임끼리 약 65% 겹치는 연속 키프레임 12장으로 구성한 생성용 데이터와, 연속 키프레임 한 쌍 및 그 사이의 프레임 10장으로 구성한 보간용 데이터를 1대 1로 샘플링한다.

## Matterport3D의 이미지 품질과 360도 접합부

파노라마 실험에는 Matterport3D의 실내 파노라마 10,912장을 사용했다. 그중 9,820장은 학습, 1,092장은 평가에 배정했다. 비교군은 파노라마를 직접 생성하는 Text2Light와 SD (Pano), 투시 뷰를 순차적으로 워핑하고 채우는 인페인팅 방식이다. 같은 평가 세트에서 투시 이미지를 뷰별로 생성하는 SD (Perspective)도 단일 뷰 참고값으로 제시했다. FID(Fréchet Inception Distance)는 실제 이미지와 생성 이미지의 특징 분포 차이를 나타낸다. IS(Inception Score)는 생성 이미지의 다양성과 분류 예측을 바탕으로 하고, CS(CLIP Score)는 텍스트와 이미지의 유사도를 측정한다.

_표 1. Matterport3D 파노라마 생성의 이미지 품질 평가._

| 방법 | FID ↓ | IS ↑ | CS ↑ |
|---|---:|---:|---:|
| Inpainting | 42.13 | 7.08 | 29.05 |
| Text2Light | 48.71 | 5.41 | 25.98 |
| SD (Pano) | 23.02 | 6.58 | 28.63 |
| SD (Perspective) | 25.59 | 7.29 | 30.25 |
| MVDiffusion | 21.44 | 7.32 | 30.04 |

MVDiffusion은 파노라마 생성 방법 중 FID, IS, CS에서 가장 좋은 값을 얻었다. 단일 뷰 참고값을 포함하면 CS는 SD (Perspective)가 30.25로 가장 높다. 정성 비교에서 저자들은 Text2Light와 SD (Pano)의 좌우 접합부에서 불연속을, 순차 인페인팅 결과에서 뷰를 따라 화풍이 달라지는 사례를 보고했다.

![파노라마 생성 방법별 결과와 좌우 경계 접합부](/assets/img/posts/mvdiffusion-enabling-holistic-multi-view-image-g/figure3.jpg){: w="800" }
_그림 3. 빨간 상자는 파노라마의 좌우 끝을 이어 붙였을 때 만나는 영역이다._

저자들은 Matterport3D 실내 장면으로 학습한 모델에 실외 프롬프트를 주어 파노라마를 생성한 사례도 제시했다.

![실내 데이터로 학습한 모델이 생성한 눈 덮인 산맥 파노라마](/assets/img/posts/mvdiffusion-enabling-holistic-multi-view-image-g/figure4.jpg){: w="800" }
_그림 4. 실외 프롬프트로 생성한 투시 뷰를 이어 붙인 파노라마다._

## ScanNet의 깊이 조건 RGB 생성과 메시 융합

ScanNet 정량 평가는 테스트 장면에서 고른 서로 겹치지 않는 시퀀스 590개를 사용했다. 각 시퀀스는 이미지 12장으로 구성된다. 비교군인 RePaint와 깊이 조건 ControlNet은 이미 생성한 이미지를 현재 프레임으로 워핑하고, 빈 영역을 각 방식의 인페인팅으로 채운다.

_표 2. ScanNet 다중 뷰 깊이 조건 생성의 이미지 품질 평가._

| 방법 | FID ↓ | IS ↑ | CS ↑ |
|---|---:|---:|---:|
| RePaint | 70.05 | 7.15 | 26.98 |
| ControlNet | 43.67 | 7.23 | 28.14 |
| MVDiffusion | **23.10** | **7.27** | **29.03** |

표 2에서 MVDiffusion의 FID는 23.10으로, 두 순차 생성 비교군 중 FID가 더 낮은 ControlNet의 43.67보다 낮았다. 논문 그림 6의 정성 예시에서는 RePaint의 출력이 시퀀스를 따라 흐려졌고, 깊이 조건 ControlNet은 카메라 움직임이 큰 경우 장면에 어울리지 않는 내용을 생성했다.

메시 시각화에서는 키프레임을 생성하고 중간 뷰를 채운 뒤, 생성한 RGB와 입력 깊이를 카메라 자세에 맞춰 TSDF 융합(truncated signed distance function fusion)으로 결합한다. 생성한 RGB가 메시의 표면 색과 질감을 제공한다.

![생성한 RGB와 입력 깊이를 융합한 장면 메시 다섯 개](/assets/img/posts/mvdiffusion-enabling-holistic-multi-view-image-g/figure8.jpg){: w="800" }
_그림 8. 여러 시점의 RGB와 입력 깊이를 융합해 구성한 텍스처 메시다._

## 두 뷰가 공유하는 픽셀에서 일관성을 측정한다

논문은 겹치는 영역의 피크 신호 대 잡음비(peak signal-to-noise ratio, PSNR)로 뷰 일관성을 측정한다. 파노라마에서는 시야 방향이 서로 45° 어긋난 두 뷰를 $1024\times1024$로 맞추고 모든 중첩 픽셀을 사용한다. 파노라마 비율은 생성 이미지의 중첩 PSNR을 실제 이미지의 중첩 PSNR로 나눈 값이다. 깊이 조건 생성에서는 연속 프레임 쌍을 $192\times256$으로 맞추고 깊이 오차가 $0.5\,\mathrm{m}$를 초과하는 픽셀을 제외한 뒤, 남은 중첩 픽셀에서 PSNR을 계산한다.

_표 3 발췌. 두 과제의 중첩 PSNR과 파노라마 비율._

| 방법 | 파노라마 PSNR ↑ | 파노라마 비율 ↑ | 깊이 조건 PSNR ↑ |
|---|---:|---:|---:|
| 실제 이미지 | 37.7 | 1.00 | 21.41 |
| SD (Perspective) | 10.6 | 0.28 | 11.20 |
| MVDiffusion | 25.4 | 0.67 | 17.41 |

카메라 대응을 사용하는 MVDiffusion은 CAA 없이 시점을 따로 생성하는 SD (Perspective)보다 두 과제 모두에서 높은 중첩 PSNR을 얻었다. 이 비교에서 바꾼 조건은 CAA의 사용 여부다. 이웃 크기와 상대 위치 인코딩의 개별 기여를 보려면 각 요소를 따로 바꾼 비교가 필요하다.

## 병렬 디노이징의 스텝 수와 메모리 제약

저자들은 파노라마 모델을 RTX A6000 GPU 4장에서 $512\times512$ 투시 이미지로 10에포크 학습했다. 추론에서는 [DDIM](/posts/ddim/)으로 여덟 뷰를 50스텝 동안 병렬 디노이징했다. 저자들은 고품질 이미지를 얻는 데 최소 50스텝이 필요했다고 보고한다. 각 스텝은 여러 뷰의 잠재 표현과 중간 특징을 함께 처리하므로, 긴 가상 투어처럼 많은 뷰를 생성하는 작업에서는 메모리 요구량이 확장을 제약한다. 논문은 비디오 예측과 3D 객체 생성을 후속 적용 방향으로 제시한다.
