---
title: "SpatialCrafter: Unleashing the Imagination of Video Diffusion Models for Scene Reconstruction from Limited Observations"
seo_title: "SpatialCrafter 논문 리뷰: 비디오 확산으로 적은 사진에서 장면 복원"
date: 2026-11-25 17:05:48 +0900
permalink: /posts/spatialcrafter-unleashing-the-imagination-of-vid/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-diffusion, novel-view-synthesis, gaussian-splatting, sparse-view-reconstruction]
description: "SpatialCrafter는 한 장 또는 몇 장의 이미지에서 카메라 궤적을 따라 추가 시점을 생성하고, 비디오 잠재 특징과 단안 깊이, 카메라 광선을 결합해 3D 가우시안을 예측한다. 입력 시점의 겹침과 평가 지표에 따라 재구성 성능이 어떻게 달라지는지 살펴본다."
related: [mamba, difix3d-improving-3d-reconstructions-with-single]
paper:
  authors: "Songchun Zhang, Huiyao Xu, Sitong Guo, Zhongwei Xie, Hujun Bao, Weiwei Xu, Changqing Zou"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["Zhejiang University", "The Hong Kong University of Science and Technology", "Zhejiang Lab"]
---

## 관측이 드문 장면에 추가 시점을 만드는 이유

한 장이나 몇 장의 이미지로 새 시점 합성(novel view synthesis, NVS)을 할 때, 목표 시점에서 입력에 가려졌던 영역이 드러나면 그 외관까지 추정해야 한다. [NeRF](/posts/nerf-representing-scenes-as-neural-radiance-fiel/)와 가우시안 스플래팅(Gaussian splatting)을 장면별로 최적화하는 접근은 여러 시점에서 얻은 조밀한 관측에 의존한다. 정규화로 관측 부족을 보완하는 방법도 장면마다 최적화가 필요하다. 픽셀별 가우시안을 직접 예측하는 순전파(feed-forward) 방식은 장면별 최적화를 생략할 수 있다. 입력끼리 거의 겹치지 않거나 카메라가 관측 범위 바깥으로 이동하면 이 방식으로도 가려진 영역에 아티팩트가 생길 수 있다.

SpatialCrafter는 입력 시점을 바탕으로 탐색 궤적을 정하고, 비디오 확산 모델(video diffusion model)로 그 경로에서 볼 법한 추가 시점을 생성한다. 카메라 조건 인코더는 목표 자세를 전달하고, 에피폴라 어텐션(epipolar attention)은 프레임 사이의 대응 후보에 기하 제약을 건다. 재구성기는 실제 관측 시점과 생성 시점을 함께 사용해 새 시점에서 렌더링할 수 있는 3D 가우시안(3D Gaussian)을 예측한다. [SpatialCrafter 프로젝트 페이지](https://franklinz233.github.io/projects/spatialcrafter/)

![탐색 궤적을 따라 비디오를 생성하고 비디오·깊이·카메라 토큰으로 3D 가우시안을 예측하는 파이프라인](/assets/img/posts/spatialcrafter-unleashing-the-imagination-of-vid/figure2.jpg){: w="800" }
_그림 2. 광선 맵 또는 깊이 워핑 프레임이 비디오 생성에 카메라 조건을 전달한다. 오른쪽의 재구성기는 영상·깊이·카메라 토큰을 결합한다._

## 깊이의 백분위 범위로 카메라 병진을 보정한다

여러 데이터셋으로 카메라 제어를 함께 학습하려면 병진의 수치가 데이터셋마다 어느 정도의 이동을 뜻하는지 맞춰야 한다. 저자들은 데이터셋 사이의 스케일 모호성을 공동 학습에서 성능이 저하되고 큰 카메라 움직임을 생성하기 어려워지는 원인으로 지목한다.

VGGT는 각 프레임의 초기 카메라 외부 파라미터 $P=[R\mid T]$와 깊이 맵 $d_v$를 추정한다. 여기서 $R$은 회전, $T$는 병진이다. Metric3D는 기준이 되는 미터 척도의 깊이 맵 $d_m$을 추정한다. 논문은 두 깊이 맵에서 80번째 백분위수와 20번째 백분위수의 차이 $\operatorname{IPR}_{0.8,0.2}$를 구하고, 다음 비율을 병진에 적용한다.

$$
s=\frac{\operatorname{IPR}_{0.8,0.2}(d_v)}
        {\operatorname{IPR}_{0.8,0.2}(d_m)},
\qquad
P_{\mathrm{scaled}}=[R\mid sT].
$$

두 백분위 범위는 깊이 값의 중앙 구간이 얼마나 넓은지 나타낸다. 비율을 계산하려면 기준 깊이 맵의 백분위 범위가 0보다 커야 한다. 실험에서는 첫 프레임의 카메라를 원점에 두고 나머지 자세를 그에 대한 상대 자세로 표현한다. 상대 좌표계는 자세의 공통 기준을 정하고, 스케일 계수는 병진의 크기를 조정한다.

## 광선 조건과 에피폴라 마스크로 새 시점을 생성한다

카메라 궤적을 표현하는 방식은 두 가지다. 광선 임베딩(ray embedding)은 각 픽셀의 광선 원점 $o\in\mathbb R^3$와 정규화된 방향 $d\in\mathbb R^3$를 $(o\times d,d)\in\mathbb R^6$으로 표현한다. 앞의 세 성분은 원점과 방향의 외적이고, 뒤의 세 성분은 방향이다. 깊이 워핑(depth warping)은 기준 이미지와 사전 학습된 깊이 추정기로 3D 점군을 만든 뒤 목표 카메라에 투영해 조건 프레임을 얻는다.

학습 가능한 조건 인코더는 광선 맵이나 워핑 프레임을 받아 카메라 정보를 비디오 모델에 주입한다. 기준 프레임 하나를 쓰는 식 (1)에서 $z$는 비디오 잠재 표현, $z_t$는 확산 시점 $t$에 잡음이 섞인 잠재 표현, $z_0$는 기준 프레임의 잠재 표현이다. $\phi(C)$는 카메라 조건 $C$의 인코딩이다. 학습에서는 주입한 잡음 $\epsilon$과 모델 $\epsilon_\theta$가 예측한 잡음 사이의 제곱오차를 줄인다.

$$
\mathcal L=\mathbb E_{z,z_0,\epsilon,C,t}
\left[\left\lVert\epsilon-\epsilon_\theta(z_t;z_0,t,\phi(C))\right\rVert_2^2\right].
\tag{1}
$$

목표 자세를 조건으로 줘도 조밀한 어텐션은 서로 다른 프레임의 픽셀을 기하 제약 없이 연결할 수 있다. SpatialCrafter는 프레임 $i$의 픽셀 $p=(u,v)$와 그 동차 좌표 $\tilde p=(u,v,1)^\top$를 사용해 프레임 $k$에서의 에피폴라선 $\ell_{ik}(p)$를 구한다. $K_i,K_k\in\mathbb R^{3\times3}$는 각 프레임의 카메라 내부 파라미터 행렬이고, $E_{ik}$는 두 카메라의 에센셜 행렬(essential matrix)이다. 기본 행렬(fundamental matrix) $F_{ik}\in\mathbb R^{3\times3}$와 에피폴라선의 관계는 다음과 같다.

$$
F_{ik}=K_k^{-\top}E_{ik}K_i^{-1},
\qquad
\ell_{ik}(p)=F_{ik}\tilde p.
$$

직선 계수를 $\ell_{ik}(p)=(a,b,c)^\top$로 쓰면, 프레임 $k$의 이상적인 대응점 $(u_k,v_k)$는 $a u_k+b v_k+c=0$을 만족한다. 논문은 각 후보 픽셀에서 이 직선까지의 거리를 구하고 임계값을 적용해 마스크를 만든다. 마스크는 대응 후보를 직선 주변으로 좁히고, 교차 어텐션(cross-attention)은 그 범위에서 특징을 모은다.

희소 시점 입력에서는 관측 이미지가 제공하는 시작과 끝 프레임을 조건으로 중간을 보간한다. 두 끝 프레임의 잠재 특징은 잡음이 섞인 잠재 표현과 결합하고, 두 [CLIP](/posts/transferable-visual-models-from-natural-language/) 임베딩은 이어 붙여 교차 어텐션에 주입한다. 잡음 예측 모델은 이 두 프레임과 카메라 정보를 조건으로 받는다. 희소 시점 추론에서 입력 이미지의 내부·외부 카메라 파라미터는 VGGT로 추정한다.

## 비디오·광선·깊이 토큰에서 픽셀별 가우시안을 예측한다

생성 프레임 수가 적으면 장면 전체를 덮기 어렵고, 개별 프레임 안에도 품질이 낮은 영역이 생길 수 있다. 저자들은 넓은 실외 장면과 스타일화된 장면에서 생성 영상에 의존하는 재구성이 특히 어렵다고 지적한다. SpatialCrafter의 재구성기는 관측 시점과 생성 시점을 함께 사용하고, 비디오 잠재 특징에 프레임별 단안 깊이(monocular depth)와 카메라 광선을 결합한다.

아래에서 $T$는 시간축, $H,W$는 공간축, $C$는 비디오 잠재 특징의 채널 수다. 깊이 텐서 $D$는 각 RGB 프레임에서 추정한 조밀한 깊이 맵을 모은 것이다. $N$은 패치화(patchification)와 인코딩을 거친 토큰 수이며, $d_z,d_p,d_d$는 영상·광선·깊이 토큰의 채널 수다. $d$는 선형 투영 후의 채널 수다.

```text
비디오 잠재 특징 z   [T, H, W, C] → 공간 패치화      → 영상 토큰 [N, d_z]
카메라 광선 p        [T, H, W, 6] → 3D 패치화        → 광선 토큰 [N, d_p]
단안 깊이 D          [T, H, W, 1] → 깊이 인코더      → 깊이 토큰 [N, d_d]

영상·광선·깊이 토큰 → 채널 연결 → 선형 투영 [N, d]
                    → Mamba·Transformer 블록 → 가우시안 디코더
```

채널 연결에서는 세 토큰열의 길이와 행별 시공간 위치가 맞아야 한다. 영상과 광선에 서로 다른 패치화를 적용하므로, 배열 순서가 어긋나면 한 위치의 시각 특징에 다른 위치의 광선이나 깊이가 붙는다.

[Mamba](/posts/mamba/) 블록은 입력 토큰에서 상태 공간 모델(state space model)의 파라미터를 만들고 토큰열을 양방향으로 스캔한다. 정방향 출력 $y_f$와 역방향 출력 $y_b$를 더한 뒤 마지막 선형 변환을 적용한다. 토큰 수 $N$에 따른 블록 단위 계산량은 Mamba에서 $O(N)$, 조밀한 어텐션에서 $O(N^2)$이다. 혼합 재구성기의 전체 계산량에는 [Transformer](/posts/attention-is-all-you-need/) 블록의 연산도 포함된다.

3D 역합성곱(3D transposed convolution)을 사용하는 디코더는 $G\in\mathbb R^{(T\times H\times W)\times12}$를 출력한다. 픽셀당 12개 값은 RGB 3개, 스케일 3개, 회전 쿼터니언 4개, 불투명도 1개, 광선 거리 1개다. 광선 거리는 해당 픽셀의 광선 위에서 가우시안의 위치를 정하는 데 쓰인다. 모든 프레임에서 예측한 가우시안을 합쳐 장면 표현을 만든다.

학습할 때는 예측된 가우시안을 무작위로 고른 감독 시점에서 렌더링한다. 식 (3)은 픽셀 색의 평균제곱오차 $\mathcal L_{\mathrm{mse}}$, 지각적 차이를 다루는 $\mathcal L_{\mathrm{perc}}$, 깊이 일관성을 유도하는 $\mathcal L_{\mathrm{depth}}$를 조합한다. $\lambda_1,\lambda_2,\lambda_3$는 각 항의 가중치다.

$$
\mathcal L_{\mathrm{recon}}
=\lambda_1\mathcal L_{\mathrm{mse}}
+\lambda_2\mathcal L_{\mathrm{perc}}
+\lambda_3\mathcal L_{\mathrm{depth}}.
\tag{3}
$$

## 카메라 궤적 오차와 생성 프레임 유사도

비디오 생성기는 U-Net 기반 [Stable Video Diffusion](/posts/stable-video-diffusion-scaling-latent-video-diff/)(SVD)에서 출발해 RealEstate10K, ACID, DL3DV-10K에서 학습한다. 첫 단계에서는 프레임 수를 25로 두고 $320\times512$ 해상도로 50,000회 반복한 뒤, $576\times1024$ 해상도로 10,000회 추가 학습한다. 논문은 제안 모델과 변형 모델을 학습하는 데 NVIDIA A800 GPU 16대와 배치 크기 32를 사용했다고 보고한다. 카메라 궤적은 짧은 시간 간격의 매끄러운 움직임에서 시작해, 간격을 선형으로 조정하는 단계와 무작위 간격을 사용하는 단계로 넓힌다. 추론에는 분류기 없는 가이던스(classifier-free guidance)를 적용한 [DDIM](/posts/ddim/) 샘플러를 사용한다.

생성 평가에서 RealEstate10K 영상 500개를 무작위로 골랐다. 각 영상의 첫 프레임은 이미지 조건으로, 이후 3프레임 간격으로 고른 프레임의 카메라 자세는 궤적 조건으로 사용했다. DL3DV-140에서는 클립 500개를 프레임 간격 2로 평가했다. 학습 분포 밖 평가에는 COLMAP으로 구한 자세가 있는 Tanks-and-Temples의 14개 장면에서 시퀀스 100개를 골라 프레임 간격 4를 사용했다.

프레셰 비디오 거리(Fréchet Video Distance, FVD)와 프레셰 인셉션 거리(Fréchet Inception Distance, FID)는 생성 품질을 비교한다. 회전·병진 오차는 생성 영상에서 COLMAP으로 추정한 자세를 첫 프레임 기준으로 정규화해 계산한다. PSNR·SSIM·LPIPS는 앞의 14프레임에서 생성 프레임과 정답 프레임을 비교한다.

| 데이터셋 | 방법 | FVD ↓ | FID ↓ | 회전 오차 ↓ | 병진 오차 ↓ | LPIPS ↓ | PSNR ↑ | SSIM ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RealEstate10K | MotionCtrl | 22.65 | 230.12 | 0.234 | 0.798 | 0.299 | 14.72 | 0.404 |
| RealEstate10K | CameraCtrl | 21.48 | 188.21 | 0.054 | 0.127 | 0.230 | 17.33 | 0.516 |
| RealEstate10K | ViewCrafter | 20.96 | 204.18 | 0.055 | 0.153 | 0.215 | 18.95 | 0.503 |
| RealEstate10K | SpatialCrafter | 18.25 | 183.25 | 0.052 | 0.103 | 0.207 | 19.21 | 0.523 |
| Tanks-and-Temples | MotionCtrl | 30.25 | 290.38 | 0.838 | 1.505 | 0.315 | 14.64 | 0.388 |
| Tanks-and-Temples | CameraCtrl | 24.41 | 244.82 | 0.118 | 0.294 | 0.285 | 15.38 | 0.469 |
| Tanks-and-Temples | ViewCrafter | 22.50 | 231.35 | 0.126 | 0.307 | 0.247 | 16.24 | 0.508 |
| Tanks-and-Temples | SpatialCrafter | 20.17 | 192.52 | 0.097 | 0.175 | 0.228 | 16.12 | 0.501 |
| DL3DV | MotionCtrl | 25.65 | 249.51 | 0.473 | 1.118 | 0.312 | 14.38 | 0.386 |
| DL3DV | CameraCtrl | 22.76 | 233.54 | 0.095 | 0.238 | 0.262 | 16.33 | 0.489 |
| DL3DV | ViewCrafter | 20.59 | 211.24 | 0.093 | 0.244 | 0.242 | 17.12 | 0.521 |
| DL3DV | SpatialCrafter | 18.21 | 171.52 | 0.063 | 0.134 | 0.225 | 17.02 | 0.537 |

논문 표 1의 데이터셋별 방법 비교에서 SpatialCrafter는 세 데이터셋 모두 가장 낮은 FVD·FID, 회전·병진 오차, LPIPS를 기록했다. ViewCrafter는 Tanks-and-Temples의 PSNR·SSIM과 DL3DV의 PSNR에서 가장 높았다.

![카메라 궤적을 조건으로 생성한 비디오의 방법별 비교](/assets/img/posts/spatialcrafter-unleashing-the-imagination-of-vid/figure3.jpg){: w="800" }
_그림 3. 노란 상자로 표시한 난간과 의자 주변에서 카메라가 움직일 때 전경과 배경이 함께 어떻게 변하는지 비교한다._

## RealEstate10K 저중첩 그룹에서 벌어진 PSNR 격차

희소 시점 재구성 평가는 입력으로 3D 장면을 구성한 뒤 새 시점에서 렌더링한 이미지와 정답 이미지를 비교한다. 논문 표 4는 RealEstate10K를 입력 이미지의 겹침 비율이 낮은 그룹과 높은 그룹으로 나눈다. 두 그룹에서 기준선 중 PSNR이 가장 높았던 MVSplat과 비교하면, SpatialCrafter의 PSNR은 저중첩 그룹에서 2.161, 고중첩 그룹에서 0.003 높았다.

| 입력 시점 간 겹침 | 방법 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| 낮음 | MVSplat | 20.353 | 0.724 | 0.254 |
| 낮음 | SpatialCrafter | 22.514 | 0.784 | 0.213 |
| 높음 | MVSplat | 27.408 | 0.884 | 0.116 |
| 높음 | SpatialCrafter | 27.411 | 0.913 | 0.109 |

![겹치는 영역이 제한된 RealEstate10K 입력에서의 재구성 비교](/assets/img/posts/spatialcrafter-unleashing-the-imagination-of-vid/figure4.jpg){: w="700" }
_그림 4. 기준 이미지 두 장과 방법별 새 시점 렌더링을 정답 이미지와 나란히 보여 준다._

학습 분포 안의 RealEstate10K와 ACID에서 두 시점을 입력한 비교에서는 지표별 순위가 갈렸다. 논문 표 3에서 SpatialCrafter는 두 데이터셋 모두 PSNR이 가장 높았고, ReconX는 두 데이터셋 모두 LPIPS가 가장 낮았다. 두 방법의 SSIM 순위는 데이터셋에 따라 바뀌었다.

| 방법 | RealEstate10K PSNR ↑ | RealEstate10K SSIM ↑ | RealEstate10K LPIPS ↓ | ACID PSNR ↑ | ACID SSIM ↑ | ACID LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| ReconX | 28.31 | 0.912 | 0.088 | 28.84 | 0.891 | 0.101 |
| SpatialCrafter | 28.35 | 0.862 | 0.121 | 28.93 | 0.899 | 0.116 |

학습 분포 밖의 Mip-NeRF360, DTU, LLFF에서는 입력 3·6·9시점을 비교했다. 아래는 논문 표 2의 3시점 결과에서 각 데이터셋의 기준선 최고 PSNR과 SpatialCrafter를 비교한 것이다.

| 데이터셋 | 방법 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| Mip-NeRF360 | ReconX | 17.16 | 0.435 | 0.407 |
| Mip-NeRF360 | SpatialCrafter | 17.32 | 0.439 | 0.418 |
| DTU | CAT3D | 22.02 | 0.844 | 0.121 |
| DTU | SpatialCrafter | 27.92 | 0.879 | 0.103 |
| LLFF | CAT3D | 21.58 | 0.731 | 0.181 |
| LLFF | SpatialCrafter | 22.04 | 0.741 | 0.165 |

SpatialCrafter는 세 데이터셋의 3·6·9시점 조건 모두에서 표 내 최고 PSNR을 기록했다. 3시점 PSNR 격차는 DTU에서 가장 컸고, Mip-NeRF360에서는 ReconX의 LPIPS가 더 낮았다. 6시점의 DTU에서는 ReconFusion의 SSIM이 SpatialCrafter보다 높았고, LLFF에서는 CAT3D가 SSIM 0.833과 LPIPS 0.121로 SpatialCrafter의 0.814와 0.124보다 앞섰다. DTU와 LLFF의 9시점에서도 CAT3D의 SSIM이 더 높았다.

## 단일 입력에 인접한 14개 시점의 렌더링 품질

단일 이미지와 양립하는 3D 장면은 여러 개다. 논문은 Tanks-and-Temples와 DL3DV-140에서 한 장으로 장면을 재구성한 뒤, 입력 이미지 이후의 시간상 인접한 구간에서 프레임과 카메라 자세 14쌍을 골라 새 시점 렌더링을 평가했다. 정사각형 입력으로 제한되는 ZeroNVS와 LucidDreamer를 비교할 때는 생성된 새 시점 이미지를 잘라 지표를 계산했다.

| 데이터셋 | 방법 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| Tanks-and-Temples | ViewCrafter | 21.286 | 0.654 | 0.193 |
| Tanks-and-Temples | SpatialCrafter | 22.331 | 0.742 | 0.213 |
| DL3DV | ViewCrafter | 21.373 | 0.686 | 0.244 |
| DL3DV | SpatialCrafter | 22.782 | 0.791 | 0.202 |

논문 표 5에서 SpatialCrafter는 두 데이터셋 모두 비교군 중 가장 높은 PSNR과 SSIM을 기록했다. LPIPS는 DL3DV에서 가장 낮았고, Tanks-and-Temples에서는 ViewCrafter가 더 낮았다. 지표는 입력에 시간상 인접한 시점의 렌더링을 평가하며, 가려진 구조의 실제 형상은 입력 한 장으로 특정하기 어렵다. 저자들은 동적 장면으로의 확장을 후속 과제로 제시했다.

![단일 이미지에서 재구성한 장면의 새 시점 렌더링 비교](/assets/img/posts/spatialcrafter-unleashing-the-imagination-of-vid/figure6.jpg){: w="700" }
_그림 6. 왼쪽의 기준 이미지 한 장에서 재구성한 장면을 새 시점에서 렌더링한 사례다._

## 광선·에피폴라 마스크·스케일 보정을 뺐을 때 달라진 지표

논문 표 6의 구성 요소 제거 실험(ablation study)에서는 광선 임베딩을 제거한 변형이 가장 높은 병진·회전 오차와 FVD를 기록했다. 전체 모델에서 에피폴라 모듈을 빼면 회전 오차는 2.218에서 2.235로, COLMAP 오차는 4.2%에서 12.2%로 올랐다. 스케일 보정을 제거했을 때도 표의 네 지표가 모두 악화됐다.

| 비디오 생성기 변형 | 병진 오차 ↓ | 회전 오차 ↓ | COLMAP 오차 ↓ | FVD ↓ |
|---|---:|---:|---:|---:|
| 원시 카메라 값 임베딩 | 1.592 | 2.376 | 13.5% | 81.854 |
| 쿼터니언 임베딩 | 1.457 | 2.394 | 13.1% | 80.368 |
| 광선 임베딩 제거 | 2.683 | 3.145 | 15.7% | 112.843 |
| 에피폴라 모듈 제거 | 1.125 | 2.235 | 12.2% | 79.547 |
| 스케일 보정 제거 | 1.712 | 2.498 | 14.3% | 81.679 |
| 전체 모델 | 1.014 | 2.218 | 4.2% | 78.132 |

논문 그림 8은 스케일 보정 유무에 따라 성의 탑과 실내 조각상 주변에 생기는 재구성 아티팩트를 비교한다. 재구성기 자체를 비교한 논문 그림 9에서는 비디오 생성 사전정보(generative prior)를 제거한 결과의 건물 주변에 검은 결손이 보이고, 단안 깊이 특징을 제거한 결과에서는 야외 테이블의 윤곽이 흐트러진다. 전체 모델은 두 사례에서 장면 구조를 더 잘 유지한다.
