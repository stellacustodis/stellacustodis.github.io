---
title: "DIFIX3D+: Improving 3D Reconstructions with Single-Step Diffusion Models"
seo_title: "DIFIX3D+ 논문 리뷰: 단일 스텝 확산으로 3D 복원 보정하기"
date: 2026-11-12 00:00:00 +0900
permalink: /posts/difix3d-improving-3d-reconstructions-with-single/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, novel-view-synthesis, nerf, 3dgs, 3d-reconstruction]
description: "DIFIX3D+는 단일 스텝 확산 모델로 중간 시점의 렌더링을 보정해 3D 표현을 점진적으로 갱신하고, 최종 렌더링에 남은 아티팩트를 줄인다."
related: [3d-gaussian-splatting-for-real-time-radiance-fie, nerf-representing-scenes-as-neural-radiance-fiel, generative-novel-view-synthesis-with-3d-aware-di, spatialcrafter-unleashing-the-imagination-of-vid, scenecompleter-dense-3d-scene-completion-for-gen]
paper:
  authors: "Jay Zhangjie Wu, Yuxuan Zhang, Haithem Turki, Xuanchi Ren, Jun Gao, Mike Zheng Shou, Sanja Fidler, Zan Gojcic, Huan Ling"
  venue: "CVPR 2025"
  presentation: "Oral"
  institutions: ["NVIDIA", "National University of Singapore", "University of Toronto", "Vector Institute"]
  notable_authors: ["Sanja Fidler"]
  url: "https://research.nvidia.com/labs/toronto-ai/difix3d"
---

## 학습 영상을 맞춰도 먼 시점에서 구조가 깨지는 이유

학습 카메라에서 멀리 떨어진 시점으로 장면을 렌더링하면 관측이 부족한 영역에서 가짜 구조가 나타나거나 일부가 비어 보일 수 있다. DIFIX3D+는 단일 스텝 확산 모델(single-step diffusion model)인 DIFIX로 중간 시점의 렌더링을 보정하고, 그 결과를 학습 영상으로 추가해 3D 표현을 갱신한다. 최종 렌더링에도 같은 보정기를 적용해 갱신 후 남은 아티팩트를 줄인다. [DIFIX3D+ 프로젝트 페이지](https://research.nvidia.com/labs/toronto-ai/difix3d)

신경 복사장(Neural Radiance Fields, NeRF)은 공간 위치의 밀도와 위치·시선 방향에 따른 색을 신경장으로 표현한다. 3D 가우시안 스플래팅(3D Gaussian Splatting, 3DGS)은 위치·회전·크기·불투명도·색을 가진 가우시안 입자 집합으로 장면을 표현한다. 두 방식 모두 장면마다 관측 영상을 재현하도록 최적화한다. 여러 카메라에서 같은 영역을 관측하면 영상과 양립하는 구조의 범위가 좁아진다. 관측이 부족하면 실제와 다른 구조도 학습 영상을 잘 재현할 수 있다. 논문이 지적하는 형상과 복사휘도의 모호성(shape–radiance ambiguity)이다. 촬영이 조밀해도 조명이나 카메라 포즈에 불일치가 있으면 렌더링에 아티팩트가 남을 수 있다.

깊이와 법선 같은 기하학적 사전 정보는 희소한 관측을 보완하지만, 논문은 이 신호의 노이즈와 관측 손실 사이에서 균형을 맞추기 어렵다고 지적한다. 확산 모델을 활용하는 접근 중에는 3D 최적화의 매 스텝에서 모델을 호출하는 방식도 있다. Deceptive-NeRF와 3D-Gaussian-Enhancer는 확산 모델로 보정한 의사 관측(pseudo-observation)을 학습 세트에 추가해 호출 빈도를 줄인다. DIFIX3D+는 이 방식에 참조 카메라에서 목표 카메라까지 이어지는 점진적 갱신 경로와 렌더링 후처리를 결합한다.

## 손상된 렌더링을 $\tau=200$에서 한 번 보정한다

논문의 배경에서 깨끗한 데이터 $x$를 확산 시점 $\tau$의 입력으로 바꾸는 식은 $x_\tau=\alpha_\tau x+\sigma_\tau\epsilon$이다. $\alpha_\tau$와 $\sigma_\tau$는 각각 원래 데이터와 가우시안 잡음 $\epsilon$의 비중을 정한다. 식 (3)은 잡음이 섞인 입력을 받은 모델의 출력과 학습 목표 $y$ 사이의 제곱 오차를 평균한다.

$$
\mathbb{E}_{x\sim p_{\mathrm{data}},\,\tau\sim p_\tau,\,\epsilon\sim\mathcal N(0,\mathbf I)}
\left[
  \left\|y-F_\theta(x_\tau;c,\tau)\right\|_2^2
\right].
\tag{3}
$$

$p_{\mathrm{data}}$는 데이터 분포이고, 이 배경식에서 $p_\tau$는 확산 시점을 뽑는 균등분포다. $F_\theta$는 시점 $\tau$와 텍스트나 이미지 문맥 같은 선택적 조건 $c$를 받는다. $y$는 모델에 따라 달라지며, 논문이 드는 일반적인 예는 주입한 잡음 $\epsilon$이다.

DIFIX는 사전 학습된 SD-Turbo를 이미지 간 변환(image-to-image translation)에 맞게 미세 조정한다. 재구성 모델이 만든 손상된 렌더링 $\tilde I$를 입력으로 삼고 확산 시점은 $\tau=200$으로 설정한다. 저자들은 렌더링 손상을 특정 확산 시점의 입력과 비슷하게 다룰 수 있다는 가설을 사전 학습된 SD-Turbo로 시험했다. 그림 4에서 $\tau=600$은 아티팩트를 줄이는 과정에서 장면 내용까지 바꿨고, $\tau=10$에서는 보정 폭이 작아 아티팩트가 많이 남았다. $\tau=200$과 $\tau=10$의 PSNR은 각각 17.73 dB와 17.72 dB로 가까웠지만, SSIM은 각각 0.6814와 0.6752였다. 저자들은 정성 비교와 이 지표를 바탕으로 장면을 유지하면서 손상을 줄이는 설정으로 $\tau=200$을 택했다.

## 참조 뷰의 토큰을 같은 어텐션 시퀀스에 넣는다

DIFIX는 손상된 목표 렌더링과 함께 깨끗한 참조 뷰 $I_{\mathrm{ref}}$를 받는다. 논문의 실험에서는 목표에 가장 가까운 학습 뷰를 참조로 선택했다. 변분 오토인코더(variational autoencoder, VAE)는 목표와 참조를 뷰별로 인코딩한다. 한 샘플의 잠재 표현은 $V\times C\times H\times W$이며, $V$는 목표와 참조를 합친 뷰 수, $C$는 잠재 채널 수, $H,W$는 잠재 공간의 높이와 너비다.

참조 혼합 층(reference mixing layer)은 배치 크기를 $B$로 두고, 뷰마다 $HW$개씩 나뉜 토큰을 한 샘플 안에서 길이 $VHW$인 시퀀스로 펼친다. 논문의 재배열을 차원으로 쓰면 다음과 같다.

$$
(B,C,V,HW)
\ \longrightarrow\
(B,C,VHW)
\ \xrightarrow{\ \text{자기 어텐션}\ }\
(B,C,VHW)
\ \longrightarrow\
(B,C,V,HW).
$$

자기 어텐션(self-attention)의 대상이 하나의 뷰에서 여러 뷰의 토큰으로 넓어지므로, 목표 뷰의 한 위치가 참조 뷰의 다른 공간 위치에 있는 토큰을 참조할 수 있다. 기존 2D 자기 어텐션에서 가중치를 가져와 초기화한다. 구현에서 뷰를 배치 원소로 펼친 채 어텐션에 넘기면 목표와 참조가 별개 시퀀스로 처리되므로, 어텐션을 적용하기 전에 같은 샘플의 뷰를 토큰 축에 모아야 한다. DIFIX는 VAE 인코더를 동결하고 디코더를 저랭크 적응(low-rank adaptation, LoRA)으로 미세 조정한다. 디코딩 결과 중 보정된 목표 뷰 $\hat I$를 사용하고 함께 출력된 참조 뷰는 버린다.

![목표 렌더링과 참조 뷰를 함께 처리하는 DIFIX 구조](/assets/img/posts/difix3d-improving-3d-reconstructions-with-single/figure3.jpg){: w="800" }
_그림 3. 참조 혼합 층은 U-Net 내부에서 뷰와 공간의 토큰을 한 시퀀스로 모은 뒤 자기 어텐션을 적용한다._

### 픽셀 오차에 특징의 상관 구조를 더한다

미세 조정에는 보정 결과 $\hat I$와 같은 카메라 포즈에서 촬영한 정답 영상 $I$가 필요하다. 논문의 최종 손실은 픽셀 수준의 $L_2$ 재구성 손실 $\mathcal L_{\mathrm{Recon}}$, 지각 손실 $\mathcal L_{\mathrm{LPIPS}}$, 그람 행렬 손실 $\mathcal L_{\mathrm{Gram}}$을 합친다.

$$
\mathcal L
=
\mathcal L_{\mathrm{Recon}}
+
\mathcal L_{\mathrm{LPIPS}}
+
0.5\,\mathcal L_{\mathrm{Gram}}.
$$

그람 행렬 손실은 세부 질감을 더 선명하게 만들기 위해 사용한다. 식 (4)는 각 층에서 두 영상의 그람 행렬 차이에 대한 $L_2$ 노름에 층별 가중치 $\beta_l$를 곱해 더한 뒤, 비교에 쓴 층 수 $L$로 나눈다.

$$
\mathcal L_{\mathrm{Gram}}
=
\frac{1}{L}\sum_{l=1}^{L}
\beta_l \left\|G_l(\hat I)-G_l(I)\right\|_2.
\tag{4}
$$

영상 $I$에 대한 VGG-16의 $l$번째 층 특징을 $\phi_l(I)$라 하면, 식 (5)는 그람 행렬을 다음과 같이 정의한다.

$$
G_l(I)=\phi_l(I)^\top\phi_l(I).
\tag{5}
$$

이 전치 곱의 각 원소는 특징 행렬의 두 열 사이 내적이다. 픽셀 손실이 대응 위치의 색 차이를 줄이고 LPIPS가 지각적 차이를 줄이는 동안, 그람 항은 두 영상의 특징 간 상관 구조를 맞추는 신호를 더한다.

## 아티팩트가 강한 렌더링에 같은 포즈의 정답을 붙인다

일부 프레임을 학습에서 제외해도 나머지 카메라가 비슷한 영역을 관측하는 데이터에서는 보류 프레임의 렌더링만으로 큰 시점 변화에서 생기는 아티팩트를 충분히 만들기 어렵다. 논문은 관측 배치에 따라 손상 영상과 정답 영상의 쌍을 만드는 방법을 달리했다.

_표 1. DIFIX 학습 쌍을 만드는 데 사용한 전략._

| 데이터 | 희소 재구성 | 순환 재구성 | 교차 참조 | 모델 과소적합 |
|---|:---:|:---:|:---:|:---:|
| DL3DV | ✓ | — | — | ✓ |
| 자체 주행 데이터 RDS | — | ✓ | ✓ | ✓ |

DL3DV에서는 학습 카메라에서 충분히 벗어난 포즈를 고를 수 있다. 일부 프레임으로 희소 재구성(sparse reconstruction)을 학습한 뒤, 보류 프레임의 포즈에서 렌더링해 정답과 짝짓는다. 궤적이 거의 직선인 RDS에서는 순환 재구성(cycle reconstruction)으로 큰 시점 차이의 영향을 만든다. 원래 경로로 학습한 NeRF에서 경로를 수평으로 1~6 m 옮겨 영상을 렌더링하고, 이 영상들로 두 번째 NeRF를 학습한다. 두 번째 NeRF를 원래 경로에서 렌더링하면 손상된 영상과 실제 관측을 동일한 포즈에서 비교할 수 있다.

RDS의 교차 참조(cross reference)는 카메라 하나의 영상으로만 재구성을 학습하고 보류한 다른 카메라에서 렌더링한다. 이때 영상 신호 처리(image signal processing, ISP)가 비슷한 카메라를 고른다. 두 데이터셋에 공통으로 적용한 모델 과소적합(model underfitting)은 학습 에폭을 원래 일정의 25~75%로 줄여 아티팩트가 더 뚜렷한 렌더링을 얻는 방법이다.

## 목표 카메라까지 이동하며 보정 결과를 3D에 되돌린다

목표 포즈가 입력 카메라에서 멀어질수록 목표 렌더링과 참조 뷰가 제공하는 조건이 약해진다. 관측이 적은 영역을 프레임마다 직접 보정하면 생성 모델이 채운 표면의 세부 묘사가 시점에 따라 달라질 수 있다. DIFIX3D는 먼저 입력 카메라에 가까운 중간 포즈를 보정해 공유 3D 표현에 반영한다. 갱신된 표현이 다음 포즈의 렌더링을 공급하므로, 다음 보정 단계는 앞선 갱신에서 확보한 단서를 활용할 수 있다.

```text
참조 영상과 카메라 포즈로 초기 3D 표현을 최적화한다.

참조 포즈에서 목표 포즈로 점차 가까워지는 중간 포즈 집합마다
    현재 3D 표현으로 중간 포즈의 영상을 렌더링한다.
    렌더링과 깨끗한 참조 뷰를 DIFIX에 넣어 의사 학습 영상을 만든다.
    보정 영상과 해당 카메라 포즈를 학습 세트에 추가한다.
    이 학습 세트로 3D 표현을 1,500회 더 최적화한다.

최종 3D 표현으로 목표 포즈를 렌더링한다.
DIFIX3D+에서는 목표 렌더링에 DIFIX를 한 번 더 적용한다.
```

3D 갱신 중 DIFIX는 중간 포즈의 의사 영상을 만들 때 호출되며, 생성한 영상은 이어지는 최적화 구간에서 재사용된다. 의사 관측끼리 조금씩 다르고 재구성 모델이 표현할 수 있는 세부 묘사에도 한계가 있어, 갱신 이후 일부 영역이 여전히 흐릿할 수 있다. DIFIX3D+에서는 최종 렌더링에 남은 아티팩트를 줄이는 후처리가 NVIDIA A100에서 76 ms를 추가했다.

## Nerfacto와 3DGS에 같은 보정기를 적용한 결과

일반 장면용 DIFIX는 DL3DV의 140개 장면 중 무작위로 고른 112개 장면에서 학습했다. 손상 영상과 정답 영상의 쌍 80,000개를 만들었고, NeRF와 3DGS의 아티팩트를 1:1로 포함했다. 평가는 학습에서 보류한 DL3DV 28개 장면과 Nerfbusters의 12개 캡처를 대상으로 했다. DL3DV에서는 카메라 위치로 프레임을 두 군집으로 나눠 참조와 목표 시점 사이에 차이를 두었고, Nerfbusters에서는 해당 데이터셋의 평가 절차를 따랐다.

_표 2. 각 칸은 Nerfbusters / DL3DV 순서로 보류 시점의 점수를 표시한다._

| 방법 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|---|---:|---:|---:|---:|
| Nerfbusters | 17.72 / 17.45 | 0.6467 / 0.6057 | 0.3521 / 0.3702 | 116.83 / 96.61 |
| GANeRF | 17.42 / 17.54 | 0.6113 / 0.6099 | 0.3539 / 0.3420 | 115.60 / 81.44 |
| NeRFLiX | 17.91 / 17.56 | 0.6560 / 0.6104 | 0.3458 / 0.3588 | 113.59 / 80.65 |
| Nerfacto | 17.29 / 17.16 | 0.6214 / 0.5805 | 0.4021 / 0.4303 | 134.65 / 112.30 |
| DIFIX3D (Nerfacto) | 18.08 / 17.80 | 0.6533 / 0.5964 | 0.3277 / 0.3271 | 63.77 / 50.79 |
| DIFIX3D+ (Nerfacto) | 18.32 / 17.82 | 0.6623 / 0.6127 | 0.2789 / 0.2828 | 49.44 / 41.77 |
| 3DGS | 17.66 / 17.18 | 0.6780 / 0.5877 | 0.3265 / 0.3835 | 113.84 / 107.23 |
| DIFIX3D (3DGS) | 18.14 / 17.80 | 0.6821 / 0.5983 | 0.2836 / 0.3142 | 51.34 / 50.45 |
| DIFIX3D+ (3DGS) | 18.51 / 17.99 | 0.6858 / 0.6015 | 0.2637 / 0.2932 | 41.77 / 40.86 |

각 DIFIX3D+ 변형을 같은 데이터셋의 기본 모델과 짝지으면 네 지표가 모두 개선된다. FID는 네 조합에서 약 62~63% 낮아졌다. DL3DV에서는 지표에 따라 가장 좋은 백본이 달랐다. 3DGS 기반 DIFIX3D+는 PSNR과 FID가 가장 좋았고, Nerfacto 기반 DIFIX3D+는 SSIM과 LPIPS가 가장 좋았다.

![DL3DV와 Nerfbusters의 보류 시점에서 정답 영상과 각 방법의 렌더링을 비교한 결과](/assets/img/posts/difix3d-improving-3d-reconstructions-with-single/figure5.jpg){: w="800" }
_그림 5. 위쪽은 DL3DV, 아래쪽은 Nerfbusters의 보류 시점이다. 비교법 Nerfbusters의 일부 빈 영역은 학습과 평가 뷰를 함께 사용해 만든 가시성 마스크 밖의 픽셀을 제거한 결과다._

## 주행 장면에서는 중앙 카메라로 학습하고 양옆에서 평가한다

RDS는 카메라 사이의 시야가 40도 겹치는 카메라 세 대로 촬영했다. 이 실험용 DIFIX는 40개 장면에서 만든 영상 쌍 100,000개로 별도 학습했다. 평가에서는 DIFIX 학습에 쓰지 않은 20개 장면의 중앙 카메라 영상으로 장면별 Nerfacto를 학습하고, 양옆 카메라를 목표 시점으로 삼았다.

_표 3. RDS의 측면 카메라 시점에서 비교한 렌더링 품질._

| 방법 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|---|---:|---:|---:|---:|
| Nerfacto | 19.95 | 0.4930 | 0.5300 | 91.38 |
| Nerfacto + NeRFLiX | 20.44 | 0.5672 | 0.4686 | 116.28 |
| Nerfacto + DIFIX3D | 21.52 | 0.5700 | 0.4266 | 77.83 |
| Nerfacto + DIFIX3D+ | 21.75 | 0.5829 | 0.4016 | 73.08 |

NeRFLiX를 적용하면 기본 Nerfacto보다 PSNR·SSIM·LPIPS가 개선되지만 FID는 높아진다. 점진적 3D 갱신을 적용한 DIFIX3D는 네 지표를 모두 개선했고, 최종 보정까지 적용한 DIFIX3D+는 이 평가에서 네 지표 모두 가장 좋은 값을 기록했다.

![주행 데이터의 새 시점에서 Nerfacto와 DIFIX3D+를 비교한 렌더링](/assets/img/posts/difix3d-improving-3d-reconstructions-with-single/figure6.jpg){: w="800" }
_그림 6. 주행 장면의 세 시점에서 Nerfacto(위)와 DIFIX3D+(아래)가 렌더링한 건물과 도로를 비교한다._

## Nerfbusters에서 직접 보정과 3D 갱신을 비교한다

Nerfbusters의 구성요소 제거 실험에서 기존 Nerfacto 렌더링에 DIFIX만 적용하면 참조에 가까운 시점은 개선됐으나, 관측이 부족한 영역에서는 보정이 불안정했고 연속 렌더링에서 깜박임이 나타났다. 보정한 의사 뷰를 한꺼번에 3D에 반영하자 직접 보정 때보다 PSNR은 높아지고 LPIPS는 나빠졌다. 일괄 갱신을 점진 갱신으로 바꾸자 LPIPS와 FID가 낮아졌고, SSIM은 0.6563에서 0.6533으로 소폭 하락했다. 점진 갱신에 최종 후처리를 더하면 점진 갱신 단독보다 네 지표가 모두 개선됐다.

_표 4. Nerfbusters에서 직접 보정, 3D 갱신, 후처리를 비교한 결과._

| 방법 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|---|---:|---:|---:|---:|
| Nerfacto | 17.29 | 0.6214 | 0.4021 | 134.65 |
| (a) DIFIX 직접 보정 | 17.40 | 0.6279 | 0.2996 | 49.87 |
| (a) + (b) DIFIX와 일괄 3D 갱신 | 17.97 | 0.6563 | 0.3424 | 75.94 |
| (a) + (b) + (c) 점진 3D 갱신 (DIFIX3D) | 18.08 | 0.6533 | 0.3277 | 63.77 |
| (a) + (b) + (c) + (d) 점진 3D 갱신과 최종 후처리 (DIFIX3D+) | 18.32 | 0.6623 | 0.2789 | 49.44 |

표 4는 보류 시점의 영상 품질을 비교한다. 시점 간 일관성은 연속 프레임에서 나타난 깜박임과 보충 영상으로 정성적으로 살폈다.

![정답 영상과 Nerfacto, 직접 보정, 일괄 갱신, 점진 갱신, 최종 후처리를 비교한 의자 장면](/assets/img/posts/difix3d-improving-3d-reconstructions-with-single/figure8.jpg){: w="800" }
_그림 8. 정답 영상(GT)과 표 4의 다섯 방법을 같은 장면에서 비교한다._

### 확산 시점·그람 손실·참조 뷰의 효과

$\tau=1000$인 pix2pix-Turbo와 $\tau=200$인 DIFIX를 비교하면 LPIPS와 FID가 함께 낮아졌다. $\tau=200$으로 고정한 DIFIX 변형끼리 비교하면 그람 손실을 추가했을 때와 그 위에 참조 뷰를 추가했을 때 LPIPS가 각각 낮아졌다.

_표 5. Nerfbusters에서 DIFIX의 확산 시점과 미세 조정 구성을 비교한 결과._

| 보정기 | $\tau$ | SD-Turbo 사전 학습 가중치 | 그람 손실 | 참조 뷰 | LPIPS ↓ | FID ↓ |
|---|---:|:---:|:---:|:---:|---:|---:|
| pix2pix-Turbo | 1000 | 사용 | — | — | 0.3810 | 108.86 |
| DIFIX | 200 | 사용 | — | — | 0.3190 | 61.80 |
| DIFIX + 그람 손실 | 200 | 사용 | 사용 | — | 0.3064 | 55.45 |
| DIFIX + 그람 손실 + 참조 뷰 | 200 | 사용 | 사용 | 사용 | 0.2996 | 47.87 |

표 4의 DIFIX 직접 보정 행과 표 5의 마지막 행은 모두 Nerfbusters에서 LPIPS 0.2996을 보고했다. 두 행의 FID는 각각 49.87과 47.87이다. 각 표에서 평가한 구성의 세부 조건과 FID 차이의 관계는 불명확하다.
