---
title: "Contrastive Denoising Score for Text-guided Latent Diffusion Image Editing"
seo_title: "Contrastive Denoising Score 논문 리뷰: 구조를 지키는 텍스트 편집"
date: 2026-11-25 22:56:21 +0900
permalink: /posts/contrastive-denoising-score-for-text-guided-late/
categories:
  - AI
  - Paper Review
tags: [paper-review, latent-diffusion, image-editing, contrastive-learning, score-distillation]
description: "Contrastive Denoising Score는 DDS에 셀프 어텐션 특징의 패치 대조 손실을 더해 텍스트 편집 중 원본 구조를 보존하도록 유도한다. 고양이→개·소 실험에서 DDS보다 구조 거리는 낮았고 CLIP 정확도도 소폭 낮았다."
related: [ldm, ddpm, plug-and-play-diffusion-features]
paper:
  authors: "Hyelin Nam, Gihyun Kwon, Geon Yeong Park, Jong Chul Ye"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["KAIST"]
  url: "https://hyelinnam.github.io/CDS/"
---

## 잡음 예측의 차이로 편집 방향을 잡는 DDS

고양이를 개로 바꾸면서 원본의 자세와 배경을 보존하려면, 목표 프롬프트에 맞는 변화와 원본의 공간 구조를 함께 다뤄야 한다. 대조적 잡음 제거 점수(Contrastive Denoising Score, CDS)는 델타 잡음 제거 점수(Delta Denoising Score, DDS)로 편집 방향을 잡고, [잠재 확산 모델](/posts/ldm/)(latent diffusion model, LDM)의 셀프 어텐션(self-attention) 특징에 대조 손실을 적용해 원본과 편집 이미지의 같은 위치에 있는 패치가 서로 대응하도록 유도한다. [CDS 프로젝트 페이지](https://hyelinnam.github.io/CDS/)

점수 증류 샘플링(Score Distillation Sampling, SDS)은 사전학습된 확산 모델의 잡음 예측을 이미지 생성기나 잠재 표현의 최적화에 활용한다. 논문은 SDS를 이미지 편집에 적용할 때 프롬프트에 등장하는 대상이 강조되면서 출력이 흐려지는 문제를 짚는다. DDS는 원본 이미지와 그에 맞는 텍스트를 참조 분기로 추가해 편집 방향을 계산한다.

$\boldsymbol z_0(\theta)$는 $\theta$로 매개변수화한 편집 잠재 표현이고, $\hat{\boldsymbol z}_0$는 원본의 참조 잠재 표현이다. 두 표현에 잡음을 가한 결과를 각각 $\boldsymbol z_t(\theta)$와 $\hat{\boldsymbol z}_t$로 둔다. 잡음 시간 $t$는 $\mathcal U(0,1)$에서 뽑는다. $y$는 목표 프롬프트, $\hat y$는 원본에 대응하는 프롬프트다.

잡음 예측기 $\boldsymbol{\epsilon}_\phi$는 잠재 표현, 프롬프트, 잡음 시간을 입력으로 받는다. 식 (1)의 분류기 없는 가이던스(classifier-free guidance, CFG)는 조건부 예측에 조건부·무조건부 예측의 차이를 $\omega$만큼 가중해 더한다. $\emptyset$는 빈 프롬프트다.

$$
\boldsymbol{\epsilon}_{\phi}^{\omega}(\boldsymbol z_t,y,t)
=(1+\omega)\boldsymbol{\epsilon}_{\phi}(\boldsymbol z_t,y,t)
-\omega\boldsymbol{\epsilon}_{\phi}(\boldsymbol z_t,\emptyset,t)
\tag{1}
$$

SDS의 식 (2)는 이 예측을 표준 가우시안 잡음 $\boldsymbol{\epsilon}\sim\mathcal N(0,I)$와 비교한다. 식 (2)와 식 (4)에서 $y_{\mathrm{tgt}}$와 $y$는 모두 목표 프롬프트를 가리킨다.

$$
\mathcal L_{\mathrm{SDS}}(\theta;y_{\mathrm{tgt}})
=\left\|
\boldsymbol{\epsilon}_{\phi}^{\omega}(\boldsymbol z_t(\theta),y,t)
-\boldsymbol{\epsilon}
\right\|^2
\tag{2}
$$

DDS는 비교 항을 참조 분기의 예측으로 바꾼다. 같은 잡음 시간 $t$에서 편집 잠재는 목표 프롬프트로, 참조 잠재는 원본 프롬프트로 조건화한다. 두 예측의 차이에서 얻은 갱신 신호로 편집 잠재를 점진적으로 바꾼다.

$$
\mathcal L_{\mathrm{DDS}}(\theta;y_{\mathrm{tgt}})
=\left\|
\boldsymbol{\epsilon}_{\phi}^{\omega}(\boldsymbol z_t(\theta),y,t)
-\boldsymbol{\epsilon}_{\phi}^{\omega}(\hat{\boldsymbol z}_t,\hat y,t)
\right\|^2
\tag{4}
$$

식 (4)가 맞추는 대상은 두 분기의 잡음 예측이다. 논문의 비교 예시에서 DDS는 대상을 프롬프트에 맞게 바꾸면서도 원본의 자세나 세부 구조를 잃는 경우가 있었다.

## 셀프 어텐션의 같은 위치를 양성 패치로 묶는 CDS

CycleGAN은 편집 결과를 원본 도메인으로 되돌리는 순환 일관성(cycle consistency)으로 내용을 보존한다. 비쌍 이미지 변환을 위한 대조 학습(Contrastive Unpaired Translation, CUT)은 입력과 출력에서 같은 위치의 패치가 서로 대응하도록 학습해 단방향 변환을 구성한다. CDS는 DDS의 두 분기를 계산할 때 잡음 제거 U-Net의 셀프 어텐션 중간 특징을 함께 얻는다. 기존 U-Net에서 공간 정보가 담긴 중간 특징을 얻으므로 패치 비교에 별도 인코더가 필요 없다. 2D 제로샷(zero-shot) 편집에서는 사전학습된 LDM의 가중치를 고정한 채 편집 잠재를 최적화한다.

층 $l$에서 편집 분기의 특징 맵을 $\boldsymbol h_l$, 참조 분기의 특징 맵을 $\hat{\boldsymbol h}_l$로 둔다. 편집 특징 맵에서 무작위로 고른 $S_l$개 위치를 $s\in\{1,\ldots,S_l\}$로 인덱싱한다. 각 쿼리(query) $\boldsymbol h_l^s$에 대해 참조 맵의 같은 위치에 있는 $\hat{\boldsymbol h}_l^s$가 양성(positive)이고, 선택된 다른 위치의 참조 특징이 음성(negative)이다. 식 (5)의 $S\setminus s$는 이 층에서 쿼리와 대응하는 위치를 제외한 인덱스를 가리킨다. 대조 손실은 층과 쿼리별 손실을 합한 뒤 패치 샘플링에 대한 기댓값을 취한다. 두 인자 $\boldsymbol z$와 $\hat{\boldsymbol z}$는 각각 편집 분기와 참조 분기의 잠재 표현이다.

$$
\ell_{\mathrm{con}}(\boldsymbol z,\hat{\boldsymbol z})
=\mathbb E_{\boldsymbol h}\!\left[
\sum_l\sum_s
\ell\!\left(\boldsymbol h_l^s,\hat{\boldsymbol h}_l^s,
\hat{\boldsymbol h}_l^{S\setminus s}\right)
\right]
\tag{5}
$$

패치별 대조 손실(patchNCE)은 쿼리 $\boldsymbol h$와 양성 $\boldsymbol h^+$의 내적을 구하고, 같은 쿼리와 각 음성 특징 $\boldsymbol h^-$의 내적을 구한다. 온도(temperature) $\tau>0$는 내적 차이가 소프트맥스(softmax) 확률에 얼마나 크게 반영되는지 조절한다. 분자는 양성의 지수 점수이고, 분모는 양성과 모든 음성의 지수 점수를 합한 값이다. 이 비율을 양성에 부여한 확률로 보고 음의 로그를 취한다.

$$
\ell(\boldsymbol h,\boldsymbol h^+,\boldsymbol h^-)
=-\log\left(
\frac{\exp(\boldsymbol h\cdot\boldsymbol h^+/\tau)}
{\exp(\boldsymbol h\cdot\boldsymbol h^+/\tau)
+\sum\exp(\boldsymbol h\cdot\boldsymbol h^-/\tau)}
\right)
\tag{6}
$$

식 (6)에서 분자와 분모를 양성 지수항으로 나누면, 양성 내적 $u_+$와 각 음성 내적 $u_j$의 차이로 손실을 표현할 수 있다.

$$
\ell=\log\!\left(1+\sum_j\exp\!\left(\frac{u_j-u_+}{\tau}\right)\right).
$$

음성 내적이 양성 내적에 가까워지거나 이를 넘으면 해당 음성 항이 커진다. 손실을 낮추려면 쿼리가 같은 위치의 패치와 다른 위치의 패치를 구별할 수 있어야 한다.

그림 2(c)의 갱신 단계에서는 같은 시간 $t$와 가우시안 잡음 $\boldsymbol{\epsilon}$을 두 분기의 잠재에 적용한다. 두 분기의 잡음 예측으로 얻은 DDS 신호와, 가중치를 준 패치 대조 손실의 그래디언트를 함께 사용해 편집 잠재를 갱신한다.

![DDS의 잡음 예측, CUT의 인코더 특징, CDS의 셀프 어텐션 특징을 비교한 도식](/assets/img/posts/contrastive-denoising-score-for-text-guided-late/figure2.jpg){: w="800" }
_그림 2. DDS와 CUT의 계산 흐름을 비교하고, CDS가 고정된 확산 모델의 어느 지점에서 패치 특징을 얻는지 보여준다._

## 고양이→개·소 편집에서 낮아진 구조 거리

저자들은 Stable Diffusion v1.4와 DDS 공식 코드를 바탕으로 CDS를 구현했다. 비교 대상은 DDS를 포함한 다섯 방법이다. 역변환(inversion)이 필요한 비교 방법에는 [DDPM](/posts/ddpm/) 역변환을 썼다. 정성 비교에서는 샘플링 기반인 SDEdit과 DiffuseIT가 대상을 바꾸면서 원본 구조를 크게 변형하는 사례가 있었다. Prompt-to-Prompt(P2P)는 구조가 어긋나는 경우가 있었고, [Plug-and-Play](/posts/plug-and-play-diffusion-features/)(PnP)는 대체로 큰 구조를 유지했지만 고양이를 소로 바꾸는 사례에서 아티팩트가 나타났다. CDS 결과 중에는 대상의 구조와 배경을 유지하면서 목표 속성을 반영한 사례가 있었다.

![텍스트 기반 편집 방법별 원본 구조와 배경 비교](/assets/img/posts/contrastive-denoising-score-for-text-guided-late/figure3.jpg){: w="700" }
_그림 3. 각 행은 하나의 원본과 편집 프롬프트에 대한 방법별 결과다. 첫 행에서 거울 속 반사와 대상의 자세를 함께 비교할 수 있다._

정량 평가에는 LAION-5B에서 모은 고양이 관련 이미지 250장을 사용했다. 평가 과제는 고양이를 개·소·돼지로 바꾸는 편집이다. 표 1은 개와 소 결과를 담으며, 돼지 편집 결과는 논문의 보충자료에 실렸다. CLIP 정확도는 목표 의미가 결과에 반영됐는지 평가하고, DINO-ViT 구조 거리(Dist)와 LPIPS 거리는 원본과 결과 사이의 차이를 측정한다. 구조 거리는 DINO-ViT의 가장 깊은 층에서 얻은 어텐션 키(key)의 자기유사성이 원본과 결과에서 얼마나 다른지를 나타낸다.

| 방법 | 개 편집 CLIP 정확도 ↑ | 개 편집 Dist ↓ | 개 편집 LPIPS ↓ | 소 편집 CLIP 정확도 ↑ | 소 편집 Dist ↓ | 소 편집 LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SDEdit + word swap | 97.9% | 0.052 | 0.138 | 97.9% | 0.052 | 0.138 |
| DiffuseIT | 97.9% | 0.174 | 0.277 | 93.3% | 0.175 | 0.302 |
| DDPM inv + P2P | 86.1% | 0.072 | 0.150 | 86.1% | 0.078 | 0.158 |
| DDPM inv + PnP | 91.6% | 0.073 | 0.156 | 95.0% | 0.079 | 0.179 |
| DDS | 97.9% | 0.023 | 0.080 | 99.6% | 0.040 | 0.116 |
| CDS | 97.5% | 0.020 | 0.079 | 97.9% | 0.033 | 0.112 |

_표 1. 고양이→개와 고양이→소 편집의 정량 결과._

CDS는 두 과제에서 구조 거리와 LPIPS가 가장 낮았다. DDS와 비교해 구조 거리는 개 편집에서 0.003, 소 편집에서 0.007 줄었고, CLIP 정확도는 각각 0.4%p와 1.7%p 낮았다.

사용자 평가에서는 비교 결과 6건을 참가자 20명에게 제시했다. 참가자들은 목표 텍스트와의 일치, 원본 내용 및 구조의 보존, 결과의 현실감을 각각 1~5점으로 평가했다. CDS는 세 항목에서 가장 높은 점수를 받았고, DDS와의 점수 차이가 가장 컸던 항목은 구조 보존이었다.

| 방법 | 텍스트 일치 ↑ | 구조 보존 ↑ | 전체 품질 ↑ |
|---|---:|---:|---:|
| SDEdit + word swap | 3.77 | 2.90 | 3.43 |
| DiffuseIT | 3.17 | 2.94 | 2.83 |
| DDPM inv + P2P | 3.89 | 2.69 | 3.61 |
| DDPM inv + PnP | 3.36 | 3.70 | 3.22 |
| DDS | 4.06 | 4.05 | 3.64 |
| CDS | 4.43 | 4.65 | 4.20 |

_표 2. 사용자 평가 항목별 점수._

## 패치 손실의 위치와 가중치가 바꾸는 편집 범위

고양이→개 예시에서 대조 손실을 제거한 DDS는 대상의 종류를 바꿨지만 다리와 자세의 세부 형태를 잃었다. 대조 손실을 적용한 CDS에서는 이 특징들이 더 잘 유지됐다.

![고양이→개 편집에서 원본, DDS, CDS의 자세 비교](/assets/img/posts/contrastive-denoising-score-for-text-guided-late/figure4.jpg){: w="700" }
_그림 4. 오른쪽 CDS 열에서는 원본의 고개 방향과 기울기가 더 뚜렷하게 남는다._

논문의 그림 5는 고양이를 펭귄으로 편집할 때의 그래디언트를 비교한다. 이 예시에서 CDS의 편집 신호는 DDS보다 원본 고양이의 귀와 자세를 더 세밀하게 따라간다.

같은 대조 손실도 어느 특징에 적용하는지에 따라 결과가 달랐다. 잡음 예측기의 최종 출력에 적용한 경우에는 목표 프롬프트가 요구한 의미 변화까지 억제되는 예시가 있었다. 교차 어텐션(cross-attention)의 중간 특징을 사용한 경우에는 거울 속 반사나 배경의 형태가 어긋나는 예시가 있었다. 이 정성 비교에서 셀프 어텐션 특징을 사용한 결과는 원본 구조를 유지하면서 목표 프롬프트의 의미를 반영했다.

![최종 잡음 예측과 교차·셀프 어텐션 특징을 사용한 결과 비교](/assets/img/posts/contrastive-denoising-score-for-text-guided-late/figure6.jpg){: w="700" }
_그림 6. 교차 어텐션 열의 붉은 원은 반사와 배경 등 원본 구조가 달라진 위치를 표시한다._

가중치를 높이면 패치 대응의 그래디언트가 편집 잠재 갱신에 더 크게 반영된다. 그림 7에서 자전거를 스쿠터로 바꿀 때 가중치가 큰 결과일수록 자전거의 형태가 더 많이 남는다. 집을 이글루로 바꾸는 예시에서도 가중치에 따라 출입구와 외벽의 형태가 달라지며, 배경의 보존 양상에도 차이가 나타났다.

![자전거를 스쿠터로, 집을 이글루로 바꾸는 편집에서 대조 손실 가중치 비교](/assets/img/posts/contrastive-denoising-score-for-text-guided-late/figure7.jpg){: w="700" }
_그림 7. 맨 왼쪽은 원본이며, 편집 결과는 오른쪽으로 갈수록 대조 손실의 가중치가 커진다._

PnP 방식의 특징 주입(feature injection)을 DDS에 적용한 별도 비교에서는 구조를 보존하는 데 도움이 됐지만, 변화 폭이 큰 편집에서는 주입한 특징이 목표 프롬프트에 따른 변화를 과도하게 제약하는 예시도 나왔다.

![DDS와 PnP 방식 특징 주입을 추가한 DDS, CDS의 편집 결과](/assets/img/posts/contrastive-denoising-score-for-text-guided-late/figure8.jpg){: w="800" }
_그림 8. 롤러스케이트를 타는 홍학을 기린으로 바꾸는 예시에서 기본 DDS, 특징 주입을 적용한 DDS, CDS를 비교한다._

편집 목표가 원본의 대응점을 다른 위치로 옮기는 것이라면, 같은 좌표를 양성으로 삼는 규칙이 그 이동을 제약할 수 있다. 저자들이 보고한 실패 조건에는 불리한 무작위 패치 선택과 원본 대상이 뒤를 돌아보는 등의 비전형적인 자세가 있다.

## 같은 관측 방향의 렌더로 NeRF를 편집한다

신경 복사장(Neural Radiance Field, NeRF) 실험은 ED-NeRF가 DDS로 3D 객체를 편집한 접근에서 출발한다. 저자들은 사전학습된 원본 NeRF를 바탕으로 참조 모델과 편집 모델을 같은 관측 방향에서 각각 2D 이미지로 렌더링했다. 두 렌더를 CDS의 참조·편집 분기에 사용해 편집 NeRF의 파라미터를 미세조정했다.

논문의 그림 9에서 DDS는 화면 전반의 색을 바꿨다. CDS를 적용한 예시에서는 두 관측 방향에서 꽃이 주황색으로, 성 모형이 녹색으로 바뀌는 모습을 보여준다.
