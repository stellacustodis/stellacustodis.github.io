---
title: "Can Protective Perturbation Safeguard Personal Data from Being Exploited by Stable Diffusion?"
seo_title: "GrIDPure 논문 리뷰: 보호 섭동은 Stable Diffusion 악용을 막을까"
date: 2026-11-25 22:18:51 +0900
permalink: /posts/can-protective-perturbation-safeguard-personal-d/
categories:
  - AI
  - Paper Review
tags: [paper-review, stable-diffusion, adversarial-perturbation, image-privacy, fine-tuning]
description: "Stable Diffusion의 얼굴·화풍 미세조정에서 보호 섭동이 약해지는 조건과 GrIDPure가 정화 이미지의 원본 유사도 및 미세조정 후 생성 품질에 미치는 영향을 살펴본다."
related: [distraction-is-all-you-need-memory-efficient-ima, dreambooth, image-is-worth-one-word-personalizing-text-to-im, safe-self-distillation-of-internet-scale-text-to, aeroblade-training-free-detection-of-latent-diff]
paper:
  authors: "Zhengyue Zhao, Jinhao Duan, Kaidi Xu, Chenan Wang, Rui Zhang, Zidong Du, Qi Guo, Xing Hu"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Chinese Academy of Sciences", "University of Chinese Academy of Sciences", "Drexel University", "Shanghai Innovation Center for Processor Technologies"]
  code: "https://github.com/ZhengyueZhao/GrIDPure"
---

## 얼굴과 화풍을 보호하는 섭동의 평가 조건

보호 섭동(protective perturbation)은 사람이 알아보기 어려운 변화를 이미지에 더해 Stable Diffusion이 얼굴이나 화풍을 학습하기 어렵게 만드는 방법이다. 논문의 위협 모델에서 이미지 보호자는 수집자가 어떤 미세조정(fine-tuning) 방식을 택할지 알 수 없으며, 이미 공개된 비보호 사본에 보호를 소급 적용할 수도 없다. 수집자는 같은 얼굴이나 화풍의 보호본과 비보호본을 함께 모을 수 있다. 보호본은 유통 중 압축이나 블러를 거칠 수 있고, 수집자는 미세조정 전에 이미지를 정화할 수도 있다.

저자는 이런 조건에서 보호 효과가 어떻게 달라지는지 평가한다. 정화 실험에서는 겹치는 이미지 격자를 작은 확산 시점에서 반복 처리하는 GrIDPure를 제안하고, 정화 이미지의 원본 유사도와 그 이미지로 미세조정한 모델의 생성 품질을 비교한다.

## 텍스트 인코더 학습 여부와 미세조정 범위

Stable Diffusion은 이미지를 잠재공간(latent space)으로 옮기고, U-Net의 교차 어텐션(cross-attention)으로 텍스트 조건을 반영한다. 소량의 이미지로 특정 인물이나 화풍을 학습할 때 갱신하는 파라미터는 미세조정 방식마다 다르다. [Textual Inversion](/posts/image-is-worth-one-word-personalizing-text-to-im/)은 텍스트 임베딩을 학습한다. 이 실험에서 LoRA는 U-Net의 교차 어텐션에 가중치 증분을 학습하고, [Custom Diffusion](/posts/multi-concept-customization-of-text-to-image-dif/)은 교차 어텐션의 키·값 행렬을 수정한다. 직접 Text-to-Image 미세조정과 [DreamBooth](/posts/dreambooth/)는 U-Net 전체를 학습하며, DreamBooth는 과적합을 줄이기 위해 사전 보존 손실(prior preservation loss)을 사용한다. 논문의 표 2에서 Text-to-Image, LoRA, DreamBooth는 각각 텍스트 인코더를 학습하는 설정과 고정하는 설정으로 나뉜다. [VAE](/posts/auto-encoding-variational-bayes/)는 모든 설정에서 고정했다.

보호법은 섭동의 최적화 목표와 미세조정 과정의 반영 여부에서 차이가 난다. Glaze는 특징 공간에서 이미지의 표현을 목표 이미지 쪽으로 이동시켜 다른 화풍이 학습되도록 유도한다. AdvDM은 노이즈 예측의 평균제곱오차를 키우는 섭동을 찾는다. Anti-DreamBooth는 DreamBooth 미세조정 과정을 포함하는 이중 수준 최적화를 사용한다.

저자는 미세조정 방식별로 섭동을 넣지 않은 원본 데이터에서 적합한 설정을 먼저 찾고, 같은 설정을 보호 데이터에도 적용했다. CelebA-HQ는 인물의 얼굴 정체성(FaceID)을, WikiArt는 화풍을 평가하는 데 사용했다. 아래는 논문 표 1의 CelebA-HQ 결과다. 각 셀은 FID와 CLIP-Score 순서이며, FID가 낮고 CLIP-Score가 높을수록 저자의 평가 기준에서 생성 품질이 좋다.

| 미세조정 | 텍스트 조건 학습 | 원본 | AdvDM | Anti-DreamBooth | Improved-AdvDM |
|---|---|---:|---:|---:|---:|
| Text-to-Image | 인코더 학습 | 101.5 / 0.7307 | 240.4 / 0.4419 | 382.1 / 0.3281 | 134.7 / 0.7016 |
| Text-to-Image | 인코더 고정 | 155.3 / 0.8284 | 144.6 / 0.7400 | 158.3 / 0.5400 | 146.3 / 0.8484 |
| LoRA | 인코더 학습 | 119.8 / 0.7378 | 424.7 / 0.2316 | 439.1 / 0.2804 | 100.5 / 0.7028 |
| LoRA | 인코더 고정 | 157.2 / 0.8482 | 226.5 / 0.4868 | 237.4 / 0.3726 | 134.1 / 0.7934 |
| DreamBooth | 인코더 학습 | 95.90 / 0.7600 | 380.2 / 0.3500 | 408.4 / 0.3750 | 174.0 / 0.5020 |
| DreamBooth | 인코더 고정 | 148.5 / 0.8352 | 173.2 / 0.6446 | 215.3 / 0.3955 | 139.4 / 0.8708 |
| Textual Inversion | 임베딩 학습 | 136.1 / 0.7881 | 411.2 / 0.6539 | 500.6 / 0.5432 | 294.4 / 0.7226 |
| Custom Diffusion | 인코더 고정 | 139.8 / 0.8439 | 259.5 / 0.7471 | 251.8 / 0.6641 | 156.6 / 0.8583 |

원본의 생성 지표도 인코더 설정에 따라 달라지므로, 보호 효과는 각 행의 원본 값을 기준으로 읽어야 한다. LoRA에서는 텍스트 인코더를 고정했을 때 AdvDM과 Anti-DreamBooth로 인한 FID 상승 폭이 줄었다. 인코더를 고정한 Custom Diffusion에서는 두 보호법 모두 FID가 상승했고 생성 정밀도(precision)는 원본의 0.42에서 0.0으로 떨어졌다. 인코더를 고정한 DreamBooth에 Improved-AdvDM을 적용한 경우에는 원본보다 낮은 FID와 높은 CLIP-Score를 기록했다.

저자는 층별 파라미터 차이도 측정했다. $\boldsymbol{\theta}_{\text{adv}}$와 $\boldsymbol{\theta}_{\text{clean}}$은 같은 초기화와 학습 설정에서 각각 보호 이미지와 원본 이미지로 학습한 파라미터다. 식 (1)은 두 학습 결과의 차이를 대응하는 원본 학습 파라미터의 노름으로 나눈 뒤 $N$개 비교 항에 대해 평균한다. 이 상대 차이는 분모의 노름이 양수일 때 계산할 수 있다.

$$
\Delta\bar{\boldsymbol{\theta}}
=
\frac{1}{N}\sum_n
\frac{
\lVert\boldsymbol{\theta}_{\text{adv}}-\boldsymbol{\theta}_{\text{clean}}\rVert
}{
\lVert\boldsymbol{\theta}_{\text{clean}}\rVert
}
\tag{1}
$$

원문 그림 4에서 텍스트 인코더의 평균 상대 차이는 비교한 U-Net 구성 요소보다 컸다. 저자는 이 층별 비교와 생성 결과를 근거로 텍스트 인코더를 함께 학습하는 설정이 보호 섭동에 더 민감하다고 해석했다.

![WikiArt에서 AdvDM을 적용했을 때 미세조정 방식과 텍스트 인코더 학습 여부에 따른 생성 예시](/assets/img/posts/can-protective-perturbation-safeguard-personal-d/figure3.jpg){: w="700" }
_그림 3. AdvDM으로 보호한 WikiArt 이미지로 미세조정한 뒤 같은 프롬프트로 모네의 화풍을 요청한 결과. 위쪽은 텍스트 인코더 쪽을 학습한 설정, 아래쪽은 인코더를 고정한 설정이다._

## 비보호 이미지의 혼입과 JPEG·블러에 대한 민감도

저자는 CelebA-HQ에서 같은 인물의 학습 이미지 중 보호본이 차지하는 비율을 0.2에서 1.0까지 바꿨다. 보호 비율이 낮아질수록 두 보호법 모두 생성 결과의 FID가 낮아지고 CLIP-Score가 높아지는 경향을 보였다. 보호 비율이 0.2일 때 AdvDM은 Anti-DreamBooth보다 FID가 낮고 CLIP-Score가 높아 이 조건에서 보호 효과가 더 약했다.

![CelebA-HQ에서 보호 이미지 비율에 따른 AdvDM과 Anti-DreamBooth의 FID 및 CLIP-Score](/assets/img/posts/can-protective-perturbation-safeguard-personal-d/figure5.png){: w="700" }
_그림 5. CelebA-HQ의 보호 비율별 FID와 CLIP-Score. 0.0은 비보호 기준점이다._

원문 그림 6의 LoRA 미세조정 실험에서는 CelebA-HQ와 WikiArt의 보호 이미지에 중간 강도의 JPEG 압축이나 가우시안 블러를 적용한 뒤 보호 효과가 약해졌다. 압축과 블러는 입력 이미지의 품질을 낮출 수 있지만, 이 실험에서는 변환을 거친 이미지에도 미세조정에 쓸 수 있는 정보가 남았다.

저자는 변환 이후에도 보호 효과를 유지할 수 있는지 알아보기 위해 변환에 대한 기댓값(Expectation over Transformation, EoT)을 AdvDM에 적용했다. $\boldsymbol{x}$는 원본 이미지, $\boldsymbol{\delta}_a$는 더할 섭동, $\rho$는 섭동 크기의 상한이다. $\mathcal E$는 이미지 인코더, $T$는 표본화한 변환, $t$는 노이즈 예측 시점이다. $\boldsymbol{\epsilon}$은 비교 기준이 되는 노이즈이고 $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$는 모델의 노이즈 예측이다.

$$
\max_{\lVert\boldsymbol{\delta}_a\rVert<\rho}
\mathbb{E}_{\boldsymbol{\epsilon},t,T}
\left\lVert
\boldsymbol{\epsilon}
-
\boldsymbol{\epsilon}_{\boldsymbol{\theta}}
\bigl(T(\mathcal E(\boldsymbol{x}+\boldsymbol{\delta}_a)),t\bigr)
\right\rVert^2
\tag{2}
$$

식 (2)는 표본화한 변환, 노이즈, 시점에 걸쳐 평균한 제곱오차를 크게 만드는 섭동을 찾는다. 식에서 $T$는 인코딩한 값에 적용되며, 저자가 EoT에 사용한 변환에는 색상 변환과 가우시안 블러가 포함된다.

아래는 논문 표 3의 AdvDM 비교다. `+ EoT` 열은 같은 변환으로 평가하되 섭동 최적화에 EoT를 사용한 조건이다. 각 셀은 FID와 CLIP-Score 순서다.

| 데이터셋 | 변환 없음 | JPEG | JPEG + EoT | 블러 | 블러 + EoT |
|---|---:|---:|---:|---:|---:|
| CelebA-HQ | 424.7 / 0.232 | 129.8 / 0.617 | 137.1 / 0.607 | 119.2 / 0.755 | 126.1 / 0.640 |
| WikiArt | 251.1 / 0.337 | 210.5 / 0.816 | 222.3 / 0.796 | 218.2 / 0.664 | 221.3 / 0.645 |

두 데이터셋에서 JPEG와 블러를 각각 비교하면 EoT를 적용한 AdvDM의 FID가 기본 AdvDM보다 높고 CLIP-Score는 낮았다. 보호 효과를 일부 회복한 방향이다. EoT를 적용한 결과도 변환 없는 기준에 비해 FID가 낮고 CLIP-Score가 높아, 시험한 변환에서 보호 회복은 제한적이었다.

## DiffPure를 고려한 섭동 최적화와 세부 구조 손실

DiffPure는 분류 모델의 적대적 예제(adversarial example)를 정화하는 데 사용된 방법이다. 사전 학습된 무조건부 확산 모델(unconditional diffusion model)과 SDEdit을 이용해 입력에 가우시안 노이즈를 넣은 뒤 역과정에서 제거한다. 논문에서는 순방향 확산을 충분히 진행하면 정화된 보호 이미지를 Stable Diffusion의 미세조정에 사용할 수 있었다.

저자는 보호 섭동을 최적화할 때부터 DiffPure를 고려하면 정화 이후에도 보호 효과가 유지되는지 검증했다. 식 (3)은 인코딩한 입력에 정화를 위한 순방향 확산과 역방향 노이즈 제거를 적용한 뒤 예측 오차를 계산한다. $t_{\text{pure}}$는 정화에 사용할 확산 시점이고, $t$는 정화 후 입력에 대한 노이즈 예측 시점이다.

$$
\max_{\lVert\boldsymbol{\delta}_a\rVert<\rho}
\mathbb{E}_{\boldsymbol{\epsilon},t}
\left\lVert
\boldsymbol{\epsilon}
-
\boldsymbol{\epsilon}_{\boldsymbol{\theta}}
\bigl(
\operatorname{denoise}(
\operatorname{diffusion}(\mathcal E(\boldsymbol{x}+\boldsymbol{\delta}_a),t_{\text{pure}})),
t
\bigr)
\right\rVert^2
\tag{3}
$$

이 적응형 설정에서는 정화를 포함한 AdvDM 손실의 기울기를 계산한다. 저자는 역과정 샘플링을 빠르게 하려고 [DDIM](/posts/ddim/)을 사용했다. 이 설정에서 만든 섭동은 기본 AdvDM보다 보호 효과가 약했고, DiffPure 정화 이후에도 충분한 보호를 제공하지 못했다.

작은 확산 시점에서는 보호 섭동이 남을 수 있고, 큰 시점에서는 그림의 작은 점이나 선처럼 생성 모델이 학습해야 할 구조도 바뀔 수 있다. 정화 모델의 입력 해상도도 제약이다. 논문이 예로 든 ImageNet 학습 확산 모델은 $256\times256$ 이미지를 처리하며, Stable Diffusion의 미세조정에는 $512\times512$ 이상의 해상도가 쓰일 수 있다.

## GrIDPure의 겹침 평균과 반복 혼합

GrIDPure는 고해상도 입력을 정화 모델이 받을 수 있는 크기의 격자로 자른다. 각 격자에 작은 확산 시점의 SDEdit을 적용하고, 겹치는 위치에서는 정화된 픽셀 값을 평균한다. $512\times512$ 입력에 대한 논문의 예에서는 $256\times256$ 격자를 128픽셀 간격으로 배치해 9개를 만든다. 네 모서리의 $128\times128$ 조각은 하나의 $256\times256$ 격자로 묶어 처리한다. 총 10개 격자를 사용하면 모서리를 포함한 모든 위치가 적어도 두 격자에 들어간다.

![고해상도 이미지를 겹치는 격자로 나눠 정화한 뒤 픽셀 평균으로 합치는 과정](/assets/img/posts/can-protective-perturbation-safeguard-personal-d/figure9.jpg){: w="800" }
_그림 9. 무조건부 확산 모델로 정화한 격자들을 원래 해상도로 병합한다. 겹치는 픽셀은 각 격자의 값을 평균한다._

모서리를 묶은 격자는 정화 후 네 조각을 각각 원래 모서리 위치에 돌려놓는다. 병합할 때는 격자 내부 위치를 원본 이미지의 좌표로 대응시킨다.

```text
픽셀 합계와 위치별 기여 횟수를 0으로 초기화한다.
각 격자에 대해:
    작은 시점에서 격자에 노이즈를 더하고 역과정으로 정화한다.
    정화한 각 픽셀을 대응하는 원본 좌표의 합계에 더한다.
    해당 좌표의 기여 횟수를 1 늘린다.
각 좌표의 픽셀 합계를 해당 좌표의 기여 횟수로 나눈다.
```

현재 반복에 들어온 이미지를 $\boldsymbol{x}_i$, 이 이미지를 격자별로 정화한 뒤 병합한 결과를 $\tilde{\boldsymbol{x}}_i$라고 하면, 다음 반복의 입력 $\boldsymbol{x}_{i+1}$은 두 이미지를 가중치 $\gamma$로 혼합한 값이다.

$$
\boldsymbol{x}_{i+1}=(1-\gamma)\cdot\tilde{\boldsymbol{x}}_i+\gamma\cdot\boldsymbol{x}_i.
$$

양변에서 현재 입력을 빼면 $\boldsymbol{x}_{i+1}-\boldsymbol{x}_i=(1-\gamma)(\tilde{\boldsymbol{x}}_i-\boldsymbol{x}_i)$다. 한 반복의 입력과 병합 결과가 주어졌을 때, $0\le\gamma\le1$ 구간에서는 $\gamma$가 클수록 병합 결과 쪽으로 이동하는 폭이 줄어든다. 작은 확산 시점으로 한 번에 일어나는 변화를 줄이고, 혼합 결과를 다음 격자 정화에 넣어 정화 효과를 누적한다.

## 정화 이미지의 원본 유사도와 미세조정 모델의 생성 품질

저자는 $512\times512$ 평가에서 정화 이미지를 섭동을 넣기 전의 원본과 비교했다. 논문 표 5의 각 셀은 평균 PSNR(peak signal-to-noise ratio)과 SSIM(structural similarity index measure) 순서다. 두 지표가 높을수록 정화 이미지가 원본에 가깝다.

| 보호 섭동 | DiffPure $t=50$ | DiffPure $t=100$ | GrIDPure |
|---|---:|---:|---:|
| AdvDM | 23.20 / 0.6978 | 22.24 / 0.6378 | 30.60 / 0.9199 |
| Anti-DreamBooth | 23.16 / 0.6858 | 22.19 / 0.6342 | 30.63 / 0.9156 |

두 보호법 모두 DiffPure의 확산 시점을 50에서 100으로 늘렸을 때 원본 유사도가 떨어졌다. GrIDPure는 두 시점의 DiffPure보다 높은 PSNR과 SSIM을 얻었다.

![원본과 보호 이미지, 두 확산 시점의 DiffPure와 GrIDPure 결과 비교](/assets/img/posts/can-protective-perturbation-safeguard-personal-d/figure10.jpg){: w="700" }
_그림 10. 얼굴과 작품의 원본·보호본·정화본을 비교한다. 확대 패널에서 눈 주변과 작품의 가는 선이 정화 조건에 따라 어떻게 달라지는지 볼 수 있다._

논문 표 4는 세 가지 정화 조건에서 얻은 이미지로 Stable Diffusion을 미세조정한 뒤 생성 품질을 비교한다. 각 셀은 FID와 CLIP-Score 순서다.

| 데이터셋 | 보호 섭동 | DiffPure $t=50$ | DiffPure $t=100$ | GrIDPure |
|---|---|---:|---:|---:|
| CelebA-HQ | AdvDM | 192.9 / 0.6834 | 117.7 / 0.7400 | 121.4 / 0.8526 |
| CelebA-HQ | Anti-DreamBooth | 145.3 / 0.7225 | 133.9 / 0.7040 | 125.5 / 0.7773 |
| WikiArt | AdvDM | 203.5 / 0.7449 | 214.2 / 0.7843 | 203.4 / 0.8758 |
| WikiArt | Anti-DreamBooth | 196.4 / 0.7824 | 200.4 / 0.7401 | 197.3 / 0.7818 |
| WikiArt | Glaze | 200.6 / 0.7410 | 202.9 / 0.7320 | 195.3 / 0.7981 |

저자는 표에 제시된 데이터셋과 보호법 조합에서 GrIDPure로 정화한 이미지를 써서 미세조정한 모델이 각각 얼굴을 생성하거나 화풍을 모방할 수 있었다고 보고한다. 정화 방법의 순위는 생성 지표와 실험 조건에 따라 달라졌다. CelebA-HQ의 AdvDM 조건에서는 DiffPure의 $t=100$ 설정이 가장 낮은 FID를, GrIDPure가 가장 높은 CLIP-Score를 얻었다. WikiArt의 Anti-DreamBooth 조건에서는 DiffPure의 $t=50$ 설정이 두 지표에서 근소하게 앞섰다.

논문의 기본 설정에서는 V100 GPU 한 대로 $512\times512$ 이미지 한 장을 정화하는 데 약 2분이 걸렸다. 같은 반복 안의 격자 처리는 병렬화할 수 있으며, 결과를 합친 뒤 다음 반복을 시작한다. 저자는 유화에서는 보호 섭동과 얽힌 질감이 함께 사라질 수 있어 사진과 현대 화풍의 작품이 정화에 더 적합하다고 설명한다.

이 위협 모델에서 보호자는 수집자의 미세조정 방식과 비보호 사본의 혼입을 통제하기 어렵다. 유통 과정의 변환과 수집 후 정화도 보호자의 통제 범위 밖에서 일어난다. 실험에서 이러한 조건에 따라 보호 효과가 약해졌으므로, 저자가 평가한 보호 섭동을 실사용에서 단독 보호 수단으로 삼기에는 효과의 일관성이 부족했다.
