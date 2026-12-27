---
title: "Image Inversion: A Survey from GANs to Diffusion and Beyond"
seo_title: "이미지 역변환 서베이 논문 리뷰: GAN부터 확산 모델까지"
date: 2026-11-24 00:45:29 +0900
permalink: /posts/image-inversion-a-survey-from-gans-to-diffusion/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-inversion, gan, diffusion-models, image-editing]
description: "GAN의 잠재 코드 추정과 확산 모델의 초기 노이즈 복원을 비교하고, 역변환이 이미지 편집과 복원에서 재구성 충실도·편집 제어·계산 비용에 어떤 영향을 주는지 살핀다."
related: [ddpm, ddim, dit, rectified-flow]
paper:
  authors: "Yinan Chen, Jiangning Zhang, Yali Bi, Xiaobin Hu, Teng Hu, Zhucun Xue, Ran Yi, Yong Liu, Ying Tai"
  venue: "arXiv 2025"
  institutions: ["Zhejiang University", "Tencent", "Southwest University", "Shanghai Jiao Tong University", "Nanjing University"]
  arxiv: "https://arxiv.org/abs/2502.11974v1"
  code: "https://github.com/RyanChenYN/ImageInversion"
---

## 재구성 손실로 정의한 이미지 역변환

이미지 역변환(image inversion)은 사전 학습된 생성 모델로 관찰 이미지를 재구성할 수 있는 잠재 표현을 찾는 과정이다. 이 표현을 조정하면 이미지의 속성이나 스타일을 편집할 수 있다. 이 서베이는 생성적 적대 신경망(generative adversarial network, [GAN](/posts/generative-adversarial-nets/))의 잠재 코드 추정과 확산 모델의 초기 노이즈 복원을 공통 문제로 묶고, 각 접근이 재구성 충실도와 편집 제어, 계산 비용을 어떻게 다루는지 살핀다.

잠재 공간을 $\mathcal Z$, 이미지 공간을 $\mathcal X$라고 두면, 생성 모델 $F$는 잠재 코드 $z\in\mathcal Z$를 이미지 $x\in\mathcal X$로 보낸다. 논문의 식 (1)은 이 생성 방향을 정의한다.

$$
F\colon \mathcal Z\rightarrow\mathcal X,\qquad x=F(z).
$$

역변환에서는 관찰 이미지 $x_0\in\mathcal X$를 고정하고, 생성 결과가 $x_0$에 가까워지는 $z$를 찾는다. 식 (2)에서 최적화 변수는 $z$이고, $\mathcal L$은 생성 결과 $F(z)$와 관찰 이미지 사이의 차이를 재는 손실이다.

$$
z^\ast=\operatorname{argmin}_{z}\mathcal L(F(z),x_0).
$$

픽셀 단위 손실, 지각 손실(perceptual loss), 구조적 유사도(SSIM) 기반 손실은 재구성 차이를 서로 다른 기준으로 측정한다. 같은 입력에서도 손실이 어떤 차이에 민감한지에 따라 최적화가 선호하는 잠재 코드가 달라질 수 있다. 식 (2)는 편집 전 재구성과 입력을 비교하므로, 편집 후에도 원본의 어떤 특성이 유지되는지는 별도로 평가해야 한다.

![확산 모델과 GAN의 역변환 경로, 공통 생성 구조, 계열별 연구 수](/assets/img/posts/image-inversion-a-survey-from-gans-to-diffusion/figure1.png){: w="800" }
_그림 1. 왼쪽부터 확산 모델의 역변환 경로, 역변환의 공통 구조, GAN의 역변환 경로, 계열별 연구 수를 보여준다. 서베이의 집계에서 GAN 연구는 2021년 20편에서 2024년 4편으로 줄었고, 확산 모델 연구는 같은 기간 2편에서 61편으로 늘었다._

## GAN 잠재 코드를 추정하고 보정하는 세 경로

GAN에서는 식 (2)의 $F$ 자리에 생성기 $G$가 들어간다. 식 (3)의 $\mathcal L$은 재구성 차이를 재며, 서베이는 코드의 의미 구조를 유지하거나 코드가 생성기의 잠재 분포에 머물도록 정규화 항을 추가할 수 있다고 설명한다.

$$
z^\ast=\operatorname{argmin}_{z}\mathcal L(G(z),x_0).
$$

**인코더 기반 접근**은 이미지에서 잠재 코드로 가는 매핑을 학습한다. 직접 매핑형은 추론 때 인코더의 순전파로 코드를 구한다. IcGAN은 잠재 코드 $z$와 조건 정보 $y$를 별도 인코더로 추정해 조건부 GAN의 편집에 활용한다. StyleGAN용 e4e는 점진적 오프셋 학습과 적대적 제약을 사용해 인코딩 결과를 StyleGAN의 잠재 공간에 가깝게 유도한다. 원본을 얼마나 잘 재구성하는지와 그 코드로 속성을 얼마나 제어할 수 있는지가 함께 설계 대상이 된다.

**잠재 최적화 접근**은 입력마다 후보 코드로 이미지를 생성하고, $x_0$와의 손실을 계산해 그 값을 줄이는 방향으로 코드를 반복 갱신한다. InvertingGAN은 경사 하강을 사용하고, Image2StyleGAN은 탐색 범위를 StyleGAN의 확장 잠재 공간 $W^+$로 넓힌다. PTI는 잠재 코드 최적화에 생성기의 국소 미세조정(fine-tuning)을 결합한다. 재구성을 입력에 맞춰 조정할 수 있는 범위가 넓어지는 만큼 입력별 반복 계산이 처리 시간에 더해진다.

**하이브리드 접근**은 인코더의 추정치를 최적화의 시작점으로 사용하는 방식으로 대표된다. iGAN은 예측기와 최적화를 결합해 대화형 편집에 활용한다. SDIC는 잠재 코드와 생성기를 거치며 손실되는 정보를 보완하기 위해 공간·문맥 불일치 맵을 학습한다. StyleFeatureEditor는 역변환기와 특징 편집기를 두 단계로 학습해 고차원 특징 공간에서 세부를 복원하고 편집할 수 있게 설계한다.

## 확산 궤적의 초기 노이즈와 조정 대상

[DDPM](/posts/ddpm/)과 [DDIM](/posts/ddim/)에서 잠재 확산 모델(latent diffusion model, [LDM](/posts/ldm/))로 이어지는 계열에서는 여러 번의 노이즈 제거가 이미지를 만든다. $T$를 총 시점 수, $z_t$를 시점 $t$의 잠재 변수로 두면, 생성은 초기 노이즈 $z_T$에서 출발해 $t$를 낮추는 방향으로 진행된다. 역변환은 관찰 이미지 $x_0$를 재구성하는 데 쓸 초기 노이즈를 찾는다. 서베이는 이 목표를 식 (5)로 나타내고, 식 (6)처럼 시점별 잠재 변수에 대한 문제로 나눌 수 있다고 설명한다.

$$
z_T^\ast=\operatorname{argmin}_{z_T}\mathcal L(z_T,x_0).
$$

$$
z_t^\ast=\operatorname{argmin}_{z_t}\mathcal L(z_t,x_0).
$$

두 식의 $\mathcal L$은 해당 잠재 상태에서 얻은 재구성이 관찰 이미지 $x_0$에 가까워지도록 한다는 목표를 요약한다. 개별 방법은 임베딩이나 모델 파라미터 등 잠재 상태 이외의 요소를 조정하기도 한다.

**추가 학습 없이 적용하는 방식(training-free)**에서도 사전 학습 모델의 가중치를 고정한 채 입력별 최적화를 수행할 수 있다. Null-Text Inversion은 DDIM 역변환을 이용하고 무조건부 텍스트 임베딩을 최적화한다. Negative-prompt Inversion은 그 임베딩을 네거티브 프롬프트 임베딩으로 치환해 임베딩 최적화 절차를 없앤다. BIRD는 블라인드 이미지 복원을 위해 초기 노이즈 자체를 최적화한다. 편집 제어에서는 [Prompt-to-Prompt](/posts/prompt-to-prompt-image-editing-with-cross-attent/)가 교차 어텐션(cross-attention) 맵을 조정하고, StyleID가 자기 어텐션(self-attention) 특징 치환과 초기 노이즈 조정을 스타일 전이에 사용한다.

**미세조정 방식**은 특정 피사체나 작업에 모델 파라미터를 맞춘다. [DreamBooth](/posts/dreambooth/)는 소수의 참조 이미지로 특정 피사체를 희귀 식별자에 연결하고, 클래스 사전 보존(prior preservation) 손실로 해당 클래스의 생성 다양성을 유지하도록 한다. CLiC는 미세조정과 교차 어텐션 최적화를 결합해 한 이미지에서 배운 국소 시각 개념을 새 이미지 생성에 활용한다. 피사체나 개념에 모델을 맞추는 데 추가 학습 비용이 든다.

**추가 학습 모듈 방식**은 작업에 필요한 기능을 별도 구성 요소에 맡긴다. DETEX는 피사체 임베딩을 미세조정하면서 학습 가능한 속성 매퍼로 배경과 자세 정보를 분리한다. [TurboEdit](/posts/turboedit-text-based-image-editing-using-few-ste/)는 편집에 드는 계산을 줄이기 위해 별도의 인코더를 학습한다.

## DiT의 추론 스텝과 Rectified Flow의 적분 오차

확산 트랜스포머(Diffusion Transformer, [DiT](/posts/dit/)) 기반의 DiT4Edit는 DPM-Solver로 추론 스텝 수를 줄이고, 패치 병합(patch merging)으로 추론 중 계산을 줄인다. 자기 어텐션과 교차 어텐션도 함께 제어해 이미지 배치와 편집 일관성을 다룬다. Stable Flow는 편집에 관여하는 층을 골라 어텐션 특징을 주입해 수정 대상 밖의 영역을 보존한다.

Rectified Flow 계열에서는 이미지와 잠재 상태 사이를 잇는 벡터장과 적분 절차가 설계 대상이 된다. RF Inversion은 확률적 미분방정식과 동적으로 제어하는 벡터장을 사용해 추가 파라미터 학습 없이 역변환과 편집을 수행한다. 샘플러 RF-Solver는 고차 테일러 전개로 상미분방정식(ordinary differential equation, ODE)의 수치 적분 오차를 줄인다. 서베이는 이 샘플러를 활용해 편집 후에도 원본 구조를 보존하는 사례를 소개한다.

## 편집 신호와 보존 대상에 따른 작업 분류

객체 교체에서는 편집 대상 주변의 장면을, 개인화에서는 배경이나 화풍을 바꾸더라도 피사체의 특성을 보존하는 것이 중요하다. 아래 표는 원문의 표 1에서 작업별 대표 기법을 골라 정리한 것이다.

| 작업 | 대표 방법 |
|---|---|
| 객체 편집 | Prompt-to-Prompt, Null-Text Inversion, EDICT |
| 속성 편집 | 잠재 방향은 iGAN, Image2StyleGAN, e4e. 프롬프트는 HyperEditor, Prompt-to-Prompt |
| 스타일 전이 | 참조 이미지는 Image2StyleGAN, InST, StyleID. 의미 정보는 HyperEditor, StyleDiffusion |
| 이미지 개념 분리 | CLiC |
| 공간 편집 | DiffEditor, DesignEdit |
| 제어 가능한 이미지 생성 | FreeControl |
| 개인화 생성 | 단일 참조는 FaceChain-SuDe. 복수 참조는 DreamBooth, DETEX |
| 이미지 복원 | 초해상도는 BIRD, InvSR. 잡음 제거는 BIRD. 인페인팅은 DIEGAN, TurboEdit, Blended Diffusion. 흐림 제거는 BIRD |
| 이미지 합성 | 피사체 교체는 Photoswap. 이미지 요소 붙여넣기는 TF-ICON, TIGIC |

PIE-bench는 이미지 700장과 편집 유형 10종을 포함하며, 원본·목표 설명과 편집 지시, 편집 영역 마스크를 제공한다. 이 마스크를 사용하면 바꾸려는 영역과 보존하려는 영역을 나누어 편집 결과를 살필 수 있다. 얼굴 속성 편집에는 FFHQ와 속성 레이블을 갖춘 CelebA-HQ가 쓰인다. 복합 장면에서는 MS COCO의 설명과 객체 주석이 편집 대상을 구체화하고, LAION은 이미지와 텍스트의 관계를 학습하는 데이터의 예로 제시된다.

## 프레임 일관성에서 모달리티 간 의미 보존까지

비디오에서는 프레임별 재구성과 함께 시간적 일관성을 유지해야 한다. RIGID는 시간 인코더와 자기지도 제약으로 프레임 사이의 일관성을 학습한다. Videoshop은 첫 프레임에서 지정한 편집을 노이즈 외삽과 잠재 상태 정규화로 뒤 프레임에 전파한다. 오디오의 MusicMagus는 확산 모델의 잠재 공간과 교차 어텐션 제약을 사용해 텍스트로 음악을 편집한다. 3D 얼굴 편집의 E3DGE는 전역 코드와 픽셀에 정렬된 국소 특징으로 거친 형상과 세부 텍스처를 다룬다. 의료 영상의 TPDM은 서로 수직인 두 2D 확산 모델을 결합해 3D 데이터 분포를 모델링한다.

저자들은 픽셀 단위로 원본에 지나치게 맞춘 잠재 코드에서 이후 편집의 제어력이 떨어질 수 있다고 지적한다. 세부와 전역 구조를 함께 담는 다중 스케일 잠재 표현은 이 문제에 대응하는 연구 방향이다. 고해상도에서 커지는 반복 계산 부담에는 잠재 공간의 직접 매핑이나 계층적 최적화를 제안한다. 이미지와 텍스트의 잠재 표현을 함께 조정해 모달리티를 오갈 때 의미를 보존하는 문제도 남아 있다. 저자들은 학습 데이터의 인종·성별 속성 분포가 역변환 결과의 편향으로 이어질 수 있다는 점에서, 역변환 과정 자체에 공정성 제약을 도입하는 방향도 제시한다.
