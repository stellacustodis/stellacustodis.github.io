---
title: "EditAR: Unified Conditional Generation with Autoregressive Models"
seo_title: "EditAR 논문 리뷰: 자기회귀 모델로 통합한 이미지 편집과 조건부 생성"
date: 2026-11-24 04:19:07 +0900
permalink: /posts/editar-unified-conditional-generation-with-autor/
categories:
  - AI
  - Paper Review
tags: [paper-review, autoregressive, image-editing, conditional-generation, knowledge-distillation]
description: "EditAR는 이미지 편집과 깊이·경계·분할 조건부 생성을 하나의 자기회귀 모델로 처리한다. 이미지 토큰 조건화와 DINOv2 증류를 살펴보고, 편집 지시 반영과 원본 보존, 생성 품질과 조건 재현이 실험에서 어떻게 달라지는지 비교한다."
related: [vqgan]
paper:
  authors: "Jiteng Mu, Nuno Vasconcelos, Xiaolong Wang"
  venue: "CVPR 2025"
  presentation: "Poster"
  institutions: ["UC San Diego", "NVIDIA"]
  arxiv: "https://arxiv.org/abs/2501.04699"
---

## LlamaGen에 조건 이미지를 더하는 이유

사진을 편집할 때는 지시가 가리키는 부분을 바꾸면서 원본의 나머지 내용을 보존해야 한다. 깊이 지도나 경계에서 이미지를 생성할 때는 입력이 지정한 구조를 따르면서 색과 질감을 채워야 한다. EditAR는 이미지와 텍스트를 조건으로 받아 출력 이미지의 다음 토큰을 예측하는 하나의 자기회귀(autoregressive) 모델로 두 종류의 작업을 처리한다. [EditAR 프로젝트 페이지](https://jitengmu.github.io/EditAR/)

확산 모델의 반전(inversion) 기반 편집은 원본을 잠재 노이즈나 임베딩으로 옮긴 뒤, 원본 내용을 보존하면서 지시에 맞춰 이미지를 다시 생성한다. [Null-text Inversion](/posts/null-text-inversion/)처럼 잠재 표현을 최적화하는 방식은 재구성 품질을 높이는 데 추가 계산과 시간을 쓴다. [InstructPix2Pix](/posts/instructpix2pix/)는 원본 이미지와 편집 지시를 모델에 직접 넣는 방식으로 학습한다. 경계나 깊이 지도에서 이미지를 만드는 과제에서는 ControlNet처럼 조건별 매개변수를 학습하거나, UniControl처럼 여러 구조 조건을 한 모델에서 처리하는 설계가 쓰였다.

EditAR의 출발점인 [LlamaGen](/posts/autoregressive-model-beats-diffusion-llama-for-s/)은 텍스트에서 이미지 토큰을 생성한다. EditAR는 원본 이미지나 구조 지도도 조건으로 전달하기 위해 조건 이미지를 출력 이미지와 같은 방식으로 토큰화하고, 출력 토큰을 생성하기 전에 모델에 입력한다. [MaskGIT](/posts/maskgit-masked-generative-image-transformer/)의 반복 마스크 복원과 VAR의 다음 스케일 예측은 생성 단위를 바꾼다. EditAR는 LlamaGen의 다음 토큰 예측을 유지한다.

## 조건 이미지와 출력 이미지의 위치 임베딩

벡터 양자화 오토인코더(VQ-Autoencoder)는 이미지 $I \in \mathbb{R}^{H \times W \times 3}$를 잠재 특징 맵 $z \in \mathbb{R}^{h \times w \times n_z}$로 바꾼다. 잠재 격자의 각 위치에 있는 $n_z$차원 벡터를 코드북에서 가장 가까운 벡터의 인덱스로 치환하면 길이 $n=hw$인 토큰열이 된다. 디코더 $D_I$는 인덱스에 해당하는 코드북 벡터로 이미지를 복원한다. 실험에서는 $512 \times 512$ 이미지를 축소 비율 16으로 인코딩한다. 잠재 격자는 $32 \times 32$이므로 이미지 한 장당 1,024개 토큰이 나온다. 코드북에는 16,384개 항목이 있고 각 벡터는 8차원이다.

출력 토큰열을 $s=(s_1,\ldots,s_n)$, $i$번째 토큰 앞에 놓인 출력 토큰을 $s_{<i}$, 텍스트 인코더가 만든 임베딩열을 $c_T$라고 하자. 각 $s_i$의 후보는 코드북 인덱스다. 식 (1)은 주어진 텍스트에서 전체 출력 토큰열의 우도를 각 위치의 다음 인덱스 확률의 곱으로 나타낸다. 원문의 좌변 $p(s)$는 주어진 조건을 생략한 표기다.

$$
p(s)=\prod_{i=1}^{n}p(s_i\mid s_{<i},c_T).
\tag{1}
$$

EditAR는 같은 이미지 인코더 $E_I$로 조건 이미지 $I_c$와 타깃 이미지 $I_s$를 각각 인덱스열 $c_{I_c}$와 $s$로 바꾼다. 식 (2)는 모든 출력 위치의 예측에 조건 이미지 인덱스열을 추가한다.

$$
p(s)=\prod_{i=1}^{n}p(s_i\mid s_{<i},c_T,c_{I_c}).
\tag{2}
$$

두 토큰열은 같은 코드북을 사용한다. 트랜스포머는 $c_{I_c}$와 $s$에 서로 다른 위치 임베딩(positional embedding)을 적용해 조건 토큰열과 출력 토큰열을 구분한다. 학습에서는 정답 이미지에서 가져온 앞쪽 인덱스 $s_{<i}$를 입력하고, 다음 인덱스의 예측을 정답 $s_i$와 비교한다.

입력 종류는 프롬프트에 명시한다. 사진 편집에는 수정 지시를 그대로 쓰고, 깊이 지도에서 이미지를 생성할 때는 깊이 조건임을 알리는 문구와 생성할 이미지의 설명을 함께 준다. 경계 지도와 분할 마스크에도 같은 방식으로 조건 종류를 지정한다.

![조건 이미지의 인덱스와 지시 임베딩을 받아 출력 인덱스를 예측하는 EditAR 구조](/assets/img/posts/editar-unified-conditional-generation-with-autor/figure2.jpg){: w="800" }
_그림 2. 조건 이미지와 지시가 자기회귀 모델에 들어간다. 학습에서는 타깃 이미지의 특징을 증류에 쓰고, 추론에서는 생성한 인덱스를 VQ 디코더로 복원한다._

## DINOv2 특징을 이용한 증류 손실

EditAR는 다음 토큰 예측과 함께 지식 증류(knowledge distillation)를 사용해 트랜스포머의 특징에 시각적 의미가 반영되도록 학습한다. 학습 중 [DINOv2](/posts/dinov2-learning-robust-visual-features-without-s/) 특징 인코더 $E_{\mathrm{distill}}$는 타깃 이미지에서 마지막 은닉층 특징을 추출한다. 트랜스포머 $F$의 마지막 은닉층 특징은 단일 합성곱 층으로 구성된 정렬 네트워크 $A$를 거쳐 DINOv2 특징과 차원을 맞춘다. 식 (3)의 평균제곱오차(MSE)는 정렬한 트랜스포머 특징과 타깃 이미지 특징의 차이를 측정한다.

$$
L_{\mathrm{distill}}
=\mathrm{MSE}\!\left(A(F(\cdot)),E_{\mathrm{distill}}(\cdot)\right).
\tag{3}
$$

$$
L=L_{\mathrm{CE}}+\lambda_{\mathrm{distill}}L_{\mathrm{distill}}.
\tag{4}
$$

식 (2)의 토큰열 우도에 음의 로그를 취하면 위치별 정답 인덱스에 부여한 음의 로그확률의 합이 된다. 이 값을 학습 예제에 대해 평균한 항이 식 (4)의 교차 엔트로피(cross-entropy) $L_{\mathrm{CE}}$다. 논문은 증류 손실에 곱하는 계수 $\lambda_{\mathrm{distill}}$을 0.5로 둔다. 사전 학습된 LlamaGen GPT-XL에서 $F$를 초기화해 $F$와 $A$를 최적화하고, 텍스트 인코더 Flan-T5-XL과 DINOv2는 고정한다. Flan-T5-XL은 120개 임베딩을 출력하고, GPT-XL은 36층에 임베딩 차원 1,280을 사용한다.

편집 학습에는 스타일·객체·색·재질 변경을 포함한 SEED-Data-Edit-Unsplash 150만 예제와 객체 추가·삭제에 쓰는 PIPE 180만 예제를 사용한다. PIPE의 객체 추가 쌍은 50% 확률로 원본과 타깃을 맞바꾸고 지시도 추가에서 삭제로 바꾼다. 변환 학습에는 분할 마스크용 COCOStuff와 경계·깊이 지도용 MultiGen-20M을 쓴다. 전체 학습에서 변환 과제 세 가지는 각각 15%, PIPE는 25%, SEED-Data-Edit-Unsplash는 30%의 비율로 샘플링한다. 배치 크기는 64이며 A100 GPU 8개에서 40,000회 학습한다. AdamW의 학습률은 $10^{-4}$로 고정한다.

## 조건 드롭아웃과 다음 토큰 가이던스

학습 예제의 5%는 텍스트 조건을, 별도의 5%는 이미지 조건을, 또 다른 5%는 두 조건을 모두 비운다. 이미지 조건이 비는 예제에는 무조건 이미지 임베딩을 사용한다. 논문 식 (5)의 분류기 없는 가이던스(classifier-free guidance, CFG)는 이미지 조건과 현재 출력 접두열을 고정한다. 텍스트를 비웠을 때의 로그확률을 기준으로 삼고, 텍스트를 넣었을 때의 로그확률에서 기준값을 뺀 차이에 $\eta$를 곱해 기준값에 더한다.

추론은 빈 출력 토큰열에서 시작한다. 가이던스를 적용해 다음 인덱스를 샘플링하고 출력열 뒤에 붙이면, 그 인덱스가 다음 예측의 조건이 된다. 실험 해상도에서는 출력 인덱스 1,024개를 순차적으로 생성한다. VQ 디코더는 완성된 인덱스열을 이미지로 복원한다.

## PIE-Bench에서 갈린 편집 정합도와 배경 보존

PIE-Bench는 10가지 편집 유형을 포함한 700개 예제로 구성된다. EditAR와 순전파(feed-forward) 비교 모델은 원본 이미지와 편집 지시를 받는다. 반전 기반 비교 모델은 원본 이미지와 함께 원본 프롬프트와 타깃 프롬프트를 사용한다. 평가는 $512 \times 512$에서 이뤄진다. 배경 지표는 주석 마스크를 이용해 편집 영역 바깥의 보존 정도를 측정한다. [CLIP](/posts/transferable-visual-models-from-natural-language/) 유사도는 타깃 텍스트와의 정합도를 전체 이미지와 편집 영역에서 각각 계산한다. 편집 영역을 평가할 때는 마스크 바깥을 검게 가린다.

**표 1. PIE-Bench 편집 결과.** 위쪽 다섯 행은 반전 기반 방법이며 아래쪽 세 행은 순전파 방법이다. 구조 거리는 DINO-ViT 특징의 자기유사성을 이용한다. 각 지표의 배율은 논문의 보고 방식을 따른다.

| 방법 | 기반 모델 | 구조 거리 ($\times 10^3$) ↓ | 배경 PSNR ↑ | 배경 LPIPS ($\times 10^3$) ↓ | 배경 MSE ($\times 10^4$) ↓ | 배경 SSIM ($\times 10^2$) ↑ | 전체 CLIP ($\times 10^2$) ↑ | 편집 CLIP ($\times 10^2$) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Prompt-to-Prompt | SD1.4 | 69.43 | 17.87 | 208.80 | 219.88 | 71.14 | 25.01 | 22.44 |
| Null-text Inversion | SD1.4 | 13.44 | 27.03 | 60.67 | 35.86 | 84.11 | 24.75 | 21.86 |
| PnP Inversion | SD1.4 | 11.65 | 27.22 | 54.55 | 32.86 | 84.76 | 25.02 | 22.10 |
| Pix2Pix-Zero | SD1.4 | 61.68 | 20.44 | 172.22 | 144.12 | 74.67 | 22.80 | 20.54 |
| MasaCtrl | SD1.4 | 28.38 | 22.17 | 106.62 | 86.97 | 79.67 | 23.96 | 21.16 |
| InstructPix2Pix | SD1.5 | 107.43 | 16.69 | 271.33 | 392.22 | 68.39 | 23.49 | 22.20 |
| MGIE | SD1.5 | 67.41 | 21.20 | 142.25 | 295.11 | 77.52 | 24.28 | 21.79 |
| EditAR | LlamaGen | 39.43 | 21.32 | 117.15 | 130.27 | 75.13 | 24.87 | 21.87 |

표 1의 순전파 세 방법 중 EditAR는 구조 거리, 배경 PSNR·LPIPS·MSE, 전체 CLIP에서 가장 좋은 값을 보였다. 편집 영역 CLIP은 InstructPix2Pix가, 배경 SSIM은 MGIE가 가장 높았다. 원본 프롬프트를 사용하는 PnP Inversion은 구조 거리와 네 가지 배경 보존 지표에서 EditAR보다 앞선다.

![찻잔 색상 변경과 객체 제거 등에서 EditAR와 편집 비교 모델의 출력](/assets/img/posts/editar-unified-conditional-generation-with-autor/figure3.jpg){: w="800" }
_그림 3. 찻잔 색상 변경과 허스키 제거 등에서 지시 대상의 변화와 주변부의 보존을 함께 비교한다._

부록 표 3의 MagicBrush는 EditAR보다 배경 PSNR이 높고 편집 영역 CLIP은 낮다. SEED-X-Edit은 전체와 편집 영역 CLIP에서 EditAR보다 높다. 저자들이 EditAR의 편집 학습에 사용한 두 데이터셋으로 InstructPix2Pix를 별도로 미세 조정한 실험에서는 편집 영역 CLIP이 19.97이었다.

## 깊이·경계·분할에서 FID와 조건 재현이 갈린다

이미지 변환은 과제마다 검증 예제 5,000개로 평가한다. 깊이와 Canny 경계는 MultiGen-20M을, 분할 마스크는 COCOStuff를 쓴다. Canny의 임계값은 100과 200이다. FID는 생성 이미지 집합과 실제 이미지 집합의 특징 분포 차이를 비교하는 지표다. 논문은 $512 \times 512$ 이미지에서 Clean-FID로 이 값을 계산한다. 입력 조건의 재현은 깊이 RMSE, 경계 SSIM, 분할 mIoU로 각각 평가한다.

**표 2. 이미지 변환 결과.** 대시는 논문 표에 결과가 기재되지 않은 칸이다.

| 방법 | 기반 모델 | 깊이 RMSE ↓ | 깊이 FID ↓ | 경계 SSIM ($\times 10^2$) ↑ | 경계 FID ↓ | 분할 mIoU ($\times 10^2$) ↑ | 분할 FID ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| T2I-Adapter | SD1.5 | 48.40 | 22.52 | 38.93 | 15.96 | — | — |
| UniControlNet | SD1.5 | 40.65 | 22.27 | 41.55 | 17.14 | — | — |
| UniControl | SD1.5 | 39.18 | 18.66 | 51.71 | 19.94 | — | — |
| ControlNet | SD1.5 | 35.90 | 17.76 | 54.87 | 14.73 | 27.46 | 21.33 |
| ControlNet++ | SD1.5 | 28.32 | 16.66 | 57.06 | 18.23 | 34.56 | 19.29 |
| EditAR | LlamaGen | 34.93 | 15.97 | 48.11 | 13.91 | 22.62 | 16.13 |

EditAR는 표 2의 세 과제에서 모두 FID가 가장 낮다. 조건별로 모델을 학습한 ControlNet++는 깊이 RMSE, 경계 SSIM, 분할 mIoU에서 모두 더 좋은 값을 기록한다. 저자들은 EditAR의 생성 이미지에서 분할 마스크가 지정한 의미 범주가 어긋나는 경우도 보고했다.

![구조 조건과 정답 이미지, EditAR 및 비교 모델의 변환 결과](/assets/img/posts/editar-unified-conditional-generation-with-autor/figure4.jpg){: w="800" }
_그림 4. 위에서부터 깊이 지도, 경계 지도, 분할 마스크를 조건으로 사용한 결과다. 각 행은 정답 이미지, 입력 조건, EditAR의 생성 예시 두 개, 비교 모델의 출력을 보여 준다._

## DINOv2 증류와 가이던스 강도의 효과

그림 5는 증류를 끈 설정, DINOv2 증류 손실의 계수를 1.0 또는 0.5로 둔 설정, CLIP 특징으로 증류한 설정을 비교한다. 저자들은 비교한 설정 중 DINOv2에 계수 0.5를 적용한 조합에서 편집 대상의 위치 지정과 지시 반영이 전반적으로 가장 좋았다고 보고했다. 부록 C에서 증류를 끈 모델의 FID는 깊이 16.35, 경계 14.43, 분할 16.52로, 모두 증류를 적용한 표 2의 EditAR보다 높았다.

![장미 색 변경과 스케치 변환에서 증류 모델과 가중치를 비교한 결과](/assets/img/posts/editar-unified-conditional-generation-with-autor/figure5.jpg){: w="700" }
_그림 5. 위쪽은 장미 색 변경이 주변에 미치는 영향을, 아래쪽은 흑백 스케치 지시가 반영되는 정도를 보여 준다._

그림 6은 버섯을 빛나게 만드는 지시에서 $\eta=1.0$, $3.0$, $7.5$를 비교한다. 낮은 값에서는 편집 지시에 대한 반응이 약하고, 높은 값에서는 빛이 배경까지 번지면서 원본 재구성 품질이 떨어진다. 저자들은 지시 정합도와 재구성 품질의 균형을 기준으로 $\eta=3.0$을 사용했다.

![버섯을 빛나게 만드는 편집에서 가이던스 강도 1.0, 3.0, 7.5를 비교한 결과](/assets/img/posts/editar-unified-conditional-generation-with-autor/figure6.jpg){: w="700" }
_그림 6. 같은 지시를 적용하면서 가이던스 강도만 바꾼 정성 비교._

## 단일 이미지 조건과 비강체·3D 편집의 한계

보고된 구현과 실험은 조건 이미지를 한 장씩 받는다. 저자들은 여러 이미지 조건을 함께 입력하는 방식을 확장 가능성으로 제시한다. 비강체(non-rigid) 편집과 3D 편집에서는 어려움을 보고했고, 해당 과제의 학습 데이터 부족을 원인으로 제시했다.
