---
title: "Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding"
seo_title: "Imagen 논문 리뷰: 큰 언어 모델로 사실적인 이미지 생성하기"
date: 2026-11-30 01:02:44 +0900
permalink: /posts/photorealistic-text-to-image-diffusion-models-wi/
categories:
  - AI
  - Paper Review
tags: [paper-review, text-to-image, diffusion, classifier-free-guidance, super-resolution]
description: "Imagen이 고정된 T5-XXL과 계단식 확산으로 고해상도 이미지를 생성하는 과정을 살펴본다. 동적 임계값 처리의 역할과 COCO·DrawBench 평가 결과를 정리한다."
related: [hierarchical-text-conditional-image-generation-w, cfg-manifold-constrained-classifier-free-guidanc]
paper:
  authors: "Chitwan Saharia, William Chan, Saurabh Saxena, Lala Li, Jay Whang, Emily Denton, Seyed Kamyar Seyed Ghasemipour, Burcu Karagol Ayan, S. Sara Mahdavi, Raphael Gontijo-Lopes, Tim Salimans, Jonathan Ho, David J Fleet, Mohammad Norouzi"
  venue: "NeurIPS 2022"
  presentation: "Poster"
  institutions: ["Google Research", "University of Toronto", "Vector Institute"]
  notable_authors: ["Mohammad Norouzi", "Tim Salimans", "David J. Fleet"]
---

## $64 \times 64$에서 $1024 \times 1024$로 이어지는 Imagen

Imagen은 텍스트를 조건으로 $64 \times 64$ 이미지를 생성한 뒤 두 초해상도 확산 모델을 거쳐 $256 \times 256$, $1024 \times 1024$로 해상도를 높인다. 세 모델은 텍스트만으로 사전학습한 T5-XXL의 임베딩 시퀀스를 조건으로 받는다. 초해상도 모델은 텍스트와 함께 앞 단계에서 생성한 이미지도 받으므로, 해상도를 높이는 단계에서도 프롬프트를 반영할 수 있다.

## T5 임베딩 시퀀스를 참조하는 교차 어텐션

텍스트-이미지 생성에서 장면의 주제가 맞아도 색과 물체의 대응, 개수, 공간 관계는 틀릴 수 있다. 이미지-텍스트 쌍으로 학습한 CLIP은 시각적으로 관련된 표현을 학습한다. T5처럼 텍스트 전용 말뭉치로 사전학습한 모델은 더 넓은 텍스트 분포를 접한다. 저자들은 BERT, T5, CLIP을 고정 인코더로 비교했다. 인코더를 고정하면 임베딩을 미리 계산할 수 있어 이미지 생성 모델을 학습할 때 인코더 연산과 메모리 사용을 줄일 수 있다.

기본 U-Net은 텍스트 정보를 두 경로로 받는다. 풀링(pooling)으로 얻은 문장 벡터는 확산 시점 임베딩에 더하고, 여러 이미지 해상도에서 교차 어텐션(cross-attention)으로 임베딩 시퀀스 전체를 참조한다. 풀링은 문장 정보를 한 벡터로 모으고, 교차 어텐션은 이미지 특징이 시퀀스의 개별 위치를 참조하게 한다. 저자들의 비교에서는 시퀀스에 대한 교차 어텐션이 평균 풀링이나 어텐션 기반 풀링보다 이미지 충실도와 텍스트 정렬 모두에서 나았다. 풀링과 어텐션에 들어가는 텍스트 임베딩에 층 정규화(layer normalization)를 적용하는 것도 성능에 도움이 됐다.

해상도를 단계적으로 높이는 구성은 GLIDE와 계단식 확산 모델의 흐름을 잇는다. DALL-E 2는 CLIP 표현을 이용하는 확산 사전 모델(diffusion prior)을 거쳐 이미지를 생성한다. Imagen은 고정 텍스트 인코더의 시퀀스를 기본 생성 모델과 두 초해상도 모델에 직접 제공한다.

## 가이던스 외삽과 픽셀 예측의 범위

학습 이미지 $\mathbf{x}$의 각 성분은 $[-1,1]$ 범위에 있고, $\mathbf{c}$는 그 이미지에 대응하는 조건이다. 시점 $t$는 $[0,1]$에서 균일하게 뽑고, $\boldsymbol{\epsilon}$은 표준 가우시안 잡음이다. $\alpha_t$는 원신호를, $\sigma_t$는 잡음을 스케일링해 학습 입력 $\mathbf{z}_t=\alpha_t\mathbf{x}+\sigma_t\boldsymbol{\epsilon}$을 만든다. 모델 $\hat{\mathbf{x}}_\theta$는 이 입력과 조건 $\mathbf{c}$로부터 깨끗한 이미지 $\mathbf{x}$를 예측하도록 학습한다.

$$
\mathbb{E}_{\mathbf{x},\mathbf{c},\boldsymbol{\epsilon},t}
\left[
w_t \left\lVert
\hat{\mathbf{x}}_\theta(\alpha_t\mathbf{x}+\sigma_t\boldsymbol{\epsilon},\mathbf{c})
-\mathbf{x}
\right\rVert_2^2
\right]
\tag{1}
$$

제곱 오차는 예측과 원본의 픽셀 성분별 차이를 모으고, 학습 가중치 $w_t$는 시점별 오차를 손실에 얼마나 반영할지 정한다. 샘플링은 순수 잡음 $\mathbf{z}_1\sim\mathcal{N}(\mathbf{0},\mathbf{I})$에서 시작한다. 각 시점의 깨끗한 이미지 예측을 이용해 $1=t_1>\cdots>t_T=0$ 순서로 잡음이 줄어든 상태를 갱신한다.

Imagen은 분류기 없는 가이던스(classifier-free guidance)를 위해 세 모델 모두에서 학습 중 텍스트 임베딩을 10% 확률로 영벡터로 바꾼다. 추론에서는 같은 $\mathbf{z}_t$에서 텍스트가 있는 예측과 텍스트를 뺀 예측을 계산한다. 초해상도 단계에서는 두 예측에 동일한 저해상도 조건을 사용한다. 식 (1)의 이미지 예측은 $\sigma_t\ne0$인 시점에 $\boldsymbol{\epsilon}_\theta=(\mathbf{z}_t-\alpha_t\hat{\mathbf{x}}_\theta)/\sigma_t$로 바꿔 쓸 수 있다. 원문의 식 (2)는 가이던스 가중치 $w$로 두 잡음 예측을 결합한다.

$$
\tilde{\boldsymbol{\epsilon}}_\theta(\mathbf{z}_t,\mathbf{c})
=
w\boldsymbol{\epsilon}_\theta(\mathbf{z}_t,\mathbf{c})
+
(1-w)\boldsymbol{\epsilon}_\theta(\mathbf{z}_t).
\tag{2}
$$

$\alpha_t$와 $\sigma_t$가 모두 0이 아닌 시점에 식 (2)를 이미지 예측 $(\mathbf{z}_t-\sigma_t\tilde{\boldsymbol{\epsilon}}_\theta)/\alpha_t$에 대입할 수 있다. 두 계수의 합이 $1$이므로 $\mathbf{z}_t$ 항이 소거된다. 텍스트가 있는 이미지 예측을 $\hat{\mathbf{x}}_{\mathrm{cond}}$, 텍스트를 뺀 이미지 예측을 $\hat{\mathbf{x}}_{\mathrm{uncond}}$라고 하면 같은 연산을 이미지 공간에서 다음과 같이 쓸 수 있다.

$$
\hat{\mathbf{x}}_{\mathrm{guided}}
=
\hat{\mathbf{x}}_{\mathrm{cond}}
+
(w-1)
\bigl(\hat{\mathbf{x}}_{\mathrm{cond}}-\hat{\mathbf{x}}_{\mathrm{uncond}}\bigr).
$$

$w=1$이면 텍스트 조건부 예측을 그대로 쓴다. $w>1$이면 텍스트를 뺀 예측에서 조건부 예측을 향하는 방향으로 외삽한다. 저자들은 가중치를 높이면 텍스트 정렬이 좋아지고, 강한 가이던스에서는 과포화로 이미지 충실도가 떨어지는 현상을 관찰했다. 두 예측이 각각 학습 이미지의 범위 안에 있어도 외삽한 성분은 $[-1,1]$을 벗어날 수 있다. 이런 예측이 다음 샘플링 단계에 반복해서 쓰이면서 이미지가 부자연스러워지거나 샘플링이 발산하기도 했다.

정적 임계값 처리(static thresholding)는 가이던스를 적용한 깨끗한 이미지 예측의 각 성분을 $[-1,1]$로 자른다. 이 처리는 빈 이미지 생성을 막는 데 도움이 됐다. 가중치가 더 커지면 경계로 잘리는 성분이 늘어나 과포화와 디테일 손실이 남았다. 동적 임계값 처리(dynamic thresholding)는 매 샘플링 단계의 깨끗한 이미지 예측에서 성분별 절댓값을 모아, 정해진 백분위수에 해당하는 값 $s$를 구한다. $s>1$이면 다음 변환을 적용한다.

$$
\hat{\mathbf{x}}_{\mathrm{guided}}
\longmapsto
\frac{\operatorname{clip}(\hat{\mathbf{x}}_{\mathrm{guided}},-s,s)}{s}.
$$

절댓값이 $s$ 이상인 성분은 부호에 따라 $-1$ 또는 $1$이 되고, 절댓값이 $s$보다 작은 성분은 $1/s$배로 축소된다. 샘플러는 이렇게 조정한 깨끗한 이미지 예측으로 다음 상태를 갱신한다. 저자들의 비교에서 동적 처리는 특히 높은 가이던스 가중치에서 정적 처리보다 이미지 충실도와 텍스트 정렬을 개선했다.

## 저해상도 조건에 잡음을 넣는 두 초해상도 단계

초해상도 모델이 받는 저해상도 이미지에는 앞 단계가 만든 아티팩트가 있을 수 있다. Imagen은 두 초해상도 모델 모두에 잡음 조건 증강(noise conditioning augmentation)을 적용한다. 저해상도 입력을 분산 보존형 가우시안 잡음으로 교란하고, 사용한 증강 수준 `aug_level`도 모델에 함께 전달한다. 학습 중에는 $[0,1]$ 범위에서 증강 수준을 무작위로 고른다. 추론 설정에서는 여러 수준을 비교해 샘플 품질에 맞는 값을 찾는다. `aug_level`은 저해상도 조건의 잡음 수준이고, $t$는 초해상도 모델이 생성 중인 이미지의 확산 시점이다.

```text
text = 고정 T5-XXL 인코더로 프롬프트를 인코딩
image = 기본 확산 모델에서 text를 조건으로 64×64 이미지 샘플링

각 초해상도 단계에 대해 256×256, 1024×1024 순서로:
    aug_level = 해당 단계에서 사용할 증강 수준
    low_res = image에 aug_level에 해당하는 분산 보존형 가우시안 잡음 증강 적용
    image = text, low_res, aug_level을 조건으로 초해상도 이미지 샘플링

image 반환
```

잡음 조건 증강을 넣어 학습한 초해상도 모델은 FID와 CLIP 점수가 개선됐으며, 높은 가이던스 가중치에서도 이점이 나타났다. 저자들은 추론 시에도 저해상도 조건에 잡음을 넣고 가이던스를 높이면 입력의 아티팩트를 줄이면서 서로 다른 초해상도 결과를 생성할 수 있다고 보고했다.

$64 \times 64 \rightarrow 256 \times 256$ 단계는 Efficient U-Net을 쓴다. 저자들이 비교한 기존 U-Net 대비 초당 스텝 수는 2~3배였다. 이 비교에서 Efficient U-Net은 메모리를 덜 사용했고, 수렴과 추론이 빨라졌으며, 생성 샘플 품질도 개선됐다. 마지막 초해상도 모델은 $64 \times 64 \rightarrow 256 \times 256$ 크롭 쌍으로 학습하고, 추론 때는 전체 $256 \times 256$ 입력에서 $1024 \times 1024$ 이미지를 생성한다. 이 모델은 크롭 학습에 맞춰 자기 어텐션(self-attention)을 제거하고 텍스트 교차 어텐션을 유지한다.

기본 실험 설정에서 기본 모델과 두 초해상도 모델의 파라미터 수는 각각 20억, 6억, 4억이다. 세 모델 모두 배치 크기 2,048과 250만 학습 스텝을 사용했다. 저자들은 기본 모델에 TPU v4 256개, 두 초해상도 모델에 대해 TPU v4 128개를 보고했다. 기본 모델에는 초기 비교에서 Adam과 비슷한 성능을 내면서 메모리를 덜 사용한 Adafactor를 적용했다. 초해상도 모델에서는 초기 실험에서 Adafactor가 품질을 떨어뜨려 Adam을 사용했다.

## T5와 U-Net의 규모에 따른 FID와 CLIP 점수

그림 4의 각 곡선은 가이던스 가중치를 바꿨을 때 FID-10K와 CLIP 점수가 어떻게 함께 움직이는지 보여준다. FID는 낮을수록, 텍스트 정렬을 평가하는 CLIP 점수는 높을수록 좋다. 곡선을 비교하면 모델 설정별로 도달한 점수 조합을 가이던스 범위에 걸쳐 볼 수 있다.

저자들은 T5-Small에서 46억 파라미터의 T5-XXL까지 인코더를 키울수록 두 지표가 꾸준히 개선됐다고 보고했다. U-Net을 3억에서 20억 파라미터까지 키우는 것도 샘플 품질에 도움이 됐다. 비교한 Imagen 설정에서는 텍스트 인코더 규모를 늘렸을 때 개선 폭이 더 컸다. 이 결과는 실험에서 사용한 파라미터 규모와 가이던스 범위에 해당한다. 학습 연산량을 맞춘 조건에서의 효율은 별도의 비교가 필요하다.

![텍스트 인코더와 U-Net 규모 및 임계값 처리에 따른 FID-10K와 CLIP 점수 곡선](/assets/img/posts/photorealistic-text-to-image-diffusion-models-wi/figure4.png){: w="800" }
_그림 4. 가이던스 가중치를 바꾸며 인코더 규모, U-Net 규모, 정적·동적 임계값 처리를 비교했다._

## COCO의 FID-30K와 사진 사실성 평가

COCO·DrawBench 평가에서는 Imagen에서 무작위로 얻은 샘플을 후처리나 재순위화 없이 사용했다. MS-COCO 검증 세트에서는 무작위로 뽑은 프롬프트 3만 개에 대해 이미지를 생성하고, 전체 검증 세트의 참조 이미지와 비교해 FID-30K를 계산했다. 원문 표 1의 Imagen 결과는 $256 \times 256$ 해상도에서 얻었다. 가이던스 가중치는 $64 \times 64$ 기본 모델에 1.35, 첫 초해상도 모델에 8.0을 사용했다.

| 모델 | COCO 학습 FID-30K ↓ | 제로샷 FID-30K ↓ |
|---|---:|---:|
| Make-A-Scene | 7.55 | |
| DALL-E | | 17.89 |
| DALL-E 2 | | 10.39 |
| Imagen | | 7.27 |

Imagen은 COCO로 학습하지 않고도 표에 제시한 비교 모델보다 낮은 FID-30K를 기록했다. FID는 생성 이미지 집합과 참조 이미지 집합 사이의 분포 차이를 요약한다. 사람의 지각 품질을 일부만 설명하는 지표이기 때문에 저자들은 사진 사실성과 개별 캡션에 대한 정렬을 사람 평가로도 측정했다.

사람 평가에는 COCO 검증 세트에서 무작위로 뽑은 이미지·캡션 200쌍을 썼다. 사진 사실성은 생성 이미지와 원본 중 어느 쪽이 더 실제처럼 보이는지 고르게 했다. 정렬은 이미지를 하나씩 보여주고 캡션이 이미지를 얼마나 정확하게 묘사하는지 독립적으로 물었다. 정렬 응답은 정확함 100점, 일부 정확함 50점, 부정확함 0점으로 환산했다. 대조 문항의 정답률이 80% 이상인 평가자의 응답을 집계했고, 이미지당 사진 사실성 평가 73건과 정렬 평가 51건을 확보했다. 다음은 원문 표 2의 $256 \times 256$ 이미지 정렬 점수다.

| COCO 평가 집합 | 원본 이미지 정렬 ↑ | Imagen 정렬 ↑ |
|---|---:|---:|
| 전체 | 91.9 ± 0.42 | 91.4 ± 0.44 |
| 사람을 가리키는 단어가 포함된 캡션을 제외 | 92.2 ± 0.54 | 92.1 ± 0.55 |

두 집합 모두 원본과 Imagen의 정렬 점수가 비슷했다. 사진 사실성 비교에서는 원본 이미지가 더 자주 선택됐다. 사람 관련 단어가 들어간 캡션을 제외한 하위 집합에서는 전체 집합보다 Imagen의 선호율이 높았다. 저자들은 이를 인물을 사실적으로 생성하는 능력에 제약이 있다는 단서로 해석했다.

## DrawBench에서 비교한 이미지 충실도와 텍스트 정렬

COCO의 캡션은 프롬프트의 종류가 제한적이어서 여러 물체에 색과 개수를 정확히 배정하거나 드문 단어를 해석하는 능력을 구분하기 어렵다. CLIP 점수 자체에도 물체 개수를 세는 데 한계가 있다. DrawBench는 11개 범주에 걸친 200개 프롬프트로 색, 개수, 공간 관계, 장면 속 글자, 이례적인 상호작용을 검사한다. 긴 묘사, 드문 단어, 오탈자가 들어간 프롬프트도 포함한다.

평가자는 같은 프롬프트에 대해 모델별로 8개씩 생성한 두 이미지 묶음을 본다. 이미지 충실도와 텍스트 정렬 각각에 대해 어느 쪽이 나은지, 차이가 없는지를 선택한다. 전체 범주를 집계했을 때 Imagen은 공개 버전 DALL-E 2, GLIDE, VQ-GAN+CLIP, Latent Diffusion과의 비교에서 두 기준 모두 더 자주 선택됐다.

![DrawBench에서 Imagen과 네 비교 모델의 이미지 충실도 및 텍스트 정렬 선호율](/assets/img/posts/photorealistic-text-to-image-diffusion-models-wi/figure3.png){: w="800" }
_그림 3. 모델 쌍별 사람 평가 선호율과 95% 신뢰구간. 이미지 충실도와 텍스트 정렬을 각각 평가했다._

인코더 비교에서 T5-XXL을 사용한 Imagen과 CLIP을 사용한 Imagen은 COCO 검증 세트의 FID와 CLIP 점수가 비슷했다. 더 복합적인 프롬프트를 사용한 DrawBench 사람 평가에서는 11개 범주 모두에서 T5-XXL을 사용한 쪽이 선호됐다.

## 영어 웹 데이터와 인물 생성에서 드러난 제약

Imagen은 영어 대체 텍스트(alt-text)가 붙은 이미지로 학습했다. 학습 데이터에는 내부 데이터 약 4억 6천만 쌍과 LAION-400M 약 4억 쌍이 포함됐다. 저자들은 웹에서 수집한 자료에 대해 데이터 당사자가 수집과 사용을 인지했는지, 동의를 얻었는지에 관한 문제를 지적했다. 논문이 인용한 LAION-400M 감사에서는 인종 비하 표현, 유해한 고정관념, 노골적인 성적 콘텐츠가 확인됐다. 텍스트 인코더의 사전학습 데이터 역시 별도의 편향 유입 경로다. 저자들은 생성 모델이 데이터 분포의 일부 양상을 빠뜨릴 경우 기존 편향을 더 키울 수 있다고 지적했다.

저자들의 소규모 내부 평가에서는 피부색이 밝은 인물을 생성하는 쪽으로 치우치는 경향과 직업 묘사가 서구의 성별 고정관념을 따르는 경향이 관찰됐다. 활동, 사건, 사물의 묘사에서도 사회·문화적 편향이 나타났다. 저자들은 이를 예비 관찰로 제시했으며, 더 깊은 편향 분석은 후속 과제로 남겼다. 학습 데이터의 한계와 괴롭힘·허위정보 유포 등 악용 가능성을 고려해 논문 발표 시점에는 코드와 공개 데모의 배포를 보류했다.
