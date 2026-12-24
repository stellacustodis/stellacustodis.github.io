---
title: "CompoDiff: Versatile Composed Image Retrieval With Latent Diffusion"
seo_title: "CompoDiff 논문 리뷰: 잠재 확산으로 하는 합성 이미지 검색"
date: 2026-11-26 04:03:14 +0900
permalink: /posts/compodiff-versatile-composed-image-retrieval-wit/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-retrieval, latent-diffusion, clip, synthetic-data]
description: "CompoDiff는 참조 이미지와 변경 지시를 CLIP 시각 공간의 검색 벡터로 바꾼다. 합성 삼중항을 이용한 학습과 제로샷 검색 성능, 조건 가중치와 샘플링 스텝의 효과를 살펴본다."
related: [instructpix2pix, ddim]
paper:
  authors: "Geonmo Gu, Sanghyuk Chun, Wonjae Kim, HeeJae Jun, Yoohoon Kang, Sangdoo Yun"
  venue: "Transactions on Machine Learning Research (07/2024)"
  url: "https://openreview.net/forum?id=mKtlzW0bWc"
  code: "https://github.com/navervision/CompoDiff"
---

## 참조 이미지와 변경 지시를 검색 질의로 바꾸는 세 가지 방식

조합 이미지 검색(composed image retrieval, CIR)은 참조 이미지와 변경 지시를 함께 받아 두 조건에 맞는 이미지를 찾는다. CompoDiff는 잠재 확산(latent diffusion)으로 두 조건을 반영한 CLIP 이미지 임베딩을 복원하고, 이 벡터를 검색 질의로 사용한다. 저자들은 학습용 삼중항의 규모와 다양성을 늘리기 위해 참조 이미지·변경 지시·목표 이미지로 구성된 합성 데이터셋 SynthTriplets18M을 만들었다.

ARTEMIS와 Combiner 같은 융합 방식은 참조 이미지와 변경 지시를 각각 인코딩한 뒤 두 특징을 결합한다. 이 결합을 학습하려면 어떤 이미지가 변경 지시에 맞는지 알려 주는 삼중항이 필요하다. FashionIQ와 CIRR처럼 사람이 이미지 쌍에 변경 지시를 붙이는 방식은 수집 규모를 늘리기 어렵다. ARTEMIS는 검색 후보의 특징을 지시문과 결합해 점수를 계산하므로, 후보 이미지의 고정 벡터를 미리 저장한 인덱스만으로는 이 점수를 그대로 구할 수 없다.

Pic2Word, SEARLE, LinCIR 같은 역변환(inversion) 방식은 참조 이미지의 시각 특징을 텍스트 공간으로 옮긴 뒤 변경 지시와 결합해 텍스트-이미지 검색을 수행한다. 이 계열은 삼중항 없이 CIR을 학습하는 설정을 제로샷(zero-shot)으로 부른다. CompoDiff의 제로샷 평가에서는 **평가 대상 벤치마크의 삼중항을 학습에서 제외한다**. 모델 학습에는 LAION-2B의 이미지·텍스트 쌍과 SynthTriplets18M의 합성 삼중항을 사용한다.

풀밭에 있는 개를 고양이로 바꾸라는 지시를 주면 이미지 편집기는 지시를 충족하는 장면 하나를 만들 수 있다. 검색 모델은 데이터베이스에서 참조 장면의 맥락과 변경 지시에 맞는 후보를 찾아야 한다. 고양이의 자세나 구도가 편집 결과와 달라도 적절한 검색 후보일 수 있다. 저자들은 [InstructPix2Pix](/posts/instructpix2pix/)(IP2P)로 이미지를 편집한 뒤 그 결과를 CLIP으로 인코딩해 검색하는 방식을 기준선으로 삼았다. CompoDiff는 검색 인덱스와 같은 CLIP 시각 공간에서 목표 임베딩을 학습하고, 추론 시 참조 이미지와 변경 지시의 영향력을 따로 조절한다.

![융합, 텍스트 역변환, 시각 임베딩 확산을 비교한 조합 이미지 검색 구조](/assets/img/posts/compodiff-versatile-composed-image-retrieval-wit/figure2.png){: w="800" }
_그림 2. 세 접근은 참조 이미지와 변경 지시를 결합하는 위치가 다르다. CompoDiff는 검색에 사용할 시각 임베딩을 확산 과정에서 복원한다._

## Transformer 디노이저와 세 가지 학습 과제

$z_i$는 고정된 CLIP 이미지 인코더가 만든 깨끗한 이미지 임베딩이다. 전방 확산은 $z_0=z_i$에서 시작해 $t=1,\ldots,T$의 각 시점에서 가우시안 전이로 잡음을 추가한다.

$$
q(z_t\mid z_{t-1})=\mathcal{N}\!\left(z_t;\sqrt{\alpha_t}\,z_{t-1},(1-\alpha_t)I\right).
$$

$\alpha_t$는 잡음 스케줄이 정하는 시점별 계수이고 $I$는 항등행렬이다. 아래 목적식에서 $z_i^{(t)}$는 이미지 임베딩 $z_i$에 시점 $t$까지 잡음을 적용한 벡터다. CompoDiff는 기존 잠재 확산 모델에서 U-Net이 맡던 복원 연산을 Transformer 디코더에 맡긴다. 디노이저(denoiser) $\epsilon_\theta$는 잡음이 섞인 시각 벡터와 시점 임베딩을 두 입력 토큰으로 받는다. 텍스트·참조 이미지·마스크 임베딩은 교차 어텐션(cross-attention)에 들어가므로 조건을 추가해도 디노이저의 입력 토큰 수는 두 개로 유지된다.

Stage 1은 LAION-2B의 이미지와 캡션으로 텍스트에서 시각 임베딩을 복원하는 과제다. 텍스트 조건을 $z_{c_T}$로 쓰면, 식 (1)은 디노이저의 출력과 깨끗한 이미지 임베딩 $z_i$ 사이의 제곱 오차를 시점 $t$에 대해 평균한다. 추론의 샘플러도 디노이저의 출력을 깨끗한 임베딩의 예측값으로 사용한다.

$$
\mathcal{L}_{\mathrm{stage1}}
= \mathbb{E}_{t\sim[1,T]}
\left\lVert z_i-\epsilon_\theta\!\left(z_i^{(t)},t\mid z_{c_T}\right)\right\rVert^2
\tag{1}
$$

Stage 2의 마스크 변환 과제에는 이미지에서 가려진 위치도 조건으로 들어간다. 저자들은 캡션의 명사를 CLIPSeg에 넣어 마스크를 얻고, 이미지의 해당 영역에 가우시안 잡음을 넣은 뒤 이미지 임베딩 $z_{i,\mathrm{masked}}$를 추출한다. $z_{c_M}$은 $64\times64$로 리사이즈한 마스크를 다층 퍼셉트론(MLP)으로 CLIP 특징 차원에 투영한 벡터다. 식 (2)에서 $z_{i,\mathrm{masked}}^{(t)}$는 가려진 이미지의 임베딩에 확산 잡음을 추가한 입력이고, $z_{i,\mathrm{masked}}$는 그 확산 잡음을 추가하기 전의 조건이다. 회귀 목표 $z_i$는 가리기 전 전체 이미지의 임베딩이다.

$$
\mathcal{L}_{\mathrm{stage2\_masked\_conversion}}
= \mathbb{E}_{t\sim[1,T]}
\left\lVert z_i-\epsilon_\theta\!\left(
z_{i,\mathrm{masked}}^{(t)},t\mid z_{c_T},z_{i,\mathrm{masked}},z_{c_M}
\right)\right\rVert^2
\tag{2}
$$

삼중항 과제에서는 합성 목표 이미지의 임베딩 $z_{i_T}$에 확산 잡음을 적용한 벡터가 입력이고, 깨끗한 $z_{i_T}$가 회귀 목표다. 참조 이미지 임베딩 $z_{i_R}$는 변경 지시와 함께 복원 조건으로 들어간다.

$$
\mathcal{L}_{\mathrm{stage2\_triplet}}
= \mathbb{E}_{t\sim[1,T]}
\left\lVert z_{i_T}-\epsilon_\theta\!\left(
z_{i_T}^{(t)},t\mid z_{c_T},z_{i_R},z_{c_M}
\right)\right\rVert^2
\tag{3}
$$

![LAION-2B 사전학습과 마스크·삼중항을 추가하는 두 번째 학습 단계](/assets/img/posts/compodiff-versatile-composed-image-retrieval-wit/figure3.png){: w="800" }
_그림 3. Stage 1에서 텍스트 조건으로 임베딩을 복원하는 과제를 학습하고, Stage 2에서 마스크 변환과 참조 이미지 기반 변경 과제를 추가한다._

Stage 2에서는 업데이트마다 식 (1), (2), (3) 중 하나를 각각 30%, 30%, 40% 확률로 선택한다. 앞의 두 과제는 LAION-2B, 삼중항 과제는 SynthTriplets18M을 사용한다. 분류기 없는 유도(classifier-free guidance, CFG)에 필요한 기준 예측을 학습하기 위해 텍스트 조건을 무작위로 빈 문자열의 CLIP 임베딩으로 대체하고, 식 (3)의 참조 이미지 조건을 드롭할 때는 영벡터를 넣는다. 마스크를 사용하는 과제는 마스크 조건을 유지하며, 마스크를 사용하지 않는 과제에는 값이 모두 0인 마스크 조건을 준다.

실험에서는 이미지 특징을 미리 추출해 고정하고, 텍스트 특징을 매 반복에서 추출했다. 부록 표 A.1의 CLIP-L/14 설정은 코사인 잡음 스케줄과 1,000개의 확산 시점을 사용하며, 평가 시 [DDIM](/posts/ddim/)으로 10스텝을 샘플링한다. Stage 2에서 식 (3)만 사용해도 학습할 수 있었다. 표 8에서 두 LAION 과제를 추가해 세 과제를 섞었을 때 FashionIQ의 R@10·R@50 평균은 41.15에서 42.33으로, CIRR의 R@1·Rₛ@1 평균은 35.25에서 37.83으로 올랐다.

## CFG의 이미지 가중치와 텍스트 가중치

식 (4)의 CFG는 같은 시점과 잡음 상태에서 조건을 달리한 예측 세 개를 조합한다. $P(a,b)=\epsilon_\theta(z_i^{(t)},t\mid a,b,z_{c_M})$로 줄여 쓰면, $a$는 텍스트 조건이고 $b$는 이미지 조건이다. $\varnothing_{c_T}$는 빈 문자열의 CLIP 임베딩, $\varnothing_{i_R}$는 이미지 특징과 같은 차원의 영벡터다. 세 예측 모두 동일한 마스크 조건 $z_{c_M}$을 사용한다.

$$
\begin{aligned}
\tilde{\epsilon}_\theta(z_i^{(t)},t\mid z_{c_T},z_{i_R},z_{c_M})
={}&P(\varnothing_{c_T},\varnothing_{i_R})\\
&+w_I\bigl[P(\varnothing_{c_T},z_{i_R})-P(\varnothing_{c_T},\varnothing_{i_R})\bigr]\\
&+w_T\bigl[P(z_{c_T},z_{i_R})-P(\varnothing_{c_T},z_{i_R})\bigr].
\end{aligned}
\tag{4}
$$

첫 차분은 빈 텍스트에서 참조 이미지를 추가했을 때의 변화다. 두 번째 차분은 참조 이미지를 고정한 채 변경 지시를 넣었을 때의 변화다. $w_I=w_T=1$을 대입하면 기저 예측과 중간 예측이 소거되어 텍스트와 참조 이미지를 모두 넣은 $P(z_{c_T},z_{i_R})$가 남는다. $w_I=0$에서도 텍스트 차분의 두 예측에는 참조 이미지가 들어가므로, 변경 지시의 효과는 참조 이미지에 따라 달라질 수 있다.

그림 5의 LAION-2B 검색 예시에서는 $w_I$를 높이면 참조 이미지와 더 비슷한 결과가, $w_T$를 높이면 연필 스케치 지시를 더 강하게 반영한 결과가 나타났다. FashionIQ의 가중치 비교에서는 가중치를 높였을 때 점수가 낮아지는 경우도 있었다. 논문의 실험에서는 $(w_I,w_T)=(1.5,7.5)$를 사용했다. 마스크는 변경 지시를 적용할 영역을 지정한다. 그림 4는 풍선을 찾되 여러 개의 풍선이 있는 결과를 피하려는 질의에서 부정 텍스트를 CFG의 텍스트 기준 조건으로 보내는 흐름을 보여 준다.

![참조 이미지, 마스크, 긍정 및 부정 텍스트를 받아 검색 벡터를 만드는 추론 흐름](/assets/img/posts/compodiff-versatile-composed-image-retrieval-wit/figure4.jpg){: w="800" }
_그림 4. 각 샘플링 스텝에서 조건이 반영된 시각 임베딩을 예측하고, 최종 벡터로 CLIP 이미지 특징 인덱스를 검색한다._

아래 의사코드는 부정 텍스트를 지정하지 않은 질의에 빈 문자열 기준을 적용한다. 각 스텝에서 깨끗한 임베딩의 예측값 `guided_clean`을 DDIM 갱신에 전달한다. 마스크를 생략한 질의에는 마스크 조건으로 영벡터를 사용한다.

```text
latent = initial_latent
for t in ddim_timesteps:
    guided_clean = equation_4(latent, t, text, reference, mask, w_I, w_T)
    latent = ddim_update(latent, t, guided_clean)

results = search_clip_image_index(latent)
```

## 캡션의 변경 관계를 이미지 삼중항으로 옮긴다

SynthTriplets18M은 먼저 원본 캡션, 변경 지시, 수정 캡션을 만든다. 키워드 방식은 기존 캡션에서 품사 태거로 객체 용어를 추출하고 빈도로 거른 뒤, CLIP ViT-L/14 텍스트 유사도가 0.5~0.7인 용어를 골라 교체한다. 변경 지시는 표 2의 48개 템플릿 중 하나를 무작위로 골라 만든다. 대규모 언어 모델(LLM) 방식은 IP2P의 캡션 삼중항 45만 2천 건으로 OPT-6.7B를 LoRA 미세조정해 같은 형식의 삼중항을 생성한다. 논문은 두 경로에서 각각 약 3,000만 건의 캡션 삼중항을 확보했다고 보고한다.

원본 캡션과 수정 캡션에서 참조 이미지와 목표 이미지를 생성할 때는 Stable Diffusion 1.5, 2.0, 2.1, SD Anime을 사용한다. Prompt-to-Prompt는 변경 전후 이미지에서 원본의 정체성을 유지하는 데 쓰인다. 이후 CLIP 필터는 두 이미지가 지나치게 다르거나 각 이미지가 해당 캡션에 맞지 않는 사례를 걸러낸다. 이미지 간 유사도에는 0.70, 이미지와 각자의 캡션 사이에는 0.20을 임계값으로 적용한다. 별도 기준으로 이미지 쌍의 변화와 캡션 쌍의 변화가 서로 부합하는지도 점검한다. 키워드 경로에는 키워드와 이미지의 일치도, LLM 경로에는 지시와 변경 이미지의 일치도를 추가로 적용하며 두 기준의 임계값은 0.20이다.

![키워드 교체와 OPT-6.7B가 만든 캡션 삼중항을 이미지 쌍으로 변환하는 과정](/assets/img/posts/compodiff-versatile-composed-image-retrieval-wit/figure6.jpg){: w="800" }
_그림 6. 캡션 쌍이 변경 전후 장면을 지정하고, 그 차이를 설명하는 지시문이 최종 검색 삼중항에 남는다._

저자들은 캡션 생성부터 이미지 필터링까지 자동화하고 개별 삼중항의 사람 검증을 생략해 데이터 규모를 늘렸다. 표 1의 최종 이미지 삼중항은 키워드 경로 1,140만 건과 LLM 경로 740만 건으로, 총 1,880만 건이다. IP2P의 이미지 삼중항은 100만 건이었다. 고유 객체 용어 수도 IP2P의 47,345개에서 SynthTriplets18M의 586,369개로 늘었다. 이 방식은 사람이 참조 이미지와 목표 이미지를 먼저 짝짓기 어려운 변경도 생성할 수 있다. 그림 8에서는 데이터셋마다 변경 지시의 토큰 길이 분포가 달랐다. 저자들은 이 차이가 합성 삼중항으로 학습한 모델이 일부 지도학습 결과를 따라잡기 어려운 이유 중 하나일 수 있다고 본다.

## ViT-G의 제로샷 성적과 같은 백본에서의 예외

FashionIQ는 셔츠·드레스·상의 세 범주의 의류를 다루고, CIRR은 더 넓은 범주의 이미지와 복합적인 변경 지시를 다룬다. CIRCO는 적절한 후보가 정답으로 표시되지 않는 거짓 음성(false negative) 문제를 줄이는 데 초점을 맞춘다. 12만 장의 COCO 이미지에서 검색하며 질의별 평균 정밀도(AP)를 평균한 mAP로 성능을 집계한다. GeneCIS는 속성과 객체 각각에 대해 지정 대상에 집중하는 질의와 지정 대상을 바꾸는 질의를 평가한다.

아래는 표 3에서 발췌한 네 벤치마크의 제로샷 점수다. FashionIQ의 각 R@K는 세 의류 범주의 평균이다. 점수는 백분율 척도이며 높을수록 좋다. †는 공식 가중치를 사용한 결과다. ARTEMIS와 Combiner는 SynthTriplets18M으로 재학습했고, CompoDiff는 SynthTriplets18M과 LAION-2B로 학습했다. CompoDiff + T5-XL은 CLIP 텍스트 인코더와 T5-XL을 함께 사용했다.

| 모델 | 이미지 백본 | FashionIQ R@10 | FashionIQ R@50 | CIRR R@1 | CIRR Rₛ@1 | CIRCO mAP@5 | GeneCIS R@1 |
|---|---|---:|---:|---:|---:|---:|---:|
| CLIP + IP2P † | ViT-L | 7.01 | 12.33 | 4.07 | 6.11 | 1.83 | 2.44 |
| Pic2Word † | ViT-L | 24.70 | 43.70 | 23.90 | 53.76 | 8.72 | 11.16 |
| SEARLE † | ViT-L | 25.56 | 46.23 | 24.24 | 53.76 | 11.68 | 12.31 |
| ARTEMIS | RN50 | 33.24 | 47.99 | 12.75 | 21.95 | 9.35 | 13.52 |
| Combiner | RN50 | 34.30 | 49.38 | 12.82 | 24.12 | 9.77 | 14.93 |
| CompoDiff | RN50 | 35.62 | 48.45 | 18.02 | 57.16 | 12.01 | 14.65 |
| CompoDiff | ViT-L | 36.02 | 48.64 | 18.24 | 57.42 | 12.55 | 14.88 |
| CompoDiff + T5-XL | ViT-L | 37.36 | 50.85 | 19.37 | 59.13 | 12.31 | 15.11 |
| CompoDiff | ViT-G | **39.02** | **51.71** | **26.71** | **64.54** | **15.33** | **15.48** |

표 3에서 지표별로 보고된 결과를 비교하면 편집 이미지 한 장을 질의로 사용한 CLIP + IP2P가 모두 최저였고, ViT-G CompoDiff가 모두 최고였다. RN50 백본을 공유한 세 모델에서는 CompoDiff가 CIRR과 CIRCO에서, Combiner가 FashionIQ R@50과 GeneCIS R@1에서 가장 높았다. ViT-L끼리 비교할 때도 CIRR의 순위는 지표에 따라 갈린다. CompoDiff는 Rₛ@1에서 앞섰고, CLIP 텍스트 인코더만 사용한 ViT-L의 전체 R@1은 18.24로 Pic2Word의 23.90과 SEARLE-OTI의 24.87보다 낮았다. 같은 백본에서도 학습 목표와 데이터 구성이 달라 이 차이에는 여러 요인이 함께 반영돼 있다.

GeneCIS에서는 평균 순위와 하위 과제 순위가 달랐다. 표 B.4에서 ViT-G CompoDiff의 `Focus Attribute` R@1은 14.32로, Pic2Word의 15.65와 SEARLE-XL의 17.00보다 낮았다. 저자들은 이 질의의 지시 분포와 SynthTriplets18M의 지시 분포 차이를 원인 후보로 제시한다.

FashionIQ의 표 B.1에서 합성 삼중항만으로 학습한 ARTEMIS의 R@10·R@50 평균은 40.62였고, 기존 지도학습 ARTEMIS의 평균은 38.17이었다. 합성 삼중항으로 사전학습한 뒤 FashionIQ로 미세조정한 Combiner는 같은 표에서 가장 높은 평균인 51.61을 기록했다.

## 삼중항 규모와 텍스트 인코더에 따른 성능 변화

표 6은 IP2P의 100만 건과 SynthTriplets18M의 크기별 학습 결과를 비교한다. FashionIQ는 R@10·R@50 평균, CIRR은 R@1·Rₛ@1 평균이다. 열의 건수는 학습에 사용한 이미지 삼중항 수다.

| 벤치마크 | 모델 | IP2P 100만 | SynthTriplets 100만 | SynthTriplets 500만 | SynthTriplets 1,000만 | SynthTriplets 1,880만 |
|---|---|---:|---:|---:|---:|---:|
| FashionIQ | ARTEMIS | 26.03 | 27.44 | 36.17 | 41.35 | 40.62 |
| FashionIQ | Combiner | 29.83 | 29.64 | 35.23 | 41.81 | 41.84 |
| FashionIQ | CompoDiff | 27.24 | 31.91 | 38.11 | 42.41 | 42.33 |
| CIRR | ARTEMIS | 14.91 | 15.12 | 15.84 | 17.56 | 17.35 |
| CIRR | Combiner | 16.50 | 16.88 | 17.21 | 18.77 | 18.47 |
| CIRR | CompoDiff | 27.42 | 28.32 | 31.50 | 37.25 | 37.83 |

같은 100만 건에서는 CompoDiff가 두 벤치마크 모두 IP2P보다 SynthTriplets18M으로 학습했을 때 더 높은 평균을 얻었다. FashionIQ의 Combiner는 29.83에서 29.64로 소폭 하락했다. SynthTriplets18M을 100만에서 1,000만 건으로 늘렸을 때는 표의 여섯 조합에서 점수가 모두 올랐다. 1,880만 건까지 늘리자 변화 폭이 작아졌고 일부 조합에서는 점수가 낮아졌다.

표 7은 ViT-L/14에서 변경 지시를 인코딩하는 방법을 비교한다. CLIP 단독에서 CLIP과 T5-XL을 함께 쓰는 설정으로 바꾸자 FashionIQ 평균은 42.33에서 44.11, CIRR 평균은 37.83에서 39.25로 올랐다. T5-XL 단독은 각각 38.20과 29.19였다. 실험에서는 T5 입력을 77토큰으로 제한하고 단층 퍼셉트론으로 T5-XL 텍스트 특징의 차원을 CLIP 텍스트 특징에 맞췄다. 같은 ViT-L 이미지 백본에서도 표 3의 CIRCO mAP@5는 T5-XL을 추가했을 때 12.55에서 12.31로 낮아졌다.

## 교차 어텐션 처리량과 DDIM 스텝별 추론 시간

표 5에서 텍스트를 입력 토큰으로 연결하는 Prior-like Stage 1 모델은 A100 한 장과 배치 크기 32에서 초당 497.28장을 처리했다. 텍스트를 교차 어텐션에 넣는 CompoDiff Stage 1의 처리량은 초당 1,475.52장으로 약 3배였다. 이 실험은 COCO 5k, CxC, ECCV Caption에서 이미지-텍스트와 텍스트-이미지 검색을 평가했다. COCO 5k의 텍스트-이미지 R@1은 Prior-like Stage 1에서 22.62, CompoDiff Stage 1에서 22.47이었다. CompoDiff에 Stage 2를 추가한 뒤에는 같은 값이 20.00으로 낮아졌다.

표 4는 FashionIQ 검증 분할에서 ViT-L/14 CompoDiff의 스텝별 성능과 추론 시간을 보고한다. 시간은 A100 한 장과 배치 크기 1에서 측정했다. 인덱스 검색 시간이 포함됐는지는 논문에 명시돼 있지 않다.

| DDIM 스텝 | FashionIQ R@10·R@50 평균 | 추론 시간(초) |
|---:|---:|---:|
| 1 | 21.52 | 0.02 |
| 4 | 41.08 | 0.09 |
| 5 | 42.17 | 0.12 |
| 10 | 42.33 | 0.23 |
| 100 | 42.65 | 2.02 |

5스텝에서 100스텝으로 늘리면 평균 리콜은 0.48%p 오르고 추론 시간은 1.90초 늘어난다. 같은 표에서 ViT-L 기반 Pic2Word와 SEARLE는 각각 0.02초를 기록했다. 배치 크기 1의 최대 GPU 할당 메모리는 CompoDiff 2.60GB, Pic2Word 0.97GB, SEARLE 1.32GB로 보고됐다. 스텝 수를 줄이면 디노이저 호출 횟수가 줄어들어, 표 3의 10스텝 설정에서 평균 리콜과 시간을 함께 조절할 수 있다.

## LAION 검색 예시와 부정 텍스트·마스크의 평가 범위

저자들은 FAISS로 LAION-2B 이미지 인덱스를 검색해 대규모 데이터베이스에서 얻은 결과를 정성적으로 비교했다. 그림 11의 `Grown up`, `From minecraft` 예시에서 CompoDiff는 변경 지시와 참조 이미지의 시각적 맥락을 함께 반영한 결과를 보여 준다. Pic2Word에는 참조 이미지의 표현이 들어갈 자리를 포함한 문장형 프롬프트로 지시를 바꿔 주었다. 저자들은 같은 CompoDiff 벡터를 Karlo의 unCLIP 디코더에도 입력했다. 부록 C는 이 벡터를 디코딩한 이미지와 인덱스에서 검색한 1위 결과를 나란히 보여 준다.

부정 텍스트와 마스크를 조건으로 쓰는 질의는 각 조건을 단독으로 쓰든 함께 쓰든 네 벤치마크의 평가 범위 밖이다. CIRR에는 정답으로 표시되지 않은 적절한 후보와 모호하거나 여러 변경을 한꺼번에 요구하는 지시가 있다. LAION-2B의 혼합 조건 예시는 벤치마크가 다루지 않는 질의에서 검색 결과가 어떻게 바뀌는지 보여 준다. 저자들은 이 대규모 인덱스에서 검색 품질을 정량화하려면 비용이 큰 사람 검증이 필요하다고 설명한다.
