---
title: "Planting a SEED of Vision in Large Language Model"
seo_title: "SEED 논문 리뷰: LLM이 읽고 쓰는 이미지 토크나이저"
date: 2026-11-29 03:12:26 +0900
permalink: /posts/planting-a-seed-of-vision-in-large-language-mode/
categories:
  - AI
  - Paper Review
tags: [paper-review, visual-tokenization, vector-quantization, multimodal-llm, autoregressive-models]
description: "SEED 토크나이저는 이미지를 32개의 이산 시각 코드로 바꾼다. 이 코드를 활용해 OPT2.7B를 이미지와 텍스트 양방향으로 학습시키는 과정과 검색·재구성·제로샷 평가를 살펴본다."
related: [vqgan, ldm]
paper:
  authors: "Yuying Ge, Yixiao Ge, Ziyun Zeng, Xintao Wang, Ying Shan"
  venue: "arXiv 2023"
  institutions: ["Tencent AI Lab", "ARC Lab, Tencent PCG"]
  arxiv: "https://arxiv.org/abs/2307.08041v2"
  code: "https://github.com/AILab-CVC/SEED"
---

## 이미지 이해와 생성에 공통으로 쓰는 시각 코드

SEED는 이미지 한 장을 32개의 이산 시각 코드(discrete visual code)로 표현하는 토크나이저(tokenizer)다. 이미지 특징을 읽는 쿼리(query)에 1차원 인과 순서를 두고, 양자화한 코드에서 검색과 이미지 생성에 필요한 표현을 복원한다. 대규모 언어 모델(large language model, LLM)은 이 코드를 입력받아 캡션을 쓰거나, 텍스트 설명에 이어 시각 코드를 예측해 Stable Diffusion의 이미지 생성에 필요한 조건을 제공한다.

BLIP-2는 사전학습된 이미지 인코더의 표현을 LLM 입력에 맞춰 텍스트를 생성한다. 이미지 생성 쪽에서는 GILL이 LLM의 출력 표현을 사전학습된 생성 모델에 연결하고, [CogView](/posts/cogview-mastering-text-to-image-generation-via-t/)는 픽셀 복원으로 학습한 이산 시각 토큰을 텍스트 토큰과 함께 예측한다. SEED는 이미지 이해와 생성을 한 LLM에서 다룰 때 두 작업에 공통으로 쓰일 시각 토큰의 학습에 초점을 둔다.

저자들은 픽셀 복원으로 학습한 벡터 양자화 변분 오토인코더(vector-quantized variational autoencoder, [VQ-VAE](/posts/neural-discrete-representation-learning/))와 교사 모델의 특징을 복원하는 Beit v2를 CC3M에서 각각 OPT2.7B에 정렬했다. 토크나이저 전체를 바꾼 이 예비 실험에서 COCO 제로샷(zero-shot) 이미지 캡션의 CIDEr는 VQ-VAE가 34.0, Beit v2가 42.0이었다. 저자들은 이 결과를 캡션에 필요한 고수준 의미를 시각 코드의 학습 목표에 넣을 근거로 삼았다.

Beit v2는 비전 트랜스포머(vision transformer, [ViT](/posts/image-is-worth-16x16-words-transformers-for-imag/))의 2차원 특징에서 코드를 얻는다. SEED는 이와 같은 2차원 특징을 학습 가능한 쿼리로 읽고, 쿼리 시퀀스의 위치를 코드 순서로 사용한다. 이 순서는 앞선 토큰을 바탕으로 다음 토큰을 예측하는 LLM의 자기회귀 방식과 맞물린다.

## 16×16 ViT 특징을 32개 인과 코드로 변환하는 과정

SEED는 BLIP-2에서 가져온 고정 ViT의 $16\times16$개 위치 특징을 Causal Q-Former로 읽고, 그 출력 32개를 벡터 양자화(vector quantization, VQ) 코드북에 매핑한다. 양자화 이후에는 코드에서 검색용 임베딩을 복원하는 경로와 Stable Diffusion의 생성 조건을 만드는 경로를 학습한다.

![ViT, Causal Q-Former, 코드북, Reverse Q-Former로 이어지는 SEED 토크나이저 구조](/assets/img/posts/planting-a-seed-of-vision-in-large-language-mode/figure2.jpg){: w="700" }
_그림 2. 이미지 특징을 32개 코드로 바꾸는 경로와 코드에서 생성 조건을 복원하는 경로._

첫 단계에서는 Causal Q-Former를 사전학습된 BLIP-2 Q-Former로 초기화하고, 32개의 학습 가능한 쿼리에서 연속 임베딩 $H=(h_1,\ldots,h_{32})$를 얻는다. 셀프 어텐션(self-attention)의 인과 마스크(causal mask)는 각 쿼리가 뒤쪽 쿼리의 정보를 읽지 못하게 한다. 교차 어텐션(cross-attention)에서는 각 쿼리가 고정 ViT의 이미지 특징을 읽으므로 앞쪽 쿼리도 이미지 전역의 정보를 담을 수 있다.

대조 학습(contrastive learning)은 마지막 임베딩 $h_{32}$와 짝지어진 캡션 특징의 유사도를 높이고, 배치 내 다른 캡션 특징과의 유사도를 낮춘다. 마지막 쿼리는 앞선 쿼리의 정보를 받을 수 있으므로, 시퀀스의 마지막 표현이 짝지어진 캡션을 구별하는 데 필요한 정보를 담도록 학습한다.

두 번째 단계에서 양자화기는 각 연속 임베딩 $h_i$에 가장 가까운 코드북 벡터를 찾아 그 인덱스 $z_i$를 반환한다. $\mathcal I$를 코드북 인덱스 집합, $e_k$를 인덱스 $k$의 벡터, $d$를 조회에 쓰는 거리로 두면 최근접 조회를 다음과 같이 나타낼 수 있다.

$$
z_i \in \operatorname*{arg\,min}_{k\in\mathcal I} d(h_i,e_k),
\qquad i=1,\ldots,32.
$$

코드 시퀀스 $z=(z_1,\ldots,z_{32})$는 두 복원 경로의 입력이다.

| 복원 경로 | 학습 목표 | 복원한 표현의 용도 |
|---|---|---|
| 다층 트랜스포머(Transformer) 디코더 | 복원된 임베딩과 원래의 연속 임베딩 $H$ 사이 코사인 유사도(cosine similarity)를 최대화한다. | 양자화 전의 의미 표현을 코드에서 되살려 이미지·텍스트 검색에 쓴다. |
| Reverse Q-Former | 생성 임베딩과 고정된 Stable Diffusion 텍스트 인코더가 대응 캡션에서 만든 특징 사이의 평균제곱오차(mean squared error, MSE)를 최소화한다. | 이미지 코드에서 Stable Diffusion이 받을 수 있는 조건 특징을 구성한다. |

Reverse Q-Former의 학습 가능한 쿼리 77개는 셀프 어텐션으로 서로 정보를 교환하고, 교차 어텐션으로 코드 32개를 읽는다. 쿼리마다 생성 임베딩 하나를 출력하며, 추론 때는 이 임베딩 77개를 생성 조건으로 Stable Diffusion의 U-Net(SD-UNet)에 전달한다. 토크나이저의 두 학습 단계에는 CC3M, Unsplash, COCO를 포함한 이미지·텍스트 쌍 500만 개를 사용했다.

## 양자화 전후의 검색 점수와 이미지 재구성

논문은 Flickr30K의 1K 테스트 세트와 COCO의 5K 테스트 세트에서 제로샷 이미지·텍스트 검색을 평가했다. 이미지와 텍스트를 따로 처리하는 듀얼 스트림(dual-stream) 추론을 사용하고, 비교 대상인 BLIP-2의 이미지·텍스트 일치(image–text matching, ITM) 재순위화 모듈을 제외했다. 표 1의 R@1은 정답이 첫 번째 검색 결과에 들어가는 비율이다. R@mean은 두 검색 방향의 R@1·R@5·R@10 여섯 값을 평균한 지표다.

| 테스트 세트 | 검색 표현 | 이미지 → 텍스트 R@1 | 텍스트 → 이미지 R@1 | R@mean |
|---|---|---:|---:|---:|
| Flickr30K 1K | BLIP-2 | 81.9 | 82.4 | 92.9 |
| Flickr30K 1K | SEED 연속 임베딩 | 90.0 | 80.0 | 93.7 |
| Flickr30K 1K | SEED 코드에서 복원한 임베딩 | 86.3 | 75.9 | 91.7 |
| COCO 5K | BLIP-2 | 65.3 | 59.1 | 80.3 |
| COCO 5K | SEED 연속 임베딩 | 71.9 | 56.7 | 80.7 |
| COCO 5K | SEED 코드에서 복원한 임베딩 | 65.7 | 52.5 | 77.4 |

연속 임베딩은 두 테스트 세트에서 BLIP-2보다 R@mean이 높았고, 텍스트로 이미지를 찾을 때는 R@1이 낮았다. 양자화와 복원을 거치면 두 세트 모두 연속 임베딩보다 R@mean이 낮아졌다. 이미지로 텍스트를 찾는 R@1에서는 코드에서 복원한 표현도 두 세트에서 BLIP-2를 앞섰다.

표 2는 생성 결과의 의미 일관성을 평가한 [CLIP](/posts/transferable-visual-models-from-natural-language/) 유사도(CLIP similarity)다. SEED는 입력 이미지를 32개 코드로 인코딩한 뒤 SD-UNet으로 재구성했다. 비교 대상인 GILL과 Stable Diffusion은 입력 이미지에 대응하는 캡션을 받아 이미지를 생성했다.

| 모델 | COCO | Flickr30K |
|---|---:|---:|
| GILL | 67.45 | 65.16 |
| Stable Diffusion | 68.43 | 65.40 |
| SEED | 68.23 | 65.22 |

두 데이터셋에서 SEED의 재구성 점수는 캡션을 입력받은 Stable Diffusion에 가까웠고, GILL보다 높았다. 그림 3에서는 눈 덮인 집이라는 소재가 유지되고, 지붕 모양과 카메라 구도가 달라진다.

![SEED 코드로 재구성한 이미지와 원래 입력 이미지의 쌍](/assets/img/posts/planting-a-seed-of-vision-in-large-language-mode/figure3.jpg){: w="700" }
_그림 3. 원본 이미지를 코드로 바꾼 뒤 Reverse Q-Former와 SD-UNet으로 재구성한 예시._

## OPT가 다음 텍스트 토큰과 다음 시각 토큰을 예측하는 순서

SEED-OPT2.7B는 사전학습된 SEED 토크나이저에 OPT2.7B를 연결한다. 먼저 이미지에서 텍스트를 생성하도록 정렬한 뒤, 텍스트에서 이미지를 생성하는 방향을 더해 두 방향을 함께 학습한다. 두 단계에서 OPT2.7B 본체를 고정하고 저랭크 적응(low-rank adaptation, LoRA)으로 튜닝한다.

| 학습 방향 | OPT에 주는 문맥 | 다음 토큰 예측의 목표 |
|---|---|---|
| 이미지 → 텍스트 | 시각 코드 표현을 완전연결(fully connected, FC) 층으로 단어 임베딩과 같은 차원에 투영한 뒤 `A photo of`의 임베딩과 이어 붙인다. | 해당 이미지의 캡션을 구성하는 텍스트 토큰 |
| 텍스트 → 이미지 | `Generate an image`와 캡션을 텍스트 문맥으로 준다. | 사전학습된 SEED가 해당 이미지에서 추출한 시각 코드에 대응하는 토큰 |

![이미지와 캡션 한 쌍으로 두 방향의 다음 토큰 예측을 학습하는 흐름](/assets/img/posts/planting-a-seed-of-vision-in-large-language-mode/figure4.png){: w="800" }
_그림 4. 이미지·캡션 한 쌍을 두 방향의 자기회귀 학습에 사용하는 예시._

그림 4에서 시각 코드 `5, 2, 3, 1, 7`은 `IMG N+5 N+2 N+3 N+1 N+7 /IMG`로 표시된다. 이 이미지 구간은 이미지 → 텍스트에서는 입력에, 텍스트 → 이미지에서는 예측 목표에 놓인다. 이미지 → 텍스트에서는 `/IMG` 뒤의 `SOS`에서 텍스트가 시작해 예측한 캡션 뒤의 `EOS`에서 끝난다. 텍스트 → 이미지에서는 `SOS`와 `EOS`가 프롬프트와 캡션을 포함한 텍스트 입력의 경계를 표시한다.

텍스트 → 이미지 추론에서는 OPT가 설명에 이어 시각 토큰을 자기회귀 방식(autoregression)으로 예측한다. 예측한 토큰을 어휘 매핑에 따라 코드북 ID로 되돌리면 Reverse Q-Former가 읽을 코드 벡터를 찾을 수 있다.

```text
context = text_tokens("Generate an image", description)
vision_tokens = predict_visual_tokens_autoregressively(context)
code_ids = map_to_codebook(vision_tokens)                 # 이미지 한 장당 32개 코드
code_vectors = lookup_codebook(code_ids)
generation_embeddings = reverse_q_former(code_vectors)  # 조건 임베딩 77개
image = generate_with_sd_unet(generation_embeddings)
```

초록은 SEED 학습에 V100 GPU 64개와 공개 이미지·텍스트 쌍 500만 개를 사용해 5.7일이 걸렸다고 보고한다. 그림 4의 SEED-OPT2.7B LoRA 튜닝에 제시된 시간은 같은 수의 V100 GPU에서 44시간이다. 이 튜닝에는 CC3M, Unsplash, COCO를 포함한 이미지·텍스트 쌍 500만 개를 사용했다.

## 캡션으로 학습한 OPT의 제로샷 질문 응답과 이미지 생성

이미지·캡션 쌍으로 정렬한 SEED-OPT2.7B를 별도의 질의응답 학습 없이 시각 질의응답(visual question answering, VQA)에 적용했다. 캡션 평가에는 `a photo of`, 질의응답 평가에는 `Question: {} Short answer.` 프롬프트를 썼다. 표 3의 BLIP-2 OPT2.7B는 사전학습에 이미지·텍스트 쌍 1억 2,900만 개를 사용했고, SEED-OPT2.7B의 정렬에는 500만 개를 사용했다.

| 평가 세트와 지표 | BLIP-2 OPT2.7B | SEED-OPT2.7B |
|---|---:|---:|
| NoCaps 검증 세트, 전체 SPICE | 13.8 | 12.3 |
| COCO Karpathy 테스트 세트, CIDEr | 131.0 | 119.0 |
| VQAv2 검증 세트, Top-1 정확도 | 51.9 | 42.8 |
| GQA 테스트 세트, Top-1 정확도 | 32.6 | 28.8 |

원 논문 표 3에서 BLIP-2는 캡션과 VQA의 모든 보고 지표에서 앞섰다. 이 점수 차이는 토크나이저, 학습 절차, 데이터 규모가 다른 두 설정의 비교 결과다.

![SEED-OPT2.7B의 이미지 캡션과 자유 형식 시각 질의응답 예시](/assets/img/posts/planting-a-seed-of-vision-in-large-language-mode/figure5.jpg){: w="700" }
_그림 5. 위쪽은 생성 캡션, 아래쪽은 사진 속 물체나 시계의 위치 등을 묻는 질문과 모델의 응답._

텍스트 → 이미지 경로의 평가는 그림 6의 정성 예시로 제시된다. 여기서는 OPT가 텍스트에서 코드를 예측하고, 표 2의 재구성 평가에서는 SEED 토크나이저가 입력 이미지에서 코드를 얻는다.

![SEED-OPT2.7B가 텍스트 설명에서 시각 코드를 예측해 생성한 이미지 예시](/assets/img/posts/planting-a-seed-of-vision-in-large-language-mode/figure6.jpg){: w="700" }
_그림 6. 텍스트 설명에서 예측한 코드를 생성 임베딩으로 바꿔 만든 이미지._

저자들은 레이아웃이나 마스크도 유사한 방식으로 토큰화해 생성 이미지의 공간 구조를 제어하는 방향을 제시한다. 더 강한 LLM을 활용한 대규모 멀티모달 사전학습과 지시 튜닝(instruction tuning)도 후속 과제로 남겼다.
