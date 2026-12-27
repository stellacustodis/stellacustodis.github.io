---
title: "Autoregressive Model Beats Diffusion: Llama for Scalable Image Generation"
seo_title: "LlamaGen 논문 리뷰: 자기회귀 Llama로 이미지 생성하기"
date: 2026-11-26 02:55:12 +0900
permalink: /posts/autoregressive-model-beats-diffusion-llama-for-s/
categories:
  - AI
  - Paper Review
tags: [paper-review, autoregressive, image-generation, vector-quantization, llama, vllm]
description: "LlamaGen은 이산 이미지 코드를 래스터 순서로 생성한다. 토크나이저의 복원 품질, 모델 크기와 토큰 수에 따른 생성 FID, vLLM의 배치 생성 시간 변화를 살펴본다."
related: [vqgan, visual-autoregressive-modeling, dit]
paper:
  authors: "Peize Sun, Yi Jiang, Shoufa Chen, Shilong Zhang, Bingyue Peng, Ping Luo, Zehuan Yuan"
  venue: "arXiv 2024"
  institutions: ["The University of Hong Kong", "ByteDance"]
  arxiv: "https://arxiv.org/abs/2406.06525v1"
  code: "https://github.com/FoundationVision/LlamaGen"
---

## Llama의 다음 토큰 예측을 이미지에 적용하기

LlamaGen은 이미지를 이산 코드로 압축하고, Llama 계열 트랜스포머로 그 코드를 한 토큰씩 생성한다. LlamaGen-3B는 클래스 조건부로 $384\times384$ 이미지를 생성해 $256\times256$으로 줄여 평가한 ImageNet 벤치마크에서 프레셰 인셉션 거리(Fréchet Inception Distance, FID) 2.18을 기록했다. 같은 비교표의 LDM-4와 DiT-XL/2보다 낮은 값이다.

VQ-VAE, [VQGAN](/posts/vqgan/), DALL-E, Parti는 이미지를 이산 토큰 시퀀스로 바꿔 생성 문제로 다뤘다. MaskGIT과 MAGVIT은 가려진 토큰을 예측하고, [VAR](/posts/visual-autoregressive-modeling/)은 여러 해상도에 걸쳐 다음 스케일을 예측한다. LlamaGen은 언어 모델의 다음 토큰 예측을 유지하면서 경쟁력 있는 이미지 생성 품질을 얻을 수 있는지 살핀다. Llama와 유사한 구조를 쓰면 언어 모델용 학습·서빙 최적화도 활용할 수 있다.

생성기는 RMSNorm 사전 정규화와 SwiGLU를 사용하고, 각 층에 2차원 회전 위치 임베딩(rotary positional embedding, RoPE)을 적용한다. 이미지 토큰을 일렬로 펼친 뒤에도 위치는 원래 격자의 두 축을 기준으로 표현한다. 프리필(prefill) 단계에서는 조건 임베딩을 시퀀스 앞에 넣는다. 클래스 조건은 학습 가능한 임베딩 집합에서 조회하고, 텍스트 조건은 FLAN-T5 XL의 출력을 별도 다층 퍼셉트론(MLP)으로 투영한다. 언어와 이미지가 하나의 어휘를 공유하는 구성은 후속 과제로 남겼다.

## 코드북 조회와 직통 기울기 추정

높이 $H$, 너비 $W$인 RGB 이미지 $x\in\mathbb{R}^{H\times W\times3}$를 다운샘플 비율 $p$인 합성곱 인코더에 넣으면 양자화 격자의 크기는 $h=H/p$, $w=W/p$다. 코드북(codebook) $Z\in\mathbb{R}^{K\times C}$에는 학습 가능한 $C$차원 벡터가 $K$개 있다. 양자화기는 격자의 각 위치에서 인코더 특징과 가장 가까운 코드북 벡터를 찾아 그 인덱스를 저장한다. 복원할 때는 인덱스로 코드북 벡터를 다시 조회해 합성곱 디코더에 넣는다.

정수 인덱스를 고르는 연산은 미분할 수 없다. 논문의 직통 기울기 추정기(straight-through gradient estimator)를 설명하기 위해 양자화에 들어가는 특징 벡터를 $f$, 선택된 코드북 벡터를 $z$, 디코더 입력을 $z_{\mathrm{dec}}$로 둔다. $\operatorname{sg}$는 순전파 값을 유지하고 역전파 기울기를 차단하는 연산이다.

$$
z_{\mathrm{dec}}=\operatorname{sg}[z-f]+f.
$$

순전파에서는 $z-f+f=z$이므로 디코더가 선택된 코드북 벡터를 받는다. 역전파에서는 대괄호 전체의 기울기가 차단되고, 바깥의 $f$를 통해 디코더의 기울기가 인코더에 전달된다.

벡터 양자화(vector quantization) 손실 $L_{\mathrm{VQ}}$의 두 항은 기울기를 서로 다른 곳에 전달한다. $\beta$는 커미트먼트 손실의 가중치다.

$$
L_{\mathrm{VQ}}=\lVert \operatorname{sg}[f]-z\rVert_2^2+\beta\lVert f-\operatorname{sg}[z]\rVert_2^2.
$$

첫 항은 인코더 특징을 고정한 채 선택된 코드북 벡터를 특징 쪽으로 움직인다. 두 번째 항인 커미트먼트 손실(commitment loss)은 코드북 벡터를 고정한 채 인코더 특징을 선택된 코드 쪽으로 끌어당긴다.

재구성 손실 $L_{\mathrm{AE}}$는 원본 $x$와 복원 이미지 $\hat{x}$ 사이의 픽셀 오차 $\ell_2$, LPIPS 지각 손실 $L_P$, PatchGAN의 적대적 손실 $L_G$를 합친다. PatchGAN 판별기는 토크나이저와 함께 학습하며, $\lambda_G$는 적대적 손실에 곱하는 가중치다.

$$
L_{\mathrm{AE}}=\ell_2(x,\hat{x})+L_P(x,\hat{x})+\lambda_G L_G(\hat{x}).
$$

토크나이저는 무작위 크롭을 적용한 $256\times256$ ImageNet 훈련 이미지로 40에폭 학습했다. $\beta$는 0.25, $\lambda_G$는 0.5로 설정했다. 적대적 손실은 2만 번의 학습 반복이 지난 뒤 활성화했다.

## 코드북 차원·크기와 복원 rFID

토크나이저는 코드북 벡터에 $\ell_2$ 정규화를 적용한다. 표 2는 다운샘플 비율 16에서 벡터 차원과 코드 수를 각각 바꿔 비교한다. 복원 FID(reconstruction FID, rFID)는 $256\times256$ ImageNet 검증 이미지 5만 장의 복원 품질을 평가하며 낮을수록 좋다. 코드북 사용률은 크기 65,536의 큐에 등장한 고유 코드 수를 전체 코드북 크기로 나눈 비율이다.

코드 수를 16,384개로 고정하고 벡터 차원을 256에서 8로 줄였을 때 rFID는 9.21에서 2.19로 낮아졌고 사용률은 0.29%에서 97.0%로 올랐다. 차원을 4까지 줄이자 rFID는 9.88로 높아졌다. 벡터 차원을 8로 고정한 비교에서 코드 수가 4,096개일 때 사용률은 100%로 가장 높았다. rFID는 16,384개일 때 2.19로 가장 낮았고, 4,096개와 32,768개에서는 각각 3.02와 2.26이었다.

표 3에서 다운샘플 비율 16을 유지하고 입력을 $256\times256$에서 $384\times384$로 키우면 격자는 $16\times16$에서 $24\times24$가 된다. 복원 이미지를 모두 $256\times256$으로 맞춰 비교했을 때 rFID는 2.19에서 0.94로 낮아졌고 코드북 사용률은 두 설정 모두 97.0%였다.

표 4의 $256\times256$ ImageNet 비교에서 다운샘플 비율 16인 LlamaGen 토크나이저의 rFID는 2.19였다. 같은 다운샘플 비율에서 코드북 크기가 같은 VQGAN은 4.99, MaskGIT은 2.28이었다. 세 모델 모두 ImageNet으로 학습했다.

다운샘플 비율 8에서 LlamaGen의 ImageNet rFID는 0.59였고, 연속 잠재 공간을 쓰는 SD-VAE와 SDXL-VAE는 각각 0.74와 0.68이었다. $256\times256$으로 맞춘 COCO val2017 5천 장에서는 LlamaGen의 rFID가 4.19, SDXL-VAE의 rFID가 4.07이었다. ImageNet의 구조적 유사도(SSIM)에서도 SDXL-VAE가 앞섰다. 이산 토크나이저와 연속 잠재 표현의 복원 순위는 데이터셋과 지표에 따라 달라졌으며, 표 4는 두 VAE의 학습 데이터를 미상으로 표시한다.

## 래스터 순서와 토큰별 분류기 없는 가이던스

생성기 학습에서는 코드 격자를 위에서 아래로 한 행씩, 각 행은 왼쪽에서 오른쪽으로 펼친다. 길이 $N=hw$인 시퀀스에서 $q_t$는 $t$번째 코드 인덱스, $q_{<t}$는 앞선 이미지 코드, $c$는 클래스 또는 텍스트 조건 임베딩이다. 각 위치의 다음 토큰 확률을 곱하면 전체 코드 시퀀스의 조건부 확률을 얻는다.

$$
P(q_{1:N}\mid c)=\prod_{t=1}^{N}P(q_t\mid q_{<t},c).
$$

클래스 조건부 학습에서는 이미지마다 열 가지 크롭의 코드를 사전에 계산해 둔다. 학습 중에는 그중 하나를 무작위로 골라 온라인 크롭과 비슷한 증강 효과를 얻는다.

분류기 없는 가이던스(classifier-free guidance, CFG)를 위해 클래스와 텍스트 모델 모두 학습 중 0.1의 확률로 조건 임베딩을 무조건부 임베딩으로 바꾼다. 추론에서 $\ell_c$와 $\ell_u$는 같은 이미지 접두사에 각각 조건 임베딩과 무조건부 임베딩을 넣어 얻은 로짓이다. 가이던스 강도 $s$를 사용해 각 후보 코드의 샘플링 로짓 $\ell_g$를 구한다.

$$
\ell_g=\ell_u+s(\ell_c-\ell_u).
$$

$\ell_c-\ell_u$는 조건이 각 후보 코드의 로짓을 얼마나 바꾸는지 나타낸다. $s=0$과 $s=1$을 대입하면 각각 무조건부 로짓과 조건부 로짓을 얻는다. $s>1$이면 조건부 로짓에서 그 차이와 같은 방향으로 더 이동한다. 두 경로가 공유하는 접두사에는 결합한 로짓으로 뽑은 코드 하나를 추가한다.

```text
prefix = []
repeat h * w times:
    conditional_logits = next_logits(condition, prefix)
    unconditional_logits = next_logits(null_condition, prefix)
    guided_logits = unconditional_logits + s * (conditional_logits - unconditional_logits)
    append sample(guided_logits) to prefix

grid = reshape_in_raster_order(prefix, h, w)
return decode(lookup_codebook(grid))
```

샘플링은 목표 격자의 코드 수에 도달하면 끝난다. 다운샘플 비율 16에서 이미지 한 장을 생성하는 데 필요한 순차 샘플링 횟수는 $384\times384$에서 576회, $256\times256$에서 256회다.

## 토큰 수와 모델 크기에 따른 생성 FID

표 5는 다운샘플 비율 16에서 $256\times256$ 이미지를 생성하는 256개 토큰 설정과 $384\times384$ 이미지를 생성하는 576개 토큰 설정을 비교한다. 두 설정 모두 50에폭 학습했고, 샘플링은 CFG 1.75, `top-k=0`(전체 코드북), `top-p=1.0`, 온도 1.0으로 맞췄다. 이 표의 FID는 생성 샘플을 모두 $256\times256$으로 맞춰 평가한 값이다.

| 생성기 | 파라미터 수 | 256개 토큰 FID ↓ | 576개 토큰 FID ↓ |
|---|---:|---:|---:|
| LlamaGen-B | 111M | 8.69 | 12.89 |
| LlamaGen-L | 343M | 4.21 | 5.01 |
| LlamaGen-XL | 775M | 3.39 | 3.42 |
| LlamaGen-XXL | 1.4B | 3.09 | 2.89 |
| LlamaGen-3B | 3.1B | 3.06 | 2.61 |

생성 해상도를 높여 576개 토큰을 사용한 설정에서 FID는 B·L·XL에서 높아졌고, XXL·3B에서 낮아졌다. 두 설정에서 토큰 수와 생성 해상도가 함께 달라지므로, 관찰한 차이는 두 요소가 결합된 결과다.

저자들은 80GB A100 GPU에서 모델을 학습했다. 파라미터가 1.4B 미만인 모델에는 분산 데이터 병렬화(DDP)를 사용했고, 1.4B 이상에서는 GPU 메모리 사용량을 줄이기 위해 완전 샤딩 데이터 병렬화(FSDP)를 적용했다. 그림 2의 CFG 적용 패널에서 B부터 XXL까지 모델 규모가 커지면서 FID가 크게 낮아졌고, XXL과 3B의 차이는 작았다. 저자들은 제한된 ImageNet 학습 데이터 규모를 가능한 설명으로 제시했다.

![모델 크기와 학습 에폭에 따른 ImageNet FID를 CFG 미적용과 적용으로 나눠 보여 주는 그래프](/assets/img/posts/autoregressive-model-beats-diffusion-llama-for-s/figure2.png){: w="800" }
_그림 2. CFG 적용 여부에 따른 모델 크기별 ImageNet FID 학습 곡선._

## ImageNet 벤치마크와 CFG에 따른 정밀도·재현율 변화

클래스 조건부 ImageNet 비교는 FID를 주 지표로 사용하며, Inception Score(IS), 정밀도(precision), 재현율(recall)도 함께 보고한다. 다음은 논문 표 6의 발췌다. 표 6에서 가장 낮은 FID를 기록한 LlamaGen-3B의 가이던스 강도는 1.65다. 부록 표 10에 기록된 3B의 해당 설정은 300에폭 학습 후 $384\times384$ 이미지를 생성해 $256\times256$으로 축소해 평가했다.

| 모델 | 파라미터 수 | FID ↓ | IS ↑ | 정밀도 ↑ | 재현율 ↑ |
|---|---:|---:|---:|---:|---:|
| StyleGan-XL | 166M | 2.30 | 265.1 | 0.78 | 0.53 |
| LDM-4 | 400M | 3.60 | 247.7 | — | — |
| DiT-XL/2 | 675M | 2.27 | 278.2 | 0.83 | 0.57 |
| MaskGIT | 227M | 6.18 | 182.1 | 0.80 | 0.51 |
| ViT-VQGAN-re | 1.7B | 3.04 | 227.4 | — | — |
| LlamaGen-3B, CFG 1.65 | 3.1B | 2.18 | 263.33 | 0.81 | 0.58 |

ViT-VQGAN의 `-re`는 기각 샘플링(rejection sampling)을 사용한 설정이다. DiT-XL/2는 LlamaGen-3B보다 파라미터 수가 적으면서 IS와 정밀도가 더 높았다. 저자들은 공개한 LlamaGen 모델의 시각 생성 품질이 논문 발표 당시의 최상위 확산 모델에 뒤처진다고 밝혔다.

표 6에서 같은 3B 모델의 CFG를 1.65에서 2.00으로 높이면 정밀도는 0.81에서 0.84로 오르고, 재현율은 0.58에서 0.54로 내려간다. FID는 2.18에서 2.81로 높아진다. 그림 3에서 LlamaGen-L은 탐색한 CFG 값 가운데 2.0에서 FID가 가장 낮았고, IS는 그보다 높은 CFG에서도 올랐다. 같은 그림의 `top-k` 비교에서는 후보를 늘릴 때 FID와 IS가 함께 낮아지는 구간이 있다. 저자들은 주 지표인 FID를 기준으로 전체 코드북을 기본 샘플링 후보로 사용했다.

![LlamaGen-L의 CFG 강도와 top-k에 따른 FID 및 Inception Score 비교](/assets/img/posts/autoregressive-model-beats-diffusion-llama-for-s/figure3.png){: w="800" }
_그림 3. LlamaGen-L에서 CFG 강도와 top-k를 각각 바꿨을 때의 FID와 IS._

## LAION-COCO 사전 학습과 고해상도 미세 조정

775M 텍스트 조건부 생성기는 먼저 LAION-COCO의 이미지·캡션 약 5천만 쌍으로 $256\times256$에서 학습하고, 이후 미적 품질이 높은 내부 이미지 1천만 장으로 $512\times512$에서 미세 조정했다. 첫 단계의 데이터는 유효한 이미지 URL, 미적 점수, 워터마크 점수, CLIP 이미지·텍스트 유사도, 이미지 크기를 기준으로 걸렀다. 짧은 캡션은 LAION-COCO의 BLIP 생성 캡션을 사용했다. 두 번째 단계에서는 LLaVA가 작성한 긴 캡션과 그 첫 문장을 뽑은 짧은 캡션을 함께 활용했다.

생성기를 학습하기 전에 두 데이터를 합쳐 이미지 토크나이저를 미세 조정했다. 생성기 학습에는 중앙 크롭의 이미지 코드와 FLAN-T5 XL로 미리 계산한 캡션 임베딩을 사용했다. 텍스트 조건 시퀀스의 최대 길이는 120토큰이며, 배치 처리를 위해 왼쪽 패딩을 적용했다.

그림 4의 COCOPrompts 예시에서 저자들은 첫 단계 모델이 프롬프트와 이미지의 대응을 학습했고 두 번째 단계 이후에 시각적 완성도가 좋아졌다고 평가했다. 이 비교에서는 데이터 출처, 캡션 구성, 학습 해상도가 함께 바뀌었다.

![네 가지 COCOPrompts에 대해 위쪽에 1단계, 아래쪽에 2단계 모델의 생성 결과를 배치한 예시](/assets/img/posts/autoregressive-model-beats-diffusion-llama-for-s/figure4.jpg){: w="700" }
_그림 4. 같은 COCOPrompts를 입력했을 때 두 학습 단계의 모델이 생성한 이미지._

저자들은 부록의 PartiPrompts 생성 예시를 바탕으로 더 긴 캡션에서도 텍스트와 이미지의 정렬이 경쟁력 있다고 정성적으로 평가했다. 보고된 실패 유형에는 이미지 속 문자 렌더링 오류, 개수 세기 오류, 흔한 오개념이 포함된다.

## KV 캐시를 쓰는 기준 구현과 vLLM의 배치 생성 시간

논문은 Llama 구조를 지원하는 vLLM을 이미지 토큰 생성에 적용했다. 표 7의 기준 구현도 키·값 캐시(KV cache)를 사용한다. 측정값은 $384\times384$ 이미지 8장을 생성하는 데 걸린 시간이다. CFG가 각 이미지의 조건부·무조건부 경로를 모두 계산하므로 배치 크기는 16이다.

| 모델 | 기준 구현 시간 | vLLM 시간 |
|---|---:|---:|
| LlamaGen-B | 7.80초 | 2.39초 |
| LlamaGen-XL | 19.76초 | 4.84초 |
| LlamaGen-XXL | 26.38초 | 6.36초 |

표에 표시된 시간으로 계산하면 B와 XXL의 기준 구현 시간은 각각 vLLM 시간의 약 3.3배와 4.1배였다. 당시 실험에서 사용한 vLLM PagedAttention이 3B 모델의 어텐션 헤드 차원 100을 지원하지 않아 3B는 속도 비교에서 빠졌다.
