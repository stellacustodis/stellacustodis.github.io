---
title: "LUMINA-MGPT: ILLUMINATE FLEXIBLE PHOTOREALISTIC TEXT-TO-IMAGE GENERATION WITH MULTIMODAL GENERATIVE PRETRAINING"
seo_title: "Lumina-mGPT 논문 리뷰: 자기회귀로 다양한 비율의 이미지 생성"
date: 2026-11-26 16:22:22 +0900
permalink: /posts/lumina-mgpt-illuminate-flexible-photorealistic-t/
categories:
  - AI
  - Paper Review
tags: [paper-review, autoregressive, multimodal, text-to-image, vq-vae]
description: "Lumina-mGPT가 Chameleon에서 출발해 여러 종횡비의 1K급 이미지를 생성하는 과정을 살펴본다. 이미지의 크기와 행 경계를 기록하는 Uni-Rep, 두 미세조정 단계, 토큰별 디코딩 설정이 맡는 역할을 정리한다."
related: [chameleon-mixed-modal-early-fusion-foundation-mo, autoregressive-model-beats-diffusion-llama-for-s, fluid-scaling-autoregressive-text-to-image-gener, emu3-next-token-prediction-is-all-you-need]
paper:
  authors: "Dongyang Liu, Shitian Zhao, Le Zhuo, Weifeng Lin, Yu Qiao, Hongsheng Li, Peng Gao"
  venue: "arXiv 2024"
  institutions: ["Shanghai AI Laboratory", "The Chinese University of Hong Kong"]
  notable_authors: ["Hongsheng Li"]
  arxiv: "https://arxiv.org/abs/2408.02657v1"
  code: "https://github.com/Alpha-VLLM/Lumina-mGPT"
---

## Chameleon에서 이어받는 텍스트·이미지 토큰 모델

Lumina-mGPT는 텍스트와 이미지가 섞인 시퀀스로 사전학습한 트랜스포머를 미세조정해 여러 종횡비의 이미지를 1K급까지 자기회귀(autoregressive) 방식으로 생성한다. 이미지의 크기와 행 경계를 토큰으로 기록하고, 해상도를 단계적으로 높여 더 긴 시퀀스를 학습한다. 이후 같은 모델을 이미지 편집과 밀집 예측에도 적용한다.

초기 자기회귀 이미지 생성 모델인 DALL-E와 [CogView](/posts/cogview-mastering-text-to-image-generation-via-t/)는 이미지를 이산 코드로 바꾼 뒤 한 토큰씩 예측했다. 논문은 Parti와 [LlamaGen](/posts/autoregressive-model-beats-diffusion-llama-for-s/)을 별도 텍스트 인코더의 표현을 이미지 토큰 생성에 사용하는 인코더–디코더 계열로 분류한다. Lumina-mGPT는 멀티모달 생성 사전학습(multimodal generative pretraining, mGPT)을 거친 Chameleon의 공개 7B·30B 체크포인트에서 출발한다. 공개 Chameleon에서는 이미지 생성 기능을 사용할 수 없었으며, Lumina-mGPT는 이 가중치에서 고해상도 이미지 생성과 추가 시각 작업을 학습한다.

논문의 표 1에서 Chameleon은 Lumina-mGPT와 디코더 전용 구조 및 멀티모달 사전학습을 공유한다. OFA와 Unified-IO 계열은 여러 작업을 시퀀스로 처리한 선례다. 표의 기능 표시는 논문 저자들이 비교 대상에 부여한 분류를 따른다.

| 방법 | 모델 구조 | 멀티모달 사전학습 | 유연한 실사 이미지 생성 | 작업 확장성 |
|---|---|---|---|---|
| DALL-E | 디코더 전용 | × | × | × |
| CogView | 디코더 전용 | × | × | × |
| Parti | 인코더–디코더 | × | × | × |
| LlamaGen | 인코더–디코더 | × | × | × |
| OFA | 인코더–디코더 | ✓ | × | ✓ |
| Unified-IO | 인코더–디코더 | × | × | ✓ |
| Unified-IO 2 | 인코더–디코더 | ✓ | × | ✓ |
| Chameleon | 디코더 전용 | ✓ | × | × |
| Lumina-mGPT | 디코더 전용 | ✓ | ✓ | ✓ |

Chameleon은 텍스트를 바이트 쌍 인코딩(byte pair encoding, BPE)으로 토큰화한다. 이미지는 벡터 양자화 변분 오토인코더(vector-quantized variational autoencoder, [VQ-VAE](/posts/neural-discrete-representation-learning/))로 공간 크기를 줄이고, 격자의 각 위치를 고정 코드북의 항목으로 치환한다. 이미지 코드 격자를 펼쳐 텍스트 토큰과 이어 붙이면, 하나의 디코더 전용 트랜스포머가 두 종류의 토큰을 모두 예측할 수 있다.

길이 $T$인 혼합 시퀀스 $x$에서 $x_t$는 위치 $t$의 이산 토큰이다. 모델은 앞선 토큰을 문맥으로 삼아 다음 토큰의 조건부 분포를 학습한다.

$$
x=(x_1,\ldots,x_T),\qquad p(x_t\mid x_1,\ldots,x_{t-1}).
$$

Lumina-mGPT의 미세조정 데이터는 단일 턴 또는 여러 턴의 대화로 구성한다. 앞선 토큰은 예측의 문맥으로 사용하고, 다음 토큰 예측 손실은 응답 위치에만 적용한다.

트랜스포머 블록은 회전 위치 임베딩(rotary positional embedding, RoPE)과 SwiGLU를 사용한다. 모델 규모와 문맥 길이를 늘릴 때 중간 활성값을 제어하기 위해 사전·사후 정규화와 쿼리·키 정규화(query-key normalization, QK-Norm)를 적용한다. 학습에는 로짓(logit) 크기의 증가를 억제하는 z-loss도 더한다. 저자들은 이 항을 뺀 시도에서 로짓 크기가 급증하고 손실이 발산했다고 보고했다.

## Uni-Rep이 1차원 코드에 남기는 이미지 크기와 행 경계

$512\times512$, $256\times1024$, $1024\times256$ 이미지는 같은 수의 이미지 코드로 표현될 수 있다. 코드 격자를 1차원으로 펼치면 시퀀스 길이만으로 원래 종횡비를 구분할 수 없다.

Uni-Rep(Unambiguous Image Representation)은 `<start-of-image>` 직후에 높이와 너비를 나타내는 토큰을 차례로 넣는다. 그림 2에서 너비 512, 높이 384인 이미지의 시퀀스는 `SOI → 384 → 512`로 시작한다. 각 코드 행 뒤에는 `<end-of-line>`을 붙이고, 마지막 행의 표식 뒤에 `<end-of-image>`를 둔다. 크기 토큰은 이미지 코드를 생성하기 전에 전체 형태를 정하고, 행 끝 토큰은 코드를 생성하는 동안 공간적 기준점을 제공한다.

코드 격자가 $H_q$행과 $W_q$열이라면 각 행에는 코드 $W_q$개와 행 끝 토큰 하나가 있다. 따라서 행 끝 표식을 포함한 코드 구간의 토큰 수는 다음과 같다.

$$
H_q(W_q+1).
$$

![해상도를 요청하는 프롬프트와 크기 및 행 경계를 기록하는 Uni-Rep](/assets/img/posts/lumina-mgpt-illuminate-flexible-photorealistic-t/figure2.png){: w="700" }
_그림 2. 왼쪽 아래는 해상도를 지정하는 프롬프트이고, 오른쪽 아래는 크기 토큰과 행 끝 표식을 포함한 이미지 시퀀스다._

그림 10은 마지막 이미지 토큰의 평균 어텐션(attention) 로짓을 보여 준다. 가까운 토큰에서 로짓이 더 큰 경향과 함께, 이미지 시작 토큰과 행 끝 토큰에 큰 값이 모이는 어텐션 싱크(attention sink) 패턴이 관찰됐다. 저자들은 거리에 따른 경향을 RoPE의 장거리 감쇠 특성과 연결했다. 이미지 시작 토큰의 값이 텍스트 토큰보다 높은 현상에 대해서는 앞선 텍스트의 의미 정보가 시작 토큰에 모였을 가능성을 제시했다.

![마지막 이미지 토큰에서 이미지 시작 및 행 끝 토큰에 모인 어텐션 로짓](/assets/img/posts/lumina-mgpt-illuminate-flexible-photorealistic-t/figure10.png){: w="800" }
_그림 10. 왼쪽 확대 영역은 이미지 시작 토큰, 오른쪽 확대 영역은 행 끝 토큰에 해당하는 위치를 표시한다._

## 512²에서 1024²까지 면적을 키우는 FP-SFT

FP-SFT(Flexible Progressive Supervised Finetuning)는 이미지의 너비와 높이의 곱이 각각 $512^2$, $768^2$, $1024^2$에 가까운 세 단계로 진행한다. 각 단계에서 면적은 비슷하고 종횡비가 다른 후보 해상도를 준비한 뒤 이미지마다 적합한 후보를 배정한다. 프롬프트에는 `Generate an image of {width}x{height}`로 원하는 크기를 제시하고 이미지 설명을 잇는다. 따라서 추론에서 지정할 크기 조건이 미세조정 때부터 이미지 설명과 함께 입력된다.

저해상도 단계는 시퀀스가 짧아 같은 시간에 더 많은 데이터를 처리할 수 있다. 저자들은 이 단계에서 구도와 시각 개념을 폭넓게 학습하고, 처리량이 낮은 고해상도 단계에서는 고주파 세부 묘사에 집중하도록 학습을 배분했다. 논문이 보고한 고품질 이미지–텍스트 미세조정 데이터 규모는 1,000만 쌍이다. FP-SFT에는 기존 능력의 망각을 줄이기 위해 OpenHermes 2.5의 순수 텍스트 데이터와 Mini-Gemini의 이미지→텍스트 데이터도 섞었다.

그림 4의 단계별 샘플에서는 해상도가 높아질수록 저자들이 VQ-VAE의 영향으로 해석한 시각적 왜곡이 줄고 세부 묘사가 늘었다. 이 비교에서는 출력 해상도와 체크포인트의 학습 이력이 함께 달라진다.

![512×512, 768×768, 1024×1024 미세조정 단계별 생성 이미지와 확대 영역](/assets/img/posts/lumina-mgpt-illuminate-flexible-photorealistic-t/figure4.jpg){: w="800" }
_그림 4. 세 해상도 단계에서 생성한 인물과 여우 이미지의 세부 영역을 확대해 비교한다._

## Omni-SFT에서 이미지와 공간 지도의 입출력 역할을 바꾼다

Omni-SFT(Omnipotent Supervised Finetuning)는 FP-SFT를 마친 모델에 이미지 편집, 밀집 예측(dense prediction), 공간 조건부 생성을 추가한다. 밀집 예측은 이미지와 지시를 받아 깊이 지도나 분할 지도 같은 시각 응답을 생성한다. 공간 조건부 생성은 깊이, 표면 법선, 자세, 분할 등의 지도를 텍스트와 함께 받아 이미지를 생성한다. 공간 지도의 역할이 출력에서 입력으로 바뀌어도, 입출력을 이산 토큰으로 표현하면 같은 다음 토큰 예측 목적을 쓸 수 있다.

편집에는 MagicBrush와 SEED의 데이터를 사용한다. 시각 예측 데이터에는 자세·깊이·표면 법선 외에도 OneFormer로 LAION 이미지에 부여한 의미 분할 라벨과 RefCOCO의 객체 지칭 데이터가 들어간다. 공간 조건부 생성에는 자체 데이터를 쓰며, 이전 FP-SFT 데이터도 일부 다시 사용한다.

두 미세조정 단계의 공통 최적화 설정은 AdamW, 학습률 $2\times10^{-5}$, 가중치 감쇠 $0.1$, $\beta=(0.9,0.95)$다. 7B와 30B 모두 z-loss 가중치를 $10^{-5}$로 설정했고, 7B에는 확률 $0.05$의 드롭아웃을 추가했다. 모델 학습에는 PyTorch FSDP와 그래디언트 체크포인팅을 사용했다. 학습 처리량을 높이기 위해 데이터를 미리 토큰화하고, 각 전역 배치에 토큰 길이가 비슷한 예제들을 묶었다.

논문 후반의 그림 12–16은 텍스트 대화와 시각 질의응답, 여러 턴에 걸친 이미지 편집, 시각 예측, 공간 조건부 생성의 사례를 담고 있다. 자연어 지시에 따라 각 작업의 출력 형식을 생성하는 모습을 정성적으로 보여 준다.

## 이미지 구간에서 달라지는 가이던스와 샘플링 설정

Lumina-mGPT는 이미지 코드를 예측할 때 분류기 없는 가이던스(classifier-free guidance, CFG)를 로짓에 적용한다. 현재 생성 위치에서 $l$은 전체 문맥을 조건으로 얻은 로짓 벡터이고, $l'$은 현재 이미지의 `<start-of-image>` 뒤에 나온 토큰만을 조건으로 얻은 로짓 벡터다. 두 벡터의 같은 성분은 같은 후보 토큰에 대응하며, $s$는 가이던스의 세기다. 원문에서 가이던스를 적용한 로짓은 다음과 같다.

$$
l_{\mathrm{cfg}} = l + s(l-l').
$$

$s=0$이면 전체 문맥으로 얻은 로짓 $l$을 그대로 쓴다. $s>0$이면 전체 문맥을 포함했을 때 로짓이 높아진 후보는 더 높아지고, 낮아진 후보는 더 낮아진다. 학습에서는 이미지 시작 토큰 이전의 문맥을 확률 10%로 제거해 추론에서 필요한 두 문맥 조건에 모델을 노출한다.

텍스트에서는 top-k가 5여도 잘 동작했고, 이미지에서는 저자들이 반복적 패턴을 피하는 설정의 예로 2,000을 들었다. 생성된 경계 토큰에 따라 샘플링 설정을 바꾸는 절차를 의사코드로 표현하면 다음과 같다.

```text
텍스트 설정으로 시작한다

새 토큰을 예측할 때마다:
    전체 문맥으로 로짓 l을 계산한다
    이미지 코드를 예측하는 위치라면:
        현재 이미지 시작 토큰 뒤의 토큰만으로 로짓 l′을 계산한다
        l을 l + s × (l - l′)로 바꾼다

    현재 설정으로 다음 토큰을 샘플링해 문맥에 붙인다
    생성한 토큰이 <start-of-image>이면 이미지 설정으로 전환한다
    생성한 토큰이 <end-of-image>이면 텍스트 설정으로 복귀한다
```

전체 문맥과 현재 이미지 구간 각각에 키·값 캐시(KV cache)를 사용하면 이전 토큰의 계산을 재사용할 수 있다. 한 대화에서 이미지를 여러 번 생성할 경우 짧은 문맥의 기준은 매번 현재 이미지의 시작 토큰이다.

디코딩 비교의 기준 설정은 온도 $T=1.0$, top-k 2,000, CFG 4.0이다. 그림 8은 이 기준에서 한 값씩 바꾼 정성 비교다.

| 바꾼 설정 | 비교 값 | 보고된 관찰 |
|---|---|---|
| 온도 | 0.7, 0.8, 0.9, 1.0 | 낮은 값에서는 표면이 과도하게 매끈해졌다. 값을 높이면 세부 묘사가 늘면서 시각적 왜곡 가능성도 커졌다. |
| top-k | 50, 500, 2,000, 8,192 | 후보를 넓히면 내용과 질감이 다양해지고 시각적 왜곡 가능성도 커졌다. 8,192는 사용한 VQ-VAE의 코드북 크기다. |
| CFG | 1.0, 2.0, 4.0, 8.0 | 저자들은 제시한 샘플에서 가이던스가 커질수록 시각적 품질이 개선됐다고 평가했다. |

![온도와 top-k, CFG를 한 항목씩 바꾼 생성 이미지 비교](/assets/img/posts/lumina-mgpt-illuminate-flexible-photorealistic-t/figure8.jpg){: w="700" }
_그림 8. 첫째 행은 온도, 둘째 행은 top-k, 셋째 행은 CFG를 바꿨을 때의 생성 샘플이다._

이 절에 쓰인 원리는 [힙과 top-k 선택](/posts/cs-heap-topk/)에서 다룬다.

## LlamaGen·Parti·Lumina-Next-SFT와의 생성 비교

Lumina-mGPT의 시연에는 $1024\times1024$뿐 아니라 $640\times1536$, $1280\times800$도 포함된다. Lumina-mGPT는 각 출력 해상도에 해당하는 이미지 코드 시퀀스를 직접 생성한다. 논문에서 비교한 LlamaGen은 $512\times512$ 고정 해상도를 사용했고, Parti는 추가 초해상도 모델로 $1024\times1024$를 생성했다.

그림 3의 정성 비교에서 저자들은 Lumina-mGPT가 LlamaGen과 Parti보다 세부 묘사와 시각적 완성도에서 좋은 예시를 보였다고 평가했다. 같은 비교에서 텍스트 지시 준수는 20B 모델인 Parti가 앞섰다고 평가했다. 모델별 학습 데이터와 계산 비용도 달랐다. 예를 들어 논문은 LlamaGen이 저품질 이미지–텍스트 5,000만 쌍 규모의 데이터에 자체 미적 품질 데이터 1,000만 쌍을 더해 학습했다고 설명한다.

![Lumina-mGPT, LlamaGen, Parti의 텍스트 기반 이미지 생성 비교](/assets/img/posts/lumina-mgpt-illuminate-flexible-photorealistic-t/figure3.jpg){: w="700" }
_그림 3. 위쪽 두 행은 LlamaGen과 Lumina-mGPT, 아래쪽 두 행은 Parti와 Lumina-mGPT의 생성 결과다._

확산 모델과의 비교에는 Lumina-Next-SFT를 사용했다. 논문은 두 모델에 같은 학습 데이터와 학습 예산을 사용했고 모델 규모는 비슷했다고 설명한다. 같은 프롬프트에서 생성한 샘플의 미적 스타일과 세부 묘사는 비슷했다. 시드를 바꾼 그림 5에서는 Lumina-mGPT가 더 다양한 구도와 질감을 보였다. 저자들은 디코딩에 사용한 높은 온도와 top-k가 차이에 일부 기여했을 가능성을 제시했다.

![같은 프롬프트에서 시드를 바꾼 Lumina-mGPT와 Lumina-Next-SFT의 생성 결과](/assets/img/posts/lumina-mgpt-illuminate-flexible-photorealistic-t/figure5.jpg){: w="700" }
_그림 5. 인물과 꽃병을 각각 네 개의 시드로 생성한 결과다._

그림 6의 영단어 렌더링 예시에서 Lumina-mGPT가 만든 `Hope`, `Brew`, `Joy`는 읽을 수 있었고 `Bloom`의 철자는 어긋났다. 그림 7은 동물과 물체를 이모지로 적은 영어 지시 두 개와 중국어 지시 두 개를 비교한다. 이 예시에서는 Lumina-Next-SFT가 입력 지시를 더 잘 따랐다. Lumina-mGPT는 숲속에서 먹이를 찾는 사슴을 요청한 중국어 지시에 음식 이미지를 생성했다. 저자들은 이 차이를 Chameleon의 다국어 사전학습 데이터 범위와 Lumina-Next-SFT 텍스트 인코더의 다국어 능력 차이로 해석했다.

## 같은 VQ 디코더에서 복원 결과를 바꾸는 코드 정제

VQ-VAE가 이미지를 압축하면 경계, 머리카락, 글자 같은 고주파 정보가 손실될 수 있다. 저자들은 Chameleon의 VQ-VAE에서 특히 글자와 얼굴을 복원할 때 이 병목이 드러난다고 보고했다.

코드 정제 실험에서는 인코딩한 이미지와 `No edit. <|image|>` 지시를 Lumina-mGPT에 입력한다. 모델이 다시 생성한 이미지 코드를 Chameleon의 VQ 디코더로 복원한다. 직접 복원과 코드 정제 후 복원은 같은 디코더를 사용하므로 두 경로에서 달라지는 것은 디코더에 공급하는 코드 시퀀스다. 그림 9에서는 정제 후 세부 묘사와 글자 표현이 개선됐다. 저자들은 제시한 예시에서 [SDXL](/posts/sdxl-improving-latent-diffusion-models-for-high/) VAE에 견줄 만한 복원 품질을 보였다고 평가했다.

![원본과 Chameleon VQ-VAE 직접 복원, 코드 정제 후 복원, SDXL VAE 복원의 비교](/assets/img/posts/lumina-mgpt-illuminate-flexible-photorealistic-t/figure9.jpg){: w="700" }
_그림 9. 위에서부터 원본, VQ-VAE 직접 복원, 코드 정제 후 복원, SDXL VAE 복원이다._

## 고해상도의 순차 생성 지연과 공간 조건 실패

고해상도에서는 이미지 코드 시퀀스가 길어지고 토큰별 모델 평가가 누적된다. KV 캐시를 사용해도 출력 토큰은 순서대로 생성해야 한다. 저자들은 전체 고해상도 이미지 시퀀스를 생성하는 데 수 분이 걸리는 경우가 있으며, 가속 샘플러를 쓰는 확산 모델보다 느리다고 보고했다. 코드 정제에서도 VQ-VAE로 인코딩한 뒤 자기회귀 모델이 새 코드 시퀀스를 생성하는 비용이 추가된다.

텍스트로 이미지를 만들 때 사람이나 동물의 팔다리 형태가 부자연스러울 수 있다. 밀집 예측에서는 결과가 부정확하거나, 공간 조건부 생성에서는 입력 지도와 결과 이미지의 의미가 어긋나는 사례도 나타났다. 저자들은 SD3, Kolors, HunyuanDiT에 비해 Lumina-mGPT의 텍스트 지시 준수가 부족하다고 보고했다. 논문은 세 비교 모델의 사전학습 데이터가 각각 10억 이미지–텍스트 쌍 규모였다고 소개하고, 학습 자원과 데이터 규모 차이를 지시 준수 격차의 가능한 원인으로 제시한다.

![사람과 동물의 형태 왜곡, 밀집 예측 오류, 공간 조건부 생성 실패 사례](/assets/img/posts/lumina-mgpt-illuminate-flexible-photorealistic-t/figure11.jpg){: w="700" }
_그림 11. 첫째 행은 생성 이미지의 형태 왜곡, 둘째 행은 깊이와 객체 위치 예측 오류, 셋째 행은 표면 법선과 자세 조건을 따르는 데 실패한 사례다._
