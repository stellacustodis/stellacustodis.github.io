---
title: "Efficient and Robust Drafting with Multi-Token Prediction"
seo_title: "G-MTP 논문 리뷰: Gemma 4를 가속하는 다중 토큰 예측"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/efficient-and-robust-drafting-with-multi-token-p/
categories:
  - AI
  - Paper Review
tags: [paper-review, speculative-decoding, multi-token-prediction, llm-inference, on-device]
description: "Gemma 4 backbone의 마지막 hidden state와 KV cache를 그대로 읽는 4층 공유 MTP drafter(G-MTP)의 구조를 식 단위로 정리하고, H100·모바일 기기 가속과 도메인 fine-tuning 뒤 drafter를 다시 맞추는 실험을 살펴본다."
related: [attention-is-all-you-need, flashattention-fast-and-memory-efficient-exact-a]
paper:
  authors: "Filippo Galgani, Ziwei Ji, Omri Homburger, Ganesh Jawahar, Michelle Ramanovich, Ivan Korotkov, Luciano Martins, Utku Evci, Edouard Yvinec, Pooja Consul, Vivek Kumar, Tal Schuster"
  venue: "arXiv 2026"
  institutions: ["Google"]
  arxiv: "https://arxiv.org/abs/2611.25813"
  code: "https://github.com/google-research/gemma4-mtp-drafter-domain-adaptation"
---

추측 디코딩(speculative decoding)에서는 가벼운 drafter가 앞으로 나올 토큰 여러 개를 제안하고, target 모델이 이를 한 번의 병렬 forward로 검증한다. drafter가 독립 모델이면 문맥 전체를 따로 prefill하고 자기 KV cache도 따로 유지해야 한다. Google의 이 논문은 Gemma 4 backbone 끝에 4층 공유 Transformer 블록(G-MTP)을 붙여 backbone의 마지막 hidden state와 KV cache를 그대로 재사용한다. 보고된 decoding 가속은 H100에서 최대 3.14×(31B), 스마트폰 GPU에서 최대 2.18×(E4B)다. 어휘 projection을 클러스터 단위로 줄이는 장치는 작은 E2B·E4B drafter에만 쓰였고, 위 두 최대치는 모두 전체 어휘 projection으로 잰 값이다. clustered projection의 효과는 Pixel 11의 모바일 NPU에서 따로 측정되었다. 여기에 더해 논문은 backbone을 도메인 fine-tuning할 때 drafter를 함께 학습하거나, fine-tuning이 끝난 backbone에 맞춰 drafter만 증류로 다시 맞추는 LoRA 기반 절차를 제시한다.

## 독립 drafter의 prefill 부담과 순차형 MTP의 계보

논문의 출발점은 표준 Transformer가 토큰 하나를 만들 때마다 전체 forward pass를 한 번 거친다는 사실이다. 이 방식은 현대 하드웨어를 충분히 활용하지 못하고 메모리 대역폭에 부담을 준다. 추측 디코딩은 작은 draft 모델로 여러 토큰을 앞서 예측하고 target이 이를 병렬로 검증해 이 병목을 줄인다. 하지만 독립 draft 모델은 문맥 전체를 스스로 처리해야 하므로 prefill 연산과 별도의 메모리가 더해진다. 저자들은 이 부담이 서버 클러스터에서는 처리량을 떨어뜨리고, 휴대전화처럼 메모리가 제한된 기기에서는 배포 자체를 막는다고 본다.

2장은 drafter 설계를 두 갈래로 정리한다. 한쪽은 병렬형이다. blockwise parallel decoding, Medusa, 멀티 토큰 예측(multi-token prediction, MTP; Gloeckle et al., 2024)은 서로 독립인 비자기회귀(non-autoregressive) head 여러 개를 학습해 여러 위치를 한 번에 예측한다. DFlash는 이 병렬 drafting을 drafting 속도 쪽으로 더 최적화했다. 다른 쪽은 순차형이다. EAGLE과 Hydra, Recurrent Drafter 계열은 앞선 hidden state와 이미 샘플링된 토큰을 조건으로 다음 draft 토큰을 자기회귀(autoregressive)로 만든다. DeepSeek-V3, Gemma 4, Qwen3, GLM-4.5, MiMo도 순차형 MTP를 채택했다. 이전 MTP 설계 일부는 lookahead 스텝마다 별도 모듈을 두지만, G-MTP는 FastMTP처럼 4층 블록 하나를 모든 스텝에서 재사용해 메모리를 아낀다.

입력 설계는 EAGLE의 특징 불확실성(feature uncertainty) 지적을 따른다. 하나의 hidden state에서 타당한 토큰 분기가 여러 개 나올 수 있으므로, 특징 시퀀스만 가지고는 다음 특징을 예측할 때 어느 분기를 따라가는지 모호하다. EAGLE은 한 스텝 앞선 토큰 시퀀스를 함께 넣어, 실제로 샘플링된 토큰으로 예측을 고정했다. G-MTP는 별도의 feature-pooling 층 없이 backbone의 현재 hidden state와 새로 샘플링된 토큰의 임베딩을 결합해 같은 통찰을 반영한다.

KV cache 쪽 선행 연구로는 drafter를 target의 KV cache에 느슨하게 결합한 연구(Tandem transformers, GliDe with CaPE)와 decoder를 최소한의 교차 어텐션 구조로 다시 설계한 연구(Zhong et al., 2025)가 있다. 이들과 비교해 G-MTP가 내세우는 차별점은 backbone의 주 KV cache를 복사 없이 직접 공유한다는 것이다. 한편 fine-tuning된 backbone 앞에서는 drafter 분포가 어긋날 수 있다(DistillSpec). 이 문제는 뒤의 도메인 적응 실험으로 이어진다.

## 식 (1)~(3): backbone 마지막 hidden state에서 출발하는 재귀 drafter

G-MTP의 drafting은 target이 토큰 $x_{t+1}$을 막 샘플링한 시점에서 시작한다. 식에 쓰이는 기호는 다음과 같다.

| 기호 | 의미 | 차원 |
|---|---|---|
| $e(x_{t+1})$ | 새로 샘플링된 토큰의 (scaled) 임베딩. backbone 임베딩 테이블에서 가져온다 | $\mathbb{R}^{d_{\text{target}}}$ |
| $h_t^{(L)}$ | backbone 마지막 층 hidden state. final RMSNorm 이후 값이다 | $\mathbb{R}^{d_{\text{target}}}$ |
| $W_{\text{down}}$ | 이어 붙인 벡터를 drafter 차원으로 내리는 투영 | $\mathbb{R}^{d_{\text{draft}}\times 2d_{\text{target}}}$ |
| $z_k$ | $k$번째 drafting 스텝의 입력 | $\mathbb{R}^{d_{\text{draft}}}$ |
| $h_{t+k}^{(\text{draft})}$ | drafter 최종 RMSNorm의 출력 | $\mathbb{R}^{d_{\text{draft}}}$ |
| $W_{\text{up}}$ | drafter 상태를 target 차원으로 되돌리는 투영 | $\mathbb{R}^{d_{\text{target}}\times d_{\text{draft}}}$ |
| $\tilde{x}_{t+k}$ | drafter가 제안한 draft 토큰 | — |
| $K_{\text{backbone}}, V_{\text{backbone}}$ | backbone의 prefill된 KV cache (다음 절) | — |

$d_{\text{draft}}$는 E2B·E4B에서 256, 12B·26B MoE·31B에서 1024다.

첫 스텝의 입력은 두 벡터를 이어 붙인 뒤 drafter 차원으로 내려서 만든다.

$$
z_1 = W_{\mathrm{down}}\left[\, e(x_{t+1}) \,\Vert\, h_t^{(L)} \,\right] \qquad (1)
$$

두 입력은 역할이 다르다. $h_t^{(L)}$은 target이 지금까지의 문맥에서 계산한 의미 표현이고, $e(x_{t+1})$은 그 표현에서 실제로 어느 토큰이 뽑혔는지를 알려 준다. 앞의 EAGLE 논의에 비추어 보면, $e(x_{t+1})$을 빼면 drafter는 같은 hidden state에서 갈라지는 여러 분기 가운데 무엇을 이어 갈지 알 수 없다. 3.1절은 $h_t^{(L)}$ 쪽의 근거를 제시한다. 독립 drafter는 텍스트 이력만으로 예측하므로 target이 계산한 내부 의미에 "눈먼(blind)" 상태가 되어 수락률이 낮아지고, target 활성값 주입이 그 대안이라는 설명이다.

$k \ge 1$인 모든 스텝에서 공유 4층 블록은 $z_k$를 입력으로 받아 backbone의 prefill된 KV cache에 교차 어텐션(cross-attention)한다.

$$
h_{t+k}^{(\mathrm{draft})} = \mathrm{Transformer}_{\mathrm{draft}}\left(z_k,\, K_{\mathrm{backbone}},\, V_{\mathrm{backbone}}\right) \qquad (2)
$$

draft 토큰은 아직 target이 검증하지 않았으므로, $k>1$부터 drafter는 backbone을 다시 거치지 않고 재귀적으로 동작한다. draft 토큰용 KV cache를 키우는 대신 RNN처럼 직전 hidden state를 다음 스텝 입력으로 넘긴다.

$$
z_k = W_{\mathrm{down}}\left[\, e(\tilde{x}_{t+k}) \,\Vert\, W_{\mathrm{up}}\, h_{t+k-1}^{(\mathrm{draft})} \,\right] \qquad (3)
$$

식 (1)과 (3)의 차원을 맞춰 보면 $W_{\text{up}}$의 역할이 드러난다. $W_{\text{down}}$은 $2d_{\text{target}}$ 차원 입력을 받으므로, 이어 붙이는 두 번째 칸은 $d_{\text{target}}$ 차원이어야 한다. 그런데 $h_{t+k-1}^{(\text{draft})} \in \mathbb{R}^{d_{\text{draft}}}$는 그보다 작다. 이를 $W_{\text{up}} h_{t+k-1}^{(\text{draft})} \in \mathbb{R}^{d_{\text{target}}}$로 올리면, 첫 스텝에서 $h_t^{(L)}$이 차지하던 자리를 drafter 상태가 이어받는다. 그래서 두 식이 같은 기호 $W_{\text{down}}$으로 입력을 만들 수 있다. 첫 칸의 임베딩도 두 식 모두 backbone과 공유하는 $e(\cdot)$다. 그림 1에 그려진 MTP 층 하나는 backbone KV cache에 대한 multi-head 교차 어텐션과 확장 비율 8의 dense FFN으로 이루어진다.

부록 A.3.2의 손실 정의와 함께 보면 인덱스가 맞물린다. $k$번째 스텝의 출력 $h_{t+k}^{(\text{draft})}$는 토큰 $x_{t+k+1}$을 예측한다. 그렇게 뽑힌 $\tilde{x}_{t+k+1}$이 식 (3)을 거쳐 $z_{k+1}$의 첫 칸으로 들어간다. 따라서 drafter의 첫 예측 대상은 $x_{t+2}$이고, $\gamma$ 스텝을 돌면 $x_{t+2}$부터 $x_{t+\gamma+1}$까지가 draft가 된다. 이는 부록이 학습 범위를 $t+2, \dots, t+\gamma_{\text{train}}+1$로 적은 것과 일치한다.

![G-MTP 모듈 구조: 토큰 임베딩과 backbone hidden state를 이어 붙여 drafter 차원으로 내리고, MTP 층에서 backbone KV cache에 교차 어텐션한다](/assets/img/posts/efficient-and-robust-drafting-with-multi-token-p/figure1.png){: w="700" }
_그림 1. 토큰 임베딩과 backbone hidden state를 이어 붙인 $2d_{\text{target}}$ 입력이 $d_{\text{draft}}$로 내려가 MTP 층을 지나는 식 (1)·(2)의 경로와, 출력 상태를 다음 스텝의 이어 붙이기 입력으로 되돌리는 식 (3)의 재귀 경로(파란 화살표, x MTP_steps)를 보여 준다._

식 (1)~(3)을 실행 순서로 옮기면 다음과 같다.

```python
# 식 (1)~(3)의 drafting 루프. 기호는 위 표를 따른다.
def g_mtp_draft(h_L_t, x_next, kv_backbone, gamma):
    # h_L_t      : [d_target]  backbone 마지막 층 hidden state (final RMSNorm 이후)
    # x_next     : target이 방금 샘플링한 토큰 x_{t+1}
    # kv_backbone: backbone의 마지막으로 prefill된 local·global 층 cache
    z = W_down @ concat(e(x_next), h_L_t)              # [d_draft], 식 (1)
    drafts = []
    for k in range(1, gamma + 1):
        h = transformer_draft(z, kv_backbone, pos=p1)  # [d_draft], 식 (2). 위치는 모든 스텝에서 p1
        x_tilde = select_token(vocab_logits(h))        # x̃_{t+k+1}. 온디바이스 실험은 greedy decoding
        drafts.append(x_tilde)
        if k < gamma:
            z = W_down @ concat(e(x_tilde), W_up @ h)  # [d_draft], 식 (3)
    return drafts  # x̃_{t+2} ... x̃_{t+gamma+1}. target이 한 번의 병렬 forward로 검증한다
```

`vocab_logits`는 E2B·E4B drafter에서는 아래의 clustered projection이고, 나머지 모델에서는 전체 어휘 projection이다. 이 블록은 3스텝 lookahead로 학습되었지만 같은 재귀를 더 길게 반복할 수 있다. 저자들은 head가 더 긴 draft로 일반화된다고 주장한다.

## 고정 위치 p1로 backbone KV snapshot을 읽는 교차 어텐션

Gemma 4 backbone은 local 어텐션과 global 어텐션을 섞어 쓴다. drafter의 4층도 Local-Local-Local-Global 구성으로 이를 따른다. 세 local 층은 모두 backbone에서 마지막으로 prefill된 local 층 cache 하나를 읽고, 하나뿐인 global 층은 마지막으로 prefill된 global 층 cache를 읽는다. E2B·E4B처럼 backbone이 층 간 KV 공유(cross-layer KV sharing)를 쓰면, 이 "마지막으로 prefill된" cache가 backbone의 맨 마지막 층과 일치하지 않는다. 따라서 구현에서는 마지막 층을 기계적으로 고르면 안 된다. backbone의 KV 공유 구조에서 실제로 마지막으로 prefill된 local·global cache를 찾아 넘겨야 한다.

교차 어텐션의 모든 query는 고정된 기본 위치 인코딩 $p_1$을 쓴다. drafter가 읽는 KV는 drafting 동안 변하지 않는 snapshot이다. 지금이 몇 번째 draft 스텝인지는 절대 위치 ID가 아니라 식 (3)으로 주입되는 재귀 상태에 암묵적으로 담긴다. 그러므로 스텝마다 위치를 하나씩 올리는 일반 디코딩 루프를 drafter에 그대로 쓰면 이 설계와 어긋난다.

이 구성에서는 세 local 층이 하나의 local cache를 함께 읽고, 어느 층이든 drafting 스텝이 바뀌어도 같은 정적 K, V를 다시 읽는다. 저자들은 여러 drafting 층이 이렇게 같은 key·value를 공유해도 중복 계산이 아니라고 설명한다. 층을 거칠 때마다 query 벡터가 갱신되므로, 같은 key·value에서 점점 정제된 의미 관계를 뽑는다는 것이다.

저자들이 드는 이점은 두 가지다. 첫째, 가벼운 drafter도 문맥 전체의 깊은 의미 이력을 볼 수 있어 복잡한 과제에서 draft 토큰의 수락률이 오른다. 둘째, drafter가 자기 KV cache를 갖지 않으므로 메모리에 같은 데이터가 중복되지 않는다. 논문은 두 번째 이점이 메모리가 작은 온디바이스 배포에서 특히 중요하다고 강조한다.

![G-MTP drafter가 main model의 마지막 prefill된 local·global 층 KV cache에 교차 어텐션하며 스텝마다 같은 위치 p1을 쓰는 구조](/assets/img/posts/efficient-and-robust-drafting-with-multi-token-p/figure2.png){: w="700" }
_그림 2. 파란 블록(drafter)이 회색 블록(main model)의 활성값으로 시작한다. 스텝이 바뀌어도 같은 KV snapshot과 같은 위치 인코딩 $p_1$으로 교차 어텐션하는 흐름을 보여 준다._

## 262,144개 어휘를 2048개 클러스터로 먼저 거르는 2단계 projection

drafter 계산의 마지막 단계는 hidden state를 어휘 전체의 logit으로 바꾸는 행렬곱이다. Gemma 4의 어휘는 $|V| = 262{,}144$개이므로 이 단계의 비용은 $O(|V| \times d_{\text{draft}})$다. drafter 같은 작은 Transformer에서는 이 비용이 지연 시간의 상당 부분을 차지하고, 순차 drafting 스텝마다 반복되어 추측 디코딩으로 얻은 wall-clock 이득을 깎는다.

clustered vocabulary projection은 이 비용을 줄이려는 장치다. 먼저 오프라인 단계에서 drafter 자신의 un-embedding 행렬($|V| \times d_{\text{draft}}$)을 balanced K-means로 나눈다. 크기 128의 그룹 2048개로 나누므로 $2048 \times 128 = 262{,}144$, 즉 어휘 전체가 빠짐없이 나뉜다. 각 클러스터는 $\mathbb{R}^{d_{\text{draft}}}$의 대표 centroid를 갖는다. 여기서 클러스터 수를 가리키는 원문 기호 $K=2048$은 식 (2)의 $K_{\text{backbone}}$과 다른 기호다.

추론 때는 두 단계로 거른다.

| 단계 | 연산 | 크기 |
|---|---|---|
| 1. 클러스터 logit | 2048개 클러스터 점수 계산 | $d_{\text{draft}} \times 2048$ |
| 2. 토큰 logit | 상위 32개 클러스터에 속한 토큰만 정확히 계산 | $d_{\text{draft}} \times 4096$ (32개 클러스터 × 128토큰) |

스텝당 곱셈-누산은 $d_{\text{draft}} \times 262{,}144$에서 $d_{\text{draft}} \times (2{,}048 + 4{,}096)$으로 줄어든다. 논문은 이를 약 43배 감소로 적고, token hit rate는 97% 이상으로 유지된다고 보고한다. 이 projection을 쓰는 것은 E2B·E4B drafter뿐이다. 12B·26B MoE·31B drafter는 전체 어휘 projection을 쓴다.

```python
# 2단계 clustered vocabulary projection (E2B·E4B drafter, d_draft = 256)
# members: [2048, 128]  클러스터별 토큰 id (오프라인 balanced K-means 결과)
# W_out  : [262_144, d_draft]  drafter 자신의 un-embedding 행렬
def clustered_logits(h, members, W_out, cluster_score, min_logit):
    s = cluster_score(h)                  # [2048], d_draft x 2048 연산 (centroid 기반)
    top = topk_indices(s, 32)             # 상위 32개 클러스터
    idx = members[top].reshape(-1)        # [4096] 후보 토큰 id
    logits = full((262_144,), min_logit)  # 후보 밖 토큰은 상수 최소 logit
    logits[idx] = W_out[idx] @ h          # [4096], 정확한 토큰 logit
    return logits
```

이 projection의 순효과는 Google Pixel 11의 Edge TPU에서 측정되었다. 조건은 4-bit 양자화한 Gemma 4 E2B·E4B, greedy decoding, γ=3, 최대 출력 600토큰이고, 프롬프트는 SPEED-Bench qualitative 세트의 single-turn 프롬프트 456개다. 값은 프롬프트 전체에 대한 중앙값이고, 가속은 중앙값 decoding 처리량의 비율이다. CE / no-CE 열은 decoding 가속과 총 drafting 시간의 비율이다.

| 모델 | no-CE 가속 (baseline 대비) | CE 가속 (baseline 대비) | CE / no-CE 가속 | CE / no-CE drafter 시간 |
|---|---:|---:|---:|---:|
| Gemma 4 E2B | 1.89× | 1.92× | 1.01× | 0.81× |
| Gemma 4 E4B | 1.96× | 1.98× | 1.01× | 0.79× |

CE는 clustered projection, no-CE는 전체 어휘 projection이다. drafter 시간은 0.81×(E2B), 0.79×(E4B)로 줄어, 3.3절이 말한 "약 20% 감소"와 맞는다. 반면 수락률 중앙값은 E2B에서 0.49에서 0.48로, E4B에서 0.52에서 0.50으로 내려갔다. 이 하락이 γ=3에서 절약분 대부분을 상쇄해, end-to-end 순이득은 두 모델 모두 1.01×에 그친다.

토큰 logit의 곱셈-누산은 약 43배 줄었지만 drafter 전체 시간의 감소는 약 20%에 머문다. drafter 시간 가운데 vocabulary projection이 차지하는 비중은 보고되지 않으므로, 이 차이가 어디서 오는지는 표만으로 나눌 수 없다. 순이득 1.01×도 γ=3이라는 조건에서 나온 값이고, CE와 no-CE의 비교는 이 γ에서만 보고되었다.

이 projection은 학습 단계에도 영향을 준다. 부록 A.3.1에 따르면 도메인 fine-tuning과 평가 동안 drafter는 원래 centroid로 만든 clustered projection을 그대로 쓴다. 상위 32개 클러스터의 토큰만 logit을 계산하고, 나머지 토큰에는 상수 최소 logit을 준다. 뒤에 나올 TVD 손실은 이렇게 만든 분포의 262K 어휘 전체에서 계산한다. 논문은 출력 projection을 갱신하지 않으므로 오프라인 클러스터가 fine-tuning 뒤에도 유효하다고 설명한다. 이를 뒤집어 읽으면, 출력 projection까지 학습 대상에 넣는 변형에서는 클러스터를 그대로 써도 되는지 따로 따져야 한다고 해석할 수 있다.

## Gemma 4 다섯 모델의 H100 가속과 모델마다 다른 최적 γ

모든 drafter는 같은 구조이고, drafter 차원과 vocabulary projection만 다르다. 층 구성은 local 3층·global 1층에 FFN 확장 비율 8이다. 처리량 측정 조건은 다음과 같다.

- 하드웨어: NVIDIA H100. E2B·E4B·12B는 1장, 26B·31B는 2장을 썼다.
- 소프트웨어: bfloat16, vLLM 서빙 엔진 v0.26, 배치 크기 1.
- 데이터: SPEED-Bench quality 데이터셋의 프롬프트 880개.

각 모델의 γ는 부록 Table 5의 탐색에서 처리량이 가장 높은 값이다. E2B는 γ=4와 5가 550.1 tokens/s로 같았고, Table 1에는 4가 올라 있다.

표의 BE(block efficiency)는 부록 A.3.3에서 β로 정의된다. forward pass $s$에서 수락된 토큰 수를 $M_s$, target forward pass 총횟수를 $S_{\text{total}}$이라 하면 다음과 같다.

$$
\beta = 1 + \frac{\sum_s M_s}{S_{\mathrm{total}}}
$$

pass 하나당 평균 수락 draft 수에 1을 더한 값이므로, 클수록 검증 한 번에 수락되는 draft가 많다는 뜻이다. drafter가 없으면 $M_s=0$이라 β=1이 되며, Table 2에서 baseline의 Block Eff.가 1.00으로 기록된 것과 맞는다.

| 모델 | drafter 차원 | drafter 파라미터 | 최적 γ | 평균 BE | baseline (tokens/s) | G-MTP (tokens/s) | 가속 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B | 256 | 76M | 4 | 2.71 | 278.8 | 550.1 | 1.97× |
| Gemma 4 E4B | 256 | 77M | 9 | 3.45 | 178.0 | 415.5 | 2.33× |
| Gemma 4 12B | 1024 | 400M | 6 | 3.69 | 93.5 | 249.7 | 2.67× |
| Gemma 4 26B MoE | 1024 | 430M | 4 | 3.27 | 248.9 | 334.0 | 1.34× |
| Gemma 4 31B | 1024 | 500M | 8 | 4.26 | 73.2 | 230.1 | 3.14× |

가속이 가장 큰 쪽은 큰 dense 모델이다. 31B는 73.2에서 230.1 tokens/s로 3.14×, 12B는 93.5에서 249.7 tokens/s로 2.67× 빨라졌다. 저자들은 verification backbone의 파라미터가 커질수록 검증 pass의 상대적 wall-clock 비용이 drafter 대비 효율적으로 상각된다고 설명한다. E4B는 baseline이 이미 178.0 tokens/s로 빠르지만 415.5 tokens/s까지 올랐다. 저자들은 E2B·E4B가 최신 스마트폰 용량에 들어가는 파라미터 규모라는 점에서 온디바이스 가속의 후보로 본다.

26B MoE는 예외적이다. 평균 BE가 3.27로 E2B(2.71)보다 높은데도, 가속은 1.34×로 E2B(1.97×)보다 낮다. 저자들의 설명은 이렇다. 작은 배치에서는 draft 토큰마다 서로 다른 전문가(expert)가 활성화될 수 있어서 토큰당 검증 비용이 커진다. 그 근거로 드는 것은 높은 BE가 낮은 가속으로 이어졌다는 관찰이다.

배치 크기를 바꾼 Table 6(γ=4, 2×H100)에서는 BE가 3.27~3.28로 거의 그대로였다. 가속은 배치 1에서 1.34×, 배치 2에서 1.41×였고, 배치 3 이상에서는 1.55×~1.71× 사이에서 정체했다. 여기서 가속은 같은 배치 크기의 baseline 대비 값이다. 저자들은 이 결과를 동시 요청 사이에서 전문가 활성화 비용이 상각된 것으로 해석한다.

최적 γ가 모델마다 4에서 9까지 갈리는 배경은 부록 A.1과 Table 5에 있다. γ를 늘리면 draft가 길어지므로 BE는 단조 증가한다. 그러나 길고 확률이 낮은 draft 토큰을 만들고 검증하는 비용이 수락 길이의 이득을 넘어서면 처리량이 떨어진다. 저자들은 최적 γ가 모델이 검증을 병렬화할 수 있는 구조적 용량에 크게 좌우된다고 설명한다. 처리량이 꺾이는 정도는 모델마다 크게 다르다.

- 26B MoE: γ=4의 1.34×가 정점이다. γ=9에서 1.00×로 baseline과 같아지고, γ=12에서는 0.84×로 baseline보다 느려진다.
- E2B: γ=4·5의 1.97×에서 γ=12의 1.66×로 내려간다.
- E4B: γ=4~11에서 2.26×~2.33× 사이에 머물러 거의 평탄하다.
- 31B: γ=5~12에서 3.00×~3.14×를 유지한다.

따라서 γ는 모델마다 다시 측정해야 하는 값이며, 26B MoE에서는 큰 γ가 추측 디코딩의 이득을 없애고 손해로 돌린다. 학습 lookahead가 3인데도 Table 5에서 γ=12까지 BE가 계속 오른다는 점은, 학습 범위 밖의 draft 토큰도 일부 수락된다는 뜻으로 읽을 수 있다.

![γ에 따른 block efficiency와 speculative 처리량의 추세](/assets/img/posts/efficient-and-robust-drafting-with-multi-token-p/figure3.png){: w="800" }
_그림 3. γ를 15까지 늘렸을 때의 BE(왼쪽)와 처리량(오른쪽). BE는 γ가 커질수록 높아지다가 완만해지지만, 처리량은 26B MoE처럼 이른 γ에서 꺾이는 모델이 있다._

## Gemma 4 31B에서 DFlash·EAGLE-3와 같은 서빙 조건으로 비교한 결과

비교 대상은 같은 31B target에 붙인 DFlash와 EAGLE-3 drafter다. 조건은 vLLM 서빙 엔진, bfloat16, 2×H100, FlashAttention 4 커널, 배치 크기 1, SPEED-Bench quality 데이터셋으로 모두 같다. 논문은 31B를 고른 이유로, 이 크기에는 EAGLE-3·DFlash drafter가 공개되어 있지만(RedHatAI/gemma-4-31B-it-speculator.eagle3, z-lab/gemma-4-31B-it-DFlash) 작은 엣지용 변형에는 표준 구현이 없다는 점을 든다.

| 방식 | γ | Block Eff. | Output TPS | 가속 |
|---|---:|---:|---:|---:|
| Baseline | N/A | 1.00 | 73.2 | 1.00× |
| DFlash | 2 | 2.21 | 142.2 | 1.94× |
| DFlash | 4 | 2.76 | 173.6 | 2.37× |
| DFlash | 8 | 3.15 | 190.5 | 2.60× |
| EAGLE-3 | 2 | 2.08 | 136.4 | 1.86× |
| EAGLE-3 | 4 | 2.52 | 153.8 | 2.10× |
| EAGLE-3 | 8 | 2.80 | 151.5 | 2.07× |
| G-MTP | 2 | 2.45 | 166.5 | 2.27× |
| G-MTP | 4 | 3.35 | 208.8 | 2.85× |
| G-MTP | 8 | 4.26 | 230.1 | 3.14× |

세 γ 모두에서 G-MTP의 Block Eff.와 Output TPS가 가장 높다. γ=8에서 Block Eff.는 G-MTP 4.26, DFlash 3.15, EAGLE-3 2.80이고, 가속은 각각 3.14×, 2.60×, 2.07×다. 저자들은 DFlash가 병렬 설계 덕분에 draft를 더 빨리 만들지만, Block Eff.가 낮아서 전체 가속에서 밀린다고 설명한다. drafting 시간 자체는 표에 따로 나오지 않는다.

EAGLE-3는 γ를 4에서 8로 늘렸을 때 Block Eff.가 2.52에서 2.80으로 올랐는데도, Output TPS는 153.8에서 151.5로 내려갔다. A.1이 설명한 구간, 즉 draft 비용이 수락 이득을 넘어서는 구간에 이미 들어선 것으로 해석할 수 있다.

이 비교는 공개된 drafter 체크포인트를 같은 서빙 조건에서 돌린 결과다. 각 drafter의 학습 데이터나 학습 예산까지 맞췄는지는 논문이 밝히지 않는다.

## Galaxy S26 Ultra GPU에서 과제 유형별로 갈린 E2B·E4B 가속

서버 밖의 두 번째 측정 환경은 Samsung Galaxy S26 Ultra의 GPU다. 조건은 다음과 같다.

- 런타임과 모델: LiteRT-LM 런타임에서 E2B·E4B의 양자화된 LiteRT-LM 배포본을 돌렸다.
- 디코딩 설정: greedy decoding, 학습 lookahead와 같은 γ=3, 전체 어휘 projection(clustered projection 비활성).
- 프롬프트: 입력 토큰 중앙값이 29개인 짧은 프롬프트 76개. 자유 생성 8개, 어조 재작성 30개, 요약 10개, 코드 생성 28개로 구성된다.
- 생성 길이: 512토큰으로 제한했다.

모든 프롬프트를 G-MTP를 켠 상태와 끈 상태로 각각 돌렸다. 수락률과 처리량은 76개 프롬프트의 중앙값이며, 수락률은 런타임이 보고한 draft 수락률이다. 가속은 G-MTP 유무에 따른 중앙값 처리량의 비율로, 전체 프롬프트와 과제 유형별로 따로 계산했다.

| 모델 | 수락률 | baseline (tokens/s) | G-MTP (tokens/s) | 전체 가속 | Free-form | Rewrite | Summarize | Code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B | 0.54 | 50.5 | 85.4 | 1.69× | 1.36× | 1.73× | 1.78× | 1.67× |
| Gemma 4 E4B | 0.59 | 21.6 | 47.1 | 2.18× | 1.71× | 2.22× | 2.07× | 2.25× |

E2B는 50.5에서 85.4 tokens/s로 1.69×, E4B는 21.6에서 47.1 tokens/s로 2.18× 빨라졌다. 프롬프트 집합은 다르지만, 저자들은 이 값이 같은 γ=3의 H100 결과(E2B 1.91×, E4B 2.15×, Table 5)와 같은 범위에 있고 H100에서처럼 E2B의 가속이 E4B보다 작다고 정리한다.

과제별로는 두 모델 모두 자유 생성의 가속이 가장 낮다(E2B 1.36×, E4B 1.71×). 논문은 자유 생성의 수락률도 가장 낮았다고 적지만, 과제별 수락률 값은 Table 7에 실려 있지 않다.

## backbone만 fine-tuning하면 무너지는 β와 TVD 증류에 의한 복구

backbone을 다운스트림 과제에 맞춰 fine-tuning하면, drafter가 흉내 내야 할 target 분포 자체가 바뀐다. 5장은 이 상황을 Gemma 4 E4B target과 공개된 G-MTP drafter로 실험한다. 데이터셋은 두 가지다.

- orkg/SciQA: 자연어 질문을 Open Research Knowledge Graph 위의 복잡한 SPARQL 질의로 바꾸는 의미 파싱 데이터셋.
- GSM8K: 초등 수학 추론 벤치마크.

비교하는 regime은 네 가지다.

1. No SFT reference: 사전학습된 target과 drafter를 그대로 쓴다.
2. Target Fine-Tuned Only (SFT): target만 다운스트림 데이터의 표준 자기회귀 cross-entropy로 fine-tuning하고, drafter는 고정한다.
3. Joint Fine-Tuning (SFT + MTP): target과 drafter를 base 체크포인트에서 동시에 학습한다. 목적함수는 SFT와 drafter 증류를 합친 복합 목적이다.
4. Two-Stage Distillation: regime 2에서 얻은 target을 고정하고, drafter만 확률 증류로 갱신된 target에 맞춘다.

전체 학습 목적은 식 (4)다.

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{backbone\_LM}} + \lambda_{\mathrm{MTP}} \sum_{k=1}^{\gamma_{\mathrm{train}}} \mathcal{L}_{\mathrm{head\_}k} \qquad (4)
$$

$\mathcal{L}_{\text{backbone\_LM}}$은 target의 표준 next-token cross-entropy이고, $\lambda_{\text{MTP}}=0.4$, $\gamma_{\text{train}}=3$이다. 합의 각 $k$는 하나뿐인 공유 drafter의 $k$번째 재귀 스텝에 해당한다. 즉 식 (1)~(3)의 루프를 세 번 돌린 출력 각각에 손실이 붙는다. 각 스텝의 손실은 두 항을 섞는다.

$$
\mathcal{L}_{\mathrm{head\_}k} = (1-w_{\mathrm{distill}})\,\mathcal{L}_{\mathrm{NTP\_}k} + w_{\mathrm{distill}}\,\mathcal{L}_{\mathrm{TVD\_}k} \qquad (5)
$$

$$
\mathcal{L}_{\mathrm{NTP\_}k} = -\log P_{\mathrm{drafter\_}k}\left(x_{t+k+1} \mid h_t^{(L)}, x_{\le t}, x_{t+1:t+k}\right)
$$

$$
\mathcal{L}_{\mathrm{TVD\_}k} = \frac{1}{2} \sum_{v \in \mathcal{V}} \left| P_{\mathrm{drafter\_}k}\left(v \mid h_t^{(L)}, x_{\le t}, x_{t+1:t+k}\right) - P_{\mathrm{target}}\left(v \mid x_{<t+k+1}\right) \right| \qquad (6)
$$

$\mathcal{L}_{\text{NTP}\_k}$는 정답 토큰 $x_{t+k+1}$에 대한 cross-entropy다. 식 (6)의 $\mathcal{L}_{\text{TVD}\_k}$는 drafter의 $k$스텝 분포와 갱신된 target 분포 사이의 total variation distance(TVD)로, 두 분포의 확률 차 절댓값을 어휘 $\mathcal{V}$ 전체에서 더해 절반으로 나눈 값이다.

두 분포는 같은 위치의 토큰 $x_{t+k+1}$을 예측하지만 조건이 다르다. target은 위치 $t+k$까지의 문맥으로 예측한다. drafter는 시점 $t$의 hidden state $h_t^{(L)}$, 문맥 $x_{\le t}$, 그 뒤 $k$개 토큰을 조건으로 예측한다. drafter 쪽에는 $t$ 이후 위치의 backbone hidden state가 들어가지 않는다는 점이 차이다.

보고된 모든 실험에서 $w_{\text{distill}}=1.0$이다. 이를 식 (5)에 대입하면 $\mathcal{L}_{\text{NTP}\_k}$의 계수가 0이 되어 $\mathcal{L}_{\text{head}\_k}=\mathcal{L}_{\text{TVD}\_k}$가 된다. 식 (4)는 다음과 같이 정리된다.

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{backbone\_LM}} + 0.4 \sum_{k=1}^{3} \mathcal{L}_{\mathrm{TVD\_}k}
$$

정리하면 drafter 쪽에서 정답 토큰은 예측 대상이 아니라 조건으로만 쓰인다. 학습 중 drafter는 teacher forcing을 받아 되먹임 입력 $x_{t+1:t+k}$로 정답 토큰을 쓴다. 추론에서는 식 (3)처럼 자기 예측 $\tilde{x}_{t+k}$를 쓴다.

Joint Fine-Tuning에는 stop-gradient가 들어간다. drafter 손실이 target 표현을 휘게 하지 않도록, 논문은 backbone의 $h_t^{(L)}$과 공유 KV cache로 이어지는 연결에 stop-gradient를 건다. 식 (1)·(2)에서 drafter는 $h_t^{(L)}$와 $K_{\text{backbone}}, V_{\text{backbone}}$을 입력으로 받는다. 이 차단이 없으면 $\mathcal{L}_{\text{TVD}\_k}$의 gradient가 이 경로를 따라 target LoRA까지 흘러간다. TVD의 $P_{\text{target}}$ 쪽에도 gradient를 막는지는 논문에 적혀 있지 않으므로, 재구현할 때는 공개된 학습 파이프라인을 확인할 필요가 있다.

모든 갱신은 LoRA(Low-Rank Adaptation)로 한다. 설정은 rank $r=8$, $\alpha=16$, dropout 0.05, bias 없음이다.

| 대상 | LoRA를 넣는 모듈 | 학습 파라미터 |
|---|---|---|
| target backbone | q_proj, k_proj, v_proj, o_proj | 5,914,624 (target의 약 0.07%) |
| drafter | q_proj, o_proj, gate_proj, up_proj, down_proj, pre_projection($W_{\text{down}}$), post_projection($W_{\text{up}}$) | 385,024 (drafter head의 약 0.5%) |

Joint Fine-Tuning의 학습 파라미터는 합쳐서 6,299,648개다. drafter 쪽 목록에 k_proj·v_proj가 없다는 점은 drafter가 backbone의 K, V를 직접 읽는 구조와 양립한다. 학습 설정은 다음과 같다.

- 3 epoch, AdamW($\beta_1=0.9$, $\beta_2=0.999$, weight decay 0.01).
- 최대 학습률: SciQA $2\times10^{-4}$, GSM8K $1\times10^{-4}$.
- bfloat16 mixed precision, effective batch 16.
- linear warmup 후 cosine decay, gradient clipping $\lVert g \rVert_2 = 0.3$.

평가는 γ=7로 진행하며, 테스트 샘플 500개의 모든 검증 스텝을 기록한다. NTP Accuracy는 teacher forcing 상태에서 target의 top-1 예측이 정답과 일치하는 빈도다. 따라서 drafter가 아니라 target의 품질 지표다. forward pass $s$에서 제안된 토큰 수를 $P_s$라 하면 수락률은 다음과 같다.

$$
\alpha = \frac{\sum_s M_s}{\sum_s P_s}
$$

Target Steps는 테스트셋 전체를 디코딩하는 데 든 target forward pass 횟수 $S_{\text{total}}$이며, 낮을수록 빠르다. β는 앞 절에서 정의한 block efficiency다.

| 데이터셋 | regime | NTP Accuracy | Acceptance Rate | β | Target Steps |
|---|---|---:|---:|---:|---:|
| SciQA | 1. No SFT reference | 68.40% | 22.36% | 2.51 | 12,334 |
| SciQA | 2. Target Fine-Tuned Only (SFT) | 99.23% | 8.96% | 1.60 | 19,423 |
| SciQA | 3. Joint Fine-Tuning (SFT + MTP) | 99.37% | 28.64% | 2.96 | 10,595 |
| SciQA | 4. Two-Stage Distillation | 99.23% | 26.48% | 2.80 | 11,155 |
| GSM8K | 1. No SFT reference | 74.83% | 40.17% | 3.73 | 8,414 |
| GSM8K | 2. Target Fine-Tuned Only (SFT) | 88.01% | 28.67% | 2.95 | 10,435 |
| GSM8K | 3. Joint Fine-Tuning (SFT + MTP) | 88.00% | 40.66% | 3.77 | 8,143 |
| GSM8K | 4. Two-Stage Distillation | 88.01% | 37.90% | 3.58 | 8,591 |

target만 fine-tuning하면(row 2) target 자체는 좋아진다. NTP Accuracy가 SciQA에서 68.40%에서 99.23%로 30.83%p, GSM8K에서 74.83%에서 88.01%로 13.18%p 올랐다. 그러나 고정된 drafter는 바뀐 target 분포를 따라가지 못한다. β는 SciQA에서 2.51에서 1.60으로 36.3%, GSM8K에서 3.73에서 2.95로 20.9% 떨어졌다. SciQA에서는 수락률이 22.36%에서 8.96%로 내려가고 Target Steps가 12,334에서 19,423으로 늘었다. 더 정확해진 target이 오히려 더 많은 forward pass를 쓰게 된 셈이다.

drafter도 함께 맞추면 β가 돌아온다. Joint Fine-Tuning(row 3)의 β는 SciQA 2.96, GSM8K 3.77로 reference(2.51, 3.73)와 같거나 높다. target의 NTP Accuracy도 99.37%, 88.00%로, target만 fine-tuning한 row 2(99.23%, 88.01%)와 거의 같다. Two-Stage Distillation(row 4)의 β는 SciQA 2.80, GSM8K 3.58이다.

Table 4 캡션은 row 4가 reference β의 약 96%를 회복한다고 적는다. 이 비율은 GSM8K(reference 3.73, row 4 3.58)와 맞고, SciQA에서는 row 4의 2.80이 reference 2.51보다 오히려 높다. 초록의 "backbone만 tuning할 때보다 최대 1.83배 적은 target forward pass"는 SciQA에서 row 2(19,423)와 row 3(10,595)의 Target Steps 비율과 맞는다.

Table 4의 모든 행은 γ=7로 평가했으므로, $\gamma_{\text{train}}=3$으로 학습한 drafter가 학습 범위 밖의 draft까지 재귀로 이어 가는 조건에서 나온 값이다. 저자들은 drafter가 이 조건에서도 높은 수락률에 이른다는 점을 재귀 외삽이 작동한다는 근거로 든다.

두 drafter 적응 방식의 차이가 작다는 점을 들어, 저자들은 둘 다 target 분포가 이동해도 drafting 효율을 유지하는 데 효과적이라고 결론짓는다. 두 방식은 학습 절차가 다르다. regime 3은 target과 drafter를 base 체크포인트에서 함께 학습하고, regime 4는 이미 fine-tuning된 target을 고정한 채 drafter만 다시 학습한다. 논문은 두 방식의 학습 시간을 보고하지 않으므로, β 차이를 학습 비용과 함께 놓고 비교할 수는 없다.

## H100 중심의 비교와 범위 밖에 둔 drafter 사전학습 레시피

저자들이 밝힌 한계는 측정 환경과 학습 레시피에 걸쳐 있다. KV cache 공유와 clustered projection은 온디바이스 제약을 겨냥한 설계다. 그런데도 모델 계열 전체를 아우르는 비교는 기준을 맞추기 위해 서버 GPU(H100)에서 했다. 온디바이스 측정은 E2B·E4B를 두 기기에서만 다룬다. 스마트폰 GPU에서는 clustered projection 없이 쟀고, 모바일 NPU에서는 있을 때와 없을 때를 모두 쟀다. 저자들은 기기·백엔드·배치 크기를 넓히고 구성 요소별 메모리·배터리 이득까지 정량화하는 온디바이스 연구를 다음 과제로 둔다.

공개한 G-MTP drafter의 사전학습 레시피는 논문의 범위 밖이다. 대신 5장의 도메인 적응 실험은 공개 체크포인트([Gemma MTP 문서](https://ai.google.dev/gemma/docs/mtp/mtp))에서 출발하므로, 사전학습 레시피 없이도 공개 파이프라인으로 재현할 수 있다고 저자들은 밝힌다.

표의 구성에서 따라 나오는 범위도 있다. Table 1~7의 열에는 drafter prefill 시간이나 메모리 사용량이 없다. target 활성값 주입이나 KV cache 공유를 뺀 변형과의 비교도 없다. 따라서 이 두 구성 요소가 prefill을 없애고 수락률을 올린다는 주장은, 이 논문 안에서는 구조에 근거한 설명으로 남는다. clustered projection(Table 3)을 제외하면 구성 요소별 기여가 수치로 분리되지 않는다.

측정 조건의 범위도 제한적이다. 서버 결과는 26B MoE의 배치 실험(Table 6)을 빼면 배치 크기 1이다. 도메인 적응은 E4B 하나와 데이터셋 두 개, 테스트 샘플 500개에서 확인되었다.

일반화 범위도 따져 볼 만하다. 논문은 G-MTP를 "any modern LLM"에 통합할 수 있다고 소개하지만, 실험은 Gemma 4 계열뿐이다. drafter의 Local-Local-Local-Global 구성과 마지막 prefill cache 선택은 backbone의 local·global 교차 구조와 층 간 KV 공유에 맞춰져 있다. 그러므로 구조가 다른 backbone에서는 이 대응 관계를 다시 설계해야 할 것으로 해석할 수 있다.
