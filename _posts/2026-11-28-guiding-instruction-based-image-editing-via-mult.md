---
title: "GUIDING INSTRUCTION-BASED IMAGE EDITING VIA MULTIMODAL LARGE LANGUAGE MODELS"
seo_title: "MGIE 논문 리뷰: 멀티모달 LLM으로 이미지 편집 지시 구체화하기"
date: 2026-11-28 16:26:15 +0900
permalink: /posts/guiding-instruction-based-image-editing-via-mult/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-editing, multimodal-llm, latent-diffusion]
description: "MGIE는 입력 이미지와 사용자 명령을 함께 읽어 편집 후 장면을 구체적으로 묘사한다. 지시문 뒤에 생성한 시각 토큰의 표현을 편집 헤드로 변환해 잠재 확산 모델을 조건화한다."
related: [instructpix2pix]
paper:
  authors: "Tsu-Jui Fu, Wenze Hu, Xianzhi Du, William Yang Wang, Yinfei Yang, Zhe Gan"
  venue: "ICLR 2024"
  presentation: "Spotlight"
  institutions: ["UC Santa Barbara", "Apple"]
  url: "https://mllm-ie.github.io"
  arxiv: "https://arxiv.org/abs/2309.17102v2"
---

## 짧은 편집 명령을 목표 장면의 설명으로 바꾸기

피자 사진에 “더 건강하게 만들어 줘”라는 지시가 들어오면 어떤 재료를 바꿀지부터 정해야 한다. MGIE(MLLM-Guided Image Editing)는 이미지와 명령을 함께 읽어 채소 토핑처럼 결과에 드러날 변화를 구체화한다. 확산 모델은 이 설명을 생성할 때 형성된 내부 표현을 조건으로 받아 입력 이미지를 편집한다.

캡션 기반 확산 편집은 입력과 목표를 묘사한 문장 사이의 변화를 이용한다. 마스크 기반 편집은 손댈 영역을 지정하고 그 안을 다시 채운다. [InstructPix2Pix](/posts/instructpix2pix/)는 입력 이미지·편집 명령·목표 이미지의 삼중항으로 학습해 자연어 명령만으로 편집을 요청할 수 있게 했다. 저자들은 정적인 이미지 설명으로 사전학습된 CLIP 텍스트 인코더만으로는 짧은 명령에서 편집 대상과 바뀐 상태를 구체적으로 파악하기 어렵다고 봤다.

MGIE에서 멀티모달 대규모 언어 모델(multimodal large language model, MLLM)은 입력 이미지 $V$와 사용자 명령 $X$를 받아 결과의 모습을 서술하는 구체화된 지시문(expressive instruction) $E$를 생성한다. 목표 이미지 $O$는 확산 편집을 감독하는 정답이다. 식 (1)에서 시각 인코더는 이미지 특징 $f=\operatorname{Enc}_{\mathrm{vis}}(V)$를 추출하고, 어댑터 $W$는 이 특징을 언어 모델이 사용할 수 있는 표현 $W(f)$로 투영한다. MLLM은 이 시각 조건과 앞선 토큰을 바탕으로 다음 토큰을 예측한다.

학습용 지시문은 원래 MLLM에 이미지와 명령을 주고 “이 지시를 적용하면 이미지가 어떤 모습일까?”라고 물어 만든다. 사전학습된 Flan-T5-XXL 요약기가 응답을 압축한다. 식 (2)에서 $\mathrm{MLLM}^{*}$는 긴 설명을 만드는 원래 모델이고, $E$는 요약 결과의 토큰열 $(w_1,\ldots,w_l)$이다.

$$
\begin{aligned}
E &= \operatorname{Summ}\!\left(\mathrm{MLLM}^{*}([\mathrm{prompt},X]\mid W(f))\right),\\
w'_t &= \mathrm{MLLM}(\{w_1,\ldots,w_{t-1}\}\mid W(f)),\\
\mathcal L_{\mathrm{ins}} &= \sum_{t=1}^{l}\operatorname{CELoss}(w'_t,w_t).
\end{aligned}
$$

알고리즘 1에서 학습할 MLLM의 입력은 $V$와 $X$다. 식 (2)의 교사 강제(teacher forcing)는 정답 접두열 $w_1,\ldots,w_{t-1}$을 주고 다음 토큰 예측 $w'_t$와 정답 $w_t$ 사이의 교차 엔트로피를 계산한다. 이렇게 학습한 MGIE는 추론에서 $E$를 직접 생성한다. 논문에 보고된 길이는 요약 지시문이 22.7토큰, 긴 설명이 64.5토큰이다.

그림 10에서 처음부터 짧게 답하라고 요청한 방식은 21.1토큰의 응답을 만들었다. 요약 지시문은 이 방식보다 입력 이미지와 목표 이미지 양쪽에서 CLIP-S가 높았다. 상어 추가 사례에서 짧게 답하는 방식은 위험한 요소를 추가한다고 설명했고, 요약 지시문은 호수에서 헤엄치는 상어를 묘사했다. 그림 11에서는 편집 후 장면을 묻는 “What”이 편집 방법을 묻는 “How”보다 두 이미지 모두에서 더 높은 CLIP-S를 얻었다.

## 시각 토큰의 은닉 상태를 UNet의 조건으로 바꾸기

MGIE는 $E$ 뒤에 시각 토큰 `[IMG]`를 붙인다. 기본 설정은 $N=8$이며, MLLM은 언어 모델링 헤드(LM head)로 이 토큰도 생성하도록 학습한다. $e_{\text{[IMG]}}$는 학습 가능한 토큰 임베딩이고, $h_{\text{[IMG]}}$는 LM 헤드 직전 마지막 층의 은닉 상태다. 은닉 상태에는 해당 입력 이미지와 지시문의 문맥이 반영된다.

편집 헤드 $T$는 두 표현을 위치별로 더한 시퀀스를 받아 편집 조건 $U=(u_1,\ldots,u_L)$로 변환한다. 식 (3)에서 조건열의 위치 인덱스를 $j$로 쓰면 $u_j$의 관계는 다음과 같다.

$$
u_j=T\!\left(\{u_1,\ldots,u_{j-1}\}\mid\{e_{\text{[IMG]}}+h_{\text{[IMG]}}\}\right).
$$

부록 B의 편집 헤드는 학습 가능한 쿼리 임베딩 $q_1,\ldots,q_L$을 쓰는 4층 트랜스포머다. 조건열 길이 $L=77$과 벡터 차원 768은 Stable Diffusion의 설정을 따른다. 이 두 값으로부터 이미지 한 장의 편집 조건 크기가 $77\times768$임을 알 수 있다. 부록의 토큰 수 비교에서는 토큰 수를 줄이면 편집 성능이 저하됐고, 4개를 넘긴 설정들 사이에서는 성능이 비슷했다.

![시각 토큰의 표현이 편집 헤드를 거쳐 확산 모델로 전달되는 MGIE 구조](/assets/img/posts/guiding-instruction-based-image-editing-via-mult/figure2.jpg){: w="800" }
_그림 2. 왼쪽의 원래 MLLM과 요약기는 학습용 지시문을 만들고, 오른쪽의 편집 헤드는 시각 토큰의 표현을 확산 모델의 조건으로 변환한다._

잠재 확산 모델(latent diffusion model) $F$는 변분 오토인코더(variational autoencoder, VAE)로 목표 이미지와 입력 이미지를 각각 $o=\operatorname{Enc}_{\mathrm{VAE}}(O)$와 $v=\operatorname{Enc}_{\mathrm{VAE}}(V)$로 인코딩한다. 학습에서는 목표 잠재 $o$에 확산 시점 $t$에 해당하는 노이즈를 더해 $z_t$를 만들고, UNet에 $z_t$와 입력 이미지 잠재 $v$를 이어 붙여 전달한다.

편집 조건 $U$는 교차 어텐션(cross-attention)의 키와 값에 들어간다. 식 (4)에서 $\varphi_i(z_t)$는 $i$번째 층에서 쓰는 잠재 특징을 펼친 표현이고, $W_Q^{(i)}$, $W_K^{(i)}$, $W_V^{(i)}$는 해당 층의 학습 가능한 투영 행렬이다. 값에는 입력 이미지 $V$와 구별되는 기호 $V_{\mathrm{attn}}$을 쓴다.

$$
Q=W_Q^{(i)}\cdot\varphi_i(z_t),\qquad
K=W_K^{(i)}\cdot U,\qquad
V_{\mathrm{attn}}=W_V^{(i)}\cdot U.
$$

$QK^\top$의 내적은 잠재 특징의 각 위치와 편집 조건의 각 위치 사이의 점수를 계산한다. 쿼리와 키가 공유하는 특징 차원의 제곱근으로 점수를 나눈 뒤 편집 조건의 위치에 대해 소프트맥스를 적용한다. 이 가중치로 $V_{\mathrm{attn}}$을 합쳐 잠재 특징의 각 위치에 전달할 편집 정보를 얻는다.

## 노이즈 예측 학습과 두 조건의 가이던스

식 (5)의 편집 손실은 목표 잠재에 더한 노이즈 $\epsilon$과 UNet이 $z_t,t,v,U$로부터 예측한 노이즈의 제곱 오차를 평균한다.

$$
\mathcal L_{\mathrm{edit}}=
\mathbb E_{o,v,U,\epsilon\sim\mathcal N(0,1),t}
\!\left[\left\|\epsilon-\epsilon_\theta(z_t,t,v,U)\right\|_2^2\right].
$$

식 (6)의 학습 목표는 $\mathcal L_{\mathrm{all}}=\mathcal L_{\mathrm{ins}}+0.5\,\mathcal L_{\mathrm{edit}}$를 최소화하는 것이다. 지시문 손실은 요약 토큰 예측을 감독하고, 편집 손실의 학습 신호는 편집 헤드와 시각 토큰의 표현을 통해 MLLM으로 전달된다. 저자들은 MLLM과 확산 모델을 각각 LLaVA-7B와 Stable Diffusion v1.5로 초기화했다. MLLM 내부에서는 단어 임베딩과 LM 헤드를 학습하고 주요 본체 가중치는 동결했다. AdamW의 배치 크기는 128이며, MLLM과 확산 모델의 학습률은 각각 $5\times10^{-4}$와 $10^{-4}$다.

분류기 없는 가이던스(classifier-free guidance)를 위해 학습 중에는 이미지 조건, 편집 조건 또는 둘 다를 무작위로 비운다. $\varnothing$는 이때 쓰는 고정된 빈 조건이다. 추론의 각 디노이징 단계에서는 같은 $z_t$에서 구한 세 점수를 결합한다. 식 (5)의 최종 점수와 두 조건을 모두 넣어 얻은 점수를 구별해 쓰면 다음과 같다.

$$
\begin{aligned}
s_0 &= s_\theta(z_t,\varnothing,\varnothing),\\
s_V &= s_\theta(z_t,v,\varnothing),\\
s_{V,U} &= s_\theta(z_t,v,U),\\
s_{\mathrm{guided}} &=s_0+\alpha_V(s_V-s_0)+\alpha_X(s_{V,U}-s_V).
\end{aligned}
$$

$s_V-s_0$는 이미지 조건을 추가했을 때의 변화다. $s_{V,U}-s_V$는 이미지 조건을 유지한 채 편집 조건을 더했을 때의 변화다. 두 가중치를 모두 1로 두면 $s_0$와 $s_V$가 상쇄돼 $s_{\mathrm{guided}}=s_{V,U}$가 된다. 결합 점수로 디노이징한 뒤 최종 잠재 $o'$를 VAE로 디코딩해 편집 이미지 $O'$를 얻는다.

기본 추론 가중치는 $\alpha_V=1.5$, $\alpha_X=7.5$다. MagicBrush로 비교한 그림 3에서는 $\alpha_X$를 7.5로 고정하고 $\alpha_V$를 1.0에서 2.2까지 바꿨다. 이 범위에서 $\alpha_V$가 커질수록 CLIP 시각 특징으로 측정한 입력 이미지 유사도가 높아졌고, CLIP 방향 유사도로 측정한 지시 정렬은 낮아졌다.

## 사진 보정과 객체 편집의 제로샷·미세조정 성능

사전학습에는 GPT-3로 지시를 만들고 Prompt-to-Prompt로 이미지 쌍을 합성한 IPr2Pr의 CLIP 필터링 데이터 100만 건을 썼다. 평가 대상은 Photoshop 스타일 편집을 포함하는 EVR과 GIER, 대비·밝기·채도 같은 전체 사진 보정을 다루는 MA5k, 국소 객체 편집을 포함하는 MagicBrush다. 비교 모델 LGIE는 LLaMA-7B에 사용자 명령을 입력해 구체화된 지시문을 생성한다. 입력 이미지는 LGIE의 지시문 생성 단계에는 들어가지 않으며 확산 편집에는 쓰인다.

표 1의 제로샷 모델은 IPr2Pr로만 학습했다. 표 2에서는 각 평가 데이터셋에 맞춰 추가로 미세조정했다. 별도 표기가 없는 제로샷 평가는 무작위 시드 5개의 평균이다. L1은 목표 이미지와의 픽셀 차이이고 SSIM은 구조적 유사도, LPIPS는 지각적 거리다. DINO와 CVS는 각각 DINO와 CLIP 시각 특징의 유사도이며, CTS는 목표 캡션과 결과 이미지의 특징 유사도다. 저자들은 객체를 바꾸지 않는 MA5k의 사진 보정에서 DINO와 CVS로 차이를 구별하기 어렵다고 보고 L1, SSIM, LPIPS를 사용했다. 아래 수치는 논문 표의 표시 척도를 따른다.

| 데이터셋 | 지표 | 제로샷 InsPix2Pix | 제로샷 LGIE | 제로샷 MGIE | 미세조정 InsPix2Pix | 미세조정 LGIE | 미세조정 MGIE |
|---|---|---:|---:|---:|---:|---:|---:|
| EVR | L1 ↓ | 0.189 | 0.159 | 0.163 | 0.166 | 0.147 | 0.146 |
| EVR | DINO ↑ | 67.82 | 69.71 | 71.49 | 70.79 | 74.71 | 75.65 |
| EVR | CVS ↑ | 81.38 | 82.04 | 81.73 | 82.76 | 85.06 | 85.28 |
| GIER | L1 ↓ | 0.144 | 0.152 | 0.135 | 0.111 | 0.104 | 0.105 |
| GIER | SSIM ↑ | 57.51 | 56.86 | 59.24 | 64.86 | 65.30 | 68.68 |
| GIER | CVS ↑ | 86.63 | 86.99 | 88.59 | 91.49 | 90.61 | 92.42 |
| MA5k | L1 ↓ | 0.176 | 0.144 | 0.133 | 0.122 | 0.094 | 0.082 |
| MA5k | SSIM ↑ | 58.92 | 64.60 | 66.25 | 67.12 | 71.47 | 72.91 |
| MA5k | LPIPS ↓ | 0.359 | 0.327 | 0.298 | 0.267 | 0.246 | 0.235 |
| MagicBrush | L1 ↓ | 0.101 | 0.084 | 0.082 | 0.063 | 0.058 | 0.057 |
| MagicBrush | DINO ↑ | 71.46 | 80.90 | 82.22 | 87.99 | 88.09 | 90.65 |
| MagicBrush | CVS ↑ | 85.22 | 88.87 | 91.14 | 93.83 | 93.57 | 95.28 |
| MagicBrush | CTS ↑ | 29.34 | 30.10 | 30.40 | 30.93 | 31.33 | 31.73 |

MA5k와 MagicBrush에서는 세 모델 중 MGIE가 두 학습 설정 모두에서 표에 제시된 지표를 모두 앞섰다. EVR 제로샷에서는 MGIE의 DINO가 가장 높았고 LGIE가 L1과 CVS에서 앞섰다. 미세조정한 GIER에서는 LGIE의 L1이 가장 낮았다.

부록 표 5는 지시 인코더를 바꾼 InsPix2Pix, 사람 선호로 학습한 HIVE, 외부 분할 모델로 마스크를 만들어 인페인팅하는 InsEdit를 비교한다. 표 6은 언어 모델의 종류와 규모를 바꾼다. 아래는 두 표의 추가 제로샷 설정이다. 앞 표의 LGIE와 MGIE는 각각 7B 설정이다.

| 원문 표 | 설정 | MA5k SSIM ↑ | MA5k LPIPS ↓ | MagicBrush DINO ↑ | MagicBrush CVS ↑ | MagicBrush CTS ↑ |
|---|---|---:|---:|---:|---:|---:|
| 5 | InsPix2Pix + LLaMA 인코더 | 59.08 | 0.334 | 72.38 | 85.99 | 29.29 |
| 5 | InsPix2Pix + LLaVA 인코더 | 60.94 | 0.352 | 74.10 | 87.21 | 29.37 |
| 5 | HIVE | 65.17 | 0.302 | 78.95 | 88.23 | 29.42 |
| 5 | InsEdit | 59.59 | 0.364 | 83.26 | 91.16 | 29.80 |
| 6 | LGIE 13B | 63.50 | 0.308 | 80.18 | 88.77 | 30.31 |
| 6 | MGIE 6.7B | 63.78 | 0.300 | 78.82 | 90.01 | 29.47 |
| 6 | MGIE 13B | 65.91 | 0.279 | 82.15 | 91.52 | 30.75 |

표 5에서 MGIE는 HIVE보다 다섯 지표에서 앞섰다. InsEdit와의 비교에서는 MGIE가 MA5k의 SSIM과 LPIPS, MagicBrush의 CTS에서 앞섰고 InsEdit는 MagicBrush의 DINO와 CVS에서 앞섰다. 표 6에서 MGIE를 LLaVA-7B에서 13B로 바꾸면 MA5k LPIPS와 MagicBrush CVS·CTS가 개선되는 동안 MA5k SSIM과 MagicBrush DINO는 소폭 내려갔다. 6.7B 설정에는 시각 튜닝된 OPT를 사용했으므로 6.7B와 7B의 비교에는 모델 계열 차이도 포함된다.

## InsPix2Pix의 지시문 교체와 MGIE의 종단간 학습

표 3의 FZ 설정은 구체화된 지시문을 동결된 InsPix2Pix에 바로 넣고, FT는 InsPix2Pix를 이 지시문에 맞춰 미세조정한다. E2E는 시각 토큰의 표현을 편집 헤드로 변환하고 언어 모델과 확산 모델을 종단간 학습한다. E2E의 MA5k와 MagicBrush 수치는 앞의 제로샷 LGIE·MGIE 열과 같다.

| 연결 방식 | 지시문 생성 모델 | MA5k L1 ↓ | MA5k SSIM ↑ | MA5k LPIPS ↓ | MagicBrush L1 ↓ | MagicBrush DINO ↑ | MagicBrush CVS ↑ | MagicBrush CTS ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FZ | LGIE | 0.178 | 57.26 | 0.372 | 0.133 | 67.53 | 82.49 | 28.79 |
| FZ | MGIE | 0.163 | 57.54 | 0.366 | 0.128 | 71.65 | 86.00 | 29.43 |
| FT | LGIE | 0.166 | 60.11 | 0.357 | 0.124 | 71.04 | 85.47 | 29.37 |
| FT | MGIE | 0.163 | 61.38 | 0.348 | 0.101 | 74.79 | 87.12 | 29.68 |

동결된 편집기에 LGIE의 지시문을 넣으면 두 데이터셋의 모든 보고 지표가 기본 InsPix2Pix보다 나빠졌다. MGIE의 지시문을 넣은 FZ에서는 MagicBrush의 CVS가 개선됐고 L1은 악화됐다. FZ에서 FT로 바꾸면 MGIE의 MA5k L1은 0.163으로 같고 나머지 지표는 개선됐다. E2E는 두 지시문 생성 모델 모두에서 FT보다 높은 편집 성능을 보였다. 이 단계에서는 학습 범위와 편집 조건의 표현이 함께 달라진다.

편집 손실을 유지한 채 지시문 손실 $\mathcal L_{\mathrm{ins}}$을 제거한 부록 실험에서 MGIE의 MA5k SSIM은 58.18, MagicBrush CVS는 85.19로 내려갔다. LGIE도 두 데이터셋에서 성능이 떨어졌다. 이 설정에서는 요약 지시문 대신 긴 설명을 편집 학습에 사용했다.

## 지시문의 이미지 정렬과 편집 결과의 사람 평가

그림 4의 CLIP-S는 원래 명령과 각 모델이 생성한 지시문을 입력 이미지 및 정답 편집 이미지에 각각 대조한다. 입력 이미지와의 점수는 설명이 원래 장면과 얼마나 관련되는지, 목표 이미지와의 점수는 편집된 장면을 얼마나 잘 묘사하는지를 살피는 지표다. 입력·목표 이미지 순서로 원래 명령은 22.1과 22.6, LGIE의 지시문은 20.7과 21.4, MGIE의 지시문은 25.9와 26.5를 기록했다.

사람 평가에서는 데이터셋마다 25개씩 총 100개를 뽑아 예시당 평가자 3명을 배정했다. 그림 5에서 MGIE의 지시문이 LGIE보다 실용적이라는 응답은 53.7%, 부정확하거나 관련 없는 묘사가 더 적다는 응답은 57.0%였다. 그림 6은 지시 준수, 정답 이미지와의 관련성, 전반적 품질을 1~3의 순위 점수로 비교했다. MGIE는 세 항목 모두에서 가장 높은 점수를 받았다.

크리스마스트리 제거 예시에서는 LGIE의 결과에 트리가 남았고 MGIE의 결과에서는 배경의 트리가 사라졌다. 딸기 글레이즈 예시에서는 MGIE가 변화를 도넛에 집중시켰고, InsPix2Pix와 LGIE의 결과에서는 도넛 주변에도 붉은 기가 번졌다.

![번개 추가, 트리 제거, 사진 보정 및 딸기 글레이즈 편집의 모델별 결과](/assets/img/posts/guiding-instruction-based-image-editing-via-mult/figure7.jpg){: w="700" }
_그림 7. 왼쪽부터 입력 이미지, InsPix2Pix·LGIE·MGIE의 편집 결과, 정답 이미지._

부록의 캡션 기반 비교에서는 Text2LIVE가 MagicBrush의 L1과 DINO에서 앞섰고, MGIE는 목표 캡션과의 CTS에서 앞섰다. 이미지 분포를 비교하는 프레셰 인셉션 거리(Fréchet Inception Distance, FID)에서는 제로샷과 미세조정 모두 모델 간 차이가 작고 순위가 데이터셋에 따라 달랐다. 저자들은 편집 결과가 대체로 원본과 닮아 있어 이 실험의 FID로는 편집 품질을 구별하기 어렵다고 해석했다.

## 요약 지시문을 쓰는 MGIE의 A100 추론·학습 시간

표 4는 NVIDIA A100 한 장에서 측정한 배치 단위 추론 시간이다. 저자들은 40GB GPU 한 장에서 전체 편집 과정을 실행할 수 있었다고 보고했다.

| 배치 크기 | InsPix2Pix 시간(초) | MGIE 시간(초) |
|---:|---:|---:|
| 1 | 6.8 | 9.2 |
| 4 | 16.5 | 20.6 |
| 8 | 31.5 | 36.9 |

MGIE는 배치 1에서 InsPix2Pix보다 2.4초 더 걸렸다. 앞서 본 지시문 손실 제거 실험에서 긴 설명을 쓰는 MGIE의 추론 시간은 29.4초였다. 부록의 캡션 기반 비교에서 Text2LIVE와 Null-Inv는 각각 CLIP 정렬 최적화와 DDIM 역변환을 사용했고, 저자들은 두 방식 모두 편집 한 건에 200초 넘게 걸렸다고 보고했다.

저자들의 A100 8장 환경에서 두 모델은 에폭당 약 1.6시간이 걸렸다. MGIE는 26에폭에 수렴했고, 비교에 사용한 InsPix2Pix의 공개 체크포인트는 20에폭 학습된 모델이었다.

## 복합 명령과 개수 제한에서 남는 편집 실패

저자들은 IPr2Pr에서 관측하지 못한 제거·사진 보정 연산의 사례로 빨간 셔츠를 입은 사람을 제거하거나 노란 색조를 완화한 결과를 제시했다. 새 객체 추가 사례에서는 소녀의 머리 위에 모자를 놓았다. 전역 채색에서는 InsPix2Pix와 MGIE 모두 저자들이 만족할 만한 결과를 내기 어려웠고, 저자들은 이 작업에 미세조정이 필요하다고 봤다. 질감과 감정을 옮기는 편집에서도 각 목표에 맞는 시각적 해석을 후속 과제로 남겼다.

한 단계에서 여러 변화를 요구한 명령에서는 왼쪽 표지판을 제거한 뒤 이어지는 편집을 놓쳤다. 감자만 교체하거나 컵케이크 한 개에만 무언가를 추가하는 사례에서도 명령이 지정한 대상과 개수를 이미지에 정확히 대응시키기 어려웠다.

저자들은 MGIE가 LLaVA와 Stable Diffusion에서 편향을 물려받을 수 있다고 지적한다. 짧은 지시문과 종단간 학습은 언어 모델의 무관한 묘사가 결과 이미지에 반영될 가능성을 줄이기 위한 설계로 제시했다. 유해 출력을 거르는 방안으로는 후처리에 안전 검사기를 추가하는 방법을 제안했다.
