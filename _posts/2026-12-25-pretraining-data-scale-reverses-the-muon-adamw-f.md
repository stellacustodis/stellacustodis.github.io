---
title: "Pretraining Data Scale Reverses the Muon–AdamW Fine-Tuning Gap"
seo_title: "Muon과 AdamW 비교 논문 리뷰: 미세조정에서 뒤집힌 우위"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/pretraining-data-scale-reverses-the-muon-adamw-f/
categories:
  - AI
  - Paper Review
tags: [paper-review, muon, adamw, fine-tuning, catastrophic-forgetting]
description: "Muon과 AdamW로 사전학습한 30M–600M 언어 모델을 미세조정해 비교하면, 토큰–파라미터 비가 충분히 커질 때 학습–망각 트레이드오프에서 AdamW가 Muon을 앞서고 그 교차점은 모델이 클수록 작아진다. 저자들은 이 역전을 마진–퍼짐 비(MSR)와 선형 연상 메모리의 한 스텝 정리로 설명한다."
related: [scaling-laws-for-neural-language-models]
paper:
  authors: "Catherine Li, Jingchu Gai, Andrej Risteski, Jacob Mitchell Springer, Aditi Raghunathan"
  venue: "arXiv 2026"
  institutions: ["Carnegie Mellon University"]
  arxiv: "https://arxiv.org/abs/2611.03633"
---

Muon은 은닉층 가중치 행렬의 갱신 방향을 직교화하는 옵티마이저다. 같은 계산량에서 AdamW보다 낮은 사전학습 손실에 도달한다는 보고가 이어지고 있다. 이 논문은 그 우위가 미세조정(fine-tuning) 뒤에도 유지되는지 묻는다. 비교 기준은 "얼마나 배우고 얼마나 잊는가"의 트레이드오프다.

저자들은 30M–600M OLMo 계열 모델을 DCLM 150M~154B 토큰으로 사전학습하고 네 데이터셋에서 미세조정했다. 결과는 다음과 같다.

- 토큰–파라미터 비가 충분히 커지면 AdamW 쪽이 우세해진다.
- 그 교차점은 모델이 클수록 작은 비율로 당겨진다.

저자들은 이 역전을 설명하려고 마진–퍼짐 비(margin-to-spread ratio, MSR)를 정의한다. 정답 로짓과 오답 로짓의 간격을 오답 로짓의 퍼짐으로 나눈 값이다. 그리고 선형 연상 메모리에서, 데이터 예산이 충분히 크면 GD 한 스텝과 Muon 한 스텝의 MSR 비가 예산과 함께 커진다는 정리를 증명한다.

## Muon의 사전학습 손실 우위를 학습–망각 프런티어로 다시 재기

지금까지 Muon의 장점은 대부분 사전학습 손실로 측정됐다. 논문의 관련 연구 절은 이 계열의 보고를 두 갈래로 정리한다.

- 같은 계산량에서 Muon이 AdamW보다 낮은 사전학습 손실에 도달한다는 보고(Liu et al., 2025 등)
- 통제된 조정 아래에서는 그 속도 이점이 모델·데이터 규모와 함께 줄어든다는 보고(Wen et al., 2026a;b)

저자들은 이 연구들이 모두 사전학습 손실만 측정했다고 지적한다. 한편 미세조정 쪽에서는 다음과 같은 관찰이 있었다.

- 사전학습 손실을 최소화하는 선택이 미세조정 뒤에도 가장 좋은 모델을 주지는 않는다(Watts et al., 2026).
- 사전학습을 오래 하면 미세조정이 어려워질 수 있다(Springer et al., 2025).
- 미세조정 뒤 두 옵티마이저를 비교하면 데이터가 적은 영역에서는 Muon이 낫다(Ruan et al., 2026).

이 논문은 마지막 결과가 사전학습 데이터 규모 전체로 일반화되는지 확인한다.

미세조정 결과를 체크포인트 하나로 비교하면 학습률 같은 미세조정 하이퍼파라미터가 결론을 좌우한다. 그래서 논문은 사전학습 모델 $\theta_{\mathrm{PT}}$ 하나가 미세조정으로 도달할 수 있는 결과 전체를 하나의 집합으로 묶는다.

$$
\mathcal{T}(\theta_{\mathrm{PT}}) := \left\{ \left(\mathcal{L}_{\mathrm{FT}}(\theta_{\mathrm{FT}}),\ \mathcal{L}_{\mathrm{PT}}(\theta_{\mathrm{FT}})\right) \;\middle|\; \theta_{\mathrm{FT}} \in \Theta_{\mathrm{FT}}(\theta_{\mathrm{PT}}) \right\}
$$

두 축은 다음과 같다.

- $\mathcal{L}_{\mathrm{FT}}$: 미세조정 데이터셋 검증 분할의 손실이다. 얼마나 배웠는지를 나타낸다.
- $\mathcal{L}_{\mathrm{PT}}$: 약 4.19M 토큰 규모의 DCLM 홀드아웃 샤드 손실이다. 이 샤드는 어떤 모델도 학습하지 않았고, 얼마나 잊었는지를 나타낸다.

두 값 모두 다음 토큰 교차 엔트로피의 평균이며 단위는 nats다. 둘 다 낮을수록 좋으므로, 이 집합의 왼쪽 아래 파레토 경계가 학습–망각 프런티어(learning–forgetting frontier)가 된다.

실제로는 유한한 미세조정 런으로 이 경계를 근사한다. 각 체크포인트를 (망각, 학습) 평면의 점으로 찍고, 점들이 이루는 볼록 껍질(convex hull)에서 왼쪽 아래 호를 꺾은선으로 쓴다. 따라서 꺾은선의 선분 위 점은 관측된 체크포인트가 아니라 런 사이를 이은 근사다.

근사의 질은 학습률 sweep이 트레이드오프의 양 끝을 얼마나 덮느냐에 달려 있다. 저자들은 이 때문에 학습률 범위를 넓게 잡았다고 밝힌다. 높은 학습률은 많이 배우는 대신 많이 잊고, 낮은 학습률은 사전학습 지식을 보존하는 대신 덜 배운다.

두 옵티마이저의 프런티어는 미세조정 갭(fine-tuning gap) $G_{\mathrm{FT}}$ 하나로 요약한다. 계산 절차는 다음과 같다.

1. AdamW 프런티어 위에서 호 길이 기준으로 균등하게 100개 점을 뽑는다.
2. 각 점에서 Muon 프런티어의 가장 가까운 점까지 유클리드 거리를 잰다.
3. 거리에 부호를 붙여 평균한다.

AdamW 프런티어가 지배하면 $G_{\mathrm{FT}}>0$이고, Muon 프런티어가 지배하면 $G_{\mathrm{FT}}<0$이다.

데이터 예산은 토큰–파라미터 비(token–parameter ratio, TPR)로 잰다. TPR은 사전학습 토큰 수를 파라미터 수로 나눈 값이다. 모델 크기와 미세조정 데이터셋을 고정했을 때 $G_{\mathrm{FT}}>0$이 되는 가장 작은 TPR을 교차 TPR(crossover TPR)이라 부른다. 논문은 Hoffmann et al.(2022)의 compute-optimal 예산이 TPR 20에 해당한다고 적는다. 실험 예산은 TPR 5부터 2,560까지다.

비교할 사전학습 모델을 고르는 방식은 두 가지다.

| 설정 | 옵티마이저·모델 크기·예산마다 고르는 사전학습 모델 | 프런티어를 만드는 런 |
|---|---|---|
| lowest-pretraining-loss | 피크(peak) 학습률을 sweep해 홀드아웃 DCLM 손실이 가장 낮은 모델 하나 | 그 모델의 모든 미세조정 런 |
| best-frontier | 위 모델 + sweep 격자 $\{0.005, 0.007, 0.01, \dots, 0.16\}$에서 그보다 큰 다음 다섯 학습률로 사전학습한 모델 | 여섯 모델의 미세조정 런을 합친 것 |

best-frontier 설정은 손실 최적 모델의 런을 포함한다. 그래서 프런티어가 항상 lowest-pretraining-loss 설정과 같거나 낫다. 큰 학습률 쪽 모델을 함께 보는 이유는 Watts et al.(2026)의 관찰이다. 큰 학습률로 사전학습한 모델이 더 나은 트레이드오프를 줄 수 있다는 것이다. 본문의 주결과는 lowest-pretraining-loss 설정에서 나왔다.

## 30M–600M OLMo 계열 사전학습과 네 데이터셋 미세조정 구성

**사전학습 모델과 예산.** 모델은 OLMo 계열 디코더 전용 트랜스포머 다섯 가지다(30M, 60M, 100M, 300M, 600M). DCLM 데이터를 OLMo 2 토크나이저로 학습했다. 크기별 예산 범위는 다음과 같다.

| 모델 크기 | TPR 범위 |
|---|---|
| 30M | 5~1,280 |
| 60M | 5~2,560 |
| 100M | 5~640 |
| 300M | 5~160 |
| 600M | 5~40 |

큰 모델일수록 실험한 예산의 상한이 낮다. 뒤의 교차 TPR 결과는 이 범위 안에서만 읽어야 한다. 사전학습 런은 약 600개, 미세조정 런은 모두 29,000개다.

사전학습 설정은 다음과 같다.

- 시퀀스 길이 4096, 전역 배치 $2^{20}$ 토큰
- warmup–stable–decay(WSD) 학습률 스케줄
- weight decay 0.1, 기울기 clipping 1.0
- AdamW는 $(\beta_1,\beta_2)=(0.9, 0.98)$

**Muon 갱신.** Muon은 행렬 파라미터의 기울기 $G_t$로 모멘텀 $M_t=\mu M_{t-1}+G_t$를 쌓고, 이를 직교화해 갱신한다.

$$
\theta_{t+1} = \theta_t - \eta\, \operatorname{Orth}(M_t) \qquad (4)
$$

$M_t = P\Sigma Q^\top$일 때 $\operatorname{Orth}(M_t)=PQ^\top$이다. 즉 특이값을 모두 1로 바꾼 극 인자(polar factor)이므로, 갱신은 모든 특이 방향으로 같은 크기만큼 움직인다.

매 스텝 SVD를 하면 비싸기 때문에 Newton–Schulz 반복으로 근사한다.

$$
X_0 = \frac{M_t}{\|M_t\|_F}, \qquad X_{k+1} = aX_k + b(X_kX_k^\top)X_k + c(X_kX_k^\top)^2X_k
$$

논문은 참조 구현이 $(a,b,c)=(3.4445, -4.7750, 2.0315)$와 다섯 스텝을 쓴다고 정리한다. Muon은 은닉층의 2차원 행렬에만 적용한다. 임베딩, 출력층, 정규화 이득 같은 나머지 파라미터는 AdamW가 갱신한다.

뒤의 이론 분석은 이 실험 구성과 다른 Muon을 다룬다. 모멘텀과 Newton–Schulz 근사 없이 정확한 극 인자를 쓰는 버전이다.

**Muon 쪽의 두 번째 학습률.** Muon으로 학습하는 모델에는 학습률이 두 개 있다. 하나는 Muon이 맡는 행렬용이고, 다른 하나는 AdamW가 맡는 파라미터용이다. 사전학습에서 저자들은 후자를 셀마다 따로 조정하지 않았다. 대신 같은 셀(모델 크기·예산)에서 조정된 AdamW 학습률로 고정했다. 셀별 조정값은 부록 Table 1에 있다.

이 단순화는 다음 실험으로 점검했다.

- 60M 모델의 TPR 20~160에서 AdamW 쪽 학습률을 조정값의 0.5~2.8배로 바꿨다.
- Muon 학습률에 대한 최선 손실은 최대 0.021 nats 변했다.
- 조정값은 최선에서 0.016 nats 이내였다.

이 폭은 같은 예산에서 Muon이 AdamW를 앞서는 0.03~0.20 nats보다 작다. 논문은 이 결과를 Muon이 AdamW 갱신 파라미터의 학습률에 둔감하다는 근거로 든다.

**미세조정.** 기본 모델마다 Alpaca, GSM8K, MusicPile, StackMathQA 각각에 20M 토큰씩 미세조정한다. 설정은 다음과 같다.

- 시퀀스 길이 1024, 전역 배치 65,536 토큰(약 305 스텝)
- 20 스텝 선형 워밍업 뒤 코사인 스케줄
- weight decay 0.1, $(\beta_1,\beta_2)=(0.9, 0.95)$, clipping 1.0
- 학습률 sweep: AdamW는 $10^{-4}$~$10^{-2}$, Muon은 $6\times10^{-4}$~$2\times10^{-2}$
- Muon 미세조정 때 AdamW가 맡는 파라미터의 학습률은 Muon 학습률의 0.25배

sweep 범위의 한쪽 끝은 기본 모델을 거의 움직이지 않는 런이다. 다른 쪽 끝은 1 nat 넘게 잊는 대신 미세조정 손실이 가장 낮은 런이다.

주 비교의 프런티어는 사전학습 옵티마이저에 따라 쓰는 미세조정 런이 다르다.

- AdamW로 사전학습한 모델: AdamW 미세조정 런만 쓴다.
- Muon으로 사전학습한 모델: AdamW와 Muon 미세조정 런을 모두 쓴다.

이 비대칭의 근거는 뒤의 미세조정 옵티마이저 비교에 있다. AdamW 사전학습 모델에서는 AdamW 미세조정이 일관되게 낫고, Muon 사전학습 모델에서는 어느 쪽도 일관되게 낫지 않다.

## TPR이 커지면 Muon의 프런티어 우위가 AdamW로 넘어간다

60M 모델을 StackMathQA로 미세조정한 lowest-pretraining-loss 설정부터 살펴본다.

- 2.4B 토큰으로 사전학습한 경우: Muon 기본 모델의 프런티어가 AdamW를 파레토 지배하고, $G_{\mathrm{FT}}$는 음수다.
- 2.4B 토큰을 넘는 예산: AdamW 기본 모델이 더 적게 잊으면서 더 낮은 미세조정 손실을 낸다.

손실 최적 Muon 모델의 사전학습 손실은 실험한 모든 예산과 모델 크기에서 AdamW보다 낮다(논문 Figure 9). 따라서 미세조정 뒤의 역전은 사전학습 손실의 순서에서 물려받은 것이 아니다.

![60M 모델을 StackMathQA로 미세조정한 학습–망각 프런티어, 사전학습 2.4B~38.4B 토큰](/assets/img/posts/pretraining-data-scale-reverses-the-muon-adamw-f/figure1.png){: w="800" }
_그림 1. 가로축은 망각(DCLM 홀드아웃 손실), 세로축은 미세조정 손실이다. 2.4B 토큰에서는 Muon 프런티어가 AdamW를 지배하고, 예산이 커지면 AdamW 프런티어가 앞선다._

StackMathQA에서 $G_{\mathrm{FT}}$는 TPR이 커지면서 음수에서 양수로 넘어간다(뒤의 그림 3a). 60M 모델에서는 네 데이터셋 모두 같은 양상이다. 교차점 아래에서는 Muon이 AdamW보다 낫거나 비슷하고, 교차점 위에서는 AdamW가 낫다(논문 Figure 10, 11).

best-frontier 설정에서도 결과가 같다(논문 Figure 12, 13).

- 교차점 아래에서는 Muon 프런티어가 낫다.
- 교차점에서는 AdamW가 따라잡거나 앞선다.
- 교차점 위에서는 AdamW 프런티어가 지배한다.
- 갭은 교차점에서 양수로 바뀐 뒤 양수를 유지하고, 대체로 예산과 함께 커진다.

사전학습 하이퍼파라미터를 사전학습 손실이 아니라 미세조정 뒤 프런티어 기준으로 골라도 역전이 남는다는 뜻이다.

## 모델이 클수록 작은 TPR로 당겨지는 교차점

StackMathQA에서 교차 TPR은 30M 모델에서 320이지만 600M 모델에서는 10이다. 네 데이터셋의 미세조정 교차 TPR을 모으면 다음과 같다(논문 Table 2 오른쪽, lowest-pretraining-loss 설정).

| 모델 크기 | Alpaca | GSM8K | MusicPile | StackMathQA |
|---|---:|---:|---:|---:|
| 30M | 160 | 80 | 640 | 320 |
| 60M | 80 | 80 | 80 | 80 |
| 100M | 80 | 40 | 80 | 40 |
| 300M | 40 | 10 | 40 | 20 |
| 600M | 20 | 5 | 10 | 10 |

표는 세 가지로 읽을 수 있다.

1. 교차 TPR의 절대값은 데이터셋마다 다르다. 30M MusicPile의 640과 같은 크기 GSM8K의 80처럼 차이가 크다.
2. 엄격하게 줄어들지는 않는다. 30M과 60M의 GSM8K(둘 다 80), 60M과 100M의 Alpaca·MusicPile(모두 80)처럼 크기가 커져도 값이 그대로인 칸이 있다. 논문은 모든 미세조정 데이터셋에서 교차 예산이 모델 크기와 함께 커지지 않는다고 정리한다.
3. 600M GSM8K의 5는 그 크기에서 실험한 가장 작은 예산이다. 실제 교차가 그보다 더 작은 예산에서 일어나는지는 이 실험 범위로는 알 수 없다.

best-frontier 설정에서도 교차 TPR은 모델 크기와 함께 줄어든다(논문 Figure 14).

![모델 크기별 교차 TPR, Alpaca·GSM8K·MusicPile·StackMathQA](/assets/img/posts/pretraining-data-scale-reverses-the-muon-adamw-f/figure2.png){: w="800" }
_그림 2. lowest-pretraining-loss 설정에서 데이터셋별로 그린 교차 TPR. 정확한 값은 데이터셋마다 다르지만 모델이 커질수록 낮아지는 방향은 같다._

저자들은 lowest-pretraining-loss 설정의 이 크기 추세를 두 요인으로 설명하는 가설을 세운다. 근거는 StackMathQA 미세조정에서 TPR 40 한 지점을 모델 크기별로 비교한 결과다.

1. **출발점 이점의 축소.** TPR 40에서 Muon과 AdamW의 사전학습 손실 차이는 모델이 커질수록 줄어든다(그림 3b). 손실이 낮은 기본 모델에서 출발하는 Muon의 이점이 작아진다는 뜻이다.
2. **망각 격차의 확대.** 같은 TPR 40에서 미세조정 손실을 맞춰 망각량을 비교하면, 모델이 커질수록 Muon의 망각이 AdamW에 비해 커진다(그림 3c). 그림에서 30M은 Muon의 망각량이 AdamW보다 약간 작고, 60M에서는 비슷하며, 100M부터는 Muon 쪽이 분명히 크다.

망각량(degradation)은 $\mathcal{L}_{\mathrm{PT}}(\theta_{\mathrm{FT}})-\mathcal{L}_{\mathrm{PT}}(\theta_{\mathrm{PT}})$이다. 측정 방법은 다음과 같다.

- 그 모델 크기에서 두 옵티마이저가 도달한 가장 낮은 StackMathQA 손실의 1.1배를 목표로 삼는다.
- 각 프런티어에서 그 목표 손실에 해당하는 망각량을 읽는다.

두 옵티마이저를 같은 학습량에서 비교하려는 장치다. 출발점 이점은 줄고 망각 격차는 커지므로 AdamW가 더 작은 예산에서 앞선다는 것이 저자들의 설명이다. 한 TPR에서의 비교에 기댄 설명이고, 저자들도 이를 가설로 제시한다.

![60M·StackMathQA 미세조정 갭, TPR 40에서 모델 크기별 사전학습 손실과 망각량](/assets/img/posts/pretraining-data-scale-reverses-the-muon-adamw-f/figure3.png){: w="800" }
_그림 3. (a) 60M·StackMathQA의 미세조정 갭은 TPR이 커지면서 음수에서 양수로 바뀐다. (b) TPR 40에서 Muon의 사전학습 손실 우위는 모델이 클수록 줄어든다. (c) 같은 학습량 목표에서 비교한 망각량은 모델이 클수록 Muon 쪽이 AdamW보다 커진다._

## 미세조정 옵티마이저와 replay·EWC로도 사라지지 않는 역전

**미세조정 옵티마이저를 바꿔 본 비교.** 부록 D.3은 두 가지를 확인한다.

- 앞의 미세조정 구성이 타당한가.
- 역전이 미세조정 옵티마이저 선택에서 생긴 것은 아닌가.

이 비교에서는 AdamW 사전학습 모델도 Muon으로 미세조정한 런을 쓴다. 모든 예산에 걸쳐 그런 런이 있는 데이터셋은 GSM8K다. 그래서 비교는 60M 모델의 GSM8K 결과로 한다. 사전학습 옵티마이저와 예산마다 두 옵티마이저로 미세조정한 기본 모델 중 가장 좋은 것을 고르고, 미세조정 옵티마이저별 프런티어를 따로 그렸다. 결과는 다음과 같다.

- AdamW 사전학습 모델: 모든 예산에서 AdamW 미세조정이 Muon 미세조정을 지배한다.
- Muon 사전학습 모델: 두 미세조정 프런티어가 서로 가깝고, 일관된 승자가 없다.
- 1.2B 토큰: Muon 사전학습 모델의 두 프런티어가 모두 AdamW 사전학습 모델의 프런티어보다 아래, 즉 미세조정 손실이 낮은 쪽에 있다.
- 19.2B 토큰부터: AdamW로 사전학습하고 AdamW로 미세조정한 프런티어가 Muon 사전학습 모델의 두 프런티어를 모두 지배한다.

저자들은 이를 근거로, 큰 예산에서 Muon이 더 많이 잊는 현상이 미세조정 방법이 아니라 사전학습 모델의 성질이라고 본다.

**망각 규제를 넣은 비교.** 망각을 줄이는 표준 기법을 미세조정에 넣어도 역전이 남는지 본다. 두 기법을 썼다.

- **replay**: 미세조정 토큰 중 비율 $r\in\{0.1, 0.2, 0.3\}$을 DCLM 샤드로 바꾼다. 이 샤드는 사전학습 데이터와도, 평가 샤드와도 겹치지 않는다.
- **EWC(elastic weight consolidation)**: 다음 목적함수를 최소화한다.

$$
\mathcal{L}_{\mathrm{FT}}(\theta) + \frac{\lambda}{2}\sum_k F_k\left(\theta_k - \theta_{\mathrm{PT},k}\right)^2 \qquad (6)
$$

첫 항은 미세조정 손실이다. 둘째 항은 사전학습 가중치에서 멀어지는 것을 벌한다. 사전학습 손실에 민감한 좌표($F_k$가 큰 좌표)일수록 더 무겁게 벌한다.

$F$는 $\theta_{\mathrm{PT}}$에서 구한 사전학습 손실의 대각 경험적 Fisher 정보다. replay와 같은 분리 샤드에서 100 배치의 기울기 제곱으로 추정한다. Watts et al.(2026)을 따라 $F$를 정규화하지 않는다. 그래서 $\lambda$는 $\{10^3, 4\cdot10^3, 10^4, 4\cdot10^4\}$에서 sweep한다.

두 기법 모두 미세조정 레시피와 학습률 sweep은 그대로 두었다. 규제 강도별 런은 모두 합쳐 프런티어 하나로 만든다.

**결과(60M, loss-optimal 기본 모델).**

- 두 기법 모두 망각을 줄이고 교차점을 뒤로 미룰 수 있다. Alpaca와 StackMathQA에서는 교차 TPR이 80에서 320으로 옮겨 갔다.
- 그래도 두 기법 모두에서, 큰 예산의 프런티어는 모든 데이터셋에서 AdamW가 낫다(논문 Figure 18).
- 예외가 하나 있다. EWC를 쓴 StackMathQA에서는 가장 큰 예산인 TPR 2,560에서 갭이 다시 음수가 된다.
- 교차점 아래의 모습은 기법마다 다르다. replay에서는 모든 데이터셋에서 Muon 프런티어가 AdamW보다 낫거나 비슷하다. EWC에서는 GSM8K의 작은 예산에서만 Muon이 분명히 낫고, 나머지 데이터셋에서는 두 프런티어가 가깝다.

규제를 넣으면 교차 TPR 자체가 움직인다. 따라서 망각 규제를 쓰는 미세조정이라면 그 조건에서 교차점을 따로 측정해야 한다.

## 마진–퍼짐 비: 오답 로짓의 퍼짐을 단위로 잰 정답 마진

미세조정은 출력 분포를 바꾼다. 저자들은 이 점에서 출발해 미세조정 갱신을 출력 분포에 가해지는 섭동으로 일반화한다. 그리고 그런 섭동 아래에서 정답을 더 잘 유지하는 기본 모델일수록 미세조정 중에 덜 잊을 것이라고 기대한다.

이진 분류라면 정답 로짓과 오답 로짓의 간격(마진)이 곧 강건성이다. 다중 분류에는 오답 로짓이 여럿 있으므로, 정답이 오답 전체로부터 얼마나 떨어져 있는지를 봐야 한다.

**정의 4.1.** 사실(또는 예측 위치) $i$에 대해 기호를 다음처럼 둔다.

- 정답 로짓: $s_{ii}$
- 경쟁 후보의 로짓: $s_{ij}$ ($j\neq i$)
- 쌍별 마진: $m_{ij} := s_{ii}-s_{ij}$

$$
h_i := \operatorname*{mean}_{j \neq i} m_{ij}, \qquad \kappa_i^2 := \operatorname*{mean}_{j \neq i} (m_{ij} - h_i)^2 \qquad (2)
$$

$$
\bar{h} := \operatorname*{mean}_{i} h_i, \qquad \bar{\kappa}^2 := \operatorname*{mean}_{i} \kappa_i^2, \qquad \rho := \frac{\bar{h}}{\bar{\kappa}} \qquad (3)
$$

각 기호의 역할은 다음과 같다.

| 기호 | 의미 |
|---|---|
| $h_i$ | 정답 로짓이 오답 로짓의 평균보다 얼마나 위에 있는가 |
| $\kappa_i$ | 오답 로짓이 얼마나 넓게 퍼져 있는가. $s_{ii}$가 모든 $j$에 공통이므로 $m_{ij}$의 표준편차는 오답 로짓 $s_{ij}$의 표준편차와 같다 |
| $\rho_i = h_i/\kappa_i$ | 평균 마진을 오답 로짓 퍼짐의 단위로 잰 값 |
| $\rho$ | 모델 수준의 MSR |

모델 수준의 $\rho$는 사실별 비 $\rho_i$의 평균이 아니다. 평균 마진과 분산을 각각 사실에 대해 평균한 뒤에 비를 취한다.

$\rho$는 $W$의 스케일에 불변이다. $W$에 양의 상수 $c$를 곱하면 모든 점수가 $c$배가 되므로 $h_i$와 $\kappa_i$도 $c$배가 되고, 비는 그대로다. GD와 Muon의 갱신은 크기가 서로 다르기 때문에, 이 성질 덕분에 학습률과 무관한 비교가 가능하다.

**퍼짐이 왜 강건성에 들어가는가.** 부록 Corollary B.5가 그 연결을 보인다. 각 로짓에 노이즈를 더해 $s_{ij}(W)+\sigma\xi_{ij}$로 섭동한다고 하자. $\xi_{ij}$는 평균 0, 분산 1이고 서로 상관이 없다.

경쟁 후보 $J$를 $\{1,\dots,N\}\setminus\{i\}$에서 균등하게, 노이즈와 독립으로 고른다. 그러면 확률변수 $X = m_{iJ}+\sigma(\xi_{ii}-\xi_{iJ})$의 성질은 다음과 같다.

- 평균은 $h_i$다. $J$에 대한 평균이 $h_i$이고 노이즈의 평균은 0이기 때문이다.
- 분산은 $\kappa_i^2 + 2\sigma^2$다. 정답 로짓과 오답 로짓이 서로 상관없이 각각 분산 $\sigma^2$만큼 흔들리기 때문이다.

$h_i>0$일 때 Cantelli 부등식 $\Pr[X\le 0]\le \operatorname{Var}X/(\operatorname{Var}X+(\mathbb{E}X)^2)$을 적용하면 다음을 얻는다.

$$
\operatorname*{mean}_{j \neq i} \Pr_{\xi} \big[ s_{ii} + \sigma \xi_{ii} > s_{ij} + \sigma \xi_{ij} \big] \ge \frac{h_i^2}{h_i^2 + \kappa_i^2 + 2\sigma^2} = \frac{\rho_i^2}{\rho_i^2 + 1 + 2\sigma^2 / \kappa_i^2}
$$

분모의 세 항은 다음과 같이 읽는다.

- $\rho_i^2$가 클수록 하한이 1에 가까워진다.
- $\sigma=0$이어도 남는 $1$은 평균과 분산만 쓰는 부등식이 치르는 대가다. 오답 일부가 정답 위에 있을 가능성을 배제하지 못한다.
- $2\sigma^2/\kappa_i^2$는 노이즈의 크기를 오답 퍼짐에 대한 비율로 잰 값이다.

따라서 MSR이 크면 이 하한이 커진다는 말은 $\sigma/\kappa_i$를 고정했을 때 성립한다.

이 하한이 보장하는 범위에는 한계가 있다. 하한은 정답 아래에 남는 오답의 비율(논문의 $\mathrm{AUC}_i$)에 대한 것이고, 정답의 순위 유지를 보장하지 않는다. 합집합 상계를 쓰면 사실 $i$를 틀릴 확률은 $1$에서 위 좌변을 뺀 값에 $N-1$을 곱한 것 이하다. 그래서 정답 유지에 대해 의미 있는 보장이 되려면 $\rho_i^2$이 $N$보다 훨씬 커야 한다고 논문은 적는다.

**가중치 섭동 버전.** 가중치에 섭동을 주는 경우도 같은 구조다(Theorem B.3). $W+\sigma E$에서 $E$의 성분이 서로 상관없는 단위 분산이라고 하자. 점수가 $W$에 선형이므로 마진은 $m_{ij}+\sigma(v_i-v_j)^\top E u_i$가 된다.

노이즈는 평균을 바꾸지 않고 분산만 더한다(Lemma B.2). 더해지는 분산은 $\sigma^2\|u_i\|^2\operatorname{mean}_{j\neq i}\|v_i-v_j\|^2$이다. 이 하한에는 $W$의 형태, 마진 분포의 모양, $d$, $N$에 대한 가정이 없다.

## 선형 연상 메모리에서 GD 한 스텝과 Muon 한 스텝의 MSR 비교

**설정.** 저자들은 언어 모델 전체를 분석하지 않는다. 대신 사실을 키–값 쌍으로 저장하는 선형 연상 메모리(linear associative memory)에서 두 옵티마이저의 체크포인트를 비교한다.

- 사실 $i$는 $(u_i, v_i)\in\mathbb{R}^d\times\mathbb{R}^d$이다. 모든 키와 값은 독립적으로 $\mathcal{N}(0, I_d)$에서 뽑는다.
- 메모리는 행렬 $W\in\mathbb{R}^{d\times d}$ 하나다. 키 $u_i$가 주어지면 각 후보 값 $v_j$의 점수 $s_{ij}(W) := v_j^\top W u_i$를 로짓으로 쓴다.
- 모든 $j\neq i$에 대해 $s_{ii}>s_{ij}$이면 사실 $i$를 복원한 것이다.

질의 분포 $q$ 아래의 손실은 소프트맥스 교차 엔트로피다.

$$
\hat{p}_W(\cdot \mid i) := \operatorname{softmax}\left(s_{i1}(W), \dots, s_{iN}(W)\right), \qquad \mathcal{L}(W) := -\sum_{i=1}^{N} q_i \log \hat{p}_W(i \mid i) \qquad (1)
$$

사실 수 $N$과 차원 $d$의 비 $\gamma = N/d > 1$을 고정한 채 $d\to\infty$로 보낸다. $\gamma$는 차원당 사실 수이며, 언어 모델에서 TPR이 하던 데이터 예산 역할을 맡는다.

두 옵티마이저는 다음과 같이 정의한다.

- Muon: 정확한 직교화 버전 $W_{t+1} = W_t - \eta\,\operatorname{polar}(\nabla\mathcal{L}(W_t))$. 여기서 $A=P\Sigma Q^\top$이면 $\operatorname{polar}(A)=PQ^\top$이다.
- 비교 대상: AdamW가 아니라 전체 배치 경사하강법(GD) $W_{t+1} = W_t - \eta\nabla\mathcal{L}(W_t)$다.

여러 스텝 뒤의 가중치는 학습 궤적 전체에 의존해서 정확히 다루기 어렵다. 그래서 분석은 $W_0 = 0$에서 균등 가중치 $q_i = 1/N$으로 한 번 갱신한 결과에 한정한다. 첫 스텝을 분석하는 것은 Ba et al.(2022) 등 이론 연구에서 쓰는 방식이다. Kim et al.(2026)도 선형 연상 메모리에서 Muon·SGD·Newton 방법의 한 스텝을 비교했다.

**한 스텝의 모양.** $W=0$에서는 모든 점수가 0이므로 $\hat p(j\mid i)=1/N$이다. 부록 식 (13)을 본문 표기로 옮기면 기울기는 $-\nabla\mathcal{L}(0) = G/N$이고, $G$는 다음과 같다.

$$
G = \sum_{k=1}^{N} (v_k - \bar{v}) u_k^{\top}, \qquad \bar{v} = \frac{1}{N} \sum_{k=1}^{N} v_k
$$

MSR은 양의 상수배에 불변이므로, 학습률과 무관하게 $W^{\mathrm{GD}} = G$, $W^{\mathrm{Muon}} = O := \operatorname{polar}(G)$로 둘 수 있다(Lemma F.1). $G$는 거의 확실하게 계수(rank)가 $d$이므로 $O$는 직교행렬이다(Lemma F.2).

**평균 마진은 $G$와의 내적이다.** 정의 (2)–(3)을 행렬 내적으로 풀어쓰면, 임의의 $W$에 대해 다음이 성립한다.

$$
\bar h = \frac1N\sum_i\Big[s_{ii} - \frac{1}{N-1}\sum_{j\neq i}s_{ij}\Big] = \frac{N\sum_i s_{ii} - \sum_i\sum_j s_{ij}}{N(N-1)}
$$

각 합은 다음처럼 내적으로 바뀐다.

- $\sum_i s_{ii} = \langle W, \sum_k v_k u_k^\top\rangle$
- $\sum_i\sum_j s_{ij} = (\sum_j v_j)^\top W(\sum_i u_i) = \langle W, N\bar v\sum_k u_k^\top\rangle$

이를 대입하면 분자가 $N\langle W, G\rangle$가 되어 다음을 얻는다.

$$
\bar h(W) = \frac{\langle W, G\rangle}{N-1}
$$

따라서 두 옵티마이저의 평균 마진은 다음과 같다.

- GD: $\bar h^{\mathrm{GD}} = \|G\|_F^2/(N-1)$
- Muon: $G = P\Sigma Q^\top$일 때 $\langle O, G\rangle = \operatorname{tr}(QP^\top P\Sigma Q^\top) = \operatorname{tr}\Sigma$이므로 $\bar h^{\mathrm{Muon}} = \|G\|_*/(N-1)$

GD의 마진은 $G$의 특이값 제곱합으로, Muon의 마진은 특이값 합(핵 노름)으로 정해진다.

**GD의 퍼짐에는 다른 사실의 간섭이 쌓인다.** 질의 $i$를 고정하고 오답 후보 $j$에 걸친 분산을 보려면, 오답 로짓을 다음처럼 전개한다.

$$
v_j^{\top} G u_i \approx \underbrace{\sum_{k \notin \{i, j\}} (v_j^{\top} v_k)(u_k^{\top} u_i)}_{\text{다른 사실}} + \underbrace{\|u_i\|^2 (v_j^{\top} v_i) + \|v_j\|^2 (u_j^{\top} u_i)}_{\text{질의·후보 사실}}
$$

두 덩어리의 분산은 다음과 같이 나온다.

- **다른 사실 항.** 각 항은 서로 독립인 평균 0 내적 두 개의 곱이다. 내적 하나의 분산이 $d$이므로 항 하나의 분산은 $d^2$이고, 이런 항이 약 $N$개 있다.
- **질의·후보 사실 항.** 제곱 노름을 $d$로 근사하면 두 항이 각각 분산 $d^3$을 낸다.

$G$의 평균 차감 항과 나머지 보정은 낮은 차수에만 영향을 준다. 결과는 다음과 같다.

$$
(\bar{\kappa}^{\mathrm{GD}})^2 = \bigl(\underbrace{N d^2}_{\text{다른 사실}} + \underbrace{2 d^3}_{\text{질의·후보}}\bigr)(1 + o_p(1)) = d^3(\gamma + 2)(1 + o_p(1))
$$

**Muon의 퍼짐은 노름 보존으로 정해진다.** $O$는 직교행렬이라 $\|Ou_i\|=\|u_i\|$이다. 오답 값 $v_j$가 등방적이면 다음처럼 근사된다.

$$
(\bar{\kappa}^{\mathrm{Muon}})^2 \approx \frac{1}{N} \sum_i \|O u_i\|^2 = \frac{1}{N} \sum_i \|u_i\|^2 \approx d
$$

생략한 보정과 $O$가 데이터에 의존한다는 점까지 넣으면 $(\bar\kappa^{\mathrm{Muon}})^2 = d\,[1 + O(\gamma^{-3/2}) + o_p(1)]$이다.

**비를 취하면.** GD의 평균 마진은 $\bar h^{\mathrm{GD}}\approx d^2$이다. Muon의 핵 노름은 Marčenko–Pastur 계열의 극한 $\|G\|_*/(Nd)\to\Phi(\gamma)/\sqrt\gamma$를 따른다. 여기서 $\gamma\ge16$이면 $\Phi(\gamma) = \frac{8}{3\pi}\left(1-\frac{1}{10\gamma}+r(\gamma)\right)$, $|r(\gamma)|\le\gamma^{-2}$이고, $\gamma\to\infty$ 극한값 $8/(3\pi)$는 Marčenko–Pastur 적분에서 나온다. 이를 퍼짐으로 나누면 다음과 같다.

$$
\rho^{\mathrm{GD}} = \sqrt{\frac{d}{\gamma+2}}\,(1+o_p(1)) \approx \sqrt{\frac{d}{\gamma}} \left(1 - \frac{1}{\gamma}\right), \qquad \rho^{\mathrm{Muon}} \approx \frac{8}{3\pi} \sqrt{\frac{d}{\gamma}} \left(1 - \frac{1}{10\gamma}\right)
$$

공통 인수 $\sqrt{d/\gamma}$가 약분되어, 두 MSR의 비는 다음과 같다.

$$
\mathcal{R} := \frac{\rho^{\mathrm{GD}}}{\rho^{\mathrm{Muon}}} = \frac{3\pi}{8} \left(1 - \frac{9}{10\gamma}\right) + O(\gamma^{-3/2}) + o_p(1)
$$

**정규화해서 보면 두 옵티마이저가 무엇을 주고받는지 보인다.** 같은 결과를 $\|W\|_F=1$로 맞춰 다시 쓸 수 있다. $\|G\|_F^2\approx(N-1)d^2$(Lemma F.4)와 $\|O\|_F^2=d$(Lemma F.2)를 위 식들에 넣으면, $d\to\infty$에서 다음을 얻는다.

$$
\frac{\bar h^{\mathrm{GD}}}{\|G\|_F} \approx \sqrt{\frac{d}{\gamma}},\qquad \frac{\bar h^{\mathrm{Muon}}}{\|O\|_F} \approx \Phi(\gamma)\sqrt{\frac{d}{\gamma}},\qquad \frac{\bar\kappa^{\mathrm{GD}}}{\|G\|_F}\approx\sqrt{1+\frac{2}{\gamma}},\qquad \frac{\bar\kappa^{\mathrm{Muon}}}{\|O\|_F}\approx 1 + O(\gamma^{-3/2})
$$

따라서 $\mathcal R \approx \dfrac{1}{\Phi(\gamma)}\cdot\dfrac{1}{\sqrt{1+2/\gamma}}$이다. 두 인수는 각각 마진과 퍼짐에서 온다.

- **마진 인수 $1/\Phi(\gamma)$: 1 이상이므로 GD 쪽에 유리하다.** 특이값 벡터에 Cauchy–Schwarz 부등식을 적용하면 $\|G\|_* \le \sqrt d\,\|G\|_F$이다. 위 극한에서 $\|G\|_*/(\sqrt d\|G\|_F)\to\Phi(\gamma)$이므로, $\Phi(\gamma)$는 $G$의 특이값 평균을 제곱평균제곱근으로 나눈 값이다. 같은 값은 $O$와 $G$의 코사인 유사도이기도 하다. Muon은 특이값을 모두 1로 펴기 때문에, 같은 노름에서 $G$와 정렬되는 정도가 이 비율만큼 줄어든다. 특이값이 고르지 않을수록 그 손해가 커진다.
- **퍼짐 인수 $1/\sqrt{1+2/\gamma}$: GD에 불리하다.** GD의 정규화한 퍼짐은 질의·후보 사실 항 $2d^3$ 때문에 1보다 크다. 이 항은 큰 $\gamma$에서 다른 사실 항 $Nd^2$에 비해 상대적으로 작아져 무시할 수 있게 된다.

이 근사식으로 읽으면, 작은 $\gamma$에서는 GD의 퍼짐 손해가 크고, 큰 $\gamma$에서는 퍼짐 손해가 사라져 마진 인수 $1/\Phi\to 3\pi/8\approx1.18$만 남는다.

부록 E.1.1도 같은 구조로 설명한다. 극한 비 $3\pi/8$은 마진이 만든다. 그 극한으로 다가가는 $1/\gamma$ 보정은 두 곳에서 함께 온다. 하나는 Muon 마진($\Phi$의 $\frac{1}{10\gamma}$)이고, 다른 하나는 GD 분산($\gamma+2$)이다.

**정리 4.2 (비형식).** 충분히 큰 고정된 $\gamma$에서, $d\to\infty$일 때 확률이 1로 가는 사건 위에서 세 가지가 성립한다.

1. GD 한 스텝의 MSR이 Muon 한 스텝보다 크다.
2. $\gamma$를 임의의 고정 비율만큼 늘리면 $\mathcal R$이 커진다.
3. $\mathcal R$은 $3\pi/8$에 아래쪽에서 $1/\gamma$ 속도로 다가간다.

$$
-\frac{C}{\gamma} \le \mathcal{R} - \frac{3\pi}{8} \le -\frac{c}{\gamma}, \qquad 0<c<C\ (\text{절대 상수})
$$

부록에서 증명하는 정량 형태는 $\gamma\ge16$에서 다음과 같다. $C_1$은 $\gamma$, $d$, $N$과 무관한 절대 상수다.

$$
\left| \mathcal{R} - \frac{3\pi}{8} \left( 1 - \frac{9}{10\gamma} \right) \right| \le C_1 \gamma^{-3/2} + o_p(1) \qquad (8)
$$

**증명의 구조.** 어려운 부분은 Muon 쪽 분산이다. GD 쪽 추정은 모든 $\gamma>1$에서 성립한다. Muon 쪽은 오답 점수 제곱의 평균을 세 항으로 나눈다(Lemma F.23).

1. 노름 항
2. 표본 공분산의 요동이 $O$를 거쳐 들어오는 대각합(trace) 항
3. 정답 쌍 자신의 점수에서 오는 대각 항

대각합 항을 $O(\gamma^{-2})$로 묶으려면 (부록 표기의) $\frac1N VV^\top$가 단위행렬에 가까워야 한다. $\gamma\ge16$ 가정은 이 근접성을 보장하도록 맞춘 조건이다. 대각 항은 $\gamma^{-3/2}$ 오차를 만든다.

단조성은 Lemma F.33에서 얻는다. 같은 $d$에서 두 예산 $\gamma$와 $(1+\lambda)\gamma$에 식 (8)을 각각 적용한다. $\gamma>\gamma_0(\lambda)$이면 주항의 차이 $\frac{27\pi}{80}\cdot\frac{\lambda}{(1+\lambda)\gamma}$가 오차 $2C_1\gamma^{-3/2}$보다 크다.

**정리가 보장하지 않는 것.** 논문이 직접 밝히는 한계는 세 가지다.

- **교차 위치는 증명 범위 밖이다.** 주항 $\frac{3\pi}{8}(1-\frac{9}{10\gamma})$는 $\gamma\approx5.95$에서 1을 넘는다. 이 값은 증명 범위 $\gamma\ge16$보다 아래다. 따라서 교차가 어디서 일어나는지는 정리가 아니라 수치 실험으로 확인한 것이다.
- **점별 단조성은 조건부다.** $\mathcal R$의 극한이 $\gamma$에 대해 점별로 증가한다는 Lemma F.34는 두 가정에 기댄다. 극한의 존재와 $1/\gamma$에 대한 해석성인데, 둘 다 증명되지 않았다. 논문은 같은 형태의 전개를 가지면서도 단조가 아닌 반례 $1 - x + x^{3/2}\sin(1/x)$를 함께 적는다(Remark F.35).
- **데이터 분포가 다르면 순서가 바뀔 수 있다.** 독립 표준 가우시안 키·값은 선호 방향이 없는 등방 모형이다. 저자들은 다른 분포에서는 기울기 스펙트럼과 경쟁 점수 분산이 바뀌어 옵티마이저 순서가 달라질 수 있다고 적는다.

정리가 다루는 계산은 정의 4.1과 한 스텝 가중치만으로 그대로 재현할 수 있다. 아래 코드는 균등 가중치 $q_i=1/N$에서 $\mathcal R$을 계산한다.

```python
import numpy as np

def msr(W, U, V):
    # U, V: (d, N) — i번째 열이 키 u_i, 값 v_i.  W: (d, d)
    S = (W @ U).T @ V                                  # (N, N), S[i, j] = s_ij = v_j^T W u_i
    N = S.shape[0]
    diag = np.diag(S)                                  # s_ii
    mean_off = (S.sum(axis=1) - diag) / (N - 1)        # mean_{j≠i} s_ij
    var_off = ((S**2).sum(axis=1) - diag**2) / (N - 1) - mean_off**2   # κ_i^2 = var_{j≠i} s_ij
    h = diag - mean_off                                # h_i
    return h.mean() / np.sqrt(var_off.mean())          # ρ = h̄ / κ̄ (식 3)

def one_step_R(d, gamma, seed=0):
    rng = np.random.default_rng(seed)
    N = int(gamma * d)
    U = rng.standard_normal((d, N))
    V = rng.standard_normal((d, N))
    G = (V - V.mean(axis=1, keepdims=True)) @ U.T      # (d, d) = Σ_k (v_k - v̄) u_k^T
    P, _, Qt = np.linalg.svd(G)
    O = P @ Qt                                         # polar(G)
    return msr(G, U, V) / msr(O, U, V)                 # R = ρ_GD / ρ_Muon
```

점수 행렬 `S`는 $N\times N$이므로 메모리가 $N^2$에 비례한다. $\gamma$가 크면 행 블록 단위로 합과 제곱합을 누적해야 한다. 오답 로짓의 분산은 정의 (2)처럼 $N-1$개 후보에 대한 모분산으로 계산한다.

이 절에 쓰인 식의 유도는 [헤시안과 자연경사, Muon의 직교화](/posts/math-second-order/)에서 다룬다.

## 한 스텝 정리의 수치 검증, AdamW 부호 갱신, 1만 스텝 학습

**한 스텝 수치 검증.** 부록 E.1.1은 위와 같은 계산을 $d=512$에서 $\gamma\in\{\tfrac14,\dots,64\}$에 대해 반복한다. 시드는 예산마다 다섯 개다. Muon의 극 인자는 Newton–Schulz 근사가 아니라 SVD로 정확히 구한다. 결과는 다음과 같다.

- $\mathcal R$은 $\gamma=\tfrac14$의 0.53에서 $\gamma=64$의 1.16까지 단조롭게 오른다.
- $\gamma=5$ 근처에서 1을 넘는다.
- 닫힌 형태의 이론값은 $\gamma\gtrsim2$부터 측정값을 따라간다.
- 정리는 $N-1\ge d$를 요구하므로 $\gamma\le1$의 점들은 맥락을 보여 주는 용도일 뿐이다.

**AdamW 부호 갱신과의 비교.** 같은 그림에는 AdamW의 첫 스텝도 기준선으로 들어 있다. 부록 A.1.1의 AdamW 식에서 첫 스텝을 계산하면 바이어스 보정 뒤 $\hat m_1 = g_1$, $\hat v_1 = g_1^2$이다. $W_0=0$이라 weight decay 항도 0이므로 갱신은 $g_1/(|g_1|+\epsilon)$에 비례한다. 작은 $\epsilon$에서는 원소별 부호 $\operatorname{sign}(W^{\mathrm{GD}})$가 된다.

이 대리 갱신의 $\mathcal R$은 곡선 모양은 같지만 $\gamma=64$에서도 0.93에 그친다. 논문은 실험한 예산 범위에서 한 스텝 역전이 GD에 대한 결과이지 AdamW에 대한 결과가 아니라고 명시한다.

![선형 연상 메모리에서 데이터 예산에 따른 GD와 Muon의 MSR, 섭동 강건성, MSR 비](/assets/img/posts/pretraining-data-scale-reverses-the-muon-adamw-f/figure4.png){: w="800" }
_그림 4. (a, b) $d=256$에서 1만 스텝 학습한 뒤, $\gamma$가 커지면 GD의 $\rho$가 Muon을 앞서고 섭동 강건성 $\sigma_{50}$의 순서도 함께 바뀐다. (c, d) $d=512$의 한 스텝에서 GD의 정규화 MSR $\rho/\sqrt{d/\gamma}$가 Muon을 앞지르고, 비 $\mathcal R$이 정리 4.2의 이론값을 따라 $\gamma$와 함께 오른다._

**1만 스텝 학습.** 다음으로 여러 스텝을 학습해도 추세가 남는지 확인한다. 설정은 다음과 같다.

| 항목 | 설정 |
|---|---|
| 질의 빈도 | Zipf 분포 $q_i\propto 1/i$ |
| 차원 | $d\in\{64,128,256,512\}$ |
| 데이터 예산 | $[\tfrac14, 128]$에서 로그 간격으로 뽑은 $\gamma$ |
| 시드 | $(d,\gamma)$마다 세 개, 두 옵티마이저가 공유 |
| 학습 | $W_0=0$에서 전체 배치 $T=10^4$ 스텝, 상수 학습률 |
| 생략한 요소 | 모멘텀, weight decay. 극 인자는 SVD로 구한다 |

두 옵티마이저의 갱신은 GD가 $W_{t+1}=W_t+0.02\,G_t$, Muon이 $W_{t+1}=W_t+0.005\,\operatorname{Orth}(G_t)$이다. 갱신 방향 $G_t$는 손실 기울기 전체가 아니다. 저자들이 Hebbian 부분이라 부르는 항만 쓴다.

$$
G_t = \sum_i q_i\big(1-\hat p_{W_t}(i\mid i)\big)\, v_i u_i^\top
$$

부록 E.1.2는 이 항을 부록 F의 표기로 $u_i v_i^\top$라 적는다. 위 식은 본문 4.1절의 점수 표기 $s_{ij}=v_j^\top W u_i$로 옮긴 것이다. 각 항은 정답 쌍의 외적에, 그 사실을 아직 덜 맞힌 정도 $1-\hat p_{W_t}(i\mid i)$를 가중치로 곱한 것이다.

부록 식 (12)의 전체 기울기와 비교하면, 오답 후보 $j\neq i$에 확률 $\hat p_{W_t}(j\mid i)$를 곱해 빼는 항이 빠져 있다. 질의 가중치도 균등이 아니라 Zipf다. 따라서 이 실험의 갱신은 정리가 다루는 전체 기울기 첫 스텝과 같은 규칙이 아니다.

평가 방식은 다음과 같다.

- MSR은 학습 때의 $q_i$가 아니라 균등 가중치로 평가한다.
- 포화값은 시드별로 $t\ge10^3$ 구간의 중앙값을 취한 것이다.
- 섭동 강건성 $\sigma_{50}$은 학습된 $W$를 $W+\sigma\|W\|_F\xi$로 흔들었을 때 처음 복원한 사실의 절반을 잃는 상대 섭동 크기다. 여기서 $\|\xi\|_F=1$이고, 방향은 두 옵티마이저가 공유하는 16개다.
- 정확도가 0.99 미만인 용량 초과 예산은 $\sigma_{50}$ 비교에서 제외한다. 두 옵티마이저가 복원하는 사실 집합이 달라 비교할 수 없기 때문이다.

결과는 다음과 같다.

- 모든 $d$에서 $\mathcal R$은 $\gamma$와 함께 커진다. 범위는 약 0.4에서 약 1.2다.
- $\mathcal R=1$이 되는 교차점 $\gamma^*$는 $d=64,128,256,512$에서 각각 약 4.0, 4.4, 5.4, 9.9로, $d$가 커질수록 큰 예산 쪽으로 이동한다.
- 두 $\rho$는 모두 예산이 커지면 떨어진다. Muon의 $\rho$는 $\gamma=\tfrac14$에서 GD의 약 두 배였다가 $\gamma^*$를 지나면 GD 아래로 내려간다.
- $\sigma_{50}$의 순서도 뒤집힌다. 뒤집히는 위치는 $d=128, 256, 512$에서 $\gamma\approx0.5, 1.3, 11$이다. $d=64$에서는 실험한 가장 작은 예산에서 이미 GD가 더 강건하다.

MSR의 교차와 강건성의 교차는 같은 위치에서 일어나지 않는다.

**학습률 민감도.** 학습률 선택이 이 비교를 만든 것은 아닌지도 확인했다. $d=128$, $T=10^4$에서 두 예산에 대해 각 옵티마이저의 학습률을 $\tfrac14$배와 4배로 바꿨다(부록 Table 3).

| $\gamma$ | $\times\tfrac14$ (GD 0.005, Muon 0.00125) | $\times1$ (GD 0.02, Muon 0.005) | $\times4$ (GD 0.08, Muon 0.02) |
|---|---:|---:|---:|
| 16 | 1.1354 | 1.1468 | 1.1445 |
| 64 | 1.1992 | 1.2145 | 1.2138 |

표의 값은 각 조건에서의 $\mathcal R$이다. 16배 범위에서 변화 폭은 다음과 같다.

- 정확도: 1%p 미만
- $\rho$: 1% 미만
- $\mathcal R$: 최대 1.3%

정확도와 $\rho$의 변화는 두 옵티마이저 사이의 차이보다 훨씬 작다.

같은 표에서 두 예산의 정확도는 낮다. 예컨대 $\gamma=16$의 기본 학습률에서 GD는 0.1978, Muon은 0.1566이다. MSR은 정의 4.1대로 모든 사실에 대해 평균하고, 용량 초과 예산을 빼는 것은 $\sigma_{50}$ 비교뿐이다. 따라서 이런 예산의 $\rho$ 비교에는 대부분의 사실을 복원하지 못한 메모리의 마진 통계가 포함된다.

## 언어 모델 로짓의 MSR과 가중치 노이즈 강건성

**언어 모델에서 MSR을 재는 방법.** 언어 모델에서는 "사실"이 다음 토큰 예측 하나에, "경쟁 후보"가 어휘의 나머지 토큰에 대응한다. 측정 절차는 다음과 같다.

1. 학습에 쓰지 않은 DCLM 텍스트(길이 4096 시퀀스 128개)를 준비한다. 정답 토큰이 $t$이고 로짓 벡터가 $z$인 위치마다 마진을 계산한다.

$$
m_j = z_t - z_j, \qquad j \neq t \qquad (7)
$$

2. 어휘 전체 $|V|-1$개 후보에 대해 $h$와 $\kappa^2$을 정의 4.1처럼 평균과 분산으로 구한다.
3. 정답이 이미 최댓값인 위치($\min_{j\neq t}m_j>0$)만 남긴다. 그 밖의 위치는 섭동 전부터 예측이 틀렸으므로 마진이 강건성의 마진이 아니다.
4. 위치별 $h/\kappa$를 평균이 아니라 중앙값으로 요약한다. 위치에 걸친 분포가 두꺼운 꼬리를 갖기 때문이다.

이 집계 방식은 선형 메모리 쪽과 두 군데서 다르다.

- 정의 4.1은 평균 마진을 평균 분산의 제곱근으로 나누지만, 언어 모델 쪽은 위치별 비의 중앙값을 쓴다.
- 선형 메모리는 모든 사실을 평균하지만, 언어 모델 쪽은 정답을 맞힌 위치만 쓴다.

측정 대상은 (모델 크기, 예산) 셀마다 홀드아웃 DCLM 손실이 가장 낮은 체크포인트이며, 다섯 크기에 걸쳐 72개다.

**구현.** 식 (7)에서 다음 두 관계가 성립한다.

- $\operatorname{mean}_{j\neq t}m_j = z_t - \operatorname{mean}_{j\neq t}z_j$
- $\operatorname{var}_{j\neq t}m_j = \operatorname{var}_{j\neq t}z_j$

따라서 위치마다 어휘 축에 대한 로짓 합과 제곱합만 있으면 되고, 크기 $|V|$의 마진 벡터를 따로 만들 필요가 없다. 논문은 구현에 대해 어휘 축 축약을 배정밀도로 하고, 위치 축으로 나눠 계산해 마진 벡터를 만들지 않는다고 밝힌다. 아래 합·제곱합 방식은 그 조건을 만족하는 구현 하나다. 이 방식은 분산을 두 큰 수의 차로 구하므로 누적 정밀도가 결과를 좌우한다.

```python
import numpy as np

def lm_msr_positions(logits, gold):
    # logits: (P, V) 한 청크의 위치별 다음 토큰 로짓, gold: (P,) 정답 토큰 id
    z = logits.astype(np.float64)                       # 어휘 축 축약은 배정밀도
    P, V = z.shape
    zt = z[np.arange(P), gold]                          # 정답 로짓 z_t
    mean_other = (z.sum(axis=1) - zt) / (V - 1)         # mean_{j≠t} z_j
    sq_other = ((z * z).sum(axis=1) - zt * zt) / (V - 1)
    kappa = np.sqrt(sq_other - mean_other ** 2)         # κ = std_{j≠t} z_j
    h = zt - mean_other                                 # h = mean_{j≠t} (z_t - z_j)
    zmax = z.max(axis=1)
    correct = (zt == zmax) & ((z == zmax[:, None]).sum(axis=1) == 1)   # min_{j≠t} m_j > 0
    return (h / kappa)[correct]

# 모든 청크의 반환값을 이어 붙인 뒤 np.median으로 체크포인트 하나의 ρ를 얻는다.
```

**MSR 결과.** 예산 범위가 가장 넓은 30M, 60M, 100M 모델에서 결과는 다음과 같다(그림 5).

- 작은 예산에서는 Muon의 MSR이, 큰 예산에서는 AdamW의 MSR이 크다.
- 예산이 커질수록 두 MSR의 차이가 벌어진다.
- $\rho_{\mathrm{AdamW}}/\rho_{\mathrm{Muon}}$은 세 크기 모두에서 1을 넘어선다.

MSR의 교차와 미세조정의 교차가 같은 예산에서 일어날 필요는 없다. 학습–망각 트레이드오프는 사전학습 손실에도 의존하기 때문이다. 논문은 MSR이 이동의 방향을 포착한다는 수준으로 연결한다.

![30M·60M·100M 언어 모델의 사전학습 TPR별 MSR과 AdamW/Muon MSR 비](/assets/img/posts/pretraining-data-scale-reverses-the-muon-adamw-f/figure5.png){: w="800" }
_그림 5. (a) 작은 TPR에서는 Muon, 큰 TPR에서는 AdamW의 MSR이 크다. (b) $\rho_{\mathrm{AdamW}}/\rho_{\mathrm{Muon}}$은 세 크기 모두에서 예산이 커지면 1을 넘는다._

**가중치 노이즈로 본 강건성.** 출력 섭동의 대리로는 가중치 노이즈를 쓴다. 동기는 Springer et al.(2025)이다. 사전학습 가중치에 등방 가우시안 노이즈를 더하면 미세조정 뒤 망각의 주요 경향이 재현된다는 결과다. 절차는 다음과 같다.

- 각 파라미터 텐서에 등방 가우시안 노이즈를 $\|\Delta W\|_F=\delta\|W\|_F$가 되도록 더한다.
- 손실 증가량 $\Delta_{\mathrm{noise}}(\theta_{\mathrm{PT}};\delta)=\mathcal{L}_{\mathrm{PT}}(\tilde\theta_\delta)-\mathcal{L}_{\mathrm{PT}}(\theta_{\mathrm{PT}})$를 노이즈 세 번 뽑은 평균으로 잰다.

결과는 다음과 같다.

- $\delta=0.02$에서 Muon과 AdamW의 손실 증가량 차이(Muon − AdamW)는 실험한 모든 예산에서 양수이고, 예산과 함께 커진다(논문 Figure 6). 그림의 다른 $\delta$에서도 같다(논문 Figure 22).
- 다섯 크기 36개 셀 전체에서, 손실이 0.05, 0.1, 0.2 nats 오르는 섭동 크기 $\delta^*$는 모든 셀과 모든 임계값에서 AdamW가 더 크다. 중앙값 기준 1.4배다.
- $\delta=0.005$부터 0.2까지 모든 셀에서 Muon의 손실 증가가 AdamW보다 크다.
- 체크포인트 선택을 바꿔도 순서는 유지된다. 셀 최선 손실에서 0.02 nats 이내인 체크포인트 중 섭동에 가장 강한 것을 각 옵티마이저에 줘도 Muon이 20~400% 더 열화된다.

**섭동 뒤 손실 자체의 교차.** 섭동 뒤 손실은 사전학습 손실과 $\Delta_{\mathrm{noise}}$의 합이다. 그래서 작은 예산에서는 사전학습 손실이 낮은 Muon이 섭동 뒤에도 손실이 낮고, 큰 예산에서는 AdamW가 낮아진다. 이 교차 예산은 다음과 같다(논문 Table 2 왼쪽, 단위 TPR).

| 모델 크기 | $\delta=0.05$ | $\delta=0.1$ | $\delta=0.13$ | $\delta=0.2$ |
|---|---:|---:|---:|---:|
| 30M | 160 | 40 | 40 | 20 |
| 60M | 80 | 40 | 40 | 20 |
| 100M | 160 | 40 | 20 | 10 |
| 300M | 80† | 40 | 20 | 10 |
| 600M | > 20 | 20 | 10 | ≤ 5 |

표기의 의미는 다음과 같다.

- "> 20": 이 비교에 쓴 600M의 가장 큰 예산까지 Muon의 섭동 뒤 손실이 더 낮다. Table 2 캡션은 그 예산을 TPR 20으로 적는다. 600M의 사전학습 자체는 TPR 40까지 있다.
- "≤ 5": 가장 작은 예산에서 이미 AdamW가 낮다.
- †: TPR 160에서 Muon이 0.003 nats 차이로 다시 낮아진다.

교차점은 $\delta$가 클수록 작은 예산으로 이동한다. 그래서 절대값을 미세조정 교차와 비교할 수는 없고, 비교할 수 있는 것은 모델 크기에 따른 추세다. $\delta\ge0.1$에서는 미세조정 교차처럼 교차 예산이 모델 크기와 함께 커지지 않는다. $\delta=0.05$에서는 단조롭지 않다.

**MSR과 강건성의 상관.** 72개 체크포인트에서 $\rho$와 $\delta^*$의 Spearman 상관계수는 다음과 같다.

| 범위 | 상관계수 |
|---|---|
| 전체, $\Delta L=0.05$ 및 $0.1$ nats | +0.83 |
| 전체, $\Delta L=0.2$ nats | +0.84 |
| AdamW 체크포인트만 | +0.87~+0.89 |
| Muon 체크포인트만 | +0.92~+0.93 |

선형 메모리에서도 옵티마이저마다 $\sigma_{50}$과 $\rho$가 모든 차원에서 함께 움직인다. 그 관계는 $d$나 $\gamma$ 각각이 아니라 $\rho$에 대해 단조롭다. 이 결과는 MSR과 섭동 강건성 사이의 체크포인트 간 상관이며, MSR과 미세조정 망각 사이의 인과를 직접 보인 것은 아니다.

![선형 모델과 언어 모델에서 MSR 대 섭동 강건성](/assets/img/posts/pretraining-data-scale-reverses-the-muon-adamw-f/figure7.png){: w="800" }
_그림 6. (a) 선형 모델에서 복원한 사실의 절반을 잃는 섭동 크기 $\sigma_{50}$, (b) 72개 언어 모델(30M–600M)에서 홀드아웃 손실이 $\Delta L$만큼 오르는 섭동 크기 $\delta^*$를 MSR에 대해 그렸다. MSR이 높을수록 같은 손상에 더 큰 노이즈가 필요하다._

## Muon–GD 한 스텝 정리와 AdamW 미세조정 결과 사이의 간극

논문의 설명은 네 고리로 이어진다.

1. 미세조정은 출력 섭동이다.
2. 출력 섭동에 대한 강건성은 MSR로 하한이 잡힌다.
3. 선형 메모리에서 GD와 Muon의 MSR 비가 예산과 함께 커진다.
4. 언어 모델에서도 AdamW와 Muon의 MSR 비가 같은 방향으로 움직인다.

각 고리의 근거는 종류가 다르다.

- **증명된 부분은 GD 대 Muon에 한정된다.** 증명의 조건은 가우시안 등방 데이터, $\gamma\ge16$, 정확한 극 인자, 첫 스텝이다. AdamW의 한 스텝 대리 갱신은 실험 범위에서 Muon을 넘지 못했다. 저자들은 GD 비교가 언어 모델에서 보이는 AdamW–Muon의 정성적 예산 추세를 포착한다고 본다. 그 근거는 4.3절의 언어 모델 측정이다.
- **다스텝 결과와 언어 모델 연결은 실험이다.** 다스텝 결과는 Hebbian 갱신을 쓴 시뮬레이션이다. 언어 모델 쪽 연결은 MSR 비의 방향 일치와 섭동 강건성과의 상관이다.
- **모델 크기 추세는 MSR 이론 밖에 있다.** 교차 TPR이 모델 크기에 따라 이동하는 현상에 대해 논문이 내놓는 설명은 3절의 가설이다. TPR 40에서 측정한 사전학습 손실 격차의 축소와 망각 격차의 확대다. 선형 메모리에서는 다스텝 교차점 $\gamma^*$가 오히려 $d$와 함께 커진다. 이 모형의 $d$ 방향 결과를 언어 모델의 크기 추세에 그대로 대응시키면 방향이 맞지 않는다고 해석할 수 있으므로, 선형 모형이 설명하는 대상은 예산 방향의 추세로 보는 편이 안전하다.

실험 범위에도 한계가 있다.

- 가장 큰 모델은 600M이고, 그 크기의 사전학습·미세조정 실험은 TPR 40까지다.
- 미세조정은 네 데이터셋에서 각각 20M 토큰이다.
- 저자들은 모든 미세조정 분포에서 이 역전을 기대하지는 않는다. 사전학습 데이터와 가까운 데이터로 미세조정하는 것은 사실상 사전학습을 이어 가는 것이기 때문이다. 실험한 수학, 지시 따르기, 음악 데이터셋에서는 경향이 넓게 성립했다.
- 저자들은 교차 예산이 모델 크기와 함께 줄어든다는 결과를, 규모를 키워도 문제가 남을 것이라는 시사로 읽는다.

결론 절의 더 넓은 주장도 근거의 범위와 함께 읽어야 한다. 저자들은 이론이 다음을 시사한다고 쓴다. MSR로 잰 강건성은 미세조정이나 특정 섭동, 구조, 매개변수화에 국한되지 않는 체크포인트의 근본적 성질이며, 따라서 출력 분포를 바꾸는 어떤 갱신에도 적용될 것이다. 반면 이 연구에서 검증한 섭동은 로짓과 가중치에 가한 등방 가우시안 노이즈와 네 데이터셋 미세조정이다.

저자들은 또 사전학습이 사전학습 손실 이외의 성질을 명시적으로 최적화해야 한다고 제안한다. MSR이 적응성을 겨냥한 목적함수의 후보가 될 수 있다는 것이다. 이 제안은 연구 범위 밖이라고 저자들 스스로 밝힌다.

결과에서 직접 따라 나오는 판단은 더 좁다. 미세조정할 모델의 사전학습 옵티마이저를 사전학습 손실 비교만으로 고르면 이 연구가 관찰한 역전을 놓칠 수 있다. 모델 크기에 비해 토큰을 많이 쓰는 예산일수록 AdamW로 사전학습한 기본 모델이 같은 학습량에서 덜 잊을 수 있다. 다만 교차점은 데이터셋, 모델 크기, 망각 규제 여부에 따라 TPR 5에서 640 사이로 넓게 달라졌다. 이 결과를 다른 조건에 옮길 때는 그 조건의 학습–망각 프런티어를 따로 재 보는 것이 안전하다.
