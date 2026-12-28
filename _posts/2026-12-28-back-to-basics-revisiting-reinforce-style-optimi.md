---
title: "Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/back-to-basics-revisiting-reinforce-style-optimi/
categories:
  - AI
  - Paper Review
tags: [paper-review, rlhf, reinforcement-learning, alignment, llm]
description: "PPO의 구성 요소가 사전학습된 LLM의 RLHF에도 필요한지 하나씩 제거해 확인하고, 완성문 전체를 한 번의 행동으로 보는 REINFORCE와 RLOO를 대안으로 제시한 논문을 정리한다."
related: [proximal-policy-optimization-algorithms, direct-preference-optimization-your-language-mod, training-language-models-to-follow-instructions, math-policy-gradient]
paper:
  authors: "Arash Ahmadian, Chris Cremer, Matthias Gallé, Marzieh Fadaee, Julia Kreutzer, Olivier Pietquin, Ahmet Üstün, Sara Hooker"
  venue: "ACL 2024"
  institutions: ["Cohere For AI", "Cohere"]
  arxiv: "https://arxiv.org/abs/2402.14740"
---

RLHF(Reinforcement Learning from Human Feedback)의 강화학습 단계에는 [PPO(Proximal Policy Optimization)](/posts/proximal-policy-optimization-algorithms/)가 표준처럼 쓰여 왔다. 이 논문은 PPO의 구성 요소가 사전학습된 LLM을 미세조정하는 조건에서도 필요한지 하나씩 제거하며 확인하고, 완성문 전체를 한 번의 행동으로 보는 REINFORCE와 그 다중 샘플 확장인 RLOO(REINFORCE Leave-One-Out)를 대안으로 제시한다. 실험은 TL;DR Summarize와 Anthropic-HH에서 학습한 Pythia-6.9B, Anthropic-HH에서 학습한 Llama-7B의 세 조합으로 이뤄졌다. 세 조합 모두에서 RLOO는 PPO와 DPO, 그리고 같은 샘플 수를 쓰는 RAFT보다 높은 시뮬레이션 승률을 기록했다.

## 네 벌의 모델을 올리는 PPO와 완성문 끝에서만 나오는 보상

RLHF는 세 단계로 이뤄진다. 지도 미세조정(SFT)으로 초기 정책을 만들고, 선호 쌍으로 보상 모델 $r_\phi(x,y)$를 이진 분류기로 학습한 뒤, 그 점수를 온라인 피드백으로 써서 정책 $\pi_\theta$를 최적화한다. 마지막 단계의 목적함수는 다음과 같다.

$$
\max_{\pi_\theta}\;\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}\left[r_\phi(x,y)-\beta D_{\mathrm{KL}}\left(\pi_\theta(\cdot\mid x)\,\Vert\,\pi_{\mathrm{ref}}(\cdot\mid x)\right)\right]\tag{2}
$$

$x$는 프롬프트, $y$는 완성문, $\pi_{\mathrm{ref}}$는 학습 전의 기준 정책이다. $\beta$는 정책이 기준에서 얼마나 멀어질 수 있는지를 조절한다. 이 항을 빼고 보상만 최적화하면 생성문의 일관성이 떨어진다고 논문은 설명한다. KL은 $y\sim\pi_\theta$에 대한 로그비의 기댓값이므로 보상과 같은 기댓값 안에 넣을 수 있고, 완성문 하나의 보상은 다음 스칼라가 된다.

$$
R(x,y)=r_\phi(x,y)-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\tag{3}
$$

PPO는 이 문제를 토큰 단위로 나눈다. 토큰 $y_t$가 행동, 프롬프트와 그때까지의 토큰을 묶은 $s_t=\lbrace y_{\lt t},x\rbrace$가 상태이며 할인율 $\gamma$는 1이다. 보상은 $R(x,y)=\sum_{t=1}^{T}R_t(x,y_t)$(식 4)로 분해되는데, 보상 모델 점수는 `<EOS>` 토큰에만 붙고 나머지 토큰에는 KL 성분만 남는다. 정책은 클리핑된 목적함수로 갱신한다.

$$
\min\left(f(y_t\mid s_t)\hat{A}_\lambda(y_t,s_t),\;\operatorname{clip}_{1-\epsilon}^{1+\epsilon}\left(f(y_t\mid s_t)\right)\hat{A}_\lambda(y_t,s_t)\right),\quad f(y_t\mid s_t)=\frac{\pi_\theta(y_t\mid s_t)}{\pi_{\mathrm{old}}(y_t\mid s_t)}\tag{5}
$$

$\pi_{\mathrm{old}}$는 이전 시점의 정책으로 $\pi_{\mathrm{ref}}$와 다르다. $f$는 샘플을 만든 정책과 현재 정책의 차이를 보정하고, $\epsilon$은 그 비율이 1에서 멀어졌을 때 큰 갱신을 막는다. $\hat{A}_\lambda$는 GAE(Generalized Advantage Estimation)로 추정한 어드밴티지(advantage)이며, 이를 계산하려면 상태 가치를 예측하는 critic이 필요하다.

그 결과 PPO는 생성 모델, 기준 모델, critic, 보상 모델까지 최대 네 벌을 동시에 올리고 생성 모델과 critic을 번갈아 학습한다. [DPO](/posts/direct-preference-optimization-your-language-mod/), IPO, RAFT 같은 후속 방법은 강화학습 요소를 제거해 이 부담을 피했다. 이 논문은 강화학습 틀을 유지하면서 PPO의 장치 중 무엇이 불필요한지를 묻는다.

## 상위 16개 토큰에 몰린 확률 질량

critic과 클리핑은 그래디언트 추정량의 분산이 크고 정책이 급격히 바뀌는 환경을 전제로 한다. REINFORCE가 자연어처럼 행동 공간이 큰 문제에서 실패한다는 선행 결과도 많다. 논문은 그 결과들이 무작위 초기화나 약한 초기화에서 출발한 학습이었다는 점을 지적한다. RLHF의 정책은 이미 사전학습과 SFT를 거쳤으므로, 어휘 전체가 행동 후보라도 실제로 생성될 법한 토큰은 소수라는 주장이다.

부록 A는 HH 실험에 쓴 Llama SFT 모델의 출력 분포로 이를 확인한다. 첫 토큰이 생성된 뒤에는 매 스텝 확률 질량의 약 60%가 가장 유력한 토큰 하나에 놓이고, 상위 16개 토큰을 합치면 약 90%를 넘는다. 어휘 크기는 32k다. 균등분포의 엔트로피로 나눈 정규화 엔트로피 $\hat{H}(X)=H(X)/H_{\max}(X)$도 첫 토큰 직후 가장 크게 떨어지고 이후 낮은 값을 유지한다.

![생성 스텝별 정규화 엔트로피와 상위 토큰의 누적 확률 질량](/assets/img/posts/back-to-basics-revisiting-reinforce-style-optimi/figure7.png){: w="700" }
_그림 1. (논문 Figure 7) 왼쪽은 정규화 엔트로피, 오른쪽은 상위 1·16·32·64개 토큰의 확률 질량이다. 첫 토큰이 생성된 직후 분포가 급격히 좁아진다._

이 그림이 재는 것은 출력 분포의 집중도이며 그래디언트 분산 자체는 아니다. 분산을 줄이는 장치가 실제로 이득인지는 PPO의 설정을 바꾼 학습 곡선에서 드러난다.

## λ=1.0에서 가장 높았던 보상과 5% 미만으로 작동한 클리핑

GAE의 $\lambda\in[0,1]$은 편향과 분산을 맞바꾸는 값이다. $\lambda$가 작을수록 학습된 가치 함수의 예측에 더 기대므로(bootstrapping) 분산이 줄지만, 가치 함수의 오차가 편향으로 들어온다. $\lambda=1$이면 어드밴티지는 토큰 $t$ 이후에 실제로 받은 보상의 합에서 학습된 기준선을 뺀 값이 되고, 논문은 이 추정량을 쓰는 방법을 Vanilla PG(Policy Gradient)라고 부른다.

Llama-7B와 HH 데이터셋에서 $\lambda$를 1.0, 0.95, 0.5, 0.0으로 바꾸자 $\lambda$가 작아질수록 보상이 단조롭게 낮아졌다. 분산을 가장 많이 허용하고 편향이 없는 $\lambda=1.0$이 가장 좋았으므로, 이 조건에서는 편향을 들여 분산을 줄이는 교환이 손해였다.

클리핑도 비슷하다. 모든 데이터셋과 기본 모델 조합에서 손실이 실제로 클리핑된 비율은 배치당 평균 5% 미만이었다. 정책이 한 번의 갱신에서 조금씩만 바뀌어 온폴리시(on-policy)에 가까운 상태가 유지된다는 뜻이다. $\lambda=1$로 두고 클리핑을 끈 다음 비율 $\pi_\theta/\pi_{\mathrm{old}}$까지 제거하면 PPO 손실은 Vanilla PG로 환원되는데, 학습 보상은 떨어지지 않았고 클리핑 제거로 약간 올랐다. 이 실험에서는 가치 네트워크의 클리핑도 함께 껐다.

![λ 값과 클리핑·비율 제거에 따른 PPO 학습 보상 곡선](/assets/img/posts/back-to-basics-revisiting-reinforce-style-optimi/figure1.png){: w="700" }
_그림 2. (논문 Figure 1) Llama-7B, HH 데이터셋. 왼쪽은 λ를 바꾼 결과, 오른쪽은 λ=1.0에서 클리핑과 확률 비율을 차례로 제거한 결과다._

## 완성문 전체를 한 번의 행동으로 볼 때 사라지는 critic

토큰 단위 모델링에서 상태 전이는 결정적이다. 현재 문맥에 토큰을 붙이면 다음 문맥이 확률 1로 정해진다. 보상 모델의 점수도 완성문이 끝나야 나온다. 논문은 이 두 조건에서 문제를 프롬프트라는 초기 상태와 종료 상태만 있는 밴딧(bandit) 문제로 줄일 수 있다고 본다. 행동은 완성문 $y$ 하나이고, REINFORCE 추정량을 그대로 적용할 수 있다. 논문은 $R(x,y)$와 $R(y,x)$를 섞어 쓰는데 여기서는 앞의 순서로 통일한다.

$$
\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}\left[R(x,y)\nabla_\theta\log\pi_\theta(y\mid x)\right]\tag{6}
$$

$R$은 완성문별 가중치로 작용한다. 값이 클수록 그 완성문의 로그확률을 더 많이 올리고, 음수면 내린다. 식 (3)의 $R$에도 $\theta$가 들어 있지만 $R$ 쪽으로 그래디언트를 흘릴 필요는 없다. 식 (2)를 직접 미분하면 추가되는 항은 $-\beta\,\mathbb{E}_y[\nabla_\theta\log\pi_\theta(y\mid x)]$인데, $\sum_y\nabla_\theta\pi_\theta(y\mid x)=\nabla_\theta 1=0$이라 기댓값이 0이다.

Vanilla PG와의 차이는 토큰별 보상을 풀어쓰면 분명해진다. 자기회귀 분해 $\log\pi(y\mid x)=\sum_t\log\pi(y_t\mid s_t)$와 $\gamma=1$을 식 (3), (4)에 적용하면 토큰 $t$ 이후의 보상 합은 다음과 같다.

$$
\sum_{i=t}^{T}R_i(x,y_i)=r_\phi(x,y)-\beta\sum_{i=t}^{T}\log\frac{\pi_\theta(y_i\mid s_i)}{\pi_{\mathrm{ref}}(y_i\mid s_i)}
$$

보상 모델의 점수 $r_\phi(x,y)$는 모든 $t$에 똑같이 들어간다. 토큰 단위로 나눠서 달라지는 것은 $t$ 이전의 KL 항이 빠진다는 점과 기준선이 상태 $s_t$마다 학습된다는 점이다. 어느 토큰이 좋은 점수에 기여했는지에 대한 새 정보는 보상에서 오지 않는다. 부분 완성문을 모델링할 필요가 없다는 논문의 주장은 이 구조와 맞물린다.

REINFORCE의 분산은 기준선 $b$를 빼서 줄인다.

$$
\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}\left[(R(x,y)-b)\nabla_\theta\log\pi_\theta(y\mid x)\right],\qquad b_{\mathrm{MA}}=\frac{1}{S}\sum_s R(x^s,y^s)\tag{7, 8}
$$

$b$가 해당 $y$에 의존하지 않으면 $\mathbb{E}_y[b\,\nabla_\theta\log\pi_\theta(y\mid x)]=0$이므로 추정량은 편향되지 않는다. $b_{\mathrm{MA}}$는 학습 스텝 $S$에 걸친 보상의 이동 평균이라 추가 파라미터가 없다. 기준선용 네트워크가 사라져 PPO나 Vanilla PG보다 모델을 한 벌 적게 올린다. 다만 $b_{\mathrm{MA}}$는 프롬프트를 구분하지 않는다. 원래 높은 점수가 나오기 쉬운 프롬프트에서는 평범한 완성문도 양의 가중치를 받을 수 있다.

## 나머지 k−1개 샘플로 만드는 RLOO 기준선

RLOO는 프롬프트마다 완성문 $k$개를 뽑고, 각 완성문의 기준선으로 나머지 $k-1$개의 평균 보상을 쓴다.

$$
\frac{1}{k}\sum_{i=1}^{k}\left[R(x,y_{(i)})-\frac{1}{k-1}\sum_{j\ne i}R(x,y_{(j)})\right]\nabla_\theta\log\pi_\theta(y_{(i)}\mid x),\quad y_{(1)},\dots,y_{(k)}\overset{\mathrm{i.i.d.}}{\sim}\pi_\theta(\cdot\mid x)
$$

괄호 안의 두 번째 항은 그 프롬프트에서 현재 정책이 기대할 수 있는 보상의 비편향 추정치로, 파라미터 없는 가치 함수 역할을 한다. 바깥의 $1/k$ 평균은 $k$개 그래디언트를 모아 분산을 한 번 더 줄인다. 기준선이 $y_{(i)}$를 제외하고 계산되고 샘플들이 서로 독립이므로 앞 절의 비편향 조건도 만족한다. 대신 학습 중 샘플링 시간이 $k$에 따라 늘어난다.

프롬프트 하나에 대한 계산을 순서대로 쓰면 다음과 같다.

```text
입력: 프롬프트 x, 정책 π_θ, 기준 정책 π_ref, 보상 모델 r_φ, 계수 β, 샘플 수 k ≥ 2

1. y[1..k] ~ π_θ(·|x)                               # 서로 독립으로 샘플링
2. logp[i]     = Σ_t log π_θ(y[i]_t | s_t)          # 완성문당 스칼라, 그래디언트 유지
   logp_ref[i] = Σ_t log π_ref(y[i]_t | s_t)
3. R[i] = r_φ(x, y[i]) − β (logp[i] − logp_ref[i])  # 식 (3), 상수로 취급
4. b[i] = (Σ_j R[j] − R[i]) / (k − 1)               # 자기 자신을 제외한 평균
5. loss = −(1/k) Σ_i (R[i] − b[i]) · logp[i]
```

구현에서 확인할 지점은 세 가지다.

- **기준선에 자기 자신을 넣지 않는다.** 전체 평균 $\bar{R}$를 빼면 $R_i-\bar{R}=\frac{k-1}{k}(R_i-b_i)$가 된다. 방향은 같지만 크기가 줄고, $k=2$에서는 절반이 되어 학습률의 의미가 달라진다.
- **샘플과 정책의 시점 차이를 작게 유지한다.** 논문은 모든 알고리즘에서 배치마다 그래디언트 스텝을 2번 밟는다. 두 번째 스텝의 샘플은 갱신 전 정책이 만든 것이고 RLOO에는 이를 보정할 비율 항이 없으므로, 정책이 천천히 변한다는 앞의 관찰에 기대게 된다.
- **`<EOS>`까지 생성되게 한다.** 보상은 끝까지 생성된 완성문에 매겨진다. 논문은 `<EOS>` 없는 생성을 줄이려고 TL;DR에서 448토큰, HH에서 348토큰을 넘는 프롬프트를 제외했다.

$k=2$에서는 대조 손실과의 관계가 보인다. 두 샘플 중 보상이 높은 쪽을 $y_+$, 낮은 쪽을 $y_-$라 하면 두 항의 가중치가 부호만 다르고 크기가 같아 하나로 묶인다.

$$
\mathcal{L}_{\mathrm{RLOO}}^{k=2}=\frac{R(x,y_+)-R(x,y_-)}{2}\left(-\log\pi(y_+\mid x)+\log\pi(y_-\mid x)\right)\tag{11}
$$

괄호 안은 반복 미세조정 계열이 쓰는 대조 손실과 같은 형태다. RLOO는 여기에 보상 차이를 곱하므로 두 완성문의 점수가 비슷하면 거의 갱신하지 않는다.

RAFT(Reward rAnked FineTuning)는 같은 $k$개 샘플을 다르게 쓴다. 보상이 가장 높은 완성문 하나에만 교차 엔트로피를 적용하고 나머지는 버린다. 1등이 2등을 얼마나 앞섰는지, 나머지가 얼마나 나빴는지는 손실에 반영되지 않는다.

## TL;DR과 Anthropic-HH에서 갈린 보상과 승률

학습 데이터는 TL;DR Summarize가 11만 6천 개의 사람 작성 지시문과 9만 3천 개의 선호 쌍, 전처리된 Anthropic-HH가 11만 2천 개의 선호 쌍이다. 보상 모델과 정책은 모두 해당 SFT 체크포인트에서 초기화했고, 같은 데이터셋·모델 조합에서는 모든 방법이 같은 보상 모델을 쓴다. 학습률은 $1\times10^{-6}$으로 고정하고 전체 스텝의 3%를 선형 워밍업에 썼다.

| 조합 | 학습 길이 | rollout / step 배치 | β |
|---|---|---|---:|
| TL;DR, Pythia-6.9B | 600스텝 | 512 / 256 | 0.03 |
| HH, Pythia-6.9B | 393스텝 | 512 / 256 | 0.10 |
| HH, Llama-7B | 2에폭 | 2048 / 2048 | 0.10 |

테스트 보상은 세 조합 모두에서 학습 내내 RLOO가 가장 높고 PPO가 가장 낮았다. 논문은 완성문 단위 방법인 RLOO와 이동 평균 기준선 REINFORCE가 토큰 단위 방법인 Vanilla PG와 PPO를 일관되게 앞섰다고 정리한다. TL;DR과 HH (Llama)의 곡선은 이 서술과 맞지만, HH (Pythia)에서는 300스텝과 350스텝에서 Vanilla PG가 REINFORCE보다 높고 마지막 지점에서는 둘이 거의 겹친다.

![세 데이터셋·모델 조합의 학습 중 테스트 보상](/assets/img/posts/back-to-basics-revisiting-reinforce-style-optimi/figure2.png){: w="700" }
_그림 3. (논문 Figure 2) 완성문 단위 방법과 토큰 단위 방법의 테스트 보상 비교. RLOO와 RAFT는 k=2다._

승률은 테스트 샘플 1000개에서 GPT-4를 평가자로 써서 측정했다. 비교 대상이 TL;DR은 기준 SFT 완성문, HH는 데이터셋의 선호 완성문이므로 TL;DR과 HH의 승률을 직접 비교할 수는 없다. 값은 테스트 보상이 가장 높은 체크포인트의 결과다.

| 방법 | TL;DR | HH (Pythia) | HH (Llama) |
|---|---:|---:|---:|
| RLOO (k=4) | 77.9 | 43.7 | 64.1 |
| RAFT (k=4) | 73.2 | 42.1 | 63.3 |
| RLOO (k=2) | 74.2 | 47.6 | 62.2 |
| RAFT (k=2) | 72.1 | 37.7 | 58.4 |
| REINFORCE w/ baseline | 70.7 | 37.9 | 55.3 |
| Vanilla PG | 70.4 | 36.4 | 52.3 |
| PPO | 67.6 | 29.2 | 32.0 |
| DPO | 66.6 | 39.0 | 61.9 |

_논문 Table 1. 시뮬레이션 승률(%)_

같은 $k$에서 RLOO는 세 열 모두 RAFT보다 높다. 세 조합의 평균은 $k=2$에서 61.3 대 56.1, $k=4$에서 61.9 대 59.5다.

RLOO($k=2$)를 샘플을 두 배 쓰는 RAFT($k=4$)와 견주면 기본 모델에 따라 결과가 갈린다. Pythia를 쓴 두 조합에서는 같은 스텝의 테스트 보상이 비슷하거나 RLOO가 더 높고, 승률도 RLOO가 앞선다. HH (Llama)에서는 학습 대부분의 구간에서 RAFT($k=4$)의 보상이 더 높고 승률도 62.2 대 63.3으로 RAFT가 앞선다. 스텝이 아니라 총 온라인 샘플 수를 기준으로 그린 논문 Figure 4에서는 세 조합 모두 RLOO의 보상이 대체로 높다.

![k=2와 k=4에서 RLOO와 RAFT의 테스트 보상](/assets/img/posts/back-to-basics-revisiting-reinforce-style-optimi/figure3.png){: w="700" }
_그림 4. (논문 Figure 3) 프롬프트당 샘플 수를 맞춘 비교와 RLOO k=2 대 RAFT k=4의 교차 비교를 함께 볼 수 있다._

완성문 단위 모델링의 효과는 REINFORCE와 Vanilla PG의 비교에서 읽는다. TL;DR은 70.7 대 70.4, HH (Pythia)는 37.9 대 36.4로 논문도 동등한 수준으로 평가하고, HH (Llama)에서는 55.3 대 52.3으로 REINFORCE가 높다. 표에 시드 간 편차가 없어 작은 차이를 우열로 보기는 어렵다. 이 표가 보여주는 것은 세 조합 모두에서 학습된 기준선을 없앤 쪽의 승률이 더 낮게 나오지 않았다는 사실까지다.

표에는 주장의 범위를 좁히는 값도 있다.

- 샘플을 하나만 쓰는 REINFORCE는 HH에서 DPO보다 낮다. Pythia는 37.9 대 39.0, Llama는 55.3 대 61.9다. DPO를 세 조합 모두에서 앞선 REINFORCE 계열 방법은 RLOO이며, HH (Llama)의 $k=2$에서는 62.2 대 61.9로 차이가 작다.
- $k$를 늘린다고 승률이 항상 오르지는 않는다. HH (Pythia)에서 RLOO는 $k=2$가 47.6, $k=4$가 43.7이다.
- 논문 서론은 Vanilla PG가 PPO를 3.2%에서 20.3% 앞선다고 적지만, 표의 TL;DR 값은 67.6과 70.4로 차이가 2.8%p다. 상한인 20.3%p는 HH (Llama)의 32.0과 52.3에서 나온다.

## 16.5토큰의 PPO와 104.4토큰의 DPO

보상을 높이는 과정에서 유창성과 다양성이 희생되는 현상을 정렬 비용(alignment tax)이라 부른다. 논문은 HH로 학습한 Llama 계열 모델에서 이를 측정했다. PPL은 테스트 세트의 선호 완성문으로 잰 perplexity, Diversity는 평균 n-gram 다양성이다.

| 방법 | 길이 | PPL | Diversity-1 | Diversity-2 | 보상 분산 |
|---|---:|---:|---:|---:|---:|
| RLOO (k=4) | 60.6 | 27.6 | 0.10 | 0.43 | 3.1 |
| RAFT (k=4) | 62.4 | 30.1 | 0.10 | 0.43 | 3.2 |
| RLOO (k=2) | 58.6 | 29.2 | 0.11 | 0.44 | 3.0 |
| RAFT (k=2) | 52.8 | 28.9 | 0.12 | 0.47 | 3.1 |
| REINFORCE w/ baseline | 47.2 | 27.2 | 0.13 | 0.50 | 2.7 |
| Vanilla PG | 39.1 | 39.0 | 0.15 | 0.54 | 3.7 |
| PPO | 16.5 | 40.4 | 0.34 | 0.60 | 2.3 |
| DPO | 104.4 | 33.8 | 0.08 | 0.39 | N/A |

_논문 Table 2. Anthropic-HH, Llama 기반 모델_

PPL은 RLOO, RAFT, REINFORCE가 27.2에서 30.1 사이이고 Vanilla PG와 PPO는 39.0과 40.4다. DPO는 33.8로 그 중간에 있다. 테스트 보상이 더 높았던 RLOO와 REINFORCE가 토큰 단위 방법보다 PPL도 낮았으므로, 이 비교에서는 보상을 더 올린 만큼 유창성을 잃는 관계가 나타나지 않는다. 표에 SFT 모델의 값은 없어 학습 전과 비교한 변화까지는 알 수 없다.

다양성은 길이와 함께 읽어야 한다. PPO의 Diversity-1이 0.34로 가장 높지만 평균 길이가 16.5토큰이고, 가장 긴 DPO는 0.08로 가장 낮다. 논문도 다양성 차이를 생성 길이의 차이와 연결한다. 승률에도 같은 주의가 필요하다. HH 평가 프롬프트는 GPT-4에게 어느 응답이 더 도움이 되는지를 묻는데, PPO가 HH (Llama)에서 기록한 낮은 승률에 짧은 응답이 얼마나 기여했는지는 이 표만으로 분리되지 않는다.

보상 분산은 안전성처럼 낮은 보상의 샘플 하나가 위험한 용도에서 의미가 있다. REINFORCE는 2.7로 Vanilla PG의 3.7보다 약 27% 낮다. 가장 낮은 값은 PPO의 2.3이지만, PPO는 같은 조합에서 테스트 보상도 가장 낮았다. 같은 $k$에서 RLOO와 RAFT의 차이는 0.1에 그친다($k=4$에서 3.1과 3.2).

## 보상 순위가 뒤집힐 때 RAFT가 더 크게 흔들리는 이유

RAFT는 $k$개 중 보상이 가장 높은 샘플 하나로만 학습하므로, 그 샘플을 고르는 순위가 부정확해지면 학습이 크게 방해받을 수 있다. 논문은 순위를 교란하는 두 요인을 넣어 이 취약성을 RLOO와 비교했다.

첫째는 KL 계수 $\beta$다. $\beta$가 커지면 $R(x,y)$에서 KL 항의 비중이 늘어 $k$개 샘플의 순위가 어긋날 가능성이 커진다. HH, Pythia, $k=2$ 조건에서 $\beta=0.1$이면 두 방법의 KL 거리는 같은 수준으로 수렴하고 보상은 RLOO가 높았다. $\beta$가 0.25, 0.5, 1.0일 때 RAFT는 같은 $\beta$의 RLOO보다 보상이 낮고 기준 정책에서도 더 멀리 벗어났다. 규제를 강하게 걸었을 때 RAFT의 KL이 RLOO보다 커진 점은 손실의 형태로 해석할 수 있다. RAFT에서 KL 페널티는 어떤 샘플을 고를지에만 관여하고, 고른 샘플의 확률은 페널티 크기와 무관하게 올린다. RLOO에서는 페널티가 가중치의 크기와 부호에 직접 들어간다.

![β에 따른 RLOO와 RAFT의 보상과 KL 거리](/assets/img/posts/back-to-basics-revisiting-reinforce-style-optimi/figure5.png){: w="700" }
_그림 5. (논문 Figure 5) HH, Pythia, k=2. 왼쪽은 보상, 오른쪽은 기준 정책과의 KL 거리이며 실선이 RLOO, 점선이 RAFT다. 곡선은 지수 평활됐다._

둘째는 보상 노이즈다. 보상 모델의 출력 로짓에 $\epsilon\sim\mathcal{N}(0,\sigma^2)$를 더해 $r_\sigma(x,y)=r(x,y)+\epsilon$으로 학습하고, 노이즈를 더하지 않은 원래 보상이 얼마나 떨어지는지 측정했다. 두 방법 모두 보상이 줄었지만 $\sigma=3.0$과 $5.0$에서 RAFT의 하락이 훨씬 컸다. 논문은 노이즈가 상대 순위를 바꾸기 때문이라고 설명한다.

RLOO가 덜 흔들린 이유는 추정량의 식에서 짐작할 수 있다. 논문은 노이즈가 완성문 사이에 독립인지 명시하지 않는데, 완성문마다 내용과 무관하게 독립으로 뽑힌다고 가정하면 평균이 0이므로 RLOO 식에서 노이즈 항의 기댓값은 0이다. 이 가정 아래에서는 그래디언트의 분산이 늘어도 기대 방향이 유지된다. RAFT의 최댓값 선택에는 이런 상쇄가 없다.

![보상 노이즈 크기에 따른 RLOO와 RAFT의 보상 하락](/assets/img/posts/back-to-basics-revisiting-reinforce-style-optimi/figure6.png){: w="600" }
_그림 6. (논문 Figure 6) σ가 1.0, 3.0, 5.0일 때 원래 보상의 하락폭. 실선이 RLOO, 점선이 RAFT이며 곡선은 지수 평활됐다._

## 7B급 모델과 GPT-4 평가자가 정하는 적용 범위

저자들은 보상 모델 과최적화를 다루지 않았다고 밝힌다. 프록시 보상의 최적화 경로가 실제 목표와 갈라지는 문제이므로, 보상을 더 잘 올리는 방법일수록 확인할 필요가 크다. 승률은 LLM으로 시뮬레이션한 값이며 최종적인 사람 평가와의 상관은 측정하지 않았다. 토큰별 중간 보상이 있는 설정에서 leave-one-out 기준선이 어떻게 작동하는지, ROUGE나 BLEU 같은 다른 보상을 쓰면 어떻게 되는지도 남은 과제다.

PPO와의 격차를 읽을 때는 조율 범위도 고려해야 한다. 학습률은 RAFT와 RLOO에서 $\lbrace 1\times10^{-6},1\times10^{-5},2\times10^{-5}\rbrace$, PPO와 Vanilla PG에서 $\lbrace 1\times10^{-6},1\times10^{-5}\rbrace$를 탐색했고, 부록의 학습 설정에는 승률 표의 PPO가 쓴 $\lambda$와 $\epsilon$이 따로 적혀 있지 않다. $\lambda=1.0$에서 클리핑과 비율을 제거한 효과가 작았던 점에 비추면, 승률 표에서 PPO와 Vanilla PG가 벌어진 원인은 클리핑보다 어드밴티지 추정 쪽일 가능성이 있으나 이 표만으로는 확정할 수 없다.

논문의 논거는 세 가지 조건에 기댄다. 정책이 강한 SFT 모델에서 출발하고, 보상이 완성문 단위로만 주어지며, 갱신이 작아 온폴리시에 가깝다는 점이다. 실험은 이 조건 안에서 Pythia-6.9B와 Llama-7B, 요약과 대화 과제로 이뤄졌고, 조건을 하나씩 벗어났을 때 결론이 유지되는지는 측정하지 않았다. 따라서 세 조건은 방법의 필요조건이라기보다 결과가 확인된 범위에 가깝다. 중간 단계마다 의미 있는 보상이 주어지거나 한 배치를 여러 번 재사용해 정책이 샘플에서 멀어지는 학습에서도 토큰 단위 가치 추정과 비율 보정이 불필요한지는 별도로 확인해야 한다. 논문과 조건이 비슷한 RLHF라면 critic 대신 프롬프트당 샘플을 늘리는 선택이 가능하며, 그 대가는 학습 중 샘플링 시간이다.
