---
title: "Mastering Atari with Discrete World Models"
seo_title: "DreamerV2 논문 리뷰: 이산 잠재 월드 모델로 푼 아타리"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/mastering-atari-with-discrete-world-models/
categories:
  - AI
  - Paper Review
tags: [paper-review, reinforcement-learning, world-model, dreamer, atari]
description: "DreamerV2는 범주형 잠재 변수와 KL balancing으로 세계 모델을 학습하고, 정책은 잠재 공간에서 상상한 궤적만으로 학습한다. 손실 설계와 구현 주의점, Atari 55개 게임의 집계 결과와 게임별 예외를 정리했다."
related: [mastering-diverse-control-tasks-through-world-mo, training-agents-inside-of-scalable-world-models, td-mpc2-scalable-robust-world-models-for-continu, diffusion-for-world-modeling-visual-details-matt, neural-discrete-representation-learning]
paper:
  authors: "Danijar Hafner, Timothy Lillicrap, Mohammad Norouzi, Jimmy Ba"
  venue: "ICLR 2021"
  presentation: "Poster"
  institutions: ["Google Research", "DeepMind", "University of Toronto"]
  notable_authors: ["Jimmy Ba", "Timothy Lillicrap", "Mohammad Norouzi"]
  url: "https://danijar.com/dreamerv2"
  arxiv: "https://arxiv.org/abs/2010.02193"
---

DreamerV2는 이미지에서 세계 모델(world model)을 학습하고, 정책은 그 모델의 잠재 공간(latent space)에서 상상한 궤적만으로 학습하는 강화학습 에이전트다. 전신인 DreamerV1의 Gaussian 잠재 변수를 범주형(categorical) 변수로 바꾸고, KL 손실이 prior와 posterior에 보내는 gradient의 비중을 다르게 잡았다. Atari 55개 게임을 sticky actions 설정으로 200M 스텝 학습했을 때, 전문 게이머 점수로 정규화한 뒤 게임별 중앙값을 취한 Gamer Median은 2.15로, 같은 조건의 Rainbow 1.47과 IQN 1.29보다 높았다.

## SimPLe의 픽셀 예측과 MuZero의 탐색 비용 사이

세계 모델은 환경에 대한 지식을 예측 모델로 명시하고, 실제 환경 대신 그 모델 안에서 행동의 결과를 예측하게 한다. 입력이 고차원 이미지일 때는 픽셀 대신 압축된 잠재 상태를 예측하는 잠재 동역학 모델(latent dynamics model)이 쓰인다. 이미지를 생성하지 않으므로 메모리 사용량이 작고, GPU 한 장에서 수천 개의 예측을 병렬로 돌릴 수 있다. DreamerV1은 이 방식으로 이미지 기반 연속 제어 과제를 풀었지만, Atari에서 세계 모델은 경쟁력 있는 model-free 알고리즘을 따라잡을 만큼 정확하지 못했다.

Atari에 적용된 모델 기반 접근으로 논문이 자세히 비교하는 것은 두 가지다. SimPLe는 직전 네 프레임에서 다음 프레임을 픽셀 공간에서 예측하고, 그 예측으로 PPO 에이전트를 학습한다. 평가는 더 쉬운 36개 게임에서 더 적은 스텝으로 이루어졌고, SimPLe 저자들은 추가 학습의 효과가 줄어든다고 보고했다. MuZero는 보상과 가치 같은 과제별 정보만 예측하는 시퀀스 모델을 몬테카를로 트리 탐색(MCTS)과 결합한다. 논문은 MuZero의 구현이 공개되지 않았고, GPU 한 장으로 Atari 에이전트 하나를 학습하는 데 2개월 이상이 필요하다고 적는다.

| 알고리즘 | 보상 모델링 | 이미지 모델링 | 잠재 전이 | 단일 GPU | 학습 파라미터 | Atari 프레임 | Accelerator days |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|
| DreamerV2 | ✓ | ✓ | ✓ | ✓ | 22M | 200M | 10 |
| SimPLe | ✓ | ✓ | ✗ | ✓ | 74M | 4M | 40 |
| MuZero | ✓ | ✗ | ✓ | ✗ | 40M | 20B | 80 |
| MuZero Reanalyze | ✓ | ✗ | ✓ | ✗ | 40M | 200M | 80 |

SimPLe는 이미지를 모델링하지만 잠재 공간에서 전이하지 않고, MuZero는 잠재 전이를 쓰지만 이미지를 학습 신호로 삼지 않는다. DreamerV2는 이미지 복원으로 표현을 학습하면서 미래 예측은 잠재 공간에서 한다.

비용 열을 읽을 때는 데이터양을 함께 봐야 한다. 프레임 수가 200M로 같은 행은 DreamerV2와 MuZero Reanalyze뿐이고, SimPLe와 MuZero의 마지막 열은 서로 다른 데이터양에서 나온 값이므로 같은 조건의 비용으로 읽으면 안 된다. MuZero의 Atari 결과는 결정론적(deterministic) 환경에서 나온 것이어서, sticky actions를 쓰는 DreamerV2의 점수와 직접 비교하기도 어렵다.

## 32개 범주형 변수로 바꾼 RSSM의 확률 상태

세계 모델은 이미지 인코더, 동역학을 담당하는 RSSM(Recurrent State-Space Model), 그리고 이미지·보상·할인 인자 예측기로 구성된다. 논문의 식 (1)은 다음과 같다.

$$
\begin{aligned}
\text{Recurrent model:} \quad & h_t = f_\phi(h_{t-1}, z_{t-1}, a_{t-1}) \\
\text{Representation model:} \quad & z_t \sim q_\phi(z_t \mid h_t, x_t) \\
\text{Transition predictor:} \quad & \hat{z}_t \sim p_\phi(\hat{z}_t \mid h_t) \\
\text{Image predictor:} \quad & \hat{x}_t \sim p_\phi(\hat{x}_t \mid h_t, z_t) \\
\text{Reward predictor:} \quad & \hat{r}_t \sim p_\phi(\hat{r}_t \mid h_t, z_t) \\
\text{Discount predictor:} \quad & \hat{\gamma}_t \sim p_\phi(\hat{\gamma}_t \mid h_t, z_t)
\end{aligned}
\tag{1}
$$

앞의 세 식이 RSSM을 이루고, 나머지 세 식은 각각 이미지, 보상, 할인 인자를 예측한다. $h_t$는 GRU가 계산하는 결정론적 상태로, 과거 정보를 누적한다. $z_t$는 현재 이미지 $x_t$를 본 posterior이고, $\hat{z}_t$는 이미지를 보지 않고 $h_t$만으로 posterior를 맞히려는 prior다. 이 구분 덕분에 행동을 학습할 때는 이미지 없이 prior만으로 미래를 전개할 수 있다. $h_t$와 확률 상태를 이어 붙인 것이 모델 상태이며, 이미지·보상·할인 예측기와 정책이 이를 입력으로 받는다. 세계 모델이 시간에 걸쳐 정보를 통합하므로 프레임 스태킹은 쓰지 않는다.

![이미지 시퀀스에서 posterior와 prior를 계산하고 이미지와 보상을 예측하는 세계 모델 학습 구조](/assets/img/posts/mastering-atari-with-discrete-world-models/figure2.png){: w="700" }
_그림 1. 매 스텝의 posterior와 prior 사이에 KL 손실이 걸린다. 상상 단계에서는 이미지를 보지 않는 prior 경로만 남는다._

DreamerV1의 $z_t$는 대각 Gaussian이었고 재매개변수화(reparameterization)로 gradient를 흘렸다. DreamerV2의 $z_t$는 클래스가 32개인 범주형 변수 32개의 벡터다. 표본을 펼치면 길이 1024에 활성 비트가 32개인 희소 이진 벡터가 된다. 범주형 표본을 뽑는 연산은 미분할 수 없으므로 straight-through gradient를 쓴다.

```python
# 논문 Algorithm 1. draw와 softmax는 변수마다 32개 클래스에 대해 계산한다
sample = one_hot(draw(logits))              # gradient 없음
probs  = softmax(logits)
sample = sample + probs - stop_grad(probs)  # 값은 one-hot, gradient는 probs
```

순전파에서는 `probs`가 상쇄되어 one-hot 표본이 그대로 나가고, 역전파에서는 `probs`의 gradient만 남는다. 이산 표본의 실제 미분 대신 확률의 미분을 쓰는 근사이므로 추정량에 편향이 있다.

범주형 변수가 왜 유리한지에 대해 저자들은 이유를 모른다고 밝히고, 네 가지 가설만 제시한다.

- **Prior의 표현력**: 범주형의 혼합은 다시 범주형이므로 prior가 aggregate posterior에 정확히 맞을 수 있다. Gaussian 혼합은 단일 Gaussian prior로 맞출 수 없어, 다음 프레임이 여러 갈래로 갈리는 변화를 예측하기 어려울 수 있다.
- **희소성**: 1024차원 중 32개만 켜지는 표현이 일반화에 도움이 될 수 있다.
- **최적화**: straight-through 추정량이 gradient의 크기를 바꾸는 항을 무시하므로 gradient 폭주와 소실이 줄어들 수 있다.
- **귀납 편향**: 새 방에 들어가거나 아이템이 사라지는 것처럼 매끄럽지 않은 변화에는 단봉 연속 변수보다 잘 맞을 수 있다.

첫 번째 성질은 범주형 변수 하나를 기준으로 성립한다. 32개 변수를 서로 독립인 곱으로 둔 prior라면 변수별 주변분포는 맞출 수 있어도 변수 사이의 상관까지 표현하지는 못한다. 부록 C에 따르면 더 많은 수의 이진 잠재 변수도 시도했으나 범주형보다 성능이 낮았다.

## 이미지·보상·할인 우도와 KL을 묶은 세계 모델 손실

세계 모델의 모든 구성 요소는 하나의 손실로 함께 학습된다.

$$
\begin{aligned}
\mathcal{L}(\phi) \doteq \mathrm{E}_{q_\phi(z_{1:T} \mid a_{1:T}, x_{1:T})} \Big[ \textstyle\sum_{t=1}^{T} &\underbrace{-\ln p_\phi(x_t \mid h_t, z_t)}_{\text{image log loss}} \underbrace{-\ln p_\phi(r_t \mid h_t, z_t)}_{\text{reward log loss}} \underbrace{-\ln p_\phi(\gamma_t \mid h_t, z_t)}_{\text{discount log loss}} \\
&\underbrace{+\beta\, \mathrm{KL}\big[ q_\phi(z_t \mid h_t, x_t) \parallel p_\phi(z_t \mid h_t) \big]}_{\text{KL loss}} \Big]
\end{aligned}
\tag{2}
$$

앞의 세 항은 모델 상태가 이미지, 보상, 에피소드 종료를 설명하도록 만든다. 이미지 우도는 분산이 1인 대각 Gaussian이므로, 이 항을 전개하면 상수를 제외하고 $\frac{1}{2}\lVert x_t - \hat{x}_t \rVert^2$, 즉 픽셀 전체에 걸친 제곱 오차의 합이 된다. 여기서 $\hat{x}_t$는 예측기가 출력한 평균이다. 화면에서 차지하는 면적이 작은 물체는 이 합에 거의 기여하지 못하는데, 이 특성은 뒤의 Video Pinball 결과와 연결된다.

KL 항은 두 가지 일을 한다. Prior가 posterior를 따라가게 해 이미지 없는 예측을 가능하게 하고, posterior가 이미지에서 가져오는 정보량을 제한한다. 논문은 후자가 새로운 입력에 대한 강건성을 높이고, 과거 스텝의 정보를 재사용하도록 유도해 장기 의존성 학습을 돕는다고 설명한다. 이 손실은 행동 시퀀스를 조건으로 하는 은닉 마르코프 모델의 변분 자유 에너지이며, 세계 모델은 시간축으로 펼친 [VAE](/posts/auto-encoding-variational-bayes/)로 해석할 수 있다. 가중치 $\beta$는 Atari에서 0.1, 연속 제어에서 1.0이다.

### Prior에 0.8, posterior에 0.2를 배분하는 KL balancing

두 역할이 한 항에 묶여 있으면 문제가 생긴다. 전이 함수는 학습하기 어려운데, 아직 부정확한 prior 쪽으로 posterior를 끌어당기면 표현이 나빠진다. KL을 두 부분으로 나누면 이 충돌이 드러난다.

$$
\mathrm{KL}[q \parallel p] = \underbrace{-\mathrm{E}_q[\ln p]}_{\text{prior cross entropy}} - \underbrace{\mathrm{H}[q]}_{\text{posterior entropy}}
$$

KL은 $p$를 $q$에 가깝게 해도 줄고, $q$의 엔트로피를 높여 정보를 버려도 준다. 상상에 필요한 것은 정확한 prior이므로 첫 번째 경로를 우선해야 한다. KL balancing은 두 경로에 서로 다른 학습률을 준다.

```python
# 논문 Algorithm 2, alpha = 0.8
kl_loss = (
    alpha       * compute_kl(stop_grad(approx_posterior), prior)
    + (1 - alpha) * compute_kl(approx_posterior, stop_grad(prior))
)
```

두 항의 순전파 값은 모두 $\mathrm{KL}[q \parallel p]$이고 가중치의 합이 1이므로, 같은 파라미터와 입력에서 손실 값은 원래 KL과 같다. 달라지는 것은 gradient뿐이다. $\alpha = 0.8$이면 prior 쪽 gradient에는 0.8, posterior 쪽에는 $1 - \alpha = 0.2$가 곱해진다. 따라서 손실 값만 봐서는 balancing이 제대로 적용됐는지 알 수 없고, `stop_grad`의 위치를 직접 확인해야 한다. $\beta$는 KL 항 전체의 비중을 바꾸고 $\alpha$는 그 안의 배분을 바꾸므로 두 값은 독립적으로 조정된다. DreamerV1에서 쓰던 free nats는 이 기법으로 대체됐다.

이 절에 쓰인 식의 유도는 [월드 모델과 상상 속 학습: RSSM과 λ-수익](/posts/math-rl-world-models/)에서 다룬다.

## 15스텝 잠재 상상에서 λ-target으로 학습하는 critic

행동 학습 동안 세계 모델은 고정되며, actor와 critic의 gradient는 표현에 영향을 주지 않는다. 상상의 시작점은 세계 모델 학습 중 계산된 posterior 상태이고, 거기서 전이 예측기와 actor를 번갈아 적용해 $H = 15$ 스텝을 전개한다. 배치 크기 $B = 50$, 시퀀스 길이 $L = 50$의 모든 상태를 시작점으로 삼으면 50 × 50 = 2500개로, 논문이 밝힌 병렬 잠재 궤적 수와 일치한다.

이 부분의 표기는 앞 절과 다르다. 식 (1)의 $\hat{z}_t$는 확률 상태의 prior 표본이지만, 아래 식에서 $\hat{z}_t$는 결정론적 상태까지 포함한 모델 상태를 가리킨다. 이 상태열은 마르코프이므로 actor와 critic은 현재 상태만 입력으로 받는다.

$$
\begin{aligned}
\text{Actor:} \quad & \hat{a}_t \sim p_\psi(\hat{a}_t \mid \hat{z}_t) \\
\text{Critic:} \quad & v_\xi(\hat{z}_t) \approx \mathrm{E}_{p_\phi, p_\psi}\Big[ \textstyle\sum_{\tau \ge t} \hat{\gamma}^{\tau - t} \hat{r}_\tau \Big]
\end{aligned}
\tag{3}
$$

![posterior 상태에서 출발해 actor의 행동으로 잠재 상태를 전개하고 보상과 가치를 예측하는 구조](/assets/img/posts/mastering-atari-with-discrete-world-models/figure3.png){: w="700" }
_그림 2. 실제 이미지는 시작 상태를 계산할 때만 쓰인다. 이후의 상태, 보상, 가치는 모두 모델의 예측이다._

상상 구간은 15스텝이므로 그 너머의 보상은 critic이 추정해야 한다. 1-step target은 보상 정보가 critic에 전달되는 속도가 느리다. 상상 안에서는 현재 정책의 여러 스텝 궤적을 바로 얻을 수 있으므로, 여러 길이의 n-step return을 가중 평균한 λ-target을 쓴다.

$$
V_t^\lambda \doteq \hat{r}_t + \hat{\gamma}_t \begin{cases}
(1 - \lambda) v_\xi(\hat{z}_{t+1}) + \lambda V_{t+1}^\lambda & \text{if } t < H, \\
v_\xi(\hat{z}_H) & \text{if } t = H.
\end{cases}
\tag{4}
$$

$(1-\lambda)$ 항은 다음 상태에서 critic의 추정으로 끊는 비중이고, $\lambda$ 항은 모델이 예측한 보상을 한 스텝 더 누적하는 비중이다. $\lambda = 0.95$이므로 긴 구간의 return에 무게가 실린다. Critic은 이 값에 제곱 오차로 회귀한다.

$$
\mathcal{L}(\xi) \doteq \mathrm{E}_{p_\phi, p_\psi}\left[\sum_{t=1}^{H-1} \frac{1}{2} \left(v_\xi(\hat{z}_t) - \mathrm{sg}(V_t^\lambda)\right)^2\right]
\tag{5}
$$

$\mathrm{sg}$(stop gradient)가 없으면 critic이 target 쪽을 움직여 오차를 줄일 수 있다. Target은 100 gradient step마다 갱신되는 critic 사본으로 계산해 학습을 안정시킨다.

이 절에 쓰인 식의 유도는 [몬테카를로와 TD: 표본으로 가치 추정하기](/posts/math-rl-monte-carlo-td/)에서 다룬다.

## Atari에는 Reinforce, 휴머노이드에는 dynamics backpropagation

Actor는 critic과 같은 λ-target을 최대화한다. 손실은 두 가지 gradient 추정량과 엔트로피 정규화를 섞은 형태다.

$$
\mathcal{L}(\psi) \doteq \mathrm{E}_{p_\phi, p_\psi}\Big[\sum_{t=1}^{H-1} \big(\underbrace{-\rho \ln p_\psi(\hat{a}_t \mid \hat{z}_t)\,\mathrm{sg}(V_t^\lambda - v_\xi(\hat{z}_t))}_{\text{reinforce}} \underbrace{-(1-\rho)V_t^\lambda}_{\substack{\text{dynamics} \\ \text{backprop}}} \underbrace{-\eta\,\mathrm{H}[a_t \mid \hat{z}_t]}_{\text{entropy regularizer}}\big)\Big]
\tag{6}
$$

- **Reinforce 항**은 표본으로 뽑은 행동의 로그 확률을 이득 $V_t^\lambda - v_\xi(\hat{z}_t)$로 가중한다. Baseline인 $v_\xi(\hat{z}_t)$는 현재 행동에 의존하지 않으므로 $\sum_a p_\psi(a \mid \hat{z}_t)\nabla_\psi \ln p_\psi(a \mid \hat{z}_t) = \nabla_\psi 1 = 0$에 의해 기댓값을 바꾸지 않고 분산만 줄이는 역할을 한다. 편향이 없는 대신 분산이 크다.
- **Dynamics backprop 항**은 $V_t^\lambda$를 학습된 동역학을 통해 직접 미분한다. 이산 상태와 이산 행동을 통과할 때 straight-through를 쓰므로 분산은 작지만 편향이 있다. 이 항의 $V_t^\lambda$에는 $\mathrm{sg}$가 없어야 한다.
- **엔트로피 항**은 탐색을 유지한다. DreamerV1이 데이터 수집 때 행동에 더하던 외부 잡음을 대신한다.

| 설정 | 행동 분포 | $\rho$ | $\eta$ | $\beta$ |
|---|---|---:|---:|---:|
| Atari | 범주형 | 1 | $10^{-3}$ | 0.1 |
| 연속 제어 (본문) | 절단 정규분포 | 0 | $10^{-4}$ | 1.0 |
| Humanoid Walk (부록 A) | 절단 정규분포 | 0 | $10^{-5}$ | 2 |

Atari에서는 $\rho = 1$이므로 actor 손실의 dynamics backprop 항이 사라진다. Straight-through는 세계 모델의 범주형 표본을 학습할 때만 남는다. 연속 제어에서는 반대로 dynamics backpropagation이 훨씬 잘 작동했다. 한쪽에서 고른 추정량을 다른 행동 공간에 그대로 옮기기 어렵다는 뜻이다.

## 학습 루프에서 어긋나기 쉬운 할인율과 마지막 target

구성 요소를 Atari 설정의 실행 순서로 풀어쓰면 다음과 같다.

```text
반복 (policy step 4회마다 gradient step 1회):
  actor로 환경에서 행동, (x, a, r, γ)를 데이터셋에 추가   # FIFO, 최대 2·10^6

  [세계 모델]
  길이 50인 시퀀스 50개를 표집
  각 t에 대해:
      h_t   = f(h_{t-1}, z_{t-1}, a_{t-1})
      post  = q(· | h_t, x_t)        # 32개 변수 × 32개 클래스
      prior = p(· | h_t)             # 32개 변수 × 32개 클래스
      z_t   = straight_through(post)
  φ 갱신: 이미지·보상·할인 log loss + β · balanced_KL(post, prior)

  [행동]
  시작 상태 = stop_grad(posterior 모델 상태)
  전이 예측기와 actor로 H = 15 스텝 전개   # 이미지 생성 없음
  느린 critic 사본으로 V^λ 계산
  ξ 갱신: 식 (5),  ψ 갱신: 식 (6)          # 누적 예측 할인으로 가중
```

**마지막 스텝의 target.** 식 (4)에 $t = H$를 그대로 대입하면 $\hat{r}_H + \hat{\gamma}_H v_\xi(\hat{z}_H)$가 된다. 반면 논문의 설명은 마지막 스텝에서 target이 critic과 같으므로 손실 항이 없다는 것이다. 설명을 따르면 $V_H^\lambda = v_\xi(\hat{z}_H)$이고, $V_{H-1}^\lambda$는 $\hat{r}_{H-1} + \hat{\gamma}_{H-1} v_\xi(\hat{z}_H)$라는 1-step target으로 정리된다. 아래 코드는 이 해석을 따른다.

```python
def lambda_return(reward, discount, value, lam=0.95):
    # 세 입력의 시간축 길이는 H. value는 느린 critic 사본의 출력
    H = len(reward)
    target = [None] * H
    target[H - 1] = value[H - 1]
    for t in reversed(range(H - 1)):
        target[t] = reward[t] + discount[t] * (
            (1 - lam) * value[t + 1] + lam * target[t + 1]
        )
    return target  # 손실에는 target[:H - 1]만 사용
```

**식에 나타나지 않는 가중치.** Actor와 critic의 손실 항에는 예측된 할인 인자의 누적곱이 곱해진다. 상상 도중 에피소드가 끝났을 가능성을 부드럽게 반영하는 장치인데, 식 (5)와 (6)에는 표시되어 있지 않다.

**에피소드 끝의 표집.** 할인 예측기가 종료를 배우려면 종료 시점이 배치에 충분히 들어가야 한다. 시작 인덱스를 에피소드 전체에서 균등하게 뽑은 뒤, 에피소드 길이에서 시퀀스 길이를 뺀 값을 넘지 않도록 자른다. 끝부분에서 뽑힌 인덱스가 모두 마지막 구간으로 모이므로 종료 스텝이 더 자주 관측된다.

> 할인율은 논문 안에서 값이 갈린다. 본문 2.1절은 $\gamma = 0.999$, 부록 Table D.1은 0.995로 적는다. 같은 표의 설명은 새 과제에서 $\gamma \in \{0.99, 0.999\}$를 탐색하라고 권한다. 재현할 때는 어느 값을 썼는지 기록해 두어야 한다.
{: .prompt-warning }

입력은 84×84 회색조 이미지를 64×64로 줄여 쓰고, 보상은 tanh로 변환한다. 새 과제에서 함께 탐색하도록 권하는 값은 $\beta \in \{0.1, 0.3, 1, 3\}$과 $\eta \in \{3 \cdot 10^{-5}, 10^{-4}, 3 \cdot 10^{-4}, 10^{-3}\}$이다.

계산 비용은 게임 하나에 에이전트 하나를 학습할 때 NVIDIA V100 한 장과 환경 인스턴스 하나로 200M 환경 스텝까지 10일 미만이다. Rainbow의 학습 시간도 단일 GPU에서 10일로 보고되어 있다. Action repeat 4를 적용하면 실제 환경에서 받는 입력은 50M개인데, 정책은 모델 안에서 상상한 468B개의 상태로 학습한다. 상상 단계에서 이미지를 생성하지 않는 설계가 이런 규모의 잠재 궤적을 GPU 한 장에서 병렬로 돌리는 데 기여한다.

## 집계 방식에 따라 바뀌는 Rainbow와 IQN의 순위

평가는 55개 게임에서 게임마다 별도의 에이전트를 학습하는 방식이다. 200M 환경 스텝, action repeat 4, 에피소드당 108,000스텝 제한, 전체 행동 공간, sticky actions를 쓰고 생명 수 정보는 주지 않는다. 비교 대상 네 알고리즘의 점수는 같은 sticky actions 설정의 Dopamine에서 가져왔다.

| 에이전트 | Gamer Median | Gamer Mean | Record Mean | Clipped Record Mean |
|---|---:|---:|---:|---:|
| DreamerV2 | 2.15 | 11.33 | 0.44 | 0.28 |
| DreamerV2 (schedules) | 2.64 | 10.45 | 0.43 | 0.28 |
| IQN | 1.29 | 8.85 | 0.21 | 0.21 |
| Rainbow | 1.47 | 9.12 | 0.17 | 0.17 |
| C51 | 1.09 | 7.70 | 0.15 | 0.15 |
| DQN | 0.65 | 2.84 | 0.12 | 0.12 |

앞의 두 지표는 무작위 정책과 전문 게이머의 점수를 기준으로, 뒤의 두 지표는 인간 세계 기록을 기준으로 정규화한 값이다. DreamerV2는 네 지표 모두에서 model-free 알고리즘보다 높지만, 지표마다 측정하는 내용이 다르다.

- **Gamer Median**은 절반 가까운 게임의 점수가 0이어도 변하지 않는다.
- **Gamer Mean**은 기준이 된 사람의 점수가 낮았던 Crazy Climber, James Bond, Video Pinball 같은 소수 게임이 평균을 지배한다.
- **Record Mean**은 세계 기록으로 정규화해 이 문제를 줄이지만, 기록을 쉽게 넘는 게임의 영향이 여전히 크다.
- **Clipped Record Mean**은 기록 대비 점수를 1에서 자른다. 예를 들어 Up N Down에서 DreamerV2의 653662점은 세계 기록 82840점을 크게 넘지만, 이 지표에서는 1까지만 반영된다. 논문이 권장하는 지표다.

Rainbow와 IQN의 우열은 지표에 따라 뒤집힌다. 논문 본문은 IQN이 Gamer Median을 제외한 나머지 방식에서 앞선다고 서술하지만, 표의 Gamer Mean은 Rainbow 9.12, IQN 8.85다. 표를 기준으로 IQN이 앞서는 지표는 세계 기록으로 정규화한 두 가지다. Actor의 엔트로피 가중치와 gradient 혼합 비율을 스케줄링한 버전도 Gamer Median은 2.15에서 2.64로 높아졌지만 Clipped Record Mean은 0.28로 같다. Median 하나로 개선을 판단하면 결론이 달라질 수 있다.

세계 기록 정규화에도 조건이 있다. 55개 중 2개 게임에는 등록된 기록이 없어 저자들이 적절하다고 본 값을 채워 넣었다.

## 이미지 gradient를 끊었을 때 무너지는 표현

Ablation은 전체 구성에서 요소를 하나씩 제거한다. 아래 표는 논문 Table 2의 점수에 3.2절의 게임별 승패를 합친 것이다. 마지막 열은 전체 구성이 제거 버전보다 높은 게임, 낮은 게임, 동률인 게임의 수이며, 5% 이내의 차이를 동률로 본다.

| 구성 | Gamer Median | Gamer Mean | Record Mean | Clipped Record Mean | 높음 / 낮음 / 동률 |
|---|---:|---:|---:|---:|---:|
| DreamerV2 | 1.64 | 11.33 | 0.36 | 0.25 | — |
| No Layer Norm | 1.66 | 5.95 | 0.38 | 0.25 | — |
| No Reward Gradients | 1.68 | 6.18 | 0.37 | 0.24 | 22 / 15 / 18 |
| No Discrete Latents | 1.08 | 3.71 | 0.24 | 0.19 | 42 / 8 / 5 |
| No KL Balancing | 0.84 | 3.49 | 0.19 | 0.16 | 44 / 6 / 5 |
| No Policy Reinforce | 0.69 | 2.74 | 0.16 | 0.15 | 44 / 5 / 6 |
| No Image Gradients | 0.04 | 0.31 | 0.01 | 0.01 | 51 / 3 / 1 |

이 실험은 앞의 성능표보다 약간 이전 버전의 DreamerV2로 수행됐으므로 두 표의 절댓값을 섞어 비교하면 안 된다. 버전이 다른데도 DreamerV2의 Gamer Mean은 두 표에서 모두 11.33이다. 이 열만으로 제거 효과의 크기를 판단하기보다 Clipped Record Mean과 게임별 승패를 함께 보는 편이 안전하다.

가장 큰 영향은 이미지 gradient에서 나온다. 이미지 복원 신호가 모델 상태로 들어가지 못하게 막으면 Clipped Record Mean이 0.25에서 0.01로 떨어진다. 반대로 보상 gradient를 막았을 때는 0.25와 0.24로 거의 같다. 보상 예측기는 계속 학습되지만 표현은 이미지만으로 만들어지는 조건이다. 과제별 정보만 예측하는 MuZero와 대비되는 결과다. 저자들은 과거 보상에 특화되지 않은 표현이 새로운 상황에 더 잘 일반화할 수 있다고 추측하지만, 게임별로는 성능이 낮아진 경우가 22개로 높아진 15개보다 많다.

범주형 잠재 변수와 KL balancing은 집계 점수와 게임별 승패 모두에서 기여가 확인된다. 두 요소를 비교한 부록 Figure G.1은 시드 2개의 결과이고, IQN·Rainbow와 비교한 Figure F.1은 시드 5개를 썼다.

Actor gradient에서는 Reinforce의 기여가 크다. Reinforce를 빼고 straight-through만 쓰면 44개 게임에서 성능이 낮아진다. 반대로 Reinforce만 쓰면 혼합 방식에 비해 18개 게임에서 높아지고 24개에서 낮아지며 13개는 동률이다. 혼합의 이득은 James Bond와 Seaquest에서 두드러졌다. 부록 C는 혼합의 이득이 미미하거나 없다고 정리하며, Atari의 최종 설정은 $\rho = 1$이다.

부록 C가 도움이 된 변경으로 꼽는 다섯 가지 중 모델 크기 확대(13M에서 22M 파라미터)와 정책 엔트로피 정규화는 이 표에 없다. 저자들은 모든 변경을 ablation하려면 변경 하나당 60,000 GPU 시간 이상이 필요해 수행하지 못했다고 밝힌다. 따라서 DreamerV1 대비 향상분 가운데 모델 크기가 차지하는 몫은 이 결과만으로 분리할 수 없다.

## Video Pinball의 1픽셀 공과 Star Gunner의 낮은 점수

논문이 말하는 사람 수준(human-level) 성능은 Gamer Median처럼 55개 게임을 집계한 점수를 기준으로 한다. 개별 점수는 게임에 따라 크게 갈린다.

| 게임 | Gamer | Record | Rainbow | IQN | DreamerV2 |
|---|---:|---:|---:|---:|---:|
| James Bond | 303 | 45550 | 1097 | 3166 | 40445 |
| Up N Down | 11693 | 82840 | 34888 | 59944 | 653662 |
| Assault | 742 | 8647 | 3229 | 4885 | 23625 |
| Video Pinball | 17668 | 89218328 | 466895 | 415833 | 41860 |
| Star Gunner | 10250 | 77400 | 57909 | 80003 | 7800 |
| Chopper Command | 7388 | 999999 | 12338 | 9282 | 2861 |
| Venture | 1188 | 38900 | 1529 | 1313 | 2 |
| Montezuma Revenge | 4753 | 1219200 | 500 | 500 | 81 |

위의 세 게임은 논문이 가장 크게 향상됐다고 꼽은 사례다. Video Pinball에 대해 저자들은 가장 중요한 물체인 공이 1픽셀에 불과해 복원 손실이 의미 있는 표현을 유도하지 못한다는 가설을 제시한다. 픽셀별 제곱 오차의 합이라는 손실 형태와도 맞는 설명이다. 이미지 복원은 표현 학습을 지탱하는 신호이면서, 작지만 중요한 물체를 놓칠 수 있는 신호이기도 하다.

논문은 Video Pinball을 거의 유일한 예외로 서술하지만, 원점수로 보면 Star Gunner, Chopper Command, Venture에서도 DreamerV2가 Rainbow와 IQN보다 낮고 사람 기준에도 미치지 못한다. 자신의 과제에 적용할 때는 집계 점수와 함께 이런 게임의 특성을 확인할 필요가 있다.

Montezuma's Revenge의 81점은 모든 게임에 같은 하이퍼파라미터를 쓴 결과다. 할인율을 0.99로 낮추면 성능이 올라, 명시적 탐색 기법인 ICM을 Rainbow에 얹은 방법과 비슷한 수준에 도달한다. 저자들은 희소 보상에서 가치 학습이 안정된 덕분일 수 있다고 본다. 할인율이 과제에 민감한 값이라는 근거이기도 하다.

연속 제어에 대한 근거는 부록 A의 Humanoid Walk다. 21차원 행동 공간을 픽셀 입력만으로 다루며 일어서기와 걷기를 모두 해냈고, 저자들은 알고 있는 한 픽셀만으로 이 환경을 푼 첫 공개 결과라고 적는다. 한 과제의 결과이고 Atari와는 다른 $\rho$, $\eta$, $\beta$를 썼다는 조건이 붙는다.

200M 프레임은 데이터 효율을 겨루는 구간도 아니다. 저자들은 400k 스텝 비교 대신 model-free 알고리즘이 많이 보고된 200M 기준을 택했다. 이 결과가 보여 주는 것은 같은 환경 스텝과 비슷한 학습 시간에서의 최종 성능이며, 데이터가 적을 때의 우위는 아니다.

상상이 실제 이미지로 계산한 상태에서 출발해 15스텝까지만 진행된다는 점도 해석의 범위를 정한다. 정책 성능은 이 범위의 예측이 학습에 쓸 만큼 유용하다는 증거로 읽을 수 있지만, 모델이 에피소드 전체를 스스로 정확하게 전개한다는 증거로 확대하기는 어렵다. 전이 학습, 다중 과제 학습, 실제 로봇, 불확실성 기반 탐색은 논문이 앞으로의 가능성으로 남겨 둔 영역이다.
