---
title: "Dream to Control: Learning Behaviors by Latent Imagination"
seo_title: "Dreamer 논문 리뷰: 잠재 상상으로 배우는 행동"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/dream-to-control-learning-behaviors-by-latent-im/
categories:
  - AI
  - Paper Review
tags: [paper-review, reinforcement-learning, world-model, actor-critic, latent-dynamics]
description: "이미지로 학습한 세계 모델의 잠재 공간에서 궤적을 상상하고, 상태 가치의 해석적 기울기를 동역학을 거쳐 역전파해 정책을 학습하는 Dreamer의 목적함수, 가치 추정, 실험 결과를 정리한다."
related: [mastering-atari-with-discrete-world-models, mastering-diverse-control-tasks-through-world-mo, training-agents-inside-of-scalable-world-models, td-mpc2-scalable-robust-world-models-for-continu]
paper:
  authors: "Danijar Hafner, Timothy Lillicrap, Jimmy Ba, Mohammad Norouzi"
  venue: "ICLR 2020"
  presentation: "Spotlight"
  institutions: ["University of Toronto", "Google Brain", "DeepMind"]
  notable_authors: ["Jimmy Ba", "Timothy Lillicrap", "Mohammad Norouzi"]
  arxiv: "https://arxiv.org/abs/1912.01603"
  code: "https://danijar.com/dreamer"
---

Dreamer는 이미지 관측으로 학습한 잠재 동역학(latent dynamics) 모델 안에서 궤적을 상상하고, 그 궤적만으로 정책과 상태 가치를 학습하는 강화학습 에이전트다. 전이·보상·가치가 모두 신경망이므로 여러 스텝 뒤의 가치 추정을 행동 모델의 파라미터까지 해석적 기울기로 되돌려 보낸다. DeepMind Control Suite의 시각 제어 20개 과제에서 $5 \times 10^6$ 환경 스텝 뒤 평균 점수는 823.39였다. 같은 세계 모델을 학습하되 행동을 온라인 계획으로 고르는 PlaNet은 같은 스텝에서 332.97이었다.

## 상상 지평 안의 보상만 최대화할 때 생기는 근시안

세계 모델(world model)은 과거 경험을 요약해 미래를 예측하는 파라미터 모델이다. 모델을 학습한 뒤 행동을 끌어내는 방법은 크게 둘이다. 상상한 보상을 최대화하는 정책을 학습하거나, 매 스텝 온라인 계획(online planning)으로 행동을 탐색한다. 논문은 기존 방식에서 두 가지 한계를 짚는다.

- 고정된 상상 지평(imagination horizon) 안의 보상만 고려하면 그 뒤에 오는 보상을 무시하는 행동이 나온다.
- 모델 오차에 강건하도록 미분 없는 최적화(derivative-free optimization)를 쓰는 경우가 많아, 신경망 동역학이 제공하는 해석적 기울기를 활용하지 못한다.

Dreamer는 첫째 한계에 지평 너머의 보상을 추정하는 가치 모델로, 둘째 한계에 동역학을 관통하는 역전파로 대응한다.

문제 설정은 부분 관측 마르코프 결정 과정(POMDP)이다. 에이전트는 이산 시간 $t \in [1; T]$에서 관측 $o_t$와 스칼라 보상 $r_t$를 받고 연속 벡터 행동 $a_t$를 내며, 기대 보상 합 $\mathrm{E}_p\big(\sum_{t=1}^{T} r_t\big)$를 최대화한다. 상상 속의 문제는 성격이 다르다. 모델 상태 $s_t$가 마르코프 전이를 따르도록 정의되므로, 잠재 공간 안에서는 완전 관측 MDP가 된다. 상상 시간은 $\tau$로 구분하며 목적은 $\mathrm{E}_q\big(\sum_{\tau=t}^{\infty} \gamma^{\tau-t} r_\tau\big)$의 최대화다. 실제로 펼칠 수 있는 궤적은 길이 $H$에서 끊기므로, 무한합의 나머지를 무엇으로 채울지가 설계의 중심이 된다.

## 이미지를 그리지 않고 앞을 예측하는 잠재 상태

Dreamer가 학습하는 구성 요소는 다음과 같다. $p$는 실제 환경의 표본을 만드는 분포, $q$는 상상을 가능하게 하는 근사 분포다.

| 구성 요소 | 표기 | 쓰이는 곳 |
|---|---|---|
| 표현 모델(representation) | $p_\theta(s_t \mid s_{t-1}, a_{t-1}, o_t)$ | 실제 관측을 상태로 부호화 |
| 전이 모델(transition) | $q_\theta(s_t \mid s_{t-1}, a_{t-1})$ | 관측 없이 다음 상태 예측 |
| 보상 모델(reward) | $q_\theta(r_t \mid s_t)$ | 상상 궤적의 보상 예측 |
| 관측 모델(observation) | $q_\theta(o_t \mid s_t)$ | 재구성 학습 신호 전용 |
| 행동 모델(action) | $q_\phi(a_t \mid s_t)$ | 정책 |
| 가치 모델(value) | $v_\psi(s_t)$ | 지평 너머의 보상 추정 |

표현 모델과 전이 모델의 차이는 조건부의 $o_t$ 하나다. 환경과 상호작용할 때는 관측이 있으므로 표현 모델로 상태를 갱신한다. 상상할 때는 표현 모델이 과거 경험에서 만든 상태를 출발점으로 삼고, 그 뒤는 전이 모델만으로 예측한다. 이미지를 생성할 필요가 없어 메모리 사용량이 작고, 수천 개의 궤적을 병렬로 펼칠 수 있다.

![Dreamer의 세 과정인 동역학 학습, 상상 속 행동 학습, 환경 상호작용](/assets/img/posts/dream-to-control-learning-behaviors-by-latent-im/figure3.png){: w="700" }
_그림 1. (a) 경험에서 동역학을 학습하고, (b) 잠재 공간에서 가치와 행동을 학습하며, (c) 관측 이력을 부호화해 환경에서 행동한다. (b)에는 시작 상태를 만드는 첫 관측만 있고, 이후 상태는 관측 없이 예측한다. (논문 Figure 3)_

전이 모델은 순환 상태 공간 모델(RSSM), 표현 모델은 RSSM에 합성곱 신경망(CNN)을 결합한 구조, 관측 모델은 전치 합성곱 신경망으로 구현한다. 잠재 분포는 30차원 대각 가우시안이고, 나머지 함수는 크기 300의 밀집층 3개와 ELU 활성화를 쓴다.

![홀드아웃 궤적에 대한 장기 비디오 예측과 실제 영상의 비교](/assets/img/posts/dream-to-control-learning-behaviors-by-latent-im/figure5.jpg){: w="700" }
_그림 2. 처음 5개 이미지만 표현 모델에 넣고 이후 45스텝은 행동만으로 예측한 결과다. 위쪽 궤적은 시점 35 부근부터, 아래쪽 궤적은 시점 45 부근부터 예측한 자세가 실제와 뚜렷하게 달라진다. (논문 Figure 5)_

행동 학습은 관측 없는 다단계 예측에 의존하므로 이 예측의 정확도가 전제 조건이 된다. 논문은 RSSM이 장기 예측을 정확하게 수행한다고 설명하지만, 그림 2의 뒤쪽 시점처럼 예측이 길어지면 실제 궤적에서 벗어나는 구간도 나타난다. 상상을 유한한 지평에서 끊고 그 너머를 가치 모델에 맡기는 구성은, 이런 누적 오차에 노출되는 길이를 줄이는 효과도 있다고 해석할 수 있다.

## 재구성 목적함수를 정보 병목의 하한으로 유도하기

세계 모델의 기본 목적함수는 재구성, 보상 예측, KL 정규화의 합이다.

$$
\mathcal{J}_{\mathrm{REC}} \doteq \mathrm{E}_p\Big(\sum_t \big(\mathcal{J}_{\mathrm{O}}^t + \mathcal{J}_{\mathrm{R}}^t + \mathcal{J}_{\mathrm{D}}^t\big)\Big) + \mathrm{const} \tag{10}
$$

$$
\mathcal{J}_{\mathrm{O}}^t \doteq \ln q(o_t \mid s_t), \qquad
\mathcal{J}_{\mathrm{R}}^t \doteq \ln q(r_t \mid s_t), \qquad
\mathcal{J}_{\mathrm{D}}^t \doteq -\beta\, \mathrm{KL}\big(p(s_t \mid s_{t-1}, a_{t-1}, o_t) \,\Vert\, q(s_t \mid s_{t-1}, a_{t-1})\big)
$$

$\mathcal{J}_{\mathrm{O}}$와 $\mathcal{J}_{\mathrm{R}}$은 상태가 이미지와 보상을 설명하게 만든다. $\mathcal{J}_{\mathrm{D}}$는 관측을 본 상태 분포와 관측 없이 예측한 상태 분포를 가깝게 한다. 식 (10)의 형태로 보면 전이 분포 $q(s_t \mid s_{t-1}, a_{t-1})$은 $\mathcal{J}_{\mathrm{D}}$에만 나타난다. 이 항이 없으면 상상에 쓰는 전이 분포를 실제 관측에 맞추는 직접적인 신호가 사라진다.

부록 B는 이 식을 정보 병목(information bottleneck)에서 유도한다. 출발점은 다음 목적이며, $i_t$는 관측을 결정하는 데이터셋 인덱스다. 논문의 식 (13)은 둘째 항의 구분자로 쉼표를 쓰지만, 여기서는 식 (16)의 표기에 맞춰 세미콜론으로 통일했다.

$$
\max\; \mathrm{I}(s_{1:T}; (o_{1:T}, r_{1:T}) \mid a_{1:T}) - \beta\, \mathrm{I}(s_{1:T}; i_{1:T} \mid a_{1:T}) \tag{13}
$$

첫 항은 상태가 관측과 보상을 예측하게 하고, 둘째 항은 각 스텝에서 새로 뽑아내는 정보량을 제한한다. 모델은 가능한 한 이전 스텝의 정보로 현재 이미지를 설명하고 부족한 만큼만 현재 이미지에서 가져오게 된다. 논문은 이 압력이 장기 의존성 학습을 유도한다고 설명한다. 유도는 KL 발산의 비음성을 두 번 쓴다.

1. **첫 항의 하한, 식 (14).** 데이터의 주변 확률은 표현 모델과 무관하므로 상수로 뺀다. 남은 $\ln p(o_{1:T}, r_{1:T} \mid s_{1:T}, a_{1:T})$의 기댓값에서 참 분포와 $\prod_t q(o_t \mid s_t)\, q(r_t \mid s_t)$ 사이의 KL을 빼면, 참 분포 항이 소거되고 $\mathrm{E}\big(\sum_t \ln q(o_t \mid s_t) + \ln q(r_t \mid s_t)\big)$가 남는다. 버린 KL만큼 하한이 느슨해진다.
2. **둘째 항의 상한, 식 (16).** $p(o_t \mid i_t) \doteq \delta(o_t - \bar{o}_t)$로 두었으므로 인덱스가 관측을 결정하고, 조건부의 $i_t$를 $o_t$로 바꿀 수 있다. 이어 계산하기 어려운 $p(s_t \mid s_{t-1}, a_{t-1})$을 전이 모델 $q(s_t \mid s_{t-1}, a_{t-1})$로 바꾸면, 비음성에 의해 값이 커지고 $\mathcal{J}_{\mathrm{D}}$의 KL이 나온다.

둘째 항에는 $-\beta$가 곱해지므로 $\beta \ge 0$일 때 상한이 전체 목적의 하한으로 바뀐다. 두 결과를 더한 것이 식 (10)이다.

픽셀 예측에는 큰 모델 용량이 필요할 수 있다. 대조 추정(contrastive estimation)은 관측 모델을 상태 모델 $q_\theta(s_t \mid o_t)$로 바꿔 이 부담을 피한다. 식 (15)는 $\ln q(o_t \mid s_t)$에서 상수인 $\ln q(o_t)$를 빼고 베이즈 규칙으로 $\ln q(s_t \mid o_t) - \ln q(s_t)$를 얻은 뒤, 상태 주변 확률을 InfoNCE 미니배치 하한으로 처리한다. 그 결과 $\mathcal{J}_{\mathrm{O}}$ 자리에 다음 항이 들어간다.

$$
\mathcal{J}_{\mathrm{NCE}} \doteq \mathrm{E}\Big(\sum_t \big(\mathcal{J}_{\mathrm{S}}^t + \mathcal{J}_{\mathrm{R}}^t + \mathcal{J}_{\mathrm{D}}^t\big)\Big), \qquad
\mathcal{J}_{\mathrm{S}}^t \doteq \ln q(s_t \mid o_t) - \ln\Big(\sum_{o'} q(s_t \mid o')\Big) \tag{12}
$$

앞항은 현재 이미지에서 상태를 예측할 수 있게 하고, 뒷항은 배치의 다른 관측 $o'$로는 같은 상태가 설명되지 않게 해 붕괴(collapse)를 막는다. 배치의 관측이 $N$개일 때 모든 이미지에 같은 상태 분포를 내면 $\mathcal{J}_{\mathrm{S}}^t$는 $-\ln N$에 머문다. 논문의 설명은 상태 모델을 $o'$에 대해 평균한다고 하고 식에는 합이 쓰였는데, $N$이 고정이면 둘은 상수 $\ln N$만큼만 달라 기울기가 같다.

## 상태 가치만으로 행동을 갱신하는 기울기 경로

연속 제어에서 행동 모델은 tanh로 변환한 가우시안을 출력한다.

$$
a_\tau = \tanh\big(\mu_\phi(s_\tau) + \sigma_\phi(s_\tau)\,\epsilon\big), \qquad \epsilon \sim \mathrm{Normal}(0, \mathbb{I}) \tag{3}
$$

무작위성을 $\epsilon$으로 분리한 재매개변수화(reparameterization) 덕분에, $\epsilon$이 주어지면 표본 $a_\tau$는 신경망 출력의 결정적 함수가 되고 표본 추출을 지나 $\phi$까지 기울기가 흐른다. 잠재 상태도 같은 방식으로 표본을 뽑는다. 행동 모델의 목적은 상상 궤적 위의 가치 추정 $\mathrm{V}_\lambda$의 합이다.

$$
\max_\phi\; \mathrm{E}_{q_\theta, q_\phi}\Big(\sum_{\tau=t}^{t+H} \mathrm{V}_\lambda(s_\tau)\Big) \tag{7}
$$

가치 추정은 보상과 가치 예측에, 이 둘은 상상한 상태에, 상태는 상상한 행동에 의존한다. 여기서 보상 모델 $q_\theta(r_\tau \mid s_\tau)$와 가치 모델 $v_\psi(s_\tau)$는 모두 행동을 직접 입력으로 받지 않는다. 따라서 $a_\tau$가 목적에 영향을 주는 경로는 전이 모델이 만드는 $s_{\tau+1}$뿐이다. $s_\tau$를 고정하고 연쇄 법칙을 쓰면 $\tau < t+H$에서 다음과 같다.

$$
\frac{\partial \mathrm{V}_\lambda(s_\tau)}{\partial a_\tau}
= \gamma \Big( (1-\lambda)\, \frac{d v_\psi(s_{\tau+1})}{d s_{\tau+1}} + \lambda\, \frac{d \mathrm{V}_\lambda(s_{\tau+1})}{d s_{\tau+1}} \Big) \frac{\partial s_{\tau+1}}{\partial a_\tau}
$$

$\partial s_{\tau+1} / \partial a_\tau$를 끊으면 정책의 학습 신호가 사라진다. 행동 가치 $Q(s, a)$를 쓰는 방법은 전이를 미분하지 않아도 $a$에 대한 기울기를 얻지만, Dreamer는 동역학을 통과해 역전파하므로 상태 가치로 충분하다. 다른 액터-크리틱 계열과의 차이도 이 경로에서 갈린다.

| 방법 | 가치의 역할 | 정책 기울기의 경로 |
|---|---|---|
| A3C, PPO | Reinforce 기울기의 분산을 줄이는 기준선 | 가치 모델을 통과하지 않음 |
| DDPG, SAC | 즉시 Q값의 최대화 대상 | Q 함수를 통과, 전이는 통과하지 않음 |
| MVE, STEVE | 학습한 동역학으로 정확도를 높인 다단계 Q 목표값 | DDPG·SAC 계열의 확장이며, 동역학은 Q 목표값 계산에 사용 |
| SVG | 모델 없는 온폴리시 학습의 분산을 줄이는 가치 기울기 | 1스텝 모델 예측을 통과 |
| Dreamer | 지평 너머의 보상을 추정하는 상태 가치 | 가치·보상·다단계 전이를 모두 통과 |

가치 모델은 같은 궤적에서 $\mathrm{V}_\lambda$를 회귀한다. 식 (8)의 제곱 오차를 기울기 차단(stop gradient)까지 표시해 풀어쓰면 각 상태의 손실은 $\tfrac{1}{2}\big(v_\psi(s_\tau) - \mathrm{sg}[\mathrm{V}_\lambda(s_\tau)]\big)^2$이다. $\mathrm{V}_\lambda$는 행동 모델에는 기울기를 전달해야 하는 목적이고 가치 모델에는 고정된 목표값이므로, 두 손실에서 다르게 다뤄야 한다. 세계 모델의 $\theta$는 행동 학습 동안 고정된다. 여기서 고정은 $\theta$를 갱신하지 않는다는 뜻이며, 전이와 보상 예측을 지나 $\phi$로 가는 기울기는 그대로 유지해야 한다.

이 절에 쓰인 식의 유도는 [월드 모델과 상상 속 학습: RSSM과 λ-수익](/posts/math-rl-world-models/)에서 다룬다.

## V_λ의 지평 끝 처리와 역방향 재귀

상상 궤적에서 상태 가치를 추정하는 방법으로 논문은 세 가지를 제시한다.

$$
\mathrm{V}_{\mathrm{R}}(s_\tau) \doteq \mathrm{E}_{q_\theta, q_\phi}\Big(\sum_{n=\tau}^{t+H} r_n\Big) \tag{4}
$$

$$
\mathrm{V}_{\mathrm{N}}^k(s_\tau) \doteq \mathrm{E}_{q_\theta, q_\phi}\Big(\sum_{n=\tau}^{h-1} \gamma^{n-\tau} r_n + \gamma^{h-\tau} v_\psi(s_h)\Big), \qquad h = \min(\tau + k,\, t + H) \tag{5}
$$

$$
\mathrm{V}_\lambda(s_\tau) \doteq (1-\lambda) \sum_{n=1}^{H-1} \lambda^{n-1} \mathrm{V}_{\mathrm{N}}^n(s_\tau) + \lambda^{H-1} \mathrm{V}_{\mathrm{N}}^H(s_\tau) \tag{6}
$$

$\mathrm{V}_{\mathrm{R}}$은 지평까지의 보상만 더하므로 가치 모델이 필요 없고, 실험에서 "No value" 절제 조건으로 쓰인다. $\mathrm{V}_{\mathrm{N}}^k$는 $k$스텝까지 예측 보상을 쓰고 그 뒤를 $v_\psi$로 채운다. $k$가 작으면 가치 모델의 편향에, 크면 긴 궤적의 분산에 더 노출된다. $\mathrm{V}_\lambda$는 여러 $k$의 추정을 지수 가중 평균해 둘 사이를 조절한다. 식 (6)의 가중치를 더하면 $(1-\lambda)\sum_{n=1}^{H-1}\lambda^{n-1} + \lambda^{H-1} = 1$이므로, 마지막 항의 $\lambda^{H-1}$은 유한 지평에서 잘린 꼬리의 가중치를 모아 정규화를 맞추는 역할을 한다.

식 (5)의 $\min$ 때문에 지평에 가까운 상태에서는 여러 $k$가 같은 추정으로 합쳐진다. 이를 식 (6)에 대입해 정리하면, 궤적 표본 하나에 대해 다음 재귀식을 얻는다.

$$
\mathrm{V}_\lambda(s_\tau) = r_\tau + \gamma\big((1-\lambda)\, v_\psi(s_{\tau+1}) + \lambda\, \mathrm{V}_\lambda(s_{\tau+1})\big), \qquad
\mathrm{V}_\lambda(s_{t+H}) = v_\psi(s_{t+H})
$$

모든 $k$에 대한 $\mathrm{V}_{\mathrm{N}}^k$를 따로 계산할 필요 없이 뒤에서 앞으로 한 번 훑으면 된다.

```python
def lambda_return(reward, value, gamma=0.99, lam=0.95):
    # reward[i], value[i]: 상상 시점 t+i의 예측값, i = 0..H (길이 H+1)
    H = len(value) - 1
    ret = [None] * (H + 1)
    ret[H] = value[H]  # 식 (5)의 보상 합이 비고 v_psi(s_{t+H})만 남는다
    for i in reversed(range(H)):
        bootstrap = (1 - lam) * value[i + 1] + lam * ret[i + 1]
        ret[i] = reward[i] + gamma * bootstrap
    return ret
```

행동 학습 한 번의 실행 순서는 다음과 같다.

```text
입력: 경험 시퀀스에서 표현 모델로 계산한 상태 s_t (theta 고정)

for tau = t, ..., t+H-1:
    a_tau     = tanh(mu_phi(s_tau) + sigma_phi(s_tau) * eps)
    s_{tau+1} ~ q_theta(s_{tau+1} | s_tau, a_tau)      # 재매개변수화 표본

r_tau = E[q_theta(r_tau | s_tau)],  v_tau = v_psi(s_tau)   (tau = t..t+H)
V     = lambda_return(r, v)

phi 갱신: sum(V)를 키운다. 기울기는 V -> (r, v) -> s -> a -> phi
psi 갱신: sum(0.5 * (v_psi(s_tau) - stop_grad(V_tau))^2)를 줄인다
```

구현에서 어긋나기 쉬운 지점은 다음과 같다.

- **보상의 시점.** $r_\tau$는 $s_\tau$에서 예측하며, 식 (5)의 합은 $r_\tau$부터 $r_{h-1}$까지다. $s_h$의 보상을 합에 넣으면 $v_\psi(s_h)$와 중복된다.
- **마지막 상태의 목표값.** $\mathrm{V}_\lambda(s_{t+H})$는 $v_\psi(s_{t+H})$ 자신이라 그 스텝의 회귀 오차는 0이다. 가치 모델은 그 앞의 상태에서만 학습 신호를 받는다.
- **식 (2)의 인덱스.** 가치 모델의 정의는 좌변의 상태와 우변의 합에 같은 $\tau$를 쓴다. 구현은 출발 상태와 합의 인덱스를 구분한 식 (5)를 기준으로 삼는 편이 명확하다.
- **학습률.** 알고리즘 1은 $\alpha$ 하나로 적지만, 실제 설정은 세계 모델 $6 \times 10^{-4}$, 가치 모델과 행동 모델 각각 $8 \times 10^{-5}$다.
- **행동 평균의 범위.** 평균에는 tanh를 적용한 뒤 스케일 인자 5를 곱하고, 표준편차에는 softplus를 쓴다. 이 스케일은 바깥쪽 tanh를 지난 행동 분포가 포화 영역까지 갈 수 있게 한다.

연속 제어의 기본값은 $H = 15$, $\gamma = 0.99$, $\lambda = 0.95$다. 길이 50의 시퀀스 50개를 뽑아 모든 $s_t$에서 상상을 시작하므로, 갱신 한 번에 50 × 50 = 2,500개의 궤적이 펼쳐진다. 기울기 노름은 100으로 제한하고, KL 항은 $\beta = 1$로 두되 3 free nats 아래에서 클리핑한다. 무작위 행동으로 모은 5개 에피소드로 시작해, 학습 100스텝과 에피소드 1개 수집을 번갈아 수행한다. 저자들은 잠재 오버슈팅(latent overshooting), 행동 모델의 엔트로피 보너스, 가치 모델의 타깃 네트워크가 필요하지 않았다고 보고한다.

이 절에 쓰인 식의 유도는 [몬테카를로와 TD: 표본으로 가치 추정하기](/posts/math-rl-monte-carlo-td/)에서 다룬다.

## 가치 모델을 뺀 Dreamer와 PlaNet이 실패하는 과제

가치 모델의 효과는 상상 지평을 바꿔 가며 세 방법을 비교해 확인한다. 가치 모델을 쓰는 Dreamer, $\mathrm{V}_{\mathrm{R}}$만 최대화하는 No value, 온라인 계획을 쓰는 PlaNet이다. 모두 픽셀 재구성으로 표현을 학습하고 행동 반복(action repeat)은 2다.

![상상 지평 길이에 따른 Dreamer, No value, PlaNet의 최종 성능](/assets/img/posts/dream-to-control-learning-behaviors-by-latent-im/figure4.png){: w="800" }
_그림 3. Cartpole Swingup, Cheetah Run, Quadruped Walk, Walker Walk에서 지평 길이를 바꾼 결과다. 곡선의 높이와 함께 지평에 따라 성능이 얼마나 흔들리는지를 본다. (논문 Figure 4)_

논문은 가치 모델이 있을 때 지평 길이에 더 강건하고, 짧은 지평에서도 성능이 좋다고 보고한다. 이 차이는 Cartpole Swingup과 Cheetah Run에서 뚜렷하다. Dreamer의 곡선은 지평 5부터 40까지 크게 변하지 않지만, No value는 지평이 짧을수록 대체로 낮다. 강건성이 모든 지평에서의 우위를 뜻하지는 않는다. Quadruped Walk에서는 지평 5 이하일 때 Dreamer의 점수도 크게 낮고, Walker Walk에서는 지평 40에서 Dreamer가 두 대안보다 낮다. 지평을 20으로 맞춘 전체 과제 비교에서는 Dreamer가 20개 중 16개에서 두 대안을 앞섰고 4개는 비겼다.

차이는 과제의 성격에 따라 갈린다. 지평 안의 보상만 최적화하는 방법은 Walker 계열처럼 즉각 반응으로 풀리는 과제에서는 성공하지만, Acrobot이나 Hopper처럼 긴 시간의 신용 할당(credit assignment)이 필요한 과제에서는 근시안적 행동에 머문다. 아래 점수표의 PlaNet 열에서도 같은 양상이 보인다. Walker Walk는 944.70인 반면 Hopper Stand는 5.96, Cartpole Swingup Sparse는 0.64다. Dreamer는 이 두 과제에서 923.72와 812.22를 얻었다. 다만 각 에이전트가 자기 정책으로 데이터를 모으므로, 완전히 동일한 세계 모델 위에서 행동 도출 방식만 바꾼 비교로 읽기는 어렵다.

## Dreamer 5×10⁶ 스텝과 D4PG 10⁸ 스텝의 과제별 점수

관측은 $64 \times 64 \times 3$ 이미지, 행동은 1~12차원이다. 에피소드는 1000스텝이고 보상은 0~1 범위다. Dreamer의 결과는 시드 5개의 평균이며, D4PG와 A3C의 점수는 Tassa et al. (2018)에서 가져왔다. PlaNet은 행동 반복을 2로 고정해 다시 실행했으므로 원래 논문의 점수와 다르다.

![20개 시각 제어 과제에서 Dreamer, PlaNet, D4PG, A3C의 성능 비교](/assets/img/posts/dream-to-control-learning-behaviors-by-latent-im/figure6.png){: w="800" }
_그림 4. 20개 과제의 점수 비교. 방법마다 환경 스텝 수가 다르고 A3C는 이미지가 아닌 상태를 입력으로 받는다. (논문 Figure 6)_

| 과제 | A3C (상태 입력, $10^8$) | D4PG (픽셀, $10^8$) | PlaNet (픽셀, $5 \times 10^6$) | Dreamer (픽셀, $5 \times 10^6$) |
|---|---:|---:|---:|---:|
| Acrobot Swingup | 41.90 | 91.70 | 3.21 | 365.26 |
| Cartpole Balance | 951.60 | 992.80 | 452.56 | 979.56 |
| Cartpole Balance Sparse | 857.40 | 1000.00 | 164.74 | 941.84 |
| Cartpole Swingup | 558.40 | 862.00 | 312.56 | 833.66 |
| Cartpole Swingup Sparse | 179.80 | 482.00 | 0.64 | 812.22 |
| Cheetah Run | 213.90 | 523.80 | 496.12 | 894.56 |
| Cup Catch | 104.70 | 980.50 | 455.98 | 962.48 |
| Finger Spin | 129.40 | 985.70 | 495.25 | 498.88 |
| Finger Turn Easy | 167.30 | 971.40 | 451.22 | 825.86 |
| Finger Turn Hard | 88.70 | 966.00 | 312.55 | 891.38 |
| Hopper Hop | 0.50 | 242.00 | 0.37 | 368.97 |
| Hopper Stand | 27.90 | 929.90 | 5.96 | 923.72 |
| Pendulum Swingup | 48.60 | 680.90 | 3.27 | 833.00 |
| Quadruped Run | − | − | 280.45 | 888.39 |
| Quadruped Walk | − | − | 238.90 | 931.61 |
| Reacher Easy | 95.60 | 967.40 | 468.50 | 935.08 |
| Reacher Hard | 39.70 | 957.10 | 187.02 | 817.05 |
| Walker Run | 191.80 | 567.20 | 626.25 | 824.67 |
| Walker Stand | 378.40 | 985.20 | 759.19 | 977.99 |
| Walker Walk | 311.00 | 968.30 | 944.70 | 961.67 |
| 평균 | 243.70 | 786.32 | 332.97 | 823.39 |

평균만 보면 Dreamer가 D4PG를 앞서지만 과제별 우열은 고르지 않다. Dreamer가 D4PG보다 높은 과제는 Acrobot Swingup, Cartpole Swingup Sparse, Cheetah Run, Hopper Hop, Pendulum Swingup, Walker Run이다. D4PG 점수가 있는 나머지 과제에서는 D4PG가 높으며, 대체로 두 방법 모두 높은 점수를 내는 과제들이다. 가장 큰 예외는 Finger Spin으로, Dreamer는 498.88에 그쳐 PlaNet의 495.25와 비슷하고 D4PG의 985.70에 크게 못 미친다.

평균의 비교 집합도 다르다. D4PG 열은 20개 과제 중 Quadruped 2개의 점수가 없어 평균 786.32가 18개 과제의 값이고, Dreamer의 823.39는 20개 전체의 평균이다. Dreamer의 Quadruped 점수 888.39와 931.61은 자체 평균보다 높다. 표의 값으로 같은 과제끼리 평균을 다시 내도 Dreamer가 높지만, 격차는 표의 평균이 보여 주는 것보다 작다.

학습에는 실행마다 Nvidia V100 GPU 1개와 CPU 코어 10개를 썼다. $10^6$ 환경 스텝당 Dreamer는 약 3시간, 온라인 계획을 쓰는 PlaNet은 11시간이 걸렸다. D4PG의 24시간은 비슷한 성능에 도달하기까지의 시간이므로 앞의 두 값과 비교 기준이 다르다. 데이터 효율을 읽을 때는 기준선의 스텝 수 표기에도 주의해야 한다. 논문 Figure 6의 범례와 부록 G의 표는 D4PG와 A3C를 $10^8$ 스텝으로 적지만, Figure 7과 8의 범례는 1e9 스텝으로 적는다. 여기서는 Figure 6과 부록 G의 값을 따랐다.

## 픽셀 재구성을 대조 학습이나 보상 예측으로 바꾼 결과

행동 학습 알고리즘은 보상을 예측하는 미분 가능한 동역학 모델이면 무엇과도 결합할 수 있다. 논문은 표현 학습 목적만 바꿔 세 조건을 비교한다.

- **픽셀 재구성:** 대부분의 과제에서 가장 좋다. 논문 Figure 8의 Finger Spin은 예외로, 대조 추정의 평균 곡선이 더 높다.
- **대조 추정:** 약 절반의 과제를 푼다. 논문은 이 하한이 효율적으로 추출할 수 있는 정보량에 한계가 있다는 점도 함께 언급한다.
- **보상 예측만 사용:** 실험한 범위에서는 충분하지 않았다. 더 많은 경험이 필요할 수 있다고 덧붙인다.

보상만으로 학습한 표현은 원리적으로 크고 다양한 데이터에서 충분할 수 있지만, 데이터가 유한하고 보상이 희소하면 관측에서 얻는 신호가 세계 모델을 개선할 가능성이 크다는 것이 논문의 설명이다. 표현에 따라 성능이 갈리는 결과는 행동 학습의 기울기 경로와 연결해 해석할 수 있다. 정책 기울기가 학습된 전이·보상 모델을 그대로 통과하므로, 표현이 놓친 정보는 기울기에도 나타나지 않는다. 논문은 이 비교를 근거로 표현 학습의 개선이 Dreamer의 과제 성능 향상으로 이어질 가능성이 크다고 본다.

## Atari와 DMLab으로 옮길 때 바뀌는 설정과 남는 한계

이산 행동과 조기 종료가 있는 환경은 Atari 일부 게임과 DeepMind Lab 레벨로 평가한다. 알고리즘의 골격은 같지만 여러 설정이 달라진다.

| 설정 | 연속 제어 | 이산 제어 |
|---|---|---|
| 상상 지평 $H$ | 15 | 10 |
| KL 계수 $\beta$ | 1 | 0.1 |
| 행동 분포 | tanh 변환 가우시안 | 범주형 분포 |
| 행동 표본의 기울기 | 재매개변수화 | straight-through |
| 탐색 | 최빈 행동에 $\mathrm{Normal}(0, 0.3)$ 잡음 | $\epsilon$-greedy, 처음 200,000 기울기 스텝 동안 0.4에서 0.1로 선형 감소 |
| 보상 처리 | 0~1 범위의 보상 | tanh로 범위 제한 |
| 할인 인자 | $\gamma = 0.99$ | 잠재 상태에서 예측 |

조기 종료는 할인 인자의 예측으로 처리한다. 이진 분류기를 0과 $\gamma$의 소프트 레이블로 학습하고, 식 (7)과 (8)의 각 시점에 예측 할인 인자의 누적곱을 가중치로 곱한다. 상상 궤적이 이미 끝났을 가능성이 큰 시점일수록 정책과 가치의 학습에 적게 기여한다.

논문은 Dreamer가 선택한 Atari 게임들과 DMLab의 물체 수집 레벨에서 성공적인 행동을 학습했다고 보고한다. 그러나 저자들은 세계 모델만으로 학습하는 에이전트가 이 영역에서 아직 경쟁력이 없다고 밝히며, 전체 Atari 게임과 DMLab 레벨로 확장하기 위한 과제로 표현 학습을 든다. 시각적으로 더 복잡한 환경으로의 확장도 후속 연구로 남긴다.

행동 반복에 대한 결론도 범위가 좁다. 1, 2, 4를 비교해 전반적으로 2가 가장 좋았다고 보고하지만, 이 실험은 시드 2개와 이전 하이퍼파라미터 설정으로 수행됐다. 연속 제어 전 과제에 같은 하이퍼파라미터를 쓴 점은 과제별 조정 부담이 작다는 근거가 된다. 반면 이산 제어에서 지평, KL 계수, 보상 처리를 함께 바꿨으므로, 환경의 성격이 달라지면 세계 모델과 상상 설정을 다시 맞춰야 할 수 있다.
