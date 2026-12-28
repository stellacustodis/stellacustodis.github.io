---
title: "Proximal Policy Optimization Algorithms"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/proximal-policy-optimization-algorithms/
categories:
  - AI
  - Paper Review
tags: [paper-review, reinforcement-learning, policy-gradient, ppo, trpo]
description: "확률비를 잘라낸 대리 목적함수로 같은 데이터를 여러 에폭 재사용하는 PPO를 식 전개, 학습 루프, MuJoCo·Atari 실험 결과로 정리한다."
related: [math-policy-gradient, math-rl-trust-region, adam-a-method-for-stochastic-optimization]
paper:
  authors: "John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov"
  venue: "arXiv 2017"
  institutions: ["OpenAI"]
  notable_authors: ["Alec Radford", "John Schulman"]
  arxiv: "https://arxiv.org/abs/1707.06347"
---

정책 경사(policy gradient) 방법은 보통 수집한 데이터 샘플마다 기울기 갱신을 한 번만 한다. PPO(proximal policy optimization)는 새 정책과 이전 정책의 확률비를 잘라낸 대리(surrogate) 목적함수를 써서, 같은 데이터로 여러 에폭의 미니배치 갱신을 하도록 만든 방법이다. 목표는 TRPO(trust region policy optimization)의 데이터 효율과 안정성을 1차 최적화만으로 얻는 것이며, 논문은 MuJoCo 연속 제어, Roboschool 휴머노이드, Atari 49종에서 이를 시험한다.

## 궤적 재사용을 막는 파괴적 갱신과 TRPO의 제약식

상태 $s_t$에서 행동 $a_t$를 뽑는 확률적 정책을 $\pi_\theta(a_t \mid s_t)$, 시점 $t$의 어드밴티지(advantage) 추정치를 $\hat{A}_t$라 하자. $\hat{\mathbb{E}}_t[\cdot]$는 유한한 배치에 대한 경험적 평균이다. 가장 널리 쓰이는 정책 경사 추정량은 다음과 같다.

$$
\hat{g} = \hat{\mathbb{E}}_t\left[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\hat{A}_t\right] \tag{1}
$$

자동 미분을 쓰는 구현은 미분했을 때 $\hat{g}$가 나오는 목적함수를 세운다.

$$
L^{PG}(\theta) = \hat{\mathbb{E}}_t\left[\log \pi_\theta(a_t \mid s_t)\,\hat{A}_t\right] \tag{2}
$$

데이터를 아끼려면 같은 궤적으로 $L^{PG}$를 여러 번 최적화하고 싶어진다. 논문은 이 방식에 충분한 근거가 없고, 실험적으로도 정책이 파괴적으로 크게 바뀌는 일이 잦다고 지적한다. 식 (2)의 형태를 보면 $\theta$가 수집 시점의 값에서 멀어져도 배치는 그대로이고, 이동량을 억제하는 항도 없다.

TRPO는 이동량을 제약으로 묶는다. 갱신 전 파라미터를 $\theta_{\text{old}}$라 하면 다음 문제를 푼다.

$$
\underset{\theta}{\text{maximize}}\quad \hat{\mathbb{E}}_t\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}\hat{A}_t\right] \tag{3}
$$

$$
\text{subject to}\quad \hat{\mathbb{E}}_t\left[\mathrm{KL}\left[\pi_{\theta_{\text{old}}}(\cdot \mid s_t), \pi_\theta(\cdot \mid s_t)\right]\right] \le \delta \tag{4}
$$

실제로는 목적함수를 1차로, 제약을 2차로 근사한 뒤 켤레 기울기법(conjugate gradient)으로 푼다. 논문이 꼽는 TRPO의 약점은 구현이 비교적 복잡하다는 점, 그리고 드롭아웃처럼 노이즈가 있는 구조나 정책·가치 함수의 파라미터 공유와 호환되지 않는다는 점이다.

TRPO를 뒷받침하는 이론이 직접 권하는 형태는 제약보다 페널티에 가깝다.

$$
\underset{\theta}{\text{maximize}}\quad \hat{\mathbb{E}}_t\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}\hat{A}_t - \beta\,\mathrm{KL}\left[\pi_{\theta_{\text{old}}}(\cdot \mid s_t), \pi_\theta(\cdot \mid s_t)\right]\right] \tag{5}
$$

상태에 대한 평균 KL 대신 최대 KL을 쓴 대리 목적함수가 정책 성능의 하한이 된다는 것이 그 근거다. 식 (5)는 제약이 없어 SGD로 바로 풀 수 있지만 $\beta$를 정하기 어렵다. 문제마다 적절한 값이 다르고, 한 문제 안에서도 학습이 진행되면서 특성이 변한다. 논문은 고정 $\beta$와 SGD의 조합만으로는 TRPO의 단조 개선을 모사하기에 부족하다고 보고, 클리핑과 적응형 페널티라는 두 가지 수정을 제시한다.

## 확률비를 1±ε에서 자르고 다시 min을 씌운 목적함수

확률비를 $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{old}}}(a_t \mid s_t)$로 두면 $r_t(\theta_{\text{old}}) = 1$이고, TRPO의 목적함수는 다음과 같이 쓸 수 있다.

$$
L^{CPI}(\theta) = \hat{\mathbb{E}}_t\left[r_t(\theta)\,\hat{A}_t\right] \tag{6}
$$

위첨자 CPI는 이 목적함수가 제안된 보수적 정책 반복(conservative policy iteration)을 가리킨다. 식 (6)을 미분하면 $\nabla_\theta r_t = r_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$이므로 $\theta = \theta_{\text{old}}$에서의 기울기는 식 (1)의 $\hat{g}$와 같다. 차이는 $\theta$가 $\theta_{\text{old}}$를 벗어난 뒤에 생긴다. 제약 없이 $L^{CPI}$를 최대화하면 $\hat{A}_t > 0$인 행동의 비율을 계속 키우는 쪽이 이득이라 갱신이 지나치게 커진다.

PPO의 주된 목적함수는 이 유인을 샘플 단위로 끊는다.

$$
L^{CLIP}(\theta) = \hat{\mathbb{E}}_t\left[\min\left(r_t(\theta)\hat{A}_t,\ \operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right] \tag{7}
$$

$\epsilon$은 하이퍼파라미터이며 논문은 0.2를 예로 든다. 식 (7)의 한 항을 $\hat{A}_t$의 부호로 나누어 전개하면 동작이 드러난다.

$$
\min(\cdot,\cdot) =
\begin{cases}
\hat{A}_t \cdot \min\left(r_t(\theta),\ 1+\epsilon\right), & \hat{A}_t > 0 \\
\hat{A}_t \cdot \max\left(r_t(\theta),\ 1-\epsilon\right), & \hat{A}_t < 0
\end{cases}
$$

좋은 행동($\hat{A}_t > 0$)은 확률비가 $1+\epsilon$을 넘는 순간 항이 상수가 되어 기울기가 0이 된다. 나쁜 행동($\hat{A}_t < 0$)은 확률비가 $1-\epsilon$ 아래로 내려가면 마찬가지로 기울기가 사라진다. 두 경우 모두 목적함수가 좋아지는 방향으로 이미 충분히 움직인 샘플만 갱신에서 빠진다.

바깥의 $\min$이 필요한 이유는 반대 방향으로 벗어난 샘플에서 나온다. $\min$ 없이 $\operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t$만 쓴다면, 좋은 행동의 확률비가 $1-\epsilon$보다 작아졌을 때에도 항이 상수가 되어 이를 되돌릴 기울기가 없다. $\min$을 씌우면 이 구간에서 $r_t\hat{A}_t$가 선택되어 기울기가 살아 있다. 확률비의 변화가 목적함수를 좋게 만들 때는 무시하고 나쁘게 만들 때는 반영한다는 논문의 설명이 이 비대칭을 가리킨다.

$\min$은 항상 $L^{CLIP}(\theta) \le L^{CPI}(\theta)$를 보장하므로 $L^{CLIP}$은 자르지 않은 목적함수의 비관적 하한이 된다. $r_t = 1$ 근처에서는 클리핑이 작동하지 않아 두 함수가 1차까지 일치한다.

![초기 정책과 갱신된 정책 사이를 선형 보간하며 잰 KL과 세 가지 대리 목적함수의 곡선](/assets/img/posts/proximal-policy-optimization-algorithms/figure2.png){: w="700" }
_그림 1. Hopper-v1의 첫 정책 갱신 방향을 따라 보간한 결과. 가로축 0이 초기 정책, 1이 갱신된 정책이다. 갱신된 정책은 초기 정책과의 KL이 약 0.02이고, 이 지점에서 L^CLIP이 최대가 된다. (논문 Figure 2)_

갱신된 정책을 지나 같은 방향으로 더 나아가면 $L^{CPI}$(주황)는 계속 커지고, $\min$ 없이 자르기만 한 곡선(초록)은 거의 평평해진다. $L^{CLIP}$(빨강)만 내려가므로, 지나치게 큰 갱신에는 페널티가 붙는 셈이다.

## 목표 KL에 맞춰 β를 두 배·절반으로 바꾸는 대안

두 번째 수정은 식 (5)의 페널티를 유지하면서 $\beta$를 매 갱신마다 조정한다. 논문은 이를 클리핑 대신 쓰거나 클리핑과 함께 쓸 수 있는 방법으로 소개한다. 먼저 여러 에폭의 미니배치 SGD로 다음을 최적화한다.

$$
L^{KLPEN}(\theta) = \hat{\mathbb{E}}_t\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}\hat{A}_t - \beta\,\mathrm{KL}\left[\pi_{\theta_{\text{old}}}(\cdot \mid s_t), \pi_\theta(\cdot \mid s_t)\right]\right] \tag{8}
$$

그다음 실제로 발생한 평균 KL인 $d = \hat{\mathbb{E}}_t[\mathrm{KL}[\pi_{\theta_{\text{old}}}(\cdot \mid s_t), \pi_\theta(\cdot \mid s_t)]]$를 목표값 $d_{\text{targ}}$와 비교한다.

- $d < d_{\text{targ}}/1.5$이면 $\beta \leftarrow \beta/2$
- $d > d_{\text{targ}} \times 1.5$이면 $\beta \leftarrow \beta \times 2$

바뀐 $\beta$는 다음 갱신부터 적용된다. 따라서 이번 갱신의 KL이 목표에서 크게 벗어나는 것 자체는 막지 못한다. 논문도 그런 갱신이 가끔 나타나지만 드물고 $\beta$가 빠르게 적응한다고 설명한다. 1.5와 2는 경험적으로 고른 값이지만 알고리즘이 여기에 크게 민감하지 않고, $\beta$의 초깃값도 곧 조정되므로 실제로는 중요하지 않다고 한다. 성능은 클리핑보다 낮았고, 논문은 이 변형을 중요한 비교 기준으로 남겨 둔다.

## 길이 T 세그먼트를 모아 K 에폭 도는 학습 루프

정책과 가치 함수가 신경망 파라미터를 공유하면 두 손실을 하나로 합쳐야 한다. 여기에 탐색을 위한 엔트로피 보너스를 더한 전체 목적함수는 다음과 같다.

$$
L_t^{CLIP+VF+S}(\theta) = \hat{\mathbb{E}}_t\left[L_t^{CLIP}(\theta) - c_1 L_t^{VF}(\theta) + c_2 S[\pi_\theta](s_t)\right] \tag{9}
$$

$L_t^{VF} = (V_\theta(s_t) - V_t^{\text{targ}})^2$는 가치 함수의 제곱 오차이고 $S$는 엔트로피 보너스이며, $c_1$과 $c_2$는 각 항의 계수다. 최대화하는 식이므로 오차에는 음의 부호가, 엔트로피에는 양의 부호가 붙는다. 손실을 최소화하는 옵티마이저를 쓴다면 세 항의 부호를 모두 뒤집어야 한다. 파라미터를 공유하지 않으면 $c_1$은 두 네트워크의 균형에 관여하지 않는다.

어드밴티지는 길이 $T$의 세그먼트 밖을 보지 않는 추정량으로 계산한다. 논문은 절단된 일반화 어드밴티지 추정(generalized advantage estimation, GAE)을 쓰며, 기본 단위는 시간차 오차다.

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t) \tag{12}
$$

여기서 $r_t$는 확률비 $r_t(\theta)$가 아니라 **보상**이다. 논문이 같은 문자를 두 의미로 쓰므로 코드에서는 변수명을 분리하는 편이 안전하다. 논문 식 (11)의 구조를 합으로 풀어쓰면 다음과 같다.

$$
\hat{A}_t = \sum_{l=0}^{T-1-t} (\gamma\lambda)^l\,\delta_{t+l}
$$

$\lambda$가 작을수록 먼 시점의 $\delta$가 덜 반영된다. $\lambda = 1$이면 중간의 $V$ 항들이 서로 소거되어 할인 보상의 합에 $\gamma^{T-t}V(s_T)$를 더하고 $V(s_t)$를 뺀 형태, 곧 논문 식 (10)의 추정량이 된다.

> 논문에 인쇄된 식 (10)과 (11)의 마지막 항 지수는 $T-t+1$이다. 그러나 $r_{t+l}$과 $\delta_{t+l}$의 할인 지수가 $l$이라는 앞 항들의 규칙을 마지막 시점 $T-1$에 적용하면 지수는 $T-t-1$이 된다. 이 값이라야 식 (10)에서 뒤따르는 $V(s_T)$의 지수 $T-t$와도 이어진다. 인쇄된 지수를 그대로 옮기지 말고 아래처럼 재귀로 계산하면 이 문제를 피할 수 있다.
{: .prompt-warning }

```python
def truncated_gae(rewards, values, gamma, lam):
    # rewards: 길이 T, values: 길이 T+1 (마지막 원소는 V(s_T))
    T = len(rewards)
    adv = [0.0] * T
    running = 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] - values[t]  # 식 (12)
        running = delta + gamma * lam * running                 # 식 (11)의 재귀형
        adv[t] = running
    return adv
```

이 식들은 세그먼트가 에피소드 중간에서 끊기는 상황을 $V(s_T)$로 보완한다. 세그먼트 안에서 에피소드가 끝나는 경우의 처리와 $V_t^{\text{targ}}$의 계산법은 식 (9)~(12)에 나타나지 않으므로 구현에서 따로 정해야 한다.

아래 루프는 논문의 Algorithm 1에 식 (7)과 (9)를 대입하고, 확률비 계산에 필요한 로그 확률 저장을 덧붙인 것이다.

```text
반복:
    N개 액터가 각각 π_θold로 T 타임스텝 실행
        logp_old = log π_θold(a_t | s_t) 저장
        advantage = truncated_gae(...)

    K 에폭 동안, 크기 M (≤ N·T)인 미니배치마다:
        ratio  = exp(log π_θ(a | s) - logp_old)                  # [M]
        surr   = min(ratio * advantage,
                     clip(ratio, 1-ε, 1+ε) * advantage)          # [M]
        target = mean(surr - c1 * (V_θ(s) - V_targ)^2 + c2 * S)  # 스칼라
        target을 키우는 방향으로 θ를 SGD 또는 Adam으로 갱신

    θ_old ← θ
```

식의 구조에서 따라 나오는 구현상의 주의점은 세 가지다.

- $\theta_{\text{old}}$는 $K$ 에폭이 모두 끝난 뒤에만 바꾼다. 미니배치마다 갱신하면 매번 확률비가 1에서 시작해 클리핑이 작동하지 않는다.
- $\min$과 $\operatorname{clip}$은 샘플별로 적용한 뒤 평균을 낸다. 평균을 먼저 내면 어드밴티지 부호에 따른 비대칭이 사라진다.
- 확률비를 로그 확률의 차로 계산하는 것과 로그 공간에서 클리핑하는 것은 다르다. 논문은 후자도 시도했지만 더 낫지 않았다고 보고한다.

도메인별 설정은 차이가 크다. `—`는 논문의 해당 하이퍼파라미터 표에 항목이 없다는 뜻이다.

| 하이퍼파라미터 | MuJoCo (Table 3) | Roboschool (Table 4) | Atari (Table 5) |
|---|---|---|---|
| Horizon $T$ | 2048 | 512 | 128 |
| Adam 스텝 크기 | $3 \times 10^{-4}$ | KL 목표값에 따라 조정 | $2.5 \times 10^{-4} \times \alpha$ |
| 에폭 수 $K$ | 10 | 15 | 3 |
| 미니배치 크기 $M$ | 64 | 4096 | 32 × 8 |
| 할인율 $\gamma$ | 0.99 | 0.99 | 0.99 |
| GAE $\lambda$ | 0.95 | 0.95 | 0.95 |
| 액터 수 $N$ | — | 32 (locomotion), 128 (flagrun) | 8 |
| 클리핑 $\epsilon$ | — | — | $0.1 \times \alpha$ |
| $c_1$, $c_2$ | — | — | 1, 0.01 |
| 행동 분포의 log 표준편차 | — | LinearAnneal(−0.7, −1.6) | — |

$\alpha$는 학습 동안 1에서 0으로 선형 감소하므로 Atari에서는 스텝 크기와 클리핑 폭이 함께 줄어든다. MuJoCo 실험은 정책과 가치 함수를 분리하고 엔트로피 보너스를 쓰지 않으며, $\epsilon$은 다음 비교에서 탐색한다.

## 억제 항이 없으면 -0.39, 클리핑 ε = 0.2에서 0.82

대리 목적함수 비교에는 OpenAI Gym의 MuJoCo 과제 7종(HalfCheetah, Hopper, InvertedDoublePendulum, InvertedPendulum, Reacher, Swimmer, Walker2d, 모두 v1)을 썼다. 정책은 64 유닛 은닉층 두 개와 tanh를 쓰는 MLP로, 가우시안 분포의 평균을 출력한다. 과제마다 100만 타임스텝을 학습하고 시드 3개를 돌렸다. 점수는 마지막 100 에피소드의 평균 총보상을 환경별로 무작위 정책이 0, 최고 결과가 1이 되도록 정규화한 뒤 21회 실행에 대해 평균한 값이다. 적응형 KL의 $\beta$는 1에서 시작한다.

| 목적함수 | 설정 | 평균 정규화 점수 |
|---|---|---:|
| 클리핑·페널티 없음 | — | -0.39 |
| 클리핑 | $\epsilon = 0.1$ | 0.76 |
| **클리핑** | $\epsilon = 0.2$ | **0.82** |
| 클리핑 | $\epsilon = 0.3$ | 0.70 |
| 적응형 KL | $d_{\text{targ}} = 0.003$ | 0.68 |
| 적응형 KL | $d_{\text{targ}} = 0.01$ | 0.74 |
| 적응형 KL | $d_{\text{targ}} = 0.03$ | 0.71 |
| 고정 KL | $\beta = 0.3$ | 0.62 |
| 고정 KL | $\beta = 1$ | 0.71 |
| 고정 KL | $\beta = 3$ | 0.72 |
| 고정 KL | $\beta = 10$ | 0.69 |

각 방식의 최고 설정끼리 비교하면 클리핑이 가장 높다. 다만 이 우위는 $\epsilon$에 달려 있다. $\epsilon = 0.3$의 0.70은 적응형 KL의 최고값 0.74와 고정 KL의 최고값 0.72보다 낮다. 아무 억제도 없는 설정의 음수 점수는 HalfCheetah 한 환경에서 초기 무작위 정책보다 나쁜 결과가 나온 영향이므로, 7종 모두에서 학습이 무너졌다는 뜻으로 읽으면 안 된다.

다른 알고리즘과의 비교에는 $\epsilon = 0.2$를 고정해 썼다. 상대는 튜닝된 TRPO, 교차 엔트로피 방법(CEM), KL에 따라 Adam 스텝 크기를 조정하는 기본 정책 경사, A2C, 신뢰 영역을 더한 A2C다. 논문은 PPO가 거의 모든 연속 제어 환경에서 이전 방법들을 앞선다고 보고한다. 학습 곡선을 환경별로 보면 Swimmer에서는 TRPO가 PPO보다 높고, Hopper와 InvertedPendulum에서는 학습 후반에 일부 방법이 PPO와 비슷한 수준에 이른다.

![MuJoCo 7개 환경에서 PPO와 비교 알고리즘들의 학습 곡선](/assets/img/posts/proximal-policy-optimization-algorithms/figure3.jpg){: w="800" }
_그림 2. MuJoCo 7개 환경에서 100만 타임스텝 동안의 학습 곡선. 보라색이 클리핑을 쓴 PPO다. (논문 Figure 3)_

고차원 제어 사례로는 Roboschool의 3D 휴머노이드 과제 세 가지를 학습했다. 전진 보행, 200 타임스텝마다 또는 목표 도달 시 위치가 바뀌는 목표물 추적, 그리고 큐브에 맞으면서 바닥에서 일어나야 하는 추적 과제다. 여기서는 PPO의 학습 곡선만 제시되므로 다른 알고리즘에 대한 우위의 근거는 아니다.

## Atari 49종에서 갈린 학습 속도와 최종 점수

Atari 실험은 A2C, ACER, PPO에 같은 정책 네트워크 구조를 썼고, A2C와 ACER에는 이 벤치마크에 맞춰 튜닝한 하이퍼파라미터를 적용했다. 게임별 승자는 세 번 실행한 평균으로 정한다.

| 평가 지표 | A2C | ACER | PPO | 무승부 |
|---|---:|---:|---:|---:|
| 학습 전체 기간의 에피소드 평균 보상 | 1 | 18 | **30** | 0 |
| 마지막 100 에피소드의 평균 보상 | 1 | **28** | 19 | 1 |

첫 지표는 빨리 배우는 알고리즘에, 둘째 지표는 최종 성능이 높은 알고리즘에 유리하다. PPO는 학습 전체 기간 기준으로 가장 많은 30개 게임을 이겼지만, 마지막 100 에피소드 기준으로는 19개로 ACER의 28개에 뒤진다. 서론은 PPO가 표본 복잡도에서 A2C보다 크게 낫고, ACER와는 비슷하면서 훨씬 단순하다고 요약한다. 이 요약은 두 지표의 순위가 엇갈린다는 점과 함께 읽어야 한다.

승수는 격차의 크기를 담지 않는다. 40M 게임 프레임(10M 타임스텝) 학습 후 마지막 100 에피소드의 평균 점수를 몇 게임만 뽑으면 다음과 같다. 굵은 글씨는 행별 최고값이다.

| 게임 | A2C | ACER | PPO |
|---|---:|---:|---:|
| Kangaroo | 45.3 | 50.0 | **9928.7** |
| Zaxxon | 16.3 | 29.0 | **5008.7** |
| Enduro | 0.0 | 0.0 | **758.3** |
| Gopher | 1500.9 | **37802.3** | 2932.9 |
| VideoPinball | 19735.9 | **156225.6** | 37389.0 |
| Breakout | 303.0 | **456.4** | 274.8 |
| BeamRider | 3031.7 | **3863.3** | 1590.0 |

Kangaroo, Zaxxon, Enduro에서 A2C와 ACER의 점수는 모두 50.0 이하인데 PPO는 각각 9928.7, 5008.7, 758.3을 기록했다. 반대로 Gopher와 VideoPinball에서는 ACER가 PPO를 크게 앞서고, Breakout과 BeamRider에서는 PPO가 A2C보다도 낮다. 특정 게임이나 환경에 적용할 때 승수만으로 알고리즘을 고르기 어려운 이유다.

## 클리핑이 제약을 대신하지 못하는 지점

식 (7)은 확률비가 구간을 벗어날 **유인**을 없앨 뿐, 확률비를 구간 안에 가두지는 않는다. 어떤 샘플의 기울기가 0이 되어도 같은 $\theta$를 공유하는 다른 샘플의 기울기가 그 확률비를 더 밀어낼 수 있다. 식 (4)처럼 KL의 상한을 명시한 제약과는 성격이 다르므로, 구현에서 정책이 실제로 얼마나 움직였는지 알고 싶다면 적응형 페널티가 쓰는 $d$를 따로 재는 방법이 있다.

하한이라는 표현의 대상도 구분해야 한다. 논문의 서론은 클리핑한 목적함수가 정책 성능의 비관적 추정, 곧 하한을 이룬다고 소개한다. 그러나 식 (7)에서 바로 따라 나오는 것은 $L^{CLIP} \le L^{CPI}$, 즉 자르지 않은 대리 목적함수에 대한 하한이다. TRPO의 배경 이론에서 정책 성능의 하한으로 언급되는 것은 최대 KL을 쓴 대리 목적함수이며, 클리핑한 목적함수가 같은 보장을 물려받는다는 결론은 위 부등식만으로 나오지 않는다.

실험 근거의 범위는 다음과 같이 해석할 수 있다.

- $\epsilon$은 MuJoCo 7종에서 탐색했고, 같은 7종에서 다른 알고리즘과 비교했다. 목적함수별 점수표에는 21회 평균만 있고 분산이 없어, 0.70과 0.74 같은 가까운 값의 순위가 얼마나 안정적인지는 판단하기 어렵다.
- 점수표가 비교한 축은 목적함수의 종류와 $\epsilon$, $\beta$, $d_{\text{targ}}$다. 데이터 재사용량을 정하는 $K$는 Atari 3, MuJoCo 10, Roboschool 15로 다르지만, 그 영향은 이 비교에 포함되지 않는다.
- 초록은 표본 복잡도, 단순성, 벽시계 시간(wall-time) 사이의 균형을 장점으로 들지만, 위의 표와 학습 곡선은 모두 보상을 잰 것이다. 시간 비용을 비교하는 근거로는 쓸 수 없다.

얻는 것은 구현의 단순함이다. 논문의 설명대로 기존 정책 경사 구현에서 $L^{PG}$를 $L^{CLIP}$으로 바꾸고 갱신을 여러 번 반복하면 되며, 2차 근사와 켤레 기울기법이 필요 없다. 그 대가로 KL에 대한 명시적 제약을 포기하고, 갱신 폭의 조절을 $\epsilon$, $K$, 스텝 크기의 조합에 맡긴다.
