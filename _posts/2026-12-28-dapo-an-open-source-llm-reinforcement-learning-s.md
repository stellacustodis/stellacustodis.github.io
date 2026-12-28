---
title: "DAPO: An Open-Source LLM Reinforcement Learning System at Scale"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/dapo-an-open-source-llm-reinforcement-learning-s/
categories:
  - AI
  - Paper Review
tags: [paper-review, reinforcement-learning, llm, grpo, reasoning]
description: "GRPO의 엔트로피 붕괴와 보상 노이즈를 클리핑 상한 분리, 동적 샘플링, 토큰 수준 손실, 길이 페널티로 다룬 DAPO를 식과 Algorithm 1 중심으로 정리한다. Qwen2.5-32B로 AIME 2024 50점을 보고한 누적 비교의 해석 범위도 함께 살핀다."
related: [proximal-policy-optimization-algorithms, deepseek-r1-incentivizes-reasoning-in-llms-throu, training-language-models-to-follow-instructions]
paper:
  authors: "Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, et al."
  venue: "NeurIPS 2025"
  presentation: "Poster"
  institutions: ["ByteDance Seed", "Tsinghua University", "The University of Hong Kong"]
  url: "https://dapo-sia.github.io/"
  arxiv: "https://arxiv.org/abs/2503.14476"
---

DAPO(Decoupled Clip and Dynamic sAmpling Policy Optimization)는 긴 사고 사슬(long chain-of-thought)을 강화학습(reinforcement learning, RL)으로 학습시킬 때 GRPO에서 나타나는 엔트로피 붕괴, 보상 노이즈, 학습 불안정을 네 가지 수정으로 다룬다. Qwen2.5-32B 사전학습 모델에 적용한 결과는 AIME 2024에서 50점이다. 같은 기반 모델을 쓴 DeepSeek-R1-Zero-Qwen-32B의 47점보다 높고, 학습 스텝은 그 50%만 썼다고 보고한다.

점수는 평가 세트를 32번 반복해 평균한 avg@32 기준이다. 저자들은 알고리즘 외에 verl 프레임워크 기반 학습 코드와 데이터셋도 공개했다([프로젝트 페이지](https://dapo-sia.github.io/)).

## GRPO 그대로는 30점에 머문 Qwen2.5-32B

저자들이 Qwen2.5-32B에 GRPO(Group Relative Policy Optimization)를 그대로 적용한 첫 실행은 AIME에서 30점에 그쳤다. 논문은 원인으로 엔트로피 붕괴, 보상 노이즈, 학습 불안정을 꼽고, 산업 규모의 RL을 재현하는 데 필요한 세부가 R1 논문에서 빠졌을 수 있다고 본다.

[PPO](/posts/proximal-policy-optimization-algorithms/)는 가치 함수 $V$로 어드밴티지(advantage)를 추정한다. GRPO는 가치 함수를 없애고, 정답이 $a$인 질문 $q$ 하나에 대해 이전 정책 $\pi_{\theta_{\mathrm{old}}}$에서 응답 $G$개를 뽑아 그 안에서 보상을 정규화한다. $o_i$는 $i$번째 응답, $\lvert o_i\rvert$는 그 토큰 수, $R_i$는 응답의 보상이다.

$$
r_{i,t}(\theta)=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid q,o_{i,<t})},
\qquad
\hat{A}_{i,t}=\frac{R_i-\operatorname{mean}\left(\{R_i\}_{i=1}^{G}\right)}{\operatorname{std}\left(\{R_i\}_{i=1}^{G}\right)}
\tag{9}
$$

$r_{i,t}(\theta)$는 토큰 하나의 확률이 이전 정책 대비 몇 배가 되었는지를 나타내는 중요도 비율이다. $\hat{A}_{i,t}$의 우변에는 $t$가 없으므로 한 응답의 모든 토큰이 같은 어드밴티지를 받는다. 보상은 검증 가능한 정답과의 일치 여부로만 정한다. 맞으면 1, 틀리면 -1이다(식 (7)). 학습된 보상 모델을 쓰지 않는 근거로 논문은 보상 해킹(reward hacking)을 든다.

GRPO의 목적함수는 다음과 같다.

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta)=
\mathbb{E}_{(q,a)\sim\mathcal{D},\,\{o_i\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid q)}
\left[
\frac{1}{G}\sum_{i=1}^{G}\frac{1}{\lvert o_i\rvert}\sum_{t=1}^{\lvert o_i\rvert}
\left(
\min\left(r_{i,t}(\theta)\hat{A}_{i,t},\;
\operatorname{clip}\left(r_{i,t}(\theta),1-\varepsilon,1+\varepsilon\right)\hat{A}_{i,t}\right)
-\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
\right)
\right]
\tag{5}
$$

DAPO는 이를 다음 식으로 바꾼다.

$$
\mathcal{J}_{\mathrm{DAPO}}(\theta)=
\mathbb{E}_{(q,a)\sim\mathcal{D},\,\{o_i\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid q)}
\left[
\frac{1}{\sum_{i=1}^{G}\lvert o_i\rvert}\sum_{i=1}^{G}\sum_{t=1}^{\lvert o_i\rvert}
\min\left(r_{i,t}(\theta)\hat{A}_{i,t},\;
\operatorname{clip}\left(r_{i,t}(\theta),1-\varepsilon_{\mathrm{low}},1+\varepsilon_{\mathrm{high}}\right)\hat{A}_{i,t}\right)
\right]
$$

$$
\text{s.t.}\quad
0<\left\lvert\left\{o_i\mid \operatorname{is\_equivalent}(a,o_i)\right\}\right\rvert<G
\tag{8}
$$

먼저 KL 항이 사라졌다. 이 항은 정책이 고정된 참조 정책 $\pi_{\mathrm{ref}}$에서 멀어지는 정도에 벌점을 주며, [RLHF](/posts/training-language-models-to-follow-instructions/)에서는 정책을 초기 모델 근처에 잡아 두는 역할을 한다. 긴 추론을 학습하는 모델은 분포가 초기 모델에서 크게 벗어날 수 있으므로 논문은 이 제약이 필요 없다고 보고 제거한다. 나머지 변경은 네 가지다.

| 바꾼 곳 | GRPO, 식 (5) | DAPO, 식 (8) | 겨냥한 현상 |
|---|---|---|---|
| 클리핑 상한 | $1+\varepsilon$ | $1+\varepsilon_{\mathrm{high}}$ | 엔트로피 붕괴 |
| 질문 선별 | 제약 없음 | 정답 수가 0도 $G$도 아닌 질문만 사용 | 그래디언트가 0인 질문 |
| 손실 평균 | 응답별 평균을 다시 평균 | 그룹 전체 토큰으로 평균 | 긴 응답 속 토큰의 과소 반영 |
| 보상 $R_i$ | 정답 여부 | 정답 여부에 길이 페널티를 더함 | 길이 초과 응답의 보상 노이즈 |

## 확률 0.01인 토큰을 묶어 두는 클리핑 상한

기본 PPO나 GRPO로 학습하면 정책의 엔트로피가 빠르게 떨어지고, 일부 그룹에서는 샘플링한 응답이 거의 똑같아진다. 논문은 그 원인 중 하나로 클리핑 상한을 지목한다.

식 (8)의 $\min$ 항을 어드밴티지 부호로 나눠 풀어쓰면 상한과 하한이 맡는 역할이 갈린다.

$$
\min\left(r\hat{A},\operatorname{clip}(r,1-\varepsilon_{\mathrm{low}},1+\varepsilon_{\mathrm{high}})\hat{A}\right)=
\begin{cases}
\hat{A}\,\min\left(r,\,1+\varepsilon_{\mathrm{high}}\right), & \hat{A}>0\\
\hat{A}\,\max\left(r,\,1-\varepsilon_{\mathrm{low}}\right), & \hat{A}<0
\end{cases}
$$

$\varepsilon_{\mathrm{high}}$는 확률을 올리려는 토큰에만, $\varepsilon_{\mathrm{low}}$는 확률을 내리려는 토큰에만 작용한다. $\hat{A}>0$인 토큰은 $r$이 $1+\varepsilon_{\mathrm{high}}$를 넘었을 때, $\hat{A}<0$인 토큰은 $r$이 $1-\varepsilon_{\mathrm{low}}$보다 작아졌을 때 값이 상수가 되어 그래디언트를 만들지 않는다. 각각 반대쪽 경계를 벗어난 경우에는 클리핑되지 않은 $r\hat{A}$가 선택되므로 그래디언트가 그대로 남는다.

상한은 비율에 걸리므로 허용되는 절대 증가량 $\varepsilon\,\pi_{\theta_{\mathrm{old}}}$는 원래 확률에 비례한다. 논문의 예시에서 $\varepsilon=0.2$이면 확률 0.01인 토큰의 상한은 0.012이고, 0.9인 토큰의 상한은 1.08이다. 확률은 1을 넘을 수 없으므로 후자에는 상한이 사실상 없다. 이미 유력한 토큰은 0.999까지도 자유롭게 오르지만, 드물게 뽑힌 탐색 토큰은 보상이 좋아도 조금밖에 오르지 못한다.

논문은 상한에 걸린 토큰의 평균 확률이 0.2 미만으로 낮았다는 관찰을 이 해석의 근거로 제시한다. 그림 1의 (a)를 보면 이 값은 학습 초반에 약 0.35까지 치솟았다가 곧 떨어져 이후에는 대체로 0.2 아래에 머문다. 본문의 0.2 미만은 학습 전 구간이 아니라 초반 봉우리를 지난 뒤의 양상으로 읽어야 그림과 맞는다.

![상한에 걸린 토큰의 평균 확률과 정확도 1인 샘플의 비율](/assets/img/posts/dapo-an-open-source-llm-reinforcement-learning-s/figure3.png){: w="800" }
_그림 1. (a)는 상한에 걸린 토큰의 평균 확률, (b)는 정확도가 1인 프롬프트의 비율로 세로축에는 avg@32가 100%인 샘플로 표기되어 있다. (a)는 Clip-Higher의 근거이고, (b)는 뒤에서 다룰 동적 샘플링의 근거다. (논문 Figure 3)_

Clip-Higher는 상한과 하한을 분리해 상한만 넓힌다. 실험 값은 $\varepsilon_{\mathrm{low}}=0.2$, $\varepsilon_{\mathrm{high}}=0.28$이다. 하한을 함께 넓히지 않는 이유는 위 전개의 $\hat{A}<0$ 경우에서 드러난다. $\varepsilon_{\mathrm{low}}$를 키우면 토큰 확률을 더 깊이 끌어내릴 수 있고, 논문은 그 결과 확률이 0으로 눌려 샘플링 공간이 무너진다고 설명한다.

![Clip-Higher 적용 전후의 AIME 정확도와 엔트로피](/assets/img/posts/dapo-an-open-source-llm-reinforcement-learning-s/figure2.png){: w="800" }
_그림 2. Clip-Higher 적용 전후의 AIME 정확도(a)와 생성 확률의 엔트로피(b). 적용하지 않은 쪽은 엔트로피가 0 가까이로 떨어지지만, 적용한 쪽은 초반에 내려간 뒤 더 무너지지 않는다. (논문 Figure 2)_

이 상한은 롤아웃(rollout) 한 번 안에서만 적용된다. 롤아웃마다 $\pi_{\theta_{\mathrm{old}}}$가 현재 정책으로 갱신되어 기준 확률도 새로 잡히기 때문이다. 보고된 비교는 적용 전후의 두 설정이므로, 0.28 근처에서 결과가 얼마나 민감한지는 확인되지 않는다.

## 전부 맞힌 질문이 배치 그래디언트를 줄이는 과정

한 질문의 정답 비율을 $p$라 하고 보상이 1과 -1뿐이라고 하면, 식 (9)의 분자는 다음과 같이 정리된다.

$$
\operatorname{mean}=2p-1,
\qquad
R_i-\operatorname{mean}=
\begin{cases}
2(1-p), & \text{정답}\\
-2p, & \text{오답}
\end{cases}
$$

$p=1$이면 모든 응답이 정답이고 편차는 0이다. $p=0$이면 모두 오답이고 역시 0이다. 이런 질문은 정책 그래디언트를 만들지 않으면서 배치의 자리를 차지한다. 논문은 이 때문에 배치 그래디언트의 크기가 줄고 노이즈에 민감해진다고 본다. 학습이 진행될수록 정확도 1인 샘플이 늘어나므로(그림 1의 (b)) 유효한 질문 수도 계속 줄어든다.

동적 샘플링(Dynamic Sampling)은 질문을 더 많이 뽑고, 정답 수가 0이거나 $G$인 질문을 버리면서 배치가 찰 때까지 샘플링을 이어 간다. 식 (8)의 제약 조건이 이 선별 규칙이다. 업데이트마다 유효한 질문 수가 일정해지는 대신 배치당 샘플링 비용이 달라진다.

논문은 이 비용이 반드시 학습을 늦추지는 않는다고 설명한다. RL 시스템이 동기식이고 생성 단계가 파이프라인화되지 않았다면, 생성 시간은 대체로 가장 긴 응답들이 좌우하기 때문이다. 비동기 시스템이나 파이프라인 생성에서는 이 논거를 그대로 적용할 수 없다.

![동적 샘플링 적용 전후의 AIME 학습 곡선](/assets/img/posts/dapo-an-open-source-llm-reinforcement-learning-s/figure6.png){: w="700" }
_그림 3. 기준 설정에 동적 샘플링을 적용하기 전후의 AIME avg@32. 논문은 같은 성능에 더 적은 스텝으로 도달한다는 근거로 제시한다. (논문 Figure 6)_

## 응답 평균과 토큰 평균이 긴 응답에 주는 가중치

식 (5)는 응답마다 토큰 손실을 평균한 뒤 응답끼리 다시 평균한다. 식 (8)은 그룹의 모든 토큰을 한꺼번에 평균한다. 두 식의 바깥 계수만 비교하면 차이는 다음과 같다.

| 목적함수 | 토큰 하나의 가중치 | 응답 하나의 가중치 합 |
|---|---|---|
| GRPO, 식 (5) | $\dfrac{1}{G\,\lvert o_i\rvert}$ | $\dfrac{1}{G}$ |
| DAPO, 식 (8) | $\dfrac{1}{\sum_{j}\lvert o_j\rvert}$ | $\dfrac{\lvert o_i\rvert}{\sum_{j}\lvert o_j\rvert}$ |

그룹 안의 응답 길이가 모두 같으면 두 방식은 일치한다. 길이 편차가 큰 긴 추론 학습에서는 차이가 커진다. GRPO에서는 응답이 길수록 토큰 하나의 영향력이 작아지며, 논문은 두 가지 부작용을 든다. 품질이 좋은 긴 응답에서는 추론 패턴을 배우기 어렵다. 반대로 횡설수설이나 단어 반복이 섞인 긴 응답에는 벌이 충분히 가지 않아 엔트로피와 응답 길이가 비정상적으로 늘어난다.

![토큰 수준 손실 적용 전후의 엔트로피와 응답 길이](/assets/img/posts/dapo-an-open-source-llm-reinforcement-learning-s/figure4.png){: w="800" }
_그림 4. 토큰 수준 손실 적용 전후의 엔트로피(a)와 평균 응답 길이(b). 적용하지 않은 쪽은 엔트로피가 후반까지 크게 오르고, 응답 길이는 초반에 급증했다가 약 2,500스텝 이후 줄어든다. (논문 Figure 4)_

토큰 단위로 평균하면 같은 생성 패턴은 어떤 길이의 응답에 나타나든 같은 가중치로 강화되거나 억제된다. 그 대가로 긴 응답이 그룹의 그래디언트에서 더 큰 몫을 차지한다.

이 수정은 Clip-Higher와 엔트로피를 반대 방향으로 움직인다. Clip-Higher는 엔트로피가 무너지는 것을 막고, 토큰 수준 손실은 엔트로피가 과도하게 치솟는 것을 막는다.

## 잘린 응답을 마스킹한 뒤 선형 페널티로 바꾸기

생성에는 최대 길이가 있고, 이를 넘긴 응답은 잘린다. 잘린 응답에 벌점을 주는 기본 방식에서는 추론이 옳아도 길다는 이유만으로 벌을 받을 수 있어 보상에 노이즈가 섞인다. 저자들은 먼저 잘린 응답의 손실을 마스킹하는 Overlong Filtering으로 이 노이즈의 영향을 확인했고, 학습이 안정되고 성능이 올랐다고 보고한다.

그다음 제안한 Soft Overlong Punishment는 길이에 따라 벌점을 점진적으로 키운다.

$$
R_{\mathrm{length}}(y)=
\begin{cases}
0, & \lvert y\rvert\leq L_{\max}-L_{\mathrm{cache}}\\
\dfrac{(L_{\max}-L_{\mathrm{cache}})-\lvert y\rvert}{L_{\mathrm{cache}}}, & L_{\max}-L_{\mathrm{cache}}<\lvert y\rvert\leq L_{\max}\\
-1, & L_{\max}<\lvert y\rvert
\end{cases}
\tag{13}
$$

구간 시작점에서 0, $L_{\max}$에서 -1이 되는 연속적인 직선이며, $L_{\mathrm{cache}}$가 기울기를 정한다. 실험에서는 기대 최대 길이를 16,384 토큰, 페널티 구간을 4,096 토큰으로 두어 생성 상한이 20,480 토큰이다. 식 (13)에 대응시키면 $L_{\max}$는 20,480이고, 16,384는 $L_{\max}-L_{\mathrm{cache}}$에 해당한다. 16,384를 $L_{\max}$에 넣으면 페널티가 의도보다 일찍 시작된다.

이 값은 식 (7)의 정답 여부 보상에 더해진다. 정답 보상 1에 최대 페널티 -1을 더해도 0이고, 오답 보상은 -1에서 시작해 더 내려간다. 따라서 아무리 긴 정답도 오답보다 보상이 높다. 페널티는 정답과 오답의 순서를 유지한 채, 같은 정답이라면 구간 안에서 짧은 쪽을 선호하게 만든다.

## Algorithm 1에서 그룹 단위로 지켜야 하는 연산

Algorithm 1의 실행 순서를 풀어 쓰면 다음과 같다.

```text
각 step마다:
    질문 배치 D_b를 뽑고, π_old ← π_θ
    각 질문 q에 대해 π_old에서 응답 G개 샘플링
    각 응답의 보상 계산
    정답 수가 0 또는 G인 그룹을 버리고 나머지를 버퍼에 추가
    버퍼 크기 n_b < N 이면 정책을 갱신하지 않고 다음 step으로
    버퍼의 각 응답에 대해 어드밴티지 계산 (식 (9))
    μ회 반복: 식 (8)을 최대화하도록 π_θ 갱신
```

질문 하나의 목적함수 값은 식 (7), (8), (9), (13)에서 다음처럼 계산할 수 있다. 공개된 verl 구현을 옮긴 코드가 아니라 논문의 식에서 재구성한 예시다. 실제 학습에서는 같은 계산을 자동 미분이 가능한 연산으로 옮기고, 손실을 최소화하는 옵티마이저라면 부호를 뒤집는다.

```python
import numpy as np

EPS_LOW, EPS_HIGH = 0.2, 0.28
L_MAX, L_CACHE = 20480, 4096

def length_penalty(n):                      # 식 (13), n은 응답 토큰 수
    if n <= L_MAX - L_CACHE:
        return 0.0
    if n <= L_MAX:
        return ((L_MAX - L_CACHE) - n) / L_CACHE
    return -1.0

def keep_group(correct):                    # 식 (8)의 제약, correct: (G,) bool
    return 0 < correct.sum() < len(correct)

def group_objective(logp_new, logp_old, mask, correct):
    # logp_new, logp_old, mask: (G, T), mask는 응답 토큰 1 / 패딩 0
    n_tokens = mask.sum(axis=1)                                 # (G,)
    reward = np.where(correct, 1.0, -1.0)                       # 식 (7)
    reward = reward + np.array([length_penalty(n) for n in n_tokens])
    adv = (reward - reward.mean()) / reward.std()               # 식 (9), (G,)
    adv = adv[:, None]                                          # (G, 1)
    ratio = np.exp(logp_new - logp_old)                         # (G, T)
    clipped = np.clip(ratio, 1 - EPS_LOW, 1 + EPS_HIGH)
    surrogate = np.minimum(ratio * adv, clipped * adv)          # (G, T)
    return (surrogate * mask).sum() / mask.sum()                # 그룹 전체 토큰 평균
```

식과 알고리즘을 그대로 따를 때 어긋나기 쉬운 지점은 네 곳이다.

- **선별 기준은 보상이 아니라 정답 수다.** 길이 페널티가 더해지면 전부 정답인 그룹도 보상이 서로 달라 표준편차가 0이 아닐 수 있다. 보상의 분산으로 거르면 식 (8)이 제외하는 그룹이 남는다. 정답 수로 거르면 정답과 오답이 최소 하나씩 있으므로 식 (9)의 분모가 0이 되는 경우도 함께 막힌다.
- **평균의 분모는 질문 하나의 토큰 수 합이다.** 여러 질문이 섞인 미니배치 전체의 토큰 수로 나누면 질문 사이에도 길이 가중이 생겨 식 (8)과 다른 목적함수가 된다.
- **버퍼에 남은 그룹의 이전 정책을 확인해야 한다.** 버퍼가 덜 차서 다음 step으로 넘어갈 때는 정책이 그대로여서 $\pi_{\theta_{\mathrm{old}}}$도 변하지 않는다. 그러나 Algorithm 1에는 갱신 후 버퍼를 비우거나 $N$을 넘긴 그룹을 처리하는 단계가 적혀 있지 않다. 남은 그룹을 다음 갱신에 쓰려면 그 응답을 뽑은 정책의 로그 확률을 유지해야 한다.
- **Algorithm 1의 step과 그래디언트 업데이트 수는 다르다.** 버퍼가 차지 않은 step에는 업데이트가 없다. 논문 Figure 1의 가로축은 그래디언트 업데이트 수다.

표준편차를 $G$로 나누는지 $G-1$로 나누는지는 식 (9)에 명시되어 있지 않다. 위 코드는 `np.std`의 기본값인 $G$를 쓴다.

보고된 학습·평가 설정은 다음과 같다.

| 항목 | 값 |
|---|---|
| 옵티마이저 | AdamW |
| 학습률 | $1\times10^{-6}$ 고정, 롤아웃 20 스텝 동안 선형 워밍업 |
| 롤아웃당 질문 수 | 512 |
| 질문당 응답 수 $G$ | 16 |
| 미니배치 크기 | 512 (롤아웃당 그래디언트 업데이트 16회) |
| 평가 샘플링 | temperature 1.0, top-p 0.7 |

질문 512개에 응답 16개씩이면 롤아웃당 응답은 8,192개다. 이를 512개씩 나누면 표의 업데이트 16회와 맞으므로, 미니배치 크기는 응답 수로 센 값으로 해석할 수 있다.

## 답을 정수로 바꾼 DAPO-Math-17K와 합산의 충돌

규칙 기반 보상은 정답 파싱이 틀리면 그대로 노이즈가 된다. 저자들은 웹과 대회 공식 홈페이지에서 모은 수학 문제를 선별하고, 답이 파싱하기 쉬운 정수가 되도록 LLM으로 문제를 고쳐 썼다. 이렇게 만든 DAPO-Math-17K는 정수 답이 붙은 프롬프트 17K개로 이루어진다. 변환 프롬프트는 답 형식 추출, 문제 재작성, 바뀐 문제 풀이, 정수 답 제시의 네 단계로 구성된다. 논문은 대부분의 경우 형식과 품질이 만족스러웠다고 하며, 변환 실패율은 따로 제시하지 않는다.

부록 A의 예시는 $x^2+y^2-22x-16y+113=0$을 만족하는 실수 $x$의 최솟값을 묻는다. 원래 답으로 적힌 값은 $11-2\sqrt{6}$이다. 답의 형식을 $k-m\sqrt{n}$으로 두고 $k+m+n$을 묻도록 바꾸면 정답은 19가 된다.

그런데 이 방정식을 완전제곱으로 정리하면 다른 답이 나온다.

$$
(x-11)^2+(y-8)^2=11^2+8^2-113=(6\sqrt{2})^2
\quad\Rightarrow\quad
x_{\min}=11-6\sqrt{2}
$$

이 값은 부록에 적힌 $11-2\sqrt{6}$과 다르지만, $m$과 $n$이 서로 바뀐 형태여서 합은 똑같이 19다. 계수의 합은 원래 식을 유일하게 결정하지 않으므로, 변환된 문제에서는 틀린 식도 정답 보상을 받을 수 있다. 파싱 오류를 줄이는 대신 이런 충돌을 허용하는 구조다. 이런 사례가 데이터셋에서 얼마나 나오는지는 논문에서 확인되지 않는다. 같은 방식으로 데이터를 만든다면 변환 전 답도 함께 보관해 표본을 대조하는 편이 안전하다.

## 30점에서 50점까지, 누적으로 쌓은 비교

Naive GRPO 아래의 각 행은 바로 윗행에 기법을 하나씩 더한 결과다. 기법을 따로 켠 비교가 아니므로 행 사이의 차이는 앞서 쌓인 구성에 의존하며, 더하는 순서를 바꿨을 때의 증가 폭은 이 표로 알 수 없다.

| 구성 | AIME 2024 avg@32 |
|---|---:|
| DeepSeek-R1-Zero-Qwen-32B | 47 |
| Naive GRPO | 30 |
| + Overlong Filtering | 36 |
| + Clip-Higher | 38 |
| + Soft Overlong Punishment | 41 |
| + Token-level Loss | 42 |
| + Dynamic Sampling (DAPO) | 50 |

마지막에 더한 동적 샘플링은 42점에서 50점으로 8점을 올려 증가 폭이 가장 크다. 토큰 수준 손실은 41점에서 42점으로 1점만 올렸고, 논문은 이 기법의 가치를 점수보다 학습 안정성과 응답 길이의 건전한 증가에서 찾는다. 식 (8)과 Algorithm 1에는 Overlong Filtering의 마스크가 나타나지 않아, 최종 구성에서 마스킹과 선형 페널티를 함께 쓰는지는 분명하지 않다.

DeepSeek 결과와 비교할 때는 두 가지를 구분해야 한다. 첫째, 스텝을 50%만 썼다는 것은 그래디언트 업데이트 기준이다. 논문 Figure 1에서 DeepSeek의 기준점은 10,000에, DAPO의 마지막 점은 5,000을 조금 넘은 곳에 있으며, 이 축에는 샘플링 비용이 드러나지 않는다. 동적 샘플링은 걸러 낼 질문까지 생성하므로 업데이트 한 번에 더 많은 응답이 필요하다. 논문은 전체 학습 시간에 큰 영향이 없고 필요한 스텝이 줄어 수렴 시간은 오히려 짧아졌다고 서술하지만, 샘플링 증가량이나 실제 소요 시간은 수치로 제시하지 않는다. 둘째, 두 시스템이 같은 학습 데이터를 썼다는 서술이 없으므로 47점과 50점의 차이를 알고리즘만의 효과로 볼 수는 없다.

avg@32의 32회는 평가의 반복 횟수다. 평가 샘플링의 변동은 줄여 주지만, 학습을 처음부터 다시 했을 때의 변동은 보여 주지 않는다. 논문도 데이터나 하이퍼파라미터의 작은 변화가 RL 반복을 거치며 큰 결과 차이로 증폭될 수 있다고 말한다. 따라서 36점과 38점, 41점과 42점처럼 간격이 좁은 행 사이의 우열은 여러 학습 시드로 확인하기 전까지 조심해서 읽어야 한다.

## 훈련 보상이 올라도 검증 정확도는 따로 움직인다

저자들이 학습 중 함께 보는 지표는 응답 길이, 보상, 엔트로피와 평균 생성 확률이다.

- **응답 길이**가 늘면 더 복잡한 추론을 탐색할 여지가 생긴다. 상당 기간 정체하거나 줄기도 하므로, 검증 정확도와 함께 보며 실험이 나빠지는지 판단한다.
- **훈련 보상**은 대부분의 실험에서 안정적으로 올랐다. 그러나 최종 훈련 보상은 검증 정확도와 상관이 거의 없는 경우가 많았고, 저자들은 이를 훈련 세트에 대한 과적합으로 해석한다.
- **엔트로피**가 너무 낮으면 탐색 능력을 잃고, 너무 높으면 횡설수설과 반복 생성이 나타난다. 평균 생성 확률은 이와 반대로 움직인다. 저자들은 Clip-Higher로 붕괴를 막은 뒤 엔트로피가 천천히 오르는 상태가 성능 향상에 유리했다고 보고한다.

이 관찰에 따르면 보상 곡선만으로 체크포인트를 고르기는 어렵다. 보상이 잘 오르는 실행도 검증 정확도를 따로 확인해야 한다.

추론 방식의 변화도 사례로 제시된다. 학습 초기에는 앞 단계를 점검하거나 되돌아가는 행동이 거의 없었지만, 학습이 진행되면서 나타났다고 한다. 부록 B의 응답에서는 네 물건을 모두 가진 주민 수가 54.75로 계산되자, 모델이 사람 수는 정수여야 한다는 점을 들어 접근을 바꾼다. 이는 개별 응답을 보여 주는 정성적 근거이며, 이런 행동의 빈도나 정답률에 대한 기여는 측정되지 않았다. 저자들도 발생 원리의 해석을 후속 연구로 남긴다.

실험 범위는 수학 과제와 Qwen2.5-32B에 한정된다. 논문은 다른 과제로 쉽게 옮길 수 있다고 하지만 이를 확인한 결과는 싣지 않았다. 식 (8)의 구성 요소 자체는 수학에 묶여 있지 않다. 다만 동적 샘플링의 선별 규칙은 응답마다 정답 여부를 이진으로 판정할 수 있다고 전제하므로, 연속값 보상을 쓰는 과제에서는 어떤 그룹을 버릴지 다시 정의해야 한다.
