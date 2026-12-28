---
title: "Group Sequence Policy Optimization"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/group-sequence-policy-optimization/
categories:
  - AI
  - Paper Review
tags: [paper-review, reinforcement-learning, llm, grpo, mixture-of-experts]
description: "중요도 비율을 토큰이 아니라 응답 전체의 우도로 정의해 GRPO의 학습 불안정을 줄이려는 GSPO를 수식, 그래디언트, MoE 학습 결과로 살펴본다."
related: [proximal-policy-optimization-algorithms, qwen3-technical-report, deepseek-r1-incentivizes-reasoning-in-llms-throu]
paper:
  authors: "Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, Kai Dang, Yuqiong Liu, Rui Men, An Yang, Jingren Zhou, Junyang Lin"
  venue: "arXiv 2025"
  institutions: ["Alibaba Group"]
  arxiv: "https://arxiv.org/abs/2507.18071"
---

GSPO(Group Sequence Policy Optimization)는 언어 모델 강화학습에서 중요도 비율(importance ratio)을 토큰이 아니라 응답 전체의 우도로 정의하는 알고리즘이다. Qwen 팀은 GRPO(Group Relative Policy Optimization)의 학습 붕괴가 토큰 단위 중요도 가중치에서 온다고 진단하고, 비율 계산·클리핑·최적화를 모두 보상이 주어지는 단위인 시퀀스로 옮긴다. 논문은 Qwen3-30B-A3B-Base에서 출발한 MoE(Mixture-of-Experts) 모델의 학습 곡선으로 GRPO와 비교하며, MoE 학습에 쓰던 별도의 안정화 기법 없이도 수렴한다고 보고한다.

## 보상은 응답에 하나, 중요도 가중치는 토큰마다: GRPO의 불일치

[PPO](/posts/proximal-policy-optimization-algorithms/)는 이전 정책 $\pi_{\theta_{\mathrm{old}}}$에서 뽑은 샘플로 현재 정책 $\pi_\theta$를 갱신하되, 두 정책의 확률 비율을 클리핑해 갱신 폭을 제한한다. 이때 토큰별 어드밴티지(advantage)를 추정하는 가치 모델이 필요하다. 가치 모델은 보통 정책 모델과 크기가 비슷해 메모리와 계산 부담이 크고, 긴 응답과 복잡한 과제에서는 추정의 신뢰도를 유지하기도 어렵다.

GRPO는 가치 모델을 없앤다. 질의 $x$마다 응답 $G$개를 생성하고, 각 응답의 보상 $r(x,y_i)\in[0,1]$에서 그룹 평균을 뺀 뒤 표준편차로 나눈 값을 어드밴티지 $\widehat{A}_i$로 쓴다. 이 값은 응답마다 하나이며 응답 안의 모든 토큰이 공유한다. 반면 중요도 비율은 PPO처럼 토큰마다 계산한다.

$$
w_{i,t}(\theta)=\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x,y_{i,<t})}
$$

비율이 필요한 배경은 롤아웃 재사용이다. 큰 롤아웃 배치를 여러 미니배치로 나누어 갱신하면, 두 번째 갱신부터는 응답을 생성한 정책과 최적화 중인 정책이 달라진다. 이 오프폴리시(off-policy) 차이를 보정하는 원리가 중요도 샘플링이다.

$$
\mathbb{E}_{z\sim\pi_{\mathrm{tar}}}[f(z)]
=\mathbb{E}_{z\sim\pi_{\mathrm{beh}}}\left[\frac{\pi_{\mathrm{tar}}(z)}{\pi_{\mathrm{beh}}(z)}f(z)\right]
\tag{4}
$$

식 (4)는 기댓값에 대한 등식이다. 가중치 $\pi_{\mathrm{tar}}/\pi_{\mathrm{beh}}$가 분포 차이를 제대로 보정하려면 행동 분포 $\pi_{\mathrm{beh}}$에서 뽑은 여러 표본을 평균해야 한다. 그런데 GRPO의 $w_{i,t}$는 각 위치의 다음 토큰 분포 $\pi_{\theta_{\mathrm{old}}}(\cdot\mid x,y_{i,<t})$에서 뽑은 토큰 하나에 걸린다. 논문은 이 가중치가 분포를 보정하지 못하고 분산이 큰 잡음을 그래디언트에 넣으며, 그 잡음이 응답 길이를 따라 누적되고 클리핑으로 더 커진다고 설명한다.

저자들이 관찰한 붕괴는 되돌릴 수 없는 경우가 많았다. 이전 체크포인트로 돌아가 클리핑 범위를 비롯한 하이퍼파라미터를 다시 조정하거나, 생성 길이를 늘리거나, 질의를 바꾸어도 학습이 회복되지 않았다고 한다. 여기서 논문이 끌어낸 설계 원칙은 최적화 목적함수의 단위가 보상의 단위와 일치해야 한다는 것이다.

## 토큰 비율의 기하평균으로 정의한 시퀀스 비율

GSPO는 응답 $y_i$ 전체의 우도 비율에 길이 정규화를 적용한다.

$$
s_i(\theta)=\left(\frac{\pi_\theta(y_i\mid x)}{\pi_{\theta_{\mathrm{old}}}(y_i\mid x)}\right)^{\frac{1}{\lvert y_i\rvert}}
=\exp\left(\frac{1}{\lvert y_i\rvert}\sum_{t=1}^{\lvert y_i\rvert}\log\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x,y_{i,<t})}\right)
\tag{7}
$$

식 (7)의 합 안에 있는 항은 $\log w_{i,t}(\theta)$이므로, $s_i$는 응답에 속한 토큰 비율들의 기하평균이다. 클리핑 조건으로 풀어쓰면 지수 $1/\lvert y_i\rvert$의 역할이 보인다.

$$
s_i(\theta)>1+\varepsilon
\iff
\sum_{t=1}^{\lvert y_i\rvert}\log w_{i,t}(\theta)>\lvert y_i\rvert\log(1+\varepsilon)
$$

정규화된 비율에 고정된 $\varepsilon$을 쓰면 로그 비율의 합에 허용되는 폭이 응답 길이에 비례해 늘어난다. 정규화가 없으면 토큰 몇 개의 우도 변화만으로 비율이 크게 흔들리고, 길이가 다른 응답마다 다른 클리핑 범위가 필요해진다. 논문도 분산 감소와 수치 범위 통일을 정규화의 이유로 든다.

지수를 씌운 $s_i$는 식 (4)의 중요도 가중치와 같은 값이 아니다. 식 (4)에 대응하는 시퀀스 가중치는 지수가 없는 우도 비율이다. 따라서 $s_i$는 불편 추정을 위한 가중치라기보다, 응답이 현재 정책에서 벗어난 정도를 토큰당 평균 로그 비율로 요약한 지표로 해석할 수 있다. 정규화로 길이가 다른 응답에 같은 클리핑 범위를 적용할 수 있게 되지만, $s_i$의 분포까지 길이와 무관해진다는 보장은 없다. 이 지수가 만드는 편향은 논문에서 다루지 않는다.

목적함수는 PPO 계열의 클리핑 구조를 유지하되, 비율을 $s_i$로 바꾸고 $\min$을 응답마다 한 번만 적용한다. GRPO의 목적함수에 있던 응답 내 토큰 평균은 식 (7)의 지수 안으로 들어간 셈이다.

$$
\mathcal{J}_{\mathrm{GSPO}}(\theta)
=\mathbb{E}_{x\sim\mathcal{D},\,\{y_i\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x)}
\left[\frac{1}{G}\sum_{i=1}^{G}\min\left(s_i(\theta)\widehat{A}_i,\,\operatorname{clip}\bigl(s_i(\theta),1-\varepsilon,1+\varepsilon\bigr)\widehat{A}_i\right)\right]
\tag{5}
$$

질의 하나에 대한 계산 순서는 다음과 같다.

```python
# 의사코드: 질의 하나와 응답 G개
# logp_new[i][t], logp_old[i][t]: 응답 i의 t번째 토큰 로그우도
# logp_old와 rewards는 상수이며 그래디언트가 흐르지 않는다
def gspo_objective(logp_new, logp_old, rewards, eps_left, eps_right):
    G = len(rewards)
    mu, sigma = mean(rewards), std(rewards)
    total = 0
    for i in range(G):
        adv = (rewards[i] - mu) / sigma            # 응답마다 스칼라 하나
        n = len(logp_new[i])                       # 실제 응답 토큰 수
        log_s = sum(logp_new[i][t] - logp_old[i][t] for t in range(n)) / n
        s = exp(log_s)                             # 식 (7)
        s_clipped = clip(s, 1 - eps_left, 1 + eps_right)
        total += min(s * adv, s_clipped * adv)     # 응답 단위 클리핑
    return total / G                               # 최대화할 값
```

구현에서 확인할 조건은 세 가지다.

- **길이**: 패딩을 합에서 뺐더라도 `n`에 세면 분모가 커져 $s_i$가 1 쪽으로 당겨지고 클리핑 판정이 달라진다.
- **그룹 통계**: 평균과 표준편차는 응답 $G$개 전체에서 구한다. 그룹의 보상이 모두 같으면 표준편차가 0이 되므로 예외 처리가 필요하다.
- **클리핑 범위**: 비율의 정의가 달라 GRPO에서 쓰던 값을 그대로 옮길 수 없다. 논문은 두 방법의 범위가 보통 자릿수부터 다르다고 적는다.

## 한 응답의 토큰에 같은 가중치를 주는 그래디언트

클리핑이 작동하지 않는 구간에서 비율만 미분하면 두 방법의 차이가 분리된다. $\pi_{\theta_{\mathrm{old}}}$는 $\theta$에 대해 상수이므로 식 (7)에서 다음을 얻는다.

$$
\nabla_\theta s_i(\theta)
=s_i(\theta)\,\nabla_\theta\log s_i(\theta)
=s_i(\theta)\cdot\frac{1}{\lvert y_i\rvert}\sum_{t=1}^{\lvert y_i\rvert}\nabla_\theta\log\pi_\theta(y_{i,t}\mid x,y_{i,<t})
$$

GRPO가 쓰는 토큰 비율의 평균을 같은 방식으로 미분하면 가중치가 합 안에 남는다.

$$
\nabla_\theta\left[\frac{1}{\lvert y_i\rvert}\sum_{t=1}^{\lvert y_i\rvert}w_{i,t}(\theta)\right]
=\frac{1}{\lvert y_i\rvert}\sum_{t=1}^{\lvert y_i\rvert}w_{i,t}(\theta)\,\nabla_\theta\log\pi_\theta(y_{i,t}\mid x,y_{i,<t})
$$

두 식에 응답의 어드밴티지 $\widehat{A}_i$를 곱하고 그룹 평균과 기댓값을 취하면, 클리핑을 생략한 논문의 GSPO 그래디언트인 식 (10)과 GRPO 그래디언트인 식 (12)가 된다. GRPO는 같은 응답 안에서도 토큰마다 다른 $w_{i,t}$를 곱하고, GSPO는 공통 계수 $s_i$ 하나를 곱한다. 균등한 것은 응답 내부의 가중치이며, 응답 사이에서는 $s_i$와 어드밴티지가 여전히 다르다.

$\theta=\theta_{\mathrm{old}}$이면 모든 $w_{i,t}$와 $s_i$가 1이어서 두 그래디언트가 같다. 차이는 같은 롤아웃으로 갱신을 반복해 정책이 움직인 뒤에 생기므로, 롤아웃을 여러 미니배치로 나누는 설정에서 이 구분이 의미를 갖는다.

클리핑은 GRPO의 불균등한 가중치를 한쪽에서만 막는다. 어드밴티지가 양수이면 $w_{i,t}>1+\varepsilon$인 토큰의 그래디언트가 사라져 남는 가중치의 범위는 $(0,1+\varepsilon]$이다. 음수이면 $w_{i,t}<1-\varepsilon$인 쪽이 제거되어 범위가 $[1-\varepsilon,+\infty)$가 되고 위쪽 한계가 없다. 논문은 이 불균등한 가중치의 영향이 학습 중에 누적되어 예측하기 어려운 결과로 이어진다고 본다.

GSPO의 $\min$도 한쪽에서만 작동하지만 판정 대상은 토큰이 아니라 응답의 $s_i$다. $\widehat{A}_i>0$이면서 $s_i>1+\varepsilon$이거나 $\widehat{A}_i<0$이면서 $s_i<1-\varepsilon$인 응답에서만 클리핑된 항이 선택되고, 이때 그 응답의 모든 토큰이 함께 그래디언트에서 빠진다. 반대 방향으로 범위를 벗어난 응답에서는 원래 항 $s_i\widehat{A}_i$가 선택되므로 그래디언트가 남는다.

### 토큰별 어드밴티지를 허용하는 GSPO-token

멀티턴 강화학습처럼 어드밴티지를 응답보다 잘게 조정해야 하는 경우를 위해 논문은 GSPO-token을 함께 제안한다. 토큰마다 쓰는 비율은 다음과 같다.

$$
s_{i,t}(\theta)=\mathrm{sg}[s_i(\theta)]\cdot\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}{\mathrm{sg}[\pi_\theta(y_{i,t}\mid x,y_{i,<t})]}
\tag{14}
$$

$\mathrm{sg}[\cdot]$는 값만 남기고 그래디언트를 끊는 연산으로, PyTorch의 `detach`에 해당한다. 뒤의 분수는 값이 1이므로 $s_{i,t}$의 수치는 $s_i$와 같다. 따라서 클리핑 범위를 벗어났는지는 한 응답의 모든 토큰에서 똑같이 판정되고, $\min$이 클리핑된 항을 고를지는 각 토큰의 어드밴티지 부호에 달린다. 클리핑되지 않은 항을 미분하면 비율 부분이 $s_i(\theta)\nabla_\theta\log\pi_\theta(y_{i,t}\mid x,y_{i,<t})$가 되어 각 토큰의 그래디언트에 별도의 어드밴티지 $\widehat{A}_{i,t}$를 곱할 수 있다. 한 응답의 모든 토큰에 같은 어드밴티지를 주면 목적함수 값, 클리핑 조건, 이론적 그래디언트가 GSPO와 일치한다.

## Qwen3-30B-A3B 학습 곡선과 더 많이 버려진 토큰

실험은 Qwen3-30B-A3B-Base를 미세조정한 콜드 스타트(cold-start) 모델에서 시작하며, 롤아웃 배치 하나를 미니배치 네 개로 나누어 갱신한다. 비교 조건은 다음과 같다.

| 조건 | GRPO | GSPO |
|---|---|---|
| 클리핑 단위 | 토큰 | 응답 |
| 왼쪽 클리핑 범위 | 0.2 | 3e-4 |
| 오른쪽 클리핑 범위 | 0.27 | 4e-4 |
| Routing Replay | 사용 | 사용하지 않음 |

GRPO의 범위는 공정한 비교를 위해 세심하게 조정한 값이라고 한다. 목적함수는 하나의 $\varepsilon$으로 표기되지만 실험에서는 왼쪽과 오른쪽 값이 다르므로, 구현할 때 두 인자를 분리해야 이 설정을 재현할 수 있다.

평가에는 AIME'24(32회 샘플링 평균 Pass@1), LiveCodeBench 202410-202502(8회 샘플링 평균 Pass@1), CodeForces(Elo Rating)를 쓴다. 논문은 GSPO 학습이 끝까지 안정적으로 진행되었고, 같은 학습 연산량과 같은 질의 소비량에서 GRPO보다 학습 정확도와 벤치마크 성능이 높았다고 보고한다. 그림 1에서도 GSPO 곡선이 대부분의 구간에서 GRPO보다 위에 있다. 가로축에는 눈금 값이 없어 효율이 몇 배 차이 나는지는 읽을 수 없다.

![GSPO와 GRPO의 학습 보상, AIME'24, LiveCodeBench, CodeForces 학습 곡선](/assets/img/posts/group-sequence-policy-optimization/figure1.png){: w="700" }
_그림 1. 학습 연산량에 따른 GSPO와 GRPO의 비교. GRPO에는 Routing Replay가 적용되어 있다._

클리핑된 토큰의 평균 비율은 GRPO가 0.0013, GSPO가 0.15로 두 자릿수 규모(two orders of magnitude)의 차이가 있다. 클리핑 범위를 조정해도 이 규모 차이는 바뀌지 않았다고 한다. GSPO는 더 많은 토큰을 그래디언트 추정에서 제외하고도 학습 효율이 높았고, 논문은 이를 GRPO의 토큰 단위 추정이 잡음이 많고 샘플 활용에 비효율적이라는 근거로 해석한다.

![학습 전체에서 평균한 GSPO와 GRPO의 클리핑된 토큰 비율](/assets/img/posts/group-sequence-policy-optimization/figure2.png){: w="700" }
_그림 2. 강화학습 전 과정에서 평균한 클리핑된 토큰의 비율._

이 결과에서 클리핑을 많이 할수록 학습이 좋아진다는 결론은 나오지 않는다. 두 방법은 비율의 정의, 클리핑 단위와 범위, Routing Replay 사용 여부가 함께 다르므로 클리핑 비율만 바꾼 비교가 아니다.

## 갱신마다 약 10%씩 바뀌는 전문가와 Routing Replay

MoE 모델에서는 토큰 비율이 흔들릴 원인이 하나 더 있다. 파라미터가 갱신되면 같은 응답을 넣어도 활성화되는 전문가(expert)가 달라진다. 48층인 Qwen3-30B-A3B-Base에서는 강화학습 갱신 한 번 뒤 같은 롤아웃 샘플에 대해 활성 전문가의 약 10%가 이전 정책과 달랐고, 이 현상은 더 깊은 MoE 모델에서 두드러진다고 한다. 이때 $w_{i,t}$의 분자와 분모는 서로 다른 활성 네트워크에서 계산되어 비율이 크게 변동한다.

Qwen 팀이 앞서 사용한 Routing Replay는 $\pi_{\theta_{\mathrm{old}}}$에서 활성화된 전문가를 저장해 두고, $\pi_\theta$의 우도를 계산할 때 같은 라우팅을 재사용한다. 분자와 분모가 같은 활성 네트워크를 공유하므로 토큰 비율이 안정된다. 그림 3에서 Routing Replay를 쓴 GRPO는 학습 보상이 점차 오르지만, 쓰지 않은 GRPO는 초반 이후 보상이 떨어진다. 그 대가로 메모리와 통신 비용이 늘고, 라우팅이 고정되어 MoE 모델의 실제 용량이 제한될 수 있다.

![Routing Replay 사용 여부에 따른 GRPO의 학습 보상 곡선](/assets/img/posts/group-sequence-policy-optimization/figure3.png){: w="700" }
_그림 3. MoE 모델의 GRPO 학습에서 Routing Replay 유무를 비교한 곡선. 논문은 이 기법이 정상 수렴에 핵심적이라고 설명한다._

GSPO는 라우팅을 고정하지 않고 $s_i$를 계산한다. 논문의 설명은 전문가 구성이 바뀌어 개별 토큰의 우도가 흔들려도, 모델이 언어 모델링 능력을 유지하는 한 시퀀스 우도는 급격히 변하지 않는다는 것이다. 그림 1의 GSPO 곡선은 Routing Replay 없이 얻은 결과여서 이 설명과 부합한다. 그러나 이는 학습 결과를 통한 간접 근거이며, 논문은 전문가가 바뀔 때 $s_i$와 $w_{i,t}$의 변동 폭을 직접 비교한 측정을 제시하지 않는다.

## 추론 엔진의 로그우도를 재사용할 조건

Megatron 같은 학습 엔진과 SGLang·vLLM 같은 추론 엔진은 수치 정밀도가 다르다. 그래서 실무에서는 추론 엔진으로 응답을 생성한 뒤, 이전 정책의 우도를 학습 엔진에서 다시 계산하는 경우가 많다. 논문은 시퀀스 우도가 정밀도 차이에 더 관대하므로 GSPO에서는 추론 엔진이 반환한 우도를 바로 쓸 수 있다고 본다. 재계산을 없애면 부분 롤아웃(partial rollout), 멀티턴 강화학습, 학습과 추론을 분리한 프레임워크에서 특히 이득이 클 수 있다는 전망이다.

이 주장은 직관에 근거한 가능성으로 제시되며, 재계산을 생략한 학습 결과나 절감 비용의 수치는 함께 실려 있지 않다. 식 (7)로 보면 토큰 로그우도의 오차는 $s_i$의 지수에 평균으로 들어간다. 부호가 섞인 오차는 일부 상쇄되지만 한쪽으로 치우친 오차는 평균에 남는다. 실험에 쓰인 클리핑 범위가 3e-4와 4e-4로 좁으므로, 평균 오차가 이 규모에 가까워지면 응답 전체의 클리핑 판정이 바뀔 수 있다. 재계산을 생략하려면 두 엔진에서 구한 로그우도 차이의 응답별 평균을 클리핑 범위와 먼저 비교해 보는 편이 안전하다.

## MoE 모델 하나의 학습 곡선이 뒷받침하는 범위

곡선으로 제시된 GSPO와 GRPO의 비교는 Qwen3-30B-A3B-Base에서 출발한 MoE 모델 하나에 대한 것이다. 논문은 최신 Qwen3 모델의 학습에도 GSPO를 적용했다고 밝히지만, 그 모델들에서 GRPO와 비교한 수치는 제시하지 않는다. 길이 정규화를 뺀 시퀀스 비율과의 비교, MoE가 아닌 밀집(dense) 모델에서의 비교, GSPO-token의 학습 결과도 실려 있지 않다. 따라서 이 실험이 직접 뒷받침하는 범위는 해당 MoE 설정에서 GSPO가 Routing Replay 없이 수렴했고, Routing Replay를 쓴 GRPO보다 학습 효율이 높았다는 데까지다.
