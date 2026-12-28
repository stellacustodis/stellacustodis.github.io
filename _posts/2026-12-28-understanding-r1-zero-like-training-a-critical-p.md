---
title: "Understanding R1-Zero-Like Training: A Critical Perspective"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/understanding-r1-zero-like-training-a-critical-p/
categories:
  - AI
  - Paper Review
tags: [paper-review, reinforcement-learning, grpo, llm, reasoning]
description: "R1-Zero식 학습을 베이스 모델과 RL 알고리즘으로 나누어 점검한 논문이다. GRPO의 길이·표준편차 정규화가 만드는 편향과 이를 제거한 Dr. GRPO의 유도, 실험 결과를 정리한다."
related: [deepseek-r1-incentivizes-reasoning-in-llms-throu, proximal-policy-optimization-algorithms, deepseek-v3-technical-report, group-sequence-policy-optimization, math-policy-gradient]
paper:
  authors: "Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, Min Lin"
  venue: "COLM 2025"
  institutions: ["Sea AI Lab", "National University of Singapore", "Singapore Management University"]
  arxiv: "https://arxiv.org/abs/2503.20783"
  code: "https://github.com/sail-sg/understand-r1-zero"
---

[DeepSeek-R1-Zero](/posts/deepseek-r1-incentivizes-reasoning-in-llms-throu/)는 지도 미세조정(supervised fine-tuning, SFT) 없이 베이스 모델에 강화학습(RL)을 바로 적용해 추론 성능을 끌어올렸다. 학습 중 응답이 길어지고 자기성찰 표현이 나타나는 현상은 흔히 RL이 만들어낸 추론 능력의 신호로 해석된다. 이 논문은 그 해석을 베이스 모델과 RL 알고리즘으로 나누어 점검한다. 베이스 모델이 RL 이전에 이미 갖고 있던 능력을 측정하고, GRPO(Group Relative Policy Optimization)의 정규화 항 두 개가 최적화를 편향시킨다는 점을 보인 뒤, 두 항을 제거한 Dr. GRPO를 제안한다.

## 템플릿을 빼면 평균 점수가 가장 높은 Qwen2.5-Math

베이스 모델은 문장 완성 분포 $p_\theta(x)$를 학습한 모델이다. 여기에 RL을 적용하려면 질문에 답하는 정책 $\pi_\theta(\cdot \mid q)$로 동작해야 하므로, 저자들은 프롬프트 템플릿이 이 전환을 얼마나 돕는지 먼저 측정했다. MATH 학습셋에서 뽑은 500문항에 대해 세 조건을 비교한다.

- **R1 템플릿**: User와 Assistant의 대화 형식이며 `<think>`, `<answer>` 태그를 쓴다.
- **Qwen-Math 템플릿**: 채팅 형식이며 최종 답을 `\boxed{}`에 넣도록 지시한다.
- **템플릿 없음**: 질문만 입력한다.

응답이 답변 형식인지 문장 완성에 가까운지는 GPT-4o-mini가 품질과 무관하게 판정했다. Llama와 DeepSeek 계열은 R1 템플릿을 쓸 때 답변 비율이 올라갔다. Qwen2.5 계열은 템플릿이 없을 때 답변 비율이 100%였다. 템플릿 없는 답변 비율이 가장 낮은 모델은 DeepSeek-V3-Base였고, 저자들은 이를 순수한 베이스 모델에 가깝다는 근거로 본다.

탐색 능력의 지표로는 여러 샘플링 온도에서 잰 pass@8을 쓴다. 정답에 도달하는 궤적을 하나도 뽑지 못하는 정책에는 보상 신호가 없어 RL이 개선할 재료가 없다. 저자들은 시험한 모델이 모두 탐색 가능한 상태이며, Qwen2.5 계열이 DeepSeek-V3-Base까지 앞서 가장 좋다고 요약한다. 원문 Figure 3의 곡선을 모델별로 보면 Qwen2.5-7B와 Qwen2.5-Math-7B는 대체로 앞서지만, Qwen2.5-Math-1.5B는 대부분의 온도에서 DeepSeek-V3-Base보다 낮다.

Qwen2.5-Math를 다섯 벤치마크에서 평가한 결과는 다음과 같다. 디코딩은 greedy, 생성 한도는 3000토큰이며 단위는 정확도(%)다.

| 모델 | 프롬프트 | AIME24 | AMC | MATH500 | Minerva | OlympiadBench | 평균 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-Math-1.5B | 4-shot | 0.0 | 20.0 | 50.4 | 12.1 | 15.9 | 19.7 |
| Qwen2.5-Math-1.5B | R1 템플릿 | 0.0 | 9.6 | 21.2 | 6.6 | 2.2 | 7.9 |
| Qwen2.5-Math-1.5B | Qwen 템플릿 | 20.0 | 32.5 | 33.0 | 12.5 | 22.8 | 24.2 |
| Qwen2.5-Math-1.5B | 없음 | 16.7 | 43.4 | 61.8 | 15.1 | 28.4 | 33.1 |
| Qwen2.5-Math-7B | 4-shot | 3.3 | 22.5 | 61.6 | 10.7 | 20.9 | 23.8 |
| Qwen2.5-Math-7B | R1 템플릿 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 |
| Qwen2.5-Math-7B | Qwen 템플릿 | 16.7 | 38.6 | 50.6 | 9.9 | 16.6 | 26.5 |
| Qwen2.5-Math-7B | 없음 | 0.2 | 45.8 | 69.0 | 21.3 | 34.7 | 38.2 |

같은 가중치인데도 프롬프트 형식에 따라 평균이 크게 갈린다. 논문은 템플릿을 뺐을 때의 평균이 4-shot보다 약 60% 높다고 요약하는데, 7B의 23.8%와 38.2%가 이 비율에 맞는다. 반대로 R1 템플릿을 씌우면 7B의 평균은 0.0%까지 떨어진다.

템플릿 없는 7B 행은 인용할 때 주의가 필요하다. AIME24 값 0.2가 같은 행의 평균 38.2와 산술적으로 맞지 않으며, 논문의 다른 표와 그림에도 0.2로 실려 있다. 7B의 평균이 23.8%에서 38.2%로 약 60% 높아졌다는 계산도 이 평균에 의존한다.

저자들은 Qwen2.5-Math가 사전학습 단계에서 채팅 모델의 질문-답변 데이터를 사용했다는 점을 들어, 질문과 답을 이어 붙인 텍스트로 $\log p_\theta(q; o)$를 직접 최대화했을 것이라는 가설을 세운다. 가설이 맞다면 이 모델은 템플릿 없이도 이미 SFT를 거친 모델에 가깝다. 저자들이 Qwen2.5를 R1-Zero 재현의 출발점으로 쓸 때 더 신중해야 한다고 보는 이유다.

## RL 이전의 DeepSeek-V3-Base에 나타난 자기성찰

공개 재현 실험의 베이스 모델이 이미 자기성찰 키워드를 출력한다는 지적은 선행 연구에도 있었다. 이 논문은 실제 R1-Zero의 출발점인 [DeepSeek-V3](/posts/deepseek-v3-technical-report/)-Base-685B를 직접 구동해 같은 검사를 했다. 500문항에 R1 템플릿을 적용한 응답에는 "Aha", "Wait" 같은 표현이 있었고, 저자들은 이 모델도 자기성찰을 상당수 생성했다고 평가한다. 원문 Figure 3의 집계에서 자기성찰이 나타난 질문은 어느 온도에서도 500문항 중 10문항에 미치지 못하며 Qwen2.5 계열보다 뚜렷이 적다. RL 이전에도 자기성찰이 나타난다는 점은 확인되지만, 빈도가 높다는 뜻은 아니다.

측정은 두 검출기의 교차 검증으로 이루어진다. 키워드 검출은 "wait", "try again"처럼 오탐이 잦은 표현을 빼고 recheck, reevaluate, double-check 등 자기성찰을 강하게 가리키는 단어만 쓴다. 이 방식은 키워드 없는 암묵적 자기성찰을 놓치고, LLM 기반 검출은 길고 복잡한 응답에서 오탐을 낸다. 저자들은 두 결과를 결합해 서로의 오탐을 걸러냈으며, 질문당 8개 응답 중 하나라도 자기성찰을 보이면 해당 질문을 집계했다.

자기성찰이 정확도와 연결되는지는 DeepSeek-R1-Zero로 따로 확인했다. 8회 시도에서 자기성찰이 한 번 이상 나온 질문을 골라 질문마다 100개 응답을 뽑고, 자기성찰이 있는 응답과 없는 응답의 정확도를 비교했다. 저자들은 거의 절반에서 자기성찰이 있는 쪽의 정확도가 더 높지 않았다고 보고한다. 원문 Figure 15에서 질문별 정확도 차이의 중앙값은 0이고 평균은 0보다 조금 낮다. 이 결과는 추론 시점에 한정되며, 저자들은 자기성찰이 학습 중 탐색을 도울 가능성은 남겨 둔다.

두 모델의 500문항 응답을 비교하면 베이스 모델의 오답 대부분이 RL 이후 교정되었고, 형식을 지키지 않은 응답은 늘었다. 응답 문자열의 평균 길이도 모든 범주에서 늘었다. 아래 표에서 한도에 걸려 잘린 응답은 제외되어 있다.

| 범주 | DeepSeek-V3-Base | DeepSeek-R1-Zero |
|---|---:|---:|
| 형식 불일치 | 880.7 | 7870.3 |
| 정답 | 621.3 | 4965.4 |
| 오답 | 1038.9 | 8206.1 |

오답이 정답보다 긴 경향은 RL 이전에도 있다. 저자들은 어려운 문제가 긴 추론을 요구하고 오답도 어려운 문제에서 많이 나오기 때문이라고 추정한다. 따라서 오답이 길다는 관찰만으로 알고리즘의 편향을 입증할 수는 없으며, 목적함수를 직접 분석하고 통제된 비교를 해야 한다.

## 응답 길이로 나눈 GRPO가 긴 오답을 덜 벌하는 과정

LLM의 생성은 토큰 단위 마르코프 결정 과정으로 볼 수 있다. 상태는 질문과 지금까지 생성한 토큰, 행동은 다음 토큰이다. 일반적인 RLHF 목적함수에는 참조 정책과의 KL 항이 붙지만, 이 논문은 그 계수를 $\beta = 0$으로 둔다. KL 항은 정책이 보상 모델의 유효 범위를 벗어나지 않게 막는 장치인데, 추론 모델의 RL에서는 대개 규칙 기반 검증기가 보상을 주므로 그 우려가 없다는 논리다. 참조 정책을 유지하는 메모리와 계산도 절약된다.

확률비와 클리핑된 항을 다음처럼 묶어 쓴다.

$$
\rho_{i,t}(\theta)=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid q,o_{i,<t})},
\qquad
\ell_{i,t}(A)=\min\left[\rho_{i,t}A,\ \operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A\right]
$$

[PPO](/posts/proximal-policy-optimization-algorithms/)의 목적함수인 원문 식 (2)는 한 응답의 모든 토큰에 대해 이 항을 더한다. 어드밴티지 $\hat A_t$는 보통 별도의 가치 모델로 추정하는데, LLM에서는 가치 모델 학습의 비용이 크다. GRPO는 질문마다 응답 $G$개를 뽑고 그룹 안의 상대 보상으로 어드밴티지를 대신한다. 위 표기로 쓰면 원문 식 (3)은 다음과 같다.

$$
\mathcal J_{\mathrm{GRPO}}(\pi_\theta)
=\mathbb E_{q\sim p_{\mathcal Q},\ \{o_i\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid q)}
\left[\frac1G\sum_{i=1}^{G}\frac{1}{\lvert o_i\rvert}\sum_{t=1}^{\lvert o_i\rvert}\ell_{i,t}(\hat A_{i,t})\right],
\qquad
\hat A_{i,t}=\frac{R(q,o_i)-\operatorname{mean}(\mathbf R)}{\operatorname{std}(\mathbf R)}
\tag{3}
$$

$\mathbf R$은 그룹의 보상 $R(q,o_1),\ldots,R(q,o_G)$를 모은 것이다. PPO와 비교하면 $1/\lvert o_i\rvert$과 $1/\operatorname{std}(\mathbf R)$이 추가되어 있다. 편향 없는 어드밴티지를 $\tilde A_{i,t}=R(q,o_i)-\operatorname{mean}(\mathbf R)$라 하면, GRPO가 토큰마다 실제로 적용하는 가중치는 다음과 같다.

$$
a_{i,t}=\frac{1}{\operatorname{std}(\mathbf R)}\cdot\frac{\tilde A_{i,t}}{\lvert o_i\rvert}
$$

이 중 $1/\lvert o_i\rvert$이 응답 수준의 길이 편향을 만든다. 정답은 어드밴티지가 양수이므로 짧은 응답일수록 더 크게 강화된다. 오답은 어드밴티지가 음수이므로 긴 응답일수록 토큰당 벌점이 작아진다. 정책은 정답 중에서는 짧은 쪽을, 오답 중에서는 긴 쪽을 선호하게 된다.

논문의 이 설명은 로그 미분 항등식으로 보충할 수 있다. $\theta$에 의존하지 않는 함수 $f(o)$에 대해 $\mathbb E_{o\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(o\mid q)f(o)]=\nabla_\theta\mathbb E_{o\sim\pi_\theta}[f(o)]$가 성립한다. 그룹 통계량을 상수로 고정하고 $\pi_\theta=\pi_{\theta_{\mathrm{old}}}$인 지점에서 식 (3)의 경사를 보면, GRPO는 $f(o)=\hat A(o)/\lvert o\rvert$의 기댓값을 높이는 방향으로 움직인다. 오답의 어드밴티지를 $-k$ $(k>0)$로 두면 $f(o)=-k/\lvert o\rvert$이고, 이 값은 응답이 길어질수록 0에 가까워진다. 답이 틀린 채로 응답만 길어져도 이 기댓값이 올라가는 구조다.

![GRPO의 유효 어드밴티지가 질문과 응답에 따라 재가중되는 모습](/assets/img/posts/understanding-r1-zero-like-training-a-critical-p/figure4.png){: w="700" }
_그림 1. 원의 크기는 질문별 가중치, 화살표의 길이는 응답별 가중치를 나타낸다. 위쪽 화살표가 양의 어드밴티지다 (원문 Figure 4)_

## 보상 표준편차가 바꾸는 질문별 가중치

$1/\operatorname{std}(\mathbf R)$은 질문 수준의 난이도 편향을 만든다. 너무 쉽거나 너무 어려운 질문은 보상이 거의 모두 1이거나 0이라 표준편차가 작고, 그만큼 가중치가 커진다. 어드밴티지 정규화는 RL에서 흔한 기법이지만 보통 배치 전체에서 계산한다. GRPO처럼 질문별로 정규화하면 질문마다 목적함수의 가중치가 달라진다.

보상이 0 또는 1인 경우를 정의대로 풀어쓰면 크기를 볼 수 있다. 그룹에서 정답의 비율을 $c$라 하면 평균은 $c$이고, 편향 없는 어드밴티지는 정답에서 $1-c$, 오답에서 $-c$다. 표준편차는 표본·모집단 중 어느 정의를 써도 $\sqrt{c(1-c)}$에 비례하므로 정규화 후의 값은 다음과 같다.

$$
\hat A_{\text{정답}}\propto\sqrt{\frac{1-c}{c}},
\qquad
\hat A_{\text{오답}}\propto-\sqrt{\frac{c}{1-c}}
$$

편향 없는 어드밴티지와 비교한 배율은 $1/\sqrt{c(1-c)}$에 비례한다. $c=1/2$에서 가장 작고, $c$가 0이나 1에 가까워질수록 커진다. 여기서 커지는 것은 정규화하지 않은 경우와 비교한 상대 가중치다. 그룹 전체의 어드밴티지 절댓값 합은 정규화 후에도 $\sqrt{c(1-c)}$에 비례하므로, 극단적인 질문이 절대적으로 가장 큰 기여를 한다는 뜻은 아니다. 또한 $c$는 현재 정책의 표본에서 나오므로, 어떤 질문의 가중치가 커지는지는 학습 중에 계속 바뀐다.

모든 응답의 보상이 같으면 식 (3)의 어드밴티지는 분자와 분모가 모두 0이 된다. 표준편차로 나누지 않으면 이 그룹의 어드밴티지는 0으로 정의되고, 해당 질문은 경사에 기여하지 않는다.

## 정책 경사에서 다시 유도한 Dr. GRPO

Dr. GRPO(GRPO Done Right)는 식 (3)에서 $1/\lvert o_i\rvert$과 표준편차를 제거한다. 앞의 표기로 쓰면 그룹 하나에 대한 목적함수는 $\frac1G\sum_i\sum_t\ell_{i,t}(\tilde A_{i,t})$이고, PPO의 식 (2)와 같은 형태로 돌아간다.

두 항이 없어야 하는 이유는 기대 보상의 [정책 경사](/posts/math-policy-gradient/)에서 나온다. $\mathcal J(\pi_\theta)=\mathbb E_{q}\mathbb E_{o\sim\pi_\theta}[R(q,o)]$에 로그 미분을 적용하고 응답의 로그 확률을 토큰별 합으로 나눈다. $t$번째 토큰은 그 이전의 보상에 영향을 주지 못하므로 이후의 보상만 남기고, 분산을 줄이기 위해 기준선(baseline) $B$를 뺀다. 원문 식 (5)의 마지막 줄이 그 결과다.

$$
\nabla_\theta\mathcal J(\pi_\theta)
=\mathbb E_{q\sim p_{\mathcal Q}}\,\mathbb E_{o\sim\pi_\theta(\cdot\mid q)}
\left[\sum_{t=1}^{\lvert o\rvert}\nabla_\theta\log\pi_\theta(o_t\mid q,o_{<t})
\left(\sum_{t'=t}^{\lvert o\rvert}r(q,o_{\le t'})-B(q,o_{<t})\right)\right]
\tag{5}
$$

기준선을 빼도 기댓값이 바뀌지 않는 것은 $B$가 $o_t$에 의존하지 않기 때문이다. $o_{<t}$를 고정하면 $B$는 기댓값 밖으로 나오고, 남는 항은 $\sum_{o_t}\nabla_\theta\pi_\theta(o_t\mid q,o_{<t})=\nabla_\theta\sum_{o_t}\pi_\theta(o_t\mid q,o_{<t})$다. 확률의 합은 항상 1이므로 이 경사는 0이다. $B$가 $o_t$에 따라 달라지면 첫 단계에서 밖으로 꺼낼 수 없어 논법이 깨진다.

최종 답에만 보상을 주는 경우 괄호 안의 보상 합은 모든 $t$에서 $R(q,o)$와 같다. 여기에 그룹 평균을 기준선으로 넣으면 $\tilde A_{i,t}$가 된다. 저자들은 이 유도에서 표준편차와 응답 길이가 RL 목적함수에 나타나지 않아야 한다고 결론짓는다. 다만 그룹 평균에는 $R(q,o_i)$ 자신이 들어 있어 $o_{i,t}$와 독립이 아니므로, 위의 논법을 그대로 적용할 수 없다. 부록의 RLOO(REINFORCE Leave-One-Out) 등가성이 이 틈을 메운다.

$$
\frac{G}{G-1}\tilde A_{i,t}
=\frac{G}{G-1}R(q,o_i)-\frac{1}{G-1}\sum_{j=1}^{G}R(q,o_j)
=R(q,o_i)-\frac{1}{G-1}\sum_{j\ne i}R(q,o_j)
=\hat A^{\mathrm{RLOO}}_{i,t}
$$

가운데 식에서 $R(q,o_i)$의 계수는 $\frac{G}{G-1}-\frac{1}{G-1}=1$로 정리된다. 오른쪽의 기준선은 자신을 제외한 응답의 평균이라 $o_i$와 독립이다. 결국 $\tilde A_{i,t}$는 편향 없는 RLOO 어드밴티지에 상수 $\frac{G-1}{G}$을 곱한 값이고, 저자들은 이 상수를 학습률에 흡수할 수 있다고 설명한다.

같은 기준으로 제거한 두 항의 성격도 구분된다. $\frac{G-1}{G}$은 모든 표본에 똑같이 곱해지지만, $1/\lvert o_i\rvert$은 응답마다, $1/\operatorname{std}(\mathbf R)$은 질문마다 다르다. 표본에 따라 달라지는 배율은 학습률로 흡수되지 않고 경사의 방향까지 바꿀 수 있다.

식의 형태로 보면 불편성은 표본을 뽑은 정책에서 계산한 경사에 대해 성립한다. 정책이 그 지점에서 벗어나면 클리핑이 작동할 수 있고, 토큰별 확률비는 앞선 토큰들의 분포 변화까지 보정하지 않는다. 이때의 경사는 식 (5)와 일치하지 않으며, 이는 식 (2)의 대리 목적함수를 쓰는 PPO도 마찬가지다.

## `mask.sum`을 상수로 바꾸는 손실 구현

질문 하나의 그룹에 대한 손실을 의사코드로 옮기면 다음과 같다. `exp`, `minimum`, `clip`은 원소별 연산이다.

```python
# G: 질문당 응답 수, T: 패딩을 포함한 토큰 축의 길이
# R: [G], logp_new / logp_old / mask: [G, T]
def dr_grpo_loss(R, logp_new, logp_old, mask, eps, MAX_TOKENS):
    adv = R - R.mean()                 # [G], GRPO는 여기서 표준편차로도 나눈다
    adv = adv[:, None]                 # [G, 1], 한 응답의 모든 토큰이 공유한다
    ratio = exp(logp_new - logp_old)   # [G, T]
    surr = minimum(ratio * adv, clip(ratio, 1 - eps, 1 + eps) * adv)
    # GRPO는 MAX_TOKENS 대신 mask.sum(axis=-1)로 나눈다
    per_response = (surr * mask).sum(axis=-1) / MAX_TOKENS   # [G]
    return -per_response.mean()        # 목적함수의 최대화를 손실의 최소화로 바꾼다
```

수정할 곳은 두 군데다. 표준편차는 어드밴티지 계산에, 길이 정규화는 손실의 마스크 평균에 들어 있으므로 한쪽만 고치면 다른 편향이 남는다.

길이 편향은 GRPO에만 있는 문제가 아니다. 저자들이 조사한 trl, OpenRLHF, verl, SimpleRL-Zero, Open-Reasoner-Zero의 PPO 손실은 모두 응답 길이로 정규화되어 있었다. 식 (2)에는 없는 항이 구현에서 들어온 것이다. 저자들은 사전학습 코드의 관행이 옮겨왔을 가능성을 제기한다. 사전학습에서는 토큰을 고정 길이 문맥에 채우므로 `loss.mean(-1)`이 상수로 나누는 연산이지만, RL에서는 응답 길이가 표본마다 달라 같은 코드가 가중치를 바꾼다.

논문은 정규화 방식을 두 가지로 나누어 보인다. OpenRLHF 같은 구현은 응답별 길이로 나눈 뒤 평균을 내고, trl과 verl 같은 구현은 배치 전체의 유효 토큰 수로 나눈다. 둘 다 편향으로 분류되지만 식으로 보면 작용하는 위치가 다르다. 응답별 정규화는 같은 배치 안에서 응답 사이의 상대 가중치를 바꾼다. 배치별 정규화는 분모를 공유하므로 배치 안의 상대 가중치를 유지하고, 배치의 총 길이에 따라 전체 크기를 바꾼다.

> `MAX_TOKENS`는 생성 한도를 조절하는 커리큘럼을 쓰지 않는 한 학습 내내 고정된 상수여야 한다. 다른 상수도 쓸 수 있지만 경사 노름이 달라진다. 논문은 경사 노름 클리핑 1.0을 함께 쓰므로, 상수를 바꾸면 클리핑이 걸리는 빈도도 달라질 수 있다.
{: .prompt-warning }

실험 설정은 질문당 응답 8개, 샘플링 온도 1.0, 최대 응답 길이 3000토큰이다. 옵티마이저는 AdamW이고 학습률은 $1\times10^{-6}$으로 고정했으며, 정책 클리핑 계수는 0.2, 내부 업데이트는 1 에폭이다.

## Qwen2.5-1.5B에서 비교한 응답 길이와 정확도

GRPO와 Dr. GRPO의 비교는 Qwen2.5-1.5B 베이스 모델에 R1 템플릿을 적용하고 MATH 학습셋의 질문으로 수행했다. 보상은 Math-Verify로 최종 답을 검증해 맞으면 1, 틀리면 0을 준다.

![GRPO와 Dr. GRPO의 학습 보상, 출력 길이, 정답·오답 길이, 벤치마크 점수](/assets/img/posts/understanding-r1-zero-like-training-a-critical-p/figure5.png){: w="700" }
_그림 2. 위는 학습 중 보상과 출력 길이, 아래는 평가에서의 정답 길이·오답 길이·평균 점수다 (원문 Figure 5)_

두 방법 모두 보상이 오르면서 응답도 길어졌다. 차이는 보상 향상이 느려진 뒤에 나타난다. GRPO의 응답은 계속 길어졌지만 Dr. GRPO의 응답 길이는 초반 이후 더 늘지 않았다. 평가에서도 두 방법의 평균 점수는 비슷한 반면, Dr. GRPO의 오답은 GRPO의 오답보다 훨씬 짧았다. 정답의 길이 차이는 그보다 작았다. 저자들은 RL로 긴 사고 과정이 출현했다는 해석에 길이 편향이 교란 요인으로 섞여 있다고 주장한다. Dr. GRPO에서도 학습 초반에는 길이가 늘었으므로, 길이 증가 전부를 편향의 산물로 돌리는 결과는 아니다.

두 항의 역할은 별도의 ablation에서 갈린다. 같은 모델을 ASDiv, MATH, 2023년 이전 AIME에서 뽑은 3K 문항으로 학습했다.

![길이 정규화와 표준편차 정규화를 각각 제거한 ablation](/assets/img/posts/understanding-r1-zero-like-training-a-critical-p/figure8.png){: w="700" }
_그림 3. 왼쪽부터 학습 보상, 응답 길이, 평균 벤치마크 정확도. 응답 길이는 길이 정규화의 유무에 따라 갈린다 (원문 Figure 8)_

길이 정규화를 제거한 변형과 Dr. GRPO는 나머지 두 방법보다 응답이 짧았다. 표준편차 정규화만 제거한 변형의 응답은 GRPO와 비슷한 길이까지 늘었다. 길이에 주로 작용하는 항이 $1/\lvert o_i\rvert$이라는 분석과 맞는 결과다.

성능에 대해 논문은 Dr. GRPO와 두 변형이 학습 보상과 평가 정확도에서 GRPO를 일관되게 앞선다고 쓴다. 그림에서 학습 마지막 시점의 보상과 정확도는 GRPO가 가장 낮지만, 정확도 곡선은 학습 중간에 여러 번 교차한다. 독립 실행 3회를 비교한 별도 실험에서는 Dr. GRPO가 토큰 효율과 최종 정확도 모두 앞섰으며, 논문은 이를 통계적으로 유의한 개선으로 보고한다.

## R1 템플릿이 무너뜨린 점수와 GSM-8K로 끌어올린 점수

템플릿이 초기 점수를 좌우한다면 RL의 경과도 달라질 수 있다. 저자들은 Qwen2.5-Math-1.5B에서 세 템플릿과 네 질문 세트를 조합해 Dr. GRPO로 학습했다. 질문 세트는 다양한 출처를 합친 ORZ(57k), 고교 경시 수준의 MATH(12k), 초등 수준의 GSM(8k), 기초 사칙연산인 ASDiv(2k)다.

![템플릿과 질문 세트 조합별 RL 학습 곡선](/assets/img/posts/understanding-r1-zero-like-training-a-critical-p/figure6.png){: w="700" }
_그림 4. 왼쪽부터 R1 템플릿, Qwen-Math 템플릿, 템플릿 없음. 시작점의 높이와 질문 세트에 따른 벌어짐을 함께 본다 (원문 Figure 6)_

적절한 질문 세트가 주어지면 세 템플릿 모두 약 40%의 비슷한 정확도에 도달했다. 도달하는 조건은 달랐다. 모델과 맞지 않는 R1 템플릿에서는 범위가 좁은 GSM-8K와 ASDiv-2K가 ORZ-57K, MATH-12K보다 낮은 점수에서 정체했다. Qwen-Math 템플릿에서는 평가 문제보다 훨씬 쉬운 GSM-8K로 학습했을 때 최종 성능이 가장 높았고, 정확도가 거의 두 배가 되었다.

저자들의 해석은 모델과 템플릿의 궁합에 따라 RL이 하는 일이 달라진다는 것이다. 궁합이 나쁘면 RL이 능력을 다시 세워야 하므로 넓은 질문 범위가 필요하다. 궁합이 맞으면 작고 분포가 다른 질문 세트로도 이미 있는 추론 행동을 강화할 수 있다.

RL의 향상 폭도 어느 점수를 출발점으로 삼느냐에 따라 달라진다. 논문의 레시피로 학습한 Oat-Zero-1.5B의 평균은 42.1%다. Qwen 템플릿 점수를 기준으로 하면 24.2%에서 42.1%로 17.9%p 올랐고, 템플릿 없는 점수를 기준으로 하면 33.1%에서 42.1%로 9.0%p 올랐다. 앞의 수치에는 템플릿이 떨어뜨린 능력을 회복한 몫이 섞여 있다. 저자들도 템플릿이 먼저 능력을 훼손하고 RL이 이를 되살린다는 점을 들어, 순수 RL의 효과를 크게 주장하는 데 더 신중해야 한다고 쓴다.

## Llama-3.2-3B의 수학 사전학습이 바꾼 RL 이후 점수

Qwen2.5는 처음부터 수학에 강한 모델이다. 저자들은 약한 모델에서도 같은 방식이 통하는지 보려고 Llama-3.2-3B를 세 상태로 준비했다. 원본, FineMath 데이터로 추가 사전학습한 모델, 그 모델을 다시 NuminaMath-1.5의 질문-답변 연결 텍스트로 학습률 $1\times10^{-5}$에서 2 에폭 학습한 NuminaQA 모델이다. 마지막 모델은 Qwen2.5의 사전학습에 대한 가설을 본뜬 것이다. RL에는 Dr. GRPO와 R1 템플릿을 사용했다.

| 출발 모델 | RL 전 평균 (%) | RL 후 평균 (%) |
|---|---:|---:|
| Llama-3.2-3B | 3.3 | 6.8 |
| Llama-3.2-3B-FineMath | 6.0 | 14.8 |
| Llama-3.2-3B-NuminaQA | 0.14 | 20.7 |

원본 Llama도 RL로 향상되지만 폭이 작고, 수학 사전학습을 거치면 도달점이 높아진다. NuminaQA 모델은 RL 전 점수가 셋 중 가장 낮은데 RL 후 점수는 가장 높다. 이 표에서는 베이스 모델의 벤치마크 점수가 RL 이후의 도달점을 예측하지 못한다. NuminaQA의 RL 후 점수 20.7%는 Llama-3.2-3B-Instruct의 17.1%보다도 높다.

![Llama 베이스 모델별 RL 곡선과 GRPO·Dr. GRPO의 정확도 및 응답 길이](/assets/img/posts/understanding-r1-zero-like-training-a-critical-p/figure7.png){: w="700" }
_그림 5. 왼쪽은 사전학습 상태별 RL 곡선, 오른쪽은 GRPO와 Dr. GRPO의 정확도(실선)와 응답 길이(점선)다 (원문 Figure 7)_

오른쪽 그래프는 길이 편향을 Llama 계열에서 다시 확인한다. GRPO로 학습하면 정확도와 응답 길이가 함께 오르는 "double-increase"가 나타나, 수학 사전학습 뒤 Llama에서도 긴 사고 과정이 출현한 것처럼 보일 수 있다. Dr. GRPO에서는 학습 후반의 정확도가 GRPO보다 높으면서도 응답 길이는 초기보다 짧아졌다.

## Oat-Zero-7B의 AIME24 43.3%를 읽는 조건

저자들은 분석 결과를 묶어 간소한 레시피를 제시한다. Qwen2.5-Math-7B를 Qwen-Math 템플릿과 MATH의 레벨 3~5 문항으로 Dr. GRPO 학습하며, A100 8장으로 27시간이 걸렸다. 베이스 모델의 문맥 길이가 4k이므로 비교 모델의 생성 한도는 기본적으로 3k로 맞췄고, 더 긴 문맥으로 학습된 모델은 8k 결과를 함께 실었다. 단위는 정확도(%)다.

| 모델 | AIME24 | AMC | MATH500 | Minerva | OlympiadBench | 평균 |
|---|---:|---:|---:|---:|---:|---:|
| SimpleRL-Zero-7B | 26.7 | 60.2 | 78.2 | 27.6 | 40.3 | 46.6 |
| PRIME-Zero-7B | 16.7 | 62.7 | 83.8 | 36.0 | 40.9 | 48.0 |
| OpenReasoner-Zero-7B (3k) | 13.3 | 47.0 | 79.2 | 31.6 | 44.0 | 43.0 |
| OpenReasoner-Zero-7B (8k) | 13.3 | 54.2 | 82.4 | 31.6 | 47.9 | 45.9 |
| Oat-Zero-7B | 43.3 | 62.7 | 80.0 | 30.1 | 41.0 | 51.4 |
| R1-Distill-Qwen-7B (3k) | 10.0 | 26.2 | 60.1 | 23.0 | 23.1 | 28.5 |
| R1-Distill-Qwen-7B (8k) | 33.3 | 68.4 | 88.1 | 35.9 | 47.7 | 54.7 |
| Qwen2.5-Math-7B-Instruct | 16.7 | 53.0 | 83.6 | 29.8 | 42.7 | 45.1 |

논문은 AIME24 43.3%를 최고 성능으로 보고하고, Oat-Zero-7B는 Zero 계열 중 평균도 가장 높다. 이 우위는 벤치마크 전반에 고르지 않다. PRIME-Zero-7B와 비교하면 AMC는 같고 MATH500과 Minerva는 낮으며 OlympiadBench는 거의 같다. 평균에서 앞서는 것은 AIME24 점수 때문이다. R1-Distill-Qwen-7B는 생성 한도가 3k에서 8k로 늘면 평균이 28.5%에서 54.7%로 올라 Oat-Zero-7B를 넘으므로, 순위는 토큰 한도에도 좌우된다.

이 표에는 같은 조건에서 GRPO로 학습한 7B 모델이 없다. SimpleRL-Zero와 OpenReasoner-Zero는 PPO를 쓰는 등 비교 대상의 학습 방식이 다르므로, 43.3% 중 편향 제거가 기여한 몫은 이 표로 분리되지 않는다. GRPO와 Dr. GRPO를 직접 비교한 근거는 Qwen2.5-1.5B와 Llama-3.2-3B 계열의 실험이며, 과제는 모두 정답을 규칙으로 검증할 수 있는 수학이다. 프로세스 보상에도 편향 분석이 적용된다고 저자들은 언급하지만, 실험의 보상은 최종 답의 정오다.

DeepSeek-R1-Zero의 길이 증가에 대한 주장도 범위가 제한된다. 저자들은 그 현상이 GRPO의 편향에서도 비롯되었을 수 있다고 쓰며, DeepSeek 규모에서 두 목적함수를 비교하지는 않았다. Qwen2.5가 질문-답변 연결 텍스트로 사전학습되었다는 설명 역시 템플릿 실험과 양립하는 가설이다.

응답 길이로 나누는 손실을 쓰고 있다면, 길이 증가를 추론 능력의 지표로 읽기 전에 정답과 오답의 길이를 나누어 기록하고 분모를 상수로 바꾼 실행과 비교할 필요가 있다. 정답 길이는 비슷한데 오답만 계속 길어진다면 길이 편향을 먼저 의심할 수 있다.
