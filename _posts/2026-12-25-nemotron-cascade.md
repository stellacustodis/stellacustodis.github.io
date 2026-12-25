---
title: "Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models"
seo_title: "Nemotron-Cascade 논문 리뷰: 도메인을 순서대로 학습하는 RL"
date: 2026-12-25 08:00:00 +0900
permalink: /posts/nemotron-cascade/
categories:
  - AI
  - Paper Review
tags: [paper-review, llm, reinforcement-learning, rlhf, grpo, reasoning]
description: "RLHF, 지시 이행, 수학, 코드, SWE를 한 도메인씩 차례로 강화학습하는 Nemotron-Cascade를 정리한다. 단계별 표를 누적해 어느 단계가 성능을 올렸는지, 앞 단계의 능력이 얼마나 남는지 확인한다."
related: [flexibility-trap, llama-2-open-foundation-and-fine-tuned-chat-mode, paper-review-alignment-scaling, scaling-instruction-finetuned-language-models]
paper:
  authors: "Boxin Wang, Chankyu Lee, Nayeon Lee, Sheng-Chieh Lin, Wenliang Dai, Yang Chen, Yangyi Chen, Zhuolin Yang, Zihan Liu, Mohammad Shoeybi, Bryan Catanzaro, Wei Ping"
  venue: "40th Conference on Neural Information Processing Systems (NeurIPS 2026)"
  url: "https://openreview.net/forum?id=96v36aMNTx"
  arxiv: "https://arxiv.org/abs/2512.13607"
---

범용 추론 모델을 강화학습으로 만들려면 성격이 다른 보상을 함께 다뤄야 한다. 수학 답안은 규칙으로 즉시 채점하지만, 코드는 테스트를 실행해야 하고, 대화 품질은 보상 모델이 점수를 매긴다. 응답 길이도 도메인마다 다르다. DeepSeek-R1과 Qwen3은 여러 도메인의 프롬프트를 섞어 함께 학습했다. 이 논문의 Cascade RL은 도메인을 하나씩 차례로 학습한다. NeurIPS 2026 Main Track의 Best Paper 가운데 하나다.

순차 학습에서 먼저 걱정할 문제는 앞에서 배운 능력을 잊는 것이다. 논문은 모든 단계 뒤에 같은 벤치마크를 다시 측정해 이 질문에 답한다.

## RLHF에서 SWE까지, 일반적인 도메인부터 좁혀 간다

출발점은 Qwen3-8B-Base와 Qwen3-14B-Base다. 지도 미세조정(SFT)을 두 단계로 마친 뒤 다섯 번의 RL을 이어 간다.

![SFT 뒤에 다섯 단계의 RL을 잇는 학습 파이프라인](/assets/img/posts/nemotron-cascade/figure2.png){: w="700" }
_그림 1. RLHF, 지시 이행, 수학, 코드, SWE 순서로 RL을 적용한다. 논문 Figure 2._

각 단계는 보상과 최대 응답 길이를 따로 정한다.

| 단계 | 보상 | 최대 응답 길이 |
|---|---|---|
| RLHF | 72B 보상 모델의 점수 | 12K |
| 지시 이행 (IF-RL) | 규칙 검증기, thinking 전용 모델은 보상 모델 점수를 결합 | 8K, thinking 전용 모델은 2단계에서 16K |
| 수학 | 정답이면 1, 오답이면 0 | 8B는 24K → 32K → 40K, 14B는 28K → 40K |
| 코드 | 모든 테스트를 통과하면 1, 아니면 0 | 44K–48K |
| SWE | 정답 패치와의 유사도 | 16K |

RL 데이터의 프롬프트는 SFT 데이터와 겹치지 않게 했다. RLHF 데이터에서는 수학과 경쟁 프로그래밍 프롬프트를 뺐다. 초기 실험에서 수학 프롬프트를 남겨 두자 AIME25가 2% 떨어졌고, 저자들은 이 영역에서 보상 모델이 규칙 기반 검증기만큼 믿을 만하지 않다고 본다.

## KL 항을 뺀 GRPO

모든 단계가 같은 목적함수를 쓴다. 질문 $q$에 응답 $G$개를 뽑고, 그룹 안에서 정규화한 보상을 모든 토큰의 이득(advantage)으로 쓴다.

$$
\mathcal J_{\mathrm{GRPO}}(\theta)=
\mathbb E_{(q,a)\sim\mathcal D,\ \{o_i\}_{i=1}^{G}\sim\pi_\theta(\cdot\mid q)}
\left[\frac{1}{\sum_{i=1}^{G}|o_i|}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|}\hat A_{i,t}\right]
$$

$$
\hat A_{i,t}=\frac{r_i-\mathrm{mean}(\{r_i\})}{\mathrm{std}(\{r_i\})}
$$

매번 현재 정책에서 응답을 뽑아 한 번만 갱신하므로 중요도 비율은 1이다. 기준 정책과의 KL 항도 없앴다. 논문은 그 결과를 그룹 정규화 보상을 쓴 REINFORCE로 설명한다.

이 식은 왜 문제 난이도를 관리해야 하는지도 보여 준다. 응답 $G$개가 모두 맞거나 모두 틀리면 보상이 평균과 같아 이득이 0이고, 그 문제에서는 기울기가 나오지 않는다. 수학 RL은 에폭마다 정답률이 100%나 0%인 문제를 빼고, 어려운 문제는 10%, 쉬운 문제는 1% 확률로 다시 넣는다. 논문은 이 방식으로 약 90%의 표본이 학습 신호를 낸다고 보고한다.

## 도메인별로 다르게 설계한 보상

**지시 이행.** 규칙 검증기만 쓰면 "300단어 이내로 요약하라"는 요청에 엉성한 요약을 내도 단어 수만 맞으면 만점이다. thinking 전용 모델에서는 검증을 통과한 응답에만 보상 모델의 점수를 더한다.

$$
r_i=
\begin{cases}
R_{\mathrm{IF}}(o_i)+\mathrm{sigmoid}(\hat R_{\mathrm{RM}}(o_i)), & R_{\mathrm{IF}}(o_i)=1\\
0, & \text{otherwise}
\end{cases}
$$

$\hat R_{\mathrm{RM}}$은 그룹 안에서 평균 0, 표준편차 1로 정규화한 보상 모델 점수다. 시그모이드 값이 0과 1 사이이므로 제약을 지킨 응답의 보상은 항상 1보다 크고, 제약을 어긴 응답은 품질이 좋아도 0이다. 품질은 제약을 지킨 응답 사이의 순위만 정한다.

**수학의 응답 길이.** 24K 단계는 지나치게 긴 추론을 압축하고, 32K 단계는 길이를 안정시키며, 40K 단계는 다시 늘린다. 24K 단계에서는 한도를 넘은 응답을 0점 처리하지 않고 학습에서 제외한다. 처음에는 미완성 비율이 30–50%에 이르므로 0점을 주면 어려운 문제의 긴 추론까지 벌하게 된다. 40K 단계 뒤에는 AIME 고난도 문제의 정확도가 30%에서 40%로 올랐다. 14B는 시작 정확도가 이미 높아 압축 단계를 줄이고 28K에서 바로 40K로 넘어간다.

**SWE.** 패치를 Docker에서 실행해 채점하는 대신 정답 패치와 비교한다. 완전히 같으면 1, 원래 코드와 같으면 0, 파싱할 수 없으면 −1이다. 나머지는 Kimi-Dev-72B에 의미가 같은지 묻고 "YES" 토큰의 확률을 보상으로 쓴다. 실행 환경 없이 규모를 키울 수 있지만, 정답과 다른 방식으로 버그를 고친 패치의 점수는 이 모델의 판단에 달려 있다.

## 단계별 표를 누적하면 RLHF의 몫이 가장 크다

논문은 단계마다 직전 단계와의 차이를 표로 싣는다. 14B-Thinking의 값을 한 줄로 이으면 능력이 언제 생기고 얼마나 남는지 볼 수 있다.

| 벤치마크 | SFT | RLHF | IF-RL | 수학 | 코드 | SWE |
|---|---|---|---|---|---|---|
| LiveCodeBench v6 | 63.1 | 72.3 | 72.7 | 72.4 | 74.8 | 74.6 |
| AIME 2025 | 81.1 | 81.8 | 82.3 | 83.3 | 83.5 | 83.3 |
| SWE-bench Verified | 34.5 | 38.8 | 38.4 | 39.7 | 39.6 | 43.1 |
| IFEval | 69.8 | 56.2 | 81.3 | 84.3 | 81.8 | 81.9 |
| ArenaHard | 76.9 | 93.1 | 90.2 | 89.3 | 89.8 | 89.5 |

![Cascade RL 단계에 따른 LiveCodeBench v6 정확도](/assets/img/posts/nemotron-cascade/figure1.png){: w="650" }
_그림 2. 14B-Thinking의 LiveCodeBench v6 정확도. 가장 가파른 구간은 코드 RL이 아니라 RLHF다. 논문 Figure 1._

LiveCodeBench v6는 전체 11.5점 가운데 9.2점이 RLHF에서 올랐다. 코드 RL의 증가분은 2.4점이다. RLHF 데이터에는 수학과 코드 프롬프트가 없었는데도 코드 점수가 가장 크게 움직였다. 8B 통합 모델도 같은 경향을 보여 14.4점 중 10.5점이 RLHF에서 나왔다.

저자들은 RLHF가 장황함과 반복을 줄여 정해진 토큰 안에서 답을 끝내게 한다고 설명한다. 아래 그림의 토큰 수를 보면 이 설명이 모든 난이도에 똑같이 들어맞지는 않는다.

![난이도별 정확도와 평균 추론 토큰 수](/assets/img/posts/nemotron-cascade/figure8.png){: w="800" }
_그림 3. 8B 통합 모델의 LiveCodeBench v6 정확도(실선)와 평균 추론 토큰 수(회색 점선). 논문 Figure 8._

본문은 RLHF 단계에서 추론 토큰이 급격히 줄었다고 쓰지만, 그림에서 어려운 문제의 토큰 수는 RLHF 뒤에도 거의 그대로이고 정확도만 크게 올랐다. 평균 길이가 줄어든 것만으로는 이 구간의 향상을 설명하기 어렵다. 토큰 수가 뚜렷하게 줄어드는 곳은 오히려 다음 단계인 IF-RL이고, 이때 정확도는 거의 변하지 않는다. 코드 RL은 토큰을 다시 늘리며 중간·고난도 문제의 정확도를 끌어올린다.

## 망각은 드물지만 없지는 않다

저자들은 RL이 SFT보다 망각에 강한 이유를 네 가지로 든다. 정책이 스스로 표본을 만들기 때문에 유용한 옛 행동이 계속 나타나고, 목표가 특정 토큰 분포가 아니라 보상이며, 도메인 사이의 보상 구조가 비슷하고, 프롬프트를 겹치지 않게 나누고 일반적인 도메인부터 학습했다는 것이다. 이 가운데 어느 요인이 실제로 작용했는지 분리한 실험은 없다.

표에는 예외도 있다. RLHF 직후 14B의 IFEval은 69.8에서 56.2로 떨어졌다. 저자들은 RLHF 프롬프트가 IFEval과 의미상 겹치고, 사람이 선호하는 품질과 엄격한 제약이 충돌한 결과로 본다. 보상이 충돌할 때 망각이 생긴다는 논문의 설명과 맞는 사례다. 이 손실은 바로 뒤의 IF-RL이 회복했다.

ArenaHard는 다르게 움직인다. RLHF 뒤 93.1에서 IF-RL 뒤 90.2로 내려갔고 마지막에도 89.5다. SFT의 76.9보다는 훨씬 높지만, RLHF로 얻은 최고점은 되찾지 못했다. 순서를 바꾸면 결과도 달라진다. 저자들은 IF-RL을 RLHF보다 먼저 한 실험에서 훨씬 나쁜 결과를 얻었다고 적었다.

## 통합 모델의 간격은 두 모드를 함께 정렬해 좁힌다

8B는 `/think`와 `/no_think`로 사고 모드를 전환하는 통합 모델과 thinking 전용 모델을 모두 만들었다. SFT에서는 일반 도메인 프롬프트마다 두 모드의 응답을 짝지어 학습한다. RLHF에서는 배치를 절반씩 두 모드에 배정한다. 평가를 thinking 모드로만 해도 절반씩 섞은 학습이 한 모드만 쓴 학습보다 ArenaHard, AIME, LiveCodeBench에서 모두 높았다.

IF-RL은 non-thinking 모드에만 적용한다. 그런데도 thinking 모드의 IFEval이 85.3에 이르렀다. 최종 8B 통합 모델과 thinking 전용 모델의 LiveCodeBench v6는 71.1과 71.4, SWE-bench Verified는 37.2와 38.5로 비슷하고, IFEval은 90.2와 83.7로 통합 모델이 높다. 다만 통합 모델의 IFEval은 non-thinking 모드에서 잰 값이다. 14B는 자원 제약으로 thinking 전용 모델만 학습했으므로, 14B에서도 간격이 사라지는지는 확인되지 않았다.

## 큰 보상 모델과 높은 온도가 주는 이득과 위험

RLHF의 안정성은 보상 모델의 크기에 크게 좌우됐다. 7B 보상 모델은 응답 길이를 늘려 점수를 얻는 쪽으로 정책을 이끌었다. AceReason-Nemotron-1.0-7B를 학습한 초기 실험에서는 KL 벌점에 시퀀스 단위 손실과 보상 정규화를 더하자 안정적으로 학습되는 구간이 350스텝에서 950스텝으로 늘었다. 72B 보상 모델에서는 이런 장치를 빼도 결과가 비슷하거나 조금 나았다. 저자들은 이 기법들을 불안정할 때만 꺼내 쓰는 도구로 권한다.

![코드 RL의 샘플링 온도에 따른 엔트로피와 정확도](/assets/img/posts/nemotron-cascade/figure6.png){: w="800" }
_그림 4. 온도 1.0은 정확도가 가장 높지만 100스텝 이후 엔트로피가 급등한다. 논문 Figure 6._

코드 RL은 온도 1.0에서 LiveCodeBench v5 정확도가 가장 높았다. 같은 설정에서 학습 후반의 토큰 엔트로피가 급격히 커지고 정확도도 정점에서 내려온다. 논문은 높은 온도의 탐색을 살리면서 엔트로피를 안정시키는 방법을 남은 과제로 둔다.

## 교사를 넘은 결과와 비교의 범위

SFT의 코드 응답은 671B 모델인 DeepSeek-R1-0528이 만들었다. 14B-Thinking은 LiveCodeBench v6에서 74.6으로 교사의 73.3을 넘었다. 모든 영역에서 넘은 것은 아니다. GPQA-Diamond는 69.6 대 81.0, AIME 2025는 83.3 대 87.5로 교사가 앞선다. SWE-bench Verified도 Agentless 조건에서 43.1 대 57.6이다. 도구 호출은 따로 RL을 하지 않았고, BFCL V3에서 8B 모델은 64.4로 Qwen3-8B의 68.1보다 낮다.

본문은 14B가 Qwen3-Next-80B-A3B-Thinking을 모든 경쟁 프로그래밍 벤치마크에서 넘는다고 쓰지만, 표 9의 LiveCodeBench Pro 25Q2 Easy는 68.9 대 69.1이고 25Q1 Medium은 16.3으로 같다. 전체로 보면 앞서지만 전부는 아니다.

IOI 2025의 343.37점은 은메달 기준선 338.01을 넘는다. 이 점수는 한 번의 생성으로 얻은 것이 아니다. 128K 토큰 예산으로 라운드마다 후보 20개를 만들고, 제출 결과와 이미 푼 부분 문제의 코드를 다음 프롬프트에 넣어 최대 50라운드를 반복했다.

## 섞어서 학습한 모델과의 비교가 빠져 있다

논문은 도메인을 섞는 방식이 인프라와 하이퍼파라미터 조정을 어렵게 하고 결국 최적에 못 미치는 성능을 낸다고 주장한다. 그런데 같은 SFT 모델, 같은 데이터, 같은 계산량으로 다섯 도메인을 섞어 학습한 기준선은 싣지 않았다. DeepSeek-R1이나 Qwen3과의 비교는 기본 모델과 데이터가 달라 이 질문에 답하지 못한다. 실험이 뒷받침하는 결론은 순차 학습이 잘 작동하고 뒤 단계가 앞 단계를 크게 망가뜨리지 않는다는 데까지다. 섞는 것보다 낫다는 결론에는 직접 비교가 필요하다.

단계별 증감도 순서에 묶인 값이다. 코드 RL의 2.4점은 RLHF, IF-RL, 수학을 거친 모델에서 잰 추가 이득이지, 코드 RL만 했을 때의 효과가 아니다. 저자들도 1점 안팎의 변화 상당수를 체크포인트와 평가의 분산으로 돌리지만, 표에 분산은 표시하지 않았다.

그럼에도 이 방식의 실용적인 장점은 분명하다. 각 단계의 보상, 응답 길이, 난이도 관리를 따로 조정하고, 문제가 생기면 그 단계만 다시 볼 수 있다. 작은 모델의 후학습을 설계한다면 도메인별 보상을 정교하게 만들기 전에 좋은 보상 모델로 응답 품질부터 정리하는 순서를 먼저 시험해 볼 만하다. GRPO를 확산 언어 모델에 적용한 [JustGRPO](/posts/flexibility-trap/), RLHF의 보상 모델 구성을 자세히 다룬 [Llama 2](/posts/llama-2-open-foundation-and-fine-tuned-chat-mode/)와 함께 읽으면 어떤 요소가 공통이고 무엇이 달라졌는지 비교하기 좋다.
