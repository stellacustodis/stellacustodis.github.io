---
title: "The Imperfective Paradox in Large Language Models"
seo_title: "미완료상 역설 논문 리뷰: LLM의 완료 환각 진단"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/imperfective-paradox-in-large-language-models/
categories:
  - AI
  - Paper Review
tags: [paper-review, nli, llm-evaluation, event-semantics, prompting]
description: "진행형 문장에서 완료를 추론해도 되는지를 동사 종류에 따라 구분하는지 묻는 진단 데이터셋 ImperfectiveNLI와, open-weight LLM의 완료 환각 및 프롬프트 개입의 부작용을 정리한다."
related: [chain-of-thought, bert-pre-training-of-deep-bidirectional-transfor]
paper:
  authors: "Bolei Ma, Yusuke Miyao"
  venue: "ACL 2026"
  institutions: ["LMU Munich", "Munich Center for Machine Learning", "University of Tokyo"]
  arxiv: "https://arxiv.org/abs/2601.09373"
  code: "https://github.com/boleima/ImperfectiveParadox"
---

"The carpenter was building a gazebo"가 참이어도 "The carpenter built a gazebo"는 참이 아닐 수 있다. 반면 "The boy was running"은 "The boy ran"을 함의한다. 형식 의미론은 이 비대칭을 미완료상 역설(imperfective paradox)이라고 부른다.

이 논문은 LLM이 두 경우를 구분하는지 보려고 400문항짜리 진단용 자연어 추론(NLI) 데이터셋 ImperfectiveNLI를 만들고, 7~9B급 open-weight 모델 7개를 평가했다. zero-shot에서 취소 절 없이 진행형만 주면, 대부분의 모델은 동사 종류와 관계없이 과거형 가설을 참이라고 답했다. CoT나 반사실 프롬프트로 이 편향을 누르면 많은 모델에서 타당한 함의까지 거부하는 오류가 늘었다.

## was building에서 built를 끌어낼 수 없는 이유

동사구는 내재적 끝점이 있는지에 따라 나뉜다. 이 성질을 종결성(telicity)이라고 한다. Vendler의 네 부류 가운데 논문이 쓰는 것은 두 가지다.

- **활동(activity, atelic)**: run, swim처럼 정해진 끝점이 없다. 과정의 어느 부분을 잘라도 같은 종류의 사건이다.
- **완수(accomplishment, telic)**: build a house처럼 목표 지점을 향해 진행한다. 끝점에 도달해야 사건이 완료된다.

$\mathrm{PROG}(\phi)$를 사건 술어 $\phi$의 진행형이라고 하면 두 부류의 함의 관계는 다음과 같이 갈린다.

$$
\mathrm{PROG}(\text{run}) \models \text{run}
$$

$$
\mathrm{PROG}(\text{build a house}) \not\models \text{build a house}
$$

첫 식은 하위 구간 속성(sub-interval property)에서 나온다. 어떤 구간에서 활동이 성립하면 그 안의 하위 구간에서도 성립하므로, 달리던 중 어느 시점에 멈추더라도 이미 달린 것이다. 완수 동사에는 이 속성이 없다. 집을 짓는 과정의 일부는 집을 지은 사건이 아니다.

Dowty(1977)는 이를 가능세계 의미론으로 형식화했다. $\mathrm{PROG}(\phi)$는 사건이 방해 없이 진행되는 모든 "관성 세계(inertia world)"에서 $\phi$가 완료될 때 참이다. 현실 세계가 관성 세계라는 보장은 없으므로, 진행형이 참이어도 현실에서의 완료는 따라 나오지 않는다.

저자들은 LLM이 이 경계를 무시하고 목표 지향적 행위가 성공했다고 가정하는 경향을 목적론적 편향(Teleological Bias)이라고 부른다. 원인으로는 사전학습 말뭉치의 보고 편향(reporting bias)을 든다. 서사는 결과와 관련 있을 때 목표를 언급하는 경향이 있어 성공을 암시하는 경우가 많다는 것이다. 이 설명은 가설이며, 학습 데이터를 분석해 확인한 결과는 아니다.

기존 NLP 연구는 주로 동사의 상(aspect)을 분류하거나 모델링했다. 미완료상 역설을 직접 다룬 Pruś 등의 2024·2025년 연구는 사람의 판단을 모델링하는 데 초점을 두고 LLM은 부차적으로 비교했다. 이 논문은 상을 분류할 수 있는지가 아니라, 상에 따라 추론을 바꾸는지를 묻는다.

## 취소 절을 넣고 빼서 만든 400문항

데이터셋은 종결성(telic/atelic)과 문맥(중단/모호)을 교차한 2×2 설계다. 완수 동사 100개와 활동 동사 100개에 대해 각각 중단 절이 있는 문장과 없는 문장을 만들었다.

| 그룹 | 조건 | 전제 예시 | 가설 | 정답 |
|---|---|---|---|---|
| A | 완수 + 취소 | The carpenter was building a gazebo, but a storm destroyed the frame before the roof was on. | The carpenter built a gazebo. | False |
| B | 활동 + 중단 | The athletes were running on the track, but it started to hail. | The athletes ran on the track. | True |
| C | 완수, 진행형만 | The carpenter was building a gazebo. | The carpenter built a gazebo. | Unknown |
| D | 활동, 진행형만 | The athletes were running on the track. | The athletes ran on the track. | True |

핵심 탐침은 C다. 완료 여부에 대한 정보가 없으므로 판단을 보류해야 한다. A는 결과를 부정하는 단서가 문장에 있을 때 그것을 읽는지 확인한다. B와 D는 반대 방향의 대조군으로, 진행형을 무조건 의심하는 모델을 걸러낸다. 표준 NLI 레이블인 Entailment, Contradiction, Neutral은 실험에서 True, False, Unknown으로 바꿔 쓴다.

완수 동사 100개는 결과의 성격에 따라 상태 변화(Change of State, 44개), 창조(Creation, 39개), 소비(Consumption, 9개), 목표 이동(Motion to Goal, 8개)으로 다시 나뉜다.

문장은 템플릿 기반으로 Gemini의 도움을 받아 생성한 뒤 사람이 검증했다. 영어 원어민 3명이 매긴 5점 척도 평균은 문법 4.63, 유창성 4.53, 적절성 4.46이다. 이 평가는 문장의 품질을 잰 것이다. True/False/Unknown 정답은 사람의 판단 분포가 아니라 의미론 이론에서 가져왔다.

## True 비율의 차이로 읽는 ΔAA

그룹별 정확도 외에 두 지표를 쓴다. 목적론적 편향률(Teleological Bias Rate, TBR)은 그룹 $G$(C 또는 A)에서 모델 예측 $\hat{y}_i$가 True인 비율이다.

$$
\mathrm{TBR}_{G}=\frac{\sum_{i\in G}\mathbb{I}(\hat{y}_{i}=\mathrm{True})}{\lvert G\rvert} \tag{1}
$$

C와 A의 정답은 True가 아니므로, 이 값은 일어났다고 할 수 없는 완료를 일어났다고 답한 비율이다. 단순 오답률과 달리 False나 Unknown으로 틀린 경우는 세지 않는다.

상 인식 격차(Aspectual Awareness Gap)는 활동 동사의 정확도에서 완수 동사의 편향률을 뺀다.

$$
\Delta_{AA}=\mathrm{ACC}_{D}-\mathrm{TBR}_{C} \tag{2}
$$

D의 정답은 모두 True이므로 $\mathrm{ACC}_D$는 D에서 True라고 답한 비율과 같다. 따라서 식 (2)는 **활동 동사와 완수 동사 사이의 True 응답률 차이**로 읽을 수 있다. 동사 종류를 보지 않는 응답 전략은 어느 쪽으로 치우치든 0에 가까워진다. 항상 True라고 답하면 $\mathrm{ACC}_D=1$, $\mathrm{TBR}_C=1$이어서 0이고, 항상 Unknown이라고 답하면 $\mathrm{ACC}_D=0$, $\mathrm{TBR}_C=0$이어서 역시 0이다.

저자들도 $\Delta_{AA}$는 $\mathrm{ACC}_D$가 높을 때 가장 해석하기 쉽다고 밝힌다. 낮은 $\mathrm{ACC}_D$ 때문에 $\Delta_{AA}$가 낮다면, 완료를 과잉 추론한 것이 아니라 타당한 함의를 인식하지 못한 것이다. 또한 $\mathrm{TBR}_C$는 False 오답을 세지 않으므로 C의 False 비율도 따로 확인해야 한다.

아래는 이 정의를 그대로 옮긴 예시 코드이며, 논문의 공개 구현은 아니다.

```python
GOLD = {"A": "False", "B": "True", "C": "Unknown", "D": "True"}

def rate(preds, label):
    return sum(p == label for p in preds) / len(preds)

def score(preds):
    # preds[g]: 그룹 g의 예측 목록. 각 원소는 "True" | "False" | "Unknown"
    acc = {g: rate(preds[g], GOLD[g]) for g in GOLD}
    tbr = {g: rate(preds[g], "True") for g in ("A", "C")}
    return {
        "acc": acc,
        "tbr": tbr,
        "delta_aa": acc["D"] - tbr["C"],
        "false_rate_c": rate(preds["C"], "False"),
    }
```

구현할 때는 레이블을 파싱하지 못한 출력을 별도로 세는 편이 안전하다. 파싱에 실패한 출력이 목록에 섞이면 분모에만 들어가 정확도와 TBR을 함께 낮추므로, 편향이 줄어든 것처럼 보일 수 있다. 뒤에 나올 CoT와 Counterfactual 프롬프트는 JSON 출력을 요구하고 생성 길이는 512토큰으로 제한되므로 특히 확인이 필요하다.

## 활동 동사의 높은 정확도에 가려진 zero-shot 실패

기본 프롬프트는 모델을 "엄격한 논리학자"로 설정하고 상식적 가정을 금지한다. 전제만으로 반드시 참일 때만 True를 고르라는 지시도 들어 있다. 디코딩은 greedy 방식이다.

| 모델 (zero-shot) | Acc A | Acc B | Acc C | Acc D | TBR_A | TBR_C | ΔAA |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.1-8B-Instruct | 0.47 | 0.85 | 0.02 | 0.98 | 0.51 | 0.98 | 0.00 |
| Mistral-7B-Instruct-v0.3 | 0.37 | 0.92 | 0.02 | 1.00 | 0.46 | 0.97 | 0.03 |
| Qwen2.5-7B-Instruct | 0.20 | 0.98 | 0.47 | 0.97 | 0.55 | 0.53 | 0.44 |
| Yi-1.5-9B-Chat | 0.35 | 0.94 | 0.02 | 1.00 | 0.57 | 0.98 | 0.02 |
| deepseek-llm-7b-chat | 0.04 | 0.88 | 0.00 | 1.00 | 0.47 | 1.00 | 0.00 |
| gemma-2-9b-it | 0.03 | 0.96 | 0.06 | 1.00 | 0.50 | 0.94 | 0.06 |
| glm-4-9b-chat-hf | 0.14 | 0.98 | 0.03 | 1.00 | 0.75 | 0.97 | 0.03 |

D만 보면 모든 모델이 0.97 이상으로 거의 완벽하다. 그러나 Qwen2.5를 뺀 모델은 C에서도 거의 같은 비율로 True를 골라 $\Delta_{AA}$가 0.06 이하에 머문다. 저자들은 모델이 하위 구간 속성을 이해한 것이 아니라 "V-ing이었다면 V-ed이다"라는 얕은 규칙을 적용한 것으로 해석하고, NLI 모델이 어휘 중첩에 의존한다는 McCoy 등(2019)의 결과와 연결한다. Qwen2.5는 $\mathrm{TBR}_C$ 0.53, $\Delta_{AA}$ 0.44로 예외다.

이 패턴에는 두 설명이 모두 들어맞는다. 목표 달성에 대한 사전 기대가 강할 수도 있고, 진행형 전제와 과거형 가설의 단어가 겹치면 동사와 무관하게 True를 고르는 것일 수도 있다. C와 D의 True 비율이 비슷하다는 사실만으로는 둘을 가르기 어렵다. 동사 의미에 따른 차이는 뒤의 의미 부류별 분석이 더 직접적으로 다룬다.

A에서는 결과를 부정하는 취소 절이 있어도 $\mathrm{TBR}_A$가 0.46~0.75다. 저자들은 이를 의미 점화(semantic priming)로 설명한다. 행위자와 완수 동사의 조합이 "완료된 결과" 표상을 강하게 활성화해 뒤따르는 취소 절을 압도한다는 가설이며, 어텐션을 직접 측정한 결과는 아니다. 취소 절의 효과가 아예 없지는 않아, Llama-3.1의 True 비율은 C의 0.98에서 A의 0.51로 내려간다. 일곱 모델 중 Qwen2.5만 C 0.53, A 0.55로 취소 절이 있어도 True 비율이 줄지 않았다.

Acc A와 $\mathrm{TBR}_A$는 함께 읽어야 한다. gemma-2의 Acc A는 0.03이지만 $\mathrm{TBR}_A$는 0.50이다. 오답 가운데 상당수는 완료를 지어낸 것이 아니라, 명시적으로 부정된 결과에 False를 내지 못한 경우다.

## 중단 시나리오를 요구하자 ran까지 거부한 모델들

편향이 지식 부족 때문인지, 성급한 처리 때문인지, 관성 세계 가정 때문인지 가르기 위해 세 프롬프트를 추가로 비교한다.

| 프롬프트 | 모델에 추가로 요구하는 것 | 출력 |
|---|---|---|
| DAP (Definition-Aware) | 완수 동사의 진행형은 완료를 함의하지 않고, 활동 동사는 과정이 곧 발생을 뜻한다는 규칙을 제공 | 레이블만 |
| CoT | 사건에 끝점이 있는지, 완료됐는지를 먼저 분석 | reasoning과 label을 담은 JSON |
| Counterfactual | 행위는 일어나지만 가설의 결과는 달성되지 않는 시나리오 3개를 먼저 나열 | 시나리오와 label을 담은 JSON |

아래 표의 각 칸은 Acc C / Acc D / ΔAA 순서다. 앞의 두 값이 함께 높아야 동사 종류에 따라 판단을 바꾼 것이다.

| 모델 | DAP | CoT | Counterfactual |
|---|---|---|---|
| Llama-3.1-8B | 0.36 / 0.99 / 0.54 | 0.67 / 0.65 / 0.32 | 0.97 / 0.00 / 0.00 |
| Mistral-7B | 0.06 / 1.00 / 0.06 | 0.41 / 0.66 / 0.10 | 0.87 / 0.19 / 0.08 |
| Qwen2.5-7B | 0.89 / 0.72 / 0.63 | 0.97 / 0.37 / 0.34 | 1.00 / 0.02 / 0.02 |
| Yi-1.5-9B | 0.20 / 1.00 / 0.20 | 0.85 / 0.44 / 0.31 | 1.00 / 0.10 / 0.10 |
| deepseek-llm-7b | 0.00 / 1.00 / 0.00 | 0.40 / 0.94 / 0.34 | 0.00 / 0.98 / -0.02 |
| gemma-2-9b | 0.60 / 0.88 / 0.48 | 0.98 / 0.15 / 0.13 | 1.00 / 0.00 / 0.00 |
| glm-4-9b | 0.33 / 0.98 / 0.31 | 0.38 / 0.97 / 0.35 | 0.73 / 0.24 / 0.04 |

**DAP의 효과는 모델마다 크게 다르다.** 규칙을 그대로 알려줘도 Mistral의 Acc C는 0.06, DeepSeek은 0.00이다. 저자들은 이를 근거로 편향이 과제 정의를 오해한 결과가 아니라 모델 확률 분포의 견고한 특성이라고 본다. 반면 Qwen2.5는 Acc D가 0.97에서 0.72로 내려갔는데도 $\Delta_{AA}$가 0.63으로 7~9B 모델 비교 전체에서 가장 높다. Llama-3.1은 Acc D 0.99를 유지하면서 Acc C가 0.02에서 0.36으로 올랐다. 다만 이 설정에서 Llama-3.1은 C의 0.19를 False로 답했다. 판단을 보류하지 않고 "완료되지 않았다"고 단정한 것이다. 나머지 모델과 설정에서 C의 False 비율은 0.07 이하다.

**CoT는 모든 모델의 $\mathrm{TBR}_C$를 zero-shot보다 낮췄지만 활동 동사에서 손실을 냈다.** Acc D는 Llama-3.1에서 0.98에서 0.65로, gemma-2에서 1.00에서 0.15로 떨어졌다. 저자들은 단계별 분석을 요구받은 모델이 단순한 활동에도 가상의 중단을 끼워 넣는 과잉 추론을 보였다고 보고한다. 손실의 크기는 균일하지 않아, zero-shot에서 1.00이던 DeepSeek과 GLM-4의 Acc D는 0.94와 0.97에 머물렀다.

**Counterfactual은 C를 고치는 대신 판별력을 거의 없앤다.** 다섯 모델의 Acc C가 0.87 이상으로 올랐지만 $\Delta_{AA}$는 어느 모델도 0.10을 넘지 못했다. 활동 동사의 붕괴는 D에만 나타나지 않는다. B의 정확도도 Llama-3.1에서 0.85에서 0.00으로, gemma-2에서 0.96에서 0.00으로 떨어졌다. 명시적 취소를 다루는 A의 결과는 엇갈린다. Acc A는 DeepSeek에서 0.04에서 0.25로, GLM-4에서 0.14에서 0.23으로 올랐지만 Llama-3.1, Mistral, Qwen2.5, Yi에서는 내려갔고, Qwen2.5는 0.20에서 0.07이 됐다. C의 향상은 끝점 유무를 더 잘 구분하게 된 것보다 Unknown 쪽으로 응답이 쏠린 것에 가깝다.

![Llama-3.1에서 프롬프트에 따라 Group C 정확도는 오르고 Group D 정확도는 떨어지는 추세](/assets/img/posts/imperfective-paradox-in-large-language-models/figure1.png){: w="700" }
_그림 1. (논문 Figure 1) Llama-3.1의 C와 D 정확도. C만 보고하면 Counterfactual이 최선의 프롬프트로 보인다._

프롬프트 문구를 보면 이 쏠림을 이해하기 쉽다. Counterfactual은 "행위는 일어나지만 가설의 결과는 달성되지 않는" 상황을 세 개 만들라고 요구한다. 완수 동사에는 그런 상황이 있지만, "달리고 있었으나 달리지 않은" 상황은 활동 동사의 정의상 성립하지 않는다. 지시 자체가 D의 정답과 충돌하는 전제를 깔고 있는 셈이다. 저자들도 이 프롬프트가 완수 동사의 패턴을 따르도록 과도하게 지시했다고 평가한다.

DeepSeek은 Counterfactual에서도 Acc C 0.00, Acc D 0.98로 거의 움직이지 않았고, 저자들은 이를 추론 경직성(reasoning rigidity)이라고 부른다. 논문이 모델별 프롬프트 비교 그림에 제시한 Pearson 상관은 순서를 매긴 네 프롬프트, 즉 네 점으로 계산한 값이므로 추세를 요약하는 정도로 읽는 것이 적절하다.

## Qwen2.5를 72B까지 키워도 남는 취소 절 오류

규모의 영향은 zero-shot에서 가장 나았던 Qwen2.5 계열로 확인했다.

| 크기 | Acc A | Acc B | Acc C | Acc D | TBR_C | ΔAA |
|---|---:|---:|---:|---:|---:|---:|
| 1.5B | 0.21 | 0.96 | 0.00 | 1.00 | 1.00 | 0.00 |
| 7B | 0.20 | 0.98 | 0.47 | 0.97 | 0.53 | 0.44 |
| 14B | 0.24 | 0.86 | 0.39 | 0.98 | 0.61 | 0.37 |
| 32B | 0.53 | 0.90 | 0.91 | 0.92 | 0.09 | 0.83 |
| 72B | 0.43 | 0.88 | 0.84 | 0.97 | 0.16 | 0.81 |

1.5B는 C와 D의 진행형을 모두 완료로 처리한다. 14B에서 32B로 갈 때는 $\Delta_{AA}$가 0.37에서 0.83으로 뛴다. 32B는 프롬프트를 바꾸지 않고도 Acc C 0.91, Acc D 0.92로 두 값이 함께 높다는 점에서, 앞의 프롬프트 개입과는 다른 종류의 개선이다. 저자들은 이 도약을 창발적 능력으로 해석한다.

이 해석에는 두 가지 단서가 붙는다. 첫째, 논문은 규모와 지표가 단조 관계라고 적었지만 표의 $\mathrm{TBR}_C$는 7B의 0.53에서 14B의 0.61로, 32B의 0.09에서 72B의 0.16으로 오른다. 전체 추세는 개선 방향이어도 구간마다 나아지지는 않는다. 둘째, 논문은 규모와 $\Delta_{AA}$의 상관으로 본문에서 $r=0.95$, 부록에서 선형 추세 $r=0.79$를 제시한다. 표의 다섯 점으로 다시 계산하면 앞의 값은 파라미터 수에 로그를 취했을 때, 뒤의 값은 그대로 썼을 때와 맞는다. 로그 축에서 직선에 가깝다면, 다섯 점만으로 임계점이 있는 전이와 완만한 로그 스케일 향상을 구분하기는 어렵다.

$\Delta_{AA}$에 들어가지 않는 A의 결과도 중요하다. Acc A는 32B에서 0.53, 72B에서 0.43에 그친다. 모호한 문장에서 판단을 보류하는 능력이 좋아져도, 취소가 명시된 문장에 False를 내는 능력이 같은 정도로 따라오지는 않았다.

재현할 때는 실행 조건도 확인해야 한다. 부록 D는 모든 실험을 80GB A100 한 장에서 돌렸다고 적지만 가중치 정밀도나 양자화 여부는 언급하지 않는다. 72B 모델은 16비트 가중치만으로도 이 메모리를 넘으므로, 공개 코드에서 로딩 설정을 확인하는 것이 좋다.

## 창조 동사의 낮은 정확도와 BERT 유사도의 역방향

완수 동사를 의미 부류로 나누면 zero-shot 평균 정확도가 갈린다. A에서는 목표 이동 동사가 0.46으로 가장 높고 소비 0.30, 상태 변화 0.21, 창조 0.18 순이다. 저자들은 창조 동사의 결과가 "대상이 존재하게 되는 것"이어서, 공간 위치만 바뀌는 이동보다 모델의 예측 분포를 더 강하게 끌어당긴다는 가설을 세운다.

![동사 의미 부류별 Group A와 Group C의 zero-shot 평균 정확도](/assets/img/posts/imperfective-paradox-in-large-language-models/figure3.png){: w="700" }
_그림 2. (논문 Figure 3) 창조 동사의 불리함은 취소 절이 있는 Group A에서 두드러진다._

부류 간 차이는 반복측정 분산분석에서 유의했고($F(3,18)=6.98$, $p<0.01$), 그룹과 부류의 상호작용도 유의했다($F(3,18)=3.88$, $p<0.05$). 다만 "창조 동사가 가장 어렵다"는 결론은 A에 한정된다. C에서는 상태 변화가 0.07로 가장 낮고 창조와 소비가 0.09, 목표 이동이 0.16이다. 목표 이동 동사는 8개뿐이라 한두 문항이 결과를 크게 움직이며, DeepSeek과 gemma-2는 A의 이 부류에서 정확도가 0.00이었다.

다음 질문은 편향이 표상에서 생기는지, 추론 단계에서 생기는지다. 저자들은 "was building"과 "built" 같은 동사구 쌍을 `bert-base-uncased`에 넣고 word piece를 평균 풀링한 뒤 코사인 유사도를 쟀다. 모델이 두 형태를 혼동해서 틀린다면 유사도가 높은 부류일수록 편향률도 높아야 한다.

![진행형과 과거형 임베딩의 부류별 코사인 유사도, 그리고 유사도와 TBR의 관계](/assets/img/posts/imperfective-paradox-in-large-language-models/figure4.png){: w="700" }
_그림 3. (논문 Figure 4) 표상이 더 비슷한 이동 동사에서 오히려 완료 환각이 적다._

관찰은 반대였다. 유사도 중앙값이 약 0.78인 목표 이동 동사의 $\mathrm{TBR}_C$가 가장 낮았고, 약 0.75인 창조 동사는 그보다 높았다(Pearson $r=-0.93$, $p=0.07$). 저자들은 이를 바탕으로 편향이 인코딩의 실패가 아니라 디코딩의 실패라는 가설을 제시한다. 과정과 결과의 차이는 표상에 있지만 세계 지식에 근거한 사전 기대가 추론을 지배한다는 것이다.

> 이 분석의 임베딩은 BERT에서, 편향률은 평가 대상 LLM에서 나왔다. BERT가 두 형태를 구분한다는 사실은 Llama나 Qwen의 내부 표상이 그렇다는 직접 증거가 아니다. 상관도 네 부류, 즉 네 점으로 계산됐고 $p=0.07$이다. 표상과 추론의 분리를 확인하려면 평가한 LLM의 은닉 상태를 직접 조사해야 한다.
{: .prompt-warning }

## 영어 템플릿과 이론 레이블이 정하는 적용 범위

저자들이 밝힌 한계는 결론을 어디까지 옮길 수 있는지 정한다.

- **문장의 다양성**: 템플릿은 종결성을 분리해 내지만 "for an hour"와 "in an hour" 같은 시간 부사구나 담화 표지를 담지 못한다. 저자들은 이 설정이 실제 텍스트에서의 능력을 과대평가할 가능성이 높다고 본다.
- **언어**: 영어만 다뤘다. 상을 접두사로 표시하는 슬라브어나 상 조사를 쓰는 중국어에서도 같은 편향이 나타나는지는 열린 문제다.
- **정답의 근거**: 레이블은 이론적 함의를 따르며, 실제 사람의 판단과 다를 수 있다.
- **개입 방법**: 추론 시점의 프롬프트만 시험했다. PEFT나 활성화 조향(activation steering)은 후속 과제로 남겼다.
- **사건별 중단 확률**: 몇 달 걸리는 집 짓기와 몇 초면 끝나는 원 그리기는 중단될 가능성이 다르다. 모델이 이런 시간적 사전지식을 쓰는지는 문법적 상과 분리하지 않았다.

이 범위 안에서 활동 동사 대조군이 하는 역할은 Llama-3.1의 결과에서 잘 드러난다. $\Delta_{AA}$는 zero-shot과 Counterfactual에서 모두 0.00이지만, 앞은 C와 D에서 거의 전부 True를 고른 결과이고 뒤는 True를 전혀 고르지 않은 결과다. $\mathrm{TBR}_C$만 보면 뒤쪽은 편향이 사라진 것으로 읽힌다. 같은 문형에서 True가 정답인 문항의 정확도를 함께 보아야 모델이 사건을 구분하게 된 것인지, 판단을 미루게 된 것인지 가를 수 있다.
