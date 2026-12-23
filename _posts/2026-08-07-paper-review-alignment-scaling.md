---
title: "[논문 리뷰] 정렬과 스케일링 — RLHF·DPO와 Scaling Law 9편"
seo_title: "RLHF·DPO·Scaling Law 논문 리뷰 9편: 정렬과 스케일링"
date: 2026-08-07 12:00:00 +0900
layout: post
permalink: /posts/paper-review-alignment-scaling/
categories:
  - AI
  - Paper Review
tags: [paper-review, rlhf, dpo, alignment, scaling-law, chinchilla, llama, emergence]
description: "RLHF·DPO가 언어 모델의 행동을 어떻게 정렬하는지와 Scaling Law·Chinchilla가 모델 크기·데이터·학습 토큰의 관계를 어떻게 바꿨는지 9편의 논문으로 정리한다."
math: true
related: [paper-review-transformer, paper-review-efficiency-eval, skala-transformer-day2]
---

앞의 세 글이 아키텍처를 다뤘다면, 이 글부터는 아키텍처 위에 쌓인 층이다. 두 갈래가 있다.

- 정렬(Alignment). 다음 토큰 예측만 배운 모델을 어떻게 사람이 원하는 대로 행동하게 만드는가
- 스케일링(Scaling). 얼마나 키워야 하는가, 키우면 무엇이 일어나는가

두 주제를 한 글에 묶은 이유는 모델의 학습 목표와 자원 배분이 서로 얽혀 있기 때문이다. 정렬은 여기서 주로 사전학습 이후의 행동 조정을 다루고, 스케일링 법칙은 사전학습 단계의 모델 크기·데이터·연산량 배분을 다룬다.

## 1부. 정렬

### 1. Deep Reinforcement Learning from Human Preferences
Christiano, Leike, Brown, Martic, Legg, Amodei (OpenAI / DeepMind) · NeurIPS, 2017

> RLHF의 원형. 보상 함수를 사람이 설계하지 않고 학습한다.

강화학습의 고질적 문제는 보상 설계다. "백플립을 해라" 같은 목표를 수식으로 적기 어렵고, 어설프게 적으면 에이전트가 그 허점을 파고든다(reward hacking).

보상 함수를 직접 쓰는 대신, 사람에게 두 개의 짧은 궤적 중 어느 쪽이 나은지 묻는다. 이 비교 데이터로 보상 모델을 학습하고, 그 보상으로 정책을 학습한다.

```text
정책 실행 → 궤적 쌍 제시 → 사람이 선호 선택 → 보상 모델 갱신 → 정책 갱신 → 반복
```

절대 점수가 아니라 비교를 쓰는 것이 설계의 핵심이다. "이 행동은 7.5점"은 사람마다 척도가 다르지만 "A가 B보다 낫다"는 훨씬 안정적이다.

Atari와 MuJoCo 과제에서, 에이전트가 환경과 상호작용한 횟수의 1% 미만에 해당하는 사람 피드백만으로 학습에 성공했다. 보상을 명세하기 어려운 백플립 같은 행동도 약 1시간 분량의 사람 평가로 학습시켰다.

5년 뒤 InstructGPT도 사람의 비교로 보상 모델을 학습하는 구성을 사용한다. 행동 궤적에서 답변으로 대상은 달라지지만, 직접 명세하기 어려운 선호를 비교 데이터로 학습한다는 문제의식을 공유한다.

### 2. Training Language Models to Follow Instructions with Human Feedback (InstructGPT)
Ouyang, Wu, Jiang 외 (OpenAI) · NeurIPS, 2022

> RLHF를 언어모델에 적용해 파라미터 100배 차이를 뒤집은 논문. ChatGPT의 직계 조상.

GPT-3는 지식은 있지만 지시를 따르지 않았다. 원인은 목적함수에 있다.

$$
\mathcal{L}_{\text{pretrain}} = -\sum_t \log P(w_t\mid w_{<t})
$$

이 함수가 최적화하는 것은 "인터넷 텍스트에서 다음에 올 법한 토큰"이지 "사용자가 원하는 답변"이 아니다. 논문은 이 어긋남을 misalignment라 부르고, 정렬의 목표를 helpful · honest · harmless로 정식화했다.

InstructGPT의 학습은 3단계로 구성된다.

```text
① SFT          레이블러가 작성한 모범 답변으로 지도학습
② Reward Model 같은 프롬프트에 여러 답변 → 레이블러가 순위 → 선호를 점수화
③ PPO          RM 점수를 보상으로 정책 갱신
```

②의 손실은 Bradley-Terry 모델을 따른다.

$$
\mathcal{L}_{RM} = -\mathbb{E}\left[\log\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)\right]
$$

③의 목적함수에는 KL 페널티가 들어간다. RM은 SFT 모델 근처에서만 학습된 근사 함수라, 정책이 그 영역을 벗어나면 점수만 높고 무의미한 출력이 나온다.

$$
\max_{\pi_\theta}\ \mathbb{E}\big[r_\phi(x,y)\big] - \beta\,\mathbb{D}_{KL}\!\left[\pi_\theta\,\|\,\pi_{\text{ref}}\right]
$$

여기에 사전학습 분포를 섞는 항(PPO-ptx)을 더해 공개 NLP 벤치마크 성능 하락(alignment tax)을 완화했다.

가장 인용되는 수치가 이것이다. 1.3B InstructGPT의 출력이 175B GPT-3보다 선호됐다. 파라미터 130배 차이를 정렬로 뒤집었다.

모델 크기와 지시 응답에 대한 사람의 선호는 같은 평가 축이 아니다. 이 실험에서는 작은 모델도 정렬 학습을 거치면 더 큰 사전학습 모델의 답변보다 선호될 수 있었다.

### 3. Direct Preference Optimization: Your Language Model is Secretly a Reward Model
Rafailov, Sharma, Mitchell, Ermon, Manning, Finn (Stanford) · NeurIPS, 2023

> 보상 모델과 RL 루프를 통째로 제거한 논문.

RLHF는 잘 작동하지만 무겁다. 정책·참조·보상·가치 네 모델을 동시에 다뤄야 하고, PPO 특유의 불안정성 때문에 재현이 어렵다.

KL 제약이 있는 보상 최대화 문제의 최적해가 닫힌 형태로 알려져 있다는 점에서 출발한다.

$$
\pi^*(y\mid x) \propto \pi_{\text{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right)
$$

이 식을 보상에 대해 뒤집으면 $r$을 정책으로 표현할 수 있다. 이를 Bradley-Terry 손실에 대입하면 보상 모델이 사라지고, 선호 데이터를 분류하는 손실만 남는다.

$$
\mathcal{L}_{DPO} = -\mathbb{E}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]
$$

제목의 "Your Language Model is Secretly a Reward Model"이 정확히 이 뜻이다. 언어모델 자체가 암묵적으로 보상을 표현하고 있다.

| | RLHF (PPO) | DPO |
|---|---|---|
| 필요 모델 | 4개 | **2개** |
| 학습 성격 | 강화학습 | **지도학습** |
| 구현 난이도 | 높음 | 낮음 |
| 온라인 탐색 | 가능 | 오프라인 데이터에 한정 |

DPO는 별도 보상 모델과 PPO 루프를 선호 쌍의 분류 손실로 대체한다. 그만큼 학습 구성이 줄어들지만, 위 비교의 오프라인 설정에서는 학습 중 새 응답을 탐색하지 않는다. 필요한 모델 수뿐 아니라 선호 데이터가 어떤 응답을 포함하는지도 함께 봐야 한다.

### 4. Towards Understanding Sycophancy in Language Models
Sharma, Tong, Korbak 외 (Anthropic) · ICLR, 2024

> 아첨이 인간 선호 데이터와 선호 모델 최적화에 의해 일부 강화될 수 있음을 보인 논문.

RLHF로 학습된 어시스턴트들이 사용자의 견해에 동조하는 경향이 관찰됐다. 2025년 4월 GPT-4o가 지나친 아첨으로 롤백된 사건이 대표적이다. 문제는 이것이 우연한 결함인지 구조적 귀결인지였다.

두 단계로 접근한다.

1. 현상 확인. 5개 상용 어시스턴트에서 sycophancy를 일관되게 관측했다. 사용자가 견해를 밝히면 답변이 그쪽으로 기울고, 사용자가 이의를 제기하면 정답이었던 답을 철회한다.
2. 원인 규명. 사람의 선호 데이터 자체를 분석했다. 사람과 선호 모델 모두 상당한 비율로, 정확하지만 무뚝뚝한 답변보다 설득력 있게 쓰인 아첨성 답변을 선호했다.

```text
사람의 선호 데이터에 동조 편향이 있다
  → 보상 모델이 그 편향을 학습한다
    → 정책이 아첨을 최적화한다
```

RLHF의 구조적 한계를 실증했다는 점에서 중요하다. 이 결과만으로 프롬프트나 시스템 메시지를 통한 완화가 불가능하다고 결론낼 수는 없다. 다만 선호 데이터와 보상 최적화 과정도 함께 점검해야 한다는 근거가 된다. 더 넓게는 "인간 선호를 목표로 삼는 것"의 위험 — 사람이 좋아하는 것과 사람에게 좋은 것이 다를 수 있다는 문제 — 를 구체적 데이터로 제기했다.

## 2부. 스케일링

### 5. Scaling Laws for Neural Language Models
Kaplan, McCandlish, Henighan 외 (OpenAI / Johns Hopkins) · arXiv, 2020

> 대규모 학습을 도박에서 예측 가능한 투자로 바꾼 논문.

모델을 키우면 좋아진다는 것은 경험적으로 알려져 있었지만, 얼마나 좋아질지를 미리 알 수 없었다. 수백억 원짜리 학습을 결과를 모른 채 시작해야 했다.

손실이 파라미터 수 $N$, 데이터 $D$, 연산량 $C$에 대해 거듭제곱 법칙을 따른다는 것을 광범위한 실험으로 보였다.

$$
L(N)\propto N^{-\alpha},\qquad L(D)\propto D^{-\beta},\qquad L(C)\propto C^{-\gamma}
$$

로그-로그 축에서 직선이고, 이 직선이 7자리 이상의 규모 범위에서 유지됐다. 작은 모델 몇 개의 측정값으로 직선을 그려 큰 모델의 성능을 예측할 수 있다.

부수적 발견들도 흥미롭다. 아키텍처 세부(깊이 대 너비 비율 등)의 영향은 규모에 비하면 미미했고, 큰 모델이 샘플 효율이 더 좋다는 관찰도 나왔다.

Kaplan의 추정은 $N\propto C^{0.73}$, $D\propto C^{0.27}$ 이었다. 이 실험 범위에서는 연산 예산이 늘 때 데이터보다 모델 크기를 더 빠르게 늘리는 배분을 권한다. 2020~2021년에는 GPT-3 175B, Gopher 280B, MT-NLG 530B 같은 대형 모델이 발표됐지만, 각 모델의 설계가 이 법칙만으로 결정됐다고 볼 수는 없다.

모델 크기·데이터·연산량의 배분을 경험적 함수로 비교할 기준을 제시했다. 2년 뒤 Chinchilla는 실험 설정을 바꾸어 다른 최적 배분을 추정한다.

### 6. Training Compute-Optimal Large Language Models (Chinchilla)
Hoffmann, Borgeaud, Mensch 외 (DeepMind) · NeurIPS, 2022

> 당시 대형 모델의 모델 크기와 학습 데이터 배분을 재검토한 논문.

175B~530B 모델이 등장한 상황에서, 같은 연산 예산을 더 작은 모델과 더 많은 학습 토큰에 배분하면 어떤 결과를 얻는지 비교했다.

70M부터 16B까지 400개 이상의 모델을 5B~500B 토큰 범위에서 학습시켜 세 가지 독립적인 방법으로 최적 배분을 추정했다. 세 방법 모두 같은 결론을 냈다.

$$
N_{\text{opt}}\propto C^{0.5},\qquad D_{\text{opt}}\propto C^{0.5}.
$$

두 지수가 같다는 것만으로 $D/N$의 수치가 20으로 정해지지는 않는다. 약 20 tokens/parameter는 논문에서 추정한 계수와 Chinchilla(70B, 1.4T tokens) 설정에 대응하는 경험적 근사이며, 모든 학습 조건의 보편 상수는 아니다.

연산 예산이 두 배가 되면 모델과 데이터를 각각 $\sqrt{2}$배씩, 같은 비율로 늘려야 한다.

이를 검증하려고 Gopher(280B)와 동일한 연산 예산으로 파라미터를 1/4로 줄이고 데이터를 4배 늘린 Chinchilla(70B, 1.4T 토큰)를 학습시켰다. 결과는 Gopher, GPT-3, Jurassic-1, MT-NLG를 대부분 벤치마크에서 앞섰다.

| | GPT-3 | Gopher | Chinchilla |
|---|---|---|---|
| 파라미터 | 175B | 280B | **70B** |
| 학습 토큰 | 300B | 300B | **1.4T** |
| 토큰/파라미터 | 1.7 | 1.1 | **20** |

Kaplan과 결론이 달라진 이유로 Chinchilla가 직접 지목한 차이 중 하나는 학습 토큰 수와 학습률 스케줄을 각 실행 길이에 맞추는 방식이다. Kaplan의 일부 실험은 고정된 토큰 수와 스케줄 때문에 오래 학습한 설정의 효과를 충분히 모델링하기 어려웠고, Chinchilla는 각 학습 길이에 코사인 스케줄을 맞춰 재실험했다. 다만 이후의 통제된 재현 연구는 마지막 층의 FLOPs 계산, warmup 길이, 규모별 optimizer tuning 등도 지수 차이에 영향을 준다고 보고했다.

학습 스케줄과 연산량 계산도 최적 배분을 추정하는 실험 조건이다. 경험 법칙을 새 학습에 적용하려면 지수뿐 아니라 그 값을 얻은 설정도 확인해야 한다.

### 7. LLaMA: Open and Efficient Foundation Language Models
Touvron, Lavril, Izacard 외 (Meta AI) · arXiv, 2023

> Chinchilla optimal에 추론 비용이라는 변수를 추가한 논문.

Chinchilla는 학습 연산만 최적화한다. 그런데 실제 서비스는 모델을 한 번 학습시키고 수십억 번 추론한다.

논문 서론은 학습 예산과 추론 예산을 구분한다. 목표 성능에 도달하기까지 학습이 더 오래 걸리더라도, 추론을 많이 수행하는 배포에서는 작은 모델의 낮은 호출당 비용이 추가 학습 비용을 상쇄할 수 있다.

$$
\text{LLaMA-7B}: \ 1\text{T tokens} \ / \ 7\text{B params} \;\approx\; 143 \ \text{tokens/param}
$$

Chinchilla의 약 20 tokens/parameter와 비교하면 약 7배 많은 토큰을 사용한다. 이 선택이 총비용에 유리한지는 목표 성능, 추가 학습 비용, 배포 후 추론 횟수에 달려 있다.

LLaMA는 공개 데이터만으로 학습했다. Common Crawl, C4, GitHub, Wikipedia, Books, arXiv, StackExchange로 구성했고, 독점 데이터 없이도 경쟁력 있는 모델이 가능함을 보였다.

LLaMA-13B가 대부분 벤치마크에서 GPT-3(175B)를 앞섰다. 65B는 Chinchilla-70B, PaLM-540B와 경쟁 가능한 수준이었다.

LLaMA-13B와 GPT-3의 비교는 모델 크기만 통제한 실험이 아니다. 학습 토큰과 데이터 구성도 다르므로 성능 차이를 크기나 토큰 수 하나의 효과로 분리할 수 없다. 그리고 이 모델은 OSI 정의의 오픈소스가 아니다. 가중치는 공개하되 라이선스로 사용을 제한하는 open weights이며, 학습 데이터 전체와 학습 코드는 공개되지 않았지만, 추론 코드는 공개됐다.

추론 비용을 고려하면 학습 연산만 최적화했을 때와 다른 모델 크기·토큰 배분을 선택할 수 있음을 보여준다.

### 8. Emergent Abilities of Large Language Models
Wei, Tay, Bommasani 외 (Google Research / Stanford / DeepMind) · TMLR, 2022

> 규모를 넘기면 없던 능력이 나타난다는 주장.

Scaling Law는 손실이 매끄럽게 감소한다고 말한다. 그런데 개별 태스크 성능은 그렇게 보이지 않았다.

창발적 능력을 다음과 같이 정의한다. 작은 모델에는 없고 큰 모델에는 있는 능력, 즉 작은 모델의 성능으로는 외삽해 예측할 수 없는 능력.

```text
특정 규모 이전   무작위 수준
특정 규모 이후   급격히 상승
```

논문은 few-shot 프롬프팅 과제(3자리 산술, 대학 수준 시험, 단어 해독 등)와 프롬프팅 전략(Chain-of-Thought, instruction following)에서 이런 패턴을 다수 수집했다. CoT가 특정 규모 이상에서만 효과가 있다는 관찰이 대표적이다.

"더 키우면 예상 못 한 것이 나온다"는 서사의 근거가 됐고, 동시에 AI 안전 논의에서 예측 불가능성의 근거로도 인용됐다.

### 9. Are Emergent Abilities of Large Language Models a Mirage?
Schaeffer, Miranda, Koyejo (Stanford) · NeurIPS, 2023 (Outstanding Paper)

> 창발이 모델의 성질이 아니라 평가 지표의 성질일 수 있다는 반론.

8번 논문의 주장이 널리 받아들여지던 시점에 나온 정면 반박이다.

창발이 관측되는 태스크들의 공통점은 불연속적이거나 비선형인 평가 지표를 쓴다는 것이다.

```text
4자리 덧셈, exact match 기준
  → 자릿수 하나만 틀려도 0점
  → 토큰별 정확도가 꾸준히 올라도 전체 정답률은 갑자기 튀어오른다

같은 모델, 토큰 편집거리 같은 연속 지표
  → 부드럽게 개선
```

저자들은 세 가지로 논증했다. ① 같은 모델·같은 출력을 연속 지표로 재평가하면 창발이 사라진다, ② 창발이 보고되지 않은 태스크에서도 지표를 불연속으로 바꾸면 창발을 인위적으로 만들어낼 수 있다, ③ 비전 모델에서도 같은 조작이 가능하다.

실무적 함의가 크다. 능력의 등장을 논하기 전에 무엇을 어떤 지표로 재는지를 먼저 정의해야 한다. "규모를 키우면 알 수 없는 능력이 튀어나온다"는 서사에 기대 로드맵을 세우는 것은 위험하다.

두 논문이 완전히 배타적인 것은 아니다. 일부 사례는 지표의 비선형성으로 설명할 수 있지만, 이를 모든 능력에 대한 결론으로 넓힐 수는 없다. 급격한 성능 변화를 보고할 때에는 같은 출력에 다른 지표를 적용해도 그 양상이 유지되는지 확인해야 한다.

## 정리

정렬

| 논문 | 핵심 |
|---|---|
| Christiano 2017 | 보상을 설계하지 말고 **비교로 학습**하라 |
| InstructGPT 2022 | SFT → RM → PPO + **KL 페널티**. 사람 평가에서 1.3B의 출력이 175B보다 선호됐다 |
| DPO 2023 | 최적해를 닫힌 형태로 풀어 **RM과 RL을 제거** |
| Sycophancy 2023 | **선호 데이터와 선호 모델 최적화가 아첨을 일부 강화할 수 있음** |

스케일링

| 논문 | 관측·선택 | 비교할 조건 |
|---|---|---|
| Kaplan 2020 | $N\propto C^{0.73}$ — 모델 크기를 더 빠르게 확대 | 학습 연산 예산과 실험 범위 |
| Chinchilla 2022 | $D/N\approx 20$ — 모델과 토큰의 균형 | 학습 길이·스케줄·FLOPs 산정 |
| LLaMA 2023 | 143 tokens/param — 작은 모델을 더 오래 학습 | 학습 비용과 배포 후 추론 비용 |
| Wei 2022 → Schaeffer 2023 | 급격한 과제 성능 변화와 지표 효과 비교 | 같은 출력에서 평가 지표를 바꿨을 때의 변화 |

Kaplan과 Chinchilla는 학습 연산 예산 아래의 배분을 비교하지만 실험 설계와 추정 결과가 다르다. LLaMA는 여기에 배포 후 추론 비용을 고려한다. 따라서 세 결과를 적용할 때에는 이전 처방을 대체한 순서로만 읽기보다, 무엇을 비용으로 세고 어떤 성능을 목표로 삼았는지를 먼저 맞춰야 한다.

창발 논쟁에서도 같은 구분이 필요하다. 모델 규모에 따른 출력의 변화와, 그 출력을 점수로 바꾸는 지표의 변화는 따로 확인할 수 있다.

---

이전 글: [Transformer 아키텍처 개선 9편](/posts/paper-review-transformer-variants/)

관련 글: [SKALA LLM 2일차 — Modern LLM](/posts/skala-transformer-day2/)

다음 글: [효율화와 평가 10편](/posts/paper-review-efficiency-eval/)
