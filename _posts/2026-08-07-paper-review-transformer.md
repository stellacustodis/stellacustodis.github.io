---
title: "[논문 리뷰] Transformer와 사전학습 시대 — Attention Is All You Need에서 GPT-3까지 6편"
seo_title: "Transformer 논문 리뷰 6편: Attention Is All You Need부터 GPT-3까지"
date: 2026-08-07 10:00:00 +0900
layout: post
permalink: /posts/paper-review-transformer/
categories:
  - AI
  - Paper Review
tags: [paper-review, transformer, self-attention, bert, gpt, elmo, pretraining]
description: "Attention Is All You Need에서 ELMo·GPT·BERT까지 2017~2020년 Transformer와 사전학습 패러다임을 바꾼 6편의 논문을 연결해 설명한다."
math: true
related: [paper-review-nlp-foundations, paper-review-transformer-variants, skala-transformer-day1]
---

[앞 글](/posts/paper-review-nlp-foundations/)에서 정리한 계보가 도달한 지점이 Transformer다. 이 글은 2017년부터 2020년까지, 아키텍처 하나가 NLP 전체를 재편한 4년의 6편을 다룬다.

이 시기의 논문들은 개별 기법보다 패러다임의 전환을 담고 있어서, 각 논문이 "무엇을 처음 보였는가"에 초점을 맞춰 정리했다.

```text
2017  Transformer      recurrence를 제거해도 된다
2018  ELMo             단어 벡터가 문맥에 따라 달라져야 한다
2018  GPT-1            사전학습 + 파인튜닝이 표준이 된다
2019  BERT             양방향 사전학습이 이해 태스크를 지배한다
2019  GPT-2            파인튜닝 없이도 태스크가 된다
2020  GPT-3            가중치를 안 고쳐도 태스크가 된다
```

## 1. Attention Is All You Need

Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin (Google Brain / Google Research / U. Toronto) · NeurIPS, 2017

> Attention을 발명한 논문이 아니라, attention만으로 충분하다는 것을 보인 논문.

2017년 시점의 seq2seq는 RNN 또는 CNN 위에 attention을 얹은 형태였다. 둘 다 한계가 뚜렷했다.

| 접근 | 한계 |
|---|---|
| RNN 기반 | $h_t$가 $h_{t-1}$에 의존 → **병렬화 불가** |
| CNN 기반 (ConvS2S, ByteNet) | 병렬화는 되지만 멀리 떨어진 토큰을 잇는 데 **깊은 층이 필요** |

recurrence와 convolution을 전부 제거하고 self-attention만 남긴다.

$$
\text{Attention}(Q,K,V) = \text{Softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

이 논문의 논증은 성능 표가 아니라 Table 1이다.

| 층 유형 | 층당 복잡도 | 순차 연산 | 최대 경로 길이 |
|---|---|---|---|
| **Self-Attention** | $O(n^2\cdot d)$ | $O(1)$ | $\mathbf{O(1)}$ |
| Recurrent | $O(n\cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k\cdot n\cdot d^2)$ | $O(1)$ | $O(\log_k n)$ |

최대 경로 길이는 $O(1)$이다. 임의의 두 토큰이 한 번의 연산으로 직접 연결된다. RNN의 시간축 반복 곱에서 생기던 장거리 기울기 전달 문제를 완화하는 지점이다. 다만 층 방향의 반복 합성은 남으므로 기울기 소실·폭주 자체가 구조적으로 제거되는 것은 아니다.

$\sqrt{d_k}$로 나누는 이유도 간단하다. 성분이 독립이고 분산 1이면 내적의 분산이 $d_k$가 되므로, 표준편차 $\sqrt{d_k}$로 나눠 정규화하지 않으면 softmax가 포화되어 기울기가 죽는다.

WMT'14 영어-독일어 BLEU 28.4, 영어-프랑스어 41.8로 SOTA. 그런데 더 중요한 건 학습 비용이다.

| 모델 | EN-DE BLEU | 학습 FLOPs |
|---|---|---|
| GNMT + RL | 24.6 | $2.3\times10^{19}$ |
| ConvS2S (앙상블) | 26.36 | $7.7\times10^{19}$ |
| **Transformer (base)** | 27.3 | $\mathbf{3.3\times10^{18}}$ |
| Transformer (big) | **28.4** | $2.3\times10^{19}$ |

영어-독일어 기준으로 base 모델은 GNMT+RL보다 약 7배, ConvS2S 앙상블보다 약 23배 적은 학습 FLOPs로 더 높은 BLEU를 기록했다. 성능 향상보다 이 효율 격차가 "더 키울 수 있다"는 신호가 되어 이후 LLM 시대를 열었다.

8년이 지난 지금도 프론티어 LLM의 기본 블록이 이 논문의 구조다. 정규화 위치(Post-LN → Pre-LN)와 위치 인코딩(사인파 → RoPE) 정도가 바뀌었을 뿐이고, 그 변경들은 [다음 글](/posts/paper-review-transformer-variants/)에서 다룬다.

## 2. Deep Contextualized Word Representations (ELMo)

Peters, Neumann, Iyyer, Gardner, Clark, Lee, Zettlemoyer (AI2 / U. Washington) · NAACL, 2018 (Best Paper)

> 단어 벡터가 문장마다 달라져야 한다는 것을 처음으로 널리 설득한 논문.

Word2Vec·GloVe는 한 단어에 하나의 고정 벡터를 준다. `bank`가 강둑이든 은행이든 같은 벡터다. 다의어·동음이의어를 구분할 방법이 원리적으로 없었다.

양방향 LSTM 언어모델(biLM)을 대규모 코퍼스에 사전학습하고, 그 내부 층들의 가중합을 단어 표현으로 쓴다.

$$
\text{ELMo}_k^{task} = \gamma^{task}\sum_{j=0}^{L} s_j^{task}\,h_{k,j}^{LM}
$$

$s_j$는 태스크마다 학습되는 층별 가중치다. 논문의 관찰이 흥미로운데, 하위 층은 구문 정보를, 상위 층은 의미 정보를 담는 경향이 있어서 태스크에 따라 유용한 층이 다르다. 그래서 최상위 층만 쓰지 않고 전 층을 섞는다.

ELMo는 LSTM 기반이다. 문맥 임베딩이라는 아이디어와 Transformer라는 아키텍처는 별개의 기여인데, 강의 자료 등에서 자주 뭉뚱그려진다. ELMo가 개념을 먼저 보였고, BERT가 여기에 Transformer와 더 나은 사전학습 목적함수를 결합했다.

기존 태스크별 모델에 ELMo 문맥 표현을 추가해 6개 NLP 태스크에서 성능이 올랐다. "사전학습된 표현을 가져다 쓴다"는 전이학습 관행이 NLP에 자리 잡는 계기가 됐다.

## 3. Improving Language Understanding by Generative Pre-Training (GPT-1)

Radford, Narasimhan, Salimans, Sutskever (OpenAI) · 2018

> 사전학습 + 파인튜닝을 모델 전체로 확장한 논문.

ELMo는 사전학습된 biLM에서 얻은 문맥 표현을 태스크별 모델에 추가했다. 기존 입력 임베딩과 결합할 수 있고, 모델의 중간·출력 쪽에도 주입할 수 있으므로 입력 임베딩만 전이한 것으로 한정하면 부정확하다. 태스크별 아키텍처와 레이블 있는 데이터는 여전히 필요했다.

학습은 언어모델 사전학습과 태스크별 파인튜닝으로 나뉜다.

```text
① 비지도 사전학습   Transformer decoder 12층으로 다음 토큰 예측 (BooksCorpus)
② 지도 파인튜닝     태스크별 입력을 하나의 시퀀스로 변환 후 전체 모델 미세조정
```

두 번째 단계의 입력 변환(task-specific input transformations)이 이 논문의 실용적 기여다. 문장 함의·유사도·객관식 같은 구조화된 입력을 구분자 토큰으로 이어붙여 하나의 시퀀스로 만든다. 아키텍처를 바꾸지 않고 입력 형식만 바꿔 다양한 태스크를 처리한다.

12개 태스크 중 9개에서 SOTA. 파라미터는 117M.

논문 제목이 자주 잘못 인용된다. "Improving Language Understanding with Unsupervised Learning"은 OpenAI 블로그 포스트 제목이고, 논문은 "by Generative Pre-Training"이다. 약어 GPT가 여기서 나온다.

다음 토큰 예측으로 사전학습한 decoder를 여러 태스크의 파인튜닝에 사용했다. 같은 자기회귀 생성 방식을 유지한 채 입력 문맥을 바꾸는 구성은 뒤의 GPT-2와 GPT-3의 zero-shot·few-shot 실험으로도 이어진다.

## 4. BERT: Pre-training of Deep Bidirectional Transformers

Devlin, Chang, Lee, Toutanova (Google) · NAACL, 2019 (Best Paper)

> 양방향 사전학습이 이해 태스크를 지배한다는 것을 보인 논문.

GPT-1은 단방향이다. 다음 토큰을 예측해야 하므로 오른쪽 문맥을 볼 수 없다. 그런데 문장 이해 태스크에서는 양쪽 문맥이 모두 필요하다. ELMo는 정방향·역방향 LSTM을 따로 학습해 이어 붙였을 뿐 진정한 양방향이 아니었다.

목적함수를 바꿔 양방향을 가능하게 한다.

① Masked Language Modeling (MLM)은 입력 토큰의 15%를 가리고 그것을 맞춘다. 가려진 위치의 토큰을 예측할 때 양쪽 문맥을 모두 사용한다.

![같은 영어 문장의 8개 토큰에 대해 GPT-2의 하삼각 인과 마스크와 BERT의 전부 1인 마스크를 나란히 채운 뒤, 질의 drifted의 실제 어텐션 가중치를 곡선 굵기와 숫자로 비교한다. GPT-2는 오른쪽 네 토큰의 가중치가 0이고 BERT는 왼쪽 boat와 오른쪽 lake에 각각 0.30을 둔다.](/assets/img/posts/paper-review-transformer/mask-compare.gif){: w="840" h="630" }
_보충 시각화. 문장 "a small boat drifted across the quiet lake"를 gpt2와 bert-base-uncased에 넣어 질의 토큰 drifted의 어텐션 가중치를 비교했다. GPT-2는 3층 7번 헤드, BERT는 3층 8번 헤드이며 층과 헤드 번호는 0부터 센다. GPT-1 대신 같은 인과 마스크를 쓰는 GPT-2를 사용했다. BERT는 [CLS]·[SEP]를 붙여 실행했고 그림에는 단어 8열만 표시했다. 두 특수 토큰의 몫 0.04와 0.15는 재정규화하지 않았다. GPT-2의 오른쪽 네 칸은 인과 마스크 때문에 softmax 뒤에도 0이다. 수치는 소수 둘째 자리로 반올림했다._

```text
선택된 15% 중
  80%  [MASK]로 치환
  10%  임의 토큰으로 치환
  10%  그대로 둠        ← 파인튜닝 시 [MASK]가 없는 불일치를 완화
```

② Next Sentence Prediction (NSP)은 두 문장이 실제로 이어지는지 판별한다. QA나 자연어 추론처럼 문장 간 관계를 요구하는 태스크를 겨냥한다.

GLUE 80.5%로 기존 대비 7.7%p 개선. SQuAD·SWAG 포함 11개 태스크 SOTA. BERT-base 110M, BERT-large 340M.

NSP는 이후 효과가 의심받았다. RoBERTa(2019)가 NSP를 제거하고 더 오래·더 많은 데이터로 학습하니 성능이 오히려 올랐다. 사전학습 목적함수 설계에서 "그럴듯한 보조 과제"가 반드시 도움이 되지는 않는다는 사례다.

2019~2021년 NLP 실무의 기본값이 됐다. 다만 BERT의 MLM은 표준적인 좌→우 자기회귀 생성을 위한 학습 방식이 아니다. 이를 BERT 계열에서 생성 자체가 불가능하다는 뜻으로 해석해서는 안 된다.

## 5. Language Models are Unsupervised Multitask Learners (GPT-2)

Radford, Wu, Child, Luan, Amodei, Sutskever (OpenAI) · 2019

> 파인튜닝 없이, 프롬프트만으로 태스크가 된다는 것을 처음 보인 논문.

GPT-1과 BERT 모두 태스크마다 파인튜닝이 필요했다. 그런데 언어모델이 충분히 좋다면, 태스크 자체를 자연어로 기술해 조건부 생성으로 풀 수 있지 않을까?

태스크를 $P(\text{output}\mid\text{input})$이 아니라 $P(\text{output}\mid\text{input}, \text{task})$로 본다. 그런데 자연어에서는 태스크 기술도 그냥 텍스트다.

```text
번역:  영어·프랑스어 예시 문장 쌍을 문맥에 넣고, 마지막 영어 문장 뒤의 프랑스어 번역을 이어 생성한다
요약:  본문 뒤에 "TL;DR:" 을 붙인다
```

즉 웹 텍스트를 충분히 학습하면 이런 형태의 예시가 코퍼스 안에 이미 들어 있고, 모델은 태스크를 암묵적으로 배운다는 것이다.

데이터로는 Reddit에서 카르마 3 이상을 받은 외부 링크를 크롤링한 WebText(약 40GB, 800만 문서)를 새로 만들었다. 품질 필터링을 사람의 추천 신호로 대체한 발상이다.

1.5B 파라미터. 8개 언어모델 벤치마크 중 7개에서 zero-shot으로 SOTA.

"규모를 키우면 파인튜닝 없이도 된다"는 가설이 처음 데이터로 뒷받침됐다. 다만 zero-shot 성능은 파인튜닝된 전용 모델에 한참 못 미쳤고, 그 격차를 메우는 것이 다음 논문이다.

## 6. Language Models are Few-Shot Learners (GPT-3)

Brown, Mann, Ryder 외 (OpenAI) · NeurIPS, 2020 (Best Paper)

> 가중치를 전혀 갱신하지 않고 프롬프트 안의 예시만으로 태스크를 수행한다.

GPT-2의 zero-shot은 가능성은 보였지만 실용 수준이 아니었다. 규모를 100배 키우면 어떻게 되는가가 이 논문의 질문이다.

In-context learning. 프롬프트에 예시 몇 개를 넣으면 모델이 그 패턴을 파악해 새 입력을 처리한다.

```text
zero-shot   태스크 설명만
one-shot    태스크 설명 + 예시 1개
few-shot    태스크 설명 + 예시 10~100개
            → 어느 쪽도 가중치를 갱신하지 않는다
```

이것이 왜 놀라운지는 학습과의 차이에 있다. 경사하강 없이 순전파만으로 새 태스크에 적응한다. 논문 Figure 1.2는 모델이 클수록 문맥 내 예시를 더 효율적으로 활용한다는 것을 보여준다.

규모와 데이터

| 항목 | 값 |
|---|---|
| 파라미터 | 175B (GPT-2의 약 117배) |
| 코퍼스 | 약 499B 토큰 |
| **실제 학습** | **300B 토큰** |

코퍼스 크기와 학습 토큰이 다르다는 점이 중요하다. Common Crawl은 0.44 epoch만 돌고 Wikipedia는 3.4 epoch을 돈다. 데이터셋 크기에 비례해 샘플링하지 않고 품질에 따라 가중치를 다르게 준 것이 GPT-3 데이터 전략의 핵심이다. 논문이 "which we intentionally do not make proportional to the size of the dataset"이라고 명시한다.

저자들은 긴 텍스트의 일관성 부족, 물리 상식 문제에서의 약점, 사전학습 목적함수 자체의 비효율(모든 토큰을 동등하게 취급), 편향, 오염 가능성을 한계로 들었다. 마지막 항목은 훗날 벤치마크 신뢰성 논의로 확대된다.

이 논문 이후 경쟁의 축이 아키텍처 설계에서 규모와 데이터로 이동했다. 그리고 "프롬프트가 프로그램"이라는 관점이 실증된 지점이기도 하다.

## 정리

6편을 관통하는 흐름은 "태스크별 설계를 얼마나 줄일 수 있는가" 다.

| | 태스크마다 필요한 것 |
|---|---|
| 2017 이전 | 아키텍처 + 학습 데이터 + 학습 |
| ELMo (2018) | 태스크별 아키텍처 + 학습 데이터 + 학습 (사전학습 문맥 표현을 입력·내부 표현에 결합) |
| GPT-1 / BERT | **파인튜닝**만 |
| GPT-2 | **프롬프트**만 |
| GPT-3 | 프롬프트 + **예시 몇 개** |

각 단계에서 사람이 하는 일이 줄고 모델이 하는 일이 늘었다. 그만큼 연산량과 데이터가 늘었다. 이 관계를 정량화한 Scaling Law는 [네 번째 글](/posts/paper-review-alignment-scaling/)에서 다룬다.

BERT의 NSP와 RoBERTa 비교에서는 보조 과제의 효과를 전체 학습 설정과 구분해야 한다. RoBERTa는 NSP를 제거하면서 데이터와 학습량도 바꿨다. 따라서 두 모델의 최종 점수 차이를 NSP 제거만의 효과로 읽을 수 없다. 생성모델의 보조 손실을 비교할 때에도 데이터·학습량·평가 조건을 맞춘 실험이 필요한 이유다.

---

이전 글: [NLP 표현학습의 계보 12편](/posts/paper-review-nlp-foundations/)

관련 글: [SKALA LLM 1일차 — 표현학습의 계보와 Transformer 정독](/posts/skala-transformer-day1/)

다음 글: [Transformer 아키텍처 개선 9편](/posts/paper-review-transformer-variants/)
