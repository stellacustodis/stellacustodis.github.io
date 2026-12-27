---
title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
seo_title: "RAG 논문 리뷰: 검색 증강 생성의 원리와 실험"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/retrieval-augmented-generation-for-knowledge-int/
categories:
  - AI
  - Paper Review
tags: [paper-review, rag, retrieval, seq2seq, question-answering]
description: "사전학습된 BART에 위키피디아 밀집 벡터 색인을 붙이고 검색 문서를 잠재 변수로 주변화하는 RAG를 정리한다. RAG-Sequence와 RAG-Token의 수식·디코딩 차이, 검색기 ablation, 색인 교체 실험을 다룬다."
related: [dense-passage-retrieval-for-open-domain-question, bert-pre-training-of-deep-bidirectional-transfor, self-rag, rag-survey]
paper:
  authors: "Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, Douwe Kiela"
  venue: "NeurIPS 2020"
  presentation: "Poster"
  institutions: ["Facebook AI Research", "University College London", "New York University"]
  notable_authors: ["Naman Goyal", "Mike Lewis", "Sebastian Riedel", "Wen-tau Yih"]
  code: "https://github.com/huggingface/transformers/blob/master/examples/rag/"
---

사전학습 언어모델은 사실 지식을 파라미터에 담지만, 그 지식을 고치거나 출처를 확인하기는 어렵다. 이 논문은 사전학습된 seq2seq 모델(BART)에 위키피디아 밀집 벡터 색인을 검색기로 붙이고, 검색된 문서를 잠재 변수로 취급해 질의 인코더와 생성기를 함께 미세조정하는 검색 증강 생성(retrieval-augmented generation, RAG)을 제안한다. 같은 구조를 오픈 도메인 질의응답, 서술형 답변, Jeopardy 질문 생성, 사실 검증에 적용하고, 색인 교체만으로 모델의 지식을 바꿀 수 있는지도 실험한다.

## 파라미터에 든 지식을 고치기 어렵다는 출발점

논문은 파라미터에만 지식을 저장하는 모델의 약점으로 세 가지를 든다. 기억을 확장하거나 수정하기 어렵고, 예측의 근거를 보여 주기 어려우며, 사실과 다른 내용을 만드는 환각(hallucination)이 생길 수 있다. 외부 문서를 검색하는 비파라미터 메모리(non-parametric memory)를 결합하면 지식을 직접 수정할 수 있고, 어떤 문서를 참조했는지도 들여다볼 수 있다.

이 방향의 선행 연구인 REALM과 ORQA는 마스크 언어모델에 미분 가능한 검색기를 결합했지만, 문서에서 답 구간을 뽑는 추출형 오픈 도메인 질의응답만 다뤘다. 메모리 네트워크 계열은 외부 메모리를 쓰되 특정 과제에 맞춰 처음부터 학습한다. RAG는 검색기와 생성기를 모두 사전학습된 상태로 가져온다. 지식에 접근하는 능력이 추가 학습 전부터 갖춰져 있으므로, 남는 일은 과제별 입출력 쌍으로 미세조정하는 것이다.

## 문서 인코더를 고정한 DPR 검색기와 BART-large 생성기

입력 시퀀스를 $x$, 검색된 문서를 $z$, 타깃 시퀀스를 $y$, 그 $i$번째 토큰을 $y_i$라 하자. 모델은 두 확률분포로 구성된다.

- **검색기** $p_\eta(z \mid x)$: 질의 $x$가 주어졌을 때 문서에 대한 분포를 상위 $K$개로 잘라 반환한다.
- **생성기** $p_\theta(y_i \mid x, z, y_{1:i-1})$: 입력, 문서 하나, 앞서 생성한 토큰을 조건으로 다음 토큰의 분포를 낸다.

검색기는 [DPR(Dense Passage Retriever)](/posts/dense-passage-retrieval-for-open-domain-question/)의 이중 인코더(bi-encoder) 구조를 따른다.

$$
p_\eta(z \mid x) \propto \exp\left(\mathbf{d}(z)^\top \mathbf{q}(x)\right), \qquad \mathbf{d}(z) = \text{BERT}_d(z), \quad \mathbf{q}(x) = \text{BERT}_q(x)
$$

$\mathbf{d}(z)$와 $\mathbf{q}(x)$는 각각 별도의 BERT-base 인코더가 만든 문서 표현과 질의 표현이다. 점수가 두 벡터의 내적이므로 문서 쪽 벡터는 질의와 무관하게 미리 계산할 수 있다. 상위 $K$개 문서를 찾는 일은 최대 내적 탐색(Maximum Inner Product Search, MIPS)이 되고, 근사 탐색을 쓰면 문서 수에 대해 준선형 시간에 풀린다.

생성기는 400M 파라미터의 BART-large이며, $x$와 $z$를 이어 붙여(concatenate) 입력으로 넣는다. 논문은 어떤 인코더-디코더든 이 자리에 쓸 수 있다고 설명한다. BART의 파라미터 $\theta$가 파라미터 메모리이고, 문서 색인이 비파라미터 메모리다.

![질의 인코더와 문서 색인으로 구성된 검색기, seq2seq 생성기, 문서에 대한 주변화로 이어지는 RAG 전체 구조](/assets/img/posts/retrieval-augmented-generation-for-knowledge-int/figure1.png){: w="800" }
_그림 1. 질의 벡터로 상위 K개 문서를 찾고, 생성기가 문서별로 낸 예측을 주변화해 합친다(논문 Figure 1). 역전파는 질의 인코더와 생성기로 흐른다._

기본 실험의 비파라미터 메모리는 2018년 12월 위키피디아 덤프다. 위키피디아 글을 겹치지 않는 100단어 조각으로 나눠 총 2,100만(21M) 개를 만들고, 조각마다 임베딩을 계산해 HNSW(Hierarchical Navigable Small World) 근사를 적용한 단일 FAISS 색인에 넣는다. 아래에서 “문서”는 이 100단어 조각을 가리킨다.

## 합을 곱 밖에 두는 RAG-Sequence, 곱 안에 두는 RAG-Token

검색기와 생성기를 종단 간으로 학습하기 위해 논문은 검색된 문서 $z$를 잠재 변수로 두고 합으로 소거한다. 이렇게 하면 어떤 문서가 정답 생성에 필요한지를 학습 신호로 줄 필요가 없다. 합은 전체 문서가 아니라 상위 $K$개에 대해서만 구하는 근사다. 정확한 합에는 2,100만 개 문서마다 생성기 확률이 필요하므로, 나머지 문서가 기여하는 확률 질량을 버리는 대신 계산량을 크게 줄이는 근사로 볼 수 있다. 두 모델의 차이는 이 합을 어디에 두느냐에 있다.

RAG-Sequence는 문서 하나가 시퀀스 전체를 책임진다고 가정한다.

$$
p_{\text{RAG-Sequence}}(y \mid x) \approx \sum_{z \in \text{top-}k(p(\cdot \mid x))} p_\eta(z \mid x) \prod_i^N p_\theta(y_i \mid x, z, y_{1:i-1})
$$

$N$은 타깃 토큰 수다. 문서마다 시퀀스 전체의 확률을 구한 뒤 검색 확률로 가중해 더한다.

RAG-Token은 토큰마다 다른 문서를 쓸 수 있다.

$$
p_{\text{RAG-Token}}(y \mid x) \approx \prod_i^N \sum_{z \in \text{top-}k(p(\cdot \mid x))} p_\eta(z \mid x)\, p_\theta(y_i \mid x, z_i, y_{1:i-1})
$$

$z_i$는 $i$번째 토큰에 쓰는 문서이며, 합의 변수 $z$가 그 자리에 들어간다. 두 모델이 무엇을 섞는지 비교하기 위해 이 정의의 곱을 직접 전개하면, 토큰별 문서 배정 $(z_1, \dots, z_N)$ 전체에 대한 합이 된다.

$$
\prod_i^N \sum_{z_i} p_\eta(z_i \mid x)\, p_\theta(y_i \mid x, z_i, y_{1:i-1}) = \sum_{z_1, \dots, z_N} \prod_i^N p_\eta(z_i \mid x)\, p_\theta(y_i \mid x, z_i, y_{1:i-1})
$$

RAG-Sequence가 $K$개의 가설(어느 문서인가)을 섞는다면, RAG-Token은 $K^N$개의 배정을 섞는다. 합이 토큰별로 분리되기 때문에 실제 계산에서 배정을 열거할 필요는 없다. 그 대신 검색 확률 $p_\eta(z_i \mid x)$가 매 토큰에서 다시 곱해지고, 이 값은 $x$에만 의존한다. 앞 토큰이 어떤 문서에서 나왔는지는 다음 토큰의 문서 가중치에 반영되지 않는다.

$N=1$이면 곱이 사라져 두 식이 같아진다. 분류 과제를 길이 1의 타깃 시퀀스로 다루면 두 모델이 동등하다는 논문의 설명이 여기서 나온다.

두 식을 로그 영역으로 옮기면 차이는 토큰 합산과 문서 주변화의 순서로 나타난다. 다음은 위 정의를 NumPy로 옮긴 예시다.

```python
import numpy as np

def logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)

# 한 쌍 (x, y) 기준. K: 검색 문서 수, N: 타깃 토큰 수
# log_prior: [K]     log p_eta(z|x)
# log_lik:   [K, N]  log p_theta(y_i | x, z, y_{1:i-1})

def rag_sequence_logp(log_prior, log_lik):
    per_doc = log_prior + log_lik.sum(axis=1)        # [K] 토큰을 먼저 합산
    return logsumexp(per_doc, axis=0)                # 문서를 나중에 주변화

def rag_token_logp(log_prior, log_lik):
    joint = log_prior[:, None] + log_lik             # [K, N] 토큰마다 검색 확률 적용
    return logsumexp(joint, axis=0).sum()            # 문서를 먼저 주변화
```

순서가 바뀌면 `log_prior`를 더하는 횟수도 달라진다. RAG-Sequence에서는 문서당 한 번, RAG-Token에서는 토큰마다 한 번 들어간다. 검색 확률의 식이 비례 관계로 적혀 있으므로, 상위 $K$개로 자른 뒤 어느 범위에서 정규화할지도 구현에서 명시해야 한다.

## 정답 문서 표시 없이 질의 인코더가 학습되는 경로

학습은 입출력 쌍 $(x_j, y_j)$에 대한 음의 주변 로그우도의 합 $\sum_j -\log p(y_j \mid x_j)$를 Adam으로 최소화한다. 어떤 문서를 검색해야 하는지에 대한 지도 신호는 주지 않는다.

그래도 검색기가 학습되는 이유는 RAG-Sequence의 손실을 미분하면 드러난다. 상위 $K$개 집합 $T$가 고정된 구간이라고 가정하고 앞의 정의에서 유도하면, 한 쌍 $(x, y)$의 그래디언트는 다음과 같다.

$$
\nabla\left(-\log p(y \mid x)\right) = -\sum_{z \in T} r(z)\, \nabla\left[\log p_\eta(z \mid x) + \log p_\theta(y \mid x, z)\right]
$$

$$
r(z) = \frac{p_\eta(z \mid x)\, p_\theta(y \mid x, z)}{\sum_{z' \in T} p_\eta(z' \mid x)\, p_\theta(y \mid x, z')}
$$

$r(z)$는 정답 $y$를 본 뒤의 문서 사후확률이다. 검색 확률이 같다면 정답에 높은 확률을 준 문서일수록 $r(z)$가 크고, 그 문서의 로그 검색 확률을 올리는 항의 가중치도 커진다. 생성기 쪽 항에도 같은 가중치가 붙어, 도움이 된 문서를 조건으로 한 생성이 더 많이 강화된다.

이 식은 제약도 보여 준다. $T$ 밖의 문서는 합에 들어오지 않으므로, 처음부터 쓸 만한 문서가 상위 $K$개 안에 어느 정도 들어와야 학습 신호가 의미를 갖는다고 해석할 수 있다. RAG는 검색기를 DPR의 사전학습 가중치로 초기화하는데, 이 DPR은 Natural Questions와 TriviaQA의 정답을 포함한 문서를 찾도록 학습된 모델이다. RAG의 미세조정에는 검색 지도가 없지만 초기화에는 들어 있으며, 논문도 이 점을 결과 절에서 밝힌다.

문서 인코더 $\text{BERT}_d$는 학습하지 않는다. 문서 인코더가 바뀌면 색인을 주기적으로 다시 만들어야 해서 비용이 크다. REALM은 사전학습 중에 이 갱신을 수행하지만, 저자들은 좋은 성능에 이 단계가 필요하지 않았다고 보고한다. 미세조정 대상은 질의 인코더 $\text{BERT}_q$와 BART이고, 문서 벡터는 상수다. 색인이 고정되어 있어도 질의 벡터가 움직이므로 같은 $x$에 대한 검색 결과는 학습 중에 달라질 수 있다. 따라서 검색 결과를 한 번 저장해 두고 재사용하면 이 방법과 다른 학습이 된다.

학습 시 검색 문서 수는 $k \in \{5, 10\}$에서 고르고, 테스트 시의 $k$는 개발 세트로 정한다. 저자들은 학습 시 5개와 10개 사이에서 유의미한 성능 차이를 관찰하지 못했다.

## 문서별 빔을 합치는 Thorough Decoding과 Fast Decoding

RAG-Token은 토큰마다 문서를 주변화한 분포가 곧 다음 토큰의 전이확률이다.

$$
p'_\theta(y_i \mid x, y_{1:i-1}) = \sum_{z \in \text{top-}k(p(\cdot \mid x))} p_\eta(z_i \mid x)\, p_\theta(y_i \mid x, z_i, y_{1:i-1})
$$

왼쪽 항에는 문서가 남아 있지 않으므로 일반적인 자기회귀 seq2seq 생성기처럼 다룰 수 있다. 이 분포를 표준 빔 디코더에 넣으면 되고, 디코딩 절차를 바꿀 필요가 없다.

RAG-Sequence는 합이 곱 바깥에 있어 우도가 토큰별 항으로 분해되지 않는다. 빔 탐색 한 번으로는 풀 수 없으므로 문서마다 빔 탐색을 따로 돌린 뒤 가설을 합친다. 어떤 가설은 일부 문서의 빔에만 나타나며, 이 빈자리를 처리하는 방식에 따라 두 절차가 갈린다.

```text
입력: x, 상위 K개 문서 집합 T, 검색 확률 p_eta(z|x)

1. 각 z in T에서 빔 탐색 실행 → 가설 집합 Y_z와 p_theta(y|x,z)
2. Y = 모든 Y_z의 합집합
3. 각 y in Y에 대해 score(y) = 0에서 시작해, 각 z in T마다
     y가 Y_z에 있으면   g = 빔 탐색에서 얻은 p_theta(y|x,z)
     y가 Y_z에 없으면   Thorough: g = 추가 순전파로 계산
                        Fast:     g = 0
     score(y) += p_eta(z|x) * g
4. score(y)가 가장 큰 y를 반환
```

Thorough Decoding의 추가 순전파 횟수는 $\sum_{z \in T} \lvert Y \setminus Y_z \rvert$이다. 출력이 길어지면 문서마다 다른 가설이 나와 $\lvert Y \rvert$가 커지고 비용도 늘어난다. Fast Decoding은 빔에 나타나지 않은 $p_\theta(y \mid x, z_i)$를 0으로 근사해 추가 순전파를 없앤다. 버려지는 항이 모두 0 이상이므로 Fast의 점수는 Thorough의 점수보다 클 수 없고, 소수의 빔에만 나타난 가설일수록 과소평가될 여지가 있다.

## 추출기와 재순위화기 없이 답한 네 가지 오픈 도메인 QA

질의응답 실험은 질문과 답을 입출력 텍스트 쌍으로 두고 정확 일치(Exact Match, EM)로 평가한다. Natural Questions(NQ), TriviaQA(TQA), WebQuestions(WQ), CuratedTrec(CT)을 사용하며, 규모가 작은 WQ와 CT는 NQ로 학습한 RAG 모델에서 초기화한다. TQA는 표준 테스트 세트와 T5 비교용 TQA-Wiki 세트에서 각각 평가한다.

| 구분 | 모델 | NQ | TQA (표준) | TQA-Wiki | WQ | CT |
|---|---|---:|---:|---:|---:|---:|
| Closed Book | T5-11B | 34.5 | - | 50.1 | 37.4 | - |
| Closed Book | T5-11B+SSM | 36.6 | - | 60.5 | 44.7 | - |
| Open Book | REALM | 40.4 | - | - | 40.7 | 46.8 |
| Open Book | DPR | 41.5 | 57.9 | - | 41.1 | 50.6 |
| RAG | RAG-Token | 44.1 | 55.2 | 66.1 | 45.5 | 50.0 |
| RAG | RAG-Sequence | 44.5 | 56.8 | 68.0 | 45.2 | 52.2 |

NQ에서 RAG-Sequence는 44.5로, 검색 없이 파라미터만 쓰는 T5-11B+SSM의 36.6과 추출형 DPR의 41.5를 모두 넘는다. DPR 시스템은 BERT 기반 교차 인코더로 문서를 재순위화하고 추출형 리더로 답을 뽑는데, RAG는 두 구성요소 없이 이 결과를 냈다. 모든 칸에서 앞서지는 않는다. TQA 표준 세트에서는 DPR이 57.9로 RAG-Sequence의 56.8보다 높고, CT에서는 RAG-Token이 50.0으로 DPR의 50.6보다 낮다. 논문도 TQA의 최고 성능 주장은 T5 비교용 세트로 한정한다.

논문은 추출이 가능한 과제에서도 생성이 유리한 이유로, 답을 그대로 담지 않고 단서만 있는 문서도 정답 생성에 기여할 수 있다는 점을 든다. NQ에서 검색된 문서 어디에도 정답이 없는 경우에도 RAG는 11.8%의 정확도를 보였다. 추출형 모델이라면 이 경우의 점수는 0%다.

검색 문서 수의 영향은 두 모델에서 다르게 나타난다. 논문은 테스트 시 문서를 늘리면 RAG-Sequence의 질의응답 성능이 단조롭게 오르고, RAG-Token은 10개에서 정점을 찍는다고 보고한다(논문 Figure 3). NQ 곡선에서 RAG-Sequence의 이득은 30개 부근부터 거의 평평하고, RAG-Token은 정점 뒤로 완만하게 내려간다. MS-MARCO에서는 문서를 늘릴수록 RAG-Token의 Rouge-L이 오르고 Bleu-1이 떨어지며, RAG-Sequence에서는 이 경향이 약하다. 문서 수는 실행 시간에도 영향을 주므로 모델 종류와 목표 지표별로 따로 조정해야 하는 값이다.

## MS-MARCO·Jeopardy 생성 결과와 토큰마다 달라지는 문서 사후확률

생성 과제는 두 가지다. MS-MARCO NLG v2.1은 원래 질문마다 검색 엔진이 찾은 정답 근거 문단(gold passage)을 제공하지만, 논문은 이를 쓰지 않고 질문과 답만으로 학습해 오픈 도메인 과제로 바꾼다. Jeopardy 질문 생성은 정답 개체를 입력으로 받아 그 개체를 가리키는 사실 진술을 만드는 과제이며, 개체 일치에 가중치를 더 주는 Q-BLEU-1을 함께 측정한다.

| 모델 | Jeopardy B-1 | Jeopardy QB-1 | MS-MARCO R-L | MS-MARCO B-1 | FEVER 3-way | FEVER 2-way |
|---|---:|---:|---:|---:|---:|---:|
| SotA | - | - | 49.8\* | 49.9\* | 76.8 | 92.2\* |
| BART | 15.1 | 19.7 | 38.2 | 41.6 | 64.0 | 81.1 |
| RAG-Token | 17.3 | 22.2 | 40.1 | 41.5 | 72.5 | 89.5 |
| RAG-Sequence | 14.7 | 21.4 | 40.8 | 44.2 | 72.5 | 89.5 |

별표는 정답 근거 문단이나 증거를 사용한 결과다. FEVER 두 열은 레이블 정확도이며, 타깃 길이가 1이라 두 RAG 모델의 값이 같다.

MS-MARCO에서는 RAG-Sequence가 BART보다 높다. Bleu-1은 41.6에서 44.2로, Rouge-L은 38.2에서 40.8로 각각 2.6점 오른다. 반면 RAG-Token의 Bleu-1은 41.5로 BART의 41.6과 거의 같다. 근거 문단을 사용한 최고 성능 모델과는 차이가 남아 있다. “What is the weather in Volcano, CA?”처럼 근거 문단 없이는 참조 답과 맞출 수 없는 질문이 있고, 위키피디아만으로 답할 수 없는 질문도 있다.

Jeopardy에서는 순서가 바뀌어 RAG-Token이 두 지표 모두에서 가장 높다. RAG-Sequence는 Q-BLEU-1에서 BART를 넘지만 Bleu-1은 14.7로 BART의 15.1보다 낮다. 논문은 Jeopardy 질문에 서로 다른 정보 두 가지가 들어가는 경우가 많아, 여러 문서의 내용을 섞을 수 있는 RAG-Token이 유리할 수 있다고 추정한다.

그 예로 제시되는 것이 입력 “Hemingway”에 대한 토큰별 문서 사후확률이다. RAG-Token 식에 베이즈 규칙을 적용하면, $i$번째 토큰에서 문서 $z_i$의 사후확률은 $p_\eta(z_i \mid x)\, p_\theta(y_i \mid x, z_i, y_{1:i-1})$를 상위 $K$개에 대해 정규화한 값이다. 검색 확률은 토큰마다 같으므로, 그림에 보이는 토큰별 변화는 생성기가 각 문서를 조건으로 낸 확률의 차이에서 온다.

![입력 Hemingway에 대해 생성된 각 토큰의 문서 5개별 사후확률 히트맵](/assets/img/posts/retrieval-augmented-generation-for-knowledge-int/figure2.png){: w="800" }
_그림 2. RAG-Token의 토큰별 문서 사후확률(논문 Figure 2). 가로축은 생성된 토큰이다. “Sun”에서는 문서 2, “A Farewell to Arms”의 “A”에서는 문서 1의 사후확률이 두드러진다._

논문은 각 책 제목의 첫 토큰이 나온 뒤 사후확률이 평평해진다는 점에 주목한다. 저자들은 이를 생성기가 특정 문서에 의존하지 않고도 제목을 완성할 수 있다는 신호로 읽고, 검색 없는 BART에 문장의 앞부분을 넣어 확인한다. `"The Sun`까지 넣으면 BART는 `"The Sun Also Rises"`를 완성했고, 이어지는 문장을 두 번째 제목의 `"A`까지 넣으면 `"A Farewell to Arms"`로 완성했다. 이 예에서 검색 문서는 어떤 지식을 꺼낼지 유도하고, 세부 문자열은 파라미터 메모리가 채운다. 한 입력에 대한 사례 분석이므로 생성 전반의 동작으로 넓혀 읽기는 어렵다.

사람 평가는 BART와 RAG-Token이 생성한 452쌍을 비교했다.

| 평가 | 사실성(Factuality) | 구체성(Specificity) |
|---|---:|---:|
| BART가 나음 | 7.1% | 16.8% |
| RAG가 나음 | 42.7% | 37.4% |
| 둘 다 좋음 | 11.7% | 11.8% |
| 둘 다 나쁨 | 17.7% | 6.9% |
| 다수 의견 없음 | 20.8% | 20.1% |

두 기준 모두에서 RAG가 낫다는 응답이 BART가 낫다는 응답보다 많다. 논문 본문은 둘 다 사실적인 경우를 17%로 적었지만 표에서는 “둘 다 좋음”이 11.7%, “둘 다 나쁨”이 17.7%여서 서로 맞지 않는다. 이 항목을 인용할 때는 구분이 필요하다.

생성 다양성은 전체 트라이그램 중 서로 다른 트라이그램의 비율로 잰다. MS-MARCO에서 BART 70.7%, RAG-Token 77.8%, RAG-Sequence 83.5%이고, Jeopardy에서는 각각 32.4%, 46.8%, 53.8%다. 다양성을 높이는 디코딩을 따로 쓰지 않고 얻은 차이지만, Jeopardy의 참조 문장이 90.0%이므로 간격은 여전히 크다.

## FEVER에서는 BM25가 학습된 검색기를 앞섰다

FEVER는 주장이 위키피디아로 뒷받침되는지, 반박되는지, 정보가 부족한지를 분류한다. RAG는 각 클래스를 출력 토큰 하나에 대응시키고, 증거 문서에 대한 지도 없이 주장과 레이블 쌍으로만 학습한다. 3-way 정확도는 72.5로 최고 성능 76.8보다 4.3%p 낮다. 비교 대상은 중간 검색 지도를 사용하는 파이프라인 시스템이다. 2-way는 정답 증거 문장을 받는 모델의 92.2에 대해 89.5다. 검색된 1순위 문서가 정답 증거와 같은 위키피디아 글에서 온 경우는 71%였고, 상위 10개 안에 정답 글이 있는 경우는 90%였다.

검색기의 기여는 개발 세트에서 세 조건으로 비교한다. BM25는 단어 중첩 기반 검색기로 교체하고 그 점수를 $p(z \mid x)$ 계산의 로짓으로 쓴 조건이다. Frozen은 DPR 검색기를 학습 중 고정한 조건이며, 접미사가 없는 행은 질의 인코더까지 학습한 기본 RAG다. 평가 세트가 다르므로 앞의 테스트 결과와 수치를 직접 비교할 수는 없다.

| 모델 | NQ | TQA | WQ | CT | Jeopardy B-1 | Jeopardy QB-1 | MS-MARCO R-L | MS-MARCO B-1 | FEVER 3-way | FEVER 2-way |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RAG-Token-BM25 | 29.7 | 41.5 | 32.1 | 33.1 | 17.5 | 22.3 | 55.5 | 48.4 | 75.1 | 91.6 |
| RAG-Sequence-BM25 | 31.8 | 44.1 | 36.6 | 33.8 | 11.1 | 19.5 | 56.5 | 46.9 | 75.1 | 91.6 |
| RAG-Token-Frozen | 37.8 | 50.1 | 37.1 | 51.1 | 16.7 | 21.7 | 55.9 | 49.4 | 72.9 | 89.4 |
| RAG-Sequence-Frozen | 41.2 | 52.1 | 41.8 | 52.6 | 11.8 | 19.6 | 56.7 | 47.3 | 72.9 | 89.4 |
| RAG-Token | 43.5 | 54.8 | 46.5 | 51.9 | 17.9 | 22.6 | 56.2 | 49.4 | 74.5 | 90.6 |
| RAG-Sequence | 44.0 | 55.8 | 44.9 | 53.4 | 15.3 | 21.5 | 57.2 | 47.5 | 74.5 | 90.6 |

질의응답에서는 밀집 검색기의 효과가 크다. NQ의 RAG-Sequence는 BM25에서 31.8, 고정 DPR에서 41.2, 질의 인코더까지 학습했을 때 44.0이다. BM25를 고정 DPR로 바꿀 때의 변화가 질의 인코더 학습이 더한 변화보다 큰데, 고정 조건의 DPR도 이미 NQ와 TQA로 학습된 검색기라는 점을 함께 봐야 한다.

검색기 학습의 효과는 과제에 따라 다르다. 논문은 학습된 검색이 모든 과제에서 결과를 개선한다고 요약하지만, MS-MARCO Bleu-1에서 RAG-Token은 고정 조건과 학습 조건이 모두 49.4다. Jeopardy Q-BLEU-1에서는 고정 DPR을 쓴 RAG-Token이 21.7로 BM25의 22.3보다 낮고, 질의 인코더를 학습한 뒤에야 22.6으로 BM25를 넘는다.

FEVER에서는 BM25가 3-way 75.1, 2-way 91.6으로 가장 높고, 학습된 검색기는 74.5와 90.6이다. 저자들은 FEVER의 주장이 개체 중심이어서 단어 중첩 검색에 잘 맞기 때문일 수 있다고 추정한다. 질의에 고유명사가 많은 과제라면 밀집 검색기를 기본값으로 정하기 전에 BM25를 비교 대상에 넣을 이유가 된다.

## 2016년 색인과 2018년 색인을 바꿔 끼운 실험

비파라미터 메모리를 교체해 지식을 갱신할 수 있는지는 2016년 12월 덤프와 2018년 12월 덤프로 만든 두 색인으로 확인한다. 두 시점 사이에 바뀐 세계 지도자 82명을 모아 “Who is {position}?” 형식으로 NQ RAG 모델에 묻는다. 모델 파라미터는 그대로 두고 색인만 바꾼다.

| 색인 | 2016년 지도자 기준 정확도 | 2018년 지도자 기준 정확도 |
|---|---:|---:|
| 2016년 | 70% | 4% |
| 2018년 | 12% | 68% |

색인과 정답의 시점이 맞으면 70%와 68%, 어긋나면 12%와 4%다. 이 질문들에서 답을 좌우한 것은 색인의 내용이었고, 재학습 없이 답이 바뀌었다. T5나 BART처럼 파라미터만 쓰는 모델은 같은 변화를 반영하려면 추가 학습이 필요하다.

검증 범위는 좁다. 질문 형식이 하나이고 대상은 직위와 인물의 대응 관계다. 앞의 헤밍웨이 예처럼 생성기가 파라미터에 저장된 문자열을 스스로 완성하는 경우도 있으므로, 파라미터 지식과 새 색인이 충돌할 때 항상 색인이 이기는지는 이 실험으로 확인되지 않는다.

## 위키피디아 색인과 DPR 초기화가 정하는 적용 범위

모든 실험은 위키피디아만 지식 원천으로 쓴다. 저자들은 위키피디아를 포함한 어떤 외부 지식도 완전히 사실적이거나 편향이 없을 수는 없을 것이라고 적는다. 근거 문서에 기대어 생성한다는 성질은 문서가 틀렸을 때 틀린 내용도 근거로 삼을 수 있다는 뜻이 된다. 언어모델로서 허위 콘텐츠나 스팸 생성에 악용될 위험도, GPT-2보다는 덜할 수 있다는 단서와 함께 언급된다. 의료 색인을 붙이는 활용은 가능성으로 제시될 뿐 실험 대상은 아니었다.

다른 도메인으로 옮길 때는 검색기 초기화를 먼저 확인해야 한다. 문서 인코더를 고정해도 성능이 충분했다는 관찰은 Natural Questions와 TriviaQA로 학습된 DPR에서 출발해 위키피디아 색인 위에서 얻은 결과다. 도메인이 달라져 고정된 문서 벡터가 관련 문서를 구분하지 못한다면, 질의 인코더만 움직여 보완할 수 있는지는 이 논문의 실험 범위 밖이다. 저자들은 두 구성요소를 처음부터 함께 사전학습하는 방법, 그리고 파라미터 메모리와 비파라미터 메모리의 상호작용과 효과적인 결합 방식을 후속 연구 방향으로 남긴다.

두 모델 가운데 하나를 고르는 기준도 실험에서 일부 드러난다. RAG-Sequence는 테스트 세트의 NQ, TQA, CT와 MS-MARCO에서 RAG-Token보다 높고 생성도 더 다양하지만, 문서별 빔 탐색과 가설 합산이 필요하다. RAG-Token은 표준 빔 디코더를 그대로 쓰고 Jeopardy 질문 생성에서 앞서지만, NQ에서는 검색 문서를 10개보다 늘려도 이득이 이어지지 않았다. 출력 하나에 여러 문서의 정보를 섞어야 하는지, 디코딩 비용을 얼마나 허용할 수 있는지가 선택을 가른다.
