---
title: "Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions"
seo_title: "IRCoT 논문 리뷰: 검색과 추론을 번갈아 하는 RAG"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/interleaving-retrieval-with-chain-of-thought-rea/
categories:
  - AI
  - Paper Review
tags: [paper-review, rag, chain-of-thought, multi-hop-qa, few-shot]
description: "CoT를 한 문장씩 생성하고 그 문장을 다음 검색 질의로 쓰는 IRCoT의 절차를 정리하고, 단일 검색 대비 재현율·F1 결과와 예외, 호출 비용을 살펴본다."
related: [chain-of-thought, rag-survey, scaling-instruction-finetuned-language-models]
paper:
  authors: "Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, Ashish Sabharwal"
  venue: "Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), 2023"
  code: "https://github.com/stonybrooknlp/ircot"
---

여러 단계를 거쳐야 답이 나오는 질문에서는 질문 문장만으로 필요한 문서를 모두 찾기 어렵다. IRCoT(Interleaved Retrieval guided by Chain-of-Thought)는 사고 사슬(chain-of-thought, CoT)을 한 문장씩 생성하고, 방금 만든 문장을 다음 검색 질의로 쓴다. 검색된 문단은 다시 다음 문장을 생성할 때 근거로 들어간다. 검색기나 언어모델을 추가로 학습하지 않고 few-shot 프롬프트만으로 이 순환을 구성하며, HotpotQA·2WikiMultihopQA·MuSiQue·IIRC에서 질문으로 한 번만 검색하는 방식과 비교한다.

## 질문에 없는 이름 "Mack Rides"를 검색해야 하는 문제

논문의 예시 질문은 "In what country was Lost Gravity manufactured?"다. 질문으로 검색하면 롤러코스터 Lost Gravity의 위키피디아 문서가 나오지만, 그 문서에는 제조 국가가 없다. 제조사가 Mack Rides라는 사실을 먼저 얻고, 그 이름으로 다시 검색해야 독일이라는 근거에 닿는다. 두 번째 문서는 질문과 어휘도 의미도 거의 겹치지 않으므로, 질문을 질의로 쓰는 검색으로는 찾기 어렵다.

의존성은 양방향이다. 검색 없이 추론하면 첫 문장부터 환각(hallucination)이 생길 수 있고, 첫 추론 없이는 두 번째 검색의 질의를 만들기 어렵다. 질문으로 한 번 검색하고 읽는 retrieve-and-read 구조는 이 중 앞쪽만 다룬다.

반복 검색 자체는 선행 연구가 있다. GoldEn Retriever는 검색된 문단에서 다음 질의를 생성하고, 다중 홉으로 확장된 DPR(Dense Passage Retrieval) 계열은 밀집 검색을 여러 단계로 수행한다. 다만 이들은 대규모 지도 학습을 전제한다. 프롬프트 기반의 SelfAsk와 DecomP는 질문을 하위 질문으로 분해하며, 분해된 질문에 답할 단일 홉 QA 모델이 필요하다. IRCoT에서는 CoT 문장 하나가 중간 결론이면서 다음 질의이므로 질의 생성기와 하위 질문 응답기를 따로 두지 않는다.

## CoT 한 문장이 곧 다음 BM25 질의가 되는 루프

구성 요소는 세 가지다. 질의를 받아 문단을 돌려주는 기본 검색기, CoT를 생성할 수 있는 언어모델, 그리고 추론 과정과 근거 문단이 달린 소수의 시연 예제다. 질문을 $Q$, 시연 예제를 $\mathcal{E}$, 질의 $q$로 문단 $K$개를 가져오는 검색을 $R(q;K)$라 하고, $t$번째 CoT 문장을 $T_t$, 그때까지 모은 문단 집합을 $D_t$라 하자. 논문의 절차를 기호로 옮기면 다음과 같다.

$$
D_0 = R(Q;K)
$$

$$
T_t = \mathrm{first}\big(\mathrm{LM}(\mathcal{E},\, D_{t-1},\, Q,\, T_{1:t-1})\big), \qquad
D_t = D_{t-1} \cup R(T_t;K)
$$

$\mathrm{first}$는 모델 출력에서 첫 문장만 남기는 연산이고, $T_{1:0}$은 빈 문자열이다. $T_t$를 구하는 식이 추론(reason) 단계, $D_t$를 갱신하는 식이 검색(retrieve) 단계에 해당한다.

$T_t$는 두 곳에 들어간다. $R(T_t;K)$에서는 질문에 없던 개체명을 검색으로 넘기고, $T_{1:t}$에서는 다음 문장이 이어받을 중간 결론이 된다. $D_{t-1}$은 그 문장을 외부 문서에 묶어 두는 역할을 한다. 두 비교군도 같은 틀에서 읽을 수 있다. 문단을 비우면 검색 없이 답하는 NoR이고, $D_0$에서 멈추고 $K$를 키우면 단일 검색 OneR이다.

모델이 여러 문장을 출력해도 첫 문장만 쓰고 나머지는 버린다. 절차상 두 번째 이후의 문장은 $T_t$로 검색한 문단을 보지 못한 상태에서 나온 것이므로, 남겨 두면 검색이 추론을 이끄는 순환이 끊긴다.

![질문 검색 뒤 추론과 검색을 번갈아 수행하는 IRCoT 절차](/assets/img/posts/interleaving-retrieval-with-chain-of-thought-rea/figure2.png){: w="700" }
_그림 1. 추론 단계와 검색 단계의 입력이 매 반복마다 어떻게 누적되는지 보여준다 (논문 Figure 2)_

실행 순서는 다음과 같다.

```python
def ircot_retrieve(Q, demos, K, max_steps=8, max_paras=15):
    paras = retrieve(Q, K)                  # D_0: 질문으로 검색
    cot = []                                # T_1, T_2, ...
    for step in range(1, max_steps + 1):
        text = generate(demos, paras, Q, cot)
        sent = first_sentence(text)         # 나머지 문장은 버린다
        cot.append(sent)
        if "answer is:" in sent or step == max_steps:
            break
        paras = add_with_cap(paras, retrieve(sent, K), max_paras)
    return paras                            # 검색 결과는 문단 집합
```

프롬프트는 문단들을 먼저 놓고 질문과 지금까지의 CoT를 뒤에 붙인다.

```text
Wikipedia Title: <Page Title>
<Paragraph Text>
...
Q: <Question>
A: <CoT-Sent-1> ... <CoT-Sent-n>
```

시연 예제에는 정답 근거 문단과 무작위 문단 $M$개를 섞어 넣고 완성된 CoT를 보여준다. 테스트 질문에는 그때까지 모은 문단 전체와 생성된 문장까지만 넣는다. 데이터셋별로 20개 질문에 CoT를 직접 작성했고, 문맥 길이가 허용하는 만큼 시연을 채운다. 문단 수를 15개로 제한하는 것도 시연이 들어갈 자리를 남기기 위해서다.

옮길 때 어긋나기 쉬운 지점은 다음과 같다.

- **종료 문자열**: 종료 판정은 "answer is:"라는 문자열에 의존한다. 시연 CoT가 모두 "So the answer is: ..."로 끝나야 모델도 그 형식을 따르므로, 시연의 마지막 문장과 판정 문자열을 함께 관리해야 한다.
- **문장 분리**: 논문의 예시에는 "S. V. Rajendra Singh Babu", "P.S. Jerusalem" 같은 이름이 나온다. 마침표만 보고 자르면 이름 중간에서 끊긴 조각이 질의가 된다.
- **질의의 자립성**: 질의는 마지막 문장 하나이고 질문이나 앞 문장은 붙지 않는다. 시연 CoT는 "... manufactured by Mack Rides. Mack Rides is a German company."처럼 대체로 개체명을 반복한다. 어휘 일치에 기대는 BM25에서는 대명사보다 이런 문장이 유리하다고 해석할 수 있다.
- **문단 상한**: $K=8$이면 중복이 없을 때 질문 검색과 첫 CoT 검색만으로 15개를 넘긴다. 상한에 닿은 뒤 새 문단을 버릴지, 반복을 끝낼지는 구현에서 정해야 한다.

IIRC는 질문이 특정 본문 문단에 딸려 있어 OneR과 IRCoT 모두 처리가 다르다. 본문 문단은 항상 입력에 넣고, 먼저 모델에게 관련 위키피디아 제목을 생성하게 한 뒤 BM25로 말뭉치의 가장 가까운 제목에 대응시킨다. 이후 검색은 그 페이지들 안에서만 수행한다. 테스트에서는 제목 수를 3개로 고정했는데, 모델이 개수를 스스로 정하게 하는 것보다 재현율이 높았다고 한다.

## 문단 15개 예산으로 맞춘 재현율 비교

기본 검색기는 Elasticsearch의 BM25다. OneR은 $K \in \{5,7,9,11,13,15\}$, IRCoT는 단계당 $K \in \{2,4,6,8\}$에서 고르고, 방해 문단 수 $M$은 $\{1,2,3\}$에서 고른다. 정답 근거 문단 집합을 $G$, 반환된 집합을 $D$라 하면 검색 지표는 다음 재현율이다.

$$
\mathrm{Recall} = \frac{|G \cap D|}{|G|}, \qquad |D| \le 15
$$

IRCoT의 결과는 순위가 없는 집합이고 추론 단계 수에 따라 크기가 달라진다. 그래서 MAP이나 Recall@k 대신, 최대 15개라는 같은 예산에서 개발 세트 재현율이 가장 높은 설정끼리 비교한다. OneR의 상위 $K$개 목록은 $K$가 커질수록 이전 목록을 포함하므로 재현율이 줄지 않는다. 따라서 이 지표에서 OneR은 예산 15개를 모두 쓴 것과 같은 재현율로 비교된다고 볼 수 있다.

평가 문항은 HotpotQA와 2WikiMultihopQA, 그리고 MuSiQue와 IIRC의 답변 가능(answerable) 부분집합에서 가져온다. 데이터셋마다 개발용 100문항, 테스트용 500문항을 무작위로 뽑았다. 작성한 20개 시연에서 15개씩 추출해 시연 세트 3개를 만들고, 첫 세트로 하이퍼파라미터를 고른 뒤 세 세트의 테스트 평균과 표준편차를 보고한다. 뒤에 나오는 ± 값은 시연 구성에 따른 변동이며 테스트 문항 추출에 따른 변동은 담지 않는다.

말뭉치 규모도 데이터셋마다 다르다. HotpotQA는 함께 배포된 위키피디아 말뭉치 5,233,329개 문단을 쓴다. 2WikiMultihopQA(430,225개)와 MuSiQue(139,416개)는 원래 독해 데이터셋이어서, 모든 질문에 딸린 근거 문단과 비근거 문단을 합쳐 말뭉치를 만들었다. IIRC는 데이터셋에 등장하는 위키피디아 페이지의 문단 1,882,415개다.

## 재현율 이득이 F1로 옮겨 간 정도와 GPT3·IIRC의 예외

논문이 보고한 OneR 대비 재현율 증가폭은 다음과 같다. 단위는 포인트이고, GPT3는 `code-davinci-002`다.

| CoT 생성 모델 | HotpotQA | 2WikiMultihopQA | MuSiQue | IIRC |
|---|---:|---:|---:|---:|
| Flan-T5-XXL (11B) | 7.9 | 14.3 | 3.5 | 10.2 |
| GPT3 (175B) | 11.3 | 22.6 | 12.5 | 21.2 |

![Flan-T5-XXL과 GPT3에서 OneR과 IRCoT의 검색 재현율](/assets/img/posts/interleaving-retrieval-with-chain-of-thought-rea/figure3.png){: w="700" }
_그림 2. 같은 문단 예산에서 측정한 데이터셋별 재현율. 세로축은 20부터 시작한다 (논문 Figure 3)_

답변 F1은 모은 문단을 별도의 QA 리더에 넣어 측정한다. 이때 $K$와 $M$은 재현율이 아니라 개발 세트의 F1이 가장 높은 값으로 따로 고르므로, 위의 재현율과 아래의 F1이 같은 설정에서 나온 값이라고 볼 수는 없다. 아래 표는 본 실험의 리더 설정인 Flan-T5-XXL의 Direct 프롬프팅과 GPT3의 CoT 프롬프팅 결과다. 논문의 부록 표는 NoR을 ZeroR로도 적는다.

| 모델 | 시스템 | HotpotQA | 2WikiMultihopQA | MuSiQue | IIRC |
|---|---|---:|---:|---:|---:|
| Flan-T5-XXL | NoR | 25.3 ± 0.3 | 32.7 ± 0.3 | 13.7 ± 0.3 | 28.9 ± 0.3 |
| Flan-T5-XXL | OneR | 49.7 ± 0.5 | 51.2 ± 0.3 | 25.8 ± 0.6 | 40.0 ± 1.3 |
| Flan-T5-XXL | IRCoT | 59.1 ± 0.9 | 66.5 ± 1.4 | 30.8 ± 0.2 | 42.5 ± 2.1 |
| GPT3 | NoR | 47.5 ± 0.4 | 41.2 ± 1.0 | 25.2 ± 1.2 | 52.1 ± 0.1 |
| GPT3 | OneR | 53.6 ± 0.7 | 54.8 ± 2.1 | 29.4 ± 0.8 | 49.8 ± 2.3 |
| GPT3 | IRCoT | 60.7 ± 1.1 | 68.0 ± 1.5 | 36.5 ± 1.2 | 49.9 ± 1.1 |

HotpotQA·2WikiMultihopQA·MuSiQue에서는 두 모델 모두 재현율과 F1이 함께 오른다. 초록은 GPT3 기준으로 검색 최대 21점, QA 최대 15점 향상이라고 요약하지만, 본문 수치로는 GPT3의 최대 증가폭이 재현율 22.6점(68.1에서 90.7), F1 13.2점(54.8에서 68.0)이다. F1이 15.3점 오른 것은 Flan-T5-XXL의 2WikiMultihopQA(51.2에서 66.5)다.

IIRC에서는 재현율 이득이 F1로 거의 이어지지 않는다. Flan-T5-XXL의 F1은 40.0에서 42.5로 2.5점 올랐다. GPT3는 재현율이 36.0에서 57.2로 21.2점 올랐는데도 F1이 49.8과 49.9로 사실상 같고, 검색을 쓰지 않은 NoR이 52.1로 더 높다. 저자들은 IIRC에 필요한 지식이 GPT3에 이미 들어 있을 가능성을 든다. 다만 부록의 GPT3 Direct 리더 결과에서는 NoR 40.9, OneR 40.1, IRCoT 47.9로 IRCoT가 앞선다. 검색 이득이 F1에 반영되는지는 리더의 프롬프팅 방식에도 달려 있는 셈이다. 부록은 IRCoT > OneR > NoR 순서가 리더 선택과 무관하게 유지된다고 정리하지만, GPT3의 IIRC는 두 리더 모두에서 그 순서와 어긋난다.

시연을 다른 데이터셋에서 가져오는 분포 외(out-of-distribution, OOD) 설정도 평가했다. IIRC를 뺀 세 데이터셋의 모든 조합에서 시연은 X의 것을, 질문과 말뭉치는 Y의 것을 썼다. 두 모델 모두 재현율은 IRCoT가 OneR보다, F1은 IRCoT QA가 OneR QA와 NoR QA보다 높았다. 새 데이터셋마다 CoT 시연을 작성하지 않아도 된다는 근거이지만, 확인된 범위는 위키피디아 기반 다중 홉 QA 사이의 이동이다.

## 검색에 쓴 CoT에서 답을 바로 꺼내지 않는 이유

IRCoT는 검색 과정에서 이미 "answer is:"로 끝나는 CoT를 만든다. 그런데도 논문은 이 CoT를 버리고, 모은 문단만 리더에 넘겨 처음부터 다시 답하게 한다. 저자들이 드는 근거는 별도 리더가 Flan-T5-XXL에서는 뚜렷하게 낫고, GPT3에서도 리더가 없을 때보다 낫거나 비슷하다는 절제 실험이다.

CoT 리더는 전체 추론을 새로 생성하고 Direct 리더는 답만 출력한다. 논문의 Table 4와 Table 6에서 IRCoT 검색 결과를 쓰는 행만 모으면 세 방식의 F1을 비교할 수 있다.

| 모델 | 답을 얻는 방식 | HotpotQA | 2WikiMultihopQA | MuSiQue | IIRC |
|---|---|---:|---:|---:|---:|
| Flan-T5-XXL | 검색용 CoT에서 추출 | 52.6 ± 0.3 | 60.9 ± 0.6 | 24.9 ± 0.2 | 40.3 ± 0.2 |
| Flan-T5-XXL | CoT 리더 | 52.0 ± 0.6 | 55.1 ± 1.0 | 24.9 ± 1.0 | 36.5 ± 1.3 |
| Flan-T5-XXL | Direct 리더 | 59.1 ± 0.9 | 66.5 ± 1.4 | 30.8 ± 0.2 | 42.5 ± 2.1 |
| GPT3 | 검색용 CoT에서 추출 | 61.0 ± 0.7 | 70.4 ± 1.5 | 31.5 ± 0.6 | 48.4 ± 1.0 |
| GPT3 | CoT 리더 | 60.7 ± 1.1 | 68.0 ± 1.5 | 36.5 ± 1.2 | 49.9 ± 1.1 |
| GPT3 | Direct 리더 | 60.6 ± 1.0 | 63.5 ± 2.7 | 36.0 ± 0.5 | 47.9 ± 2.3 |

Flan-T5-XXL에서 별도 리더의 이득은 Direct 리더일 때만 나타난다. CoT 리더는 네 데이터셋 어디에서도 검색용 CoT에서 답을 꺼낸 경우보다 높지 않다. 문단을 다시 읽는 것보다 답만 출력하는 형식으로 바꾼 효과가 크다고 해석할 수 있다.

GPT3에서는 데이터셋에 따라 갈린다. MuSiQue는 CoT 리더가 31.5에서 36.5로 높이지만, 2WikiMultihopQA는 리더를 뺀 쪽이 70.4로 CoT 리더의 68.0보다 높다. 리더 호출을 아껴야 한다면 GPT3급 모델에서는 생략도 비교해 볼 만한 선택지다. Flan-T5-XXL에서는 Direct 리더를 유지하는 편이 표의 결과와 맞는다.

## 마지막 홉에서 갈린 "Peqin Castle"과 "Casa Loma"

MuSiQue의 한 질문은 앨범 A Collection 1984–1989를 연주한 사람이 태어난 도시의 성 이름을 묻는다. GPT3가 세 설정에서 만든 추론을 단계별로 놓으면 오류가 시작되는 위치가 다르다.

| 추론 단계 | NoR QA | OneR QA | IRCoT QA |
|---|---|---|---|
| 앨범의 연주자 | The The (오류) | Jane Siberry | Jane Siberry |
| 태어난 도시 | London (오류) | Toronto | Toronto |
| 도시의 성 | Tower of London (오류) | Peqin Castle (오류) | Casa Loma |

NoR은 첫 문장이 틀려 사슬 전체가 어긋난다. OneR은 질문과 가까운 앞부분은 맞히고, 질문에 없는 Toronto를 알아야 찾을 수 있는 마지막 단계에서 틀린다. IRCoT는 Toronto가 들어간 문장으로 다시 검색할 수 있다.

논문은 데이터셋마다 40문항을 뽑아 GPT3의 CoT를 수작업으로 검사했다. 최종 답 문장을 제외한 사실 중 하나라도 틀리면 오류가 있는 CoT로 센다. 오류가 있는 문항은 네 데이터셋 모두 NoR, OneR, IRCoT 순으로 많았다. OneR에서 IRCoT로 바꾸면 HotpotQA는 10문항에서 5문항으로, 2WikiMultihopQA는 23문항에서 14문항으로 줄며, 논문은 이를 각각 50%와 40% 감소로 적는다. MuSiQue는 27문항에서 23문항, IIRC는 14문항에서 11문항으로 감소 비율이 그보다 작다. 이 지표는 답의 정오와 별개다. 사실이 모두 맞아도 답이 틀릴 수 있고 그 반대도 가능하다.

![40문항 중 사실 오류가 있는 CoT의 수를 방법별로 비교한 막대그래프](/assets/img/posts/interleaving-retrieval-with-chain-of-thought-rea/figure7.png){: w="500" }
_그림 3. 데이터셋별 40문항에서 사실 오류가 하나 이상 있는 CoT의 수 (논문 Figure 7)_

이 절차에는 이미 생성한 문장을 되돌리거나 검증하는 단계가 없다. $T_t$가 틀리면 그 문장이 다음 질의와 다음 프롬프트에 함께 들어가므로, 오류가 줄어드는 효과는 앞 문장이 대체로 맞을 때 성립한다고 해석할 수 있다.

## 3B Flan-T5가 175B GPT3의 단일 검색을 넘은 비교

모델 크기 실험은 Flan-T5 base(0.2B), large(0.7B), XL(3B), XXL(11B)과 GPT3(175B)를 HotpotQA·2WikiMultihopQA·MuSiQue에서 비교한다. 가장 작은 모델은 본문에서 0.2B로, 그림의 가로축과 캡션 일부에서는 0.3B로 적혀 있다. 이 세 데이터셋에서 OneR 검색은 언어모델을 쓰지 않으므로 재현율이 모델 크기와 무관하게 고정된다.

재현율은 가장 작은 모델로 CoT를 생성해도 IRCoT가 OneR보다 높고, 모델이 커질수록 대체로 오른다. 단조 증가는 아니어서, 3B에서 11B로 가면 HotpotQA는 71.5에서 69.4로, 2WikiMultihopQA는 83.8에서 82.4로, MuSiQue는 52.1에서 48.1로 내려간다.

답변 F1에서 저자들은 가장 작은 모델을 예외로 둔다. 이 크기에서 IRCoT QA는 MuSiQue에서 13.3으로 OneR QA의 14.8보다 낮고, HotpotQA(35.9 대 34.8)와 2WikiMultihopQA(31.9 대 30.7)에서는 조금 높은 데 그친다. 짧은 CoT 문장이 질의로는 쓸 만해도, 같은 모델이 리더로서 늘어난 근거를 충분히 활용하지는 못한 경우로 읽을 수 있다.

![모델 크기에 따른 OneR QA와 IRCoT QA의 답변 F1](/assets/img/posts/interleaving-retrieval-with-chain-of-thought-rea/figure9.png){: w="800" }
_그림 4. 데이터셋별 답변 F1. 가로축은 10억 개 단위의 파라미터 수이며, 세로축 범위는 패널마다 다르다 (논문 Figure 9)_

3B 모델에 IRCoT를 붙인 구성의 F1은 HotpotQA 56.7, 2WikiMultihopQA 55.1, MuSiQue 32.3이다. 58배 큰 GPT3의 OneR QA(53.6, 54.8, 29.4)와 NoR QA를 세 데이터셋 모두에서 넘었지만, 2WikiMultihopQA의 차이는 GPT3 OneR QA의 표준편차 2.1보다 작다. 두 구성은 리더 프롬프팅도 Direct와 CoT로 다르고, IRCoT 쪽은 검색 중에도 LLM을 여러 번 호출한다. 이런 조건을 감안하면 파라미터를 늘리는 것과 검색 구조를 바꾸는 것을 비교할 때 참고할 결과다.

## DSP·DecomP와 나란히 놓은 F1을 읽는 조건

논문은 다른 LLM 기반 오픈 도메인 QA 시스템의 공개 수치도 모았다. 아래는 2023년 5월 25일 기준으로 확장된 부록 표에서 세 데이터셋의 EM / F1을 옮기고, 각 시스템의 LLM과 검색 방식을 붙인 것이다. 브리지 질문과 2홉 질문만 따로 잰 열과 DecomP의 이전 버전은 생략했다.

| 시스템 | LLM | 검색 | HotpotQA | 2WikiMultihopQA | MuSiQue |
|---|---|---|---:|---:|---:|
| Internet-Augmented QA | Gopher 280B | Google 검색 + LLM 필터링 | 30.3 / − | − | − |
| RECITE | code-davinci-002 | 없음 (모델이 문단 생성) | 37.1 / 48.4 | − | − |
| ReAct | PaLM 540B | Wikipedia API | 35.1 / − | − | − |
| SelfAsk | text-davinci-002 | Google Search API | − | 40.1 / − | − |
| DecomP (2023) | code-davinci-002 | BM25 | − / 53.5 | − / 70.8 | − / 30.9 |
| DSP | GPT3.5 | ColBERT 기반 | 51.4 / 62.9 | − | − |
| IRCoT QA | code-davinci-002 | BM25 | 49.3 / 60.7 | 57.7 / 68.0 | 26.5 / 36.5 |

본문은 당시 비교한 다섯 시스템보다 높다는 점을 근거로 few-shot 다단계 QA의 최고 성능이라고 쓴다. 확장된 표에서 그 위치가 유지되는 것은 MuSiQue다. HotpotQA는 DSP가, 2WikiMultihopQA는 DecomP의 새 버전이 더 높다. 저자들은 2WikiMultihopQA의 분해 패턴이 적고 예측하기 쉬워 질문 분해 방식에 유리했을 것으로 추측한다.

LLM, 지식 원천, 검색기, 테스트 표본이 시스템마다 달라 저자들도 이 비교를 일대일 비교로 보지 않는다. 방법의 효과를 판단할 근거로는 모델과 말뭉치를 고정한 OneR 대비 결과가 더 직접적이다.

## 문장마다 붙는 LLM 호출과 분리되지 않은 교차의 기여

IRCoT는 CoT 문장마다 LLM을 한 번씩 호출하고, 리더가 한 번 더 호출된다. 각 호출에는 시연과 누적 문단이 다시 들어가므로 입력도 상한에 닿을 때까지 길어진다. OneR은 IIRC의 제목 생성을 제외하면 검색 단계에서 LLM을 쓰지 않는다. 앞의 재현율 비교는 문단 수를 맞춘 것이고 LLM 호출 수를 맞춘 것은 아니다. 저자들은 언제 검색하고 언제 추론만 이어 갈지 동적으로 정하는 방식을 향후 과제로 든다.

입력 길이도 제약이다. 실험은 GPT3에서 8K, Flan-T5에서 6K 단어 조각(word piece)까지 썼고, 6K는 80GB A100에 올릴 수 있는 최대치였다. 문단을 더 모으면 시연이 줄어든다. 저자들은 모은 문단을 재순위화해 일부만 넘기는 방법을 대안으로 제시한다.

적용할 때 함께 볼 조건은 다음과 같다.

- 기본 언어모델이 zero-shot 또는 few-shot으로 CoT를 생성할 수 있어야 한다. 저자들은 20B 미만 모델에서는 이 능력이 흔하지 않다고 적는다. Flan-T5의 결과를 임의의 소형 모델로 넓혀 읽기는 어렵다.
- `code-davinci-002`가 논문 제출 이후 지원 중단되어 GPT3 수치는 재현하기 어렵다. 가중치가 공개된 Flan-T5 실험은 재현 가능하다.
- 실험의 기본 검색기는 BM25다. 의미 기반 밀집 검색기에서도 CoT 문장 질의가 같은 폭의 이득을 주는지는 이 결과로 판단할 수 없다.
- 비교군은 NoR과 OneR이다. CoT 전체를 먼저 생성한 뒤 그 문장들로 한꺼번에 검색하는 조건이 비교에 없으므로, 이득 가운데 CoT를 질의로 쓴 몫과 매 문장 교차한 몫은 나뉘지 않는다.

마지막 항목은 비용 판단과 이어진다. CoT를 한 번에 생성해 질의로 쓰는 구성이 비슷한 재현율을 낸다면 문장별 호출을 줄일 수 있기 때문이다. 자체 데이터에 도입한다면 같은 문단 예산에서 이 조건을 비교군으로 추가해, 교차 검색이 호출 비용만큼의 재현율을 더하는지 확인하는 편이 좋다.
