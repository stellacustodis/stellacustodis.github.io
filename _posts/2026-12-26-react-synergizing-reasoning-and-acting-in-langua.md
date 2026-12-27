---
title: "ReAct: Synergizing Reasoning and Acting in Language Models"
seo_title: "ReAct 논문 리뷰: 추론과 행동을 섞는 LLM 프롬프팅"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/react-synergizing-reasoning-and-acting-in-langua/
categories:
  - AI
  - Paper Review
tags: [paper-review, llm, agent, prompting, reasoning]
description: "언어모델이 자연어 추론과 환경 행동을 섞어 생성하게 하는 ReAct 프롬프팅을 정리한다. HotpotQA에서는 CoT보다 낮고 ALFWorld·WebShop에서는 행동만 하는 프롬프트보다 높았던 결과를 실험 조건과 실패 유형까지 함께 살핀다."
related: [chain-of-thought, self-consistency, palm-scaling-language-modeling-with-pathways]
paper:
  authors: "Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao"
  venue: "ICLR 2023"
  presentation: "Oral"
  institutions: ["Princeton University", "Google Research"]
  arxiv: "https://arxiv.org/abs/2210.03629"
  code: "https://react-lm.github.io/"
---

ReAct는 언어모델이 문제를 푸는 동안 자연어 추론(thought)과 환경 행동(action)을 섞어 생성하게 하는 프롬프팅 방식이다. 추론은 다음에 무엇을 찾거나 실행할지 정하고, 행동이 돌려준 관찰(observation)은 다음 추론의 근거가 된다. 논문은 가중치를 고정한 PaLM-540B에 예시 궤적 1~6개를 넣고 네 과제에서 실험한다. 다중 홉 질의응답(HotpotQA)과 사실 검증(FEVER)에서는 추론만 하는 사고 연쇄(chain-of-thought, CoT)와 행동만 하는 프롬프트(Act)를, 텍스트 게임(ALFWorld)과 웹 쇼핑(WebShop)에서는 Act와 모방학습·강화학습 방법을 주된 비교 대상으로 둔다.

효과의 크기는 과제에 따라 다르다. 의사결정 과제에서는 행동만 하는 프롬프트보다 성공률이 높아, ALFWorld는 최고 프롬프트 기준 71% 대 45%, WebShop은 40.0% 대 30.1%다. 반면 HotpotQA에서 ReAct 단독은 정확 일치(EM) 27.4로 CoT의 29.4보다 낮다. 이 과제에서 가장 높은 프롬프팅 방식은 ReAct와 CoT 다수결을 전환하며 쓰는 조합(35.1)이다.

## 관찰이 없는 CoT와 목표를 놓치는 Act

CoT 프롬프팅은 모델 내부 표현만으로 중간 추론을 만든다. 논문은 이를 외부 세계에 접지되지 않은 정적 블랙박스로 규정한다. 추론 도중 지식을 갱신할 통로가 없으므로 사실을 환각하거나, 앞에서 생긴 오류가 뒤 단계로 전파될 수 있다.

반대편에는 언어모델로 행동을 예측하는 연구가 있다. SayCan은 언어모델이 낸 로봇 행동 후보를 시각 환경에 접지된 어포던스(affordance) 모델로 재정렬한다. WebGPT는 웹 브라우저를 조작해 답을 찾지만 사고 과정을 명시적으로 모델링하지 않고, 인간 피드백을 이용한 강화학습에 의존한다. 이런 계열은 외부 환경과 상호작용하지만, 상위 목표를 추상적으로 추론하거나 작업 기억을 유지하는 데 언어모델을 쓰지 않는다는 것이 논문의 지적이다. 현재 상태의 공간 정보를 언어로 되풀이하는 Inner Monologue만 제한적인 예외로 언급된다.

논문의 Figure 1에는 행동만 하는 에이전트(Act)의 실패가 두 가지 나온다. 질의응답에서는 세 번의 행동과 관찰을 거치고도 그 문맥을 종합하지 못해 마지막 답을 틀린다. ALFWorld에서는 `sinkbasin 1`에 `peppershaker 1`이 없다는 것을 문맥에서 파악하지 못하고 성립하지 않는 행동을 반복한다. 두 경우 모두 문맥에 쌓인 관찰을 해석해 다음 행동으로 옮기는 단계에서 실패했다.

## 환경을 바꾸지 않는 행동으로서의 thought

논문은 일반적인 에이전트 설정에서 출발한다. 시점 $t$에 에이전트는 관찰 $o_t \in \mathcal{O}$를 받고, 정책 $\pi(a_t \mid c_t)$에 따라 행동 $a_t \in \mathcal{A}$를 고른다. 문맥 $c_t$는 지금까지의 이력이다.

$$
c_t = (o_1, a_1, \cdots, o_{t-1}, a_{t-1}, o_t)
$$

어려움은 $c_t \mapsto a_t$ 사상이 매우 암묵적이고 많은 계산을 요구할 때 생긴다. 앞의 질의응답 예에서는 여러 관찰을 결합하는 추론 전체를 행동 하나를 내는 순간에 끝내야 한다.

ReAct는 정책의 형태를 유지한 채 행동 공간을 넓힌다.

$$
\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}
$$

$\mathcal{L}$은 언어 공간이고, 여기에 속하는 행동 $\hat{a}_t \in \mathcal{L}$이 thought다. thought는 외부 환경에 영향을 주지 않으므로 관찰도 돌아오지 않는다. 바뀌는 것은 문맥뿐이다.

$$
c_{t+1} = (c_t, \hat{a}_t)
$$

비교를 위해 앞의 문맥 정의에서 $t$를 $t+1$로 바꾸면, 환경 행동의 갱신은 $c_{t+1} = (c_t, a_t, o_{t+1})$로 정리된다. 환경 행동은 새 정보 $o_{t+1}$을 들여오고, thought는 이미 있는 $c_t$를 가공해 다음 결정에 쓰기 쉬운 형태로 덧붙인다. 한 번에 풀어야 했던 $c_t \mapsto a_t$를 thought를 거치는 여러 단계로 나눈 구조로 해석할 수 있다.

논문이 예로 드는 thought의 역할은 목표 분해와 계획 수립, 상식 주입, 관찰에서 중요한 부분 추출, 진행 상황 추적, 예외 처리와 계획 수정이다.

확장에는 대가가 있다. $\mathcal{L}$에는 제한이 없으므로 넓어진 행동 공간에서 정책을 학습하기 어렵고, 강한 언어 사전지식이 필요하다. 논문이 대형 언어모델을 고정하고 사람이 쓴 궤적을 퓨샷 예시로 넣는 설정에 집중하는 배경이다.

## 질의응답의 촘촘한 thought, 게임의 드문 thought

thought를 얼마나 자주 넣을지는 과제 성격에 따라 다르다. 추론이 중심인 과제에서는 thought, action, observation을 매 단계 번갈아 둔다. 행동 수가 많은 의사결정 과제에서는 thought가 궤적의 중요한 위치에만 있으면 되므로, 언제 생각할지를 모델이 정한다.

| 항목 | HotpotQA | FEVER | ALFWorld | WebShop |
|---|---|---|---|---|
| 프롬프트 예시 수 | 6 | 3 | 과제 유형별 2 | 1 |
| thought 배치 | 매 단계 | 매 단계 | 모델이 결정 | 모델이 결정 |
| 환경 행동 | search, lookup, finish | search, lookup, finish | 이동·집기 등 텍스트 명령 | 검색, 상품 선택, 옵션 선택, 구매 |
| 평가 | EM | 정확도 | 미학습 게임 134개의 성공률 | 테스트 지시문 500개의 Score·성공률 |

질의응답용 위키피디아 API의 행동은 세 가지다.

- `search[entity]`: 해당 문서가 있으면 첫 5문장을, 없으면 유사 항목 상위 5개를 돌려준다.
- `lookup[string]`: 현재 문서에서 문자열이 포함된 다음 문장을 돌려준다. 브라우저의 Ctrl+F에 해당한다.
- `finish[answer]`: 답을 내고 과제를 끝낸다.

이 API는 정확한 문서 이름을 알아야 일부 구절을 얻을 수 있어 최신 어휘·신경망 검색기보다 훨씬 약하다. 저자들은 사람이 위키피디아를 쓰는 방식을 모사하고, 모델이 명시적인 언어 추론을 거쳐 검색하도록 의도적으로 이렇게 설계했다고 밝힌다.

두 가지 배치를 의사코드로 옮기면 다음과 같다.

```python
# 논문의 절차를 옮긴 의사코드
def react_dense(question, exemplars, llm, wiki, max_steps):
    context = [*exemplars, question]
    for _ in range(max_steps):             # HotpotQA 7, FEVER 5
        thought, action = llm(context)     # observation은 모델이 쓰지 않는다
        if action.name == "finish":
            return action.argument
        observation = wiki.step(action)    # search 또는 lookup
        context += [thought, action, observation]
    return None                            # 제한 안에 답을 내지 못함


def react_sparse(task, exemplars, llm, env, max_steps):
    context = [*exemplars, task]
    for _ in range(max_steps):
        line = llm(context)                # thought 또는 환경 명령 하나
        if line.startswith("think:"):      # ALFWorld 표기. WebShop은 think[...]
            observation = "OK."            # 환경 상태는 그대로
        else:
            observation = env.step(line)
        context += [line, observation]
        if env.done:
            break
```

구현할 때 확인할 지점은 세 가지다.

- **thought의 반환값**: 정의상 thought에는 관찰이 없지만, 부록의 ALFWorld·WebShop 프롬프트에서는 thought 뒤에 `OK.`가 붙는다. 환경에 명령을 보내지 않으면서 대화 형식만 맞추는 자리표시자로 볼 수 있다.
- **`lookup`의 상태**: "다음 문장"을 돌려주려면 현재 문서와 마지막 검색 위치를 환경이 기억해야 한다. 부록 프롬프트의 `lookup` 관찰에도 HotpotQA 예시의 `(Result 1 / 1)`, FEVER 예시의 `(Result 1 / 3)`처럼 몇 번째 결과인지 나타내는 표시가 붙는다.
- **단계 상한**: 뒤에서 보듯 ReAct와 Act 모두 같은 행동을 되풀이하는 실패가 보고되어 있다. 상한이 없으면 이런 궤적은 끝나지 않을 수 있다.

## HotpotQA에서는 CoT보다 낮고 FEVER에서는 높다

두 과제 모두 근거 문단 없이 질문이나 주장만 입력으로 준다. 비교군은 ReAct 궤적에서 요소를 빼서 만든다. Standard는 thought·행동·관찰을 모두 제거하고, CoT는 행동과 관찰을, Act는 thought를 제거한다. CoT-SC는 온도 0.7로 CoT 궤적 21개를 뽑아 다수결로 답을 정하는 자기 일관성(self-consistency) 방식이다.

| 방법 (PaLM-540B) | HotpotQA (EM) | FEVER (정확도) |
|---|---:|---:|
| Standard | 28.7 | 57.1 |
| CoT | 29.4 | 56.3 |
| CoT-SC | 33.4 | 60.4 |
| Act | 25.7 | 58.9 |
| ReAct | 27.4 | 60.9 |
| CoT-SC → ReAct | 34.2 | **64.6** |
| ReAct → CoT-SC | **35.1** | 62.0 |
| 지도학습 SoTA | 67.5 | 89.5 |

ReAct는 두 과제 모두에서 Act보다 높다. 같은 API를 쓰므로 이 차이는 thought를 넣은 효과로 읽을 수 있으며, 논문은 특히 최종 답을 종합하는 단계에서 추론이 도움이 된다고 설명한다.

CoT와의 비교는 방향이 갈린다. FEVER에서는 60.9 대 56.3으로 ReAct가 높다. SUPPORTS와 REFUTES 주장이 작은 차이로 갈릴 수 있어 정확한 최신 지식을 검색하는 일이 중요하다는 것이 논문의 해석이다. HotpotQA에서는 27.4 대 29.4로 ReAct가 낮고, Standard의 28.7에도 미치지 못한다. 모든 프롬프팅 방식은 지도학습 SoTA와 큰 차이가 있다.

## 환각이 줄고 추론 오류가 늘어난 200개 궤적

HotpotQA에서 두 방법의 차이를 보기 위해 저자들은 ReAct와 CoT에서 정답 궤적과 오답 궤적을 50개씩, 총 200개 뽑아 직접 분류했다. 아래 비율은 정답 표본 또는 오답 표본 안에서의 비율이며 전체 질문에 대한 비율이 아니다.

| 구분 | 유형 | 내용 | ReAct | CoT |
|---|---|---|---:|---:|
| 정답 | 참 양성 | 추론과 사실이 모두 맞음 | 94% | 86% |
| 정답 | 거짓 양성 | 추론이나 사실에 환각이 있음 | 6% | 14% |
| 오답 | 추론 오류 | 잘못된 추론, 반복에서 빠져나오지 못한 경우 포함 | 47% | 16% |
| 오답 | 검색 결과 오류 | 검색 결과가 비었거나 유용하지 않음 | 23% | - |
| 오답 | 환각 | 추론이나 사실을 지어냄 | 0% | 56% |
| 오답 | 레이블 모호성 | 예측은 맞지만 레이블과 정확히 일치하지 않음 | 29% | 28% |

CoT 오답의 가장 큰 원인은 환각(56%)이고, ReAct 오답 표본에서는 환각이 0%다. 대신 ReAct는 추론 오류가 47%로 CoT의 16%보다 많다. 저자들은 추론·행동·관찰을 교차시키는 구조가 접지성을 높이는 한편 추론 단계를 구성하는 유연성을 줄인다고 본다. 이전 thought와 행동을 반복 생성하는 ReAct 특유의 패턴도 추론 오류에 포함된다. 저자들은 이 반복이 탐욕 디코딩(greedy decoding) 때문일 수 있다고 추정하고, 빔 서치 같은 디코딩을 후속 과제로 남긴다.

검색 결과 오류 23%는 외부 지식에 기대는 방식의 비용이다. 쓸모없는 결과가 돌아오면 모델이 추론을 회복하고 다시 구성하기 어려워한다. 부록의 FEVER 예시에도 비슷한 양상이 있다. "Soyuz was part of the American space program"의 정답은 REFUTES인데, ReAct는 두 번의 검색 결과에 관련 언급이 없자 NOT ENOUGH INFO로 답했다. CoT는 같은 주장에 SUPPORTS라고 답해 역시 틀렸다.

접지가 올바른 근거를 보장하지도 않는다. 부록의 거짓 양성 예시에서 ReAct는 보드게임 San Marco와 About Time의 출시 순서를 묻는 질문에 베네치아의 행정구역과 2013년 영화를 근거로 삼고도 정답을 맞혔다. 최종 답만 채점하면 이런 궤적은 성공으로 집계된다.

반대로 레이블이 문제인 경우도 있다. 논문 Figure 4의 질문은 호텔 객실 수를 묻는데, 데이터셋 구축 이후 호텔 규모가 커져 원래 레이블이 낡았다. 네 방식 중 ReAct만 웹에서 최신 값을 찾아냈다.

## 내부 지식과 검색 사이의 두 전환 규칙

ReAct는 사실에 더 충실하고 CoT는 추론 구조를 더 정확하게 세운다는 관찰에서 두 가지 조합이 나온다.

- **ReAct → CoT-SC**: ReAct가 정해진 단계 안에 답을 내지 못하면 CoT-SC로 넘어간다. 상한은 HotpotQA 7단계, FEVER 5단계다.
- **CoT-SC → ReAct**: CoT-SC 표본 $n$개 중 다수 답의 득표가 $n/2$보다 적으면 ReAct로 넘어간다. 내부 지식만으로는 확신하기 어렵다는 신호로 쓰는 것이다.

단계 상한은 더 늘려도 성능이 오르지 않는 지점에서 정했다. 정답으로 끝난 궤적 가운데 HotpotQA에서 7단계, FEVER에서 5단계가 걸린 것은 각각 0.84%와 1.33%였다.

```python
# react(q, max_steps)는 앞의 react_dense에서 예시·모델·API 인자를 생략한 표기
def react_to_cot_sc(q, n, max_steps):
    answer = react(q, max_steps)
    if answer is not None:
        return answer
    return majority(cot_samples(q, n)).answer


def cot_sc_to_react(q, n, max_steps):
    top = majority(cot_samples(q, n))
    if top.count < n / 2:
        return react(q, max_steps)
    return top.answer
```

최고 성능을 낸 방향은 과제마다 다르다. HotpotQA에서는 ReAct → CoT-SC가 35.1, FEVER에서는 CoT-SC → ReAct가 64.6으로 가장 높다. 논문은 두 조합이 표본 수 전반에서 CoT-SC를 앞섰고, 표본 3~5개만으로 CoT-SC가 21개를 쓸 때의 성능에 도달했다고 보고한다.

![CoT-SC 표본 수에 따른 HotpotQA EM과 FEVER 정확도](/assets/img/posts/react-synergizing-reasoning-and-acting-in-langua/figure2.png){: w="700" }
_그림 1. CoT-SC 표본 수에 따른 PaLM-540B 성능(원문 Figure 2). 왼쪽은 HotpotQA EM, 오른쪽은 FEVER 정확도이며 점선은 표본 수와 무관한 ReAct와 CoT의 단독 성능이다._

그림 1의 FEVER 패널에서 CoT 점선은 약 59 위치에 그려져 있어 앞 표의 56.3과 맞지 않는다. 논문 본문도 56.3을 인용하므로 이 글의 비교는 표의 값을 따른다. 어느 값을 쓰더라도 FEVER에서 ReAct가 CoT보다 높다는 방향은 같다.

두 규칙은 비용 구조도 다르다. ReAct → CoT-SC는 ReAct가 답을 내지 못한 질문에만 다중 샘플링을 추가한다. CoT-SC → ReAct는 모든 질문에 $n$개 표본을 먼저 뽑고, 합의가 약한 질문에만 API 호출을 추가한다. 후자는 틀린 답에 표가 몰리면 ReAct로 넘어가지 않으므로, 여러 표본이 같은 환각을 공유하는 경우는 걸러내지 못한다고 해석할 수 있다.

## 3,000개 궤적으로 미세조정하자 뒤집힌 순위

작은 모델에서는 프롬프팅만으로 ReAct가 잘 작동하지 않는다. PaLM-8B와 62B에서 ReAct 프롬프팅은 Standard, CoT, Act를 포함한 네 방법 중 가장 낮았다. 저자들은 추론과 행동을 문맥 내 예시만으로 함께 배우기 어렵기 때문이라고 설명한다.

미세조정 데이터는 STaR와 비슷한 부트스트래핑으로 만든다. 사람이 대량으로 주석을 다는 대신, ReAct가 생성한 궤적 중 정답에 도달한 3,000개를 모아 작은 모델이 질문에서 궤적 전체를 디코딩하도록 학습한다. 다른 비교군도 같은 방식으로 데이터를 만든다.

이 설정에서 ReAct는 네 방법 중 가장 높아진다. 같은 네 방법끼리 견주면 미세조정한 PaLM-8B ReAct는 62B의 프롬프팅 결과를 모두 앞서고, 미세조정한 62B ReAct는 540B의 프롬프팅 결과를 모두 앞선다. CoT-SC와 두 전환 조합은 이 비교에 들어 있지 않다.

![PaLM 8B·62B·540B의 프롬프팅 및 미세조정 HotpotQA EM](/assets/img/posts/react-synergizing-reasoning-and-acting-in-langua/figure3.png){: w="700" }
_그림 2. 모델 크기별 HotpotQA 성능(원문 Figure 3). 왼쪽 프롬프팅과 오른쪽 미세조정에서 ReAct의 상대 순위가 달라진다. 540B의 미세조정 결과는 없다._

저자들의 해석은 학습 대상의 차이에 있다. Standard와 CoT의 미세조정은 환각일 수도 있는 지식을 외우게 하는 반면, ReAct와 Act는 위키피디아에서 정보를 얻는 절차를 가르치므로 더 일반화된다는 것이다. 부록이 보고한 학습 경과도 이 설명과 어긋나지 않는다. ReAct와 Act는 학습 스텝과 데이터가 늘수록 대체로 나아졌지만, Standard와 CoT는 미세조정을 시작하고 얼마 지나지 않아 성능이 떨어졌다. 배치 크기는 모두 64이고, 학습 스텝은 ReAct와 Act가 두 모델에서 4,000, Standard와 CoT가 8B에서 2,000, 62B에서 1,000이다.

이 데이터 구성을 따를 때는 정답 여부만으로 궤적을 거른다는 점을 고려해야 한다. 앞의 수작업 분석에서 ReAct 정답 표본의 6%에 환각이 있었으므로, 정답 필터를 통과한 학습 데이터에도 근거가 틀린 궤적이 섞일 수 있다.

## ALFWorld와 WebShop에서 하위 목표를 붙잡는 thought

ALFWorld는 텍스트 명령으로 가상의 집 안을 돌아다니며 여섯 유형의 목표를 달성하는 게임이다. 한 과제에 50곳이 넘는 장소가 있을 수 있고, 전문가 정책도 50단계 넘게 걸릴 수 있다. 저자들은 유형마다 궤적 3개에 주석을 달고, 그중 2개를 고르는 순열로 프롬프트 6개를 만들었다. Act 프롬프트는 같은 궤적에서 thought만 뺀 것이다. BUTLER는 과제 유형마다 전문가 궤적 $10^5$개로 학습한 모방학습 에이전트다.

| 방법 | Pick | Clean | Heat | Cool | Look | Pick 2 | 전체 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Act (6개 중 최고) | 88 | 42 | 74 | 67 | 72 | **41** | 45 |
| ReAct (평균) | 65 | 39 | 83 | 76 | 55 | 24 | 57 |
| ReAct (6개 중 최고) | **92** | 58 | **96** | 86 | **78** | **41** | **71** |
| ReAct-IM (평균) | 55 | 59 | 60 | 55 | 23 | 24 | 48 |
| ReAct-IM (6개 중 최고) | 62 | **68** | 87 | 57 | 39 | 33 | 53 |
| BUTLER (8개 중 최고) | 46 | 39 | 74 | **100** | 22 | 24 | 37 |

_ALFWorld 성공률(%). 원문 Table 3에서 발췌. BUTLER는 빔 서치, 나머지는 탐욕 디코딩을 쓴다._

각 방법의 최고 시도끼리 비교하면 ReAct는 71%로 BUTLER의 37%보다 34%p 높고, Act의 45%보다도 높다. 이 71%는 프롬프트 6개 중 최고값이므로, 프롬프트를 미리 고를 수 없는 상황에서는 평균 57%를 기준으로 보는 편이 적절하다. 평균 역시 Act와 BUTLER의 최고값을 넘고, 가장 낮은 ReAct 시도도 48%였다. 여섯 번의 통제 비교에서 Act 대비 상대 향상은 33~90%, 평균 62%로 보고되었다.

모든 유형에서 앞서는 것은 아니다. Cool에서는 BUTLER가 100%로 ReAct의 최고값 86%보다 높고, Pick 2에서는 ReAct와 Act의 최고값이 41%로 같다.

부록에 실린 "깨끗한 칼을 조리대에 놓기" 궤적은 thought의 역할을 구체적으로 보여준다. Act는 칼을 집은 뒤 싱크대로 이동하지 않은 채 `clean knife 1 with sinkbasin 1`을 실행한다. 환경은 `Nothing happens.`를 돌려주고, 이후 조리대를 오가며 같은 명령을 반복한다. ReAct는 칼을 집은 직후 "이제 싱크대로 가서 씻어야 한다"는 thought를 남기고 다음 행동으로 싱크대에 간다. 완료한 하위 목표와 다음 하위 목표가 문맥에 명시되어 이동 단계가 빠지지 않는다.

WebShop은 실제 상품 118만 개와 사람이 쓴 지시문 1만 2천 개로 만든 쇼핑 환경이다. Score는 고른 상품이 원하는 속성을 충족한 비율의 평균이고, 성공률(SR)은 모든 요구를 만족한 에피소드의 비율이다.

| 방법 | Score | SR |
|---|---:|---:|
| Act | 62.3 | 30.1 |
| ReAct | **66.6** | **40.0** |
| IL | 59.9 | 29.1 |
| IL+RL | 62.4 | 28.7 |
| 전문가(사람) | 82.1 | 59.6 |

IL은 사람 궤적 1,012개로 학습한 모방학습이고, IL+RL은 학습 지시문 10,587개를 추가로 쓴다. 예시 하나를 넣은 Act가 이미 이들과 비슷하며, thought를 더하면 SR이 30.1%에서 40.0%로 오른다. 논문은 ReAct가 잡음 섞인 상품 설명과 지시문의 요구를 추론으로 연결해 관련 상품과 옵션을 더 잘 찾는다고 분석한다. 사람 전문가는 상품 탐색과 검색어 재구성을 훨씬 많이 하며, SR 59.6%로 여전히 앞선다.

## 목표만 되뇌는 ReAct-IM과 사람이 고친 thought

ReAct 이전에 폐루프로 언어모델과 환경을 연결한 가장 가까운 연구는 Inner Monologue(IM)다. 논문은 IM의 "내적 독백"이 환경 상태와 남은 목표에 대한 서술에 한정된다고 보고, 이를 모사한 ReAct-IM으로 절제 실험을 한다. 같은 궤적에 촘촘한 thought를 달되, 현재 목표의 분해와 지금 수행할 하위 목표만 적게 한다. 하위 목표가 언제 끝났는지, 다음 하위 목표가 무엇인지, 물건이 어디에 있을 법한지에 관한 thought는 빠진다.

최고 프롬프트 기준 전체 성공률은 ReAct 71%, ReAct-IM 53%다. 저자들은 ReAct-IM이 하위 목표의 완료 시점과 다음 목표를 자주 혼동했고, 상식 추론이 없어 물건의 위치를 찾는 데 어려움을 겪었다고 보고한다. 칼 과제에서는 "깨끗한 칼을 찾아야 한다"는 thought를 반복하다가 씻지 않은 칼을 조리대에 놓았고, 그 뒤로는 같은 놓기 명령만 되풀이했다. 저자들은 이 문구가 칼이 이미 깨끗하다고 모델을 오인시켰을 가능성을 든다.

여섯 유형 중 예외는 Clean이다. 최고 프롬프트 기준으로 ReAct-IM이 68%, ReAct가 58%이며 평균에서도 59% 대 39%로 ReAct-IM이 높다. 위의 칼 과제도 Clean 유형이므로, 이 궤적은 실패 방식을 보여주는 사례일 뿐 해당 유형의 전반적 우열을 대표하지 않는다. 또 ReAct-IM은 thought의 내용과 빈도를 함께 바꾼 조건이어서, 전체 격차를 내용의 차이만으로 돌리기는 어렵다.

thought가 문맥에 텍스트로 남는다는 성질은 사람의 개입 지점도 만든다. 논문 Figure 5의 ALFWorld 예에서는 사람이 17번째 행동의 thought에서 환각 문장 하나를 지우고 23번째 행동의 thought에 힌트를 더하자, 실패하던 궤적이 성공으로 바뀌었다. 행동 몇 개를 고치는 것으로는 이후 행동까지 바뀌지 않을 수 있지만, thought를 고치면 뒤따르는 결정의 근거가 바뀐다. 이는 사례 수준의 결과이며 저자들도 체계적 연구는 후속 과제로 남긴다.

## GPT-3에서의 재현과 프롬프트 길이의 벽

주 실험에 쓰인 PaLM은 논문 발표 당시 공개 모델이 아니었다. 저자들은 부록에 전체 프롬프트를 싣고 GPT-3(`text-davinci-002`, 탐욕 디코딩) 결과를 추가했다.

| ReAct 프롬프팅 | PaLM-540B | GPT-3 |
|---|---:|---:|
| HotpotQA (EM) | 29.4 | **30.8** |
| ALFWorld (성공률 %) | 70.9 | **78.4** |

HotpotQA는 검증 질문 500개를 무작위로 뽑은 부분집합의 결과이므로, 앞 표의 PaLM-540B ReAct 27.4와 직접 비교할 수 없다. ALFWorld는 134개 과제 전체에 PaLM-540B 기준 최고 프롬프트를 적용했다. 두 과제 모두 GPT-3가 높으며, 저자들은 지시 따르기 미세조정이 이유일 수 있다고 본다. ReAct의 효과가 PaLM에만 국한되지 않는다는 근거지만, 이 표에는 GPT-3의 Act나 CoT 결과가 없어 thought가 기여한 폭까지 확인해 주지는 않는다.

Act 비교군을 재현할 때는 부록의 프롬프트도 살펴야 한다. Table 7의 캡션은 thought가 없다고 설명하지만, 실린 Clean 과제 예시에는 상추를 씻은 뒤 `think:`로 시작하는 줄이 하나 남아 있다. 실험에 쓰인 프롬프트도 같았는지와 그 영향은 이 표만으로 알 수 없다.

저자들이 밝힌 주된 한계는 문맥 길이다. 행동 공간이 큰 복잡한 과제는 더 많은 예시가 필요한데, 이는 문맥 내 학습의 입력 길이 제한을 쉽게 넘는다. 미세조정이 대안으로 제시되지만 실험은 HotpotQA에 한정된 초기 결과이고, 추가 개선에는 양질의 사람 주석이 더 필요하다고 적는다. 다중 과제 학습과 강화학습 결합은 향후 방향으로 남아 있다.

행동 공간의 설계는 안전 경계이기도 하다. 논문의 실험은 위키피디아와 WebShop으로 상호작용을 제한했고, 모델이 문서를 편집하거나 실제로 상품을 살 수 없다. 외부 상태를 바꾸는 API를 연결하면 이 전제가 사라지므로, 어떤 행동을 허용할지 별도로 검토해야 한다.
