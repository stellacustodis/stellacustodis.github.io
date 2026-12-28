---
title: "[SKALA] AI Agent 설계 및 구축 ⑤ — State 계약과 병렬 결과의 합류"
date: 2026-10-07 18:00:00 +0900
categories:
  - SKALA
  - GenAI
tags: [ai-agent, langgraph, state, reducer, parallel-execution]
description: "State의 부분 갱신과 reducer를 구분하고, Node·Edge·Command로 제어 흐름을 설계한다. 병렬 작업의 합류 조건과 정보 보존 범위도 함께 정리한다."
permalink: /posts/skala-ai-agent-state-parallel/
related: [skala-langchain-day3, skala-rag-pipeline-day2]
---

## 여러 단계가 같은 데이터를 다룰 때

검색 노드가 찾은 문서를 생성 노드에 넘기고, 검사 노드가 만든 판정을 다음 분기에 사용하려면 데이터의 이름과 갱신 규칙이 맞아야 한다. 병렬 작업이라면 어느 결과를 덮어쓰고 어느 결과를 모을지도 정해야 한다.

[앞 글](/posts/skala-ai-agent-middleware/)은 실행 경계에 정책과 승인을 넣는 방법을 다뤘다. 이번에는 그 경계를 연결하는 State와 제어 흐름을 살핀다. State를 모든 정보를 담는 큰 딕셔너리로만 보면 소유권과 충돌이 흐려진다. 각 노드가 읽을 키, 쓸 키, 반환할 결과부터 정하는 편이 낫다.

## State는 데이터이자 노드 간 계약이다

State에는 입력, 중간 결과, 제어 조건을 담는다. 다만 필드가 있다고 해서 모든 노드가 그 내용을 필요로 하는 것은 아니다. 검색 노드는 질문을 읽고 검색 결과를 쓰며, 생성 노드는 필요한 근거를 읽고 답변을 쓴다.

| 종류 | 필드의 예 | 갱신 기준 |
|---|---|---|
| 현재 작업 | `question`, `answer` | 현재 값을 교체 |
| 대화·작업 이력 | `messages`, `findings` | 새 항목 병합 |
| 실행 제어 | `next`, `step_count`, `status` | 분기와 종료에 사용 |
| 외부 산출물 | `report_uri`, `evidence_id` | 저장한 자료를 참조 |

`TypedDict`는 키와 값의 타입을 선언하지만 실제 값은 Python 딕셔너리다. 타입 힌트만으로 런타임의 값 검증이 생기지는 않는다. `total=False`도 필드를 선택적으로 선언하는 기능이지, 누락값을 자동으로 채우는 기능은 아니다. [Python TypedDict 문서](https://docs.python.org/3/library/typing.html#typing.TypedDict)

필수 주문 번호가 없는 입력을 거절하거나 금액 범위를 확인하려면 별도 검증이 필요하다. 구조 검증을 통과한 문장도 사실과 다를 수 있으므로 스키마 검사와 내용 평가는 구분한다.

## 부분 갱신과 reducer의 차이

노드는 보통 바뀐 키만 딕셔너리로 반환한다. `{"answer": "..."}`를 반환하면 답변을 갱신하고 다른 필드는 유지한다. 입력 State를 직접 변형하기보다 갱신값을 반환하면 각 단계의 변경을 추적하기 쉽다.

Reducer는 이전 값과 새 값을 어떻게 합칠지 정하는 함수다. 선언하지 않은 필드는 순차 실행에서 새 값으로 교체하고, 리스트 누적 필드에는 `operator.add` 같은 병합 규칙을 붙인다.

```python
import operator
from typing import Annotated, TypedDict

class TaskState(TypedDict):
    question: str
    findings: Annotated[list[str], operator.add]
```

이 상태에서 노드는 `{"findings": ["새 근거"]}`처럼 **추가분만** 반환한다. 이미 저장된 전체 리스트에 새 항목을 붙여 다시 반환하면 reducer가 기존 항목을 또 합쳐 중복이 생길 수 있다. 정수 누적 필드도 전체 횟수와 이번 증가량을 혼동하지 않아야 한다.

대화 메시지에는 `add_messages`를 사용할 수 있다. 일반적인 리스트 연결과 달리 메시지 ID를 기준으로 기존 메시지를 갱신할 수 있으므로 “언제나 뒤에 추가하는 함수”로만 이해하면 편집 동작을 놓친다. [add_messages 레퍼런스](https://reference.langchain.com/python/langgraph/graph/message/add_messages)

Reducer가 있다고 결과가 자동으로 중복 제거되거나 시간순 정렬되는 것은 아니다. 작업 ID별 최신 결과가 필요한지, 모든 시도 이력이 필요한지에 따라 병합과 보관 규칙을 달리 정해야 한다.

## Node, Edge, Command가 나누는 책임

Node는 작업을 실행하는 단위다. 검색, 모델 호출, 데이터 변환, 도구 실행을 넣을 수 있다. 하나의 에이전트가 여러 노드에 걸쳐 움직일 수도 있고, 노드 하나가 에이전트 전체를 호출할 수도 있다. 도구만 실행하는 노드에는 모델이 없어도 된다.

그러므로 Node를 결정론적이고 Agent를 확률적이라고 단순히 나누지 않는다. 노드 안에서 LLM이나 외부 API를 호출하면 출력이 달라질 수 있다. 결정론적인 라우팅은 같은 상태의 판정값을 같은 후속 경로로 연결하는 코드의 성질이다.

`add_edge`는 정해진 다음 노드를 연결한다. `add_conditional_edges`는 판정 함수를 통해 경로를 고른다. 판정값의 이름과 경로 매핑이 일치해야 하며, 재검색이나 재생성으로 돌아가는 엣지에는 종료 조건도 필요하다.

`Command`는 노드가 상태 갱신과 다음 경로를 함께 반환하게 한다. 다음은 이미 계산한 판정값을 전달하는 **노드 내부 코드 조각**이다.

```python
from typing import Literal
from langgraph.types import Command

def decide(state) -> Command[Literal["finish", "revise"]]:
    verdict = state["verdict"]
    return Command(
        update={"verdict": verdict},
        goto="finish" if verdict == "pass" else "revise",
    )
```

작업 직후 얻은 값으로 분기하거나 다른 에이전트에 제어권을 넘길 때 유용하다. 다만 `Command(goto=...)`가 기존 정적 엣지를 지우지는 않는다. 같은 노드에 정적 후속 엣지까지 두면 두 경로가 실행될 수 있다. 목적지 타입 힌트도 실제 라우팅과 맞춰야 한다. [공식 Graph API 문서](https://docs.langchain.com/oss/python/langgraph/graph-api)

## 병렬 실행은 독립 작업을 나눌 때 사용한다

같은 자료의 기술적 조건과 운영상 조건을 독립적으로 읽는다면 두 작업을 동시에 시작할 수 있다. 앞 작업의 결론이 있어야 다음 작업을 정할 수 있는 경우에는 병렬로 나눠도 의존성을 없앨 수 없다.

Fan-out은 여러 작업으로 갈라지는 단계이고, fan-in은 그 결과를 모으는 단계다. Map-reduce는 입력을 여러 조각으로 나눠 같은 처리를 적용한 뒤 결과를 집계하는 형태다. 결과를 모으는 것과 모은 근거를 해석해 최종 답을 만드는 것도 별도 작업이다.

같은 입력을 여러 독립 체인에 전달하고 결과 딕셔너리만 받는 구성에는 `RunnableParallel`도 사용할 수 있다. 단계별 상태와 재분기, 재개 조건까지 관리해야 한다면 그래프가 더 직접적인 표현이다. [RunnableParallel 레퍼런스](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableParallel)

비동기 호출에는 `await ...ainvoke(...)`를 사용한다. Jupyter처럼 현재 스레드에 이벤트 루프가 실행 중인 환경에서 다시 `asyncio.run(...)`을 호출하는 방식은 피한다. [Python asyncio 실행 문서](https://docs.python.org/3/library/asyncio-runner.html)

병렬화는 지연 시간을 줄일 여지가 있지만 모델 호출 수나 품질을 자동으로 개선하지는 않는다. 요청이 한꺼번에 몰리는 비용과 rate limit, 결과 통합 시간도 고려해야 한다.

## 같은 키를 동시에 쓴다면

LangGraph는 실행을 superstep 단위로 진행한다. 같은 단계에서 활성화된 노드들이 병렬 작업을 수행하고, 그 갱신이 다음 단계의 상태에 반영된다. 병렬 워커는 다른 워커의 아직 끝나지 않은 갱신을 실시간 공유 메모리처럼 읽는 구조가 아니다.

Reducer가 없는 하나의 필드에 같은 superstep의 여러 노드가 쓰면 마지막 결과만 남기는 방식으로 처리되지 않는다. `INVALID_CONCURRENT_GRAPH_UPDATE` 오류가 날 수 있으므로, 결과를 서로 다른 키에 쓰거나 공유 키에 병합 규칙을 둬야 한다. [공식 동시 갱신 오류 문서](https://docs.langchain.com/oss/python/langgraph/errors/INVALID_CONCURRENT_GRAPH_UPDATE)

다음은 모델 호출 없이 같은 입력을 두 관점에서 처리하는 **설명용 로컬 LangGraph 예제**다. 두 노드는 문자 수와 공백 수를 계산할 뿐이며, 결과 항목을 모아 정해진 순서로 출력한다.

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END

class Finding(TypedDict):
    task_id: str
    evidence_id: str
    note: str

class AnalysisState(TypedDict, total=False):
    source_text: str
    findings: Annotated[list[Finding], operator.add]
    report: str

def technical(state: AnalysisState):
    return {"findings": [{
        "task_id": "technical", "evidence_id": "input-1",
        "note": f"문자 수: {len(state['source_text'])}",
    }]}

def operational(state: AnalysisState):
    return {"findings": [{
        "task_id": "operational", "evidence_id": "input-1",
        "note": f"공백 수: {state['source_text'].count(' ')}",
    }]}

def merge(state: AnalysisState):
    ordered = sorted(state["findings"], key=lambda x: x["task_id"])
    return {"report": "\n".join(item["note"] for item in ordered)}

builder = StateGraph(AnalysisState)
builder.add_node("technical", technical)
builder.add_node("operational", operational)
builder.add_node("merge", merge)
builder.add_edge(START, "technical")
builder.add_edge(START, "operational")
builder.add_edge(["technical", "operational"], "merge")
builder.add_edge("merge", END)
app = builder.compile()

result = app.invoke(
    {"source_text": "근거를 확인한다", "findings": []},
    config={"max_concurrency": 2},
)
assert len(result["findings"]) == 2
assert result["report"] == "공백 수: 1\n문자 수: 8"
```

두 워커는 같은 `findings`에 각각 새 항목만 쓴다. 취합 단계에서 `task_id`로 정렬하므로 완료 순서를 보고서 순서로 사용하지 않는다. 공유 필드의 병합과 보고서의 표시 순서는 서로 다른 규칙이다.

## fan-in은 화살표보다 대기 조건이 중요하다

예제의 `add_edge(["technical", "operational"], "merge")`는 두 시작 노드가 모두 완료된 뒤 `merge`를 실행하는 연결이다. 시작 노드 목록은 각각의 엣지를 따로 추가하는 문법의 축약이 아니다. [add_edge 레퍼런스](https://reference.langchain.com/python/langgraph/graph/state/StateGraph/add_edge)

동일 길이의 분기들이 같은 superstep에 끝나면 개별 후속 엣지로도 취합 단계가 한 번 실행될 수 있다. 하지만 분기 길이가 달라지면 먼저 끝난 경로의 신호와 나중 경로의 신호가 다른 단계에 도착해 취합이 여러 번 실행될 수 있다.

목록으로 묶은 시작 노드가 조건부 분기에서 선택되지 않는 경우도 고려해야 한다. 실행되지 않을 노드까지 기다리도록 연결하면 취합 노드가 실행되지 않는다. 선택된 경로에 맞는 합류 조건을 설계해야 한다.

`defer=True`는 다른 pending task가 끝날 때까지 노드를 미루는 방법이다. 다만 해당 fan-in에 들어오는 경로뿐 아니라 그래프 전체의 대기 작업을 기준으로 하므로, 특정 분기의 대기 장치와 같은 범위라고 가정하지 않는다. [공식 분기·지연 실행 안내](https://docs.langchain.com/oss/python/langgraph/graph-api-control-flow#defer-node-execution)

## 실패 처리와 동시성 상한도 함께 둔다

같은 superstep의 한 노드가 예외로 실패하면 그 단계의 상태 갱신은 모두 반영되지 않는다. Checkpointer를 사용하면 성공한 노드의 결과를 pending writes로 보존해 재개할 때 다시 실행하지 않을 수 있다. 이것이 외부 API에서 이미 발생한 부작용까지 rollback하거나 멱등성을 보장한다는 뜻은 아니다. [공식 Checkpointers 문서](https://docs.langchain.com/oss/python/langgraph/checkpointers)

부분 성공을 허용한다면 예외를 오류 결과로 바꾸고, 어떤 작업이 실패했는지 기록한 뒤 취합할지 판단해야 한다. 필수 작업 실패와 선택 작업 실패를 구분하고, 느린 브랜치에는 시간 제한을 둔다. 반환값에 `missing`을 넣는 것만으로 이 정책이 정해지지는 않는다.

`max_concurrency`는 예제처럼 config의 최상위에 둔다. `configurable` 안의 `thread_id`와 위치가 다르다. 또한 동시 작업 수 제한은 초당 요청량이나 토큰량 제한과 같지 않다. 외부 서비스의 제한에는 별도의 호출 속도 제어가 필요할 수 있다. [공식 병렬 실행 안내](https://docs.langchain.com/oss/python/langgraph/graph-api-control-flow#run-graph-nodes-in-parallel)

## 원자료와 전달용 요약은 다른 범위로 보관한다

상위 Orchestrator는 작업 목록, 워커 결과, 완료 조건을 관리하고 워커는 자신에게 필요한 입력과 내부 진행 상태를 관리한다. Supervisor가 워커를 순차 선택하는 구성에서는 다음 담당자와 반복 횟수도 상위 제어 상태에 둔다. 전체 대화 이력을 모든 워커에 넘기는 대신, 역할별 필요한 자료와 참조를 전달하면 컨텍스트의 혼합을 줄일 수 있다.

요약을 여러 단계에서 반복하면 출처, 수치, 조건이 빠질 수 있다. 전달용 요약은 짧게 유지하더라도 최종 답을 만드는 단계가 필요한 원자료에 다시 접근할 수 있어야 한다. 큰 자료는 외부에 저장하고 State에는 식별자와 위치를 두는 방법도 있다.

여기서 모델이 만든 긴 조사 노트를 원자료와 동일하게 취급해서는 안 된다. 원출처의 내용과 위치, 그 내용을 바탕으로 만든 요약·해석, 최종 산출물을 구분한다. 보관량을 줄이는 reducer를 쓴다면 아직 필요한 근거까지 지워지는지도 확인해야 한다.

실행 기록에서도 브랜치별 시작·완료·실패를 나누어 보면 전체 지연을 만드는 작업을 찾기 쉽다. 병합 결과만 남기면 누가 어느 근거를 만들었는지와 어디서 실패했는지를 구분하기 어렵다.

---

이전 글: [④ — 실행 경계와 Middleware, 사람의 승인](/posts/skala-ai-agent-middleware/)

시리즈 안내: [AI Agent 설계 및 구축 — 학습 로드맵](/posts/skala-ai-agent-roadmap/)

다음 글: [⑥ — 평가와 실행 통제](/posts/skala-ai-agent-evaluation-harness/)
