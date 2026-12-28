---
title: "[SKALA] AI Agent 설계 및 구축 ④ — 실행 경계와 Middleware, 사람의 승인"
date: 2026-10-07 18:00:00 +0900
categories:
  - SKALA
  - GenAI
tags: [ai-agent, langchain, middleware, human-in-the-loop, checkpoint]
description: "create_agent의 표준 실행 루프에 정책과 컨텍스트를 적용하는 위치를 구분하고, 사람의 승인과 체크포인트를 이용한 중단·재개를 정리한다."
permalink: /posts/skala-ai-agent-middleware/
related: [skala-langchain-day3, skala-rag-pipeline-day1]
---

## 계획을 실행하는 단계에는 별도의 통제가 필요하다

에이전트가 어떤 도구를 선택했는지와 그 도구를 실행해도 되는지는 다른 판단이다. 주문 조회가 필요한 상황을 모델이 알아냈더라도, 다른 사용자의 주문을 조회할 권한까지 생기지는 않는다. 환불을 제안하는 일과 실제로 결제를 취소하는 일도 분리해야 한다.

[앞 글](/posts/skala-ai-agent-workflow/)에서는 작업을 어떤 순서와 협업 구조로 나눌지 살폈다. 이번에는 그 구조가 실행될 때 개입할 위치를 정리한다. 모델 호출 전에는 어떤 정보를 보여 줄지 정하고, 도구 실행 전에는 권한과 인자를 검사하며, 필요한 작업은 사람의 결정까지 기다린다.

## create_agent와 직접 설계하는 그래프

LangChain의 `create_agent`는 모델과 도구를 연결한 표준 에이전트 루프를 구성한다. 모델이 도구 호출을 요청하면 도구를 실행하고, 결과를 모델에 전달해 다음 행동이나 답변을 얻는다. 이 실행 기반은 LangGraph다. [공식 Agents 문서](https://docs.langchain.com/oss/python/langchain/agents)

```text
사용자 입력 → 모델 호출 → 도구 호출 요청이 있는가?
                          ├─ 있음 → 도구 실행 → 결과 전달 → 모델 호출
                          └─ 없음 → 답변 반환
```

모델이나 도구를 연결할 때마다 이 루프를 처음부터 작성할 필요는 없다. 표준 루프 안에서 입력 점검, 호출 제한, 응답 처리만 바꾸면 되는 경우에는 Middleware가 적합하다.

반대로 여러 워커의 실행 결과를 모으거나, 재검토와 재검색의 조건을 별도로 두거나, 단계별 상태를 세밀하게 나누려면 LangGraph의 노드와 엣지를 직접 구성한다. 선택 기준은 기능 이름보다 필요한 제어 흐름의 복잡도다.

다음은 미리 정의한 모델과 도구를 연결하는 **설정 부분 예시**다. `chat_model`, `lookup_order`, `request_refund`의 정의와 인증 처리까지 포함한 완성 프로그램은 아니다.

```python
from langchain.agents import create_agent

agent = create_agent(
    model=chat_model,
    tools=[lookup_order, request_refund],
    middleware=policy_middleware,
)
```

## State, Runtime context, 실행 설정을 구분한다

`State`는 진행하면서 달라지는 작업 데이터다. 대화 메시지, 검색 결과, 중간 답변, 검사 결과 등이 들어간다. `Runtime`은 노드와 미들웨어가 실행 중 필요한 정보에 접근하는 객체이며, 그중 `context`로 사용자 식별 정보나 DB 연결 같은 호출 단위의 의존성을 전달할 수 있다. [공식 Runtime 문서](https://docs.langchain.com/oss/python/langchain/runtime)

| 구분 | 담을 내용 | 사용 목적 |
|---|---|---|
| State | 메시지, 중간 결과, 검사 상태 | 단계 간 결과 전달과 갱신 |
| Runtime context | 사용자 정보, 역할, 서비스 의존성 | 실행 시 필요한 조건 주입 |
| 호출 config | `thread_id`, 실행 제한, 추적 설정 | 실행 식별과 런타임 제어 |

셋을 모두 대화 메시지에 넣으면 모델에게 필요하지 않은 정보까지 노출하고, 정책 데이터와 작업 결과의 수명도 섞이기 쉽다. 역할과 권한은 서비스가 확인한 값을 전달해야 한다. 사용자가 프롬프트에 “관리자다”라고 적은 내용은 인증 결과를 대체하지 않는다.

체크포인트가 State를 저장한다고 해서 DB 연결 객체나 Runtime context까지 같은 방식으로 복원된다고 가정해서도 안 된다. 재개하는 서비스는 해당 실행에 필요한 의존성과 권한 조건을 다시 제공해야 한다.

## Middleware는 어느 경계에 개입하는가

훅(hook)은 루프의 정해진 위치에서 실행할 함수다. 작업 결과를 읽고 State의 일부를 갱신하는 방식과, 실제 호출을 감싸 호출 여부를 통제하는 방식을 구분한다.

| 경계 | 훅 | 역할의 예 |
|---|---|---|
| 실행 시작·완료 | `before_agent`, `after_agent` | 초기 점검, 결과 정리 |
| 매 모델 호출 전·후 | `before_model`, `after_model` | 메시지 조정, 응답 검사 |
| 모델 호출 자체 | `wrap_model_call` | 재시도, 캐시, 대체 모델 |
| 도구 호출 자체 | `wrap_tool_call` | 실행 권한, 오류 처리 |

Node-style 훅은 State 갱신을 반환한다. Wrap-style 훅은 전달받은 `handler`를 호출할지, 몇 번 호출할지 제어한다. `dynamic_prompt`는 호출 컨텍스트에 따라 시스템 프롬프트를 만드는 편의 기능이다. [공식 Custom middleware 문서](https://docs.langchain.com/oss/python/langchain/middleware/custom)

예를 들어 실패 후 같은 요청을 다시 시도하려면 호출 전체를 감싸야 한다. 응답이 돌아온 뒤 로그만 남기는 함수로는 이미 실패한 호출을 다시 실행할 수 없다. 반대로 단순한 메시지 개수 기록을 위해 모델 호출 전체를 새로 작성할 필요도 없다.

단일 훅만 필요하면 데코레이터로 정의하고, 여러 훅이 같은 설정과 상태를 공유하면 클래스로 묶을 수 있다. `before_agent`는 호출마다 시작 경계에 실행되므로 대화 전체의 최초 한 번과 구분한다. 이어지는 대화에서 현재 입력을 검사할 때도 최초 메시지만 계속 읽지 않도록 해야 한다.

여러 미들웨어를 겹치면 순서도 의미를 가진다. `before_*`는 등록 순서, `after_*`는 역순으로 실행되고, `wrap_*`는 바깥 함수가 안쪽 호출을 감싸는 형태다. 원문을 기록한 뒤 가리는지, 가린 값만 기록하는지에 따라 로그에 남는 정보가 달라진다.

## 기본 미들웨어를 고를 때의 조건

| 관리 대상 | 기본 미들웨어 | 적용할 조건 |
|---|---|---|
| 대화 이력 | `SummarizationMiddleware` | 긴 이력을 요약할 시점 |
| 민감정보 | `PIIMiddleware` | 탐지 대상과 차단·가림 방식 |
| 호출 횟수 | `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware` | 실행·대화 단위의 호출 상한 |
| 호출 실패 | `ModelRetryMiddleware`, `ToolRetryMiddleware` | 재시도 대상과 횟수 |
| 모델 대체 | `ModelFallbackMiddleware` | 주 모델 실패 시 사용할 대체 모델 |

이 기능들은 같은 문제를 해결하지 않는다. 적용할 조건과 처리 방식을 각각 정해야 한다. [공식 기본 미들웨어 안내](https://docs.langchain.com/oss/python/langchain/middleware/built-in)

요약은 컨텍스트 크기를 줄이는 대신 세부 정보가 빠질 수 있다. 호출 수를 제한해도 호출당 입력이 크면 토큰 비용이 높을 수 있다. 도구 재시도를 켜도 인증 실패나 잘못된 인자가 자연스럽게 고쳐지는 것은 아니다.

따라서 먼저 제한할 대상을 정해야 한다. 한 번의 실행에서 허용할 호출 수, 같은 대화 전체에서 허용할 호출 수, 토큰 예산, 벽시계 시간은 서로 다른 조건이다. 시간 초과와 비용 초과의 처리도 서비스 정책에 맞춰야 한다.

응답 검사에서 차단 메시지를 추가했다는 이유만으로 원래 도구 호출이 자동으로 취소된다고 가정하지 않는다. 실행을 멈출 목적이라면 종료 분기나 도구 실행 경계까지 통제해야 한다.

## 사람의 승인도 실행 상태의 일부다

Human-in-the-loop(HITL)는 모델이 선택한 행동을 실행하기 전에 사람이 검토하도록 하는 구조다. `HumanInTheLoopMiddleware`는 대상 도구를 지정하고, 승인(`approve`)·인자 편집(`edit`)·거부(`reject`) 결정을 받아 실행을 이어 간다. 사용자에게 되묻는 도구라면 실행을 건너뛰고 사람의 답을 도구 결과로 돌려주는 응답(`respond`)도 쓸 수 있다. 이를 위해 checkpointer와 같은 실행을 식별할 `thread_id`가 필요하다. [공식 HITL 문서](https://docs.langchain.com/oss/python/langchain/human-in-the-loop)

```text
모델의 도구 호출 요청 → 승인 대상인지 검사
                        ├─ 대상 아님 → 도구 실행
                        └─ 대상임 → 상태 저장 → 사람의 결정 대기
                                                ├─ 승인 → 요청대로 실행
                                                ├─ 편집 → 수정한 요청 실행
                                                ├─ 거부 → 실행하지 않고 피드백
                                                └─ 응답 → 실행하지 않고 사람의 답을 결과로 전달
```

거부는 해당 도구를 실행하지 않는 결정이다. 이전 단계의 DB 변경을 되돌리는 rollback이나 에이전트 전체 종료까지 자동으로 뜻하지는 않는다. 보상 작업이 필요한 워크플로우라면 별도의 처리 경로를 설계해야 한다.

검토 화면에는 도구 이름만 보여 주어서는 부족하다. 대상 주문, 금액, 수신자처럼 실제로 바뀔 정보를 함께 제시해야 한다. 한 응답이 여러 도구를 요청했다면 각 행동의 결정도 대응시켜야 한다. 편집된 인자는 실행 전에 스키마와 권한을 다시 확인한다.

## 중단과 재개를 작은 그래프로 보기

다음은 모델이나 외부 API를 호출하지 않는 **설명용 LangGraph 예제**다. 보고서 미리보기 작업을 승인할지 묻고, 승인되면 로컬 문자열만 반환한다. `interrupt`를 이용한 기본 흐름이며, 위의 HITL 미들웨어를 직접 사용한 코드는 아니다.

```python
from typing import TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt

class ReviewState(TypedDict, total=False):
    operation: str
    approved: bool
    preview: str

def review(state: ReviewState):
    decision = interrupt({"operation": state["operation"]})
    if not isinstance(decision, bool):
        raise ValueError("승인 여부는 bool이어야 합니다")
    return {"approved": decision}

def route(state: ReviewState):
    return "preview" if state["approved"] else "end"

def preview(state: ReviewState):
    return {"preview": f"미리보기 준비: {state['operation']}"}

builder = StateGraph(ReviewState)
builder.add_node("review", review)
builder.add_node("preview", preview)
builder.add_edge(START, "review")
builder.add_conditional_edges(
    "review", route, {"preview": "preview", "end": END}
)
builder.add_edge("preview", END)
app = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "review-example"}}

pending = app.invoke({"operation": "보고서 미리보기"}, config=config)
assert pending["__interrupt__"]

resumed = app.invoke(Command(resume=True), config=config)
assert resumed["approved"] is True
assert resumed["preview"] == "미리보기 준비: 보고서 미리보기"
```

최초 호출은 승인 대기에서 멈추고, 같은 `thread_id`로 `Command(resume=...)`를 전달하면 결정을 받아 이어 간다. 새 ID를 쓰면 기존 대기 상태가 아닌 다른 실행을 가리킨다. [공식 Interrupts 문서](https://docs.langchain.com/oss/python/langgraph/interrupts)

중단 지점의 노드는 재개할 때 처음부터 다시 실행된다. 그러므로 `interrupt` 앞에 결제나 이메일 전송을 넣으면 중복 실행 위험이 있다. 위 예제의 승인 노드에는 그런 부작용이 없다. 실제 서비스는 외부 작업을 분리하고 재실행에도 중복 처리되지 않도록 설계해야 한다.

또한 `InMemorySaver`는 프로세스 메모리에 저장한다. 서버가 재시작된 뒤에도 승인 대기를 이어 가야 한다면 영속적인 checkpointer가 필요하다. Checkpoint는 실행 복원에 쓰이고, 여러 대화에서 공유할 장기 정보는 별도 store의 범위다. [공식 Persistence 문서](https://docs.langchain.com/oss/python/langgraph/persistence)

## 통제할 위치가 먼저다

도구 선택을 모델에게 맡겨도 실행 권한까지 맡길 필요는 없다. 현재 사용자와 작업의 조건은 Runtime context로 전달하고, 실행 중 결과는 State로 관리하며, 실제 호출 경계에는 검사와 승인 절차를 둔다.

다음 글에서는 여러 노드가 State를 어떻게 갱신하는지, 병렬 결과를 어느 시점에 모아야 하는지 살핀다. 정책을 넣을 위치를 정했다면 그다음은 데이터와 실행 순서가 어긋나지 않게 연결하는 일이다.

---

이전 글: [③ — 작업 흐름과 협업 구조](/posts/skala-ai-agent-workflow/)

시리즈 안내: [AI Agent 설계 및 구축 — 학습 로드맵](/posts/skala-ai-agent-roadmap/)

다음 글: [⑤ — State와 병렬 실행](/posts/skala-ai-agent-state-parallel/)
