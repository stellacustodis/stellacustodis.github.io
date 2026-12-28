---
title: "[SKALA] LangChain 1일차 — 체인에서 에이전트로"
date: 2026-09-09 12:00:00 +0900
permalink: /posts/skala-langchain-day1/
categories:
  - SKALA
  - GenAI
tags: [skala, langchain, lcel, structured-output, tool-calling, agent]
description: "메시지와 프롬프트 템플릿, LCEL의 병렬 구성, Pydantic 구조화 출력, 도구 호출과 thread_id 기억을 실행 가능한 예제로 정리한다."
related: [skala-langchain-roadmap, skala-prompt-engineering, skala-ai-agent-foundations]
---

## 문자열이 아니라 메시지를 주고받는다

채팅 모델의 입력은 역할이 붙은 메시지의 목록이다.

| 메시지 | 담는 내용 |
|---|---|
| `SystemMessage` | 모델이 따를 역할과 규칙 |
| `HumanMessage` | 사용자의 입력 |
| `AIMessage` | 모델의 답변 또는 도구 호출 요청 |
| `ToolMessage` | 도구를 실행한 결과 |

모델 자체는 이전 호출을 기억하지 않는다. 대화가 이어지는 것처럼 보이는 이유는 지난 메시지를 매번 함께 보내기 때문이다. 대화가 길어질수록 입력 토큰과 비용이 늘어나는 이유도 같다.

`init_chat_model`은 제공사가 달라도 같은 방식으로 모델을 만든다. `temperature`, `timeout`, `max_tokens`를 여기서 정한다. `temperature`를 0으로 두면 답의 흔들림이 줄지만 완전히 같은 답이 보장되지는 않는다. `timeout`은 느린 응답이 서버의 요청을 계속 붙잡지 않도록 반드시 정한다.

## 프롬프트 템플릿과 LCEL

LangChain의 구성 요소는 대부분 `Runnable`이라는 같은 인터페이스를 갖는다. 그래서 `|`로 이어 붙일 수 있고, 이어 붙인 결과도 다시 `Runnable`이 된다. 이 표기를 LCEL(LangChain Expression Language)이라 부른다.

아래에서는 모델 자리에 마지막 메시지를 그대로 돌려주는 함수를 넣었다. 연결 순서만 확인하는 예제다.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

prompt = ChatPromptTemplate.from_messages([
    ("system", "한 문장으로 답한다."),
    ("human", "{topic}의 {side}을 말해 줘."),
])
echo = RunnableLambda(lambda value: value.to_messages()[-1].content)
chain = prompt | echo

view = RunnableParallel(
    good=RunnablePassthrough.assign(side=lambda _: "장점") | chain,
    bad=RunnablePassthrough.assign(side=lambda _: "단점") | chain,
    topic=lambda x: x["topic"],
)
print(view.invoke({"topic": "캐시"}))
```

```text
{'good': '캐시의 장점을 말해 줘.', 'bad': '캐시의 단점을 말해 줘.', 'topic': '캐시'}
```

- `RunnableParallel`은 같은 입력을 여러 갈래로 보내고 결과를 딕셔너리로 모은다.
- `RunnablePassthrough.assign`은 들어온 값을 유지한 채 필요한 키만 더한다.
- `RunnableLambda`는 일반 함수를 체인에 끼운다.

`echo`를 실제 모델로 바꾸면 장점과 단점을 동시에 묻게 된다. 두 호출은 서로를 기다릴 필요가 없으므로 전체 시간은 둘의 합보다 느린 쪽에 가까워진다.

같은 체인을 `invoke`, `batch`, `stream`으로 실행할 수 있고, 각각 `ainvoke`처럼 비동기 버전이 있다. 입력이 여러 개면 `batch`, 답을 기다리는 사람이 있으면 `stream`을 고른다. 스트리밍은 전체 시간을 줄이지 않는다. 첫 글자가 보일 때까지의 시간을 줄인다.

## 코드가 읽을 출력은 형식으로 받는다

"JSON으로 답해"라고 부탁하면 설명 문장이나 코드 블록 표시가 섞일 수 있다. 원하는 구조를 스키마로 정하면 모델에 형식을 전달하고 결과도 검증할 수 있다.

```python
from typing import Literal
from pydantic import BaseModel, Field, ValidationError

class Ticket(BaseModel):
    """고객 문의 분류 결과."""
    intent: Literal["complaint", "inquiry", "other"]
    order_id: str | None = Field(default=None, description="주문 번호. 없으면 null")
    summary: str = Field(max_length=80)

print(Ticket.model_validate({"intent": "inquiry", "summary": "배송일 문의"}))
try:
    Ticket.model_validate({"intent": "angry", "summary": "배송 지연"})
except ValidationError as error:
    print(error.errors()[0]["loc"], error.errors()[0]["type"])
```

```text
intent='inquiry' order_id=None summary='배송일 문의'
('intent',) literal_error
```

모델에는 `model.with_structured_output(Ticket)`으로 연결한다. 스키마를 설계할 때 두 가지가 결과를 좌우한다.

첫째, **모르는 경우를 표현할 자리**가 있어야 한다. `order_id`가 필수 문자열이면 주문 번호가 없는 문의에도 모델이 값을 지어낼 수 있다. `intent`에 `other`를 둔 이유도 같다.

둘째, 형식 검증은 내용 검증이 아니다. 스키마를 통과한 주문 번호가 실제로 존재하는지는 데이터베이스에서 확인해야 한다.

## 체인과 에이전트의 차이

체인은 실행 순서를 코드가 정한다. 에이전트는 다음에 할 일을 모델이 정한다.

| | 체인 | 에이전트 |
|---|---|---|
| 순서 | 작성할 때 정해짐 | 실행 중에 모델이 선택 |
| 호출 횟수 | 예측 가능 | 입력에 따라 다름 |
| 맞는 일 | 번역, 분류, 정해진 양식의 요약 | 어떤 조회가 필요한지 미리 알 수 없는 질문 |
| 실패를 찾는 곳 | 어느 단계인지 분명함 | 도구 선택, 인자, 결과 해석을 모두 확인 |

순서를 미리 적을 수 있다면 체인이 더 싸고 시험하기도 쉽다. 에이전트는 순서를 적을 수 없을 때 고른다.

## 도구를 가진 에이전트 실행하기

모델이 직접 함수를 실행하는 것은 아니다. 모델은 도구 이름과 인자를 담은 **요청**을 내고, 실행은 애플리케이션이 한다. 다음 예제의 `ScriptedModel`은 도구 결과가 없으면 도구를 요청하고, 있으면 답을 만드는 시험용 모델이다.

```python
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

@tool
def stock_of(sku: str) -> int:
    """상품 코드로 현재 재고 수량을 조회한다."""
    return {"A-1": 7}.get(sku, 0)

class ScriptedModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        last = messages[-1]
        if isinstance(last, ToolMessage):
            message = AIMessage(f"재고는 {last.content}개입니다.")
        elif "A-1" in last.content:
            message = AIMessage("", tool_calls=[
                {"name": "stock_of", "args": {"sku": "A-1"}, "id": "c1"}
            ])
        else:
            seen = sum(isinstance(m, HumanMessage) for m in messages)
            message = AIMessage(f"이 대화에서 받은 질문은 {seen}개입니다.")
        return ChatResult(generations=[ChatGeneration(message=message)])

agent = create_agent(ScriptedModel(), tools=[stock_of], checkpointer=InMemorySaver())

def ask(text, thread):
    result = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        {"configurable": {"thread_id": thread}},
    )
    return result["messages"]

for message in ask("A-1 재고 알려 줘", "t1"):
    calls = getattr(message, "tool_calls", None)
    print(type(message).__name__, message.content or calls[0]["args"])
print(ask("몇 번 물었지?", "t1")[-1].content)
print(ask("몇 번 물었지?", "t2")[-1].content)
```

```text
HumanMessage A-1 재고 알려 줘
AIMessage {'sku': 'A-1'}
ToolMessage 7
AIMessage 재고는 7개입니다.
이 대화에서 받은 질문은 2개입니다.
이 대화에서 받은 질문은 1개입니다.
```

앞의 네 줄이 에이전트의 한 바퀴다. 도구가 필요 없다고 판단하면 모델이 바로 답하고 루프가 끝난다.

실제 모델은 함수 본문을 보지 않고 **이름, docstring, 인자 형식**만 보고 도구를 고른다. "재고 조회"보다 "상품 코드로 현재 재고 수량을 조회한다"가 인자를 정확히 채우게 한다. 위 함수는 없는 상품에도 0을 돌려주는데, 이러면 품절과 잘못된 코드를 구분할 수 없다. 운영용 도구라면 찾지 못했다는 결과를 따로 돌려줘야 한다.

## 기억은 thread_id로 나뉜다

마지막 두 줄은 같은 질문이지만 답이 다르다. checkpointer가 대화 상태를 `thread_id`별로 저장하기 때문이다. `t1`에는 앞선 질문이 있고 `t2`는 새 대화다.

`thread_id`를 클라이언트가 보낸 값 그대로 믿으면 다른 사람의 대화를 이어 볼 수 있다. 서버는 그 대화가 로그인한 사용자의 것인지 확인해야 한다. `InMemorySaver`는 프로세스가 끝나면 사라지고 서버끼리 공유되지도 않으므로, 운영에서는 데이터베이스에 저장하는 checkpointer로 바꾼다.

에이전트의 최종 답을 `Ticket` 같은 형식으로 받으려면 `create_agent`의 `response_format`에 스키마를 넘긴다. 결과는 `structured_response` 키에 담긴다.

## 1일차에서 남는 판단 기준

- 순서를 적을 수 있으면 체인으로 만든다.
- 코드가 읽을 값은 스키마로 받고, 모르는 경우의 자리를 남긴다.
- 모델의 도구 호출은 요청이다. 인자 검증과 권한 확인은 실행하는 쪽의 일이다.
- 대화 기억은 모델이 아니라 애플리케이션이 저장한다.

---

시리즈 안내: [LangChain — 3일 학습 로드맵](/posts/skala-langchain-roadmap/)

다음 글: [2일차 — 에이전트에 정책과 기억 더하기](/posts/skala-langchain-day2/)
