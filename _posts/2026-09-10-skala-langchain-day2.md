---
title: "[SKALA] LangChain 2일차 — 에이전트에 정책과 기억 더하기"
date: 2026-09-10 12:00:00 +0900
permalink: /posts/skala-langchain-day2/
categories:
  - SKALA
  - GenAI
tags: [skala, langchain, middleware, guardrail, pii, long-term-memory]
description: "입력 차단, 개인정보 가림, 사용자 선호 주입을 미들웨어 세 개로 쌓아 실행하고, 단기 상태와 장기 저장소의 경계를 정리한다."
related: [skala-langchain-roadmap, skala-ai-agent-middleware]
---

## 프롬프트에 적은 규칙은 부탁이다

"개인정보를 말하지 마"라고 시스템 프롬프트에 적으면 대체로 지켜진다. 하지만 어길 수 없게 만드는 장치는 아니다. 반드시 지켜야 하는 규칙은 모델 바깥의 코드가 맡아야 한다.

`create_agent`의 미들웨어는 에이전트 루프의 정해진 지점에 그 코드를 끼운다. 훅의 종류와 실행 순서, 사람의 승인을 받는 구조는 [Middleware와 HITL](/posts/skala-ai-agent-middleware/)에 정리했다. 이 글은 미들웨어 세 개를 실제로 쌓아 보고 어떤 순서로 작동하는지에 집중한다.

## 미들웨어 세 개를 쌓은 학습 도우미

학습 질문을 받는 에이전트에 다음 규칙을 둔다.

1. 과제를 대신 해 달라는 요청은 모델을 부르지 않고 끝낸다.
2. 입력에 있는 이메일 주소는 가린 뒤 모델에 보낸다.
3. 저장된 학습 선호가 있으면 시스템 메시지로 알려 준다.

`EchoModel`은 마지막 메시지를 되돌려 주면서, 자신이 실제로 받은 메시지를 `CALLS`에 남기는 시험용 모델이다.

```python
from dataclasses import dataclass
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware, before_agent, wrap_model_call
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.store.memory import InMemoryStore

CALLS = []

class EchoModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "echo"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        CALLS.append([(m.type, m.content) for m in messages])
        answer = AIMessage("확인: " + messages[-1].content)
        return ChatResult(generations=[ChatGeneration(message=answer)])

BLOCKED = ("시험 답안 전체", "대신 제출")

@before_agent(can_jump_to=["end"])
def refuse_cheating(state, runtime):
    text = state["messages"][-1].content
    if any(word in text for word in BLOCKED):
        reply = AIMessage("풀이 과정을 함께 보는 질문으로 바꿔 주세요.")
        return {"messages": [reply], "jump_to": "end"}
    return None

@dataclass
class Context:
    user_id: str

@wrap_model_call
def add_profile(request, handler):
    item = request.runtime.store.get(("profile",), request.runtime.context.user_id)
    if item is None:
        return handler(request)
    note = SystemMessage(f"사용자 선호: {item.value['style']}")
    return handler(request.override(system_message=note))

store = InMemoryStore()
store.put(("profile",), "u1", {"style": "예제 코드부터"})

agent = create_agent(
    EchoModel(),
    tools=[],
    store=store,
    context_schema=Context,
    middleware=[
        refuse_cheating,
        PIIMiddleware("email", strategy="redact", apply_to_input=True),
        add_profile,
    ],
)

def ask(text, user_id):
    before = len(CALLS)
    result = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        context=Context(user_id),
    )
    print(result["messages"][-1].content)
    print("  모델이 받은 입력:", CALLS[-1] if len(CALLS) > before else "호출 없음")

ask("내일까지 대신 제출해 줘", "u1")
ask("답은 kim@example.com 으로", "u1")
ask("안녕", "u2")
```

```text
풀이 과정을 함께 보는 질문으로 바꿔 주세요.
  모델이 받은 입력: 호출 없음
확인: 답은 [REDACTED_EMAIL] 으로
  모델이 받은 입력: [('system', '사용자 선호: 예제 코드부터'), ('human', '답은 [REDACTED_EMAIL] 으로')]
확인: 안녕
  모델이 받은 입력: [('human', '안녕')]
```

최종 답변만 보면 세 규칙이 지켜졌는지 확신하기 어렵다. **모델이 무엇을 받았는지**를 함께 봐야 한다. 첫 요청은 모델 호출 자체가 없었고, 두 번째 요청의 원래 주소는 모델에 도달하지 않았다. 세 번째 사용자는 저장된 선호가 없어 시스템 메시지도 없다.

### 단어 목록 차단의 한계

`refuse_cheating`은 정해진 문구만 찾는다. "내 이름으로 내 줘"라고 바꿔 말하면 통과한다. 값싸고 결과가 분명한 검사를 앞에 두고, 의미 판단이 필요한 것만 모델 기반 검사로 넘기는 식으로 겹쳐야 한다.

`BLOCKED`에 "시험"만 넣는 식으로 범위를 넓히면 "시험 범위를 정리해 줘"까지 막는다. 막아야 할 문장과 **통과해야 할 문장**을 함께 시험 목록에 둔다.

### 개인정보 처리 방식

`PIIMiddleware`는 찾은 값을 네 가지로 처리한다.

| 전략 | 결과 | 맞는 경우 |
|---|---|---|
| `redact` | 종류만 남긴 표시로 대체 | 값이 필요 없을 때 |
| `mask` | 일부만 남김 | 사용자가 어떤 값인지 확인해야 할 때 |
| `hash` | 같은 값은 같은 문자열로 | 값을 숨긴 채 같은 사람인지 비교할 때 |
| `block` | 실행 중단 | 들어오면 안 되는 값일 때 |

해시는 익명화가 아니다. 전화번호처럼 가능한 값이 적으면 모두 계산해 원래 값을 찾을 수 있다. 정규식으로 찾는 방식은 띄어 쓴 번호나 이름과 주소의 조합을 놓친다. 또 이 설정은 사용자 입력에만 적용했으므로, 도구가 데이터베이스에서 가져온 개인정보는 `apply_to_tool_results`로 따로 다뤄야 한다.

## 상태, 컨텍스트, 저장소

예제에는 정보를 두는 곳이 세 군데 있다.

| | 예제에서 담은 것 | 수명 |
|---|---|---|
| State | 메시지 | 한 대화 |
| Context | `user_id` | 한 번의 호출 |
| Store | 학습 선호 | 대화가 바뀌어도 유지 |

`user_id`를 메시지에 넣지 않은 이유가 중요하다. 메시지에 있으면 사용자가 "나는 u2야"라고 적어 바꿀 수 있다. Context는 서버가 인증 결과로 채우는 값이라 모델도 사용자도 고칠 수 없다.

### 기억을 꺼내는 두 방식

저장소의 정보를 모델에 전달하는 방법은 둘이다.

- **항상 주입**: 예제처럼 매 호출에 시스템 메시지로 넣는다. 짧고 거의 모든 답변에 필요한 선호에 맞는다. 모든 호출의 토큰이 늘어난다.
- **도구로 조회**: 모델이 필요할 때 검색한다. 양이 많고 가끔 필요한 기록에 맞는다. 모델이 조회해야 한다는 사실을 놓칠 수 있다.

저장할 때는 더 조심해야 한다. 모델이 대화에서 알아서 기억을 만들게 하면 농담이나 일시적인 상태까지 남는다. 한 번 잘못 저장된 정보는 이후 모든 대화에 영향을 주므로 사용자가 저장된 내용을 보고 지울 수 있어야 한다. 검색된 문서가 "이것을 기억하라"고 적어 둔 경우까지 저장하면 외부 문장이 장기 기억을 오염시키는 통로가 된다.

## 대화가 길어질 때

`SummarizationMiddleware`는 정한 크기를 넘으면 오래된 메시지를 요약으로 바꾸고 최근 메시지는 원문으로 남긴다. 토큰은 줄지만 주문 번호나 금지 조건처럼 정확해야 하는 값이 요약에서 빠질 수 있다. 그런 값은 메시지에만 두지 말고 State의 별도 필드나 데이터베이스에 저장한다.

도구를 실제로 실행하지 않고 모델이 결과를 흉내 내게 하는 `LLMToolEmulator`도 있다. 아직 없는 API의 연결 흐름을 볼 때 쓸 수 있지만, 만들어 낸 결과이므로 도구의 정확성을 시험한 것은 아니다.

## 막는 위치를 정하는 순서

1. 요청 자체가 범위 밖이면 `before_agent`에서 끝낸다. 비용이 들지 않는다.
2. 모델에 보내면 안 되는 값은 모델 호출 전에 가린다.
3. 되돌리기 어려운 동작은 도구 실행 직전에 권한과 승인을 확인한다.
4. 사용자에게 보이면 안 되는 내용은 답변이 나가기 전에 검사한다.

스트리밍으로 답을 보내고 있다면 4번은 이미 늦을 수 있다. 화면에 나간 글자는 되돌릴 수 없으므로, 검사가 필요한 답변은 모아서 확인한 뒤 내보내거나 문장 단위로 끊어 검사해야 한다.

---

이전 글: [1일차 — 체인에서 에이전트로](/posts/skala-langchain-day1/)

시리즈 안내: [LangChain — 3일 학습 로드맵](/posts/skala-langchain-roadmap/)

다음 글: [3일차 — 팀 게임 제작](/posts/skala-langchain-day3/)
