---
title: "SGLang: Efficient Execution of Structured Language Model Programs"
seo_title: "SGLang 논문 리뷰: KV 캐시 재사용으로 LLM 프로그램 가속"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/sglang-efficient-execution-of-structured-languag/
categories:
  - AI
  - Paper Review
tags: [paper-review, llm-serving, kv-cache, radix-attention, constrained-decoding]
description: "여러 번의 LLM 호출을 엮은 프로그램을 빠르게 실행하는 SGLang을 다룬다. radix tree 기반 KV 캐시 재사용, 압축 FSM 제약 디코딩, API 추측 실행의 원리와 이득이 나는 조건을 정리한다."
related: [flashinfer-efficient-and-customizable-attention, flashattention-fast-and-memory-efficient-exact-a, self-consistency]
paper:
  authors: "Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng"
  venue: "NeurIPS 2024"
  presentation: "Poster"
  institutions: ["UC Berkeley", "Shanghai Jiao Tong University", "Stanford University", "Texas A&M University"]
  notable_authors: ["Ion Stoica", "Joseph E. Gonzalez"]
  code: "https://github.com/sgl-project/sglang"
---

SGLang은 여러 번의 LLM 호출을 제어 흐름으로 엮은 프로그램, 논문 용어로 LM 프로그램(Language Model Program)을 빠르게 실행하기 위한 시스템이다. 파이썬에 내장된 프런트엔드 언어가 호출 구조를 표현하고, 런타임은 그 구조에서 생기는 중복 계산을 RadixAttention(KV 캐시 재사용)과 압축 유한 상태 기계(compressed finite state machine, 이하 압축 FSM)로 줄인다. 논문은 Guidance, vLLM, LMQL 등 기존 시스템보다 최대 6.4배 높은 처리량을 보고하지만, 이득의 크기는 프롬프트를 얼마나 공유하는지와 출력이 얼마나 긴지에 따라 크게 달라진다.

## 요청이 끝나면 버려지는 KV 캐시, 한 토큰씩만 나아가는 JSON 디코딩

few-shot 프롬프트, 에이전트, tree-of-thought 같은 작업은 한 번의 생성으로 끝나지 않는다. 앞 호출의 결과가 다음 프롬프트에 들어가고, 같은 지시문과 예시가 여러 호출에 반복된다. 논문은 이런 LM 프로그램의 공통 성질로 제어 흐름이 섞인 다중 호출과 구조화된 입출력을 꼽는다.

vLLM, TGI, TensorRT-LLM 같은 추론 엔진은 워크로드의 구조를 직접 알지 못한 채 지연과 처리량을 최적화한다. 그만큼 범용적이지만 LM 프로그램에서는 두 가지 낭비가 생긴다.

- **프리픽스 재계산.** KV 캐시(어텐션의 key-value 중간 텐서)는 앞선 토큰에만 의존하므로 프리픽스가 같은 요청끼리 공유할 수 있다. 그런데 기존 엔진은 요청이 끝나면 캐시를 버린다. 일부 시스템이 재사용을 지원하지만 수동 설정이 필요한 경우가 많고, 동적 트리 구조 같은 패턴까지 모두 다루지는 못한다.
- **정해진 토큰의 순차 디코딩.** JSON 스키마를 강제하면 다음에 올 문자열이 하나로 정해지는 구간이 생긴다. 기존 제약 디코딩은 이 구간에서도 토큰마다 순전파를 한 번씩 수행한다.

## `fork`와 `gen`으로 쓴 에세이 평가 프로그램

SGLang 프로그램은 프롬프트 상태 `s`에 문자열과 프리미티브를 `+=`로 이어 붙이는 파이썬 함수다. 논문의 예제는 이미지에 관한 에세이를 평가한다. 먼저 `select`로 에세이가 이미지와 관련 있는지 판정하고, 관련이 있으면 프롬프트를 세 갈래로 `fork`해 `dimensions` 목록에 담긴 명료성(Clarity)·독창성(Originality)·근거(Evidence)를 병렬로 평가한다. 이후 판정을 합쳐 요약과 등급을 만들고 `regex` 인자로 JSON 형식을 강제한다.

![에세이 평가 프로그램의 SGLang 구현과 런타임 최적화 지점](/assets/img/posts/sglang-efficient-execution-of-structured-languag/figure2.png){: w="700" }
_그림 1. 다중 호출·분기·형식 제약이 한 프로그램에 함께 나타난다. 오른쪽 설명은 각 구문의 역할과 런타임 최적화가 적용되는 지점을 가리킨다 (논문 Figure 2)_

| 프리미티브 | 하는 일 |
|---|---|
| `gen` | 모델을 호출해 생성하고 결과를 지정한 이름의 변수에 저장한다. `regex`로 출력 형식을 제약할 수 있다 |
| `select` | 선택지 목록에서 확률이 가장 높은 항목을 고른다 |
| `+=`, `extend` | 프롬프트에 문자열을 덧붙인다 |
| `[변수명]` | 생성 결과를 가져온다 |
| `fork`, `join` | 프롬프트 상태를 병렬로 복제하고 다시 합친다 |
| `image`, `video` | 이미지·비디오 입력을 받는다 |

기본 실행 방식은 인터프리터다. 프롬프트마다 백그라운드 스레드의 스트림 실행기가 붙고, `extend`·`gen`·`select`는 스트림에 비동기로 제출된다. 파이썬 코드는 생성을 기다리지 않고 진행하다가 `s["related"]`처럼 결과를 읽는 지점에서만 멈춘다. 덕분에 의존성이 없는 분기는 별도의 병렬 코드 없이 동시에 실행된다. 논문은 같은 프로그램을 OpenAI API 형태의 인터페이스로 쓰면 코드 줄 수가 2.1배가 된다고 밝힌다.

LMQL과 Guidance도 프롬프트와 프리미티브를 직접 다루는 저수준 시스템이다. SGLang은 `fork`·`join`과 비디오 입력을 추가로 제공하고, 프런트엔드와 함께 설계한 자체 런타임을 둔다.

## KV 캐시를 radix tree에 남기고 잎부터 퇴거하기

RadixAttention은 요청이 끝난 뒤에도 프롬프트와 생성 결과의 KV 캐시를 보관하며, 토큰 시퀀스에서 KV 텐서로 가는 매핑을 radix tree로 관리한다. radix tree는 간선 하나에 여러 원소로 된 시퀀스를 붙일 수 있어 일반 트라이(trie)보다 공간을 적게 쓴다. 새 요청이 오면 루트부터 가장 긴 일치 프리픽스를 찾아 재사용하고 나머지만 계산한다. 일치 구간이 간선 중간에서 끝나면 노드를 쪼개 공통 부분을 공유한다.

KV 텐서는 비연속 페이지 구조에 저장되며 페이지 하나의 크기는 토큰 하나다. 노드가 임의의 토큰 위치에서 갈라질 수 있다는 점을 생각하면, 이 크기는 페이지 경계에 맞추지 않고 공유 지점을 정할 수 있는 선택으로 해석할 수 있다.

![아홉 시점에 걸친 radix tree의 삽입·분할·퇴거](/assets/img/posts/sglang-efficient-execution-of-structured-languag/figure3.png){: w="700" }
_그림 2. 두 대화 세션, few-shot 질의, self-consistency 샘플링이 하나의 트리를 공유하는 과정. 맨 윗줄은 왼쪽부터 (1)~(5) 시점이다. 초록은 새 노드, 파랑은 그 시점에 재사용된 노드, 점선 X는 퇴거된 노드다 (논문 Figure 3)_

GPU 메모리는 KV 캐시로 금방 차므로 퇴거 규칙이 필요하다.

- **가장 오래 쓰이지 않은 잎부터 지운다(LRU).** 여러 요청이 공유하는 조상 노드는 자신이 잎이 될 때까지 남는다.
- **실행 중인 요청이 쓰는 노드는 지우지 않는다.** 노드마다 참조 카운터를 두고 값이 0일 때만 퇴거를 허용한다.
- **캐시 전용 메모리를 따로 떼어 두지 않는다.** 캐시된 토큰과 실행 중인 요청이 같은 메모리 풀을 쓴다. 대기 요청이 충분히 많으면 캐시를 모두 비우고 배치를 키우는 쪽을 택한다.

프런트엔드는 `fork`를 실행할 때 공통 프리픽스를 먼저 런타임에 보내고 나머지 프롬프트를 뒤이어 보낸다. 논문이 프런트엔드 힌트(Frontend Hint)라고 부르는 이 순서 덕분에 프리픽스가 트리에 올바르게 삽입되고, 런타임의 스케줄링과 매칭도 단순해진다.

이미지 입력에는 이미지의 해시를 트리의 키로 써서, 같은 이미지에 대한 여러 질문이 이미지 토큰의 KV 캐시를 공유한다. 텐서 병렬에서는 GPU마다 분할된 KV 캐시를 갖지만 트리 연산이 동일해 추가 동기화가 필요 없다. 데이터 병렬에서는 워커가 각자의 트리를, 라우터가 전체를 추적하는 메타 트리를 관리한다. 워커의 퇴거는 큐를 거쳐 라우터가 한가할 때 반영되므로 일관성은 느슨하다. 저자들은 워커 4개와 MMLU로 시험해 선형 확장과 최적 적중률을 관찰했다고 보고한다.

이 절에 쓰인 원리는 [균형 트리와 트라이, 래딕스 트리](/posts/cs-tree-trie/)에서 다룬다.

## 긴 프리픽스를 먼저 처리하면 DFS가 된다

캐시 적중률은 전체 프롬프트 토큰 중 캐시에서 가져온 토큰의 비율이다. 대기 요청의 처리 순서가 이 값을 좌우한다. 예시 묶음이 서로 다른 두 그룹의 요청을 번갈아 처리하는데 캐시가 한쪽만 담을 수 있다면, 프리픽스를 올렸다가 지우는 일이 반복된다. SGLang은 선착순 대신 일치 프리픽스가 긴 요청부터 처리한다.

논문의 Theorem 3.1은 이 규칙의 근거다. 캐시 크기가 가장 긴 요청 이상이면, 요청들의 radix tree를 깊이 우선 탐색(DFS) 순서로 방문할 때 적중률이 최적이고, 최장 공유 프리픽스 우선 순서는 DFS 순서와 같다.

요청 집합을 $R$, 이로부터 만든 radix tree를 $T$, 간선 $e$에 해당하는 KV 캐시의 크기를 $\lvert e \rvert$, $R$ 전체의 KV 캐시 계산량을 $C$라 하자. 어떤 순서로 처리하든 각 간선은 적어도 한 번 계산해야 하므로 하한이 생긴다.

$$
C \ge \sum_{e \in \text{edges}(T)} \lvert e \rvert
$$

DFS는 이 하한에 도달한다. 간선 $e$를 처음 계산하면 이어서 $e$ 아래의 서브트리를 모두 처리하고, 그동안 $e$는 계속 적중된다. 서브트리를 벗어난 뒤에는 $e$를 다시 방문하지 않는다. 캐시 크기 조건은 여기서 쓰인다. 캐시가 루트에서 잎까지의 가장 긴 경로를 담지 못하면 서브트리를 처리하는 도중에 $e$가 퇴거될 수 있고, 그러면 각 간선을 한 번만 계산한다는 논증이 깨진다.

계산량과 적중률은 다음 식으로 이어진다. 프리필 토큰은 캐시에서 가져오거나 새로 계산하거나 둘 중 하나이므로, $C$를 토큰 수로 재면 아래와 같다.

$$
\text{hit rate}
= \frac{\sum_{r \in R} \text{number of cached prefill tokens in } r}{\sum_{r \in R} \text{number of prefill tokens in } r}
= 1 - \frac{C}{\sum_{r \in R} \text{number of prefill tokens in } r}
$$

분모는 요청이 정해지면 고정되므로 $C$를 최소화하는 것이 곧 적중률을 최대화하는 것이다. 보충 예로 이 식을 단순한 경우에 적용하면 상한의 모양이 보인다. 요청 $n$개가 길이 $p$의 프리픽스를 공유하고 각자 길이 $q$의 고유 부분을 갖는다면 최소 계산량은 $p + nq$이고, 적중률의 상한은 다음과 같다.

$$
1 - \frac{p + nq}{n(p+q)} = \frac{(n-1)\,p}{n\,(p+q)}
$$

$n$이 커지면 이 값은 $p/(p+q)$에 가까워진다. 스케줄링은 이 상한에 다가가게 할 뿐이고, 상한 자체는 프롬프트에서 공유 부분이 차지하는 비중이 정한다.

최장 공유 프리픽스 우선이 DFS와 같다는 주장은 귀납법으로 증명한다. 처음에는 캐시가 비어 있어 임의의 요청을 처리하고, 루트에서 그 노드까지의 경로가 캐시된다. 이후 방문이 DFS와 일치하는 상태에서 마지막으로 방문한 노드까지의 경로를 $P$라 하면, 미방문 노드와 방문한 노드들의 최소 공통 조상은 모두 $P$ 위에 있다. 공유 프리픽스가 가장 긴 요청은 이 조상이 가장 깊은 노드이고, 그것을 고르는 일은 DFS의 다음 걸음과 같다.

정리는 오프라인 배치에 대한 것이다. 논문은 각주에서 출력 토큰 수를 예측할 수 없어 실제로는 KV 캐시 재계산이 생길 수 있다고 밝힌다. 요청이 계속 들어오는 온라인 상황에서는 DFS 순서가 흐트러지지만, 새로 추가된 트리 부분에 대해서는 같은 규칙이 DFS를 근사한다.

이 절에 쓰인 원리는 [그래프 탐색: BFS, 다익스트라, A*, MCTS](/posts/cs-graph-search/)에서 다룬다.

### Algorithm 1을 옮길 때 지켜야 할 순서

연속 배칭(continuous batching)과 결합한 스케줄링을 파이썬 형태로 옮기면 다음과 같다. `T`는 radix tree, `P`는 메모리 풀, `B`는 실행 중인 배치, `Q`는 대기 큐다.

```python
def schedule_step(T, P, B, Q):
    requests = Q.get_all_requests()
    for req in requests:
        req.prefix_node, req.prefix_len = T.match_prefix(req.input_tokens)
    requests.sort(key=lambda r: r.prefix_len, reverse=True)  # 긴 프리픽스 우선

    available_size = T.evictable_size() + P.available_size()
    current_size, new_batch = 0, []
    for req in requests:
        if req.size() + current_size < available_size:
            new_batch.append(req)
            delta = T.increase_ref_counter(req.prefix_node)  # 퇴거 대상에서 제외
            current_size += delta
    Q.remove_requests(new_batch)
    B.merge(new_batch)

    needed_size = B.needed_size()
    success, buffer = P.alloc(needed_size)
    if not success:
        T.evict(needed_size)  # 참조 카운터가 0인 잎부터 LRU 순서로
        success, buffer = P.alloc(needed_size)
    B.run(buffer)

    finished = B.drop_finished_requests()
    for req in finished:
        T.decrease_ref_counter(req.prefix_node)
        T.insert(req)  # 생성 결과까지 트리에 남긴다
    return finished
```

참조 카운터 증가는 퇴거보다 먼저 일어나야 한다. 순서가 바뀌면 방금 매칭한 프리픽스가 같은 스텝의 `evict`에서 지워질 수 있다.

메모리 계산도 주의할 부분이다. 의사코드는 `increase_ref_counter`가 돌려주는 `delta`의 뜻을 따로 정의하지 않는다. 변수의 흐름으로 보면 이번 선택으로 더는 퇴거할 수 없게 된 크기로 읽힌다. 이렇게 해석하면 선택된 요청이 새로 계산할 토큰의 메모리는 `current_size`에 별도로 더해야 과다 할당을 피할 수 있다. 퇴거 후의 두 번째 `alloc`마저 실패하는 경우의 처리도 구현에서 정해야 한다.

## 정해진 JSON 문자열을 한 번의 순전파로 넘기는 압축 FSM

정규식 제약 디코딩은 정규식을 FSM으로 바꾸고, 현재 상태에서 허용되지 않는 토큰의 확률을 0으로 만든다. 출력이 `{"summary": "`로 시작해야 한다면 각 위치에서 유효한 다음 토큰은 하나뿐인데도, 일반 FSM 방식은 토큰 수만큼 순전파를 반복한다. 일반적인 디코딩이 순차적인 까닭은 다음 입력이 직전 출력에 달려 있기 때문이다. 문자열이 이미 정해진 구간에는 이런 의존성이 없으므로 여러 토큰을 한 번의 순전파에 넣을 수 있다.

![일반 FSM과 압축 FSM의 디코딩 과정 비교](/assets/img/posts/sglang-efficient-execution-of-structured-languag/figure4.png){: w="800" }
_그림 3. 같은 문자열을 일반 FSM은 토큰마다, 압축 FSM은 간선 하나로 처리한다. 파란 사각형은 FSM 상태, 노란 사각형은 토큰, 초록 육각형은 LLM 디코딩이며 밑줄은 공백을 뜻한다 (논문 Figure 4)_

논문은 압축 대상을 두 정의로 정한다.

- **단일 전이 간선(singular transition edge):** 출발 노드의 후속 노드가 하나뿐이고, 간선이 허용하는 문자·문자열도 하나뿐인 간선.
- **압축 간선(compressed edge):** 연속한 간선 $(e_0, e_1, \ldots, e_k)$에서 $e_1, \ldots, e_k$가 모두 단일 전이 간선일 때 이들을 합친 간선. 텍스트는 각 간선의 텍스트를 이어 붙인 것이다.

첫 간선 $e_0$에는 조건이 없다. 여러 선택지 중 하나로 들어가는 간선이라도, 일단 선택된 뒤의 경로가 하나로 정해져 있으면 함께 묶을 수 있다. 정의를 반복문으로 풀면 다음과 같다.

```python
def compress_edge(e0):
    text, node = e0.text, e0.dst
    # is_singular: 후속 노드가 하나이고 허용 문자도 하나인가
    while is_singular(node) and not node.is_final:
        nxt = node.only_edge()
        text += nxt.text
        node = nxt.dst
    return text, node
```

`not node.is_final`은 논문의 두 조건에 없는 보충이다. `ab?`처럼 `a`에서 끝낼 수도 있는 정규식은 `a` 다음 노드의 나가는 간선이 하나뿐이지만, 이를 합치면 그 자리에서 끝내는 선택지가 사라진다.

### 문자로 만든 FSM을 토큰으로 되돌리기

FSM은 구성을 단순하게 하려고 토큰이 아닌 문자 단위로 만든다. 모델은 토큰을 다루므로 압축 간선의 문자열을 다시 토큰으로 바꿔야 하는데, 아무렇게나 자르면 모델이 의도와 다르게 해석할 수 있다. 논문의 예에서 `{"summary": "`는 토크나이저 기준으로 `{"`, `summary`, `":`, `_"`로 나뉘어야 하며 `summa`와 `ry`처럼 쪼개면 안 된다. SGLang은 이전 텍스트 전체와 압축 간선의 텍스트를 합쳐 원래 토크나이저로 다시 토큰화한다.

```text
1. 토큰을 생성해 문자열로 바꾼다
2. 현재 상태에서 그 문자열로 시작하는 간선을 찾아 이동한다
3. 압축 간선이면 남은 문자열을 출력에 바로 붙인다 (Jump Forward)
4. 이전 텍스트와 압축 간선 텍스트를 합쳐 다시 토큰화한다
5. 새로 확정된 토큰들을 다음 순전파에서 함께 처리한다
```

논문은 재토큰화의 오버헤드가 작다고 설명한다. 다만 KV 캐시는 앞선 토큰에 의존하므로, 재토큰화로 기존 토큰의 경계가 바뀌면 그 지점부터의 캐시는 그대로 쓸 수 없다는 점을 구현에서 고려해야 한다.

JSON 디코딩 벤치마크에서 압축 FSM은 처리량을 1.6배로 높였다. 이 결과에는 FSM 전처리를 한 번만 하고 배치 전체에서 재사용한다는 조건이 붙는다. 요청마다 전처리를 다시 하면 처리량이 2.4배 낮아진다.

## `stop`을 무시하고 더 받아 두는 API 추측 실행

GPT-4처럼 API로만 접근하는 모델에서는 KV 캐시나 디코더를 고칠 수 없다. 대신 SGLang은 호출 횟수를 줄인다. 다음 패턴을 그대로 실행하면 `gen` 두 개가 API 호출 두 번이 되고, `context`의 입력 토큰 요금도 두 번 낸다.

```python
s += context + "name:" + gen("name", stop="\n") + "job:" + gen("job", stop="\n")
```

추측 실행(speculative execution)은 첫 호출에서 `stop` 조건을 무시하고 몇 토큰을 더 생성하게 한다. 인터프리터는 초과분을 보관했다가 뒤따르는 `"job:"` 템플릿 및 `gen`과 맞춰 보고, 일치하면 재사용한다. 모델이 템플릿의 형식을 따라야 이득이 생기므로 프롬프트 설계에 의존한다. 위키피디아 페이지에서 필드 세 개를 추출하는 GPT-3.5 실험에서는 few-shot 프롬프트로 높은 일치 정확도를 얻었고, 입력 토큰 비용이 약 3분의 1로 줄었다(원문 표현은 about threefold).

## 짧은 출력에서 커지고 긴 대화에서 사라지는 이득

기본 실험은 Llama-7B를 A10G(24GB) 한 장에서 float16으로 실행한다. 비교 대상은 vLLM v0.2.5, llama.cpp 백엔드의 Guidance v0.1.8, Hugging Face Transformers 백엔드의 LMQL v0.7.3이다. 처리량은 충분히 큰 배치에서 초당 완료한 프로그램 수로, 지연은 배칭 없이 프로그램을 하나씩 실행한 평균으로 측정한다. 이 조건에서 SGLang은 처리량을 최대 6.4배 높이고 지연을 최대 3.7배 줄였다.

작업별 편차는 이 최대 배율만으로 드러나지 않는다. 논문 Figure 5의 정규화 처리량에서 HellaSwag의 vLLM 막대는 바닥에 가깝지만, 출력이 긴 멀티턴 대화에서는 SGLang과 vLLM의 막대 높이가 거의 같다. HellaSwag의 막대 차이는 본문이 밝힌 최대 배율보다도 커 보이는데, 논문은 6.4배가 어느 작업과 비교 대상에서 나온 값인지 특정하지 않는다.

작업마다 이득의 출처도 다르다.

| 작업 | 논문이 설명하는 이득의 출처 |
|---|---|
| MMLU (5-shot) | few-shot 예시의 KV 캐시 재사용 |
| HellaSwag (20-shot) | few-shot 예시와 선택지들이 공유하는 질문까지 두 단계로 공유 |
| ReAct, generative agents | 에이전트 템플릿과 이전 호출의 캐시 재사용 |
| Tree-of-thought, skeleton-of-thought | 프로그램 내부 호출의 병렬화와 캐시 재사용 |
| JSON 디코딩 | 압축 FSM을 통한 다중 토큰 디코딩 |
| 멀티턴 대화 | 대화 기록의 캐시 재사용 |
| DSPy RAG 파이프라인 | 공통 컨텍스트 예시의 캐시 재사용 |

캐시 재사용은 두 경로로 작용한다. 프리필 계산이 줄어 첫 토큰 지연이 짧아지고, 공유한 만큼 메모리가 남아 배치를 키울 수 있다. 논문은 재사용이 주로 프리픽스 처리 시간을 줄인다고 설명한다. 그래서 멀티턴 대화에서 출력이 4~8토큰이면 이득이 뚜렷하지만, 256~512토큰이면 디코딩 시간이 지배적이고 세션 간 공유도 적어 속도 향상이 거의 없다.

이 벤치마크들의 캐시 적중률은 50%에서 99% 사이이며, 캐시 인지 스케줄링은 평균적으로 최적 적중률의 96%에 도달했다. A10G 8장의 Mixtral-8x7B와 A100G(80GB) 4장의 Llama-2-70B에서도 텐서 병렬로 비슷한 경향을 보였다.

멀티모달 모델에서는 비교 대상이 달라진다. 다른 시스템의 지원이 부족해 모델 저자의 Hugging Face Transformers 구현을 기준으로 삼았으므로, 아래 차이를 vLLM 대비 이득처럼 읽어서는 안 된다.

| 구현 | LLaVA-v1.5-7B (이미지) | LLaVA-NeXT-34B (비디오) |
|---|---:|---:|
| 모델 저자의 원 구현 | 0.18 image/s | 0.02 frame/s |
| SGLang | 1.15 image/s | 0.10 frame/s |

이미지 벤치마크인 llava-bench-in-the-wild에는 같은 이미지에 대한 질문이 여러 개 있어 이미지 토큰의 캐시가 재사용된다.

실서비스 수치도 있다. Chatbot Arena에 배포하고 한 달 뒤 관찰한 적중률은 LLaVA-Next-34B에서 52.4%, Vicuna-33B에서 74.1%였다. 공통 시스템 메시지, 자주 재사용되는 예시 이미지, 대화 기록에서 적중이 나왔고, Vicuna-33B의 첫 토큰 지연은 평균 1.7배 단축됐다. 일부 모델은 트래픽이 적어 워커를 하나씩만 두었다고 하므로, 여러 워커로 요청이 흩어지는 상황의 적중률로 일반화하기는 어렵다.

## 트리 구조, 스케줄링, `fork` 힌트를 하나씩 껐을 때

적중률의 영향은 tree-of-thought 벤치마크에서 매칭된 토큰을 일부러 일부 무효화해 측정했다. 적중률이 높을수록 배치 크기와 처리량이 커지고 첫 토큰 지연과 전체 지연이 줄었다.

![캐시 적중률과 성능의 관계 및 RadixAttention 구성 요소별 제거 실험](/assets/img/posts/sglang-efficient-execution-of-structured-languag/figure8.png){: w="700" }
_그림 4. (a)(b)는 적중률에 따른 배치 크기·처리량·지연, (c)는 구성 요소를 하나씩 뺀 정규화 처리량이다. 맨 위의 표는 앞 절에서 정리한 멀티모달 비교(Table 2)다 (논문 Figure 8)_

구성 요소 제거 실험은 캐시 자체, 트리 구조(단순 테이블 캐시로 대체), 캐시 인지 스케줄링(선착순 또는 무작위로 대체), 프런트엔드 병렬성, 프런트엔드 힌트를 각각 뺀다. 논문은 최고 성능을 내려면 모든 요소가 필요하다고 결론짓는다. 런타임의 캐시를 그대로 두더라도 인터프리터의 병렬성과 힌트를 끄면 성능이 떨어진다는 결과는 프런트엔드와 런타임을 함께 설계한 근거가 된다. 요소별 효과의 크기는 작업에 따라 다르다. (c)의 MMLU에서는 캐시나 트리 구조를 뺄 때 처리량이 크게 떨어지지만, 스케줄링·병렬성·힌트를 뺀 막대는 전체 최적화와 거의 같은 높이다.

재사용 기회가 없을 때의 비용은 작다. ShareGPT 요청 100개를 처리하는 74.3초 중 RadixAttention 자료구조 관리에 쓴 시간은 0.2초로, 논문은 이를 0.3% 미만의 오버헤드로 제시한다. 기본으로 켜 두어도 된다는 주장은 이 측정에 기반한다.

## 굶는 요청과 왜곡되는 등급 확률

**스케줄링의 공정성.** 긴 프리픽스를 우선하는 탐욕적 규칙은 처리량에 유리하지만, 공유 부분이 짧은 요청이 계속 밀리는 기아(starvation)를 일으킬 수 있다. 저자들은 공정 스케줄링과의 결합을 향후 과제로 남겼다. 지연 상한이 중요한 서비스라면 적중률과 별개로 대기 시간을 관리해야 한다.

**제약 디코딩의 확률.** 압축 FSM은 형식을 보장하지만 모델이 의도한 선택까지 보장하지는 않는다. 논문은 등급 정규식을 `Excellent|Above Average|Fair|Below Average`로 바꾼 예를 든다. 모델이 선택지의 범위를 모르는 채 `A`를 내면 압축 전이를 따라 `Above Average`로 이어져 등급의 의미가 달라질 수 있다. 선택지별 확률을 정확히 구하려면 그 선택지로 이어지는 모든 토큰 시퀀스의 확률을 더해야 하고, 이는 디코딩을 복잡하게 한다. 선택지나 정규식을 프롬프트에 미리 적는 방법은 완화책일 뿐 근본 해결은 아니라고 저자들은 밝힌다.

**데이터 병렬의 지역성.** 같은 프리픽스의 요청을 한 워커에 모으면 적중률이 오르지만 부하를 고르게 나누기 어렵다. 이 절충을 최적화하는 스케줄링 정책도 후속 연구로 남아 있다.

**컴파일러 모드.** 프로그램을 계산 그래프로 추적해 실행하는 모드는 데이터에 의존하는 제어 흐름이 있는 프로그램을 지원하지 않는다. 앞의 에세이 평가 예제처럼 생성 결과로 분기하는 코드가 여기에 해당한다. 저자들은 GPT-4로 프롬프트의 상수 부분을 앞으로 옮겨 공유 프리픽스를 늘리는 실험도 했다. 시험 템플릿 15개 중 12개에서 의미를 유지한 채 재배열에 성공했고, 공유 가능한 프리픽스는 평균 60토큰 늘었다. 원래 계산을 엄밀히 보존하지 않는 공격적인 최적화이며, 실패한 경우에는 의미가 바뀌는데도 상수를 모두 앞에 배치했다.

비교 시점도 결과의 범위를 정한다. 논문은 RadixAttention이 vLLM 최신 버전에 실험적 선택 기능으로 일부 통합되었기 때문에 그 이전 버전과 비교했다고 밝힌다. 따라서 vLLM 대비 결과는 이 통합이 이루어지기 전의 v0.2.5를 기준으로 읽어야 한다. 그 밖에 KV 캐시를 DRAM·디스크 계층까지 확장하는 것과 의미가 비슷한 프리픽스를 매칭하는 것이 향후 과제로 제시된다.

이 절에 쓰인 원리는 [스케줄링과 대기열](/posts/cs-scheduling/)에서 다룬다.
