---
title: "AI 엔지니어를 위한 CS 로드맵"
date: 2026-12-28 05:00:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, learning-roadmap, operating-system, computer-architecture, distributed-systems, llm-serving]
description: "논문 리뷰와 실습 글에 나오는 컴퓨터구조, 운영체제, 네트워크, 알고리즘, 분산시스템을 24편으로 나누고 선행 관계와 논문별 읽는 순서를 정리한다."
permalink: /posts/cs-roadmap/
---

vLLM은 KV 캐시를 페이지처럼 나누고, FlashAttention은 캐시 타일링으로 HBM 왕복을 줄이고, ZeRO는 all-reduce의 통신량으로 설계를 설명한다. 이런 논문은 모델의 수식을 다 알아도 운영체제나 컴퓨터구조를 모르면 핵심 문장에서 막힌다. 이 로드맵은 논문 리뷰와 실습 글에 나오는 CS 개념을 24편으로 나누고, 무엇을 먼저 읽어야 하는지 정리한다.

프로그래밍 언어 하나를 다룰 수 있다고 가정하고, 개념의 정의는 처음부터 설명한다. 글마다 손으로 따라가는 추적이나 비용 계산이 있고, Python, C, Java 예제가 하나씩 있다. 세 예제는 같은 코드를 번역한 것이 아니다. 각 언어에서 잘 드러나는 다른 면을 하나씩 보여 준다.

## 읽는 방법

처음부터 끝까지 읽을 필요는 없다. 상황에 따라 세 가지 방법이 있다.

- **읽을 논문이 정해져 있으면** [논문에서 거꾸로 찾기](#논문에서-거꾸로-찾기)에서 그 논문의 줄만 따라간다.
- **한 분야를 익히려면** 아래 묶음 표를 위에서부터 읽는다. 같은 묶음에서는 위의 글이 먼저다.
- **개념 하나가 막히면** 그 글로 바로 가고, 모르는 부분이 나올 때 "먼저 읽을 글"로 돌아간다.

선행 글 없이 시작할 수 있는 글은 5편이다. [메모리 계층](/posts/cs-memory-hierarchy/), [부동소수점](/posts/cs-floating-point/), [프로세스](/posts/cs-process-thread/), [TCP](/posts/cs-tcp/), [복잡도](/posts/cs-complexity/). 다른 글은 모두 이 5편 가운데 하나 이상에서 출발한다.

## 컴퓨터구조

계산보다 데이터 이동이 느리다는 사실에서 출발한다. FlashAttention, QServe처럼 연산량이 아니라 메모리 접근을 줄이는 논문의 근거가 이 묶음에 있다.

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [메모리 계층과 지역성](/posts/cs-memory-hierarchy/) | 없음 | 캐시 미스를 순회 순서별로 세고 타일링이 줄이는 데이터 이동을 계산한다 |
| [부동소수점과 양자화](/posts/cs-floating-point/) | 없음 | 반올림 간격과 정수 양자화의 오차 상한을 유도한다 |
| [파이프라인과 분기 예측, SIMD](/posts/cs-pipeline-simd/) | [메모리 계층](/posts/cs-memory-hierarchy/) | 분기 예측 실패와 의존성 사슬, 벡터 레인의 비용을 사이클로 센다 |
| [GPU 실행 모델과 메모리 대역폭](/posts/cs-gpu-execution/) | [파이프라인·SIMD](/posts/cs-pipeline-simd/), [부동소수점](/posts/cs-floating-point/) | 워프와 루프라인으로 prefill과 decode의 병목이 다른 이유를 보인다 |

## 운영체제

LLM 서빙 논문은 운영체제의 용어를 자주 빌린다. 페이지, 블록 테이블, 선점, 대기열의 원래 뜻을 먼저 알면 무엇을 그대로 가져왔고 무엇이 다른지 구분할 수 있다.

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [프로세스와 스레드, 컨텍스트 스위치](/posts/cs-process-thread/) | 없음 | fork와 컨텍스트 스위치, GIL을 거쳐 DataLoader가 프로세스를 쓰는 이유를 설명한다 |
| [동기화와 교착상태](/posts/cs-synchronization/) | [프로세스](/posts/cs-process-thread/) | 실행 순서를 모두 세어 경쟁 상태를 찾고 교착상태의 네 조건을 따진다 |
| [가상 메모리와 페이징](/posts/cs-virtual-memory/) | [메모리 계층](/posts/cs-memory-hierarchy/), [프로세스](/posts/cs-process-thread/) | 페이지 테이블과 TLB, 페이지 폴트를 따라가고 vLLM의 블록 테이블과 비교한다 |
| [스케줄링과 대기열](/posts/cs-scheduling/) | [프로세스](/posts/cs-process-thread/) | 리틀의 법칙과 M/M/1을 유도하고 연속 배치와 선점을 같은 틀로 본다 |
| [페이지 캐시와 비동기 I/O](/posts/cs-io-async/) | [가상 메모리](/posts/cs-virtual-memory/), [프로세스](/posts/cs-process-thread/) | 페이지 캐시와 fsync, epoll과 io_uring의 차이를 비용으로 비교한다 |

## 네트워크

요청이 모델에 닿기 전과 토큰이 화면에 닿기까지의 시간을 다룬다. 분산학습의 통신도 TCP의 대역폭 지연 곱에서 출발하면 이해하기 쉽다.

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [TCP의 신뢰성과 혼잡 제어](/posts/cs-tcp/) | 없음 | 순서번호와 ACK의 동작, 혼잡 창이 정하는 처리량 상한을 계산한다 |
| [HTTP와 TLS의 연결 비용, 토큰 스트리밍](/posts/cs-http-tls/) | [TCP](/posts/cs-tcp/) | 연결 비용을 왕복 횟수로 세고 토큰 스트리밍이 늦어지는 지점을 찾는다 |

## 자료구조와 알고리즘

복잡도를 먼저 읽으면 나머지는 필요한 순서로 골라도 된다. 그래프 탐색만 힙을 먼저 읽어야 한다.

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [복잡도와 분할 상환 분석](/posts/cs-complexity/) | 없음 | 분할 상환과 비교 정렬의 하한을 증명하고 어텐션의 비용을 센다 |
| [해시 테이블과 블룸 필터, LSH](/posts/cs-hash-table/) | [복잡도](/posts/cs-complexity/) | 탐사 횟수와 블룸 필터의 최적 해시 수, SimHash의 충돌 확률을 유도한다 |
| [균형 트리와 트라이, 래딕스 트리](/posts/cs-tree-trie/) | [복잡도](/posts/cs-complexity/) | 균형 트리의 높이를 유도하고 래딕스 트리가 KV 캐시를 재사용하는 과정을 따라간다 |
| [힙과 top-k 선택](/posts/cs-heap-topk/) | [복잡도](/posts/cs-complexity/) | 힙과 quickselect를 비교하고 top-k 샘플링과 결과 병합에 적용한다 |
| [그래프 탐색: BFS, 다익스트라, A*, MCTS](/posts/cs-graph-search/) | [힙](/posts/cs-heap-topk/) | BFS와 다익스트라, A*, MCTS가 각각 무엇을 보장하는지 유도한다 |
| [동적 계획법과 빔 서치](/posts/cs-dynamic-programming/) | [복잡도](/posts/cs-complexity/) | 편집 거리와 비터비를 유도하고 빔 서치가 최적해를 놓치는 예를 계산한다 |

## 데이터베이스와 분산시스템

네 글이 한 줄로 이어진다. 한 컴퓨터의 저장 구조에서 동시 접근, 여러 컴퓨터의 복제, 합의로 넓혀 간다.

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [B+Tree와 LSM 트리](/posts/cs-storage-index/) | [메모리 계층](/posts/cs-memory-hierarchy/), [트리](/posts/cs-tree-trie/) | B+Tree의 높이와 LSM 트리의 세 가지 증폭을 페이지 수로 센다 |
| [트랜잭션 격리 수준과 MVCC](/posts/cs-transaction-mvcc/) | [동기화](/posts/cs-synchronization/), [저장 인덱스](/posts/cs-storage-index/) | 이상 현상을 충돌 그래프로 따지고 행 버전의 가시성 규칙을 추적한다 |
| [샤딩과 복제, 일관성](/posts/cs-replication-sharding/) | [해시](/posts/cs-hash-table/), [MVCC](/posts/cs-transaction-mvcc/) | 안정 해시의 이동량과 정족수 조건, 꼬리 지연을 계산한다 |
| [분산 합의와 Raft](/posts/cs-consensus-raft/) | [샤딩·복제](/posts/cs-replication-sharding/), [TCP](/posts/cs-tcp/) | 임기와 과반수로 로그가 하나로 맞춰지는 이유를 증명한다 |

## AI 시스템

앞 묶음의 개념이 합쳐지는 곳이다. 세 글은 서로 다른 길로 들어가며, 집합통신만 자동미분을 먼저 읽어야 한다.

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [자동미분과 활성값 체크포인팅](/posts/cs-autodiff/) | [복잡도](/posts/cs-complexity/) | 역방향 미분을 손으로 추적하고 체크포인팅의 메모리와 재계산을 센다 |
| [집합통신과 분산학습](/posts/cs-collective-communication/) | [TCP](/posts/cs-tcp/), [GPU](/posts/cs-gpu-execution/), [자동미분](/posts/cs-autodiff/) | 링 all-reduce의 비용과 병렬화 방식별 통신량을 유도한다 |
| [근사 최근접 탐색: HNSW, IVF, PQ](/posts/cs-ann-search/) | [해시](/posts/cs-hash-table/), [그래프 탐색](/posts/cs-graph-search/), [힙](/posts/cs-heap-topk/) | IVF의 nprobe, PQ의 거리표, HNSW의 ef가 재현율과 비용을 바꾸는 원리를 유도한다 |

## 논문에서 거꾸로 찾기

각 줄은 왼쪽부터 읽는 순서다. 오른쪽으로 갈수록 논문의 내용에 가까워지고, 앞의 글은 뒤의 글을 읽는 데 필요한 준비다. 이미 아는 주제는 건너뛰면 된다.

- [FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/): [메모리 계층](/posts/cs-memory-hierarchy/) → [파이프라인·SIMD](/posts/cs-pipeline-simd/) → [부동소수점](/posts/cs-floating-point/) → [GPU](/posts/cs-gpu-execution/) → [복잡도](/posts/cs-complexity/) → [자동미분](/posts/cs-autodiff/)
- [FlashAttention-4](/posts/flashattention-4-algorithm-and-kernel-pipelining/): [메모리 계층](/posts/cs-memory-hierarchy/) → [파이프라인·SIMD](/posts/cs-pipeline-simd/) → [부동소수점](/posts/cs-floating-point/) → [GPU](/posts/cs-gpu-execution/)
- [QServe](/posts/qserve-w4a8kv4-quantization-and-system-co-design/): [메모리 계층](/posts/cs-memory-hierarchy/) → [파이프라인·SIMD](/posts/cs-pipeline-simd/) → [부동소수점](/posts/cs-floating-point/) → [GPU](/posts/cs-gpu-execution/)
- [QLoRA](/posts/qlora-efficient-finetuning-of-quantized-llms/): [부동소수점](/posts/cs-floating-point/) → [메모리 계층](/posts/cs-memory-hierarchy/) → [프로세스](/posts/cs-process-thread/) → [가상 메모리](/posts/cs-virtual-memory/)
- [COAT](/posts/coat-compressing-optimizer-states-and-activation/): [부동소수점](/posts/cs-floating-point/) → [복잡도](/posts/cs-complexity/) → [자동미분](/posts/cs-autodiff/)
- [vLLM의 PagedAttention](/posts/efficient-memory-management-for-large-language-m/): [메모리 계층](/posts/cs-memory-hierarchy/) → [프로세스](/posts/cs-process-thread/) → [가상 메모리](/posts/cs-virtual-memory/) → [스케줄링](/posts/cs-scheduling/)
- [MemGPT](/posts/memgpt-towards-llms-as-operating-systems/): [메모리 계층](/posts/cs-memory-hierarchy/) → [프로세스](/posts/cs-process-thread/) → [가상 메모리](/posts/cs-virtual-memory/)
- [SGLang](/posts/sglang-efficient-execution-of-structured-languag/): [복잡도](/posts/cs-complexity/) → [트리](/posts/cs-tree-trie/) → [프로세스](/posts/cs-process-thread/) → [스케줄링](/posts/cs-scheduling/)
- [FlashInfer](/posts/flashinfer-efficient-and-customizable-attention/): [메모리 계층](/posts/cs-memory-hierarchy/) → [파이프라인·SIMD](/posts/cs-pipeline-simd/) → [부동소수점](/posts/cs-floating-point/) → [GPU](/posts/cs-gpu-execution/) → [프로세스](/posts/cs-process-thread/) → [스케줄링](/posts/cs-scheduling/)
- [ZeRO](/posts/zero-memory-optimizations-toward-training-trilli/): [TCP](/posts/cs-tcp/) → [메모리 계층](/posts/cs-memory-hierarchy/) → [파이프라인·SIMD](/posts/cs-pipeline-simd/) → [부동소수점](/posts/cs-floating-point/) → [GPU](/posts/cs-gpu-execution/) → [복잡도](/posts/cs-complexity/) → [자동미분](/posts/cs-autodiff/) → [집합통신](/posts/cs-collective-communication/)
- [Megatron-LM](/posts/megatron-lm-training-multi-billion-parameter-lan/): [TCP](/posts/cs-tcp/) → [메모리 계층](/posts/cs-memory-hierarchy/) → [파이프라인·SIMD](/posts/cs-pipeline-simd/) → [부동소수점](/posts/cs-floating-point/) → [GPU](/posts/cs-gpu-execution/) → [복잡도](/posts/cs-complexity/) → [자동미분](/posts/cs-autodiff/) → [집합통신](/posts/cs-collective-communication/)
- [벡터 데이터베이스 서베이](/posts/comprehensive-survey-vector-database/): [복잡도](/posts/cs-complexity/) → [해시](/posts/cs-hash-table/) → [힙](/posts/cs-heap-topk/) → [그래프 탐색](/posts/cs-graph-search/) → [근사 최근접 탐색](/posts/cs-ann-search/)
- [TigerVector](/posts/tigervector/): [복잡도](/posts/cs-complexity/) → [해시](/posts/cs-hash-table/) → [힙](/posts/cs-heap-topk/) → [그래프 탐색](/posts/cs-graph-search/) → [근사 최근접 탐색](/posts/cs-ann-search/) → [프로세스](/posts/cs-process-thread/) → [동기화](/posts/cs-synchronization/) → [메모리 계층](/posts/cs-memory-hierarchy/) → [트리](/posts/cs-tree-trie/) → [저장 인덱스](/posts/cs-storage-index/) → [MVCC](/posts/cs-transaction-mvcc/)
- [벡터 DB 확장의 역설](/posts/vector-database-scaling-paradox/): [복잡도](/posts/cs-complexity/) → [해시](/posts/cs-hash-table/) → [힙](/posts/cs-heap-topk/) → [그래프 탐색](/posts/cs-graph-search/) → [근사 최근접 탐색](/posts/cs-ann-search/) → [프로세스](/posts/cs-process-thread/) → [동기화](/posts/cs-synchronization/) → [메모리 계층](/posts/cs-memory-hierarchy/) → [트리](/posts/cs-tree-trie/) → [저장 인덱스](/posts/cs-storage-index/) → [MVCC](/posts/cs-transaction-mvcc/) → [샤딩·복제](/posts/cs-replication-sharding/)
- [Tree of Thoughts](/posts/tree-of-thoughts-deliberate-problem-solving-with/): [복잡도](/posts/cs-complexity/) → [힙](/posts/cs-heap-topk/) → [그래프 탐색](/posts/cs-graph-search/)
- [MuZero](/posts/mastering-atari-go-chess-and-shogi-by-planning-w/): [복잡도](/posts/cs-complexity/) → [힙](/posts/cs-heap-topk/) → [그래프 탐색](/posts/cs-graph-search/)

## 실습 글에서 거꾸로 찾기

SKALA 글은 도구를 쓰는 방법과 실습 결과를 다룬다. 그 아래에서 무슨 일이 일어나는지 궁금할 때는 다음 순서로 읽는다.

- [Java 1일차의 스레드와 공유 상태](/posts/skala-java-springboot-day1/): [프로세스](/posts/cs-process-thread/) → [동기화](/posts/cs-synchronization/)
- [스마트 데이터 3일차의 인덱스와 잠금](/posts/skala-smart-data-day3/): [메모리 계층](/posts/cs-memory-hierarchy/) → [복잡도](/posts/cs-complexity/) → [트리](/posts/cs-tree-trie/) → [저장 인덱스](/posts/cs-storage-index/) → [프로세스](/posts/cs-process-thread/) → [동기화](/posts/cs-synchronization/) → [MVCC](/posts/cs-transaction-mvcc/)
- [쿠버네티스 4장의 etcd](/posts/skala-kubernetes-ch04-cluster-internals/): [복잡도](/posts/cs-complexity/) → [해시](/posts/cs-hash-table/) → [프로세스](/posts/cs-process-thread/) → [동기화](/posts/cs-synchronization/) → [메모리 계층](/posts/cs-memory-hierarchy/) → [트리](/posts/cs-tree-trie/) → [저장 인덱스](/posts/cs-storage-index/) → [MVCC](/posts/cs-transaction-mvcc/) → [샤딩·복제](/posts/cs-replication-sharding/) → [TCP](/posts/cs-tcp/) → [Raft](/posts/cs-consensus-raft/)
- [쿠버네티스 11장의 Ingress](/posts/skala-kubernetes-ch11-ingress/): [TCP](/posts/cs-tcp/) → [HTTP·TLS](/posts/cs-http-tls/)

예제의 실행 시간은 글에 적은 측정 환경에서 나온 값이다. 다른 컴퓨터에서는 숫자가 달라지므로 어느 쪽이 빠른지와 그 이유를 중심으로 읽는 편이 좋다. GPU를 다룬 글의 숫자는 측정값이 아니라 가정한 장치로 계산한 값이거나 논문에서 인용한 값이다.
