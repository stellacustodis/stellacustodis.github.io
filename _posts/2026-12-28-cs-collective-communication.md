---
title: "집합통신과 분산학습"
date: 2026-12-28 05:23:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, distributed-training, collective-communication, all-reduce, zero]
description: "all-reduce의 비용을 α-β 모형으로 유도하고 링의 단계 추적, 대역폭 하한, 병렬화 방식별 통신량, ZeRO 메모리, 느린 작업자의 영향을 계산한다."
permalink: /posts/cs-collective-communication/
math: true
---

120억 파라미터 모델은 16비트로 저장해도 약 24GB라서 16GB V100 한 장에 들어가지 않는다. [Zero-Shot Text-to-Image Generation](/posts/zero-shot-text-to-image-generation/)은 파라미터 배열을 머신 안의 GPU 8개에 나눠 저장하고, 필요한 블록을 all-gather로 모으고, 기울기를 reduce-scatter로 나눠 갖는다. 머신 사이에서는 all-reduce로 기울기를 평균하는데, 이 구간의 대역폭이 낮아 학습의 주된 병목이 되었다.

세 연산은 모두 여러 프로세스가 함께 참여하는 통신이다. 어떤 연산이 몇 바이트를 몇 번에 나눠 보내는지 셀 수 있으면, 병목이 어디에 생기는지와 병렬화 방식을 바꿨을 때 무엇이 달라지는지를 실행 전에 추정할 수 있다.

## 점대점 메시지와 집합통신의 약속

점대점(point-to-point) 통신은 한 프로세스가 보내고 다른 한 프로세스가 받는 통신이다. **집합통신(collective communication)** 은 그룹의 모든 프로세스가 같은 연산을 함께 호출하고, 끝났을 때 각자가 무엇을 갖는지를 약속하는 통신이다. 프로세스 $p$개에 0부터 순번(rank)을 붙이면 주요 연산은 다음과 같다.

| 연산 | 시작할 때 | 끝났을 때 |
|---|---|---|
| broadcast | 순번 r이 x를 가짐 | 모두 x를 가짐 |
| reduce | 순번 i가 벡터 x_i를 가짐 | 순번 r이 합을 가짐 |
| all-reduce | 순번 i가 벡터 x_i를 가짐 | 모두 합을 가짐 |
| reduce-scatter | 순번 i가 벡터 x_i를 가짐 | 각자 합의 블록 하나를 가짐 |
| all-gather | 각자 블록 하나를 가짐 | 모두 전체 블록을 가짐 |
| all-to-all | 순번 i가 상대별 블록 p개를 가짐 | 순번 j가 자기 앞으로 온 블록 p개를 가짐 |
| barrier | 각자 도착 시점이 다름 | 모두 도착한 뒤에야 통과함 |

표가 정하는 것은 결과뿐이다. 어떤 순서로 누구에게 보내는지는 알고리즘의 몫이고, 비용은 거기서 갈린다. all-reduce는 reduce 뒤에 broadcast를 붙여도 되고, reduce-scatter 뒤에 all-gather를 붙여도 된다. 뒤에서 보듯 두 방법은 큰 메시지에서 비용이 크게 다르다.

정확성 조건도 있다. 그룹의 모든 프로세스가 같은 집합통신을 같은 순서로 호출해야 한다. 한쪽은 텐서 A의 all-reduce를, 다른 쪽은 텐서 B의 all-reduce를 먼저 부르면 서로 오지 않는 상대를 기다리거나 엉뚱한 값을 더한다.

점대점으로 직접 구현할 때도 순서가 문제다. 링 모양으로 늘어선 프로세스가 전부 `send`부터 부르고, 그 `send`가 상대의 `recv`를 기다리는 방식이면 [교착상태](/posts/cs-synchronization/)가 된다. 작은 메시지를 내부 버퍼에 담아 두고 바로 반환하는 구현에서는 이 코드가 통과하다가, 메시지가 커지면 멈출 수 있다.

## α-β 모형으로 트리와 재귀 배가 계산하기

$m$바이트 메시지 하나를 보내는 시간을 두 항으로 쓴다.

$$
T(m) = \alpha + m\beta
$$

$\alpha$는 메시지마다 드는 고정 비용이다. 소프트웨어 처리와 전파 지연이 들어간다. $\beta$는 바이트당 시간으로, 대역폭의 역수다. 받은 값을 더하는 비용까지 세려면 바이트당 $\gamma$를 추가한다. 여기에 두 가지를 가정한다.

- 프로세스는 한 번에 메시지 하나를 보내면서 동시에 하나를 받을 수 있다.
- 서로 다른 쌍의 통신은 서로를 늦추지 않는다.

그러면 여러 쌍이 동시에 통신하는 한 단계의 시간은 그 단계에서 가장 큰 메시지가 정한다. 이 글의 계산에서는 $\alpha$를 10µs, 대역폭을 10GB/s로 가정한다. $\beta$는 바이트당 0.1ns이고, 두 항이 같아지는 크기는 $\alpha/\beta$ = 100KB다. 이보다 훨씬 작은 메시지는 횟수를, 훨씬 큰 메시지는 바이트 수를 줄여야 빨라진다.

### 이항 트리

broadcast를 순번 0이 차례로 보내는 방식으로 하면 $p-1$단계가 든다. 받은 프로세스도 다음 단계부터 보내는 쪽에 참여하면, 데이터를 가진 프로세스 수가 단계마다 1, 2, 4로 두 배가 된다. 따라서 $\lceil \log_2 p \rceil$단계면 끝나고, 매 단계 전체 벡터 $n$바이트가 움직인다. reduce는 같은 트리를 거꾸로 올라가며 더한다. 둘을 이은 all-reduce의 비용은 다음과 같다.

$$
T_{\text{tree}} = 2\lceil \log_2 p \rceil(\alpha + n\beta)
  + \lceil \log_2 p \rceil\, n\gamma
$$

### 재귀 배가

트리에서는 합을 뿌리에 모았다가 다시 내려보낸다. 재귀 배가(recursive doubling)는 모으는 동안 결과를 모두에게 퍼뜨린다. $p$가 2의 거듭제곱일 때 단계 $r$에서 순번 $i$는 이진수의 $r$번째 비트만 다른 상대와 현재 합을 교환한다. 아래의 집합은 각 프로세스가 가진 합에 누구의 값이 들어 있는지를 뜻한다.

```text
             P0         P1         P2         P3
시작         {0}        {1}        {2}        {3}
거리 1 교환  {0,1}      {0,1}      {2,3}      {2,3}
거리 2 교환  {0,1,2,3}  {0,1,2,3}  {0,1,2,3}  {0,1,2,3}
```

교환하는 두 집합은 겹치지 않으므로 같은 값을 두 번 더하지 않는다. 집합의 크기가 단계마다 두 배가 되어 $\log_2 p$단계에 끝난다.

$$
T_{\text{rd}} = \log_2 p\,(\alpha + n\beta + n\gamma)
$$

단계 수는 트리의 절반이지만, 여전히 매 단계 전체 벡터를 보낸다.

### 반으로 줄였다가 다시 늘리기

큰 벡터에서는 $n$ 앞의 $\log_2 p$를 없애야 한다. 먼저 상대와 벡터를 절반씩 나눠 맡고, 자기가 맡지 않을 절반만 보낸다. 다음 단계에서는 남은 절반을 다시 반으로 나눈다. 이것이 재귀 반감(recursive halving)으로 하는 reduce-scatter이고, 보내는 양은 등비급수의 합이다.

$$
\frac{n}{2} + \frac{n}{4} + \cdots + \frac{n}{p}
  = \frac{p-1}{p}\,n
$$

그 뒤 재귀 배가 all-gather로 블록을 모으면 같은 크기의 메시지가 역순으로 나타난다. 두 단계를 합친 비용은 다음과 같다.

$$
T_{\text{hd}} = 2\log_2 p\,\alpha
  + \frac{2(p-1)}{p}\,n\beta + \frac{p-1}{p}\,n\gamma
$$

Thakur 등은 이런 비용 모형을 바탕으로 MPICH의 집합통신이 메시지 크기와 프로세스 수에 따라 다른 알고리즘을 고르게 했다.

## 네 프로세스로 따라가는 링 all-reduce

링 알고리즘에서는 순번 $i$가 오른쪽 이웃 $(i+1) \bmod p$에게만 보내고 왼쪽 이웃에게서만 받는다. 벡터를 $p$개 블록으로 나누고 두 단계를 거친다.

- reduce-scatter: 단계 $s$에서 순번 $i$는 블록 $(i-s) \bmod p$를 보낸다. 받은 쪽은 같은 번호의 자기 블록에 더한다.
- all-gather: 단계 $s$에서 순번 $i$는 블록 $(i+1-s) \bmod p$를 보낸다. 받은 쪽은 같은 번호의 자기 블록을 덮어쓴다.

$p=4$이고 블록 하나가 숫자 하나인 경우를 따라가 보자. 순번 $i$의 초기 벡터를 (1, 2, 3, 4)에 $10^i$를 곱한 값으로 두면, 어느 자릿수가 채워졌는지로 누구의 값이 더해졌는지 알 수 있다. 네 프로세스의 값이 모두 더해진 블록에는 `*`를 붙였다.

| 단계 | P0 | P1 | P2 | P3 |
|---|---|---|---|---|
| 시작 | `1 2 3 4` | `10 20 30 40` | `100 200 300 400` | `1000 2000 3000 4000` |
| reduce-scatter 0 | `1 2 3 4004` | `11 20 30 40` | `100 220 300 400` | `1000 2000 3300 4000` |
| reduce-scatter 1 | `1 2 3303 4004` | `11 20 30 4044` | `111 220 300 400` | `1000 2220 3300 4000` |
| reduce-scatter 2 | `1 2222* 3303 4004` | `11 20 3333* 4044` | `111 220 300 4444*` | `1111* 2220 3300 4000` |
| all-gather 0 | `1111* 2222* 3303 4004` | `11 2222* 3333* 4044` | `111 220 3333* 4444*` | `1111* 2220 3300 4444*` |
| all-gather 1 | `1111* 2222* 3303 4444*` | `1111* 2222* 3333* 4044` | `111 2222* 3333* 4444*` | `1111* 2220 3333* 4444*` |
| all-gather 2 | `1111* 2222* 3333* 4444*` | `1111* 2222* 3333* 4444*` | `1111* 2222* 3333* 4444*` | `1111* 2222* 3333* 4444*` |

블록 0만 보면 P0의 1이 P1에서 11, P2에서 111, P3에서 1111이 된다. 부분합이 링을 따라 이동하며 $p-1$번 더해진 것이다. 다른 블록도 출발점만 다르고 똑같이 움직인다. 그래서 매 단계 모든 링크가 서로 다른 블록을 하나씩 나르고, 노는 링크가 없다.

reduce-scatter가 끝나면 순번 $i$는 블록 $(i+1) \bmod p$의 완성된 합을 갖는다. all-gather는 이 블록을 $p-1$번 전달한다. 단계는 모두 $2(p-1)$개이고 단계마다 $n/p$바이트를 보내므로 비용은 다음과 같다.

$$
T_{\text{ring}} = 2(p-1)\alpha
  + \frac{2(p-1)}{p}\,n\beta + \frac{p-1}{p}\,n\gamma
$$

다음 Python 프로그램은 위 표의 P0 열을 재현한 뒤, 프로세스 8개에서 링과 재귀 배가를 실제로 단계별로 진행하며 시간을 누적해 닫힌 식과 비교한다. 덧셈 비용 $\gamma$는 뺐다.

```python
import math
import numpy as np

ALPHA = 10.0  # 메시지당 비용(us), 가정
BETA = 1e-4   # 바이트당 비용(us), 10 GB/s로 가정


def ring_allreduce(vectors, trace=False):
    p = len(vectors)
    goal = np.array_split(sum(vectors), p)
    buf = [np.array_split(v.copy(), p) for v in vectors]
    elapsed = 0.0
    for phase, offset in (("reduce-scatter", 0), ("all-gather", 1)):
        for s in range(p - 1):
            # 보낼 블록을 먼저 복사해 모든 프로세스의 동시 송신을 흉내 낸다
            ids = [(i + offset - s) % p for i in range(p)]
            wire = [buf[i][k].copy() for i, k in enumerate(ids)]
            for i, k in enumerate(ids):
                right = (i + 1) % p
                if phase == "reduce-scatter":
                    buf[right][k] += wire[i]
                else:
                    buf[right][k][:] = wire[i]
            elapsed += ALPHA + BETA * max(w.nbytes for w in wire)
            if trace:
                done = sum(np.array_equal(b[k], goal[k])
                           for b in buf for k in range(p))
                print(f"{phase} {s}: P0={np.concatenate(buf[0]).tolist()} "
                      f"완성 블록={done}/{p * p}")
    return [np.concatenate(b) for b in buf], elapsed


def recursive_doubling(vectors):
    buf, elapsed, dist = list(vectors), 0.0, 1
    while dist < len(buf):
        buf = [buf[i] + buf[i ^ dist] for i in range(len(buf))]
        elapsed += ALPHA + BETA * buf[0].nbytes
        dist *= 2
    return buf, elapsed


ring_allreduce([np.array([1, 2, 3, 4]) * 10**i for i in range(4)], trace=True)

p = 8
rng = np.random.default_rng(0)
for n in (1024, 8 * 1024 * 1024):
    data = [rng.integers(0, 1000, n // 8) for _ in range(p)]
    expected = np.sum(data, axis=0)
    ring_out, ring_t = ring_allreduce(data)
    rd_out, rd_t = recursive_doubling(data)
    same = all(np.array_equal(v, expected) for v in ring_out + rd_out)
    ring_f = 2 * (p - 1) * ALPHA + 2 * (p - 1) / p * n * BETA
    rd_f = math.log2(p) * (ALPHA + n * BETA)
    match = math.isclose(ring_t, ring_f) and math.isclose(rd_t, rd_f)
    print(f"n={n}B 링={ring_t:.1f}us 재귀 배가={rd_t:.1f}us "
          f"합 일치={same} 식 일치={match}")
```

```text
reduce-scatter 0: P0=[1, 2, 3, 4004] 완성 블록=0/16
reduce-scatter 1: P0=[1, 2, 3303, 4004] 완성 블록=0/16
reduce-scatter 2: P0=[1, 2222, 3303, 4004] 완성 블록=4/16
all-gather 0: P0=[1111, 2222, 3303, 4004] 완성 블록=8/16
all-gather 1: P0=[1111, 2222, 3303, 4444] 완성 블록=12/16
all-gather 2: P0=[1111, 2222, 3333, 4444] 완성 블록=16/16
n=1024B 링=140.2us 재귀 배가=30.3us 합 일치=True 식 일치=True
n=8388608B 링=1608.0us 재귀 배가=2546.6us 합 일치=True 식 일치=True
```

완성 블록 수는 reduce-scatter의 마지막 단계에서야 0을 벗어나고, all-gather에서는 단계마다 $p$개씩 늘어난다. 작은 메시지에서는 단계가 적은 재귀 배가가, 큰 메시지에서는 보내는 양이 적은 링이 짧다.

### 장벽 하나로 단계 나누기

C 프로그램은 스레드 하나를 순번 하나로 보고 같은 알고리즘을 실행한다. 공유 메모리에서는 왼쪽 이웃의 버퍼를 직접 읽는 것이 메시지 수신에 해당한다. 순번 $i$가 이웃의 블록 $k$를 읽는 동안 그 이웃은 자기 버퍼의 블록 $(k-1) \bmod p$에 쓴다. 읽는 곳과 쓰는 곳이 겹치지 않으므로 한 단계 안에서는 잠금이 필요 없다.

다음 단계에서는 방금 쓴 블록을 오른쪽 이웃이 읽는다. 그래서 단계 사이에는 모두가 쓰기를 마쳤다는 보장이 필요하고, `pthread_barrier_wait`이 그 역할을 한다.

```c
#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

enum { P = 4, BLOCK = 1024, N = P * BLOCK };

static long buf[P][N]; /* buf[i]에는 순번 i만 쓴다 */
static int done_rs[P], done_ag[P], received[P];
static pthread_barrier_t step_end;

static void check(int rc, const char *what) {
    if (rc == 0) return;
    fprintf(stderr, "%s 실패: 오류 %d\n", what, rc);
    exit(EXIT_FAILURE);
}

static void end_step(void) {
    int rc = pthread_barrier_wait(&step_end);
    check(rc == PTHREAD_BARRIER_SERIAL_THREAD ? 0 : rc, "barrier_wait");
}

static int complete_elements(int me) {
    int done = 0;
    for (int j = 0; j < N; j++)
        done += buf[me][j] == (long)(j + 1) * (P * (P + 1) / 2);
    return done;
}

static void *rank_main(void *arg) {
    int me = *(const int *)arg, left = (me + P - 1) % P;
    for (int j = 0; j < N; j++) buf[me][j] = (long)(me + 1) * (j + 1);
    end_step();
    for (int s = 0; s < P - 1; s++) { /* reduce-scatter: 더한다 */
        int at = (left - s + P) % P * BLOCK;
        for (int j = at; j < at + BLOCK; j++) buf[me][j] += buf[left][j];
        received[me] += BLOCK;
        end_step();
    }
    done_rs[me] = complete_elements(me);
    for (int s = 0; s < P - 1; s++) { /* all-gather: 덮어쓴다 */
        int at = (left + 1 - s + P) % P * BLOCK;
        for (int j = at; j < at + BLOCK; j++) buf[me][j] = buf[left][j];
        received[me] += BLOCK;
        end_step();
    }
    done_ag[me] = complete_elements(me);
    return NULL;
}

int main(void) {
    pthread_t tid[P];
    int id[P];
    check(pthread_barrier_init(&step_end, NULL, P), "barrier_init");
    for (int i = 0; i < P; i++) {
        id[i] = i;
        check(pthread_create(&tid[i], NULL, rank_main, &id[i]), "create");
    }
    for (int i = 0; i < P; i++)
        check(pthread_join(tid[i], NULL), "join");
    check(pthread_barrier_destroy(&step_end), "barrier_destroy");
    for (int i = 0; i < P; i++)
        printf("순번 %d: 완성 원소 reduce-scatter 뒤 %d, all-gather 뒤 %d, 받은 원소 %d\n",
               i, done_rs[i], done_ag[i], received[i]);
    printf("식 2(p-1)n/p = %d\n", 2 * (P - 1) * N / P);
    return 0;
}
```

```text
순번 0: 완성 원소 reduce-scatter 뒤 1024, all-gather 뒤 4096, 받은 원소 6144
순번 1: 완성 원소 reduce-scatter 뒤 1024, all-gather 뒤 4096, 받은 원소 6144
순번 2: 완성 원소 reduce-scatter 뒤 1024, all-gather 뒤 4096, 받은 원소 6144
순번 3: 완성 원소 reduce-scatter 뒤 1024, all-gather 뒤 4096, 받은 원소 6144
식 2(p-1)n/p = 6144
```

reduce-scatter 뒤에 완성된 원소는 순번마다 블록 하나에 해당하는 $n/p$개이고, all-gather 뒤에는 $n$개 전체다.

분산 메모리에서는 이웃의 버퍼를 읽을 수 없으므로 블록 복사가 실제 메시지가 된다. 이때는 전역 장벽도 필요 없다. 왼쪽 이웃의 메시지가 도착해야 다음 단계로 넘어갈 수 있다는 의존 관계가 순서를 만든다.

## 대역폭 하한과 알고리즘 선택

링이 보내는 $2(p-1)n/p$바이트는 이 모형에서 더 줄일 수 없다. 벡터의 원소 하나를 두고 전송 횟수를 세면 된다. 값은 임의이고, 압축하지 않으며, 덧셈은 프로세스만 한다고 하자.

1. 전송을 완료된 순서로 늘어놓고, 최종 합을 처음 알게 된 프로세스를 $r$이라 한다.
2. $r$이 합을 알려면 나머지 $p-1$개 프로세스의 값이 각각 자기 프로세스를 떠났어야 한다. 그러므로 이 시점까지 전송이 적어도 $p-1$번 있었다.
3. 이 시점에 나머지 $p-1$개 프로세스는 아직 합을 모른다. 각자 이후에 적어도 한 번은 받아야 하므로 전송이 $p-1$번 더 필요하다.

두 묶음은 시점이 달라 겹치지 않는다. 원소마다 최소 $2(p-1)$번, 벡터 전체로는 $2(p-1)n$바이트가 움직인다. 이를 $p$개 프로세스가 나눠 보내므로, 가장 많이 보내는 프로세스는 평균인 $2(p-1)n/p$ 이상을 보낸다.

$$
T_{\text{all-reduce}} \ge \frac{2(p-1)}{p}\,n\beta
$$

지연 쪽에도 하한이 있다. 한 단계에 메시지를 하나씩만 보낼 수 있으면, 한 프로세스의 값이 영향을 준 프로세스 수는 단계마다 많아야 두 배가 된다. 따라서 최소 $\lceil \log_2 p \rceil$단계가 필요하다. 재귀 배가는 지연 하한에, 링과 반감-배가는 대역폭 하한에 도달한다.

앞의 가정값과 $p=8$을 넣고 $\gamma$를 무시하면 다음과 같다.

| 알고리즘 | 단계 수 | n = 1KB | n = 100MB |
|---|---:|---:|---:|
| 트리 reduce + broadcast | 6 | 60.6µs | 60,060µs |
| 재귀 배가 | 3 | 30.3µs | 30,030µs |
| 반감-배가 | 6 | 60.2µs | 17,560µs |
| 링 | 14 | 140.2µs | 17,640µs |

링과 재귀 배가의 비용이 같아지는 크기는 두 식을 같게 놓아 구한다.

$$
n^* = \frac{\bigl(2(p-1) - \log_2 p\bigr)\,\alpha}
  {\bigl(\log_2 p - 2(p-1)/p\bigr)\,\beta}
$$

위 조건에서는 $11\alpha / (1.25\beta)$ = 880KB다. 대역폭 하한에 도달했다고 모든 크기에서 가장 빠른 것은 아니다.

"링의 비용은 프로세스 수와 무관하다"는 말도 대역폭 항에만 맞는다. 보내는 양은 $p$가 커져도 $2n$을 넘지 않는다. 반면 단계 수는 $p=8$일 때 14, $p=1024$일 때 2,046으로 거의 비례해 늘어난다.

### 모형이 빠뜨린 것

표만 보면 $p=8$에서 반감-배가가 링보다 늘 낫다. 그러나 이 결론은 서로 다른 쌍의 통신이 간섭하지 않는다는 가정에 기댄다. 반감-배가는 먼 순번과도 큰 덩어리를 교환하므로 여러 메시지가 같은 링크를 지날 수 있다. 링은 이웃끼리만 통신해서 물리적 연결에 맞춰 배치하기 쉽고, $p$가 2의 거듭제곱이 아니어도 그대로 동작한다.

링에서도 순번 배치는 중요하다. 머신 4대에 GPU가 8개씩 있을 때 순번을 머신 순서로 매기면 머신 밖으로 나가는 간선은 머신마다 1개다. 순번을 머신에 번갈아 매기면 8개가 되고, 머신을 나가는 바이트도 8배가 된다. $\alpha$와 $\beta$만 본 식에서는 두 배치의 비용이 같다.

$\beta$가 상수라는 가정도 근사다. TCP 위에서는 [혼잡 제어](/posts/cs-tcp/)가 전송 속도를 바꾸므로 짧은 전송과 긴 전송의 실효 대역폭이 다르다. 스위치가 덧셈을 대신하는 네트워크라면 하한의 전제부터 달라진다.

합의 마지막 비트도 알고리즘에 달려 있다. [부동소수점](/posts/cs-floating-point/) 덧셈은 결합법칙이 성립하지 않는데, 링은 블록마다 더하기 시작하는 순번이 다르다. 한 번의 링 all-reduce 안에서는 완성된 블록을 그대로 복사하므로 모든 프로세스가 같은 비트를 받는다. 프로세스 수나 알고리즘을 바꾸면 더하는 순서가 달라져 결과가 미세하게 다를 수 있다.

## 데이터·텐서·파이프라인 병렬이 보내는 양

병렬화 방식은 무엇을 나누는지에 따라 통신 대상이 달라진다. 비교를 위해 다음 구성을 가정한다. 층 수 $L=32$, 은닉 크기 $H=2048$, 시퀀스 길이 $s=1024$, 배치 $b=8$, fp16, GPU 8개다. 층마다 어텐션에 $4H^2$, 폭이 $4H$인 MLP에 $8H^2$개의 파라미터가 있으므로 전체는 $12LH^2$, 약 16억 개다. 계산에는 $\Psi$ = 1.6×10⁹을 쓴다.

데이터 병렬(data parallelism)은 모델을 복제하고 데이터를 나눈다. 각 GPU가 구한 기울기 $2\Psi$ = 3.2GB를 스텝마다 all-reduce한다. 링이면 GPU당 송신량은 3.2GB의 $2 \cdot 7/8$배인 5.6GB다. 이 양은 배치 크기와 무관하다.

텐서 병렬(tensor parallelism)은 층 안의 행렬을 나눈다. [Megatron-LM](/posts/megatron-lm-training-multi-billion-parameter-lan/)의 방식에서는 층마다 어텐션과 MLP가 순전파에서 한 번씩, 역전파에서 한 번씩 all-reduce를 하므로 층당 4회다. 메시지는 $b \times s \times H$ 활성값으로 32MiB다. 모두 $4L$ = 128회이고, GPU당 송신량은 128 × 1.75 × 32MiB = 7GiB다. [활성값 체크포인팅](/posts/cs-autodiff/)을 켜면 재계산에서도 all-reduce가 일어나 층당 6회로 늘어난다.

파이프라인 병렬(pipeline parallelism)은 층을 구간으로 나눠 GPU에 차례로 배치한다. 통신은 이웃 구간 사이의 점대점이다. 중간 구간의 GPU는 순전파에서 활성값을 다음 구간으로, 역전파에서 기울기를 앞 구간으로 보내므로 64MiB를 송신한다.

| 방식 | 통신 | 메시지 크기 | GPU당 송신 | 그룹이 처리한 표본 | 표본당 송신 |
|---|---|---:|---:|---:|---:|
| 데이터 병렬 | 기울기 all-reduce | 3.2GB | 5.6GB | 64 | 87.5MB |
| 텐서 병렬 | 활성값 all-reduce 128회 | 32MiB | 7GiB | 8 | 896MiB |
| 파이프라인 병렬 | 이웃과 점대점 2회 | 32MiB | 64MiB | 8 | 8MiB |

데이터 병렬은 GPU마다 배치 8을 따로 처리하므로 그룹 전체로는 표본 64개를 처리한다. 이를 맞추면 표본당 송신량은 텐서 병렬이 데이터 병렬의 약 11배다. 횟수도 많아서, 링이라면 스텝마다 $\alpha$를 128 × 14 = 1,792번 낸다. Megatron-LM이 모델 병렬 그룹을 같은 서버 안에 두고 데이터 병렬 그룹을 서버 사이에 걸치게 한 배치는 이 차이와 맞는다.

파이프라인은 통신이 적은 대신 GPU가 논다. 구간이 $P$개이고 배치를 마이크로배치 $M$개로 쪼개면, 첫 마이크로배치가 끝까지 가는 데 $P$칸, 나머지가 한 칸씩 뒤따라 $M-1$칸이 든다. [명령어 파이프라인](/posts/cs-pipeline-simd/)과 같은 셈이다.

$$
\text{효율} = \frac{M}{M + P - 1}
$$

$P=4$에서 $M=1$이면 25%, $M=8$이면 8/11로 약 73%다. 구간별 계산 시간이 같다는 가정 아래의 값이고, 구간이 고르지 않으면 가장 느린 구간이 한 칸의 길이를 정한다.

## ZeRO가 all-reduce 사이에 끼워 넣는 갱신

데이터 병렬에서는 GPU를 늘려도 GPU당 모델 상태가 줄지 않는다. 혼합 정밀도 Adam은 파라미터마다 fp16 파라미터 2바이트, fp16 기울기 2바이트, 옵티마이저 상태 12바이트를 둔다. 옵티마이저 상태는 fp32 파라미터 사본과 모멘텀, 분산이다. 합계 $16\Psi$바이트가 모든 GPU에 똑같이 복제된다.

[ZeRO](/posts/zero-memory-optimizations-toward-training-trilli/)는 이 복제본을 GPU $N$개가 나눠 갖게 한다. 앞의 링 추적에서 reduce-scatter가 끝난 시점을 보면 이유를 알 수 있다. 그때 각 프로세스는 완성된 기울기 블록 하나를 갖고 있고, 그 블록의 파라미터를 갱신하는 데 다른 블록의 기울기는 필요 없다. 자기 블록만 갱신한다면 옵티마이저 상태도 그 블록의 몫만 있으면 된다.

$$
\begin{aligned}
M_{os} &= 4\Psi + 12\Psi/N \\
M_{os+g} &= 2\Psi + 14\Psi/N \\
M_{os+g+p} &= 16\Psi/N
\end{aligned}
$$

$\Psi$ = 1.6×10⁹, $N=8$을 넣으면 다음과 같다. 송신량은 링으로 구현하고 기울기를 reduce-scatter로 모은다고 보고 계산했다.

| 나누는 상태 | GPU당 모델 상태 | 스텝당 통신 | GPU당 송신 |
|---|---:|---|---:|
| 없음 | 25.6GB | 기울기 all-reduce | 5.6GB |
| 옵티마이저 상태 | 8.8GB | 기울기 reduce-scatter, 파라미터 all-gather | 5.6GB |
| 옵티마이저 상태, 기울기 | 6.0GB | 위와 같음 | 5.6GB |
| 옵티마이저 상태, 기울기, 파라미터 | 3.2GB | 파라미터 all-gather 2회, 기울기 reduce-scatter | 8.4GB |

all-reduce는 reduce-scatter와 all-gather를 이은 것이므로, 두 연산 사이에 갱신을 끼우고 후반부에서 기울기 대신 새 파라미터를 모으면 통신량이 그대로다. 기존 all-reduce를 남겨 두고 파라미터 all-gather를 추가하면 송신량이 8.4GB가 되어 이 이점이 사라진다.

파라미터까지 나누면 통신이 1.5배가 된다. 순전파에서 모은 파라미터를 메모리에서 비우기 때문에 역전파 때 한 번 더 모아야 한다. 표의 값은 모델 상태만 센 것이다. 활성값은 이 세 단계로 줄지 않으며, 역전파가 활성값을 붙잡아 두는 이유는 [자동미분](/posts/cs-autodiff/) 글에서 다룬다.

## 장벽에서 드러나는 느린 작업자

all-reduce의 결과는 모든 입력에 의존한다. 그러므로 마지막 작업자가 입력을 내놓기 전에는 누구도 결과를 받을 수 없다. 장벽을 따로 부르지 않아도 all-reduce가 동기화 지점이 된다. 모든 집합통신이 그런 것은 아니다. broadcast의 뿌리는 수신자가 모두 받기 전에 호출을 끝낼 수도 있으므로, broadcast의 반환을 장벽 통과로 해석하면 안 된다.

동기 SGD의 계산 구간은 작업자별 시간의 평균이 아니라 최댓값으로 정해진다. 작업자 $i$의 계산 시간을 $t_i$라 하자.

$$
T_{\text{step}} = \max_i t_i + T_{\text{comm}}
$$

각 작업자가 평소에는 10칸, 스텝마다 독립적으로 확률 $q$ = 1%로 30칸이 걸린다고 가정하자. 작업자 하나의 평균은 10.2칸이다. 작업자 $p$개의 스텝은 하나라도 느리면 30칸이므로 기대값은 다음과 같다.

$$
E[\max_i t_i] = 10 + 20\bigl(1 - (1-q)^p\bigr)
$$

| 작업자 수 | 느린 작업자가 하나라도 있을 확률 | 기대 스텝 시간 |
|---:|---:|---:|
| 1 | 1.0% | 10.20 |
| 4 | 3.9% | 10.79 |
| 16 | 14.9% | 12.97 |
| 64 | 47.4% | 19.49 |

개별 작업자에게 드문 지연이 64개 규모에서는 거의 두 스텝에 한 번 나타난다. Java 프로그램은 `CyclicBarrier`로 이 상황을 재현한다. 시간은 실제로 재지 않고 칸 수로 누적한다. 장벽 동작(barrier action)은 모두 도착한 뒤, 누구도 풀려나기 전에 한 번 실행되므로 기울기를 평균하고 가중치를 갱신하기에 알맞은 자리다.

```java
import java.util.SplittableRandom;
import java.util.concurrent.BrokenBarrierException;
import java.util.concurrent.CyclicBarrier;

class Main {
    static final int SAMPLES = 64, STEPS = 2000, FAST = 10, SLOW = 30;
    static final double SLOW_PROB = 0.01, LR = 0.0005;

    // 손실 (w - j)^2의 평균 기울기. 작업자 id는 표본 id, id+p, id+2p, ... 를 맡는다
    static double shardGradient(double w, int id, int p) {
        double sum = 0;
        int count = 0;
        for (int j = id; j < SAMPLES; j += p) {
            sum += 2 * (w - j);
            count++;
        }
        return sum / count;
    }

    static void train(int p) throws InterruptedException {
        double[] grad = new double[p];
        int[] cost = new int[p];
        double[] w = {0.0};
        long[] ticks = new long[2]; // [0] 스텝 시간의 합, [1] 모든 작업자의 계산 시간 합
        CyclicBarrier barrier = new CyclicBarrier(p, () -> {
            double sum = 0;
            int slowest = 0;
            for (int i = 0; i < p; i++) {
                sum += grad[i];
                slowest = Math.max(slowest, cost[i]);
                ticks[1] += cost[i];
            }
            w[0] -= LR * sum / p;
            ticks[0] += slowest;
        });
        Thread[] workers = new Thread[p];
        for (int i = 0; i < p; i++) {
            int id = i;
            workers[i] = new Thread(() -> {
                SplittableRandom rnd = new SplittableRandom(1000L + id);
                try {
                    for (int s = 0; s < STEPS; s++) {
                        cost[id] = rnd.nextDouble() < SLOW_PROB ? SLOW : FAST;
                        grad[id] = shardGradient(w[0], id, p);
                        barrier.await();
                    }
                } catch (InterruptedException | BrokenBarrierException e) {
                    throw new IllegalStateException(e);
                }
            });
            workers[i].start();
        }
        for (Thread t : workers) t.join();
        double step = (double) ticks[0] / STEPS;
        double expected = FAST + (SLOW - FAST) * (1 - Math.pow(1 - SLOW_PROB, p));
        double idle = 100.0 * (1 - (double) ticks[1] / (ticks[0] * p));
        System.out.printf("작업자 %2d개: w=%.6f 평균 스텝=%.2f 기대값=%.2f 대기 비율=%.1f%%%n",
                p, w[0], step, expected, idle);
    }

    public static void main(String[] args) throws InterruptedException {
        for (int p : new int[] {1, 4, 16, 64}) train(p);
    }
}
```

```text
작업자  1개: w=27.241202 평균 스텝=10.21 기대값=10.20 대기 비율=0.0%
작업자  4개: w=27.241202 평균 스텝=10.71 기대값=10.79 대기 비율=5.0%
작업자 16개: w=27.241202 평균 스텝=12.95 기대값=12.97 대기 비율=21.3%
작업자 64개: w=27.241202 평균 스텝=19.53 기대값=19.49 대기 비율=47.8%
```

작업자 수가 달라도 학습된 `w`는 표시한 자릿수에서 같다. 표본을 같은 수로 나누었으므로 조각 기울기의 평균이 전체 배치의 기울기와 같기 때문이다. 동기 방식은 이 등가성을 얻는 대신 가장 느린 작업자를 기다린다. 평균 스텝은 난수 표본에서 나온 값이라 기대값 근처에서 조금 벗어난다.

한 대가 계속 20% 느린 경우에는 작업자 수와 관계없이 모든 스텝의 계산 구간이 20% 길어진다. 링에서는 통신도 비슷하다. 부분합이 모든 링크를 거치므로 느린 링크 하나가 전체 단계를 늦춘다. 장벽을 없애고 각자 갱신하는 비동기 SGD는 대기를 줄이지만, 이미 바뀐 파라미터에 예전 파라미터로 계산한 기울기를 적용하게 되어 위의 등가성을 잃는다.

## 계산 뒤에 통신 숨기기

역전파가 모두 끝난 뒤 통신을 시작하면 스텝 시간은 계산과 통신의 합이다. 그런데 역전파는 마지막 층부터 진행되므로 뒤쪽 층의 기울기는 일찍 완성된다. 완성된 기울기부터 묶음(버킷)으로 보내면 앞쪽 층을 계산하는 동안 통신이 진행된다.

버킷 4개, 버킷당 역전파 10칸을 가정하고 통신이 8칸인 경우와 15칸인 경우를 따라가 보자. 통신은 한 번에 하나씩 처리한다.

```text
버킷   역전파     통신 8칸일 때   통신 15칸일 때
3       0 ~ 10    10 ~ 18         10 ~ 25
2      10 ~ 20    20 ~ 28         25 ~ 40
1      20 ~ 30    30 ~ 38         40 ~ 55
0      30 ~ 40    40 ~ 48         55 ~ 70
```

겹치지 않으면 각각 40 + 32 = 72칸, 40 + 60 = 100칸이다. 겹치면 48칸과 70칸이 된다. 버킷 $B$개, 버킷당 계산 $g$, 통신 $c$로 쓰면 다음과 같다.

$$
T = g + (B-1)\max(g, c) + c
$$

통신이 계산보다 빠르면 마지막 버킷의 통신만 밖으로 드러난다. 통신이 더 느리면 전체가 통신 시간에 묶이고, 겹치기로 줄일 수 있는 양은 계산 시간 안쪽으로 제한된다. 이때는 기울기를 압축하거나 표본당 통신을 줄여야 한다.

버킷을 잘게 쪼갤수록 일찍 보낼 수 있지만 $\alpha$를 더 자주 낸다. 링으로 텐서 1,000개를 하나씩 all-reduce하면 $p=8$, $\alpha$ = 10µs에서 고정 비용만 1,000 × 14 × 10µs = 140ms다. 한 번에 묶으면 0.14ms다. 3.2GB의 대역폭 항은 두 경우 모두 560ms로 같다. Horovod의 텐서 융합(Tensor Fusion)은 작은 텐서를 모아 한 번에 all-reduce해서 이 고정 비용을 줄인다.

실제 겹침은 위 계산보다 덜 완전하다. 통신 중의 덧셈과 버퍼 복사가 역전파와 같은 [GPU 메모리 대역폭](/posts/cs-gpu-execution/)을 나눠 쓰기 때문이다. 비동기로 시작한 통신도 결과를 쓰기 전에는 완료를 기다려야 하므로, 동기화 지점은 없어지지 않고 뒤로 옮겨질 뿐이다.

## 논문에서 만나는 집합통신

- [ZeRO](/posts/zero-memory-optimizations-toward-training-trilli/): all-reduce를 reduce-scatter와 all-gather로 나눠 보고, 옵티마이저 상태와 기울기를 나눌 때는 통신량을 $2\Psi$로 유지하며 파라미터까지 나누면 $3\Psi$로 늘어남을 보인다.
- [Megatron-LM](/posts/megatron-lm-training-multi-billion-parameter-lan/): 트랜스포머 층마다 순전파와 역전파에서 all-reduce를 두 번씩 쓰고, 8-way 모델 병렬과 64-way 데이터 병렬을 곱해 GPU 512개를 묶는다.
- [Zero-Shot Text-to-Image Generation](/posts/zero-shot-text-to-image-generation/): 현재 블록을 계산하는 동안 다음 블록의 파라미터 샤드를 all-gather로 미리 가져와 머신 내부 통신의 지연을 숨기고, 머신 사이 all-reduce는 PowerSGD로 압축한다.
- [Switch Transformers](/posts/switch-transformers-scaling-to-trillion-paramete/): 전문가 병렬에서 토큰을 담당 코어로 옮기는 데 all-to-all을 쓰며, 코어당 토큰 수가 같으면 전송량은 전문가 수가 아니라 용량 계수에 비례한다.

## 참고문헌

- Rajeev Thakur, Rolf Rabenseifner, William Gropp, *Optimization of Collective Communication Operations in MPICH*, The International Journal of High Performance Computing Applications 2005. <https://doi.org/10.1177/1094342005051521>
- Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase 외, *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*, arXiv 2019. <https://arxiv.org/abs/1910.02054>
- Mohammad Shoeybi, Mostofa Patwary, Raul Puri 외, *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*, arXiv 2019. <https://arxiv.org/abs/1909.08053>
- Alexander Sergeev, Mike Del Balso, *Horovod: fast and easy distributed deep learning in TensorFlow*, arXiv 2018. <https://arxiv.org/abs/1802.05799>
