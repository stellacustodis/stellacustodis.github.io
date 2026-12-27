---
title: "동기화와 교착상태"
date: 2026-12-28 05:06:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, operating-system, concurrency, synchronization, deadlock]
description: "가능한 실행 순서를 모두 세어 경쟁 상태를 확인하고 CAS, 조건변수, happens-before, 교착상태의 네 조건과 잠금 순서, futex의 원리를 유도한다."
permalink: /posts/cs-synchronization/
math: true
---

[TigerVector](/posts/tigervector/)는 커밋된 벡터 변경 기록을 여러 스레드로 HNSW 인덱스에 반영한다. 이때 스레드마다 맡는 ID 범위를 나누어 같은 ID의 기록이 순서대로 적용되게 한다. 같은 ID의 기록을 두 스레드가 나누어 가지면 먼저 커밋된 값이 나중 값을 덮어쓸 수 있기 때문이다. 공유하지 않도록 일을 나누면 그 자료에는 잠금이 필요 없다.

나눌 수 없는 자료도 있다. 처리한 요청 수를 세는 카운터, 요청을 쌓아 두는 큐, 현재 인덱스를 가리키는 포인터는 여러 스레드가 함께 읽고 쓴다. 동기화는 이런 자료에서 허용할 실행 순서를 제한하는 일이다. 제한이 부족하면 값이 틀리고, 제한을 잘못 엮으면 아무도 진행하지 못한다.

## 경쟁 상태는 연산 사이의 틈에서 생긴다

[프로세스와 스레드](/posts/cs-process-thread/)에서 필요한 결론은 두 가지다. 같은 프로세스의 스레드는 힙과 전역 변수를 공유하고, 운영체제는 명령과 명령 사이에서 스레드를 바꿀 수 있다. 코어가 여럿이면 스레드들이 실제로 동시에 실행되기도 한다.

`count += 1`은 한 줄이지만 하는 일은 셋이다. 메모리에서 값을 읽고(read), 레지스터에서 1을 더하고(add), 결과를 메모리에 쓴다(write). 두 스레드가 `count = 0`에서 한 번씩 더할 때 다음 순서가 가능하다.

| 순서 | 스레드 0 | 스레드 1 | 레지스터 0 | 레지스터 1 | count |
|---:|---|---|---:|---:|---:|
| 1 | read | | 0 | - | 0 |
| 2 | | read | 0 | 0 | 0 |
| 3 | add | | 1 | 0 | 0 |
| 4 | | add | 1 | 1 | 0 |
| 5 | write | | 1 | 1 | 1 |
| 6 | | write | 1 | 1 | 1 |

두 번 더했는데 1이 남는다. 이렇게 결과의 옳고 그름이 실행 순서에 달린 상황을 **경쟁 상태**(race condition)라고 한다. 한 번에 한 스레드만 실행해야 하는 코드 구간은 **임계 구역**(critical section)이다. 여기서는 read부터 write까지가 임계 구역이다.

틀린 순서가 얼마나 되는지 세어 보자. 각 스레드 안의 순서는 고정이므로, 여섯 자리 중 스레드 0이 쓸 세 자리를 고르면 전체 순서가 정해진다.

$$
\binom{6}{3} = 20
$$

결과가 2가 되려면 한 스레드의 write가 다른 스레드의 read보다 앞서야 한다. read는 각 스레드의 첫 단계이고 write는 마지막 단계다. 따라서 한 스레드의 세 단계가 모두 끝난 뒤 다른 스레드가 시작해야 하고, 그런 순서는 2가지다. 나머지 18가지에서는 둘 다 0을 읽고 1을 쓴다.

이 비율은 확률이 아니다. read와 add를 한 단계로 묶어 세면 전체는 6가지로 줄지만 올바른 순서는 여전히 2가지다. 단계를 나누는 방식에 따라 비율이 바뀌고, 실제 스케줄러가 모든 순서를 같은 빈도로 고르지도 않는다. 열거로 알 수 있는 것은 어떤 결과가 가능한가이다.

반복이 늘면 결과는 직관보다 더 나빠진다. 두 스레드가 3번씩 더하면 적어도 3은 남을 것 같지만 2까지 내려간다.

| 단계 | 실행 | count |
|---:|---|---:|
| 1 | 스레드 0이 첫 번째 read로 0을 읽음 | 0 |
| 2 | 스레드 1이 두 번 증가 | 2 |
| 3 | 스레드 0이 add, write로 1을 씀 | 1 |
| 4 | 스레드 1이 세 번째 read로 1을 읽음 | 1 |
| 5 | 스레드 0이 남은 두 번을 증가 | 3 |
| 6 | 스레드 1이 add, write로 2를 씀 | 2 |

1까지 내려가지는 않는다. 전체에서 마지막에 실행되는 write는 어느 스레드의 세 번째 증가에 속한다. 그 증가의 read는 같은 스레드의 앞선 write보다 뒤에 있고, 모든 write는 1 이상을 쓴다. 그러므로 읽은 값은 1 이상이고 마지막에 쓰는 값은 2 이상이다.

## 틈을 없애거나 알아채는 원자 연산

원자 연산(atomic operation)은 다른 스레드가 중간 상태를 볼 수 없는 연산이다. 원자적 더하기(fetch-and-add)는 read, add, write를 한 단계로 만들어 틈을 없앤다. x86-64에서는 `lock` 접두사가 붙은 명령이 이 일을 한다. 코어가 해당 캐시 라인을 독점한 상태에서 읽기와 쓰기를 마치는 방식이다. 여러 코어가 같은 변수를 갱신하면 캐시 라인이 코어 사이를 오가므로, 명령 하나라도 경쟁이 심하면 비싸진다. 캐시 라인이 이동하는 비용은 [메모리 계층과 지역성](/posts/cs-memory-hierarchy/)에서 다룬다.

CAS(compare-and-swap)는 틈을 없애는 대신 틈에서 생긴 변화를 알아챈다. 메모리 값이 예상한 값과 같을 때만 새 값을 쓰고 성공 여부를 돌려준다.

```text
CAS(addr, old, new)          전체가 한 단계로 실행된다
  if *addr == old
    *addr = new
    return true
  return false

increment(addr)
  repeat
    old = *addr
    new = old + 1
  until CAS(addr, old, new)
```

CAS가 실패했다면 내 read 이후 다른 스레드가 값을 바꾼 것이다. 이때는 read부터 다시 해야 한다. 실패한 뒤 예전에 계산한 `new`를 그대로 쓰면 갱신이 사라진다.

재시도 비용도 셀 수 있다. 스레드 $K$개가 한 번씩 증가하고, 값이 같으면 CAS가 성공한다고 하자. 한 스레드가 한 번 실패하려면 그 사이에 다른 스레드의 성공이 하나 있어야 한다. $j$번째로 성공하는 스레드 앞에는 성공이 $j-1$번뿐이므로 그 스레드의 시도는 많아야 $j$번이다. 이를 모두 더하면 최악의 총 시도 횟수가 나온다.

$$
\sum_{j=1}^{K} j = \frac{K(K+1)}{2}
$$

모두가 같은 값을 읽고 한 스레드만 성공하는 일이 매 라운드 되풀이될 때 이 값에 도달한다. 누군가의 실패는 다른 누군가의 성공을 뜻하므로 전체는 계속 진행한다. 다만 특정 스레드가 몇 번 안에 성공한다는 보장은 없다.

다음 프로그램은 가능한 실행 순서를 빠짐없이 따라가며 마지막 값별로 순서의 수를 센다. CAS가 실패하면 read로 돌아가므로 순서마다 길이가 다르다.

```python
from collections import Counter
from functools import lru_cache

RMW = ("read", "add", "write")
CAS = ("read", "add", "cas")
FETCH_ADD = ("fetch_add",)


def step(op, shared, pc, reg):
    """명령 하나를 실행하고 (공유 변수, 다음 위치, 레지스터)를 돌려준다."""
    old, new = reg
    if op == "read":
        return shared, pc + 1, (shared, new)
    if op == "add":
        return shared, pc + 1, (old, old + 1)
    if op == "write":
        return new, pc + 1, reg
    if op == "cas":
        if shared == old:
            return new, pc + 1, reg
        return shared, pc - 2, reg  # 실패하면 read로 돌아간다
    return shared + 1, pc + 1, reg  # fetch_add


def count_results(program, threads):
    @lru_cache(maxsize=None)
    def explore(shared, state):
        total = Counter()
        for i, (pc, reg) in enumerate(state):
            if pc < len(program):
                value, next_pc, next_reg = step(program[pc], shared, pc, reg)
                moved = state[:i] + ((next_pc, next_reg),) + state[i + 1:]
                total.update(explore(value, moved))
        return total or Counter({shared: 1})  # 모두 끝난 상태

    return explore(0, ((0, (0, 0)),) * threads)


cases = [
    ("읽기-증가-쓰기, 스레드 2개가 1번씩", RMW, 2),
    ("읽기-증가-쓰기, 스레드 3개가 1번씩", RMW, 3),
    ("읽기-증가-쓰기, 스레드 2개가 3번씩", RMW * 3, 2),
    ("CAS 재시도, 스레드 3개가 1번씩", CAS, 3),
    ("원자적 더하기, 스레드 3개가 1번씩", FETCH_ADD, 3),
]
for name, program, threads in cases:
    results = count_results(program, threads)
    orders = sum(results.values())
    print(f"{name}: 순서 {orders}가지, 결과 {dict(sorted(results.items()))}")
```

```text
읽기-증가-쓰기, 스레드 2개가 1번씩: 순서 20가지, 결과 {1: 18, 2: 2}
읽기-증가-쓰기, 스레드 3개가 1번씩: 순서 1680가지, 결과 {1: 1404, 2: 270, 3: 6}
읽기-증가-쓰기, 스레드 2개가 3번씩: 순서 48620가지, 결과 {2: 648, 3: 30780, 4: 15714, 5: 1458, 6: 20}
CAS 재시도, 스레드 3개가 1번씩: 순서 52980가지, 결과 {3: 52980}
원자적 더하기, 스레드 3개가 1번씩: 순서 6가지, 결과 {3: 6}
```

읽기-증가-쓰기에서는 여러 결과가 나오지만 CAS와 원자적 더하기에서는 결과가 하나로 모인다. CAS는 순서의 종류를 줄이지 않는다. 틀린 결과로 이어질 순서를 실패로 바꿔 다시 돌린다.

CAS가 비교하는 것은 값이지 변경 이력이 아니다. 값이 A에서 B로 갔다가 A로 돌아오면 CAS는 그 사이의 변화를 놓친다. 이를 ABA 문제라고 한다. 증가만 하는 카운터에서는 문제가 없지만, 해제된 뒤 재사용될 수 있는 포인터를 비교할 때는 위험하다. 값과 함께 증가하는 버전 번호를 비교하면 구분할 수 있다.

## 뮤텍스, 세마포어, 조건변수가 맡는 일

원자 연산 하나로 끝나지 않는 임계 구역에는 스레드를 기다리게 하는 도구가 필요하다.

| 도구 | 기억하는 것 | 통과 조건 | 기다림을 푸는 쪽 |
|---|---|---|---|
| 뮤텍스(mutex) | 잠김 여부 | 잠겨 있지 않음 | 잠근 스레드 |
| 세마포어(semaphore) | 0 이상의 정수 | 값이 양수 | 어느 스레드나 가능 |
| 조건변수(condition variable) | 대기 중인 스레드 | 프로그램이 직접 검사하는 조건 | 신호를 보내는 스레드, 보통 조건을 바꾼 스레드 |

뮤텍스는 임계 구역을 한 줄로 세운다. 따라서 처리량의 상한도 정한다. 요청마다 같은 잠금 안에서 $s$초를 쓰면 스레드를 아무리 늘려도 초당 처리량 $X$는 다음을 넘지 못한다.

$$
X \le \frac{1}{s}
$$

$s$를 20마이크로초로 가정하면 상한은 초당 50,000건이다. 스레드를 늘리기 전에 잠금 안의 일을 줄여야 하는 이유다.

세마포어는 허가증의 수를 센다. `wait`는 값이 양수가 될 때까지 기다렸다가 1을 빼고, `post`는 1을 더한다. 초깃값을 $N$으로 두면 동시에 실행하는 작업을 $N$개로 제한할 수 있다. 기다리는 스레드가 없을 때의 `post`도 값으로 남는다.

세마포어로 유한 버퍼를 만들 때는 빈칸 수 `empty`, 찬 칸 수 `full`, 버퍼를 보호하는 `mutex`를 쓴다. 생산자는 `empty`를 먼저 기다리고 그다음 `mutex`를 잡아야 한다. 순서를 뒤집으면 버퍼가 가득 찼을 때 생산자가 `mutex`를 쥔 채 잠든다. 소비자는 `mutex`를 얻지 못해 칸을 비울 수 없고, 둘 다 멈춘다.

조건변수는 임의의 조건을 기다리게 한다. 조건 자체를 저장하지 않으므로, 대기자가 없을 때 보낸 신호는 사라진다. 그래서 조건을 나타내는 변수를 따로 두고 뮤텍스로 보호한다. `wait`는 뮤텍스를 놓고 잠드는 일을 한 덩어리로 처리하고, 깨어나면 뮤텍스를 다시 얻은 뒤 돌아온다. 놓는 일과 잠드는 일이 떨어져 있으면 그 틈에 온 신호를 놓치고, 이미 참이 된 조건을 계속 기다릴 수 있다.

### wait에서 돌아왔다고 조건이 참인 것은 아니다

소비자 0이 `if (count == 0) wait(...)`로 한 번만 검사한다고 하자.

| 순서 | 사건 | count | 소비자 0 |
|---:|---|---:|---|
| 1 | 소비자 0이 빈 버퍼를 보고 wait | 0 | 잠듦 |
| 2 | 생산자가 항목을 넣고 signal한 뒤 잠금 해제 | 1 | 깨어나 잠금을 기다림 |
| 3 | 소비자 1이 먼저 잠금을 얻어 항목을 꺼냄 | 0 | 계속 잠금을 기다림 |
| 4 | 소비자 0이 잠금을 얻고 wait에서 돌아옴 | 0 | 조건이 다시 거짓 |

`if`라면 4번에서 빈 버퍼를 꺼낸다. 신호는 조건이 참이었던 적이 있다는 힌트일 뿐, 깨어난 스레드가 잠금을 얻을 때까지 조건을 지켜 주지 않는다. 이 방식을 메사(Mesa) 의미론이라고 하며 POSIX 스레드와 Java 모니터가 여기에 속한다. 두 환경 모두 신호 없이 깨어나는 가짜 깨움(spurious wakeup)도 허용한다. `while`로 감싸면 어떤 이유로 깨어났든 잠금을 쥔 상태에서 조건을 다시 확인한다.

다음 C 프로그램은 생산자 2개와 소비자 3개가 칸이 4개인 버퍼를 함께 쓴다.

```c
#define _GNU_SOURCE
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

enum { CAPACITY = 4, PRODUCERS = 2, CONSUMERS = 3, PER_PRODUCER = 5000 };
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t not_full = PTHREAD_COND_INITIALIZER;
static pthread_cond_t not_empty = PTHREAD_COND_INITIALIZER;
static int slot[CAPACITY], head, count, max_count; /* 여기부터 lock이 보호한다 */
static long taken, sum;
static bool closed;

static void must(int rc) {
    if (rc != 0) { fprintf(stderr, "pthread 오류 %d\n", rc); exit(EXIT_FAILURE); }
}

static void put(int value) {
    must(pthread_mutex_lock(&lock));
    while (count == CAPACITY) must(pthread_cond_wait(&not_full, &lock));
    slot[(head + count) % CAPACITY] = value;
    count++;
    if (count > max_count) max_count = count;
    must(pthread_cond_signal(&not_empty));
    must(pthread_mutex_unlock(&lock));
}

static bool take(void) {
    must(pthread_mutex_lock(&lock));
    while (count == 0 && !closed) must(pthread_cond_wait(&not_empty, &lock));
    bool got = count > 0;
    if (got) {
        sum += slot[head];
        head = (head + 1) % CAPACITY;
        count--;
        taken++;
        must(pthread_cond_signal(&not_full));
    }
    must(pthread_mutex_unlock(&lock));
    return got;
}

static void *produce(void *arg) {
    for (int i = 0; i < PER_PRODUCER; i++) put(*(const int *)arg + i);
    return NULL;
}

static void *consume(void *arg) {
    while (take()) { }
    return arg;
}

int main(void) {
    pthread_t producer[PRODUCERS], consumer[CONSUMERS];
    int first[PRODUCERS] = {1, 1 + PER_PRODUCER};
    for (int i = 0; i < CONSUMERS; i++) must(pthread_create(&consumer[i], NULL, consume, NULL));
    for (int i = 0; i < PRODUCERS; i++) must(pthread_create(&producer[i], NULL, produce, &first[i]));
    for (int i = 0; i < PRODUCERS; i++) must(pthread_join(producer[i], NULL));
    must(pthread_mutex_lock(&lock));
    closed = true;
    must(pthread_cond_broadcast(&not_empty));
    must(pthread_mutex_unlock(&lock));
    for (int i = 0; i < CONSUMERS; i++) must(pthread_join(consumer[i], NULL));
    long n = (long)PRODUCERS * PER_PRODUCER;
    printf("넣은 개수 %ld, 꺼낸 개수 %ld, 남은 개수 %d\n", n, taken, count);
    printf("꺼낸 값의 합이 1부터 %ld까지의 합과 일치: %s\n", n, sum == n * (n + 1) / 2 ? "참" : "거짓");
    printf("최대 점유가 용량 %d 이하: %s\n", CAPACITY, max_count <= CAPACITY ? "참" : "거짓");
    return 0;
}
```

```text
넣은 개수 10000, 꺼낸 개수 10000, 남은 개수 0
꺼낸 값의 합이 1부터 10000까지의 합과 일치: 참
최대 점유가 용량 4 이하: 참
```

어느 소비자가 몇 개를 꺼내는지는 실행마다 다를 수 있다. 그래도 개수와 합은 스케줄에 따라 달라지지 않는다. `count`와 `slot`을 읽고 바꾸는 일이 모두 같은 잠금 안에 있고, 넣고 꺼내기 직전에 조건이 참임을 확인하기 때문이다.

조건변수를 둘로 나눈 데도 이유가 있다. 하나만 쓰면서 `signal`로 한 스레드만 깨우면, 소비자가 보낸 신호가 생산자 대신 다른 소비자를 깨울 수 있다. 그 소비자는 조건이 거짓이라 다시 잠들고, 정작 진행할 수 있는 생산자는 깨어나지 못한다. 종료할 때 `broadcast`를 쓰는 이유는 `closed`의 변화를 기다리던 소비자 모두가 알아야 하기 때문이다.

## 메모리 가시성과 happens-before

지금까지의 열거는 모든 스레드의 명령이 한 줄로 섞이고, 쓴 값이 곧바로 모두에게 보인다고 가정했다. 이를 순차적 일관성(sequential consistency)이라고 한다. 실제 컴파일러와 CPU는 이보다 약한 보장을 준다.

```text
초깃값: x = 0, y = 0

스레드 0            스레드 1
x = 1               y = 1
r0 = y              r1 = x
```

순서를 섞는 6가지 방법 어디에서도 `r0`과 `r1`이 둘 다 0일 수는 없다. 두 쓰기 중 나중 쓰기를 실행한 스레드의 읽기는 두 쓰기보다 뒤에 오므로 1을 읽는다. 그런데 x86-64에서는 둘 다 0이 나올 수 있다. 쓰기가 코어의 저장 버퍼(store buffer)에 머무는 동안 뒤의 읽기가 먼저 메모리 값을 가져올 수 있기 때문이다. 컴파일러가 두 줄의 순서를 바꿔도 같은 결과가 생긴다.

언어의 메모리 모델은 이런 하드웨어 차이를 happens-before 관계로 추상화한다. A가 B보다 happens-before이면 A의 효과가 B에 보이고, A가 B보다 앞선 것으로 취급된다. Java 언어 명세가 정한 관계 중 자주 쓰는 것은 다음과 같다.

- 한 스레드 안에서 앞선 동작은 뒤의 동작보다 happens-before다.
- 모니터의 잠금 해제는 같은 모니터를 이후에 잠그는 동작보다 happens-before다.
- `volatile` 변수에 쓰는 동작은 그 변수를 이후에 읽는 동작보다 happens-before다.
- `start()` 호출은 시작된 스레드의 모든 동작보다, 스레드의 모든 동작은 그 스레드에 대한 `join()`의 반환보다 happens-before다.
- 이 관계는 이어진다. A가 B보다, B가 C보다 happens-before이면 A는 C보다 happens-before다.

새 설정을 다른 스레드에 넘기는 상황에 적용해 보자.

```text
스레드 0                      스레드 1
(1) config = 새 설정          (3) if ready
(2) ready = true              (4)   config 사용
```

`ready`가 Java의 `volatile`이고 (3)이 (2)가 쓴 `true`를 읽었다면 (1), (2), (3), (4)가 차례로 이어진다. 그래서 (4)는 새 설정을 본다. `ready`가 일반 변수라면 (2)와 (3) 사이의 연결이 없어, `ready`는 참으로 보이는데 `config`는 예전 값일 수 있다.

두 스레드가 같은 변수에 접근하고, 적어도 하나가 쓰기이며, 둘 사이에 happens-before 관계가 없으면 **데이터 경쟁**(data race)이다. Java에서는 순차적으로 일관된 모든 실행에 데이터 경쟁이 없으면 프로그램의 실행이 순차적으로 일관된 것처럼 보인다. 실행 순서를 섞어 가며 추론하는 방법이 이 조건에서 정당해진다. C17에서는 데이터 경쟁이 있으면 동작이 정의되지 않는다. 값이 조금 틀리는 정도로 끝난다고 기대할 수 없다.

뮤텍스는 상호 배제와 함께 이 연결도 제공한다. 쓰는 쪽만 잠그고 읽는 쪽은 잠그지 않으면 연결의 한쪽 끝이 없으므로 데이터 경쟁이 남는다.

## 교착상태의 네 조건과 잠금 순서

교착상태(deadlock)는 여러 스레드가 서로가 가진 자원을 기다려 아무도 진행하지 못하는 상태다. 두 계좌 사이의 이체를 서로 반대 방향으로 실행하면서 보내는 쪽을 먼저 잠그면 다음 모양이 된다.

```text
스레드 0: a1 lock 0 → a2 lock 1 → a3 unlock 1 → a4 unlock 0
스레드 1: b1 lock 1 → b2 lock 0 → b3 unlock 0 → b4 unlock 1
```

잠긴 자원을 기다리는 규칙을 지키며 끝까지 갈 수 있는 순서는 6가지뿐이다.

```text
a1 b1                        교착
a1 a2 a3 a4 b1 b2 b3 b4      완료
a1 a2 a3 b1 a4 b2 b3 b4      완료
b1 a1                        교착
b1 b2 b3 b4 a1 a2 a3 a4      완료
b1 b2 b3 a1 b4 a2 a3 a4      완료
```

어느 쪽도 두 번째 잠금을 얻지 못한 채 첫 잠금을 하나씩 나눠 가지는 순간 교착이 확정된다. Coffman 등이 정리한 네 조건은 교착의 필요조건이므로, 하나만 깨도 교착을 막을 수 있다.

| 조건 | 뜻 | 깨는 방법 |
|---|---|---|
| 상호 배제 | 자원을 한 번에 한 스레드만 쓴다 | 공유를 없애거나 원자 연산 하나로 끝낸다 |
| 점유와 대기 | 자원을 쥔 채 다른 자원을 기다린다 | 다음 자원을 못 얻으면 쥔 것도 놓는다 |
| 비선점 | 쥔 자원을 강제로 빼앗지 못한다 | 작업을 취소하고 되돌릴 수 있게 만든다 |
| 순환 대기 | 기다림이 고리를 이룬다 | 모든 자원에 순서를 정해 그 순서로만 얻는다 |

잠금 순서가 고리를 없앤다는 것은 바로 증명된다. 잠금마다 서로 다른 번호를 붙이고, 모든 스레드가 이미 쥔 잠금보다 큰 번호만 기다린다고 하자. 스레드 $k$개가 고리를 이루고 $i$번 스레드가 $r_i$를 기다린다면, $r_i$를 쥔 다음 스레드는 $r_i$보다 큰 $r_{i+1}$을 기다린다. 고리를 한 바퀴 돌면 다음 식이 나온다.

$$
r_0 < r_1 < \cdots < r_{k-1} < r_0
$$

자기 자신보다 작은 번호는 없으므로 모순이다. 앞의 이체도 두 스레드가 모두 0번부터 잠그면 가능한 순서는 한 스레드가 전부 끝낸 뒤 다른 스레드가 실행하는 2가지뿐이고, 둘 다 완료된다.

순서를 미리 정할 수 없다면 `tryLock`으로 점유와 대기를 깬다. 두 번째 잠금을 바로 얻지 못하면 첫 번째도 놓고 물러난다. 다음 Java 프로그램은 두 방법을 쓰고, 잔액을 `AtomicLong` 두 개로 나타낸 경우와 비교한다. `Phaser`는 두 스레드가 잠금을 하나씩 쥔 상황을 일부러 만든다.

```java
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;
import java.util.concurrent.locks.*;

class Main {
    static final PrintStream OUT = new PrintStream(System.out, true, StandardCharsets.UTF_8);
    static final int ROUNDS = 20_000;
    static final Phaser MEET = new Phaser(2);
    static final AtomicInteger FIRST_FAILURES = new AtomicInteger();

    static final class Account {
        final int id;
        final ReentrantLock lock = new ReentrantLock();
        long balance = 1_000_000;
        Account(int id) { this.id = id; }
    }

    static void ordered(Account from, Account to, long amount) {
        Account first = from.id < to.id ? from : to;   // 이체 방향과 무관하게 작은 id부터
        Account second = first == from ? to : from;
        first.lock.lock();
        second.lock.lock();
        try { from.balance -= amount; to.balance += amount; }
        finally { second.lock.unlock(); first.lock.unlock(); }
    }

    static void tryTransfer(Account from, Account to, long amount) {
        for (int attempt = 0; ; attempt++) {
            from.lock.lock();
            try {
                if (attempt == 0) MEET.arriveAndAwaitAdvance();   // 둘 다 하나씩 쥐었다
                boolean both = to.lock.tryLock();
                if (attempt == 0) MEET.arriveAndAwaitAdvance();   // 상대의 시도도 끝났다
                if (both) {
                    try { from.balance -= amount; to.balance += amount; return; }
                    finally { to.lock.unlock(); }
                }
                if (attempt == 0) FIRST_FAILURES.incrementAndGet();
            } finally { from.lock.unlock(); }                     // 실패하면 쥔 것도 놓는다
            LockSupport.parkNanos(ThreadLocalRandom.current().nextLong(1_000, 100_000));
        }
    }

    static void runBoth(Runnable left, Runnable right) throws InterruptedException {
        Thread t0 = new Thread(left), t1 = new Thread(right);
        t0.start(); t1.start();
        t0.join(); t1.join();
    }

    public static void main(String[] args) throws InterruptedException {
        Account a = new Account(0), b = new Account(1);
        runBoth(() -> { for (int i = 0; i < ROUNDS; i++) ordered(a, b, 3); },
                () -> { for (int i = 0; i < ROUNDS; i++) ordered(b, a, 1); });
        OUT.println("잠금 순서: " + a.balance + " + " + b.balance + " = " + (a.balance + b.balance));
        Account c = new Account(2), d = new Account(3);
        runBoth(() -> tryTransfer(c, d, 3), () -> tryTransfer(d, c, 1));
        OUT.println("첫 tryLock에 실패한 스레드 수: " + FIRST_FAILURES.get());
        OUT.println("tryLock 재시도: " + c.balance + " + " + d.balance + " = " + (c.balance + d.balance));
        AtomicLong x = new AtomicLong(1_000_000), y = new AtomicLong(1_000_000);
        runBoth(() -> { for (int i = 0; i < ROUNDS; i++) { x.addAndGet(-3); y.addAndGet(3); } },
                () -> { for (int i = 0; i < ROUNDS; i++) { y.addAndGet(-1); x.addAndGet(1); } });
        OUT.println("AtomicLong 두 개: " + x + " + " + y + " = " + (x.get() + y.get()));
        x.addAndGet(-3);   // 이체의 절반만 끝난 순간
        OUT.println("이체 도중에 읽은 합: " + (x.get() + y.get()));
    }
}
```

```text
잠금 순서: 960000 + 1040000 = 2000000
첫 tryLock에 실패한 스레드 수: 2
tryLock 재시도: 999998 + 1000002 = 2000000
AtomicLong 두 개: 960000 + 1040000 = 2000000
이체 도중에 읽은 합: 1999997
```

첫 시도에서는 두 스레드가 상대의 잠금을 원하므로 둘 다 실패한다. `lock()`이었다면 그대로 교착인 상황이다. `tryLock`은 실패를 돌려주고, 두 스레드는 쥔 잠금을 놓은 뒤 다시 시도해 이체를 마친다.

물러났다가 똑같은 박자로 다시 부딪히기를 되풀이하면 스레드는 계속 실행되는데 일은 진행되지 않는다. 이를 라이브락(livelock)이라고 한다. 코드에서 무작위 시간만큼 쉬는 것은 두 스레드의 박자를 어긋나게 해 충돌이 이어질 가능성을 줄이기 위해서다.

`AtomicLong`은 잠금이 없으니 교착도 없고, 모든 이체가 끝나면 합도 맞는다. 그러나 두 번의 갱신 사이에 합을 읽으면 이동 중인 금액만큼 모자란다. 원자성은 변수 하나의 연산 하나에만 적용된다. 합이 일정하다는 불변식이 두 변수에 걸쳐 있으면 둘을 함께 보호하는 잠금이 필요하다.

## 기아와 우선순위 역전

교착이 없어도 특정 스레드가 계속 밀릴 수 있다. 이를 기아(starvation)라고 한다. 뮤텍스의 기본 보장은 한 번에 하나만 들어간다는 것이지, 먼저 온 스레드가 먼저 들어간다는 것이 아니다. 방금 잠금을 놓은 스레드가 곧바로 다시 얻는 일도 가능하다. Java의 `ReentrantLock`은 생성자 인자로 공정 모드를 고를 수 있다. 오래 기다린 스레드에 우선권을 주는 대신, 이미 실행 중인 스레드가 바로 잠금을 얻을 기회를 줄이므로 처리량은 낮아질 수 있다.

우선순위 역전(priority inversion)은 높은 우선순위의 스레드가 사실상 낮은 우선순위에 묶이는 현상이다. CPU 하나와 고정 우선순위 선점 스케줄러를 가정하자.

- 낮음: 시각 0에 도착해 잠금을 쥐고 3단위를 실행한다.
- 중간: 시각 1에 도착해 잠금 없이 5단위를 실행한다.
- 높음: 시각 1에 도착해 같은 잠금을 쥐고 2단위를 실행한다.

| 시각 | 그대로 둘 때 | 우선순위 상속을 쓸 때 |
|---|---|---|
| 0~1 | 낮음, 잠금 획득 | 낮음, 잠금 획득 |
| 1~3 | 중간 | 낮음, 3에 잠금 해제 |
| 3~5 | 중간 | 높음, 5에 완료 |
| 5~6 | 중간, 6에 완료 | 중간 |
| 6~8 | 낮음, 8에 잠금 해제 | 중간 |
| 8~10 | 높음, 10에 완료 | 중간, 10에 완료 |

그대로 두면 높음은 시각 1부터 8까지 7단위를 기다린다. 그중 5단위는 잠금과 관계없는 중간 때문에 생긴 것이고, 중간의 일이 길어지면 이 값도 함께 늘어난다. 우선순위 상속(priority inheritance)은 잠금을 쥔 스레드에 기다리는 스레드의 우선순위를 잠시 빌려준다. 낮음이 중간보다 먼저 실행되므로 높음의 대기는 남은 임계 구역 길이인 2단위로 줄어든다.

Linux의 POSIX 뮤텍스에서는 `PTHREAD_PRIO_INHERIT` 속성으로 상속을 요청한다. 일반 스케줄링 정책은 고정 우선순위와 다르게 CPU 시간을 나누므로 위 표와 똑같이 움직이지는 않는다. 스케줄러가 다음 스레드를 고르는 기준은 [스케줄링과 대기열](/posts/cs-scheduling/)에서 다룬다.

## 스핀락에서 futex까지

잠금을 얻지 못한 스레드에는 두 가지 선택이 있다. 스핀락(spinlock)은 CPU를 쓰면서 잠금이 풀렸는지 계속 확인한다. 잠드는 잠금은 커널에 자신을 재워 달라고 요청하고, 나중에 깨워진다. 기다리느라 쓰는 CPU 시간을 비용으로 삼아 둘을 비교해 보자. 도는 쪽의 비용은 기다린 시간만큼 늘어난다. 잠드는 쪽의 비용은 잠들고 깨는 처리에 드는 시간이며, 여기서는 일정하다고 가정한다. 잠든 동안에는 다른 스레드가 CPU를 쓸 수 있으므로 그 시간은 비용에 넣지 않는다.

잠금이 풀릴 때까지의 시간을 $w$, 잠들고 깨는 데 쓰는 CPU 시간을 $C$라 하자. $w$를 미리 안다면 최선의 비용은 $\min(w, C)$다. 실제로는 모르므로 $C$만큼 돌아 보고, 그래도 안 풀리면 잠드는 전략을 생각할 수 있다.

- $w \le C$이면 도는 중에 잠금을 얻는다. 비용은 $w$로 최선과 같다.
- $w > C$이면 $C$만큼 돌고 잠든다. 비용은 도는 데 쓴 $C$와 잠들고 깨는 데 쓴 $C$를 더한 $2C$이고, 최선은 $C$다.

어느 경우든 쓰는 CPU 시간은 최선의 2배를 넘지 않는다. 잠금 시간을 모를 때 잠깐 돌다가 잠드는 방식이 합리적인 이유다. 잠금을 얻기까지 걸린 경과 시간은 이 비용과 다른 값이다. 잠든 스레드는 잠금이 풀린 뒤에도 깨어나 실행될 때까지 더 기다리므로 경과 시간이 $w$보다 길어진다. 또 이 계산은 잠금을 쥔 스레드가 다른 코어에서 실행 중일 때 의미가 있다. 코어가 하나이거나 잠금을 쥔 스레드가 선점당했다면, 도는 동안 잠금이 풀릴 수 없으므로 그 시간은 낭비다.

Linux의 futex는 잠들고 깨우는 일만 커널에 맡긴다. 잠금 상태는 사용자 공간의 정수 하나이고, 경쟁이 없으면 원자 연산만으로 잠그고 푼다. 상태를 셋으로 나누면 간단한 뮤텍스를 만들 수 있다. 0은 열림, 1은 잠김, 2는 잠겼고 기다리는 스레드가 있을 수 있음을 뜻한다.

```text
lock
  if CAS(state, 0, 1): return
  while swap(state, 2) != 0
    futex_wait(state, 2)        state가 아직 2일 때만 잠든다

unlock
  if swap(state, 0) == 2
    futex_wake(state, 1)        최대 한 스레드를 깨운다
```

경쟁이 없으면 상태는 0, 1, 0으로 바뀌고 시스템 호출은 0번이다. 커널에 들어가는 비용은 상태가 2였을 때만 낸다.

`futex_wait`가 예상 값 2를 함께 받는 이유는 잠들기 직전의 틈 때문이다. 스레드 1이 잠들려는 순간 스레드 0이 잠금을 푸는 경우를 따라가 보자.

| 순서 | 사건 | state | 누적 시스템 호출 |
|---:|---|---:|---:|
| 1 | 스레드 0의 CAS 성공, 잠금 획득 | 1 | 0 |
| 2 | 스레드 1의 CAS 실패 | 1 | 0 |
| 3 | 스레드 1의 swap이 1을 돌려줌 | 2 | 0 |
| 4 | 스레드 0의 swap이 2를 돌려줌, 잠금 해제 | 0 | 0 |
| 5 | 스레드 0의 futex_wake, 잠든 스레드가 없음 | 0 | 1 |
| 6 | 스레드 1의 futex_wait, 값이 2가 아니므로 바로 반환 | 0 | 2 |
| 7 | 스레드 1의 swap이 0을 돌려줌, 잠금 획득 | 2 | 2 |

값을 비교하지 않고 6번에서 잠들었다면, 깨우는 신호는 이미 지나갔고 잠금은 열려 있는데 스레드 1은 깨어나지 못한다. futex는 값을 비교하고 잠드는 과정을 같은 futex에 대한 다른 연산과 섞이지 않게 처리한다. 조건변수의 `wait`가 잠금 해제와 잠들기를 묶는 것과 같은 문제를 푸는 셈이다.

glibc의 POSIX 뮤텍스도 futex 위에 만들어진다. 다만 재귀 잠금이나 우선순위 상속 같은 종류를 함께 다루므로 위의 짧은 코드보다 복잡하다.

## 동기화를 두고 자주 하는 착각

`volatile`을 붙이면 `count++`가 안전해진다는 생각은 틀렸다. Java의 `volatile`은 쓰기와 읽기 사이의 가시성을 보장하지만, 읽고 더하고 쓰는 세 단계를 하나로 묶지 않는다. C의 `volatile`은 스레드 사이의 happens-before 관계도 만들지 않으므로 동기화 도구로 쓸 수 없다.

GIL이 있는 CPython이라고 해서 잠금이 필요 없는 것도 아니다. GIL은 한 시점에 바이트코드를 실행하는 스레드를 하나로 제한한다. `count += 1`은 여러 바이트코드로 나뉘고, 언어는 그 사이에 스레드가 바뀌지 않는다고 약속하지 않는다. 어떤 버전에서 틀린 값이 잘 나오지 않더라도 보장으로 삼을 수 없다.

데이터 경쟁을 모두 없애도 경쟁 상태는 남을 수 있다. 앞의 `AtomicLong` 이체에는 데이터 경쟁이 없지만 중간의 합은 틀린다. "비어 있는지 확인"과 "꺼내기"가 각각 원자적인 큐도 두 호출 사이에 틈이 있다. 보호할 단위는 변수가 아니라 불변식이다.

잠금은 그 자체로 느리다는 말도 정확하지 않다. 경쟁이 없는 futex 기반 잠금은 원자 연산 몇 번으로 끝난다. 비용이 커지는 것은 여러 스레드가 같은 잠금에 몰려 기다리고, 잠들고, 캐시 라인을 주고받을 때다. 잠금을 없애기보다 임계 구역을 줄이거나 자료를 나누는 편이 효과적인 경우가 많다.

교착에 뮤텍스가 꼭 필요한 것도 아니다. 크기가 제한된 스레드 풀에서 모든 작업이 같은 풀에 새 작업을 넣고 결과를 기다리면, 새 작업을 실행할 스레드가 없어 전체가 멈춘다. 반대로 대기 그래프에 고리가 있다고 늘 교착인 것도 아니다. 자원이 종류마다 하나뿐이면 고리가 곧 교착이지만, 허가증이 여러 장인 세마포어라면 고리 밖의 스레드가 한 장을 돌려주어 풀릴 수 있다.

교착이 생긴 뒤의 처리도 환경마다 다르다. PostgreSQL은 교착을 감지하면 트랜잭션 하나를 취소하고 변경을 되돌린다. 일반 뮤텍스에는 되돌릴 기록이 없으므로 보통 이런 회복을 기대할 수 없고, 잠금 순서로 미리 막아야 한다. 트랜잭션이 되돌릴 수 있는 이유는 [트랜잭션 격리 수준과 MVCC](/posts/cs-transaction-mvcc/)에서 이어진다.

마지막으로, 테스트가 여러 번 통과했다는 사실은 경쟁 상태가 없다는 증거로 약하다. 테스트는 그때 나타난 순서만 확인한다. 어떤 잠금이 어떤 불변식을 보호하는지, 잠금을 어떤 순서로 얻는지를 코드에 적어 두면 나타나지 않은 순서까지 따져 볼 수 있다.

## 잠금과 버전이 등장하는 다른 글

- [TigerVector](/posts/tigervector/): 여러 스레드가 인덱스를 갱신할 때 ID 범위를 나누어 같은 ID의 변경 순서를 지키고, 실행 중인 모든 트랜잭션에서 새 스냅샷이 보일 때까지 기존 스냅샷을 지우지 않는다.
- [스마트 데이터 이해 및 활용 3일차](/posts/skala-smart-data-day3/): 데이터베이스의 행 잠금과 같은 순서로 자원 잡기, 교착으로 취소된 트랜잭션의 재시도, CAS와 같은 모양의 버전 기반 낙관적 잠금을 SQL로 다룬다.
- [Java, SpringBoot, Rest API 구현 1일차](/posts/skala-java-springboot-day1/): 여러 스레드가 같은 계좌에서 출금할 때 잔액 확인과 차감을 `synchronized`로 묶는다.

## 참고문헌

- Remzi H. Arpaci-Dusseau, Andrea C. Arpaci-Dusseau, *Operating Systems: Three Easy Pieces*, 교재. <https://pages.cs.wisc.edu/~remzi/OSTEP/>
- E. G. Coffman, M. Elphick, A. Shoshani, *System Deadlocks*, ACM Computing Surveys 1971. <https://doi.org/10.1145/356586.356588>
- Linux man-pages, *futex(7)*, 매뉴얼. <https://man7.org/linux/man-pages/man7/futex.7.html>
- Oracle, *The Java Language Specification, Chapter 17: Threads and Locks*, Java SE 21. <https://docs.oracle.com/javase/specs/jls/se21/html/jls-17.html>
