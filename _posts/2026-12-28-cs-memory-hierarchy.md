---
title: "메모리 계층과 지역성"
date: 2026-12-28 05:01:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, computer-architecture, memory-hierarchy, cache, locality, flashattention]
description: "캐시 라인과 집합 연관 구조에서 순회 순서별 미스 횟수를 세고, 블록 행렬곱과 false sharing, FlashAttention의 타일링을 데이터 이동 비용으로 설명한다."
permalink: /posts/cs-memory-hierarchy/
math: true
---

[FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/)은 근사를 쓰지 않고 원래 어텐션과 수학적으로 같은 값을 계산한다. 연산량도 그대로 $O(N^2d)$이다. 달라진 것은 계산 순서이며, 결과에는 그에 따른 [부동소수점](/posts/cs-floating-point/) 반올림 차이만 생길 수 있다. 논문이 제시한 GPU의 메모리 계층에서 온칩 SRAM은 19TB/s에 20MB이고, HBM은 1.5TB/s에 40GB다. FlashAttention은 행렬을 SRAM에 들어가는 조각으로 나누어 $N\times N$ 중간 행렬이 HBM을 오가지 않게 한다. 논문은 GPT-2의 어텐션 계산이 PyTorch 구현보다 7.6배 빨라졌다고 보고한다.

같은 계산이 순서만으로 빨라지는 이유는 메모리가 하나의 균일한 배열이 아니기 때문이다. 이 글은 캐시가 데이터를 옮기는 단위와 규칙을 정의하고, 그 규칙에서 미스 횟수를 직접 세어 행렬 순회, 블록 행렬곱, 어텐션 타일링의 비용을 구한다.

## 큰 메모리일수록 멀고 느리다

프로세서는 여러 종류의 메모리를 층으로 쌓아 쓴다. 빠른 메모리는 비트당 비용과 면적이 크고, 용량을 키우면 신호가 지나는 거리와 선택 회로가 늘어 느려진다. 큰 용량과 짧은 지연 시간을 한 장치로 함께 얻기 어려우므로, 작고 빠른 층이 크고 느린 층의 일부를 복사해 둔다. 이 구조가 **메모리 계층(memory hierarchy)**이다.

아래 값은 기기마다 다르므로 자릿수로만 읽어야 한다.

| 계층 | 용량의 자릿수 | 지연 시간의 자릿수 | 무엇을 둘지 정하는 주체 |
|---|---|---|---|
| 레지스터 | 수백 B~수 KiB | 1사이클 안팎 | 컴파일러 |
| L1 캐시 | 수십 KiB | 수 사이클 | 하드웨어 |
| L2 캐시 | 수백 KiB~수 MiB | 십수 사이클 | 하드웨어 |
| 마지막 수준 캐시 | 수 MiB~수백 MiB | 수십 사이클 | 하드웨어 |
| DRAM | 수 GiB~수 TiB | 백 ns 안팎 | 운영체제와 프로그램 |
| SSD | 수백 GiB~수 TiB | 수십~수백 µs | 운영체제와 프로그램 |
| 하드디스크 | 수 TiB 이상 | 수 ms | 운영체제와 프로그램 |

DRAM이 디스크의 캐시로 쓰이는 부분은 [가상 메모리와 페이징](/posts/cs-virtual-memory/)과 [페이지 캐시와 비동기 I/O](/posts/cs-io-async/)에서 다룬다.

계층을 비교할 때는 지연 시간(latency)과 대역폭(bandwidth)을 구분해야 한다. 지연 시간은 요청 하나가 첫 데이터를 받기까지의 시간이고, 대역폭은 단위 시간에 옮기는 양이다. 지연 시간이 $L$, 대역폭이 $\beta$이면 $n$바이트를 한 번에 옮기는 시간을 다음처럼 근사한다.

$$
T(n)=L+\frac{n}{\beta}
$$

$L$이 100 ns, $\beta$가 50 GB/s라고 가정한다. 50 GB/s는 1 ns에 50 B를 옮기는 속도다.

- 64 B를 옮기면 $100+1.28=101.28$ ns다. 거의 전부가 지연 시간이다.
- 1 MiB를 옮기면 $100+20971.52=21071.52$ ns다. 거의 전부가 전송 시간이다.

연결 리스트처럼 앞의 값을 읽어야 다음 주소를 아는 접근은 요청을 겹칠 수 없다. 64 B마다 101.28 ns가 걸리므로 실제 속도는 약 0.632 GB/s에 그친다. 50 GB/s를 다 쓰려면 지연 시간 100 ns 동안 도착할 $100\times50=5000$ B를 미리 요청해 두어야 한다. 64 B 단위로는 $5000/64=78.125$이므로 적어도 79개의 요청이 동시에 진행 중이어야 한다. 대역폭이 큰 메모리도 요청을 겹치지 못하면 느리다.

## 캐시 라인과 두 가지 지역성

캐시는 바이트나 변수 단위로 데이터를 옮기지 않는다. 메모리를 고정된 크기의 블록으로 나누고 블록 하나를 통째로 옮긴다. 이 단위가 **캐시 라인(cache line)**이다. x86-64 프로세서의 캐시 라인은 보통 64 B이고, 128 B를 쓰는 프로세서도 있다. 라인은 자기 크기의 배수인 주소에서 시작한다. 8 B인 `double` 하나를 읽으면 같은 라인의 이웃 값 7개도 함께 올라온다.

찾는 라인이 캐시에 있으면 적중, 없으면 캐시 미스(cache miss)다. 캐시가 효과를 내는 이유는 프로그램의 접근이 고르게 흩어지지 않고 두 가지 경향을 보이기 때문이다.

- 시간 지역성(temporal locality): 방금 쓴 주소를 곧 다시 쓴다. 합을 누적하는 변수나 반복문의 명령어가 그렇다.
- 공간 지역성(spatial locality): 방금 쓴 주소의 근처를 곧 쓴다. 배열을 앞에서부터 훑는 경우가 그렇다.

지역성은 데이터의 성질이 아니라 접근 순서의 성질이다. 캐시보다 훨씬 큰 `double` 배열을 $s$칸 간격으로 한 번 훑는다고 하자. 64 B 라인에는 8개가 들어가므로 접근당 미스율은 다음과 같다.

$$
m(s)=\min\left(1,\ \frac{s}{8}\right)
$$

간격이 1, 2, 4, 8이면 미스율은 1/8, 1/4, 1/2, 1이다. 간격이 8을 넘으면 접근마다 새 라인을 만나므로 1에서 더 커지지 않는다. 간격 8로 훑으면 읽는 원소는 1/8로 줄지만 옮기는 라인 수는 간격 1과 같다.

자료 구조의 배치도 공간 지역성을 정한다. numpy의 연속 배열은 값 자체를 이어서 저장한다. CPython의 `list`는 객체를 가리키는 포인터를 이어서 저장하므로, 포인터를 순서대로 읽어도 실제 `float` 객체들이 메모리에서 붙어 있다는 보장이 없다.

## 집합 연관 캐시의 탐색과 교체

캐시는 요청한 라인이 어디 있는지 빠르게 찾아야 한다. 모든 자리를 비교하면 회로가 커지고, 주소마다 자리를 하나로 고정하면 같은 자리를 쓰는 라인끼리 서로 밀어낸다. 집합 연관(set-associative) 캐시는 그 중간이다. 캐시를 $S$개 집합으로 나누고, 집합마다 라인을 $E$개까지 둔다. 자리 하나를 웨이(way)라고 부른다. 라인 크기가 $B$이면 용량은 $S\times E\times B$다.

주소는 세 부분으로 나뉜다.

```text
주소 = [ 태그 | 집합 번호: log2(S)비트 | 라인 안 오프셋: log2(B)비트 ]

블록 번호 = 주소 / B
집합 번호 = 블록 번호 mod S
태그      = 블록 번호 / S
```

집합 번호로 집합 하나를 고른 뒤 그 안의 태그 $E$개만 비교한다. $E=1$이면 직접 사상(direct-mapped), $S=1$이면 완전 연관(fully associative) 캐시다. 집합이 가득 찼을 때 새 라인이 들어오면 하나를 내보내야 한다. 교과서에서 기준으로 삼는 교체 정책은 가장 오래 쓰지 않은 라인을 내보내는 LRU(least recently used)다.

집합 2개, 2-way, 16 B 라인인 64 B 캐시에서 주소 0, 8, 32, 0, 64, 16, 32, 8을 차례로 읽어 본다. 집합의 내용은 태그를 오래된 것부터 적었다.

| 순서 | 주소 | 블록 | 집합 | 태그 | 결과 | 집합 0 | 집합 1 |
|---:|---:|---:|---:|---:|---|---|---|
| 1 | 0 | 0 | 0 | 0 | 미스 | 0 | 빔 |
| 2 | 8 | 0 | 0 | 0 | 적중 | 0 | 빔 |
| 3 | 32 | 2 | 0 | 1 | 미스 | 0, 1 | 빔 |
| 4 | 0 | 0 | 0 | 0 | 적중 | 1, 0 | 빔 |
| 5 | 64 | 4 | 0 | 2 | 미스, 태그 1을 내보냄 | 0, 2 | 빔 |
| 6 | 16 | 1 | 1 | 0 | 미스 | 0, 2 | 0 |
| 7 | 32 | 2 | 0 | 1 | 미스, 태그 0을 내보냄 | 2, 1 | 0 |
| 8 | 8 | 0 | 0 | 0 | 미스, 태그 2를 내보냄 | 1, 0 | 0 |

적중 2번, 미스 6번이다. 2번 접근은 공간 지역성, 4번 접근은 시간 지역성에서 나온 적중이다. 4번 접근이 태그 0을 최근 위치로 옮겼기 때문에 5번에서 태그 1이 나갔다. 들어온 순서만 보는 FIFO였다면 태그 0이 나갔을 것이다.

미스는 원인에 따라 세 가지로 나눈다.

- 필수 미스(compulsory miss): 라인을 처음 만날 때 생긴다. 위에서는 블록 0, 2, 4, 1의 첫 접근 4번이다.
- 용량 미스(capacity miss): 같은 용량의 완전 연관 LRU 캐시에서도 생기는, 첫 접근이 아닌 미스다.
- 충돌 미스(conflict miss): 완전 연관이라면 적중했지만 집합이 겹쳐 생긴 미스다.

위 추적에 나온 서로 다른 블록은 4개이고 캐시도 4라인이다. 완전 연관이었다면 필수 미스 4번으로 끝난다. 따라서 7번과 8번은 충돌 미스다. 집합 1에는 빈자리가 있었지만 집합 0으로 가는 라인은 그 자리를 쓰지 못했다.

32 KiB, 8-way, 64 B 라인인 캐시로 옮기면 집합은 64개이고, $64\times64=4096$ B 떨어진 주소들은 같은 집합에 들어간다. 이 간격으로 놓인 라인 9개를 차례로 되풀이해 읽으면 데이터는 576 B뿐인데 LRU에서는 매번 미스가 난다. 8개까지는 첫 접근 뒤 모두 적중한다.

완전 연관이어도 비슷한 절벽이 있다. 용량이 $Z$라인인 LRU 캐시에서 $Z$개 라인을 순환하면 첫 바퀴 뒤에는 모두 적중하지만, $Z+1$개를 순환하면 다음에 쓸 라인을 직전에 내보내므로 모두 미스다. 일정 구간에서 실제로 쓰는 데이터의 모음을 작업 집합(working set)이라고 한다. 작업 집합이 용량을 넘는 지점에서 성능이 완만하게 나빠지지 않고 급히 무너질 수 있는 이유가 여기에 있다.

쓰기에도 규칙이 필요하다. 흔한 방식은 라인을 먼저 캐시로 가져온 뒤 고치고(write-allocate), 고친 라인을 내보낼 때 아래 계층에 쓰는 것(write-back)이다. 이 방식에서는 저장 미스도 라인 읽기를 일으키고, 고친 라인은 나중에 쓰기를 한 번 더 만든다. 쓸 때마다 아래 계층에도 바로 반영하는 방식은 write-through라고 한다.

## 순회 순서가 정하는 미스 횟수와 평균 접근 시간

C 배열과 numpy의 기본 배열은 행 우선(row-major)으로 저장된다. $n\times n$ 행렬에서 $a_{ij}$의 위치는 $i\cdot n+j$번째다. 라인 하나에 원소 $w$개가 들어가고, 행렬이 라인 경계에서 시작하며, $n$이 $w$의 배수라고 하자. 행렬은 캐시보다 훨씬 크다.

행 우선 순회는 라인 하나의 원소 $w$개를 잇달아 쓴다. 라인마다 한 번만 미스가 나므로 횟수는 다음과 같다.

$$
Q_{\text{row}}=\frac{n^2}{w}
$$

열 우선 순회는 $a_{ij}$ 다음에 $a_{i+1,j}$를 읽는다. 같은 라인의 이웃 $a_{i,j+1}$로 돌아오기까지 다른 행의 라인 $n-1$개를 거친다. 완전 연관 LRU 캐시가 라인 $n$개를 담지 못하면 돌아왔을 때 그 라인은 이미 나갔다.

$$
Q_{\text{col}}=n^2
$$

반대로 라인 $n$개가 모두 남아 있으면 열 우선도 $n^2/w$번이다. 열 우선이 느린 것은 순서 자체의 성질이 아니라 저장 순서와 캐시 용량이 함께 만든 결과다.

아래 프로그램은 64라인(4 KiB) 캐시로 이를 센다. $n=128$, $w=8$이면 식의 값은 행 우선 2048번, 열 우선 16384번이다. 여기에 두 가지 비교를 더했다.

- $8\times8$ 타일 안에서만 열 우선으로 도는 순회. 타일 하나는 라인 8개이므로 이 8개가 함께 남으면 미스는 $n^2/w$로 돌아온다.
- 용량은 같고 연관도만 다른 캐시. $n=128$에서 위아래로 이웃한 행은 16라인 떨어져 있다. 집합이 64개인 직접 사상 캐시에서는 타일의 8개 행이 집합 4개에 몰려 서로 밀어낸다. 행마다 원소 8개를 덧대면 간격이 17라인이 되어 8개 행이 서로 다른 집합으로 간다.

```python
from collections import OrderedDict


class Cache:
    """집합마다 태그를 오래된 순서로 보관하는 LRU 캐시."""

    def __init__(self, sets, ways, line=64):
        self.sets, self.ways, self.line = sets, ways, line
        self.tags = [OrderedDict() for _ in range(sets)]
        self.hits = self.misses = 0

    def access(self, addr):
        block = addr // self.line
        slot = self.tags[block % self.sets]
        tag = block // self.sets
        if tag in slot:
            slot.move_to_end(tag)        # 가장 최근에 쓴 태그로 갱신
            self.hits += 1
            return
        self.misses += 1
        if len(slot) == self.ways:
            slot.popitem(last=False)     # 가장 오래 쓰지 않은 태그를 내보냄
        slot[tag] = None


def by_row(n):
    return ((i, j) for i in range(n) for j in range(n))


def by_col(n):
    return ((i, j) for j in range(n) for i in range(n))


def by_tile(n, b):                       # 타일 안에서는 열 우선
    return ((i, j)
            for ii in range(0, n, b) for jj in range(0, n, b)
            for j in range(jj, jj + b) for i in range(ii, ii + b))


def misses(order, stride, sets, ways):
    cache = Cache(sets, ways)
    for i, j in order:
        cache.access((i * stride + j) * 8)   # 8 B 원소, 행 우선 저장
    return cache.misses


trace = Cache(sets=2, ways=2, line=16)
for addr in (0, 8, 32, 0, 64, 16, 32, 8):
    trace.access(addr)
print(f"손 추적: 적중 {trace.hits}, 미스 {trace.misses}")

n = 128
print(f"n=128 접근 횟수: {n * n}")
print("n=128 8-way, 행 우선:", misses(by_row(n), n, 8, 8))
print("n=128 8-way, 열 우선:", misses(by_col(n), n, 8, 8))
print("n=128 8-way, 8x8 타일:", misses(by_tile(n, 8), n, 8, 8))
print("n=128 직접 사상, 8x8 타일:", misses(by_tile(n, 8), n, 64, 1))
print("n=128 직접 사상, 8x8 타일, 행 덧댐:",
      misses(by_tile(n, 8), n + 8, 64, 1))
print("n=64 8-way, 열 우선:", misses(by_col(64), 64, 8, 8))
print("n=64 완전 연관, 열 우선:", misses(by_col(64), 64, 1, 64))
```

```text
손 추적: 적중 2, 미스 6
n=128 접근 횟수: 16384
n=128 8-way, 행 우선: 2048
n=128 8-way, 열 우선: 16384
n=128 8-way, 8x8 타일: 2048
n=128 직접 사상, 8x8 타일: 16384
n=128 직접 사상, 8x8 타일, 행 덧댐: 2048
n=64 8-way, 열 우선: 4096
n=64 완전 연관, 열 우선: 512
```

모든 줄의 접근 횟수는 $n$이 같으면 같다. 달라지는 것은 순서, 연관도, 행 간격뿐이다. 마지막 두 줄은 용량만 보고 판단할 수 없음을 보인다. $n=64$이면 한 열이 쓰는 라인은 64개로 캐시 용량과 같지만, 행 간격이 8라인이라 집합이 8개인 캐시에서는 64개가 모두 한 집합으로 간다.

미스 횟수를 시간으로 바꾸는 식이 평균 접근 시간(average memory access time, AMAT)이다. L1과 L2의 접근 시간이 $t_1,t_2$, 메모리의 추가 시간이 $t_M$이고, $m_1$은 L1 미스율, $m_2$는 L1에서 미스가 난 접근 가운데 L2에서도 미스가 난 비율이다.

$$
\text{AMAT}=t_1+m_1\,(t_2+m_2\,t_M)
$$

$t_1=4$, $t_2=14$, $t_M=200$사이클이라고 가정하고 $w=8$인 순회를 넣는다.

| 상황 | $m_1$ | $m_2$ | 평균 접근 시간 |
|---|---:|---:|---:|
| 행 우선 | 1/8 | 1 | 30.75사이클 |
| 열 우선, 라인 $n$개가 L2에는 남음 | 1 | 1/8 | 43사이클 |
| 열 우선, 라인 $n$개가 L2에도 남지 못함 | 1 | 1 | 218사이클 |

적중률보다 미스율을 보는 편이 비용을 가늠하기 쉽다. L1만 있고 미스 비용이 200사이클이면, 적중률 97%의 평균은 $4+0.03\times200=10$사이클이고 99%는 $4+0.01\times200=6$사이클이다. 적중률의 차이는 2%포인트지만 미스는 3분의 1로 줄었다.

실제 기기에서 두 순서의 시간을 비교한다. 행렬은 `int32_t` 4800×4800, 약 92 MB다. 한 라인에 원소 16개가 들어간다. 열 하나를 지나는 동안 라인 4800개, 곧 300 KiB를 건드리므로 수십 KiB인 L1에는 남지 못한다. 행 하나가 19200 B라서 열 우선 접근은 매번 다른 페이지로 넘어간다. 이때 생기는 주소 변환 비용은 [가상 메모리와 페이징](/posts/cs-virtual-memory/)에서 다룬다. 두 순서는 같은 함수를 부르고, 바깥과 안쪽 반복문의 인덱스 간격만 서로 바꾼다. 시간을 잰 환경은 Intel Core Ultra 5 226V, Linux 7.0, CPython 3.11.15, GCC 15.2.0 `-O2`, OpenJDK 21이다.

```c
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N = 4800, REPEAT = 5 };

typedef int64_t (*sum_fn)(const int32_t *, size_t, size_t);

/* 행 우선은 (outer, inner) = (N, 1), 열 우선은 (1, N)이다. */
static int64_t sum_strided(const int32_t *a, size_t outer, size_t inner) {
    volatile size_t step = inner;   /* 접근마다 간격을 다시 읽는다 */
    int64_t s = 0;
    for (size_t p = 0; p < N; p++) {
        size_t at = p * outer;
        for (size_t q = 0; q < N; q++) {
            s += a[at];
            at += step;
        }
    }
    return s;
}

static double now_ms(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

/* volatile 함수 포인터: 부를 함수를 실행 중에 읽으므로
   두 순서가 컴파일된 함수 하나를 함께 쓴다. */
static double best_ms(sum_fn volatile fn, const int32_t *a,
                      size_t outer, size_t inner, int64_t *sum) {
    double best = 0.0;
    for (int r = 0; r < REPEAT; r++) {
        double start = now_ms();
        *sum = fn(a, outer, inner);
        double elapsed = now_ms() - start;
        if (r == 0 || elapsed < best) best = elapsed;
    }
    return best;
}

int main(void) {
    size_t count = (size_t)N * N;
    int32_t *a = aligned_alloc(64, count * sizeof *a);
    if (a == NULL) {
        perror("aligned_alloc");
        return EXIT_FAILURE;
    }
    for (size_t k = 0; k < count; k++) a[k] = (int32_t)(k % 7);

    int64_t row_sum = 0, col_sum = 0;
    double row = best_ms(sum_strided, a, N, 1, &row_sum);
    double col = best_ms(sum_strided, a, 1, N, &col_sum);
    free(a);

    printf("덧셈 횟수(순서마다 같음): %zu\n", count);
    printf("두 합이 같다: %s\n", row_sum == col_sum ? "참" : "거짓");
    printf("측정 행 우선 최솟값: %.2f ms\n", row);
    printf("측정 열 우선 최솟값: %.2f ms\n", col);
    printf("측정 열 우선/행 우선: %.1f배\n", col / row);
    printf("판정 열 우선이 1.5배 넘게 느리다: %s\n",
           col > 1.5 * row ? "참" : "거짓");
    return 0;
}
```

```text
덧셈 횟수(순서마다 같음): 23040000
두 합이 같다: 참
측정 행 우선 최솟값: 8.83 ms
측정 열 우선 최솟값: 62.35 ms
측정 열 우선/행 우선: 7.1배
판정 열 우선이 1.5배 넘게 느리다: 참
```

두 호출은 같은 원소를 같은 횟수만큼 더하고 같은 합을 낸다. 다만 함수가 하나라는 것만으로 실행되는 명령까지 같다고 할 수는 없다. 컴파일러는 간격이 1인지 실행 중에 검사해 연속 접근만 벡터 명령으로 처리하는 반복문을 따로 만들 수 있고, 그러면 메모리 접근의 차이에 명령 수의 차이가 섞인다. 안쪽 간격을 `volatile` 변수에 두고 접근마다 다시 읽게 한 것은 이를 막기 위해서다. 컴파일러는 다음에 읽을 간격도 1이라고 가정할 수 없으므로 두 호출은 같은 반복문을 돌고, 시간 차이는 접근 순서에서 온다. 이 차이에는 라인 미스와 주소 변환 비용이 함께 들어 있다.

## 블록 행렬곱의 미스 횟수 유도

순회는 원소를 한 번씩만 쓰므로 필수 미스 $n^2/w$가 바닥이다. 행렬곱은 같은 원소를 $n$번씩 쓴다. 재사용이 많은 만큼 순서를 바꿔 줄일 수 있는 폭도 크다.

$C=AB$를 구하는 세 가지 순서를 비교한다. 모두 곱셈과 덧셈을 $n^3$번씩, 합쳐 $2n^3$번 한다.

```text
ijk  : for i, for j: s = 0; for k: s += A[i][k] * B[k][j];  C[i][j] = s
ikj  : for i, for k: r = A[i][k]; for j: C[i][j] += r * B[k][j]
블록 : for ii, jj, kk를 b 간격으로: b×b 블록 셋에 대해 곱을 누적
```

캐시는 완전 연관 LRU이고 용량은 $Z$라인이다. 구체적인 값은 $n=2048$, $w=8$, $Z=1536$(96 KiB)으로 둔다. 행렬 하나는 32 MiB다.

ijk 순서에서 $(i,j)$ 하나를 계산할 때 $A$의 행은 라인 $n/w=256$개, $B$의 열은 라인 $n=2048$개를 쓴다. 합이 1536을 넘으므로 다음 $j$로 갈 때 재사용할 라인이 남아 있지 않다. $C$는 $(i,j)$마다 한 번 미스가 난다.

$$
Q_{ijk}=n^3+\frac{n^3}{w}+n^2
$$

ikj 순서에서는 $B$도 행 방향으로 읽는다. $C$의 행 256라인과 $B$의 행 256라인은 함께 캐시에 들어가므로 $C$의 행은 $k$가 바뀌어도 남는다. $B$는 전체가 들어가지 않아 $i$마다 다시 읽는다.

$$
Q_{ikj}=\frac{n^3}{w}+\frac{2n^2}{w}
$$

블록 방식은 행렬을 $b\times b$ 블록으로 나눈다. 블록 곱 하나는 $A,B,C$의 블록을 하나씩 쓰고, 블록 하나는 $b^2/w$라인이다. 세 블록이 함께 들어가는 조건은 $3b^2/w\le Z$다. 이 조건에서는 블록 곱 하나를 하는 동안 만나는 라인이 $Z$개를 넘지 않으므로, 한 번 올라온 라인은 그 블록 곱이 끝날 때까지 나가지 않는다. 따라서 블록 곱 하나의 미스는 많아야 $3b^2/w$번이고, 블록 곱은 $(n/b)^3$개다.

$$
Q_{\text{block}}\le\left(\frac{n}{b}\right)^3\cdot\frac{3b^2}{w}
=\frac{3n^3}{bw}
$$

$b=64$이면 $3\cdot64^2/8=1536$으로 조건을 꼭 채운다. $n^3$에 비례하는 항만 적으면 다음과 같다.

| 순서 | 미스 횟수 식 | $n=2048$일 때 | 옮기는 양 |
|---|---|---:|---:|
| ijk | $n^3(1+1/w)$ | 9,663,676,416 | 576 GiB |
| ikj | $n^3/w$ | 1,073,741,824 | 64 GiB |
| 블록, $b=64$ | $3n^3/(bw)$ | 50,331,648 | 3 GiB |

ijk와 블록 방식의 차이는 192배다. 연산 횟수는 $2n^3$으로 같다.

캐시에 들어가는 원소 수를 $M=Zw$라 하고 $b=\sqrt{M/3}$으로 잡으면 상한은 $3\sqrt3\,n^3/(w\sqrt M)$이 된다. 캐시를 4배로 키우면 이동량이 절반으로 준다는 뜻이다. 용량에 비례해 줄지 않는 이유는 블록의 넓이가 4배가 되어도 한 변은 2배만 늘기 때문이다.

세 블록이 모두 들어가야 한다는 조건은 충분조건이다. 블록 안을 어떤 순서로 도느냐에 따라 실제로 동시에 필요한 라인은 더 적을 수 있다. 반대로 집합 연관 캐시에서는 용량이 충분해도 블록의 행들이 같은 집합에 몰릴 수 있다. 행렬곱 라이브러리가 블록을 연속된 버퍼에 복사해 놓고 계산하는 기법(packing)을 쓰는 이유 가운데 하나다.

## 값을 공유하지 않아도 생기는 false sharing

코어마다 자기 캐시가 있으면 같은 라인의 사본이 여러 개 생긴다. 캐시 일관성(cache coherence) 규약은 이 사본들이 어긋나지 않게 한다. MESI 계열 규약에서 코어가 라인에 쓰려면 그 라인을 독점해야 하고, 다른 코어의 사본은 무효가 된다. 규약이 추적하는 단위는 변수가 아니라 캐시 라인이다.

그래서 서로 다른 변수라도 같은 라인에 있으면 코어끼리 라인을 빼앗는다. 이것이 **false sharing**이다. 코어 0은 `x`에만, 코어 1은 `y`에만 쓰고 두 변수가 한 라인에 있다고 하자. M은 고친 라인을 독점한 상태, I는 유효한 사본이 없는 상태다.

| 단계 | 동작 | 코어 0의 라인 | 코어 1의 라인 | 라인의 이동 |
|---:|---|---|---|---|
| 0 | 시작 | I | I | 없음 |
| 1 | 코어 0이 `x`에 쓴다 | M | I | 메모리에서 코어 0으로 |
| 2 | 코어 1이 `y`에 쓴다 | I | M | 코어 0에서 코어 1로 |
| 3 | 코어 0이 `x`에 쓴다 | M | I | 코어 1에서 코어 0으로 |
| 4 | 코어 1이 `y`에 쓴다 | I | M | 코어 0에서 코어 1로 |

두 코어가 번갈아 $k$번씩 쓰면 라인은 $2k$번 이동한다. 두 변수를 다른 라인에 두면 처음 한 번씩, 모두 2번만 이동한다. 실제로는 한 코어가 라인을 쥔 동안 쓰기를 여러 번 끝낼 수 있어 횟수가 이보다 적을 수 있다.

아래 프로그램은 스레드 4개가 각자의 카운터를 원자적으로 늘린다. 한 번은 네 카운터를 `long` 배열의 이웃한 칸에 두고, 한 번은 16칸(128 B)씩 떨어뜨린다. JVM은 배열의 시작을 캐시 라인 경계에 맞춘다고 보장하지 않는다. 그래도 이웃한 네 칸은 32 B라서 라인 두 개까지만 걸치고, 적어도 두 카운터가 한 라인에 함께 놓인다. 앞의 16칸을 비운 것은 배열 길이가 든 헤더와 카운터를 다른 라인에 두기 위해서다.

```java
import java.util.concurrent.atomic.AtomicLongArray;

class Main {
    static final int THREADS = 4;
    static final int INCREMENTS = 2_000_000;
    static final int ROUNDS = 5;
    static final int BASE = 16;      // 배열 헤더와 떨어뜨리는 여백
    static final int LENGTH = 96;

    static long run(AtomicLongArray counters, int stride)
            throws InterruptedException {
        Thread[] workers = new Thread[THREADS];
        for (int t = 0; t < THREADS; t++) {
            final int slot = BASE + t * stride;   // 스레드마다 다른 칸
            workers[t] = new Thread(() -> {
                for (int k = 0; k < INCREMENTS; k++) {
                    counters.getAndIncrement(slot);
                }
            });
        }
        long start = System.nanoTime();
        for (Thread w : workers) {
            w.start();
        }
        for (Thread w : workers) {
            w.join();
        }
        return System.nanoTime() - start;
    }

    static long total(AtomicLongArray counters) {
        long sum = 0;
        for (int i = 0; i < counters.length(); i++) {
            sum += counters.get(i);
        }
        return sum;
    }

    public static void main(String[] args) throws InterruptedException {
        long expected = (long) THREADS * INCREMENTS;
        long near = Long.MAX_VALUE;
        long far = Long.MAX_VALUE;
        boolean correct = true;
        for (int r = 0; r < ROUNDS; r++) {
            AtomicLongArray packed = new AtomicLongArray(LENGTH);
            AtomicLongArray spread = new AtomicLongArray(LENGTH);
            near = Math.min(near, run(packed, 1));
            far = Math.min(far, run(spread, 16));
            correct &= total(packed) == expected && total(spread) == expected;
        }
        System.out.println("증가 횟수(배치마다 같음): " + expected);
        System.out.println("두 배치의 합계가 모두 맞다: " + (correct ? "참" : "거짓"));
        System.out.printf("측정 붙인 카운터 최솟값: %.1f ms%n", near / 1e6);
        System.out.printf("측정 떨어뜨린 카운터 최솟값: %.1f ms%n", far / 1e6);
        System.out.println("판정 붙인 쪽이 2배 넘게 느리다: "
                + (near > 2 * far ? "참" : "거짓"));
    }
}
```

```text
증가 횟수(배치마다 같음): 8000000
두 배치의 합계가 모두 맞다: 참
측정 붙인 카운터 최솟값: 105.8 ms
측정 떨어뜨린 카운터 최솟값: 10.4 ms
판정 붙인 쪽이 2배 넘게 느리다: 참
```

합계는 두 배치에서 모두 정확하다. false sharing은 결과를 틀리게 하지 않고 느리게만 한다. 값이 틀어지는 문제는 [동기화와 교착상태](/posts/cs-synchronization/)에서 다루는 경쟁 상태이며, 카운터를 떨어뜨린다고 해결되지 않는다.

해결책은 스레드가 자주 쓰는 변수를 서로 다른 라인에 두거나, 스레드마다 지역 변수에 누적한 뒤 마지막에 한 번 합치는 것이다. 여러 코어가 읽기만 하는 라인은 사본을 함께 가질 수 있으므로 이런 문제가 없다.

## 데이터 이동이 시간을 정하는 조건

### 연산 시간과 이동 시간 가운데 긴 쪽

행렬곱의 세 순서는 연산량이 같은데 이동량이 최대 192배 차이 났다. 이 차이가 시간에 어떻게 나타나는지는 루프라인(roofline) 모델로 볼 수 있다. 연산량을 $W$ FLOP, 메모리와 주고받는 양을 $Q$바이트, 최대 연산 속도를 $P$, 메모리 대역폭을 $\beta$라 하자. 계산과 전송이 완전히 겹쳐 진행되어도 둘 중 긴 쪽보다 빨리 끝날 수는 없다.

$$
T\ge\max\left(\frac{W}{P},\ \frac{Q}{\beta}\right)
$$

$I=W/Q$를 연산 강도(operational intensity)라고 한다. 바이트 하나를 옮겨 와서 연산을 몇 번 하는지를 뜻한다. 위 식을 속도로 바꾸면 도달 가능한 성능은 $\min(P,\ I\beta)$다. $I$가 $P/\beta$보다 작으면 연산 장치를 늘려도 이 한계는 오르지 않는다.

$P=100$ GFLOP/s, $\beta=50$ GB/s라고 가정한다. 경계는 $P/\beta=2$ FLOP/B다. $n=2048$ 행렬곱의 연산량은 $2n^3=17{,}179{,}869{,}184$ FLOP이다. 고친 라인을 되돌려 쓰는 양은 빼고 앞 표의 이동량만 넣었다.

| 순서 | $I$ (FLOP/B) | $W/P$ | $Q/\beta$ | 시간의 하한 |
|---|---:|---:|---:|---:|
| ijk | 0.028 | 0.172 s | 12.370 s | 12.370 s |
| ikj | 0.250 | 0.172 s | 1.374 s | 1.374 s |
| 블록, $b=64$ | 5.333 | 0.172 s | 0.064 s | 0.172 s |

ijk와 ikj는 이동이, 블록 방식은 연산이 시간을 정한다. 이동량은 192배 줄었지만 하한은 72배만 줄었다. 블록화로 병목이 연산 쪽으로 넘어갔기 때문이다. 이 지점부터는 이동량을 더 줄여도 하한이 내려가지 않고, [SIMD](/posts/cs-pipeline-simd/)처럼 $P$에 가까이 가는 방법이 필요하다.

### FlashAttention의 타일링에서 HBM 접근량 세기

GPU에서는 HBM이 느린 층, 온칩 SRAM이 빠른 층이다. 커널은 온칩 공유 메모리에 무엇을 올릴지 직접 정한다. 하드웨어가 알아서 라인을 옮기는 CPU 캐시와 관리 주체는 다르지만, 작은 층에 맞게 계산을 쪼개는 원리는 같다. GPU 쪽 구조는 [GPU 실행 모델과 메모리 대역폭](/posts/cs-gpu-execution/)에서 다룬다.

중간 행렬을 HBM에 두는 방식부터 센다. 시퀀스 길이는 $N$, 헤드 차원은 $d$이고 단위는 원소다.

```text
S = Q K^T      : Q, K 읽기 2Nd,   S 쓰기 N^2
P = softmax(S) : S 읽기 N^2,      P 쓰기 N^2
O = P V        : P 읽기 N^2, V 읽기 Nd, O 쓰기 Nd
합계           : 4N^2 + 4Nd
```

FlashAttention의 Algorithm 1은 SRAM 크기 $M$에 맞춰 $K,V$를 $B_c=\lceil M/(4d)\rceil$행씩 자르고 바깥 루프에서 돈다. 바깥 반복은 $T_c=\lceil N/B_c\rceil$번이다. $K,V$는 전체를 통틀어 한 번씩 읽으므로 $2Nd$다. 출력 $O$와 행별 누적값 $\ell,m$은 시작할 때 HBM에서 초기화하므로 $Nd+2N$을 쓴다. 바깥 반복마다 $Q,O,\ell,m$을 읽고 $O,\ell,m$을 다시 쓰는 양은 $3Nd+4N$이다.

$$
2Nd+(Nd+2N)+T_c\,(3Nd+4N)
$$

$T_c\approx 4Nd/M$을 넣으면 가장 큰 항은 $12N^2d^2/M$이다. 중간 행렬을 두는 방식의 $4N^2$과 비교하면 비는 $3d^2/M$이다. $N$은 약분되어 사라지고, $d^2$이 $M$보다 충분히 작을 때 이득이 난다.

$N=4096$, $d=64$, $M=65536$개 원소로 가정하면 $B_c=256$, $T_c=16$이다.

| 항목 | 계산 | 원소 수 |
|---|---|---:|
| 중간 행렬을 HBM에 두는 방식 | $4N^2+4Nd$ | 68,157,440 |
| 타일링, $K,V$ 읽기 | $2Nd$ | 524,288 |
| 타일링, $O,\ell,m$ 초기화 | $Nd+2N$ | 270,336 |
| 타일링, 바깥 반복 1회 | $3Nd+4N$ | 802,816 |
| 타일링, 합계 | $524288+270336+16\times802816$ | 13,639,680 |

이 가정에서 HBM 접근은 약 5.0배 줄어든다. 블록 행렬곱과 다른 점도 있다. 행렬곱은 블록마다 부분합을 더하면 끝나지만, softmax는 행 전체의 최댓값과 합이 있어야 정규화할 수 있다. Algorithm 1은 $m$과 $\ell$을 들고 다니며 이전 출력을 새 기준으로 다시 스케일해 이 문제를 푼다. 타일링은 반복문을 자르는 일이면서, 잘린 조각의 결과를 합칠 수 있게 식을 고치는 일이기도 하다.

## 미스 횟수 모델과 실제 캐시의 차이

미스가 8분의 1이면 시간도 8분의 1이라고 생각하기 쉽다. 평균 접근 시간 식은 접근을 하나씩 순서대로 처리한다고 본다. 실제 프로세서는 서로 의존하지 않는 접근을 겹쳐 진행하고, 규칙적인 접근을 알아채면 다음 라인을 미리 가져온다(prefetch). 순차 접근은 미스 횟수로 예상한 것보다 빠를 수 있고, 열 우선 접근에는 라인 미스 외에 주소 변환 비용이 더 붙을 수 있다. 미스 횟수는 이동량을 정확히 알려 주지만 시간의 비를 그대로 주지는 않는다.

캐시 용량보다 작은 데이터라면 미스가 나지 않는다는 생각도 틀릴 수 있다. 첫 접근의 필수 미스가 있고, 주소가 한 집합에 몰리면 충돌 미스가 난다. 행 길이가 2의 거듭제곱인 행렬을 열 방향으로 읽을 때 자주 드러난다.

복잡도 표기가 같으면 속도도 비슷하다는 판단 역시 조심해야 한다. [복잡도와 분할 상환 분석](/posts/cs-complexity/)의 표준 모델은 메모리 접근 비용을 모두 같은 상수로 둔다. 행렬곱의 세 순서는 모두 $\Theta(n^3)$이지만 이동량이 다르다.

교과서의 단일 LRU 캐시와 실제 하드웨어는 다음 점에서도 다르다.

- 연관도가 높은 캐시는 정확한 LRU 대신 근사하거나 다른 정책을 쓰는 경우가 많다. $Z+1$개 라인을 순환할 때 전부 미스가 난다는 결론은 정확한 LRU에 대한 것이다.
- 아래 수준의 캐시는 대개 물리 주소로 집합을 고른다. 가상 주소에서 이어진 배열도 페이지가 바뀌면 물리 주소는 이어지지 않을 수 있다.
- 마지막 수준 캐시는 여러 코어가 함께 쓰는 경우가 많다. 다른 프로그램이 용량을 차지하면 한 프로그램만 보고 고른 블록 크기가 맞지 않을 수 있다.
- 위아래 수준이 같은 라인을 중복해 두는지는 프로세서마다 다르다. 수준별 용량을 단순히 더해 전체 용량으로 삼을 수 없다.

캐시가 프로그램에 보장하는 것은 속도가 아니라 투명성이다. 순서를 바꾸지 않은 프로그램은 캐시의 크기나 정책이 달라져도 같은 값을 읽는다. 그래서 블록 크기는 정확성 조건이 아니라 조정 값이고, 이론값에서 시작해 대상 기기에서 재어 정한다.

## 지역성이 설계에 드러난 논문들

- [FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/)은 $K,V$ 블록을 바깥 루프, $Q$ 블록을 안쪽 루프에 두어 SRAM 안에서 부분 softmax를 끝내고, $N\times N$ 행렬을 HBM에 만들지 않는다.
- [FlashAttention-4](/posts/flashattention-4-algorithm-and-kernel-pipelining/)는 타일 하나의 비용을 행렬곱, 공유 메모리 읽기, 지수 연산의 사이클로 나누어 비교하고, 역방향에서 스레드 블록 두 개가 행렬곱 하나를 함께 실행하게 해 피연산자 B의 공유 메모리 트래픽을 대략 절반으로 줄인다.
- [광 CXL 메모리 어플라이언스](/posts/photonic-cxl-memory-appliance/)는 KV 캐시의 작업 집합이 호스트 DRAM 용량을 넘을 때 LRU 축출로 접두사 캐시 적중률이 82%에서 6.35%까지 떨어지는 절벽을 보이고, 32 TB 공유 메모리로 이를 피한다.
- [Mamba](/posts/mamba/)는 이산화, 스캔, 출력 계산을 한 커널로 묶어 큰 확장 상태를 HBM에 기록하지 않고, 긴 시퀀스를 SRAM에 맞는 청크로 나누어 마지막 상태만 다음 청크로 넘긴다.

네 설계는 모두 빠른 층에 올린 데이터를 충분히 쓰고 내보내는 방향으로 순서나 용량을 바꾼다. 저장 장치에서 같은 생각이 노드 크기로 나타나는 예는 [B+Tree와 LSM 트리](/posts/cs-storage-index/)에서 이어진다.

## 참고문헌

- Randal E. Bryant, David R. O'Hallaron, *Computer Systems: A Programmer's Perspective*, 3판, 교재. <https://csapp.cs.cmu.edu/>
- Samuel Williams, Andrew Waterman, David Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, Communications of the ACM 2009. <https://doi.org/10.1145/1498765.1498785>
- Tri Dao, Daniel Y. Fu, Stefano Ermon 외, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, arXiv 2022. <https://arxiv.org/abs/2205.14135>
