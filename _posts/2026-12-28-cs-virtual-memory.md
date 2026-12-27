---
title: "가상 메모리와 페이징"
date: 2026-12-28 05:07:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, operating-system, virtual-memory, paging, kv-cache, vllm]
description: "가상 주소가 물리 메모리로 번역되는 과정을 페이지 테이블, TLB, 페이지 폴트로 따라가고 copy-on-write와 vLLM의 KV 캐시 블록까지 연결한다."
permalink: /posts/cs-virtual-memory/
math: true
---

13B OPT 모델에서 토큰 하나의 KV 캐시는 키와 값 2벌 × 은닉 차원 5,120 × 레이어 40개 × 2바이트로 819,200B, 즉 800 KiB다. 최대 길이인 2,048토큰의 자리를 연속으로 예약하면 요청 하나가 약 1.56 GiB를 차지한다. 100토큰에서 끝난 요청도 끝날 때까지 그만큼을 붙들고 있다. [vLLM](/posts/efficient-memory-management-for-large-language-m/)은 KV 캐시를 작은 블록으로 나누고 논리 블록과 물리 블록을 잇는 표를 두어 이 낭비를 줄였다.

이 구조의 원형이 운영체제의 가상 메모리(virtual memory)다. 연속된 것처럼 보이는 주소를 고정 크기 조각으로 나누고, 표를 한 번 거쳐 흩어진 물리 메모리에 연결한다. 표를 거치는 단계가 생기면 할당을 미루고, 같은 조각을 나눠 쓰고, 당장 쓰지 않는 조각을 내보내는 일이 모두 표의 항목을 바꾸는 일이 된다.

## 연속된 주소를 흩어진 프레임에 연결하기

프로그램이 쓰는 주소는 **가상 주소**(virtual address)이고, 번역을 거쳐 하드웨어가 실제 접근에 쓰는 주소는 **물리 주소**(physical address)다. 물리 주소 공간에는 장치에 배정된 구간도 있지만, 이 글에서는 RAM을 가리키는 물리 주소만 다룬다. 가상 주소 공간을 고정 크기로 나눈 조각을 페이지(page), 같은 크기로 나눈 물리 메모리 조각을 프레임(frame)이라 한다. 페이지 테이블(page table)은 페이지 번호에서 프레임 번호로 가는 표다. CPU의 메모리 관리 장치(MMU)가 메모리에 접근할 때마다 이 번역을 맡는다.

페이지 크기가 4 KiB이면 주소의 아래 12비트는 페이지 안의 위치, 즉 오프셋이다. 번역은 윗부분인 페이지 번호만 바꾸고 오프셋은 그대로 둔다. 페이지 네 개짜리 작은 예를 따라가 보자.

```text
페이지 테이블: 0 -> 프레임 5,  1 -> 프레임 2,  2 -> 없음,  3 -> 프레임 7

가상 0x1034 = 페이지 1, 오프셋 0x034 -> 프레임 2 -> 물리 0x2034
가상 0x3ff8 = 페이지 3, 오프셋 0xff8 -> 프레임 7 -> 물리 0x7ff8
가상 0x2010 = 페이지 2, 오프셋 0x010 -> 연결 없음 -> 페이지 폴트
```

페이지 0과 1은 가상 주소로는 이웃이지만 프레임 5와 2에 흩어져 있다. 프로그램은 이 차이를 볼 수 없다. 프로세스마다 페이지 테이블이 따로 있으므로 같은 가상 주소가 서로 다른 프레임을 가리킬 수 있고, 자기 테이블에 없는 프레임에는 접근할 방법이 없다. [프로세스와 스레드, 컨텍스트 스위치](/posts/cs-process-thread/)에서 다룬 프로세스 격리가 여기에 기댄다.

고정 크기로 나누면 단편화(fragmentation)의 모양도 바뀐다.

- 외부 단편화(external fragmentation)는 빈 공간의 합은 충분한데 연속된 구멍이 작아서 할당하지 못하는 상태다. 크기가 제각각인 덩어리를 연속으로 놓을 때 생긴다. 페이지 단위로 할당하면 어느 프레임이든 어느 페이지에나 연결할 수 있어, 페이지 크기의 요청에는 이 문제가 없다.
- 내부 단편화(internal fragmentation)는 할당한 조각 안에서 쓰지 않고 남는 공간이다. 영역의 끝이 페이지 경계와 맞지 않으면 마지막 페이지가 덜 찬다. 낭비는 영역마다 한 페이지보다 작고, 나머지 크기가 고르게 퍼져 있다고 가정하면 평균은 약 반 페이지다.

페이지를 키우면 내부 단편화가 늘고, 줄이면 페이지 테이블의 항목이 늘어난다. 이 상충이 다음 두 절의 배경이다.

## 페이지 테이블을 트리로 만드는 이유

x86-64의 4단계 페이징은 48비트 가상 주소를 쓴다. 오프셋 12비트를 빼면 페이지 번호가 36비트다. 항목 하나가 8B일 때 모든 페이지의 항목을 배열 하나에 담으면 크기는 다음과 같다.

$$
2^{36} \times 8\,\text{B} = 2^{39}\,\text{B} = 512\,\text{GiB}
$$

프로세스마다 이만큼을 둘 수는 없다. 다행히 대부분의 프로세스는 주소 공간의 극히 일부만 쓴다. 그래서 테이블을 다시 페이지 크기로 나누고, 쓰이는 조각만 만들어 트리로 연결한다. 4 KiB 테이블 하나에는 8B 항목이 512개 들어가므로 한 단계가 9비트를 맡고, 36비트는 네 단계로 나뉜다.

가상 주소 `0x7f123456789a`를 나누면 이렇게 된다.

| 비트 구간 | 폭 | 값 | 쓰임 |
|---|---:|---:|---|
| 47~39 | 9 | 254 | 최상위 테이블의 항목 번호 |
| 38~30 | 9 | 72 | 둘째 단계 테이블의 항목 번호 |
| 29~21 | 9 | 418 | 셋째 단계 테이블의 항목 번호 |
| 20~12 | 9 | 359 | 마지막 단계 테이블의 항목 번호 |
| 11~0 | 12 | 2202 (`0x89a`) | 페이지 안의 오프셋 |

앞의 세 항목은 다음 단계 테이블이 있는 프레임을 가리키고, 마지막 항목이 데이터 프레임을 가리킨다. 마지막 항목의 프레임 번호가 `0x1a2b3`이라면 물리 주소는 여기에 오프셋을 붙인 `0x1a2b389a`다.

이제 테이블이 차지하는 메모리를 세어 보자. 페이지 하나만 쓰는 주소 공간에는 단계마다 테이블이 하나씩, 모두 4개(16 KiB)가 필요하다. 1 GiB 경계에 맞춰 1 GiB를 연속으로 쓰면 4 KiB 페이지가 $2^{18}$개다. 마지막 단계 테이블은 $2^{18}/512=512$개이고, 그 위의 세 단계는 하나씩이면 된다. 합계 515개, 약 2 MiB로 데이터의 0.2% 정도다.

항목에는 프레임 번호 말고도 비트가 몇 개 있다. 연결이 유효한지, 쓰기가 허용되는지, 접근한 적이 있는지, 내용이 바뀌었는지를 나타낸다. 뒤에서 볼 요구 페이징, copy-on-write, 페이지 교체는 차례로 이 비트들을 이용한다.

## TLB가 덮는 범위와 huge page

트리는 메모리를 아끼는 대신 번역을 느리게 만든다. 네 단계를 차례로 읽으면 데이터에 한 번 접근하려고 메모리를 네 번 더 읽는다. TLB(translation lookaside buffer)는 최근에 쓴 페이지 번호와 프레임 번호의 쌍을 담아 두는 CPU 안의 캐시다. 적중하면 트리를 읽지 않는다.

메모리 접근 한 번의 비용을 $m$, 단계 수를 $L$, TLB 적중률을 $h$라 하고 TLB 조회 시간은 무시하자. 데이터 접근은 늘 한 번 있고, TLB 미스일 때만 $L$번이 더해진다.

$$
T = m + (1-h)\,L\,m
$$

$m=100$ ns, $L=4$로 가정하면 적중률 99%에서 104 ns, 90%에서 140 ns다. 실제 프로세서는 페이지 테이블 항목도 데이터 캐시에 담고 상위 단계의 탐색 결과를 따로 보관하므로, 매번 메모리까지 간다고 둔 이 식은 비관적인 쪽이다.

적중률은 TLB가 한꺼번에 덮는 메모리 크기에 좌우된다. 이를 TLB 도달 범위(TLB reach)라 하며, 항목 수에 페이지 크기를 곱한 값이다. 항목이 1,024개라고 가정하면 다음과 같다.

| 페이지 크기 | 도달 범위 | 16 GiB를 덮는 페이지 수 | 탐색 단계 |
|---|---:|---:|---:|
| 4 KiB | 4 MiB | 4,194,304 | 4 |
| 2 MiB | 2 GiB | 8,192 | 3 |

데이터가 캐시에 있어도 번역이 TLB에 없으면 탐색이 필요하다. 수 GiB의 가중치나 임베딩을 넓게 흩어 읽을 때는 [메모리 계층과 지역성](/posts/cs-memory-hierarchy/)에서 다룬 캐시 미스에 TLB 미스가 겹친다.

2 MiB 같은 큰 페이지를 huge page라 한다. x86-64에서는 셋째 단계 항목이 데이터 영역을 직접 가리키게 해서 만든다. 오프셋이 21비트로 늘고 탐색이 한 단계 줄며, 1 GiB를 덮을 때 필요하던 마지막 단계 테이블 512개도 사라진다. Linux에서는 미리 확보한 풀에서 받아 쓰거나, 커널이 조건이 맞을 때 자동으로 적용하는 transparent huge page를 쓸 수 있다.

대가도 있다. 일부만 쓰는 영역에서는 내부 단편화가 커지고, 물리적으로 연속인 2 MiB가 있어야 하므로 프레임이 흩어진 시스템에서는 확보하기 어렵다. 0으로 채우거나 복사하는 단위도 커진다. 넓은 영역을 조밀하게 오래 쓰는 프로그램에는 유리하고, 작은 영역을 드문드문 쓰는 프로그램에는 불리할 수 있다.

## 페이지 폴트로 할당과 복사를 미루기

### 건드린 페이지에만 프레임을 준다

페이지 테이블에 유효한 연결이 없거나 권한이 맞지 않으면 CPU는 예외를 일으키고 커널로 넘어간다. 이것이 페이지 폴트(page fault)다. 이름과 달리 정상적인 동작에서도 계속 일어난다.

```text
1. 명령이 페이지에 접근한다
2. MMU가 유효한 연결을 찾지 못해 예외를 일으킨다
3. 커널이 그 주소가 프로세스에 허용된 영역인지 확인한다
4. 허용된 영역이면 프레임을 준비하고 페이지 테이블 항목을 채운다
5. 멈췄던 명령을 처음부터 다시 실행한다
```

3번에서 허용되지 않은 주소로 드러나면 Linux는 프로세스에 `SIGSEGV`를 보낸다. 4번을 실제로 접근할 때까지 미루는 방식이 요구 페이징(demand paging)이다. `mmap`은 주소 범위를 등록할 뿐이고, 프레임은 페이지를 처음 건드릴 때 연결된다. Linux에서 폴트의 비용은 4번에서 무엇을 하느냐에 따라 크게 달라진다.

| 폴트가 난 상황 | 커널이 하는 일 | 저장 장치 읽기 |
|---|---|---|
| 익명 페이지에 처음 쓴다 | 0으로 채운 프레임을 연결한다 | 없음 |
| 파일 페이지가 이미 메모리에 있다 | 그 프레임을 연결한다 | 없음 |
| 파일 페이지가 메모리에 없다 | 파일에서 읽어 연결한다 | 있음 |
| 익명 페이지가 스왑 영역에만 있다 | 스왑에서 읽어 연결한다 | 있음 |
| 공유 중인 copy-on-write 페이지에 쓴다 | 새 프레임에 복사해 연결한다 | 없음 |

익명(anonymous) 페이지는 힙이나 스택처럼 파일과 연결되지 않은 페이지다. 저장 장치를 읽지 않고 끝나는 폴트를 minor fault, 읽어야 하는 폴트를 major fault라 한다. 가중치 파일을 `mmap`으로 열면 호출은 금방 끝나고, 텐서를 처음 읽을 때 major fault가 나기도 한다. 파일 페이지를 메모리에 남겨 두는 방식은 [페이지 캐시와 비동기 I/O](/posts/cs-io-async/)에서 다룬다.

major fault가 얼마나 드물어야 하는지 계산해 보자. 보통 접근이 100 ns, 폴트가 난 접근은 저장 장치 읽기까지 합쳐 100 μs라고 가정한다. 1,000번에 한 번 폴트가 나면 평균은 다음과 같다.

$$
\frac{999 \times 100 + 1 \times 100{,}000}{1{,}000} = 199.9\ \text{ns}
$$

0.1%의 폴트가 평균을 두 배로 만든다. 평균 증가를 10% 안으로 묶으려면 $n$번에 한 번 폴트가 날 때 $(n-1)\times100+100{,}000 \le 110n$이어야 하고, 풀면 $n \ge 9{,}990$이다. 메모리와 저장 장치의 지연 시간 차이가 크기 때문에 아주 작은 폴트 비율도 성능을 좌우한다.

### 쓰기 직전까지 복사를 미룬다

`fork`는 부모와 같은 내용의 주소 공간을 자식에게 준다. 모든 프레임을 바로 복사하면 비용이 크고, 자식이 곧 다른 프로그램을 실행하면 그 복사는 버려진다. copy-on-write는 복사를 쓰기 시점까지 미룬다.

```text
fork 직후   부모 -> 프레임 9 <- 자식    양쪽 모두 쓰기 금지, 참조 수 2
자식이 읽음  변화 없음
자식이 씀    권한 폴트 -> 프레임 9를 프레임 14로 복사
복사 이후   부모 -> 프레임 9,  자식 -> 프레임 14    참조 수는 각각 1
```

커널은 프레임을 공유하는 매핑의 쓰기 권한을 꺼 둔다. 쓰기가 폴트를 일으키면 프레임이 아직 공유 중인지 보고, 공유 중이면 복사한다. 혼자 쓰고 있다면 복사할 필요 없이 쓰기 권한만 돌려주면 된다. `mmap`의 `MAP_PRIVATE` 매핑도 같은 방식이다.

`fork`가 공짜가 되지는 않는다. 익명 메모리 8 GiB를 4 KiB 페이지로 쓰고 있으면 마지막 단계 테이블만 4,096개, 16 MiB다. 데이터 8 GiB 대신 이 정도의 테이블을 다루게 된다.

다음 C 프로그램은 페이지 2,048개를 매핑하고 `getrusage`로 minor fault 수를 센다. `MADV_NOHUGEPAGE`는 폴트 한 번이 여러 페이지를 채우지 않게 하려고 넣었다. 그다음 `fork`한 자식이 전체를 읽고, 512페이지에 값을 쓴다.

```c
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
enum { PAGES = 2048, CHILD_WRITES = 512 };
struct result { long read_faults, write_faults, changed; };

static void die(const char *what) {
    perror(what);
    exit(EXIT_FAILURE);
}
static void *map(size_t length, int sharing) {
    void *p = mmap(NULL, length, PROT_READ | PROT_WRITE, sharing | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) die("mmap");
    return p;
}
static long faults(void) {
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) die("getrusage");
    return usage.ru_minflt;
}
static long write_pages(volatile char *mem, size_t page, int n, char value) {
    long before = faults();
    for (int i = 0; i < n; i++) mem[(size_t)i * page] = value;
    return faults() - before;
}
static int changed_pages(const volatile char *mem, size_t page) {
    int n = 0;
    for (int i = 0; i < PAGES; i++) n += mem[(size_t)i * page] != 1;
    return n;
}
int main(void) {
    size_t page = (size_t)getpagesize(), length = PAGES * page;
    struct result *child = map(page, MAP_SHARED);  // 자식이 적고 부모가 읽는다
    long start = faults();
    char *mem = map(length, MAP_PRIVATE);
    if (madvise(mem, length, MADV_NOHUGEPAGE) != 0 && errno != EINVAL) die("madvise");
    long mapped = faults() - start;
    long first = write_pages(mem, page, PAGES, 1);
    long again = write_pages(mem, page, PAGES, 1);
    pid_t pid = fork();
    if (pid < 0) die("fork");
    if (pid == 0) {
        long before = faults();
        int seen = changed_pages(mem, page);  // 읽기만 한다
        child->read_faults = faults() - before;
        child->write_faults = write_pages(mem, page, CHILD_WRITES, 2);
        child->changed = changed_pages(mem, page);
        _exit(seen == 0 ? 0 : 1);
    }
    int status;
    if (waitpid(pid, &status, 0) != pid) die("waitpid");
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) return EXIT_FAILURE;
    int lazy = mapped < PAGES / 8 && first >= PAGES && again < PAGES / 8;
    int cow = child->read_faults < CHILD_WRITES / 8 && child->write_faults >= CHILD_WRITES;
    printf("매핑한 페이지: %d, 자식이 쓰는 페이지: %d\n", PAGES, CHILD_WRITES);
    printf("측정 폴트: 매핑 %ld, 첫 쓰기 %ld, 다시 쓰기 %ld\n", mapped, first, again);
    printf("측정 자식의 폴트: 전체 읽기 %ld, 일부 쓰기 %ld\n", child->read_faults, child->write_faults);
    printf("값이 바뀐 페이지: 자식 %ld, 부모 %d\n", child->changed, changed_pages(mem, page));
    printf("판정 폴트는 매핑이 아니라 첫 쓰기에서 난다: %s\n", lazy ? "참" : "거짓");
    printf("판정 자식의 폴트는 읽기가 아니라 쓰기에서 난다: %s\n", cow ? "참" : "거짓");
    if (munmap(mem, length) != 0 || munmap(child, page) != 0) die("munmap");
    return 0;
}
```

```text
매핑한 페이지: 2048, 자식이 쓰는 페이지: 512
측정 폴트: 매핑 0, 첫 쓰기 2048, 다시 쓰기 0
측정 자식의 폴트: 전체 읽기 0, 일부 쓰기 512
값이 바뀐 페이지: 자식 512, 부모 0
판정 폴트는 매핑이 아니라 첫 쓰기에서 난다: 참
판정 자식의 폴트는 읽기가 아니라 쓰기에서 난다: 참
```

실행 환경은 Intel Core Ultra 5 226V, Linux 7.0, CPython 3.11.15, GCC 15.2.0 `-O2`, OpenJDK 21이다. 매핑만 한 시점에는 데이터 프레임이 없으므로 첫 쓰기가 페이지마다 폴트를 일으킨다. 다시 쓸 때는 연결이 이미 있어 커널에 들어갈 일이 없다. 자식은 부모의 프레임을 그대로 읽다가 쓰는 페이지만 복사하며, 부모가 보는 값은 바뀌지 않는다. 스택이나 코드 페이지에서 난 폴트가 측정값에 몇 번 섞일 수 있어 판정에는 여유를 두었다.

## 참조 비트로 LRU를 흉내 내는 clock

프레임이 모자라면 새 페이지를 들이기 전에 하나를 내보내야 한다. 앞으로 가장 오래 쓰이지 않을 페이지를 고르면 폴트가 가장 적지만 미래는 알 수 없다. LRU(least recently used)는 과거로 미래를 짐작해, 마지막으로 쓰인 지 가장 오래된 페이지를 내보낸다. FIFO는 쓰임과 관계없이 들어온 지 가장 오래된 페이지를 내보낸다.

정확한 LRU를 페이지에 적용하려면 메모리에 접근할 때마다 순서를 고쳐야 한다. 적중한 접근은 커널을 거치지 않으므로 소프트웨어가 끼어들 자리가 없고, 하드웨어로 전체 순서를 유지하기에는 비싸다. x86-64의 MMU는 대신 페이지 테이블 항목에 접근 비트 하나를 남긴다. clock 알고리즘은 이 비트로 LRU를 근사한다.

```text
프레임을 원형으로 놓고 바늘을 하나 둔다
적중: 그 프레임의 참조 비트를 1로 한다
폴트: 바늘이 가리키는 비트가 1이면 0으로 바꾸고 다음 프레임으로 간다
     비트가 0인 프레임을 만나면 교체하고 비트를 1로 한 뒤 바늘을 한 칸 옮긴다
```

프레임 3개로 `A B C A D A E B A C A`를 처리해 보자. LRU 열은 오래된 페이지부터 적었고, clock 열의 숫자는 참조 비트다.

| 순서 | 접근 | LRU 상태 | LRU 결과 | clock 프레임 0, 1, 2 | 바늘 | clock 결과 |
|---:|---|---|---|---|---:|---|
| 1 | A | A | 폴트 | A1 - - | 1 | 폴트 |
| 2 | B | A B | 폴트 | A1 B1 - | 2 | 폴트 |
| 3 | C | A B C | 폴트 | A1 B1 C1 | 0 | 폴트 |
| 4 | A | B C A | 적중 | A1 B1 C1 | 0 | 적중 |
| 5 | D | C A D | 폴트, B 제거 | D1 B0 C0 | 1 | 폴트, A 제거 |
| 6 | A | C D A | 적중 | D1 A1 C0 | 2 | 폴트, B 제거 |
| 7 | E | D A E | 폴트, C 제거 | D1 A1 E1 | 0 | 폴트, C 제거 |
| 8 | B | A E B | 폴트, D 제거 | B1 A0 E0 | 1 | 폴트, D 제거 |
| 9 | A | E B A | 적중 | B1 A1 E0 | 1 | 적중 |
| 10 | C | B A C | 폴트, E 제거 | B1 A0 C1 | 0 | 폴트, E 제거 |
| 11 | A | B C A | 적중 | B1 A1 C1 | 0 | 적중 |

LRU는 7번, clock은 8번 폴트가 난다. 5번에서 clock은 방금 쓴 A를 내보냈다. 모든 비트가 1이라 바늘이 한 바퀴를 돌며 비트를 지웠고, 처음 자리로 돌아와 A를 골랐다. 이때의 clock은 FIFO와 같다. 10번에서는 A의 비트가 1이라 한 번 넘어가고 E가 나갔다. 같은 열에서 FIFO는 여기서 A를 내보내 11번에서도 폴트가 나고, 합계가 9번이 된다.

LRU에는 FIFO에 없는 성질이 있다. 프레임이 $n$개인 LRU는 최근에 쓴 서로 다른 페이지 $n$개를 담는다. 이 집합은 $n+1$개를 담는 LRU의 내용에 포함되므로, 프레임을 늘렸을 때 폴트가 늘지 않는다. FIFO의 내용에는 이런 포함 관계가 없다. 프레임을 늘렸는데 폴트가 늘어나는 접근 열이 있으며, 이를 Belady의 이상 현상이라 한다.

Java의 `LinkedHashMap`은 생성자의 세 번째 인자로 순서의 기준을 고른다. `true`면 `get`이 항목을 맨 뒤로 옮기고, `false`면 삽입 순서를 지킨다. 삽입 뒤에 호출되는 `removeEldestEntry`가 참을 돌려주면 맨 앞 항목이 빠지므로, 인자 하나로 LRU와 FIFO가 갈린다.

```java
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

class Main {
    static final class Frames extends LinkedHashMap<Integer, Boolean> {
        private static final long serialVersionUID = 1L;
        private final int capacity;

        Frames(int capacity, boolean lru) {
            super(16, 0.75f, lru);  // true: 접근 순서, false: 삽입 순서
            this.capacity = capacity;
        }

        @Override
        protected boolean removeEldestEntry(Map.Entry<Integer, Boolean> eldest) {
            return size() > capacity;
        }
    }

    static int faults(int[] refs, int capacity, boolean lru) {
        Frames frames = new Frames(capacity, lru);
        int count = 0;
        for (int page : refs) {
            if (frames.get(page) == null) {
                count++;
                frames.put(page, Boolean.TRUE);
            }
        }
        return count;
    }

    static void report(String name, int[] refs, int capacity) {
        System.out.printf("%s, 프레임 %d개: 접근 %d, FIFO 폴트 %d, LRU 폴트 %d%n",
                name, capacity, refs.length,
                faults(refs, capacity, false), faults(refs, capacity, true));
    }

    public static void main(String[] args) {
        System.setOut(new PrintStream(System.out, true, StandardCharsets.UTF_8));
        int[] belady = {1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5};
        report("짧은 열", belady, 3);
        report("짧은 열", belady, 4);

        Random rng = new Random(7);
        int[] hot = new int[20_000];  // 접근의 약 90%가 20개 페이지에 몰린다
        for (int i = 0; i < hot.length; i++) {
            hot[i] = rng.nextInt(10) < 9 ? rng.nextInt(20) : 20 + rng.nextInt(200);
        }
        report("쏠린 열", hot, 32);

        int[] loop = new int[3_300];  // 33개 페이지를 차례로 100바퀴
        for (int i = 0; i < loop.length; i++) {
            loop[i] = i % 33;
        }
        report("순환 열", loop, 32);
        report("순환 열", loop, 33);
    }
}
```

```text
짧은 열, 프레임 3개: 접근 12, FIFO 폴트 9, LRU 폴트 10
짧은 열, 프레임 4개: 접근 12, FIFO 폴트 10, LRU 폴트 8
쏠린 열, 프레임 32개: 접근 20000, FIFO 폴트 3950, LRU 폴트 1941
순환 열, 프레임 32개: 접근 3300, FIFO 폴트 3300, LRU 폴트 3300
순환 열, 프레임 33개: 접근 3300, FIFO 폴트 33, LRU 폴트 33
```

짧은 열에서 FIFO는 프레임이 하나 늘었는데 폴트가 늘고, LRU는 줄어든다. 쏠린 열에서 LRU는 자주 쓰는 페이지를 적중할 때마다 뒤로 옮겨 지키지만, FIFO는 들어온 순서가 되면 그 페이지도 내보낸다. 순환 열에서는 두 정책의 차이가 없다. 그 이유가 다음 절의 주제다.

운영체제가 정확한 LRU를 쓰는 것은 아니다. Linux도 접근 비트를 이용한 근사로 회수할 페이지를 고른다. 내용이 바뀌었는지도 따로 본다. 파일에서 읽은 뒤 바뀌지 않은 페이지는 버리고 나중에 다시 읽으면 되지만, 바뀐 페이지는 프레임을 비우기 전에 저장해야 한다.

## 작업 집합이 넘치면 시작되는 스래싱

파일과 연결되지 않은 익명 페이지는 다시 읽어 올 원본이 없다. 내보내려면 스왑 영역에 써 두어야 한다. 전통적인 의미의 스와핑(swapping)은 프로세스 전체를 옮기는 것이었고, Linux의 스왑은 페이지 단위로 움직인다.

어떤 시간 구간에 프로세스가 실제로 쓰는 페이지의 모임을 작업 집합(working set)이라 한다. 작업 집합이 프레임에 들어가면 폴트는 처음 읽을 때와 작업 대상이 바뀔 때에 몰린다. 들어가지 않으면 방금 내보낸 페이지가 곧 다시 필요해진다. 유용한 계산보다 페이지를 옮기는 데 시간을 더 쓰는 이 상태가 스래싱(thrashing)이다.

프레임 1,000개로 페이지 1,001개를 차례로 10바퀴 읽는 경우를 세어 보자.

```text
LRU, 프레임 1,000개
  한 페이지를 다시 읽기 전에 나머지 1,000개를 모두 읽는다
  -> 프레임은 그 1,000개로 채워지고, 다시 읽을 페이지는 이미 나갔다
  -> 폴트 1,001 x 10 = 10,010번

LRU, 프레임 1,001개
  -> 첫 바퀴에만 폴트 1,001번
```

프레임 하나 차이로 폴트가 열 배가 된다. 스래싱은 메모리가 부족해지는 만큼 천천히 나빠지는 것이 아니라 경계를 넘는 순간 급격히 나빠질 수 있다. 이 순환 열에서는 가장 오래된 페이지가 바로 다음에 필요한 페이지라서 LRU의 짐작이 매번 빗나간다. 전체를 훑는 작업이 섞인 캐시가 LRU를 변형해 쓰는 이유도 여기에 있다.

스래싱이 시작되면 프로세스들은 저장 장치를 기다리느라 멈추고 CPU 사용률이 떨어진다. 이를 보고 작업을 더 넣으면 작업 집합의 합이 커져 상황이 나빠진다. 동시에 실행하는 작업을 줄이거나, 작업마다 만지는 범위를 줄이거나, 메모리를 늘려야 한다. 교체 정책을 바꾸는 것만으로는 모자란 프레임을 만들 수 없다.

## KV 캐시를 블록으로 나눈 vLLM

vLLM의 PagedAttention은 같은 틀을 GPU 메모리의 KV 캐시에 옮긴다. 시퀀스의 토큰을 고정 개수씩 논리 블록으로 묶고, 시퀀스마다 둔 블록 테이블이 논리 블록을 물리 블록에 연결한다.

| 운영체제 | vLLM |
|---|---|
| 바이트 | 토큰의 KV 벡터 |
| 페이지, 프레임 | 논리 블록, 물리 블록 |
| 프로세스의 페이지 테이블 | 시퀀스의 블록 테이블 |
| `fork`와 copy-on-write | 병렬 샘플링과 빔의 블록 공유 |

도입의 OPT-13B로 돌아가 블록 하나를 16토큰으로 두면 블록 크기는 12.5 MiB다. 100토큰에서 끝난 요청은 블록 7개, 112칸을 쓰고 12칸을 남긴다. 2,048칸을 예약했을 때의 사용률은 4.9%지만 블록 방식에서는 89.3%다. 시퀀스 하나의 낭비는 길이와 관계없이 최대 15칸이고, 길이를 16으로 나눈 나머지가 고르게 퍼져 있으면 평균 7.5칸이다. 물리 블록의 크기가 모두 같으므로 블록 사이의 외부 단편화도 없다.

공유로 줄어드는 양도 셀 수 있다. 프롬프트 $P$토큰, 출력 $O$토큰($O\ge1$), 블록 크기 $B$, 샘플 $k$개라고 하자. 시퀀스 하나의 블록 수는 $T=\lceil (P+O)/B \rceil$이고, 프롬프트로 꽉 찬 블록은 $F=\lfloor P/B \rfloor$개다. 꽉 찬 블록에는 더 쓸 일이 없으므로 끝까지 한 벌이면 된다. 덜 찬 마지막 블록과 그 뒤의 블록은 샘플마다 필요하다.

$$
N_{\text{shared}} = F + k\,(T-F)
$$

공유하지 않으면 $kT$개다. $P=1{,}000$, $O=200$, $B=16$, $k=4$이면 $T=75$, $F=62$이므로 300개가 114개로 줄어 62%를 아낀다.

다음 Python 코드는 두 방식의 단편화를 비교한 뒤, 40토큰 프롬프트를 세 샘플이 공유할 때 물리 블록의 참조 수를 따라간다. vLLM의 구현이 아니라 규칙만 옮긴 모형이다.

```python
import random

BLOCK, MAX_LEN = 16, 2048


def largest_hole(slots):
    best = run = 0
    for used in slots:
        run = 0 if used else run + 1
        best = max(best, run)
    return best


class BlockPool:
    def __init__(self, count):
        self.ref = [0] * count
        self.copies = 0

    def alloc(self):
        block = self.ref.index(0)  # 참조 수가 0이면 빈 블록이다
        self.ref[block] = 1
        return block

    def fork(self, seq):
        for block in seq["table"]:
            self.ref[block] += 1
        return {"table": seq["table"][:], "len": seq["len"]}

    def append(self, seq):
        table = seq["table"]
        if seq["len"] % BLOCK == 0:  # 마지막 블록이 꽉 찼다
            table.append(self.alloc())
        elif self.ref[table[-1]] > 1:  # 덜 찬 블록을 공유 중이다
            self.ref[table[-1]] -= 1
            table[-1] = self.alloc()
            self.copies += 1
        seq["len"] += 1


rng = random.Random(0)
lengths = [rng.randint(50, 1000) for _ in range(100)]
paged = [-(-n // BLOCK) * BLOCK for n in lengths]
waste = max(p - n for p, n in zip(paged, lengths))
print(f"연속 예약의 사용률: {sum(lengths) / (MAX_LEN * len(lengths)):.1%}")
print(f"블록 할당의 사용률: {sum(lengths) / sum(paged):.1%}, 요청당 최대 낭비 {waste}칸")

slots = [i // 128 % 2 == 0 for i in range(1024)]  # 128칸마다 사용과 빈칸이 번갈아 있다
free_blocks = sum(not any(slots[i:i + BLOCK]) for i in range(0, 1024, BLOCK))
need = 256
print(f"빈칸 {slots.count(False)}, 가장 큰 구멍 {largest_hole(slots)}, 필요 {need}")
print(f"연속 할당 가능: {largest_hole(slots) >= need}, "
      f"블록 할당 가능: {free_blocks * BLOCK >= need}")

pool = BlockPool(16)
prompt = {"table": [], "len": 0}
for _ in range(40):
    pool.append(prompt)
samples = [prompt, pool.fork(prompt), pool.fork(prompt)]
print(f"공유 직후 참조 수: {pool.ref[:6]}")
for name, seq in zip("ABC", samples):
    pool.append(seq)
    print(f"{name}가 한 토큰을 쓴 뒤: {pool.ref[:6]}, 누적 복사 {pool.copies}")
print(f"쓰는 블록 {sum(r > 0 for r in pool.ref)}개, "
      f"공유하지 않으면 {sum(len(s['table']) for s in samples)}개")
```

```text
연속 예약의 사용률: 28.2%
블록 할당의 사용률: 98.7%, 요청당 최대 낭비 15칸
빈칸 512, 가장 큰 구멍 128, 필요 256
연속 할당 가능: False, 블록 할당 가능: True
공유 직후 참조 수: [3, 3, 3, 0, 0, 0]
A가 한 토큰을 쓴 뒤: [3, 3, 2, 1, 0, 0], 누적 복사 1
B가 한 토큰을 쓴 뒤: [3, 3, 1, 1, 1, 0], 누적 복사 2
C가 한 토큰을 쓴 뒤: [3, 3, 1, 1, 1, 0], 누적 복사 2
쓰는 블록 5개, 공유하지 않으면 9개
```

먼저 쓰는 두 샘플은 덜 찬 블록을 복사한다. 마지막 샘플이 쓸 때는 그 블록을 혼자 쓰고 있으므로 복사하지 않는다. 앞서 본 프레임의 copy-on-write와 같은 규칙이다.

닮은 구조이지만 다른 점도 뚜렷하다. 블록 테이블을 읽는 것은 MMU가 아니라 어텐션을 계산하는 GPU 커널 코드다. 블록이 없을 때 폴트로 멈췄다가 다시 실행하는 구조도 아니다. 스케줄러가 추론 반복을 실행하기 전에 블록을 확보하고, 모자라면 어떤 요청을 멈출지 정한다. 교체 기준도 다르다. 시퀀스를 한 번 진행하려면 그 시퀀스의 KV 캐시가 모두 필요하므로 일부 블록만 내보내서는 이득이 없다. vLLM은 시퀀스의 블록을 통째로 내보내고, CPU 메모리에 옮겨 두었다가 되돌리거나 KV 캐시를 다시 계산해 복구한다.

## 메모리 사용량을 읽을 때 생기는 오해

할당이 성공했다고 메모리가 확보된 것은 아니다. Linux는 설정에 따라 물리 메모리보다 큰 예약을 받아 준다. 이때 `malloc`이나 `mmap`은 성공하고, 문제는 페이지를 건드리는 시점에 드러난다. 커널이 프레임을 마련하지 못하면 프로세스가 강제로 종료될 수 있다. 반환값 검사만으로는 이 상황을 막지 못한다.

가상 메모리 크기는 실제 사용량이 아니다. 지금 프레임에 올라와 있는 양은 상주 크기(RSS)로 본다. RSS에도 공유 페이지가 포함되므로, `fork`한 작업자들의 RSS를 더하면 같은 프레임을 여러 번 센다.

TLB 미스와 페이지 폴트는 다른 사건이다. x86-64에서 TLB 미스가 나면 하드웨어가 페이지 테이블을 탐색하고, 유효한 연결이 있으면 커널에 들어가지 않는다. 페이지 폴트는 그 탐색에서 쓸 수 있는 연결을 찾지 못했을 때 난다. 폴트가 났다고 저장 장치를 읽었다는 뜻도 아니다.

처음 건드린 페이지 수와 폴트 수가 같다는 것은 교과서 모형이다. huge page를 쓰면 폴트 한 번이 2 MiB를 채울 수 있고, Linux의 파일 매핑에서는 폴트 한 번에 주변 페이지까지 연결할 수 있다. 반대로 익명 페이지를 읽기부터 하면 0으로 채워진 공용 페이지가 연결되고, 나중에 쓸 때 폴트가 한 번 더 난다.

읽기만 하는 자식 프로세스에서도 복사가 일어날 수 있다. CPython은 객체의 참조 횟수를 객체 안에 둔다. 부모가 만든 큰 리스트를 자식이 순회하기만 해도 참조 횟수를 고치는 쓰기가 생기고, 그 객체가 있는 페이지가 복사된다. 데이터를 작은 객체 여러 개 대신 numpy 배열 하나에 담으면 원소마다 참조 횟수가 있지 않으므로 이 복사를 크게 줄일 수 있다.

스왑을 꺼도 스래싱은 생길 수 있다. 익명 페이지는 나갈 곳이 없어지지만, 실행 코드나 `mmap`한 가중치 같은 파일 페이지는 여전히 버려졌다가 다시 읽힌다. 메모리가 빠듯하면 이 페이지들이 되풀이해서 드나든다.

## 페이지와 블록이 다시 나오는 글

- [PagedAttention 리뷰](/posts/efficient-memory-management-for-large-language-m/): 최대 길이 예약에서 생기는 낭비를 예약, 내부 단편화, 외부 단편화로 나누고, 물리 블록의 참조 카운트와 블록 단위 copy-on-write로 프롬프트와 빔을 공유한다.
- [SGLang 리뷰](/posts/sglang-efficient-execution-of-structured-languag/): KV 텐서를 토큰 하나 크기의 비연속 페이지에 두고, 참조 카운터가 0인 노드 가운데 가장 오래 쓰이지 않은 잎부터 퇴거한다. 토큰 시퀀스를 찾는 자료구조는 [균형 트리와 트라이, 래딕스 트리](/posts/cs-tree-trie/)에서 다룬다.
- [MemGPT 리뷰](/posts/memgpt-towards-llms-as-operating-systems/): 문맥 창과 외부 저장소 사이에서 정보를 옮긴다. 페이지 폴트 같은 자동 감지가 없어서 LLM이 필요한 정보가 창 밖에 있다고 판단하고 검색 함수를 호출해야 한다.
- [QLoRA 리뷰](/posts/qlora-efficient-finetuning-of-quantized-llms/): 페이지드 옵티마이저가 GPU 메모리가 부족할 때 옵티마이저 상태를 페이지 단위로 CPU RAM에 옮기고, 갱신 단계에서 다시 가져온다.

## 참고문헌

- Remzi H. Arpaci-Dusseau, Andrea C. Arpaci-Dusseau, *Operating Systems: Three Easy Pieces*, 교재. <https://pages.cs.wisc.edu/~remzi/OSTEP/>
- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang 외, *Efficient Memory Management for Large Language Model Serving with PagedAttention*, arXiv 2023. <https://arxiv.org/abs/2309.06180>
- Linux man-pages, *mmap(2)*, 매뉴얼. <https://man7.org/linux/man-pages/man2/mmap.2.html>
- The Linux Kernel documentation, *Concepts overview (memory management)*, 공식 문서. <https://docs.kernel.org/admin-guide/mm/concepts.html>
