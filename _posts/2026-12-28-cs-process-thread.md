---
title: "프로세스와 스레드, 컨텍스트 스위치"
date: 2026-12-28 05:05:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, operating-system, process, thread, concurrency, python]
description: "프로세스와 스레드가 공유하는 것, fork와 copy-on-write, 컨텍스트 스위치 비용, GIL과 가상 스레드를 거쳐 DataLoader가 프로세스를 쓰는 이유를 설명한다."
permalink: /posts/cs-process-thread/
math: true
---

[TigerVector](/posts/tigervector/)의 인덱스 병합은 여러 스레드로 돌아간다. CPU 사용률을 보며 스레드 수를 조정하고, 같은 ID의 변경 순서가 뒤집히지 않도록 스레드마다 맡을 ID 범위를 나눈다. [ZeRO](/posts/zero-memory-optimizations-toward-training-trilli/)의 데이터 병렬 학습은 프로세스로 돌아간다. 프로세스마다 모델 상태의 일부만 갖고, 다른 프로세스가 맡은 파라미터가 필요하면 broadcast로 받는다. 앞쪽의 고민은 함께 쓰는 데이터의 순서이고, 뒤쪽의 고민은 데이터를 옮기는 통신량이다.

이 차이는 메모리를 공유하느냐에서 시작한다. 프로세스(process)는 각자 주소 공간을 갖고, 스레드(thread)는 한 프로세스의 주소 공간을 함께 쓴다. 이 구분에서 생성 비용, 전환 비용, 장애가 번지는 범위가 갈린다. PyTorch의 DataLoader가 스레드 대신 프로세스로 전처리하는 이유도 여기에 GIL을 더하면 설명된다.

## 주소 공간과 프로세스가 지나는 상태

프로그램은 디스크에 놓인 파일이고, **프로세스**는 그 프로그램이 실행되고 있는 상태 전체다. 커널은 프로세스마다 주소 공간, 열린 파일 목록, PID와 사용자 같은 신원 정보, 하나 이상의 스레드를 기록한다. **스레드**는 그 안에서 명령을 차례로 실행하는 흐름이다.

주소 공간(address space)은 프로세스가 쓸 수 있는 가상 주소의 범위와 그 내용이다. Linux x86-64의 전형적인 배치를 단순하게 그리면 다음과 같다.

```text
높은 주소   스택        함수 호출 프레임. 낮은 주소 쪽으로 자란다
            매핑 영역   공유 라이브러리, mmap으로 잡은 영역, 추가 스레드의 스택
            힙          malloc이 쓰는 영역. 높은 주소 쪽으로 자란다
            데이터      전역 변수
낮은 주소   코드        실행할 기계어. 쓰기 금지
```

두 프로세스가 같은 가상 주소를 써도 페이지 테이블이 서로 다른 물리 프레임을 가리키면 다른 데이터를 읽는다. 상대의 프레임이 자기 페이지 테이블에 없으면 그 메모리를 가리킬 주소 자체가 없다. 프로세스 격리는 이 구조에서 나온다. 주소 변환 과정은 [가상 메모리와 페이징](/posts/cs-virtual-memory/)에서 다룬다.

실행 흐름은 CPU를 쓰는 시간과 그렇지 않은 시간을 오간다. 교과서 모형은 이를 다음 전이로 나타낸다.

| 전이 | 일어나는 때 |
|---|---|
| 생성 → 준비 | 커널이 자료구조를 만들고 실행 대기열에 넣는다 |
| 준비 → 실행 | 스케줄러가 골라 CPU를 준다 |
| 실행 → 준비 | 시간 조각이 끝나거나 다른 작업에 밀린다 |
| 실행 → 대기 | 네트워크 응답, 디스크, 잠금, 타이머를 기다린다 |
| 대기 → 준비 | 기다리던 일이 끝난다 |
| 실행 → 종료 | 스스로 끝나거나 신호를 받아 끝난다 |

표에는 대기에서 실행으로 바로 가는 전이가 없다. 응답이 도착해도 준비 상태로 돌아가 차례를 기다린다. CPU가 붐비면 I/O가 끝난 뒤에도 지연 시간이 늘어나는 이유이며, 차례를 정하는 방법은 [스케줄링과 대기열](/posts/cs-scheduling/)의 주제다.

커널이 대기 상태로 둔 스레드는 CPU를 쓰지 않는다. 그동안 다른 스레드가 CPU를 쓸 수 있으므로 대기는 여러 개를 겹칠 수 있다. 반면 계산은 논리 CPU 하나에서 한 번에 한 스레드만 진행된다. 논리 CPU는 커널이 스레드를 배치하는 단위다. 동시 멀티스레딩(SMT)을 지원하는 코어는 논리 CPU를 여러 개 제공하지만, 거기에 놓인 스레드들은 한 코어의 연산 장치와 캐시를 나눠 쓴다. 뒤에 나오는 GIL과 가상 스레드 이야기는 모두 대기와 계산의 이 비대칭 위에 서 있다.

## fork가 복제하는 것과 미루는 것

### 실행을 fork와 exec로 나눈 구조

유닉스 계열 운영체제는 새 프로그램의 실행을 두 단계로 나눈다. `fork`는 호출한 프로세스를 복제한다. 한 번 호출하면 부모와 자식에서 각각 한 번씩 돌아오는데, 부모는 자식의 PID를 받고 자식은 0을 받는다. `exec`는 현재 프로세스의 주소 공간을 새 프로그램으로 갈아 끼운다. PID는 그대로이고, 성공하면 호출한 코드로 돌아오지 않는다.

둘을 나누면 그 사이에 자식이 자기 환경을 손볼 수 있다. 셸이 `명령 > 파일`을 처리할 때는 fork한 자식이 표준 출력을 파일로 바꾼 다음 exec한다. 열린 파일은 닫도록 표시하지 않은 한 exec 뒤에도 남으므로, 새 프로그램은 출력 대상이 바뀐 줄 모른 채 표준 출력에 쓴다.

부모는 `wait` 계열 호출로 자식의 종료 상태를 거둔다. 종료했지만 아직 거두지 않은 자식을 좀비(zombie)라고 한다. 메모리는 이미 반납했어도 PID와 종료 상태는 커널에 남는다. 자식을 계속 만들면서 거두지 않는 서버는 결국 새 프로세스를 만들지 못하게 된다.

다음 프로그램은 전역 변수와 공유 매핑을 하나씩 두고 자식이 양쪽에 5를 더하게 한다. 둘째 자식은 스스로 끝나지 않고 부모가 보낸 신호로 끝난다.

```c
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

struct report {
    int shared_value;
    int child_private;
    uintptr_t child_address;
};

static int private_value = 100;

static void fail(const char *what) {
    perror(what);
    exit(EXIT_FAILURE);
}

int main(void) {
    struct report *r = mmap(NULL, sizeof *r, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (r == MAP_FAILED) fail("mmap");
    r->shared_value = 100;

    pid_t first = fork();
    if (first == -1) fail("fork");
    if (first == 0) {
        private_value += 5;       /* 자식의 복사본만 바뀐다 */
        r->shared_value += 5;     /* 부모와 같은 프레임이 바뀐다 */
        r->child_private = private_value;
        r->child_address = (uintptr_t)&private_value;
        _exit(7);
    }
    int status = 0;
    if (waitpid(first, &status, 0) == -1) fail("waitpid");
    if (!WIFEXITED(status)) return EXIT_FAILURE;
    int exit_code = WEXITSTATUS(status);

    pid_t second = fork();
    if (second == -1) fail("fork");
    if (second == 0) {
        for (;;) pause();         /* 신호가 올 때까지 대기 상태 */
    }
    if (kill(second, SIGKILL) == -1) fail("kill");
    if (waitpid(second, &status, 0) == -1) fail("waitpid");
    if (!WIFSIGNALED(status)) return EXIT_FAILURE;
    int signal_number = WTERMSIG(status);

    int same = r->child_address == (uintptr_t)&private_value;
    printf("자식이 본 전역 변수: %d\n", r->child_private);
    printf("부모가 본 전역 변수: %d\n", private_value);
    printf("두 전역 변수의 가상 주소가 같은가: %s\n", same ? "예" : "아니오");
    printf("부모가 본 공유 영역: %d\n", r->shared_value);
    printf("첫째 자식의 종료 코드: %d\n", exit_code);
    printf("둘째 자식을 끝낸 신호: %d\n", signal_number);
    printf("셸 관례로 적은 둘째의 종료 상태: %d\n", 128 + signal_number);

    if (munmap(r, sizeof *r) == -1) fail("munmap");
    return EXIT_SUCCESS;
}
```

```text
자식이 본 전역 변수: 105
부모가 본 전역 변수: 100
두 전역 변수의 가상 주소가 같은가: 예
부모가 본 공유 영역: 105
첫째 자식의 종료 코드: 7
둘째 자식을 끝낸 신호: 9
셸 관례로 적은 둘째의 종료 상태: 137
```

전역 변수의 가상 주소는 부모와 자식에서 같지만 자식의 덧셈은 부모에게 보이지 않는다. 같은 주소가 다른 프레임으로 이어지기 때문이다. `MAP_SHARED` 영역은 fork 뒤에도 같은 프레임을 가리키므로 변경이 양쪽에 보인다.

`waitpid`가 채운 정수는 종료 코드 자체가 아니라 종료 방식까지 담은 값이다. 그래서 `WIFEXITED`로 정상 종료인지 확인한 뒤 `WEXITSTATUS`로 꺼낸다. 이 방식으로 전달되는 종료 코드는 하위 8비트뿐이어서 `exit(256)`은 부모에게 0으로 보인다. 실패 건수를 종료 코드로 그대로 넘기면 256건 실패가 성공으로 읽힌다. 신호로 끝난 프로세스를 `128 + 신호 번호`로 적는 것은 셸의 관례이며, [격리를 만드는 커널 기능들](/posts/skala-container-day2-kernel/)에 나온 `Exited (137)`도 128에 SIGKILL의 9를 더한 값이다.

자식이 `exit` 대신 `_exit`를 부르는 데도 이유가 있다. fork는 표준 입출력의 버퍼까지 복제한다. 부모가 아직 내보내지 않은 문자열이 버퍼에 있으면 자식의 `exit`가 이를 한 번 더 내보내 같은 줄이 두 번 찍힐 수 있다.

### copy-on-write를 페이지 단위로 따라가기

fork 직후 exec한다면 부모의 메모리를 복사한 일은 모두 헛수고가 된다. 그래서 현대 운영체제는 내용 복사를 미룬다. fork 때는 페이지 테이블만 복제해 같은 프레임을 가리키게 하고, 비공유(private) 매핑의 쓰기 가능한 페이지를 양쪽 모두 읽기 전용으로 표시한다. 어느 한쪽이 이 페이지에 쓰면 페이지 폴트가 난다. 커널은 그 프레임을 다른 프로세스도 쓰고 있으면 해당 페이지만 복사하고, 혼자 쓰고 있으면 복사 없이 쓰기 권한만 되돌릴 수 있다. 이것이 copy-on-write다.

전역 변수, 힙, 스택이 여기에 해당한다. 코드처럼 원래 쓰기가 금지된 페이지는 권한을 바꿀 필요 없이 프레임을 함께 쓴다. 앞의 예제에 나온 `MAP_SHARED` 매핑은 쓰기 권한을 유지한 채 같은 프레임을 계속 공유하므로, 어느 쪽이 써도 복사가 일어나지 않는다.

쓰기 가능한 비공유 페이지 세 개를 가진 프로세스로 따라가 보자. 숫자는 프레임 번호, `w`는 쓰기 가능, `r`은 읽기 전용이다. 새 프레임은 13번부터 받는다.

| 사건 | 부모의 페이지 0, 1, 2 | 자식의 페이지 0, 1, 2 | 누적 복사 | 사용 중인 프레임 |
|---|---|---|---:|---:|
| fork 직전 | 10w, 11w, 12w | 없음 | 0 | 3 |
| fork 직후 | 10r, 11r, 12r | 10r, 11r, 12r | 0 | 3 |
| 자식이 페이지 0을 읽음 | 10r, 11r, 12r | 10r, 11r, 12r | 0 | 3 |
| 자식이 페이지 1에 씀 | 10r, 11r, 12r | 10r, 13w, 12r | 1 | 4 |
| 자식이 페이지 1에 또 씀 | 10r, 11r, 12r | 10r, 13w, 12r | 1 | 4 |
| 부모가 페이지 1에 씀 | 10r, 11w, 12r | 10r, 13w, 12r | 1 | 4 |
| 자식이 페이지 2에 씀 | 10r, 11w, 12r | 10r, 13w, 14w | 2 | 5 |
| 자식 종료 | 10r, 11w, 12r | 없음 | 2 | 3 |

부모가 페이지 1에 쓸 때도 읽기 전용 표시 때문에 페이지 폴트는 난다. 하지만 프레임 11을 쓰는 프로세스가 부모뿐이므로 복사 없이 권한만 바꾸면 된다. 이 추적에서 쓰기로 생긴 페이지 폴트는 3번, 복사는 2번이다.

내용 복사를 미뤄도 fork가 공짜는 아니다. 실제로 쓰고 있는 전용 메모리가 8 GiB이고 페이지가 4 KiB라면, x86-64의 페이지 테이블 항목은 8 B이므로 마지막 단계의 테이블만 다음 크기가 된다.

$$
\frac{8\ \text{GiB}}{4\ \text{KiB}} \times 8\ \text{B}
= 2^{21} \times 8\ \text{B} = 16\ \text{MiB}
$$

8 GiB를 복사하는 것과 비교하면 512분의 1이지만, 메모리를 많이 쓰는 프로세스일수록 fork가 오래 걸린다는 관계는 남는다. 더 큰 페이지를 쓰면 항목 수가 줄어 이 비용도 작아진다.

## 스레드가 공유하는 것과 따로 갖는 것

같은 프로세스의 스레드는 주소 공간을 통째로 함께 쓴다. 그래도 각자 다른 함수를 실행하려면 실행 위치와 호출 기록은 따로 있어야 한다.

| 항목 | 같은 프로세스의 스레드 사이 | fork한 부모와 자식 사이 |
|---|---|---|
| 코드, 전역 변수, 힙 | 공유 | 분리. 쓰기 전까지 프레임만 공유 |
| 열린 파일 목록 | 공유 | 목록은 복제, 파일 오프셋은 공유 |
| PID | 같다 | 다르다 |
| 레지스터와 실행 위치 | 따로 | 따로 |
| 스택 | 따로 쓰지만 같은 주소 공간 안 | 분리 |
| 스레드 지역 저장소, 신호 마스크 | 따로 | 분리. 복제된 값에서 시작 |

파일 오프셋이 공유되는 까닭은 복제된 두 목록이 커널 안의 같은 열린 파일을 가리키기 때문이다. 부모가 연 파일을 자식 여럿이 이어서 읽으면 서로의 읽기 위치를 밀어낸다. 데이터 파일을 여러 워커가 읽는다면 워커마다 새로 여는 편이 안전하다.

스택을 따로 갖는다는 말도 보호를 뜻하지는 않는다. 다른 스레드가 스택 변수의 주소를 알면 읽고 쓸 수 있다. 스택과 힙에 무엇이 놓이는지는 [JVM에서 캡슐화까지](/posts/skala-java-springboot-day1/)가 Java 기준으로 정리했다.

Linux에서는 프로세스와 스레드의 차이가 공유 범위의 차이로 드러난다. `clone` 시스템 호출은 무엇을 공유할지 플래그로 받는다. `CLONE_VM`은 주소 공간을, `CLONE_FILES`는 열린 파일 목록을 공유하게 하고, `CLONE_THREAD`는 새 실행 흐름을 같은 스레드 그룹에 넣는다. 커널 스케줄러는 어느 쪽으로 만들었든 실행 흐름 하나씩을 다룬다.

공유 범위가 넓으면 데이터 전달이 싸다. 스레드끼리는 포인터 하나만 넘기면 되지만 프로세스끼리는 파이프, 소켓, 공유 메모리 같은 별도 통로가 필요하다. 그 대가는 두 가지다. 여러 스레드가 같은 값을 고치면 경쟁 상태(race condition)가 생길 수 있어 [동기화](/posts/cs-synchronization/)가 필요하다. 또 한 스레드가 잘못된 주소를 건드려 치명적인 신호를 받으면 보통 프로세스 전체가 끝난다.

스레드와 fork를 섞을 때는 함정이 하나 더 있다. 자식에게는 fork를 부른 스레드만 남지만 메모리는 전부 복제된다. 다른 스레드가 뮤텍스를 쥔 순간에 fork하면, 자식의 메모리에는 잠긴 뮤텍스가 있는데 풀어 줄 스레드는 없다. 자식이 그 뮤텍스를 얻으려 하면 끝없이 기다린다. 바로 exec하면 주소 공간이 교체되므로 이 문제를 피할 수 있다.

## 컨텍스트 스위치에 드는 두 종류의 비용

컨텍스트 스위치(context switch)는 CPU가 실행하던 스레드의 상태를 저장하고 다른 스레드의 상태를 복원하는 일이다.

```text
스레드 A 실행 중
  1. 타이머 인터럽트나 시스템 호출로 커널에 들어간다
     A의 사용자 레지스터를 A의 커널 스택에 저장한다
  2. 스케줄러가 다음에 실행할 스레드 B를 고른다
  3. A의 커널 레지스터와 스택 포인터를 저장하고 B의 것을 복원한다
     주소 공간이 다르면 사용할 페이지 테이블도 바꾼다
  4. B의 사용자 레지스터를 복원하고 사용자 모드로 돌아간다
스레드 B 실행 중
```

2단계에서 A가 계속 실행하기로 하면 3단계는 없다. 시스템 호출이 곧 컨텍스트 스위치는 아니라는 뜻이다. PID를 묻는 호출은 커널에 들어갔다가 같은 스레드로 돌아올 수 있고, 빈 소켓을 읽는 블로킹 호출은 대기 상태로 바뀌면서 스위치를 일으킨다.

직접 비용은 위 단계를 실행하는 시간이다. 간접 비용은 돌아온 뒤에 나타난다. B가 자기 데이터를 캐시에 올리면 A의 데이터가 밀려나고, A는 다시 실행될 때 캐시 미스를 겪는다. 주소 변환을 담아 두는 TLB와 분기 예측기의 기록도 영향을 받는다.

같은 프로세스의 스레드끼리 전환하면 페이지 테이블을 바꾸지 않으므로 TLB 항목을 계속 쓸 수 있다. 프로세스 사이의 전환이라도 프로세서가 TLB 항목에 주소 공간 번호를 붙이고 커널이 이를 활용하면 매번 전부 비우지는 않는다. 하지만 캐시를 두고 다투는 비용은 두 경우 모두 생긴다.

간접 비용의 크기를 가늠해 보자. 직접 비용은 2 µs, 다시 올릴 작업 집합은 256 KiB, 캐시 라인은 64 B, 미스 하나는 100 ns이며 미스를 하나씩 처리한다고 가정한다.

$$
\frac{256\ \text{KiB}}{64\ \text{B}} \times 100\ \text{ns}
= 4096 \times 100\ \text{ns} = 409.6\ \mu\text{s}
$$

스위치 사이에 유효한 계산을 $q$만큼 하고 스위치 하나에 $s$가 든다면, 전체 시간에서 스위치가 차지하는 비율은 $s/(q+s)$다.

| 스위치 사이의 계산 | 직접 비용만 셀 때 | 간접 비용까지 셀 때 |
|---:|---:|---:|
| 1 ms | 0.2% | 29.2% |
| 10 ms | 0.02% | 4.0% |

실제 간접 비용은 이보다 작은 경우가 많다. 프로세서는 여러 미스를 겹쳐 처리하고 다음에 읽을 라인을 미리 가져오며, 데이터 일부는 캐시에 남아 있기도 하다. 그래도 레지스터 저장 시간만 재서 스위치가 싸다고 결론지으면 큰 항을 빠뜨리게 된다. 미스가 비싼 이유는 [메모리 계층과 지역성](/posts/cs-memory-hierarchy/)에서 이어진다.

스위치 횟수도 셀 수 있다. 논리 CPU 하나에서 20 ms짜리 계산 스레드 4개를 2 ms씩 번갈아 실행하면 시간 조각은 40개, 그 사이의 스위치는 39번이다. 하나씩 끝내면 3번이다. 어느 쪽이든 계산은 80 ms로 같다. 번갈아 실행하면 모든 작업이 일찍 진행을 시작한다는 이점이 있지만, 계산 총량은 줄지 않고 전환 비용만 더해진다.

Linux에서는 `/proc/<pid>/status`의 `voluntary_ctxt_switches`와 `nonvoluntary_ctxt_switches`로 두 원인을 나눠 볼 수 있다. 앞의 값은 스스로 기다리러 간 횟수이고, 뒤의 값은 실행을 더 할 수 있는데 밀려난 횟수다. 뒤의 값이 빠르게 늘면 논리 CPU보다 계산 스레드가 많은지 살펴볼 만하다.

## GIL 아래에서 대기는 겹치고 계산은 줄을 선다

CPython의 `threading` 스레드는 커널이 스케줄링하는 진짜 스레드다. 코어 여러 개에 동시에 놓일 수도 있다. 다만 일반 빌드에서는 바이트코드를 실행하려면 인터프리터 전체에 하나뿐인 잠금(lock)인 GIL을 쥐어야 한다. CPython은 객체마다 참조 수를 두고 거의 모든 연산에서 이를 바꾸는데, GIL은 이 값과 인터프리터 내부 상태를 한 번에 보호한다. GIL이 풀리는 지점의 목록과 도구 선택은 [Python 1일차 기록](/posts/skala-python-day1/)에 있으므로, 여기서는 시간이 어떻게 정해지는지를 본다.

작업 $n$개가 각각 GIL이 필요한 계산을 $c$만큼 하고, 이어서 GIL을 놓은 채 $w$만큼 기다린다고 하자. 차례로 실행하면 모든 시간이 더해진다. 스레드로 실행하면 계산은 GIL을 한 줄로 통과하므로 마지막 계산이 $nc$에 끝난다. 대기는 겹치므로 마지막 작업의 $w$만 뒤에 붙는다.

$$
T_{\text{serial}} = n(c + w), \qquad
T_{\text{thread}} = nc + w
$$

작업 8개를 대입하면 다음과 같다. 전환 비용은 뺐다.

| 계산 $c$ | 대기 $w$ | 차례로 실행 | 스레드 8개 | 단축 배율 |
|---:|---:|---:|---:|---:|
| 5 ms | 95 ms | 800 ms | 135 ms | 5.93배 |
| 95 ms | 5 ms | 800 ms | 765 ms | 1.05배 |

작업과 스레드를 아무리 늘려도 배율은 $(c+w)/c = 1 + w/c$를 넘지 못한다. 첫 줄의 상한은 20배, 둘째 줄의 상한은 약 1.05배다. 스레드가 도움이 되는지는 코어 수보다 대기와 계산의 비율이 정한다.

다음 코드는 극단적인 두 작업, 기다리기만 하는 작업과 바이트코드만 실행하는 작업을 같은 스레드 풀에 넣는다.

```python
import time
from concurrent.futures import ThreadPoolExecutor

WORKERS = 4
REPEATS = 5


def wait_task(_):
    time.sleep(0.1)             # 기다리는 동안 GIL을 놓는다
    return 1


def cpu_task(_):
    total = 0
    for i in range(1_000_000):  # 바이트코드를 실행하려면 GIL이 필요하다
        total += i & 3
    return total


def run_serial(task):
    return [task(i) for i in range(WORKERS)]


def run_threads(task):
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(task, range(WORKERS)))


def best_seconds(runner, task):
    best = float("inf")
    for _ in range(REPEATS):
        start = time.perf_counter()
        runner(task)
        best = min(best, time.perf_counter() - start)
    return best


def verdict(condition):
    return "참" if condition else "거짓"


ratios = {}
for name, task in (("대기", wait_task), ("계산", cpu_task)):
    serial = best_seconds(run_serial, task)
    threads = best_seconds(run_threads, task)
    ratios[name] = serial / threads
    print(f"측정 {name} 작업: 직렬 {serial:.3f}초, "
          f"스레드 {WORKERS}개 {threads:.3f}초, {ratios[name]:.2f}배")

same = run_serial(cpu_task) == run_threads(cpu_task)
print(f"두 방식의 계산 결과가 같은가: {verdict(same)}")
print(f"판정 대기 작업은 2배 넘게 빨라진다: {verdict(ratios['대기'] > 2)}")
print(f"판정 계산 작업은 2배까지 빨라지지 않는다: {verdict(ratios['계산'] < 2)}")
```

```text
측정 대기 작업: 직렬 0.400초, 스레드 4개 0.101초, 3.97배
측정 계산 작업: 직렬 0.059초, 스레드 4개 0.077초, 0.77배
두 방식의 계산 결과가 같은가: 참
판정 대기 작업은 2배 넘게 빨라진다: 참
판정 계산 작업은 2배까지 빨라지지 않는다: 참
```

이 글의 측정값은 Intel Core Ultra 5 226V, Linux 7.0, CPython 3.11.15, GCC 15.2.0 `-O2`, OpenJDK 21에서 얻었다. 스레드 4개가 완전히 겹치면 4배가 되므로 판정 기준은 그 절반인 2배로 잡았다. 대기 작업은 $c$가 0에 가까워 네 번의 대기가 거의 한 번으로 줄어든다. 계산 작업은 $w$가 0이어서 식의 두 시간이 같아진다. 코어가 놀고 있어도 GIL을 얻지 못한 스레드는 바이트코드를 진행하지 못한다.

계산하는 스레드가 GIL을 끝까지 쥐고 있는 것은 아니다. 다른 스레드가 기다리면 일정 간격 뒤 양보하라는 요청을 받으며, 이 간격은 `sys.setswitchinterval`로 바꿀 수 있다. 간격을 바꾸면 누가 먼저 실행하는지가 달라질 뿐 계산 총량은 그대로다.

GIL이 프로그램의 데이터까지 지켜 준다고 생각해서도 안 된다. `count += 1`은 값을 읽고, 더하고, 저장하는 여러 단계다. GIL은 인터프리터의 내부 상태를 보호할 뿐 이 단계들이 한 덩어리로 실행된다고 보장하지 않는다. 공유 값을 고친다면 Python에서도 잠금이 필요하다.

PEP 703은 GIL 없이 빌드할 수 있는 CPython을 제안한 문서다. GIL을 떼려면 참조 수를 여러 스레드가 안전하게 고치는 방법부터 다시 설계해야 한다. 그런 빌드에서는 위의 $nc$ 항이 코어 수만큼 나뉠 수 있으므로, 이 절의 결론은 GIL이 있는 빌드에 한정된다.

## 커널 스레드 위에 얹은 가상 스레드

스레드를 스케줄링하는 주체는 커널일 수도 있고 사용자 공간의 런타임일 수도 있다. 사용자 스레드를 커널 스레드에 대응시키는 방식은 세 가지로 나뉜다.

| 방식 | 전환 주체 | 하나가 커널에서 블로킹되면 | 예 |
|---|---|---|---|
| 1:1 | 커널 | 그 스레드만 기다린다 | Linux의 pthread, CPython의 스레드, Java 플랫폼 스레드 |
| N:1 | 런타임 | 같은 커널 스레드에 얹힌 전부가 멈춘다 | 커널 스레드 하나 위에서 도는 사용자 스레드 라이브러리. asyncio 이벤트 루프는 스레드가 아닌 태스크를 돌리지만 구조가 비슷하다 |
| M:N | 런타임과 커널 | 런타임이 떼어 낼 수 있으면 하나만 기다린다 | Java 가상 스레드 |

1:1은 단순하고 여러 코어를 쓰지만, 기다리기만 하는 스레드에도 커널 스레드와 스택을 하나씩 배정한다. N:1은 전환할 때 커널에 들어가지 않아 가볍다. 대신 코어 하나만 쓰고, 사용자 스레드 하나가 블로킹 호출을 하면 나머지도 멈춘다.

`asyncio` 태스크는 사용자 스레드가 아니라 이벤트 루프가 실행하는 코루틴이다. 스레드처럼 자기 호출 스택을 따로 갖지 않으며, `await` 지점에서만 이벤트 루프에 제어를 돌려줄 수 있다. 그래도 커널 스레드 하나에 여러 실행 흐름이 얹힌다는 점은 N:1과 같다. 태스크 안에서 `time.sleep`을 부르면 이벤트 루프 전체가 서는 까닭이다.

Java 21의 가상 스레드는 M:N이다. 가상 스레드는 실행할 때만 캐리어(carrier)라고 부르는 플랫폼 스레드에 올라탄다. JDK의 블로킹 연산을 만나면 대개 캐리어에서 내려오고, 스택 프레임은 힙에 보관된다. 캐리어 하나로 세 요청을 처리하는 흐름은 다음과 같다.

```text
시각   캐리어 C0에서 실행   기다리는 가상 스레드
t0     V0가 요청 전송       없음
t1     V1이 요청 전송       V0
t2     V2가 요청 전송       V0, V1
t3     할 일 없음           V0, V1, V2
t4     V1이 응답 처리       V0, V2        V1의 응답이 먼저 도착
```

코드는 요청마다 순서대로 읽히는 블로킹 방식인데, 기다리는 동안 커널 스레드를 붙잡지 않는다. 다음 프로그램은 작업 1만 개를 모두 대기시킨 채 플랫폼 스레드의 수를 센다. `arrived`가 0이 되었다면 1만 개가 모두 시작한 것이고, `release`를 아직 열지 않았으므로 끝난 작업은 있을 수 없다.

```java
import java.io.PrintStream;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

class Main {
    static final int TASKS = 10_000;

    public static void main(String[] args) throws Exception {
        System.setOut(new PrintStream(System.out, true, StandardCharsets.UTF_8));
        CountDownLatch arrived = new CountDownLatch(TASKS);
        CountDownLatch release = new CountDownLatch(1);
        List<Future<Boolean>> futures = new ArrayList<>();

        try (var executor = Executors.newVirtualThreadPerTaskExecutor()) {
            for (int i = 0; i < TASKS; i++) {
                futures.add(executor.submit(() -> {
                    arrived.countDown();
                    release.await();   // 캐리어에서 내려와 기다린다
                    return Thread.currentThread().isVirtual();
                }));
            }
            arrived.await();           // 모든 작업이 시작할 때까지 기다린다

            long started = TASKS - arrived.getCount();
            long finished = futures.stream().filter(Future::isDone).count();
            int platform = ManagementFactory.getThreadMXBean().getThreadCount();
            System.out.println("시작한 작업: " + started);
            System.out.println("그중 이미 끝난 작업: " + finished);
            System.out.println("측정 살아 있는 플랫폼 스레드: " + platform);
            System.out.println("판정 플랫폼 스레드가 작업 수의 10분의 1보다 적다: "
                    + (platform < TASKS / 10 ? "참" : "거짓"));
            release.countDown();
        }

        int completed = 0;
        for (Future<Boolean> future : futures) {
            if (future.get()) {
                completed++;
            }
        }
        System.out.println("완료된 가상 스레드 작업: " + completed);
    }
}
```

```text
시작한 작업: 10000
그중 이미 끝난 작업: 0
측정 살아 있는 플랫폼 스레드: 14
판정 플랫폼 스레드가 작업 수의 10분의 1보다 적다: 참
완료된 가상 스레드 작업: 10000
```

`ThreadMXBean`은 가상 스레드를 세지 않고 플랫폼 스레드만 센다. 작업마다 플랫폼 스레드를 배정했다면 이 수가 작업 수보다 작을 수 없다.

가상 스레드는 기다리는 작업을 많이 품게 해 줄 뿐 계산을 빠르게 하지는 않는다. JDK 21의 가상 스레드 스케줄러에는 시간 조각으로 계산을 끊어 주는 기능이 없어서, 계산만 하는 가상 스레드가 캐리어를 모두 차지하면 다른 가상 스레드는 기다려야 한다. 또 JDK 21에서는 `synchronized` 블록이나 네이티브 메서드 안에서 블로킹하면 캐리어에서 내려오지 못한다. 이를 고정(pinning)이라고 한다.

스레드 풀의 크기가 우연히 맡던 역할도 사라진다. 플랫폼 스레드 200개로 처리하던 서버는 데이터베이스에도 최대 200개의 요청만 보냈다. 가상 스레드로 바꾸면 이 제한이 없어지므로, 뒤쪽 자원의 한도는 세마포어처럼 드러난 장치로 따로 걸어야 한다. 커널이 I/O 완료를 알려 주는 방식은 [페이지 캐시와 비동기 I/O](/posts/cs-io-async/)에서 다룬다.

## DataLoader 워커가 프로세스인 이유

PyTorch의 DataLoader는 `num_workers`를 1 이상으로 주면 그 수만큼 워커 프로세스를 만든다. 전처리에는 샘플을 고르고 변환하고 배치로 묶는 Python 코드가 섞인다. 이를 스레드로 나누면 GIL이 필요한 부분이 앞 절의 $nc$로 쌓인다. GPU에 연산을 지시하는 학습 루프도 Python으로 실행되므로 전처리 스레드와 같은 GIL을 두고 다툰다. 프로세스를 나누면 인터프리터와 GIL이 각각 하나씩 생겨 여러 코어에서 동시에 전처리할 수 있다.

필요한 워커 수는 두 속도의 비율에서 나온다. 배치 하나의 전처리에 240 ms, 학습 스텝에 50 ms가 걸린다고 가정하자. 워커 $W$개는 평균 $240/W$ ms마다 배치를 하나씩 내놓는다. 이 간격이 50 ms 이하여야 하므로 $W \ge 4.8$, 즉 5개가 필요하다. 4개라면 배치가 60 ms마다 나와 GPU가 스텝마다 평균 10 ms를 논다. 코어와 저장장치에 여유가 있고 전달 비용이 작다는 전제에서의 하한이다.

격리의 대가도 프로세스에서 나온다. 첫째는 전달이다. 워커가 만든 배치는 다른 주소 공간에 있으므로 포인터로 넘길 수 없다. PyTorch는 텐서의 내용을 공유 메모리에 두고 이를 찾을 정보를 보내 큰 복사를 줄인다. 일반 Python 객체는 직렬화해서 보내고 받는 쪽에서 다시 만든다.

둘째는 메모리다. fork로 만든 워커는 부모의 데이터셋 객체를 copy-on-write로 공유하며 시작한다. 그런데 CPython에서는 일반 객체를 읽기만 해도 참조 수가 바뀌고, 이 값은 객체 안에 들어 있다.

```text
워커가 samples[i]를 읽는다
  → 해당 객체의 참조 수를 1 늘린다
  → 객체가 놓인 페이지에 쓰기가 일어난다
  → 부모와 함께 쓰던 페이지이므로 페이지 폴트 뒤 전체를 복사한다
```

Python 코드에서는 읽기인데 메모리에서는 쓰기다. 작은 객체 수백만 개로 된 2 GiB짜리 리스트를 워커 4개가 모두 훑으면, 최악의 경우 워커마다 복사본이 생겨 부모의 것까지 10 GiB가 된다. 에폭이 진행될수록 메모리가 서서히 늘어 누수처럼 보인다. 숫자형 NumPy 배열은 객체 하나가 연속된 버퍼를 가리키고 원소에는 참조 수가 없다. 원소를 읽어도 버퍼의 페이지는 바뀌지 않으므로 공유가 유지된다.

셋째는 시작 방식이다. 부모가 이미 여러 스레드를 돌리거나 GPU 런타임을 초기화했다면 fork한 자식이 그 상태를 이어받아 문제가 될 수 있다. 새 인터프리터를 띄우는 `spawn`은 이를 피하지만, 모듈을 다시 불러오고 데이터셋을 직렬화해 보내므로 시작이 느리고 부모의 객체를 공유하지도 못한다. 기본 시작 방식은 운영체제와 Python 버전에 따라 다르므로, 동작이 여기에 달렸다면 코드에 적어 두는 편이 낫다.

실행 단위의 선택은 다음처럼 정리된다.

| 작업의 성격 | 맞는 실행 단위 | 이유 |
|---|---|---|
| 외부 응답 대기 | 스레드, 비동기 태스크, 가상 스레드 | 대기는 겹칠 수 있다 |
| Python 바이트코드 | 프로세스 | GIL이 프로세스마다 따로 있다 |
| GIL을 놓는 네이티브 계산 | 스레드도 가능 | 계산이 겹치고 메모리를 공유한다 |
| 메모리 오류로 죽을 수 있는 네이티브 코드 | 프로세스 | 비정상 종료해도 다른 프로세스의 전용 메모리는 망가지지 않는다 |

마지막 줄의 격리는 주소 공간에 한정된다. 공유 메모리에 잘못 쓴 값은 상대 프로세스에도 보이고, 파일을 지우거나 네트워크로 데이터를 보내는 일은 프로세스를 나눈 것만으로 막히지 않는다. 믿을 수 없는 코드를 돌리려면 권한과 접근 범위를 따로 제한해야 한다.

## 메모리 합계와 코어 수를 잘못 읽는 경우

프로세스별 메모리를 더해 전체 사용량이라고 읽으면 틀릴 수 있다. Linux의 RSS는 프로세스가 매핑한 물리 페이지를 공유 여부와 상관없이 모두 센다. 부모와 워커 4개가 2 GiB를 온전히 공유하고 있으면 RSS 합계는 10 GiB지만 실제 프레임은 2 GiB다. PSS는 페이지를 공유하는 프로세스 수로 나눠 세므로 각각 0.4 GiB, 합계 2 GiB가 된다. copy-on-write가 깨지고 있는지 보려면 RSS보다 PSS 합계의 변화를 보는 편이 정확하다.

코어 수로 워커 수를 정할 때도 주의할 점이 있다. 컨테이너의 CPU 제한은 [cgroup](/posts/skala-container-day2-kernel/)이 시간 할당량으로 건다. CPython의 `os.cpu_count()`는 논리 CPU의 수를 돌려주며 이 할당량을 반영하지 않는다. 논리 CPU가 64개인 서버에서 CPU 2개로 제한한 컨테이너가 워커 64개를 띄우면, 앞에서 센 것처럼 계산량은 그대로인 채 스위치와 메모리 사용만 늘어난다.

교과서의 상태 모형도 도구가 보여 주는 것과 조금 다르다. Linux의 `ps`는 준비와 실행을 모두 `R`로 표시하므로, `R`이 많다고 해서 모두 CPU를 쓰고 있는 것은 아니다. 대기는 신호로 깨울 수 있는 `S`와 그렇지 않은 `D`로 나뉜다. 저장장치 응답을 기다리는 프로세스가 `D`에 머물면 종료 신호를 보내도 곧바로 끝나지 않을 수 있다.

fork를 메모리 두 배로 읽는 것도, 공짜로 읽는 것도 맞지 않는다. 처음에는 페이지 테이블만큼의 비용이 들고, 이후 비용은 어느 쪽이 얼마나 많은 비공유 페이지에 쓰느냐로 정해진다. 큰 페이지를 쓰는 환경에서는 한 번에 복사하는 단위도 달라질 수 있다.

## 실행 단위의 선택이 드러나는 글

- [TigerVector](/posts/tigervector/): 인덱스 병합 스레드 수를 CPU 사용률에 맞춰 조정해 질의와 자원을 나누고, 스레드별 ID 범위를 갈라 같은 ID의 변경 순서를 지킨다.
- [ZeRO](/posts/zero-memory-optimizations-toward-training-trilli/): 데이터 병렬 프로세스가 모델 상태를 나눠 저장하고, 필요한 분할은 [집합통신](/posts/cs-collective-communication/)으로 주고받는다.
- [Python 1일차 기록](/posts/skala-python-day1/): GIL을 기준으로 비동기 수집과 `multiprocessing`을 가르고, 프로세스 생성과 직렬화 비용 때문에 청크가 충분히 무거워야 함을 짚는다.
- [Java와 Spring Boot 1일차 기록](/posts/skala-java-springboot-day1/): 여러 스레드가 힙의 같은 계좌 객체를 고칠 때 생기는 경쟁 상태를 `synchronized`로 막는다.
- [격리를 만드는 커널 기능들](/posts/skala-container-day2-kernel/): 네임스페이스로 프로세스가 보는 범위를 나누고, cgroup으로 CPU와 메모리, 프로세스 수를 제한한다.

## 참고문헌

- Remzi H. Arpaci-Dusseau, Andrea C. Arpaci-Dusseau, *Operating Systems: Three Easy Pieces*, 교재. <https://pages.cs.wisc.edu/~remzi/OSTEP/>
- Linux man-pages, *clone(2)*, 매뉴얼. <https://man7.org/linux/man-pages/man2/clone.2.html>
- OpenJDK, *JEP 444: Virtual Threads*, JEP. <https://openjdk.org/jeps/444>
- Sam Gross, *PEP 703 – Making the Global Interpreter Lock Optional in CPython*, PEP. <https://peps.python.org/pep-0703/>
