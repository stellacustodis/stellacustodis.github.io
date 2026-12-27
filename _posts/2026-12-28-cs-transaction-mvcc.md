---
title: "트랜잭션 격리 수준과 MVCC"
date: 2026-12-28 05:19:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, database, transaction, mvcc, concurrency]
description: "격리 수준이 막는 이상 현상을 충돌 그래프로 따지고, MVCC의 가시성 규칙과 write skew, SSI, 낙관적 잠금을 작은 추적으로 설명한다."
permalink: /posts/cs-transaction-mvcc/
math: true
---

벡터 데이터베이스에서 문서의 임베딩을 바꾸는 동안에도 검색 질의는 계속 들어온다. [TigerVector](/posts/tigervector/)는 커밋된 벡터 변경에 트랜잭션 번호(TID)를 붙여 델타로 쌓고, 질의마다 자기 TID에서 보이는 스냅샷과 변경분을 합쳐 답을 만든다. 새 인덱스 스냅샷으로 전환한 뒤에도, 실행 중인 모든 트랜잭션에서 새 스냅샷이 보일 때까지 옛 스냅샷과 델타 파일을 지우지 않는다.

이 설계에는 세 가지 질문이 들어 있다. 읽는 쪽은 어느 시점의 값을 봐야 하는가, 여럿이 동시에 고치면 무엇이 보장되는가, 옛 버전은 언제 지워도 되는가. 앞의 두 질문에 답하는 약속이 격리 수준(isolation level)이고, 그 약속을 여러 버전으로 구현하는 기법이 다중 버전 동시성 제어(MVCC, multi-version concurrency control)다. 세 번째 질문은 MVCC를 쓰는 대가로 생긴다.

## 트랜잭션의 네 가지 약속

**트랜잭션**은 여러 읽기와 쓰기를 하나로 묶어 커밋하거나 통째로 취소하는 작업 단위다. ACID는 이 단위에 붙는 네 가지 성질이다.

| 성질 | 약속 | 주로 맡는 장치 |
|---|---|---|
| 원자성(atomicity) | 쓰기가 전부 반영되거나 하나도 반영되지 않는다 | 로그, 롤백 |
| 일관성(consistency) | 올바른 상태를 올바른 상태로 옮긴다 | 선언된 제약, 트랜잭션 코드 |
| 격리(isolation) | 동시에 실행된 다른 트랜잭션의 간섭을 제한한다 | 잠금, 버전 |
| 지속성(durability) | 커밋을 알린 변경은 장애 뒤에도 남는다 | 기록 선행 로그, 저장장치 동기화 |

원자성은 중간에 실패했을 때의 약속이다. 다른 트랜잭션이 중간 상태를 볼 수 있는지는 격리가 정한다. 지속성은 로그를 저장장치까지 내리는 시점에 달려 있으며, 그 경로는 [페이지 캐시와 비동기 I/O](/posts/cs-io-async/)에서 이어진다.

일관성은 데이터베이스 혼자 지킬 수 없다. 외래 키나 유일성처럼 선언한 제약은 데이터베이스가 검사하지만, "준비된 복제본이 하나 이상"처럼 선언하지 않은 불변식은 트랜잭션 코드가 지킨다. 각 트랜잭션이 혼자 실행될 때 불변식을 보존한다고 하자. 처음 상태가 올바르면 첫 트랜잭션 뒤의 상태도 올바르고, 같은 논리로 그다음 상태도 올바르다. 따라서 하나씩 차례로 실행하면 불변식이 유지된다. 동시에 실행한 결과가 차례로 실행한 결과와 같다면 이 논증을 그대로 쓸 수 있다. 직렬 가능성이 격리의 기준이 되는 이유다.

## 직렬 가능성과 충돌 그래프

스케줄은 여러 트랜잭션의 연산을 실행 순서대로 늘어놓은 것이다. 한 트랜잭션이 끝난 뒤 다음 트랜잭션이 시작하면 직렬 스케줄이다. 어떤 스케줄의 효과가 직렬 스케줄 가운데 적어도 하나와 같으면 **직렬 가능**(serializable)하다고 한다. 어느 순서와 같아야 하는지는 정하지 않는다.

남은 GPU 수가 10일 때 T1은 1개, T2는 3개를 가져간다고 하자. 둘 다 값을 읽고 애플리케이션에서 뺀 뒤 결과를 쓴다. `r1`은 T1의 읽기, `w1`은 T1의 쓰기다. 각 트랜잭션 안의 순서를 지키면 가능한 스케줄은 $\binom{4}{2}=6$개다.

| 실행 순서 | T1이 읽은 값 | T2가 읽은 값 | 최종값 |
|---|---:|---:|---:|
| r1 w1 r2 w2 | 10 | 9 | 6 |
| r2 w2 r1 w1 | 7 | 10 | 6 |
| r1 r2 w1 w2 | 10 | 10 | 7 |
| r1 r2 w2 w1 | 10 | 10 | 9 |
| r2 r1 w1 w2 | 10 | 10 | 7 |
| r2 r1 w2 w1 | 10 | 10 | 9 |

올바른 답 6은 직렬 스케줄 두 개에서만 나온다. 나머지 네 개는 한쪽의 차감이 사라진다.

값을 계산하지 않고 순서만으로 이를 판정하는 도구가 충돌 그래프다. 서로 다른 트랜잭션의 두 연산이 같은 항목을 다루고 적어도 하나가 쓰기이면 충돌한다. 충돌하는 연산은 순서를 바꾸면 읽은 값이나 최종값이 달라질 수 있다. 트랜잭션을 노드로 두고, Ti의 연산이 충돌하는 Tj의 연산보다 먼저 나오면 Ti에서 Tj로 간선을 긋는다. 세 번째 스케줄에 적용하면 다음과 같다.

```text
스케줄: r1(x) r2(x) w1(x) w2(x)

r1(x) 다음 w2(x)  →  T1 → T2
r2(x) 다음 w1(x)  →  T2 → T1
w1(x) 다음 w2(x)  →  T1 → T2

순환: T1 → T2 → T1
```

간선 Ti → Tj는 직렬 순서에서도 Ti가 앞서야 한다는 조건이다. 순환이 있으면 T1이 T2보다 앞서면서 뒤에 있어야 하므로 그런 순서가 없다. 순환이 없으면 위상 정렬로 모든 간선을 만족하는 순서를 얻고, 충돌하지 않는 이웃 연산을 교환해 그 직렬 스케줄로 바꿀 수 있다. 이 성질이 충돌 직렬 가능성이다.

충돌 직렬 가능성은 직렬 가능성의 충분조건이지 필요조건은 아니다. `r1(x) w2(x) w1(x) w3(x)`에는 T1과 T2 사이에 순환이 있다. 그러나 T1은 처음 값을 읽었고 마지막 값은 T3이 썼으므로 효과는 T1, T2, T3 순서와 같다. 충돌 그래프는 이런 경우를 거부하는 대신 판정이 간단하다.

## 이상 현상과 표준 격리 수준의 빈틈

모든 실행에 직렬 가능성을 요구하면 대기나 중단이 늘어난다. 그래서 일부 간섭을 허용하는 약한 격리 수준이 있다. 무엇을 허용하는지는 이상 현상으로 구분한다. `c`는 커밋, `P`는 검색 조건이다.

| 현상 | 대표 순서 | 어긋나는 점 |
|---|---|---|
| dirty read | w1(x) r2(x), T1은 아직 진행 중 | 커밋되지 않은 값을 읽는다 |
| non-repeatable read | r1(x) w2(x) c2 r1(x) | 같은 행을 다시 읽었더니 값이 다르다 |
| phantom read | r1(P) w2(P에 맞는 새 행) c2 r1(P) | 조건에 맞는 행의 집합이 달라진다 |
| lost update | r1(x) w2(x) c2 w1(x) c1 | 옛 값으로 계산한 쓰기가 T2의 변경을 덮는다 |
| write skew | r1(x, y) r2(x, y) w1(x) w2(y) | 서로 다른 행을 써서 함께 불변식을 깬다 |

SQL 표준은 이 가운데 앞의 세 현상으로 격리 수준을 나눈다.

| 표준 격리 수준 | dirty read | non-repeatable read | phantom read |
|---|---|---|---|
| READ UNCOMMITTED | 허용 | 허용 | 허용 |
| READ COMMITTED | 금지 | 허용 | 허용 |
| REPEATABLE READ | 금지 | 금지 | 허용 |
| SERIALIZABLE | 금지 | 금지 | 금지 |

Berenson 등은 이 정의의 문제를 지적했다. 첫째, 현상을 설명한 문장이 두 가지로 읽힌다. dirty read를 "읽은 뒤 T1이 롤백한 경우"로 좁게 읽으면 다음 이체는 세 현상 어디에도 걸리지 않는다. x와 y는 각각 50이고, T1이 x에서 y로 40을 옮긴다.

```text
r1(x=50) w1(x=10) r2(x=10) r2(y=50) c2 r1(y=50) w1(y=90) c1

T2가 본 합: 10 + 50 = 60
이체 전후의 합: 50 + 50 = 10 + 90 = 100
```

T1은 롤백하지 않았고, 같은 값을 두 번 읽거나 조건 검색을 반복한 트랜잭션도 없다. 그런데 T2는 어떤 직렬 실행에서도 나올 수 없는 합을 봤다. 이를 막으려면 T1의 결말과 관계없이 커밋 전의 값을 읽는 순서 자체를 금지하는 넓은 해석이 필요하다.

둘째, 세 현상을 금지하는 것만으로는 직렬 가능성이 나오지 않는다. 뒤에서 볼 write skew에는 세 현상이 모두 없지만 직렬 순서도 없다. 표준은 SERIALIZABLE에 대해 직렬 실행과 같은 효과를 별도로 요구하므로, 위의 표만 외우면 이 요구를 놓친다. 셋째, 커밋되지 않은 쓰기를 다른 트랜잭션이 덮는 dirty write가 표에 없다. 이를 허용하면 롤백할 때 어느 값으로 되돌려야 하는지부터 불분명해진다.

## 2단계 잠금이 순환을 막는 방식

2단계 잠금(two-phase locking, 2PL)은 읽기 전에 공유 잠금, 쓰기 전에 배타 잠금을 얻는다. 공유 잠금끼리는 함께 잡을 수 있고, 배타 잠금은 다른 트랜잭션의 어떤 잠금과도 함께 잡을 수 없다. 핵심 규칙은 하나다. 잠금을 하나라도 놓은 뒤에는 새 잠금을 얻지 않는다. 그래서 실행이 잠금을 늘리는 단계와 줄이는 단계로 나뉜다.

이 규칙이 순환을 막는 이유는 시각을 비교하면 드러난다. Ti가 마지막 잠금을 얻은 시각을 $L_i$라고 하자. 충돌 그래프에 Ti → Tj가 있으면 Ti가 항목 x의 잠금을 놓은 뒤에 Tj가 그 잠금을 얻었다.

$$
L_i < \mathrm{release}_i(x) < \mathrm{acquire}_j(x) \le L_j
$$

첫 부등호가 2단계 규칙에서 나온다. 간선을 따라갈 때마다 $L$이 커지므로 순환이 있으면 $L_1 < L_1$이 되어 모순이다. 연산마다 잠금을 잡더라도 x의 잠금을 놓은 뒤 y의 잠금을 얻으면 첫 부등호가 깨지고 순환이 생길 수 있다.

기본 규칙만으로는 커밋 전에 잠금을 놓을 수 있어 dirty read가 남는다. 쓰기 잠금을 트랜잭션이 끝날 때까지 유지하는 방식을 엄격한 2단계 잠금이라고 한다. phantom을 막으려면 잠금의 범위도 달라져야 한다. 아직 없는 행은 잠글 수 없으므로 검색 조건이나 인덱스 구간을 잠근다. 정렬된 인덱스에서 구간이 이웃한 항목으로 표현되는 구조는 [B+Tree와 LSM 트리](/posts/cs-storage-index/)와 연결된다.

앞의 GPU 차감을 2PL로 실행하면 lost update 대신 교착상태(deadlock)가 생길 수 있다.

```text
T1: x의 공유 잠금 획득
T2: x의 공유 잠금 획득
T1: x의 배타 잠금 요청 → T2를 기다림
T2: x의 배타 잠금 요청 → T1을 기다림
```

데이터베이스는 한쪽을 중단해 대기를 풀고, 중단된 쪽은 처음부터 다시 실행한다. 교착상태의 조건과 회피법은 [동기화와 교착상태](/posts/cs-synchronization/)가 다룬다. 처음부터 `SELECT ... FOR UPDATE`로 읽으면 공유 잠금을 배타 잠금으로 올리는 과정이 없어 이 형태의 교착상태는 피한다.

잠금만으로 격리를 구현하면 읽기와 쓰기가 서로를 막는다. 테이블 전체를 훑는 긴 집계가 공유 잠금을 끝까지 들고 있으면 그 행을 고치려는 쓰기가 기다린다. MVCC는 이 대기를 줄이려고 옛 버전을 남긴다.

## 버전 사슬과 스냅샷의 가시성

MVCC에서 갱신은 값을 바꾸는 동시에 이전 버전을 읽을 수 있게 남긴다. 읽는 트랜잭션은 자기 스냅샷에 맞는 버전을 고른다. MVCC는 구현 기법이고 격리 수준은 보장이다. 문장마다 스냅샷을 새로 찍으면 READ COMMITTED에 가까운 동작이 되고, 트랜잭션 내내 하나를 쓰면 **스냅샷 격리**(snapshot isolation)의 읽기 규칙이 된다.

PostgreSQL 방식의 모형으로 가시성을 따져 보자. 버전에는 만든 트랜잭션 번호 `xmin`과, 삭제하거나 새 버전으로 대체한 트랜잭션 번호 `xmax`가 있다. 스냅샷은 두 가지를 기록한다. `next`는 아직 배정되지 않은 첫 번호이고, `active`는 스냅샷을 찍을 때 진행 중이던 다른 트랜잭션의 목록이다.

```text
스냅샷에 반영된 xid = 자기 자신
                    또는 (xid < next, active에 없음, 커밋됨)

보이는 버전 = xmin은 반영되었고 xmax는 반영되지 않은 버전
```

다음 순서로 한 행이 바뀌었다고 하자.

```text
10이 100을 쓰고 커밋
A: 15가 스냅샷을 찍음     next=21, active={20}
20이 120으로 바꾸고 커밋
25가 130으로 바꾸다 롤백
B: 28이 스냅샷을 찍음     next=29, active={15}
C: 30이 스냅샷을 찍음     next=31, active={15, 28}
30이 150으로 바꾸고 커밋
D: 33이 스냅샷을 찍음     next=34, active={15, 28}
```

네 버전을 각 스냅샷에서 판정하면 다음과 같다.

| 값 | xmin | xmax | A | B | C | D |
|---:|---:|---:|---|---|---|---|
| 100 | 10 | 20 | 보임 | 20이 대체 | 20이 대체 | 20이 대체 |
| 120 | 20 | 30 | 20이 진행 중 | 보임 | 자신이 대체 | 30이 대체 |
| 130 | 25 | 없음 | next 이후 | 롤백됨 | 롤백됨 | 롤백됨 |
| 150 | 30 | 없음 | next 이후 | next 이후 | 자신이 만듦 | 보임 |

스냅샷마다 보이는 버전은 하나다. A의 열은 `active`가 필요한 이유를 보여 준다. 나중에 확인하면 20은 커밋된 상태다. 커밋 여부만 보면 A가 읽는 값이 도중에 바뀐다. 반대로 값 130의 행은 커밋 기록이 필요한 이유다. 25는 B가 스냅샷을 찍을 때 이미 끝나 `active`에 없지만, 롤백했으므로 보여서는 안 된다.

C 예제는 이 판정을 함수로 옮긴 것이다. 모든 판정을 30이 커밋된 뒤에 한다. 15가 처음 찍은 스냅샷과 나중에 새로 찍은 스냅샷도 비교한다.

```c
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef uint32_t txid;
enum status { IN_PROGRESS, COMMITTED, ABORTED };

struct version {
    int value;
    txid xmin, xmax;               /* 만든 쪽, 대체한 쪽. 0이면 없음 */
    const struct version *older;
};

struct snapshot {
    txid self, next;               /* next 이상은 스냅샷 뒤의 번호 */
    const txid *active;
    size_t n_active;
};

static enum status commit_log[40];

static bool in_snapshot(txid xid, const struct snapshot *s)
{
    if (xid == 0) return false;
    if (xid == s->self) return true;
    if (xid >= s->next) return false;
    for (size_t i = 0; i < s->n_active; i++)
        if (s->active[i] == xid) return false;
    return commit_log[xid] == COMMITTED;
}

static bool visible(const struct version *v, const struct snapshot *s)
{
    return in_snapshot(v->xmin, s) && !in_snapshot(v->xmax, s);
}

int main(void)
{
    const struct version v1 = {100, 10, 20, NULL};
    const struct version v2 = {120, 20, 30, &v1};
    const struct version v3 = {130, 25, 0, &v2};
    const struct version v4 = {150, 30, 0, &v3};
    const txid at_a[] = {20}, at_b[] = {15}, at_cd[] = {15, 28};
    const txid later[] = {28, 33};
    const struct { const char *name; struct snapshot snap; } cases[] = {
        {"A (15의 첫 스냅샷)", {15, 21, at_a, 1}},
        {"15가 새로 찍은 스냅샷", {15, 34, later, 2}},
        {"B (28)", {28, 29, at_b, 1}},
        {"C (30 자신)", {30, 31, at_cd, 2}},
        {"D (33)", {33, 34, at_cd, 2}},
    };

    commit_log[10] = commit_log[20] = commit_log[30] = COMMITTED;
    commit_log[25] = ABORTED;

    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        int value = -1, count = 0;
        for (const struct version *v = &v4; v != NULL; v = v->older) {
            if (visible(v, &cases[i].snap)) {
                value = v->value;
                count++;
            }
        }
        printf("%s: 값 %d, 보이는 버전 %d개\n", cases[i].name, value, count);
    }
    return 0;
}
```

```text
A (15의 첫 스냅샷): 값 100, 보이는 버전 1개
15가 새로 찍은 스냅샷: 값 150, 보이는 버전 1개
B (28): 값 120, 보이는 버전 1개
C (30 자신): 값 150, 보이는 버전 1개
D (33): 값 150, 보이는 버전 1개
```

첫 두 줄은 같은 트랜잭션이 스냅샷을 유지할 때와 새로 찍을 때의 차이다. 앞의 것은 반복해서 읽어도 값이 같고, 뒤의 것은 non-repeatable read를 만든다.

실제 구현은 이보다 복잡하다. PostgreSQL은 같은 트랜잭션 안의 명령 순서와 서브트랜잭션을 구분하고, `xmax`에 행을 잠그기만 한 트랜잭션이 기록되는 경우도 처리한다. 이 모형은 최신 버전에서 과거로 잇지만, PostgreSQL의 갱신 사슬은 옛 튜플에서 새 튜플로 이어진다. InnoDB는 레코드에 마지막으로 바꾼 트랜잭션 번호를 두고, 보이지 않으면 undo 로그를 따라 이전 버전을 만든다. 롤백한 변경은 undo로 되돌린다.

### 오래된 버전을 지우는 시점

어떤 버전을 대체한 트랜잭션이 커밋했고, 현재와 미래의 모든 스냅샷에 그 대체가 반영되면 옛 버전은 더 이상 읽히지 않는다. 롤백한 트랜잭션이 만든 버전은 누구에게도 보이지 않는다.

살아 있는 스냅샷마다 모든 버전을 검사하는 대신 경계 번호 하나로 판정할 수도 있다. 아직 진행 중으로 볼 가능성이 있는 가장 오래된 번호를 경계로 잡고, 커밋된 `xmax`가 그보다 작은 버전만 지운다. 위 예에서 15가 살아 있으면 경계는 15 이하다. 값 100의 `xmax` 20과 값 120의 `xmax` 30은 모두 경계보다 작지 않으므로 둘 다 남는다. 살아 있는 스냅샷이 A와 D뿐이라 값 120을 읽을 트랜잭션이 없어도 마찬가지다.

PostgreSQL의 `VACUUM`도 이런 경계를 쓰지만, 위 규칙은 실행 중인 트랜잭션만 고려한 단순화다. 실제 경계는 복제 슬롯이나 2단계 커밋에서 준비만 해 둔 트랜잭션 때문에 더 오래된 번호에 머물 수 있다. 튜플을 지울지도 번호 비교만으로 정하지 않고, 그 튜플을 만들고 대체한 트랜잭션이 커밋했는지 롤백했는지를 함께 확인한다. 따라서 오래 열린 트랜잭션이 없는데도 죽은 버전이 줄지 않으면 경계를 붙잡는 다른 요인을 찾아야 한다.

읽기만 하는 긴 트랜잭션도 경계를 붙잡으므로 비용을 만든다. 갱신이 초당 1,000번이고 스냅샷 하나가 1시간 열려 있다고 가정하면, 그동안 대체된 버전이 모두 남는다.

```text
남는 옛 버전 = 1,000 × 3,600 = 3,600,000개
버전 하나가 100 B라면 360 MB
```

일반 `VACUUM`은 죽은 버전의 공간을 다시 쓸 수 있게 만드는 작업이며, 파일 크기가 그만큼 줄어드는 것을 뜻하지는 않는다. InnoDB에서도 오래된 스냅샷은 undo 로그의 정리를 늦춘다.

## 스냅샷 격리가 놓치는 write skew

스냅샷 격리에는 읽기 규칙 외에 쓰기 규칙이 있다. 실행 구간이 겹친 두 트랜잭션이 같은 항목을 쓰면 먼저 커밋한 쪽만 성공한다. 이를 first-committer-wins라고 한다. 앞의 GPU 차감에서는 둘 다 x를 쓰므로 한쪽이 중단되고 lost update가 막힌다.

이 규칙은 쓰기 집합만 비교한다. 모델 서버의 복제본 a와 b가 모두 준비 상태이고, 적어도 하나는 남아야 한다고 하자. T1은 준비된 복제본이 2개 이상이면 a를 내리고, T2는 같은 조건에서 b를 내린다.

```text
단계                 T1의 스냅샷    T2의 스냅샷    커밋된 상태
시작                 a=1, b=1      a=1, b=1      a=1, b=1
T1: 합 2, a=0 예약   a=1, b=1      a=1, b=1      a=1, b=1
T2: 합 2, b=0 예약   a=1, b=1      a=1, b=1      a=1, b=1
T1 커밋              끝            a=1, b=1      a=0, b=1
T2 커밋              끝            끝            a=0, b=0
```

쓰기 집합은 {a}와 {b}라서 겹치지 않고 둘 다 커밋된다. 각자는 규칙을 지켰지만 결과는 불변식을 깬다. 직렬 실행에서는 뒤 트랜잭션이 합 1을 읽고 멈춘다.

얼마나 많은 순서에서 생기는지도 셀 수 있다. 각 트랜잭션을 시작, 판단과 쓰기, 커밋의 세 단계로 나누면 순서는 $\binom{6}{3}=20$개다. 겹치지 않는 순서는 T1이 먼저 끝나는 것과 T2가 먼저 끝나는 것 두 개뿐이다. 나머지 18개에서는 늦게 시작한 쪽도 상대가 커밋하기 전에 스냅샷을 찍으므로 둘 다 합 2를 본다.

Python 예제는 20개 순서를 모두 실행한다. 세 번째 실행에는 읽기와 쓰기의 관계를 검사하는 규칙을 더하고, 중단된 트랜잭션을 처음부터 다시 시작한다.

```python
from itertools import combinations


class Txn:
    def __init__(self, target):
        self.target = target                    # 내리려는 복제본
        self.step, self.start, self.commit = 0, None, None
        self.reads, self.writes = set(), {}


def read(versions, key, start):
    return [value for ts, value in versions[key] if ts <= start][-1]


def run(order, ssi=False):
    versions = {"a": [(0, 1)], "b": [(0, 1)]}   # (커밋 시각, 준비 상태)
    txns = [Txn("a"), Txn("b")]
    queue, clock, committed, aborts = list(order), 0, [], 0
    while queue:
        i = queue.pop(0)
        t = txns[i]
        if t.step == 0:
            t.start = clock
        elif t.step == 1:
            ready = 0
            for key in versions:
                ready += read(versions, key, t.start)
                t.reads.add(key)
            if ready >= 2:
                t.writes[t.target] = 0
        else:
            rivals = [u for u in committed if u.commit > t.start]
            ww = any(set(t.writes) & set(u.writes) for u in rivals)
            rw_out = any(t.reads & set(u.writes) for u in rivals)
            rw_in = any(u.reads & set(t.writes) for u in rivals)
            if ww or (ssi and rw_out and rw_in):
                aborts += 1
                txns[i] = Txn(t.target)         # 새 스냅샷으로 재시도
                queue += [i] * 3
                continue
            clock += 1
            t.commit = clock
            committed.append(t)
            for key, value in t.writes.items():
                versions[key].append((clock, value))
        t.step += 1
    return sum(read(versions, key, clock) for key in versions), aborts


every = [tuple(0 if k in first else 1 for k in range(6))
         for first in combinations(range(6), 3)]
serial = [(0, 0, 0, 1, 1, 1), (1, 1, 1, 0, 0, 0)]

for name, orders, ssi in [("직렬 실행", serial, False),
                          ("스냅샷 격리", every, False),
                          ("읽기-쓰기 검사 추가", every, True)]:
    results = [run(order, ssi) for order in orders]
    empty = sum(ready == 0 for ready, _ in results)
    aborts = sum(count for _, count in results)
    print(f"{name}: 순서 {len(orders)}개, 불변식 위반 {empty}개, 중단 {aborts}번")
```

```text
직렬 실행: 순서 2개, 불변식 위반 0개, 중단 0번
스냅샷 격리: 순서 20개, 불변식 위반 18개, 중단 0번
읽기-쓰기 검사 추가: 순서 20개, 불변식 위반 0개, 중단 18번
```

직렬 실행과 마지막 실행에서는 위반이 없다. 마지막 실행은 그 대가로 겹친 순서마다 한쪽을 중단한다.

### SSI가 찾는 위험한 구조

여러 버전이 있을 때의 그래프는 버전의 순서로 간선을 정한다. T1이 읽은 버전의 다음 버전을 T2가 만들었다면, T1은 T2보다 앞선 것처럼 행동한 셈이다. 이 간선 T1 → T2를 rw 반의존(anti-dependency)이라고 한다. 앞의 예에서는 T1이 읽은 b를 T2가 바꾸고 T2가 읽은 a를 T1이 바꿔 순환이 된다.

직렬 가능 스냅샷 격리(SSI, serializable snapshot isolation)는 스냅샷 격리 위에서 이런 의존 관계를 추적한다. Cahill 등의 방법은 스냅샷 격리의 직렬 불가능한 실행에 다음 구조가 들어 있다는 이론에 기댄다.

```text
T_in ──rw──> T_pivot ──rw──> T_out

이웃한 두 트랜잭션의 실행 구간은 서로 겹친다.
T_in과 T_out은 같은 트랜잭션일 수 있다.
```

Cahill 등의 기본 알고리즘은 실행 구간이 겹친 상대와 들어오는 rw 간선, 나가는 rw 간선을 함께 가진 트랜잭션이 생기면 관련된 하나를 중단한다. 직렬 불가능한 실행에는 이 구조가 들어 있지만, 이 구조가 있다고 모두 직렬 불가능한 것은 아니다. 전체 순환을 찾지 않으므로 검사가 가벼운 대신 문제가 없는 실행도 중단할 수 있다. T1이 x를 읽고, T2가 y를 읽고 x를 쓰며, T3이 y를 쓴다고 하자. T2는 두 간선을 모두 가지지만 T1, T2, T3 순서와 효과가 같다. 이런 중단은 거짓 양성이다.

PostgreSQL의 SERIALIZABLE은 SSI를 쓰며 커밋 순서도 따진다. 직렬 불가능한 실행에는 `T_out`이 구조 안에서 가장 먼저 커밋한 경우가 적어도 하나 있다. 그래서 다른 트랜잭션이 먼저 커밋한 구조는 중단 대상에서 뺄 수 있다. 거짓 양성이 줄지만 모두 없어지지는 않는다.

무엇을 읽었는지는 술어 잠금으로 기록하는데, 이 잠금은 다른 트랜잭션을 기다리게 하지 않고 위험한 구조를 찾는 데 쓰인다. 위 Python 코드는 두 트랜잭션만 다루는 축약형이다. 셋 이상이면 가운데 트랜잭션이 먼저 커밋한 뒤에 나머지 간선이 드러나는 경우까지 추적해야 한다.

SSI 없이 write skew를 막으려면 숨은 충돌을 드러내야 한다. 판단에 쓴 행을 `FOR UPDATE`로 모두 잠그거나, 두 트랜잭션이 함께 갱신하는 대표 행을 둔다. "겹치는 예약이 없으면 추가"처럼 없는 행을 근거로 판단할 때는 잠글 행이 없으므로 대표 행이나 데이터베이스 제약이 필요하다.

## 이름만 같은 REPEATABLE READ

PostgreSQL의 격리 수준을 이상 현상으로 정리하면 다음과 같다. lost update는 읽은 값으로 애플리케이션이 계산해 덮어쓰는 경우다.

| 현상 | READ COMMITTED | REPEATABLE READ | SERIALIZABLE |
|---|---|---|---|
| dirty read | 없음 | 없음 | 없음 |
| non-repeatable read | 가능 | 없음 | 없음 |
| phantom read | 가능 | 없음 | 없음 |
| lost update | 가능 | 오류로 중단 | 오류로 중단 |
| write skew | 가능 | 가능 | 오류로 중단 |

READ UNCOMMITTED를 요청해도 READ COMMITTED처럼 동작한다. 표준이 허용하는 현상은 일어나도 된다는 뜻이지 일어나야 한다는 뜻이 아니다. REPEATABLE READ는 스냅샷 격리이며, 스냅샷은 `BEGIN`이 아니라 트랜잭션 제어문이 아닌 첫 문장에서 정해진다.

MySQL InnoDB의 REPEATABLE READ도 일반 `SELECT`에는 트랜잭션 스냅샷을 쓴다. 차이는 쓰기에서 난다. `UPDATE`, `DELETE`, `SELECT ... FOR UPDATE`는 스냅샷이 아니라 최신 커밋 버전을 대상으로 한다. 남은 GPU 수 10에서 시작해 T1이 읽은 뒤 T2가 3을 빼고 커밋했다고 하자.

| T1의 다음 동작 | PostgreSQL REPEATABLE READ | InnoDB REPEATABLE READ |
|---|---|---|
| 일반 `SELECT` | 10 | 10 |
| `UPDATE ... SET free = 9` | 직렬화 오류, 트랜잭션 중단 | 성공, 최종값 9 |
| `UPDATE ... SET free = free - 1` | 직렬화 오류, 트랜잭션 중단 | 성공, 최종값 6 |

두 번째 행의 InnoDB에서는 T2의 차감이 사라진다. 세 번째 행은 최신 값 7에서 계산하므로 맞는 답이 나온다. 대신 T1이 이어서 읽으면 자기가 쓴 6이 보여, 앞서 읽은 10에서 1을 뺀 값과 맞지 않는다. PostgreSQL은 다른 트랜잭션이 아직 그 행을 쓰는 중이면 기다렸다가, 상대가 커밋하면 오류를 내고 롤백하면 계속 진행한다.

이 수준에서 InnoDB의 잠금 읽기와 갱신이 잠그는 범위는 검색 조건과 사용한 인덱스에 따라 다르다. 범위 검색이나 유일하지 않은 인덱스를 쓰는 검색은 훑은 인덱스 레코드와 그 앞의 간격을 함께 잠가, 다른 트랜잭션이 그 구간에 행을 삽입하지 못하게 한다. 이를 next-key 잠금이라고 한다. 유일 인덱스의 모든 열을 등호로 지정해 행 하나를 찾으면 그 레코드만 잠그므로 옆자리의 삽입은 막지 않는다.

어느 쪽이든 찾은 행은 잠긴다. 따라서 InnoDB에서 읽은 값을 근거로 쓰려면 처음부터 잠금 읽기를 쓰거나, 뺄셈을 `UPDATE` 안에 넣거나, 뒤에 나올 버전 검사를 둔다. 한 데이터베이스에서 맞게 돌던 코드가 같은 이름의 격리 수준에서 다른 결과를 낼 수 있다.

### 결과를 바꾸는 오해

"MVCC에는 잠금이 없다"는 말은 읽기와 쓰기 사이에만 대체로 맞다. PostgreSQL과 InnoDB에서 같은 행을 쓰는 트랜잭션끼리는 행 잠금으로 기다린다. 두 행을 반대 순서로 갱신하면 MVCC에서도 교착상태가 생긴다.

"SERIALIZABLE은 트랜잭션을 한 줄로 세운다"도 구현에 따라 다르다. SQLite는 실제로 한 번에 하나의 쓰기 트랜잭션만 허용해 직렬 가능성을 얻고, WAL 모드에서 읽는 연결은 시작할 때의 스냅샷을 본다. PostgreSQL은 동시에 실행하고 위험하면 중단한다. 이때 직렬 순서는 커밋 순서와 다를 수 있다. T1이 x의 옛 값을 읽은 뒤 T2가 x를 바꾸고 먼저 커밋해도, 효과는 T1이 앞선 실행과 같다.

"중요한 트랜잭션 하나만 SERIALIZABLE로 올리면 된다"는 생각도 틀리기 쉽다. PostgreSQL에서 이 보장은 SERIALIZABLE로 실행된 트랜잭션 사이에 성립한다. 복제본을 내리는 다른 경로가 낮은 수준에서 실행되면 그 읽기와 쓰기는 검사에서 빠진다. 여러 노드에 걸친 읽기 시점은 또 다른 문제이며 [샤딩과 복제, 일관성](/posts/cs-replication-sharding/)에서 다룬다.

## 낙관적 잠금과 재시도

낙관적 잠금은 읽을 때 행을 잠그지 않고, 쓸 때 그사이에 바뀌었는지 확인한다. 행에 버전 번호를 두고 갱신할 때마다 1씩 올린다.

```text
1. SELECT free, version ...               → free=10, version=4
2. 애플리케이션에서 새 값 9를 계산
3. UPDATE ... SET free=9, version=5
   WHERE id=1 AND version=4
4. 갱신된 행이 1개면 성공, 0개면 1부터 다시
```

3번의 비교와 쓰기는 한 문장이고, 같은 행의 갱신은 행 잠금으로 차례를 지킨다. 두 요청이 모두 버전 4를 들고 와도 먼저 성공한 쪽이 5로 바꾸므로 나중 요청의 조건은 거짓이 된다. PostgreSQL의 READ COMMITTED에서는 기다린 뒤 최신 버전으로 조건을 다시 평가해 0개를 돌려준다. REPEATABLE READ에서는 같은 상황이 직렬화 오류로 나타나므로 재시도 코드가 두 경우를 모두 처리해야 한다.

읽기와 쓰기가 서로 다른 데이터베이스 트랜잭션이어도 이 검사는 동작한다. 사용자가 화면을 보는 동안 트랜잭션을 열어 두지 않아도 된다. 대신 보호 범위는 버전을 비교한 행이다. 앞의 복제본 예처럼 a를 쓰면서 b를 읽기만 했다면 a의 버전 검사로는 write skew를 막지 못한다.

Java 예제의 `update`는 조건이 붙은 `UPDATE`처럼 갱신한 행 수를 돌려준다. 먼저 순서를 고정해 덮어쓰기와 버전 검사를 비교한다. 그다음 스레드 4개가 장벽에서 만나 모두 같은 버전을 읽은 상태로 첫 갱신을 시도한다.

```java
import java.util.Collections;
import java.util.concurrent.Callable;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.Executors;

class Main {
    static final int WORKERS = 4, LOOPS = 2_000;

    record Row(long version, int free) {}

    static final class Table {
        private Row row;
        Table(int free) { row = new Row(0, free); }
        synchronized Row read() { return row; }

        synchronized void overwrite(int free) {
            row = new Row(row.version() + 1, free);
        }

        synchronized int update(long expected, int free) {
            if (row.version() != expected) return 0;
            row = new Row(expected + 1, free);
            return 1;
        }
    }

    static void take(Table table, int amount) {
        while (true) {
            Row seen = table.read();              // 재시도마다 값도 다시 읽는다
            if (table.update(seen.version(), seen.free() - amount) == 1) return;
        }
    }

    public static void main(String[] args) throws Exception {
        Table blind = new Table(10);
        Row a = blind.read(), b = blind.read();
        blind.overwrite(a.free() - 1);
        blind.overwrite(b.free() - 3);
        System.out.println("버전 검사 없음: 남은 GPU " + blind.read().free());

        Table checked = new Table(10);
        Row c = checked.read(), d = checked.read();
        int first = checked.update(c.version(), c.free() - 1);
        int second = checked.update(d.version(), d.free() - 3);
        System.out.println("버전 검사: 갱신된 행 " + first + ", " + second);
        if (second == 0) take(checked, 3);
        System.out.println("재시도 뒤: 남은 GPU " + checked.read().free());

        Table shared = new Table(WORKERS * LOOPS);
        CyclicBarrier sameVersion = new CyclicBarrier(WORKERS);
        Callable<Integer> worker = () -> {
            Row seen = shared.read();
            sameVersion.await();                  // 모두 읽은 뒤에 갱신을 시작한다
            int won = shared.update(seen.version(), seen.free() - 1);
            for (int i = won; i < LOOPS; i++) take(shared, 1);
            return won;
        };
        int firstWins = 0;
        try (var pool = Executors.newFixedThreadPool(WORKERS)) {
            for (var result : pool.invokeAll(Collections.nCopies(WORKERS, worker)))
                firstWins += result.get();
        }
        System.out.println("같은 버전으로 시도한 " + WORKERS + "개 중 성공 " + firstWins);
        System.out.println("동시 차감 뒤: 남은 GPU " + shared.read().free()
                + ", 버전 " + shared.read().version());
    }
}
```

```text
버전 검사 없음: 남은 GPU 7
버전 검사: 갱신된 행 1, 0
재시도 뒤: 남은 GPU 6
같은 버전으로 시도한 4개 중 성공 1
동시 차감 뒤: 남은 GPU 0, 버전 8000
```

같은 버전을 들고 온 갱신은 하나만 성공한다. 실패한 쪽이 값을 다시 읽고 계산하므로 성공한 차감 횟수와 버전 증가량이 같고, 사라지는 차감이 없다. 버전만 새로 읽고 처음 계산한 값을 그대로 쓰면 검사는 통과하지만 lost update가 되살아난다.

재시도 비용은 경합에 따라 커진다. 요청 $n$개가 매번 함께 읽고 함께 쓰려 한다고 가정하자. 한 라운드에 하나만 성공하므로 시도 횟수는 다음과 같다.

$$
n+(n-1)+\cdots+1=\frac{n(n+1)}{2}
$$

8개면 36번이다. 처음부터 잠그면 기다리기는 해도 계산은 8번이면 된다. 다른 가정으로, 매 시도가 독립적으로 확률 $c$로 충돌한다면 성공까지 시도 횟수의 기대값은 $1/(1-c)$다. $c$가 0.5면 2번, 0.9면 10번이다. 기대값이 작아도 상한은 아니다. $c=0.5$에서 다섯 번 연속 실패할 확률은 $1/32$이므로, 재시도 횟수를 제한하고 그 뒤의 처리를 정해야 한다.

충돌한 요청이 곧바로 다시 몰리지 않도록 대기 시간을 늘려 가며 무작위로 흩는다. SSI의 직렬화 오류와 교착상태로 중단된 경우도 마지막 문장이 아니라 읽기와 판단을 포함한 트랜잭션 전체를 다시 실행한다. 트랜잭션 안에서 외부 모델 API를 호출하거나 메시지를 보냈다면 롤백으로 취소되지 않고 재시도 때 반복된다. 이런 동작은 커밋 뒤로 옮기거나 여러 번 실행해도 결과가 같게 만든다.

## 리뷰와 학습 기록에서 쓰인 곳

- [TigerVector](/posts/tigervector/)는 질의 TID에 맞춰 인덱스 스냅샷과 아직 합쳐지지 않은 벡터 델타를 함께 검색하고, 실행 중인 트랜잭션에서 새 스냅샷이 보일 때까지 옛 자료를 남긴다.
- [스마트 데이터 이해 및 활용 3일차](/posts/skala-smart-data-day3/)는 PostgreSQL의 격리 수준을 SQL 세션으로 비교하고 행 잠금, 교착상태, `VACUUM`의 사용을 다룬다.
- [Java, SpringBoot, Rest API 구현 5일차](/posts/skala-java-springboot-day5/)는 JPA의 `@Version`과 `PESSIMISTIC_WRITE`로 갱신 손실을 제어하고 `@Transactional`의 경계를 정한다.

## 참고문헌

- Hal Berenson, Phil Bernstein, Jim Gray 외, *A Critique of ANSI SQL Isolation Levels*, arXiv 2007. <https://arxiv.org/abs/cs/0701157>
- PostgreSQL, *Concurrency Control*, 공식 문서. <https://www.postgresql.org/docs/current/mvcc.html>
- Michael J. Cahill, Uwe Röhm, Alan D. Fekete, *Serializable isolation for snapshot databases*, SIGMOD 2008. <https://doi.org/10.1145/1376616.1376690>
- SQLite, *Isolation In SQLite*, 공식 문서. <https://www.sqlite.org/isolation.html>
