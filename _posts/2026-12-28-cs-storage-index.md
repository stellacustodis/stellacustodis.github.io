---
title: "B+Tree와 LSM 트리"
date: 2026-12-28 05:18:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, database, b-tree, lsm-tree, storage-engine, index]
description: "B+Tree의 높이와 분할, 인덱스 종류별 접근 비용, WAL, LSM 트리의 병합과 세 가지 증폭을 페이지와 런의 수를 세어 가며 설명한다."
permalink: /posts/cs-storage-index/
math: true
---

벡터 100만 개를 파일로 내보내는 데는 1초가 걸리지 않는데, 같은 벡터로 HNSW 인덱스를 만드는 데는 30초가 넘게 걸린다. [TigerVector](/posts/tigervector/)가 보고한 시험 결과다. 그래서 이 시스템은 커밋된 변경분을 델타로 먼저 쌓고, 델타를 파일로 옮기는 작업과 파일을 인덱스에 합치는 작업을 나눈다. 검색은 인덱스와 아직 합쳐지지 않은 델타를 함께 본다.

변경을 곧바로 제자리에 반영할지, 쌓아 두었다가 합칠지는 저장 엔진의 오래된 갈림길이다. B+Tree는 정렬된 페이지를 제자리에서 고치고, LSM 트리(log-structured merge-tree)는 정렬된 묶음을 새로 쓴 뒤 나중에 병합한다. 두 구조의 비용은 읽고 쓰는 페이지 수를 세면 비교할 수 있다.

## 페이지 한 장이 후보를 수백 분의 일로 줄인다

저장 장치와 메모리 사이에서 데이터는 페이지 단위로 움직인다. 16 B짜리 항목 하나가 필요해도 데이터베이스는 그 항목이 든 페이지 전체를 읽는다. [메모리 계층과 지역성](/posts/cs-memory-hierarchy/)에서 본 캐시 라인과 같은 원리이고, 단위가 수 KiB로 커졌을 뿐이다. 따라서 탐색 비용은 비교 횟수보다 서로 다른 페이지를 몇 장 거치는지가 좌우한다.

노드 하나가 가리키는 자식의 수를 **팬아웃**(fan-out)이라고 한다. 노드를 페이지 크기에 맞추면 팬아웃은 페이지에 들어가는 항목 수로 정해진다. 다음을 가정한다.

- 페이지는 8 KiB이고 헤더 공간은 무시한다.
- 항목은 키 8 B와 포인터 8 B, 합해서 16 B다. 잎의 항목 크기도 같다.
- 키는 $N=10^9$개다.

꽉 찬 페이지에는 $8192/16=512$개가 들어간다. 잎 한 장의 항목 수를 $L$, 팬아웃을 $F$라고 하면 잎은 $\lceil N/L\rceil$장이다. 한 단계 올라갈 때마다 페이지 수가 $F$로 나뉘고, 한 장이 남으면 그것이 뿌리다. 잎과 뿌리를 모두 센 단계 수는 다음과 같다.

$$
h = 1 + \left\lceil \log_F \left\lceil N/L \right\rceil \right\rceil
$$

분할 직후처럼 노드가 반만 찬 경우와 키가 긴 경우를 함께 계산한다.

| 조건 | 잎 | 그 위 단계의 페이지 수 | 단계 수 |
|---|---:|---|---:|
| 항목 16 B, 꽉 참 (512개) | 1,953,125 | 3,815 → 8 → 1 | 4 |
| 항목 16 B, 절반 참 (256개) | 3,906,250 | 15,259 → 60 → 1 | 4 |
| 항목 128 B, 꽉 참 (64개) | 15,625,000 | 244,141 → 3,815 → 60 → 1 | 5 |

같은 키를 [균형 이진 트리](/posts/cs-tree-trie/)에 넣으면 적어도 30단계가 필요하다. $2^{29}-1 < 10^9 \le 2^{30}-1$이기 때문이다. 노드마다 다른 페이지에 있다면 30장을 읽는다. B+Tree에서도 페이지 안에서 이진 탐색을 하므로 비교 횟수의 합은 여전히 $\log_2 N$ 근처다. 줄어든 것은 비교가 아니라 페이지 이동이다.

위쪽 단계는 작아서 메모리에 두기 쉽다. 절반만 찬 경우에도 잎이 아닌 페이지는 15,320장, 약 119.7 MiB이고 전체 페이지의 약 0.4%다. 이 부분이 모두 [페이지 캐시](/posts/cs-io-async/)나 데이터베이스 버퍼에 있으면 점 조회는 저장 장치에서 잎 한 장만 읽는다. 임의 읽기 한 번을 100 µs로 가정하면 이진 트리의 30회는 3 ms, B+Tree의 4회는 400 µs, 위쪽이 캐시된 B+Tree는 100 µs다.

## 잎이 갈라지고 뿌리가 위로 자란다

**B+Tree**는 모든 데이터 항목을 잎에 두고, 내부 노드에는 길을 고르는 구분키와 자식 포인터만 두는 다분기 균형 트리다. 원래의 B-Tree는 내부 노드에도 데이터 항목을 둔다. 내부에서 데이터를 빼면 항목이 작아져 팬아웃이 커지고, 모든 항목이 잎에 키 순서로 놓여 범위 검색이 단순해진다.

이 글에서는 구분키 $s$의 왼쪽에 $s$보다 작은 키를, 오른쪽에 $s$ 이상인 키를 둔다. 탐색은 노드마다 찾는 키 이하인 구분키의 수를 세고, 그 번호의 자식으로 내려간다.

삽입은 탐색으로 찾은 잎에 키를 넣는다. 잎이 넘치면 다음과 같이 나눈다.

1. 잎을 절반으로 나누고 오른쪽 절반을 새 페이지로 옮긴다.
2. 오른쪽 잎의 첫 키를 부모에 **복사**한다. 잎에는 모든 키가 남아야 하기 때문이다.
3. 부모도 넘치면 부모를 나누고 가운데 키를 위로 **이동**한다. 내부의 키는 안내용이라 두 곳에 둘 필요가 없다.
4. 뿌리가 나뉘면 그 위에 새 뿌리를 만든다.

높이는 뿌리가 나뉠 때만 늘어난다. 모든 잎의 깊이가 함께 1 늘어나므로 회전 없이도 잎의 깊이가 같게 유지된다.

노드에 키가 최대 3개 들어가는 트리에 10부터 100까지 10 간격으로 넣어 보자. 대괄호 하나가 페이지 한 장이다.

```text
30까지   [10 20 30]

40 삽입  [30]
         [10 20] [30 40]                               잎 분할, 30 복사

60까지   [30 50]
         [10 20] [30 40] [50 60]                       잎 분할, 50 복사

80까지   [30 50 70]
         [10 20] [30 40] [50 60] [70 80]               잎 분할, 70 복사

90 삽입  [30 50 70]
         [10 20] [30 40] [50 60] [70 80 90]

100 삽입 [70]
         [30 50] [90]                                  내부 분할, 70 이동
         [10 20] [30 40] [50 60] [70 80] [90 100]      잎 분할, 90 복사
```

잎이 4번, 내부 노드가 1번 나뉘어 3단계가 됐다. 마지막 분할에서 70은 가운데 단계에서 사라지고 뿌리에만 있지만, 잎에는 그대로 남아 있다.

범위 검색은 시작 키의 잎까지 한 번 내려간 뒤 옆 잎으로 이동한다. 잎마다 항목이 $b$개라면 연속한 $k$개는 많아야 다음 수의 잎에 걸친다.

$$
1 + \left\lceil \frac{k-1}{b} \right\rceil
$$

첫 항목이 잎의 마지막 칸에 놓이는 경우가 최악이다. 결과마다 뿌리에서 다시 내려가지 않으므로 $k$가 커져도 추가 비용은 잎을 읽는 비용뿐이다.

아래 C 프로그램은 배열 한 칸을 페이지 한 장으로 보고 삽입과 분할을 구현한다. 첫 번째 실행은 위의 추적과 입력이 같다. 나머지는 팬아웃과 삽입 순서를 바꾼다.

```c
#include <stdio.h>
#include <stdlib.h>

enum { MAX = 63, POOL = 20000 };
typedef struct Node {
    int n, leaf, key[MAX + 1];
    struct Node *child[MAX + 2], *next;
} Node;
static Node pool[POOL];                /* 배열 한 칸이 페이지 한 장 */
static int used, leaves, splits, cap;  /* cap: 노드당 최대 키 수 */

static Node *new_node(int leaf) {
    if (used == POOL) exit(EXIT_FAILURE);
    pool[used] = (Node){.leaf = leaf};
    leaves += leaf;
    return &pool[used++];
}
static int slot(const Node *p, int key) {  /* key 이하인 키의 수 */
    int i = 0;
    while (i < p->n && p->key[i] <= key) i++;
    return i;
}
static Node *insert(Node *p, int key, int *up) {
    int i = slot(p, key), k = key;
    Node *fresh = NULL;
    if (!p->leaf && !(fresh = insert(p->child[i], key, &k))) return NULL;
    for (int j = p->n; j > i; j--) {
        p->key[j] = p->key[j - 1];
        p->child[j + 1] = p->child[j];
    }
    p->key[i] = k;
    p->child[i + 1] = fresh;
    if (++p->n <= cap) return NULL;
    int mid = p->n / 2, from = p->leaf ? mid : mid + 1;
    Node *r = new_node(p->leaf);
    *up = p->key[mid];                 /* 잎은 복사, 내부는 이동 */
    for (int j = from; j < p->n; j++) r->key[r->n++] = p->key[j];
    for (int j = from; j <= p->n; j++) r->child[j - from] = p->child[j];
    if (p->leaf) { r->next = p->next; p->next = r; }
    p->n = mid;
    splits++;
    return r;
}
static void run(const char *name, int fanout, int count, int step) {
    int height = 1, up = 0, seen = 0, lo = count / 2 * 10;
    used = leaves = splits = 0;
    cap = fanout - 1;
    Node *root = new_node(1);
    for (int i = 0; i < count; i++) {
        Node *right = insert(root, (i * step % count + 1) * 10, &up);
        if (!right) continue;
        Node *top = new_node(0);       /* 뿌리가 나뉠 때만 높아진다 */
        *top = (Node){.n = 1, .key = {up}, .child = {root, right}};
        root = top;
        height++;
    }
    const Node *p = root;              /* lo부터 최대 100개의 키를 훑는다 */
    while (!p->leaf) p = p->child[slot(p, lo)];
    for (; p && p->key[0] < lo + 1000; p = p->next) seen++;
    printf("%s: 높이 %d, 분할 %d회, 잎 %d장, ", name, height, splits, leaves);
    printf("잎 채움 %d%%, 범위 검색 잎 %d장\n", 100 * count / (leaves * cap), seen);
}
int main(void) {
    run("키 10개, 팬아웃 4", 4, 10, 1);
    run("키 20000개, 팬아웃 4, 오름차순", 4, 20000, 1);
    run("키 20000개, 팬아웃 64, 오름차순", 64, 20000, 1);
    run("키 20000개, 팬아웃 64, 흩어진 순서", 64, 20000, 7919);
    return 0;
}
```

```text
키 10개, 팬아웃 4: 높이 3, 분할 5회, 잎 5장, 잎 채움 66%, 범위 검색 잎 3장
키 20000개, 팬아웃 4, 오름차순: 높이 10, 분할 14990회, 잎 10000장, 잎 채움 66%, 범위 검색 잎 51장
키 20000개, 팬아웃 64, 오름차순: 높이 3, 분할 641회, 잎 625장, 잎 채움 50%, 범위 검색 잎 4장
키 20000개, 팬아웃 64, 흩어진 순서: 높이 3, 분할 521회, 잎 512장, 잎 채움 62%, 범위 검색 잎 3장
```

팬아웃을 키우면 같은 키 수에서 높이와 범위 검색이 읽는 잎이 함께 줄어든다. 오름차순 삽입에서는 분할된 왼쪽 잎에 다시 키가 들어오지 않아 잎이 거의 절반만 찬 채 남는다. 절반 분할이 오름차순 삽입에 불리한 이유다.

## 잎에 무엇을 두는지가 인덱스의 종류를 가른다

트리 모양이 같아도 잎에 담는 내용에 따라 조회 경로가 달라진다. **클러스터형 인덱스**(clustered index)는 잎에 행 전체를 담는다. **보조 인덱스**(secondary index)는 키와 함께 행을 찾아갈 정보만 담는다. 질의에 필요한 컬럼의 값을 모두 제공하는 인덱스를 그 질의에 대한 **커버링 인덱스**(covering index)라고 한다.

| 구조 | 잎에 있는 것 | 행 하나를 얻는 경로 |
|---|---|---|
| 클러스터형 | 키와 행 전체 | 트리 한 번 |
| 보조, 행 위치 저장 | 키와 행의 물리 위치 | 트리 한 번, 테이블 페이지 한 장 |
| 보조, 기본 키 저장 | 키와 기본 키 | 보조 트리 한 번, 클러스터형 트리 한 번 |
| 커버링 | 질의가 쓰는 모든 컬럼 | 테이블 확인을 생략할 수 있으면 트리 한 번 |

PostgreSQL은 행을 힙에 두고 인덱스가 행의 위치를 가리키는 두 번째 방식이다. MySQL InnoDB는 기본 키로 클러스터형 인덱스를 만들고 보조 인덱스가 기본 키를 담는 세 번째 방식이다. SQLite의 일반 테이블도 rowid를 키로 하는 트리의 잎에 행을 두며, 보조 인덱스는 rowid를 담아 테이블 트리를 한 번 더 탐색한다. 기본 키를 담는 방식은 행이 다른 페이지로 옮겨져도 보조 인덱스를 고칠 필요가 없지만, 기본 키가 길면 모든 보조 인덱스가 커진다.

커버링 인덱스가 테이블 방문을 실제로 없애는지는 엔진의 조건에 달려 있다. PostgreSQL의 인덱스 항목에는 그 행이 현재 스냅샷에 보이는지 판단할 정보가 없다. 그래서 Index Only Scan은 해당 힙 페이지의 모든 행이 모든 트랜잭션에 보인다고 가시성 맵(visibility map)에 표시된 경우에만 힙 방문을 생략한다. 표시가 없으면 필요한 컬럼이 인덱스에 다 있어도 힙 페이지를 읽어 확인한다.

### 복합 인덱스는 사전순으로 정렬된 튜플이다

`(tenant, kind, ts)` 인덱스는 `tenant`로 먼저 정렬하고, 같으면 `kind`, 그것도 같으면 `ts`로 정렬한다. `tenant` 3종, `kind` 2종, `ts` 2종을 조합한 12개 항목은 다음 위치에 놓인다.

```text
위치  0         1         2         3
      (1,1,10)  (1,1,20)  (1,2,10)  (1,2,20)
위치  4         5         6         7
      (2,1,10)  (2,1,20)  (2,2,10)  (2,2,20)
위치  8         9         10        11
      (3,1,10)  (3,1,20)  (3,2,10)  (3,2,20)
```

인덱스가 탐색 범위를 좁히는 힘은 조건에 맞는 항목이 한 구간에 모여 있다는 데서 나온다.

| 조건 | 맞는 위치 | 훑는 위치 |
|---|---|---|
| `tenant = 2` | 4~7 | 4~7 |
| `tenant = 2 AND kind = 2` | 6, 7 | 6, 7 |
| `tenant = 2 AND kind = 2 AND ts >= 20` | 7 | 7 |
| `tenant >= 2 AND kind = 2` | 6, 7, 10, 11 | 4~11 |
| `kind = 2` | 2, 3, 6, 7, 10, 11 | 0~11 |

앞 컬럼부터 등호 조건이 이어지고 그다음 컬럼에 범위 조건이 하나 오는 데까지가 연속 구간을 정한다. 이것이 왼쪽 접두사 규칙이다. 네 번째 조건에서는 `tenant`가 범위라서 `kind`가 구간을 더 좁히지 못하고, 읽은 항목을 거르는 데만 쓰인다. SQL의 `WHERE`에 조건을 적는 순서는 상관없다. 인덱스를 정의한 컬럼 순서가 중요하다.

다음 Python 프로그램은 SQLite의 실행 계획을 출력한다. `SEARCH`는 구간을 찾아 들어간다는 뜻이고 `SCAN`은 전체를 훑는다는 뜻이다. 진행 콜백 횟수는 SQLite 가상 머신이 실행한 명령의 양을 대략 100개 단위로 센 값이다.

```python
import sqlite3

con = sqlite3.connect(":memory:")
con.execute("""CREATE TABLE events(
    id INTEGER PRIMARY KEY, tenant INTEGER, kind INTEGER,
    ts INTEGER, body TEXT)""")
rows = [(i % 20, i // 20 % 10, i, "x" * 200) for i in range(20_000)]
con.executemany(
    "INSERT INTO events(tenant, kind, ts, body) VALUES (?, ?, ?, ?)", rows)
con.execute("CREATE INDEX idx ON events(tenant, kind, ts)")
con.commit()


def inspect(label, sql):
    plan = con.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
    ticks = 0

    def tick():
        nonlocal ticks
        ticks += 1
        return 0

    con.set_progress_handler(tick, 100)
    found = len(con.execute(sql).fetchall())
    con.set_progress_handler(None, 0)
    print(f"{label}: 결과 {found}행, 콜백 {ticks}회, {plan[0][3]}")


inspect("1 첫 컬럼", "SELECT body FROM events WHERE tenant = 3")
inspect("2 세 컬럼", "SELECT body FROM events "
        "WHERE ts >= 10000 AND kind = 2 AND tenant = 3")
inspect("3 첫 컬럼이 범위", "SELECT ts FROM events "
        "WHERE tenant >= 15 AND kind = 2")
inspect("4 첫 컬럼 없음", "SELECT body FROM events WHERE kind = 2")
inspect("5 커버링 탐색", "SELECT ts FROM events "
        "WHERE tenant = 3 AND kind = 2")
inspect("6 커버링 전체 훑기", "SELECT ts FROM events WHERE kind = 2")
con.close()
```

```text
1 첫 컬럼: 결과 1000행, 콜백 50회, SEARCH events USING INDEX idx (tenant=?)
2 세 컬럼: 결과 50행, 콜백 2회, SEARCH events USING INDEX idx (tenant=? AND kind=? AND ts>?)
3 첫 컬럼이 범위: 결과 500행, 콜백 160회, SEARCH events USING COVERING INDEX idx (tenant>?)
4 첫 컬럼 없음: 결과 2000행, 콜백 640회, SCAN events
5 커버링 탐색: 결과 100행, 콜백 4회, SEARCH events USING COVERING INDEX idx (tenant=? AND kind=?)
6 커버링 전체 훑기: 결과 2000행, 콜백 640회, SCAN events USING COVERING INDEX idx
```

괄호 안에 적힌 조건이 구간을 정하는 데 쓰인 조건이다. 2번은 조건을 거꾸로 적었지만 세 컬럼을 모두 쓴다. 3번은 `tenant`까지만 쓴다. 6번은 커버링 인덱스를 쓰면서도 `SCAN`이다. 테이블보다 폭이 좁은 인덱스를 처음부터 끝까지 읽는다는 뜻이므로, 계획에 인덱스 이름이 나온다고 해서 범위를 좁혔다고 볼 수 없다. 콜백은 명령 수를 셀 뿐 페이지 읽기를 세지 않으므로, 커버링으로 아낀 테이블 접근은 이 숫자에 직접 드러나지 않는다.

왼쪽 접두사가 없다고 인덱스를 전혀 못 쓰는 것도 아니다. 앞 컬럼의 값 종류가 적으면 값마다 따로 구간을 찾아 들어가는 건너뛰기 탐색(skip scan)을 고르는 옵티마이저도 있다. SQLite는 `ANALYZE`로 모은 통계가 있을 때만 이를 고려하며, 위 예제는 통계를 만들지 않았다.

인덱스를 만드는 SQL과 실행 계획의 각 노드는 [인덱스와 실행 계획 실습](/posts/skala-smart-data-day3/)에서 다뤘다.

## 1%만 골라도 전체를 읽는 편이 쌀 수 있다

조건을 만족하는 행의 비율을 선택도(selectivity)라고 한다. 값이 작을수록 많이 걸러 낸다. 흔히 "선택도가 높다"고 하면 많이 걸러 낸다는 뜻이어서 숫자의 방향과 반대이므로, 여기서는 비율로만 말한다.

행 $10^7$개가 페이지마다 100개씩, 100,000장에 들어 있다고 하자. 선택도 1%인 조건은 행 100,000개를 고른다. 이 행들이 테이블 곳곳에 고르게 흩어져 있으면 보조 인덱스는 행마다 임의의 페이지를 찾아간다.

| 방법 | 테이블 페이지 접근 | 순서 |
|---|---:|---|
| 전체 스캔 | 100,000 | 순차 |
| 보조 인덱스, 행마다 방문 | 100,000 | 임의 |
| 보조 인덱스, 위치를 모아 페이지당 한 번 방문 | 약 63,212 | 페이지 번호순 |
| 클러스터형 인덱스의 연속 범위 | 약 1,000 | 순차 |
| 커버링 인덱스, 테이블 확인을 모두 생략할 때 | 0 (인덱스 잎 약 200) | 순차 |

셋째 줄은 겹치는 페이지를 뺀 기대값이다. 특정 페이지 한 장이 $k$번의 독립적인 배치에서 한 번도 뽑히지 않을 확률은 $(1-1/B)^k$이다. 따라서 $B$장 중 한 번 이상 뽑힌 페이지의 기대 개수는 다음과 같다.

$$
B\left(1-\left(1-\frac{1}{B}\right)^{k}\right)
$$

$B=k=100{,}000$을 넣으면 약 63,212다. PostgreSQL의 비트맵 스캔이 이런 접근 방식을 쓴다. 마지막 줄의 200은 16 B 항목을 가정한 값이며, 컬럼을 더 담으면 그만큼 늘어난다.

이제 전체 스캔과 행마다 방문하는 보조 인덱스를 테이블 페이지 접근 비용만으로 비교한다. 인덱스를 내려가고 인덱스 잎을 읽는 비용은 뺀 단순 모델이다. 임의 접근 한 번이 순차 접근 한 장의 $r$배 비용이라고 가정하자. 페이지당 행 수를 $R$, 선택도를 $s$라 하면 행마다 방문하는 비용은 $sNr$, 전체 스캔은 $N/R$이다. 두 비용이 같은 지점은 다음과 같다.

$$
s^{*} = \frac{1}{rR}
$$

$r=4$, $R=100$이면 0.25%, 행 25,000개다. 인덱스 페이지를 읽는 비용까지 더하면 경계는 이보다 낮아진다. 선택도 1%에서는 보조 인덱스의 테이블 접근 비용만 400,000이고 전체 스캔은 100,000이므로 전체 스캔이 싸다. 테이블이 이미 메모리에 있어 $r$이 1에 가까우면 경계는 1% 쪽으로 옮겨 간다. 행의 물리 순서가 키 순서와 비슷해도 연속한 행이 같은 페이지에 모여 인덱스가 유리해진다. 선택도만으로 인덱스 사용 여부를 정할 수 없는 이유다.

## 페이지를 고치기 전에 로그부터 남긴다

B+Tree의 갱신은 메모리에 올린 페이지를 고치고 나중에 저장 장치에 쓴다. 잎 분할 한 번은 왼쪽 잎, 새 오른쪽 잎, 부모까지 적어도 세 페이지를 바꾼다. 세 쓰기 사이에 전원이 꺼지면 왼쪽 잎에서는 키가 빠졌는데 부모는 새 잎을 모르는 상태가 남을 수 있다.

**기록 선행 로그**(write-ahead log, WAL)는 이 문제를 두 가지 순서 규칙으로 푼다.

1. 바뀐 페이지를 저장 장치에 쓰기 전에, 그 변경을 설명하는 로그를 먼저 내구성 있게 저장한다.
2. 커밋 성공을 알리기 전에, 커밋 기록까지의 로그를 내구성 있게 저장한다.

```text
메모리   잎 A 수정 → 잎 B 생성 → 부모 수정 → 커밋 기록
로그     [A 변경][B 생성][부모 변경][커밋] → 저장 완료 → 커밋 성공 응답
데이터   ............................................ 나중에 A, B, 부모 기록
```

응답 직후 장애가 나면 로그를 다시 적용해 세 페이지를 복구한다. 커밋 시점에 여러 곳의 페이지를 쓰는 대신 로그 끝에 이어 쓰면 되고, 여러 트랜잭션의 로그를 한 번에 저장할 수도 있다. 체크포인트는 특정 시점까지의 변경을 데이터 페이지에 반영해 복구 때 읽을 로그를 줄인다.

로그에 남기는 단위는 구현마다 다르다. SQLite의 WAL 모드는 바뀐 페이지 전체를 프레임으로 남긴다. PostgreSQL은 변경 기록을 남기되, 기본 설정에서는 체크포인트 뒤 처음 바뀌는 페이지의 전체 이미지도 남겨 페이지가 일부만 쓰이는 사고에 대비한다. 저장 완료를 기다리지 않도록 설정하면 순서 규칙은 지켜도 최근 커밋이 사라질 수 있다. `write`와 `fsync`의 차이는 [페이지 캐시와 비동기 I/O](/posts/cs-io-async/)에서, 동시에 실행되는 트랜잭션이 어떤 버전을 보는지는 [트랜잭션 격리 수준과 MVCC](/posts/cs-transaction-mvcc/)에서 다룬다.

WAL은 B+Tree만의 장치가 아니다. 다음에 볼 LSM 트리도 메모리에만 있는 최근 변경을 잃지 않으려면 로그가 필요하다.

## 정렬된 런을 쌓고 나중에 합친다

LSM 트리는 기존 페이지를 찾아 고치지 않는다. 최근 변경을 메모리에 모았다가 정렬된 파일로 한꺼번에 쓴다. 1996년 논문은 메모리의 작은 트리와 디스크의 큰 트리를 두고 앞의 것을 뒤의 것에 계속 병합하는 구조를 제안했다. 오늘날 구현에서는 보통 다음 이름을 쓴다.

- **memtable**: 최근 변경을 키 순서로 유지하는 메모리 자료구조다. 장애 뒤에도 최근 변경을 복구해야 하는 설정에서는 같은 변경을 WAL에도 남긴다.
- **SSTable**(sorted string table): memtable을 키 순서로 내려 쓴 불변 파일이다. 정렬된 묶음을 런(run)이라고도 한다.
- **compaction**: 여러 런을 병합해 옛 버전을 버리고 새 런을 만드는 작업이다.

조회는 memtable부터 시작해 최신 런에서 오래된 런 순으로 찾는다. 처음 발견한 버전이 가장 최신이므로 거기서 멈춘다. 불변 파일에서는 항목을 지울 수 없어서 삭제도 쓰기로 처리한다. 삭제했다는 사실을 나타내는 항목이 **삭제 표식**(tombstone)이다.

memtable에 항목 3개가 차면 내려 쓴다고 하고 아홉 번의 변경을 따라가 보자.

| 변경 | 만들어진 런 |
|---|---|
| `a=1`, `b=2`, `c=3` | R1: `a=1 b=2 c=3` |
| `a=4`, `b` 삭제, `d=5` | R2: `a=4 b=삭제 d=5` |
| `c=6`, `e=7`, `f=8` | R3: `c=6 e=7 f=8` |

`b`를 조회하면 R3에는 없고 R2에서 삭제 표식을 만난다. 답은 "없음"이고 R1의 `b=2`는 보지 않는다. 이제 병합한다.

```text
R3 + R2         → a=4 b=삭제 c=6 d=5 e=7 f=8    항목 6개, 표식 유지
위 결과 + R1    → a=4 c=6 d=5 e=7 f=8           항목 5개, 표식 제거
```

첫 병합에서 표식을 버리면 안 된다. 병합에 참여하지 않은 R1에 `b=2`가 남아 있어, 표식이 사라지면 지운 값이 다시 보인다. 가려야 할 옛 버전이 더 오래된 런에 없다는 것이 확인될 때 표식을 버릴 수 있다. 스냅샷 읽기를 지원하는 엔진은 옛 버전을 아직 볼 수 있는 트랜잭션이 있는지도 확인해야 한다.

다음 Java 프로그램은 `TreeMap`을 memtable로 쓰고 같은 변경을 적용한다. 병합은 런마다 커서를 하나씩 두고 [힙](/posts/cs-heap-topk/)에서 가장 작은 키를 꺼낸다. 키가 같으면 최신 런이 먼저 나오게 하고 나머지는 버린다. WAL은 생략했다.

```java
import java.util.*;

final class Main {
    record Entry(String key, int value, boolean deleted) {
        @Override public String toString() { return key + (deleted ? "=삭제" : "=" + value); }
    }
    record Cursor(List<Entry> run, int pos, int age) {
        Entry entry() { return run.get(pos); }
    }
    static final Comparator<Entry> BY_KEY = Comparator.comparing(Entry::key);
    final TreeMap<String, Entry> memtable = new TreeMap<>();
    final List<List<Entry>> runs = new ArrayList<>();      // 0번이 가장 최신

    void write(String key, int value, boolean deleted) {
        memtable.put(key, new Entry(key, value, deleted));
        if (memtable.size() < 3) return;
        runs.add(0, List.copyOf(memtable.values()));       // 키 순서로 내려 쓴다
        memtable.clear();
    }
    String get(String key) {
        Entry hit = memtable.get(key);
        Entry target = new Entry(key, 0, false);
        int probes = 1;
        for (int i = 0; hit == null && i < runs.size(); i++, probes++) {
            int at = Collections.binarySearch(runs.get(i), target, BY_KEY);
            if (at >= 0) hit = runs.get(i).get(at);
        }
        String value = hit == null || hit.deleted() ? "없음" : String.valueOf(hit.value());
        return key + "=" + value + " (" + probes + "곳 확인)";
    }
    void compact(int count, boolean dropDeleted) {         // 최신 count개를 합친다
        var heap = new PriorityQueue<Cursor>(
                Comparator.comparing(Cursor::entry, BY_KEY).thenComparingInt(Cursor::age));
        for (int age = 0; age < count; age++) heap.add(new Cursor(runs.get(age), 0, age));
        List<Entry> merged = new ArrayList<>();
        String last = null;
        while (!heap.isEmpty()) {
            Cursor c = heap.poll();
            Entry e = c.entry();
            if (c.pos() + 1 < c.run().size()) heap.add(new Cursor(c.run(), c.pos() + 1, c.age()));
            if (e.key().equals(last)) continue;            // 더 최신 버전을 이미 처리했다
            last = e.key();
            if (!(e.deleted() && dropDeleted)) merged.add(e);
        }
        runs.subList(0, count).clear();
        runs.add(0, merged);
    }
    static Main sample() {
        Main lsm = new Main();
        for (String op : "a1 b2 c3 a4 b- d5 c6 e7 f8".split(" ")) {
            boolean deleted = op.charAt(1) == '-';
            lsm.write(op.substring(0, 1), deleted ? 0 : op.charAt(1) - '0', deleted);
        }
        return lsm;
    }
    public static void main(String[] args) {
        Main lsm = sample();
        System.out.println("병합 전 런: " + lsm.runs);
        System.out.println("병합 전 조회: " + lsm.get("b") + ", " + lsm.get("a") + ", " + lsm.get("z"));
        lsm.compact(2, false);
        System.out.println("최신 둘 병합, 표식 유지: " + lsm.get("b"));
        lsm.compact(2, true);
        System.out.println("전체 병합, 표식 제거: " + lsm.get("b"));
        System.out.println("전체 병합 뒤 런: " + lsm.runs);
        Main wrong = sample();
        wrong.compact(2, true);
        System.out.println("최신 둘만 병합하며 표식 제거: " + wrong.get("b"));
    }
}
```

```text
병합 전 런: [[c=6, e=7, f=8], [a=4, b=삭제, d=5], [a=1, b=2, c=3]]
병합 전 조회: b=없음 (3곳 확인), a=4 (3곳 확인), z=없음 (4곳 확인)
최신 둘 병합, 표식 유지: b=없음 (2곳 확인)
전체 병합, 표식 제거: b=없음 (2곳 확인)
전체 병합 뒤 런: [[a=4, c=6, d=5, e=7, f=8]]
최신 둘만 병합하며 표식 제거: b=2 (3곳 확인)
```

존재하지 않는 `z`는 모든 런을 확인해야 없다고 답할 수 있다. 마지막 줄은 표식을 너무 일찍 버렸을 때 지운 값이 되살아나는 경우다.

없는 키를 찾는 비용은 런마다 [블룸 필터](/posts/cs-hash-table/)를 두어 줄인다. 필터가 없다고 답한 런은 읽지 않는다. 거짓 양성률이 1%이고 런이 40개라면, 없는 키 하나를 찾을 때 불필요하게 읽는 런의 기대값은 $40\times0.01=0.4$개다. 일반적인 블룸 필터는 키 하나의 존재만 묻기 때문에 범위 검색에는 도움이 되지 않는다. 범위 검색은 관련된 런마다 커서를 두고 병합하며 읽는다.

## 읽기, 쓰기, 공간 증폭을 센다

저장 구조의 비용은 세 비율로 비교한다.

- **쓰기 증폭**: 저장 장치에 쓴 양을 사용자가 쓴 양으로 나눈 값
- **읽기 증폭**: 조회 하나가 확인하는 페이지나 런의 수
- **공간 증폭**: 차지한 공간을 살아 있는 데이터의 크기로 나눈 값

앞의 LSM 추적에서 사용자는 항목 9개를 썼다. 런을 내릴 때 9개, 병합에서 6개와 5개를 써서 모두 20개이므로 쓰기 증폭은 $20/9\approx2.2$다. 병합 전에는 살아 있는 항목 5개를 위해 9개를 저장했으므로 공간 증폭은 1.8이다. 여기서는 항목 크기가 같다고 보고 WAL을 제외했다.

### 병합 방식이 비용의 자리를 옮긴다

memtable 크기를 $M$이라 하고, $i$번째 단계의 용량을 $M T^i$라 하자. $T$는 단계 사이의 크기 비율이다. $M$이 64 MiB, $T=10$, 단계가 4개라고 가정하면 마지막 단계는 625 GiB를 담는다.

단계마다 정렬된 런을 하나만 두는 방식을 leveled compaction이라 한다. 위 단계에서 크기 $S$인 런이 내려올 때 아래 단계에 이미 $jS$가 있으면 병합 결과 $(j+1)S$를 새로 쓴다. $j$는 0부터 $T-1$까지 차례로 늘고, 가득 차면 다음 단계로 내려가 비워진다. $T$번 동안 들어온 양은 $TS$이므로 단계당 쓰기 증폭은 다음과 같다.

$$
\frac{1}{TS}\sum_{j=0}^{T-1}(j+1)S = \frac{T+1}{2}
$$

$T=10$이면 단계당 5.5이고, 4단계를 모두 거치면 22다.

단계마다 런을 $T$개까지 쌓았다가 한 번에 합쳐 다음 단계로 보내는 방식을 tiered compaction이라 한다. 데이터는 단계마다 한 번만 쓰이므로 4단계에서 쓰기 증폭은 4다. 대신 단계마다 런이 최대 10개여서 점 조회가 확인할 런은 많으면 40개다.

공간도 달라진다. leveled 방식에서 위 세 단계가 모두 마지막 단계에 있는 키의 새 버전이라면 추가 공간은 $(10+100+1000)/10000$, 약 11%다. tiered 방식은 마지막 단계의 런 10개가 모두 같은 키의 버전일 수 있어, 마지막 단계만 세어도 살아 있는 데이터의 10배가 된다.

| 비용 | B+Tree | leveled LSM | tiered LSM |
|---|---|---|---|
| 쓰기 증폭 | 16 B 항목 하나에 페이지 한 장이면 512 | 22 | 4 |
| 점 조회, 필터 없음 | 4페이지 | 최대 4개 런 | 최대 40개 런 |
| 공간 증폭 | 잎이 절반만 차면 약 2 | 약 1.11 | 10 이상도 가능 |

이 표는 앞의 가정에서 나온 모델 값이고 WAL과 메모리의 memtable은 제외했다. B+Tree의 512는 8 KiB 페이지에서 16 B만 바뀐 채 기록되는 경우다. 같은 페이지의 항목 8개가 바뀐 뒤 한 번 쓰면 64로 줄고, 1 KiB짜리 행 하나를 고치면 8이다. 세 비용을 동시에 가장 낮추기는 어렵다. 런을 자주 합치면 읽기와 공간이 좋아지고 쓰기가 늘어나며, 병합을 미루면 반대가 된다.

## 교과서 모델에서 벗어나는 지점

**LSM은 쓰기에, B+Tree는 읽기에 유리하다는 말에는 조건이 붙는다.** 위 모델에서 1 KiB 행을 고치는 B+Tree의 증폭 8은 leveled LSM의 22보다 작다. 키가 오름차순으로 들어오면 B+Tree의 삽입도 오른쪽 끝 잎에 모인다. LSM이 뚜렷이 유리한 경우는 작은 변경이 넓은 키 범위에 흩어지고, 기존 값을 읽지 않고 쓸 수 있을 때다. 중복 검사처럼 쓰기 전에 조회가 필요하면 그 이점이 줄어든다.

병합은 백그라운드에서 돌지만 공짜가 아니다. 들어오는 속도를 병합이 따라가지 못하면 런이 쌓여 조회가 느려지고, 결국 엔진이 새 쓰기를 늦추거나 멈춰야 한다. 평균 처리량만 재면 이런 구간의 지연 시간을 놓친다.

삭제가 곧바로 공간을 돌려주지도 않는다. LSM에서는 표식이 추가되어 병합 전까지 오히려 공간이 늘어난다. SQLite는 비워진 페이지를 파일 안의 빈 페이지 목록에 넣어 다시 쓰므로, 행을 지웠다고 파일이 바로 작아지지 않는다.

구현된 B+Tree도 앞의 설명과 몇 군데 다르다.

| 교과서 모델 | 실제 구현의 예 |
|---|---|
| 모든 인덱스가 B+Tree다 | SQLite는 테이블 트리만 잎에 데이터를 모으고, 인덱스 트리는 내부 페이지에도 인덱스 항목을 둔다 |
| 잎끼리 포인터로 이어진다 | PostgreSQL은 각 단계의 페이지를 양방향으로 잇지만, SQLite 페이지에는 이웃 포인터가 없어 부모를 거쳐 이동한다 |
| 넘치면 절반으로 나눈다 | PostgreSQL은 오른쪽 끝에 새 최댓값이 이어질 때 왼쪽 페이지를 더 채워 남긴다 |
| 절반 아래로 줄면 이웃과 합친다 | PostgreSQL은 완전히 빈 페이지를 삭제 대상으로 삼는다 |
| 키 개수로 용량을 센다 | 가변 길이 키에서는 바이트 크기로 용량과 분할 위치를 정한다 |

LSM 구현도 단계 전체를 매번 다시 쓰지는 않는다. 단계를 키 범위가 겹치지 않는 여러 파일로 나누고, 내려오는 파일과 범위가 겹치는 파일만 병합하는 방식이 널리 쓰인다. memtable을 내려 쓰는 첫 단계에는 범위가 겹치는 런을 여러 개 허용하기도 한다. 실제 증폭은 키 분포, 갱신 비율, 병합 정책에 따라 모델 값과 달라진다.

## 벡터 인덱스에는 이어 읽을 정렬 구간이 없다

B+Tree와 LSM은 모두 키의 전순서에 기댄다. 순서가 있어서 구분키 하나로 한쪽 부분 트리를 버릴 수 있고, 두 런을 앞에서부터 한 번씩 읽어 합칠 수 있다. 벡터 사이의 가까움은 이런 순서로 바뀌지 않는다. 2차원 점 $(0,9)$와 $(1,0)$을 첫 좌표로 정렬하면 원점과 첫 좌표가 같은 점은 $(0,9)$지만, 유클리드 거리로 가까운 점은 $(1,0)$이다. 복합 인덱스에서 첫 컬럼으로만 구간을 좁힌 것과 같다.

크기도 문제다. 32비트 실수로 저장한 1536차원 벡터는 6144 B여서 8 KiB 페이지에 하나밖에 들어가지 않는다. 벡터를 그대로 구분키로 쓰면 수백 갈래의 팬아웃을 얻을 수 없다. HNSW 같은 그래프 인덱스는 이웃 목록을 따라가며 거리를 계산하고, IVF는 가까운 군집의 목록만 연다. 이렇게 일부 후보만 보는 검색은 정확한 결과를 보장하지 않으며, 재현율이라는 비용 축이 하나 더 생긴다. IVF에서 모든 군집의 목록을 열고 원본 벡터로 거리를 계산하면 정확한 결과를 얻지만, 전체 벡터와 비교하게 되어 후보를 줄인 이점이 사라진다. 자세한 원리는 [근사 최근접 탐색](/posts/cs-ann-search/)에서 다룬다.

도입에서 본 TigerVector의 갱신 경로를 LSM과 나란히 놓으면 닮은 점과 다른 점이 보인다.

| 단계 | LSM 트리 | TigerVector |
|---|---|---|
| 최근 변경 | 키로 정렬된 memtable | 메모리의 벡터 델타 |
| 파일로 이동 | 정렬된 런으로 기록 | 델타 병합으로 델타 파일 기록 |
| 본체에 반영 | 정렬된 런끼리 병합 | 델타를 새 HNSW 스냅샷에 반영 |
| 조회 | 최신부터 찾고 발견하면 멈춤 | 인덱스 검색과 델타 전수 검색의 결과를 병합 |

벡터 델타에는 거리순으로 이어진 구간이 없어 질의마다 모두 비교한다. 인덱스에 반영하지 않은 델타가 쌓일수록 검색 비용이 늘어나는 점은 런이 쌓인 LSM과 같다. 첫 발견에서 멈출 수 없다는 점은 다르다. 모든 쪽의 상위 후보를 모으고, 갱신 전의 옛 벡터가 후보에 섞이지 않도록 버전도 가려야 한다.

### 인덱스와 병합이 쓰이는 글

- [TigerVector](/posts/tigervector/)는 벡터 변경분을 델타로 쌓아 인덱스 반영을 커밋과 분리하고, 그래프 속성과 벡터 속성을 함께 바꾸는 원자적 커밋에 WAL을 쓴다.
- [스마트 데이터 3일차](/posts/skala-smart-data-day3/)는 PostgreSQL에서 복합·부분·커버링 인덱스를 만들고 실행 계획의 스캔 노드를 읽는 방법을 다룬다.
- [벡터 데이터베이스 서베이](/posts/comprehensive-survey-vector-database/)는 IVF와 PQ 같은 검색 기술을 샤딩, 파티셔닝, 캐시, 복제와 함께 정리해 인덱스만으로 성능을 설명할 수 없는 이유를 보여 준다.

## 참고문헌

- Douglas Comer, *Ubiquitous B-Tree*, ACM Computing Surveys 1979. <https://doi.org/10.1145/356770.356776>
- Patrick O’Neil, Edward Cheng, Dieter Gawlick 외, *The log-structured merge-tree (LSM-tree)*, Acta Informatica 1996. <https://doi.org/10.1007/s002360050048>
- SQLite, *Database File Format*, 공식 문서. <https://www.sqlite.org/fileformat2.html>
- PostgreSQL, *B-Tree Indexes*, 공식 문서. <https://www.postgresql.org/docs/current/btree.html>
