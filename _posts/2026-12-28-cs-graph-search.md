---
title: "그래프 탐색: BFS, 다익스트라, A*, MCTS"
date: 2026-12-28 05:16:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, algorithm, graph-search, dijkstra, a-star, mcts]
description: "BFS의 최단 간선 수 보장부터 다익스트라와 음수 간선, A*의 허용성과 일관성, MCTS의 UCT 식까지 정점을 꺼내는 순서가 무엇을 보장하는지 유도한다."
permalink: /posts/cs-graph-search/
math: true
---

Tree of Thoughts는 언어 모델이 만든 중간 생각을 트리의 노드로 놓고 탐색한다. 단계마다 값이 큰 상태 몇 개만 남기는 방식이 있고, 한 갈래를 파고들다가 가망이 없으면 부모로 돌아가는 방식이 있다. [Tree of Thoughts 리뷰](/posts/tree-of-thoughts-deliberate-problem-solving-with/)의 크로스워드 실험에서는 되돌아가는 동작을 빼자 단어 성공률이 60%에서 20%로 떨어졌다. 언어 모델을 바꾸지 않고 탐색 절차만 바꾼 비교다.

탐색 알고리즘의 차이는 대부분 다음에 어느 정점을 꺼내는가에서 나온다. BFS는 먼저 발견한 정점을, DFS는 가장 최근에 발견한 정점을 꺼낸다. 다익스트라는 시작점에서 가장 가까운 정점을, A\*는 추정 총비용이 가장 작은 정점을 꺼낸다. MCTS는 지금까지 모은 표본 통계로 내려갈 자식을 고른다. 이 글은 각 순서가 무엇을 보장하고, 어떤 조건이 빠지면 그 보장이 깨지는지를 따라간다.

## 상태를 정점으로 놓고 이웃을 배열에 담기

**그래프**(graph)는 정점(vertex)의 집합과 두 정점을 잇는 간선(edge)의 집합이다. 정점 수를 $n$, 간선 수를 $m$이라 쓴다. 이 글의 그래프는 간선에 방향이 있다. 간선에 비용을 붙이면 가중치 그래프가 된다.

그래프를 저장하는 기본 방법은 두 가지다. 인접 행렬(adjacency matrix)은 $n \times n$ 표의 $(u,v)$ 칸에 간선의 유무나 가중치를 적는다. 인접 리스트(adjacency list)는 정점마다 나가는 이웃의 목록을 둔다.

| 연산 | 인접 행렬 | 인접 리스트 |
|---|---|---|
| 공간 | $n^2$칸 | $n + m$에 비례 |
| 간선 $(u,v)$ 확인 | 한 번 조회 | $u$의 이웃 수만큼 |
| $u$의 이웃 열거 | $n$칸을 모두 확인 | $u$의 이웃 수만큼 |
| 모든 정점의 이웃 열거 | $n^2$ | $n + m$ |

탐색은 이웃 열거를 되풀이하므로 간선이 드문 그래프에서는 인접 리스트가 유리하다. 간선이 바뀌지 않는다면 목록들을 배열 하나에 이어 붙일 수 있다. 정점 $u$의 이웃은 `target[offset[u]]`부터 `target[offset[u+1]-1]`까지다. 이웃이 연속한 주소에 놓이므로 순회할 때 [캐시 라인(cache line)](/posts/cs-memory-hierarchy/)도 잘 활용한다.

```text
간선     0→2  0→3  1→5  2→1  3→1  3→4  4→5

정점       0    1    2    3    4    5   끝
offset     0    2    3    4    6    7    7

위치       0    1    2    3    4    5    6
target     2    3    5    1    1    4    5
```

정점이 $10^6$개, 간선이 $10^7$개라고 가정하자. 간선 유무를 1비트로 줄인 행렬도 $10^{12}$b, 곧 125GB다. 4B 정수를 쓰는 인접 배열은 `offset`이 $10^6+1$칸, `target`이 $10^7$칸이므로 $4 \times 11{,}000{,}001 = 44{,}000{,}004$B, 약 44MB다. 반대로 간선이 많으면 비트 행렬이 더 작다. `offset`을 무시하면 $4m > n^2/8$, 즉 $m > n^2/32$가 경계다.

그래프를 메모리에 모두 올려 두지 않는 경우도 많다. 바둑의 수순이나 언어 모델의 생각 트리는 상태를 받아 다음 상태들을 만드는 함수만 있으면 된다. 이런 암묵적 그래프(implicit graph)에서는 발견한 정점만 메모리에 남는다. 정점의 이웃을 만들어 살피는 일을 확장(expansion)이라 하며, 확장 횟수가 탐색 비용의 주된 단위가 된다.

## BFS의 큐가 최단 간선 수를 보장하는 이유

너비 우선 탐색(breadth-first search, BFS)은 발견한 정점을 큐에 넣고 먼저 들어온 것부터 꺼낸다. 처음 발견한 이웃에는 꺼낸 정점의 거리에 1을 더한 값을 적는다. 앞의 그래프를 정점 0에서 탐색하면 다음과 같다.

| 꺼낸 정점 | 새로 발견한 정점과 거리 | 꺼낸 뒤의 큐 |
|---|---|---|
| 0 (거리 0) | 2 (거리 1), 3 (거리 1) | 2, 3 |
| 2 (거리 1) | 1 (거리 2) | 3, 1 |
| 3 (거리 1) | 4 (거리 2), 1은 이미 발견 | 1, 4 |
| 1 (거리 2) | 5 (거리 3) | 4, 5 |
| 4 (거리 2) | 없음, 5는 이미 발견 | 5 |
| 5 (거리 3) | 없음 | 비어 있음 |

큐 안의 거리는 앞에서 뒤로 줄어들지 않고, 차이는 최대 1이다. 거리 $d$인 정점을 꺼내면 큐에 남은 값은 $d$나 $d+1$이고, 새로 넣는 값은 $d+1$이다. 시작할 때 성립한 성질이 매 단계 유지되므로 정점은 거리 순서대로 나온다.

이 성질에서 최단 간선 수가 나온다. BFS가 적은 값을 $d[v]$, 실제 최단 간선 수를 $\delta(v)$라 하자. $d[v]$는 실제로 있는 경로의 길이이므로 $d[v] \ge \delta(v)$다. 이제 $d[v] > \delta(v)$인 정점이 있다고 가정하고, 그중 $\delta(v)$가 가장 작은 것을 고른다. 최단 경로에서 $v$ 바로 앞의 정점을 $u$라 하면 $\delta(v) = \delta(u)+1$이고, $v$를 고른 방식 때문에 $d[u] = \delta(u)$다. $u$를 꺼내는 시점에는 두 경우가 있다.

- $v$가 아직 발견되지 않았다면 $d[v] = d[u]+1 = \delta(v)$가 된다.
- $v$가 이미 발견되었다면 먼저 꺼낸 어떤 $x$가 발견한 것이다. 거리 순서대로 꺼내므로 $d[x] \le d[u]$이고 $d[v] = d[x]+1 \le \delta(v)$다.

어느 쪽도 가정과 모순이다. 증명은 모든 간선이 거리를 똑같이 1만큼 늘린다는 사실을 썼다. 가중치가 서로 다르면 큐의 순서가 비용 순서와 달라지므로 같은 결론을 낼 수 없다.

정점은 발견할 때 한 번만 큐에 들어가고, 간선은 시작 정점을 꺼낼 때 한 번 검사된다. 예제에서는 꺼내기 6번과 간선 검사 7번이다. 전체 비용은 $O(n+m)$이고, 인접 행렬을 썼다면 $6 \times 6 = 36$칸을 읽어야 한다.

## DFS의 완료 순서에서 나오는 위상 정렬과 순환

깊이 우선 탐색(depth-first search, DFS)은 새로 발견한 정점으로 곧장 내려가고, 더 갈 곳이 없으면 직전 정점으로 돌아온다. 처음 찾은 경로가 최단이라는 보장은 없다. 대신 정점을 떠나는 순서에 의존 관계가 드러난다.

정점의 상태를 셋으로 나눈다. 흰색은 아직 방문하지 않은 정점, 회색은 들어갔지만 끝나지 않은 정점, 검은색은 나가는 간선을 모두 본 정점이다. 회색 정점들은 시작점에서 현재 위치까지의 경로를 이룬다.

```text
동작                     회색 경로     완료 순서
0, 2, 1, 5 차례로 진입   0 2 1 5      -
5 완료                   0 2 1        5
1 완료                   0 2          5 1
2 완료                   0            5 1 2
3 진입, 1은 검은색       0 3          5 1 2
4 진입, 5는 검은색       0 3 4        5 1 2
4 완료                   0 3          5 1 2 4
3 완료                   0            5 1 2 4 3
0 완료                   -            5 1 2 4 3 0
```

간선 $u \to v$를 검사할 때 $v$가 흰색이면 $v$로 내려가므로 $v$가 $u$보다 먼저 끝난다. 검은색이면 이미 끝났다. 회색이면 $v$에서 $u$로 오는 경로가 있다는 뜻이고, 여기에 $u \to v$를 더하면 순환(cycle)이다. 순환이 없는 그래프에서는 회색을 만나지 않으므로 모든 간선에서 $v$가 $u$보다 먼저 끝난다.

따라서 완료 순서를 뒤집으면 모든 간선이 앞에서 뒤로 향하는 나열, 곧 위상 정렬(topological sort)을 얻는다. 예제에서는 `0 3 4 2 1 5`다. 순환이 있다면 DFS는 그 순환에서 처음 들어간 정점이 회색인 동안 나머지를 돌아 회색 정점으로 향하는 간선을 만난다. 그래서 회색을 만나는 것과 순환이 있는 것은 같은 조건이다.

위상 정렬은 진입 차수(in-degree)로도 구한다. 들어오는 간선이 없는 정점을 큐에 넣고, 하나를 꺼낼 때마다 그 이웃의 진입 차수를 1씩 줄인다. 0이 된 이웃은 큐에 넣는다. 이 방법을 Kahn 알고리즘이라 한다.

| 꺼낸 정점 | 진입 차수 변화 | 꺼낸 뒤의 큐 |
|---|---|---|
| 0 | 2는 1→0, 3은 1→0 | 2, 3 |
| 2 | 1은 2→1 | 3 |
| 3 | 1은 1→0, 4는 1→0 | 1, 4 |
| 1 | 5는 2→1 | 4 |
| 4 | 5는 1→0 | 5 |
| 5 | 없음 | 비어 있음 |

순서는 `0 2 3 1 4 5`로 DFS의 결과와 다르지만 둘 다 올바르다. 위상 정렬은 하나로 정해지지 않을 수 있다. 순환이 있으면 순환 위의 정점은 진입 차수가 0이 되지 못하므로, 꺼낸 정점 수가 $n$보다 작은 것으로 순환을 알아낸다.

다음 프로그램은 앞의 인접 배열에 BFS, Kahn 알고리즘, DFS를 차례로 실행한다. 두 번째 그래프는 간선 4→3을 더해 3→4→3 순환을 만든 것이다. 두 그래프 모두 정점 0에서 모든 정점에 닿으므로 DFS는 정점 0에서 한 번만 시작한다.

{% raw %}
```c
#include <stdbool.h>
#include <stdio.h>

enum { N = 6, MAX_M = 8 };
enum { WHITE, GRAY, BLACK };
typedef struct { int offset[N + 1], target[MAX_M]; } Graph;

static void bfs(const Graph *g, int source, int *dist) {
    int queue[N] = {source}, head = 0, tail = 1;
    for (int v = 0; v < N; v++) dist[v] = (v == source) ? 0 : -1;
    while (head < tail) {
        int u = queue[head++];
        for (int i = g->offset[u]; i < g->offset[u + 1]; i++) {
            int v = g->target[i];
            if (dist[v] != -1) continue;
            dist[v] = dist[u] + 1;      /* 넣을 때 표시해 중복을 막는다 */
            queue[tail++] = v;
        }
    }
}

static int topo_sort(const Graph *g, int *order) {
    int indegree[N] = {0}, head = 0, tail = 0;
    for (int i = 0; i < g->offset[N]; i++) indegree[g->target[i]]++;
    for (int v = 0; v < N; v++)
        if (indegree[v] == 0) order[tail++] = v;
    while (head < tail) {               /* order가 큐 역할도 한다 */
        int u = order[head++];
        for (int i = g->offset[u]; i < g->offset[u + 1]; i++)
            if (--indegree[g->target[i]] == 0) order[tail++] = g->target[i];
    }
    return tail;
}

static bool finds_cycle(const Graph *g, int u, int *color) {
    color[u] = GRAY;
    for (int i = g->offset[u]; i < g->offset[u + 1]; i++) {
        int v = g->target[i];
        if (color[v] == GRAY) {
            printf("회색 정점으로 가는 간선: %d->%d\n", u, v);
            return true;
        }
        if (color[v] == WHITE && finds_cycle(g, v, color)) return true;
    }
    color[u] = BLACK;
    return false;
}

static void print_row(const char *name, const int *a, int count) {
    printf("%s:", name);
    for (int i = 0; i < count; i++) printf(" %d", a[i]);
    printf("\n");
}

int main(void) {
    const Graph graphs[2] = {{{0, 2, 3, 4, 6, 7, 7}, {2, 3, 5, 1, 1, 4, 5}},
                             {{0, 2, 3, 4, 6, 8, 8}, {2, 3, 5, 1, 1, 4, 5, 3}}};
    for (const Graph *g = graphs; g < graphs + 2; g++) {
        int dist[N] = {0}, order[N] = {0}, color[N] = {WHITE};
        bfs(g, 0, dist);
        int count = topo_sort(g, order);
        printf("간선 수: %d\n", g->offset[N]);
        print_row("정점 0부터의 BFS 거리", dist, N);
        print_row("진입 차수 0으로 꺼낸 정점", order, count);
        bool cycle = finds_cycle(g, 0, color);
        printf("순환 판단: 진입 차수 %d, DFS %d\n", count < N, cycle);
    }
    return 0;
}
```

```text
간선 수: 7
정점 0부터의 BFS 거리: 0 2 1 1 2 3
진입 차수 0으로 꺼낸 정점: 0 2 3 1 4 5
순환 판단: 진입 차수 0, DFS 0
간선 수: 8
정점 0부터의 BFS 거리: 0 2 1 1 2 3
진입 차수 0으로 꺼낸 정점: 0 2
회색 정점으로 가는 간선: 4->3
순환 판단: 진입 차수 1, DFS 1
```
{% endraw %}

간선 4→3은 이미 발견된 정점으로 돌아가므로 BFS 거리를 바꾸지 않는다. 반면 위상 정렬은 끝까지 진행되지 못한다. 이때 남는 정점은 1, 3, 4, 5인데 순환 위에 있는 것은 3과 4뿐이다. 1과 5는 순환 뒤에 매달려 함께 막혔다. 남은 정점을 모두 순환의 구성원으로 보고하면 틀린다.

역전파(backpropagation)도 이 순서에 기댄다. 어떤 값의 기울기(gradient)를 앞으로 넘기려면 그 값을 쓴 모든 연산에서 온 기울기가 먼저 더해져 있어야 한다. 그래서 [자동미분(automatic differentiation)](/posts/cs-autodiff/)은 계산 그래프를 위상 순서의 반대로 훑는다.

## 다익스트라가 꺼낸 거리를 확정할 수 있는 조건

가중치가 있으면 간선 수가 아니라 비용의 합을 줄여야 한다. 다익스트라 알고리즘은 시작점부터의 잠정 거리가 가장 작은 정점을 꺼내 확정하고, 그 정점을 거쳐 가는 비용으로 이웃의 거리를 낮춘다. 이웃의 거리를 낮추는 동작을 완화(relaxation)라 한다.

간선이 0→1(4), 0→2(1), 2→1(2), 2→3(5), 1→3(1), 3→4(3)인 그래프를 추적한다. 힙(heap) 항목은 `(거리, 정점)`이다. 거리가 줄면 옛 항목을 고치지 않고 새 항목을 넣으며, 꺼낸 값이 기록된 거리보다 크면 버린다.

| 꺼낸 항목 | 한 일 | 꺼낸 뒤의 힙 |
|---|---|---|
| (0,0) | 정점 1은 4, 정점 2는 1 | (1,2) (4,1) |
| (1,2) | 정점 1은 3, 정점 3은 6 | (3,1) (4,1) (6,3) |
| (3,1) | 정점 3은 4 | (4,1) (4,3) (6,3) |
| (4,1) | 정점 1은 이미 3이므로 버림 | (4,3) (6,3) |
| (4,3) | 정점 4는 7 | (6,3) (7,4) |
| (6,3) | 정점 3은 이미 4이므로 버림 | (7,4) |
| (7,4) | 갱신 없음 | 비어 있음 |

정점 0부터 4까지의 최종 거리는 0, 3, 1, 4, 7이다.

### 확정의 근거

정점 $u$를 꺼낼 때 $d[u]$가 실제 최단 거리 $\delta(u)$와 같음을 보이자. 먼저 확정된 정점들의 거리는 모두 옳다고 가정한다. $u$까지의 최단 경로에서 아직 확정되지 않은 첫 정점을 $y$, 그 바로 앞의 확정된 정점을 $x$라 하자. $x$를 확정할 때 $x \to y$를 완화했으므로 $d[y] = \delta(y)$다. 그러면 다음이 성립한다.

$$
d[u] \le d[y] = \delta(y) \le \delta(u) \le d[u]
$$

첫 부등호는 $u$가 힙의 최솟값으로 뽑혔기 때문이다. 가운데 부등호는 $y$에서 $u$까지 남은 구간의 비용이 0 이상이기 때문이다. 마지막 부등호는 $d[u]$가 실제 경로의 비용이라 최단 거리보다 작을 수 없다는 뜻이다. 양 끝이 같으므로 네 값이 모두 같다.

간선 비용이 모두 1이면 힙에서 나오는 순서가 BFS의 큐 순서와 같은 층을 이룬다. BFS는 힙 없이 같은 일을 하는 특수한 경우다.

### 힙 연산으로 세는 비용

완화가 성공할 때마다 항목이 하나 들어가므로 넣기는 시작 항목을 포함해 최대 $m+1$번이다. 위 예제는 간선 6개가 모두 거리를 낮춰 7번을 채웠고, 정점이 5개이므로 2개는 버려졌다. [힙](/posts/cs-heap-topk/)의 넣기와 빼기는 크기의 로그에 비례한다. 중복 간선이 없으면 $m \le n^2$이라 $\log m \le 2\log n$이고, 전체 비용은 $O((n+m)\log n)$이다.

힙은 최솟값을 찾는 구현 선택일 뿐이다. 매번 배열을 훑어 최솟값을 고르면 $O(n^2+m)$이다. $m$이 $n^2$에 가까운 조밀한 그래프에서는 이쪽의 점근 비용이 더 작다.

### 음수 간선에서 무너지는 부등호

증명에서 비용이 0 이상이라는 조건은 $\delta(y) \le \delta(u)$ 한 곳에만 쓰였다. 음수 간선은 바로 이 부등호를 깬다. 간선 0→1(2), 0→2(3), 1→3(2), 2→1(−2)를 보자.

- 정점 1이 거리 2로 먼저 확정되고, 정점 3의 거리는 4가 된다.
- 정점 2가 거리 3으로 나온다. 여기서 1로 가면 비용이 1이지만 정점 1은 이미 확정되었다.

실제 최단 거리는 정점 1이 1, 정점 3이 3이다. 정점 1을 꺼낼 때 최단 경로 위의 미확정 정점은 2였고, $\delta(2)=3$이 $\delta(1)=1$보다 컸다.

벨만-포드(Bellman-Ford) 알고리즘은 정점을 확정하지 않는다. 모든 간선을 완화하는 일을 $n-1$바퀴 반복한다. $i$바퀴가 끝나면 간선을 $i$개 이하로 쓰는 경로의 최소 비용보다 큰 값은 남지 않는다. 음수 순환이 없으면 정점을 되풀이하지 않는 최단 경로가 있고, 그 간선 수는 최대 $n-1$이다. 비용은 $O(nm)$이다. $n$번째 바퀴에서도 줄어드는 거리가 있다면 시작점에서 닿는 음수 순환이 있다는 뜻이다.

위의 순서대로 간선을 완화하면 거리가 이렇게 변한다.

| 바퀴 | 정점 0 | 정점 1 | 정점 2 | 정점 3 |
|---:|---:|---:|---:|---:|
| 1 | 0 | 1 | 3 | 4 |
| 2 | 0 | 1 | 3 | 3 |
| 3 | 0 | 1 | 3 | 3 |

첫 바퀴에서 정점 3은 정점 1의 옛 거리 2로 계산되었다가 다음 바퀴에 고쳐진다. 다익스트라에는 이렇게 고칠 기회가 없다.

```java
import java.util.Arrays;
import java.util.Comparator;
import java.util.PriorityQueue;

class Main {
    record Edge(int from, int to, int weight) {}
    record Entry(long dist, int vertex) {}
    static final long INF = Long.MAX_VALUE;

    static long[] dijkstra(int n, Edge[] edges, int source) {
        long[] dist = new long[n];
        boolean[] settled = new boolean[n];
        Arrays.fill(dist, INF);
        dist[source] = 0;
        var heap = new PriorityQueue<Entry>(Comparator.comparingLong(Entry::dist));
        heap.add(new Entry(0, source));
        while (!heap.isEmpty()) {
            int u = heap.poll().vertex();
            if (settled[u]) continue;
            settled[u] = true;                 // 확정한 뒤에는 고치지 않는다
            for (Edge e : edges) {             // 작은 그래프라 전체를 훑는다
                if (e.from() != u || settled[e.to()]) continue;
                long candidate = dist[u] + e.weight();
                if (candidate >= dist[e.to()]) continue;
                dist[e.to()] = candidate;
                heap.add(new Entry(candidate, e.to()));
            }
        }
        return dist;
    }

    /** 닿을 수 있는 음수 순환이 있으면 false. */
    static boolean bellmanFord(Edge[] edges, int source, long[] dist) {
        Arrays.fill(dist, INF);
        dist[source] = 0;
        for (int round = 1; round <= dist.length; round++) {
            boolean changed = false;
            for (Edge e : edges) {
                if (dist[e.from()] == INF) continue;
                long candidate = dist[e.from()] + e.weight();
                if (candidate >= dist[e.to()]) continue;
                dist[e.to()] = candidate;
                changed = true;
            }
            if (!changed) return true;
        }
        return false;                          // n번째 바퀴에서도 줄었다
    }

    public static void main(String[] args) {
        Edge[] edges = {
            new Edge(0, 1, 2), new Edge(0, 2, 3),
            new Edge(1, 3, 2), new Edge(2, 1, -2)
        };
        long[] greedy = dijkstra(4, edges, 0);
        long[] exact = new long[4];
        boolean finite = bellmanFord(edges, 0, exact);
        System.out.println("Dijkstra:       " + Arrays.toString(greedy));
        System.out.println("Bellman-Ford:   " + Arrays.toString(exact));
        System.out.println("same distances: " + Arrays.equals(greedy, exact));
        System.out.println("negative cycle: " + !finite);

        Edge[] cyclic = Arrays.copyOf(edges, edges.length + 1);
        cyclic[edges.length] = new Edge(1, 2, 1);   // 1->2->1의 합은 -1
        boolean finiteAfter = bellmanFord(cyclic, 0, new long[4]);
        System.out.println("negative cycle after adding 1->2: " + !finiteAfter);
    }
}
```

```text
Dijkstra:       [0, 2, 3, 4]
Bellman-Ford:   [0, 1, 3, 3]
same distances: false
negative cycle: false
negative cycle after adding 1->2: true
```

모든 간선에 2를 더해 음수를 없애는 방법은 통하지 않는다. 0→1은 4가 되고 0→2→1은 $5+0=5$가 되어, 원래 더 비쌌던 앞의 경로가 선택된다. 간선이 $k$개인 경로에는 $2k$가 더해지므로 간선이 많은 경로가 불리해진다.

확정 표시 없이 거리가 줄 때마다 힙에 다시 넣는 구현은 이 예에서 옳은 답을 낸다. 음수 순환이 없으면 결국 멈추지만, 정점을 여러 번 확장하므로 최악의 횟수가 지수적으로 늘 수 있다. 닿을 수 있는 음수 순환이 있으면 멈추지 않는다.

## A\*의 휴리스틱: 최적성을 지키는 조건과 줄어드는 확장

다익스트라는 목표가 어느 쪽인지 모른 채 가까운 정점부터 확장한다. A\*는 남은 비용의 추정치인 휴리스틱(heuristic) $h(v)$를 더해 순서를 정한다. $g(v)$는 시작점에서 $v$까지 지금까지 찾은 최소 비용이다.

$$
f(v) = g(v) + h(v)
$$

$h$가 모두 0이면 다익스트라와 같다. Hart, Nilsson, Raphael의 1968년 논문은 $h$가 어떤 조건을 지켜야 최적 경로를 찾는지를 다룬다. $v$에서 목표까지의 실제 최소 비용을 $h^{\ast}(v)$, 시작점에서 목표까지의 최소 비용을 $C^{\ast}$라 하자.

### 허용성과 일관성

**허용성**(admissibility)은 휴리스틱이 남은 비용을 과대평가하지 않는다는 조건이다. **일관성**(consistency)은 간선 하나를 지날 때 추정치가 그 간선의 비용보다 많이 줄지 않는다는 조건이다. 목표 $t$에서는 $h(t)=0$이다.

$$
\begin{aligned}
\text{허용성:}\quad & h(v) \le h^{\ast}(v) \\
\text{일관성:}\quad & h(u) \le w(u,v) + h(v)
\end{aligned}
$$

일관성 부등식을 목표까지의 최단 경로를 따라 더하면 $h(v) \le h^{\ast}(v)$가 나온다. 일관적이면 허용적이지만, 거꾸로는 성립하지 않는다.

일관성이 주는 이점은 간선 비용을 다시 써 보면 드러난다.

$$
w_h(u,v) = w(u,v) + h(v) - h(u) \ge 0
$$

시작점 $s$에서 $v$까지의 경로를 따라 $w_h$를 더하면 중간의 $h$가 지워지고, 원래 비용에 $h(v)-h(s)$를 더한 값만 남는다. $h(s)$는 상수이므로 $f$가 작은 순서는 $w_h$로 잰 거리 순서와 같다. 즉 일관적인 A\*는 비용을 $w_h$로 바꾼 다익스트라다. 비용이 0 이상이라는 조건이 지켜지므로 한 번 확장한 정점은 다시 볼 필요가 없다.

허용성만 있으면 이 결론을 쓸 수 없다. 간선이 S→A(1), A→C(1), S→C(3), C→T(3)이고, $h(A)=4$이며 나머지는 0이라 하자. A에서 T까지의 실제 비용이 4이므로 허용적이다. 그러나 $h(A)=4$가 $w(A,C)+h(C)=1$보다 커서 일관적이지 않다.

| 꺼낸 정점 | $g$ | $f$ | 한 일 |
|---|---:|---:|---|
| S | 0 | 0 | A는 $g=1, f=5$, C는 $g=3, f=3$ |
| C | 3 | 3 | T는 $g=6, f=6$ |
| A | 1 | 5 | C로 가는 비용 2를 찾았지만 C는 이미 닫힘 |
| T | 6 | 6 | 비용 6으로 종료 |

최적 비용은 S→A→C→T의 5다. 더 싼 길을 찾았을 때 C를 다시 열면 T의 비용이 5로 고쳐진다.

간선 비용이 0 이상인 유한한 그래프에서, 더 싼 길을 찾을 때마다 닫힌 정점을 다시 열고 목표를 꺼낼 때 끝내는 A\*라면 일관성 없이 허용성만으로 최적성이 보장된다. 끝나기 전까지 최적 경로 위에는 정확한 $g$를 가진 열린 정점이 있고, 그 $f$는 $C^{\ast}$ 이하다. 비용이 $C^{\ast}$보다 큰 목표가 그보다 먼저 나올 수 없다.

### 휴리스틱이 클수록 줄어드는 확장

일관적인 $h$를 쓰면 확장되는 정점의 범위를 시작점부터의 실제 거리 $\delta(v)$로 적을 수 있다.

- $\delta(v)+h(v) < C^{\ast}$이면 목표보다 먼저 확장된다.
- $\delta(v)+h(v) > C^{\ast}$이면 확장되지 않는다.
- 같으면 동점을 처리하는 순서에 달렸다.

두 휴리스틱이 모두 일관적이고 목표가 아닌 모든 정점에서 $h_1(v) < h_2(v)$라 하자. $h_2$로 확장한 정점은 $\delta(v)+h_2(v) \le C^{\ast}$를 만족하므로 $\delta(v)+h_1(v) < C^{\ast}$다. 따라서 $h_1$을 써도 확장된다. 과대평가하지 않는 한 $h$가 클수록 확장 집합이 작아지는 이유다.

장애물이 없고 상하좌우 이동 비용이 1인 넓은 격자에서 세어 보자. 목표는 오른쪽으로 $D$칸 떨어져 있다. 다익스트라는 적어도 거리가 $D$보다 작은 칸을 모두 확장한다. 거리가 $i$인 칸은 $4i$개이므로 다음과 같다.

$$
1 + \sum_{i=1}^{D-1} 4i = 2D^2 - 2D + 1
$$

맨해튼 거리를 휴리스틱으로 쓰면 시작과 목표를 잇는 선분에서 세로로 $y$칸 벗어난 칸의 $f$는 $D + 2\lvert y \rvert$ 이상이다. $f \le D$인 칸은 그 선분 위의 $D+1$개뿐이다. $D=10$이면 다익스트라는 최소 181칸, A\*는 11칸이다.

목표가 대각선 쪽이면 동점이 늘어난다. 빈 격자의 한 모서리에서 맞은편 모서리로 갈 때는 모든 칸의 $f$가 $C^{\ast}$와 같다. 8×8 격자에서 동점일 때 $g$가 작은 칸을 먼저 꺼내면 64칸을 모두 확장한다. $g$가 큰 칸을 먼저 꺼내면 경로 위의 15칸으로 끝난다. 휴리스틱이 같아도 동점 규칙이 확장 수를 바꾼다.

## 표본으로 유망한 가지를 키우는 MCTS

게임 트리처럼 분기가 많고 깊으면 $C^{\ast}$보다 싼 정점을 모두 확장하기 어렵고, 쓸 만한 $h$를 손으로 만들기도 어렵다. 몬테카를로 트리 탐색(Monte Carlo tree search, MCTS)은 휴리스틱 대신 표본의 평균으로 상태의 가치를 추정한다. 다음 네 단계를 정해진 예산만큼 반복한다.

1. 선택(selection): 루트에서 시작해 통계가 좋은 자식을 따라 내려간다.
2. 확장(expansion): 아직 트리에 없는 자식을 붙인다.
3. 시뮬레이션(simulation): 새 노드에서 끝까지 무작위나 간단한 정책으로 진행해 보상을 얻는다.
4. 갱신(backup): 지나온 모든 노드의 방문 수와 보상 합에 결과를 더한다.

반복마다 노드를 하나씩 붙인다면 메모리는 트리 전체의 크기가 아니라 반복 횟수에 비례한다. 유망한 쪽으로 자주 내려가므로 트리는 비대칭으로 자란다.

### UCT가 평균과 불확실성을 더하는 방식

선택 단계에는 딜레마가 있다. 평균이 높은 자식만 고르면 운 나쁘게 첫 표본이 낮았던 좋은 수를 놓친다. 고르게 시도하면 예산을 낭비한다. Kocsis와 Szepesvári의 UCT는 노드마다의 선택을 밴딧(bandit) 문제로 보고, 평균에 불확실성의 크기를 더한 값으로 자식을 고른다.

$$
\arg\max_a \left[ \frac{W(s,a)}{N(s,a)}
+ c\sqrt{\frac{\ln N(s)}{N(s,a)}} \right]
$$

$W$는 보상의 합, $N(s,a)$는 자식의 방문 수, $N(s)$는 부모의 방문 수다. 어떤 자식을 고르면 분모가 커져 그 자식의 보너스가 줄어든다. 고르지 않는 동안에는 분자의 로그가 천천히 커져 보너스가 늘어난다. 로그에는 상한이 없으므로 평균이 낮은 자식도 언젠가 다시 선택된다. 방문하지 않은 자식은 분모가 0이라 이 식으로 점수를 정할 수 없다. 그래서 점수를 무한대로 둔다는 규칙을 따로 정해 먼저 한 번씩 방문한다.

보상이 0과 1 사이이고 $c=\sqrt{2}$일 때 한 번의 반복을 계산해 보자. 루트의 방문 수는 16이고 $\ln 16 \approx 2.773$이다.

| 자식 | $W/N$ | 평균 | 보너스 | 점수 |
|---|---|---:|---:|---:|
| A | 6/10 | 0.600 | 0.745 | 1.345 |
| B | 3/4 | 0.750 | 1.177 | 1.927 |
| C | 1/2 | 0.500 | 1.665 | 2.165 |

평균이 가장 낮은 C가 선택된다. 두 번밖에 보지 않아 추정이 가장 불확실하기 때문이다. 이번 시뮬레이션의 보상이 0이었다면 상태는 다음과 같이 바뀐다.

```text
             루트     A       B      C
반복 전      10/16   6/10    3/4    1/2
선택         점수가 가장 큰 C로 내려간다
확장         C 아래에 새 노드 D를 붙인다
시뮬레이션   D에서 끝까지 진행해 보상 0을 얻는다
갱신         D는 0/1, C는 1/3, 루트는 10/17
반복 후      10/17   6/10    3/4    1/3
다음 점수            1.353   1.940  1.708
```

C의 평균과 보너스가 함께 줄어 다음에는 B가 선택된다. 상수 $c$는 탐험의 양을 정한다. 반복 전 통계에 $c=0.5$를 넣으면 점수가 0.863, 1.166, 1.089가 되어 처음부터 B를 고른다. 보상의 범위가 10배로 커지면 같은 $c$의 상대적 크기는 10분의 1로 줄어드므로 $c$는 보상 척도와 함께 정해야 한다.

UCT 논문의 수렴 결과에는 전제가 있다. 상태마다 고를 수 있는 행동이 유한하고 보상이 정해진 범위 안에 있으며, 깊이가 유한하거나 할인이 있는 마르코프 결정 과정(Markov decision process)을 다룬다. 보너스의 크기도 누적 보상의 척도에 맞춘다. 이 조건에서 표본이 늘면 루트에서 최적이 아닌 행동을 고를 확률이 0으로 간다. 이는 반복 횟수가 커질 때의 성질이다. 정해진 횟수 안에서 최적 행동을 찾는다는 보장이 아니며, 일관적인 A\*가 끝날 때 내놓는 답의 보장과 종류가 다르다.

### 격자의 확장 수와 UCT 한 단계 계산

다음 프로그램은 앞의 두 내용을 계산한다. 격자는 41×41이고 출발점은 16행 5열, 목표는 16행 35열이다. 20열의 8~32행은 벽이다. 벽 위쪽 틈의 19~21열은 들어갈 때 비용이 10인 늪이고, 나머지 칸의 비용은 1이다.

위쪽으로 돌면 $30+9\times2=48$칸이지만 그중 세 칸이 늪이라 비용은 $45+30=75$다. 아래쪽으로 돌면 $30+17\times2=64$칸이고 비용도 64다. 칸의 최소 비용이 1이므로 맨해튼 거리와 그 절반은 모두 일관적이다. 확장 수에는 목표 칸도 포함한다.

```python
import heapq
import math

SIZE, START, GOAL = 41, (16, 5), (16, 35)


def enter_cost(r, c):
    """칸에 들어가는 비용. 벽이면 None을 돌려준다."""
    if c == 20 and 8 <= r <= 32:
        return None
    return 10 if r <= 7 and 19 <= c <= 21 else 1


def manhattan(cell):
    return abs(cell[0] - GOAL[0]) + abs(cell[1] - GOAL[1])


def a_star(h):
    g = {START: 0}
    closed = set()
    heap = [(h(START), START)]
    while heap:
        _, u = heapq.heappop(heap)
        if u in closed:            # 더 나쁜 값으로 남아 있던 항목
            continue
        closed.add(u)
        if u == GOAL:              # 발견할 때가 아니라 꺼낼 때 끝낸다
            return g[u], len(closed)
        r, c = u
        for v in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if not (0 <= v[0] < SIZE and 0 <= v[1] < SIZE):
                continue
            step = enter_cost(*v)
            if step is not None and g[u] + step < g.get(v, math.inf):
                g[v] = g[u] + step
                heapq.heappush(heap, (g[v] + h(v), v))
    raise ValueError("목표에 닿는 경로가 없다")


def uct_line(stats, c):
    total = sum(n for _, n in stats.values())
    scores = {a: w / n + c * math.sqrt(math.log(total) / n)
              for a, (w, n) in stats.items()}
    row = ", ".join(f"{a} {s:.3f}" for a, s in scores.items())
    return f"{row} -> {max(scores, key=scores.get)}"


heuristics = [("h=0 (다익스트라)", lambda cell: 0),
              ("h=맨해튼/2", lambda cell: manhattan(cell) / 2),
              ("h=맨해튼", manhattan)]
for name, h in heuristics:
    cost, expanded = a_star(h)
    print(f"{name}: 비용 {cost}, 확장 {expanded}칸")

stats = {"A": (6, 10), "B": (3, 4), "C": (1, 2)}
for c in (0.0, 0.5, math.sqrt(2)):
    print(f"UCT c={c:.3f}: {uct_line(stats, c)}")
w, n = stats["C"]
stats["C"] = (w + 0, n + 1)        # 보상 0을 C에 반영한다
print(f"C 갱신 후 c=1.414: {uct_line(stats, math.sqrt(2))}")
```

```text
h=0 (다익스트라): 비용 64, 확장 1485칸
h=맨해튼/2: 비용 64, 확장 1286칸
h=맨해튼: 비용 64, 확장 684칸
UCT c=0.000: A 0.600, B 0.750, C 0.500 -> B
UCT c=0.500: A 0.863, B 1.166, C 1.089 -> B
UCT c=1.414: A 1.345, B 1.927, C 2.165 -> C
C 갱신 후 c=1.414: A 1.353, B 1.940, C 1.708 -> B
```

세 휴리스틱이 모두 일관적이므로 비용은 같다. 추정치가 클수록 확장 집합은 이전 집합 안에 들어간다. 다만 맨해튼 거리는 벽을 모르므로 벽 앞의 칸을 유망하다고 보고, 장애물이 없을 때만큼 확장을 줄이지는 못한다.

### 학습된 정책과 가치를 넣은 변형

[MuZero](/posts/mastering-atari-go-chess-and-shogi-by-planning-w/)는 네 단계의 틀을 유지하고 두 곳을 바꾼다. 끝까지 진행하는 시뮬레이션 대신 리프에서 네트워크가 예측한 가치를 쓴다. 선택 식에서는 사전 확률 $P(s,a)$가 보너스에 곱해지고, 분모는 $1+N(s,a)$다.

분모에 1이 있으면 방문하지 않은 자식의 점수도 유한하다. 모든 자식을 한 번씩 볼 필요 없이 사전 확률이 높은 자식부터 볼 수 있다. MuZero가 Ms. Pacman의 행동 8개보다 적은 시뮬레이션 6회로도 효과적인 정책을 학습한 결과는 이런 구조에서 가능하다. 방문하지 않은 자식을 먼저 보는 UCT라면 6회로는 루트의 행동도 다 보지 못한다. 또한 가치의 범위가 환경마다 다르므로 MuZero는 트리에서 관측한 최솟값과 최댓값으로 $Q$를 0과 1 사이로 맞춘다.

## Tree of Thoughts가 깊이에 따라 고르는 탐색

Tree of Thoughts(ToT)의 상태는 입력과 지금까지 쓴 생각들이고, 간선은 언어 모델이 제안한 다음 생각이다. 확장과 평가가 모두 모델 호출이므로 방문한 상태 수가 곧 비용이 된다. 논문은 두 가지 단순한 탐색을 과제에 맞춰 쓴다.

생각 단계가 최대 3개인 얕은 과제에는 ToT-BFS를 쓴다. 이름은 BFS지만 층마다 값이 큰 $b$개만 남기므로 [빔 서치(beam search)](/posts/cs-dynamic-programming/)에 가깝다. 상태마다 생각을 $k$개 만들고 단계가 $T$개이며 $k \ge b$라고 하자. 층을 모두 남기는 탐색과 $b$개만 남기는 탐색이 평가할 상태 수는 다음과 같다.

$$
\sum_{i=1}^{T} k^i
\qquad\text{대}\qquad
k + (T-1)\,bk
$$

$k=b=5$로 가정하면 $T=3$일 때 155개와 55개다. 후보마다 값을 3번씩 평가한다면 호출은 465번과 165번이 된다. $T=10$이면 12,207,030개와 230개로 벌어진다. 대신 버린 상태로는 돌아갈 수 없다. 앞에서 증명한 BFS의 보장은 발견한 정점을 모두 큐에 남긴다는 전제에서 나왔으므로 여기에는 적용되지 않는다. 완성된 답이 모두 같은 깊이에 있으니 최단 간선 수를 구하는 문제도 아니다.

중간 단계가 최대 10개인 5×5 크로스워드에는 DFS를 쓴다. 모델의 확신도가 높은 단어부터 채우고, 남은 단서 중 하나라도 채울 수 없다고 평가되면 그 아래를 버리고 부모로 돌아간다. 탐색은 100스텝에서 멈춘다.

가지치기가 안전한지는 A\*의 허용성과 같은 질문으로 따질 수 있다. 정답이 있는 가지를 불가능하다고 판정하지 않는 평가기라면 잘라도 정답을 잃지 않는다. 언어 모델의 판정에는 그런 보장이 없다. 가지치기를 뺀 실험은 단어 성공률이 60%에서 41.5%로 낮아졌지만, 20게임 중 4게임의 정답에 도달했다. 그중 3게임은 가지치기를 켠 설정이 100스텝 안에 풀지 못한 것이었다. 가지치기는 한정된 예산을 아끼는 동시에 옳은 가지를 잘라낼 위험을 진다.

| 탐색 | 다음에 꺼내는 기준 | 보장 |
|---|---|---|
| BFS | 먼저 발견한 정점 | 최소 간선 수 |
| 다익스트라 | 시작점부터의 비용 | 비용이 0 이상이면 최소 비용 |
| A\* | 지난 비용과 남은 추정의 합 | 비용이 0 이상이고 허용적이며 다시 열면 최소 비용 |
| UCT | 평균과 불확실성의 합 | 행동이 유한하고 보상 범위가 제한되면 표본이 늘 때 수렴 |
| ToT-BFS | 층마다 평가값 상위 $b$개 | 없음 |
| ToT-DFS | 평가값 순서의 자식, 문턱 이하는 버림 | 없음 |

## 구현에서 답이나 비용이 달라지는 지점

가중치 그래프에 BFS를 쓰면 간선 수가 가장 적은 경로가 나온다. 앞의 격자에서는 비용 64인 길을 두고 48칸짜리 비용 75의 길을 고르게 된다. 비용이 모두 같을 때만 두 기준이 일치한다.

목표를 발견한 순간 끝내는 것도 흔한 오류다. BFS에서는 처음 적은 거리가 최종값이라 발견할 때 끝내도 된다. 다익스트라와 A\*에서는 처음 발견한 비용이 나중에 줄어들 수 있다. 다익스트라 추적의 정점 3은 비용 6으로 발견되었지만 최종 비용은 4였다. 꺼낼 때 끝내야 증명이 적용된다.

BFS에서 방문 표시를 꺼낼 때 하면 같은 정점이 큐에 여러 번 들어간다. 예제 그래프의 정점 1은 2와 3에서 각각 들어가게 된다. 중복 항목을 걸러 내면 거리는 유지할 수 있어도 큐의 크기는 정점 수가 아니라 간선 수까지 커질 수 있다.

휴리스틱의 허용성은 이동 규칙에 달렸다. 대각선 이동을 비용 1로 허용하면 바로 옆 대각선 칸까지의 실제 비용은 1인데 맨해튼 거리는 2다. 같은 식이 이 격자에서는 과대평가가 된다. 척도도 문제다. $h$가 $g$보다 지나치게 작으면 다익스트라처럼 넓게 퍼지고, 지나치게 크면 목표에 가까워 보이는 쪽으로만 가면서 최적성을 잃는다.

확장 수가 적다고 실행 시간이 짧은 것은 아니다. $h$ 하나를 계산하는 비용이 확장 하나보다 훨씬 크면 아낀 확장이 상쇄될 수 있다. 휴리스틱이 신경망 호출이라면 이 비용이 전체를 지배하기 쉽다.

교과서의 다익스트라는 힙 안의 키를 줄이는 연산을 가정하기도 한다. CPython의 `heapq`와 OpenJDK 21의 `PriorityQueue`는 이 연산을 제공하지 않는다. 그래서 이 글의 코드처럼 새 항목을 넣고 낡은 항목은 꺼낼 때 버리는 방식이 흔하다. 힙은 정점 수가 아니라 간선 수까지 커질 수 있다.

메모리의 성격도 다르다. BFS, 다익스트라, A\*는 발견한 정점을 계속 기억한다. 트리에서의 DFS는 현재 경로와 그 형제만 남기면 되지만, 일반 그래프에서는 방문 표시가 필요하다. 재귀로 쓴 DFS는 경로가 길면 CPython에서 `RecursionError`를 내고, C에서는 스레드(thread)의 스택을 넘칠 수 있다. 깊이를 미리 제한할 수 없다면 명시적인 스택으로 바꾼다.

MCTS가 끝난 뒤 평균이 가장 높은 자식을 고르면 표본이 적은 자식의 우연한 값에 끌릴 수 있다. 방문 수가 가장 많은 자식을 고르는 방식이 널리 쓰이는 이유다. 두 사람이 번갈아 두는 게임에서는 층마다 유리한 쪽이 바뀐다. 보상을 한쪽 기준으로만 더하고 선택할 때 부호를 바꾸지 않으면 상대가 스스로 불리한 수를 둔다고 가정하게 된다.

## 이 탐색들이 쓰이는 글

- [Tree of Thoughts](/posts/tree-of-thoughts-deliberate-problem-solving-with/): 생각의 트리를 층마다 $b$개만 남기는 BFS와 가지치기가 있는 DFS로 탐색하고, 크로스워드에서 백트래킹과 가지치기를 각각 뺀 결과를 비교한다.
- [MuZero](/posts/mastering-atari-go-chess-and-shogi-by-planning-w/): 학습된 모델이 예측한 은닉 상태 위에서 MCTS를 실행하며, 과거 관측에서 최신 파라미터로 탐색을 다시 돌려 학습 타깃을 갱신한다.
- [ViNT](/posts/vint-a-foundation-model-for-visual-navigation/): 로봇의 현재 위치에서 후보까지의 비용과 휴리스틱의 합이 가장 작은 미방문 하위목표를 고르며, 커버리지 탐색에서는 휴리스틱을 0으로 둔다.

## 참고문헌

- E. W. Dijkstra, *A note on two problems in connexion with graphs*, Numerische Mathematik 1959. <https://doi.org/10.1007/BF01386390>
- Peter Hart, Nils Nilsson, Bertram Raphael, *A Formal Basis for the Heuristic Determination of Minimum Cost Paths*, IEEE Transactions on Systems Science and Cybernetics 1968. <https://doi.org/10.1109/TSSC.1968.300136>
- Levente Kocsis, Csaba Szepesvári, *Bandit Based Monte-Carlo Planning*, ECML 2006. <https://doi.org/10.1007/11871842_29>
- Shunyu Yao, Dian Yu, Jeffrey Zhao 외, *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*, arXiv 2023. <https://arxiv.org/abs/2305.10601>
