---
title: "균형 트리와 트라이, 래딕스 트리"
date: 2026-12-28 05:14:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, data-structures, binary-search-tree, trie, radix-tree, kv-cache]
description: "이진 탐색 트리의 높이와 레드-블랙 트리의 상한을 유도하고, 래딕스 트리의 간선 분할이 SGLang의 KV 캐시 재사용으로 이어지는 과정을 따라간다."
permalink: /posts/cs-tree-trie/
math: true
---

같은 시스템 프롬프트로 시작하는 요청이 LLM 서버에 이어서 들어오면, 앞부분의 KV 캐시는 이미 계산되어 있다. 이를 재사용하려면 새 요청의 토큰열과 앞에서부터 가장 길게 겹치는 캐시를 찾아야 한다. 키 전체가 같은지를 답하는 해시 테이블에 토큰열을 통째로 넣어서는 "앞의 몇 토큰이 같은가"를 알 수 없다. [SGLang](/posts/sglang-efficient-execution-of-structured-languag/)의 RadixAttention은 이 문제를 래딕스 트리로 푼다.

트리로 키를 찾는 방법은 크게 둘이다. 탐색 트리는 키끼리 크기를 비교해 순서를 지키고, 비용은 트리의 높이가 정한다. 트라이는 키를 기호 단위로 쪼개 경로로 만들고, 비용은 키의 길이가 정한다. 두 방식을 차례로 유도한 뒤 RadixAttention, k-d 트리, BPE 병합으로 이어 간다. 점근 표기는 [복잡도와 분할 상환 분석](/posts/cs-complexity/)의 정의를 그대로 쓴다.

## 탐색 트리의 비용은 높이가 정한다

이진 탐색 트리(binary search tree, BST)는 모든 노드 $x$에서 왼쪽 서브트리의 키가 $x$의 키보다 작고 오른쪽 서브트리의 키가 더 큰 이진 트리다. 여기서는 키가 서로 다르다고 둔다. 탐색은 루트에서 시작해 한 번 비교할 때마다 한쪽 서브트리를 버리고 한 층 내려간다.

이 글에서 높이 $h$는 루트에서 내려가는 가장 긴 경로에 놓인 노드 수다. 그러면 $h$는 탐색 한 번의 최악 비교 횟수와 같다. 루트를 0층으로 두면 $i$층에는 노드가 최대 $2^i$개 있으므로 $n \le 2^h - 1$이고, 어떤 모양이든 $h \ge \log_2(n+1)$이다.

이 하한에 가까워진다는 보장은 정의에 없다. 같은 키 일곱 개도 삽입 순서에 따라 모양이 달라진다.

```text
삽입 1 2 3 4 5 6 7            삽입 4 2 6 1 3 5 7

1                                   4
 \                                /   \
  2                              2     6
   \                            / \   / \
    3                          1   3 5   7
     \
      4 - 5 - 6 - 7 (계속 오른쪽)
```

| 삽입 순서 | 높이 | 삽입하며 한 키 비교 |
|---|---:|---|
| 1 2 3 4 5 6 7 | 7 | 0+1+2+3+4+5+6 = 21 |
| 4 2 6 1 3 5 7 | 3 | 0+1+1+2+2+2+2 = 10 |

정렬된 키 $n$개를 차례로 넣으면 $i$번째 삽입이 앞서 넣은 모든 노드를 지나므로 비교 횟수의 합은 $n(n-1)/2$이다. 트리가 사실상 연결 리스트가 된 상태다. 무작위 순서로 삽입하면 높이의 기대값은 $O(\log n)$이지만, 이는 순서에 대한 기대값일 뿐 보장이 아니다. 학습 스텝, 타임스탬프, 자동 증가 ID처럼 정렬된 채 들어오는 키는 흔하다.

### 회전은 순서를 지키면서 깊이를 바꾼다

회전(rotation)은 부모와 자식의 위아래를 바꾸는 연산이다.

```text
      y      오른쪽 회전       x
     / \    ------------>    / \
    x   C                   A   y
   / \      <------------      / \
  A   B       왼쪽 회전        B   C
```

중위 순회 결과는 양쪽 모두 `A x B y C`다. $B$의 키는 $x$와 $y$ 사이에 있으므로 부모가 $x$에서 $y$로 바뀌어도 BST 조건이 유지된다. 오른쪽 회전에서 $A$는 한 층 올라가고 $C$는 한 층 내려가며 $B$의 깊이는 그대로다. 바뀌는 포인터는 서브트리의 크기와 상관없이 상수 개다.

### 레드-블랙 트리의 높이 상한

레드-블랙 트리(red-black tree)는 노드에 색을 하나씩 두고 다음 규칙을 지키는 BST다. 자식이 없는 자리는 검은 NIL로 본다.

- 루트와 NIL은 검다.
- 빨간 노드의 자식은 모두 검다.
- 한 노드에서 아래 NIL까지 가는 모든 경로에는 검은 노드가 같은 수만큼 있다.

마지막 규칙의 검은 노드 수를, 출발 노드는 빼고 NIL은 넣어 세어 검은 높이 $bh(x)$라 한다. 먼저 $x$를 루트로 하는 서브트리에 키가 적어도 $2^{bh(x)}-1$개 있음을 귀납법으로 보인다. NIL은 $bh=0$이고 키가 0개라 성립한다. 일반 노드 $x$의 자식은 검은 높이가 $bh(x)$ 또는 $bh(x)-1$이므로, 두 서브트리에 귀납 가정을 적용하고 $x$ 자신을 더하면 다음 하한이 나온다.

$$
2\left(2^{bh(x)-1} - 1\right) + 1 = 2^{bh(x)} - 1
$$

이제 가장 긴 경로를 본다. 루트를 빼고 NIL을 넣으면 노드가 $h$개다. 빨간 노드 바로 다음은 검은 노드이고 마지막 NIL도 검으므로, 이 가운데 적어도 절반이 검다. 즉 루트의 검은 높이는 $h/2$ 이상이다.

$$
n \ge 2^{h/2} - 1
\quad\Longrightarrow\quad
h \le 2\log_2(n+1)
$$

키가 1,000,000개일 때 가능한 최소 높이는 20이고 레드-블랙 트리의 상한은 39다. 균형 없는 BST에 정렬된 순서로 넣으면 1,000,000이 된다. 레드-블랙 트리는 완전한 균형이 아니라 최소 높이의 약 두 배까지를 보장한다.

삽입할 때는 새 노드를 빨갛게 칠한다. 그러면 검은 높이는 변하지 않고, 빨간 노드가 연달아 놓이는 위반만 생길 수 있다. 부모의 형제가 빨가면 색을 바꾸고 위반을 두 층 위로 올린다. 부모의 형제가 검으면 회전을 최대 두 번 하고 끝난다. 삭제에 필요한 회전은 최대 세 번이다. 색을 바꾸며 올라가는 거리가 높이를 넘지 않으므로 삽입과 삭제 모두 최악 $O(\log n)$이다.

## 순서 통계와 범위 질의

탐색 트리가 순서를 지키는 덕분에 가능한 질의가 있다. "스텝 12,345 이전의 마지막 체크포인트"는 어떤 값 이하의 최대 키를 묻는 질의이고, 흔히 floor라 부른다. 루트에서 내려가다가 현재 키가 찾는 값보다 크면 왼쪽으로 가고, 작으면 그 키를 후보로 적고 오른쪽으로 간다. 같으면 그 키가 답이다. 경로 하나만 따라가므로 $O(h)$다.

구간 $[lo, hi)$의 키를 모두 꺼내는 범위 질의는 키가 $lo$보다 클 때만 왼쪽으로, $hi$보다 작을 때만 오른쪽으로 내려간다. 방문하는 노드는 두 종류다. 구간 안의 노드는 결과 개수인 $k$개다. 구간 밖의 노드는 $lo$를 찾는 경로나 $hi$를 찾는 경로 위에만 있으므로 최대 $2h$개다. 합은 $k + 2h$ 이하이고, 균형 트리라면 $O(\log n + k)$다.

"작은 쪽에서 $k$번째 키"를 묻는 순서 통계(order statistic)는 순서만으로 빠르게 답할 수 없다. 노드마다 서브트리의 키 수 `size`를 함께 저장해야 한다. 0부터 셀 때 현재 노드의 순위는 왼쪽 서브트리의 크기 $r$이다. $k<r$이면 왼쪽으로, $k=r$이면 종료, $k>r$이면 $k$를 $k-r-1$로 바꾸어 오른쪽으로 간다. 한 층에 상수 시간이 들어 전체는 $O(h)$다.

회전할 때 `size`가 바뀌는 노드는 $x$와 $y$뿐이라 이 정보를 유지하는 비용도 상수다. 오른쪽 회전 뒤에는 아래로 내려간 $y$를 먼저 다시 계산하고 $x$를 나중에 계산한다. 순서를 바꾸면 $x$가 $y$의 옛 크기를 더한다.

Java의 `TreeMap`은 레드-블랙 트리다. 높이를 알려 주는 메서드는 없지만, 비교 횟수를 세는 비교자를 넣고 모든 키를 한 번씩 찾으면 최댓값이 곧 높이다. 아래 예제는 정렬된 키를 균형 없는 BST와 `TreeMap`에 똑같이 넣어 비교한다.

```java
import java.util.NavigableMap;
import java.util.TreeMap;

class Main {
    /** 균형을 맞추지 않는 BST. 높이는 가장 긴 경로의 노드 수다. */
    static final class PlainBst {
        private static final class Node {
            final int key;
            Node left;
            Node right;
            Node(int key) { this.key = key; }
        }

        private Node root;
        private int height;

        void insert(int key) {
            Node fresh = new Node(key);
            Node parent = null;
            Node cur = root;
            int depth = 1;
            while (cur != null) {
                parent = cur;
                cur = key < cur.key ? cur.left : cur.right;
                depth++;
            }
            if (parent == null) {
                root = fresh;
            } else if (key < parent.key) {
                parent.left = fresh;
            } else {
                parent.right = fresh;
            }
            height = Math.max(height, depth);
        }
    }

    private static long compares = 0;

    public static void main(String[] args) {
        int n = 10_000;
        PlainBst bst = new PlainBst();
        TreeMap<Integer, String> tree = new TreeMap<Integer, String>((a, b) -> {
            compares++;
            return Integer.compare(a, b);
        });
        for (int i = 0; i < n; i++) {
            int step = i * 10;                 // 정렬된 순서로 들어오는 키
            bst.insert(step);
            tree.put(step, "ckpt-" + step);
        }

        long worst = 0;
        for (int step : tree.keySet()) {
            compares = 0;
            tree.get(step);
            worst = Math.max(worst, compares);
        }
        int bound = (int) Math.floor(2 * Math.log(n + 1.0) / Math.log(2));

        System.out.printf("정렬 삽입한 키 수: %d%n", n);
        System.out.printf("균형 없는 BST의 높이: %d%n", bst.height);
        System.out.printf("TreeMap 탐색의 최대 비교 횟수: %d%n", worst);
        System.out.printf("레드-블랙 높이 상한: %d%n", bound);
        System.out.printf("floorKey(12345): %s%n", tree.floorKey(12_345));
        System.out.printf("floorKey(-1): %s%n", tree.floorKey(-1));
        NavigableMap<Integer, String> range = tree.subMap(12_300, true, 12_340, false);
        System.out.printf("subMap [12300, 12340): %s%n", range.keySet());
    }
}
```

```text
정렬 삽입한 키 수: 10000
균형 없는 BST의 높이: 10000
TreeMap 탐색의 최대 비교 횟수: 24
레드-블랙 높이 상한: 26
floorKey(12345): 12340
floorKey(-1): null
subMap [12300, 12340): [12300, 12310, 12320, 12330]
```

균형 없는 BST의 높이는 키 수와 같고, `TreeMap`의 최대 비교 횟수는 상한을 넘지 않는다. `floorKey`는 조건에 맞는 키가 없으면 `null`을 돌려주므로 결과를 바로 `int`로 받으면 예외가 날 수 있다. `subMap`은 복사본이 아니라 원래 맵의 구간을 보여 주는 뷰다. OpenJDK 21의 `TreeMap`은 노드에 서브트리 크기를 두지 않으므로, 구간에 든 키의 개수를 얻으려면 항목을 하나씩 세어야 한다.

## 트라이는 접두사를 한 번만 저장한다

키가 문자열이면 비교 한 번도 상수 시간이 아니다. 길이 $m$인 문자열을 균형 트리에서 찾으면 비교마다 최대 $m$글자를 보므로 최악 $O(m\log n)$이다.

트라이(trie)는 간선마다 기호 하나를 붙이고, 루트에서 노드까지의 경로가 접두사 하나를 뜻하게 만든 트리다. 키는 노드 안에 저장되지 않고 경로로 나타난다. 자식을 상수 시간에 고를 수 있다면 탐색은 기호마다 한 칸씩 내려가 $O(m)$이고, 저장된 키의 수 $n$과 무관하다. 기호는 문자, 바이트, 토큰 ID 가운데 무엇이든 된다.

키 `low`, `lower`, `lowest`, `new`를 넣은 트라이는 다음과 같다. `*`는 등록된 키가 끝나는 노드다.

```text
(루트)
 ├─ l ─ o ─ w* ─ e ─┬─ r*
 │                  └─ s ─ t*
 └─ n ─ e ─ w*
```

네 키의 글자 수를 더하면 17이지만 루트를 뺀 노드는 10개다. 노드 하나가 서로 다른 접두사 하나에 대응하므로, 노드 수는 서로 다른 접두사의 수와 같다. 이 대응 때문에 트라이의 모양은 삽입 순서와 무관하며, 회전으로 고칠 대상도 없다.

끝 표시는 생략할 수 없다. `lowe`까지 내려갈 수 있다고 해서 `lowe`가 등록된 키인 것은 아니다. 그래서 "최장 접두사"도 두 가지로 나뉜다.

- 입력과 트리의 경로가 겹치는 가장 긴 길이. 따라간 간선 수로 정해진다.
- 입력의 접두사이면서 등록된 키인 것 가운데 가장 긴 것. 내려가며 마지막으로 만난 끝 표시로 정해진다.

어휘에서 토큰을 찾을 때는 두 번째가 필요하고, KV 캐시를 찾을 때는 첫 번째가 필요하다. 다음 예제는 둘을 함께 출력한다.

```c
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

enum { SIGMA = 26 };                /* 영문 소문자 키만 다룬다 */
struct node {
    struct node *child[SIGMA];
    bool terminal;                  /* 등록된 키가 여기서 끝나는가 */
};
static size_t live_nodes = 0, key_letters = 0;

static struct node *node_new(void) {
    struct node *n = calloc(1, sizeof *n);
    if (n == NULL) {
        perror("calloc");
        exit(EXIT_FAILURE);
    }
    live_nodes++;
    return n;
}

static void trie_insert(struct node *cur, const char *key) {
    for (; *key != '\0'; key++) {
        struct node **slot = &cur->child[*key - 'a'];
        if (*slot == NULL)
            *slot = node_new();
        cur = *slot;
        key_letters++;
    }
    cur->terminal = true;
}

/* text의 접두사인 등록 키 중 가장 긴 길이. *depth에는 따라간 간선 수 */
static size_t longest_key(const struct node *cur, const char *text, size_t *depth) {
    size_t best = 0, i = 0;
    while (text[i] != '\0' && (cur = cur->child[text[i] - 'a']) != NULL) {
        i++;
        if (cur->terminal)
            best = i;
    }
    *depth = i;
    return best;
}

static void trie_free(struct node *n) {
    for (int c = 0; c < SIGMA; c++)
        if (n->child[c] != NULL)
            trie_free(n->child[c]); /* 자식을 먼저 해제한다 */
    free(n);
    live_nodes--;
}

int main(void) {
    const char *keys[] = {"low", "lower", "lowest", "new"};
    const char *texts[] = {"lowers", "lowes", "newer", "wide"};
    struct node *root = node_new();
    for (size_t i = 0; i < sizeof keys / sizeof keys[0]; i++)
        trie_insert(root, keys[i]);
    printf("키 글자 합 %zu, 루트를 뺀 노드 %zu\n", key_letters, live_nodes - 1);
    printf("노드 하나의 크기 %zu B\n", sizeof(struct node));
    for (size_t i = 0; i < sizeof texts / sizeof texts[0]; i++) {
        size_t depth = 0, len = longest_key(root, texts[i], &depth);
        printf("%s: 따라간 간선 %zu, 최장 등록 키 \"%.*s\"\n",
               texts[i], depth, (int)len, texts[i]);
    }
    trie_free(root);
    printf("해제 뒤 남은 노드 %zu\n", live_nodes);
    return 0;
}
```

```text
키 글자 합 17, 루트를 뺀 노드 10
노드 하나의 크기 216 B
lowers: 따라간 간선 5, 최장 등록 키 "lower"
lowes: 따라간 간선 5, 최장 등록 키 "low"
newer: 따라간 간선 3, 최장 등록 키 "new"
wide: 따라간 간선 0, 최장 등록 키 ""
해제 뒤 남은 노드 0
```

`lowes`에서는 두 길이가 갈라진다. 간선은 `s`까지 따라가지만 마지막 끝 표시는 `low`에 있다. 해제는 후위 순회로 한다. 부모를 먼저 `free`하면 자식 포인터를 읽을 수 없어 누수가 생기거나, 해제된 메모리를 읽는 정의되지 않은 동작이 된다. 재귀 깊이는 키 길이에 비례하므로 수만 토큰짜리 키를 다루는 트라이라면 명시적 스택을 쓰는 편이 안전하다.

접두사를 공유한다고 메모리가 늘 줄어들지는 않는다. x86-64에서 이 노드는 포인터 26개와 끝 표시, 정렬용 여백을 더해 216 B다. 노드 11개면 2,376 B인데, 네 문자열을 그대로 두면 종료 문자까지 21 B다. 어휘가 50,000개인 토큰 트라이에서 자식 배열을 쓴다고 가정하면 노드 하나가 400 KB가 된다. 기호 종류가 많고 자식이 적으면 배열 대신 해시 테이블이나 정렬된 작은 배열로 자식을 저장한다.

## 래딕스 트리와 간선 분할

긴 키를 넣은 트라이에는 자식이 하나뿐인 노드가 줄지어 생긴다. 래딕스 트리(radix tree)는 갈라지지도 않고 키가 끝나지도 않는 노드를 없애고, 간선 하나에 기호열을 통째로 붙인다. 한 갈래로 이어지는 구간을 건너뛰는 이 발상은 Morrison의 PATRICIA로 거슬러 올라간다.

남는 노드는 갈림길이거나 키의 끝이다. 서로 다른 키가 $n$개면 잎 $L$은 $n$개 이하이고, 자식이 둘 이상인 노드는 $L-1$개 이하다. 자식이 하나인 노드는 루트를 빼면 모두 키의 끝이다. 따라서 루트를 뺀 노드는 $2n-1$개 이하로, 키의 길이와 무관하다.

삽입은 현재 노드에서 남은 키의 첫 기호로 자식을 고르는 일로 시작한다. 형제 간선의 첫 기호는 서로 다르므로 후보는 많아야 하나다. 그 간선의 라벨과 남은 키가 앞에서부터 $m$기호 겹친다고 하면 경우는 셋이다.

| 상황 | 처리 |
|---|---|
| 첫 기호가 맞는 자식이 없다 | 남은 키 전체를 라벨로 하는 잎을 붙인다 |
| $m$이 라벨 길이와 같다 | 자식으로 내려가 나머지 키로 반복한다 |
| $m$이 라벨 길이보다 짧다 | 간선을 $m$ 위치에서 분할한다 |

분할은 앞의 $m$기호를 라벨로 갖는 중간 노드를 만들고, 기존 자식을 그 아래로 옮기며 라벨을 나머지로 줄이는 연산이다.

```text
PQRSAB가 있는 트리에 PQRSCD 삽입, m = 4

이전
  PQRSAB

분할
  PQRS ─── AB

나머지 삽입
  PQRS ─┬─ AB
        └─ CD
```

기존 서브트리는 통째로 매달려 있으므로 그 아래는 건드리지 않는다. 분할 직후 남은 키의 첫 기호는 기존 라벨과 다르므로 다음 단계에서는 잎을 붙이고 끝난다. 삽입 한 번에 분할은 많아야 한 번, 새 노드는 많아야 두 개다. 기호 비교는 $O(m)$으로 트라이와 같지만 따라가는 포인터의 수가 줄어든다.

다음 예제는 토큰열을 넣으면서 이미 있던 접두사의 길이, 곧 재사용할 수 있는 토큰 수를 센다. 이 값은 경로가 겹친 길이만으로 정해지므로 노드에 끝 표시를 두지 않았다. 어떤 토큰열이 등록된 키인지까지 답하려면 트라이처럼 삽입이 끝난 노드에 끝 표시를 남겨야 한다.

```python
class Node:
    def __init__(self, label=()):
        self.label = label      # 부모에서 이 노드로 오는 간선의 토큰열
        self.children = {}      # 자식 라벨의 첫 토큰 -> 자식


def match_len(label, tokens, pos):
    limit = min(len(label), len(tokens) - pos)
    for i in range(limit):
        if label[i] != tokens[pos + i]:
            return i
    return limit


def insert(root, tokens):
    """토큰열을 넣고 (재사용 토큰 수, 분할 횟수)를 돌려준다."""
    node, pos, splits = root, 0, 0
    while pos < len(tokens):
        child = node.children.get(tokens[pos])
        if child is None:
            node.children[tokens[pos]] = Node(tokens[pos:])
            break
        m = match_len(child.label, tokens, pos)
        if m < len(child.label):                    # 간선 중간에서 갈라진다
            mid = Node(child.label[:m])
            child.label = child.label[m:]
            mid.children[child.label[0]] = child
            node.children[mid.label[0]] = mid
            child, splits = mid, splits + 1
        node, pos = child, pos + m
    return pos, splits


def walk(node):
    for child in node.children.values():
        yield child
        yield from walk(child)


system = tuple(range(100, 108))                     # 공유 시스템 프롬프트
requests = [
    ("A 첫 질문", system + (1, 2, 3, 4)),
    ("B 비슷한 질문", system + (1, 2, 5)),
    ("C 다른 질문", system + (9, 9)),
    ("D A의 다음 턴", system + (1, 2, 3, 4, 6, 7)),
    ("E 무관한 요청", (200, 201)),
]
root, computed = Node(), 0
for name, tokens in requests:
    reused, splits = insert(root, tokens)
    computed += len(tokens) - reused
    print(f"{name}: 길이 {len(tokens)}, 재사용 {reused}, 분할 {splits}")

prefixes = {t[:i] for _, t in requests for i in range(1, len(t) + 1)}
nodes = list(walk(root))
print(f"새로 계산한 토큰 합: {computed}")
print(f"간선 라벨 길이 합: {sum(len(n.label) for n in nodes)}")
print(f"트라이라면 필요한 노드(루트 제외): {len(prefixes)}")
print(f"래딕스 트리의 노드(루트 제외): {len(nodes)}")
```

```text
A 첫 질문: 길이 12, 재사용 0, 분할 0
B 비슷한 질문: 길이 11, 재사용 10, 분할 1
C 다른 질문: 길이 10, 재사용 8, 분할 1
D A의 다음 턴: 길이 14, 재사용 12, 분할 0
E 무관한 요청: 길이 2, 재사용 0, 분할 0
새로 계산한 토큰 합: 19
간선 라벨 길이 합: 19
트라이라면 필요한 노드(루트 제외): 19
래딕스 트리의 노드(루트 제외): 7
```

새로 계산한 토큰의 합, 간선 라벨 길이의 합, 트라이의 노드 수는 모두 같다. 셋 다 서로 다른 접두사의 수이기 때문이다. 래딕스 트리가 트라이보다 줄이는 것은 노드와 포인터의 수다. 토큰마다 붙는 KV 텐서의 총량은 두 구조에서 같다.

## RadixAttention의 최장 접두사 재사용과 LRU 제거

KV 캐시의 한 위치는 그 앞의 모든 토큰에 의존한다. 그래서 중간 토큰이 우연히 같아도 재사용할 수 없고, 처음부터 이어서 일치하는 접두사만 재사용한다. 이 조건이 트리의 경로와 맞는다. RadixAttention은 요청이 끝난 뒤에도 프롬프트와 생성 결과의 KV 캐시를 래딕스 트리에 남긴다. 새 요청이 오면 루트부터 맞춰 가고, 일치가 간선 중간에서 끝나면 노드를 쪼갠다. KV 텐서를 토큰 하나 크기의 페이지로 저장하므로 어느 토큰 위치에서 갈라져도 공유할 수 있다.

메모리가 부족하면 가장 오래 쓰지 않은(least recently used, LRU) 잎부터 제거한다. 잎만 고르는 이유는 두 가지다. 조상을 지우면 그 아래 KV는 루트에서 이어지는 일치 경로를 잃어 쓸 수 없다. 또 요청이 노드를 쓸 때는 루트부터 그 노드까지의 경로를 모두 쓰므로, 부모의 마지막 사용 시각은 자식보다 이르지 않다. 가장 오래된 노드를 찾으면 잎 가운데 하나가 언제나 후보가 된다.

용량이 10토큰인 캐시로 요청 다섯 개를 순서대로 처리해 보자. 글자 하나가 토큰 하나이고, `@` 뒤는 마지막으로 쓴 요청 번호다. 출력 토큰은 없다고 둔다.

```text
요청 1  PQRSAB    재사용 0, 계산 6, 제거 없음, 사용 6
        PQRSAB@1

요청 2  PQRSCD    재사용 4, 계산 2, 제거 없음, 사용 8
        PQRS@2 ─┬─ AB@1
                └─ CD@2

요청 3  PQRSABE   재사용 6, 계산 1, 제거 없음, 사용 9
        PQRS@3 ─┬─ AB@3 ─ E@3
                └─ CD@2

요청 4  XYZ       재사용 0, 계산 3, 제거 CD, 사용 10
        PQRS@3 ─ AB@3 ─ E@3
        XYZ@4

요청 5  PQRSCD    재사용 4, 계산 2, 제거 E 다음 AB, 사용 9
        PQRS@5 ─ CD@5
        XYZ@4
```

요청 4에는 3토큰이 필요한데 빈자리는 1이다. 잎은 `E@3`과 `CD@2`이므로 더 오래된 `CD`를 지운다. 요청 5는 방금 지운 `CD`를 다시 계산해야 한다. 빈자리가 0이라 `E`를 지우지만 1토큰밖에 생기지 않는다. 이때 `AB`가 잎이 되고, `AB@3`은 `XYZ@4`보다 오래되었으므로 이어서 제거된다. `PQRS`는 요청 5가 쓰는 중이라 제거 대상이 아니다. SGLang은 노드마다 참조 카운터를 두고 값이 0인 노드만 제거한다.

프롬프트 토큰 28개 중 14개를 재사용했으므로 적중률은 50%다. 서로 다른 접두사는 12개이므로 어떤 순서로도 12토큰은 계산해야 하고, 적중률의 상한은 16/28, 약 57.1%다. 차이인 2토큰은 `CD`를 지웠다가 다시 계산한 비용이다. 같은 용량에서 1, 3, 2, 5, 4 순으로 처리하면 계산량이 12가 되어 상한에 닿는다. 이는 트리를 깊이 우선으로 방문하는 순서다. 캐시가 가장 긴 요청 이상일 때 이 순서가 최적이라는 증명과, 긴 접두사부터 처리하는 스케줄링은 [SGLang 리뷰](/posts/sglang-efficient-execution-of-structured-languag/)에서 다룬다.

프롬프트 전체가 일치해도 계산이 0이 되지는 않는다. KV 캐시에는 다음 토큰의 로짓이 없으므로, 로짓을 따로 저장하지 않았다면 마지막 토큰은 다시 모델에 넣어야 한다. 위 추적은 재사용할 수 있는 KV 토큰의 수만 센 것이다.

트리를 관리하는 비용은 아끼는 비용보다 훨씬 작다. 층 32개, KV 헤드 8개, 헤드 차원 128, 원소당 2 B인 모델을 가정하면 토큰 하나의 KV는 $2\times32\times8\times128\times2$ = 131,072 B, 곧 128 KiB다. 접두사 1,000토큰이면 125 MiB의 텐서를 다시 계산하지 않게 되는데, 그 대가는 토큰 ID 1,000개를 비교하는 일이다. 논문의 ShareGPT 실험에서는 재사용 기회가 없는 요청 100개를 처리한 74.3초 중 트리 관리에 0.2초가 들었다.

제거할 잎은 마지막 사용 시각을 키로 하는 최소 힙으로 고를 수 있다. 잎을 꺼낸 뒤 부모가 잎이 되면 부모를 힙에 넣는다. 힙의 동작은 [힙과 top-k 선택](/posts/cs-heap-topk/)에서 설명한다.

## k-d 트리와 차원 문제

좌표가 여러 개인 점에는 하나의 크기 순서가 없다. k-d 트리는 층마다 축을 바꾸어 가며 BST의 규칙을 적용한다. 깊이 0에서는 x좌표의 중앙값으로, 깊이 1에서는 y좌표의 중앙값으로 나누는 식이다. 중앙값으로 나누면 양쪽의 점 수가 많아야 하나 차이 나므로 높이는 $O(\log n)$이다.

최근접 탐색은 질의점이 속한 쪽으로 먼저 내려가고, 돌아오면서 반대쪽도 볼지 정한다. 분할 평면 너머의 어떤 점도 평면보다 가까울 수 없으므로, 평면까지의 거리가 지금까지의 최소 거리 이상이면 반대쪽을 통째로 건너뛴다.

```text
점 (2,3) (5,4) (9,6) (4,7) (8,1) (7,2), 질의 (9,2)

x로 분할             (7,2)
                    /     \
y로 분할        (5,4)      (9,6)
               /    \      /
           (2,3)  (4,7)  (8,1)

방문 (7,2)  거리² 4    최소 4   오른쪽으로
방문 (9,6)  거리² 16   최소 4   아래쪽으로
방문 (8,1)  거리² 2    최소 2
복귀 (7,2)  평면까지 거리² (9-7)² = 4 >= 2, 왼쪽 점 3개를 건너뜀
```

여섯 점 중 셋만 보고 답 (8,1)을 확정했다. 이 가지치기는 차원이 커지면 힘을 잃는다. 단위 정육면체에 점이 고르게 퍼져 있다고 가정하고, 부피의 1%를 담는 작은 정육면체의 한 변을 구하면 $0.01^{1/d}$이다.

| 차원 $d$ | 부피 1%를 담는 한 변 |
|---:|---:|
| 2 | 0.100 |
| 10 | 0.631 |
| 100 | 0.955 |
| 768 | 0.994 |

768차원에서는 이웃 1%를 담으려 해도 축마다 전체 범위의 99.4%를 덮어야 한다. 가지치기 조건으로도 같은 결론이 나온다. 평면까지의 거리는 좌표 하나의 차이라 1을 넘지 못한다. 반면 두 점의 거리 제곱은 좌표 $d$개의 차이 제곱을 더한 값이고, 좌표가 독립 균등이면 기대값이 $d/6$이다. $d=768$이면 128이므로 전형적인 거리는 11.3쯤이다. 최근접 점까지의 거리도 1보다 크다면 건너뛸 수 있는 가지가 하나도 없어, 모든 점을 보는 데 트리 순회 비용까지 더해진다.

축의 수도 문제다. 점이 1,000,000개면 경로가 20층이므로 768개 축 가운데 한 경로에서 쓰는 축은 많아야 20개다. 실제 임베딩은 좌표가 서로 얽혀 있어 균등 분포보다 사정이 나을 수 있지만, 고차원 벡터 검색은 정확도를 일부 포기하는 [근사 최근접 탐색](/posts/cs-ann-search/)을 주로 쓴다.

## BPE 병합과 우선순위 큐

BPE(byte pair encoding) 토크나이저는 학습 때 자주 나온 인접 쌍을 하나씩 합쳐 병합 목록을 만든다. 인코딩할 때는 현재 인접한 쌍 가운데 가장 먼저 학습된 병합, 곧 순위가 가장 낮은 쌍을 골라 합치는 일을 반복한다.

기호 $N$개에서 병합 한 번은 기호를 하나 줄이므로 병합은 최대 $N-1$번이다. 매번 모든 쌍을 훑으면 끝까지 합쳐질 때 $(N-1)+(N-2)+\cdots+1 = N(N-1)/2$쌍을 본다. $N=1{,}000$이면 499,500쌍이다.

병합 한 번이 바꾸는 것은 양옆의 쌍뿐이다. 이웃을 이중 연결 리스트로 잇고, 인접 쌍 가운데 병합 목록에 있는 것을 (순위, 위치)를 키로 하는 최소 힙에 넣는다. 처음 후보는 최대 $N-1$개이고 병합마다 최대 두 개가 더해진다. 힙에 넣는 횟수는 $3(N-1)$ 이하이고 $N=1{,}000$이면 2,997번 이하다. 각 연산이 $O(\log N)$이므로 전체는 $O(N\log N)$이다. 순위는 해시 테이블에서 평균 상수 시간에 찾는다고 본다.

[BPE 리뷰](/posts/neural-machine-translation-of-rare-words-with-su/)의 병합 목록 네 개로 `lower·`를 처리하면 힙은 다음과 같이 변한다. `·`는 단어 끝 기호이고, 순위와 위치는 0부터 센다.

```text
순위  0: r ·    1: l o    2: lo w    3: e r·

기호열            꺼낸 후보       새 후보        남은 힙 (순위, 위치)
l o w e r ·       -               -              (0,4) (1,0)
l o w e r·        (0,4) r ·       (3,3) e r·     (1,0) (3,3)
lo w e r·         (1,0) l o       (2,0) lo w     (2,0) (3,3)
low e r·          (2,0) lo w      없음           (3,3)
low er·           (3,3) e r·      없음           빈 힙
```

병합이 일어나면 힙에 남아 있던 옆 후보가 무효가 될 수 있다. 병합 목록이 `b c`(순위 0), `a b`(순위 1)일 때 `abc`를 처리하면 `bc`가 먼저 합쳐지고 `a b` 후보는 힙에 남는다. 힙 가운데에서 이를 찾아 지우는 대신, 꺼낼 때 그 위치의 두 기호가 후보를 넣을 때와 같은지 확인하고 다르면 버린다. 이 확인을 빼면 존재하지 않는 병합이 적용된다.

같은 예는 트라이의 최장 일치와 BPE가 다른 알고리즘임도 보여 준다. 어휘 `a, b, c, ab, bc`에서 왼쪽부터 가장 긴 키를 고르면 `ab|c`가 되지만 BPE의 결과는 `a|bc`다. BPE 어휘를 트라이에 넣고 최장 일치로 자르면 학습할 때와 다른 토큰열이 나올 수 있다.

## 자료구조를 고를 때 갈리는 지점

해시 테이블의 평균 $O(1)$과 균형 트리의 최악 $O(\log n)$은 같은 일을 두고 비교한 값이 아니다. 해시 테이블은 정확히 같은 키를 찾는 연산에 맞고, floor, 범위, 순위 질의는 순서가 필요하다. 정확한 탐색만 필요하다면 [해시 테이블](/posts/cs-hash-table/)이 먼저 검토할 대상이다.

접두사 질의에 꼭 트라이가 필요한 것도 아니다. 사전순으로 정렬하면 접두사 `p`로 시작하는 키는 연속한 구간에 모인다. 또 질의와 가장 길게 겹치는 키는 질의가 들어갈 자리의 바로 앞이나 바로 뒤에 있다. 정렬된 맵으로도 $O(m\log n)$에 최장 공통 접두사를 구할 수 있다. 래딕스 트리의 이점은 공유 구간이 노드 하나로 드러나, KV 텐서와 참조 카운터와 사용 시각을 구간 단위로 붙일 수 있다는 데 있다.

래딕스 트리 대신 토큰을 고정 크기 블록으로 묶고, 처음부터 그 블록까지의 내용을 반영한 해시를 키로 쓰는 설계도 가능하다. 구조는 단순해지지만 재사용이 블록 경계에서만 끝난다. 블록이 16토큰이면 100토큰이 일치해도 96토큰만 재사용한다. 토큰 단위로 분할하는 트리에는 이 손실이 없다.

비교 횟수가 실행 시간을 그대로 정하지도 않는다. 포인터로 이어진 이진 트리는 노드가 메모리 곳곳에 흩어져 한 층 내려갈 때마다 캐시 미스가 날 수 있다. 그 비용은 [메모리 계층과 지역성](/posts/cs-memory-hierarchy/)에서 다룬다. 디스크 위의 인덱스는 노드 하나에 키를 많이 담아 높이를 낮춘 [B+Tree](/posts/cs-storage-index/)를 쓴다. 반대로 데이터가 작거나 삽입이 드물면 정렬된 배열이 나을 수 있다. CPython 표준 라이브러리에는 균형 트리가 없고 `bisect`와 리스트를 쓰는데, 탐색은 $O(\log n)$이지만 중간 삽입은 뒤 원소를 밀어야 해서 $O(n)$이다.

## 트리와 트라이가 쓰이는 리뷰

- [SGLang](/posts/sglang-efficient-execution-of-structured-languag/): 토큰열에서 KV 텐서로 가는 매핑을 래딕스 트리로 관리하고, 참조 카운터가 0인 잎부터 LRU 순서로 제거한다.
- [Neural Machine Translation of Rare Words with Subword Units](/posts/neural-machine-translation-of-rare-words-with-su/): 가장 잦은 인접 쌍을 반복해서 합치는 BPE를 정의하며, 실제 구현에서는 쌍을 색인하고 자료구조를 점진적으로 갱신한다.
- [SentencePiece](/posts/sentencepiece-a-simple-and-language-independent/): 문장 전체를 한 번에 나눌 때 병합 기호를 이진 힙으로 관리해 BPE 분할을 $O(N^2)$에서 $O(N\log N)$으로 낮춘다.
- [Multiresolution Tree Networks](/posts/multiresolution-tree-networks-for-3d-point-cloud/): k-d 트리를 탐색이 아니라 정렬에 쓴다. 잎의 순서로 3D 점을 1D 리스트에 늘어놓아 컨볼루션과 풀링을 적용한다.

## 참고문헌

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest 외, *Introduction to Algorithms*, 4판, MIT Press. <https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/>
- Donald R. Morrison, *PATRICIA—Practical Algorithm To Retrieve Information Coded in Alphanumeric*, Journal of the ACM 1968. <https://doi.org/10.1145/321479.321481>
- Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie 외, *SGLang: Efficient Execution of Structured Language Model Programs*, arXiv 2023. <https://arxiv.org/abs/2312.07104>
- Rico Sennrich, Barry Haddow, Alexandra Birch, *Neural Machine Translation of Rare Words with Subword Units*, arXiv 2015. <https://arxiv.org/abs/1508.07909>
