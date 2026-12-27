---
title: "힙과 top-k 선택"
date: 2026-12-28 05:15:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, heap, top-k, quickselect, sampling, algorithms]
description: "힙이 배열 위에서 동작하는 방식과 바닥부터 만들기가 O(n)인 이유를 유도하고, 크기 k 힙·quickselect·정렬을 비교해 top-k 샘플링과 분산 검색의 결과 병합에 연결한다."
permalink: /posts/cs-heap-topk/
math: true
---

생성 모델은 토큰 하나를 고를 때마다 모든 후보의 로짓을 계산하고, top-k 샘플링은 그중 상위 k개만 남긴다. 같은 top-k라도 k에 따라 알맞은 계산 방법이 달라진다. [Lumina-mGPT](/posts/lumina-mgpt-illuminate-flexible-photorealistic-t/)는 텍스트에서 top-k가 5여도 잘 동작했고, 이미지 코드를 예측할 때는 2,000을 기준 설정으로 썼다. 이미지 코드북의 크기는 8,192다. 5개를 고르려고 전체를 정렬하면 대부분의 비교가 낭비지만, 2,000개를 고를 때는 계산이 달라진다.

벡터 검색에서도 같은 문제가 나온다. 여러 샤드가 각자 가까운 벡터를 찾아 보내면, 조정 서버는 그 목록들에서 전체 상위 k개를 다시 고른다. 두 장면 모두 전체 순서가 아니라 순서의 일부만 필요하다. 힙과 선택 알고리즘은 필요한 만큼만 순서를 알아내어 정렬보다 적은 일을 한다.

## 배열 위의 힙: 부모와 자식 사이에만 있는 순서

**최소 힙(min-heap)**은 모든 부모의 값이 자식의 값보다 작거나 같은 완전 이진 트리다. 완전 이진 트리는 마지막 층을 뺀 모든 층이 차 있고, 마지막 층은 왼쪽부터 채워진 트리를 말한다. 부등호를 뒤집으면 최대 힙이 된다. 이 글에서는 최소 힙을 기준으로 설명한다.

힙 성질이 보장하는 것은 루트에서 리프로 내려가는 경로 위의 순서뿐이다. 따라서 루트는 전체 최솟값이다. 형제 사이나 서로 다른 부분 트리 사이의 순서는 정해지지 않는다. 힙은 이렇게 약한 순서만 유지하므로 정렬된 배열보다 싸게 고칠 수 있다.

빈칸 없이 왼쪽부터 채우는 모양이라 포인터 없이 배열에 층 순서로 넣을 수 있다.

```text
        1              인덱스  0  1  2  3  4  5  6
      /   \            값      1  2  3  5  4  7  6
     2     3
    / \   / \
   5   4 7   6
```

깊이 $d$인 층은 인덱스 $2^d-1$에서 시작한다. 이 층의 $j$번째 노드는 $i=2^d-1+j$에 있고, 왼쪽 자식은 다음 층의 $2j$번째 노드다.

$$
(2^{d+1}-1)+2j = 2(2^d-1+j)+1 = 2i+1
$$

그래서 자식은 $2i+1$과 $2i+2$, 부모는 $\lfloor (i-1)/2\rfloor$에 있다. 원소가 $n$개일 때 트리의 높이는 $\lfloor\log_2 n\rfloor$이고, 인덱스 $\lfloor n/2\rfloor$부터 끝까지는 자식이 없는 리프다.

### 한 경로만 고치는 sift-up과 sift-down

값을 넣을 때는 배열 끝에 붙인 뒤 부모보다 작으면 자리를 바꾸며 올라간다. 이 동작이 sift-up이다. 부모와 자리를 바꿔도 다른 쪽 자식과의 관계는 깨지지 않는다. 그 자식은 원래 부모보다 작지 않았고, 새로 올라온 값은 원래 부모보다 더 작기 때문이다.

최솟값을 꺼낼 때는 루트를 빼고 배열의 마지막 값을 루트로 옮긴 다음, 두 자식 중 작은 쪽과 바꾸며 내려간다. 이 동작이 sift-down이다. 큰 쪽을 올리면 그 값이 더 작은 형제의 부모가 되므로 힙 성질이 깨진다.

위 배열에서 최솟값 1을 꺼내고 다시 1을 넣는 과정은 다음과 같다.

| 동작 | 배열 |
|---|---|
| 1을 꺼내고 마지막 값 6을 루트로 이동 | `[6, 2, 3, 5, 4, 7]` |
| 6과 작은 자식 2를 교환 | `[2, 6, 3, 5, 4, 7]` |
| 6과 작은 자식 4를 교환 | `[2, 4, 3, 5, 6, 7]` |
| 1을 끝에 추가 | `[2, 4, 3, 5, 6, 7, 1]` |
| 1과 부모 3을 교환 | `[2, 4, 1, 5, 6, 7, 3]` |
| 1과 부모 2를 교환 | `[1, 4, 2, 5, 6, 7, 3]` |

두 동작 모두 한 경로만 지나므로 교환은 최대 $\lfloor\log_2 n\rfloor$번이다. 비교는 sift-up이 층마다 한 번, sift-down이 층마다 최대 두 번이다. sift-down은 자식끼리 한 번, 작은 자식과 내려가는 값을 한 번 비교한다. 최악의 경우 삽입과 꺼내기는 $O(\log n)$, 최솟값 읽기는 $O(1)$이다. 점근 표기와 최악·기대 비용의 구분은 [복잡도와 분할 상환 분석](/posts/cs-complexity/)에서 다룬다.

## 바닥부터 만들면 O(n)에 끝나는 이유

값 $n$개로 힙을 만드는 가장 단순한 방법은 하나씩 삽입하는 것이다. 이때 최악의 교환 횟수는 모든 노드의 깊이를 더한 값이다. 노드의 절반가량이 가장 깊은 층 근처에 있으므로 합은 $\Theta(n\log n)$이 된다.

Floyd의 방법은 배열을 그대로 둔 채 마지막 내부 노드 $\lfloor n/2\rfloor-1$부터 루트까지 거꾸로 sift-down을 한다. 인덱스 $i$를 처리할 때 두 자식의 부분 트리는 이미 힙이므로, sift-down 한 번이면 $i$를 루트로 하는 부분 트리도 힙이 된다. `[7, 4, 6, 5, 2, 3, 1]`을 따라가면 다음과 같다.

| 처리한 인덱스 | 내려가는 값 | 처리 후 배열 | 교환 횟수 |
|---:|---:|---|---:|
| 2 | 6 | `[7, 4, 1, 5, 2, 3, 6]` | 1 |
| 1 | 4 | `[7, 2, 1, 5, 4, 3, 6]` | 1 |
| 0 | 7 | `[1, 2, 3, 5, 4, 7, 6]` | 2 |

여기서 노드 하나의 비용은 깊이가 아니라 높이, 즉 자신에서 리프까지 내려갈 수 있는 거리로 제한된다. 높이가 큰 노드는 적고, 절반가량인 리프의 비용은 0이다.

합은 높이가 $h$ 이상인 노드를 세어 구한다. 1부터 센 번호를 $v=i+1$이라 하면 왼쪽 자식의 번호는 $2v$다. 왼쪽으로 $h$번 내려간 자손의 번호는 $2^h v$이고, 이 번호가 $n$ 이하일 때만 그 자손이 존재한다. 마지막 층이 왼쪽부터 차므로 가장 왼쪽 경로의 길이가 노드의 높이다. 따라서 높이가 $h$ 이상인 노드는 정확히 $\lfloor n/2^h\rfloor$개다. 높이가 $H$인 노드는 $h=1,\ldots,H$에서 한 번씩, 모두 $H$번 세어지므로 이 개수를 더하면 높이의 합이 된다.

$$
S(n)=\sum_{h\ge 1}\left\lfloor\frac{n}{2^h}\right\rfloor
< n\sum_{h\ge 1}\frac{1}{2^h}=n
$$

교환은 $n$번 미만이고, 층마다 비교가 최대 두 번이므로 비교는 $2n$번 미만이다. 위 추적에서는 $S(7)=3+1=4$이고 실제 교환도 4번이었다.

두 방법의 차이는 $n=2^{20}-1$에서 분명하다. 이 트리는 모든 층이 차 있고 높이가 19다. 바닥부터 만들 때의 상한은 $n-20=1{,}048{,}555$번이다. 하나씩 삽입할 때의 최악은 깊이의 합인 $18\cdot 2^{20}+2=18{,}874{,}370$번이다.

다음 프로그램은 두 방법의 교환 횟수를 센다. 내림차순 입력에서는 모든 부모가 자손보다 크므로 sift-down이 매번 리프까지 내려가고, 하나씩 삽입할 때는 매번 루트까지 올라간다.

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static size_t swaps;

static void exchange(int *a, size_t i, size_t j) {
    int t = a[i];
    a[i] = a[j];
    a[j] = t;
    swaps++;
}

static void sift_down(int *a, size_t n, size_t i) {
    for (size_t c; (c = 2 * i + 1) < n; i = c) {
        if (c + 1 < n && a[c + 1] < a[c]) c++;
        if (a[i] <= a[c]) return;
        exchange(a, i, c);
    }
}

static void sift_up(int *a, size_t i) {
    for (; i > 0 && a[i] < a[(i - 1) / 2]; i = (i - 1) / 2)
        exchange(a, i, (i - 1) / 2);
}

static int is_heap(const int *a, size_t n) {
    for (size_t i = 1; i < n; i++)
        if (a[i] < a[(i - 1) / 2]) return 0;
    return 1;
}

static void run(const char *label, size_t n, int descending) {
    int *a = malloc(n * sizeof *a);
    int *b = malloc(n * sizeof *b);
    if (a == NULL || b == NULL) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    uint32_t x = 2463534242u;
    for (size_t i = 0; i < n; i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        a[i] = b[i] = descending ? (int)(n - i) : (int)(x >> 1);
    }
    size_t bound = 0;
    for (size_t m = n / 2; m > 0; m /= 2) bound += m;

    swaps = 0;
    for (size_t i = n / 2; i-- > 0;) sift_down(a, n, i);
    size_t bottom_up = swaps;
    swaps = 0;
    for (size_t i = 1; i < n; i++) sift_up(b, i);

    printf("%s n=%zu: 바닥부터 %zu, 상한 %zu, 하나씩 삽입 %zu, 힙 성질 %s\n",
           label, n, bottom_up, bound, swaps,
           is_heap(a, n) && is_heap(b, n) ? "참" : "거짓");
    free(a);
    free(b);
}

int main(void) {
    run("내림차순", 1048575, 1);
    run("내림차순", 1000000, 1);
    run("무작위", 1048575, 0);
    return 0;
}
```

```text
내림차순 n=1048575: 바닥부터 1048555, 상한 1048555, 하나씩 삽입 18874370, 힙 성질 참
내림차순 n=1000000: 바닥부터 999988, 상한 999993, 하나씩 삽입 17951445, 힙 성질 참
무작위 n=1048575: 바닥부터 780324, 상한 1048555, 하나씩 삽입 1343454, 힙 성질 참
```

첫 줄은 모든 층이 찬 트리이므로 바닥부터 만든 교환 횟수가 상한과 같다. 마지막 층이 덜 찬 트리에서는 값이 더 얕은 리프로 내려갈 수 있어 상한 이하라는 것만 보장된다. 무작위 입력은 최악이 아닌 사례이므로, 여기서 하나씩 삽입한 횟수를 $\Theta(n\log n)$ 상한의 근거로 읽으면 안 된다.

힙을 만드는 비용이 $O(n)$이라고 해서 힙 정렬까지 $O(n)$이 되지는 않는다. 비교만으로 서로 다른 값 $n$개를 정렬하려면 $n!$가지 순서를 구별해야 하므로 최악에 적어도 $\log_2(n!)=\Theta(n\log n)$번 비교해야 한다. 만드는 비용이 선형이므로 나머지는 $n$번 꺼내는 과정에서 나온다. 이때 배열의 마지막 값은 루트로 옮겨져 거의 전체 높이를 내려갈 수 있다.

## 크기 k 최소 힙으로 스트림 걸러내기

값 $n$개에서 큰 값 $k$개를 고른다고 하자($1\le k\le n$). 이때는 최소 힙을 쓴다. 새 값이 왔을 때 비교할 상대는 남아 있는 후보 중 가장 약한 값이고, 최소 힙의 루트가 바로 그 값이다.

```text
heap = 처음 k개로 만든 최소 힙
남은 원소 x마다:
    x가 heap[0] 이하이면 버린다
    x가 heap[0]보다 크면 heap[0]을 x로 바꾸고 sift-down
```

힙에는 지금까지 본 값의 상위 $k$개가 항상 들어 있다. $x$가 루트 이하이면 $x$보다 작지 않은 값이 이미 $k$개 있으므로 버려도 된다. $x$가 루트보다 크면 기존 루트보다 작지 않은 값이 루트를 빼고도 $k$개가 되므로 루트를 버려도 된다. `[5, 1, 8, 3, 9, 2, 7]`에서 상위 3개를 고르면 다음과 같다.

| 읽은 값 | 비교 | 힙 배열 |
|---|---|---|
| 5, 1, 8 | 처음 세 값으로 힙 생성 | `[1, 5, 8]` |
| 3 | 1보다 크므로 교체 | `[3, 5, 8]` |
| 9 | 3보다 크므로 교체 | `[5, 9, 8]` |
| 2 | 5 이하이므로 버림 | `[5, 9, 8]` |
| 7 | 5보다 크므로 교체 | `[7, 9, 8]` |

최악은 값이 계속 커지는 스트림이다. 처음 힙을 만드는 데 $O(k)$, 남은 원소를 루트와 한 번씩 비교하는 데 $O(n-k)$가 들고, 매번 교체가 일어나 sift-down에 $O((n-k)\log k)$가 더 든다. 합하면 시간은 $O(n+(n-k)\log k)$다. $k=1$이면 뒤의 항이 사라지고 최댓값을 찾는 선형 탐색이 된다. 추가 메모리는 $O(k)$이고 전체 길이를 미리 알 필요도 없다.

값이 모두 다르고 도착 순서가 균등한 무작위 순열이면 교체는 훨씬 드물다. $i$번째로 온 값이 처음 $i$개 중 상위 $k$개에 들 확률은 $k/i$이므로, 기대 교체 횟수는 다음과 같다.

$$
\sum_{i=k+1}^{n}\frac{k}{i}\approx k\ln\frac{n}{k}
$$

$n=100{,}000$, $k=50$이면 기대 교체는 약 380회다. 힙의 높이가 5이므로 교체 한 번의 비교는 최대 10번이고, 나머지는 원소마다 루트와 한 번씩 하는 비교다. 처음 힙을 만드는 비교 최대 94번까지 더해도 기대 비교 횟수는 약 10만 4천 회 이하다. 반면 최악의 경우에는 교체 단계의 상한만 $99{,}950\times 11=1{,}099{,}450$회다.

이 이득은 $k$가 $n$에 가까워지면 줄어든다. $n=8{,}192$, $k=2{,}000$이면 같은 가정에서 기대 교체가 약 2,820회다. 힙의 높이가 10이므로 교체에 드는 비교만 최대 약 5만 6천 회로, 원소 수의 몇 배가 된다.

## 한쪽만 파고드는 quickselect

모든 값이 메모리에 있다면 Hoare의 FIND에서 이어진 quickselect를 쓸 수 있다. 피벗 하나를 골라 나머지를 피벗보다 큰 쪽과 그렇지 않은 쪽으로 나눈다. 큰 쪽의 개수를 보면 답의 경계가 어느 쪽에 있는지 알 수 있으므로 그쪽만 다시 나눈다. 양쪽을 모두 처리하는 quicksort와 다른 점이다.

앞의 값 7개에서 상위 3개를 고를 때 피벗이 3, 8, 5 순서로 뽑혔다고 하자.

| 남은 값 | 피벗 | 큰 쪽 | 나머지 | 비교 | 판단 |
|---|---:|---|---|---:|---|
| 5, 1, 8, 3, 9, 2, 7 | 3 | 5, 8, 9, 7 | 1, 2 | 6 | 큰 쪽이 4개이므로 그 안에서 3개를 찾음 |
| 5, 8, 9, 7 | 8 | 9 | 5, 7 | 3 | 9와 8을 확정하고 1개를 더 찾음 |
| 5, 7 | 5 | 7 | 없음 | 1 | 7을 확정하고 종료 |

비교는 모두 10번이고 결과는 9, 8, 7이다. 버린 1과 2 사이의 순서는 확인하지 않았다.

값이 모두 다르고 피벗을 균등하게 무작위로 뽑으면 기대 시간은 선형이다. 피벗의 순위가 가운데 절반에 들 확률은 1/2 이상이고, 그때 남는 쪽은 많아야 현재 크기의 3/4이다. 남은 크기가 $(3/4)^j n$ 이하이고 $(3/4)^{j+1}n$보다 큰 구간을 $j$번째 단계라고 하자. 한 단계를 벗어나는 데 필요한 분할은 기대값으로 2번 이하이고, 분할 한 번의 비교는 남은 크기보다 적다.

$$
E[T(n)]\le\sum_{j\ge 0}2n\left(\frac34\right)^j=8n
$$

8은 유도를 간단히 하려고 여유 있게 잡은 상수다. 정확한 기대값은 더 작으며, $k=1$이면 $2n$에 가깝다.

최악의 경우는 이차 시간이다. 가장 큰 값 하나를 찾는데 피벗이 매번 남은 값 중 최솟값이면 크기가 하나씩만 줄어든다.

$$
(n-1)+(n-2)+\cdots+1=\frac{n(n-1)}{2}
$$

첫 원소를 피벗으로 고정하면 오름차순 입력에서 이 일이 일어난다. 무작위 피벗은 특정 입력이 늘 나쁜 결과를 내는 것을 막지만, 최악의 경우 자체를 없애지는 않는다. 중앙값들의 중앙값(median of medians)으로 피벗을 고르면 최악에도 $O(n)$을 보장할 수 있다. 대신 피벗을 고르는 비용 때문에 상수가 커진다.

## 정렬, 힙, 선택을 고르는 기준

| 방법 | 시간 | 추가 메모리 | 결과의 순서 | 맞는 상황 |
|---|---|---|---|---|
| 비교 정렬 후 앞의 k개 | 최악 $O(n\log n)$ | 구현에 따라 다름 | 정렬됨 | 전체 순위도 쓸 때 |
| 크기 k 힙 | 최악 $O(n+(n-k)\log k)$ | $O(k)$ | 정렬 안 됨 | 스트림이거나 k가 작을 때 |
| 전체 힙에서 k번 꺼내기 | 최악 $O(n+k\log n)$ | 제자리면 $O(1)$ | 꺼낸 순서대로 정렬됨 | 몇 개가 필요한지 미리 모를 때 |
| 무작위 피벗 quickselect | 기대 $O(n)$, 최악 $O(n^2)$ | 반복문으로 제자리 분할하면 $O(1)$ | 정렬 안 됨 | 값이 모두 메모리에 있고 k가 클 때 |

힙과 quickselect의 결과를 순위대로 보여 주려면 고른 $k$개를 $O(k\log k)$에 따로 정렬한다. quickselect 후 정렬하면 기대 시간은 $O(n+k\log k)$다.

두 방법의 기대값은 근거가 다르다. 무작위 피벗 quickselect의 기대값은 알고리즘이 스스로 뽑은 난수에서 나오므로 입력 순서와 무관하다. 크기 $k$ 힙의 적은 교체 횟수는 입력이 무작위 순서라는 가정에서 나온다. 점수가 커지는 순서로 저장된 데이터를 그대로 읽으면 이 가정이 깨져 교체가 매번 일어난다.

## top-k와 nucleus 샘플링에 필요한 순서

top-k 샘플링에 필요한 것은 상위 $k$개의 집합이다. 후보들의 확률을 합이 1이 되게 다시 나눈 뒤 하나를 뽑는데, 이때 후보를 나열한 순서는 확률분포를 바꾸지 않는다. 다만 같은 난수라도 나열 순서가 다르면 다른 토큰에 대응할 수 있다. 시드로 출력을 재현하려면 후보의 순서까지 고정해야 한다.

softmax와 양수 온도는 로짓의 대소 관계를 바꾸지 않는다. 그래서 top-k 집합은 softmax 없이 로짓에서 바로 고를 수 있다. 반면 분류기 없는 가이던스는 두 로짓을 섞으므로 순서를 바꿀 수 있고, 가이던스를 적용한 뒤의 로짓에서 top-k를 골라야 한다.

nucleus 샘플링(top-p)은 확률의 합이 $p$ 이상이 되는 가장 작은 집합을 남긴다. 큰 확률부터 더하다가 합이 처음 $p$ 이상이 되면 멈추며, 경계를 넘긴 토큰도 포함한다. 후보 수는 분포에 따라 달라진다. $p=0.8$과 top-3을 비교하면 다음과 같다.

| 확률분포 | nucleus 후보 수 | 후보의 확률 합 | top-3의 확률 합 |
|---|---:|---:|---:|
| 0.90, 0.05, 0.03, 0.01, 0.01 | 1 | 0.90 | 0.98 |
| 0.35, 0.30, 0.20, 0.10, 0.05 | 3 | 0.85 | 0.85 |
| 0.22, 0.21, 0.20, 0.19, 0.18 | 4 | 0.82 | 0.63 |

온도는 확률의 크기를 바꾸므로 top-k 집합과 달리 nucleus 집합을 바꿀 수 있다. 두 필터를 함께 쓸 때는 다시 정규화하는 시점도 결과에 영향을 준다. 표의 둘째 분포에 $p=0.75$를 바로 적용하면 후보가 3개다. top-3으로 자르고 합이 1이 되게 나누면 앞의 두 확률이 약 0.41과 0.35가 되어 후보가 2개로 줄어든다.

nucleus에도 전체 정렬이 꼭 필요하지는 않다. 최대 힙을 $O(n)$에 만들고 $m$개를 꺼내 합이 $p$ 이상이 되면 $O(n+m\log n)$에 끝난다. quickselect를 변형할 수도 있다. 큰 쪽의 개수 대신 확률 합을 구해, 합이 충분하면 큰 쪽으로 가고 모자라면 그 합과 피벗의 확률을 뺀 나머지를 반대쪽에서 찾는다. 서로 다른 확률에 무작위 피벗을 쓰면 이 방법의 기대 시간도 선형이다.

다음 코드는 `<` 호출을 세어 세 가지 top-k 방법을 비교하고, 힙으로 nucleus 후보를 만든다. `heapq`는 최소 힙이므로 nucleus에서는 확률의 부호를 뒤집어 넣는다.

```python
import heapq
import numpy as np


class Item:
    calls = 0

    def __init__(self, key, token):
        self.key, self.token = key, token

    def __lt__(self, other):
        Item.calls += 1
        return self.key < other.key


def counted(func, *args):
    Item.calls = 0
    result = func(*args)
    return {x.token for x in result}, Item.calls


def by_heap(items, k):
    heap = items[:k]
    heapq.heapify(heap)
    for x in items[k:]:
        if heap[0] < x:
            heapq.heapreplace(heap, x)
    return heap


def by_select(items, k, rng):
    picked, pool = [], items[:]
    while len(picked) < k:
        pivot, above, below = pool.pop(rng.integers(len(pool))), [], []
        for x in pool:
            (above if pivot < x else below).append(x)
        if len(picked) + len(above) > k:
            pool = above
        else:
            picked += above + [pivot]
            pool = below
    return picked[:k]  # above만으로 k개가 찼으면 끝의 피벗을 뺀다


def nucleus(probs, p):
    heap = [Item(-q, t) for t, q in enumerate(probs)]
    heapq.heapify(heap)
    picked, mass = [], 0.0
    while mass < p and heap:
        picked.append(heapq.heappop(heap))
        mass -= picked[-1].key
    return picked


V, K, P = 32_000, 50, 0.9
rng = np.random.default_rng(0)
probs = np.exp(rng.normal(0.0, 3.0, V))
probs /= probs.sum()
items = [Item(q, t) for t, q in enumerate(probs.tolist())]
full, n_sort = counted(lambda a, k: sorted(a)[-k:], items, K)
heap, n_heap = counted(by_heap, items, K)
pick, n_pick = counted(by_select, items, K, rng)
order = np.argsort(-probs)
m = int(np.searchsorted(np.cumsum(probs[order]), P)) + 1
nuc, n_nuc = counted(nucleus, probs.tolist(), P)
print("top-k 집합 일치:", full == heap == pick)
print(f"top-k 비교 횟수: 정렬 {n_sort}, 크기 k 힙 {n_heap}, quickselect {n_pick}")
print("nucleus 집합이 정렬 결과와 일치:", nuc == set(order[:m].tolist()))
print(f"nucleus 후보 수: {len(nuc)}, 전체 힙 방식의 비교 횟수: {n_nuc}")
```

```text
top-k 집합 일치: True
top-k 비교 횟수: 정렬 436254, 크기 k 힙 34147, quickselect 32496
nucleus 집합이 정렬 결과와 일치: True
nucleus 후보 수: 1651, 전체 힙 방식의 비교 횟수: 77798
```

세 방법은 같은 집합을 만들지만 순서를 알아내는 정도가 다르다. 정렬은 버릴 토큰끼리의 순서까지 정한다. 크기 $k$ 힙은 무작위 순서의 입력에서 대부분의 토큰을 루트와 한 번만 비교하고 버린다. quickselect는 첫 분할에서 전체를 한 번 읽고, 남은 쪽을 다시 읽는다. nucleus의 힙 방식은 전체 힙을 만드는 선형 비용에 후보 수만큼의 꺼내기 비용을 더한다. 따라서 분포가 평평해 후보가 많아질수록 정렬에 비해 이득이 줄어든다.

## 샤드별 결과를 모으는 k-way 병합

데이터가 $m$개 샤드로 나뉘어 있으면 각 샤드가 자기 안에서 상위 $k$개를 구하고, 조정 서버가 이를 모아 전체 상위 $k$개를 고른다. 어떤 원소가 자기 샤드의 상위 $k$개에 들지 못했다면 같은 샤드에 더 좋은 원소가 이미 $k$개 있다. 그 원소는 전체에서도 상위 $k$개에 들 수 없으므로 보내지 않아도 된다. 이 논증에는 동점까지 가르는 하나의 순서가 필요하며, 보통 점수 다음에 ID를 비교해 정한다.

각 목록이 정렬되어 있으면 목록의 맨 앞 원소만 크기 $m$인 힙에 넣어도 된다. 아직 내보내지 않은 원소 중 최솟값은 어느 목록의 맨 앞에 있기 때문이다. 하나를 꺼낼 때마다 같은 목록의 다음 원소를 넣는다. 거리가 작을수록 좋은 세 샤드에서 $k=4$를 고르는 예는 다음과 같다.

```text
샤드 0: 0.12(id 7)   0.31(id 2)   0.55(id 9)   0.60(id 4)
샤드 1: 0.20(id 14)  0.24(id 11)  0.28(id 18)  0.70(id 13)
샤드 2: 0.40(id 25)  0.47(id 21)  0.90(id 29)  0.95(id 22)
```

| 순서 | 힙에 있는 거리 | 꺼낸 원소 | 새로 넣은 원소 |
|---:|---|---|---|
| 1 | 0.12, 0.20, 0.40 | id 7 | 샤드 0의 0.31 |
| 2 | 0.20, 0.31, 0.40 | id 14 | 샤드 1의 0.24 |
| 3 | 0.24, 0.31, 0.40 | id 11 | 샤드 1의 0.28 |
| 4 | 0.28, 0.31, 0.40 | id 18 | 없음 |

힙에 넣는 원소는 처음 $m$개와 마지막을 뺀 출력마다 하나씩, 최대 $m+k-1$개다. 샤드가 둘 이상일 때($m\ge 2$) 첫 원소 $m$개로 힙을 바닥부터 만들면 병합 시간은 $O(m+k\log m)$이다. 아래 Java 예제처럼 첫 원소들을 `PriorityQueue.add`로 하나씩 넣으면 초기화가 최악 $O(m\log m)$이 되어 전체는 $O((m+k)\log m)$이다. $k$가 $m$ 이상이면 꺼내는 비용이 초기화 비용을 덮으므로 두 식의 차수는 같다.

$m=64$, $k=100$이면 받은 6,400개 중 많아야 163개만 힙에 들어간다. 다만 네트워크로는 6,400개가 모두 온다. ID를 8B, 거리를 4B로 가정하면 헤더를 빼고 76.8KB다.

통신량을 줄이려고 샤드마다 $k$개보다 적게 받으면 정확성이 깨질 수 있다. 위 예에서 두 개씩만 받으면 id 18이 빠지고 id 2가 들어간다. 데이터가 샤드에 무작위로 나뉘어 있다면 적은 개수로도 맞을 확률이 높아질 수 있지만, 보장은 아니다.

```java
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;

class Main {
    record Hit(double dist, int id) {}
    record Cursor(Hit hit, int shard, int pos) {}

    static final Comparator<Hit> BY_DIST =
        Comparator.comparingDouble(Hit::dist).thenComparingInt(Hit::id);
    static final Comparator<Cursor> BY_HIT =
        Comparator.comparing(Cursor::hit, BY_DIST);
    static int pushed;

    static void push(PriorityQueue<Cursor> heap, List<Hit> list,
                     int shard, int pos, int localK) {
        if (pos < Math.min(localK, list.size())) {
            heap.add(new Cursor(list.get(pos), shard, pos));
            pushed++;
        }
    }

    static List<Integer> merge(List<List<Hit>> shards, int localK, int k) {
        pushed = 0;
        PriorityQueue<Cursor> heap = new PriorityQueue<>(BY_HIT);
        for (int s = 0; s < shards.size(); s++) {
            push(heap, shards.get(s), s, 0, localK);
        }
        List<Integer> out = new ArrayList<>();
        while (out.size() < k && !heap.isEmpty()) {
            Cursor c = heap.poll();
            out.add(c.hit().id());
            if (out.size() < k) {
                push(heap, shards.get(c.shard()), c.shard(), c.pos() + 1, localK);
            }
        }
        return out;
    }

    public static void main(String[] args) {
        List<List<Hit>> shards = List.of(
            List.of(new Hit(0.12, 7), new Hit(0.31, 2),
                    new Hit(0.55, 9), new Hit(0.60, 4)),
            List.of(new Hit(0.20, 14), new Hit(0.24, 11),
                    new Hit(0.28, 18), new Hit(0.70, 13)),
            List.of(new Hit(0.40, 25), new Hit(0.47, 21),
                    new Hit(0.90, 29), new Hit(0.95, 22)));
        int k = 4;
        List<Integer> exact = shards.stream().flatMap(List::stream)
            .sorted(BY_DIST).limit(k).map(Hit::id).toList();
        List<Integer> full = merge(shards, k, k);
        int fullPushed = pushed;
        List<Integer> cut = merge(shards, 2, k);
        System.out.println("전체를 정렬한 정답 id: " + exact);
        System.out.println("샤드마다 4개씩 받은 병합: " + full);
        System.out.println("힙에 넣은 원소 수: " + fullPushed);
        System.out.println("샤드마다 2개씩 받은 병합: " + cut);
        System.out.println("4개씩 받으면 정답과 일치: " + exact.equals(full));
        System.out.println("2개씩 받으면 정답과 일치: " + exact.equals(cut));
    }
}
```

```text
전체를 정렬한 정답 id: [7, 14, 11, 18]
샤드마다 4개씩 받은 병합: [7, 14, 11, 18]
힙에 넣은 원소 수: 6
샤드마다 2개씩 받은 병합: [7, 14, 11, 2]
4개씩 받으면 정답과 일치: true
2개씩 받으면 정답과 일치: false
```

top-k 병합은 여러 단계로 나누어도 된다. 두 묶음의 상위 $k$개를 합쳐 다시 상위 $k$개를 고르면 원래 전체에서 고른 결과와 같기 때문이다. 샤드가 많으면 중간 서버가 일부를 먼저 병합해 한 서버에 몰리는 입력을 줄일 수 있다. 데이터를 샤드로 나누는 방법은 [샤딩과 복제, 일관성](/posts/cs-replication-sharding/)에서 다룬다.

병합이 정확하다고 검색 전체가 정확한 것은 아니다. 샤드 안에서 근사 최근접 탐색을 쓰면 그 단계에서 놓친 벡터를 조정 서버가 복구할 수 없다. 이 오차의 원인은 [근사 최근접 탐색](/posts/cs-ann-search/)에서 다룬다.

## 비교 횟수만 보면 놓치는 것

힙 배열을 앞에서부터 읽어도 정렬된 순서가 나오지 않는다. 최소 힙에서 두 번째로 작은 값은 인덱스 1이나 2에 있지만, 그다음부터는 후보 위치가 늘어난다. Java의 `PriorityQueue`도 반복자의 순회 순서를 보장하지 않는다. 순서대로 쓰려면 하나씩 꺼내거나 따로 정렬한다. 임의의 값을 찾는 데도 힙 성질은 거의 도움이 되지 않아 최악에 $O(n)$이 든다.

동점이 있으면 top-k의 뜻부터 정해야 한다. $k$번째 값을 구한 뒤 그보다 작은 로짓만 가리는 구현은 $k$번째와 같은 값을 모두 남기므로 후보가 $k$개를 넘을 수 있다. 정확히 $k$개를 남기는 구현에서는 어느 동점 토큰이 남는지가 비교 규칙이나 입력 순서에 달려 있다.

동점은 quickselect의 비용도 바꾼다. 위 Python 코드는 피벗과 같은 값을 모두 `below`로 보낸다. 값이 전부 같으면 분할 한 번에 피벗 하나만 확정되어, 피벗을 무작위로 뽑아도 비교가 $kn-k(k+1)/2$번 필요하다. 작은 값, 같은 값, 큰 값의 세 묶음으로 나누면 이 문제를 피할 수 있다.

NaN은 힙의 전제를 깨뜨린다. 힙은 모든 값 사이에 일관된 순서가 있다고 가정하지만, IEEE 754의 NaN은 `<` 비교가 모두 거짓이다. $k=1$이고 첫 값이 NaN이면 `heap[0] < x`가 계속 거짓이라, 뒤에 어떤 값이 와도 NaN이 남는다. nucleus의 누적합에도 반올림 오차가 있다. $p=1$일 때 모든 확률을 더해도 합이 1보다 조금 작을 수 있으므로, 반복문에는 후보가 떨어졌는지 확인하는 조건이 필요하다. 이 오차는 [부동소수점과 양자화](/posts/cs-floating-point/)에서 설명한다.

구현이 교과서의 sift-down을 그대로 따르지 않을 수도 있다. CPython의 `heapq`는 내려갈 값을 층마다 비교하지 않는다. 먼저 작은 자식을 리프까지 차례로 끌어올린 뒤, 넣을 값을 아래에서 위로 올려 자리를 찾는다. 꺼내기에서 루트로 옮긴 값은 원래 배열 끝에 있던 값이라 다시 아래로 갈 때가 많고, 이 경우 층마다 하던 비교 하나를 아낀다. 그래서 Python 예제의 횟수는 층마다 두 번씩 센 값과 정확히 맞지 않는다.

비교 횟수가 실행 시간의 전부도 아니다. 큰 힙의 아래층에서는 인덱스가 $i$에서 $2i+1$로 멀리 뛰므로 캐시 미스가 늘기 쉽다. quickselect의 분할은 배열을 차례로 읽어 [메모리 계층과 지역성](/posts/cs-memory-hierarchy/) 면에서 유리하다. 작은 $k$의 힙은 전체가 캐시에 들어갈 수 있고, 루트와의 비교도 대부분 버리는 쪽으로 끝나 [분기 예측](/posts/cs-pipeline-simd/)이 쉬워진다.

GPU에서는 크기 $k$ 힙의 순차 의존성이 문제가 된다. 앞 원소가 루트를 바꾸면 다음 원소의 비교 기준도 바뀐다. 그래서 여러 [GPU 스레드](/posts/cs-gpu-execution/)가 같은 힙을 갱신하는 방식보다, 입력을 덩어리로 나눠 각각 top-k를 구하고 병합하는 구조가 병렬화하기 쉽다. 앞 절에서 본 여러 단계 병합의 성질이 여기에도 적용된다.

## 논문 리뷰 속의 top-k

- [TigerVector](/posts/tigervector/)는 세그먼트마다 구한 ID와 거리를 조정 서버가 병합해 전역 top-k를 만들고, 유사도 조인에서는 전역 힙 누산기에 가장 가까운 정점 쌍 $k$개를 유지한다.
- [Gossamer](/posts/gossamer-a-utility-driven-architecture-for-const/)는 top-k 유닛으로 KV 캐시의 각 key와 가장 비슷한 이웃을 표에 유지하고, 주 캐시가 예산을 넘으면 우선순위가 가장 낮은 토큰을 압축 후보로 고른다.
- [LlamaGen](/posts/autoregressive-model-beats-diffusion-llama-for-s/)은 top-k 후보를 늘릴 때 FID와 Inception Score가 함께 낮아지는 구간을 보고했고, FID를 기준으로 전체 코드북을 기본 샘플링 후보로 썼다.
- [Lumina-mGPT](/posts/lumina-mgpt-illuminate-flexible-photorealistic-t/)는 생성한 경계 토큰에 따라 텍스트와 이미지의 샘플링 설정을 바꾸며, 이미지의 top-k를 50부터 코드북 크기인 8,192까지 바꾸어 결과를 비교했다.

## 참고문헌

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest 외, *Introduction to Algorithms*, 4판, MIT Press. <https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/>
- C. A. R. Hoare, *Algorithm 65: find*, Communications of the ACM 1961. <https://doi.org/10.1145/366622.366647>
- Robert W. Floyd, *Algorithm 245: Treesort*, Communications of the ACM 1964. <https://doi.org/10.1145/355588.365103>
- Ari Holtzman, Jan Buys, Li Du 외, *The Curious Case of Neural Text Degeneration*, arXiv 2019. <https://arxiv.org/abs/1904.09751>
