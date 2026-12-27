---
title: "해시 테이블과 블룸 필터, LSH"
date: 2026-12-28 05:13:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, data-structures, algorithms, hash-table, bloom-filter, lsh]
description: "해시 테이블의 기대 탐사 횟수와 재해싱 비용, 블룸 필터의 최적 해시 수, SimHash의 충돌 확률을 유도하고 Python, C, Java 예제로 확인한다."
permalink: /posts/cs-hash-table/
math: true
---

벡터 검색 시스템에는 해시가 서로 반대되는 목적으로 두 번 들어간다. [벡터 데이터베이스 서베이 리뷰](/posts/comprehensive-survey-vector-database/)에 나오는 해시 기반 샤딩은 해시값으로 노드를 골라 데이터를 고르게 흩는다. 같은 글의 지역 민감 해싱(locality-sensitive hashing, LSH)은 가까운 벡터일수록 같은 버킷에 모이기를 바란다.

앞의 해시는 충돌을 줄이려 하고, 뒤의 해시는 충돌을 유사도의 신호로 쓴다. 둘 다 성능은 "서로 다른 두 입력이 같은 값을 받을 확률"에서 나온다. 해시 테이블의 탐사 횟수, 블룸 필터의 거짓 양성률, SimHash의 버킷 일치 확률을 차례로 세어 보면 이 점이 드러난다.

## 키를 배열 번호로 바꾸면 충돌이 따라온다

**해시 함수**(hash function)는 임의의 키를 정해진 범위의 정수로 바꾸는 함수다. **해시 테이블**(hash table)은 이 정수로 배열의 위치를 정해 키를 저장한다. 조회는 세 단계다.

```text
키  → 해시값      hash = H(key)
    → 슬롯 번호   i = hash mod m      (m은 슬롯 수)
    → 키 비교     슬롯 i의 키가 찾는 키와 같은가
```

마지막 비교는 생략할 수 없다. 서로 다른 키가 같은 슬롯을 받는 **충돌**(collision)이 있기 때문이다. 가능한 키가 슬롯보다 많으면 어떤 함수를 골라도 같은 슬롯을 받는 두 키가 있다.

실제로 저장한 키가 적어도 충돌은 일찍 나타난다. 각 키가 독립적으로 $m$개 슬롯 중 하나에 균등하게 간다고 가정하자. 두 키가 충돌할 확률은 $1/m$이고, 키 $n$개로 만드는 쌍은 $n(n-1)/2$개다. 기대값의 선형성으로 더하면 충돌 쌍의 기대 개수가 나온다.

$$
E[\text{충돌 쌍}]=\frac{n(n-1)}{2m}
$$

슬롯이 1,000,000개이고 키가 1,000개뿐이어도 이 값은 약 0.5다. 슬롯의 0.1%만 쓰는데도 충돌을 예외로 취급할 수 없다.

균등 분포는 가정이지 저절로 성립하는 성질이 아니다. $m=8$일 때 `hash mod 8`은 해시값의 하위 3비트만 본다. 해시값이 키 자신이고 키가 모두 8의 배수라면 전부 0번 슬롯으로 간다. 슬롯 수를 2의 거듭제곱으로 잡는 구현이 상위 비트를 하위 비트에 섞는 이유가 여기에 있다.

## 충돌한 키를 둘 곳: 체이닝과 개방 주소법

충돌한 키를 처리하는 방법은 크게 둘이다. 체이닝(chaining)은 슬롯마다 목록을 달고 충돌한 키를 그 목록에 넣는다. 개방 주소법(open addressing)은 모든 키를 배열 안에 두고, 자리가 차 있으면 정해진 순서로 다음 슬롯을 확인한다. 이때 슬롯 하나를 확인하는 일을 탐사(probe)라고 한다.

| 항목 | 체이닝 | 개방 주소법 |
|---|---|---|
| 키의 위치 | 슬롯에 연결된 노드 | 슬롯 배열 자체 |
| 키 수의 한계 | 슬롯 수보다 많아도 됨 | 슬롯 수를 넘을 수 없음 |
| 삭제 | 노드를 떼어 냄 | 표식을 남기거나 뒤의 키를 옮김 |
| 메모리 접근 | 노드마다 포인터를 따라감 | 선형 탐사는 이웃 슬롯을 읽음 |

가장 단순한 개방 주소법은 다음 칸을 차례로 보는 선형 탐사(linear probing)다. 이웃 슬롯은 같은 캐시 라인(cache line)에 있을 때가 많아 탐사 횟수에 비해 메모리 접근 비용이 작다. 그 이유는 [메모리 계층과 지역성](/posts/cs-memory-hierarchy/)에서 다룬다.

$m=8$, $h(k)=k \bmod 8$인 표에 10, 18, 26, 3을 넣어 보자. 점은 빈 슬롯이다.

```text
슬롯          0   1   2   3   4   5   6   7    확인한 슬롯      탐사
10 삽입       .   .  10   .   .   .   .   .    2                1
18 삽입       .   .  10  18   .   .   .   .    2, 3             2
26 삽입       .   .  10  18  26   .   .   .    2, 3, 4          3
3 삽입        .   .  10  18  26   3   .   .    3, 4, 5          3
```

키 3의 해시 위치는 3번이다. 앞의 세 키와 해시 위치가 다른데도 밀려난다. 연속으로 찬 구간이 길어지면 그 구간 어디로 들어온 키든 끝까지 걸어가야 한다. 이를 1차 군집(primary clustering)이라고 한다.

### 삭제한 자리를 비워 두면 안 되는 이유

탐색은 빈 슬롯을 만나면 "없다"고 결론짓는다. 찾는 키가 있었다면 삽입할 때 그 빈 슬롯에 들어갔을 것이기 때문이다. 삭제가 자리를 비우면 이 추론이 깨진다.

```text
18을 지우고 3번을 비움       .   .  10   .  26   3   .   .
  26 찾기: 2번(10) → 3번(빈 슬롯) → "없음"        틀린 답

18을 지우고 3번에 표식 X     .   .  10   X  26   3   .   .
  26 찾기: 2번(10) → 3번(X) → 4번(26) → "있음"     탐사 3
```

삭제 표식(tombstone)은 "지금은 비었지만 지나간 키가 있다"는 뜻이다. 탐색은 표식을 지나치고, 삽입은 표식 자리를 재사용할 수 있다. 다만 재사용하기 전에 같은 키가 뒤쪽에 없는지 확인해야 한다. 이 확인은 빈 슬롯을 만나면 끝나고, 빈 슬롯이 하나도 없으면 모든 슬롯을 한 바퀴 돌아야 끝난다. 위 표에 11을 넣으면 3, 4, 5, 6번을 확인해 11이 없음을 확정한 뒤, 처음 만난 표식 자리인 3번에 넣는다. 3번에서 멈추면 뒤쪽에 이미 있는 같은 키를 놓쳐 중복이 생길 수 있다.

## 적재율이 탐사 횟수를 정하고 재해싱이 적재율을 묶는다

키 수를 슬롯 수로 나눈 $\alpha=n/m$을 **적재율**(load factor)이라고 한다. 균등한 해시를 가정하면 기대 비용은 키 수가 아니라 적재율로 정해진다.

### 체이닝

없는 키를 찾으면 한 슬롯의 목록 전체를 비교한다. 키 $n$개가 각각 $1/m$의 확률로 그 슬롯에 있으므로 기대 비교 횟수는 $n/m=\alpha$다.

있는 키를 찾으면 자신과, 같은 목록에서 자신보다 앞선 키를 비교한다. 새 키를 목록 끝에 붙인다고 하자. 충돌한 쌍마다 뒤에 온 키의 비교가 한 번 늘어난다. 모든 키의 비교 횟수를 더하면 $n$에 충돌 쌍의 수를 더한 값이고, 이를 $n$으로 나눈다.

$$
\frac{1}{n}\left(n+\frac{n(n-1)}{2m}\right)
=1+\frac{n-1}{2m}\approx 1+\frac{\alpha}{2}
$$

### 이상적인 개방 주소법

키마다 탐사 순서가 모든 순열 중에서 균등하게 뽑힌다고 가정하자. 없는 키를 찾을 때의 탐사 횟수를 $X$라 하면, $X\ge i$는 앞의 $i-1$개 슬롯이 모두 찼다는 뜻이다. 그 확률은 $\frac{n}{m}\cdot\frac{n-1}{m-1}\cdots$로 $i-1$개를 곱한 값이고 $\alpha^{i-1}$을 넘지 않는다.

$$
E[X]=\sum_{i\ge 1}\Pr[X\ge i]
\le\sum_{i\ge 1}\alpha^{i-1}=\frac{1}{1-\alpha}
$$

정확한 값도 셀 수 있다. 찬 슬롯 하나가 빈 슬롯 $m-n$개보다 모두 앞설 확률은 $1/(m-n+1)$이다. 찬 슬롯 $n$개에 대해 더하고 마지막 빈 슬롯의 1회를 더하면 $(m+1)/(m-n+1)$이다.

삭제가 없었다면 있는 키를 찾는 비용은 그 키를 넣을 때의 비용과 같다. 키가 $i$개 있을 때의 삽입 비용은 $m/(m-i)$ 이하이므로 이를 평균한다.

$$
\frac{1}{n}\sum_{i=0}^{n-1}\frac{m}{m-i}
\le\frac{1}{\alpha}\int_{m-n}^{m}\frac{dx}{x}
=\frac{1}{\alpha}\ln\frac{1}{1-\alpha}
$$

### 선형 탐사의 군집 비용

선형 탐사는 순열을 균등하게 뽑지 않는다. 길이 $L$인 찬 구간의 각 위치에서 출발하면 빈 슬롯까지 찬 슬롯을 $L, L-1, \dots, 1$개 지난다. 모든 출발 위치에 대해 평균하면 실패 탐색 비용은 다음과 같다.

$$
1+\frac{1}{m}\sum_{\text{구간}}\frac{L(L+1)}{2}
$$

앞의 추적에서는 길이 4인 구간이 하나이므로 $1+10/8=2.25$다. 같은 크기에서 균등 탐사의 기대값은 $9/5=1.8$이다. 비용은 $L$의 제곱에 비례하고, 긴 구간은 다음 키를 받을 확률도 적어도 $(L+1)/m$이라 더 빨리 자란다.

$m$이 클 때 성립하는 Knuth의 근사식은 성공이 $\frac{1}{2}(1+\frac{1}{1-\alpha})$, 실패가 $\frac{1}{2}(1+\frac{1}{(1-\alpha)^2})$이다. 실패 쪽 분모에 제곱이 붙는다.

| 적재율 | 체이닝 성공 | 체이닝 실패 | 균등 탐사 실패의 상한 | 선형 탐사 성공 | 선형 탐사 실패 |
|---|---|---|---|---|---|
| 0.50 | 1.25 | 0.50 | 2.0 | 1.5 | 2.5 |
| 0.75 | 1.38 | 0.75 | 4.0 | 2.5 | 8.5 |
| 0.90 | 1.45 | 0.90 | 10.0 | 5.5 | 50.5 |

체이닝 열은 노드 비교 횟수이고 슬롯 자체를 읽는 비용은 뺐다. 단위가 다르므로 열끼리 속도를 비교하기보다 각 열이 적재율에 따라 얼마나 빨리 커지는지를 봐야 한다.

다음 C 프로그램은 앞의 삭제 추적을 재현하고 적재율별 탐사 횟수를 센다. 코드를 짧게 하려고 표식 자리는 재사용하지 않는다. 빈 슬롯이 남는 적재율만 다루므로 한 바퀴를 돌았는지 검사하는 종료 조건도 두지 않았다.

```c
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CAP ((size_t)1 << 20)
enum { EMPTY, LIVE, TOMB };
static uint64_t keys[CAP];
static uint8_t state[CAP];
static size_t m = 8, steps; /* 슬롯 수(2의 거듭제곱), 직전 탐색의 탐사 횟수 */

static uint64_t mix(uint64_t x) { /* 연속한 정수를 고르게 흩는다 */
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

/* 키가 있는 슬롯, 없으면 탐색이 끝난 빈 슬롯을 돌려준다. 빈 슬롯이 있어야 한다. */
static size_t probe(uint64_t key, uint64_t hash) {
    size_t s = hash & (m - 1);
    for (steps = 1; state[s] != EMPTY; steps++) {
        if (state[s] == LIVE && keys[s] == key) break;
        s = (s + 1) & (m - 1);
    }
    return s;
}

static void put(uint64_t key, uint64_t hash, uint8_t mark) {
    size_t s = probe(key, hash);
    keys[s] = key;
    state[s] = mark; /* 삽입은 LIVE, 들어 있는 키의 삭제는 TOMB */
}

static double average(uint64_t first, uint64_t count) {
    size_t total = 0;
    for (uint64_t k = first; k < first + count; k++) {
        probe(k, mix(k));
        total += steps;
    }
    return (double)total / (double)count;
}

int main(void) {
    const uint64_t demo[] = {10, 18, 26, 3};
    const uint8_t marks[] = {TOMB, EMPTY};
    const double loads[] = {0.50, 0.75, 0.90};
    uint64_t n = 0;
    for (int i = 0; i < 2; i++) {
        memset(state, EMPTY, m);
        for (int j = 0; j < 4; j++) put(demo[j], demo[j], LIVE);
        put(18, 18, marks[i]);
        size_t s = probe(26, 26);
        printf("18 삭제(%s) 뒤 26 찾기: %s, 탐사 %zu\n", i ? "비움" : "표식",
               state[s] == LIVE ? "있음" : "없음", steps);
    }
    m = CAP;
    for (int i = 0; i < 3; i++) {
        double e = 1.0 - loads[i];
        n = (uint64_t)(loads[i] * (double)CAP);
        memset(state, EMPTY, m);
        for (uint64_t k = 0; k < n; k++) put(k, mix(k), LIVE);
        printf("적재율 %.2f: 성공 %.2f (근사식 %.2f), ", loads[i], average(0, n), 0.5 * (1 + 1 / e));
        printf("실패 %.2f (근사식 %.2f)\n", average(n, CAP / 4), 0.5 * (1 + 1 / (e * e)));
    }
    for (uint64_t k = CAP / 2; k < n; k++) put(k, mix(k), TOMB);
    printf("0.90까지 채우고 0.50까지 삭제: 실패 %.2f\n", average(n, CAP / 4));
    return 0;
}
```

```text
18 삭제(표식) 뒤 26 찾기: 있음, 탐사 3
18 삭제(비움) 뒤 26 찾기: 없음, 탐사 2
적재율 0.50: 성공 1.50 (근사식 1.50), 실패 2.51 (근사식 2.50)
적재율 0.75: 성공 2.51 (근사식 2.50), 실패 8.47 (근사식 8.50)
적재율 0.90: 성공 5.51 (근사식 5.50), 실패 50.44 (근사식 50.50)
0.90까지 채우고 0.50까지 삭제: 실패 50.44
```

근사식은 기대값이므로 표 하나의 실측은 그 주변에서 흔들린다. 적재율이 높을수록 긴 구간 몇 개가 평균을 좌우해 흔들림도 커진다.

마지막 줄은 삭제 전 적재율 0.90의 실패 비용과 같다. 살아 있는 키는 절반으로 줄었지만, 이 표에서 실패 탐색은 빈 슬롯을 만나야 끝나고 삭제는 빈 슬롯을 만들지 않는다. 그래서 재구축 시점은 살아 있는 키와 표식을 더한 수로 판단해야 한다. 남은 키만 새 표에 옮기면 비용은 적재율 0.50 수준으로 돌아간다.

### 재해싱을 포함한 삽입 비용

적재율을 상수 아래로 유지하려면 키가 늘 때 슬롯도 늘려야 한다. 슬롯 번호가 `hash mod m`이므로 $m$이 바뀌면 키를 새 위치로 옮겨야 한다. 이 작업이 재해싱(rehashing)이다.

슬롯 8개에서 시작하고, 새 키를 넣으면 적재율이 0.75를 넘을 때 먼저 두 배로 늘린다고 하자.

| 넣으려는 키 | 이전 슬롯 수 | 옮기는 키 | 새 슬롯 수 | 누적 이동 |
|---|---|---|---|---|
| 7번째 | 8 | 6 | 16 | 6 |
| 13번째 | 16 | 12 | 32 | 18 |
| 25번째 | 32 | 24 | 64 | 42 |
| 49번째 | 64 | 48 | 128 | 90 |
| 97번째 | 128 | 96 | 256 | 186 |

이동 횟수는 두 배씩 커지는 등비수열이다. 마지막 이동이 $x$번이면 전체는 $2x$보다 작고, $x<n$이므로 총 이동은 $2n$보다 작다. 삽입 하나에 나누면 이동은 2회 미만이다. 이렇게 연속된 연산 전체에 비용을 나누는 방법은 [복잡도와 분할 상환 분석](/posts/cs-complexity/)에 있다. 반대로 슬롯을 매번 일정한 개수만 늘리면 총 이동은 $\Theta(n^2)$이 된다.

해시 테이블의 삽입이 O(1)이라는 말에는 두 종류의 평균이 들어 있다. 탐사 횟수가 상수라는 것은 해시가 고르다는 가정에서 나온 기대값이다. 재해싱 비용이 상수라는 것은 분할 상환(amortized) 결과다. 삽입 한 번의 비용은 여전히 $\Theta(n)$일 수 있어, 키가 많은 표에서는 재해싱이 걸린 요청 하나의 지연 시간(latency)이 튄다.

## 키가 지켜야 할 계약

조회는 해시값으로 슬롯을 고른 뒤 그 안에서만 동등 비교를 한다. 그래서 키 타입은 다음을 지켜야 한다.

- 두 키가 `equals`로 같으면 `hashCode`도 같아야 한다.
- 표에 들어 있는 동안 `equals`와 `hashCode`의 결과가 바뀌지 않아야 한다.

첫 조건의 역은 요구하지 않는다. 해시값이 같은 서로 다른 키는 단순한 충돌이다. 모든 키에 같은 `hashCode`를 돌려주는 클래스도 계약은 지킨다. 결과는 맞고 성능만 나빠진다. 반대로 `equals`만 재정의하고 `hashCode`를 그대로 두면, 내용이 같은 두 객체가 서로 다른 해시값을 받아 조회가 실패할 수 있다.

둘째 조건을 어기면 키가 표 안에서 사라진 것처럼 보인다. OpenJDK 21의 `HashMap`은 삽입할 때 계산한 해시값을 노드에 저장하고, 조회할 때 이 값을 먼저 비교한 다음 키를 비교한다. 다음 예제에서 키의 필드를 바꾸면 두 방향의 조회가 모두 막힌다.

```java
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

class Main {
    static final class MutableKey {
        final String model;
        int version;

        MutableKey(String model, int version) {
            this.model = model;
            this.version = version;
        }

        @Override
        public boolean equals(Object other) {
            return other instanceof MutableKey k
                    && version == k.version && model.equals(k.model);
        }

        @Override
        public int hashCode() {
            return Objects.hash(model, version);
        }
    }

    record ShallowKey(String model, List<Integer> tokens) {}

    record SafeKey(String model, List<Integer> tokens) {
        SafeKey {
            tokens = List.copyOf(tokens);
        }
    }

    public static void main(String[] args) {
        Map<MutableKey, String> cache = new HashMap<>();
        MutableKey key = new MutableKey("encoder", 1);
        cache.put(key, "result");
        key.version = 2;
        System.out.println("변경한 키로 조회: " + cache.get(key));
        System.out.println("변경 전 값의 새 키로 조회: " + cache.get(new MutableKey("encoder", 1)));
        System.out.println("remove: " + cache.remove(key) + ", size: " + cache.size());
        System.out.println("순회하면 있는가: " + (cache.keySet().iterator().next() == key));
        key.version = 1;
        System.out.println("값을 되돌린 뒤 조회: " + cache.get(key));

        List<Integer> tokens = new ArrayList<>(List.of(1, 2));
        Map<Object, String> prompts = new HashMap<>();
        ShallowKey shallow = new ShallowKey("encoder", tokens);
        SafeKey safe = new SafeKey("encoder", tokens);
        prompts.put(shallow, "shallow");
        prompts.put(safe, "safe");
        tokens.add(3);
        System.out.println("리스트를 공유한 record: " + prompts.get(shallow));
        System.out.println("복사본을 가진 record: " + prompts.get(safe));
        System.out.println("값이 같은 새 record: " + prompts.get(new SafeKey("encoder", List.of(1, 2))));
    }
}
```

```text
변경한 키로 조회: null
변경 전 값의 새 키로 조회: null
remove: null, size: 1
순회하면 있는가: true
값을 되돌린 뒤 조회: result
리스트를 공유한 record: null
복사본을 가진 record: safe
값이 같은 새 record: safe
```

변경한 키로 찾으면 새 해시값이 노드에 저장된 옛 해시값과 다르다. 변경 전 값을 가진 새 키로 찾으면 해시값은 맞지만 `equals`가 바뀐 필드를 비교해 거짓이 된다. `remove`도 같은 경로로 찾으므로 지우지 못한다. 항목은 남아 메모리를 차지하고, 순회로만 만날 수 있다.

`record`는 `equals`와 `hashCode`를 모든 구성 요소에서 함께 만들어 주므로 첫 조건을 지키기 쉽다. 그러나 필드의 참조만 고정할 뿐 참조한 리스트까지 고정하지는 않는다. `SafeKey`처럼 생성할 때 변경 불가능한 복사본을 만들어야 둘째 조건도 지켜진다. Python이 `list`를 `dict`의 키로 받지 않는 것도 같은 문제를 막기 위해서다.

## 충돌을 노린 입력과 무작위 시드

지금까지의 기대값은 키가 고르게 흩어진다는 가정에 기대고 있다. 외부 입력을 키로 쓰면 상대가 이 가정을 깨뜨릴 수 있다. 키 $n$개가 모두 같은 목록에 들어가면 $i$번째 삽입은 앞의 $i-1$개와 비교한다.

$$
0+1+\cdots+(n-1)=\frac{n(n-1)}{2}
$$

키 100,000개면 약 50억 번이다. 요청 본문 하나로 서버의 CPU를 오래 붙잡을 수 있다.

충돌하는 키를 만들기는 어렵지 않다. Java의 `String.hashCode`는 31을 곱해 가며 문자를 더하는 공개된 식이다. `"Aa"`는 $65\cdot31+97=2112$, `"BB"`는 $66\cdot31+66=2112$로 같다. 길이가 같고 해시값도 같은 조각이므로, 두 조각을 섞어 16번 이어 붙이면 해시값이 모두 같은 문자열 65,536개가 나온다.

한 가지 방어는 해시 함수를 실행할 때 무작위로 고르는 것이다. 보편 해싱(universal hashing)은 서로 다른 어떤 두 키도 충돌 확률이 $1/m$ 이하가 되는 함수 집합에서 하나를 뽑는다. 소수 $p$보다 작은 정수 키라면 다음 집합이 이 조건을 만족한다.

$$
h_{a,b}(x)=((ax+b)\bmod p)\bmod m
$$

여기서 $a$는 1부터 $p-1$, $b$는 0부터 $p-1$에서 고른다. $p=17$, $m=6$이면 함수는 272개이고, 서로 다른 두 키는 어느 쌍이든 그중 정확히 32개에서 충돌한다. 확률은 $32/272\approx0.118$로 $1/6$보다 작다.

보장의 성격이 달라진 점이 중요하다. 키 하나와 같은 슬롯에 놓이는 다른 키의 기대 개수는 $1/m$ 이하인 확률을 최대 $n$번 더한 값이라 $\alpha$를 넘지 않는다. 키가 고르다는 가정은 쓰지 않았다. 확률은 입력이 아니라 함수 선택에서 나온다. 단, 상대가 시드를 모른 채 키를 골랐을 때의 이야기다. 응답 시간이나 순회 순서로 시드가 새면 이 논증은 성립하지 않는다.

CPython 3은 `str`과 `bytes`의 해시에 프로세스마다 다른 시드를 쓴다. 정수의 해시에는 쓰지 않는다. OpenJDK 21의 `HashMap`은 다른 길을 택했다. 한 버킷에 노드가 많이 쌓이면 연결 목록을 [균형 트리](/posts/cs-tree-trie/)로 바꾼다. 해시값이 모두 같아도 키가 모두 같은 클래스 `C`이고 `C`가 `Comparable<C>`를 구현하며 서로 다른 키의 `compareTo`가 0이 아니면, 그 순서를 보고 한쪽 하위 트리로만 내려간다. 앞의 `String` 키가 이 경우다. 조건이 맞지 않으면 양쪽 하위 트리를 모두 뒤져야 할 수 있어, 트리로 바꾸어도 탐색 비용이 같은 해시값을 가진 키의 수에 비례할 수 있다.

## 블룸 필터: 키를 버리고 비트만 남기면

키 자체를 저장하지 않으면 메모리를 크게 줄일 수 있다. **블룸 필터**(Bloom filter)는 비트 $m$개와 해시 함수 $k$개로 집합을 나타낸다. 삽입은 해시가 가리키는 $k$개 비트를 1로 바꾼다. 질의는 그 비트가 모두 1인지 본다.

비트 10개에 $h_1(x)=x\bmod10$, $h_2(x)=(3x+1)\bmod10$을 써 보자.

```text
위치        0 1 2 3 4 5 6 7 8 9
처음        0 0 0 0 0 0 0 0 0 0
2 삽입      0 0 1 0 0 0 0 1 0 0    위치 2, 7
5 삽입      0 0 1 0 0 1 1 1 0 0    위치 5, 6

4 질의      위치 4, 3: 0이 있다   → 확실히 없다
7 질의      위치 7, 2: 모두 1이다 → 있을 수 있다 (실제로는 없다)
```

비트는 1로만 바뀌므로 넣은 키의 비트에 0이 있을 수 없다. "없다"는 답은 맞다. "있다"는 답은 다른 키들이 켠 비트 때문에 틀릴 수 있다. 이것이 거짓 양성(false positive)이다. 비트를 끄는 삭제도 할 수 없다. 위에서 2와 7을 모두 넣었다면 둘은 같은 비트를 쓰므로, 7의 비트를 끄는 순간 2까지 사라진다.

### 거짓 양성률과 최적의 해시 수

해시가 독립이고 균등하다고 가정하자. 키 $n$개를 넣으면 비트를 켜는 시도가 $kn$번 일어난다. 특정 비트가 끝까지 0으로 남을 확률은 다음과 같다.

$$
\left(1-\frac{1}{m}\right)^{kn}\approx e^{-kn/m}
$$

없는 키를 물었을 때 비트 $k$개가 모두 1이면 거짓 양성이다. 각 비트가 1일 확률을 $k$번 곱한다.

$$
p\approx\left(1-e^{-kn/m}\right)^k
$$

이 식은 켜진 비트의 비율을 평균값으로 고정한 근사다. 실제 비율은 흔들리므로 정확한 거짓 양성률은 이보다 조금 크다. $m$이 커지면 차이는 줄어든다.

$k$를 늘리면 확인할 비트가 늘어 유리하지만 비트 배열도 빨리 찬다. 균형점은 0으로 남은 비율을 $q=e^{-kn/m}$으로 놓으면 보인다. $k=-(m/n)\ln q$를 대입한다.

$$
\ln p=k\ln(1-q)=-\frac{m}{n}\ln q\,\ln(1-q)
$$

$\ln q\,\ln(1-q)$는 $q$와 $1-q$를 바꾸어도 같고, $q$가 0이나 1에 가까워지면 0으로 간다. 최댓값은 $q=1/2$에서 나온다. 비트의 절반이 켜졌을 때 거짓 양성률이 가장 낮다는 뜻이다.

$$
k^*=\frac{m}{n}\ln 2,\qquad
p^*=2^{-k^*}=e^{-(m/n)(\ln 2)^2}
$$

키당 10비트를 쓰면 $k^*\approx6.93$이다. 정수 $k$에 따른 값은 다음과 같다.

| 해시 수 | 1 | 4 | 7 | 10 |
|---|---|---|---|---|
| 거짓 양성률 | 0.0952 | 0.0118 | 0.0082 | 0.0102 |

거꾸로 풀면 필요한 비트는 키당 $-\ln p/(\ln 2)^2$이다. $p=0.01$이면 약 9.585비트이고 키의 길이와는 무관하다. 키 1억 개면 119.8MB다. 키마다 16B 식별자를 저장한다고 가정하면 식별자만 1.6GB다.

설계한 키 수를 넘기면 거짓 양성률은 빠르게 나빠진다. 키당 10비트, $k=7$로 만든 필터에 키를 두 배로 넣으면 약 0.0082에서 0.138로 오른다. 블룸 필터는 원래 키를 보관하지 않으므로 필터만 가지고 더 큰 배열로 재해싱할 수도 없다.

이 자료구조는 "없다"는 답으로 비싼 조회를 건너뛸 때 쓸모가 있다. 디스크의 여러 파일에서 키를 찾는 저장소가 대표적이며, [B+Tree와 LSM 트리](/posts/cs-storage-index/)에서 이어진다.

## SimHash: 충돌 확률을 각도로 만들기

해시 테이블의 해시는 비슷한 키도 흩어 놓는다. 가까운 벡터를 찾으려면 반대 성질이 필요하다. LSH는 가까운 두 점의 충돌 확률이 먼 두 점의 충돌 확률보다 높은 해시 함수 집합을 말한다. 코사인 유사도에 맞는 집합이 무작위 초평면을 쓰는 SimHash다. 표준정규분포에서 각 성분을 뽑은 벡터 $r$로 비트 하나를 만든다.

$$
h_r(x)=
\begin{cases}
1, & r\cdot x\ge 0\\
0, & r\cdot x<0
\end{cases}
$$

0이 아닌 두 벡터 $u$, $v$가 이루는 각을 $\theta$라 하자. $r\cdot u$와 $r\cdot v$의 부호는 $r$을 $u$와 $v$가 놓인 평면에 투영한 방향으로만 정해진다. 정규분포는 회전해도 모양이 같으므로 투영한 방향은 0도부터 360도까지 균등하다. 원래 벡터가 몇 차원이든 문제는 평면 위의 각도 하나로 줄어든다.

$u$가 0도, $v$가 60도에 있을 때를 세어 보자.

| r의 방향 | u의 비트 | v의 비트 | 구간의 크기 |
|---|---|---|---|
| -30도 ~ 90도 | 1 | 1 | 120도 |
| 90도 ~ 150도 | 0 | 1 | 60도 |
| 150도 ~ 270도 | 0 | 0 | 120도 |
| 270도 ~ 330도 | 1 | 0 | 60도 |

비트가 갈리는 구간은 60도짜리 둘, 합쳐서 360도 중 120도다. 일반적으로는 $2\theta/2\pi$이므로 다음이 성립한다.

$$
\Pr[h_r(u)=h_r(v)]=1-\frac{\theta}{\pi}
$$

두 벡터가 모두 0이 아니면 이 식은 0도부터 180도까지 정확하다. 영벡터는 각도를 정의할 수 없고, 위 규칙에서는 $r$과 관계없이 비트가 1이 되므로 따로 처리해야 한다. 벡터의 길이는 부호를 바꾸지 않으므로 어디에도 나타나지 않는다. 따라서 SimHash가 보존하는 것은 각도이고, 길이가 순위에 영향을 주는 내적 검색에 그대로 쓰면 순위가 달라질 수 있다.

### 비트를 모아 후보를 고르기

독립적인 초평면 $b$개로 서명을 만들면, 서로 다른 비트의 비율에 $\pi$를 곱한 값이 각도의 추정치가 된다. 비트 하나가 다를 확률이 $\theta/\pi$이므로 60도에서 64비트를 쓰면 비율의 표준편차는 $\sqrt{(1/3)(2/3)/64}\approx0.059$다. 각도로는 약 10.6도다. 짧은 서명은 후보를 거르는 데 쓰고, 최종 순위는 원본 벡터로 다시 계산하는 편이 안전하다.

버킷으로 쓸 때는 비트 $s$개를 묶어 버킷 번호로 삼는다. 비트를 묶으면 먼 벡터가 걸러지지만 가까운 벡터도 놓친다. 그래서 서로 다른 초평면으로 테이블을 $T$개 만들고, 하나라도 같은 버킷이면 후보로 삼는다. 비트 하나의 일치 확률을 $c$라 하면 후보가 될 확률은 $1-(1-c^s)^T$다. $s=8$, $T=16$이면 다음과 같다.

| 각도 | 비트 하나 일치 | 8비트 모두 일치 | 16개 테이블 중 하나 이상 |
|---|---|---|---|
| 30도 | 0.833 | 0.233 | 0.986 |
| 60도 | 0.667 | 0.039 | 0.471 |
| 90도 | 0.500 | 0.004 | 0.061 |

30도와 90도의 차이는 비트 하나에서 0.833 대 0.500이었다. 조합한 뒤에는 0.986 대 0.061로 벌어진다. 대가는 테이블 16개의 메모리와 벡터마다 128번의 내적이다. 그래도 가까운 벡터를 놓칠 확률은 0이 되지 않는다. 다른 근사 탐색 방법과의 비교는 [근사 최근접 탐색](/posts/cs-ann-search/)에서 다룬다.

다음 프로그램은 블룸 필터와 SimHash의 공식을 표본으로 확인한다.

```python
import hashlib
import math

import numpy as np


def hash_matrix(prefix, count):
    """키마다 32비트 해시값 16개를 만든다."""
    raw = b"".join(
        hashlib.blake2b(f"{prefix}:{i}".encode(), digest_size=64).digest()
        for i in range(count)
    )
    return np.frombuffer(raw, dtype="<u4").reshape(count, 16)


def bloom_result(m, k, members, others):
    bits = np.zeros(m, dtype=bool)
    bits[members[:, :k] % m] = True
    false_negative = int((~bits[members[:, :k] % m].all(axis=1)).sum())
    false_positive = float(bits[others[:, :k] % m].all(axis=1).mean())
    return false_negative, false_positive


m, n = 100_000, 10_000
members = hash_matrix("member", n)
others = hash_matrix("other", 100_000)
print(f"블룸 필터 최적 k: {m / n * math.log(2):.2f}")
for k in (1, 4, 7, 10):
    missed, rate = bloom_result(m, k, members, others)
    formula = (1 - math.exp(-k * n / m)) ** k
    print(f"블룸 k={k:2d}: 거짓 양성 {rate:.4f} (공식 {formula:.4f}), 거짓 음성 {missed}")

rng = np.random.default_rng(7)
planes = rng.standard_normal((100_000, 32))
basis, _ = np.linalg.qr(rng.standard_normal((32, 2)))
u, w = basis.T
for degree in (30, 60, 90, 120):
    theta = math.radians(degree)
    v = math.cos(theta) * u + math.sin(theta) * w
    same = float(((planes @ u >= 0) == (planes @ v >= 0)).mean())
    print(f"SimHash {degree:3d}도: 비트 일치 {same:.4f} (공식 {1 - theta / math.pi:.4f})")
```

```text
블룸 필터 최적 k: 6.93
블룸 k= 1: 거짓 양성 0.0953 (공식 0.0952), 거짓 음성 0
블룸 k= 4: 거짓 양성 0.0122 (공식 0.0118), 거짓 음성 0
블룸 k= 7: 거짓 양성 0.0081 (공식 0.0082), 거짓 음성 0
블룸 k=10: 거짓 양성 0.0099 (공식 0.0102), 거짓 음성 0
SimHash  30도: 비트 일치 0.8354 (공식 0.8333)
SimHash  60도: 비트 일치 0.6675 (공식 0.6667)
SimHash  90도: 비트 일치 0.5006 (공식 0.5000)
SimHash 120도: 비트 일치 0.3338 (공식 0.3333)
```

거짓 양성률은 표본에서 구한 값이라 공식 주변에서 흔들리지만, 거짓 음성은 표본과 무관하게 0이다. SimHash 쪽은 32차원 벡터를 썼는데도 평면에서 유도한 식을 따른다. 비트 일치 확률에 차원이 들어 있지 않기 때문이다.

## 교과서 모델과 실제 구현이 갈라지는 곳

O(1)은 키의 길이를 상수로 본 값이다. 길이 $L$인 문자열이나 토큰 목록은 해시를 계산할 때 $L$개를 모두 읽고, 찾은 뒤 비교할 때도 최대 $L$개를 읽는다. 긴 프롬프트를 캐시 키로 쓰면 표를 탐사하는 비용보다 이 비용이 클 수 있다.

해시값이 같다고 같은 키는 아니다. 64비트 해시만 저장하고 원래 키를 비교하지 않는 캐시를 생각해 보자. 해시가 균등하다고 가정하면 키 10억 개에서 충돌 쌍의 기대 개수는 약 0.027이다. 작지만 0이 아니며, 충돌이 나면 다른 키의 값을 정답처럼 돌려준다. 입력을 고를 수 있는 상대가 있으면 이 계산도 쓸 수 없다.

거짓 양성률 1%는 "있다"는 답의 99%가 맞다는 뜻이 아니다. 이 비율은 없는 키를 물었을 때의 값이다. 질의 10,000건 중 실제로 있는 키가 100건이면 나머지 9,900건에서 거짓 양성이 평균 99건 나온다. "있다"는 답 199건 가운데 절반이 틀린다.

적재율은 낮을수록 좋은 값이 아니다. 빈 슬롯도 메모리와 캐시를 차지한다. `HashMap`은 API 문서에서 기본 적재율 0.75를 시간과 공간의 절충으로 설명하고, 순회 시간이 용량과 항목 수의 합에 비례한다고 밝힌다. 항목이 적은데 초기 용량만 크게 잡으면 순회가 느려진다.

실제 구현은 교과서의 두 방법 중 하나로 딱 떨어지지 않는다. CPython 3의 `dict`는 개방 주소법이지만 선형 탐사가 아니다. 충돌하면 해시값의 다른 비트까지 섞어 다음 위치를 정한다. OpenJDK 21의 `HashMap`은 체이닝으로 시작해 긴 버킷만 트리로 바꾼다. 추상 자료형이 보장하는 것은 키로 찾는 동작이고, 탐사 순서와 순회 순서는 구현의 선택이다. Python의 `dict`가 삽입 순서를 지키는 것은 언어가 따로 보장한 성질이다.

프로세스 안의 해시값을 밖으로 내보내면 안 된다. CPython에서 `hash("user-1") % 4`로 샤드를 고르면, 시드가 다른 프로세스는 같은 키를 다른 샤드로 보낼 수 있다. 여러 프로세스가 공유하는 위치는 시드를 고정한 별도의 해시 함수로 정해야 한다. 함수를 고정해도 나머지 연산이 남는다. 노드를 4대에서 5대로 늘리면 `hash mod 4`와 `hash mod 5`가 같은 비율이 1/5뿐이라 키의 4/5가 움직인다. 테이블 하나의 재해싱이 네트워크를 건너는 이동이 되는 셈이고, 이를 줄이는 방법은 [샤딩과 복제, 일관성](/posts/cs-replication-sharding/)에서 다룬다.

## 해시가 다시 등장하는 글

- [A Comprehensive Survey on Vector Database](/posts/comprehensive-survey-vector-database/): 같은 버킷의 벡터만 비교해 후보를 줄이는 LSH와, 키를 노드에 고르게 나누는 해시 기반 샤딩, 노드 증감 때의 이동을 줄이는 일관 해싱을 다룬다. 이 리뷰는 서베이의 충돌 확률 식을 범용으로 쓰면 안 된다고 지적하는데, $1-\theta/\pi$ 역시 무작위 초평면과 각도에 한정된 식이다.
- [데이터 분석 Python 1일차](/posts/skala-python-day1/): `dict`와 `set`의 평균 O(1) 접근을 기준으로 자료형을 고르고, `defaultdict`로 지역별 매출을 한 번의 순회로 집계한다.
- [Java, SpringBoot, Rest API 구현 2일차](/posts/skala-java-springboot-day2/): 사용자 정의 객체를 `Set`의 원소나 `Map`의 키로 쓸 때 `equals()`와 `hashCode()`를 함께 재정의해야 한다는 규칙을 다룬다.

## 참고문헌

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest 외, *Introduction to Algorithms*, 4판, MIT Press. <https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/>
- Burton H. Bloom, *Space/time trade-offs in hash coding with allowable errors*, Communications of the ACM 1970. <https://doi.org/10.1145/362686.362692>
- Piotr Indyk, Rajeev Motwani, *Approximate nearest neighbors: towards removing the curse of dimensionality*, STOC 1998. <https://doi.org/10.1145/276698.276876>
- Moses S. Charikar, *Similarity estimation techniques from rounding algorithms*, STOC 2002. <https://doi.org/10.1145/509907.509965>
- Oracle, *HashMap (Java SE 21)*, API 문서. <https://docs.oracle.com/en/java/javase/21/docs/api/java.base/java/util/HashMap.html>
