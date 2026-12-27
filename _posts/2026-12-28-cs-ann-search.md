---
title: "근사 최근접 탐색: HNSW, IVF, PQ"
date: 2026-12-28 05:24:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, vector-search, ann, hnsw, ivf, product-quantization]
description: "정확 탐색의 비용에서 출발해 IVF의 nprobe, PQ의 비대칭 거리표, HNSW의 ef가 재현율과 계산량을 바꾸는 원리를 유도하고 메모리와 필터 비용까지 계산한다."
permalink: /posts/cs-ann-search/
math: true
---

그래프 질의가 게시글과 댓글을 나타내는 Message 정점 6,598,427개를 후보로 남기고, 그 안에서 질의 벡터와 가까운 $k$개를 골라야 한다고 하자. [TigerVector 리뷰](/posts/tigervector/)의 SF10 3홉 IC5 질의가 이 상황이고, 벡터 검색 단계는 1.52ms였다. 같은 홉 수의 IC11은 후보가 49,475개뿐인데 2.32ms가 걸렸다. 논문 저자들에 따르면 IC5는 세그먼트 32개에서 HNSW를, IC11은 세그먼트 64개에서 전수 검색을 사용했다. 후보 수만으로는 이 순서를 설명할 수 없다.

모든 벡터를 보지 않고 가까운 벡터를 찾는 방법을 근사 최근접 탐색(approximate nearest neighbor search, ANN)이라고 한다. 이 글의 세 방법은 줄이는 대상이 다르다. IVF는 비교할 벡터 수를 줄이고, PQ는 벡터 하나를 비교하는 비용을 줄이며, HNSW는 그래프를 따라 가까운 쪽부터 본다. 무엇을 줄였는지 알면 정답을 어디서 놓치는지도 알 수 있다.

## 정확 탐색의 비용과 재현율

벡터 $N$개, 차원 $d$, 질의 $q$가 있을 때 정확 탐색은 $q$와 모든 벡터의 거리를 계산한다. 거리 하나를 구하려면 좌표마다 뺄셈, 곱셈, 덧셈을 한 번씩 한다. 이 세 연산을 묶어 좌표 연산 한 번으로 세면 질의당 $Nd$회다. 상위 $k$개는 크기 $k$인 힙으로 유지하면 되고, 이 비용은 [힙과 top-k 선택](/posts/cs-heap-topk/)에서 다룬 대로 최악 $O(N\log k)$다. $d$가 수백이면 거리 계산이 대부분을 차지한다.

$N=10^7$, $d=768$, 32비트 부동소수점이면 좌표 연산은 $7.68\times10^9$회이고 읽는 데이터는 30.72 GB다. 메모리 대역폭을 100 GB/s로 가정하면 읽기에만 약 0.31초가 든다. 연산기가 빨라도 [메모리 계층](/posts/cs-memory-hierarchy/)을 거쳐 전부 읽는 한 이 하한은 남는다.

근사 탐색의 품질은 **재현율(recall)@k**로 잰다. 검색 대상이 $k$개 이상일 때, 정확 탐색의 상위 $k$개를 $G$, 근사 탐색이 돌려준 최대 $k$개를 $R$이라고 하면 다음과 같다.

$$
\mathrm{recall@}k=\frac{\lvert R\cap G\rvert}{k}
$$

근사 탐색이 $k$개보다 적게 돌려줘도 분모는 $k$이므로 빈자리는 놓친 정답으로 센다. 필터를 통과한 벡터가 $k$개보다 적은 질의는 다르게 다뤄야 한다. 이때 $G$는 통과한 벡터 전부이고, $k$로 나누면 모두 찾아도 1이 되지 않는다. 그런 질의는 $\lvert G\rvert$로 나누고, 통과한 벡터가 하나도 없는 질의는 평균에서 뺀다.

여러 질의의 값을 평균해 보고하는 것이 보통이다. PQ 논문은 재현율@R을 다르게 쓴다. 가장 가까운 벡터 하나가 상위 $R$개 안에 들어온 질의의 비율이다. 이름이 비슷해도 다른 지표이므로 숫자를 비교하기 전에 정의를 확인해야 한다.

뒤에서 계속 쓸 성질이 하나 있다. 근사 탐색이 후보 집합 $C$를 만들고, 그 안에서 원본 벡터의 정확한 거리로 상위 $k$개를 고른다고 하자. $G$의 원소보다 가까운 벡터는 전체에서도 $k$개 미만이다. 따라서 $C$에 들어온 $G$의 원소는 $C$의 상위 $k$개에도 반드시 들어간다. 거리가 같은 벡터가 없으면 다음 식이 성립한다.

$$
\mathrm{recall@}k=\frac{\lvert C\cap G\rvert}{k}
$$

마지막 선택이 정확하면 재현율은 후보 집합이 정답을 얼마나 덮었는지로만 정해진다. 후보 집합을 포함 관계로 키우면 재현율은 내려가지 않는다. 이 결론은 마지막 거리가 정확할 때만 성립한다.

## 내적·코사인·유클리드가 같은 순위를 주는 조건

유클리드 거리의 제곱을 전개하면 세 척도의 관계가 드러난다.

$$
\lVert q-x\rVert^2=\lVert q\rVert^2+\lVert x\rVert^2-2\,q\cdot x
$$

질의가 고정되면 $\lVert q\rVert^2$은 모든 $x$에 같은 값이라 순위에 영향을 주지 않는다. 남는 차이는 $\lVert x\rVert^2$이다. 저장된 벡터의 길이가 모두 같으면 거리가 작은 순서와 내적이 큰 순서가 같다. 코사인 유사도는 내적을 $\lVert q\rVert\lVert x\rVert$로 나눈 값이므로 같은 조건에서 순위가 같다.

필요한 것은 저장된 벡터의 길이를 맞추는 일이다. 질의의 길이는 순위를 바꾸지 않는다. 다만 내적을 코사인 유사도 대신 임계값과 비교한다면 저장된 벡터와 질의를 모두 길이 1로 정규화해야 한다. 정규화하지 않은 질의의 내적은 질의 길이에 비례해 커지기 때문이다. 코사인 유사도를 직접 계산할 때는 두 길이로 나누므로 질의를 미리 정규화하지 않아도 값이 같다. 둘 다 길이가 1이면 $\lVert q-x\rVert^2=2-2\cos\theta$다.

길이가 다르면 세 척도가 서로 다른 답을 낼 수 있다. $q=(4,0)$일 때를 보자.

| 벡터 | 내적 | 코사인 | 제곱 유클리드 거리 |
|---|---:|---:|---:|
| a = (1, 0) | 4 | 1.000 | 9 |
| b = (5, 5) | 20 | 0.707 | 26 |
| c = (4, 1) | 16 | 0.970 | 1 |

내적은 긴 벡터 b를, 코사인은 방향이 같은 a를, 유클리드는 위치가 가까운 c를 고른다. 임베딩 모델이 어떤 척도로 학습됐는지 확인하지 않고 인덱스의 척도를 정하면, 정확 탐색을 해도 의도와 다른 결과가 나온다.

내적 탐색을 유클리드 탐색으로 바꾸는 방법도 있다. 저장된 벡터 중 가장 긴 길이를 $B$라고 하고 좌표를 하나 추가한다.

$$
x'=\left(x,\sqrt{B^2-\lVert x\rVert^2}\right),\qquad q'=(q,0)
$$

$x'$의 길이는 모두 $B$다. 따라서 $\lVert q'-x'\rVert^2=\lVert q\rVert^2+B^2-2\,q\cdot x$가 되고, 유클리드 순위가 원래의 내적 순위와 같아진다.

## 고차원에서 k-d 트리의 가지치기가 약해지는 이유

k-d 트리는 노드마다 좌표 하나를 골라 데이터를 둘로 나눈다. 질의는 먼저 자기 쪽 잎으로 내려간다. 돌아오면서 반대쪽 상자까지의 거리 하한이 지금까지 찾은 $k$번째 거리보다 크면 그 상자를 건너뛴다. 답은 정확하고, 얼마나 건너뛰는지가 속도를 정한다.

문제는 하한이 쓰는 좌표 수다. 점 $10^6$개를 잎마다 하나씩 남을 때까지 반으로 나누면 깊이는 $\lceil\log_2 10^6\rceil=20$이다. 어느 잎이든 분할로 제한된 좌표는 많아야 20개다.

좌표가 $[0,1]$에서 독립이고 균등하며 $d=768$이라고 가정하자. 좌표 하나의 차이는 1 이하이므로 상자까지의 제곱 거리 하한은 20을 넘지 못한다. 두 점의 실제 제곱 거리는 768개 좌표가 모두 기여한다. 독립인 균등 변수 $u$, $v$에 대해 다음이 성립한다.

$$
\mathbb E[(u-v)^2]=\frac16,\qquad
\mathrm{Var}[(u-v)^2]=\frac1{15}-\frac1{36}=\frac7{180}
$$

768개를 더하면 평균은 128, 표준편차는 약 5.5다. 상자를 하나라도 건너뛰려면 이미 찾은 점의 제곱 거리가 20보다 작아야 한다. 이는 평균에서 표준편차의 19배 넘게 떨어진 값이다. 점이 $10^6$개 있어도 그런 점은 사실상 나타나지 않으므로, 트리는 거의 모든 잎을 방문하고 되돌아오는 비용까지 낸다.

거리 자체의 구별력도 줄어든다. 제곱 거리의 표준편차를 평균으로 나누면 $d=2$에서 약 0.84지만 $d=768$에서는 약 0.043이다. 가장 가까운 점과 평균적인 점의 상대적 차이가 작아지는 현상이며, 거리 집중이라고 부른다.

이 계산은 좌표가 독립이라는 가정에 기댄다. 실제 임베딩은 좌표 사이에 상관이 있고 데이터가 더 낮은 차원의 구조 근처에 모이는 경우가 많다. 군집이나 이웃 그래프가 고차원에서도 쓸모 있는 이유가 이 구조다. 난수 벡터로만 인덱스를 시험하면 실제 데이터와 다른 결론을 얻을 수 있다. 무작위 투영으로 후보를 모으는 LSH는 [해시 테이블과 블룸 필터, LSH](/posts/cs-hash-table/)에서 다뤘다.

## IVF: 가까운 목록 nprobe개만 연다

역파일 인덱스(inverted file index, IVF)는 두 단계로 동작한다. 구축할 때 k-평균(k-means)으로 중심을 `nlist`개 만들고, 각 벡터를 가장 가까운 중심의 목록에 넣는다. 질의할 때는 모든 중심과 거리를 계산해 가까운 목록 `nprobe`개를 열고 그 안의 벡터만 비교한다.

목록 길이가 모두 $N/\mathrm{nlist}$라면 질의당 거리 계산 횟수는 다음과 같다.

$$
T=\mathrm{nlist}+\mathrm{nprobe}\cdot\frac{N}{\mathrm{nlist}}
$$

첫 항은 중심과의 비교, 둘째 항은 목록 안의 비교다. $N=10^6$, `nlist`=1024, `nprobe`=16이면 $1024+15625=16{,}649$회로 전수 탐색의 약 1.7%다.

`nprobe`를 고정하고 $T$를 미분하면 $\mathrm{nlist}=\sqrt{\mathrm{nprobe}\cdot N}$에서 최소가 된다. 위 조건이라면 4000이고 $T=8000$이다. 다만 이 값은 계산 횟수만 줄인 것이다. 목록이 잘게 나뉘었는데 `nprobe`가 그대로면 훑는 비율이 1.6%에서 0.4%로 줄어 재현율도 달라진다. `nlist`를 바꾸면 `nprobe`를 다시 맞춘 뒤 비교해야 한다.

목록 길이가 고르다는 가정도 실제와 다르다. 길이가 10, 20, 30, 40인 목록 네 개를 생각하자. 단순 평균은 25다. 저장된 벡터 하나를 균등하게 골라 질의로 쓰면 그 벡터가 속한 목록이 가장 가까운 목록이므로, 목록 $i$가 열릴 확률은 $n_i/N$이다. 이때 가장 가까운 목록 하나의 기대 길이는 크기로 가중한 평균인 $\sum_i n_i^2/N=30$이다. 새 질의가 데이터와 같은 분포에서 오면 선택 확률이 $n_i/N$과 정확히 같지는 않지만, 데이터가 충분히 많으면 이에 가까워진다. 가중 평균은 단순 평균보다 작을 수 없고, 목록이 불균형할수록 커진다.

아래 예제는 군집 구조가 있는 벡터 20,000개로 IVF를 만들고 `nprobe`별 재현율과 거리 계산 횟수를 센다.

```python
import numpy as np

N, D, NLIST, QUERIES, K = 20_000, 32, 64, 200, 10
rng = np.random.default_rng(7)
hubs = rng.normal(size=(300, D))


def sample(n):
    noise = rng.normal(scale=0.8, size=(n, D))
    return hubs[rng.integers(len(hubs), size=n)] + noise


def sqdist(a, b):
    return (a * a).sum(1)[:, None] - 2 * a @ b.T + (b * b).sum(1)


def topk(q, ids):
    d = ((base[ids] - q) ** 2).sum(1)
    return set(ids[np.argsort(d)[:K]].tolist())


base, queries = sample(N), sample(QUERIES)
centers = base[rng.choice(N, NLIST, replace=False)]
for _ in range(10):  # k-평균: 배정과 평균 갱신을 반복한다
    owner = sqdist(base, centers).argmin(1)
    for c in range(NLIST):
        if (owner == c).any():
            centers[c] = base[owner == c].mean(0)
owner = sqdist(base, centers).argmin(1)
lists = [np.flatnonzero(owner == c) for c in range(NLIST)]

sizes = np.array([len(ids) for ids in lists])
print(f"목록 길이: 단순 평균 {sizes.mean():.1f}, "
      f"크기 가중 평균 {(sizes ** 2).sum() / N:.1f}, 최대 {sizes.max()}")

truth = [topk(q, np.arange(N)) for q in queries]
order = np.argsort(sqdist(queries, centers), axis=1)
for nprobe in (1, 2, 4, 8, 16, NLIST):
    hits = scanned = 0
    for q, near, answer in zip(queries, order, truth):
        ids = np.concatenate([lists[c] for c in near[:nprobe]])
        hits += len(topk(q, ids) & answer)
        scanned += len(ids)
    cost = NLIST + scanned / QUERIES
    print(f"nprobe={nprobe:2d} recall@{K}={hits / (K * QUERIES):.3f} "
          f"거리 계산={cost:.1f}회 전수 대비={cost / N:.1%}")
```

```text
목록 길이: 단순 평균 312.5, 크기 가중 평균 352.0, 최대 504
nprobe= 1 recall@10=0.640 거리 계산=421.6회 전수 대비=2.1%
nprobe= 2 recall@10=0.767 거리 계산=778.4회 전수 대비=3.9%
nprobe= 4 recall@10=0.863 거리 계산=1494.3회 전수 대비=7.5%
nprobe= 8 recall@10=0.934 거리 계산=2935.7회 전수 대비=14.7%
nprobe=16 recall@10=0.977 거리 계산=5721.7회 전수 대비=28.6%
nprobe=64 recall@10=1.000 거리 계산=20064.0회 전수 대비=100.3%
```

`nprobe`개 목록은 `nprobe+1`개 목록에 포함되고 마지막 비교는 정확한 거리로 한다. 앞의 성질에 따라 재현율은 `nprobe`를 키워도 내려가지 않는다. 모든 목록을 열면 재현율은 1이지만, 중심과의 비교 64회가 더해져 전수 탐색보다 계산이 많다.

IVF가 놓치는 정답은 목록의 경계 너머에 있다. 질의가 두 군집의 경계 근처에 있으면 이웃이 양쪽에 나뉘고, 열지 않은 목록의 정답은 이후 어떤 계산으로도 되찾을 수 없다.

## PQ: 부분공간 코드와 비대칭 거리표

IVF는 비교할 벡터를 줄이지만 벡터의 크기는 그대로다. 제품 양자화(product quantization, PQ)는 벡터를 짧은 코드로 바꾼다. $d$차원 벡터를 $d/m$차원 조각 $m$개로 나누고, 조각마다 따로 학습한 중심 $K$개 중 가장 가까운 것의 번호를 저장한다. $K=256$이면 번호 하나가 8 b이므로 코드는 $m$ B다.

$d=768$, $m=96$이면 3072 B가 96 B로 32분의 1이 된다. 저장하는 부분 중심은 조각마다 256개뿐이지만 조합은 $256^{96}$가지다. 전체 공간에서 중심을 이만큼 학습하고 저장할 수는 없다. 공간을 나눈 이유가 이 조합 수에 있다. 좌표마다 비트 수를 줄이는 스칼라 양자화는 [부동소수점과 양자화](/posts/cs-floating-point/)에서 다룬다.

검색할 때 질의는 양자화하지 않는다. 조각 $j$의 질의 $q_j$와 중심 $c_{j,i}$의 제곱 거리를 표 $T_j[i]$에 미리 계산해 두고, 저장된 코드 $b_j(x)$로 표를 찾아 더한다.

$$
T_j[i]=\lVert q_j-c_{j,i}\rVert^2,\qquad
\hat d(q,x)^2=\sum_{j=0}^{m-1}T_j[b_j(x)]
$$

한쪽만 양자화하므로 비대칭 거리 계산(asymmetric distance computation, ADC)이라고 부른다. 제곱 거리가 좌표별 합이라 조각별로 나눠 더할 수 있다. 내적도 좌표별 합이므로 표에 $q_j\cdot c_{j,i}$를 넣으면 같은 방식으로 계산된다. 질의까지 양자화하면 중심 사이의 거리표를 미리 만들어 둘 수 있지만, 질의 쪽 오차가 추가된다.

비용을 세어 보자. 표를 만드는 데 조각 $m$개, 중심 $K$개, 조각 차원 $d/m$을 곱한 $Kd$회의 좌표 연산이 든다. 이후 벡터마다 조회와 덧셈이 $m$회다. 전수 비교는 $nd$회이므로 $nd>Kd+nm$일 때 표가 이득이다. $d=768$, $m=96$, $K=256$이면 비교할 벡터가 293개 이상일 때다. 좌표 연산과 표 조회를 같은 비용으로 본 단순한 모형이고, 실제 분기점은 SIMD와 캐시에 따라 달라진다.

### 네 벡터를 코드로 검색하기

$d=4$, $m=2$, $K=4$인 작은 예를 따라가 보자. 코드북과 질의에서 만든 표는 다음과 같다.

```text
조각 0 (좌표 0, 1)의 중심: 0:(0,0)  1:(0,4)  2:(4,0)  3:(4,4)
조각 1 (좌표 2, 3)의 중심: 0:(0,0)  1:(2,2)  2:(4,4)  3:(6,0)

질의 q = (1,2 | 4,2)
T0 = [ 5,  5, 13, 13]
T1 = [20,  4,  4,  8]
```

| 벡터 | 코드 | 복원 벡터 | 표의 합 | 실제 제곱 거리 |
|---|---|---|---:|---:|
| x0 = (0, 3, 2, 1) | (1, 1) | (0, 4, 2, 2) | 5 + 4 = 9 | 7 |
| x1 = (3, 1, 4, 3) | (2, 2) | (4, 0, 4, 4) | 13 + 4 = 17 | 6 |
| x2 = (1, 0, 5, 0) | (0, 3) | (0, 0, 6, 0) | 5 + 8 = 13 | 9 |
| x3 = (3, 4, 1, 0) | (3, 0) | (4, 4, 0, 0) | 13 + 20 = 33 | 21 |

표의 합은 $q$와 복원 벡터 $\hat x$ 사이의 정확한 제곱 거리다. 원본 $x$와의 거리가 아니다. 그래서 실제로 가장 가까운 x1이 표의 합으로는 세 번째로 밀렸다.

거리 오차의 크기는 삼각 부등식으로 묶인다.

$$
\bigl\lvert\,\lVert q-x\rVert-\lVert q-\hat x\rVert\,\bigr\rvert
\le\lVert x-\hat x\rVert
$$

x1의 복원 오차는 $\sqrt3\approx1.73$이고, 두 거리의 차이는 $\sqrt{17}-\sqrt6\approx1.67$이다. 이웃들의 거리 차이가 복원 오차보다 작으면 순서가 뒤집힐 수 있다.

이를 보완하는 방법이 재정렬(re-ranking)이다. 표의 합으로 $k$보다 많은 후보를 뽑고, 원본 벡터로 거리를 다시 계산한다. 위 예에서 후보를 3개 뽑으면 x1을 되찾지만 2개만 뽑으면 되찾지 못한다.

다음 프로그램은 32차원 벡터 5,000개를 8 B 코드로 바꾸고 거리표로 검색한다. 코드를 짧게 하려고 k-평균 대신 표본 벡터 256개를 중심으로 쓴다.

```c
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
enum { N = 5000, D = 32, M = 8, K = 256, DS = D / M, QUERIES = 50, TOP = 10, CAND = 100 };
typedef struct { float dist; int id; } Hit;
static float base[N][D], book[M][K][DS], query[D], table[M][K];
static uint8_t code[N][M];
static Hit exact[N], approx[N];
static uint32_t rng = 2463534242u;

static float uniform01(void) { /* xorshift32 */
    rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5;
    return (float)(rng >> 8) / 16777216.0f;
}
static float sqdist(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += (a[i] - b[i]) * (a[i] - b[i]);
    return s;
}
static int by_dist(const void *pa, const void *pb) {
    const Hit *a = pa, *b = pb;
    return (a->dist > b->dist) - (a->dist < b->dist);
}
static int overlap(void) { /* approx의 앞 10개와 정답의 교집합 */
    int hits = 0;
    for (int i = 0; i < TOP; i++)
        for (int j = 0; j < TOP; j++) hits += (approx[i].id == exact[j].id);
    return hits;
}
int main(void) {
    int hit_adc = 0, hit_rerank = 0, same = 1;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < D; j++) base[i][j] = uniform01();
    for (int m = 0; m < M; m++) /* 코드북: 표본 벡터의 조각 256개 */
        for (int c = 0; c < K; c++)
            for (int j = 0; j < DS; j++) book[m][c][j] = base[c * (N / K)][m * DS + j];
    for (int i = 0; i < N; i++) /* 조각마다 가장 가까운 중심의 번호를 저장 */
        for (int m = 0; m < M; m++)
            for (int c = 1; c < K; c++)
                if (sqdist(&base[i][m * DS], book[m][c], DS)
                    < sqdist(&base[i][m * DS], book[m][code[i][m]], DS))
                    code[i][m] = (uint8_t)c;
    for (int t = 0; t < QUERIES; t++) {
        for (int j = 0; j < D; j++) query[j] = uniform01();
        for (int m = 0; m < M; m++)
            for (int c = 0; c < K; c++) table[m][c] = sqdist(&query[m * DS], book[m][c], DS);
        for (int i = 0; i < N; i++) {
            float sum = 0.0f, rebuilt[D] = {0};
            for (int m = 0; m < M; m++) sum += table[m][code[i][m]];
            for (int j = 0; j < D; j++) rebuilt[j] = book[j / DS][code[i][j / DS]][j % DS];
            if (fabsf(sum - sqdist(query, rebuilt, D)) > 1e-4f) same = 0;
            approx[i] = (Hit){sum, i};
            exact[i] = (Hit){sqdist(query, base[i], D), i};
        }
        qsort(exact, N, sizeof(Hit), by_dist);
        qsort(approx, N, sizeof(Hit), by_dist);
        hit_adc += overlap();
        for (int i = 0; i < CAND; i++) approx[i].dist = sqdist(query, base[approx[i].id], D);
        qsort(approx, CAND, sizeof(Hit), by_dist);
        hit_rerank += overlap();
    }
    printf("벡터당 크기: 원본 %zu B, 코드 %zu B\n", sizeof base[0], sizeof code[0]);
    printf("질의당 좌표 연산: 전수 %d회, 표 만들기 %d회 / 표 조회: %d회\n", N * D, K * D, N * M);
    printf("표의 합과 복원 벡터 거리가 일치: %s\n", same ? "참" : "거짓");
    printf("recall@%d, 표의 합만 사용: %.3f\n", TOP, hit_adc / (double)(TOP * QUERIES));
    printf("recall@%d, 상위 %d개 재정렬: %.3f\n", TOP, CAND, hit_rerank / (double)(TOP * QUERIES));
    return 0;
}
```

```text
벡터당 크기: 원본 128 B, 코드 8 B
질의당 좌표 연산: 전수 160000회, 표 만들기 8192회 / 표 조회: 40000회
표의 합과 복원 벡터 거리가 일치: 참
recall@10, 표의 합만 사용: 0.582
recall@10, 상위 100개 재정렬: 0.986
```

재정렬한 후보 100개는 표의 합으로 고른 상위 10개를 포함하고, 마지막 선택은 정확한 거리로 한다. 그래서 재정렬 후의 재현율은 재정렬 전보다 낮아지지 않는다.

IVF와 결합한 IVF-PQ에서는 원본 대신 잔차 $x-c(x)$를 코드로 만드는 방식이 널리 쓰인다. $c(x)$는 벡터가 속한 목록의 중심이다. 중심을 빼면 값의 범위가 좁아져 같은 코드 길이로 오차를 줄이기 쉽다. 대신 질의 쪽도 $q-c(x)$가 되어 목록마다 표가 달라진다. 단순하게 구현하면 표 만들기 비용이 `nprobe`배가 된다.

## HNSW: 층을 내려와 ef개를 들고 넓힌다

HNSW(Hierarchical Navigable Small World)는 벡터를 정점으로, 가까운 벡터 사이를 간선으로 둔 그래프를 여러 층으로 쌓는다. 0층에는 모든 정점이 있고 위로 갈수록 줄어든다. 질의는 맨 위층에서 시작해 가까운 이웃으로 옮겨 가다가 더 가까운 이웃이 없으면 한 층 내려간다. 위층은 멀리 이동하는 데, 0층은 주변을 자세히 살피는 데 쓰인다.

### 층 확률

정점을 넣을 때 최고 층을 난수로 정한다. $U$는 $(0,1)$의 균등 난수이고 논문이 권한 배율은 $m_L=1/\ln M$이다. $M$은 삽입할 때 맺는 연결 수다.

$$
\ell=\lfloor-\ln(U)\cdot m_L\rfloor,\qquad
P(\ell\ge i)=P\left(U\le e^{-i/m_L}\right)=M^{-i}
$$

층이 하나 올라갈 때마다 정점 수의 기댓값이 $M$분의 1이 된다. $N=10^6$, $M=16$이면 다음과 같다.

| 층 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| 기대 정점 수 | 1,000,000 | 62,500 | 3,906 | 244 | 15 | 1 |

정점 하나가 0층 위에 갖는 층수의 기댓값은 $\sum_{i\ge1}M^{-i}=1/(M-1)$, 여기서는 $1/15$이다. 위층이 메모리를 거의 늘리지 않는 이유다.

### ef=1이 막히는 곳

위층에서는 가장 가까운 정점 하나만 들고 움직인다. 이 탐욕 탐색은 지역 최솟값에서 멈춘다. 0층에서는 지금까지 찾은 가까운 정점을 `ef`개까지 유지하는 최선 우선 탐색을 한다. 이 `ef`가 `efSearch`이며 $k$ 이상으로 둔다. [그래프 탐색](/posts/cs-graph-search/)의 우선순위 큐를 쓰되 도착점이 정해져 있지 않고, 후보 힙에서 꺼낸 정점이 결과 힙의 가장 먼 정점보다 멀면 끝낸다.

질의가 원점이고 정점이 여섯 개인 0층을 보자. 괄호 뒤는 원점까지의 제곱 거리다. 간선이 일부 빠진 근사 그래프를 가정했다.

```text
A(6,0) 36   B(2,-2) 8   C(3,4) 25   D(0,2) 4   E(-1,0) 1   F(4,-4) 32
간선: A-B, A-C, B-F, C-D, D-E        진입점: A

ef = 1
단계  꺼냄   새로 평가   결과 힙     후보 힙
0     -      A36         A36         A36
1     A36    B8, C25     B8          B8
2     B8     F32         B8          비어 있음
반환 B, 거리 계산 4회

ef = 2
단계  꺼냄   새로 평가   결과 힙     후보 힙
0     -      A36         A36         A36
1     A36    B8, C25     B8, C25     B8, C25
2     B8     F32         B8, C25     C25
3     C25    D4          D4, B8      D4
4     D4     E1          E1, D4      E1
5     E1     없음        E1, D4      비어 있음
반환 E, 거리 계산 6회
```

`ef`=1은 B를 찾은 순간 C를 버렸다. E로 가는 길은 B보다 먼 C를 지나야 하므로 정답에 닿지 못한다. `ef`=2는 C를 남겨 우회로를 살렸다. 3단계의 C는 결과 힙에서 가장 먼 정점 자신이다. 종료 조건을 `>`가 아니라 `>=`로 쓰면 이 자리에서 탐색이 끊긴다.

### ef를 키우면 평가 집합이 포함 관계로 커진다

같은 그래프와 같은 진입점에서 `ef`만 키웠다고 하자. 작은 `ef`가 버린 정점은 그 시점의 결과 힙에서 가장 먼 거리보다 가깝지 않다. 결과 힙이 찬 뒤 이 경계는 줄어들기만 한다. 작은 `ef`의 탐색이 이후 꺼내서 이웃을 살피는 정점은 경계 안에 있으므로 모두 버린 정점보다 가깝다. 큰 `ef`가 그 정점들을 남겨 두더라도 꺼내는 순서는 가까운 순이다. 큰 `ef`의 경계는 작은 `ef`의 경계보다 가깝지 않으므로 먼저 끝나지도 않는다. 따라서 작은 `ef`가 끝날 때까지 두 탐색은 같은 정점의 이웃을 같은 순서로 살핀다. 큰 `ef`는 거기서 계속하거나 함께 끝난다.

거리가 같은 정점이 없으면 작은 `ef`가 평가한 집합은 큰 `ef`가 평가한 집합에 포함된다. 정확한 거리를 쓰므로 재현율은 내려가지 않는다. 아래 예제는 가장 가까운 이웃 6개를 양방향으로 이은 한 층짜리 그래프에서 이를 확인한다. HNSW의 0층 탐색에 해당한다.

```java
import java.util.*;
import java.util.stream.*;

class Main {
    record Node(int id, double dist) {}
    static final int N = 2000, D = 12, DEGREE = 6, K = 10, QUERIES = 100;
    static final Comparator<Node> NEAR = Comparator.comparingDouble(Node::dist);
    static final List<Set<Integer>> GRAPH = new ArrayList<>();
    static final Random RANDOM = new Random(11);
    static final double[][] BASE = vectors(N);
    static long evaluated;

    static double[][] vectors(int rows) {
        return Stream.generate(() -> RANDOM.doubles(D).toArray())
                .limit(rows).toArray(double[][]::new);
    }

    static Node measure(int id, double[] q) {
        double s = 0;
        for (int j = 0; j < D; j++) s += (BASE[id][j] - q[j]) * (BASE[id][j] - q[j]);
        return new Node(id, s);
    }

    static List<Integer> exact(double[] q, int count) {
        return IntStream.range(0, N).mapToObj(i -> measure(i, q))
                .sorted(NEAR).limit(count).map(Node::id).toList();
    }

    static List<Integer> search(double[] q, int ef) {
        PriorityQueue<Node> frontier = new PriorityQueue<>(NEAR);        // 가까운 것부터
        PriorityQueue<Node> best = new PriorityQueue<>(NEAR.reversed()); // 가장 먼 것이 맨 위
        Set<Integer> seen = new HashSet<>(Set.of(0));                    // 거리를 계산한 정점
        frontier.add(measure(0, q));
        best.add(frontier.peek());
        while (!frontier.isEmpty()) {
            Node now = frontier.poll();
            if (now.dist() > best.peek().dist()) break;
            for (int id : GRAPH.get(now.id())) {
                if (!seen.add(id)) continue;
                Node next = measure(id, q);
                if (best.size() == ef && next.dist() >= best.peek().dist()) continue;
                frontier.add(next);
                best.add(next);
                if (best.size() > ef) best.poll();
            }
        }
        evaluated += seen.size();
        return best.stream().sorted(NEAR).limit(K).map(Node::id).toList();
    }

    public static void main(String[] args) {
        for (int i = 0; i < N; i++) GRAPH.add(new TreeSet<>());
        for (int i = 0; i < N; i++)
            for (int j : exact(BASE[i], DEGREE + 1).subList(1, DEGREE + 1)) { // 맨 앞은 자신
                GRAPH.get(i).add(j);
                GRAPH.get(j).add(i);
            }
        double[][] queries = vectors(QUERIES);
        List<List<Integer>> truth = Arrays.stream(queries).map(q -> exact(q, K)).toList();
        for (int ef : new int[] {10, 20, 40, 80, 160, N}) {
            evaluated = 0;
            int hits = 0;
            for (int t = 0; t < QUERIES; t++)
                for (int id : search(queries[t], ef)) if (truth.get(t).contains(id)) hits++;
            System.out.printf("ef=%-4d recall@%d=%.3f distances=%.1f%n",
                    ef, K, hits / (double) (K * QUERIES), evaluated / (double) QUERIES);
        }
    }
}
```

```text
ef=10   recall@10=0.813 distances=105.6
ef=20   recall@10=0.943 distances=157.4
ef=40   recall@10=0.984 distances=247.9
ef=80   recall@10=1.000 distances=416.5
ef=160  recall@10=1.000 distances=683.6
ef=2000 recall@10=1.000 distances=2000.0
```

`distances`는 질의당 평균 거리 계산 횟수다. `ef`가 정점 수와 같으면 버리는 정점이 없으므로 진입점에서 닿을 수 있는 정점을 모두 평가한다. 이때 놓치는 정답이 있다면 원인은 `ef`가 아니라 끊긴 그래프다.

### 그래프의 품질은 구축할 때 정해진다

새 정점은 같은 탐색으로 이웃 후보를 `efConstruction`개까지 모으고 그중 $M$개와 연결된다. 가장 가까운 $M$개만 고르면 간선이 한 군집 안에 몰려 군집 사이의 길이 사라질 수 있다. 논문의 선택 규칙은 가까운 후보부터 보면서, 이미 고른 이웃보다 새 정점에 더 가까운 후보만 남긴다. 같은 방향의 이웃이 중복되는 것을 줄여 다른 방향으로 가는 간선을 확보하는 방법이다.

$M$과 `efConstruction`은 인덱스를 다시 만들어야 바꿀 수 있고, `efSearch`는 질의마다 바꿀 수 있다. HNSW 논문은 로그에 가까운 탐색 비용을 가정에 기댄 분석과 실험으로 보인다. 임의의 데이터에 대한 최악의 경우 보장은 아니다.

## 필터와 삭제가 재현율을 떨어뜨리는 경로

"이 사용자가 볼 수 있는 문서 중 가까운 10개"처럼 조건이 붙으면 언제 거르는지가 결과를 바꾼다. 조건을 통과하는 비율을 $s$라고 하자.

검색한 뒤 거르는 방식은 후보 $k'$개 중 평균 $sk'$개가 남는다. $s=0.01$, $k=10$이면 $k'=1000$일 때 기대값이 10이다. 기대값은 보장이 아니다. 통과 여부가 거리와 독립이라고 가정해도 10개 이상 남을 확률은 이항분포로 약 54%다. 조건과 질의가 반대 방향으로 상관되면 더 낮아진다.

탐색 중에 거르는 방식은 인덱스마다 다르게 동작한다. IVF는 목록을 훑으며 통과하지 못한 ID를 건너뛰면 된다. 대신 통과한 벡터가 열지 않은 목록에 있으면 놓친다. HNSW에서 통과하지 못한 정점을 탐색에서도 빼면 그래프가 끊길 수 있다. 그래서 통과하지 못한 정점도 길로는 쓰고 결과 힙에만 넣지 않는 방식을 쓴다. 통과가 독립이라면 통과한 정점을 `ef`개 모을 때까지 평균 $\mathrm{ef}/s$개를 평가해야 한다.

통과한 벡터만 전수로 비교하면 $sN$회다. 두 비용이 같아지는 비율은 다음과 같다.

$$
\frac{\mathrm{ef}}{s}=sN\quad\Longrightarrow\quad s=\sqrt{\frac{\mathrm{ef}}{N}}
$$

$N=10^6$, `ef`=100이면 $s=1\%$이고 양쪽 모두 10,000회다. 통과 비율이 이보다 낮으면 인덱스를 버리고 전수로 비교하는 편이 계산이 적으며 결과도 정확하다. 그래프 탐색은 `ef`개를 채우는 것보다 더 많이 평가하고 메모리 접근도 불규칙하므로, 실제 분기점은 더 높은 비율에 놓이기 쉽다. 도입에서 본 IC11과 IC5의 검색 경로 차이도 이런 선택의 결과로 읽을 수 있다.

삭제에도 같은 구조가 있다. 앞의 여섯 정점 그래프에서 D와 그 간선을 없애면 A에서 E로 가는 길이 사라진다. `ef`를 아무리 키워도 E는 나오지 않는다. 그래서 정점을 바로 없애지 않고 삭제 표시만 해 두고, 길로는 쓰되 결과에서 제외하는 구현이 많다. 표시가 쌓이면 결과가 되지 못하는 정점을 평가하는 비용이 늘어 주기적인 재구축이나 간선 보수가 필요하다. IVF는 목록에서 항목을 지우면 되므로 다른 벡터의 도달 가능성에 영향이 없다.

추가에도 비용이 있다. IVF의 중심과 PQ의 코드북은 학습 시점의 데이터에 맞춰져 있다. 새 데이터의 분포가 달라지면 일부 목록만 길어지고 복원 오차가 커진다. 코드북을 새로 학습하면 이미 저장한 코드도 다시 만들어야 한다.

## 메모리 예산과 설정 비교

$N=10^7$, $d=768$인 32비트 부동소수점 벡터로 메모리를 계산해 보자. 간선의 ID는 4 B, 목록에 저장하는 ID는 8 B, `nlist`는 4096, PQ는 $m=96$, $K=256$이라고 둔다.

HNSW 논문이 권한 설정은 0층의 최대 연결 수를 $2M$으로 둔다. $M=16$이면 0층에 32개, 위층에 평균 $16/15$개의 자리가 필요하다. 간선은 벡터당 $4\times(32+16/15)\approx132.27$ B다.

| 구성 | 벡터당 저장 | 공통 저장 | 합계 |
|---|---:|---:|---:|
| 전수 탐색 | 3072 B | 없음 | 30.72 GB |
| HNSW, M=16 | 3072 + 132.27 B | 없음 | 32.04 GB |
| IVF, 원본 저장 | 3072 + 8 B | 중심 12.6 MB | 30.81 GB |
| IVF-PQ | 96 + 8 B | 중심 12.6 MB, 코드북 0.8 MB | 1.05 GB |
| IVF-PQ와 원본 재정렬 | 3072 + 104 B | 위와 같음 | 31.77 GB |

이 차원에서 HNSW의 간선은 원본의 약 4%다. $d$가 작으면 간선의 비중이 커진다. IVF-PQ의 절약은 원본을 메모리에서 뺄 때만 생긴다. 재정렬용 원본을 저장 장치에 두면 메모리는 줄지만 질의마다 읽기가 추가된다. 실제 구현은 정점의 층 정보, 잠금, 여유 공간, 삭제 표시를 더 저장하므로 이 값은 하한에 가깝다.

### 재현율을 맞추고 비교하기

설정 하나의 처리량만 비교하면 덜 찾는 쪽이 이긴다. 다음 순서로 비교한다.

1. 실제 질의 표본과 $k$, 거리 척도, 필터를 고정하고 전수 탐색으로 정답을 만든다.
2. 인덱스마다 `nprobe`나 `efSearch`를 바꿔 재현율과 처리량의 곡선을 그린다.
3. 목표 재현율에서 곡선을 읽어 처리량과 지연 시간의 상위 백분위를 비교한다. 스레드 수와 질의 배치 크기도 맞춘다.
4. 메모리와 구축 시간, 갱신 속도를 함께 적는다.
5. 재현율의 평균뿐 아니라 낮은 쪽 분포와 필터 통과 비율별 값을 본다.

측정할 때 인덱스의 상태도 기록해야 한다. [벡터 데이터베이스 확장 역설 리뷰](/posts/vector-database-scaling-paradox/)의 실험에서는 백그라운드 최적화가 끝나기 전의 인덱스로 검색하면 초당 질의 수가 최대 9.6배 낮아지는 경우가 있었다.

IVF-PQ의 재현율이 낮으면 어느 단계에서 잃었는지 나눠 본다. 같은 `nprobe`로 연 목록에 정답이 얼마나 들어 있는지 세면 목록 선택의 손실이 나온다. 거기까지 충분히 높은데 최종 값이 낮다면 코드의 오차나 재정렬 후보 수가 원인이다. 앞의 경우는 `nprobe`를, 뒤의 경우는 $m$이나 후보 수를 늘려야 한다.

### 결과를 잘못 읽는 경우

`nprobe`를 키우면 재현율이 내려가지 않는다는 결론은 정확한 거리로 마지막 선택을 할 때만 맞다. 앞의 네 벡터를 중심이 $(3,2,4,3)$인 목록과 $(1,2,2,0)$인 목록에 나누면 x1만 첫 목록에 들어간다. 질의와 두 중심의 제곱 거리는 5와 8이다. `nprobe`=1이면 x1만 보고 정답을 돌려준다. `nprobe`=2이면 표의 합이 9인 x0이 17인 x1을 밀어내 오답이 된다. 근사 거리로 고르면 후보가 늘 때 잘못 가까워 보이는 벡터도 함께 늘어난다.

재현율 0.95가 모든 질의에서 95%를 찾는다는 뜻도 아니다. 질의 95%가 전부 찾고 5%가 하나도 찾지 못해도 평균은 같다. 군집의 경계나 데이터가 드문 영역의 질의에 손실이 몰릴 수 있다.

재현율은 검색 결과의 관련성도 재지 않는다. 기준이 정확 탐색의 결과이므로, 임베딩이 질문과 무관한 문서를 가깝게 두면 재현율 1인 검색도 그 문서를 돌려준다. 답변 품질이 낮을 때 `ef`를 키우기 전에 정확 탐색의 결과부터 확인해야 하는 이유다.

교과서의 한 인덱스와 실제 데이터베이스의 구조도 다르다. 데이터를 여러 세그먼트로 나눠 각각 인덱스를 만드는 시스템에서는 `ef`가 세그먼트마다 적용된다. 같은 `ef`라도 세그먼트 수가 다르면 평가하는 벡터 수와 재현율이 달라진다. IVF의 중심도 전체가 아닌 표본으로 학습하는 경우가 많다. 거리 계산 횟수가 같아도 속도는 다를 수 있다. IVF는 연속된 목록을 차례로 읽고, HNSW는 정점마다 떨어진 주소를 읽기 때문이다.

## 검색 시스템 리뷰에서 다시 만나는 지점

- [TigerVector](/posts/tigervector/): 그래프 패턴의 결과를 비트맵으로 넘기는 사전 필터링을 쓰고, 세그먼트별 top-k를 합쳐 전역 결과를 만든다. 로컬 검색이 HNSW이면 이 병합도 완전한 재현율을 보장하지 않는다.
- [When More Cores Hurts](/posts/vector-database-scaling-paradox/): $M=16$, 구축 시 후보 큐 100인 HNSW 설정으로 인덱스 구축 시간을 비교하고, 재현율@k를 맞추지 않은 처리량 비교의 문제를 다룬다.
- [벡터 데이터베이스 서베이](/posts/comprehensive-survey-vector-database/): IVF가 열 목록을 줄이고 PQ가 목록 안의 저장량과 거리 비용을 줄이는 결합을 의사코드로 풀고, 목록 선택의 누락과 코드 오차를 구분한다.

## 참고문헌

- Yu. A. Malkov, D. A. Yashunin, *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*, arXiv 2016. <https://arxiv.org/abs/1603.09320>
- H Jégou, M Douze, C Schmid, *Product Quantization for Nearest Neighbor Search*, IEEE Transactions on Pattern Analysis and Machine Intelligence 2011. <https://doi.org/10.1109/TPAMI.2010.57>
- Matthijs Douze, Alexandr Guzhva, Chengqi Deng 외, *The Faiss library*, arXiv 2024. <https://arxiv.org/abs/2401.08281>
