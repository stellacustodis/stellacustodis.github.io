---
title: "자동미분과 활성값 체크포인팅"
date: 2026-12-28 05:22:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, autodiff, backpropagation, activation-checkpointing, training-memory]
description: "유한차분, 이중수, 역방향 자동미분을 손으로 추적하고, 활성값이 메모리를 차지하는 이유와 √n 체크포인팅의 최대 메모리와 재계산 횟수를 유도한다."
permalink: /posts/cs-autodiff/
math: true
---

1.5B 파라미터 GPT-2의 가중치는 fp16으로 3GB다. 그런데 [ZeRO](/posts/zero-memory-optimizations-toward-training-trilli/)에 따르면 시퀀스 길이 1K, 배치 32로 학습할 때 활성값만 약 60GB를 차지한다. 활성값 체크포인팅(activation checkpointing)을 쓰면 약 8GB로 줄지만 33%의 재계산 비용이 든다.

활성값은 왜 가중치보다 훨씬 크고, 순전파가 끝난 뒤에도 지울 수 없는가. 33%라는 비용은 어떤 계산에서 나올 수 있는가. 답은 자동미분(automatic differentiation)이 미분을 계산하는 순서에 있다.

## 유한차분과 식 전개가 남기는 문제

프로그램으로 미분을 구하는 방법은 크게 셋이다. 수치미분은 함수를 여러 번 실행해 차이를 재고, 기호미분은 식을 변형해 도함수의 식을 만든다. 자동미분은 실행된 기본 연산마다 연쇄 법칙을 적용해 도함수의 값을 계산한다.

수치미분의 대표인 중심 차분은 다음과 같다.

$$
\frac{f(x+h)-f(x-h)}{2h} = f'(x) + \frac{h^2}{6} f'''(x) + O(h^4)
$$

테일러 전개에서 짝수 차수 항이 상쇄되어 절단 오차는 $h^2$에 비례한다. 한편 $f$의 계산값에 상대 오차 $u$가 있다고 가정하면, 두 값을 뺀 뒤 $2h$로 나누므로 반올림 오차는 최대 $u\vert f\vert/h$ 정도다. $h$를 줄이면 앞의 오차는 작아지고 뒤의 오차는 커진다. $f$와 $f'''$의 크기를 1로 두고 합을 $h$로 미분해 0으로 놓으면 다음을 얻는다.

$$
E(h) = \frac{h^2}{6} + \frac{u}{h}, \qquad h_{\text{opt}} = (3u)^{1/3}
$$

배정밀도에서 $u=2^{-53}$이면 $h$는 약 $7\times10^{-6}$이고, 이때 오차는 $10^{-11}$ 자릿수다. $h$를 더 줄인다고 정확해지지 않는다. 반올림 오차의 성질은 [부동소수점과 양자화](/posts/cs-floating-point/)에서 다룬다. 비용도 문제다. 입력이 $n$개면 함수를 $2n$번 실행해야 하므로, 1.5B 파라미터의 기울기를 이렇게 구하려면 손실을 30억 번 계산해야 한다.

기호미분에는 절단 오차가 없지만 식이 커질 수 있다. $n$개 함수의 곱 $g_0 g_1\cdots g_{n-1}$을 미분해 전개하면 항이 $n$개 생기고, 항마다 인수가 $n$개다. 그대로 계산하면 곱셈 $n(n-1)$번과 덧셈 $n-1$번이 든다. 자동미분은 중간 곱 $p_i$와 그 도함수 $\dot p_i$를 함께 갱신한다.

$$
p_i = p_{i-1}\, g_i, \qquad \dot p_i = \dot p_{i-1}\, g_i + p_{i-1}\, \dot g_i
$$

한 단계에 곱셈 3번과 덧셈 1번이고 단계는 $n-1$개다. $g_i$와 $\dot g_i$가 주어졌을 때 $n=10$이면 전개식은 곱셈 90번, 자동미분은 원래 함수값까지 포함해 곱셈 27번이다. 덧셈은 둘 다 9번이다. 차이는 중간 결과 $p_{i-1}$을 다시 쓰는 데서 나온다. 기호미분도 공통 부분식을 공유하면 이 팽창을 피할 수 있다. 자동미분은 처음부터 식이 아니라 프로그램의 중간값을 대상으로 하므로 반복문과 분기가 있는 코드에도 적용된다.

## 계산 그래프를 위상 순서로 훑는 순방향

계산 그래프(computational graph)는 값을 노드로, "이 값을 계산하는 데 저 값을 썼다"는 관계를 간선으로 나타낸 비순환 방향 그래프다. 어떤 값을 입력으로 쓰는 노드를 그 값의 소비자라고 하자. 다음 함수를 $x=2$, $y=3$에서 계속 추적한다.

```text
a = x · y = 6      a의 소비자: b, L
b = a + x = 8      b의 소비자: L
L = b · a = 48     x의 소비자: a, b    y의 소비자: a
```

위상 순서(topological order)는 모든 간선에서 입력이 소비자보다 앞에 오는 순서다. 프로그램은 입력이 준비되어야 연산할 수 있으므로 실행 순서 자체가 위상 순서다. 실행하면서 연산을 차례로 기록하면 정렬된 그래프를 얻는다. 반복문은 돈 횟수만큼 펼쳐지고, 분기는 실제로 지나간 쪽만 남는다.

순방향 모드(forward mode)는 위상 순서대로 값과 도함수를 함께 계산한다. 이를 표현하는 도구가 이중수(dual number)다. $\varepsilon^2=0$이라는 규칙을 둔 수 $v+\dot v\varepsilon$을 곱하면 곱의 미분법이 그대로 나온다.

$$
(a+\dot a\varepsilon)(b+\dot b\varepsilon) = ab + (\dot a b + a\dot b)\varepsilon
$$

시작할 때 미분할 입력의 $\dot v$만 1로 두고 나머지는 0으로 둔다. 이 초깃값을 씨앗(seed)이라고 한다.

| 씨앗 | $\dot a = \dot x y + x\dot y$ | $\dot b = \dot a + \dot x$ | $\dot L = \dot b a + b\dot a$ |
|---|---|---|---|
| $\dot x=1,\ \dot y=0$ | 3 | 4 | 4·6 + 8·3 = 48 |
| $\dot x=0,\ \dot y=1$ | 2 | 2 | 2·6 + 8·2 = 28 |

입력마다 씨앗을 바꾸어 다시 실행해야 두 편미분을 모두 얻는다. C에서는 이중수를 구조체 하나로 표현할 수 있다. 아래 코드는 위 함수와 함께, 반복문으로 제곱근을 구하는 뉴턴 방법도 미분한다.

```c
#include <math.h>
#include <stdio.h>

typedef struct {
    double value;
    double dot;
} Dual;

static Dual constant(double v) { return (Dual){v, 0.0}; }

static Dual add(Dual a, Dual b) {
    return (Dual){a.value + b.value, a.dot + b.dot};
}

static Dual mul(Dual a, Dual b) {
    return (Dual){a.value * b.value, a.dot * b.value + a.value * b.dot};
}

static Dual quotient(Dual a, Dual b) {
    double q = a.value / b.value;
    return (Dual){q, (a.dot - q * b.dot) / b.value};
}

static Dual loss(Dual x, Dual y) {
    Dual a = mul(x, y);
    Dual b = add(a, x);
    return mul(b, a);
}

static Dual newton_sqrt(Dual x, int steps) {
    Dual r = constant(1.0);
    for (int i = 0; i < steps; i++) {
        r = mul(constant(0.5), add(r, quotient(x, r)));
    }
    return r;
}

int main(void) {
    const char *names[2] = {"x", "y"};
    for (int i = 0; i < 2; i++) {
        Dual x = {2.0, i == 0 ? 1.0 : 0.0};
        Dual y = {3.0, i == 1 ? 1.0 : 0.0};
        Dual out = loss(x, y);
        printf("씨앗 %s: L = %.1f, dL/d%s = %.1f\n",
               names[i], out.value, names[i], out.dot);
    }

    Dual root = newton_sqrt((Dual){2.0, 1.0}, 8);
    double exact = 1.0 / (2.0 * sqrt(2.0));
    printf("뉴턴 제곱근: 값 %.9f, 도함수 %.9f\n", root.value, root.dot);
    printf("해석식 1/(2*sqrt(2)): %.9f\n", exact);
    printf("차이가 1e-12 미만: %s\n",
           fabs(root.dot - exact) < 1e-12 ? "참" : "거짓");
    printf("반복 사이에 넘기는 상태: %zu바이트\n", sizeof(Dual));
    return 0;
}
```

```text
씨앗 x: L = 48.0, dL/dx = 48.0
씨앗 y: L = 48.0, dL/dy = 28.0
뉴턴 제곱근: 값 1.414213562, 도함수 0.353553391
해석식 1/(2*sqrt(2)): 0.353553391
차이가 1e-12 미만: 참
반복 사이에 넘기는 상태: 16바이트
```

`newton_sqrt`에는 도함수의 식이 없다. 덧셈, 곱셈, 나눗셈의 규칙만으로 반복문 전체가 미분된다. 반복 사이에 넘기는 것은 현재 값과 도함수뿐이어서 반복 횟수가 늘어도 상태가 커지지 않는다. 순방향에는 지나간 연산의 기록이 필요 없다.

## 소비자가 모두 끝난 뒤에 처리하는 역방향

역방향 모드(reverse mode)는 질문을 뒤집는다. 입력 하나가 모든 값에 주는 영향 대신, 모든 값이 출력 하나에 주는 영향을 구한다. 노드 $v$의 기울기를 $\bar v=\partial L/\partial v$로 쓰면 연쇄 법칙은 다음과 같다.

$$
\bar v = \sum_{w\,\in\,\text{consumers}(v)} \bar w\, \frac{\partial w}{\partial v}
$$

값이 여러 번 쓰이면 소비자마다 기울기를 하나씩 보내고, 이를 더해야 한다. $v$가 조금 변할 때 $L$은 모든 소비자를 통해 동시에 변하기 때문이다. 합이 끝나기 전에는 $\bar v$를 입력 쪽으로 넘길 수 없다. 그래서 모든 소비자를 먼저 처리하는 역위상 순서를 쓴다.

$\bar L=1$에서 시작해 $L$, $b$, $a$ 순으로 처리한 중간 상태는 다음과 같다.

| 처리한 노드 | 보낸 값 | $\bar L$ | $\bar b$ | $\bar a$ | $\bar x$ | $\bar y$ |
|---|---|---:|---:|---:|---:|---:|
| 시작 | 없음 | 1 | 0 | 0 | 0 | 0 |
| $L=b\cdot a$ | b에 1·6, a에 1·8 | 1 | 6 | 8 | 0 | 0 |
| $b=a+x$ | a에 6·1, x에 6·1 | 1 | 6 | 14 | 6 | 0 |
| $a=x\cdot y$ | x에 14·3, y에 14·2 | 1 | 6 | 14 | 48 | 28 |

한 번의 역방향으로 48과 28을 모두 얻었다. $a$를 $b$보다 먼저 처리하면 $\bar a$가 8인 상태로 전달되어 $\bar x=30$, $\bar y=16$이라는 틀린 값이 나온다. 더하지 않고 덮어써도 틀린다.

$x$에서 $L$까지 가는 경로별로 국소 미분을 곱해 더해도 결과는 같다. $x\to a\to L$은 24, $x\to a\to b\to L$은 18, $x\to b\to L$은 6이고 합은 48이다. 그러나 $v_{i+1}=v_i\cdot v_i$를 30번 이으면 간선은 60개인데 경로는 $2^{30}$개다. 역방향은 노드마다 부분합을 한 번만 완성하므로 간선 수에 비례하는 일만 한다. 부분 문제의 답을 재사용한다는 점에서 [동적 계획법과 빔 서치](/posts/cs-dynamic-programming/)의 원리와 같다.

아래 코드는 연산할 때 입력 노드와 국소 미분을 기록하고, 깊이 우선 탐색으로 위상 순서를 만든 뒤 거꾸로 훑는다. 그 결과를 중심 차분과 비교한다.

```python
import math


class Var:
    def __init__(self, value, parents=()):
        self.value = value
        self.parents = parents  # (입력 노드, 국소 미분)
        self.grad = 0.0

    def __add__(self, other):
        return Var(self.value + other.value, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        return Var(self.value * other.value, ((self, other.value), (other, self.value)))

    def tanh(self):
        t = math.tanh(self.value)
        return Var(t, ((self, 1.0 - t * t),))


def backward(output):
    order, seen, stack = [], set(), [(output, False)]
    while stack:
        node, inputs_done = stack.pop()
        if inputs_done:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((parent, False) for parent, _ in node.parents)
    output.grad = 1.0
    for node in reversed(order):
        for parent, local in node.parents:
            parent.grad += node.grad * local
    return len(order)


def loss(w):
    inputs = [Var(0.5), Var(-1.0), Var(2.0)]
    total = Var(0.0)
    for row in range(3):
        hidden = Var(0.0)
        for col in range(3):
            hidden = hidden + w[3 * row + col] * inputs[col]
        total = total + w[9 + row] * hidden.tanh()
    return total * total


x, y = Var(2.0), Var(3.0)
a = x * y
b = a + x
backward(b * a)
print(f"손 추적: a={a.grad:.1f}, b={b.grad:.1f}, x={x.grad:.1f}, y={y.grad:.1f}")

values = [math.cos(i) for i in range(12)]
params = [Var(v) for v in values]
nodes = backward(loss(params))
print(f"파라미터 {len(params)}개: 역방향 1회, 처리한 노드 {nodes}개")
errors = {}
for h in (1e-2, 1e-5, 1e-12):
    errors[h] = 0.0
    for i, param in enumerate(params):
        up, down = [Var(v) for v in values], [Var(v) for v in values]
        up[i].value += h
        down[i].value -= h
        numeric = (loss(up).value - loss(down).value) / (2 * h)
        errors[h] = max(errors[h], abs(numeric - param.grad))
    print(f"h={h:.0e}: 손실 계산 {2 * len(values)}회, 최대 차이 {errors[h]:.1e}")
print("h=1e-05의 차이가 가장 작음:", "참" if errors[1e-5] == min(errors.values()) else "거짓")
```

```text
손 추적: a=14.0, b=6.0, x=48.0, y=28.0
파라미터 12개: 역방향 1회, 처리한 노드 47개
h=1e-02: 손실 계산 24회, 최대 차이 2.7e-04
h=1e-05: 손실 계산 24회, 최대 차이 2.7e-10
h=1e-12: 손실 계산 24회, 최대 차이 2.7e-05
h=1e-05의 차이가 가장 작음: 참
```

`total * total`은 같은 노드를 두 번 입력으로 쓴다. `+=`이므로 두 몫이 모두 더해진다. 중심 차분은 $h$가 너무 커도, 너무 작아도 역방향의 값에서 멀어진다. 앞에서 본 두 오차가 반대로 움직이기 때문이다. 그래서 유한차분은 기울기 구현을 작은 입력에서 검사하는 용도로 쓰고, $h$는 두 오차가 균형을 이루는 근처에서 고른다.

누적은 그래프 하나 안에서만 쓰이지 않는다. PyTorch의 `backward()`는 파라미터의 `.grad`에 값을 더한다. 작은 배치 여러 개의 기울기를 모을 때는 이 동작을 이용하고, 새 스텝을 시작할 때는 이전 값을 지워야 한다.

## 입력 수와 출력 수가 방향을 정한다

입력이 $n$개, 출력이 $m$개인 함수의 야코비 행렬 $J$는 $m\times n$이다. 순방향 한 번은 씨앗 벡터 $\dot x$에 대해 $J\dot x$를 계산하므로 씨앗 하나로 열 하나를 얻는다. 역방향 한 번은 $\bar y^\top J$를 계산하므로 행 하나를 얻는다.

한 번의 비용은 원래 계산의 상수 배다. 입력이 두 개 이하인 기본 연산마다 순방향은 곱셈 두 번과 덧셈 한 번 이내, 역방향은 곱셈 두 번과 누적 덧셈 두 번 이내를 추가하고, 국소 미분도 상수 시간에 구한다. 연산 수를 세는 방식은 [복잡도와 분할 상환 분석](/posts/cs-complexity/)과 같다.

| 방법 | 전체 $J$를 얻는 실행 횟수 | 과거 중간값의 기록 | 오차 |
|---|---|---|---|
| 중심 차분 | 함수 $2n$회 | 필요 없음 | 절단, 반올림 |
| 순방향 | 순방향 $n$회 | 필요 없음 | 반올림 |
| 역방향 | 순전파 1회와 역방향 $m$회 | 필요함 | 반올림 |

신경망 학습은 $n$이 파라미터 수이고 손실이 스칼라여서 $m=1$이다. 순방향은 파라미터 수만큼 반복해야 하지만 역방향은 한 번이면 된다. 반대로 입력이 몇 개뿐이고 출력이 많으면 순방향이 유리하다.

행렬곱의 순서로도 설명할 수 있다. 폭 $d$인 층 $\ell$개의 야코비 행렬을 곱할 때, 역방향은 손실 쪽의 $1\times d$ 행벡터부터 곱하므로 층마다 $d^2$번, 모두 $\ell d^2$번 곱한다. 순방향으로 입력 $d$개의 미분을 모두 구하면 씨앗마다 $\ell d^2$번이므로 $\ell d^3$번이다. 결합 법칙 때문에 답은 같고 비용만 $d$배 다르다.

선형층의 비용은 정확히 셀 수 있다. $X$가 $B\times p$, $W$가 $p\times q$이고 $Y=XW$이면 다음과 같다.

$$
\bar W = X^\top \bar Y, \qquad \bar X = \bar Y W^\top
$$

순전파의 곱셈은 $Bpq$번이고, 역전파의 두 행렬곱도 각각 $Bpq$번이다. 행렬곱이 지배하는 모델에서 역전파의 연산량은 순전파의 약 2배, 둘을 합치면 순전파의 3배다. 이 비율은 뒤에서 재계산 비용을 구할 때 다시 쓴다.

## 순전파의 활성값이 역전파까지 남는 이유

역방향 표의 "보낸 값"에는 순전파의 값이 들어 있다. $L=b\cdot a$를 처리하려면 6과 8이 필요했다. 곱셈의 국소 미분은 상대 입력이고, tanh의 국소 미분은 출력 $t$로 계산한 $1-t^2$이다. 덧셈의 국소 미분은 1이라 저장할 값이 없다. 선형층은 $\bar W=X^\top\bar Y$ 때문에 입력 활성값 $X$를 요구한다.

추론에서는 소비자가 모두 계산을 마친 활성값을 바로 지울 수 있다. 학습에서는 역전파가 마지막 소비자다. 층 4개로 된 체인에서 $x_i$를 층 $i$의 입력이라 하고 수명을 그리면 다음과 같다. `f`는 순전파, `b`는 역전파다.

```text
시각      0    1    2    3    4    5    6    7
하는 일   f0   f1   f2   f3   b3   b2   b1   b0
x0        #    #    #    #    #    #    #    #
x1             #    #    #    #    #    #
x2                  #    #    #    #
x3                       #    #
합계      1    2    3    4    4    3    2    1
```

먼저 만든 값이 가장 늦게 쓰인다. 수명이 스택처럼 겹치므로 최댓값은 순전파와 역전파의 경계에서 나타나고, 층이 $n$개면 활성값 $n$개다. 역방향이 실행 횟수를 줄인 대가가 이 메모리다.

크기도 가중치와 다르게 늘어난다. 배치 $b$, 시퀀스 길이 $s$이면 선형층의 입력 활성값은 원소가 $bsp$개이고 가중치는 $pq$개다. 비율은 $bs/q$다. $b=32$, $s=1024$이고 $q=2048$이라고 가정하면 활성값이 가중치의 16배다. 가중치의 크기는 배치와 무관하지만 활성값은 배치와 시퀀스 길이에 비례한다.

## √n 구간으로 나누는 체크포인팅

활성값은 앞쪽 값에서 다시 계산할 수 있다. 활성값 체크포인팅은 일부만 저장하고 나머지는 역전파 직전에 재계산하는 방법이다. 학습을 재개하려고 디스크에 저장하는 모델 체크포인트와는 다른 개념이다.

층 $n$개를 길이 $k$인 구간으로 나누고, $k$가 $n$을 나눈다고 하자. 순전파에서는 각 구간의 첫 입력만 남긴다. 역전파는 마지막 구간부터 처리하며, 구간의 첫 입력에서 출발해 안쪽 활성값을 다시 만든다. $n=9$, $k=3$이면 다음과 같이 진행된다.

| 단계 | 들고 있는 활성값 | 개수 | 누적 재계산 |
|---|---|---:|---:|
| 순전파 끝 | x0, x3, x6 | 3 | 0 |
| 구간 2 재계산 | x0, x3, x6, x7, x8 | 5 | 2 |
| 층 8, 7, 6 역전파 | x0, x3 | 2 | 2 |
| 구간 1 재계산 | x0, x3, x4, x5 | 4 | 4 |
| 층 5, 4, 3 역전파 | x0 | 1 | 4 |
| 구간 0 재계산 | x0, x1, x2 | 3 | 6 |
| 층 2, 1, 0 역전파 | 없음 | 0 | 6 |

최댓값은 마지막 구간을 재계산한 직후에 나온다. 체크포인트 $n/k$개가 모두 남아 있고 구간 안의 활성값 $k-1$개가 더해진다. 구간의 첫 입력은 이미 체크포인트로 세었으므로 $k$가 아니라 $k-1$이다. 재계산은 구간마다 $k-1$층이다.

$$
M(k) = \frac{n}{k} + k - 1, \qquad R(k) = n - \frac{n}{k}
$$

산술평균과 기하평균의 관계에서 $n/k+k\ge 2\sqrt n$이고, 등호는 $k=\sqrt n$일 때 성립한다.

$$
M(\sqrt n) = 2\sqrt n - 1, \qquad R(\sqrt n) = n - \sqrt n
$$

메모리는 $O(n)$에서 $O(\sqrt n)$으로 줄고, 재계산은 순전파 한 번을 넘지 않는다. Chen 등이 제시한 준선형 메모리 학습의 기본 형태다. 순전파의 비용을 1, 역전파를 2로 두면 추가 연산의 비율은 다음과 같다.

$$
\frac{n-n/k}{3n} = \frac{1}{3}\left(1-\frac{1}{k}\right)
$$

$n=64$, $k=8$이면 약 29%이고, $k$가 커지면 1/3에 가까워진다. 구간 함수를 통째로 다시 부르는 구현은 마지막 층까지 다시 계산하므로 재계산이 $n$층, 비율이 1/3이다. ZeRO 리뷰에 나온 33%와 같은 크기다.

아래 Java 코드는 활성값을 실제로 저장하고 버리면서 최대 개수와 재계산 횟수를 센다. 층은 나머지 연산 위의 $x^2+c$이고 국소 미분은 $2x$다. 정수 연산이므로 재계산한 기울기가 전부 저장한 경우와 정확히 같은지 비교할 수 있다.

```java
import java.util.ArrayDeque;

class Main {
    static final long P = 998_244_353L;

    record Result(long gradient, int peak, int recomputed) {}

    static long layer(int i, long x) {
        return (x * x + i + 1) % P;
    }

    static long localDerivative(long x) {
        return 2 * x % P;
    }

    static Result run(int n, int k, long input) {
        ArrayDeque<Long> checkpoints = new ArrayDeque<>();
        long x = input;
        for (int i = 0; i < n; i++) {
            if (i % k == 0) {
                checkpoints.push(x);
            }
            x = layer(i, x);
        }
        long gradient = 1;
        int peak = checkpoints.size();
        int recomputed = 0;
        int end = n;
        while (end > 0) {
            int start = (end - 1) / k * k;
            ArrayDeque<Long> inner = new ArrayDeque<>();
            long value = checkpoints.peek();
            for (int i = start; i < end - 1; i++) {
                value = layer(i, value);
                inner.push(value);
                recomputed++;
            }
            peak = Math.max(peak, checkpoints.size() + inner.size());
            while (!inner.isEmpty()) {
                gradient = gradient * localDerivative(inner.pop()) % P;
            }
            gradient = gradient * localDerivative(checkpoints.pop()) % P;
            end = start;
        }
        return new Result(gradient, peak, recomputed);
    }

    public static void main(String[] args) {
        int n = 1024;
        Result full = run(n, 1, 7);
        System.out.println("층 " + n + "개, 활성값 하나를 1로 센다");
        for (int k : new int[] {1, 4, 16, 32, 64, 256, 1024}) {
            Result r = run(n, k, 7);
            System.out.printf("구간 길이 %4d: 최대 활성값 %4d, 재계산 %4d, 기울기 일치 %s%n",
                    k, r.peak(), r.recomputed(),
                    r.gradient() == full.gradient() ? "참" : "거짓");
        }
        int best = n;
        for (int k = 1; k <= n; k++) {
            best = Math.min(best, run(n, k, 7).peak());
        }
        System.out.println("모든 구간 길이에서 최솟값: " + best);
        System.out.println("2 * sqrt(n) - 1: " + (2 * (int) Math.sqrt(n) - 1));
    }
}
```

```text
층 1024개, 활성값 하나를 1로 센다
구간 길이    1: 최대 활성값 1024, 재계산    0, 기울기 일치 참
구간 길이    4: 최대 활성값  259, 재계산  768, 기울기 일치 참
구간 길이   16: 최대 활성값   79, 재계산  960, 기울기 일치 참
구간 길이   32: 최대 활성값   63, 재계산  992, 기울기 일치 참
구간 길이   64: 최대 활성값   79, 재계산 1008, 기울기 일치 참
구간 길이  256: 최대 활성값  259, 재계산 1020, 기울기 일치 참
구간 길이 1024: 최대 활성값 1024, 재계산 1023, 기울기 일치 참
모든 구간 길이에서 최솟값: 63
2 * sqrt(n) - 1: 63
```

구간 길이 1은 전부 저장하는 경우와 같다. 반대로 전체를 한 구간으로 두면 역전파를 시작할 때 모든 활성값을 다시 만들어 들고 있게 된다. 메모리는 줄지 않고 재계산만 늘어난다.

$k$를 정확히 $\sqrt n$에 맞출 필요는 없다. 나누어떨어지지 않는 길이까지 포함하면 $n=64$에서 $k$가 6부터 11까지일 때 최대 활성값은 모두 15개다. 또 $k=4$와 $k=16$은 최대 활성값이 19개로 같지만 재계산은 48층과 60층이다. 메모리가 같다면 짧은 구간이 유리하다.

$\sqrt n$은 균등한 구간을 한 번 나눌 때의 최적값이며, 체크포인팅 전체의 하한은 아니다. 재계산을 더 허용하면 메모리를 더 줄일 수 있다. 체인을 반으로 나누고 뒤쪽 절반을 먼저 재귀적으로 처리하는 방식의 최대 메모리 $P$와 층 계산 횟수 $E$는 다음과 같다.

$$
P(n) = 1 + P(n/2), \qquad E(n) = \frac{n}{2} + 2E(n/2)
$$

$P(1)=1$, $E(1)=0$에서 풀면 $P(n)=\log_2 n+1$, $E(n)=(n/2)\log_2 n$이다. $E$에는 첫 순전파가 마지막 층의 입력까지 계산한 몫이 들어 있다. 여기에 손실을 얻는 마지막 층 계산 한 번을 더해 $n=64$에서 비교하면 다음과 같다.

| 방식 | 최대 활성값 | 순전파 방향의 층 계산 |
|---|---:|---:|
| 모두 저장 | 64 | 64 |
| 길이 8인 구간 | 15 | 120 |
| 반씩 재귀 | 7 | 193 |
| 입력만 저장하고 매번 처음부터 | 2 | 2017 |

Griewank와 Walther의 revolve는 이 교환을 이항 계수로 정리한다. 작업 중인 활성값 하나를 따로 두고 체크포인트를 $c$개까지 쓰며, 첫 순전파를 포함해 각 층을 많아야 $r$번 계산할 때 되돌릴 수 있는 체인의 최대 길이는 다음과 같다.

$$
n_{\max}(c, r) = \binom{c+r}{c}
$$

$r=2$일 때 $c=9$면 55층, $c=10$이면 66층까지 가능하다. 64층은 작업용을 포함해 활성값 11개로 처리된다. 길이 8인 균등 구간도 각 층을 많아야 두 번 계산하지만 15개가 필요했다. 뒤쪽 구간을 처리할 때는 앞쪽 체크포인트가 모두 남아 있고 앞쪽을 처리할 때는 자리가 비므로, 구간 길이를 다르게 잡는 편이 메모리를 더 고르게 쓴다.

## 덮어쓴 버퍼와 달라진 재계산

역전파의 정확성은 순전파 때 쓴 값을 그대로 다시 읽는다는 전제에 의존한다. in-place 연산은 새 버퍼를 만들지 않고 기존 버퍼를 덮어쓰므로 이 전제를 깰 수 있다. $x=3$에서 $y=x\cdot x$를 계산한 뒤 $x$의 버퍼에 1을 더했다고 하자.

```text
순전파        y = x · x = 9      기록: x의 버퍼를 가리키는 참조 2개
in-place      x 버퍼: 3 → 4
역전파        참조로 읽은 값 4 + 4 = 8      올바른 값 3 + 3 = 6
```

예외가 없으면 틀린 기울기가 조용히 전달된다. 위의 Python 예제는 국소 미분을 숫자로 복사해 두어서 이 문제가 없다. 텐서를 다루는 프레임워크는 복사 비용과 메모리를 아끼려고 버퍼를 참조로 보관하는 경우가 많다. PyTorch는 텐서의 버전 번호를 두고, 역전파용으로 저장할 때의 번호와 읽을 때의 번호가 다르면 오류를 낸다.

모든 덮어쓰기가 위험하지는 않다. 해당 연산의 역전파가 무엇을 읽는지에 달렸다.

| 연산 | 역전파가 읽는 값 | 이후 입력을 덮어쓰면 | 이후 출력을 덮어쓰면 |
|---|---|---|---|
| $a+b$ | 없음 | 안전 | 안전 |
| $a\cdot b$ | 두 입력 | 틀림 | 안전 |
| $\tanh(a)$, 출력을 저장하는 구현 | 출력 | 안전 | 틀림 |

tanh의 결과를 입력 버퍼에 바로 써도 되는 이유가 여기에 있다. 다만 표는 연산 하나만 본다. 같은 버퍼를 다른 소비자가 역전파에서 읽는다면 그쪽에서 깨진다. 순전파와 역전파 사이에 가중치를 갱신해도 $\bar X=\bar YW^\top$이 새 가중치를 읽게 된다.

체크포인팅에는 재계산이 첫 순전파와 같은 값을 내야 한다는 조건이 더 붙는다. 체크포인트로 남긴 입력을 덮어쓰면 재계산의 출발점이 달라진다. 드롭아웃이 있는 구간은 난수 상태도 저장했다가 복원해야 같은 마스크를 얻는다. 순전파 때 통계를 갱신하는 배치 정규화 같은 층은 재계산에서 갱신이 한 번 더 일어나지 않도록 처리해야 한다.

## 체인 모델과 실제 학습이 갈라지는 곳

유도에서는 모든 활성값의 크기와 모든 층의 비용이 같다고 두었다. 실제 트랜스포머 블록 안에는 MLP의 넓은 중간값, 어텐션의 점수 행렬처럼 큰 활성값이 여럿 있지만, 블록 사이를 지나는 것은 은닉 상태 하나다. 그래서 구간 경계를 블록 사이에 두는 편이 유리하다. 블록이 48개이고 블록마다 입력을 포함해 같은 크기의 활성값 10개를 저장한다고 가정하면, 모두 저장할 때 480개, 블록 단위로 체크포인트할 때 $48+9=57$개다. 층마다 체크포인트를 두어도 메모리가 크게 줄어드는 이유다.

체크포인팅은 활성값만 줄인다. 파라미터, 기울기, 옵티마이저 상태는 그대로다. ZeRO 리뷰의 계산으로 1.5B 모델의 이 몫은 최소 24GB다. 활성값을 아무리 줄여도 이 아래로는 내려가지 않는다.

재계산으로 연산량이 늘면 실행 시간도 늘 것 같지만 예외가 있다. [FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/)은 어텐션 행렬을 저장하지 않고 역전파에서 다시 만들어 GFLOPs가 66.6에서 75.2로 늘었다. 그러나 HBM 읽기·쓰기가 35.3GB에서 4.4GB로 줄어 실행 시간은 35.1ms에서 11.7ms로 짧아졌다. 저장한 값을 읽어 오는 비용이 다시 계산하는 비용보다 클 수 있다는 뜻이다. 이 균형은 [GPU 실행 모델과 메모리 대역폭](/posts/cs-gpu-execution/)에서 다룬다.

자동미분이 정확하다는 말도 범위를 정해서 써야 한다. 절단 오차가 없다는 뜻이며 부동소수점의 반올림 오차는 남는다. 또 실행된 분기만 미분한다. `0 if x == 0 else x`는 수학적으로 $f(x)=x$와 같아서 $x=0$의 미분이 1이지만, 자동미분은 상수 0을 돌려준 분기만 보고 0을 낸다.

## 활성값을 나누거나 다시 만드는 연구들

- [ZeRO](/posts/zero-memory-optimizations-toward-training-trilli/)의 $P_a$는 체크포인트로 남긴 입력 활성값을 모델 병렬 프로세스들에 나누어 저장하고, 역전파에서 필요해지기 직전에 all-gather로 복원한다.
- [Megatron-LM](/posts/megatron-lm-training-multi-billion-parameter-lan/)은 트랜스포머 층마다 활성값 체크포인팅을 적용하며, 여러 GPU에 복제된 입력의 기울기를 역전파 all-reduce로 더해 기울기 누적을 [집합통신](/posts/cs-collective-communication/)으로 수행한다.
- [Fast Weight Programmers](/posts/fast-weight-programmers/)는 시점마다 생기는 빠른 가중치 행렬을 모두 저장하면 GPU 메모리를 초과할 수 있어, 역전파 중에 재계산하며 한 개만 저장한다.
- [FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/)은 $N\times N$ 크기의 점수와 확률 행렬 대신 출력과 softmax 정규화 통계만 남기고, 역전파에서 블록 단위로 두 행렬을 다시 계산한다.

## 참고문헌

- Atilim Gunes Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul 외, *Automatic differentiation in machine learning: a survey*, arXiv 2015. <https://arxiv.org/abs/1502.05767>
- Tianqi Chen, Bing Xu, Chiyuan Zhang 외, *Training Deep Nets with Sublinear Memory Cost*, arXiv 2016. <https://arxiv.org/abs/1604.06174>
- Andreas Griewank, Andrea Walther, *Algorithm 799: revolve*, ACM Transactions on Mathematical Software 2000. <https://doi.org/10.1145/347837.347846>
