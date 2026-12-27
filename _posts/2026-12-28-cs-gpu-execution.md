---
title: "GPU 실행 모델과 메모리 대역폭"
date: 2026-12-28 05:04:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, computer-architecture, gpu, simt, roofline, memory-bandwidth]
description: "GPU가 워프 단위로 명령을 실행하는 방식과 루프라인 모델을 유도하고, prefill은 연산에 decode는 메모리 대역폭에 묶이는 이유를 계산으로 보인다."
permalink: /posts/cs-gpu-execution/
math: true
---

KV 캐시를 8비트에서 4비트로 바꾸면 어텐션이 읽을 바이트가 절반으로 준다. 그런데 [QServe](/posts/qserve-w4a8kv4-quantization-and-system-co-design/)의 측정에서 A100의 캐시 접근만 4비트로 교체하자, 시퀀스 길이 1024의 어텐션 커널은 0.42 ms에서 0.48 ms로 느려졌다. 같은 교체가 L40S에서는 1.7배의 이득을 냈다. 4비트 값을 푸는 데 1바이트당 10회의 연산이 드는데, A100의 FP32 CUDA 코어는 1바이트당 9.8회를 넘으면 메모리가 아니라 연산에 묶이기 때문이다.

이 설명에는 두 가지 모델이 들어 있다. 하나는 GPU가 수많은 스레드를 묶어 실행하는 방식이고, 다른 하나는 연산 성능과 메모리 대역폭(bandwidth) 중 무엇이 상한인지 가르는 루프라인이다. 두 모델을 알면 LLM의 prefill과 decode가 같은 GPU에서 전혀 다른 자원에 묶이는 이유도 계산으로 나온다.

## 지연을 줄이는 코어와 지연을 숨기는 코어

CPU 코어는 스레드 하나의 지연 시간(latency)을 줄이는 데 칩 면적을 많이 쓴다. 분기를 예측하고, 명령의 순서를 바꿔 실행하고, 큰 캐시로 메모리 접근을 피한다. 이 장치들은 [파이프라인과 분기 예측, SIMD](/posts/cs-pipeline-simd/)와 [메모리 계층과 지역성](/posts/cs-memory-hierarchy/)에서 다룬다.

GPU는 스레드 하나가 느린 것을 받아들이고 전체 처리량(throughput)을 높인다. 어떤 스레드가 메모리를 기다리면 준비된 다른 스레드의 명령을 발행한다. 메모리의 지연 시간은 그대로지만 실행 유닛은 놀지 않는다. 지연을 줄이는 대신 숨기는 것이다.

숨기는 데 필요한 스레드 묶음의 수는 셀 수 있다. 명령 발행기가 한 사이클에 한 묶음의 명령 하나를 내보낸다고 하자. 각 묶음은 명령 $k$개를 발행한 뒤 메모리 응답을 $L$사이클 기다린다. 한 묶음의 주기는 $k+L$사이클이고 그중 발행기를 쓰는 시간은 $k$사이클이다. 묶음 $W$개가 주기를 빈틈없이 채우려면 다음이 성립해야 한다.

$$
Wk \ge k + L \quad\Longrightarrow\quad W \ge 1 + \frac{L}{k}
$$

$L=400$, $k=20$으로 가정하면 21개가 필요하다. 이보다 적으면 발행기의 이용률은 $Wk/(k+L)$로 떨어진다.

메모리 쪽에도 같은 관계가 있다. 이동 중인 바이트 수는 대역폭과 지연 시간의 곱이다. 대역폭 4 TB/s, 지연 시간 500 ns를 가정하면 2 MB가 항상 이동 중이어야 대역폭이 가득 찬다. 128 B 요청으로는 15,625개다. 요청 하나를 보내고 응답을 받은 뒤 다음 요청을 보내면 128 B를 500 ns마다 받으므로 256 MB/s에 그친다. 높은 대역폭은 동시에 떠 있는 요청이 많을 때만 쓸 수 있다.

이 방식은 묶음 사이의 전환이 싸야 성립한다. 운영체제의 [컨텍스트 스위치](/posts/cs-process-thread/)는 레지스터를 저장하고 복원한다. GPU는 상주하는 모든 묶음의 레지스터와 실행 상태를 칩 위에 계속 둔다. 저장과 복원이 없으니 다음 사이클에 다른 묶음의 명령을 발행할 수 있다. 대신 레지스터를 많이 쓰는 코드는 상주할 수 있는 묶음 수를 줄인다. 이 대가는 점유율을 계산할 때 다시 나온다.

## 스레드 32개가 명령 하나를 함께 받는 워프

CUDA의 실행 단위는 다음과 같이 나뉜다.

| 단위 | 뜻 |
|---|---|
| 커널 | GPU에서 여러 스레드가 함께 실행하는 함수 |
| 블록 | 한 SM에 배정되어 공유 메모리를 나눠 쓰는 스레드 묶음 |
| 워프 | 블록을 32개씩 자른 스레드 묶음. 명령 발행의 단위 |
| SM | 워프를 발행하는 스케줄러, 실행 유닛, 레지스터, 공유 메모리를 가진 코어(streaming multiprocessor) |

스레드 512개짜리 블록은 워프 16개가 된다. 블록끼리는 실행 순서가 정해져 있지 않으므로, 어떤 순서로 실행되어도 결과가 맞도록 작성해야 한다. 덕분에 같은 커널이 SM 수가 다른 GPU에서도 돈다.

**SIMT**(single instruction, multiple threads)는 명령 하나를 여러 스레드에 동시에 적용하는 방식이다. SIMD와 하드웨어의 모양은 비슷하지만 프로그래머에게 보이는 모델이 다르다. SIMD 코드에는 벡터의 폭이 드러나고, 원소마다 다른 처리를 하려면 마스크를 명시적으로 만든다. SIMT에서는 스레드 하나의 스칼라 코드를 쓴다. 각 스레드는 자기 레지스터를 가지고, 서로 다른 주소를 읽고, 서로 다른 분기로 갈 수 있다. 하드웨어가 같은 명령을 실행할 스레드를 묶어 워프의 레인(lane)에 올린다.

교과서 모델에서는 워프가 프로그램 카운터 하나를 공유한다. NVIDIA GPU는 Volta부터 스레드마다 실행 상태를 유지하는 독립 스레드 스케줄링(independent thread scheduling)을 쓴다. 한 번에 발행되는 명령이 하나이고 해당하지 않는 레인이 쉰다는 점은 같다. 그러나 갈라진 스레드가 언제 다시 합쳐지는지를 코드가 가정하면 안 된다. 워프 안의 스레드가 저절로 발을 맞춘다고 믿고 동기화를 뺀 코드는 틀릴 수 있다. 워프 크기 32도 NVIDIA GPU의 값이며, 다른 제조사의 GPU에서는 다를 수 있다.

## 갈라진 분기는 마스크를 바꿔 차례로 실행된다

한 워프의 스레드들이 서로 다른 경로로 가는 것을 분기 발산(branch divergence)이라 한다. 워프는 한 번에 명령 하나만 받으므로 두 경로를 동시에 실행할 수 없다. 한쪽 경로의 레인만 켜서 실행하고, 이어서 반대쪽 레인을 켜서 실행한다. 켜진 레인을 나타내는 비트열이 활성 마스크(active mask)다.

레인을 8개로 줄여 따라가 보자. 입력은 `x = [3, 8, 5, 1, 6, 7, 2, 9]`이고 짝수이면 명령 6개짜리 경로, 홀수이면 명령 2개짜리 경로로 간다. 앞뒤에는 모든 스레드가 실행하는 명령이 2개씩 있다.

| 단계 | 활성 마스크 (왼쪽이 레인 0) | 켜진 레인 | 발행한 명령 | 켜진 레인 × 명령 |
|---|---|---:|---:|---:|
| 읽기와 비교 | 11111111 | 8 | 2 | 16 |
| 짝수 경로 | 01001010 | 3 | 6 | 18 |
| 홀수 경로 | 10110101 | 5 | 2 | 10 |
| 합류 뒤 | 11111111 | 8 | 2 | 16 |
| 합계 | | | 12 | 60 |

레인 활용률은 $60/(8\times12)=62.5\%$다. 짝수 스레드가 실행할 명령은 10개, 홀수 스레드는 6개인데 워프는 12개를 발행했다. 두 경로의 비용 중 큰 쪽이 아니라 합을 치른다. 모든 레인이 짝수였다면 홀수 경로의 마스크가 비므로 10개로 끝난다.

조건이 스레드마다 독립이고 참일 확률이 $p$라면, 32개 레인이 한 방향으로 모이지 않을 확률은 다음과 같다.

$$
1 - \left(p^{32} + (1-p)^{32}\right)
$$

$p=0.1$이면 약 96.6%, $p=0.01$이어도 약 27.5%의 워프가 갈라진다. 드문 경우라도 워프 단위로는 드물지 않다.

반복문도 마찬가지다. 워프는 가장 오래 도는 레인이 끝날 때까지 돈다. 레인 $i$의 반복 횟수를 $r_i$라 하면 반복문 본문의 레인 활용률은 $\sum_i r_i / (32\max_i r_i)$다. 다음 프로그램은 스레드 1,024개를 워프 32개로 나누고, 같은 일을 배치만 바꿔 실행하며 발행 횟수를 센다.

```c
#include <stdint.h>
#include <stdio.h>

enum { LANES = 32, THREADS = 1024 };
enum { COMMON = 4, THEN_PATH = 6, ELSE_PATH = 2, LOOP_BODY = 3 };

typedef struct {
    unsigned long issued; /* 워프가 발행한 명령 수 */
    unsigned long active; /* 발행마다 켜져 있던 레인 수의 합 */
} Count;

static void issue(Count *c, uint32_t mask, unsigned instructions) {
    if (mask == 0) return; /* 아무 레인도 가지 않는 경로는 건너뛴다 */
    c->issued += instructions;
    c->active += (unsigned long)__builtin_popcount(mask) * instructions;
}

/* 워프 하나에서 값이 step보다 큰 레인만 켠 마스크 */
static uint32_t lanes_above(const int *warp, int step) {
    uint32_t mask = 0;
    for (int lane = 0; lane < LANES; lane++)
        mask |= (uint32_t)(warp[lane] > step) << lane;
    return mask;
}

static Count run_if(const int *taken) {
    Count c = {0, 0};
    for (int base = 0; base < THREADS; base += LANES) {
        uint32_t mask = lanes_above(taken + base, 0);
        issue(&c, UINT32_MAX, COMMON);
        issue(&c, mask, THEN_PATH);
        issue(&c, ~mask, ELSE_PATH);
    }
    return c;
}

static Count run_loop(const int *trips) {
    Count c = {0, 0};
    for (int base = 0; base < THREADS; base += LANES)
        for (int step = 0; lanes_above(trips + base, step) != 0; step++)
            issue(&c, lanes_above(trips + base, step), LOOP_BODY);
    return c;
}

static void report(const char *name, Count c) {
    printf("%s: 발행 %lu, 레인 활용률 %.1f%%\n", name, c.issued,
           100.0 * (double)c.active / ((double)c.issued * LANES));
}

int main(void) {
    static int grouped[THREADS], alternating[THREADS], single[THREADS];
    static int mixed[THREADS], sorted[THREADS];
    for (int i = 0; i < THREADS; i++) {
        grouped[i] = i < THREADS / 2;
        alternating[i] = i % 2 == 0;
        single[i] = i % LANES == 0;
        mixed[i] = i % LANES + 1;  /* 워프마다 1~32회가 섞인다 */
        sorted[i] = i / LANES + 1; /* 워프 안에서는 횟수가 같다 */
    }
    report("분기, 같은 방향끼리 모음", run_if(grouped));
    report("분기, 한 칸씩 교차", run_if(alternating));
    report("분기, 워프마다 한 레인만 참", run_if(single));
    report("반복, 횟수가 섞임", run_loop(mixed));
    report("반복, 횟수로 정렬", run_loop(sorted));
    return 0;
}
```

```text
분기, 같은 방향끼리 모음: 발행 256, 레인 활용률 100.0%
분기, 한 칸씩 교차: 발행 384, 레인 활용률 66.7%
분기, 워프마다 한 레인만 참: 발행 384, 레인 활용률 51.0%
반복, 횟수가 섞임: 발행 3072, 레인 활용률 51.6%
반복, 횟수로 정렬: 발행 1584, 레인 활용률 100.0%
```

앞의 두 줄은 참인 스레드 수가 같으므로 실제로 한 일의 양도 같다. 모아 둔 배치에서는 워프마다 한 경로만 실행하고, 교차 배치에서는 모든 워프가 두 경로를 실행한다. 반복문 두 줄도 반복 횟수의 총합이 같고 워프에 나뉜 모양만 다르다.

여기서 오해 두 가지가 풀린다. 첫째, 분기문이 있다고 느려지는 것이 아니다. 워프 안의 방향이 같으면 발산 비용이 없고, 다른 워프가 다른 방향으로 가는 것도 상관없다. 둘째, 데이터를 정렬하면 빨라지는 현상이 CPU와 GPU에서 모두 나타날 수 있지만 원인이 다르다. CPU에서는 분기 예측이 잘 맞기 때문이고, GPU에서는 마스크가 가득 차기 때문이다.

실제 컴파일러는 짧은 분기를 조건부 실행(predication)으로 바꾸기도 한다. 이때는 마스크가 빈 경로의 명령도 발행될 수 있어 위의 건너뛰기 모델과 비용이 다르다.

## 공유 메모리와 HBM 사이의 대역폭 격차

워프가 읽는 데이터는 레지스터, SM 안의 공유 메모리와 캐시, GPU 전체가 쓰는 L2 캐시와 HBM에 나뉘어 있다. GPU의 공유 메모리(shared memory, SMEM)는 한 블록의 스레드들이 함께 쓰는 온칩 SRAM이다. 프로세스끼리 메모리를 공유하는 운영체제 기능과 이름만 같다. 캐시와 달리 무엇을 올리고 언제 덮어쓸지를 코드가 정한다. 블록 안의 여러 스레드가 같은 위치를 읽고 쓰면 장벽 같은 [동기화](/posts/cs-synchronization/)도 필요하다.

HBM(high bandwidth memory)은 DRAM 칩을 쌓고 매우 넓은 인터페이스로 GPU와 연결한 메모리다. 넓은 통로로 대역폭을 얻을 뿐, 지연 시간이 SRAM 수준으로 짧아지지는 않는다. [FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/)이 제시한 계층에서는 SRAM이 19 TB/s에 20 MB, HBM이 1.5 TB/s에 40 GB다. 대역폭은 SRAM이 약 12.7배 높고 용량은 HBM이 2,000배 크다. 공유 메모리는 SM마다 따로 있으므로 GPU 전체의 합계 용량을 한 블록이 쓸 수도 없다.

공유 메모리에 올리는 것만으로는 이득이 없다. 한 번 읽고 버릴 데이터는 어디에 두든 HBM에서 한 번 가져와야 한다. 올린 데이터를 여러 번 써야 HBM 전송이 준다. FlashAttention이 K·V 블록을 온칩에 올린 채 Q 블록들과 계산하고, $N\times N$ 중간 행렬을 HBM에 만들지 않는 것이 이 원리다.

접근하는 모양도 전송량을 바꾼다. 워프의 32개 레인이 연속된 4 B 값을 하나씩 읽으면 합해서 128 B의 연속 구간이다. 레인마다 멀리 떨어진 주소를 읽으면 쓰는 값은 똑같이 128 B지만, 전송 단위마다 버려지는 바이트가 딸려 온다. 전송 단위의 크기는 GPU 세대와 메모리 계층에 따라 다르다.

## 연산 강도가 상한을 고르는 루프라인

커널이 $W$번의 부동소수점 연산(FLOP)을 하고 메모리와 $Q$바이트를 주고받는다고 하자. 장치의 최대 연산 성능이 $P$, 메모리 대역폭이 $B$이면 연산에는 적어도 $W/P$초, 전송에는 적어도 $Q/B$초가 걸린다. 둘이 완전히 겹쳐 진행되어도 전체 시간은 긴 쪽보다 짧을 수 없다.

$$
T \ge \max\left(\frac{W}{P},\ \frac{Q}{B}\right)
$$

양변의 역수에 $W$를 곱하면 성능의 상한이 된다.

$$
\frac{W}{T} \le \min\left(P,\ I B\right), \qquad I = \frac{W}{Q}
$$

$I$가 **연산 강도**(operational intensity)이며 단위는 FLOP/B다. 분모는 프로그램이 읽는 바이트가 아니라 캐시와 공유 메모리를 거치고도 남아 실제로 메모리와 오간 바이트다. 같은 알고리즘도 타일링으로 재사용을 늘리면 강도가 올라간다. 두 상한이 만나는 $I^*=P/B$가 전환점이다.

이후 계산에는 특정 제품이 아닌 가정한 장치를 쓴다. $P$는 800 TFLOPS(초당 $8\times10^{14}$ FLOP), $B$는 4 TB/s다. 전환점은 200 FLOP/B다.

```text
상한 (TFLOPS, 로그 축)
 800 |              +-------------------  연산에 묶임
     |           /
     |        /
     |     /        대역폭에 묶임
   4 |  /
     +--+-----------+-------------------
        1          200     연산 강도 (FLOP/B, 로그 축)
```

$m\times k$ 행렬과 $k\times n$ 행렬의 곱을 넣어 보자. 출력 원소 하나는 곱셈 $k$번과 누적 덧셈 $k$번이므로 전체는 $2mkn$ FLOP이다. 두 입력과 출력의 모든 원소가 HBM을 한 번씩만 오간다고 하면, 원소 크기 $s$바이트에 대해 다음을 얻는다.

$$
I = \frac{2mkn}{s\,(mk + kn + mn)}
$$

$s=2$인 정방 행렬곱은 $I=n/3$이다. 크기에 비례해 강도가 오르고, $n=600$에서 전환점 200에 닿는다. 반면 $n=1$인 행렬벡터곱은 $mk/(mk+k+m)$이라 행렬을 아무리 키워도 1 FLOP/B를 넘지 못한다. 상한은 4 TFLOPS, 최대 성능의 0.5%다. 행렬의 각 원소를 읽어 한 번 곱하고 버리기 때문이다.

```python
PEAK = 800 * 10**12      # FLOP/s, 가정한 장치
BANDWIDTH = 4 * 10**12   # B/s, 가정한 장치
ITEM = 2                 # 원소 하나의 바이트 수


def work_and_traffic(m, k, n):
    """(m, k) 행렬과 (k, n) 행렬의 곱. 원소마다 HBM을 한 번만 오간다."""
    flop = 2 * m * k * n
    traffic = ITEM * (m * k + k * n + m * n)
    return flop, traffic


def compute_bound(m, k, n):
    """연산 시간이 전송 시간 이상인가. 정수로 비교해 반올림을 피한다."""
    flop, traffic = work_and_traffic(m, k, n)
    return flop * BANDWIDTH >= traffic * PEAK


def report(name, m, k, n):
    flop, traffic = work_and_traffic(m, k, n)
    intensity = flop / traffic
    bound = min(PEAK, intensity * BANDWIDTH) / 1e12
    limit = "연산" if compute_bound(m, k, n) else "대역폭"
    print(f"{name}: {intensity:.2f} FLOP/B, 상한 {bound:.1f} TFLOPS, {limit}")


report("행렬벡터곱 1024", 1024, 1024, 1)
report("행렬벡터곱 16384", 16384, 16384, 1)
report("정방 행렬곱 256", 256, 256, 256)
report("정방 행렬곱 4096", 4096, 4096, 4096)
report("가중치 4096 x 토큰 32개", 4096, 4096, 32)
report("가중치 4096 x 토큰 2048개", 4096, 4096, 2048)

print("전환점:", PEAK // BANDWIDTH, "FLOP/B")
size = next(n for n in range(1, 10_000) if compute_bound(n, n, n))
tokens = next(t for t in range(1, 10_000) if compute_bound(4096, 4096, t))
print("연산에 묶이는 최소 정방 크기:", size)
print("연산에 묶이는 최소 토큰 수:", tokens)
```

```text
행렬벡터곱 1024: 1.00 FLOP/B, 상한 4.0 TFLOPS, 대역폭
행렬벡터곱 16384: 1.00 FLOP/B, 상한 4.0 TFLOPS, 대역폭
정방 행렬곱 256: 85.33 FLOP/B, 상한 341.3 TFLOPS, 대역폭
정방 행렬곱 4096: 1365.33 FLOP/B, 상한 800.0 TFLOPS, 연산
가중치 4096 x 토큰 32개: 31.51 FLOP/B, 상한 126.0 TFLOPS, 대역폭
가중치 4096 x 토큰 2048개: 1024.00 FLOP/B, 상한 800.0 TFLOPS, 연산
전환점: 200 FLOP/B
연산에 묶이는 최소 정방 크기: 600
연산에 묶이는 최소 토큰 수: 222
```

원소가 한 번씩만 오간다는 가정은 재사용의 상한이다. $b\times b$ 출력 타일을 온칩에 두고 누적하면서 타일곱마다 두 입력 타일을 HBM에서 새로 읽는다면, $2b^3$ FLOP에 $2b^2$개 원소를 읽는다. $s=2$일 때 출력 쓰기를 빼도 $b/2$ FLOP/B이므로 $b=128$이면 64다. 큰 행렬곱도 한 단계 타일링만으로는 전환점 200에 못 미칠 수 있고, L2 캐시에서 여러 SM이 입력을 나눠 쓰는 재사용이 더 필요하다.

루프라인은 실행 유닛마다 따로 그려야 한다. 행렬곱 전용인 텐서 코어와 범용 CUDA 코어는 최대 성능이 크게 다르므로 전환점도 다르다. QServe의 사례가 그렇다. 디코딩 어텐션은 CUDA 코어에서 돌고, INT4 값 하나를 푸는 데 5회의 연산이 든다. 1바이트에 값이 2개 있으니 10 Ops/Byte이고, A100 FP32 CUDA 코어의 전환점 9.8을 넘는다. QServe는 FP16으로 바꿔 연산 상한을 두 배로 올리고 역양자화를 원소당 2회, 곧 4 Ops/Byte로 줄였다. 다른 최적화까지 더한 커널은 0.28 ms로 KV8보다 빠르다.

## prefill은 연산에, decode는 대역폭에 묶인다

prefill은 프롬프트의 토큰 여러 개를 한 번의 순전파로 처리한다. decode는 순전파 한 번에 요청마다 토큰 하나를 처리한다. 둘은 같은 가중치를 쓰지만 한 번 읽은 가중치를 몇 개의 토큰에 쓰는지가 다르다.

모든 가중치가 토큰마다 한 번씩 쓰이는 모델을 가정하자. 파라미터 하나는 토큰마다 곱셈 한 번과 덧셈 한 번에 쓰인다. 파라미터가 $N_p$개이고 순전파 한 번에 토큰 $t$개를 처리하면 연산은 $2N_pt$ FLOP, 가중치 전송은 $sN_p$바이트다. 연산 강도는 $2t/s$이고, 2바이트 가중치에서는 $t$와 같다.

$N_p=7\times10^9$이면 가중치는 14 GB다. 가정한 장치에서 가중치만 센 시간은 다음과 같다.

| 순전파 | 토큰 수 | 연산 시간 | 전송 시간 | 시간의 하한 | 묶인 자원 |
|---|---:|---:|---:|---:|---|
| decode, 요청 1개 | 1 | 0.0175 ms | 3.5 ms | 3.5 ms | 대역폭 |
| decode, 요청 32개 | 32 | 0.56 ms | 3.5 ms | 3.5 ms | 대역폭 |
| decode, 요청 200개 | 200 | 3.5 ms | 3.5 ms | 3.5 ms | 전환점 |
| prefill, 토큰 2048개 | 2048 | 35.84 ms | 3.5 ms | 35.84 ms | 연산 |

요청 하나의 decode는 연산이 0.0175 ms면 끝나지만 가중치를 읽느라 3.5 ms가 걸린다. 초당 약 286토큰이 상한이고, 연산 성능이 두 배인 GPU를 써도 이 값은 그대로다. prefill은 반대로 대역폭을 두 배로 늘려도 하한이 줄지 않는다. 요청 32개를 묶은 decode의 하한이 요청 1개와 같다는 점이 배치 처리의 근거다.

층마다 입력과 출력 활성값도 HBM을 오간다고 하면 차원 $d$인 정방 가중치의 강도는 $dt/(d+2t)$가 된다. $d=4096$일 때 전환점에 닿는 토큰 수는 200에서 222로 밀린다. 토큰 2,048개에서는 강도가 1,024이므로 결론은 같다.

어텐션은 배치로도 해결되지 않는다. 질의 길이 $q$, KV 길이 $\ell$, 헤드 차원 $d$에서 점수 계산과 값의 가중합은 각각 $2q\ell d$ FLOP이다. 읽고 쓰는 것은 Q와 출력의 $2qd$개, K와 V의 $2\ell d$개 원소다. softmax 연산을 빼고 정리하면 다음과 같다.

$$
I = \frac{4q\ell d}{s\,(2qd + 2\ell d)} = \frac{2}{s}\cdot\frac{q\ell}{q+\ell}
$$

$s=2$이면 $q=\ell=2048$인 prefill은 1,024 FLOP/B이고, $q=1$인 decode는 KV가 아무리 길어도 1 FLOP/B에 못 미친다. 요청 $b$개를 묶으면 각자 자기 KV를 읽으므로 분자와 분모가 함께 $b$배가 되어 강도가 변하지 않는다. [FlashInfer](/posts/flashinfer-efficient-and-customizable-attention/)도 같은 식으로 디코딩 어텐션의 강도가 질의 길이에 묶인다고 설명한다. GQA처럼 질의 헤드 $g$개가 KV 헤드 하나를 나눠 쓰면 $q$ 자리에 $gq$가 들어가 강도가 거의 $g$배로 오른다.

KV를 읽는 시간도 작지 않다. [광학 CXL 메모리 리뷰](/posts/photonic-cxl-memory-appliance/)의 LLaMA 70B 예시는 BF16, 80개 층, KV 헤드 8개, 헤드 차원 128이다. 토큰 하나의 K와 V는 $2\times80\times8\times128\times2=327{,}680$ B, 약 328 KB다. 문맥이 10,000토큰이면 약 3.28 GB이고, 4 TB/s로 읽는 데 약 0.82 ms가 든다. 요청 16개라면 decode 한 스텝마다 KV에만 약 13.1 ms가 필요하다.

양자화의 효과도 어느 자원에 묶였는지에 따라 다르다. 가중치를 1바이트로 줄이면 위 표의 전송 시간은 1.75 ms가 되어 요청 1개의 decode 상한이 두 배가 된다. 연산에 묶인 prefill은 계산 정밀도와 유닛이 그대로라면 하한이 줄지 않는다. 비트 수를 줄일 때의 오차는 [부동소수점과 양자화](/posts/cs-floating-point/)에서 다룬다.

## 점유율 100%와 연산 활용률 0.5%가 함께 나오는 이유

GPU가 바쁜 정도를 나타내는 수치는 여러 가지이고 분모가 서로 다르다.

- `nvidia-smi`의 GPU-Util은 표본 구간 중 커널이 하나 이상 실행되고 있던 시간의 비율이다. 요청 1개의 decode 커널이 쉬지 않고 이어지면 100%에 가깝다.
- 점유율(occupancy)은 SM에 상주할 수 있는 최대 워프 수 대비 실제로 상주한 워프 수다.
- 연산 활용률은 최대 연산 성능 대비 실제 성능이다. 앞의 decode는 $0.0175/3.5=0.5\%$를 넘지 못한다.

GPU-Util 100%와 연산 활용률 0.5%는 모순이 아니다. 앞의 값은 커널이 있었는지를, 뒤의 값은 연산기가 일했는지를 잰다.

점유율은 레지스터 사용량에 좌우된다. SM의 레지스터 파일이 256 KiB, 레지스터 하나가 4 B, 상주 한도가 워프 64개라고 가정하자. 스레드당 레지스터가 $r$개면 워프 하나는 $32\times4\times r$바이트를 쓰므로 $2048/r$개의 워프가 들어간다. 마지막 열은 처음에 쓴 $L=400$, $k=20$ 모델의 결과다.

| 스레드당 레지스터 | 워프당 용량 | 상주 워프 | 점유율 | 발행기 이용률 |
|---:|---:|---:|---:|---:|
| 32 | 4 KiB | 64 | 100% | 100% |
| 64 | 8 KiB | 32 | 50% | 100% |
| 128 | 16 KiB | 16 | 25% | 76.2% |
| 256 | 32 KiB | 8 | 12.5% | 38.1% |

이 조건에서는 워프 21개면 지연이 모두 숨겨진다. 점유율을 50%에서 100%로 올려도 얻는 것이 없고, 25%에서는 모자란다. 점유율은 지연을 숨길 여유를 나타낼 뿐 성능 자체가 아니다. 실제 SM은 블록 단위로 자원을 배정하고 공유 메모리 용량도 함께 제한하므로 표보다 상주 워프가 적을 수 있다.

SM 자체가 비는 경우도 있다. 블록을 배치와 헤드 수만큼만 만들면 배치 1, 헤드 16에서 블록은 16개다. SM이 148개인 GPU라면 132개에는 일이 없다. FlashAttention-2는 시퀀스 길이 축으로도 일을 나눠 이 문제를 줄인다.

루프라인의 상한과 실제 성능도 벌어진다. FlashInfer의 측정에서 H100의 MHA 디코딩 커널은 길이가 일정할 때 대역폭의 73%를 썼다. 길이 분포가 치우치면 FlashAttention의 활용률은 53%까지 내려갔다. 블록 사이의 부하 불균형은 $W$와 $Q$만 보는 모델에 나타나지 않는다.

상한이 되는 자원이 HBM과 행렬곱 유닛만 있는 것도 아니다. [FlashAttention-4](/posts/flashattention-4-algorithm-and-kernel-pipelining/)는 128×128 타일을 처리하는 사이클을 자원별로 센다. 헤드 차원 128에서 B200의 SM 하나에 드는 값은 다음과 같다.

| 자원 | 계산 | 사이클 |
|---|---|---:|
| 텐서 코어 행렬곱 두 번 | 4 × 128 × 128 × 128 / 8192 | 1024 |
| 지수 함수 유닛 | 128 × 128 / 16 | 1024 |
| 공유 메모리 읽기 | 3 × 128 × 128 × 128 / 8192 | 768 |

텐서 코어 처리량이 절반인 H100의 4096을 넣으면 행렬곱만 2,048사이클로 늘어난다. 텐서 코어가 두 배 빨라지면서 지수 함수 유닛이 나란히 병목이 된 것이다. 셋이 완전히 겹치면 하한이 1,024사이클이지만 하나씩 차례로 하면 2,816사이클이다. 루프라인은 겹침을 가정할 뿐이고, 실제로 겹치게 만드는 것은 커널의 몫이다.

## 명령을 큐에 넣고 먼저 돌아오는 호스트

GPU 커널을 실행하는 호출은 대개 커널이 끝나기 전에 돌아온다. 호스트인 CPU는 명령을 스트림(stream)이라는 큐에 넣고 다음 코드로 넘어간다. 장치는 한 스트림의 명령을 넣은 순서대로 실행한다. 서로 다른 스트림 사이에는 이벤트 등으로 정하지 않는 한 순서가 보장되지 않는다. 제출과 완료를 나누는 점은 [비동기 I/O](/posts/cs-io-async/)와 같다.

커널 하나를 준비해 제출하는 데 20 µs, 실행에 100 µs가 걸린다고 가정하고 네 개를 보내 보자. 장치의 시작 시각은 제출이 끝난 시각과 앞 커널이 끝난 시각 중 늦은 쪽이다.

| 커널 | 제출 완료 | 장치 시작 | 장치 종료 |
|---:|---:|---:|---:|
| 0 | 20 µs | 20 µs | 120 µs |
| 1 | 40 µs | 120 µs | 220 µs |
| 2 | 60 µs | 220 µs | 320 µs |
| 3 | 80 µs | 320 µs | 420 µs |

호스트는 80 µs에 제출을 마치고, 전체는 420 µs에 끝난다. 커널마다 완료를 기다리면 준비 시간이 실행 시간과 겹치지 못해 $4\times(20+100)=480$ µs가 된다. 준비 시간을 $h$, 실행 시간을 $g$, 커널 수를 $n$이라 하면 비동기 실행의 전체 시간은 $h+(n-1)\max(h,g)+g$다.

커널이 5 µs로 짧으면 상황이 바뀐다. 전체는 85 µs이고 장치가 일한 시간은 20 µs, 약 23.5%다. 이때 병목은 GPU가 아니라 호스트의 제출 속도다. 여러 커널의 실행 순서를 한 번 캡처해 재생하는 CUDA Graph는 이 제출 비용을 줄인다. FlashInfer는 재생할 때 포인터가 고정된다는 제약에 맞춰, 스텝마다 바뀌는 계획을 고정된 버퍼에 비동기로 복사한다.

다음 프로그램은 장치를 스레드 하나로, 스트림을 용량이 정해진 큐로 흉내 낸다. 첫 커널을 일부러 붙잡아 두고 제출과 완료가 분리되는 것을 센다.

```java
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.Semaphore;
import java.util.concurrent.atomic.AtomicInteger;

class Main {
    /** 제출한 순서대로 명령을 하나씩 실행하는 장치 스트림. */
    static final class Stream {
        final ArrayBlockingQueue<Runnable> queue;
        final AtomicInteger completed = new AtomicInteger();
        final Thread device = new Thread(this::drain);
        private boolean open = true; // 장치 스레드만 바꾼다
        int hostWaits = 0;           // 호스트 스레드만 바꾼다
        Stream(int capacity) { queue = new ArrayBlockingQueue<>(capacity); }

        private void drain() {
            try {
                while (open) queue.take().run();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }

        void launch(Runnable kernel) throws InterruptedException {
            queue.put(() -> { kernel.run(); completed.incrementAndGet(); });
        }

        void synchronize() throws InterruptedException {
            Semaphore fence = new Semaphore(0);
            queue.put(fence::release); // 앞선 명령이 끝나야 실행된다
            fence.acquire();
            hostWaits++;
        }

        void close() throws InterruptedException {
            queue.put(() -> open = false);
            device.join();
        }
    }

    public static void main(String[] args) throws InterruptedException {
        int[] adds = {1, 2, 3, 4, 5, 6}; // 커널마다 더할 값
        long[] memory = {1}; // 장치 메모리. 호스트는 동기화 뒤에만 읽는다
        Semaphore started = new Semaphore(0), gate = new Semaphore(0);
        Stream stream = new Stream(adds.length);
        stream.device.start();

        stream.launch(() -> { started.release(); gate.acquireUninterruptibly(); });
        started.acquire(); // 첫 커널이 큐를 떠나 장치에서 실행 중이다
        for (int add : adds) stream.launch(() -> memory[0] = 2 * memory[0] + add);
        System.out.println("제출한 커널: " + (adds.length + 1) + ", 끝난 커널: " + stream.completed.get());
        System.out.println("큐에 남은 자리: " + stream.queue.remainingCapacity());
        gate.release();
        stream.synchronize();
        long once = memory[0];
        System.out.println("마지막에만 동기화: 값 " + once + ", 호스트 대기 " + stream.hostWaits + "회");

        stream.hostWaits = 0;
        stream.launch(() -> memory[0] = 1);
        for (int add : adds) {
            stream.launch(() -> memory[0] = 2 * memory[0] + add);
            stream.synchronize();
        }
        System.out.println("커널마다 동기화: 값 " + memory[0] + ", 호스트 대기 " + stream.hostWaits + "회");
        System.out.println("두 방식의 값이 같은가: " + (once == memory[0]));
        stream.close();
    }
}
```

```text
제출한 커널: 7, 끝난 커널: 0
큐에 남은 자리: 0
마지막에만 동기화: 값 184, 호스트 대기 1회
커널마다 동기화: 값 184, 호스트 대기 6회
두 방식의 값이 같은가: true
```

첫 커널이 붙잡힌 동안에도 호스트는 나머지를 모두 제출한다. 다만 큐의 용량은 유한하다. 이 프로그램에서 자리가 찬 뒤 하나를 더 넣으면 제출 자체가 기다리게 된다. 커널의 계산은 순서가 바뀌면 값이 달라지는 식이지만, 한 스트림의 순서가 지켜지므로 동기화를 마지막에 한 번만 해도 결과가 같다.

비동기 실행을 잊으면 결과를 잘못 읽는다. 커널 호출 앞뒤의 호스트 시각만 재면 실행 시간이 아니라 제출 시간이 나온다. 시간을 재려면 끝 시각을 읽기 전에 `cudaStreamSynchronize` 같은 동기화를 하거나 장치의 이벤트를 써야 한다. 반대로 PyTorch의 `.item()`처럼 장치의 값을 호스트로 가져오는 코드는 동기화 지점이 된다. 매 스텝 손실을 출력하는 한 줄이 호스트와 장치의 겹침을 없앨 수 있다. 비동기 복사가 끝나기 전에 호스트가 원본 버퍼를 고치면 경쟁 상태(race condition)가 된다.

## 논문 속 커널에서 다시 만나는 상한

- [QServe](/posts/qserve-w4a8kv4-quantization-and-system-co-design/)는 KV4 어텐션이 느려진 원인을 CUDA 코어의 루프라인 전환점으로 설명하고, 연산 상한을 올리면서 역양자화의 연산 강도를 낮춘다.
- [FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/)은 K·V 블록을 온칩에 올려 재사용하고 여러 연산을 한 커널에 융합해 HBM 왕복을 줄인다.
- [FlashAttention-4](/posts/flashattention-4-algorithm-and-kernel-pipelining/)는 텐서 코어, 지수 함수 유닛, 공유 메모리의 사이클을 타일 단위로 비교해 B200에서 옮겨 간 병목을 찾는다.
- [FlashInfer](/posts/flashinfer-efficient-and-customizable-attention/)는 디코딩 어텐션의 연산 강도를 질의 길이로 설명하고, 같은 KV를 여러 질의가 함께 읽는 구조로 강도를 높인다.
- [광학 CXL 메모리 어플라이언스](/posts/photonic-cxl-memory-appliance/)는 KV 캐시를 GPU 밖의 메모리에 두며, 총 광 대역폭 115 Tbps와 PCIe Gen6에 묶인 호스트의 단방향 대역폭 128 GB/s를 구분한다.

## 참고문헌

- Erik Lindholm, John Nickolls, Stuart Oberman 외, *NVIDIA Tesla: A Unified Graphics and Computing Architecture*, IEEE Micro 2008. <https://doi.org/10.1109/MM.2008.31>
- Samuel Williams, Andrew Waterman, David Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, Communications of the ACM 2009. <https://doi.org/10.1145/1498765.1498785>
- Tri Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, arXiv 2023. <https://arxiv.org/abs/2307.08691>
- NVIDIA, *CUDA Programming Guide*, 공식 문서. <https://docs.nvidia.com/cuda/cuda-programming-guide/>
