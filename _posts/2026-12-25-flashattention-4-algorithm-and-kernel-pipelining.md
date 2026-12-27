---
title: "FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling"
seo_title: "FlashAttention-4 논문 리뷰: Blackwell GPU에 맞춘 어텐션"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/flashattention-4-algorithm-and-kernel-pipelining/
categories:
  - AI
  - Paper Review
tags: [paper-review, flashattention, attention, gpu-kernel, blackwell]
description: "Blackwell B200에서 텐서 코어 처리량만 두 배가 되고 지수 유닛·공유 메모리는 그대로인 비대칭을 루프라인으로 분석하고, 파이프라인 재설계·지수 함수 에뮬레이션·조건부 재스케일·2-CTA 역방향으로 대응한 FlashAttention-4를 정리한다."
related: [flashattention-fast-and-memory-efficient-exact-a, attention-is-all-you-need]
paper:
  authors: "Ted Zadouri, Markus Hoehnerbach, Jay Shah, Vijay Thakkar, Tri Dao"
  venue: "arXiv 2026"
  institutions: ["Princeton University", "Together AI", "Meta", "Colfax Research", "Georgia Institute of Technology"]
  code: "https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute"
---

FlashAttention-4는 Blackwell 세대 데이터센터 GPU(B200, GB200)에 맞춰 어텐션(attention) 커널을 다시 설계한 논문이다. B200의 BF16 텐서 코어(tensor core) 처리량은 H100의 두 배다. 반면 공유 메모리(shared memory, SMEM) 대역폭과 지수 함수 유닛의 처리량은 그대로다. 저자들은 루프라인(roofline) 분석으로 행렬곱이 아닌 자원이 병목이 되는 지점을 찾고, 순방향·역방향 파이프라인, 지수 함수 계산, online softmax 재스케일, 역방향의 2-CTA 행렬곱-누산(matrix multiply-accumulate, MMA) 모드를 각각 손본다. B200·BF16에서 cuDNN 9.13보다 최대 1.3배, Triton보다 최대 2.7배 빠르며, 최대 1613 TFLOPs/s(이론 최대의 71%)에 도달했다고 보고한다.

## B200에서 텐서 코어만 두 배가 되고 MUFU·SMEM은 그대로다

FlashAttention 계열은 GPU 세대마다 같은 어텐션 연산을 하드웨어에 맞게 재배치해 왔다. [FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/)은 타일링과 커널 퓨전(kernel fusion)으로, 중간 결과를 전역 메모리(GMEM, HBM)에 쓰고 다시 읽는 과정을 없앴다. FlashAttention-2는 시퀀스 길이 축으로 병렬화해 GPU 점유율(occupancy)을 높였다. FlashAttention-3는 Hopper(H100)의 비동기 실행을 워프 특화(warp specialization)로 활용하고 FP8을 지원했다. SageAttention 계열은 INT8, INT4/FP8, FP4 양자화로 속도를 얻었지만, 논문은 이 연구들이 주로 소비자용 GPU를 겨냥한다고 본다. 한편 데이터센터에는 B200·GB200 같은 Blackwell 시스템이 빠르게 배치되고 있다. 기존 어텐션 구현을 이 하드웨어로 그대로 옮기면 성능을 상당 부분 활용하지 못하고, Hopper MMA 명령이 상위 호환되지 않아 아예 실행할 수 없는 경우도 있다. 벤치마크 절의 각주도 FlashAttention-3가 B200에서 실행되지 않는다고 밝힌다.

| 항목 | H100 (Hopper) | B200·GB200 (Blackwell) |
|---|---|---|
| BF16 텐서 코어 (SM당, 클럭당) | 4096 ops (GPU 전체 1 PFLOPS) | 8192 ops (GPU 전체 2.25 PFLOPS) |
| MUFU 지수 함수 (SM당, 클럭당) | 16 ops | 16 ops |
| SMEM 읽기 (SM당, 클럭당) | 128 B | 128 B |
| MMA 명령 타일 | 64×N | 128×N (보통 N=128 또는 256) |
| MMA 출력 위치 | 레지스터 | 텐서 메모리(TMEM), 비동기 기록 |

논문은 2.25 PFLOPS를 1850 MHz 클럭과 148개 SM으로 나눠 SM당 클럭당 8192 연산이라는 값을 제시한다. MUFU(multifunction unit)는 지수 함수를 계산하는 유닛이다. B300·GB300은 지수 함수 처리량을 32 ops/clock/SM으로 두 배 늘렸지만, 논문은 집필 시점에 이 GPU들이 널리 보급되지 않았다고 적는다. SMEM 읽기 처리량은 마이크로벤치마크로 측정한 값이며 Hopper와 같다. 결과적으로 같은 타일을 처리할 때 MMA 사이클만 절반으로 줄고, 지수 함수와 SMEM 읽기 사이클은 그대로 남는다. 이후의 설계는 모두 이 비대칭을 전제로 한다.

Blackwell에는 새 기능도 추가되었다. 텐서 메모리(tensor memory, TMEM)는 SM당 256 KB인 온칩 메모리로, 텐서 코어 연산의 중간 결과를 담기 위해 만들어졌다. TMEM은 워프 동기식(warp-synchronous)이고 텐서 코어와 밀접하게 결합되어 있어, MMA 유닛이 레지스터를 거치지 않고 출력을 TMEM에 바로 기록한다. 덕분에 Hopper 커널을 괴롭히던 레지스터 압박이 줄고 더 큰 타일을 쓸 수 있다. 대신 TMEM은 32열(16 KB) 단위로 할당되며, 할당·해제·데이터 이동을 프로그래머가 직접 관리해야 한다. 레지스터는 스레드당 최대 256개다. MMA가 출력을 TMEM에 비동기로 쓰기 때문에 MMA 유닛은 레지스터 기록을 기다리며 멈추지 않는다. 이 성질이 다음 절들에서 다룰 연산 겹치기의 기반이다.

이 절에 쓰인 원리는 [GPU 실행 모델과 메모리 대역폭](/posts/cs-gpu-execution/)에서 다룬다.

## 순방향 128×128 타일에서 지수 유닛이 MMA와 같은 1024사이클이 되는 계산

한 헤드에 대해 $Q, K, V \in \mathbb{R}^{N\times d}$($N$은 시퀀스 길이, $d$는 헤드 차원)일 때 순방향은 다음과 같다.

$$
S = \alpha QK^\top \in \mathbb{R}^{N\times N},\quad P = \mathrm{softmax}(S) \in \mathbb{R}^{N\times N},\quad O = PV \in \mathbb{R}^{N\times d},\quad \alpha = 1/\sqrt{d}
$$

softmax는 행 단위로 적용하고, 수치 안정성을 위해 $\mathrm{rowmax}(S)$를 뺀다. 3장의 루프라인은 Q 쪽 $M$행과 K 쪽 $N$행으로 이루어진 타일 하나에 드는 사이클을 센다. 같은 글자 $N$이 2.1절에서는 시퀀스 길이를, 3장에서는 타일 크기를 뜻한다.

**MMA.** 순방향의 한 반복에는 MMA가 두 번 있다. $QK^\top$는 $M\times d$와 $d\times N$으로 $M\times N$을 만들고, $PV$는 $M\times N$과 $N\times d$로 $M\times d$를 만든다. 각각 $2MNd$ FLOPs이고, SM당 사이클당 8192 FLOPs를 처리하므로 다음과 같다.

$$
T_{\mathrm{MMA}} = \frac{4MNd}{8192}\ \text{cycles} \tag{1}
$$

**SMEM.** MMA 명령 하나가 128×128 타일을 다루므로 $M\times N$ 출력에는 $\lceil M/128\rceil\lceil N/128\rceil$개의 명령이 필요하다. 명령마다 SMEM 피연산자를 다시 읽는다는 점이 중요하다. $QK^\top$는 두 피연산자를 모두 SMEM에서 읽는 SS(shared-shared) MMA다. 명령마다 Q의 $128\times d$ 조각과 $K^\top$의 $d\times128$ 조각을 읽으므로 총 $\lceil M/128\rceil\lceil N/128\rceil\cdot 256d$ 원소를 읽는다. $PV$는 피연산자 A(P)를 TMEM에서, B(V)를 SMEM에서 읽는 TS(tensor-shared) MMA다. $\lceil M/128\rceil\lceil d/128\rceil$개의 명령이 각각 V의 $N\times128$ 조각을 읽으므로 총 $\lceil M/128\rceil\lceil d/128\rceil\cdot128N$ 원소가 된다. 원소당 2바이트(BF16), 대역폭 128 B/cycle을 적용하고 $M, N, d$가 128의 배수라고 가정하면, 원문 식 (2)는 결과를 $T_{\mathrm{smem}} = 3MNd/8192$ cycles로 정리한다. 위 원소 수에서 이 결과까지를 계산 순서로 풀어쓰면 다음과 같다.

$$
\frac{2}{128}\left(\frac{MN}{128^2}\cdot256d + \frac{Md}{128^2}\cdot128N\right) = \frac{2}{128}\cdot\frac{384\,MNd}{128^2} = \frac{3MNd}{8192}
$$

**지수 유닛.** softmax에는 $M\times N$개의 지수 연산이 필요하고, MUFU는 사이클당 16개를 처리한다.

$$
T_{\exp} = \frac{MN}{16}\ \text{cycles} \tag{3}
$$

| 자원 (cycles) | $M=N=d=128$ | $M=256,\ N=d=128$ |
|---|---:|---:|
| MMA | 1024 | 2048 |
| SMEM | 768 | 1536 |
| 지수 유닛 | 1024 | 2048 |

표는 원문 Table 1이다. 두 설정 모두 MMA와 지수 유닛이 같은 사이클로 가장 길고, SMEM은 그보다 짧다. 식 (1)과 (3)의 비를 취하면 $T_{\exp}/T_{\mathrm{MMA}} = 128/d$가 되어 $M, N$이 소거된다. 타일을 키우면 두 비용이 함께 늘 뿐이고, 둘의 비는 헤드 차원만으로 정해진다는 뜻이다. Table 1의 두 설정에서 두 값이 같은 것도 $d=128$이기 때문이다. 같은 단순 모델에 $d=64$를 넣으면 $T_{\mathrm{MMA}} = 4MN\cdot64/8192 = MN/32$로 $T_{\exp} = MN/16$의 절반이 된다. 다만 Table 1은 $d=128$인 두 설정만 다룬다. 세 자원은 서로 다른 하드웨어 유닛이므로, 완전히 겹쳐 돌면 타일 하나의 시간은 가장 긴 항에 가까워지고 직렬로 돌면 세 항의 합에 가까워진다고 읽을 수 있다.

저자들은 이 분석을 근거로 세 방향을 정한다. 첫째, 큰 타일을 쓰고 MMA와 softmax를 최대한 겹친다. 둘째, 다른 하드웨어 유닛으로 지수 함수 처리량을 늘린다. 셋째, 불필요한 비행렬곱 연산을 줄인다. 저자들은 이 분석이 FP 연산, 레지스터 대역폭, L2 대역폭을 고려하지 않은 단순화된 모델이지만 병목을 식별하는 데는 쓸 수 있다고 밝힌다.

## high·low 두 Q 타일을 엇갈려 돌리는 핑퐁과 TMEM의 S·P 배치

순방향은 FlashAttention-3와 비슷한 핑퐁(ping-pong) 스케줄을 따른다. 스레드 블록 하나가 출력 타일 두 개를 계산하며, 한 타일의 텐서 코어 연산이 도는 동안 다른 타일은 softmax를 계산한다. Hopper에서는 누산기(accumulator)가 레지스터에 있었고, 한 행을 네 스레드가 교차 배치로 나눠 가졌다. Blackwell에서는 128×128 누산기 타일이 TMEM에 있다. 그래서 128스레드 워프그룹(연속한 워프 4개) 하나가 타일 하나를 맡고, 스레드 하나가 한 행 전체를 처리하도록 배치한다. 한 행이 한 스레드 안에 있으므로 행 최댓값을 구할 때 워프 간 셔플(shuffle)이 필요 없고, 스레드당 통계 레지스터를 여러 개 둘 필요도 없다.

![FlashAttention-4 순방향 파이프라인](/assets/img/posts/flashattention-4-algorithm-and-kernel-pipelining/figure1.jpg){: w="700" }
_그림 1. 순방향 파이프라인(원문 Figure 1). 위첨자 H와 L은 high·low Q 타일(각 128 쿼리 토큰)을 가리킨다. 한 타일의 MMA와 다른 타일의 softmax가 시간축에서 엇갈리며, 상단에는 GEMM 하나에 512사이클, MUFU 지수 연산에 1024사이클이 든다는 단가가 적혀 있다._

| 워프그룹 | 역할 |
|---|---|
| softmax 워프그룹 2개 (각 128 스레드) | 각자 Q 타일 하나(128 쿼리 토큰)의 S를 행 단위로 처리 |
| correction 워프그룹 1개 | TMEM에 있는 출력 타일의 재스케일 |
| MMA·TMA 워프그룹 1개 | 텐서 코어와 TMA 유닛 구동 |

softmax 워프그룹은 먼저 한 행 전체를 레지스터로 읽고 최댓값을 구한다. 이어 최댓값을 빼고, 재스케일(rescale)하고, 지수를 취한 뒤 입력 정밀도로 변환한다. 마지막으로 행 합을 구한다. FlashAttention-3처럼 두 softmax 워프그룹은 지수 계산 구간인 임계 구역이 서로 겹치지 않도록 명시적으로 동기화한다. FlashAttention-3와 다른 점은 P를 레지스터 파일이 아닌 TMEM으로 넘긴다는 것이다. 그래서 출력 재스케일을 별도의 correction 워프그룹으로 떼어 내 임계 경로에서 뺄 수 있다.

TMEM 분할에도 제약이 있다. 출력 타일 두 개분을 항상 할당해야 하므로, 헤드 차원 128에서는 TMEM의 절반이 S와 P에 남는다. 이 공간에는 S 두 벌, 또는 FP16·BF16 입력 기준으로 P 네 벌이 들어간다. 그러면 선택지는 대략 두 가지다. S 한 칸과 P 두 칸을 두거나, P와 겹치는 S 두 칸을 두는 것이다. 논문은 후자를 택했다. 파이프라인을 시작하자마자 S 타일 두 개를 계산할 수 있고, correction 워프그룹에 재스케일 통계를 넘길 TMEM 여유도 남기 때문이다.

레지스터도 빠듯하다. TMEM에서 다시 읽지 않는 한, 스레드는 128원소 행 전체를 레지스터에 들고 있어야 한다. BF16 입력에서는 입력용으로 128개가 필요하고, 출력용으로 64개가 더 필요할 수 있으며, 기타·임시 레지스터도 든다. softmax 워프그룹 2개, correction 워프그룹 1개, MMA·TMA 워프그룹 1개를 함께 돌리므로 softmax에 레지스터를 충분히 배정하고 스필(spill)을 막는 것이 중요하다. 이를 위해 P를 두 번에 나눠 저장한다. 앞의 3/4을 먼저 저장해 해당 MMA를 시작시키고, 나머지 1/4은 따로 저장한다.

이 절에 쓰인 원리는 [메모리 계층과 지역성](/posts/cs-memory-hierarchy/)에서 다룬다.

## MUFU.EX2 옆에서 FMA로 2^x를 계산하는 다항식 에뮬레이션

MUFU의 처리량은 SM당 클럭당 16연산으로, 텐서 코어의 8192연산보다 훨씬 낮다. 저자들은 이 처리량을 보충하기 위해, MUFU와 병렬로 동작하는 부동소수점 FMA 유닛으로 $2^x$를 소프트웨어 에뮬레이션한다. 고전적인 Cody-Waite 범위 축소(range reduction)로 입력 범위를 줄인 뒤 다항식으로 근사한다.

$$
2^x = 2^{\lfloor x\rfloor}\,2^{x-\lfloor x\rfloor} \tag{4}
$$

정수부 $2^{\lfloor x\rfloor}$에는 IEEE 754 표현의 지수 필드가 곧 2의 거듭제곱이라는 점을 이용한다. 지수 비트에 대한 시프트와 덧셈으로 끝나므로 정수 ALU 명령으로 계산한다. 소수부 $x_{\mathrm{frac}} = x-\lfloor x\rfloor \in [0,1)$는 다항식으로 근사한다.

$$
2^{x_{\mathrm{frac}}} \approx \sum_{i=0}^{n} p_i\,x_{\mathrm{frac}}^i \tag{5}
$$

$p_0 = 1.0$으로 고정하므로 $x_{\mathrm{frac}}=0$에서 근사값이 $2^0=1$과 정확히 일치한다. 나머지 계수는 Sollya로 $[0,1)$ 위의 상대 오차를 최소화하도록 정하고, Horner 방식으로 FMA를 연쇄해 평가한다. 범위 축소 덕분에 다항식이 근사해야 할 구간은 길이 1의 $[0,1)$로 고정된다. 전체 절차는 다음과 같다.

1. 언더플로를 막기 위해 $x$를 $-127$ 이상으로 clamp한다.
2. 내림(round-down) 반올림 모드로 $x$에 $2^{23}+2^{22}$를 더했다가 다시 빼서 $\lfloor x\rfloor$를 얻는다.
3. $x_{\mathrm{frac}} = x - \lfloor x\rfloor$를 계산한다.
4. 식 (5)로 $2^{x_{\mathrm{frac}}}$를 평가한다.
5. $\lfloor x\rfloor$를 지수 필드 위치로 시프트하고 $2^{x_{\mathrm{frac}}}$의 가수(mantissa) 비트를 더해 결과를 합친다.

에뮬레이션에도 비용이 있다. 중간값과 계수를 담을 레지스터가 더 필요하고, 레지스터 대역폭을 더 소모하며, MUFU 명령보다 지연이 길다. 모든 지수 연산을 에뮬레이션하면 레지스터 압박이 커지고, 그 결과 스필이 생기면 처리량 이득이 상쇄될 수 있다. 그래서 softmax 행마다 일부 원소(10–25%)만 에뮬레이션하고, 나머지는 하드웨어 `MUFU.EX2`로 계산한다. 정확한 비율은 해당 타일 설정에서 MMA와 지수 연산 처리량의 비를 보고 실험적으로 조정한다.

| 방법 | FP32 최대 상대오차 | FP32 평균 상대오차 | BF16 최대 상대오차 | BF16 평균 상대오차 |
|---|---:|---:|---:|---:|
| 이상적 (FP64→BF16) | — | — | $3.89\times10^{-3}$ | $1.41\times10^{-3}$ |
| 하드웨어 `MUFU.EX2` | $1.41\times10^{-7}$ | $3.04\times10^{-8}$ | $3.89\times10^{-3}$ | $1.41\times10^{-3}$ |
| 3차 | $8.77\times10^{-5}$ | $5.43\times10^{-5}$ | $3.90\times10^{-3}$ | $1.41\times10^{-3}$ |
| 4차 | $3.05\times10^{-6}$ | $1.84\times10^{-6}$ | $3.89\times10^{-3}$ | $1.41\times10^{-3}$ |
| 5차 | $1.44\times10^{-7}$ | $5.48\times10^{-8}$ | $3.89\times10^{-3}$ | $1.41\times10^{-3}$ |

표는 원문 Table 2로, $[0,1)$의 무작위 입력 4M개를 FP64 기준값과 비교한 결과다. FP32 열은 다항식의 원 출력이고, BF16 열은 그 출력을 BF16으로 반올림한 뒤의 오차다. FP32 수준에서 3차 다항식의 최대 상대오차는 $8.8\times10^{-5}$로, 논문은 이를 하드웨어보다 약 600배 높다고 적는다. 그러나 BF16으로 반올림하면 BF16 양자화 오차(약 $3.9\times10^{-3}$)가 3차 이상 모든 차수의 근사 오차를 덮어, 차이가 거의 사라진다. 논문에 따르면 3차 다항식은 입력의 99%에서 하드웨어와 1 BF16 ULP 이내로 일치하며, 논문은 softmax 출력이 BF16 정밀도로 소비되는 어텐션에는 이것으로 충분하다고 판단한다. 5차는 평가당 FMA 두 개를 더 쓰는 대신 최대 상대오차가 하드웨어의 2배 이내로 들어온다.

이 절에 쓰인 원리는 [파이프라인과 분기 예측, SIMD](/posts/cs-pipeline-simd/)에서 다룬다.

## 최댓값이 τ 넘게 커질 때만 출력을 재스케일하는 online softmax

FlashAttention은 K, V를 블록 $j$ 단위로 훑으며 행별 통계를 갱신한다. $S_j = QK_j^\top$를 블록 $j$의 점수라 하면 갱신식은 다음과 같다.

$$
m_j = \max(m_{j-1}, \mathrm{rowmax}(S_j)),\qquad \ell_j = e^{m_{j-1}-m_j}\ell_{j-1} + \mathrm{rowsum}(e^{S_j-m_j})
$$

$$
O_j = e^{m_{j-1}-m_j}O_{j-1} + e^{S_j-m_j}V_j
$$

$m_j$는 지금까지의 행 최댓값이고 $\ell_j$는 지수 합, 즉 정규화 분모다. $e^{m_{j-1}-m_j}$는 행마다 하나씩 있는 배율로, $O_{j-1}$의 각 행에 곱해진다. 더 큰 값이 나타나면 이전 누적값을 새 최댓값 기준으로 다시 맞추는 단계다. 저자들은 두 가지를 관찰한다. 첫째, 재스케일은 $m_j > m_{j-1}$일 때만 필요하다. 둘째, 약간의 여유를 허용해 $m_j - m_{j-1} > \tau$일 때만 재스케일해도 된다. 이를 반영한 갱신식이 식 (6)이다.

$$
O_j = \begin{cases} e^{m_{j-1}-m_j}O_{j-1} + e^{S_j-m_j}V_j & \text{if } m_j - m_{j-1} > \tau \\ O_{j-1} + e^{S_j-m_{j-1}}V_j & \text{otherwise} \end{cases} \tag{6}
$$

$m_j - m_{j-1} \le \tau$이면 $m$을 갱신하지 않고 $m_{j-1}$을 계속 쓴다. 마지막 출력은 $O_{\mathrm{final}}/\ell_{\mathrm{final}}$이다.

이 수정이 결과를 바꾸지 않는 이유는, 실제로 쓰는 기준값 $\tilde m_j$를 두고 식 (6)을 풀어쓰면 드러난다. 재스케일 분기에서는 $\tilde m_j = m_j$이고, 건너뛰는 분기에서는 $\tilde m_j = \tilde m_{j-1}$이다. 식 (6)은 $O$의 갱신만 나타낸다. 원문은 "지금까지 수행한 스케일링을 추적하면 끝에서 참 분모를 얻는다"고 설명하므로, 여기서는 $\ell$도 같은 기준값으로 갱신된다고 둔다. 그러면 귀납적으로 다음이 성립한다.

$$
O_j = \sum_{i\le j} e^{S_i-\tilde m_j}V_i,\qquad \ell_j = \sum_{i\le j}\mathrm{rowsum}(e^{S_i-\tilde m_j})
$$

재스케일 분기에서는 $e^{\tilde m_{j-1}-\tilde m_j}$가 이전 합 전체의 기준을 옮긴다. 건너뛰는 분기에서는 기준이 그대로이므로 새 항 $e^{S_j-\tilde m_{j-1}}V_j$만 더해도 위 형태가 유지된다. 마지막 나눗셈에서는 $e^{-\tilde m}$이 분자와 분모에서 상쇄된다. 따라서 정확한 산술에서는 어떤 기준값을 썼든 결과가 $\mathrm{softmax}(S)V$와 같고, 분기 선택은 누적값의 크기만 바꾼다. 그 크기의 상한도 같은 전개에서 나온다. 건너뛰는 분기에서는 $\mathrm{rowmax}(S_j) \le \tilde m_{j-1}+\tau$이므로, 지금까지 나온 참 행 최댓값은 언제나 기준값 $\tilde m_j$보다 최대 τ까지만 크다. 그래서 $O_j$와 $\ell_j$는 매 블록 재스케일했을 때보다 최대 $e^\tau$배까지 커질 수 있다.

τ는 보통 $\log_2(256)=8.0$으로 둔다. 논문은 이 값이 재스케일 배율 256.0에 해당한다고 적는다. $2^8=256$이므로 이 대응은 지수를 밑 2로 계산해 위 상한이 $2^\tau$가 될 때 성립한다. 식 (6)은 밑 $e$로 적혀 있으므로, 밑 $e$로 구현하면서 τ=8을 그대로 쓰면 상한은 256이 아니라 $e^8$이 된다.

실제 커널은 워프 발산(warp divergence)을 피하려고, 워프 안의 스레드 중 한 개라도 재스케일이 필요하면 워프 전체를 재스케일한다. 위 전개에서 재스케일 분기는 언제 택해도 결과를 바꾸지 않으므로, 필요 없는 행이 함께 재스케일되어도 정확성은 유지된다. 다음은 같은 정의를 한 Q 타일의 계산 순서로 풀어쓴 의미 수준의 의사코드다. 실제 커널에서는 출력 재스케일을 correction 워프그룹이 맡는다.

```python
import numpy as np

def attention_tile(Q, kv_blocks, alpha, tau, warp=32):
    # 한 Q 타일(M행, 행 하나 = 스레드 하나), 워프 = 연속한 32행
    M, d = Q.shape
    m = np.full(M, -np.inf); l = np.zeros(M); O = np.zeros((M, d))
    for K_j, V_j in kv_blocks:
        S_j = alpha * Q @ K_j.T                                 # (M, N)
        m_new = np.maximum(m, S_j.max(axis=1))                  # (M,)
        need = (m_new - m) > tau                                # 행별 판정
        need = need.reshape(-1, warp).any(axis=1).repeat(warp)  # 워프 단위로 확장
        scale = np.where(need, np.exp(m - m_new), 1.0)
        m = np.where(need, m_new, m)                            # 건너뛴 행은 기준값 유지
        O *= scale[:, None]; l *= scale                         # 커널은 need가 없는 워프에서 생략
        P_j = np.exp(S_j - m[:, None])                          # 건너뛴 행은 원소가 exp(tau)까지 커질 수 있음
        l += P_j.sum(axis=1)
        O += P_j @ V_j
    return O / l[:, None]
```

## q-stage 1·e2e·재스케일을 하나씩 끈 순방향 처리량

부록 ablation은 기능 하나를 끈 순방향 커널을 기본 커널과 비교한다. 조건은 headdim=128, nheads=16, nheads_kv=16이고, seqlen과 batch의 곱을 2048 × 16으로 고정한 채 seqlen을 2048부터 32768까지 바꾼다. 아래 두 표는 원문 Table 5–12에서 처리량(TFLOPS) 열만 뽑아 설정별로 모은 것이다. "e2e 끔"은 지수 함수 소프트웨어 에뮬레이션을 끄고 `MUFU.EX2`만 쓰는 설정이고, "항상 재스케일"은 식 (6)의 조건부 재스케일 대신 항상 correction 재스케일을 수행하는 설정(원문 Always correction rescale)이다. q-stage 1은 이름으로 보아, 그림 1의 두 Q 타일 대신 Q 스테이지 하나로 도는 설정으로 해석할 수 있다.

비causal:

| seqlen | batch | 기본 커널 (Table 5) | q-stage 1 (Table 7) | e2e 끔 (Table 9) | 항상 재스케일 (Table 11) |
|---:|---:|---:|---:|---:|---:|
| 2048 | 16 | 1379.2 | 993.5 | 1333.8 | 1290.0 |
| 4096 | 8 | 1466.0 | 1019.8 | 1400.2 | 1336.9 |
| 8192 | 4 | 1507.5 | 1035.1 | 1428.9 | 1351.6 |
| 16384 | 2 | 1561.0 | 1038.8 | 1447.4 | 1366.2 |
| 32768 | 1 | 1563.7 | 1013.2 | 1360.7 | 1288.0 |

causal:

| seqlen | batch | 기본 커널 (Table 6) | q-stage 1 (Table 8) | e2e 끔 (Table 10) | 항상 재스케일 (Table 12) |
|---:|---:|---:|---:|---:|---:|
| 2048 | 16 | 1033.3 | 677.1 | 1022.6 | 964.4 |
| 4096 | 8 | 1260.6 | 812.8 | 1240.7 | 1154.4 |
| 8192 | 4 | 1401.0 | 908.2 | 1380.9 | 1272.7 |
| 16384 | 2 | 1496.4 | 960.9 | 1461.7 | 1313.3 |
| 32768 | 1 | 1544.6 | 989.3 | 1501.4 | 1372.0 |

하락 폭이 가장 큰 것은 q-stage 1이다. 비causal에서 기본 커널은 seqlen이 늘수록 1379.2에서 1563.7 TFLOPS로 올라가지만, q-stage 1은 993.5–1038.8 TFLOPS 범위에 머문다. 에뮬레이션을 끈 영향은 시퀀스가 길수록 커진다. 비causal에서 기본 커널과 e2e 끔 설정은 seqlen 2048에서 1379.2와 1333.8 TFLOPS, 32768에서 1563.7과 1360.7 TFLOPS다. causal 2048에서는 1033.3과 1022.6 TFLOPS로 차이가 작다. 항상 재스케일하는 설정은 모든 행에서 기본 커널보다 낮으며, 32768에서 비causal 1288.0, causal 1372.0 TFLOPS다. 비causal에서 seqlen이 16384에서 32768로 늘 때 세 변형은 모두 처리량이 낮아지지만, 기본 커널은 낮아지지 않는다. 각 표는 기능 하나만 끈 결과이므로, 기능 사이의 상호작용은 이 표로 판단할 수 없다.

## 역방향 다섯 MMA에서 SMEM이 3328사이클로 MMA 2560사이클을 넘는다

출력 기울기 $dO \in \mathbb{R}^{N\times d}$가 주어지면 역방향은 다음을 계산한다.

$$
dV = P^\top dO,\quad dP = dO\,V^\top,\quad dS = \mathrm{dsoftmax}(dP),\quad dQ = \alpha\,dS\,K,\quad dK = \alpha\,dS^\top Q
$$

$\mathrm{dsoftmax}$는 행 단위로 $ds = (\mathrm{diag}(p) - pp^\top)\,dp$이고, 여기서 $p = \mathrm{softmax}(s)$다. 이 정의를 전개하면 $ds = p\odot\big(dp - (p^\top dp)\mathbf{1}\big)$가 된다. 행마다 스칼라 $p^\top dp$ 한 개만 있으면 나머지는 원소별 연산으로 끝난다. 역방향 한 반복에는 S 재계산을 포함해 MMA가 다섯 번 있다. 각 MMA는 $M\times N$, $M\times d$, $d\times N$ 행렬 중 한 개를 출력으로 하며 $2MNd$ FLOPs가 든다. 순방향과 달리, SMEM 공식을 단순하게 만들기 위해 $M=N=d=128$로 가정한다.

$$
T_{\mathrm{MMA}} = \frac{10MNd}{8192}\ \text{cycles} \tag{7}
$$

다섯 MMA 가운데 $S^\top = KQ^\top$, $dP^\top = V\,dO^\top$, $dQ = dS\,K$는 SS이고, $dV = P^\top dO$, $dK = dS^\top Q$는 A를 TMEM에서 읽는 TS다. 피연산자별로 세어 보면 SS 쪽은 $(Nd+Md) + (Nd+Md) + (MN+Nd) = 2Md+3Nd+MN$이다. TS 쪽은 SMEM에 있는 $dO$와 $Q$만 읽으므로 $2Md$이고, 둘을 더하면 원문의 합계와 맞는다. $M=N=d=128$이면 MMA마다 명령이 한 개라서 피연산자를 한 번씩만 읽는다. 원소당 2바이트, 128 B/cycle이므로 다음과 같다.

$$
T_{\mathrm{smem,MMA}} = \frac{4Md+3Nd+MN}{64}\ \text{cycles} \tag{8}
$$

여기에 두 가지 트래픽이 더해진다. 먼저 $M\times N$ 크기의 $dS$를 BF16으로 SMEM에 쓰는 비용이 $MN/64$ cycles다. 다음으로 $M\times d$ 크기의 $dQ$를 FP32로 SMEM에 쓴 뒤 리덕션을 위해 TMA로 다시 읽는 트래픽이 8Md바이트, 즉 $Md/16$ cycles다.

$$
T_{\mathrm{smem}} = \frac{4Md+3Nd+MN}{64} + \frac{MN}{64} + \frac{Md}{16}\ \text{cycles} \tag{9}
$$

$$
T_{\exp} = \frac{MN}{16}\ \text{cycles} \tag{10}
$$

역방향의 지수 유닛은 softmax와 그 기울기에 필요한 지수·로그 등 비선형 함수를 계산한다.

| 자원 (cycles, $N=d=128$) | 1-CTA ($M=128$) | 2-CTA ($M=256$) |
|---|---:|---:|
| MMA | 2560 | 2560 |
| SMEM (MMA 피연산자) | 2048 | 1536 |
| SMEM ($dS$ 쓰기) | 256 | 256 |
| SMEM ($dS$ DSMEM) | 0 | 384 |
| SMEM ($dQ$ 쓰기 + 읽기) | 1024 | 512 |
| SMEM 합계 | 3328 | 2688 |
| 지수 유닛 | 1024 | 1024 |

표는 원문 Table 3이다. 1-CTA 열은 식 (7)–(10)에 $M=N=d=128$을 대입한 값과 일치한다. MMA 수는 순방향의 2개에서 5개로 늘었지만 지수 연산 수는 $MN$으로 같다. 그래서 역방향의 지수 유닛은 1024사이클로 MMA 2560사이클보다 짧고, 병목은 SMEM으로 옮겨 간다. 캡션에 따르면 1-CTA에서 SMEM은 MMA보다 약 30% 길다. 2-CTA 열은 아래 2-CTA 절에서 다룬다.

## TMEM 네 칸에 dV·dK와 공유 영역 두 개를 두는 역방향 파이프라인

FlashAttention-3에서는 누산기가 레지스터에 있었고, 레지스터가 부족해 연산 순서에 강한 제약이 걸렸다. 그 결과 계산 그래프가 사실상 S, dP, dV, dQ, dK 순서로 직렬화되었고, 순서를 크게 벗어나 실행되는 것은 TMA 로드뿐이었다. FlashAttention-4 역방향도 KV 시퀀스 축을 따라 반복하며, 순방향에 대해 전치된 값($S^\top$, $dP^\top$)을 계산한다. dV와 dK 계산이 피연산자 한 개를 TMEM에서 읽으려면 이 레이아웃이 필요하기 때문이다. dQ는 원자적 덧셈(atomic add)으로 누적한다.

TMEM 덕분에 MMA와 비MMA 연산을 크게 겹치는 스케줄이 가능해졌다. FlashAttention-3에서는 softmax 계산이 dP MMA와 겹쳤다. 논문은 Blackwell에서 MMA 두 개 이상이 동시에 돌아야 한다고 보고, 이전 반복의 dQ·dK MMA를 softmax와 겹친다. 이를 위해서는 로드, MMA, 원소별 계산, 리덕션 사이에서 SMEM과 TMEM을 세심하게 나눠 써야 한다. TMEM에는 누산기 타일 다섯 개가 들어가지 않고, 128×128 타일은 최대 네 개까지 들어간다. 그중 dV와 dK는 누적되므로 공간을 공유할 수 없다. 그래서 S와 P가 한 블록(오프셋 0)을, dP·dS·dQ가 다른 한 블록을 나눠 쓴다.

![FlashAttention-4 역방향 계산 그래프](/assets/img/posts/flashattention-4-algorithm-and-kernel-pipelining/figure2.jpg){: w="800" }
_그림 2. 1-CTA 모드 역방향 계산 그래프(원문 Figure 2). MMA 5개와 원소별 연산 2개가 prologue, main loop, tail에 배치되는 순서를 보여 준다. 범례의 TMEM 열 색으로 보면 S·P는 (A) [0, 128), dV는 (B) [128, 256), dP·dS·dQ는 (C) [256, 384), dK는 (D) [384, 512) 구간에 놓인다._

## 2-CTA MMA와 DSMEM dS 교환으로 dQ 원자적 덧셈을 절반으로

파이프라인을 개선하고 GEMM 피연산자 열 개 중 두 개를 TMEM에 두어도, 나머지 BF16 피연산자 여덟 개는 SMEM에서 읽힌다. 이 트래픽은 텐서 코어 계산보다 약 30% 많은 사이클을 쓴다. 저자들은 이를 줄이기 위해 Blackwell의 2-CTA MMA 모드를 쓴다.

2-CTA 모드에서는 같은 스레드 블록 클러스터 안의 CTA(cooperative thread array, 스레드 블록) 한 쌍이 MMA 한 개를 함께 실행하고, 두 CTA의 TMEM을 모두 읽고 쓴다. 단일 CTA MMA의 M 차원은 최대 128이지만, 쌍 모드는 M=128 또는 256을 지원한다. A 타일과 누산기는 M 방향으로 두 CTA에 나뉘고, B 타일은 N 방향으로 나뉜다. 각 CTA는 B의 절반만 자기 SMEM에 올리고, 하드웨어가 합쳐진 B 타일을 소비한다. 구현에는 제약이 따른다. MMA는 한 스레드가 시작하지만, 짝 CTA도 실행 중이어야 하고 연산이 끝날 때까지 활성 상태를 유지해야 한다. 또 CTA를 고정된 쌍으로 띄우고, 커널 전체에서 TMEM과 텐서 코어 연산에 같은 2-CTA 모드를 일관되게 써야 한다. 역방향은 MMA 타일을 M=256, N=K=128로 잡아 피연산자 B에 대한 SMEM 트래픽을 대략 절반으로 줄인다. 여기서 K는 GEMM 표기의 축약 차원으로 읽힌다.

이 모드를 쓰면 dQ에서 충돌이 생긴다. 역방향에서 각 CTA는 고정된 KV 타일 한 개를 맡고(바깥 루프를 CTA들에 병렬화), 안쪽 루프에서 M 방향 타일을 차례로 훑는다. dQ는 KV 시퀀스에 걸친 축약(reduction)이다. 2-CTA MMA는 출력 타일만 나누고 축약 축은 나누지 않는데, dQ MMA의 축약 차원 N은 이미 두 CTA에 갈라져 있다. 그래서 각 CTA가 자기 행의 dQ를 완성하려면 짝 CTA가 가진 축약의 나머지 절반이 필요하다. 저자들은 같은 클러스터의 두 CTA가 분산 공유 메모리(distributed shared memory, DSMEM)로 dS의 절반을 교환하게 했다. 이렇게 dS를 축약 축이 아닌 축으로 다시 나누면 각 CTA는 $M/2$행과 길이 $2N$의 축약 전체를 갖는다. CTA당 dQ MMA는 $(M/2, 2N)\times(2N, d)$이고 $(M/2, d)$ 타일을 TMEM에 누적한다. 2-CTA 모드에서 S, dP, dV, dK의 MMA는 M=256 타일로 돌고, dQ는 M=128에 축약 길이 2N=256으로 돈다.

DSMEM 교환의 지연을 숨기기 위해 1-CTA 버전과 다른 순서를 쓴다. 현재 타일의 dP를 먼저 계산한 뒤 이전 반복 타일의 dQ를 계산한다. dQ 타일은 S 영역을 재사용해 P와 함께 TMEM에 들어갈 만큼 작다. 그래서 1-CTA 모드와 달리 dP와 dQ가 TMEM 영역을 공유하지 않는다. 이 순서에서는 현재 타일의 원소별 dS 계산이 이전 타일의 dQ MMA와 병렬로 진행된다.

같은 분해로 전역 원자적 리덕션도 절반으로 줄어든다. 원자적 갱신은 비결정성을 만들고, 안쪽 루프의 매 반복마다 일어나므로 비싸다. 2-CTA에서는 각 CTA가 dQ 타일의 절반만 쓰므로 전역 원자적 리덕션이 1-CTA의 절반이다.

Table 3의 2-CTA 열은 이 변화를 반영한다. MMA 피연산자 트래픽은 2048에서 1536사이클로, dQ 쓰기·읽기는 1024에서 512사이클로 줄고, DSMEM dS 교환 384사이클이 새로 생긴다. 합계는 2688사이클이며, 캡션은 SMEM이 MMA보다 약 5% 긴 수준까지 내려왔다고 적는다. 두 열의 MMA 사이클이 2560으로 같으므로, 2-CTA 열은 CTA 하나가 맡는 몫으로 읽을 수 있다.

## causal·varlen 부하 불균형을 줄이는 LPT 타일 순서

causal 마스킹이나 가변 시퀀스 길이(varlen)에서는 워크타일마다 메인루프 길이가 달라, 어텐션 커널에 자연스럽게 부하 불균형이 생긴다. SM이 타일을 처리하는 순서는 그리드 좌표의 선형화 방식으로 고를 수 있다. 저자들은 이를 동일 병렬 프로세서의 makespan 최소화 문제로 보고, 고전적인 longest-processing-time-first(LPT) 스케줄링(Graham, 1969)을 적용한다. 논문은 이 적용 방식이 GPU 아키텍처와 무관하게 작동하며, Hopper의 FlashAttention-3에서도 개선으로 검증되었다고 적는다.

표준 어텐션 그리드 (mblocks, heads, batches)는 왼쪽에서 오른쪽으로 증가하는 순서로 처리된다. 대각선 위쪽 점수가 마스킹되므로, head와 batch를 고정하면 mblock 인덱스가 클수록 작업이 길다. 그래서 기본 순서에서는 SM이 가장 짧은 타일부터 가장 긴 타일 순으로 처리하게 되어 비효율적이다. 그렇다고 단순한 LPT 순서가 최적인 것도 아니다. batch가 바뀌면 메인루프의 KV 로드가 L2에서 적중하지 않고, 모든 KV head를 먼저 올리면 L2 용량을 넘어 캐시를 쓸어낼 수 있다. 그래서 batch를 항상 가장 바깥에 두고, head는 L2를 넘치지 않는 구역(section)으로 나눠 swizzle한다. MQA·GQA에서는 mblock을 바꾸기 전에 한 KV head에 딸린 모든 query head를 먼저 순회한다. 원문이 서술한 순회 순서를 루프로 옮기면 다음과 같다.

```python
def tile_order(batches, head_sections, mblocks):
    # 타일 선형화 순서: 안쪽 루프일수록 빠르게 변한다
    for b in range(batches):                    # batch는 항상 가장 바깥
        for sec in head_sections:               # L2를 넘치지 않는 head 구역
            for m in reversed(range(mblocks)):  # causal에서 긴 작업(큰 mblock)부터
                for h in sec:                   # MQA/GQA는 같은 KV head의 query head가 연속
                    yield (m, h, b)
```

저자들은 H200에서 BF16, 헤드 차원 128 기준으로 MHA는 4–8%, MQA 8은 7–14%의 FLOPS 이득을 얻었다고 보고한다. varlen에서는 batch 사이의 편차로 인한 불균형도 다뤄야 한다. decode 작업에서는 batch마다 참조하는 컨텍스트 길이가 다르고, 혼합·연속 배칭에서는 prefill과 decode가 섞인다. 그래서 주어진 batch 순서가 부하 분산 측면에서 얼마든지 나쁠 수 있다. 예를 들어 짧은 정사각형 prefill 뒤에 긴 컨텍스트 decode가 이어질 수 있다. 저자들은 전처리 커널로 batch를 워크타일당 최대 실행 시간 기준으로 정렬하고, 가상 batch 인덱스에서 실제 batch 인덱스로 가는 매핑을 메타데이터로 기록한다. 어텐션 커널은 이 매핑을 읽어 정렬된 순서로 batch를 순회한다. 논문은 이 메타데이터를 캐시할 수 있어 정렬로 인한 성능 손실이 없다고 적는다.

## semaphore 순서 고정과 SPT 순회로 만든 결정적 역방향

역방향의 기울기는 전역 메모리에서 CTA 간 리덕션을 거치므로 비결정적이다. 일반적으로는 dQ가, GQA에서는 dK와 dV도 영향을 받는다. 저자들은 재현 가능한 학습과 디버깅을 위해 결정적 실행 모드를 제공하며, 강화학습 응용을 그 용례로 든다. 방식은 표준적인 semaphore 락이다. 공통 dQ 타일에 쓰는 CTA는 미리 정한 순서에 따라 락을 얻고, 리덕션을 수행한 뒤 semaphore 카운터를 증가시켜 락을 놓는다.

비용은 두 군데서 생긴다. 먼저 acquire–release 의미론을 위해 semaphore 기록을 장치 전체에 보이게 하는 메모리 펜스가 필요하다. 또 같은 dQ 타일에서 앞선 CTA의 리덕션이 끝나기를 기다리는 지연이 생긴다. 부하가 불균형할 때 CTA 순서를 순진하게 정하면 성능이 크게 떨어진다. 저자들은 head·batch 차원에서 L2 용량 한도까지 CTA swizzle을 적용한다. causal에서는 여기에 세 가지를 더한다. KV 블록을 내림차순으로 띄우고, query 블록은 대각선에서 시작해 오름차순으로 순회하며, dQ 리덕션은 query 블록 인덱스의 내림차순으로 정렬한다. 이 shortest-processing-time-first(SPT) 순서에서는 어떤 CTA도 첫 dQ 쓰기에서 대기하지 않는다. 논문은 결정적 역방향이 1-CTA 비결정적 역방향 속도의 최대 75%에 도달한다고 보고한다. 그림 3에서 시퀀스 길이 32768 기준 SPT 순서는 950 TFLOPS, swizzle 없는 순서는 540 TFLOPS다.

![결정적 역방향의 CTA 순서별 성능](/assets/img/posts/flashattention-4-algorithm-and-kernel-pipelining/figure7.png){: w="600" }
_그림 3. B200, 헤드 차원 128, causal 결정적 역방향에서 SPT, 역순 mblock LPT, LPT, swizzle 없는 순서를 비교한 결과(원문 Figure 7). 리덕션 순서 선택이 결정적 모드의 처리량을 크게 바꾼다._

## Python 임베디드 CuTe-DSL로 옮긴 커널의 컴파일 시간

FlashAttention-4는 CUDA C++ 구성 요소 없이 Python에 임베드된 CuTe-DSL로만 작성되었다. CuTe-DSL 컴파일러는 Python 소스를 PTX로 낮추고, ptxas로 SASS를 만든다. 프로그래밍 모델이 CUTLASS C++와 동형(isomorphic)이어서 저수준 표현력이 유지된다. CuTe-DSL API로 아직 노출되지 않은 연산은 PTX를 직접 넣어 구현한다. 과거 FlashAttention 구현에서는 복잡한 C++ 템플릿 메타프로그램 탓에 컴파일 시간이 병목이었는데, JIT 컴파일로 이를 줄였다.

| 단일 커널 컴파일 | 순방향 | 역방향 |
|---|---:|---:|
| FlashAttention-3 (C++ 템플릿) | 55s | 45s |
| FlashAttention-4 (CuTe-DSL) | 2.5s | 1.4s |
| 배율 | 22× | 32× |

원문 Table 4는 커널 하나의 컴파일 시간이다. 캡션은 FlashAttention-2·3가 보통 어텐션 변형별로 수백 개의 커널을 미리 컴파일해야 한다고 덧붙인다. 논문 본문은 이 차이를 20–30배로 요약한다. 저자들은 Python 기반 프레임워크의 유연성을 보여 주는 사례로, 핵심 프레임워크를 수정하지 않고 FlashAttention-4 위에 FlexAttention과 block-sparse 어텐션 변형이 만들어졌다고 보고한다. 또한 block-sparse 패턴, 마스킹, varlen 처리, 작업 스케줄링을 서로 독립적으로 조합할 수 있는 기본 요소(primitive)로 분리해 노출하는 모듈식 설계를 지향점으로 제시한다.

## B200 BF16에서 cuDNN 9.13·Triton과 비교한 조건과 결과

측정 환경은 B200 180GB SXM6(1000W)이고, 5회 워밍업 뒤 10회 반복한 평균 시간을 쓴다. 소프트웨어는 CUDA 13.1, FlashAttention 2.8.3, Triton 3.6, PyTorch 2.10.0, CuTe-DSL 4.4.1이다. cuDNN 기준선으로는 9.13과 당시 최신판인 9.19.1.2를 쓴다. 비교 대상은 PyTorch 표준 구현, FlashAttention-2, B200 전용 명령을 쓰는 Triton, Triton보다 저수준 제어를 제공하는 Gluon, 그리고 B200에 최적화된 벤더 라이브러리 cuDNN이다. 저자들은 cuDNN 9.13·9.14부터 FlashAttention-4 기법 일부를 cuDNN 팀과 함께 cuDNN에 반영했다고 밝힌다. 따라서 cuDNN 기준선에는 이 논문의 기법이 일부 들어 있고, 배율을 해석할 때 이 점을 함께 봐야 한다.

입력은 BF16이고, causal 여부와 헤드 차원 64, 128, (192, 128)을 바꿔 가며 측정한다. 시퀀스 길이는 1k, 2k, …, 32k로 바꾸고, 총 토큰 수가 32k가 되도록 batch를 정한다. 히든 차원은 2048이며, 헤드 차원이 64이면 32헤드, 128이면 16헤드다. DeepSeek V3에서 쓰는 (192, 128) 설정은 16헤드에 query 차원 192, key/value 차원 128이다. 순방향 FLOPs는 $4\cdot\text{seqlen}^2\cdot\text{head dim}\cdot\text{heads}$로 계산하고, causal에서는 대략 절반의 원소만 계산되므로 2로 나눈다. 이 식에는 batch 항이 없어 시퀀스 하나에 대한 값으로 읽히며, 원문은 여러 batch로 측정한 시간을 TFLOPS로 바꿀 때 batch를 어떻게 반영했는지 따로 적지 않는다. 역방향 FLOPs는 순방향의 2.5배로 잡는다. 재계산 때문에 행렬곱이 순방향 2개에서 역방향 5개가 되기 때문이다.

![B200 순방향 TFLOPS, 헤드 차원 128](/assets/img/posts/flashattention-4-algorithm-and-kernel-pipelining/figure4.png){: w="800" }
_그림 4. B200 BF16, 헤드 차원 128에서의 순방향 처리량(원문 Figure 4). 왼쪽은 비causal, 오른쪽은 causal이며, FA2, Triton 3.6.0, Gluon 3.6.0, cuDNN 9.13.0, 최신 cuDNN(왼쪽 범례 9.19.1.2, 오른쪽 범례 9.19.1)과 FA4를 시퀀스 길이별로 비교한다._

순방향에서 FlashAttention-4는 cuDNN 9.13보다 1.1–1.3배, Triton보다 2.1–2.7배 빠르다고 보고된다. 저자들은 4k 이상의 중간·긴 시퀀스에서 헤드 차원과 causal 여부에 관계없이 모든 기준선보다 일관되게 빠르다고 적고, causal에서 이득이 더 큰 이유를 LPT 스케줄러로 돌린다. 그림 4에 함께 실린 최신 cuDNN 막대와 비교하면 이 서술에는 단서가 필요하다. 비causal 패널에서 cuDNN 9.19.1.2는 4K–32K에서 FA4와 같거나 조금 높다(4K 1552 대 1532, 32K 1613 대 1613). causal 패널에서도 8K까지는 cuDNN 9.19.1이 높고(1K 822 대 744, 8K 1430 대 1426), 16K·32K에서는 FA4가 앞선다(16K 1526 대 1509, 32K 1576 대 1540). 1.1–1.3배라는 배율은 cuDNN 9.13 기준이다.

DeepSeek V3식 (192, 128) causal 설정(그림 5)에서도 cuDNN 9.13 대비 1.1–1.3배로 보고된다. 이 그림에서 FA4는 4K 이상에서 cuDNN 9.19.1.2보다도 높지만(32K 1654 대 1563), 1K·2K에서는 cuDNN 9.19.1.2가 높다(1K 860 대 812). 역방향 결과는 원문 Figure 5에 실려 있다. 저자들은 긴 시퀀스와 causal 마스킹 전반에서 일관된 속도 향상이 나타나며, 이것이 2-CTA 역방향의 효과를 뒷받침한다고 설명한다.

논문 초록과 5절은 최고 처리량을 1613 TFLOPs/s(B200 이론 최대의 약 71%)로 적으며, 이 값은 그림 4의 비causal 32K 막대와 같다. 그림 5의 (192, 128) causal 32K 막대는 1654로 이보다 높은데, 논문은 이 차이를 설명하지 않고 (192, 128) 설정의 FLOPs 식에 어느 헤드 차원을 넣었는지도 밝히지 않는다.

![B200 순방향 TFLOPS, 헤드 차원 (192, 128) causal](/assets/img/posts/flashattention-4-algorithm-and-kernel-pipelining/figure6.png){: w="600" }
_그림 5. 헤드 차원 (192, 128) causal 순방향에서 cuDNN 9.13.0, cuDNN 9.19.1.2와 FlashAttention-4를 비교한 결과(원문 Figure 6)._

## 튜닝값이 하드웨어 비율에 묶이는 지점과 실험 범위

에뮬레이션 비율(10–25%)은 루프라인 모델에서 바로 나오는 값이 아니라, 타일 설정별 MMA·지수 처리량의 비를 보고 실험적으로 조정한 값이다. 그래서 지수 처리량이 두 배인 B300·GB300처럼 이 비가 다른 칩에서는 다시 조정해야 하는 매개변수로 읽힌다. 순방향 Table 1에서 MMA와 지수 유닛이 같은 1024사이클로 맞물린 것도 B200의 두 처리량(8192와 16)과 $d=128$에서 나온 결과이므로, 처리량 비율이 바뀌면 이 균형도 달라진다.

정확도 쪽 근거는 다항식이 담당하는 소수부 구간 $[0,1)$의 입력 4M개에 대해 FP64와 비교한 오차, 그리고 BF16 반올림 뒤의 오차다. 3차 다항식으로 충분하다는 판단은 softmax 출력을 BF16 정밀도로 소비한다는 조건에 기대며, 벤치마크도 BF16 입력만 다룬다. 조건부 재스케일의 τ에 대해 원문은 전형값 8.0(배율 256)만 제시하고 선택 근거는 따로 논하지 않는다. 부록의 "항상 재스케일" 설정이 모든 길이에서 기본 커널보다 낮다는 결과는 조건부 재스케일 자체의 이득을 보여 주지만, τ 값을 바꾼 측정은 없다. 앞 절의 전개를 따르면 τ는 재스케일을 건너뛰는 동안 누적값이 커질 수 있는 배율의 상한(밑 2 구현에서 $2^\tau$)을 정하므로, τ를 키우면 재스케일 횟수는 줄지만 이 상한은 커진다고 해석할 수 있다.

부록 ablation 표 5–12는 모두 순방향이고, 헤드 차원 128, 16헤드 설정이다. 저자들은 causal 순방향 이득을 LPT 스케줄러 덕분으로 보지만, 이 표들에는 스케줄러를 바꾼 행이 없다. 스케줄러 변형을 비교한 그림은 결정적 역방향(그림 3)에 대한 것이고, LPT의 MHA·MQA 이득 수치는 H200에서 측정한 값이다. 저자들은 결론에서, 계산 처리량이 비행렬곱 유닛을 계속 앞지르는 흐름 속에서 Blackwell용으로 최적화한 알고리즘 중 일부를 다른 가속기로 확장할 수 있다고 언급한다. 본문에서 Hopper에서도 개선을 확인했다고 밝힌 기법은 LPT 순서(3.3절)다.
