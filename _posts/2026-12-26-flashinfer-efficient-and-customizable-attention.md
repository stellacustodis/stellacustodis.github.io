---
title: "FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving"
seo_title: "FlashInfer 논문 리뷰: LLM 서빙용 GPU 어텐션 엔진"
date: 2026-12-26 09:00:00 +0900
permalink: /posts/flashinfer-efficient-and-customizable-attention/
categories:
  - AI
  - Paper Review
tags: [paper-review, llm-serving, attention, kv-cache, gpu-kernel]
description: "LLM 서빙용 GPU 어텐션 엔진 FlashInfer가 블록 희소 KV 캐시 표현, JIT 커널 생성, 부하 분산 스케줄링을 결합하는 방식과 SGLang·Streaming-LLM·MLC-Engine에서 측정한 지연 변화를 정리한다."
related: [flashattention-fast-and-memory-efficient-exact-a, flashattention-4-algorithm-and-kernel-pipelining]
paper:
  authors: "Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze"
  venue: "MLSys 2025"
  institutions: ["University of Washington", "NVIDIA", "Perplexity AI", "Carnegie Mellon University"]
  notable_authors: ["Arvind Krishnamurthy"]
  code: "https://github.com/flashinfer-ai/flashinfer"
---

FlashInfer는 LLM 서빙용 GPU 어텐션(attention) 커널을 생성하고 실행하는 엔진이다. 서빙 시스템마다 다른 KV 캐시 구조를 블록 희소 행렬 하나로 통일하고, 어텐션 변형은 JIT(Just-In-Time) 컴파일로 커널 템플릿에 끼워 넣으며, 요청마다 다른 시퀀스 길이는 매 생성 스텝의 부하 분산 스케줄링으로 처리한다. 논문은 이 설계를 SGLang, vLLM, MLC-Engine에 통합했고, SGLang의 Triton 백엔드와 비교해 토큰 간 지연(inter-token latency, ITL)을 29–69% 줄였다고 보고한다.

## 디코딩 어텐션의 연산 강도를 묶는 질의 길이

서빙의 어텐션은 KV 캐시에 쌓인 과거 문맥을 읽고 현재 질의(query)에 대한 출력을 계산한다. 질의 길이를 $l_{qo}$, KV 길이를 $l_{kv}$라 하면 [FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/)의 연산 강도(operational intensity, 메모리 접근량 대비 연산량)는 다음과 같다.

$$
O\!\left(\frac{1}{1/l_{qo} + 1/l_{kv}}\right)
$$

괄호 안을 정리하면 $l_{qo} l_{kv} / (l_{qo} + l_{kv})$다. 서빙에서는 프리필(prefill)이면 $l_{qo} = l_{kv}$, 디코딩이나 증분 프리필이면 $l_{qo} < l_{kv}$이므로 이 값은 항상 $l_{qo}/2$ 이상 $l_{qo}$ 미만이고, 논문은 이를 $O(l_{qo})$로 줄여 쓴다. 토큰을 하나씩 만드는 디코딩은 KV가 아무리 길어도 연산 강도가 낮아 메모리 대역폭에 묶인다. 여러 요청을 배치로 묶어도 이 값은 바뀌지 않는다.

연산 강도를 올리는 요소는 같은 KV를 여러 질의가 함께 읽는 구조다. GQA(Grouped Query Attention)는 질의 헤드 $H_{qo}$개가 KV 헤드 $H_{kv}$개를 나눠 쓰므로, 그룹 크기 $g = H_{qo}/H_{kv}$에 대해 연산 강도가 $O(g \cdot l_{qo})$가 된다. 접두사를 공유하는 요청들도 같은 KV를 읽는다. 뒤에 나오는 블록 크기와 타일 크기 선택은 이 재사용을 실제 메모리 계층에서 얻어내는 문제로 볼 수 있다.

어려운 점은 이 조건들이 한꺼번에 변한다는 것이다. KV 캐시는 페이지 테이블이나 기수 트리(radix tree)처럼 비연속으로 저장되고, 추측 디코딩(speculative decoding)은 트리 형태의 어텐션을 만들며, 모델마다 마스크와 점수 계산이 다르고, 배치 안의 길이도 제각각이다. 논문은 시스템마다 이 조건의 일부만 겨냥한 전용 커널을 유지하는 현재 방식이 유지보수 부담과 비효율을 낳는다고 지적한다.

![FlashInfer의 컴파일 시점 입력과 런타임 스케줄러 구성](/assets/img/posts/flashinfer-efficient-and-customizable-attention/figure1.png){: w="700" }
_그림 1. 어텐션 변형·작업 정보·KV 캐시 배치는 컴파일 시점에, 시퀀스 길이는 런타임에 들어간다. 이 구분이 뒤의 JIT와 스케줄러 설계를 나눈다._

이 절에 쓰인 원리는 [GPU 실행 모델과 메모리 대역폭](/posts/cs-gpu-execution/)에서 다룬다.

## 부분 어텐션 상태를 합치는 결합 연산자

긴 KV를 쪼개거나 접두사와 접미사를 따로 계산하려면, 나눠 구한 결과를 정확히 합칠 수 있어야 한다. 질의 $\mathbf{q}$와 KV 인덱스 집합 $\mathcal{I}$에 대해 논문은 어텐션 스케일과 출력을 이렇게 정의한다.

$$
\mathrm{LSE}(\mathcal{I}) = \log \sum_{i \in \mathcal{I}} \exp(\mathbf{q} \cdot \mathbf{k}_i) \tag{1}
$$

$$
\mathbf{O}(\mathcal{I}) = \sum_{i \in \mathcal{I}} \frac{\exp(\mathbf{q} \cdot \mathbf{k}_i)}{\exp(\mathrm{LSE}(\mathcal{I}))} \cdot \mathbf{v}_i \tag{2}
$$

$\mathrm{LSE}$는 소프트맥스 분모의 로그이고, $\mathbf{O}$는 그 분모로 정규화한 출력이다. 출력만 저장하면 정규화에 쓴 분모를 잃어 다른 조각과 합칠 수 없다. 그래서 둘을 묶은 $[\mathbf{O}(\mathcal{I}), \mathrm{LSE}(\mathcal{I})]$를 어텐션 상태(Attention State)라 부르고, 이를 어텐션 연산의 표준 출력으로 삼는다.

식 (2)의 양변에 $\exp(\mathrm{LSE}(\mathcal{I}))$를 곱하면 정규화 전의 합 $\sum_{i \in \mathcal{I}} \exp(\mathbf{q} \cdot \mathbf{k}_i)\mathbf{v}_i$가 복원된다. 두 조각의 이 값을 더하고 분모의 합으로 다시 나누면 논문의 결합 연산자 $\oplus$가 나온다.

$$
\begin{bmatrix} \mathbf{O}(\mathcal{I} \cup \mathcal{J}) \\ \mathrm{LSE}(\mathcal{I} \cup \mathcal{J}) \end{bmatrix}
=
\begin{bmatrix}
\dfrac{\exp(\mathrm{LSE}(\mathcal{I}))\,\mathbf{O}(\mathcal{I}) + \exp(\mathrm{LSE}(\mathcal{J}))\,\mathbf{O}(\mathcal{J})}{\exp(\mathrm{LSE}(\mathcal{I})) + \exp(\mathrm{LSE}(\mathcal{J}))} \\
\log\left(\exp(\mathrm{LSE}(\mathcal{I})) + \exp(\mathrm{LSE}(\mathcal{J}))\right)
\end{bmatrix}
$$

$\oplus$는 결합·교환 법칙을 만족하므로 조각을 어떤 순서로 합쳐도 수학적으로 같은 값이 된다. 근사가 들어가지 않으며, 행렬곱에서 부분합을 더하는 것과 같은 역할을 한다. Ring-Attention과 Flash-Decoding도 이 성질로 부분 어텐션을 나눠 계산한다.

구현할 때 확인할 조건이 두 가지 있다. 첫째, 위 식은 $\mathcal{I}$와 $\mathcal{J}$가 겹치지 않을 때 성립한다. 같은 KV가 두 조각에 모두 들어가면 그 항이 두 번 더해진다. 둘째, 식을 그대로 옮기면 $\exp(\mathrm{LSE})$가 넘칠 수 있다. $m = \max(\mathrm{LSE}(\mathcal{I}), \mathrm{LSE}(\mathcal{J}))$로 두고 분자와 분모에 $e^{-m}$을 곱하면 값은 그대로이면서 지수가 0 이하로 제한된다. 아래는 논문의 결합식을 이렇게 바꿔 쓴 보충 유도다.

$$
\mathbf{O}(\mathcal{I} \cup \mathcal{J}) = \frac{e^{\mathrm{LSE}(\mathcal{I})-m}\,\mathbf{O}(\mathcal{I}) + e^{\mathrm{LSE}(\mathcal{J})-m}\,\mathbf{O}(\mathcal{J})}{e^{\mathrm{LSE}(\mathcal{I})-m} + e^{\mathrm{LSE}(\mathcal{J})-m}}, \quad
\mathrm{LSE}(\mathcal{I} \cup \mathcal{J}) = m + \log\left(e^{\mathrm{LSE}(\mathcal{I})-m} + e^{\mathrm{LSE}(\mathcal{J})-m}\right)
$$

## 페이지 테이블과 기수 트리를 BSR 행렬로 읽기

PagedAttention과 RadixAttention은 KV 캐시를 토큰 또는 블록 단위로 흩어 저장한다. FlashInfer는 이를 BSR(Block Compressed Sparse Row) 행렬로 표현한다. 행은 배치 안의 모든 질의를 패딩 없이 이어 붙인 것(ragged tensor)이고, 열은 물리적으로 할당된 KV 페이지다. 어떤 질의가 어떤 페이지를 읽으면 그 자리의 블록이 0이 아닌 블록이 된다. 추측 디코딩의 트리 어텐션과 KV 중요도 마스크도 같은 형식에 담긴다.

블록 크기 $(B_r, B_c)$의 두 축은 서로 다른 곳에서 정해진다. $B_r$은 커널이 한 번에 처리하는 질의 타일 크기 $T_q$에 맞추고, $B_c$는 KV 캐시 관리 알고리즘의 페이지 크기를 따른다.

![페이지 테이블을 BSR 행렬로 표현한 예](/assets/img/posts/flashinfer-efficient-and-customizable-attention/figure2.png){: w="600" }
_그림 2. 질의 길이가 각각 8, 4, 4인 세 요청을 블록 크기 (4, 1)로 표현한 예. 길이 8인 첫 요청은 블록 행 두 개를 차지한다. 열 블록의 수는 페이지 테이블에 할당된 전체 블록 수와 같고, 0이 아닌 블록이 질의가 읽는 페이지다._

작은 $B_c$는 텐서 코어(tensor core)와 충돌하기 쉽다. 텐서 코어 명령은 최소 16 단위의 조밀한 행렬을 받으며, 논문에 따르면 많은 어텐션 라이브러리가 블록 희소 커널의 블록 크기를 (128, 128)의 배수로 제한한다. FlashInfer는 벡터 희소(vector-sparse) 연구의 방식을 따라, 전역 메모리에 흩어진 타일을 먼저 연속된 공유 메모리(shared memory)로 모은 뒤 조밀한 텐서 코어 연산을 적용한다. 이 단계가 끝나면 희소 커널과 조밀 커널은 같은 코드를 쓰고, 데이터 적재 모듈만 달라진다.

논문의 그림 4에 적힌 적재 주소는 연속 저장이면 `j = offset + i`, 희소 저장이면 `j = indices[(offset+i)/b_c] + (offset+i)%b_c`다. 두 번째 식을 글자 그대로 구현하려면 `indices`에 블록의 시작 위치가 들어 있어야 한다. 블록 번호를 저장하는 배열이라면 `b_c`를 곱하는 단계가 필요하므로, $B_c > 1$인 캐시를 연결할 때는 인덱스의 단위를 먼저 확인해야 한다.

간접 참조를 거쳐도 KV의 마지막 축인 헤드 차원 $d$(보통 128 또는 256)는 연속으로 남아 병합된 메모리 접근이 유지된다. 대신 Hopper의 TMA(Tensor Memory Accelerator)는 비아핀(non-affine) 접근을 지원하지 않는다. FlashInfer는 연속 KV 캐시에만 TMA를 쓰고, 나머지는 Ampere 방식의 비동기 복사(`LDGSTS`, 128B 폭)로 처리한다. Hopper에서 페이지 단위 KV 캐시를 쓰면 이 하드웨어 가속 경로를 포기하는 셈이다.

## 공유 접두사를 큰 블록으로 떼어내는 조합형 포맷

$B_r$이 크면 같은 블록의 질의들이 공유 메모리와 레지스터에 올라온 KV를 함께 쓴다. 그러나 블록 안의 질의가 서로 다른 KV를 읽으면 단편화(fragmentation)가 늘고, 다른 블록에 속한 요청끼리는 공유 메모리를 나눌 수 없다. 블록 크기를 하나로 고정하면 두 조건을 동시에 맞추기 어렵다.

조합형 포맷(composable formats)은 희소 행렬 하나를 블록 크기가 다른 여러 BSR 행렬로 나눈다. 접두사를 공유하는 요청들의 행과 열은 조밀한 부분 행렬을 이루므로 $B_r$이 큰 행렬에 담고, 요청마다 다른 나머지는 $B_r$이 작은 행렬에 둔다. 두 부분은 KV 인덱스가 겹치지 않으므로 각각의 어텐션 상태를 $\oplus$로 합치면 전체 어텐션과 같다.

![공유 접두사와 고유 KV를 서로 다른 블록 크기로 나눈 조합형 포맷](/assets/img/posts/flashinfer-efficient-and-customizable-attention/figure3.png){: w="600" }
_그림 3. 공유 접두사는 (3, 1) 블록에 담겨 세 질의가 공유 메모리로 KV를 함께 읽고, 고유 KV는 (1, 1) 블록에서 전역 메모리나 L2 캐시를 거친다._

이 분해에는 KV 데이터 이동이 없다. 부분 행렬의 `indices`와 `indptr` 배열만 새로 계산한다. RelayAttention, Hydragen, ChunkAttention 등 공유 접두사를 다룬 선행 연구는 접두사와 접미사의 KV 캐시를 따로 관리해야 했다. FlashInfer는 페이지 테이블 하나를 유지한 채 여러 단계, 여러 개의 접두사를 표현하므로 서빙 프레임워크의 메모리 관리 모듈을 바꾸지 않아도 된다는 것이 논문의 주장이다.

## 질의 타일 선택과 JIT로 끼워 넣는 변형 함자

FlashAttention2의 타일 크기는 (128, 64)를 비롯한 몇 가지로 제한되어 있어 A100 프리필에는 맞지만 질의가 짧은 디코딩에는 비효율적이다. FlashInfer는 질의 타일 {1, 16, 32, 64, 128}과 KV 타일 {32, 64, 128}의 조합을 제공하고 두 단계로 고른다.

1. 배치의 평균 질의 길이 이상인 가장 작은 질의 타일을 고른다. GQA에서는 헤드 그룹 차원을 질의 길이에 합쳐서 센다.
2. 레지스터와 공유 메모리 제약을 KV 타일 크기의 함수로 두고, SM(streaming multiprocessor) 자원 점유가 최대가 되는 값을 고른다.

첫 규칙을 질의 길이 1인 디코딩에 적용하면 GQA의 효과가 드러난다. 그룹 크기가 4나 8이면 유효 질의 길이도 4나 8이 되어 타일 16이 선택된다. 타일 1은 텐서 코어의 최소 행 수 16을 채우지 못해 CUDA 코어용 템플릿을 쓰지만, 타일 16부터는 텐서 코어를 쓴다. Hopper용 FlashAttention3 커널은 `WGMMA` 요구에 맞춰 행 타일이 64의 배수다.

어텐션 변형은 사용자가 정의한 함자(functor)로 표현한다. `QueryTransform`, `KeyTransform`, `ValueTransform`은 어텐션 계산 전의 입력을, `LogitsTransform`과 `LogitsMask`는 소프트맥스 전의 로짓(logits)을, `OutputTransform`은 반환 전의 출력을 바꾼다. 논문이 정리한 템플릿의 표현 범위는 다음과 같다.

$$
f_{\text{epilogue}}\big(\mathrm{scan}(f_{\text{logits}}(f_q(Q) \cdot f_k(K))) \cdot f_v(V)\big)
$$

$f_q$, $f_k$, $f_v$는 질의·키·값의 입력 변환, $f_{\text{logits}}$는 로짓 변환에 대응한다. $f_{\text{epilogue}}$는 출력 변환, $\mathrm{scan}$은 소프트맥스처럼 KV 축을 훑으며 정규화하는 단계로 읽을 수 있다. 소프트맥스 사용 여부도 선택할 수 있어 시그모이드로 점수를 내는 FlashSigmoid까지 같은 골격에 들어간다. 아래는 논문 그림 5의 명세에서 핵심만 줄인 것이다.

```cpp
struct FlashSigmoid {
  static constexpr bool use_softmax = false;
  float scale, bias;  // 커널 파라미터에서 레지스터로 복사
  float LogitsTransform(const Params& params, float logit, int batch_idx,
                        int qo_idx, int kv_idx, int qo_head_idx, int kv_head_idx) {
    return 1. / (1. + expf(-(logit * scale + bias)));
  }
};
```

JIT 컴파일러는 이 클래스와 데이터 타입, 헤드 차원, 희소 여부를 템플릿에 넣어 CUDA 코드를 만들고 PyTorch 커스텀 연산자로 등록한다. 로짓 함자의 인터페이스는 FlexAttention에서 착안했다. 차이는 질의·키 변환까지 커널에 융합할 수 있다는 점과, Triton이 아닌 CUDA 코드를 생성한다는 점이다. 저자들은 Triton이 여러 사용 사례에서 아직 CUDA/CUTLASS보다 성능이 낮다는 점을 그 이유로 든다.

## 긴 KV를 쪼개 CTA에 나누는 스케줄러

요청마다 KV 길이가 다르면 짧은 요청을 맡은 SM이 먼저 끝나 놀게 된다. FlashInfer의 스케줄러는 긴 KV를 조각으로 자르고, 조각을 CTA(Cooperative Thread Array)에 고르게 배정한다. 조각의 최대 길이는 다음과 같이 정한다.

$$
L_{kv} \leftarrow \frac{\sum_i \left\lceil l_{qo}(i) / T_q \right\rceil \cdot l_{kv}(i)}{\#\mathrm{CTA}}
$$

분자는 요청 $i$의 질의 타일 수에 KV 길이를 곱해 더한 전체 작업량이므로, $L_{kv}$는 CTA 하나가 맡을 평균 작업량이다. 이보다 긴 KV를 자르지 않으면 그 타일을 맡은 CTA가 평균을 넘는다. 이어서 조각을 긴 순서로 정렬하고, 누적 비용이 가장 작은 CTA에 하나씩 배정한다. 비용 모델은 $\mathrm{cost}(l_q, l_{kv}) = \alpha l_q + \beta l_{kv}$이며 $\alpha$, $\beta$는 하이퍼파라미터다. 배정할 때는 $l_q$ 자리에 항상 $T_q$가 들어가므로 $\alpha T_q$는 조각마다 붙는 고정 비용, $\beta l_{kv}$는 길이에 비례하는 비용으로 작용한다.

```python
import heapq

def plan(l_qo, l_kv, T_q, num_cta, alpha, beta):
    # 질의 타일 단위로 펼친다: (요청, 타일, 그 요청의 KV 길이)
    tiles = [(i, t, l_kv[i])
             for i in range(len(l_qo))
             for t in range(-(-l_qo[i] // T_q))]
    total = sum(n for _, _, n in tiles)
    L_kv = max(1, -(-total // num_cta))        # 올림은 이 코드의 선택

    # 타일마다 KV 축을 최대 L_kv 길이로 자른다
    chunks = [(min(L_kv, n - s), i, t, s)
              for i, t, n in tiles
              for s in range(0, n, L_kv)]
    chunks.sort(key=lambda c: (-c[0], c[1:]))  # 긴 조각부터, 동률은 고정 순서

    heap = [(0.0, c) for c in range(num_cta)]  # (누적 비용, CTA 번호)
    queues = [[] for _ in range(num_cta)]
    for length, i, t, start in chunks:
        cost, c = heapq.heappop(heap)
        queues[c].append((i, t, start, length))
        heapq.heappush(heap, (cost + alpha * T_q + beta * length, c))
    return queues
```

이 코드는 논문의 Algorithm 1을 옮긴 것이다. $L_{kv}$의 정수화와 동률 처리는 알고리즘에 명시되지 않아 이 코드에서 정한 방식이다. 타일마다 자투리 조각이 생기면 조각 수가 CTA 수보다 많아질 수 있고, 이때는 그림 6의 CTA 1과 CTA 4처럼 한 CTA의 작업 큐에 여러 조각이 들어간다.

같은 `(요청, 타일)`에서 나온 조각들은 부분 출력이므로 축약(contraction) 커널이 $\oplus$로 합쳐야 한다. 스케줄러는 작업 큐와 함께 부분 출력을 최종 출력에 잇는 대응표도 만든다. 그림 6의 예에서는 최종 출력 1이 부분 출력 1과 2를, 최종 출력 4가 부분 출력 5와 6을 합친다.

![시퀀스 길이로 CTA 작업 큐와 축약 대응표를 만드는 런타임 스케줄러](/assets/img/posts/flashinfer-efficient-and-customizable-attention/figure6.png){: w="650" }
_그림 6. 어텐션 커널은 부분 출력까지만 만들고, 축약 커널이 대응표에 따라 최종 출력을 만든다._

이 방식은 Stream-K에서 착안했지만 원자적 집계(atomic aggregation)는 쓰지 않는다. LLM 서빙에는 결정적 출력이 필요하기 때문이다. $\oplus$가 수학적으로 순서에 무관해도 부동소수점 연산은 순서에 따라 결과가 달라질 수 있다. FlashInfer는 시퀀스 길이 정보가 같으면 항상 같은 집계 순서를 만든다. 직접 구현한다면 정렬과 우선순위 큐의 동률 처리도 고정해야 이 성질이 유지된다.

이 절에 쓰인 원리는 [스케줄링과 대기열](/posts/cs-scheduling/)에서 다룬다.

## CUDAGraph의 고정 포인터와 매 스텝 바뀌는 길이

CUDAGraph는 커널 실행 순서를 한 번 캡처해 재생하므로 그리드 크기와 포인터 인자가 고정되어야 한다. 반면 KV 길이는 생성 스텝마다 늘어난다. FlashInfer는 바뀌는 정보를 커널 인자가 아닌 버퍼의 내용으로 옮겨 이 충돌을 푼다. 사용자가 할당한 작업 버퍼(workspace buffer)에 부분 출력과 계획 정보의 구역을 고정 오프셋으로 두고, CPU에서 계산한 계획을 비동기로 복사한다. 커널은 매번 같은 그리드 크기와 같은 포인터로 실행되고, 버퍼에서 읽는 작업 큐만 달라진다. 어텐션과 축약 단계는 하나의 지속형 커널(persistent kernel)로 합쳐져 있다.

논문의 PyTorch 인터페이스를 줄이면 다음 흐름이다.

```python
attn = AttentionWrapper(attn_spec, task_info, workspace)  # 커널 JIT 컴파일
g = torch.cuda.CUDAGraph()
attn.plan(seqlen_info)            # 캡처용 더미 계획
with torch.cuda.graph(g):
    for layer in layers:
        ...
        attn.run(...)             # 그래프에 캡처된다

while not finished:
    seqlen_info.update()
    attn.plan(seqlen_info)        # CPU에서 실행되며 그래프 밖에 있다
    g.replay()
```

`plan`은 CPU 함수라서 캡처되지 않는다. 재생 전에 호출하지 않으면 그래프는 이전 스텝의 계획을 읽는다. 스텝마다 드는 계획 비용은 시퀀스 길이가 같은 모든 레이어가 같은 계획을 재사용하면서 분산된다. 평균 질의 길이나 조합형 포맷 구성이 다르면 별도의 커널과 CUDAGraph를 만들어 두고, 서빙 프레임워크가 런타임에 KV 캐시 구성을 보고 고른다.

## Triton 백엔드와 비교한 SGLang 지연

종단 간 평가는 SGLang v0.3.4에서 Triton v3.0 백엔드와 FlashInfer v0.2 백엔드를 비교한다. 작업은 ShareGPT와, 길이가 512–2048 토큰에 균등 분포하는 합성 작업(Variable)이다. 요청률은 P99 TTFT(time-to-first-token)가 200 ms 아래로 유지되도록 조정했다. 정밀도는 f16이다. 아래 값은 논문 그림 7의 막대 표기이며, 캡션의 "Medium"은 중앙값(median)으로 읽힌다.

| 모델 (GPU) | 작업 | ITL Triton (ms) | ITL FlashInfer (ms) | TTFT Triton (ms) | TTFT FlashInfer (ms) |
|---|---|---:|---:|---:|---:|
| Llama 3.1 8B (1×H100) | ShareGPT | 21.7 | 13.5 | 49.2 | 38.8 |
| Llama 3.1 8B (1×H100) | Variable | 29.6 | 9.1 | 61.8 | 53.2 |
| Llama 3.1 70B (4×H100) | ShareGPT | 48.3 | 24.0 | 141.2 | 115.6 |
| Llama 3.1 70B (4×H100) | Variable | 30.7 | 21.8 | 165.2 | 157.8 |

논문이 요약한 29–69%의 양 끝은 모두 Variable 작업에서 나온다. 8B에서는 ITL이 29.6 ms에서 9.1 ms로 약 69.3% 줄고, 70B에서는 30.7 ms에서 21.8 ms로 약 29.0% 줄었다. TTFT도 모든 설정에서 낮아졌지만 폭은 더 작아, 70B Variable에서는 165.2 ms에서 157.8 ms로 약 4.5% 감소에 그친다.

## 길이 분포가 치우칠 때 벌어지는 대역폭 활용률

커널 단위 비교는 배치 크기 16에서 길이 분포를 셋으로 바꿔 가며 FlashAttention 라이브러리(FlashAttention2와 3 포함)와 견준다. 일정은 모두 1024, 균등은 512–1024, 치우침은 평균 1024인 Zipf 분포다. 디코딩 커널의 대역폭 활용률(%)은 다음과 같다.

| 커널 | H100 일정 | H100 균등 | H100 치우침 | A100 일정 | A100 균등 | A100 치우침 |
|---|---:|---:|---:|---:|---:|---:|
| FlashInfer (MHA) | 73 | 65 | 73 | 73 | 71 | 70 |
| FlashAttention (MHA) | 70 | 58 | 53 | 66 | 62 | 59 |
| FlashInfer (GQA-4) | 43 | 43 | 52 | 44 | 44 | 54 |
| FlashAttention (GQA-4) | 43 | 36 | 35 | 44 | 41 | 46 |
| FlashInfer (GQA-8) | 32 | 29 | 39 | 33 | 32 | 42 |
| FlashAttention (GQA-8) | 32 | 28 | 29 | 34 | 28 | 28 |

길이가 일정할 때 GQA의 활용률은 두 라이브러리가 거의 같고, A100의 GQA-8은 FlashAttention이 34%로 FlashInfer의 33%보다 높다. MHA는 이 조건에서도 FlashInfer가 앞서 H100에서 73% 대 70%, A100에서 73% 대 66%다. 치우친 분포에서는 격차가 벌어져, H100 MHA 기준 FlashInfer가 73%를 유지하는 동안 FlashAttention은 53%에 머문다.

논문은 균등·치우침 분포에서의 우위를 부하 분산 스케줄러의 효과로 설명하며, 길이가 불균형할수록 차이가 커지는 양상은 이 설명과 부합한다. 길이가 일정해도 남는 MHA의 격차는 부하 분산만으로 설명되지 않는데, 논문은 디코딩 우위의 원인으로 타일 크기 선택도 함께 꼽는다. 두 요소를 하나씩 끈 비교는 4절에 없어 각각의 몫은 나눌 수 없다.

인과 마스크(causal masking)를 적용한 프리필의 FLOPs 활용률은 차이가 더 작다. 일정·균등·치우침 순으로 H100에서는 FlashInfer가 40·39·48%, FlashAttention이 37·34·44%다. A100에서는 48·49·59% 대 50·47·58%로, 길이가 일정할 때는 FlashAttention이 높다.

## RoPE를 커널에 융합한 Streaming-LLM

Streaming-LLM은 일정한 GPU 메모리로 매우 긴 입력을 이어서 처리하는 알고리즘이며, RoPE와 어텐션을 한 커널에 합쳐야 성능이 제대로 나온다. FlashInfer에서는 질의·키 변환에 20줄 정도의 코드를 더해 이 융합 커널을 만든다. Vicuna-13B를 MT-Bench에서 실행한 ITL(ms)은 다음과 같다. 열의 숫자는 최근 토큰 창의 크기다.

| 구현 | H100 1000 | H100 2000 | H100 4000 | A100 1000 | A100 2000 | A100 4000 |
|---|---:|---:|---:|---:|---:|---:|
| FlashInfer (RoPE 융합) | 13.2 | 13.3 | 13.4 | 24.2 | 24.3 | 24.5 |
| FlashAttention (RoPE 비융합) | 18.2 | 19.1 | 20.0 | 33.5 | 33.7 | 34.7 |
| 원래 구현 | 26.4 | 26.7 | 29.7 | 43.1 | 42.1 | 43.5 |

융합의 효과는 위 두 행의 차이로 읽어야 한다. 원래 구현에는 저자들이 별도로 제거한 불필요한 오버헤드가 있어, 셋째 행과의 차이에는 커널 외의 개선이 섞여 있다. 논문은 감소 폭을 28–30%로 요약하는데, 그림의 표기값으로 계산하면 H100의 창 크기 4000에서는 20.0 ms에서 13.4 ms로 약 33.0% 줄어 이 범위를 조금 넘는다.

커널 수준에서는 융합 커널의 대역폭 활용률이 FlashAttention의 RoPE 커널과 어텐션 커널을 이어 쓴 조합보다 1.6–3.7배 높다고 보고한다. 이 요약도 그림과 완전히 맞지는 않는다. 논문 그림 9 하단에서 시퀀스 길이 255인 GQA는 A100에서 18% 대 3%로 표기되어, 정수로 반올림된 값임을 감안해도 이 범위의 상한을 넘는다.

## 병렬 생성 수에 따라 뒤집히는 조합형 포맷의 이득

조합형 포맷은 MLC-Engine에서 접두사 캐싱을 켜고, 요청 하나가 $n$개의 출력을 동시에 생성하는 조건으로 평가했다. 데이터는 ShareGPT, 요청률은 16으로 고정이다. 아래 값은 단일 포맷 대비 지연 감소율이며, 음수는 조합형 포맷이 더 느렸다는 뜻이다.

| $n$ | ITL 8B | ITL 70B | TTFT 8B | TTFT 70B |
|---:|---:|---:|---:|---:|
| 1 | -10.34% | -18.56% | -7.32% | +3.90% |
| 2 | +15.95% | -2.00% | +12.86% | +3.95% |
| 4 | +13.73% | +17.42% | +16.41% | +22.86% |
| 8 | +9.14% | +9.01% | +10.08% | +8.42% |
| 16 | +2.96% | +5.03% | +2.70% | +4.69% |
| 32 | +0.97% | +10.09% | +0.94% | +9.35% |
| 64 | -2.13% | +0.96% | -0.84% | +2.32% |

$4 \le n \le 32$에서는 두 모델의 ITL과 TTFT가 모두 개선됐다. 초록의 13–17%는 이 가운데 $n = 4$의 ITL 값과 맞는다. 논문은 최대 이득이 $n = 4$에서 나온다고 쓰지만, 8B의 ITL은 $n = 2$에서 15.95%로 더 크다.

이득이 사라지는 구간의 원인은 양쪽이 다르다. $n$이 작으면 블록 크기가 충분히 커지지 않아 공유 메모리 재사용이 적다. 같은 요청 안에 접두사를 나눌 다른 출력이 없는 $n = 1$에서는 ITL이 8B에서 10.34%, 70B에서 18.56% 나빠졌으므로 조합형 포맷을 항상 켜 두는 설정은 손해가 될 수 있다. $n$이 크면 전체 계산에서 어텐션이 차지하는 비중이 줄어 커널 개선이 지연에 덜 반영된다. 논문은 ShareGPT의 시퀀스가 짧아 이 현상이 두드러진다고 설명한다. 접두사가 긴 작업에서 이득 구간이 넓어지는지는 이 실험만으로 확인되지 않는다.

## 순전파 전용 엔진이 남겨 둔 범위

FlashInfer는 어텐션의 순전파만 지원한다. 학습에 쓰려면 사용자 정의가 가능한 역전파 템플릿이 필요하며, 저자들은 이를 향후 과제로 둔다. 상위 DSL을 어텐션 명세로 컴파일하는 작업과 다른 백엔드용 코드 생성도 향후 과제다. 현재 템플릿이 지원하는 대상은 Turing부터 Hopper까지의 NVIDIA GPU다.

설계의 일반성은 계산과 타일 스케줄링을 분리한 데서 나온다. 논문은 이 덕분에 Flash-Decoding이나 Lean Attention 같은 타일 분할 전략도 스케줄러 쪽에서 표현할 수 있다고 설명한다. GPU 가상 메모리로 페이지 변환을 처리하는 vAttention과는 연속 KV 캐시용 커널을 생성해 함께 쓸 수 있다. Quest처럼 KV 희소성이 동적으로 바뀌는 경우에는 가상 메모리만으로 해결되지 않아 블록 희소 커널이 여전히 유효하다는 것이 논문의 입장이다.

수치를 다른 환경으로 옮길 때는 측정 조건을 함께 봐야 한다. 결과는 A100 40GB와 H100 80GB, f16 정밀도에서 얻은 것이다. 종단 간 서빙 비교의 상대는 Triton 백엔드이고, 4.1절에는 조정된 요청률의 실제 값이 적혀 있지 않다. 스텝마다 CPU에서 도는 `plan`은 레이어 간 재사용으로 비용이 분산된다고 설명하지만, 그 시간을 따로 잰 결과는 4절에 제시되지 않았다. 레이어 수가 적거나 스텝이 매우 짧은 모델에 적용한다면 먼저 측정할 항목이다.
