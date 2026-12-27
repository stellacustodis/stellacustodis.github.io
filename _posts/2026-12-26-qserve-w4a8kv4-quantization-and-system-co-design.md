---
title: "QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving"
seo_title: "QServe 논문 리뷰: W4A8KV4 양자화와 LLM 서빙 설계"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/qserve-w4a8kv4-quantization-and-system-co-design/
categories:
  - AI
  - Paper Review
tags: [paper-review, quantization, llm-serving, kv-cache, gpu-kernel]
description: "가중치 4비트·활성 8비트·KV 캐시 4비트 모델을 INT8 텐서 코어에서 실행하기 위해 점진적 그룹 양자화, SmoothAttention, GPU 커널을 함께 설계한 QServe를 정리한다."
related: [flashattention-4-algorithm-and-kernel-pipelining, eagle-3-scaling-up-inference-acceleration-of-lar]
paper:
  authors: "Yujun Lin, Haotian Tang, Shang Yang, Zhekai Zhang, Guangxuan Xiao, Chuang Gan, Song Han"
  venue: "MLSys 2025"
  institutions: ["MIT", "University of Massachusetts Amherst", "MIT-IBM Watson AI Lab", "NVIDIA"]
  notable_authors: ["Song Han"]
  url: "https://hanlab.mit.edu/projects/qserve"
  code: "https://github.com/mit-han-lab/omniserve"
---

LLM의 가중치와 활성을 INT4까지 내려도 클라우드 서빙 처리량은 이론만큼 오르지 않는다. QServe는 그 원인을 GPU의 느린 CUDA 코어에서 실행되는 역양자화(dequantization)에서 찾는다. 해법은 가중치 4비트·활성 8비트·KV 캐시 4비트(W4A8KV4)를 쓰는 양자화 알고리즘 QoQ와, 이 정밀도를 INT8 텐서 코어에서 실행하는 커널을 함께 설계하는 것이다. 입력 1024토큰, 출력 512토큰 조건에서 최대 처리량은 TensorRT-LLM의 가장 빠른 정밀도 설정 대비 A100에서 1.17~2.38배, L40S에서 1.39~3.47배로 보고된다.

## W4A4 GEMM이 주 루프에서 잃는 시간

서빙용 정수 양자화는 크게 W8A8, W4A16, W4A4로 나뉜다. W4A4가 쓰는 INT4 텐서 코어의 이론 성능은 INT8의 2배지만, 측정된 처리량은 그 순서를 따르지 않는다. A100에서 Llama-2-7B를 서빙하면 TensorRT-LLM은 FP16 1,468, W4A16 1,474, W8A8 2,104 tokens/s를 내지만, W4A4를 쓰는 Atom은 986, QuaRot은 817에 그친다. 논문 Figure 2(b)의 이 값은 뒤에 나오는 처리량 표와 절대값이 달라 시스템 간 순서를 보는 데만 쓴다. 논문은 두 시스템의 비효율적인 런타임을 원인의 일부로 인정하면서, 그룹별(per-group)로 양자화한 W4A4 GEMM을 GPU에 올리는 일 자체가 어렵다고 본다.

W4A4에서 정확도를 지키려면 가중치와 활성 모두에 그룹별 양자화가 필요하다. 그룹별 양자화는 행 하나를 $g$개 열 단위로 쪼개 그룹마다 스케일과 영점을 따로 두는 방식이다. 논문은 W4A4 방식인 QuaRot에서 그룹별을 채널별(per-channel)로 바꾸면 perplexity가 0.2 나빠진다는 보고를 인용한다.

이 그룹별 스케일이 실행 시간 문제를 만든다. $m \times n \times k$ GEMM $\mathbf{Y}_{m\times n} = \mathbf{X}_{m\times k}\mathbf{W}^T_{n\times k}$에서 GPU 커널은 $m$, $n$ 방향을 병렬로 나누고, 축소 차원 $k$는 순차 루프로 돈다. 이 주 루프(main loop)는 100회 이상 반복되며 커널 실행 시간의 대부분을 차지한다. 스케일이 $k$ 방향으로 바뀌면 부분합을 끝까지 정수로 누적할 수 없어, 역양자화가 루프 안으로 들어온다.

| 커널 | 행렬 연산 | 주 루프 안의 CUDA 코어 역양자화 |
|---|---|---|
| TensorRT-LLM W8A8 | INT8 텐서 코어 | 없음 (에필로그에서 처리) |
| TensorRT-LLM W4A16 | FP16 텐서 코어 | 가중치 INT4 → FP16 |
| Atom W4A4 | INT4 텐서 코어 | 부분합 INT32 → FP32 변환과 누적 |
| QServe W4A8 | INT8 텐서 코어 | 가중치 INT4 → INT8, 4개씩 병렬 |

A100·H100급 GPU에서 FP32 CUDA 코어의 최대 성능은 INT4 텐서 코어의 2%다. 부분합 하나를 역양자화하는 비용이 텐서 코어 MAC 50회와 같다는 뜻이다. 레지스터 문제도 겹친다. Atom은 부분합용 레지스터를 INT32와 FP32 두 벌 유지하는데, 출력 고정(output stationary) 데이터플로는 원래 부분합에 레지스터를 많이 쓴다. 워프당 레지스터가 늘면 동시에 떠 있는 워프 수가 줄고, 워프 전환으로 지연을 숨길 여지도 줄어든다. 논문은 QServe가 부분합이 아니라 가중치를 역양자화하는 이유로 레지스터 압력이 더 낮다는 점을 든다.

![네 가지 양자화 GEMM 커널의 주 루프 구조 비교](/assets/img/posts/qserve-w4a8kv4-quantization-and-system-co-design/figure5.png){: w="800" }
_그림 1. 커널별로 CUDA 코어 연산이 주 루프 안에 있는지 밖에 있는지를 비교한다 (논문 Figure 5)_

## 배치 78을 경계로 갈리는 A100 루프라인

입력 1024토큰, 출력 512토큰인 대화 조건에서 디코딩 단계는 프리필 단계보다 약 6배 오래 걸린다. 그래서 논문은 디코딩의 GEMM과 어텐션에 분석을 집중한다. GEMM의 연산 강도(MACs/element)는 $n, k \gg m$일 때 약 $m$이다. 연산량은 $mnk$이고, 오가는 원소 수는 가중치 $nk$가 지배하기 때문이다. 디코딩에서 $m$은 동시에 처리하는 시퀀스 수다.

A100 루프라인에서 $m < 78$이면 메모리가 병목이라 가중치가 작은 W4A16이 유리하고, $m > 78$이면 연산이 병목이라 INT8 텐서 코어를 쓰는 W8A8이 유리하다. 이 경계는 논문이 적은 A100 사양으로 검산할 수 있다. 텐서 코어 최대 성능은 FP16 312, INT8 624, INT4 1248 TOPS이고 메모리 대역폭은 2 TB/s다. MAC 하나를 연산 2회로 세고 가중치 트래픽만 고려하면, W8A8의 메모리 제한 직선은 $m = 78$에서 W4A16의 연산 상한인 312 TOPS에 닿는다.

W4A8은 가중치 트래픽을 4비트로 줄이면서 INT8 텐서 코어의 연산 상한을 쓰므로 양쪽 구간을 모두 덮는다. 같은 가정에서 W4A8은 $m = 78$일 때 INT8 상한인 624 TOPS에 도달한다. 단, 모든 행렬 연산이 INT8 텐서 코어에서 실행된다는 전제가 붙는다. 그보다 큰 배치에서는 W4A4의 이론 성능이 더 높지만, 앞 절의 주 루프 비용 때문에 Ampere와 Hopper에서는 실현되지 않는다는 것이 논문의 주장이다.

어텐션은 사정이 다르다. 디코딩 어텐션은 시퀀스마다 다른 KV 캐시를 읽는 배치 GEMV라서, 배치를 키워도 연산 강도가 1 MAC/element에 머문다. 메모리 트래픽을 KV 캐시가 지배하므로 KV를 8비트에서 4비트로 줄이면 이론 최대 성능이 2배가 된다.

## 채널별 INT8 위에 그룹별 INT4를 얹는 점진적 양자화

W4A8을 INT8 텐서 코어에서 돌리려면, 4비트 가중치를 정수 연산만으로 8비트 가중치로 되돌릴 수 있어야 한다. 점진적 그룹 양자화(progressive group quantization)는 이 조건을 양자화 순서로 만족시킨다. 출력 채널 수를 $n$, 입력 채널 수를 $k$, 그룹 크기를 $g$라 하면 두 단계는 다음과 같다.

$$
\hat{\mathbf{W}} = \mathbf{Q}_{\mathbf{W}\mathrm{s8}}^{(0)} \cdot \mathbf{s}_{\mathrm{fp16}}^{(0)} \tag{1}
$$

$$
\mathbf{Q}_{\mathbf{W}\mathrm{s8}}^{(0)} = (\mathbf{Q}_{\mathbf{W}\mathrm{u4}} - \mathbf{z}_{\mathrm{u4}}) \cdot \mathbf{s}_{\mathrm{u8}}^{(1)} \tag{2}
$$

| 기호 | 형상 | 역할 |
|---|---|---|
| $\mathbf{Q}_{\mathbf{W}\mathrm{s8}}^{(0)}$ | $n \times k$ | 텐서 코어에 들어가는 8비트 중간 가중치 |
| $\mathbf{s}_{\mathrm{fp16}}^{(0)}$ | $n \times 1$ | 출력 채널별 FP16 스케일, 에필로그에서 적용 |
| $\mathbf{Q}_{\mathbf{W}\mathrm{u4}}$ | $n \times k$ | 메모리에 저장되는 부호 없는 4비트 가중치 |
| $\mathbf{z}_{\mathrm{u4}}$, $\mathbf{s}_{\mathrm{u8}}^{(1)}$ | $n \times k/g$ | 그룹별 4비트 영점과 8비트 정수 스케일 |

부동소수점 스케일은 출력 채널마다 하나뿐이고 $k$ 방향으로는 바뀌지 않는다. 그래서 식 (1)의 곱은 주 루프 밖으로 빠지고, 루프 안에는 식 (2)의 정수 연산만 남는다.

VSQuant나 QLoRA의 DoubleQuant도 스케일을 두 단계로 두지만 순서가 반대다. 이들은 가중치를 목표 정밀도로 먼저 그룹 양자화한 뒤, 그 부동소수점 그룹 스케일을 다시 양자화한다.

$$
\hat{\mathbf{W}} = \mathbf{Q}_{\mathbf{W}\mathrm{s4}} \cdot \mathbf{s}_{\mathrm{fp16}}, \quad \hat{\mathbf{s}}_{\mathrm{fp16}} = \mathbf{s}_{\mathrm{u8}}^{(1)} \cdot \mathbf{s}_{\mathrm{fp16}}^{(0)} \tag{9}
$$

이 경우 $\mathbf{Q}_{\mathbf{W}\mathrm{s4}}$에 $\mathbf{s}_{\mathrm{u8}}^{(1)}$을 곱해도 8비트 가중치 텐서가 나오지 않는다. 결국 스케일과 가중치를 부동소수점으로 풀어 계산하게 되고, 최대 처리량이 제한된다. 같은 계열의 DGQ는 스케일에 제약을 걸어 INT8 텐서 코어를 쓰지만 역양자화 커널과 GEMM 커널이 분리되어 있어, W4A8 GEMM의 전체 지연이 cuBLAS의 W8A8 GEMM보다 길다. QServe의 그룹별 W4A8 GEMM은 같은 cuBLAS W8A8보다 1.5배 빠르다고 보고된다.

이 절에 쓰인 원리는 [부동소수점과 양자화](/posts/cs-floating-point/)에서 다룬다.

### 1단계 범위를 [-119, 119]로 줄이는 이유

식 (1)과 (2)를 그대로 적용하면 되돌린 값이 8비트를 넘을 수 있다. 8비트 가중치 그룹이 $[-113, 120]$에 있으면 스케일은 16, 영점은 7이 된다. 값 120은 4비트에서 15로 양자화되고, 되돌리면 $(15 - 7) \times 16 = 128$로 INT8 상한 127을 벗어난다. 포화(saturation) 연산을 켜면 막을 수 있지만 속도가 최대 67% 떨어진다.

논문은 범위 자체를 줄인다. 반올림 오차는 스케일의 절반을 넘지 않으므로 다음이 성립한다.

$$
\hat{q}_{s8} = \left\lfloor \frac{q_{s8}}{s_{u8}} \right\rceil \cdot s_{u8} \le q_{s8} + \frac{1}{2} s_{u8}
$$

우변이 127 이하면 넘침이 없다. 논문은 $s_{u8} \le 17$을 근거로 $q_{s8} \le 119.5$를 적고 1단계 범위를 $[-119, 119]$로 정한다. 다만 17을 그대로 대입하면 경계는 119보다 아래로 내려간다. 줄인 범위에서 스케일 상한을 다시 계산하면 119가 맞아떨어진다. $s_{u8} \le \lfloor (119-(-119))/15 \rceil = 16$이고, $119 + 16/2 = 127$이므로 되돌린 값이 INT8 안에 남는다. 음수 쪽도 대칭이다.

이 보호 범위의 대가는 1단계 해상도다. 최대 레벨을 127에서 119로 줄이면 채널 스케일이 약 1.07배 커진다.

![점진적 그룹 양자화의 두 단계와 수치 예시](/assets/img/posts/qserve-w4a8kv4-quantization-and-system-co-design/figure6.png){: w="800" }
_그림 2. 가중치 하나가 8비트를 거쳐 4비트로 저장되고 다시 INT8 범위 안으로 돌아오는 과정 (논문 Figure 6)_

두 단계를 계산 순서로 풀어쓰면 다음과 같다.

```python
import numpy as np

def rnd(x):
    return np.floor(x + 0.5)

def progressive_group_quantize(W, g):              # W: [n, k], k는 g의 배수
    s0 = np.abs(W).max(axis=1, keepdims=True) / 119    # [n, 1] 채널별 스케일
    Q8 = rnd(W / s0)                                   # [n, k], 범위 [-119, 119]

    G = Q8.reshape(W.shape[0], -1, g)                  # [n, k/g, g]
    qmax = np.maximum(G.max(-1, keepdims=True), 0)     # 0을 포함시켜 z를 [0, 15]에 둔다
    qmin = np.minimum(G.min(-1, keepdims=True), 0)
    s1 = np.maximum(rnd((qmax - qmin) / 15), 1)        # [n, k/g, 1] 정수 스케일
    z = np.clip(rnd(-qmin / s1), 0, 15)
    Q4 = np.clip(rnd(G / s1 + z), 0, 15)
    return Q4, z, s1, s0

def dequantize_to_int8(Q4, z, s1):
    return Q4 * s1 - z * s1                            # 곱셈 먼저, 뺄셈 나중
```

`qmin`과 `qmax`에 0을 포함시킨 것과 `s1`의 하한 1은 논문에 없는 보충 처리다. 영점이 부호 없는 4비트라는 정의를 지키려면 그룹의 값이 모두 양수이거나 모두 음수일 때도 범위에 0이 들어가야 한다. 또 그룹 안의 폭이 좁으면 반올림한 정수 스케일이 0이 될 수 있다.

## Key의 이상치 채널을 Query로 넘기는 SmoothAttention

KV 캐시의 크기 분포를 보면 Value에는 뚜렷한 이상치가 없고, Key에는 헤드마다 고정된 이상치 채널이 있다. 이 채널의 값은 대부분의 활성보다 약 10배 크다. KV8에서는 감당되지만 레벨 수가 적은 KV4에서는 정확도를 크게 떨어뜨린다. SmoothAttention은 Key를 채널별 계수 $\lambda$로 나누고 같은 계수를 Query에 곱한다.

$$
\mathbf{Z} = (\mathbf{Q}\mathbf{\Lambda}) \cdot \left(\mathbf{K}\mathbf{\Lambda}^{-1}\right)^T, \quad \mathbf{\Lambda} = \mathrm{diag}(\lambda) \tag{3}
$$

$$
\lambda_i = \max\left(\lvert\mathbf{K}_i\rvert\right)^{\alpha} \tag{4}
$$

$\mathbf{\Lambda}$와 $\mathbf{\Lambda}^{-1}$이 상쇄되므로 어텐션 점수는 바뀌지 않는다. SmoothQuant는 활성의 어려움을 가중치로 옮기고, 가중치도 양자화 대상이라 이동 강도를 탐색해야 한다. 여기서는 Query를 양자화하지 않으므로 Key만 보고 계수를 정할 수 있고, 논문은 $\alpha = 0.5$로 충분하다고 쓴다. 식 (4)를 대입하면 나눈 뒤 채널 최댓값은 $\max(\lvert\mathbf{K}_i\rvert)^{1-\alpha}$가 된다. $\alpha = 0.5$에서는 채널 간 10배 차이가 $\sqrt{10}$배로 줄어든다.

별도의 스케일링 커널을 부르지 않으려면 $\mathbf{\Lambda}$를 앞쪽 투영 가중치에 합쳐야 하는데, 투영과 어텐션 사이에 RoPE가 있다. RoPE는 헤드 안에서 채널 $i$와 $i + D/2$를 짝지어 회전시킨다. 2차원 회전과 대각 스케일링은 두 대각 원소가 같아야 임의의 각도에서 순서를 바꿀 수 있으므로, 짝지은 두 채널에 같은 계수를 강제한다.

$$
\lambda_i = \lambda_{i+\frac{D}{2}} = \max\left(\max\left(\lvert\mathbf{K}_i\rvert\right), \max\left(\lvert\mathbf{K}_{i+\frac{D}{2}}\rvert\right)\right)^{\alpha} \tag{5}
$$

이 제약 아래에서 $\mathbf{W}_Q \leftarrow \mathbf{\Lambda}\mathbf{W}_Q$, $\mathbf{W}_K \leftarrow \mathbf{\Lambda}^{-1}\mathbf{W}_K$로 융합한다. $\mathbf{\Lambda}$는 출력 채널 단위로 곱해지고 식 (1)의 스케일도 출력 채널마다 하나다. 따라서 식 (1)의 정의만 놓고 보면 이 융합은 정수 가중치를 바꾸지 않고 $\mathbf{s}_{\mathrm{fp16}}^{(0)}$에 흡수된다. 구현에서 식 (4)를 그대로 쓰고 짝 제약을 빠뜨리면, 융합한 모델의 어텐션 점수가 원래 모델과 달라진다.

![Key와 Value 캐시의 크기 분포, SmoothAttention 전후](/assets/img/posts/qserve-w4a8kv4-quantization-and-system-co-design/figure7.png){: w="700" }
_그림 3. 이상치가 Key의 특정 채널에 몰려 있고, 계수를 적용한 뒤 완화되는지 확인한다 (논문 Figure 7)_

## 활성 이상치와 4비트 가중치 오차를 줄이는 네 가지 보조 처리

선형 계층에 들어오는 활성 이상치는 계층의 위치에 따라 회전이나 평활화로 다루고, 가중치에는 채널 재배열과 클리핑을 적용한다.

- **블록 입력 회전**: QKV 투영과 FFN 첫 계층의 입력에 스케일된 아다마르(Hadamard) 행렬 $\mathbf{Q}$를 곱한다. $\mathbf{Q}\mathbf{Q}^T = \mathbf{I}$이므로 가중치를 함께 회전하면 출력이 보존된다. 각 채널이 모든 채널의 선형 결합이 되어 이상치가 퍼지고, 회전 행렬은 앞 블록의 출력 계층 가중치에 합쳐진다.
- **블록 출력 계층 평활화**: 어텐션 출력 투영과 FFN 둘째 계층의 입력을 채널별 계수로 나눈다. 이동 강도는 0에 가깝게 둔다. 계수가 활성보다 가중치로 정해진다는 뜻이며, SmoothQuant의 관찰과 다르다.
- **활성 인지 채널 재배열**: $\max(\lvert\mathbf{X}\rvert)$로 입력 채널의 중요도를 정하고, 비슷한 채널끼리 같은 양자화 그룹에 넣는다. 중요한 가중치를 FP16으로 남기는 혼합 정밀도 방식을 대신한다.
- **가중치 클리핑**: 동적 범위에 곱할 비율을 격자 탐색한다. 대부분의 계층은 계층 출력 오차를, `q_proj`와 `k_proj`는 블록 출력 오차를 최소화한다.

논문은 SmoothAttention의 지수, 평활화의 이동 강도, 클리핑 비율에 모두 $\alpha$를 쓴다. 서로 다른 하이퍼파라미터이므로 설정 파일에서는 이름을 나눠야 한다.

## W4A8 GEMM 주 루프에서 덜어낸 CUDA 연산

QServe의 GEMM은 W4A8 입력을 받아 FP16을 출력한다. 활성 양자화는 앞선 LayerNorm이나 활성 함수 커널에 융합하고, 어텐션 출력 투영 앞에만 별도의 양자화 노드를 둔다. 남은 비용은 주 루프 안의 주소 계산과 가중치 역양자화다.

### 계산 순서대로 저장하는 가중치

INT8 텐서 코어 명령은 스레드마다 띄엄띄엄 떨어진 데이터를 요구한다. 스레드 0은 입력 채널 0~3 다음에 16~19를 쓴다. 단순하게 구현하면 네 채널마다 주소를 계산해야 하는데, A100에서 CUDA 코어의 처리량은 INT8 텐서 코어의 32분의 1이다. W8A8에서는 `ldmatrix` 명령이 연속된 128비트를 읽어 스레드에 자동으로 나눠 주므로 문제가 없다. 그러나 `ldmatrix`는 원소 수가 아니라 바이트 수를 맞춰 분배한다. 저장은 4비트, 계산은 8비트인 W4A8에서는 스레드 0이 스레드 1의 몫까지 받는다.

QServe는 가중치를 32×32 타일로 나누고, 스레드가 계산에 쓰는 순서대로 미리 저장한다. 스레드 0이 쓰는 32개 채널을 128비트 워드 하나로 묶고 스레드 1의 몫을 바로 뒤에 두는 식이다. 가중치는 고정값이라 재배열에 실행 시간 비용이 없고, 주소 계산은 `ldmatrix` 수준으로 줄며 128비트 단위 접근도 유지된다. 영점과 스케일도 같은 순서로 재배열한다.

![ldmatrix의 저장-계산 불일치와 계산 순서 재배열](/assets/img/posts/qserve-w4a8kv4-quantization-and-system-co-design/figure9.png){: w="700" }
_그림 4. 4비트 저장에서 스레드별 데이터가 어긋나는 지점과, 오프라인 재배열로 맞춘 배치 (논문 Figure 9)_

이 절에 쓰인 원리는 [파이프라인과 분기 예측, SIMD](/posts/cs-pipeline-simd/)에서 다룬다.

### 곱셈을 뺄셈보다 먼저 하는 이유

역양자화는 UINT4를 UINT8로 푸는 단계와, 스케일·영점을 적용하는 단계로 나뉜다. 첫 단계는 가중치 32개를 $w_0, w_{16}, w_1, w_{17}, \dots$ 순서로 저장해 두면 마스크 두 번과 시프트 한 번으로 끝난다.

둘째 단계에서 식 (2)의 순서대로 영점을 먼저 빼면 값이 음수가 될 수 있다. NVIDIA GPU에는 INT8 덧셈 네 개를 한 번에 처리하는 `vadd4`가 있지만, 대응하는 4-way INT8 곱셈 명령은 없다. 그래서 8비트 스케일의 상위에 0을 24개 채운 32비트 곱셈으로 네 바이트를 동시에 곱한다. 이 방식은 바이트별 곱이 8비트 안에 머물 때만 맞는다. 음수를 2의 보수로 담은 바이트에 곱하면 넘친 비트가 이웃 바이트를 오염시킨다.

식 (2)를 $\mathbf{Q}_{\mathbf{W}\mathrm{u4}} \cdot \mathbf{s} - \mathbf{z} \cdot \mathbf{s}$로 전개해 곱셈을 먼저 하면 피연산자가 모두 음이 아닌 수다. 보호 범위에서 스케일 상한은 16이고 4비트 최댓값은 15이므로 곱은 최대 $15 \times 16 = 240$이며, 부호 없는 8비트에 들어간다. 이어지는 뺄셈의 최종 결과도 앞에서 확인한 대로 INT8 안에 있다. $[-119, 119]$라는 범위가 정확도 설정이면서 레지스터 수준 병렬성(register-level parallelism)의 성립 조건인 셈이다.

![뺄셈 우선과 곱셈 우선의 레지스터 수준 병렬성 비교](/assets/img/posts/qserve-w4a8kv4-quantization-and-system-co-design/figure10.png){: w="700" }
_그림 5. 뺄셈을 먼저 하면 4-way 곱셈이 넘치고, 곱셈을 먼저 하면 네 값이 각자의 바이트에 머문다 (논문 Figure 10)_

그림 5의 16진수 표기에는 오기로 보이는 곳이 있다. (a)의 -5는 2의 보수로 `0xF1`이 아니라 `0xFB`이고, (b)에서 -16을 더하는 `vadd4`의 피연산자는 바이트마다 `0xF8`이 아니라 `0xF0`이어야 그림의 결과와 맞는다.

### 채널별 양자화에서는 영점까지 루프 밖으로 나간다

채널별 W4A8에는 2단계 스케일이 없고 영점도 출력 채널마다 하나다. 이때 GEMM은 다음과 같이 나뉜다.

$$
\begin{aligned}
\mathbf{O} &= (\mathbf{Q}_{\mathbf{X}} \odot \mathbf{S}_{\mathbf{X}})(\mathbf{Q}_{\mathbf{W}} \odot \mathbf{S}_{\mathbf{W}} - \mathbf{ZS}_{\mathbf{W}}) \\
&= (\mathbf{Q}_{\mathbf{X}}\mathbf{Q}_{\mathbf{W}}) \odot (\mathbf{s}_{\mathbf{W}} \times \mathbf{s}_{\mathbf{X}}) - (\mathbf{Q}_{\mathbf{X}} \odot \mathbf{S}_{\mathbf{X}})\mathbf{ZS}_{\mathbf{W}}
\end{aligned} \tag{12}
$$

$\mathbf{Q}_{\mathbf{X}}$와 $\mathbf{Q}_{\mathbf{W}}$는 양자화된 활성과 가중치, $\mathbf{s}_{\mathbf{X}}$와 $\mathbf{s}_{\mathbf{W}}$는 각각의 스케일 벡터다. $\mathbf{ZS}_{\mathbf{W}}$는 영점과 가중치 스케일의 원소별 곱을 행렬로 펼친 것이다. 첫 항은 W8A8 GEMM과 같은 꼴이라 스케일을 에필로그에서 곱한다. 둘째 항에서는 양자화된 활성 $\mathbf{Q}_{\mathbf{X}} \odot \mathbf{S}_{\mathbf{X}}$를 양자화 전의 $\mathbf{X}$로 바꾼다. 이 치환은 정확한 등식 변형이 아니라 근사다. 치환한 항은 다음처럼 외적으로 정리된다.

$$
\mathbf{X}(\mathbf{ZS}_{\mathbf{W}}) = \mathbf{t}_{\mathbf{X}} \times (\mathbf{z}_{\mathbf{W}} \odot \mathbf{s}_{\mathbf{W}}), \quad \mathbf{t}_{\mathbf{X}} = \mathbf{X}\mathbf{1}_k \tag{13}
$$

외적으로 접히는 이유는 $\mathbf{ZS}_{\mathbf{W}}$가 입력 채널 방향으로 같은 값을 갖기 때문이다. $\mathbf{X}$를 토큰마다 입력 채널에 대해 합한 $\mathbf{t}_{\mathbf{X}}$만 있으면 되고, $\mathbf{t}_{\mathbf{X}}$는 앞선 메모리 병목 커널에 융합해 미리 구한다. 그룹별 양자화에서는 영점이 $k$ 방향으로 바뀌어 이 묶음이 성립하지 않으므로 뺄셈이 루프 안에 남는다.

전체 실행 순서는 다음과 같다.

```text
오프라인
  4비트 가중치, 영점, 스케일을 스레드의 계산 순서로 재배열

주 루프 (축소 차원 k를 따라 순차 반복)
  1. INT8 활성 타일과 4비트 가중치 타일을 적재
  2. 마스크 2회 + 시프트 1회로 UINT4 → UINT8
  3. [그룹별만] 4개씩 s1을 곱한 뒤 vadd4로 z*s1을 뺌
  4. INT8 텐서 코어로 행렬 곱, INT32 부분합 누적

에필로그
  5. 부분합을 부동소수점으로 바꾸고 채널·토큰 스케일 적용
  6. [채널별만] t_X × (z_W ⊙ s_W)를 뺌
```

그룹별 커널의 역양자화 오버헤드는 TensorRT-LLM W4A16과 비슷한 수준으로 측정된다. 계산은 INT8 텐서 코어에서 하므로 처리량은 2배 높다.

## A100에서 KV4 어텐션이 KV8보다 느려진 원인

TensorRT-LLM의 KV8 커널에서 캐시 접근만 4비트로 바꾸면 L40S에서는 1.7배 빨라지지만 A100에서는 오히려 느려진다. 아래는 A100의 어텐션 커널 지연이며, 괄호는 KV8 대비 속도다.

| 시퀀스 길이 | KV8 | KV4 (단순 교체) | KV4 (QServe) |
|---:|---:|---:|---:|
| 128 | 0.09 ms | 0.10 ms (0.87×) | 0.07 ms (1.29×) |
| 256 | 0.14 ms | 0.16 ms (0.86×) | 0.11 ms (1.32×) |
| 512 | 0.23 ms | 0.27 ms (0.87×) | 0.16 ms (1.44×) |
| 1024 | 0.42 ms | 0.48 ms (0.88×) | 0.28 ms (1.49×) |
| 1536 | 0.62 ms | 0.69 ms (0.90×) | 0.41 ms (1.51×) |

루프라인의 2배 이득은 어텐션이 메모리 병목이라는 가정에서 나온다. 그런데 디코딩 어텐션은 CUDA 코어에서 돌고, INT4 값 하나를 풀려면 마스크, 시프트, 형 변환, 곱셈, 뺄셈으로 ALU 연산 5회가 든다. 1바이트에 INT4 값이 2개 들어가므로 역양자화만으로 $5 \times 2 = 10$ Ops/Byte다. A100 FP32 CUDA 코어의 루프라인 전환점은 9.8 Ops/Byte라서, 융합된 커널은 연산 병목으로 넘어간다.

QServe는 전환점을 뒤로 미루면서 연산 강도를 낮춘다. FP32 연산을 FP16으로 바꿔 연산 상한을 두 배로 올리고, 비트 트릭으로 역양자화를 원소당 2회 연산으로 줄인다. 64×1024 입력에서 A100 지연은 다음 순서로 내려간다.

1. 단순 교체한 KV4 커널: 0.48 ms
2. 비트 트릭 적용: 0.44 ms
3. 제어 흐름 단순화: 0.05 ms 추가 감소
4. QK 곱과 SV 곱의 FP16 전환: 각각 0.03 ms 감소
5. 역양자화 파라미터의 비동기 프리페치: 최종 0.28 ms

KV 양자화의 입도도 바뀐다. vLLM과 TensorRT-LLM의 KV 양자화는 오프라인에서 구한 텐서별 정적 스케일을 쓴다. 4비트에서는 헤드별 동적 양자화가 필요하므로, QServe는 페이지 단위 KV 캐시 안에서 양자화된 특징 바로 뒤에 헤드별 FP16 스케일과 영점을 저장하고 실행 중에 갱신한다.

이 절에 쓰인 원리는 [GPU 실행 모델과 메모리 대역폭](/posts/cs-gpu-execution/)에서 다룬다.

## Llama-3-8B에서 더 벌어지는 perplexity 차이

WikiText2 perplexity를 시퀀스 길이 2048에서 비교한 결과다. QuaRot과 Atom은 Pile 검증 세트로 보정한 값이다. g128은 그룹 크기 128을 뜻하며, W4A4 g128의 두 방법은 활성에도 그룹 양자화를 적용한다.

| 정밀도 | 방법 | Llama-3-8B | Llama-2-7B | Llama-2-70B | Mistral-7B |
|---|---|---:|---:|---:|---:|
| FP16 | - | 6.14 | 5.47 | 3.32 | 5.25 |
| W8A8 | SmoothQuant | 6.28 | 5.54 | 3.36 | 5.29 |
| W4A16 g128 | AWQ | 6.54 | 5.60 | 3.41 | 5.37 |
| W4A4 | QuaRot | 8.33 | 6.19 | 3.83 | 5.77 |
| W4A4 g128 | QuaRot | 7.51 | 6.00 | 3.64 | 5.58 |
| W4A4 g128 | Atom | 7.76 | 6.12 | 3.73 | 5.76 |
| W4A8KV4 | AWQ | 7.90 | 6.28 | 3.68 | 5.92 |
| W4A8KV4 | QoQ | 6.81 | 5.75 | 3.50 | 5.44 |
| W4A8KV4 g128 | AWQ | 6.94 | 5.83 | 3.51 | 5.50 |
| W4A8KV4 g128 | QoQ | 6.70 | 5.67 | 3.46 | 5.41 |

QoQ는 W4A4 계열보다 일관되게 낮지만 무손실은 아니다. 네 모델 모두 W8A8이나 W4A16보다 perplexity가 높고, FP16과의 거리는 Llama-3-8B에서 가장 크다. AWQ와의 차이는 그룹별보다 채널별 설정에서 더 크다. 그룹 스케일이 없을 때 QoQ의 보조 처리들이 더 많은 일을 하는 것으로 읽을 수 있다.

상식 추론 다섯 과제의 평균 정확도는 FP16과 QoQ g128이 Llama-2-7B에서 68.98과 67.95, 13B에서 71.72와 70.83, 70B에서 76.57과 76.40이다. Llama-3.1-8B-Instruct의 LongBench 평균은 BF16의 38.52에서 38.38로 거의 유지된다. 다만 과제별로는 TREC이 72.50에서 71.00으로, MultiFieldQA-En이 29.22에서 27.65로 떨어져 평균에 가려진 하락이 있다.

각 기법의 기여는 Llama-2-7B, L40S, 요청 64개(입력 1024, 출력 512) 조건에서 순차적으로 측정했다. 아래 perplexity는 해당 단계까지 누적해서 적용한 값이고, 괄호 안의 배율은 정밀도를 낮추기 직전 단계와 비교한 처리량이다. `-`는 논문이 값을 따로 표기하지 않은 단계다.

| 누적 단계 | perplexity | 처리량과 메모리 |
|---|---:|---|
| 8비트 기준선 (W8A8KV8) | 5.58 | 1367 tokens/s |
| 가중치 4비트 (W4A8KV8) | 6.00 | 1538 tokens/s (1.12배), GPU 메모리 3.5GB 절약 |
| 블록 회전과 평활화 | 5.82 | - |
| 가중치 클리핑 | 5.66 | - |
| KV 4비트 (W4A8KV4) | 5.80 | 2254 tokens/s (1.47배), GPU 메모리 약 절반 |
| SmoothAttention | 5.75 | 시스템 오버헤드 없음 |
| 점진적 그룹 양자화 | 5.70 | 2190 tokens/s |
| 활성 인지 재배열 | 5.67 | - |

이 조건에서 처리량을 더 크게 올린 단계는 가중치가 아니라 KV 캐시의 4비트화다. 가중치를 4비트로 낮추며 생긴 손실은 회전·평활화와 클리핑이 대부분 회복해 perplexity를 6.00에서 5.66으로 낮춘다. KV 캐시까지 4비트로 바꾸면 5.80으로 다시 오르는데, SmoothAttention이 5.75로 되돌리고 가중치 쪽 처리인 그룹 양자화와 재배열이 5.67까지 더 낮춘다.

![양자화 기법별 perplexity, 처리량, 메모리 변화](/assets/img/posts/qserve-w4a8kv4-quantization-and-system-co-design/figure12.png){: w="800" }
_그림 6. 단계별 가중치·KV 캐시 메모리와 Atom·QuaRot의 값을 함께 비교한다 (논문 Figure 12)_

## 8개 모델 중 6개에서 A100을 넘은 L40S

처리량은 같은 메모리 제약에서 낼 수 있는 최대값(tokens/s)이다. TensorRT-LLM 열은 FP16, W8A8, W4A16 중 가장 빠른 설정이며, 메모리 예산은 A100이 80GB, L40S가 48GB다.

| 모델 | A100 TensorRT-LLM | A100 QServe | 향상 | L40S TensorRT-LLM | L40S QServe | 향상 |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3-8B | 2503 (FP16) | 3005 | 1.20× | 2634 (W8A8) | 3656 | 1.39× |
| Llama-2-7B | 2334 (W8A8) | 2908 | 1.25× | 1271 (W8A8) | 2394 | 1.88× |
| Mistral-7B | 2427 (W8A8) | 2970 | 1.22× | 2569 (W8A8) | 3774 | 1.47× |
| Llama-2-13B | 1277 (W8A8) | 1741 | 1.36× | 440 (W8A8) | 1327 | 3.02× |
| Llama-30B | 361 (W8A8) | 749 | 2.07× | 148 (W4A16) | 504 | 3.41× |
| Yi-34B | 649 (W8A8) | 797 | 1.23× | 364 (W8A8) | 869 | 2.39× |
| Llama-2-70B | 358 (W4A16) | 419 | 1.17× | 119 (W4A16) | 286 | 2.40× |
| Qwen1.5-72B | 143 (W4A16) | 340 | 2.38× | 17 (W4A16) | 59 | 3.47× |

L40S의 QServe는 34B 이하 여섯 모델에서 A100의 TensorRT-LLM보다 빠르다. 논문은 A100이 L40S보다 3배 비싸다는 점을 들어 비용 절감 근거로 쓴다. 70B급에서는 이 관계가 뒤집힌다. Llama-2-70B는 286 대 358, Qwen1.5-72B는 59 대 143으로 A100이 앞선다.

향상의 출처는 커널 속도와 배치 크기 둘이다. L40S의 Llama-2-7B에서 1.88배는 같은 배치에서의 1.45배와 배치 확대에 따른 1.3배로 나뉜다. Llama-2-13B에서는 두 요인이 각각 1.7배로 비슷하다. 가중치와 KV 캐시를 함께 줄여 확보한 메모리가 처리량으로 이어지는 구조라, 메모리가 작은 L40S에서 이득이 더 크게 나타난 것과 맞물린다.

수치를 가져다 쓸 때는 측정 조건을 함께 봐야 한다.

- **GPU마다 양자화 입도가 다르다.** A100은 채널별, L40S는 그룹별 양자화를 쓴다. 역양자화를 맡는 CUDA 코어가 L40S에서 더 강하기 때문이다. A100 처리량에 대응하는 Llama-3-8B의 perplexity는 g128의 6.70이 아니라 채널별의 6.81이다.
- **길이가 고정되어 있다.** 처리량은 입력 1024, 출력 512토큰에서 쟀다. 어텐션과 GEMM의 비중은 배치와 시퀀스 길이에 따라 달라지므로, 다른 길이 분포에 같은 배율을 적용할 근거는 되지 않는다.
- **W4A4 비교 범위가 좁다.** Atom은 Llama-2-7B만 지원하고, QuaRot은 GQA와 페이지 단위 어텐션을 지원하지 않는다. 두 시스템의 속도에는 런타임 비효율도 섞여 있어, 차이를 전부 정밀도 탓으로 돌릴 수 없다.
- **결론이 하드웨어 비율에 묶여 있다.** W4A8의 우위는 텐서 코어와 CUDA 코어의 성능 격차, 4비트 가중치를 INT8로 되돌리는 비용에서 나온다. 이 비율이 다른 GPU라면 루프라인 전환점과 주 루프 비용을 다시 계산해야 한다.
