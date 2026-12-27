---
title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"
seo_title: "FlashAttention 논문 리뷰: GPU 메모리 접근을 줄인 빠른 어텐션"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/flashattention-fast-and-memory-efficient-exact-a/
categories:
  - AI
  - Paper Review
tags: [paper-review, attention, transformer, gpu-kernel, io-complexity, long-context]
description: "FlashAttention은 타일링과 재계산으로 GPU HBM 읽기·쓰기를 줄여 근사 없이 어텐션을 더 빠르고 적은 메모리로 계산한다. HBM 접근량 분석과 하한, 블록 희소 확장, BERT·GPT-2·LRA 실험을 정리한다."
related: [paper-review-transformer, mamba]
paper:
  authors: "Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré"
  venue: "NeurIPS 2022"
  presentation: "Poster"
  institutions: ["Stanford University", "University at Buffalo"]
  notable_authors: ["Stefano Ermon"]
  code: "https://github.com/HazyResearch/flash-attention"
---

셀프 어텐션(self-attention)의 계산량과 메모리는 시퀀스 길이 $N$에 대해 $N^2$으로 늘어난다. 이를 줄이려던 근사 어텐션들은 FLOP을 줄이고도 실제 벽시계 시간(wall-clock time)을 줄이지 못하는 경우가 많았다. FlashAttention은 어텐션 결과를 근사하지 않고 정확히 계산한다. 대신 GPU의 HBM(high bandwidth memory)과 온칩(on-chip) SRAM 사이를 오가는 읽기·쓰기 양을 기준으로 연산 순서를 다시 설계했다. 입력을 블록으로 나눠 softmax를 점진적으로 계산하는 타일링(tiling)과, 역전파에 필요한 $N\times N$ 행렬을 저장하지 않고 다시 계산하는 재계산(recomputation)을 하나의 CUDA 커널에 묶었다. 저자들은 HBM 접근량 분석과 하한 증명, BERT·GPT-2·Long-Range Arena(LRA) 학습 실험으로 이 설계를 뒷받침한다.

## 근사 어텐션이 FLOP을 줄이고도 느렸던 이유: HBM 왕복

선행 연구는 희소 근사(sparse approximation), 저랭크 근사(low-rank approximation), 그리고 둘을 섞은 방법으로 어텐션 계산량을 시퀀스 길이에 대해 선형이나 그에 가까운 수준으로 낮췄다. 그러나 논문에 따르면 상당수는 표준 어텐션보다 벽시계 시간이 빠르지 않았고 널리 채택되지도 않았다. 저자들이 꼽는 주된 이유는 이 방법들이 실제 속도와 꼭 비례하지 않는 FLOP 감소에 집중하고, 메모리 접근(IO) 비용은 무시하는 경향이 있었다는 것이다. 그래서 논문은 메모리 계층 사이의 읽기·쓰기를 비용으로 세는 IO 인지(IO-aware) 설계를 빠져 있던 원칙으로 제시한다.

이 차이는 GPU 메모리 계층의 비대칭에서 나온다. 논문이 예로 드는 A100은 40~80GB HBM을 1.5~2.0TB/s로 쓴다. 108개 스트리밍 멀티프로세서(SM)마다 192KB 온칩 SRAM이 있고, SRAM 대역폭은 약 19TB/s로 추정된다. SRAM은 HBM보다 한 자릿수 빠르지만 용량은 여러 자릿수 작다. 커널(kernel)은 입력을 HBM에서 레지스터·SRAM으로 읽어 계산하고 결과를 다시 HBM에 쓴다. 연산은 메모리 접근 바이트당 산술 연산 수인 산술 강도(arithmetic intensity)에 따라 계산 병목(compute-bound)과 메모리 병목(memory-bound)으로 나뉜다. 내부 차원이 큰 행렬곱과 채널이 많은 합성곱은 계산 병목에 속한다. 활성화·dropout 같은 원소별 연산과 sum·softmax·batch norm·layer norm 같은 축약(reduction)은 메모리 병목에 속한다.

메모리 병목 연산을 빠르게 하는 일반적인 방법은 커널 융합(kernel fusion)이다. 같은 입력에 여러 연산을 적용할 때 입력을 HBM에서 한 번만 읽고, 컴파일러도 원소별 연산을 자동으로 융합한다. 그러나 논문은 학습에서는 역전파에 쓸 중간값을 HBM에 저장해야 하므로 단순한 융합의 효과가 줄어든다고 지적한다. 뒤에서 다룰 재계산이 이 문제를 겨냥한다.

표준 어텐션은 $\mathbf Q,\mathbf K,\mathbf V\in\mathbb R^{N\times d}$($N$: 시퀀스 길이, $d$: 헤드 차원)로부터 다음을 계산하며, softmax는 행 단위로 적용한다.

$$
\mathbf S=\mathbf Q\mathbf K^\top\in\mathbb R^{N\times N},\qquad \mathbf P=\mathrm{softmax}(\mathbf S)\in\mathbb R^{N\times N},\qquad \mathbf O=\mathbf P\mathbf V\in\mathbb R^{N\times d}
$$

논문의 Algorithm 0은 이 계산을 세 단계로 나눈다. $\mathbf Q,\mathbf K$를 읽어 $\mathbf S$를 HBM에 쓰고, $\mathbf S$를 읽어 $\mathbf P$를 쓰고, $\mathbf P,\mathbf V$를 읽어 $\mathbf O$를 쓴다. 입력과 출력은 모두 $N\times d$이고 $N\times N$ 크기 객체는 $\mathbf S$와 $\mathbf P$뿐이다. 두 행렬은 각각 HBM에 한 번 쓰이고 한 번 읽힌다. 따라서 메모리는 $O(N^2)$이 되고, 뒤의 정리 2가 말하는 표준 어텐션의 HBM 접근 $\Theta(Nd+N^2)$ 중 $N^2$ 항은 이 왕복에서 나온다. GPT-2처럼 $N=1024$, $d=64$이면 $N\gg d$여서 이 항이 지배한다. $\mathbf S$에 적용하는 마스킹과 $\mathbf P$에 적용하는 dropout도 같은 $N\times N$ 행렬을 다시 읽고 쓰는 원소별 연산이라 문제를 키운다. 그래서 Megatron-LM의 마스킹·softmax 융합처럼 여러 원소별 연산을 묶으려는 시도가 많았다.

이 절에 쓰인 원리는 [메모리 계층과 지역성](/posts/cs-memory-hierarchy/)에서 다룬다.

## 최댓값과 지수합 두 통계로 softmax를 블록 단위로 합치기

$\mathbf P$를 HBM에 쓰지 않으려면 한 행 전체를 보지 않고도 softmax를 계산할 수 있어야 한다. softmax의 분모는 $\mathbf K$의 모든 열에 걸친 합이다. 그래서 열 방향으로 블록을 나누면 블록들이 분모를 통해 서로 묶인다. 논문은 수치 안정성을 위해 최댓값을 뺀 softmax를 $x\in\mathbb R^B$에 대해 다음처럼 정의한다.

$$
m(x):=\max_i x_i,\quad f(x):=\begin{bmatrix}e^{x_1-m(x)} & \cdots & e^{x_B-m(x)}\end{bmatrix},\quad \ell(x):=\sum_i f(x)_i,\quad \mathrm{softmax}(x):=\frac{f(x)}{\ell(x)}
$$

$m(x)$를 빼면 분자와 분모에 같은 $e^{-m(x)}$가 곱해지므로 softmax 값은 그대로다. 대신 지수값의 최댓값이 $e^0=1$로 묶인다. 두 벡터 $x^{(1)},x^{(2)}\in\mathbb R^B$를 이은 $x=[x^{(1)}\ x^{(2)}]\in\mathbb R^{2B}$에 대해 논문은 다음 분해를 쓴다.

$$
m(x)=\max\big(m(x^{(1)}),\,m(x^{(2)})\big),\qquad f(x)=\begin{bmatrix}e^{m(x^{(1)})-m(x)}f(x^{(1)}) & e^{m(x^{(2)})-m(x)}f(x^{(2)})\end{bmatrix}
$$

$$
\ell(x)=e^{m(x^{(1)})-m(x)}\,\ell(x^{(1)})+e^{m(x^{(2)})-m(x)}\,\ell(x^{(2)}),\qquad \mathrm{softmax}(x)=\frac{f(x)}{\ell(x)}
$$

정의를 그대로 풀어쓰면 첫 블록의 성분 $i$에 대해 $e^{x_i-m(x)}=e^{m(x^{(1)})-m(x)}\cdot e^{x_i-m(x^{(1)})}$이다. 블록마다 자기 최댓값을 기준점으로 계산해 둔 지수값과 합은, 전체 최댓값이 정해진 뒤 보정 계수 $e^{m(x^{(k)})-m(x)}$ 하나만 곱하면 공통 기준점으로 옮겨진다. $m(x)\ge m(x^{(k)})$이므로 이 계수는 1 이하이고, 보정 과정에서 오버플로가 생기지 않는다. 보정 계수 없이 블록별 합을 그대로 더하면 서로 다른 기준점으로 계산한 값이 섞여 분모가 틀어진다. 결국 블록 사이에 넘겨야 하는 상태는 행마다 스칼라 두 개 $(m,\ell)$이다.

논문은 이런 집계 방식을 대수적 집계(algebraic aggregation)라 부른다. 스케일링으로 큰 softmax를 분해하는 기법에 대해서는 Reformer(Kitaev et al.), softmax 정규화 상수를 온라인으로 계산하는 Milakov & Gimelshein의 연구, $O(n^2)$ 메모리 없이 셀프 어텐션을 계산하는 Rabe & Staats의 연구를 인용한다. 논문 스스로도 타일링과 재계산을 잘 확립된(well-established) 기법으로 소개한다.

이 절에 쓰인 식의 유도는 [소프트맥스와 온도, 교차 엔트로피의 기울기](/posts/math-softmax-temperature/)에서 다룬다.

## K·V 블록을 바깥 루프에 둔 Algorithm 1과 출력 재스케일

Algorithm 1은 앞의 분해를 $\mathbf K$의 열 블록 단위로 반복 적용한다. 기호는 다음과 같다.

| 기호 | 의미 |
|---|---|
| $M$ | 온칩 SRAM 크기 |
| $B_c=\lceil M/(4d)\rceil$ | $\mathbf K,\mathbf V$ 블록의 행 수 |
| $B_r=\min(\lceil M/(4d)\rceil,\,d)$ | $\mathbf Q,\mathbf O$ 블록의 행 수 |
| $T_c=\lceil N/B_c\rceil$, $T_r=\lceil N/B_r\rceil$ | $\mathbf K,\mathbf V$ 블록 수와 $\mathbf Q,\mathbf O$ 블록 수 |
| $m,\ell\in\mathbb R^N$ | 행별 누적 최댓값과 누적 지수합. HBM에 두고 블록 단위로 $m_i,\ell_i\in\mathbb R^{B_r}$로 나눈다 |

HBM에서 $\mathbf O=0$, $\ell=0$, $m=-\infty$로 초기화한다. 바깥 루프는 $j=1,\dots,T_c$를 돌며 $\mathbf K_j,\mathbf V_j$($B_c\times d$)를 SRAM에 올린다. 안쪽 루프는 $i=1,\dots,T_r$을 돌며 $\mathbf Q_i,\mathbf O_i,\ell_i,m_i$를 SRAM에 올리고 온칩에서 다음을 계산한다.

$$
\mathbf S_{ij}=\mathbf Q_i\mathbf K_j^\top\in\mathbb R^{B_r\times B_c}
$$

$$
\tilde m_{ij}=\mathrm{rowmax}(\mathbf S_{ij})\in\mathbb R^{B_r},\qquad \tilde{\mathbf P}_{ij}=\exp(\mathbf S_{ij}-\tilde m_{ij})\in\mathbb R^{B_r\times B_c},\qquad \tilde\ell_{ij}=\mathrm{rowsum}(\tilde{\mathbf P}_{ij})\in\mathbb R^{B_r}
$$

$$
m_i^{\mathrm{new}}=\max(m_i,\tilde m_{ij}),\qquad \ell_i^{\mathrm{new}}=e^{m_i-m_i^{\mathrm{new}}}\ell_i+e^{\tilde m_{ij}-m_i^{\mathrm{new}}}\tilde\ell_{ij}
$$

$$
\mathbf O_i\leftarrow\mathrm{diag}(\ell_i^{\mathrm{new}})^{-1}\Big(\mathrm{diag}(\ell_i)\,e^{m_i-m_i^{\mathrm{new}}}\mathbf O_i+e^{\tilde m_{ij}-m_i^{\mathrm{new}}}\tilde{\mathbf P}_{ij}\mathbf V_j\Big)
$$

이어서 $\mathbf O_i$와 $\ell_i\leftarrow\ell_i^{\mathrm{new}}$, $m_i\leftarrow m_i^{\mathrm{new}}$를 HBM에 쓴다. $m_i$와 $\tilde m_{ij}$는 길이 $B_r$인 벡터다. 따라서 $e^{m_i-m_i^{\mathrm{new}}}$ 같은 지수 벡터는 $B_r\times d$ 행렬의 각 행에 곱하는 스케일이고, $\exp(\mathbf S_{ij}-\tilde m_{ij})$도 행마다 그 행의 최댓값을 뺀다.

출력 갱신식(line 12)이 왜 이런 모양인지는 다음 불변식으로 확인할 수 있다. Algorithm 1의 정의를 반복 횟수에 대해 귀납적으로 풀어쓰면, $j$번째 바깥 반복이 끝난 뒤 $i$번째 블록의 행들은 다음을 만족한다.

$$
m_i=\mathrm{rowmax}\big[\mathbf S_{i1}\ \cdots\ \mathbf S_{ij}\big],\qquad \ell_i=\sum_{j'\le j}\mathrm{rowsum}\big(\exp(\mathbf S_{ij'}-m_i)\big),\qquad \mathbf O_i=\mathrm{diag}(\ell_i)^{-1}\sum_{j'\le j}\exp(\mathbf S_{ij'}-m_i)\,\mathbf V_{j'}
$$

갱신식의 $\mathrm{diag}(\ell_i)\mathbf O_i$는 이전 기준점 $m_i$로 계산한 정규화 전 누적합을 되살린다. 여기에 $e^{m_i-m_i^{\mathrm{new}}}$를 곱하면 기준점이 $m_i^{\mathrm{new}}$로 옮겨진다. 새 블록의 $\tilde{\mathbf P}_{ij}\mathbf V_j$는 $\tilde m_{ij}$ 기준이므로 $e^{\tilde m_{ij}-m_i^{\mathrm{new}}}$를 곱해 같은 기준에 맞춘다. 두 항의 합은 $\sum_{j'\le j}\exp(\mathbf S_{ij'}-m_i^{\mathrm{new}})\mathbf V_{j'}$이고, $\ell_i^{\mathrm{new}}$가 같은 기준의 분모이므로 나누면 불변식이 다음 반복에서도 유지된다. 첫 반복에서는 $m_i=-\infty$이므로 $e^{m_i-m_i^{\mathrm{new}}}=0$이 되어 이전 항이 사라지고, 빈 합에서 시작하는 것과 같다. $j=T_c$가 되면 $\mathbf O_i$는 $\mathbf Q_i$의 행들에 대한 $\mathrm{softmax}(\mathbf Q_i\mathbf K^\top)\mathbf V$가 된다. 앞 절의 두 블록 분해를 $T_c$개 블록에 차례로 적용한 결과다.

논문의 정리 1은 Algorithm 1이 $\mathbf O=\mathrm{softmax}(\mathbf Q\mathbf K^\top)\mathbf V$를 $O(N^2d)$ FLOP으로 반환하고, 입력·출력 외에 $O(N)$의 추가 메모리만 쓴다고 말한다(증명은 부록 C). 추가 메모리는 길이 $N$인 $\ell$과 $m$에 해당한다. FLOP은 블록 쌍마다 $B_rB_cd$ 규모의 행렬곱이 두 번 일어나고 블록 쌍이 $T_rT_c\approx N^2/(B_rB_c)$개라는 점과 맞는다.

블록 크기는 SRAM 크기 $M$에서 정해진다. $B_c=\lceil M/(4d)\rceil$이므로 $\mathbf K_j$ 한 블록의 원소 수 $B_cd$는 약 $M/4$이다. $B_r$는 $d$ 이하로 묶이므로 온칩 중간값 $\mathbf S_{ij}$($B_r\times B_c$)의 원소 수도 $dB_c$, 곧 $\mathbf K_j$ 한 블록 규모를 넘지 않는다. 상수 4와 $d$ 상한의 근거는 3.1절에 설명되어 있지 않으므로, 이 해석은 식의 크기 관계에서 읽은 것이다.

루프 순서는 HBM 접근량을 정한다. $\mathbf K_j,\mathbf V_j$는 전체를 통틀어 한 번씩만 읽힌다. 반면 안쪽 루프는 매번 $\mathbf Q_i,\mathbf O_i,\ell_i,m_i$를 HBM에서 읽고 $\mathbf O_i,\ell_i,m_i$를 다시 쓴다. 그래서 바깥 반복 하나마다 $\mathbf Q$와 $\mathbf O$ 전체가 HBM을 한 번씩 오가고, 바깥 반복 수 $T_c$가 곧 이 왕복 횟수가 된다.

![FlashAttention의 메모리 계층, 타일링 루프 구조, GPT-2 어텐션 실행 시간 비교](/assets/img/posts/flashattention-fast-and-memory-efficient-exact-a/figure1.png){: w="800" }
_그림 1. 논문 Figure 1. 왼쪽은 SRAM(19TB/s, 20MB)·HBM(1.5TB/s, 40GB)·CPU DRAM의 계층이다. 가운데는 바깥 루프가 K·V 블록을 돌고 안쪽 루프가 Q 블록을 돌며, 점선 상자의 $N\times N$ 행렬을 HBM에 만들지 않는 구조다. 오른쪽은 GPT-2에서 PyTorch 어텐션과 비교한 실행 시간으로, 논문은 어텐션 계산이 7.6배 빨라졌다고 보고한다._

타일링 덕분에 저자들은 행렬곱, softmax, 선택적 마스킹과 dropout, 행렬곱을 하나의 CUDA 커널에 융합해 입력과 출력을 HBM에서 반복해 읽고 쓰는 일을 피했다. CUDA로 구현한 목적은 메모리 접근을 세밀하게 제어하는 것이며, 논문은 PyTorch·TensorFlow 같은 파이썬 딥러닝 인터페이스가 이런 제어를 허용하지 않는다고 지적한다. 구현은 NVIDIA Apex의 FMHA 코드를 출발점으로 삼았다. 아래는 Algorithm 1의 루프를 그대로 옮긴 정확성 확인용 참조 구현이다. HBM과 SRAM의 구분이 없으므로 속도 이득은 재현하지 않는다.

```python
import numpy as np

def flash_attention_forward(Q, K, V, B_r, B_c):
    """Algorithm 1의 순전파를 블록 루프 그대로 옮긴 참조 구현."""
    N, d = Q.shape                                  # Q, K, V: (N, d)
    O = np.zeros((N, d))
    ell = np.zeros(N)                               # 행별 누적 지수합
    m = np.full(N, -np.inf)                         # 행별 누적 최댓값
    for c in range(0, N, B_c):                      # 바깥 루프: K_j, V_j
        Kj, Vj = K[c:c + B_c], V[c:c + B_c]         # (B_c, d), 마지막 블록은 더 작을 수 있음
        for r in range(0, N, B_r):                  # 안쪽 루프: Q_i, O_i, ell_i, m_i
            rows = slice(r, r + B_r)
            Qi, Oi, ell_i, m_i = Q[rows], O[rows], ell[rows], m[rows]
            Sij = Qi @ Kj.T                         # (B_r, B_c)
            m_t = Sij.max(axis=1)                   # (B_r,)
            P_t = np.exp(Sij - m_t[:, None])        # (B_r, B_c)
            ell_t = P_t.sum(axis=1)                 # (B_r,)
            m_new = np.maximum(m_i, m_t)
            a = np.exp(m_i - m_new)                 # 이전 누적값의 기준점 보정
            b = np.exp(m_t - m_new)                 # 새 블록의 기준점 보정
            ell_new = a * ell_i + b * ell_t
            O[rows] = ((ell_i * a)[:, None] * Oi
                       + b[:, None] * (P_t @ Vj)) / ell_new[:, None]
            ell[rows], m[rows] = ell_new, m_new
    return O
```

정리 1에 따라 결과는 $\mathrm{softmax}(\mathbf Q\mathbf K^\top)\mathbf V$를 직접 계산한 값과 부동소수 오차 범위에서 일치해야 한다. 식에서 바로 나오는 주의점은 세 가지다.

- $T_r,T_c$가 올림이므로 $N$이 블록 크기의 배수가 아니면 마지막 블록의 행 수가 작아진다. 위 코드는 슬라이싱으로 이 경우를 처리한다.
- 가린 위치를 3.3절처럼 $-\infty$로 채우는 방식을 다른 마스크에도 쓴다고 하자. key-padding 마스크처럼 한 블록의 열이 통째로 가려지면 그 블록의 행은 전부 $-\infty$가 되고, $\tilde m_{ij}=-\infty$이므로 $\exp(\mathbf S_{ij}-\tilde m_{ij})$가 $-\infty-(-\infty)$가 되어 정의되지 않는다. 블록 희소 버전은 0인 블록을 건너뛰므로 블록 형태 마스크만 쓸 때는 이 경우가 생기지 않는다. 마스킹과 dropout 처리는 논문 부록 B에 있다.
- 바깥 반복마다 $\mathbf O_i$를 정규화된 상태로 HBM에 쓴다. 따라서 다음 반복에서 $\mathrm{diag}(\ell_i)$를 곱해 정규화를 되돌리는 단계를 빠뜨리면 이전 블록들의 기여가 잘못 줄어든다.

## 역전파에서 S·P 대신 출력과 정규화 통계만 남기는 재계산

표준 구현은 $\mathbf Q,\mathbf K,\mathbf V$에 대한 기울기를 구하려고 $\mathbf S,\mathbf P\in\mathbb R^{N\times N}$을 HBM에 남겨 둔다. FlashAttention은 순전파 출력 $\mathbf O$와 softmax 정규화 통계 $(m,\ell)$만 저장하고, 역전파에서 $\mathbf Q,\mathbf K,\mathbf V$ 블록을 SRAM에 올려 $\mathbf S,\mathbf P$를 다시 계산한다. 앞 절의 불변식대로라면 순전파가 끝난 시점의 $m_i$는 행 전체의 최댓값이고 $\ell_i$는 그 기준점에서의 전체 지수합이다. 그래서 역전파에서는 $\mathbf P$의 어느 $(i,j)$ 블록이든 $\mathrm{diag}(\ell_i)^{-1}\exp(\mathbf S_{ij}-m_i)$로 바로 복원할 수 있고, 정규화 상수를 구하려고 행 전체를 다시 훑을 필요가 없다. 논문은 이 방식을 선택적 그래디언트 체크포인팅(selective gradient checkpointing)의 한 형태로 본다.

체크포인팅으로 최대 메모리를 줄이자는 제안은 Rabe & Staats의 연구에도 있었다. 다만 논문은 자신들이 아는 구현은 모두 메모리를 줄이는 대가로 속도를 내줬다고 설명한다. FlashAttention은 재계산으로 FLOP이 늘어도 HBM 접근이 줄어 역전파가 오히려 빨라진다는 점에서 다르다. 역전파의 HBM 접근은 표준 구현이 $\Theta(Nd+N^2)$, FlashAttention이 $\Theta(N^2d^2M^{-1})$이며, 역전파 알고리즘과 증명은 부록 B에 있다.

논문 Figure 2 왼쪽의 표는 이 교환을 수치로 보여준다. 조건은 A100, 시퀀스 길이 1024, 헤드 차원 64, 헤드 16개, 배치 64, key-padding 마스크 적용, dropout 없음이고 순전파와 역전파를 합쳐 측정했다.

| 항목 | 표준 어텐션 | FlashAttention |
|---|---|---|
| GFLOPs | 66.6 | 75.2 |
| HBM R/W (GB) | 35.3 | 4.4 |
| Runtime (ms) | 35.1 | 11.7 |

FLOP은 늘었고, 논문은 이 증가를 역전파 재계산 때문이라고 설명한다. 반면 HBM 읽기·쓰기는 35.3GB에서 4.4GB로 약 8분의 1이 됐고, 실행 시간은 35.1ms에서 11.7ms로 3배 빨라졌다. 저자들은 이 결과를 HBM 접근이 어텐션 실행 시간의 주요 결정 요인이라는 근거로 쓴다.

이 절에 쓰인 원리는 [자동미분과 활성값 체크포인팅](/posts/cs-autodiff/)에서 다룬다.

## HBM 접근 N²d²/M과 SRAM 크기 전 범위에 대한 하한

정리 2는 $d\le M\le Nd$일 때 표준 어텐션(Algorithm 0)의 HBM 접근이 $\Theta(Nd+N^2)$, FlashAttention(Algorithm 1)이 $\Theta(N^2d^2M^{-1})$이라고 말한다.

FlashAttention 쪽 식은 Algorithm 1의 루프를 그대로 세면 나온다. $\mathbf K,\mathbf V$는 전체에서 한 번씩 읽혀 $\Theta(Nd)$이다. 바깥 반복 하나는 $\mathbf Q,\mathbf O$ 전체와 $\ell,m$을 읽고 쓰므로 $\Theta(Nd)$이고, 바깥 반복 수는 $T_c\approx N/B_c\approx 4Nd/M$, 곧 $\Theta(NdM^{-1})$이다. 둘을 곱하면 $\Theta(N^2d^2M^{-1})$이 된다. $M\le Nd$이면 이 값이 $Nd$ 이상이므로 $\mathbf K,\mathbf V$를 읽는 항은 여기에 흡수된다. 논문의 증명 개요도 같은 논리다. SRAM에 $\Theta(M)$ 크기의 $\mathbf K,\mathbf V$ 블록을 올리고, 블록마다 $\mathbf Q$ 전체를 훑어 $\Theta(NdM^{-1})$번의 패스가 생기며, 패스마다 $\Theta(Nd)$개 원소를 읽는다. 안쪽 블록 크기 $B_r$는 이 곱에 들어가지 않는다. 바깥 반복 하나에서 읽는 $\mathbf Q_i$들의 합은 $B_r$와 무관하게 $Nd$이기 때문이다. HBM 접근량을 조절하는 변수는 $B_c$이고, 그 상한을 정하는 것은 $M$이다.

표준 어텐션의 $N^2$ 항과 비교하면 FlashAttention의 접근량은 $N^2$ 앞에 $d^2/M$이 곱해진 꼴이다. 논문은 $d$가 64~128, $M$이 100KB 안팎인 전형적인 값에서 $d^2$이 $M$보다 여러 배 작으므로 HBM 접근도 여러 배 줄어든다고 설명한다. 같은 식에서 $d$와 $M$을 고정하면 FlashAttention의 HBM 접근도 여전히 $N^2$에 비례한다. 줄어드는 것은 계수다. 이는 추가 메모리가 $N$에 선형이라는 정리 1과는 별개의 성질이고, 4.3절도 실행 시간이 시퀀스 길이에 대해 이차로 늘어난다고 보고한다.

명제 3은 하한이다. $d\le M\le Nd$에서 모든 $M\in[d,Nd]$에 대해 $o(N^2d^2M^{-1})$번의 HBM 접근으로 정확한 어텐션을 계산하는 알고리즘은 존재하지 않는다. 증명은 $M=\Theta(Nd)$인 끝점을 쓴다. 이때 $\Omega(N^2d^2M^{-1})=\Omega(Nd)$로 입력 크기와 같은 차수가 되고, 어떤 알고리즘이든 이만큼은 HBM에 접근해야 한다는 사실을 이용한다. 이 명제가 배제하는 것은 모든 SRAM 크기에서 동시에 FlashAttention보다 점근적으로 나은 알고리즘이다. 100KB 안팎처럼 특정한 $M$에서 FlashAttention이 최적이라는 뜻은 아니다. 저자들도 이런 부분 범위 하한이 스트리밍 알고리즘 문헌에서 흔한 형태라고 설명하며, $M$에 대한 매개변수화 복잡도(parameterized complexity) 하한은 향후 과제로 남긴다.

블록 크기 $B_c$를 바꾼 순전파 측정(Figure 2 가운데, A100, 시퀀스 길이 1024, 헤드 차원 64, 헤드 16개, 배치 64)은 이 유도의 $T_c$ 관계와 맞는다. 블록이 커질수록 입력을 훑는 패스가 줄어 HBM 접근이 줄고 실행 시간도 줄었다. 블록 크기가 256을 넘어서면 산술 연산 같은 다른 요인이 병목이 되고, 더 큰 블록은 작은 SRAM에 들어가지 않는다.

![블록 크기에 따른 HBM 접근량·순전파 시간과, 0이 아닌 블록 비율에 따른 블록 희소 FlashAttention 실행 시간](/assets/img/posts/flashattention-fast-and-memory-efficient-exact-a/figure2.png){: w="700" }
_그림 2. 논문 Figure 2의 가운데·오른쪽 패널. 가운데는 블록 크기(가로축 64~512)에 따른 HBM 접근량(초록, GB)과 순전파 실행 시간(파랑, ms)이다. 오른쪽은 시퀀스 길이 4K에서 0이 아닌 블록의 비율(가로축, %)에 따른 블록 희소 FlashAttention의 순전파+역전파 시간이며, 빨간 점선은 dense FlashAttention이다._

## 블록 단위 0/1 마스크로 IO를 희소도만큼 줄인 block-sparse FlashAttention

저자들은 FlashAttention을 근사 어텐션의 기반 연산으로 쓰는 예로 블록 희소(block-sparse) 버전을 제안한다. 마스크 $\tilde{\mathbf M}\in\{0,1\}^{N\times N}$이 주어지면 다음을 계산한다.

$$
\mathbf S=\mathbf Q\mathbf K^\top\in\mathbb R^{N\times N},\qquad \mathbf P=\mathrm{softmax}(\mathbf S\odot\mathbb 1_{\tilde{\mathbf M}})\in\mathbb R^{N\times N},\qquad \mathbf O=\mathbf P\mathbf V\in\mathbb R^{N\times d}
$$

$(\mathbf S\odot\mathbb 1_{\tilde{\mathbf M}})_{kl}$은 $\tilde{\mathbf M}_{kl}=1$인 위치에서 $\mathbf S_{kl}$이고, 나머지 위치에서 $-\infty$다. $-\infty$가 된 위치는 softmax에서 확률이 0이 된다. 마스크는 블록 형태여야 한다. 어떤 블록 마스크 $\mathbf M\in\{0,1\}^{N/B_r\times N/B_c}$가 있어서, 모든 $k,l$에 대해 $\tilde{\mathbf M}_{kl}=\mathbf M_{ij}$이고 $i=\lfloor k/B_r\rfloor$, $j=\lfloor l/B_c\rfloor$이다. 이 조건이 있으면 알고리즘은 Algorithm 1에서 $\mathbf M_{ij}=0$인 블록 쌍을 건너뛰기만 하면 된다(부록 B의 Algorithm 5).

명제 4에 따르면 블록 희소 FlashAttention의 HBM 접근은 $\Theta(Nd+N^2d^2M^{-1}s)$이다. 여기서 $s$는 블록 마스크에서 0이 아닌 블록의 비율이다. 희소도는 큰 항에만 곱해진다. 논문은 $N$이 클 때 $s$를 Sparse Transformer처럼 $N^{-1/2}$로, 또는 Longformer·BigBird 등처럼 $N^{-1}\log N$으로 두는 선행 설정을 예로 들어, 각각 $\Theta(N\sqrt N)$과 $\Theta(N\log N)$의 IO 복잡도가 된다고 정리한다. 식의 형태상 $s$를 아무리 줄여도 $\Theta(Nd)$ 항은 남는다. 실험에는 Pixelated Butterfly(Dao et al.)에서 쓴 고정 버터플라이(butterfly) 희소 패턴을 썼다. 이 패턴이 임의의 희소 패턴을 근사할 수 있다는 근거로 논문은 Kaleidoscope(Dao et al.)를 든다.

그림 2 오른쪽(시퀀스 길이 4K)에서는 0이 아닌 블록 비율이 줄수록 실행 시간이 비례해서 줄었다. 논문은 블록 희소 버전이 FlashAttention보다 2~4배 빠르고 시퀀스 길이 64K까지 확장된다고 보고한다. 이 버전은 정확한 어텐션이 아니라 근사이므로 품질은 마스크가 어떤 위치를 버리는지에 따라 달라진다. 논문이 품질 근거로 제시하는 것은 아래 LRA 결과(표준 어텐션과 비슷한 정확도로 2.8배)와 Path-256 결과다.

## 모델 정의를 바꾸지 않고 줄인 학습 시간: BERT-large, GPT-2, LRA

BERT-large(시퀀스 길이 512)를 Wikipedia로 학습해 masked language modeling 정확도 72.0%에 도달하는 시간을 쟀다. 비교 대상은 MLPerf 1.1에서 학습 속도 기록을 세운 NVIDIA 구현이다. 두 구현은 MLPerf 벤치마크가 제공하는 같은 초기화에서 시작했고, 수치는 8×A100에서 10회 실행한 평균이다.

| BERT 구현 | 학습 시간 (분) |
|---|---|
| Nvidia MLPerf 1.1 | 20.0 ± 1.5 |
| FlashAttention | 17.4 ± 1.4 |

논문은 이를 15% 빠른 결과로 보고하고, 자신들이 아는 단일 노드 BERT 학습 중 가장 빠르다고 설명한다.

GPT-2(시퀀스 길이 1K)는 OpenWebText로 8×A100에서 학습했다.

| 구현 | OpenWebText (ppl) | 학습 시간 (speedup) |
|---|---|---|
| GPT-2 small - HuggingFace | 18.2 | 9.5 days (1.0×) |
| GPT-2 small - Megatron-LM | 18.2 | 4.7 days (2.0×) |
| GPT-2 small - FlashAttention | 18.2 | 2.7 days (3.5×) |
| GPT-2 medium - HuggingFace | 14.2 | 21.0 days (1.0×) |
| GPT-2 medium - Megatron-LM | 14.2 | 11.5 days (1.8×) |
| GPT-2 medium - FlashAttention | 14.2 | 6.9 days (3.0×) |

괄호 안의 배율은 HuggingFace 구현 대비다. Megatron-LM과 비교하면 small은 4.7일에서 2.7일로 약 1.7배, medium은 11.5일에서 6.9일로 약 1.7배 빨랐다. 논문은 모델 정의를 바꾸지 않았기 때문에 세 구현의 perplexity가 같다고 설명한다. 또 부록 E의 검증 perplexity 곡선을 근거로, FlashAttention이 기준 구현만큼 수치적으로 안정적이고 같은 학습·검증 곡선을 낸다고 밝힌다.

LRA에서는 과제별 시퀀스 길이가 1024~4096이고, Tay et al.과 Xiong et al.의 구현과 실험 설정을 따랐다.

| Models | ListOps | Text | Retrieval | Image | Pathfinder | Avg | Speedup |
|---|---|---|---|---|---|---|---|
| Transformer | 36.0 | 63.6 | 81.6 | 42.3 | 72.7 | 59.3 | - |
| FlashAttention | 37.6 | 63.9 | 81.4 | 43.5 | 72.7 | 59.8 | 2.4× |
| Block-sparse FlashAttention | 37.0 | 63.0 | 81.3 | 43.6 | 73.3 | 59.6 | 2.8× |
| Linformer | 35.6 | 55.9 | 77.7 | 37.8 | 67.6 | 54.9 | 2.5× |
| Linear Attention | 38.8 | 63.2 | 80.7 | 42.6 | 72.5 | 59.6 | 2.3× |
| Performer | 36.8 | 63.6 | 82.2 | 42.1 | 69.9 | 58.9 | 1.8× |
| Local Attention | 36.1 | 60.2 | 76.7 | 40.6 | 66.6 | 56.0 | 1.7× |
| Reformer | 36.5 | 63.8 | 78.5 | 39.6 | 69.4 | 57.6 | 1.3× |
| Smyrf | 36.1 | 64.1 | 79.0 | 39.6 | 70.5 | 57.9 | 1.7× |

FlashAttention은 표준 Transformer와 같은 어텐션을 계산하면서 2.4배 빨랐다. 근사 방법 중 Linformer는 2.5배로 FlashAttention보다 약간 빠르지만 평균 정확도는 54.9로 표에서 가장 낮다. 블록 희소 FlashAttention과 평균 59.6이 같은 Linear Attention은 2.3배다. 블록 희소 FlashAttention은 시험한 근사 방법 전부보다 빠른 2.8배를 기록했다. 같은 어텐션을 계산하는 Transformer와 FlashAttention의 평균도 59.3과 59.8로 다르다. 논문 각주에 따르면 LRA 정확도는 튜닝 절차에 크게 좌우되고, 저자들이 재현한 기준선은 원래 비교 논문의 보고값보다 높게 나왔다. 정확도 열의 작은 차이는 이 점을 감안해 읽어야 한다.

## 문맥 길이를 늘려 얻은 지표: GPT-2 4K, MIMIC-III·ECtHR, Path-X·Path-256

이 실험들은 FlashAttention으로 확보한 속도와 메모리 여유를 문맥 길이에 썼을 때 품질이 어떻게 달라지는지 본다. GPT-2 small은 8×A100에서 FlashAttention으로 문맥 길이를 4K까지 늘려 Megatron-LM 1K와 비교했다.

| 구현 | 문맥 길이 | OpenWebText (ppl) | 학습 시간 (speedup) |
|---|---|---|---|
| GPT-2 small - Megatron-LM | 1k | 18.2 | 4.7 days (1.0×) |
| GPT-2 small - FlashAttention | 1k | 18.2 | 2.7 days (1.7×) |
| GPT-2 small - FlashAttention | 2k | 17.7 | 3.0 days (1.6×) |
| GPT-2 small - FlashAttention | 4k | 17.2 | 3.6 days (1.3×) |

괄호 안의 배율은 Megatron-LM 1K 대비다. 저자들은 4K 결과를 Megatron-LM 1K보다 30% 빠르면서 perplexity가 0.7 낮다고 요약한다. 표에 인쇄된 값으로는 perplexity가 18.2에서 17.2로 1.0 낮아 본문·캡션의 0.7과 일치하지 않는다. 어느 값을 따르든 문맥을 4배로 늘린 모델이 더 짧은 학습 시간에 더 낮은 perplexity를 냈다는 방향은 같다.

장문 분류에서는 사전학습된 RoBERTa의 시퀀스 길이를 늘려 micro $F_1$을 쟀다. 위치 임베딩은 Longformer(Beltagy et al.)처럼 반복해서 확장했다. MIMIC-III는 중환자실 퇴원 요약에 여러 레이블이 붙은 데이터로 평균 2,395토큰, 최장 14,562토큰이다. ECtHR는 유럽인권재판소 판례를 위반 의심 협약 조항에 연결한 데이터로 평균 2,197토큰, 최장 49,392토큰이다.

| 데이터셋 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|
| MIMIC-III | 52.8 | 50.7 | 51.7 | 54.6 | 56.4 | 57.1 |
| ECtHR | 72.2 | 74.3 | 77.1 | 78.6 | 80.7 | 79.2 |

MIMIC-III는 길이 512의 52.8에서 16K의 57.1로 4.3포인트, ECtHR는 512의 72.2에서 8K의 80.7로 8.5포인트 올랐다. 논문은 이 결과의 차이가 미묘한 분포 이동 때문일 수 있다고 본다. MIMIC-III는 전문 의학 텍스트라 문서 길이에 따른 분포 이동에 더 민감할 수 있고, ECtHR는 일반 언어라는 것이다. 표를 보면 증가가 단조롭지도 않다. MIMIC-III는 1024와 2048에서 512보다 낮고, ECtHR는 16K에서 8K보다 낮다. 초록은 이 실험을 장문 분류에서 6.4포인트 향상으로 요약한다.

Path-X와 Path-256은 LRA에서 긴 문맥을 시험하는 과제다. 흑백 128×128 이미지(Path-256은 256×256)에서 두 점이 경로로 이어졌는지 분류하며, 이미지를 픽셀 하나씩 넣으므로 시퀀스 길이는 Path-X가 16K, Path-256이 64K다. 논문에 따르면 이전에는 모든 Transformer가 메모리 부족으로 돌지 못하거나 무작위 수준에 머물렀다. 저자들은 Path-64에서 사전학습한 Transformer의 위치 임베딩을 공간적으로 보간해 Path-X로 옮겼고, FlashAttention으로 Path-X 정확도 61.4를 얻었다. 블록 희소 FlashAttention은 Path-X에서 56.0, 64K 길이의 Path-256에서 63.1을 기록했다. 논문의 Table 6에서 Path-256에 수치가 있는 것은 블록 희소 FlashAttention뿐이고, FlashAttention을 포함한 나머지 모델의 Path-256 칸과 비교 모델들의 Path-X 칸은 ✗로 표시되어 있다. 각주에 따르면 Path-256은 시퀀스가 더 길지만 경로가 상대적으로 짧아 높은 정확도를 얻기가 더 쉽다. 따라서 63.1이 61.4보다 높다는 사실을 더 어려운 과제를 더 잘 풀었다는 뜻으로 읽을 수는 없다.

## 시퀀스 길이별 실행 시간·메모리와 근사 어텐션과의 교차점

벤치마크는 40GB HBM을 가진 A100 한 장에서 dropout과 padding 마스크를 켜고 시퀀스 길이를 바꿔 가며 진행했다. 비교 대상은 정확·근사·희소 어텐션의 참조 구현이다. 순전파와 역전파를 합친 실행 시간은 시퀀스 길이에 대해 이차로 늘지만, FlashAttention은 정확 어텐션 기준선보다 빠르고 PyTorch 구현보다 최대 3배 빨랐다. 근사·희소 어텐션은 상당수가 실행 시간이 선형으로 늘어난다. 그래서 짧은 시퀀스에서는 메모리 접근이 적은 FlashAttention이 더 빠르다가, 512와 1024 사이에서 근사 방법들과 교차한다. 논문은 이를 길이 512까지는 FlashAttention이 기존 어떤 어텐션 방법보다 빠르고 메모리도 적게 쓰며, 1K를 넘으면 Linformer 같은 일부 근사 방법이 더 빨라지기 시작한다고 정리한다. 이 벤치마크는 실행 시간과 메모리만 재므로, 교차 구간 너머에서 근사 방법이 얻는 속도가 정확도를 얼마나 희생하는지는 앞의 LRA 표 같은 학습 실험에서 따로 봐야 한다. 블록 희소 FlashAttention은 모든 길이에서 논문이 아는 정확·희소·근사 구현 전부보다 빨랐다.

메모리 사용량은 FlashAttention과 블록 희소 FlashAttention이 같고, 둘 다 시퀀스 길이에 선형으로 는다. FlashAttention은 정확 어텐션 기준선보다 최대 20배 적게 쓰고 근사 기준선보다도 적게 쓴다. Linformer를 제외한 모든 알고리즘은 64K에 이르기 전에 A100에서 메모리가 부족해졌고, FlashAttention은 Linformer보다도 2배 효율적이었다.

## 어텐션 변형마다 CUDA 커널을 새로 짜야 하는 비용과 단일 GPU 범위

저자들이 밝힌 첫 번째 한계는 구현 방식이다. IO 인지 어텐션을 만들려면 어텐션 변형마다 PyTorch보다 훨씬 낮은 수준의 언어로 새 CUDA 커널을 작성해야 하고, 상당한 엔지니어링 노력이 든다. 구현이 GPU 아키텍처 사이에서 그대로 옮겨지지 않을 수도 있다. 저자들은 이미지 처리의 Halide처럼 고수준 언어로 쓴 어텐션을 IO 인지 CUDA 구현으로 컴파일하는 방법이 필요하다고 본다.

두 번째 한계는 분석 범위다. 논문은 자신들의 구현이 단일 GPU에서 상수배 이내로 최적이라고 주장한다. 그러나 어텐션을 여러 GPU로 병렬화하면 GPU 간 데이터 전송이라는 계층이 IO 분석에 하나 더 생기고, 이 분석은 향후 과제로 남겨 두었다. 향후 방향으로는 Transformer의 모든 층이 HBM을 거친다는 점을 들어 IO 인지 설계를 어텐션 밖의 모듈로 넓힐 수 있다고 보고, 그 가능성을 부록 D에서 다룬다.

측정의 하드웨어 범위도 실험마다 다르다. 그림 2의 측정은 A100에서, 4.3절 벤치마크는 40GB HBM을 가진 A100 한 장에서, BERT·GPT-2 학습(표 1·2·4)은 8×A100에서 이뤄졌다. LRA, 장문 분류, Path-X·Path-256 실험의 GPU 구성은 본문에 적혀 있지 않고, 논문은 실험 세부를 부록 E로 넘긴다. 2.1절은 다른 가속기의 성능 특성도 비슷하다고 적지만, 본문(1~5장)에서 하드웨어가 명시된 측정은 모두 A100이고 다른 GPU나 가속기의 결과는 본문에 없다. 저자들이 한계로 꼽은 항목은 아니지만, 다른 하드웨어에서의 이득은 본문 수치만으로 판단할 수 없다.

이 절에 쓰인 원리는 [GPU 실행 모델과 메모리 대역폭](/posts/cs-gpu-execution/)에서 다룬다.
