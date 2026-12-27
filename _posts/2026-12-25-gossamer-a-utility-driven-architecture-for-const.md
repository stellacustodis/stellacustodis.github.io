---
title: "Gossamer: A Utility-Driven Architecture for Constant-Budget KV Cache Compression in Reasoning LLMs"
seo_title: "Gossamer 논문 리뷰: 고정 예산 KV 캐시 압축 가속기"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/gossamer-a-utility-driven-architecture-for-const/
categories:
  - AI
  - Paper Review
tags: [paper-review, kv-cache, vector-quantization, hardware-accelerator, llm-inference]
description: "추론 LLM의 KV 캐시를 고정 예산 안에서 축출·병합·벡터 양자화 중 효용이 가장 큰 행동으로 관리하고, 그 판단에 필요한 cosine 유사도를 디코드 attention 행렬곱에 보조 행 두 개를 붙여 얻는 가속기 설계 Gossamer를 정리한다."
related: [attention-is-all-you-need, flashattention-fast-and-memory-efficient-exact-a]
paper:
  authors: "Feng Cheng, Cong Guo, Junyao Zhang, Haoxuan Shan, Chiyue Wei, Hong Wang, Hai Li, Yiran Chen"
  venue: "MICRO 2026"
  institutions: ["Duke University", "Intel"]
  arxiv: "https://arxiv.org/abs/2611.29497"
---

추론(reasoning) LLM은 생성 길이가 길다. 그래서 KV 캐시(key-value cache)가 디코드 단계의 메모리 용량과 대역폭을 함께 차지한다. Gossamer는 KV 캐시 항목 수를 고정 예산 안에 묶는다. 이를 위해 두 가지를 함께 제안한다. 하나는 예산을 넘는 토큰마다 축출(eviction)·병합(merging)·벡터 양자화(vector quantization) 중 효용(utility)이 가장 큰 행동을 고르는 압축 프레임워크이고, 다른 하나는 이를 실행하는 가속기 구조다. 행동 선택에 필요한 cosine 유사도는 디코드 attention 행렬곱에 두 행을 덧붙여 얻는다. 저자들은 attention이 메모리 대역폭에 묶여 있어 남는 연산 자원을 쓰므로 추가 지연이 거의 없다고 보고, 이 결합을 Free-Lunch Utilization이라 부른다. 평가에서는 비압축 추론에 가까운 정확도를 유지하면서, 시뮬레이션한 종단 간 처리량이 FullKV 대비 최대 16.7배였다고 보고한다. 정확도 비교와 처리량 비교에 쓴 기준선은 서로 다르며, 이 차이는 마지막 절에서 정리한다.

## 128토큰마다 몰아서 압축할 때 생기는 문맥 손실과 빈 예산

디코드 스텝 $T$에서 새 토큰의 query는 한 행 $Q_T\in\mathbb{R}^{1\times d_k}$다. 한 헤드의 캐시는 $K_T, V_T\in\mathbb{R}^{T\times d_k}$다. 따라서 attention은 행렬-벡터 곱 두 번으로 줄어든다. GEMM으로 보면 왼쪽 피연산자의 행 수가 $M=1$이어서 산술 강도(arithmetic intensity)가 낮고, 연산보다 메모리 대역폭에 묶인다.

추론 모델은 생성 길이 $T$가 길어서 이 구조가 두 가지 비용으로 이어진다.

- **배치 크기**: 목표 생성 길이만큼 HBM에 캐시 공간을 미리 잡아야 하므로 동시에 돌릴 수 있는 배치가 줄어든다.
- **attention 비용**: 스텝마다 이전 토큰 전체의 K·V를 읽어야 하므로 비용이 유효 캐시 길이에 비례해 커진다.

캐시를 줄이면 HBM에 들어가는 배치가 커지고 스텝당 읽는 바이트가 줄어 두 제약이 함께 완화된다. 이것이 논문의 출발점이다. 논문이 인용한 선행 측정으로는 KV 캐시가 512토큰 문맥에서 전체 메모리의 2% 미만이지만, 128K 토큰에서는 가용 용량의 84% 이상을 차지할 수 있다.

기존 압축 계열은 줄이는 축과 위험이 서로 다르다.

| 계열 | 줄이는 양 | 논문이 든 위험 |
|---|---|---|
| 축출(eviction) | 캐시 길이, 곧 스텝당 읽는 토큰 수 | 장거리 의존성 손실, 문맥에 따라 세밀하게 조정해야 하는 정책 |
| 양자화(quantization) | 토큰당 바이트 | outlier와 층·헤드 사이 스케일 불일치로 인한 정확도 손실 |
| 병합(merging) | 캐시 길이 | 토큰 고유 정보가 흐려지고 깊이에 따라 편향이 누적 |

용량은 토큰당 바이트가, 대역폭은 스텝당 토큰 수가 결정한다. 민감도는 층·헤드·입력에 따라 달라진다. 이 때문에 논문은 한 기법만으로는 같은 품질에서 높은 압축률을 얻기 어렵다고 보고, 세 행동을 섞어 쓰는 적응형 설계를 목표로 잡는다.

결정에 쓰는 정보의 범위로도 방법이 갈린다. 국소(local in-place) 압축은 FP16을 4비트로 양자화하거나 토큰의 일정 비율을 가지치기하는 식으로 고정 비율만 줄인다. 메모리 고갈을 늦출 뿐 캐시는 여전히 문맥 길이에 선형으로 자란다.

전역 정보를 쓰는 방법(R-KV 등)은 새 KV 항목을 기존 캐시와 비교해 남길지 정한다. 그래서 캐시를 512항목 같은 상수 예산 안에 묶을 수 있다. 대가는 유사도 계산이다. key $K\in\mathbb{R}^{T\times d_k}$ 전체의 쌍별 유사도 $S=KK^\top$는 $O(T^2d_k)$ FLOPs가 든다. 여기에 top-k 선택과 인덱스 재배열의 메모리 트래픽이 더해져 스텝당 attention 비용 $O(Td_k+Td_v)$를 쉽게 넘는다. 저자들의 측정에서는 512항목 캐시에 대한 전역 압축 한 번이 attention 한 번 지연의 최대 12배였다.

그래서 기존 방법은 새 토큰을 보조 버퍼에 모았다가(예: 128개씩) 한꺼번에 압축해 비용을 분산한다. Fig. 3은 256항목 예산에서 디코드 스텝 0~127 동안 세 방식을 비교한다.

- **R-KV**: 캐시가 256항목까지 찬 뒤 한 스텝에 128항목으로 떨어진다. 많은 문맥을 한 번에 버려 정확도가 떨어지고, 그 직후에는 예산의 50%가 비어 있다.
- **반복형 R-KV**: 매 스텝 같은 전역 점수를 계산해 캐시를 예산 근처로 유지한다. 대신 스텝마다 $O(T^2d_k)$ 유사도 계산을 별도 커널로 돌려야 한다.

두 경우 모두 압축이 attention과 분리된 단계라서 attention 동안 PE 활용률이 낮다. Gossamer가 겨냥하는 상태는 세 가지다. 매 스텝 압축하고, 캐시를 예산 근처로 유지하며, 압축 계산을 attention 안에 넣어 별도 단계를 없앤다.

![R-KV, 반복형 R-KV, Gossamer의 디코드·압축 단계와 캐시 사용량 비교](/assets/img/posts/gossamer-a-utility-driven-architecture-for-const/fig3.png){: w="700" }
_그림 1. 원 논문 Fig. 3. 128스텝마다 압축하면 캐시 사용량이 예산의 절반까지 떨어지고, 매 스텝 전역 점수를 내면 별도 압축 단계가 디코드를 지배한다._

## 디코드 attention의 M=1 행렬곱에 보조 행을 얹는 Free-Lunch Utilization

배치는 디코더 층 안의 두 종류 GEMM에 다르게 작용한다. projection(fully-connected) 층은 가중치 행렬을 모든 요청이 공유한다. 그래서 동시 요청 $B$개의 활성값을 쌓아 큰 행렬곱 하나로 계산할 수 있다. query projection을 측정한 Fig. 4-a에서 처리량은 $B$와 함께 가파르게 올라 하드웨어 TFLOPS 상한에 다가간다.

attention은 요청마다 고유한 K/V 캐시를 가지므로 다른 요청과 공유할 피연산자가 없다. 저자들은 최적화된 [FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/) 커널에서도 스텝 계산이 서로 독립인 $(1\times d)\cdot(d\times L)$ 행렬-벡터 곱의 묶음으로 남는다고 보고한다. 이때 달성 TFLOPS는 $B$와 무관하게 낮은 값에서 포화하고 지연만 늘어난다(Fig. 4-b). 이 측정의 요지는 Gossamer가 쓰는 여유 연산이 단일 요청 추론에만 있는 현상이 아니라는 데 있다. 배치 서빙에서도 남는 디코드 attention의 구조적 성질이라는 것이다.

![projection 층과 attention 층의 배치 효과, 보조 행을 붙인 attention 입력](/assets/img/posts/gossamer-a-utility-driven-architecture-for-const/fig4.png){: w="700" }
_그림 2. 원 논문 Fig. 4. 맨 위 projection 층은 가중치를 공유해 배치로 쌓이고 처리량이 배치와 함께 오른다. (b) attention은 요청마다 1행 곱으로 남아 TFLOPS가 낮은 값에서 포화하고, (c) 입력에 보조 행 두 개를 붙여도 지연 곡선이 겹친다._

메모리 대역폭에 묶인 영역에서는 왼쪽 피연산자의 행 수 $M$을 조금 늘려도 지연이 거의 변하지 않는다(Fig. 2-b). 논문은 이 여유를 채우려고 attention의 왼쪽 피연산자에 보조 벡터 $r$개를 쌓는다. 캐시 key를 $K\in\mathbb{R}^{L\times d}$, 현재 query를 $q_t\in\mathbb{R}^{d}$, 보조 벡터를 $u_1,\dots,u_r\in\mathbb{R}^{d}$라 하면 다음과 같다.

$$
Y_t=\underbrace{\begin{bmatrix} q_t^\top/\sqrt{d}\\ u_1^\top\\ \vdots\\ u_r^\top\end{bmatrix}}_{M_t\in\mathbb{R}^{(1+r)\times d}}K^\top\in\mathbb{R}^{(1+r)\times L}\tag{1}
$$

- **첫 행**: 기존 attention의 pre-logit이다.
- **나머지 $r$행**: 캐시 위치마다 하나씩 나오는 신호로, 유사도나 중복도의 대리 지표가 된다.

$K^\top$는 어차피 한 번 읽어야 한다. 그래서 $r$이 작으면 캐시를 추가로 읽지 않고 FLOPs만 조금 늘어난다. Gossamer는 $r=2$로 정규화한 새 key와 누적 key를 넣어 3행 GEMM을 만든다.

배치를 키워도 요청마다 $M=1+r$로 작게 유지된다. 따라서 보조 행이 attention을 메모리 제약 동작점 밖으로 밀어내지 않는다. Fig. 4-c의 배치 크기 스윕 전 구간에서 보조 행 유무에 따른 디코드 지연은 사실상 구분되지 않았다.

![하드웨어 루프라인과 M에 따른 지연](/assets/img/posts/gossamer-a-utility-driven-architecture-for-const/fig2.png){: w="700" }
_그림 3. 원 논문 Fig. 2. (a) 디코드 attention 연산점이 루프라인의 메모리 제약 구간에 있다. (b) K=128, N=4096에서 M에 따른 정규화 지연으로, M이 작은 구간에서는 지연이 거의 늘지 않는다._

이 논거는 attention이 메모리 대역폭에 묶여 있다는 전제에 기댄다. 루프라인(roofline) 관점에서는 $1+r$행 연산의 산술 강도가 연산 상한에 닿기 전까지만 추가 연산이 지연으로 드러나지 않는다. Fig. 2-b에서도 $M$이 커지면 지연이 늘기 시작한다. 따라서 대역폭에 비해 연산 자원이 작은 하드웨어나 $r$을 크게 늘리는 설계에는 같은 결론을 그대로 옮길 수 없다고 해석할 수 있다.

## 중요도·중복도 우선순위 Ψ와 이를 3행 GEMM 한 번으로 얻는 항등식

압축 후보는 헤드별 우선순위 점수로 고른다. 논문의 Algorithm 1은 R-KV·SnapKV·PyramidKV 계열이 쓰던 중요도와 중복도 점수를 이어받는다. 아래 절들에서 쓰는 기호는 다음과 같다.

| 기호 | 의미 |
|---|---|
| $K^h\in\mathbb{R}^{L\times d}$ | 헤드 $h$의 캐시 key. $L$은 현재 항목 수 |
| $\mathcal{A}^h\in\mathbb{R}^{\tau\times L}$ | 최근 $\tau$개 query의 attention. 논문은 $\tau=8$ |
| $\omega^h,\ \rho^h,\ \Psi^h\in\mathbb{R}^{L}$ | 토큰별 중요도, 중복도, 우선순위 |
| $\beta\in[0,1]$ | 중요도와 중복도의 가중 |
| $\tilde k_j,\ \kappa_j$ | 단위 길이로 정규화한 key와 그 L2 norm |
| $s^h$ | 주 캐시에 있는 정규화 key의 합(누적 key 레지스터) |
| $C_{\text{main}}, B_{\text{main}}$ | 전정밀도 주 캐시와 그 예산 |
| $C_{\text{quant}}, B_{\text{quant}}$ | 양자화 캐시와 그 예산 |

Algorithm 1의 계산은 세 단계다.

$$
\omega^h=\tfrac{1}{\tau}\mathbf{1}_\tau^\top\mathcal{A}^h,\qquad
\Sigma^h=\mathrm{CosineSim}(K^h,K^h)\ \ (\text{대각 0}),\qquad
\bar\sigma^h=\tfrac{1}{L-1}\Sigma^h\mathbf{1}_L
$$

$$
\rho^h=\mathrm{Softmax}(\bar\sigma^h),\qquad
\Psi^h=\beta\,\omega^h-(1-\beta)\,\rho^h
$$

**중요도** $\omega^h$는 최근 $\tau$개 query가 각 토큰에 준 attention의 평균이다. 최근 디코딩이 그 토큰을 얼마나 참조했는지를 나타낸다.

**중복도**는 key 사이 cosine 유사도 행렬에서 대각(자기 유사도 1)을 지운다. 그다음 나머지 $L-1$개 토큰과의 평균을 내고 softmax로 정규화한다. Algorithm 1의 주석은 이 단계를 행 합계(row-wise totals)라 부르지만, $1/(L-1)$을 곱하므로 실제 값은 다른 토큰과의 평균 유사도다.

**우선순위**에서 중복도는 빼는 항이다. 그래서 다른 항목과 겹치는 토큰일수록 우선순위가 낮아져 압축 후보가 된다. $\mathcal{A}^h$의 각 행이 같은 $L$개 위치에 대한 attention 확률이라면 $\omega^h$의 합도 1이다. $\rho^h$는 softmax라 합이 1이다. 이 조건에서 $\beta$는 같은 토큰 집합 위의 두 분포를 섞는 계수로 읽을 수 있다. 우선순위 상위 $B_{\text{main}}$개는 주 캐시 $C_{\text{main}}$에 남고, 나머지는 압축이나 축출 후보가 된다.

이 계산을 그대로 하면 $\Sigma^h$를 만드는 데 $O(L^2d_k)$가 든다. 하드웨어 구현은 정규화 key, 누적 key 레지스터, 토큰별 top-k 유사도 표를 써서 이 행렬을 만들지 않는다. 중복도 계산과 직접 관련된 저장 방식은 다음 두 가지다.

- key를 단위 길이 $\tilde k_j$와 norm $\kappa_j$로 나누어 저장한다.
- 주 캐시에 있는 정규화 key의 합을 전정밀도 레지스터 $s^h$에 유지한다.

3행 GEMM의 입력은 현재 query, 정규화한 새 key $\tilde k_{\text{new}}$, 누적 key $s^h$다. 곱하는 행렬은 정규화 key 전체다. 같은 정의를 계산 순서로 풀어쓰면, 출력의 $j$번째 열에서 세 행은 각각 다음 값을 준다.

$$
\kappa_j\cdot\frac{q_t^\top\tilde k_j}{\sqrt d}=\frac{q_t^\top k_j}{\sqrt d},\qquad
\tilde k_{\text{new}}^\top\tilde k_j=\cos(k_{\text{new}},k_j),\qquad
(s^h)^\top\tilde k_j-1=\sum_{i\in C_{\text{main}},\,i\neq j}\cos(k_i,k_j)
$$

각 행의 역할은 다음과 같다.

- **첫 행**: 따로 저장해 둔 norm $\kappa_j$를 곱하면 원래 attention logit이 복원된다. softmax를 거친 attention 확률은 원형 버퍼에 쌓여 중요도의 이동 평균을 만든다.
- **둘째 행**: 새 key와 기존 key의 cosine이다. top-k 유닛이 새 토큰과 가장 비슷한 $k_{\text{sim}}$개(예: 3개) 이웃을 표에 기록한다. 같은 값으로 기존 토큰들의 이웃 표도 갱신하므로 캐시 전체를 다시 훑지 않는다.
- **셋째 행**: $\tilde k_j^\top\tilde k_j=1$이라 누적합 안에 자기 자신 항이 들어 있다. 여기서 1을 빼고 $L-1$로 나누면 대각을 지운 $\Sigma^h$의 행 평균 $\bar\sigma^h_j$와 같아진다.

결과적으로 쌍별 유사도 행렬을 만들지 않고, 스텝당 $(3\times d)\cdot(d\times L)$ 곱 한 번으로 세 가지를 함께 얻는다. 중요도 갱신에 쓰는 attention 확률, 병합 점수에 쓰는 이웃 표의 갱신값, 중복도 평균 $\bar\sigma^h$다.

이 항등식은 $s^h$의 합 범위와 $\bar\sigma^h$의 평균 범위가 같은 집합 $C_{\text{main}}$일 때 정확히 성립한다. 후보는 주 캐시에서만 고르므로 이 범위로 충분하다. 뒤의 사후 갱신 단계에서 처리된 토큰의 key를 $s^h$에서 빼는 것도 이 범위를 맞추기 위해서다. 논문은 이 행을 $\Sigma^h$ 행 합의 스트리밍 대리값(streaming proxy)이라 부르고, 누적값 보정 덕분에 이후 중복도 계산이 정확하게 유지된다고 쓴다.

이 절에 쓰인 원리는 [힙과 top-k 선택](/posts/cs-heap-topk/)에서 다룬다.

## 상관 채널끼리 묶는 gain-shape 벡터 양자화와 그 충실도 점수

양자화 후보가 된 토큰은 부분 벡터 단위로 부호화한다. 저자들은 128차원 같은 고차원 벡터를 통째로 VQ하는 것이 차원의 저주 때문에 통계적·계산적으로 불가능하다고 본다.

$$
x=[x^{(1)},x^{(2)},\dots,x^{(M)}],\qquad x^{(i)}\in\mathbb{R}^{G},\qquad D=M\times G
$$

$D=128$, $G=8$이면 $M=16$개 부분 벡터가 생긴다. 각 위치 $i$마다 별도 코드북 $C_i\in\mathbb{R}^{K\times G}$를 둔다. 코드워드는 $K=256$개이므로 인덱스 하나가 8비트다.

연속한 채널을 그대로 자르면 서로 상관없는 차원이 한 부분 벡터에 묶인다. Fig. 5-b에서 인접 채널 49·50에 VQ를 적용하면 평균 오차가 0.118이다. 상관된 채널 46·50에 적용하면 0.035로, 논문은 이를 3.4배 개선이라 적는다.

그래서 저자들은 헤드마다 프로파일링한 KV 캐시로 $D\times D$ 채널 상관 행렬 $R$을 구하고, 탐욕적 군집화로 순열 $\pi$를 찾는다. 군집화는 아직 배정되지 않은 쌍 중 상관이 가장 큰 쌍으로 그룹을 시작한다. 이어서 기존 구성원과의 평균 상관이 가장 큰 채널을 그룹 크기가 $G$가 될 때까지 더한다. K 캐시에서 $\pi_K$를, V 캐시에서 $\pi_V$를 얻는다. 그 뒤 $W_Q$, $W_K$의 열은 $\pi_K$로, $W_V$의 열은 $\pi_V$로 오프라인에서 재배열한다. 추론 중에는 projection 출력이 이미 정렬된 순서로 나오므로 실행 시 순열 비용이 없다.

이 재배열의 수학적 성질은 두 가지다.

- **logit 불변**: $q$와 $k$에 같은 순열 $\pi_K$를 적용하면 $q_{\pi_K}^\top k_{\pi_K}=q^\top k$다. attention logit은 바뀌지 않는다.
- **출력 순서 변경**: value에 $\pi_V$를 적용하면 attention 출력, 곧 value의 가중합도 $\pi_V$ 순서로 나온다. 이 출력을 받는 선형 연산의 가중치에 역순열을 맞춰야 원래 결과와 같아진다.

Section III-B2가 재배열 대상으로 명시한 것은 $W_Q$, $W_K$, $W_V$다. 출력 쪽 순서를 어떻게 되돌리는지는 이 절에서 확인되지 않는다.

정확도를 더 올리려고, 부분 벡터의 크기(gain)와 방향(shape)을 분리한다.

$$
g^{(i)}=\lVert x_\pi^{(i)}\rVert_2,\qquad \hat x_\pi^{(i)}=\frac{x_\pi^{(i)}}{g^{(i)}+\epsilon}
$$

$\epsilon$은 수치 안정용 작은 상수(예: $10^{-12}$)다. 오프라인에서 위치 $i$마다 프로파일링 캐시의 shape 벡터 집합에 k-means를 돌려 코드북 $C_i$를 만든다. 평가에서는 GSM8K로 만든 KV 통계를 쓴다.

추론 중에는 DAU가 후보 토큰 $t_c$를 양자화하기로 하면 key $k_c$와 value $v_c$를 각각 부호화한다. 재배열이 오프라인에 끝났으므로 $k_c$는 이미 순열된 벡터다. 이를 16개 부분 벡터로 나누고 gain $g_i=\lVert k_{c,i}\rVert_2$를 구한다. 코드워드가 단위 길이이므로 cosine이 가장 큰 코드워드를 찾는 일은 내적 최대화와 같다.

$$
s_i=\max_j\, k_{c,i}^\top c_{i,j}
$$

선택된 인덱스 $j^\star$(8비트)와 gain $g_i$(FP16)를 저장한다. FP16 gain 16개(32바이트)와 8비트 인덱스 16개(16바이트)를 합쳐 48바이트로, 원래 FP16 벡터의 256바이트 대비 5.3배 압축이다. 이 수치는 key나 value 벡터 하나를 기준으로 한 것이다. value에도 같은 절차를 적용하므로 양자화된 토큰은 key와 value를 각각 이 형식으로 저장한다. 코드북은 오프라인에서 만들어 따로 둔다. 압축된 토큰은 $C_{\text{main}}$에서 $C_{\text{quant}}$로 옮겨진다.

DAU에 넘기는 양자화 충실도는 다음과 같다.

$$
\phi_{\text{quant}}(k_c)=\frac{1}{\sqrt{M}\,\lVert k_c\rVert_2}\sum_{i=1}^{M}s_i
$$

$\theta_i$를 부분 벡터와 선택된 코드워드 사이의 각이라 하면 $s_i=g_i\cos\theta_i$이고 $\lVert k_c\rVert_2^2=\sum_i g_i^2$다. 이 정의에서 세 가지 성질이 따라 나온다.

- **균등 gain이면 평균 cosine**: 모든 gain이 같으면($g_i=\lVert k_c\rVert_2/\sqrt M$) $\phi_{\text{quant}}$는 $\cos\theta_i$의 평균이 된다. 논문은 $\sqrt M$으로 나누는 이유를 부분 벡터 사이 스케일을 맞추기 위해서라고 설명하는데, 이 성질과 맞는다.
- **상한 1**: Cauchy–Schwarz에 의해 $\sum_i g_i\le\sqrt M\,\lVert k_c\rVert_2$다. 따라서 $\phi_{\text{quant}}\le 1$이고, 뒤의 양자화 효용이 0 이하라는 전제가 성립한다.
- **gain 분포에 대한 벌점**: 등호에는 모든 shape가 정확히 맞고 gain이 고르게 퍼져 있다는 조건이 모두 필요하다. 한 부분 벡터에 에너지가 몰린 극단에서는 shape가 정확히 맞아도 $\phi_{\text{quant}}\le 1/\sqrt M$이다. $M=16$이면 $1/4$이다.

한편 Section III-D는 이 충실도를 원래 벡터와 양자화 복원 벡터 사이의 cosine 유사도 같은 값이라고 설명한다. gain-shape 분해에 따라 복원을 $\hat k_c=[g_1c_{1,j_1^\star};\dots;g_Mc_{M,j_M^\star}]$로 두면 $\lVert\hat k_c\rVert=\lVert k_c\rVert$이고, 재구성 cosine은 다음과 같다.

$$
\cos(k_c,\hat k_c)=\frac{\sum_i g_i^2\cos\theta_i}{\lVert k_c\rVert_2^2}
$$

재구성 cosine은 부분 벡터를 $g_i^2$로, $\phi_{\text{quant}}$는 $g_i$로 가중한다. 따라서 두 값의 대소는 방향 오차가 부분 벡터에 어떻게 퍼져 있는지에 달려 있다. 모든 부분 벡터의 방향 오차가 같아 $\cos\theta_i=c\ (c>0)$인 경우를 보자. 재구성 cosine은 gain 분포와 무관하게 $c$다. 반면 $\phi_{\text{quant}}$는 위의 Cauchy–Schwarz 부등식 때문에 $c$ 이하이고, gain이 고르지 않을수록 작아진다. 방향 오차가 부분 벡터마다 다르면 이 관계는 정해지지 않는다. gain이 큰 부분 벡터의 방향 오차가 클 때는 $g_i^2$ 가중 때문에 재구성 cosine이 오히려 더 낮아질 수 있다. 두 식은 같은 토큰에도 다른 값을 줄 수 있으므로, 어느 식을 구현하느냐에 따라 양자화 효용과 행동 선택이 달라진다.

또 이 점수는 key $k_c$에 대해 정의된다. value 쪽 양자화 오차가 효용에 반영되는지는 본문에서 확인되지 않는다.

![gain-shape 벡터 양자화와 상관 채널 묶음의 오차 비교](/assets/img/posts/gossamer-a-utility-driven-architecture-for-const/fig5.png){: w="700" }
_그림 4. 원 논문 Fig. 5. (a) 부분 벡터를 크기와 방향으로 나누어 방향만 코드북으로 부호화하는 과정, (b) 인접 채널과 상관 채널을 묶었을 때의 양자화 오차 차이._

## key는 그대로 두고 value만 합치는 병합

병합은 후보 토큰의 정보를 주 캐시에 남는 비슷한 토큰에 흡수시킨다. 과정은 세 단계다.

1. **대상 탐색**: key 공간에서 cosine 유사도가 가장 큰 주 캐시 토큰을 대상으로 고른다.
2. **점수 기록**: 그 최대 유사도를 병합 점수로 기록한다.
3. **상태 갱신**: 대상의 key는 그대로 두고 value만 합친다.

$$
t_t=\arg\max_{t_i\in C_{\text{main}}}\mathrm{sim}(k_c,k_i),\qquad
\phi_{\text{merge}}(k_c,k_t)=\frac{k_c\cdot k_t}{\lVert k_c\rVert\,\lVert k_t\rVert}
$$

$$
v_t^{\text{new}}=\lVert v_t\rVert_2\cdot\frac{v_t+v_c}{\lVert v_t+v_c\rVert_2+\epsilon}
$$

value 갱신은 두 value의 합을 정규화한 뒤 원래 대상의 norm으로 되돌린다. 갱신이 끝나면 후보 $t_c$는 캐시에서 제거된다.

이 식에서 따라 나오는 성질은 두 가지다.

- **logit 불변**: key $k_t$를 바꾸지 않으므로, 어떤 query에 대해서도 병합된 슬롯의 attention logit은 병합 전과 같다. 그 슬롯을 참조하는 query 집합은 그대로이고, 돌려주는 value의 방향에만 $v_c$가 섞인다.
- **크기 유지**: norm을 $\lVert v_t\rVert_2$로 맞추므로 병합이 반복돼도 그 슬롯의 출력 기여 크기가 커지지 않는다. 식에 지금까지 병합된 토큰 수가 들어가지 않으므로, 새 후보가 섞이는 비율은 개수가 아니라 두 벡터의 상대적 크기로 정해진다.

하드웨어에서는 대상 탐색을 매번 다시 하지 않는다. 대신 후보의 top-k 이웃 표에서 최대 유사도를 읽어 이 점수로 쓴다.

## 축출·병합·양자화를 음수 효용 하나로 비교하는 DAU 규칙

남길 토큰으로 선택되지 못한 토큰은 곧바로 버려지지 않는다. 동적 행동-효용(dynamic action–utility, DAU) 프레임워크가 그 토큰에 어떤 행동을 적용할지 정한다. 축출하거나 압축한 토큰은 되돌릴 수 없다. 그래서 DAU는 이 비가역적 선택마다 정보 손실을 최소화하도록 설계됐다.

주 캐시가 $\lvert C_{\text{main}}\rvert>B_{\text{main}}$이 되면, 우선순위가 가장 낮은 $t_c=\arg\min_{t_i\in C_{\text{main}}}\Psi(t_i)$가 후보가 된다. 행동 집합 $A=\{\text{Evict},\text{Merge},\text{Quantize}\}$ 중 효용이 가장 큰 것을 고른다.

$$
a^*=\arg\max_{a\in A}U(a,t_c)\tag{2}
$$

손실 없는 보존의 효용을 0으로 두면 세 행동은 모두 손실이 있어 효용이 0 이하다. 효용의 크기가 손실의 심각도이므로, 이 규칙은 피해가 가장 작은 행동을 고르는 문제가 된다.

$$
U_{\text{evict}}(t_c)=-w_{\text{imp}}\cdot\omega(t_c)\tag{3}
$$

$$
U_{\text{merge}}(t_c)=w_{\text{merge}}\cdot\big(\phi_{\text{merge}}(t_c,t_t)-1\big)\tag{4}
$$

$$
D_{\text{cost}}=U_{\text{evict}}(t_{lq})=-w_{\text{imp}}\cdot\omega(t_{lq})\tag{5}
$$

$$
U_{\text{quantize}}(t_c)=w_{\text{quant}}\cdot\big(\phi_{\text{quant}}(t_c)-1\big)\tag{6}
$$

$$
U'_{\text{quantize}}(t_c)=
\begin{cases}
U_{\text{quantize}}(t_c)+D_{\text{cost}} & \lvert C_{\text{quant}}\rvert\ge B_{\text{quant}}\\
U_{\text{quantize}}(t_c) & \lvert C_{\text{quant}}\rvert< B_{\text{quant}}
\end{cases}\tag{7}
$$

$$
a^*=\arg\max_{a\in A}\{U_{\text{evict}}(t_c),\,U_{\text{merge}}(t_c),\,U'_{\text{quantize}}(t_c)\}\tag{8}
$$

각 효용의 역할은 다음과 같다.

- **축출, 식 (3)**: 토큰을 완전히 잃으므로 손실은 Algorithm 1의 중요도 $\omega$에 비례한다.
- **병합, 식 (4)**: 손실은 대상과의 비유사도에 비례하고, 완전히 같은 방향이면 0이 된다.
- **양자화, 식 (6)**: 병합과 같은 형태로 충실도 $\phi_{\text{quant}}$를 쓴다.

양자화만 두 예산과 얽힌다. 주 캐시의 초과는 해소하지만 대신 $C_{\text{quant}}$에 항목이 하나 늘어난다. $C_{\text{quant}}$가 이미 가득 차 있으면 그 안에서 중요도가 가장 낮은 $t_{lq}=\arg\min_{t_i\in C_{\text{quant}}}\omega(t_i)$를 밀어내야 한다. 그 축출 효용이 변위 비용(displacement cost) $D_{\text{cost}}$로 더해진다(식 (5), (7)).

식 (3)~(7)을 축출과 짝지어 비교하면 선택 조건이 드러난다.

$$
U_{\text{merge}}>U_{\text{evict}}\iff w_{\text{merge}}\big(1-\phi_{\text{merge}}\big)<w_{\text{imp}}\,\omega(t_c)
$$

$$
U'_{\text{quantize}}>U_{\text{evict}}\iff w_{\text{quant}}\big(1-\phi_{\text{quant}}\big)<w_{\text{imp}}\big(\omega(t_c)-\omega(t_{lq})\big)\qquad(\lvert C_{\text{quant}}\rvert\ge B_{\text{quant}})
$$

$C_{\text{quant}}$가 가득 찬 뒤의 양자화는 사실상 교체 정책이 된다. 후보의 중요도가 양자화 캐시에서 가장 덜 중요한 토큰보다, 가중된 양자화 손실 이상으로 커야 선택된다. 양자화 캐시가 중요한 토큰으로 채워질수록 $\omega(t_{lq})$가 커져 양자화가 덜 선택된다. 논문이 자기 조절(self-regulating)이라 부르는 동작이 이것이다.

이 규칙에는 세 가지 구현상 성질이 있다.

- **신호 분리**: 후보 선택에는 중복도 $\rho$가 섞인 $\Psi$를 쓰지만, 행동 효용에는 $\omega$와 두 충실도만 들어간다. 중복도는 어떤 토큰이 후보가 되는지에만 영향을 준다.
- **비율만 중요**: 세 가중치를 같은 양수로 곱해도 argmax는 바뀌지 않는다. 결정에 의미가 있는 것은 $w_{\text{merge}}/w_{\text{imp}}$와 $w_{\text{quant}}/w_{\text{imp}}$ 두 비율이다. 논문은 $w_{\text{merge}}$와 $w_{\text{quant}}$의 비율을 스윕했다. 각 가중치의 절대값은 본문에서 확인되지 않는다.
- **메모리 상한**: 초과를 해소하는 행동은 $t_c$를 주 캐시에서 지우거나 $C_{\text{quant}}$로 옮긴다. $C_{\text{quant}}$는 변위로 $B_{\text{quant}}$를 넘지 않는다. 따라서 두 캐시의 총 항목 수는 모든 디코드 스텝에서 $B_{\text{main}}+B_{\text{quant}}$ 이하다. 메모리 사용량이 생성 길이 $T$와 무관하게 묶인다는 주장은 이 상한에서 나온다.

## 한 디코드 스텝의 하드웨어 실행 순서와 메타데이터 갱신

Gossamer 가속기는 TPU 유형의 시스톨릭 배열(systolic array)을 중심에 둔다. 이 배열은 입력·가중치·출력 버퍼를 갖추고 query-key 곱과 value 가중합을 계산한다. 여기에 세 엔진이 붙는다.

| 엔진 | 역할 |
|---|---|
| 입력 준비 엔진 | 새 key를 정규화하고 누적 key 레지스터를 갱신한 뒤, 새 query와 이어 붙여 입력 버퍼에 쓴다. 양자화 캐시 토큰을 역양자화해 가중치 버퍼로 보내는 일도 맡는다. |
| 점수·선택 엔진 | 출력 버퍼에서 중요도·중복도를 받아 메타데이터를 갱신하고, 우선순위가 가장 낮은 토큰을 고른다. |
| DAU 엔진 | 그 토큰을 축출·병합·양자화 중 무엇으로 처리할지 정한다. |

헤드마다 유지하는 메타데이터는 네 가지다.

- **분리 저장된 key 캐시**: 주 key 버퍼에는 단위 길이 shape 벡터만 두고, norm은 따로 둔다.
- **top-k 유사도 표**: 각 항목과 가장 비슷한 $k_{\text{sim}}$개 토큰의 인덱스와 유사도를 저장한다.
- **누적 key 레지스터**: 주 캐시 정규화 key의 합을 전정밀도로 유지한다.
- **attention 이력 원형 버퍼**: 최근 attention 확률 벡터를 저장한다.

Section IV-C~IV-F의 순서를 한 헤드 기준 의사코드로 옮기면 다음과 같다.

```python
# 한 attention 헤드의 디코드 스텝 하나 (Section IV-C~IV-F의 순서를 따른 의사코드)
def decode_step(q, k, v, st):
    # 1) 입력 준비: key를 norm과 단위 벡터로 나누고 누적 key 갱신
    kappa_new = l2norm(k)
    k_hat_new = k / kappa_new
    st.append_main(k_hat_new, kappa_new, v)
    st.acc += k_hat_new                              # s^h: 주 캐시 정규화 key의 합

    # 2) 3행 융합 GEMM: 정규화 key 행렬을 한 번만 읽는다
    K_hat, kappa, V = st.attention_operands()        # 주 캐시 + 역양자화한 양자화 캐시 (표현 단순화)
    Y = stack([q / sqrt(d), k_hat_new, st.acc]) @ K_hat.T   # (3, L)
    p = softmax(Y[0] * kappa)                        # 행 1: norm을 곱해 원래 logit 복원
    out = p @ V
    st.attn_hist.push(p)                             # 최근 tau개 확률 보관
    st.update_neighbor_tables(Y[1])                  # 행 2: 새 key와의 cosine -> top-k 표

    main = st.main_idx()
    sigma_bar = (Y[2][main] - 1) / (len(main) - 1)   # 행 3: 자기 자신을 뺀 평균 cosine
    omega = st.attn_hist.mean()                      # 토큰별 중요도
    psi = beta * omega[main] - (1 - beta) * softmax(sigma_bar)

    # 3) 주 캐시가 예산을 넘으면 우선순위 최하위 후보 하나에 DAU 적용
    if len(main) > B_main:
        c = main[argmin(psi)]
        k_hat_c = K_hat[c]
        u = {
            "evict":    -w_imp * omega[c],                              # 식 (3)
            "merge":    w_merge * (st.neighbor_max_sim(c) - 1),         # 식 (4), top-k 표의 최댓값
            "quantize": w_quant * (quant_fidelity(st.key(c)) - 1),      # 식 (6), III-B4의 phi_quant
        }
        if st.n_quant() >= B_quant:                                     # 식 (5), (7)
            q_idx = st.quant_idx()
            lq = q_idx[argmin(omega[q_idx])]
            u["quantize"] += -w_imp * omega[lq]
        st.apply(max(u, key=u.get), c)   # 식 (8)
        # merge: 대상 value를 norm 보존 방식으로 갱신해 주 캐시에 다시 쓰고 c 제거
        # quantize: 필요하면 lq를 축출하고 c를 부호화해 양자화 캐시로 이동

        # 4) 사후 갱신: 행동과 무관하게 같은 처리
        st.acc -= k_hat_c
        st.invalidate_neighbor_entries(c)
    return out
```

하드웨어는 세 효용을 병렬로 계산한다. 양자화 충실도는 코드북 탐색이 cosine을 최대화하는 과정에서 그대로 나오므로, 논문은 이를 추가 비용 없는 부산물로 설명한다. 사후 갱신의 무효화는 처리된 토큰을 가리키던 이웃 표 항목의 점수를 0으로 만들고 무효 비트를 세우는 방식이다. 이 항목을 즉시 다시 채우면 비용이 크므로, 이후 스텝에서 기회가 될 때 갱신한다.

이 순서를 구현할 때 어긋나기 쉬운 지점은 세 곳이다.

1. **누적 레지스터의 정합성**: 셋째 행의 항등식은 $s^h$가 주 캐시의 key 집합과 정확히 일치할 때만 성립한다. 새 토큰 추가와 후보 제거 중 한 경로에서라도 갱신이 빠지면 이후 모든 중복도 점수가 어긋난다.
2. **이웃 표의 지연 갱신**: 병합 유사도는 정확한 $\arg\max_{t_i\in C_{\text{main}}}$이 아니라 점진적으로 유지되는 top-$k_{\text{sim}}$ 표의 최댓값이다. 무효화 직후부터 다시 채워지기 전까지는 후보의 표에 유효한 항목이 모자랄 수 있다. 실제 최근접 이웃이 표에 없을 수도 있다. 이 차이가 병합 선택에 주는 영향은 본문에 수치로 제시되어 있지 않다.
3. **attention 이력의 슬롯 정렬**: 스텝마다 항목 하나가 들어오고 하나가 빠진다. 그래서 원형 버퍼에 쌓인 $\tau$개 확률 벡터는 서로 다른 캐시 구성에서 계산된 것이다. 토큰별 평균을 내려면 슬롯 인덱스를 일관되게 유지해야 한다.

![Gossamer 데이터 경로 중 점수 계산·DAU·벡터 양자화 부분](/assets/img/posts/gossamer-a-utility-driven-architecture-for-const/fig7.png){: w="700" }
_그림 5. 원 논문 Fig. 7의 가운데 부분. 새 query·key·누적 key 세 행을 정규화 key와 곱해 중요도·유사도·중복도 점수를 얻고, 우선순위가 가장 낮은 Token 2를 DAU(4)로 보낸다. 아래 벡터 양자화(3)에서는 Token 2의 key를 부분 벡터별로 코드북과 맞춰 양자화 점수를 낸다._

## MATH-500·AIME 2024에서 예산별 정확도

정확도 평가는 추론 증류 모델 두 개로 진행했다.

| 항목 | 설정 |
|---|---|
| 모델 | DeepSeek-R1-Distill-Llama-8B, DeepSeek-R1-Distill-Qwen-14B |
| 벤치마크 | MATH-500(최대 생성 8,192토큰), AIME 2024(최대 16,384토큰) |
| 지표 | 문제당 16개 샘플로 계산한 pass@1, temperature 0.6, top-p 0.95 |
| 코드북 | GSM8K에서 프로파일링한 KV 통계로 생성 |
| 비교 대상 | FullKV(비압축 상한), SnapKV(prefill·디코드 양쪽에서 동작하도록 수정), R-KV(권장 설정) |
| 기준선 압축 주기 | 모든 기준선이 128 디코드 스텝마다 재압축 |
| Gossamer 예산 | 항목의 75%는 FP, 25%는 양자화. 그림에서는 메모리 등가 논리 예산으로 환산해 표시 |

최대 생성 길이는 저자들의 예비 스윕에서 그 이상 늘려도 정확도가 오르지 않은 값이다. 예산은 이후 압축되는 생성 토큰 구간까지 포함한 KV 캐시 전체에 대해 정의했다.

Fig. 8에서 Gossamer는 두 모델·두 벤치마크 모두 FullKV에 가장 가깝게 따라간다. 결과는 벤치마크마다 양상이 다르다.

- **AIME 2024**: 예산에 민감하다. 두 모델 모두 낮은·중간 예산 구간에서 R-KV와 SnapKV보다 정확도가 높고, 더 작은 예산에서 FullKV와의 간격을 좁힌다.
- **MATH-500, Llama-8B**: 곡선이 완만하고 절대 차이도 작다. 논문 서술로는 Gossamer가 모든 예산에서 R-KV와 비슷하거나 조금 높고, 256~768 예산에서 SnapKV보다 뚜렷이 앞선다.
- **MATH-500, Qwen-14B**: 낮은·중간 예산에서 R-KV를 앞서고, SnapKV가 작은 예산에서 보이는 큰 하락을 피한다.

저자들은 이를 Gossamer가 제한된 예산을 더 효율적으로 배분한 결과로 해석한다. 덜 자주 압축하면 예산이 낭비되어 정확도 회복이 늦어진다는 설명이다. 이 비교에서 Gossamer는 매 스텝 압축하고 기준선은 128스텝마다 압축하므로, 정확도 차이에는 점수·행동 설계와 압축 주기가 함께 들어 있다.

![모델·데이터셋별 KV 예산에 따른 정확도](/assets/img/posts/gossamer-a-utility-driven-architecture-for-const/fig8.png){: w="700" }
_그림 6. 원 논문 Fig. 8. (a) Llama-8B, (b) Qwen-14B에서 왼쪽은 AIME 2024, 오른쪽은 MATH-500 정확도다. Gossamer의 점은 메모리 등가 예산으로 환산한 위치에 찍혀 있어 다른 방법과 가로 위치가 다르다._

## 배치 크기·처리량·압축 지연으로 본 16.7×의 조건

성능은 SCALEsim-v2 기반 사이클 정확(cycle-accurate) 시뮬레이터로 평가했다. 시뮬레이터는 모델·데이터셋에서 얻은 층별 trace를 입력으로 받는다. 모델링한 하드웨어는 다음과 같다.

- **PE 배열**: 128×128, output stationary 데이터흐름, FP16 곱셈·FP32 누산
- **온칩 버퍼**: 총 64 MB(입력 16 MB, 가중치 16 MB, 출력 32 MB)
- **오프칩 메모리**: 총 대역폭 512 GB/s의 HBM2

면적·에너지는 SystemVerilog 구현을 상용 28nm 공정, 500 MHz에서 Synopsys Design Compiler로 합성해 구했다. 평가 모델은 DS-Llama-8B, DS-Qwen-14B, QwQ-32B다. 비교 대상은 FullKV, 4비트 근처로 실시간 부호화·복호화하는 양자화 방식 Ecco와 Oaken, 그리고 R-KV다. Gossamer는 KV 캐시의 50%를 FP16에 배정한 구성과 75%를 배정한 구성 두 가지로 돌렸다.

**최대 배치 크기.** 시퀀스당 8,192토큰까지 생성할 때 장치 메모리에 들어가는 최대 배치 크기를 비교했다(Fig. 9). 이 범위에서는 KV 캐시가 메모리 비용의 대부분이다. Gossamer는 두 모델·모든 예산에서 압축 방법 중 가장 큰 배치를 지원한다. 결과는 다음과 같다.

- **50%-FP 구성**: 예산 256에서 FullKV보다 10배 넘게(more than an order of magnitude) 큰 배치를 지원한다. 논문은 R-KV보다도 일관되게 대략 20~40% 크다고 서술한다.
- **75%-FP 구성**: 같은 경향이지만, 정확도를 더 얻는 대신 배치 이득이 조금 작다.
- **큰 예산**: 방법들이 수렴하지만 Gossamer는 R-KV와 Ecco보다 계속 위에 있다.

![KV 예산에 따른 최대 배치 크기](/assets/img/posts/gossamer-a-utility-driven-architecture-for-const/fig9.png){: w="700" }
_그림 7. 원 논문 Fig. 9. 예산이 작을수록 FullKV 대비 배치 크기 차이가 커진다. 논문이 처리량 이득의 원인으로 가장 먼저 꼽는 것이 이 배치 크기다._

**생성 스텝별 처리량.** 예산 1024와 2048에서 생성 스텝에 따른 정규화 처리량을 비교했다(Fig. 10-a, b). 길이가 길어지면 압축 방법은 모두 FP16 FullKV를 앞선다. 차이는 두 구간에서 갈린다.

- **KV 길이가 예산 안인 초반**: Ecco와 Oaken이 4비트 양자화의 대역폭 절감으로 앞선다. R-KV와 Gossamer는 예산 기반 압축이 아직 작동하지 않아 이득이 작다.
- **예산을 넘어 압축이 시작된 뒤**: Gossamer의 이점이 커져 모든 모델·예산에서 가장 높은 처리량에 이른다.

예산 2048에서는 압축 압력이 늦게 오므로 양자화 기준선과 교차하는 시점도 늦지만, 8,192토큰 시점의 우위는 유지된다. R-KV와의 간격은 길이가 늘수록 벌어진다.

논문은 속도 향상의 원인으로 세 가지를 든다. KV 메모리 감소로 커진 배치, 혼합 정밀도 저장으로 줄어든 스텝당 attention 비용, 융합 유사도 계산으로 거의 사라진 압축 오버헤드다. 원인별 비중은 모델 크기에 따라 다르다.

- **DS-Llama-8B, DS-Qwen-14B**: 작은 배치에서 GEMM이 금방 포화한다. 길이가 늘수록 attention이 주된 비용이 되어 KV 압축의 효과가 커진다.
- **QwQ-32B**: 큰 가중치가 장치 메모리 대부분을 차지해 작은 배치만 들어간다. 이 구간에서는 attention이 전체 지연에서 차지하는 비율이 작다. 그래서 이득은 주로 늘어난 배치 크기에서 온다. 8,192토큰에서 Gossamer(50% FP)는 FP16 처리량의 10배를 넘는다.

**종단 간 처리량과 압축 지연.** 8,192토큰 전체 생성의 종단 간 처리량(Fig. 10-c)에서 Gossamer는 세 모델·모든 예산에서 가장 높다. 최대 배율은 다음과 같다.

| 비교 대상 | 최대 처리량 배율 |
|---|---|
| FullKV | 16.7× |
| Oaken | 5.5× |
| Ecco | 4.9× |
| R-KV | 1.8× |

예산이 커지면 남는 캐시가 늘어 모든 방법의 처리량이 떨어진다. 그래도 논문이 정확도 측면에서 의미 있는 구간이라 부르는 1024~2048에서 50%-FP와 75%-FP 구성은 모든 기준선보다 앞선다.

Llama-8B의 실행 지연을 R-KV 기준으로 정규화해 projection, attention, 압축으로 나눈 분해(Fig. 15)에서는 차이가 다음과 같이 나타난다.

- **projection**: 두 방법에서 절대 시간이 거의 같다.
- **attention**: 혼합 정밀도 저장으로 스텝당 읽는 데이터가 줄어 Gossamer가 더 짧다.
- **압축**: R-KV는 시퀀스 길이에 따라 비용이 커지는 별도 전역 유사도 단계가 필요해, 예산 2048에서 전체 실행 시간의 23%를 차지한다. Gossamer는 모든 예산에서 압축 오버헤드가 2% 미만이다.

그 결과 R-KV 대비 속도 향상은 예산 512에서 1.25배, 2048에서 1.79배다. 예산이 클수록 R-KV의 압축 비용이 커지므로 격차도 벌어진다.

**면적·전력.** 토큰 선택과 양자화를 위해 추가한 모듈은 합성 결과 1.46 mm², 811 mW다. 논문은 이를 기준 시스템 대비 면적 0.68%, 전력 0.65%로 보고한다. Fig. 11에 표시된 전체 면적은 213.74 mm², 전체 전력은 123.97 W다.

## β·병합-양자화 가중치·FP16 비율 스윕과 행동 분포

**β 스윕.** 우선순위의 $\beta$를 Llama-8B·MATH-500에서 예산 512, 768, 1024별로 바꿨다(Fig. 12). $\beta=0$은 중복도만, $\beta=1$은 중요도만 쓰는 정책이다. 모든 예산에서 정확도는 역U자 형태를 보였고 최고점은 $\beta=0.1$이었다.

$\Psi=\beta\omega-(1-\beta)\rho$에 대입하면 $\beta=0.1$일 때 중복도 항의 계수는 $1-\beta=0.9$다. 계수만 보면 중복도 쪽 비중이 크지만, 순위에 실제로 미치는 영향은 두 점수가 토큰 사이에서 얼마나 퍼져 있는지에도 달려 있다. 앞의 조건에서 두 점수는 합이 1이라 평균이 $1/L$로 같다. 그런데 $\rho$는 $-1$과 $1$ 사이인 평균 cosine에 softmax를 취한 값이라 토큰끼리 최대 $e^2$배까지만 차이 난다. 반면 $\omega$는 attention이 몇 토큰에 몰리면 0에 가까운 값부터 1에 가까운 값까지 퍼질 수 있다. 그래서 $\beta=0.1$을 곧 중복도 위주의 순위로 읽기는 어렵다. 결과로는 중요도를 0으로 두는 $\beta=0$보다 정확도가 높았다.

**병합-양자화 가중치 비율.** Fig. 13은 $w_{\text{merge}}$와 $w_{\text{quant}}$의 비율을 스윕한다. 가로축은 가운데 1.0을 기준으로 왼쪽이 $w_{\text{quant}}/w_{\text{merge}}$, 오른쪽이 $w_{\text{merge}}/w_{\text{quant}}$를 1.5까지 키운 값이다. 그림은 왼쪽 구간을 Lean to Quant, 오른쪽 구간을 Lean to Merge로 표시하고, 논문 본문도 왼쪽 값이 양자화 쪽, 오른쪽 값이 병합 쪽으로 결정을 기울인다고 설명한다. 결과는 예산에 따라 다르다.

- **예산 768, 1024**: 비율 1.0에서 정확도가 가장 높다. 저자들은 예산이 충분하면 정보 손실이 가장 작은 행동을 치우침 없이 고르는 편이 낫다고 해석한다.
- **예산 512**: 최고점이 $w_{\text{quant}}/w_{\text{merge}}=1.1$로 이동한다. 저자들은 FP 용량이 부족해 남은 토큰이 대부분 중요할 때 병합을 강제하면 문맥이 왜곡되므로 양자화 쪽 치우침이 필요하다고 설명한다.

![병합-양자화 가중치 비율에 따른 정확도](/assets/img/posts/gossamer-a-utility-driven-architecture-for-const/fig12.png){: w="700" }
_그림 8. 원 논문 Fig. 13. 가로축 가운데 1.0의 왼쪽은 양자화 가중치를 병합 가중치보다, 오른쪽은 병합 가중치를 양자화 가중치보다 키운 비율이다. 범례의 Seq는 본문에서 예산으로 설명되며, 예산 768·1024는 1.0에서, 예산 512는 왼쪽 1.1에서 정확도가 가장 높다._

그런데 식 (4)·(6)에서 가중치는 0 이하인 $(\phi-1)$에 곱해진다. 손실이 있는 후보($\phi<1$)라면, $w_{\text{quant}}/w_{\text{merge}}$를 1보다 크게 둘수록 어느 가중치를 조정했든 병합 대비 양자화의 효용이 상대적으로 낮아진다. 그러므로 $w_{\text{quant}}/w_{\text{merge}}=1.1$을 식 그대로 적용하면 병합보다 양자화를 덜 고르는 쪽으로 작용해, 그림의 Lean to Quant 표시나 논문이 설명하는 양자화 쪽 치우침과 방향이 반대다. 스윕에서 비율을 어떻게 적용했는지가 효용 식과 다르게 정의됐을 수 있으므로, 재현할 때는 비율의 방향을 효용 식에 맞춰 직접 확인해야 한다.

**FP16 배정 비율.** 전체 예산별로 FP16 항목 수를 바꾼 결과(Fig. 14), 정확도는 대체로 FP 항목이 많을수록 오르고 FP 50%~75%에서 최고점을 보였다. 저자들은 직관과 다른 현상 두 가지를 짚는다.

- **FP 128항목으로 고정할 때**: 가장 작은 예산 512가 768과 1024보다 정확도가 높다. 같은 FP 용량에서 총 토큰이 많으면 더 많은 토큰이 공격적 양자화로 밀려나 문맥 표현이 왜곡된다는 설명이다. 저자들은 양자화를 무차별이 아니라 선별적으로 써야 한다는 근거로 든다.
- **예산 1024에서 FP를 768에서 896항목으로 늘릴 때**: 정확도가 조금 떨어진다. 저자들은 적당한 양자화가 문맥 잡음을 거르는 정규화 역할을 한다고 해석한다. 이 해석의 근거는 이 곡선의 하락이며, 별도의 통제 실험으로 확인된 인과는 아니다.

![FP16 KV 항목 수에 따른 정확도](/assets/img/posts/gossamer-a-utility-driven-architecture-for-const/fig14.png){: w="700" }
_그림 9. 원 논문 Fig. 14. 왼쪽부터 예산 512, 768, 1024에서 FP16 항목 수를 바꾼 정확도로, FP 128항목 지점의 예산 간 역전과 예산 1024의 896항목 지점 하락이 위 해석의 근거다._

**행동 분포.** 예산 1024, MATH-500, DS-Llama-8B에서 DAU가 후보 토큰에 배정한 행동 비율은 다음과 같다.

| 행동 | 비율 |
|---|---|
| 축출 | 87.6% |
| 양자화 | 10.1% |
| 병합 | 2.3% |

저자들은 이 분포를 근거로 어느 한 행동이 다른 행동을 대체하지 않는다고 본다. 양자화나 병합을 없애면 그 토큰들이 축출로 넘어가 정보가 버려진다는 주장이다. 이 분석은 행동별 빈도를 센 것이고, 한 행동을 제거한 뒤 정확도를 다시 잰 비교는 아니다. 특히 2.3%를 차지하는 병합이 정확도에 단독으로 얼마나 기여하는지는 이 분포만으로 읽을 수 없다.

## LongBench와 QwQ-32B로 넓힌 정확도 검증

LongBench 평가는 두 버전을 서로 다른 모델과 예산으로 진행했다. v2는 DS-Llama-8B로 예산 2048에서 short·medium 길이 범주를 대상으로, v1은 Llama-3.1-8B-Instruct로 예산 1024에서 평가했다.

| 방법 | v2 Acc. | v2 Short | v2 Medium | v1 Qasp | v1 MF-en | v1 Musiq |
|---|---|---|---|---|---|---|
| FullKV | 30.8% | 36.1% | 26.3% | 45.31 | 54.97 | 31.68 |
| KIVI | - | - | - | 36.50 | 42.51 | 25.52 |
| Quest | 27.3% | 30.2% | 24.9% | 40.22 | 48.62 | 26.78 |
| Cake | 29.2% | 33.6% | 25.6% | 44.95 | 52.48 | 30.82 |
| Gossamer | 30.4% | 35.8% | 25.9% | 45.19 | 55.24 | 30.21 |

v2 전체 정확도에서 Gossamer는 FullKV의 30.8%에서 30.4%로 0.4%p 낮고, 압축 기준선인 Quest(27.3%)와 Cake(29.2%)보다는 높다. v1에서는 열마다 순위가 다르다. MF-en에서는 55.24로 FullKV의 54.97보다 높다. Qasp에서는 45.19로 FullKV(45.31)보다 조금 낮고 Cake(44.95)보다 조금 높다. Musiq에서는 30.21로 FullKV(31.68)와 Cake(30.82)보다 모두 낮다. 논문은 Gossamer가 KIVI·Quest·Cake를 일관되게 큰 차이로 앞선다고 서술하지만, Musiq 열은 이 서술과 맞지 않고 Qasp에서도 Cake와의 차이는 작다.

LongBench 평가에는 모두 GSM8K로 만든 양자화 코드북을 그대로 썼다. 저자들은 이를 근거로 코드북이 도메인을 바꿔도 zero-shot으로 전이되며, 과제별 재프로파일링이 필요 없다고 주장한다. 그러나 Table I에는 GSM8K 코드북을 쓴 결과만 있으므로, 과제별로 다시 만든 코드북과의 정확도 차이는 이 표로 판단할 수 없다.

더 큰 추론 모델 QwQ-32B에서는 GPQA Diamond와 MATH-500을 평가했다(Fig. 16). 논문은 Gossamer가 거의 모든 예산에서 SnapKV와 R-KV를 앞섰고, 차이는 작은 예산에서 가장 컸다고 보고한다.

- **MATH-500, 예산 256**: Gossamer는 55.0%로, 논문 설명으로는 R-KV의 약 두 배이고 SnapKV보다 훨씬 높다.
- **GPQA Diamond**: 논문은 낮은 예산에서도 비슷한 격차가 나타난다고 서술한다. 그림에서는 예산 256에서 Gossamer가 앞서지만, 512에서는 R-KV와 겹치고 768에서는 R-KV가 조금 높다.
- **큰 예산**: 논문은 모든 방법이 FullKV 쪽으로 다가가고, Gossamer가 두 벤치마크에서 R-KV와 같거나 높은 수준을 유지한다고 쓴다.

![QwQ-32B의 GPQA Diamond·MATH-500 정확도](/assets/img/posts/gossamer-a-utility-driven-architecture-for-const/fig16.png){: w="700" }
_그림 10. 원 논문 Fig. 16. QwQ-32B에서 왼쪽은 GPQA Diamond, 오른쪽은 MATH-500 정확도다. 작은 예산 구간의 격차가 더 큰 모델에서도 유지되는지 보는 그림이다._

## 처리량 기준선과 정확도 기준선이 다른 실험 구성

처리량 비교에서 Gossamer가 앞선 Oaken(5.5×)과 Ecco(4.9×)는 Fig. 8의 추론 정확도 비교에 들어 있지 않다. 정확도 비교 대상은 SnapKV·R-KV·FullKV이고, Table I의 압축 기준선은 KIVI·Quest·Cake다. 따라서 4비트 근처 양자화 방식 대비 처리량 이득이 같은 메모리에서 얼마의 정확도를 대가로 얻은 것인지는 논문에 제시된 그림·표만으로 짝지을 수 없다.

예산의 의미도 실험마다 다르다.

- **Fig. 8**: 75% FP·25% 양자화 구성을 메모리 등가 논리 예산으로 환산해 그렸다.
- **성능 평가**: 50% FP와 75% FP 두 구성을 썼다.
- **Fig. 14**: 전체 예산 안의 FP16 항목 수를 가로축으로 둔다.

메모리 등가 환산의 구체식은 본문에서 확인되지 않는다. 그래서 서로 다른 그림의 같은 예산값을 같은 메모리 사용량으로 읽으면 안 된다.

정확도 실험의 체크포인트는 HuggingFace Transformers로 불러왔다. 반면 하드웨어 경로는 Algorithm 1과 III-C1의 정확한 계산을 일부 근사한다. top-k 이웃 표와 그 지연 갱신, 원형 버퍼 기반 중요도가 그런 부분이다. 정확도 수치가 이 근사를 그대로 모사한 결과인지는 본문에서 확인되지 않는다.

LongBench처럼 긴 문맥 과제에도 KV 예산을 적용했다. 그러나 방법 설명은 디코드 스텝마다 후보 하나를 처리하는 흐름이다. 입력을 prefill할 때 예산을 맞추는 절차는 본문에서 확인되지 않는다.
