---
title: "Denoising Token Prediction in Masked Autoregressive Models"
seo_title: "De-MAR 논문 리뷰: 마스크 자기회귀에 디노이징 더하기"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/denoising-token-prediction-in-masked-autoregress/
categories:
  - AI
  - Paper Review
tags: [paper-review, autoregressive, diffusion, image-generation, masked-modeling]
description: "연속값 토큰 MAR 위에 학습 입력 잡음 주입·디노이징 헤드와 전체 조건 토큰을 교차 어텐션하는 Transformer 디퓨전 헤드를 더한 De-MAR를 식 (1)~(10)과 ImageNet·MS-COCO 결과 중심으로 정리한다."
related: [ddpm, dit, pixart-alpha, vqgan, autoregressive-model-beats-diffusion-llama-for-s, visual-autoregressive-modeling, maskgit-masked-generative-image-transformer]
paper:
  authors: "Ting Yao, Yehao Li, Yingwei Pan, Zhaofan Qiu, Tao Mei"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["HiDream.ai"]
  notable_authors: ["Tao Mei"]
---

De-MAR(token Denoising in Masked Autoregressive models)는 연속값 토큰을 쓰는 마스크 자기회귀(masked autoregressive, MAR) 이미지 생성기에서 토큰 예측의 두 부분을 확산(diffusion) 절차로 다시 설계한다. 첫째, 학습 때 마스크되지 않은 정답 토큰에 DDPM식 잡음을 섞어 MAR Transformer에 넣고, 이 잡음을 걷어내는 디노이징 헤드(denoising head)를 새로 붙인다. 추론 때는 이 헤드가 이전 단계에서 예측한 토큰을 단계마다 다시 다듬는다. 둘째, masked 토큰을 샘플링하던 MAR의 MLP 디퓨전 헤드(diffusion head)를 Transformer 디퓨전 헤드로 바꾼다. 새 헤드는 모든 위치의 조건 토큰을 교차 어텐션(cross-attention)으로 참조한다. 논문은 ImageNet 256×256 클래스 조건 생성에서 FID 1.47(De-MAR-H, classifier-free guidance(CFG) 사용), MS-COCO 256×256 텍스트 조건 생성에서 FID 5.27을 보고한다.

## MAR에 남은 두 문제: 학습–추론 입력 불일치와 위치별 조건

논문은 자기회귀 모델을 시각 생성에 옮길 때 생기는 난점 두 가지를 먼저 짚는다.

- **예측 순서.** 시각 콘텐츠를 예측하는 과정은 본래 순차적인 언어를 생성하는 과정과 달라야 한다. 논문은 대부분의 자기회귀 모델이 고정된 래스터 순서(raster order)로 단방향 예측을 하는 점을 차선의 선택으로 본다.
- **벡터 양자화.** 이산 토큰을 만들기 위한 벡터 양자화(vector quantization)가 큰 정보 손실을 낳을 수 있다.

[VQ-VAE](/posts/neural-discrete-representation-learning/)·[VQGAN](/posts/vqgan/)·[Parti](/posts/scaling-autoregressive-models-for-content-rich-t/) 같은 초기 시도는 이미지를 이산 토큰으로 바꾼 뒤 자기회귀 모델로 생성했다. [LlamaGen](/posts/autoregressive-model-beats-diffusion-llama-for-s/)은 Llama 구조를 자기회귀 모델로 가져왔다. [VAR](/posts/visual-autoregressive-modeling/)는 coarse-to-fine 방식으로 여러 스케일의 토큰 맵을 차례로 만드는 next-scale prediction을 택했다.

MAR("Autoregressive Image Generation without Vector Quantization", 2024)는 이와 다른 방식을 쓴다. 마스크되지 않은 토큰(unmasked token)끼리 서로를 보고, 마스크된 토큰(masked token)도 unmasked 토큰 전체를 본다. 그래서 한 단계에 여러 토큰을 동시에 예측할 수 있다. 각 masked 토큰의 연속값 분포는 MLP 디퓨전 헤드가 모델링하므로 양자화가 필요 없다. De-MAR는 이 MAR 위에서 출발한다.

De-MAR가 문제로 삼는 지점은 MAR 안에 남은 두 가지다.

1. **학습–추론 입력 불일치.** 학습 때 MAR Transformer의 unmasked 입력은 정답 토큰이다. 추론 때는 정답이 없으므로 앞 단계에서 예측한, 오차가 섞인 토큰이 그 자리에 들어간다.
2. **디퓨전 헤드의 조건 범위.** MAR Transformer의 출력 $z_i$에는 이미 다른 토큰의 문맥이 섞여 있다. 그런데 MLP 디퓨전 헤드는 역확산을 수행하는 동안 자기 위치의 $z_i$ 하나만 조건으로 받는다. 논문은 이 구조가 unmasked·masked 토큰 사이의 상호의존성을 충분히 활용하지 못한다고 본다.

첫 번째 문제에는 학습 입력의 잡음 주입과 디노이징 헤드가 대응하고, 두 번째 문제에는 Transformer 디퓨전 헤드가 대응한다. 관련 연구 절은 확산 모델의 반복 디노이징이 생성 비용을 키운다고 지적한다. De-MAR는 자기회귀 방식의 예측 속도 이점을 유지하면서 확산 원리로 품질을 높이는 것을 목표로 한다.

## 잡음 섞인 unmasked 토큰과 [MASK]를 함께 받는 MAR Transformer

이미지 $I \in \mathbb{R}^{H\times W\times 3}$는 MAR가 제공한 사전학습 VAE를 거쳐 잠재 표현 $I' \in \mathbb{R}^{h\times w\times d}$가 된다. 이를 펼친 $N = h\cdot w$개의 시각 토큰 $X$가 모델의 처리 단위이고, 토큰 하나는 $d$차원 연속 벡터다. ImageNet 실험은 MAR의 KL-16 토크나이저를 쓴다.

학습 한 스텝의 입력은 다음 순서로 만들어진다.

1. $[0, 1]$ 범위의 사전 정의 분포 $p(r)$에서 마스킹 비율 $r$을 뽑는다. $\lceil r\cdot N\rceil$개 위치를 무작위로 골라 `[MASK]` 토큰으로 바꾼다.
2. 남은 unmasked 토큰 $x_u$에는 [DDPM](/posts/ddpm/)과 같은 방식으로 가우시안 잡음을 섞는다. 식은 $\tilde x_u^t = \sqrt{\bar a_t}\,x_u + \sqrt{1-\bar a_t}\,\varepsilon_t$, $\varepsilon_t \sim \mathcal{N}(0, I)$다. 잡음 스케줄 상수 $\bar a_t$가 1에 가까울수록 원래 토큰에, 0에 가까울수록 잡음에 가깝다.
3. 이 시퀀스와 문맥 토큰 $X'$를 함께 MAR Transformer에 넣는다. 문맥 토큰은 클래스 조건이면 클래스 토큰, 텍스트 조건이면 텍스트 토큰이다.

MAR Transformer는 $\tilde M$개 블록으로 이루어진다. 각 블록은 정규화를 서브층 앞에 두는 pre-norm 잔차 구조다. 식 (1)의 위첨자 $i$는 토큰 위치가 아니라 블록 번호다.

$$
\begin{aligned}
\tilde{z}^i &= z^i + \mathbf{SelfAttn}(\mathbf{norm}(z^i)), \\
z^{i+1} &= \tilde{z}^i + \mathbf{FFN}(\mathbf{norm}(\tilde{z}^i)),
\end{aligned}
\tag{1}
$$

논문은 이 블록 스택이 토큰 사이의 양방향 관계를 모델링한다고 설명한다. 첫 블록 입력은 $z^0 = WX'$이고, $W$는 입력 시퀀스를 Transformer 차원으로 옮기는 파라미터다. 같은 절에서 $X'$는 문맥 토큰의 기호이기도 한데, 바로 앞 문장은 마스크·잡음 처리된 시퀀스와 문맥 토큰을 함께 넣는다고 쓴다. 따라서 $z^0$는 둘을 합친 입력의 사영으로 읽힌다. 마지막 블록 출력 $z = z^{\tilde M}$이 조건 토큰(conditional token)이다. 조건 토큰은 위치마다 하나씩 $z = [z_i]_{i=0}^{N-1}$로 두 헤드에 전달된다.

뒤의 식에서 자주 쓰는 기호를 정리하면 다음과 같다.

| 기호 | 의미 | 쓰이는 식 |
|---|---|---|
| $x_i \in \mathbb{R}^d$ | 위치 $i$의 잡음 없는 정답 토큰 | (3), (5), (7) |
| $x'_i$ | 보정 대상 unmasked 토큰. 학습 때는 위의 잡음 섞인 정답 토큰, 추론 때는 이전 단계 예측 토큰 | (2), (4), (5) |
| $z_i$ | MAR Transformer가 위치 $i$에 내놓은 조건 토큰 | (2), (4), (8), (9) |
| $N^u$ | unmasked 토큰 수 | (3), (6) |
| $\tilde M$, $\hat M$ | MAR Transformer 블록 수, 디퓨전 헤드 블록 수 | — |

같은 문자가 여러 뜻으로 쓰이는 경우도 있다.

- $y_i$: 식 (2)에서는 보정된 토큰이고, 식 (9)에서는 디퓨전 헤드 블록의 중간값이다.
- $\alpha, \beta$: 식 (9)의 변조 계수이면서, MS-COCO 학습에서 마스킹 비율을 뽑는 Beta 분포의 파라미터($\alpha=3$, $\beta=1$)이기도 하다.
- $\sigma$: 식 (2)·(4)·(8)에서는 SiLU 활성화다. 식 (10)의 $\sigma_t$는 시간 단계 $t$의 잡음 크기다.

![De-MAR 전체 구조와 MAR Transformer, 디노이징 헤드, 디퓨전 헤드의 세부 구조](/assets/img/posts/denoising-token-prediction-in-masked-autoregress/figure2.png){: w="800" }
_그림 1. 원문 Figure 2. (a) VAE 인코딩부터 마스크·잡음 주입, 두 헤드, VAE 디코딩까지의 흐름. (b) 식 (1)의 MAR Transformer 블록, (c) 식 (2)·(4)의 디노이징 헤드 두 분기, (d) 식 (8)·(9)의 디퓨전 헤드 블록._

## 디노이징 헤드: 보정 분기가 고치고 평가 분기가 섞을 비율을 정한다

학습 입력에 잡음을 넣는 이유는 첫 번째 문제에 있다. 추론 때 MAR Transformer가 받는 unmasked 토큰은 이전 단계의 예측값이라 오차를 품고 있다. 그래서 학습 때도 정답 토큰에 잡음을 섞어 이 상황을 흉내 낸다. 잡음 섞인 토큰을 정답 쪽으로 되돌리는 장치가 디노이징 헤드이며, 두 개의 병렬 분기로 이루어진다.

보정 분기(token refinement branch)는 $x'_i$와 같은 위치의 조건 토큰 $z_i$를 채널 방향으로 이어 붙여 2층 MLP에 넣는다.

$$
\begin{aligned}
o_i^r &= \sigma([{x'}_i, z_i] W_1^r + b_1^r), \\
y_i &= o_i^r W_2^r + b_2^r + {x'}_i,
\end{aligned}
\tag{2}
$$

$\sigma$는 SiLU, $[\cdot]$은 채널 방향 연결이며, 행벡터에 가중치를 오른쪽에서 곱하는 표기다. $z_i$는 Transformer 은닉 차원을 가지므로 첫 층의 입력 폭은 $d$와 그 은닉 차원의 합이다. 출력이 $x'_i$에 더해지므로 둘째 층 출력은 $d$차원이다.

논문은 마지막 항 $+x'_i$의 목적을 따로 설명하지 않는다. 식의 형태만 보면 MLP 출력 $o_i^r W_2^r + b_2^r$은 $x'_i$에 더해지는 보정량으로 읽힌다. 보정이 거의 필요 없는 입력이라면 이 출력이 0에 가까운 것만으로 입력이 보존되는 구조로 해석할 수 있다.

학습 목표는 잡음을 넣기 전 정답 토큰 $x_i$와의 제곱 오차다.

$$
loss_r = \frac{1}{N^u} \sum_{i=0}^{N^u} \left\| y_i - x_i \right\|^2,
\tag{3}
$$

합의 범위는 $i=0$부터 $N^u$까지로 적혀 있다. unmasked 토큰이 $N^u$개이므로, 구현에서는 unmasked 위치 집합에 대한 평균으로 해석하는 것이 정의와 맞는다.

평가 분기(token assessment branch)는 $x'_i$, $y_i$, $z_i$를 모두 받아 두 토큰 각각의 품질 점수를 낸다.

$$
\begin{aligned}
o_i^a &= \sigma([{x'}_i, y_i, z_i] W_1^a + b_1^a), \\
s_i &= o_i^a W_2^a + b_2^a, \\
s_i^{x'}, s_i^y &= \mathbf{split}(s_i),
\end{aligned}
\tag{4}
$$

$s_i$를 채널 방향으로 나눈 $s_i^{x'}$와 $s_i^y$는 각각 $x'_i$와 $y_i$의 추정 점수다. 아래 식 (6)에서 각 점수가 스칼라 목표와 비교되므로 $s_i$는 2차원 출력이다. 목표 점수는 각 토큰과 정답 토큰의 코사인 유사도이고, 손실은 추정치와 목표 사이의 L1 차이다.

$$
\begin{aligned}
\tilde{s}_i^{x'} &= \mathbf{Similarity}(x'_i, x_i), \\
\tilde{s}_i^y &= \mathbf{Similarity}(y_i, x_i),
\end{aligned}
\tag{5}
$$

$$
loss_a = \frac{1}{N^u} \sum_{i=0}^{N^u} abs(s_i^{x'} - \tilde{s}_i^{x'}) + abs(s_i^y - \tilde{s}_i^y).
\tag{6}
$$

추론 때는 각 점수를 두 점수의 합으로 나눠 융합 가중치를 만들고, 이 가중치로 입력 토큰과 보정 토큰을 선형 결합해 최종 unmasked 토큰을 얻는다. 이 설명을 식으로 풀어쓰면 다음과 같다.

$$
\hat x_i = \frac{s_i^{x'}}{s_i^{x'} + s_i^{y}}\, x'_i + \frac{s_i^{y}}{s_i^{x'} + s_i^{y}}\, y_i
$$

보정 분기만 있다면 $y_i$를 항상 채택해야 한다. 평가 분기가 있으면 보정이 토큰을 오히려 나쁘게 만드는 위치에서 원래 토큰 쪽 가중치를 키울 수 있다. 논문은 평가 분기의 역할을 보정의 정도를 적응적으로 조절하는 것으로 설명한다.

식 (2)~(6)과 융합 규칙을 계산 순서대로 옮기면 다음 의사코드가 된다.

```python
# 의사코드. 행 하나가 unmasked 위치 하나다.
# x_in : (N_u, d)  보정할 토큰 x'_i (학습: 잡음 섞인 정답 토큰, 추론: 이전 단계 예측 토큰)
# z_u  : (N_u, D)  같은 위치의 조건 토큰 z_i, D = MAR Transformer 은닉 차원
# x_gt : (N_u, d)  잡음 주입 전 정답 토큰 x_i (학습 때만)

def refine(x_in, z_u):                                    # 식 (2)
    h = silu(concat([x_in, z_u], axis=-1) @ W1_r + b1_r)
    return h @ W2_r + b2_r + x_in                         # (N_u, d), 잔차 연결

def assess(x_in, y, z_u):                                 # 식 (4)
    h = silu(concat([x_in, y, z_u], axis=-1) @ W1_a + b1_a)
    s = h @ W2_a + b2_a                                   # (N_u, 2)
    return s[:, 0], s[:, 1]                               # s^{x'}, s^y

def denoising_head_losses(x_in, z_u, x_gt):
    y = refine(x_in, z_u)
    loss_r = mean(sum_sq(y - x_gt, axis=-1))              # 식 (3), unmasked 위치 평균
    s_x, s_y = assess(x_in, y, z_u)
    g_x = cosine(x_in, x_gt)                              # 식 (5) 목표 점수
    g_y = cosine(y, x_gt)
    loss_a = mean(abs(s_x - g_x) + abs(s_y - g_y))        # 식 (6)
    return loss_r, loss_a

def fuse(x_in, z_u):                                      # 추론 시 점수 기반 융합
    y = refine(x_in, z_u)
    s_x, s_y = assess(x_in, y, z_u)
    w_x = s_x / (s_x + s_y)                               # 합이 0 근처면 불안정
    w_y = s_y / (s_x + s_y)
    return w_x[:, None] * x_in + w_y[:, None] * y
```

구현할 때 식만으로는 정해지지 않는 지점이 있다.

- **점수 범위.** 목표 점수는 코사인 유사도라 $[-1, 1]$ 범위에 있다. 반면 식 (4)의 출력은 범위 제한이 없는 선형층이다. 두 점수의 합이 0에 가깝거나 음수이면 융합 가중치가 $[0, 1]$을 벗어나거나 발산하므로, 이 경우의 처리를 따로 정해야 한다.
- **기울기 경로.** 식 (4)의 입력 $y_i$와 식 (5)의 목표 $\tilde s_i^y$는 모두 보정 분기 출력에 의존한다. $loss_a$의 기울기를 보정 분기까지 흘릴지, 목표 점수를 상수로 취급할지는 식 (3)~(6)으로 정해지지 않는다.
- **잡음 단계 정보.** 식 (2)와 (4)에는 잡음 단계 $t$가 입력으로 들어가지 않는다. 헤드는 $x'_i$와 $z_i$만 보고 보정량과 신뢰도를 추정한다. 또 추론 때 들어오는 것은 주입된 가우시안 잡음이 아니라 예측 오차가 섞인 토큰인데, 가우시안 잡음 주입이 실제 예측 오차를 얼마나 닮았는지는 본문이 따로 분석하지 않는다.
- **빈 unmasked 집합.** $\lceil r\cdot N\rceil$ 정의상 $r > (N-1)/N$이면 모든 위치가 마스크되어 $N^u = 0$이 되고, 식 (3)·(6)의 $1/N^u$가 정의되지 않는다. ImageNet 설정은 $r$을 $[0.7, 1.0]$에서, MS-COCO 설정은 Beta($\alpha=3$, $\beta=1$)에서 뽑는다. 두 설정 모두 1에 가까운 $r$이 나올 수 있으므로 빈 집합 처리가 필요하다.

## 토큰 하나의 역확산이 N개 조건 토큰 전체를 교차 어텐션으로 본다

MAR의 디퓨전 헤드는 고정된 마르코프 체인(Markov chain)의 역과정을 학습하는 MLP다. 이 헤드는 위치 $i$의 토큰 분포를 그 위치의 조건 토큰 $z_i$ 하나로만 조건화했다. De-MAR의 디퓨전 헤드도 표준 디노이징 목표로 학습하지만, 조건을 $N$개 조건 토큰 전체로 넓힌다. 위치 $i$에서 예측할 정답 토큰을 $x_i \in \mathbb{R}^d$라 하면 목표는 다음과 같다.

$$
\mathcal{L}(z, x_i) = \mathbb{E}_{\varepsilon, t} \left[ \left\| \varepsilon - \varepsilon_\theta(x_i^t \mid t, z) \right\|^2 \right],
\tag{7}
$$

$\varepsilon \in \mathbb{R}^d$는 $\mathcal{N}(0, I)$에서 뽑은 잡음이고 $t$는 잡음 스케줄의 시간 단계다. 오염된 벡터는 $x_i^t = \sqrt{\bar a_t}\,x_i + \sqrt{1-\bar a_t}\,\varepsilon$로, unmasked 토큰에 잡음을 넣는 식과 같은 형태다. $\varepsilon_\theta$는 파라미터 $\theta$를 가진 디퓨전 헤드의 잡음 추정기다. 논문이 MAR와의 차이로 드는 것은 조건 인자다. 헤드가 $z_i$만 받던 자리에 $z = [z_i]_{i=0}^{N-1}$ 전체가 들어간다.

헤드는 $\hat M$개의 Transformer 블록으로 이루어지며, $\hat M$은 De-MAR-B/L/H에서 각각 4/6/9다. 각 블록은 교차 어텐션, 피드포워드, 적응 정규화(adaptive normalization) 층을 가진다. [PixArt-α](/posts/pixart-alpha/) 연구가 지적했듯이 적응 정규화의 선형 사영은 파라미터에서 큰 비중을 차지한다. De-MAR는 이 층의 파라미터를 모든 블록이 공유하게 해 헤드 크기를 줄인다. 공유 적응 정규화는 위치 $i$의 조건 토큰 $z_i$에 시간 임베딩 $te$를 더해 문맥 벡터 $c_i$를 만든다.

$$
\begin{aligned}
\hat{c}_i &= z_i + te, \\
c_i &= W_c \sigma(\hat{c}_i) + b_c,
\end{aligned}
\tag{8}
$$

MAR 디퓨전 헤드가 쓰던 위치별 조건 $z_i$는 이 경로로 남는다. 덧셈이 성립하려면 $te$는 $z_i$와 같은 차원이어야 한다. $j$번째 블록은 이 $c_i$와 조건 토큰 전체 $z$를 받아 잡음 벡터 $x_{i,j}$를 갱신한다. 첫 블록 입력은 $x_{i,0} = x_i^t$다.

$$
\begin{aligned}
z^n &= \mathbf{norm}(z), \\
\tilde{c}_i &= \mathbf{scale} \cdot c_i + \mathbf{shift}, \\
\alpha_1, \beta_1, \alpha_2, \beta_2 &= \mathbf{split}(\tilde{c}_i), \\
y_i^a &= \mathbf{CrossAttn}(\alpha_1 \cdot \mathbf{norm}(x_{i,j}), z^n, z^n), \\
y_i &= x_{i,j} + \tanh(\beta_1) \cdot \mathbf{norm}(y_i^a), \\
y_i^f &= \mathbf{FFN}(\alpha_2 \cdot \mathbf{norm}(y_i)), \\
x_{i,j+1} &= y_i + \tanh(\beta_2) \cdot \mathbf{norm}(y_i^f),
\end{aligned}
\tag{9}
$$

각 줄은 다음 역할을 한다.

- **키·값.** $z^n = \mathbf{norm}(z)$가 교차 어텐션의 키와 값이고, 쿼리는 위치 $i$의 잡음 벡터 하나뿐이다. 따라서 각 masked 토큰은 역확산의 매 스텝마다 $N$개 조건 토큰 전체에 어텐션한다. 이 경로가 논문이 말하는 전체 토큰 간 상호의존성의 통로다.
- **변조 계수.** $c_i$는 모든 블록에서 같다. 블록마다 다른 변조를 주려면 $\mathbf{scale}$·$\mathbf{shift}$가 블록별 파라미터여야 하는데, 식 (9)에는 블록 첨자가 없어 이 점은 식만으로 정해지지 않는다.
- **게이트.** $\alpha_1$과 $\alpha_2$는 정규화된 입력에 곱하는 계수다. $\tanh(\beta_1)$과 $\tanh(\beta_2)$는 잔차 가지의 기여를 $(-1, 1)$ 범위로 제한하는 게이트다. 서브층 출력에도 한 번 더 $\mathbf{norm}$을 건 뒤 게이트를 곱한다.

구현 쪽에서는 식 (9)로부터 두 가지가 따라 나온다.

- **키·값 재사용.** 키·값 쪽 입력 $z^n$은 $t$와 $x_{i,j}$에 의존하지 않는다. 한 자기회귀 단계 안에서는 $z$가 고정되므로 역확산 스텝 사이에 이 부분을 다시 계산할 필요가 없다.
- **헤드의 작업 폭.** $x_{i,0} = x_i^t \in \mathbb{R}^d$의 정규화 값에 $\alpha_1$을 곱하므로, 별도 입력 사영이 없다면 헤드의 작업 폭은 $d$가 된다. 마지막 블록 출력에서 $\varepsilon \in \mathbb{R}^d$를 내는 출력 층도 필요하다. 3.4절의 식은 입력·출력 사영과 헤드 내부 폭을 적지 않으므로 구현할 때 확인해야 한다.

추론은 $x_i^T \sim \mathcal{N}(0, I)$에서 출발해 다음 갱신을 $t = T$부터 반복한다.

$$
x_i^{t-1} = \frac{1}{\sqrt{a_t}} \left( x_i^t - \frac{1 - a_t}{\sqrt{1 - \bar{a}_t}} \varepsilon_\theta(x_i^t \mid t, z) \right) + \sigma_t \delta,
\tag{10}
$$

$a_t$와 $\bar a_t$는 잡음 스케줄 상수, $\sigma_t$는 $t$단계의 잡음 크기, $\delta \sim \mathcal{N}(0, I)$다. 괄호 안에서는 식 (7)로 학습한 $\varepsilon_\theta$가 추정한 잡음 성분을 빼고, 그 결과를 $1/\sqrt{a_t}$로 다시 스케일한다. 마지막 항 $\sigma_t\delta$는 새 잡음을 더해 샘플링을 확률적으로 유지한다. 조건 $z$는 이 반복 내내 같은 값이다.

## 다음 토큰 집합 예측 루프에서 두 헤드의 실행 순서

추론은 모든 위치가 `[MASK]`인 상태에서 시작해, 마스킹 비율을 1.0에서 0으로 줄여 가며 단계마다 토큰 집합을 채운다. ImageNet 설정에서는 이 비율을 cosine 스케줄로 줄인다. 논문은 이 방식을 next set-of-tokens prediction이라 부른다.

한 단계 안에서 디퓨전 헤드는 MAR Transformer 출력을 조건으로 masked 토큰을 예측하고, 디노이징 헤드는 이전 단계에서 예측한 토큰을 다듬는다. 두 헤드가 같은 $z$를 쓰는 순서로 적으면 다음과 같다.

```text
입력: 문맥 토큰 X' (클래스 또는 텍스트), 단계 수 K
x[1..N] ← [MASK],  P ← ∅                         # P: 이미 예측한 위치
for k = 1 .. K:
    z ← MAR_Transformer(x, X')                     # 식 (1), z = [z_i]
    if P ≠ ∅:
        x[P] ← fuse(x[P], z[P])                    # 디노이징 헤드: 식 (2), (4) + 점수 융합
    S ← 이번 단계에 채울 masked 위치                # 개수는 마스킹 비율 스케줄이 정함
    for i in S:
        x_i ~ N(0, I)
        for t = T .. 1:
            x_i ← 식 (10)의 갱신, ε_θ(x_i | t, z)   # z는 이 반복 동안 고정
    P ← P ∪ S
이미지 ← VAE_Decoder(x)
```

첫 단계에는 예측된 토큰이 없으므로 디노이징 헤드가 할 일이 없다. 위 순서를 따르면 마지막 단계에 채운 토큰은 뒤에 단계가 없어 보정을 거치지 않는다.

몇 가지는 논문의 서술만으로 정해지지 않는다.

- 보정한 토큰을 다음 단계 입력으로 덮어쓸지
- 같은 단계에서 보정한 뒤 Transformer를 다시 돌릴지
- 어느 위치를 먼저 채울지

논문이 예측 토큰을 점진적으로(progressively) 다듬는다고 표현하는 점은 단계마다 덮어쓰는 위 배치와 맞는다.

## ImageNet 256×256 클래스 조건 생성: 같은 규모의 MAR보다 낮은 FID

ImageNet 실험은 1,000개 클래스, 학습 이미지 1,281,167장을 256×256 해상도로 쓴다. 모델 규모는 MAR-B/L/H 구성을 따라 세 가지다. MAR Transformer 블록 수는 24/32/40, 디퓨전 헤드 블록 수는 4/6/9다.

| 모델 | #Layers | Hidden size | MLP size | #Heads | #Params |
|---|---:|---:|---:|---:|---:|
| De-MAR-B | 24 | 768 | 3,072 | 12 | 227M |
| De-MAR-L | 32 | 1,024 | 4,096 | 16 | 524M |
| De-MAR-H | 40 | 1,280 | 5,120 | 16 | 995M |

모든 실험은 80GB A100 32장에서 학습했다. ImageNet 설정은 다음과 같다.

- 마스킹 비율: MAR를 따라 $[0.7, 1.0]$에서 무작위로 뽑는다.
- 최적화: AdamW, 학습률 8e-4, weight decay 0.02, 배치 크기 2,048.
- 평가: 주 지표는 FID이고 IS와 Precision/Recall을 보조로 쓴다. 측정은 MAR와 같게 ADM의 TensorFlow 스크립트로 한다.

Table 2에서 MAR 계열과 대표 비교 대상의 행만 옮기면 다음과 같다.

| 모델 | #Para. | FID ↓ (w/o CFG) | IS ↑ (w/o CFG) | Prec. ↑ (w/o CFG) | Rec. ↑ (w/o CFG) | FID ↓ (w/ CFG) | IS ↑ (w/ CFG) | Prec. ↑ (w/ CFG) | Rec. ↑ (w/ CFG) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| StyleGan-XL | 166M | 2.30 | 265.1 | 0.78 | 0.53 | - | - | - | - |
| DiT-XL/2 | 675M | 9.62 | 121.5 | 0.67 | 0.67 | 2.27 | 278.2 | 0.83 | 0.57 |
| LlamaGen-XXL | 1.4B | 14.65 | 86.3 | 0.63 | 0.68 | 2.34 | 253.9 | 0.80 | 0.59 |
| MAR-B | 208M | 3.48 | 192.4 | 0.78 | 0.58 | 2.31 | 281.7 | 0.82 | 0.57 |
| MAR-L | 479M | 2.60 | 221.4 | 0.79 | 0.60 | 1.78 | 296.0 | 0.81 | 0.60 |
| MAR-H | 943M | 2.35 | 227.8 | 0.79 | 0.62 | 1.55 | 303.7 | 0.81 | 0.62 |
| De-MAR-B | 227M | 3.14 | 200.3 | 0.78 | 0.59 | 2.04 | 283.5 | 0.82 | 0.59 |
| De-MAR-L | 524M | 2.48 | 226.9 | 0.80 | 0.60 | 1.66 | 300.5 | 0.82 | 0.60 |
| De-MAR-H | 995M | 2.19 | 228.1 | 0.80 | 0.63 | 1.47 | 305.8 | 0.83 | 0.62 |

세 규모 모두 De-MAR는 같은 단계의 MAR보다 FID가 낮다. CFG를 쓰지 않으면 3.48→3.14, 2.60→2.48, 2.35→2.19이고, CFG를 쓰면 2.31→2.04, 1.78→1.66, 1.55→1.47이다. 그 대신 파라미터 수도 208M→227M, 479M→524M, 943M→995M로 늘었다. 논문은 base 규모에서 MAR-B 2.31이 De-MAR-B 2.04로 0.27 낮아진 것을 대표 수치로 든다.

이 개선 폭은 모델을 한 단계 키우는 효과보다 작다. CFG 설정에서 MAR-L(479M)의 1.78은 De-MAR-B의 2.04보다 낮고, MAR-H(943M)의 1.55도 De-MAR-L(524M)의 1.66보다 낮다. 다른 계열과 비교하면 De-MAR-B(227M)의 2.04는 DiT-XL/2(675M)의 2.27보다 낮다. De-MAR 안에서 규모를 키우면 FID가 2.04→1.66→1.47로 내려가며, 논문은 이를 언어 모델, LlamaGen, MAR에서 관찰된 확장성과 같은 방향의 결과로 해석한다.

논문의 우위 주장에는 "비슷한 크기에서", "대부분의 지표에서"라는 조건이 붙어 있다. 조건 밖의 반례는 다음과 같다.

- CFG 없는 FID: StyleGan-XL(166M)의 2.30이 De-MAR-B의 3.14와 De-MAR-L의 2.48보다 낮다.
- Precision 최고값: CFG 없이 BigGAN의 0.89, CFG를 쓰면 LDM-4의 0.87이다.
- CFG 없는 IS 최고값: VQGAN-re(1.4B)의 280.3이다.

CFG에 대해 저자들은 확산·AR 모델 대부분에서 CFG가 FID, IS, Precision을 개선하지만 Recall은 대체로 떨어진다고 관찰하고, CFG가 다양성을 희생할 수 있다고 추측한다. 표에서 DiT-XL/2의 Recall은 0.67에서 0.57로 내려가고, De-MAR 세 규모는 0.59→0.59, 0.60→0.60, 0.63→0.62다.

## Table 4: 디퓨전 헤드 교체가 디노이징 헤드 추가보다 FID를 더 낮춘다

Table 4는 De-MAR-B 규모에서 두 헤드를 하나씩 켜고 끈 결과다. 각 행의 구성은 다음과 같다.

- 첫 행: MLP 디퓨전 헤드를 쓰는 일반 MAR.
- Diff. Head: Transformer 디퓨전 헤드로 교체한 구성.
- De. Head: MAR Transformer의 unmasked 입력에 잡음을 넣고 디노이징 헤드를 더한 구성.

| Diff. Head | De. Head | FID ↓ | IS ↑ | Precision ↑ | Recall ↑ |
|:---:|:---:|---:|---:|---:|---:|
| | | 2.31 | 281.7 | 0.82 | 0.57 |
| ✓ | | 2.10 | 283.1 | 0.82 | 0.58 |
| | ✓ | 2.22 | 282.4 | 0.82 | 0.57 |
| ✓ | ✓ | 2.04 | 283.5 | 0.82 | 0.59 |

Diff. Head만 바꾸면 FID가 2.31에서 2.10으로 0.21 낮아진다. De. Head만 더하면 2.31에서 2.22로 0.09 낮아진다. 이 표 기준으로는 디퓨전 헤드 교체의 FID 기여가 더 크다. 둘을 함께 쓴 2.04는 두 단독 행보다 낮고, 논문은 이를 두 헤드가 상보적이라는 근거로 든다. Precision은 네 행 모두 0.82이고, Recall은 0.57, 0.58, 0.57, 0.59로 움직인다.

첫 행과 마지막 행은 Table 2의 MAR-B, De-MAR-B의 CFG 사용 수치와 같으므로, 이 ablation은 CFG를 쓴 평가로 읽힌다. 첫 행을 같은 학습 설정에서 다시 학습했는지는 표와 본문에 드러나지 않는다.

행 구성 때문에 분리되지 않는 요인도 있다. Diff. Head 행은 헤드 구조(MLP → Transformer)와 조건 범위($z_i$ → 전체 $z$)를 동시에 바꾸는데, 표에는 파라미터 수가 없다. De. Head 행은 잡음 주입, 보정 분기, 평가 분기를 한꺼번에 켠다. 그래서 다음 세 효과는 이 표만으로 구분되지 않는다.

- 교차 어텐션으로 넓힌 문맥 자체의 효과
- 헤드 용량 증가의 효과
- 평가 분기를 통한 융합의 효과

## MS-COCO 텍스트 조건 생성과 Figure 4의 비용 대비 FID 곡선

MS-COCO 실험은 학습 이미지 82,783장과 검증 이미지 40,504장을 256×256으로 쓰며, 이미지마다 캡션이 5개 달려 있다. 텍스트 조건은 Stable Diffusion처럼 CLIP 텍스트 인코더로 캡션을 임베딩 시퀀스로 바꾸고, 이를 문맥 토큰으로 넣는다. 모델은 비교 대상과 크기를 맞추기 위해 MAR Transformer 블록을 16개로 줄인 경량 De-MAR다. 학습 설정은 다음과 같다.

- 마스킹 비율: AutoNAT-L을 따라 Beta($\alpha=3$, $\beta=1$)에서 뽑는다.
- 최적화: AdamW, weight decay 0.03, 학습률 2e-4, 배치 크기 256.
- 평가: 지표는 FID 하나다.

| 유형 | 모델 | FID ↓ |
|---|---|---:|
| GAN | LAFITE | 8.12 |
| Diffusion | U-ViT-S/2 (Deep) | 5.48 |
| Mask. | AutoNAT-S | 5.36 |
| Mask. | MAR | 6.36 |
| Mask. | De-MAR | 5.27 |

논문은 De-MAR의 5.27이 가장 좋은 경쟁 방법인 AutoNAT-S의 5.36보다 0.09 낮다고 정리한다. 같은 연속값 토크나이저 기반 MAR과 비교하면 6.36에서 5.27로 1.09 낮다. Table 3에는 파라미터 수 열이 없으므로, 경량 De-MAR가 비교 대상과 비슷한 크기라는 설명을 표의 수치로 확인할 수는 없다. MAR 행의 크기와 학습 설정도 표에 나타나지 않는다.

![ImageNet과 MS-COCO에서 MAR와 De-MAR의 생성 예시 비교](/assets/img/posts/denoising-token-prediction-in-masked-autoregress/figure3.jpg){: w="700" }
_그림 2. 원문 Figure 3. 위 두 줄은 ImageNet 클래스 조건 생성(De-MAR-H), 아래 두 줄은 MS-COCO 텍스트 조건 생성(경량 De-MAR) 결과이며, 각 묶음의 윗줄이 De-MAR, 아랫줄이 MAR다._

저자들은 Figure 3의 정성 비교를 근거로 De-MAR 이미지의 왜곡이 적고, 클래스와 캡션에 의미가 더 잘 맞는다고 말한다. MS-COCO의 정량 평가는 FID뿐이므로, 캡션과의 의미 정렬에 대한 주장은 이 정성 비교에 기대고 있다.

비용 비교는 초록과 Figure 4에 있다. 초록은 DiT-XL/2 같은 확산 모델에 비해 이미지 생성 추론 시간에서 45%의 속도 향상(speedup)을 얻는다고 주장하지만, 이 값을 얻은 FID 수준·스텝 수·하드웨어는 본문에 적혀 있지 않다. Figure 4는 두 패널로 되어 있다.

- (a): De-MAR-L, MAR-L, DiT-XL/2 각각의 자기회귀·확산 스텝 수를 바꿔 가며 그린 추론 시간(초/이미지)–FID 곡선
- (b): De-MAR와 MAR 계열의 규모별 파라미터 수–FID 곡선

저자들은 De-MAR 곡선이 다른 방법들보다 항상 아래에 있어 계산 비용 대비 FID 절충이 더 낫다고 정리한다.

![ImageNet에서 추론 시간과 파라미터 수에 대한 FID 곡선](/assets/img/posts/denoising-token-prediction-in-masked-autoregress/figure4.png){: w="700" }
_그림 3. 원문 Figure 4. ImageNet에서 (a) 추론 시간, (b) 파라미터 수에 따른 FID. (a)는 스텝 수를 바꿔 얻은 곡선이다._

MAR와 비교해 De-MAR에서 바뀌거나 새로 생기는 연산 경로는 두 가지다.

- **디퓨전 헤드.** 역확산 한 스텝마다 $\hat M$개 블록이 $N$개 조건 토큰을 키로 교차 어텐션을 수행한다.
- **디노이징 헤드.** 두 개의 MLP가 이미 예측한 토큰에 적용된다.

이 경로들이 MLP 디퓨전 헤드만 쓰는 MAR에 비해 스텝당 시간을 얼마나 바꾸는지는 본문에 따로 보고되지 않는다. Figure 4(a)도 방법별 곡선만 제시하므로 헤드별 시간은 분리해 읽을 수 없다.

모든 실험은 256×256 해상도의 ImageNet 클래스 조건 생성과 MS-COCO 텍스트 조건 생성에 한정된다. 해상도가 올라가 $N$이 커지면, 식 (9)에서 masked 토큰 하나가 매 역확산 스텝마다 어텐션하는 키 수도 함께 늘어난다. 더 높은 해상도나 다른 모달리티에서 같은 절충이 유지되는지는 본문 실험 범위 밖이다. 본문은 세부 설정을 보충자료에 두었다고 밝히며, 재현할 때 본문의 식과 설정만으로 정해지지 않아 따로 확인해야 할 항목은 다음과 같다.

- 식 (3), (6), (7) 세 손실의 결합 가중치
- unmasked 토큰에 잡음을 넣을 때 쓰는 $t$의 분포
- 추론 단계 수
- CFG 설정
