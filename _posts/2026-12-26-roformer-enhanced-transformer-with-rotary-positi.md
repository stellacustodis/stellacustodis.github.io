---
title: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
seo_title: "RoPE 논문 리뷰: 회전으로 상대 위치를 담는 RoFormer"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/roformer-enhanced-transformer-with-rotary-positi/
categories:
  - AI
  - Paper Review
tags: [paper-review, transformer, position-encoding, self-attention, linear-attention, nlp]
description: "쿼리와 키를 위치에 비례하는 각도로 회전시켜 내적에 상대 위치만 남기는 RoPE의 유도와 구현, 그리고 RoFormer 실험이 뒷받침하는 범위를 정리한다."
related: [attention-is-all-you-need, bert-pre-training-of-deep-bidirectional-transfor, rotary-position-embedding-for-vision-transformer, rethinking-and-improving-relative-position-encod, train-short-test-long-attention-with-linear-bias]
paper:
  authors: "Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu"
  venue: "Neurocomputing 2024"
  institutions: ["Zhuiyi Technology"]
  arxiv: "https://arxiv.org/abs/2104.09864"
  code: "https://github.com/ZhuiyiTechnology/roformer"
---

트랜스포머(transformer)의 셀프 어텐션(self-attention)은 토큰의 순서를 스스로 구별하지 못하므로 위치 정보를 따로 넣어야 한다. RoFormer는 위치 벡터를 임베딩에 더하는 대신, 쿼리와 키를 위치에 비례하는 각도만큼 회전시키는 RoPE(Rotary Position Embedding)를 제안한다. 각 벡터는 자신의 절대 위치만 보고 회전하지만 둘의 내적에는 상대 위치만 남고, 같은 성질로 선형 어텐션(linear attention)에도 상대 위치를 넣을 수 있다.

## 임베딩에 위치를 더하면 생기는 네 개의 항

토큰 $i$의 임베딩을 $x_i \in \mathbb{R}^d$, 위치 벡터를 $p_i \in \mathbb{R}^d$라 하자. 절대 위치 임베딩은 $x_i + p_i$를 $W_q, W_k, W_v$로 투영한다. $p_i$는 [Vaswani et al. [2017](/posts/attention-is-all-you-need/)]처럼 사인·코사인 함수로 만들거나, BERT와 GPT 계열처럼 최대 길이 $L$개만큼 학습한다. 이때 위치 $m$의 쿼리와 위치 $n$의 키를 내적하면 네 항이 나온다.

$$
q_m^\intercal k_n = x_m^\intercal W_q^\intercal W_k x_n + x_m^\intercal W_q^\intercal W_k p_n + p_m^\intercal W_q^\intercal W_k x_n + p_m^\intercal W_q^\intercal W_k p_n
\tag{6}
$$

첫 항은 내용끼리, 가운데 두 항은 내용과 위치, 마지막 항은 위치끼리의 상호작용이다. $p_m$과 $p_n$이 따로 들어가므로, 이 식의 형태만으로는 내적이 상대거리 $m-n$의 함수가 된다는 보장이 없다. 기존 상대 위치 방식은 이 전개식의 항을 바꾸거나 상대 위치 항을 더한다.

| 접근 | 상대 위치를 넣는 방식 | 원문 식 |
|---|---|---|
| Shaw et al. [2018] | 키와 값에 학습형 상대 임베딩을 더하고, 상대거리는 정해진 범위로 자른다 | (5) |
| Dai et al. [2019] | $p_n$을 사인 함수 기반 상대 임베딩으로, $p_m$을 학습 벡터 $u, v$로 바꾼다 | (7) |
| Raffel et al. [2020] | 내용 항에 학습 편향 $b_{i,j}$를 더한다 | (8) |
| He et al. [2020] | 가운데 두 항의 절대 임베딩을 상대 임베딩으로 바꾸고 위치끼리의 항은 두지 않는다 | (10) |

논문은 이 방식들이 모두 위치를 내용 표현에 더하는 분해에서 출발한다고 정리한다. RoPE는 순서를 뒤집어, 내적이 만족해야 할 조건을 먼저 적고 그 조건을 푸는 함수를 찾는다.

## 내적이 m−n만 보게 하는 2차원 회전

요구 조건은 위치를 반영한 쿼리 $f_q(x_m, m)$과 키 $f_k(x_n, n)$의 내적이 두 임베딩과 상대 위치만의 함수 $g$로 써지는 것이다.

$$
\langle f_q(x_m, m), f_k(x_n, n) \rangle = g(x_m, x_n, m-n)
\tag{11}
$$

$d=2$이면 벡터를 복소수로 보고 크기 $R$과 각도 $\Theta$로 나눌 수 있다. 쿼리 쪽 임베딩을 $x_q$, 키 쪽 임베딩을 $x_k$라 하면 조건이 크기와 각도에 대한 식으로 갈라진다. 유도 부분에서 원문은 상대 위치를 $n-m$으로 적는데, 부호 규약만 다를 뿐 담는 정보는 같다.

$$
\begin{aligned}
R_q(x_q, m)\, R_k(x_k, n) &= R_g(x_q, x_k, n-m) \\
\Theta_k(x_k, n) - \Theta_q(x_q, m) &= \Theta_g(x_q, x_k, n-m)
\end{aligned}
\tag{24}
$$

위치 0에서는 위치 정보가 없다고 두고, 그때의 벡터를 $q = \lVert q \rVert e^{i\theta_q}$, $k = \lVert k \rVert e^{i\theta_k}$로 쓴다.

**크기.** $m=n$을 대입하면 $R_q(x_q, m) R_k(x_k, m) = \lVert q \rVert \lVert k \rVert$가 모든 $m$에서 성립해야 한다. 논문은 여기서 $R_q = \lVert q \rVert$, $R_k = \lVert k \rVert$로 위치와 무관한 해를 고른다(식 (27)). 이 해가 유일하지는 않다. 식 (24)에 $R_q = \lVert q \rVert c^{m}$, $R_k = \lVert k \rVert c^{-n}$ ($c>0$)을 넣어도 곱이 $\lVert q \rVert \lVert k \rVert c^{m-n}$이 되어 조건을 만족한다. 크기를 상수로 둔 선택이 RoPE를 노름을 보존하는 순수한 회전으로 만든다.

**각도.** 같은 대입에서 $\Theta_q(x_q, m) - \theta_q = \Theta_k(x_k, m) - \theta_k$를 얻는다. 왼쪽은 쿼리에만, 오른쪽은 키에만 의존하므로 양변은 임베딩과 무관한 위치 함수 $\phi(m)$이어야 한다. 이어서 $n = m+1$을 식 (24)에 넣으면 다음과 같다.

$$
\phi(m+1) - \phi(m) = \Theta_g(x_q, x_k, 1) + \theta_q - \theta_k
\tag{29}
$$

우변에 $m$이 없으므로 $\phi$는 등차수열이고 $\phi(m) = m\theta + \gamma$가 된다. 각도가 위치에 선형으로 늘어난다는 형태는 처음부터 둔 가정이 아니라 상대 위치 조건에서 따라 나온 결과다. 상수 $\gamma$는 두 각도의 차에서 소거되며 논문은 $\gamma = 0$으로 둔다. $\theta$는 0이 아닌 상수여야 한다. 0이면 회전이 사라져 위치 정보도 사라진다.

위치 0의 벡터를 $W_q x_m$, $W_k x_n$으로 정하면 최종 해가 나온다.

$$
\begin{aligned}
f_q(x_m, m) &= (W_q x_m)\, e^{im\theta} \\
f_k(x_n, n) &= (W_k x_n)\, e^{in\theta} \\
g(x_m, x_n, m-n) &= \mathrm{Re}\left[(W_q x_m)(W_k x_n)^{\ast} e^{i(m-n)\theta}\right]
\end{aligned}
\tag{12}
$$

$W_q x_m = (q_1, q_2)$, $W_k x_n = (k_1, k_2)$로 두고 $g$를 실수로 전개하면 위치가 하는 일이 드러난다.

$$
g = (q_1 k_1 + q_2 k_2)\cos\big((m-n)\theta\big) + (q_1 k_2 - q_2 k_1)\sin\big((m-n)\theta\big)
$$

$m=n$이면 원래의 내적이 그대로 남는다. 둘째 항은 $m-n$의 부호가 바뀌면 부호가 뒤집히므로, 거리가 같아도 앞쪽 토큰과 뒤쪽 토큰을 구별할 수 있다.

## d/2개의 평면으로 나눈 회전과 원소별 곱 구현

$d$가 짝수일 때 벡터를 두 좌표씩 묶어 $d/2$개의 평면으로 나누고, 평면마다 다른 각속도 $\theta_i$로 회전시킨다. 내적은 평면별 내적의 합이므로 2차원에서 성립한 성질이 유지된다. 식 (15)의 행렬을 2×2 블록으로 묶어 쓰면 다음과 같다.

$$
R_{\Theta,m}^d = \mathrm{diag}\big(\rho(m\theta_1), \ldots, \rho(m\theta_{d/2})\big), \quad
\rho(\alpha) = \begin{pmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{pmatrix}, \quad
\theta_i = 10000^{-2(i-1)/d}
$$

각속도가 하나뿐이면 위의 $g$는 상대거리에 대해 주기 $2\pi/\theta$로 반복된다. 여러 $\theta_i$를 함께 쓰면 빠르게 도는 평면과 느리게 도는 평면이 서로 다른 거리 척도를 맡는다. 값은 사인 함수 위치 인코딩과 같은 주파수 계열이고, 학습하지 않는 상수다.

![2차원 벡터를 위치에 비례한 각도로 회전하고 이를 여러 좌표 쌍에 적용하는 RoPE 구조](/assets/img/posts/roformer-enhanced-transformer-with-rotary-positi/figure1.png){: w="700" }
_그림 1. 한 좌표 쌍의 회전을 쿼리·키 전체 차원으로 확장하는 방식_

쿼리와 키에 각각 회전을 적용하고 $(R_{\Theta,m}^d)^\intercal R_{\Theta,n}^d = R_{\Theta,n-m}^d$를 쓰면 절대 위치가 상대 위치로 합쳐진다.

$$
q_m^\intercal k_n = (R_{\Theta,m}^d W_q x_m)^\intercal (R_{\Theta,n}^d W_k x_n) = x_m^\intercal W_q^\intercal R_{\Theta,n-m}^d W_k x_n
$$

원문 식 (16)의 마지막 항에는 $W_q$의 전치와 $x$의 첨자 $m$이 빠져 있어, 여기서는 가운데 식을 전개한 형태로 적었다. $R_{\Theta,m}^d$는 직교행렬이라 벡터의 노름을 바꾸지 않으며, 논문은 이 직교성이 위치를 인코딩할 때 안정성을 보장한다고 설명한다.

회전행렬은 대부분이 0이므로 밀집 행렬곱으로 계산할 필요가 없다. 논문이 제시한 구현은 원소별 곱 두 번과 덧셈 한 번이다($\otimes$는 원소별 곱).

$$
R_{\Theta,m}^d x =
\begin{pmatrix} x_1 \\ x_2 \\ \vdots \\ x_{d-1} \\ x_d \end{pmatrix} \otimes
\begin{pmatrix} \cos m\theta_1 \\ \cos m\theta_1 \\ \vdots \\ \cos m\theta_{d/2} \\ \cos m\theta_{d/2} \end{pmatrix} +
\begin{pmatrix} -x_2 \\ x_1 \\ \vdots \\ -x_d \\ x_{d-1} \end{pmatrix} \otimes
\begin{pmatrix} \sin m\theta_1 \\ \sin m\theta_1 \\ \vdots \\ \sin m\theta_{d/2} \\ \sin m\theta_{d/2} \end{pmatrix}
\tag{34}
$$

식 (34)를 단일 헤드 기준의 NumPy 코드로 옮기면 다음과 같다.

```python
import numpy as np

def rope(x, pos, base=10000.0):
    # x: [N, d] (d는 짝수), pos: [N]
    d = x.shape[-1]
    theta = base ** (-2.0 * np.arange(d // 2) / d)  # [d/2], theta_1 ... theta_{d/2}
    angle = pos[:, None] * theta[None, :]           # [N, d/2]
    cos = np.repeat(np.cos(angle), 2, axis=-1)      # [N, d]
    sin = np.repeat(np.sin(angle), 2, axis=-1)      # [N, d]

    x_perp = np.empty_like(x)
    x_perp[:, 0::2] = -x[:, 1::2]                   # (-x2, x1, -x4, x3, ...)
    x_perp[:, 1::2] = x[:, 0::2]
    return x * cos + x_perp * sin                   # 식 (34)

def attention_logits(X, W_q, W_k, pos):
    # X: [N, d], W_q와 W_k: [d, d]
    q = rope(X @ W_q.T, pos)
    k = rope(X @ W_k.T, pos)
    return q @ k.T / np.sqrt(X.shape[-1])           # [N, N], softmax 직전 값
```

구현에서 어긋나기 쉬운 지점은 네 가지다.

- **인덱스 시작점.** 식 (15)는 $i$를 1부터 세며 지수가 $-2(i-1)/d$이고, 감쇠를 다루는 절은 $-2i/d$로 적으면서 합을 0부터 센다. 시작점을 맞추면 같은 수열이지만 섞어 쓰면 주파수가 한 칸 밀린다.
- **적용 위치.** 회전은 투영 이후의 쿼리와 키에 적용한다. 식 (14)는 $f_q$와 $f_k$만 정의하며 값(value)에는 회전을 두지 않는다.
- **좌표 쌍.** $\cos$과 $\sin$을 두 번씩 반복하는 순서와 $(-x_2, x_1)$의 짝이 일치해야 한다. 멀티헤드로 나눈다면 한 쌍이 서로 다른 헤드로 갈라지지 않아야 한다. 두 좌표가 같은 내적에 들어가야 상대 각도로 합쳐지기 때문이다.
- **위치 기준.** 쿼리와 키가 같은 기준으로 위치를 세면 시작값은 0이든 1이든 상관없다. `pos` 전체에 상수를 더해도 로짓이 수치 오차 범위에서 같아야 하므로, 이 불변성을 단위 테스트로 쓸 수 있다.

## 거리에 따라 줄어드는 것은 내적의 상한이다

논문은 $\theta_i = 10000^{-2i/d}$로 두면 상대거리가 커질수록 내적이 감쇠한다고 설명한다. 근거는 내용과 위치를 분리한 부등식이다. 회전된 내적을 복소수 합의 실수부로 쓰고(식 (35)), 내용 부분을 $h_i = q_{[2i:2i+1]} k_{[2i:2i+1]}^{\ast}$, 위치 부분의 부분합을 $S_j = \sum_{i=0}^{j-1} e^{i(m-n)\theta_i}$로 둔다. 지수의 앞쪽 $i$는 허수단위이고 $\theta_i$의 $i$는 합의 인덱스다. $h_{d/2}=0$, $S_0=0$으로 놓고 아벨 변환(Abel transformation)을 적용하면 다음 상한이 나온다.

$$
\begin{aligned}
\left\lvert \sum_{i=0}^{d/2-1} h_i\, e^{i(m-n)\theta_i} \right\rvert
&= \left\lvert \sum_{i=0}^{d/2-1} S_{i+1}(h_{i+1}-h_i) \right\rvert \\
&\le \left( \max_i \lvert h_{i+1}-h_i \rvert \right) \sum_{i=0}^{d/2-1} \lvert S_{i+1} \rvert
\end{aligned}
\tag{37}
$$

최댓값 항은 내용에만, $\lvert S_{i+1} \rvert$의 합은 상대거리에만 의존한다. $m=n$이면 모든 지수항이 1이라 $S_j = j$로 가장 크고, 거리가 벌어지면 단위 복소수들의 방향이 흩어져 $\lvert S_j \rvert \le j$가 된다. 대신 삼각부등식에서 항들 사이의 상쇄를 버리고, 최댓값을 밖으로 꺼내면서 평면별 내용 차이도 버린다.

식 (37)만으로 감쇠가 증명되지는 않는다. 마지막 단계에서 논문은 $\frac{1}{d/2}\sum_{i=1}^{d/2} \lvert S_i \rvert$가 거리에 따라 줄어드는 모습을 곡선(원문 그림 2)으로 제시한다. 곡선은 짧은 거리에서 가파르게 내려간 뒤, 오르내림을 반복하면서 완만하게 낮아진다. 상한조차 단조 감소가 아니므로 이 결과는 전체적인 경향으로 읽어야 한다. 개별 토큰 쌍의 내적도 $\cos$과 $\sin$이 섞여 진동하는 값이어서, 거리가 늘 때마다 반드시 작아진다는 뜻은 아니다.

## 선형 어텐션에서 분자만 회전시키는 이유

표준 어텐션은 모든 쿼리·키 쌍의 내적을 계산하므로 길이 $N$에 대해 $O(N^2)$이다. 선형 어텐션은 유사도를 $\phi(q_m)^\intercal \varphi(k_n)$으로 바꾸고 행렬곱의 결합법칙으로 키와 값을 먼저 곱한다. $\phi$와 $\varphi$는 보통 음이 아닌 함수이며, 2차원 유도에 나온 각도 함수 $\phi(m)$과는 다른 기호다. RoPE는 이 함수의 출력에 회전을 곱한다.

$$
\mathrm{Attention}(Q,K,V)_m = \frac{\sum_{n=1}^{N} \big(R_{\Theta,m}^d \phi(q_m)\big)^\intercal \big(R_{\Theta,n}^d \varphi(k_n)\big) v_n}{\sum_{n=1}^{N} \phi(q_m)^\intercal \varphi(k_n)}
\tag{19}
$$

분자를 전치해 묶으면 $\big(R_{\Theta,m}^d \phi(q_m)\big)^\intercal \sum_n \big(R_{\Theta,n}^d \varphi(k_n)\big) v_n^\intercal$이 된다. 뒤쪽 합은 $m$과 무관해 한 번만 계산하면 되므로 $N$에 대한 선형 복잡도가 유지된다. 회전이 쿼리와 키에 따로 적용되기 때문에 가능한 분리다.

논문은 기존 방식이 위치 정보를 내용 표현에 더하기 때문에 선형 어텐션에 맞지 않는다고 주장한다. 식 (8)처럼 쌍마다 다른 편향을 쓰는 경우라면 이 주장을 계산 구조로 이해할 수 있다. 편향 $b_{m,n}$을 유사도에 더하면 $\sum_n b_{m,n} v_n$을 모든 $m$에 대해 따로 구해야 하고, 일반적인 $b$에서는 키와 값을 먼저 곱해 두는 이점이 사라진다.

회전하면 음이 아닌 벡터끼리의 내적도 음수가 될 수 있다. 논문은 0으로 나눌 위험을 피하려고 분모를 회전시키지 않는다. 그 대가로 가중치는 엄밀한 확률 분포가 아니게 되며, 저자들은 그래도 값의 중요도를 나타낼 수 있다고 주장한다.

## BERT와 Performer의 학습 손실 곡선

수렴 속도에 관한 근거는 두 개의 사전학습 실험이다.

| 항목 | BERT 비교 | Performer 비교 |
|---|---|---|
| 데이터 | BookCorpus + Wikipedia | Enwik8 |
| 모델 | bert-base-uncased의 위치 인코딩을 RoPE로 교체 | 12층, 768차원, 12헤드 문자 단위 모델 |
| 최대 길이 | 512 | 1024 |
| 배치 크기 | 64 | 128 |
| 학습률 | 1e-5 (AdamW) | 1e-4 |
| 지표 | MLM 학습 손실 | LM 학습 손실 |

![BERT와 RoFormer의 MLM 손실 및 RoPE 유무에 따른 Performer의 LM 손실](/assets/img/posts/roformer-enhanced-transformer-with-rotary-positi/figure3.png){: w="800" }
_그림 3. 왼쪽은 BERT와 RoFormer, 오른쪽은 RoPE 유무에 따른 Performer의 학습 손실_

논문은 두 경우 모두 RoPE를 쓴 쪽이 더 빨리 수렴했고, Performer에서는 같은 스텝에서 손실도 더 낮았다고 보고한다. 비교 대상은 검증 손실이 아니라 학습 손실이므로, 이 곡선은 최적화 속도의 근거이지 일반화 성능의 근거는 아니다.

BERT 비교의 조건에는 서로 맞지 않는 서술이 있다. 본문은 100k 스텝을 학습했다고 하지만 그림 3 왼쪽의 두 곡선은 250K까지 이어진다. 또 실험 절은 BERT의 사인 함수 위치 인코딩을 교체했다고 쓰는데, 관련 연구 절은 [BERT](/posts/bert-pre-training-of-deep-bidirectional-transfor/)를 학습형 절대 위치 임베딩을 쓰는 예로 든다. 재현하려면 기준 모델의 위치 인코딩부터 확인해야 한다.

## WMT 2014 번역과 GLUE 여섯 과제에서 갈린 결과

영어-독일어 번역(약 450만 문장 쌍)에서는 기준 모델과 RoFormer를 같은 설정으로 학습했다. 마지막 체크포인트 5개를 평균하고 빔 크기 4, 길이 페널티 0.6으로 평가한 BLEU는 Transformer-base가 27.3, RoFormer가 27.5로 0.2 높다. 반복 실행의 분산이 함께 제시되지 않아 이 차이가 시드 변동보다 큰지는 판단하기 어렵다.

GLUE에서는 사전학습한 모델을 과제별로 3 에폭, 최대 길이 512, 배치 크기 32로 파인튜닝하고 검증 세트에서 평가했다. 아래 표의 굵은 글씨는 과제별로 높은 쪽이다.

| 과제 | 지표 | BERT | RoFormer |
|---|---|---:|---:|
| MRPC | F1 | 88.9 | **89.5** |
| STS-B | Spearman 상관 | 85.8 | **87.0** |
| QQP | F1 | 71.2 | **86.4** |
| SST-2 | 정확도 | **93.5** | 90.7 |
| QNLI | 정확도 | **90.5** | 88.0 |
| MNLI (m/mm) | 정확도 | **84.6/83.4** | 80.2/79.8 |

RoFormer가 앞선 과제는 여섯 중 셋이다. 이득은 QQP에 몰려 있고(71.2에서 86.4로 15.2 상승), 정확도로 평가한 세 과제에서는 모두 뒤진다. MNLI의 m 항목은 84.6에서 80.2로 4.4 낮다. 초록은 긴 텍스트 분류 벤치마크 평가를 들며 RoFormer가 대안들을 일관되게 앞선다고 쓰는데, GLUE 결과까지 그 표현으로 묶을 수는 없다. BERT 행이 앞 절과 같은 조건으로 다시 사전학습한 모델의 결과인지도 명시되어 있지 않아, 차이를 위치 인코딩만의 효과로 돌리기 어렵다.

## CAIL2019-SCM의 입력을 1024로 늘렸을 때

중국어 실험은 단어 단위 모델인 WoBERT의 절대 위치 임베딩을 RoPE로 바꾸고, 위키백과·뉴스·포럼에서 모은 약 34GB로 사전학습한다. 길이와 배치 크기를 바꿔 가며 여섯 단계를 이어서 학습했다.

| 단계 | 최대 길이 | 배치 크기 | 스텝 | 손실 | 정확도 |
|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 256 | 200k | 1.73 | 65.0% |
| 2 | 1536 | 256 | 12.5k | 1.61 | 66.8% |
| 3 | 256 | 256 | 120k | 1.75 | 64.6% |
| 4 | 128 | 512 | 80k | 1.83 | 63.4% |
| 5 | 1536 | 256 | 10k | 1.58 | 67.4% |
| 6 | 512 | 512 | 30k | 1.66 | 66.2% |

길이가 길수록 정확도가 높으며, 논문은 이를 RoPE의 일반화 능력 덕분으로 본다. 다만 한 모델을 이어서 학습한 기록이라 길이 외에 누적 스텝과 배치 크기도 함께 변한다. 길이가 512로 같은 1단계와 6단계의 정확도도 65.0%와 66.2%로 다르다. 다른 위치 인코딩으로 같은 일정을 돌린 대조군이 없으므로 RoPE의 몫을 따로 떼어 낼 수 없다.

후속 과제인 CAIL2019-SCM은 세 사건의 사실관계 서술 A, B, C가 주어질 때 (A, B)가 (A, C)보다 가까운지 맞히는 문제다. 8964개의 삼중쌍을 6:2:2로 나누며, 문서는 대부분 512자를 넘는다. 아래는 모델 속성(원문 표 3)과 결과(원문 표 5)를 합친 표다.

| 모델 | 토큰 단위 | 위치 임베딩 | 최대 입력 길이 | 검증 | 시험 |
|---|---|---|---:|---:|---:|
| BERT | 문자 | 절대 | 512 | 64.13% | 67.77% |
| WoBERT | 단어 | 절대 | 512 | 64.07% | 68.10% |
| RoFormer | 단어 | RoPE | 512 | 64.13% | 68.29% |
| RoFormer | 단어 | RoPE | 1024 | **66.07%** | **69.79%** |

위치 인코딩의 효과를 가장 직접 보여 주는 비교는 토큰 단위와 길이가 같은 WoBERT-512와 RoFormer-512다. 시험 정확도는 68.10%와 68.29%로, 논문도 비슷한 수준이라고 적는다. 뚜렷한 상승은 입력을 1024로 늘린 행에서 나온다. 논문은 이를 WoBERT 대비 1.5% 개선이라고 쓰지만, 표에서 WoBERT-512의 68.10%와 RoFormer-1024의 69.79%는 1.69%p 차이다. 1.5%p는 RoFormer-512의 68.29%와 69.79%를 비교한 값과 맞는다.

WoBERT를 1024로 돌린 행이 없으므로, 이 상승은 RoPE의 효과라기보다 RoPE 모델에 더 긴 입력을 준 효과로 읽는 편이 안전하다. 사전학습의 2단계와 5단계에서 이미 길이 1536을 사용했기 때문에 1024는 학습 범위 안의 길이이기도 하다. RoPE는 임의의 위치 $m$에서 회전각을 계산할 수 있지만, 학습한 길이를 넘는 입력에서 성능이 유지되는지는 이 실험이 답하지 않는다.

## 빠른 수렴과 장문 성능에 남은 설명의 공백

저자들은 두 가지를 설명하지 못했다고 밝힌다. 하나는 RoPE가 다른 위치 인코딩을 쓴 기준 모델보다 빨리 수렴하는 이유다. 다른 하나는 장거리 감쇠라는 성질이 기존 방식과 비슷한데도 긴 텍스트에서 더 나은 이유다. 사전학습에 하드웨어 자원이 필요하다는 점도 한계로 든다.

실험의 비교 대상에도 빈 곳이 있다. 성능 표에 등장하는 기준 모델은 Transformer-base, BERT, WoBERT이고, 상대 위치 임베딩을 쓰는 NEZHA는 속성 비교에만 나온다. 앞에서 정리한 Shaw, Dai, Raffel, He 등의 상대 위치 방식과 같은 조건에서 비교한 수치가 없으므로, RoPE가 다른 상대 위치 방식보다 정확한지는 이 논문만으로 판단할 수 없다.

논문이 식으로 뒷받침하는 장점은 구조 쪽에 있다. 위치를 위한 학습 파라미터 없이 쿼리와 키를 각각 변환하는 것만으로 내적이 상대 위치의 함수가 되고, 쌍별 항이 없어 선형 어텐션의 계산 순서도 유지된다.
