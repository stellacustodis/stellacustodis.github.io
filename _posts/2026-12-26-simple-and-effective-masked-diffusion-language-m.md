---
title: "Simple and Effective Masked Diffusion Language Models"
seo_title: "MDLM 논문 리뷰: 단순하게 정리한 마스크 확산 언어 모델"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/simple-and-effective-masked-diffusion-language-m/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, masked-diffusion, language-model, discrete-diffusion, bert]
description: "이산 확산의 노이즈를 마스킹으로 제한해 ELBO를 MLM 손실의 가중평균으로 정리한 MDLM 리뷰. 목적함수 유도, 캐싱 샘플러, AR 모델과의 perplexity 격차를 다룬다."
related: [structured-denoising-diffusion-models-in-discret, bert-pre-training-of-deep-bidirectional-transfor, llada, block-diffusion-interpolating-between-autoregres]
paper:
  authors: "Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T Chiu, Alexander Rush, Volodymyr Kuleshov"
  venue: "NeurIPS 2024"
  presentation: "Poster"
  institutions: ["Cornell University"]
  url: "https://s-sahoo.com/mdlm"
  code: "https://github.com/kuleshov-group/mdlm"
---

MDLM(Masked Diffusion Language Model)은 이산 확산(discrete diffusion)의 노이즈를 `[MASK]` 하나로 제한해, 변분 하한(ELBO)을 마스크 언어모델링(masked language modeling, MLM) 손실의 가중평균으로 정리한 언어모델이다. 이 목적함수를 쓰면 [BERT](/posts/bert-pre-training-of-deep-bidirectional-transfor/) 같은 인코더 전용 모델을 우도 기반 생성모델로 학습하거나 미세조정할 수 있다. LM1B(One Billion Words)에서 33B 토큰을 학습했을 때 perplexity(PPL) 상한은 score 기반 이산 확산 모델인 SEDD가 32.79, MDLM이 27.04이고, 같은 토큰 수로 학습한 자기회귀(autoregressive, AR) 모델의 PPL은 22.32다.

![MDLM의 학습 목적함수, MLM과의 비교, LM1B perplexity](/assets/img/posts/simple-and-effective-masked-diffusion-language-m/figure1.png){: w="700" }
_그림 1. 왼쪽은 마스킹 비율이 다른 교차 엔트로피의 가중평균으로 학습하는 MDLM, 오른쪽 위는 MLM과의 차이, 오른쪽 아래는 LM1B 결과다. (논문 Figure 1)_

## 전이 행렬 대신 MASK 하나로 제한한 노이즈 과정

[D3PM](/posts/structured-denoising-diffusion-models-in-discret/)은 이산 토큰의 확산을 전이 행렬 $Q_t$의 곱으로 정의한다. 다양한 극한 분포를 지원하는 대신, 기존 구현은 누적 행렬 $\bar{Q}_t$와 사후확률 전체를 실제로 만들어 목적함수를 계산했다. 연속시간으로 확장하려면 연속시간 마르코프 연쇄(continuous-time Markov chain, CTMC) 이론도 필요하다. 한편 선행 연구에서 가장 좋은 성능을 낸 노이즈는 일관되게 흡수 상태(absorbing state), 즉 마스킹이었다. MDLM은 일반성을 포기하고 마스킹만 다룬다.

토큰 하나를 $K$개 범주의 원-핫 벡터 $x \in \mathcal{V}$로 두고, `[MASK]`에 해당하는 원-핫 벡터를 $m$이라 한다. $\alpha_t \in [0,1]$은 $t$에 대해 순감소하며 $\alpha_0 \approx 1$, $\alpha_1 \approx 0$이다. $\mathrm{Cat}(\cdot;\ p)$는 확률 벡터 $p$를 갖는 범주형 분포다. 노이즈가 수렴하는 목표 분포를 $\pi = m$으로 두면 주변분포는 다음과 같다.

$$
q(z_t \mid x) = \mathrm{Cat}(z_t;\ \alpha_t x + (1-\alpha_t) m)
$$

$1-\alpha_t$는 시각 $t$에 토큰이 가려져 있을 확률이다. 한 번 $m$이 된 토큰은 이후에도 $m$에 머문다. 이 성질 때문에 $s < t$인 시각의 사후분포가 두 경우로 나뉜다. 이하 식 번호는 논문의 번호를 따른다.

$$
q(z_s \mid z_t, x) =
\begin{cases}
\mathrm{Cat}(z_s;\ z_t) & z_t \neq m \\
\mathrm{Cat}\left(z_s;\ \dfrac{(1-\alpha_s)m + (\alpha_s-\alpha_t)x}{1-\alpha_t}\right) & z_t = m
\end{cases}
\tag{6}
$$

$z_t \neq m$이면 그 토큰은 가려진 적이 없으므로 $z_s$도 같은 값이다. $z_t = m$이면 $s$ 시점에 이미 가려져 있었거나 $s$와 $t$ 사이에 가려졌다. 두 확률은 각각 $\frac{1-\alpha_s}{1-\alpha_t}$와 $\frac{\alpha_s-\alpha_t}{1-\alpha_t}$이고 합은 1이다. 어휘 전체에 대한 분포가 $x$와 $m$ 두 점의 분포로 줄어들어, 전이 행렬을 만들 필요가 없다.

이 절에 쓰인 식의 유도는 [이산 확산과 연속시간 마르코프 연쇄](/posts/math-discrete-diffusion/)에서 다룬다.

## 신경망 출력에 강제한 두 가지 치환

역과정은 식 (6)의 $x$를 모르므로 신경망 $x_\theta(z_t, t)$로 대체한다. 이 출력은 $K$개 범주의 확률 벡터다.

$$
p_\theta(z_s \mid z_t) = q(z_s \mid z_t,\ x = x_\theta(z_t, t))
\tag{7}
$$

$\langle a, b\rangle$를 두 벡터의 내적이라 하면 $\langle x_\theta, x\rangle$는 신경망이 정답 토큰에 준 확률, $\langle x_\theta, m\rangle$은 `[MASK]`에 준 확률이다. $x_\theta$에 제약을 두지 않고 식 (6)으로 단순화하기 전의 일반 사후분포에 대입하면, 한 스텝의 KL은 식 (9)가 된다. $x_\theta(z_t, t)$는 $x_\theta$로 줄여 썼다.

$$
\left[
\frac{\alpha_s-\alpha_t}{1-\alpha_t}\log\frac{\alpha_t\langle x_\theta, m\rangle + (1-\alpha_t)}{(1-\alpha_t)\langle x_\theta, x\rangle}
+ \frac{1-\alpha_s}{1-\alpha_t}\log\frac{(1-\alpha_s)(\alpha_t\langle x_\theta, m\rangle + (1-\alpha_t))}{(1-\alpha_t)(\alpha_s\langle x_\theta, m\rangle + (1-\alpha_s))}
\right]\langle z_t, m\rangle
\tag{9}
$$

첫 항은 가려진 토큰이 $x$로 복원될 확률의 불일치, 둘째 항은 `[MASK]`로 남을 확률의 불일치를 잰다. 식이 복잡해진 원인은 $\langle x_\theta, m\rangle$이다. 깨끗한 데이터는 `[MASK]`일 수 없는데도 모델이 거기에 확률을 줄 수 있어서, 이 값이 0이어야 한다는 사실까지 학습해야 한다.

논문의 SUBS 매개변수화는 이미 아는 성질 두 가지를 출력에 직접 대입한다.

- **Zero masking**: `[MASK]`의 로짓을 $-\infty$로 바꿔 $\langle x_\theta, m\rangle = 0$을 보장한다.
- **Carry-over unmasking**: $z_t \neq m$이면 신경망 출력 대신 $x_\theta(z_t,t) = z_t$를 쓴다.

식 (9)에 $\langle x_\theta, m\rangle = 0$을 넣으면 둘째 로그의 분자와 분모가 같아져 항 전체가 0이 되고, 첫 항의 로그는 $-\log\langle x_\theta, x\rangle$만 남는다. Carry-over를 적용하면 열린 토큰에서 $\log\langle x_\theta, x\rangle = 0$이므로 지시자 $\langle z_t, m\rangle$도 뺄 수 있다. 그 결과가 식 (8)이다.

$$
\mathcal{L}_{\text{diffusion}} = \sum_{i=1}^{T}\mathbb{E}_q\left[\frac{\alpha_{t(i)}-\alpha_{s(i)}}{1-\alpha_{t(i)}}\log\langle x_\theta(z_{t(i)}), x\rangle\right]
\tag{8}
$$

$s<t$에서 $\alpha_t - \alpha_s < 0$이고 로그도 0 이하이므로 각 항은 음수가 아니다. 계수의 크기는 가려진 토큰이 이 스텝에서 열릴 사후확률이며, 나머지는 정답 토큰의 교차 엔트로피다.

저자들은 이 과정을 Rao-Blackwellization이라 부른다. $\langle x_\theta, m\rangle$ 같은 값을 학습에 맡기지 않고 해석적으로 계산해 분산을 줄인다는 뜻이다. 다만 통상적인 경우와 달리 단순화가 모델 설계에서 나오므로, 용어를 다소 넓게 쓴 것이라고 스스로 밝힌다.

## 연속시간에서 0이 되는 재구성 항과 MLM 손실의 가중치

ELBO에는 확산 항 외에 재구성 항 $-\log p_\theta(x \mid z_{t(0)})$와 사전분포 항이 있다. 사전분포 항은 $t=1$에서 양쪽 모두 $m$에 확률 1을 주므로 0이다. 재구성 항은 이산시간에서 완전히 없어지지 않는다. 부록의 이산 스케줄에서는 $z_{t(0)}$가 $\frac{1}{T+1}$의 확률로 여전히 `[MASK]`이기 때문이다.

$T \to \infty$이면 $z_{t(0)} = x$가 되고, carry-over에 의해 $x_\theta(x, t(0)) = x$이므로 재구성 항도 정확히 0이 된다. 식 (8)의 합은 $T(\alpha_t - \alpha_s) \to \alpha'_t$를 거쳐 적분으로 바뀐다. 시퀀스 $x^{1:L}$에 대해 전방 노이즈가 토큰마다 독립이고, 역과정도 $z_t^{1:L}$이 주어지면 토큰별로 분해된다고 가정하면 최종 목적함수는 식 (11)이다.

$$
\mathcal{L}^{\infty}_{\text{NELBO}} = \mathbb{E}_q\int_{0}^{1}\frac{\alpha'_t}{1-\alpha_t}\sum_{\ell}\log\langle x^{\ell}_\theta(z^{1:L}_t, t), x^{\ell}\rangle\,dt
\tag{11}
$$

각 $t$에서 확률 $1-\alpha_t$로 토큰을 가리고 원래 토큰을 맞히는 교차 엔트로피를 구한 뒤 $-\frac{\alpha'_t}{1-\alpha_t}$로 가중한다. 고정된 마스킹 비율의 MLM과 비교하면, 비율을 무작위로 뽑고 ELBO가 정한 가중치를 곱한다는 점이 다르다.

실험에 쓴 log-linear 스케줄은 $\sigma(t) = -\log(1-t)$, $\alpha_t = e^{-\sigma(t)}$이다. 정의를 풀어쓰면 $\alpha_t = 1-t$, $\alpha'_t = -1$이므로 마스킹 확률은 $t$, 가중치는 $1/t$가 된다. 길이 $L$인 시퀀스에서 가려지는 토큰 수의 기댓값은 $Lt$이므로, 가중치와 곱하면 $t$에 관계없이 $L$이다. 개별 표본에서는 $t$가 작을수록 소수의 토큰에 큰 가중치가 걸린다.

### 스케줄을 바꿔도 유지되는 값과 달라지는 분산

$\gamma = \log(1-\alpha_t)$로 치환하면 $d\gamma = -\frac{\alpha'_t}{1-\alpha_t}dt$이므로 가중치가 적분 변수에 흡수된다. 토큰 하나에 대해 쓰면 다음과 같다.

$$
\mathcal{L}^{\infty}_{\text{NELBO}} = -\mathbb{E}_q\int_{-\infty}^{0}\log\langle x_\theta(z_\gamma, \gamma), x\rangle\,d\gamma
$$

$\alpha_t$의 함수 형태가 식에서 사라진다. $e^\gamma$가 마스킹 확률이므로, ELBO는 마스킹 확률의 로그 축에서 균등한 가중치를 준다고 읽을 수 있다. 이 치환에는 $\alpha_t$의 단조성이 필요하다. 단조가 아니면 $t$와 $\gamma$가 일대일로 대응하지 않는다.

논문은 log-linear로 학습한 OpenWebText(OWT) 모델의 스케줄만 바꿔 평가했다. log-linear, cosine, cosine squared, linear 모두 평균은 3.30 BPD(bits per dimension)로 같았지만, 데이터 포인트별 분산은 log-linear의 1.81이 가장 작았고 linear의 7.57이 가장 컸다. 이 실험이 보여주는 것은 평가값의 불변성이다. 유한한 표본으로 학습할 때는 스케줄이 추정 분산을 통해 영향을 줄 수 있다.

## SEDD의 score 목적함수에 대입해 얻는 같은 식

SEDD는 CTMC 위에서 확률비 $\frac{q_t(y' \mid x)}{q_t(y \mid x)}$를 근사하는 score $s_\theta$를 학습한다. 논문은 부록 C에서 SEDD의 ELBO를 CTMC로부터 유도하고, 여기에 SUBS를 대입하면 MDLM의 목적함수가 된다는 것을 보인다.

연결 고리는 두 매개변수화의 관계식이다. $z_t = m$이고 $y \neq m$일 때 다음이 성립한다.

$$
s_\theta(m)_y = \frac{\alpha_t}{1-\alpha_t}\langle x_\theta(m, t), y\rangle
\tag{71}
$$

마스킹 과정에서는 현재 상태가 $m$인 경우만 손실에 기여한다. $a = \frac{\alpha_t}{1-\alpha_t}$라 두면 SEDD 목적함수의 세 항은 다음처럼 정리된다.

| SEDD 목적함수의 항 | SUBS 대입 결과 |
|---|---|
| score의 합 | $a$ |
| 확률비로 가중한 log score | $a\log a + a\log\langle x_\theta, x\rangle$ |
| $K(r) = r\log r - r$ | $a\log a - a$ |

첫째 항에서 둘째 항을 빼고 셋째 항을 더하면 $-a\log\langle x_\theta, x\rangle$만 남는다. 여기에 전이율 $-\frac{\alpha'_t}{\alpha_t}$를 곱하면 $\frac{\alpha'_t}{1-\alpha_t}\log\langle x_\theta, x\rangle$, 즉 식 (11)에서 토큰 하나에 해당하는 피적분함수가 된다. 첫째 항이 $a$로 떨어지려면 `[MASK]`를 제외한 확률의 합이 1이어야 하므로 zero masking이 필요하고, 마지막에 현재 상태가 $m$이라는 조건을 떼려면 carry-over가 필요하다.

반대로 식 (71)을 이용하면 MDLM에서 score를 꺼낼 수 있다. 저자들은 이를 근거로 score 기반 샘플러나 guidance 기법과도 호환된다고 설명한다.

## 손실을 마스크 위치에서만 계산하는 학습 루프

논문의 Algorithm 1에 SUBS와 저불일치(low-discrepancy) 샘플러를 합쳐 의사코드로 풀어 쓰면 한 스텝은 다음과 같다.

```text
입력: x [B, L] 토큰 id, 신경망 f_θ의 출력 [B, L, K]

for i in 1..B:
    t[i] ~ U[(i-1)/B, i/B]                # 저불일치 샘플러
    for l in 1..L:
        z[i,l] = MASK    (확률 1 - α(t[i]))
               = x[i,l]  (그 외)

logits = f_θ(z, t)
logits[:, :, MASK] = -inf                 # zero masking
logp = log_softmax(logits)                # K축 정규화

ce[i,l] = -logp[i, l, x[i,l]]   if z[i,l] == MASK
        = 0                     otherwise # carry-over unmasking

w[i] = -α'(t[i]) / (1 - α(t[i]))          # log-linear이면 1 / t[i]
loss = mean_i( w[i] * sum_l ce[i,l] )
```

구현에서 확인할 지점은 세 가지다.

- **`[MASK]` 로짓은 softmax 전에 막는다.** 정규화한 뒤 0으로 만들면 나머지 확률의 합이 1보다 작아져 앞의 유도가 성립하지 않는다.
- **열린 토큰의 손실은 0이어야 한다.** 열린 위치의 예측 손실을 더하면 식 (11)의 ELBO와 다른 목적함수가 된다.
- **log-linear의 가중치는 $t$가 0에 가까울수록 커진다.** 저불일치 샘플러는 미니배치의 시각을 $[0,1]$에 고르게 배치해 ELBO 추정의 분산을 줄인다.

목적함수 바깥의 구성도 D3PM과 다르다. 저자들은 8k 크기의 작은 어휘가 더 긴 범위의 의존성을 만들어 확산과 AR 모델의 성능을 모두 낮춘다고 보고, LM1B에는 `bert-base-uncased`, OWT에는 GPT2 토크나이저를 썼다. 신경망은 T5 대신 회전 위치 임베딩을 넣은 DiT(diffusion transformer)다. 12개 층, 은닉 차원 768, 어텐션 헤드 12개이며, 배치 크기 512와 dropout 0.1을 쓰고 AdamW의 학습률을 2,500스텝 동안 3e-4까지 올린 뒤 고정했다.

![OpenWebText 학습 중 SEDD, AR, MDLM의 음의 로그우도 곡선](/assets/img/posts/simple-and-effective-masked-diffusion-language-m/figure3.png){: w="650" }
_그림 2. OWT 1M 스텝 동안의 학습 NLL. 1K 스텝마다 평활화 없이 기록한 값으로, 저자들은 MDLM의 손실 분산이 SEDD보다 작다는 근거로 제시한다. (논문 Figure 3)_

## 새로 열린 토큰이 없으면 건너뛰는 신경망 호출

생성은 모든 위치가 `[MASK]`인 시퀀스에서 시작한다. 식 (7)에 따라 가려진 토큰은 매 스텝 $\frac{\alpha_s-\alpha_t}{1-\alpha_t}$의 확률로 열리고, 열릴 때의 값은 $x_\theta$에서 뽑는다. 이미 열린 토큰은 바뀌지 않는다.

신경망이 시각 $t$를 입력으로 받지 않으면, 시퀀스가 그대로인 동안 출력도 그대로다. 따라서 이전 출력을 재사용할 수 있다.

```text
z = [MASK] * L
cache = None

for i in T..1:
    if MASK not in z:                     # 모두 열렸으면 더 바뀔 토큰이 없음
        break
    t = i / T;  s = (i - 1) / T
    if cache is None:
        cache = x_θ(z)                    # 시간 조건이 없는 모델, [L, K]
    changed = False
    for l where z[l] == MASK:
        if rand() < (α(s) - α(t)) / (1 - α(t)):
            z[l] ~ Cat(cache[l])
            changed = True
    if changed:
        cache = None
```

$\alpha_0$가 정확히 1이 아니면 반복이 끝난 뒤에도 `[MASK]`가 남을 수 있다. 생성모델 정의에 포함된 마지막 단계 $p_\theta(x \mid z_0)$가 이를 채운다.

log-linear 스케줄에서 한 스텝에 새로 열리는 토큰 수의 기댓값은 $L/T$다. $L = 1024$, $T = 10000$이면 약 0.10개이므로 아무 토큰도 열리지 않는 스텝이 많다. 시퀀스 하나만 생성하면, 호출 사이마다 적어도 한 토큰이 열려야 하므로 신경망 호출은 최대 $L$번이다. 배치로 묶으면 그중 한 시퀀스만 바뀌어도 다시 호출해야 해서 캐싱 효과가 줄어든다.

A5000 GPU 한 장에서 64개 표본을 생성하는 데 걸린 시간은 다음과 같다. 캐싱은 배치 크기 1, 나머지는 GPU에 들어가는 최대 배치 크기 16을 사용한 비교다.

| 방법 | $T=5\text{k}$ (분) | $T=10\text{k}$ (분) |
|---|---:|---:|
| SEDD | 85.3 | 155.2 |
| MDLM | 70.3 | 127.9 |
| MDLM + 캐싱 | 40.1 | 60.4 |

논문이 말하는 2배 가속은 $T=10\text{k}$에서 127.9분이 60.4분으로 줄어든 약 2.1배에 해당한다. $T=5\text{k}$에서는 70.3분에서 40.1분으로 약 1.75배다. 캐싱이 줄이는 것은 신경망 호출이며, 스텝마다 수행하는 표본추출은 그대로 남는다.

시간 조건을 제거해도 OWT의 PPL은 나빠지지 않았다. 조건을 넣은 모델이 23.21, 뺀 모델이 23.05다. SEDD는 신경망이 시간에 의존하는 전이율을 모델링하므로 이 캐싱을 쓸 수 없다.

![64개 표본 생성의 벽시계 시간과 생성 perplexity](/assets/img/posts/simple-and-effective-masked-diffusion-language-m/figure2.png){: w="650" }
_그림 3. T를 100, 500, 1000, 5000, 10000으로 바꾸며 비교한 생성 시간과 생성 perplexity. 캐싱 여부와 배치 크기에 따라 같은 품질에 드는 시간이 달라진다. (논문 Figure 2)_

### 앞 블록을 접두어로 고정하는 준자기회귀 생성

Carry-over 덕분에 열린 토큰은 역과정 내내 유지된다. 이를 이용하면 길이 $L$로 학습한 모델로 더 긴 글을 만들 수 있다. 먼저 $L$개 토큰을 생성한 뒤, 뒤쪽 $L-L'$개를 접두어로 고정하고 새 위치 $L'$개를 `[MASK]`로 채워 다시 역확산한다. 이 과정을 반복하는 것이 준자기회귀(semi-autoregressive, SAR) 디코딩이다. 블록 안에서는 확산으로, 블록 사이에서는 순차적으로 생성한다.

비교 대상은 텍스트를 블록 단위로 순차 생성하도록 설계된 확산 모델 SSD-LM이다. 2,048토큰 시퀀스 200개를 3090 GPU 한 장에서 생성하고 GPT-2로 평가했을 때, 생성 perplexity는 SSD-LM이 35.43, MDLM이 27.18이었다. 시퀀스당 시간은 2473.9초와 89.3초로 약 27.7배 차이가 난다. SSD-LM은 25토큰, MDLM은 $L'=512$토큰씩 생성했으므로 이 속도 차이에는 모델과 블록 크기의 차이가 함께 들어 있다.

## LM1B와 OpenWebText에서 AR과의 거리

다음은 LM1B 테스트 PPL의 주요 결과다. 확산 모델의 값은 ELBO로 계산한 상한이다.

| 구분 | 모델 | 파라미터 | PPL |
|---|---|---:|---:|
| AR | OmniNet$_T$ | 100M | 21.5 |
| AR, 재학습 | Transformer (33B 토큰) | 110M | 22.32 |
| AR, 재학습 | Transformer (327B 토큰) | 110M | 20.86 |
| 확산 | D3PM (absorb) | 70M | ≤76.90 |
| 확산 | DiffusionBert | 110M | ≤63.78 |
| 확산 | SEDD (33B 토큰) | 110M | ≤32.79 |
| 확산 | MDLM (33B 토큰) | 110M | ≤27.04 |
| 확산 | MDLM (327B 토큰) | 110M | ≤23.00 |

33B 토큰 조건에서 MDLM의 상한은 27.04로 SEDD의 32.79보다 약 17.5% 낮고, 학습을 327B 토큰까지 늘리면 23.00으로 더 내려간다. OWT에서도 262B 토큰 기준으로 SEDD의 24.10보다 낮은 23.21을 기록했지만, AR의 17.54와는 차이가 있다.

서론은 AR과의 격차를 15~25%로 요약하지만 표의 조합마다 값이 다르다. LM1B 33B 토큰에서는 22.32 대비 27.04로 약 21.1%, 327B 토큰에서는 20.86 대비 23.00으로 약 10.3%, OWT에서는 17.54 대비 23.21로 약 32.3% 높다. 확산 모델 쪽이 상한이므로 실제 격차는 이보다 작을 수 있다.

토큰 수를 읽을 때도 기준을 확인해야 한다. 논문은 확산 모델이 본 토큰 수를 셀 때 마스킹 확률의 기댓값 0.5를 곱한다. 그래서 같은 33B 토큰이 MDLM에서는 1M 스텝, AR에서는 0.5M 스텝이다. OWT 1M 스텝의 토큰 수는 실험 설정에서 262B, 부록의 학습 곡선 설명에서 524B로 적혀 있고, Table 2와 Table 3의 캡션도 각각 262B와 524B를 쓴다. 524B에 0.5를 곱하면 262B가 되므로 계수 적용 여부의 차이로 해석할 수 있다.

OWT로 학습한 모델을 다른 데이터셋에서 그대로 평가한 제로샷 PPL은 데이터셋에 따라 순위가 바뀐다.

| 모델 | PTB | Wikitext | LM1B | Lambada | AG News | Pubmed | Arxiv |
|---|---:|---:|---:|---:|---:|---:|---:|
| AR | 82.05 | 25.75 | 51.25 | 51.28 | 52.09 | 49.01 | 41.73 |
| SEDD | ≤100.09 | ≤34.28 | ≤68.20 | ≤49.86 | ≤62.09 | ≤44.53 | ≤38.48 |
| MDLM | ≤95.26 | ≤32.83 | ≤67.01 | ≤47.52 | ≤61.15 | ≤41.89 | ≤37.37 |

MDLM은 일곱 데이터셋 모두에서 SEDD보다 낮다. AR보다 낮은 것은 Lambada, Pubmed, Arxiv이고 나머지 넷에서는 AR이 앞선다. 저자들은 세 데이터셋이 OWT와 더 멀고, 마스크 복원 목적함수가 도메인 밖 평가에 더 강건할 수 있다는 가설을 제시한다.

## D3PM 재구현의 28.51과 구성 요소 제거 실험

LM1B ablation은 MDLM에서 구성 요소를 위에서부터 차례로 제거한다. 이산시간 모델은 $T=1000$을 쓰며, 표준편차는 평가 시드 5개로 측정했다.

| 구성 | PPL 상한 |
|---|---:|
| MDLM | 27.04 ± .01 |
| 연속시간 제거 | 27.19 ± .07 |
| 추가로 carry-over 제거 | 28.56 ± .15 |
| 추가로 zero masking 제거 | 28.51 ± .15 |

마지막 행은 수학적으로 D3PM과 같은 목적함수다. 기존에 보고된 D3PM의 상한은 70M 파라미터 모델의 76.90인데, 저자들의 재구현에서는 28.51이 나온다. 저자들도 SUBS와 단순화된 목적함수보다 학습 레시피의 기여가 가장 컸다고 정리한다. 다만 이 표는 목적함수의 요소만 제거하므로 모델 크기, 토크나이저, 아키텍처, 수치 안정성, 샘플러가 각각 얼마나 기여했는지는 구분하지 않는다.

SUBS 안에서는 carry-over의 효과가 크다. 이를 제거하면 27.19가 28.56으로 오른다. 두 설정의 확산 항은 형태가 비슷하지만 재구성 항이 다르다. Carry-over가 있으면 $z_{t(0)} = x$일 때 재구성 손실이 0이고, 없으면 이미 보이는 토큰을 다시 맞히는 비용이 상한에 더해진다.

Zero masking은 PPL을 개선하지 않았다. 제거 전 28.56, 제거 후 28.51로 표준편차 범위 안에 있다. 본문 3.2.3절은 각 단순화가 우도를 개선한다고 쓰지만, 5.3절은 이 마지막 단계에 의미 있는 변화가 없다고 설명한다. 표의 값은 후자와 맞는다. Zero masking의 역할은 식 (9)를 교차 엔트로피로 줄이는 데서 찾는 편이 결과와 부합한다.

이산화의 영향은 평가 스텝 수에서도 보인다. 다음은 시간 조건을 제거하고 연속시간 목적함수($T=\infty$)로 학습한 OWT 모델을 유한한 $T$로 평가한 결과다.

| $T$ | 10 | 20 | 50 | 100 | 200 | 500 | 1000 | ∞ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPL 상한 | 42.18 | 30.70 | 25.77 | 24.35 | 23.66 | 23.26 | 23.15 | 23.05 |

$T$가 커질수록 상한이 조여지고, 수백 스텝부터는 변화가 작다. 이는 우도 상한의 결과이며, 같은 $T$에서 생성 품질도 수렴한다는 뜻은 아니다.

## BERT와 Caduceus를 생성모델로 미세조정한 결과

목적함수가 MLM 손실의 가중평균이므로 사전학습된 인코더를 이어서 학습할 수 있다. 논문은 C4로 사전학습한 MosaicBERT를 MDLM 목적함수로 5k 스텝 미세조정했다. 본문 기준으로 사전학습 데이터의 1% 미만이다.

| 모델 | C4 검증 PPL | GLUE 평균 |
|---|---:|---:|
| AR | 22 | 74.88 |
| BERT | ≤78 | 81.62 |
| BERT + MDLM 미세조정 | ≤35 | 82.06 |

생성 PPL의 상한이 78에서 35로 내려가는 동안 GLUE 평균은 유지됐다. 과제별로는 방향이 갈려 CoLA는 54.81에서 57.69로 올랐고 STS-B는 88.41에서 87.48로 내려갔다. AR은 PPL이 가장 낮지만 GLUE 평균도 가장 낮다.

DNA 실험은 양방향 Mamba 기반 인코더 Caduceus를 사용한다. 인간 참조 유전체 HG38에서 확산 방식별로 미세조정한 PPL 상한은 임베딩 위에서 가우시안 확산을 정의하는 Plaid가 3.240, SEDD가 3.216, MDLM이 3.199다. 비슷한 크기의 AR Mamba는 3.067로 더 낮다. 여기서는 10B 토큰으로 사전학습한 뒤 50B 토큰으로 미세조정했으므로, 사전학습 데이터의 1% 미만만 쓴 BERT 실험과 조건이 다르다.

Genomic Benchmarks의 8개 분류 과제에서는 사전학습 MLM과 비교해 결과가 엇갈린다. MDLM 미세조정 후 Human NonTATA Promoters는 0.935에서 0.940으로 올랐고, Mouse Enhancers는 0.810에서 0.795로 내려갔다. 두 차이 모두 표에 함께 적힌 시드별 변동 폭보다 작아 방향을 단정하기는 어렵다. 저자들은 과제 입력이 유전체의 편향된 부분집합일 때 PPL과 분류 성능의 상관이 약해진다고 설명한다.

## 토큰별 독립 가정과 5천 스텝 샘플링의 비용

저자들이 논문 체크리스트에 명시한 한계는 AR 모델보다 성능이 낮다는 점이며, 우도에서는 앞의 LM1B와 OWT 격차로 나타난다. 생성 품질의 비교에는 스텝 수가 함께 들어가야 한다. OWT에서 생성 perplexity가 AR보다 좋아진 것은 $T$가 5k와 10k일 때인데, 모델의 문맥 길이인 1,024토큰보다 스텝 수가 많다. 생성 perplexity는 별도의 언어모델이 표본에 부여한 확률이므로, 테스트 데이터의 PPL에서 AR이 앞서는 결과와 다른 성질을 잰다.

스텝 수를 줄이기 어려운 구조적 이유로는 역과정의 분해 가정을 들 수 있다. $p_\theta(z_s^{1:L} \mid z_t^{1:L})$는 토큰별 분포의 곱이어서, 한 스텝에 여러 토큰이 함께 열리면 그 토큰들 사이의 의존성이 반영되지 않는다. $T=10$에서 PPL 상한이 42.18까지 느슨해지는 결과도 이 해석과 양립한다. 캐싱과 SAR 디코딩은 불필요한 호출과 길이 제약을 다루지만 이 가정 자체를 바꾸지는 않는다.

학습 비용도 우도 비교와 함께 봐야 한다. 논문은 가장 큰 OWT 모델의 학습에 A100 8장으로 2주, LM1B 모델에는 같은 하드웨어로 2일이 걸렸다고 보고한다. 언어 실험의 생성모델은 110M 규모의 LM1B 모델과 12층 OWT 모델이 중심이므로, 더 큰 규모에서 AR과의 격차가 어떻게 변하는지는 이 결과만으로 판단할 수 없다.
