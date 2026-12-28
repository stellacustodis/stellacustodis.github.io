---
title: "KTO: Model Alignment as Prospect Theoretic Optimization"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/kto-model-alignment-as-prospect-theoretic-optimi/
categories:
  - AI
  - Paper Review
tags: [paper-review, kto, alignment, rlhf, preference-optimization, prospect-theory]
description: "DPO와 PPO-Clip을 전망이론의 가치함수로 해석해 HALO라는 손실군을 정의하고, 선호쌍 없이 이진 피드백만으로 LLM을 정렬하는 KTO 손실을 유도한 논문을 식·구현 조건·실험·이론 순으로 정리한다."
related: [direct-preference-optimization-your-language-mod, proximal-policy-optimization-algorithms, training-language-models-to-follow-instructions, reinforcement-learning-from-human-preferences]
paper:
  authors: "Kawin Ethayarajh, Winnie Xu, Niklas Muennighoff, Dan Jurafsky, Douwe Kiela"
  venue: "ICML 2024"
  presentation: "Spotlight"
  institutions: ["Stanford University", "Contextual AI"]
  notable_authors: ["Dan Jurafsky"]
  arxiv: "https://arxiv.org/abs/2402.01306"
---

KTO(Kahneman-Tversky Optimization)는 "이 출력이 바람직한가"라는 이진 신호만으로 LLM을 정렬하는 손실이다. 논문은 DPO와 PPO-Clip을 행동경제학의 전망이론(prospect theory)으로 다시 해석해 human-aware loss(HALO)라는 손실군을 정의하고, 그 틀 안에서 선호쌍이 필요 없는 손실을 유도한다. 1B~30B 규모 실험에서 KTO는 DPO와 비슷하거나 더 나은 결과를 냈지만, 저자들은 모든 상황에서 가장 좋은 HALO는 없다는 결론을 함께 제시한다.

식과 증명은 arXiv v5를 기준으로 한다. 이 판은 증명과 이론 서술을 일부 고치고 보충 실험을 더했으며, 저자들은 실험 결과와 이론적 주장이 출판본과 같다고 밝힌다.

## DPO 손실이 선호쌍을 요구하는 지점

RLHF는 입력 $x$에 대해 $y_w$가 $y_l$보다 선호될 확률을 Bradley-Terry 모델로 가정한다. $r^*$는 선호 뒤에 있는 "참" 보상 함수이고 $\sigma$는 로지스틱 함수다.

$$
p^*(y_w \succ y_l \mid x) = \sigma\bigl(r^*(x,y_w)-r^*(x,y_l)\bigr) \tag{1}
$$

이 확률에 맞춰 보상 모델을 학습한 뒤, 기대 보상에서 기준 모델 $\pi_{\mathrm{ref}}$와의 KL 발산을 $\beta$배 하여 뺀 목적함수를 [PPO](/posts/proximal-policy-optimization-algorithms/) 같은 정책 경사 알고리즘으로 최대화한다. KL 항은 정책 $\pi_\theta$가 보상만 좇다가 문법적인 문장을 잃는 것을 막는다. 이 과정은 생성을 표집해야 해서 느리고, 분산 환경에서 불안정하다. [DPO](/posts/direct-preference-optimization-your-language-mod/)는 특정 조건에서 같은 최적 정책을 복원하는 닫힌 형태의 손실로 이 문제를 줄인다.

$$
\mathcal{L}_{\mathrm{DPO}}(\pi_\theta,\pi_{\mathrm{ref}})
=
\mathbb{E}_{x,y_w,y_l\sim D}
\left[
-\log \sigma\left(
\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-
\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right)
\right] \tag{3}
$$

$\sigma$ 안에는 같은 $x$에 대한 두 출력의 로그비 차이가 들어간다. $y_l$이 없으면 뺄 항이 없으므로 손실을 계산할 수 없다. 실제 서비스에서는 승인·비승인 같은 단일 출력 피드백이 더 풍부하고 싸고 빠르게 모이는 반면, 선호쌍은 상대적으로 드물고 비싸다. 논문은 이 방법들이 왜 잘 작동하는지, 피드백이 꼭 선호 형태여야 하는지를 묻는다.

## 전망이론의 가치함수로 다시 쓴 정렬 손실, HALO

전망이론은 사람이 불확실한 결과를 기댓값대로 평가하지 않는 방식을 정식화한다. Tversky와 Kahneman이 금전 도박 실험에서 제안한 가치함수(value function)는 결과 $z$를 기준점 $z_0$에 대한 이득 또는 손실로 바꿔 평가한다.

$$
v(z;\lambda,\alpha,z_0)
=
\begin{cases}
(z-z_0)^\alpha & \text{if } z\ge z_0\\
-\lambda(z_0-z)^\alpha & \text{if } z<z_0
\end{cases} \tag{4}
$$

$\alpha$는 곡률, 즉 위험 회피를 정하고 $\lambda$는 손실 쪽 기울기, 즉 손실 회피를 정한다. 여러 개인에게서 얻은 중앙값은 $\alpha=0.88$, $\lambda=2.25$다. 이 함수에서 가져올 성질은 기준점의 존재, 이득 구간의 오목성(기준점에서 멀어질수록 둔해지는 민감도), 손실 회피의 세 가지다. 전망이론에는 확률을 왜곡하는 가중함수도 있지만, 사람이 LLM의 전체 확률분포를 보지 못한다는 이유로 논의에서 제외된다.

정렬 문제에서 달러 금액의 자리는 내재 보상(implied reward)이 차지한다.

$$
r_\theta(x,y)=l(y)\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
$$

이 값은 기준 모델에서 현재 정책으로 옮겨 갈 때 출력 $y$의 조건부 놀람(surprisal)이 얼마나 줄었는지를 정규화 인자 $l(y)>0$로 조정한 것이다. HALO는 이 보상을 기준점과 비교하고 가치함수에 통과시킨 형태로 쓸 수 있는 손실이다.

$$
f(\pi_\theta,\pi_{\mathrm{ref}})
=
\mathbb{E}_{x,y\sim D}
\left[
a_{x,y}v_{x,y}
\left(
r_\theta(x,y)-\mathbb{E}_Q[r_\theta(x,Y')]
\right)
\right]
+C_D \tag{6}
$$

$Q(Y'\mid x)$는 기준점을 만드는 출력 분포, $v_{x,y}$는 감소하지 않는 함수, $a_{x,y}$는 0이 아닌 계수, $C_D$는 데이터에만 의존하는 상수다. 데이터 $D$를 고정했을 때 $l, a, v, C_D$는 두 정책과 무관하게 정해져야 하며, $Q$만 정책에 의존할 수 있다.

이 제약에서 HALO의 필요조건 하나가 나온다. 식 (6)에 $\pi_\theta=\pi_{\mathrm{ref}}=\pi$를 넣으면 모든 출력의 $r_\theta$가 0이 되어 $f(\pi,\pi)=\mathbb{E}[a_{x,y}v_{x,y}(0)]+C_D$만 남는다. 어떤 $\pi$를 넣어도 같은 상수여야 한다는 뜻이다. 제어 토큰을 붙여 학습하는 CSFT의 교차 엔트로피와, 최대 마진 손실에 언어 모델링 손실을 더한 SLiC는 $\pi$에 따라 값이 달라지므로 HALO가 아니다.

DPO와 PPO-Clip은 HALO다(정리 3.5). 아래 표는 각 손실을 식 (6)의 구성 요소로 분해한 것이며, KTO 열은 뒤에서 다룰 손실을 같은 형식으로 정리한 것이다.

| 구성 요소 | DPO | PPO-Clip | KTO |
|---|---|---|---|
| $l$ | $\beta$ | $1$ | $1$ |
| 기준점 분포 $Q$ | $y_l$에 놓인 점질량 | $\pi_\theta$와 $\pi_{\mathrm{ref}}$의 혼합 | $\pi_\theta$ |
| $v(z)$ | $\log\sigma(z)$ | $A>0$: $\min(e^z,1+\epsilon)$, $A<0$: $\max(e^z,1-\epsilon)$ | $\sigma(\beta z)$ |
| $a$ | $-1$ | $-A$ | 바람직한 출력 $-\lambda_D$, 아닌 출력 $+\lambda_U$ |

DPO 증명은 $(x,y_l)$을 하나의 확장된 입력으로 묶어, 비선호 출력 $y_l$이 기준점 역할만 하도록 만든다. PPO-Clip 증명은 기준점을 0으로 맞추는 데 핵심이 있다. 토큰 단위 로그비의 기댓값은 $\pi_\theta$ 아래에서 0 이상, $\pi_{\mathrm{ref}}$ 아래에서 0 이하이므로 둘을 적절히 섞으면 정확히 0이 되는 $Q$가 존재한다. 이 논법은 $Q$가 정책에 의존해도 된다는 정의에 기대며, 어드밴티지(advantage) $A$를 고정한 단일 대리 손실 업데이트에 한해 성립한다.

![Kahneman-Tversky 가치함수와 PPO-Clip, DPO가 함의하는 가치함수의 비교](/assets/img/posts/kto-model-alignment-as-prospect-theoretic-optimi/figure1.png){: w="700" }
_그림 1. Kahneman-Tversky 가치함수(빨강)와 PPO-Clip(노랑), DPO(파랑)가 함의하는 가치함수. DPO의 기준점은 비선호 출력의 보상이다_

정의가 $v$에 요구하는 것은 감소하지 않는다는 조건뿐이다. 이득에서 오목하고 손실에서 볼록할 필요는 없으며, DPO의 $\log\sigma$는 전 구간에서 오목하다. 따라서 어떤 손실이 HALO라는 사실만으로 식 (4)의 성질을 모두 갖췄다고 읽을 수는 없다.

## DPO·offline PPO와 SLiC·CSFT를 같은 데이터로 정렬한 결과

HALO라는 분류가 성능과 관련이 있는지 보기 위해 논문은 네 방법을 비교한다. 모델은 Pythia-{1.4B, 2.8B, 6.9B, 12B}와 Llama-{7B, 13B, 30B}, 데이터는 Anthropic-HH·OpenAssistant·SHP의 조합이다. GPT-4-0613이 정렬된 모델의 응답과 SFT 타깃 중 어느 쪽이 유용성·무해성·간결성에서 나은지 판정한다. SFT 타깃의 상당수가 사람이 쓴 글이어서 승률 50%도 넘기 어려운 기준이다.

PPO는 오프라인 데이터만 쓰는 변형이다. $\pi_{\mathrm{old}}$를 갱신하지 않고 $\pi_{\mathrm{ref}}$로 고정하며, 학습된 보상 대신 $y_w$에 +1, $y_l$에 -1을 준다. 안정화를 위해 확률비를 비대칭 구간 [0.25, 4.0]으로 느슨하게 자르고, KL 페널티를 더하고, 가치 헤드를 3층 MLP로 만들어 정책의 계산 그래프에서 분리한다.

![Pythia와 Llama 모델에서 HALO와 비HALO 정렬 방법의 GPT-4 판정 승률](/assets/img/posts/kto-model-alignment-as-prospect-theoretic-optimi/figure2.png){: w="800" }
_그림 2. SFT 타깃 대비 승률에서 50%를 뺀 값. 방법 간 차이는 13B 이상에서만 유의하다_

HALO는 모든 규모에서 비HALO와 같거나 나았지만, 다중 비교를 보정한 뒤 유의한 차이(p < 0.05)는 13B 이상에서만 확인됐다. 승률이 50%와 대등하거나 이를 넘은 것도 HALO로 정렬한 Llama-13B와 30B뿐이다. 7B까지는 정렬 단계가 SFT 대비 거의 이득을 주지 못했다. 저자들은 기반 모델이 더 강하거나 SFT 데이터가 선호 데이터와 덜 비슷했다면 이득이 더 컸을 것으로 본다.

KTO로 이어지는 관찰은 offline PPO에서 나왔다. +1/-1이라는 더미 보상만으로 Llama-30B를 제외한 모든 모델에서 DPO와 비슷한 성능을 냈다. 손실의 귀납적 편향이 적절하면 이진 신호로 충분할 수 있다는 단서지만, 이 방법 자체는 30B에서 DPO에 크게 뒤처지고 하이퍼파라미터에 민감하다.

이 비교는 HALO와 비HALO를 두 개씩 놓고 본 것이어서, 성능 차이가 HALO 소속 자체에서 왔다고 분리해 말하기는 어렵다. 저자들도 HALO가 비HALO보다 범주적으로 낫다고 말할 수는 없다고 적는다.

## 비선호 출력 대신 KL을 기준점으로 두는 KTO 손실

KTO는 식 (4)를 LLM 최적화에 맞게 세 군데 고친다.

- **거듭제곱을 로지스틱 함수로 바꾼다.** 식 (4)의 지수는 최적화 중 수치 불안정을 일으킨다. $\sigma$도 이득에서 오목하고 손실에서 볼록하다. $\beta$가 클수록 가치가 빨리 포화해 이득에서는 위험 회피, 손실에서는 위험 추구가 강해진다.
- **손실 회피 계수 $\lambda$를 $\lambda_D$와 $\lambda_U$로 나눈다.** 각각 바람직한 출력과 바람직하지 않은 출력의 가중치다.
- **기준점을 $y_l$ 하나에서 정책 전체로 바꾼다.** 사람이 $y$의 품질을 가능한 모든 출력과 견주어 판단한다고 가정하면 $Q=\pi_\theta$가 되고, 내재 보상의 기댓값은 KL 발산이 된다. 선호쌍이 필요 없어지는 이유가 여기에 있다.

$$
\mathcal{L}_{\mathrm{KTO}}(\pi_\theta,\pi_{\mathrm{ref}})
=
\mathbb{E}_{x,y\sim D}
\left[\lambda_y-v(x,y)\right] \tag{8}
$$

$$
r_\theta(x,y)=\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)},
\qquad
z_0=\mathrm{KL}\left(\pi_\theta(y'\mid x)\,\|\,\pi_{\mathrm{ref}}(y'\mid x)\right)
$$

$$
v(x,y)
=
\begin{cases}
\lambda_D\,\sigma\bigl(\beta(r_\theta(x,y)-z_0)\bigr)
& \text{if } y\sim y_{\mathrm{desirable}}\mid x\\
\lambda_U\,\sigma\bigl(\beta(z_0-r_\theta(x,y))\bigr)
& \text{if } y\sim y_{\mathrm{undesirable}}\mid x
\end{cases}
$$

$\lambda_y$는 라벨에 따라 $\lambda_D$ 또는 $\lambda_U$다. 식 (8)에 더해진 $\lambda_y$ 항은 손실을 음이 아니게 만드는 역할만 하므로 제거해도 된다. $z=r_\theta(x,y)-z_0$로 두고 $1-\sigma(-t)=\sigma(t)$를 써서 식 (8)을 풀면 표본별 손실이 간단해진다.

$$
\ell_{\mathrm{KTO}}(x,y)=
\begin{cases}
\lambda_D\bigl(1-\sigma(\beta z)\bigr) & \text{desirable}\\
\lambda_U\,\sigma(\beta z) & \text{undesirable}
\end{cases}
$$

바람직한 출력은 $z$를 키우고 바람직하지 않은 출력은 $z$를 줄이는 방향으로 학습된다. 두 경우가 같은 증가 함수 $\sigma(\beta z)$를 공유하고 부호는 계수로 빠지므로, 앞의 표에서 $a$의 부호가 라벨에 따라 갈린다. 논문 본문은 HALO 대응을 설명하면서 $a_{x,y}=-\lambda_y$로만 적지만, 바람직하지 않은 출력의 부호를 가치함수 밖으로 빼 $a_{x,y}$에 흡수할 수 있다는 각주까지 적용하면 그 계수는 $+\lambda_U$가 된다.

$\lambda_D$와 $\lambda_U$는 $z$의 부호가 아니라 라벨에 붙는다. 바람직한 출력은 모두 양의 보상, 아닌 출력은 모두 음의 보상을 갖는 수렴 상태에서는 두 계수가 식 (4)의 $\lambda$에 직접 대응한다. 학습 중에는 바람직한 출력의 $z$가 음수여도 같은 $\lambda_D$가 적용되므로 원래 가치함수의 손실 회피와 다르게 동작한다. 같은 라벨 안에서 $z$의 부호에 따라 가중치를 달리하는 설계는 후속 과제로 남아 있다.

$z_0$는 학습 안정성을 위해 역전파하지 않으며, 표본이 시그모이드의 어느 위치에 놓이는지, 즉 포화 정도만 조절한다. 논문의 직관은 다음과 같다. 모델이 바람직한 출력의 보상을 무딘 방식으로 올리면 KL도 함께 올라 $z$가 제자리에 머문다. $z$를 키우려면 무엇이 그 출력을 바람직하게 만드는지 학습해 KL을 유지하면서 보상을 올려야 한다.

## 짝을 밀어 추정하는 기준점과 마이크로배치 조건

$z_0$를 정의대로 구하려면 $\pi_\theta$에서 출력을 표집해야 하는데, 이는 느리다. KTO는 마이크로배치 안에서 출력을 한 칸씩 밀어 $(x_1,y_2),(x_2,y_3),\dots,(x_m,y_1)$처럼 어긋난 쌍을 만들고 공유 기준점을 추정한다. $j=(i \bmod m)+1$일 때 다음과 같다.

$$
\hat{z}_0
=
\max\left(
0,\,
\frac{1}{m}
\sum_{1\le i\le m}
\log
\frac{\pi_\theta(y_j\mid x_i)}
{\pi_{\mathrm{ref}}(y_j\mid x_i)}
\right)
$$

원래 짝 $y_i$를 쓰지 않는 이유는 그 출력이 의도적으로 고른 좋은 예나 나쁜 예여서 보상의 크기가 대표성을 잃기 때문이다. 0에서 자르는 연산은 분산을 줄이는 대신 상향 편향을 더한다. 추정량은 KL의 편향된 대용물이며, 저자들은 사람도 최근에 본 출력을 과대 반영하는 가용성 휴리스틱을 쓰므로 사람이 인식하는 기준점 역시 편향되어 있을 것이라고 설명한다.

한 마이크로배치의 계산을 순서대로 쓰면 다음과 같다.

```text
입력: 마이크로배치 {(x_i, y_i, label_i)}, i = 1..m, m >= 2
      정책 π_θ, 고정된 기준 모델 π_ref, 계수 β, λ_D, λ_U

# 1) 실제 쌍의 내재 보상: 출력 하나당 스칼라 하나
for i in 1..m:
    r_i = log π_θ(y_i | x_i) - log π_ref(y_i | x_i)

# 2) 어긋난 쌍으로 공유 기준점 추정
for i in 1..m:
    j = (i mod m) + 1
    k_i = log π_θ(y_j | x_i) - log π_ref(y_j | x_i)
z0 = stop_gradient(max(0, mean(k_1..k_m)))

# 3) 라벨별 손실
for i in 1..m:
    z_i = r_i - z0
    if label_i is desirable:
        loss_i = λ_D * (1 - sigmoid(β * z_i))
    else:
        loss_i = λ_U * sigmoid(β * z_i)

return mean(loss_1..loss_m)
```

구현에서 확인할 조건은 네 가지다.

- **로그확률은 출력 시퀀스 전체의 값이다.** 자기회귀 모델에서는 토큰 로그확률의 합이 된다. 토큰 평균을 쓰면 $l(y)$를 출력 길이의 역수로 둔 다른 손실이 된다.
- **기준점에 기울기를 흘리지 않는다.** 어긋난 쌍은 추가 순전파를 요구하지만 역전파 대상은 아니다.
- **자르는 연산은 평균을 낸 뒤 한 번 적용한다.** 쌍마다 0에서 자르면 다른 추정량이 된다.
- **기준점을 0으로 고정해도 되는 조건은 한정적이다.** 바람직한 피드백과 같은 데이터로 SFT를 먼저 하고 그 모델을 $\pi_{\mathrm{ref}}$로 쓰면 추정값이 빠르게 0에 가까워지므로 $\hat z_0=0$으로 두고 계산을 아낄 수 있다. SFT를 하지 않았거나 SFT 데이터가 KTO 데이터의 부분집합이 아니면 추정이 필요하다.

> 한 스텝에서 기준점을 추정하려면 마이크로배치 크기가 2 이상이어야 한다. $m=1$이면 $j=i$가 되어 어긋난 쌍이 만들어지지 않는다. 기울기 누적으로 유효 배치 크기를 키우더라도 기준점은 마이크로배치 단위로 계산된다는 점을 따로 확인해야 한다.
{: .prompt-warning }

## Zephyr-β-SFT에서 KTO 구성 요소를 하나씩 바꾼 결과

Zephyr-β-SFT는 UltraFeedback이 아니라 유사한 데이터인 UltraChat으로 파인튜닝된 모델이다. 아래 표의 SFT 행이 이 기반 모델이고, 나머지 방법은 모두 UltraFeedback을 정확히 1 에폭 학습했다. AlpacaEval 2는 GPT-4 Turbo CoT가 판정한 승률이며, 평가의 표집 온도는 0.7이다.

| 방법 | MMLU (EM) | GSM8K (EM) | HumanEval (pass@1) | BBH (EM) | TydiQA (F1) | AlpacaEval 2 (% Win) | 평균 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT | 57.2 | 39.0 | 30.1 | 46.3 | 36.3 | 6.4 | 35.9 |
| DPO | 58.2 | 40.0 | 30.1 | 44.1 | 36.5 | 7.8 | 36.1 |
| ORPO ($\lambda=0.1$) | 57.1 | 36.5 | 29.5 | 47.5 | 38.5 | 5.0 | 35.7 |
| KTO ($\beta=0.1$, $\lambda_D=1$) | 58.6 | 53.5 | 30.9 | 52.6 | 31.2 | 12.5 | 39.9 |
| KTO (one-y-per-x) | 58.0 | 50.0 | 30.7 | 49.9 | 37.7 | 11.6 | 39.7 |
| KTO ($z_0$ 제거) | 58.5 | 49.5 | 30.7 | 49.0 | 29.0 | 12.1 | 38.1 |
| KTO (전 구간 오목) | 58.3 | 42.5 | 30.6 | 43.2 | 36.6 | 7.4 | 36.4 |
| KTO ($\pi_{\mathrm{ref}}$ 제거, $\lambda_D=1.75$) | 57.5 | 47.5 | 29.5 | 51.6 | 36.8 | 9.7 | 38.8 |
| KTO (위험 중립) | 57.3 | 42.0 | 28.8 | 6.1 | 33.6 | 10.3 | 29.7 |

DPO 대비 KTO의 이득은 GSM8K에서 가장 커서 40.0에서 53.5로 13.5포인트 오른다. MMLU와 HumanEval의 차이는 작고, TydiQA에서는 KTO가 31.2로 SFT의 36.3과 DPO의 36.5보다 낮다.

**기준점.** $z_0$를 0으로 고정하면 BBH가 52.6에서 49.0으로 3.6포인트, GSM8K가 53.5에서 49.5로 4.0포인트 떨어진다. 이 실험은 SFT 데이터와 KTO 데이터가 다르므로, 앞에서 기준점 추정이 필요하다고 한 조건에 해당한다.

**손실 구간의 볼록성.** 손실을 $1-\sigma$ 형태에서 DPO와 같은 $-\log\sigma$ 형태로 바꾸면 가치함수가 전 구간에서 오목해진다. BBH는 52.6에서 43.2로 9.4포인트, GSM8K는 53.5에서 42.5로 11.0포인트 낮아져 DPO에 가까운 수준이 된다. 두 형태는 $z$가 크게 음수인 바람직한 표본을 다르게 취급하는데, 이 차이는 뒤의 기울기 분석과 연결된다.

**포화.** 가치함수를 항등함수로 바꾼 위험 중립 변형은 BBH가 6.1로 무너진다.

**기준 모델.** $\pi_{\mathrm{ref}}$가 모든 출력에 균등한 확률을 준다고 가정하면 기준 모델을 메모리에 올리지 않아도 된다. 정의에 균등분포를 넣으면 $r_\theta$와 $z_0$의 상수항이 서로 소거되어 $r_\theta-z_0$는 $\log\pi_\theta(y\mid x)-\mathbb{E}_{y'\sim\pi_\theta(\cdot\mid x)}[\log\pi_\theta(y'\mid x)]$가 된다. 논문은 이 식을 $\log\pi_\theta(y\mid x)-H(\pi_\theta(y'\mid x))$로 인쇄했지만, $H$를 통상적인 엔트로피 $-\mathbb{E}[\log\pi_\theta]$로 읽으면 정의에서 얻는 부호는 $+H$다. 구현할 때는 기댓값 형태를 기준으로 삼는 편이 안전하다.

이 변형의 평균은 38.8로 표준 KTO의 39.9보다 낮고, $\lambda_D$에 더 민감하다. 논문 본문은 이 변형이 ORPO를 엄격히 능가한다고 쓰지만, 위 표에서는 HumanEval이 29.5로 같고 TydiQA는 36.8로 ORPO의 38.5보다 낮다. 메모리 면에서는 기준 모델이 없고, 출력 $m$개인 KTO 배치가 선호쌍 $m$개, 즉 출력 $2m$개인 ORPO·DPO 배치보다 작다는 이점이 있다.

## 학습률 5e-6, β, λ의 비율을 정하는 기준

논문이 가장 민감하다고 꼽은 하이퍼파라미터는 학습률이다. KTO는 기준점을 뺀 보상의 크기가 DPO보다 훨씬 작은 경향이 있어, 최적 학습률이 보통 DPO의 2~10배다. 8B 규모에서 DPO의 기본값은 5e-7이고 KTO의 권장 시작점은 AdamW 기준 5e-6이다. 학습률이 지나치게 크면 바람직한 출력과 바람직하지 않은 출력의 내재 보상이 함께 떨어진다. 정상이라면 후자만 떨어지고 전자는 유지되거나 올라야 하므로, 두 평균을 따로 기록하면 진단에 쓸 수 있다. 논문의 비교 실험은 별도 언급이 없는 한 모든 방법에 DPO 기본 학습률과 RMSProp을 적용했으므로 이 권장값과 구분해야 한다.

UltraFeedback 정렬에서 권장된 설정은 다음과 같다. AdamW, 유효 배치 크기 32, 기울기 노름 상한 10, $\lambda_D=\lambda_U=1$에서 탐색한 값이며, 일반적인 배치 크기로는 8~128이 권장된다.

| 모델 | 방법 | 학습률 | $\beta$ | AlpacaEval (LC) | BBH | GSM8K (8-shot) |
|---|---|---:|---:|---:|---:|---:|
| Llama-3 8B | SFT+KTO | 5e-6 | 0.05 | 10.59 | 65.15 | 60.20 |
| Llama-3 8B | KTO | 5e-6 | 0.10 | 11.25 | 65.26 | 57.92 |
| Llama-3 8B (LoRA) | SFT+KTO | 5e-6 | 0.05 | 11.14 | 64.46 | 59.97 |
| Llama-3 8B Instruct | KTO | 5e-6 | 0.25 | 18.86 | 64.28 | 76.42 |
| Qwen2.5 3B Instruct | SFT+KTO | 5e-6 | 0.10 | 13.01 | 32.39 | 61.11 |
| Qwen2.5 3B Instruct | KTO | 5e-6 | 0.50 | 16.63 | 20.41 | 60.35 |

$\beta$는 0.1이 대체로 무난하다. 같은 데이터로 이미 파인튜닝한 모델에는 [0.01, 0.10), 이미 정렬을 거쳐 성능이 좋은 기준 모델에는 (0.10, 0.50] 구간이 권장된다. 지표 사이의 교환은 남는다. Qwen2.5 3B Instruct에서 SFT 없이 $\beta=0.50$을 쓴 설정은 AlpacaEval이 16.63으로 SFT+KTO의 13.01보다 높지만, BBH는 20.41로 SFT+KTO의 32.39보다 낮다.

$\lambda_D$와 $\lambda_U$는 바람직한 예시 수 $n_D$와 그렇지 않은 예시 수 $n_U$를 고려해 정한다.

$$
\frac{\lambda_D n_D}{\lambda_U n_U}
\in
\left[1,\frac{3}{2}\right] \tag{9}
$$

바람직한 예시와 그렇지 않은 예시가 1:10이면 $\lambda_U=1$, $\lambda_D\in[10,15]$가 된다. 이 구간은 경험적으로 정한 것이다. 독성 방지처럼 나쁜 출력을 피하는 일이 더 중요한 과제에서는 $\lambda_D n_D<\lambda_U n_U$가 나을 수 있다고 저자들은 덧붙인다.

Zephyr 실험에서 $\lambda_U=1$로 고정하고 $\beta$와 $\lambda_D$를 바꾼 결과는 민감도를 보여준다.

| 설정 | MMLU | GSM8K | HumanEval | BBH |
|---|---:|---:|---:|---:|
| $\beta=0.1$, $\lambda_D=1$ | 58.6 | 53.5 | 30.9 | 52.6 |
| $\beta=0.01$ | 57.3 | 54.0 | 33.2 | 49.8 |
| $\beta=0.50$ | 58.3 | 45.0 | 32.7 | 51.8 |
| $\lambda_D=0.50$ | 57.4 | 47.0 | 32.2 | 30.5 |
| $\lambda_D=0.75$ | 58.3 | 52.0 | 30.3 | 50.6 |
| $\lambda_D=1.33$ | 58.5 | 52.0 | 32.8 | 45.4 |
| $\lambda_D=2.00$ | 58.1 | 43.0 | 32.1 | 45.3 |

선호쌍을 그대로 쪼개면 $n_D=n_U$이므로 $\lambda_D=1.33$은 식 (9)의 구간 안에 있다. 그런데도 BBH는 52.6에서 45.4로 7.2포인트 낮아지고, HumanEval은 30.9에서 32.8로 오른다. 부록의 데이터 불균형 실험에서도 가장 좋은 유효 비율은 SHP·HH·OASST에서 4:3, UltraFeedback에서 1:1로 갈렸다. 식 (9)는 탐색 범위로 쓰고, 최종값은 데이터셋과 목표 지표에 맞춰 확인하는 편이 안전하다.

## SFT를 건너뛴 Llama와 바람직한 예시 90%를 버린 Llama-7B

앞의 HALO 비교와 같은 승률 평가에서 SFT+KTO는 1B~30B 전 구간에서 SFT+DPO와 경쟁력 있는 결과를 냈다. SFT 없이 비교하면 Llama-{7B, 13B, 30B}에서 KTO가 DPO보다 높았고, 다중 비교 보정 후 유의한 차이(p < 0.01)는 7B와 30B에서 확인됐다. Pythia 계열에서는 두 방법 사이에 유의한 차이가 없었다. 저자들은 차이가 생기려면 최소한의 모델 용량이 필요하다고 해석한다.

![Pythia와 Llama 모델에서 offline PPO, DPO, KTO의 SFT 유무별 GPT-4 판정 승률](/assets/img/posts/kto-model-alignment-as-prospect-theoretic-optimi/figure3.png){: w="800" }
_그림 3. SFT 유무에 따른 offline PPO·DPO·KTO의 승률에서 50%를 뺀 값. 오차 막대는 90% 이항 신뢰구간이다_

Llama-13B와 30B에서는 KTO만 적용한 모델이 SFT+KTO와 경쟁력 있는 결과를 냈으며, 시험한 정렬 방법 중 이런 양상을 보인 것은 KTO뿐이다. 논문은 응답 길이를 원인 후보로 든다. SFT 없이 DPO를 적용하면 응답 길이가 크게 늘고 대화 전체를 지어내는 경향이 있지만, KTO는 평균 길이를 대체로 유지한다는 것이다. 제시된 길이 분포는 Llama-7B에서 잰 것이므로 13B와 30B의 결과에 대해서는 간접적인 근거다.

![Llama-7B에서 SFT, DPO, SFT+DPO, KTO, SFT+KTO의 응답 길이 분포 상자 그림](/assets/img/posts/kto-model-alignment-as-prospect-theoretic-optimi/figure4.png){: w="700" }
_그림 4. Llama-7B의 응답 길이 분포. SFT 없이 DPO를 적용했을 때 길이가 크게 늘어난다_

이 실험들의 KTO 데이터는 선호쌍 $n$개를 $2n$개 예시로 쪼갠 것이다. $y_w$를 바람직한 출력, $y_l$을 바람직하지 않은 출력으로 간주하는 변환이며, 저자들도 이를 순진한 가정이라고 적는다. 둘 다 좋거나 둘 다 나쁜 쌍에서는 라벨이 실제 품질과 어긋날 수 있다.

KTO가 쌍 구조에서 암묵적인 이득을 얻었을 가능성을 배제하려고 논문은 두 가지를 더 시험한다. 먼저 Llama-7B에서 바람직한 예시를 점차 버렸다. 90%를 버려 비율이 1:10이 되고 $\lambda_U=1$, $\lambda_D=13.33$으로 보정한 경우에도 DPO보다 높은 성능을 유지했다.

![바람직한 예시와 바람직하지 않은 예시의 비율을 바꾸며 정렬한 Llama-7B의 KTO 승률](/assets/img/posts/kto-model-alignment-as-prospect-theoretic-optimi/figure5.png){: w="700" }
_그림 5. 왼쪽 가로축은 바람직하지 않은 예시 하나당 바람직한 예시 수, 오른쪽은 그 반대다. 가로 파선은 1:1 비율로 정렬한 DPO의 승률이며, 비율이 가장 작은 지점에서는 KTO도 이 선 아래로 내려간다_

다음으로 Mistral-7B를 OpenAssistant로 정렬하면서 입력마다 출력을 하나만 남겼다(one-y-per-x). 학습 데이터는 72% 줄어든다.

| 방법 | SFT 타깃 대비 승률 (GPT-4 판정) |
|---|---:|
| Mistral-7B (정렬 전) | 0.525 ± 0.037 |
| Mistral-7B + DPO | 0.600 ± 0.037 |
| Mistral-7B + KTO (모든 출력) | 0.652 ± 0.036 |
| Mistral-7B + KTO (입력당 출력 하나) | 0.631 ± 0.036 |
| Mistral-7B-Instruct | 0.621 ± 0.031 |

점추정치는 입력당 출력 하나만 쓴 KTO도 DPO보다 높지만, 90% 신뢰구간은 겹친다. 모든 출력을 쓴 KTO와 DPO의 차이도 GPT-4 판정에서는 유의하지 않았다.

사람 평가에서는 차이가 더 컸다. OpenAssistant 테스트 프롬프트 256개를 뽑은 뒤 전문 지식이 필요한 질문을 건너뛰어 방법마다 214개씩 비교한 결과, KTO의 승률은 72.9% ± 5.3, DPO는 62.1% ± 5.7이었고 이 차이는 p < 0.05에서 유의했다. 사람 판정과 GPT-4 판정의 일치율은 KTO에서 68.7%, DPO에서 65.9%였다.

## 포화하는 기울기와 모순된 선호에서 갈리는 DPO와 KTO

one-y-per-x에서도 KTO가 앞선다면 데이터 효율만으로는 설명이 부족하다. 논문은 세 가지 이론적 결과를 제시한다.

### 너무 쉽거나 너무 어려운 표본은 기울기가 사라진다

$z_0$를 상수로 두고 표본 손실을 미분하면 다음과 같다. $d(y)$는 바람직한 출력에서 $-1$, 아닌 출력에서 $+1$이다.

$$
\nabla_\theta \ell_{\mathrm{KTO}}(x,y)
=
d(y)\lambda_y\sigma(\beta z)\bigl(1-\sigma(\beta z)\bigr)\beta\nabla_\theta\log\pi_\theta(y\mid x) \tag{10}
$$

$d(y)$는 확률을 올릴지 내릴지를, $\sigma(\beta z)(1-\sigma(\beta z))$는 표본의 영향력을 정한다. $\lVert\nabla_\theta\log\pi_\theta(y\mid x)\rVert$가 유계이면 $z\to\pm\infty$에서 이 가중치가 0이 되어 기울기가 사라진다(명제 4.1). 유계 가정이 없으면 로그확률의 기울기가 가중치의 감소를 상쇄할 수 있어 결론이 보장되지 않는다.

DPO와의 차이는 식 (3)에서 $\sigma$의 인자를 $u$로 두고 미분하면 보인다. $-\log\sigma(u)$의 도함수는 $-(1-\sigma(u))$이므로, 모델이 라벨과 정반대로 판단하는 $u\to-\infty$에서 크기가 최대인 1에 가까워진다. DPO는 가장 어긋난 표본에 가장 큰 가중치를 주고 KTO는 그런 표본을 사실상 무시한다. 바람직하다고 표시됐는데 내재 보상이 크게 음수인 예시가 라벨 오류라면 KTO의 동작이 유리하다. 반대로 어렵지만 필요한 표본이라면 과소적합을 부른다. 논문은 완화책으로 $\beta$를 낮추고 에폭을 늘리는 방법을 제안한다.

$\beta$를 낮추는 효과는 식 (10)의 가중치에서 읽을 수 있다. $\beta z$가 0 근처에 머물면 $\sigma(\beta z)(1-\sigma(\beta z))$는 표본과 거의 무관하게 $\tfrac{1}{4}$에 가까워진다. 이때 바람직한 출력만 있는 데이터에서 KTO의 기울기는 SFT의 교차 엔트로피 기울기 $-\nabla_\theta\log\pi_\theta(y\mid x)$에 거의 일정한 배율을 곱한 값이 된다.

부록의 보조 실험이 이 설정에 해당한다. SFT에 쓸 데이터와 같은 바람직한 예시만으로 $\lambda_D=1$인 KTO를 적용하자, $\beta=0.01$에서는 GSM8K 1.5, BBH 33.4로 SFT의 1.0, 33.2와 비슷했다. $\beta=0.1$에서는 GSM8K가 12.5로 높고 BBH가 29.5로 낮아 SFT와 갈렸다. 저자들은 $\beta$가 작으면 기준 모델에 덜 묶이기 때문이라고 설명한다. 모든 지표가 같아지는 것은 아니어서 AlpacaEval 2 승률은 $\beta=0.01$에서도 5.31로 SFT의 7.17보다 낮았다. SFT의 GSM8K가 앞의 Zephyr 표에서는 39.0, 이 실험에서는 1.0으로 크게 다르므로 두 실험의 수치를 직접 비교할 수는 없다.

### 선호 확률이 같아도 가치 분포는 다를 수 있다

정리 4.2는 보상 $r_a^*$에 입력에만 의존하는 항 $h(x)$를 더한 $r_b^*$를 비교한다. 두 보상은 같은 최적 정책과 같은 Bradley-Terry 선호 분포를 만든다. 정책에서는 $h(x)$가 분배함수에 흡수되고, 선호 확률에서는 두 출력의 차이를 구할 때 소거되기 때문이다. 그러나 $z_0(x)$를 고정하고 $h(x)=c\neq0$으로 두면 $\sigma(\beta(r_a^*+c-z_0))$와 $\sigma(\beta(r_a^*-z_0))$는 모든 곳에서 다르다. 선호 가능도만으로는 전망이론적 가치를 식별할 수 없다는 결론이다. 저자들은 이 결과가 자동 평가보다 사람 평가에서 KTO와 DPO의 격차가 더 큰 현상을 설명하는 데 도움이 될 수 있다고 본다.

결론은 기준점 고정 가정에 기댄다. 식 (6)처럼 기준점을 같은 보상의 기댓값으로 다시 계산하면 $\mathbb{E}_Q[r_a^*+h(x)]=\mathbb{E}_Q[r_a^*]+h(x)$가 되어 $h(x)$가 상쇄되고 가치 차이도 사라진다.

### 다수가 고른 출력을 DPO가 덜 생성할 수 있는 조건

입력 $x$의 출력이 $y_a$와 $y_b$뿐이고, 비율 $p\in(0.5,1)$는 $y_a$를, $1-p$는 $y_b$를 선호한다고 하자. 여기서 $r_\theta$는 KTO에서처럼 $l=1$인 로그비다. DPO 손실을 $u=\beta(r_\theta(x,y_a)-r_\theta(x,y_b))$로 미분해 0으로 두면 $\sigma(u)=p$이고, 최적 정책은 다음을 만족한다.

$$
\pi_\theta^*(y_a\mid x)
=
\left(\frac{p}{1-p}\right)^{1/\beta}
\cdot
\frac{\pi_{\mathrm{ref}}(y_a\mid x)}{\pi_{\mathrm{ref}}(y_b\mid x)}
\cdot
\pi_\theta^*(y_b\mid x)
$$

DPO는 두 출력의 보상 차이를 선호 비율에 맞춘다. 생성 확률에는 기준 모델의 비율이 그대로 곱해지므로 $p^{1/\beta}\pi_{\mathrm{ref}}(y_a\mid x)<(1-p)^{1/\beta}\pi_{\mathrm{ref}}(y_b\mid x)$이면 보상은 $y_a$가 높아도 생성 확률은 소수 의견인 $y_b$가 높다(정리 4.3). 같은 $p$에서 $\beta$가 작을수록 지수 $1/\beta$가 커져 이 조건은 성립하기 어려워진다. $p$가 0.5에 가깝고 기준 모델이 $y_b$로 크게 치우친 최악의 경우를 다루는 결과다.

KTO에서는 같은 데이터의 손실을 $\lambda_D=\lambda_U=\lambda$로 두고 $\delta=\log\frac{\pi_\theta(y_a\mid x)}{\pi_\theta(y_b\mid x)}$로 미분한다. $s_a$와 $s_b$는 각 출력의 $\sigma(1-\sigma)$ 값이며, 기준점은 업데이트 동안 고정한다.

$$
\frac{\partial\mathcal{L}_{\mathrm{KTO}}}{\partial\delta}
=-\beta\lambda(2p-1)
\left[\pi_\theta(y_b\mid x)s_a+\pi_\theta(y_a\mid x)s_b\right]<0
$$

$2p-1>0$이고 대괄호 안이 양수이므로 경사하강은 이 조건에서 항상 다수가 선호한 $y_a$의 상대 확률을 올린다. 두 주장의 대상은 다르다. DPO 쪽은 최적 정책에 관한 진술이고 KTO 쪽은 업데이트 방향에 관한 진술이다. 이 도함수의 부호가 모든 유한한 $\delta$에서 음수라는 점을 보면, 두 출력 설정의 KTO에는 선호 비율 $p$를 반영하는 유한한 정지점이 없다고 해석할 수 있다.

## 피드백의 형태·잡음·제공자 구성에 따른 KTO의 적용 범위

피드백이 처음부터 이진이고 특히 두 클래스가 불균형하면 KTO가 자연스러운 선택이다. 선호쌍이 있다면 잡음과 비이행성(intransitivity)의 정도가 기준이 된다. 둘 다 충분히 적으면 KTO의 과소적합 위험 때문에 DPO가 더 나을 것이라고 논문은 예상한다. 여러 사람의 피드백이 섞인 SHP·OpenAssistant 같은 공개 데이터는 반대 조건에 가깝고, 저자들은 이를 KTO가 실험에서 DPO와 대등하거나 앞선 이유로 든다. 잡음의 양을 직접 조절해 두 방법이 역전되는 지점을 찾은 실험은 제시되지 않으므로, 이 기준은 이론 분석에 기댄 지침으로 읽는 것이 적절하다.

피드백을 준 사람의 구성도 결과에 영향을 준다. 논문의 영향 진술은 SHP·HH·OASST를 포함한 정렬 데이터가 전체 인구를 대표하지 않는 집단의 선호를 담고 있으며, 이를 보정하지 않으면 편향이 하류 모델로 전파될 수 있다고 경고한다. 손실 중립 설정의 KTO는 모순된 피드백을 다수 쪽으로 해소하는데, 저자들은 이 방식이 많은 공정성 이론과 맞지 않는다고 인정한다. 사용자의 선호는 다시 모델의 영향을 받으므로, KTO로 정렬한 모델이 대규모로 배포되면 선호가 동질화될 위험도 있다. 반면 이진 피드백은 수집 장벽이 낮아 과소대표된 집단의 의견을 모으고 사용자마다 다른 모델을 제공하기 쉽게 만들 수 있다. 이 가능성을 살리려면 수집 대상을 실제로 넓혀야 하며, 손실을 바꾸는 것만으로 대표성이 확보되지는 않는다고 해석할 수 있다.

KTO가 빌려 온 가치함수는 금전 도박에 관한 것이다. 저자들은 사람이 글의 상대적 품질을 인식하는 방식이 이와 거의 확실히 다르다고 보고, 언어에 맞는 가치함수와 기준점 분포를 미해결 문제로 남긴다. 점수형 피드백, 온라인 데이터, 다른 모달리티도 후속 과제다. 특히 출력 공간에 명시적 분포를 내지 않는 모델에는 $\log\pi_\theta(y\mid x)$에 의존하는 현재 손실을 그대로 적용하기 어렵다. 정렬된 모델을 실제 환경에 배치해 HALO 간의 장단점을 평가하는 일도 남아 있다.
