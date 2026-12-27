---
title: "From Pixels to Tokens: A Systematic Study of Latent Action Supervision for Vision-Language-Action Models"
seo_title: "VLA 잠재 행동 감독 논문 리뷰: 네 가지 전략 비교"
date: 2026-12-27 10:00:00 +0900
permalink: /posts/from-pixels-to-tokens-a-systematic-study-of-late/
categories:
  - AI
  - Paper Review
tags: [paper-review, vla, latent-action, robotics, vq-vae, imitation-learning]
description: "잠재 행동을 VLA 학습에 넣는 네 가지 감독 전략을 같은 베이스라인에서 비교한 논문이다. 장기 작업에는 이미지 기반, 복잡한 제어에는 행동 기반 잠재 행동이 유리했다는 결과와 그 예외를 정리한다."
related: [openvla-an-open-source-vision-language-action-mo, neural-discrete-representation-learning, world-models-as-native-latent-action-models, co-evolving-latent-action-world-models]
paper:
  authors: "Yihan Lin, Haoyang Li, Yang Li, Haitao Shen, Yihan Zhao, Chao Shao, Jing Zhang"
  venue: "Proceedings of the 43rd International Conference on Machine Learning, PMLR 306, 2026"
  arxiv: "https://arxiv.org/abs/2605.04678"
---

비전-언어-행동(vision-language-action, VLA) 모델에 잠재 행동(latent action)을 감독 신호로 넣는 연구는 여럿이지만, 방법마다 백본과 행동 디코더까지 달라 성능 차이의 원인을 가리기 어렵다. 이 논문은 Qwen3-VL-2B 기반의 동일한 베이스라인에 네 가지 감독 전략을 올려 LIBERO, RoboTwin 2.0, 실제 로봇 팔에서 비교한다.

저자들의 결론은 작업 유형과 잠재 행동 종류의 대응 관계다. 영상 변화에서 뽑은 잠재 행동은 장기 작업과 장면 변화에, 행동 궤적에서 뽑은 잠재 행동은 제어가 복잡한 작업에 유리했다. 통합 방식 중에서는 비전-언어 모델(VLM)이 이산 잠재 토큰을 직접 예측하게 하는 방식이 가장 효과적이었다고 보고한다. 다만 작업별 수치에는 이 대응에서 벗어나는 칸이 있어, 적용 범위를 함께 읽어야 한다.

## LAPA와 UniVLA의 점수만으로 감독 방식을 고를 수 없는 이유

VLA 학습 데이터에는 행동 공간이 서로 다른 로봇 데이터와 사람 영상이 섞인다. 같은 숫자 벡터라도 플랫폼마다 뜻이 다르므로 그대로 합치면 행동의 의미가 충돌한다. 잠재 행동은 시각 전이나 원시 행동에서 움직임을 추상화해, 이질적인 데이터에 공통으로 쓸 중간 표현을 만들려는 시도다.

이 표현을 VLA에 넣는 방식은 갈린다. UniVLA와 IGOR는 백본이 잠재 행동을 예측하고 별도 디코더가 이를 행동으로 바꾼다. Moto-GPT와 villa-x는 백본 안에서 잠재 행동과 행동을 함께 생성한다. 연속 행동을 통합 잠재 공간으로 압축하는 계열도 있다.

문제는 잠재 행동의 종류, 통합 방식, VLA 구조가 한꺼번에 바뀐다는 점이다. LIBERO 평균 성공률은 LAPA가 65.7%, UniVLA가 95.2%다. 둘 다 7B 모델이고 영상에서 잠재 행동을 배우지만, LAPA는 사전학습 뒤 잠재 행동 헤드를 행동 헤드로 교체하고 UniVLA는 잠재 행동을 행동으로 바꾸는 디코더를 따로 학습한다. 이 격차를 감독 방식 하나의 효과로 읽을 수는 없다.

논문은 VLM 토큰 공간과 행동 공간 사이의 매핑 방향으로 설계를 둘로 나눈다. 궤적 정규화(regularizing the trajectory)는 이미지 기반 잠재 행동을 상위 수준의 시각 계획으로 써서 VLM을 유도한다. 목표 공간 통합(unifying the target space)은 연속 행동을 이산 토큰으로 바꿔 VLM이 다룰 수 있는 예측 목표로 만든다. 비교 대상은 잠재 행동 모델 자체의 우열이 아니라 이를 VLA 학습에 넣는 방식이다.

![잠재 행동을 쓰는 VLA 파이프라인과 두 관점, 네 전략의 개요](/assets/img/posts/from-pixels-to-tokens-a-systematic-study-of-late/figure1.jpg){: w="700" }
_그림 1. 왼쪽은 공통 VLA 파이프라인, 오른쪽은 매핑 방향에 따라 나눈 두 관점과 네 가지 감독 전략이다._

## 32스텝 뒤 장면을 복원하는 토큰과 행동 청크를 복원하는 토큰

두 잠재 행동 모델은 모두 벡터 양자화(vector quantization, VQ)를 쓰는 오토인코더, 즉 [VQ-VAE](/posts/neural-discrete-representation-learning/) 계열이다. 정책 학습과 같은 데이터로 학습하거나 미세조정한 뒤, VLA 학습 중에는 고정한다.

| 항목 | 이미지 기반 | 행동 기반 |
|---|---|---|
| 입력 | 관측 $o_t$, $o_{t+\delta}$ ($\delta=32$) | 행동 청크 $a_t \in \mathbb{R}^{H\times m}$ |
| 토큰 수 | 시점당 $P=4$개 | 시점당 1개, 청크당 $H$개 |
| 코드북 크기 | 16 | 256 |
| 임베딩 차원 | 128 | 128 |
| 복원 대상 | 미래 관측 | 행동 청크 |
| 학습 | OXE로 사전학습된 UniVLA 모델을 미세조정 | 벤치마크별로 별도 학습 |

여기서 $H$는 한 번에 예측하는 행동 청크 길이, $m$은 행동 차원이다.

### 이미지 기반: 두 프레임의 차이를 네 토큰에 압축

$$
\begin{cases}
c_t^{\mathrm{img}} = E_\theta([o_t; o_{t+\delta}]), & c_t^{\mathrm{img}} \in \mathbb{R}^d,\\
z_t^{\mathrm{img}} = \mathrm{VQ}(c_t^{\mathrm{img}}), & z_t^{\mathrm{img}} \in \{1,\ldots,K_{\mathrm{img}}\}^{P},\\
\hat{o}_{t+\delta} = D_\theta([o_t; e(z_t^{\mathrm{img}})])
\end{cases}
\tag{1}
$$

디코더 $D_\theta$는 현재 관측 $o_t$를 이미 받는다. 따라서 코드북 임베딩 $e(z_t^{\mathrm{img}})$가 추가로 전달해야 하는 정보는 $o_t$에서 $o_{t+\delta}$로 가는 변화다. 토큰 4개와 크기 16의 코드북이라는 좁은 병목이 이 변화를 압축하게 만든다. 손실은 재구성 항, 코드북을 인코더 출력 쪽으로 옮기는 코드북 항, 인코더 출력을 선택된 코드에 묶는 커밋먼트(commitment) 항으로 이루어진다.

화면의 변화가 모두 로봇의 행동에서 나오지는 않는다. UniVLA 구조는 잠재 표현을 제어 가능한 성분과 불가능한 성분으로 나누며, 저자들은 여기에 약한 행동 감독을 더한다. 무작위로 고른 5%의 데이터에서 양자화 이전 표현 $c_t^{\mathrm{img}}$로 실제 행동을 회귀하고, 이 손실에 가중치 1.0을 준다. 이 회귀 헤드는 잠재 행동 모델을 학습할 때만 쓰고 정책 학습에서는 버린다.

### 행동 기반: 주파수와 시간 축을 함께 보는 토크나이저

$$
\begin{cases}
c_t^{\mathrm{act}} = E_\phi(a_t), & c_t^{\mathrm{act}} \in \mathbb{R}^{H \times d},\\
z_t^{\mathrm{act}} = \mathrm{VQ}(c_t^{\mathrm{act}}), & z_t^{\mathrm{act}} \in \{1,\ldots,K_{\mathrm{act}}\}^{H},\\
\hat{a}_t = D_\phi(e(z_t^{\mathrm{act}})), & \hat{a}_t \in \mathbb{R}^{H \times m}
\end{cases}
\tag{2}
$$

인코더는 행동 시퀀스에 FFT의 실수부와 허수부를 이어 붙여 청크 전체의 느린 추세를 넣는다. 이어서 커널 크기 3, 팽창률 1·2·4인 1D 합성곱 세 층이 인접 시점의 빠른 변화를 잡고, 2층 Transformer 인코더가 청크 전체를 통합한다. 디코더는 시점마다 독립적으로 적용되는 작은 MLP다.

원문 식 (16)의 커밋먼트 항에 식 (17)을 대입하면 학습 목표는 다음과 같다.

$$
\mathcal{L}_{\mathrm{act}}
= \left\|\hat{a}_t-a_t^*\right\|_2^2
+ \lambda_{\mathrm{mask}}\mathcal{L}_{\mathrm{mask}}
+ \beta\left\|\mathrm{sg}[z_q]-c_t^{\mathrm{act}}\right\|_2^2
$$

$z_q=e(z_t^{\mathrm{act}})$는 양자화된 임베딩, $\mathrm{sg}$는 그래디언트 차단이며, $\lambda_{\mathrm{mask}}=0.1$, $\beta=0.25$다. 코드북은 지수이동평균(EMA)으로 갱신하므로 별도의 코드북 손실이 없다. 가운데 항은 잠재 일관성 손실이다.

$$
\mathcal{L}_{\mathrm{mask}}
= \sum_{h\in\mathcal{M}}
\left\|E_{\phi}(\tilde{a}_t)_h-E_{\phi}(a_t^*)_h\right\|_2^2
\tag{18}
$$

잠재 시점의 일부를 비율 0.15로 가린 뒤 행동 $\tilde{a}_t$로 디코딩하고, 이를 다시 인코딩해 가려진 위치 $\mathcal{M}$에서 원래 잠재값과 맞춘다. 디코더가 시점별 MLP이므로 가려진 시점의 정보를 디코더가 이웃에서 끌어올 수는 없다. 구조만 놓고 보면 이 손실은 재인코딩 단계가 주변 시점으로부터 가려진 잠재값을 추론하도록 압력을 준다고 해석할 수 있다. 저자들은 이 항을 토큰화를 안정시키는 정규화로 설명하며, 모델 자체는 최고 성능보다 통제된 비교를 위해 설계했다고 밝힌다.

![FFT와 시간 합성곱, 무작위 마스킹을 쓰는 행동 기반 잠재 행동 모델](/assets/img/posts/from-pixels-to-tokens-a-systematic-study-of-late/figure2.png){: w="700" }
_그림 2. 행동 기반 토크나이저의 구조. LA-Tok이 예측할 정답 토큰이 여기서 나온다._

## 플레이스홀더 배치와 손실만 바꾼 네 전략

모든 전략은 같은 VLM과 행동 헤드를 쓴다. VLM의 원래 가중치는 고정하고, 모든 선형층에 붙인 [LoRA](/posts/lora-low-rank-adaptation-of-large-language-model/)(랭크 64, 알파 16)와 행동 헤드를 학습한다. 입력은 224×224 이미지들과 언어 지시, 그리고 행동을 채울 자리인 플레이스홀더 토큰이다.

$$
\begin{aligned}
h_t^{\mathrm{act}} / h_t^{\mathrm{latent}}
&= \mathrm{Agg}\left(\{\nu_t^{(k)}\}_{k \in \mathcal{K}_{\mathrm{layers}}}\right),\\
\hat{a}_{t:t+H-1}
&= f_{\mathrm{head}}\left([h_t^{\mathrm{img}}; h_t^{\mathrm{act}}; s_t]\right)
\end{aligned}
\tag{3}
$$

$\nu_t^{(k)}$는 층 $k$의 플레이스홀더 은닉 상태이고, $\mathrm{Agg}$는 VLM 뒤쪽 절반 층의 상태를 층 차원으로 쌓는다. 행동 헤드는 여기에 이미지 토큰 표현 $h_t^{\mathrm{img}}$와 로봇의 고유수용 상태(proprioceptive state) $s_t$를 더해 행동 청크를 한 번에 회귀한다.

$$
\begin{aligned}
\mathcal{L}_{\mathrm{action}}
&= \mathbb{E}_t\left[\sum_{\tau=0}^{H-1}
\left\|\hat{a}_{t+\tau}-a^{*}_{t+\tau}\right\|_2^2\right],\\
\mathcal{L}
&= \mathcal{L}_{\mathrm{action}}+\lambda\mathcal{L}_{\mathrm{latent}}
\end{aligned}
\tag{4}
$$

$\mathcal{L}_{\mathrm{action}}$은 최종 출력을 실제 행동에 맞추고, $\mathcal{L}_{\mathrm{latent}}$는 VLM 내부 표현에 추가 제약을 건다. $\lambda=0$이면 베이스라인이다. 네 전략의 차이는 두 번째 항의 정답과 위치, 그리고 플레이스홀더 배치에 있다.

| 전략 | 감독 정답 | 잠재 플레이스홀더 | 행동 플레이스홀더 | 감독 위치 | 손실 | $\lambda$ |
|---|---|---:|---:|---|---|---:|
| Baseline | 없음 | 0 | $H$ | 없음 | 없음 | 0 |
| LA-Align (S1) | $c^{\mathrm{img}}$ | 0 | $H$ | 29개 층 중 17번째 | 음의 코사인 유사도 | 1.0 |
| LA-Direct (S2) | $z^{\mathrm{img}}$ | $P\times H$ | 0 | 마지막 층 | 교차 엔트로피 | 0.1 |
| LA-Cond (S3) | $z^{\mathrm{img}}$ | $P\times H$ | $H$ | 마지막 층의 잠재 구간 | 교차 엔트로피 | 0.1 |
| LA-Tok (S4) | $z^{\mathrm{act}}$ | $H$ | 0 | 마지막 층 | 교차 엔트로피 | 0.1 |

$\lambda$가 다른 것은 손실의 크기를 맞추기 위해서다. 코사인 손실은 값의 범위가 제한되어 작고, 토큰 단위 교차 엔트로피는 대체로 더 크다고 저자들은 설명한다.

![베이스라인과 네 가지 VLM 감독 전략의 구조](/assets/img/posts/from-pixels-to-tokens-a-systematic-study-of-late/figure3.png){: w="800" }
_그림 3. 플레이스홀더의 종류와 감독 신호가 들어가는 위치가 전략마다 다르다. (b)~(e)에 그려지지 않은 모듈은 (a)와 같다._

### 은닉 상태를 맞추는 LA-Align

$$
\mathcal{L}_{\mathrm{latent}}
= -\mathbb{E}_t\left[\mathcal{S}\left(\phi_{\mathrm{align}}(\nu_t^{(k)}), c_t^{\mathrm{img}}\right)\right]
\tag{5}
$$

선형 투영 $\phi_{\mathrm{align}}$이 VLM 은닉 상태를 잠재 행동 임베딩 공간으로 옮기고, 코사인 유사도 $\mathcal{S}$가 방향을 맞춘다. 플레이스홀더 수와 행동 헤드 입력은 베이스라인과 같다. 양자화 이전의 연속 임베딩을 쓰므로 VLM이 코드북 인덱스를 맞힐 필요는 없다.

### 토큰을 맞히는 LA-Direct와 LA-Tok

$$
\pi_{\mathrm{vlm}}\left(z_{t:t+H-1}^{\mathrm{img}} \mid o_t,\ell\right)
= \mathrm{Softmax}\left(\phi_{\mathrm{explicit}}\left(\nu_t^{(N_{\mathrm{layer}})}\right)\right)
\tag{6}
$$

$$
\mathcal{L}_{\mathrm{latent}}
= -\sum_{h=0}^{H-1}
\log \pi_{\mathrm{vlm}}\left(z_{t+h}^{\mathrm{img}*} \mid o_t,\ell\right)
\tag{7}
$$

$\ell$은 언어 지시, $\phi_{\mathrm{explicit}}$은 코드북 인덱스의 로짓을 내는 선형 헤드다. 이 모델은 예측 토큰을 입력으로 되먹이지 않고 한 번의 순전파로 모든 위치를 처리한다. 선형 헤드를 위치마다 적용한다고 두고 식 (7)을 토큰 단위로 풀어쓰면 다음과 같다.

$$
\mathcal{L}_{\mathrm{latent}}
= -\sum_{h=0}^{H-1}\sum_{p=1}^{P}
\log\left[\mathrm{Softmax}\left(\phi_{\mathrm{explicit}}\left(\nu_{t,(h,p)}^{(N_{\mathrm{layer}})}\right)\right)\right]_{z_{t+h,p}^{\mathrm{img}*}}
$$

LIBERO에서는 플레이스홀더 32개가 각각 16개 코드 중 하나를 고르는 분류 문제가 된다. LA-Tok은 같은 목적함수에서 정답을 $z_t^{\mathrm{act}}$로 바꾼 것이다. 시점당 토큰이 하나이므로 $p$에 대한 합이 사라지고, 후보는 256개가 된다.

행동 헤드가 받는 값은 예측된 코드의 임베딩이 아니라 플레이스홀더 은닉 상태를 모은 $h_t^{\mathrm{latent}}$다.

$$
\hat{a}_{t:t+H-1}
= f_{\mathrm{head}}\left([h_t^{\mathrm{img}}; h_t^{\mathrm{latent}}; s_t]\right)
\tag{8}
$$

이산화는 손실에만 작용하고 행동 경로는 연속으로 남는다. 추론할 때 토큰을 고르거나 잠재 행동 모델을 실행할 필요가 없는 이유다.

### 계획 뒤에 행동 자리를 두는 LA-Cond

$$
\hat{a}_{t:t+H-1}
= f_{\mathrm{head}}\left([h_t^{\mathrm{img}}; h_t^{\mathrm{latent}}; h_t^{\mathrm{act}}; s_t]\right)
\tag{9}
$$

잠재 플레이스홀더를 앞에, 행동 플레이스홀더를 뒤에 두고 인과적 어텐션 마스크(causal attention mask)로 의존 방향을 정한다. 행동 자리는 앞의 잠재 자리를 볼 수 있지만 반대는 막힌다. 잠재 구간에는 식 (7)의 손실이 걸리고, 행동 헤드는 두 구간을 모두 받는다.

### 전략 분기를 담은 학습 스텝

아래 의사코드는 원문 식 (3)~(10)과 플레이스홀더 구성을 한 흐름으로 옮긴 것이다. `vlm`, `agg`, `f_head`는 논문의 모듈을 가리키는 이름이며 실제 라이브러리 호출이 아니다.

```python
# (잠재 플레이스홀더 수, 행동 플레이스홀더 수, λ)
LAYOUT = {
    "baseline": (0,     H, 0.0),
    "align":    (0,     H, 1.0),
    "direct":   (P * H, 0, 0.1),
    "cond":     (P * H, H, 0.1),
    "tok":      (H,     0, 0.1),
}

def train_step(o_t, instr, s_t, a_star, target, strategy):
    n_lat, n_act, lam = LAYOUT[strategy]

    # nu[k]: 층 k의 플레이스홀더 상태, (n_lat + n_act, d_hidden)
    # 잠재 자리가 행동 자리보다 앞에 온다
    h_img, nu = vlm(o_t, instr, n_placeholders=n_lat + n_act)

    h_lat = agg([nu[k][:n_lat] for k in LATTER_HALF]) if n_lat else None
    h_act = agg([nu[k][n_lat:] for k in LATTER_HALF]) if n_act else None
    a_hat = f_head(h_img, h_lat, h_act, s_t)      # (H, m), None은 입력에서 제외

    loss_action = ((a_hat - a_star) ** 2).sum()
    if strategy == "baseline":
        return loss_action

    if strategy == "align":                       # target: 연속 임베딩 c_img
        loss_latent = -cosine(phi_align(nu[ALIGN_LAYER]), target)
    else:                                         # target: 코드 인덱스 (n_lat,)
        # phi: 식 (6)의 phi_explicit 또는 식 (10)의 phi_tok
        logits = phi(nu[LAST_LAYER][:n_lat])      # (n_lat, K)
        loss_latent = cross_entropy_sum(logits, target)

    return loss_action + lam * loss_latent
```

추론에서는 `a_hat`까지만 계산한다. 구현할 때 확인할 지점은 다음과 같다.

- **손실의 합과 평균**: 식 (7)은 시점에 대한 합이다. 청크 길이는 LIBERO가 8, RoboTwin이 25이므로 합으로 구현하면 항의 수가 벤치마크마다 달라진다. 평균으로 바꾸면 $\lambda=0.1$의 실질적인 세기도 바뀐다.
- **정렬 대상의 shape**: 식 (1)은 $c_t^{\mathrm{img}}\in\mathbb{R}^d$로 쓰지만, 부록 D.2는 네 토큰이 각각 128차원 임베딩에 대응한다고 설명한다. 이를 $H$개의 플레이스홀더와 어떻게 짝짓는지는 식 (5)만으로 정해지지 않는다.
- **에피소드 끝부분**: 행동 토크나이저는 청크가 짧으면 마지막 행동을 반복해 채운다. 이미지 쪽은 32스텝 뒤의 관측이 필요하므로, 그 프레임이 없는 구간의 처리도 정해야 한다.

## LIBERO-Long에서는 시각 전이가, RoboTwin 2.0에서는 행동 토큰이 앞선다

LIBERO는 작업당 50회 롤아웃으로 평가하고, 그중 LIBERO-Long이 여러 단계를 잇는 장기 조작을 대표한다. RoboTwin 2.0은 단일 팔과 양팔 협응을 포함한 4개 작업을 쓴다. 아래는 LIBERO 성공률(%)이며, 이 절의 표에서 굵은 값은 표에 실은 다섯 행 가운데 최고치다.

| 방법 | Spatial | Object | Goal | Long | 평균 |
|---|---:|---:|---:|---:|---:|
| Baseline | 96.6 | 97.2 | 92.8 | 85.8 | 93.1 |
| LA-Align | **97.4** | 98.6 | **97.2** | 94.8 | 97.0 |
| LA-Direct | 97.2 | 98.6 | 95.8 | **96.6** | **97.1** |
| LA-Cond | 97.0 | 99.4 | 95.8 | 94.2 | 96.6 |
| LA-Tok | 97.0 | **100.0** | 92.2 | 92.6 | 95.5 |

Spatial과 Object는 베이스라인도 96%를 넘어 차이가 작다. 전략을 가르는 열은 Long이다. 베이스라인 85.8%에 비해 이미지 기반 세 전략은 94.2% 이상이고, LA-Tok은 92.6%다. LA-Tok은 Goal에서 92.2%로 베이스라인 92.8%보다 낮아, 이 표에서 유일하게 베이스라인을 밑도는 칸을 남긴다. 참고로 7B 모델인 OpenVLA-OFT의 평균도 97.1%지만, 선행 방법의 수치는 각 논문에서 가져온 것이라 같은 조건의 비교는 아니다.

RoboTwin 2.0 성공률(%)에서는 순서가 바뀐다.

| 방법 | Move PlayingCard Away | Place Container Plate | Move Can Pot | Pick Dual Bottles | 평균 |
|---|---:|---:|---:|---:|---:|
| Baseline | 73 | 86 | 46 | 37 | 60.5 |
| LA-Align | 78 | 88 | 55 | 61 | 70.5 |
| LA-Direct | 76 | **96** | 64 | 51 | 71.8 |
| LA-Cond | 76 | 89 | 52 | **78** | 73.8 |
| LA-Tok | **89** | 89 | **70** | 64 | **78.0** |

LA-Tok의 평균은 78.0%로 베이스라인 60.5%보다 17.5%p 높다. 저자들은 연속 행동을 토큰으로 이산화하면 더 구조화된 감독 신호가 되어 복잡한 운동을 배우기 쉬워진다는 가설을 제시한다. 작업별로는 예외가 있다. Pick Dual Bottles에서는 LA-Cond가 78%로 LA-Tok의 64%를 앞서고, Place Container Plate에서는 LA-Direct가 96%로 가장 높다.

장기 작업에서 이미지 기반이 유리한 이유로 저자들은 시각 상태 전이에 대한 감독을 든다. 두 모델이 보는 시간 범위도 이 설명과 양립한다. LIBERO의 행동 청크는 8스텝인데 이미지 기반 토큰은 32스텝 뒤의 장면까지 반영하므로 간격이 4배다. 다만 이는 설정값에 근거한 해석이며, $\delta$를 바꿔 확인한 비교는 제시되지 않는다.

### 네 그릇 쌓기와 낯선 배치에서의 물체 옮기기

실제 로봇 실험은 7자유도 JAKA 단일 팔에서 작업당 시연 50개로 학습하고, 모델과 작업마다 10회씩 평가했다. 그릇 쌓기의 시연 50개는 2·3·4개 설정에 20·15·15개로 나뉜다. 그릇 쌓기와 얼룩 닦기는 부분 완료를 반영한 0~100점 척도다.

![JAKA 로봇의 그릇 쌓기와 얼룩 닦기 점수](/assets/img/posts/from-pixels-to-tokens-a-systematic-study-of-late/figure4.jpg){: w="800" }
_그림 4. 그릇 2·3·4개 쌓기와 얼룩 닦기의 작업별 점수, 그리고 네 작업의 평균 점수._

얼룩 닦기에서는 베이스라인이 이미 89점이고, LA-Align과 LA-Cond, LA-Tok이 92점, LA-Direct가 98점이다. 그림에서 이 패널만 세로축이 60부터 시작하므로 막대 길이의 차이가 실제보다 커 보인다. 그릇 쌓기에서는 개수에 따라 순위가 바뀐다. 2개에서는 LA-Tok이 92점으로 가장 높고, 3개에서는 LA-Direct가 88점, LA-Tok이 83점이다. 가장 긴 4개 쌓기에서는 LA-Direct 79점, LA-Cond 67점, LA-Tok 65점, LA-Align 53점, 베이스라인 48점이다. LA-Direct의 우위는 장기 작업 가설과 맞지만, 행동 기반인 LA-Tok이 이미지 기반인 LA-Align보다 높다. 이 작업의 순위는 잠재 행동의 종류만으로 설명되지 않는다.

집어서 옮기기는 망고, 스펀지, 병 세 물체로 평가했다. 분포 내(in-domain, ID) 조건은 학습 때와 비슷한 배치이고, 분포 외(out-of-domain, OOD) 조건은 배치를 바꾸고 처음 보는 방해 물체를 넣는다. 점수는 집기와 놓기에 0.5점씩 주는 부분 점수를 0~100으로 환산한 값이다. 부록 F.2에는 이진 성공률이라는 설명도 함께 있지만, 롤아웃별 표에는 0.5점이 기록되어 있다.

| 방법 | ID 평균 | OOD 평균 | 전체 |
|---|---:|---:|---:|
| Baseline | 77 | 17 | 47 |
| LA-Align | 80 | 57 | 68 |
| LA-Direct | **83** | 67 | **75** |
| LA-Cond | 77 | **70** | 73 |
| LA-Tok | **83** | 50 | 67 |

ID 평균은 베이스라인과 LA-Cond의 77점에서 LA-Direct와 LA-Tok의 83점 사이에 모여 있고, 격차는 배치가 바뀌는 OOD에서 벌어진다. OOD에서 네 전략은 모두 50점 이상이고, 이미지 기반 세 전략은 모두 LA-Tok보다 높다.

부록의 세부 점수는 LA-Tok이 OOD의 어느 단계에서 실패하는지 보여준다. 망고와 스펀지에서 집기 점수는 모두 1.0이지만 놓기 점수는 각각 0.2와 0.4다. LA-Cond의 놓기 점수는 두 물체 모두 0.8이다. 두 물체에 한하면 LA-Tok은 잡는 동작을 유지했으나 바뀐 배치에서 목표 위치에 놓는 단계가 약했다고 읽을 수 있다. 병은 양상이 다르다. 집기와 놓기를 나눠 기록하지는 않았지만 5회 중 3회가 0점이므로, 집기부터 실패한 롤아웃이 더 많다. 물체별 ID와 OOD는 각각 5회뿐이라 작은 점수 차이에 큰 의미를 두기는 어렵다.

## 연속 회귀로 바꾸면 LIBERO-Goal이 베이스라인 아래로 내려간다

VLM이 잠재 행동을 직접 예측하는 두 전략에서, 정답을 이산 토큰 대신 연속 임베딩으로 바꾼 비교가 있다. (C)로 표시한 연속형은 마지막 층의 플레이스홀더 상태에서 2층 MLP와 평균제곱오차(MSE) 손실로 $c^{\mathrm{img}}$ 또는 $c^{\mathrm{act}}$를 회귀한다.

| 방법 | Spatial | Object | Goal | Long | 평균 |
|---|---:|---:|---:|---:|---:|
| Baseline | 96.6 | 97.2 | 92.8 | 85.8 | 93.1 |
| LA-Direct(C) | 95.4 | 97.0 | 90 | 95.2 | 94.4 |
| LA-Direct | 97.2 | 98.6 | 95.8 | 96.6 | 97.1 |
| LA-Tok(C) | 95.6 | 98.4 | 87.6 | 91.6 | 93.3 |
| LA-Tok | 97.0 | 100.0 | 92.2 | 92.6 | 95.5 |

평균은 두 전략 모두 이산형이 높다. LA-Direct는 97.1% 대 94.4%, LA-Tok은 95.5% 대 93.3%다. 연속형의 약점은 Goal에서 두드러져, 90%와 87.6%로 모두 베이스라인 92.8%에 못 미친다. 반면 Long에서는 연속형도 95.2%와 91.6%로 베이스라인 85.8%를 넘는다. 장기 작업의 이득 상당 부분은 이산화 이전에 잠재 행동이라는 감독 정보에서 나온다고 볼 수 있다. 이 비교에서는 정답의 형태와 함께 예측 헤드와 손실 함수도 바뀌므로, 차이를 이산성 하나에 귀속하기는 어렵다.

### 직접 예측이 가장 낫다는 결론의 적용 범위

저자들은 LA-Direct가 LIBERO와 실제 로봇에서, LA-Tok이 RoboTwin에서 선두라는 점을 들어 직접 예측을 가장 효과적인 방식으로 꼽는다. 실제 로봇의 조작 작업 평균은 LA-Direct 87점, LA-Tok 83점, LA-Cond 78점, LA-Align 76점, 베이스라인 69점이다.

그러나 직접 예측이라는 조건만으로 상위권이 보장되지는 않는다. LA-Tok은 LIBERO 평균 95.5%와 집어서 옮기기 전체 67점에서 네 전략 중 가장 낮다. LA-Direct도 RoboTwin 평균은 71.8%로 LA-Cond의 73.8%보다 낮으며, 저자들 역시 복잡한 환경에서는 LA-Cond의 결합 모델링이 유리할 수 있다고 인정한다. LIBERO 평균에서 LA-Direct 97.1%와 LA-Align 97.0%의 차이도 작다. 작업에 맞는 잠재 행동을 고른 다음에 직접 예측을 우선 검토하라는 지침으로 읽는 편이 수치에 가깝다.

### 플레이스홀더 길이, 정렬 층, 5% 행동 라벨의 영향

LA-Direct와 LA-Cond는 플레이스홀더가 길어 VLM의 계산량도 늘어난다. 그 효과를 분리하려고 저자들은 감독 없이 길이만 맞춘 베이스라인을 만들었다. LIBERO 기준으로 LA-Direct는 32개, LA-Cond는 40개다.

| 방법 | Long | 평균 |
|---|---:|---:|
| Baseline | 85.8 | 93.1 |
| Baseline(PH-Direct) | 85.8 | 91.9 |
| LA-Direct | 96.6 | 97.1 |
| Baseline(PH-Cond) | 88.4 | 94.0 |
| LA-Cond | 94.2 | 96.6 |

길이만 LA-Direct에 맞추면 Long은 85.8% 그대로이고 평균은 91.9%로 오히려 내려간다. LA-Cond 길이에서는 Long이 88.4%로 조금 오르지만 94.2%에는 미치지 못한다. 늘어난 토큰 자리는 감독 신호가 있을 때 성능으로 이어졌다.

LA-Align은 정렬하는 층에 민감하다. LIBERO 평균은 기본 설정인 중후반 층에서 97.0%, 마지막 층에서 95.0%, 초기 층에서 91.6%다. 초기 층 정렬은 베이스라인 93.1%보다 낮다. 저자들은 초기 층은 의미 추상화가 부족하고, 마지막 층은 저수준 제어에 특화되었을 가능성이 있다고 설명한다.

이미지 기반 잠재 행동 모델에서 5% 행동 감독을 빼도 LA-Align, LA-Direct, LA-Cond의 LIBERO 평균은 96.8%, 96.9%, 96.7%로 베이스라인 93.1%보다 높다. 논문은 모든 변형에서 일관된 하락이 있었다고 쓰지만, LA-Cond의 평균은 감독이 있을 때 96.6%, 없을 때 96.7%로 떨어지지 않았다. 하락이 세 전략 모두에서 나타나는 곳은 Long이다. LA-Align은 94.8%에서 94.0%로, LA-Direct는 96.6%에서 94.8%로, LA-Cond는 94.2%에서 92.8%로 낮아졌다.

## 10개 작업을 섞으면 베이스라인의 Move Can Pot은 44%에서 13%로 떨어진다

여러 작업을 한 모델로 학습하면 작업 간 간섭으로 일부 성능이 떨어지는 부정 전이(negative transfer)가 생길 수 있다. 저자들은 RoboTwin 2.0의 10개 작업에서 베이스라인과 LA-Cond를 비교했다. 단일 작업 학습은 작업마다 별도 모델을 8,000스텝, 공동 학습은 한 모델을 총 60,000스텝 학습한다. 앞의 4개 작업 실험과는 학습 설정이 달라 수치를 직접 비교할 수 없다.

| 작업 | Baseline 단일 | Baseline 공동 | LA-Cond 단일 | LA-Cond 공동 |
|---|---:|---:|---:|---:|
| Beat Block Hammer | 12 | 76 | 47 | 85 |
| Click Bell | 39 | 44 | 33 | 78 |
| Grab Roller | 48 | 92 | 42 | 97 |
| Lift Pot | 72 | 91 | 60 | 94 |
| Move Can Pot | 44 | 13 | 32 | 63 |
| Move PlayingCard Away | 60 | 49 | 69 | 80 |
| Pick Dual Bottles | 34 | 34 | 38 | 54 |
| Pick Diverse Bottles | 14 | 40 | 10 | 53 |
| Place Container Plate | 23 | 83 | 70 | 93 |
| Place A2B Left | 8 | 14 | 26 | 48 |
| 평균 | 35.4 | 53.6 | 42.7 | 74.5 |

베이스라인은 평균이 오르는 동안 Move Can Pot과 Move PlayingCard Away에서 성능이 떨어지고, Pick Dual Bottles는 제자리다. LA-Cond는 10개 작업이 모두 오르며, 공동 학습 점수도 모든 작업에서 베이스라인보다 높다. 공동 학습 평균은 74.5%로 베이스라인 53.6%보다 20.9%p 높다. LA-Cond의 단일 작업 대비 상승폭 31.8을 논문은 상대 이득이라고 부르지만, 74.5%에서 42.7%를 뺀 값이므로 실제로는 퍼센트포인트 차이다.

단일 작업 학습에서는 양상이 다르다. LA-Cond의 평균은 더 높지만 Click Bell, Grab Roller, Lift Pot, Move Can Pot, Pick Diverse Bottles에서는 베이스라인보다 낮다. 부정 전이는 각 방법의 단일 작업 점수를 기준으로 판정하므로, 출발점이 낮으면 하락이 드러날 여지도 작다. 그래도 공동 학습의 절대 점수가 모두 높다는 사실은 남으며, 이 실험이 지지하는 이득은 작업을 섞은 조건에서 가장 분명하다. 비교한 전략은 LA-Cond 하나이므로 다른 세 전략도 같은 양상을 보이는지는 이 표로 알 수 없다.

## 절반 지점의 94.0%는 데이터 효율인가, 학습 속도인가

논문은 데이터가 적을 때도 잠재 행동 감독이 유리하다고 보고한다. LA-Tok은 데이터의 50%로 LIBERO-Long에서 94.0%를 기록해 같은 지점에서 80%인 베이스라인을 14.0%p 앞섰고, LIBERO-Goal에서는 33%로 86.5%에 도달했다는 것이다.

![LIBERO 네 스위트의 학습 곡선](/assets/img/posts/from-pixels-to-tokens-a-systematic-study-of-late/figure8.png){: w="700" }
_그림 8. LIBERO 네 스위트의 성공률 곡선. 왼쪽 위 Spatial, 오른쪽 위 Object, 왼쪽 아래 Goal, 오른쪽 아래 Long이며, 가로축 이름은 Training Steps (%)다._

본문은 이 비율을 학습 데이터의 양으로 설명하지만, 그림 8의 가로축은 학습 스텝의 비율이고 캡션도 학습 곡선이라고 적는다. 데이터를 줄인 실험이라면 표본 효율의 근거가 되고, 전체 데이터로 학습하던 중간 시점이라면 수렴 속도의 근거가 된다. 두 결론은 다르므로 인용하기 전에 실험 설정을 확인해야 한다. 어느 쪽이든 LA-Tok의 LIBERO-Long 성공률은 100% 지점에서 92.6%로 절반 지점의 94.0%보다 낮아, 이 스위트에서는 비율을 더 늘려도 추가 이득이 나타나지 않았다.

그림의 마지막 지점이 표와 어긋나는 곳도 있다. LA-Align은 Object와 Goal에서 베이스라인(97.2%, 92.8%)과 겹치는 위치에서 끝나지만, 앞의 LIBERO 표에는 98.6%와 97.2%로 적혀 있다.

## 행동 공간이 다른 로봇을 섞는 조건은 아직 검증되지 않았다

저자들이 밝힌 한계는 세 가지다. 네 전략이 가능한 모든 잠재 행동 감독을 포괄하지 않고, 더 강한 잠재 행동 모델을 쓰면 전략 간 격차가 커질지 줄어들지 알 수 없으며, 실제 로봇 평가는 단일 팔 플랫폼 하나에 그친다.

실험 구성에서 따라 나오는 제약도 있다. 논문의 출발점은 로봇마다 다른 행동 공간이지만, 행동 기반 토크나이저는 벤치마크마다 따로 학습하고 공동 학습도 한 벤치마크 안의 작업을 섞는다. 서로 다른 로봇이나 사람 영상을 한 정책에 섞었을 때의 이득은 이 결과에서 바로 끌어낼 수 없다.

이미지 기반과 행동 기반의 비교에도 여러 요인이 함께 들어 있다. 이미지 쪽은 OXE로 사전학습된 모델에서 출발하고, 시점당 토큰 수와 코드북 크기도 다르다. 두 계열의 차이는 입력 모달리티만의 효과가 아니라 이 구현 조합의 차이로 보는 편이 안전하다. $\lambda$에 대한 민감도도 RoboTwin의 LA-Tok에서만 확인했다. 0.1, 0.2, 0.5에서 평균은 각각 78.0%, 76.0%, 76.3%다.

비용은 주로 학습 쪽에 생긴다. 잠재 행동 모델을 먼저 준비하고 정답 토큰을 만들어야 하며, 행동 기반 모델은 배치 128로 50,000스텝을 학습한다. 추론은 모든 전략이 한 번의 순전파로 끝나지만, LA-Direct와 LA-Cond는 플레이스홀더가 길어진다. LA-Tok은 길이가 베이스라인과 같은 $H$다. 행동 라벨의 유무도 선택 기준이 된다. 식 (2)의 토크나이저에는 행동 궤적이 필요하지만 식 (1)의 모델은 관측 쌍만으로 학습할 수 있고, 5% 행동 감독을 뺀 실험에서도 이미지 기반 전략의 이득은 대부분 유지됐다.
