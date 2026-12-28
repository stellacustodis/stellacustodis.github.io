---
title: "Diffusion Model Alignment Using Direct Preference Optimization"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/diffusion-model-alignment-using-direct-preferenc/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, dpo, preference-learning, text-to-image]
description: "언어 모델의 DPO를 확산 경로의 우도비로 확장해 노이즈 예측 오차 네 개의 손실로 정리하고, SDXL-1.0 base를 사람의 선호 쌍으로 직접 미세조정한 Diffusion-DPO 리뷰."
related: [direct-preference-optimization-your-language-mod, sdxl-improving-latent-diffusion-models-for-high, flow-grpo-training-flow-matching-models-via-onli, diffusionnft-online-diffusion-reinforcement-with]
paper:
  authors: "Bram Wallace, Meihua Dang, Rafael Rafailov, Linqi Zhou, Aaron Lou, Senthil Purushwalkam, Stefano Ermon, Caiming Xiong, Shafiq Joty, Nikhil Naik"
  venue: "CVPR 2024"
  institutions: ["Salesforce Research", "Stanford University"]
  notable_authors: ["Stefano Ermon"]
  arxiv: "https://arxiv.org/abs/2311.12908"
---

Diffusion-DPO는 언어 모델의 직접 선호 최적화(Direct Preference Optimization, DPO)를 텍스트-이미지 확산 모델로 옮긴 학습 방법이다. 확산 모델에서는 이미지 한 장의 우도를 계산할 수 없으므로 확산 경로 전체의 우도비로 문제를 바꾸고, 그 결과를 노이즈 예측 오차 네 개의 차이로 정리한다. 저자들은 Pick-a-Pic v2의 선호 쌍 851,293개로 [SDXL](/posts/sdxl-improving-latent-diffusion-models-for-high/)-1.0 base를 미세조정했고, 이 모델은 PartiPrompts 사람 평가의 전반적 선호 질문에서 원래 SDXL-base를 상대로 70.0%의 비율로 선호되었다.

## 프롬프트 어휘가 넓어지면 보상 최대화가 흔들리는 이유

언어 모델은 사전학습 뒤에 사람의 선호를 반영하는 정렬(alignment) 단계를 거치지만, 확산 모델은 대부분 이 단계 없이 학습되거나 고품질 이미지·캡션 데이터로 한 번 더 미세조정하는 데 그쳤다. 선호나 보상을 직접 쓰는 선행 방법은 세 갈래로 나뉜다.

- **강화학습 방식(DDPO, DPOK)**: 디노이징 과정을 정책으로 보고 보상을 최대화한다. 보충자료에 따르면 두 방법이 효과를 보인 프롬프트 수는 각각 10개 미만과 1000개 미만이며, 프롬프트가 늘면 성능이 떨어진다.
- **보상 역전파 방식(DRaFT, AlignProp)**: 생성 과정을 통해 보상 모델의 기울기를 역전파한다. 열린 어휘에서도 동작하지만 미분 가능한 보상만 쓸 수 있고, 과하게 학습하면 모드 붕괴(mode collapse)가 생긴다.
- **추론 시점 최적화(DOODL)**: 모델은 그대로 두고 생성할 때마다 잠재 변수를 최적화한다. 추론 비용은 자릿수가 달라질 만큼 커진다.

저자들이 정리한 비교는 다음과 같다. 발산 제어(divergence control)는 학습된 분포가 기준 모델에서 벗어나는 정도를 목적함수 안에서 조절하는지를 뜻한다.

| 방법 | 열린 어휘 | 추론 비용 동일 | 발산 제어 |
|---|:---:|:---:|:---:|
| DPOK | ✗ | ✓ | ✓ |
| DDPO | ✗ | ✓ | ✗ |
| DOODL | ✓ | ✗ | ✗ |
| DRaFT, AlignProp | ✓ | ✓ | ✗ |
| Diffusion-DPO | ✓ | ✓ | ✓ |

강화학습 방식이 넓은 어휘에서 약해지는 원인을 저자들은 기울기의 형태에서 찾는다. DDPO의 정책 기울기에서 보상 $r(c,x_0)$는 $\nabla_\theta\log p_\theta(x_{t-1}\mid x_t,c)$에 곱해지는 가중치다. 보상이 원래 높게 나오는 프롬프트가 기울기를 지배할 수 있고, 보상이 낮은 프롬프트의 생성물은 무시되거나 억제된다. DPO는 **같은 프롬프트에서 나온 두 이미지**를 비교하므로 프롬프트마다 다른 보상의 절대 크기가 학습 신호에 들어오지 않는다. 저자들은 Pick-a-Pic에서 공개 구현으로 DDPO도 학습해 보았으나, 여러 하이퍼파라미터에서 기준 모델보다 PickScore가 오르지 않았다고 보고한다.

## 이미지 확률 대신 확산 경로에 거는 선호 목적함수

프롬프트를 $c$, 선호된 이미지와 선호되지 않은 이미지를 $x_0^w$, $x_0^l$로 쓴다. $\sigma(\cdot)$는 시그모이드 함수이고, 뒤에 등장하는 $\sigma_t$는 시점 $t$의 노이즈 계수로 서로 다른 기호다. 출발점은 선호 확률을 잠재 보상 $r$의 차이로 나타내는 Bradley-Terry 모델이다.

$$
p_{\mathrm{BT}}(x_0^w \succ x_0^l\mid c)=\sigma\!\left(r(c,x_0^w)-r(c,x_0^l)\right) \tag{3}
$$

인간 피드백 강화학습(Reinforcement Learning from Human Feedback, RLHF)은 이 보상을 최대화하면서 기준 모델 $p_{\mathrm{ref}}$와의 KL 발산을 $\beta$로 벌한다.

$$
\max_{p_\theta}\;\mathbb{E}_{c\sim\mathcal{D}_c,\,x_0\sim p_\theta(x_0\mid c)}\left[r(c,x_0)\right]-\beta\,\mathbb{D}_{\mathrm{KL}}\left[p_\theta(x_0\mid c)\,\Vert\,p_{\mathrm{ref}}(x_0\mid c)\right] \tag{5}
$$

이 문제의 최적해는 $p_{\mathrm{ref}}$를 $\exp(r/\beta)$로 재가중한 분포이며, 이를 $r$에 대해 풀면 보상이 우도비로 표현된다.

$$
r(c,x_0)=\beta\log\frac{p_\theta^*(x_0\mid c)}{p_{\mathrm{ref}}(x_0\mid c)}+\beta\log Z(c) \tag{7}
$$

분배함수 $Z(c)$는 계산하기 어렵지만 프롬프트에만 의존한다. 식 (7)을 식 (3)에 넣으면 두 이미지의 $\beta\log Z(c)$가 서로 지워지고, 보상 모델을 따로 학습하지 않고도 $p_\theta$를 분류 손실로 직접 학습할 수 있다. 여기까지가 [언어 모델의 DPO](/posts/direct-preference-optimization-your-language-mod/)다.

확산 모델에서는 $p_\theta(x_0\mid c)$가 $x_0$에 이르는 모든 경로 $(x_1,\dots,x_T)$를 주변화한 값이라 계산할 수 없다. 논문은 대상을 이미지에서 경로로 옮기기 위해 두 가지를 바꾼다.

첫째, 경로 전체에 대한 보상 $R(c,x_{0:T})$를 도입하고 이미지의 보상을 그 기댓값으로 정의한다.

$$
r(c,x_0)=\mathbb{E}_{p_\theta(x_{1:T}\mid x_0,c)}\left[R(c,x_{0:T})\right] \tag{9}
$$

둘째, 이미지 분포 사이의 KL을 경로 결합분포 사이의 KL로 바꾼다. KL의 연쇄 법칙으로 풀어쓰면 결합 KL은 이미지 분포의 KL에 조건부 경로 분포의 KL 기댓값을 더한 값이므로 원래 항의 상한이 된다. 최종 이미지 분포가 같더라도 거기에 이르는 경로가 기준 모델과 다르면 벌점이 붙는, 더 강한 정규화다.

바뀐 문제는 식 (5)와 같은 꼴이므로 최적해도 경로 위의 재가중 분포가 되고, 분배함수는 다시 소거된다. 표기를 줄이기 위해 조건 $c$를 생략하면 목적함수는 다음과 같다.

$$
L_{\mathrm{DPO\text{-}Diffusion}}(\theta)=-\mathbb{E}_{(x_0^w,x_0^l)\sim\mathcal{D}}\log\sigma\!\left(\beta\,\mathbb{E}_{\substack{x_{1:T}^w\sim p_\theta(x_{1:T}^w\mid x_0^w)\\x_{1:T}^l\sim p_\theta(x_{1:T}^l\mid x_0^l)}}\left[\log\frac{p_\theta(x_{0:T}^w)}{p_{\mathrm{ref}}(x_{0:T}^w)}-\log\frac{p_\theta(x_{0:T}^l)}{p_{\mathrm{ref}}(x_{0:T}^l)}\right]\right) \tag{11}
$$

## 경로 샘플링을 없애는 두 번의 교체: Jensen 부등식과 순방향 q

식 (11)을 그대로 학습에 쓰려면 주어진 이미지 $x_0$에서 역과정의 사후분포 $p_\theta(x_{1:T}\mid x_0)$를 따라 경로를 뽑아야 한다. $T=1000$이라 느리고, 이 분포 자체도 다룰 수 없다.

**시점 하나만 뽑기.** 역과정은 $p_\theta(x_{0:T})=p_\theta(x_T)\prod_t p_\theta(x_{t-1}\mid x_t)$로 분해된다. 두 모델의 시작 분포가 같으면 경로의 로그 우도비는 시점별 로그 우도비의 합이 되고, 합은 균등하게 뽑은 $t$에 대한 기댓값의 $T$배로 쓸 수 있다. 식에 $\beta T$가 등장하는 이유다. 이 기댓값은 아직 $\log\sigma$ 안에 있는데, $-\log\sigma$가 볼록이므로 Jensen 부등식으로 밖으로 꺼낼 수 있다. 시점별 값을 $z_t$로 두면 다음과 같다.

$$
-\log\sigma\!\left(\mathbb{E}_t[z_t]\right)\;\le\;\mathbb{E}_t\!\left[-\log\sigma(z_t)\right]
$$

왼쪽은 $z_t$를 먼저 평균하므로 어떤 시점의 음수를 다른 시점의 양수가 상쇄한다. 오른쪽은 시점마다 손실을 계산한 뒤 평균하므로 이런 상쇄가 그대로 일어나지 않고, $z_t$가 시점에 따라 달라지는 만큼 왼쪽보다 커진다. 이 차이를 감수하고 상한을 최소화하면 매 스텝 $t$ 하나만 뽑아 손실을 추정할 수 있다.

**순방향 과정으로 대체하기.** 남은 $p_\theta(x_{t-1},x_t\mid x_0)$ 샘플링은 순방향 과정 $q$로 근사한다. $q(x_t\mid x_0)=\mathcal{N}(\alpha_t x_0,\sigma_t^2 I)$는 한 번에 뽑을 수 있다. 보충자료의 유도는 $x_t$에 대한 기댓값도 $t$와 함께 밖으로 꺼내고 $x_{t-1}$에 대한 기댓값만 안에 남긴다. 이 안쪽 기댓값은 $q(x_{t-1}\mid x_t,x_0)$에 대한 것이며, 전개하면 $q$의 엔트로피가 지워져 KL 두 개의 차이만 남는다.

$$
\mathbb{E}_{q}\!\left[\log\frac{p_\theta(x_{t-1}\mid x_t)}{p_{\mathrm{ref}}(x_{t-1}\mid x_t)}\right]
=-\mathbb{D}_{\mathrm{KL}}(q\,\Vert\,p_\theta)+\mathbb{D}_{\mathrm{KL}}(q\,\Vert\,p_{\mathrm{ref}})
$$

이 관계를 두 이미지에 적용한 것이 논문의 식 (13)이다. 역과정이 가우시안이고 공분산이 $\theta$에 의존하지 않으므로 각 KL은 평균의 차이, 즉 노이즈 예측 오차로 바뀐다. 최종 손실은 다음과 같다.

$$
\begin{aligned}
L(\theta)=-\mathbb{E}\,\log\sigma\Big(-\beta T\omega(\lambda_t)\big(
&\Vert\epsilon^w-\epsilon_\theta(x_t^w,t)\Vert_2^2-\Vert\epsilon^w-\epsilon_{\mathrm{ref}}(x_t^w,t)\Vert_2^2\\
&-\big(\Vert\epsilon^l-\epsilon_\theta(x_t^l,t)\Vert_2^2-\Vert\epsilon^l-\epsilon_{\mathrm{ref}}(x_t^l,t)\Vert_2^2\big)\big)\Big)
\end{aligned} \tag{14}
$$

기댓값은 선호 쌍 $(x_0^w,x_0^l)\sim\mathcal{D}$, 시점 $t\sim\mathcal{U}(0,T)$, 노이즈를 섞은 $x_t^w$, $x_t^l$에 대해 취한다. $\lambda_t=\alpha_t^2/\sigma_t^2$는 신호 대 잡음비, $\omega(\lambda_t)$는 시점별 가중치이며 실제로는 상수로 둔다. $T$도 $\beta$에 흡수한다.

> 식 (14)가 상한이 되는 대상은 식 (11)이 아니다. 보충자료의 유도에서 Jensen 부등식은 경로 분포를 $q$로 바꾼 손실에 적용된다. 식 (14)와 식 (11)의 관계는 $q(x_{1:T}\mid x_0)$가 $p_\theta(x_{1:T}\mid x_0)$를 얼마나 잘 근사하는지에 달려 있으며, 식 (14)가 줄었다고 식 (11)도 줄었다고 볼 수는 없다.
{: .prompt-info }

보충자료는 같은 꼴의 목적함수에 이르는 유도를 두 가지 더 제시한다.

- **다단계 강화학습 관점(S3)**: 디노이징을 마지막 단계에서만 보상을 받는 마르코프 결정 과정(MDP)으로 보고 오프폴리시(off-policy) 방식으로 푼다. 단계별 가치 함수가 망원급수로 소거되면 로그 우도비의 합과 시작 상태 $x_T$의 가치만 남고, 두 경로가 같은 상태에서 시작한다고 가정하면 뒤의 항도 지워져 식 (11)을 얻는다. 저자들은 이 오프폴리시 해석이 식 (13)의 표본 추출 방식을 정당화하며, 확산 경로 전체를 뽑지 않아도 된다고 설명한다.
- **노이즈 인지 선호 모델 관점(S4)**: 정책에 시점과 노이즈 섞인 이미지를 조건으로 추가한다. 그러면 $x_0$의 조건부 우도가 가우시안으로 바로 계산되고, 로그 우도비는 노이즈 예측 오차의 차이가 된다. 이때 시점별 계수를 1로 근사하며, 손실의 계수는 $\beta/2$로 적힌다.

## 선호 이미지는 더 잘, 비선호 이미지는 덜 복원하게 하는 기울기

기준 모델 대비 오차 변화를 $\Delta^w$, $\Delta^l$로 줄여 쓰자. $\Delta^w=\Vert\epsilon^w-\epsilon_\theta(x_t^w,t)\Vert_2^2-\Vert\epsilon^w-\epsilon_{\mathrm{ref}}(x_t^w,t)\Vert_2^2$이고 $\Delta^l$도 같은 꼴이다. $T$와 $\omega$를 $\beta$에 흡수하고, 식 (14)의 기댓값 안에 있는 쌍 하나의 손실을 $\ell$로 두어 미분하면 기울기는 다음과 같다.

$$
\nabla_\theta \ell=\beta\,\sigma\!\big(\beta(\Delta^w-\Delta^l)\big)\,\nabla_\theta\Big(\Vert\epsilon^w-\epsilon_\theta(x_t^w,t)\Vert_2^2-\Vert\epsilon^l-\epsilon_\theta(x_t^l,t)\Vert_2^2\Big)
$$

방향을 정하는 괄호 안은 선호 이미지에 대한 통상적인 확산 학습 손실에서 비선호 이미지의 손실을 뺀 것이다. 기준 모델의 오차는 $\theta$에 의존하지 않아 방향에는 들어가지 않고, 앞의 시그모이드 가중치를 통해 쌍마다 기울기의 크기를 조절한다. 학습 초기에는 $p_\theta=p_{\mathrm{ref}}$이므로 모든 쌍의 가중치가 $1/2$이고, 선호 순서가 충분히 벌어진 쌍은 가중치가 0에 가까워진다.

$\beta$의 역할도 이 식에서 읽힌다. $\beta$가 크면 선호 순서대로 오차 차이가 조금만 벌어져도 시그모이드가 0 쪽으로 포화되어 모델이 기준에서 멀리 벗어나지 않는다. 식 (5)에서 KL 벌점의 계수였던 $\beta$와 같은 방향의 효과다. 한편 기울기 앞에는 $\beta$가 곱해져 있다. 논문은 기울기 노름이 $\beta$에 비례한다는 점을 들어 학습률을 $\beta$에 반비례하게 설정한다.

![선호 이미지와 비선호 이미지의 오차 변화에 따른 Diffusion-DPO 손실 곡면](/assets/img/posts/diffusion-model-alignment-using-direct-preferenc/figure2.png){: w="600" }
_그림 2. 두 축은 기준 모델 대비 선호·비선호 이미지의 노이즈 예측 오차 변화다. 선호 쪽 오차를 줄이거나 비선호 쪽 오차를 키우면 손실이 내려가며, 베타가 클수록 곡면의 곡률이 커진다._

손실은 $\Delta^w$와 $\Delta^l$의 차이만 본다. 따라서 선호 이미지의 복원 오차가 기준보다 나빠져도 비선호 이미지의 오차가 더 크게 나빠지면 손실은 줄어든다. 학습 중에는 손실 하나만 보기보다 $\Delta^w$와 $\Delta^l$을 따로 기록해야 두 경우를 구별할 수 있다.

보충자료의 $\beta$ 절제 실험은 Pick-a-Pic v2 검증 집합의 PickScore 중앙값으로 비교한다. $\beta$가 탐색 범위보다 훨씬 작으면 확산 모델이 순수한 보상 채점 모델로 퇴화하고, 훨씬 크면 KL 벌점 때문에 거의 변하지 않는다. SD1.5와 SDXL 모두 $\beta\in[2000,5000]$에서 좋은 성능을 보였다.

## 노이즈와 시점을 공유하는 쌍별 손실

보충자료 S9의 의사코드를 변수 이름과 기준 모델 호출을 맞춰 정리하면 다음과 같다. 원래 코드의 `log(sigmoid(·))`는 값이 같은 `log_sigmoid`로 썼다. $\beta$가 수천 단위라 시그모이드 값이 0으로 내려앉을 수 있기 때문이다.

```python
def diffusion_dpo_loss(model, ref_model, x_w, x_l, c, beta):
    # x_w, x_l: 같은 프롬프트 c의 선호/비선호 이미지 잠재 표현 (같은 shape)
    t = randint(0, 1000)                # 두 이미지가 공유
    noise = randn_like(x_w)             # 두 이미지가 공유

    noisy_w = add_noise(x_w, noise, t)  # alpha_t * x_w + sigma_t * noise
    noisy_l = add_noise(x_l, noise, t)

    err_w = sum_sq(model(noisy_w, c, t) - noise)
    err_l = sum_sq(model(noisy_l, c, t) - noise)

    with no_grad():                     # 기준 모델은 초기 가중치로 동결
        ref_w = sum_sq(ref_model(noisy_w, c, t) - noise)
        ref_l = sum_sq(ref_model(noisy_l, c, t) - noise)

    inside = -beta * ((err_w - ref_w) - (err_l - ref_l))
    return -log_sigmoid(inside)
```

구현에서 결과가 달라지기 쉬운 지점은 네 가지다.

- **노이즈 공유**: 식 (14)는 두 이미지의 노이즈를 $\epsilon^w$, $\epsilon^l$로 따로 표기하지만 의사코드는 하나를 함께 쓴다. S4의 유도에서는 분배함수가 $Z(c,t,q_t)$로 시점과 노이즈 추출에 의존하므로, 두 이미지가 같은 $t$와 노이즈를 써야 이 항이 소거된다.
- **오차의 합과 평균**: 의사코드의 오차는 제곱 노름, 즉 모든 원소의 합이다. 차원이 $d$인 잠재 표현에서 평균 제곱 오차를 쓰면 시그모이드의 입력이 $d$분의 1로 줄어 $\beta$를 그만큼 낮춘 것과 같다. 보고된 $\beta$를 옮겨 쓸 때는 축약 방식을 함께 맞춰야 한다.
- **배치 처리**: 시그모이드는 쌍마다 적용한다. 배치 전체의 오차를 먼저 합하고 시그모이드를 한 번 적용하면 쌍별 가중치가 사라진다.
- **기호 충돌**: 본문의 $\alpha_t$는 $x_0$에 곱하는 계수 자체지만, S4는 DDIM 표기를 따라 $\sqrt{\alpha_t}$를 곱한다. 두 유도를 섞어 구현하면 노이즈 스케줄이 어긋난다.

쌍 하나를 처리하는 데 학습 모델과 기준 모델이 각각 두 번씩 순전파하고, 기준 모델의 가중치도 메모리에 함께 올려야 한다. 추론 절차와 비용은 원래 모델과 같다.

| 설정 | SD1.5 | SDXL-1.0 base |
|---|---|---|
| 옵티마이저 | AdamW | Adafactor (메모리 절약) |
| 주 결과의 β | 2000 | 5000 |

두 모델 모두 NVIDIA A100 16장에서 GPU당 1쌍, 기울기 누적 128스텝으로 유효 배치 2048쌍을 구성하고 고정된 정사각 해상도로 학습한다. 학습률은 $\frac{2000}{\beta}\cdot 2.048\cdot10^{-8}$이며 25% 선형 워밍업을 적용한다. 데이터는 Pick-a-Pic v2에서 약 12%인 무승부 쌍을 제외한 851,293쌍으로, 고유 프롬프트는 58,960개다. 체크포인트는 검증 집합의 고유 프롬프트 500개에서 생성한 이미지의 PickScore 중앙값으로 검증한다.

## base 모델만으로 refiner 파이프라인을 앞선 사람 평가

최종 평가는 PartiPrompts 캡션 1632개와 HPSv2 캡션 3200개로 이미지를 생성하고 Amazon Mechanical Turk 평가자에게 비교를 맡겼다. 질문은 전반적 선호, 프롬프트를 고려하지 않은 시각적 매력, 프롬프트 일치도 세 가지이며, 비교마다 응답 5개를 모아 다수결로 판정한다. 아래는 전반적 선호 질문에서 DPO-SDXL이 이긴 비율이다.

| 비교 대상 | PartiPrompts | HPSv2 |
|---|---:|---:|
| SDXL-base | 70.0% | 64.7% |
| SDXL base + refiner | 69% | 64% |

DPO-SDXL은 base 구조만 쓰므로 파라미터가 3.5B이고, refiner를 포함한 전체 파이프라인은 6.6B다. refiner를 붙인 상대로도 승률이 거의 유지된다는 점이 표의 핵심이다. refiner의 강점인 인물 묘사에서는 차이가 보인다. PartiPrompts의 People 범주에서 DPO-SDXL의 승률은 base 상대로 73.4%, base + refiner 상대로 67.2%였다.

![DPO-SDXL과 SDXL의 PartiPrompts·HPSv2 사람 평가 결과와 생성 예시](/assets/img/posts/diffusion-model-alignment-using-direct-preferenc/figure3.jpg){: w="800" }
_그림 3. 위는 세 질문에 대한 SDXL-base 상대 다수결 결과(왼쪽 PartiPrompts, 오른쪽 HPSv2), 아래는 같은 프롬프트의 생성 비교다. 저자들은 DPO-SDXL이 높은 대비, 선명한 색, 집중된 구도를 선호하는 경향을 보인다고 설명한다._

이미지 편집에서도 같은 방향의 결과가 나왔다. TEdBench의 이미지-텍스트 쌍 100개를 SDEdit(노이즈 강도 0.6)로 편집했을 때 DPO-SDXL이 65%, SDXL이 24%의 비율로 선호되었고 11%는 무승부였다.

추론 시점에 계산을 더 써서 같은 효과를 얻는 방법과의 비교도 있다. 기준 모델에서 여러 장을 뽑아 PickScore가 가장 높은 이미지를 고르는 기각 샘플링(rejection sampling)이 DPO 모델의 한 장을 넘어서기까지 몇 번의 추출이 필요한지 센 실험이다. SDXL은 평균 13.7회에 중앙값 3회, SD1.5는 평균 25.6회에 중앙값 7회였다. 평균에는 상한인 100회로 집계된 프롬프트가 포함되어 중앙값과 크게 벌어진다. SDXL은 7%, SD1.5는 16%의 프롬프트에서 100장을 뽑아도 DPO 모델을 넘지 못했다. 이 비교의 기준은 사람 평가가 아니라 PickScore다.

## 같은 데이터에서 SFT로는 나빠지고 DPO로는 좋아진 SDXL

Pick-a-Pic의 이미지는 SDXL-beta와, SD1.5를 미세조정한 Dreamlike가 생성했다. PickScore로 재면 SDXL-1.0 base의 출력은 이 데이터의 선호 이미지 $y_w$보다도 점수가 높다. 학습할 모델이 정답 역할을 하는 데이터보다 이미 나은 상황이다.

선호 이미지만으로 지도 미세조정(supervised fine-tuning, SFT)을 하면 이 관계가 그대로 드러난다. DPO와 같은 길이로 학습률 1e-9에서 학습했을 때 SD1.5는 원래 모델을 상대로 55.5%의 승률을 얻었다. 반면 SDXL은 SFT의 양과 관계없이, 더 낮은 학습률에서도 성능이 떨어졌다. 저자들은 데이터의 품질이 SD1.5보다는 훨씬 높고 SDXL-1.0보다는 낮기 때문이라고 설명한다. 보충자료는 사전학습과 미세조정, 평가가 모두 열린 어휘의 텍스트-이미지 생성이라 SFT로 메울 도메인 차이가 없다는 점도 이유로 든다.

![학습 데이터와 DPO 전후 모델의 PickScore 중앙값 비교](/assets/img/posts/diffusion-model-alignment-using-direct-preferenc/figure7.png){: w="650" }
_그림 7. Dreamlike는 자신이 생성한 데이터로, SDXL은 다른 모델이 생성한 데이터로 학습한 경우다. SDXL은 학습 데이터의 선호 이미지보다 점수가 높은 상태에서 출발해 DPO 이후 더 올라간다._

같은 데이터에서 DPO가 개선을 얻은 것은 손실의 구조와 맞는다. SFT는 $y_w$의 분포를 따라가게 하므로 $y_w$의 품질이 목표가 된다. 식 (14)의 신호는 두 이미지의 차이에서 나오므로, 두 장 모두 현재 모델보다 못하더라도 어느 쪽이 나은지에 관한 방향 정보는 남는다고 해석할 수 있다.

한편 방법의 설정은 이미지 쌍이 기준 모델 $p_{\mathrm{ref}}$에서 생성되었다고 가정하는데, SDXL-1.0 실험은 이 조건에서 벗어난다. 조건을 맞춘 실험이 Dreamlike다. Dreamlike가 생성한 쌍만 골라 $\beta=5000$으로 2000스텝 학습하면 성능이 오르지만 폭은 제한적이었다. 이 부분집합은 원래 데이터의 15%이며, 저자들은 데이터가 작은 것이 원인일 수 있다고 본다. 분포 일치와 데이터 크기가 함께 바뀌었으므로 두 요인의 영향을 이 실험만으로 나눌 수는 없다.

## 점수 모델이 매긴 선호와 손실 안의 암묵적 보상

선호 쌍의 순서는 사람 대신 점수 모델이 매길 수도 있다. 순위만 필요하므로 점수 모델이 미분 가능할 필요도 없다. 저자들은 SD1.5를 $\beta=5000$으로 1000스텝씩 학습하면서 PickScore, HPSv2, CLIP(OpenCLIP ViT-H/14), 미적 점수 예측기를 각각 채점자로 썼다.

![점수 모델별 선호로 학습한 SD1.5의 자동 평가 승률 행렬](/assets/img/posts/diffusion-model-alignment-using-direct-preferenc/figure6.png){: w="650" }
_그림 6. 행은 학습에 쓴 채점자, 열은 평가에 쓴 지표다. 막대는 원래 SD1.5 상대 승률이며 점선은 0.5를 나타낸다._

프롬프트를 함께 보는 PickScore와 HPSv2로 학습하면 시각적 매력과 프롬프트 일치도가 모두 올랐다. 저자들은 CLIP과 미적 점수로 학습하면 해당 능력이 더 특정하게 좋아진다고 설명하는데, 그림에서 이 경향이 뚜렷한 쪽은 미적 점수다. CLIP으로 학습한 모델은 네 지표가 고르게 절반을 조금 넘고, 미적 점수로 학습한 모델은 미적 지표가 크게 오르는 대신 CLIP 지표가 절반 아래로 내려간다. 선행 연구인 DRaFT가 CLIP 보상으로 텍스트 일치도를 개선하지 못했다고 보고한 것과 달리, Diffusion-DPO에서는 CLIP 선호로도 개선이 나왔다.

PickScore로 Pick-a-Pic의 순서를 다시 매겨 $\beta=5000$, 2000스텝으로 학습한 SD1.5는 사람의 원래 레이블로 학습한 경우보다 나았다. PartiPrompts의 전반적 선호 승률이 59.8%에서 63.3%로 올랐다. PickScore도 Pick-a-Pic으로 학습한 모델이므로, 저자들은 이를 의사 레이블링(pseudo-labeling)을 통한 데이터 정제로 해석한다.

반대 방향으로, 학습된 확산 모델을 보상 모델처럼 쓸 수도 있다. 논문 본문은 식 (14)의 안쪽 항에 기댓값을 취해 같은 프롬프트에서 나온 두 이미지 A, B의 보상 차이를 추정한다고 설명한다. 노이즈 예측의 제곱 오차를 $SE$로 쓸 때 보충자료에 실린 식은 다음과 같다.

$$
r(c,x_0^A)-r(c,x_0^B)=\beta\Big[(SE_\theta^A-SE_{\mathrm{ref}}^A)-(SE_\theta^B-SE_{\mathrm{ref}}^B)\Big] \tag{49}
$$

S4의 정의에서 직접 전개한 결과는 이 표기와 부호, 계수가 모두 다르다. S4에서 $a_t$와 $b_t$는 각각 $x_0$와 노이즈에 곱하는 계수이고, $\sigma_t^2$은 $x_0$의 조건부 가우시안 분산이다. 이 우도의 로그 비는 $-\frac{b_t^2}{2a_t^2\sigma_t^2}(SE_\theta-SE_{\mathrm{ref}})$이며, 논문의 식 (45)처럼 $b_t^2/(a_t^2\sigma_t^2)\approx1$로 두고 보상식 (31)에 넣으면 분배함수가 소거되어 다음을 얻는다.

$$
r(c,x_0^A)-r(c,x_0^B)\approx-\frac{\beta}{2}\Big[(SE_\theta^A-SE_{\mathrm{ref}}^A)-(SE_\theta^B-SE_{\mathrm{ref}}^B)\Big]
$$

뒤의 식은 논문에 실린 식이 아니라 보충 유도다. 음의 부호는 식 (14)의 안쪽 항, 그리고 S4의 손실인 식 (44), (46)과 일치하며, 기준 모델 대비 오차가 더 많이 줄어든 이미지에 높은 보상을 준다. 두 이미지의 순위만 판정할 때 계수 $1/2$은 결과를 바꾸지 않지만 부호는 순위를 뒤집는다. 구현에서는 식 (14) 안쪽 항의 부호를 따라야 학습 손실과 보상의 방향이 맞는다. 추정은 여러 시점과 노이즈에 대해 평균할수록 나아지며, 논문은 무작위 시점 10개를 사용했다.

| 모델 | Pick-a-Pic v2 검증 집합 선호 정확도 |
|---|---:|
| PickScore | 64.2 |
| HPS | 59.3 |
| CLIP | 57.1 |
| 미적 점수 | 51.4 |
| DPO-SD1.5 | 60.8 |
| DPO-SDXL | 72.0 |

DPO-SDXL의 정확도가 가장 높다. v1 데이터로 학습한 PickScore는 이 평가 데이터를 이미 본 상태인데도 그보다 낮았다. DPO-SD1.5는 PickScore에 미치지 못해, 같은 목적함수로 학습해도 암묵적 보상의 정확도는 모델마다 다르다.

## Pick-a-Pic 평가자의 취향이 곧 정렬의 기준

모델은 데이터에 담긴 선호를 학습하므로 평가자의 편향도 함께 옮겨 온다. 저자들은 이 편향이 사전학습 모델의 편향에 더해진다고 밝히고, 다양하고 대표성 있는 평가자 구성이 필수라고 적는다. Pick-a-Pic의 사용자 프롬프트 일부는 노골적으로 성적이며, 평범한 프롬프트에서도 선정적인 쪽으로 기운 이미지가 나올 수 있다. 생성된 이미지가 프롬프트와 항상 일치하지는 않는다는 텍스트-이미지 모델 공통의 한계도 남는다. 저자들은 이런 문제 일부를 데이터 필터링으로 다룰 수 있다고 보면서도, 유해한 콘텐츠를 막을 안전 필터링을 추가하기 전까지는 모델을 공개하거나 다른 방식으로 제공하지 않겠다고 2023년 11월의 v1 논문에서 밝혔다.

DPO-SDXL의 출력에서 선명한 색과 극적인 조명이 두드러지는 것도 같은 맥락에서 읽을 수 있다. 저자들은 역동적이고 극적인 이미지가 가장 흔한 공통 취향일 뿐이며 차분한 장면을 선호하는 사용자도 있다고 적는다. 개인이나 소규모 집단에 맞춘 조정은 후속 과제로 남아 있다. 학습이 고정된 데이터만 쓰는 오프라인 방식이라는 점도 저자들이 꼽은 개선 여지로, 온라인 학습을 다음 방향으로 제시한다.

결과를 옮겨 쓸 때 확인할 조건도 있다. 주요 사람 평가의 상대는 SDXL-base와 base + refiner이므로, DRaFT나 AlignProp보다 낫다는 주장은 방법의 성질을 비교한 앞의 표에 기대고 있다. AI 피드백 실험은 모두 SD1.5에서 이루어져, SDXL처럼 학습 데이터보다 나은 모델에서도 의사 레이블이 사람 레이블을 앞서는지는 이 결과로 판단할 수 없다.
