---
title: "One-step Diffusion with Distribution Matching Distillation"
seo_title: "DMD 논문 리뷰: 분포 정합으로 증류한 한 스텝 확산"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/one-step-diffusion-with-distribution-matching-di/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, distillation, one-step-generation, text-to-image]
description: "두 확산 모델이 추정한 스코어의 차이로 생성 분포를 교사에 맞추고, 미리 계산한 노이즈–이미지 쌍의 회귀 손실로 모드 누락을 억제하는 한 스텝 증류 방법 DMD를 식과 실험 조건 중심으로 정리한다."
related: [edm, score-sde, dreamfusion-text-to-3d-using-2d-diffusion, cfg, rectified-flow]
paper:
  authors: "Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, Taesung Park"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["MIT", "Adobe Research"]
  notable_authors: ["William T. Freeman", "Eli Shechtman", "Frédo Durand"]
  url: "https://tianweiy.github.io/dmd/"
---

DMD(Distribution Matching Distillation)는 사전학습된 확산 모델(diffusion model)을 순전파 한 번으로 이미지를 만드는 생성기로 증류하는 방법이다. 교사의 노이즈→이미지 대응을 그대로 복제하는 대신, 두 확산 모델이 추정한 스코어(score)의 차이를 기울기로 써서 생성 분포를 교사의 분포에 맞춘다. 여기에 미리 계산한 노이즈–이미지 쌍의 회귀 손실을 더해 모드 누락을 억제한다. 논문은 ImageNet 64×64에서 FID 2.62, zero-shot MS COCO-30k에서 FID 11.49를 보고한다.

## 노이즈–이미지 대응을 맞추는 증류가 치르는 비용

확산 모델의 샘플링은 수십에서 수백 번의 네트워크 평가를 요구한다. 빠른 샘플러는 이를 20~50스텝까지 줄이지만, 그보다 더 줄이면 품질이 크게 떨어지는 경우가 많다. 증류(distillation)는 다단계 샘플링 결과를 더 적은 스텝의 학생 네트워크에 옮겨 이 구간을 넘으려는 접근이다.

Luhman et al.과 DSNO는 디노이징 궤적을 미리 계산하고 학생을 픽셀 공간 회귀로 학습한다. 고차원의 복잡한 대응을 한 번의 순전파로 맞추기가 어렵고, 손실을 한 번 계산하려면 교사의 전체 궤적이 필요하다. 후속 연구는 궤적 전체를 돌리는 비용을 피하는 쪽으로 움직였다. Progressive Distillation은 스텝 수를 절반씩 줄이는 학생을 이어서 학습하고, InstaFlow는 흐름을 점차 곧게 만들며, Consistency Distillation·TRACT·BOOT는 ODE 흐름 위의 다른 시점에서 낸 자기 출력과 일치하도록 학생을 학습한다. 논문은 이렇게 증류한 모델도 원래의 다단계 모델보다 성능이 뒤처진다고 지적한다.

DMD는 정확한 대응의 재현을 필수 목표에서 뺀다. 생성 이미지가 분포 수준에서 교사의 출력과 구별되지 않으면 된다는 목표이며, 이 점에서 GMMN이나 GAN과 동기를 공유한다. GAN은 일반적인 텍스트–이미지 데이터로 규모를 키우기 어려웠으므로, DMD는 이미 대규모로 학습된 확산 모델에서 출발해 이 문제를 우회한다.

직접적인 출발점은 ProlificDreamer의 VSD(Variational Score Distillation)다. VSD는 실제 분포와 가짜 분포를 사전학습 확산 모델로 모델링해 3D 객체를 테스트 시점에 최적화했다. DMD는 같은 원리로 생성 네트워크 전체를 학습하고, GAN 기반 이미지 변환에서 쓰이던 보조 회귀 손실을 결합한다.

![노이즈에서 가짜 이미지를 만드는 생성기, 실제·가짜 스코어를 계산하는 두 확산 모델, 회귀 손실의 연결 관계](/assets/img/posts/one-step-diffusion-with-distribution-matching-di/figure2.jpg){: w="800" }
_그림 1. DMD의 학습 구조(원문 Figure 2). 가짜 이미지에 노이즈를 더해 두 디노이저에 넣고, 두 출력의 차이를 생성기로 역전파한다. 회귀 손실은 미리 만든 쌍에서 따로 계산한다._

## 실제 스코어와 가짜 스코어의 차이로 생성기를 미는 식

이후 식에 쓰이는 기호는 다음과 같다.

| 기호 | 의미 |
|---|---|
| $G_\theta(z)$ | 한 스텝 생성기. $z \sim \mathcal{N}(0, \mathbf{I})$를 받아 이미지 $x$를 낸다 |
| $\mu_{\text{base}}(x_t, t)$ | 고정된 교사 디노이저. 노이즈가 섞인 $x_t$에서 깨끗한 이미지의 평균을 예측한다 |
| $\mu_{\text{fake}}^{\phi}(x_t, t)$ | 생성기 출력으로 계속 학습하는 디노이저 |
| $\alpha_t, \sigma_t$ | 확산 노이즈 스케줄 |
| $T$ | 확산 시점의 수. 논문은 1000을 쓴다 |

생성기는 교사 디노이저와 같은 구조에서 시간 조건만 뺀 네트워크이고, $G_\theta(z) = \mu_{\text{base}}(z, T-1)$이 되도록 교사 가중치로 초기화한다. 목표는 생성 분포와 실제 분포 사이의 KL 발산을 줄이는 것이다.

$$
D_{KL}(p_{\text{fake}} \,\Vert\, p_{\text{real}})
= \mathbb{E}_{x \sim p_{\text{fake}}}\left[\log\frac{p_{\text{fake}}(x)}{p_{\text{real}}(x)}\right]
= \mathbb{E}_{z \sim \mathcal{N}(0, \mathbf{I}),\; x = G_\theta(z)}\big[-(\log p_{\text{real}}(x) - \log p_{\text{fake}}(x))\big]
\tag{1}
$$

두 밀도를 직접 계산하기는 일반적으로 어렵다. 하지만 경사하강에 필요한 것은 손실값이 아니라 $\theta$에 대한 기울기이고, 기울기에는 밀도 대신 스코어 $s(x) = \nabla_x \log p(x)$만 남는다.

$$
\nabla_\theta D_{KL}
= \mathbb{E}_{z \sim \mathcal{N}(0, \mathbf{I}),\; x = G_\theta(z)}\left[-\big(s_{\text{real}}(x) - s_{\text{fake}}(x)\big)\frac{dG}{d\theta}\right]
\tag{2}
$$

식 (1)을 미분하면 $\log p_{\text{fake}}$가 $x$를 통해서뿐 아니라 밀도 자체로도 $\theta$에 의존하기 때문에 항이 하나 더 나온다. 미분과 적분을 바꿀 수 있다는 조건에서 이 항의 기대값은 $\int \partial_\theta p_{\text{fake}}(x)\,dx = \partial_\theta 1 = 0$이므로 사라지고, $x = G_\theta(z)$를 거치는 연쇄 법칙 항만 식 (2)에 남는다.

경사하강 방향에서 $s_{\text{real}}$은 표본을 실제 분포의 모드 쪽으로 옮기고, $-s_{\text{fake}}$는 표본들을 서로 밀어낸다. $s_{\text{fake}}$를 빼고 실제 스코어만 최대화하면 논문의 예시(원문 Figure 3)에서 모든 가짜 표본이 가장 가까운 모드 하나로 무너진다.

### 노이즈를 섞어야 두 스코어가 같은 곳에서 정의된다

식 (2)를 그대로 쓰기에는 두 가지 문제가 있다. 가짜 표본 위치에서 $p_{\text{real}}$이 0에 가까우면 스코어가 발산하고, 확산 모델이 추정하는 것은 원래 분포가 아니라 노이즈가 섞인 분포의 스코어다. 두 분포에 가우시안 노이즈를 섞으면 지지 집합이 전체 공간으로 퍼져 서로 겹친다. 이때 필요한 것은 노이즈가 섞인 분포의 스코어이고, [Score-SDE](/posts/score-sde/)가 보인 대로 학습된 확산 모델이 이를 근사한다.

![노이즈를 섞기 전에는 떨어져 있던 실제·가짜 분포가 확산 후 겹치는 모습](/assets/img/posts/one-step-diffusion-with-distribution-matching-di/figure4.png){: w="600" }
_그림 2. 노이즈를 섞기 전후의 실제·가짜 분포(원문 Figure 4). 섞기 전에는 각 표본이 자기 분포의 스코어만 유효하게 받을 수 있다._

생성기 출력 $x$는 시점 $t$에서 다음과 같이 확산된다.

$$
q_t(x_t \mid x) \sim \mathcal{N}(\alpha_t x;\; \sigma_t^2 \mathbf{I})
\tag{3}
$$

평균 예측 디노이저에서 스코어를 얻는 식은 실제 쪽과 가짜 쪽이 같은 꼴이다.

$$
s_{\text{real}}(x_t, t) = -\frac{x_t - \alpha_t\, \mu_{\text{base}}(x_t, t)}{\sigma_t^2}
\tag{4}
$$

$$
s_{\text{fake}}(x_t, t) = -\frac{x_t - \alpha_t\, \mu_{\text{fake}}^{\phi}(x_t, t)}{\sigma_t^2}
\tag{5}
$$

실제 분포는 변하지 않으므로 $\mu_{\text{base}}$는 고정한다. 생성 분포는 학습 내내 움직이므로 $\mu_{\text{fake}}^{\phi}$는 현재 생성기의 출력을 정답 $x_0$로 삼는 디노이징 손실로 계속 갱신한다. 시점별 가중은 교사를 학습할 때의 방식을 따른다.

$$
\mathcal{L}_{\text{denoise}}^{\phi} = \lVert \mu_{\text{fake}}^{\phi}(x_t, t) - x_0 \rVert_2^2
\tag{6}
$$

식 (2)의 정확한 스코어를 두 디노이저의 추정값으로 바꾸고 확산 시점에 대해 기대값을 취하면 실제로 쓰는 기울기가 된다.

$$
\nabla_\theta D_{KL} \simeq \mathbb{E}_{z, t, x, x_t}\left[ w_t \alpha_t \big(s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)\big)\frac{dG}{d\theta}\right]
\tag{7}
$$

여기서 $t \sim \mathcal{U}(T_{\min}, T_{\max})$이고, [DreamFusion](/posts/dreamfusion-text-to-3d-using-2d-diffusion/)을 따라 $T_{\min} = 0.02T$, $T_{\max} = 0.98T$로 둔다. $\alpha_t$는 식 (3)을 $x_t = \alpha_t x + \sigma_t \epsilon$으로 썼을 때 $dx_t/d\theta = \alpha_t\, dG/d\theta$에서 나오는 계수다. $w_t$는 학습 동역학을 개선하려고 저자들이 추가한 가중치다.

## 디노이저 예측 차이로 풀어 쓴 가중치 식 (8)

$w_t$는 노이즈 수준마다 다른 기울기 크기를 정규화하도록 설계됐다.

$$
w_t = \frac{\sigma_t^2}{\alpha_t}\,\frac{CS}{\lVert \mu_{\text{base}}(x_t, t) - x \rVert_1}
\tag{8}
$$

$C$는 채널 수, $S$는 공간 위치 수이므로 뒤쪽 분수는 교사의 디노이징 결과와 생성 이미지 $x$ 사이 평균 절대 오차의 역수다. 식 (4)와 (5)를 빼면 $x_t$가 소거되어 $s_{\text{fake}} - s_{\text{real}} = \frac{\alpha_t}{\sigma_t^2}(\mu_{\text{fake}}^{\phi} - \mu_{\text{base}})$가 된다. 여기에 식 (8)을 대입하면 식 (7)의 계수는 다음과 같이 정리된다.

$$
w_t \alpha_t \big(s_{\text{fake}} - s_{\text{real}}\big)
= \alpha_t\, \frac{\mu_{\text{fake}}^{\phi}(x_t, t) - \mu_{\text{base}}(x_t, t)}{\frac{1}{CS}\lVert \mu_{\text{base}}(x_t, t) - x \rVert_1}
$$

경사하강은 이 값의 반대 방향으로 움직이므로, 생성 이미지는 교사의 예측 쪽으로 가고 가짜 디노이저의 예측에서 멀어진다. $\sigma_t^2$가 약분되어 작은 $\sigma_t$로 나누는 연산도 남지 않는다.

DreamFusion과 ProlificDreamer에서 쓰인 기존 가중치도 같은 방식으로 풀 수 있다. $\sigma_t/\alpha_t$는 예측 차이에 $\alpha_t/\sigma_t$를, $\sigma_t^3/\alpha_t$는 $\alpha_t\sigma_t$를 곱하는 것과 같다. 두 계수는 시점에만 의존하지만, 식 (8)은 해당 표본에서 교사가 얼마나 크게 고치려 하는지를 분모에 반영한다. CIFAR-10에서 가중치만 비교한 결과는 다음과 같다.

| 가중치 | CIFAR-10 FID (↓) |
|---|---:|
| $\sigma_t/\alpha_t$ | 3.60 |
| $\sigma_t^3/\alpha_t$ | 3.71 |
| 식 (8) | **2.66** |

기존 가중치 중 나은 쪽과 비교하면 FID가 3.60에서 2.66으로 0.94 낮아졌다.

## 회귀 손실이 붙잡는 두 번째 모드

분포 정합 기울기에는 두 가지 약점이 있다. 첫째, 노이즈가 적은 구간에서는 $p_{\text{real}}(x_t, t)$가 0에 가까워져 $s_{\text{real}}$을 신뢰하기 어렵다. 둘째, 스코어는 밀도에 상수를 곱해도 변하지 않는다. $\nabla_x \log(c\,p) = \nabla_x \log p$이므로, 서로 떨어진 모드에서는 각 모드에 배정된 질량이 스코어에 거의 드러나지 않는다. 논문은 이 성질 때문에 최적화가 일부 모드에 밀도를 몰아주는 모드 붕괴·누락에 취약하다고 설명한다. 식 (1)의 기대값이 가짜 표본 위에서만 계산된다는 점도 같은 방향으로 작용한다고 해석할 수 있다. 생성기가 표본을 내지 않는 모드는 손실에 거의 기여하지 않는다.

원문 Figure 3의 예시에서 실제·가짜 스코어를 함께 쓴 경우에는 표본이 가까운 모드를 더 넓게 덮지만 두 번째 모드를 통째로 놓친다. 회귀 손실까지 더해야 두 모드가 모두 복원된다.

$$
\mathcal{L}_{\text{reg}} = \mathbb{E}_{(z, y) \sim \mathcal{D}}\; \ell(G_\theta(z), y)
\tag{9}
$$

$\mathcal{D}$는 노이즈 $z$와, 같은 $z$에서 교사를 결정론적 ODE 솔버로 샘플링한 출력 $y$의 쌍이다. 거리 $\ell$로는 LPIPS를 쓴다. 솔버가 결정론적이어야 $z$ 하나에 목표 $y$ 하나가 정해진다. 쌍을 만드는 솔버는 CIFAR-10에서 Heun 18스텝, ImageNet에서 Heun 256스텝, LAION에서 PNDM 50스텝이다.

이 데이터는 학습 전에 한 번만 만든다. CIFAR-10의 경우 전체 학습 연산의 1% 미만으로 만든 쌍도 정규화 역할을 했다고 보고한다. 미리 계산한 쌍으로 회귀하는 구성은 Luhman et al., DSNO와 같지만, 여기서는 분포 정합이 사실감을 맡고 회귀는 큰 구조와 모드 보존을 맡는다.

최종 생성기 목적함수는 $D_{KL} + \lambda_{\text{reg}}\mathcal{L}_{\text{reg}}$이고, 별도 언급이 없으면 $\lambda_{\text{reg}} = 0.25$다.

## 생성기와 가짜 디노이저를 번갈아 갱신하는 루프

아래는 식 (3)~(9)와 원문 Algorithm 1을 한 흐름으로 옮긴 의사코드다. 공간 축은 하나로 펼쳐 `(B, C, S)`로 적었다.

```python
# 의사코드. x: (B, C, S)
def distribution_matching_loss(mu_base, mu_fake, x):
    t = uniform(0.02 * T, 0.98 * T)
    with no_grad():
        x_t = alpha[t] * x + sigma[t] * randn_like(x)            # 식 (3)
        pred_real = mu_base(x_t, t)                              # 고정된 교사
        pred_fake = mu_fake(x_t, t)
        s_real = -(x_t - alpha[t] * pred_real) / sigma[t] ** 2   # 식 (4)
        s_fake = -(x_t - alpha[t] * pred_fake) / sigma[t] ** 2   # 식 (5)
        l1 = abs(pred_real - x).sum(over=(C, S), keepdim=True)   # 표본별 값, (B, 1, 1)
        w = sigma[t] ** 2 / alpha[t] * (C * S) / l1              # 식 (8)
        grad = w * alpha[t] * (s_fake - s_real)                  # 식 (7)의 계수
    return (grad * x).sum() / batch_size(x)                      # x로 미분하면 grad / B

lambda_reg = 0.25                 # 별도 지정이 없을 때의 값
G = copy_weights(mu_base)         # 시간 조건 없이 사용
mu_fake = copy_weights(mu_base)

while training:
    z = randn(B)
    z_ref, y_ref = sample(paired_dataset)
    x, x_ref = G(z), G(z_ref)
    if dataset == "LAION":
        x = concat(x, x_ref)

    # 1) 생성기 갱신
    loss_G = distribution_matching_loss(mu_base, mu_fake, x)
    loss_G += lambda_reg * lpips(x_ref, y_ref)                   # 식 (9)
    update(G, loss_G)

    # 2) 가짜 디노이저 갱신
    x_sg = stopgrad(x)
    t = uniform(0, 1)                                            # Algorithm 1의 표기
    x_t = forward_diffusion(x_sg, t)
    update(mu_fake, denoising_loss(mu_fake(x_t, t), x_sg))       # 식 (6)
```

구현할 때 어긋나기 쉬운 지점은 다음과 같다.

- **기울기 경로**: 식 (7)에는 디노이저의 야코비안이 없다. 스코어 차이는 상수로 취급하고 $dG/d\theta$로만 역전파해야 한다. 가짜 디노이저를 갱신할 때는 반대로 $x$를 `stopgrad`로 끊는다.
- **식 (8)의 비교 대상**: 분모는 교사 예측과 노이즈를 섞기 전의 $x$ 사이 거리다. $x_t$와 비교하면 다른 가중치가 된다.
- **두 갱신의 시점 범위**: 생성기 쪽은 $0.02T$~$0.98T$로 양 끝을 자르지만, Algorithm 1의 가짜 디노이저 갱신은 $t \sim \mathcal{U}(0, 1)$로 적혀 있다. 후자는 $T$로 정규화한 전 구간으로 읽힌다.
- **LAION의 배치 구성**: 본문은 두 손실을 서로 다른 데이터 흐름에 적용한다고 설명하지만, Algorithm 1은 LAION에서 $x_{\text{ref}}$를 $x$에 이어 붙인다. 이 경우 쌍 데이터의 노이즈로 만든 이미지도 분포 정합 손실과 가짜 디노이저 학습에 들어간다.
- **첫 갱신**: 두 디노이저가 같은 가중치에서 출발하므로 가이던스를 쓰지 않으면 첫 스텝의 스코어 차이는 0이다. 이 스텝에서 생성기를 움직이는 것은 회귀 손실뿐이고, 분포 정합 기울기는 $\mu_{\text{fake}}^{\phi}$가 생성 이미지로 갱신된 뒤부터 생긴다.

[분류기 없는 가이던스(classifier-free guidance)](/posts/cfg/)를 쓰는 교사를 증류할 때는 두 곳이 바뀐다. 회귀용 쌍을 가이드된 모델로 샘플링하고, 실제 스코어를 가이드된 모델의 평균 예측에서 구한다. 가짜 스코어의 식은 그대로 둔다. 생성기는 고정된 가이던스 척도로 학습하며, 논문은 척도 3과 8에 대해 모델을 따로 만들었다.

## 512회 평가하는 EDM 교사와의 거리

ImageNet 64×64 클래스 조건부 생성의 비교는 다음과 같다. 기준선 수치는 Consistency Models 논문에서 가져온 것이다.

| 방법 | 순전파 횟수 (↓) | FID (↓) |
|---|---:|---:|
| BigGAN-deep | 1 | 4.06 |
| ADM | 250 | 2.07 |
| Progressive Distillation | 1 | 15.39 |
| DFNO | 1 | 7.83 |
| BOOT | 1 | 16.30 |
| TRACT | 1 | 7.43 |
| Meng et al. | 1 | 7.54 |
| Diff-Instruct | 1 | 5.57 |
| Consistency Model | 1 | 6.20 |
| **DMD** | 1 | **2.62** |
| EDM (교사) | 512 | 2.32 |

DMD는 표의 1스텝 방법 중 FID가 가장 낮고, 교사의 2.32와 DMD의 2.62는 0.30 차이다. 논문이 말하는 512배 가속은 이 표의 순전파 횟수 비에 해당한다. CIFAR-10 클래스 조건부 모델의 FID는 2.66이다.

## 데이터셋에 따라 뒤집히는 두 손실의 기여

손실을 하나씩 뺀 실험에서는 두 항을 함께 쓸 때 FID가 가장 낮고, 어느 항이 더 중요한지는 데이터에 따라 달라진다.

| 학습 손실 | CIFAR-10 FID (↓) | ImageNet 64×64 FID (↓) |
|---|---:|---:|
| 분포 정합 제외 | 3.82 | 9.21 |
| 회귀 손실 제외 | 5.58 | 5.61 |
| **DMD** | **2.66** | **2.62** |

CIFAR-10에서는 회귀 손실을 뺐을 때, ImageNet에서는 분포 정합을 뺐을 때 더 크게 나빠진다. 실패 양상도 다르다. 분포 정합이 없으면 이미지의 사실감과 구조가 무너지고, 회귀 손실이 없으면 학습이 불안정해지며 모드 붕괴 경향으로 다양성이 줄어든다. 같은 난수 시드로 비교한 원문 Figure 5에서 회귀 손실을 뺀 모델은 거의 같은 회색 자동차를 여러 번 생성한다.

다른 표와 겹쳐 읽으면 두 가지 해석이 더 가능하다. CIFAR-10에서 회귀만 쓴 모델의 FID는 3.82인데, $\sigma_t/\alpha_t$ 가중치로 분포 정합을 쓴 모델은 3.60이다. 나머지 설정이 같다고 보면, 이 데이터에서 분포 정합의 이득은 상당 부분 식 (8)의 정규화가 있어야 나타난다.

ImageNet에서는 회귀를 뺀 DMD의 5.61이 Diff-Instruct의 5.57과 비슷하다. 저자들은 VSD 목적함수로 생성기를 학습하는 동시대 연구와의 차이로 회귀 손실의 도입을 꼽는데, 두 수치는 그 설명과 어긋나지 않는다. 두 방법의 구현 조건을 맞춘 비교는 아니므로 원인을 회귀 손실 하나로 단정할 수는 없다.

## SD v1.5를 가이던스 3과 8로 따로 증류한 결과

첫 번째 텍스트–이미지 모델은 Stable Diffusion v1.5를 LAION-Aesthetics-6.25+에서 가이던스 척도 3으로 증류했다. 척도 3은 교사의 FID가 가장 좋은 값이다. 학습에는 A100 72대로 약 36시간이 걸렸고, 곱하면 약 2,592 GPU·시간이다. 아래는 원문 Table 3에서 해상도 512 항목만 추린 것이다.

| 계열 | 방법 | 지연시간 (↓) | COCO-30k FID (↓) |
|---|---|---:|---:|
| GAN | StyleGAN-T | 0.10s | 13.90 |
| GAN | GigaGAN | 0.13s | **9.09** |
| 확산 가속 | DPM++ (4 step)† | 0.26s | 22.36 |
| 확산 가속 | UniPC (4 step)† | 0.26s | 19.57 |
| 확산 가속 | LCM-LoRA (4 step)† | 0.19s | 23.62 |
| 확산 가속 | InstaFlow-0.9B | 0.09s | 13.10 |
| 확산 가속 | UFOGen | 0.09s | 12.78 |
| 확산 가속 | **DMD** | 0.09s | **11.49** |
| 교사 | SD v1.5† | 2.59s | 8.78 |

기준선 수치의 출처는 GigaGAN 논문이고, †는 저자들이 공개 모델로 직접 평가한 값이다. 지연시간은 배치 크기 1에서 쟀다. LCM-LoRA는 가이던스 척도 7.5로 학습된 모델이며, 나머지 방법에는 척도 3을 썼다.

DMD는 확산 가속 계열에서 FID가 가장 낮다. GAN까지 넓히면 GigaGAN이 0.13초에 9.09로 FID가 더 낮으므로, 우위의 범위는 확산 모델을 가속하는 방법들이다. 교사와의 격차는 8.78과 11.49로 2.71이며, ImageNet 64×64 실험(2.32와 2.62)보다 크다. 지연시간은 2.59초에서 0.09초로 줄었고 논문은 이를 약 30배로 적는다. 초당 20장이라는 수치는 FP16 추론을 썼을 때의 속도다.

두 번째 모델은 FID보다 시각적 품질을 겨냥해 LAION-Aesthetics-6+에서 가이던스 척도 8로 학습했다. 아래 표에서 DMD를 제외한 행은 모두 저자들이 직접 평가한 값이다. LCM-LoRA는 앞과 같이 척도 7.5로 학습된 모델이고 나머지는 척도 8을 쓰며, 지연시간은 배치 크기 1 기준이다.

| 방법 | 지연시간 (↓) | COCO-30k FID (↓) | CLIP Score (↑) |
|---|---:|---:|---:|
| DPM++ (4 step) | 0.26s | 22.44 | 0.309 |
| UniPC (4 step) | 0.26s | 23.30 | 0.308 |
| LCM-LoRA (1 step) | 0.09s | 77.90 | 0.238 |
| LCM-LoRA (2 step) | 0.12s | 24.28 | 0.294 |
| LCM-LoRA (4 step) | 0.19s | 23.62 | 0.297 |
| **DMD** | 0.09s | **14.93** | **0.320** |
| SD v1.5 (교사) | 2.59s | 13.45 | 0.322 |

척도를 8로 올리면 교사의 FID도 8.78에서 13.45로 나빠지므로, 이 표의 FID는 앞 표와 직접 비교하지 않고 같은 표 안에서 읽어야 한다. DMD는 4스텝으로 샘플링한 방법들보다 FID가 낮고 CLIP Score가 높으며, 텍스트 정합은 교사의 0.322에 가까운 0.320이다. 같은 지연시간의 LCM-LoRA 1스텝은 FID가 77.90까지 올라간다.

![같은 프롬프트에 대한 DMD, InstaFlow, LCM 1스텝과 2스텝, DPM++, Stable Diffusion의 생성 결과 비교](/assets/img/posts/one-step-diffusion-with-distribution-matching-di/figure6.jpg){: w="700" }
_그림 3. 고가이던스 설정의 정성 비교(원문 Figure 6). 맨 왼쪽이 DMD, 맨 오른쪽이 50스텝 Stable Diffusion이다. 논문은 회귀 손실 덕분에 한 스텝 출력이 교사의 출력과 정렬된다는 근거로도 이 그림을 든다._

## 가짜 디노이저까지 학습하는 메모리와 남은 품질 격차

추론 비용을 줄인 대가는 학습 쪽에 있다. 생성기와 가짜 디노이저의 가중치를 함께 미세조정하므로 메모리 사용량이 크고, 여기에 고정된 교사도 매 스텝 순전파해야 한다. 저자들은 메모리 문제의 완화책으로 LoRA 같은 기법을 제안하지만, 이는 가능성으로 언급한 것이다.

품질 면에서는 100회나 1000회 평가처럼 샘플링 경로를 잘게 나눈 확산 모델과 비교해 작은 격차가 남는다고 저자들이 밝힌다. 가이던스 척도가 학습 시점에 고정되는 점도 적용할 때 고려해야 한다. 척도마다 회귀용 쌍과 실제 스코어가 달라지므로, 논문의 절차를 그대로 따르면 다른 척도의 생성기는 다시 증류해야 한다.

논문은 결정론적 샘플링이 가능한 확산 모델이라면 어디에나 적용할 수 있다고 설명한다. 본문 실험이 다룬 범위는 CIFAR-10과 ImageNet 64×64의 [EDM](/posts/edm/), 512×512 텍스트–이미지의 SD v1.5다. 다른 구조나 더 높은 해상도에서 같은 $\lambda_{\text{reg}}$와 쌍 데이터 규모가 유지되는지는 이 결과만으로 판단할 수 없다. 특히 두 손실의 기여가 CIFAR-10과 ImageNet에서 뒤바뀐 점을 보면, 새 데이터에 옮길 때는 두 항의 균형을 다시 확인할 필요가 있다.
