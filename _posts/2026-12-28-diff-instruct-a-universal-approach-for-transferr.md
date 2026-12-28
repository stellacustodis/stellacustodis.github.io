---
title: "Diff-Instruct: A Universal Approach for Transferring Knowledge From Pre-trained Diffusion Models"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/diff-instruct-a-universal-approach-for-transferr/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, distillation, one-step-generation, gan]
description: "사전학습된 확산 모델의 점수 함수로 Integral KL을 최소화해, 학습 데이터 없이 1-step 생성기를 증류하고 StyleGAN2를 개선하는 Diff-Instruct를 정리한다."
related: [dreamfusion-text-to-3d-using-2d-diffusion, edm, one-step-diffusion-with-distribution-matching-di, generative-adversarial-nets, score-sde]
paper:
  authors: "Weijian Luo, Tianyang Hu, Shifeng Zhang, Jiacheng Sun, Zhenguo Li, Zhihua Zhang"
  venue: "NeurIPS 2023"
  presentation: "Poster"
  institutions: ["Peking University", "Huawei Noah's Ark Lab"]
  arxiv: "https://arxiv.org/abs/2305.18455"
  code: "https://github.com/pkulwj1994/diff_instruct"
---

Diff-Instruct는 사전학습된 확산 모델(diffusion model)을 교사로 삼아, 샘플이 파라미터에 대해 미분 가능한 생성기를 학습 데이터 없이 학습시키는 방법이다. 생성기 분포와 교사 분포에 같은 확산 과정을 적용하고, 모든 시간의 KL 발산을 적분한 Integral KL(IKL)을 최소화한다. 이 목적함수의 기울기는 두 분포의 점수 함수(score function) 차이로 표현되므로, 밀도를 계산할 수 없는 생성기에도 쓸 수 있다.

논문은 이 틀을 확산 모델의 1-step 증류와 이미 수렴한 StyleGAN2의 개선에 적용한다. DreamFusion의 SDS와, 최적 판별기를 가정한 KL 최소화 GAN 학습이 이 방법의 특수한 경우라는 점도 보인다.

## 샘플만 내놓는 생성기에 점수 신호를 전달하는 문제

확산 모델은 확산된 데이터 분포의 점수 $\nabla_{x_t} \log p^{(t)}(x_t)$를 여러 노이즈 수준에서 학습하는 명시적(explicit) 모델이다. 품질은 높지만 샘플링할 때 SDE를 시뮬레이션해야 해서 느리다. GAN의 생성기 같은 암시적(implicit) 모델은 잠재 벡터를 신경망에 한 번 통과시켜 샘플을 얻으므로 빠르고, 구조도 자유롭게 고를 수 있다. 대신 자기 분포의 밀도나 점수를 알려 주지 않는다.

교사에게서 얻는 것은 점수이고 학생에게서 얻는 것은 샘플뿐이어서, 교사의 점수를 학생의 학습 신호로 바로 쓸 수 없다. [DreamFusion](/posts/dreamfusion-text-to-3d-using-2d-diffusion/)은 text-to-image 확산 모델의 지식을 3D NeRF로 옮기는 데 성공했지만, 논문은 이를 드문 성공 사례로 보고 일반적인 암시적 생성기로 확장할 방법을 묻는다.

논문은 기존 확산 증류 방법을 필요한 데이터에 따라 나눈다.

- **합성 데이터가 필요한 방법**: KD, ReFlow, DFNO. 교사로 노이즈와 샘플의 쌍을 먼저 만들어야 하므로 시뮬레이션 비용이 든다.
- **실제 데이터가 필요한 방법**: Consistency Distillation(CD).
- **둘 다 필요 없는 방법**: Progressive Distillation(PD)과 Diff-Instruct.

논문은 Diff-Instruct의 차별점으로 생성기 구조의 자유도를 든다. 기존 증류 방법은 학생 구조를 강하게 제약하지만, Diff-Instruct는 생성된 샘플이 파라미터에 대해 미분 가능하기만 하면 된다. 입력과 출력의 차원이 다른 생성기도 대상이 된다.

## 확산 경로를 따라 KL을 적분한 IKL

아래에서 $q$는 학생 생성기 쪽, $p$는 교사 쪽 분포를 가리키고, 위첨자 $(t)$는 시간 $t$까지 확산시킨 분포를 뜻한다.

| 기호 | 의미 |
|---|---|
| $g_\theta$ | 학생 생성기. $x_0 = g_\theta(z)$, $z \sim p_z$ |
| $q^{(0)}$, $q^{(t)}$ | 생성기 샘플의 분포와, 이를 시간 $t$까지 확산시킨 주변 분포 |
| $p^{(0)}$, $p^{(t)}$ | 교사가 나타내는 분포($\approx p_d$)와, 이를 시간 $t$까지 확산시킨 주변 분포 |
| $s_{p^{(t)}}$ | 교사의 점수망. 학습 중 고정 |
| $s_{q^{(t)}}$ | $q^{(t)}$의 실제 점수. 직접 알 수 없음 |
| $s_\phi$ | $s_{q^{(t)}}$를 근사하는 보조 확산 모델 |
| $w(t)$ | 시간별 가중함수, $w(t) > 0$ |

교사의 전방 확산 과정은 다음 SDE다. $F$는 미리 정한 드리프트 함수, $G(t)$는 스칼라 확산 계수, $w_t$는 위너 과정이다.

$$
dx_t = F(x_t,t)\,dt + G(t)\,dw_t \tag{2.1}
$$

생성기 샘플에도 같은 과정을 적용하면 두 분포를 매 시간 $t$에서 비교할 수 있다. IKL은 이 비교를 전체 시간에 걸쳐 적분한 값이다.

$$
\mathcal{D}_{IKL}^{[0,T]}(q,p)
:= \int_{t=0}^{T} w(t)\,\mathbb{E}_{x_t\sim q^{(t)}}
\left[\log\frac{q^{(t)}(x_t)}{p^{(t)}(x_t)}\right]dt
\tag{3.1}
$$

각 시간의 KL이 음수가 아니고 $w(t)$가 양수이므로 IKL도 음수가 아니다. 논문의 명제 3.2에 따르면 값이 0이 되는 경우는 $q=p$일 때뿐이다(측도 $p$에 대해 거의 어디서나).

### 지지집합이 겹치지 않는 두 선분

확산을 끼워 넣는 이점은 부록 A.1의 2차원 예제에서 드러난다. $z$가 $[0,1]$ 균등분포를 따를 때 목표 분포 $\mathbb{P}_0$는 $(0,z)$의 분포이고, 생성기는 $g_\theta(z)=(\theta,z)$다. $\theta \neq 0$이면 두 분포는 평행한 선분 위에 있어 지지집합이 겹치지 않는다. 이때 각 발산은 다음과 같다.

| 발산 | $\theta \neq 0$에서의 값 | 매끄러움 |
|---|---|:---:|
| IKL | $\propto \theta^2$ | ✓ |
| KL | $+\infty$ | ✗ |
| Wasserstein | $\propto \lvert\theta\rvert$ | ✗ |
| Jensen-Shannon | $\log 2$ | ✗ |

KL과 Jensen-Shannon은 $\theta$가 0에 얼마나 가까운지와 무관한 값을 내므로 경사 하강에 방향을 주지 못한다. 확산 $dx_t = dw_t$를 적용하면 첫 번째 좌표의 분포가 $\mathcal{N}(\theta,t)$와 $\mathcal{N}(0,t)$로 퍼져 서로 겹친다. 두 번째 좌표의 분포는 양쪽이 같아 로그 비율에서 소거된다. 식 (A.4)의 계산은 다음과 같이 정리된다.

$$
\mathcal{D}_{IKL}(\mathbb{P}_\theta,\mathbb{P}_0)
= \int_{0}^{\infty} w(t)\,\mathbb{E}_{x\sim\mathcal{N}(\theta,t)}
\left[\frac{2\theta x-\theta^2}{2t}\right]dt
= \theta^2\int_0^\infty \frac{w(t)}{2t}\,dt
$$

마지막 등호는 $\mathbb{E}[x]=\theta$에서 나온다. 결과는 $\theta=0$에서 유일한 최솟값을 갖는 이차함수다.

이 강건성에는 조건이 있다. 시간 $t$의 KL이 $\theta^2/(2t)$이므로 $t \to 0$에서 발산하며, $w(t)$가 이 구간을 충분히 눌러야 적분이 유한하다. $w(t)$를 상수로 두면 $t=0$ 근처에서 적분이 발산한다. 논문이 예로 든 가중함수는 $t \le 1$에서 $w(t)=t$, $t \ge 1$에서 $w(t)=1/t$이고, 이를 대입하면 적분이 유한함을 확인할 수 있다.

$$
\int_0^1 \frac{1}{2}\,dt + \int_1^\infty \frac{1}{2t^2}\,dt = 1
$$

실제 증류에서는 교사 확산 모델을 사전학습할 때 쓴 가중함수를 그대로 사용하며, 논문은 그 모양도 뒤집힌 U자라고 설명한다.

## 밀도 없이 점수 차만 남는 IKL 기울기

식 (3.1)에는 생성기의 밀도 $q^{(t)}$가 들어 있어 그대로는 계산할 수 없다. 정리 3.3은 $\theta$로 미분하면 밀도가 사라지고 점수만 남는다는 것을 보인다.

확산된 샘플은 초기점과 위너 과정의 궤적 $w$로 결정되므로 $x_t = \mathcal{F}(g_\theta(z), w)$로 쓸 수 있다. 그러면 $\theta$는 두 경로로 목적함수에 들어간다. 하나는 샘플 $x_t$의 위치이고, 다른 하나는 밀도 함수 $q_\theta^{(t)}$ 자체다. 연쇄 법칙을 적용하면 기울기는 두 항의 합 $A+B$가 된다.

밀도 함수를 통한 항 $B$는 0이다.

$$
B = \int_0^T w(t)\,\mathbb{E}_{x_t\sim q_\theta^{(t)}}
\left[\frac{\partial}{\partial\theta}\log q_\theta^{(t)}(x_t)\right]dt
= \int_0^T w(t)\,\frac{\partial}{\partial\theta}\left(\int q_\theta^{(t)}(x_t)\,dx_t\right)dt = 0
$$

기댓값의 $q_\theta^{(t)}$가 로그 미분의 분모와 약분되고, 남은 적분은 항상 1이므로 미분하면 0이 된다. 이 단계에는 미분과 적분의 순서를 바꿀 수 있다는 가정이 필요하다. 논문은 $q_\theta^{(t)}$의 적분 가능성, 거의 모든 $x$에서 $\theta$ 편미분의 존재, 적분 가능한 상계 함수의 존재를 조건으로 둔다. 순서를 바꿀 수 없으면 $B=0$이 보장되지 않고, 이 항에는 계산할 수 없는 밀도의 $\theta$ 미분이 들어 있다.

샘플 위치를 통한 항 $A$에서는 로그 비율의 $x_t$ 기울기가 점수의 차가 된다.

$$
A = \int_{0}^{T} w(t)\,\mathbb{E}_{x_t\sim q^{(t)}}
\left[s_{q^{(t)}}(x_t)-s_{p^{(t)}}(x_t)\right]\frac{\partial x_t}{\partial\theta}\,dt
\tag{A.7}
$$

교사 점수 $s_{p^{(t)}}$는 이미 있다. 모르는 것은 $s_{q^{(t)}}$뿐이고, 이를 보조 확산 모델 $s_\phi$로 대체하면 실제로 사용하는 식이 된다.

$$
\operatorname{Grad}(\theta)
= \int_{t=0}^{T} w(t)\,
\mathbb{E}_{\substack{z\sim p_z,\,x_0=g_\theta(z),\\ x_t\mid x_0\sim p_t(x_t\mid x_0)}}
\left[s_\phi(x_t,t)-s_{p^{(t)}}(x_t)\right]\frac{\partial x_t}{\partial\theta}\,dt
\tag{3.2}
$$

식 (3.2)가 IKL의 정확한 기울기가 되려면 $s_\phi = s_{q^{(t)}}$여야 한다. 근사가 들어가는 곳은 이 치환이며, 보조 모델이 생성기 분포를 얼마나 잘 따라가는지가 기울기의 정확도를 정한다.

경사 하강은 $x_t$를 $s_{p^{(t)}} - s_\phi$ 방향으로 움직인다. 교사 점수는 샘플을 교사 밀도가 높은 곳으로 끌고, $-s_\phi$는 생성기 샘플이 이미 몰려 있는 곳에서 밀어낸다. KL을 $\mathbb{E}_q[\log q] - \mathbb{E}_q[\log p]$로 풀어 쓰면 $s_\phi$ 항은 첫 번째 기댓값에서 나온다. 이 항을 빼면 $-\mathbb{E}_q[\log p]$만 남고, 이 값은 교사 밀도가 높은 곳에 샘플을 모을수록 작아진다. 보조 모델을 따로 학습하는 비용은 이 붕괴를 막는 항을 얻기 위한 것으로 해석할 수 있다.

## 생성기를 뒤쫓는 보조 확산 모델과 교대 학습

![교사 확산 모델이 여러 확산 시간에서 생성기에 기울기를 전달하는 Diff-Instruct 파이프라인](/assets/img/posts/diff-instruct-a-universal-approach-for-transferr/figure1.png){: w="700" }
_그림 1. 생성기는 모든 확산 시간의 신호를 모아 IKL 기울기를 계산한다. 실제 데이터가 들어가는 경로가 없다._

그림 위쪽은 교사의 점수를 $s_{q^{(t)}}$로 적었는데, 논문 본문과 이 글의 표기로는 $s_{p^{(t)}}$에 해당한다.

알고리즘 1은 두 갱신을 번갈아 수행한다. 먼저 생성기의 현재 샘플을 데이터로 삼아 일반적인 노이즈 제거 점수 매칭(denoising score matching)으로 $\phi$를 갱신한다. 그다음 식 (3.2)로 $\theta$를 갱신한다. 교사로 쓰인 [EDM](/posts/edm/)의 확산 과정에서는 $x_t = x_0 + \sigma(t)\epsilon$이므로 조건부 점수가 $-\epsilon/\sigma(t)$이고, 실행 순서는 다음과 같다.

```text
입력: 고정된 교사 점수망 s_p, 생성기 g_θ, 보조 점수망 s_φ, 가중함수 w, 노이즈 σ(t)
초기화: φ ← 교사 가중치

반복:
  # 1단계: 보조 점수망 갱신 (θ 고정)
  z ~ p_z,  ε ~ N(0, I),  t ∈ [0, T] 샘플링
  x0  = g_θ(z)                       # θ로 기울기를 보내지 않음
  x_t = x0 + σ(t)·ε
  L_φ = w(t)·‖ s_φ(x_t, t) + ε/σ(t) ‖²
  φ를 L_φ의 기울기로 갱신

  # 2단계: 생성기 갱신 (φ 고정)
  z ~ p_z,  ε ~ N(0, I),  t ∈ [0, T] 샘플링
  x0  = g_θ(z)
  x_t = x0 + σ(t)·ε
  d   = w(t)·[ s_φ(x_t, t) − s_p(x_t, t) ]   # 상수로 취급
  L_θ = ⟨ d, x_t ⟩                   # θ로 미분하면 식 (3.2)의 피적분항
  θ를 L_θ의 기울기로 갱신
```

- **시간 샘플링 분포가 가중치에 섞인다.** $t$를 균등하게 뽑으면 시간 적분을 상수배까지 추정한다. 다른 분포로 뽑는다면 그 밀도로 나눠야 의도한 $w(t)$가 유지된다.
- **2단계에서 점수망을 통과하는 역전파는 없다.** 식 (3.2)에서 미분되는 것은 $x_t$뿐이다. $d$의 기울기를 끊지 않으면 점수망의 야코비안이 섞인 다른 식을 계산하게 된다.
- **$\phi$를 먼저 갱신한다.** $\phi$를 교사 가중치로 초기화하면 처음에는 $s_\phi = s_{p^{(t)}}$라서 식 (3.2)가 정확히 0이고, 이 상태의 생성기 갱신은 효과가 없다. 알고리즘 1도 $\phi$, $\theta$ 순서로 갱신한다.
- **작은 기울기가 곧 수렴을 뜻하지는 않는다.** 논문은 수렴하면 $s_\phi \approx s_{p^{(t)}}$가 되어 기울기가 0에 가까워진다고 설명한다. 위의 초기 상태처럼 $s_\phi$가 생성기 분포를 아직 반영하지 못해도 기울기는 작을 수 있으므로, 생성 품질을 따로 측정해야 한다.

### 교사 U-Net을 1-step 생성기로 바꾸는 초기화

학생이 교사와 같은 U-Net이면 교사의 점수망을 생성기의 출발점으로 쓸 수 있다. Tweedie 공식에 따르면 점수는 노이즈 섞인 입력을 깨끗한 데이터의 예측으로 바꾼다. 논문은 시간을 $t^{\ast}$ 하나로 고정해 이 변환을 생성기로 삼는다.

$$
x = z + \sigma^2(t^{\ast})\,s_{p^{(t^{\ast})}}(z),
\qquad z\sim\mathcal{N}(0,\sigma^2(t^{\ast})I)
\tag{B.3}
$$

잠재 벡터의 표준편차는 1이 아니라 $\sigma(t^{\ast})$다. 표준정규 노이즈를 그대로 넣으면 네트워크가 가정하는 노이즈 수준과 입력의 크기가 어긋난다. 저자들은 여러 $\sigma(t^{\ast})$가 비슷한 수준의 초기화를 주었기 때문에 데이터셋별로 대략 골랐다고 밝힌다.

| 증류 설정 | CIFAR-10 무조건부 | ImageNet 64×64 | CIFAR-10 조건부 |
|---|---:|---:|---:|
| 학습률 | 1e-5 | 1e-5 | 1e-5 |
| 배치 크기 | 64 | 96 | 64 |
| $\sigma(t^{\ast})$ | 2.5 | 5.0 | 2.5 |
| 학습 반복 | 100k | 50k | 100k |
| GPU 수 | 4 | 8 | 4 |

각 설정에서 $s_\phi$와 $g_\theta$는 같은 값을 쓴다. 옵티마이저는 둘 다 Adam($\beta_0=0.0$, $\beta_1=0.99$)이고, 생성기에는 EDM 학습 코드와 같은 지수이동평균(EMA)을 적용한다.

## SDS와 KL-GAN이 Diff-Instruct로 환원되는 조건

### 출력이 한 점이면 보조 모델이 필요 없다

생성기에 무작위성이 없어 출력이 $g(\theta)$ 한 점이라면 $q^{(0)}$는 디랙 델타 분포다. 이를 확산시킨 주변 분포는 조건부 분포 $p_t(x_t\mid g(\theta))$와 같으므로 $s_{q^{(t)}}$를 해석적으로 알 수 있고, $s_\phi$를 학습할 이유가 없다(따름정리 3.4).

$$
\operatorname{Grad}(\theta)=\int_{t=0}^{T}w(t)\,
\mathbb{E}_{\substack{x_0=g(\theta),\\ x_t\mid x_0\sim p_t(x_t\mid x_0)}}
\left[\nabla_{x_t}\log p_t(x_t\mid x_0)-s_{p^{(t)}}(x_t)\right]
\frac{\partial x_t}{\partial\theta}\,dt
\tag{3.3}
$$

$x_t=\alpha(t)x_0+\sigma(t)\epsilon$에서 조건부 점수는 $-\epsilon/\sigma(t)$다. 교사 점수를 노이즈 예측 $\epsilon_p = -\sigma(t)\,s_{p^{(t)}}$로 바꿔 쓰면 대괄호 안은 $(\epsilon_p-\epsilon)/\sigma(t)$가 되고, 이것이 DreamFusion의 SDS(score distillation sampling) 기울기다. 카메라 시점을 고정한 NeRF의 렌더링 결과가 이 조건에 해당한다.

두 논문은 같은 식에 다른 길로 도달한다. DreamFusion은 확산 모델의 학습 손실을 데이터에 대해 미분한 뒤 점수망의 야코비안을 경험적으로 생략했다. IKL에서 출발하면 그 야코비안이 처음부터 나타나지 않는다.

식 (3.2)와 (3.3)의 차이는 학생 쪽 점수가 주변 분포의 것인지 조건부 분포의 것인지에 있다. 잠재 벡터 $z$에 따라 출력이 달라지는 생성기에서는 둘이 다르므로, 식 (3.3)을 그대로 쓰면 IKL의 기울기가 아니다.

### 시간 0만 남기면 KL-GAN의 생성기 갱신이 된다

최적 판별기 $h(x)=p_d(x)/(p_d(x)+p_g(x))$를 가정하면 $(1-h)/h = p_g/p_d$이다. 따라서 생성기 손실 $\mathbb{E}_z[\log\frac{1-h(g(z))}{h(g(z))}]$는 $p_g$와 $p_d$ 사이의 KL이 된다. 그 기울기는 생성기 점수에서 데이터 점수를 뺀 값에 $\partial x/\partial\theta$를 곱한 형태이며, 식 (3.2)에서 $w(0)=1$, $w(t)=0\ (t>0)$으로 둔 경우와 같다(따름정리 3.5).

$t=0$만 남기면 앞의 선분 예제에서 본 KL의 퇴화도 함께 돌아온다. 학습 구조에도 차이가 있다. GAN은 판별기로 밀도비를 학습하므로 실제 데이터가 필요하지만, Diff-Instruct는 확산 모델로 점수를 얻으므로 교사만 있으면 된다. 논문은 적대적 학습의 mode-drop도 완화할 수 있다고 보지만, 이는 가능성으로 언급한 것이다.

> 부록의 유도를 코드로 옮길 때는 표기를 다시 확인해야 한다. 식 (A.13)은 점수 차를 $s_d - s_g$로 적었지만, $h$의 정의를 대입하면 $s_g - s_d$가 나오고 이것이 식 (3.2)의 방향과 맞는다. 부록 A.3은 $\epsilon_p$를 $-s_{p^{(t)}}/\sigma(t)$로 정의하지만, 식 (A.11)의 계수 $w(t)/\sigma(t)$와 맞으려면 $-\sigma(t)\,s_{p^{(t)}}$여야 한다.
{: .prompt-warning }

## CIFAR-10과 ImageNet 64×64에서 1-step으로 줄인 EDM

증류 실험의 교사는 EDM이다. PD, CD, Diff-Instruct는 모두 EDM 교사와 같은 구조의 U-Net 학생을 사용하므로, NFE(네트워크 평가 횟수)를 추론 비용으로 비교할 수 있다. 다음은 CIFAR-10 무조건부 생성 결과의 일부이며, 마지막 열은 논문 Table 1의 각주 표시와 3.4절의 분류를 따랐다.

| 방법 | NFE | FID ↓ | IS ↑ | 증류에 필요한 데이터 |
|---|---:|---:|---:|---|
| EDM | 35 | 1.97 | - | - |
| CD | 2 | 2.93 | 9.75 | 실제 데이터 |
| CD-LPIPS | 1 | 3.55 | 9.48 | 실제 데이터 |
| **Diff-Instruct** | 1 | 4.53 | 9.89 | 없음 |
| 2-ReFlow (+distill) | 1 | 4.85 | 9.01 | 합성 데이터 |
| CD-L2 | 1 | 7.90 | - | 실제 데이터 |
| PD | 1 | 8.34 | 8.69 | 없음 |
| KD | 1 | 9.36 | - | 합성 데이터 |

Diff-Instruct의 IS는 1-step 방법 중 가장 높고, FID는 CD-LPIPS에 이어 두 번째다. CD는 거리 함수를 LPIPS에서 L2로 바꾸면 FID가 3.55에서 7.90으로 나빠진다. CD-LPIPS의 우위에는 실제 데이터와 학습된 지각 거리(perceptual metric)가 함께 들어가 있으며, Diff-Instruct는 둘 다 쓰지 않는다.

클래스 조건부 결과는 다음과 같다.

| 데이터셋 | 방법 | NFE | FID ↓ |
|---|---|---:|---:|
| CIFAR-10 | EDM | 35 | 1.79 |
| CIFAR-10 | EDM-Heun | 20 | 2.54 |
| CIFAR-10 | **Diff-Instruct** | 1 | 4.19 |
| CIFAR-10 | EDM-Euler | 20 | 6.23 |
| CIFAR-10 | EDM-Heun | 10 | 15.56 |
| CIFAR-10 | EDM | 1 | 314.81 |
| ImageNet 64×64 | EDM | 79 | 2.44 |
| ImageNet 64×64 | CD | 2 | 4.70 |
| ImageNet 64×64 | **Diff-Instruct** | 1 | 5.57 |
| ImageNet 64×64 | CD-LPIPS | 1 | 6.20 |
| ImageNet 64×64 | CD-L2 | 1 | 12.10 |
| ImageNet 64×64 | CT | 1 | 13.00 |
| ImageNet 64×64 | PD | 1 | 15.39 |
| ImageNet 64×64 | EDM-Heun | 10 | 17.25 |

ImageNet 64×64에서는 Diff-Instruct가 비교된 1-step 확산 기반 모델 중 가장 낮은 FID를 기록한다. 다만 CD에 한 단계를 더 허용하면 4.70으로 Diff-Instruct보다 낮아진다. 분류기 가이던스나 DFNO처럼 추가 구조를 쓰는 방법은 추론 시 모델이 훨씬 커진다는 이유로 저자들이 비교에서 제외했다.

논문은 CIFAR-10 조건부에서 1 NFE의 FID 4.19가 교사의 10 NFE 결과 15.56보다 좋다는 점을 들어 10배 이상 가속했다고 결론짓는다. 같은 표에서 교사는 Heun 20 NFE로 2.54를 얻으므로, 이 비교는 교사의 최고 품질을 유지한 가속이 아니라 적은 스텝 구간에서의 우위로 읽어야 한다.

## 보조 점수망이 더하는 시간과 메모리

![CIFAR-10 무조건부 EDM 증류에서 Diff-Instruct와 Consistency Distillation의 FID 수렴 비교](/assets/img/posts/diff-instruct-a-universal-approach-for-transferr/figure3.png){: w="700" }
_그림 2. 논문 Figure 3. 학습 반복 수에 따른 FID 비교이며, CD의 값은 CD 원논문에서 가져온 것이다._

CIFAR-10 무조건부 증류에서 Diff-Instruct의 FID는 그림의 마지막 지점에서 4.6까지 내려간다. 같은 지점에 표시된 CD의 FID는 LPIPS 35.0, L1 75.0, L2 90.0이다. 논문은 Diff-Instruct가 7k 반복 안에 빠르게 수렴하고 CD는 그보다 적은 반복에서 수렴하지 않는다고 설명하며, 가능한 이유로 학생이 1-step 생성기라 여러 시간 인덱스를 학습할 필요가 없다는 점을 든다.

이 그림을 읽을 때는 두 가지를 확인해야 한다. 가로축은 ×1000 단위로 0.72까지만 적혀 있어 본문의 7k와 자릿수가 맞지 않으므로, 반복 수의 절대값보다 같은 지점에서의 FID를 비교하는 편이 안전하다. 또 이 실험의 학습률은 1e-4로 앞의 하이퍼파라미터 표에 있는 1e-5와 달라, 수렴 곡선과 최종 성능 표를 같은 설정의 결과로 단정하기 어렵다.

가로축이 반복 수이므로 반복당 비용도 함께 봐야 한다. V100 2장, 배치 128에서 측정한 결과는 다음과 같다.

| 방법 | GPU 메모리 최대치 (GB) | CPU 메모리 최대치 (GB) | Sec-per-K Iterations |
|---|---:|---:|---:|
| CD | 9.55 | 2.75 | 0.0489 |
| Diff-Instruct | 10.40 | 2.78 | 0.0728 |

반복당 시간은 0.0489에서 0.0728로 약 1.5배다. 한 반복에 $\phi$와 $\theta$의 갱신이 모두 들어가기 때문이다. 시간 단위는 표의 열 이름과 캡션의 설명("each training iteration")이 서로 달라, 절대값보다 두 방법의 비율을 참고하는 편이 안전하다.

GPU 메모리 증가는 9.55GB에서 10.40GB로 0.85GB에 그친다. 학습 메모리의 병목은 역전파용 계산 그래프인데, 두 네트워크를 번갈아 갱신하므로 그래프가 동시에 두 개 생기지 않는다. 추가되는 것은 주로 보조 모델을 저장하는 메모리다. 두 갱신을 하나의 역전파로 합치면 이 이점이 사라질 수 있다.

## 적대적 학습이 끝난 StyleGAN2의 FID를 더 낮추기

두 번째 실험은 U-Net이 아닌 생성기에도 이 방법이 통하는지를 본다. CIFAR-10에서 적대적 학습으로 수렴한 StyleGAN2의 가중치로 생성기를 초기화하고, VP 구조의 EDM을 교사로, 같은 EDM 가중치를 $s_\phi$의 초기값으로 사용한다. 아래 표의 StyleGAN2는 저자들이 직접 학습한 모델이고, ADA+Tune은 공개된 체크포인트를 쓴 경우다.

| 설정 | 생성기 | FID 적용 전 | FID 적용 후 | IS 적용 전 | IS 적용 후 |
|---|---|---:|---:|---:|---:|
| 조건부 | StyleGAN2 | 7.01 | 6.62 | 9.23 ± 0.07 | 9.40 ± 0.06 |
| 조건부 | StyleGAN2+ADA+Tune | 2.42 | 2.27 | 10.14 ± 0.09 | 10.11 ± 0.10 |
| 무조건부 | StyleGAN2 | 8.21 | 7.56 | 9.09 ± 0.09 | 9.16 ± 0.09 |
| 무조건부 | StyleGAN2+ADA+Tune | 2.92 | 2.71 | 9.83 ± 0.04 | 9.86 ± 0.04 |

FID는 네 설정에서 모두 낮아졌다. IS는 조건부 ADA+Tune에서 10.14에서 10.11로 내려갔는데, 함께 보고된 편차 범위 안의 변화다. 일관된 개선이라는 논문의 주장은 FID에 대한 것으로 읽는 것이 정확하다. FID에는 편차가 표기되지 않아, 개선 폭이 작은 설정에서 반복 실행 간 변동과 비교할 수는 없다.

저자들은 개선의 이유로 두 가지 가능성을 제시한다. 첫째, 조건부 CIFAR-10에서 교사 EDM의 FID가 1.79로 StyleGAN2의 2.42보다 좋다. 둘째, IKL은 확산된 데이터까지 고려하므로 적대적 학습이 최소화하는 발산의 퇴화 문제를 피한다. 두 요인을 분리한 비교는 결과 표에 포함되어 있지 않다.

학습 설정은 증류 때와 다르다. 배치 크기는 512이고, 학습률은 조건부 StyleGAN2에서 2e-7, 나머지 세 설정에서 1.5e-6으로 증류의 1e-5보다 작다. 학습 반복은 설정에 따라 6k에서 16k 사이다.

## 교사 하나와 64×64 이하 이미지로 확인한 범위

저자들은 세 가지를 후속 과제로 남긴다.

- 여러 확산 모델을 동시에 교사로 쓰는 방식은 다루지 않았다.
- 실제 데이터를 함께 쓰면 학습에 도움이 될 수 있지만 그 효과는 탐구하지 않았다.
- 사전학습된 교사가 없을 때 교사와 학생을 동시에 학습하는 방식은 가능성으로만 제시했다.

방법의 전제에서 따라 나오는 제약도 있다. 식 (3.2)가 맞추는 대상은 실제 데이터 분포 $p_d$가 아니라 교사 분포 $p^{(0)}$이다. 논문은 $p^{(0)} \approx p_d$를 가정하므로, 교사가 놓치거나 왜곡한 부분을 이 목적함수만으로 바로잡을 근거는 없다. 데이터가 필요 없다는 장점과 교사의 오차를 그대로 물려받는 위험은 같은 전제에서 나온다.

정량 평가는 CIFAR-10과 ImageNet 64×64에 한정되고, GAN 개선은 CIFAR-10에서만 측정했다. FFHQ-64는 생성 샘플로 제시된다. 더 높은 해상도나 텍스트 조건부 생성에서도 같은 이득이 유지되는지는 이 결과만으로 판단할 수 없다. $w(t)$나 $\phi$와 $\theta$의 갱신 비율을 바꾼 비교도 결과 표에 없어, 다른 교사나 생성기에 적용할 때는 이 두 항목을 우선 점검할 필요가 있다.
