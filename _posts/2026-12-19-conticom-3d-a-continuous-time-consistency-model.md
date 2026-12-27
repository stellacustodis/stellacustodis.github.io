---
title: "ConTiCoM-3D: A Continuous-Time Consistency Model for 3D Point Cloud Generation"
seo_title: "ConTiCoM-3D 논문 리뷰: 1~2스텝으로 3D 점군 생성하기"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/conticom-3d-a-continuous-time-consistency-model/
categories:
  - AI
  - Paper Review
tags: [paper-review, consistency-model, point-cloud, 3d-generation, flow-matching]
description: "TrigFlow 경로의 닫힌 형태 예측기를 해석적 flow matching 회귀와 Chamfer 손실로만 학습해, teacher·JVP·잠재 공간 없이 3D 점군을 1~2 스텝으로 생성하는 연속 시간 consistency model을 정리한다. ShapeNet 1-NNA 결과가 범주와 정규화 방식에 따라 어떻게 달라지는지도 함께 본다."
related: [pointflow-3d-point-cloud-generation-with-continu, lion-latent-point-diffusion-models-for-3d-shape, 3d-shape-generation-and-completion-through-point, fast-point-cloud-generation-with-straight-flows, flow-matching, point-voxel-cnn-for-efficient-3d-deep-learning]
paper:
  authors: "Sebastian Eilermann, René Heesch, Oliver Niggemann"
  venue: "3DV 2026"
  institutions: ["Helmut Schmidt University"]
  code: "https://github.com/SEilermann/ConTiCoM_3D"
---

ConTiCoM-3D는 잠재 공간(latent space)을 거치지 않고 원시 점 좌표에서 3D 점군(point cloud)을 직접 생성하는 연속 시간 consistency model(CM)이다. TrigFlow 노이즈 경로 위에서 깨끗한 점군을 닫힌 형태로 예측하는 함수를 정의하고, 학습에는 해석적 속도에 대한 flow matching(FM) 회귀와 Chamfer 거리(Chamfer Distance, CD) 손실만 쓴다. 그래서 사전학습 teacher와 Jacobian-vector product(JVP)가 필요 없다. 저자들은 ShapeNet 단일·다중 클래스 생성에서 1~2 스텝 샘플의 1-NNA와 1~4 스텝의 형상당 추론 시간을 확산 모델, 잠재 CM 등과 비교한다.

## 3D 점군 consistency model을 막던 증류, JVP, 잠재 압축

저자들은 로보틱스, 자율주행, 의료, AR/VR처럼 하드웨어 제약 아래에서 실시간 추론이 자주 요구되는 응용을 전제로 기존 3D 생성 계열의 한계를 정리한다.

| 계열 | 본문이 드는 예 | 저자들이 지적한 한계 |
|---|---|---|
| GAN, VAE | r-GAN, TreeGAN, SetVAE | 추론은 빠르지만 모드 붕괴(mode collapse)와 다양성 부족 |
| 흐름 기반 | PointFlow, ShapeGF | 정확한 우도와 다양한 샘플을 주지만 추론 시 반복 샘플링과 ODE 적분 비용이 크다 |
| 개선된 흐름 기반 | SoftFlow, DPF-Net, PSF | 추론 시간은 줄지만 수작업으로 설계한 사전·동역학이 일반화를 제약 |
| 확산 | DPM, PVD, DiT-3D | 수백 스텝의 디노이징 |
| 잠재 확산·잠재 CM | LION, MLPCM | 추론은 빨라지지만 인코더-디코더 병목에서 구조 아티팩트가 생긴다 |

CM은 시점 $t$에서 노이즈가 섞인 입력 $x_t$를 받아 깨끗한 샘플 $x_0$를 바로 출력하는 함수 $f_\theta(x_t, t)$를 학습한다. 흔히 쓰는 매개변수화는 다음과 같다.

$$
f_\theta(x_t, t) = c_{\text{skip}}(t)\, x_t + c_{\text{out}}(t)\, F_\theta(x_t, t) \tag{5}
$$

스칼라 함수 $c_{\text{skip}}(t)$와 $c_{\text{out}}(t)$는 $f_\theta(x_0, 0) = x_0$를 만족하도록 고른다. 노이즈가 없는 시점에서 $f_\theta$는 항등 함수여야 하고, 이 구조는 그 경계 조건을 학습에 맡기지 않고 계수 선택으로 보장한다.

어려움은 이 $f_\theta$의 학습 방식에 있다. 이산 시간 CM은 인접한 두 시점의 출력을 서로 맞춘다.

$$
\mathbb{E}_{x_t, t}\left[ d\left( f_\theta(x_t, t),\, f_\theta^-(x_{t-\Delta t}, t - \Delta t) \right) \right] \tag{6}
$$

$f_\theta^-$는 stop-gradient 사본이고 $d$는 제곱오차 같은 거리다. 저자들은 이 방식이 대개 사전학습된 확산 teacher를 요구해 비용이 늘고 성능이 teacher 수준에 묶인다고 지적한다. $\Delta t \to 0$으로 보낸 연속 시간 CM은 다음 목적함수를 쓴다.

$$
\mathcal{L}_{\text{cont.CM}} = \mathbb{E}_{x_t, t}\left[ w(t) \left\langle f_\theta(x_t, t),\, \frac{d}{dt} f_\theta(x_t, t) \right\rangle \right] \tag{7}
$$

식 (7)의 시간 미분을 연쇄법칙으로 전개하면 다음과 같다.

$$
\frac{d}{dt} f_\theta(x_t, t) = \frac{\partial f_\theta}{\partial x_t}\,\frac{dx_t}{dt} + \frac{\partial f_\theta}{\partial t}
$$

첫 항은 점군 전체에 대한 Jacobian을 궤적의 속도 벡터에 곱한 JVP다. $x_t \in \mathbb{R}^{M\times 3}$을 펼치면 Jacobian의 크기는 $(3M)\times(3M)$이 된다. 저자들은 이 계산이 고차원 점군에서 비용이 크고 불안정하다고 본다.

저자들에 따르면 다른 우회로도 점 공간에서는 쓰기 어렵다. 증류 기반 CM은 teacher의 약점을 물려받는다. 게다가 점 공간에는 이미지의 지각적 유사도(perceptual metric)처럼 신뢰할 만한 지표가 없어 감독 신호가 약해진다. 잠재 공간 CM은 학습 비용을 줄이지만, 인코더-디코더 압축이 형상을 왜곡한다. 본문 3절은 MLPCM을 teacher 증류를 쓰는 MLPCM(TM)과 쓰지 않는 MLPCM(LCM) 두 가지로 나눠 소개하는데, 뒤의 결과 표를 읽을 때 이 구분이 필요하다. ConTiCoM-3D는 이 세 경로를 모두 피하도록 설계됐다. teacher, JVP, 잠재 공간 없이 원시 점 공간에서 학습하는 연속 시간 CM이다.

## TrigFlow 경로에서 깨끗한 점군을 닫힌 형태로 되돌리는 예측기

데이터셋 $\mathcal{X} = \{X_i\}_{i=1}^N$의 각 원소 $X_i \in \mathbb{R}^{M\times 3}$은 순서가 없는 점 $M$개로 이루어진다. 실험에서는 모든 형상을 2048점으로 균일하게 재샘플링한다. 이후 식에 쓰는 기호는 다음과 같다.

| 기호 | 정의와 역할 |
|---|---|
| $x_0 \in \mathbb{R}^{M\times 3}$ | 깨끗한 점군 |
| $z \sim \mathcal{N}(0, \sigma_d^2 I)$ | $x_0$와 같은 크기의 가우시안 노이즈 |
| $t \in [0, T_{\max}]$, $T_{\max} = \pi/2$ | 시간. $t=0$은 데이터, $t=T_{\max}$는 노이즈 쪽 끝 |
| $\sigma_d > 0$ | 데이터 척도. 네트워크 입력을 $x_t/\sigma_d$로 나누고 출력에 $\sigma_d$를 곱한다 |
| $F_\theta$ | 시간 조건 속도 네트워크. 출력은 $x_t$와 같은 $M\times 3$ |
| $v_\theta = F_\theta(x_t/\sigma_d, t)$ | Algorithm 1의 표기. 속도 예측은 $\sigma_d v_\theta$다 |

전방 과정은 TrigFlow를 따른다.

$$
x_t = \cos(t)\, x_0 + \sin(t)\, z, \qquad z \sim \mathcal{N}(0, \sigma_d^2 I) \tag{9}
$$

$t=0$에서 $x_t = x_0$이고, $t=T_{\max}$에서 $x_t = z$다. 두 계수의 제곱합은 항상 1이다. $(x_0, z)$ 쌍을 고정하고 시간에 대해 미분하면 회귀 목표가 되는 해석적 속도를 얻는다.

$$
\frac{dx_t}{dt} = -\sin(t)\, x_0 + \cos(t)\, z \tag{11}
$$

이 글에서는 식 (11)의 우변을 $\dot{x}_t$로 쓴다.

예측기는 이 속도를 CM 매개변수화에 대입한 닫힌 형태다.

$$
f_\theta(x_t, t) = \cos(t)\, x_t - \sin(t)\, \sigma_d F_\theta(x_t/\sigma_d, t) \tag{10}
$$

이 식은 2.2절의 식 (8)과 같은 형태다. 식 (5)와 대응시키면 $c_{\text{skip}}(t) = \cos(t)$, 출력 항의 계수가 $-\sigma_d\sin(t)$, 네트워크 입력이 $x_t/\sigma_d$인 경우다. $\cos 0 = 1$, $\sin 0 = 0$이므로 $f_\theta(x, 0) = x$는 네트워크 출력과 관계없이 성립한다.

본문의 Proposition 1(closed-form recovery)은 "$F_\theta$가 해석적 속도와 일치하면 모든 $t \in [0, T_{\max}]$에서 $f_\theta(x_t, t) = x_0$"라고 주장하고, 증명은 부록 8에 둔다. 이 주장은 식 (9)와 (11)을 조합하면 바로 확인된다.

$$
\cos(t)\, x_t - \sin(t)\, \dot{x}_t = \cos^2(t)\, x_0 + \cos(t)\sin(t)\, z - \sin(t)\cos(t)\, z + \sin^2(t)\, x_0 = x_0
$$

즉 $x_0$는 $x_t$와 $\dot{x}_t$의 고정된 선형 결합이고, 식 (10)은 이 결합에서 $\dot{x}_t$ 자리에 속도 예측 $\sigma_d v_\theta$를 넣은 식이다. 따라서 속도 예측이 정확하면 $x_0$도 정확히 복원된다.

이 전제는 샘플 단위의 조건이다. $\dot{x}_t$는 $x_t$를 만든 $(x_0, z)$ 쌍에 의존하지만, $F_\theta$가 보는 것은 $x_t$와 $t$뿐이다. 식 (12)의 기대 제곱오차를 $(x_t, t)$의 모든 함수에 대해 최소화하면 그 해는 조건부 기댓값 $\sigma_d v_\theta^{\ast} = \mathbb{E}[\dot{x}_t \mid x_t, t]$다. $x_t$를 고정하면 식 (10)은 속도 예측에 대해 선형이므로 다음이 성립한다.

$$
f_\theta^{\ast}(x_t, t) = \cos(t)\, x_t - \sin(t)\, \mathbb{E}[\dot{x}_t \mid x_t, t] = \mathbb{E}[x_0 \mid x_t, t]
$$

정리하면 Proposition 1이 보장하는 것은 이 매개변수화가 정확한 속도를 정확한 $x_0$로 옮긴다는 점이다. 속도 회귀 항만 놓고 보면, 최적점에서 실제로 얻는 것은 $x_t$가 주어졌을 때 $x_0$의 사후 평균이다.

![TrigFlow 전방 경로와 시간 조건 예측기의 구조](/assets/img/posts/conticom-3d-a-continuous-time-consistency-model/figure1.png){: w="800" }
_그림 1. 위쪽 화살표 방향으로 깨끗한 점군 $x_0$가 노이즈 점군으로 바뀐다. 아래쪽 곡선 화살표는 $(x_t, t)$, $(x_{t'}, t')$, $(x_T, T)$ 어느 시점에서든 $f_\theta$가 $(x_0, 0)$으로 바로 돌아가는 사상을 나타낸다. 식 (10)의 예측기가 맡는 역할이다._

## 하나의 x0 예측을 점별 제곱오차와 Chamfer 거리로 함께 맞추는 손실

학습 손실은 두 항으로 구성된다. 첫째 항은 식 (11)의 해석적 속도에 대한 회귀다.

$$
\mathcal{L}_{\mathrm{FM}} = \left\| \sigma_d\, F_\theta(x_t/\sigma_d, t) - (\cos(t)\, z - \sin(t)\, x_0) \right\|_2^2 \tag{12}
$$

식 (12)는 식 (3)의 TrigFlow 목적함수에서 시간 가중치 $w(t)$를 뺀 형태이며, Algorithm 1의 7행에 해당한다. 저자들은 이 목표가 할선(secant) 기반 consistency 손실과 달리 편향이 없고, 분산이 줄며, 고차 미분이 필요 없다고 설명한다. 손실에는 $F_\theta$를 한 시점에서 평가한 값만 들어가므로 식 (7)의 $\frac{d}{dt}f_\theta$, 곧 JVP가 필요 없다.

둘째 항은 Chamfer 재구성 항이다.

$$
\mathcal{L}_{\mathrm{CD}} = \mathrm{CD}(f_\theta(x_t, t), x_0) \tag{13}
$$

CD는 대칭 제곱 Chamfer 거리를 점 수 $M$으로 정규화한 값이며, 점의 순서를 바꿔도 값이 변하지 않는다(permutation-invariant). 최종 손실과 시간 가중치는 다음과 같다.

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{FM}} + \lambda_{\mathrm{CD}}(t)\, \mathcal{L}_{\mathrm{CD}} \tag{14}
$$

$$
\lambda_{\mathrm{CD}}(t) = \lambda_{\min} + (\lambda_{\max} - \lambda_{\min}) \cos^2(t) \tag{15}
$$

$\lambda_{\min} = 0.1$, $\lambda_{\max} = 0.3$이다. $\cos^2(t)$ 항 때문에 Chamfer 가중치는 $t=0$에서 $\lambda_{\max}$, $t=T_{\max}$에서 $\lambda_{\min}$이 되어 데이터에 가까운 시점에서 커진다. 저자들은 이전 CM들과 달리 EMA teacher 없이 학습한다.

두 항의 관계는 식 (10)과 앞의 항등식에서 바로 유도된다. 식 (10)에서 $x_0 = \cos(t)\, x_t - \sin(t)\, \dot{x}_t$를 빼면 다음을 얻는다.

$$
f_\theta(x_t, t) - x_0 = -\sin(t)\, \bigl( \sigma_d v_\theta - \dot{x}_t \bigr)
$$

따라서 $t \in (0, T_{\max}]$에서 다음이 성립한다.

$$
\mathcal{L}_{\mathrm{FM}} = \frac{\lVert f_\theta(x_t, t) - x_0 \rVert_2^2}{\sin^2(t)}
$$

즉 속도 회귀 항은 $x_0$ 예측의 점별 제곱오차에 $1/\sin^2(t)$ 가중치를 준 것과 같다. 점별 항은 식 (9)가 만드는 행 대응에 의존한다. 같은 행의 $x_0$ 점과 $z$ 점이 섞여 $x_t$의 그 행이 되기 때문이다. 반면 Chamfer 항은 같은 예측 $f_\theta$를 점 순서와 무관한 집합 거리로 비교하므로 이 대응을 쓰지 않는다.

같은 관계를 손실 가중치에 적용할 수 있다. $x_0$ 오차를 기준으로 보면 Chamfer 항 계수와 점별 항 계수의 비율은 $\lambda_{\mathrm{CD}}(t)\sin^2(t)$이고, $t \to 0$이면 0으로 간다. 식 (15)가 $t=0$ 쪽에서 Chamfer 가중치를 키운다는 설명은 식 (14)에 적힌 절대 가중치를 기준으로 한 것이고, $x_0$ 오차로 환산하면 데이터 근처에서는 점별 항의 계수가 상대적으로 더 크다. 두 항의 실제 균형은 아래에서 다루는 손실 축약(reduction) 방식에도 달려 있다.

Algorithm 1을 shape과 함께 다시 쓰면 다음과 같다. $B$는 배치 크기다.

```text
# 입력: 학습 배치 x_0 (B, M, 3), σ_d, T_max = π/2, λ_min = 0.1, λ_max = 0.3
for each epoch:
  for each batch x_0:
    t    ~ U(0, T_max)                              # 샘플별인지 배치 공통인지 표기로 정해지지 않음
    z    ~ N(0, σ_d² I)                             # (B, M, 3), x_0와 무관하게 추출
    x_t  = cos(t)·x_0 + sin(t)·z                    # 식 (9)
    v    = F_θ(x_t / σ_d, t)                        # (B, M, 3)
    f    = cos(t)·x_t − sin(t)·σ_d·v                # 식 (10), x_0 예측
    L_FM = ‖σ_d·v − (cos(t)·z − sin(t)·x_0)‖²       # 식 (12), 행(점) 대응 사용
    L_CD = CD(f, x_0)                               # 식 (13), 점 순서 불변
    λ    = λ_min + (λ_max − λ_min)·cos²(t)          # 식 (15)
    L    = L_FM + λ·L_CD                            # 식 (14)
    θ 갱신                                          # 실험: Adam, 학습률 1e-4 고정, EMA teacher 없음
```

재현할 때 식만으로는 정해지지 않는 지점이 몇 가지 있다.

- 손실 축약: 식 (13)의 CD는 $M$으로 정규화한다고 명시되어 있다. 반면 식 (12)의 $\lVert\cdot\rVert_2^2$이 $M\times 3$ 원소에 대한 합인지 평균인지는 식만으로 알 수 없고, 어느 쪽이냐에 따라 $\lambda_{\min} = 0.1$, $\lambda_{\max} = 0.3$의 실효 크기가 달라진다.
- 시간 샘플링 단위: Algorithm 1은 배치 루프 안에서 $t$를 뽑는다고만 적는다. 샘플마다 다른 $t$를 쓰는지 배치 전체가 하나를 공유하는지는 표기로 정해지지 않는다.
- $\sigma_d$의 값: 본문에는 값이 나오지 않는다. 저자들은 구조와 학습 세부를 부록 7에 둔다고 밝힌다.
- 점 순서: $\mathcal{L}_{\mathrm{FM}}$은 $x_t$, $x_0$, $z$의 행 대응을 전제한다. $x_t$를 만든 뒤 한쪽의 점 순서만 섞으면 목표가 어긋난다. 순서 불변성은 Chamfer 항에만 있다.

## 노이즈 끝점에서 한 번 평가하기와 Euler로 나눠 적분하기

단일 스텝 생성은 $T = T_{\max}$에서 예측기를 한 번 평가한다.

$$
\hat{x}_0 = f_\theta(x_T, T), \qquad x_T \sim \mathcal{N}(0, \sigma_d^2 I) \tag{16}
$$

식 (10)에 $\cos(T_{\max}) = 0$, $\sin(T_{\max}) = 1$을 대입하면 $\hat{x}_0 = -\sigma_d F_\theta(x_T/\sigma_d, T_{\max})$다. 네트워크 출력에 $-\sigma_d$를 곱한 값이 곧 샘플이다.

더 높은 품질이 필요하면 총 스텝 수 $S$를 정하고, $[0, T_{\max}]$를 간격 $\Delta = T_{\max}/S$로 균등하게 나눈다. 그다음 2.1절의 TrigFlow PF-ODE

$$
\frac{dx_t}{dt} = \sigma_d F_\theta\!\left( \frac{x_t}{\sigma_d}, t \right) \tag{4}
$$

를 역방향으로 명시적 Euler 적분한다.

$$
x_{t-\Delta} = x_t - \Delta\, \sigma_d\, F_\theta(x_t/\sigma_d, t) \tag{17}
$$

$t$는 $T_{\max}, T_{\max}-\Delta, \dots, \Delta$ 순서로 진행한다. 본문에 따르면 국소 오차 제어를 위해 Heun 제안(proposal)을 선택적으로 쓸 수 있고, 채택된 상태는 Euler 갱신을 따른다. 이 다단계 경로는 중간에 식 (10)의 예측기를 호출하지 않고 속도만 적분한다.

```text
# 단일 스텝, 식 (16)
x_T  ~ N(0, σ_d² I)                          # (M, 3)
x̂_0 = −σ_d · F_θ(x_T / σ_d, T_max)          # 식 (10)에 cos(T_max)=0, sin(T_max)=1 대입

# S 스텝 Euler, 식 (17)
Δ = T_max / S
x ~ N(0, σ_d² I)                             # (M, 3)
for k = 0 .. S−1:
    t = T_max − k·Δ                          # T_max, T_max−Δ, ..., Δ
    x = x − Δ · σ_d · F_θ(x / σ_d, t)
return x                                     # t = 0의 상태
```

식 (17)에서 $S=1$로 두면 결과는 $x_T - T_{\max}\, \sigma_d F_\theta(x_T/\sigma_d, T_{\max})$이므로 식 (16)과 다르다. Proposition 1과 같은 이상화, 곧 $\sigma_d v_\theta = \dot{x}_t$를 넣어 보면 차이가 분명해진다. $t = T_{\max}$에서 $x_T = z$, $\dot{x}_T = -x_0$이므로 식 (16)은 $x_0$를 내지만, Euler 한 스텝은 $z + \frac{\pi}{2} x_0$를 낸다. 식 (10)은 삼각함수 곡선 경로의 끝점을 닫힌 형태로 계산하는 반면, Euler 갱신은 출발점의 접선을 따라가기 때문이다. 결과 표의 "S=1"이 식 (16)인지 Euler 1스텝인지는 4.3절 설명만으로는 알 수 없고, 5.3절은 $S = 1, 2, 4$를 Euler와 Heun 양쪽으로 비교했다고도 적는다. 재현할 때는 스텝 수별로 어느 갱신식을 쓰는지 공개 코드에서 확인해야 한다.

앞 절의 사후 평균 관계를 식 (16)이 평가하는 경계에 적용하면, 단일 스텝 생성에서 확인할 지점이 하나 더 생긴다. 식 (9)에서 $t = T_{\max}$이면 $x_T = z$이고, Algorithm 1의 3행은 $z$를 $x_0$와 무관하게 $\mathcal{N}(0, \sigma_d^2 I)$에서 뽑는다. 이 시점의 예측을 $y = f_\theta(x_T, T_{\max})$라 하면 식 (12)는 $\lVert y - x_0 \rVert_2^2$, 식 (13)은 $\mathrm{CD}(y, x_0)$가 된다. $x_0$가 $x_T$와 독립이므로, 최소화할 기대 손실 $\mathbb{E}_{x_0}\bigl[\lVert y - x_0 \rVert_2^2 + \lambda_{\min}\, \mathrm{CD}(y, x_0)\bigr]$은 $x_T$가 무엇이든 같다. 손실의 최적해만 놓고 보면 $x_T$마다 다른 형상을 낼 이유가 없고, 점별 항만 보면 최적 출력은 $\mathbb{E}[x_0]$다.

반면 그림 2의 캡션은 1스텝 샘플이 다양성을 유지한다고 적는다. 4절은 이 경계에서 샘플 간 차이가 어디서 생기는지 다루지 않는다. 학습된 네트워크가 최적해에서 벗어나 있을 수도 있고, $t < T_{\max}$에서 학습한 동작이 경계까지 이어졌을 수도 있는데, 본문 결과만으로는 원인을 가려낼 수 없다. 재현할 때는 학습 중 $T_{\max}$ 근방의 시간 샘플링과 추론 시 실제로 평가하는 시점을 공개 코드에서 함께 확인할 필요가 있다.

## ShapeNet 단일 클래스 1-NNA: 범주와 정규화에 따라 달라지는 1스텝과 2스텝

단일 클래스 실험은 [PointFlow](/posts/pointflow-3d-point-cloud-generation-with-continu/)의 프로토콜을 따라 ShapeNet의 비행기, 의자, 자동차 범주마다 모델을 따로 학습한다. 다중 클래스 실험은 ShapeNet-vol의 13개 범주로 한 모델을 학습한다. 모든 형상은 2048점이다.

평가 지표는 1-최근접 이웃 정확도(1-Nearest Neighbor Accuracy, 1-NNA)이며, CD와 EMD(Earth Mover's Distance) 두 거리로 각각 계산한다. 저자들은 값이 낮을수록 충실도와 다양성의 균형이 좋다고 설명한다. 데이터는 $[-1, 1]$로 정규화하는데, 표 1은 학습·테스트 데이터 전체에 대한 전역 정규화를, 표 4는 형상별 정규화를 쓴다.

백본은 [PVCNN(Point-Voxel CNN)](/posts/point-voxel-cnn-for-efficient-3d-deep-learning/) U-Net에 PointNet++의 set abstraction과 feature propagation 모듈을 더한 구조다. 시간 조건은 병목에 사인파 임베딩(sinusoidal embedding)으로 넣는다. 학습은 NVIDIA L40S 2장에서 4일 동안 진행했고, Adam과 고정 학습률 $1\times 10^{-4}$를 썼다.

다음은 논문 Table 1(전역 정규화, 1-NNA, 낮을수록 좋음)에서 주요 비교 대상만 발췌한 것이다.

| 방법 | 비행기 CD | 비행기 EMD | 의자 CD | 의자 EMD | 자동차 CD | 자동차 EMD |
|---|---:|---:|---:|---:|---:|---:|
| PVD | 73.82 | 64.81 | 56.26 | 53.32 | 54.55 | 53.83 |
| LION | 67.41 | 61.23 | 53.70 | 52.34 | 53.32 | 54.55 |
| DiT-3D | 69.42 | 65.08 | 55.59 | 54.91 | 53.87 | 53.02 |
| PSF | 71.11 | 61.09 | 58.92 | 54.45 | 57.19 | 56.07 |
| 3DQD | 56.29 | 54.78 | 55.61 | 52.94 | 55.75 | 52.80 |
| MLPCM(TM) | 65.12 | 58.70 | 51.48 | 50.06 | 51.17 | 48.92 |
| MLPCM(LCM) | 67.22 | 60.32 | 53.63 | 51.74 | 53.82 | 52.75 |
| ConTiCoM-3D (S=1) | 64.89 | 61.77 | 54.30 | 50.52 | 53.30 | 51.40 |
| ConTiCoM-3D (S=2) | 70.20 | 66.56 | 50.90 | 49.24 | 50.83 | 48.77 |

원문 표 1의 모든 행과 비교해도, 2스텝 ConTiCoM-3D는 의자와 자동차의 CD·EMD 네 칸에서 가장 낮다. 비행기에서는 3DQD가 CD 56.29, EMD 54.78로 가장 낮고, ConTiCoM-3D끼리 비교해도 1스텝(64.89, 61.77)이 2스텝(70.20, 66.56)보다 낮다. 5.2절은 2스텝이 세 범주 전반에서 가장 낮은 EMD를 얻었다고 적지만, 표 1에서 이 서술이 성립하는 범주는 의자와 자동차다.

형상별 정규화를 쓴 Table 4에서는 순위가 달라진다.

| 방법 | 비행기 CD | 비행기 EMD | 의자 CD | 의자 EMD | 자동차 CD | 자동차 EMD |
|---|---:|---:|---:|---:|---:|---:|
| LION | 76.30 | 67.04 | 56.50 | 53.85 | 59.52 | 49.29 |
| ShapeGF | 81.23 | 80.86 | 58.01 | 61.25 | 61.79 | 57.24 |
| MLPCM(TM) | 73.28 | 63.08 | 56.20 | 53.16 | 58.31 | 47.74 |
| MLPCM(LCM) | 75.56 | 66.85 | 58.58 | 55.32 | 61.28 | 49.91 |
| ConTiCoM-3D (S=1) | 74.98 | 70.01 | 57.68 | 56.78 | 59.77 | 53.05 |
| ConTiCoM-3D (S=2) | 74.22 | 68.54 | 56.11 | 53.09 | 55.43 | 54.22 |

2스텝은 의자 CD·EMD와 자동차 CD에서 가장 낮다. 비행기의 두 지표와 자동차 EMD에서는 teacher 증류를 쓰는 MLPCM(TM)이 가장 낮고(비행기 73.28, 63.08, 자동차 EMD 47.74), 자동차 EMD에서는 2스텝(54.22)이 1스텝(53.05)보다 높다. teacher를 쓰지 않는 방법과 비교해도 비행기 EMD와 자동차 EMD 두 칸에서는 MLPCM(LCM)과 LION이 2스텝보다 낮다. 비행기 EMD는 MLPCM(LCM) 66.85, LION 67.04 대 2스텝 68.54이고, 자동차 EMD는 49.91, 49.29 대 54.22다. 결론 절의 "teacher를 쓰지 않는 방법 중 최고 성능"이라는 서술은 정규화 방식과 지표별로 나눠 읽어야 한다.

저자들은 [LION](/posts/lion-latent-point-diffusion-models-for-3d-shape/), MLPCM 같은 잠재 방식과의 차이를 원시 점 공간에서 인코더-디코더 아티팩트를 피한 결과로 설명한다. 그런데 5.3절에 요약된 ablation 항목에는 같은 백본에서 잠재 공간 유무만 바꾼 비교가 없다. 따라서 이 설명은 그림 2의 정성 비교와 표의 수치에 근거한 해석이다.

![단일 클래스 생성 샘플 비교: ConTiCoM-3D 1스텝과 MLPCM](/assets/img/posts/conticom-3d-a-continuous-time-consistency-model/figure2.png){: w="700" }
_그림 2. 비행기·의자·자동차 단일 클래스 생성 샘플. 위 줄은 ConTiCoM-3D 1스텝, 아래 줄은 MLPCM이다. 저자들은 아래 줄의 결함을 잠재 병목에서 오는 압축 아티팩트로 설명한다._

## 13개 클래스 ShapeNet-vol과 형상당 0.22~0.42초 추론

5.4절은 다중 클래스 설정만 기술한다. 한 모델을 13개 범주에 함께 학습하는 무조건부(unconditional) 생성이며, 형상 분포가 다봉(multimodal)이어서 더 어렵다고 설명한다. 결과는 Table 3에 있고, 결론 절이 이를 요약한다.

| 방법 | CD | EMD |
|---|---:|---:|
| Tree-GAN | 96.80 | 96.60 |
| PointFlow | 63.25 | 66.05 |
| ShapeGF | 55.65 | 59.00 |
| SetVAE | 79.25 | 95.25 |
| PDGN | 71.05 | 86.00 |
| DPF-Net | 67.10 | 64.75 |
| DPM | 62.30 | 86.50 |
| PVD | 58.65 | 57.85 |
| LION | 51.85 | 48.95 |
| MLPCM(TM) | 50.17 | 47.84 |
| MLPCM(LCM) | 53.85 | 52.45 |
| ConTiCoM-3D (S=1) | 49.30 | 46.50 |
| ConTiCoM-3D (S=2) | 48.90 | 45.21 |

2스텝이 CD 48.90, EMD 45.21로 두 지표 모두 가장 낮고, 1스텝(49.30, 46.50)도 MLPCM(TM)(50.17, 47.84)보다 낮다. 비교 대상의 범위는 표 1과 다르다. 표 3에는 단일 클래스 표 1에 있던 3DQD, DiT-3D, PSF가 없고, 캡션에 정규화 방식도 적혀 있지 않다.

추론 효율은 Table 2에서 비교한다. 수치는 배치 크기 1에서 형상 하나당 wall-clock 시간(초)이다.

| 방법 | 스텝 | 시간(초) |
|---|---:|---:|
| LION (DDPM) | 1000 | 27.09 |
| LION (DDIM) | 1000 | 27.09 |
| LION (DDIM) | 100 | 3.07 |
| LION (DDIM) | 10 | 0.47 |
| DPM | 1000+ | 22.80 |
| PVD | 1000 | 29.90 |
| PVD-DDIM | 100 | 3.15 |
| 1-GAN | 1 | 0.03 |
| SetVAE | 1 | 0.03 |
| PSF | 1 | 0.04 |
| MLPCM | 1 | <0.5 |
| ConTiCoM-3D | 1 | 0.22 |
| ConTiCoM-3D | 2 | 0.37 |
| ConTiCoM-3D | 4 | 0.42 |

1000 스텝 수준의 확산 모델(PVD 29.90초, DPM 22.80초)에 비하면 ConTiCoM-3D는 1~4 스텝에서 0.22~0.42초가 걸린다. 반면 10스텝 DDIM을 쓴 LION(0.47초)은 4스텝 ConTiCoM-3D(0.42초)와 비슷한 수준이고, 1스텝 GAN·VAE(0.03초)와 PSF(0.04초)는 더 빠르다. MLPCM은 "<0.5"라는 상한으로만 적혀 있어, 이 표만으로는 ConTiCoM-3D 1스텝(0.22초)과 순서를 매길 수 없다.

본문은 PSF와 MLPCM처럼 증류를 쓰는 1스텝 방법이 더 빠를 수 있지만 기하 충실도를 희생한다고 설명하며, 그 근거로 CD/EMD 결과를 든다. 표 1에서 PSF는 비행기 EMD(61.09 대 61.77)를 제외한 다섯 칸에서 1스텝 ConTiCoM-3D보다 높아 이 설명과 맞는다. 반면 MLPCM(TM)은 비행기 CD(65.12 대 64.89)를 제외한 다섯 칸에서 1스텝 ConTiCoM-3D보다 낮아, 이 설명이 MLPCM에는 그대로 들어맞지 않는다. 표 2의 MLPCM 행이 TM과 LCM 중 어느 변형인지도 표에 적혀 있지 않다.

측정 조건에도 확인할 부분이 있다. 저자들은 실행 시간이 구현과 하드웨어에 따라 달라질 수 있다고 명시하지만, 기준선 수치를 같은 하드웨어에서 다시 측정했는지는 표 주변 설명에 나오지 않는다. 2스텝 0.37초에서 4스텝 0.42초로의 증가폭은 스텝 수에 비례하지 않는데, 본문은 실행 시간의 구성을 분해해 보이지 않는다. 학습 비용은 L40S 2장에서 4일이라는 설정만 제시되며, 기준선과의 비교는 추론 시간에 한정된다.

## 부록 10으로 미룬 손실·스케줄·스텝 수 ablation과 노이즈 보간

5.3절은 ablation 결과를 요약만 하고, 수치 표는 모두 부록 10에 둔다고 밝힌다. 요약된 내용은 다음과 같다.

| 비교 | 본문 요약 |
|---|---|
| 손실 구성 | FM만 쓰면 다양하지만 기하가 부정확하다. Chamfer만 쓰면 충실도는 오르지만 mode collapse가 생긴다. 둘을 시간 가중치로 결합했을 때 1-NNA, MMD, COV, JSD 전반에서 균형이 가장 좋다 |
| 노이즈 스케줄 | TrigFlow가 선형·코사인 스케줄보다 소수 스텝 생성의 안정성과 충실도가 높다 |
| 샘플링 스텝 | $S = 1, 2, 4$를 Euler와 Heun으로 비교했다. 1스텝에서 2스텝으로 갈 때 크게 개선되고, 그 이후로는 개선 폭이 줄어든다. Heun은 단일 스텝에서 약간의 개선을 주지만 계산 비용이 소폭 늘어난다 |

결론 절은 이 세 결과를 근거로 각 설계 요소가 필요하고 충분하다고 정리하지만, 그 판단의 근거가 되는 수치는 본문이 아닌 부록 10에 있다. 본문 요약에는 어느 범주와 정규화에서 잰 값인지, 단일 스텝 평가에 Heun을 어떻게 적용했는지도 적혀 있지 않다. 그래서 "1스텝에서 2스텝으로 크게 개선"이라는 요약은 표 1 비행기와 표 4 자동차 EMD에서 1스텝이 더 낮았다는 결과와 함께 읽어야 한다.

Chamfer만으로 학습했을 때 mode collapse가 생긴다는 관찰은 앞 절의 계산과 어긋나지 않는다. 노이즈 쪽 경계에서는 집합 거리도 $x_T$마다 다른 출력을 요구하지 않기 때문이다. 본문이 원인을 분석하지 않으므로 이 연결은 해석으로 남는다.

저자들은 노이즈 보간으로 표현의 연속성(representation continuity)을 확인한다. $z_1, z_2 \sim \mathcal{N}(0, I)$ 사이를 $z_\alpha = (1-\alpha) z_1 + \alpha z_2$로 잇고, 각 지점에서 $\hat{x}_0 = f_\theta(x_T, T_{\max})$로 형상을 생성한다. 저자들은 논문 그림 3의 비행기 형상 전이가 매끄럽고 구조적으로 일관되다고 보고, 이를 연속적인 기하 인식 흐름을 학습했다는 증거로 해석한다. 그런데 보간 절의 노이즈 표기 $\mathcal{N}(0, I)$는 식 (16)의 $\mathcal{N}(0, \sigma_d^2 I)$와 척도가 다르게 적혀 있고, $z_\alpha$와 $x_T$의 관계도 식으로 연결되어 있지 않다. 보간을 재현할 때는 노이즈 척도를 공개 코드에서 확인해야 한다.

## 고정 2048점 합성 형상과 거리 지표에 묶인 검증 범위

저자들은 다음 한계를 밝힌다. 평가는 주로 2048점으로 고정된 ShapeNet-vol에서 이루어졌고, 실제 스캔이나 부분 관측·노이즈·불균일 밀도를 가진 점군은 시험하지 않았다. 평가 지표는 CD/EMD와 관련 집합 지표 같은 기하 거리뿐이고, 의미 수준이나 과제 기반 평가는 없다. 얇은 구조를 가진 일부 범주에서는 매우 적은 스텝으로 샘플링할 때 품질 격차가 더 크다. 계산 자원 제약으로 모든 표에 다중 시드 신뢰구간을 보고하지도 않았다.

후속 과제로는 스캔 형태의 데이터 분포, 더 크고 다양한 데이터셋, 더 높은 점 해상도, 더 포괄적인 평가 프로토콜로의 확장을 든다. 조건부·가이드 생성, 장면 수준 모델링, 고해상도·부분 스캔 처리, 그리고 consistency와 확산식 가이드를 결합한 학습 목적도 방향으로 제시한다.

다중 시드 신뢰구간이 없다는 점은 결과 해석에 직접 영향을 준다. 표 1의 의자 CD(2스텝 50.90, MLPCM(TM) 51.48)와 자동차 EMD(48.77, 48.92)처럼 차이가 작은 비교에서는 시드에 따른 변동을 판단할 근거가 없다. 단일 클래스 순위가 정규화 방식(표 1과 표 4)에 따라 바뀐다는 점도 같은 맥락에서 우위의 범위를 제한한다. 또 초록과 결론은 확장 가능한(scalable) 해법이라고 서술하지만, 실험에서 점 수는 2048로 고정되어 있어 점 수를 늘렸을 때의 품질과 비용은 본문 실험의 범위 밖이다.
