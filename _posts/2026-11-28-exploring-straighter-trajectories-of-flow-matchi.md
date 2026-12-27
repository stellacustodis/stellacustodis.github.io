---
title: "Straighter Flow Matching via a Diffusion-Based Coupling Prior"
seo_title: "StraightFM 논문 리뷰: 확산 모델 짝짓기로 더 곧은 플로 매칭"
date: 2026-11-28 14:42:37 +0900
permalink: /posts/exploring-straighter-trajectories-of-flow-matchi/
categories:
  - AI
  - Paper Review
tags: [paper-review, flow-matching, diffusion, few-step-generation, guided-sampling]
description: "StraightFM은 사전학습된 확산 모델이 짝지은 노이즈와 이미지로 플로 매칭의 속도장을 학습한다. CIFAR-10과 CelebA-HQ에서 샘플링 스텝에 따른 성능을 비교하고, 재학습 없이 에너지 경사로 조건을 반영하는 방법을 살펴본다."
related: [flow-matching, rectified-flow, edm, ldm, ddim]
paper:
  authors: "Siyu Xing, Jie Cao, Huaibo Huang, Haichao Shi, and Xiao-Yu Zhang"
  venue: "PRCV 2025"
  institutions: ["Chinese Academy of Sciences", "University of Chinese Academy of Sciences"]
  arxiv: "https://arxiv.org/abs/2311.16507v2"
---

## 같은 노이즈에서 나온 Rectified Flow와 확산 모델의 종점

[플로 매칭](/posts/flow-matching/)에서는 샘플 쌍마다 두 점을 잇는 직선 경로를 지정할 수 있다. 적은 스텝으로 생성하려면 여러 쌍에서 학습한 하나의 속도장도 수치 적분으로 따라가기 쉬운 궤적을 만들어야 한다. StraightFM은 사전학습된 확산 모델이 만든 이미지를 생성에 사용한 초기 노이즈와 짝짓고, 두 점을 잇는 직선의 속도를 학습한다.

독립 결합에서는 가우시안 노이즈와 데이터 샘플을 따로 뽑아 짝을 만든다. 최적수송 기반 OT-CFM은 미니배치 안에서 짝을 찾으므로 후보가 배치에 들어온 샘플로 제한된다. [Rectified Flow](/posts/rectified-flow/)의 반복 학습은 앞 라운드 모델로 새 결합을 만든 뒤 다음 모델을 학습한다. StraightFM은 확산 모델의 노이즈-이미지 매핑으로 결합을 만들고, 그 결합으로 속도 모델을 한 라운드 학습한다.

이 선택의 근거는 CIFAR-10에서 초기 노이즈 25,600개를 공유한 비교다. 그림 3에서 1-RF와 2-RF는 RK45로 샘플을 생성했다. 표 2의 확산 모델 중 VP-ODE는 적응형 RK45를 썼고, [EDM](/posts/edm/)은 2차 Heun 방법으로 17스텝을 수행했다. 표의 각 열은 같은 노이즈에서 시작한 두 모델의 최종 이미지 사이 차이를 평균제곱오차(MSE)와 지각적 거리(LPIPS)로 나타낸다.

| 플로 매칭 모델 | VP-ODE와 MSE ↓ | EDM과 MSE ↓ | VP-ODE와 LPIPS ↓ | EDM과 LPIPS ↓ |
|---|---:|---:|---:|---:|
| 1-RF | 0.0065 | 0.0055 | 0.21 | 0.19 |
| 2-RF | 0.0053 | 0.0043 | 0.18 | 0.15 |

VP-ODE와 EDM 모두 2-RF와 비교했을 때 1-RF와 비교했을 때보다 MSE와 LPIPS가 낮았다. 그림 3에서도 같은 초기 노이즈에 대응하는 이미지 여러 장에서 피사체와 구도가 비슷했다. 저자들은 이 종점의 유사성을 근거로 확산 모델의 결합을 플로 매칭 학습에 사용했다.

## 확산 ODE의 양 끝점으로 직선 속도를 학습한다

상태 $x_t$는 $\mathbb R^d$의 벡터다. 확산 과정의 시각 $t$에서 주변 밀도를 $p_t$라고 하면, 확률 흐름 ODE(probability flow ODE, PF-ODE)는 같은 시각의 주변 밀도를 갖는 결정론적 흐름을 정의한다.

$$
\mathrm d x_t =
\left[\mu(x_t,t)-\frac{1}{2}g(t)^2\nabla_x\log p_t(x_t)\right]\mathrm dt.
\tag{1}
$$

$\mu$는 확산 과정의 드리프트, $g(t)$는 확산 계수다. $\nabla_x\log p_t(x_t)$는 로그 밀도를 상태에 대해 미분한 스코어(score)다. StraightFM은 사전학습된 확산 모델과 수치 해법을 써서 초기 노이즈 $x_0\sim p_0$에서 합성 이미지 $\tilde x_1$을 얻고, 두 끝점 $(x_0,\tilde x_1)$을 학습 쌍으로 사용한다.

플로 매칭의 시간 $t\in[0,1]$은 노이즈에서 데이터로 향한다. 속도장 $v(x_t,t)\in\mathbb R^d$가 생성 ODE를 정의한다.

$$
\mathrm d x_t=v(x_t,t)\,\mathrm dt.
\tag{2}
$$

복잡한 주변분포의 속도 $v$를 직접 구하기 어려우므로, 조건부 플로 매칭은 결합 $z$에서 얻는 조건부 속도 $v_t(x_t\mid z)$를 회귀 표적으로 사용한다. 속도 모델 $u_\theta$의 제곱오차를 시간 $t$, 결합의 분포 $q(z)$, 해당 결합의 시점별 상태 분포 $p_t(x\mid z)$에 대해 평균한다.

$$
\min_\theta\;
\mathbb E_{t,q(z),p_t(x\mid z)}
\left\|u_\theta(x_t;t)-v_t(x_t\mid z)\right\|^2.
\tag{3}
$$

StraightFM에서는 $z=(x_0,\tilde x_1)$이고, 중간 상태는 $x_t=(1-t)x_0+t\tilde x_1$이다. 이 보간식을 $t$로 미분하면 쌍마다 속도가 $\tilde x_1-x_0$으로 일정하다. 이를 식 (3)의 표적에 대입하면 역방향 결합 손실인 식 (4)가 나온다. 역방향이라는 이름은 학습 쌍을 만들 때 확산 모델을 노이즈에서 이미지 방향으로 실행한다는 뜻이다.

$$
\mathcal L_{\mathrm{revs}}(u_\theta,x_0,\tilde x_1)
=
\mathbb E_{t,x_0,\tilde x_1}
\left\|u_\theta(x_t;t)-(\tilde x_1-x_0)\right\|^2.
\tag{4}
$$

식 (4)의 제곱오차에서 표적 속도를 고정된 $(x_t,t)$에서의 조건부 평균과 그 평균에서 벗어난 편차로 나누면, 편차의 조건부 평균이 0이어서 교차항이 사라진다. 따라서 손실을 최소화하는 예측은 해당 입력에서의 표적 속도 조건부 평균이다. 여러 결합이 같은 상태와 시각에 서로 다른 속도 표적을 주면, 모델은 그 입력에서 평균 속도를 근사한다. 각 결합의 학습 경로를 직선으로 정해도 적분에서 얻는 궤적이 휠 수 있는 이유다.

생성할 때는 학습된 모델에 새 노이즈를 넣고 식 (5)로 갱신한다. $\hat x_{t_i}$는 수치 적분의 현재 상태이고, $t_{i+1}-t_i$는 이번 스텝의 시간 간격이다.

$$
\hat x_{t_{i+1}}
=
\hat x_{t_i}+(t_{i+1}-t_i)u_\theta(\hat x_{t_i},t_i).
\tag{5}
$$

균일 Euler 적분을 $N$스텝 수행하려면 격자점 $t_i=i/N$을 $i=0,\ldots,N$에 두고, 각 구간의 왼쪽 끝 $t_0,\ldots,t_{N-1}$에서 속도를 평가한다. 마지막 점 $t_N=1$에서는 갱신 결과를 반환한다. 아래 코드에서 `n_steps`는 양의 정수다.

```python
def euler_sample(x0, velocity, n_steps):
    x = x0
    dt = 1 / n_steps
    for i in range(n_steps):
        t = i * dt
        x = x + dt * velocity(x, t)
    return x
```

식 (5)에 한 스텝을 대입하면 $\hat x_1=x_0+u_\theta(x_0,0)$이다. 시작점의 예측이 해당 결합의 변위 $\tilde x_1-x_0$과 일치하면 정확히 그 종점에 닿는다. 합성 이미지에 다른 초기 노이즈를 붙이면 식 (4)의 보간점과 변위가 모두 바뀌므로, 교사를 실행할 때 사용한 초기 노이즈를 합성 이미지와 함께 보존해야 한다.

## 실제 이미지에서 만든 결합도 같은 속도장에 넣는다

Fast-ode를 결합한 확장판은 실제 이미지 $x_1\sim p_1$에서 시작해 조건부 가우시안 인코더 $q_\phi(\tilde x_0\mid x_1)$로 노이즈 $\tilde x_0$을 뽑는다. 쌍은 이미지에서 노이즈 방향으로 만들고, 생성 ODE는 노이즈에서 이미지 방향으로 적분한다. 이 결합의 보간점이 $x_t=(1-t)\tilde x_0+t x_1$이므로 식 (6)의 속도 표적은 $x_1-\tilde x_0$이다.

$$
\mathcal L_{\mathrm{forw}}(u_\theta,\tilde x_0,x_1)
=
\mathbb E_{t,\tilde x_0,x_1}
\left\|u_\theta(x_t;t)-(x_1-\tilde x_0)\right\|^2.
\tag{6}
$$

쿨백–라이블러 발산(KL divergence)은 각 이미지에 대한 인코더의 조건부 분포가 생성 시 사용하는 노이즈 사전분포 $p_0$에 가까워지도록 유도한다. 논문의 좌표별 식은 대각 가우시안 인코더와 표준 가우시안 사전분포에 해당한다. $\mu_{(i)}$와 $\sigma_{(i)}^2>0$는 각각 $x_1$에 조건화된 $i$번째 좌표의 평균과 분산이다.

$$
D_{\mathrm{KL}}\bigl(q_\phi(\tilde x_0\mid x_1)\,\|\,p_0\bigr)
=
\frac12\sum_{i=1}^d
\left(\mu_{(i)}^2+\sigma_{(i)}^2-\log\sigma_{(i)}^2-1\right).
$$

평균 제곱항은 평균이 0에서 벗어날 때 커지고, 분산에 관한 항은 분산이 1일 때 최소다. 이 KL을 두 방향의 속도 손실과 함께 최소화한다.

$$
\min_{\theta,\phi}\;
\mathcal L_{\mathrm{revs}}(u_\theta,x_0,\tilde x_1)
+\lambda D_{\mathrm{KL}}\bigl(q_\phi(\tilde x_0\mid x_1)\,\|\,p_0\bigr)
+\mathcal L_{\mathrm{forw}}(u_\theta,\tilde x_0,x_1).
\tag{7}
$$

두 회귀항은 같은 속도 모델 $u_\theta$를 학습하고, $\lambda$는 인코더에 적용하는 KL의 가중치다. 확장판의 CIFAR-10과 CelebA-HQ 설정에서 $\lambda=10$을 사용했다. CIFAR-10에서는 두 방향의 결합을 절반씩 사용했으며, 다른 비율의 효과는 후속 과제로 남겼다. 학습을 마친 확장판도 식 (5)로 생성한다.

## CIFAR-10에서 한 스텝과 다섯 스텝의 차이

CIFAR-10의 $32\times32$ 픽셀 공간에서는 EDM을 2차 Heun 방법으로 17스텝 실행해 학습 쌍을 온라인으로 생성했다. StraightFM의 고정 스텝 샘플링에는 균일 Euler를, 적응형 샘플링에는 RK45를 사용했다. 본문 표 3은 생성 품질을 IS(Inception Score)와 FID-50K(Fréchet Inception Distance)로 비교한다. IS는 높을수록, FID는 낮을수록 좋다. 대시는 해당 지표의 보고값이 없음을 뜻한다.

| 샘플링 스텝 | 모델 또는 샘플러 | IS ↑ | FID-50K ↓ |
|---:|---|---:|---:|
| 5 | AMED-Solver | — | 17.94 |
| 5 | EDM | 7.81 | 35.51 |
| 5 | UniPC+DM-NonUniform | — | 12.11 |
| 5 | RF+Bellman Steps | 7.22 | 32.70 |
| 5 | Fast-ode | 7.69 | 25.97 |
| 5 | Fast-ode+Ours | 8.65 | 8.15 |
| 5 | StraightFM | 9.28 | 3.25 |
| 1 | 1-Rectified Flow | 1.13 | 378 |
| 1 | 2-Rectified Flow | 8.08 | 12.21 |
| 1 | 3-Rectified Flow | 8.47 | 8.15 |
| 1 | FM | — | 362.4 |
| 1 | I-CFM | — | 360.8 |
| 1 | OT-CFM | — | 239.0 |
| 1 | Consistency Model (CT) | 8.49 | 8.70 |
| 1 | Progressive Distillation | — | 9.12 |
| 1 | Knowledge Distillation | — | 9.36 |
| 1 | diffusion-GAN | 5.27 | 41.44 |
| 1 | Fast-ode | — | 289.0 |
| 1 | Fast-ode+Ours | 7.41 | 29.40 |
| 1 | StraightFM | 8.56 | 8.65 |

StraightFM은 5스텝에서 표의 비교군 중 가장 높은 IS와 가장 낮은 FID를 기록했다. 1스텝에서는 IS가 가장 높았고, FID는 Consistency Model과 비슷했으며 3-Rectified Flow가 가장 낮았다. 그림 4는 Euler로 적분한 StraightFM과 DEIS, DPM-Solver 등을 스텝 수에 따라 비교한다. 적은 스텝에서 StraightFM의 FID 이점이 컸고, 15스텝 부근에서는 DEIS 계열의 FID가 StraightFM에 가까워졌다.

부록 표 5는 결합 방향을 바꿔 소수 스텝에서의 성능을 비교한다. 순방향 확산과 저자가 재현한 신경망 인코더는 실제 이미지에서 노이즈로 가는 결합만 썼다. 혼합 방식은 인코더가 만든 결합에 StraightFM의 확산 모델 결합을 추가했다.

| 결합 전략 | 1스텝 FID ↓ | 1스텝 IS ↑ | 적응형 FID ↓ | 적응형 IS ↑ |
|---|---:|---:|---:|---:|
| 순방향 확산 | 375 | 1.14 | 3.97 | 9.18 |
| 신경망 인코더 | 240 | 2.10 | 3.83 | 9.25 |
| 신경망 인코더 + StraightFM | 29.4 | 7.41 | 2.82 | 9.52 |
| StraightFM | 8.65 | 8.56 | 2.94 | 9.51 |

확산 모델 결합을 더하면 재현한 인코더 단독보다 1스텝 FID가 크게 낮아졌다. StraightFM 단독과 비교한 순위는 적분 조건에 따라 달랐다. 1스텝에서는 StraightFM 단독의 FID가 가장 낮았고, 적응형 적분에서는 혼합 방식의 FID가 가장 낮았다.

별도의 결합 규모 실험은 50K, 100K, 300K쌍을 사용하고 3스텝 생성으로 평가했다. 학습이 진행되면서 세 규모의 FID와 Precision은 비슷해졌다. 약 200에포크에서 규모별 IS 차이는 0.4 미만이었고, Recall은 약 0.7~0.725 범위였다. 시험한 범위에서는 결합 수를 늘렸을 때의 초기 차이가 학습 후반까지 뚜렷하게 이어지지 않았다.

부록의 CIFAR-10 비용 비교에서 StraightFM은 RTX 3090 4장으로 600K회 학습했고, 2-RF는 A100 8장으로 300K+800K회를 학습했다. 추론 시간은 두 모델 모두 0.030초/스텝으로 보고됐다. 총 학습 비용을 비교하려면 반복 수와 장비 차이, StraightFM 학습 중 EDM으로 결합을 생성하는 작업을 함께 고려해야 한다.

## CelebA-HQ에서 LDM의 잠재 종점을 학습한다

CelebA-HQ $256\times256$에서는 사전학습된 [잠재 확산 모델(LDM)](/posts/ldm/)의 오토인코더 공간에서 StraightFM을 학습했다. 교사 LDM은 [DDIM](/posts/ddim/)으로 잠재 종점을 생성했으며, 약 280K개의 노이즈-종점 쌍을 오프라인에서 준비했다. 학생은 DiT-L/2를 속도 모델로 사용했다. 평가에서 StraightFM과 잠재 플로 매칭(LFM)은 균일 Euler로, LDM은 DDIM으로 샘플링했다. 비교군의 Rectified Flow는 픽셀 공간에서 학습했다.

본문 표 4는 모델마다 생성한 이미지 10,000장으로 FID와 KID(Kernel Inception Distance)를 평가했다. 아래는 주요 스텝 수를 골라 옮긴 표다. 각 칸은 **FID-10K / KID-10K**이며 두 지표 모두 낮을수록 좋다.

| 모델 | 3스텝 | 5스텝 | 10스텝 | 30스텝 |
|---|---:|---:|---:|---:|
| Rectified Flow | 155.96 / 0.156 | 135.28 / 0.147 | 85.60 / 0.090 | 48.46 / 0.049 |
| LDM | 150.98 / 0.160 | 106.28 / 0.107 | 64.69 / 0.063 | 27.58 / 0.026 |
| LFM(저자 구현) | 122.11 / 0.131 | 88.67 / 0.094 | 55.64 / 0.058 | 30.90 / 0.030 |
| Fast-ode+Ours | 140.09 / 0.139 | 92.86 / 0.089 | 52.09 / 0.048 | 29.75 / 0.026 |
| StraightFM | 97.96 / 0.095 | 62.85 / 0.059 | 38.35 / 0.036 | 27.37 / 0.025 |

StraightFM은 본문 표 4의 일곱 스텝 설정에서 모두 두 지표가 가장 낮았다. StraightFM의 5스텝 결과는 교사 LDM의 10스텝 결과보다 두 지표가 낮았고, 두 모델을 각각 30스텝으로 생성하면 수치가 가까워졌다. 그림 6에서 LDM, LFM, StraightFM은 잠재 공간의 초기 시드를 공유했다. 저자들은 LFM과 LDM 샘플의 일부 속성이 스텝 수에 따라 달라지는 반면 StraightFM 샘플의 변화는 적었다고 보고했고, 이를 궤적이 더 곧다는 간접 근거로 해석했다.

## 텍스트·랜드마크·얼굴 ID를 에너지 경사로 반영한다

무조건부 StraightFM에 조건 $c$를 적용할 때는 현재 상태 $\hat x_{t_i}$에서 최종 이미지를 추정한다. 추정식은 현재 속도를 남은 시간 $1-t_i$만큼 적용한다.

$$
\hat x_{1\mid t_i}
=\hat x_{t_i}+(1-t_i)u_\theta(\hat x_{t_i},t_i).
$$

식 (9)는 사전학습된 모델 $\mathcal P$로 조건과 종점 추정을 각각 표현 공간에 옮긴 뒤, 비교 함수 $\mathcal D$로 에너지를 계산한다. 텍스트 조건에서는 CLIP의 텍스트·이미지 인코더와 $\ell_2$ 거리를 사용했다. 랜드마크와 얼굴 ID 조건에는 각각 사전학습된 랜드마크 검출 모델과 얼굴 인식 모델을 사용했다.

$$
E(c,\hat x_{t_i})
\approx
\mathcal D\!\left(\mathcal P(c),\mathcal P\!\left(\hat x_{1\mid t_i}(\hat x_{t_i})\right)\right).
\tag{9}
$$

식 (8)은 Euler 갱신에 에너지를 낮추는 방향의 이동을 더한다. 경사의 대상은 종점 추정에 사용한 현재 상태 $\hat x_{t_i}$다. 시간 간격은 속도 항에 곱하고, 에너지 경사의 크기는 $\rho_t$가 조절한다.

$$
\hat x_{t_{i+1}}
=
\hat x_{t_i}
+(t_{i+1}-t_i)u_\theta(\hat x_{t_i},t_i)
-\rho_t\nabla_{\hat x_{t_i}}E(c,\hat x_{t_i}).
\tag{8}
$$

조건부 생성 실험에서는 $t=0.2$에서 초기화하고 $\rho_t=(1-t)/t$를 적용했다. 이 스케일은 $t=0$에서 정의되지 않으므로 무조건부 Euler 적분의 시작 시각을 그대로 쓰면 첫 유도 항을 계산할 수 없다. 실험은 속도 모델을 재학습하지 않고 같은 시드에서 StraightFM 10스텝과 FreeDoM의 기본 50스텝을 비교했다.

![랜드마크, 텍스트, 얼굴 ID 조건별 FreeDoM과 StraightFM의 생성 결과](/assets/img/posts/exploring-straighter-trajectories-of-flow-matchi/fig7.jpg){: w="800" }
_그림 7. 각 조건에서 같은 시드로 생성한 FreeDoM의 50스텝 결과와 StraightFM의 10스텝 결과. 각 묶음은 왼쪽부터 입력 조건, 확산 모델, StraightFM 순서다._

## FFHQ 인페인팅에서는 가린 이미지가 시작점이 된다

부록의 인페인팅 실험에서는 FFHQ $256\times256$ 이미지의 픽셀값을 무작위로 50% 가렸다. 가린 이미지를 시작점으로, 대응하는 원본을 종점으로 삼아 두 상태를 보간하고 플로 매칭의 속도 회귀를 학습했다. 60,000장을 학습에, 10,000장을 검증에 사용했으며, 비교군에도 같은 훼손 설정을 적용했다.

| 방법 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| mGANPrior | 23.82 | 0.71 | 0.43 |
| SNIPS | 30.30 | 0.65 | 0.12 |
| 플로 매칭 | 37.43 | 0.97 | 0.06 |

대응하는 원본을 학습에 쓸 수 있는 이 복원 설정에서 플로 매칭은 세 지표 모두 가장 좋은 결과를 기록했다. 무조건부 생성에서는 대응 쌍을 확산 모델의 매핑으로 구성한다. 저자들은 복잡한 대상 분포에 맞는 확산 모델을 사용할 수 없는 경우, 노이즈와 이미지 사이의 결합을 만드는 단계부터 어려워질 수 있다고 짚었다.
