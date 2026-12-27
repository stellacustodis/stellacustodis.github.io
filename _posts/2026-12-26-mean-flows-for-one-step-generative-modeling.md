---
title: "Mean Flows for One-step Generative Modeling"
seo_title: "MeanFlow 논문 리뷰: 평균 속도로 한 번에 이미지 생성"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/mean-flows-for-one-step-generative-modeling/
categories:
  - AI
  - Paper Review
tags: [paper-review, flow-matching, diffusion, one-step-generation, image-generation]
description: "순간 속도 대신 두 시각 사이의 평균 속도를 학습해 네트워크 평가 한 번으로 이미지를 생성하는 MeanFlow를 정리한다. 적분 정의를 미분해 얻은 항등식, JVP 기반 회귀 목표, CFG 통합과 실험 조건을 다룬다."
related: [flow-matching, cfg, rectified-flow, improved-mean-flows-on-the-challenges-of-fastfor]
paper:
  authors: "Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, Kaiming He"
  venue: "NeurIPS 2025"
  presentation: "Oral"
  institutions: ["Carnegie Mellon University", "MIT"]
  notable_authors: ["Kaiming He"]
  code: "https://github.com/gsunshine/meanflow"
---

MeanFlow는 노이즈에서 이미지까지의 이동을 네트워크 평가 한 번(1-NFE, Number of Function Evaluations)으로 끝내기 위해, Flow Matching이 학습하는 순간 속도 대신 두 시각 사이의 평균 속도(average velocity)를 학습하는 방법이다. 평균 속도는 적분으로 정의되어 그대로는 학습 목표로 쓰기 어렵다. 논문은 정의식을 시간으로 미분해 순간 속도와 네트워크의 도함수만으로 계산되는 목표를 얻는다. 증류나 커리큘럼 없이 처음부터 학습한 XL/2 모델이 ImageNet 256×256에서 1-NFE FID 3.43을 기록했다.

## 직선으로 설계해도 휘는 주변 속도장

[Flow Matching](/posts/flow-matching/)은 데이터 $x$와 사전분포 표본 $\epsilon$을 잇는 경로 $z_t = a_t x + b_t \epsilon$을 놓고 그 위의 속도를 학습한다. 논문의 기본 일정은 $a_t = 1-t$, $b_t = t$다. 따라서 $t=0$이 데이터, $t=1$이 노이즈이고, 한 쌍 $(x, \epsilon)$이 정하는 조건부 속도(conditional velocity)는 $v_t = \epsilon - x$다.

같은 $z_t$를 지나는 $(x, \epsilon)$ 쌍은 여럿이므로, 네트워크가 실제로 맞추는 정답은 이들을 평균한 주변 속도(marginal velocity)다.

$$
v(z_t, t) \triangleq \mathbb{E}_{p_t(v_t \mid z_t)}[v_t] \tag{1}
$$

샘플링은 이 속도장을 따르는 ODE를 $z_1 = \epsilon$에서 시작해 푸는 일이다.

$$
\frac{d}{dt} z_t = v(z_t, t) \tag{2}
$$

해는 $z_r = z_t - \int_r^t v(z_\tau, \tau)\, d\tau$이고, 실제로는 이 적분을 오일러(Euler) 방법 같은 수치 해법으로 근사한다. 조건부 경로를 직선으로 설계해도 식 (1)의 평균을 거친 주변 속도장은 일반적으로 휜 궤적을 만든다. 논문은 이 곡률이 네트워크 근사 오차만의 결과가 아니라 정답 속도장 자체의 성질이라고 강조한다. 네트워크가 $v$를 정확히 맞추더라도 보폭을 크게 잡으면 적분 오차가 남는다는 뜻이다.

Consistency Models 계열은 같은 경로 위의 입력들에 대해 네트워크 출력이 일관되도록 제약을 걸어 스텝 수를 줄인다. 논문이 지적하는 한계는 이 제약이 네트워크의 행동에 부과될 뿐, 학습을 이끌 정답장이 어떤 성질을 갖는지는 알려주지 않는다는 점이다. 그 결과 학습이 불안정해질 수 있고, 시간 영역을 점진적으로 제한하는 이산화 커리큘럼(discretization curriculum)이 필요해진다고 설명한다.

## 변위를 구간 길이로 나눈 정답장 u

MeanFlow는 두 시각 $r \le t$ 사이의 변위를 구간 길이로 나눈 값을 새로운 정답장으로 정의한다.

$$
u(z_t, r, t) \triangleq \frac{1}{t-r}\int_r^t v(z_\tau, \tau)\, d\tau \tag{3}
$$

$u$는 $v$가 주어지면 정해지는 장이며 네트워크와 무관하다. 순간 속도 $v$는 궤적의 접선 방향이지만 $u$는 변위 $(t-r)u$와 같은 방향이므로, 휜 궤적에서는 둘이 일반적으로 어긋난다. $u$를 알면 적분을 근사할 필요 없이 임의의 구간을 한 번에 건너뛸 수 있다.

$$
z_r = z_t - (t-r)\, u(z_t, r, t) \tag{12}
$$

$r=0$, $t=1$을 넣으면 $z_0 = z_1 - u(z_1, 0, 1)$이 되고, 이것이 1-스텝 생성이다. 다중 스텝에서 여러 번의 $v$ 평가로 근사하던 적분값을 $u$가 이미 담고 있는 셈이다.

정의에서 두 성질이 바로 나온다. 첫째, $r \to t$이면 $u \to v$이므로 순간 속도는 평균 속도의 경계값이다. 둘째, 적분의 가법성 때문에 중간 시각 $s$에 대해 다음이 성립한다.

$$
(t-r)\,u(z_t, r, t) = (s-r)\,u(z_s, r, s) + (t-s)\,u(z_t, s, t)
$$

한 번의 큰 스텝과 두 번의 작은 스텝이 같은 곳에 도착한다는 일관성이다. 논문은 네트워크가 참 $u$를 정확히 근사하면 이 관계가 따라오므로 별도 제약으로 강제할 필요가 없다고 본다.

## 적분을 미분으로 바꾼 MeanFlow Identity

식 (3)을 그대로 회귀 목표로 쓰려면 학습 중에 적분을 계산해야 한다. 논문은 분모를 넘긴 뒤 양변을 $t$로 미분해 적분을 없앤다.

$$
(t-r)\,u(z_t, r, t) = \int_r^t v(z_\tau, \tau)\, d\tau \tag{4}
$$

$r$을 $t$와 무관한 상수로 두면 좌변에는 곱의 미분법, 우변에는 미적분학의 기본정리가 적용된다.

$$
u(z_t, r, t) + (t-r)\frac{d}{dt}u(z_t, r, t) = v(z_t, t) \tag{5}
$$

정리하면 논문이 MeanFlow Identity라 부르는 관계가 나온다.

$$
u(z_t, r, t) = v(z_t, t) - (t-r)\frac{d}{dt}u(z_t, r, t) \tag{6}
$$

평균 속도는 현재의 순간 속도에서 보정항을 뺀 값이다. 보정항은 구간이 길수록, 그리고 궤적을 따라 $u$가 빠르게 변할수록 커진다. $r=t$이면 사라져 $u=v$가 된다. $r$이 $t$에 의존한다면 식 (5)의 우변에 $-v(z_r, r)\frac{dr}{dt}$가 추가되므로, $r$을 고정한다는 조건은 유도의 일부다.

여기서 $\frac{d}{dt}$는 전미분이다. $t$가 움직이면 $z_t$도 궤적을 따라 움직이기 때문에 편미분으로 전개하면 다음과 같다.

$$
\frac{d}{dt}u(z_t, r, t) = \frac{dz_t}{dt}\partial_z u + \frac{dr}{dt}\partial_r u + \frac{dt}{dt}\partial_t u \tag{7}
$$

식 (2)에서 $\frac{dz_t}{dt} = v(z_t, t)$이고 $\frac{dr}{dt}=0$, $\frac{dt}{dt}=1$이므로

$$
\frac{d}{dt}u(z_t, r, t) = v(z_t, t)\,\partial_z u + \partial_t u \tag{8}
$$

이 값은 $u$의 야코비안 $[\partial_z u, \partial_r u, \partial_t u]$와 접선 벡터 $[v, 0, 1]$의 곱, 즉 야코비안-벡터 곱(Jacobian-vector product, JVP)이다.

### 변위 S가 아니라 u를 모델링할 때 사라지는 경계 조건

미분한 식을 만족한다고 해서 원래 적분식까지 만족한다는 보장은 일반적으로 없다. 적분 상수만큼 어긋날 수 있기 때문이다. 부록 B.3은 이 상수가 소거됨을 보인다. 변위장을 $S(z_t, r, t) = (t-r)u(z_t, r, t)$로 두면 식 (6)은 $\frac{d}{dt}S = v$와 같고, 양변을 적분하면

$$
S(z_t, r, t) + C_1 = \int_r^t v(z_\tau, \tau)\, d\tau + C_2
$$

이다. $t=r$에서 좌변의 $S$는 인자 $t-r$ 때문에 0이고 우변의 적분도 0이므로 $C_1 = C_2$다. 따라서 식 (6)은 식 (4)의 필요조건이면서 충분조건이다.

이 논법은 네트워크가 $S$가 아니라 $u$를 출력하기 때문에 성립한다. $S$를 직접 매개변수화하면 $\frac{d}{dt}S = v$만으로는 상수가 정해지지 않아 $S\vert_{t=r}=0$이라는 경계 조건을 따로 걸어야 한다. 논문은 Consistency Trajectory Models와 Flow Map이 다루는 양을 평균 속도보다 변위에 가까운 것으로 분류한다.

선행 방법과의 차이는 시간 조건의 수와 학습 제약의 출처에서 드러난다. 아래 표의 앞 세 방법은 네트워크의 행동에 일관성 제약을 더하고, MeanFlow는 정의에서 유도한 항등식을 학습에 쓴다.

| 방법 | 시간 조건 | 학습을 이끄는 관계 |
| --- | --- | --- |
| Consistency Models | 한 개 (이 논문의 표기로 $r \equiv 0$) | 같은 경로 위 네트워크 출력의 일관성 |
| Shortcut Models | 두 개 | Flow Matching 손실 + 이산 구간 사이의 자기일관성 |
| Inductive Moment Matching (IMM) | 두 개 | 서로 다른 시각의 확률적 보간에 대한 자기일관성 |
| MeanFlow | 두 개 | 평균 속도의 정의에서 유도한 식 (6) |

## JVP 한 번으로 만드는 회귀 목표

네트워크 $u_\theta$가 식 (6)을 만족하도록 다음 손실을 최소화한다.

$$
\mathcal{L}(\theta) = \mathbb{E}\,\big\lVert u_\theta(z_t, r, t) - \mathrm{sg}(u_{\text{tgt}}) \big\rVert_2^2 \tag{9}
$$

$$
u_{\text{tgt}} = v(z_t, t) - (t-r)\big(v(z_t, t)\,\partial_z u_\theta + \partial_t u_\theta\big) \tag{10}
$$

식 (6)의 우변에는 참 $u$의 도함수가 필요하지만 알 수 없으므로 현재 네트워크의 도함수로 대신한다. 외부에서 들어오는 정답 신호는 순간 속도 $v$뿐이다. $\mathrm{sg}$는 stop-gradient로, 목표에 들어 있는 JVP를 다시 역전파하는 이중 역전파를 막는다. 식 (10)의 목표로 손실이 0이 되면 $u_\theta$는 식 (6)을 만족하고, 앞의 충분성에 따라 정의식 (3)도 만족한다.

주변 속도 $v(z_t, t)$ 역시 직접 계산할 수 없으므로 Flow Matching의 방식대로 조건부 속도 $v_t = \epsilon - x$로 바꾼다.

$$
u_{\text{tgt}} = v_t - (t-r)\big(v_t\,\partial_z u_\theta + \partial_t u_\theta\big) \tag{11}
$$

논문은 이 치환에서 Flow Matching 선행 연구를 따른다고 적는다. 평균 속도 목표에서도 치환이 성립한다는 것은 식 (11)이 $v_t$의 일차식이라는 점에서 확인할 수 있다. $(z_t, r, t)$를 고정하면 $\partial_z u_\theta$와 $\partial_t u_\theta$도 고정되므로, 식 (11)에 조건부 기댓값을 취하고 식 (1)을 대입하면 식 (10)이 그대로 나온다. 제곱 L2 회귀의 최적해는 목표의 조건부 평균이므로, 고정된 목표에 대해서는 두 식이 같은 해를 가리킨다.

논문의 Algorithm 1에 뒤에서 설명할 적응형 가중치를 합치면 학습 한 스텝의 의사코드는 다음과 같다.

```python
# fn(z, r, t): u_theta(z, r, t)
# x: 학습 배치. ImageNet 256x256에서는 표본당 32x32x4 잠재 표현
t, r = sample_t_r()                      # t >= r, 정해진 비율만 r != t
e = randn_like(x)
z = (1 - t) * x + t * e
v = e - x                                # 조건부 속도

u, dudt = jvp(fn, (z, r, t), (v, 0, 1))  # 함수값과 전미분을 함께 반환
u_tgt = v - (t - r) * dudt               # 식 (11)

delta = u - stopgrad(u_tgt)
sq = sum_over_data_dims(delta ** 2)      # 표본별 제곱 L2 노름
w = 1 / (sq + c) ** p                    # 식 (22)
loss = mean(stopgrad(w) * sq)
```

샘플링은 식 (12)의 반복이다. `times=[1, 0]`이면 논문의 Algorithm 2와 같은 1-NFE 생성이고, 중간 시각을 넣으면 몇 스텝 생성이 된다.

```python
def sample(fn, shape, times):            # times: 1에서 0으로 감소
    z = randn(shape)
    for t, r in zip(times[:-1], times[1:]):
        z = z - (t - r) * fn(z, r, t)
    return z
```

구현에서 어긋나기 쉬운 곳은 접선의 순서다. $(v, 0, 1)$은 함수 인자가 $(z, r, t)$ 순서일 때의 값이다. 논문의 기본 설정처럼 네트워크가 시각과 구간 길이를 조건으로 받아 $u_\theta(\cdot, r, t) \triangleq \mathrm{net}(\cdot, t, t-r)$로 정의되더라도 JVP는 $u_\theta(\cdot, r, t)$에 대해 계산한다. 같은 정의를 연쇄법칙으로 풀면, `net(z, t, t-r)`을 감싸지 않고 직접 미분할 때의 접선은 $(v, 1, 1)$이다. $t$가 움직이면 $t-r$도 같은 속도로 움직이기 때문이다. `(z, r, t)` 순서의 래퍼 함수를 두고 그 위에서 `jvp`를 호출하면 이 혼동을 피할 수 있다.

> `jvp`는 함수값 `u`도 함께 돌려주므로 예측을 위한 순전파를 따로 돌릴 필요가 없다. `stopgrad`는 `dudt`만이 아니라 `u_tgt` 전체에 건다.
{: .prompt-tip }

JVP의 추가 비용은 작다. 목표가 stop-gradient 안에 있어 파라미터에 대한 역전파에서는 상수로 취급되고, JVP 자체는 파라미터가 아닌 입력 변수에 대해서만 미분을 전파한다. B/4 모델을 JAX로 구현해 v4-8 TPU에서 잰 학습 시간은 Flow Matching이 0.045 sec/iter, MeanFlow가 0.052 sec/iter이며, 논문은 이를 16%의 벽시계 시간 오버헤드로 보고한다.

## 시간 축 접선 하나로 갈리는 1-NFE 결과

절제 실험은 ViT-B/4를 ImageNet 256×256에서 80 에폭(400K 반복) 학습하고, 별도 표기가 없으면 CFG 없이 1-NFE FID-50K를 잰 것이다. 논문이 제시하는 비교 기준은 DiT-B/4의 68.4와 저자들이 재현한 SiT-B/4의 58.9이며, 둘 다 250-NFE 샘플링을 쓴 값이다.

| $r \neq t$ 표본 비율 | FID (1-NFE) |
| --- | --- |
| 0% (= Flow Matching) | 328.91 |
| 25% | **61.06** |
| 50% | 63.14 |
| 100% | 67.32 |

모든 표본이 $r=t$이면 식 (11)의 보정항이 사라져 표준 Flow Matching이 되고, 1-NFE로는 쓸 만한 이미지를 만들지 못한다. 가장 좋은 값은 25%에서 나온다. 논문은 이를 $r=t$에서 순간 속도를 배우는 일과, 수정된 목표를 통해 그것을 $r \neq t$로 전파하는 일 사이의 균형으로 해석한다.

JVP를 일부러 틀리게 계산한 실험은 식 (8)이 실제로 학습을 지탱하는지 확인한다.

| $(z, r, t)$에 대한 접선 | 계산되는 값 | FID (1-NFE) |
| --- | --- | --- |
| $(v, 0, 1)$ | $v\,\partial_z u + \partial_t u$ (정답) | **61.06** |
| $(v, 0, 0)$ | $v\,\partial_z u$ | 268.06 |
| $(v, 1, 0)$ | $v\,\partial_z u + \partial_r u$ | 329.22 |
| $(v, 1, 1)$ | $v\,\partial_z u + \partial_r u + \partial_t u$ | 137.96 |

$z$ 방향 접선은 32×32×4 차원이고 $r$, $t$ 방향은 각각 1차원이지만, 1차원짜리 성분 하나만 잘못되어도 결과가 무너진다. 접선 순서를 잘못 넣은 구현은 오류 없이 돌아가면서 이런 FID로 나타날 수 있으므로, 작은 함수에서 해석적 도함수와 대조해 두는 편이 안전하다.

손실에는 표본별 적응형 가중치를 곱한다. 회귀 오차를 $\Delta = u_\theta - u_{\text{tgt}}$라 하고 거듭제곱 손실 $\mathcal{L}_\gamma = \lVert\Delta\rVert_2^{2\gamma}$를 미분하면

$$
\frac{d}{d\theta}\mathcal{L}_\gamma = \gamma\,\big(\lVert\Delta\rVert_2^2\big)^{\gamma-1}\,\frac{d\lVert\Delta\rVert_2^2}{d\theta}
$$

이므로, 제곱 L2 손실에 오차의 거듭제곱을 가중치로 준 것과 같다. 실제 구현은 0으로 나누는 일을 막는 상수 $c$(예: $10^{-3}$)를 더해

$$
w = 1/(\lVert\Delta\rVert_2^2 + c)^p, \qquad p = 1-\gamma \tag{22}
$$

로 두고 $\mathrm{sg}(w)\cdot\lVert\Delta\rVert_2^2$를 최소화한다. $p$가 클수록 오차가 큰 표본의 영향이 줄어든다. FID는 $p=0$(제곱 L2)에서 79.75, $p=0.5$(Pseudo-Huber와 유사)에서 63.98, $p=1$에서 61.06이고, $p=2$에서는 69.19로 다시 나빠진다.

이 가중치를 쓰면 손실값을 읽는 방법도 달라진다. $p=1$이면 표본별 손실값이 $\lVert\Delta\rVert_2^2/(\lVert\Delta\rVert_2^2 + c)$가 되어 항상 1보다 작으므로, 학습 진행은 가중치를 곱하기 전의 $\lVert\Delta\rVert_2^2$로 추적하는 편이 낫다. 또 $w$가 표본별 오차에 의존하므로, 조건부 속도로 치환해도 최적해가 같다는 앞의 논거는 가중치가 없는 $p=0$에만 그대로 적용된다.

나머지 선택은 영향이 더 작다. $(r, t)$는 두 값을 독립으로 뽑아 큰 쪽을 $t$로 둔 뒤 $r \neq t$ 비율을 제한하는데, 로짓정규 분포 lognorm(–0.4, 1.0)이 61.06, 균등분포가 65.90이다. 시간 임베딩은 $(t, t-r)$이 61.06, $(t, r)$이 61.75이며, 구간 길이 $t-r$만 넣어도 63.13이 나온다.

## 분류기 없는 유도를 학습 목표 속도에 흡수하기

[분류기 없는 유도(classifier-free guidance, CFG)](/posts/cfg/)를 샘플링 때 적용하면 조건부·무조건부 출력을 모두 계산해야 하므로 NFE가 두 배가 된다. MeanFlow는 유도가 적용된 속도장 자체를 새로운 정답장으로 정의한다.

$$
v^{\mathrm{cfg}}(z_t, t \mid \mathbf{c}) \triangleq \omega\, v(z_t, t \mid \mathbf{c}) + (1-\omega)\, v(z_t, t) \tag{13}
$$

$\mathbf{c}$는 클래스 조건, $\omega$는 유도 강도다. 이 속도장에도 평균 속도 $u^{\mathrm{cfg}}$와 MeanFlow Identity가 똑같이 정의되므로, 네트워크가 $u^{\mathrm{cfg}}$를 직접 학습하면 샘플링은 1-NFE로 남는다.

식 (13)의 무조건부 속도 $v(z_t, t)$는 네트워크 자신에게서 얻는다. 식 (13)을 클래스에 대해 평균하면 $v^{\mathrm{cfg}}(z_t, t) = v(z_t, t)$이고, $r=t$에서 평균 속도는 순간 속도와 같으므로 $v(z_t, t) = u^{\mathrm{cfg}}(z_t, t, t)$다. 여기에 조건부 속도 치환을 적용하면 목표에 들어갈 속도는 다음이 된다.

$$
\tilde{v}_t \triangleq \omega\, v_t + (1-\omega)\, u_\theta^{\mathrm{cfg}}(z_t, t, t) \tag{19}
$$

손실의 형태는 식 (9)와 같고, 목표에 들어가는 속도만 $\tilde{v}_t$로 바뀐다.

$$
\mathcal{L}(\theta) = \mathbb{E}\,\big\lVert u_\theta^{\mathrm{cfg}}(z_t, r, t \mid \mathbf{c}) - \mathrm{sg}(u_{\text{tgt}}) \big\rVert_2^2 \tag{17}
$$

$$
u_{\text{tgt}} = \tilde{v}_t - (t-r)\big(\tilde{v}_t\,\partial_z u_\theta^{\mathrm{cfg}} + \partial_t u_\theta^{\mathrm{cfg}}\big) \tag{18}
$$

$\tilde{v}_t$는 첫 항과 $\partial_z u_\theta^{\mathrm{cfg}}$에 곱해지는 항 두 곳에 나오므로, 코드에서는 `jvp`에 넘기는 접선의 첫 성분도 $\tilde{v}_t$로 바꿔야 한다. $\omega=1$이면 CFG가 없는 식 (9)로 돌아간다. 네트워크가 무조건부 입력도 배우도록 클래스 조건은 10% 확률로 제거한다.

부록 B.1은 여기에 클래스 조건부 출력을 섞는 계수 $\kappa$를 추가한다.

$$
\tilde{v}_t \triangleq \omega\,(\epsilon - x) + \kappa\, u_\theta^{\mathrm{cfg}}(z_t, t, t \mid \mathbf{c}) + (1-\omega-\kappa)\, u_\theta^{\mathrm{cfg}}(z_t, t, t) \tag{21}
$$

$\kappa$를 넣으면 실제 유도 강도가 달라진다. 정답장 수준에서 $u^{\mathrm{cfg}}(z_t, t, t \mid \mathbf{c}) = v^{\mathrm{cfg}}(z_t, t \mid \mathbf{c})$와 $u^{\mathrm{cfg}}(z_t, t, t) = v(z_t, t)$를 대입해 $v^{\mathrm{cfg}}$에 대해 정리하면

$$
(1-\kappa)\,v^{\mathrm{cfg}}(z_t, t \mid \mathbf{c}) = \omega\, v(z_t, t \mid \mathbf{c}) + (1-\kappa-\omega)\, v(z_t, t)
$$

이고, 양변을 $1-\kappa$로 나누면 유도 강도가 $\omega' = \omega/(1-\kappa)$인 식 (13)이 된다. $\kappa$를 조정하면서 유도 강도를 유지하려면 $\omega = (1-\kappa)\,\omega'$로 함께 바꿔야 한다.

$\kappa=0$인 B/4 절제 실험에서 유도 강도의 효과는 크다.

| $\omega$ | FID (1-NFE) |
| --- | --- |
| 1.0 (CFG 없음) | 61.06 |
| 1.5 | 33.33 |
| 2.0 | 20.15 |
| 3.0 | **15.53** |
| 5.0 | 20.75 |

FID는 $\omega=3.0$까지 계속 내려가다가 5.0에서 다시 오른다. 유도 강도를 $\omega' = 2.0$으로 고정하고 $\kappa$만 바꾸면 $\kappa=0$의 20.15가 $\kappa=0.9$에서 18.63까지 내려가고, $\kappa=0.95$에서는 19.17이다.

유도에 드는 계산은 샘플링에서 빠지는 대신 학습으로 옮겨 간다. 식 (21)의 목표를 만들려면 학습 스텝마다 $u_\theta^{\mathrm{cfg}}(z_t, t, t)$의 조건부·무조건부 출력이 추가로 필요하다. 앞에서 본 0.045 sec/iter와 0.052 sec/iter의 비교는 JVP만을 추가 비용으로 둔 측정이므로, 이 평가까지 포함한 값으로 읽을 수 없다. 또 $\omega$와 $\kappa$는 식에서 네트워크의 입력이 아니라 정답장을 정하는 상수다. 이 정식화 그대로라면 샘플링 시점에 유도 강도를 바꿀 수 없고, 다른 강도를 쓰려면 다시 학습해야 한다고 해석할 수 있다.

## ImageNet 1-NFE 3.43, CIFAR-10 1-NFE 2.92

ImageNet 256×256 클래스 조건부 생성에서 주요 비교는 다음과 같다. CFG를 쓸 수 있는 방법은 모두 적용한 값이며, `×2`는 CFG 때문에 스텝당 NFE가 2라는 표시다. 굵은 값은 1-NFE와 2-NFE 확산·플로 모델 각각에서 가장 낮은 FID다.

| 방법 | 파라미터 | NFE | FID |
| --- | --- | --- | --- |
| iCT-XL/2 | 675M | 1 | 34.24 |
| Shortcut-XL/2 | 675M | 1 | 10.60 |
| MeanFlow-B/2 | 131M | 1 | 6.17 |
| MeanFlow-M/2 | 308M | 1 | 5.01 |
| MeanFlow-L/2 | 459M | 1 | 3.84 |
| MeanFlow-XL/2 | 676M | 1 | **3.43** |
| iCT-XL/2 | 675M | 2 | 20.30 |
| IMM-XL/2 | 675M | 1×2 | 7.77 |
| MeanFlow-XL/2 | 676M | 2 | 2.93 |
| MeanFlow-XL/2+ | 676M | 2 | **2.20** |
| DiT-XL/2 | 675M | 250×2 | 2.27 |
| SiT-XL/2 | 675M | 250×2 | 2.06 |

1-NFE끼리 비교하면 MeanFlow-XL/2의 3.43은 Shortcut-XL/2의 10.60보다 낮고, 논문은 이를 70%에 가까운 상대 개선으로 적는다. IMM의 7.77은 1-스텝이지만 CFG 때문에 2-NFE이며, 논문은 이와 비교한 3.43을 50%가 넘는 상대 개선으로 적는다. 가장 작은 MeanFlow-B/2(131M)의 6.17도 675M급 선행 1-스텝 모델들보다 낮다. iCT의 수치는 IMM 논문이 보고한 값을 옮긴 것이다.

다중 스텝 모델과의 격차는 줄었지만 1-NFE에서 없어지지는 않았다. 3.43은 DiT-XL/2의 2.27보다 높다. 비슷한 수준에 도달한 것은 2-NFE의 2.20이며, 이 값은 표의 다른 MeanFlow 모델이 쓴 240 에폭보다 긴 1000 에폭 학습과 별도 CFG 설정을 쓴 XL/2+의 결과다. 같은 2-NFE의 2.93과 2.20 사이에는 학습 길이와 CFG 설정의 차이가 함께 들어 있다. SiT-XL/2의 FID는 논문의 표 2에 2.06, 본문에 2.15로 다르게 적혀 있어 인용할 때 출처 위치를 밝히는 편이 좋다. 다른 계열까지 넓히면 같은 표의 StyleGAN-XL(166M)이 1-NFE로 2.30을 기록하므로, 논문의 최고 성능 주장은 1-스텝 확산·플로 모델이라는 범위 안의 것이다.

모델 크기에 따른 개선(6.17 → 5.01 → 3.84 → 3.43)을 읽을 때는 크기별 CFG 설정이 다르다는 점을 함께 봐야 한다. B/2와 M/2는 $\omega'=2.0$, $\omega=1.0$에 모든 $t$에서 CFG를 켜고, L/2와 XL/2는 $\omega'=2.5$, $\omega=0.2$에 각각 $t \in [0.0, 0.8]$, $t \in [0.0, 0.75]$에서만 켠다.

CIFAR-10 무조건부 생성에서는 양상이 다르다. 모든 방법이 약 55M 파라미터의 같은 U-Net을 픽셀 공간에서 쓴다.

| 방법 | 사전조건화 | NFE | FID |
| --- | --- | --- | --- |
| iCT | EDM | 1 | **2.83** |
| MeanFlow | 없음 | 1 | 2.92 |
| sCT | EDM | 1 | 2.97 |
| IMM | EDM | 1 | 3.20 |
| ECT | EDM | 1 | 3.60 |

MeanFlow는 EDM 방식의 사전조건화(preconditioning) 없이 경쟁력 있는 값을 내지만 iCT보다는 높다. ImageNet에서 iCT와 벌어졌던 큰 차이가 여기서는 나타나지 않는다.

## 데이터셋마다 다시 고른 표집 비율과 단일 실행 FID

ImageNet과 CIFAR-10 실험은 학습 설정이 서로 다르다.

| 항목 | ImageNet 256×256 | CIFAR-10 |
| --- | --- | --- |
| $r \neq t$ 비율 | 25% | 75% |
| $(r, t)$ 분포 | lognorm(–0.4, 1.0) | lognorm(–2.0, 2.0) |
| 가중치 지수 $p$ | 1.0 | 0.75 |
| 학습률 | 0.0001 | 0.0006 |
| 배치 크기 | 256 | 1024 |

이산화 커리큘럼은 없어졌지만 표집 비율, 시간 분포, 손실 지수는 여전히 사람이 골라야 하는 값이다. 한쪽 설정을 다른 쪽에 그대로 적용한 결과는 논문에 없어, 이 차이가 FID를 얼마나 바꾸는지는 알 수 없다. 새 데이터에 적용한다면 두 실험에서 값이 갈린 이 세 가지를 먼저 탐색해 볼 만하다.

"처음부터 학습"의 범위도 구분해야 한다. ImageNet 실험은 사전학습된 VAE 토크나이저가 만든 32×32×4 잠재 공간에서 이뤄지므로, 사전학습이 없다는 서술은 생성 네트워크에 해당한다.

논문은 별도의 한계 논의를 두지 않으며, 체크리스트에서 FID가 보여주듯 결과가 완전하지는 않다고만 밝힌다. 같은 체크리스트에 따르면 FID-50K는 ImageNet 규모 학습과 평가의 비용 때문에 분산 추정 없이 단일 실행으로 보고됐다. 비율 0%의 328.91과 25%의 61.06, 또는 접선 오류가 만든 차이는 이 조건에서도 뚜렷하다. 반면 임베딩 $(t, t-r)$의 61.06과 $(t, r)$의 61.75처럼 가까운 값의 순위는 실행 간 변동과 구분되지 않을 수 있다.

검증된 조건은 256×256 클래스 조건부 잠재 생성과 32×32 무조건부 픽셀 생성이다. 식 (6)의 유도 자체는 데이터 종류를 가정하지 않지만, 더 높은 해상도나 텍스트 조건에서 1-NFE 품질이 유지되는지는 이 실험들로 판단할 수 없다. [REPA](/posts/repa/) 같은 직교적인 개선과의 결합은 저자들이 후속 과제로 남겼다.
