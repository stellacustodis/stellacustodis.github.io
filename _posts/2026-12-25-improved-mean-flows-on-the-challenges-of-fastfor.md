---
title: "Improved Mean Flows: On the Challenges of Fastforward Generative Models"
seo_title: "iMF 논문 리뷰: 학습 목표를 고친 improved MeanFlow"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/improved-mean-flows-on-the-challenges-of-fastfor/
categories:
  - AI
  - Paper Review
tags: [paper-review, mean-flow, one-step-generation, flow-matching, classifier-free-guidance]
description: "MeanFlow의 목적함수를 네트워크와 무관한 타깃을 갖는 v-loss로 다시 쓰고, CFG 스케일과 구간을 조건 입력으로 바꾼 improved MeanFlow(iMF)를 정리한다. 증류 없이 처음부터 학습해 ImageNet 256×256 1-NFE FID 1.72를 기록했다."
related: [flow-matching, rectified-flow, cfg, dit, repa]
paper:
  authors: "Zhengyang Geng, Yiyang Lu, Zongze Wu, Eli Shechtman, J. Zico Kolter, Kaiming He"
  venue: "CVPR 2026"
  institutions: ["Carnegie Mellon University", "MIT", "Adobe", "Tsinghua University"]
  notable_authors: ["Eli Shechtman", "J. Zico Kolter", "Kaiming He"]
---

MeanFlow(MF)는 두 시점 사이의 평균 속도(average velocity)를 네트워크로 직접 예측한다. 이렇게 해서 사전분포 표본을 한 번의 함수 평가(1-NFE)만으로 데이터 쪽으로 옮긴다. 원래 MF에는 두 문제가 남아 있다. 하나는 학습 타깃이 네트워크 자신의 예측에 의존한다는 점이다. 다른 하나는 classifier-free guidance(CFG) 스케일을 학습 전에 고정해야 한다는 점이다. 저자들은 목적함수를 순간 속도(instantaneous velocity)에 대한 회귀로 다시 쓰고, CFG 관련 값을 조건 입력으로 바꾼 improved MeanFlow(iMF)를 제안한다. iMF는 증류나 정렬용 사전학습 모델 없이 생성기를 처음부터 학습한다. 생성은 사전학습된 VAE 토크나이저의 잠재 공간에서 이루어지며, ImageNet 256×256 클래스 조건 생성에서 1-NFE FID 1.72를 기록했다.

## 큰 시간 간격을 한 번에 건너는 fastforward 생성모델의 계보

확산 모델(diffusion model)과 흐름 기반 변형은 사전분포를 데이터 분포로 옮기는 ODE/SDE를 학습한다. 생성할 때는 이 방정식을 다단계 수치 해법으로 풀기 때문에 샘플 하나에 여러 번의 함수 평가(NFE)가 든다. 저자들이 fastforward 생성모델로 묶는 계열은 이 풀이의 가속을 학습 목적함수 안에 넣고, 시간 축의 큰 간격을 한 번에 건너는 사상(mapping)을 학습한다. 논문이 정리한 대표 방법들은 한 번에 건너는 단위가 서로 다르다.

| 방법 | 학습하는 도약 |
|---|---|
| Consistency Models | 중간 시점에서 궤적의 끝점으로 바로 도약 |
| Consistency Trajectory Models | 임의의 두 시점 사이 궤적. 학습 중 명시적 적분(ODE/SDE 풀이)에 기반 |
| Flow Map Matching | 흐름장의 0차·1차 도함수를 회귀 |
| Shortcut Models | 두 시점과 그 중점 사이의 관계 |
| IMM | 서로 다른 시점에서의 모멘트 매칭 |
| MeanFlow | 임의의 두 시점 사이 평균 속도를 정식화하고 매개변수화 |

논문이 소개하는 MeanFlow 개선 연구는 세 가지다.

- **AlphaFlow**: MeanFlow 목적함수를 분해하고, Flow Matching에서 MeanFlow로 옮겨 가는 스케줄을 둔다.
- **Decoupled MeanFlow**: 사전학습된 Flow Matching 모델의 마지막 블록들을 두 번째 시점에 조건화해 MeanFlow로 미세조정한다.
- **CMT**: 사전학습된 Flow Matching 모델이 주는 고정된 명시적 회귀 타깃으로 중간 학습(mid-training)을 거친 뒤 fastforward 모델을 학습한다.

iMF는 MeanFlow 목적함수 자체의 한계와 CFG 처리 방식을 겨냥한다. 저자들은 이 문제들이 위 개선들과 직교한다고 본다.

## 순간 속도 v를 적분한 평균 속도 u와 MeanFlow 항등식

[Flow Matching](/posts/flow-matching/)(FM)은 사전분포와 데이터 분포 사이를 흐르는 속도장을 학습한다. 논문은 표준 선형 스케줄을 쓰며, 기호는 다음과 같다.

| 기호 | 의미 |
|---|---|
| $x \sim p_{\text{data}}$ | 데이터. 실험에서는 VAE 토크나이저의 잠재 |
| $e \sim p_{\text{prior}}$ | 사전분포 표본(예: 가우시안) |
| $z_t = (1-t)\,x + t\,e$ | 중간 상태. $z_0 = x$, $z_1 = e$ |
| $v_c = e - x$ | 조건부 속도(conditional velocity). $z_t$를 $t$로 미분한 값 |
| $v(z_t)$ | 주변 속도(marginal velocity), 식 (2) |
| $u(z_t, r, t)$ | 시점 $r$과 $t$ 사이의 평균 속도, 식 (3) |

FM은 네트워크 $v_\theta$로 조건부 속도를 회귀한다.

$$
\mathbb{E}_{t,x,e}\,\big\| v_\theta(z_t, t) - (e - x) \big\|^2 \tag{1}
$$

하나의 $z_t$는 여러 $(x, e)$ 쌍에서 만들어질 수 있다. 그래서 식 (1)이 실제로 맞추는 유일한 회귀 타깃은 $z_t$를 만드는 모든 쌍에 대해 평균한 주변 속도다.

$$
v(z_t, t) \triangleq \mathbb{E}[\,v_c \mid z_t\,] \tag{2}
$$

이후 $t$는 생략하고 $v(z_t)$, $v_\theta(z_t)$로 쓴다. 생성할 때는 $z_1 \sim p_{\text{prior}}$에서 출발해 $\frac{d}{dt}z_t = v_\theta(z_t)$를 Euler나 Heun 같은 해법으로 $t = 1$에서 $0$까지 적분한다.

MeanFlow는 $v$를 순간 속도로 보고 두 시점 사이의 평균 속도를 정의한다.

$$
u(z_t, r, t) \triangleq \frac{1}{t-r}\int_r^t v(z_\tau)\,d\tau \tag{3}
$$

$u(z_t, r, t)$도 $u(z_t)$로 줄여 쓴다. 학습 중에 이 적분을 직접 계산할 수는 없다. 그래서 MF는 식 (3)을 $t$에 대해 미분해 적분이 없는 관계로 바꾼다. 식 (3)의 양변에 $(t-r)$을 곱하고 $r$을 고정한 채 $t$로 미분하면, 오른쪽에는 적분 상한에서의 값 $v(z_t)$만 남는다.

$$
(t-r)\,u(z_t) = \int_r^t v(z_\tau)\,d\tau
\quad\Longrightarrow\quad
u(z_t) + (t-r)\,\frac{d}{dt}u(z_t) = v(z_t)
$$

이를 $u$에 대해 정리한 것이 MeanFlow 항등식이다.

$$
u(z_t) = v(z_t) - (t-r)\,\frac{d}{dt}u(z_t) \tag{4}
$$

$\frac{d}{dt}u$는 전미분이다. 궤적을 따라 $z_t$는 속도 $v$로 움직이고, $r$은 고정되며, $t$는 1의 속도로 증가한다.

$$
\frac{d}{dt}u(z_t) = \partial_z u(z_t)\,v(z_t) + \partial_t u(z_t) \triangleq \mathrm{JVP}(u; v) \tag{5}
$$

이 값은 입력 $(z, r, t)$에 대한 야코비안 $[\partial_z u, \partial_r u, \partial_t u]$과 접선 벡터 $[v, 0, 1]$의 곱이므로 야코비안-벡터 곱(Jacobian-vector product, JVP)으로 계산한다. 야코비안 행렬 전체가 아니라 $[v, 0, 1]$ 방향의 방향미분 하나만 있으면 되고, 마지막 성분 1이 식 (5)의 $\partial_t u$ 항을 만든다. 뒤에서 iMF가 고치는 지점은 이 접선 벡터의 첫 성분 $v$다.

MF는 평균 속도를 네트워크 $u_\theta(z_t)$로 매개변수화하고($r$, $t$에 조건화) 식 (4)를 다음 타깃으로 구현한다.

$$
u_{\text{tgt}} = (e - x) - (t-r)\,\mathrm{JVP}(u_\theta; e - x) \tag{6}
$$

이 타깃에는 두 근사가 들어간다.

1. 주변 속도 $v(z_t)$를 FM처럼 조건부 속도 $e - x$로 바꾼다. 이 치환은 식 (4)의 첫 항과 JVP의 접선 벡터, 두 곳에 함께 들어간다.
2. JVP 안의 참값 $u$를 네트워크 예측 $u_\theta$로 바꾼다.

MF는 이 타깃에 stop-gradient($\mathrm{sg}$)를 걸어 다음 손실을 최소화한다.

$$
\mathbb{E}_{t,r,x,e}\,\big\| u_\theta - \mathrm{sg}(u_{\text{tgt}}) \big\|^2 \tag{7}
$$

stop-gradient는 $u_{\text{tgt}}$를 겉보기 타깃(apparent target)으로 만든다. 학습이 끝나면 $(r, t) = (0, 1)$로 두고 $z_0 = z_1 - u_\theta(z_1)$로 한 번에 샘플링한다. 식 (3)에 $(r, t) = (0, 1)$을 넣으면 $u = \int_0^1 v(z_\tau)\,d\tau = z_1 - z_0$이므로, 이 한 줄 샘플링은 평균 속도의 정의에서 바로 나온다.

## 식 (7)의 u-loss를 v-loss로 다시 쓰면 드러나는 입력 e − x

식 (7)은 $u$ 공간의 손실(u-loss)을 $u$ 예측(u-pred)으로 매개변수화한 형태다. 문제는 타깃 $u_{\text{tgt}}$ 안에 네트워크 출력이 섞여 있다는 점이다. 저자들은 MeanFlow 항등식을 반대 방향으로 정리해, 타깃이 네트워크와 무관한 순간 속도 공간의 손실(v-loss)로 바꾼다.

$$
v(z_t) = u(z_t) + (t-r)\,\frac{d}{dt}u(z_t) \tag{8}
$$

왼쪽의 $v$는 FM에서처럼 회귀 타깃이 될 수 있다. 오른쪽의 복합 함수(compound function)는 $u_\theta$로 매개변수화할 수 있으며, 이를 $V_\theta$라 부른다.

$$
V_\theta \triangleq u_\theta(z_t) + (t-r)\,\mathrm{JVP}_{\text{sg}}(u_\theta; e - x) \tag{9}
$$

$$
\mathbb{E}_{t,r,x,e}\,\big\| V_\theta - (e - x) \big\|^2 \tag{10}
$$

$\mathrm{JVP}_{\text{sg}}$는 $\frac{d}{dt}u_\theta$ 결과에 stop-gradient를 건 것이다. 논문은 (9)(10)이 (6)(7)과 완전히 등가라고 밝힌다. 식 (6)을 대입해 식 (7)의 잔차를 풀어 쓰면 이를 확인할 수 있다.

$$
u_\theta - u_{\text{tgt}}
= u_\theta + (t-r)\,\mathrm{JVP}(u_\theta; e - x) - (e - x)
= V_\theta - (e - x)
$$

따라서 두 손실의 값이 같다. 기울기도 같다.

- 식 (7)에서는 $\mathrm{sg}$가 $u_{\text{tgt}}$ 전체를 막아, 기울기가 $u_\theta$ 항으로만 흐른다.
- 식 (9)에서는 $\mathrm{JVP}_{\text{sg}}$가 JVP 항을 막아, 기울기가 역시 $u_\theta$ 항으로만 흐른다.

결국 원래 MF는 타깃이 $e - x$로 고정된 v-loss이고, 네트워크 의존성은 타깃에서 예측 함수 $V_\theta$ 쪽으로 옮겨 간다. 이 재매개변수화(re-parameterization)를 정하는 것이 식 (8)이다.

![원래 MeanFlow를 v-loss로 다시 읽는 구조](/assets/img/posts/improved-mean-flows-on-the-challenges-of-fastfor/figure2.png){: w="700" }
_그림 1. (원문 Figure 2) uθ로 매개변수화한 원래 MeanFlow의 u-loss를 uθ로 재매개변수화한 v-loss로 다시 읽는 구조. 재매개변수화는 식 (8)의 MeanFlow 항등식이 정한다._

이렇게 옮기면 다른 문제가 드러난다. 식 (9)의 JVP는 접선 벡터로 $e - x$를 받는다. 따라서 $V_\theta$는 $z_t$뿐 아니라 $e - x$도 입력으로 받는 함수다.

$$
V_\theta(z_t,\, e - x) \tag{11}
$$

식 (1) 같은 표준 회귀에서 예측 함수는 잡음이 섞인 입력 $z_t$만 본다. 같은 $e - x$라도 타깃 쪽과 입력 쪽에서의 의미는 다르다.

- **타깃 쪽의 $e - x$**: FM과 같은 성질이다. 회귀가 맞추는 대상은 여전히 식 (2)의 주변 속도다.
- **입력 쪽의 $e - x$**: 같은 $z_t$에 대해서도 표본마다 다른 값을 넣어 예측 함수 자체를 바꾼다.

저자들은 식 (11)이 온전한(legitimate) 예측 함수가 아니라고 보고, 그 영향을 학습 손실로 보여 준다(그림 2).

## JVP 접선 벡터를 vθ(zt)로 바꾼 식 (12)와 학습 루프

$V_\theta$가 $e - x$에 의존하는 원인은 식 (6)의 첫 번째 근사, 즉 식 (5)의 접선 벡터에 들어갈 주변 속도 $v$를 조건부 속도로 바꾼 데 있다. iMF는 이 치환 대신 주변 속도 자체를 네트워크로 예측한다.

$$
V_\theta(z_t) \triangleq u_\theta(z_t) + (t-r)\,\mathrm{JVP}_{\text{sg}}(u_\theta; v_\theta) \tag{12}
$$

JVP 안의 $u_\theta$와 $v_\theta$는 모두 $z_t$만 입력으로 받으므로 $V_\theta$도 $z_t$만의 함수가 된다. 각 항의 역할은 다음과 같다.

- $u_\theta(z_t)$: 추론에서 실제로 쓰는 평균 속도이며, 기울기를 받는 유일한 항이다.
- $(t-r)\,\mathrm{JVP}_{\text{sg}}$: 식 (8)에 따라 평균 속도를 순간 속도로 환산하는 보정이다. $t = r$이면 계수 때문에 사라진다.
- 회귀 타깃: FM과 같은 $e - x$다.

$v_\theta$를 적은 부담으로 얻기 위해 저자들은 $u_\theta$를 재사용하는 두 방법을 제시한다.

| 변형 | $v_\theta$ 구성 | 추가 파라미터 |
|---|---|---|
| 경계 조건 | $v_\theta(z_t, t) = u_\theta(z_t, t, t)$ | 없음 |
| 보조 v-헤드 | $u_\theta(z_t, r, t)$ 네트워크에 붙인 보조 헤드 | 학습 때만 존재. 추론에는 $u_\theta$만 사용 |

경계 조건은 정의에서 나온다. $r \to t$에서 평균 속도는 순간 속도와 같으므로 $v(z_t, t) \equiv u(z_t, t, t)$다. 이 변형의 학습 신호는 식 (12)에서 읽을 수 있다. $t = r$인 표본에서는 JVP 항이 사라져 $V_\theta = u_\theta(z_t, t, t)$가 되고, 식 (10) 꼴의 손실은 $v_\theta = u_\theta(\cdot, t, t)$로 둔 식 (1), 즉 FM 손실과 같아진다.

저자들은 경계 조건 변형만으로도 이 문제를 다루기에 충분함을 실험으로 보인다. 보조 헤드는 결과를 더 개선한다고 보고하며, 뒤의 Table 1(a)에서는 CFG를 쓴 경우에 경계 조건보다 낮은 FID를 낸다. 보조 헤드의 세부 구조는 논문 부록에서 다룬다.

경계 조건 변형의 학습 루프(원문 Algorithm 1)를 주석과 함께 옮기면 다음과 같다.

```python
# fn(z, r, t): u를 예측하는 함수
# x: 학습 배치 (VAE 잠재, 샘플당 32×32×4)
t, r = sample_t_r()
e = randn_like(x)
z = (1 - t) * x + t * e                  # 선형 스케줄: t=0 데이터, t=1 노이즈

# 시점 t의 순간 속도: 경계 조건 v_θ(z_t, t) = u_θ(z_t, t, t)
v = fn(z, t, t)

# u와 du/dt를 함께 계산 (원래 MF와 등가인 식 (9)는 접선 자리에 e - x)
u, dudt = jvp(fn, (z, r, t), (v, 0, 1))

# 복합 함수 V_θ, 식 (12)
V = u + (t - r) * stopgrad(dudt)
error = V - (e - x)                      # 타깃은 FM과 같은 조건부 속도
loss = metric(error)
```

원문 주석에 따르면 PyTorch와 JAX의 `jvp`는 함수 출력과 JVP를 함께 돌려준다. 이 루프를 구현할 때 확인할 지점은 네 가지다.

- **접선 벡터의 순서**: 입력 `(z, r, t)`에 맞춘 `(v, 0, 1)`이어야 한다. $r$ 성분이 0인 것은 식 (5)의 전미분이 $r$을 고정하기 때문이다.
- **기울기 경로**: 기울기는 `u` 경로로만 흐른다. `dudt`에 stopgrad가 걸려 있고 `v`는 `jvp`의 접선으로만 쓰이므로, 위 코드에서 `v`는 손실로부터 기울기를 받지 않는다. $u_\theta(\cdot, t, t)$에 직접 FM 손실을 주는 것은 배치 안의 $t = r$ 표본이며, 네트워크 파라미터는 모든 $(r, t)$가 공유한다.
- **의사코드가 정하지 않은 부분**: `metric`과 `sample_t_r`의 분포, 식 (16)의 클래스·CFG 조건 입력은 의사코드에 나타나지 않는다. 그림 2의 손실 비교는 적응형 가중치 없는 기본 $\ell_2$ 손실로 측정했다.
- **추가 순전파**: 원래 MF는 접선에 $e - x$를 그대로 쓰지만, 경계 조건 변형은 학습 스텝마다 `v`를 얻는 순전파 `fn(z, t, t)`가 하나 더 든다. JVP 계산은 두 방식 모두에 있다.

저자들은 이 변경이 학습에 주는 차이를 손실 곡선으로 보인다. 비교 조건은 MeanFlow-B/2, 적응형 가중치 없는 기본 $\ell_2$ 손실, CFG 없음, 보조 헤드 없음이다. 배치에는 $t = r$ 표본도 섞여 있는데, 이 표본은 계수 $(t-r)$ 때문에 JVP 항이 0이 되므로 집계에서 빼고 $t \neq r$ 표본의 손실만 본다.

이 조건에서 원래 MF의 손실은 분산이 크고 줄어들지 않는다(non-decreasing). 그런데도 원래 MF로 one-step 생성은 가능하다. 원문 각주에 따르면 $t = r$ 표본까지 포함한 전체 손실은 그 비율에 따라 여전히 줄어들 수 있다. 전체 손실만 모니터링하면 $t \neq r$ 쪽의 이런 거동이 가려질 수 있다고 해석할 수 있다.

![원래 MF와 iMF의 학습 손실 비교](/assets/img/posts/improved-mean-flows-on-the-challenges-of-fastfor/figure3.png){: w="700" }
_그림 2. (원문 Figure 3) t ≠ r 표본에 대한 학습 손실. 범례의 MF loss는 Vθ(zt, e − x), iMF loss는 Vθ(zt)를 쓴 손실이며 두 방법 모두 v-loss다. MeanFlow-B/2, 기본 ℓ2 손실, 적응형 가중치와 CFG 없음._

$V_\theta(z_t, e - x)$는 회귀 타깃을 입력으로 '누설'하는 것처럼 보이는데도 손실이 더 나쁘게 나오므로, 이 결과는 직관과 어긋난다. 저자들의 설명은 두 갈래다.

1. v-loss의 참된 유일 타깃은 조건부 속도 $e - x$가 아니라 식 (2)의 주변 속도다. 따라서 누설된 값이 참 타깃을 직접 알려주지 않는다.
2. 식 (5)에 따르면 JVP의 접선 벡터는 주변 속도여야 한다. 여기에 조건부 속도를 넣으면 그 분산이 JVP를 거쳐 크게 증폭될 수 있다. iMF의 접선 $v_\theta(z_t)$는 $e - x$보다 분산이 작을 것으로 기대된다.

저자들은 그림 2가 큰 분산이 손실을 지배함을 시사한다고 쓴다. 이 분산 증폭 설명의 근거로 본문이 제시하는 것은 손실 곡선이다.

iMF도 stop-gradient를 남기지만 위치의 의미가 다르다. 원래 MF의 u-loss 관점에서 stop-gradient는 회귀 타깃에 걸리고, iMF에서는 예측 함수 $V_\theta$의 일부다. 따라서 원리상 정식화 자체에는 꼭 필요하지 않다. 그래도 저자들은 남기는 편이 낫다고 관찰했다. 제거하면 $\theta$에 대한 고차 기울기가 생겨 최적화가 어려워진다는 이유다.

## CFG 스케일 ω와 CFG 구간을 조건으로 받는 1-NFE 가이던스

원래 MF는 1-NFE에서 CFG를 지원하려고 다음의 고정된 가이던스 장을 쓴다.

$$
v_{\text{cfg}}(z_t \mid c) = \omega\, v(z_t \mid c) + (1-\omega)\, v(z_t) \tag{13}
$$

$c$는 클래스 조건, $\omega$는 가이던스 스케일이다. 식 (13)을 $v(z_t) + \omega\,\big(v(z_t \mid c) - v(z_t)\big)$로 다시 쓰면, $\omega$는 조건부 속도와 무조건 속도의 차이에 곱하는 배율임이 드러난다. $\omega = 1$이면 클래스 조건 속도만 남아 가이던스가 없는 경우가 된다.

MF는 이 정의와 MeanFlow 항등식을 결합해 클래스 조건 평균 속도 $u_\theta(z_t \mid c)$를 학습한다. 논문은 유도를 원래 MF 논문으로 미루고, 개념적으로는 앞 절과 같은 복합 함수로 쓸 수 있다고 정리한다.

$$
V_\theta(\cdot \mid c) \triangleq u_\theta(z_t \mid c) + (t-r)\,\mathrm{JVP}_{\text{sg}} \tag{14}
$$

여기서 입력은 생략했으며, 이 표현은 식 (9)의 원래 MF와 식 (12)의 iMF 어느 쪽에도 적용된다. 원래 MF에서 이 $V_\theta$가 맞추는 타깃은 고정된 $\omega$로 정해진다. 그래서 가이던스를 켠 모델과 끈 모델을 따로 학습해야 하고, 추론 때 스케일을 바꿀 수 없다.

고정이 왜 문제인지는 그림 3이 보여 준다. iMF-B/2를 ImageNet 256×256에서 학습 에폭(40, 80, 160, 320)과 추론 NFE(1, 2)를 바꿔 가며 평가해 CFG 스케일별 FID-50K를 그리면, 더 오래 학습하거나 더 많은 스텝을 쓰는 강한 설정일수록 최적 CFG 스케일이 작아진다. 같은 모델이라도 학습 길이나 추론 스텝에 따라 최적값이 달라지므로, 저자들은 학습 전에 스케일을 고정하는 것이 최적이 아니라고 본다. 이 조사 자체도 한 모델로 여러 CFG 스케일을 1-NFE에서 평가할 수 있어야 가능하다.

![학습 에폭과 추론 NFE에 따른 최적 CFG 스케일 이동](/assets/img/posts/improved-mean-flows-on-the-challenges-of-fastfor/figure4.png){: w="700" }
_그림 3. (원문 Figure 4) iMF-B/2, ImageNet 256×256. 학습 에폭이 늘거나(왼쪽) 추론 스텝이 늘면(오른쪽) 최적 CFG 스케일이 작아진다. 한 모델이 여러 스케일을 지원하므로 그릴 수 있는 그림이다._

해법은 $\omega$를 시점 $r$, $t$처럼 조건 입력으로 다루는 것이다.

$$
V_\theta(\cdot \mid c, \omega) \triangleq u_\theta(z_t \mid c, \omega) + (t-r)\,\mathrm{JVP}_{\text{sg}} \tag{15}
$$

조건화는 네트워크 $u_\theta$가 맡으며, 연속값 $\omega$를 학습 가능한 임베딩으로 바꾸는 방식은 시점 조건화와 같다. 학습 때는 $\omega$를 주어진 분포에서 무작위로 뽑으며, 구현 세부는 논문 부록에서 다룬다. 서로 다른 $\omega$로 정해지는 가이던스 장 각각을 한 네트워크가 맞추는 셈이므로, 추론 때 $\omega$를 바꿔도 한 번의 평가로 샘플을 얻는다. 저자들은 이를 다단계 방법에서 연구된 유사 전략을 one-step 방법으로 확장한 것이라고 설명한다.

같은 틀로 CFG 구간(CFG interval)도 다룬다. CFG 구간은 원래 추론 때 $[t_{\min}, t_{\max}]$ 안에서만 CFG를 적용해 샘플 다양성을 높이는 기법이다. one-step 모델에서 이 동작을 지원하는 방법은 세 단계다.

1. $t_{\min}$, $t_{\max}$ 자체를 조건으로 넣는다.
2. 학습 때 $t$가 구간 밖이면 $\omega = 1$로 두어 CFG를 끈다.
3. 1-NFE 생성에서는 $(t_{\min}, t_{\max})$가 임베딩으로만 들어가므로 샘플링 횟수는 바뀌지 않는다.

CFG 관련 조건 전체는 $\Omega = \{\omega, t_{\min}, t_{\max}\}$로 쓰며, 각 항목은 고유한 임베딩을 갖는다.

## 조건 토큰을 이미지 토큰에 이어 붙여 adaLN-zero를 없앤 구조

iMF 네트워크가 받는 조건은 두 시점, 클래스, CFG 관련 조건으로 늘어난다.

$$
u_\theta = u_\theta(z_t \mid r, t, c, \Omega) \tag{16}
$$

보통 이런 조건은 adaLN-zero가 맡으며, 이 방식은 모든 조건 임베딩을 합산해 처리한다. 저자들은 성질이 다른 조건이 많아지면 이 단일 연산에 부담이 몰려 효과가 떨어질 수 있다고 본다. 대안은 조건을 토큰으로 넣는 in-context 조건화다. [DiT](/posts/dit/)도 이 방식을 시도했지만, 그 설정에서는 adaLN-zero보다 못했다.

저자들은 조건마다 토큰을 여러 개 쓰면 이 차이가 메워진다고 보고한다. 구현에서는 클래스에 8개, 나머지 조건 각각에 4개의 학습 가능한 토큰을 쓴다. 이 토큰들을 이미지 잠재 토큰과 시퀀스 축으로 이어 붙이고, 이어진 시퀀스 전체를 Transformer 블록이 처리한다.

![다중 토큰 in-context 조건화 구조](/assets/img/posts/improved-mean-flows-on-the-challenges-of-fastfor/figure5.png){: w="600" }
_그림 4. (원문 Figure 5) 시점 (r, t), 클래스 c, CFG 관련 조건 Ω를 각각 여러 토큰으로 바꿔 이미지 잠재 토큰과 시퀀스 축으로 이어 붙인다. adaLN-zero는 쓰지 않는다._

이 구조로 파라미터가 많이 드는 adaLN-zero를 완전히 제거할 수 있다. 깊이와 너비를 그대로 둔 iMF-Base에서 파라미터 수는 133M에서 89M으로 줄었고, 저자들은 이를 모델 크기의 1/3 감소라고 표현하며 더 큰 모델을 유연하게 설계할 수 있게 되었다고 쓴다. 다만 파라미터 감소가 연산량 감소로 이어지지는 않았다는 점이 아래 Table 2의 B 크기 비교에서 드러난다.

## MeanFlow-B/2 240에폭 기준선에서 쌓은 세 변경의 FID 기여

실험은 원래 MeanFlow의 설정과 공개 코드를 그대로 따른다. 조건은 다음과 같다.

- **과제**: ImageNet 256×256 클래스 조건 생성
- **공간**: 사전학습된 VAE 토크나이저의 잠재 공간. 256×256×3 이미지가 32×32×4 잠재로 바뀐다.
- **학습·평가**: 모든 모델을 처음부터 학습하고 1-NFE로 생성하며, 생성 이미지 50K장으로 FID를 잰다.
- **기준선**: MeanFlow-B/2를 240에폭 학습한 모델. CFG를 쓴 1-NFE FID가 6.17이다.

Table 1은 별도 표기가 없으면 모두 MF-B/2 백본, 240에폭 학습이다.

### (a) JVP 접선의 v 추정: 경계 조건과 보조 헤드

각 행의 w/o CFG와 w/ CFG는 따로 학습한 두 모델이며, w/ CFG 모델은 고정된 $\omega$로 학습했다.

| 구성 (1-NFE FID) | w/o CFG | w/ CFG |
|---|---:|---:|
| 원래 MF | 32.69 | 6.17 |
| iMF $V_\theta$, $v_\theta = u_\theta(z_t, t, t)$ | 29.42 | 5.97 |
| iMF $V_\theta$, 보조 헤드의 $v_\theta$ | 30.76 | 5.68 |

CFG 없이는 경계 조건 변형이 FID를 32.69에서 29.42로 3.27 낮춘다. 학습·추론 어느 쪽에도 파라미터를 더하지 않는 변경이며, 저자들은 이를 온전한 회귀 정식화의 효과로 해석한다. 보조 헤드 변형도 FID를 32.69에서 30.76으로 낮춘다.

CFG를 쓰면 두 변형의 순서가 뒤바뀐다. 경계 조건은 6.17에서 5.97로, 보조 헤드는 6.17에서 5.68로 내려가 보조 헤드가 더 낮다. 저자들은 이를 CFG가 있는 더 어려운 문제에는 용량이 더 큰 모델이 필요하다는 신호로 읽는다. 보조 헤드는 추론 때 파라미터나 연산을 더하지 않는다.

경계 조건 변형의 CFG 이득은 B 크기에서는 작지만, 같은 설정을 MF-XL/2에 적용하면 더 뚜렷하다.

| 구성 | MF-XL/2, 1-NFE FID (w/ CFG) |
|---|---:|
| 원래 MF | 3.43 |
| iMF $V_\theta$, $v_\theta = u_\theta(z_t, t, t)$ | 2.99 |

저자들은 용량이 큰 모델일수록 $u_\theta(z_t, t, t)$로 $v_\theta$를 학습하는 데 그 용량을 더 잘 활용한다는 가설을 제시한다. 그리고 이 비교들을 근거로, JVP의 입력으로 쓰는 $v$ 추정이 신뢰할 만해야 MeanFlow 계열이 제대로 동작한다고 결론짓는다.

### (b) ω-조건과 Ω-조건: 가이던스를 입력으로 받을 때

첫 행은 Table 1(a)의 최고 결과, 즉 보조 헤드 변형이며 이 행만 w/o CFG와 w/ CFG가 따로 학습한 두 모델이다. 아래 두 행은 한 모델을 추론 때 $\omega = 1$(w/o CFG)과 가이던스 사용(w/ CFG)으로 각각 평가한 값이다.

| 구성 (1-NFE FID) | w/o CFG | w/ CFG |
|---|---:|---:|
| Table 1(a) 최고 (보조 헤드) | 30.76 | 5.68 |
| CFG 조건: $\omega$-조건 | 25.15 | 5.52 |
| CFG 조건: $\Omega$-조건 | 20.95 | 4.57 |

$\omega$만 조건으로 넣으면 CFG 사용 FID는 5.68에서 5.52로 조금 내려간다. 저자들은 이 작은 B 모델에서는 원래 MF의 고정 $\omega$가 이미 최적에 가까웠기 때문이라고 설명하고, 고정 $\omega$를 탐색하기 어려운 큰 모델에서는 이득이 더 크다고 쓴다. 이 표는 B 크기 결과만 보여 준다.

$\Omega$로 CFG 구간까지 조건화하면 FID가 5.68에서 4.57로 1.11 낮아진다. 저자들은 이 이득을 추론 때 CFG 구간을 쓸 수 있게 된 데서 찾는다.

$\omega = 1$ 평가에서도 차이가 난다. CFG 없이 학습한 별도 모델은 30.76이고, $\Omega$-조건 모델을 $\omega = 1$로 평가하면 20.95다. 저자들은 여러 CFG 스케일에 걸쳐 학습한 것이 일반화 성능을 높여 최적이 아닌 $\omega$에서도 결과가 좋아졌다고 해석한다. 또 CFG 조건화의 주된 이점은 추론 시 유연성이며, 이는 FID 한 숫자로 다 드러나지 않을 수 있다고 덧붙인다(그림 3).

### (c) in-context 조건화와 범용 Transformer 개선

| 구성 | 파라미터 | 1-NFE FID (w/ CFG) |
|---|---:|---:|
| Table 1(b) 최고 | 133M | 4.57 |
| adaLN-zero → in-context 조건화 | 89M | 4.09 |
| + 개선된 Transformer 블록 | 89M | 3.82 |
| + 더 긴 학습 (640에폭) | 89M | 3.39 |

adaLN-zero를 다중 토큰 in-context 조건화로 바꾸면 파라미터가 133M에서 89M으로 줄면서 FID도 4.57에서 4.09로 낮아진다. 이후 LightningDiT 논문을 따라 SwiGLU, RMSNorm, RoPE를 넣은 블록으로 FID 3.82, 학습을 640에폭으로 늘려 FID 3.39에 이른다. 이 마지막 두 단계는 iMF 고유의 변경이 아니라 범용 Transformer 개선과 학습 길이에서 온 것이다.

## 파라미터·연산량을 함께 맞출 수 없는 MF 대 iMF, 그리고 증류·다단계 모델과의 거리

Table 2는 ImageNet 256×256 1-NFE에서 원래 MF와 iMF를 크기별로 비교한다. Gflops는 생성기의 1-NFE 연산량이며 토크나이저 디코더는 포함하지 않는다.

| 구성 | 깊이 | 너비 | 파라미터 | Gflops | FID↓ | IS↑ |
|---|---:|---:|---:|---:|---:|---:|
| MF-B/2 | 12 | 768 | 131M | 23.1 | 6.17 | 208.0 |
| MF-M/2 | 16 | 1024 | 308M | 54.0 | 5.01 | 252.0 |
| MF-L/2 | 24 | 1024 | 459M | 80.9 | 3.84 | 250.9 |
| MF-XL/2 | 28 | 1152 | 676M | 119.0 | 3.43 | 247.5 |
| iMF-B/2 | 12 | 768 | 89M | 24.9 | 3.39 | 255.3 |
| iMF-M/2 | 24 | 768 | 174M | 49.9 | 2.27 | 257.7 |
| iMF-L/2 | 32 | 1024 | 409M | 116.4 | 1.86 | 276.6 |
| iMF-XL/2 | 48 | 1024 | 610M | 174.6 | 1.72 | 282.0 |

adaLN-zero를 제거하면 파라미터 수와 연산량을 동시에 맞출 수 없으므로 B/M/L/XL 표기는 참조용이다. 저자들의 크기 설계 방침은 다음과 같다.

- B: 깊이·너비를 MF와 같게 둔다.
- M: MF보다 작고 연산량도 적게 둔다.
- L/XL: MF와 파라미터 수가 대략 맞도록 하되, 그래도 약 10% 작다.

표를 읽을 때 걸리는 지점은 세 가지다.

- **XL 비교는 연산량이 다르다.** iMF-XL/2는 FID를 MF-XL/2의 3.43에서 1.72로 낮추고, 저자들은 이를 50% 상대 감소라고 부른다. IS도 247.5에서 282.0으로 오른다. 그러나 연산량은 MF-XL/2가 119.0 Gflops, iMF-XL/2가 174.6 Gflops이고, 깊이도 28과 48로 다르다.
- **연산량이 비슷한 쌍이 있다.** MF-XL/2(676M, 119.0 Gflops, FID 3.43)와 iMF-L/2(409M, 116.4 Gflops, FID 1.86)는 Gflops가 비슷하다.
- **B 비교에는 블록 개선과 학습 길이 차이가 섞여 있을 수 있다.** 파라미터는 131M에서 89M으로 줄었지만 Gflops는 23.1에서 24.9로 늘었다. Table 2에는 학습 에폭이 표기되어 있지 않다. iMF-B/2의 3.39는 Table 1(c)에서 개선된 Transformer 블록과 640에폭 학습을 모두 더한 행과 같은 값이고, MF-B/2의 6.17은 240에폭 기준선과 같은 값이다. Table 1(c)에서 개선된 블록까지 넣고 240에폭 학습한 89M 모델은 3.82다.

![iMF-XL/2의 1-NFE 생성 예시](/assets/img/posts/improved-mean-flows-on-the-challenges-of-fastfor/figure7.jpg){: w="600" }
_그림 5. (원문 Figure 7) iMF-XL/2의 ImageNet 256×256 1-NFE 생성 결과. 클래스 12(house finch), 738(pot), 975(lakeside)에 대해 선별하지 않은 샘플이다._

Table 3은 다른 계열과의 위치를 보여 준다. 아래는 논지에 필요한 행만 고른 것이다. 모든 수치는 해당되는 경우 CFG를 쓴 값이고, NFE의 ×2는 CFG 계산 때문에 추론 NFE가 두 배가 된다는 뜻이다. 원래 MF와 iMF는 가이던스가 적용된 장을 학습 단계에서 맞추므로 CFG를 쓰고도 NFE가 1이다.

| 구분 | 방법 | 파라미터 | NFE | FID |
|---|---|---:|---:|---:|
| 처음부터 학습, 1-NFE | iCT-XL/2 | 675M | 1 | 34.24 |
| | Shortcut-XL/2 | 675M | 1 | 10.60 |
| | MeanFlow-XL/2 | 676M | 1 | 3.43 |
| | TiM-XL/2 | 664M | 1 | 3.26 |
| | α-Flow-XL/2+ | 676M | 1 | 2.58 |
| | iMF-B/2 | 89M | 1 | 3.39 |
| | iMF-XL/2 | 610M | 1 | 1.72 |
| 처음부터 학습, 2-NFE | MeanFlow-XL/2+ | 676M | 2 | 2.20 |
| | α-Flow-XL/2+ | 676M | 2 | 1.95 |
| | iMF-XL/2 | 610M | 2 | 1.54 |
| 증류, 1-NFE | π-Flow-XL/2 | 675M | 1 | 2.85 |
| | DMF-XL/2+ | 675M | 1 | 2.16 |
| | FACM-XL/2 | 675M | 1 | 1.76 |
| 다단계 확산/흐름 | DiT-XL/2 | 675M | 250×2 | 2.27 |
| | SiT-XL/2 + REPA | 675M | 250×2 | 1.42 |
| | RAE + DiT$^{\text{DH}}$-XL | 839M | 50×2 | 1.13 |
| GAN | StyleGAN-XL | 166M | 1 | 2.30 |

Table 3에서 처음부터 학습한 1-NFE 모델 가운데 가장 낮은 FID는 iMF-XL/2의 1.72다. 크기를 보면 iMF-B/2(89M)의 3.39가 MeanFlow-XL/2(676M)의 3.43과 비슷하다.

사전학습 다단계 모델에서 증류한 1-NFE 방법과 비교해도 iMF-XL/2의 1.72는 FACM-XL/2의 1.76, DMF-XL/2+의 2.16보다 낮다. 저자들은 이를 처음부터 학습한 fastforward 모델도 경쟁력이 있다는 근거로 든다. NFE를 2로 늘리면 iMF-XL/2는 1.54가 된다.

다단계 모델과의 차이는 남아 있다. RAE + DiT$^{\text{DH}}$-XL은 50×2 NFE에서 1.13, SiT-XL/2 + REPA는 250×2 NFE에서 1.42다.

## 토크나이저 비용과 ImageNet 256×256 밖의 미검증 조건

결론에서 저자들이 짚는 남은 비용은 토크나이저다. 1-NFE 생성이 가능해지면서 추론 시 토크나이저 비용을 무시할 수 없게 되었다는 것이다. 저자들은 자신들의 작업이 토크나이저 설계와 직교한다고 밝히면서도, 실용적으로는 토크나이저를 줄이거나 없애는 일이 점점 중요해진다고 보고 효율적인 토크나이저나 픽셀 공간 생성을 향후 과제로 든다. Table 2의 Gflops는 토크나이저 디코더를 빼고 센 생성기 연산량이다. 그래서 생성기 평가가 한 번으로 줄어든 상황에서 디코더가 전체 추론 비용에서 차지하는 몫은 이 표로 알 수 없다.

논문의 식과 실험 구성에서 바로 따라 나오는 적용 범위는 다음과 같다.

- **실험 범위**: 논문의 실험은 모두 ImageNet 256×256 클래스 조건 생성이며, 사전학습 VAE 잠재 공간에서 이루어진다. 텍스트 조건, 다른 해상도, 픽셀 공간에서 같은 이득이 나는지는 이 실험들로 확인되지 않는다.
- **해석의 근거**: 이득을 설명하는 일부 주장은 가설이나 해석으로 제시된다. $e - x$의 분산이 JVP로 증폭된다는 설명은 손실 곡선에 근거한다. 경계 조건 변형이 큰 모델에서 더 효과적이라는 주장은 MF-XL/2 한 쌍의 결과에 붙인 가설이다. $\omega$-조건화의 이득이 큰 모델에서 더 크다는 서술도 B 크기 표와 함께 제시된다.
- **학습 비용**: iMF 학습은 원래 MF처럼 JVP를 계산한다. 경계 조건 변형은 여기에 순간 속도를 얻는 순전파를 하나 더 쓰고, 보조 헤드 변형은 학습 때만 파라미터를 더한다. Table 2의 Gflops는 생성기 1-NFE의 연산량이라 이런 학습 비용을 반영하지 않는다.
- **재현에 필요한 외부 자료**: 논문은 CFG 가이던스 타깃의 유도를 원래 MF 논문으로 미루고, $\omega$의 표집 분포·보조 헤드 구조·세부 설정은 부록으로 미룬다. 구현하려면 이 자료를 함께 따라야 한다.
