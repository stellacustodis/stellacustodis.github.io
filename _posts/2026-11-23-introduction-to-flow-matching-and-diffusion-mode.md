---
title: "An Introduction to Flow Matching and Diffusion Models"
seo_title: "Flow Matching과 확산 모델 입문 논문 리뷰: 벡터장 학습의 원리"
date: 2026-11-23 13:27:06 +0900
permalink: /posts/introduction-to-flow-matching-and-diffusion-mode/
categories:
  - AI
  - Paper Review
tags: [paper-review, flow-matching, diffusion-models, score-matching, discrete-diffusion]
description: "가우시안 경로의 조건부 속도로 주변 벡터장을 학습하는 원리를 살펴본다. 이 원리가 스코어와 잡음 예측, 잠재공간 생성, 이산 토큰의 점프율로 어떻게 이어지는지 설명한다."
related: [flow-matching, ddpm, auto-encoding-variational-bayes]
paper:
  authors: "Peter Holderrieth and Ezra Erives"
  venue: "arXiv 2025"
  institutions: ["MIT"]
  url: "https://diffusion.csail.mit.edu/"
  arxiv: "https://arxiv.org/abs/2506.02070v3"
---

## 잡음에서 데이터로 이어지는 가우시안 확률 경로

잡음 벡터와 이미지 한 장을 직선으로 이으면 두 끝점으로부터 이동 속도를 계산할 수 있다. 학습할 때는 도착할 이미지를 알고 있고, 조건 없이 생성할 때는 현재 상태와 시각으로 속도를 예측한다. 이 강의 노트는 도착점을 알고 계산한 속도를 학습 표적으로 삼는 플로우 매칭에서 출발해, 같은 원리를 확산 모델의 잡음 예측과 이산 토큰의 복원으로 확장한다.

이미지를 펼친 벡터를 $z\in\mathbb R^d$, 학습 이미지가 따르는 분포를 $p_{\mathrm{data}}$라고 하자. 생성의 목표는 표본을 쉽게 뽑을 수 있는 분포 $p_{\mathrm{init}}$에서 $X_0$을 뽑아 $X_1\sim p_{\mathrm{data}}$를 얻는 것이다. 강의 노트에서는 $t=0$이 잡음, $t=1$이 데이터다. 초기 확산 모델 문헌에서 순방향 과정(forward process)은 데이터에서 출발해 잡음을 더하는 방향으로 시간을 정의한다.

플로우 매칭(flow matching)은 중간 시각의 표본들이 따를 분포부터 정한다. 데이터 한 점 $z$를 고정한 **조건부 확률 경로** $p_t(\cdot\mid z)$는 $t=0$에서 $p_{\mathrm{init}}$, $t=1$에서 $z$에 모든 질량을 둔 $\delta_z$다. 식 (15)~(16)의 가우시안 경로는 초기분포로 표준 가우시안 $\mathcal N(0,I_d)$를 쓴다. $I_d$는 $d$차원 단위행렬이다. 연속 미분 가능한 스케줄 $\alpha_t$는 0에서 1로 단조 증가하고, $\beta_t$는 1에서 0으로 단조 감소한다. $\beta_t>0$일 때 표본과 그 조건부 분포는 다음과 같다.

$$
\epsilon\sim\mathcal N(0,I_d),\qquad
x_t=\alpha_t z+\beta_t\epsilon,\qquad
p_t(\cdot\mid z)=\mathcal N(\alpha_t z,\beta_t^2 I_d).
$$

$z$를 고정하면 평균은 $z$에 가까워지고 분산은 줄어든다. $\beta_1=0$인 종점에서는 $x_1=z$다. 매번 $z\sim p_{\mathrm{data}}$도 새로 뽑으면 **주변 확률 경로**를 얻는다. 밀도가 정의되는 시각에 그 값은 식 (13)인 $p_t(x)=\int_{\mathbb R^d}p_t(x\mid z)p_{\mathrm{data}}(z)\,dz$로 주어진다. 값을 계산할 때는 가능한 도착점을 적분해야 하지만, 표본 하나를 뽑을 때는 데이터 한 점과 독립 잡음 하나면 충분하다. 모든 도착점을 섞은 경로의 종점 분포는 $p_{\mathrm{data}}$다.

![하나의 데이터 점으로 수렴하는 조건부 가우시안 경로와 체스판 분포로 수렴하는 주변 경로](/assets/img/posts/introduction-to-flow-matching-and-diffusion-mode/figure5.jpg){: w="800" }
_그림 5. 위 행은 도착점을 하나로 고정하고, 아래 행은 2차원 체스판 분포에서 도착점을 뽑는다. 두 행 모두 같은 선형 스케줄을 쓴다._

## 직선의 속도에서 주변 벡터장으로

상미분방정식(ordinary differential equation, ODE) $dX_t/dt=u_t(X_t)$에서 벡터장 $u_t(x)\in\mathbb R^d$는 시각 $t$, 위치 $x$에서의 순간 속도다. 신경망 $u_t^\theta(x)$가 이 속도를 예측하면 ODE를 적분해 초기값에서 출발한 궤적을 구할 수 있다.

학습 표적은 조건부 경로에서 계산한다. 식 (21)의 플로우처럼 한 쌍 $(z,\epsilon)$을 고정하고 $x_t=\alpha_t z+\beta_t\epsilon$을 시간에 대해 미분하면 속도는 $\dot\alpha_t z+\dot\beta_t\epsilon$이다. 점은 시간 미분을 나타낸다. $\beta_t>0$인 시각에 $\epsilon=(x-\alpha_t z)/\beta_t$를 대입하면 현재 위치에서의 조건부 벡터장인 식 (20)이 된다.

$$
u_t^{\mathrm{target}}(x\mid z)
=\dot\alpha_t z+\frac{\dot\beta_t}{\beta_t}(x-\alpha_t z).
$$

같은 $x$를 거칠 수 있는 도착점 $z$는 여럿이다. 정리 9는 $p_t(x)>0$인 곳에서 각 조건부 속도를 **현재 상태 $x$를 관측했을 때의 도착점 사후확률**로 평균하면 주변 확률 경로를 따르는 벡터장을 얻는다고 보인다.

$$
u_t^{\mathrm{target}}(x)=
\int_{\mathbb R^d}u_t^{\mathrm{target}}(x\mid z)
\frac{p_t(x\mid z)p_{\mathrm{data}}(z)}{p_t(x)}\,dz.
$$

이 가중치는 확률 질량의 흐름에서 나온다. 밀도와 벡터장이 매끄러운 구간에서 연속 방정식(continuity equation)은 조건부 밀도의 시간 변화가 밀도와 속도의 곱에 음의 발산을 취한 값이라고 말한다. 이 방정식을 $p_{\mathrm{data}}(z)$로 가중해 적분하면 왼쪽은 $\partial_t p_t$가 된다. 오른쪽의 발산 안에는 조건부 확률 흐름을 적분한 값이 남는다. 식 (18)에 따라 이 값은 $p_tu_t^{\mathrm{target}}$이므로 주변 밀도도 식 (23)인 $\partial_t p_t=-\operatorname{div}(p_tu_t^{\mathrm{target}})$를 만족한다.

학습에서는 $t\sim\mathrm{Unif}[0,1]$, $z\sim p_{\mathrm{data}}$, $x\sim p_t(\cdot\mid z)$를 뽑아 식 (26)의 조건부 플로우 매칭(conditional flow matching, CFM) 손실을 최소화한다. 표적은 뽑은 $z$에 대한 조건부 속도이므로 사후확률 적분 없이 계산할 수 있다.

$$
\mathcal L_{\mathrm{CFM}}(\theta)
=\mathbb E\!\left[\left\|u_t^\theta(x)-u_t^{\mathrm{target}}(x\mid z)\right\|^2\right].
$$

정리 12의 손실 관계는 조건부기댓값으로 풀어 쓸 수 있다. 표본별 표적을 $U=u_t^{\mathrm{target}}(x\mid z)$, 그 조건부 평균을 $m=\mathbb E[U\mid x,t]=u_t^{\mathrm{target}}(x)$라 두면 $\mathbb E[U-m\mid x,t]=0$이다. 제곱오차를 전개할 때 $u_t^\theta(x)-m$과 잔차 $U-m$의 교차항은 기댓값을 취하면 사라진다.

$$
\mathcal L_{\mathrm{CFM}}(\theta)
=\underbrace{\mathbb E\|u_t^\theta(x)-m\|^2}_{\mathcal L_{\mathrm{FM}}(\theta)}
+\mathbb E\|U-m\|^2.
$$

마지막 항은 $\theta$에 의존하지 않는다. 두 모집단 손실이 유한하고 미분 가능한 설정에서는 파라미터 기울기가 같다. 모델이 주변 속도를 표현할 수 있다면, 같은 $(x,t)$에서 도착점마다 다른 표적을 보더라도 제곱오차를 최소화하는 예측은 그 속도들의 사후평균이다.

선형 스케줄 $\alpha_t=t$, $\beta_t=1-t$를 쓰는 Gaussian CondOT 경로에서는 표적이 $z-\epsilon$으로 단순해진다. 알고리즘 3의 계산을 미니배치 단위로 쓰면 다음과 같다.

```text
미니배치의 각 데이터 z에 대해
    시간 t를 [0, 1]에서 균일하게 뽑고 독립인 표준 가우시안 잡음 ε을 뽑는다
    입력 x ← t z + (1 − t) ε
    표적 속도 v ← z − ε
    표본 손실 ← ‖uθ(x, t) − v‖²
표본 손실의 평균으로 θ를 갱신한다
```

입력과 표적에 같은 $\epsilon$을 써야 표적이 그 입력을 만든 직선의 미분이 된다. 개별 직선의 속도는 일정하고, 그 속도들의 사후평균은 $x,t$에 따라 달라질 수 있다. ODE 적분은 생성 단계에서 수행한다. $X_0\sim\mathcal N(0,I_d)$에서 시작해 스텝 크기 $h=1/n$으로 $t=0,h,\ldots,1-h$에서 오일러(Euler) 갱신 $X_{t+h}=X_t+h\,u_t^\theta(X_t)$을 적용한다.

![선형 CondOT 경로에서 직접 뽑은 표본과 학습한 ODE로 생성한 표본의 시각별 히스토그램](/assets/img/posts/introduction-to-flow-matching-and-diffusion-mode/figure7.jpg){: w="800" }
_그림 7. 위 행은 목표 주변 경로에서 직접 뽑은 표본이고, 아래 행은 알고리즘 3으로 학습한 벡터장의 ODE 표본이다. 두 행에는 초기 가우시안 표본에서 체스판 패턴이 형성되는 과정이 나타난다._

이 절에 쓰인 식의 유도는 [플로우 매칭과 조건부 기댓값](/posts/math-flow-matching/)에서 다룬다.

## 가우시안 경로에서 속도·스코어·잡음 예측이 연결되는 식

스코어(score) $s_t(x)=\nabla_x\log p_t(x)$는 로그 밀도의 공간 기울기다. $\beta_t>0$일 때 식 (40)의 가우시안 조건부 스코어를 경로 표본 $x_t=\alpha_t z+\beta_t\epsilon$에서 평가하면 다음과 같다.

$$
\left.\nabla_x\log p_t(x\mid z)\right|_{x=x_t}
=-\frac{x_t-\alpha_t z}{\beta_t^2}
=-\frac{\epsilon}{\beta_t}.
$$

식 (38)~(39)에서는 주변 밀도를 미분하고 $p_t(x)$로 나눠 주변 스코어 역시 조건부 스코어의 사후평균으로 표현한다. 정리 22는 이 관계에 CFM과 같은 제곱오차 분해를 적용한다. 손실이 유한하고 미분 가능한 설정에서, 표적 $-\epsilon/\beta_t$를 쓰는 잡음 제거 스코어 매칭(denoising score matching)과 주변 스코어 회귀는 같은 모집단 기울기를 준다.

잡음 예측기 $\epsilon_t^\theta(x)=-\beta_t s_t^\theta(x)$를 대입하면 스코어 제곱오차는 $\|\epsilon_t^\theta(x_t)-\epsilon\|^2/\beta_t^2$가 된다. 가중치 $1/\beta_t^2$는 데이터 끝점에 가까워져 $\beta_t$가 작아질수록 커진다. 강의 노트가 소개하는 DDPM 잡음 예측 손실은 이 가중치를 제거하고 $\|\epsilon_t^\theta(x_t)-\epsilon\|^2$를 최소화한다. 재매개변수화에서 가중치를 유지하면 원래 손실과 동치이며, 가중치를 제거하면 각 시각의 오차가 파라미터 갱신에 기여하는 비중이 달라진다.

명제 1은 식 (20)의 조건부 속도를 식 (40)의 조건부 스코어와 $x$의 선형결합으로 정리한다. 이를 같은 사후확률로 평균하면 식 (41)~(42)의 주변 벡터장 변환을 얻는다.

$$
u_t^{\mathrm{target}}(x)=a_t s_t(x)+b_t x,\qquad
b_t=\frac{\dot\alpha_t}{\alpha_t},\qquad
a_t=\beta_t^2\frac{\dot\alpha_t}{\alpha_t}-\dot\beta_t\beta_t.
$$

이 식은 $\beta_t>0$이고 $\alpha_t\ne0$인 시각에 적용하며, 속도에서 스코어를 역산하려면 $a_t\ne0$도 필요하다. 첫 오일러 스텝이 $t=0$에서 시작하면 $\alpha_0=0$이므로 이 분수식을 그대로 평가할 수 없다. 조건부 속도와 스코어는 $z$에 대한 선형 항과 상수 항으로 이루어지므로, 사후평균 $\mathbb E[z\mid x,t]$을 예측하는 잡음 제거기(denoiser)로도 두 주변량을 계산할 수 있다. 이때도 각 표현을 정의하는 스케줄의 분모 조건을 적용한다.

## 확산 잡음이 퍼뜨린 밀도를 스코어 드리프트가 보상한다

정리 17은 ODE에 브라운 잡음을 더하면서 같은 주변 경로 $p_t$를 따르도록 드리프트를 조정하는 확률미분방정식(stochastic differential equation, SDE)을 구성한다. $W_t$는 $d$차원 브라운 운동이다. $\beta_t$는 조건부 경로 표본의 잡음 폭을 정하고, 시간에만 의존하는 확산 계수 $\sigma_t\ge0$은 SDE를 적분할 때 주입하는 잡음의 크기를 정한다. 식 (44)의 드리프트에는 주변 스코어가 들어간다.

$$
dX_t=
\left[u_t^{\mathrm{target}}(X_t)+\frac{\sigma_t^2}{2}s_t(X_t)\right]dt
+\sigma_t\,dW_t,\qquad X_0\sim p_{\mathrm{init}}.
$$

드리프트가 $v_t$인 SDE의 밀도는 포커–플랑크(Fokker–Planck) 방정식 (49)인 $\partial_t p_t=-\operatorname{div}(p_tv_t)+(\sigma_t^2/2)\Delta p_t$를 따른다. $\Delta$는 각 공간 좌표에 대한 이계 편미분의 합인 라플라시안이다. $p_ts_t=\nabla p_t$이므로 식 (44)의 스코어 보정은 밀도 방정식에서 $-(\sigma_t^2/2)\Delta p_t$를 만든다. 이 항이 브라운 잡음에서 생긴 양의 라플라시안 항을 상쇄하면 ODE의 연속 방정식이 남는다.

부록 B는 브라운 잡음이 이계 미분으로 나타나는 이유를 보인다. 매끄럽고 지지가 콤팩트한 시험함수 $f$의 한 스텝 변화량을 전개하면 브라운 증분에 선형인 항의 조건부 평균은 0이다. 드리프트만 포함한 이차항은 $h^2$에 비례하므로 $h$로 나눈 뒤 극한에서 사라진다. 브라운 증분의 공분산은 $hI_d$이므로 잡음의 이차항은 차분 몫에 $(\sigma_t^2/2)\Delta f$로 남는다. 적분과 미분을 교환할 수 있는 조건에서 부분적분하면 미분이 시험함수에서 밀도로 옮겨간다. 초기조건에 대한 밀도 방정식의 해가 유일하면 SDE의 주변 밀도는 목표 $p_t$와 일치한다.

오일러–마루야마(Euler–Maruyama)는 한 스텝에서 $h\,v_t(X_t)$와 $\sigma_t\sqrt h\,\epsilon_t$를 더한다. 매번 독립적인 $\epsilon_t\sim\mathcal N(0,I_d)$를 뽑으며, $\sqrt h$는 증분의 공분산이 $hI_d$인 데서 온다. ODE에서는 초기값이 궤적을 결정한다. SDE에서는 양의 확산 계수가 작용하는 구간에서 초기값이 같아도 궤적이 달라질 수 있다. 정확한 장과 연속시간 동역학에서 성립하는 동등성은 시각별 주변 분포에 대한 것이다. 학습 오차와 이산화 오차가 있는 샘플러에서는 $\sigma_t$에 따라 품질이 달라질 수 있고, 큰 확산 계수에서는 더 작은 스텝이 필요할 수 있다.

![조건부와 주변 확률 경로에서 목표 표본, SDE 표본, SDE 궤적 비교](/assets/img/posts/introduction-to-flow-matching-and-diffusion-mode/figure9.jpg){: w="800" }
_그림 9. 위 행은 조건부 경로, 아래 행은 주변 경로다. 가운데 열의 SDE 표본을 왼쪽의 목표 표본과 비교하고, 오른쪽에서 잡음이 더해진 개별 궤적을 볼 수 있다._

초기 이산시간 확산 모델은 학습 전에 시간 격자를 정했다. 연속시간 정식화에서는 학습 후 샘플러의 스텝 크기를 조절할 수 있다. 순방향 잡음 과정의 시간 역전은 여러 시각에 걸친 상태의 결합분포까지 역순으로 재현한다. 최종 표본을 얻는 것이 목표라면, 목표 주변 경로를 따르는 ODE도 같은 종점 분포에 도달할 수 있다.

이 절에 쓰인 식의 유도는 [연속방정식과 Fokker-Planck 방정식](/posts/math-fokker-planck/)에서 다룬다.

## 프롬프트를 지운 예측이 CFG의 기준점이 된다

텍스트 프롬프트 $y$는 생성할 때도 주어진다. 식 (58)의 가이드 CFM은 이미지와 프롬프트 쌍 $(z,y)$를 뽑고, 신경망 $u_t^\theta(x\mid y)$가 $y$를 입력으로 받아 조건부 속도 표적에 맞추도록 학습한다. 이 설정에서는 경로 $p_t(\cdot\mid z)$와 표적 $u_t^{\mathrm{target}}(x\mid z)$가 학습 이미지 $z$로 정해진다.

가우시안 경로에서 베이즈 규칙을 적용하면 $\nabla_x\log p_t(x\mid y)=\nabla_x\log p_t(x)+\nabla_x\log p_t(y\mid x)$다. 식 (42)를 적용할 수 있는 시각에 정확한 두 주변 벡터장의 차이는 $a_t\nabla_x\log p_t(y\mid x)$다. 분류기 가이던스(classifier guidance)는 잡음이 섞인 입력에서 $y$를 예측하는 분류기로 이 기울기를 구한다. 분류기 없는 가이던스(classifier-free guidance, CFG)는 신경망의 두 속도 예측을 빼서 이 가이던스 항을 근사한다.

학습 중에는 표본과 독립적으로 확률 $\eta$로 프롬프트를 빈 레이블 $\varnothing$로 바꾼다. 한 신경망이 프롬프트를 받은 경우와 전체 데이터 분포를 모델링하는 경우를 함께 학습한다. 추론에서는 같은 $x,t$에 빈 레이블과 실제 프롬프트를 각각 넣어 식 (65)의 선형결합을 적용한다.

$$
\tilde u_t^\theta(x\mid y)
=u_t^\theta(x\mid\varnothing)
+w\bigl[u_t^\theta(x\mid y)-u_t^\theta(x\mid\varnothing)\bigr].
$$

$w=1$이면 프롬프트를 준 예측을 그대로 쓴다. $w>1$이면 빈 레이블 예측을 기준으로 프롬프트가 만든 변화량을 증폭한다. 이 증폭은 프롬프트 부합도를 높일 수 있으며, 정확한 조건부 벡터장에서 출발해도 강화한 벡터장의 종점 분포가 $p_{\mathrm{data}}(\cdot\mid y)$와 일치한다는 보장은 없다. 두 예측을 결합하는 방식은 다른 확률 경로에도 적용할 수 있다. 위에서 그 차이를 분류기의 기울기와 연결한 유도에는 가우시안 경로가 쓰였다.

## 잠재공간의 압축률과 복원·생성 품질

$1024\times1024$ RGB 이미지에서 벡터장을 직접 평가하면 한 번에 약 300만 개 좌표의 속도를 출력한다. 비디오에는 프레임 축도 추가된다. 잠재 플로우 모델은 오토인코더(autoencoder)가 압축한 표현에서 속도를 예측한다. 오토인코더를 먼저 학습하고 인코더에서 뽑은 잠재 표본으로 플로우 모델을 학습한다. 강의 노트의 생성 절차는 잠재공간에서 반복 계산을 마친 뒤 최종 표본을 디코더의 평균 출력으로 복원한다.

이 절에서는 원본 이미지를 $x$, 잠재 벡터를 $z\in\mathbb R^k$로 쓴다. 재구성 오차를 줄이면 원본을 잘 복원하면서도 별도 생성 모델이 배우기 어려운 잠재 분포가 생길 수 있다. 변분 오토인코더(variational autoencoder, VAE)는 인코더 $q_\phi(z\mid x)$에 표준 가우시안 사전분포 $p_{\mathrm{prior}}$와의 KL 발산(Kullback–Leibler divergence) 페널티를 준다. 식 (79)의 가중치를 경로 스케줄과 구분해 $\beta_{\mathrm{VAE}}\ge0$으로 쓰면 목적함수는 다음과 같다.

$$
\mathbb E_{x\sim p_{\mathrm{data}}}
\left[
-\mathbb E_{z\sim q_\phi(\cdot\mid x)}\log p_\theta(x\mid z)
+\beta_{\mathrm{VAE}}\,D_{\mathrm{KL}}\!\left(q_\phi(\cdot\mid x)\,\|\,p_{\mathrm{prior}}\right)
\right].
$$

첫 항은 디코더 $p_\theta(x\mid z)$가 잠재 표본에서 원본을 복원하도록 학습시키고, 둘째 항은 입력별 인코더 분포를 사전분포에 가깝게 만든다. 대각 가우시안 인코더는 $z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon$, $\epsilon\sim\mathcal N(0,I_k)$로 재매개변수화한다. $\odot$는 원소별 곱이다. 인코더 파라미터와 독립인 분포에서 $\epsilon$을 뽑으면 재구성 손실의 기울기를 $z$에서 인코더의 평균과 표준편차를 거쳐 $\phi$까지 전달할 수 있다. 등방 가우시안 디코더의 분산을 양의 상수로 고정하면 재구성 항은 상수를 제외하고 제곱오차에 비례한다. $\beta_{\mathrm{VAE}}$가 너무 크면 인코더가 입력 정보를 잃는 사후 붕괴(posterior collapse)가 일어날 수 있다.

부록 D는 $\beta_{\mathrm{VAE}}=1$일 때 이 목적함수가 인코더 결합분포 $p_{\mathrm{data}}(x)q_\phi(z\mid x)$와 디코더 결합분포 $p_{\mathrm{prior}}(z)p_\theta(x\mid z)$ 사이의 KL 발산에서 데이터에만 의존하는 항을 뺀 형태임을 보인다. 하나의 $x$를 고정하면 로그 주변우도 $\log p_\theta(x)$에서 비음수인 $D_{\mathrm{KL}}(q_\phi(z\mid x)\|p_\theta(z\mid x))$를 뺀 값이 증거 하한(evidence lower bound, ELBO)이다. 실제 인코딩을 모은 주변분포 $q_\phi(z)=\int q_\phi(z\mid x)p_{\mathrm{data}}(x)\,dx$는 사전분포와 다를 수 있다. 별도 잠재 생성 모델은 디코더가 학습할 때 접한 $q_\phi(z)$를 목표로 삼는다.

재구성 FID(rFID)와 생성 FID(gFID)는 프레셰 인셉션 거리(Fréchet Inception Distance, FID)를 서로 다른 출력에 적용한다. rFID는 원본을 인코딩하고 디코딩한 출력 분포를, gFID는 잠재 생성 모델에서 뽑은 표본을 디코딩한 출력 분포를 실제 데이터와 비교한다. 원본의 세부를 많이 보존하면 재구성에 유리하지만 잠재 생성 모델이 그 세부까지 학습하기 어려워질 수 있다. 부록 D는 압축을 높일 때 재구성 왜곡이 가파르게 늘기 시작하는 구간을 절충점으로 제시한다.

### 잠재 격자의 속도를 출력하는 U-Net과 DiT

U-Net은 공간 해상도를 낮추며 채널을 늘리고, 대응하는 인코더와 디코더 단계를 연결해 원래 해상도로 돌아온다. 확산 트랜스포머(diffusion transformer, DiT)는 채널·높이·너비 순서의 입력 $C\times H\times W$를 $P\times P$ 패치로 나눈다. 두 공간 길이가 $P$로 나누어지면 패치 수는 $N=(H/P)(W/P)$이고, 한 패치를 펼친 길이는 $CP^2$다. 각 패치를 은닉 폭 $D$로 투영해 $N\times D$ 토큰 행렬로 처리한다. 마지막 블록의 출력을 토큰마다 $CP^2$개 값으로 투영한 뒤, 패치를 원래 격자로 배치하면 입력과 같은 형태의 속도 텐서를 얻는다.

강의 노트의 DiT 예에서 자기 어텐션(self-attention)은 패치 간 정보를 모은다. 교차 어텐션(cross-attention)에서는 패치가 질의가 되고 프롬프트 토큰이 키와 값이 된다. 푸리에 특징(Fourier features)으로 임베딩한 시각 $t$는 적응형 정규화에서 채널별 스케일과 이동량을 정하는 데 쓸 수 있다.

6.3절의 두 사례는 조건부 플로우 매칭을 이미지와 비디오의 잠재공간에 각각 적용한다. 비디오에서는 압축과 패치화에 시간축이 추가된다.

| 모델 | 잠재 표현과 텍스트 조건 | 보고된 모델 규모와 추론 설정 |
|---|---|---|
| Stable Diffusion 3 | 사전학습한 오토인코더의 이미지 잠재 표현을 쓴다. 멀티모달 DiT(MM-DiT)가 이미지 패치와 텍스트 표현을 함께 처리하며, CLIP-G/14, CLIP-L/14, T5-XXL로 텍스트를 인코딩한다. | 최대 모델 80억 파라미터. 오일러 50스텝, CFG 가중치 2.0~5.0. |
| Meta Movie Gen Video | 사전학습한 시간축 오토인코더의 가중치를 고정해 비디오를 압축한다. 긴 영상은 구간별로 인코딩한 잠재 표현을 잇고, 모델은 시간·공간 패치에 UL2·ByT5·MetaCLIP 텍스트 표현을 결합한다. | 최대 모델 300억 파라미터. |

## 이산 토큰에서는 도착점의 사후확률이 점프율을 정한다

이산 플로우 매칭은 시간을 연속으로 두고, 토큰열 사이를 점프하는 연속시간 마르코프 연쇄(continuous-time Markov chain, CTMC)로 상태 변화를 모델링한다. 어휘 집합 $\mathcal V$의 크기가 $V$이고 토큰열의 길이가 $d$일 때 상태 공간은 $\mathcal S=\mathcal V^d$다.

점프율 $Q_t(y\mid x)$에서 출발 상태는 $x$다. $y\ne x$일 때 전이율은 음이 아니며, 대각 원소는 $Q_t(x\mid x)=-\sum_{y\ne x}Q_t(y\mid x)$다. 따라서 출발 상태를 고정한 열의 합은 0이다. 콜모고로프 전방 방정식 $\partial_t p_t(x)=\sum_{y\in\mathcal S}Q_t(x\mid y)p_t(y)$의 비대각 항은 $x$로 들어오는 질량을, 대각 항은 $x$에서 나가는 질량을 나타낸다. 유한 상태 공간에서 전이율이 유계이고 시간에 연속이면 부록 C의 선형 ODE가 초기 상태별 전이확률을 유일하게 정한다. 열의 합이 0이므로 총확률이 보존된다.

현재 토큰열에서 가능한 모든 다음 상태의 율을 열거하면 $V^d$개 값이 필요하다. **분해형(factorized) 전이율**은 한 번의 순간 점프에서 한 위치만 바뀌게 하여 출력을 $d\times V$로 줄인다. 각 위치의 전이율을 예측할 때는 전체 토큰열을 문맥으로 사용할 수 있다.

위치별 혼합 경로에서는 원래 토큰열 $z$를 두고, 각 위치 $j$에서 독립적으로 확률 $\kappa_t$로 $z_j$를 선택한다. 나머지 경우에는 해당 위치의 초기분포에서 토큰을 뽑는다. 미분 가능한 비감소 스케줄 $\kappa_t$가 $\kappa_0=0$, $\kappa_1=1$을 만족하므로 경로는 초기 잡음에서 원래 토큰열로 이어진다. 이 경로를 따르는 조건부 연쇄에서는 현재 토큰이 $z_j$와 다른 위치에서 $z_j$로만 점프한다. 정리 36은 현재 토큰열의 확률 $p_t(x)$가 양수일 때, 가능한 도착점에 대한 조건부 전이율들을 그 도착점의 사후확률로 평균해 주변 전이율을 얻는다.

$\kappa_t<1$인 시각에 정리 38의 위치별 전이율은 식 (95)로 주어진다. $p_{1\mid t}(z_j=v\mid x)$는 현재 토큰열 전체가 $x$일 때 최종 토큰열의 $j$번째 값이 $v\in\mathcal V$일 확률이다.

$$
Q_t(v,j\mid x)
=\frac{\dot\kappa_t}{1-\kappa_t}
\left[p_{1\mid t}(z_j=v\mid x)-\mathbf 1_{\{v=x_j\}}\right].
$$

다른 토큰으로 갈 율은 그 토큰이 최종 값일 사후확률에 비례하며, $\dot\kappa_t\ge0$이므로 음이 아니다. 현재 토큰에서 빼는 지시함수는 위치별 율의 합을 0으로 맞춘다. 알고리즘 8에서 신경망은 전체 $x,t$를 받아 위치별로 어휘에 대한 확률을 예측한다. $z\sim p_{\mathrm{data}}$, $t\sim\mathrm{Unif}[0,1]$, $x\sim p_t(\cdot\mid z)$로 학습 표본을 만든 뒤, 원래 토큰에 대한 위치별 교차 엔트로피의 합 $\mathbb E[-\sum_{j=1}^d\log p_{1\mid t}^\theta(z_j\mid x)]$을 최소화한다. 학습 표적은 표본을 만든 $z$로 주어지므로 생성 궤적을 시뮬레이션할 필요가 없다.

샘플링에서는 스텝 시작 시의 전체 토큰열로 모든 위치의 율을 한 번 계산한다. 위치 $j$에서 다른 토큰 $v$를 뽑을 오일러 확률은 $hQ_t(v,j\mid x)$이고, 현재 토큰을 유지할 확률은 $1-h\sum_{v\ne x_j}Q_t(v,j\mid x)$이다. 체류 확률이 음수가 되지 않도록 $h$를 정하고, 식 (95)는 $\kappa_t<1$인 스텝 시작점에서 평가한다. 알고리즘 7은 위치별 토큰을 조건부로 독립 추출해 병렬 갱신한다. 고정된 시퀀스 길이와 유계인 율 아래에서 한 스텝에 두 위치 이상이 함께 바뀔 확률은 $O(h^2)$이므로, 병렬 갱신은 원래 연쇄와 $h$의 일차항까지 일치한다.

마스크 확산 언어 모델은 초기분포를 전부 `[MASK]`인 토큰열에 집중시킨 특수한 경우다. 생성 과정에서 위치별 예측은 현재 토큰열 전체를 입력으로 받으므로, 앞서 드러난 토큰을 문맥에 포함한다.
