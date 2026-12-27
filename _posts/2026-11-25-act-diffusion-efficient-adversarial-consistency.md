---
title: "ACT-Diffusion: Efficient Adversarial Consistency Training for One-step Diffusion Models"
seo_title: "ACT-Diffusion 논문 리뷰: 판별기를 더한 한 단계 일관성 학습"
date: 2026-11-25 21:26:28 +0900
permalink: /posts/act-diffusion-efficient-adversarial-consistency/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, consistency-models, adversarial-training, image-generation]
description: "ACT-Diffusion은 이웃 잡음 시점의 출력을 맞추는 일관성 학습에 시간 조건부 판별기를 결합한다. 논문의 한 단계 생성 실험에서 ACT 계열은 CIFAR10, ImageNet 64×64, LSUN Cat 256×256에서 CT보다 작은 학습 구성으로 더 낮은 FID를 기록했다."
related: [ddpm]
paper:
  authors: "Fei Kong, Jinhao Duan, Lichao Sun, Hao Cheng, Renjing Xu, Hengtao Shen, Xiaofeng Zhu, Xiaoshuang Shi, Kaidi Xu"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["University of Electronic Science and Technology of China", "Drexel University", "Lehigh University", "The Hong Kong University of Science and Technology (Guangzhou)"]
  arxiv: "https://arxiv.org/abs/2311.14097v3"
  code: "https://github.com/kong13661/ACT"
---

## 같은 이미지와 잡음으로 만드는 이웃 시점 쌍

확산 모델(diffusion model)의 반복 복원을 한 번의 모델 평가로 줄이는 방법 중 하나는 한 궤적의 여러 잡음 상태를 같은 이미지로 보내는 함수를 학습하는 것이다. 일관성 학습(consistency training, CT)은 이웃한 두 잡음 시점의 출력을 맞춘다. 높은 잡음 시점의 생성 분포 오차 상한에는 이전 구간의 손실도 누적된다. ACT-Diffusion은 이웃 출력의 일치에 더해 시간 조건부 판별기로 현재 시점의 생성 이미지 분포와 실제 이미지 분포를 비교한다.

깨끗한 이미지 $x_0\sim p_0$와 같은 좌표 공간의 표준 정규 잡음 $z\sim\mathcal N(0,I)$를 독립적으로 뽑으면, 시점 $t$의 입력 $x_0+tz$는 $p_t=p_0*\mathcal N(0,t^2I)$를 따른다. $t$는 잡음의 크기를 정한다. 이상적인 일관성 함수 $g$는 같은 상미분방정식(ordinary differential equation, ODE) 궤적 위의 모든 점을 동일한 종점으로 보내며, 모델 $f(x,t,\theta)$는 이 함수를 근사한다.

일관성 증류(consistency distillation, CD)는 학습된 점수 모델(score model)과 ODE 해법으로 $t_k$의 입력을 $t_{k-1}$로 옮겨 비교 쌍을 만든다. CT는 **같은 $x_0$와 같은 $z$**를 두 시점에 써서 이 쌍을 근사한다. 시간 격자 $t_0=\epsilon<t_1<\dots<t_N=T$에서 알고리즘 1의 한 쌍에 대한 손실은 다음과 같다.

$$
\ell_{\mathrm{CT}}
=
d\!\left(
f(x_0+t_kz,t_k,\theta_g),
f(x_0+t_{k-1}z,t_{k-1},\theta_g^-)
\right).
$$

$d$는 두 출력 사이의 거리 함수다. 높은 잡음 쪽은 현재 생성기 파라미터 $\theta_g$로 계산하고, 낮은 잡음 쪽은 생성기 파라미터의 지수 이동 평균(exponential moving average, EMA)인 $\theta_g^-$를 타깃으로 쓴다. 같은 이미지와 잡음을 공유하므로 입력 차이는 $(t_k-t_{k-1})z$다. 두 입력은 하나의 조건부 궤적 위에 놓인다.

CD와 CT의 누적 손실은 각각 첫 구간부터 $n$번째 구간까지 인접 출력 사이 거리의 기댓값을 더한 값이다. 식 (3)은 ODE를 오일러 해법(Euler solver)으로 푸는 경우 이 누적 손실들의 관계를 $\mathcal L_{\mathrm{CT}}^n=\mathcal L_{\mathrm{CD}}^n+o(\Delta t)$로 나타낸다. $\Delta t$는 격자의 최대 시간 간격이며, 나머지 항은 $\Delta t$가 0에 가까워질 때 $\Delta t$보다 빠르게 줄어드는 차수다.

## 높은 잡음에서 누적되는 이웃 구간 오차

정리 3.1에서 $q_t$는 생성 시 모델에 넣는 입력의 분포다. $f_t$는 $x_t\sim q_t$를 $f$에 넣은 출력 분포이고, $g_t$는 $y_t\sim p_t$를 이상적인 일관성 함수 $g$에 넣은 출력 분포다. 정리는 모든 시점에서 $f$가 입력에 대해 공통 리프시츠(Lipschitz) 상수 $L$을 갖는다고 가정한다. 이 조건 아래 논문은 바서슈타인 거리(Wasserstein distance)의 상한을 식 (5)로 제시한다.

$$
\mathcal W[f_{t_k},g_{t_k}]
=
\mathcal W[f_{t_k},p_0]
\le
L\mathcal W[q_{t_k},p_{t_k}]
+\mathcal L_{\mathrm{CT}}^{t_k}
+t_k O(\Delta t)
+o(\Delta t).
$$

논문에서 $\mathcal W$는 두 분포를 주변분포로 갖는 모든 결합분포(coupling)에 걸쳐 유클리드 거리의 기댓값을 최소화한 값이다. 식 (6)은 $x_{t_k}\sim q_{t_k}$와 $y_{t_k}\sim p_{t_k}$를 입력 거리를 최소화하는 결합 $\gamma^*$로 짝짓는다. 두 출력의 차이에 $f(y_{t_k},t_k,\theta)$를 더하고 빼면, 삼각부등식으로 입력 분포 차이의 영향과 $p_{t_k}$에서 $f$가 $g$를 근사하는 오차를 나눌 수 있다. 리프시츠 조건으로 입력 차이의 영향을 $L\mathcal W[q_{t_k},p_{t_k}]$로 상계한다. 논문이 분석에서 택한 $q_t=p_t$ 설정에서는 이 항이 사라진다.

식 (7)은 $p_{t_k}$에서의 근사 오차를 이전 시점의 오차, 오일러 한 스텝의 위치 오차가 출력에 전달된 양, 인접 출력 사이의 불일치로 상계한다. $\delta_i=t_i-t_{i-1}$로 두면 오일러의 국소 절단 오차는 $O(\delta_i^2)$다. $\delta_i^2\le\Delta t\,\delta_i$를 합하면 $\sum_{i=1}^{k}\delta_i^2\le\Delta t(t_k-t_0)$를 얻는다. 각 구간에 공통 상수로 국소 오차를 상계하면 식 (5)의 $t_k O(\Delta t)$ 차수가 나온다. 식 (3)으로 CD의 손실을 CT의 손실에 연결할 때는 $o(\Delta t)$ 항이 별도로 들어온다.

이 재귀에서 원문 증명은 $t_0=\epsilon$의 경계 오차를 0으로 둔다. 식 (2)에서 $r_t=t-\epsilon$이 0이면 입력에 곱하는 계수는 1이고 신경망 출력에 곱하는 계수는 0이므로 $f(x,\epsilon,\theta)=x$다. $y_{t_0}\sim p_\epsilon$를 넣으면 경계 출력도 $p_\epsilon=p_0*\mathcal N(0,\epsilon^2 I)$를 따른다. 증명은 경계에서 $g$와 $f$가 일치한다고 두고, 동시에 $g$의 출력 분포를 깨끗한 데이터 분포 $p_0$로 놓는다. 양의 $\epsilon$에서 이 경계 조건과 목표 분포가 어떻게 연결되는지는 증명에서 설명하지 않는다.

식 (7)의 인접 출력 불일치는 같은 파라미터 $\theta$로 계산한 두 출력의 유클리드 노름이다. 이를 학습 손실 $\ell_{\mathrm{CT}}$와 연결하려면 $d$가 그 노름과 일치하거나 그 노름을 상계한다는 근거가 필요하다. 낮은 시점의 파라미터를 $\theta$에서 EMA 타깃으로 바꿀 때 생기는 출력 차이도 따로 제어해야 한다. 논문은 앞선 구간의 손실이 누적되는 구조를 큰 배치와 모델이 도움이 될 수 있는 이유로 해석한다. 최대 시간 간격을 줄이면 상한의 근사 오차 항을 줄일 수 있으며, 논문이 인용한 기존 CT 실험에서 격자를 촘촘하게 한 효과는 설정에 따라 달랐다.

## 시간 조건부 판별기가 맞추는 이미지 분포

ACT는 잡음 시점 $t$를 판별기(discriminator)에 전달한다. $D_t(u)=D(u,t,\theta_d)$로 쓰면, 실제 표본은 깨끗한 이미지 $x_r\sim p_0$이고 생성 표본은 $u_t=f(x+tz,t,\theta_g)$다. 여기서 $x$ 역시 $p_0$에서 뽑는다. 두 표본은 이미지 공간에서 비교하고, 판별기가 받는 $t$는 생성 표본을 만들 때 사용한 입력의 잡음 시점이다. $\tilde p_t$를 $u_t$의 분포로 두고 3.1.3절의 생성적 적대 신경망(generative adversarial network, GAN) 목적을 적용하면, 고정된 시점의 판별 목적은 다음과 같다.

$$
V_t=
\mathbb E_{x_r\sim p_0}[\log D_t(x_r)]
+
\mathbb E_{u_t\sim\tilde p_t}[\log(1-D_t(u_t))].
$$

기울기 벌점이 없는 고정 시점의 GAN 목적에서 생성기를 고정하고 이론상 최적인 판별기를 대입하면 $V_t$는 $-2\log 2+2\operatorname{JSD}(\tilde p_t\Vert p_0)$가 된다. 옌센–섀넌 발산(Jensen–Shannon divergence, JSD)이 비교하는 대상은 현재 시점의 생성 분포와 실제 이미지 분포다. 실제 ACT는 판별기에 기울기 벌점을 넣고 생성기와 교대로 갱신한다. 생성기의 적대적 손실은 $V_t$의 두 번째 항에 해당하는 식 (8)의 표본별 값이다. 낮은 시점의 EMA 출력이 아직 부정확하면 CT 항은 그 출력을 타깃으로 삼기 때문에 두 손실이 주는 갱신 신호가 충돌할 수 있다.

학습 중 $\tilde p_t$는 $p_t$를 따르는 $x+tz$에서 얻는다. 한 단계 추론에서는 최대 잡음 시점의 가우시안 입력 $Tz$를 $f$에 한 번 넣으며, 이때 정리 3.1의 생성 입력 분포 $q_T$는 $\mathcal N(0,T^2I)$다. 앞 절에서 입력 분포 차이 항을 없애는 $q_t=p_t$ 설정에서는 $\tilde p_t$와 $f_t$가 같은 출력 분포를 가리킨다. 실제 가우시안 추론의 $f_T$에는 $q_T$와 $p_T$의 차이도 영향을 주므로 학습 입력에서의 JSD 최소화만으로 추론 출력 분포의 일치가 보장되지는 않는다. 판별기는 학습 과정에서 사용한다.

## 이웃 출력과 적대적 신호를 섞는 시간 가중치

생성기는 $\mathcal L_f=(1-\lambda)\ell_{\mathrm{CT}}+\lambda\ell_G$를 최소화한다. 논문은 높은 잡음 시점의 상한에 더 많은 구간의 손실이 들어가는 점을 고려해 식 (10)에서 시점에 따라 적대적 항의 비중을 조절한다.

$$
\lambda_N(n)=
w\left(\frac{n}{N-1}\right)^{\log_{1/2}(w_{\mathrm{mid}}/w)}.
$$

$N>1$이고 $0<w_{\mathrm{mid}}<w$이면 지수는 양수다. 끝점 $n=N-1$에서 가중치는 $w$, 중간 위치 $n=(N-1)/2$에서는 $w_{\mathrm{mid}}$다. 표 A2의 기본 설정에서 $(w_{\mathrm{mid}},w)$는 ImageNet 64×64에서 $(0.2,0.6)$, LSUN Cat 256×256에서 $(0.1,0.6)$이다. CIFAR10의 기본 설정은 $\lambda_N\equiv 0.3$이다.

학습 반복 $k$가 진행되면 다음 스케줄에 따라 시간 격자의 구간 수 $N(k)$가 늘어난다. $K$는 전체 학습 반복 수이고, $s_0$와 $s_1$은 격자 크기의 변화 범위를 정하는 설정값이다.

$$
N(k)=\left\lceil\sqrt{\frac{k}{K}\bigl((s_1+1)^2-s_0^2\bigr)+s_0^2}-1\right\rceil+1.
$$

생성기와 판별기는 같은 반복의 격자에서 시점을 각각 뽑고, 그 격자 크기와 선택 시점으로 가중치 $\lambda_g$와 $\lambda_d$를 정한다. 알고리즘 1은 유효한 이웃 시점 쌍에 대해 아래 순서로 갱신한다.

```text
실제 이미지, 잡음, 이웃 시점 쌍을 뽑는다.
같은 이미지와 잡음으로 두 시점의 입력을 만든다.
현재 생성기로 높은 시점의 출력을, EMA 생성기로 낮은 시점의 출력을 계산한다.
이웃 출력의 거리와 높은 시점의 적대적 손실을 λg로 섞어 생성기를 갱신한다.
갱신된 생성기 파라미터로 기울기 추적 없이 EMA를 갱신한다.

실제 이미지 배치, 생성 입력용 이미지 배치, 잡음, 시점을 새로 뽑는다.
갱신된 생성기의 출력과 깨끗한 실제 이미지로 판별 손실을 계산한다.
벌점 계산 주기에 해당하면 실제 이미지에 대한 판별기의 입력 기울기 벌점을 더한다.
판별 손실과 벌점의 합에 λd를 곱해 판별기를 갱신한다.
```

생성기를 갱신할 때는 판별기 파라미터를 고정하고 판별기 출력에서 생성 이미지까지의 미분 경로를 유지한다. 원문 알고리즘 1·2의 표본 범위에서 $n=N(k)$를 선택하면 갱신식의 $t_{n+1}$은 격자의 끝점 $t_{N(k)}$를 넘어선다. $t_{n+1}$이 격자에 들어오는 경우에도 가중치 인자 $n+1$은 식 (10)의 끝점 $N(k)-1$을 넘을 수 있다. 구현에서는 이웃 쌍의 선택 범위와 가중치 인덱스를 함께 맞춰야 한다.

## 판별기의 입력 기울기로 증강 확률 조절

식 (4)의 영 중심 기울기 벌점(zero-centered gradient penalty)을 시간 조건부 판별기에 적용하면 실제 이미지 $x_r$에 대한 $\|\nabla_{x_r}D_t(x_r)\|_2^2$를 벌점으로 쓴다. 입력의 작은 변화에 판별기 출력이 크게 반응할수록 벌점이 커진다. 알고리즘은 이 항에 $w_{\mathrm{gp}}$를 곱하고 $I_{\mathrm{gp}}$회마다 계산한다. 표 A2의 세 데이터셋에서 $w_{\mathrm{gp}}=10$, $I_{\mathrm{gp}}=16$이다.

ACT-Aug는 판별기의 과적합을 줄이기 위해 실제 이미지와 생성 이미지 모두에 미분 가능한 증강(differentiable augmentation)을 적용한다. 증강 함수 $A$가 확률 $p_{\mathrm{aug}}$로 이미지 $u$를 변환하면 판별기는 $D(A(u,p_{\mathrm{aug}}),t,\theta_d)$를 평가한다. 논문은 StyleGAN2-ADA의 적응형 증강을 바탕으로, 시점에 따라 판별 난이도가 달라지는 ACT에서는 기울기 벌점의 EMA인 $\mathcal L_{\mathrm{gp}}^-$를 조절 신호로 사용한다.

$$
p_{\mathrm{aug}}
\leftarrow
\operatorname{Clip}_{[0,1]}\!\left(
p_{\mathrm{aug}}
+2\bigl([\mathcal L_{\mathrm{gp}}^-\ge\tau]-0.5\bigr)p_r
\right).
$$

EMA가 임계값 $\tau$ 이상이면 지시 함수가 1이 되어 증강 확률을 $p_r$만큼 올린다. 임계값 아래에서는 같은 폭으로 내린다. 두 경우 모두 결과를 $[0,1]$ 범위로 제한한다. 알고리즘 2는 증강 확률을 0, 벌점 EMA를 $\tau$로 초기화한다. 벌점을 계산하는 회차에는 기존 EMA로 확률을 갱신한 뒤, $w_{\mathrm{gp}}$가 적용된 이번 회차의 벌점을 EMA에 반영한다. 시점 가중치 $\lambda_d$는 판별기 목적에 적용한다. CIFAR10의 증강 설정은 $\tau=0.55$, EMA 감쇠율 $\mu_p=0.93$, 확률 갱신 폭 $p_r=0.05$다.

## 한 번의 모델 평가로 얻은 FID와 학습 자원

아래 표는 논문 표 1의 배치 크기, 학습 반복 횟수, 프레셰 인셉션 거리(Fréchet Inception Distance, FID)를 옮긴 것이다. FID는 Inception-V3 특징 공간에서 실제 이미지와 생성 이미지 분포의 차이를 측정하며 낮을수록 좋다. 논문 표 2~4에서 직접 비교한 ImageNet과 LSUN Cat의 CT·ACT, CIFAR10의 CT·ACT·ACT-Aug는 모델 함수 평가 횟수(number of function evaluations, NFE)가 모두 1이다. 배치가 256 또는 128인 CIFAR10 CT 두 행은 표 1의 별도 배치 비교에 해당한다.

| 데이터셋 | 방법 | 배치 크기 | 학습 반복 횟수 | FID ↓ |
|---|---|---:|---:|---:|
| CIFAR10 | CT | 512 | 800,000 | 8.7 |
| CIFAR10 | CT | 256 | 800,000 | 10.4 |
| CIFAR10 | CT | 128 | 800,000 | 14.4 |
| CIFAR10 | ACT-Aug | 80 | 300,000 | 6.0 |
| ImageNet 64×64 | CT | 2,048 | 800,000 | 13.0 |
| ImageNet 64×64 | ACT | 320 | 400,000 | 10.6 |
| LSUN Cat 256×256 | CT | 2,048 | 1,000,000 | 20.7 |
| LSUN Cat 256×256 | ACT | 320 | 165,000 | 13.0 |

CIFAR10의 CT 세 행은 학습 반복 횟수와 보고된 파라미터 수가 같으며 배치가 작을수록 FID가 높았다. 같은 데이터셋에서 증강을 적용하지 않은 ACT의 FID는 6.4였다. 인셉션 점수(Inception Score, IS)는 CT 8.49, ACT 8.93, ACT-Aug 9.15였다. 같은 NFE 1인 StyleGAN2-ADA의 FID는 2.92로 더 낮았다.

생성 표본이 실제 데이터의 다양성을 얼마나 포함하는지 보는 개선 재현율(improved recall)은 ImageNet과 LSUN Cat 모두 CT에서 ACT로 바꿨을 때 높아졌다. ImageNet에서는 0.47에서 0.56으로 올랐고, 실제 데이터와 부합하는 생성 표본의 비율을 보는 개선 정밀도(improved precision)는 0.71에서 0.67로 내려갔다. LSUN Cat에서는 재현율이 0.23에서 0.30으로, 정밀도는 0.56에서 0.69로 함께 올랐다. 같은 NFE 1에서 ImageNet의 BigGAN-deep은 FID 4.06, LSUN Cat의 일관성 증류는 FID 11.0을 기록했다.

생성기는 연속 시간 임베딩을 적용한 DDPM 계열 구조를 쓴다. 판별기는 DDPM의 다운샘플링 경로를 중간 블록까지 사용한 뒤 선형 층으로 스칼라를 출력한다. 표 1의 CIFAR10 **ACT-Aug** 행에서 생성기와 학습용 판별기는 각각 27.5M과 14.1M 파라미터를 사용했다. ImageNet의 ACT는 각각 107M과 54M으로 합계 161M이며, CT의 282M보다 작고 학습 반복 횟수는 CT의 절반이었다. LSUN Cat의 ACT는 각각 113M과 57M으로 합계 170M이며, 비교 대상 CT는 458M이었다.

ACT 계열의 학습 장비는 CIFAR10에서 RTX 3090 한 장, ImageNet에서 A100 네 장, LSUN Cat에서 A100 여덟 장이었다. 논문이 비교 대상으로 제시한 CT 학습 구성은 각각 A100 8장, 64장, 64장을 사용했다. 이 비교에서는 학습 목적과 함께 모델 규모, 배치 크기, 학습 반복 횟수가 달라졌다.

![ImageNet과 LSUN Cat에서 ACT가 생성한 표본](/assets/img/posts/act-diffusion-efficient-adversarial-consistency/figure1-generated-samples.png){: w="700" }
_그림 1. 위 두 행은 ImageNet, 아래 행은 LSUN Cat에서 생성한 표본이다._

## 적대적 가중치와 잡음 입력 조건에서 관찰된 붕괴

CIFAR10에서 $\lambda_N\approx1$로 설정하자 초기의 낮은 잡음 시점을 제외한 시점들에서 모드 붕괴(mode collapse)가 관찰됐다. 논문은 초기 시점에서 입력을 강하게 남기는 잔차 구조가 이 예외와 관련 있다고 설명한다.

부록 C의 변형에서는 판별기가 시간 $t$와 잡음 이미지 $x_t$를 조건으로 받으며, 생성기 $G(z,x_t,t)$는 $x_t$ 외에 잡음 $z$를 받는다. 식 (11)에서 실제 쌍과 생성 쌍이 같은 주변분포 $x_t\sim p_t$를 공유하므로 판별 목적을 $x_t$별로 나눌 수 있다. 최적 판별기는 두 조건부 밀도의 합에서 실제 밀도가 차지하는 비율이다. 이를 목적식에 넣으면 상수항과 조건부 JSD의 $p_t$ 평균이 남는다. 생성기가 실제 조건부 분포를 표현할 수 있다면 $p_t$에서 뽑는 거의 모든 $x_t$에서 생성 분포가 $p(x_0\mid x_t)$와 일치할 때 이 평균이 최소다.

4.3.1절은 잡음 이미지까지 입력한 판별기 변형에서도 모드 붕괴를 관찰했다고 보고한다. 같은 절에서 제시한 ImageNet 64×64의 $\lambda_N\equiv0.3$ 실행은 약 15만 반복부터 CT 손실이 불안정해졌고 약 17만 반복에서 학습이 붕괴했다. 그림 2에서 CT 손실이 불안정한 구간에는 큰 기울기 벌점이 자주 동반됐다. 부록 그림 E1의 ImageNet 실행은 $(w_{\mathrm{mid}},w)=(0.2,0.6)$을 사용했다. 이 실행의 CT 손실과 FID는 초기에 감소한 뒤 큰 변동 없이 이어졌고, 벌점 곡선은 초반에 내려갔다가 다시 올랐다.

![ImageNet 학습 붕괴 전후의 기울기 벌점, CT 손실, FID](/assets/img/posts/act-diffusion-efficient-adversarial-consistency/figure2-imagenet.png){: w="700" }
_그림 2. ImageNet에서 학습이 붕괴한 실행의 기울기 벌점, CT 손실, FID다._

![ImageNet에서 보조 가중치를 조정한 실행의 기울기 벌점, CT 손실, FID](/assets/img/posts/act-diffusion-efficient-adversarial-consistency/figureE1-imagenet.png){: w="700" }
_그림 E1. ImageNet에서 보조 가중치를 조정한 실행의 같은 세 지표다._

CIFAR10에서 증강을 쓰지 않은 그림 3에서는 기울기 벌점이 오르는 동안 CT 손실과 FID가 함께 나빠지는 구간이 있었다. 증강을 적용한 그림 E2에서는 벌점 곡선이 초반 상승 이후 일정 범위에서 움직였고 CT 손실과 FID는 전반적으로 감소했다.

![CIFAR10에서 증강을 쓰지 않은 ACT의 학습 지표](/assets/img/posts/act-diffusion-efficient-adversarial-consistency/figure3-cifar10.png){: w="700" }
_그림 3. CIFAR10에서 증강을 쓰지 않은 ACT의 기울기 벌점, CT 손실, FID다._

![CIFAR10에서 증강을 적용한 ACT-Aug의 학습 지표](/assets/img/posts/act-diffusion-efficient-adversarial-consistency/figureE2-cifar10.png){: w="700" }
_그림 E2. CIFAR10에서 증강을 적용한 ACT-Aug의 같은 세 지표다._

## 판별기 시간 임베딩과 다운샘플링 구조의 비교

표 5는 CIFAR10에서 판별기의 시간 입력, 활성화 함수, 다운샘플링 백본을 바꾼 결과다. DDPM-res는 DDPM 판별기의 다운샘플링 블록 사이에 잔차 연결을 더한 변형이다.

| 판별기 | 활성화 함수 | 시간 임베딩 | 5만 반복 FID ↓ | 15만 반복 FID ↓ |
|---|---|---|---:|---:|
| DDPM-res | LeakyReLU | 미사용 | 18.7 | 10.6 |
| DDPM-res | LeakyReLU | 사용 | 11.5 | 7.4 |
| DDPM-res | SiLU | 사용 | 9.9 | 7.0 |
| DDPM | SiLU | 사용 | 12.5 | 6.5 |
| StyleGAN2 | LeakyReLU | 사용 | 16.7 | 9.5 |
| ProjectedGAN | LeakyReLU | 사용 | 19.4 | 16.6 |

DDPM-res에서 한 조건씩 바꾼 행을 보면 시간 임베딩을 추가했을 때와 LeakyReLU를 SiLU로 바꿨을 때 모두 두 평가 시점의 FID가 낮아졌다. SiLU와 시간 임베딩을 함께 쓴 두 DDPM 계열의 순위는 학습 중 바뀌었다. 5만 반복에서는 DDPM-res가 앞섰고 15만 반복에서는 DDPM이 표의 최저 FID를 기록했다. ProjectedGAN은 판별기 학습률 $0.002$와 $w_{\mathrm{mid}}=w=0.1$을 사용한 구성으로 평가했다.

## 제로샷 인페인팅과 증강의 검증 범위

부록 E는 기존 일관성 모델의 복원 절차를 사용한 제로샷 이미지 인페인팅(zero-shot image inpainting) 예시를 제시한다. ImageNet 64×64에서 같은 조건부 궤적을 여러 시점에 걸쳐 입력한 시각화에서는 인접 시점의 출력이 서로 비슷했다.

기울기 벌점으로 조절한 증강의 효과는 CIFAR10에서 검증했다. 저자들은 ImageNet 64×64처럼 큰 데이터셋에서의 증강 효과, 일관성 손실과 적대적 손실의 상호작용, JSD 이외의 분포 비교 목적을 후속 연구 과제로 남겼다.
