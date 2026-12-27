---
title: "High-accuracy sampling for diffusion models and log-concave distributions"
seo_title: "FORS 논문 리뷰: 거부 샘플링으로 확산 모델 오차 줄이기"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/high-accuracy-sampling-for-diffusion-models-and/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-model, sampling, rejection-sampling, log-concave-sampling]
description: "스코어 평가만으로 거부 샘플링을 실행하는 FORS를 이용해 확산 모델 샘플링의 오차 의존성을 polylog(1/δ)로 낮춘 이론 논문을 정리한다."
related: [ddpm, score-sde, dpm-solver]
paper:
  authors: "Fan Chen, Sinho Chewi, Constantinos Daskalakis, Alexander Rakhlin"
  venue: "ICML 2026"
  presentation: "Oral"
  institutions: ["MIT", "Yale University"]
  arxiv: "https://arxiv.org/abs/2602.01338"
---

확산 모델(diffusion model) 샘플러의 반복 횟수는 대개 목표 오차 $\delta$에 대해 $1/\delta$의 거듭제곱으로 늘어난다. 이 논문은 스코어(score) 평가만으로 이 의존성을 $\mathrm{polylog}(1/\delta)$까지 낮추는 샘플러를 제시한다. 핵심 도구는 밀도 값을 계산하지 않고 거부 샘플링(rejection sampling)을 실행하는 1차 거부 샘플링(first-order rejection sampling, FORS)이다.

같은 서브루틴을 로그-오목(log-concave) 분포에 적용하면 그래디언트만 쓰는 고정확도 샘플러도 얻는다. 결과는 모두 이론적 보장이며, 구현과 실험은 후속 과제로 남아 있다.

## 1/δ에 막힌 DDPM과 밀도를 요구하는 고정확도 샘플러

논문이 목표로 삼는 보장은 다음 형태다.

$$
D(p_{\mathrm{data}},\widehat p)\le \delta + C_{\mathrm{apx}}\cdot\varepsilon_{\mathrm{score}}
\tag{1}
$$

$D$는 분포 사이의 불일치, $\delta\in(0,1)$은 샘플러의 목표 정확도, $\varepsilon_{\mathrm{score}}$는 학습된 스코어의 오차다. $C_{\mathrm{apx}}$는 스코어 오차가 최종 오차로 옮겨질 때 붙는 근사 배율이다. 반복 횟수가 $\mathrm{polylog}(1/\delta)$로 늘면 고정확도(high-accuracy) 보장이라고 부른다.

목표 분포의 로그밀도를 평가할 수 있으면 메트로폴리스-헤이스팅스(Metropolis–Hastings)나 거부 샘플링의 수락·거부 단계가 제안 분포의 오차를 바로잡으므로 고정확도 샘플러를 만들기 쉽다. 확산 모델은 로그밀도의 그래디언트인 스코어만 학습하므로 이 단계를 그대로 쓸 수 없다. 스코어만 쓰는 방법은 주로 확률미분방정식(stochastic differential equation)을 이산화하고, 이산화 오차를 $\delta$ 이하로 누르느라 스텝 수가 $1/\delta$의 거듭제곱으로 늘어난다. 최적화의 경사하강법은 이산화를 해도 수렴점이 편향되지 않지만, 샘플링에서는 이산화가 도달하는 분포 자체를 바꾼다.

| 연구 | 필요한 정보와 주요 가정 | 복잡도 |
|---|---|---|
| Chen et al. (2023c), Lee et al. (2023) | $L_2$ 스코어, 유계 지지집합, 조기 종료 분포까지의 총변동 거리 | $1/\delta^2$ (차원·반지름의 다항식이 곱해짐) |
| Benton et al. (2024), Conforti et al. (2025) | $L_2$ 스코어, 유한한 2차 모멘트 | $\widetilde O(d/\delta^2)$ |
| Li and Yan (2025), Jain and Zhang (2026) | 위와 같은 최소 가정 | $\widetilde O(d/\delta)$ |
| Li and Cai (2024) | 최소 가정 | $1/\delta^{1/2}$ |
| 고차 이산화 (Huang et al., 2025a,b 등) | 차수 $p$, 추가 문제 상수 $C_{\mathrm P}$ | 대략 $C_{\mathrm P}\,d^{1+1/p}/\delta^{1/p}$ |
| Huang et al. (2024) | 로그밀도 추정값, 스코어의 립시츠 조건 | $\widetilde O(d^2\log(1/\delta))$ |
| Wainwright (2025) | 로그밀도 추정값, 스코어의 립시츠 조건 | $\widetilde O(\sqrt d\,\log^3(1/\delta))$ |
| Gatmiry et al. (2026), 동시 연구 | 반지름 $R$ 공 위의 분포에 $\mathsf N(0,\sigma^2\mathbf I)$를 합성곱한 데이터, 준지수(sub-exponential) 스코어 오차, 추정 스코어의 립시츠 연속성 | $\widetilde O((R/\sigma)^2\log^2(1/\delta))$ |
| 이 논문 | $L_2$ 스코어, 유한한 2차 모멘트 $\mathsf M_2^2$, 유계 립시츠 거리 | $O(d_\star\log^3((d+\mathsf M_2^2)/\delta))$ |

$d$는 임베딩 차원이고 $d_\star\le d$는 뒤에서 정의하는 데이터의 내재 차원이다. 오차 지표와 가정이 행마다 달라 복잡도 열만으로 순위를 매길 수는 없으며, 비교할 수 있는 것은 $\delta$에 대한 의존성과 필요한 정보의 종류다.

[DDPM](/posts/ddpm/)(Denoising Diffusion Probabilistic Models) 자체는 $\Omega(1/\delta)$보다 좋아질 수 없다는 하한이 알려져 있어(Jiao et al., 2025) 알고리즘을 바꿔야 한다. 고차 방법은 $p$를 키울수록 $\delta$ 의존성이 약해지지만 $C_{\mathrm P}$가 $p$에 대해 대개 지수적으로 커져 $\mathrm{polylog}$에는 이르지 못한다. 로그밀도를 쓰는 두 결과는 이미 $\mathrm{polylog}(1/\delta)$에 도달했지만, 현재의 확산 모델은 스코어만 학습하므로 그대로 적용하기 어렵다. 표에 없는 Huang et al. (2025c)의 고정확도 샘플러도 양자화된 스코어를 학습해야 하므로 스코어 매칭 목적함수를 바꿔야 한다.

## 포아송 개수의 곱으로 e^w를 수락 확률로 바꾸기

제안 분포 $q$에서 뽑은 $x\in\mathbb R^d$를 $e^{w(x)}$에 비례하는 확률로 받아들이면 $q(x)e^{w(x)}$에 비례하는 분포를 얻는다. 문제는 $w(x)$를 모르고, 기댓값이 $w(x)$인 확률변수 $W$만 뽑을 수 있다는 점이다. 그래디언트만 있을 때가 이런 상황이다. 1차원에서 $f(0)=0$이면

$$
f(x)=\mathbb E_{y\sim\mathrm{Unif}([0,x])}[x f'(y)]
\tag{8}
$$

이므로, 적분을 계산하지 않아도 $f'$ 한 번의 평가가 $f(x)$의 불편추정량이 된다.

$W$의 표본 하나를 지수에 넣으면 $\mathbb E[e^W]\neq e^{\mathbb E W}$라서 편향이 생긴다. FORS는 지수함수의 테일러 급수를 포아송 분포로 표본화하여 이를 피한다. 이는 불편추정량만으로 원하는 확률의 동전을 만드는 베르누이 팩토리(Bernoulli factory) 문제의 한 형태다. $W$가 $[-B,B]$에 들어온다고 하면 알고리즘은 다음과 같다.

```text
Algorithm 1 (FORS): 입력 B > 0, 제안 분포 q, 추정량 분포 W_x (지지집합 [-B, B])
반복:
    x ~ q
    J ~ Poisson(2B)
    W_1, ..., W_J ~ W_x        (x가 주어졌을 때 i.i.d.)
    확률 prod_{j=1..J} (B + W_j) / (2B) 로 x를 출력하고 종료
```

$w(x)=\mathbb E[W_1\mid x]$라 두고 한 번의 반복에서 $x$가 수락될 확률을 계산하면 구조가 드러난다.

$$
\begin{aligned}
a(x)&=\mathbb E\Big[\prod_{j=1}^{J}\frac{B+W_j}{2B}\;\Big\vert\;x\Big]\\
&=\sum_{J\ge0}\frac{e^{-2B}(2B)^J}{J!}\Big(\frac{B+w(x)}{2B}\Big)^J
=e^{w(x)-B}
\end{aligned}
$$

각 요소는 다음 역할을 한다.

- **독립성**: $J$개의 추정량이 조건부 독립이므로 곱의 기댓값이 기댓값의 거듭제곱 $\big(\tfrac{B+w(x)}{2B}\big)^J$으로 바뀐다.
- **포아송 평균 $2B$**: 분모의 $(2B)^J$를 소거하고 $1/J!$을 공급하여 지수급수를 완성한다.
- **이동량 $B$와 분모 $2B$**: 각 인자를 $[0,1]$에 넣어 곱을 확률로 만든다. $W$가 $[-B,B]$를 벗어나면 이 해석이 깨진다.

남은 $e^{-B}$는 $x$와 무관하므로 정규화에서 사라지고, 출력 분포는 정확히 $\widehat p(x)\propto q(x)e^{w(x)}$이다(Theorem 3.1).

비용은 $B$가 정한다. $w(x)\ge -B$이므로 평균 수락률은 $e^{-2B}$ 이상이다. Theorem 3.1은 뽑는 $W_j$의 총개수가 확률 $1-\delta$ 이상으로 $3Be^{2B}\log(2/\delta)$ 이하이고, FORS를 $T$번 호출하면 총합이 $O(Be^{2B}(T+\log(1/\delta)))$임을 보인다. $B$가 상수면 호출당 평균 비용도 상수다. 반면 $w\equiv0$이어서 보정이 필요 없을 때도 수락률은 $e^{-B}$에 그친다. $B$를 키우면 큰 $W$를 수용할 수 있지만 거부가 지수적으로 늘어난다.

## 가우시안 제안에서 √d를 얻는 삼각함수 경로

FORS를 적용할 대상은 가우시안 기울임(Gaussian tilt) 분포다.

$$
\nu(x)\propto\exp\Big(-f(x)-\frac{\lVert x-x_0\rVert^2}{2\eta}\Big)
\tag{7}
$$

$f$를 기준점 $x_+$에서 1차 전개하면 제안 분포 $q=\mathsf N(x_0-\eta\nabla f(x_+),\eta\mathbf I)$가 나온다. 이때 $\nu$와 $q$의 로그비는 1차 전개의 잔차이며, 직선 경로 위의 적분으로 쓸 수 있다.

$$
\begin{aligned}
\log\nu(x)-\log q(x)-\mathrm{const}
&=\langle x-x_+,\nabla f(x_+)\rangle-f(x)+f(x_+)\\
&=\int_0^1\langle x-x_+,\ \nabla f(x_+)-\nabla f(rx+(1-r)x_+)\rangle\,dr
\end{aligned}
$$

$r\sim\mathrm{Unif}([0,1])$ 하나를 뽑아 피적분함수를 평가하면 로그비의 불편추정량이 된다. $\nabla f$가 $\beta$-립시츠이면 추정량의 크기는 $\beta\lVert x-x_+\rVert^2$ 이하다. 제안 분포의 평균이 $x_+$에 가까우면 $\lVert x-x_+\rVert^2$가 $d\eta$ 규모이므로, $\beta d\eta\ll1$이어야 값이 상수 범위에 머문다.

차원 의존성은 경로를 바꾸면 줄어든다. 보조 난수 $z$를 도입하고, $r=1$에서 $x$에 도달하며 $r=0$의 시작점은 $x$와 무관한 경로 $\gamma_{z,r}(x)$를 잡는다. 미적분학의 기본정리를 경로에 적용하면 매끄러운 $h$에 대해

$$
h(x)-\mathbb E_z[h(\gamma_{z,0}(x))]
=\mathbb E_{z,\,r\sim\mathrm{Unif}([0,1])}\langle\dot\gamma_{z,r}(x),\nabla h(\gamma_{z,r}(x))\rangle
$$

이고, 좌변의 둘째 항은 $x$에 대해 상수라 정규화에 흡수된다. $h(x)=\langle x,\nabla f(x_+)\rangle-f(x)$로 두면 추정량은 다음과 같다.

$$
W_{r,z,x}:=\langle\dot\gamma_{z,r}(x),\ \nabla f(x_+)-\nabla f(\gamma_{z,r}(x))\rangle
\tag{10}
$$

$$
\gamma_{z,r}(x)=a_rx+(1-a_r)\widehat x+b_rz,\qquad a_r=\sin(\pi r/2),\quad b_r=\cos(\pi r/2)
\tag{11}
$$

여기서 $\widehat x=x_0-\eta\nabla f(x_+)$는 제안 분포의 평균이고 $z\sim\mathsf N(0,\eta\mathbf I)$이다. $x\sim q$이면 $x-\widehat x$와 $z$는 분산이 같은 독립 가우시안이다. $a_r^2+b_r^2=1$이므로 위치 $\gamma$의 분포는 모든 $r$에서 $\mathsf N(\widehat x,\eta\mathbf I)$로 유지되고, 이 항등식을 미분한 $a_ra_r'+b_rb_r'=0$ 덕분에 속도 $\dot\gamma\sim\mathsf N(0,(\pi/2)^2\eta\mathbf I)$는 위치와 독립이다.

그 결과 $W$는 위치가 정하는 그래디언트 차이와, 그 위치에 독립인 가우시안 속도의 내적이 된다. 그래디언트 차이의 크기가 $\beta\sqrt{d\eta}$ 규모이고 가우시안의 한 방향 표준편차가 $\sqrt\eta$ 규모이므로 $W$는 $\beta\sqrt d\,\eta$ 규모다. 직선 경로의 $\beta d\eta$와 비교하면 필요한 조건이 $\beta\sqrt d\,\eta\ll1$로 완화된다.

기준점 $x_+$는 임의로 고를 수 없다. 그래디언트 차이가 $\beta\sqrt{d\eta}$ 규모에 머물려면 제안 평균 $\widehat x$가 $x_+$에서 멀지 않아야 하므로, 분석은 $\lVert x_0-\eta\nabla f(x_+)-x_+\rVert\le(d\eta)^{1/2}$를 요구한다. $x_+=\mathrm{prox}_{\eta f}(x_0)$이면 좌변이 0이다. 즉 이 조건은 근접 연산(proximal step)을 근사적으로 풀 수 있어야 한다는 뜻이다.

## 절단 오차의 가우시안 꼬리가 log(1/δ)를 만든다

$W$는 가우시안을 포함하므로 유계가 아니다. FORS에 넣으려면 $\mathrm{Clip}_B(W)=\max\{-B,\min\{B,W\}\}$로 잘라야 하고, $\mathbb E[\mathrm{Clip}_B(W)]\neq\mathbb E[W]$인 만큼 출력 분포가 어긋난다. 그래디언트가 정확하다면 편향의 원천은 이 절단뿐이다.

Lemma C.1은 절단 전 분포 $p\propto q\,e^{\mathbb E W_x}$와 절단 후 분포 $\widehat p\propto q\,e^{\mathbb E\,\mathrm{Clip}_B(W_x)}$의 차이를 $\ell>1$에 대해 다음과 같이 묶는다.

$$
\bar D_\ell(p\parallel\widehat p)\le e^{2B}\,\mathbb E_{x\sim q}\big[e^{2\ell(\lvert W_x\rvert-B)_+}-1\big]
$$

$\bar D_\ell$은 $\mathbb E_p(dp/dq)^\ell-1$ 꼴의 발산을 양방향으로 계산해 큰 쪽을 취한 값이고, 우변의 기댓값은 $W_x$의 난수에 대해서도 취한다. 우변에서는 $\lvert W_x\rvert$가 $B$를 넘은 부분만 기여하므로 오차 분석이 $W$의 꼬리확률 문제로 바뀐다. $\nabla f$가 $\beta_1$-립시츠인 경우 부록 D의 Claim 2에 $s=1$을 대입하면, $\eta$가 충분히 작을 때 꼬리 기여는 다음 이하다.

$$
2\exp\Big(-\min\Big\{\frac{B^2}{40\beta_1^2d\,\eta^2},\ \frac{B}{8\beta_1\eta}\Big\}\Big)
$$

스텝 크기 $\eta$가 지수 안의 분모에 있다. 오차를 $\delta$로 낮추려면 지수를 $\log(1/\delta)$만큼 키우면 되므로 $\eta$는 로그 인자만큼만 줄이면 된다. 이산화 기반 방법의 스텝 수가 $1/\delta$의 거듭제곱인 것과 갈라지는 지점이다.

Theorem 3.3은 이를 횔더 연속(Hölder continuous) 그래디언트로 일반화한다. $s\in[0,1]$에 대해 $\lVert\nabla f(x)-\nabla f(y)\rVert\le\beta_s\lVert x-y\rVert^s$이고 $B=\Theta(1)$이며 앞의 $x_+$ 조건이 성립하면, 다음 스텝 크기에서 출력 분포 $\widehat\nu$가 $D_{\chi^2}(\nu\parallel\widehat\nu)\le\delta^2$를 만족한다.

$$
\eta^{-1}\gg\Big(\beta_s^2d^s\log(1/\delta)+\frac{s\beta_s^2}{d^{1-s}}\log^2(1/\delta)\Big)^{1/(1+s)}
$$

$f$가 립시츠인 $s=0$에서는 $\eta^{-1}\gg\beta_0^2\log(1/\delta)$로 차원이 사라지고, $f$가 매끄러운 $s=1$에서는 $\eta^{-1}\gg\beta_1d^{1/2}\log(1/\delta)$면 충분하다. 이는 밀도 평가를 쓰는 Fan et al. (2023)의 결과를 1차 질의만으로 재현한 것이다.

## 디노이저 출력의 변화량으로 역방향 커널 보정하기

확산 모델의 순방향 과정은 $X_0\sim p_{\mathrm{data}}$에서 출발하는 마르코프 연쇄 $X_{k+1}\sim\mathsf N(\alpha_kX_k,\alpha_k^2\eta_k\mathbf I)$이다. $X_k$의 밀도를 $p_k$, $X_0$가 주어졌을 때의 분산을 $\sigma_k^2$라 하면 역방향 전이 커널은 다음과 같다.

$$
\rho_k(x\mid x')\propto_x p_k(x)\exp\Big(-\frac{\lVert x-\alpha_k^{-1}x'\rVert^2}{2\eta_k}\Big)
\tag{4}
$$

이 식은 $f=-\log p_k$로 둔 가우시안 기울임이다. 학습된 스코어 $\mathsf s_k\approx\nabla\log p_k$가 1차 질의 역할을 하므로 FORS를 매 스텝에 적용할 수 있다.

아래에서는 $\alpha_k\equiv1$인 분산 폭발(variance-exploding) 설정을 쓴다. $X_k$를 누적 계수로 나누어 재척도화하면 일반 설정도 이 경우로 옮겨진다. 이때 $\sigma_{k+1}^2=\sigma_k^2+\eta_k$이고, 디노이저(denoiser) $\mathsf D_k(x)=x+\sigma_k^2\mathsf s_k(x)$는 $X_k=x$일 때 $X_0$의 사후 평균을 추정한다.

정확한 스코어를 가정하고 식 (4)를 전개하면 제안 분포와 보정항이 함께 나온다. 현재 상태를 $x_+=X_{k+1}$라 하고 $x$의 이차항을 모으면

$$
\log\rho_k(x\mid x_+)=h(x)-\frac{\lVert x-\mu_k\rVert^2}{2v_k}+\mathrm{const},
$$

$$
\mu_k=x_++\eta_k\mathsf s_{k+1}(x_+),\qquad \frac1{v_k}=\frac1{\eta_k}+\frac1{\sigma_k^2},\qquad
\nabla h(x)=\frac{\mathsf D_k(x)-\mathsf D_{k+1}(x_+)}{\sigma_k^2}
$$

이다. $v_k$는 논문에서 $\bar\eta_k$로 표기하는 분산이다. 가우시안 부분 $\mathsf N(\mu_k,v_k\mathbf I)$가 제안 분포이며, 평균은 DDPM 갱신과 같은 형태다. $\mathsf s_{k+1}(x_+)$를 한 번 평가하면 제안이 정해지므로 앞 절의 근접점 계산은 필요 없다. 남은 $h$의 그래디언트는 시점 $k$와 시점 $k+1$의 디노이저 출력이 얼마나 다른지를 나타낸다. 두 출력이 어디서나 같다면 가우시안 전이가 정확하고 보정도 필요 없다.

$h$를 경로적분으로 표현한 추정량은 다음과 같다.

$$
W=\frac1{\sigma_k^2}\big\langle\dot\gamma_{z,r,\widehat x}(x),\ \mathsf D_k(\gamma_{z,r,\widehat x}(x))-\mathsf D_{k+1}(x_+)\big\rangle
$$

$$
\gamma_{z,r,\widehat x}(x):=a_rx+(1-a_r)\widehat x+b_rz
\tag{13}
$$

$$
a_r:=\tfrac13\Big(1+2\cos\big(\tfrac{2\pi}{3}(1-r)\big)\Big),\qquad
b_r:=\tfrac{2}{\sqrt3}\sin\big(\tfrac{2\pi}{3}(1-r)\big)
\tag{14}
$$

앞의 경로와 달리 $\widehat x$가 제안 평균에 고정되지 않고 $\mathsf N(\mu_k,\tfrac12v_k\mathbf I)$에서 뽑힌다. $z$도 $\mathsf N(0,\tfrac12v_k\mathbf I)$를 따른다. 세 난수의 분산비가 $1:\tfrac12:\tfrac12$이므로 위치의 분포를 유지하는 조건이

$$
a_r^2+\tfrac12(1-a_r)^2+\tfrac12b_r^2\equiv1,\qquad\forall r\in[0,1]
\tag{15}
$$

로 바뀌고, 식 (14)의 계수가 이를 만족한다. 위치와 속도의 독립성도 유지되며 속도의 좌표별 분산은 $\tfrac{8}{27}\pi^2v_k$이다.

$\widehat x$의 무작위화는 스코어 오차 분석에 쓰인다. $\mathsf s_{k+1}$에 오차가 있으면 제안 평균이 이동한다. $\widehat x$가 가우시안이면 평균 이동의 영향을 두 가우시안 사이의 총변동 거리로 묶을 수 있다. 절단 역시 스코어 오차에 대한 완충 역할을 한다. 추정 스코어와 참 스코어로 만든 로그 기울임의 차이는 항상 $[-2B,2B]$에 있으므로, 드물게 스코어가 크게 틀린 지점도 유한하게만 기여한다. 이 구조에서 $L_2$ 평균 오차만으로 KL 상한을 얻는다.

### 한 스텝을 코드로 옮기면

다음은 $\alpha_k=1$일 때 위 식과 Algorithm 1을 그대로 옮긴 최소 파이썬 예시로, 논문이 배포한 구현은 아니다.

```python
import numpy as np

def backward_step(x_next, score_k, score_k1, sigma2_k, eta_k, B, rng):
    # x_next: (d,), score_*: (d,) -> (d,), 반환값: (d,)
    d = x_next.shape[0]
    sigma2_k1 = sigma2_k + eta_k
    v = 1.0 / (1.0 / eta_k + 1.0 / sigma2_k)

    s_next = score_k1(x_next)                   # 스텝당 한 번만 평가
    mean = x_next + eta_k * s_next              # 제안 평균
    den_next = x_next + sigma2_k1 * s_next      # D_{k+1}(x_next)

    while True:
        x = mean + np.sqrt(v) * rng.standard_normal(d)
        accept = 1.0
        for _ in range(rng.poisson(2 * B)):     # 0회면 accept = 1
            theta = 2 * np.pi / 3 * (1 - rng.uniform())
            a = (1 + 2 * np.cos(theta)) / 3
            b = 2 / np.sqrt(3) * np.sin(theta)
            da = 4 * np.pi / 9 * np.sin(theta)                    # da/dr
            db = -4 * np.pi / (3 * np.sqrt(3)) * np.cos(theta)    # db/dr

            x_hat = mean + np.sqrt(v / 2) * rng.standard_normal(d)
            z = np.sqrt(v / 2) * rng.standard_normal(d)
            path = a * x + (1 - a) * x_hat + b * z
            velocity = da * (x - x_hat) + db * z

            den = path + sigma2_k * score_k(path)                 # D_k(path)
            W = np.dot(velocity, den - den_next) / sigma2_k
            accept *= (B + np.clip(W, -B, B)) / (2 * B)
        if rng.uniform() < accept:
            return x
```

전체 샘플러(Algorithm 2)는 $X_K\sim\widehat p_K$에서 시작해 $k=K-1,\dots,1$ 순서로 이 함수를 호출하고 $X_1$을 출력한다. 구현에서 틀리기 쉬운 지점은 다음과 같다.

- **난수의 재사용 범위**: 한 반복 안의 $W_j$들은 같은 $x$를 공유하지만 $(r,z,\widehat x)$는 $j$마다 새로 뽑아야 한다. 이를 공유하면 조건부 독립이 깨져 수락 확률이 $e^{w(x)-B}$가 되지 않는다.
- **절단 위치**: 절단은 개별 $W_j$에 적용한다. 여러 표본을 평균한 뒤 자르면 분석 대상과 다른 추정량이 된다.
- **제안 분산**: $\eta_k$가 아니라 $v_k$를 쓴다. $W$를 그대로 둔 채 제안 분산만 $\eta_k$로 바꾸면 이차항이 맞지 않아 목표 커널이 달라진다.
- **$z$의 분산**: 부록 F.1의 표기 정의에는 $z$의 분산이 $\bar\eta$로 적혀 있으나, 4.2절의 알고리즘과 식 (15)에 맞는 값은 $\tfrac12\bar\eta$이다.
- **거부 후 처리**: 거부되면 $x$와 $J$를 모두 다시 뽑는다. 스코어 호출 횟수가 표본마다 달라지므로 실행 시간도 확률적이다.

## 내재 차원 d⋆가 정하는 스텝 수

보장에 등장하는 차원은 임베딩 차원 $d$가 아니라 데이터의 내재 차원(intrinsic dimension)이다. $N(p;r)$을 분포 $p$의 지지집합을 반지름 $r$의 공으로 덮는 데 필요한 개수라 하면

$$
\dim_{\sigma^2}(p):=1\vee\inf_{r\ge0}\Big(\log N(p;r)+\frac{r^2}{\sigma^2}\Big)\wedge d,
\qquad d_\star:=\dim_{\sigma_0^2/\alpha_0^2}(p_{\mathrm{data}})
$$

이다. 첫 항은 지지집합을 구분하는 데 드는 복잡도이고, 둘째 항은 노이즈 규모에 비해 덮개가 거친 정도에 대한 벌점이다. 콤팩트한 $k$차원 다양체 위의 데이터는 $d_\star=\widetilde O(k)$, 지지집합이 $N$개의 점이면 $d_\star\le\log N$, 반지름 $R$의 공 안에 있으면 $d_\star\le\alpha_0^2R^2/\sigma_0^2$이다. 어떤 경우에도 $d_\star\le d$이다.

Theorem 4.3은 $\delta\in(0,\tfrac12]$, $B=\Theta(1)$이고 모든 $k$에서 이웃 스텝 조건 $\alpha_k^2\eta_k\ll\eta_{k+1}$과

$$
\frac{\sigma_k^2}{\eta_k}\gg d_\star\log(1/\delta)+\log^2(1/\delta)
\tag{16}
$$

이 성립하면 다음 상한을 보장한다.

$$
D_{\mathrm{KL}}(p_1\parallel\widehat p_1)\lesssim D_{\mathrm{KL}}(p_K\parallel\widehat p_K)+K\delta+\sum_{k=1}^{K}\eta_k\,\varepsilon_{k,\mathrm{score}}^2
$$

우변은 차례로 초기 분포의 오차, 스텝마다 쌓이는 절단 오차, $\varepsilon_{k,\mathrm{score}}^2=\mathbb E_{X_k\sim p_k}\lVert\mathsf s_k(X_k)-\nabla\log p_k(X_k)\rVert^2$로 잰 스코어 오차다. 증명은 KL의 연쇄법칙으로 전체 오차를 스텝별 오차의 합으로 나눈 뒤, 각 스텝을 절단 오차와 스코어 오차로 분리한다. 이때 $k$번째 스텝의 상한에는 $\varepsilon_{k,\mathrm{score}}^2$뿐 아니라 $\varepsilon_{k+1,\mathrm{score}}^2$도 $\eta_k$ 규모의 계수로 나온다(Proposition F.2). 이웃 스텝 조건은 이 항을 합의 $\eta_{k+1}\varepsilon_{k+1,\mathrm{score}}^2$에 흡수하는 역할로 해석할 수 있으며, 그 목적에는 두 값이 상수배 안에서 비교되면 충분하다.

식 (16)에 $d_\star$가 나오는 이유는 $W$의 크기로 설명된다. 사후 평균은 이웃한 스텝 사이에서 로그 인자를 제외하고 높은 확률로 $\sigma_k\sqrt{d_\star}$ 규모 이상 움직이지 않는다. $W$는 이 변화량을 $\sigma_k^2$로 나누고 표준편차가 $\sqrt{\eta_k}$ 규모인 독립 가우시안과 내적한 값이므로, 크기가 $\sqrt{\eta_kd_\star/\sigma_k^2}$ 규모다. $\sigma_k^2/\eta_k$를 식 (16)만큼 크게 잡으면 $W$가 $B$를 넘을 확률이 $\delta$ 수준으로 떨어진다.

분산 보존(variance-preserving) 설정에서 $\eta_k\le\sigma_k^2/G$는 $\sigma_k^2/(1-\sigma_k^2)$를 한 스텝에 $(1+1/G)$배까지 키울 수 있다는 조건과 같다. 여기서 $G$는 $(d_\star+\log(K/\delta))\log(K/\delta)$의 상수배다. 노이즈 대 신호 비가 기하급수적으로 증가하므로 $\sigma_0^2$에서 거의 순수한 노이즈까지 가는 데 $G$에 로그를 곱한 만큼의 스텝이면 된다. $\eta_k=\sigma_k^2/G$로 두고 $\sigma_{k+1}^2=\alpha_k^2(\sigma_k^2+\eta_k)$를 대입하면 $\alpha_k^2\eta_k/\eta_{k+1}=(1+1/G)^{-1}$로 1에 가깝다. 앞의 이웃 스텝 조건을 엄격한 $\ll$보다 상수배 비교로 읽는 편이 이 스케줄과 맞는다고 해석할 수 있다. Corollary 4.4는 $\kappa:=\mathsf M_2^2/\sigma_0^2+1$에 대해

$$
K\le O\big((d_\star+\log(\kappa/\delta))\log^2(d_\star\kappa/\delta)\big)
$$

인 스케줄이 존재하고, 확률 $1-\delta$ 이상으로 총질의 수도 $O(K)$임을 보인다.

$p_1$은 조기 종료(early stopping)된 분포이므로 원래 데이터 분포와의 거리는 따로 더해야 한다. $W_2^2(p_{\mathrm{data}},p_1)\le(1-\alpha_0)^2\,\mathbb E\lVert X_0\rVert^2+\sigma_0^2d$에서 $\sigma_0^2\asymp\delta^2/(d+\mathsf M_2^2)$로 잡으면 이 항이 $\delta^2$ 이하가 된다. 최종 보장은 약수렴을 재는 유계 립시츠 거리(bounded Lipschitz metric) $D_{\mathrm{BL}}$로 주어진다.

$$
D_{\mathrm{BL}}(p_{\mathrm{data}},\widehat p_1)^2\lesssim\delta^2+\sum_{k=1}^K\eta_k\varepsilon_{k,\mathrm{score}}^2,
\qquad
\text{복잡도 } d_\star\cdot\log^3\Big(\frac{d+\mathsf M_2^2}{\delta^2}\Big)
$$

$p_{\mathrm{data}}$까지의 KL 보장을 원하면 데이터가 로그-매끄럽다는 가정이 추가로 필요하다. 매끄러움 상수가 $L$일 때 마지막에 DDPM 스텝을 한 번 더하면 복잡도는 $d\cdot\log^3((d+L+\mathsf M_2^2)/\delta^2)$이고, 이 경우 $d_\star=d$이다.

Gatmiry et al. (2026)의 $(R/\sigma)^2$은 $d_\star$의 상한이므로 이 결과가 그 설정을 포함한다. 로그의 지수는 이 논문이 $\log^3$, 동시 연구가 $\log^2$으로 이 논문이 더 크다. 대신 스코어 오차의 준지수 꼬리나 추정 스코어의 립시츠 연속성을 요구하지 않는다.

## ∇m_τ의 프로베니우스 노름이 스텝 크기를 제한하는 이유

사후 평균이 매끄럽게 변하면 식 (16)보다 큰 스텝을 쓸 수 있다. $q_\tau:=p_{\mathrm{data}}\ast\mathsf N(0,\tau\mathbf I)$, $m_\tau(y):=\mathbb E[Y_0\mid Y_\tau=y]$라 두면 $\nabla m_\tau(y)=\tfrac1\tau\mathrm{Cov}(Y_0\mid Y_\tau=y)$이다. 논문은 모든 점에서의 립시츠 상한 대신 높은 확률로 성립하는 상한을 가정한다. $\tau\ge\sigma_0^2$에서

$$
\mathbb P_{Y_\tau\sim q_\tau}\big(\lVert\nabla m_\tau(Y_\tau)\rVert_{\mathrm F}>L_{\mathrm F,\delta}\big)\le\frac{\delta}{d_\star^5}
\tag{18}
$$

이고, 참 스코어로 DDPM을 한 스텝 실행한 분포에서도 같은 상한이 성립한다고 두면(Assumption 4.8) 스텝 조건이 다음으로 바뀐다(Theorem 4.9).

$$
\frac{\sigma_k^2}{\eta_k}\gg L_{\mathrm F,\delta}\log(d_\star/\delta)+\log^2(1/\delta)
\tag{20}
$$

복잡도는 $L_{\mathrm F,\delta}\cdot\log^3((d+\mathsf M_2^2)/\delta^2)$이다. $W$의 크기로 보면 차이가 분명하다. 매끄러움이 있으면 사후 평균의 변화량이 $\sigma_k\sqrt{d_\star}$ 대신 로그 인자를 제외하고 $L_{\mathrm F}\sqrt{\eta_k}$ 규모로 묶인다. 따라서 $W$는 $L_{\mathrm F}\eta_k/\sigma_k^2$ 규모이고, 이를 상수 이하로 만드는 조건이 식 (20)의 주항이다.

연산자 노름 상한 $L_{\mathrm{op},\delta}$만 알아도 $\lVert A\rVert_{\mathrm F}^2\le\lVert A\rVert_{\mathrm{op}}\mathrm{tr}(A)$와 사후 공분산의 대각합 상한을 결합해 다음을 얻는다(Proposition 4.7).

$$
L_{\mathrm F,\delta}\le C\sqrt{L_{\mathrm{op},\delta/2}\,(d_\star+\log(1/\delta))}
$$

$L_{\mathrm{op},\delta}=O(d_\star+\log(1/\delta))$는 추가 가정 없이 성립하므로 $L_{\mathrm F}$는 최악의 경우에도 $\widetilde O(d_\star)$이고, 앞 절의 결과가 복원된다. 데이터가 로그-오목이면 $L_{\mathrm{op},\delta}\equiv1$, $H$개의 가우시안 혼합이면 $L_{\mathrm{op},\delta}\le O(\log(H)\log(d/\delta))$이다(Jiao et al., 2025). Assumption 4.8까지 연산자 노름 조건으로 대체하는 비용을 포함하면 복잡도는 로그 인자를 제외하고 $\min\{\sqrt{dL_{\mathrm{op}}},\ d_\star^{2/3}L_{\mathrm{op}}^{1/3}\}$이다(Proposition 4.10).

프로베니우스 노름은 분석의 편의로만 등장하는 양이 아니다. 부록 E.5는 역방향 커널을 가우시안 하나로 근사할 때의 KL 오차를 분해하여, 평균을 어떻게 골라도 제거할 수 없는 항이 $\nabla m_\tau$로 결정됨을 보인다. 사전 지식 없이 쓸 수 있는 분산 $v_k$를 선택했을 때 이 항은 상수배를 제외하고 다음과 같다.

$$
\int_{\sigma_k^2}^{\sigma_{k+1}^2}\frac{\tau-\sigma_k^2}{\tau\,\sigma_k^2}\ \mathbb E\lVert\nabla m_\tau(Y_\tau)\rVert_{\mathrm F}^2\,d\tau
\ \le\ \frac{\eta_k^2}{2\sigma_k^4}\max_{\tau\in[\sigma_k^2,\sigma_{k+1}^2]}\mathbb E\lVert\nabla m_\tau(Y_\tau)\rVert_{\mathrm F}^2
$$

부등식은 $\tau\ge\sigma_k^2$와 $\sigma_{k+1}^2-\sigma_k^2=\eta_k$를 대입한 결과다. 논문에 따르면 가우시안 제안을 쓰는 거부 샘플링이 성공하려면 적어도 목표와 제안 사이의 KL이 $O(1)$로 묶여야 한다. 우변이 $O(1)$이 되는 조건은 $\sigma_k^2/\eta_k$가 프로베니우스 노름 규모 이상이라는 것이어서 식 (20)의 주항과 맞는다.

## 근접 샘플러의 RGO 단계를 FORS로 풀기

밀도가 $\mu\propto e^{-f}$인 분포에는 근접 샘플러(proximal sampler)를 쓴다. $Y_n\sim\mathsf N(X_n,\eta\mathbf I)$를 뽑고, 이어서 제한된 가우시안 오라클(restricted Gaussian oracle, RGO)

$$
\mathrm{RGO}_{f,\eta,y}(x)\propto_x\exp\Big(-f(x)-\frac1{2\eta}\lVert y-x\rVert^2\Big)
$$

에서 $X_{n+1}$을 뽑는 깁스 샘플러다. RGO는 식 (7)의 가우시안 기울임이므로 Theorem 3.3의 FORS로 실행할 수 있고, 거부 샘플링이나 메트로폴리스-헤이스팅스에 필요했던 $f$의 평가가 사라진다.

아래 표의 LSI와 PI는 각각 로그-소볼레프 부등식(log-Sobolev inequality)과 푸앵카레 부등식(Poincaré inequality)이다. $\mu_0$는 초기 분포, $\widehat\mu$는 출력 분포이며 $\chi^2:=D_{\chi^2}(\mu_0\parallel\mu)$, $R:=\log(1+\chi^2)$이다.

| $f$의 조건 | $\mu$의 조건 | 보장 | 기대 질의 수 |
|---|---|---|---|
| 매끄러움 ($s=1$) | LSI, $\kappa:=C_{\mathrm{LSI}}\beta_1$ | $D_{\chi^2}(\widehat\mu\parallel\mu)\le\varepsilon^2$ | $\widetilde O(\kappa(d^{1/2}\log^{3/2}(R/\varepsilon^2)+\log^2(R/\varepsilon^2)))$ |
| 매끄러움 ($s=1$) | PI, $\kappa:=C_{\mathrm{PI}}\beta_1$ | $D_{\chi^2}(\widehat\mu\parallel\mu)\le\varepsilon^2$ | $\widetilde O(\kappa(d^{1/2}\log^{1/2}(1/\varepsilon)+\log(1/\varepsilon))\log(\chi^2/\varepsilon^2))$ |
| 매끄러움 ($s=1$) | 로그-오목 | $D_{\mathrm{KL}}(\widehat\mu\parallel\mu)\le\varepsilon^2$ | $\widetilde O(\beta_1d^{1/2}W_2^2(\mu_0,\mu)/\varepsilon^2)$ |
| 립시츠 ($s=0$) | PI | $D_{\chi^2}(\widehat\mu\parallel\mu)\le\varepsilon^2$ | $\widetilde O(C_{\mathrm{PI}}\beta_0^2\log(1/\varepsilon)\log(\chi^2/\varepsilon^2))$ |
| 립시츠 ($s=0$) | 로그-오목 | $D_{\mathrm{KL}}(\widehat\mu\parallel\mu)\le\varepsilon^2$ | $\widetilde O(\beta_0^2W_2^2(\mu_0,\mu)/\varepsilon^2)$ |

로그-오목성만 직접 사용한 두 행은 $1/\varepsilon^2$에 비례하므로 고정확도 결과가 아니다. 일반 로그-오목 분포의 고정확도 보장은 PI 행을 거쳐 나온다. Klartag (2023)의 결과에서 따라 나오는 로그-오목 분포의 상한 $C_{\mathrm{PI}}(\mu)\le O(\log d)\cdot\lVert\mathbb E_\mu[XX^\top]\rVert_{\mathrm{op}}$를 대입하면 되며, 이때 복잡도는 초기 분포의 $\log\chi^2$에 의존한다.

그래디언트 정보만으로 고정확도를 얻은 선행 사례로는 Lu and Wang (2022)의 지그재그 샘플러(zigzag sampler)가 있다. 강한 로그-오목성과 웜 스타트(warm start) 아래에서 $f$의 편미분을 $\widetilde O(\kappa^2d^{3/2}\log^{5/2}(1/\delta))$번 평가하는 결과로, 질의 단위가 그래디언트 전체가 아닌 편미분이라는 점에 주의해서 비교해야 한다.

표의 질의 수는 1차 질의와 함께 $f$의 근접 오라클을 쓸 수 있다고 가정한다. $f$가 $\beta$-매끄럽고 스텝이 $1/(2\beta)$ 이하이면 근접점 계산은 볼록 최적화 문제가 된다. 논문은 이때의 근사 오차 분석을 직접 전개하지 않고 Altschuler and Chewi (2024)의 방식으로 처리할 수 있다고 설명한다.

## 스코어 오차의 바닥과 정해지지 않은 상수들

$\delta$에 대한 지수적 개선은 샘플러가 만드는 오차에만 적용된다. $\sum_k\eta_k\varepsilon_{k,\mathrm{score}}^2$는 스텝을 늘려도 사라지지 않으므로, 전체 오차를 $\delta$까지 낮추려면 스코어 추정도 $L_2$에서 $\widetilde O(\delta)$ 수준으로 정확해야 한다. 스코어 오차가 지배적인 모델에서는 이 샘플러로 바꾸어도 품질 차이가 작을 수 있다.

논문은 스스로를 이론 중심의 연구로 규정하고 구현과 실험 평가를 후속 과제로 남겼다. 실제 모델에 적용할 때 정리만으로 정해지지 않는 부분은 다음과 같다.

- **스텝 수와 $B$**: 조건은 $\gg$와 $\Theta(1)$로 표현되어 구체적인 상수를 주지 않는다. $d_\star\log^3$이라는 형태만으로는 실제 스코어 호출 횟수를 계산하거나 기존 샘플러와 비교할 수 없다.
- **스케줄에 필요한 정보**: 식 (16)과 (20)의 스텝 크기는 $d_\star$나 $L_{\mathrm F,\delta}$에 의존한다. 이 값의 상한을 모르면 $d$를 넣는 보수적 스케줄을 써야 하고, 저차원 구조의 이점도 줄어든다고 해석할 수 있다.
- **스텝당 비용의 변동**: DDPM은 스텝마다 스코어를 한 번 평가하지만 FORS는 평가 횟수가 확률변수다. 총합은 높은 확률로 $O(K)$이지만, 배치로 실행하면 표본마다 수락 시점이 달라 별도의 처리가 필요하다.
- **보장의 대상**: 최소 가정에서의 KL 보장은 조기 종료 분포 $p_1$에 대한 것이고, $p_{\mathrm{data}}$까지의 거리는 더 약한 $D_{\mathrm{BL}}$로 잰다.

FORS는 밀도 없이도 거부 샘플링의 보정 효과를 얻을 수 있고, 여기에 필요한 재료가 이미 학습된 스코어와 보조 난수뿐임을 보여 준다. 기존 스코어 매칭 목적함수를 바꾸지 않으므로 학습된 모델에 그대로 시험할 수 있는 구조지만, 유한한 스텝 수에서의 실질적인 이득은 이 논문에서 검증하지 않았다.
