---
title: "The Spacetime of Diffusion Models: An Information Geometry Perspective"
seo_title: "확산 모델의 시공간 논문 리뷰: 정보기하로 본 잠재 공간"
date: 2026-12-27 10:00:00 +0900
permalink: /posts/spacetime-of-diffusion-models-an-information-geo/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, information-geometry, fisher-rao, geodesic, transition-path-sampling]
description: "PF-ODE로 당겨온 측지선이 데이터 공간에서 직선이 됨을 증명하고, 노이즈 상태와 시간을 묶은 시공간의 Fisher–Rao 계량으로 이미지 편집 거리와 분자 전이 경로를 구하는 ICLR 2026 논문을 정리한다."
related: [score-sde, understanding-the-latent-space-of-diffusion-mode, analyzing-and-improving-the-training-dynamics-of, riemannian-score-based-generative-modelling]
paper:
  authors: "Rafał Karczewski, Markus Heinonen, Alison Pouplin, Søren Hauberg, Vikas Garg"
  venue: "ICLR 2026"
  presentation: "Oral"
  institutions: ["Aalto University", "Technical University of Denmark", "YaiYai Ltd"]
  arxiv: "https://arxiv.org/abs/2505.17517"
  code: "https://github.com/rafalkarczewski/spacetime-geometry"
---

확산 모델의 노이즈 공간에서 두 데이터를 잇는 최단 경로를 구하려면 먼저 거리를 재는 계량(metric)을 정해야 한다. 이 논문은 결정론적 PF-ODE 디코더로 유클리드 계량을 당겨오면 모든 측지선(geodesic)이 데이터 공간의 직선으로 디코딩됨을 증명한다. 대안은 노이즈 상태와 시간을 묶은 좌표 $z=(x_t,t)$ 위에서 디노이징 분포 $p(x_0\mid x_t)$의 변화를 재는 Fisher–Rao 계량이다. 이 분포족은 지수족(exponential family)이어서 역방향 SDE를 시뮬레이션하지 않고도 곡선의 에너지를 추정할 수 있다. 논문은 이 성질을 이미지 간 편집 거리와 분자 전이 경로 샘플링에 적용한다.

![시공간에서 디노이징 분포 사이를 잇는 측지선](/assets/img/posts/spacetime-of-diffusion-models-an-information-geo/figure1.png){: w="700" }
_그림 1. 1차원 가우시안 혼합 데이터의 예. 오른쪽은 시공간의 측지선이고, 왼쪽은 그 경로를 따라 변하는 디노이징 분포다. 시공간의 한 점은 디노이징 분포 하나에 대응한다._

## PF-ODE로 당겨온 측지선은 데이터 공간에서 직선이 된다

데이터 $x_0\in\mathbb R^D$에 노이즈를 더하는 전진 과정은 다음과 같다.

$$
p(x_t\mid x_0)=\mathcal N(x_t\mid \alpha_t x_0,\ \sigma_t^2 I) \tag{1}
$$

$\alpha_t$는 신호의 크기, $\sigma_t$는 노이즈의 크기이고, 신호 대 잡음비는 $\mathrm{SNR}(t)=\alpha_t^2/\sigma_t^2$이다. 이 과정을 되돌리는 디코더는 두 가지다. PF-ODE([Song et al., 2021](/posts/score-sde/))는 $x_T$를 하나의 $x_0(x_T)$로 보내는 결정론적 사상이고, 역방향 SDE는 $x_t$마다 분포 $p(x_0\mid x_t)$를 준다.

잠재공간에 계량 $\mathbf G$를 주면 곡선 $\gamma:[0,1]\to\mathcal Z$의 길이와 에너지가 정해진다.

$$
\ell(\gamma)=\int_0^1\sqrt{\dot\gamma_s^{\top}\mathbf G(\gamma_s)\dot\gamma_s}\,ds,
\qquad
\mathcal E(\gamma)=\frac12\int_0^1\dot\gamma_s^{\top}\mathbf G(\gamma_s)\dot\gamma_s\,ds
$$

양 끝점을 고정하고 이 값을 최소화한 곡선이 측지선이다. 생성모델에서 흔한 선택은 디코더의 야코비안으로 데이터 공간의 유클리드 계량을 당겨오는 풀백(pullback) 계량이다.

$$
\mathbf G_{\mathrm{PB}}(x_T)=\left(\frac{\partial x_0}{\partial x_T}\right)^{\top}\left(\frac{\partial x_0}{\partial x_T}\right)\in\mathbb R^{D\times D} \tag{5}
$$

이 계량을 에너지에 넣고 연쇄법칙을 적용하면 야코비안과 $\dot\gamma_s$가 합쳐져 디코딩된 곡선의 속도만 남는다.

$$
\mathcal E_{\mathrm{PB}}(\gamma)=\frac12\int_0^1\left\lVert\frac{d}{ds}x_0(\gamma_s)\right\rVert^2ds \tag{9}
$$

잠재공간의 곡선을 평가하는 값이 데이터 공간의 유클리드 에너지로 바뀐 것이다. 그 최소는 두 끝점 $x^a, x^b$를 잇는 등속 직선이다. PF-ODE는 전단사이므로 직선 위의 모든 점에 잠재공간의 원상이 있고, 그 원상을 이은 곡선이 풀백 측지선이 된다. 최소 에너지는 $\frac12\lVert x^a-x^b\rVert^2$이다.

부록의 Proposition B.1은 길이에 대해 같은 논법을 쓴다. 속도 노름의 적분은 적분의 노름보다 작을 수 없으므로 모든 곡선의 길이는 $\lVert x^b-x^a\rVert$ 이상이고, 직선의 원상이 이 하한에 도달한다.

증명이 의존하는 가정은 디코더의 전단사성이다. VAE처럼 잠재 차원이 데이터 차원보다 낮으면 디코더의 상은 저차원 부분다양체이고, 두 점을 잇는 직선은 일반적으로 그 상을 벗어난다. 이때는 직선의 원상을 만들 수 없어 측지선이 휘어진 경로로 디코딩될 수 있다. 확산 모델은 $\dim(\mathcal Z)=\dim(\mathcal X)$라서 데이터가 저차원 다양체 위에 있더라도 풀백 계량에는 그 구조가 드러나지 않는다. 논문은 중간 시점의 $x_t$를 잠재 변수로 잡아도 같은 문제가 생긴다고 밝힌다.

![노이즈 공간에서 휘고 데이터 공간에서 직선이 되는 풀백 측지선](/assets/img/posts/spacetime-of-diffusion-models-an-information-geo/figure2.png){: w="700" }
_그림 2. 풀백 측지선은 노이즈 공간에서는 휘지만 디코딩하면 직선이 된다. 데이터 다양체의 굽은 모양은 경로에 반영되지 않는다._

## 종단 노이즈 x_T에서는 Fisher–Rao 계량도 사라진다

확률적 디코더를 쓰면 잠재점 하나가 분포 하나에 대응하므로, 분포가 얼마나 달라지는지로 거리를 잴 수 있다. Fisher–Rao 계량은 로그 밀도 기울기의 외적을 평균한 값이다.

$$
\mathbf G_{\mathrm{IG}}(x_T)=\mathbb E_{x_0\sim p(x_0\mid x_T)}\!\left[\nabla_{x_T}\log p(x_0\mid x_T)\,\nabla_{x_T}\log p(x_0\mid x_T)^{\top}\right] \tag{7}
$$

$x_T$를 $dx_T$만큼 움직였을 때 두 디노이징 분포의 KL 발산은 2차 근사로 $\frac12dx_T^{\top}\mathbf G_{\mathrm{IG}}dx_T$가 된다. 풀백 계량이 디코딩된 점의 이동량을 재는 자리에서 Fisher–Rao 계량은 분포 전체의 변화량을 잰다.

그런데 $x_T$를 잠재 변수로 고르면 이 계량도 붕괴한다. 확산 모델은 종단 시점에서 초기 데이터를 거의 기억하지 않는다(memoryless).

$$
p(x_T\mid x_0)\approx p_T(x_T)\quad\Longrightarrow\quad p(x_0\mid x_T)\approx q(x_0) \tag{11}
$$

베이즈 정리의 $p(x_T\mid x_0)/p_T(x_T)$가 1에 가까워지므로 사후분포는 데이터 분포 $q$로 돌아간다. 어느 $x_T$를 골라도 디노이징 분포가 거의 같으니 $\mathbf G_{\mathrm{IG}}\approx0$이고, 노이즈 벡터들은 서로 구별되지 않는다.

$t<T$인 시점 하나를 고정하면 붕괴는 피할 수 있지만 그 시점을 임의로 정해야 한다. 논문은 모든 노이즈 수준을 함께 좌표로 삼는다.

$$
z=(x_t,t)\in\mathbb R^D\times(0,T] \tag{12}
$$

이 $(D+1)$차원 공간이 잠재 시공간(latent spacetime)이다. 시간 축이 들어오면 경로가 노이즈 수준을 오르내릴 수 있다. 깨끗한 데이터 $x$는 디노이징 분포가 디랙 델타 $\delta_x$인 점 $(x,0)$에 대응하므로, 두 데이터를 잇는 경로가 중간의 노이즈 상태를 통과하는 구성이 가능해진다.

## SNR이 두 번째 자연모수가 되는 디노이징 지수족

정보기하에서 이산화된 곡선의 에너지는 보통 인접한 두 분포의 KL 발산을 더해 근사한다. 다항분포나 가우시안이면 KL을 닫힌 형태로 구할 수 있지만 $p(x_0\mid x_t)$는 그렇지 않다. 논문은 이 분포족이 지수족임을 보여 KL을 직접 계산하는 일을 피한다.

식 (1)의 지수에 있는 $\lVert x_t-\alpha_tx_0\rVert^2$을 전개하면 $x_0$이 들어가는 항은 내적 $x_t^{\top}x_0$과 제곱노름 $\lVert x_0\rVert^2$뿐이다. 이것을 베이즈 정리에 넣으면 다음을 얻는다.

$$
p(x_0\mid x_t)=q(x_0)\exp\!\left(\frac{\alpha_t}{\sigma_t^2}x_t^{\top}x_0-\frac{\alpha_t^2}{2\sigma_t^2}\lVert x_0\rVert^2-\psi(x_t,t)\right)
$$

$\psi$는 $x_0$에 의존하지 않는 나머지를 모은 로그 분배함수로, $\log p_t(x_t)$를 포함한다. 충분통계량은 $T(x_0)=(x_0,\lVert x_0\rVert^2)$이고 자연모수 $\eta$와 기댓값 모수 $\mu$는 다음과 같다.

$$
\eta(x_t,t)=\left(\frac{\alpha_t}{\sigma_t^2}x_t,\ -\frac{\alpha_t^2}{2\sigma_t^2}\right),
\qquad
\mu(x_t,t)=\left(\mathbb E[x_0\mid x_t],\ \mathbb E[\lVert x_0\rVert^2\mid x_t]\right) \tag{15}
$$

둘 다 $\mathbb R^{D+1}$에 있다. 데이터 분포 $q$는 기저측도(base measure) 자리에 그대로 들어가므로 가우시안이라는 가정이 필요 없고 밀도만 존재하면 된다. 가우시안이어야 하는 쪽은 전진 과정이다. $x_0$에 대한 의존성이 1차항과 제곱노름으로 끝나는 것이 가우시안 노이즈 덕분이기 때문이다. $\eta$의 두 번째 성분은 $-\frac12\mathrm{SNR}(t)$이며, 시간이 분포족의 모수로 들어오는 통로가 된다.

지수족에서는 Fisher–Rao 계량이 두 야코비안의 곱으로 정리된다.

$$
\mathbf G_{\mathrm{IG}}(z)=\left(\frac{\partial\eta(z)}{\partial z}\right)^{\top}\left(\frac{\partial\mu(z)}{\partial z}\right) \tag{32}
$$

증명은 로그 밀도 기울기의 평균이 0이라는 사실에서 시작한다. 여기서 $\nabla_z\psi=(\partial\eta/\partial z)^{\top}\mu$가 나온다. Fisher 정보를 로그 밀도의 음의 헤세 행렬 평균으로 쓰면 $\psi$의 2계 미분에서 $\eta$의 2계 미분과 $\mu$를 곱한 항을 뺀 형태가 된다. 앞의 관계식을 한 번 더 미분해 대입하면 $\eta$의 2계 미분 항이 소거되고 식 (32)만 남는다. 계산하기 어려운 $\psi$가 계량에서 사라진다는 점이 이 정리의 쓸모다.

계량의 모양은 시간을 고정하면 구체적으로 보인다. 식 (32)에 식 (15)와 Tweedie 공식 $\mathbb E[x_0\mid x_t]=(x_t+\sigma_t^2\nabla\log p_t(x_t))/\alpha_t$를 넣고 $x_t$로만 미분하면, 보충 유도로 다음과 같은 공간 방향 블록을 얻는다.

$$
\mathbf G_{xx}(x_t,t)=\frac{1}{\sigma_t^2}I+\nabla^2_{x_t}\log p_t(x_t)
$$

종단에서 $p_T\approx\mathcal N(0,\sigma_T^2I)$이고 헤세 행렬도 이 가우시안을 따른다고 보면 둘째 항이 $-I/\sigma_T^2$가 되어 첫째 항을 상쇄한다. 앞에서 본 붕괴가 같은 식에서 다시 나온다. 반대로 헤세 행렬이 유한한 채 $\sigma_t\to0$이면 첫째 항이 발산한다. 깨끗한 데이터 근처에서 거리가 폭증하는 수치 문제의 출처도 이 항으로 볼 수 있다.

## 점마다 JVP 한 번으로 구하는 곡선 에너지

식 (32)를 에너지에 대입하고 곡선을 $N$개의 점 $z_0,\dots,z_{N-1}$로 균등하게 나누면 유한차분만 남는다.

$$
\mathcal E(\gamma)\approx\frac{N-1}{2}\sum_{n=0}^{N-2}\bigl(\eta(z_{n+1})-\eta(z_n)\bigr)^{\top}\bigl(\mu(z_{n+1})-\mu(z_n)\bigr) \tag{14}
$$

부록의 Lemma D.2에 따르면 지수족에서 $\frac12(\eta(z_1)-\eta(z_2))^{\top}(\mu(z_1)-\mu(z_2))$는 두 분포의 대칭 KL 발산과 정확히 같다. 따라서 식 (14)는 인접한 점 사이의 대칭 KL을 더해 $(N-1)$을 곱한 값이다. 시간이 변하지 않는 구간에서는 $\eta$의 두 번째 성분 차이가 0이라 평균 $\mathbb E[x_0\mid x_t]$의 변화만 기여하고, 노이즈 수준을 바꾸는 구간에서는 SNR 변화와 2차 모멘트 변화의 곱이 더해진다.

$\eta$는 노이즈 스케줄에서 바로 계산되고, $\mu$는 디노이저 $\hat x_0(x_t)\approx\mathbb E[x_0\mid x_t]$로 추정한다.

$$
\mathbb E[\lVert x_0\rVert^2\mid x_t]\approx\lVert\hat x_0(x_t)\rVert^2+\frac{\sigma_t^2}{\alpha_t}\operatorname{div}_{x_t}\hat x_0(x_t) \tag{16}
$$

2차 모멘트는 평균의 제곱노름과 사후 공분산의 대각합을 더한 값이다. 발산 항이 그 대각합에 해당하며, 디노이징 분포가 얼마나 퍼져 있는지를 담는다. $D\times D$ 야코비안을 모두 만들지 않고 Hutchinson 추정으로 $\varepsilon^{\top}(\partial\hat x_0/\partial x_t)\varepsilon$을 계산하면 야코비안-벡터 곱(JVP) 한 번에 $\hat x_0$과 발산 추정치를 함께 얻는다. 곡선 하나의 에너지 평가에는 JVP가 $N$번 들고, 역방향 SDE 샘플은 필요 없다.

다음 JAX 코드는 부록의 Listing 1에 나온 $\mu$ 추정을 바탕으로 식 (14)까지 이어 쓴 해설용 스케치다.

```python
import jax
import jax.numpy as jnp
import jax.random as jr

# sigma_and_alpha(t): 노이즈 스케줄, denoiser(x, t, key): 학습된 디노이저

def natural_param(x, t):
    sigma, alpha = sigma_and_alpha(t)
    return alpha / sigma**2 * x, -alpha**2 / (2 * sigma**2)      # (D,), 스칼라

def expectation_param(x, t, key):
    model_key, eps_key = jr.split(key, 2)
    eps = jr.rademacher(eps_key, (x.size,), dtype=jnp.float32)   # (D,)
    x0_hat, jvp_eps = jax.jvp(
        lambda x_: denoiser(x_, t, model_key), (x,), (eps,)
    )
    sigma, alpha = sigma_and_alpha(t)
    div = jnp.sum(jvp_eps * eps)
    second_moment = sigma**2 / alpha * div + jnp.sum(x0_hat**2)
    return x0_hat, second_moment            # natural_param과 같은 (공간, 시간) 순서

def segment_terms(eta_x, eta_t, mu_x, mu_t):
    # eta_x, mu_x: (N, D)   eta_t, mu_t: (N,)
    space = jnp.sum((eta_x[1:] - eta_x[:-1]) * (mu_x[1:] - mu_x[:-1]), axis=-1)
    time = (eta_t[1:] - eta_t[:-1]) * (mu_t[1:] - mu_t[:-1])
    return space + time                     # (N-1,)

def energy(seg):
    return 0.5 * seg.shape[0] * jnp.sum(seg)
```

이 함수들은 곡선의 에너지를 한 번 평가하는 데까지 쓰인다. 측지선을 최적화하고 길이를 재는 바깥 루프는 논문의 Algorithm 3과 4를 따른다.

```text
γ_θ ← γ_θ(0) = (x_a, t_min), γ_θ(1) = (x_b, t_min) 인 3차 스플라인
N_iter번 반복:
    (x_n, t_n) ← γ_θ(n / (N-1)),   n = 0, ..., N-1
    seg ← N개 점의 natural_param, expectation_param으로 구한 segment_terms
    θ ← θ - lr · ∇_θ energy(seg)
최종 γ_θ에서 seg를 다시 구해 길이 ← Σ sqrt(seg)
```

코드로 옮길 때 확인할 지점은 네 가지다.

- **성분 순서.** 논문의 Listing 1은 2차 모멘트를 먼저, 평균을 나중에 반환한다. 식 (15)의 $\eta$는 공간 성분이 먼저이므로 내적하기 전에 순서를 맞춰야 한다. 또 Listing 1은 `pred_fn`으로 정의한 함수를 `jax.jvp`에서 `pred_f`로 부르므로 이름을 고쳐야 실행된다.
- **제곱근 안의 부호.** 정확한 $\mu$라면 각 구간 항은 대칭 KL에 2를 곱한 값이라 음수가 될 수 없다. 디노이저 오차와 Hutchinson 잡음이 섞인 추정치에는 이 보장이 없으므로 길이를 구하기 전에 음수 항이 있는지 확인해야 한다.
- **미분 차수.** JVP $N$번은 에너지를 한 번 평가하는 비용이다. 최적화는 JVP 결과가 들어간 에너지를 $\theta$로 다시 미분하므로 그 위에 역전파 비용이 더해진다.
- **수렴 점검.** 코시–슈바르츠 부등식을 적용하면 이산화된 길이와 에너지는 $\ell^2\le2\mathcal E$를 만족하고, 모든 구간의 기여가 같을 때 등호가 된다. 두 값의 차이가 크면 곡선 위의 점들이 등속으로 배치되지 않은 상태다.

논문의 실험은 끝점의 노이즈 수준과 곡선 표현을 과제마다 다르게 잡았다. PF-ODE와 비교하는 두 실험은 샘플링 궤적의 시작점과 끝점을 고정하므로 양 끝의 노이즈 수준이 서로 다르고, 두 데이터를 잇는 나머지 실험은 양 끝을 같은 노이즈 수준에 둔다.

| 실험 | 끝점의 노이즈 수준 | 곡선과 이산화 | 최적화 (학습률, 스텝) | 소요 시간 |
|---|---|---|---|---|
| 1D 가우시안 혼합, PF-ODE 비교 | $t=1$과 $t_{\min}=0.1$ | 스플라인 10노드, 512점 | AdamW, 0.01, 2000스텝 | 약 10초 (M1 CPU) |
| ImageNet-512, PF-ODE 비교 | $t=80$과 $t_{\min}=0.135$ ($\log\mathrm{SNR}=4$) | 샘플링 궤적의 점을 직접 최적화 | AdamW, 0.0001, 600스텝 | 궤적당 약 2시간 (A100) |
| ImageNet-512 이미지 보간 | 양 끝 모두 $t_{\min}=0.368$ ($\log\mathrm{SNR}=2$) | 스플라인 8노드, 16점 | AdamW, 0.1, 200스텝 | 쌍당 약 6분 (A100) |
| 알라닌 다이펩타이드 | 양 끝 모두 $\log\mathrm{SNR}=4$ | 스플라인 10노드, 128점 | Adam, 0.1, 10000스텝 | 약 4분 (M1 CPU) |

두 데이터를 잇는 실험끼리도 끝점을 만드는 방식은 다르다. Algorithm 3은 데이터 좌표를 그대로 $t_{\min}$에 놓고, 분자 실험이 이 방식을 따른다. 이미지 보간은 VAE 잠재 코드를 PF-ODE로 $t=0$에서 $t_{\min}$까지 인코딩한 $x_{t_{\min}}$을 끝점으로 쓴다. 이미지 모델은 $\alpha_t=1$, $\sigma_t=t$인 잠재 확산 모델 [EDM2](/posts/analyzing-and-improving-the-training-dynamics-of/)이므로 이 실험의 기하는 픽셀이 아니라 VAE 잠재공간 위에서 정의된다.

## PF-ODE 샘플링 궤적과 측지선의 작은 차이

같은 끝점을 두고 PF-ODE 궤적과 시공간 측지선을 비교하면, 1D 가우시안 혼합에서는 노이즈가 큰 초반에 측지선이 덜 휘고 $t$가 작아지면 둘을 구분하기 어렵다. ImageNet-512의 EDM2에서는 지각적 차이가 미미하며, 측지선 쪽에서 정보가 약간 일찍 나타난다.

![1D 가우시안 혼합과 ImageNet-512에서 비교한 PF-ODE 궤적과 측지선](/assets/img/posts/spacetime-of-diffusion-models-an-information-geo/figure3.jpg){: w="800" }
_그림 3. 왼쪽은 1D 가우시안 혼합, 오른쪽은 ImageNet-512 EDM2의 결과다. 1D에서는 노이즈가 큰 구간에서 두 경로가 갈라지고, 이미지에서는 거의 구별되지 않는다._

이미지 결과를 해석할 때는 최적화 설정을 함께 봐야 한다. 측지선은 64스텝 Heun 솔버로 만든 PF-ODE 궤적 자체에서 출발해 학습률 0.0001로 600스텝만 갱신했고, 학습률을 더 키우면 NaN이 발생했다. 두 경로의 유사성에 초기화가 얼마나 기여했는지는 이 비교만으로 분리하기 어렵다. 또 측지선은 양 끝점을 미리 알아야 구할 수 있다. 저자들도 이를 새로운 샘플러로 제시하지 않으며, 샘플링 개선에 쓸 수 있는지는 후속 과제로 남긴다.

## 노이즈를 더했다 빼는 편집 비용, DiffED

두 데이터 $x^a, x^b$ 사이의 Diffusion Edit Distance(DiffED)는 $(x^a,0)$과 $(x^b,0)$을 잇는 시공간 측지선의 길이로 정의된다. 경로는 $x^a$에만 있는 정보를 잊을 만큼 노이즈를 더한 뒤, 노이즈를 걷어내며 $x^b$의 정보를 넣는 편집 과정으로 읽을 수 있다. 길이는 그동안 디노이징 분포가 변한 총량이다. 두 이미지가 덜 비슷할수록 중간 지점의 노이즈가 커진다.

![이미지 쌍 사이의 시공간 측지선](/assets/img/posts/spacetime-of-diffusion-models-an-information-geo/figure4.jpg){: w="800" }
_그림 4. 각 행은 양 끝의 두 이미지를 잇는 측지선이다. 경로는 노이즈가 섞인 중간 상태를 거친 뒤 반대편 이미지로 디노이징된다._

저자들은 ImageNet에서 무작위로 고른 10개 클래스마다 이미지 쌍 20개를 뽑아 기존 지표와의 상관을 쟀다. 인간의 지각적 유사성을 근사하는 LPIPS와의 상관은 약 -7%로 매우 낮았고, 구조적 유사도 지표인 SSIM과의 상관은 53%였다. 저자들은 LPIPS 결과를 두고 지각적 유사성과 기하학적 편집 비용이 서로 다른 의미의 가까움을 재는 것으로 해석한다. 이 수치만 놓고 보면 DiffED를 지각 거리의 대체물로 쓸 근거는 없다.

## 알라닌 다이펩타이드의 두 에너지 최저점을 잇는 경로

전이 경로 샘플링은 분자의 두 저에너지 상태 $x_0^1, x_0^2$를 잇는 그럴듯한 경로를 찾는 문제다. 에너지 함수 $U$를 알고 데이터가 볼츠만 분포 $q(x)\propto\exp(-U(x))$를 따른다면, 디노이징 분포도 다음 에너지를 갖는 볼츠만 분포가 된다.

$$
U(x_0\mid x_t)=U(x_0)+\frac12\mathrm{SNR}(t)\left\lVert x_0-\frac{x_t}{\alpha_t}\right\rVert^2 \tag{60}
$$

둘째 항은 중심이 $x_t/\alpha_t$이고 강성이 $\mathrm{SNR}(t)$인 스프링으로 볼 수 있다. 끝점 근처에서는 SNR이 높아 분자를 저에너지 상태에 묶고, 측지선이 노이즈가 큰 구간을 지날 때는 구속이 느슨해져 원래 에너지 지형의 영향이 커진다.

경로는 측지선 위의 점 $\gamma_n$을 순서대로 옮겨 가며 어닐링 랑주뱅 동역학으로 만든다. 식 (60)을 미분하면 갱신에 필요한 기울기는 $\nabla U(x)+\mathrm{SNR}(t)(x-x_t/\alpha_t)$이고, 각 점에서 다음 갱신을 $K$번 반복한 뒤 $\gamma_{n+1}$로 넘어간다.

$$
x\leftarrow x-\nabla_xU(x\mid\gamma_n)\,dt+\sqrt{2\,dt}\,\varepsilon,\qquad\varepsilon\sim\mathcal N(0,I)
$$

이 절차는 $p(x\mid\gamma_n)$과 $p(x\mid\gamma_{n+1})$이 충분히 가까워 앞 단계의 샘플이 다음 단계의 좋은 초깃값이 된다고 가정한다. 식 (14)가 인접한 분포 사이의 대칭 KL을 합한 값이라는 점에서 에너지를 줄인 곡선이 이 가정에 유리하다고 해석할 수 있지만, 논문이 이 관계를 따로 분석한 것은 아니다. 체인은 $x_0^1$에서 시작하되 $x_0^2$에 정확히 도달하도록 강제되지는 않으며, 마지막 상태는 $x_0^2$ 주변에 집중된 분포를 목표로 한 샘플이다.

![알라닌 다이펩타이드의 에너지 지형과 측지선, 전이 경로 샘플](/assets/img/posts/spacetime-of-diffusion-models-an-information-geo/figure5.jpg){: w="800" }
_그림 5. 왼쪽부터 두 이면각에 대한 에너지 지형, 두 최저점을 잇는 시공간 측지선, 측지선을 따라 생성한 전이 경로다._

실험은 알라닌 다이펩타이드를 두 이면각 $\phi,\psi$로 나타낸 2차원 공간에서 진행됐다. 공개 구현의 에너지 기울기가 불연속성 때문에 불안정해서, 저자들은 에너지를 근사하는 작은 신경망을 따로 학습해 그 기울기를 썼다. 측지선은 128점으로 나누고 점마다 랑주뱅 128스텝을 $dt=0.0004$로 실행했다. 표의 값은 방법마다 경로 1,000개를 생성해 얻은 경로상 최대 에너지(MaxEnergy)의 평균과 에너지 함수 평가 횟수다. 하한은 두 상태를 잇는 경로의 최대 에너지를 가능한 한 낮춘 값 $\min_\gamma\max_sU(\gamma_s)$를 수치적으로 구한 것이다.

| 방법 | MaxEnergy (↓) | 에너지 평가 횟수 (↓) |
|---|---:|---:|
| 수치적 하한 | 36.42 | N/A |
| MCMC-fixed-length | 42.54 ± 7.42 | 1.29B |
| MCMC-variable-length | 58.11 ± 18.51 | 21.02M |
| Doob's Lagrangian | 66.24 ± 1.01 | 38.4M |
| Spacetime geodesic | **37.36** ± 0.60 | 16M (+16M) |

시공간 측지선의 MaxEnergy는 비교한 방법 중 가장 낮고 하한에도 가장 가깝다. 비용은 괄호까지 읽어야 한다. `(+16M)`은 기반 확산 모델의 학습 데이터를 랑주뱅 동역학으로 만드는 데 든 평가 횟수다. 이 비용은 한 번만 들고 경로 수에 따라 늘지 않는다. 저자들은 이 횟수를 조정하지 않았으며 더 적어도 비슷한 성능이 나올 수 있다고 적었다. 경로 1,000개를 기준으로 두 비용을 합하면 Doob's Lagrangian의 38.4M보다는 적지만 MCMC-variable-length의 21.02M보다는 많다. 평가 횟수의 이점은 MaxEnergy가 그다음으로 낮은 MCMC-fixed-length와 비교하거나 같은 모델로 경로를 많이 뽑을 때 뚜렷하다. 측지선 최적화에 드는 디노이저 계산은 이 열에 나타나지 않는다.

![시공간 측지선과 베이스라인이 생성한 전이 경로 비교](/assets/img/posts/spacetime-of-diffusion-models-an-information-geo/figure6.jpg){: w="800" }
_그림 6. 방법마다 경로 10개를 표시했다. 시공간 측지선은 하나의 경로로 붕괴하지 않으면서 고에너지 영역을 피하고, Doob's Lagrangian은 거의 같은 경로로 모인다._

Doob's Lagrangian의 수치에는 재현 조건이 붙는다. 저자들은 공개 코드로 여러 설정을 시도해 가장 좋은 결과를 실었지만, 원 논문의 보고치보다 상당히 나빴고 이 문제를 해결하지 못했다고 밝혔다. 다른 두 후보인 Holdijk et al. (2023)과 Raja et al. (2025)는 재현 문제로 비교에서 빠졌다. 따라서 이 표는 저자들이 실행할 수 있었던 구현 사이의 비교로 읽는 편이 정확하다.

## 저분산 경로와 금지 영역을 페널티로 넣기

측지선을 최적화 문제로 풀기 때문에, 두 저에너지 상태를 끝점으로 고정한 채 원하는 제약을 페널티 항으로 더할 수 있다.

$$
\min_\gamma\left\{\mathcal E(\gamma)+\lambda\int_0^1h(\gamma_s)\,ds\right\}
\quad\text{s.t.}\quad
\gamma_0=(x_0^1,0),\ \ \gamma_1=(x_0^2,0) \tag{21}
$$

$h$는 시공간의 점마다 벌점을 주는 함수이고 $\lambda$는 그 세기다. 논문은 $h$를 바꿔 두 가지 제약을 시험한다.

**저분산 경로.** SNR이 높을수록 디노이징 분산이 작아지므로 $h(x,t)=\max(-\log\mathrm{SNR}(t),\rho)$로 낮은 SNR을 벌한다. $-\log\mathrm{SNR}(t)$가 임계값 $\rho$를 넘는 구간에서만 기울기가 생겨 경로가 지나치게 노이즈가 큰 쪽으로 가는 것을 억제한다. 경로가 좁은 범위에 모여 반복성이 높아지는 대신 탐색 범위가 줄어든다. 실험은 전체 5000스텝 중 처음 1200스텝에서 $\lambda=0$으로 두고, 나머지 3800스텝에서 0에서 100까지 선형으로 늘렸다.

**금지 영역 회피.** 피할 영역을 시공간의 한 점 $z^{\ast}=(x_t^{\ast},t^{\ast})$에 대응하는 디노이징 분포로 표현한다. $t^{\ast}$가 클수록 넓은 영역이 된다. 곡선 위의 분포가 이 분포와 떨어진 정도는 KL 발산으로 잰다.

$$
\mathrm{KL}\!\left[p(\cdot\mid z^{\ast})\,\Vert\,p(\cdot\mid\gamma_s)\right]=\int_0^s\left(\frac{d}{du}\eta(\gamma_u)\right)^{\top}\bigl(\mu(\gamma_u)-\mu(z^{\ast})\bigr)du+C \tag{22}
$$

지수족의 KL을 직접 쓰면 계산하기 어려운 $\psi$가 남는다. 반면 KL의 기울기에서는 $\nabla_z\psi=(\partial\eta/\partial z)^{\top}\mu$ 덕분에 $\psi$가 소거된다. 그래서 기울기를 곡선을 따라 적분하면 $\eta$와 $\mu$만으로 KL의 변화를 알 수 있다. 상수 $C$는 시작점의 KL인 $\mathrm{KL}[p(\cdot\mid z^{\ast})\Vert p(\cdot\mid\gamma_0)]$이고, 식 (21)에서 시작점이 고정되어 있으므로 최적화 중에 변하지 않는다.

KL 페널티만 쓰면 $p(\cdot\mid\gamma_s)$의 엔트로피를 키우는 것만으로도 KL을 늘릴 수 있어 영역을 피하지 않는 해가 나온다. 그래서 회피 실험은 저분산 페널티를 함께 사용한다.

> 논문은 회피 페널티를 $h(\gamma_s)=\min(\rho,-\mathrm{KL}[p(\cdot\mid z^{\ast})\Vert p(\cdot\mid\gamma_s)])$로 적고 $\rho=-4350$을 썼다. 이 식을 그대로 읽으면 KL이 4350보다 작은, 즉 금지 영역에 가까운 구간에서 $h$가 상수가 되어 기울기가 사라진다. 임계값의 의미는 $C$를 포함하는지에 따라서도 달라지므로, 구현할 때는 공개 코드의 클리핑 방향과 상수 처리를 확인할 필요가 있다.
{: .prompt-warning }

![제약 없는 측지선과 저분산·영역 회피 곡선의 전이 경로](/assets/img/posts/spacetime-of-diffusion-models-an-information-geo/figure7.jpg){: w="800" }
_그림 7. 왼쪽 두 패널은 최적화한 세 곡선의 위치와 노이즈 수준이고, 오른쪽 세 패널은 각 곡선에서 생성한 전이 경로다. 페널티를 넣은 두 곡선은 노이즈가 훨씬 작은 구간만 지난다._

## 끝점을 t_min에 두는 이유와 실험이 보여 준 범위

DiffED의 정의는 $t=0$의 깨끗한 데이터를 끝점으로 삼지만, 실제 계산은 수치 안정성을 위해 끝점을 작은 $t_{\min}>0$에 둔다. 저자들은 거의 깨끗한 두 점의 디노이징 분포가 디랙 델타로 수렴해 Fisher–Rao 거리가 사실상 무한대가 되고 최적화가 불안정해진다고 밝힌다. 앞서 유도한 공간 계량의 $1/\sigma_t^2$ 항과 맞는 설명이다. 이로부터 계산된 DiffED 값이 데이터 쌍뿐 아니라 $t_{\min}$의 선택에도 영향을 받는다고 해석할 수 있다. 논문이 $t_{\min}$을 바꿔 가며 측정한 결과는 아니지만, 이 해석을 따르면 거리끼리 비교할 때 끝점의 노이즈 수준을 같게 맞추는 편이 안전하다.

계산 비용도 이미지 지표로서의 용도를 제한한다. 이미지 쌍 하나의 측지선을 구하는 데 가장 큰 EDM2 모델은 A100에서 약 6분, 가장 작은 모델은 약 1분이 걸린다. 저자들도 DiffED가 LPIPS나 SSIM보다 상당히 느리다고 인정하며, DiffED를 예측하는 별도 모델로 증류하는 방안을 후속 방향으로 제시한다.

이론은 데이터 분포에 밀도가 존재할 것만 요구한다. 전진 과정을 Fisher–Rao 최단 경로로 설계하면서 $p_0$을 가우시안으로 가정한 Das et al. (2023)과 다르고, 저차원 잠재 코드에 리만 기하를 적용한 [Park et al. (2023)](/posts/understanding-the-latent-space-of-diffusion-mode/)과 달리 전체 차원과 모든 노이즈 수준을 다룬다. 반면 전이 경로 실험의 근거는 에너지 함수를 알고 있는 2차원 이면각 공간에 한정된다. 에너지 추정은 고차원 이미지 모델에서도 실행됐지만, 고차원 분자 좌표에서 같은 전이 경로 성능이 유지되는지는 이 실험으로 판단할 수 없다.
