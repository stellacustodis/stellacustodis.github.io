---
title: "ChordEdit: One-Step Low-Energy Transport for Image Editing"
seo_title: "ChordEdit 논문 리뷰: 한 스텝으로 끝내는 이미지 편집"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/chordedit-one-step-low-energy-transport-for-imag/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-editing, diffusion, optimal-transport, one-step-generation]
description: "1-step T2I 모델에서 드리프트 차이 편집이 무너지는 원인과, 두 시각의 측정을 가중 평균해 학습·인버전 없이 한 스텝으로 편집하는 ChordEdit의 유도·구현·한계를 정리한다."
related: [flowedit-inversion-free-text-based-editing-using, inversion-free-image-editing, turboedit-text-based-image-editing-using-few-ste, pnp-inversion-boosting-diffusion-based-editing-w]
paper:
  authors: "Liangsi Lu, Xuhang Chen, Minzhe Guo, Shichu Li, Jingchao Wang, Yang Shi"
  venue: "CVPR 2026"
  institutions: ["Guangdong University of Technology", "Huizhou University", "Shenzhen University", "Peking University"]
  url: "https://chordedit.github.io"
  arxiv: "https://arxiv.org/abs/2602.19083"
---

ChordEdit는 SD-Turbo, SwiftBrush-v2, InstaFlow 같은 1-step 텍스트-이미지(T2I) 모델로 텍스트 기반 이미지 편집을 수행하는 방법이다. 추가 학습과 인버전(inversion) 없이 한 번의 적분 스텝으로 원본을 타깃 쪽으로 옮긴다. 소스·타깃 프롬프트의 드리프트(drift) 차이를 한 시각에서만 읽으면 필드가 불안정하므로, 시각 $t-\delta$와 $t$에서 읽은 두 차이를 가중 평균해 에너지가 낮은 편집 필드를 만든다. PIE-bench에서 SD-Turbo 기준 실행 시간은 0.38초이고, 선택적 보정 단계를 빼면 0.20초다.

## 1-step 모델에서 드리프트 차이가 무너지는 이유

사전학습된 T2I 모델은 텍스트 조건 $c$ 아래에서 $dx_t/dt = v(x_t,t,c)$라는 확률 흐름을 정의한다. 학습도 인버전도 하지 않는 편집기는 보통 두 프롬프트의 드리프트 차이를 편집 방향으로 쓴다.

$$
\Delta v(x_t,t)=v(x_t,t,c_{\mathrm{tar}})-v(x_t,t,c_{\mathrm{src}}) \tag{3.2}
$$

두 프롬프트가 공유하는 내용은 뺄셈에서 상당 부분 상쇄되리라는 직관으로 이해할 수 있지만, 식 (3.2)가 바뀌어야 할 의미만 남긴다고 보장하지는 않는다. [FlowEdit](/posts/flowedit-inversion-free-text-based-editing-using/), InfEdit 같은 방법은 이 차이를 여러 스텝에 걸쳐 적용하며, 논문은 이들이 여러 스텝에 걸친 표본 평균으로 안정화된다고 설명한다.

스텝을 하나로 줄이면 이 평균이 사라지고, 높은 에너지와 분산이 한 번의 수송에 몰린다. 논문은 원인을 증류(distillation)에서 찾는다. 증류는 노이즈에서 이미지로 가는 경로를 곧고 안정적으로 만들지만, 텍스트 조건에서 벡터장으로 가는 사상은 매우 비선형적이고 민감해진다. 그 결과 $\Delta v$는 크기가 크고 서로 갈라지는 두 궤적의 차가 되며, 이를 큰 스텝 하나로 적용하면 오차가 누적된다. 겉으로는 편집 대상의 심한 왜곡과 비편집 영역의 붕괴로 나타난다.

SwiftEdit는 전용 인버전 네트워크를 학습해 1-step 편집을 달성하지만, 그만큼 임의의 백본에 바로 붙이기 어렵다. ChordEdit는 학습 없이, 인버전 없이, 한 스텝으로 편집한다는 세 조건을 함께 유지하면서 필드 자체를 안정화하는 쪽을 택한다.

## 원본에 노이즈를 입혀 편집 필드 R을 측정하기

실제 편집에서는 임의 시각의 흐름 상태 $x_t$를 알 수 없고 원본 이미지만 주어진다. 그래서 앵커를 깨끗한 원본 $x_\tau$로 고정하고, 순방향 노이즈 커널 $K_t(\cdot\mid x_\tau)$로 만든 상태 $z$에서 모델을 조회한다.

$$
\mathbf{R}(x_\tau,t)=\mathbb{E}_{z\sim K_t(\cdot\mid x_\tau)}\left[\mathcal{B}_t\,\Delta Q(z,t)\right] \tag{3.3}
$$

$\Delta Q(z,t)=Q(z,t,c_{\mathrm{tar}})-Q(z,t,c_{\mathrm{src}})$는 같은 $z$에서 프롬프트만 바꿔 얻은 모델 출력의 차이다. $\mathcal{B}_t$는 시간에만 의존하는 선형 사상으로, 노이즈·속도·$x_0$ 등 제각각인 출력 단위를 속도 단위로 맞춘다. 부록의 식 (B.3)은 $\Delta Q$를 두 출력의 차로 풀어 쓴 같은 정의다. 출력 차이를 이런 선형 사상으로 속도 단위에 옮길 수 있는 모델이라면, 이후의 유도는 백본의 종류와 무관하게 진행된다.

노이즈 예측 모델의 $\mathcal{B}_t$는 $x_t=\alpha(t)x_0+\sigma(t)\epsilon$에서 나온다. 두 프롬프트가 같은 $x_t$를 공유하므로 $\Delta x_t=0$이고, 여기서 다음 관계가 성립한다.

$$
\Delta x_0=-\bigl(\sigma(t)/\alpha(t)\bigr)\Delta\epsilon \tag{C.4}
$$

이를 속도 차이 $\Delta u_t=\dot\alpha(t)\Delta x_0+\dot\sigma(t)\Delta\epsilon$에 넣으면 $\Delta x_0$가 소거되고 $\Delta\epsilon$에 곱해지는 스칼라만 남는다.

$$
A_t^{(\epsilon)}=\dot\sigma(t)-\frac{\dot\alpha(t)}{\alpha(t)}\sigma(t) \tag{C.8}
$$

논문은 모델이 예측한 노이즈의 차이를 $\Delta\hat\epsilon\approx\Delta\epsilon$으로 가정하므로, 이 스칼라를 예측 차이에 곱하면 속도 단위의 차이가 된다. 같은 방식으로 다른 파라미터화의 계수도 구할 수 있다. 아래에서 속도 예측을 제외한 세 계수는 $\alpha^2+\sigma^2=1$인 분산 보존(VP) 스케줄을 가정한 값이다.

| 모델 출력 $Q$ | $\mathcal{B}_t$의 계수 | 원문 식 |
|---|---|---|
| 노이즈 $\hat\epsilon$ (SD-Turbo) | $-\dot\alpha/(\alpha\sigma)$ | (C.12) |
| 속도 $v_\theta$ (InstaFlow) | $I$ | (C.14) |
| $\hat x_0$ | $\dot\alpha/\sigma^2$ | (C.21) |
| $\hat v$, $v=\alpha\epsilon-\sigma x_0$ | $-\dot\alpha/\sigma$ | (C.26) |

$\Delta x_t=0$이라는 조건이 유도 전체를 지탱한다. 소스와 타깃에 서로 다른 노이즈를 쓰면 $z$가 달라져 식 (C.4)가 성립하지 않고, 노이즈 차이가 편집 신호에 섞인다.

## 시간 창 위의 이차 목적함수에서 Chord 필드까지

논문은 편집을 소스 분포에서 타깃 분포로의 동적 최적수송(dynamic optimal transport)으로 놓는다. Benamou–Brenier 형식에서는 연속방정식을 지키면서 운동에너지가 가장 작은 필드 $u_t$를 찾는다.

$$
\min_{\rho,u}\int_0^1\!\!\int \tfrac12\lVert u_t(x)\rVert^2\rho_t(x)\,dx\,dt
\quad\text{s.t.}\quad \partial_t\rho_t+\nabla_x\cdot(\rho_t u_t)=0 \tag{4.1}
$$

이 $u_t$는 직접 구할 수 없으므로, 관측 가능한 $\mathbf{R}$을 평균 0의 잡음이 섞인 측정값으로 본다. 즉 $\mathbf{R}(x_\tau,t)=u_t(x_\tau)+\varepsilon_t$, $\mathbb{E}[\varepsilon_t]=0$이다. 이제 문제는 잡음 섞인 측정에서 $u_t$를 추정하는 일이 된다. 짧은 창 $[t-\delta,t]$ 안에서 필드가 상수에 가깝다고 가정하고 다음 이차식을 최소화한다.

$$
\Phi_t(u;x_\tau)=t\,\lVert u-\hat u_{t-\delta}(x_\tau)\rVert^2+\int_{t-\delta}^{t}\lVert u-\mathbf{R}(x_\tau,\xi)\rVert^2\,d\xi \tag{4.3}
$$

첫 항은 직전 추정값 근처에 머물게 하는 에너지 사전항이고, 가중치 $t$는 그때까지 누적된 시간에 비례한다. 둘째 항은 창 안의 새 측정값에 맞추는 항이다. $u$로 미분해 0으로 두면 $(t+\delta)u=t\,\hat u_{t-\delta}+\int\mathbf{R}\,d\xi$가 되어 유일한 최소해를 얻는다.

$$
u_t^\star(x_\tau)=\frac{t}{t+\delta}\hat u_{t-\delta}(x_\tau)+\frac{1}{t+\delta}\int_{t-\delta}^{t}\mathbf{R}(x_\tau,\xi)\,d\xi \tag{4.4}
$$

한 스텝 편집에는 이전 추정값의 이력도, 적분을 촘촘히 계산할 여유도 없다. 그래서 $\hat u_{t-\delta}\approx\mathbf{R}(x_\tau,t-\delta)$와 $\int_{t-\delta}^{t}\mathbf{R}\,d\xi\approx\delta\,\mathbf{R}(x_\tau,t)$라는 두 가지 1차 근사를 적용한다.

$$
\hat u_t(x_\tau)=\frac{t\,\mathbf{R}(x_\tau,t-\delta)+\delta\,\mathbf{R}(x_\tau,t)}{t+\delta} \tag{4.5}
$$

이것이 Chord Control Field다. 근사에서 버린 것은 $t-\delta$ 이전의 재귀 이력과 창 내부의 변화이며, 부록은 표준적인 매끄러움 가정 아래 식 (4.4) 대비 오차를 $O(\delta)$로 둔다.

식 (4.3)에서 사전항을 지우면 최소해는 $\frac1\delta\int\mathbf{R}\,d\xi$이고, 같은 근사를 적용하면 $\mathbf{R}(x_\tau,t)$ 하나로 돌아간다. 구현된 추정량의 평활 효과는 사전항에서 나오는 셈이다. $\delta=0$일 때도 $\mathbf{R}(x_\tau,t)$만 남아 단순 차이 방식(naive)과 같아진다.

기본값 $t=0.90$, $\delta=0.15$를 넣으면 $\mathbf{R}(x_\tau,t-\delta)$의 가중치가 $\mathbf{R}(x_\tau,t)$의 6배다. Chord 필드는 두 시각의 균등 평균보다 $t-\delta$ 쪽 측정값에 훨씬 가깝다. 또한 식 (4.1)의 밀도 $\rho_t$와 경계 조건은 식 (4.5)에 나타나지 않는다. 최적수송은 추정 목적함수의 모양을 정하는 근거로 쓰였고, 알고리즘이 수송 문제를 직접 푸는 것은 아니다.

## 두 시각이 어긋난 만큼 줄어드는 에너지

식 (4.5)는 두 측정값의 볼록 결합이므로 Jensen 부등식에 따라 다음이 성립한다.

$$
\lVert\hat u_t(x_\tau)\rVert^2\le\frac{t\,\lVert\mathbf{R}(x_\tau,t-\delta)\rVert^2+\delta\,\lVert\mathbf{R}(x_\tau,t)\rVert^2}{t+\delta} \tag{D.9}
$$

이 부등식의 차이를 전개하면 줄어드는 양이 드러난다. $w=t/(t+\delta)$로 두면

$$
\lVert\hat u_t\rVert^2=w\lVert\mathbf{R}_{t-\delta}\rVert^2+(1-w)\lVert\mathbf{R}_t\rVert^2-w(1-w)\lVert\mathbf{R}_{t-\delta}-\mathbf{R}_t\rVert^2
$$

이다. 두 시각의 측정이 일치하는 성분은 그대로 남고, 어긋나는 성분만큼 에너지가 빠진다. 시각에 따라 급변하는 성분이 왜곡의 원인이라면 이 평균이 그 성분을 골라 줄인다고 해석할 수 있다. 식 (D.9)의 비교 대상은 두 시각 에너지의 가중 평균이므로, $\lVert\hat u_t\rVert\le\lVert\mathbf{R}_t\rVert$가 매 시각 보장되지는 않는다.

시간 전체의 에너지를 비교하는 결과는 Proposition D.1이다. 음이 아니고 질량이 1이며 시각에 따라 모양이 변하지 않는 커널 $K_\delta$로 $\hat u=K_\delta*\mathbf{R}$이라 두면, $\lVert\hat u\rVert^2$의 시간 적분은 $\lVert\mathbf{R}\rVert^2$의 시간 적분을 넘지 않는다. Remark D.2는 이 부등식을 위치 $x$마다 적용한 뒤 밀도 $\rho_t(x)$를 곱하고 공간에 대해 적분해, 식 (4.1)의 Benamou–Brenier 에너지로 확장한다. 그런데 위치별 부등식은 이미 시간에 대해 적분한 결과이므로, 이 확장은 밀도가 시간에 따라 변하지 않을 때 바로 성립한다. 밀도가 변하면 평활이 에너지를 밀도가 높은 시각으로 옮길 수 있어 추가 조건이 필요하다.

![소스 분포에서 타깃 분포로 가는 2차원 예제의 경로 비교](/assets/img/posts/chordedit-one-step-low-energy-transport-for-imag/figure5.png){: w="700" }
_그림 1. 2차원 분포 수송 예제(논문 Figure 5). 단순 차이를 한 스텝으로 적용한 경로는 타깃 위쪽으로 벗어나고, ChordEdit의 one-step 경로는 거의 직선으로 타깃 근처에 닿는다._

에너지가 1-step 적분의 오차와 연결되는 고리는 명시적 Euler의 국소 절단 오차다.

$$
\lVert\tau_{n+1}\rVert\le\frac{h^2}{2}M_f,\qquad
M_f\le\lVert\partial_t u\rVert_\infty+\lVert\partial_x u\rVert_\infty\lVert u\rVert_\infty
$$

각각 식 (D.13)과 (D.15)다. multi-step 방법은 $h$를 줄여 오차를 낮추지만 1-step 편집은 $h=1$이라 $h^2$의 도움을 받지 못한다. 남은 수단은 우변의 상수를 줄이는 것이다. Proposition D.5는 앞과 같은 고정 커널에서 시간 방향 합성곱이 $\partial_t$, $\partial_x$와 교환되고 $L^\infty$ 노름을 키우지 않는다는 점을 이용해, Chord의 $M_f$가 $\mathbf{R}$로 계산한 상한을 넘지 않음을 보인다. 같은 이유로 공간 방향 Jacobian의 상한도 커지지 않아 Euler 안정 조건이 더 까다로워지지 않는다(Proposition E.7).

구현에 쓰는 식 (4.5)의 가중치는 고정 커널과 달리 $t$에 따라 변한다. 매 시각 볼록 결합이므로 $\hat u$와 $\partial_x\hat u$의 $L^\infty$ 노름은 여전히 $\mathbf{R}$의 값을 넘지 않지만, 시간 도함수에는 $\frac{\delta}{(t+\delta)^2}(\mathbf{R}_{t-\delta}-\mathbf{R}_t)$ 항이 추가된다. 이 항의 크기는 $\frac{\delta^2}{(t+\delta)^2}\lVert\partial_t\mathbf{R}\rVert_\infty$ 이하여서 $\delta$가 $t$보다 작을수록 영향이 줄어든다. Proposition D.5의 결론을 식 (4.5)에 적용할 때는 이 추가 항을 무시한 근사로 읽어야 한다.

이 분석이 비교하는 양은 오차의 상한이다. Theorem D.6의 전역 오차도 각 필드가 스스로 정의한 정확한 궤적과의 거리이며, 이상적인 편집 결과와의 거리를 재지는 않는다.

분산에 대한 근거는 Theorem E.1이다. 평균이 0이고 서로 다른 시각끼리 상관이 없는 잡음을 가정하면 평활이 편향을 늘리는 대신 분산을 줄인다는 분석이며, 인과적 단측 커널에서는 편향 제곱이 $O(\delta^2)$이다. 두 시각의 잡음 분산이 같다고 놓고 식 (4.5)에 직접 적용하면, 추정량의 분산은 단일 측정의 분산에 $\frac{t^2+\delta^2}{(t+\delta)^2}$를 곱한 값이 된다. 한 노이즈 표본을 두 시각에 함께 쓰면 무상관 가정은 보장되지 않고, 모델이 가진 체계적 편향은 평균으로 사라지지 않는다.

낮은 에너지가 타깃 도달을 뜻하지도 않는다. Remark E.5는 추정량을 최적 제어 $u^\star$의 직교 투영으로 이상화하면 에너지가 $u^\star$ 이하가 됨을 보인다. 그런데 $u^\star$는 연속방정식을 만족하는 필드 중 에너지가 최소인 해다. 같은 밀도 경로에서 그보다 에너지가 작은 필드는 수송 제약을 만족하지 못한다. 수송이 덜 이뤄지는 쪽으로도 에너지는 낮아질 수 있다는 뜻이며, 지나친 평활이 CLIP 점수를 낮추는 뒤의 $\delta$ 실험과 부합한다.

## 네 가지 조회를 한 배치로 묶는 1-NFE 구현

Algorithm 1은 VAE 잠재 공간에서 동작한다. 식 (3.3)과 (4.5)를 실행 순서로 옮기면 다음과 같다. `Q`, `B`, `predict_x0`는 백본에 맞춰 채울 함수다.

```python
def observable_field(x_src, eps, t, c_src, c_tar):
    z = alpha(t) * x_src + sigma(t) * eps      # 두 프롬프트가 같은 z를 공유
    dQ = Q(z, t, c_tar) - Q(z, t, c_src)
    return B(t, dQ)                            # 속도 단위로 환산, 식 (3.3)

def chord_edit(x_src, c_src, c_tar,
               t=0.90, delta=0.15, lam=1.00, t_c=0.30, refine=True):
    eps = sample_noise_like(x_src)             # n = 1, 두 시각에 재사용(구현 선택)
    R_prev = observable_field(x_src, eps, t - delta, c_src, c_tar)
    R_curr = observable_field(x_src, eps, t, c_src, c_tar)
    u_hat = (t * R_prev + delta * R_curr) / (t + delta)   # 식 (4.5)
    x_pred = x_src + lam * u_hat               # B의 부호 규약을 먼저 확인
    if not refine:
        return x_pred
    return predict_x0(x_pred, t_c, c_tar)      # 타깃 프롬프트만, 고정 노이즈 1회
```

두 프롬프트가 같은 $z$를 공유하는 것은 식 (C.4)의 전제이므로 반드시 지켜야 한다. 반면 $t-\delta$와 $t$에서 같은 `eps`를 재사용하는 것은 이 코드의 구현 선택이다. 논문은 공유 노이즈 몬테카를로를 쓴다고 적지만, Algorithm 1과 2에는 두 시각이 같은 표본을 쓰는지까지 명시돼 있지 않다.

마지막 줄은 근접 보정(proximal refinement)이다. 수송이 끝난 $x^{\mathrm{pred}}$에 타깃 프롬프트만 넣고 $x_0$ 예측을 한 번 수행해 타깃 의미를 강화한다. 논문은 이 단계를 수송에 포함하지 않고 에너지 지표도 보정 전에 계산한다. 노이즈 표본을 $n$개로 늘리는 Algorithm 2는 표본마다 $\hat u_i$를 구해 평균한 뒤 같은 방식으로 한 스텝을 적용한다.

수송 한 번에는 두 프롬프트와 두 시각의 조합만큼 모델 출력이 필요하다. 논문은 이를 한 배치에서 병렬로 계산할 수 있다는 이유로 1-NFE(Number of Function Evaluations)로 센다. 배치를 키울 메모리가 부족해 순차 실행하면 표에 실린 지연 시간을 기대하기 어렵다.

$\mathcal{B}_t$를 계산할 때는 $\alpha(t)\to0$인 구간을 피해야 한다. 식 (C.8)처럼 $\alpha$로 나누는 계수가 불안정해지기 때문이다. 기본값 $t=0.90$, $\delta=0.15$에서는 조회 시각이 0.90과 0.75여서 이 구간에서 떨어져 있다. $\dot\alpha$와 $\dot\sigma$는 $(\alpha(t)-\alpha(t-\delta))/\delta$ 같은 1차 유한차분으로 근사한다.

> 논문에는 시간축의 방향이 두 가지로 적혀 있다. 3.1절은 $p_1$을 데이터 분포, $p_0$를 사전 분포로 두지만, 부록 C.5는 $t\approx1$에서 $\alpha(t)\to0$이라고 적어 $t=1$이 노이즈 쪽이 된다. 부록 C.5처럼 $\alpha$가 $t$에 따라 감소하면 식 (C.12)의 계수는 양수이고, 식 (C.4)에서 $\Delta x_0$와 $\Delta\epsilon$의 부호는 반대다. 두 식을 이으면 $\mathbf{R}$은 $\Delta x_0$와 반대 방향이 되므로, Algorithm 1의 $+\lambda\hat u$를 그대로 써도 되는지는 적분 방향을 어떻게 정했는지에 달려 있다. 이는 식의 부호에서 끌어낸 추론이며, 논문은 어느 단계에서 부호를 맞추는지 따로 설명하지 않는다. 구현할 때는 백본의 시간축을 먼저 정하고, 적분 방향의 부호를 $\mathcal{B}_t$나 갱신식 중 한 곳에 일관되게 반영해야 한다.
{: .prompt-warning }

## δ=0과 비교해 PSNR과 CLIP이 함께 오른 결과

실험은 PIE-bench의 700개 샘플, 10개 편집 범주, 512×512 이미지에서 진행됐다. PSNR과 MSE는 비편집 영역에서만 계산하고, CLIP-Edited는 편집 영역과 타깃 텍스트의 일치도를 잰다. 아래 표는 같은 백본에서 $\delta=0$(Naive)과 Chord 필드를 비교한 것이다.

| 백본 | 필드 | NFE | Struct. Dist.×10³ ↓ | PSNR ↑ | LPIPS×10³ ↓ | CLIP-Edited ↑ |
|---|---|---:|---:|---:|---:|---:|
| InstaFlow | Naive | 2 | 13.32 | 22.05 | 103.33 | 20.19 |
| InstaFlow | Chord | 2 | 6.33 | 23.05 | 53.33 | 21.39 |
| SwiftBrush-v2 | Naive | 2 | 16.33 | 20.52 | 127.43 | 21.06 |
| SwiftBrush-v2 | Chord | 2 | 12.96 | 22.04 | 111.22 | 22.58 |
| SD-Turbo | Naive | 2 | 25.44 | 21.38 | 131.30 | 21.96 |
| SD-Turbo | Chord | 2 | 16.58 | 22.20 | 128.25 | 22.96 |
| SD-Turbo, 보정 없음 | Naive | 1 | 19.18 | 21.89 | 105.27 | 20.83 |
| SD-Turbo, 보정 없음 | Chord | 1 | 10.37 | 23.89 | 88.36 | 21.87 |

배경 보존과 편집 의미는 보통 맞바꾸는 관계인데, 네 쌍 모두에서 두 축이 함께 좋아졌다. 편집을 약하게 해서 배경을 지키기만 했다면 CLIP-Edited가 함께 오르기 어렵다. 따라서 이 동시 개선은 평활이 필드를 안정시킨다는 논문의 주장과 부합하는 관찰로 읽을 수 있다.

보정 단계의 역할도 분리해서 볼 수 있다. SD-Turbo에서 보정을 추가하면 CLIP-Edited가 Naive는 20.83에서 21.96으로, Chord는 21.87에서 22.96으로 올라 의미 강화 폭이 필드 종류와 관계없이 비슷하다. 대신 Chord의 PSNR은 23.89에서 22.20으로 내려가고 LPIPS는 88.36에서 128.25로 올라, 보정을 거친 Naive의 131.30과 큰 차이가 나지 않는다. 배경 보존이 우선이면 보정 없는 설정이 더 맞는다.

![적분 스텝 수에 따른 에너지와 PSNR, LPIPS-CLIP 파레토 전선](/assets/img/posts/chordedit-one-step-low-energy-transport-for-imag/figure9.png){: w="700" }
_그림 2. 스텝 수에 따른 안정성과 지각-의미 절충(논문 Figure 9). 위쪽은 δ=0과 δ=0.15의 에너지·PSNR, 아래쪽은 LPIPS와 CLIP-Edited의 관계다._

스텝 수 $S$를 줄여 가는 실험은 앞의 원인 분석과 맞물린다. $S\to1$로 갈수록 Naive 필드의 에너지는 급격히 오르고 PSNR은 가장 낮은 값으로 떨어진다. $\delta=0.15$인 필드도 $S=1$에서 에너지가 오르지만 모든 스텝 수에서 Naive보다 낮고, PSNR은 6스텝부터 1스텝까지 거의 일정하다. 여기서 에너지는 $\hat u$의 제곱을 스텝·채널·공간에 대해 평균한 값이다. 밀도 $\rho_t$를 곱하지 않으므로 Remark D.2의 가중 에너지보다 Proposition D.1의 비교에 가깝다.

![Naive와 ChordEdit의 편집 결과 및 에너지 맵](/assets/img/posts/chordedit-one-step-low-energy-transport-for-imag/figure8.jpg){: w="700" }
_그림 3. 편집 결과와 에너지 분포의 비교(논문 Figure 8). 에너지가 높은 위치와 결과 이미지의 왜곡·배경 손상을 함께 볼 수 있다._

노이즈 표본 수에 대한 결과는 비용 판단에 직접 쓰인다. Chord는 $n=1,2,3,4$의 파레토 전선이 거의 겹치고, $n=1$ 전선이 Naive의 $n=4$ 전선보다도 우세하다고 보고된다. $n=1$에서 시드 20개를 바꿨을 때 변동계수는 CLIP-Edited 0.20%, PSNR 0.07%다. 표본을 늘려 얻을 이득이 작으므로 기본값을 $n=1$로 둔다.

$\delta=0$ 대조군만으로는 개선의 원인이 완전히 분리되지 않는다. $\delta$를 0에서 0.15로 바꾸면 평균이 도입되는 동시에 주된 조회 시각도 $t$에서 $t-\delta$로 이동한다. $t$를 0.80~1.00에서 바꾼 별도 실험에서 $t$가 낮을수록 LPIPS가 줄어드는 경향이 나타나므로, 배경 보존 이득의 일부는 시각 이동에서 왔을 수 있다. 반대로 같은 실험에서 $t$를 낮추면 CLIP-Edited는 대체로 떨어지므로, 두 지표가 함께 오른 결과를 시각 이동만으로 설명하기도 어렵다. $\mathbf{R}(x_\tau,t-\delta)$만 쓰는 설정과 비교하면 평균 자체의 기여를 더 분명하게 가를 수 있다.

## SwiftEdit보다 적은 VRAM과 Table 1에서 가장 높은 LPIPS

다음은 논문 Table 1에서 비교 판단에 필요한 행과 열을 고른 것이다. 실행 시간은 단일 NVIDIA Titan 24GB GPU 기준이고, 어떤 방법에도 보호 마스크를 쓰지 않았다.

| 방법 (백본) | NFE | PSNR ↑ | MSE×10³ ↓ | LPIPS×10³ ↓ | CLIP-Edited ↑ | 시간(s) ↓ | VRAM(MiB) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct Inversion + PnP | 100 | 21.43 | 8.10 | 106.26 | 22.63 | 28.03 | 9262 |
| FlowEdit (SD3) | 33 | 22.17 | 7.69 | 104.81 | 23.69 | 7.22 | 17140 |
| TurboEdit (SDXL-Turbo) | 4 | 21.44 | 9.49 | 108.60 | 21.79 | 2.69 | 13826 |
| InfEdit (SD1.4) | 4 | 24.14 | 6.82 | 55.69 | 21.88 | 1.41 | 6502 |
| InstantEdit (PeRFlow-SD1.5) | 8 | 23.80 | 4.21 | 60.92 | 21.82 | 1.30 | 16270 |
| SwiftEdit (SwiftBrush-v2) | 2 | 21.71 | 8.22 | 91.22 | 21.85 | 0.54 | 15060 |
| ChordEdit (SwiftBrush-v2) | 2 | 22.04 | 7.13 | 111.22 | 22.58 | 0.38 | 6988 |
| ChordEdit, 보정 없음 (SD-Turbo) | 1 | 23.89 | 5.05 | 88.36 | 21.87 | 0.20 | 6988 |
| ChordEdit (SD-Turbo) | 2 | 22.20 | 6.84 | 128.25 | 22.96 | 0.38 | 6988 |

실행 시간은 ChordEdit가 가장 짧다. 논문은 기본 설정의 0.38초가 FlowEdit의 7.22초보다 19배, 가장 빠른 few-step 방법인 InstantEdit의 1.30초보다 최소 3.4배 빠르다고 보고한다. VRAM은 6988 MiB로, 같은 SwiftBrush-v2를 쓰는 SwiftEdit의 15060 MiB와 비교해 절반에 못 미친다. 이 표에서 메모리를 가장 적게 쓰는 방법은 6502 MiB인 InfEdit다.

품질은 지표마다 결론이 다르다. 기본 설정의 CLIP-Edited 22.96은 few-step 방법과 SwiftEdit보다 높지만 FlowEdit의 23.69에는 미치지 못한다. PSNR 22.20은 InfEdit의 24.14와 InstantEdit의 23.80보다 낮다. 특히 LPIPS 128.25는 논문 Table 1의 모든 방법 가운데 가장 나쁘다. PSNR·MSE로 본 배경 보존과 지각적 거리로 본 배경 보존이 일치하지 않는 것이다. 보정을 빼면 LPIPS가 88.36으로 내려가지만 InfEdit의 55.69와는 여전히 차이가 있다.

방법마다 공식 백본이 달라 이 표의 차이에는 백본의 영향도 섞여 있다. 백본이 같은 비교는 SwiftBrush-v2 위의 SwiftEdit와 ChordEdit다. 여기서 ChordEdit는 PSNR, MSE, CLIP-Edited에서 앞서고 LPIPS에서는 111.22 대 91.22로 뒤진다.

논문이 고른 예시에서는 편집을 얼마나 적극적으로 반영하는지도 방법마다 다르다. 그림 4에서 풀밭을 물로 바꾸는 셋째 행을 보면 MasaCtrl·PnP 계열의 결과에는 풀밭 배경이 남아 있고, FlowEdit, TurboEdit, ChordEdit의 결과에는 물이 나타난다.

![여러 편집 방법의 결과 비교](/assets/img/posts/chordedit-one-step-low-energy-transport-for-imag/figure7.jpg){: w="700" }
_그림 4. multi-step, few-step, one-step 방법의 편집 결과(논문 Figure 7). 첫 열이 원본이고 각 행 아래에 프롬프트 변화가 적혀 있다._

사용자 평가에서는 150명이 30개 프롬프트에 대해 네 방법을 블라인드로 비교했다. ChordEdit의 선호율은 의미 정합 42.5%, 보존 품질 48.3%로 둘 다 1위였다. 의미 정합의 2위는 FlowEdit(25.3%), 보존 품질의 2위는 InfEdit(35.4%)다. 부록 본문은 기준별로 가장 좋은 이미지 하나에 투표했다고 설명하지만, 함께 실린 평가 양식 예시는 1~5점 평정을 요구한다. 선호율을 해석할 때 집계 절차를 확인할 필요가 있다.

## δ, t, λ, t_c가 편집 강도를 바꾸는 방식

| 파라미터 | 기본값 | 값을 키울 때의 변화 |
|---|---:|---|
| $\delta$ (시간 창) | 0.15 | 배경 보존 지표는 단조롭게 개선. CLIP은 작은 $\delta$에서 오른 뒤 하락(논문은 약 0.15~0.3을 개선 구간의 예로 제시) |
| $t$ (조회 시각) | 0.90 | CLIP은 대체로 상승, LPIPS는 악화 |
| $\lambda$ (스텝 배율) | 1.00 | CLIP 상승, 배경 보존 저하 |
| $t_c$ (보정 시각) | 0.30 | 0.1에서 0.5까지 CLIP 상승, LPIPS 악화 |

$\delta$만 의미 축에서 단조롭지 않다. 논문은 작은 $\delta$가 Naive 필드의 붕괴를 막아 CLIP을 올리지만, 0.3을 넘으면 의도한 편집까지 억제한다고 설명한다. 그림 5의 CLIP 곡면에서는 정점이 $\delta=0.1$ 안팎으로 읽혀, 하락이 그보다 일찍 시작되는 것으로 보인다. 어느 쪽이든 낮은 에너지가 곧 좋은 편집은 아니라는 앞의 해석과 일치한다.

이 경향을 튜닝에 옮기면 $\delta$로 안정성을 먼저 확보하고 $\lambda$로 강도를 조절한 뒤, 의미가 부족한 편집에만 보정을 켜는 순서를 생각할 수 있다. 각 파라미터의 역할에서 끌어낸 제안이며, 논문이 이 순서를 실험으로 비교한 것은 아니다.

![δ와 λ에 따른 CLIP, MSE, LPIPS, SSIM, PSNR 곡면](/assets/img/posts/chordedit-one-step-low-energy-transport-for-imag/figure18.jpg){: w="700" }
_그림 5. δ와 λ의 결합 효과(논문 Figure 18). δ=0인 왼쪽 가장자리가 Naive 기준선이며, 보존 지표와 CLIP이 서로 다른 방향으로 움직이는 구간을 확인할 수 있다._

모델 비의존성의 실험 근거는 1-step 백본 세 종류와 512×512 PIE-bench에 한정된다. $x_0$ 예측, $v$ 예측, score, consistency 모델에 대해서는 $\mathcal{B}_t$ 계수가 유도돼 있지만, 정량 비교는 앞의 세 백본에서 이뤄졌다. 저자들은 사실적인 편집이 기만적 콘텐츠에 악용될 수 있다는 점과, 학습 없이 사전학습 모델을 그대로 쓰므로 백본의 사회적 편향이 결과에 반영되거나 증폭될 수 있다는 점을 위험으로 든다.
