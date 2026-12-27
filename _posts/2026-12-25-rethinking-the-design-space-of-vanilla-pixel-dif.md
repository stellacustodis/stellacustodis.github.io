---
title: "Rethinking the Design Space of Vanilla Pixel Diffusion Transformers"
seo_title: "MFlow 논문 리뷰: 픽셀 확산 Transformer의 예측 설계"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/rethinking-the-design-space-of-vanilla-pixel-dif/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, flow-matching, pixel-space-diffusion, diffusion-transformer]
description: "MFlow는 데이터 PCA 방향마다 x0 예측과 속도 예측의 혼합 이득을 생성기와 함께 학습하는 예측 파라미터화다. ConvRefiner는 백본을 얼린 채 사후 학습해 JiT 계열 픽셀 확산 트랜스포머의 고주파 결손을 메운다."
related: [back-to-basics-let-denoising-generative-models-d, edm, dit, flow-matching, rectified-flow, simple-diffusion]
paper:
  authors: "Soumik Mukhopadhyay, Long Mai, Abhinav Shrivastava, Aniruddha Mahapatra"
  venue: "arXiv 2026"
  institutions: ["University of Maryland", "Adobe Research"]
  arxiv: "https://arxiv.org/abs/2610.23854"
---

[JiT](/posts/back-to-basics-let-denoising-generative-models-d/)(Li & He, 2026)는 오토인코더 없이 원시 픽셀 위에서 바닐라 확산 트랜스포머(diffusion transformer)를 학습해도 경쟁력 있는 생성 품질을 얻을 수 있음을 보였다. 이때 JiT는 흔히 쓰는 속도(velocity, $u$) 예측 대신 깨끗한 이미지($x_0$) 예측을 택했다. 이 논문은 그 선택을 다시 검토한다. 논문이 제안하는 MFlow는 데이터 PCA 주성분 방향마다 $x_0$ 예측과 $u$ 예측의 혼합 비율 $m_i \in [0,1]$을 두고, 이 값을 생성기와 함께 속도 공간 흐름 정합(flow matching) 손실로 학습한다. 또 파라미터화와 무관하게 JiT 계열 생성 이미지에 남는 고주파 결손을 ConvRefiner로 메운다. ConvRefiner는 확산 백본을 얼린 채 적대적 손실로 사후(post-hoc) 학습하는 경량 합성곱 모듈이다.

## 16×16 픽셀 패치에서 x0 예측과 속도 예측이 부딪히는 지점

잠재 확산 모델(latent diffusion model, LDM)은 별도로 학습한 오토인코더의 잠재 공간에서 동작한다. 논문은 이 구조의 한계를 두 가지로 정리한다. 압축에 손실이 따르므로 복원이 원본에 충실하지 않다. 또 오토인코더는 뒤에 붙을 생성 목적을 모른 채 따로 학습된다. JiT는 픽셀 공간으로 돌아가면서 시퀀스 길이를 큰 패치로 관리한다. 16×16 패치화는 공간 16배 압축 VAE 뒤에 1×1 잠재 패치화를 붙인 경우와 같은 수의 토큰을 만든다. 대신 토큰 하나가 원시 픽셀의 고차원 블록을 통째로 모델링해야 한다. 부록의 텍스트-이미지 설정 설명에 따르면 16×16 픽셀 패치화는 768차원 토큰을 만든다. 논문은 여기서 두 가지 질문을 던진다. 이런 고차원 패치에 맞는 예측 파라미터화는 무엇인가. 큰 패치를 쓰는 바닐라 트랜스포머가 미세한 이미지 디테일을 충실히 모델링할 수 있는가. 앞의 질문은 MFlow로, 뒤의 질문은 ConvRefiner로 이어진다.

논문은 SiT·JiT의 선형 보간(rectified flow) 규약을 쓴다. 데이터 $x_0 \sim p_{\text{data}}$와 잡음 $\epsilon \sim \mathcal N(0, I)$가 모두 $\mathbb R^D$에 있을 때 다음과 같다.

$$
x_t = t\,x_0 + (1-t)\,\epsilon, \qquad u(x_t, t) = \mathbb E\!\left[\tfrac{dx_t}{dt}\,\middle|\,x_t\right] = \mathbb E[x_0 - \epsilon \mid x_t]
$$

생성 과정은 $t=0$의 순수 잡음에서 $t=1$의 깨끗한 신호로 확률 흐름 ODE를 적분한다. 이후 $1-t$로 나누는 모든 항은 $t=1$이 깨끗한 끝점이라는 이 방향을 전제한다.

$\epsilon$·$u$·$x_0$ 예측은 대수적으로 서로 바꿀 수 있지만 조건(conditioning)이 다르다. JiT가 $x_0$를 택한 근거는 매니폴드 가정이다. 깨끗한 데이터는 저차원 매니폴드 근처에 놓이지만 잡음과 속도는 주변 공간 전체에 퍼져 있다. 그래서 입력 차원보다 표현 폭이 작은(undercomplete) 네트워크에는 $x_0$ 예측이 더 쉽다. 논문이 인용한 JiT의 결과에 따르면, [EDM](/posts/edm/)식 입출력 전처리(preconditioning)는 바닐라 트랜스포머로 고차원 픽셀 패치를 다룰 때 $x_0$ 예측보다 크게 뒤진다. 하지만 샘플링에는 결국 속도가 필요하다. $x_0$ 예측을 $u$로 바꾸는 변환은 잡음이 적은 구간, 즉 $t \to 1$에서 조건이 나빠진다. 정량적인 형태는 아래 속도 복원 절에서 다룬다.

AsymFlow(Chen et al., 2026a)는 이 두 성질을 PCA 부분공간으로 나눈다. 데이터 패치의 정규직교 PCA 고유벡터를 $U = [v_1, \dots, v_D]$로 두고, 분산은 $\lambda_1 \ge \dots \ge \lambda_D$로 정렬한다. 상위 $r$개 방향 $A = U_{:,1:r}$($A^\top A = I_r$)로 사영 $P = AA^\top$을 만들면 $P^2 = P$, $(I-P)P = 0$이다. 예측 타깃은 다음과 같다.

$$
u_A = x_0 - P\epsilon
$$

$P$가 사영이므로 부분공간 안에서는 $Pu_A = P(x_0 - \epsilon) = Pu$, 즉 속도가 된다. 여집합에서는 $(I-P)u_A = (I-P)x_0$, 즉 깨끗한 신호가 된다. 각 PCA 방향은 속도($i \le r$)와 $x_0$($i > r$) 중 하나로만 처리된다. 논문은 이 설계의 한계를 다음처럼 지적한다.

- 랭크 $r$은 데이터셋과 모달리티마다 달라서 학습 스윕으로 정해야 한다. AsymFlow는 $r$을 맞추는 데 6번의 학습이 필요했다.
- 분산이 큰 상위 방향에 잡음 항을 배정하는 선택 자체가 임의적이다. ImageNet B 규모 모델에서 PCA[9:16]에 잡음 항을 배정한 쪽이 PCA[1:8]보다 FID가 낮았다(3.54 대 3.59).
- 이진 컷오프는 해석에는 도움이 되지만 필수는 아니다. 방향별 연속 가중치로 자연스럽게 확장할 수 있다.

k-Diff(Jin & Wang, 2026)는 $x_0$와 $u$ 사이의 보간 계수를 학습하지만, 그 계수 하나를 표현 전체가 공유한다. 논문에 따르면 k-Diff는 선호되는 파라미터화가 픽셀 표현과 잠재 표현에서 다르다는 점을 보였지만, 공유 계수로는 표현 안의 방향별 차이를 반영하지 못하고 유효 잡음 차원도 줄이지 못한다. MFlow는 AsymFlow처럼 방향마다 다른 처리를 하되, 이진 컷오프 대신 연속 가중치를 두고 그 값을 학습으로 정한다.

## PCA 방향마다 x0와 속도 예측을 섞는 등급 타깃

이후 식에서 쓰는 기호는 다음과 같다.

| 기호 | 정의 | 역할 |
|---|---|---|
| $x_0, \epsilon \in \mathbb R^D$ | 데이터 패치 벡터, 표준정규 잡음 | 보간의 두 끝점 |
| $t \in [0,1]$ | 시간, $t=1$이 깨끗한 끝점 | 보간 비율 |
| $U = [v_1,\dots,v_D]$, $\lambda_i$ | 고정 patch-PCA 기저와 방향별 분산 | 타깃을 방향별로 나누는 좌표계 |
| $\tilde x := U^\top x$ | PCA 좌표, $\tilde x_i = v_i^\top x$ | 방향별 스칼라 연산의 대상 |
| $m_i \in [0,1]$ | 방향 $i$의 이득(gain) | 1이면 $u$ 예측, 0이면 $x_0$ 예측 |
| $M$ | $U\,\mathrm{diag}(m)\,U^\top$ | 등급 연산자 |
| $u_G$ | $x_0 - M\epsilon$ | 네트워크가 직접 출력하는 타깃 |
| $\Delta_i(t)$ | $(1-t) + t\,m_i$ | 속도 복원의 분모 |

MFlow는 AsymFlow의 이진 사영 $P$를 대칭 등급 연산자로 바꾼다.

$$
M = U\,\mathrm{diag}(m_1, \dots, m_D)\,U^\top, \qquad m_i \in [0,1], \qquad M v_i = m_i v_i \qquad (1)
$$

$$
u_G = x_0 - M\epsilon \qquad (2)
$$

$M$은 모든 $m_i$가 $\{0,1\}$에 속할 때만 사영이 된다. 그 밖에서는 $M^2 \ne M$이다. 따라서 공간을 부분공간과 여집합으로 가르지 않고, 방향마다 속도와 데이터의 혼합 비율을 따로 가진다. 식 (1)에서 $U^\top M x = \mathrm{diag}(m)\,U^\top x$이므로 PCA 좌표에서 $M$은 성분별 곱 $(\widetilde{Mx})_i = m_i \tilde x_i$가 된다. 그 결과 등급 타깃(graded target)은 방향마다 분리된다.

$$
\tilde u_{G,i} = \tilde x_{0,i} - m_i\,\tilde\epsilon_i \qquad (3)
$$

방향별 속도는 $\tilde u_i = \tilde x_{0,i} - \tilde\epsilon_i$다. $m_i = 1$이면 타깃이 이 방향의 속도와 같고, $m_i = 0$이면 깨끗한 신호와 같다. AsymFlow는 $m_i = \mathbf 1[i \le r]$인 특수한 경우다. 식 (3)에서 $m_i\tilde\epsilon_i$는 네트워크가 이 방향에서 재현해야 하는 가우시안 잡음의 몫이다. $m_i$를 키우면 뒤에서 볼 속도 복원의 조건은 좋아진다. 그 대가로 유한 용량의 네트워크는 이 방향에서 잡음을 더 많이 재현해야 한다. MFlow는 이 교환을 방향마다 어디서 멈출지 학습으로 정한다.

이득은 정규화 분산 $\hat\lambda_i = \lambda_i / \lambda_{\max}$로 초기화한다.

$$
m_i^{\text{init}} = \frac{\hat\lambda_i}{\hat\lambda_i + c}
$$

$c$는 작은 상수이고, 실험 설정표는 $c = 0.05$를 쓴다. 분산이 큰 방향은 1에 가까운 값(속도 쪽)에서, 분산이 작은 방향은 0에 가까운 값($x_0$ 쪽)에서 출발한다. 기본형은 $m_i = \mathrm{sigmoid}(\phi_i)$로 두고 방향별 로짓 $\phi_i$를 학습한다. 부록 의사코드는 $\phi$를 $\mathrm{logit}(m^{\text{init}})$으로 초기화한다. 저자들은 초깃값을 $[0.05, 0.95]$로 자르며, 자르지 않으면 시그모이드 매개변수화에서 $M$이 발산한다고 설명한다. $\mathrm{logit}(m)$은 $m$이 0이나 1에 가까울수록 절댓값이 커지므로, 이 클램프는 로짓 초기화를 유한하게 유지하는 장치로 읽을 수 있다.

![JiT, 속도 예측, AsymFlow, MFlow의 예측 타깃 구성 비교](/assets/img/posts/rethinking-the-design-space-of-vanilla-pixel-dif/figure3.jpg){: w="700" }
_그림 1. JiT(x0 예측), 속도 예측, AsymFlow(상위 K개 방향만 속도 예측), MFlow(방향별 이득을 0~1 사이에서 학습)의 타깃 구성 (원문 Figure 3)_

연속 이득을 고차원 관측 공간에서도 다룰 수 있는지는 JiT의 장난감 매니폴드 실험을 다시 수행해 확인한다. 2차원 나선을 고정된 임의의 열 직교(column-orthogonal) 사영으로 $D \in \{2, 8, 16, 512\}$차원에 묻는다. 내재 차원은 $d = 2$로 고정한다. 학습에는 은닉 256의 5층 ReLU MLP와 같은 속도 공간 목적함수를 쓴다. 비교 대상은 $x_0$ 예측, 전체 $u$ 예측, $r = d$인 AsymFlow, 정규화 분산 이득을 고정한 MFlow, 같은 초기화에서 이득을 학습한 MFlow다. 전체 $u$ 예측은 $D$가 커질수록 나빠진다. 나머지는 은닉 폭이 입력 차원보다 작은 $D = 512$에서도 나선을 복원한다. 논문이 이 결과에서 끌어내는 결론은 두 가지다. 첫째, 고차원에서 잘 동작하기 위해 이득이 $\{0,1\}$일 필요는 없다. 둘째, 이득 배분을 휴리스틱으로 지정하지 않고 생성기와 함께 끝에서 끝까지 학습할 수 있다.

![2차원 나선을 여러 차원에 묻은 장난감 실험](/assets/img/posts/rethinking-the-design-space-of-vanilla-pixel-dif/figure4.png){: w="600" }
_그림 2. 2차원 나선을 D ∈ {2, 8, 16, 512}차원에 묻은 장난감 실험. 전체 속도 예측만 D가 커질수록 무너진다 (원문 Figure 4)_

## 2×2 선형계로 닫히는 속도 복원과 속도 공간 손실

네트워크는 $u_G$를 출력하지만 샘플러와 손실에는 속도 $u$가 필요하다. 한 PCA 방향에서 전방 보간과 식 (3)은 미지수 $(\tilde x_{0,i}, \tilde\epsilon_i)$에 대한 연립 1차식이다.

$$
\begin{bmatrix}\tilde x_{t,i}\\ \tilde u_{G,i}\end{bmatrix}
=
\begin{bmatrix} t & 1-t\\ 1 & -m_i\end{bmatrix}
\begin{bmatrix}\tilde x_{0,i}\\ \tilde\epsilon_i\end{bmatrix} \qquad (4)
$$

계수 행렬의 행렬식은 $-t\,m_i - (1-t) = -\Delta_i$이다. $\Delta_i = (1-t) + m_i t \ge 1-t > 0$이므로 $t < 1$이면 모든 $m_i \in [0,1]$에서 해가 정확히 구해진다.

$$
\tilde x_{0,i} = \frac{(1-t)\,\tilde u_{G,i} + m_i\,\tilde x_{t,i}}{\Delta_i}, \qquad
\tilde\epsilon_i = \frac{\tilde x_{t,i} - t\,\tilde u_{G,i}}{\Delta_i} \qquad (5)
$$

식 (3)을 $\tilde x_{0,i} = \tilde u_{G,i} + m_i\tilde\epsilon_i$로 바꿔 전방 보간에 넣으면 $\tilde x_{t,i} = t\,\tilde u_{G,i} + \Delta_i\tilde\epsilon_i$가 되므로 식 (5)를 곧바로 검산할 수 있다. 연산자 형태로 쓰면 다음과 같다.

$$
\begin{aligned}
x_0 &= \big[tM + (1-t)I\big]^{-1}\big[(1-t)\,u_G + M x_t\big],\\
u &= \frac{x_0 - x_t}{1-t} = \big[tM + (1-t)I\big]^{-1}\big[u_G - (I - M)\,x_t\big]
\end{aligned}
\qquad (6)
$$

식 (6)의 두 번째 줄은 첫 줄에서 바로 나온다. $x_0 - x_t$의 괄호 안을 정리하면 $(1-t)u_G + Mx_t - (tM + (1-t)I)x_t = (1-t)[u_G - (I-M)x_t]$이고, 양변을 $1-t$로 나누면 된다. $tM + (1-t)I$는 PCA 기저에서 대각(대각 성분 $\Delta_i$)이므로 역행렬을 따로 구할 필요가 없다. 추가되는 연산은 PCA 좌표로의 사영, 방향별 스칼라 연산, 원래 좌표로의 복귀뿐이다.

논문은 $m_i \in \{0,1\}$이면 식 (6)이 AsymFlow의 복원 규칙과 정확히 같아진다고 쓴다. 식 (6)에 $M = P$를 넣어 풀어 보면 $[tP + (1-t)I]^{-1} = P + (I-P)/(1-t)$이므로 다음을 얻는다.

$$
u = P u_A + \frac{(I-P)(u_A - x_t)}{1-t}
$$

부분공간 안에서는 출력이 그대로 속도다. 여집합에서는 $x_0$ 예측을 $(x_0 - x_t)/(1-t)$로 바꾸는 통상의 변환이 적용된다. 원문 3.1절에는 이 복원식의 여집합 항 분자가 $x_t + u_A$로 인쇄되어 있지만, 전방 보간에서 $x_0 - x_t = (1-t)u$이고 여집합에서는 $u_A$가 $x_0$와 같으므로 분자는 $u_A - x_t$가 맞다.

분모 $\Delta_i$는 $x_0$ 예측의 약점을 정량화한다. 순수 $x_0$ 예측에서는 속도를 아래 식 (25)처럼 복원한다. 따라서 $x_0$ 오차 $\delta^x_i = \hat{\tilde x}_{0,i} - \tilde x_{0,i}$는 식 (26)처럼 증폭된다.

$$
\hat{\tilde u}_i = \frac{\hat{\tilde x}_{0,i} - \tilde x_{t,i}}{1-t} \quad (25), \qquad
\hat{\tilde u}_i - \tilde u_i = \frac{\delta^x_i}{1-t} \quad (26)
$$

$t \to 1$에서 이 배율은 발산한다. MFlow에서는 대응 관계가 다음과 같다.

$$
\hat{\tilde u}_i - \tilde u_i = \frac{\hat{\tilde u}_{G,i} - \tilde u_{G,i}}{\Delta_i(t)}, \qquad \Delta_i(t) = (1-t) + t\,m_i \qquad (27)
$$

$m_i = 0$이면 $x_0$ 예측과 같은 $1/(1-t)$ 증폭이 남는다. $m_i > 0$이면 $\lim_{t\to1}\Delta_i(t) = m_i$이므로 그 방향에서는 끝점 특이성이 사라진다. 논문은 이 이점이 "타깃 예측 오차가 비슷하다면"이라는 조건 아래에서 성립한다고 밝힌다. $m_i$를 키우면 식 (3)의 잡음 몫이 커져 타깃 자체가 어려워진다. 즉 조건 개선과 타깃 복잡도는 서로 반대 방향으로 움직인다.

학습에서는 복원한 속도를 표준 흐름 정합 타깃과 비교한다.

$$
\mathcal L(\theta) = \mathbb E_{x_0, \epsilon, t}\Big[w(t)\,\big\|\hat u(\hat u_G; x_t, t) - (x_0 - \epsilon)\big\|_2^2\Big] \qquad (7)
$$

$M$은 전방 과정과 수송 타깃 $u$를 바꾸지 않는다. 바뀌는 것은 네트워크 회귀 타깃의 좌표별 조건뿐이다. 이득 $\phi$는 생성기 파라미터와 함께 식 (7)의 그래디언트로 학습된다. 필요하면 예측한 깨끗한 신호에 LPIPS 손실을 더한다. 샘플링은 식 (6)의 $u$를 써서 $\dot x = u$를 Euler 또는 Heun으로 $t: 0 \to 1$ 방향으로 적분한다. 부록 A.2의 의사코드를 학습 경로 위주로 줄이고, 본문 ablation에서 설명한 초기화 클램프를 주석으로 덧붙이면 다음과 같다.

```python
# U: (D, D) 고정 patch-PCA 기저(열 = 고유벡터), lam: (D,) 방향별 분산
# phi: (D,) 학습되는 이득 로짓, m_i = sigmoid(phi_i)
# to_patch_coeffs / to_img: 패치 토큰 배치 <-> 패치 벡터 변환, t_eps: 하한 상수
# cond: 클래스 또는 텍스트 조건

def init_gains(lam, c=0.05):
    lam_n = lam.clamp(min=0) / lam.clamp(min=0).max()   # 정규화 분산, 최댓값 1
    return lam_n / (lam_n + c)    # [0.05, 0.95]로 자른 뒤 phi = logit(이 값)으로 초기화

def recover_velocity(out, x_t, t, m):                   # 식 (5), (6)
    omt   = clamp_min(1 - t, t_eps)                     # 1 - t
    cu    = to_patch_coeffs(out) @ U                    # 네트워크 출력(u_G 근사)의 PCA 좌표
    cx    = to_patch_coeffs(x_t) @ U                    # x_t의 PCA 좌표
    denom = clamp_min(omt + m * t, t_eps)               # Delta_i
    x0_hat = to_img(((omt * cu + m * cx) / denom) @ U.T)
    return (x0_hat - x_t) / omt                         # u = (x0 - x_t) / (1 - t)

def training_loss(net, x0, t):
    eps = randn_like(x0)
    x_t = t * x0 + (1 - t) * eps                        # t = 1이 깨끗한 끝점
    m = sigmoid(phi)
    u_pred = recover_velocity(net(x_t, t, cond), x_t, t, m)
    return weight(t) * mse(u_pred, x0 - eps)            # 식 (7): u_G가 아니라 u 공간에서 비교
```

구현에서 어긋나기 쉬운 곳은 두 군데다. 첫째는 손실을 거는 공간이다. 네트워크 출력이 $u_G$의 근사라고 해서 $u_G$에 직접 MSE를 걸면 이득이 엉뚱한 방향으로 학습된다. 그 이유는 다음 절에서 다룬다. 둘째는 끝점 근처의 분모다. $\Delta_i \ge 1-t$는 $t < 1$에서만 양수를 보장한다. $m_i$가 0에 가깝고 $t$가 1에 가까우면 분모가 0에 접근하므로, 의사코드는 $1-t$와 $\Delta_i$ 모두에 하한을 건다. 평가 설정에도 샘플링 시 속도 복원 클램프 $\sigma_{\min}$이 별도 하이퍼파라미터로 있다. MFlow는 모든 설정에서 0.04를 썼고, 영상·텍스트-이미지 JiT는 $10^{-5}$를 썼다(원문 Table 8). 도메인별 MFlow 관련 설정은 다음과 같다(원문 Table 7).

| 설정 | ImageNet 256 | UCF-101 (16×128²) | 텍스트-이미지 |
|---|---|---|---|
| 패치 / 시퀀스 길이 | 16×16 / 256 (+32 in-context) | 4×8×8 / 1024 | 16×16 / 해상도 의존 (512px에서 1024) |
| 고정 비중심(uncentered) PCA 기저 | ImageNet patch-PCA, 16×16 | UCF-101 tubelet-PCA, 4×8×8 | 자연 이미지 patch-PCA, 16×16 |
| 이득 초기화 | $\hat\lambda/(\hat\lambda + c)$, $c = 0.05$ | 같음 | 같음 |
| 이득 학습률 배수 | ×10 | ×1 | ×10 |
| 손실 공간 | $u$ | $u$ | $u$ |
| LPIPS 사용 시 가중치 (VGG, $t \ge 0.3$에서만 적용) | 0.1 | 0.2 (프레임별, 무작위 H/2×W/2 영역) | 0.1 |
| 비교용 AsymFlow 랭크 | $r = 8$ | $r = 8$ | $r = 8$ |

PCA 기저는 AsymFlow의 계산 방식을 따른다. 텍스트-이미지 모델은 ImageNet 모델과 같은 자연 이미지 patch-PCA 기저를 공유한다.

## 등급 타깃을 직접 회귀하면 이득이 x0 쪽으로 새는 이유

$u_G$에 직접 MSE를 거는 대안도 생각할 수 있다.

$$
\mathcal L_G(\theta, \phi) = \mathbb E\Big[w(t)\,\|\hat u_G - u_G\|_2^2\Big] \qquad (9)
$$

타깃 $u_G$가 계산 그래프에서 분리되지 않으므로 이 손실도 이득에 그래디언트를 보낸다. 부록 A.3이 지적하는 문제는 이득이 학습되지 않는다는 점이 아니다. 수송장의 정확도와 무관하게 손실을 줄이는 경로가 생긴다는 점이다.

$x_t = tx_0 + (1-t)\epsilon$, $u = x_0 - \epsilon$(식 (10))을 이용하면 PCA 방향 $i$의 등급 타깃을 다음처럼 다시 쓸 수 있다.

$$
\tilde u_{G,i} = (1 - m_i)\,\tilde x_{t,i} + \Delta_i(t)\,\tilde u_i, \qquad \Delta_i(t) := (1-t) + t\,m_i \qquad (11)
$$

우변을 전개하면 $\tilde x_{0,i}$의 계수는 $(1-m_i)t + (1-t) + t m_i = 1$이고, $\tilde\epsilon_i$의 계수는 $(1-m_i)(1-t) - \Delta_i(t) = -m_i$이다. 따라서 식 (3)과 같다. 네트워크 예측에서 복원한 속도는 다음과 같다.

$$
\hat{\tilde u}_i = \frac{\hat{\tilde u}_{G,i} - (1-m_i)\,\tilde x_{t,i}}{\Delta_i(t)} \qquad (12)
$$

식 (12)를 $\hat{\tilde u}_{G,i}$에 대해 풀고 식 (11)을 빼면 오차 관계가 나온다.

$$
\hat{\tilde u}_{G,i} - \tilde u_{G,i} = \Delta_i(t)\,\big(\hat{\tilde u}_i - \tilde u_i\big) \qquad (13)
$$

따라서 직접 회귀는 다음과 같다.

$$
\mathcal L_G = \mathbb E\Big[w(t)\sum_i \Delta_i(t)^2\big(\hat{\tilde u}_i - \tilde u_i\big)^2\Big] \qquad (14)
$$

같은 속도 오차라도 $m_i$와 $t$에 따라 다른 벌점을 받는다.

지름길은 등가 예측기 족으로 드러난다. 고정된 속도 예측기 $\bar{\tilde u}_i(x_t, t)$가 있을 때, 각 $m_i$에 대해 다음 등급 예측을 정의한다.

$$
\hat{\tilde u}^{(m_i)}_{G,i} = (1 - m_i)\,\tilde x_{t,i} + \Delta_i(t)\,\bar{\tilde u}_i \qquad (17)
$$

이를 식 (12)에 넣으면 복원 결과는 $m_i$와 무관하게 항상 $\bar{\tilde u}_i$다(식 (18)). 이 족을 따라 $m_i$를 바꿔도 복원된 수송장은 그대로다. 그런데 직접 회귀 손실은 다음과 같고,

$$
\ell_{G,i}(m_i) = w(t)\,\Delta_i(t)^2\big(\bar{\tilde u}_i - \tilde u_i\big)^2 \qquad (19)
$$

$\partial\Delta_i/\partial m_i = t$이므로 미분은 다음과 같다.

$$
\frac{d\ell_{G,i}}{dm_i} = 2w(t)\,t\,\Delta_i(t)\big(\bar{\tilde u}_i - \tilde u_i\big)^2 \ge 0 \qquad (20)
$$

$t > 0$이고 복원 속도에 오차가 있으면, $m_i$를 줄이는 것만으로 수송장은 그대로 둔 채 손실이 줄어든다. 직접 회귀는 더 정확한 수송장을 배우지 않고 타깃을 $x_0$ 쪽으로 옮겨서도 손실을 낮출 수 있다. 논문은 이것이 모든 미니배치 그래디언트가 $m_i$를 줄인다는 뜻은 아니라고 선을 긋는다. 결합 최적화 문제 안에 수송 정확도와 무관한 손실 감소 방향이 존재한다는 뜻이다.

이진 AsymFlow에 대입하면 문제가 더 구체적으로 보인다. $\Delta_i(t)^2$는 $m_i = 1$에서 1이고, $m_i = 0$에서 $(1-t)^2$이다(식 (21)). 직접 회귀는 $x_0$ 예측 부분공간의 속도 오차에 $(1-t)^2$을 곱해 벌점을 매기므로, $t \to 1$ 근처에서는 이 오차가 거의 벌점을 받지 않는다. 그런데 바로 그 오차가 속도로 변환될 때 식 (26)의 $1/(1-t)$로 증폭된다.

MFlow가 쓰는 속도 공간 손실은 식 (13)에 의해 다음처럼 바꿔 쓸 수 있다.

$$
\mathcal L_u(\theta,\phi) = \mathbb E\Big[w(t)\sum_i\big(\hat{\tilde u}_i - \tilde u_i\big)^2\Big] \;(22)
= \mathbb E\Big[w(t)\sum_i \frac{\big(\hat{\tilde u}_{G,i} - \tilde u_{G,i}\big)^2}{\Delta_i(t)^2}\Big] \;(23)
$$

복원에서 생기는 역배율이 등급 타깃의 인위적인 $\Delta_i^2$ 배율을 상쇄한다. 식 (17)의 족을 따라서는 $\frac{d}{dm_i}\big[w(t)(\bar{\tilde u}_i - \tilde u_i)^2\big] = 0$이다(식 (24)). 이득은 여전히 학습된다. 다만 네트워크가 마주하는 조건과 유한 용량 근사 문제를 바꾸는 경로로만 손실에 영향을 주고, 타깃 크기를 줄이는 방식으로는 손실을 낮출 수 없다. ImageNet B 규모 ablation에서 $u$ 손실 대신 $u_G$ 손실로 학습하면 FID가 3.66에서 4.88로 나빠졌다. 논문은 이 결과를 위 지름길, 즉 이득을 $x_0$ 쪽으로 줄일 동기로 설명한다.

## ImageNet 256×256에서 LPIPS 유무가 뒤집은 순위

B 규모 비교(원문 Table 2)의 수치는 모두 JiT-B의 기본 평가 설정으로 계산한 FID다. 기본 설정은 Heun 50 스텝, CFG 2.9, CFG 구간 [0.10, 1.0], $\sigma_{\min} = 0.04$다. 평가 하이퍼파라미터를 고정한 목적은 학습 목적의 효과만 분리하는 데 있다.

| 방법 (B/16) | FID↓ LPIPS 없음 | FID↓ LPIPS 있음 |
|---|---|---|
| JiT-B/16 | 3.70 | 3.42 |
| AsymFlow-B/16 | 3.59 | 3.40 |
| MFlow-B/16 | 3.74 | 3.33 |

LPIPS가 없으면 AsymFlow가 가장 낮고 MFlow가 가장 높다. PixelGen을 따라 LPIPS를 더하면 세 모델이 모두 좋아지고 순서가 바뀌어 MFlow가 가장 낮아진다. 따라서 B 규모에서 MFlow가 앞서는 결과는 LPIPS를 함께 쓸 때 성립한다.

H 규모에서는 세 모델을 LPIPS를 넣고 REPA 없이 처음부터 학습한 뒤, JiT 프로토콜로 모델별 하이퍼파라미터를 조정해 비교한다. 아래는 원문 Table 3의 바닐라 트랜스포머 그룹이다.

| 방법 | 예측 대상 | 파라미터 | GFLOPs | FID↓ |
|---|---|---|---|---|
| PixelFlow-XL/4 | $x_0 - \epsilon$ | 677M | 5818 | 1.98 |
| PixelGen-XL/16 | $x_0$ | 676M | 260 | 1.83 |
| PixelREPA-H/16 | $x_0$ | 953M | 363 | 1.81 |
| JiT-H/16* | $x_0$ | 953M | 363 | 1.82 |
| AsymFlow-H/16* | $x_0 - P\epsilon$ | 953M | 363 | 1.79 |
| MFlow-H/16* | $x_0 - M\epsilon$ | 953M | 363 | 1.81 |

`*`는 저자들이 직접 학습하고 모델별로 조정한 결과다. Heun 50 스텝, $\sigma_{\min} = 0.04$에서 CFG는 JiT 2.50, AsymFlow 2.20, MFlow 2.35를 썼다. 파라미터 수와 GFLOPs가 같은 세 모델에서 AsymFlow가 근소하게 앞선다. 저자들은 그 이유가 AsymFlow가 ImageNet에 맞춰 많이 조정되었기 때문이라는 가설을 제시하고, MFlow는 파라미터화 탐색 없이 이 수준에 도달했다는 점을 강조한다. 같은 표에서 스킵 연결이나 디코더 헤드를 가진 계층형 모델은 더 낮은 FID를 보고한다(SiD2 U-ViT/1 1.38, PixelDiT-XL/16 1.61, DeCo-XL/16 1.62). 이 논문의 비교 축은 백본 구조를 고정한 상태에서의 예측 파라미터화다.

MFlow의 설계 선택은 ImageNet B 규모에서 따로 확인했다.

| 비교 축 | 변경 전 FID | 변경 후 FID |
|---|---|---|
| 손실 공간: $u$ → $u_G$ | 3.66 | 4.88 |
| 이득 초기화: 'asym8' → 정규화 분산 | 3.84 | 3.80 |
| 이득 학습률 배수 상향 (최종 ×10) | 3.80 | 3.74 |

손실 공간이 결과를 가장 크게 흔들고, 초기화와 학습률의 영향은 작다. 정규화 분산 초기화는 효과가 작지만 PCA 분산에 더 매끄럽게 의존한다는 이유로 기본값이 되었다. 최종 기본 설정은 정규화 분산 초기화, $u$ 공간 손실, 학습률 배수 ×10을 적용한 학습 가능한 $M$이다.

## UCF-101 영상과 1.1B·13B MoE 텍스트-이미지로 옮긴 MFlow

영상 실험은 UCF-101에서 128×128 해상도, 16프레임 클립의 클래스 조건 생성을 다룬다. 패치는 시간 4, 공간 8×8인 4×8×8이고 토큰 수는 1024다. 부록에 따르면 공간 패치는 8×8이 16×16보다 나았다. 지표는 FVD@10K다. 평가 비용이 크기 때문에 먼저 FVD@2K 격자 탐색으로 CFG와 $\sigma_{\min}$의 범위를 좁히고, 그 주변에서 FVD@10K를 계산했다. 샘플러는 Heun 100 스텝이다.

| B 규모 방법 (원문 Table 4) | FVD↓ |
|---|---|
| WAN-VAE2.1-1.3B(4×8×8) + latent-DiT-B/1×1×1 | 169 |
| Video JiT-B/4×8×8 | 152 |
| Video AsymFlow-B/4×8×8 | 126 |
| Video MFlow-B/4×8×8 | 122 |

| L 규모 방법 (원문 Table 5 일부) | 생성기 파라미터 | 토큰 수 | FVD↓ |
|---|---|---|---|
| LARP | 343M | 1024 | 102 |
| NeRV-Diffusion-L | 467M | 128 | 97 |
| Video JiT-L/4×8×8 | 458M | 1024 | 111 |
| Video AsymFlow-L/4×8×8 | 458M | 1024 | 98 |
| Video MFlow-L/4×8×8 | 458M | 1024 | 97 |
| + 사후 Framewise-LPIPS | 458M | 1024 | 94 |

B 규모에서 MFlow는 같은 패치 설정의 JiT·AsymFlow, 그리고 WAN2.1 VAE 기반 잠재 DiT보다 FVD가 낮다. L 규모에서도 JiT·AsymFlow보다 낮다. MFlow에 Framewise-LPIPS를 붙여 학습 에폭의 10%만큼 추가로 사후 학습한 모델이 표에서 가장 낮다. 다만 Framewise-LPIPS를 처음부터 넣으면 영상 생성이 오히려 나빠졌다. 처음부터 LPIPS를 넣어 이득을 본 ImageNet과는 반대 결과다. 학습 가능한 이득 자체의 효과는 B 규모의 별도 비교(원문 Table 9)에서 볼 수 있다. 고정 이득은 FVD 169.4, 학습 이득은 155.5였다. 이 비교는 평가 스윕 없이 기본 샘플링 설정을 쓴 것이므로 위 표의 조정된 FVD와 직접 비교할 수 없다.

텍스트-이미지 모델은 가중치 없는 PixelVAE 잠재(16×16 픽셀 패치화 → 768차원 토큰) 위에서 동작하는 MMDiT다. 텍스트 인코더로는 고정된 Qwen3-VL-8B를 쓴다. 약 9억 장(256/512 다중 해상도)으로 사전학습한 뒤, 미적 기준으로 거른 3,350만 장으로 4K 스텝 SFT를 한다. 통제 비교는 JiT, AsymFlow($r = 8$), MFlow를 같은 1.1B MMDiT-L/16 백본과 같은 SFT 설정에 맞춘 것이다. 13B MoE(활성 2.9B) XXL 모델은 MFlow를 더 큰 규모로 확장한 결과다. 평가는 모델별 탐색 없이 하나의 샘플러(DDIM 50 스텝, CFG 3.0)를 공유한다. 원문 Table 8에 따르면 $\sigma_{\min}$만은 JiT-L이 $10^{-5}$이고 나머지가 0.04다.

| 모델 (원문 Table 6 일부) | 파라미터 | GenEval↑ | DPG↑ | PRISM↑ |
|---|---|---|---|---|
| PixelDiT-T2I | 1.3B | 0.7359 | 84.58 | 69.6 |
| DeCo-XXL/16 | 1.1B | 0.8600 | 81.96 | 66.5 |
| MiniT2I-L/16 | 912M | 0.8822 | 84.66 | 72.9 |
| MMDiT (JiT)-L/16-SFT | 1.1B | 0.8839 | 84.65 | 73.6 |
| MMDiT (Asym8)-L/16-SFT | 1.1B | 0.8832 | 84.61 | 73.9 |
| MMDiT (MFlow)-L/16-SFT | 1.1B | 0.8843 | 84.70 | 73.9 |
| MMDiT (MFlow)-XXL/16-SFT | 13B-MoE (2.9B active) | 0.8898 | 86.10 | 75.2 |
| + ConvRefiner | 13B-MoE (2.9B active) | 0.8896 | 86.16 | 75.4 |

파라미터 수는 텍스트 인코더를 뺀 이미지 생성 모델 기준이다. 통제 비교인 L/16 세 행은 세 지표 모두에서 차이가 작다. 논문은 이 규모에서 세 파라미터화가 비슷하다고 하면서도 MFlow가 모든 벤치마크에서 가장 좋다고 쓰는데, PRISM에서는 Asym8과 같은 값이다. XXL MoE 모델은 정제기 유무와 관계없이 세 지표 모두에서 표의 다른 모델보다 높고, 학습 스텝에 따른 점수 추이는 원문 Figure 10에 있다. 저자들은 규모를 키울 때 학습된 파라미터화 자체가 달라진다는 점(다음 절)을 근거로, MFlow가 수동 조정 없이 늘어난 용량을 활용한다고 주장한다.

## 학습된 M-곡선에 드러난 속도 예산과 방향 배치

이득을 학습하므로 학습 결과 자체가 분석 대상이 된다. 논문은 PCA 분산이 큰 순서로 $m_i$를 늘어놓은 그래프를 M-곡선(M-curve)이라 부른다. 곡선 전체가 얼마나 위에 있는지는 부드러운 속도 랭크(soft velocity rank) 하나로 요약할 수 있다.

$$
r_{\text{eff}} := \mathrm{tr}(M) = \sum_i m_i \qquad (28)
$$

순수 $x_0$ 예측은 0, 전체 $u$ 예측은 $D$, 랭크 $r$ AsymFlow는 $r$이다. MFlow에서는 이 값이 학습되는 연속값이다. 축별로 학습된 곡선은 다음과 같이 달라졌다.

- (a) ImageNet: LPIPS를 넣으면 선두 몇 방향을 제외한 거의 모든 방향이 $x_0$ 쪽으로 내려간다. 이 설정에서 FID도 좋아졌다(위 B 규모 표).
- (b) 영상: 무시할 수 없는 이득을 가진 방향의 수가 이미지보다 더 줄었다. 선호되는 파라미터화가 도메인마다 다르다는 근거다.
- (c) RAEv2: $x_0$ 예측을 쓰는 잠재 모델에서는 이득이 거의 0으로 붕괴해, 사실상 순수 $x_0$ 파라미터화로 돌아간다.
- (d) 텍스트-이미지: 1B에서 13B MoE로 용량을 키우면 더 많은 방향이 $u$ 쪽으로 이동한다.

![축별로 학습된 M-곡선](/assets/img/posts/rethinking-the-design-space-of-vanilla-pixel-dif/figure12.png){: w="800" }
_그림 3. 학습된 M-곡선. (a) ImageNet MFlow-H의 LPIPS 유무, (b) 영상 MFlow-L의 Framewise-LPIPS 유무, (c) RAEv2 잠재, (d) 텍스트-이미지 1B와 13B MoE. 회색 점선은 정규화 분산 초기화다 (원문 Figure 12)_

RAEv2 비교(원문 Table 10)는 ImageNet에서 80 에폭 학습한 H 규모 모델의 결과다.

| 방법 | FID↓ |
|---|---|
| RAEv2 | 1.05 |
| RAEv2 + Asym8 | 1.08 |
| RAEv2 + MFlow | 1.09 |

순수 $x_0$가 가장 낮고, 학습된 MFlow는 1.09로 세 설정 중 가장 높다. 선두 8개 방향에 속도 예측을 강제한 Asym8은 1.08이다. 논문은 Asym8과 순수 $x_0$의 차이가 작다는 점을 속도 예측이 낫다는 근거로 보지 않는다. $x_0$를 강하게 선호하는 표현에서도 작은 속도 부분공간은 적은 비용으로 수용된다는 근거로 해석한다. 저자들은 (c)와 (d)를 묶어, 모델 용량은 감당할 수 있는 속도 예측의 양, 즉 속도 예산에 영향을 주고, 데이터 표현과 학습 목적은 그 예산을 어느 방향에 배분할지를 정한다고 해석한다.

예산이 $N$개 방향으로 제한될 때 선두 PCA 방향이 기본 선택이 되는 이유는 분산으로 설명한다.

$$
\mathrm{Var}(\tilde x_{0,i}) = \lambda_i, \qquad \mathrm{Var}(\tilde\epsilon_i) = 1 \qquad (29)
$$

$\lambda_i$는 $i$가 커질수록 작아지지만 등방 잡음의 분산은 모든 방향에서 같다. 그래서 속도 타깃 $\tilde x_{0,i} - \tilde\epsilon_i$는 뒤쪽 방향일수록 잡음이 지배한다. 한정된 속도 예산을 분산이 큰 방향에 두면 잡음 예측 부담이 주된 데이터 부분공간에 모인다. 분산이 작고 대부분 매니폴드 밖에 있는 방향들은 $x_0$ 예측에 가깝게 남는다. 같은 배분은 데이터 변동의 큰 몫을 가진 방향에서 끝점 근처의 조건도 개선한다. 정규화 분산 초기화는 이 사전 지식을 반영한 것이다. 다만 논문은 이 순서를 보편 규칙이 아니라 초기화 단계의 사전 지식으로 본다. 앞의 PCA[9:16] 사례와 LPIPS가 만든 비단조 곡선이 반례다.

부록 A.4에 따르면 LPIPS 없이 학습한 이득은 PCA 분산을 따라 대략 단조 감소하며, 이는 초기화와도 맞는다. LPIPS를 넣으면 선두 이득이 비단조가 된다. 0부터 세면 PC0·PC1은 높고, PC2–PC3에서 크게 꺼졌다가, PC4에서 다시 오른다. PC4의 분산은 3.74로 PC2(9.41)와 PC3(7.93)보다 작으므로 분산 순서만으로는 이 패턴이 설명되지 않는다. 비중심 patch-PCA의 선두 고유벡터를 RGB 패치로 그려 보면 PC0은 패치 전체의 저주파 톤이고, PC1은 거의 균일한 색 성분이다. PC2–PC3은 세로·가로 공간 기울기이고, PC4는 다시 거의 균일한 색 성분이다. 즉 "패치 전역, 패치 전역, 공간, 공간, 패치 전역"의 순서가 학습된 "높음, 높음, 낮음, 낮음, 높음"과 겹친다. 강한 색 변화를 담지만 공간적으로 균일하지 않은 뒤쪽 방향들은 같은 이득 상승을 받지 않는다. 따라서 이 패턴은 색 자체보다 패치 전역 변화와 공간 패턴을 구분하는 쪽에 가깝다.

![비중심 patch-PCA의 선두 고유벡터](/assets/img/posts/rethinking-the-design-space-of-vanilla-pixel-dif/figure13.png){: w="800" }
_그림 4. 비중심 16×16×3 patch-PCA의 선두 64개 고유벡터를 RGB 패치로 나타낸 것. λ는 각 방향의 분산이며, 고유벡터 부호는 임의적이다 (원문 Figure 13)_

저자들이 제시하는 설명은 제곱오차 회귀의 조건부 평균 성질이다. 유한 용량 모델에서 $x_0$에 가까운 파라미터화는 불확실한 성분을 조건부 평균 쪽으로 수축시킬 수 있다. 공간 성분에서는 이 수축이 국소 기울기나 질감을 흐리는 정도에 그친다. 반면 패치 전역 성분에서는 패치 전체의 밝기·대비·색을 일관되게 바꾼다. LPIPS는 복원한 깨끗한 이미지에 걸리므로 이런 지각적으로 일관된 이동에 더 큰 비용을 매길 수 있다. 그 결과 패치 전역 모드에 속도 성분이 더 남는다는 해석이다. 논문은 통제 비교로 확인한 범위를 명시한다. LPIPS가 비단조 곡선을 만든다는 사실과 높은 이득이 패치 전역 모드와 겹친다는 사실까지다. 평균 회귀 설명은 개연성 있는 해석일 뿐, ablation으로 확립된 인과 기제가 아니다.

## 0.5–0.7 cycles/pixel 대역이 비는 JiT 계열 생성 이미지

JiT의 최소 구조에는 미세 신호를 전담하는 경로가 없다. 논문이 예로 드는 다른 픽셀 확산 모델들은 스킵 연결([U-ViT](/posts/u-vit/), [simple diffusion](/posts/simple-diffusion/) 계열)이나 병렬 정제 네트워크(DiP, PixelDiT)를 둔다. 저자들은 이 차이가 생성 이미지의 주파수 분포에 흔적을 남기는지 방사 평균 파워 스펙트럼(radially averaged power spectrum, RAPS)으로 확인한다. 픽셀 격자에서 가로·세로 주파수는 각각 최대 0.5 cycles/pixel이다. 방사 평균의 반지름 주파수는 대각선 방향까지 포함하므로 $\sqrt{0.5^2 + 0.5^2} \approx 0.707$에 이른다. 측정 절차(부록 A.6)는 다음과 같다.

1. 이미지를 휘도 $Y = 0.299R + 0.587G + 0.114B$로 바꾼다.
2. 평균을 빼서 DC 성분을 없애고, 분리 가능한 2D Hann 창을 곱해 경계 누설을 줄인다.
3. 2D DFT의 크기 제곱을 구해 중앙으로 옮기고(fftshift), 같은 반지름 $\|f\|$의 모든 방향에 대해 평균해 반지름 주파수(cycles/pixel)의 1D 프로파일을 얻는다.
4. 4000장에 대해 이 프로파일을 평균해 분포의 RAPS로 쓴다.

JiT 구조를 공유하는 저자들의 모델은 파라미터화와 무관하게 0.5–0.7 대역의 파워가 부족했다. 반면 [DiT](/posts/dit/)·REPA-E의 VAE 복원과 생성, 그리고 픽셀 수준 경로를 가진 PixelDiT의 생성에서는 이 결손이 나타나지 않았다. 저자들은 이를 근거로 결손이 JiT 백본에 특유한 문제일 수 있다고 본다. 구체적으로는 패치 내부의 국소 연산 없이 16–32배 패치화와 언패치화를 수행하는 구조를 원인 후보로 꼽는다. 같은 현상을 관찰한 동시기 연구도 함께 인용한다.

![JiT 계열 생성 이미지의 RAPS](/assets/img/posts/rethinking-the-design-space-of-vanilla-pixel-dif/figure5.png){: w="600" }
_그림 5. JiT 구조를 공유하는 H 규모 모델(JiT, AsymFlow-8, MFlow) 생성 이미지의 RAPS. 가로축은 정규화 반지름 주파수(cycles/pixel)이고, 0.5 이후 음영 구간에서 세 모델 모두 실제 이미지보다 파워가 낮다 (원문 Figure 5)_

![잠재 모델과 다른 픽셀 확산 모델의 RAPS](/assets/img/posts/rethinking-the-design-space-of-vanilla-pixel-dif/figure6.png){: w="600" }
_그림 6. 잠재 모델(DiT-XL, REPA-E)의 생성, VAE 복원(SD-VAE, E2E-VAE), PixelDiT-XL의 생성은 같은 대역에서 큰 결손이 없고, 조정된 JiT-H만 0.5 이후 아래로 꺾인다. 가로축은 정규화 반지름 주파수다 (원문 Figure 6)_

## 백본을 얼리고 잔차만 학습하는 합성곱 정제기 ConvRefiner

출발점은 두 가지다. 하나는 합성곱 VAE 디코더가 고주파를 복원한다는 위 관찰이다. 다른 하나는 사전학습 VAE의 마지막 몇 층만 적대적 손실로 미세조정해도 국소 디테일이 좋아진다는 선행 결과(Chen et al., 2025a)다. ConvRefiner는 가벼운 합성곱 블록 몇 개를 덧붙이고 이 블록만 사후 학습한다. 정제 비용을 작게 유지하기 위해 JiT 백본은 얼린다. 정제기는 네트워크의 $x$ 예측 위에 더할 잔차를 예측하고, 지각 손실과 적대 손실은 정제된 결과에 건다. $x_0$가 아닌 파라미터화에서는 예측을 먼저 깨끗한 이미지로 바꾼 뒤 잔차를 더한다. MFlow에서는 식 (6)의 $x_0$ 복원이 이 변환이며, 원문 Figure 7의 구조도에는 얼린 백본과 정제기 사이의 'MFlow Solve' 단계로 그려져 있다.

같은 구조도에 따르면 정제기는 기반 예측 $\hat x_0^{\text{base}}$에 3×3 합성곱을 적용한 뒤 잔차 블록 $N$개를 거친다. 각 블록은 GroupNorm–SiLU–3×3 합성곱을 두 번 쌓고, 그 사이에 시간 임베딩을 투영해 더하며, 블록 입력을 출력에 더한다. 블록 뒤에는 GroupNorm–SiLU와 0으로 초기화한 3×3 출력 합성곱이 오고, 그 출력 $\Delta$로 $\hat x_0^{\text{ref}} = \hat x_0^{\text{base}} + \Delta$를 만든다. 출력 합성곱이 0에서 시작하므로 학습 초기의 정제 결과는 기반 예측과 같다.

판별기는 시간 조건부 PatchGAN(NLayerDiscriminator, 3층, ndf=64)이고, 정제된 $\hat x_0$에 hinge 적대 손실을 건다. 학습 배치는 두 종류다.

| 배치 | 시간 표본 | 손실 |
|---|---|---|
| 전 구간 배치 | 전체 $t$ | 흐름 정합 + LPIPS ($t \ge 0.3$) |
| 근접-깨끗 배치 | $t \sim U(0.9, 0.98)$ | GAN (가중치 0.02) + 흐름 정합·LPIPS (0.25배로 감소) |

학습량은 작다. ImageNet에서는 600 에폭 학습한 백본을 얼린 채 30 에폭을 추가로 학습하는데, 논문 표현으로 5%다. 텍스트-이미지에서는 SFT 체크포인트 위에서 5k 스텝을 학습한다.

ImageNet에서는 B·H 두 규모, JiT·MFlow 두 파라미터화 모두에서 정제기를 붙인 뒤 0.5–0.7 대역의 RAPS가 실제 이미지 곡선 근처로 올라왔고, 30 에폭의 사후 학습 동안 FID는 크게 변하지 않았다(원문 Figure 8). H 규모 요약(원문 Table 1)은 다음과 같다. HF-deficit은 실제 이미지 대비 평균 반지름 파워 결손을 dB로 잰 값이다.

| 방법 (ImageNet 256×256) | FID↓ | HF-deficit (dB) |
|---|---|---|
| JiT-H/16 | 1.82 | −6.69 |
| MFlow-H/16 | 1.81 | −6.63 |
| MFlow-H/16 + ConvRefiner | 1.81 | −1.29 |

파라미터화만 다른 위 두 행은 HF-deficit이 −6.69 dB와 −6.63 dB로 비슷하고, ConvRefiner를 붙인 행만 −1.29 dB로 0에 가까워진다. 결손이 파라미터화와 무관하다는 앞 절의 관찰과 맞는 결과다. FID는 정제기 유무와 관계없이 1.81이다.

텍스트-이미지 MFlow-XXL에서도 정제기 없이는 같은 0.5–0.7 대역의 결손이 보였다. 저자들은 ImageNet 결과와 비교해 모델 용량이 커지면서 결손이 다소 완화된 것처럼 보인다고 적는다. ConvRefiner는 이 차이를 메웠고, 생성 예시에서는 나뭇잎 잎맥 같은 미세 질감이 더 선명해졌다(원문 Figure 9). 앞의 텍스트-이미지 표 마지막 두 행에서 보듯 벤치마크 점수는 거의 변하지 않았다.

ablation은 개선이 어디서 오는지를 가른다. 정제기 없이 JiT를 평소대로 5% 더 학습한 대조 실험은 스펙트럼을 개선하지 못했다. 따라서 추가 학습량만으로는 개선을 설명할 수 없다. 블록 수 $b \in \{2, 4, 8\}$과 적대 손실 가중치 $w \in \{0.005, 0.01, 0.02\}$를 바꿔 보면, 적대 손실 없이 정제기만 붙여도 조금 나아진다. 블록 수와 GAN 가중치가 클수록 스펙트럼이 실제 이미지에 가까워진다. 저자들은 가벼운 네트워크를 선호해 $b = 4$, $w = 0.02$를 택했다. 정성 비교(원문 Figure 23)에서는 $b = 8$이 때때로 질감을 과하게 만든다.

정제기 구조를 바꾼 비교에서는 언패치화 층만 미세조정하거나 잔차 어텐션 정제기(Swin식 윈도 어텐션 2블록)를 쓰면 효과가 거의 없었다. 기존 합성곱 정제기인 DiP patch-detailer는 고주파를 개선했고, GAN 손실과 함께 쓰면 실제 스펙트럼을 넘어서기까지 했다. 하지만 기반 JiT의 FID 3.42(원문 Table 2의 LPIPS 학습 JiT-B와 같은 값)를 3.90으로, GAN 손실을 함께 쓰면 4.46으로 악화시켰다. DiP patch-detailer는 모델 출력 외에 $x_t$도 입력으로 받는다. 저자들은 합성곱 계열만 효과를 보인 결과가 합성곱의 편향(bias)을 반영한 것일 수 있다고 추정한다.

![ConvRefiner ablation](/assets/img/posts/rethinking-the-design-space-of-vanilla-pixel-dif/figure11.png){: w="800" }
_그림 7. 왼쪽: 정제기 블록 수(b2·b4·b8)와 GAN 가중치(0.005·0.01·0.02)에 따른 JiT-B 생성 이미지의 스펙트럼. 오른쪽: 정제기 구조 비교. 채택한 합성곱 정제기(conv b4 + GAN) 외에는 DiP patch-detailer만 고주파를 회복하고, 어텐션 정제기와 언패치화 층 미세조정은 기반 모델과 거의 같다 (원문 Figure 11)_

## 학습 손실, 스펙트럼, FID가 서로 어긋나는 지점

저자들이 밝힌 MFlow의 한계는 강한 고정 파라미터화보다 나은 정도가 때로 작다는 점이다. ImageNet H 규모에서는 AsymFlow가 근소하게 앞섰고(1.79 대 1.81), 텍스트-이미지 L 규모에서도 차이가 작았다. 저자들이 제시하는 가능한 원인은 이득과 네트워크 가중치의 결합 최적화다. 속도 타깃은 고정되어 있어도 $M$이 계속 바뀌면 네트워크의 직접 출력 $u_G = x_0 - M\epsilon$이 움직이는 회귀 타깃이 되고, 이득과 네트워크가 서로에 맞춰 함께 적응한다. 같은 속도 공간 목적함수에서 LPIPS를 함께 쓴 ImageNet H 규모 학습 손실은 MFlow가 JiT·AsymFlow보다 약간 낮았고(원문 Figure 14), B 규모에서도 LPIPS 유무와 관계없이 비슷한 경향을 보였다. 그러나 이 낮은 확산 손실이 FID 개선으로 일관되게 이어지지는 않았다. 저자들은 회귀 조건이 개선되어도 분포 수준의 표본 품질이 곧바로 좋아지지 않을 수 있다고 보며, 정확한 원인은 불분명하다고 적는다. 이득을 단계적으로 또는 분리해서 최적화하는 방법은 향후 과제로 남긴다.

ConvRefiner는 스펙트럼 차이를 크게 줄였지만 FID는 거의 바꾸지 않았다. 저자들은 FID가 정제기가 바꾸는 국소 주파수 통계에 상대적으로 둔감하다고 보고, 스펙트럼 충실도와 FID를 서로 대체할 수 없는 상호 보완적 지표로 다뤄야 한다고 쓴다. 회복된 고주파가 지각 품질에 얼마나 기여하는지는 질감에 민감한 지표와 사람 평가로 확인해야 할 문제로 남는다. 현재 근거는 RAPS 곡선, FID, 정성 예시다.

결과의 적용 범위도 실험 조건에 묶여 있다. 클래스 조건 이미지 실험은 ImageNet 256×256, 영상 실험은 UCF-101 128×128·16프레임에서만 수행했다. ImageNet H 규모와 UCF 실험은 모델별로 CFG와 $\sigma_{\min}$을 조정했다. 반면 텍스트-이미지 수치는 공유 샘플러로 얻은 기본 상태의 성능이다. RAEv2 비교는 80 에폭 학습 결과이고, 논문도 그 결론을 "이 표현·모델·학습 예산에서"로 한정한다. 고주파 결손의 원인을 대형 패치화와 패치 내부 국소 연산의 부재로 보는 근거는 여러 모델의 스펙트럼 비교와 정제기 구조 ablation이며, 저자들도 이 원인을 추정 형태로 제시한다.
