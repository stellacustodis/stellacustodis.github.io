---
title: "DanceGRPO: Unleashing GRPO on Visual Generation"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/dancegrpo-unleashing-grpo-on-visual-generation/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, rectified-flow, rlhf, grpo, video-generation]
description: "DanceGRPO는 확산 모델과 정류 흐름의 샘플링을 SDE로 바꿔 GRPO를 적용한 시각 생성 RLHF 방법이다. SDE 정책 유도, 그룹 어드밴티지, 공유 초기 잡음과 실험 결과의 적용 범위를 정리한다."
related: [rectified-flow, ddim, score-sde, deepseek-r1-incentivizes-reasoning-in-llms-throu, proximal-policy-optimization-algorithms, diffusionnft-online-diffusion-reinforcement-with]
paper:
  authors: "Zeyue Xue, Jie Wu, Yu Gao, Fangyuan Kong, Lingting Zhu, Mengzhao Chen, Zhiheng Liu, Wei Liu, Qiushan Guo, Weilin Huang, Ping Luo"
  venue: "arXiv 2025"
  institutions: ["ByteDance", "The University of Hong Kong"]
  url: "https://dancegrpo.github.io/"
  arxiv: "https://arxiv.org/abs/2505.07818"
  code: "https://github.com/XueZeyue/DanceGRPO"
---

DanceGRPO는 언어 모델 강화학습에 쓰이던 GRPO(Group Relative Policy Optimization)를 이미지·비디오 생성 모델의 RLHF로 옮긴 방법이다. 확산 모델(diffusion model)과 [정류 흐름(rectified flow)](/posts/rectified-flow/)의 샘플링을 확률미분방정식(SDE)으로 바꿔 스텝마다 전이 확률을 만들고, 같은 프롬프트와 같은 초기 잡음에서 나온 샘플끼리 보상을 비교해 정책을 갱신한다.

논문은 이 틀로 Stable Diffusion v1.4, FLUX, HunyuanVideo, SkyReels-I2V를 학습했고, 텍스트-이미지, 텍스트-비디오, 이미지-비디오 생성을 다뤘다.

## ODE 샘플러에는 정책 확률이 없다

논문이 지적하는 선행 방법의 제약은 계열마다 다르다. ReFL은 미분 가능한 보상 모델이 필요해 비디오 생성에서 VRAM 효율이 떨어지고, DPO 계열은 시각 품질 향상이 작다. 정책 경사 계열인 DDPO와 DPOK는 보상을 블랙박스로 다룰 수 있지만, 프롬프트 100개 미만 같은 작은 데이터셋을 넘어 규모를 키우면 불안정해지고 비디오 생성에서는 검증되지 않았다. 논문의 Table 1에서 정류 흐름에 적용할 수 없다고 표시된 선행 방법도 DDPO/DPOK뿐이다. 서론은 정류 흐름의 ODE 기반 샘플링이 마르코프 결정 과정(Markov Decision Process, MDP) 정식화와 충돌한다는 점을 해결할 과제로 꼽는다.

DanceGRPO는 DDPO를 따라 디노이징을 MDP로 놓는다. 식 (6)의 구성 요소는 다음과 같다. $\mathbf{c}$는 프롬프트, $\mathbf{z}_t$는 스텝 $t$의 잡음 섞인 잠재 변수, $\delta$는 디랙 델타 분포다.

| MDP 요소 | 정의 |
|---|---|
| 상태 $\mathbf{s}_t$ | $(\mathbf{c}, t, \mathbf{z}_t)$ |
| 행동 $\mathbf{a}_t$ | $\mathbf{z}_{t-1}$ |
| 정책 $\pi(\mathbf{a}_t\mid\mathbf{s}_t)$ | $p(\mathbf{z}_{t-1}\mid\mathbf{z}_t,\mathbf{c})$ |
| 전이 $P$ | $(\delta_{\mathbf{c}}, \delta_{t-1}, \delta_{\mathbf{z}_{t-1}})$, 행동이 정해지면 결정적 |
| 보상 $R$ | $t=0$에서만 $r(\mathbf{z}_0,\mathbf{c})$, 나머지 스텝은 0 |
| 초기 상태 $\rho_0$ | $(p(\mathbf{c}), \delta_T, \mathcal{N}(\mathbf{0},\mathbf{I}))$ |

식 (6)의 $t$는 $T$에서 0으로 내려가는 스텝 번호다. 다음 상태를 $\mathbf{s}_{t+1}$로 적지만 그 안의 잡음 단계는 $t-1$이므로, 코드로 옮길 때 두 인덱스를 섞지 않아야 한다.

이 정의에서 문제가 되는 부분은 정책 $p(\mathbf{z}_{t-1}\mid\mathbf{z}_t,\mathbf{c})$다. 정류 흐름은 데이터 $\mathbf{x}$와 가우시안 잡음 $\boldsymbol{\epsilon}$을 선형 보간하고, 속도 $\mathbf{u}=\boldsymbol{\epsilon}-\mathbf{x}$의 예측값 $\hat{\mathbf{u}}$로 더 낮은 잡음 단계 $s<t$로 이동한다.

$$
\mathbf{z}_t=(1-t)\mathbf{x}+t\boldsymbol{\epsilon}
\tag{3}
$$

$$
\mathbf{z}_s=\mathbf{z}_t+\hat{\mathbf{u}}\cdot(s-t)
\tag{4}
$$

식 (4)에서는 $\mathbf{z}_t$가 정해지면 $\mathbf{z}_s$도 한 점으로 정해진다. 같은 상태에서 다른 행동을 시도할 수 없고, 정책 경사에 필요한 새 정책과 옛 정책의 확률비도 유한한 밀도의 비로 계산할 수 없다. 확산 모델의 [DDIM](/posts/ddim/) 샘플러도 변수를 $\tilde{\mathbf{z}}_t=\mathbf{z}_t/\alpha_t$, $\eta_t=\sigma_t/\alpha_t$로 바꾸면 식 (4)와 같은 형태인 식 (5)로 정리되므로 사정이 같다.

$$
\tilde{\mathbf{z}}_s=\tilde{\mathbf{z}}_t+\text{Network output}\cdot(\eta_s-\eta_t)
\tag{5}
$$

여기서 $\alpha_t$와 $\sigma_t$는 $\mathbf{z}_t=\alpha_t\mathbf{x}+\sigma_t\boldsymbol{\epsilon}$의 데이터 계수와 잡음 계수다. 정류 흐름은 $\alpha_t=1-t$, $\sigma_t=t$인 경우에 해당한다.

## 정류 흐름의 역과정에 잡음을 넣어 가우시안 정책 만들기

논문은 역과정에 브라운 운동 $\mathrm{d}\mathbf{w}$를 더해 확률적 탐색을 만든다. 확산 모델은 식 (7), 정류 흐름은 식 (8)을 쓴다.

$$
\mathrm{d}\mathbf{z}_t=\left(f_t\mathbf{z}_t-\frac{1+\varepsilon_t^2}{2}g_t^2\nabla\log p_t(\mathbf{z}_t)\right)\mathrm{d}t+\varepsilon_t g_t\,\mathrm{d}\mathbf{w}
\tag{7}
$$

$$
\mathrm{d}\mathbf{z}_t=\left(\mathbf{u}_t-\frac{1}{2}\varepsilon_t^2\nabla\log p_t(\mathbf{z}_t)\right)\mathrm{d}t+\varepsilon_t\,\mathrm{d}\mathbf{w}
\tag{8}
$$

$f_t$와 $g_t$는 순방향 SDE $\mathrm{d}\mathbf{z}_t=f_t\mathbf{z}_t\mathrm{d}t+g_t\mathrm{d}\mathbf{w}$의 계수이고, $\varepsilon_t$는 샘플링에 넣는 확률성의 크기다. 식 (8)에서 $\varepsilon_t=0$이면 원래 ODE로 돌아간다. 점수(score) 항 $-\frac{1}{2}\varepsilon_t^2\nabla\log p_t$는 추가한 잡음에 대응하는 드리프트 보정이다. 부록 B.1이 인용하는 확률적 보간(stochastic interpolant) 이론에 따르면 같은 주변분포를 ODE로도, 순방향·역방향 SDE로도 실현할 수 있다. 보정 없이 잡음만 더하면 이 대응이 깨진다.

점수는 별도 네트워크 없이 구한다. $\mathbf{x}$를 고정하고 $p_t(\mathbf{z}_t)=\mathcal{N}(\mathbf{z}_t\mid\alpha_t\mathbf{x},\sigma_t^2\mathbf{I})$로 두면 다음과 같다.

$$
\nabla\log p_t(\mathbf{z}_t)=-\frac{\mathbf{z}_t-\alpha_t\mathbf{x}}{\sigma_t^2}
$$

논문은 이 식을 두 SDE에 대입해 $\pi(\mathbf{a}_t\mid\mathbf{s}_t)$를 얻는다. 정류 흐름에서 이 과정을 계산 순서로 풀어쓰면 다음과 같다. 식 (3)과 $\mathbf{u}=\boldsymbol{\epsilon}-\mathbf{x}$에서 $\hat{\mathbf{x}}=\mathbf{z}_t-t\hat{\mathbf{u}}$, $\hat{\boldsymbol{\epsilon}}=\mathbf{z}_t+(1-t)\hat{\mathbf{u}}$이므로 점수의 추정값은 $-\hat{\boldsymbol{\epsilon}}/t$다. 식 (8)에 식 (4)와 같은 1차 이산화를 적용하면 한 스텝의 정책은 평균 $\boldsymbol{\mu}_\theta$, 분산 $\varepsilon_t^2(t-s)$인 등방 가우시안이 된다.

$$
\boldsymbol{\mu}_\theta=\mathbf{z}_t+\left(\hat{\mathbf{u}}+\frac{\varepsilon_t^2}{2t}\bigl(\mathbf{z}_t+(1-t)\hat{\mathbf{u}}\bigr)\right)(s-t),
\qquad
\pi_\theta(\mathbf{z}_s\mid\mathbf{z}_t,\mathbf{c})=\mathcal{N}\bigl(\boldsymbol{\mu}_\theta,\ \varepsilon_t^2(t-s)\mathbf{I}\bigr)
$$

분산이 $\theta$와 무관하므로 새 정책과 옛 정책의 로그 확률비에서 정규화 상수가 소거된다.

$$
\log\frac{\pi_\theta(\mathbf{z}_s\mid\mathbf{z}_t,\mathbf{c})}{\pi_{\theta_{\text{old}}}(\mathbf{z}_s\mid\mathbf{z}_t,\mathbf{c})}
=\frac{\lVert\mathbf{z}_s-\boldsymbol{\mu}_{\theta_{\text{old}}}\rVert^2-\lVert\mathbf{z}_s-\boldsymbol{\mu}_\theta\rVert^2}{2\varepsilon_t^2(t-s)}
$$

보상이 좋았던 샘플에서는 새 평균을 실제로 지나간 $\mathbf{z}_s$ 쪽으로 당기고, 나빴던 샘플에서는 밀어내는 회귀 형태다. $\varepsilon_t$가 0으로 가면 분모도 0이 되어 확률비를 정의할 수 없다는 점도 이 식에서 바로 보인다.

```python
def sde_step(z_t, u_hat, t, s, eps_t):
    # 정류 흐름의 한 스텝: 0 <= s < t <= 1, z_t와 u_hat의 shape은 같다
    noise_hat = z_t + (1 - t) * u_hat
    score = -noise_hat / t
    mean = z_t + (u_hat - 0.5 * eps_t**2 * score) * (s - t)
    std = eps_t * (t - s) ** 0.5
    return mean, std
```

`s - t`는 음수이고 표준편차에는 양수인 `t - s`가 들어간다. 이 부호를 뒤집으면 드리프트 방향이 바뀌거나 표준편차를 계산할 수 없게 된다. 로그 확률은 정의대로면 모든 잠재 차원에 대한 합이다. 이를 차원 평균으로 바꾸면 로그 확률비가 차원 수로 나눈 값이 되어, 뒤에 나올 클리핑 범위의 의미도 함께 달라진다.

## 주변분포를 맞춰 얻는 확산 SDE와 보간 SDE의 대응

부록 B.2는 식 (7)과 식 (8)이 같은 대상을 다르게 매개변수화한 것임을 보인다. 순방향 SDE가 만드는 분포를 보간 경로 $\mathbf{z}_t=\alpha_t\mathbf{x}+\sigma_t\boldsymbol{\epsilon}$의 분포와 일치시키는 방식이다. 부록은 식 (7)의 $\varepsilon_t$ 자리를 $\eta_t$로 바꿔 쓰며, 이 $\eta_t$는 식 (5)의 $\sigma_t/\alpha_t$와 다른 양이다.

1. **평균.** $\mathbf{x}$를 고정하면 SDE의 평균은 $\dot{\mathbf{m}}_t=f_t\mathbf{m}_t$를 따른다. $\mathbf{m}_t=\alpha_t\mathbf{x}$를 요구하면 $\mathbf{x}$가 소거되고 $f_t=\dot{\alpha}_t/\alpha_t$가 남는다. $\alpha_t\neq0$이 필요하다.
2. **분산.** 분산의 크기는 $\dot{V}_t=2f_tV_t+g_t^2$를 따른다. $V_t=\sigma_t^2$와 앞의 $f_t$를 넣고 몫의 미분으로 정리하면 $g_t^2$가 나온다.
3. **잡음 항.** 두 생성 SDE의 확산 계수를 $\eta_tg_t=\varepsilon_t$로 맞춘다. $g_t\neq0$이 필요하다.

$$
f_t=\partial_t\log\alpha_t,\qquad
g_t^2=2\alpha_t\sigma_t\,\partial_t\!\left(\frac{\sigma_t}{\alpha_t}\right),\qquad
\eta_t=\frac{\varepsilon_t}{\sqrt{2\alpha_t\sigma_t\,\partial_t(\sigma_t/\alpha_t)}}
\tag{29}
$$

드리프트까지 맞는지는 대입으로 확인할 수 있다. $\nabla\log p_t=-\boldsymbol{\epsilon}/\sigma_t$를 쓰면 $f_t\mathbf{z}_t-\frac{1}{2}g_t^2\nabla\log p_t=\dot{\alpha}_t\mathbf{x}+\dot{\sigma}_t\boldsymbol{\epsilon}=\mathbf{u}_t$이고, 남은 $-\frac{1}{2}\eta_t^2g_t^2\nabla\log p_t$는 식 (8)의 점수 항과 같다.

식 (29)에 정류 흐름의 $\alpha_t=1-t$, $\sigma_t=t$를 대입하면 $0<t<1$에서 다음을 얻는다.

$$
f_t=-\frac{1}{1-t},\qquad g_t^2=\frac{2t}{1-t},\qquad \eta_t=\varepsilon_t\sqrt{\frac{1-t}{2t}}
$$

순수 잡음인 $t=1$에서는 $\alpha_t=0$이라 $f_t$와 $g_t$가 발산한다. 식 (8)처럼 속도로 직접 쓰면 같은 지점에서 점수가 $-\mathbf{z}_1$로 유한하므로, 정류 흐름을 식 (7) 형태로 변환해 첫 스텝을 계산할 이유가 없다. 잡음 크기의 단위도 다르다. 식 (7)과 식 (8)은 같은 글자 $\varepsilon_t$를 쓰지만 실제 확산 계수는 각각 $\varepsilon_tg_t$와 $\varepsilon_t$이므로, 한쪽에서 조정한 값을 다른 쪽에 그대로 옮기면 탐색량이 달라진다.

## 프롬프트 그룹 안에서만 비교하는 어드밴티지

프롬프트 $\mathbf{c}$마다 옛 정책 $\pi_{\theta_{\text{old}}}$로 $G$개의 출력 $\mathbf{o}_1,\dots,\mathbf{o}_G$를 만들고, 보상 $r_i$를 그룹 안에서 표준화해 어드밴티지(advantage) $A_i$로 쓴다.

$$
A_i=\frac{r_i-\operatorname{mean}(\{r_1,\dots,r_G\})}{\operatorname{std}(\{r_1,\dots,r_G\})}
\tag{10}
$$

$$
\mathcal{J}(\theta)=\mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{T}\sum_{t=1}^{T}\min\bigl(\rho_{t,i}A_i,\ \operatorname{clip}(\rho_{t,i},1-\epsilon,1+\epsilon)A_i\bigr)\right]
\tag{9}
$$

$\rho_{t,i}=\pi_\theta(\mathbf{a}_{t,i}\mid\mathbf{s}_{t,i})/\pi_{\theta_{\text{old}}}(\mathbf{a}_{t,i}\mid\mathbf{s}_{t,i})$는 앞에서 구한 확률비다. 굵지 않은 $\epsilon$은 클리핑 범위로, 잡음 벡터 $\boldsymbol{\epsilon}$이나 SDE 잡음 크기 $\varepsilon_t$와 구별해야 한다. 기댓값은 옛 정책에서 뽑은 출력과 행동에 대해 취한다.

식 (10)의 평균과 표준편차는 서로 다른 일을 한다. 보상을 프롬프트 고유의 수준 $b(\mathbf{c})$와 샘플별 차이의 합으로 보면, 그룹 평균을 뺄 때 $b(\mathbf{c})$가 소거된다. 전체 배치로 표준화하면 원래 점수가 높은 프롬프트의 샘플이 통째로 양의 어드밴티지를 받을 수 있다. 표준편차로 나누는 연산은 보상의 양수 배율을 없앤다. 부록 D는 전역 대신 프롬프트 그룹 단위로 어드밴티지를 계산한다는 점을 DDPO·DPOK와의 차이로 든다.

식 (9)의 `min`과 `clip`은 갱신 폭을 제한한다. $A_i>0$이면 $\rho_{t,i}$가 $1+\epsilon$을 넘을 때, $A_i<0$이면 $1-\epsilon$ 아래로 내려갈 때 해당 항이 상수가 되어 기울기가 끊긴다. 반대 방향으로 벗어난 샘플은 기울기를 유지하므로 되돌아올 수 있다. 논문의 $\epsilon$은 1e-4로, 옛 정책에서 조금만 멀어져도 같은 방향의 갱신이 멈춘다.

$A_i$에는 스텝 첨자가 없다. 보상이 최종 출력에서만 나오기 때문에 같은 신호를 모든 타임스텝에 적용한다. GRPO에 흔히 붙는 KL 정규화 항은 제거해도 성능 차이가 작았다는 관찰에 따라 기본 설정에서 빠진다.

부록 E는 정류 흐름 SDE에 DDPO 방식의 목적함수를 넣으면 항상 발산했다고 보고한다. 그림 1의 왼쪽에서 DDPO의 보상은 큰 폭의 오르내림을 반복하고, 오른쪽에서는 후반부에 시작값보다 크게 낮아진다.

![정류 흐름 SDE에서 DDPO와 DanceGRPO의 학습 보상 곡선 비교](/assets/img/posts/dancegrpo-unleashing-grpo-on-visual-generation/figure5.png){: w="800" }
_그림 1. 정류 흐름 SDE에 DDPO 방식 목적함수를 넣은 경우와 DanceGRPO의 보상 곡선 비교 (논문 Figure 5)_

### 여러 보상과 0/1 보상을 같은 식으로 처리하기

보상 모델이 $K$개일 때는 원점수를 더하지 않고, 보상별로 표준화한 어드밴티지를 더한다.

$$
A_i=\sum_{k=1}^{K}\frac{r_i^k-\mu^k}{\sigma^k}
$$

보상 모델마다 척도가 다르므로 원점수를 합치면 분산이 큰 보상이 순위를 좌우하기 쉽다. 표준화한 뒤 더하면 각 보상이 비슷한 크기로 기여한다.

임계값으로 자른 이진 보상도 실험했다. HPS는 0.28, CLIP 점수는 0.39를 기준으로 넘으면 1, 아니면 0을 준다. 그림 2(a)에서 HPS 이진 보상은 0.1 아래에서 출발해 0.9 안팎까지, CLIP 이진 보상은 0.3 부근에서 0.6 안팎까지 올랐다.

그룹에서 1을 받은 비율이 $p$이고 모표준편차를 쓴다면, 식 (10)에 따라 성공 샘플의 어드밴티지는 $\sqrt{(1-p)/p}$, 실패 샘플은 $-\sqrt{p/(1-p)}$가 된다. 성공이 드물수록 그 샘플의 신호가 커지는 구조다. 반면 그룹 전체가 0이거나 1이면 표준편차가 0이 되므로, 구현에서는 이 그룹을 건너뛰거나 분모를 보호하는 처리가 필요하다.

![이진 보상 학습 곡선과 사람 평가 결과](/assets/img/posts/dancegrpo-unleashing-grpo-on-visual-generation/figure3.png){: w="800" }
_그림 2. (a) 임계값 보상으로 학습한 곡선, (b) FLUX(T2I)·HunyuanVideo(T2V)·SkyReels-I2V(I2V)의 사람 평가 (논문 Figure 3)_

## 같은 초기 잡음에서 출발하는 그룹 샘플

DDPO 같은 이전 방법은 샘플마다 다른 잡음 벡터로 시작한다. DanceGRPO는 같은 프롬프트의 샘플에 초기 잡음을 공유시킨다. 비디오 생성에서 서로 다른 초기 잡음을 쓰면 학습 불안정을 포함한 보상 해킹(reward hacking)이 항상 발생했다는 관찰이 근거이며, 논문 Figure 8이 HunyuanVideo에서 두 설정의 결과를 나란히 비교한다.

MDP 정의로 보면 초기 잡음은 정책의 행동이 아니라 초기 상태다. 출발점이 다르면 보상 차이에 출발점의 영향과 디노이징 행동의 영향이 섞이고, 출발점을 공유하면 그룹 안의 차이는 SDE가 스텝마다 넣은 잡음에서만 생긴다. 이는 정의에서 끌어낸 해석이며, 보상 해킹의 원인을 분리한 실험 결과는 아니다.

초기 잡음 공유는 SDE 샘플링과 함께 써야 한다. ODE로 샘플링하면 같은 프롬프트와 같은 잡음에서 나온 $G$개 출력이 모두 같아지고, 식 (10)의 분자와 분모가 모두 0이 된다.

## 한 반복의 실행 순서와 CFG 예외

알고리즘 1을 저장해야 할 값과 함께 풀어쓰면 다음과 같다.

```text
π_old ← π_θ
for 배치의 각 프롬프트 c:
    초기 잡음 z_T를 한 번 샘플링
    for i = 1..G:
        z_T에서 시작해 π_old의 SDE로 T스텝 생성
        각 스텝의 z_t, z_{t-1}, log π_old를 저장
    보상 모델 k마다 r_i^k 계산
    A_i ← Σ_k (r_i^k − μ^k) / σ^k
    {1..T}에서 ⌈τT⌉개의 타임스텝을 무작위로 선택
    for 선택된 각 t:
        저장한 z_t, z_{t-1}로 log π_θ를 다시 계산
        ρ_{t,i} ← exp(log π_θ − log π_old)
        식 (9)의 J로 θ를 경사 상승
```

갱신 단계에서 $\mathbf{z}_{t-1}$을 새로 뽑으면 안 된다. 확률비는 옛 정책이 실제로 취한 행동을 두 정책으로 평가한 값이기 때문이다. 보상 모델은 완성된 출력에 점수만 매기므로 미분할 필요가 없다.

표 6의 설정은 CFG(classifier-free guidance) 없이 학습할 때의 값이다.

| 항목 | 값 |
|---|---:|
| 학습률 | 1e-5 |
| 옵티마이저 | AdamW |
| 기울기 클리핑 노름 | 1.0 |
| 반복당 프롬프트 수 | 32 |
| 프롬프트당 이미지 수 | 12 |
| 반복당 기울기 갱신 횟수 | 4 |
| 클리핑 범위 $\epsilon$ | 1e-4 |
| 잡음 크기 $\varepsilon_t$ | 0.3 |
| 타임스텝 선택 비율 $\tau$ | 0.6 |

프롬프트 32개에 12장씩이면 한 반복에 384장을 생성한다. 샘플링은 Stable Diffusion이 50스텝, FLUX와 HunyuanVideo가 25스텝이다. 알고리즘 1을 글자 그대로 읽으면 선택된 타임스텝마다 파라미터를 갱신하지만, 표 6의 갱신 횟수는 반복당 4회다. 재구현할 때는 여러 타임스텝과 프롬프트의 기울기를 어떤 단위로 누적할지 정해야 한다.

CFG는 별도로 다룬다. HunyuanVideo와 FLUX처럼 CFG 없이도 샘플 품질이 높은 모델은 샘플링 단계에서 CFG를 끄는 편을 권한다. 기울기 진동이 줄고 출력 품질은 유지됐다는 경험적 근거에서다. SkyReels-I2V와 Stable Diffusion은 CFG가 있어야 쓸 만한 샘플이 나온다. 이때 조건부 출력만 학습하면 최적화가 발산하므로 조건부·무조건부 출력을 함께 최적화해야 하고, VRAM 사용량은 사실상 두 배가 된다. CFG를 켠 학습에서는 갱신을 반복당 1회로 줄여 안정성을 확보한다.

학습 자원은 Stable Diffusion에 H800 8장, 흐름 기반 텍스트-이미지 모델에 32장, 텍스트-비디오에 64장, 이미지-비디오에 32장이다. 프롬프트는 항상 10,000개 넘게 사용했으며, 평가와 시각화에는 ODE 기반 샘플러를 썼다. 학습한 확률적 정책과 평가에 쓴 결정적 샘플러가 서로 다르다는 뜻이다.

## HPS 단독 학습이 낮춘 FLUX의 CLIP 점수와 GenEval

아래 표는 논문의 Table 2와 Table 3을 합친 것이다. HPS-v2.1과 GenEval은 각 벤치마크의 공식 프롬프트로, CLIP 점수와 Pick-a-Pic은 별도 테스트 프롬프트 1,000개로 측정했다.

| 기반 모델 | 학습 보상 | HPS-v2.1 | CLIP 점수 | Pick-a-Pic | GenEval |
|---|---|---:|---:|---:|---:|
| Stable Diffusion v1.4 | 없음 | 0.239 | 0.363 | 0.202 | 0.421 |
| Stable Diffusion v1.4 | HPS | 0.365 | 0.380 | 0.217 | 0.521 |
| Stable Diffusion v1.4 | HPS + CLIP | 0.335 | 0.395 | 0.215 | 0.522 |
| FLUX | 없음 | 0.304 | 0.405 | 0.224 | 0.659 |
| FLUX | HPS | 0.372 | 0.376 | 0.230 | 0.561 |
| FLUX | HPS + CLIP | 0.343 | 0.427 | 0.228 | 0.687 |

Stable Diffusion은 HPS만으로 학습해도 네 지표가 모두 올랐다. FLUX는 다르다. HPS 단독 학습에서 HPS와 Pick-a-Pic은 올랐지만 CLIP 점수는 0.405에서 0.376으로, GenEval은 0.659에서 0.561로 떨어졌다. CLIP 보상을 함께 쓰면 HPS 상승폭을 일부 내주는 대신 네 지표가 모두 기반 모델보다 높아진다. 두 모델만의 비교라 하락 조건을 일반화하기는 어렵지만, 미적 보상 하나로 학습할 때 텍스트 정렬 지표를 따로 감시해야 할 이유로는 충분하다.

논문이 본문에서 함께 인용하는 Stable Diffusion의 HPS 0.365와 CLIP 0.395는 같은 모델의 값이 아니다. 앞은 HPS 단독, 뒤는 HPS와 CLIP을 결합한 학습의 결과다.

두 보상의 차이는 생성 이미지에서도 보고된다. HPS만으로 학습한 출력은 밝고 세부가 풍부해지지만 부자연스럽고 번들거리는("oily") 질감을 띠기 쉽고, CLIP 점수를 더하면 사실적인 특성이 더 잘 유지된다. 그림 3의 첫 프롬프트는 소년 둘과 소녀 둘을 요구하는데, 원본과 HPS 단독 학습은 세 명을, 결합 학습은 네 명을 그렸다. 정렬 차이를 보여주는 개별 사례이며, 경향은 위 표의 지표로 판단해야 한다.

![FLUX 원본, HPS 최적화, HPS와 CLIP 결합 최적화 결과 비교](/assets/img/posts/dancegrpo-unleashing-grpo-on-visual-generation/figure11.jpg){: w="700" }
_그림 3. FLUX 원본, HPS 단독 학습, HPS와 CLIP 결합 학습의 출력 비교 (논문 Figure 11)_

다른 정렬 방법과의 비교는 확산 모델인 Stable Diffusion에서 이뤄졌다. 각 행은 해당 보상 하나로만 학습한 결과이고, DPO는 온라인 방식으로 구현했다.

| 학습 및 평가 보상 | 기반 모델 | DanceGRPO | DDPO | ReFL | DPO |
|---|---:|---:|---:|---:|---:|
| HPS-v2.1 | 0.239 | 0.365 | 0.297 | 0.357 | 0.241 |
| CLIP 점수 | 0.363 | 0.421 | 0.381 | 0.418 | 0.367 |

DDPO·DPO와는 차이가 뚜렷하지만 ReFL과는 HPS 0.365 대 0.357, CLIP 0.421 대 0.418로 가깝다. 이 표만 보면 ReFL 대비 이점은 점수보다 보상 모델의 미분이 필요 없다는 조건에 있다. 미분할 수 없는 임계값 보상이나 메모리 부담이 큰 비디오 보상에서는 이 조건이 선택을 가를 수 있다.

## HunyuanVideo의 모션 품질이 오르는 동안 내려간 텍스트 정렬

비디오 실험에서는 보상 모델 선택이 먼저 문제가 됐다. VideoScore는 보상 분포가 불안정했고, 29차원 지표인 VisionReward-Video는 개별 차원의 정확도가 떨어졌다. 최종 선택한 VideoAlign에서도 텍스트-비디오 정렬(TA) 차원은 불안정해 제외하고 시각 품질(VQ)과 모션 품질(MQ)만 학습 보상으로 썼다. 학습 안정성을 높이려고 VideoAlign에 넣는 초당 프레임 수를 늘렸으며, 학습 비디오는 480×480으로 생성했다.

| HunyuanVideo | VQ | MQ | TA | VisionReward |
|---|---:|---:|---:|---:|
| 기반 모델 | 4.51 | 1.37 | 1.75 | 0.124 |
| DanceGRPO | 7.03 | 3.85 | 1.59 | 0.128 |

VQ는 4.51에서 7.03으로 약 56%, MQ는 1.37에서 3.85로 약 181% 올랐다. 초록의 "최대 181%"는 이 MQ 수치이며, 비교 대상은 다른 정렬 방법이 아니라 학습 전 HunyuanVideo다. 학습에서 제외한 TA는 1.75에서 1.59로 내려갔고, 학습에 쓰지 않은 VisionReward는 0.124에서 0.128로 소폭 올랐다. 보상으로 쓴 축의 큰 상승이 나머지 축으로 같은 폭만큼 옮겨가지는 않았다.

이미지-비디오 모델인 SkyReels-I2V에서는 MQ만 최적화했다. 시각 충실도와 텍스트 정렬은 모델 파라미터보다 입력 이미지의 속성에 묶인다는 판단이다. MQ의 상대 향상은 118%로 보고됐고, 이 모델은 CFG를 켠 학습이 필요했다. HunyuanVideo의 잠재 프레임을 1개로 줄인 HunyuanVideo-T2I에서는 HPS 평균 보상이 약 0.23에서 0.33으로 올랐다.

## 타임스텝 40%를 버리고 잡음 크기를 0.3으로 둔 근거

타임스텝 절제 실험은 HunyuanVideo-T2I에서 잡음 쪽 첫 30%, 무작위 30%, 출력 직전 40%, 무작위 60%, 전체 100%를 비교한다. 첫 30% 구간의 기여가 특히 컸지만, 그 구간만 학습하면 전체를 학습할 때보다 성능이 떨어졌다. 논문은 후반 정제 과정을 충분히 학습하지 못한 탓으로 추정한다. 기본 설정은 매번 40%를 무작위로 버리는 방식이며 $\tau=0.6$에 해당한다. 50스텝이면 30개, 25스텝이면 15개 타임스텝만 역전파한다.

![Best-of-N, 타임스텝 비율, 잡음 크기에 따른 보상 곡선](/assets/img/posts/dancegrpo-unleashing-grpo-on-visual-generation/figure4.png){: w="800" }
_그림 4. (a) Best-of-N 후보 수, (b) 타임스텝 선택, (c) 잡음 크기에 따른 보상 변화 (논문 Figure 4)_

무작위 선택은 모든 구간에 뽑힐 기회를 남긴다는 점에서 고정 구간 선택과 다르다. $\theta$를 고정하고 균등하게 고른 타임스텝의 항을 평균하면 그 기댓값은 식 (9)의 시간 평균과 같지만, 앞 30%만 고정해 쓰면 나머지 구간의 항이 아예 빠진다. 이 성질을 학습 절차 전체로 넓힐 수는 없다. 알고리즘 1처럼 선택된 시점마다 $\theta$를 갱신하면 뒤의 항은 이미 바뀐 $\theta$에서 계산되고, 적게 뽑을수록 추정의 분산도 커진다. 그림 4(b)에서도 무작위 60%는 전체 100%와 비슷한 보상에 도달했지만, 무작위 30%는 첫 30%보다도 대체로 낮았다. $\tau=0.6$은 식에서 따라 나오는 값이 아니라 이 비교에 기댄 경험적 설정이다.

FLUX에서 $\varepsilon_t$를 줄이면 성능이 크게 떨어졌고, 0.3보다 키우면 학습 뒤 잡음 낀 이미지가 나올 때가 있었다. 초기 잡음을 공유하는 설정에서는 $\varepsilon_t$가 그룹 내 다양성의 유일한 원천이므로, 너무 작으면 비교할 샘플 차이도 줄어든다고 해석할 수 있다. DDPM 방식 등 다른 잡음 감쇠 일정은 기본 설정과 통계적으로 유의한 품질 차이를 보이지 않았다.

Best-of-N 실험은 Stable Diffusion에서 프롬프트당 16개, 64개, 256개 후보를 만들고 보상 상위 8개와 하위 8개만 학습에 쓴다. 후보가 많을수록 수렴이 빨라졌지만 생성 비용이 따라붙는다. 256개를 만들어 16개만 쓰면 선별하지 않을 때보다 생성량이 16배다. 논문도 샘플링 효율 저하를 이유로 이를 선택적 확장으로 남겼다.

## 시드가 달라도 비슷해지는 이미지와 남은 검증 범위

부록의 Figure 7은 RLHF 뒤 서로 다른 시드가 비슷한 이미지를 만드는 경향을 보여준다. 보상 점수표에는 나타나지 않는 손실이다. 이 비교는 학습 전후만 대조하므로 KL 항 제거, 공유 초기 잡음, 보상 모델 중 무엇이 다양성을 줄였는지는 구분하지 못한다.

![RLHF 전후의 시드별 생성 결과 비교](/assets/img/posts/dancegrpo-unleashing-grpo-on-visual-generation/figure7.jpg){: w="700" }
_그림 5. RLHF 전후의 출력 다양성 비교. 원문 캡션의 순서대로 읽으면 왼쪽 네 장이 학습 전, 오른쪽 네 장이 학습 뒤다 (논문 Figure 7)_

지표를 읽을 때는 학습 보상과 평가 지표가 겹친다는 점을 고려해야 한다. HPS, CLIP, VQ, MQ의 상승은 최적화한 보상이 실제로 올랐다는 증거다. 학습에 쓰지 않은 지표로는 Pick-a-Pic, GenEval, VisionReward가 있고, FLUX의 HPS 단독 학습에서는 그중 GenEval이 내려갔다.

사람 평가는 자체 프롬프트로 FLUX 240개, HunyuanVideo 200개, SkyReels-I2V 200개를 사용했다. 그림 2(b)에서 RLHF 출력을 고른 비율은 순서대로 41%, 36%, 18%로, 기반 모델을 고른 19%, 10%, 7%보다 모두 높았다. 논문은 이를 두고 평가에 참여한 아티스트들이 일관되게 RLHF를 거친 출력을 선호했다고 정리한다. 두 출력이 같다는 응답도 40%, 54%, 75%였으므로, 이미지-비디오에서는 차이가 없다고 본 경우가 가장 많았다.

안정성 주장의 근거도 범위를 나눠 볼 필요가 있다. 10,000개가 넘는 프롬프트로 여러 모델을 학습한 결과와 DDPO 방식의 발산 비교는 전체 구성이 작동한다는 근거다. 부록 D는 DDPO·DPOK와의 차이로 목적함수, 그룹 단위 어드밴티지, 공유 초기 잡음을 함께 꼽는데, 부록 E의 비교만으로는 각 요소가 안정성에 얼마나 기여하는지 알 수 없다. 논문의 보상 곡선은 모두 이동 평균으로 그려졌으므로 반복 단위의 진동 폭도 그림에서 읽어내기 어렵다. 재구현한다면 초기 잡음 공유, $\varepsilon_t$, 보상 조합을 먼저 고정하고, 평활화하지 않은 보상과 함께 정렬 지표와 시드 다양성을 기록하는 편이 안전하다.
