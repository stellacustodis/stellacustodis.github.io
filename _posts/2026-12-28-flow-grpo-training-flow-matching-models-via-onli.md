---
title: "Flow-GRPO: Training Flow Matching Models via Online RL"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/flow-grpo-training-flow-matching-models-via-onli/
categories:
  - AI
  - Paper Review
tags: [paper-review, flow-matching, reinforcement-learning, grpo, text-to-image]
description: "결정론적 ODE 샘플러를 같은 주변분포의 SDE로 바꿔 플로우 매칭 모델에 GRPO를 적용한 연구. 수집 스텝을 10으로 줄여 학습을 가속하고 KL 정규화로 보상 해킹을 억제한다."
related: [rectified-flow, sd3, score-sde, proximal-policy-optimization-algorithms, diffusionnft-online-diffusion-reinforcement-with, math-fokker-planck]
paper:
  authors: "Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, Wanli Ouyang"
  venue: "NeurIPS 2025"
  presentation: "Poster"
  institutions: ["The Chinese University of Hong Kong", "Tsinghua University", "Kling Team, Kuaishou Technology", "Nanjing University", "Shanghai AI Laboratory"]
  arxiv: "https://arxiv.org/abs/2505.05470"
  code: "https://github.com/yifan123/flow_grpo"
---

Flow-GRPO는 언어 모델의 추론 학습에 쓰이던 온라인 강화학습 알고리즘 GRPO를 플로우 매칭(flow matching) 기반 텍스트-이미지 모델에 적용한다. 플로우 모델의 샘플러는 결정론적 ODE라서 정책의 확률을 계산하는 비용이 크고 탐색에 쓸 무작위성도 부족하다. 논문은 이 샘플러를 같은 주변분포를 갖는 SDE로 바꾸고, 학습 데이터를 모을 때의 디노이징 스텝을 40에서 10으로 줄인다. Stable Diffusion 3.5 Medium(SD3.5-M)에 적용했을 때 GenEval 정확도는 63%에서 95%로, 이미지 속 텍스트 렌더링 정확도는 59%에서 92%로 올랐다.

## 결정론적 ODE 샘플러가 GRPO와 맞지 않는 두 지점

SD3.5와 FLUX 계열이 따르는 [Rectified Flow](/posts/rectified-flow/)는 데이터 $x_0$와 가우시안 노이즈 $x_1$을 직선으로 잇는다.

$$
x_t = (1-t)x_0 + t x_1, \quad t\in[0,1] \tag{1}
$$

모델 $v_\theta(x_t,t)$는 목표 속도 $v = x_1 - x_0$를 회귀한다.

$$
\mathcal{L}(\theta)=\mathbb{E}_{t,\,x_0\sim X_0,\,x_1\sim X_1}\left[\left\|v-v_\theta(x_t,t)\right\|^2\right] \tag{2}
$$

$t=0$이 데이터, $t=1$이 노이즈이므로 생성은 $t=1$에서 $t=0$으로 적분하는 과정이다.

이 반복 과정을 마르코프 결정 과정(MDP)으로 보면 상태는 $s_t=(c,t,x_t)$, 행동은 다음 샘플 $x_{t-1}$, 정책은 $p_\theta(x_{t-1}\mid x_t,c)$가 된다. $c$는 프롬프트이고, 보상 $r(x_0,c)$는 마지막 이미지에만 주어진다. 여기서 $t$는 식 (1)의 연속 시간이 아니라 스텝 번호다. 번호가 하나 줄어드는 전이는 연속 시간에서 $x_t \to x_{t+\Delta t}$ 한 스텝에 대응한다.

GRPO는 [PPO](/posts/proximal-policy-optimization-algorithms/)와 달리 가치 네트워크를 두지 않는다. 같은 프롬프트로 $G$장을 생성하고 그 안에서 보상을 정규화해 어드밴티지(advantage)를 얻는다.

$$
\hat{A}_t^i=\frac{R(x_0^i,c)-\operatorname{mean}\left(\{R(x_0^i,c)\}_{i=1}^{G}\right)}{\operatorname{std}\left(\{R(x_0^i,c)\}_{i=1}^{G}\right)} \tag{4}
$$

우변에 $t$가 없으므로 한 이미지의 모든 스텝이 같은 어드밴티지를 공유한다. 목적함수는 다음과 같다.

$$
\mathcal{J}_{\text{Flow-GRPO}}(\theta)=\mathbb{E}_{c\sim\mathcal{C},\,\{x^i\}_{i=1}^{G}\sim\pi_{\theta_{\text{old}}}(\cdot\mid c)}\, f(r,\hat{A},\theta,\varepsilon,\beta) \tag{5}
$$

$$
f=\frac{1}{G}\sum_{i=1}^{G}\frac{1}{T}\sum_{t=0}^{T-1}\left(\min\left(r_t^i(\theta)\hat{A}_t^i,\ \operatorname{clip}(r_t^i(\theta),1-\varepsilon,1+\varepsilon)\hat{A}_t^i\right)-\beta D_{\mathrm{KL}}(\pi_\theta\|\pi_{\text{ref}})\right)
$$

$$
r_t^i(\theta)=\frac{p_\theta(x_{t-1}^i\mid x_t^i,c)}{p_{\theta_{\text{old}}}(x_{t-1}^i\mid x_t^i,c)}
$$

확률비 $r_t^i$는 과거 정책 $\theta_{\text{old}}$로 모은 궤적을 현재 정책의 관점에서 다시 가중한다. $\min$과 $\operatorname{clip}$은 확률비가 $1\pm\varepsilon$을 벗어나 얻는 추가 이득을 없애 한 번에 정책이 크게 움직이지 않게 한다. KL 항은 기준 정책 $\pi_{\text{ref}}$에서 멀어지는 정도에 비용을 매긴다.

결정론적 ODE $\mathrm{d}x_t=v_t\,\mathrm{d}t$ (식 6)를 그대로 쓰면 두 가지 문제가 생긴다. 첫째, $r_t^i$에 필요한 $p(x_{t-1}\mid x_t,c)$를 구하려면 발산(divergence)을 추정해야 해서 계산 비용이 크다. 둘째, 초기 노이즈 말고는 무작위성이 없어 탐색이 부족하다.

확산 모델은 역과정을 분산이 줄어드는 마르코프 체인으로 근사하므로 확률적 샘플링을 이미 지원하고, DDPO 같은 정책 경사 방법도 확산 모델에 먼저 적용됐다. 플로우 모델 쪽에서는 음성 합성에 GRPO를 적용한 동시기 연구가 속도의 평균과 분산을 함께 예측하도록 모델을 바꿨는데, 이 방식은 사전학습 모델을 다시 학습해야 한다. Flow-GRPO는 모델이 속도를 예측하는 방식은 그대로 두고 샘플러만 바꾼다.

![Flow-GRPO의 전체 흐름: SDE 샘플링, 그룹 단위 보상과 어드밴티지, 정책 최적화](/assets/img/posts/flow-grpo-training-flow-matching-models-via-onli/figure2.jpg){: w="700" }
_그림 1. 한 프롬프트에서 여러 궤적을 SDE로 뽑고, 그룹 안의 상대 보상으로 정책을 갱신한다 (논문 Figure 2)_

## 주변분포를 유지한 채 속도장에 노이즈를 넣는 유도

목표는 매 시점의 주변분포 $p_t$가 원래 ODE와 같은 SDE를 구성하는 것이다. 일반형 $\mathrm{d}x_t=f_{\text{SDE}}(x_t,t)\,\mathrm{d}t+\sigma_t\,\mathrm{d}w$에서 시작한다. $\sigma_t$는 주입할 노이즈의 세기, $\mathrm{d}w$는 위너 과정의 증분이다. SDE의 밀도는 [포커-플랑크(Fokker–Planck) 방정식](/posts/math-fokker-planck/)을 따르고 ODE의 밀도는 확산항이 없는 연속 방정식을 따르므로, 둘의 시간 변화가 같다고 놓는다.

$$
-\nabla\cdot[f_{\text{SDE}}\,p_t(x)]+\frac{1}{2}\nabla^2[\sigma_t^2 p_t(x)]=-\nabla\cdot[v_t(x_t,t)\,p_t(x)] \tag{14}
$$

확산항을 드리프트와 같은 발산 꼴로 바꾸면 비교가 쉬워진다. $\nabla p_t = p_t\nabla\log p_t$를 쓰면 다음을 얻는다.

$$
\nabla^2[\sigma_t^2p_t(x)]=\sigma_t^2\nabla\cdot\left(p_t(x)\nabla\log p_t(x)\right) \tag{15}
$$

$\sigma_t$를 라플라시안 밖으로 꺼낼 수 있는 것은 $\sigma_t$가 $x$에 의존하지 않기 때문이다. 이 조건이 깨지면 $\sigma$의 공간 미분 항이 남아 아래의 간단한 드리프트가 나오지 않는다. 식 (15)를 식 (14)에 넣으면 모든 항이 발산 꼴이 되고, 발산 안쪽의 벡터장끼리 같게 놓으면 정방향 SDE의 드리프트를 얻는다.

$$
f_{\text{SDE}}=v_t(x_t,t)+\frac{\sigma_t^2}{2}\nabla\log p_t(x) \tag{16}
$$

식 (14)가 요구하는 것은 발산의 일치뿐이므로 이 드리프트가 유일한 해는 아니다. $\nabla\cdot(u\,p_t)=0$인 벡터장 $u$를 더해도 주변분포는 같다. 식 (16)은 그런 항을 더하지 않고 스코어(score) $\nabla\log p_t$만으로 보정한 선택이다.

생성은 시간을 거꾸로 가므로 역시간 SDE가 필요하다. 알려진 정·역방향 관계에 따르면 역시간 드리프트는 정방향 드리프트에서 $\sigma_t^2\nabla\log p_t$를 뺀 것이다. $+\frac{1}{2}$에서 $1$을 빼므로 부호가 뒤집힌다.

$$
\mathrm{d}x_t=\left(v_t(x_t)-\frac{\sigma_t^2}{2}\nabla\log p_t(x_t)\right)\mathrm{d}t+\sigma_t\,\mathrm{d}w \tag{21}
$$

여기서 확산항의 $\mathrm{d}w$는 시간을 거꾸로 진행할 때의 위너 과정 증분이다. 논문은 유도 중간의 식 (19)와 식 (20)에서 이를 $\mathrm{d}\bar{w}$로 적고, 최종식인 식 (21)에서는 $\mathrm{d}w$로 적는다. 생성 방향에서는 $\mathrm{d}t<0$이므로 스코어 항은 샘플을 밀도가 높은 쪽으로 민다. 노이즈가 분포를 퍼뜨리는 효과를 이 항이 상쇄한다. $\sigma_t=0$이면 원래 ODE로 돌아간다.

### 속도장에서 스코어를 읽어 내기

식 (21)을 쓰려면 스코어가 필요하지만 별도의 스코어 네트워크는 없어도 된다. $x_1$이 표준 가우시안이면 $x_0$를 고정한 조건부 분포도 가우시안이고, 주변 스코어는 노이즈의 조건부 기댓값으로 표현된다. 식 (1)의 경로에서 노이즈 계수는 $t$이므로 논문의 식 (24)는 다음이 된다.

$$
\nabla\log p_t(x_t)=-\frac{1}{t}\,\mathbb{E}[x_1\mid x_t]
$$

속도장도 같은 방식으로 $x_0$와 $x_1$의 조건부 기댓값으로 쓸 수 있다. 두 식에서 기댓값을 소거하면 스코어가 속도의 선형 함수로 나온다.

$$
\nabla\log p_t(x)=-\frac{x}{t}-\frac{1-t}{t}v_t(x) \tag{27}
$$

이를 식 (21)에 대입한 결과가 Flow-GRPO의 샘플링 SDE다.

$$
\mathrm{d}x_t=\left[v_t(x_t)+\frac{\sigma_t^2}{2t}\left(x_t+(1-t)v_t(x_t)\right)\right]\mathrm{d}t+\sigma_t\,\mathrm{d}w \tag{8}
$$

보정항의 의미는 식 (24)와 식 (27)을 나란히 놓으면 드러난다. 두 식에서 $x_t+(1-t)v_t(x_t)=\mathbb{E}[x_1\mid x_t]$, 즉 괄호 안은 현재 샘플에 섞인 노이즈의 예측값이다. $\mathrm{d}t<0$인 생성 과정에서 식 (8)은 ODE보다 예측 노이즈를 조금 더 빼고, 그 자리에 새 노이즈를 넣는다.

이 유도는 $x_1$이 가우시안이고 $v_t$가 식 (1)의 경로에서 정의된 참 속도장이라는 전제 위에 있다. 강화학습으로 갱신된 $v_\theta$에서도 식 (27)의 관계가 유지되는지는 이 유도만으로 보장되지 않는다.

## SDE 한 스텝이 가우시안 정책이 될 때의 확률비와 KL

식 (8)을 오일러-마루야마(Euler–Maruyama) 방법으로 이산화하면 실제 갱신식이 된다.

$$
x_{t+\Delta t}=x_t+\left[v_\theta(x_t,t)+\frac{\sigma_t^2}{2t}\left(x_t+(1-t)v_\theta(x_t,t)\right)\right]\Delta t+\sigma_t\sqrt{\Delta t}\,\epsilon,\quad \epsilon\sim\mathcal{N}(0,I) \tag{9}
$$

논문은 노이즈 세기로 $\sigma_t=a\sqrt{t/(1-t)}$를 쓴다. $a$는 노이즈 수준을 정하는 스칼라이고, $\sigma_t$는 순수 노이즈에 가까운 시점에서 크고 $t$가 0에 가까워질수록 작아진다.

노이즈를 뺀 나머지를 $\mu_\theta(x_t,t)$라고 쓰면 정책은 평균이 $\mu_\theta$이고 공분산이 $\sigma_t^2\lvert\Delta t\rvert I$인 등방 가우시안이다. 논문은 $\Delta t$로 표기하지만, 여기서는 생성 방향의 $\Delta t$를 음수로 두므로 분산 자리에 절댓값을 쓴다. 공분산에 $\theta$가 없으므로 확률비에서 정규화 상수가 소거된다. 저장해 둔 다음 샘플을 $x'$라고 하고 식 (9)에서 전개하면 다음과 같다.

$$
\log r_t(\theta)=\frac{\|x'-\mu_{\theta_{\text{old}}}\|^2-\|x'-\mu_\theta\|^2}{2\sigma_t^2|\Delta t|}
$$

발산 추정이 필요했던 확률 계산이 두 평균까지의 거리 비교로 바뀐다. 어드밴티지가 양수인 이미지에서는 $\mu_\theta$가 실제로 지나간 $x'$ 쪽으로 당겨지고, 음수이면 밀려난다.

KL도 공분산이 같은 두 가우시안의 KL이라 닫힌 형태로 나온다. $\mu_\theta-\mu_{\text{ref}}$에서 $x_t$ 항이 소거되고 속도 차이만 남는다.

$$
D_{\mathrm{KL}}(\pi_\theta\|\pi_{\text{ref}})=\frac{\|\mu_\theta-\mu_{\text{ref}}\|^2}{2\sigma_t^2|\Delta t|}=\frac{|\Delta t|}{2}\left(\frac{\sigma_t(1-t)}{2t}+\frac{1}{\sigma_t}\right)^2\|v_\theta(x_t,t)-v_{\text{ref}}(x_t,t)\|^2
$$

KL 페널티는 시점별 가중치가 붙은 속도장 회귀 손실과 같은 꼴이다. 앞의 $\sigma_t$를 대입해 정리하면 가중치가 시점의 함수와 노이즈 수준의 함수로 나뉜다.

$$
\frac{|\Delta t|}{2}\left(\frac{\sigma_t(1-t)}{2t}+\frac{1}{\sigma_t}\right)^2=\frac{|\Delta t|}{2}\cdot\frac{1-t}{t}\left(\frac{a}{2}+\frac{1}{a}\right)^2
$$

스텝 간격이 같다면 같은 크기의 속도 차이라도 이미지가 거의 완성된 작은 $t$에서 더 큰 페널티를 받는다. $a$에 대한 인자는 $a<\sqrt{2}$에서 $a$를 줄일수록 커지고, 결정론적 극한 $a\to 0$에서 발산한다. 논문이 비교한 $a=0.1$부터 $1.0$까지는 모두 이 구간에 있으므로, $\beta$를 고정한 채 노이즈만 줄이면 속도 차이에 걸리는 KL 제약은 강해진다.

위 식들을 코드로 옮기면 다음과 같다. 식의 구조를 보이기 위한 설명용 예시이며, 논문이 공개한 구현을 발췌한 것이 아니다.

```python
import math

def sigma(t, a):
    # t < 1 에서만 유한하다
    return a * math.sqrt(t / (1 - t))

def sde_mean(x, v, t, dt, sigma_t):
    # x, v: 같은 shape / 생성 방향은 t=1 -> 0 이므로 dt < 0
    noise_pred = x + (1 - t) * v
    return x + (v + sigma_t**2 / (2 * t) * noise_pred) * dt

def sde_step(x, v, t, dt, sigma_t, eps):
    std = sigma_t * math.sqrt(abs(dt))
    return sde_mean(x, v, t, dt, sigma_t) + std * eps

def log_ratio(x_next, mean_new, mean_old, dt, sigma_t):
    # x_next는 수집 때 저장한 샘플, 기울기는 mean_new로만 흐른다
    var = sigma_t**2 * abs(dt)
    d_old = ((x_next - mean_old) ** 2).sum()
    d_new = ((x_next - mean_new) ** 2).sum()
    return (d_old - d_new) / (2 * var)

def kl_to_ref(mean_new, mean_ref, dt, sigma_t):
    var = sigma_t**2 * abs(dt)
    return ((mean_new - mean_ref) ** 2).sum() / (2 * var)
```

학습 루프는 이 함수들을 다음 순서로 쓴다. 식 (4), (5), (9)의 관계에서 재구성한 순서이며, 전이를 저장하는 방식 같은 세부는 논문이 명시한 절차가 아니다.

```text
반복:
  현재 파라미터를 θ_old로 고정
  프롬프트 c마다 서로 다른 초기 노이즈 G개를 뽑는다
  각 노이즈에서 SDE로 T번 전이하며 x_t, x_{t-1}, mean_old를 저장
  최종 이미지 G장의 보상을 계산하고 그룹 안에서 정규화 (식 4)
  저장된 전이마다 mean_new와 mean_ref를 구해 확률비와 KL 계산
  클리핑된 목적함수 - β·KL 을 최대화하도록 θ 갱신 (식 5)
```

식을 그대로 옮길 때 어긋나기 쉬운 지점은 다음과 같다. 아래의 처리 방법은 논문이 보고한 구현이 아니라 식에서 도출한 제안이다.

- **$\Delta t$의 부호**: 드리프트에는 음수인 $\Delta t$를 그대로 곱하고, 노이즈의 표준편차와 KL에는 절댓값을 써야 한다. 한쪽으로 통일하면 제곱근이 정의되지 않거나 생성 방향이 뒤집힌다.
- **스텝 인덱스**: 원문의 식 (5)는 합의 범위를 $t=0$부터 $T-1$까지로 적으면서 확률비에는 $x_{t-1}\mid x_t$를 쓴다. 두 표기를 글자 그대로 합치면 $t=0$에서 궤적에 없는 $x_{-1}$이 필요하므로 원문 안에서 인덱스가 서로 맞지 않는다. 위 루프는 합의 인덱스를 따르지 않고, 궤적 $(x_T,\dots,x_0)$에 실제로 있는 $T$개의 전이를 저장해 평균하는 방식으로 이 문제를 피했다.
- **출발점 $t=1$**: $\sigma_t^2/(2t)=a^2/(2(1-t))$이므로 식 (9)에 보이는 $1/t$은 상쇄된다. 대신 생성을 시작하는 $t=1$에서 $\sigma_t$와 보정항의 계수가 함께 발산한다. 논문은 이 시점을 어떻게 다루는지 설명하지 않는다. 첫 전이에서 $t$나 $\sigma_t$를 유한한 값으로 제한하는 것이 한 가지 방법이다.
- **보상이 모두 같은 그룹**: 식 (4)의 분모가 0이 된다. 개수나 위치처럼 이산적인 규칙 기반 보상에서는 그룹 전체가 같은 점수를 받을 수 있는데, 식 (4)에는 이 경우의 처리가 나와 있지 않으므로 구현할 때 따로 정해야 한다.
- **KL의 기준 정책**: 논문의 Figure 2는 KL의 기준을 $\pi_{\theta_{\text{old}}}$로 적었지만 식 (3)과 식 (5)는 $\pi_{\text{ref}}$를 쓴다. 사전학습 가중치 근처에 모델을 붙잡아 둔다는 5.3절의 설명은 $\pi_{\text{ref}}$ 쪽과 맞는다.

## 수집은 10스텝, 평가는 40스텝

온라인 강화학습에서는 갱신할 때마다 현재 정책으로 이미지를 새로 뽑아야 하므로 샘플링 비용이 곧 학습 비용이다. 논문은 학습 데이터를 모을 때만 $T=10$을 쓰고 평가에서는 SD3.5-M의 기본값인 $T=40$을 유지한다. 식 (5)가 $T$개의 전이를 평균하므로 스텝을 줄이면 수집뿐 아니라 갱신 때 확률비를 계산할 전이 수도 함께 줄어든다.

스텝을 줄인 샘플의 품질은 눈에 띄게 나쁘다. 논문은 40스텝에서는 ODE와 SDE의 결과를 눈으로 구별하기 어렵다고 설명하지만, SDE를 10스텝과 5스텝으로 줄이면 색이 틀어지고 세부가 흐려진다(논문 Figure 19). 식 (8)이 주변분포를 보존하는 것은 연속 시간에서이므로, 간격이 넓어지면서 커진 이산화 오차가 드러난 결과로 해석할 수 있다. 그래도 학습이 되는 이유를 논문은 상대 비교에서 찾는다. 식 (4)는 그룹 평균과의 차이만 보므로, 모든 이미지가 함께 흐려져도 네 개를 요구한 프롬프트에서 네 개를 그린 이미지는 그룹 안에서 여전히 더 높은 점수를 받을 수 있다.

KL 없이 진행한 비교에서 수집 스텝을 40에서 10으로 줄이면 세 과제 모두 최종 보상은 유지되면서 학습이 4배 넘게 빨라졌다. 5스텝까지 줄였을 때는 속도 이득이 일관되지 않았고 오히려 느려지는 경우도 있었다.

![수집 스텝 수와 노이즈 수준에 대한 절제 실험](/assets/img/posts/flow-grpo-training-flow-matching-models-via-onli/figure7.png){: w="700" }
_그림 2. (a) GenEval에서 수집 스텝 수에 따른 GPU 시간 대비 점수, (b) OCR에서 노이즈 수준 a의 영향 (논문 Figure 7)_

## GenEval 점수가 같아도 KL이 없으면 무너지는 화질

실험은 보상의 성격이 다른 세 과제로 구성된다.

| 과제 | 보상 | KL 계수 $\beta$ |
|---|---|---:|
| 구성적 생성 (GenEval) | 객체 검출 기반 규칙. 개수는 $1-\lvert N_{\text{gen}}-N_{\text{ref}}\rvert/N_{\text{ref}}$, 위치·색은 개수가 맞으면 부분 점수를 주고 위치·색까지 맞으면 나머지를 준다 | 0.04 |
| 텍스트 렌더링 | $\max(1-N_e/N_{\text{ref}},\,0)$. $N_e$는 최소 편집 거리, $N_{\text{ref}}$는 목표 글자 수 | 0.04 |
| 사람 선호 | PickScore 모델의 점수 | 0.01 |

나머지 설정은 과제 간에 고정했다. 그룹 크기 $G=24$, 노이즈 수준 $a=0.7$, 해상도 512, LoRA($r=32$, $\alpha=64$)이고 NVIDIA A800 GPU 24장으로 학습했다.

GenEval의 학습 프롬프트는 공식 스크립트로 만들었고, 객체 순서만 다른 프롬프트도 같은 것으로 보아 테스트와 겹치는 항목을 학습에서 뺐다. 프롬프트 비율은 기본 모델의 항목별 초기 정확도를 바탕으로 위치 : 개수 : 속성 결합 : 색 : 두 객체 : 단일 객체 = 7 : 5 : 3 : 1 : 1 : 0으로 정해, 약한 항목의 비중을 높였다.

| 모델 | Overall | Single Obj. | Two Obj. | Counting | Colors | Position | Attr. Binding |
|---|---:|---:|---:|---:|---:|---:|---:|
| Janus-Pro-7B | 0.80 | 0.99 | 0.89 | 0.59 | 0.90 | 0.79 | 0.66 |
| GPT-4o | 0.84 | 0.99 | 0.92 | 0.85 | 0.92 | 0.75 | 0.61 |
| FLUX.1 Dev | 0.66 | 0.98 | 0.81 | 0.74 | 0.79 | 0.22 | 0.45 |
| SD3.5-L | 0.71 | 0.98 | 0.89 | 0.73 | 0.83 | 0.34 | 0.47 |
| SANA-1.5 4.8B | 0.81 | 0.99 | 0.93 | 0.86 | 0.84 | 0.59 | 0.65 |
| SD3.5-M | 0.63 | 0.98 | 0.78 | 0.50 | 0.81 | 0.24 | 0.52 |
| SD3.5-M + Flow-GRPO | 0.95 | 1.00 | 0.99 | 0.95 | 0.92 | 0.99 | 0.86 |

논문 Table 1에서 주요 모델만 옮긴 표다. 변화가 가장 큰 항목은 학습 비중이 가장 높았던 위치 관계로, 0.24에서 0.99가 됐다. 속성 결합은 0.52에서 0.86으로 올랐지만 학습 후 여섯 항목 중에서는 가장 낮다. SD3.5-M 외 모델의 수치는 선행 문헌에서 가져왔다. Flow-GRPO 모델은 GenEval 형식의 프롬프트와 채점 규칙으로 직접 학습했으므로, GPT-4o보다 높은 점수를 일반적인 생성 능력의 우위로 읽기는 어렵다.

보상을 직접 최적화하면 점수만 오르고 화질이나 다양성이 떨어지는 보상 해킹(reward hacking)이 생길 수 있다. 논문은 과제 점수와 별개로 DrawBench 프롬프트에서 화질·선호 지표를 잰다. 아래 표에서 과제 점수를 뺀 나머지 다섯 열이 그 값이다.

| 모델 | 과제 점수 | Aesthetic | DeQA | ImageReward | PickScore | UnifiedReward |
|---|---:|---:|---:|---:|---:|---:|
| SD3.5-M | GenEval 0.63 / OCR 0.59 / PickScore 21.72 | 5.39 | 4.07 | 0.87 | 22.34 | 3.33 |
| GenEval 학습, KL 없음 | 0.95 | 4.93 | 2.77 | 0.44 | 21.16 | 2.94 |
| GenEval 학습, KL 있음 | 0.95 | 5.25 | 4.01 | 1.03 | 22.37 | 3.51 |
| 텍스트 학습, KL 없음 | 0.93 | 5.13 | 3.66 | 0.58 | 21.79 | 3.15 |
| 텍스트 학습, KL 있음 | 0.92 | 5.32 | 4.06 | 0.95 | 22.44 | 3.42 |
| 선호 학습, KL 없음 | 23.41 | 6.15 | 4.16 | 1.24 | 23.56 | 3.57 |
| 선호 학습, KL 있음 | 23.31 | 5.92 | 4.22 | 1.28 | 23.53 | 3.66 |

GenEval 학습의 두 행은 과제 점수가 0.95로 같다. 그러나 왜곡과 질감 손상을 보는 DeQA는 기본 모델의 4.07에서 KL이 없으면 2.77로 떨어지고, KL이 있으면 4.01에 머문다. 과제 점수만 추적했다면 두 모델을 구별할 수 없다. KL을 넣어도 Aesthetic은 5.39에서 5.25로 조금 낮아졌다.

선호 학습에서는 표가 문제를 드러내지 못한다. KL을 빼도 화질 지표가 나빠지지 않는데, 논문은 보상인 PickScore와 평가 지표가 겹치기 때문일 수 있다고 본다. 실제로는 출력이 한 가지 스타일로 수렴하고 시드를 바꿔도 거의 같은 이미지가 나왔다. 이미지 한 장씩 채점하는 지표로는 이런 다양성 붕괴를 잡기 어렵다.

![KL 정규화 유무에 따른 화질 저하와 다양성 감소 비교](/assets/img/posts/flow-grpo-training-flow-matching-models-via-onli/figure6.jpg){: w="700" }
_그림 3. KL을 빼면 GenEval·OCR 학습에서는 화질이, PickScore 학습에서는 다양성이 무너진다 (논문 Figure 6)_

KL의 대가는 학습 시간이다. KL을 넣으면 초반 보상 상승이 느려지고, KL 없는 모델과 같은 보상에 도달하기까지 더 오래 걸린다. 그 대신 KL이 있는 모델은 높은 보상까지 올라가면서도 화질을 유지했다. 논문은 이를 근거로 KL 정규화가 조기 종료와 경험적으로 같지 않다고 주장한다.

![세 과제에서 KL 유무에 따른 학습 곡선](/assets/img/posts/flow-grpo-training-flow-matching-models-via-onli/figure12.png){: w="700" }
_그림 4. KL은 초반 학습을 늦추지만 도달하는 보상 수준은 비슷하다 (논문 Figure 12)_

## 노이즈 수준 a와 그룹 크기 G가 학습을 무너뜨리는 구간

SDE 변환이 탐색을 위한 장치라면 주입하는 노이즈의 양이 학습 속도에 영향을 줘야 한다. 텍스트 렌더링 과제에서 비교한 결과가 그림 2의 (b)다. $a=0.1$은 탐색이 부족해 보상이 느리게 올랐고, 0.7까지 키우면 빨라졌다. 0.7에서 1.0으로 올렸을 때는 추가 이득이 없었다. 노이즈를 그보다 더 넣으면 이미지가 망가져 보상이 0이 되고 학습이 실패했다.

그룹 크기는 PickScore 보상으로 비교했다. $G=24$는 끝까지 안정적이었지만 $G=12$와 $G=6$은 학습이 불안정해지다 무너졌다. 식 (4)의 평균과 표준편차를 그룹 안에서 추정하므로, 표본이 적으면 어드밴티지가 부정확해지고 분산이 커진다. 가치 네트워크를 없앤 대신 프롬프트마다 충분한 수의 이미지를 생성해야 하는 셈이다.

초기 노이즈도 탐색에 기여한다. 그룹의 모든 궤적을 같은 노이즈에서 시작하는 변형과 비교하면 서로 다른 노이즈로 시작하는 쪽이 학습 과정에서 꾸준히 더 높은 보상을 얻었다.

## 온라인 DPO·DDPO·ReFL·ORW와의 비교

GenEval 과제의 비교 대상은 그룹 크기를 맞추고 갱신 규칙만 바꾼 방법들이다. SFT는 그룹에서 보상이 가장 높은 이미지로 미세조정하고, Flow-DPO는 최고와 최저 이미지를 선호 쌍으로 쓴다. 오프라인 변형은 고정된 사전학습 모델로, 온라인 변형은 40스텝마다 갱신한 모델로 데이터를 모은다.

Flow-GRPO가 가장 높았고 온라인 DPO가 그다음이었다. 논문은 온라인 DPO가 오프라인 DPO를 앞선다고 정리하는데, 논문 Figure 4의 곡선에서 이 우위는 최고점을 기준으로 한 것이다. 온라인 DPO의 점수는 학습 후반에 시작 수준 아래로 떨어져, 일정 수준을 유지한 같은 $\beta=100$의 오프라인 DPO보다 낮아진다. DPO의 자체 파라미터 $\beta$를 너무 작게 잡아도 학습이 무너질 수 있다.

선호 정렬 과제에서는 비교 대상이 넓어진다.

- **Flow-RWR**: 그룹 보상에 소프트맥스를 씌워 가중 학습한다. SFT나 DPO와 달리 학습이 진행돼도 나아지지 않았다.
- **DDPO**: 같은 ODE-SDE 변환을 붙여 플로우 모델에 옮겼다. 보상이 더 느리게 올랐고 후반에 무너졌다. 확률적 샘플러를 갖추는 것만으로는 안정성이 보장되지 않는다는 사례다.
- **ReFL**: 보상 모델의 기울기를 디노이징 후반 스텝으로 직접 역전파한다. 미분 가능한 PickScore 보상에서도 Flow-GRPO가 앞섰다. Flow-GRPO는 보상의 기울기가 필요 없어 객체 검출이나 편집 거리 같은 규칙도 보상으로 쓸 수 있다.
- **ORW**: KL 대신 Wasserstein-2 정규화를 쓰는 온라인 보상 가중 회귀다. 학습 스텝에 따른 테스트 보상은 아래 표와 같다.

| 방법 | Step 0 | Step 240 | Step 480 | Step 720 | Step 960 |
|---|---:|---:|---:|---:|---:|
| SD3.5-M + ORW | 28.79 | 29.05 | 29.15 | 27.58 | 23.05 |
| SD3.5-M + Flow-GRPO | 28.79 | 29.10 | 29.17 | 29.51 | 29.89 |

480스텝까지는 두 방법이 비슷하고, 차이는 그 뒤 ORW의 보상이 떨어지면서 벌어진다. 이 표의 시작값 28.79는 앞의 표에 나온 SD3.5-M의 PickScore 21.72와 범위가 다르므로 두 표의 절대값을 이어서 비교하면 안 된다. DrawBench 프롬프트 50개에서 64장씩 생성해 잰 CLIP 점수는 ORW 28.40, Flow-GRPO 30.18이었고 다양성 점수는 각각 0.97과 1.02였다.

## 12개를 그리라는 프롬프트에서 0.12에 머문 개수 세기

학습에 없던 조건에서의 결과는 항목별로 차이가 크다. 처음 보는 객체에 대한 실험은 60개 클래스로 학습하고 학습에 없던 20개 클래스로 평가했다. 개수 실험은 2~4개로 학습하고 5~6개와 12개로 평가했다.

| 모델 | 처음 보는 객체 Overall | Counting | Position | Attr. Binding | 5~6개 | 12개 |
|---|---:|---:|---:|---:|---:|---:|
| SD3.5-M | 0.64 | 0.53 | 0.26 | 0.47 | 0.13 | 0.02 |
| SD3.5-M + Flow-GRPO | 0.90 | 0.86 | 0.84 | 0.77 | 0.48 | 0.12 |

객체 클래스가 바뀌어도 이득은 대부분 유지됐다. 개수를 늘리는 외삽은 다르다. 기본 모델보다는 분명히 낫지만 5~6개에서 0.48, 12개에서 0.12다. 학습 범위를 벗어난 개수까지 안정적으로 맞추는 수준은 아니다.

GenEval로 학습한 모델을 T2I-CompBench++에서 평가한 결과도 항목마다 다르다. 이 벤치마크는 객체 종류와 관계가 학습 프롬프트와 상당히 다르다.

| 모델 | Color | Shape | Texture | 2D-Spatial | 3D-Spatial | Numeracy | Non-Spatial |
|---|---:|---:|---:|---:|---:|---:|---:|
| SD3.5-M | 0.7994 | 0.5669 | 0.7338 | 0.2850 | 0.3739 | 0.5927 | 0.3146 |
| SD3.5-M + Flow-GRPO | 0.8379 | 0.6130 | 0.7236 | 0.5447 | 0.4471 | 0.6752 | 0.3195 |

가장 크게 오른 항목은 2D 공간 관계로 0.2850에서 0.5447이 됐다. GenEval 보상이 직접 채점한 위치 관계와 가까운 항목이다. 반면 보상이 직접 다루지 않은 질감은 0.7338에서 0.7236으로 소폭 낮아졌고, 비공간 관계는 0.3146에서 0.3195로 거의 그대로다. 학습 분포 밖에서도 이득이 나타나지만 모든 구성 능력에 고르게 퍼지지는 않았다.

다른 기반 모델로는 FLUX.1-Dev에 PickScore 보상을 적용했다. DrawBench의 PickScore는 22.62에서 23.97로, ImageReward는 0.85에서 1.32로 올랐고 DeQA는 4.31에서 4.24로 약간 낮아졌다.

저자들은 KL이 보상 해킹을 크게 줄이지만 학습이 길어지고, 일부 프롬프트에서는 해킹이 여전히 가끔 나타난다고 밝힌다. 비디오 생성으로의 확장은 후속 과제로 남겼다. 물리적 사실성과 시간적 일관성을 담는 보상 설계, 사실성·부드러움·일관성처럼 서로 경쟁하는 목표의 균형, 이미지보다 훨씬 큰 수집·학습 비용이 해결할 문제로 꼽힌다. 스텝을 10까지 줄여도 상대 보상이 유효하다는 관찰은 이미지 과제 세 가지에서 확인된 것이며, 비디오처럼 스텝 감소가 시간적 일관성까지 해칠 수 있는 영역에서는 따로 검증해야 한다.
