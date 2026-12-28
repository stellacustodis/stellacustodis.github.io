---
title: "DiffusionNFT: Online Diffusion Reinforcement with Forward Process"
seo_title: "DiffusionNFT 논문 리뷰: 순방향 과정으로 하는 확산 강화학습"
date: 2026-12-27 10:00:00 +0900
permalink: /posts/diffusionnft-online-diffusion-reinforcement-with/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, reinforcement-learning, flow-matching, text-to-image]
description: "확산 모델의 온라인 강화학습을 역방향 샘플링이 아닌 순방향 노이즈화 과정에서 수행하는 DiffusionNFT를 정리한다. 양성·음성 플로 매칭 손실이 정책 개선 방향으로 이어지는 유도와 SD3.5-Medium 실험의 조건을 함께 다룬다."
related: [flow-matching, rectified-flow, cfg, sd3, dpm-solver]
paper:
  authors: "Kaiwen Zheng, Huayu Chen, Haotian Ye, Haoxiang Wang, Qinsheng Zhang, Kai Jiang, Hang Su, Stefano Ermon, Jun Zhu, Ming-Yu Liu"
  venue: "ICLR 2026"
  presentation: "Oral"
  institutions: ["Tsinghua University", "NVIDIA", "Stanford University"]
  notable_authors: ["Stefano Ermon"]
  url: "https://research.nvidia.com/labs/dir/DiffusionNFT"
  arxiv: "https://arxiv.org/abs/2509.16117"
---

DiffusionNFT(Diffusion Negative-aware FineTuning)는 확산 모델의 온라인 강화학습을 역방향 샘플링 과정이 아니라 순방향 노이즈화 과정에서 수행한다. 생성한 이미지의 보상을 양성일 확률로 해석하고, 양성 분기와 음성 분기의 플로 매칭(flow matching) 손실을 그 확률로 가중해 하나의 속도 모델로 함께 최소화한다. 그 결과 가능도 계산과 샘플링 궤적 저장이 필요 없고, 데이터 수집에 임의의 솔버를 쓸 수 있다.

논문은 SD3.5-Medium을 classifier-free guidance(CFG) 없이 후학습해 GenEval 점수를 약 1k 반복 만에 0.24에서 0.98로 올렸고, FlowGRPO 대비 학습 시간 효율이 과제에 따라 3배에서 25배라고 보고한다.

![GenEval 학습 곡선과 다중 보상 성능 비교](/assets/img/posts/diffusionnft-online-diffusion-reinforcement-with/figure1.png){: w="700" }
_그림 1. GenEval에서 FlowGRPO와 비교한 학습 시간(a)과 다중 보상 학습 후의 지표별 성능(b). 논문 Figure 1_

## 역방향 SDE를 이산화할 때 따라오는 제약

정책 경사(policy gradient) 계열은 모델의 가능도를 정확히 계산할 수 있다고 가정한다. 자기회귀 모델은 이 가정을 만족하지만, 확산 모델의 가능도는 비용이 큰 확률 ODE나 SDE의 변분 경계(variational bound)로 근사해야 한다. FlowGRPO와 DanceGRPO는 역방향 샘플링을 이산화해 다단계 의사결정 문제로 바꾼다. 인접 스텝 사이의 전이가 가우시안이 되므로 GRPO를 그대로 적용할 수 있다. 논문은 이 우회로에 세 가지 문제가 남는다고 본다.

- **순방향 불일치**: 역과정만 최적화하면 순방향 확산 과정과의 정합이 깨져, 모델이 단순한 가우시안 연쇄로 퇴화할 위험이 있다.
- **솔버 제약**: 데이터 수집이 1차 SDE 샘플러에 묶인다. 플로 모델에서 기본으로 쓰는 ODE나 고차 솔버를 충분히 활용하지 못한다.
- **CFG 결합의 복잡성**: 확산 모델은 CFG에 크게 의존한다. 기존 강화학습 방법은 대체로 CFG를 후학습에 포함하기 때문에, 조건부·무조건부 두 모델을 다루는 복잡하고 비효율적인 최적화로 이어진다.

다른 계열의 방법도 온라인 학습에 쓰기에는 각자 제약이 있다. 아래는 논문의 관련 연구 분류 가운데 일부를 정리한 것이다.

| 접근 | 신호를 전달하는 방식 | 논문이 지적한 제약 |
|---|---|---|
| 보상 역전파 | 보상의 그래디언트를 샘플링 체인으로 전달 | 미분 가능한 보상만 가능하고, 메모리와 그래디언트 폭주 때문에 저노이즈 시점만 조정 |
| 보상 가중 회귀(RWR) | 보상으로 가중한 오프라인 미세조정 | 낮은 보상의 생성물을 벌하는 음성 목적이 없음 |
| 정책 가이던스 | 에너지 또는 CFG 방식의 유도 샘플링 | 여러 모델을 결합해야 해 온라인 최적화가 복잡함 |
| Diffusion-DPO | 선호 쌍 데이터 | 자기회귀 모델에 비해 가능도·손실 근사가 추가로 필요 |
| PPO·GRPO 계열 | 역과정 전이의 가능도 | SDE 샘플러와 손실이 결합되고 순방향 일관성을 고려하지 않음 |

확산 정책 하나에는 순방향 과정이 하나뿐이지만 역방향 과정은 샘플러마다 다르다. DiffusionNFT는 유일하게 정해지는 순방향 쪽에 강화학습 목적함수를 둔다.

![순방향 과정 강화학습과 역방향 과정 강화학습의 비교](/assets/img/posts/diffusionnft-online-diffusion-reinforcement-with/figure2.png){: w="700" }
_그림 2. GRPO는 역과정의 전이마다 가능도를 다루지만, NFT는 최종 이미지와 보상만 저장하고 순방향 노이즈화로 학습 입력을 다시 만든다. 논문 Figure 2_

## 보상을 확률로 읽어 양성·음성 분포로 나누기

프롬프트 $c$에 대한 이미지 $x_0$의 보상 $r(x_0,c)\in[0,1]$을 "이 표본이 최적일 확률" $p(\mathbf{o}=1\mid x_0,c)$로 해석한다. 그러면 현재 정책 $\pi^{\mathrm{old}}$의 표본은 확률 $r$로 양성 집합 $\mathcal{D}^+$에, 확률 $1-r$로 음성 집합 $\mathcal{D}^-$에 들어간다. 이 분할은 분포를 정의하기 위한 가상의 분할이며, 뒤에 나올 손실에서는 $r$과 $1-r$이 가중치로 들어간다. 평균 보상을 $\bar r_c:=\mathbb{E}_{\pi^{\mathrm{old}}(x_0\mid c)}r(x_0,c)$로 줄여 쓰면 두 집합의 분포는 다음과 같다.

$$
\pi^+(x_0\mid c)=\frac{r(x_0,c)}{\bar r_c}\,\pi^{\mathrm{old}}(x_0\mid c),
\qquad
\pi^-(x_0\mid c)=\frac{1-r(x_0,c)}{1-\bar r_c}\,\pi^{\mathrm{old}}(x_0\mid c)
$$

논문은 $\pi^+\succ\pi^{\mathrm{old}}\succ\pi^-$, 즉 평균 보상이 이 순서로 높다고 말한다. 앞쪽 부등호는 정의를 대입하면 바로 확인된다.

$$
\mathbb{E}_{\pi^+}[r]=\frac{\mathbb{E}_{\pi^{\mathrm{old}}}[r^2]}{\bar r_c}
=\bar r_c+\frac{\mathrm{Var}_{\pi^{\mathrm{old}}}(r)}{\bar r_c}
$$

개선 폭은 보상의 분산에서 나온다. 한 프롬프트의 표본이 모두 같은 보상을 받으면 $\pi^+$와 $\pi^{\mathrm{old}}$가 같아지고 배울 신호도 없다.

$\pi^+$만 학습하는 방식이 거절 미세조정(Rejection FineTuning, RFT)이다. DiffusionNFT는 $\pi^+$를 도착점으로 삼지 않고, 양성과 음성의 차이에서 **개선 방향** $\Delta$를 뽑아 기존 속도장에 더한다.

$$
v^*(x_t,c,t):=v^{\mathrm{old}}(x_t,c,t)+\frac{1}{\beta}\Delta(x_t,c,t)
\tag{3}
$$

형태가 CFG 같은 확산 가이던스와 닮았다. 논문은 $\Delta$를 강화 가이던스(reinforcement guidance), $1/\beta$를 가이던스 강도라고 부른다.

### 세 속도장이 한 직선 위에 놓이는 이유

정리 3.1은 $\Delta$를 다음과 같이 정한다. $v^+$, $v^-$, $v^{\mathrm{old}}$는 각각 $\pi^+$, $\pi^-$, $\pi^{\mathrm{old}}$에 대응하는 확산 모델의 속도장이다.

$$
\Delta:=[1-\alpha(x_t)]\,[v^{\mathrm{old}}-v^-]=\alpha(x_t)\,[v^+-v^{\mathrm{old}}],
\qquad
\alpha(x_t):=\frac{\pi^+_t(x_t\mid c)}{\pi^{\mathrm{old}}_t(x_t\mid c)}\,\bar r_c
\tag{4}
$$

여기서 $\alpha(x_t)$는 노이즈 스케줄의 $\alpha_t$와 다른 양이다. 스케줄은 $x_t=\alpha_t x_0+\sigma_t\epsilon$의 계수이고, $\alpha(x_t)$는 위치 $x_t$마다 달라지는 혼합 비율이다.

증명은 두 단계로 이루어진다. 먼저 세 분포에 **같은 순방향 커널**을 적용하고 베이즈 규칙을 쓰면 보상이 사후분포의 혼합 비율로 바뀐다.

$$
r(x_0,c)\,\pi^{\mathrm{old}}_{0\mid t}(x_0\mid x_t,c)=\alpha(x_t)\,\pi^+_{0\mid t}(x_0\mid x_t,c)
$$

음성 쪽도 $1-r$과 $1-\alpha(x_t)$로 같은 식이 성립하므로, 둘을 더하면 $\pi^{\mathrm{old}}_{0\mid t}$는 $\pi^+_{0\mid t}$와 $\pi^-_{0\mid t}$를 $\alpha(x_t):1-\alpha(x_t)$로 섞은 분포가 된다. 위 식의 양변을 $x_0$로 적분하면 $\alpha(x_t)$의 의미도 분명해진다.

$$
\alpha(x_t)=\mathbb{E}_{\pi^{\mathrm{old}}_{0\mid t}(x_0\mid x_t,c)}[r(x_0,c)]
$$

즉 $\alpha(x_t)$는 노이즈 섞인 상태 $x_t$에서 출발했을 가능성이 있는 원본들의 평균 보상이다. $r\in[0,1]$이므로 $0\le\alpha(x_t)\le1$도 따라온다.

다음으로 속도가 $x_0$에 대해 선형이라는 성질을 쓴다. $v=\dot\alpha_t x_0+\dot\sigma_t\epsilon$에 $\epsilon=(x_t-\alpha_t x_0)/\sigma_t$를 대입하면

$$
v=\frac{\dot\sigma_t}{\sigma_t}x_t+\left(\dot\alpha_t-\frac{\dot\sigma_t\alpha_t}{\sigma_t}\right)x_0
$$

이므로, $x_t$를 고정했을 때 최적 속도는 $x_0$의 사후 평균에 대한 일차식이다. 사후분포가 섞인 비율 그대로 속도도 섞인다.

$$
v^{\mathrm{old}}=\alpha(x_t)\,v^++[1-\alpha(x_t)]\,v^-
$$

이 식을 옮겨 적으면 식 (4)가 된다. 같은 관계를 $v^+-v^-$로 풀면 $\Delta=\alpha(x_t)[1-\alpha(x_t)](v^+-v^-)$이다. 양성과 음성이 고르게 섞인 $x_t$에서는 계수가 크고, 한쪽으로 결과가 거의 정해진 $x_t$에서는 계수가 0에 가까워진다.

첫 단계에서 커널 $\pi_{t\mid0}(x_t\mid x_0)$가 소거되는 것은 세 분포가 이 커널을 공유하기 때문이다. DiffusionNFT는 학습 입력 $x_t$를 깨끗한 이미지에 노이즈를 더해 만들므로 이 전제를 그대로 만족한다. 논문의 증명은 순방향 커널로 만든 $x_t$를 대상으로 하며, 역방향 샘플러의 중간 상태를 $x_t$로 쓰는 경우는 따로 다루지 않는다.

## 음성 분기까지 회귀시키면 2Δ/β가 나오는 과정

$\alpha(x_t)$, $v^+$, $v^-$는 직접 알 수 없다. $v^+$와 $v^-$를 별도 모델로 학습한 뒤 가이던스로 결합할 수도 있지만, 그러면 매 반복마다 여러 모델을 유지해야 한다. DiffusionNFT는 정책 $v_\theta$ 하나로 두 속도장을 암묵적으로 표현한다.

$$
\begin{aligned}
v^+_\theta&:=(1-\beta)\,v^{\mathrm{old}}+\beta\,v_\theta\\
v^-_\theta&:=(1+\beta)\,v^{\mathrm{old}}-\beta\,v_\theta
\end{aligned}
$$

두 식은 $v^{\mathrm{old}}\pm\beta(v_\theta-v^{\mathrm{old}})$이다. $v_\theta$가 $v^{\mathrm{old}}$에서 움직인 만큼 양성 정책은 같은 쪽으로, 음성 정책은 반대쪽으로 이동한다. 학습 목적함수는 두 암묵적 정책에 대한 플로 매칭 손실을 보상으로 가중한 것이다.

$$
\mathcal{L}(\theta)=\mathbb{E}_{c,\,\pi^{\mathrm{old}}(x_0\mid c),\,t}
\Big[r\,\lVert v^+_\theta(x_t,c,t)-v\rVert_2^2+(1-r)\,\lVert v^-_\theta(x_t,c,t)-v\rVert_2^2\Big]
\tag{5}
$$

![양성·음성 두 분기의 확산 손실을 하나의 정책으로 최적화하는 구조](/assets/img/posts/diffusionnft-online-diffusion-reinforcement-with/figure4.png){: w="800" }
_그림 3. 같은 노이즈 이미지에서 양성 분기와 음성 분기의 손실을 계산하고 보상 r과 1−r로 가중한다. 학습되는 모델은 하나다. 논문 Figure 4_

정리 3.2는 데이터와 모델 용량이 무한할 때 최적해가 다음과 같다고 말한다.

$$
v_{\theta^*}(x_t,c,t)=v^{\mathrm{old}}(x_t,c,t)+\frac{2}{\beta}\Delta(x_t,c,t)
\tag{6}
$$

증명은 앞의 항등식 $r\,\pi^{\mathrm{old}}_{0\mid t}=\alpha(x_t)\,\pi^+_{0\mid t}$를 다시 쓴다. 제곱 오차의 조건부 최적값은 조건부 평균이므로, $\theta$와 무관한 상수를 떼어내면 잡음 섞인 목표 $v$를 $v^+$와 $v^-$로 바꿀 수 있다.

$$
\mathcal{L}(\theta)=\mathbb{E}\Big[\alpha(x_t)\lVert v^+_\theta-v^+\rVert_2^2+[1-\alpha(x_t)]\lVert v^-_\theta-v^-\rVert_2^2\Big]+C_1
$$

정리 3.1을 대입하면 각 항은 $v_\theta$에 대한 회귀가 된다.

$$
\begin{aligned}
v^+_\theta-v^+&=\beta\Big[v_\theta-v^{\mathrm{old}}-\tfrac{1}{\beta}\tfrac{\Delta}{\alpha(x_t)}\Big]\\
v^-_\theta-v^-&=-\beta\Big[v_\theta-v^{\mathrm{old}}-\tfrac{1}{\beta}\tfrac{\Delta}{1-\alpha(x_t)}\Big]
\end{aligned}
$$

두 목표점을 $\alpha(x_t)$와 $1-\alpha(x_t)$로 가중 평균하면 분모가 소거되고 각 분기에서 $\Delta/\beta$가 하나씩 남는다. 이것이 식 (6)의 2이다. 알 수 없는 $\alpha(x_t)$를 추정하지 않고도 $\Delta$ 방향으로 학습할 수 있는 이유이기도 하다.

식 (3)의 강도는 $1/\beta$이지만 식 (5)를 최소화한 결과의 강도는 $2/\beta$다. 구현에서 $\beta$를 가이던스 강도의 역수로 읽을 때 이 차이를 놓치기 쉽다. $\beta=1$이면 $2/\beta$는 2이고, $\alpha(x_t)=1/2$인 지점에서 최적해는 정확히 $v^+$다.

### 표본 하나가 속도장을 당기거나 미는 양

식 (5)를 표본 하나에 대해 전개하면 보상의 역할이 더 직접적으로 보인다. 두 분기의 제곱을 풀고 $v_\theta-v^{\mathrm{old}}$에 대해 완전제곱으로 묶으면 다음을 얻는다.

$$
r\lVert v^+_\theta-v\rVert_2^2+(1-r)\lVert v^-_\theta-v\rVert_2^2
=\beta^2\Big\lVert v_\theta-\Big[v^{\mathrm{old}}+\frac{2r-1}{\beta}(v-v^{\mathrm{old}})\Big]\Big\rVert_2^2+\text{const}
$$

대괄호 안이 이 표본이 제시하는 목표 속도다. $r>1/2$이면 계수 $2r-1$이 양수라 표본의 속도 $v$ 쪽으로 당기고, $r<1/2$이면 음수라 반대쪽으로 민다. $r=1/2$인 표본은 목표가 $v^{\mathrm{old}}$이므로 기존 정책에 머무르게 한다.

조건부 기댓값을 취하면 $\mathbb{E}[(2r-1)(v-v^{\mathrm{old}})\mid x_t]=2\Delta$가 되어 식 (6)과 일치한다. $\beta$는 목표점까지의 거리에는 $1/\beta$로, 손실의 곡률에는 $\beta^2$으로 들어간다. $\beta$를 1보다 작게 잡으면 목표는 멀어지고 곡률은 작아진다.

음성 항을 빼면 표본별 목표는 $v^{\mathrm{old}}+(v-v^{\mathrm{old}})/\beta$가 되고 $r$은 가중치로만 남는다. $r>0$인 표본은 평균보다 나쁘더라도 모두 자기 쪽으로 당기며, $r=0$인 표본은 아무 신호도 주지 않는다. 그래도 무한 데이터의 최적해만 따지면 $\beta=1$에서 양성 항만으로 $v^+$에 도달한다. 뒤에 나올 음성 손실 제거 실험의 붕괴는 정리에서 예측된 결과가 아니라 온라인 학습에서 관찰된 현상이다.

## 깨끗한 이미지와 보상만 버퍼에 남기는 학습 루프

Algorithm 1을 정류 흐름(rectified flow) 스케줄 $\alpha_t=1-t$, $\sigma_t=t$로 풀어쓰면 다음과 같다. 손실은 식 (5)의 제곱 오차 형태로 적었다.

```python
# 의사코드. v_old: 수집 정책, v_theta: 학습 정책 (둘 다 v_ref로 초기화)
for i in iterations:
    # 1) 롤아웃: 최종 이미지와 보상만 저장한다
    for c in sampled_prompts:
        x0 = sample(v_old, c, num_images=K)      # 솔버는 자유롭게 선택
        raw = reward(x0, c)                      # 미분 가능할 필요가 없다
        adv = raw - mean(raw)                    # 같은 프롬프트 그룹 안의 평균
        r = 0.5 + 0.5 * clip(adv / Z_c, -1, 1)
        buffer.add(c, x0, r)

    # 2) 최적화: 순방향 노이즈화로 학습 입력을 만든다
    for c, x0, r in buffer:
        t = pick_sampling_timestep()             # 롤아웃에 쓴 시점 중에서 고른다
        eps = standard_normal_like(x0)
        x_t = (1 - t) * x0 + t * eps
        v = eps - x0
        v_o = stop_grad(v_old(x_t, c, t))
        v_t = v_theta(x_t, c, t)
        v_pos = (1 - beta) * v_o + beta * v_t
        v_neg = (1 + beta) * v_o - beta * v_t
        loss = r * sq_norm(v_pos - v) + (1 - r) * sq_norm(v_neg - v)
        update(theta, loss)

    # 3) 수집 정책의 소프트 업데이트
    theta_old = eta(i) * theta_old + (1 - eta(i)) * theta
    buffer.clear()
```

두 분기는 $v^{\mathrm{old}}$와 $v_\theta$의 출력을 한 번씩만 계산해 선형 결합한 값이다. 표준 플로 매칭 학습과 비교하면 그래디언트가 필요 없는 $v^{\mathrm{old}}$ 순전파 한 번이 추가된다.

**보상 정규화.** 원 보상은 범위가 제한되지 않은 스칼라이므로 프롬프트 그룹의 평균을 빼고 $Z_c$로 나눈 뒤 잘라낸다. $Z_c$로는 전역 보상 표준편차 등을 쓸 수 있다. 앞의 완전제곱 식과 합치면 $2r-1=\mathrm{clip}(r^{\mathrm{norm}}/Z_c,-1,1)$이다. 결국 당기고 미는 세기는 그룹 평균 대비 이득이며, 평균을 다른 프롬프트와 섞어 계산하면 프롬프트 난이도 차이가 이득으로 들어간다.

**시간 샘플링과 솔버.** 논문은 수집한 이미지마다 샘플링에 쓴 시점과 같은 시점에서 노이즈화와 손실 계산을 한다. 데이터 수집에는 DPM-Solver 계열의 다단계 2차 ODE 샘플러를 쓴다. 이 솔버는 로그 신호 대 잡음비의 절반인 $\log(\alpha_t/\sigma_t)$를 시간축으로 삼는데, $t=0$과 $t=1$에서 값이 무한대가 된다. 그래서 첫 스텝과 마지막 스텝은 1차 오일러로 처리한다.

**소프트 업데이트.** $\eta_i$는 기존 수집 정책을 유지하는 비율이다. $\eta=0$이면 매 반복 직후 수집 정책이 학습 정책으로 교체되는 완전한 온폴리시(on-policy)이고, $\eta$가 1에 가까우면 거의 오프라인이다. DiffusionNFT는 오프폴리시(off-policy) 방식이라 중요도 샘플링 없이 두 정책을 분리할 수 있다.

**적응형 가중치.** 시간 가중치 $w(t)$를 직접 정하는 대신 자기 정규화한 $x_0$ 회귀로 바꾼다.

$$
w(t)\lVert v_\theta-v\rVert_2^2
\;\leftarrow\;
\frac{\lVert x_\theta-x_0\rVert_2^2}{\mathrm{sg}\big(\mathrm{mean}(\mathrm{abs}(x_\theta-x_0))\big)}
$$

$\mathrm{sg}$는 그래디언트 차단이다. 정류 흐름에서는 $x_\theta=x_t-t\,v_\theta$이고 $x_0=x_t-t\,v$이므로 $x_\theta-x_0=-t(v_\theta-v)$다. 이를 대입하면 오른쪽 식은 $t\,\lVert v_\theta-v\rVert_2^2$를 현재 속도 오차의 평균 크기로 나눈 것과 같다. 큰 $t$에 더 큰 비중을 두면서 오차의 규모를 맞추는 가중치다.

> 정리 3.2의 증명은 일반 제곱 오차를 전제로 한다. 적응형 가중치의 분모는 $x_0$에 의존하므로, 식 (6)을 이 손실의 정확한 최적해로 읽을 수는 없다. 두 분기의 분모를 각각 계산한다면 표본별 완전제곱 정리도 그대로 성립하지 않는다.
{: .prompt-warning }

**CFG 제거.** 논문은 CFG를 조건부 모델이 양성, 무조건부 모델이 음성 역할을 하는 오프라인 강화 가이던스로 해석한다. 이 관점에 따라 CFG를 빼고 조건부 모델만으로 정책을 초기화한다. 초기 품질은 낮아지지만 후학습에서 두 모델을 다루는 부담이 없어진다.

## FlowGRPO의 그래디언트는 이득으로 가중한 노이즈다

부록 B.3은 비교 대상인 FlowGRPO가 실제로 무엇을 최적화하는지 분석한다. 1차 SDE 샘플러의 $t\to s$ 스텝($s<t$)은 샘플러에 따른 계수 $l,m,n$으로 쓸 수 있다.

$$
x_s=l(s,t)\,x_t-m(s,t)\,v_\theta(x_t,t)+n(s,t)\,\epsilon,\qquad \epsilon\sim\mathcal{N}(0,\mathbf{I})
\tag{18}
$$

공유된 $x_t$에서 $N$개의 노이즈 $\epsilon^{(i)}$로 갈라져 이득 $A^{(i)}$를 얻는 온폴리시 상황을 가정하면, 가우시안 로그 가능도의 그래디언트가 다음과 같이 정리된다.

$$
\nabla_\theta\mathcal{L}(\theta)=\frac{m(s,t)}{n(s,t)}\nabla_\theta\left[\frac{1}{N}\sum_{i=1}^{N}\big(A^{(i)}\epsilon^{(i)}\big)^\top v_\theta(x_t,t)\right]
\tag{22}
$$

속도장을 이득으로 가중한 주입 노이즈에 맞추는 것이며, 샘플러와 시점 선택은 가중치 $m/n$만 바꾼다. 솔버 제약의 원인도 이 식에서 읽을 수 있다. ODE 스텝처럼 $n(s,t)=0$이면 계수가 정의되지 않고, 탐색 신호가 될 노이즈도 없다.

여기에 스타인 항등식을 적용하면 $m/n$이 소거되어, GRPO 그래디언트는 보상 역전파를 추정하는 식이 된다. $r_s$는 $x_s$에서 남은 구간 $s\to0$의 ODE를 풀어 얻은 이미지의 보상이고, $\sigma$는 GRPO 정규화에 쓰는 전역 표준편차다.

$$
\nabla_\theta\mathcal{L}(\theta)\approx-\frac{1}{\sigma}\,\mathbb{E}_{\epsilon\sim\mathcal{N}(0,\mathbf{I})}
\Big[\nabla_\theta r_s\big(l(s,t)x_t-m(s,t)v_\theta(x_t,t)+n(s,t)\epsilon\big)\Big]
\tag{26}
$$

직접 역전파하는 ReFL 같은 방법과 비교하면 추정 분산이 커지는 대신 $s\to0$ 구간을 미분하지 않아도 된다.

앞에서 전개한 DiffusionNFT의 표본별 목표와 나란히 놓으면 차이가 드러난다. FlowGRPO의 회귀 신호는 이득과 스텝별 주입 노이즈의 곱이고, DiffusionNFT의 신호는 이득과 $v-v^{\mathrm{old}}$의 곱이다. 후자는 최종 이미지와 새로 뽑은 순방향 노이즈만으로 계산되므로 샘플러의 확률성에 의존하지 않는다고 해석할 수 있다.

이 절에 쓰인 식의 유도는 [추론 모델과 확산 모델의 강화학습: GRPO에서 Flow-GRPO까지](/posts/math-rl-generative/)에서 다룬다.

## 단일 보상 비교: 최종 점수보다 큰 학습 시간의 차이

실험은 SD3.5-Medium을 512×512 해상도에서 LoRA($\alpha=64$, $r=32$)로 미세조정한다. 학습률은 3e-4, 에폭당 48개 그룹, 그룹 크기는 24로 FlowGRPO와 맞췄다. 단일 보상 비교에서는 롤아웃 샘플링을 10스텝으로 고정하고, 평가는 40스텝 1차 ODE 샘플러로 한다.

논문이 벽시계 시간 기준으로 보고한 효율은 GenEval 25배, OCR 24배, PickScore 8배, HPSv2.1 3배다. 규칙 기반 보상에서 차이가 크고 모델 기반 보상에서는 작다.

아래 표는 두 방법을 모두 CFG 없는 기반 모델에서 시작해 한 가지 보상으로 학습한 결과다. 굵은 값이 학습에 쓴 보상이다.

| 방법 | 반복 | GenEval | OCR | PickScore | ClipScore | HPSv2.1 | Aesthetic | ImgRwd | UniRwd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FlowGRPO | 4k | **0.97** | 0.30 | 21.78 | 0.277 | 0.248 | 5.15 | 0.74 | 2.87 |
| DiffusionNFT | 1k | **0.98** | 0.36 | 21.92 | 0.271 | 0.251 | 5.33 | 0.68 | 2.91 |
| FlowGRPO | 1k | 0.66 | **0.96** | 21.94 | 0.280 | 0.257 | 5.18 | 0.31 | 2.86 |
| DiffusionNFT | 150 | 0.54 | **0.97** | 21.63 | 0.281 | 0.246 | 5.19 | 0.37 | 2.81 |
| FlowGRPO | 4k | 0.54 | 0.60 | **23.62** | 0.257 | 0.295 | 6.42 | 1.17 | 3.17 |
| DiffusionNFT | 2k | 0.53 | 0.64 | **24.03** | 0.270 | 0.315 | 6.17 | 1.29 | 3.40 |

학습 대상 보상에서는 DiffusionNFT가 세 경우 모두 더 적은 반복으로 약간 높은 점수에 도달한다. 초록에서 비교한 FlowGRPO의 GenEval 0.95는 CFG를 쓰고 5k 넘게 학습한 값이며, 그림 1(a)의 25배도 이 0.95 곡선을 상대로 한 비교다. CFG 없이 시작한 위 표에서는 FlowGRPO도 0.97까지 오르므로, 이 과제의 주된 차이는 최종 점수보다 거기까지 드는 학습량에 있다.

학습하지 않은 지표까지 일관되게 앞서는 것은 아니다. 예를 들어 GenEval로 학습했을 때 ClipScore와 ImageReward, PickScore로 학습했을 때 Aesthetic은 FlowGRPO 쪽이 높다. 논문은 OCR 보상만으로 학습하면 다른 지표로의 일반화가 나빠진다고 밝히고, OCR 학습 모델의 비OCR 지표를 평가할 때는 CFG를 켰다. 따라서 OCR 학습 행의 나머지 열은 다른 행과 평가 조건이 다르다.

## 다섯 보상을 함께 학습한 2.5B 모델

다중 보상 학습은 GenEval, OCR, PickScore, ClipScore, HPSv2.1을 대상으로 하고, Aesthetic, ImageReward, UnifiedReward는 학습에 쓰지 않은 평가 지표로 남겼다. CFG 없는 초기 모델의 품질이 낮아 순서를 나눠 학습한다.

1. Pick-a-Pic에서 모델 기반 보상 세 가지로 800회
2. GenEval 데이터에서 GenEval과 위 세 보상으로 300회
3. 다시 1번 구성으로 200회, 2번 구성으로 200회
4. OCR 데이터에서 OCR과 위 세 보상으로 100회

보상은 같은 비중으로 더하며 PickScore는 26으로 나눠 $[0,1]$에 맞춘다. 샘플링은 40스텝, $\beta=0.1$이다. 이 단계별 횟수를 더한 값은 아래 표의 1.7k와 정확히 일치하지 않으므로, 재현할 때는 단계 일정과 총 반복 수를 따로 확인해야 한다.

| 모델 | 반복 | GenEval | OCR | PickScore | ClipScore | HPSv2.1 | Aesthetic | ImgRwd | UniRwd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SD-XL (1024×1024) | — | 0.55 | 0.14 | 22.42 | 0.287 | 0.280 | 5.60 | 0.76 | 2.93 |
| SD3.5-L (1024×1024) | — | 0.71 | 0.68 | 22.91 | 0.289 | 0.288 | 5.50 | 0.96 | 3.25 |
| FLUX.1-Dev | — | 0.66 | 0.59 | 22.84 | 0.295 | 0.274 | 5.71 | 0.96 | 3.27 |
| SD3.5-M, CFG 없음 | — | 0.24 | 0.12 | 20.51 | 0.237 | 0.204 | 5.13 | -0.58 | 2.02 |
| SD3.5-M + CFG | — | 0.63 | 0.59 | 22.34 | 0.285 | 0.279 | 5.36 | 0.85 | 3.03 |
| + CFG + FlowGRPO (GenEval 학습) | >5k | 0.95 | 0.66 | 22.51 | 0.293 | 0.274 | 5.32 | 1.06 | 3.18 |
| + CFG + FlowGRPO (OCR 학습) | 2k | 0.66 | 0.92 | 22.41 | 0.290 | 0.280 | 5.32 | 0.95 | 3.15 |
| + CFG + FlowGRPO (PickScore 학습) | 4k | 0.54 | 0.68 | 23.50 | 0.280 | 0.316 | 5.90 | 1.29 | 3.37 |
| + DiffusionNFT, CFG 없음 | 1.7k | 0.94 | 0.91 | 23.80 | 0.293 | 0.331 | 6.01 | 1.49 | 3.49 |

FlowGRPO 세 행은 각각 단일 보상으로 학습한 공식 체크포인트이고, DiffusionNFT는 모델 하나가 모든 열을 담당한다. DiffusionNFT는 CFG를 켠 원본 SD3.5-M을 여덟 지표에서 모두 앞선다. GenEval과 OCR은 0.94와 0.91로, FlowGRPO 체크포인트의 최고값인 0.95와 0.92보다 조금 낮다.

논문은 8B인 SD3.5-L과 12B인 FLUX.1-Dev도 앞선다고 정리하지만, ClipScore만은 FLUX.1-Dev가 0.295로 0.293인 DiffusionNFT보다 높다. SD-XL과 SD3.5-L은 1024×1024에서 평가했으므로 해상도 조건도 같지 않다.

## 음성 손실을 뺀 붕괴와 η·β의 속도–안정성 교환

**음성 손실.** $v^-_\theta$에 대한 손실을 제거하면 온라인 학습 중 보상이 거의 즉시 붕괴한다. 논문은 RFT가 여전히 강한 기준선인 언어 모델과 다른 양상이라고 설명한다.

**데이터 수집 솔버.** ODE 샘플러가 SDE보다 낫고, 노이즈에 민감한 PickScore에서 차이가 특히 크다. 2차 ODE는 GenEval에서 1차보다 약간 앞서고 PickScore에서는 비슷하다. 생성 이미지가 보상 평가 대상이면서 동시에 학습 데이터이므로 수집 품질이 결과에 직접 반영된다.

**소프트 업데이트.** $\eta_i=0$은 초반이 빠르지만 200회 전에 무너지고, $\eta_i=0.9$는 수렴이 매우 느리다. 작은 값에서 시작해 점차 키우는 $\eta_i=\min(0.001i,\,0.5)$가 기본값이다. OCR은 100회 안에 보상이 1에 가까워지지만 불안정해서 상한을 단일 보상 학습에서 0.999, 다중 보상 학습에서 0.95로 높였다.

![데이터 수집 솔버별 GenEval·PickScore 곡선과 소프트 업데이트 전략별 GenEval 곡선](/assets/img/posts/diffusionnft-online-diffusion-reinforcement-with/figure6.png){: w="800" }
_그림 4. 데이터 수집 솔버를 바꿨을 때의 GenEval(a)과 PickScore(b), 소프트 업데이트 전략을 바꿨을 때의 GenEval(오른쪽). 논문 Figure 7, Figure 8_

**시간 가중치.** 큰 $t$에 더 큰 가중치를 주면 안정적이고, $w(t)=1-t$처럼 작은 $t$를 강조하면 붕괴한다. 논문 Figure 9에서 $w(t)=1-t$ 곡선은 GenEval과 PickScore 모두 300회가 되기 전에 그래프 범위 아래로 떨어지지만, $w(t)=1$과 $w(t)=t$, 적응형 가중치는 500회 무렵까지 무너지지 않는다. 적응형 가중치는 수동으로 정한 방식과 같거나 더 나은 결과를 냈다. 정류 흐름에서 적응형 가중치가 $t$에 비례하는 인자를 품는다는 앞의 전개와 방향이 맞는다.

**가이던스 강도.** 논문 Figure 10은 $\beta=0.01$, $1.0$, $10.0$을 GenEval에서 비교한다. 0.01은 초반 상승이 빠르지만 크게 흔들리다 500회 전에 무너지고, 10.0은 안정적인 대신 점수가 더디게 오른다. 논문은 $\beta$가 1 근처일 때 안정적이라고 보고, 실제 설정으로는 1 또는 보상을 더 빨리 올리기 위한 0.1을 쓴다. 0.1은 이 그림의 비교 대상에 들어 있지 않다. 식 (6)으로 보면 $\beta=0.1$에서 계수 $2/\beta$는 20이 되어 기존 정책에서 훨씬 먼 목표를 향한다.

새 보상에 적용할 때는 $\beta=1$과 기본 $\eta_i$에서 시작하고, 보상이 빠르게 포화한 뒤 흔들리면 $\eta$의 상한을 올리는 순서가 논문의 설정과 맞는다.

## 정리가 보장하는 최적해와 SD3.5-M 실험의 범위

정리 3.2가 보장하는 것은 무한한 데이터와 모델 용량에서 식 (5)의 최적 **속도장**이다. 논문이 정책 개선을 명시적으로 보인 예는 식 (3)에서 $\beta=\alpha(x_t)$로 두어 $v^*=v^+$가 되는 경우다. 실제 학습은 상수 $\beta$를 쓰므로 최적해는 $v^{\mathrm{old}}+\frac{2}{\beta}\alpha(x_t)(v^+-v^{\mathrm{old}})$이고, $\alpha(x_t)$에 따라 $v^+$에 못 미치거나 지나친다. 이 속도장에서 샘플링한 분포의 평균 보상이 반드시 오른다는 결론은 정리 3.2만으로 나오지 않으며, 실험의 보상 곡선이 그 부분을 뒷받침한다.

가능도 계산을 없앤 뒤에도 학습의 안정성은 설정에 좌우된다. 시간 가중치, $\eta_i$, 음성 손실 중 하나만 잘못 정해도 붕괴나 불안정이 관찰됐고, OCR처럼 보상이 빨리 포화하는 과제는 별도 일정이 필요했다.

실험의 기반 모델은 SD3.5-Medium이고 해상도는 512×512, 학습은 LoRA로 이루어졌다. 저자들은 이 방식이 여러 모달리티를 아우르는 오프폴리시 강화학습으로 이어질 수 있다고 전망하지만, 위의 정량 결과는 텍스트–이미지 생성에 한정된다. 정리의 유도가 일반적인 $\alpha_t$, $\sigma_t$로 쓰여 있어 다른 연속 데이터의 확산 모델로 옮겨 볼 여지는 있으나, 이는 유도의 형식에서 끌어낸 해석이고 논문이 검증한 범위는 아니다. 옮긴다면 안정적인 $\beta$와 $\eta_i$의 범위부터 새로 확인해야 한다.
