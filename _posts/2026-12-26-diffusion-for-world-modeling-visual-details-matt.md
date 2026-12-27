---
title: "Diffusion for World Modeling: Visual Details Matter in Atari"
seo_title: "DIAMOND 논문 리뷰: 확산 월드 모델에서 학습하는 에이전트"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/diffusion-for-world-modeling-visual-details-matt/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, world-model, reinforcement-learning, atari]
description: "DIAMOND는 이산 토큰 대신 이미지 공간에서 다음 프레임을 생성하는 확산 월드 모델 안에서 에이전트를 학습시킨다. EDM 전처리와 3단계 디노이징의 근거, Atari 100k와 CS:GO 결과가 적용되는 범위를 정리한다."
related: [edm, ddpm, score-sde, mastering-diverse-control-tasks-through-world-mo]
paper:
  authors: "Eloi Alonso, Adam Jelley, Vincent Micheli, Anssi Kanervisto, Amos Storkey, Tim Pearce, François Fleuret"
  venue: "NeurIPS 2024"
  presentation: "Spotlight"
  institutions: ["University of Geneva", "University of Edinburgh", "Microsoft Research"]
  url: "https://diamond-wm.github.io"
  code: "https://github.com/eloialonso/diamond"
---

DIAMOND(DIffusion As a Model Of eNvironment Dreams)는 확산 모델(diffusion model)로 만든 월드 모델(world model) 안에서 강화학습 에이전트를 학습시키는 방법이다. 환경을 이산 잠재 변수로 압축하지 않고 다음 프레임을 이미지 공간에서 바로 생성하며, 프레임당 디노이징(denoising)을 3단계로 묶어 비용을 제한한다. Atari 100k 벤치마크에서 평균 사람 정규화 점수(human-normalized score, HNS) 1.46을 기록했고, 같은 계열의 월드 모델을 Counter-Strike: Global Offensive(CS:GO) 플레이 영상으로 학습시켜 키보드와 마우스로 조작하는 신경망 게임 엔진으로도 실행했다.

## 이산 토큰 압축에서 사라지는 몇 픽셀

월드 모델은 환경의 생성 모델이다. 에이전트가 실제 환경에서 데이터를 모으고, 그 데이터로 월드 모델을 학습시키고, 에이전트는 월드 모델이 만든 궤적 안에서 학습한다. 마지막 단계를 상상 속 학습(training in imagination)이라 부르며, 실제 환경과의 상호작용을 줄이는 것이 목적이다.

IRIS, DreamerV3, STORM 같은 최근 방법은 환경 동역학을 이산 잠재 변수의 시퀀스로 모델링하는 경우가 많다. 이산화는 여러 스텝을 이어 예측할 때 오차가 누적되는 문제를 줄이는 데 도움이 되지만, 압축 과정에서 정보를 잃을 수 있다. 멀리 있는 신호등이나 보행자처럼 화면에서 차지하는 면적은 작아도 정책을 바꿔야 하는 요소가 있으면 이 손실이 문제가 된다. 토큰 수를 늘리면 손실은 줄지만 계산이 늘어난다. 논문 부록의 3D 환경 실험에서 IRIS는 프레임당 토큰을 16개에서 64개로 늘렸을 때 생성 속도가 4.2Hz에서 1.5Hz로 떨어졌다.

확산 모델을 대안으로 삼은 근거는 두 가지다. 조건을 주기 쉬워 에이전트의 행동을 충실히 반영할 수 있고, 다봉(multimodal) 분포를 모드 붕괴 없이 표현할 수 있다. 앞의 성질은 행동과 결과를 잇는 신용 할당(credit assignment)에, 뒤의 성질은 학습 시나리오의 다양성에 연결된다. 반면 디노이징을 여러 번 반복해야 하므로, 프레임마다 네트워크를 몇 번 호출하는지가 곧 에이전트 학습 비용이 된다. 이 논문의 설계 결정은 대부분 적은 호출 횟수로 긴 롤아웃을 안정시키는 문제에 모여 있다.

## 다음 프레임 예측을 조건부 디노이징으로 쓰기

시간 축이 두 개이므로 표기를 먼저 고정한다. 아래첨자 $t$는 환경의 시간, 위첨자 $\tau \in [0, \mathcal{T}]$는 확산 시간이다. $\mathbf{x}^0_t$는 환경 시각 $t$의 깨끗한 프레임이고, $\mathbf{x}^\tau_t$는 같은 프레임에 $\tau$ 수준의 노이즈를 섞은 것이다. 환경은 부분 관측 마르코프 결정 과정(POMDP)으로 두며, 에이전트는 상태 대신 이미지 관측만 본다.

순방향 과정은 드리프트 $\mathbf{f}$와 확산 계수 $g$를 가진 확률 미분 방정식(SDE)이고, 샘플을 생성하려면 그 역과정을 풀어야 한다.

$$
d\mathbf{x} = [\mathbf{f}(\mathbf{x}, \tau) - g(\tau)^2 \nabla_{\mathbf{x}} \log p^\tau(\mathbf{x})]\, d\tau + g(\tau)\, d\bar{\mathbf{w}} \tag{2}
$$

$\bar{\mathbf{w}}$는 역방향 위너 과정이다. $\mathbf{f}$와 $g$는 설계자가 정하므로 모르는 것은 스코어 함수 $\nabla_{\mathbf{x}} \log p^\tau(\mathbf{x})$뿐이다. $\mathbf{f}$가 아핀(affine)이면 임의의 $\tau$까지 가우시안 커널 $p^{0\tau}$로 한 번에 노이즈를 넣을 수 있고, 스코어 학습은 디노이징 스코어 매칭이 된다.

$$
\mathcal{L}(\theta) = \mathbb{E}\left[ \lVert \mathbf{S}_\theta(\mathbf{x}^\tau, \tau) - \nabla_{\mathbf{x}^\tau} \log p^{0\tau}(\mathbf{x}^\tau \mid \mathbf{x}^0) \rVert^2 \right] \tag{3}
$$

여기서 $\mathbf{D}_\theta(\mathbf{x}^\tau, \tau) = \mathbf{S}_\theta(\mathbf{x}^\tau, \tau)\,\sigma^2(\tau) + \mathbf{x}^\tau$로 재매개변수화하면 목적함수가 깨끗한 이미지를 복원하는 L2 손실로 바뀐다.

$$
\mathcal{L}(\theta) = \mathbb{E}\left[ \lVert \mathbf{D}_\theta(\mathbf{x}^\tau, \tau) - \mathbf{x}^0 \rVert^2 \right] \tag{4}
$$

평균이 $\mathbf{x}^0$이고 공분산이 $\sigma^2(\tau)\mathbf{I}$인 커널로 식 (3)을 전개하면 이 관계를 확인할 수 있다. 커널의 스코어는 $(\mathbf{x}^0 - \mathbf{x}^\tau)/\sigma^2(\tau)$이고 $\mathbf{S}_\theta = (\mathbf{D}_\theta - \mathbf{x}^\tau)/\sigma^2(\tau)$이므로, 두 항의 차이는 $(\mathbf{D}_\theta - \mathbf{x}^0)/\sigma^2(\tau)$가 된다. 따라서 식 (3)은 식 (4)의 오차에 $1/\sigma^4(\tau)$ 가중치를 곱한 형태이고, 식 (4)는 노이즈 수준별 가중치를 뺀 것이다. 각 $\tau$에서의 최적해는 같지만, 유한한 용량의 네트워크가 어느 노이즈 수준에 집중하는지는 달라진다.

월드 모델에 필요한 것은 무조건부 분포가 아니라 $p(\mathbf{x}_{t+1} \mid \mathbf{x}_{\le t}, a_{\le t})$다. 상태를 직접 볼 수 없으므로 과거 관측과 행동의 이력을 조건으로 넣는다.

$$
\mathcal{L}(\theta) = \mathbb{E}\left[ \lVert \mathbf{D}_\theta(\mathbf{x}^\tau_{t+1}, \tau, \mathbf{x}^0_{\le t}, a_{\le t}) - \mathbf{x}^0_{t+1} \rVert^2 \right] \tag{5}
$$

노이즈는 예측 대상인 다음 프레임에만 들어가고 과거 프레임은 깨끗한 상태로 조건에 들어간다. 생성할 때는 방금 만든 프레임과 정책이 고른 행동이 다음 스텝의 조건이 된다. 학습 때는 리플레이 데이터의 실제 프레임을 조건으로 받지만 상상 속에서는 모델 자신의 출력을 조건으로 받기 때문에, 한 프레임의 오차가 이후 프레임으로 전파된다.

## 노이즈가 클수록 깨끗한 프레임을 맞히게 하는 EDM 전처리

DIAMOND는 [DDPM](/posts/ddpm/) 대신 [EDM](/posts/edm/)(Karras et al., 2022)의 정식화를 쓴다. 섭동 커널은 $\mathcal{N}(\mathbf{x}^\tau_{t+1}; \mathbf{x}^0_{t+1}, \sigma^2(\tau)\mathbf{I})$이며, 이는 $\mathbf{f}(\mathbf{x}, \tau) = \mathbf{0}$, $g(\tau) = \sqrt{2\dot{\sigma}(\tau)\sigma(\tau)}$에 해당한다. 드리프트가 없으므로 원본 프레임의 크기는 그대로 두고 노이즈만 더한다.

디노이저 $\mathbf{D}_\theta$는 신경망 $\mathbf{F}_\theta$의 출력을 그대로 쓰지 않고, 노이즈 섞인 입력과 가중합한다.

$$
\mathbf{D}_\theta(\mathbf{x}^\tau_{t+1}, y^\tau_t) = c^\tau_{\mathrm{skip}}\, \mathbf{x}^\tau_{t+1} + c^\tau_{\mathrm{out}}\, \mathbf{F}_\theta\left( c^\tau_{\mathrm{in}}\, \mathbf{x}^\tau_{t+1},\, y^\tau_t \right) \tag{6}
$$

$y^\tau_t := (c^\tau_{\mathrm{noise}}, \mathbf{x}^0_{\le t}, a_{\le t})$는 조건 변수를 묶은 것이고, $\sigma_{\mathrm{data}} = 0.5$는 데이터 분포의 표준편차로 둔 값이다.

| 계수 | 정의 | 역할 |
|---|---|---|
| $c^\tau_{\mathrm{in}}$ | $1/\sqrt{\sigma(\tau)^2 + \sigma_{\mathrm{data}}^2}$ | 노이즈 수준과 무관하게 네트워크 입력의 분산을 1로 맞춤 |
| $c^\tau_{\mathrm{out}}$ | $\sigma(\tau)\sigma_{\mathrm{data}}/\sqrt{\sigma(\tau)^2 + \sigma_{\mathrm{data}}^2}$ | 네트워크가 맞혀야 할 출력의 분산을 1로 맞춤 |
| $c^\tau_{\mathrm{skip}}$ | $\sigma_{\mathrm{data}}^2/(\sigma_{\mathrm{data}}^2 + \sigma^2(\tau))$ | 입력을 얼마나 그대로 통과시킬지 결정 |
| $c^\tau_{\mathrm{noise}}$ | $\frac{1}{4}\log(\sigma(\tau))$ | 네트워크에 알려 줄 노이즈 수준의 경험적 변환 |

식 (6)을 식 (5)에 넣으면 $\mathbf{F}_\theta$가 실제로 무엇을 학습하는지 보인다.

$$
\mathcal{L}(\theta) = \mathbb{E}\Big[ \lVert \underbrace{\mathbf{F}_\theta\left( c^\tau_{\mathrm{in}} \mathbf{x}^\tau_{t+1}, y^\tau_t \right)}_{\text{네트워크 예측}} - \underbrace{\frac{1}{c^\tau_{\mathrm{out}}}\left( \mathbf{x}^0_{t+1} - c^\tau_{\mathrm{skip}} \mathbf{x}^\tau_{t+1} \right)}_{\text{학습 목표}} \rVert^2 \Big] \tag{7}
$$

$\sigma(\tau)$를 $\sigma$로 줄여 쓰고 학습 목표에 $\mathbf{x}^\tau_{t+1} = \mathbf{x}^0_{t+1} + \sigma\boldsymbol{\epsilon}$, $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$를 대입해 전개하면 신호와 노이즈의 비율이 드러난다.

$$
\frac{1}{c^\tau_{\mathrm{out}}}\left( \mathbf{x}^0_{t+1} - c^\tau_{\mathrm{skip}} \mathbf{x}^\tau_{t+1} \right)
= \frac{\sigma}{\sigma_{\mathrm{data}}\sqrt{\sigma^2 + \sigma_{\mathrm{data}}^2}}\, \mathbf{x}^0_{t+1}
- \frac{\sigma_{\mathrm{data}}}{\sqrt{\sigma^2 + \sigma_{\mathrm{data}}^2}}\, \boldsymbol{\epsilon}
$$

- $\sigma \gg \sigma_{\mathrm{data}}$이면 둘째 항이 사라지고 목표는 $\mathbf{x}^0_{t+1}/\sigma_{\mathrm{data}}$에 가까워진다. 입력에 신호가 거의 없으므로 네트워크는 과거 프레임과 행동만으로 다음 프레임을 예측해야 한다.
- $\sigma \to 0$이면 첫 항이 사라지고 목표는 $-\boldsymbol{\epsilon}$이 된다. 입력이 이미 정답에 가까운 구간에서 입력을 복사하는 자명한 문제가 되지 않도록 섞인 노이즈를 맞히게 한다.

$\mathbf{x}^0_{t+1}$의 표준편차가 $\sigma_{\mathrm{data}}$이고 노이즈와 독립이면 두 항의 분산은 각각 $\sigma^2/(\sigma^2 + \sigma_{\mathrm{data}}^2)$과 $\sigma_{\mathrm{data}}^2/(\sigma^2 + \sigma_{\mathrm{data}}^2)$이고 합은 1이다. $c^\tau_{\mathrm{out}}$이 표와 같은 모양인 이유가 여기서 확인된다.

식 (5)에 식 (6)을 그대로 대입하면 식 (7) 안쪽에 $(c^\tau_{\mathrm{out}})^2$이 곱해진다. 식 (7)은 이 가중치를 뺀 형태인데, 논문의 Algorithm 1은 손실을 $\lVert \hat{\mathbf{x}}^0_{t+1} - \mathbf{x}^0_{t+1} \rVert^2$로 적는다. 두 표기는 노이즈 수준별 가중치가 다르므로, 재구현할 때는 손실을 $\mathbf{F}_\theta$의 출력 공간에서 계산할지 픽셀 공간에서 계산할지 공개 코드와 맞춰 봐야 한다.

노이즈 스케줄의 양 끝에서는 이 목적함수의 분산이 크다. 그래서 $\log(\sigma(\tau)) \sim \mathcal{N}(P_{\mathrm{mean}}, P_{\mathrm{std}}^2)$에서 $P_{\mathrm{mean}} = -0.4$, $P_{\mathrm{std}} = 1.2$로 노이즈 수준을 뽑아 학습을 중간 구간에 집중시킨다.

## Breakout 1000스텝 롤아웃에서 갈린 DDPM과 EDM

이미지 생성에서 DDPM은 천 단계, Stable Diffusion은 수백 단계의 디노이징을 썼다. 월드 모델에서는 이 단계 수가 상상 궤적을 만드는 비용에 직접 곱해진다. 비교 대상인 IRIS가 환경 스텝마다 함수 평가 횟수(Number of Function Evaluations, NFE) 16회를 쓰므로, 계산량을 비슷하게 맞추려면 많아도 수십 단계, 되도록 그보다 적어야 한다. 저자들은 같은 네트워크 구조의 DDPM 변형과 EDM 변형을 Breakout 전문가 정책으로 모은 동일한 10만 프레임에 학습시키고, 디노이징 $n \le 10$단계로 $t = 1000$까지 자기회귀 생성을 돌렸다.

![DDPM 기반과 EDM 기반 월드 모델이 Breakout에서 생성한 1000스텝 궤적 비교](/assets/img/posts/diffusion-for-world-modeling-visual-details-matt/figure3.jpg){: w="800" }
_그림 1. 왼쪽이 DDPM, 오른쪽이 EDM이다. 아래 행으로 갈수록 디노이징 단계 수가 줄어든다. DDPM은 단계가 적을수록 오차가 빨리 쌓이고, EDM은 1단계에서도 화면 구조를 유지한다. (논문 Figure 3)_

DDPM 변형은 빠르게 분포 밖으로 벗어났고, EDM 변형은 1단계에서도 안정적이었다. 부록의 정량 평가도 같은 방향이다. 학습에서 제외한 참조 궤적 400개를 같은 시작 프레임과 같은 행동열로 1000스텝씩 따라가며 픽셀 거리를 쟀을 때, DDPM은 단계를 늘릴수록 안정되지만 10단계에서도 1단계 EDM보다 불안정했다. 논문은 EDM에서 측정된 거리가 DDPM처럼 색이 무너진 결과가 아니라 상상한 궤적의 내용이 참조와 달라진 결과라고 설명한다.

논문은 원인을 학습 목표의 차이에서 찾는다. DDPM의 노이즈 예측 네트워크 $\xi_\theta$는 노이즈가 지배적인 구간에서 입력을 그대로 출력하는 항등 함수로 수렴한다. 입력이 거의 노이즈이므로 복사만 해도 손실이 작기 때문이다. 그런데 샘플링은 바로 이 구간에서 시작하므로 첫 단계의 스코어 추정이 부정확하고, 단계 수가 적으면 이를 바로잡을 기회도 적다. EDM은 같은 구간에서 깨끗한 이미지를 예측하도록 학습되므로 스코어를 더 정확히 추정하고, 적은 단계로도 품질이 더 좋은 프레임을 만든다. 이 안정성 비교는 Breakout 한 게임에서 이뤄졌다.

## Boxing의 흐릿한 상대 선수와 디노이징 3단계

EDM이 1단계에서도 안정적이라면 $n = 1$이 가장 싸다. 문제는 L2 복원 손실의 최적해가 가능한 복원들의 기댓값이라는 데 있다. 다음 프레임의 분포가 다봉이면 한 번에 예측한 평균은 어느 모드에도 속하지 않는 흐릿한 이미지가 될 수 있다. 여러 단계로 풀면 중간 결과가 다음 단계의 입력으로 들어가면서 샘플이 한쪽 모드로 끌려간다.

![Boxing에서 1단계 샘플링과 3단계 샘플링의 생성 프레임 비교](/assets/img/posts/diffusion-for-world-modeling-visual-details-matt/figure4.png){: w="700" }
_그림 2. 위 행이 1단계, 아래 행이 3단계 샘플링이다. 정책이 조종하지 않는 검은 선수만 1단계에서 흐려진다. (논문 Figure 4)_

Boxing에서는 이 차이가 한 화면 안에 함께 보인다. 흰 선수는 정책이 조종하므로 행동 조건이 위치를 결정하고, 1단계로도 맞게 그려진다. 검은 선수의 움직임은 예측할 수 없어 1단계에서는 가능한 위치들이 겹쳐 번진다. 저자들은 이 관찰을 근거로 Atari 실험의 기본값을 $n = 3$으로 정했다.

$n = 3$일 때 점수가 가장 높았던 10개 게임에서 $n = 1$과 비교한 결과는 다음과 같다. $n = 1$은 시드 하나의 결과라 분산이 더 크다.

| 게임 | $n = 3$ (기본) | $n = 1$ |
|---|---:|---:|
| Amidar | **225.8** | 191.8 |
| Assault | **1526.4** | 782.5 |
| Asterix | 3698.5 | **6687.0** |
| Boxing | **86.9** | 41.9 |
| Breakout | **132.5** | 50.8 |
| CrazyClimber | **99167.8** | 87233.0 |
| Kangaroo | **5382.2** | 1710.0 |
| Krull | 8610.1 | **9105.1** |
| Pong | 20.4 | **20.9** |
| RoadRunner | **20673.2** | 5084.0 |
| 평균 HNS (10개 게임) | **3.052** | 1.962 |

평균과 Boxing의 하락은 다봉성 설명과 맞는다. 그러나 Asterix, Krull, Pong에서는 1단계가 더 높았고, 전이가 결정적이어서 1단계로도 정확히 모델링된다고 설명한 Breakout의 점수는 132.5에서 50.8로 떨어졌다. 롤아웃이 눈으로 보기에 안정적이라는 사실만으로 에이전트 점수를 예측하기는 어렵다고 해석할 수 있다. 게임을 $n = 3$의 성적으로 골랐다는 점도 비교를 $n = 3$에 유리하게 만들 수 있다.

샘플러는 결정론적인 오일러(Euler) 방법이다. 오일러 방법의 국소 절단 오차는 스텝 크기 $h$에 대해 $O(h^2)$이므로 단계를 늘리면 오차가 줄지만 NFE도 함께 늘어난다. 논문은 고차 샘플러의 추가 NFE나 확률적 샘플링의 복잡성 없이도 오일러 방법이 효과적이었다고 보고한다.

## 확산 U-Net 안에서 REINFORCE를 돌리는 학습 루프

DIAMOND는 세 네트워크로 이뤄진다. 관측은 $64 \times 64 \times 3$ 이미지이고 조건으로 쓰는 이력 길이는 $L = 4$다.

| 네트워크 | 구조 | 조건 입력 방식 |
|---|---|---|
| 확산 모델 $\mathbf{D}_\theta$ | 2D U-Net | 과거 프레임은 채널 방향 연결, 행동과 확산 시간은 적응형 그룹 정규화 |
| 보상·종료 모델 $R_\psi$ | CNN + LSTM(512차원) | 행동은 적응형 그룹 정규화 |
| 액터-크리틱 $\pi_\phi, V_\phi$ | 마지막 층만 분리한 CNN + LSTM(512차원) | 프레임 입력 |

보상과 종료는 스칼라 예측이므로 확산 모델에 합치지 않고 별도 모델로 둔다. 식 (6)의 전처리, 로그 정규 분포의 노이즈 샘플링, 논문의 Algorithm 1을 계산 순서로 옮기면 다음과 같다.

```python
# 의사코드: 함수 이름은 설명용이다.
sigma_data, P_mean, P_std = 0.5, -0.4, 1.2

def denoise(x_noisy, sigma, past_obs, past_act):
    s = sqrt(sigma**2 + sigma_data**2)
    c_in, c_out = 1 / s, sigma * sigma_data / s
    c_skip = sigma_data**2 / s**2
    c_noise = log(sigma) / 4
    h = concat_channels(c_in * x_noisy, past_obs)      # 채널 수 3(L+1)
    return c_skip * x_noisy + c_out * unet(h, cond=(c_noise, past_act))

def diffusion_loss(past_obs, past_act, next_obs):
    sigma = exp(P_mean + P_std * randn())              # 로그 정규 분포
    x_noisy = next_obs + sigma * randn_like(next_obs)  # 다음 프레임에만 노이즈
    return squared_norm(denoise(x_noisy, sigma, past_obs, past_act) - next_obs)

def imagine(obs, act, H=15, L=4, n=3):
    # obs: 리플레이에서 뽑은 L개 프레임, act: 그 사이의 L-1개 행동
    burn_in_lstm(reward_end_model, actor_critic, obs, act)
    for _ in range(H):
        act.append(sample(policy(obs[-1])))
        r, d = sample(reward_end_model(obs[-1], act[-1]))
        store(r, d)
        obs.append(euler_sample(denoise, obs[-L:], act[-L:], steps=n))
    return obs, act
```

구현에서 어긋나기 쉬운 지점은 다음과 같다.

- **$c_{\mathrm{in}}$의 적용 범위**: 식 (6)에서 $c^\tau_{\mathrm{in}}$은 노이즈 섞인 프레임에만 곱해진다. 과거 프레임은 $y^\tau_t$에 속하는 조건이므로 같은 텐서로 이어 붙이더라도 스케일을 따로 다룬다.
- **확산 시간의 정의**: Algorithm 1은 $\tau := \sigma$로 둔다. 이때 $\dot{\sigma} = 1$이므로 $g(\tau) = \sqrt{2\tau}$다. 다른 스케줄을 쓰면 $g$도 함께 바뀐다.
- **LSTM 초기 상태**: 상상을 시작하기 전에 조건 프레임으로 $R_\psi$, $\pi_\phi$, $V_\phi$의 은닉 상태를 채운다(burn-in). 보상·종료 모델의 학습 시퀀스 길이 19는 burn-in 4와 상상 길이 15를 더한 값이다.
- **보상의 부호화**: $R_\psi$의 보상 손실은 $\mathrm{sign}(r_i)$에 대한 교차 엔트로피다. 보상의 크기는 학습되지 않는다.

에이전트의 가치 목표는 $\lambda$-return이다. $r_t$와 $d_t$는 월드 모델이 예측한 보상과 종료 여부다.

$$
\Lambda_t = \begin{cases}
r_t + \gamma(1 - d_t)\left[(1 - \lambda)V_\phi(\mathbf{x}_{t+1}) + \lambda\Lambda_{t+1}\right] & \text{if } t < H \\
V_\phi(\mathbf{x}_H) & \text{if } t = H
\end{cases} \tag{14}
$$

$\gamma = 0.985$는 할인율이다. $\lambda = 0.95$는 한 스텝 부트스트랩과 긴 리턴 사이에서 편향과 분산을 조절하고, $(1 - d_t)$는 에피소드가 끝난 뒤의 가치를 차단한다. 상상은 $H = 15$에서 잘리므로 그 이후의 보상은 $V_\phi(\mathbf{x}_H)$가 대신한다. 가치망은 $\mathrm{sg}(\Lambda_t)$와의 제곱 오차를 줄이도록 학습하며, $\mathrm{sg}$는 기울기 차단이다. 정책은 가치망을 기준선으로 쓰는 REINFORCE로 학습한다.

$$
\mathcal{L}_\pi(\phi) = -\mathbb{E}_{\pi_\phi}\left[\sum_{t=0}^{H-1}\log\left(\pi_\phi\left(a_t \mid \mathbf{x}_{\le t}\right)\right)\mathrm{sg}\left(\Lambda_t - V_\phi(\mathbf{x}_t)\right) + \eta\,\mathcal{H}\left(\pi_\phi\left(a_t \mid \mathbf{x}_{\le t}\right)\right)\right] \tag{16}
$$

기준선 $V_\phi(\mathbf{x}_t)$를 빼는 것은 기울기의 분산을 줄이기 위해서고, 엔트로피 항($\eta = 0.001$)은 탐색을 유지한다. 이 목적함수는 월드 모델을 통과하는 기울기를 요구하지 않는다. 분산이 큰 REINFORCE를 쓸 수 있는 배경으로 논문은 상상 속에서 온폴리시(on-policy) 궤적을 대량으로 만들 수 있다는 점을 든다.

비용은 상상 구간에 몰린다. RTX 4090에서 세 네트워크를 한 번씩 갱신하는 데 543ms가 걸리고, 그중 액터-크리틱 갱신이 340ms로 약 63%다. 상상 한 스텝은 20.4ms이고 다음 관측 예측이 12.7ms로 약 62%를 차지한다. 디노이징 한 단계가 4.2ms이며 상상 스텝마다 $n$번 반복되므로, $n$을 늘리면 가장 비싼 구간이 선형으로 늘어난다. 게임 하나를 시드 하나로 학습하는 실행마다 VRAM 약 12GB와 약 2.9일이 들었다.

## Atari 26개 게임: 평균은 앞서고 IQM은 STORM과 비슷하다

Atari 100k는 게임마다 환경 행동을 10만 번으로 제한하는 벤치마크로, 사람의 플레이 약 2시간에 해당한다. DIAMOND는 26개 게임을 각각 5개 시드로 처음부터 학습했다. 아래 표는 월드 모델 안에서만 에이전트를 학습하는 방법들과의 비교이며, 게임별 점수는 강점과 약점이 드러나는 7개만 옮겼다. HNS는 무작위 정책이 0, 사람이 1이 되도록 맞춘 점수이고, IQM은 양 끝의 점수를 잘라 낸 사분위 평균(interquartile mean)이다.

| 항목 | SimPLe | TWM | IRIS | DreamerV3 | STORM | DIAMOND |
|---|---:|---:|---:|---:|---:|---:|
| 사람을 넘은 게임 수 | 1 | 8 | 10 | 9 | 10 | **11** |
| 평균 HNS | 0.332 | 0.956 | 1.046 | 1.097 | 1.266 | **1.459** |
| IQM HNS | 0.130 | 0.459 | 0.501 | 0.497 | **0.636** | **0.641** |
| Asterix | 1128.3 | 1116.6 | 853.6 | 932.0 | 1028.0 | **3698.5** |
| Breakout | 16.4 | 20.0 | 83.7 | 31.0 | 15.9 | **132.5** |
| RoadRunner | 5640.6 | 9109.0 | 9614.6 | 15565.0 | 17564.0 | **20673.2** |
| BankHeist | 34.2 | 466.7 | 53.1 | **649.0** | 641.2 | 19.7 |
| BattleZone | 4031.2 | 5068.0 | 13074.0 | 12250.0 | **13540.0** | 4702.0 |
| Frostbite | 236.9 | **1475.6** | 259.1 | 909.0 | 1316.0 | 274.1 |
| UpNDown | 3350.3 | **15981.7** | 3546.2 | 9234.0 | 7985.0 | 3856.3 |

평균 HNS는 STORM의 1.266보다 높은 1.459지만, IQM은 STORM 0.636, DIAMOND 0.641로 거의 같다. 논문도 IQM은 STORM과 대등하다고 적고 표에서 두 값을 모두 굵게 표시한다. 양 끝을 잘라 내면 차이가 거의 사라지므로, DIAMOND의 이득은 일부 고득점 게임에 치우쳐 있다고 해석할 수 있다. 저자들이 강점으로 꼽은 Asterix, Breakout, Road Runner는 작은 시각 요소가 중요한 게임이다. BankHeist, BattleZone, Frostbite, UpNDown에서는 점수가 가장 높은 비교 방법보다 크게 낮다.

시각 세부와 점수의 연결은 IRIS와의 비교에서 구체화된다. 저자들은 두 월드 모델을 전문가 정책으로 모은 같은 10만 프레임에 학습시켜 연속 프레임을 비교했다.

![IRIS와 DIAMOND가 Asterix, Breakout, Road Runner에서 상상한 연속 프레임 비교](/assets/img/posts/diffusion-for-world-modeling-visual-details-matt/figure5.png){: w="700" }
_그림 3. 왼쪽 IRIS의 흰 상자는 프레임 사이에서 어긋난 부분이다. 위에서부터 Asterix, Breakout, Road Runner이며, 적과 보상의 뒤바뀜처럼 몇 픽셀의 차이가 에이전트에게는 반대 신호가 될 수 있다. (논문 Figure 5)_

IRIS의 Asterix 궤적에서는 적이 보상으로 바뀌었다가 다시 적으로 돌아온다. Breakout에서는 벽돌과 점수가, Road Runner에서는 도로 위의 보상이 프레임마다 다르게 그려진다. 에이전트는 적을 피하고 보상을 쫓아야 하므로, 이런 불일치가 있으면 최적 정책을 배우기 어려워질 수 있다. 제시된 DIAMOND 궤적에는 이런 불일치가 없고, Breakout에서 빨간 벽돌을 깰 때 점수판에 +7이 반영되는 것까지 재현된다. 저자들은 두 방법의 에이전트 구성이 비슷하므로 점수 차이가 월드 모델에서 왔을 가능성이 높다고 본다. 월드 모델만 바꾸고 나머지를 고정한 통제 실험은 아니므로, 이 연결은 추정으로 읽는 편이 맞다.

계산을 더 써서 얻은 결과도 아니다. 두 모델은 같은 $64 \times 64$ 해상도로 생성하며, 프레임당 NFE는 DIAMOND가 3회, IRIS가 16회다.

| 항목 | IRIS | DreamerV3 | DIAMOND |
|---|---:|---:|---:|
| 파라미터 수 | 30M | 18M | **13M** |
| 학습 일수 | 4.1 | **<1** | 2.9 |
| 평균 HNS | 1.046 | 1.097 | **1.459** |

학습 시간은 IRIS보다 짧지만 DreamerV3보다는 길다. 논문이 평균 HNS를 최고 기록이라고 부르는 범위도 월드 모델 안에서만 학습하는 에이전트로 한정된다. 트리 탐색을 쓰는 EfficientZero는 평균 HNS 1.943과 IQM 1.047, 주기적 네트워크 초기화를 쓰는 모델 프리 방법 BBF는 평균 2.247과 IQM 1.139로 DIAMOND보다 높다. 논문은 이 기법들이 자신들의 접근과 직교해 직접 비교하기 어렵다고 보고, 월드 모델과의 결합을 후속 과제로 남긴다.

## CS:GO Dust II를 10Hz로 생성하는 381M 모델

3D 환경 실험에서는 강화학습 없이 월드 모델만 정적 데이터로 학습했다. 데이터는 Dust II 맵의 온라인 플레이를 16Hz로 기록한 550만 프레임(95시간)이며, 50만 프레임을 테스트용으로 떼고 500만 프레임(87시간)을 학습에 썼다.

동역학 모델은 계산을 줄이려고 해상도를 $280 \times 150$에서 $56 \times 30$으로 낮춰 돌리고, 작은 두 번째 확산 모델이 원래 해상도로 업샘플링한다. U-Net 채널을 키워 확산 모델의 파라미터는 Atari용 4M에서 381M으로 늘었고, 이 가운데 51M이 업샘플러다. 동역학 모델은 디노이징 3단계를 유지하고, 업샘플러만 확률적 샘플링과 10단계를 써서 화질을 높인다. 디노이징 예산을 동역학이 아니라 화질 쪽에 더 배분한 구성으로 볼 수 있다. 학습에는 RTX 4090 한 장으로 12일이 걸렸고, RTX 3090에서 10Hz로 실행된다.

![사람이 키보드와 마우스로 조작한 CS:GO 확산 월드 모델의 생성 화면](/assets/img/posts/diffusion-for-world-modeling-visual-details-matt/figure6.jpg){: w="700" }
_그림 4. 게임 엔진 없이 확산 월드 모델이 생성한 Dust II 화면이다. 사람이 키보드와 마우스로 조작하는 동안 캡처했다. (논문 Figure 6)_

수백 스텝 동안 안정적인 궤적을 만들지만 실패 양상도 뚜렷하다. 학습 데이터에 드문 구역에서는 분포를 벗어나기 쉽고, 벽에 가까이 붙거나 시야가 막히면 현재 상태를 잊고 다른 무기나 다른 구역을 만들어 낸다. 공중에서 다시 뛰는 입력이 무시된다는 규칙도 배우지 못해 연속 점프가 가능해진다. 이 381M 모델의 정량 평가는 후속 과제로 남아 있다.

정량 비교는 부록의 별도 초기 실험에 있다. CS:GO 15만 프레임(2.6시간)과 고속도로 주행 3.6시간으로 각각 학습하고, $L = 6$개의 실제 프레임과 실제 행동열을 조건으로 16프레임짜리 영상 1024개를 생성해 비교했다. FID는 개별 프레임의 품질, FVD는 시간 축을 포함한 영상 품질, LPIPS는 실제 프레임과의 지각적 거리이며 모두 낮을수록 좋다.

| 방법 | CS:GO FID | CS:GO FVD | CS:GO LPIPS | 주행 FID | 주행 FVD | 주행 LPIPS | 생성 속도(Hz) | 파라미터 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DreamerV3 | 106.8 | 509.1 | 0.173 | 167.5 | 733.7 | 0.160 | **266.7** | 181M |
| IRIS (K = 16) | 24.5 | 110.1 | 0.129 | 51.4 | 368.7 | 0.188 | 4.2 | 123M |
| IRIS (K = 64) | 22.8 | 85.7 | 0.116 | 44.3 | 276.9 | 0.148 | 1.5 | 111M |
| DIAMOND 프레임 스태킹 | **9.6** | **34.8** | **0.107** | **16.7** | **80.3** | **0.058** | 7.4 | 122M |
| DIAMOND 교차 어텐션 | 11.6 | 81.4 | 0.125 | 35.2 | 299.9 | 0.119 | 2.5 | 184M |

프레임 스태킹(frame stacking) 구조는 여섯 품질 지표에서 모두 가장 좋다. 교차 어텐션(cross-attention) 구조는 CS:GO LPIPS(0.125 대 0.116)와 주행 FVD(299.9 대 276.9)에서 IRIS (K = 64)보다 나쁘므로, 확산 모델이면 어떤 구조든 앞선다고 읽을 수는 없다. 여기서 프레임 스태킹 모델은 디노이징 20단계를 썼다. Atari의 3단계 예산에서 얻은 화질 비교가 아니라는 뜻이다. DreamerV3는 화질 지표가 대체로 가장 나쁜 대신 생성 속도가 266.7Hz로 가장 빠르다.

![3D U-Net, 프레임 스태킹, 교차 어텐션의 조건 입력 방식 비교](/assets/img/posts/diffusion-for-world-modeling-visual-details-matt/figure9.png){: w="800" }
_그림 5. 가운데 프레임 스태킹은 과거 프레임을 노이즈 프레임에 직접 이어 붙이고, 오른쪽 교차 어텐션은 별도 이력 인코더의 활성값을 참조한다. 왼쪽 3D U-Net은 프레임 묶음을 동시에 디노이징하는 영상 생성 구조로, 대조를 위해 함께 그려졌다. (논문 Figure 9)_

더 단순한 구조가 앞선 이유로 저자들은 과거 프레임을 입력에 직접 넣는 귀납 편향이 자기회귀 생성에 맞았을 가능성을 든다. 검증된 원인은 아니고 저자들의 추정이다.

## 프레임 몇 장의 기억과 오프라인 데이터가 남긴 한계

저자들이 밝힌 한계는 세 가지다.

- 주된 평가가 이산 행동 환경에 집중돼 있어 연속 제어에서의 성능은 확인되지 않았다.
- 프레임 스태킹은 최소한의 기억 장치다. Atari 설정의 확산 모델은 과거 4프레임만 보므로, 그보다 오래전에 화면에서 사라진 정보는 조건에 남지 않는다. CS:GO에서 벽을 본 뒤 상태를 잊는 현상은 이 제약과 이어지며, 저자들은 모델과 데이터를 키워도 기억 문제는 예외로 남을 것으로 본다. 환경 시간 축의 자기회귀 트랜스포머를 대안으로 제시한다.
- 보상과 종료 예측은 확산 모델에 통합하지 않았다. 확산 모델에서 표현을 뽑아 목적함수를 합치는 일이 간단하지 않기 때문이다.

정적 데이터로 학습한 모델에는 인과 혼동도 보인다. 주행 모델에 감속 행동을 계속 넣으면 앞차와의 거리가 오히려 줄어든다. 모델이 감속을 자기 차의 제어가 아니라 전방 교통 전체가 멈추는 상황과 연결해 학습했기 때문이다. CS:GO에서도 시연에 거의 없는 행동열을 넣으면 몇 프레임 뒤부터 불안정해진다. 저자들은 이를 오프라인 데이터 학습의 증상으로 본다. Atari 실험처럼 에이전트가 새 데이터를 계속 모아 월드 모델을 갱신하는 설정과는 조건이 다르므로, 정적 영상으로 학습한 모델을 정책 학습에 쓰려면 화질 지표와 별도로 행동에 대한 반응이 맞는지 확인해야 한다.

이 결과를 다른 환경에 적용할 때 먼저 볼 것은 두 가지다. 정책을 바꾸는 정보가 작은 픽셀 영역에 있는지, 그리고 그 정보가 조건으로 넣는 프레임 수 안에 들어오는지다. 앞의 조건이 맞으면 이미지 공간에서 생성하는 이점을 기대할 수 있지만, 뒤의 조건이 어긋나면 디노이징 품질을 높여도 필요한 정보가 입력에 없다.
