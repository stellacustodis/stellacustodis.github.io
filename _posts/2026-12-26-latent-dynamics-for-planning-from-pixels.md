---
title: "Learning Latent Dynamics for Planning from Pixels"
seo_title: "PlaNet 논문 리뷰: 픽셀에서 배운 잠재 동역학으로 계획"
date: 2026-12-26 09:00:00 +0900
permalink: /posts/latent-dynamics-for-planning-from-pixels/
categories:
  - AI
  - Paper Review
tags: [paper-review, reinforcement-learning, world-model, state-space-model, planning]
description: "이미지로 학습한 잠재 동역학 모델 안에서 CEM으로 행동을 계획하는 PlaNet을 정리한다. RSSM의 결정적·확률적 경로, 변분 하한과 latent overshooting, 모델 프리 알고리즘과의 비교를 다룬다."
related: [mastering-atari-with-discrete-world-models, mastering-diverse-control-tasks-through-world-mo, td-mpc2-scalable-robust-world-models-for-continu, auto-encoding-variational-bayes]
paper:
  authors: "Danijar Hafner, Timothy Lillicrap, Ian Fischer, Ruben Villegas, David Ha, Honglak Lee, James Davidson"
  venue: "ICML 2019"
  presentation: "Oral"
  institutions: ["Google Research", "University of Toronto", "DeepMind", "University of Michigan"]
  notable_authors: ["Timothy Lillicrap", "Honglak Lee"]
  code: "https://danijar.com/planet"
---

PlaNet(Deep Planning Network)은 카메라 이미지로 환경의 동역학을 학습하고, 그 모델의 잠재 공간(latent space)에서 행동열을 탐색해 제어하는 모델 기반(model-based) 에이전트다. 정책망이나 가치망을 두지 않으며, 매 시점 계획을 새로 세워 행동을 정한다. 논문은 결정적 경로와 확률적 경로를 함께 둔 순환 상태공간 모델(recurrent state-space model, RSSM)과, 다단계 예측을 잠재 공간에서 학습시키는 목적함수 latent overshooting을 제안한다. 이 가운데 최종 에이전트의 성능을 떠받치는 것은 RSSM이며, latent overshooting은 RSSM을 쓰는 최종 에이전트에는 필요하지 않았다.

## 이미지로 배운 동역학을 계획에 쓰기 어려웠던 이유

동역학을 아는 환경에서는 계획(planning)이 잘 작동한다. 동역학을 모르면 상호작용 데이터로 모델을 먼저 배워야 하는데, 논문은 여기서 생기는 어려움으로 네 가지를 든다. 모델 자체의 부정확성, 다단계 예측에서 쌓이는 오차, 여러 가능한 미래를 표현하지 못하는 문제, 학습 분포 밖에서의 과신이다.

선행 연구는 두 방향에서 제약이 있었다. 저차원 환경의 동역학 학습은 대체로 환경의 내부 상태와 보상 함수에 접근할 수 있다고 가정한다. 이미지를 잠재 공간에 임베딩하는 E2C와 RCE는 지역 선형(local-linear) 전이를 배우고 LQR로 행동을 계획하는데, 카트폴 균형 잡기나 2링크 팔 제어를 넘어 확장하기 어려웠다. PlaNet은 이 모델들의 마르코프 가정을 풀어 부분 관측 환경에 적용하고, 접촉 동역학·희소 보상·더 긴 계획 구간이 있는 과제를 다룬다.

문제 설정은 부분 관측 마르코프 결정 과정(POMDP)이다. 시점 $t$의 은닉 상태를 $s_t$, 이미지 관측을 $o_t$, 연속 행동 벡터를 $a_t$, 스칼라 보상을 $r_t$로 둔다. 이미지 한 장으로는 환경의 전체 상태를 알 수 없으므로, 정책은 이력 전체에 조건화된 $p(a_t \mid o_{\le t}, a_{<t})$이고 목표는 보상 합의 기댓값을 최대화하는 것이다.

모델은 네 부분으로 나뉜다.

| 구성 요소 | 표기 | 역할 |
|---|---|---|
| 전이 모델 | $p(s_t \mid s_{t-1}, a_{t-1})$ | 행동에 따른 다음 잠재 상태의 분포 |
| 관측 모델 | $p(o_t \mid s_t)$ | 학습 신호 제공. 계획에는 쓰지 않음 |
| 보상 모델 | $p(r_t \mid s_t)$ | 후보 행동열의 점수 계산 |
| 인코더 | $q(s_t \mid o_{\le t}, a_{<t})$ | 이력에서 현재 상태의 근사 믿음을 추론 |

## 디코더를 부르지 않고 행동열을 고르는 CEM 계획

보상이 잠재 상태의 함수로 모델링되어 있으므로, 후보 행동열을 평가할 때 이미지를 생성할 필요가 없다. 전이 모델로 잠재 상태를 전개하고 보상 모델의 평균을 더하면 점수가 나온다. 매 시점 수천 개의 행동열을 평가해야 하는 온라인 계획에서 이 구조가 계산량을 낮춘다.

탐색에는 교차 엔트로피 방법(cross entropy method, CEM)을 쓴다. 논문은 이 알고리즘이 견고하고, 실제 동역학을 주었을 때 고려한 모든 과제를 풀었다는 점을 선택 이유로 든다. CEM은 길이 $H$의 계획 구간에 대해 시점별 대각 가우시안 $\mathrm{Normal}(\mu_{t:t+H}, \sigma^2_{t:t+H}\mathbb{I})$를 유지하면서, 후보 $J$개를 뽑고 상위 $K$개로 분포를 다시 맞추는 과정을 $I$회 반복한다. 논문 본문의 설명을 RSSM의 상태 표기(식 (4))에 맞춰 풀어쓰면 다음과 같다.

```text
입력: 이력에서 계산한 h_t, 상태 믿음 q(s_t | h_t, o_t), 전이·보상 모델
μ, σ² ← 0, 1                          # 계획 구간의 시점별 대각 가우시안

I회 반복:
    for j = 1..J:
        A_j ~ Normal(μ, σ² I)         # 계획 구간 전체의 행동열 하나
        h ← h_t,  s ~ q(s_t | h_t, o_t)
        G_j ← 0
        for a in A_j:
            h ← f(h, s, a)
            s ~ p(s | h)
            G_j ← G_j + (p(r | h, s)의 평균)
    μ, σ² ← G_j가 큰 상위 K개 행동열로 다시 적합

return μ의 현재 시점 값 μ_t
```

후보 평가와 초기화에는 세 가지 규칙이 있다.

- **후보당 궤적은 하나만 샘플링한다.** 전이가 확률적이므로 점수에 샘플링 잡음이 섞이지만, 논문은 집단 기반 최적화에서는 이것으로 충분했다고 보고한다. 남는 계산량은 서로 다른 행동열을 더 많이 평가하는 데 쓴다.
- **보상은 샘플이 아니라 예측 평균을 더한다.**
- **다음 관측을 받으면 믿음을 평균 0, 분산 1로 되돌린다.** 이전 계획을 초깃값으로 재사용하지 않는 이유는 지역 최적해를 피하기 위해서다.

계획 결과에서는 첫 행동만 실행하고 다음 시점에 다시 계획한다. 이것이 모델 예측 제어(model-predictive control, MPC)이며, 새 관측이 들어올 때마다 계획을 고칠 수 있다.

### 부분 학습된 모델로 데이터를 모으는 순서

초기 무작위 데이터만으로는 환경의 모든 영역을 보지 못할 수 있으므로 학습과 수집을 번갈아 한다. 무작위 행동으로 모은 $S$개 시드 에피소드에서 시작해, $C$번 파라미터를 갱신할 때마다 현재 모델로 계획한 에피소드 하나를 데이터셋에 추가한다. 수집할 때는 행동에 작은 가우시안 탐색 잡음을 더한다.

각 행동은 $R$번 반복한다(action repeat). 계획 구간을 줄이고 모델에 더 분명한 학습 신호를 주기 위한 장치다. 이때 $R$번 동안의 보상은 합산하고 관측은 마지막 것만 저장한다. Algorithm 1의 수집 루프는 $t=1$부터 $\lceil T/R \rceil$까지 돌므로, 행동을 고르는 횟수도 반복한 만큼 줄어든다.

Algorithm 1의 표기를 코드로 옮길 때는 인덱스 두 곳을 확인해야 한다.

- 학습 청크는 $t=k$부터 $L+k$까지로 적혀 있다. 양 끝을 포함해 읽으면 $L+1$개 시점이 되므로, 청크 길이 $L$과 맞추려면 한쪽 끝을 제외해야 한다.
- 수집 루프에서 $r_t$는 $a_t$를 실행한 뒤 받은 보상이다. 반면 보상 모델은 $p(r_t \mid s_t)$이고 $s_t$는 $a_{t-1}$까지만 반영한다. 두 표기를 그대로 합치면 보상이 자신을 만든 행동을 보지 못하므로, 보상과 상태의 시점을 어떻게 맞출지 구현에서 정해야 한다.

## 재구성 항과 KL 항이 잠재 상태에 요구하는 것

전이 모델은 피드포워드 신경망이 평균과 분산을 내는 가우시안이다. 관측 모델은 디컨볼루션 신경망이 평균을 내고 공분산이 단위행렬인 가우시안, 보상 모델은 분산이 1인 스칼라 가우시안이다. 모델이 비선형이라 상태의 사후분포를 직접 계산할 수 없으므로 인코더 $q$로 근사한다. 인코더는 $\prod_t q(s_t \mid s_{t-1}, a_{t-1}, o_t)$로 분해되며, 각 인수는 합성곱 신경망과 피드포워드 신경망이 평균과 분산을 내는 대각 가우시안이다. 미래 관측까지 쓰는 스무딩 사후분포도 학습에는 가능하지만, 계획 시점에는 과거만 볼 수 있으므로 필터링 사후분포를 택했다.

학습 목표는 행동이 주어졌을 때 관측의 로그 가능도다. 적분을 직접 계산할 수 없어 하한을 최대화한다.

$$
\begin{aligned}
\ln p(o_{1:T} \mid a_{1:T}) &\triangleq \ln \int \prod_t p(s_t \mid s_{t-1}, a_{t-1})\, p(o_t \mid s_t)\, ds_{1:T} \\
&\ge \sum_{t=1}^T \Big( \underbrace{\mathrm{E}_{q(s_t \mid o_{\le t}, a_{<t})}[\ln p(o_t \mid s_t)]}_{\text{reconstruction}} \\
&\quad - \underbrace{\mathrm{E}_{q(s_{t-1} \mid o_{\le t-1}, a_{<t-1})}\big[\mathrm{KL}[q(s_t \mid o_{\le t}, a_{<t}) \parallel p(s_t \mid s_{t-1}, a_{t-1})]\big]}_{\text{complexity}} \Big)
\end{aligned}
\tag{3}
$$

식 (3)을 전개하면 두 항이 나오는 경로가 보인다. 각 시점의 근사 사후분포를 $q(s_t \mid o_{\le t}, a_{<t})$로 적고, 그 곱을 적분 안에서 곱하고 나눈다.

$$
\begin{aligned}
\ln p(o_{1:T} \mid a_{1:T}) &= \ln \mathrm{E}_{q}\left[\prod_t \frac{p(s_t \mid s_{t-1}, a_{t-1})\, p(o_t \mid s_t)}{q(s_t \mid o_{\le t}, a_{<t})}\right] \\
&\ge \mathrm{E}_{q}\left[\sum_t \Big( \ln p(o_t \mid s_t) + \ln p(s_t \mid s_{t-1}, a_{t-1}) - \ln q(s_t \mid o_{\le t}, a_{<t}) \Big)\right]
\end{aligned}
$$

두 번째 줄은 로그가 오목하다는 사실(Jensen 부등식)에서 나온다. 첫 항이 재구성 항이고, 뒤의 두 항을 $s_t$에 대해 묶으면 KL 항이 된다. 여기서 버린 양은 $q$와 참 사후분포 사이의 KL이므로, 인코더가 부정확할수록 하한이 느슨해진다.

재구성 항은 $s_t$가 관측을 설명할 정보를 담게 한다. 식 (3)에서 이 항을 빼면 $q$를 전이 분포에 그대로 맞추는 것만으로 KL이 0이 되어, 잠재 상태가 관측을 무시해도 손실이 커지지 않는다. KL 항은 관측을 본 사후분포와 관측 없이 예측한 사전분포를 가깝게 한다. 계획할 때는 미래 관측이 없어 전이 모델만으로 상태를 전개하므로, 전이 모델을 사후분포 쪽으로 학습시키는 이 항이 계획의 정확도와 직접 연결된다. 보상 손실은 관측 항과 같은 형태로 추가된다.

바깥 기댓값은 재매개변수화(reparameterization)한 샘플 하나로 추정한다. 샘플링을 거쳐도 인코더까지 기울기가 흐르므로 경사 기반 최적화가 가능하다.

> 식 (3)은 최대화할 하한이고 Algorithm 1은 $\theta \leftarrow \theta - \alpha \nabla_\theta \mathcal{L}(\theta)$로 최소화하므로, 손실은 식 (3)의 부호를 뒤집은 값이어야 한다. 또한 단위 분산 가우시안의 로그 가능도는 상수를 빼면 제곱 오차 형태인데, 식대로라면 픽셀 축으로 합산한다. 픽셀 평균으로 바꾸면 재구성 항만 작아져 KL 항과의 상대 가중치가 달라진다.
{: .prompt-warning }

이 절에 쓰인 식의 유도는 [월드 모델과 상상 속 학습: RSSM과 λ-수익](/posts/math-rl-world-models/)에서 다룬다.

## 결정적 경로와 확률적 경로로 나눈 RSSM 상태

전이가 모두 확률적인 상태공간 모델(SSM)은 여러 시점에 걸쳐 정보를 기억하기 어렵다. 이론적으로는 일부 상태 성분의 분산을 0으로 학습해 기억 장치로 쓸 수 있지만, 최적화가 그 해를 찾지 못할 수 있다. 반대로 순수 결정적 RNN은 여러 미래를 표현하지 못하고, 플래너가 모델의 부정확한 부분을 악용하기 쉽다.

![결정적 RNN, 확률적 SSM, RSSM의 잠재 동역학 구조 비교](/assets/img/posts/latent-dynamics-for-planning-from-pixels/figure2.png){: w="700" }
_그림 1. 세 가지 잠재 동역학 구조(논문 Figure 2). 원은 확률 변수, 사각형은 결정적 변수이며 실선은 생성 과정, 점선은 추론 모델이다. RSSM은 두 종류의 변수를 한 상태 안에 함께 둔다._

RSSM은 상태를 결정적 부분 $h_t$와 확률적 부분 $s_t$로 나눈다.

$$
\begin{aligned}
\text{Deterministic state model:} \quad & h_t = f(h_{t-1}, s_{t-1}, a_{t-1}) \\
\text{Stochastic state model:} \quad & s_t \sim p(s_t \mid h_t) \\
\text{Observation model:} \quad & o_t \sim p(o_t \mid h_t, s_t) \\
\text{Reward model:} \quad & r_t \sim p(r_t \mid h_t, s_t)
\end{aligned}
\tag{4}
$$

$f$는 RNN이다. $h_t$가 이전의 모든 상태를 결정적으로 누적하므로, 샘플링 잡음을 매번 통과하지 않고도 과거 정보를 전달한다. $s_t$는 $h_t$가 주어졌을 때의 불확실성을 맡는다.

인코더도 $q(s_t \mid h_t, o_t)$로 바뀐다. 식 (4)를 식 (3)의 구조에 대입하고 보상 항을 더하면, 최대화할 목적함수는 다음 형태가 된다.

$$
\mathrm{E}_{q}\left[\sum_{t=1}^{T} \Big( \ln p(o_t \mid h_t, s_t) + \ln p(r_t \mid h_t, s_t) - \mathrm{KL}[q(s_t \mid h_t, o_t) \parallel p(s_t \mid h_t)] \Big)\right]
$$

KL의 두 분포가 같은 $h_t$를 공유하므로, 둘의 차이는 현재 관측 $o_t$를 보았는지에서만 생긴다.

구현에서 지켜야 할 제약은 관측 정보가 인코더의 샘플링 단계를 거쳐야 한다는 것이다. $f$의 입력은 $h_{t-1}, s_{t-1}, a_{t-1}$이고 $o_t$는 없다. $o_t$의 특징을 RNN 입력에 직접 넣으면 $h_t$를 통해 디코더로 가는 결정적 지름길이 생긴다. 그러면 $s_t$를 쓰지 않고도 재구성할 수 있고, KL 항은 그 경로로 흐른 정보에 비용을 매기지 못한다.

## Latent overshooting: 픽셀을 만들지 않는 다단계 KL

식 (3)에서 전이 모델의 확률적 경로는 한 단계 예측의 KL로만 학습된다. 기울기는 $p(s_t \mid s_{t-1}, a_{t-1})$를 지나 곧바로 $q(s_{t-1})$로 흐르며, 전이를 여러 번 이어 붙인 사슬은 통과하지 않는다. 한 단계 예측이 완벽하면 다단계 예측도 완벽하므로 문제가 없다. 그러나 용량과 분포족이 제한된 모델에서는 한 단계 예측에 수렴한 모델과 다단계 예측에 가장 좋은 모델이 일반적으로 일치하지 않는다.

거리 $d$의 다단계 예측은 전이 모델을 반복 적용하고 중간 상태를 적분해 정의한다. 아래 식들은 표기를 줄이려고 행동 조건을 생략했으며, $s_t$의 분포는 모두 $a_{<t}$에 조건화된다.

$$
\begin{aligned}
p(s_t \mid s_{t-d}) &\triangleq \int \prod_{\tau=t-d+1}^{t} p(s_\tau \mid s_{\tau-1})\, ds_{t-d+1:t-1} \\
&= \mathrm{E}_{p(s_{t-1} \mid s_{t-d})}[p(s_t \mid s_{t-1})]
\end{aligned}
\tag{5}
$$

이 분포를 전이로 쓰는 모델 $p_d$의 하한은 다음과 같다.

$$
\begin{aligned}
\ln p_d(o_{1:T}) &\triangleq \ln \int \prod_{t=1}^T p(s_t \mid s_{t-d})\, p(o_t \mid s_t)\, ds_{1:T} \\
&\ge \sum_{t=1}^T \Big( \underbrace{\mathrm{E}_{q(s_t \mid o_{\le t})}[\ln p(o_t \mid s_t)]}_{\text{reconstruction}} \\
&\quad - \underbrace{\mathrm{E}_{p(s_{t-1} \mid s_{t-d})\, q(s_{t-d} \mid o_{\le t-d})}\big[\mathrm{KL}[q(s_t \mid o_{\le t}) \parallel p(s_t \mid s_{t-1})]\big]}_{\text{multi-step prediction}} \Big)
\end{aligned}
\tag{6}
$$

식 (3)과 같은 방식으로 전개하면 $\ln p(s_t \mid s_{t-d})$가 남는데, 여기에는 식 (5)의 기댓값이 로그 안에 들어 있다. Jensen 부등식을 한 번 더 적용해 $\ln \mathrm{E}_{p(s_{t-1} \mid s_{t-d})}[p(s_t \mid s_{t-1})] \ge \mathrm{E}_{p(s_{t-1} \mid s_{t-d})}[\ln p(s_t \mid s_{t-1})]$로 바꾸면 식 (6)의 KL 항이 된다. 이 두 번째 근사 덕분에 다단계 분포의 밀도를 구할 필요가 없다. $s_{t-d}$에서 전이 모델로 $s_{t-1}$까지 샘플링한 뒤, 마지막 한 단계의 분포만 사후분포와 비교하면 된다. $d=1$이면 중간 상태가 없어 식 (3)의 형태로 돌아간다.

계획에는 한 거리만이 아니라 계획 구간까지의 모든 거리에서 정확한 예측이 필요하다. Latent overshooting은 $1 \le d \le D$의 하한을 평균한다.

$$
\begin{aligned}
\frac{1}{D}\sum_{d=1}^{D} \ln p_d(o_{1:T}) \ge \sum_{t=1}^{T} \Big( &\underbrace{\mathrm{E}_{q(s_t \mid o_{\le t})}[\ln p(o_t \mid s_t)]}_{\text{reconstruction}} \\
&- \underbrace{\frac{1}{D}\sum_{d=1}^{D} \beta_d\, \mathrm{E}_{p(s_{t-1} \mid s_{t-d})\, q(s_{t-d} \mid o_{\le t-d})}\big[\mathrm{KL}[q(s_t \mid o_{\le t}) \parallel p(s_t \mid s_{t-1})]\big]}_{\text{latent overshooting}} \Big)
\end{aligned}
\tag{7}
$$

$\beta_d$는 β-VAE처럼 KL에 붙인 가중치로, 장기 예측과 단기 예측 중 어디에 비중을 둘지 조절하는 데 쓸 수 있다. 논문은 단순화를 위해 $d>1$의 가중치 $\beta_{>1}$을 모두 같은 값으로 두었다. 재구성 항은 $d$에 의존하지 않으므로 거리마다 이미지를 다시 디코딩하지 않는다. 다단계 예측을 모두 디코딩하는 observation overshooting은 이미지 도메인에서 대체로 비용이 너무 크다. 식 (7)에서 $D$와 함께 늘어나는 것은 잠재 공간의 전이와 KL 계산이다.

![표준 변분 하한, observation overshooting, latent overshooting의 전개 방식 비교](/assets/img/posts/latent-dynamics-for-planning-from-pixels/figure3.png){: w="700" }
_그림 2. 세 가지 전개 방식(논문 Figure 3). 상태의 첨자 $i \mid j$는 시점 $j$까지의 관측에 조건화된 시점 $i$의 상태를 뜻한다. (b)는 다단계 예측을 이미지로 디코딩해 손실을 걸고, (c)는 같은 예측을 잠재 공간의 사후분포에 맞춘다._

구현에서는 $d>1$인 항의 사후분포에 기울기 정지(stop gradient)를 건다. 다단계 예측은 관측을 본 사후분포 쪽으로 학습되고, 사후분포가 정보가 적은 다단계 예측 쪽으로 끌려가는 방향은 막힌다. 경계도 정해야 한다. $t<d$이면 $s_{t-d}$가 고정된 초기 상태 $s_0$보다 앞의 시점을 가리키므로, 이 항들을 제외하거나 전개 길이를 자르는 규칙이 필요하다.

$p_d$의 하한이 원래 모델의 하한이기도 한지에 대해, 논문은 데이터 처리 부등식(data processing inequality)에 근거한 추측(conjecture)으로 제시한다. 잠재 상태열이 마르코프이면 $d \ge 1$에서 $I(s_t; s_{t-d}) \le I(s_t; s_{t-1})$이고, 여기서 $\mathrm{E}[\ln p_d(o_{1:T})] \le \mathrm{E}[\ln p(o_{1:T})]$가 따른다는 논리다. 이 관계는 데이터셋에 대한 기댓값에서 말하는 것이며, 개별 시퀀스마다 성립한다는 주장은 아니다.

논문은 여러 동역학 모델이 이 목적함수로 이득을 보았지만, RSSM을 쓰는 최종 에이전트에는 필요하지 않다고 밝힌다. Algorithm 1의 학습 손실도 식 (7)이 아니라 식 (3)이다. 따라서 PlaNet을 구현하는 출발점은 RSSM과 표준 변분 하한이고, latent overshooting은 다른 잠재 시퀀스 모델에도 붙일 수 있는 정규화 항에 가깝다.

## 1,000 에피소드의 PlaNet과 100,000 에피소드의 D4PG

평가는 DeepMind control suite의 여섯 과제에서 이루어졌고, 관측은 64×64×3 픽셀의 3인칭 카메라 이미지뿐이다. 과제마다 어려운 지점이 다르다. 카트폴은 카트가 화면 밖으로 나갈 수 있어 위치를 기억해야 하고, reacher와 cup은 보상이 희소하다. finger는 물체와의 접촉, cheetah는 더 큰 상태·행동 공간, walker는 예측하기 어려운 지면 충돌을 포함한다. 행동 반복 횟수를 제외한 하이퍼파라미터는 모든 과제에서 같다.

아래 표는 시드 5개와 궤적 10개에 대한 최종 성능의 평균이다. A3C와 D4PG의 값은 Tassa et al. (2018)이 보고한 결과다.

| 방법 | 입력 | 에피소드 | Cartpole Swing Up | Reacher Easy | Cheetah Run | Finger Spin | Cup Catch | Walker Walk |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A3C | 고유감각 상태 | 100,000 | 558 | 285 | 214 | 129 | 105 | 311 |
| D4PG | 픽셀 | 100,000 | 862 | 967 | 524 | 985 | 980 | 968 |
| PlaNet | 픽셀 | 1,000 | 821 | 832 | 662 | 700 | 930 | 951 |
| CEM + 실제 시뮬레이터 | 시뮬레이터 상태 | 0 | 850 | 964 | 656 | 825 | 993 | 994 |
| D4PG 대비 데이터 효율 배수 | – | – | 250 | 40 | 500+ | 300 | 100 | 90 |

A3C는 이미지가 아닌 고유감각(proprioceptive) 상태를 입력으로 받았다. 논문은 PlaNet이 100 에피소드 안에 모든 과제에서 A3C를 넘었다고 보고하는데, 그림 3의 중앙값 곡선은 cartpole과 reacher에서 100 에피소드를 조금 지난 지점에 A3C 선과 교차한다. D4PG와는 500 에피소드 이후 finger를 제외하면 비슷한 성능이라고 논문은 정리한다. cheetah에서는 524 대 662로 PlaNet이 26% 높고, finger에서는 985 대 700으로 D4PG가 높다. reacher도 967 대 832로 차이가 남아 있어, 최종 성능의 우열은 과제에 따라 갈린다.

마지막 행의 배수는 D4PG가 PlaNet의 최종 성능에 도달하는 데 필요한 에피소드 수를 학습 곡선에서 추정한 값이다. 논문은 평균 200배 적은 환경 상호작용을 내세우지만, 과제별 추정치는 reacher의 40에서 cheetah의 500+까지 벌어진다. 평균값을 특정 과제의 기대치로 쓰기는 어렵다.

실제 시뮬레이터로 계획한 CEM은 $H=12$, $I=10$, $J=1000$, $K=100$ 설정이며, 논문은 이를 성능의 추정 상한으로 둔다. 다만 cheetah에서는 PlaNet이 662로 656을 넘고, finger에서는 D4PG가 985로 825를 넘는다. 따라서 이 값은 과제의 최대 성능보다는 유한한 구간을 이 설정으로 탐색했을 때의 기준선으로 해석할 수 있다. 계획 구간 너머의 보상 합을 가치 함수로 근사하자는 저자들의 후속 방향도 이 제약과 맞닿아 있다.

학습은 Nvidia V100 GPU 한 장에서 과제에 따라 10~20시간 걸렸고, 논문은 계산 시간이 비교한 모델 프리 알고리즘과 비슷하거나 더 적다고 정리한다. 비용이 놓이는 위치는 다르다. 정책망에 답을 저장하지 않으므로, 학습이 끝난 뒤에도 행동 하나를 고를 때마다 길이 $H$의 후보 $J$개를 $I$회 전개해야 한다. 환경 상호작용을 줄이는 대신 실행 시점의 계산이 늘어나는 구조다.

## 확률적 경로를 빼면 학습되지 않는 에이전트

동역학 모델을 바꾼 비교에서는 RSSM, 결정적 GRU, 확률적 SSM을 같은 에이전트에 넣었다. GRU 버전은 확률적 잠재 변수가 없어 latent overshooting을 쓰지 않는다. 논문은 두 경로가 여섯 과제 모두에서 중요했고, 그중 확률적 성분이 더 중요했다고 정리한다. 확률적 성분이 없는 에이전트는 학습하지 못했다.

![RSSM, SSM, GRU 동역학 모델과 모델 프리 알고리즘의 과제별 성능 곡선](/assets/img/posts/latent-dynamics-for-planning-from-pixels/figure4.png){: w="700" }
_그림 3. 수집한 에피소드 수에 따른 테스트 성능(논문 Figure 4). 선은 시드 5개와 궤적 10개의 중앙값, 음영은 5~95 백분위수다. 평균을 보고한 위 표와 집계 방식이 다르며, Reacher Easy의 A3C 기준선은 표의 285보다 낮은 위치에 그려져 있다._

원인에 대해 논문은 가능성 두 가지를 제시한다. 초기 상태가 부분적으로만 관측되어 에이전트 관점에서는 과제가 확률적일 수 있고, 잡음이 계획 목적함수에 안전 여유를 더해 행동열을 견고하게 만들 수 있다. 어느 쪽이 실제 원인인지 분리한 결과는 아니다.

에이전트 설계의 비교 대상은 데이터 수집과 탐색이다. 계획 대신 무작위 행동으로 데이터를 모으는 변형과, CEM으로 반복 개선하지 않고 행동열 1,000개 중 가장 좋은 것을 고르는 변형(random shooting)을 두었다.

![온라인 수집과 CEM 반복 개선을 각각 제거한 에이전트의 성능 곡선](/assets/img/posts/latent-dynamics-for-planning-from-pixels/figure5.png){: w="700" }
_그림 4. 데이터 수집 방식과 탐색 방식을 바꾼 비교(논문 Figure 5). 선과 음영의 의미는 그림 3과 같다. 모델 구조가 같아도 데이터를 모으는 정책과 플래너가 성능을 바꾼다._

논문은 온라인 수집이 모든 과제에서 도움이 되고 cartpole·finger·walker에서는 필수이며, CEM의 반복 개선도 모든 과제에서 성능을 높인다고 정리한다. 곡선에서 온라인 수집의 효과는 과제마다 크게 다르다. cartpole·finger·walker에서는 무작위 수집의 중앙값이 PlaNet에 크게 못 미치지만, reacher와 cup에서는 PlaNet과 비슷한 수준까지 올라간다. 따라서 PlaNet의 결과를 RSSM만의 효과로 읽을 수는 없으며, 모델을 재사용할 때는 수집 루프와 플래너도 함께 옮겨야 비교가 성립한다.

여섯 과제를 한 에이전트로 학습하는 실험도 있다. 행동 공간은 쓰지 않는 원소로 채워 크기를 맞추고, $C$번 갱신할 때마다 과제별로 에피소드를 하나씩 모은다. 과제 식별자를 주지 않아 이미지로 과제를 추론해야 한다. 이 에이전트는 모든 과제를 풀었지만 개별 학습보다 느렸다.

## 고정된 행동 반복과 픽셀 재구성에 남은 제약

저자들이 꼽은 후속 과제는 현재 설계가 고정해 둔 부분을 드러낸다. 행동 반복은 과제마다 따로 정하는 유일한 하이퍼파라미터이며, 저자들은 이를 계층적 모델 등으로 학습한 시간 추상화(temporal abstraction)로 대체하는 방향을 제안한다. 계획 구간이 $H$, 반복이 $R$이면 플래너가 내다보는 범위는 환경 시점으로 약 $H \times R$이다. $R$을 키우면 더 멀리 보지만 그동안 행동을 바꿀 수 없으므로, 이 값은 제어 해상도와 계획 범위를 함께 결정한다.

표현 학습은 픽셀 재구성에 의존한다. 저자들은 재구성 없는 표현 학습이 시각적 다양성이 더 큰 과제에 도움이 될 수 있다고 본다. 식 (3)의 관측 항은 보상과 관련이 있는지 구분하지 않고 모든 픽셀의 오차를 더하므로, 배경이 복잡해질수록 제어와 무관한 정보에도 잠재 상태의 용량을 쓰게 된다고 해석할 수 있다. 계산 효율을 위해서는 기울기 기반 계획이 후보로 제시된다.

실험 범위는 시뮬레이션 환경의 연속 제어 여섯 과제다. 논문은 학습한 동역학이 특정 과제에 묶이지 않아 전이에 유리할 수 있다는 점을 모델 기반 접근의 잠재적 장점으로 든다. 그러나 본문 실험이 보인 것은 여섯 과제를 함께 학습한 결과까지이며, 새로운 과제나 실제 로봇으로 옮겼을 때의 성능은 비교하지 않는다.
