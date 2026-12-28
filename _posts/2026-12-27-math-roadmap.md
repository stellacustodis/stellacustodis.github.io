---
title: "논문 리뷰를 읽기 위한 수학 로드맵"
date: 2026-12-27 09:00:00 +0900
categories:
  - AI
  - Math
tags: [math, learning-roadmap, probability, diffusion, optimization, geometry]
description: "논문 리뷰에 나오는 확률, 확산 모델, 최적화, 기하, 강화학습 수학을 37편으로 나누고 선행 관계와 논문별 읽는 순서를 정리한다."
permalink: /posts/math-roadmap/
math: true
---

논문을 읽다가 식 한 줄에서 막히는 이유는 대개 그 줄 하나가 아니다. DDPM의 손실은 가우시안의 조건부 분포와 KL 발산을 알아야 풀리고, Score SDE의 역방향 식은 Fokker-Planck 방정식을 거쳐야 나온다. 이 로드맵은 이곳의 논문 리뷰에 자주 나오는 수학을 37편으로 나누고, 무엇을 먼저 읽어야 하는지 정리한다.

미분, 행렬곱, 기초 확률은 안다고 가정한다. 그 위의 정리는 각 글에서 유도한다. 글마다 성립 조건, 손으로 따라갈 수 있는 작은 예, 파이썬 확인 코드가 있다.

## 읽는 방법

처음부터 끝까지 읽을 필요는 없다. 상황에 따라 세 가지 방법이 있다.

- **읽을 논문이 정해져 있으면** [논문에서 거꾸로 찾기](#논문에서-거꾸로-찾기)에서 그 논문의 줄만 따라간다.
- **한 분야를 익히려면** 아래 묶음 표를 위에서부터 읽는다. 같은 묶음에서는 위의 글이 먼저다.
- **식 하나가 막히면** 그 글로 바로 가고, 모르는 부분이 나올 때 "먼저 읽을 글"로 돌아간다.

선행 글 없이 시작할 수 있는 글은 4편이다. [가우시안](/posts/math-gaussian/), [SVD](/posts/math-svd-low-rank/), [변수변환](/posts/math-change-of-variables/), [쌍대](/posts/math-convex-duality/). 다른 글은 모두 이 4편 가운데 하나 이상에서 출발한다.

## 확률과 정보

생성 모델과 언어 모델의 손실함수가 여기서 나온다. 확산 모델의 학습 목적함수를 이해하려면 가우시안, KL 발산, ELBO가 필요하다.

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [가우시안의 합, 곱, 조건부 분포](/posts/math-gaussian/) | 없음 | 합과 곱, 조건부를 구해 DDPM의 $q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)$를 계산한다 |
| [엔트로피와 KL 발산, 옌센 부등식](/posts/math-kl-divergence/) | [가우시안](/posts/math-gaussian/) | 옌센 부등식에서 KL의 비음성을 얻고 두 방향의 차이를 비교한다 |
| [소프트맥스와 온도, 교차 엔트로피의 기울기](/posts/math-softmax-temperature/) | [KL 발산](/posts/math-kl-divergence/) | 교차 엔트로피의 기울기 $\mathbf{p}-\mathbf{y}$와 온도의 역할을 유도한다 |
| [몬테카를로 추정과 중요도 표집, 재매개변수화 기울기](/posts/math-monte-carlo-gradient/) | [가우시안](/posts/math-gaussian/) | 중요도 표집, 점수함수 추정, 재매개변수화의 분산을 비교한다 |
| [ELBO: 주변우도의 하한과 두 가지 유도](/posts/math-elbo/) | [KL 발산](/posts/math-kl-divergence/), [몬테카를로](/posts/math-monte-carlo-gradient/) | 하한의 간극이 사후분포 KL임을 보이고 확산 모델의 손실로 확장한다 |

## 선형대수

세 글은 쓰임이 서로 다르다. SVD는 저랭크 미세조정에, 변수변환은 정규화 흐름에, 립시츠 상수는 가역 신경망과 수렴 분석에 쓰인다.

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [특잇값 분해와 저랭크 근사](/posts/math-svd-low-rank/) | 없음 | Eckart-Young 정리를 증명하고 LoRA 갱신의 랭크를 따진다 |
| [야코비안과 변수변환, Hutchinson 대각합 추정](/posts/math-change-of-variables/) | 없음 | 로그 행렬식 공식을 연속시간까지 넓히고 대각합을 추정한다 |
| [립시츠 상수와 스펙트럼 노름](/posts/math-lipschitz/) | [SVD](/posts/math-svd-low-rank/) | 가역성, ODE 해의 유일성, 하강 보조정리의 조건을 확인한다 |

## 확률과정과 생성 모델

가장 긴 묶음이다. 줄기는 이토 공식에서 Fokker-Planck를 거쳐 역시간 SDE와 플로우 매칭으로 갈라지는 길이다.

```text
이토 공식 + 변수변환 → Fokker-Planck
Fokker-Planck → 플로우 매칭 → 이산 확산
Fokker-Planck + 스코어 매칭 → 랑주뱅
Fokker-Planck + 스코어 매칭 → 역시간 SDE → ODE 해법
```

랑주뱅과 역시간 SDE에는 Fokker-Planck와 스코어 매칭이 모두 필요하다. 플로우 매칭은 스코어를 몰라도 읽을 수 있다. 이산 확산에는 KL 발산이, ODE 해법에는 립시츠 상수가 더 필요하다.

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [브라운 운동과 이토 공식](/posts/math-ito-calculus/) | [가우시안](/posts/math-gaussian/) | $dw^2=dt$의 뜻과 VP·VE SDE의 전이분포를 유도한다 |
| [연속방정식과 Fokker-Planck 방정식](/posts/math-fokker-planck/) | [이토 공식](/posts/math-ito-calculus/), [변수변환](/posts/math-change-of-variables/) | 입자의 움직임을 밀도의 방정식으로 바꾼다 |
| [스코어 함수와 Tweedie 공식, 디노이징 스코어 매칭](/posts/math-score-matching/) | [가우시안](/posts/math-gaussian/) | 정규화 상수 없이 스코어를 학습하는 이유와 Tweedie 공식을 유도한다 |
| [랑주뱅 동역학과 MCMC](/posts/math-langevin/) | [Fokker-Planck](/posts/math-fokker-planck/), [스코어 매칭](/posts/math-score-matching/) | 스코어로 표본을 뽑는 과정과 이산화 편향을 계산한다 |
| [역시간 SDE와 확률 흐름 ODE](/posts/math-reverse-sde/) | [Fokker-Planck](/posts/math-fokker-planck/), [스코어 매칭](/posts/math-score-matching/) | 같은 주변분포를 갖는 SDE와 ODE를 함께 유도한다 |
| [Euler, Heun, 지수 적분기로 푸는 샘플링 ODE](/posts/math-ode-solvers/) | [역시간 SDE](/posts/math-reverse-sde/), [립시츠](/posts/math-lipschitz/) | Euler와 Heun의 차수를 비교하고 DDIM을 지수 적분기로 읽는다 |
| [플로우 매칭과 조건부 기댓값](/posts/math-flow-matching/) | [Fokker-Planck](/posts/math-fokker-planck/) | 조건부 속도를 회귀해도 주변 속도가 나오는 이유를 증명한다 |
| [이산 확산과 연속시간 마르코프 연쇄](/posts/math-discrete-diffusion/) | [KL 발산](/posts/math-kl-divergence/), [플로우 매칭](/posts/math-flow-matching/) | 전이 행렬과 전이율로 마스크 확산의 손실을 얻는다 |

## 최적수송과 최적화

쌍대는 최적수송의 준비 과정이고, Adam은 자연경사와 Muon으로 가는 준비 과정이다. 두 길은 따로 읽어도 된다.

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [라그랑주 쌍대와 KKT 조건](/posts/math-convex-duality/) | 없음 | 제약이 있는 문제를 쌍대로 바꾸고 KKT 조건을 쓴다 |
| [Wasserstein 거리와 Sinkhorn 알고리즘](/posts/math-optimal-transport/) | [KL 발산](/posts/math-kl-divergence/), [쌍대](/posts/math-convex-duality/) | Sinkhorn 반복이 나오는 과정과 정규화 편향을 계산한다 |
| [SGD와 Adam의 모멘트, 수렴 분석](/posts/math-adam-convergence/) | [립시츠](/posts/math-lipschitz/) | 수렴 상계와 편향 보정, Adam의 반례를 다룬다 |
| [헤시안과 자연경사, Muon의 직교화](/posts/math-second-order/) | [SVD](/posts/math-svd-low-rank/), [Adam](/posts/math-adam-convergence/), [KL 발산](/posts/math-kl-divergence/) | 곡률과 피셔 정보에서 출발해 Muon의 직교화까지 잇는다 |

## 기하와 3D

회전이 모든 글의 출발점이다. 렌더링만 필요하면 회전 다음에 볼륨 렌더링으로 바로 가면 된다.

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [SO(3)와 SE(3), 쿼터니언](/posts/math-rotations/) | [SVD](/posts/math-svd-low-rank/) | 회전 행렬, 로드리게스 공식, 쿼터니언을 서로 변환한다 |
| [측지선과 지수사상, 리만 계량](/posts/math-riemannian/) | [회전](/posts/math-rotations/), [자연경사·Muon](/posts/math-second-order/) | 구면에서 지수·로그 사상을 계산하고 밀도의 부피 요소를 다룬다 |
| [등변성과 구면조화](/posts/math-equivariance/) | [회전](/posts/math-rotations/) | 대칭을 지키는 층의 꼴과 구면조화의 회전 변환을 유도한다 |
| [핀홀 카메라와 볼륨 렌더링](/posts/math-volume-rendering/) | [회전](/posts/math-rotations/) | 투과율 적분에서 알파 합성과 가우시안의 투영을 얻는다 |

## 강화학습

강화학습을 처음 배운다면 기초 다섯 편을 위에서부터 읽는다. 앞의 네 편은 작은 게임을 손으로 계산하며 따라갈 수 있고, 다섯째 글에서 신경망으로 넘어간다.

### 기초

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [강화학습의 문제 설정: 에이전트와 보상, MDP](/posts/math-rl-mdp/) | [몬테카를로](/posts/math-monte-carlo-gradient/) | 상태, 행동, 보상, 할인율을 정의하고 수익의 뜻을 작은 예로 확인한다 |
| [가치함수와 벨만 방정식, 정책 반복과 가치 반복](/posts/math-rl-dynamic-programming/) | [MDP](/posts/math-rl-mdp/) | 벨만 방정식을 유도하고 정책 반복과 가치 반복의 수렴을 증명한다 |
| [몬테카를로와 TD: 표본으로 가치 추정하기](/posts/math-rl-monte-carlo-td/) | [벨만 방정식](/posts/math-rl-dynamic-programming/) | 전이 확률을 모를 때 표본으로 가치를 추정하고 편향과 분산을 비교한다 |
| [탐험과 이용, SARSA와 Q-learning](/posts/math-rl-q-learning/) | [TD](/posts/math-rl-monte-carlo-td/) | 가치 추정에서 행동 선택으로 넘어가 SARSA와 Q-learning의 차이를 본다 |
| [함수 근사와 DQN: 부트스트랩이 발산하는 조건](/posts/math-rl-dqn/) | [Q-learning](/posts/math-rl-q-learning/), [Adam](/posts/math-adam-convergence/) | 신경망으로 가치를 근사할 때 발산하는 조건과 타깃 네트워크를 다룬다 |

### 정책 경사와 논문에 쓰이는 방법

정책 경사 글은 벨만 방정식부터 다시 시작하므로 기초를 건너뛰고 읽을 수도 있다. 그 전개가 빠르게 느껴지면 [MDP](/posts/math-rl-mdp/)와 [벨만 방정식](/posts/math-rl-dynamic-programming/)을 먼저 읽는다. 그다음은 관심 분야에 따라 갈라진다.

```text
언어 모델의 사후학습: 정책 경사 → 보상 모델, TRPO·PPO → 생성 모델의 RL
연속 제어와 로봇: DQN + 정책 경사 → SAC, 오프라인·모방
상상 속 학습: TD + 정책 경사 → 월드 모델
탐색과 계획: Q-learning → 밴딧·MCTS
```

| 글 | 먼저 읽을 글 | 얻는 것 |
|---|---|---|
| [벨만 방정식에서 정책 경사, PPO, DPO까지](/posts/math-policy-gradient/) | [몬테카를로](/posts/math-monte-carlo-gradient/), [KL 발산](/posts/math-kl-divergence/) | 벨만 방정식에서 PPO, GRPO, DPO의 목적함수까지 잇는다 |
| [성능 차이 보조정리에서 TRPO와 PPO까지](/posts/math-rl-trust-region/) | [정책 경사](/posts/math-policy-gradient/), [자연경사·Muon](/posts/math-second-order/), [쌍대](/posts/math-convex-duality/) | 정책을 조금씩 바꿔야 하는 이유에서 TRPO와 PPO를 얻는다 |
| [보상 모델과 RLHF: 선호에서 보상을 배우기](/posts/math-rl-reward-model/) | [정책 경사](/posts/math-policy-gradient/), [소프트맥스](/posts/math-softmax-temperature/) | 선호 비교에서 보상을 배우고 과최적화가 생기는 조건을 본다 |
| [추론 모델과 확산 모델의 강화학습: GRPO에서 Flow-GRPO까지](/posts/math-rl-generative/) | [TRPO·PPO](/posts/math-rl-trust-region/), [보상 모델](/posts/math-rl-reward-model/), [역시간 SDE](/posts/math-reverse-sde/), [플로우 매칭](/posts/math-flow-matching/) | GRPO의 정규화가 남기는 배율과 Flow-GRPO의 SDE를 유도한다 |
| [최대 엔트로피 강화학습과 SAC, 결정론적 정책 경사](/posts/math-rl-max-entropy/) | [DQN](/posts/math-rl-dqn/), [정책 경사](/posts/math-policy-gradient/), [변수변환](/posts/math-change-of-variables/) | 엔트로피를 더한 목적함수에서 SAC와 TD3의 손실을 얻는다 |
| [오프라인 강화학습과 모방학습: 분포 이동](/posts/math-rl-offline-imitation/) | [DQN](/posts/math-rl-dqn/), [정책 경사](/posts/math-policy-gradient/) | 행동 복제의 오류 누적과 CQL, IQL의 최적해를 계산한다 |
| [월드 모델과 상상 속 학습: RSSM과 λ-수익](/posts/math-rl-world-models/) | [TD](/posts/math-rl-monte-carlo-td/), [ELBO](/posts/math-elbo/), [정책 경사](/posts/math-policy-gradient/) | RSSM의 손실과 상상 궤적의 λ-수익, 모델 오차의 상계를 유도한다 |
| [밴딧과 UCB, 몬테카를로 트리 탐색](/posts/math-rl-bandit-mcts/) | [Q-learning](/posts/math-rl-q-learning/), [KL 발산](/posts/math-kl-divergence/) | UCB1의 후회 상계를 유도하고 MuZero의 탐색식까지 잇는다 |

## 논문에서 거꾸로 찾기

각 줄은 왼쪽부터 읽는 순서다. 마지막 글이 논문의 핵심 식을 다루고, 앞의 글은 그 글을 읽는 데 필요한 준비다. 이미 아는 주제는 건너뛰면 된다.

- [VAE](/posts/auto-encoding-variational-bayes/): [가우시안](/posts/math-gaussian/) → [KL 발산](/posts/math-kl-divergence/) → [몬테카를로](/posts/math-monte-carlo-gradient/) → [ELBO](/posts/math-elbo/)
- [DDPM](/posts/ddpm/): [가우시안](/posts/math-gaussian/) → [스코어 매칭](/posts/math-score-matching/) → [KL 발산](/posts/math-kl-divergence/) → [몬테카를로](/posts/math-monte-carlo-gradient/) → [ELBO](/posts/math-elbo/)
- [Score SDE](/posts/score-sde/): [가우시안](/posts/math-gaussian/) → [이토 공식](/posts/math-ito-calculus/) → [변수변환](/posts/math-change-of-variables/) → [Fokker-Planck](/posts/math-fokker-planck/) → [스코어 매칭](/posts/math-score-matching/) → [역시간 SDE](/posts/math-reverse-sde/)
- [DDIM](/posts/ddim/), [EDM](/posts/edm/), [DPM-Solver](/posts/dpm-solver/): [가우시안](/posts/math-gaussian/) → [이토 공식](/posts/math-ito-calculus/) → [변수변환](/posts/math-change-of-variables/) → [Fokker-Planck](/posts/math-fokker-planck/) → [스코어 매칭](/posts/math-score-matching/) → [역시간 SDE](/posts/math-reverse-sde/) → [SVD](/posts/math-svd-low-rank/) → [립시츠](/posts/math-lipschitz/) → [ODE 해법](/posts/math-ode-solvers/)
- [Flow Matching](/posts/flow-matching/): [가우시안](/posts/math-gaussian/) → [이토 공식](/posts/math-ito-calculus/) → [변수변환](/posts/math-change-of-variables/) → [Fokker-Planck](/posts/math-fokker-planck/) → [플로우 매칭](/posts/math-flow-matching/)
- [Stable Diffusion 3](/posts/sd3/): [가우시안](/posts/math-gaussian/) → [몬테카를로](/posts/math-monte-carlo-gradient/) → [이토 공식](/posts/math-ito-calculus/) → [변수변환](/posts/math-change-of-variables/) → [Fokker-Planck](/posts/math-fokker-planck/) → [플로우 매칭](/posts/math-flow-matching/)
- [FFJORD](/posts/ffjord-free-form-continuous-dynamics-for-scalabl/): [변수변환](/posts/math-change-of-variables/)
- [LLaDA](/posts/llada/): [가우시안](/posts/math-gaussian/) → [KL 발산](/posts/math-kl-divergence/) → [이토 공식](/posts/math-ito-calculus/) → [변수변환](/posts/math-change-of-variables/) → [Fokker-Planck](/posts/math-fokker-planck/) → [플로우 매칭](/posts/math-flow-matching/) → [이산 확산](/posts/math-discrete-diffusion/)
- [LoRA](/posts/lora-low-rank-adaptation-of-large-language-model/): [SVD](/posts/math-svd-low-rank/)
- [Adam](/posts/adam-a-method-for-stochastic-optimization/): [SVD](/posts/math-svd-low-rank/) → [립시츠](/posts/math-lipschitz/) → [Adam](/posts/math-adam-convergence/)
- [Sinkhorn Distances](/posts/sinkhorn-distances-lightspeed-computation-of-opt/): [가우시안](/posts/math-gaussian/) → [KL 발산](/posts/math-kl-divergence/) → [쌍대](/posts/math-convex-duality/) → [최적수송](/posts/math-optimal-transport/)
- [DPO](/posts/direct-preference-optimization-your-language-mod/): [가우시안](/posts/math-gaussian/) → [몬테카를로](/posts/math-monte-carlo-gradient/) → [KL 발산](/posts/math-kl-divergence/) → [정책 경사](/posts/math-policy-gradient/)
- [DeepSeek-R1](/posts/deepseek-r1-incentivizes-reasoning-in-llms-throu/): [가우시안](/posts/math-gaussian/) → [몬테카를로](/posts/math-monte-carlo-gradient/) → [KL 발산](/posts/math-kl-divergence/) → [정책 경사](/posts/math-policy-gradient/)
- [InstructGPT](/posts/training-language-models-to-follow-instructions/): [가우시안](/posts/math-gaussian/) → [몬테카를로](/posts/math-monte-carlo-gradient/) → [KL 발산](/posts/math-kl-divergence/) → [정책 경사](/posts/math-policy-gradient/) → [소프트맥스](/posts/math-softmax-temperature/) → [보상 모델](/posts/math-rl-reward-model/)
- [Dreamer](/posts/dream-to-control-learning-behaviors-by-latent-im/): [가우시안](/posts/math-gaussian/) → [몬테카를로](/posts/math-monte-carlo-gradient/) → [MDP](/posts/math-rl-mdp/) → [벨만 방정식](/posts/math-rl-dynamic-programming/) → [TD](/posts/math-rl-monte-carlo-td/) → [KL 발산](/posts/math-kl-divergence/) → [ELBO](/posts/math-elbo/) → [정책 경사](/posts/math-policy-gradient/) → [월드 모델](/posts/math-rl-world-models/)
- [MuZero](/posts/mastering-atari-go-chess-and-shogi-by-planning-w/): [가우시안](/posts/math-gaussian/) → [몬테카를로](/posts/math-monte-carlo-gradient/) → [MDP](/posts/math-rl-mdp/) → [벨만 방정식](/posts/math-rl-dynamic-programming/) → [TD](/posts/math-rl-monte-carlo-td/) → [Q-learning](/posts/math-rl-q-learning/) → [KL 발산](/posts/math-kl-divergence/) → [밴딧·MCTS](/posts/math-rl-bandit-mcts/)
- [NeRF](/posts/nerf-representing-scenes-as-neural-radiance-fiel/): [SVD](/posts/math-svd-low-rank/) → [회전](/posts/math-rotations/) → [볼륨 렌더링](/posts/math-volume-rendering/)
- [3D Gaussian Splatting](/posts/3d-gaussian-splatting-for-real-time-radiance-fie/): [가우시안](/posts/math-gaussian/) → [SVD](/posts/math-svd-low-rank/) → [회전](/posts/math-rotations/) → [등변성](/posts/math-equivariance/) → [볼륨 렌더링](/posts/math-volume-rendering/)
- [Riemannian Flow Matching](/posts/flow-matching-on-general-geometries/): [가우시안](/posts/math-gaussian/) → [이토 공식](/posts/math-ito-calculus/) → [변수변환](/posts/math-change-of-variables/) → [Fokker-Planck](/posts/math-fokker-planck/) → [플로우 매칭](/posts/math-flow-matching/) → [SVD](/posts/math-svd-low-rank/) → [회전](/posts/math-rotations/) → [립시츠](/posts/math-lipschitz/) → [Adam](/posts/math-adam-convergence/) → [KL 발산](/posts/math-kl-divergence/) → [자연경사·Muon](/posts/math-second-order/) → [측지선](/posts/math-riemannian/)

기호는 37편에서 되도록 똑같이 쓰고, 리뷰의 표기와 다르면 그 글에서 대응 관계를 적었다. 예외는 시간의 방향이다. 확산과 SDE를 다루는 글은 $t=0$을 데이터로, 플로우 매칭 글은 $t=0$을 잡음으로 둔다. 생성 모델의 강화학습 글은 $t=0$이 데이터다. 논문들도 방향이 서로 다르므로 식을 옮기기 전에 $t=0$이 어느 쪽인지 먼저 확인해야 한다.
