---
title: "RoboArena: Distributed Real-World Evaluation of Generalist Robot Policies"
seo_title: "RoboArena 논문 리뷰: 여러 기관이 함께 하는 로봇 정책 평가"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/roboarena-distributed-real-world-evaluation-of-g/
categories:
  - AI
  - Paper Review
tags: [paper-review, robotics, vla, robot-evaluation, bradley-terry]
description: "여러 기관의 평가자가 자유롭게 고른 과제에서 두 로봇 정책을 블라인드로 비교하고, 과제 난도를 잠재 버킷으로 모델링한 Bradley-Terry 확장으로 전역 순위를 만드는 RoboArena를 정리한다."
related: [maniparena-comprehensive-real-world-evaluation-o, vision-language-action-models-a-life-cycle-surve, pi-0-7-a-steerable-generalist-robotic-foundation]
paper:
  authors: "Pranav Atreya, Karl Pertsch, Tony Lee, Moo Jin Kim, Arhan Jain, Artur Kuramshin, Clemens Eppner, Cyrus Neary, Edward Hu, Fabio Ramos, Jonathan Tremblay, Kanav Arora, Kirsty Ellis, Luca Macesanu, Matthew Leonard, Meedeum Cho, Ozgur Aslan, Shivin Dass, Jie Wang, Xingfang Yuan, Xuning Yang, Abhishek Gupta, Dinesh Jayaraman, Glen Berseth, Kostas Daniilidis, Roberto Martin-Martin, Youngwoon Lee, Percy Liang, Chelsea Finn, Sergey Levine"
  venue: "CoRL 2025"
  presentation: "Oral"
  institutions: ["UC Berkeley", "Stanford University", "University of Washington", "Université de Montréal", "NVIDIA", "University of Pennsylvania", "UT Austin", "Yonsei University"]
  notable_authors: ["Sergey Levine", "Chelsea Finn", "Percy Liang"]
  url: "https://robo-arena.github.io"
---

RoboArena는 여러 기관의 평가자가 각자 고른 장면과 과제에서 두 로봇 정책을 블라인드로 비교하고, 그 선호를 모아 전역 순위를 만드는 실물 로봇 평가 프레임워크다. 과제와 환경을 표준화하지 않으므로 비교마다 난도가 달라지는데, 논문은 이 변동을 잠재 과제 버킷으로 모델링해 Bradley-Terry 모델을 확장한다. DROID 플랫폼에서 7개 정책을 612쌍 비교한 결과, 이렇게 얻은 순위는 고정 과제 평가보다 전수 평가로 만든 오라클 순위에 더 가까웠다.

## 전역 표준화 대신 A/B 한 쌍의 초기 조건만 맞춘다

실물 로봇 벤치마크는 보통 과제와 장면을 고정하고 조명, 카메라 각도, 배경까지 재현해 비교 가능성을 확보한다. 원격으로 접속하는 중앙 집중형 평가나 현장 대회도 같은 목적을 가진다. 그 대가로 평가 범위는 소수의 과제와 환경으로 좁아진다. 처음 보는 장면에서도 동작하도록 만든 범용 정책(generalist policy)을 평가하기에는 이 범위가 부족하다는 것이 논문의 출발점이다.

기관 간 결과를 모으려는 시도는 앞서 있었다. Dasari 등의 벤치마크는 여러 기관의 정책 순위를 집계했지만, 기관과 과제가 바뀔 때마다 정책을 다시 학습해야 해서 시험한 환경과 과제가 적었다. RoboArena는 새 환경에서 추가 학습 없이 실행되는 정책을 전제로 하고, Chatbot Arena처럼 쌍대 비교를 크라우드소싱한다.

![여러 기관의 평가자가 각자 고른 장면과 과제에서 두 정책을 비교하고 선호를 전역 순위로 집계하는 RoboArena 개요](/assets/img/posts/roboarena-distributed-real-world-evaluation-of-g/figure1.jpg){: w="700" }
_그림 1. 비교마다 과제와 장면이 다르고, 공통으로 남는 정보는 두 정책 사이의 선호다. (원문 Figure 1)_

평가 한 세션은 다음 순서로 진행된다.

1. 평가자가 중앙 서버에 정책을 요청하면 서버가 정책 풀에서 두 정책 $\pi_A, \pi_B$를 무작위로 뽑는다.
2. 평가자는 로봇을 옮기거나 물체를 재배치해 장면을 만들고, 과제를 자연어 지시로 정한다.
3. 두 정책을 연달아 실행한다. 각 실행은 과제를 완료하거나 제한 시간에 도달하면 끝난다.
4. 평가자가 피드백을 보내고, 관측과 행동 기록도 함께 서버로 전송된다.

초기 조건을 비슷하게 맞춰야 하는 범위는 3번의 두 실행뿐이다. 다른 세션과는 장면도 과제도 시간대도 달라도 된다. 평가자에게는 정책 이름 대신 원격 추론 서버의 IP 주소만 주어지므로 어떤 정책을 평가하는지 알 수 없다.

피드백은 세 가지다. 0에서 100 사이의 진행 점수(progress score)는 정책이 과제를 어디까지 수행했는지를 나타낸다. 이진 선호 레이블은 어느 쪽이 나았는지를 기록하며, 판단 기준은 평가자에게 맡긴다. 자유 서술 설명은 그 선호의 이유를 남긴다.

정책은 모두 원격 서버에서 추론한다. 평가 클라이언트에 추론용 연산 장치가 필요 없고, 정책 제공자는 가중치를 공개하지 않고도 평가에 참여할 수 있다. 저자들은 추가 지연이 정적인 조작 과제에서는 무시할 만했다고 보고하며, 더 동적인 과제에는 일부라도 로컬 추론이 필요할 수 있다고 적는다.

![원격 정책 서버, 분산된 평가 클라이언트, 평가 데이터베이스, 중앙 평가 서버로 이루어진 DROID-RoboArena 구조](/assets/img/posts/roboarena-distributed-real-world-evaluation-of-g/figure9.jpg){: w="700" }
_그림 2. 중앙 서버는 정책 배정과 집계를 맡고, 행동 추론은 클라이언트와 정책 서버가 직접 주고받는다. (원문 Figure 9)_

외부 참여를 받기 위한 장치도 있다. 새로 제출된 정책은 입출력 형식 검사와 훈련된 평가자의 시험 실행을 통과해야 일반 풀에 들어간다. 쌍대 평가를 한 번 수행한 평가자는 크레딧을 받아 자기 정책과 풀의 다른 정책을 비교하는 데 쓴다. 로봇이 없는 연구자를 위해서는 여러 기관이 기본 평가 예산을 후원한다.

## 뺄셈에서 사라지는 과제 난도를 버킷별 해결 확률로 되살리기

표준 Bradley-Terry(BT) 모델은 정책의 로그 능력치 $\theta$의 차이로 승률을 정한다.

$$
p(\pi_A > \pi_B) = \sigma(\theta_A - \theta_B)
$$

이 형태에는 과제가 들어갈 자리가 없다. 두 정책에 공통인 난도 $\tau$를 넣어도 $\sigma((\theta_A-\tau)-(\theta_B-\tau)) = \sigma(\theta_A-\theta_B)$가 되어 상쇄된다. 그런데 자유롭게 고른 과제에서는 난도가 선호에 영향을 준다. 두 정책 모두에게 너무 쉽거나 어려운 과제는 우열을 가릴 신호가 약하다. 특정 과제군에 특화된 정책은 그 안에서만 더 범용적인 정책을 이길 수도 있다. 표준 BT는 이런 효과를 모두 잡음으로 취급한다.

RoboArena는 각 비교가 $T$개의 잠재 버킷 중 하나에 속한다고 보고 승률을 다음과 같이 쓴다.

$$
p(\pi_A > \pi_B) = \sum_{t=1}^{T} \nu_t \cdot \sigma(\theta_A + \psi_{A,t} - \tau_t) \cdot \bigl(1 - \sigma(\theta_B + \psi_{B,t} - \tau_t)\bigr)
\tag{1}
$$

| 기호 | 개수 | 역할 |
|---|---|---|
| $\theta_p$ | 정책 수 $N$ | 정책의 전역 로그 능력치. 최종 순위의 정렬 기준 |
| $\tau_t$ | 버킷 수 $T$ | 버킷에 공통으로 작용하는 난도 |
| $\psi_{p,t}$ | $N \times T$ | 정책 $p$가 버킷 $t$에서 갖는 유불리 |
| $\nu_t$ | $T$ | 비교가 버킷 $t$에 속할 사전 확률. 합은 1 |

$q_{A,t} = \sigma(\theta_A + \psi_{A,t} - \tau_t)$는 정책 A가 버킷 $t$의 과제를 해결할 확률로 해석된다. 버킷이 주어졌을 때 두 정책의 성공이 독립이라고 가정하므로, A의 승리는 "A는 해결하고 B는 해결하지 못함"이라는 곱이 된다. $\tau_t$가 매우 크면 두 해결 확률이 함께 0에 가까워지고, 매우 작으면 함께 1에 가까워진다. 어느 쪽이든 곱은 0으로 간다. 너무 어렵거나 쉬운 과제에서 결판이 잘 나지 않는 현상이 식에 반영된 것이다.

같은 정의를 풀어쓰면 $\tau$와 $\psi$의 역할이 나뉜다. $q/(1-q) = e^{z}$이므로 버킷 $t$에서 A의 승리와 B의 승리의 비는 다음과 같다.

$$
\frac{q_{A,t}(1-q_{B,t})}{(1-q_{A,t})\,q_{B,t}} = \exp\bigl(\theta_A - \theta_B + \psi_{A,t} - \psi_{B,t}\bigr)
$$

한쪽만 해결했다는 조건에서는 $\tau_t$가 다시 사라지고, $\psi$가 모두 0이면 표준 BT와 같아진다. 즉 $\tau_t$는 버킷 안에서 결판이 얼마나 자주 나는지를 조절하고, 버킷에 따라 우열이 뒤집히는 현상은 $\psi$가 담당한다.

버킷은 과제 이름이나 범주로 정하지 않는다. $\tau$, $\nu$, $\psi$는 모두 선호 데이터만으로 추정하며, 별도의 과제 정보는 필요 없다.

## 책임도와 클리핑된 뉴턴 스텝으로 푸는 EM

부록 B는 무승부까지 포함하도록 모델을 일반화한다. $n$번째 비교에서 정책 $i_n$과 $j_n$이 맞붙고, 결과 $y_n$은 $i_n$ 기준으로 패 0, 무 1, 승 2다. $z_{i_n,t} = \theta_{i_n} + \psi_{i_n,t} - \tau_t$, $q_{i_n,t} = \sigma(z_{i_n,t})$로 두고 $j_n$도 같은 방식으로 정의하면 다음과 같다.

$$
\begin{aligned}
P(y_n=2 \mid t) &= q_{i_n,t}(1-q_{j_n,t}), \qquad P(y_n=0 \mid t) = (1-q_{i_n,t})\,q_{j_n,t} \\
P(y_n=1 \mid t) &= 2\nu_{\text{tie}}\sqrt{q_{i_n,t}(1-q_{i_n,t})\,q_{j_n,t}(1-q_{j_n,t})}
\end{aligned}
$$

무승부 항은 Davidson 확장에서 왔다. 근호 안은 승과 패 확률의 곱이므로 무승부 확률은 두 확률의 기하평균에 비례하고, $\nu_{\text{tie}} \in (0,1)$이 그 크기를 정한다.

버킷이 관측되지 않아 로그우도에는 버킷에 대한 합이 로그 안에 남는다. EM은 현재 파라미터로 각 비교가 버킷 $t$에서 나왔을 책임도(responsibility)를 계산하고, 이를 가중치로 고정해 로그를 합 안으로 옮긴다.

$$
\gamma_{n,t} = \frac{\nu_t P(y_n \mid t; \Theta^{\text{old}})}{\sum_{u=1}^{T}\nu_u P(y_n \mid u; \Theta^{\text{old}})}
$$

$$
Q(\Theta) = \sum_{n=1}^{M}\sum_{t=1}^{T}\gamma_{n,t}\bigl[\log\nu_t + \log P(y_n \mid t)\bigr] - \frac{\lambda_\theta}{2}\sum_{p=1}^{N}\theta_p^2 - \frac{\lambda_\psi}{2}\sum_{p=1}^{N}\sum_{t=1}^{T}\psi_{p,t}^2
$$

L2 항은 관측이 적은 파라미터가 커지는 것을 막는다. 기본값인 버킷 60개에 정책 7개를 넣으면 $\psi$만 420개인데, 실험의 비교는 612쌍이다.

### 결과 레이블에 따른 기울기와 부호

승, 패, 무의 로그우도를 각각 미분하면 하나의 식으로 묶인다.

$$
\frac{\partial \log P(y_n \mid t)}{\partial z_{i_n,t}} = \frac{y_n}{2} - q_{i_n,t}, \qquad
\frac{\partial \log P(y_n \mid t)}{\partial z_{j_n,t}} = \Bigl(1-\frac{y_n}{2}\Bigr) - q_{j_n,t}
$$

기울기는 관측 결과(승 1, 무 0.5, 패 0)와 모델이 예측한 해결 확률의 차이다. 이차 미분은 결과와 무관하게 $-q(1-q)$로, 부록 B.2의 헤시안과 일치한다. 헤시안이 항상 음수이므로 $\theta_p \leftarrow \theta_p - \text{clip}(g_p/h_p)$는 $Q$를 키우는 방향으로 움직인다. 클리핑은 $q$가 0이나 1에 붙어 곡률이 작을 때 스텝이 과도하게 커지는 것을 제한한다.

> 부록 B.2의 $\partial Q/\partial\theta_p$와 $\partial Q/\partial\psi_{p,t}$는 정책이 $j_n$으로 등장한 합 앞에 빼기 부호를 둔다. 그러나 $z_{j_n,t}$의 정의에서 $\theta_{j_n}$과 $\psi_{j_n,t}$의 계수는 모두 $+1$이므로 연쇄 법칙을 적용하면 더하기가 맞다. 인쇄된 부호를 그대로 쓰면 $y_n=2$에서 패한 정책의 기울기가 $-q_{j_n,t}$가 아닌 $+q_{j_n,t}$가 되어 능력치가 올라간다. 보고된 결과가 어느 부호로 계산됐는지는 논문만으로 확인되지 않으므로, 구현할 때는 유한 차분으로 기울기를 검산하는 편이 안전하다.
{: .prompt-warning }

다음은 E-step과 $\theta$ 갱신을 정의대로 옮긴 최소 구현이다. `step_clip`은 스텝의 절댓값 상한으로 해석했다.

```python
import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def e_step_and_theta_update(i, j, y, theta, psi, tau, nu, nu_tie,
                            lam_theta=1e-2, step_clip=1.0):
    # i, j, y: (M,) / theta: (N,) / psi: (N, T) / tau, nu: (T,)
    qi = sigmoid(theta[i][:, None] + psi[i] - tau)        # (M, T)
    qj = sigmoid(theta[j][:, None] + psi[j] - tau)        # (M, T)

    win = qi * (1 - qj)
    loss = (1 - qi) * qj
    tie = 2 * nu_tie * np.sqrt(win * loss)

    label = y[:, None]                                    # 패 0, 무 1, 승 2
    lik = np.where(label == 2, win, np.where(label == 0, loss, tie))
    gamma = nu * lik
    gamma /= gamma.sum(axis=1, keepdims=True)             # 비교마다 합이 1

    s = label / 2                                         # 패 0, 무 0.5, 승 1
    g, h = np.zeros_like(theta), np.zeros_like(theta)
    np.add.at(g, i, (gamma * (s - qi)).sum(axis=1))
    np.add.at(g, j, (gamma * (1 - s - qj)).sum(axis=1))   # j 쪽도 더한다
    np.add.at(h, i, -(gamma * qi * (1 - qi)).sum(axis=1))
    np.add.at(h, j, -(gamma * qj * (1 - qj)).sum(axis=1))
    g -= lam_theta * theta
    h -= lam_theta

    theta_new = theta - np.clip(g / h, -step_clip, step_clip)
    return gamma, theta_new
```

$\psi$와 $\tau$도 같은 방식으로 갱신한다. $\psi_{p,t}$는 버킷 하나의 책임도만 쓰고, $\tau_t$는 두 로그 오즈에 모두 $-1$로 들어가므로 부호가 바뀐다. $\nu_t$는 책임도의 평균이다. $\nu_{\text{tie}}$는 책임도로 가중한 무승부 확률 합과 승리 확률 합의 비에 0.5를 곱해 갱신한다. $\theta$의 최대 변화가 `tol`보다 작아지면 멈추고 $\theta$ 내림차순으로 순위를 낸다.

### θ를 순위로 읽기 전에 필요한 조건

**중심화.** 모든 $\theta_p$와 모든 $\tau_t$에 같은 상수를 더해도 $z$는 변하지 않는다. 한 정책의 $\theta_p$에 상수를 더하고 그 정책의 모든 $\psi_{p,t}$에서 같은 값을 빼도 마찬가지다. 후자는 정책별로 따로 일어날 수 있어 $\theta$만으로 정렬하는 순위에 직접 영향을 준다. 우도만으로는 이 배분이 정해지지 않으므로 L2 항과 중심화가 필요하다. 본문 3.2절은 새 파라미터를 평균 0으로 맞춘다고 설명하지만, Algorithm 2에는 해당 단계도 중심화할 축도 적혀 있지 않다.

**확률 정규화.** 산술-기하평균 부등식을 쓰면 $q_iq_j + (1-q_i)(1-q_j) \ge 2\sqrt{q_i(1-q_i)q_j(1-q_j)}$이고 $\nu_{\text{tie}}<1$이므로, 위에 정의된 승, 무, 패 확률의 합은 1보다 작다. 모델 출력을 예측 승률로 보고하려면 세 값을 다시 정규화해야 한다.

**$\tau$의 해석.** 앞의 두 미분을 더하면 $y_n$이 상쇄되어 $\partial Q/\partial\tau_t = \sum_n \gamma_{n,t}(q_{i_n,t}+q_{j_n,t}-1)$이 된다. 이 갱신식에서 승패는 책임도 $\gamma_{n,t}$에만 남고, 둘 다 성공한 무승부와 둘 다 실패한 무승부는 레이블이 같아 구분되지 않는다. 따라서 선호만으로 맞춘 $\tau_t$를 실제 과제 난도의 측정값으로 읽기는 어렵다. 부록 B.3은 두 정책의 부분 성공 점수 $s^{(i)}, s^{(j)} \in [0,1]$이 있을 때 이를 해결 확률과 비교하는 가우시안 항을 E-step 우도에 추가하는 변형을 제시한다.

$$
\exp\Bigl[-\bigl((s^{(i)}-q_i)^2 + (s^{(j)}-q_j)^2\bigr)/(2\sigma_{\text{partial}}^2)\Bigr]^{w_{\text{ps}}}
$$

지수 $w_{\text{ps}}$는 대괄호 전체에 붙으므로 로그우도에서는 부분 성공 항의 가중치로 작용한다.

**하이퍼파라미터.** 기본값은 EM 반복 60회, 버킷 60개, `step_clip` 1.0, $\lambda_\theta$와 $\lambda_\psi$ 모두 $10^{-2}$, `tol` $10^{-4}$다. 논문의 표에는 `step_decay` 0.99도 있지만 Algorithm 2에는 이 값을 적용하는 단계가 없다.

**BT 기준선의 레이블.** 부록 B.4의 BT 경사 상승식은 잔차를 $y_n - \sigma(\cdot)$로 쓰면서 승리를 $y_n=2$로 둔다. 시그모이드와 척도를 맞추려면 승 1, 무 0.5, 패 0으로 바꿔야 하며, 같은 부록의 Elo 갱신은 이 척도를 쓴다.

## 612쌍의 비교를 4284회 롤아웃 오라클과 맞춰 보기

실험은 7개 기관의 DROID 장비에서 진행됐다. 정책 풀은 새 환경에서 추가 학습 없이 동작한다고 알려진 공개 DROID 정책 7개이며, 모두 DROID 데이터셋으로 미세조정됐다.

| 정책 | 기반 모델 | 행동 표현 |
|---|---|---|
| π0-flow-DROID | π0 | 플로우 |
| π0-FAST-DROID | π0-FAST | FAST 토큰, 자기회귀 |
| PG-flow-DROID | PaliGemma | π0 방식의 플로우 매칭 |
| PG-FAST-DROID | PaliGemma | FAST 토큰 |
| PG-FAST+-DROID | PaliGemma | FAST+ 토큰 |
| PG-FSQ-DROID | PaliGemma | 유한 스칼라 양자화(FSQ) |
| PG-Bin-DROID | PaliGemma | 단순 구간화(binning) |

기준이 되는 오라클 순위는 평가자가 A/B 비교를 마칠 때마다 나머지 5개 정책도 같은 과제에서 실행하고 채점해 만들었다. 612쌍의 비교마다 7개 정책을 모두 실행한 셈이어서 총 4284회이며, 정책별 평균 진행 점수로 순위를 정한다. 비교 대상인 기존 방식("Regular")은 Pertsch 등이 사용한 DROID 평가 절차로, 고정된 17개 과제에서 정책당 44 에피소드를 실행한다.

![RoboArena 평가 과제의 예시와 4284회 롤아웃의 진행 점수로 만든 오라클 정책 순위](/assets/img/posts/roboarena-distributed-real-world-evaluation-of-g/figure3.jpg){: w="700" }
_그림 3. 왼쪽은 평가자가 정한 과제와 두 정책의 진행 점수, 오른쪽은 이후 상관 계산의 기준이 되는 오라클 순위다. 그림의 π0-DROID는 위 표의 π0-flow-DROID다. (원문 Figure 3)_

순위의 정확도는 오라클과의 Pearson 상관계수 $r$과 MMRV(Mean Maximum Rank Violation)로 잰다. MMRV는 정책 간 성능 차이를 고려하는 순위 위반 지표로, 낮을수록 좋다.

| 순위 산출 방식 | 입력 | Pearson $r$ ↑ | MMRV (%) ↓ |
|---|---|---:|---:|
| Regular | 고정된 17개 과제의 평가 | 0.69 | 13 |
| RoboArena, Elo | A/B 선호 | 0.90 | 5.7 |
| RoboArena, BT | A/B 선호 | 0.97 | 2.7 |
| RoboArena, TASK | A/B 선호 + 잠재 버킷 | 0.98 | 1.8 |
| RoboArena, PROG | A/B 쌍의 평균 진행 점수 | 0.98 | 1.1 |

가장 큰 차이는 Regular와 RoboArena 계열 사이에 있다. 저자들은 표준화를 포기해 얻은 과제와 환경의 다양성이 순위 정확도로 이어졌다고 해석한다. 선호 기반 방식 중에서는 과제 버킷을 둔 TASK가 가장 정확하지만, 표준 BT와의 $r$ 차이는 작고 개선은 주로 MMRV에서 보인다.

진행 점수만 평균한 PROG는 $r$이 TASK와 같고 MMRV는 더 낮다. 오라클도 평균 진행 점수로 정의되므로 PROG는 기준과 같은 종류의 측정값을 쓴다는 점을 감안해야 한다. 선호 레이블에는 다른 정보도 담긴다. 전체 A/B 평가의 11%에서 선호와 진행 점수가 일치하지 않았다. 점수는 같은데 선호가 갈리거나 둘의 방향이 반대인 경우다. 예를 들어 두 정책이 모두 과제를 완료했지만 한쪽이 첫 시도에 성공했거나, 양쪽 모두 서랍을 거의 닫았지만 한쪽이 중간에 다른 물체로 주의를 돌린 경우 평가자는 선호를 표시했다. 그림 3의 팬 젓기 과제에서는 진행 점수가 15인 정책이 20인 정책보다 선호됐다. 저자들은 두 순위를 함께 보고할 것을 권한다.

이 상관계수를 읽을 때는 실험 설계도 고려해야 한다. 오라클은 RoboArena 평가자가 고른 과제에서 계산됐고, A/B 비교의 두 실행도 오라클 롤아웃에 포함된다. RoboArena의 순위와 오라클이 과제, 장면, 일부 롤아웃을 공유하는 것이다. 반면 Regular는 별도의 고정 과제에서 나온 결과다. 따라서 Regular와의 격차에는 순위 산출 방식뿐 아니라 평가 과제 분포의 차이도 섞여 있다고 해석할 수 있다. 상관을 계산하는 정책도 7개로 적다.

### 100쌍에서 수렴하는 순위와 분포 이동

저자들은 전체 데이터에서 크기가 다른 무작위 부분집합을 뽑아 순위를 다시 계산했다. 그 결과 RoboArena가 100쌍 이내의 비교에서 높은 품질의 순위로 수렴하며, 수렴 속도는 기존 평가와 비슷하다고 보고한다. 비교가 더 쌓이면 정확도도 계속 올라간다. 비교 한 쌍에는 롤아웃이 두 번 필요하므로, 아래 그림의 가로축인 에피소드 수와 비교 쌍의 수는 구분해서 읽어야 한다. 두 방식의 곡선은 에피소드 100회 부근에서 교차하고, 그보다 적은 구간에서는 Regular의 상관이 더 높다.

![평가 에피소드 수에 따른 RoboArena와 기존 평가의 Pearson 상관 및 MMRV 변화](/assets/img/posts/roboarena-distributed-real-world-evaluation-of-g/figure5.png){: w="600" }
_그림 4. 같은 에피소드 예산에서 오라클 순위에 얼마나 가까워지는지를 비교한다. (원문 Figure 5)_

장기 운영을 가정한 모의실험도 있다. 순위를 다시 계산하면서 과제는 쉬운 것에서 어려운 것으로 옮겨 가고, 약한 정책은 빠지고 강한 정책이 들어오도록 인위적인 분포 이동을 넣었다. 이 조건에서 RoboArena는 $r$ 0.838, MMRV 0.058을 기록했고 Regular는 0.692와 0.141이었다. 분포가 이동해도 Regular보다 오라클에 가깝지만, 상관은 이동이 없을 때 TASK가 보인 0.98보다 낮다. Regular의 MMRV는 방식별 비교에서 13%, 그림 4의 에피소드 1000회 지점에서 약 8%, 이 모의실험에서 0.141로 서로 맞지 않는다. 다른 실험에서 나온 MMRV를 직접 섞어 비교하지 않는 편이 안전하다.

## 집어 옮기기는 되고 도구 앞에서 멈추는 DROID 정책들

분산 평가에서는 연구자가 모든 롤아웃을 직접 보지 못한다. 논문은 이를 보완하려고 LLM 기반 분석 도구를 붙였다. VLM이 평가 영상의 첫 이미지와 지시문을 보고 과제 범주와 조명, 혼잡도 같은 장면 특성을 분류한다. 이어서 o3가 분류 결과, 선호, 자유 서술 피드백을 모아 정책별 보고서를 쓴다. 보고서의 주장에는 근거 에피소드를 인용하게 하고 해당 영상을 자동으로 연결해 사람이 검증할 수 있게 했다.

과제 범주 분류는 448개 표본에서 사람 전문가의 분류와 비교해 94.6%의 정확도를 보였다. 다만 3.3절은 분류 모델을 GPT-4.5로, 정확도 표는 GPT-4o로 적고 있어 이 수치는 GPT-4o의 결과로 읽어야 한다.

보고서의 비교 주장은 풀에서 가장 강한 π0-FAST-DROID를 예로 검증했다. 보고서는 이 정책이 집어 옮기기, 천 덮기와 접기, 물체 분류(sorting)에서는 다른 정책보다 낫고, 쌓기에서는 엇갈리며, 도구 사용과 여닫기에서는 뒤처진다고 정리한다. 실제 승률은 대부분의 범주에서 이 판정과 부합했다. π0-FAST-DROID와 다른 정책의 승률은 집어 옮기기에서 55% 대 46%, 도구 사용에서 42% 대 52%였다. 여닫기는 40% 대 42%로 차이가 작고, 논문의 그림도 이 범주에만 일치 표시를 하지 않았다.

전체 정책에서도 비슷한 경향이 나타났다. 목표가 단순하고 시각적으로 분명한 직접 조작은 비교적 안정적이었다. 정밀한 정렬, 여러 단계의 추론, 물체의 종류나 색 구분이 필요한 과제에서는 어려움을 겪었다. 변형 물체나 도구를 다루는 과제에서는 동작이 중간에 끊기거나 아예 멈추는 일이 잦았다.

![정책이 자주 성공하는 직접 조작 과제와 자주 실패하는 도구 사용 및 복잡한 지시 과제의 예](/assets/img/posts/roboarena-distributed-real-world-evaluation-of-g/figure12.jpg){: w="700" }
_그림 5. 초록색은 성공하는 경향이 있는 과제, 빨간색은 자주 실패하는 과제다. 용기에 물체를 넣는 과제와 도구나 세부 지시가 필요한 과제가 갈린다. (원문 Figure 12)_

행동 표현에 따른 차이도 있다. FAST 계열의 자기회귀 정책은 집어 옮기기, 쌓기, 물체 분류에서 성공률이 높았고, 저자들은 이를 더 정확한 언어 추종 덕분으로 설명한다. 플로우 계열은 밀기와 닦기 같은 연속 동작에서는 잘했지만 정밀한 언어 지시가 있는 과제에서는 뒤처지는 경우가 많았다. 구간화 정책은 거의 모든 과제에서 낮은 성능을 보였고 움직이지 않는 경우도 잦았다.

## 과제를 고정하지 않아서 답할 수 없는 질문

RoboArena는 "어떤 정책이 전반적으로 나은가"에 맞춘 도구다. 과제와 장면을 제한하지 않으므로 카메라 각도나 물체 위치처럼 조건 하나만 바꾸는 통제 실험은 어렵다. 저자들은 RoboArena가 일반화의 개별 축을 겨냥한 소규모 평가와 상호 보완 관계에 있다고 본다.

저자들이 밝힌 다른 한계는 세 가지다.

- **단일 플랫폼**: 실험은 DROID에서만 이뤄졌다. 특정 로봇에서만 실행되는 정책이 섞인 다중 플랫폼 평가는 향후 과제다.
- **적대적 평가자**: 이중 블라인드와 분산 구조는 개별 평가자의 영향을 줄이지만, 무작위 선호나 거짓 피드백을 의도적으로 넣는 경우의 강건성은 시험하지 않았다.
- **과최적화**: 지표가 목표가 되면 지표로서의 가치를 잃는다는 굿하트의 법칙은 크라우드소싱 평가에도 적용된다. 현재 정책의 성능이 제한적이라 가능성은 낮다고 보지만, 실제 체감 성능과의 상관은 계속 확인해야 한다.
