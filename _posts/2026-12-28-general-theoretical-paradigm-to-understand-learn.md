---
title: "A General Theoretical Paradigm to Understand Learning from Human Preferences"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/general-theoretical-paradigm-to-understand-learn/
categories:
  - AI
  - Paper Review
tags: [paper-review, rlhf, dpo, ipo, preference-optimization]
description: "RLHF와 DPO를 선호 확률의 함수 Ψ로 묶는 ΨPO 목적함수와, Ψ를 항등함수로 바꿔 결정적 선호에서도 KL 정규화가 유지되게 한 IPO를 유도 과정과 밴딧 실험을 중심으로 정리한다."
related: [direct-preference-optimization-your-language-mod, reinforcement-learning-from-human-preferences, training-language-models-to-follow-instructions, math-rl-reward-model]
paper:
  authors: "Mohammad Gheshlaghi Azar, Mark Rowland, Bilal Piot, Daniel Guo, Daniele Calandriello, Michal Valko, Rémi Munos"
  venue: "AISTATS 2024"
  institutions: ["Google DeepMind"]
  arxiv: "https://arxiv.org/abs/2310.12036"
---

사람의 쌍별 선호로 정책을 학습하는 RLHF(reinforcement learning from human feedback)와 DPO(direct preference optimisation)는 구현 방식이 다르지만, 둘 다 선호를 행동별 점수로 환원할 수 있다는 가정에 기댄다. 이 논문은 선호 확률에 비감소 함수 $\Psi$를 씌운 목적함수 ΨPO를 정의하고, 그 가정이 성립할 때 RLHF와 DPO가 $\Psi$를 로짓(logit)으로 둔 같은 문제임을 보인다.

이 틀에서는 선호가 결정적일수록 KL 정규화가 효력을 잃는다는 약점이 드러난다. 저자들은 $\Psi$를 항등함수로 바꾼 IPO(Identity-PO)를 제안하고, 최적해의 유일성과 표본으로 계산할 수 있는 손실을 유도한 뒤, 행동이 세 개인 밴딧에서 DPO와 비교한다.

## 쌍별 선호를 점수로 바꾸면서 들어오는 두 근사

논문은 선호 학습을 오프라인 문맥 밴딧(offline contextual bandit)으로 놓는다. 문맥 $x$가 프롬프트, 행동 $y$가 생성문 하나에 해당하고, 문맥과 행동의 공간은 모두 유한하다. 뒤의 수식에 필요한 기호는 다음과 같다.

| 기호 | 정의 | 역할 |
|---|---|---|
| $\pi_{\mathrm{ref}}$ | 기준 정책 | 학습된 정책이 멀어지지 않아야 할 기준점 |
| $\mu$ | 행동 정책(behavior policy) | 비교할 두 행동 $y, y'$를 독립으로 생성 |
| $p^{\ast}(y \succ y' \mid x)$ | 사람이 $y$를 $y'$보다 선호할 확률 | 직접 관측되지 않고 0/1 표본으로만 관측 |
| $p^{\ast}(y \succ \mu \mid x)$ | $y'\sim\mu$에 대한 위 확률의 기댓값 | $y$ 하나에 매기는 평균 승률 |
| $\tau > 0$ | 정규화 계수 | 클수록 $\pi_{\mathrm{ref}}$에 강하게 묶음 |

RLHF는 먼저 보상 모델을 학습한다. Bradley-Terry(BT) 모델은 선호 확률을 행동별 점수 $r$의 차이로 표현한다.

$$
p(y \succ y' \mid x) = \sigma\bigl(r(x,y) - r(x,y')\bigr) \tag{1}
$$

이 분류기를 로지스틱 회귀 손실로 맞춘 다음, 학습된 보상을 KL 정규화와 함께 최대화한다.

$$
J(\pi) = \mathbb{E}_{\pi}[r(x,y)] - \tau D_{\mathrm{KL}}(\pi \,\Vert\, \pi_{\mathrm{ref}}) \tag{3}
$$

저자들은 여기에 근사가 두 번 들어간다고 본다. 첫째는 쌍별 선호를 행동별 보상으로 대체할 수 있다는 것이고, 둘째는 수집된 데이터로 학습한 보상 모델이 정책이 새로 뽑는 분포 밖 행동에도 일반화된다는 것이다.

[DPO](/posts/direct-preference-optimization-your-language-mod/)는 보상 모델을 없애 둘째 근사를 피한다. 선호된 행동 $y_w$와 그렇지 않은 행동 $y_l$의 쌍에서 정책을 직접 학습한다.

$$
\min_{\pi}\; \mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}
\left[
-\log\sigma\left(
\tau\log\frac{\pi(y_w\mid x)}{\pi(y_l\mid x)}
-
\tau\log\frac{\pi_{\mathrm{ref}}(y_w\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right)
\right] \tag{4}
$$

시그모이드 안의 값이 식 (1)의 보상 차이를 대신하므로 첫째 근사는 그대로 남는다. 기존 이론 연구는 주로 밴딧 설정의 후회(regret) 한계를 다루었고, RLHF·DPO처럼 실제로 쓰이는 목적함수의 성질은 거의 분석되지 않았다는 것이 저자들의 출발점이다.

## RLHF와 DPO를 로짓 Ψ로 묶는 ΨPO

ΨPO는 보상 대신 선호 확률을 목적함수에 직접 넣는다. $\Psi : [0,1] \to \mathbb{R}$는 임의의 비감소 함수다.

$$
\max_{\pi}\;
\mathbb{E}_{\substack{x\sim\rho\\ y\sim\pi(\cdot\mid x)\\ y'\sim\mu(\cdot\mid x)}}
\left[\Psi\bigl(p^{\ast}(y\succ y'\mid x)\bigr)\right]
- \tau D_{\mathrm{KL}}(\pi \,\Vert\, \pi_{\mathrm{ref}}) \tag{6}
$$

첫 항은 $\mu$가 만든 상대를 자주 이기는 행동에 확률을 싣고, 둘째 항은 $\pi_{\mathrm{ref}}$에서 벗어나는 비용을 매긴다. $\Psi$는 승률이 오를 때 이득을 얼마나 줄지 정한다. 이하에서는 논문처럼 문맥 $x$를 생략하며, 모든 논의는 문맥별로 성립한다.

명제 1은 $\Psi(q) = \log(q/(1-q))$일 때 BT 모델이 $p^{\ast}$에 대해 성립하면 식 (6), RLHF, DPO의 최적 정책이 같다고 말한다. 로짓은 시그모이드의 역함수이므로 BT 확률에 적용하면 점수 차이만 남는다.

$$
\mathbb{E}_{y'\sim\mu}\left[\Psi\bigl(p^{\ast}(y\succ y')\bigr)\right]
= \mathbb{E}_{y'\sim\mu}[r(y)-r(y')]
= r(y) - \mathbb{E}_{y'\sim\mu}[r(y')]
$$

마지막 항은 $y$와 무관한 상수라서 식 (3)의 보상과 최적 정책이 같다. DPO와의 일치는 Rafailov 등(2023)의 결과를 이어받는다.

최적 정책은 닫힌 형태로 쓸 수 있다.

$$
\pi^{\ast}(y) \propto \pi_{\mathrm{ref}}(y)
\exp\left(\tau^{-1}\mathbb{E}_{y'\sim\mu}\left[\Psi\bigl(p^{\ast}(y\succ y')\bigr)\right]\right) \tag{7}
$$

부록 A.1의 증명은 목적함수를 $\tau$로 나눈 뒤 정규화 상수를 분자와 분모에 함께 끼워 넣는다. 유한 집합 $\mathcal{S}$ 위의 분포 $\delta$, 기준 분포 $\eta$, 점수 $f$에 대해 다음과 같이 정리된다.

$$
\frac{\mathcal{L}_{\tau}(\delta)}{\tau}
= -\mathrm{KL}(\delta \,\Vert\, \delta^{\ast})
+ \log\sum_{s'\in\mathcal{S}}\eta(s')\exp\bigl(\tau^{-1}f(s')\bigr),
\qquad
\delta^{\ast}(s) \propto \eta(s)\exp\bigl(\tau^{-1}f(s)\bigr)
$$

둘째 항은 $\delta$에 의존하지 않으므로, KL이 0이 되는 $\delta=\delta^{\ast}$가 유일한 최대점이다.

부록 B의 명제 4는 RLHF와 DPO의 일치가 BT 가정 없이도 성립한다고 확장한다. 보상 $r$에 대응하는 RLHF 최적 정책은 $\pi^{\ast}_r \propto \pi_{\mathrm{ref}}\exp(\tau^{-1}r)$이고, 이를 뒤집으면 $r = \tau\log(\pi^{\ast}_r/\pi_{\mathrm{ref}})$를 상수 차이까지 얻는다. 그래서 $r$의 BT 손실은 $\pi^{\ast}_r$의 DPO 손실과 같은 값이 되고, 한쪽의 최적해가 다른 쪽의 최적해로 옮겨진다. 여기에는 BT 손실의 최소점이 존재한다는 가정이 붙는다. 어떤 행동의 보상을 $\pm\infty$로 보내야 손실이 최소가 되는 경우를 제외하기 위한 조건이다.

## 선호가 결정적이면 τ가 듣지 않는 이유

로짓은 $q$가 0이나 1에 가까워질수록 발산한다. 이미 1에 가까운 승률을 조금 올리는 일이 50% 부근의 승률을 크게 올리는 일과 같은 보상을 받는다.

두 행동 사이에 $p^{\ast}(y\succ y')=1$이 성립하면 문제가 극단에 이른다. 식 (1)을 만족하려면 $r(y)-r(y')\to+\infty$여야 하고, 이를 식 (7)에 넣으면 $\tau$가 얼마든 $\pi^{\ast}(y')=0$이다. KL 항이 이를 막지 못하는 까닭은 정의에서 확인된다. 정책이 $y$에 확률 1을 몰아도 KL은 $-\log\pi_{\mathrm{ref}}(y)$로 유한한데, 첫 항에서 얻는 이득에는 상한이 없다.

실제 선호가 결정적일 필요도 없다. 논문의 예에서 참값이 $p^{\ast}(y\succ y')=0.8$이어도 비교 횟수가 적으면 추정값이 $\hat p(y\succ y')=1$로 나오기 쉽고, 이때 경험적 최적 정책은 똑같이 $\pi(y')=0$이 된다. 언어모델처럼 문맥과 행동 공간이 매우 크면 쌍마다 표본이 적으므로, 저자들은 이 과적합이 실질적인 문제가 될 수 있다고 본다.

같은 현상은 DPO 손실에서도 읽힌다. 정책과 기준 정책의 로그비 격차를 다음과 같이 정의한다.

$$
h_{\pi}(y,y') = \log\frac{\pi(y)\,\pi_{\mathrm{ref}}(y')}{\pi(y')\,\pi_{\mathrm{ref}}(y)}
$$

이 값은 $\pi=\pi_{\mathrm{ref}}$이면 0이고, 정책이 기준보다 $y$를 더 밀어줄수록 커진다. 식 (4)를 이 기호로 다시 쓰면 표본 하나의 손실은 $-\log\sigma(\tau h_{\pi}(y_w,y_l))$다. 이 함수는 $h_{\pi}$에 대해 계속 감소하므로 유한한 최소점이 없다. $\tau$는 손실이 줄어드는 속도를 바꿀 뿐 어디서 멈출지를 정하지 않는다.

보상 손실을 끝까지 최소화하는 RLHF라면 보상 차이가 똑같이 발산하므로 약점도 같아야 한다. 저자들은 실제 RLHF가 더 견고할 수 있는 이유를 보상 모델의 과소적합에서 찾는다. 경험적 선호가 0 또는 1뿐이면 최적 보상은 무한대지만, 보상 함수를 정규화하는 실제 학습은 그 값에 도달하지 않는다. 유한하게 눌린 보상이 정책을 $\pi_{\mathrm{ref}}$ 쪽에 붙잡아 두는데, DPO는 보상 학습을 생략하면서 이 간접적인 정규화도 잃는다. 조기 종료로 과적합을 누를 수는 있으나, 저자들은 목적함수 자체를 고치는 쪽을 택한다.

## 항등함수 Ψ가 로그비 격차를 1/τ 안에 가두는 과정

저자들은 DPO의 과적합이 $\Psi$의 비유계성과 보상 함수를 따로 학습하지 않는 점이 겹쳐 생긴다고 정리한다. 보상 학습을 생략하는 장점을 유지하려면 $\Psi$를 유계로 바꾸면 된다. IPO는 $\Psi(q)=q$를 쓴다. 그러면 식 (6)은 평균 승률을 직접 최대화하는 문제가 된다.

$$
\max_{\pi}\; p^{\ast}_{\rho}(\pi\succ\mu) - \tau D_{\mathrm{KL}}(\pi \,\Vert\, \pi_{\mathrm{ref}}) \tag{8}
$$

보상을 $r(y)=p^{\ast}(y\succ\mu)$로 놓고 RLHF로 풀 수도 있지만, 보상 추정과 RL의 비용을 피하려면 선호 데이터에서 바로 계산되는 손실이 필요하다. 논문은 식 (7)의 지수를 $\tau^{-1}g(y)$로 쓰고 두 행동의 확률비를 취한다. 정규화 상수가 소거되어 다음 관계가 남는다.

$$
h^{\ast}(y,y') = \tau^{-1}\bigl(g(y)-g(y')\bigr),
\qquad g(y)=\mathbb{E}_{y'\sim\mu}\left[\Psi\bigl(p^{\ast}(y\succ y')\bigr)\right] \tag{11}
$$

최적 정책을 찾는 일은 모든 쌍에서 $h_{\pi}$를 오른쪽 값에 맞추는 방정식 풀이로 바뀐다. $\Psi$가 항등함수이면 $g(y)=p^{\ast}(y\succ\mu)$이고, 방정식들을 제곱 오차 하나로 묶을 수 있다.

$$
L(\pi)=\mathbb{E}_{y,y'\sim\mu}
\left[\left(
h_{\pi}(y,y') - \frac{p^{\ast}(y\succ\mu)-p^{\ast}(y'\succ\mu)}{\tau}
\right)^2\right] \tag{13}
$$

식 (11)에서 IPO의 정규화가 유지되는 이유도 바로 나온다. $g$가 0과 1 사이의 값이므로 $h^{\ast}$의 절댓값은 $\tau^{-1}$을 넘지 못한다. 따라서 $\tau>0$이 유한하게 고정되어 있으면 $\pi_{\mathrm{ref}}$가 양의 확률을 준 행동은 최적 정책에서도 양의 확률을 갖는다.

행동이 둘뿐인 경우로 식 (11)을 풀면 두 $\Psi$의 차이가 한 줄로 드러난다. $p=p^{\ast}(y\succ y')$이고 같은 행동끼리의 선호 확률을 $1/2$로 두면 다음과 같다.

$$
h^{\ast}_{\text{logit}}(y,y')=\frac{1}{\tau}\log\frac{p}{1-p},
\qquad
h^{\ast}_{\text{IPO}}(y,y')=\frac{1}{\tau}\left(p-\frac{1}{2}\right)
$$

$p=1/2$에서는 둘 다 0이다. $p\to1$이면 앞의 값은 발산하고 뒤의 값은 $1/(2\tau)$에서 멈춘다.

논문의 두 행동 예제가 이 극한에 해당한다. $\mu$와 $\pi_{\mathrm{ref}}$가 균등하고 $p^{\ast}(y_1\succ y_2)=1$이면 $p^{\ast}(y_1\succ\mu)=3/4$, $p^{\ast}(y_2\succ\mu)=1/4$이고, IPO의 최적 정책은 $\pi^{\ast}(y_1)=\sigma(0.5\tau^{-1})$이다. $\tau\to+\infty$이면 균등한 $\pi_{\mathrm{ref}}$로, $\tau\to+0$이면 결정적 정책으로 간다. DPO는 같은 조건에서 $\tau$와 관계없이 $\pi^{\ast}(y_1)=1$로 수렴한다.

## 로짓 이차식으로 증명하는 유일성과 지지집합 조건

$L(\pi^{\ast})=0$이고 $L$은 제곱의 기댓값이라 $\pi^{\ast}$가 전역 최소라는 점은 자명하다. 다른 최소점이 없다는 것은 정리 2가 보장한다. $\mathrm{Supp}(\mu)=\mathrm{Supp}(\pi_{\mathrm{ref}})$를 가정하고 같은 지지집합을 갖는 정책만 고려하면 $L$의 지역·전역 최소는 $\pi^{\ast}$ 하나다.

증명은 정책을 로짓 $s$의 소프트맥스로 매개화하는 데서 시작한다. $h_{\pi}$에 들어가는 $\log\pi(y)-\log\pi(y')$는 $s(y)-s(y')$와 같으므로 소프트맥스의 분모가 소거되고, 손실은 $s$의 이차식이 된다. $J=\mathrm{Supp}(\mu)$일 때 이차항은 다음과 같다.

$$
\sum_{y,y'\in J}\mu(y)\mu(y')\bigl(s(y)-s(y')\bigr)^2 \tag{15}
$$

제곱합이므로 볼록하고, 모든 지역 최소는 전역 최소다. 이 값이 0에서 늘어나지 않는 방향은 모든 로짓에 같은 상수를 더하는 $(1,\dots,1)$뿐이다. 그 방향으로 움직여도 소프트맥스 결과는 그대로이므로, 로짓은 여럿일 수 있어도 정책은 하나로 정해진다.

지지집합 가정을 빼면 결론이 깨진다. 부록 A.2는 $\pi_{\mathrm{ref}}$가 세 행동에 균등하고 $\mu$가 $y_1, y_2$에만 $1/2$씩 확률을 주는 예를 든다. 이때 손실은 다음 제곱에 비례한다.

$$
\left(\tau^{-1}\bigl(p^{\ast}(y_1\succ\mu)-p^{\ast}(y_2\succ\mu)\bigr)-\log\frac{\pi(y_1)}{\pi(y_2)}\right)^2
$$

$y_3$의 확률은 여기에 등장하지 않는다. $\pi(y_1)/\pi(y_2)=\exp\bigl(\tau^{-1}(p^{\ast}(y_1\succ\mu)-p^{\ast}(y_2\succ\mu))\bigr)$만 만족하면 $y_3$에 얼마를 주든 모두 최소점이다. $\mu$가 한 번도 뽑지 않는 행동에는 손실이 아무 제약도 걸지 않는다.

## 평균 승률을 0/1 표본 하나로 대체하는 IPO 손실

식 (13)의 목표값에는 관측할 수 없는 평균 승률이 들어 있다. 논문은 이를 사람의 비교 결과 하나로 바꾼다. $I(y,y')$는 평균이 $p^{\ast}(y\succ y')$인 베르누이 표본이다.

$$
\mathbb{E}_{y,y'\sim\mu}\left[\left(h_{\pi}(y,y')-\tau^{-1}I(y,y')\right)^2\right] \tag{16}
$$

명제 3은 식 (13)과 식 (16)이 $\pi$와 무관한 상수만큼만 다르다고 말한다. 쌍을 고정하고 보면 $I(y,y')$의 기댓값은 $p^{\ast}(y\succ y')$이지 $p^{\ast}(y\succ\mu)-p^{\ast}(y'\succ\mu)$가 아니므로, 두 식은 쌍별로 일치하지 않는다. 일치는 쌍 전체를 평균할 때 생긴다.

제곱을 전개하면 $h_{\pi}^2$ 항은 양쪽이 같으므로 교차항만 비교하면 된다. 논문의 증명을 $u(y)=\log\pi(y)-\log\pi_{\mathrm{ref}}(y)$, $p_y=p^{\ast}(y\succ\mu)$로 줄여 쓰면 $h_{\pi}(y,y')=u(y)-u(y')$이고, 두 교차항은 다음과 같이 정리된다.

$$
\begin{aligned}
\mathbb{E}\left[h_{\pi}(y,y')(p_y-p_{y'})\right]
&= 2\,\mathbb{E}[u(y)p_y]-2\,\mathbb{E}[u(y)]\,\mathbb{E}[p_y]
= \mathbb{E}\left[(2p_y-1)u(y)\right],\\
\mathbb{E}\left[h_{\pi}(y,y')I(y,y')\right]
&= \mathbb{E}[u(y)p_y]-\mathbb{E}[u(y')(1-p_{y'})]
= \mathbb{E}\left[(2p_y-1)u(y)\right]
\end{aligned}
$$

이 계산은 세 조건을 쓴다. $y$와 $y'$가 같은 $\mu$에서 독립으로 뽑혔고, $h_{\pi}$가 두 행동의 항으로 나뉘며, $\mathbb{E}[p_y]=1/2$이다. 두 후보를 서로 다른 정책에서 뽑은 데이터라면 첫 조건이 깨져 이 증명을 그대로 적용할 수 없다.

데이터의 쌍 $(y_w,y_l)$은 순서를 바꿔 두 번 쓸 수 있다. $(y_w,y_l)$에는 $I=1$, $(y_l,y_w)$에는 $I=0$이 대응한다. 저자들은 이 대칭을 이용하면 손실의 분산이 줄어든다고 설명한다. $h_{\pi}(y_l,y_w)=-h_{\pi}(y_w,y_l)$이므로 두 항을 더해 완전제곱으로 묶으면 다음이 된다.

$$
\frac{1}{2}\left[(h-\tau^{-1})^2+h^2\right]
=\left(h-\frac{\tau^{-1}}{2}\right)^2+\frac{\tau^{-2}}{4},
\qquad h=h_{\pi}(y_w,y_l)
$$

상수를 버린 것이 IPO의 최종 손실이다.

$$
\mathbb{E}_{(y_w,y_l)\sim\mathcal{D}}\left[\left(h_{\pi}(y_w,y_l)-\frac{\tau^{-1}}{2}\right)^2\right] \tag{17}
$$

목표값이 $\tau^{-1}$이 아니라 $\tau^{-1}/2$인 것은 두 순서의 목표인 $\tau^{-1}$과 0을 평균했기 때문이다. 알고리즘 1은 $\pi=\pi_{\mathrm{ref}}$에서 출발해 이 손실을 최소화한다. 두 손실을 로그 확률로 옮기면 차이는 마지막 함수 하나에 있다.

```python
import math

def log_ratio_gap(logp_w, logp_l, ref_logp_w, ref_logp_l):
    # h_pi(y_w, y_l): 정책의 로그비에서 기준 정책의 로그비를 뺀 값
    return (logp_w - logp_l) - (ref_logp_w - ref_logp_l)

def ipo_loss(gaps, tau):
    # 식 (17): 격차를 1 / (2 * tau)로 회귀
    target = 1.0 / (2.0 * tau)
    return sum((h - target) ** 2 for h in gaps) / len(gaps)

def dpo_loss(gaps, tau):
    # 식 (4): -log sigmoid(tau * h), 큰 음수 입력에서도 넘치지 않는 형태
    def neg_log_sigmoid(z):
        return max(-z, 0.0) + math.log1p(math.exp(-abs(z)))
    return sum(neg_log_sigmoid(tau * h) for h in gaps) / len(gaps)
```

$h$에 대한 기울기는 DPO가 $-\tau\sigma(-\tau h)$, IPO가 $2(h-\tau^{-1}/2)$이다. DPO의 기울기는 크기가 줄어도 부호가 바뀌지 않는다. IPO는 격차가 목표를 넘으면 부호가 뒤집혀 정책을 기준 쪽으로 되돌린다.

식에서 따라 나오는 구현상의 주의점은 세 가지다.

- **기준 정책 항을 빼면 안 된다.** $\pi_{\mathrm{ref}}$의 로그비를 생략하면 정책의 로그비 자체를 상수로 회귀하게 되어, 기준에서 벗어난 정도를 제어하지 못한다.
- **초기 손실로 구현을 점검할 수 있다.** $\pi=\pi_{\mathrm{ref}}$이면 모든 쌍에서 $h=0$이므로 식 (17)의 값은 $\tau^{-2}/4$여야 한다.
- **$h$의 스케일과 $\tau$는 함께 정해진다.** 목표가 고정된 상수라서, 여러 토큰의 로그 확률을 합칠지 평균할지에 따라 같은 $\tau$의 의미가 달라진다. 논문은 $y$를 이산 행동 하나로 다루며, 실험에서도 이 선택을 비교하지 않는다.

## 관측 선호 두세 개로 학습한 세 행동 밴딧

표본 실험은 문맥 없이 행동 $y_a, y_b, y_c$만 둔다. 정책은 $\theta\in\mathbb{R}^3$의 소프트맥스이고, 학습률 0.01의 Adam으로 18000스텝을 최적화한다. 크기 9의 미니배치를 데이터셋에서 복원 추출하며, 설정마다 시드를 바꿔 10회 반복한 평균과 95% 신뢰구간을 보고한다.

논문은 DPO에는 식 (4), IPO에는 식 (13)의 경험적 손실을 써서 최적 정책을 찾는다고 적는다. 식 (13)에는 직접 관측되지 않는 평균 승률이 들어 있는데, 이를 표본에서 어떻게 추정했는지는 실험 절에 나오지 않는다. 선호 표본에서 바로 계산하도록 유도된 손실은 식 (17)이므로, 아래에서는 두 형태를 함께 따져 본다.

### 모든 상대를 이긴 행동이 있는 D₁

첫 데이터셋은 세 쌍을 한 번씩 비교해 전순서를 이룬다.

$$
\mathcal{D}_1=\{(y_a,y_b),\,(y_b,y_c),\,(y_a,y_c)\}
$$

DPO는 시험한 세 $\tau$(0.1, 0.5, 1.0) 모두에서 $y_a$만 고르는 결정적 정책으로 향했고, $\tau$는 그 정책에 다가가는 속도에만 차이를 만들었다. IPO도 $\tau=0.1$에서는 $y_a$에 확률 대부분을 준다. 정규화를 $\tau=1.0$으로 높이면 $y_a, y_b, y_c$의 확률이 그림에서 읽은 값으로 약 0.45, 0.32, 0.23에 머물러 탐욕적 정책으로 치우치지 않는다.

![D1에서 IPO와 DPO의 행동 확률 학습 곡선](/assets/img/posts/general-theoretical-paradigm-to-understand-learn/figure1.png){: w="700" }
_그림 1. 전순서 데이터 D₁에서 비교한 행동 확률의 학습 곡선. 왼쪽 열이 DPO, 오른쪽 열이 IPO이고 행은 위에서부터 τ = 0.1, 0.5, 1.0이다. 범례의 y₁, y₂, y₃은 본문의 세 행동에 차례로 대응한다._

손실의 모양이 이 결과를 설명한다. 전순서에서는 세 쌍의 격차를 동시에 키울 수 있어 DPO 손실이 유한한 최소점 없이 계속 줄어든다. IPO에서는 $h_{\pi}(y_a,y_c)=h_{\pi}(y_a,y_b)+h_{\pi}(y_b,y_c)$이므로 식 (17)의 세 격차를 모두 $\tau^{-1}/2$에 맞출 수 없고, 최소제곱 해는 다음 절충점이 된다.

$$
h_{\pi}(y_a,y_b)=h_{\pi}(y_b,y_c)=\frac{1}{3\tau},
\qquad
h_{\pi}(y_a,y_c)=\frac{2}{3\tau}
$$

세 행동에 균등한 $\mu$를 두고, 같은 행동끼리의 선호 확률을 앞에서처럼 $1/2$로 놓은 채 관측된 승패로 평균 승률을 계산해 식 (13)에 넣어도 같은 해가 나온다. $\pi_{\mathrm{ref}}$를 균등하다고 두고 이 격차를 확률로 옮기면 그림 1에서 IPO가 머무는 값과 맞는다. 어느 형태로 계산하든 격차는 $\tau^{-1}$에 비례하는 유한한 값에서 멈춘다.

선호가 순환하는 데이터 $\mathcal{D}_2=\{(y_a,y_b),(y_b,y_c),(y_c,y_a)\}$도 가능하지만, 논문은 $\mathcal D_1$에 집중한다. 식 (4)로 보면 순환에서는 세 격차의 합이 0이라 함께 커질 수 없으므로 DPO도 유한한 최소점을 갖는다. DPO의 발산은 관측된 어느 쌍의 격차도 줄이지 않으면서 일부를 계속 키울 수 있는 로짓 방향이 있을 때 생긴다.

### 한 번도 이기지 못한 행동과 D₃

저자들은 반대 상황도 지적한다. 데이터에서 한 번도 이기지 못한 행동이 있으면 DPO가 그 확률을 $\tau$와 무관하게 0으로 보낸다는 것이다. $y_c$가 지는 쌍은 있고 이기는 쌍은 없는 데이터라면 식 (4)에서 바로 확인된다. $\theta_c$를 낮출수록 손실이 계속 줄어들기 때문이다. 행동 공간이 크고 데이터가 적으면 드물게 뽑힌 행동은 승리가 관측되지 않기 쉬우므로, 저자들은 이 경우가 실제 데이터에서 훨씬 흔하다고 본다. 성능 정보가 없는 행동이라면 $\pi_{\mathrm{ref}}$ 근처에 두는 편이 안전하다는 것이 이들의 논지다.

실험에는 $\mathcal{D}_3=\{(y_a,y_b),(y_b,y_a)\}$를 쓰고 $(y_a,y_c)$ 쌍은 관측하지 않은 채로 둔다. 논문은 DPO가 정규화 강도와 관계없이 $\pi_{\mathrm{ref}}$를 무시했고, IPO는 관측되지 않은 행동의 확률을 $\tau$에 따라 점진적으로 낮췄다고 보고한다. 그림 2에서 DPO의 $y_c$ 확률은 세 $\tau$ 모두 0 부근까지 내려간다. IPO의 $y_c$ 확률은 $\tau=0.1$에서는 0에 가깝지만, $\tau$가 커질수록 출발점인 1/3에 더 가깝게 남는다.

![D3에서 IPO와 DPO의 행동 확률 학습 곡선](/assets/img/posts/general-theoretical-paradigm-to-understand-learn/figure2.png){: w="700" }
_그림 2. D₃에서 비교한 행동 확률의 학습 곡선. 열과 행의 배치는 그림 1과 같다. 실험 설명의 18000스텝과 달리 곡선은 약 12000스텝에서 끝난다._

이 곡선은 논문에 적힌 $\mathcal D_3$만으로는 설명되지 않는다. $\mathcal D_3$에는 $y_c$가 들어간 쌍이 없다. 관측된 쌍만으로 계산하면 식 (4), 식 (13), 식 (17)은 모두 $h_{\pi}(y_a,y_b)$의 함수다. 방향이 반대인 두 관측이 맞서므로 최소점은 세 식에서 똑같이 $h_{\pi}(y_a,y_b)=0$이고, 이 조건만 지키면 $y_c$에 얼마를 주든 최소점이 된다. 부록 A.2가 다룬 지지집합 불일치와 같은 비유일성이다.

이때 어느 최소점에 도달하는지는 출발점이 정한다. 그림 2의 곡선은 모두 1/3에서 시작한다. $\theta_c$에는 기울기가 걸리지 않고, $\theta_a$와 $\theta_b$에 걸리는 기울기는 크기가 같고 부호가 반대이므로 Adam의 갱신도 서로 상쇄된다. 따라서 $y_a$와 $y_b$의 확률이 같아지면 $y_c$의 확률도 1/3이어야 한다. 그림에서는 $y_a$와 $y_b$가 거의 겹친 채 함께 오르고 $y_c$만 내려간다.

IPO가 머무는 값에서 단서를 얻을 수 있다. 그림에서 읽으면 $\tau=1.0$일 때 $y_a$와 $y_b$는 약 0.38, $y_c$는 약 0.23이고, $\tau=0.5$일 때는 약 0.42와 약 0.15다. $\pi_{\mathrm{ref}}$를 균등하다고 두면 두 확률의 로그비가 곧 $h_{\pi}(y_a,y_c)$이며, 두 경우 모두 $1/(2\tau)$에 가깝다. 이는 식 (17)의 데이터에 $y_c$가 지는 쌍을 더했을 때, 또는 균등한 $\mu$를 둔 식 (13)에서 $y_c$의 비교를 모두 패배로 채웠을 때의 해와 같다. 그래서 그림 2의 실험에는 본문에 적힌 두 쌍 외에 $y_c$가 지는 것으로 처리된 비교가 있었다고 해석할 수 있다. 논문은 이 차이를 설명하지 않으므로, 그림 2는 관측이 전혀 없는 행동보다 지기만 한 행동에 대한 결과로 읽는 편이 안전하다.

## 밴딧 증거가 언어모델 학습까지 닿지 않는 지점

저자들은 결론에서 이 최소한의 실험이 표본 선호 학습에 IPO가 DPO보다 적합함을 보이기에 충분하다고 쓰면서, 언어모델을 사람의 선호 데이터로 학습하는 규모의 실험은 향후 과제로 남긴다. 직접 확인된 것은 행동이 세 개이고 관측 선호가 몇 개뿐인 조건에서 두 손실이 어떻게 다르게 움직이는가다. RLHF가 보상의 과소적합 덕분에 더 견고하다는 설명도 표본 실험의 비교 대상에는 들어 있지 않다.

정리 2의 적용 범위도 좁게 읽어야 한다. 볼록성은 행동마다 로짓을 자유롭게 정할 수 있는 정책 공간에서 성립하며, 신경망 파라미터에 대한 볼록성을 뜻하지 않는다. 또한 정리는 모집단 손실 식 (13)에 대한 것이다. 유한한 데이터에서는 논문에 적힌 $\mathcal D_3$의 $y_c$처럼 다른 행동과 비교로 이어지지 않은 행동의 상대적 확률이 손실로 정해지지 않는다. 행동 공간이 큰 언어모델에서는 이런 행동의 확률이 초기화와 모델의 일반화에 맡겨지므로, 알고리즘 1이 $\pi_{\mathrm{ref}}$에서 출발한다는 조건이 실질적인 의미를 갖는다고 해석할 수 있다.

항등함수를 택한 데 따른 대가도 식에 나타난다. 로짓 $\Psi$와 BT 모델의 조합에서는 $g(y)-g(y')=r(y)-r(y')$라서 $\mu$가 사라지지만, IPO의 $p^{\ast}(y\succ\mu)$는 어떤 상대와 비교했는지에 의존한다. 행동이 셋 이상이면 같은 사람 선호에서도 데이터를 만든 $\mu$에 따라 최적 정책이 달라질 수 있다. 격차에 상한이 있다는 성질은 과적합을 막는 동시에, 확실한 선호를 정책에 반영하는 정도까지 $\tau$로 제한한다. IPO에서 $\tau$는 그 한계를 실제로 정하는 값이므로, DPO에서 쓰던 $\tau$를 그대로 옮기면 같은 강도의 정규화를 기대하기 어렵다.
