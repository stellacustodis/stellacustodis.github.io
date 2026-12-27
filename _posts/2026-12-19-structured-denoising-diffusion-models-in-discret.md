---
title: "Structured Denoising Diffusion Models in Discrete State-Spaces"
seo_title: "D3PM 논문 리뷰: 텍스트와 이미지를 위한 이산 확산 모델"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/structured-denoising-diffusion-models-in-discret/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, discrete-diffusion, generative-model, text-generation]
description: "범주형 데이터에 전이 행렬을 반복해 곱하는 이산 확산 모델 D3PM을 정리한다. uniform·absorbing·이산화 가우시안·임베딩 최근접 전이와 보조 교차 엔트로피 손실이 text8·LM1B·CIFAR-10에서 낸 차이를 함께 살핀다."
related: [ddpm, improved-ddpm, unsupervised-learning-using-nonequilibrium-therm, bert-pre-training-of-deep-bidirectional-transfor, score-sde]
paper:
  authors: "Jacob Austin, Daniel D. Johnson, Jonathan Ho, Daniel Tarlow, Rianne van den Berg"
  venue: "NeurIPS 2021"
  presentation: "Poster"
  institutions: ["Google Research", "Microsoft Research"]
  code: "https://github.com/google-research/google-research/tree/master/d3pm"
---

Structured Denoising Diffusion Models in Discrete State-Spaces는 이산 데이터용 확산 모델인 D3PM(Discrete Denoising Diffusion Probabilistic Models)을 제안한다. 연속 공간의 가우시안 노이즈 대신, 범주형 변수에 전이 행렬(transition matrix) $Q_t$를 반복해서 곱해 데이터를 손상시킨다. 이 행렬에 [MASK] 흡수 상태, 순서형 값을 위한 이산화 가우시안, 토큰 임베딩 최근접 이웃 같은 구조를 넣어 기존 multinomial diffusion의 균일 전이를 일반화한다. 논문은 변분 하한에 $x_0$ 교차 엔트로피를 더한 손실도 함께 제안하고, text8·LM1B·CIFAR-10 실험으로 전이 행렬의 선택이 이미지와 텍스트 영역에서 성능 향상으로 이어지는 중요한 설계 결정임을 보인다. 흡수 상태 확산을 매개로 [BERT](/posts/bert-pre-training-of-deep-bidirectional-transfor/), 자기회귀 모델, 마스크 언어 모델과의 관계도 정리한다.

## 원-핫 행벡터와 전이 행렬로 다시 쓴 순방향 과정

확산 모델(diffusion model)은 데이터 $x_0\sim q(x_0)$에 고정된 순방향 과정(forward process) $q(x_{1:T}\mid x_0)=\prod_{t=1}^{T}q(x_t\mid x_{t-1})$를 적용한다. 그 결과 점점 노이즈가 많아지는 잠재 변수 $x_1,\dots,x_T$가 만들어진다. 학습하는 역방향 과정(reverse process) $p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^{T}p_\theta(x_{t-1}\mid x_t)$는 이 손상을 되돌린다. 학습 목표는 음의 로그우도에 대한 변분 상한(variational upper bound)이다.

$$
L_{\mathrm{vb}}=\mathbb{E}_{q(\boldsymbol{x}_0)}\Bigg[\underbrace{D_{\mathrm{KL}}[q(\boldsymbol{x}_T\mid\boldsymbol{x}_0)\,\Vert\,p(\boldsymbol{x}_T)]}_{L_T}+\sum_{t=2}^{T}\underbrace{\mathbb{E}_{q(\boldsymbol{x}_t\mid\boldsymbol{x}_0)}\big[D_{\mathrm{KL}}[q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0)\,\Vert\,p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)]\big]}_{L_{t-1}}\underbrace{-\,\mathbb{E}_{q(\boldsymbol{x}_1\mid\boldsymbol{x}_0)}[\log p_\theta(\boldsymbol{x}_0\mid\boldsymbol{x}_1)]}_{L_0}\Bigg]
\tag{1}
$$

$L_T$는 순방향 과정이 끝난 시점의 분포와 사전분포 $p(x_T)$의 차이다. 여러 순방향 과정에서 $q(x_t\mid x_0)$는 $t\to\infty$일 때 $x_0$와 무관한 정상분포(stationary distribution) $\pi(x)$로 수렴한다. 따라서 $T$를 충분히 크게 잡고 $p(x_T)=\pi$로 두면, 데이터 분포와 상관없이 $L_T$가 0에 가까워진다. 사전분포를 고정하면 이 항은 $\theta$와 무관한 상수다. $L_{t-1}$은 $x_0$를 알 때의 참 사후분포(posterior)와 학습한 역방향 한 스텝 사이의 KL이다. $L_0$는 마지막 스텝의 복원 음의 로그우도(negative log-likelihood)다.

역방향 분포의 형태를 고르는 근거는 극한에 있다. $T\to\infty$이면 참 사후분포 $q(x_{t-1}\mid x_t)$가 완전히 조건부 독립이 된다는 의미에서, 순방향과 역방향이 같은 함수 형태를 공유한다. 그래서 $p_\theta(x_{t-1}\mid x_t)$를 순방향과 같은 분포족의 조건부 독립 분포로 둔다. 이 극한은 연속 공간의 가우시안 $q$에서는 확률미분방정식에, 이산 상태 공간에서는 마르코프 점프 과정(Markov jump process)에 해당한다.

$q(x_t\mid x_{t-1})$는 이론상 무엇이든 될 수 있다. 다만 $p_\theta$를 효율적으로 학습하려면 다음 두 조건이 필요하다.

1. 임의의 $t$에서 $q(x_t\mid x_0)$로부터 $x_t$를 바로 뽑을 수 있어야 한다. 그래야 시간 스텝을 무작위로 골라 각 $L_{t-1}$ 항을 확률적 경사하강법으로 따로 최적화할 수 있다.
2. 순방향 사후분포 $q(x_{t-1}\mid x_t,x_0)$를 식으로 계산할 수 있어야 한다. 그래야 $L_{t-1}$의 KL을 구할 수 있다.

연속 공간의 가우시안 확산에서는 $q(x_t\mid x_0)$와 사후분포가 모두 가우시안이어서 두 조건이 성립하고, KL도 해석적으로 계산된다. 이산 상태 공간의 확산은 Sohl-Dickstein et al.이 이진 변수로 처음 도입했고, Hoogeboom et al.이 균일 전이 확률을 쓰는 범주형 변수로 확장했다. Song et al.도 보충자료에서 같은 확장을 유도했지만 실험은 하지 않았다. 논문은 이산 확산이 텍스트와 이미지 분할 영역에서 시도되었지만, 대규모 텍스트·이미지 생성에서 경쟁력 있는 모델로 입증된 적은 없다고 정리하고 거기서 출발한다. D3PM은 이산 데이터를 연속 공간으로 완화하거나 임베딩하지 않는다. 대신 위의 두 조건을 범주형 변수에서 직접 만족시키는 일반 틀을 세운다.

$K$개 범주를 갖는 스칼라 이산 변수 $x_t, x_{t-1}$의 순방향 전이 확률은 $K\times K$ 행렬로 쓸 수 있다: $[\boldsymbol{Q}_t]_{ij}=q(x_t=j\mid x_{t-1}=i)$. 범주값 $x$의 원-핫 행벡터를 $\boldsymbol{x}$로 쓰면 다음과 같다.

$$
q(\boldsymbol{x}_t\mid\boldsymbol{x}_{t-1})=\mathrm{Cat}(\boldsymbol{x}_t;\ \boldsymbol{p}=\boldsymbol{x}_{t-1}\boldsymbol{Q}_t)
\tag{2}
$$

$\mathrm{Cat}(\boldsymbol{x};\boldsymbol{p})$는 원-핫 행벡터 $\boldsymbol{x}$에 대한 범주분포이고, 확률은 행벡터 $\boldsymbol{p}$로 주어진다. $x_{t-1}=i$의 원-핫 벡터에 $\boldsymbol{Q}_t$를 곱하면 $i$번째 행이 선택되므로, 각 행은 그 상태에서 다음 상태로 가는 분포가 된다. 이 행렬은 이미지의 각 픽셀, 시퀀스의 각 토큰에 독립적으로 적용되고 $q$도 그 차원들에 대해 분해된다. 그래서 이후의 식은 원소 하나에 대해 쓴다.

마르코프 사슬을 $t$번 이어 붙이면 $x_0$에서 $x_t$로 가는 분포는 단계별 행렬의 누적곱 $\overline{\boldsymbol{Q}}_t$로 주어진다.

$$
q(\boldsymbol{x}_t\mid\boldsymbol{x}_0)=\mathrm{Cat}\big(\boldsymbol{x}_t;\ \boldsymbol{p}=\boldsymbol{x}_0\overline{\boldsymbol{Q}}_t\big),\qquad \overline{\boldsymbol{Q}}_t=\boldsymbol{Q}_1\boldsymbol{Q}_2\cdots\boldsymbol{Q}_t
$$

이 누적곱이 있으면 중간 스텝을 거치지 않고 임의의 $t$에서 $x_t$를 뽑을 수 있으므로 조건 1이 충족된다.

조건 2의 사후분포는 베이즈 규칙으로 얻는다. 순방향 과정의 마르코프 성질에 따라 $q(x_t\mid x_{t-1},x_0)=q(x_t\mid x_{t-1})$이므로, 식 (2)와 위 주변분포를 대입하면 $x_{t-1}$의 $K$개 값에 대한 벡터로 정리된다.

$$
q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0)=\frac{q(\boldsymbol{x}_t\mid\boldsymbol{x}_{t-1},\boldsymbol{x}_0)\,q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_0)}{q(\boldsymbol{x}_t\mid\boldsymbol{x}_0)}
=\mathrm{Cat}\!\left(\boldsymbol{x}_{t-1};\ \boldsymbol{p}=\frac{\boldsymbol{x}_t\boldsymbol{Q}_t^{\top}\odot\boldsymbol{x}_0\overline{\boldsymbol{Q}}_{t-1}}{\boldsymbol{x}_0\overline{\boldsymbol{Q}}_t\,\boldsymbol{x}_t^{\top}}\right)
\tag{3}
$$

분자의 첫 인수 $\boldsymbol{x}_t\boldsymbol{Q}_t^{\top}$의 $i$번째 원소는 $[\boldsymbol{Q}_t]_{i,x_t}$다. 즉 $x_{t-1}=i$에서 관측된 $x_t$로 넘어올 확률이며, 우도 역할을 한다. 두 번째 인수 $\boldsymbol{x}_0\overline{\boldsymbol{Q}}_{t-1}$는 $x_0$에서 $t-1$ 스텝 뒤의 상태 분포이며, 사전분포 역할을 한다. 둘을 원소별로 곱하고 $i$에 대해 합하면 $\sum_i[\boldsymbol{Q}_t]_{i,x_t}[\boldsymbol{x}_0\overline{\boldsymbol{Q}}_{t-1}]_i=[\boldsymbol{x}_0\overline{\boldsymbol{Q}}_t]_{x_t}$가 된다. 이 값이 분모 $\boldsymbol{x}_0\overline{\boldsymbol{Q}}_t\boldsymbol{x}_t^{\top}=q(x_t\mid x_0)$이므로 분모는 정규화 상수다. 역방향 과정도 픽셀·토큰마다 조건부 독립으로 두면, $L_{t-1}$의 KL은 위치마다 $K$개 값에 대한 합으로 계산된다.

남는 비용은 누적곱이다. $Q_t$의 종류에 따라 $\overline{\boldsymbol{Q}}_t$를 닫힌 형태로 구하거나 모든 $t$에 대해 미리 계산해 둔다. 미리 계산하면 $K\times K$ 행렬을 $T$개 다뤄야 하고, 논문은 $K$와 $T$가 모두 크면 이것이 감당하기 어려울 수 있다고 지적한다. 범주 수가 많을 때 누적곱을 효율적으로 계산하는 방법은 부록 A.4에서 다룬다.

## uniform·absorbing·이산화 가우시안·임베딩 최근접 전이 행렬

연속 확산에서는 사실상 가산 가우시안 노이즈만 주로 연구되었다. 반면 D3PM에서는 $Q_t$를 고르는 것만으로 손상 과정과 학습할 복원 과정을 설계할 수 있다. 제약은 두 가지다. 확률 질량을 보존하도록 $Q_t$의 각 행 합이 1이어야 하고, 누적곱 $\overline{\boldsymbol{Q}}_t$의 행이 $t$가 커질 때 알려진 정상분포로 수렴해야 한다. 이를 최소한의 제약으로 보장하는 조건은 부록 A.1에 있다. 정상분포를 모르면 학습하는 사전분포 $p_\theta(x_T)$를 쓴다. 논문은 이것이 다음 구성과 같다고 설명한다. $x_T$를 무시하고 결정적인 $x_{T+1}$을 내는 랭크 1 행렬 $Q_{T+1}$을 순방향 끝에 덧붙이고, 역방향 스텝 $p_\theta(x_T\mid x_{T+1})=p_\theta(x_T)$를 학습하는 것이다.

논문은 이미지와 텍스트를 포함한 실제 이산 데이터 대부분에서 도메인 구조를 $Q_t$에 넣는 편이 타당하다고 주장하고, 다음 네 종류를 다룬다. 각 행렬의 세부 정의는 부록 A.2에 있다.

| 전이 행렬 | 전이 방식 | 정상분포 | 사용한 실험 |
|---|---|---|---|
| uniform | 다른 모든 상태로 가는 전이 확률이 같다. 이중 확률 행렬이고 모든 원소가 양수다 | 균일 | text8, LM1B, CIFAR-10 |
| absorbing | 그대로 남거나 확률 $\beta_t$로 [MASK]가 된다 | [MASK]에 질량 전부 | text8, LM1B, CIFAR-10 |
| 이산화 가우시안 | 이산화·절단한 가우시안을 쓰며, 가까운 값으로 더 높은 확률로 이동한다. 이중 확률이 되도록 정규화한다 | 균일 | CIFAR-10 |
| 토큰 임베딩 최근접 (NN) | 임베딩이 비슷한 토큰 사이에서 더 자주 이동한다. 이중 확률 행렬이다 | 균일 | text8, LM1B |

uniform은 Hoogeboom et al.이 제안한 행렬 $\boldsymbol{Q}_t=(1-\beta_t)\boldsymbol{I}+\beta_t\mathbb{1}\mathbb{1}^{\top}/K$($\beta_t\in[0,1]$)다. $\mathbb{1}$은 모든 원소가 1인 $K$차원 열벡터다. 이 행렬은 확률 $1-\beta_t$로 제자리에 머물고, 확률 $\beta_t$로 $K$개 범주 중 하나를 균일하게 고른다. 행 합이 $(1-\beta_t)+\beta_t=1$이고 행렬이 대칭이므로 열 합도 1인 이중 확률 행렬(doubly stochastic matrix)이다. 열 합이 1이면 균일 행벡터 $(1/K,\dots,1/K)$에 곱해도 같은 벡터가 나온다. 논문은 이 행렬이 이중 확률이고 원소가 모두 양수라는 점을 근거로 정상분포가 균일하다고 쓴다. 이산화 가우시안과 임베딩 최근접 행렬도 이중 확률이 되도록 만들어 같은 균일 정상분포를 유지한다.

absorbing은 BERT의 성공과 텍스트의 조건부 마스크 언어 모델(Conditional Masked Language Model, CMLM) 연구에서 착안한 행렬이다. uniform처럼 범주 사이의 관계를 가정하지 않지만, 손상된 토큰이 원래 토큰과 구별된다는 점이 uniform과 다르다. 이미지에서는 회색 픽셀을 [MASK] 흡수 토큰으로 재사용하며, CIFAR-10 실험에서는 흡수 상태를 R, G, B 값 128에 두었다.

이산화 가우시안은 순서형 데이터에서 연속 확산을 흉내 내려는 행렬로, 양자화된 이미지처럼 값의 크기 순서가 있는 데이터를 겨냥한다. 임베딩 최근접 행렬은 다른 동기에서 나왔다. 텍스트에는 순서 구조가 없지만 "dog"와 "cat"처럼 의미가 가까운 단어 쌍이 있을 수 있으므로, 단어 임베딩 공간의 유사도로 순방향 과정을 유도한다. 논문은 이 행렬을 D3PM 틀의 일반성을 보이는 예시로 제시한다. 텍스트 실험의 D3PM NN은 토큰 임베딩 공간의 최근접 이웃으로 균일하게 전이하는 모델이다. 누적곱은 uniform과 absorbing에서 닫힌 형태로 구하고(부록 A.4.1), 나머지는 미리 계산한다.

![양자화한 swiss roll에 uniform, 이산화 가우시안, 흡수 상태 순방향 과정을 적용한 샘플과 대응하는 전이 행렬 Q, 학습한 이산화 가우시안 역방향 과정의 샘플](/assets/img/posts/structured-denoising-diffusion-models-in-discret/figure1.jpg){: w="700" }
_그림 1. 각 점은 2차원 범주형 변수다. 위 줄은 세 전이 행렬로 같은 데이터를 t=T/2까지 손상시킨 결과와 각 행렬을 나란히 보여 주고, 아래 줄은 학습한 이산화 가우시안 역방향 과정이 정상분포에서 출발해 만든 샘플이다._

## 상호정보량을 선형으로 줄이는 노이즈 스케줄과 흡수 상태의 특수해

전이 행렬마다 맞는 노이즈 스케줄이 다르다. 이산화 가우시안에서는 이산화하기 전에 가우시안의 분산을 선형으로 키운다. 이때 단계별 $Q_t$의 선형 스케줄은 누적곱에서는 비선형적인 누적 노이즈가 된다. uniform에서는 Nichol and Dhariwal이 도입하고 Hoogeboom et al.이 이산 확산에 맞게 바꾼 코사인 스케줄을 쓴다. 이 스케줄은 누적 전이 확률을 코사인 함수로 정한다.

임베딩 기반 행렬처럼 일반적인 $Q_t$에는 기존 스케줄을 바로 적용하기 어렵다. 논문은 $x_t$와 $x_0$ 사이의 상호정보량(mutual information)을 0까지 선형으로 보간하는 스케줄, 즉 $I(x_t;x_0)\approx(1-t/T)H(x_0)$가 되도록 하는 스케줄을 제안한다. 논문에 따르면 흡수 상태 D3PM에서는 이 스케줄이 Sohl-Dickstein et al.이 베르누이 확산에 제안한 $\beta_t=(T-t+1)^{-1}$ 스케줄과 정확히 일치한다(부록 A.7).

이 일치는 흡수 상태의 정의만으로 확인할 수 있다. $\beta_s$는 스텝 $s$에서 토큰이 [MASK]로 넘어갈 확률이다. 따라서 $t$ 스텝 뒤에도 원래 토큰이 남아 있을 확률은 $\prod_{s=1}^{t}(1-\beta_s)$다. 여기에 $\beta_s=(T-s+1)^{-1}$을 넣어 전개하면 이웃한 분자와 분모가 소거된다.

$$
\prod_{s=1}^{t}\frac{T-s}{T-s+1}=\frac{T-1}{T}\cdot\frac{T-2}{T-1}\cdots\frac{T-t}{T-t+1}=1-\frac{t}{T}
$$

[MASK]가 데이터에 나오지 않는 별도 범주이고 마스킹 여부가 토큰 값과 무관하다고 하자. 그러면 $x_t$는 확률 $1-t/T$로 $x_0$를 그대로 드러내고, 나머지 확률로는 $x_0$에 대한 정보를 전혀 주지 않는다. 따라서 $H(x_0\mid x_t)=(t/T)H(x_0)$이고 $I(x_t;x_0)=(1-t/T)H(x_0)$가 되어, 논문의 근사식이 이 경우에는 등식으로 성립한다. 같은 계산에서 $\beta_T=1$이므로 마지막 스텝에서 남은 토큰이 모두 [MASK]가 된다. 정상분포가 [MASK]에 전부 몰려 있다는 성질과 맞물려, 사전분포를 [MASK]로 두면 $L_T$가 0이 된다.

이 계산은 [MASK]가 별도 범주라는 전제에 기댄다. 이미지에서는 회색 픽셀을 [MASK]로 재사용하므로 이 전제가 그대로 성립하지 않는다. CIFAR-10 실험도 이 스케줄을 상호정보량 스케줄로 소개하지 않는다. Sohl-Dickstein et al.의 스케줄로 명시하고, 흡수 상태에 있을 확률을 시간에 따라 선형으로 늘리는 스케줄로 설명한다.

이 절에 쓰인 식의 유도는 [이산 확산과 연속시간 마르코프 연쇄](/posts/math-discrete-diffusion/)에서 다룬다.

## x_0 예측을 사후분포로 감싸는 역방향 매개변수화

신경망 $\mathrm{nn}_\theta(x_t)$로 $p_\theta(x_{t-1}\mid x_t)$의 로짓을 직접 출력할 수도 있다. 논문은 Ho et al.과 Hoogeboom et al.을 따라, 신경망이 $\tilde p_\theta(\tilde x_0\mid x_t)$의 로짓을 출력하고 이를 순방향 분포와 결합하는 방식을 택한다. 합은 $\tilde x_0$의 원-핫 표현 $K$개에 대해 취한다.

$$
p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)\propto\sum_{\tilde{\boldsymbol{x}}_0}q(\boldsymbol{x}_{t-1},\boldsymbol{x}_t\mid\tilde{\boldsymbol{x}}_0)\,\tilde p_\theta(\tilde{\boldsymbol{x}}_0\mid\boldsymbol{x}_t)
\tag{4}
$$

이 $x_0$ 매개변수화에서는 $\tilde p_\theta$가 원래 값 $x_0$에 질량을 모두 두면 $p_\theta(x_{t-1}\mid x_t)\propto q(x_{t-1},x_t\mid x_0)$가 된다. 이는 참 사후분포와 같으므로 $L_{t-1}$의 KL이 0이 된다. 논문이 드는 또 하나의 동기는 희소 패턴(sparsity pattern)이다. 마르코프 성질에 따라 $q(x_{t-1},x_t\mid\tilde x_0)=q(x_t\mid x_{t-1})\,q(x_{t-1}\mid\tilde x_0)$이므로, 식 (4)의 모든 항에 $q(x_t\mid x_{t-1})$가 곱해진다. 그래서 $Q_t$에서 $x_{t-1}\to x_t$ 전이 확률이 0인 $x_{t-1}$은 $\tilde p_\theta$가 무엇을 출력하든 확률 0을 받는다. 논문은 최적 역방향 과정이 $q(x_t\mid x_{t-1})$가 0이 아닌 상태만 고려한다는 점을 식 (3)의 분해에서 읽어 낸다. 따라서 $Q_t$의 희소 패턴이 이상적인 역방향 전이의 희소 패턴을 정하고, 식 (4)는 이 패턴을 자동으로 지킨다.

구현에서는 식 (4)를 $x_{t-1}$에 대한 벡터로 한 번에 계산한다. $\tilde{\boldsymbol p}_\theta$를 $k$번째 원소가 $\tilde p_\theta(\tilde x_0=k\mid x_t)$인 $K$차원 행벡터로 두자. $q(x_{t-1}=j,x_t\mid\tilde x_0=k)=[\overline{\boldsymbol{Q}}_{t-1}]_{kj}[\boldsymbol{Q}_t]_{j,x_t}$이고 $k$에 대한 가중합은 선형이다. 따라서 결과는 식 (3)의 분자에서 $\boldsymbol{x}_0$ 자리에 $\tilde{\boldsymbol p}_\theta$를 넣은 형태가 된다.

$$
p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)\propto\boldsymbol{x}_t\boldsymbol{Q}_t^{\top}\odot\tilde{\boldsymbol{p}}_\theta\overline{\boldsymbol{Q}}_{t-1}
$$

여기서 틀리기 쉬운 지점이 있다. 합 안에 들어가는 것은 결합분포 $q(x_{t-1},x_t\mid\tilde x_0)=q(x_{t-1}\mid x_t,\tilde x_0)\,q(x_t\mid\tilde x_0)$다. 사후분포 $q(x_{t-1}\mid x_t,\tilde x_0)$를 $\tilde p_\theta$로 그대로 평균하면 후보 $\tilde x_0$마다 가중치가 $q(x_t\mid\tilde x_0)$만큼 달라져, 식 (4)와 다른 분포가 나온다. 아래 코드는 위치 하나에서 $t\ge 2$인 $L_{t-1}$ 항을 계산하는 흐름이다. 배열 연산은 NumPy식 인덱싱과 행렬곱을 가정하며, `one_hot`과 `log`는 원-핫 벡터 생성과 원소별 로그를 뜻한다.

```python
def reverse_probs(x_t, Q_t, Qcum_prev, p0):
    """식 (4)를 위치 하나에서 계산한다. t >= 2.
    x_t       : 현재 상태의 범주 번호 (int)
    Q_t       : [K, K], Q_t[i, j] = q(x_t = j | x_{t-1} = i)
    Qcum_prev : [K, K], 누적곱 Q_1 Q_2 ... Q_{t-1}
    p0        : [K], x_0에 대한 분포
                one-hot(x_0)이면 참 사후분포 q(x_{t-1} | x_t, x_0),
                신경망 출력의 softmax이면 p_theta(x_{t-1} | x_t)
    """
    like = Q_t[:, x_t]        # [K] x_{t-1}=i에서 관측된 x_t로 올 확률 = x_t Q_t^T
    prior = p0 @ Qcum_prev    # [K] sum_k p0[k] * (Q_1 ... Q_{t-1})[k, :]
    unnorm = like * prior     # [K]
    return unnorm / unnorm.sum()


def kl_term(x0, x_t, Q_t, Qcum_prev, p_tilde):
    q_post = reverse_probs(x_t, Q_t, Qcum_prev, one_hot(x0))
    p_rev = reverse_probs(x_t, Q_t, Qcum_prev, p_tilde)
    nz = q_post > 0           # q가 0인 칸은 KL에 기여하지 않는다
    return (q_post[nz] * (log(q_post[nz]) - log(p_rev[nz]))).sum()
```

학습 스텝 하나는 다음 순서로 진행된다. 식 (1)에서 $L_{t-1}$ 합은 $t=2$부터이고 $t=1$은 $L_0$ 항이므로, 4번에서 두 경우를 나눈다.

```text
1. 데이터 x_0와 시간 t를 무작위로 뽑는다.
2. 각 위치에서 x_0 (Q_1 ... Q_t) 행의 범주분포로 x_t를 뽑는다.          # 조건 1
3. nn_theta(x_t)의 로짓에서 위치별 p~_theta(x~_0 | x_t)를 얻는다.
4. t >= 2이면 위치별 kl_term을 더해 L_{t-1}을 구한다.                     # 조건 2, 식 (4)
   t = 1이면 L_0 = -log p_theta(x_0 | x_1)을 구한다.                        # 식 (1)
5. L_lambda를 쓰면 -log p~_theta(x_0 | x_t)에 lambda를 곱해 더한다.       # 식 (5)
```

같은 구조는 추론에서 여러 스텝을 건너뛸 때도 쓰인다. 결합분포를 $q(x_{t-k},x_t\mid\tilde x_0)$로 바꾸면 $p_\theta(x_{t-k}\mid x_t)$를 한 번에 예측할 수 있다. 텍스트 실험은 이 매개변수화 덕분에 $T=1000$으로 학습하고도 더 적은 스텝으로 평가한다. 마르코프 성질로 풀면 우도 쪽에는 구간 곱 $\boldsymbol{Q}_{t-k+1}\cdots\boldsymbol{Q}_t$가 들어가므로, $\overline{\boldsymbol{Q}}_t$만 저장해 두었다면 이 구간 곱을 따로 구해야 한다. 누적곱이 밀집 행렬이면 위치마다 $K\times K$ 행렬-벡터 곱이 필요하다는 점도 비용에 반영해야 한다.

순서형 이산 데이터에서는 $\tilde p_\theta$의 로짓을 신경망이 직접 출력하는 대신, 절단된 이산화 로지스틱 분포(truncated discretized logistic distribution)로 확률을 모델링할 수도 있다(부록 A.8). 논문은 이 방식이 역방향 모델에 순서형 귀납 편향(inductive bias)을 더해 이미지의 FID와 로그우도를 개선한다고 보고한다.

## 변분 하한에 x_0 교차 엔트로피를 더한 손실 L_λ

Sohl-Dickstein et al.의 원래 확산 모델은 식 (1)의 $L_{\mathrm{vb}}$로 학습했다. 이후 Ho et al.은 변분 하한을 재가중한 $L_{\mathrm{simple}}$을 썼고, Nichol and Dhariwal은 평균과 분산을 각각 다른 항으로 학습하는 $L_{\mathrm{hybrid}}=L_{\mathrm{simple}}+\lambda L_{\mathrm{vb}}$를 썼다. D3PM은 $x_0$ 매개변수화의 출력이 매 시간 스텝에서 데이터 $x_0$를 잘 예측하도록 보조 노이즈 제거 항을 더한다.

$$
L_\lambda=L_{\mathrm{vb}}+\lambda\,\mathbb{E}_{q(\boldsymbol{x}_0)}\mathbb{E}_{q(\boldsymbol{x}_t\mid\boldsymbol{x}_0)}\big[-\log\tilde p_\theta(\boldsymbol{x}_0\mid\boldsymbol{x}_t)\big]
\tag{5}
$$

보조 항은 $t=1$에서의 교차 엔트로피 $L_0$와 닮아서, Ho et al.식 KL 재가중의 하나로 보일 수 있다. 논문은 감독 신호가 어디에 걸리는지에서 차이를 찾는다. $L_{\mathrm{vb}}$의 어떤 재가중도 $\tilde p_\theta$를 식 (4)의 합을 거친 $p_\theta(x_{t-1}\mid x_t)$로만 평가한다. 반면 $L_\lambda$의 보조 항은 $\tilde p_\theta$를 직접 감독한다. $x_0$를 고정하면 KL 항과 보조 항은 모두 $\tilde p_\theta$가 $x_0$에 질량을 전부 둘 때 최소가 된다. 그러나 $q$에 따라서는 $x_0$와 다른 $\tilde x_0$ 설정이 같은 $p_\theta(x_{t-1}\mid x_t)$를 만들 수 있다. 그 경우 KL 항은 두 예측을 구별하지 못하지만 보조 항은 구별한다. 논문은 이 손실로 학습했을 때 이미지 샘플 품질이 좋아졌다고 보고한다.

$\lambda$의 효과는 데이터와 전이 행렬에 따라 달랐다.

| 데이터 | 결과 |
|---|---|
| text8 | absorbing은 $L_{\lambda=0.01}$이 가장 좋았고, uniform은 $L_{\mathrm{vb}}$가 더 좋았다 |
| LM1B | absorbing은 $L_{\lambda=0.01}$이 가장 좋았고, 다른 모델은 이 손실로 성능이 떨어졌다 |
| CIFAR-10 | absorbing과 이산화 가우시안 모두 $\lambda=0.001$이 가장 좋았다 |

CIFAR-10에서는 더 큰 $\lambda$와 보조 항만 쓴 학습도 시험했다. 학습 초반 성능은 더 빨리 올랐지만, $\lambda$가 클수록 NLL이 더 높은 값에서 정체했고 FID는 다시 나빠지기 시작했다. 논문은 $L_\lambda$가 성능을 높이는 이유에 대한 한 가지 설명으로 그래디언트 노이즈를 든다. 교차 엔트로피 항은 시간 스텝 $t$에 따라 그래디언트 노이즈가 덜 변하는 반면, Nichol and Dhariwal이 보였듯 $L_{\mathrm{vb}}$의 $L_{t-1}$ 항은 작은 $t$에서 크기가 크게 변한다는 것이다.

## [MASK] 흡수 상태로 읽는 BERT·자기회귀 모델·생성형 MLM

흡수 상태를 쓰면 기존 언어 모델 목적함수가 D3PM의 특수한 경우로 표현된다.

BERT는 한 스텝 확산으로 볼 수 있다. uniform 전이와 [MASK] 흡수 상태를 섞은 전이 행렬 $\boldsymbol{Q}=\alpha\mathbb{1}e_m^{\top}+\beta\mathbb{1}\mathbb{1}^{\top}/K+(1-\alpha-\beta)\boldsymbol{I}$를 생각하자. $e_m$은 [MASK] 위치의 원-핫 벡터다. 따라서 각 행은 확률 $\alpha$를 [MASK]에, $\beta$를 $K$개 범주에 고르게, 나머지를 제자리에 두며, 행 합은 1이다. 논문은 $q(x_1\mid x_0)$가 토큰의 10%를 [MASK]로, 5%를 균일한 무작위 토큰으로 바꾸는 한 스텝 확산이 BERT의 노이즈 제거 목적과 정확히 같아진다고 설명한다. 이는 식 (1)에서 바로 확인된다. $T=1$이면 $\sum_{t=2}^{T}$가 빈 합이므로 $L_{\mathrm{vb}}=L_T+L_0$다. 사전분포를 고정하면 $L_T$는 $\theta$와 무관한 상수이므로 $L_{\mathrm{vb}}-L_T=-\mathbb{E}_{q(x_1\mid x_0)}[\log p_\theta(x_0\mid x_1)]=L_{\mathrm{BERT}}$가 된다.

자기회귀 모델도 이산 확산 모델이다. 길이 $N=T$인 시퀀스에서 $q([x_t]_i\mid x_0)$를 $i<N-t$이면 $[x_0]_i$, 아니면 [MASK]로 정하는 결정적 순방향 과정을 생각하자. $t$가 하나 커질 때마다 마스킹 경계 $N-t$가 왼쪽으로 한 칸 옮겨 간다. 반대로 $t$에서 $t-1$로 갈 때 마스크가 풀리는 위치는 $i=N-t$ 하나이므로, 역방향 과정은 왼쪽 위치부터 한 토큰씩 채운다. 사후분포 $q(x_{t-1}\mid x_t,x_0)$는 마스크가 하나 적은 시퀀스에 놓인 델타 분포다. 위치 $T-t$를 제외한 위치에서는 KL이 0이고, 위치 $i=T-t$에서만 $D_{\mathrm{KL}}=-\log p_\theta([x_0]_i\mid x_t)$가 남는다. 이것이 자기회귀 모델의 표준 교차 엔트로피 손실이다. 이 과정은 토큰마다 독립적으로 적용되지 않는다. 논문은 각 토큰에 위치를 붙인 위치×어휘의 곱공간에서 희소한 $Q$를 쓰면 독립 적용 확산으로 다시 쓸 수 있다고 설명한다.

생성형 마스크 언어 모델(generative masked language model, MLM)은 [MASK]만으로 된 시퀀스에서 텍스트를 생성한다. 보통 시퀀스 $x_0$를 뽑고 어떤 스케줄에 따라 $k$개 토큰을 마스킹한 뒤, 문맥으로 마스킹된 토큰을 맞히도록 학습한다. 논문은 흡수 상태 D3PM을 통상의 ELBO와 $x_0$ 매개변수화로 학습하면 이 MLM 목적의 재가중판이 된다고 밝힌다(유도는 부록 A.3). 관련 연구 절에서는 텍스트의 노이즈 제거 오토인코더가 특정 스케줄과 전이 행렬을 쓴 흡수 상태 확산과 매우 비슷하다고 정리한다. D3PM의 틀은 여기에 로그우도 계산과 다른 전이 행렬 실험을 더한다.

## text8과 LM1B에서 갈린 absorbing과 임베딩 최근접 전이

텍스트 실험은 두 데이터셋에서 세 모델을 학습한다. Hoogeboom et al.을 따른 D3PM uniform, 토큰을 마스킹하는 D3PM absorbing, 토큰 임베딩 공간의 최근접 이웃으로 균일하게 전이하는 D3PM NN이다. 두 데이터셋 모두 $T=1000$ 스텝으로 학습했다.

text8은 영어 위키백과에서 추출한 문자 단위 데이터셋으로, 어휘는 'a'부터 'z'까지와 공백 '_'를 합친 27개다. 전처리 없이 길이 256 청크로 학습·평가했다. uniform은 Hoogeboom et al.의 코사인 스케줄로, absorbing과 NN은 상호정보량 스케줄로 학습했다. NN의 문자 공간 최근접 이웃 그래프는 부록 B.2.1에 있다. 아래 표는 Table 1의 D3PM 행을 스텝 수별로 다시 배열한 것이다. NLL은 테스트셋 전체의 bits/char이고, 샘플 시간은 길이 256 예제 하나를 생성하는 데 걸린 초다. 결과는 두 시드에서 보고되었고, 별도 표기가 없는 모델은 표준 12층 트랜스포머다.

| 모델 | NLL (↓), 1000스텝 | NLL (↓), 256스텝 | NLL (↓), 20스텝 | 샘플 시간 (↓), 20스텝 (s) |
|---|---|---|---|---|
| D3PM uniform | ≤ 1.61 ± 0.02 | ≤ 1.68 ± 0.01 | ≤ 1.79 ± 0.03 | 0.0771 ± 0.0005 |
| D3PM NN ($L_{\mathrm{vb}}$) | ≤ 1.59 ± 0.03 | ≤ 1.64 ± 0.02 | ≤ 1.75 ± 0.02 | 0.1110 ± 0.0001 |
| D3PM absorbing ($L_{\lambda=0.01}$) | ≤ 1.45 ± 0.02 | ≤ 1.47 ± 0.03 | ≤ 1.56 ± 0.04 | 0.0785 ± 0.0003 |

같은 표의 비교 대상은 다음과 같다.

| 모델 | NLL (bits/char) (↓) | 샘플 시간 (s) (↓) |
|---|---|---|
| Multinomial Diffusion (Hoogeboom et al.), 1000스텝 | ≤ 1.72 | 26.6 ± 2.2 |
| Discrete Flow (8×3층) | 1.23 | 0.16 |
| Argmax Coupling Flow | 1.80 | 0.40 ± 0.03 |
| IAF/SCF (Hoogeboom et al.이 공식 저장소 코드로 얻은 결과) | 1.88 | 0.04 ± 0.0004 |
| Transformer decoder (저자 학습, 256스텝) | 1.37 | 0.3570 ± 0.0002 |
| Transformer decoder (Al-Rfou et al., 256스텝) | 1.18 | - |
| Transformer XL (24층, 문맥 784, 256스텝) | 1.08 | - |

'-'는 원 표에 값이 없는 칸이다. 원 표에서 ≤는 Multinomial Diffusion과 D3PM 행의 NLL에만 붙어 있고, 흐름 모델과 트랜스포머 행에는 없다. 확산 모델의 NLL을 식 (1)의 변분 상한으로 구했다는 표시로 읽을 수 있다. 세 D3PM 중 absorbing이 모든 스텝 수에서 NLL이 가장 낮고, 20스텝에서도 ≤ 1.56 ± 0.04를 유지한다. 저자들은 하이퍼파라미터 조정으로 Hoogeboom et al.의 기준 결과를 개선했으며, uniform과 NN 결과가 20스텝까지 모든 추론 스텝 수에서 Hoogeboom et al.의 결과보다 좋았다고 쓴다. Table 1에서 비교할 수 있는 Hoogeboom et al.의 값은 1000스텝의 ≤ 1.72 하나이며, D3PM uniform과 NN은 1000·256스텝에서 이보다 낮고 20스텝(≤ 1.79, ≤ 1.75)에서는 높다. 비자기회귀 기준선 중에서는 Discrete Flow(1.23)만 D3PM absorbing보다 NLL이 낮고, 논문은 이 모델에 공개 구현이 없다고 덧붙인다.

논문이 말하는 속도 우위는 20스텝 모델의 것이다. 20스텝 D3PM의 샘플 시간 0.0771~0.1110초는 IAF/SCF의 0.04초를 제외한 표의 모든 방법보다 짧고, 저자가 학습한 같은 크기 [Transformer](/posts/attention-is-all-you-need/) decoder의 0.3570초보다도 짧다. 256스텝과 1000스텝 D3PM은 원 표에서 0.5801초 이상이 걸려 이 우위가 없다. 이 시간은 모두 장치당 배치 크기 1에서 잰 값이다. 저자들은 배치가 커지면 자기회귀 캐싱 덕분에 트랜스포머의 추론이 상대적으로 빨라진다고 적고, 추가 벤치마크와 반복 횟수별 추론 시간을 부록 B.2.1에 둔다.

NN은 1000스텝에서 ≤ 1.59 ± 0.03으로, uniform의 ≤ 1.61 ± 0.02를 근소하게 앞서는 데 그쳤다. 저자들은 이를 예상과 다른 부정적 결과로 보고, 모든 종류의 구조가 의미 있는 것은 아니라고 해석한다.

LM1B(One Billion Word)는 섞인 영어 문장으로 이뤄진 대규모 데이터셋이다. 모든 모델은 길이 128로 묶은(packed) 시퀀스로 학습·평가했고, 어휘는 크기 8192의 sentencepiece다. 저자들은 큰 어휘의 대규모 텍스트에서 이산 확산 모델을 보인 사례가 없었다는 점에서 이 실험을 개념 증명으로 둔다. 퍼플렉서티(perplexity)는 테스트셋 값이고 결과는 두 시드에서 보고되었다. 별도 표기가 없으면 문맥 길이 128의 12층 모델이며, 샘플 시간은 가독성을 위해 반올림된 값이다(부록 B.2.2).

| 모델 | PPL (↓) 1000스텝 | PPL (↓) 128스텝 | PPL (↓) 64스텝 | 샘플 시간 (↓) 1000스텝 (s) | 128스텝 (s) | 64스텝 (s) |
|---|---|---|---|---|---|---|
| D3PM uniform | 137.9 ± 2.1 | 139.2 ± 1.2 | 145.0 ± 1.2 | 1.82 | 0.21 | 0.08 |
| D3PM NN | 149.5 ± 1.3 | 158.6 ± 2.2 | 160.4 ± 1.2 | 21.29 | 6.69 | 5.88 |
| D3PM absorbing | 76.9 ± 2.3 | 80.1 ± 1.2 | 83.6 ± 6.1 | 1.90 | 0.19 | 0.10 |
| Transformer (저자 학습) | - | 43.6 | - | - | 0.26 | - |
| Transformer XL (24층) | - | 21.8 | - | - | - | - |

absorbing은 스텝을 64까지 줄여도 퍼플렉서티가 83.6 ± 6.1이고, uniform은 모든 스텝 수에서 그보다 크게 높다. 논문은 absorbing이 같은 크기의 자기회귀 모델에 다가간다고 표현하지만, 128스텝 열에서 Transformer는 43.6, absorbing은 80.1이고 absorbing의 1000스텝 값도 76.9여서 차이가 남는다. NN은 로그우도 기준으로 uniform보다도 나빴다. 저자들은 NN이 고유한 정성적 거동을 보이기는 하지만, 단어 임베딩 유사도가 확산 과정에서 의미 있는 국소성(locality)이 아닐 수 있다고 해석한다. NN은 샘플 시간도 1000스텝에서 21.29초로 uniform(1.82초)과 absorbing(1.90초)보다 길다.

![LM1B에서 샘플링 반복 횟수에 따른 퍼플렉서티와, 학습한 D3PM absorbing 모델의 문장 생성 및 손상된 예제 복원 결과](/assets/img/posts/structured-denoising-diffusion-models-in-discret/figure2.png){: w="800" }
_그림 2. 왼쪽 곡선은 LM1B에서 추론 스텝 수를 줄였을 때 uniform과 mask(absorbing) 모델의 퍼플렉서티가 어떻게 변하는지 보여 준다. 논문은 10스텝만으로도 좋은 결과를 얻었다고 보고한다. 오른쪽은 absorbing 모델이 새 문장을 생성하고 손상된 문장을 복원한 예다._

## CIFAR-10에서 이산화 가우시안 전이와 L_λ가 낮춘 FID

이미지 실험은 CIFAR-10의 무조건부 생성이다. Ho et al.을 따라 모든 모델에서 $T=1000$을 썼다. 그리고 모든 모델의 순방향 과정이 $T$ 스텝 안에 정상분포로 수렴해, $L_T$가 많아야 약 $10^{-5}$ bits per dimension임을 확인했다. 비교한 전이 행렬은 세 가지다. uniform은 선형 $\beta_t$와 코사인 스케줄을 시험했고 코사인이 더 좋았다. absorbing은 R, G, B 값 128을 흡수 상태로 하고 $\beta_t=(T-t+1)^{-1}$ 스케줄을 썼다. 이산화 가우시안(D3PM Gauss)은 Ho et al.과 같은 선형 스케줄을 썼다. 실험 설정의 세부는 부록 B.1에 있다. 아래 표는 Table 3에서 D3PM 행 전부와 [DDPM](/posts/ddpm/) 계열 비교 행을 옮긴 것이다. NLL은 테스트셋의 bits per dimension이고, D3PM 값은 시드가 다른 다섯 모델의 평균과 표준편차다. ≤는 text8 표와 마찬가지로 확산 모델 행의 NLL에 붙어 있으며, DDPM++ cont의 NLL에는 원 표에도 ≤가 없다.

| 모델 | IS (↑) | FID (↓) | NLL (↓) |
|---|---|---|---|
| DDPM $L_{\mathrm{vb}}$ | 7.67 ± 0.13 | 13.51 | ≤ 3.70 |
| DDPM $L_{\mathrm{simple}}$ | 9.46 ± 0.11 | 3.17 | ≤ 3.75 |
| Improved DDPM $L_{\mathrm{vb}}$ | - | 11.47 | ≤ 2.94 |
| Improved DDPM $L_{\mathrm{simple}}$ | - | 2.90 | ≤ 3.37 |
| DDPM++ cont | - | 2.92 | 2.99 |
| D3PM uniform $L_{\mathrm{vb}}$ | 5.99 ± 0.14 | 51.27 ± 2.15 | ≤ 5.08 ± 0.02 |
| D3PM absorbing $L_{\mathrm{vb}}$ | 6.26 ± 0.10 | 41.28 ± 0.65 | ≤ 4.83 ± 0.02 |
| D3PM absorbing $L_{\lambda=0.001}$ | 6.78 ± 0.08 | 30.97 ± 0.64 | ≤ 4.40 ± 0.02 |
| D3PM Gauss $L_{\mathrm{vb}}$ | 7.75 ± 0.13 | 15.30 ± 0.55 | ≤ 3.966 ± 0.005 |
| D3PM Gauss $L_{\lambda=0.001}$ | 8.54 ± 0.12 | 8.34 ± 0.10 | ≤ 3.975 ± 0.006 |
| D3PM Gauss + logistic $L_{\lambda=0.001}$ | 8.56 ± 0.10 | 7.34 ± 0.19 | ≤ 3.435 ± 0.007 |

'-'는 원 표에 값이 없는 칸이다. $L_{\mathrm{vb}}$로 학습한 세 모델 중에서는 가까운 픽셀 값으로 더 높은 확률로 전이하는 Gauss가 IS, FID, NLL 모두에서 가장 좋다. uniform과 absorbing은 IS가 5.99와 6.26으로 비슷하고, FID(51.27 대 41.28)와 NLL(≤ 5.08 대 ≤ 4.83)은 absorbing이 낫다. 논문 서론은 연속 확산이 활용하는 국소성에서 착안한 이 선택이 이미지에서 훨씬 좋은 결과로 이어졌다고 정리한다. 텍스트에서는 임베딩 최근접 전이가 uniform을 근소하게 앞서거나(text8) 오히려 뒤졌으므로(LM1B), 저자들의 표현대로 모든 종류의 구조가 의미 있는 것은 아니며 어떤 구조가 효과를 내는지는 데이터에 따라 달랐다.

$L_\lambda$의 효과는 지표별로 다르다. absorbing에서는 FID가 41.28에서 30.97로, NLL이 4.83에서 4.40으로 함께 낮아졌다. Gauss에서는 FID가 15.30에서 8.34로, IS가 7.75에서 8.54로 개선되었지만, NLL은 3.966 ± 0.005에서 3.975 ± 0.006으로 오히려 조금 높다. 논문은 $L_\lambda$로 학습한 모델이 $L_{\mathrm{vb}}$ 대응 모델보다 크게 좋다고 쓰는데, Gauss의 NLL은 이 서술의 예외다. 가장 좋은 결과는 Gauss와 $L_\lambda$에 절단 로지스틱 매개변수화를 더한 조합으로, FID 7.34 ± 0.19, NLL ≤ 3.435 ± 0.007이다.

연속 확산과의 비교는 대상과 NLL 값의 성격에 따라 달라진다. ≤가 붙은 상한끼리 비교하면 D3PM Gauss + logistic의 ≤ 3.435는 Ho et al.의 DDPM($L_{\mathrm{vb}}$ ≤ 3.70, $L_{\mathrm{simple}}$ ≤ 3.75)보다 낮다. 초록의 "연속 DDPM의 로그우도를 넘는다"는 서술은 이 비교에 해당한다. 같은 상한 기준에서 [Improved DDPM](/posts/improved-ddpm/)($L_{\mathrm{vb}}$ ≤ 2.94, $L_{\mathrm{simple}}$ ≤ 3.37)은 더 낮고, ≤ 없이 보고된 DDPM++ cont의 2.99도 더 낮다. 샘플 품질에서는 FID 7.34가 DDPM $L_{\mathrm{simple}}$의 3.17보다 높다.

![CIFAR-10에서 D3PM absorbing과 D3PM Gauss + logistic의 t = 1000부터 0까지의 점진적 샘플링, 그리고 D3PM Gauss + logistic의 비선별 샘플](/assets/img/posts/structured-denoising-diffusion-models-in-discret/figure3.jpg){: w="800" }
_그림 3. 왼쪽은 t = 1000, 900, …, 0에서 D3PM absorbing(위 네 줄)과 D3PM Gauss + logistic(아래 네 줄)의 역방향 샘플링 과정으로, 원 캡션에 선별(cherry-picked)된 샘플이라고 명시되어 있다. 오른쪽은 선별하지 않은 D3PM Gauss + logistic 샘플이다._

## Transformer XL과 연속 확산에 남은 격차

저자들이 밝힌 첫 번째 한계는 성능이다. 다른 많은 비자기회귀 생성 모델처럼 D3PM도 텍스트 생성에서 Transformer XL 같은 강한 자기회귀 모델에 못 미치고, 이미지 품질에서도 연속 확산 모델이 여전히 더 강하다. 앞의 표에서는 text8 NLL의 ≤ 1.45 대 1.08, LM1B 퍼플렉서티의 76.9 대 21.8, CIFAR-10 FID의 7.34 대 3.17(DDPM $L_{\mathrm{simple}}$)이 이 격차에 해당한다. 저자들은 연속 확산의 발전에서 개선 방향을 찾는다. 하나는 Ho et al.의 재가중 $L_{\mathrm{simple}}$이나 Nichol and Dhariwal의 재표집 변분 하한에서 착안한 손실이고, 다른 하나는 더 많은 스텝 수와 최적화된 노이즈 스케줄이다.

두 번째 한계는 평가 지표다. IS와 FID는 특정 데이터 분포로 학습한 신경망에 기반하므로 모든 사용 사례를 대표하지 않는다. 평균 품질 지표는 생성 모델이 적용되는 다양한 환경에서의 성능을 정확히 반영하지 못할 수 있다. 저자들은 그 결과 개선이 일부 집단에 불균형하게 유리해지는 사회적 위험이 생길 수 있다고 쓴다. 텍스트 생성 모델로서 D3PM은 자기회귀 언어 모델과 마찬가지로 오용, 편향, 환각 위험이 있다. 저자들은 실제 서비스에 배포하기 전에 이 축들로 평가해야 한다고 덧붙인다.

논문이 검증한 범위도 결과를 읽을 때 함께 고려해야 한다. 이산화 가우시안은 CIFAR-10에서만, 임베딩 최근접 전이는 text8과 LM1B에서만 시험되었으므로, 구조화된 전이 행렬의 효과는 데이터 종류와 행렬의 짝마다 따로 확인된 셈이다. text8의 속도 비교는 장치당 배치 크기 1에서 측정되었고, LM1B 결과는 저자들 스스로 개념 증명으로 위치시킨다.
