---
title: "Learning in Implicit Generative Models"
seo_title: "암묵적 생성 모델 논문 리뷰: 밀도비 추정으로 이해하는 GAN"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/in-implicit-generative-models/
categories:
  - AI
  - Paper Review
tags: [paper-review, gan, density-ratio-estimation, likelihood-free-inference, f-divergence]
description: "GAN 학습을 암묵적 생성 모델의 우도 없는 추론으로 보고, 가설검정과 밀도비 추정의 네 갈래에서 GAN 목적함수와 관련 목적함수들을 유도·연결한 논문을 정리한다."
related: [nips-2016-tutorial-generative-adversarial-networ, unrolled-generative-adversarial-networks]
paper:
  authors: "Shakir Mohamed, Balaji Lakshminarayanan"
  venue: "arXiv 2016"
  institutions: ["Google DeepMind"]
---

생성적 적대 신경망(generative adversarial network, GAN)은 우도(likelihood) 함수를 지정하지 않고, 표본을 만드는 절차만으로 생성 모델을 학습한다. Mohamed와 Lakshminarayanan(DeepMind)은 이 학습 방식을 암묵적 생성 모델(implicit generative model)의 우도 없는 추론(likelihood-free inference)이라는 더 넓은 틀에 놓는다. 이 틀에서 학습 원리는 가설검정이다. 실제 데이터와 생성 데이터가 같은 분포인지 묻고, 검정의 중심 양은 밀도비(density ratio)다. 논문은 밀도비를 추정하는 네 가지 방법을 차례로 다루면서 GAN 목적함수를 유도하고, f-GAN·비율 정합·MMD 계열 목적함수가 서로 어떻게 연결되는지를 정리한다. 수치 실험 없이 유도와 문헌 간 대응으로 구성된 논문이다.

## 샘플러만 있고 밀도는 없는 모델: 식 (2)의 적분이 막히는 이유

논문은 Diggle과 Gratton(1984)의 구분을 빌려 확률 모델을 둘로 나눈다. 명시적(prescribed) 모델은 관측 변수 $\mathbf{x}$의 분포를 파라미터 $\theta$로 직접 지정해 로그우도 $\log q_\theta(\mathbf{x})$를 준다. 기계학습과 통계의 모델 대부분이 이 형태다. 암묵적(implicit) 모델은 데이터를 생성하는 확률적 절차만 지정한다. 논문은 기후·기상, 집단유전학, 생태학 문제에서 이 방식이 자연스럽다고 설명한다. 이런 시스템은 메커니즘에 대한 이해로 데이터 시뮬레이터를 곧바로 만들 수 있고, 그 시뮬레이터가 곧 모델이 된다.

암묵적 생성 모델은 잠재 변수 $\mathbf{z}$를 결정적 함수 $G_\theta:\mathbb{R}^m\to\mathbb{R}^d$로 변환한다. 비균일 난수 생성의 기본 기법 상당수도 이런 단순한 변환에 기반한다(Devroye, 2006).

$$
\mathbf{x} = G_\theta(\mathbf{z}'), \qquad \mathbf{z}' \sim q(\mathbf{z}) \tag{1}
$$

$$
q_\theta(\mathbf{x}) = \frac{\partial}{\partial x_1}\cdots\frac{\partial}{\partial x_d}\int_{\{G_\theta(\mathbf{z})\le\mathbf{x}\}} q(\mathbf{z})\,d\mathbf{z} \tag{2}
$$

$q(\mathbf{z})$는 외부 무작위성의 원천이다. 식 (2)는 변환된 밀도를 누적분포함수의 도함수로 정의한다. 적분 영역은 생성 결과가 $\mathbf{x}$ 이하가 되는 잠재 변수의 집합이다. 그 위의 적분이 누적확률이고, $d$번의 편미분이 이를 밀도로 바꾼다. $G$가 가역이면 익숙한 확률변수 변환 공식으로 돌아간다. $m=d$이면서 근을 쉽게 구할 수 있을 때도 마찬가지다.

논문이 겨냥하는 경우는 $G$가 심층 신경망으로 지정된 비선형 함수이고 $d>m$일 때다. 이때 식 (2)는 세 군데에서 막힌다.

- 집합 $\{G_\theta(\mathbf{z})\le\mathbf{x}\}$를 정할 수 없다.
- 영역을 안다 해도 적분값을 대개 알 수 없다.
- 고차원 미분도 계산하기 어렵다.

명시적 모델도 계산 불가능성 문제를 겪는다. 그러나 논문은 우도 항이 아예 없으면 쓸 수 있는 학습 도구가 크게 줄어든다고 진단한다. 반대로 표본 생성은 쉽다. $\mathbf{z}$를 뽑아 $G_\theta$에 통과시키면 된다.

이 비대칭은 뒤의 모든 유도에 같은 조건을 건다고 정리할 수 있다. 학습 목적함수에서 $q_\theta$는 기댓값을 취하는 표본 분포로만 등장해야 한다. 특정 점에서 값을 평가해야 하는 밀도로 등장하면 그 항은 계산할 수 없다.

이후 쓰는 기호는 다음과 같다.

| 기호 | 의미 |
|---|---|
| $\mathbf{x}\in\mathcal{X}\subset\mathbb{R}^d$ | 데이터 확률변수 |
| $p^*(\mathbf{x})$ | 알 수 없는 참 데이터 밀도 |
| $q_\theta(\mathbf{x})$ | 모델 밀도(계산 불가), 파라미터 $\theta$ |
| $q(\mathbf{z})$ | 잠재 변수 $\mathbf{z}\in\mathbb{R}^m$의 밀도 |
| $\phi$ | 비율 함수·판별기의 파라미터 |
| $r(\mathbf{x})$, $r^*(\mathbf{x})$ | 참 밀도비 $p^*/q_\theta$ |
| $r_\phi(\mathbf{x})$ | 밀도비의 추정 |

## 귀무가설 p* = qθ를 밀도비로 검정하는 학습 원리

우도가 없으면 널리 쓰이는 추론·학습 도구 상당수를 쓸 수 없다. 그래도 남는 도구가 있다. 적률법(method of moments), 경험적 우도(empirical likelihood), 몬테카를로 표본추출, mean-shift 추정이다. 모델에서 표본을 쉽게 뽑을 수 있으므로 두 표본 집합을 비교하는 방법이면 무엇이든 학습 신호가 된다. 한쪽은 참 분포의 표본이고 다른 쪽은 모델의 표본이다. 논문은 이를 비교에 의한 밀도 추정(density estimation-by-comparison)이라 부른다. 두 분포가 같다는 가설은 밀도비로 검정한다.

$$
r(\mathbf{x}) = \frac{p^*(\mathbf{x})}{q_\theta(\mathbf{x})}
$$

밀도비는 모델 분포가 참 분포에서 얼마나 벗어났는지를 나타낸다. 학습의 목표는 이 비율이 1이 되는 것이다. 검정 이론에서 밀도비는 두 모습으로 나타난다. Neyman-Pearson 보조정리에서는 우도비이고, 베이즈 관점에서는 베이즈 인자(Bayes factor)다.

암묵적 모델에서는 두 주변 밀도를 각각 계산한 뒤 나눌 수 없다. 논문은 비율을 직접 추정하고 관련 확률에 대한 지식을 활용하면, 주변우도를 계산하는 것보다 훨씬 쉬운 문제가 될 수 있다고 보며 이 점을 이 접근의 장점으로 든다. 밀도비 추정은 Sugiyama et al.(2012a)의 분류를 따라 네 갈래로 나뉜다.

1. 클래스 확률 추정(class-probability estimation)
2. 발산 최소화(divergence minimisation)
3. 비율 정합(ratio matching)
4. 모멘트 정합(moment matching)

논문은 이 네 분야가 각자 고도로 발전했지만, 밀도 추정의 학습 원리로서의 역할은 덜 평가되어 왔다고 지적한다.

논문은 이 경로들을 하나의 결합 손실 $\mathcal{L}(\phi,\theta)$로 묶는다. $\phi$는 비율 함수(또는 판별기)의 파라미터이고 $\theta$는 모델 파라미터다. 두 파라미터에 대해 손실을 번갈아 최적화하며, 논문은 이를 이층 최적화(bi-level optimisation)로 다룬다. 손실을 두 부분으로 나누는 규약은 클래스 확률 추정 절(논문 2.2절)에서 정해지고, 논문은 이를 전체에 걸쳐 쓰겠다고 밝힌다.

- 비율 손실(ratio loss): $\mathcal{L}$에서 $\phi$와 관련된 항을 모두 모아 최소화한다.
- 생성 손실(generative loss): $\theta$와 관련된 항을 모두 모아 부호를 뒤집고 최소화한다.

이 규약이 적용되는 것은 비율 함수나 판별기를 학습하는 세 갈래, 즉 클래스 확률 추정·발산 최소화·비율 정합이다. 세 갈래를 같은 기준으로 나누어 보면 $\theta$ 쪽 항이 계산 가능한 형태로 남는지가 갈래마다 다르고, 갈래들은 주로 그 지점에서 갈라진다. 생성 손실 쪽 규약이 글자 그대로 지켜지지 않는 곳도 있다. 비율 정합 절의 식 (22)는 $q_\theta$에 의존하는 항을 부호 반전 없이 모으며, 이 차이는 뒤의 Bregman 절에서 다시 다룬다. 모멘트 정합은 이 분할 밖에 있다. 식 (26)은 $\mathcal{L}(\phi,\theta)$로 표기되지만 우변에 $\phi$가 없어 따로 떼어 낼 비율 손실이 없다.

![가설검정에서 출발해 밀도 차와 밀도비 추정 경로로 갈라지는 학습 방법 요약도](/assets/img/posts/in-implicit-generative-models/figure1.jpg){: w="700" }
_그림 1. 논문의 Figure 1. 암묵적 모델의 학습 경로를 가설검정에서 출발해 요약한다._

그림 1은 가설검정 $H_0: p^*=q_\theta$에서 출발한 경로를 두 쪽으로 나눈다. 한쪽은 밀도 차 $p^*-q_\theta$를, 다른 쪽은 밀도비 $p^*/q_\theta$를 다룬다. 모멘트 정합과 MMD는 밀도 차 쪽에, 클래스 확률 추정·f-발산·Bregman 발산은 밀도비 쪽에 놓인다. 손실 분할 규약이 적용되는 세 갈래가 모두 밀도비 쪽에 모여 있는 배치다. 밀도비 쪽 아래에는 점선 양방향 화살표 두 개가 Bregman 발산과 클래스 확률 추정, 클래스 확률 추정과 f-발산을 잇고, 그 아래에 $f(u)=u\log u-(u+1)\log(u+1)$이 적혀 있다. 이 $f$는 뒤의 f-발산 절에서 GAN의 Bernoulli 손실을 되돌려 주는 함수로 다시 나온다.

## 판별기 출력 D = r/(r+1): 클래스 확률 추정에서 GAN 손실이 나오는 과정

관측 데이터와 모델이 만든 데이터를 분류기로 구별해 밀도비를 구할 수 있다. 논문은 이를 밀도비 추정에서 가장 널리 쓰이는 방법이자 암묵적 모델 학습에서 가장 먼저 시도할 방법으로 소개한다. 이 방법은 여러 분야에서 쓰여 왔다.

- Hastie et al.(2013)은 이를 unsupervised-as-supervised 학습이라 부른다.
- Qin(1998)은 관찰 연구의 환자-대조군 분석에 적용했다.
- Neal(2008)과 Cranmer et al.(2015)은 고에너지 물리에 적용했다.
- Gutmann과 Hyvärinen(2012)은 정규화되지 않은 모델의 학습에 썼다.
- Lopez-Paz와 Oquab(2016)은 인과 발견에 썼다.

GAN(Goodfellow et al., 2014)은 같은 원리를 신경망으로 지정한 암묵적 생성 모델에 적용한 사례다.

참 분포에서 뽑은 $n$개의 표본을 $X_p$, 모델에서 뽑은 $n'$개의 표본을 $X_q$라 하자. 레이블 $y$를 도입해 $X_p$에는 $y=1$, $X_q$에는 $y=0$을 붙인다. 그러면 $p^*(\mathbf{x})=p(\mathbf{x}\mid y=1)$, $q_\theta(\mathbf{x})=p(\mathbf{x}\mid y=0)$이다. 베이즈 규칙으로 다음을 얻는다.

$$
\frac{p^*(\mathbf{x})}{q_\theta(\mathbf{x})} = \frac{p(\mathbf{x}\mid y=1)}{p(\mathbf{x}\mid y=0)} = \frac{p(y=1\mid\mathbf{x})p(\mathbf{x})}{p(y=1)} \bigg/ \frac{p(y=0\mid\mathbf{x})p(\mathbf{x})}{p(y=0)} = \frac{p(y=1\mid\mathbf{x})}{p(y=0\mid\mathbf{x})}\cdot\frac{1-\pi}{\pi} \tag{3}
$$

$p(\mathbf{x})$는 분자와 분모에서 소거된다. 남는 것은 두 비뿐이다. 하나는 클래스 사후확률의 비이고, 다른 하나는 클래스 사전확률의 비다. 따라서 밀도비 추정은 $p(y=1\mid\mathbf{x})$를 구하는 이진 분류와 같은 문제가 된다. $\pi=p(y=1)$은 두 클래스의 비율을 조정하는 항이다. 균형 잡힌 경우 $\pi=1/2$로 두고, 불균형한 경우 $(1-\pi)/\pi\approx n'/n$으로 둔다.

판별기(discriminator) $\mathcal{D}(\mathbf{x};\phi)=p(y=1\mid\mathbf{x})$는 $[0,1]$ 값을 내는 함수다. 논문은 밀도비와의 대응을 $\mathcal{D}=r/(r+1)$, $r=\mathcal{D}/(1-\mathcal{D})$로 적는다. 식 (3)에 $\mathcal{D}$를 대입하면 다음과 같다.

$$
r = \frac{\mathcal{D}}{1-\mathcal{D}}\cdot\frac{1-\pi}{\pi}
$$

따라서 이 대응이 그대로 성립하는 것은 $\pi=1/2$일 때다. 클래스 비율을 다르게 두고 판별기를 학습했다면, 그 출력을 밀도비로 읽을 때 $(1-\pi)/\pi$를 곱해 보정해야 한다. 판별기는 심층 신경망으로 지정할 수 있으므로 분류기를 만드는 기존 지식을 그대로 가져올 수 있다.

파라미터를 학습하려면 이진 판별에 대한 적절한 점수 규칙(proper scoring rule)이 필요하다(Gneiting and Raftery, 2007; Buja et al., 2005). 가장 자연스러운 선택은 Bernoulli(로그) 손실이다.

$$
\mathcal{L}(\phi,\theta) = \mathbb{E}_{p(\mathbf{x}\mid y)p(y)}[-y\log\mathcal{D}(\mathbf{x};\phi) - (1-y)\log(1-\mathcal{D}(\mathbf{x};\phi))] \tag{4}
$$

$$
= \pi\,\mathbb{E}_{p^*(\mathbf{x})}[-\log\mathcal{D}(\mathbf{x};\phi)] + (1-\pi)\,\mathbb{E}_{q_\theta(\mathbf{x})}[-\log(1-\mathcal{D}(\mathbf{x};\phi))] \tag{5}
$$

식 (5)의 두 번째 기댓값은 $q_\theta$에 대한 것이다. 그러나 이를 계산하는 데 $q_\theta$의 밀도는 필요 없다. 생성 과정 $\mathbf{x}=G(\mathbf{z};\theta)$를 알고 있으므로 변수 변환으로 잠재 변수에 대한 기댓값으로 바꿀 수 있다.

$$
\mathcal{L}(\phi,\theta) = \pi\,\mathbb{E}_{p^*(\mathbf{x})}[-\log\mathcal{D}(\mathbf{x};\phi)] + (1-\pi)\,\mathbb{E}_{q(\mathbf{z})}[-\log(1-\mathcal{D}(G(\mathbf{z};\theta);\phi))] \tag{6}
$$

논문은 식 (6)이 GAN이 쓰는 목적함수와 정확히 같다고 지적한다. 실제 계산에서 기댓값은 $p^*$와 $q_\theta$의 표본으로 몬테카를로 적분한다. 손실 분할 규약을 적용하면 다음 이층 최적화가 나온다.

$$
\textbf{Ratio loss: } \min_\phi\ \pi\,\mathbb{E}_{p^*(\mathbf{x})}[-\log\mathcal{D}(\mathbf{x};\phi)] + (1-\pi)\,\mathbb{E}_{q_\theta(\mathbf{x})}[-\log(1-\mathcal{D}(\mathbf{x};\phi))] \tag{7}
$$

$$
\textbf{Generative loss: } \min_\theta\ \mathbb{E}_{q(\mathbf{z})}[\log(1-\mathcal{D}(G(\mathbf{z};\theta)))] \tag{8}
$$

식 (8)은 다음 과정으로 얻는다.

1. 식 (6)에서 $\theta$가 들어 있는 항은 $(1-\pi)\,\mathbb{E}_{q(\mathbf{z})}[-\log(1-\mathcal{D}(G(\mathbf{z};\theta)))]$ 하나다.
2. 이 항의 부호를 뒤집는다.
3. 양의 상수 $1-\pi$를 떼어 낸다.

두 손실을 최소화하는 이유에 대한 논문의 설명은 이렇다. 비율 손실은 대리 음의 로그우도(surrogate negative log-likelihood) 역할을 한다. 생성 손실은 음성(생성 데이터) 클래스의 확률을 낮추려는 목적이다.

논문이 두 단계를 따로 적는 것은 두 목적함수가 분리 가능하다는 점을 강조하기 위해서다. 생성 손실을 반드시 비율 손실에서 유도할 필요는 없다. $q_\theta$를 $p^*$로 이끄는 손실이면 된다. 논문은 그 예로 두 가지를 든다.

- 널리 쓰이는 $\mathbb{E}_{q(\mathbf{z})}[-\log\mathcal{D}(G(\mathbf{z};\theta))]$(Goodfellow et al., 2014; Nowozin et al., 2016)
- 로그 오즈에 음수를 붙인 $\mathbb{E}_{q(\mathbf{z})}\left[-\log\frac{\mathcal{D}(G(\mathbf{z};\theta))}{1-\mathcal{D}(G(\mathbf{z};\theta))}\right]=\mathbb{E}_{q(\mathbf{z})}[-\log r(G(\mathbf{z};\theta))]$(Sønderby et al., 2016)

Bernoulli 손실은 여러 점수 규칙 가운데 하나일 뿐이다. 논문의 Table 1은 같은 자리에 넣을 수 있는 규칙을 정리한다.

| 손실 | 목적함수 ($\mathcal{D}:=\mathcal{D}(\mathbf{x};\phi)$) |
|---|---|
| Bernoulli loss | $\pi\mathbb{E}_{p^*(\mathbf{x})}[-\log\mathcal{D}] + (1-\pi)\mathbb{E}_{q_\theta(\mathbf{x})}[-\log(1-\mathcal{D})]$ |
| Brier score | $\pi\mathbb{E}_{p^*(\mathbf{x})}[(1-\mathcal{D})^2] + (1-\pi)\mathbb{E}_{q_\theta(\mathbf{x})}[\mathcal{D}^2]$ |
| Exponential loss | $\pi\mathbb{E}_{p^*(\mathbf{x})}\left[\left(\frac{1-\mathcal{D}}{\mathcal{D}}\right)^{1/2}\right] + (1-\pi)\mathbb{E}_{q_\theta(\mathbf{x})}\left[\left(\frac{\mathcal{D}}{1-\mathcal{D}}\right)^{1/2}\right]$ |
| Misclassification | $\pi\mathbb{E}_{p^*(\mathbf{x})}[\mathbb{I}[\mathcal{D}\le 0.5]] + (1-\pi)\mathbb{E}_{q_\theta(\mathbf{x})}[\mathbb{I}[\mathcal{D}>0.5]]$ |
| Hinge loss | $\pi\mathbb{E}_{p^*(\mathbf{x})}\left[\max\left(0, 1-\log\frac{\mathcal{D}}{1-\mathcal{D}}\right)\right] + (1-\pi)\mathbb{E}_{q_\theta(\mathbf{x})}\left[\max\left(0, 1+\log\frac{\mathcal{D}}{1-\mathcal{D}}\right)\right]$ |
| Spherical | $\pi\mathbb{E}_{p^*(\mathbf{x})}[-\alpha\mathcal{D}] + (1-\pi)\mathbb{E}_{q_\theta(\mathbf{x})}[-\alpha(1-\mathcal{D})]$, $\alpha=(1-2\mathcal{D}+2\mathcal{D}^2)^{-1/2}$ |

모든 행에서 첫 항은 실제 데이터($y=1$)에 대한 손실이고, 둘째 항은 생성 데이터($y=0$)에 대한 손실이다. Bernoulli 행이 식 (5)다. Exponential과 Hinge 행은 $\mathcal{D}/(1-\mathcal{D})$로 적혀 있고, 이 값은 $\pi=1/2$에서의 밀도비 $r$이다. 특히 Hinge 손실은 로그 오즈 $\log r$에 마진 1을 거는 형태다.

논문은 Table 1의 어떤 점수 규칙이든 최적화용 손실로 쓸 수 있다고 적는다. 이 규칙들은 Goodfellow et al.(2014)이 설명한 확률적 근사와 교대 최적화에 적합하고, 그 뒤에 나온 최적화 기법들에도 적용할 수 있다(Salimans et al., 2016; Radford et al., 2015; Zhao et al., 2016; Sønderby et al., 2016). 다른 규칙을 탐색할 이유로는 Bernoulli 손실이 여러 면에서 비판받을 수 있다는 점을 든다. Brier 점수는 비슷한 결정 규칙을 주면서 보정된(calibrated) 회귀에 쓰인다는 점에서 매력적이라고 설명한다.

이 진술과 별개로, 경사 기반으로 구현할 때는 행마다 기울기의 형태를 확인할 필요가 있다. Misclassification 행의 지시함수는 $\mathcal{D}$에 대한 계단 함수여서 거의 모든 점에서 미분이 0이다. 이 식을 그대로 미분하면 판별기 파라미터에 기울기 신호가 전달되지 않는다. 이 구현상의 주의점은 논문에서 따로 다루지 않는다.

적절한 점수 규칙을 쓰면 전역 최적점은 $q_\theta=p^*$일 때, 그리고 그때만 달성된다. Bernoulli 손실의 경우 증명은 Goodfellow et al.(2014)에 있다. 그러나 최적화가 비볼록이므로 수렴은 보장되지 않는다.

논문은 인용 연구를 통해 이 손실이 어떤 발산과 이어지는지도 정리한다.

- 최대우도 추정은 $\mathrm{KL}[p^*\|q]$를 최소화한다. Bernoulli 손실의 GAN 목적함수는 이와 달리 Jensen-Shannon 발산 $\mathrm{JS}[p^*\|q]$와 관련된다(Goodfellow et al., 2014).
- Huszár(2015)는 $\pi$를 바꾸는 것이 일반화된 Jensen-Shannon 발산 $\mathrm{JS}_\pi$의 최적화와 관련됨을 보였다.
- Creswell과 Bharath(2016)는 과제에 따라 바람직한 $\pi$가 다르다는 결과를 제시했다. 생성은 모드 하나를 맞추는 '높은 정밀도·낮은 재현율' 과제이고, 검색은 모든 모드를 설명하는 '높은 재현율·낮은 정밀도' 과제다.

이를 종합하면 식 (6)의 $\pi$를 두 가지로 읽을 수 있다. 하나는 클래스 비율이고, 다른 하나는 어떤 발산 쪽으로 학습을 기울일지 정하는 설계 변수다.

## f-발산의 변분 하한에서 비율 함수 rφ가 판별기를 대신하는 방식

두 번째 갈래는 $p^*$와 $q_\theta$ 사이의 발산을 직접 학습 목표로 삼는다. 논문이 고르는 발산족은 f-발산(f-divergence)이다. Ali-Silvey 발산 또는 Csiszár의 φ-발산이라고도 한다. 논문은 f-발산이 두 표본 가설검정 문제와 근본적으로 연결되어 있다는 점을 선택 이유로 든다(Liese and Vajda, 2008). f-발산은 밀도비의 기댓값이므로 적분된 베이즈 위험(integrated Bayes risk)을 나타낸다. Nowozin et al.(2016)의 f-GAN이 이 관점을 쓴다.

$$
D_f[p^*(\mathbf{x})\|q_\theta(\mathbf{x})] = \int q_\theta(\mathbf{x})\,f\!\left(\frac{p^*(\mathbf{x})}{q_\theta(\mathbf{x})}\right)d\mathbf{x} = \mathbb{E}_{q_\theta(\mathbf{x})}[f(r(\mathbf{x}))] \ge \sup_t\ \mathbb{E}_{p^*(\mathbf{x})}[t(\mathbf{x})] - \mathbb{E}_{q_\theta(\mathbf{x})}[f^\dagger(t(\mathbf{x}))] \tag{9}
$$

$f$는 볼록 함수, $f'$은 그 도함수, $f^\dagger$는 Fenchel 켤레(conjugate)다. $f$를 바꾸면 KL, Jensen-Shannon 등 익숙한 발산이 나온다.

부등식은 켤레의 정의 $f^\dagger(t)=\sup_u\,(ut-f(u))$에서 바로 나온다.

1. 정의에 따라 임의의 $u,t$에 대해 $f^\dagger(t)\ge ut-f(u)$다.
2. 따라서 점마다 $f(r(\mathbf{x}))\ge t(\mathbf{x})\,r(\mathbf{x})-f^\dagger(t(\mathbf{x}))$가 성립한다.
3. 양변에 $q_\theta$에 대한 기댓값을 취하고 $q_\theta r=p^*$를 쓰면 다음을 얻는다.

$$
\mathbb{E}_{q_\theta}[f(r)] \ge \mathbb{E}_{q_\theta}[t\,r] - \mathbb{E}_{q_\theta}[f^\dagger(t)] = \mathbb{E}_{p^*}[t] - \mathbb{E}_{q_\theta}[f^\dagger(t)]
$$

우변은 두 분포의 표본 평균만으로 추정할 수 있다. 좌변은 밀도를 평가해야 했다. 이 좌변을 표본 기댓값의 차로 바꾸는 것이 변분식의 역할이다.

논문은 최적의 $t$가 $t^*(\mathbf{x})=f'(r(\mathbf{x}))$라고 적는다. 이는 논문 2.4절의 항등식 $f^\dagger(f'(r))=rf'(r)-f(r)$을 대입하면 확인된다. 이때 점별 부등식의 우변이 정확히 $f(r)$가 되기 때문이다. 반대로 $t$를 매개변수화된 함수족으로 제한하면 $t^*$에 닿지 못할 수 있고, 그러면 우변은 $D_f$를 과소평가한다. 변분식으로 옮기면서 생기는 간극이 이것이다.

최적의 $t$가 밀도비의 함수이므로 $t=f'(r_\phi)$로 매개변수화한다. 그러면 sup는 $r_\phi$에 대한 최적화로 바뀌고, $r_\phi=r^*=p^*/q_\theta$에서 달성된다. 최소화 문제로 맞추려고 하한의 부호를 뒤집으면 다음을 얻는다.

$$
\mathcal{L} = \mathbb{E}_{p^*(\mathbf{x})}[-f'(r_\phi(\mathbf{x}))] + \mathbb{E}_{q_\theta(\mathbf{x})}[f^\dagger(f'(r_\phi(\mathbf{x})))] \tag{10}
$$

$$
\textbf{Ratio loss: } \min_\phi\ \mathbb{E}_{p^*(\mathbf{x})}[-f'(r_\phi(\mathbf{x}))] + \mathbb{E}_{q_\theta(\mathbf{x})}[f^\dagger(f'(r_\phi(\mathbf{x})))] \tag{11}
$$

$$
\textbf{Generative loss: } \min_\theta\ \mathbb{E}_{q(\mathbf{z})}[-f^\dagger(f'(r(G(\mathbf{z};\theta))))] \tag{12}
$$

식 (12)는 식 (10)에서 $q_\theta$가 들어간 항만 꺼내, 변수 변환으로 $\mathbf{z}$의 기댓값으로 바꾸고 부호를 뒤집은 것이다. 이 정식화에는 판별기가 없고, 비율 함수 $r_\phi$가 그 역할을 맡는다. 비율 손실은 변분 하한의 음수이므로 최소화하면 하한이 조여진다. 생성 손실은 비율을 1로 몰기 위해 최소화한다.

$f$의 선택에 따라 다른 목적함수가 나온다. $f(u)=u\log u$이면 $D_f=\mathbb{E}_{q_\theta}[r\log r]=\mathbb{E}_{p^*}[\log r]=\mathrm{KL}[p^*\|q_\theta]$로 KL 발산 목적함수가 된다. 논문은 $f(u)=u\log u-(u+1)\log(u+1)$이면 식 (6)의 Bernoulli 손실, 곧 GAN 목적함수가 나온다고 적는다.

이 대응은 식 (10)에 $f$를 대입해 전개하면 확인된다. $f'(u)=\log\frac{u}{u+1}$이다. $\mathcal{D}=r_\phi/(r_\phi+1)$로 두면 $f'(r_\phi)=\log\mathcal{D}$다. 앞의 항등식으로 계산하면 다음과 같다.

$$
f^\dagger(f'(r)) = r\log\frac{r}{r+1} - r\log r + (r+1)\log(r+1) = \log(r+1) = -\log(1-\mathcal{D})
$$

따라서 식 (10)은 $\mathbb{E}_{p^*}[-\log\mathcal{D}]+\mathbb{E}_{q_\theta}[-\log(1-\mathcal{D})]$가 된다. 이는 $\pi=1/2$인 식 (5)의 2배다. 식 (12) 역시 $\mathbb{E}_{q(\mathbf{z})}[-\log(r+1)]=\mathbb{E}_{q(\mathbf{z})}[\log(1-\mathcal{D})]$가 되어 식 (8)과 같다. 이 $f$에서 GAN의 판별기와 f-GAN의 비율 함수는 $\mathcal{D}=r/(r+1)$이라는 재매개변수화로 이어지는 같은 대상이다.

발산 최소화와 클래스 확률 추정이 등가라는 점은 여러 연구에서 다뤄졌다. Reid와 Williamson(2011)이 가중 적분 측도(weighted integral measures)로 정리했고, 최근 Menon과 Ong(2016)이 다시 다뤘다. f-GAN의 Nowozin et al.(2016)은 이 관점에서 쓸 수 있는 목적함수들과 실무 지침을 상세히 제시한다.

### 비율 손실만 남고 생성 손실은 막히는 식 (14)

밀도비 추정이 정확하다면 $\tilde p=r_\phi q_\theta$는 모델을 보정해 참 분포에 맞춘 밀도다. 논문은 이 관찰에서 $p^*$와 $\tilde p$ 사이의 KL을 쓰며, 이때 정규화되지 않은 밀도용 KL(Minka, 2005)을 쓴다.

$$
D_{KL}[p^*(\mathbf{x})\|\tilde p(\mathbf{x})] = \int p^*(\mathbf{x})\log\frac{p^*(\mathbf{x})}{r_\phi(\mathbf{x})q_\theta(\mathbf{x})}d\mathbf{x} + \int(r_\phi(\mathbf{x})q_\theta(\mathbf{x}) - p^*(\mathbf{x}))\,d\mathbf{x} \tag{13}
$$

$$
\mathcal{L} = \mathbb{E}_{p^*(\mathbf{x})}[-\log r_\phi(\mathbf{x})] + \mathbb{E}_{q_\theta(\mathbf{x})}[r_\phi(\mathbf{x}) - 1] - \mathbb{E}_{p^*(\mathbf{x})}[\log q_\theta(\mathbf{x})] + \mathbb{E}_{p^*(\mathbf{x})}[\log p^*(\mathbf{x})] \tag{14}
$$

식 (13)의 둘째 적분이 붙는 이유는 점별 부등식 $p\log(p/\tilde p)\ge p-\tilde p$로 설명할 수 있다. 이 부등식 덕분에 두 적분의 합은 $\tilde p$가 정규화되지 않아도 0 이상이다.

식 (14)의 네 항 가운데 $r_\phi$에 의존하는 것은 앞의 두 항뿐이다. 나머지를 버리면 유효한 비율 손실 $\mathbb{E}_{p^*}[-\log r_\phi]+\mathbb{E}_{q_\theta}[r_\phi-1]$이 남는다. 그러나 생성 손실은 만들 수 없다. 셋째 항 $-\mathbb{E}_{p^*}[\log q_\theta(\mathbf{x})]$는 $\theta$에 의존하므로 버릴 수 없는데, 데이터 점에서 모델 밀도를 평가해야 하므로 계산할 수도 없다. 식 (10)에서는 $q_\theta$가 기댓값의 표본 분포로만 등장해 변수 변환이 가능했다는 점과 대비된다.

생성 손실과 비율 손실을 반드시 묶을 필요는 없으므로 식 (8) 같은 다른 생성 손실을 짝지을 수는 있다. 논문은 이 방식이 이상적이지 않다고 본다. 같은 원리에서 두 손실을 유도해야 정확성과 최적성을 따지기 쉽기 때문이다. 결론적으로 식 (9)의 정식화는 일반적으로 쓸 수 있지만, 식 (14)는 비율 추정에는 유용하고 생성 학습에는 쓸 수 없다. 논문은 안정적이고 올바른 생성 손실을 정하기 어렵다는 점이 GAN 연구의 공통 주제라고 덧붙인다.

이 절에 쓰인 식의 유도는 [엔트로피와 KL 발산, 옌센 부등식](/posts/math-kl-divergence/)에서 다룬다.

## Bregman 비율 정합: 식 (11)과 같은 비율 손실에 다른 생성 손실이 붙는 이유

세 번째 갈래는 참 밀도비 $r^*=p^*/q_\theta$와 추정치 $r_\phi$의 오차를 직접 줄인다. 제곱오차를 $q_\theta$로 가중하면 다음과 같다.

$$
\mathcal{L} = \frac12\int q_\theta(\mathbf{x})(r_\phi(\mathbf{x}) - r^*(\mathbf{x}))^2d\mathbf{x} = \frac12\mathbb{E}_{q_\theta(\mathbf{x})}[r_\phi(\mathbf{x})^2] - \mathbb{E}_{p^*(\mathbf{x})}[r_\phi(\mathbf{x})] + \frac12\mathbb{E}_{p^*(\mathbf{x})}[r^*(\mathbf{x})] \tag{15}
$$

$$
= \frac12\mathbb{E}_{q_\theta(\mathbf{x})}[r_\phi(\mathbf{x})^2] - \mathbb{E}_{p^*(\mathbf{x})}[r_\phi(\mathbf{x})] \quad \text{s.t. } r_\phi(\mathbf{x})\ge 0 \tag{16}
$$

원문 식 (15)의 좌변은 $(r(\mathbf{x})-r^*(\mathbf{x}))^2$으로 인쇄되어 있다. 직전 문장이 추정치를 $r_\phi(\mathbf{x})$로 정의하고 우변도 $r_\phi$로 전개하므로 여기서는 $r_\phi$로 통일했다.

전개를 가능하게 하는 것은 $q_\theta r^*=p^*$다.

- 교차항 $-\int q_\theta r_\phi r^*$는 $-\mathbb{E}_{p^*}[r_\phi]$가 된다.
- 마지막 항 $\frac12\int q_\theta (r^*)^2$은 $\frac12\mathbb{E}_{p^*}[r^*]$가 된다. 이 항은 $r_\phi$와 무관하므로 버리면 식 (16)이 남는다.

남은 두 기댓값은 표본 평균으로 추정되므로 $r^*$을 몰라도 계산할 수 있다. 제곱오차 자체는 $r_\phi$의 부호를 제한하지 않으므로, 식 (16)은 밀도비의 비음수성을 제약 $r_\phi\ge0$으로 따로 둔다. Uehara et al.(2016)은 이 연구와 동시에 밀도비의 중심성, 비율 정합에 의한 학습, 그리고 이것이 GAN·f-GAN과 연결되는 방식을 다뤘고, 비율 정합을 실제로 쓰는 데 필요한 지침도 제시했다.

제곱오차를 Bregman 발산으로 일반화하면 다음과 같다(Sugiyama et al., 2012a; Uehara et al., 2016). 논문은 이 일반화가 선행 연구들에서 공통으로 쓰인 통합 도구라고 설명한다.

$$
B_f(r^*(\mathbf{x})\|r_\phi(\mathbf{x})) = \int\Big(f(r^*(\mathbf{x})) - f(r_\phi(\mathbf{x})) - f'(r_\phi(\mathbf{x}))\big[r^*(\mathbf{x}) - r_\phi(\mathbf{x})\big]\Big)q_\theta(\mathbf{x})\,d\mathbf{x} \tag{17}
$$

$$
= \mathbb{E}_{q_\theta(\mathbf{x})}[r_\phi(\mathbf{x})f'(r_\phi(\mathbf{x})) - f(r_\phi(\mathbf{x}))] - \mathbb{E}_{p^*}[f'(r_\phi(\mathbf{x}))] + D_f[p^*(\mathbf{x})\|q_\theta(\mathbf{x})] \tag{18}
$$

$$
= \mathcal{L}_B(r_\phi(\mathbf{x})) + D_f[p^*(\mathbf{x})\|q_\theta(\mathbf{x})] \tag{19}
$$

식 (17)의 피적분 함수는 $r_\phi$에서 그은 접선과 $f$의 차이다. 볼록 함수는 접선보다 아래로 내려가지 않으므로 이 값은 0 이상이다. 따라서 식 (19)에서 $-\mathcal{L}_B(r_\phi)\le D_f$가 성립하고, $r_\phi=r^*$일 때 등호가 된다. 비율 손실의 음수가 f-발산의 하한이라는 앞 절의 결론이 다른 경로로 다시 나온 것이다. $D_f$는 $\phi$와 무관하므로 비율 손실은 $\mathcal{L}_B$만 최소화하면 된다. Uehara et al.(2016)이 지적한 대로, 이 비율 손실은 발산 최소화에서 얻은 식 (10)의 비율 손실과 같다.

$$
\mathcal{L}_B(r_\phi(\mathbf{x})) = \mathbb{E}_{p^*}[-f'(r_\phi(\mathbf{x}))] + \mathbb{E}_{q_\theta(\mathbf{x})}[r_\phi(\mathbf{x})f'(r_\phi(\mathbf{x})) - f(r_\phi(\mathbf{x}))] \tag{20}
$$

$$
= \mathbb{E}_{p^*}[-f'(r_\phi(\mathbf{x}))] + \mathbb{E}_{q_\theta(\mathbf{x})}[f^\dagger(f'(r_\phi(\mathbf{x})))] \tag{21}
$$

두 번째 항이 같다는 것은 켤레의 정의 $f^\dagger(f'(x))=\max_r\,rf'(x)-f(r)$에서 보인다. 최댓값이 $r=x$에서 달성되기 때문이다.

식 (16)도 이 틀의 특수한 경우다. 식 (17)에 $f(u)=u^2/2$를 넣으면 $f'(u)=u$이고, 피적분 함수가 $\frac12(r^*-r_\phi)^2$이 되어 식 (15)로 돌아간다. 같은 $f$로 식 (20)을 계산하면 $\mathcal{L}_B=-\mathbb{E}_{p^*}[r_\phi]+\frac12\mathbb{E}_{q_\theta}[r_\phi^2]$가 되어 식 (16)과 같다. 정리하면 f-GAN의 비율 손실, 제곱오차 비율 정합, 그리고 $\pi=1/2$인 GAN의 Bernoulli 비율 손실(2배 차이)은 모두 식 (20)에서 $f$만 바꾼 것으로 볼 수 있다. 그림 1 하단의 점선 화살표에 적힌 $f$를 넣으면 Bregman 경로와 f-발산 경로의 비율 손실이 모두 이 Bernoulli 손실이 된다.

논문은 앞 절들의 전략을 따른다고 하면서 식 (19)에서 $q_\theta$에 의존하는 항을 모은다.

$$
\mathcal{L}(q_\theta) = \mathbb{E}_{q_\theta(\mathbf{x})}[r_\phi(\mathbf{x})f'(r_\phi(\mathbf{x}))] - \mathbb{E}_{q_\theta(\mathbf{x})}[f(r_\phi(\mathbf{x}))] + D_f[p^*(\mathbf{x})\|q_\theta(\mathbf{x})] \tag{22}
$$

$D_f$ 항에는 밀도를 모르는 $q_\theta$가 그대로 들어 있어 식 (14)와 같은 문제가 생긴다. 논문은 비율을 1로 모는 생성 손실이면 무엇이든 쓸 수 있으므로 클래스 확률 절에서 든 대안도 쓸 수 있다고 하고, 그와 함께 Uehara et al.(2016)이 제안한 근사를 소개한다. 비율이 거의 최적이라고, 즉 $p^*\approx r_\phi q_\theta$라고 가정하면 다음이 된다.

$$
D_f[p^*(\mathbf{x})\|q_\theta(\mathbf{x})] = \mathbb{E}_{q_\theta(\mathbf{x})}\left[f\left(\frac{p^*}{q_\theta(\mathbf{x})}\right)\right] \approx \mathbb{E}_{q_\theta(\mathbf{x})}\left[f\left(\frac{q_\theta(\mathbf{x})r_\phi(\mathbf{x})}{q_\theta(\mathbf{x})}\right)\right] = \mathbb{E}_{q_\theta(\mathbf{x})}[f(r_\phi(\mathbf{x}))] \tag{23}
$$

그러면 식 (22)의 뒤 두 항이 상쇄되어 다음 이층 최적화가 남는다.

$$
\textbf{Ratio loss: } \min_\phi\ \mathbb{E}_{q_\theta(\mathbf{x})}[r_\phi(\mathbf{x})f'(r_\phi(\mathbf{x})) - f(r_\phi(\mathbf{x}))] - \mathbb{E}_{p^*}[f'(r_\phi(\mathbf{x}))] \tag{24}
$$

$$
\textbf{Generative loss: } \min_\theta\ \mathbb{E}_{q_\theta(\mathbf{x})}[r_\phi(\mathbf{x})f'(r_\phi(\mathbf{x}))] \tag{25}
$$

식 (24)는 식 (20)의 $\mathcal{L}_B$이고, 식 (21)을 거쳐 식 (11)과 같다. 비율 손실은 두 갈래에서 같은 식이 나오지만 생성 손실은 다르다. 차이는 유도 과정에서 생긴다.

- 식 (12): 항등식 $f^\dagger(f'(r))=rf'(r)-f(r)$을 쓰면, 식 (10)의 $q_\theta$ 항 $\mathbb{E}_{q_\theta}[r_\phi f'(r_\phi)-f(r_\phi)]$의 부호를 뒤집은 것이다.
- 식 (22): 같은 항에 $D_f$를 더한 것을 부호 반전 없이 모은 형태다. 식 (23)이 $D_f$를 $\mathbb{E}_{q_\theta}[f(r_\phi)]$로 바꾸면 피적분 함수 $r_\phi f'(r_\phi)$만 남는다.

식 (23)에서 버린 것은 $r_\phi$와 $r^*$의 차이다. $\theta$를 갱신하면 $q_\theta$가 바뀌어 직전의 $r_\phi$는 더 이상 최적이 아니다. 따라서 식 (25)는 비율 추정이 모델의 변화를 계속 따라잡는다는 전제에 기대고 있다고 해석할 수 있다.

두 생성 손실이 표본을 움직이는 방향도 식에서 직접 비교할 수 있다. 이 비교는 해설을 위한 계산이며, 논문은 이 점을 다루지 않는다.

$r_\phi$를 고정하고 $\mathbb{E}_{q(\mathbf{z})}[h(r_\phi(G(\mathbf{z};\theta)))]$를 $\theta$에 대해 내린다고 하자. 그러면 각 표본 $G(\mathbf{z};\theta)$는 $h(r_\phi)$가 작아지는 쪽으로 움직인다. 목표는 데이터에 비해 모델이 확률을 적게 주는 영역, 즉 $r$이 큰 쪽으로 표본을 보내는 것이므로 $h$는 $r$에 대해 감소해야 한다. 클래스 확률 절에서 논문이 든 생성 손실 $-\log(r+1)$(식 (8)), $-\log\mathcal{D}$, $-\log r$은 모두 이 조건을 만족한다.

두 생성 손실에 같은 기준을 적용하면 결과가 갈린다.

- 식 (12): $h(r)=-(rf'(r)-f(r))$다. $f$가 두 번 미분 가능하면 $h'(r)=-rf''(r)$이고, 볼록한 $f$와 $r\ge0$에서 이 값은 0 이하이므로 조건이 항상 성립한다.
- 식 (25): $h(r)=rf'(r)$이고 $h'(r)=f'(r)+rf''(r)$이다. 부호는 $f$에 따라 달라진다.
  - GAN에 대응하는 $f(u)=u\log u-(u+1)\log(u+1)$에서는 $s=1/(r+1)$로 두면 $h'(r)=\log(1-s)+s<0$이다.
  - 제곱오차에 대응하는 $f(u)=u^2/2$에서는 $h'(r)=2r>0$이다.

따라서 식 (25)를 쓸 때는 선택한 $f$에서 피적분 함수 $rf'(r)$가 $r$에 대해 감소하는지 먼저 확인할 필요가 있다.

## 검정 통계량 s(x)를 맞추는 모멘트 정합과 MMD·ABC

마지막 갈래는 두 분포의 모멘트가 같은지를 검정한다. 관심 있는 모멘트를 주는 검정 통계량 $s(\mathbf{x})$를 고르고, 두 분포에서의 기댓값 차이를 줄인다.

$$
\mathcal{L}(\phi,\theta) = (\mathbb{E}_{p^*(\mathbf{x})}[s(\mathbf{x})] - \mathbb{E}_{q_\theta(\mathbf{x})}[s(\mathbf{x})])^2 = (\mathbb{E}_{p^*(\mathbf{x})}[s(\mathbf{x})] - \mathbb{E}_{q(\mathbf{z})}[s(G(\mathbf{z};\theta))])^2 \tag{26}
$$

두 번째 등호는 식 (6)과 같은 변수 변환이다. 이 손실이 분포 일치를 얼마나 강제하는지는 $s$의 선택에 달려 있다. 논문은 이상적으로는 두 분포의 모든 모멘트를 맞추고 싶기 때문에 이 선택이 결정적이라고 강조한다. 식 (26)의 우변에는 $\phi$가 없으므로, $s$가 고정 함수이면 $\theta$만 최적화하는 문제가 된다. Salimans et al.(2016)의 feature matching도 모멘트 정합의 한 형태로, 판별기의 중간층으로 검정 통계량을 정의한다. 이 경우 $s$는 판별기 학습에 따라 함께 바뀐다고 볼 수 있다.

$s$를 재생 커널 힐베르트 공간(reproducing kernel Hilbert space, RKHS) 안에서 정의하면 식 (26)을 커널 함수로 닫힌 형태로 다시 쓸 수 있다. 이것이 최대 평균 불일치(maximum mean discrepancy, MMD) 기준이다. 커널 형태는 유연해서 이미지·문자열·그래프 같은 데이터를 다루기 쉽다. 신경망으로 정의한 암묵적 모델을 MMD로 학습하는 방법은 Li et al.(2015)과 Dziugaite et al.(2015)이 다뤘다. MMD는 보통 계산 비용이 크지만 효율적인 계산법도 나와 있다(Chwialkowski et al., 2015). 문제를 비율 대신 밀도 차(density difference) 추정으로 놓으면 또 다른 목적함수 집합을 얻는다(Sugiyama et al., 2013).

모멘트 정합 관점에서 암묵적 모델을 학습해 온 큰 연구 흐름이 하나 더 있다. 근사 베이즈 계산(approximate Bayesian computation, ABC)이다(Marin et al., 2012). ABC의 모델은 집단유전학·생태학 문제와 관련된 경우가 많고, 이런 시스템에 대한 지식 덕분에 ABC로 시뮬레이터 파라미터를 쉽게 학습할 수 있다. ABC 문헌이 폭넓게 탐구한 도구는 두 가지다.

- 고정 함수와 커널을 포함한 검정 통계량
- 파라미터 사후분포를 학습하는 마르코프 연쇄 몬테카를로(MCMC) 방법

논문은 GAN, ABC, 밀도비 추정 사이에 확장성·응용·이론 면에서 교류할 여지가 크다고 본다. 모멘트 정합 관점을 택하면 Dudley 거리나 Wasserstein 거리 같은 다른 경험적 측도도 다룰 수 있고, 이는 최적 수송(optimal transport)과의 연결로 이어진다(Frogner et al., 2015; Sriperumbudur et al., 2009).

모멘트 정합은 적분 확률 거리(integral probability metric, IPM)로 일반화된다(Sriperumbudur et al., 2009). 논문은 이 표현 덕분에 모멘트 정합, f-발산, 클래스 확률 추정 사이의 관계와 변환을 기술할 수 있다고 설명한다. 같은 연구에 따르면 f-발산과 IPM(MMD, Wasserstein)은 총변동 거리(total variation distance)에서만 겹친다. 따라서 MMD·Wasserstein 기반 손실은 총변동 거리를 제외하면 앞의 f-발산 계열과 다른 손실족이다. 논문은 문제를 Bregman 발산 최소화로 정식화하면 밀도비 추정 방법들이 서로 밀접하게 관련됨을 보일 수 있다고 정리한다.

## φ 단계와 θ 단계를 번갈아 내리는 학습 루프의 구현 조건

앞의 갈래들을 구현 관점에서 모으면 무엇을 학습하는지, 그리고 어떤 생성 손실을 짝짓는지에서 차이가 난다.

| 갈래 | 비율 손실 ($\phi$) | 생성 손실 ($\theta$) | 학습·비교에 쓰는 함수와 출력 제약 |
|---|---|---|---|
| 클래스 확률 추정 | 식 (7) 또는 Table 1의 규칙 | 식 (8), $-\log\mathcal{D}$, $-\log r$ | 판별기 $\mathcal{D}\in[0,1]$ |
| 발산 최소화 | 식 (11) | 식 (12) | 비율 함수 $r_\phi$ |
| 정규화되지 않은 KL | 식 (14)의 앞 두 항 | 같은 식에서 유도 불가 | 비율 함수 $r_\phi>0$ |
| 비율 정합 | 식 (16), 식 (24) | 식 (23) 근사 아래 식 (25) | 비율 함수 $r_\phi\ge0$ |
| 모멘트 정합 | 없음(식 (26)에 $\phi$가 없음) | 식 (26) | 검정 통계량 $s$ |

판별기 절에서 본 몬테카를로 적분과 교대 최적화를 실행 순서로 풀면 다음과 같다. 아래 의사코드는 갱신 순서만 나타낸다. 두 단계의 갱신 횟수 비율과 학습률은 논문에서 지정하지 않는다.

```text
입력: 데이터 표본 X_p, 잠재 분포 q(z), 생성기 G(·; θ), 비율 함수(또는 판별기) 파라미터 φ
반복:
    # φ 단계: θ 고정 (φ가 없는 고정 s의 모멘트 정합이면 생략)
    x_p ← X_p에서 미니배치 추출
    z   ← q(z)에서 미니배치 추출;  x_q ← G(z; θ)    # 이 단계에서 x_q는 상수
    L_φ ← 선택한 비율 손실의 두 기댓값을 x_p, x_q의 표본 평균으로 대체한 값
    φ   ← ∇_φ L_φ 를 이용해 φ 갱신
    # θ 단계: φ 고정
    z   ← q(z)에서 미니배치 추출
    L_θ ← 선택한 생성 손실을 G(z; θ)에서 평가한 표본 평균
          # 식 (26)은 E_p*[s(x)] 항도 있으므로 x_p 미니배치의 s(x_p) 평균을 함께 쓴다
    θ   ← ∇_θ L_θ 를 이용해 θ 갱신                  # 기울기는 G를 통과하는 경로 미분
```

이 루프에서 틀리기 쉬운 지점은 손실의 정의에서 바로 나온다.

- **φ 단계의 기울기 범위.** 비율 손실의 $\mathbb{E}_{q_\theta}$ 항은 표본을 통해 $\theta$에도 의존한다. 그러나 규약상 $\phi$ 단계에서는 $\phi$와 관련된 항만 최적화하므로, 생성 표본은 상수로 다루고 $\phi$에 대한 기울기만 쓴다.
- **출력 범위.** 판별기의 로그 항은 $\mathcal{D}$가 0이나 1에 닿으면 발산하므로 출력이 열린 구간 안에 머물러야 한다. $r_\phi$를 직접 학습하는 갈래에서는 밀도비가 음수일 수 없으므로 식 (16)처럼 $r_\phi\ge0$을 지켜야 하고, $f(u)=u\log u$처럼 $f'$에 $\log r$가 들어가는 경우에는 $r_\phi>0$이어야 한다.
- **판별기 출력을 밀도비로 쓸 때.** $\pi\ne1/2$로 학습했다면 식 (3)에서 본 $(1-\pi)/\pi$ 보정을 거쳐야 한다.
- **θ 단계의 기울기 경로.** $\theta$에 대한 기울기는 기댓값을 $q(\mathbf{z})$ 위로 옮긴 형태에서 $G$를 통과해 계산된다. 식 (6)·(8)·(12)와 식 (26)의 둘째 등호가 그 형태다. 이 경로는 $G$가 미분 가능할 때만 열린다.

## score function 추정량이 막히는 미분 불가능한 시뮬레이터

논문의 유도는 미분 가능한 암묵적 모델로 한정된다. 그러나 실제 응용에서 시뮬레이터는 미분 불가능하거나 이산적인 경우가 많고, 확률미분방정식처럼 다른 방식으로 정의되기도 한다. 어느 경우든 풀어야 할 확률적 최적화는 함수 기댓값의 기울기를 구하는 문제다.

$$
\Delta = \nabla_\theta\,\mathbb{E}_{q_\theta(\mathbf{x})}[f(\mathbf{x})]
$$

여기서 $f$는 f-발산의 $f$가 아니라 기댓값을 취하는 임의의 함수다. 모델이 미분 가능하면 기댓값을 표본추출이 쉬운 $q(\mathbf{z})$ 위로 옮겨 경로 미분 추정량(pathwise derivative estimator) $\Delta=\mathbb{E}_{q(\mathbf{z})}[\nabla_\theta f(G_\theta(\mathbf{z}))]$를 쓸 수 있다. 앞 절들에서 생성 손실을 변수 변환으로 $q(\mathbf{z})$ 위의 기댓값으로 적은 것이 이 추정량을 쓰는 형태다.

미분 불가능한 함수를 만나면 흔히 score function 추정량을 쓸 수 있다고 가정한다. 우도비 추정량, REINFORCE 추정량이라고도 하며 식은 $\Delta=\mathbb{E}_{q_\theta(\mathbf{x})}[f(\mathbf{x})\nabla_\theta\log q_\theta(\mathbf{x})]$이다. 그러나 이 추정량은 밀도 $q_\theta(\mathbf{x})$의 로그 도함수를 요구한다. 암묵적 모델에서는 그 밀도를 모르므로 적용할 수 없다. 논문이 드는 대안은 세 가지다.

1. 약한 도함수(weak derivative)와 이와 관련된 확률적 유한차분 추정량. 순방향 시뮬레이션만 요구하고, 파라미터를 섭동해 기울기를 계산한다(Glasserman, 2003; Fu, 2005).
2. 모멘트 정합과 ABC-MCMC(Marjoram et al., 2003). 중간 정도 차원의 많은 문제에서 성공했다.
3. 기울기를 쓰지 않는 최적화. 베이즈 최적화(Gutmann and Corander, 2016), CMA-ES 같은 진화 탐색, Nelder-Mead 방법 등이 있다(Conn et al., 2009).

논문은 세 접근 모두 의존 구조가 복잡한 고차원 데이터로 확장하려면 새로운 통찰이 필요하다고 본다.

## 손실 선택·평가 지표·베이즈 추론에서 저자들이 남긴 과제

저자들은 밀도비 관점으로 여러 목적함수와 그 관계를 유도했지만, 그중 무엇을 골라야 하는지에 대한 통찰은 얻지 못했다고 밝힌다. 밀도비만 추정하는 더 단순한 설정에서는 Sugiyama et al.(2012a)이 선택에 관한 진술을 내놓았다. 반면 암묵적 생성 모델을 학습할 때의 선택은 아직 불분명하다. 앞에서 본 것처럼 같은 비율 손실에 서로 다른 생성 손실이 짝지어질 수 있으므로, 선택해야 할 공간은 비율 손실 하나를 고르는 것보다 넓다고 볼 수 있다.

평가에 대해서는 두 방향의 진술이 있다. 논문은 앞의 방법으로 언제든 계산할 수 있는 밀도비의 값을 보고 지표로 쓸 수 있다고 제안한다. 동시에 밀도비 추정이 학습된 생성 모델을 일관되게 평가하는 방법을 아직 주지 못했다는 점도 인정한다. 그런 척도가 없으면 공정한 비교가 어렵고, 이는 관련 분야 전체가 겪는 문제라고 덧붙인다. 학습 틀의 정확성을 판정할 이론적 도구도 아직 없으며, 논문은 ABC의 이론적 발전(Frazier et al., 2016)이 이 부분에 도움이 될 수 있다고 본다.

지각 손실(perceptual loss)도 평가 문제를 안고 있다. 이 방식은 사전학습된 판별 신경망(예: VGG 분류기)의 활성 차이를 검정 함수로 쓴다. 픽셀 공간의 재구성 오차보다 지각적 유사도를 잘 잡을 수 있다는 점에서, 논문은 이미지와 레이블의 결합 모델 연구에 강한 동기가 된다고 본다. 그러나 사전학습 망이 레이블과 불변성에 대한 정보를 담고 있어 완전한 비지도 학습이 아니다. 좋은 지표가 없고 공정하게 비교할 수 있는 대상도 레이블과 이미지 정보를 함께 쓰는 다른 결합 모델로 한정되어 평가가 어렵다.

논문이 다룬 것은 파라미터의 점 추정이다. 파라미터의 불확실성을 위험 최소화나 의사결정에 쓰려면 사후분포 $p(\theta\mid\mathbf{x})$를 학습해야 하고, 이것이 ABC의 목표다. ABC는 보통 모멘트 정합으로 이해되지만, 클래스 확률 추정으로 접근한 classifier ABC(Gutmann et al., 2014)도 있다. 저자들은 명시적 모델의 베이즈 추론 도구만큼 다양한 선택지를 암묵적 모델에서도 갖추는 것이 바람직하다고 본다.

저자들은 암묵적 모델과 명시적 모델의 구분이 본질적이지 않다고 적는다. 암묵적 모델의 출력에 간단한 노이즈 모델을 더하면 명시적 모델이 되기 때문이다. 그래도 구분이 유용한 이유로 두 가지를 든다.

- 모델 선택이 쓸 수 있는 학습·추론 원리를 직접 결정한다.
- 데이터 생성 과정에 대한 믿음을 모델로 지정하는 방식이 여러 가지임을 드러낸다.

우도를 지정하면 그 지식을 이용하는 다른 알고리즘도 나온다. 정규화되지 않은 모델에 클래스 확률 기반 검정을 적용한 잡음 대조 추정(noise-contrastive estimation, NCE)이 그 예이고, 방향 그래프 모델의 변분 하한도 마찬가지다. 논문은 모델의 선택, 추론의 선택, 그 결과 나오는 알고리즘을 분명히 구분하려 한다. 같은 도구에 기대는 연구 분야 사이의 연결을 그런 구조적 관점에서 가장 잘 알아볼 수 있다는 이유다.

암묵적 모델을 선택하면 우도 기반 기법은 쓸 수 없다. 대신 비교에 의한 추정은 잠재 변수를 추론하지 않고도 파라미터를 학습하게 해 준다. 실제로는 $q_\theta$가 $p^*$를 표현할 수 없는 잘못 지정된(misspecified) 모델을 다루는 경우가 많으며, 논문은 이때 과제에 따라 최대우도가 아닌 방법이 더 강건한 선택일 수 있다고 지적한다(Huszár, 2015).
