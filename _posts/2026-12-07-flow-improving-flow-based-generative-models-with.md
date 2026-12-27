---
title: "Flow++: Improving Flow-Based Generative Models with Variational Dequantization and Architecture Design"
seo_title: "Flow++ 논문 리뷰: 변분 디퀀타이제이션으로 개선한 흐름 모델"
date: 2026-12-07 10:00:00 +0900
permalink: /posts/flow-improving-flow-based-generative-models-with/
categories:
  - AI
  - Paper Review
tags: [paper-review, normalizing-flow, generative-model, density-estimation, dequantization]
description: "Flow++는 균등 디퀀타이제이션, 아핀 커플링, 합성곱만 쓰는 조건부 네트워크를 각각 변분 디퀀타이제이션, 로지스틱 혼합 CDF 커플링, 셀프 어텐션으로 바꿔 CIFAR10·ImageNet에서 비자기회귀 모델 가운데 가장 낮은 bits/dim을 보고한다."
related: [survae-flows, invertible-residual-networks, variational-lossy-autoencoder, auto-encoding-variational-bayes]
paper:
  authors: "Jonathan Ho, Xi Chen, Aravind Srinivas, Yan Duan, Pieter Abbeel"
  venue: "ICML 2019"
  presentation: "Oral"
  institutions: ["UC Berkeley", "Covariant"]
  notable_authors: ["Pieter Abbeel", "Xi Chen"]
  code: "https://github.com/aravindsrinivas/flowpp"
---

Flow++는 플로우 기반 생성모델(flow-based generative model)이 밀도 추정에서 자기회귀(autoregressive) 모델에 뒤처지는 이유를 다룬다. 정확한 로그우도와 빠른 샘플링은 유지하고, 성능 격차의 원인을 세 가지 설계 선택에서 찾는다. 균등 노이즈 디퀀타이제이션(dequantization)은 학습된 노이즈 분포를 쓰는 변분 디퀀타이제이션으로 바꾼다. 아핀 커플링은 로지스틱 혼합 CDF 커플링으로 바꾼다. 합성곱만 쓰던 조건부 네트워크에는 셀프 어텐션(self-attention)을 섞는다. 그 결과 CIFAR10(중요도 샘플 16384개로 평가)과 ImageNet 32x32·64x64의 무조건부 밀도 추정에서 비자기회귀 모델 가운데 가장 낮은 bits/dim을 보고한다.

## 자기회귀 모델과의 bits/dim 격차와 플로우 모델의 세 가지 병목

자기회귀 모델은 여러 실제 데이터셋에서 가장 좋은 밀도 추정 성능을 내지만, 자기회귀 구조 때문에 샘플링이 느리다. 역자기회귀(inverse autoregressive) 모델은 샘플링이 빠르지만 최대우도로 효율적으로 학습할 수 없다. NICE·RealNVP·Glow 같은 비자기회귀 플로우 모델은 샘플링과 추론이 모두 효율적이지만, 밀도 추정 벤치마크에서는 자기회귀 모델에 뒤처져 왔다. 논문은 빠른 샘플링, 빠른 추론, 강한 밀도 추정을 함께 갖춘 모델을 목표로 삼고 이 격차를 줄이려 한다.

플로우 모델은 관측 데이터 $\mathbf{x}$를 표준 가우시안 잠재변수 $\mathbf{z}=f(\mathbf{x})$로 보내는 가역 변환 $f$다. $f$는 역변환과 야코비안 행렬식을 계산할 수 있는(tractable) 단순한 가역 변환들을 $f = f_1\circ\cdots\circ f_L$로 합성해 만든다. 샘플링할 때는 $\mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$를 뽑아 $f^{-1}(\mathbf{z}) = f_L^{-1}\circ\cdots\circ f_1^{-1}(\mathbf{z})$를 계산한다. 학습에서는 다음 로그우도를 직접 최대화한다.

$$
\log p(\mathbf{x}) = \log \mathcal{N}(f(\mathbf{x}); \mathbf{0}, \mathbf{I}) + \sum_{i=1}^{L} \log \left| \det \frac{\partial f_i}{\partial f_{i-1}} \right| \tag{1}
$$

첫 항은 변환된 점이 표준 가우시안 아래에서 얼마나 그럴듯한지를 잰다. 둘째 항은 $L$개 층의 야코비안 행렬식 로그를 모두 더해, 변환이 늘리거나 줄인 부피를 보정한다. 둘째 항 때문에 각 층은 행렬식을 싸게 계산할 수 있는 구조여야 한다. 이 제약을 지키면서 표현력을 얻는 장치가 커플링 층(coupling layer)이다.

논문은 기존 플로우 모델의 세 가지 설계 선택을 병목으로 지목하고 각각을 대체한다.

| 기존 설계 | 논문이 지적한 문제 | Flow++의 대안 |
|---|---|---|
| 균등 노이즈 디퀀타이제이션 | 최적이 아니며 학습 손실과 일반화를 모두 해친다 | 플로우로 만든 노이즈 분포를 쓰는 변분 디퀀타이제이션 |
| 아핀 커플링 | 표현력이 부족하다 | 로지스틱 혼합 CDF 커플링 |
| 커플링 조건부 네트워크의 합성곱 층 | 충분히 강력하지 않다 | 조건부 네트워크에 셀프 어텐션 추가 |

## 균등 노이즈 디퀀타이제이션이 이산 로그우도의 하한이 되는 과정

CIFAR10·ImageNet 같은 이미지 데이터는 연속 신호를 이산 값으로 양자화해 기록한 것이다. 연속 밀도 모델을 이산 데이터에 그대로 맞추면, 모든 확률 질량을 이산 데이터 점 위에 올리는 퇴화(degenerate) 해가 나온다(Uria et al., 2013). 흔한 해법은 두 단계로 이뤄진다. 먼저 디퀀타이제이션으로 이산 분포를 연속 분포로 바꾼 뒤, 그 결과를 연속 밀도 모델로 모델링한다.

기존 연구에서 기본으로 쓰는 방식은 균등 노이즈다. $D$차원 이산 데이터 $\mathbf{x}$의 각 성분은 $\{0,1,\dots,255\}$의 값을 가진다. 여기에 각 이산 칸의 폭만큼 노이즈를 더해 $\mathbf{y}=\mathbf{x}+\mathbf{u}$, $\mathbf{u}\sim\mathcal{U}[0,1)^D$로 만든다. Theis et al. (2015)은 이 $\mathbf{y}$에 연속 밀도 $p_{\text{model}}$을 학습하는 것이 다음 이산 모델 $P_{\text{model}}$의 로그우도 하한을 최대화하는 것과 같다고 해석한다.

$$
P_{\text{model}}(\mathbf{x}) := \int_{[0,1)^D} p_{\text{model}}(\mathbf{x} + \mathbf{u}) \, d\mathbf{u} \tag{2}
$$

$P_{\text{model}}(\mathbf{x})$는 연속 밀도가 단위 초입방체 $\mathbf{x}+[0,1)^D$에 올린 질량이다. 원래 이산 분포를 $P_{\text{data}}$, 균등 디퀀타이즈된 분포를 $p_{\text{data}}$라 하면 다음이 성립한다.

$$
\begin{aligned}
&\mathbb{E}_{\mathbf{y} \sim p_{\text{data}}} [\log p_{\text{model}}(\mathbf{y})] && \text{(3)} \\
&= \sum_{\mathbf{x}} P_{\text{data}}(\mathbf{x}) \int_{[0,1)^D} \log p_{\text{model}}(\mathbf{x} + \mathbf{u}) \, d\mathbf{u} && \text{(4)} \\
&\le \sum_{\mathbf{x}} P_{\text{data}}(\mathbf{x}) \log \int_{[0,1)^D} p_{\text{model}}(\mathbf{x} + \mathbf{u}) \, d\mathbf{u} && \text{(5)} \\
&= \mathbb{E}_{\mathbf{x} \sim P_{\text{data}}} [\log P_{\text{model}}(\mathbf{x})] && \text{(6)}
\end{aligned}
$$

식 (3)에서 (4)로 넘어가는 단계는 $\mathbf{y}$의 생성 과정을 그대로 풀어쓴 것이다. $\mathbf{x}\sim P_{\text{data}}$를 고르고, 부피가 1인 초입방체 위에서 균등 노이즈를 더한다. 부피가 1이므로 (4)의 적분은 $\mathbf{u}\sim\mathcal{U}[0,1)^D$에 대한 기댓값과 같다. 로그는 오목 함수이므로 젠센 부등식(Jensen's inequality)을 적용하면, 로그를 적분 밖으로 꺼낸 (5)가 상한이 된다. (6)은 식 (2)의 정의를 대입한 것이다. 저자들의 결론은 다음과 같다. 이 목적함수는 이산 모델의 로그우도로 위에서 막혀 있으므로, 연속 모델이 이산 점 위로 퇴화해 무너질 수 없다.

식 (2)의 정의를 따라가면 이 상한의 값도 구할 수 있다. 서로 다른 정수 벡터 $\mathbf{x}$에 대한 초입방체 $\mathbf{x}+[0,1)^D$는 서로 겹치지 않는다. 따라서 $\sum_{\mathbf{x}} P_{\text{model}}(\mathbf{x}) \le \int p_{\text{model}} = 1$이고, 모든 $\mathbf{x}$에서 $\log P_{\text{model}}(\mathbf{x})\le 0$이다. 결국 식 (3)의 목적함수는 어떤 $p_{\text{model}}$을 쓰더라도 0을 넘지 못한다.

균등 디퀀타이제이션은 퇴화를 막는 대신 $p_{\text{model}}$에 까다로운 조건을 요구한다. 데이터 $\mathbf{x}$ 주위의 단위 초입방체 $\mathbf{x}+[0,1)^D$마다 균등한 밀도를 할당해야 한다는 것이다. 저자들은 신경망 밀도 모델 같은 매끄러운 함수 근사기가 이런 밀도를 잘 맞추기는 어렵고 부자연스럽다고 본다.

## 노이즈 분포 q를 조건부 플로우로 학습하는 변분 디퀀타이제이션

변분 디퀀타이제이션은 최적화 목표는 그대로 두고, 노이즈 분포를 학습 대상으로 바꾼다. 최대화하는 대상은 여전히 식 (2)의 $P_{\text{model}}$ 로그우도다. 대신 $\mathbf{u}\in[0,1)^D$에 지지(support)를 둔 노이즈 분포 $q(\mathbf{u}\mid\mathbf{x})$를 도입하고, 이를 근사 사후분포로 취급한다.

$$
\begin{aligned}
&\mathbb{E}_{\mathbf{x} \sim P_{\text{data}}} [\log P_{\text{model}}(\mathbf{x})] && \text{(7)} \\
&= \mathbb{E}_{\mathbf{x} \sim P_{\text{data}}} \left[ \log \int_{[0,1)^D} q(\mathbf{u}\mid\mathbf{x}) \frac{p_{\text{model}}(\mathbf{x} + \mathbf{u})}{q(\mathbf{u}\mid\mathbf{x})} \, d\mathbf{u} \right] && \text{(8)} \\
&\ge \mathbb{E}_{\mathbf{x} \sim P_{\text{data}}} \left[ \int_{[0,1)^D} q(\mathbf{u}\mid\mathbf{x}) \log \frac{p_{\text{model}}(\mathbf{x} + \mathbf{u})}{q(\mathbf{u}\mid\mathbf{x})} \, d\mathbf{u} \right] && \text{(9)} \\
&= \mathbb{E}_{\mathbf{x} \sim P_{\text{data}}} \mathbb{E}_{\mathbf{u} \sim q(\cdot\mid\mathbf{x})} \left[ \log \frac{p_{\text{model}}(\mathbf{x} + \mathbf{u})}{q(\mathbf{u}\mid\mathbf{x})} \right] && \text{(10)}
\end{aligned}
$$

(8)은 적분 안에 $q$를 곱하고 나눈 식이다. (9)는 $q(\cdot\mid\mathbf{x})$를 측도로 삼아 젠센 부등식을 적용한 단계다. 이 하한은 지지가 $[0,1)^D$인 모든 $q$에 대해 성립한다.

(10)을 두 항으로 나누면 각 항이 하는 일이 드러난다. 첫째 항은 $\mathbb{E}_q[\log p_{\text{model}}(\mathbf{x}+\mathbf{u})]$이고, 둘째 항은 $\mathbb{E}_q[-\log q(\mathbf{u}\mid\mathbf{x})]$다. 둘째 항이 없다면, 초입방체 안에서 $p_{\text{model}}$이 가장 큰 한 점으로 $q$가 몰릴수록 목적함수가 커진다. 둘째 항은 이런 집중을 억제한다.

논문은 (10)과 실제 기대 로그우도의 차이가 정확히 $\mathbb{E}_{\mathbf{x}\sim P_{\text{data}}}[D_{\mathrm{KL}}(q(\mathbf{u}\mid\mathbf{x})\,\Vert\,p_{\text{model}}(\mathbf{u}\mid\mathbf{x}))]$라고 쓴다. 연속 밀도를 초입방체 안으로 제한하고 식 (2)로 정규화한 조건부 밀도를 $p_{\text{model}}(\mathbf{u}\mid\mathbf{x}) := p_{\text{model}}(\mathbf{x}+\mathbf{u})/P_{\text{model}}(\mathbf{x})$로 두면 이 관계를 직접 검산할 수 있다.

$$
\log P_{\text{model}}(\mathbf{x}) - \mathbb{E}_{\mathbf{u}\sim q(\cdot\mid\mathbf{x})}\left[\log\frac{p_{\text{model}}(\mathbf{x}+\mathbf{u})}{q(\mathbf{u}\mid\mathbf{x})}\right] = \mathbb{E}_{\mathbf{u}\sim q(\cdot\mid\mathbf{x})}\left[\log \frac{q(\mathbf{u}\mid\mathbf{x})}{p_{\text{model}}(\mathbf{x}+\mathbf{u})/P_{\text{model}}(\mathbf{x})}\right]
$$

$\log P_{\text{model}}(\mathbf{x})$는 $\mathbf{u}$에 의존하지 않으므로 기댓값 안으로 넣을 수 있다. 그러면 오른쪽이 KL 발산이 된다. 따라서 $q$가 초입방체 안의 모델 밀도 모양과 일치할 때 하한이 정확해진다.

균등 디퀀타이제이션은 이 틀의 특수한 경우다. $q$가 $\mathbf{x}$를 무시하는 $\mathcal{U}[0,1)^D$이면 $[0,1)^D$ 위에서 $\log q = 0$이므로 (10)이 (4)와 같아진다. 이때 간극은 균등분포와 $p_{\text{model}}(\mathbf{u}\mid\mathbf{x})$ 사이의 KL이다. 이 간극을 0으로 만들려면 $p_{\text{model}}$이 각 초입방체 안에서 평평해질 수밖에 없다. 저자들은 바로 이 구조를 근거로, 표현력이 없는 균등 $q$가 만든 하한의 느슨함을 메우기 위해 $p_{\text{model}}$이 부자연스러운 균등 밀도를 떠안게 된다고 말한다.

표현력 있는 플로우 기반 $q$를 쓰면 이 제약이 풀린다. $p_{\text{model}}$은 초입방체 안에서 밀도를 유연하게 배치할 수 있고, $q(\mathbf{u}\mid\mathbf{x})$가 그 모양을 따라간다. 저자들은 이것이 $p_{\text{model}}$에 더 자연스러운 과제이며, 학습 손실과 일반화 손실을 모두 개선한다고 주장한다.

저자들은 $q$를 조건부 플로우 생성모델 $\mathbf{u}=q_{\mathbf{x}}(\boldsymbol{\epsilon})$로 두고, $\boldsymbol{\epsilon}\sim p(\boldsymbol{\epsilon})=\mathcal{N}(\boldsymbol{\epsilon};\mathbf{0},\mathbf{I})$로 정한다. 그러면 $q(\mathbf{u}\mid\mathbf{x}) = p(q_{\mathbf{x}}^{-1}(\mathbf{u}))\cdot\lvert\partial q_{\mathbf{x}}^{-1}/\partial\mathbf{u}\rvert$이고, 목적함수는 다음과 같다.

$$
\begin{aligned}
&\mathbb{E}_{\mathbf{x} \sim P_{\text{data}}} [\log P_{\text{model}}(\mathbf{x})] && \text{(11)} \\
&\ge \mathbb{E}_{\mathbf{x} \sim P_{\text{data}},\, \boldsymbol{\epsilon} \sim p} \left[ \log \frac{p_{\text{model}}(\mathbf{x} + q_{\mathbf{x}}(\boldsymbol{\epsilon}))}{p(\boldsymbol{\epsilon}) \lvert \partial q_{\mathbf{x}} / \partial \boldsymbol{\epsilon}\rvert^{-1}} \right] && \text{(12)}
\end{aligned}
$$

(10)에서 (12)로 넘어가는 과정은 $\mathbf{u}=q_{\mathbf{x}}(\boldsymbol{\epsilon})$ 치환이다. 이 점에서 $\lvert\partial q_{\mathbf{x}}^{-1}/\partial\mathbf{u}\rvert = \lvert\partial q_{\mathbf{x}}/\partial\boldsymbol{\epsilon}\rvert^{-1}$이므로, (12)의 분모는 곧 $q(\mathbf{u}\mid\mathbf{x})$다. 이와 함께 $\mathbf{u}\sim q$에 대한 기댓값이 $\boldsymbol{\epsilon}\sim p$에 대한 기댓값으로 바뀐다.

이 치환은 목적함수를 미분 가능하게 만든다. 무작위성은 고정된 분포를 따르는 $\boldsymbol{\epsilon}$으로 옮겨가고, $q$의 파라미터는 미분 가능한 사상 $q_{\mathbf{x}}$ 안에만 남는다. 이 논문에서는 $p_{\text{model}}$도 플로우 $\mathbf{x}=f^{-1}(\mathbf{z})$다. 따라서 $f(\mathbf{x}+q_{\mathbf{x}}(\boldsymbol{\epsilon}))$는 $f$와 $q$의 파라미터 모두에 대해 미분할 수 있다. 저자들은 경로 미분 추정량(pathwise derivative estimator)으로 확률적 그래디언트를 계산해 $p_{\text{model}}$과 $q$를 함께 최대화한다. 식 (1)과 (12)를 학습 한 단계의 계산 순서로 풀어쓰면 다음과 같다.

```text
입력: 이산 이미지 x (각 성분 ∈ {0, ..., 255})
1. ε ~ N(0, I)
2. u = q_x(ε)와 log|∂q_x/∂ε|를 함께 계산            # u는 [0,1)^D 안이어야 한다
3. y = x + u
4. z = f(y)와 각 층의 log|det|를 함께 계산
5. log p_model(y) = log N(z; 0, I) + Σ_i log|det ∂f_i/∂f_{i-1}|    # 식 (1)
6. log q(u|x)     = log p(ε) − log|∂q_x/∂ε|                        # 식 (12)의 분모
7. 목적 = log p_model(y) − log q(u|x)  →  f와 q의 파라미터에 대해 경사 상승
```

구현할 때 확인할 점은 식 (12)의 형태에서 바로 도출된다.

- 식 (12)에는 $q_{\mathbf{x}}$의 정방향 계산과 그 야코비안만 등장한다. 학습 중에는 $q_{\mathbf{x}}^{-1}$을 계산할 필요가 없다.
- $q_{\mathbf{x}}$의 출력은 $[0,1)^D$ 안에 있어야 한다. 하한 (8)–(10)이 지지가 $[0,1)^D$인 $q$를 전제로 하기 때문이다. 논문은 아키텍처 세부를 공개 코드에 맡겨 두었으므로, 출력 범위를 맞추는 구체적인 변환은 코드에서 확인해야 한다.
- 모델에서 샘플을 뽑는 경로 $f^{-1}(\mathbf{z})$에는 $q$가 쓰이지 않는다. $q$는 학습 목적식 (12)에서만 쓰이는 구성요소다.

## 아핀 커플링을 로지스틱 혼합 CDF로 일반화한 원소별 변환

Flow++는 아핀 커플링 층(Dinh et al., 2016)에서 출발한다. 이 층은 $\mathbf{x}$의 성분을 $\mathbf{x}_1, \mathbf{x}_2$로 나누고 다음과 같이 변환한다.

$$
\mathbf{y}_1 = \mathbf{x}_1, \qquad \mathbf{y}_2 = \mathbf{x}_2 \cdot \exp(\mathbf{a}_\theta(\mathbf{x}_1)) + \mathbf{b}_\theta(\mathbf{x}_1) \tag{13}
$$

$\cdot$과 $\exp$는 각각 원소별 곱과 원소별 지수다. $\mathbf{a}_\theta, \mathbf{b}_\theta$는 $\mathbf{x}_1$을 입력으로 받는 신경망의 출력이다. 역변환과 로그 행렬식은 다음과 같다.

$$
\begin{aligned}
\mathbf{x}_1 &= \mathbf{y}_1, && \text{(14)} \\
\mathbf{x}_2 &= (\mathbf{y}_2 - \mathbf{b}_\theta(\mathbf{y}_1)) \cdot \exp(-\mathbf{a}_\theta(\mathbf{y}_1)), && \text{(15)} \\
\log \left| \frac{\partial \mathbf{y}}{\partial \mathbf{x}} \right| &= \mathbf{1}^\top \mathbf{a}_\theta(\mathbf{x}_1) && \text{(16)}
\end{aligned}
$$

식 (16)이 단순한 이유는 식 (13)의 야코비안을 블록으로 나눠 보면 알 수 있다.

$$
\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \begin{pmatrix} \mathbf{I} & \mathbf{0} \\ \partial \mathbf{y}_2/\partial \mathbf{x}_1 & \operatorname{diag}\big(\exp(\mathbf{a}_\theta(\mathbf{x}_1))\big) \end{pmatrix}
$$

이 행렬은 블록 하삼각 행렬이므로 행렬식은 대각 성분의 곱이다. 로그를 취하면 $\mathbf{a}_\theta$ 성분의 합만 남는다. 왼쪽 아래 블록 $\partial \mathbf{y}_2/\partial \mathbf{x}_1$은 아무리 복잡해도 행렬식에 영향을 주지 않는다. 역변환 (14)–(15)도 $\mathbf{y}_1=\mathbf{x}_1$에서 $\mathbf{a}_\theta, \mathbf{b}_\theta$를 다시 계산하면 끝난다. 신경망 자체의 역을 구할 필요는 없다. 분할 $\mathbf{x}\mapsto(\mathbf{x}_1,\mathbf{x}_2)$은 보통 채널 방향으로 하거나, 공간상의 체커보드 패턴으로 한다.

이 구조에서 신경망은 $\mathbf{x}_1$에 대해 얼마든지 복잡해도 된다. 그러나 $\mathbf{x}_2$의 각 성분이 받는 변환은 원소별 아핀 변환으로 고정된다. 저자들은 이 원소별 아핀 변환을 더 일반적인 비선형 원소별 변환으로 보강했을 때 밀도 모델링 성능이 좋아지는 것을 실험에서 확인했다고 쓴다. 제안하는 변환은 $\mathbf{x}_2$의 스칼라 성분 $x$ 하나에 세 단계를 차례로 적용한다. $K$개 로지스틱 분포 혼합의 누적분포함수(CDF), 역시그모이드, 아핀 변환이다.

$$
x \longmapsto \sigma^{-1} \left( \mathrm{MixLogCDF}(x; \boldsymbol{\pi}, \boldsymbol{\mu}, \mathbf{s}) \right) \cdot \exp(a) + b \tag{17}
$$

$$
\mathrm{MixLogCDF}(x; \boldsymbol{\pi}, \boldsymbol{\mu}, \mathbf{s}) := \sum_{i=1}^{K} \pi_i \, \sigma \left( (x - \mu_i) \cdot \exp(-s_i) \right) \tag{18}
$$

$\boldsymbol{\pi}, \boldsymbol{\mu}, \mathbf{s}$는 각각 혼합 확률, 평균, 로그 스케일이다. $\mathbf{x}_2$의 성분마다 이 파라미터들과 $a, b$가 따로 필요하다. 그래서 $\mathbf{x}_1$에 작용하는 신경망은 벡터 $\mathbf{a}_\theta(\mathbf{x}_1), \mathbf{b}_\theta(\mathbf{x}_1)$와, 마지막 축의 크기가 $K$인 텐서 $\boldsymbol{\pi}_\theta(\mathbf{x}_1), \boldsymbol{\mu}_\theta(\mathbf{x}_1), \mathbf{s}_\theta(\mathbf{x}_1)$를 출력한다. $\mathbf{x}_2$의 성분 하나당 $3K+2$개 값이다. 커플링 변환은 다음과 같다.

$$
\begin{aligned}
\mathbf{y}_1 &= \mathbf{x}_1, && \text{(19)} \\
\mathbf{y}_2 &= \sigma^{-1} \left( \mathrm{MixLogCDF}(\mathbf{x}_2; \boldsymbol{\pi}_\theta(\mathbf{x}_1), \boldsymbol{\mu}_\theta(\mathbf{x}_1), \mathbf{s}_\theta(\mathbf{x}_1)) \right) \cdot \exp(\mathbf{a}_\theta(\mathbf{x}_1)) + \mathbf{b}_\theta(\mathbf{x}_1) && \text{(20)}
\end{aligned}
$$

식 (17)의 세 단계는 서로 다른 역할을 맡는다.

- **혼합 CDF**는 실수 전체를 $(0,1)$로 보내는 단조 증가 비선형 사상이다. $\pi_i$가 혼합 확률이고 각 로지스틱 CDF가 증가함수이므로, 그 가중합도 단조 증가한다.
- **역시그모이드** $\sigma^{-1}$은 $(0,1)$을 다시 실수 전체로 보낸다. 논문은 이 단계 덕분에 역변환이 항상 존재한다고 설명한다. 역방향에서 임의의 실수 $y$에 대해 $(y-b)\exp(-a)$를 구하고 $\sigma$를 적용하면, 그 값은 언제나 혼합 CDF의 치역 $(0,1)$ 안에 들어온다.
- **마지막 아핀 변환** $\exp(a), b$는 아핀 커플링과 같은 스케일·이동을 맡는다.

새 변환은 기존 설계를 특수한 경우로 포함한다. $K=1$로 두면 $\sigma^{-1}(\sigma((x-\mu)e^{-s})) = (x-\mu)e^{-s}$이다. 이때 식 (17)은 $x\cdot e^{a-s} + (b - \mu e^{a-s})$라는 아핀 변환이 된다. 즉 아핀 커플링은 $K=1$인 경우이고, 혼합 성분을 늘리면 원소별 변환이 곡선 형태를 띠게 된다.

역변환과 야코비안의 계산 비용은 방향에 따라 다르다. 논문에 따르면 혼합 CDF는 단조 증가 함수이므로 이분법(bisection)으로 역을 효율적으로 구할 수 있다. 야코비안 행렬식을 구하려면 로지스틱 혼합의 확률밀도함수를 계산해야 하지만, 이 계산은 어렵지 않다. 식 (17)을 $x$로 미분하면 성분 하나의 기여를 구체적으로 쓸 수 있다. $F=\mathrm{MixLogCDF}$, $z_i=(x-\mu_i)e^{-s_i}$로 두면 다음과 같다.

$$
\frac{\partial y}{\partial x} = \exp(a)\,\frac{F'(x)}{F(x)\,(1-F(x))}, \qquad F'(x) = \sum_{i=1}^{K}\pi_i\,\sigma(z_i)\,(1-\sigma(z_i))\,e^{-s_i}
$$

$\mathbf{x}_1$이 주어지면 $\mathbf{y}_2$의 각 성분은 자기 성분의 $x$에만 의존한다. 그래서 식 (16)과 같은 삼각 구조가 유지되고, 커플링 층의 로그 행렬식은 $\mathbf{x}_2$ 성분별 $\log\lvert\partial y/\partial x\rvert$를 더한 값이다.

식 (17)–(18)을 스칼라 성분 하나에 그대로 옮기면 아래 코드가 된다. 인자 `pi, mu, log_s, a, b`는 조건부 네트워크가 $\mathbf{x}_1$에서 계산한 해당 성분의 값이다. 배치 처리와 수치 안정화는 생략했다.

```python
import math

def sigmoid(t):
    return 1.0 / (1.0 + math.exp(-t))

def mix_logistic_cdf_pdf(x, pi, mu, log_s):
    """식 (18)의 F(x)와 도함수 F'(x). pi, mu, log_s는 길이 K."""
    F, dF = 0.0, 0.0
    for p, m, ls in zip(pi, mu, log_s):
        z = (x - m) * math.exp(-ls)
        sz = sigmoid(z)
        F += p * sz
        dF += p * sz * (1.0 - sz) * math.exp(-ls)
    return F, dF

def coupling_forward(x, pi, mu, log_s, a, b):
    """식 (20)을 x2의 스칼라 성분 하나에 적용: y와 log|dy/dx|."""
    F, dF = mix_logistic_cdf_pdf(x, pi, mu, log_s)
    y = math.log(F / (1.0 - F)) * math.exp(a) + b        # σ^{-1}(F) = log(F / (1 - F))
    log_det = math.log(dF) - math.log(F) - math.log(1.0 - F) + a
    return y, log_det

def coupling_inverse(y, pi, mu, log_s, a, b, lo, hi, n_iter):
    """F(x) = σ((y - b)·exp(-a))를 이분법으로 푼다. 구간은 F(lo) < t < F(hi)를 만족해야 한다."""
    t = sigmoid((y - b) * math.exp(-a))
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if mix_logistic_cdf_pdf(mid, pi, mu, log_s)[0] < t:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
```

구현할 때는 다음 세 가지를 주의해야 한다.

- **방향별 비용**: 학습 방향($\mathbf{x}\to\mathbf{z}$)에서는 정방향 변환과 로그 행렬식을 닫힌 형태로 계산할 수 있다. 반면 샘플링 방향($\mathbf{z}\to\mathbf{x}$)에서는 성분마다 이분법을 반복해야 한다. 아핀 커플링의 역변환 (15)가 닫힌 형태였던 것과 대조된다. 탐색 구간과 반복 횟수는 구현하는 쪽에서 정해야 한다.
- **혼합 확률 정규화**: 단조성과 치역 $(0,1)$은 $\boldsymbol{\pi}$가 혼합 확률이라는 조건, 즉 각 값이 음이 아니고 합이 1이라는 조건에 의존한다. 따라서 조건부 네트워크의 $\boldsymbol{\pi}$ 출력은 이 조건을 만족하도록 정규화해야 한다.
- **수치 안정성**: 로그 행렬식에 $\log F$와 $\log(1-F)$가 들어가므로, $F$가 0이나 1에 가까운 영역에서는 수치 안정성을 따로 확인해야 한다.

## 3×3 합성곱과 4-헤드 셀프 어텐션을 쌓은 커플링 조건부 네트워크

원소별 변환의 표현력을 높이는 것만으로는 충분하지 않았다. 저자들은 $\mathbf{x}_1$을 조건으로 받아 $\boldsymbol{\pi}, \boldsymbol{\mu}, \mathbf{s}, \mathbf{a}, \mathbf{b}$를 만드는 신경망의 표현력을 높이는 것도 결정적이었다고 쓴다. 가장 좋은 결과는 합성곱과 멀티헤드 셀프 어텐션을 게이트 잔차 네트워크(gated residual network)로 쌓은 구조에서 나왔다(Mishra et al., 2018; Chen et al., 2017). 이 구조는 [Transformer](/posts/attention-is-all-you-need/)와 비슷하지만, 위치별 피드포워드 층 대신 3×3 합성곱 층을 쓴다.

네트워크는 블록을 쌓아 만든다. 각 블록은 두 층을 잔차 방식으로 연결하고, 잔차 연결마다 그 뒤에 층 정규화(layer normalization)를 둔다. 아래 표기에서 블록 안의 두 층 순서는 논문이 나열한 순서를 따랐다.

```text
Conv = Input → Nonlinearity → Conv3x3 → Nonlinearity → Gate
Attn = Input → Conv1x1 → MultiHeadSelfAttention → Gate
Gate = 채널 수를 두 배로 늘리는 Conv1x1 → gated linear unit

블록:      h ← LayerNorm(h + Conv(h))
           h ← LayerNorm(h + Attn(h))
네트워크:  블록 × N → 최종 합성곱 (변환 파라미터에 필요한 채널 수로 확장)
```

합성곱 층은 [PixelCNN++](/posts/pixelcnn-improving-the-pixelcnn-with-discretized/)(Salimans et al., 2017)의 것과 같고, 멀티헤드 셀프 어텐션은 Transformer(Vaswani et al., 2017)의 것과 같다. 게이트에는 Dauphin et al. (2016)의 게이트 선형 유닛(gated linear unit)을 쓴다. 헤드 수는 모든 실험에서 4로 고정했고, 저자들은 그 이유를 실험 초기에 효과가 있었기 때문이라고 밝힌다. 헤드 수는 ablation 대상이 아니다. 마지막 합성곱은 채널 수를 변환 파라미터, 즉 앞 절에서 본 $\mathbf{x}_2$ 성분당 $3K+2$개 값을 표현하는 데 필요한 만큼 늘린다.

CIFAR10 모델의 커플링 구성은 다음과 같다.

| 해상도 | 분할 방식 | 커플링 층 수 |
|---|---|---|
| 32x32 | 체커보드 | 4 |
| 16x16 | 채널 | 2 |
| 16x16 | 체커보드 | 3 |

각 커플링 층은 합성곱-어텐션 블록 10개로 이뤄지고, 모든 블록의 필터 수는 96이다. 그 밖에 다음 구성요소를 쓴다.

- RealNVP(Dinh et al., 2016)의 체커보드 분할·채널 분할·다운샘플링 플로우
- 모든 커플링 플로우 앞에 둔 Glow(Kingma & Dhariwal, 2018)의 가역 1x1 합성곱
- Glow의 actnorm 변형: 채널 단위가 아니라 모든 활성값을 각각 독립적으로 정규화한다
- 학습 설정: 가중치 정규화(weight normalization)와 데이터 의존 초기화(Salimans & Kingma, 2016)

다른 실험의 아키텍처와 세부 설정은 공개 코드에서 확인할 수 있다고 논문은 밝힌다.

## CIFAR10·ImageNet bits/dim 비교와 중요도 샘플 수에 따른 평가 차이

무조건부 이미지 모델링 결과는 차원당 비트(bits/dim)로 보고하며, 값이 낮을수록 좋다.

| 계열 | 모델 | CIFAR10 | ImageNet 32x32 | ImageNet 64x64 |
|---|---|:---:|:---:|:---:|
| 비자기회귀 | RealNVP (Dinh et al., 2016) | 3.49 | 4.28 | – |
| 비자기회귀 | Glow (Kingma & Dhariwal, 2018) | 3.35 | 4.09 | 3.81 |
| 비자기회귀 | IAF-VAE (Kingma et al., 2016) | 3.11 | – | – |
| 비자기회귀 | **Flow++** | **3.08** | **3.86** | **3.69** |
| 자기회귀 | Multiscale PixelCNN (Reed et al., 2017) | – | 3.95 | 3.70 |
| 자기회귀 | PixelCNN (van den Oord et al., 2016b) | 3.14 | – | – |
| 자기회귀 | PixelRNN (van den Oord et al., 2016b) | 3.00 | 3.86 | 3.63 |
| 자기회귀 | Gated PixelCNN (van den Oord et al., 2016c) | 3.03 | 3.83 | 3.57 |
| 자기회귀 | PixelCNN++ (Salimans et al., 2017) | 2.92 | – | – |
| 자기회귀 | Image Transformer (Parmar et al., 2018) | 2.90 | 3.77 | – |
| 자기회귀 | PixelSNAIL (Chen et al., 2017) | 2.85 | 3.80 | 3.52 |

비자기회귀 모델 가운데 Flow++는 세 열 모두에서 가장 낮은 값을 기록한다. CIFAR10에서 그다음으로 낮은 IAF-VAE는 3.11이고, Flow++는 3.08이다. 자기회귀 모델에 대해 저자들은 두 가지를 주장한다. Flow++가 1세대 PixelCNN 계열(van den Oord et al., 2016b)과 대등하고, Multiscale PixelCNN(Reed et al., 2017)보다 낫다는 것이다. 2016b의 두 행과 비교하면, CIFAR10의 3.08은 PixelCNN 3.14와 [PixelRNN](/posts/pixel-recurrent-neural-networks/) 3.00 사이에 있다. ImageNet 32x32에서는 PixelRNN과 같은 3.86이다. 반면 ImageNet 64x64에서는 PixelRNN이 3.63으로 Flow++의 3.69보다 낮다. Multiscale PixelCNN은 ImageNet 32x32에서 3.95, 64x64에서 3.70이다. 열마다 가장 낮은 자기회귀 모델은 모두 Flow++보다 낮다. CIFAR10과 ImageNet 64x64에서는 [PixelSNAIL](/posts/pixelsnail-an-improved-autoregressive-generative/)(2.85, 3.52)이, ImageNet 32x32에서는 Image Transformer(3.77)가 가장 낮다.

평가 조건은 데이터셋마다 다르다. CIFAR10은 중요도 샘플(importance sample) 16384개로, ImageNet은 샘플 1개로 평가했다(Burda et al., 2015). 같은 CIFAR10 모델을 샘플 1개로 평가하면 3.12 bits/dim이 나오고, 이 값은 표의 IAF-VAE 3.11보다 높다. 따라서 CIFAR10에서 비자기회귀 모델 1위라는 순위는 16384개 샘플로 평가했을 때의 결과다.

평가 하드웨어에 따라서도 결과가 달라진다. ImageNet 32x32·64x64 결과는 NVIDIA DGX-1에서 평가한 값이고, 저자들은 NVIDIA Titan X GPU에서 평가하면 0.01 bits/dim 나빠진다고 밝힌다. ImageNet 64x64에서 Multiscale PixelCNN 3.70과 Flow++ 3.69의 차이는 0.01 bits/dim으로, 이 GPU 간 차이와 크기가 같다. 따라서 Multiscale PixelCNN보다 낫다는 주장은 ImageNet 32x32의 3.95 대 3.86에서 더 분명하게 뒷받침된다.

## 파라미터 수를 맞춘 400 에폭 ablation에서 디퀀타이제이션의 몫

ablation은 무조건부 CIFAR10 밀도 추정에서 다음 세 가지 대체를 한 번에 하나씩 비교한다.

- 변분 디퀀타이제이션 대 균등 디퀀타이제이션
- 로지스틱 혼합 커플링 대 아핀 커플링
- 셀프 어텐션을 쌓은 구조 대 합성곱만 쓴 구조

구성요소를 빼면 파라미터 수가 줄어든다. 그래서 저자들은 모든 합성곱 층(어텐션 층이 있으면 어텐션 층까지)의 필터 수를 늘려 전체 파라미터 수를 Flow++와 맞췄다.

| Ablation | bits/dim | 파라미터 수 |
|---|:---:|:---:|
| 균등 디퀀타이제이션 | 3.292 | 32.3M |
| 아핀 커플링 | 3.200 | 32.0M |
| 셀프 어텐션 제거 | 3.193 | 31.4M |
| Flow++ (ablation용, 미수렴) | 3.165 | 31.4M |

표의 수치는 400 에폭 학습 시점의 값이다. 저자들은 이 시점에 모델이 수렴하지 않았지만, 상대적 차이를 보기에는 충분하다고 설명한다. 성능 하락이 가장 큰 대체는 균등 디퀀타이제이션으로, 3.165에서 3.292로 약 0.127 bits/dim 나빠진다. 아핀 커플링(3.200)과 셀프 어텐션 제거(3.193)는 Flow++의 3.165와 비교해, 논문의 표현으로 둘 다 약 0.03 bits/dim 나빠진다.

파라미터 수는 31.4M에서 32.3M 사이로 거의 같다. 균등 디퀀타이제이션 변형은 파라미터가 가장 많은데도 성능이 가장 나쁘다. 저자들은 이를 근거로, Flow++의 성능 개선이 파라미터 수 증가가 아니라 귀납적 편향(inductive bias)의 개선에서 나왔다고 본다. 표의 Flow++ 3.165는 수렴 전 값이므로, 앞 절의 최종 결과 3.08과 같은 조건에서 나온 수치로 보면 안 된다.

![CIFAR10 ablation의 에폭별 학습·검증 bits/dim 곡선](/assets/img/posts/flow-improving-flow-based-generative-models-with/figure1.png){: w="700" }
_그림 1. 원문 Figure 1. CIFAR10 ablation의 학습(옅은 선)·검증(진한 선) 곡선. 400 에폭까지 수렴하지 않았지만 변형 간 성능 차이는 이미 보인다._

일반화 측면의 근거는 train-test 간극이다. 400 에폭 시점에서 변분 디퀀타이제이션을 쓴 Flow++의 간극은 약 0.02 bits/dim이고, 균등 디퀀타이제이션을 쓰면 약 0.06 bits/dim이다. 저자들은 이 결과가 변분 디퀀타이제이션이 모델에 더 자연스러운 과제라는 3.1.2절의 주장을 확인해 준다고 해석한다. 이 관찰은 수렴 전 한 시점, CIFAR10 한 데이터셋에서 얻은 것이므로, 수렴한 뒤에도 같은 간극 차이가 유지되는지는 보고된 결과만으로 알 수 없다.

## 1080 Ti 배치 샘플링 속도와 PixelCNN 샘플과의 정성 비교

논문이 자기회귀 모델과 비교해 내세우는 플로우 모델의 장점은 샘플링 속도다. Flow++의 CIFAR10 모델은 NVIDIA 1080 Ti GPU 한 장에서 샘플 8장을 한 배치로 병렬 생성하는 데 약 0.32초가 걸린다. 저자들은 이것이 샘플링 속도 최적화를 적용한 PixelCNN++(Ramachandran et al., 2017)보다 한 자릿수 이상 빠르다고 보고한다. 샘플링은 $f^{-1}(\mathbf{z})$를 계산하는 과정이므로, 이 시간에는 혼합 CDF 커플링의 이분법 역변환이 포함된 것으로 볼 수 있다.

샘플은 CIFAR10, ImageNet 32x32·64x64, 5비트 64x64 CelebA에 대해 제시된다(원문 Figure 2–5). 저자들은 Flow++ 샘플이 PixelCNN 샘플과 지각적 품질이 비슷하고, 국소·전역 의존성을 PixelCNN만큼 포착하며, 큰 데이터셋에서도 다양한 샘플을 생성한다고 주장한다. 이 주장은 자기회귀 모델 샘플과 나란히 놓은 그림으로 뒷받침하는 정성 비교다. CelebA 샘플은 저온 샘플링(low-temperature sampling)을 쓰지 않고 생성했다.

![CIFAR10 샘플 비교: 왼쪽 PixelCNN, 오른쪽 Flow++](/assets/img/posts/flow-improving-flow-based-generative-models-with/figure2.jpg){: w="700" }
_그림 2. 원문 Figure 2. 왼쪽은 van den Oord et al. (2016b)의 PixelCNN 샘플, 오른쪽은 Flow++ 샘플이다._

## 다른 커플링 설계와의 비교가 남은 지점

자기회귀 모델 쪽에서도 샘플링 속도를 높이려는 시도가 있었다. Multiscale PixelCNN(Reed et al., 2017)은 픽셀 사이에 조건부 독립 가정을 넣어, 샘플링 단계 수를 선형에서 로그 수준으로 줄인다. 대신 일부 통계적 패턴을 포착하지 못하게 되어 밀도 추정 용량이 줄어든다. Flow++는 반대 방향에서 접근한다. 샘플링이 빠른 플로우 모델에서 출발해 밀도 추정 성능을 끌어올린다. 표의 ImageNet 32x32에서 Multiscale PixelCNN 3.95와 Flow++ 3.86을 비교하면 두 접근의 결과를 나란히 볼 수 있다. 저자들은 이 밖에 WaveRNN(Kalchbrenner et al., 2018)이 오디오 자기회귀 모델의 샘플링을 빠르게 하려고 쓴 희소성 등의 공학적 기법 중 일부가 플로우 모델에도 적용될 수 있다고 언급한다.

논문은 커플링의 표현력을 높이려는 최근 연구로 다음을 든다.

- Glow(Kingma & Dhariwal, 2018): 가역 1x1 합성곱으로 밀도 추정 성능을 개선했다.
- Huang et al. (2018): 원소별 변환 자체를 신경망으로 설계하는 방법을 보였다.
- Müller et al. (2018): 조각별 다항식(piecewise polynomial) 커플링을 제안했다. 저자들은 이 방법을 로지스틱 혼합 커플링과 취지가 비슷한 연구로 소개한다. 해당 연구는 아핀 커플링보다 표현력이 높지만 밀도 추정 성능은 크게 나아지지 않았다고 보고했다.

저자들은 이런 커플링들과 로지스틱 혼합 커플링을 자세히 비교하는 일을 향후 과제로 남겼다. 따라서 로지스틱 혼합 CDF 커플링의 효과는 아핀 커플링과 비교한 결과만 있고, 앞서 본 ablation에서 그 차이는 약 0.03 bits/dim이었다.

결론에서 저자들은 이 연구의 기여를 플로우 모델 설계 원칙 세 가지, 즉 디퀀타이제이션, 플로우 설계, 조건부 아키텍처 설계를 구체적으로 구현한 사례로 정리한다. 보고된 실험은 모두 이미지 데이터를 대상으로 한다. 각 벤치마크에서 가장 성능이 좋은 자기회귀 모델과의 격차도 세 벤치마크 모두에 남아 있으며, 저자들 스스로도 격차를 "줄이기 시작했다"고 표현한다.
