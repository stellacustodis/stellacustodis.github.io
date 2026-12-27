---
title: "Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding"
seo_title: "Fast-dLLM 논문 리뷰: 추가 학습 없이 확산 LLM 가속하기"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/fast-dllm-training-free-acceleration-of-diffusio/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-llm, kv-cache, parallel-decoding, inference-acceleration]
description: "Fast-dLLM은 블록 단위 근사 KV 캐시와 신뢰도 기반 병렬 디코딩으로 LLaDA·Dream 같은 마스크 확산 LLM을 추가 학습 없이 가속한다. 병렬 디코딩이 결합분포와 같은 greedy 결과를 내는 조건을 다룬 정리와, 27.6배 가속이 나온 실험 조건을 함께 정리한다."
related: [llada]
paper:
  authors: "Chengyue Wu, Hao Zhang, Shuchen Xue, Zhijian Liu, Shizhe Diao, Ligeng Zhu, Ping Luo, Song Han, Enze Xie"
  venue: "ICLR 2026"
  presentation: "Poster"
  institutions: ["The University of Hong Kong", "NVIDIA", "MIT"]
  notable_authors: ["Song Han"]
  url: "https://nvlabs.github.io/Fast-dLLM"
---

Fast-dLLM은 [LLaDA](/posts/llada/), Dream 같은 공개 마스크 확산 LLM(masked diffusion LLM)의 추론을 추가 학습 없이 가속하는 방법이다. 양방향 어텐션 때문에 그대로는 쓸 수 없는 KV 캐시를 블록 단위 근사로 도입하고, 한 스텝에 여러 토큰을 확정할 때 생기는 품질 저하는 신뢰도 임계값으로 억제한다. 저자들은 신뢰도가 충분히 높으면 주변분포의 곱으로 디코딩해도 결합분포와 같은 greedy 결과가 나온다는 정리를 근거로 제시한다. 실험에서는 GSM8K 8-shot·생성 길이 1024의 LLaDA에서 처리량이 0.7에서 19.3 tok/s로 올라 27.6배 가속되었다고 보고한다.

## τ-leaping의 위치별 독립 샘플링과 양방향 어텐션

논문의 출발점은 공개 확산 LLM의 실제 속도다. 서론은 Mercury(Inception Labs)가 초당 1,000토큰 이상, Gemini Diffusion(Google DeepMind)이 초당 1,400토큰 이상을 생성한다고 소개한다. 반면 공개 모델(LLaDA, Dream)은 실제로 자기회귀(autoregressive, AR) 모델보다 느린 경우가 많다고 지적한다. 원인으로는 KV 캐시를 쓸 수 없다는 점과 여러 토큰을 동시에 디코딩하면 품질이 떨어진다는 점, 두 가지를 든다.

두 번째 원인은 마스크 확산 모델(Masked Diffusion Model, MDM)의 생성 식에서 바로 드러난다. 전방 과정은 길이 $n$인 시퀀스의 각 위치를 독립적으로 [MASK]로 바꾼다.

$$
q_{t|0}(\boldsymbol{x}_t\mid\boldsymbol{x}_0)=\prod_{i=1}^{n}\mathrm{Cat}\!\left(\boldsymbol{x}_t^i;\,(1-t)\,\delta_{\boldsymbol{x}_0^i}+t\,\delta_{[\mathrm{MASK}]}\right)\tag{1}
$$

$\mathrm{Cat}$은 범주형 분포이고 $\delta_a$는 토큰 $a$에 확률 1을 둔 분포다. 시간 $t\in[0,1]$에서 각 위치는 확률 $t$로 [MASK]가 되고 확률 $1-t$로 원래 토큰 $\boldsymbol{x}_0^i$를 유지한다. 따라서 $t=0$은 원문이고 $t=1$은 전부 마스크된 시퀀스다. 선행 연구들은 MDM의 여러 파라미터화가 동등하며 학습 목적함수가 논문 식 (2)의 ELBO로 정리된다는 것을 보였다. Fast-dLLM은 학습된 모델을 그대로 두고 생성 절차만 바꾸므로 아래에서는 생성 과정만 다룬다.

식 (1)을 한 스텝에 한 토큰씩 되돌리면 비효율적이다. 그래서 시점 $t$에서 $s<t$로 한 번에 건너뛰며 여러 마스크를 복원하는 τ-leaping(Gillespie, 2001)을 쓴다.

$$
q_{s|t}=\prod_{i=0}^{n-1}q_{s|t}(\boldsymbol{x}_s^i\mid\boldsymbol{x}_t),\qquad
q_{s|t}(\boldsymbol{x}_s^i\mid\boldsymbol{x}_t)=
\begin{cases}
1, & \boldsymbol{x}_t^i\neq[\mathrm{MASK}],\ \boldsymbol{x}_s^i=\boldsymbol{x}_t^i\\[2pt]
\dfrac{s}{t}, & \boldsymbol{x}_t^i=[\mathrm{MASK}],\ \boldsymbol{x}_s^i=[\mathrm{MASK}]\\[2pt]
\dfrac{t-s}{t}\,q_{0|t}(\boldsymbol{x}_s^i\mid\boldsymbol{x}_t), & \boldsymbol{x}_t^i=[\mathrm{MASK}],\ \boldsymbol{x}_s^i\neq[\mathrm{MASK}]
\end{cases}\tag{3}
$$

첫 번째 경우는 이미 풀린 토큰이 그대로 유지된다는 뜻이고, 나머지 두 경우가 마스크 위치의 전이다. $q_{0\mid t}(\cdot\mid\boldsymbol{x}_t)$는 어휘 위의 모델 분포이며, 프롬프트 $p$가 주어지면 조건이 $q_{0\mid t}(\cdot\mid\boldsymbol{x}_t,p)$로 늘어난다. 식 (3)의 마스크 위치 두 경우를 더해 보면, $q_{0\mid t}$의 어휘 전체 합이 1이므로 $\frac{s}{t}+\frac{t-s}{t}=1$이 되어 식이 정규화되어 있음을 확인할 수 있다. 같은 계산에서 마스크 위치 하나가 이번 스텝에 풀릴 확률은 $(t-s)/t$다. 따라서 $s$를 $t$에서 멀리 잡을수록 한 스텝에 풀리는 위치가 많아진다.

속도의 대가는 앞의 곱 기호에 있다. 식 (3)은 위치별 전이를 $\boldsymbol{x}_t$만 조건으로 두고 곱하므로, 같은 스텝에 풀리는 위치들은 서로의 결과를 보지 못한다. 논문이 인용하는 예를 보자. "영어 두 단어로 된 포커 족보는: _ _"의 정답은 "high card"나 "full house"지만, 두 칸을 독립적으로 뽑으면 "high house" 같은 조합이 나올 수 있다. 형식적으로 MDM은 $p(x_s^i,x_s^j\mid x_t)$를 $p(x_s^i\mid x_t)\,p(x_s^j\mid x_t)$로 근사하고, $p(x_s^j\mid x_t,x_s^i)$ 같은 의존성을 버린다. 논문은 이 불일치가 동시에 푸는 토큰이 많을수록 커진다고 본다. 서론에서도 LLaDA의 보고를 인용해, 확산 LLM은 한 번에 한 토큰씩 생성할 때 성능이 가장 좋고 여러 토큰을 동시에 디코딩하면 곧 품질이 떨어진다고 소개한다.

첫 번째 원인은 어텐션 구조에서 온다. AR 트랜스포머는 KV 캐시로 이전 토큰의 재계산을 피한다. 반면 시퀀스 전체에 전(full) 어텐션을 거는 확산 LLM에서는 스텝마다 일부 위치가 [MASK]에서 실제 토큰으로 바뀌고 모든 위치가 서로를 참조한다. 따라서 앞 스텝의 키·값을 그대로 재사용할 근거가 없다. 논문은 양방향 어텐션 때문에 완전히 동등한 KV 캐시는 불가능하다고 명시한다. 선행 연구인 Block diffusion(Arriola et al., 2025)은 블록 단위로 생성해 이전 블록의 키·값을 저장·재사용하는 방식으로 캐시를 되살렸다. Fast-dLLM은 블록 단위 생성을 기존 전 어텐션 모델에 그대로 적용하고, 그 결과 캐시가 근사가 된다는 점을 받아들인다.

## 블록 경계에서만 갱신하는 PrefixCache와 DualCache

Fast-dLLM은 생성 구간을 크기 $B$의 블록으로 나누고 왼쪽 블록부터 차례로 푼다(Figure 2). 먼저 프롬프트의 KV를 계산해 Block 0을 푸는 동안 재사용하며, 한 블록 안의 여러 디코딩 스텝은 같은 캐시를 공유한다. 블록이 다 풀리면 새로 생성된 토큰만이 아니라 모든 토큰의 캐시를 다시 계산한다. 논문은 이 갱신을 디코딩 스텝과 합쳐 수행할 수 있으므로, 캐시를 쓰지 않는 경우와 비교해 추가 계산이 없다고 설명한다.

근사가 들어가는 지점은 블록 내부다. 현재 블록의 토큰이 [MASK]에서 실제 토큰으로 바뀌는 동안에도 prefix의 키·값은 블록 시작 시점에 계산한 값으로 남는다. DualCache는 같은 방식을 suffix에도 적용한다. 블록 단위 디코딩에서는 현재 블록 뒤의 위치가 모두 [MASK]이므로, 이 위치들의 키·값도 블록 시작 시점 값으로 캐시해 두고 매 스텝에는 현재 블록만 새로 계산한다. 논문은 DualCache가 추가 가속을 준다고 보고하며(Table 4), 수치는 아래 길이 실험에서 다룬다.

![PrefixCache와 DualCache에서 캐시를 계산하고 재사용하는 시점](/assets/img/posts/fast-dllm-training-free-acceleration-of-diffusio/figure2.png){: w="800" }
_그림 1. 논문 Figure 2. (a) 프롬프트 KV를 블록 안에서 재사용하고 블록이 끝날 때 갱신하는 PrefixCache, (b) 뒤쪽 마스크 블록까지 캐시하는 DualCache_

이 근사가 통하는 근거로 논문은 LLaDA-Instruct의 스텝 간 KV 활성값 코사인 유사도를 제시한다(Figure 3). 스텝 $i$와 $j$의 유사도를 히트맵으로 그리면, 프롬프트 블록과 마지막(suffix) 블록 모두에서 대각선 근처, 즉 인접 스텝 쌍의 유사도는 높고 멀리 떨어진 스텝 쌍은 낮다. 빨간 상자로 표시한 블록 내부 구간의 값은 1에 가깝다. 블록 안에서는 캐시를 재사용하고, 스텝 간격이 벌어지는 블록 경계마다 다시 계산하는 설계가 이 패턴과 맞는다.

![LLaDA-Instruct의 프롬프트·마지막 블록 KV 활성값 스텝 간 코사인 유사도 히트맵](/assets/img/posts/fast-dllm-training-free-acceleration-of-diffusio/figure3.png){: w="700" }
_그림 2. 논문 Figure 3. (a) 프롬프트 블록, (b) 마지막 블록. 대각선 근처(인접 스텝)의 유사도가 높고 멀리 떨어진 스텝 쌍은 낮다._

부록의 층별 분석(Figure 10)은 같은 관찰에 조건을 붙인다. 스텝 16과 17처럼 인접한 스텝은 모든 층에서 유사도가 높다. 그러나 스텝 16과 64처럼 간격이 벌어지면 깊은 층에서 유사도가 더 떨어진다. 저자들은 이를 층과 스텝에 따른 불균일성으로 보고, 층별 유사도를 반영하는 layer-aware 또는 adaptive 캐시를 향후 과제로 남긴다. 한 캐시를 오래 쓰는 큰 블록에서는 깊은 층부터 근사 오차가 커질 수 있다는 해석과 양립하는 결과다.

![층별 KV 캐시 코사인 유사도: 스텝 16 대 17·32·64](/assets/img/posts/fast-dllm-training-free-acceleration-of-diffusio/figure10.png){: w="600" }
_그림 3. 논문 Figure 10. 스텝 16과의 간격이 17, 32, 64로 벌어질수록 깊은 층에서 유사도가 낮아진다._

## top-K 대신 신뢰도 임계값: 정리 1이 허용하는 병렬 토큰 수

병렬 디코딩의 의존성 문제에는 보조 모델로 토큰 간 의존성을 명시적으로 모델링하는 접근(Liu et al., 2024; Xu et al., 2024)도 있다. 논문은 이런 방식이 파이프라인을 복잡하게 만든다고 보고, 신뢰도만으로 문제를 다루는 쪽을 택한다. LLaDA는 매 스텝 신뢰도 상위 $K$개를 고정 개수로 푼다. Fast-dLLM은 마스크 위치마다 신뢰도(예: softmax 최대 확률)를 계산하고 임계값을 넘는 위치만 이번 스텝에 푼다. 나머지는 마스크로 남아 다음 스텝에 다시 평가된다. 임계값을 넘는 위치가 하나도 없으면 신뢰도가 가장 높은 위치 하나를 풀어 진행을 보장하고 무한 루프를 막는다. 그 결과 한 스텝에 푸는 토큰 수는 모델이 그 시점에 얼마나 확신하는지에 따라 달라진다.

결합분포에는 의존성이 있을 수 있는데, 어떤 조건에서 주변분포를 독립적으로 써도 되는가. 정리 1이 이 질문에 답한다.

### 정리 1의 기호와 주장

| 기호 | 정의 |
|---|---|
| $E$ | 조건. 프롬프트 $p_0$와 이미 생성된 토큰 |
| $i_1,\dots,i_n$ | $E$에 없고 이번에 함께 정할 $n$개 위치 |
| $X=(X_{i_1},\dots,X_{i_n})$ | 그 위치의 토큰. 각 성분은 어휘 $\mathcal{V}$의 값 |
| $p(X\mid E)\equiv p_\theta(X_{i_1},\dots,X_{i_n}\mid E)$ | 모델의 결합 조건부 PMF |
| $p_j(X_{i_j}\mid E)\equiv p_\theta(X_{i_j}\mid E)$ | 위치 $i_j$의 주변 조건부 PMF |
| $q(X\mid E)=\prod_{j=1}^{n}p_j(X_{i_j}\mid E)$ | 병렬 디코딩이 실제로 쓰는 주변분포의 곱 |
| $\epsilon$ | 가정의 여유. 모든 $j$에서 $p_j(X_{i_j}=x_{i_j}\mid E)>1-\epsilon$ |
| $\epsilon'_j=1-p_j(X_{i_j}=x_{i_j}\mid E)$ | 증명에서 쓰는 위치별 실제 오차, $\epsilon'_j<\epsilon$ |

정리 1(Parallel Decoding under High Confidence)의 가정은 하나다. 각 위치의 주변분포가 같은 토큰열 $x^*=(x_{i_1},\dots,x_{i_n})$에 $1-\epsilon$보다 큰 확률을 둔다는 것이다. 첫 번째 결과는 greedy 동치다. $(n+1)\epsilon\le 1$, 즉 $\epsilon\le\frac{1}{n+1}$이면 다음이 성립한다.

$$
\operatorname*{argmax}_{\boldsymbol{z}}p(\boldsymbol{z}\mid E)=\operatorname*{argmax}_{\boldsymbol{z}}q(\boldsymbol{z}\mid E)=\boldsymbol{x}^*\tag{4}
$$

즉 주변분포의 곱으로 고른 greedy 병렬 디코딩이 결합분포의 argmax와 같은 결과를 낸다. 논문은 후자를 greedy 순차 디코딩에 대응시킨다. 이 경계는 빡빡해서(tight), $\epsilon>\frac{1}{n+1}$이면 같은 주변 가정을 만족하면서도 두 argmax가 달라지는 분포가 존재한다.

두 번째 결과는 $n>1$일 때 두 분포 사이 거리의 상한이다. 원문은 $L_p$ 거리의 지수와 분포에 같은 글자 $p$를 쓰므로 읽을 때 주의한다.

$$
D_p(p,q)<\big((n-1)^p+2n\big)^{1/p}\epsilon,\qquad
D_{TV}(p,q)=\tfrac{1}{2}D_1(p,q)<\tfrac{3n-1}{2}\,\epsilon
$$

$$
D_{\mathrm{KL}}(p\,\|\,q)<(n-1)\big(H_b(\epsilon)+\epsilon\ln(\lvert\mathcal{V}\rvert-1)\big),\qquad
H_b(\epsilon)=-\epsilon\ln\epsilon-(1-\epsilon)\ln(1-\epsilon)
$$

조건 $\epsilon\le\frac{1}{n+1}$은 함께 정하는 위치가 늘수록 엄격해진다. 식에 대입하면, 4개 위치를 한 번에 확정하려면 $\epsilon\le 1/5$, 즉 각 위치의 신뢰도가 0.8보다 커야 정리가 적용된다. 반대로 신뢰도가 0.9를 넘는 위치만 고르면 $\epsilon=0.1$로 둘 수 있으므로, 함께 확정하는 위치가 9개 이하일 때 조건이 성립한다. 임계값 전략은 한 스텝에 푸는 위치 수에 상한을 두지 않으므로 이 조건을 항상 보장하지는 않는다. 뒤의 factor 전략이 이 간극을 다룬다. 또 TV 상한이 $n$에 비례하므로, argmax가 같더라도 정리가 허용하는 분포 차이는 함께 푸는 토큰 수에 따라 커진다. 이 정리가 말하는 일치는 모델 자신의 결합분포 $p_\theta$의 argmax와의 일치이며, 정답과의 일치가 아니라는 점도 구별해야 한다.

### 증명의 흐름: Bonferroni 하한과 한 좌표 상한

$q$는 위치별 곱이므로 각 인자를 따로 최대화하면 된다. $(n+1)\epsilon\le 1$이고 $n\ge 1$이면 $\epsilon\le 1/2$이므로 $p_j(X_{i_j}=x_{i_j}\mid E)>1/2$이다. 확률이 1/2을 넘는 값은 그 위치의 유일한 최빈값이므로 $q$의 argmax는 $x^*$다.

결합분포 쪽에서는 두 부등식을 맞붙인다. 먼저 Bonferroni 부등식으로 $x^*$의 확률에 하한을 건다.

$$
p(\boldsymbol{x}^*\mid E)=p\Big(\bigcap_{j=1}^{n}\{X_{i_j}=x_{i_j}\}\;\Big\vert\;E\Big)\ge 1-\sum_{j=1}^{n}\epsilon'_j>1-n\epsilon
$$

다음으로, $x^*$가 아닌 임의의 $z$는 적어도 한 좌표 $k$에서 $z_k\ne x_{i_k}$다. 따라서 사건 $\{X=z\}$는 $\{X_{i_k}=z_k\}$에 포함된다.

$$
p(\boldsymbol{z}\mid E)\le p_k(X_{i_k}=z_k\mid E)\le p_k(X_{i_k}\neq x_{i_k}\mid E)=\epsilon'_k<\epsilon
$$

$x^*$가 모든 $z$보다 확률이 높으려면 $1-n\epsilon\ge\epsilon$이면 충분하고, 이를 정리하면 $(n+1)\epsilon\le 1$이다. 계수 $n+1$은 이 두 부등식에서 나온다. $x^*$의 하한은 위치마다 최대 $\epsilon$씩 $n$번 깎이고, 경쟁 토큰열의 상한은 한 좌표의 오차 $\epsilon$ 하나로 막힌다. 두 부등식이 모두 엄격하므로 $(n+1)\epsilon\le1$에서 $p(x^*\mid E)>p(z\mid E)$가 성립한다.

### 경계가 빡빡함을 보이는 반례와 분포 거리 상한

$\epsilon>\frac{1}{n+1}$이면 조건이 깨지는 분포를 직접 만들 수 있다. 어휘를 $\mathcal{V}=\{0,1\}$, $x^*=(0,\dots,0)$으로 두고, $e_j$를 $j$번째 위치만 1인 토큰열이라 하자. $\eta=\frac{1}{n+1}\big(\epsilon-\frac{1}{n+1}\big)>0$에 대해 다음과 같이 둔다.

$$
p(\boldsymbol{e}_j\mid E)=\frac{1}{n+1}+\frac{\eta}{n}\ \ (1\le j\le n),\qquad p(\boldsymbol{x}^*\mid E)=\frac{1}{n+1}-\eta
$$

그러면 각 $e_j$의 확률이 $x^*$보다 높으므로 결합분포의 argmax는 $x^*$가 아니다. 위치 $j$에서 1이 나오는 토큰열은 $e_j$뿐이므로 $p_j(X_{i_j}=1\mid E)=\frac{1}{n+1}+\frac{\eta}{n}$이고 $p_j(X_{i_j}=0\mid E)=\frac{n}{n+1}-\frac{\eta}{n}$이다. $\frac{\eta}{n}=\frac{1}{n(n+1)}\big(\epsilon-\frac{1}{n+1}\big)<\epsilon-\frac{1}{n+1}$이므로 이 값은 $1-\epsilon$보다 크고, 주변 가정은 그대로 만족된다. 확률을 모두 더하면 $n\big(\frac{1}{n+1}+\frac{\eta}{n}\big)+\frac{1}{n+1}-\eta=1$이므로 분포가 정규화되어 있음도 확인된다. 반례의 구조는 이렇다. 질량을 $x^*$에서 한 칸씩 벗어난 $n$개 토큰열에 고르게 나누면, 각 위치의 주변분포는 여전히 0에 큰 확률을 두면서도 결합분포의 최빈값은 바뀐다.

거리 상한은 $z=x^*$와 나머지 토큰열을 나눠 구한다. $p(x^*\mid E)$와 $q(x^*\mid E)$는 둘 다 $\big[1-\sum_j\epsilon'_j,\ 1-\max_j\epsilon'_j\big]$ 구간에 있다. 하한은 Bonferroni 부등식에서, 상한은 결합확률과 곱이 모두 가장 작은 주변확률을 넘지 못한다는 사실에서 나온다. 같은 구간에 있는 두 값의 차이는 구간 폭을 넘지 못한다. 폭을 계산하면 $\sum_j\epsilon'_j-\max_j\epsilon'_j\le(n-1)\max_j\epsilon'_j<(n-1)\epsilon$이고, 이것이 원문의 $\lvert p(x^*\mid E)-q(x^*\mid E)\rvert<(n-1)\epsilon$이다. 나머지 토큰열에서는 차이가 각각 $\epsilon$보다 작고, 차이의 합은 $p(X\ne x^*\mid E)+q(X\ne x^*\mid E)<2n\epsilon$으로 막힌다. $\sum\lvert d\rvert^p\le(\sup\lvert d\rvert)^{p-1}\sum\lvert d\rvert$를 쓰면 이 부분의 $p$제곱합은 $\epsilon^{p-1}\cdot 2n\epsilon=2n\epsilon^p$보다 작다. 두 부분을 더한 $D_p(p,q)^p<\big((n-1)^p+2n\big)\epsilon^p$에서 앞의 상한이 나온다. $p=1$이면 $(3n-1)\epsilon$이고 TV는 그 절반이다.

forward KL은 $p$와 그 주변분포의 곱 $q$ 사이의 발산이므로 조건부 total correlation $I(X_{i_1};\dots;X_{i_n}\mid E)$와 같다. 이를 연쇄 법칙으로 $\sum_{k=2}^{n}I(X_{i_k};X_{i_1},\dots,X_{i_{k-1}}\mid E)$로 펼치고, 각 항을 $H(X_{i_k}\mid E)$로 막는다. 엔트로피는 남은 확률 $\epsilon'_k$가 나머지 $\lvert\mathcal V\rvert-1$개 토큰에 고르게 퍼질 때 최대이므로 $H(X_{i_k}\mid E)\le H_b(\epsilon'_k)+\epsilon'_k\ln(\lvert\mathcal V\rvert-1)$이다. 이를 $H_b(\epsilon)+\epsilon\ln(\lvert\mathcal V\rvert-1)$로 바꾸면 $n-1$개 항의 합이 상한이 된다. 여기서 $H_b(\epsilon'_k)<H_b(\epsilon)$로 넘어가는 단계는 $H_b$가 $[0,1/2]$에서 증가한다는 성질을 쓰므로 $\epsilon\le 1/2$ 범위에서 성립한다. 첫 번째 결과의 조건 아래에서는 앞에서 본 것처럼 이 범위가 자동으로 만족된다. 어휘 크기는 상한에 로그로만 들어간다.

정리에는 두 단서가 붙는다(부록 Remark 1). 하나는 $p_\theta(X_{i_1},\dots,X_{i_n}\mid E)$가 잘 정의된 결합 PMF이고 주변분포가 그로부터 일관되게 유도된다는 가정이다. 저자들은 실제 MDM이 이 성질을 엄밀히 만족하지 않을 수 있지만 대체로 가깝게 근사한다고 보며, 정리는 이상화된 $p_\theta$에 대해 성립한다고 밝힌다. 다른 하나는 조건과 상한이 최악의 경우 분석이라는 점이다. 저자들은 실제 의존성이 반례보다 약하면 $(n+1)\epsilon$이 1을 약간 넘어도 argmax 일치가 자주 유지될 수 있다고 쓴다. 또 정리 1은 모델 분포 $p_\theta(\cdot\mid E)$에 대한 명제이므로, 근사 KV 캐시로 계산한 신뢰도와 정확한 분포 사이의 차이는 정리가 다루는 대상 밖이다.

## 정리의 조건식을 그대로 쓴 factor 디코딩

논문은 임계값 전략의 확장으로, 정리 1의 부등식을 선택 규칙으로 그대로 쓰는 factor 전략을 제안한다. 블록 안 마스크 위치의 신뢰도를 내림차순으로 $c^{(1)}\ge c^{(2)}\ge\cdots$로 정렬한 뒤, 아래 조건을 만족하는 가장 큰 $n$을 골라 상위 $n$개를 동시에 푼다.

$$
(n+1)\big(1-c^{(n)}\big)<f
$$

$f$는 고정 하이퍼파라미터다. 상위 $n$개의 신뢰도는 모두 $c^{(n)}$ 이상이므로 $1-c^{(n)}$이 정리 1의 $\epsilon$ 자리에 들어가며, $f=1$이면 조건 $(n+1)\epsilon\le 1$과 같은 꼴이 된다. 고정 임계값과 달리 $n$과 신뢰도가 함께 묶이므로, 신뢰도가 높은 구간에서는 더 많이, 낮은 구간에서는 더 적게 푼다. Figure 8이 다룬 factor 값은 0.7~1.9로 1보다 큰 값을 포함한다. $f>1$은 최악의 경우 보장의 범위를 넘어, Remark 1의 "실제 분포는 최악의 경우보다 나을 수 있다"는 관찰에 기대는 설정으로 해석할 수 있다.

![factor 값에 따른 GSM8K 정확도·스텝 수·스텝당 토큰 수](/assets/img/posts/fast-dllm-training-free-acceleration-of-diffusio/figure8.png){: w="800" }
_그림 4. 논문 Figure 8. factor 값(0.7~1.9)에 따른 GSM8K(5-shot) 정확도, 추론 스텝 수, 스텝당 평균 토큰 수 대비 정확도_

Figure 8에서 factor가 커질수록 스텝당 평균 토큰 수가 늘고(점 라벨 3.79~5.68) 필요한 스텝은 줄어든다. 저자들은 매 스텝 2개·4개를 고정으로 푸는 기준선보다 정확도와 효율의 균형이 낫다고 보고한다. 기본 threshold 전략과의 직접 비교는 부록 Table 11에 있다. 각 칸은 정확도 / 처리량 tok/s(기준 대비 배율)이며, Threshold 열은 뒤에 나오는 Table 1의 LLaDA Fast-dLLM 칸과 같은 값이다.

| 벤치마크 | 생성 길이 | Threshold | Factor |
|---|---|---|---|
| GSM8K (5-shot) | 256 | 78.5 / 54.4 (8.1×) | 77.5 / 78.5 (11.7×) |
| GSM8K (5-shot) | 512 | 77.2 / 35.3 (11.0×) | 74.8 / 47.1 (14.7×) |
| MATH (4-shot) | 256 | 33.2 / 51.7 (5.7×) | 32.0 / 78.3 (8.6×) |
| MATH (4-shot) | 512 | 36.0 / 47.1 (5.9×) | 35.2 / 64.6 (8.1×) |

네 설정 모두에서 factor 쪽이 처리량은 높고 정확도는 낮다. 저자들은 factor가 threshold보다 1.4–1.5배 높은 처리량을 낸다고 요약한다. 하지만 GSM8K 512에서는 35.3에서 47.1 tok/s로 약 1.33배이고, 같은 설정의 정확도는 77.2에서 74.8로 2.4점 낮다. 본문 4.3절은 factor가 정확도를 유지한다고 서술하지만, 표에서 읽히는 것은 정확도를 조금 내주고 처리량을 얻는 교환이다. 저자들도 부록에서 이를 지연에 민감한 용도를 위한 트레이드오프로 정리한다.

factor 전략에서 스텝별 동시 생성 토큰 수를 평균하면(Figure 7), 초중반에 늘어 대략 스텝 30~60 사이에 정점을 찍고 끝으로 갈수록 약간 줄어든다. 후반 스텝에서 95% 신뢰구간이 넓어지는 것을 저자들은 남은 토큰 수가 샘플마다 크게 다르기 때문(조기 종료, 패딩 등)으로 설명한다. 매 스텝 같은 수를 푸는 top-K 규칙은 이런 진행 단계별 변화를 반영하지 않는다.

## Algorithm 1을 코드로 옮길 때의 블록 구간과 진행 보장

Algorithm 1은 위의 캐시와 두 선택 규칙을 하나의 루프로 묶는다. 입력은 모델 $p_\theta$, 프롬프트 $p_0$, 답변 길이 $L$, 블록 수 $K$, 블록 크기 $B$, 블록당 최대 스텝 $T$, 임계값 $\tau$, DualCache 사용 여부, 전략(threshold 또는 factor), factor $f$다. 블록 $k$의 구간은 $[s,e)=[\lvert p_0\rvert+(k-1)B,\ \lvert p_0\rvert+kB)$이다. 여기서 임계값 $\tau$와 블록 안 스텝 번호 $t$는 앞 절의 τ-leaping·확산 시간 $t$와 다른 기호다. 아래 의사코드는 원문 Algorithm 1을 행 순서대로 옮긴 것이다.

```python
# 원문 Algorithm 1의 행 순서를 따른 의사코드.
# run_model, init_kv_cache, update_kv_cache, decode_token은 설명용 이름이며 특정 라이브러리 API가 아니다.
def fast_dllm_generate(p_theta, prompt, L, K, B, T, tau=0.9,
                       use_dual_cache=False, strategy="threshold", f=1.0):
    x = list(prompt) + [MASK] * L                              # 1행
    cache = init_kv_cache(p_theta, x, dual=use_dual_cache)     # 2행: 첫 디코딩과 함께 계산
    for k in range(1, K + 1):                                  # 3행
        s = len(prompt) + (k - 1) * B                          # 4행: 현재 블록 [s, e)
        e = len(prompt) + k * B
        for _ in range(T):                                     # 5행: 블록당 최대 T 스텝
            span = range(s, e) if use_dual_cache else range(s, len(x))   # 6행
            probs = run_model(p_theta, x, span, cache)         # span 밖 위치의 K·V는 캐시를 쓴다
            masked = [i for i in range(s, e) if x[i] == MASK]
            conf = {i: max(probs[i]) for i in masked}          # 7행: 최대 확률을 신뢰도로
            if strategy == "threshold":
                pick = select_threshold(conf, tau)             # 9행
            else:
                pick = select_factor(conf, f)                  # 11~13행
            for i in pick:
                x[i] = decode_token(probs[i])                  # 원문은 '언마스크'로만 적고, 정리 1은 argmax 선택을 분석한다
            if all(x[i] != MASK for i in range(s, e)):         # 15~16행
                break
        cache = update_kv_cache(p_theta, x, dual=use_dual_cache)  # 19행: DualCache면 prefix·suffix, 아니면 prefix 재계산
    return x


def select_threshold(conf, tau):
    pick = [i for i, c in conf.items() if c >= tau]
    return pick if pick else [max(conf, key=conf.get)]         # 최고 신뢰도 하나는 항상 푼다


def select_factor(conf, f):
    order = sorted(conf, key=conf.get, reverse=True)           # c(1) >= c(2) >= ...
    n = 0                                                      # 조건을 만족한 개수
    while n < len(order) and (n + 2) * (1 - conf[order[n]]) < f:
        n += 1                                                 # 후보 m = n+1에 대해 (m+1)(1 - c(m)) < f 검사
    return order[:max(n, 1)]                                   # 최고 신뢰도 하나는 항상 푼다
```

구현할 때 어긋나기 쉬운 지점은 다음과 같다.

- 6행의 계산 범위가 두 캐시 모드의 차이다. PrefixCache는 매 스텝 현재 블록과 그 뒤 마스크 전체 $x^{[s,:)}$를 모델에 통과시키고, DualCache는 현재 블록 $x^{[s,e)}$만 통과시킨다. 어느 쪽이든 언마스크 대상은 $[s,e)$ 안으로 한정되므로, PrefixCache에서 뒤쪽 위치의 신뢰도가 높더라도 그 위치를 미리 풀지 않는다.
- 신뢰도가 가장 높은 위치 하나는 어떤 경우에도 푼다. 이 규칙이 없으면 임계값을 넘는 위치가 없을 때 블록이 끝나지 않는다. $T$는 상한일 뿐이고, 블록이 다 풀리면 15~16행에서 일찍 빠져나온다.
- factor 규칙의 $(n+1)(1-c^{(n)})$은 $n$에 대해 줄어들지 않는다. $c^{(n)}$이 내림차순이라 $1-c^{(n)}$이 줄지 않고 계수 $n+1$은 늘기 때문이다. 따라서 앞에서부터 검사하다가 처음 깨지는 지점에서 멈추면 그때까지의 개수가 "가장 큰 $n$"이 된다. `select_factor`가 이 성질을 쓴다.
- 19행의 갱신은 새로 푼 토큰만이 아니라 캐시 대상 위치 전체의 키·값을 다시 계산한다. DualCache라면 suffix도 함께 갱신한다.

실험 설정 절에 따르면 캐시 블록 크기는 4~32, 임계값은 0.5~1.0 범위에서 탐색했다. 따로 밝히지 않으면 PrefixCache, 블록 크기 32, 임계값 0.9를 쓴다.

## LLaDA-Instruct·Dream-Base에서 캐시와 병렬 디코딩을 겹친 결과

실험은 NVIDIA A100 80GB 한 장에서 lm-eval 라이브러리로 수행했다. 처리량은 `<eos>`가 나올 때까지의 전체 시퀀스에서 초당 생성한 출력 토큰 수의 평균이다. 각 칸은 정확도 / 처리량 tok/s(기준 모델 대비 배율)이며, Table 1은 LLaDA-Instruct 결과다.

| 벤치마크 | 생성 길이 | LLaDA | +Cache | +Parallel | Fast-dLLM |
|---|---|---|---|---|---|
| GSM8K (5-shot) | 256 | 79.3 / 6.7 (1×) | 79.5 / 21.2 (3.2×) | 79.2 / 16.5 (2.5×) | 78.5 / 54.4 (8.1×) |
| GSM8K (5-shot) | 512 | 77.5 / 3.2 (1×) | 77.0 / 10.4 (3.3×) | 77.6 / 18.6 (5.8×) | 77.2 / 35.3 (11.0×) |
| MATH (4-shot) | 256 | 33.5 / 9.1 (1×) | 33.3 / 23.7 (2.6×) | 33.4 / 24.8 (2.7×) | 33.2 / 51.7 (5.7×) |
| MATH (4-shot) | 512 | 37.2 / 8.0 (1×) | 36.2 / 19.7 (2.5×) | 36.8 / 23.8 (3.0×) | 36.0 / 47.1 (5.9×) |
| HumanEval (0-shot) | 256 | 41.5 / 30.5 (1×) | 42.7 / 40.7 (1.3×) | 43.9 / 101.5 (3.3×) | 43.3 / 114.1 (3.7×) |
| HumanEval (0-shot) | 512 | 43.9 / 18.4 (1×) | 45.7 / 29.3 (1.6×) | 43.3 / 57.1 (3.1×) | 44.5 / 73.7 (4.0×) |
| MBPP (3-shot) | 256 | 29.4 / 6.0 (1×) | 29.6 / 17.0 (2.8×) | 28.4 / 24.8 (4.1×) | 28.2 / 44.8 (7.5×) |
| MBPP (3-shot) | 512 | 14.8 / 4.3 (1×) | 13.4 / 10.1 (2.3×) | 15.0 / 22.3 (5.1×) | 13.8 / 39.5 (9.2×) |
| IFEval | 256 | 57.1 / 15.7 (1×) | 53.6 / 19.7 (1.3×) | 57.1 / 30.9 (2.0×) | 54.0 / 36.0 (2.3×) |
| IFEval | 512 | 58.0 / 8.2 (1×) | 57.5 / 12.0 (1.5×) | 57.9 / 22.2 (2.7×) | 57.3 / 30.0 (3.7×) |

모든 행에서 두 기법을 합친 처리량이 각 기법 단독보다 높다. Figure 1(b)는 Table 1의 GSM8K 256 행과 같은 처리량 값으로 그 이유를 분해해 보여준다. 캐시만 쓴 경우 스텝당 토큰 수는 1.00 그대로이고 처리량만 6.7에서 21.2 tok/s로 오른다. 병렬 디코딩은 스텝당 3.25토큰, 둘을 합치면 3.01토큰이다. 캐시는 스텝당 비용을 줄이고 병렬 디코딩은 스텝 수를 줄이므로 효과가 겹친다. Figure 1은 배치 크기 1(single batch)에서 별도 추론 가속 프레임워크 없이 측정한 결과다.

![LLaDA·Dream 구성별 GSM8K 처리량-정확도와 LLaDA 종단 가속](/assets/img/posts/fast-dllm-training-free-acceleration-of-diffusio/figure1.png){: w="700" }
_그림 5. 논문 Figure 1. (a) 생성 길이 256에서 구성별 처리량과 GSM8K(5-shot) 정확도, (b) 스텝당 토큰 수와 처리량 분해, (c) 8-shot·생성 길이 1024에서의 종단 가속_

단독 효과의 폭은 논문 본문의 요약보다 넓다. 본문은 캐시 단독 가속을 2×–3.6×, 병렬 디코딩 단독을 대체로 4×–6×로 요약하지만 표에는 그보다 낮은 칸도 있다. LLaDA에서 캐시 단독은 HumanEval 256과 IFEval 256에서 1.3×이고, 병렬 디코딩 단독은 IFEval 256의 2.0×부터 GSM8K 512의 5.8×까지 퍼져 있다. 결합 효과도 과제마다 다르다. HumanEval 256에서는 병렬 디코딩 단독 101.5 tok/s가 결합 시 114.1 tok/s가 되어 증가 폭이 작다. 예시가 없는 0-shot 설정이므로, 프리필이 길수록 캐시 이득이 커진다는 뒤의 결과(Table 4)와 같은 방향으로 해석할 수 있다.

정확도 변화는 대부분 작지만 예외가 있다. 논문은 모든 벤치마크에서 정확도가 기준 모델 대비 1~2점 이내라고 쓴다. 그러나 같은 표에 실린 IFEval 256에서는 57.1에서 54.0으로 3.1점 낮다. 반대로 HumanEval은 256에서 41.5에서 43.3으로, 512에서 43.9에서 44.5로 오른다.

Table 2는 Dream-Base 결과다.

| 벤치마크 | 생성 길이 | Dream | +Cache | +Parallel | Fast-dLLM |
|---|---|---|---|---|---|
| GSM8K (5-shot) | 256 | 75.0 / 9.1 (1×) | 74.3 / 32.5 (3.6×) | 74.2 / 14.2 (1.6×) | 74.8 / 48.2 (5.3×) |
| GSM8K (5-shot) | 512 | 76.0 / 7.7 (1×) | 74.3 / 25.6 (3.3×) | 73.4 / 14.6 (1.9×) | 74.0 / 42.9 (5.6×) |
| MATH (4-shot) | 256 | 38.4 / 11.4 (1×) | 36.8 / 34.3 (3.0×) | 37.9 / 27.3 (2.4×) | 37.6 / 66.8 (5.9×) |
| MATH (4-shot) | 512 | 39.8 / 9.6 (1×) | 38.0 / 26.8 (2.8×) | 39.5 / 31.6 (3.2×) | 39.3 / 63.3 (6.5×) |
| HumanEval (0-shot) | 256 | 49.4 / 23.3 (1×) | 53.7 / 35.2 (1.5×) | 49.4 / 45.6 (2.0×) | 54.3 / 62.0 (2.8×) |
| HumanEval (0-shot) | 512 | 54.3 / 16.3 (1×) | 54.9 / 27.8 (1.7×) | 51.8 / 29.8 (1.8×) | 54.3 / 52.8 (3.2×) |
| MBPP (3-shot) | 256 | 56.6 / 11.2 (1×) | 53.2 / 34.5 (3.1×) | 53.8 / 31.8 (2.8×) | 56.4 / 76.0 (6.8×) |
| MBPP (3-shot) | 512 | 55.6 / 9.4 (1×) | 53.8 / 26.7 (2.8×) | 55.4 / 37.6 (4.0×) | 55.2 / 73.6 (7.8×) |

Dream-Base에서 Fast-dLLM의 배율은 HumanEval 256의 2.8×부터 MBPP 512의 7.8×까지다. GSM8K에서는 병렬 디코딩 단독 이득이 256에서 1.6×, 512에서 1.9×로 캐시 단독(3.6×, 3.3×)보다 낮고, 같은 과제에서 LLaDA가 보인 병렬 디코딩 단독 이득(2.5×, 5.8×)에도 못 미친다. 정확도는 GSM8K 512에서 76.0에서 74.0으로 내려가고, HumanEval 256에서는 49.4에서 54.3으로 오른다.

## 27.6배가 나온 설정: 8-shot 프리필과 생성 길이 1024

초록의 27.6배와 서론·Figure 1(c)의 13.3배는 모두 LLaDA, GSM8K 8-shot, 생성 길이 1024 설정에서 나온 값으로, 13.3배는 병렬 디코딩만 쓴 구성이고 27.6배는 여기에 DualCache를 더한 구성이다. 아래는 Table 4(5-shot·8-shot, 길이 1024)와 Table 5(8-shot, 길이 256·512·1024)를 한 표로 합친 것이다. 캐시 열은 모두 병렬 디코딩을 함께 쓴 결과다.

| 설정 | LLaDA | +Parallel | +Parallel+PrefixCache | +Parallel+DualCache |
|---|---|---|---|---|
| 5-shot, 1024 | 77.0 / 1.1 (1×) | 77.4 / 11.7 (10.6×) | 75.2 / 14.4 (13.1×) | 74.7 / 21.6 (19.6×) |
| 8-shot, 256 | 77.6 / 4.9 (1×) | 77.9 / 16.4 (3.3×) | 77.3 / 49.2 (10.0×) | 76.9 / 46.3 (9.4×) |
| 8-shot, 512 | 78.9 / 2.3 (1×) | 78.9 / 14.0 (6.1×) | 74.8 / 32.0 (13.9×) | 75.4 / 36.4 (15.8×) |
| 8-shot, 1024 | 77.3 / 0.7 (1×) | 78.0 / 9.3 (13.3×) | 75.7 / 13.0 (18.6×) | 76.0 / 19.3 (27.6×) |

배율이 길이에 따라 커지는 구조는 처리량의 절댓값으로 보면 분명해진다. 8-shot에서 기준 LLaDA는 생성 길이 256, 512, 1024에서 4.9, 2.3, 0.7 tok/s로 느려지고, DualCache 구성도 46.3, 36.4, 19.3 tok/s로 내려간다. 둘 다 느려지지만 기준선이 더 큰 비율로 느려지므로 배율은 9.4×에서 27.6×로 커진다. 저자들은 이를 긴 시퀀스에서 계산이 분할 상환(amortize)되는 효과로 설명한다. 프리필 길이도 같은 방향이다. 생성 길이 1024에서 5-shot을 8-shot으로 늘리면 DualCache 배율은 19.6×에서 27.6×로 커진다. 그러나 이때 절대 처리량은 21.6에서 19.3 tok/s로 낮아지고, 기준선이 1.1에서 0.7 tok/s로 더 크게 낮아진다. 긴 설정의 큰 배율은 느린 기준선과 함께 읽어야 한다.

Figure 1(c)(그림 5)는 같은 8-shot·1024 설정을 지연 시간으로 보여준다. 기준 LLaDA는 1024스텝에 샘플당 266초(0.7 tok/s)가 걸린다. 병렬 디코딩은 스텝 수를 약 100으로 줄여 26초(9.3 tok/s)가 되고, PrefixCache를 더하면 20초(13.0 tok/s), DualCache는 12초(19.3 tok/s)다.

생성이 짧으면 DualCache가 항상 낫지는 않다. 8-shot·256에서는 PrefixCache가 49.2 tok/s(10.0×)로 DualCache의 46.3 tok/s(9.4×)보다 빠르고, DualCache가 앞서는 것은 512부터다. 저자들은 DualCache가 긴 생성에서 대체로 PrefixCache를 앞선다고 정리한다(1024에서 27.6× 대 18.6×). 정확도 쪽에서는 이 설정에서 캐시의 비용이 수 점에 이른다. 8-shot·512에서 병렬 디코딩만 쓰면 78.9%지만, PrefixCache를 더하면 74.8%로 4.1점, DualCache는 75.4%로 3.5점 낮다. 5-shot·1024에서도 DualCache는 74.7%로 기준 LLaDA의 77.0%보다 낮다. 논문은 이 구간의 정확도를 경쟁력 있는(competitive) 수준으로 평가한다.

계산량과 메모리는 부록 Table 14가 비교한다. 열은 입력+생성 길이별 FLOPs(T)와 peak VRAM(G)이다.

| 방법 | 256+256 FLOPs | 256+256 VRAM | 512+512 FLOPs | 512+512 VRAM | 1024+1024 FLOPs | 1024+1024 VRAM |
|---|---|---|---|---|---|---|
| LLaDA | 7.68 | 15.07 | 15.36 | 15.20 | 30.71 | 15.44 |
| PrefixCache | 3.84 | 15.63 | 7.68 | 16.31 | 15.36 | 17.69 |
| DualCache | 0.48 | 15.36 | 0.48 | 15.76 | 0.48 | 16.57 |

논문 설명에 따르면 두 캐시 모두 하나의 전체 시퀀스 캐시를 블록으로 나눠 쓰고 복제하지 않으므로 메모리 증가가 작다. PrefixCache는 prefix만 재사용하고, DualCache는 현재 디코딩 블록을 뺀 나머지를 모두 유지한다. 256+256에서 DualCache의 FLOPs는 7.68T에서 0.48T로 줄고, VRAM은 15.07G에서 15.36G로 늘어난다. 본문은 1024+1024에서도 VRAM이 16.6GB 안쪽이라고 쓰는데, 표에서 이 범위에 드는 것은 DualCache(16.57G)이고 PrefixCache는 17.69G다. 세 길이 설정 모두에서 PrefixCache의 peak VRAM이 DualCache보다 높다.

## 블록 크기·임계값·refresh 간격의 선택

블록 크기는 GSM8K(5-shot)에서 정확도와 처리량을 함께 잰 Figure 4로 정했다. 논문 정리에 따르면 블록이 작을수록 정확도는 높지만 캐시 갱신이 잦아져 오버헤드가 늘고, 블록이 크면 캐시와 실제 상태의 불일치가 커질 위험이 있다. 그림에는 선택된 블록 크기 32 지점에 캐시를 쓰지 않을 때 대비 3.3배 가속이 표시되어 있고, 블록을 128, 256으로 키우면 정확도가 크게 떨어진다. 저자들은 32를 처리량과 정확도의 균형점으로 택했다. 부록의 정성 비교(Table 7)에서는 DualCache 블록 크기 8, 16, 32가 산수 문제와 관용구 문제 모두에서 같은 정답을 냈는데, 두 프롬프트에 한정된 관찰이다.

![신뢰도 임계값별 GSM8K 정확도·스텝 수와 고정 top-K 기준선 비교](/assets/img/posts/fast-dllm-training-free-acceleration-of-diffusio/figure5.png){: w="800" }
_그림 6. 논문 Figure 5. 임계값별 GSM8K(5-shot) 정확도와 추론 스텝 수, 같은 스텝당 토큰 수에서 고정 top-2·4·8 기준선과의 비교_

Figure 5(a)는 임계값 0.5~1.0에서의 GSM8K(5-shot) 정확도를 보여주고, 점선은 매 스텝 상위 2·4·8개를 고정으로 푸는 기준선이다. 점 라벨로 표시된 스텝당 평균 토큰 수는 1.00~7.01 범위다. 저자들은 신뢰도 기반 전략이 비슷하거나 적은 NFE(함수 평가 횟수, number of function evaluations)로 고정 기준선보다 높은 정확도를 낸다고 보고한다. 또 1토큰/스텝 기준선의 정확도에 근접하면서도 처리량은 훨씬 높다고 쓴다. 같은 평균 토큰 수에서 두 방식을 비교한 Figure 5(c)가 이 주장의 핵심 근거다. 같은 병렬도에서 정확도가 갈린다는 것은, 한 스텝의 토큰 수보다 함께 푸는 위치의 선택이 정확도에 영향을 준다는 해석과 양립한다.

부록 사례(Table 8)는 비용 쪽을 보여준다. 임계값 0.7, 0.8, 0.9에서 산수 문제의 NFE는 9, 12, 20으로, 관용구 문제는 74, 79, 86으로 늘었고, 두 프롬프트 모두 정답은 같았다. 저자들은 임계값이 주로 계산 비용을 바꾼다고 해석한다. 벤치마크 단위의 정확도 변화는 Figure 5에서 확인해야 하며, 두 프롬프트 사례를 일반화할 수는 없다.

멀티모달 확장인 LLaDA-V에서는 블록 분할 자체가 문제가 되었다. MathVista를 48스텝으로 디코딩할 때 블록 길이 4, 8, 16, 32, 96의 정확도는 각각 51.2, 50.7, 51.8, 52.3, 59.7%로, 96에서만 높다(Table 9). 그래서 저자들은 출력을 작은 블록으로 나누지 않고 블록 길이를 96으로 고정했다. 대신 가장 최근의 전체 블록으로 $r$ 디코딩 스텝마다 캐시를 갱신하는 refresh 방식을 썼다(Table 10).

| refresh 간격 $r$ | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| MathVista 정확도 (%) | 59.2 | 59.2 | 58.2 | 57.1 | 56.6 |
| 처리량 (tok/s) | 15.9 | 19.5 | 21.1 | 25.2 | 28.2 |

간격을 넓힐수록 처리량은 오르고 정확도는 내려간다. Table 3의 Fast-dLLM 값(MathVista 56.6%, 28.2 tok/s, 9.9×)은 이 표의 $r=32$ 행과 같다. 같은 Table 3에서 전체 스텝 기준선은 59.2%·2.84 tok/s, 스텝을 절반으로 줄인 기준선은 59.7%·5.56 tok/s(1.96×)다. 따라서 MathVista에서 Fast-dLLM의 정확도는 전체 스텝 기준선보다 59.2에서 56.6으로 2.6점 낮다. MathVerse에서는 정확도가 28.5%에서 28.6%로 비슷하고, 처리량은 2.75에서 23.3 tok/s(8.5×)로 오른다. 정확도를 유지해야 한다면 Table 10의 $r=2, 4$ 행(59.2%, 15.9·19.5 tok/s)이 선택지가 된다. 이미지 묘사 사례(Figure 6)에서는 생성 시간이 63.0초에서 6.8초로 줄었다. 단일 이미지에 대한 사례이고 정량 지표 없이 두 캡션을 나란히 제시하므로, 품질 비교는 정성적 판단에 머문다.

## 큰 배치, 다른 가속 기법, 증류 모델에서 확인된 적용 범위

부록 C.5는 프리필 256, 생성 길이 16·32·64, 배치 1~32 조건에서 PrefixCache, LLaDA, AR 모델인 LLaMA의 처리량을 비교한다(Figure 9). 병렬 디코딩은 더미 입력 토큰의 영향을 받는다는 이유로 이 비교에서 빼고 캐시 효과만 측정했다. 생성 길이 16, 배치 32에서 PrefixCache는 211 tok/s 이상으로 LLaDA의 43 tok/s보다 높고, 저자들은 이를 5배에 가까운 향상으로 정리한다. LLaDA의 처리량은 배치 8 이후 정체되며, 저자들은 확산 LLM이 본질적으로 compute-bound이기 때문이라고 설명한다. LLaMA는 배치가 커지면서 memory-bound에서 compute-bound로 옮겨가며 큰 배치에서 높은 절대 처리량을 낸다. 본문 정리에 따르면 PrefixCache는 작은 배치에서 LLaMA와 비슷하거나 앞서지만 큰 배치에서는 뒤처지고, 저자들은 디코딩 중 전 어텐션의 오버헤드를 원인으로 든다. 단일 요청 지연이 중요한 환경과 큰 배치로 처리량을 내는 서빙 환경에서 결론이 달라지는 셈이다.

![배치 크기와 생성 길이에 따른 PrefixCache·LLaDA·LLaMA 처리량](/assets/img/posts/fast-dllm-training-free-acceleration-of-diffusio/figure9.png){: w="650" }
_그림 7. 논문 Figure 9. 프리필 256, 생성 길이 16·32·64에서 배치 크기에 따른 PrefixCache·LLaDA·LLaMA 처리량_

동시기의 다른 dLLM 가속 기법과의 비교는 Table 15(GSM8K 5-shot)에 있다. 값 유사도 기반 적응형 캐시인 dLLM-Cache는 생성 길이 256과 512에서 각각 79.2%·18.0 tok/s, 78.0%·9.2 tok/s다. suffix 토큰을 가지치기하는 DPad에 Fast-dLLM의 병렬 디코딩과 PrefixCache를 더하면 77.6%·54.0 tok/s, 79.2%·53.8 tok/s가 된다. 같은 표의 Fast-dLLM은 78.5%·54.4 tok/s, 77.3%·35.3 tok/s다. 저자들은 dLLM-Cache가 내용 기반 유사도를, Fast-dLLM이 인접 스텝 간 시간적 유사도를 쓰고, DPad는 suffix 가지치기라는 다른 축을 다룬다고 보고 이들을 결합 가능한 보완 관계로 본다. DPad 결합 구성은 512에서도 처리량이 256과 거의 같다. suffix를 줄이는 방식이 생성 길이에 따른 처리량 하락을 완화하는 것으로 해석할 수 있다.

신뢰도 기반 디코딩은 증류된 few-step 모델인 dParallel에도 적용된다(Table 13, GSM8K). 저자들은 증류 모델의 신뢰도가 원래 높다고 설명하며, dParallel에 임계값 0.5의 신뢰도 기반 디코딩을 적용한 구성은 49.9 tok/s·76.5%다. 여기에 PrefixCache를 더하면 92.0 tok/s·77.1%가 되어, 저자들은 1.84배의 추가 처리량 이득을 보고한다. 블록당 디코딩 스텝이 적을수록 캐시 재사용의 충실도가 높아진다는 것이 저자들의 설명이다. 같은 표의 기준 LLaDA는 6.7 tok/s·79.3%로, 두 dParallel 구성의 정확도는 기준보다 낮다. 한 스텝 확산 LLM은 다운스트림 과제가 아니라 perplexity 위주로 평가되어 비교 설정에 넣지 못했다고 저자들은 밝히며, 극단적인 증류 영역으로의 일반화를 향후 과제로 남긴다.

LLaDA-1.5에 Fast-dLLM을 적용한 결과(Table 12)에서 GSM8K 정확도는 256에서 78.5에서 80.7로, 512에서 77.2에서 80.4로 오른다. 그러나 MATH 512에서는 정확도(36.0에서 35.1)와 처리량(47.1에서 41.1 tok/s)이 모두 낮아, LLaDA-1.5가 정확도나 속도 중 하나는 일관되게 낫다는 저자들의 요약과 맞지 않는다.

정확도 평가는 수학·코드 생성, IFEval, 멀티모달 수학 벤치마크에 집중되어 있다. 생성 길이가 명시된 텍스트 모델의 정확도 평가는 256~1024 범위이고, 부록 C.5의 생성 길이 16·32·64는 정확도 없이 처리량만 비교한 조건이다. 다른 과제나 이 범위 밖의 생성 길이에서 정확도가 어떻게 변하는지는 논문 실험의 범위 밖이다.
