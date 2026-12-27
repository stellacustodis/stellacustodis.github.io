---
title: "Glow: Generative Flow with Invertible 1×1 Convolutions"
seo_title: "Glow 논문 리뷰: 가역 1×1 합성곱을 쓰는 흐름 생성 모델"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/glow-generative-flow-with-invertible-1x1-convolu/
categories:
  - AI
  - Paper Review
tags: [paper-review, normalizing-flow, generative-model, density-estimation, invertible-convolution]
description: "Glow는 NICE·RealNVP의 고정 채널 치환을 학습 가능한 가역 1×1 합성곱으로 바꾸고 actnorm을 더한 흐름 기반 생성모델이다. 층별 log-determinant 계산, CIFAR-10·ImageNet·LSUN의 bits/dim 비교, CelebA-HQ 온도 샘플링을 정리한다."
related: [flow-improving-flow-based-generative-models-with, invertible-residual-networks, residual-flows-for-invertible-generative-modelin, survae-flows]
paper:
  authors: "Diederik P. Kingma, Prafulla Dhariwal"
  venue: "NeurIPS 2018"
  presentation: "Poster"
  institutions: ["OpenAI", "Google AI"]
  code: "https://github.com/openai/glow"
---

Glow는 NICE·RealNVP 계열의 흐름 기반 생성모델(flow-based generative model)이다. 이 계열은 coupling 층 사이에서 채널 순서를 고정 규칙으로 뒤집었다. Glow는 그 자리에 학습 가능한 가역 1×1 합성곱(invertible 1×1 convolution)을 넣었다. 여기에 actnorm을 더했는데, actnorm은 초기화 이후 배치 통계에 의존하지 않는 채널별 스케일·바이어스 층이다. coupling의 분할 방식은 채널 축 하나로 정리했다. 저자들은 이 구조로 CIFAR-10·ImageNet·LSUN에서 RealNVP보다 낮은 bits per dimension을 보고한다. 또한 로그우도만 최적화한 모델로 256×256 얼굴 이미지를 합성하고, 보간하고, 속성을 조작한다.

## 자기회귀의 순차 합성, VAE의 하한, GAN의 인코더 부재와 흐름 모델

논문은 우도 기반 생성모델을 세 갈래로 나누고, 각각이 치르는 비용을 정리한다.

- **자기회귀 모델(autoregressive model)**: 구조가 단순하다. 그러나 합성의 계산 길이가 데이터 차원에 비례하므로 병렬화가 제한된다. 큰 이미지와 비디오에서 이 제약이 커진다.
- **변분 오토인코더(VAE)**: 학습과 합성을 병렬로 수행한다. 대신 로그우도의 하한을 최적화하며, 최적화가 상대적으로 까다롭다.
- **흐름 모델**: NICE에서 처음 제시되고 RealNVP로 확장되었다. 데이터와 잠재 변수를 가역 변환으로 잇는다. 그래서 잠재 변수 추론과 로그우도 평가에 근사가 들어가지 않는다.

논문이 드는 흐름 모델의 장점은 네 가지다.

1. 정확한 잠재 변수 추론과 로그우도 최적화
2. 추론·합성 양쪽의 병렬화
3. 다운스트림 작업에 쓸 수 있는 잠재 공간
4. 메모리 절감 가능성. RevNet(Gomez et al., 2017)에 따르면 가역 신경망에서 기울기 계산에 드는 메모리는 깊이에 선형이 아니라 상수다.

비교 대상의 약점도 같은 축 위에 놓인다. VAE는 데이터에 대응하는 잠재 변수를 근사적으로만 추론한다. GAN은 크고 사실적인 이미지 합성으로 알려져 있지만 인코더가 없다. 또한 데이터 분포 전체를 지지(full support)하지 못할 수 있다. 최적화도 어렵고, 과적합과 일반화를 평가하기도 어렵다. 자기회귀 모델은 은닉층의 주변분포가 알려져 있지 않아 데이터를 유효하게 조작하기 어렵다. 논문이 인용한 근거에 따르면 자기회귀 모델로 고차원 데이터를 합성하면 보통 몇 자릿수 더 오래 걸린다.

저자들은 같은 기준으로 MAF를 비교에서 제외했다. MAF는 합성을 병렬화할 수 없기 때문이다. Reed et al.(2017)은 자기회귀 합성을 크게 가속하는 기법을 다루었는데, 저자들은 이 계열과의 비교를 후속 과제로 남겼다. 정량 비교의 기준선은 같은 흐름 계열인 RealNVP다.

## 식 (1)~(8): 층별 log-determinant의 합으로 쓰는 정확한 로그우도

$\mathbf{x}$는 미지의 참 분포 $p^*(\mathbf{x})$를 따르는 $M$차원 확률 벡터다. 모델 $p_{\boldsymbol\theta}(\mathbf{x})$는 파라미터 $\boldsymbol{\theta}$를 가지며, i.i.d. 데이터셋 $\mathcal{D}$의 샘플 $N$개로 학습한다. 이산 데이터의 목적함수는 평균 음의 로그우도다.

$$
\mathcal{L}(\mathcal{D}) = \frac{1}{N}\sum_{i=1}^{N} -\log p_{\boldsymbol\theta}(\mathbf{x}^{(i)}) \tag{1}
$$

연속 데이터에서는 균등 노이즈 $u\sim\mathcal{U}(0,a)$를 더한 $\tilde{\mathbf{x}}^{(i)} = \mathbf{x}^{(i)}+u$를 쓴다. 폭 $a$는 데이터의 이산화 수준으로 정해진다.

$$
\mathcal{L}(\mathcal{D}) \simeq \frac{1}{N}\sum_{i=1}^{N} -\log p_{\boldsymbol\theta}(\tilde{\mathbf{x}}^{(i)}) + c \tag{2}
$$

상수 $c=-M\cdot\log a$는 $M$과 $a$만으로 정해지므로 $\boldsymbol\theta$에 대한 기울기에 영향을 주지 않는다. 논문은 식 (1)과 (2)가 모두 nats 또는 bits 단위의 기대 압축 비용을 잰다고 설명한다. 뒤 실험의 지표 bits per dimension은 이 평균 음의 로그우도를 차원당 bit 단위로 나타낸 값이다. 최적화는 미니배치 확률적 경사 하강으로 한다.

생성 과정은 두 단계다. 단순한 사전분포에서 잠재 변수를 뽑고, 이를 가역 함수에 통과시킨다.

$$
\mathbf{z}\sim p_{\boldsymbol\theta}(\mathbf{z}) \tag{3}
$$

$$
\mathbf{x} = \mathbf{g}_{\boldsymbol\theta}(\mathbf{z}) \tag{4}
$$

사전분포는 보통 구형 가우시안 $p_{\boldsymbol\theta}(\mathbf{z})=\mathcal{N}(\mathbf{z};\mathbf{0},\mathbf{I})$다. $\mathbf{g}$는 전단사(bijective)다. 그래서 추론은 $\mathbf{z}=\mathbf{f}(\mathbf{x})=\mathbf{g}^{-1}(\mathbf{x})$로 정확히 계산된다. 이하 첨자 $\boldsymbol\theta$는 생략한다. $\mathbf{f}$는 $K$개 가역 변환의 연쇄다. 중간 표현을 $\mathbf{h}_i$로 두고, $\mathbf{h}_0\triangleq\mathbf{x}$, $\mathbf{h}_K\triangleq\mathbf{z}$로 정의한다.

$$
\mathbf{x} \overset{\mathbf{f}_1}{\longleftrightarrow} \mathbf{h}_1 \overset{\mathbf{f}_2}{\longleftrightarrow} \mathbf{h}_2 \cdots \overset{\mathbf{f}_K}{\longleftrightarrow} \mathbf{z} \tag{5}
$$

이런 가역 변환의 연쇄를 (정규화) 흐름((normalizing) flow)이라 부른다. 식 (4)에 변수 변환 공식을 적용하면 데이터의 로그밀도는 다음과 같다.

$$
\log p_{\boldsymbol\theta}(\mathbf{x}) = \log p_{\boldsymbol\theta}(\mathbf{z}) + \log\lvert\det(d\mathbf{z}/d\mathbf{x})\rvert \tag{6}
$$

$$
\log p_{\boldsymbol\theta}(\mathbf{x}) = \log p_{\boldsymbol\theta}(\mathbf{z}) + \sum_{i=1}^{K}\log\lvert\det(d\mathbf{h}_i/d\mathbf{h}_{i-1})\rvert \tag{7}
$$

식 (6)에서 식 (7)로 넘어가는 단계는 야코비안을 연쇄 법칙으로 풀어쓰면 확인된다.

$$
\frac{d\mathbf{z}}{d\mathbf{x}} = \frac{d\mathbf{h}_K}{d\mathbf{h}_{K-1}}\cdots\frac{d\mathbf{h}_1}{d\mathbf{h}_0},
\qquad
\log\left\lvert\det\frac{d\mathbf{z}}{d\mathbf{x}}\right\rvert = \sum_{i=1}^{K}\log\left\lvert\det\frac{d\mathbf{h}_i}{d\mathbf{h}_{i-1}}\right\rvert
$$

행렬곱의 행렬식은 각 행렬식의 곱이다. 여기에 로그를 씌우면 합이 된다. 구현에서는 층마다 순방향 출력과 log-determinant 스칼라 하나만 넘기면 된다. 이 스칼라들을 더해 전체 로그우도를 조립한다.

두 항의 역할은 표준 가우시안 사전분포에서 잘 드러난다. $\log\mathcal{N}(\mathbf{z};\mathbf{0},\mathbf{I})$는 상수를 빼면 $-\tfrac12\lVert\mathbf{z}\rVert^2$이고, $\mathbf{z}$를 원점 쪽으로 당긴다. 이 항만 최대화하면 모든 $\mathbf{x}$를 원점 근처로 수축시키는 $\mathbf{f}$가 유리해진다. log-determinant 항은 이 퇴화를 막는다. 이 항은 각 변환이 바꾸는 국소 부피를 로그로 잰 값이어서, 공간을 수축시키면 큰 음수가 된다. 로그우도는 두 항의 균형으로 정해진다.

log-determinant를 쉽게 계산하는 기본 전략은 야코비안 $d\mathbf{h}_i/d\mathbf{h}_{i-1}$이 삼각 행렬이 되는 변환을 고르는 것이다. 삼각 행렬의 행렬식은 대각 원소의 곱이므로 다음이 성립한다.

$$
\log\lvert\det(d\mathbf{h}_i/d\mathbf{h}_{i-1})\rvert = \mathtt{sum}(\log\lvert\mathtt{diag}(d\mathbf{h}_i/d\mathbf{h}_{i-1})\rvert) \tag{8}
$$

$\mathtt{sum}()$은 모든 원소의 합, $\log()$는 원소별 로그, $\mathtt{diag}()$는 야코비안의 대각 성분을 뜻한다. Glow의 세 구성요소는 각각 이 형태를 따르거나, 행렬식 계산을 작은 블록 하나로 줄인다.

이 절에 쓰인 식의 유도는 [야코비안과 변수변환, Hutchinson 대각합 추정](/posts/math-change-of-variables/)에서 다룬다.

## actnorm → 가역 1×1 합성곱 → affine coupling으로 이루어진 흐름 한 스텝

Glow의 흐름 한 스텝(step of flow)은 actnorm, 가역 1×1 합성곱, affine coupling 층을 차례로 통과한다. 이 스텝을 $K$번 쌓은 블록이 RealNVP의 multi-scale 구조 안에 들어간다. 그림 1(b)에서 각 레벨은 squeeze, $K$개의 스텝, split으로 이루어진다. 이 레벨은 $L-1$번 반복되고, 레벨마다 잠재 변수 $\mathbf{z}_i$가 나온다. 마지막 레벨은 squeeze와 $K$개의 스텝을 거쳐 $\mathbf{z}_L$을 낸다. 구조를 정하는 하이퍼파라미터는 흐름 깊이 $K$와 레벨 수 $L$이다. 논문은 multi-scale 구조의 세부를 RealNVP 논문에 맡긴다.

![흐름 한 스텝을 이루는 세 층과 multi-scale 구조](/assets/img/posts/glow-generative-flow-with-invertible-1x1-convolu/figure2.png){: w="700" }
_그림 1. 원문 Figure 2. (a) 흐름 한 스텝의 세 층, (b) 스텝 K개를 묶어 레벨을 쌓는 multi-scale 구조_

표 1(원문 Table 1)은 세 층의 순방향, 역방향, log-determinant를 정리한다.

| 층 | 순방향 | 역방향 | log-determinant |
|---|---|---|---|
| Actnorm (3.1절) | $\forall i,j:\ \mathbf{y}_{i,j} = \mathbf{s}\odot\mathbf{x}_{i,j} + \mathbf{b}$ | $\forall i,j:\ \mathbf{x}_{i,j} = (\mathbf{y}_{i,j} - \mathbf{b})/\mathbf{s}$ | $h\cdot w\cdot \mathtt{sum}(\log\lvert\mathbf{s}\rvert)$ |
| 가역 1×1 합성곱, $\mathbf{W}:[c\times c]$ (3.2절) | $\forall i,j:\ \mathbf{y}_{i,j} = \mathbf{W}\mathbf{x}_{i,j}$ | $\forall i,j:\ \mathbf{x}_{i,j} = \mathbf{W}^{-1}\mathbf{y}_{i,j}$ | $h\cdot w\cdot\log\lvert\det(\mathbf{W})\rvert$<br>또는<br>$h\cdot w\cdot\mathtt{sum}(\log\lvert\mathbf{s}\rvert)$ (식 (10)) |
| Affine coupling (3.3절) | $\mathbf{x}_a, \mathbf{x}_b = \mathtt{split}(\mathbf{x})$<br>$(\log\mathbf{s}, \mathbf{t}) = \mathtt{NN}(\mathbf{x}_b)$<br>$\mathbf{s} = \exp(\log\mathbf{s})$<br>$\mathbf{y}_a = \mathbf{s}\odot\mathbf{x}_a + \mathbf{t}$<br>$\mathbf{y}_b = \mathbf{x}_b$<br>$\mathbf{y} = \mathtt{concat}(\mathbf{y}_a, \mathbf{y}_b)$ | $\mathbf{y}_a, \mathbf{y}_b = \mathtt{split}(\mathbf{y})$<br>$(\log\mathbf{s}, \mathbf{t}) = \mathtt{NN}(\mathbf{y}_b)$<br>$\mathbf{s} = \exp(\log\mathbf{s})$<br>$\mathbf{x}_a = (\mathbf{y}_a - \mathbf{t})/\mathbf{s}$<br>$\mathbf{x}_b = \mathbf{y}_b$<br>$\mathbf{x} = \mathtt{concat}(\mathbf{x}_a, \mathbf{x}_b)$ | $\mathtt{sum}(\log(\lvert\mathbf{s}\rvert))$ |

$\mathbf{x}$는 층의 입력, $\mathbf{y}$는 출력이며, 둘 다 $[h\times w\times c]$ 텐서다. $(i,j)$는 공간 인덱스다. 따라서 $\mathbf{x}_{i,j}$는 한 위치에서 길이 $c$인 채널 벡터다. $\mathtt{NN}()$은 비선형 사상이다. ResNet이나 RealNVP에서 쓰는 얕은 합성곱 신경망이 그 예다.

세 행의 $\mathbf{s}$는 서로 다른 양이다.

- actnorm 행: 학습되는 채널별 스케일
- 1×1 합성곱 행: 식 (10)의 LU 분해 대각 벡터
- coupling 행: 신경망이 출력하는 원소별 스케일

구현에서 같은 이름을 쓰면 섞이기 쉽다.

log-determinant 열에서 $h\cdot w$가 곱해지는 층은 actnorm과 1×1 합성곱뿐이다. 두 층은 같은 파라미터를 $h\cdot w$개 위치 모두에 적용한다. 그래서 한 위치의 기여가 $h\cdot w$번 반복된다. 반면 coupling의 $\mathbf{s}$는 위치마다 값이 다르고, $\mathtt{sum}$이 이미 모든 위치를 더한다.

### PU당 미니배치 1에서 배치 정규화를 대체하는 actnorm

RealNVP는 깊은 모델의 학습 문제를 완화하려고 배치 정규화(batch normalization)를 썼다. 배치 정규화는 활성값에 노이즈를 더한다. 이 노이즈의 분산은 GPU 같은 처리 장치(processing unit, PU)당 미니배치 크기에 반비례한다. 그래서 PU당 미니배치가 작으면 성능이 떨어진다고 알려져 있다. Glow는 큰 이미지를 학습할 때 메모리 제약 때문에 PU당 미니배치를 1로 쓴다. 배치 정규화를 쓰면 이 문제를 그대로 안게 된다.

actnorm(activation normalization)은 채널별 스케일 $\mathbf{s}$와 바이어스 $\mathbf{b}$로 활성값을 affine 변환한다. 두 파라미터는 초기 미니배치에서 actnorm 출력이 채널마다 평균 0, 분산 1이 되도록 초기화된다. 이런 초기화를 데이터 의존 초기화(data dependent initialization)라고 한다. 초기화 이후에는 두 파라미터를 데이터와 무관한 일반 학습 파라미터로 다룬다.

초기화 조건은 직접 풀린다. 초기 미니배치에서 채널별 평균 $\mu$와 표준편차 $\sigma$를 구하면, $s=1/\sigma$, $b=-\mu/\sigma$가 양의 스케일 해다. 초기화 뒤에는 배치 통계를 다시 계산하지 않는다. 그래서 학습과 추론에 같은 변환이 적용된다. log-determinant $h\cdot w\cdot\mathtt{sum}(\log\lvert\mathbf{s}\rvert)$가 나오는 이유도 간단하다. 야코비안은 대각 행렬이고, 채널 $k$의 스케일 $s_k$가 그 대각에 $h\cdot w$번 나타난다.

## affine coupling에서 NN()을 역변환하지 않아도 되는 이유

affine coupling은 입력을 채널 축으로 반씩 나눠 $\mathbf{x}_a,\mathbf{x}_b$로 둔다. 신경망은 $\mathbf{x}_b$만 입력받아 원소별 스케일 $\mathbf{s}$와 이동량 $\mathbf{t}$를 만들고, 이 둘을 $\mathbf{x}_a$에 적용한다. 원소별 연산이 정의되려면 $\mathbf{s},\mathbf{t}$의 모양이 $\mathbf{x}_a$와 같아야 한다.

표 1의 순방향 정의에서 입력은 $(\mathbf{x}_a,\mathbf{x}_b)$, 출력은 $(\mathbf{y}_a,\mathbf{y}_b)$ 순서로 놓는다. 이때 야코비안을 블록으로 쓰면 다음과 같다.

$$
\frac{\partial(\mathbf{y}_a,\mathbf{y}_b)}{\partial(\mathbf{x}_a,\mathbf{x}_b)} =
\begin{pmatrix}
\mathrm{diag}(\mathbf{s}) & \partial\mathbf{y}_a/\partial\mathbf{x}_b \\
\mathbf{0} & \mathbf{I}
\end{pmatrix}
$$

$\mathbf{y}_b=\mathbf{x}_b$이므로 아래 행은 $(\mathbf{0},\mathbf{I})$다. $\mathbf{y}_a$는 $\mathbf{x}_a$에 원소별 곱으로 의존하므로 왼쪽 위 블록은 대각 행렬이다. 블록 삼각 행렬의 행렬식은 대각 블록 행렬식의 곱이므로 $\mathbf{s}$의 원소곱이다. 로그를 취하면 표 1의 $\mathtt{sum}(\log\lvert\mathbf{s}\rvert)$이 된다. 또 $\mathbf{s}=\exp(\log\mathbf{s})>0$이므로 이 값은 신경망이 낸 $\log\mathbf{s}$의 합과 같다.

신경망을 거치는 복잡한 의존성은 오른쪽 위 블록 $\partial\mathbf{y}_a/\partial\mathbf{x}_b$에만 나타나고, 행렬식에는 영향을 주지 않는다. 역방향에서는 $\mathbf{y}_b=\mathbf{x}_b$이므로 $\mathtt{NN}(\mathbf{y}_b)$를 다시 계산하면 순방향과 같은 $(\log\mathbf{s},\mathbf{t})$가 나온다. 이 값으로 $\mathbf{x}_a=(\mathbf{y}_a-\mathbf{t})/\mathbf{s}$를 복원한다. 따라서 NN()은 가역일 필요가 없다. log-determinant도 신경망 크기와 무관하게 원소별 합으로 계산된다. additive coupling은 $\mathbf{s}=\mathbf{1}$인 특수한 경우이며, log-determinant가 0이다.

**0 초기화.** Glow는 각 NN()의 마지막 합성곱을 0으로 초기화한다. 그러면 $\log\mathbf{s}=\mathbf{0}$, $\mathbf{t}=\mathbf{0}$이므로 $\mathbf{s}=\mathbf{1}$, $\mathbf{y}_a=\mathbf{x}_a$다. coupling은 항등 함수로 시작하고, log-determinant도 0이다. 저자들은 이 초기화가 매우 깊은 네트워크의 학습에 도움이 되었다고 보고한다. 1×1 합성곱도 무작위 회전 행렬로 초기화된다. 따라서 학습을 시작할 때 흐름 스텝은 actnorm의 정규화와 직교 회전만으로 이루어진다.

**분할 방식.** split은 채널 축으로만 한다. RealNVP는 체커보드 패턴으로 공간 방향 분할도 썼지만, Glow는 이를 쓰지 않아 전체 구조가 더 단순하다.

**치환이 필요한 이유.** $\mathbf{y}_b=\mathbf{x}_b$이므로 한 coupling 층에서 절반의 채널은 바뀌지 않고 통과한다. 충분한 스텝을 거친 뒤 모든 차원이 다른 모든 차원에 영향을 주려면 각 스텝 앞에서 변수를 섞어야 한다. NICE와 RealNVP는 additive coupling 앞에서 채널 순서를 뒤집었다. 고정 무작위 치환도 대안이 된다. Glow의 1×1 합성곱은 이 두 방식을 일반화한 것이다.

## 채널 뒤집기를 c×c 행렬로 일반화한 가역 1×1 합성곱

입력과 출력 채널 수가 같은 1×1 합성곱은 모든 공간 위치의 채널 벡터에 같은 $c\times c$ 행렬 $\mathbf{W}$를 곱한다. $\mathbf{W}$가 치환 행렬이면 이 연산은 채널 뒤집기나 고정 무작위 치환과 같다. 따라서 1×1 합성곱은 치환을 포함하는 일반화이며, Glow는 이 행렬을 학습한다. 아래 식에서 굵은 $\mathbf{h}$는 $h\times w\times c$ 입력 텐서이고, 이탤릭 $h$는 높이다.

$$
\log\left\lvert\det\left(\frac{d\,\mathtt{conv2D}(\mathbf{h};\mathbf{W})}{d\,\mathbf{h}}\right)\right\rvert = h\cdot w\cdot\log\lvert\det(\mathbf{W})\rvert \tag{9}
$$

식 (9)는 표 1의 정의를 위치별로 풀면 나온다. 위치 $(i,j)$의 출력은 같은 위치의 입력에만 의존한다. 그래서 위치 단위로 정렬한 야코비안은 $\mathbf{W}$가 $h\cdot w$개 놓인 블록 대각 행렬이고, 행렬식은 $\det(\mathbf{W})^{h\cdot w}$이다.

치환 행렬은 $\lvert\det\rvert=1$이므로 log-determinant가 0이다. 초기값인 무작위 회전 행렬도 log-determinant가 0이다. 저자들에 따르면 SGD 한 스텝 뒤부터 이 값이 0에서 벗어나기 시작한다. 고정 치환은 부피를 바꾸지 못한다. 학습되는 $\mathbf{W}$는 부피 변화까지 학습 대상에 넣는다고 해석할 수 있다.

비용 면에서 $\det(\mathbf{W})$를 계산하거나 미분하는 데는 $O(c^3)$이 든다. 논문은 이것이 $\mathtt{conv2D}(\mathbf{h};\mathbf{W})$ 자체의 비용 $O(h\cdot w\cdot c^2)$와 비슷한 경우가 많다고 설명한다. 역방향에는 $\mathbf{W}^{-1}$이 필요하다.

식 (9)의 항은 $\det(\mathbf{W})\to 0$일 때 $-\infty$로 간다. 그래서 로그우도를 최대화하면 특이 행렬에 다가가는 방향이 벌점을 받는다. 이 벌점만으로 학습 중 가역성이 보장되는지는 논문 본문에서 다루지 않는다.

### 식 (10)~(11): LU 분해로 행렬식을 O(c)에 계산하기

$\mathbf{W}$를 처음부터 LU 분해 형태로 매개변수화하면 행렬식 비용이 $O(c^3)$에서 $O(c)$로 줄어든다.

$$
\mathbf{W}=\mathbf{P}\mathbf{L}(\mathbf{U}+\mathtt{diag}(\mathbf{s})) \tag{10}
$$

$\mathbf{P}$는 치환 행렬, $\mathbf{L}$은 대각이 1인 하삼각 행렬, $\mathbf{U}$는 대각이 0인 상삼각 행렬, $\mathbf{s}$는 벡터다.

$$
\log\lvert\det(\mathbf{W})\rvert=\mathtt{sum}(\log\lvert\mathbf{s}\rvert) \tag{11}
$$

식 (10)의 세 인수에 행렬식의 곱 성질을 적용하면 식 (11)이 나온다.

- $\lvert\det\mathbf{P}\rvert=1$
- $\mathbf{L}$은 단위 대각 하삼각 행렬이므로 $\det\mathbf{L}=1$
- $\mathbf{U}+\mathtt{diag}(\mathbf{s})$는 대각이 $\mathbf{s}$인 상삼각 행렬이므로 행렬식이 $\mathbf{s}$의 원소곱

이로부터 두 가지 구현 조건이 따른다. 첫째, 식 (11)은 $\mathbf{L}$의 대각이 1이고 $\mathbf{U}$의 대각이 0인 구조가 학습 내내 유지될 때만 성립한다. 둘째, $\mathbf{W}$가 가역이려면 $\mathbf{s}$의 모든 원소가 0이 아니어야 한다.

초기화는 다음 순서로 한다. 먼저 무작위 회전 행렬 $\mathbf{W}$를 뽑는다. 그다음 이에 대응하는 $\mathbf{P}$, $\mathbf{L}$, $\mathbf{U}$, $\mathbf{s}$를 계산한다. 이후 $\mathbf{P}$는 고정하고 나머지는 최적화한다. 저자들은 계산 비용 차이가 $c$가 클 때 의미 있어진다고 설명하면서도, 실험에 쓴 네트워크에서는 wallclock 시간 차이가 크게 측정되지 않았다고 밝힌다.

## 한 스텝의 순방향 log-det 누적과 역방향 합성 순서

표 1과 식 (7)을 실행 순서로 옮기면 다음과 같다. 함수 이름은 설명용이며 특정 라이브러리의 API가 아니다.

```python
# 의사코드: 흐름 한 스텝 (표 1). 배치 축은 생략, x: [h, w, c]
def step_forward(x, p):
    h, w, c = x.shape
    # actnorm: p.s_act, p.b_act는 [c]
    x = p.s_act * x + p.b_act
    logdet = h * w * sum(log(abs(p.s_act)))
    # 가역 1x1 합성곱: 모든 위치 (i, j)에 같은 W [c, c]를 곱한다
    x = per_position_matmul(p.W, x)          # x[i, j] <- W @ x[i, j]
    logdet += h * w * log(abs(det(p.W)))     # LU 매개변수화면 h * w * sum(log(abs(p.s_lu)))
    # affine coupling: 채널 축으로 절반씩
    x_a, x_b = split_channels(x)             # 각각 [h, w, c/2]
    log_s, t = p.NN(x_b)                     # 각각 x_a와 같은 모양
    y_a = exp(log_s) * x_a + t
    logdet += sum(log_s)                     # s = exp(log_s) > 0 이므로 log|s| = log_s
    return concat_channels(y_a, x_b), logdet

def step_reverse(y, p):
    # 순방향의 역순: coupling -> 1x1 합성곱 -> actnorm
    y_a, y_b = split_channels(y)
    log_s, t = p.NN(y_b)                     # y_b = x_b 이므로 순방향과 같은 출력
    x = concat_channels((y_a - t) / exp(log_s), y_b)
    x = per_position_matmul(inv(p.W), x)
    x = (x - p.b_act) / p.s_act
    return x
```

학습에서는 데이터를 $\mathbf{z}$ 쪽으로 스텝에 통과시키며 logdet을 누적하고, 식 (7)의 우변을 최대화한다. 합성에서는 사전분포에서 뽑은 $\mathbf{z}$를 역방향 함수에 거꾸로 통과시킨다. 역방향에서도 NN()은 순방향으로만 계산된다. 행렬 역산이 필요한 곳은 1×1 합성곱의 $\mathbf{W}^{-1}$뿐이다. multi-scale 구조의 squeeze·split 처리는 RealNVP를 따르며, 위 의사코드는 스텝 하나만 다룬다.

## CIFAR-10에서 Reverse·Shuffle·1×1 Conv를 바꾼 비교와 RealNVP 대비 bits/dim

모든 정량 실험에서 NN()은 합성곱 세 층이다. 두 은닉층은 ReLU 활성화를 쓰고 채널이 512개다. 첫 층과 마지막 층은 3×3이다. 가운데 층은 입력과 출력의 채널이 모두 많아서 1×1이다.

1×1 합성곱의 효과는 채널 치환 방식만 바꾸는 비교로 분리했다. 비교한 치환은 세 가지다.

- RealNVP식 채널 뒤집기(Reverse)
- 고정 무작위 치환(Shuffle)
- 가역 1×1 합성곱(1x1 Conv)

각 치환을 additive coupling, affine coupling과 각각 조합했다. 모든 모델은 $K=32$, $L=3$이고, 같은 데이터 의존 초기화를 적용했다. 데이터셋은 CIFAR-10이다. 학습 조건을 모두 고정하고, 평균 음의 로그우도(bits per dimension)를 세 개의 랜덤 시드로 평균해 비교했다.

그림 2에서 1×1 합성곱은 두 coupling 모두에서 더 낮은 음의 로그우도에 도달하고 더 빨리 수렴한다. affine coupling 모델도 additive coupling 모델보다 빨리 수렴한다. 1×1 합성곱 모델은 파라미터가 0.2% 많고, wallclock 시간이 약 7% 늘었다. 파라미터 차이가 이 정도이므로 이 비교의 개선을 모델 용량 증가로 설명하기는 어렵다고 해석할 수 있다.

![CIFAR-10에서 채널 치환 방식별 학습 곡선](/assets/img/posts/glow-generative-flow-with-invertible-1x1-convolu/figure3.png){: w="800" }
_그림 2. 원문 Figure 3. Reverse, Shuffle, 1x1 Conv의 epoch별 NLL(bits/dim). 세 시드의 평균과 표준편차, (a) additive, (b) affine coupling_

RealNVP와의 표준 벤치마크 비교는 성격이 다르다. RealNVP는 채널 치환 외에 공간 방향 coupling 등에서도 구조가 다르다. 그래서 저자들은 이 비교를 Glow 구조 전체가 RealNVP와 견줄 만한지 확인하는 용도로 쓴다. 전처리는 RealNVP를 따른다. ImageNet은 32×32와 64×64로 축소한 버전을 쓴다. LSUN은 96×96으로 축소한 뒤 64×64로 무작위 크롭한다.

표 2. 원문 Table 2, 각 모델의 최고 결과(bits per dimension, 낮을수록 좋음)

| Model | CIFAR-10 | ImageNet 32x32 | ImageNet 64x64 | LSUN (bedroom) | LSUN (tower) | LSUN (church outdoor) |
|---|---|---|---|---|---|---|
| RealNVP | 3.49 | 4.28 | 3.98 | 2.72 | 2.81 | 3.08 |
| Glow | 3.35 | 4.09 | 3.81 | 2.38 | 2.46 | 2.67 |

여섯 설정 모두에서 Glow의 값이 낮다. CIFAR-10에서는 3.49에서 3.35로 0.14 bits/dim, LSUN church outdoor에서는 3.08에서 2.67로 0.41 bits/dim 낮다. 이 표는 구조 전체를 비교한 결과이며, 1×1 합성곱 하나의 효과를 분리한 근거는 그림 2의 CIFAR-10 비교($K=32$, $L=3$)에 한정된다.

## CelebA-HQ 256×256의 온도 샘플링, 잠재공간 보간, 속성 방향 벡터

정성 실험에는 CelebA-HQ를 쓴다. CelebA에서 고해상도 이미지 30000장을 모은 데이터셋이다. 원래 검증 세트가 없어서 학습 27000장, 검증 3000장으로 나눴다. 앞과 같은 구조를 256×256 해상도에서 $K=32$, $L=6$으로 학습했다. 시각 품질을 높이려고 5-bit 이미지로 학습했으며, 그 대가로 색 충실도가 약간 떨어진다.

장치 메모리 제약 때문에 PU당 미니배치를 1로 두고 gradient checkpointing을 썼다. 서론에서 장점으로 든 상수 메모리 학습, 즉 가역성을 이용해 깊이와 무관하게 메모리를 일정하게 유지하는 방식은 이 실험에 쓰이지 않았다. 저자들은 이를 앞으로 활용할 수 있는 방향으로 적는다.

**온도 샘플링.** 저자들은 이전 우도 기반 생성모델과 마찬가지로, 온도를 낮춘 모델에서 샘플링하면 품질이 높아지는 경우가 많았다고 보고한다. 논문은 온도 $T$의 분포를 $p_{\boldsymbol\theta,T}(\mathbf{x})\propto(p_{\boldsymbol\theta}(\mathbf{x}))^{T^2}$로 적고, additive coupling에서는 $p_{\boldsymbol\theta}(\mathbf{z})$의 표준편차에 $T$를 곱하는 것으로 이를 구현할 수 있다고 설명한다. Section 6은 앞과 같은 구조를 쓴다고만 적으며, CelebA-HQ 모델이 additive와 affine 가운데 어느 coupling을 썼는지는 본문에서 따로 밝히지 않는다.

논문은 이 구현이 additive coupling에서만 성립하는 이유를 설명하지 않는다. 표 1에서 다음과 같이 해석할 수 있다. actnorm과 1×1 합성곱의 log-determinant는 파라미터만의 함수이고, additive coupling의 log-determinant는 0이다. 여기에 사전분포가 2절의 $\mathcal{N}(\mathbf{z};\mathbf{0},\mathbf{I})$이고 multi-scale 구조의 squeeze·split이 $\mathbf{x}$에 의존하는 log-determinant를 더하지 않는다고 전제하면, 식 (7)의 합 전체가 $\mathbf{x}$와 무관한 상수가 된다. 논문이 multi-scale 구조의 세부를 RealNVP에 맡기므로 이 전제는 본문에서 직접 확인되지 않는다.

이 전제 아래에서 표준편차를 $T$배 한 가우시안 $\mathcal{N}(\mathbf{z};\mathbf{0},T^2\mathbf{I})$의 로그밀도는 $-\lVert\mathbf{z}\rVert^2/(2T^2)$에 상수를 더한 값, 즉 원래 로그밀도의 $1/T^2$배에 상수를 더한 꼴이다. 야코비안 보정 항은 같은 상수로 남으므로 $\mathbf{x}$ 공간의 로그밀도도 $\log p_{\boldsymbol\theta}(\mathbf{x})$의 $1/T^2$배에 상수를 더한 꼴이 되고, $T<1$이면 원래 분포보다 날카로워진다. 이 유도에서 나오는 지수 $1/T^2$는 논문에 인쇄된 지수 $T^2$와 다르다. 인쇄된 식을 그대로 읽으면 $T<1$에서 분포가 오히려 평탄해지므로, 표준편차를 $T$배 하는 구현과 방향이 반대다. affine coupling에서는 $\mathtt{sum}(\log\mathbf{s})$가 $\mathtt{NN}(\mathbf{x}_b)$를 거쳐 $\mathbf{x}$에 의존하므로 보정 항이 상수로 남지 않고, 사전분포의 표준편차만 바꾸어서는 $\mathbf{x}$ 공간의 로그밀도가 이런 꼴이 되지 않는다.

온도에 따른 품질과 다양성의 변화는 부록 Figure 8에 있다. 저자들에 따르면 가장 높은 온도에서는 이미지에 노이즈가 많고, 그 원인이 데이터 분포의 엔트로피를 과대추정한 데 있을 수 있다고 추정한다. 다양성과 품질의 절충점으로는 $T=0.7$을 골랐다.

![온도 0.7로 뽑은 무작위 샘플](/assets/img/posts/glow-generative-flow-with-invertible-1x1-convolu/figure4.jpg){: w="800" }
_그림 3. 원문 Figure 4. CelebA-HQ 256×256 모델에서 온도 0.7로 뽑은 무작위 샘플_

저자들은 Related Work에서 자기회귀 모델과 합성 속도를 대비한다. 가장 큰 모델로 256×256 이미지를 샘플링하는 데 당시 하드웨어에서 1초가 걸리지 않는다는 것이다. 배치 크기 1 기준으로 NVIDIA GTX 1080 Ti 한 장에서 약 130ms, NVIDIA Tesla K80에서 약 550ms다.

**보간.** 두 실제 이미지를 $\mathbf{f}$로 인코딩하고, 두 잠재 벡터 사이를 선형 보간한 뒤 이미지로 복원한다. 저자들은 그림 4를 근거로 생성 분포의 이미지 다양체가 매끄럽고, 중간 샘플 거의 모두가 사실적인 얼굴로 보인다고 해석한다. 정확한 인코더가 있다는 흐름 모델의 장점이 이 실험에 쓰인다.

![실제 이미지 사이의 잠재공간 선형 보간](/assets/img/posts/glow-generative-flow-with-invertible-1x1-convolu/figure5.jpg){: w="800" }
_그림 4. 원문 Figure 5. 두 실제 얼굴 이미지의 잠재 벡터 사이를 선형 보간해 복원한 결과_

**속성 조작.** CelebA의 각 이미지에는 웃음, 금발, 젊음 같은 속성마다 유무를 나타내는 이진 레이블이 있다. 그래서 속성마다 30000개의 레이블이 생긴다. 속성이 있는 이미지들의 평균 잠재 벡터를 $\mathbf{z}_{pos}$, 없는 이미지들의 평균을 $\mathbf{z}_{neg}$로 구한다. 그 차이 $\mathbf{z}_{pos}-\mathbf{z}_{neg}$가 조작 방향이다. 레이블은 학습이 끝난 뒤에만 쓰이고, 학습 중에는 쓰이지 않는다. 그래서 필요한 지도 정보가 적고, 새 속성에도 같은 절차를 반복할 수 있다. 조작 결과 그림은 부록 Figure 6에 있다.

## 분리 비교가 없는 actnorm·0 초기화와 이미지 데이터에 한정된 검증

Section 5의 치환 비교에서는 모든 모델에 데이터 의존 초기화를 공통으로 적용했다. 그래서 이 비교로는 actnorm이 배치 정규화에 비해 얼마나 기여하는지 분리할 수 없다. coupling 층의 0 초기화도 매우 깊은 네트워크 학습에 도움이 되었다는 관찰로만 서술되며, 본문에 정량 비교는 없다. 본문 실험에서 효과가 분리된 설계 선택은 두 가지다. 하나는 채널 치환 방식이고, 다른 하나는 같은 비교에서 함께 나뉜 additive·affine coupling의 차이다.

Section 6의 평가는 샘플, 보간, 속성 조작 그림에 근거한다. 저자들은 샘플 품질이 높다고 평가하는데, 비교 범위는 비자기회귀 우도 기반 모델이다. 온도 0.7 역시 품질과 다양성의 절충점으로 고른 값이다. 정량 실험의 우도 개선은 bits/dim으로, 정성 실험의 샘플 품질은 그림으로 제시되므로 두 주장은 서로 다른 근거 위에 서 있다.

논문의 실험은 모두 자연 이미지 데이터셋이다. 서론은 생성모델 일반의 응용으로 음성 합성과 텍스트 분석을 들지만, Glow의 구성요소가 다른 모달리티에서도 같은 이득을 주는지는 본문 실험의 범위 밖이다. 속성 조작 방향도 CelebA에 이진 속성 레이블이 있다는 전제에서 계산된다.
