---
title: "LARP: Tokenizing Videos with a Learned Autoregressive Generative Prior"
seo_title: "LARP 논문 리뷰: 자기회귀 생성에 맞춘 비디오 토크나이저"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/larp-tokenizing-videos-with-a-learned-autoregres/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-generation, video-tokenizer, autoregressive, vector-quantization]
description: "학습되는 holistic query로 패치와 무관한 이산 토큰을 만들고, 학습 중에만 쓰는 경량 AR prior로 잠재 공간을 AR 생성에 맞추는 비디오 토크나이저 LARP를 정리한다. UCF-101 gFVD 57의 비교 조건과 ablation에서 드러난 재구성 지표와 생성 지표의 분리를 함께 본다."
related: [neural-discrete-representation-learning, vqgan, magvit-masked-generative-video-transformer, language-model-beats-diffusion-tokenizer-is-key, image-is-worth-32-tokens-for-reconstruction-and, autoregressive-model-beats-diffusion-llama-for-s]
paper:
  authors: "Hanyu Wang, Saksham Suri, Yixuan Ren, Hao Chen, Abhinav Shrivastava"
  venue: "ICLR 2025"
  presentation: "Oral"
  institutions: ["University of Maryland"]
  url: "https://hywang66.github.io/larp/"
---

LARP는 AR(autoregressive) 생성 모델이 영상을 다음 토큰 예측으로 다룰 수 있도록 영상을 이산 토큰으로 바꾸는 비디오 토크나이저(tokenizer)다. 패치마다 토큰을 하나씩 대응시키지 않고, 학습되는 holistic query 집합이 영상 전체에서 정보를 모아 토큰을 만든다. 학습 중에만 붙는 21.7M 파라미터의 AR prior 모델은 그 토큰 시퀀스를 다음 토큰 예측으로 모델링하면서 토크나이저에 기울기를 돌려준다. 재구성 품질과 함께 AR 모델이 예측하기 좋은 잠재 공간을 학습 목표에 넣는 구성이며, 더 오래 학습한 토크나이저(LARP-L-Long)와 632M 생성기 조합으로 UCF-101 class-conditional 생성에서 FVD 57을 보고한다.

## 래스터 순서로 펴는 패치 토큰과 재구성–생성 격차

기존 비디오 토크나이저는 encoder $\mathcal{E}$, quantizer $\mathcal{Q}$, decoder $\mathcal{D}$로 이루어진다. 입력 영상 $\mathbf{V}\in\mathbb{R}^{T\times H\times W\times 3}$를 다음처럼 처리한다.

$$
\mathbf{Z} = \mathcal{E}(\mathbf{V}), \quad \mathbf{X} = \mathcal{Q}(\mathbf{Z}), \quad \hat{\mathbf{V}} = \mathcal{D}(\mathbf{X}) \tag{1}
$$

여기서 $\mathbf{Z}\in\mathbb{R}^{\frac{T}{f_T}\times\frac{H}{f_H}\times\frac{W}{f_W}\times d}$는 시간·높이·너비 축을 각각 $f_T, f_H, f_W$배 줄인 $d$차원 feature map이고, $\mathbf{X}\in\mathbb{N}^{T'\times H'\times W'}$는 양자화된 이산 토큰이다. 논문은 이 구조를 패치 단위(patchwise) 토큰화라고 부른다. 구현이 CNN이든 transformer든 축별 다운샘플링 배율이 고정되어 있고, 위치 $(i,j,k)$의 latent $\mathbf{Z}_{i,j,k,:}\in\mathbb{R}^d$가 같은 시공간 위치의 입력 패치에서 직접 나온다는 점을 논문은 이 방식들의 공통 성질로 꼽는다.

이 고정 대응에서 문제가 생긴다. 첫째, 토큰이 국소 패치 특징에 묶여 영상 전체의 전역적·의미적 정보를 담기 어렵다. 둘째, AR 모델은 1차원 시퀀스를 요구하므로 3차원 격자의 토큰을 어떤 순서로 펼칠지 정해야 한다. AR 모델은 길이 $n$의 이산 시퀀스 $\boldsymbol{x}=(x_1,\dots,x_n)$를 아래처럼 조건부 확률의 곱으로 분해한다.

$$
p_{\theta}(\boldsymbol{x}) = \prod_{i=1}^{n} p_{\theta}(x_i \mid x_1, \dots, x_{i-1}, \theta) \tag{2}
$$

학습은 이 분포의 NLL(negative log-likelihood) 최소화로 하고, 추론 때는 앞서 생성한 토큰을 조건으로 다음 토큰을 하나씩 샘플링한다. 식 (2)는 데이터가 이산적이고 순서가 있기만 하면 적용된다. 그러나 패치 토큰을 시퀀스로 펴는 방식이 AR 생성 품질에 결정적이라는 점은 Esser et al. (2021)이 보였다. 대부분의 연구는 단순하다는 이유로 래스터 스캔(raster scan) 순서를 쓰지만, 그 순서가 최적인지, 어떤 순서가 좋은지에 대한 기준은 없다는 것이 논문의 문제 제기다.

세 번째 문제는 재구성과 생성의 관계다. 토크나이저의 재구성 충실도는 AR 생성 충실도의 상한이다. 하지만 둘 사이의 격차를 무엇이 정하는지는 분명하지 않고, 재구성 품질을 높였더니 생성 품질이 오히려 나빠진 사례도 보고되어 왔다(Zhang et al., 2023; Yu et al., 2024). 논문은 이를 재구성 위주로 설계된 토크나이저의 한계로 본다. 잠재 공간의 성질을 개선하려는 시도는 이미지 토크나이저에서 일부 있었지만(Gu et al., 2024; Zhang et al., 2023) 비디오 토크나이저에서는 거의 다뤄지지 않았다고 정리한다.

논문이 정리한 계보에서 비교 대상 토크나이저는 모두 패치 단위다. [VQ-VAE](/posts/neural-discrete-representation-learning/)는 벡터 양자화로 이미지를 이산 토큰으로 만들었다. [VQGAN](/posts/vqgan/)은 GAN 손실로 압축률과 지각적 재구성 품질을 높였고, ViT-VQGAN은 여기에 ViT 구조를 도입했다. 비디오 쪽에는 3D CNN으로 VQGAN을 확장한 계열(TATS, [MAGVIT](/posts/magvit-masked-generative-video-transformer/) 등)과 temporal-causal ViT를 쓰는 C-ViViT가 있다. 또 lookup-free quantization으로 코드북을 크게 늘린 [MAGVIT-v2](/posts/language-model-beats-diffusion-tokenizer-is-key/)와, 이미지·비디오를 같은 가중치로 토큰화하는 OmniTokenizer가 있다. 동시기 연구인 [Yu et al. (2024)](/posts/image-is-worth-32-tokens-for-reconstruction-and/)는 이미지를 적은 수의 토큰으로 압축하지만, 논문의 정리에 따르면 토큰의 펼침 순서를 정의하지 않고 하류 생성 성능을 위한 prior나 정규화도 두지 않는다. LARP는 패치와 토큰의 고정 대응, 그리고 생성에 맞춘 잠재 공간이라는 두 문제를 함께 다룬다.

## 학습되는 holistic query가 패치와 토큰의 대응을 끊는 방식

LARP는 ViT 방식으로 영상을 시공간 패치로 나누고, 각 패치를 선형 사상해 transformer 입력으로 만든다.

$$
\mathbf{P} = \mathcal{P}(\mathbf{V}), \quad \boldsymbol{E} = \mathrm{flatten}(\mathbf{P}) \tag{3}
$$

$\mathbf{P}\in\mathbb{R}^{\frac{T}{f_T}\times\frac{H}{f_H}\times\frac{W}{f_W}\times d}$는 $d$차원으로 사상된 패치이고, $\boldsymbol{E}\in\mathbb{R}^{m\times d}$는 이를 펼친 패치 임베딩이다. 패치 수는 $m=\frac{T}{f_T}\times\frac{H}{f_H}\times\frac{W}{f_W}$이다. 실험에서는 $f_T=4$, $f_H=8$, $f_W=8$로 두므로 16×128×128 클립이 4×16×16 = 1024개 패치가 된다. 이 패치 임베딩은 여전히 국소적이어서, 그대로 양자화하면 패치 단위 토큰화와 다르지 않다.

LARP는 Carion et al. (2020)과 BLIP-2(Li et al., 2023)처럼 학습되는 query로 정보를 모은다. 다만 Carion et al.의 encoder-decoder 구조 대신 transformer encoder 하나를 쓰고, query와 패치를 한 시퀀스로 이어 붙여 넣는 in-context conditioning으로 둘 사이의 정보를 섞는다. 여기서 transformer encoder는 Dosovitskiy (2020)가 정의한 병렬 구조를 가리킨다. $n$개의 holistic query $\boldsymbol{Q}_L\in\mathbb{R}^{n\times d}$를 토큰 축으로 $\boldsymbol{E}$와 이으면 길이 $n+m$의 시퀀스가 되고, 이를 다음처럼 처리한다.

$$
\boldsymbol{Z} = \mathcal{E}(\boldsymbol{Q}_L \parallel \boldsymbol{E}), \quad \boldsymbol{x} = \mathcal{Q}(\boldsymbol{Z}_{1:n,:}) \tag{4}
$$

양자화되는 것은 query 위치의 출력 $\boldsymbol{Z}_{1:n,:}$뿐이며, 그 결과가 토큰 $\boldsymbol{x}=(x_1,\dots,x_n)$이다. 패치 위치의 출력은 쓰지 않는다. 어떤 토큰도 특정 패치의 출력이 아니므로, 논문의 표현대로 각 토큰은 어느 패치든 대표할 기회를 똑같이 갖는다.

decoder도 transformer encoder로 구현한다. 이번에는 $m$개의 학습되는 patch query $\boldsymbol{Q}_P\in\mathbb{R}^{m\times d}$가 토큰으로부터 영상을 읽어 낸다.

$$
\hat{\boldsymbol{Z}} = \mathcal{Q}^{-1}(\boldsymbol{x}), \quad \hat{V} = \mathrm{reshape}(\mathcal{D}(\boldsymbol{Q}_P \parallel \hat{\boldsymbol{Z}})_{1:m,:}) \tag{5}
$$

$\mathcal{Q}^{-1}$은 토큰을 연속 임베딩 $\hat{\boldsymbol{Z}}\in\mathbb{R}^{n\times d}$로 되돌리는 역양자화다. decoder는 길이 $m+n$의 시퀀스를 처리하고, 출력의 앞 $m$개 벡터를 reshape해 $\hat{V}\in\mathbb{R}^{T\times H\times W\times 3}$를 만든다. 위치 정보는 따로 두 곳에 준다. encoder는 각 비디오 패치에 고정 3D sin-cos 위치 인코딩을 적용하고, decoder는 각 holistic token에 고정 1D sin-cos 위치 인코딩을 더한다. 두 query 집합은 위치마다 별도로 학습되는 파라미터이므로 추가 위치 인코딩을 쓰지 않는다.

| 기호 | 크기 | 역할 |
|---|---|---|
| $\boldsymbol{E}$ | $m\times d$ | 국소 패치 임베딩, 실험에서 $m=1024$ |
| $\boldsymbol{Q}_L$ | $n\times d$ | holistic query (학습 파라미터) |
| $\boldsymbol{Z}_{1:n,:}$ | $n\times d$ | query 위치의 encoder 출력, 양자화 대상 |
| $\boldsymbol{x}$ | 길이 $n$의 인덱스 시퀀스 | 이산 토큰 |
| $\hat{\boldsymbol{Z}}$ | $n\times d$ | 역양자화된 임베딩 |
| $\boldsymbol{Q}_P$ | $m\times d$ | patch query (학습 파라미터) |

이 설계에서 토큰 수 $n$은 패치 수 $m$과 분리되므로, 토큰 수로 재구성 품질과 시퀀스 길이 사이의 균형을 고를 수 있다. 다만 $\boldsymbol{Q}_L$ 자체가 $n\times d$ 학습 파라미터이므로 $n$은 학습 전에 정하는 설계 변수다. 논문의 256·512 토큰 설정인 LARP-B(256)와 LARP-B(512)도 각각 따로 학습한 모델이다. 주 실험의 $n=1024$는 패치 수 $m=1024$와 같다. 따라서 Table 1의 주 결과는 시퀀스를 패치 수보다 짧게 줄인 설정에서 나온 것이 아니다.

이렇게 얻은 $\boldsymbol{x}$에는 아직 순서가 없다. query 집합은 본래 순서가 없는 집합이고 transformer encoder는 모든 위치를 병렬로 처리한다. 그래서 인덱스 순서를 따라 앞 토큰이 뒤 토큰을 예측하게 만드는 장치가 encoder 안에는 없다. 논문은 이 때문에 $\boldsymbol{x}$가 곧바로 AR 모델링에 적합하지 않다고 보고, 이 문제를 3.3절의 AR prior로 다룬다.

![패치 단위 토크나이저와 holistic query 기반 LARP 토크나이저, AR prior의 구조 비교](/assets/img/posts/larp-tokenizing-videos-with-a-learned-autoregres/figure2.png){: w="700" }
_그림 1. 논문 Figure 2. (a) 패치마다 토큰이 대응하는 기존 구조. (b) 왼쪽은 holistic query로 토큰을 모으는 LARP, 오른쪽은 다음 holistic token을 예측하는 AR prior다. prior는 반복마다 두 번 순전파되며 빨간 화살표가 1회차, 보라색 화살표가 2회차다._

## 코사인 유사도 softmax에서 코드를 샘플링하는 SVQ

표준 벡터 양자화(VQ)는 입력 벡터와 가장 가까운 코드를 $\arg\min$으로 고르는 결정적 연산이다. 논문은 이 결정성 때문에 토크나이저가 코드 사이의 상관관계를 탐색하지 못하고, 그 결과 의미적으로 덜 풍부한 코드가 만들어진다고 본다. 그래서 quantizer $\mathcal{Q}$를 확률적 벡터 양자화(stochastic vector quantization, SVQ)로 구현한다. 코드북 $\boldsymbol{C}\in\mathbb{R}^{c\times d'}$와 손실 $\mathcal{L}_{\mathrm{SVQ}}$는 VQ와 같다. $\mathcal{L}_{\mathrm{SVQ}}$는 VQ-VAE에서 정의한 commitment 손실과 codebook 손실의 가중합이다. 두 방식이 다른 곳은 코드를 고르는 단계 하나다. 입력 벡터 $\boldsymbol{v}\in\mathbb{R}^{d'}$에 대해 먼저 다음을 계산한다.

$$
\boldsymbol{s} = \frac{\boldsymbol{v} \cdot \boldsymbol{C}_i}{\|\boldsymbol{v}\|\|\boldsymbol{C}_i\|}, \quad \boldsymbol{p} = \mathrm{softmax}(\boldsymbol{s}) \tag{6}
$$

$i$는 코드 인덱스이고, $\boldsymbol{s}$는 $c$개 코드 각각과의 코사인 유사도를 모은 벡터다. SVQ는 이 유사도를 logit으로 보고 softmax로 얻은 $\boldsymbol{p}$를 다항(multinomial) 분포의 확률로 써서 인덱스 $x$ 하나를 샘플링한다. 원문은 이 분포를 식 (7)에서 지시함수를 쓴 곱 형태로 적는데, 한 번만 뽑으므로 다음 categorical 분포와 같다.

$$
P(x=j) = p_j, \qquad j\in\{1,\dots,c\}
$$

역양자화는 VQ와 같은 인덱스 조회 $\hat{\boldsymbol{v}}=\mathcal{Q}^{-1}(x)=\boldsymbol{C}_x$다. 샘플링은 미분할 수 없으므로 straight-through estimator로 기울기를 통과시킨다. 코사인 유사도는 벡터 노름의 영향을 받지 않는 대신 값의 범위가 제한된다. 그래서 확률이 한 코드에 얼마나 몰리는지는 softmax 온도에 크게 좌우된다고 볼 수 있다. 실험에서는 식 (6)의 softmax에 온도 0.03을 적용한다.

코드북은 크기 $c=8192$, 차원 $d'=8$의 factorized codebook이며 Yu et al. (2021)의 권고를 따른다. 식 (4)·(5)의 transformer latent는 $d$차원, 코드 벡터는 $d'$차원으로 기호가 구분되어 있으므로, $d$와 $d'$가 다르면 $\boldsymbol{Z}_{1:n,:}$에서 $\boldsymbol{v}$로, $\boldsymbol{C}_x$에서 $\hat{\boldsymbol{Z}}$로 가는 차원 변환이 필요하다. 3.2절과 부록 A.1은 이 변환을 따로 기술하지 않고, 4.1절이 Yu et al. (2021)의 factorized codebook 권고를 따른다고 밝힐 뿐이다. 재현할 때 확인해야 하는 지점이다.

재구성 학습 손실 $\mathcal{L}_{\mathrm{rec}}$는 Esser et al. (2021), Ge et al. (2022), Yu et al. (2023a)를 따라 L1 재구성 손실, LPIPS 지각 손실, GAN 손실, $\mathcal{L}_{\mathrm{SVQ}}$로 구성된다. 부록 A.1의 가중치는 L1과 LPIPS가 각각 1.0, GAN 0.3이다. SVQ 쪽은 양자화 손실 총 가중치 0.1, commitment 손실 가중치 0.25, codebook 손실 가중치 1.0이다. 판별기(discriminator)는 토크나이저와 같은 patchify 설정을 쓰는 ViT 기반 모델이다. 토크나이저가 다섯 번 갱신될 때 한 번 갱신되고, 학습률은 토크나이저 학습률의 30%이며, 판별기 학습을 안정화하기 위해 LeCam 정규화를 적용한다.

## 이산 토큰 위에서 기울기를 흘리는 연속 AR prior

LARP의 두 번째 구성 요소는 잠재 공간을 AR 생성에 맞는 구조로 밀어 주는 경량 AR transformer, 즉 prior 모델이다. 이 prior를 설계할 때 걸림돌은 두 가지다. 먼저, 이산 토큰 시퀀스에 표준 AR 모델을 그대로 붙이면 기울기가 LARP encoder까지 역전파되지 않는다. 또한 학습이 끝난 토크나이저의 잠재 공간은 고정되어 있지만, 학습 중인 LARP의 잠재 공간은 계속 변한다. 이 변화가 AR 모델링을 불안정하게 만들고, encoder로 돌려주는 신호의 질도 떨어뜨릴 수 있다. 논문은 표준 AR transformer의 입력층과 출력층을 바꾼 연속(continuous) AR transformer로 두 문제를 다룬다.

표준 AR transformer의 입력층은 임베딩 조회(embedding look-up)다. LARP의 prior는 이를 역양자화된 latent $\hat{\boldsymbol{Z}}$를 받는 선형 사상으로 바꾼다. $\hat{\boldsymbol{Z}}$는 straight-through estimator를 통해 encoder 출력과 이어져 있으므로, prior의 손실이 이 경로를 따라 encoder까지 전달된다.

표준 출력층은 다음 토큰의 logit을 직접 낸다. 이 방식은 기울기를 막지는 않지만 코드북 벡터의 실제 값을 알지 못하므로, 계속 변하는 잠재 공간에는 맞지 않는다는 것이 논문의 판단이다. 출력층 가중치가 코드북과 별개의 파라미터로 학습되기 때문에, 코드북이 움직여도 그 변화가 출력층에 직접 반영되지 않는다는 뜻으로 해석할 수 있다. LARP의 출력층은 SVQ 방식을 따른다. 먼저 다음 토큰의 임베딩 추정값 $\bar{\boldsymbol{v}}\in\mathbb{R}^{d'}$를 낸다. 이를 식 (6)처럼 코드북 전체와 코사인 유사도로 비교하고 softmax로 확률을 만든 뒤, 입력 토큰을 정답으로 NLL 손실을 계산한다. 다음 토큰이 필요할 때는 SVQ와 같은 방식으로 이 확률의 categorical 분포에서 샘플링한다. 비교 대상이 현재의 코드북 $\boldsymbol{C}$ 자체이므로, 코드북이 학습 중에 움직여도 prior는 같은 좌표계에서 예측한다.

학습 중에 변하는 코드북은 노출 편향(exposure bias)과 비슷한 문제도 만든다. 노출 편향은 AR 모델이 학습 때는 정답 토큰을, 추론 때는 자기 예측을 입력으로 받아 생기는 불일치다. prior는 추론에 쓰이지 않지만, 코드북이 바뀌면 같은 토큰의 의미도 바뀐다. 그러면 입력 시퀀스가 prior가 학습한 표현과 어긋날 수 있다. 논문은 이를 scheduled sampling으로 완화한다. 반복마다 prior를 두 번 순전파한다. 1회차의 예측 시퀀스를 원래 입력 시퀀스와 토큰 단위로 무작위로 섞어 2회차 입력으로 쓰고, 두 회차의 NLL을 평균한다. 혼합 비율(mixing rate)은 0에서 시작해 전체 학습 스텝의 30% 지점에서 최고값 0.5에 이르도록 선형으로 증가한다. 2회차의 정답이 원래 토큰인지 혼합된 입력인지는 본문에 명시되어 있지 않으므로 구현할 때 정해야 한다.

prior와 토크나이저는 end-to-end로 함께 학습된다.

$$
\mathcal{L} = \mathcal{L}_{\mathrm{rec}} + \alpha \mathcal{L}_{\mathrm{prior}} \tag{8}
$$

실험의 $\alpha$는 0.06이다. 식 (8)에서 prior의 파라미터는 $\mathcal{L}_{\mathrm{prior}}$에만 등장하므로, prior 파라미터가 받는 기울기는 $\alpha\nabla\mathcal{L}_{\mathrm{prior}}$로 축소된다. 논문은 $\alpha$가 작다는 이유로 prior 파라미터에 더 높은 학습률을 준다(배수 50). 토크나이저 파라미터는 $\mathcal{L}_{\mathrm{rec}}$의 기울기와 $\alpha$로 줄어든 prior 기울기를 함께 받는다. prior는 소형 GPT-2를 고친 21.7M 파라미터 모델이고, 추론 시점에는 버려지므로 토크나이저의 추론 속도와 메모리에는 영향이 없다. 학습 쪽에서는 반복마다 prior의 순전파 두 번과 그에 대한 역전파가 추가된다. 논문은 이 추가 학습 비용을 수치로 보고하지 않는다.

식 (8)의 구조로 보면 $\mathcal{L}_{\mathrm{prior}}$는 인덱스 $1,\dots,n$ 순서로 앞 토큰들이 다음 토큰을 잘 예측할수록 작아지는 정규화항으로 읽을 수 있다. 예측하기 쉬운 시퀀스는 담은 정보가 적어도 이 항이 낮다. 따라서 영상 정보를 토큰에 담도록 강제하는 것은 $\mathcal{L}_{\mathrm{rec}}$이고, $\alpha$가 두 항의 균형을 정한다. 뒤의 ablation에서 prior를 넣으면 재구성 지표가 나빠지는 결과도 이 균형과 양립한다. 논문은 holistic 토큰화와 prior 공동 학습이 AR 생성용 토큰 순서를 자동으로 결정한다고 쓰고, 결론에서는 최적의 토큰 순서를 정의한다고까지 표현한다. 식 (4)와 prior 구성에서 직접 확인되는 것은 prior가 query 인덱스 순서대로 시퀀스를 읽는다는 점이다. 패치에 묶이지 않은 encoder가 이 순서에 맞춰 각 인덱스에 담을 정보를 배치하도록 학습된다는 것은 그 구조에 대한 해석이며, 이 인덱스 순서를 다른 순서와 비교한 실험은 Table 2와 부록 B에 없다.

토크나이저 한 학습 반복을 3.2~3.3절의 기술 순서대로 옮기면 아래와 같다.

```python
# LARP 토크나이저 한 학습 반복 (의사코드)
# V: (T, H, W, 3) 영상 클립, 실험 설정은 16x128x128

E = flatten(patchify(V))                  # (m, d), 실험에서 m = 1024
Z = encoder(concat(Q_L, E))               # Q_L: (n, d)
x = svq(Z[:n])                            # 길이 n 인덱스, 식 (6)의 softmax 확률에서 샘플, straight-through
Z_hat = dequantize(x)                     # (n, d), 코드 조회 C[x] 기반
V_hat = reshape(decoder(concat(Q_P, Z_hat))[:m])   # Q_P: (m, d)

# 판별기는 토크나이저 5회 갱신마다 1회 갱신
L_rec = 1.0*L1(V, V_hat) + 1.0*LPIPS(V, V_hat) + 0.3*L_gan(V_hat) + 0.1*L_svq

# AR prior: 입력은 Z_hat의 선형 사상, 각 위치에서 다음 토큰 임베딩 v_bar (d') 추정
v_bar_1 = prior(Z_hat)
nll_1, x_pred = svq_head(v_bar_1, codebook, target=x)   # 코사인 유사도 softmax + NLL, 같은 categorical 분포에서 x_pred 샘플
x_mix = token_mix(x, x_pred, rate=mix_rate(step))       # 0 -> 0.5, 전체 스텝의 30%까지 선형 증가
v_bar_2 = prior(dequantize(x_mix))
nll_2, _ = svq_head(v_bar_2, codebook, target=x)        # 2회차 정답을 원래 토큰으로 둔 것은 구현 선택(논문 미명시)
L_prior = (nll_1 + nll_2) / 2

L = L_rec + 0.06 * L_prior   # prior 파라미터 학습률은 토크나이저의 50배
```

부록 B.1은 LARP-B(256), LARP-B(512), LARP-B, LARP-L, LARP-L-Long의 학습 손실 곡선(논문 Figure 7)이 모두 매끄럽게 감소해 학습 끝에서 수렴한다고 보고한다. 여러 손실을 함께 쓰지만 보고된 설정들에서는 학습이 안정적이었다는 근거로 제시된 것이다. LARP-L-Long 곡선 초반의 기울기 변화는 처음 8 epoch 동안 적용한 선형 warm-up 학습률 스케줄 때문이라고 설명된다.

## Llama형 생성기와 5프레임 조건을 16프레임으로 채우는 프레임 예측

실험은 Kinetics-600(K600)과 UCF-101에서 16프레임, 128×128 해상도 클립으로 학습하고 평가한다. 재구성과 생성 모두 FVD(Fréchet Video Distance)를 주 지표로 쓰며, 재구성 FVD는 rFVD, 생성 FVD는 gFVD로 표기한다. 생성 단계의 모델은 Llama 형태의 transformer다(Touvron et al., 2023a;b; [Sun et al., 2024](/posts/autoregressive-model-beats-diffusion-llama-for-s/)). UCF-101 class-conditional 생성에는 클래스 토큰 `[cls]` 하나를, K600 프레임 예측에는 구분 토큰 `[sep]` 하나를 쓴다.

| 구성 요소 | 데이터·학습 일정 | 최적화 | 기타 |
|---|---|---|---|
| LARP 토크나이저 | 대부분의 실험에서 UCF-101과 K600을 합친 데이터, 75 epoch, batch 64, 약 500k step, 좌우 반전 증강 | Adam, lr 1e-4, β1=0.9, β2=0.95, warm-up cosine | LARP-L-Long은 150 epoch, batch 128 |
| AR prior | 토크나이저와 공동 학습 | 학습률 배수 50, α=0.06 | 소형 GPT-2 기반 21.7M, 추론 시 제거 |
| AR 생성기(기본) | UCF-101 train split, 1000 epoch, batch 32 | AdamW, lr 6e-4, β1=0.9, β2=0.95, weight decay 0.05, warm-up cosine | 학습되는 절대 위치 인코딩, token·residual·feedforward dropout 0.1 |

생성기를 학습할 때는 LARP의 SVQ를 결정적으로 둔다. 논문은 이 설정이 더 정확한 잠재 표현을 준다고 설명한다. 토크나이저는 확률적 코드 선택으로 학습되지만, 생성기가 학습하는 토큰 시퀀스는 같은 영상에 대해 하나로 고정된다는 뜻이다. 생성할 때는 CFG(classifier-free guidance) 스케일 1.25를 쓰고 top-k·top-p 샘플링은 쓰지 않는다.

생성기 크기는 재현할 때 혼동하기 쉽다. 부록 A.2는 기본 AR 생성기가 "Table 1에 명시된 대로" 632M 파라미터이며 1000 epoch, batch 32로 학습된다고 쓴다. Table 1 마지막 행의 모델은 같은 632M이지만 3000 epoch, batch 64로 학습했다고 따로 적는다. 그런데 Table 1의 LARP-L 행과 첫 번째 LARP-L-Long 행은 생성기 크기를 343M으로 표기한다. 343M 생성기의 학습 일정, 그리고 4.2절 토큰 수 실험의 "기본 AR 모델"과 Table 2의 생성기가 어느 쪽인지는 논문 기술만으로 확정되지 않는다. K600 프레임 예측용 생성기의 학습 데이터와 일정도 부록 A.2에는 UCF-101 기준으로만 기술되어 있다.

K600 프레임 예측은 16프레임 클립의 앞 5프레임을 주고 뒤 11프레임을 예측하는 과제다. holistic 토큰은 특정 프레임에 대응하지 않으므로, 앞 5프레임에 해당하는 토큰만 잘라 조건으로 줄 수 없다. 부록 A.2의 조건 구성 절차는 이 구조와 맞물린다. 정답 영상의 앞 5프레임 뒤에 5번째 프레임을 11번 반복해 붙여 16프레임 조건 영상을 만든다. 이 영상을 LARP로 토큰화해 조건 holistic token을 얻고, AR 모델은 이 조건 토큰을 받아 전체 16프레임 영상의 holistic token을 예측한다.

## UCF-101 class-conditional gFVD 57과 비교표의 조건

논문 Table 1은 생성 모델 계열별로 결과를 나눈다. 아래 표는 그 값을 옮긴 것이다. 토크나이저 파라미터는 LARP-L 173M, OmniTokenizer 82.2M, MAGVIT-MLM·MAGVIT-AR 158M, TATS 32M으로 표기되어 있고, MAGVIT-v2 두 행에는 토크나이저 파라미터 수가 보고되어 있지 않다.

| 계열 | 방법 | 생성기 #Params | #Tokens | rFVD↓ | gFVD↓ (K600) | gFVD↓ (UCF) |
|---|---|---|---|---|---|---|
| Diffusion, 연속 토크나이저 | VideoFusion | 2B | - | - | - | 173 |
| Diffusion, 연속 토크나이저 | HPDM | 725M | - | - | - | 66 |
| MLM, 이산 토크나이저 | MAGVIT-MLM | 306M | 1024 | 25 | 9.9 | 76 |
| MLM, 이산 토크나이저 | MAGVIT-v2-MLM | 307M | 1280 | 8.6 | 4.3 | 58 |
| AR, 이산 토크나이저 | CogVideo | 9.4B | 2065 | - | 109.2 | 626 |
| AR, 이산 토크나이저 | TATS | 321M | 1024 | 162 | - | 332 |
| AR, 이산 토크나이저 | MAGVIT-AR | 306M | 1024 | 25 | - | 265 |
| AR, 이산 토크나이저 | MAGVIT-v2-AR | 840M | 1280 | 8.6 | - | 109 |
| AR, 이산 토크나이저 | OmniTokenizer | 650M | 1280 | 42 | 32.9 | 191 |
| AR, 이산 토크나이저 | LARP-L | 343M | 1024 | 24 | 6.2 | 107 |
| AR, 이산 토크나이저 | LARP-L-Long | 343M | 1024 | 20 | 6.2 | 102 |
| AR, 이산 토크나이저 | LARP-L-Long | 632M | 1024 | 20 | 5.1 | 57 |

UCF-101에서 가장 낮은 gFVD는 632M 생성기를 쓴 LARP-L-Long의 57이다. 그다음은 MLM 계열인 MAGVIT-v2-MLM의 58과 diffusion 계열인 HPDM의 66이다. 논문은 이를 근거로, MAGVIT-v2 같은 비공개(closed-source) 모델까지 포함해 발표된 비디오 생성 모델 가운데 UCF-101 최고 성능이라고 주장한다. 이 57은 생성기 크기와 학습 일정이 다른 행에서 나온 값이라는 점을 함께 읽어야 한다.

AR 계열 안에서는 MAGVIT-v2-AR과 343M 생성기를 쓴 LARP의 대비가 눈에 띈다. MAGVIT-v2-AR은 840M 생성기와 1280개 토큰으로 UCF gFVD 109를 기록하고, LARP-L은 343M 생성기와 1024개 토큰으로 107, LARP-L-Long은 102를 기록한다. 생성기 파라미터와 토큰 수가 모두 더 작은 쪽이 비슷하거나 더 낮은 gFVD를 낸 것이다. 반면 rFVD는 MAGVIT-v2가 8.6으로 LARP의 24·20보다 낮다. 재구성 지표에서 크게 앞서는 토크나이저가 AR 생성 지표에서는 앞서지 못한다는 점에서, 논문이 문제로 제기한 재구성–생성 격차가 이 표에서 확인된다. 다만 MAGVIT-AR과 MAGVIT-v2-AR의 점수는 MAGVIT-v2 논문의 부록에서 가져온 값이어서, LARP와 같은 조건에서 다시 실행해 얻은 비교는 아니다.

K600 프레임 예측에서 LARP는 343M 생성기로 6.2, 632M 생성기로 5.1을 기록한다. 같은 표에서 K600 값이 있는 AR 방법은 CogVideo(109.2)와 OmniTokenizer(32.9)뿐이고, TATS·MAGVIT-AR·MAGVIT-v2-AR의 K600 칸은 '-'로 표기되어 있다. 따라서 K600에서 모든 AR 방법을 앞선다는 서술은 이 두 방법과 비교한 결과다. MLM 계열의 MAGVIT-v2-MLM은 4.3으로 LARP의 5.1보다 낮다.

마지막 두 행은 같은 LARP-L-Long 토크나이저에서 생성기만 343M에서 632M으로 키운 비교로 제시된다. 이때 UCF gFVD는 102에서 57로, K600 gFVD는 6.2에서 5.1로 낮아진다. 논문은 이를 LARP 표현의 확장성으로 해석한다. 그러나 부록 A.2는 마지막 행 모델을 3000 epoch, batch 64로 따로 학습했다고 적으므로, 이 차이에는 생성기 크기 외에 학습 일정의 차이도 섞여 있을 수 있다.

## AR prior를 빼면 재구성은 가장 좋고 생성은 가장 나쁘다

논문 Table 2의 ablation은 모든 구성을 LARP-B에서 하나씩 바꿔 비교한다.

| 구성 | PSNR↑ | LPIPS↓ | rFVD↓ | gFVD↓ |
|---|---|---|---|---|
| LARP-B | 27.88 | 0.0855 | 31 | 107 |
| AR prior 제거 | 27.95 | 0.0830 | 23 | 190 |
| prior의 scheduled sampling 제거 | 27.85 | 0.0856 | 27 | 142 |
| 결정적 양자화 | 27.65 | 0.0884 | 27 | 149 |
| 작은 prior 손실 가중치 (α = 0.03) | 27.83 | 0.0866 | 28 | 120 |
| CFG 제거 | 27.88 | 0.0855 | 31 | 121 |

prior를 빼면 PSNR은 27.88에서 27.95로, LPIPS는 0.0855에서 0.0830으로, rFVD는 31에서 23으로 바뀐다. 재구성 지표 세 개가 모두 표에서 가장 좋은 값이 된다. 반면 gFVD는 107에서 190으로 표에서 가장 나쁜 값이 된다. 반대로 보면, 토크나이저가 바뀌는 변형들 가운데 LARP-B는 rFVD가 31로 가장 높고 gFVD가 107로 가장 낮다. 재구성 품질만 보고 토크나이저를 고르면 생성에 불리한 쪽을 고를 수 있다는 논문의 출발점이 이 표에 그대로 나타난다. 논문 Figure 1(b)는 prior를 넣었을 때의 gFVD 개선이 여러 토큰 수 설정에서 일관되게 유지된다고 보고한다. Figure 1(c)는 LARP의 rFVD–gFVD 격차가 다른 AR 생성 모델보다 훨씬 작다고 제시한다.

![LARP 개요와 AR prior 유무에 따른 토큰 수별 gFVD, AR 생성 모델별 rFVD와 gFVD](/assets/img/posts/larp-tokenizing-videos-with-a-learned-autoregres/figure1.jpg){: w="700" }
_그림 2. 논문 Figure 1. (a) AR prior와 함께 토크나이저를 학습하는 1단계와, 고정된 토크나이저 위에서 AR 생성 모델을 학습하는 2단계. (b) 토큰 수 1024·512·256에서 AR prior 유무에 따른 gFVD로, Table 2의 prior 제거 비교를 여러 토큰 수로 넓힌 근거다. (c) AR 생성 모델별 rFVD와 gFVD 비교._

scheduled sampling을 빼면 gFVD가 142, 결정적 양자화로 바꾸면 149가 된다. 재구성 쪽 변화는 두 행이 서로 다르다. scheduled sampling 제거는 PSNR 27.85, LPIPS 0.0856으로 LARP-B와 거의 같다. 결정적 양자화는 PSNR 27.65, LPIPS 0.0884로 표에서 가장 나쁘지만, rFVD는 27로 LARP-B의 31보다 낮다. 논문은 이 두 요소가 prior의 효과와 밀접하게 묶여 있기 때문에 중요하다고 해석한다. scheduled sampling은 prior 내부의 학습 절차이고, SVQ는 prior 출력층이 따르는 예측 형식이기도 하다는 점에서 이 해석은 구조와 일치한다.

α를 0.06에서 0.03으로 줄이면 gFVD가 120, CFG를 끄면 121이다. 논문은 이 두 요소의 영향을 상대적으로 작다고 본다. α는 더 작은 값 하나만 시험했으므로, 0.06보다 큰 쪽에서 어떻게 거동하는지는 이 표로 알 수 없다. CFG 제거 행은 생성 단계만 바꾸므로 재구성 지표가 LARP-B와 같다. Table 2에는 반복 실행에 따른 편차가 보고되어 있지 않아, 107과 120·121의 차이가 얼마나 안정적인지도 표만으로는 판단하기 어렵다.

## 토크나이저 크기와 토큰 수를 바꿀 때 갈라지는 rFVD와 gFVD

토큰 수를 1024로 고정하고 토크나이저를 LARP-S(39.8M), LARP-B(116.3M), LARP-L(173.0M)로 키우면 UCF-101에서 rFVD는 크기에 따라 꾸준히 좋아진다. 반면 gFVD는 LARP-B에서 LARP-L로 갈 때 포화된다(논문 Figure 3(a)). 논문은 이를 gFVD가 rFVD와 다른 추세를 따를 수 있다는 근거로 든다. 토크나이저 용량을 늘려 얻은 재구성 개선이 생성 개선으로 그대로 이어지지 않는다는 점에서, Table 2의 prior 제거 결과와 같은 방향의 관찰이다.

토큰 수 실험은 LARP-B와 기본 AR 모델로 토큰을 1024에서 512, 256으로 줄인다(논문 Figure 3(b)). 토큰을 늘리면 AR 생성이 느려지는 대신 재구성이 좋아지고, 줄이면 생성이 빨라지는 대신 정보 병목이 좁아져 재구성이 나빠질 수 있다는 것이 논문의 설명이다. 결과에서도 토큰이 줄면 rFVD와 gFVD가 모두 증가한다. 논문은 512에서 256으로 줄일 때 gFVD의 악화 속도가 rFVD보다 느려진다고 보고하고, 이를 생성 표현 효율이 개선된 것으로 해석한다. 토큰 수에 따른 생성 속도는 정성적으로만 언급되며 측정값은 제시되지 않는다.

![토크나이저 크기와 토큰 수에 따른 rFVD·gFVD](/assets/img/posts/larp-tokenizing-videos-with-a-learned-autoregres/figure3.png){: w="700" }
_그림 3. 논문 Figure 3. (a) 토큰 1024개 고정, 토크나이저 크기별 결과. (b) LARP-B에서 토큰 수를 줄인 결과. 두 지표가 같은 방향으로 움직이는지, 기울기가 같은지를 비교한다._

## 반복 프레임과 토큰 하나의 교란으로 본 holistic 표현

부록 B.2는 영상에 일부러 중복을 넣어, 토크나이저가 전역 정보를 활용하는지 시험한다. 전체 길이를 16프레임으로 유지한 채 더 짧은 영상을 반복해 채우면 고유 프레임 수가 줄어든다. 반복 수준 1은 모든 프레임이 서로 다른 경우이고, 16은 한 프레임을 반복해 영상 전체를 만든 경우다. 전역 정보를 활용할 수 있는 토크나이저라면 중복이 늘수록 재구성이 좋아져야 한다는 논리다. 비교 대상인 OmniTokenizer는 패치 단위 방식이지만 transformer 구조라서 일부 전역 정보는 활용할 수 있다. 논문 Figure 8에서는 반복 수준이 높아질수록 두 토크나이저 모두 PSNR이 오른다. LARP는 모든 수준에서 OmniTokenizer보다 높고, 중복이 늘수록 개선 폭이 더 크다고 보고된다.

![반복 수준별 재구성 PSNR](/assets/img/posts/larp-tokenizing-videos-with-a-learned-autoregres/figure8.png){: w="600" }
_그림 4. 논문 Figure 8. 반복 수준 1(중복 없음)부터 16(한 프레임 반복)까지의 재구성 PSNR. 주황색이 LARP, 파란색이 OmniTokenizer이며, 중복이 늘 때 두 곡선의 간격이 어떻게 변하는지가 비교의 요점이다._

부록 B.3은 LARP-L-Long 토크나이저로 무작위로 고른 영상 10개를 분석한다. 각 영상에서 토큰 하나를 무작위 값으로 바꿔 재구성한 뒤, 원래 토큰으로 재구성한 PSNR과의 차이를 그 토큰의 영향으로 정의한다. 이 과정을 1024개 토큰 전부와 영상 10개 전부에 대해 반복한다(논문 Figure 10). 영상마다 대부분의 토큰은 재구성에 거의 영향이 없고, 소수의 토큰만이 영상을 정확히 표현하는 데 필요한 핵심 정보를 담는다. 그 중요한 토큰 집합은 영상마다 크게 다르다. 논문은 이를 영상 내용에 따라 다른 토큰 부분집합이 쓰이는 내용 적응적(content-adaptive) 성질로 해석한다.

이어서 영상 5개에서 같은 인덱스의 토큰 값을 0으로 바꾸고, 수정 전후의 시공간 재구성 차이를 heatmap으로 그린다(논문 Figure 11, 가시성을 위해 밝기 보정). 이 토큰 하나의 영향은 특정 시공간 패치에 머물지 않고 영상 전체에 걸쳐 퍼지며, 특정 물체와 구조에 모여 있다. 논문은 앞의 관찰로 LARP 토큰이 holistic 표현이라는 점을, 뒤의 관찰로 잠재 공간이 의미적 성질을 가진다는 점을 확인했다고 본다. 두 분석은 각각 영상 10개와 5개에 대한 시각적 분석이므로, "의미적"이라는 판단은 heatmap을 해석한 결과로 읽어야 한다.

![토큰 하나를 바꿨을 때의 재구성 오차 heatmap](/assets/img/posts/larp-tokenizing-videos-with-a-learned-autoregres/figure11.jpg){: w="600" }
_그림 5. 논문 Figure 11. 다섯 영상에서 같은 인덱스의 토큰을 바꾼 결과로, 각 묶음의 윗줄은 원본 프레임, 아랫줄은 재구성 오차 heatmap이다. 오차가 한 패치에 국한되는지, 물체를 따라 퍼지는지를 본다._

## AR prior가 남긴 토큰 통계: 2-gram 빈도와 클래스 지배도

부록 B.4는 prior의 효과를 토큰 통계로 확인한다. 학습된 AR prior 자체는 추상적이어서 시각화하기 어렵다. 그래서 문맥을 몇 개 토큰으로 제한한 n-gram 통계로 단순화해 본다. 101개 클래스에 균등하게 조건을 주고 LARP의 AR 모델로 UCF-101 영상의 토큰 시퀀스 100만 개를 샘플링한다. prior 없이 학습한 기준 모델로도 같은 과정을 거친 뒤, 두 쪽의 n-gram 출현 빈도 히스토그램을 비교한다. 계산량 제약 때문에 2-gram과 3-gram만 분석했고, 논문 Figure 12는 2-gram 전체, Figure 13은 출현 30k회 미만 구간을 확대한 2-gram, Figure 14는 3-gram 히스토그램이다. 히스토그램의 x축은 특정 n-gram의 출현 횟수, y축은 그 횟수만큼 출현한 고유 n-gram의 개수다.

저자들은 prior가 없는 쪽 히스토그램이 훨씬 더 left-skewed하다고 기술하고, 이를 모든 n-gram이 비슷한 빈도로 출현하는, 균등 분포에 가까운 상태로 해석한다. prior가 있는 쪽에서는 소수의 n-gram이 다른 것들보다 훨씬 자주 출현하며, 저자들은 이를 토큰이 놓인 공간의 자기회귀적 성질이 반영된 결과로 본다.

클래스 지배도(class dominance score)는 한 2-gram이 특정 클래스에 얼마나 몰려 있는지를 잰다. 2-gram $b_i$가 클래스 $c_j$의 시퀀스에서 출현한 횟수를 $n(b_i,c_j)$, 전체 시퀀스에서 출현한 횟수를 $n(b_i)$라 하면 다음과 같이 정의한다.

$$
S(b_i) = \max_{j \in \{1, \dots, 101\}} \left( \frac{n(b_i, c_j)}{n(b_i)} \right) \tag{9}
$$

전체 출현 횟수가 고정 임계값 $d$ 이상인 2-gram만 모은 집합은 다음과 같다. 여기서 $d$는 앞의 latent 차원과 다른 기호다.

$$
\{S(b_i) \mid n(b_i) \geq d\} \tag{10}
$$

이 집합을 정렬해 그래프로 그린다(논문 Figure 15). 식 (9)는 한 2-gram의 출현 중 가장 큰 비중을 차지하는 클래스의 몫이다. 따라서 여러 클래스에 고르게 퍼진 2-gram은 낮은 값을, 한 클래스에 몰린 2-gram은 1에 가까운 값을 갖는다. 식 (10)의 임계값은 출현 횟수가 충분한 2-gram만 남기는 역할이다. 그래프에서 prior가 없는 시퀀스의 영역은 왼쪽 아래의 작은 구역에 갇혀 있다. 대부분의 2-gram이 UCF-101 클래스 전반에 고르게 퍼져 있다는 뜻이다. prior가 있는 시퀀스는 영역이 훨씬 넓어, 자주 출현하는 2-gram 다수가 특정 클래스와 연관되어 있다.

![AR prior 유무에 따른 2-gram 클래스 지배도](/assets/img/posts/larp-tokenizing-videos-with-a-learned-autoregres/figure15.png){: w="600" }
_그림 6. 논문 Figure 15. 임계값을 넘은 2-gram을 클래스 지배도 순으로 정렬한 그래프로, x축은 2-gram, y축은 클래스 지배도다. 하늘색이 AR prior가 있는 경우, 주황색이 없는 경우다._

이 분석이 보여 주는 것은, prior가 있는 잠재 공간에서 샘플링한 토큰의 통계가 더 치우쳐 있고 클래스와 더 강하게 연관된다는 점이다. 이 통계적 차이가 Table 2의 gFVD 차이를 만든 원인인지는 이 분석으로 직접 검증되지 않는다.

## 16프레임·128×128 고정 해상도 안에서 검증된 범위

저자들이 부록 D에서 밝힌 한계는 두 가지다. 첫째, 다른 transformer 기반 비디오 토크나이저와 마찬가지로 위치 인코딩의 제약 때문에 고정 해상도 영상에서 가장 잘 동작한다. 식 (5)의 patch query $\boldsymbol{Q}_P$는 패치 수 $m$만큼 위치별로 학습되는 파라미터이고 encoder와 decoder는 고정 sin-cos 위치 인코딩을 쓰므로, 구성상으로도 출력 영상의 패치 배치가 학습 때의 해상도와 길이에 맞춰져 있다. 둘째, 장면이 특히 복잡하면 생성 영상에 artifact가 나타날 수 있다. 저자들은 AR 모델의 스케일링 법칙을 근거로, 생성기를 키우면 영상 품질이 좋아지고 이런 artifact가 줄 것으로 기대한다. Table 1에는 생성기를 키웠을 때 FVD가 낮아진 결과가 있지만, 복잡한 장면의 artifact를 따로 측정한 결과는 제시되지 않는다.

실험 범위도 함께 읽어야 한다. 모든 결과는 UCF-101과 K600의 16프레임, 128×128 클립에서 나왔고, 생성기 학습 일정은 UCF-101 기준으로만 기술되어 있다. 더 긴 영상, 더 높은 해상도, 텍스트 조건 생성에서도 같은 효과가 성립하는지는 이 논문의 실험으로 판단할 수 없다. 초록과 결론이 언급하는 멀티모달 LLM으로의 확장 역시 가능성으로 제시된 것이다. 이 범위 안에서 Table 1과 Figure 3은 재구성 지표와 AR 생성 지표가 서로 다른 추세를 따를 수 있음을 보여 준다. AR prior 항의 효과를 직접 대조한 근거는 Table 2와 Figure 1(b)다. LARP-B에서 prior를 빼면 재구성 지표는 세 개 모두 좋아지지만 gFVD는 107에서 190으로 나빠지며, Figure 1(b)는 이 방향의 차이가 1024·512·256 토큰 설정에서 유지된다고 보고한다.
