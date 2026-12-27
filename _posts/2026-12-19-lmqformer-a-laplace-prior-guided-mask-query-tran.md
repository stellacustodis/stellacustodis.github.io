---
title: "LMQFormer: A Laplace-Prior-Guided Mask Query Transformer for Lightweight Snow Removal"
seo_title: "LMQFormer 논문 리뷰: 가벼운 Transformer로 눈 제거하기"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/lmqformer-a-laplace-prior-guided-mask-query-tran/
categories:
  - AI
  - Paper Review
tags: [paper-review, snow-removal, image-restoration, vq-vae, lightweight-model]
description: "라플라스 연산자로 만든 거친 눈 마스크를 Laplace-VQVAE로 근사하고, 이 마스크를 소수의 쿼리로 바꿔 어텐션을 눈 영역에 모으는 2.181M 파라미터 제설 네트워크 LMQFormer를 수식과 실험 조건 중심으로 정리한다."
related: [neural-discrete-representation-learning, auto-encoding-variational-bayes]
paper:
  authors: "Junhong Lin, Nanfeng Jiang, Zhentao Zhang, Weiling Chen, Tiesong Zhao"
  venue: "IEEE TCSVT 2023"
  institutions: ["Fuzhou University", "Peng Cheng Laboratory"]
  url: "https://arxiv.org/abs/2210.04787"
  arxiv: "https://arxiv.org/abs/2210.04787"
  code: "https://github.com/StephenLinn/LMQFormer"
---

LMQFormer는 단일 영상 제설(snow removal)에서 복원 품질을 유지하면서 파라미터 수와 실행 시간을 줄이는 것을 목표로 한다. 먼저 Laplace-VQVAE가 눈 영역의 거친 마스크(coarse mask)를 만든다. 학습할 때는 눈 영상과 깨끗한 영상에 각각 라플라스 연산자(Laplace operator)를 적용하고, 그 결과의 차이를 목표로 삼는다. 추론할 때는 눈 영상만으로 마스크를 만든다. 이어서 Mask Query Transformer(MQFormer)가 이 마스크를 소수의 쿼리(query)로 바꿔 어텐션(attention)을 눈 영역에 모으고, 눈 잔차를 추정해 입력에서 뺀다. 논문은 여섯 개의 합성 평가 설정 대부분에서 비교 방법보다 높은 PSNR·SSIM을 보고한다. 이때 모델의 파라미터는 2.181M이고 실행 시간은 0.042초다.

## 배경을 가리는 눈과 커진 제설 네트워크

논문은 눈을 비와 다른 열화로 다룬다. 비는 규칙적이고 반투명하다. 반면 눈은 형태와 열화 양상이 다양하고 배경을 심하게 가린다. 논문 Fig. 2의 예시를 보면 빗방울과 빗줄기는 촘촘하게 분포한다. 눈송이는 모양이 제각각이고, 같은 장면 안에서도 배경이 가려지는 정도가 다르다. 저자들은 이 차이 때문에 기존 비 제거 방법이나 경량 방법을 눈 영상에 그대로 쓰기 어렵다고 본다.

전통적 제설 방법은 손으로 정한 눈의 특성을 모델링했다. 다음과 같은 기법이 여기에 속한다.

- HOG·MoG
- 딕셔너리 학습(dictionary learning)
- HSV 공간의 채도·가시성 특징
- 쌍방 필터(bilateral filter)와 희소 부호화
- 해밀턴 사원수(Hamiltonian quaternion)의 비등방 기울기

논문은 이 방법들이 특정 특성만 다루기 때문에 실제 장면에서 일반화가 약하다고 정리한다. 딥러닝 방법은 다음과 같다.

- DesnowNet: 눈 영상에서 마스크를 추정하고 영상을 복원하는 2단계 네트워크
- JSTASR: 미분 가능한 다크 채널 사전(dark channel prior) 층으로 세 종류의 눈 마스크를 만들어 복원을 안내
- HDCWNet: 계층적 이중 트리 복소 웨이블릿(dual-tree complex wavelet) 표현 사용
- DDMSNet: 의미·기하 영상을 사전 정보로 사용
- TKL: 2단계 지식 학습으로 여러 악천후를 한 모델에서 처리

논문이 지적하는 공통 문제는 두 가지다.

1. 파라미터가 크다. 표 I 기준으로 DDMSNet은 229.454M, JSTASR는 83.347M, TKL은 28.712M, DesnowNet은 26.151M이다.
2. 결과에 복원 흔적(repairing traces)이 남는다. Fig. 1(b)(c)의 빨간 교통 표지판이 그 예다.

마스크 레이블에 기대는 방법은 쓸 수 있는 데이터셋이 제한된다. 실험 절에 따르면 DesnowNet은 학습에 마스크 데이터가 필요해, 마스크가 없는 SnowKitti2012·SnowCityScapes에서는 다시 학습하지 못하고 Snow100K 사전학습 가중치로 테스트했다. LMQFormer는 마스크 레이블 없이 마스크와 비슷한 사전 정보를 만들고, 작은 네트워크가 그 정보를 써서 눈 영역에 집중하게 한다.

## 식 (2)의 마스크 합성 모델을 잔차 추정으로 바꾸기

기존 딥러닝 제설은 눈 영상에서 깨끗한 영상으로 가는 사상 $F_m$ 하나를 학습한다.

$$I_{\mathrm{clean}} = F_m(I_{\mathrm{snow}};\theta) \tag{1}$$

논문은 눈송이 패턴이 복잡해서 이 사상을 큰 네트워크로 학습하게 된다고 본다. 그래서 DesnowNet이 쓴 눈 영상의 물리 모델로 돌아간다.

$$I_{\mathrm{snow}} = R \odot M + C \odot (1 - M) \tag{2}$$

각 기호의 뜻은 다음과 같다.

- $R$: 색수차 맵(chromatic aberration map)
- $C$: 잠재된 깨끗한 영상
- $M$: 마스크 영상
- $\odot$: 원소별 곱

$M$을 알면 눈 영역만 골라 처리할 수 있다. 그러나 실제 사용 환경에서는 $M$이 주어지지 않는다. 그래서 논문은 거친 마스크를 추정해 사전 정보로 쓰도록 문제를 다시 정의한다. 이 정의는 하위 네트워크 두 개로 이루어진다.

$$\begin{aligned} I_{\mathrm{prior}} &= G_n(I_{\mathrm{snow}};\theta_A),\\ I_{\mathrm{clean}} &= I_{\mathrm{snow}} - F_n(I_{\mathrm{snow}}, I_{\mathrm{prior}};\theta_B) \end{aligned} \tag{3}$$

$G_n$은 눈 영상에서 사전 정보 $I_{\mathrm{prior}}$를 만든다. $F_n$은 눈 영상과 사전 정보를 함께 받아 눈 성분(잔차)을 출력한다. 깨끗한 영상은 입력에서 이 잔차를 빼서 얻는다. 논문이 밝힌 사전 정보의 역할은 두 가지다.

1. 눈 영역의 대략적인 위치를 알려 준다.
2. $I_{\mathrm{snow}}$와 결합해 입력과 출력 사이의 잔차를 추정하게 한다.

식 (2)에서 $C$를 정답 깨끗한 영상으로 두고 양변에서 $C$를 빼면, $F_n$이 맞춰야 할 잔차의 형태가 드러난다.

$$I_{\mathrm{snow}} - C = R\odot M - C\odot M = M \odot (R - C)$$

잔차는 $M=0$인 곳에서 0이다. 그런데 눈이 있는 곳에서는 잔차의 크기가 $R-C$, 곧 배경에 따라 달라진다. 따라서 잔차 영상과 마스크는 같은 영역을 가리키지만 값의 분포는 다르다. 다음 절의 라플라스 사전은 이 간극을 줄이는 장치로 읽을 수 있다.

여기서 용어 두 가지를 구분해 둔다.

1. 논문에서 prior는 두 뜻으로 쓰인다. $I_{\mathrm{prior}}$는 복원 네트워크에 주는 사전 정보, 곧 거친 마스크 영상이다. 반면 식 (4)의 $p(I_{\mathrm{prior}})$는 그 영상에 대한 사전 확률분포다.
2. 이름의 Laplace는 라플라스 분포를 뜻하지 않는다. 식 (5)의 라플라스 연산자 $\nabla^2$를 가리킨다.

라플라스 연산을 쓰는 생성기를 $G_L$, 마스크 쿼리 모듈을 쓰는 복원기를 $F_{MQ}$로 바꾸면 전체 모델은 다음과 같다.

$$I_{\mathrm{clean}} = I_{\mathrm{snow}} - F_{MQ}\big(I_{\mathrm{snow}}, G_L(I_{\mathrm{snow}};\theta_A);\theta_B\big) \tag{7}$$

경량화는 세 가지 설계에서 나온다.

1. $G_L$에 공간 어텐션과 코드북을 넣어 거친 마스크의 공간 특징을 뽑는다.
2. $F_{MQ}$에 Mask Query Transformer Module(MQTM)을 넣어 눈 영역에 집중하게 한다.
3. 트랜스포머 인코더와 합성곱 인코더를 병렬로 두고 하이브리드 디코더를 붙인다. 이 구조로 낮은 스케일에서 특징을 학습한다.

## 라플라시안을 거친 잔차가 마스크를 닮는다는 관찰

논문은 "데이터의 엔트로피가 낮을수록 신경망이 잠재 규칙을 배우기 쉽다"는 전제에서 $G_n$을 설계한다. 목표는 사전 정보의 사후 분포와 사전 분포 사이의 상대 엔트로피를 줄이는 것이다.

$$\begin{gathered} \min_{q_\theta} D_{KL}\big(q_\theta(I_{\mathrm{prior}}\mid I_{\mathrm{snow}})\,\|\,p(I_{\mathrm{prior}})\big)\\ \text{s.t.}\quad I_{\mathrm{prior}}\sim q_\theta(I_{\mathrm{prior}}\mid I_{\mathrm{snow}}) \Longleftrightarrow I_{\mathrm{prior}} = G_n(I_{\mathrm{snow}};\theta_A) \end{gathered} \tag{4}$$

$p(I_{\mathrm{prior}})$는 $I_{\mathrm{prior}}$의 사전 확률이고, $q_\theta(I_{\mathrm{prior}}\mid I_{\mathrm{snow}})$는 사후 확률이다. 제약 조건은 사후 분포에서 표본을 뽑는 일을 결정적 네트워크 $G_n$의 출력과 같은 것으로 둔다. 논문은 이 최소화가 $G_n$과 $\theta_A$를 설계하는 데 도움이 된다고 쓴다. 그런데 실제 학습 손실은 뒤의 식 (6)과 식 (13)이다. 따라서 식 (4)는 직접 최적화하는 손실이라기보다 설계 지침에 가깝다. 눈 특징은 키우고 무관한 정보는 지우는 방향으로 $G_n$을 만들라는 뜻이다.

이 지침을 구현하는 수단이 라플라스 연산자다.

$$I_{\mathrm{lapsnow}} = \nabla^2 I_{\mathrm{snow}} \tag{5}$$

깨끗한 영상에 같은 연산을 적용한 결과는 $I_{\mathrm{lapclean}}$이다. 논문 Fig. 3의 첫 줄에서는 $I_{\mathrm{snow}}-I_{\mathrm{clean}}$과 눈 마스크가 쉽게 구별된다. 하지만 라플라스 연산을 거친 둘째 줄에서는 대응하는 두 영상(Fig. 3(c)(d))이 매우 비슷하다. 논문은 이 관찰을 근거로 $I_{\mathrm{lapsnow}} - I_{\mathrm{lapclean}}$을 거친 마스크로 쓴다. 생성기 $G_L$은 다음처럼 학습한다.

$$\min_{G_L(\cdot)} \big\| G_L(I_{\mathrm{snow}};\theta_A) - (I_{\mathrm{lapsnow}} - I_{\mathrm{lapclean}}) \big\|_2 \tag{6}$$

![라플라스 연산 전후의 눈 영상, 깨끗한 영상, 마스크, 잔차](/assets/img/posts/lmqformer-a-laplace-prior-guided-mask-query-tran/fig3.jpg){: w="700" }
_그림 1. 첫 줄은 라플라스 연산 전, 둘째 줄은 연산 후다. (c) 눈 마스크와 (d) 잔차가 연산 후 비슷해진다는 관찰이 식 (6)의 근거다. (논문 Fig. 3)_

두 영상에 같은 선형 필터 $\nabla^2$를 적용하면, 식 (6)의 목표는 앞 절의 잔차에 라플라시안을 취한 것과 같다.

$$I_{\mathrm{lapsnow}} - I_{\mathrm{lapclean}} = \nabla^2(I_{\mathrm{snow}} - I_{\mathrm{clean}}) = \nabla^2\big(M\odot(R-C)\big)$$

마지막 등호는 $I_{\mathrm{clean}}=C$로 두고 식 (2)를 대입한 결과다. 라플라시안은 국소 연산이므로 눈이 없는 영역에서는 목표가 0이다. 이산 필터라면 커널이 닿는 이웃이 모두 $M=0$인 픽셀이 여기에 해당한다. 목표값이 눈 영역 근처에만 남는다는 점은 이처럼 식 (2)에서 바로 나온다.

반면 눈 영역 안에서 $R-C$ 때문에 생기는 값의 차이가 라플라시안으로 얼마나 줄어드는지는 식 (2)만으로 보장되지 않는다. 이 부분에 대한 논문의 근거는 두 가지다. 하나는 라플라스 연산이 중복 정보를 지우면서 눈의 고주파 경계를 보존한다는 설명이다. 다른 하나는 Fig. 3의 시각 비교다.

식 (6)은 학습 데이터의 조건도 정한다. 목표를 만들려면 정답 깨끗한 영상은 필요하지만 마스크 $M$은 필요 없다. 논문이 "Fig. 3(c)를 명시적으로 알지 못한 채 거친 마스크를 근사한다"고 쓴 부분이 이것이다. 마스크 데이터가 필요한 DesnowNet과 갈리는 지점도 여기다. 추론 때 $G_L$은 $I_{\mathrm{snow}}$만 받는다. 식 (5)와 (6)을 나란히 놓으면, $G_L$이 배우는 일은 입력의 라플라시안 $\nabla^2 I_{\mathrm{snow}}$에서 배경에 해당하는 $\nabla^2 I_{\mathrm{clean}}$ 성분을 덜어내는 것으로 볼 수 있다.

## 157K 파라미터 Laplace-VQVAE와 상수가 되는 KL 항

논문은 [VAE](/posts/auto-encoding-variational-bayes/) 대신 [VQVAE](/posts/neural-discrete-representation-learning/) [34] 기반 구조를 고른 주된 이유로 경량성을 든다. Laplace-VQVAE의 구조는 다음과 같다.

- RGB 평균으로 회색조 영상을 만든 뒤 라플라스 필터를 적용한다. Fig. 5에 그려진 필터는 3×3 커널이다. 중심이 4이고 상하좌우가 −1이며, 네 모서리 칸은 비어 있다.
- 다운샘플링 층 세 개로 다중 스케일 특징을 얻는다.
- 낮은 두 스케일에 코드북(Codebook)을 두어 거친 마스크의 잠재 코드 $z$를 표현한다.
- 높은 스케일 하나의 특징은 건너뛰어(hop) 직접 전달한다. 다운샘플링 중에 잃는 마스크 정보를 보충하기 위해서다.
- SACM(Spatial Attention Convolution Module)은 서로 다른 커널의 합성곱과 공간 어텐션으로 눈의 공간 정보를 보존한다. Fig. 5에는 3×3·5×5·7×7 SACM이 표시되어 있다.

경량화 착안은 다단계 점진 복원 연구 [35]에서, 공간 어텐션은 CBAM [36]에서 가져왔다. 채널 수가 24일 때 Laplace-VQVAE의 파라미터는 157K다.

![Laplace-VQVAE 구조](/assets/img/posts/lmqformer-a-laplace-prior-guided-mask-query-tran/fig5.png){: w="700" }
_그림 2. 라플라스 필터를 거친 입력이 다중 스케일 인코더-디코더를 지난다. 스케일마다 커널 크기가 다른 SACM이 공간 특징을 학습하고, 두 코드북이 거친 마스크의 잠재 코드를 표현한다. (논문 Fig. 5)_

식 (8)·(9)는 VQVAE를 쓰면 VAE 목적식의 KL 항이 어떻게 되는지를 다룬다. VAE는 증거 하한(ELBO)으로 잠재 변수 $z$를 학습한다.

$$E\big[\log p(I_{\mathrm{snow}}\mid z)\big] - D_{KL}\big(q(z\mid I_{\mathrm{snow}})\,\|\,p(z)\big) \tag{8}$$

첫 항은 복원 항이다. 둘째 항은 사후 분포 $q(z\mid I_{\mathrm{snow}})$를 사전 분포 $p(z)$ 쪽으로 묶는 정규화 항이다. VQVAE는 인코더 출력 $z_e$를 코드북 임베딩 표에서 가장 가까운 벡터로 바꿔 $z_q$를 만든다. 그러면 사후 분포는 $K_d$개 임베딩 위의 원-핫(one-hot) 분포가 된다. 식 (9)는 $p(z)$를 $K_d$개 코드 위의 균등분포 $1/K_d$로 두고 KL을 계산한다.

$$\begin{aligned} &D_{KL}\big(q(z\mid I_{\mathrm{snow}})\,\|\,p(z)\big)\\ &= 1\cdot\log\frac{1}{1/K_d} + (K_d-1)\cdot 0\cdot\log\frac{0}{1/K_d} = \log K_d \end{aligned} \tag{9}$$

첫 항은 선택된 코드 하나에 해당하고, 둘째 항은 나머지 $K_d-1$개 코드에 해당한다. $0\cdot\log 0$은 극한값 0으로 둔다. 결과 $\log K_d$는 네트워크 파라미터와 무관한 상수이므로 경사에 기여하지 않는다. 실제로 Laplace-VQVAE의 학습 손실 식 (13)에도 KL 항이 없다. 이 KL을 식 (4)의 KL과 혼동하지 않아야 한다. 식 (4)의 KL은 사전 정보 영상 $I_{\mathrm{prior}}$에 대한 것이고, 식 (8)·(9)의 KL은 잠재 코드 $z$에 대한 것이다.

KL 항 대신 학습되는 것은 코드북 손실이다.

$$\mathcal{L}^k_{\mathrm{Codebook}} = \sum_k^2 \sum_j^{n_i} \| z_{i,j} - e_i\| \tag{10}$$

$k$는 코드북이 있는 두 층, $e_i$는 코드북 벡터, $i, j$는 잠재 코드의 인덱스다. 이 항은 잠재 벡터와 그에 대응하는 코드북 벡터 사이의 거리를 줄인다. Laplace-VQVAE의 전체 손실은 다음과 같고, $\lambda=0.25$다.

$$\mathcal{L}_{\mathrm{LaplaceVQVAE}} = \mathcal{L}_{\mathrm{MSE}} + \lambda\times\mathcal{L}_{\mathrm{Codebook}} \tag{13}$$

> 구현할 때는 다음 네 가지 세부를 공개 코드에서 확인해야 한다.
> 1. Fig. 5의 커널은 2차 중심 차분 $f(x{+}1)-2f(x)+f(x{-}1)$을 가로·세로로 더한 5점 근사(중심 −4, 상하좌우 +1)와 부호가 반대다. 이 비교는 모서리 칸을 0으로 읽었을 때 성립한다. 커널이 대칭이라 상관과 합성곱의 구분은 결과에 영향이 없다. 식 (6)의 유도는 선형성만 쓰므로 어느 규약에서나 성립하지만, 두 규약 사이에서는 목표 전체의 부호가 뒤집힌다.
> 2. 식 (6)은 제곱하지 않은 노름으로 적혀 있다. 반면 학습 절은 $\mathcal{L}_{\mathrm{MSE}}$를 평균 제곱 오차의 제곱 벌점이라고 설명한다. 두 형태의 최소점은 같지만 경사의 크기는 다르다.
> 3. $\mathcal{L}_{\mathrm{MSE}}$의 정답을 식 (6)의 라플라시안 잔차로 보는 것은 자연스러운 해석이지만, 학습 절에 따로 명시되어 있지는 않다.
> 4. 식 (10)에는 세 가지가 드러나 있지 않다. $i$에 대한 합, 노름의 제곱 여부, 최근접 선택을 통과하는 경사의 처리 방식이다.
{: .prompt-warning }

구성 요소의 기여는 표 II에서 비교한다. 논문의 ablation은 모두 Snow100K에서 평가했고, 모델은 $2\times10^5$ 반복 학습했다. VAE가 고정 입력 크기를 요구하므로 모든 입력은 256×256으로 자른다. 표의 약어는 다음과 같다.

- Conv: 고정된 커널의 합성곱
- ConvK: 서로 다른 커널의 합성곱
- CA·PA·SA: 각각 채널·픽셀·공간 어텐션

| 구성 | PSNR(↑) | SSIM(↑) | 파라미터 |
|---|---|---|---|
| VAE + SA | 29.551 | 0.934 | 9.63M |
| VQVAE + Conv | 29.694 | 0.937 | 92.22K |
| VQVAE + ConvK | 29.997 | 0.94 | 156.73K |
| VQVAE + ConvK + CA | 30.139 | 0.941 | 157.02K |
| VQVAE + ConvK + PA | 30.194 | 0.94 | 157.2K |
| VQVAE + ConvK + SA (Ours) | 30.286 | 0.942 | 157.32K |

표에서 세 가지를 읽을 수 있다.

- **백본**: VAE 백본의 파라미터는 9.63M이다. VQVAE 계열(92.22K~157.32K)보다 훨씬 많지만 PSNR은 가장 낮다.
- **커널**: VQVAE 계열에서 파라미터 증가의 대부분은 고정 커널을 서로 다른 커널로 바꾼 데서 나온다. 이때 파라미터는 92.22K에서 156.73K로 늘고, PSNR은 29.694에서 29.997로 오른다.
- **어텐션**: 공간 어텐션을 더하면 파라미터는 156.73K에서 157.32K로 조금 늘고, PSNR은 29.997에서 30.286으로 오른다. CA(30.139)·PA(30.194)·SA(30.286) 사이의 차이는 작지만 SA가 가장 높다. 논문은 이를 근거로 SACM이 적은 파라미터 증가로 성능을 크게 높인다고 정리한다.

표 II의 PSNR·SSIM이 거친 마스크에 대한 값인지 최종 복원 영상에 대한 값인지는 표와 해당 문단만으로 알 수 없다. 뒤에 나오는 표 III의 전체 모델 값(29.014)과는 수치 범위가 다르므로, 두 표를 직접 비교하지 않는 편이 안전하다.

## 거친 마스크가 MQFormer에 들어가는 세 자리: CACM 덧셈, DMQA 쿼리, MSCB 게이트

MQFormer의 흐름은 다음과 같다.

1. Fusion 블록이 거친 마스크와 입력 눈 영상을 먼저 합친다.
2. 합친 결과가 트랜스포머 인코더와 합성곱 인코더에 병렬로 들어간다.
3. 스케일마다 수정한 ConvNeXt 블록 [38]이 두 인코더의 특징을 합친다.
4. 하이브리드 디코더가 이를 디코딩해 눈 특징을 얻는다.

복잡한 모듈 계산은 낮은 스케일에서 한다. 원래 영상 스케일의 세부는 Pixel Detail Enhancement(PDE)가 학습한다. 거친 마스크는 단계적으로 다운샘플링되어 $f_A, f_B, f_C$가 되고, 인코더와 디코더를 안내한다. 논문 Fig. 6과 표 III의 설정 설명에 따르면 각 부분의 기본 단위는 다음과 같다.

- 트랜스포머 인코더: MQTM
- 합성곱 인코더: CACM(Channel Attention Convolution Module)
- 하이브리드 디코더: 두 모듈을 모두 사용

![MQTM과 CACM의 내부 구조](/assets/img/posts/lmqformer-a-laplace-prior-guided-mask-query-tran/fig7.png){: w="600" }
_그림 3. MQTM에서는 $f_{\mathrm{cmask}}$와 $f_{\mathrm{input}}$이 MSCB와 DMQA 양쪽에 들어가고, CACM에서는 $f_{\mathrm{cmask}}$가 특징에 직접 더해진다. 오른쪽 위는 채널 어텐션, 아래는 DMQA의 세부다. (논문 Fig. 7)_

CACM은 마스크를 덧셈으로 넣는다.

$$\begin{aligned} f_{\mathrm{CA}} &= \mathrm{LReLU}[\mathrm{CA}(\mathrm{Conv}(f_{\mathrm{input}}))],\\ f_{\mathrm{C}} &= f_{\mathrm{CA}} + f_{\mathrm{input}} + f_{\mathrm{cmask}},\\ f_{\mathrm{CACM}} &= f_{\mathrm{C}} + \mathrm{BN}[\mathrm{MLP}(f_{\mathrm{C}})] + f_{\mathrm{cmask}} \end{aligned} \tag{11}$$

각 줄의 역할은 다음과 같다.

- **첫 줄**: 합성곱 뒤에 채널 어텐션(CA)과 LeakyReLU를 적용한다. CA는 1D 합성곱을 써서 파라미터가 7개뿐이다. Fig. 7의 채널 어텐션 블록에는 AvgPool과 1×7 Conv1d가 표시되어 있다. 이 개수와 맞는 구성이다.
- **둘째 줄**: 입력과 마스크를 잔차로 더한다.
- **셋째 줄**: BatchNorm-MLP 잔차를 더하고, 마스크를 한 번 더 더한다.

논문은 마스크를 더하는 이유가 정보 손실을 막기 위해서라고 설명한다. 덧셈이므로 각 스케일에서 마스크 특징과 입력 특징의 크기가 같아야 한다.

MQTM은 DMQA(Duplicated Mask Query Attention)와 MSCB(Mask Spatial Convolution Block)를 병렬로 둔다.

$$\begin{aligned} K, V &\leftarrow \mathrm{CS}[\mathrm{Conv}_{1\times1}(\mathrm{RD}(f_{\mathrm{input}}))],\\ f_{\mathrm{Query}} &\leftarrow \mathrm{CD}[\mathrm{Conv}_{1\times1}(\mathrm{RD}(f_{\mathrm{input}}) + \mathrm{RD}(f_{\mathrm{cmask}}))],\\ f_{\mathrm{DMQA}} &= \mathrm{EP}\Big(\mathrm{Softmax}\Big(\frac{f_{\mathrm{Query}}K^T}{\sqrt{d_k}}\Big)V\Big),\\ f_{\mathrm{MSCB}} &= f_{\mathrm{input}} + \mathrm{Conv}(f_{\mathrm{input}})\odot\mathrm{Softmax}(f_{\mathrm{cmask}}),\\ f_{\mathrm{M}} &= f_{\mathrm{MSCB}} + f_{\mathrm{DMQA}},\\ f_{\mathrm{MQTM}} &= f_{\mathrm{M}} + \mathrm{BN}[\mathrm{MLP}(f_{\mathrm{M}})] \end{aligned} \tag{12}$$

$\mathrm{CS}$와 $\mathrm{CD}$는 각각 채널 방향 분할과 복제다. $\mathrm{RD}$와 $\mathrm{EP}$는 4×4 커널로 하는 축소와 확장이다.

DMQA부터 보면, $K$와 $V$는 입력 특징에서만 만든다. 마스크는 쿼리 쪽에만 더해진다. 마스크가 어텐션 가중치를 정하는 쪽에 들어가므로, 가중치가 눈 영역과 관련된 성분에 모이도록 유도하는 구조로 읽을 수 있다. Fig. 7의 DMQA 도식에서는 $f_{\mathrm{input}}$을 한 번 축소한 결과가 쿼리 경로와 $K$·$V$ 경로에 함께 들어가고, $f_{\mathrm{cmask}}$는 별도의 4×4 축소 블록을 거쳐 쿼리 경로에 더해진다.

쿼리는 마스크와 더해진 뒤 정해진 개수로 줄어든다. 표 IV에서 고른 값은 8이다. 줄어든 쿼리는 채널 방향으로 복제된다. Fig. 4의 DMQA 도식에는 이 복제에 `Duplication : Channels//Queries`라는 라벨이 붙어 있다. 채널 수를 쿼리 수로 나눈 몫만큼 복제한다는 뜻으로 읽힌다. 채널 수가 쿼리 수로 나누어떨어지면, 복제한 결과의 채널 수는 원래 채널 수와 같아진다.

어텐션은 4×4 커널로 줄인 1/4 스케일에서 계산한다. 결과는 4×4 합성곱으로 블록 입력 $f_{\mathrm{input}}$의 스케일로 되돌린다. 논문은 초록에서 이 설계를 거친 마스크를 정해진 수의 쿼리로 바꿔 어텐션 영역을 제한하고 파라미터를 줄이는 장치로 설명한다.

MSCB는 소프트맥스를 거친 마스크를 합성곱 특징에 곱하는 게이트다. $\mathrm{RD}$를 거치지 않으므로 블록 입력 해상도, 즉 DMQA의 어텐션보다 높은 해상도에서 동작한다. 논문은 MSCB의 역할을 DMQA의 다운샘플링에서 잃는 세부를 보충하는 것이라고 쓴다.

정규화도 바꿨다. 저자들은 LayerNorm이 화질에는 거의 기여하지 않으면서 처리 속도는 늦춘다는 이유로 BatchNorm을 쓴다. MLP 비율은 4로 둔다.

식 (12)를 실행 순서대로 옮기면 다음과 같다.

```python
# 식 (7): 추론 경로. G_L은 Laplace-VQVAE, F_MQ는 MQFormer
def lmqformer(I_snow):
    I_cmask = G_L(I_snow)                  # 거친 마스크
    snow_residual = F_MQ(I_snow, I_cmask)  # 눈 잔차
    return I_snow - snow_residual

# 식 (12): MQTM 한 블록. f_cmask는 해당 단계의 마스크 특징
# RD/EP: 4x4 커널 축소/확장, CS: 채널 분할, CD: 채널 복제
def mqtm(f_input, f_cmask):
    r_input = RD(f_input)                                # Fig. 7처럼 한 번 축소해 K·V와 쿼리에 함께 사용
    K, V = CS(conv1x1_kv(r_input))
    f_query = CD(conv1x1_q(r_input + RD(f_cmask)))       # 쿼리 수(8)로 줄인 뒤 채널 방향으로 복제
    f_dmqa = EP(softmax(f_query @ K.T / sqrt(d_k)) @ V)  # f_input 스케일로 확장
    f_mscb = f_input + conv(f_input) * softmax(f_cmask)  # RD 없이 블록 입력 해상도에서 적용하는 마스크 게이트
    f_m = f_mscb + f_dmqa
    return f_m + BN(MLP(f_m))                            # MLP 비율 4
```

본문과 식 (12)에는 다음 사항이 적혀 있지 않다.

- 어텐션이 공간 위치와 채널 중 어느 축에 걸리는지
- $d_k$의 값
- 두 소프트맥스의 정규화 축
- $f_{\mathrm{input}}$과 $f_{\mathrm{cmask}}$를 줄이는 두 4×4 축소 블록이 가중치를 공유하는지
- Fig. 7의 DMQA 도식에서 4×4 확장 뒤에 그려진 1×1 합성곱이 식 (12)의 $\mathrm{EP}$에 포함되는지

따라서 텐서 크기와 이 세부는 공개 코드를 기준으로 맞춰야 한다.

## Laplace-VQVAE를 고정하는 2단계 학습과 λ1·λ2 표기 불일치

학습은 두 단계로 나뉜다.

1. Laplace-VQVAE를 Adam으로 100 에폭 학습한다.
2. Laplace-VQVAE의 가중치를 고정하고, MQFormer를 AdamW로 400 에폭 학습한다.

두 하위 네트워크 모두 무작위로 자른 256×256 패치로 학습하고, 가로·세로 무작위 뒤집기를 적용한다. 검증 영상은 중앙을 256×256으로 자른다. 두 학습률은 $2\times10^{-4}$에서 $1\times10^{-6}$까지 코사인 어닐링(cosine annealing)으로 줄인다. 2단계에서는 Laplace-VQVAE가 고정되어 있으므로, MQFormer는 이미 만들어진 거친 마스크를 그대로 입력으로 받는다.

MQFormer는 세 손실로 학습한다. Charbonnier 손실 $\mathcal{L}_{\mathrm{char}}$ [39], VGG19 기반 지각 손실 $\mathcal{L}_{\mathrm{per}}$ [40], 그리고 다음의 경계 손실 $\mathcal{L}_{\mathrm{edge}}$다.

$$\mathcal{L}_{\mathrm{edge}} = \frac{1}{N}\sum_{i=1}^{N}\sqrt{\big\|\Delta(I_{\mathrm{pred}}) - \Delta(I_{\mathrm{clean}})\big\|^2 + \varepsilon^2} \tag{14}$$

$$\mathcal{L}_{\mathrm{MQFormer}} = \mathcal{L}_{\mathrm{char}} + \lambda_1\times\mathcal{L}_{\mathrm{per}} + \lambda_2\times\mathcal{L}_{\mathrm{edge}} \tag{15}$$

$\varepsilon=10^{-5}$의 역할을 보려면 경계 성분의 차이를 $d=\|\Delta(I_{\mathrm{pred}})-\Delta(I_{\mathrm{clean}})\|$로 둔다. $\sqrt{d^2+\varepsilon^2}$을 $d$로 미분하면 $d/\sqrt{d^2+\varepsilon^2}$이다. 이 도함수는 $d=0$에서도 정의된다. 또 $d\gg\varepsilon$이면 함수값이 $d$에 가까워진다. 즉 이 손실은 오차가 거의 0인 곳에서만 함수를 매끄럽게 만들고, 나머지 구간에서는 경계 성분 차이의 노름처럼 동작한다.

식 (14)의 기호는 구현할 때 주의해야 한다.

- $I_{\mathrm{pred}}$는 네트워크 출력이고, $I_{\mathrm{clean}}$은 정답 영상이다. 반면 식 (3)·(7)에서는 $I_{\mathrm{clean}}$이 네트워크 출력을 가리켰다.
- $\Delta(\cdot)$는 Edge Loss라는 이름으로 보아 경계 성분을 뽑는 연산이지만, 식과 함께 정의되지 않았다.
- $N$이 픽셀 수인지 배치 크기인지 적혀 있지 않다.

손실 가중치에 대해 학습 절은 "일반적으로 $\lambda_1=0.1$, $\lambda_2=0.05$"라고 쓴다. 그런데 손실 가중치 민감도 실험(표 V)은 다른 기준점에서 출발한다. 먼저 $\lambda_2=0.1$로 고정한 채 $\lambda_1$을 0.025와 0.1로 바꾼다. 그다음 $\lambda_1=0.05$로 고정한 채 $\lambda_2$를 0.05와 0.2로 바꾼다.

| $\lambda_1$ | $\lambda_2$ | PSNR(↑) | SSIM(↑) |
|---|---|---|---|
| 0.025 | 0.1 | 29.275 | 0.927 |
| 0.1 | 0.1 | 29.248 | 0.926 |
| 0.05 | 0.05 | 29.047 | 0.924 |
| 0.05 | 0.2 | 29.242 | 0.927 |
| 0.05 | 0.1 | 29.279 | 0.927 |

논문은 표 V를 근거로 자신들의 설정이 가장 좋다고 쓴다. 표에서 가장 높은 값은 $\lambda_1=0.05$, $\lambda_2=0.1$의 29.279다. 반면 학습 절의 조합($\lambda_1=0.1$, $\lambda_2=0.05$)은 표 V에 없다. 표 V 안의 차이도 작다. 최고값 29.279와 $\lambda_1=0.025$의 29.275는 소수점 셋째 자리에서 갈린다. 가장 낮은 값은 $\lambda_2=0.05$ 조합의 29.047이다.

> 표 I의 결과가 학습 절의 조합으로 학습된 것인지, 표 V의 최고값 조합으로 학습된 것인지는 본문만으로 판단할 수 없다. 재현할 때는 공개 코드의 설정을 확인해야 한다.
{: .prompt-warning }

## 여섯 합성 평가 설정에서 2.181M 모델의 화질과 실행 시간

평가에 쓴 데이터셋은 다음과 같다.

- **Snow100K**: 최초의 제설 데이터셋이다. 큰 눈송이를 담은 부분인 Snow100K-L은 별도 설정으로 평가한다.
- **SRRS**: 베일링 효과(veiling effect)를 담고 있다.
- **CSD**: SRRS에 눈 줄기(snow streak)를 더했다.
- **SnowKITTI2012·SnowCityScapes**: 거리 장면 데이터셋이다.

각 합성 데이터셋에서 학습 영상은 무작위로 일부를 뽑고, 평가 영상은 무작위로 1200장을 뽑는다. 실제 학습·테스트 장수는 표 I의 괄호 안 값이다. 지표는 PSNR, SSIM, MAE, LPIPS다. 실험은 12GB 메모리의 NVIDIA RTX TITAN X GPU 4장을 단 서버에서 PyTorch로 수행했다.

비교 방법은 DesnowNet(TIP'18), JSTASR(ECCV'20), HDCWNet(ICCV'21), DDMSNet(TIP'21), TKL(CVPR'22)이다. 모두 원저자가 공개한 코드를 썼다. 이 중 두 방법은 평가 조건이 다르다.

- **DesnowNet**: 학습에 마스크가 필요한데 SnowKitti2012·SnowCityScapes에는 마스크가 없다. 그래서 Snow100K 사전학습 가중치로 테스트했다.
- **JSTASR**: 학습 코드 없이 SRRS 사전학습 가중치만 공개되어 있다. 그래서 모든 테스트에 이 가중치를 썼다.

따라서 JSTASR의 SRRS 외 결과는 해당 데이터셋에서 다시 학습한 결과가 아니다. DesnowNet의 두 거리 장면 결과도 마찬가지다. 이 두 방법과의 격차를 방법 자체의 차이로만 읽기는 어렵다.

| 데이터셋 (학습, 테스트) | 지표 | DesnowNet | JSTASR | HDCWNet | DDMSNet | TKL | Ours |
|---|---|---|---|---|---|---|---|
| Snow100K (10000, 1200) | PSNR/SSIM | 23.125/0.788 | 18.648/0.554 | 21.296/0.640 | 29.058/0.891 | 30.507/0.895 | 31.883/0.917 |
| | MAE/LPIPS | 100.387/0.257 | 129.854/0.437 | 156.553/0.405 | 168.364/0.103 | 106.921/0.092 | 93.999/0.085 |
| SRRS (8000, 1200) | PSNR/SSIM | 21.307/0.835 | 21.593/0.770 | 24.165/0.823 | 25.967/0.932 | 29.374/0.934 | 31.040/0.964 |
| | MAE/LPIPS | 119.795/0.290 | 178.618/0.245 | 155.091/0.263 | 136.799/0.058 | 128.530/0.050 | 119.230/0.025 |
| CSD (8000, 1200) | PSNR/SSIM | 20.632/0.777 | 20.628/0.705 | 28.669/0.892 | 24.976/0.905 | 33.351/0.954 | 32.643/0.963 |
| | MAE/LPIPS | 152.851/0.309 | 193.095/0.410 | 131.587/0.118 | 130.517/0.084 | 121.548/0.035 | 121.900/0.029 |
| SnowKitti2012 (4500, 1200) | PSNR/SSIM | 16.487/0.682 | 18.470/0.532 | 22.348/0.644 | 30.520/0.934 | 31.354/0.939 | 33.145/0.959 |
| | MAE/LPIPS | 96.785/0.353 | 143.152/0.407 | 161.180/0.344 | 112.250/0.053 | 97.869/0.058 | 81.847/0.051 |
| SnowCityScapes (6000, 1200) | PSNR/SSIM | 21.020/0.705 | 19.047/0.550 | 25.236/0.792 | 33.371/0.956 | 35.691/0.967 | 39.172/0.984 |
| | MAE/LPIPS | 79.821/0.343 | 129.134/0.419 | 188.574/0.255 | 105.535/0.031 | 98.991/0.018 | 67.639/0.010 |
| Snow100K-L (10000, 1000) | PSNR/SSIM | 21.929/0.737 | 17.925/0.520 | 20.883/0.618 | 27.018/0.849 | 28.368/0.863 | 29.705/0.890 |
| | MAE/LPIPS | 92.829/0.306 | 107.352/0.471 | 143.796/0.429 | 135.532/0.141 | 113.583/0.117 | 103.560/0.097 |
| 파라미터 (M) | | 26.151 | 83.347 | 18.958 | 229.454 | 28.712 | 2.181 |
| 실행 시간 (s) | | 2.992 | 0.356 | 0.141 | 0.554 | 0.051 | 0.042 |

PSNR·SSIM은 높을수록, MAE·LPIPS는 낮을수록 좋다. 지표별로 보면 다음과 같다.

- **SSIM·LPIPS**: 여섯 설정 모두에서 LMQFormer가 가장 좋다.
- **PSNR**: 다섯 설정에서 LMQFormer가 가장 높다. CSD에서는 TKL(33.351)이 LMQFormer(32.643)보다 높다.
- **MAE**: CSD에서는 TKL(121.548)이 LMQFormer(121.900)보다 낮다. Snow100K-L에서는 DesnowNet(92.829)이 LMQFormer(103.560)보다 낮다.

논문은 Snow100K에서 LMQFormer의 PSNR 31.883이 TKL의 30.507보다 "4.5% 높다"고 표현한다. 큰 눈송이(Snow100K-L)와 베일링 효과(SRRS·CSD)가 있는 설정에 대해서는 "우수하거나 비슷한" 성능이라고 정리한다. 위의 역전 사례는 모두 이 설정에서 나온다.

MAE 열의 순위는 PSNR과 자주 어긋난다. 예를 들어 Snow100K에서 DDMSNet의 PSNR은 29.058로 DesnowNet(23.125)보다 높다. 그런데 MAE는 168.364로 DesnowNet(100.387)보다 크다. 평가 절에는 MAE를 어떤 화소 범위로 계산했는지 적혀 있지 않다. 그래서 이 열은 같은 표 안에서 순위를 비교하는 이상으로 해석하기 어렵다.

모델 크기와 속도의 비교는 논문이 직접 계산해 제시한다.

- **파라미터**: 2.181M은 두 번째로 적은 HDCWNet(18.958M)의 11.5%이고, DDMSNet(229.454M)의 0.95%다. Laplace-VQVAE만의 파라미터는 IV-A절에서 157K로 따로 보고된다.
- **실행 시간**: 0.042초다. 두 번째로 빠른 TKL(0.051초)보다 1.21배, 가장 느린 DesnowNet(2.992초)보다 71.24배 빠르다.

실행 시간이 어떤 해상도의 영상 한 장을 기준으로 한 값인지는 표 I와 평가 절에 적혀 있지 않다. GPU를 몇 장 썼는지도 나와 있지 않다. 다른 하드웨어로 옮길 때는 측정 조건을 다시 맞춰야 한다.

정성 비교에서 논문은 다음과 같이 평가한다. 합성 영상(Fig. 8)에서 DesnowNet과 JSTASR는 원본을 크게 손상시킨다. DDMSNet은 색과 선명도를 일부 잃고, HDCWNet은 세부에 복원 흔적을 남긴다. 큰 눈송이와 베일링 효과(Fig. 9)는 다른 방법들이 완전히 지우지 못하지만 LMQFormer는 제거한다고 쓴다.

## 마스크를 뺀 MQTM·CACM의 성능 하락과 쿼리 개수 8

MQFormer 설계의 기여는 표 III에서 비교한다. ablation 설정은 표 II와 같다(Snow100K, $2\times10^5$ 반복).

| 설정 | 구성 | PSNR(↑) | SSIM(↑) |
|---|---|---|---|
| H-En w/o Mask | 하이브리드 디코더와 같은 구조의 단일 인코더, 마스크 없음 | 27.771 | 0.895 |
| P-En w/o Mask | 트랜스포머·합성곱 병렬 인코더, 마스크 없음 | 28.745 | 0.923 |
| P-En + M C w/o Mask | 병렬 인코더에서 ViT 모듈 [44]을 MQTM으로 바꾸고, 합성곱 모듈에 MLP·BatchNorm을 더해 CACM으로 구성, 마스크 없음 | 28.371 | 0.919 |
| P-En + M C w/ Mask (Ours) | 전체 구조, 거친 마스크 사용 | 29.014 | 0.931 |

병렬 인코더로 바꾸면 PSNR이 27.771에서 28.745로 오른다. 그런데 마스크 없이 MQTM·CACM을 넣으면 PSNR은 28.745에서 28.371로, SSIM은 0.923에서 0.919로 내려간다. 여기에 거친 마스크를 넣은 전체 구조가 되어서야 PSNR이 29.014로 가장 높아진다. 논문은 각 설계가 성능에 기여했다고 정리한다. 표에서 직접 읽히는 것은 마스크가 없을 때 MQTM·CACM이 병렬 인코더보다 낮은 성능을 낸다는 점이다.

마스크를 넣되 MQTM·CACM을 쓰지 않는 설정은 표 III에 없다. 그래서 P-En w/o Mask(28.745)에서 전체 구조(29.014)까지의 개선을 마스크와 모듈 각각의 몫으로 나눌 수는 없다. 표 III에는 파라미터 열도 없으므로, 마스크 없는 설정의 하락이 경량화의 대가인지도 이 표로는 판단할 수 없다. 정성 비교는 논문 Fig. 12에 있고, MQTM 전후의 특징 맵은 Fig. 13(b)(c)에 있다.

쿼리 개수의 효과는 표 IV에서 본다.

| 쿼리 수 | 4 Q | 16 Q | Original Q | 8 Q (Ours) |
|---|---|---|---|---|
| PSNR(↑) | 28.767 | 28.708 | 28.823 | 29.014 |
| SSIM(↑) | 0.924 | 0.918 | 0.924 | 0.931 |

논문은 쿼리 수가 적을수록 성능이 조금 오른다고 쓴다. 하지만 표의 경향은 단조적이지 않다. 4개(28.767)는 8개(29.014)보다 낮다. 줄이지 않은 원래 개수(28.823)는 4개와 16개보다 높다. 따라서 8은 Snow100K에서 실험으로 고른 값으로 읽는 것이 맞다. 원래 개수가 정확히 몇인지는 본문에 숫자로 나오지 않는다.

논문은 Fig. 13(e)에서 각 쿼리가 집중된(concentrated) 특징 맵을 학습했다고 관찰하고, 이를 설계 개념이 확인된 결과로 해석한다. 쿼리를 정해진 수의 마스크 필터로 보고 어텐션을 눈 영역에 모은다는 개념이다.

## 실세계 눈 영상과 평가 조건에서 남는 검증 범위

실세계 일반화의 근거는 Snow100K 실세계 데이터셋(1329장)에서 고른 영상의 정성 비교(논문 Fig. 10)다. 논문의 평가에 따르면 다른 방법들은 세부를 잃고 복원 흔적을 남기지만, LMQFormer에는 복원 흔적이 거의 없다. 논문은 이를 일반화 성능의 근거로 든다. 이 비교는 그림으로만 이루어지며, 실세계 영상에 대한 정량 지표는 표 I에 없다.

설계 판단의 근거도 범위가 제한되어 있다. 다음 네 비교는 모두 Snow100K 하나에서 $2\times10^5$ 반복 학습한 결과이고, 설정마다 단일 수치만 보고한다.

- Laplace-VQVAE 구성(표 II)
- MQFormer 구성(표 III)
- 쿼리 수(표 IV)
- 손실 가중치(표 V)

다른 데이터셋에서도 같은 선택이 최적인지는 이 표들로 확인되지 않는다.

라플라스 연산이 식 (4)의 상대 엔트로피를 줄인다는 주장은 실험으로 따로 분리되어 있지 않다. 본문이 드는 직접 근거는 Fig. 3의 시각 비교다. Fig. 4에는 라플라스 연산 전후와 거친 마스크의 히스토그램이 그려져 있지만, 엔트로피나 상대 엔트로피를 수치로 측정한 결과는 없다. 표 II는 Laplace-VQVAE 안에서 백본·커널·어텐션을 바꾼 비교로, 라플라스 필터의 유무는 비교 항목에 없다. 표 III은 거친 마스크 전체를 넣고 빼는 비교다. 따라서 두 표의 성능 차이를 라플라스 연산이 엔트로피를 낮춘 효과로 읽을 수는 없다. 표 III이 보여 주는 것은 거친 마스크를 함께 사용한 구조 전체의 효과까지다.

실험은 제설 데이터셋에 한정된다. 논문은 관련 연구에서 비·안개·저조도·수중 영상 복원을 함께 언급하지만, 출발점은 눈과 비가 시각적으로 다르다는 점이었다. 라플라스 사전이 다른 열화에서도 거친 마스크 역할을 하는지는 이 논문의 실험 범위 밖이다.
