---
title: "Plug & Play Generative Networks: Conditional Iterative Generation of Images in Latent Space"
seo_title: "PPGN 논문 리뷰: 잠재 공간에서 반복 생성하는 조건부 이미지"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/plug-play-generative-networks-conditional-iterat/
categories:
  - AI
  - Paper Review
tags: [paper-review, generative-model, activation-maximization, langevin-sampling, denoising-autoencoder]
description: "DGN-AM의 잠재 코드 최적화에 DAE로 학습한 사전분포를 더하고, 활성화 최대화를 근사 Langevin 샘플링으로 재해석한 PPGN을 정리한다. 다섯 가지 사전분포 구성의 비교와 조건 네트워크 교체 실험을 함께 다룬다."
related: [alexnet, ncsn, auto-encoding-variational-bayes, conditional-image-generation-with-pixelcnn-decod]
paper:
  authors: "Anh Nguyen, Jeff Clune, Yoshua Bengio, Alexey Dosovitskiy, Jason Yosinski"
  venue: "CVPR 2017"
  presentation: "Spotlight"
  institutions: ["University of Wyoming", "Uber AI Labs", "Mila", "University of Freiburg"]
  notable_authors: ["Alexey Dosovitskiy", "Yoshua Bengio"]
  code: "http://EvolvingAI.org/ppgn"
---

이 논문은 DGN-AM에 학습된 잠재 코드 사전분포 $p(h)$를 더해 샘플의 품질과 다양성을 함께 높인다. DGN-AM은 사전학습 분류기의 뉴런을 강하게 활성화하는 이미지를 생성기의 잠재 공간에서 찾는 방법이다. 저자들은 활성화 최대화 계열 방법을, 에너지 함수가 사전분포 항과 조건 항의 합인 에너지 기반 모델(energy-based model)에서 근사 Metropolis-adjusted Langevin 샘플링을 하는 것으로 통합해 해석한다. 이 틀에서 다양한 이미지를 그리는 생성기 G와 무엇을 그릴지 정하는 교체 가능한 조건 네트워크 C로 이루어진 모델 부류를 PPGN(Plug and Play Generative Networks)이라 부르고, 사전분포 항을 바꾼 다섯 가지 구성을 비교한다. 가장 좋은 변형은 ImageNet 1000개 클래스 전체에 대해 227×227 이미지를 만든다. C를 MIT Places 분류기나 이미지 캡셔닝 네트워크로 바꾸거나, 출력 클래스 대신 은닉 뉴런이나 이미지 일부를 조건으로 걸어 다른 조건의 생성도 수행한다.

## 같은 카둔 구도로 수렴하는 DGN-AM

논문은 당시 이미지 생성 모델의 과제로 세 가지를 든다. 첫째는 고해상도의 사실적인 이미지다. 둘째는 얼굴이나 침실 같은 한두 종류가 아니라 ImageNet 1000개 클래스처럼 폭넓은 이미지를 다루는 생성기다. 셋째는 데이터 분포의 일부만이 아니라 데이터셋 전체의 다양성을 따라가는 샘플이다. 32×32 같은 저해상도에서 잘 동작하는 모델도 128×128 이상에서는 전역적으로 일관된 이미지를 만들기 어렵고, ImageNet처럼 변이가 큰 데이터셋에서 특히 그렇다. 저자들은 그 원인으로 학습의 어려움과 계산량이 큰 샘플링 절차 등을 꼽는다.

DGN-AM(Deep Generator Network-based Activation Maximization)은 고해상도에서 품질 높은 이미지를 만든 선행 방법이다. 활성화 최대화(activation maximization)는 목표 뉴런을 최대로 활성화하는 합성 입력을 최적화로 찾아, 그 뉴런이 무엇을 검출하도록 학습됐는지 보는 기법이다. DGN-AM은 픽셀 대신 생성기 G의 입력 코드 h를 최적화한다. G는 사전학습 분류기 E가 추출한 압축 특징에서 이미지를 복원하도록 학습된다. 생성 단계에서는 G(h)가 다른 분류기 C(E와 같을 필요는 없다)의 목표 뉴런을 강하게 활성화하도록 h를 찾는다. G를 다시 학습하지 않고 C를 바꿔 끼울 수 있다. 예를 들어 ImageNet으로 학습한 G에 MIT Places 분류기를 붙이면 볼룸, 감방, 피크닉 장소처럼 G가 학습 때 보지 못한 종류의 이미지가 나온다.

문제는 다양성이다. ImageNet 분류기의 "cardoon" 클래스 뉴런을 조건으로 주면 꽃 두세 송이를 조금씩 다른 각도에서 본 정도의 변화만 생기고, 녹색 배경 앞에 식물 하나를 클로즈업한 구도는 대체로 같다(원문 Fig. 2b). 이 샘플들은 해당 뉴런을 가장 강하게 활성화하는 실제 학습 이미지 상위 9장과 닮았다(Fig. 2a). 반면 같은 클래스에서 무작위로 뽑은 실제 이미지는 더 다양하다(Fig. 2c). 논문은 무작위 초기화를 바꿔도 최적화가 같은 모드로 수렴하는 현상이 활성화 최대화에서 흔하다고 쓴다. PPGN은 잠재 코드에 사전분포를 더해, 최적화가 사실적인 이미지의 매니폴드를 따라 움직이도록 만든다(Fig. 2d).

## p(x)·p(y|x)의 두 기울기로 쓴 MALA-approx 갱신식

출발점은 Metropolis-adjusted Langevin algorithm(MALA)이다. MALA로는 정상분포(stationary distribution)가 주어진 분포 $p(x)$를 근사하는 MCMC 샘플러를 정의할 수 있다. 논문은 그 변형을 MALA-approx라 부르고 다음 전이 연산자를 쓴다.

$$x_{t+1} = x_t + \epsilon_{12}\nabla \log p(x_t) + N(0, \epsilon_3^2) \tag{1}$$

$N(0,\epsilon_3^2)$은 그 분포에서 뽑은 표본을 가리킨다. $\epsilon_{12}$는 뒤에서 $\epsilon_1$과 $\epsilon_2$로 나눌 것을 염두에 둔 하나의 스텝 크기다. 전체 유도는 보충자료 Sec. S6에 있다.

샘플링 대상은 이미지 모델과 분류 모델로 분해한 결합분포다.

$$p(x, y) = p(x)\,p(y \mid x) \tag{2}$$

논문은 이 식을 전문가 곱(product of experts)으로 읽는다. 각 전문가가 소프트 제약 하나의 만족 여부를 판정한다는 뜻이다. $p(y\mid x)$는 "cardoon으로 분류될 것" 같은 조건을 정한다. $p(x)$는 고차원 이미지 공간에서 탐색이 이미지 분포의 매니폴드 안에 머물게 한다. $p(x)$가 없으면 사람은 알아볼 수 없는데 $p(y\mid x)$는 높은 fooling 예제에 도달할 수 있다.

y는 범주형이어서 x와 함께 Langevin 방식으로 갱신하기에 맞지 않는다. 데이터의 y는 원-핫이고 모델 출력도 그에 가깝기를 기대한다. 그러면 클래스가 다른 $(x, y)$ 쌍 사이에 우도가 작거나 0인 넓은 영역이 생기고, 국소적인 점프로는 이 영역을 건너기 어렵다(원문 각주 3). 그래서 논문은 y를 내부 샘플링 루프 밖에서 샘플링하거나 직접 고른 클래스 $y_c$로 고정하고 조건부 분포를 샘플링한다.

$$
\begin{aligned}
p(x \mid y = y_c) &= p(x)\,p(y = y_c \mid x)/p(y = y_c) \\
&\propto p(x)\,p(y = y_c \mid x)
\end{aligned} \tag{3}
$$

$p(y=y_c)$는 x와 무관하므로 x에 대한 로그 기울기를 취하면 사라진다. 식 (3)에 MALA-approx를 적용하면 정규화 상수를 계산하지 않고도 사전분포와 분류기의 로그 기울기 합만으로 갱신이 정해진다.

$$
\begin{aligned}
x_{t+1} &= x_t + \epsilon_{12}\nabla \log p(x_t \mid y = y_c) + N(0, \epsilon_3^2) \\
&= x_t + \epsilon_{12}\nabla \log p(x_t) + \epsilon_{12}\nabla \log p(y = y_c \mid x_t) + N(0, \epsilon_3^2)
\end{aligned} \tag{4}
$$

두 기울기 항의 계수를 분리한 식 (5)가 이후 모든 변형의 기준식이다. 저자들은 계수를 분리했을 때 실험적으로 더 잘 동작했다고 밝힌다.

$$x_{t+1} = x_t + \epsilon_1 \frac{\partial \log p(x_t)}{\partial x_t} + \epsilon_2 \frac{\partial \log p(y = y_c \mid x_t)}{\partial x_t} + N(0, \epsilon_3^2) \tag{5}$$

| 항 | 갱신에서 하는 일 |
|---|---|
| $\epsilon_1$ 항 | 현재 이미지를 클래스와 무관한 "일반적인 이미지" 쪽으로 옮긴다 |
| $\epsilon_2$ 항 | 분류기가 선택한 클래스에 더 높은 확신을 내는 쪽으로 옮긴다. $p(y=y_c\mid x_t)$는 보통 AlexNet이나 VGG 같은 convnet의 softmax 출력이다 |
| $\epsilon_3$ 항 | 작은 노이즈를 더해 탐색 공간을 돌아다니게 하고, 샘플 다양성을 높인다 |

원문에 있는 정리는 아니지만, $\epsilon_2 \neq 0$일 때 식 (5)의 두 기울기 항을 $\epsilon_2$로 묶어 쓰면 계수 분리의 의미가 보인다.

$$\epsilon_1 \nabla \log p(x) + \epsilon_2 \nabla \log p(y=y_c\mid x) = \epsilon_2 \nabla \log\!\left[p(x)^{\epsilon_1/\epsilon_2}\, p(y=y_c\mid x)\right]$$

노이즈를 뺀 이동 방향은 사전분포에 $\epsilon_1/\epsilon_2$의 지수 가중을 준 곱의 로그 기울기와 같다. 이 비율이 커질수록 클래스 조건보다 "이미지다움" 쪽 기울기가 우세해진다. 뒤에서 다룰 Noiseless Joint PPGN-h에서 $\epsilon_1$을 키우면 샘플이 클래스 특유의 모습을 잃고 일반적인 이미지 쪽으로 끌려간다는 관찰(Fig. S23)이 있는데, 이 식은 그 관찰과 같은 방향의 해석을 준다.

논문은 기각 단계(reject step)를 빼서 생기는 오차를 제외하면, $\epsilon$을 적절히 고를 때 식 (5) 샘플러의 정상분포가 적절한 분포로 수렴한다고 쓴다. 이 틀에서는 기존 방법을 $\epsilon$ 설정으로 표현할 수 있다. 이미지 사전분포가 없는 방법은 $(\epsilon_1,\epsilon_2,\epsilon_3)=(0,1,0)$에 해당하며, 적대적 예제나 fooling 예제를 낳는다. 샘플링 중 L2 decay를 쓰는 방법은 가우시안 $p(x)$ 사전분포에 $(\lambda,1,0)$을 쓴 것에 해당한다. 두 방법 모두 노이즈 항이 없어서 샘플 다양성을 희생한다. 다른 대표 방법의 해석은 Sec. S7에 있다.

## DAE 재구성 잔차 R(x) − x로 근사한 ∇log p(x)

기존 방법들은 이미지 공간이나 생성기 잠재 공간에서 샘플링할 때 수작업으로 설계한 사전분포를 쓰는 경우가 많았다. 논문은 그 대신 디노이징 오토인코더(denoising autoencoder, DAE)로 명시적으로 학습한 사전분포 네 가지를 실험한다. DAE로는 $p(x)$ 값을 직접 계산할 수 없다. 하지만 분산 $\sigma^2$의 가우시안 노이즈로 학습하면 로그 확률의 기울기를 근사할 수 있다. 용량과 학습 시간이 충분하면 $\sigma \to 0$ 극한에서 이 근사는 정확해진다.

$$\frac{\partial \log p(x)}{\partial x} \approx \frac{R_x(x) - x}{\sigma^2} \tag{6}$$

$R_x$는 x 공간의 재구성 함수, 즉 인코더와 디코더를 이은 DAE다. $R_x(x)$는 x를 넣었을 때 나오는 "디노이즈된" 출력이다. 잔차 $R_x(x)-x$는 현재 점에서 디노이즈된 점으로 향하는 벡터이고, 식 (6)은 이 방향이 로그 밀도가 커지는 방향을 근사한다는 뜻이다. 따라서 이 잔차를 식 (5)의 $\epsilon_1$ 항 자리에 넣을 수 있다. $\sigma^2$를 $\epsilon_1$에 흡수하면 다음 갱신식이 된다.

$$x_{t+1} = x_t + \epsilon_1\left(R_x(x_t) - x_t\right) + \epsilon_2 \frac{\partial \log p(y = y_c \mid x_t)}{\partial x_t} + N(0, \epsilon_3^2) \tag{7}$$

흡수 과정을 따라가면 식 (7)의 $\epsilon_1$은 식 (5)의 $\epsilon_1$을 $\sigma^2$로 나눈 값이다. 그러므로 같은 $\epsilon_1$ 값이라도 DAE를 어떤 노이즈 수준으로 학습했는지에 따라 사전분포 항의 실제 가중치가 달라지고, DAE를 바꾸면 $\epsilon_1$도 다시 맞춰야 한다고 해석할 수 있다. 식 (6)은 극한에서 성립하는 성질이므로, 유한한 $\sigma$로 학습한 DAE의 잔차는 어디까지나 근사 기울기다.

첫 번째 변형인 PPGN-x는 이미지 x에 대한 DAE로 $p(x)$를 직접 모델링하고 식 (7)로 샘플링한다(Fig. 3a). 저자들이 예상한 두 문제가 그대로 나타났다. 데이터 분포를 잘 모델링하지 못했고, 체인의 혼합(mixing), 즉 체인이 분포의 여러 영역을 오가는 속도가 느렸다. 세부 결과는 Sec. S11에 있다.

## 픽셀 대신 AlexNet fc6 코드 h에서 움직이는 DGN-AM

논문은 PPGN-x의 느린 mixing이 상위 층 표현에서 mixing하면 공간을 더 빨리 탐색한다는 기존 관찰과 일치한다고 본다. 그래서 잠재변수 h를 두어 $p(x)=\int_h p(h)\,p(x\mid h)\,dh$로 재매개변수화하고, 차원이 더 낮은 h 공간에서 샘플링한다. 비슷한 접근을 쓴 선행 연구들은 $p(h)$를 수작업으로 설계하는 경우가 많았고, DGN-AM도 그중 하나다. 저자들은 비교를 위해 먼저 DGN-AM의 결과를 재현한다.

h는 ImageNet 1000클래스로 사전학습한 [AlexNet](/posts/alexnet/)의 첫 번째 완전연결층 fc6에서 뽑은 특징이다. 인코더 E는 이 AlexNet을 이미지 x에서 pool5 특징 $h_1$을 거쳐 fc6 특징 h까지 잘라 쓴 것이다(Fig. 3f의 $E_1$, $E_2$). G는 업컨볼루션(upconvolution, "deconvolution") 층 9개와 완전연결층 3개로 이루어지며, Dosovitskiy & Brox의 방법을 따라 세 손실로 학습한다.

- 이미지 L2 재구성 손실
- GAN 손실. 판별기 D를 함께 학습해 실제 이미지 x와 생성 이미지 G(h)를 구별하게 한다
- 인코더 특징 공간 $h_1$에서의 L2 손실. 생성 이미지가 고수준 특징 공간에서 실제 이미지와 맞도록 만든다. 논문은 이를 "feature matching"이라 부르고, perceptual similarity나 moment matching의 한 형태로도 불린다고 적는다

DGN-AM의 방향 그래프 모델은 $h \to x \to y$이고, 결합분포는 다음과 같이 분해된다.

$$p(h, x, y) = p(h)\,p(x \mid h)\,p(y \mid x) \tag{8}$$

$p(x\mid h)$는 G가 모델링하고, $p(y\mid x)$는 이 경우 AlexNet 분류기 C가 모델링한다. $p(h)$는 h 공간의 L2 decay로 구현한 암묵적인 단봉(unimodal) 가우시안이다. x는 결정적 변수 $x=G(h)$이므로 모델은 다음과 같이 줄어든다. 여기서 $p(y\mid h)$는 $p(y\mid x=G(h))$이다.

$$p(h, y) = p(h)\,p(y \mid h) \tag{9}$$

식 (5)를 h 공간에 쓰고, 평균 0의 가우시안 $p(h)$에 $(\epsilon_1,\epsilon_2,\epsilon_3)=(\lambda,1,0)$을 넣는다. 가우시안 상수를 $\lambda$에 흡수하면 DGN-AM의 노이즈 없는 갱신식이 된다.

$$
\begin{aligned}
h_{t+1} &= (1 - \lambda)h_t + \epsilon_2 \frac{\partial \log p(y = y_c \mid h_t)}{\partial h_t} \\
&= (1 - \lambda)h_t + \epsilon_2 \frac{\partial \log C_c(G(h_t))}{\partial G(h_t)} \frac{\partial G(h_t)}{\partial h_t}
\end{aligned} \tag{10}
$$

원문은 상수를 $\lambda$에 흡수했다고만 쓰므로, 분산을 보조 기호 $s^2$로 두고 첫 항을 따라가 본다. L2 decay에 대응하는 평균 0의 등방 가우시안 $p(h)\propto\exp(-\lVert h\rVert^2/2s^2)$에서 $\partial\log p(h)/\partial h=-h/s^2$이므로, 사전분포 항을 더한 결과는 $h_t+\epsilon_1(-h_t/s^2)=(1-\epsilon_1/s^2)h_t$다. 계수 $\epsilon_1/s^2$를 하나로 묶어 $\lambda$로 쓰면 식 (10)의 첫 항이 된다. 이 사전분포는 매 스텝 코드를 원점 쪽으로 일정 비율 줄이는 일만 하며, 원점 주변의 모드 하나만 표현한다.

둘째 줄은 연쇄법칙이다. $C_c(\cdot)$는 클래스 $y_c$에 해당하는 출력 유닛이다. 계산은 h를 G와 C에 차례로 통과시켜 조건 클래스 c의 출력까지 순전파하고, 같은 경로로 h까지 역전파하는 것이다. 모든 항이 한 번의 순전파·역전파로 계산되며, 마지막 h를 G에 통과시킨 결과가 이미지 샘플이다. 저자들은 이 틀에서 DGN-AM의 원래 결과를 재현했고, 무작위 초기화를 바꿔도 같은 모드로 수렴하는 문제(Fig. 2b)도 그대로 나타났다. 여러 스텝을 진행한 뒤에도 같은 이미지가 남을 만큼 mixing이 약하다는 점도 확인했다(Figs. S13b, S14b).

![PPGN의 다섯 가지 구성과 AlexNet 인코더, 캡션 조건 구성을 그린 도식](/assets/img/posts/plug-play-generative-networks-conditional-iterat/figure3.png){: w="800" }
_그림 1. 원문 Figure 3. (a) PPGN-x, (b) DGN-AM, (c) PPGN-h, (d) Joint PPGN-h, (e) Noiseless Joint PPGN-h, (f) 인코더 E로 쓰는 AlexNet(pool5, fc6), (g) 캡션 조건. 빨간 화살표는 조건 항, 검은 화살표는 사전분포 항의 기울기 경로다._

## MLP DAE에서 G·E 결합 DAE로 옮겨 간 p(h) 사전분포

DGN-AM 이후의 변형들은 식 (10)의 $-\lambda h_t$ 자리에 학습된 사전분포를 넣는다. 다섯 구성의 샘플링 설정은 다음과 같다.

| 구성 | 샘플링 변수 | $\epsilon_1$ 항의 사전분포 | $(\epsilon_1, \epsilon_2, \epsilon_3)$ |
|---|---|---|---|
| PPGN-x (Fig. 3a) | 이미지 x | 픽셀 공간 DAE $R_x$ | 본문 미기재 |
| DGN-AM (Fig. 3b) | fc6 코드 h | L2 decay, $-\lambda h_t$ | $(\lambda, 1, 0)$ |
| PPGN-h (Fig. 3c) | h | 7층 MLP DAE $R_h$ | $(10^{-5}, 1, 10^{-5})$ |
| Joint PPGN-h (Fig. 3d) | h (노이즈는 h·$h_1$·x에) | 노이즈와 재구성 손실로 다시 학습한 G와 고정된 E의 h→x→h 경로 | $(10^{-5}, 1)$, 노이즈는 학습 때와 같은 양 |
| Noiseless Joint PPGN-h (Fig. 3e) | h | 노이즈 없이 세 손실로 학습한 G와 고정된 E의 h→x→h 경로 | $(10^{-5}, 1, 10^{-17})$ |

PPGN-h는 DGN-AM의 느린 mixing을 겨냥해 h 위에 7층 완전연결 DAE $R_h$를 학습하고 이를 사전분포로 쓴다. 원문이 밝힌 층 크기는 차례로 4096−2048−1024−500−1024−2048−4096이다. 갱신식은 식 (10)에 세 $\epsilon$ 항을 모두 넣은 형태다.

$$
\begin{aligned}
h_{t+1} &= h_t + \epsilon_1(R_h(h_t) - h_t) + \epsilon_2 \frac{\partial \log C_c(G(h_t))}{\partial G(h_t)} \frac{\partial G(h_t)}{\partial h_t} \\
&\quad + N(0, \epsilon_3^2)
\end{aligned} \tag{11}
$$

$R_h(h_t)$는 $h_t$를 DAE로 인코딩한 뒤 디코딩한 값이다. $\epsilon_2$ 항은 앞에서와 같이 G와 C를 지나는 순전파·역전파로 구한다. 노이즈는 DAE 학습 때와 같은 양을 h에 더하며, 논문은 인코딩·디코딩 전에 더해도 동등하다고 쓴다. 각주에서는 더 빠른 mixing이나 더 안정적인 샘플이 필요하면 $\epsilon_1$과 $\epsilon_3$를 함께 키우거나 줄일 수 있으며, 이 실험에서는 둘 다 $10^{-5}$로 낮췄다고 밝힌다. 이 설정에서 체인은 PPGN-x보다 빠르게 mixing되어 연속 샘플이 정성적으로 더 달라졌다. 그러나 샘플 자체는 DGN-AM과 비슷했고 품질과 다양성은 여전히 부족했다. 저자들은 DAE가 학습한 $p(h)$가 부실하기 때문이라는 가설을 제시한다.

저자들은 PPGN-h의 결과를 단순한 MLP DAE가 fc6 특징 분포를 잘 모델링하지 못했다는 신호로 읽고, 가능한 이유로 DAE가 일반적으로 어려운 제약 없는 밀도 추정 문제를 풀어야 한다는 점을 든다. 대안은 x를 거쳐 h를 모델링하는 h→x→h DAE다. 특징 h에서 사실적인 이미지 x를 만들고 다시 h로 되돌리도록 강제하면 DAE가 h를 더 잘 모델링하리라는 직관이다. 이런 DAE를 G와 별도로 처음부터 학습할 수도 있다. 하지만 DGN-AM에서는 이미 G가 h→x를, E가 x→h를 맡으므로 둘을 이은 경로를 오토인코더로 쓸 수 있다. 논문은 이 합성을 G(E(.))로 표기한다. h→x→h 순서를 따르면 h에서 출발한 계산은 G를 먼저, E를 나중에 통과한다.

이 합성은 이론적으로 정식 h-DAE가 아니다. 두 구성요소 모두 h에 노이즈를 넣거나 h에 대한 L2 재구성 손실을 써서 학습되지 않았기 때문이다. 이를 보완하려고 저자들은 h에 노이즈를 넣고 h 재구성 손실을 추가해 G를 학습하며, x와 $h_1$(pool5 특징)에도 같은 처리를 한다. x와 $h_1$에 노이즈를 조금 넣으면 G가 더 강건해질 수 있다는 가설에 따른 선택이다. 결과적으로 DGN-AM과 같은 네트워크 구조를, 파라미터를 공유하는 세 DAE(h용, $h_1$용, x용)가 얽힌 것으로 보고 G를 다시 학습한다. E는 고정한다. G는 x, h, $h_1$에 대한 L2 재구성 손실 셋과 x에 대한 GAN 손실 하나, 모두 네 손실로 학습한다. 이것이 Joint PPGN-h다. 샘플링은 식 (11)에 $(\epsilon_1,\epsilon_2)=(10^{-5},1)$을 쓰고, h만이 아니라 h, $h_1$, x 세 변수에 학습 때와 같은 양의 노이즈를 넣는다. 이 체인은 MLP h-DAE를 쓴 PPGN-h를 포함한 앞선 모든 PPGN 구성보다 상당히 빠르게 mixing되었고 샘플 품질도 더 나았다(Figs. S13d, S14d).

## 노이즈와 fc6 재구성 손실을 뺀 Noiseless Joint PPGN-h

Joint PPGN-h에는 네 손실과 모든 변수에 넣은 노이즈가 얽혀 있어서, 어느 요소가 품질과 mixing을 만들었는지 이해하기 어렵고 다음 개선 방향도 직관적으로 잡히지 않는다. 저자들은 노이즈와 손실 두 축으로 ablation을 진행했고, 그 과정에서 더 나은 변형을 찾았다.

노이즈 축에서는 노이즈 크기를 바꾼 변형, 한 변수에만 노이즈를 넣은 변형, 여러 변수에 동시에 넣은 변형을 학습했다. 어느 쪽도 Joint PPGN-h보다 정성적으로 나은 재구성을 내지 않았다. 한편 노이즈를 전혀 넣지 않고 학습한 변형에서도 G(E(.))로 주어지는 h-오토인코더가 수축적(contractive)으로, 즉 큰 노이즈에 강건한 것으로 보였다(Fig. S16). 샘플링 중 비현실적인 코드가 나타나도 G가 사실적인 이미지로 되돌릴 수 있다는 뜻이므로 샘플링에 유리하다. 저자들은 이 성질이 생길 수 있는 이유로 세 가지를 추정한다. G와 E를 함께 학습하지 않았다는 점, h가 국소적·저수준 정보보다 전역적·고수준 정보를 담는다는 점, 그리고 적대적 손실이 x를 이미지 분포의 모드 쪽으로 밀어 h→x 대응을 다대일(many-to-one)에 가깝게 만들 수 있다는 점이다.

손실 축에서는 노이즈를 빼고 Joint PPGN-h 학습을 반복하면서 손실 조합을 바꾼다. 비교 기준은 MCMC 샘플링 없이 실제 이미지의 코드 h를 G에 통과시켜 얻은 G(h)의 품질이다. 네 손실에서 적대적 손실을 빼면 이미지가 더 흐려졌다(Fig. S8c). 특징 매칭 손실을 fc6, pool5, 둘 다의 세 경우로 비교하면 pool5가 가장 좋은 품질을 냈고(Sec. S8), 논문은 이 결과가 Dosovitskiy & Brox의 결과와 일치한다고 쓴다. 노이즈를 넣지 않으면 G에 들어가는 h는 실제 이미지의 fc6 특징 그대로이므로, h와 $h_1$에 대한 L2 재구성 손실은 생성 이미지와 실제 이미지의 fc6·pool5 특징을 맞추는 특징 매칭 손실과 같은 식이 된다. 최종 구성은 네 손실에서 fc6 쪽을 뺀 이미지 재구성 손실, 적대적 손실, pool5 특징 매칭 손실 셋이며, 원문 Fig. 3 캡션이 이 변형을 손실 하나를 덜 써서 학습한 모델로 설명하는 것과 맞는다. 이 변형이 Noiseless Joint PPGN-h이고, 원문의 Fig. 1·2와 Sec. 3.5·4의 결과는 모두 이 모델로 얻었다. 손실 목록만 보면 앞 절에서 본 DGN-AM의 G 학습 구성($h_1$이 pool5)과 같다.

샘플링은 식 (11)을 $(\epsilon_1,\epsilon_2,\epsilon_3)=(10^{-5},1,10^{-17})$로 돌린다. 논문은 제대로 된 샘플링 절차가 되려면 노이즈가 필요하다고 보면서도, 극히 작은 노이즈가 더 좋고 다양한 이미지를 냈으며 이 변형의 DAE를 노이즈 없이 학습했다는 점에서 예상할 수 있는 결과라고 설명한다. 논문에 따르면 이 처리와 DGN-AM의 차이는 학습된 $p(h)$ 사전분포의 유무뿐인데도, 체인의 mixing은 DGN-AM보다 상당히 빨랐다(Figs. S13e, S13b). 노이즈를 넣어 학습한 Joint PPGN-h와 비교하면 이미지 품질은 더 낫고 mixing은 약간 느리다(Figs. S13, S14). 샘플링 노이즈를 키우면 품질이 나빠지는 경우가 많았지만 mixing이 반드시 빨라지지는 않았다(Fig. S15). $\epsilon_1$이 작으면 mixing이 빨라졌고, 크면 샘플이 클래스 특유의 모습을 잃고 일반적인 이미지 쪽으로 끌려갔다(Fig. S23).

Noiseless Joint PPGN-h에서는 $R_h(h)$가 G 다음에 E를 통과한 출력이다. 이 정의를 식 (11)에 넣으면 샘플링 루프는 다음과 같다.

```python
# 식 (11)의 샘플링 루프를 Noiseless Joint PPGN-h 설정으로 쓴 의사코드
# G, E, C, grad_wrt, gaussian_like는 해당 연산을 가리키는 이름이다
# G: 생성기, E: 고정된 AlexNet 인코더(x -> pool5 -> fc6), C: 조건 네트워크
# c: 조건으로 거는 출력 유닛, h: fc6 코드
def sample_ppgn(h, c, n_steps, eps1=1e-5, eps2=1.0, eps3=1e-17):
    for _ in range(n_steps):
        x = G(h)                              # 두 항이 같은 순전파를 공유
        prior = E(x) - h                      # R_h(h) - h, 순전파 값만 필요
        cond = grad_wrt(h, log(C(x)[c]))      # C와 G를 거쳐 h까지 역전파
        noise = gaussian_like(h, std=eps3)    # N(0, eps3^2)
        h = h + eps1 * prior + eps2 * cond + noise
    return G(h)                               # 마지막 코드를 이미지로 변환
```

이 구조에서 구현할 때 확인할 점이 나온다. 사전분포 항 $R_h(h_t)-h_t$는 순전파 값만 쓰므로 역전파가 필요 없고, 역전파는 조건 항에만 필요하다. 두 항이 $G(h_t)$ 순전파 한 번을 공유하므로, 식 (10)의 DGN-AM 갱신과 비교해 스텝마다 더해지는 계산은 $G(h_t)$에 대한 E 순전파 한 번과 노이즈 샘플링이다. 사전분포 항의 E는 G 학습에 쓴 것과 같은 고정 인코더여야 한다고 보는 것이 자연스럽다. G는 이 E가 만든 fc6 코드를 이미지로 되돌리도록 학습됐고, $E(G(h))$를 h의 오토인코더로 보는 해석도 이 짝을 전제로 하기 때문이다. 샘플링 노이즈의 크기도 사전분포를 학습한 방식과 짝을 이룬다. 노이즈를 넣어 학습한 Joint PPGN-h는 학습 때와 같은 양을 세 변수에 넣었고, 노이즈 없이 학습한 Noiseless Joint PPGN-h에는 $\epsilon_3=10^{-17}$을 썼다.

## 10개 체인 × 200 스텝과 클래스 확률 0.97 필터로 본 다양성

저자들은 생성 모델 평가가 어렵고 널리 합의된 정량 지표가 아직 없다는 입장에서, Noiseless Joint PPGN-h의 샘플 다양성을 정성적으로 평가한다. 샘플링 체인 10개를 각각 200 스텝 돌려 샘플 2000개를 만든다. 그중 클래스 확률이 0.97 미만인 샘플을 버리고, 남은 것에서 400개를 무작위로 골라 t-SNE 격자로 배치한다(Figs. S12, S11). 따라서 격자는 필터를 통과한 샘플만 보여준다. mixing 속도는 필터 없이 한 프레임에 샘플 하나씩 담은 체인 영상으로 따로 보인다. 원문 Fig. 1은 같은 모델이 redshank, ant, monastery, volcano 네 클래스에 대해 227×227로 생성한 샘플이며, 저자들은 많은 이미지가 사진에 가깝고 클래스 안의 샘플이 다양하다고 설명한다.

정량 비교는 보충자료 Table S3에 있다. 이 표는 PPGN, AC-GAN(auxiliary classifier GAN), 실제 ImageNet 이미지를 품질 지표(Inception score, Inception accuracy)와 다양성 지표(MS-SSIM)로 비교한다.

## Noiseless Joint PPGN-h에 건 네 가지 조건: Places 장면·캡션·은닉 뉴런·인페인팅

조건 항 $p(y\mid x)$는 식 (2)에서 독립된 인자다. 그래서 G와 사전분포를 그대로 두고 C만 바꾸면 새로운 조건부 생성 모델이 된다. 아래 네 실험은 모두 Noiseless Joint PPGN-h로 수행했다. 앞의 두 실험은 C 자체를 바꾸고, 뒤의 두 실험은 C의 은닉 뉴런이나 이미지 일부를 조건으로 건다.

**MIT Places 장면 클래스.** MIT Places 데이터셋의 장면 205개 범주로 학습한 AlexNet을 C로 쓰면, ImageNet으로 학습한 G가 "alley"나 "hotel room"처럼 학습 때 본 적 없는 클래스에서도 사실적으로 보이는 이미지를 만든다(Fig. 4). DGN-AM에서도 확인된 성질이며, 두 방법을 나란히 비교한 결과는 Fig. S17에 있다.

![MIT Places 장면 클래스를 조건으로 합성한 이미지](/assets/img/posts/plug-play-generative-networks-conditional-iterat/figure4.jpg){: w="600" }
_그림 2. 원문 Figure 4. ImageNet으로 학습한 G에 MIT Places 분류기를 조건 네트워크로 붙여 생성한 장면 이미지. alley, hotel room, canyon 등 열 개 클래스다._

**캡션.** 분류기 대신 MS COCO로 학습한 이미지 캡셔닝 순환 네트워크 LRCN을 G의 출력에 붙이면 텍스트-이미지 모델이 된다(Fig. 3g). LRCN은 AlexNet의 출력 softmax 층에서 뽑은 특징을 조건으로 캡션을 생성하는 2층 LSTM이며, 이미지 x가 주어졌을 때 캡션 y의 확률이 조건 항 역할을 한다. 추가 학습 없이도 "red car"와 "blue car", "oranges"와 "a pile of oranges"처럼 캡션에 따라 달라지는 이미지를 많은 경우에 만든다. 품질은 클래스를 조건으로 줄 때보다 낮다. "people"이나 "giraffe"처럼 생성기 학습 데이터의 범주에 없는 대상에서는 고품질 이미지를 만들지 못했고, 사람은 알아볼 수 없는데 높은 점수의 캡션을 받는 fooling 이미지도 관찰됐다. 저자들은 가능한 어려움으로 세 가지를 든다. 10~15개 단어를 동시에 조건으로 걸어 단어별 기울기가 서로 충돌할 수 있다는 점, LRCN 자체가 쉽게 속는다는 점, AlexNet과 LRCN을 이은 전체 모델이 깊어 샘플링 중 기울기 전파가 약해진다는 점이다.

![캡션 문장마다 생성한 이미지 예시](/assets/img/posts/plug-play-generative-networks-conditional-iterat/figure5.jpg){: w="600" }
_그림 3. 원문 Figure 5. LRCN 캡셔닝 모델을 조건으로 붙여 생성한 이미지. 캡션마다 무작위 코드에서 시작한 3장이다._

**은닉 뉴런.** 출력 클래스 뉴런 대신 은닉 뉴런을 조건으로 걸면 Multifaceted Feature Visualization(MFV)을 수행할 수 있다. MFV는 한 뉴런을 활성화하는 입력 집합을 생성해 그 뉴런이 검출하도록 학습한 여러 측면을 드러내는 작업이다. ImageNet AlexNet의 다섯 번째 합성곱 층에서 이전 연구가 "얼굴 검출 뉴런"으로 식별한 196번 뉴런을 조건으로 쓰면 다양한 입력이 생성된다. 여러 종류의 사람 얼굴과 개 얼굴이 나오고, 집의 창문이나 살색 영역 위의 초록 머리카락처럼 얼굴과 조금만 닮은 사물도 나온다(Fig. 6). 저자들은 초록에서 이 방법이 MFV의 기존 최고 수준을 개선한다고 쓴다.

![AlexNet conv5의 얼굴 검출 뉴런을 활성화하도록 합성한 입력](/assets/img/posts/plug-play-generative-networks-conditional-iterat/figure6.jpg){: w="600" }
_그림 4. 원문 Figure 6. AlexNet conv5의 196번 뉴런을 활성화하도록 합성한 입력. 위 행에는 여러 사람 얼굴이, 아래 행에는 개 얼굴과 함께 집 창문·초록 머리카락처럼 얼굴과 조금만 닮은 대상이 섞여 있다._

**인페인팅.** 논문은 PPGN을 확률적으로 해석할 수 있으므로 클래스 조건에 더해 이미지 일부를 조건으로 걸 수 있다고 쓴다. 무작위 위치의 큰 마스크 영역을 그럴듯하게 채우려면 모델이 이미지 전체를 이해해야 한다. PPGN-context는 클래스 조건에 더해, 코드 h가 마스크 바깥 맥락 영역과 일치하는 이미지를 만들도록 제약한다. 이 방식은 클래스 조건만 쓴 PPGN보다 마스크 주변 픽셀을 더 잘 맞추고, 많은 경우 Photoshop의 Context-Aware Fill보다 의미적으로 더 잘 채운다(Fig. 7). 저자들은 이 결과를 모델이 junco나 bell pepper 같은 개념의 의미를 이미지를 외우는 수준을 넘어 "이해"한다는 근거로 해석한다. 비교는 그림 예시로 제시되고, 세부 내용과 추가 결과는 Sec. S10과 Fig. S24에 있다.

![마스크 영역을 PPGN, PPGN-context, Photoshop으로 채운 비교](/assets/img/posts/plug-play-generative-networks-conditional-iterat/figure7.jpg){: w="600" }
_그림 5. 원문 Figure 7. 마스크 영역 채우기. (a) 마스크를 씌운 입력, (b) 클래스 조건만 쓴 PPGN, (c) 맥락 영역 제약을 더한 PPGN-context, (d) Photoshop Context-Aware Fill._

## 정성 평가와 fc6 생성기의 표현 범위에 묶인 결론

논문 본문의 근거는 주로 샘플 그림과 체인 영상이다. 정량 비교는 보충자료 Table S3에 있고, 변형 간 mixing 속도와 품질 비교도 보충자료 그림(Figs. S13–S15)을 근거로 서술된다. 저자들은 이 모델이 다른 잠재변수 모델보다 1000클래스 ImageNet에서 고해상도 이미지를 더 잘 만드는 이유를 완전히 이해하려면 추가 연구가 필요하다고 밝히고, 가능한 설명을 Sec. S12에 둔다.

샘플러라는 해석도 몇 가지 근사 위에 서 있다. MALA-approx는 기각 단계를 쓰지 않고, 사전분포 기울기를 DAE 잔차로 근사하며, $\epsilon_1$과 $\epsilon_2$를 분리한다. 최종 설정의 노이즈는 $\epsilon_3=10^{-17}$이다. 식 (11)에서 노이즈 항이 다른 두 항보다 무시할 만큼 작다면 갱신은 결정적 반복에 가까워지고, 그 경우 샘플 다양성이 노이즈와 무작위 초기 코드 중 어디서 오는지를 이 결과만으로 나누기는 어렵다고 해석할 수 있다.

조건 네트워크를 바꿔 끼울 수 있다는 성질은 G가 표현할 수 있는 범위 안에서 확인된다. Places 장면처럼 학습 때 없던 클래스에서 성공한 사례와, 캡션 조건에서 생성기 학습 범주 밖의 "people", "giraffe"에 실패한 사례가 함께 보고된다. 결론에서 저자들은 테스트 시점에 조건 네트워크를 바꿔 끼우는 "plug and play"를 PPGN의 가장 유용한 성질로 꼽는다. 사전학습 조건 네트워크와의 조합이 가능한 이유에 대해서는 G가 역변환하도록 학습된 fc6 특징이 비교적 일반적이고 자연 이미지 집합을 넓게 포괄한다는 설명을 하나 제시한다. 저자들은 이 접근이 모달리티에 무관해 다른 데이터에도 적용될 수 있다고 쓰지만, 논문이 실험으로 다룬 범위는 이미지 생성이다.
