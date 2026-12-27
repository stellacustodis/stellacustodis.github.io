---
title: "Diffusion Models for Image Restoration and Enhancement: A Comprehensive Survey"
seo_title: "확산 기반 이미지 복원 서베이 논문 리뷰: 방법과 벤치마크 비교"
date: 2026-11-28 13:16:32 +0900
permalink: /posts/diffusion-models-for-image-restoration-and-enhan/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, image-restoration, super-resolution, inverse-problems]
description: "확산 기반 이미지 복원에서 관측을 학습과 샘플링에 반영하는 방법을 살펴본다. 합성 열화와 실촬영 벤치마크를 통해 원본 충실도, 지각 품질, 추론 비용을 비교한다."
related: [ddpm, score-sde, diffusion-posterior-sampling]
paper:
  authors: "Xin Li, Yulin Ren, Xin Jin, Cuiling Lan, Xingrui Wang, Wenjun Zeng, Xinchao Wang, Zhibo Chen"
  venue: "IJCV 2025"
  institutions: ["University of Science and Technology of China", "National University of Singapore", "Eastern Institute for Advanced Study", "Microsoft Research Asia"]
  arxiv: "https://arxiv.org/abs/2308.09388v3"
  code: "https://github.com/lixinustc/Awesome-diffusion-model-for-image-processing/"
---

## 이미지 복원에서 관측을 쓰는 두 시점

저해상도 영상의 한 픽셀은 고해상도 영상의 여러 픽셀에서 만들어질 수 있다. 초해상도(super-resolution, SR)에서 확산 모델은 관측으로 결정하기 어려운 세부를 생성할 수 있다. 그 세부가 원본에 있었는지를 판단하려면 생성 결과의 자연스러움과 원본에 대한 충실도를 구분해야 한다. 이 서베이는 이미지 복원(image restoration, IR)에서 관측을 확산 과정에 반영하는 방법을 분류하고, 합성 열화와 실촬영 영상에서 복원 품질과 추론 비용을 비교한다.

신호 처리 기반 복원은 공간이나 주파수 영역에서 설계한 규칙으로 열화를 줄인다. CNN과 [Transformer](/posts/attention-is-all-you-need/)를 사용한 복원 모델은 PSNR과 SSIM을 개선했지만, 픽셀 단위의 MSE나 L1 손실로 최적화하면 복원 질감이 흐릿해질 수 있다. SRGAN과 DeblurGAN은 적대적 학습을 통해 자연스러운 질감 생성을 유도한다. 서베이는 [GAN](/posts/generative-adversarial-nets/) 계열에 남은 문제로 학습 불안정성과 원본 내용에 어긋나는 질감을 든다. 확산 기반 복원은 여러 역방향 단계에서 관측 정보를 사용할 수 있어, 생성 중 어느 시점에 어떤 관측 제약을 적용할지 설계할 수 있다.

지도학습 계열은 열화 영상과 깨끗한 영상의 쌍으로 조건부 복원 과정을 학습한다. 제로샷(zero-shot) 계열은 사전 학습된 생성 모델을 재사용하고, 복원 조건을 샘플링 과정에서 적용한다. 이때 마스크나 다운샘플링처럼 관측이 만들어진 방식을 알아야 하는 경우가 많다. 실세계 복원에서는 짝 데이터 확보와 열화 방식 식별이 모두 어려울 수 있다.

![지도학습·제로샷·블라인드 이미지 복원 방법 분류](/assets/img/posts/diffusion-models-for-image-restoration-and-enhan/fig2.jpg){: w="800" }
_그림 2. 지도학습과 제로샷 복원의 세부 방법을 분류하고, 열화 과정을 알 수 없는 블라인드 복원 방법을 가운데에 배치한다._

## DDPM의 잡음 예측과 연속시간 SDE의 점수 함수

잡음 제거 확산 확률 모델(denoising diffusion probabilistic model, [DDPM](/posts/ddpm/))에서 $x_0$는 깨끗한 학습 영상이고, $x_t$는 같은 공간에서 $t$번째 전이까지 거친 상태다. $t=1,\ldots,T$에서 $\beta_t\in(0,1)$는 각 단계의 잡음 크기를 정하는 계수이며, $I$는 영상 상태 공간의 항등행렬이다. 식 (1)의 순방향 전이는 다음과 같다.

$$
q(x_t\mid x_{t-1})
=\mathcal N\!\left(x_t;\sqrt{1-\beta_t}\,x_{t-1},\beta_t I\right).
$$

$\alpha_t=1-\beta_t$, $\hat{\alpha}_t=\prod_{i=1}^{t}\alpha_i$로 두면, 단계별 신호 계수를 곱한 값은 $\sqrt{\hat{\alpha}_t}$다. 식 (1)에서 $x_0$를 고정했을 때의 공분산을 $v_t I$로 두면, 이전 상태의 공분산은 $\alpha_t$배로 줄고 새 잡음의 공분산 $\beta_t I$가 더해진다. 따라서 $v_t=\alpha_t v_{t-1}+\beta_t$이고, $v_0=0$에서 시작하면 $v_t=1-\hat{\alpha}_t$가 된다. 이 공분산에 대응하는 잡음 진폭 $\sqrt{1-\hat{\alpha}_t}$를 사용하면 학습 중 원하는 시점의 $x_t$를 한 번에 만들 수 있다. 식 (4)는 이때 섞은 표준 가우시안 잡음 $\epsilon\sim\mathcal N(0,I)$를 네트워크 $\epsilon_\theta$가 얼마나 정확하게 예측하는지 제곱 오차로 측정한다.

$$
L_{\mathrm{simple}}
=
\mathbb E_{t,x_0,\epsilon}
\left[
\left\|
\epsilon-
\epsilon_\theta\!\left(
\sqrt{\hat{\alpha}_t}x_0+
\sqrt{1-\hat{\alpha}_t}\,\epsilon,\ t
\right)
\right\|_2^2
\right].
$$

학습에서는 깨끗한 영상이 주어졌을 때의 사후분포 $q(x_{t-1}\mid x_t,x_0)$를 기준으로 역방향 전이 $p_\theta(x_{t-1}\mid x_t)$를 학습한다. $\hat{\alpha}_T$가 충분히 작아지도록 스케줄을 잡으면 생성은 표준 가우시안에 가까운 종점에서 시작할 수 있다. 생성 중에는 $x_t$에서 추정한 잡음을 이용해 역방향 전이의 평균을 구성한다.

점수 기반 생성 모델(score-based generative model)은 확률밀도의 로그 기울기를 추정한다. 잡음 조건부 점수 네트워크(noise-conditioned score network, [NCSN](/posts/ncsn/))는 여러 잡음 수준에서 점수를 학습하고, 큰 잡음 수준에서 작은 잡음 수준으로 내려가며 랑주뱅 샘플링을 진행한다. 서베이는 DDPM과 NCSN을 각각 분산 보존(variance-preserving, VP)과 분산 폭발(variance-exploding, VE) 확률미분방정식(stochastic differential equation, SDE)의 이산화로 설명한다. 연속시간 상태 $x$에서 $f(x,t)$는 드리프트, $g(t)$는 잡음의 크기를 정하는 확산 계수, $w$는 표준 위너 과정이다. 순방향 식 (5)와 역방향 식 (6)은 각각 다음과 같다.

$$
\begin{aligned}
dx &= f(x,t)\,dt+g(t)\,dw,\\
dx &= \bigl[f(x,t)-g(t)^2\nabla_x\log p_t(x)\bigr]\,dt
      +g(t)\,d\hat w.
\end{aligned}
$$

$p_t(x)$는 시점 $t$의 상태 밀도이며, $\nabla_x\log p_t(x)$는 그 로그 밀도의 공간 기울기인 점수 함수다. $\hat w$는 시간이 $T$에서 $0$으로 흐를 때의 위너 과정이다. 역방향 식의 $dt$는 음수이므로 수치 갱신에서는 드리프트 안의 마이너스 부호와 적분기의 시간 증분 부호를 함께 확인해야 한다.

## SR3의 채널 결합과 열화 영상에서 시작하는 확산

SR3는 저해상도 관측 $y$를 바이큐빅 보간(bicubic interpolation)으로 목표 해상도에 맞춘 뒤, 현재 역방향 상태 $x_t$와 채널 축으로 이어 붙인다. U-Net은 결합된 입력에서 잡음을 예측하고, 샘플러는 그 예측으로 $x_{t-1}$을 계산한다. SR3는 저해상도와 고해상도 영상 쌍으로 조건부 전이 $p_\theta(x_{t-1}\mid y,x_t)$를 학습하며, 추론에서도 역방향 단계마다 보간한 관측을 조건으로 사용한다.

![저해상도 영상을 조건으로 사용하는 SR3의 구조](/assets/img/posts/diffusion-models-for-image-restoration-and-enhan/fig3.png){: w="500" }
_그림 3. SR3는 저해상도 관측과 현재 상태를 결합해 잡음 예측기에 전달한다._

열화가 심하면 관측에 남은 구조와 아티팩트가 함께 조건으로 들어간다. CDPMSR은 기존 초해상도 모델의 출력을 조건으로 쓰고, IDM은 저해상도 영상에서 추출한 다중 스케일 특징을 생성 네트워크의 여러 층에 전달한다. StableSR은 사전 학습된 Stable Diffusion에 저품질 영상 정보를 전달하는 시간 인식 인코더를 학습한다. DiffBIR과 PASD도 사전 학습 모델을 활용하면서 복원에 필요한 조건 모듈을 학습한다.

IR-SDE는 조건을 순방향 과정에 넣는다. 식 (11)에서 $x$는 시간에 따라 변하는 영상 상태, $\mu$는 열화 영상, $\theta_t$와 $\sigma_t$는 시간에 따라 변하는 계수다.

$$
dx=\theta_t(\mu-x)\,dt+\sigma_t\,dw.
$$

$\theta_t$가 양수인 구간에서 드리프트는 상태를 $\mu$ 쪽으로 당기고, 위너 과정의 증분 $dw$에 $\sigma_t$를 곱한 항은 무작위 교란을 더한다. 순방향 종점이 열화 영상에 잡음을 더한 상태에 가까워지도록 설계하면, 역방향 복원은 관측의 구조가 남아 있는 상태에서 시작한다.

![열화 영상에 가까워지는 순방향 과정을 사용하는 IR-SDE](/assets/img/posts/diffusion-models-for-image-restoration-and-enhan/fig6.png){: w="700" }
_그림 6. IR-SDE의 순방향 종점은 저품질 영상에 무작위 잡음을 더한 상태에 가깝다._

InDI는 깨끗한 영상과 열화 영상을 보간해 한 번의 복원 예측을 여러 작은 갱신으로 나눈다. 서베이의 본문 식 (12)는 이 보간에 시점에 비례하는 잡음 항을 더하고, 부록 식 (26)은 선형 보간항만 제시한다. HFS-SDE는 자기공명 영상 재구성에서 저주파 데이터를 유지하고 고주파 성분에 잡음을 추가한다.

확산 모델이 생성하는 대상도 바꿀 수 있다. SRDiff는 초해상도 복원에 필요한 잔차를 생성한다. Predict and Refine은 결정론적 디블러링 모델로 1차 복원을 만든 뒤, 확산 모델로 깨끗한 영상과 1차 복원 사이의 차이를 추정해 더한다. ResShift는 저품질 영상과 고품질 영상 사이에서 잔차를 이동시키는 전이를 설계한다. 잠재 공간(latent space)을 쓰는 Refusion은 압축된 영상 표현에서 샘플링하고, DiffIR는 압축된 복원 사전정보를 생성해 별도의 Transformer 복원 네트워크를 안내한다. 잠재 공간에서 계산을 줄이면서 출력 충실도를 유지하려면 압축된 표현이 복원에 필요한 정보를 보존해야 한다.

큰 영상을 패치 단위로 처리할 때는 중첩 영역의 일관성이 중요하다. WeatherDiff와 GDP는 겹치는 패치에서 같은 픽셀에 대한 단계별 잡음 예측을 평균한다. StableSR은 중첩 구간의 잡음을 가우시안 필터로 부드럽게 결합한다. 두 방식 모두 패치를 따로 생성해 이어 붙일 때 생길 수 있는 경계 불일치를 샘플링 중에 줄인다.

## ILVR의 저주파 보정과 DDNM의 영공간 분해

제로샷 복원에서 비조건부 확산 모델은 자연스러운 영상에 대한 사전분포(prior)를 제공한다. ILVR(iterative latent variable refinement)은 역방향 전이에서 생성한 후보에 참조 영상의 저주파 구조를 반영한다. 식 (9)의 비조건부 역방향 전이로 후보 $x'_{t-1}$를 얻으면, 식 (10)으로 보정한다.

$$
x_{t-1}=x'_{t-1}+\Phi_N(y_{t-1})-\Phi_N(x'_{t-1}).
$$

$\Phi_N$은 저역 통과 필터다. 참조 표본 $y_{t-1}$은 관측 $y$를 순방향으로 확산시켜 후보와 같은 $t-1$ 시점의 잡음 수준으로 맞춘다. 두 필터 출력은 후보와 같은 영상 좌표에서 더하고 뺄 수 있어야 한다.

![비조건부 역방향 전이와 참조 영상의 저주파 보정을 결합하는 ILVR](/assets/img/posts/diffusion-models-for-image-restoration-and-enhan/fig4.png){: w="700" }
_그림 4. ILVR는 역방향 전이에서 나온 후보에 참조 영상의 저주파 정보를 반영한다._

인페인팅(inpainting)에서 RePaint는 마스크와 그 여집합을 두 표본에 원소별로 곱한 뒤 합친다. 관측된 영역은 해당 단계의 잡음이 섞인 관측 표본에서 가져오고, 가려진 영역은 확산 모델이 생성한 값으로 채운다.

식 (16)은 선형 열화의 관측을 $y=Hx+z$로 둔다. 벡터화한 깨끗한 영상 $x$의 원소가 $d$개이고 관측 $y$의 원소가 $m$개라면, 선형 열화 연산자 $H$는 $m\times d$이고 관측 잡음 $z$는 $y$와 같은 공간에 놓인다. SNIPS와 DDRM은 $H$를 특이값 분해(singular value decomposition, SVD)해 스펙트럼 좌표에서 복원한다. DDRM은 이 분해를 선형 역문제의 변분 목적에 연결한다.

DDNM은 잡음이 없는 $y=Hx$에서 관측이 결정하는 성분과 $H$를 적용하면 사라지는 영공간(null space) 성분을 나눈다. $H^\dagger$는 $d\times m$ 의사역행렬(pseudoinverse)이고, $I$는 $d$차원 영상 공간의 항등행렬이다. 시점 $t$의 깨끗한 영상 추정치를 $x_{0\mid t}$라 하면 논문의 보정은 다음과 같다.

$$
\hat{x}_{0\mid t}=H^\dagger y+(I-H^\dagger H)x_{0\mid t}.
$$

첫 항은 관측 $y$가 정하는 부분을 채운다. 두 번째 항은 현재 예측에서 관측으로 제약할 수 없는 성분을 남긴다. 식 (17)의 분해를 보정식에 적용하면 $H(I-H^\dagger H)=0$이므로 두 번째 항은 관측 공간에서 사라진다. 첫 항에 $H$를 적용한 값은 $HH^\dagger y=HH^\dagger Hx=y$다. 따라서 무잡음 모델에서 **보정된 깨끗한 영상 추정치** $\hat{x}_{0\mid t}$가 관측과 일치한다. 샘플러는 이 추정치를 사용해 다음 상태 $x_{t-1}$을 계산한다. 관측 잡음이 있는 경우는 SVD를 활용한 DDNM+가 다룬다.

![관측으로 결정되는 성분과 영공간 성분을 결합하는 DDNM](/assets/img/posts/diffusion-models-for-image-restoration-and-enhan/fig9.png){: w="700" }
_그림 9. DDNM은 관측에서 정해지는 성분을 맞추고 영공간에는 생성 모델이 추정한 내용을 유지한다. 그림의 열화 연산자 $A$는 본문의 $H$에 해당한다._

## DPS의 관측 우도와 잔차 기울기

잡음이 섞인 관측에 매 단계 표본을 강제로 맞추면, 생성 표본이 사전분포가 표현하는 영상의 다양체에서 벗어날 수 있다. 사후분포(posterior) 추정 계열은 관측 정보를 역방향 점수에 더한다. 식 (18)은 시점 $t$의 상태에 베이즈 정리를 적용한다.

$$
p(x_t\mid y)=\frac{p(y\mid x_t)p(x_t)}{p(y)}.
$$

관측 $y$를 고정하고 로그를 취해 $x_t$로 미분하면 $\log p(y)$는 상수이므로 기울기에서 사라진다. 식 (19)는 남은 두 항 중 사전분포의 점수 $\nabla_{x_t}\log p(x_t)$를 사전 학습 모델의 점수로 근사한다. 관측 우도(likelihood)의 점수 $\nabla_{x_t}\log p(y\mid x_t)$는 잡음이 섞인 중간 상태 $x_t$에서 관측 $y$가 나올 가능성에 의존하므로 별도의 근사가 필요하다.

DPS는 $x_t$로부터 추정한 깨끗한 영상 $\hat{x}_0(x_t)$에 열화 연산자 $H$를 적용하고, 관측 $y$와의 잔차를 사용한다. 식 (20)의 근사는 다음과 같다.

$$
\nabla_{x_t}\log p_t(y\mid x_t)
\approx \nabla_{x_t}\log p(y\mid\hat{x}_0)
\approx
-\frac{1}{\sigma^2}
\nabla_{x_t}\left\|y-H\!\left(\hat{x}_0(x_t)\right)\right\|_2^2.
$$

첫 근사는 $x_t$가 주어졌을 때 가능한 깨끗한 영상들을 조건부 평균 추정치로 대표한다. 두 번째 근사의 음의 부호는 관측 공간의 제곱 오차를 줄이는 방향을 정하고, $1/\sigma^2$는 서베이 식에서 관측 잡음에 따라 보정 크기를 조절하는 계수다. 이 방향을 구하려면 $H$와 $\hat{x}_0(x_t)$를 거치는 계산을 현재 상태 $x_t$까지 미분해야 한다. $\Pi$GDM은 의사역연산을 사용해 우도 점수를 근사한다. GDP는 열화 후 관측과의 거리 및 영상 품질 항으로 우도를 근사하며, $x_t$와 $y$의 잡음 수준 차이를 고려해 거리 계산에 깨끗한 영상 추정치를 사용한다.

## 실촬영 영상의 열화 모사와 추정

실촬영 영상은 촬영과 처리 과정에서 어떤 열화가 누적됐는지 알기 어렵다. 서베이가 정리한 네 가지 복원 경로는 열화에 관한 정보를 확보하거나 열화가 복원에 미치는 영향을 줄이는 방식이 다르다.

| 접근 | 열화 정보를 다루는 방식 |
|---|---|
| 열화 모사 | SR3+는 RealESRGAN의 2차 열화 모사를 지도학습에 사용해 학습 쌍에 포함되는 열화를 늘린다. |
| 커널 추정 | BlindDPS는 영상 복원과 병렬로 열화 커널을 추정하는 확산 모델을 둔다. GibbsDDRM은 부분 붕괴 깁스 샘플러로 영상과 커널을 함께 표본화한다. |
| 도메인 변환 | Yang 등의 방법은 합성 저품질 영상을 실세계 열화 도메인으로 옮겨 학습 쌍을 만든다. RainDiffusion은 짝이 없는 빗속 영상과 깨끗한 영상을 순환 일관성으로 연결한 뒤, 확산 모델로 초기 결과를 보정한다. |
| 열화 불변 표현 | DifFace는 사전 학습된 복원 네트워크의 출력을 샘플링 초기값으로 사용한다. DR2는 참조 영상의 저주파 구조를 활용해 열화를 줄인 뒤 별도의 얼굴 복원 모듈로 세부를 보강한다. |

커널 추정은 관측을 $y=(x*k)\downarrow_s+n$으로 모델링하는 경우에 적용된다. $k$는 열화 커널, $*$는 합성곱, $\downarrow_s$는 비율 $s$의 다운샘플링, $n$은 가산 잡음이다. 영상과 함께 추정한 커널이 설명할 수 있는 열화의 범위는 이 관측 모형에 달려 있다.

저조도 개선에서 DiffLL은 웨이블릿 변환 후 저주파 성분에 확산을 적용하고, 고주파 성분은 별도의 모듈로 복원한다. LightenDiffusion은 짝이 없는 정상 조도 영상과 저조도 영상에서 각각 조명 사전정보와 반사 성분을 얻는다. 안개 제거에서는 Dehaze-DDPM이 물리 모형에서 얻은 정보를 조건에 넣고, 그림자 제거에서는 ShadowDiffusion이 열화 특징을 그림자 마스크의 보정과 그림자 없는 영상의 생성에 사용한다.

## 합성 4배 초해상도의 품질과 추론 비용

PSNR은 참조 영상과의 픽셀 오차를 dB로 나타내고, SSIM은 밝기·대비·구조의 유사성을 비교한다. 두 지표는 높을수록 좋다. LPIPS는 개별 결과와 참조 영상 사이의 특징 거리를, FID는 결과 집합과 참조 집합 사이의 특징 분포 거리를 비교하며, 두 지표는 낮을수록 좋다. 추론 비용을 읽을 때는 함수 평가 횟수(number of function evaluations, NFE)와 이미지당 시간을 함께 봐야 한다. 같은 NFE에서도 모델과 단계별 보정 연산에 따라 실행 시간이 달라질 수 있다.

논문의 표 2는 바이큐빅 열화에 대한 **4배 초해상도**를 DIV2K와 Urban100의 전체 영상에서 평가한다. 저자들은 본문에서 SR3와 SRDiff를 DF2K로 재학습했다고 설명한다. 표의 †는 재학습으로 재현한 결과를 뜻하며, 아래 발췌에서는 SR3 행에 붙어 있다.

| 모델 | DIV2K PSNR ↑ (dB) | DIV2K LPIPS ↓ | Urban100 PSNR ↑ (dB) | Urban100 LPIPS ↓ | 시간 (초/장) | NFE |
|---|---:|---:|---:|---:|---:|---:|
| MambaIRv2 | 31.24 | 0.246 | 28.07 | 0.171 | 0.0626 | 1 |
| SeD | 29.27 | 0.094 | 25.93 | 0.107 | 0.0327 | 1 |
| SR3† | 20.37 | 0.370 | 20.60 | 0.288 | 50.4 | 100 |
| SRDiff | 28.62 | 0.130 | 25.14 | 0.138 | 4.5 | 100 |
| ResShift | 29.38 | 0.130 | 25.68 | 0.122 | — | 15 |

표 2 전체에서 MambaIRv2는 두 데이터셋의 PSNR과 SSIM이 가장 높았고, GAN 기반 SeD는 LPIPS와 FID가 가장 낮았다. SR3와 SRDiff는 NFE가 100으로 같지만 파라미터 수가 각각 155.3M과 13.2M이고 이미지당 시간에도 차이가 있다. ResShift는 이 평가에서 NFE 15로 SRDiff보다 두 데이터셋 모두에서 높은 PSNR을 기록했다.

표 3은 DPS와 DDNM의 평가 설정을 따라 ImageNet 1K와 CelebA-HQ 테스트 세트에서 제로샷 4배 초해상도 방법을 비교한다. 아래는 비교 기준과 확산 모델의 주요 행을 발췌한 것이다.

| 모델 | ImageNet 1K PSNR ↑ (dB) | ImageNet 1K FID ↓ | CelebA-HQ PSNR ↑ (dB) | CelebA-HQ FID ↓ | 시간 (초/장) | NFE |
|---|---:|---:|---:|---:|---:|---:|
| SeD | 27.01 | 27.10 | 29.62 | 18.96 | 0.0327 | 1 |
| HAT | 28.67 | 48.20 | 31.08 | 60.69 | 0.0613 | 1 |
| ILVR | 27.40 | 43.76 | 31.59 | 32.24 | 41.3 | 250 |
| DDRM | 27.38 | 40.75 | 31.64 | 31.04 | 10.1 | 20 |
| DDNM | 27.46 | 40.15 | 31.64 | 28.27 | 15.5 | 100 |
| DPS | 25.88 | 39.24 | 26.95 | 29.97 | 141.2 | 1000 |
| GDP | 26.51 | 38.45 | 28.65 | 27.51 | 3.1 | 20 |

표에 보고된 PSNR 최고값은 ImageNet 1K에서 HAT, CelebA-HQ에서 DDRM과 DDNM이 기록했다. 두 데이터셋에서 SeD의 FID는 표에 있는 확산 방법들보다 낮았다. 확산 방법끼리 보면 GDP와 DDRM은 NFE가 20으로 같아도 이미지당 시간이 다르다. 단계마다 관측 보정을 적용하는 DPS는 이 평가에서 가장 오래 걸렸다.

## 실촬영과 복합 열화에서 달라지는 복원 순위

표 4는 RealSR, DRealSR, RealPhoto60의 중앙 영역을 잘라 평가한다. 앞의 두 데이터셋은 참조 기반(full-reference, FR) 지표와 무참조(no-reference, NR) 지표를 함께 보고하고, RealPhoto60은 무참조 지표로 비교한다. 아래 발췌의 MUSIQ, ClipIQA, ManIQA는 높을수록 좋다.

| 모델 | DRealSR PSNR ↑ (dB) | DRealSR LPIPS ↓ | DRealSR MUSIQ ↑ | RealPhoto60 MUSIQ ↑ | RealPhoto60 ClipIQA ↑ | RealPhoto60 ManIQA ↑ | NFE |
|---|---:|---:|---:|---:|---:|---:|---:|
| CAL-GAN | 28.91 | 0.289 | 50.00 | 51.52 | 0.646 | 0.522 | 1 |
| CDC | 32.76 | 0.291 | 40.27 | 29.52 | 0.369 | 0.268 | 1 |
| DiffIR | 29.18 | 0.271 | 50.54 | 49.41 | 0.621 | 0.353 | 4 |
| SUPIR | 23.76 | 0.659 | 65.56 | 67.04 | 0.746 | 0.515 | 50 |

DRealSR에서 CDC는 PSNR, DiffIR는 LPIPS, SUPIR는 MUSIQ에서 가장 좋은 값을 기록했다. RealPhoto60에서는 무참조 지표끼리도 순위가 갈린다. SUPIR는 MUSIQ와 ClipIQA가 가장 높았고 ManIQA는 CAL-GAN이 가장 높았다.

부록 표 11의 DIV2K Severe는 잡음, 블러, JPEG 압축 아티팩트, 다운샘플링을 겹친 합성 평가다. 참조 기반 지표는 PSNR·SSIM·LPIPS이고, 무참조 지표는 MUSIQ·ClipIQA·ManIQA다.

| 모델 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | MUSIQ ↑ | ClipIQA ↑ | ManIQA ↑ |
|---|---:|---:|---:|---:|---:|---:|
| SwinIR | 22.98 | 0.577 | 0.631 | 35.58 | 0.268 | 0.212 |
| DiffIR | 22.10 | 0.522 | 0.377 | 63.57 | 0.602 | 0.417 |
| SUPIR | 19.06 | 0.268 | 0.666 | 60.06 | 0.638 | 0.478 |

SUPIR의 DIV2K PSNR은 표 2의 단순 바이큐빅 열화에서 27.19 dB였고, 복합 열화에서는 19.06 dB였다. 복합 열화에서 SwinIR는 PSNR, DiffIR는 LPIPS와 MUSIQ에서 표 11의 최고 성능을 기록했다.

저조도 개선을 비교한 표 1은 LOL에서 참조 기반 지표를, DICM·NPE·VV에서 무참조 지표를 보고한다. 아래는 DiffLL과 LightenDiffusion 두 행에서 지표별 차이가 드러나는 열이다. NIQE와 PI는 낮을수록 좋다.

| 모델 | LOL PSNR ↑ (dB) | DICM NIQE ↓ | DICM PI ↓ | NPE NIQE ↓ | VV PI ↓ |
|---|---:|---:|---:|---:|---:|
| DiffLL | 26.34 | 3.636 | 2.936 | 3.716 | 2.869 |
| LightenDiffusion | 20.45 | 3.724 | 3.144 | 3.618 | 2.558 |

DiffLL은 LOL의 PSNR과 DICM의 두 무참조 지표에서 표 1의 최고 성능을 기록했다. LightenDiffusion은 NPE의 NIQE와 VV의 PI가 가장 낮았다.

## 좁은 마스크 인페인팅과 가우시안 디블러링

좁은 마스크를 사용한 인페인팅에서는 관측된 영역과 새로 생성한 영역이 자연스럽게 이어져야 한다. 부록 표 10에서 ImageNet 1K의 PSNR은 DDNM이, CelebA-HQ의 PSNR은 DDRM이 가장 높았다. CoPaint는 관측 영역과 가려진 영역의 일관성을 사후분포 관점에서 다루며, 두 데이터셋에서 RePaint보다 낮은 FID를 기록했다.

| 모델 | ImageNet 1K PSNR ↑ (dB) | ImageNet 1K FID ↓ | CelebA-HQ PSNR ↑ (dB) | CelebA-HQ FID ↓ |
|---|---:|---:|---:|---:|
| RePaint | 31.87 | 4.31 | 35.23 | 6.19 |
| DDRM | 31.72 | 8.82 | 35.73 | 10.82 |
| DDNM | 32.06 | 7.89 | 35.64 | 7.54 |
| CoPaint | 31.93 | 4.23 | 34.97 | 4.86 |

CoPaint는 샘플링 중 앞서 거친 시점을 다시 방문하는 갱신을 수행하며, 서베이는 이 반복을 실행 시간이 늘어나는 요인으로 설명한다. 같은 인페인팅 비교에서 DDRM은 이미지당 8.8초가 걸렸다.

가우시안 디블러링(deblurring)의 부록 표 12에서는 ImageNet 1K에서 DDNM이, CelebA-HQ에서 Dirac-DO가 가장 높은 PSNR을 기록했다. CelebA-HQ의 FID는 DiffPIR가 가장 낮다. DiracDiffusion은 점진적 재구성과 조기 종료를 사용해 왜곡을 우선하는 DO와 지각 품질을 우선하는 PO의 두 설정을 제시한다. DiffPIR는 플러그앤플레이 복원에 [DDIM](/posts/ddim/) 샘플링을 결합한다.

| 모델 | ImageNet 1K PSNR ↑ (dB) | ImageNet 1K FID ↓ | CelebA-HQ PSNR ↑ (dB) | CelebA-HQ FID ↓ | 시간 (초/장) |
|---|---:|---:|---:|---:|---:|
| DPS | 21.51 | 52.61 | 25.56 | 65.67 | 130.1 |
| DDRM | 24.54 | 71.65 | 27.21 | 87.32 | 8.9 |
| DDNM | 25.37 | 56.54 | 27.25 | 62.65 | 16.2 |
| Dirac-DO | 25.18 | 75.29 | 28.46 | 91.32 | — |
| Dirac-PO | 24.23 | 53.91 | 26.76 | 59.45 | — |
| DiffPIR | 25.26 | 53.21 | 28.35 | 58.56 | 23.5 |

## 단일 단계 증류와 실세계 복원의 제어

서베이는 실세계 복원의 한계로 과제별 열화 특성을 충분히 반영하지 못하는 모델, 비교하기 어려운 데이터셋, 여러 샘플링 단계의 비용, 원본에 없을 수 있는 질감 생성을 든다. 관측에서 소실된 세부를 생성 모델이 채우는 경우에는 무참조 품질 점수와 함께, 대응 참조를 확보할 수 있을 때 원본 세부에 대한 충실도도 평가할 수 있다.

DDIM과 ODE 풀이기는 더 적은 역방향 갱신으로 샘플링할 수 있게 하고, PartDiff는 저해상도 정보를 포함한 중간 상태에서 역방향 과정을 시작한다. OSEDiff는 저품질 영상의 잠재 표현에서 시작해 변분 점수 증류를 적용하고, SinSR은 잡음이 섞인 입력을 복원 영상으로 보내는 결정론적 매핑을 한 단계로 증류한다. 속도를 높이면서 다단계 방식의 다양성과 유연성을 보존하는 문제는 남아 있다. 모델 평가 자체의 비용을 줄이는 연구 방향으로는 가지치기, 양자화, 증류, 저랭크 분해가 있다.

열화 모사에서는 학습 데이터가 실제 열화 조합을 얼마나 포괄하는지가 중요하다. 열화 추정에서는 추정한 연산자를 제로샷 샘플러의 관측 제약으로 쓸 수 있다. 열화 불변 학습(distortion-invariant learning)은 다양한 열화에서도 복원에 필요한 구조와 질감 정보를 유지하는 표현을 학습하는 접근이다. 저자들은 조건 모듈과 잡음 예측기를 모두 그 대상으로 보며, 여러 열화를 하나의 모델에서 처리하는 올인원(all-in-one) 복원에서는 과제별 적응과 공유 복원 지식을 함께 활용하는 문제를 제시한다.

비전·언어 모델(vision-language model, VLM)은 손상된 입력에서 의미 단서를 뽑아 세부 생성을 안내할 수 있다. 입력 아티팩트가 의미 인식에도 영향을 주므로, SeeSR과 SUPIR는 열화에 대응하는 조건을 설계한다. 4K-Agent 같은 복원 에이전트는 복합 열화에 맞춰 여러 도구를 순차적으로 호출한다. PrefPaint는 사람의 선호 데이터로 인페인팅 모델을 조정하고, InstructRestore는 사용자 지시로 복원 영역과 강도를 지정할 수 있게 한다.
