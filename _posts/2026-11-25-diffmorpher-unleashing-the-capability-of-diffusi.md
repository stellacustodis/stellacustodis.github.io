---
title: "DiffMorpher: Unleashing the Capability of Diffusion Models for Image Morphing"
seo_title: "DiffMorpher 논문 리뷰: LoRA 보간으로 만드는 이미지 모핑"
date: 2026-11-25 23:56:48 +0900
permalink: /posts/diffmorpher-unleashing-the-capability-of-diffusi/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-morphing, diffusion, lora, ddim]
description: "DiffMorpher는 이미지별 LoRA 잔차와 DDIM 시작 잡음을 보간해 중간 프레임을 생성한다. 초기 자기 어텐션 교체와 지각 거리 기반 프레임 재배치가 전환에 미치는 영향을 MorphBench 결과로 살펴본다."
related: [ddim, ldm, auto-encoding-variational-bayes]
paper:
  authors: "Kaiwen Zhang, Yifan Zhou, Xudong Xu, Bo Dai, Xingang Pan"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Tsinghua University", "Shanghai AI Laboratory", "Nanyang Technological University"]
  url: "https://kevin-thu.github.io/DiffMorpher_page/"
---

## 확산 잠재 잡음 보간에서 나타나는 프레임 급변

이미지 모핑(image morphing)은 두 입력 사이에 그럴듯한 이미지를 만들면서 연속 프레임의 변화도 매끄럽게 유지해야 한다. DiffMorpher는 사전 학습된 Stable Diffusion에 입력 이미지별 저랭크 적응(low-rank adaptation, LoRA)을 학습하고, 모델의 잔차와 디노이징 시작 잡음을 함께 보간한다. 자기 어텐션(self-attention)으로 텍스처의 급변을 줄이고, 프레임을 뽑는 위치를 조정해 내용이 바뀌는 속도를 고르게 만든다.

전통적인 워핑과 블렌딩(warping and blending)은 대응점을 맞추고 색을 섞어 부드러운 전환을 만든다. 서로 다른 텍스처나 구조가 겹치는 구간에서는 잔상(ghosting)이 생길 수 있다. GAN은 잠재 코드를 보간해 자연스러운 변화를 만들 수 있지만, 실사에 대응하는 코드를 찾는 역변환(inversion)에서 원본 재구성에 어려움을 겪는다.

확산 모델에서도 잠재 잡음 지도만 보간하면 인접 프레임의 내용이 갑자기 바뀔 수 있다. 확산 오토인코더(diffusion autoencoder)는 보간을 개선하는 별도 구조를 도입한다. DiffMorpher는 기존 Stable Diffusion의 구조에서 입력별 의미를 LoRA에 담는다. 입력은 대응이 뚜렷한 두 이미지 $I_0,I_1$과 각 이미지의 프롬프트 $P_0,P_1$이다. 이미지는 실사이거나 확산 모델로 생성한 결과일 수 있다.

## 이미지별 LoRA 잔차와 DDIM 시작 잡음의 보간

![두 입력에서 각각 LoRA와 잠재 잡음을 얻고 중간 프레임을 생성하는 DiffMorpher 파이프라인](/assets/img/posts/diffmorpher-unleashing-the-capability-of-diffusi/figure2.jpg){: w="700" }
_그림 2. 입력별 LoRA 학습과 DDIM 역변환을 먼저 수행하고, 프레임마다 같은 보간 비율 $\alpha$를 모델 잔차, 시작 잡음, 텍스트 조건에 적용한다._

### 같은 U-Net에 별도로 학습하는 두 잔차

Stable Diffusion은 변분 오토인코더(variational autoencoder, VAE)의 잠재 공간에서 잡음을 예측한다. 끝점 인덱스 $i\in\{0,1\}$에 대해 $\mathbf z_{0i}=E(I_i)$는 VAE 인코더 $E$가 만든 깨끗한 잠재이고, $\mathbf c_i$는 프롬프트 $P_i$의 텍스트 임베딩이다. $\theta$는 기본 U-Net의 파라미터, $\Delta\theta_i$는 이미지 $I_i$에 맞춘 저랭크 잔차다. 논문의 실험에서는 Stable Diffusion v2.1-base를 사용하고 어텐션 모듈의 투영 행렬에만 LoRA를 학습한다.

확산 시점 $t$에서 잠재에 더할 가우시안 잡음 $\epsilon\sim\mathcal N(0,\mathbf I)$을 뽑는다. 확산 스케줄의 계수 $\bar\alpha_t$는 깨끗한 잠재와 잡음의 비중을 정하고, 프레임 보간 비율 $\alpha$는 두 입력 사이의 위치를 정한다. 식 (3)은 잡음을 섞은 잠재를 U-Net에 주고, 실제로 섞은 잡음과 예측값 사이의 제곱 오차를 줄인다.

$$
\mathcal L(\Delta\theta_i)=
\mathbb E_{\epsilon,t}\!\left[
\left\|
\epsilon-
\epsilon_{\theta+\Delta\theta_i}
\left(
\sqrt{\bar\alpha_t}\,\mathbf z_{0i}+
\sqrt{1-\bar\alpha_t}\,\epsilon,\ t,\ \mathbf c_i
\right)
\right\|^2
\right].
\tag{3}
$$

두 잔차는 각각 최적화한 뒤 고정한다. 저자들은 한 이미지에 학습한 LoRA를 고정하고 잠재 잡음을 바꾸면 배치와 외관이 달라져도 대상의 의미적 정체성이 유지되는 경향을 관찰했다. 저자들은 두 잔차를 같은 초기화에서 제한적으로 미세조정해 상관성이 높다는 점을 선형 보간의 근거로 든다. 중간 프레임 $I_\alpha$를 생성할 때는 식 (4)로 잔차를 계산해 기본 U-Net에 더한다.

$$
\Delta\theta_\alpha=(1-\alpha)\Delta\theta_0+\alpha\Delta\theta_1.
\tag{4}
$$

식 (4)의 보간 대상은 식 (3)에서 $\theta$에 더하는 잔차다. 잔차를 두 행렬의 곱으로 표현한다면, 두 인자를 각각 보간한 뒤 곱할 때 서로 다른 끝점의 인자가 곱해지는 교차항이 생긴다. 따라서 인자별 보간은 일반적으로 끝점의 잔차 자체를 가중합한 식 (4)와 다른 결과를 낸다.

### 각도로 보간하는 시작 잡음과 선형으로 보간하는 텍스트 조건

DDIM 역변환으로 깨끗한 잠재 $\mathbf z_{0i}$에서 디노이징 시작점 $\mathbf z_{Ti}$를 구한다. $T$는 전체 확산 스텝 수다. 기본 모델을 사용한 역변환은 특히 실사에서 재구성을 어긋나게 할 수 있다. 저자들은 입력별 LoRA가 적용된 U-Net $\epsilon_{\theta+\Delta\theta_i}$로 해당 이미지를 역변환해 재구성 정확도를 높였다.

두 시작 잡음은 구면 선형 보간(spherical linear interpolation, slerp)으로 섞는다. 식 (5)의 두 사인 가중치는 두 잡음 벡터 사이의 각도 $\phi$와 프레임 위치 $\alpha$에 따라 각 끝점의 기여를 조절한다.

$$
\mathbf z_{T\alpha}
=
\frac{\sin((1-\alpha)\phi)}{\sin\phi}\,\mathbf z_{T0}
+
\frac{\sin(\alpha\phi)}{\sin\phi}\,\mathbf z_{T1}.
\tag{5}
$$

각도 $\phi$는 같은 순서로 벡터화한 두 잡음 지도의 내적을 노름의 곱으로 나눈 값에서 구한다.

$$
\phi=\arccos\!\left(
\frac{\mathbf z_{T0}^{\top}\mathbf z_{T1}}
{\|\mathbf z_{T0}\|\|\mathbf z_{T1}\|}
\right).
$$

두 벡터의 노름과 $\sin\phi$가 모두 0이 아닐 때 이 계산이 정의된다. 텍스트 조건은 정렬된 두 임베딩의 대응 성분을 선형 보간한다. 논문의 예에서는 낮과 밤을 나타내는 조건 사이를 보간하면 밝기가 점진적으로 바뀐다.

$$
\mathbf c_\alpha=(1-\alpha)\mathbf c_0+\alpha\mathbf c_1.
\tag{6}
$$

디노이징을 시작하기 전에는 적응형 인스턴스 정규화(adaptive instance normalization, AdaIN)로 보간 잠재 잡음의 평균과 표준편차를 조정해 프레임 사이의 색과 밝기의 일관성을 높인다. 이후 보간한 LoRA가 적용된 U-Net에 $\mathbf c_\alpha$를 주고 DDIM으로 디노이징한다.

## 역확산 초반에 두 끝점의 키와 값을 주입한다

LoRA와 잠재 잡음을 함께 섞어도 인접 프레임의 세부 텍스처는 갑자기 바뀔 수 있다. DiffMorpher는 이미지 편집의 어텐션 제어에서 착안해 중간 프레임의 U-Net이 두 끝점의 공간 특징을 참조하도록 한다.

쿼리 $Q$의 행은 질의 위치, 키 $K$와 값 $V$의 행은 참조 위치에 대응한다. $Q$와 $K$의 특징 차원은 $d_k$로 같다. 식 (2)는 쿼리와 키의 내적을 $\sqrt{d_k}$로 나눈 뒤, 참조 위치 축에 소프트맥스(softmax)를 적용해 $V$를 합칠 가중치를 구한다. 자기 어텐션의 $K,V$는 공간 특징에서 나오고, 교차 어텐션(cross-attention)의 $K,V$는 텍스트 임베딩에서 나온다.

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
\tag{2}
$$

교체가 디노이징 후반까지 이어지면 세부 텍스처가 흐려질 수 있다. DiffMorpher는 $\lambda\in(0,1)$에 대해 역확산 순서상 초반 $\lambda T$ 스텝에만 교체를 적용한다. 각 적용 시점 $t$에서 두 끝점의 잠재 $\mathbf z_{ti}$를 각각 해당 LoRA가 적용된 U-Net에 넣어 업샘플링 블록의 자기 어텐션에서 $K_i,V_i$를 얻는다. 같은 시점과 같은 블록에서 얻은 행렬끼리 다음과 같이 섞는다.

$$
\begin{aligned}
K_\alpha&=(1-\alpha)K_0+\alpha K_1,\\
V_\alpha&=(1-\alpha)V_0+\alpha V_1.
\end{aligned}
\tag{7}
$$

중간 프레임의 U-Net은 현재 잠재에서 계산한 $Q$로 보간된 키 $K_\alpha$에 대한 가중치를 구하고, 그 가중치로 보간된 값 $V_\alpha$를 읽는다. 교체 구간이 지난 뒤에는 중간 U-Net이 자체적으로 계산한 $K,V$를 사용해 세부 텍스처를 생성한다.

## 인접 프레임의 지각 거리로 보간 위치를 다시 잡는다

등간격으로 $\alpha$를 늘려도 이미지 내용이 바뀌는 속도는 구간마다 다를 수 있다. DiffMorpher는 먼저 $\alpha_i=i/n$ ($i=0,\ldots,n$)에서 양 끝점을 포함한 $n+1$개 프레임을 얻는다. 인접 쌍의 지각 거리를 $d_i=D(I_{\alpha_i},I_{\alpha_{i+1}})$ ($i=0,\ldots,n-1$)로 두고, 변화가 큰 구간에 프레임을 더 촘촘히 배치해 인접 거리의 편차를 줄인다.

논문은 식 (8)에서 각 인접 거리의 비중 $d_i/\bar D$로 구간별 함수 $p(\alpha)$를 정의한다. $\bar D=\sum_{i=0}^{n-1}d_i$는 인접 거리의 합이다. 식 (8)의 마지막 조건은 $\alpha_{n-1}\leq\alpha_n$으로 인쇄되어 조회 변수 $\alpha$가 빠져 있다. 식 (9)는 $p$를 0부터 $\alpha$까지 적분한다.

$$
P(\alpha)=\int_0^\alpha p(x)\,dx.
\tag{9}
$$

논문은 $P'$를 $P$의 역함수로 표기하고, 새 프레임 위치를 $\hat\alpha_i=P'(i/n)$ ($i=0,\ldots,n$)으로 제시한다.

거리 비중을 어떻게 누적하느냐에 따라 역함수에 넣을 수 있는 값의 범위가 달라진다. $\bar D>0$에서 $d_i/\bar D$를 각 구간의 **누적 증가량**으로 합하면 마지막 값은 1이다. 마지막 구간까지 폭 $1/n$이라고 가정하고 같은 비중을 각 구간의 **높이**로 적분하면 끝값은 $1/n$이다. $n>1$이면 이 적분의 치역으로는 $0$부터 $1$까지의 질의를 모두 처리할 수 없다. 지각 거리가 0인 구간은 누적값이 평평하므로 하나의 누적값에 여러 보간 위치가 대응할 수 있다.

재배치에는 초기 시퀀스 생성과 인접 거리 계산이 먼저 필요하다. 새 $\alpha$에서 프레임을 생성할 때는 모델 잔차, 시작 잡음, 텍스트 조건도 그 위치에 맞춰 보간한다.

## MorphBench에서 프레임 품질과 전환 속도를 평가한다

MorphBench 평가는 일반 객체의 변형(metamorphosis)과 애니메이션(animation)을 다룬다. 비교군은 Warp & Blend, GAN 기반의 DGP와 StyleGAN-XL, 확산 기반의 DDIM과 Diff.Interp.다. 확산 기반 비교군도 Stable Diffusion v2.1-base를 사용한다.

| 지표 | 측정하는 값 |
|---|---|
| FID ↓ | 입력 이미지 분포와 생성 이미지 분포의 거리. 보간 영상에서 두 장씩 무작위로 표집해 구한 FID를 10회 평균한다. |
| PPL ↓ | 17프레임 시퀀스에서 인접 프레임 사이의 지각 손실을 합한 값. |
| PDV ↓ | 17프레임 시퀀스마다 인접 프레임 사이 지각 손실의 분산을 구하고, 테스트 세트에서 평균한 값. |

표 1의 각 셀은 **FID / PPL / PDV** 순서다.

| 방법 | Metamorphosis | Animation | Overall |
|---|---:|---:|---:|
| Warp & Blend | 79.63 / 15.97 / 4.64 | 56.86 / 9.58 / 0.99 | 67.57 / 14.27 / 3.67 |
| DGP | 150.29 / 29.65 / 79.40 | 194.65 / 27.50 / 34.21 | 138.20 / 29.08 / 67.35 |
| StyleGAN-XL | 122.42 / 41.94 / 181.50 | 133.73 / 33.43 / 37.95 | 112.63 / 39.67 / 143.22 |
| DDIM | 95.44 / 27.80 / 302.83 | 174.31 / 18.70 / 249.16 | 101.68 / 25.38 / 288.51 |
| Diff.Interp. | 169.07 / 108.51 / 135.95 | 148.95 / 96.12 / 49.27 | 146.66 / 105.23 / 112.84 |
| DiffMorpher | 70.49 / 18.19 / 22.93 | 43.15 / 5.14 / 3.55 | 54.69 / 21.10 / 21.42 |

DiffMorpher는 두 시나리오에서 가장 낮은 FID를 기록했고, Overall에서는 GAN·확산 기반 비교군보다 세 지표가 모두 낮았다. Warp & Blend는 DiffMorpher보다 Overall PPL과 PDV가 낮았다. 저자들은 연속적인 워핑과 블렌딩이 프레임 사이의 지각 거리를 작고 고르게 유지하면서도 잔상을 남길 수 있다고 설명한다. 그림 4의 Warp & Blend 결과에서는 두 자동차의 윤곽과 개의 두 자세가 중간 프레임에 겹쳐 보인다.

![자동차 변형과 개의 자세 변화에 대한 Warp & Blend, GAN 기반 방법, 확산 기반 방법과 DiffMorpher의 결과 비교](/assets/img/posts/diffmorpher-unleashing-the-capability-of-diffusi/figure4.jpg){: w="700" }
_그림 4. 같은 입력 쌍에 대해 방법별 모핑 프레임을 비교한다._

대응이 뚜렷한 입력 쌍을 사용한 정성 예시에서 저자들은 대응점 주석을 제공하지 않아도 두 입력 사이의 세밀한 대응이 중간 프레임에 나타났다고 보고한다.

![의자, 인물, 동물, 파도, 건물의 입력 쌍을 잇는 모핑 예시](/assets/img/posts/diffmorpher-unleashing-the-capability-of-diffusi/figure5.jpg){: w="800" }
_그림 5. 같은 확산 모델로 여러 범주와 스타일의 입력 쌍을 보간한 결과다._

## LoRA에서 재배치까지의 누적 비교와 어텐션 교체 비율

표 2는 DDIM에 각 구성요소를 누적해 적용한 비교다.

| 설정 | FID ↓ | PPL ↓ | PDV ↓ |
|---|---:|---:|---:|
| DDIM | 101.68 | 25.38 | 288.51 |
| + LoRA 보간 | 44.40 | 21.81 | 249.33 |
| + 자기 어텐션 보간·교체 | 44.90 | 19.86 | 157.73 |
| + AdaIN 및 프레임 재배치 | 54.69 | 21.10 | 21.42 |

FID는 LoRA 보간을 추가했을 때 가장 크게 내려갔다. 자기 어텐션 보간·교체를 더하자 PPL과 PDV가 낮아졌다. 그림 6(b)의 LoRA 보간 예시에서는 7번째와 8번째 이미지 사이에 급격한 변화가 남았고, 교체를 추가한 그림 6(c)에서는 그 변화가 줄었다.

AdaIN과 프레임 재배치를 함께 적용한 마지막 행에서는 PDV가 크게 내려갔고 FID와 PPL은 직전 행보다 높아졌다. 저자들은 재배치 전 프레임이 양 끝점의 내용에 더 가깝게 몰려 있던 점으로 FID 차이를 설명한다. 색과 밝기에 관해서는 시작 잡음에 AdaIN을 적용한 뒤 프레임 사이의 일관성이 높아졌다고 정성적으로 보고했다.

![두 의자 사이의 전환에서 DDIM, LoRA 보간, 어텐션 교체, 프레임 재배치를 누적 비교한 네 시퀀스](/assets/img/posts/diffmorpher-unleashing-the-capability-of-diffusi/figure6.jpg){: w="800" }
_그림 6. 어텐션 교체를 적용한 (c)에서도 가운데 구간의 변화가 양 끝 구간보다 빠르다. 재배치를 적용한 (d)에서는 변화가 인접 프레임에 더 고르게 분포한다._

표 3은 $\lambda=0$으로 교체를 생략하는 설정부터 $\lambda=1$로 모든 디노이징 스텝에서 교체하는 설정까지 비교한다. 실험한 범위에서 교체 비율을 높일수록 PPL과 PDV는 계속 낮아졌고, FID는 오르내렸다.

| $\lambda$ | FID ↓ | PPL ↓ | PDV ↓ |
|---:|---:|---:|---:|
| 0 | 53.78 | 23.85 | 81.15 |
| 0.2 | 52.99 | 23.25 | 62.64 |
| 0.4 | 53.45 | 22.26 | 36.26 |
| 0.6 | 54.69 | 21.10 | 21.42 |
| 0.8 | 52.47 | 19.49 | 15.79 |
| 1 | 55.84 | 17.85 | 12.86 |

그림 7의 건물 예시에서는 $\lambda>0.6$일 때 중간 프레임의 텍스처가 흐려지기 시작한다. 저자들은 대체로 $0.4$에서 $0.6$ 사이가 잘 작동했다고 보고하고, 전환의 매끄러움과 세부 묘사를 함께 고려해 $\lambda=0.6$을 선택했다.

![자기 어텐션 교체 비율이 0부터 1까지 달라질 때 건물 중간 프레임의 텍스처 변화](/assets/img/posts/diffmorpher-unleashing-the-capability-of-diffusi/figure7.png){: w="800" }
_그림 7. 두 건물 사이의 한 중간 프레임에서 자기 어텐션 교체 비율을 바꿔 비교했다._
