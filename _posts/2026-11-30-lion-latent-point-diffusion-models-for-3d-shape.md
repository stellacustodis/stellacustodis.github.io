---
title: "LION: Latent Point Diffusion Models for 3D Shape Generation"
seo_title: "LION 논문 리뷰: 잠재 점 확산으로 3D 형상 생성하기"
date: 2026-11-30 00:20:01 +0900
permalink: /posts/lion-latent-point-diffusion-models-for-3d-shape/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, point-cloud, 3d-generation, variational-autoencoder]
description: "LION은 3D 점군의 전역 형상과 잠재 점을 계층형 VAE로 인코딩하고 두 잠재 공간에서 확산 모델을 학습한다. 생성 결과를 ShapeNet에서 비교하고, 같은 잠재 공간을 복셀 유도 합성과 형상 보간에 활용하는 방법을 살펴본다."
related: [auto-encoding-variational-bayes, sealion-semantic-part-aware-latent-point-diffusi]
paper:
  authors: "Xiaohui Zeng, Arash Vahdat, Francis Williams, Zan Gojcic, Or Litany, Sanja Fidler, Karsten Kreis"
  venue: "NeurIPS 2022"
  presentation: "Poster"
  institutions: ["NVIDIA", "University of Toronto", "Vector Institute"]
  notable_authors: ["Sanja Fidler"]
  code: "https://nv-tlabs.github.io/LION"
---

## 3D 점군의 형상 편집과 메시 출력

3D 점군(point cloud)의 전체 윤곽을 유지하면서 날개나 다리 같은 세부 구조를 바꾸는 것은 형상 편집의 한 예다. LION은 계층형 변분 오토인코더(variational autoencoder, [VAE](/posts/auto-encoding-variational-bayes/))로 점군을 전역 형상 벡터와 점 구조를 유지한 잠재 표현으로 인코딩하고, 두 표현의 분포를 계층형 확산 모델로 학습한다. 디코더에서 점군을 얻은 뒤에는 표면 복원 모델을 연결해 메시(mesh)를 만들 수 있다.

## 좌표와 특징을 함께 담는 계층형 점군 VAE

[Point-Voxel Diffusion](/posts/3d-shape-generation-and-completion-through-point/)(PVD)은 원래 점군에 직접 잡음을 더하고 제거한다. Diffusion Probabilistic Models for 3D Point Cloud Generation(DPM)은 전역 형상 잠재 변수의 분포를 정규화 흐름(normalizing flow)으로 모델링하고, 이 변수를 조건으로 원래 점군에서 점 단위 확산을 수행한다. LION은 이미지 잠재 확산의 접근을 3D에 적용해 전역 형상과 잠재 점의 확산을 모두 잠재 공간에서 수행한다. 잠재 표현에 점 구조를 유지하면 점군에 적용하던 확산과 잡음 제거를 잠재 공간에서도 수행할 수 있고, 기존 점군 처리 아키텍처를 활용할 수 있다.

입력 $x\in\mathbb R^{3\times N}$의 열은 각각 $xyz$ 좌표를 가진 점이다. 첫 인코더는 형상 전체를 요약하는 벡터 $z_0\in\mathbb R^{D_z}$의 사후분포 $q_\phi(z_0\mid x)$를 예측한다. 여기서 뽑은 $z_0$과 입력 $x$를 받은 둘째 인코더는 $q_\phi(h_0\mid x,z_0)$를 예측한다. $h_0\in\mathbb R^{(3+D_h)\times N}$은 $N$개의 잠재 점으로 구성되며, 각 열에 좌표 세 개와 잠재 특징 $D_h$개가 들어간다. 두 사후분포는 인코더가 평균과 분산을 예측하는 성분별 독립 가우스 분포다.

첫 학습 단계는 인코더 파라미터 $\phi$와 디코더 파라미터 $\xi$에 대해 다음 목적함수를 최대화한다. 기대값은 학습 점군 $x$를 뽑은 뒤 $z_0$, $h_0$를 순서대로 뽑아 계산한다.

$$
\begin{aligned}
\mathcal L_{\mathrm{ELBO}}(\phi,\xi)
={}&\mathbb E_{p(x),\,q_\phi(z_0\mid x),\,q_\phi(h_0\mid x,z_0)}
\Big[
\log p_\xi(x\mid h_0,z_0)\\
&-\lambda_z D_{\mathrm{KL}}\!\left(q_\phi(z_0\mid x)\,\Vert\,p(z_0)\right)
-\lambda_h D_{\mathrm{KL}}\!\left(q_\phi(h_0\mid x,z_0)\,\Vert\,p(h_0)\right)
\Big].
\end{aligned}
\tag{5}
$$

첫 항은 두 잠재 표현에서 원래 점군을 복원하도록 학습하는 항이다. 디코더는 좌표 성분별 라플라스(Laplace) 분포의 평균을 예측하며, 척도는 1로 고정한다. 이때 로그우도의 상수항을 빼면 예측 평균과 원래 좌표 사이의 절대오차 합에 음수를 붙인 값이 남는다. 따라서 복원 로그우도의 최대화는 $L_1$ 복원 오차의 최소화에 해당한다.

결합 사후분포 $q_\phi(z_0\mid x)q_\phi(h_0\mid x,z_0)$와 결합 사전분포 $p(z_0)p(h_0)$의 로그비를 전개하면 전역 벡터와 잠재 점의 항으로 나뉜다. 결합 사후분포에 대해 평균을 내면 전역 벡터의 KL 발산과, $z_0$의 사후분포로 평균한 잠재 점의 조건부 KL 발산이 된다. 두 사전분포는 각각 해당 공간의 표준 가우스다. $\lambda_z$와 $\lambda_h$는 각 표현의 정규화 강도를 조절하며, 두 값이 모두 1일 때 식 (5)는 표준 변분 하한(evidence lower bound, ELBO)이다.

## 정규화된 인코딩을 학습하는 두 잠재 확산 모델

표준 가우스는 VAE의 사전분포이자 두 잡음 제거 확산 모델(denoising diffusion model, DDM)의 평형분포다. 저자들의 설계 근거는 VAE에서 인코딩을 이 분포 쪽으로 정규화하면 잠재 DDM이 실제 인코딩 분포와 표준 가우스 사이에 남은 차이를 학습하면 된다는 것이다. 남은 차이 때문에 VAE의 사전분포에서 직접 뽑은 코드가 품질이 낮은 형상으로 복원될 수 있다. 두 번째 학습 단계에서는 인코더와 디코더를 고정하고, 학습 점군의 사후분포에서 뽑은 $z_0$와 $h_0$에 각각 잠재 DDM을 학습한다.

식 (1)의 정방향 전이는 직전 상태에 $\sqrt{1-\beta_t}$를 곱하고 공분산 $\beta_t I$의 가우스 잡음을 더한다. $T$는 전체 스텝 수, $\beta_t$는 $t$번째 스텝의 잡음 분산이며, $I$는 확산하는 공간의 항등행렬이다. 전이를 누적하면 초기 상태에 곱해지는 계수는 $\alpha_t=\sqrt{\prod_{s=1}^{t}(1-\beta_s)}$가 된다. 직전 스텝의 누적 분산이 $1-\alpha_{t-1}^2$이면 이번 스텝의 분산은 $(1-\beta_t)(1-\alpha_{t-1}^2)+\beta_t=1-\alpha_t^2$다. 따라서 $\sigma_t=\sqrt{1-\alpha_t^2}$로 두면 학습에 필요한 중간 상태를 $x_t=\alpha_t x_0+\sigma_t\epsilon$으로 한 번에 만들 수 있다. 잡음 스케줄은 $T$에서 주변분포가 표준 가우스에 가까워지도록 정한다.

식 (2)의 역과정은 학습되는 평균과 고정 공분산 $\rho_t^2 I$를 갖는 가우스 전이로 구성된다. 평균을 잡음 예측값으로 매개변수화하면, 데이터의 음의 로그우도에 대한 변분 상한은 파라미터에 무관한 상수항을 제외하고 시간별 가중치 $w(t)$를 곱한 잡음 예측 제곱오차인 식 (3)으로 표현된다. LION의 두 잠재 손실은 이 가중치를 1로 둔 형태다. 각 기대값에서 $t$는 $1,\ldots,T$ 중 균일하게 뽑고, $\epsilon$은 확산 대상과 같은 차원의 표준 가우스에서 뽑는다. $z_t=\alpha_t z_0+\sigma_t\epsilon$과 $h_t=\alpha_t h_0+\sigma_t\epsilon$에서 $\epsilon$은 각 손실에 실제로 주입한 잡음을 가리킨다.

$$
\mathcal L_{\mathrm{SM}^{z}}(\theta)
=\mathbb E_{t,\,x,\,z_0,\,\epsilon}
  \left[\|\epsilon-\epsilon_\theta(z_t,t)\|_2^2\right]
\tag{6}
$$

$$
\mathcal L_{\mathrm{SM}^{h}}(\psi)
=\mathbb E_{t,\,x,\,z_0,\,h_0,\,\epsilon}
  \left[\|\epsilon-\epsilon_\psi(h_t,z_0,t)\|_2^2\right].
\tag{7}
$$

식 (6)은 $z_t$에 섞인 잡음을 예측한다. 식 (7)은 $h_t$에 섞인 잡음을 예측하며, 조건으로 **잡음이 섞이기 전의 $z_0$**를 받는다. $h_0$도 이 $z_0$에 조건화된 사후분포에서 뽑으므로, 학습 중에는 동일한 전역 코드가 잠재 점의 인코딩과 잡음 예측에 모두 쓰인다.

점군 인코더와 디코더, 잠재 점 DDM에는 PVD에서 사용한 Point-Voxel CNN([PVCNN](/posts/point-voxel-cnn-for-efficient-3d-deep-learning/))을 채택했다. 전역 코드 조건은 PVCNN 층의 적응형 그룹 정규화(adaptive Group Normalization)로 주입한다. 전역 벡터 DDM은 완전연결 층을 $1\times1$ 합성곱으로 구현한 [ResNet](/posts/deep-residual-learning/)이다. 두 DDM은 혼합 스코어 매개변수화(mixed score parametrization)를 사용한다. 해석적으로 구할 수 있는 표준 가우스 스코어를 기준으로 두고, 학습 모델이 잠재 분포의 스코어를 추정하는 데 필요한 잔차를 예측한다.

## 전역 코드에 조건화된 잠재 점 샘플링

생성 결합분포는 $p_\xi(x\mid h_0,z_0)p_\psi(h_0\mid z_0)p_\theta(z_0)$다. 먼저 $p_\theta(z_0)$에서 전역 코드를 뽑는다. 잠재 점 역과정의 모든 스텝에는 이 코드를 고정해 전달하고, 얻어진 $h_0$와 $z_0$를 디코딩해 점군을 만든다.

식 (4)는 잡음 예측을 사용해 한 스텝을 거슬러 올라가는 갱신식이다. 아래의 $x_t$는 역과정의 일반 표기이며, LION에서는 해당 위치에 $z_t$ 또는 $h_t$가 들어간다.

$$
x_{t-1}=
\frac{1}{\sqrt{1-\beta_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\alpha_t^2}}
\,\epsilon_\theta(x_t,t)\right)
+\rho_t\eta,
\qquad \eta\sim\mathcal N(0,I).
\tag{4}
$$

괄호 안에서는 누적 잡음 척도 $\sqrt{1-\alpha_t^2}$를 사용해 예측값을 역전이의 평균 보정량으로 바꾼다. 마지막 항은 역전이의 표준편차 $\rho_t$에 맞춘 새 잡음이다. 논문이 설명하는 일반적인 샘플링 관례에서는 마지막 전이 $t=1$에서 이 항을 생략한다. 각 공간에서 식 (4)를 $t=T$부터 $1$까지 적용하는 과정을 `reverse`로 쓰면 생성 순서는 다음과 같다.

```text
z_T ← standard Gaussian sample with shape (D_z,)
z_0 ← reverse(z_T, predict_noise = (z, t) → epsilon_theta(z, t))

h_T ← standard Gaussian sample with shape (3 + D_h, N)
h_0 ← reverse(h_T, predict_noise = (h, t) → epsilon_psi(h, z_0, t))

x ← decode(h_0, z_0)
```

## 세 가지 ShapeNet 전처리 조건에서의 1-NNA

단일 클래스 실험에서는 [ShapeNet](/posts/shapenet-an-information-rich-3d-model-repository/)의 비행기, 의자, 자동차에 대해 클래스별 모델을 학습했다. [PointFlow](/posts/pointflow-3d-point-cloud-generation-with-continu/) 분할에서는 학습·테스트 데이터를 데이터셋 전체 기준으로 $[-1,1]$에 정규화한 설정과 형상별로 같은 구간에 정규화한 설정을 따로 평가했다. 전역 정규화 설정의 생성 예시는 형상당 2,048점을 사용한다. ShapeNet-vol도 형상별로 정규화하며, 별도 분할과 전처리를 사용한다. 이 데이터는 SAP의 체적 지도 학습에 필요한 부호 거리장(signed distance field, SDF)을 제공한다.

주 지표인 1-최근접 이웃 정확도(1-NNA)는 생성 집합과 검증 집합의 점군이 최근접 이웃 기준으로 얼마나 구분되는지 측정한다. CD(Chamfer distance)와 EMD(earth mover distance)는 이웃을 찾을 때 사용한 점군 간 거리다. 표의 각 값은 해당 거리로 계산한 점군의 1-NNA다. 원문 표 1~3에서 거리와 클래스별로 가장 낮은 비교 모델의 값과 LION의 값을 뽑았다.

| 원문 표와 데이터 설정 | 클래스 | CD 기준 최저 비교값 | CD 기준 LION | EMD 기준 최저 비교값 | EMD 기준 LION |
|---|---|---:|---:|---:|---:|
| 표 1 · PointFlow 전역 정규화 | 비행기 | 73.82% (PVD) | 67.41% | 64.81% (PVD) | 61.23% |
| 표 1 · PointFlow 전역 정규화 | 의자 | 56.26% (PVD) | 53.70% | 53.32% (PVD) | 52.34% |
| 표 1 · PointFlow 전역 정규화 | 자동차 | 54.55% (PVD) | 53.41% | 53.83% (PVD) | 51.14% |
| 표 2 · PointFlow 형상별 정규화 | 비행기 | 81.23% (ShapeGF) | 76.30% | 80.86% (ShapeGF) | 67.04% |
| 표 2 · PointFlow 형상별 정규화 | 의자 | 58.01% (ShapeGF) | 56.50% | 61.25% (ShapeGF) | 53.85% |
| 표 2 · PointFlow 형상별 정규화 | 자동차 | 61.79% (ShapeGF) | 59.52% | 57.24% (ShapeGF) | 49.29% |
| 표 3 · ShapeNet-vol | 비행기 | 66.46% (PVD) | 53.47% | 56.06% (PVD) | 53.84% |
| 표 3 · ShapeNet-vol | 의자 | 57.09% (IM-GAN) | 52.07% | 57.90% (PVD) | 48.67% |
| 표 3 · ShapeNet-vol | 자동차 | 64.49% (PVD) | 54.81% | 55.74% (PVD) | 50.53% |

각 행은 같은 데이터 분할과 정규화 조건 안의 비교다. LION은 세 설정의 모든 클래스에서 CD와 EMD 기준 1-NNA가 비교 모델보다 낮았다. 차이의 크기는 거리에 따라서도 달랐다. ShapeNet-vol 비행기에서 PVD와의 차이는 CD 기준에서 EMD 기준보다 컸다. 논문은 반복 실행에 따른 오차 막대를 보고하지 않았다.

## 클래스 조건 없이 학습한 13개·55개 범주

ShapeNet-vol의 13개 클래스를 합쳐 클래스 레이블 없이 단일 모델을 학습했을 때도 LION은 원문 표 4의 두 열에서 가장 낮은 1-NNA를 기록했다. 비교 모델 중 최저값은 CD 기준으로 [ShapeGF](/posts/gradient-fields-for-shape-generation/), EMD 기준으로 PVD에 해당한다.

| 모델 | CD 기준 1-NNA | EMD 기준 1-NNA |
|---|---:|---:|
| ShapeGF | 55.65% | 59.00% |
| DPM | 62.30% | 86.50% |
| PVD | 58.65% | 57.85% |
| LION | 51.85% | 48.95% |

그림 8에서 같은 열의 샘플들은 13클래스 모델이 하나의 $z_0$를 고정하고 $h_0$만 다시 뽑아 얻은 결과다. 샘플이 전체 윤곽을 공유하면서 세부 형태가 달라지는 모습은 이 실험에서 두 잠재 표현의 역할이 어떻게 나뉘는지 보여준다. 저자들은 §5.6에서 계층형 VAE와 조건부 잠재 DDM의 설계 이점을 부록 F.1의 절제 실험(ablation study)으로 정량적으로 확인했다고 보고했다.

13클래스 모델의 생성 예시에는 점군과 복원 메시가 함께 제시됐다. 55개 범주를 함께 학습한 모델의 무조건 생성 결과는 점군 예시로 제시됐다. 여기에는 학습 예시가 39개인 모자 클래스의 생성 사례도 포함된다.

## 머그·병·동물의 소량 데이터 학습

소량 데이터 실험에서는 ShapeNet의 머그 149개와 병 340개, TurboSquid의 동물 에셋 553개로 각각 모델을 학습했다. 그림 10의 생성 예시에서는 머그 손잡이와 병 입구의 형태, 동물의 체형과 자세가 샘플마다 달라진다.

![머그·병·동물 데이터로 각각 학습한 LION의 생성 사례](/assets/img/posts/lion-latent-point-diffusion-models-for-3d-shape/figure10.jpg){: w="800" }
_그림 10. 왼쪽부터 머그, 병, 동물의 생성 사례다. 위는 생성 점군, 아래는 복원 메시다._

## 확산 스텝에 따른 복셀 입력 충실도와 생성 품질

주어진 형상의 변형을 만들 때는 인코딩 $z_0,h_0$를 중간 스텝 $\tau<T$까지 확산해 $z_\tau,h_\tau$를 만든 뒤, 그 지점에서 역과정을 시작한다. 논문은 이 절차를 확산–잡음 제거(diffuse-denoise)라고 부른다. 적은 스텝을 쓰면 원래 인코딩의 신호가 많이 남아 전체 윤곽을 유지한 변형을 만들 수 있다. 더 많은 스텝을 쓰면 역과정에서 새로 정해지는 부분이 늘어난다.

거친 복셀(voxel) 형상을 사용할 때는 복셀의 표면에서 점을 샘플링해 인코더에 넣는다. 디코더를 고정한 채 식 (5)와 유사한 목적함수로 인코더를 미세조정하되, 재구성 목표는 복셀화하기 전의 깨끗한 점군으로 둔다. 잡음이 섞인 점군에도 같은 학습 절차를 적용할 수 있다. 입력에서 얻은 잠재 코드는 기존 잠재 DDM을 재사용해 확산–잡음 제거를 거치며, 같은 입력에서도 세부가 다른 여러 형상을 만들 수 있다.

원문의 그림 12는 비행기 검증 집합을 복셀화하거나 가우스·균일·이상치 잡음을 적용한 뒤, 깨끗한 원본과 출력 사이의 재구성 거리를 비교한다. 왼쪽 축은 $\mathrm{CD}\;(\times10^{-4})$, 오른쪽 축은 $\mathrm{EMD}\;(\times10^{-3})$이며, 실선은 CD, 점선은 EMD다. LION은 대부분의 입력 조건에서 재구성 거리가 가장 낮았다. PVD와 DPM은 가우스·균일 잡음에서는 비교적 양호했고, 이상치 잡음과 복셀 입력에서는 오차가 컸다.

0스텝 복셀 유도에서 PVD와 DPM은 복셀 표면을 점으로 바꾼 입력을 그대로 출력한다. LION은 미세조정된 인코더가 만든 잠재 코드를 곧바로 디코딩해 복셀화 전의 깨끗한 형상을 추정한다. 그림 11의 50스텝 사례에서는 특히 PVD의 출력이 입력 복셀을 크게 벗어났고, LION은 입력 복셀과 부합하면서 세부가 다른 형상을 생성했다.

원문의 그림 13은 비행기 복셀 유도 실험에서 출력 점군 집합과 검증 집합 사이의 1-NNA를 측정한다. 입력에 대한 충실도를 평가할 때는 출력 점군을 다시 복셀화한다. 입력과 출력이 차지한 복셀 집합의 교집합 크기를 합집합 크기로 나눈 값(intersection over union, IoU)을 표본별로 구해 평균한다. LION에서는 확산–잡음 제거 스텝이 늘수록 1-NNA와 평균 복셀 IoU가 전반적으로 낮아졌다. 검증 집합에 더 가까운 출력을 얻는 동안 입력 복셀과의 겹침은 줄어든 것이다. 저자들은 이 실험에서 LION이 PVD와 DPM보다 두 지표 사이의 균형을 더 잘 맞췄다고 보고했다.

## 가우스 공간의 형상 보간과 SAP 표면 복원

형상 보간은 두 입력을 VAE로 인코딩한 뒤, 확률 흐름 상미분방정식(probability flow ODE)을 사용해 각 잠재 표현을 해당 확산 모델의 표준 가우스 공간으로 옮겨 수행한다. 그 공간에서 구면 보간(spherical interpolation)을 하고, 중간 코드를 ODE로 되돌려 디코딩한다. 저자들은 두 입력 사이의 형태가 연속적으로 달라지는 메시 예시를 제시했다.

메시 출력에는 미분 가능한 푸아송 표면 복원(Poisson surface reconstruction)을 사용하는 Shape As Points(SAP)를 연결한다. SAP를 LION의 출력에 맞추는 데에는 깨끗한 점군을 인코딩한 뒤 짧은 확산–잡음 제거를 거쳐 다시 디코딩한 데이터를 사용한다. 이 절차는 원본 형상의 전체 윤곽을 대체로 유지하면서 무조건 생성 점군에서 관찰되는 것과 비슷한 잡음을 만든다. SAP는 이런 입력에서 표면을 복원하도록 미세조정된다.

## CLIP 조건부 형상 생성과 Text2Mesh 표면 스타일링

렌더링 이미지의 [CLIP](/posts/transferable-visual-models-from-natural-language/) 임베딩을 조건으로 잠재 DDM을 학습한 확장에서는 텍스트 프롬프트를 바탕으로 의자나 자동차의 형상을 생성하거나, 단일 RGB 이미지에 부합하는 3D 형상을 생성한다. Text2Mesh 실험에서는 이미 생성된 LION 메시를 입력으로 받아 렌더링 결과가 텍스트 프롬프트와 맞도록 텍스처를 만들고 메시를 다듬는다.

![LION 메시를 텍스트 프롬프트에 따라 스타일링한 Text2Mesh 결과](/assets/img/posts/lion-latent-point-diffusion-models-for-3d-shape/figure14.png){: w="800" }
_그림 14. 위는 스타일링한 메시를 렌더링한 결과이며, 아래는 각 입력 프롬프트다._

기본 LION의 생성 범위는 단일 물체의 3D 점군이다. 형상과 텍스처를 함께 생성하는 방법과 여러 물체를 포함한 3D 장면 합성은 저자들이 제시한 후속 과제다.

## DDIM 25스텝의 생성 시간과 GPU 학습 자원

주 실험에 사용한 1,000스텝 DDPM 샘플링에는 형상당 약 27.12초가 걸렸다. 25스텝 DDIM 설정에서는 형상당 0.89초가 걸렸다. 단일·다중 클래스 표의 1-NNA는 주 실험의 정량 결과이며, 그림 15는 25스텝에서 얻은 형상을 정성 예시로 제시한다.

주 모델의 학습에는 상당한 GPU 자원이 필요했다. 저자들은 계산 자원을 아끼기 위해 유사한 학습 설정의 반복 실행을 피했다고 밝혔다.
