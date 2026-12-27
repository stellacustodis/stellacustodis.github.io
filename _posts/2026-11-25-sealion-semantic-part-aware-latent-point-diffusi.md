---
title: "SeaLion: Semantic Part-Aware Latent Point Diffusion Models for 3D Generation"
seo_title: "SeaLion 논문 리뷰: 파트 분할까지 함께 하는 3D 점군 생성"
date: 2026-11-25 16:29:31 +0900
permalink: /posts/sealion-semantic-part-aware-latent-point-diffusi/
categories:
  - AI
  - Paper Review
tags: [paper-review, latent-diffusion, point-cloud, semantic-segmentation, 3d-generation]
description: "SeaLion은 잠재점의 잡음과 파트 분할을 함께 예측하고, 분할 예측을 조건으로 3D 점군의 좌표를 생성한다. 같은 의미의 파트를 비교하는 챔퍼 거리로 ShapeNet과 IntrA의 생성 점군을 평가한다."
related: [auto-encoding-variational-bayes]
paper:
  authors: "Dekai Zhu, Yan Di, Stefan Gavranovic, Slobodan Ilic"
  venue: "CVPR 2025"
  presentation: "Poster"
  institutions: ["Technical University of Munich", "Siemens AG"]
---

## 파트별 조립과 SeaLion의 잠재점 공동 생성

SeaLion은 3D 점군(point cloud)의 좌표와 점별 의미론적 분할(semantic segmentation) 라벨을 함께 생성한다. 잠재 확산 모델이 전체 형상의 잠재점에서 잡음과 파트 라벨을 예측하고, 디코더는 그 라벨을 조건으로 좌표를 생성한다. 평가에도 파트 라벨을 사용해 같은 의미의 파트끼리 비교한 거리를 형상 단위로 합친다.

PVD와 DPM은 점 좌표에 직접 확산을 적용한다. Lion은 전체 형상을 나타내는 전역 잠재 벡터와 점별 구조를 담는 잠재점을 먼저 학습하고, 두 잠재 표현에 각각 확산을 적용한다. SeaLion은 Lion의 계층 구조를 이어받아 점 단위 확산의 중간 표현에 분할 예측을 연결한다. 확산 모델의 중간 활성화가 영상 분할에 필요한 의미 정보를 담을 수 있다는 선행 연구가 이 설계의 출발점이다.

DiffFacto는 의미가 지정된 파트를 개별 확산 모델로 생성하고 파트별 자세를 예측해 하나의 형상으로 조립한다. 이 구조에서는 개별 파트가 그럴듯해도 조립된 형상에서 파트의 위치와 크기가 어울리는지 따로 살펴야 한다. SeaLion의 점 단위 확산은 모든 파트의 잠재점을 한 번에 처리하므로, 잡음과 분할을 예측할 때 전체 형상의 점 구조를 함께 본다.

## 점별 파트 인코딩으로 좌표를 복원하는 계층형 VAE

점 $n$개로 구성된 입력을 $x\in\mathbb{R}^{n\times3}$, $c$개 파트에 대한 분할 인코딩을 $y\in\mathbb{R}^{n\times c}$로 둔다. $y$의 각 행은 $x$의 같은 행에 있는 점에 대응한다. 전역 잠재 벡터 $z_0\in\mathbb{R}^{d_z}$는 전체 형상을 나타내고, 잠재점 $h_0\in\mathbb{R}^{n\times d_h}$는 점별 특징을 담는다. 전역 인코더 $\phi_z$가 $x$에서 $z_0$의 사후분포를 정하면, 점 단위 인코더 $\phi_h$와 디코더 $\xi_h$는 다음과 같이 동작한다.

$$
h_0 \leftarrow \phi_h(x,y,z_0), \qquad
\hat{x} \leftarrow \xi_h(h_0,y,z_0).
\tag{2}
$$

조건부 변분 오토인코더(variational autoencoder, [VAE](/posts/auto-encoding-variational-bayes/))의 인코더는 각 점의 파트 정보를 활용해 잠재점을 만들고, 디코더는 그 잠재점과 파트 정보를 받아 점의 좌표를 복원한다. 두 모듈은 4층 Point-Voxel CNN([PVCNN](/posts/point-voxel-cnn-for-efficient-3d-deep-learning/))을 기반으로 한다. 전역 조건 $z_0$는 점-복셀 합성곱 블록의 적응형 그룹 정규화(adaptive group normalization)에 들어가며, 분할 인코딩 $y$는 각 층의 중간 특징과 이어 붙인다.

![조건부 좌표 재구성 학습과 전역·점 단위 역확산 추론의 흐름](/assets/img/posts/sealion-semantic-part-aware-latent-point-diffusi/figure2.jpg){: w="800" }
_그림 2. (a) 정답 파트 인코딩을 사용하는 학습 경로. (b) 예측한 파트 인코딩을 사용하는 추론 경로._

논문이 학습 첫 단계에서 최대화하는 가중 변분 하한(evidence lower bound, ELBO)은 식 (6)이다. $q_{\phi_z}$와 $q_{\phi_h}$는 각각 $z_0$와 $h_0$를 샘플링하는 사후분포이고, $p_{\xi_h}(x\mid h_0,y,z_0)$는 디코더가 입력 좌표에 부여하는 조건부 우도다.

$$
\begin{aligned}
\mathcal{L}(\phi_z,\phi_h,\xi_h)
= \mathbb{E}_{x,z_0,h_0}\bigl[
&\log p_{\xi_h}(x\mid h_0,y,z_0)\\
&-\lambda_z D_{\mathrm{KL}}\bigl(q_{\phi_z}(z_0\mid x)\,\|\,\mathcal{N}(0,I)\bigr)\\
&-\lambda_h D_{\mathrm{KL}}\bigl(q_{\phi_h}(h_0\mid x,y,z_0)\,\|\,\mathcal{N}(0,I)\bigr)
\bigr].
\end{aligned}
\tag{6}
$$

재구성 항은 잠재 표현이 입력 좌표를 복원하는 데 필요한 정보를 담도록 한다. 두 쿨백–라이블러(Kullback–Leibler, KL) 항은 전역 벡터와 잠재점의 사후분포가 각각 표준 정규분포에서 벗어나는 정도에 페널티를 준다. $\lambda_z$와 $\lambda_h$가 각 잠재 공간의 정규화 강도를 결정한다. 학습의 두 번째 단계에서는 이렇게 얻은 전역 벡터와 잠재점의 분포를 각각 확산 모델로 학습한다.

## 공유 하향 경로에서 잡음과 분할 예측이 갈라진다

잡음 제거 확산 확률 모델(denoising diffusion probabilistic model, [DDPM](/posts/ddpm/))은 학습 시 $t\sim\operatorname{Uniform}\{1,\ldots,T\}$를 뽑고 깨끗한 표본 $x_0$에 가우시안 잡음 $\epsilon\sim\mathcal N(0,I)$을 섞어 $x_t$를 만든다. 모델은 실제로 섞은 잡음을 예측하도록 학습한다. 조건 정보가 $a$일 때 일반 목적함수는 다음과 같다. 이 식에서 $x_0$와 $x_t$는 확산을 적용하는 공간의 표본이다.

$$
\mathcal{L}(\epsilon_\theta)
=\mathbb{E}_{t,x_0,\epsilon}
\bigl[\|\epsilon_\theta(x_t,t,a)-\epsilon\|_2^2\bigr].
\tag{1}
$$

SeaLion의 점 단위 모듈 $\epsilon_h$는 잡음이 섞인 잠재점 $h_t$, 시점 $t$, 전역 잠재 벡터 $z_0$를 입력으로 받는다. 잡음 예측 $\hat\epsilon_t$는 $h_t$와 같은 $n\times d_h$ 형태이고, 분할 예측 $\hat y_t$는 점마다 $c$개 파트에 대응하는 $n\times c$ 형태다.

$$
\hat\epsilon_t,\ \hat y_t \leftarrow \epsilon_h(h_t,t,z_0).
\tag{3}
$$

점 단위 모듈은 PVCNN을 변형한 U-Net이다. 하향 경로의 입력 층을 $i=0$, 가장 깊은 층을 $i=U$로 두면, 학습 가능한 인코딩 함수 $f_c^i$가 공통 특징 $r_c^i$를 단계적으로 만든다.

$$
r_c^i =
\begin{cases}
h_t, & i=0,\\
f_c^i(r_c^{i-1}), & i\in\{1,\ldots,U\}.
\end{cases}
\tag{4}
$$

잡음 분기의 특징 $r_\epsilon^i$는 가장 깊은 공통 특징에서 출발한다. 이후 각 층에서 한 단계 깊은 잡음 분기의 특징과 같은 층의 공통 특징을 연결($\oplus$)하고, 해당 층의 함수 $f_\epsilon^i$에 전달한다.

$$
r_\epsilon^i =
\begin{cases}
f_\epsilon^i(r_c^i), & i=U,\\
f_\epsilon^i(r_\epsilon^{i+1}\oplus r_c^i),
& i\in\{U-1,\ldots,0\}.
\end{cases}
\tag{5}
$$

분할 분기도 각 해상도의 공통 특징을 받아 자체 상향 경로에서 $r_y^i$를 계산한다. 마지막 층의 $r_\epsilon^0$과 $r_y^0$가 각각 식 (3)의 두 출력이다.

![한 하향 경로에서 잡음과 분할을 위한 두 상향 경로로 이어지는 구조](/assets/img/posts/sealion-semantic-part-aware-latent-point-diffusi/figure3.png){: w="700" }
_그림 3. 공통 특징은 노란색, 잡음 분기의 특징은 녹색, 분할 분기의 특징은 빨간색이다._

전역 확산 모듈 $\epsilon_z$는 잡음이 섞인 전역 잠재 벡터 $z_t$에서 잡음만 예측한다. 점 단위 모듈은 같은 잡음 회귀에 분할 교차 엔트로피(cross-entropy) $H$를 더한다. 두 식의 $\epsilon$은 각 잠재 공간에 실제로 섞은 잡음이고, $y$는 점 단위 모듈을 학습할 때 쓰는 정답 분할 인코딩이다.

$$
\mathcal{L}(\epsilon_z)
=\mathbb{E}_{t,z_0,\epsilon}
\bigl[\|\epsilon_z(z_t,t)-\epsilon\|_2^2\bigr].
\tag{7}
$$

$$
\mathcal{L}(\epsilon_h)
=\mathbb{E}_{t,h_0,\epsilon}
\bigl[\|\hat\epsilon_t-\epsilon\|_2^2+\lambda_{\mathrm{seg}}H(y,\hat y_t)\bigr].
\tag{8}
$$

식 (8)의 첫 항은 역확산에 필요한 잡음 예측을 학습시킨다. 두 번째 항은 잡음이 남아 있는 시점에도 각 점의 파트를 구별하도록 감독한다. $\lambda_{\mathrm{seg}}$는 이 감독 신호의 상대적인 가중치다.

## 역확산 중 모은 파트 예측이 좌표 디코딩의 조건이 된다

추론은 가우시안 잡음에서 전역 잠재 벡터 $z_0$를 생성하는 단계로 시작한다. 점 단위 역확산 동안에는 이 벡터를 고정해 조건으로 사용한다. 각 시점의 분할 예측을 모으는 지수이동평균(exponential moving average, EMA)의 평활 계수는 0.1이다. 논문의 추론 순서를 의사코드로 나타내면 다음과 같다.

```text
z₀ ← 가우시안 잡음에서 전역 역확산으로 생성
h_T ← 점 단위 역확산을 시작할 가우시안 잡음
t = T, T−1, …, 1에서
    잡음 예측, 분할 예측 ← εh(h_t, t, z₀)
    분할 예측을 지수이동평균에 반영
    h_{t−1} ← 잡음 예측으로 한 단계 역확산한 잠재점
t = 0에서
    분할 예측 ← εh(h₀, 0, z₀)의 분할 출력
    분할 예측을 지수이동평균에 반영
ŷ ← t = 0까지 반영한 지수이동평균 결과
x̂ ← ξh(h₀, ŷ, z₀)
```

Lion에 사전 학습된 분할 모델을 붙이는 비교 방식은 좌표 생성이 끝난 뒤 라벨을 부여한다. SeaLion은 점 단위 역확산 중에 분할을 예측한다. 그림 2(b)처럼 추론에서는 학습 때 정답 인코딩 $y$가 들어가던 디코더에 최종 예측 $\hat y$를 넣는다. 저자들은 이 조건부 디코딩이 생성 좌표와 파트 라벨의 정합성을 높인다고 설명한다.

[ShapeNet](/posts/shapenet-an-information-rich-3d-model-repository/) 비행기 범주의 시점별 분할 성능을 평균 교집합 대 합집합 비율(mean intersection over union, mIoU)로 측정하자, $t$가 $T$에서 0으로 감소하는 동안 mIoU는 전반적으로 높아졌다. 이 범주에서는 잡음이 적은 시점의 잠재점이 분할에 더 유용했다.

![ShapeNet 비행기 범주의 확산 시점별 분할 mIoU와 EMA 적용 전후 곡선](/assets/img/posts/sealion-semantic-part-aware-latent-point-diffusi/figure5.png){: w="700" }
_그림 5. ShapeNet 비행기 범주의 시점별 분할 mIoU. 연한 선은 EMA 적용 전, 진한 선은 적용 후다._

## 같은 파트끼리 비교하고 형상 단위로 거리를 합산한다

mIoU로 점별 라벨 정확도를 측정하려면 비교할 정답 분할이 필요하다. 새로 생성한 점군에는 이 정답이 없고, 일반 챔퍼 거리(Chamfer distance, CD)는 좌표가 가까우면 서로 다른 의미의 파트에 속한 점도 대응시킨다. 논문이 제안한 파트 인식 챔퍼 거리(part-aware Chamfer distance, p-CD)는 라벨을 고려해 두 형상 사이의 거리를 계산한다.

DiffFacto의 1-NNA-P는 식 (9)처럼 각 파트의 실제·생성 표본을 합친 뒤, CD로 자기 자신을 제외한 최근접 이웃을 고른다. 같은 출처에서 온 이웃의 비율을 파트마다 구해 평균한다. 접합 지표(SNAP)는 맞닿는 파트가 얼마나 긴밀하게 연결되어 있는지 측정한다. 실제 데이터의 서로 다른 형상에서 파트를 골라 조립하고 접합부를 맞추면, 전체 조합이 부자연스러워도 두 지표에서 좋은 평가를 받을 수 있다.

![실제 파트를 교차 조립해 파트별 점수와 접합 점수의 한계를 보여 주는 사례](/assets/img/posts/sealion-semantic-part-aware-latent-point-diffusi/figure4.png){: w="700" }
_그림 4. 개별 파트의 형상과 접합부의 밀착도를 유지한 조립도 전체적으로는 부자연스러울 수 있다._

p-CD는 두 형상에 동일한 파트 집합 $P$가 있을 때, 같은 라벨의 점 부분집합 $x_p^1$과 $x_p^2$를 비교한다. $q_1,q_2\in\mathbb{R}^3$는 각 부분집합에 속한 점의 좌표이고, $|x_p^j|$는 형상 $j$의 파트 $p$에 포함된 점의 수다.

$$
\begin{aligned}
\operatorname{p\text{-}CD}(x^1,x^2)
=\sum_{p\in P}\Biggl[
&\frac{1}{|x_p^1|}\sum_{q_1\in x_p^1}
\min_{q_2\in x_p^2}\|q_1-q_2\|_2^2\\
+{}&\frac{1}{|x_p^2|}\sum_{q_2\in x_p^2}
\min_{q_1\in x_p^1}\|q_1-q_2\|_2^2
\Biggr].
\end{aligned}
\tag{11}
$$

대괄호 안은 식 (10)의 파트별 CD다. 첫 항은 첫 번째 형상의 각 점이 두 번째 형상의 같은 파트에 얼마나 가까운지, 두 번째 항은 반대 방향의 근접도를 계산한다. 각 방향을 출발 쪽의 점 수로 정규화하고, 파트별 거리에는 같은 가중치를 적용해 합산한다. 두 형상의 파트 구성이 다르면 논문은 거리를 $\infty$로 정의한다. 따라서 구현에서는 파트 집합의 일치 여부부터 확인한 뒤 각 부분집합의 최근접 거리를 계산한다.

식 (11)에서 파트별 거리 항을 $d_p(g,r)$로 두고, 생성 형상 $g$와 파트 구성이 같은 실제 후보가 하나 이상 있는 경우를 생각하자. 이 후보들의 집합을 $\mathcal R_P$로 두면 다음 부등식을 얻는다.

$$
\min_{r\in\mathcal R_P}\sum_{p\in P}d_p(g,r)
\;\ge\;
\sum_{p\in P}\min_{r\in\mathcal R_P}d_p(g,r).
$$

왼쪽에서는 실제 형상 하나가 모든 파트의 비교 기준이 된다. 오른쪽에서는 파트마다 가장 잘 맞는 실제 형상을 고를 수 있다. 실제 파트를 모아 만든 형상도 왼쪽의 거리가 작으려면 전체 조합과 잘 맞는 실제 후보가 있어야 한다.

COV(coverage)는 생성 집합이 실제 형상의 다양성을 얼마나 포괄하는지 보여 준다. MMD(minimum matching distance)는 생성 집합에서 잘 맞는 표본에 초점을 두므로 전체 품질과 다양성을 대표하기 어렵다. 논문은 두 측면을 함께 평가하기 위해 p-CD를 거리로 사용한 1-NNA(1-nearest neighbor accuracy)를 주 지표로 삼는다. 실제·생성 표본을 합친 집합에서 각 표본의 자기 자신을 제외하고 p-CD가 가장 작은 이웃을 찾은 뒤, 그 이웃이 같은 출처에서 온 비율을 계산한다. 논문은 두 집합의 분포가 비슷할수록 이 값이 50%에 가까워진다고 해석한다. 아래 실험에서 1-NNA(p-CD)는 모두 50%를 웃돌아 값이 낮아지는 쪽이 두 집합이 덜 구별되는 방향이다.

## ShapeNet과 IntrA의 형상 단위 p-CD 평가

ShapeNet 실험은 공식 분할을 사용하고 비행기, 자동차, 의자, 기타(Guitar), 램프, 테이블의 여섯 범주를 각각 학습·평가한다. IntrA는 MRI에서 재구성한 두개내 동맥류 점군으로, 전문가가 주석한 116개 구간을 학습 93개와 테스트 23개로 무작위 분할했다. 각 구간은 정상 혈관과 동맥류 두 파트로 구성된다. SeaLion은 VAE를 8,000에폭, 확산 모듈을 24,000에폭 학습했다. 두 단계 모두 Adam과 학습률 $10^{-3}$을 사용했다. VAE와 확산 모듈의 파라미터 수는 각각 22.3M과 98.1M이며, 실험 장비는 VRAM 24GB의 NVIDIA RTX 3090이다.

ShapeNet에서 DiffFacto는 공개 가중치로 점군을 생성했다. Lion 비교군은 공개된 생성 점군에 사전 학습된 [PointNet++](/posts/pointnet-deep-hierarchical-feature-learning-on-p/) 또는 SPoTr로 분할 라벨을 붙였다. 표 1의 대시는 각 방법의 공개 가중치나 생성 샘플이 제공된 범주를 벗어난 칸이다.

_표 1. ShapeNet에서 p-CD를 사용한 형상 단위 평가._

| 지표 | 모델 | 비행기 | 자동차 | 의자 | 기타(악기) | 램프 | 테이블 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1-NNA ↓ (%) | Lion + PointNet++ | 68.48 | 79.11 | 65.42 | — | — | — |
| 1-NNA ↓ (%) | Lion + SPoTr | 67.13 | 77.36 | 65.27 | — | — | — |
| 1-NNA ↓ (%) | DiffFacto | 81.67 | 90.51 | 77.34 | — | 67.13 | — |
| 1-NNA ↓ (%) | SeaLion | 65.40 | 73.10 | 63.14 | 62.59 | 61.71 | 63.56 |
| COV ↑ (%) | Lion + PointNet++ | 39.00 | 33.54 | 43.75 | — | — | — |
| COV ↑ (%) | Lion + SPoTr | 42.71 | 35.18 | 44.02 | — | — | — |
| COV ↑ (%) | DiffFacto | 32.26 | 26.58 | 35.37 | — | 46.95 | — |
| COV ↑ (%) | SeaLion | 47.51 | 44.94 | 46.88 | 46.85 | 48.25 | 41.04 |
| MMD ↓ ($\times 10^{-3}$) | Lion + PointNet++ | 5.91 | 8.18 | 17.13 | — | — | — |
| MMD ↓ ($\times 10^{-3}$) | Lion + SPoTr | 6.72 | 8.11 | 16.98 | — | — | — |
| MMD ↓ ($\times 10^{-3}$) | DiffFacto | 7.15 | 9.03 | 20.30 | — | 29.47 | — |
| MMD ↓ ($\times 10^{-3}$) | SeaLion | 6.38 | 7.95 | 16.25 | 2.11 | 28.38 | 14.56 |

DiffFacto와 직접 비교할 수 있는 비행기·자동차·의자·램프에서 SeaLion의 1-NNA(p-CD)는 평균 13.33%p 낮았다. 두 Lion 비교군과도 공개 샘플이 있는 비행기·자동차·의자에서 1-NNA가 더 낮았다. 표 1의 비행기 MMD에서는 Lion + PointNet++가 5.91로 SeaLion의 6.38보다 낮았다.

_표 2. ShapeNet의 비행기와 의자를 DiffFacto의 파트별 지표로 평가한 결과._

| 지표 | 모델 | 비행기 | 의자 |
|---|---|---:|---:|
| 1-NNA-P ↓ (%) | Lion + PointNet++ | 68.73 | 69.25 |
| 1-NNA-P ↓ (%) | DiffFacto | 68.72 | 65.23 |
| 1-NNA-P ↓ (%) | SeaLion | 68.39 | 63.24 |
| COV-P ↑ (%) | Lion + PointNet++ | 38.8 | 35.1 |
| COV-P ↑ (%) | DiffFacto | 46.2 | 42.5 |
| COV-P ↑ (%) | SeaLion | 44.9 | 46.5 |
| MMD-P ↓ ($\times 10^{-2}$) | Lion + PointNet++ | 3.68 | 3.99 |
| MMD-P ↓ ($\times 10^{-2}$) | DiffFacto | 3.20 | 3.27 |
| MMD-P ↓ ($\times 10^{-2}$) | SeaLion | 3.45 | 2.73 |

비행기와 의자에서 SeaLion의 1-NNA-P는 DiffFacto보다 낮았다. 두 모델의 격차는 파트마다 이웃을 따로 고르는 1-NNA-P보다 형상 단위의 p-CD로 이웃을 고르는 1-NNA에서 더 컸다. 비행기의 COV-P와 MMD-P는 DiffFacto 쪽이 앞섰다.

_표 3. IntrA에서 두 모델을 학습해 p-CD 기반 지표로 비교한 결과._

| 모델 | 1-NNA ↓ (%) | COV ↑ (%) | MMD ↓ ($\times 10^{-2}$) |
|---|---:|---:|---:|
| DiffFacto | 71.74 | 39.13 | 8.05 |
| SeaLion | 65.22 | 60.87 | 7.37 |

IntrA에서 SeaLion의 1-NNA(p-CD)는 DiffFacto보다 6.52%p 낮았다. COV는 더 높았고 MMD는 더 낮았다.

![ShapeNet 여섯 범주와 IntrA의 혈관·동맥류 생성 예시](/assets/img/posts/sealion-semantic-part-aware-latent-point-diffusi/figure6.jpg){: w="700" }
_그림 6. 위에는 ShapeNet 범주별 생성 점군, 아래에는 혈관을 빨간색으로, 동맥류를 파란색으로 표시한 IntrA 생성 점군이 있다._

## 라벨 없는 자동차 점군을 활용한 준지도 학습

준지도 학습(semi-supervised learning)에서는 라벨이 없는 표본도 재구성과 잡음 예측에 사용한다. VAE를 학습할 때는 식 (6)의 $y$를 같은 형태의 영 텐서로 바꿔 인코더와 디코더의 조건 입력을 채운다. 점 단위 확산을 학습할 때는 해당 표본의 식 (8)에서 잡음 예측 오차만 계산한다. 분할 교차 엔트로피는 정답 라벨이 있는 표본에 적용한다.

ShapeNet 자동차 학습 집합에서 무작위로 뽑은 10%를 라벨 집합 $L$로 두고, 나머지 90%를 라벨이 없는 집합 $U$로 처리했다. DiffFacto는 공식 기본 설정으로 $L$에서 학습했다. SeaLion은 같은 $L$에서 학습한 경우와 $U$를 추가한 경우를 비교했다.

_표 4. ShapeNet 자동차 범주의 라벨 제한 및 준지도 학습 결과. 세 지표 모두 p-CD를 사용한다._

| 모델 | 학습 집합 | 1-NNA ↓ (%) | COV ↑ (%) | MMD ↓ ($\times 10^{-3}$) |
|---|---|---:|---:|---:|
| DiffFacto | $L$ | 90.82 | 23.42 | 9.37 |
| SeaLion | $L$ | 87.34 | 37.34 | 8.76 |
| SeaLion | $L+U$ | 83.23 | 41.77 | 8.33 |

같은 10%의 라벨 데이터로 비교했을 때 SeaLion이 세 지표에서 앞섰다. 같은 $L$에 라벨이 없는 나머지 자동차 점군을 더해 SeaLion을 학습하자 세 지표가 모두 개선됐다.

## 생성 점군을 추가한 SPoTr의 분할 성능

분할 데이터 증강 실험은 ShapeNet의 여섯 범주에서 SPoTr를 별도로 학습해 파트 분할 mIoU를 비교한다. $R$은 모든 표본에 라벨이 있는 실제 학습 집합이다. $R^\dagger$는 크기 조정, 회전, 작은 무작위 좌표 변동(jittering) 같은 기하 변환으로 이를 증강한 집합이다. 마지막 조건은 여기에 SeaLion이 생성한 좌표와 라벨의 집합 $G$를 추가한다.

_표 5. 학습 집합에 따른 SPoTr의 범주별 mIoU._

| 학습 집합 | 비행기 | 자동차 | 의자 | 기타(악기) | 램프 | 테이블 |
|---|---:|---:|---:|---:|---:|---:|---:|
| $R$ | 82.28 | 76.98 | 90.31 | 90.97 | 82.50 | 82.77 |
| $R^\dagger$ | 82.55 | 78.09 | 90.83 | 91.07 | 83.18 | 82.48 |
| $R^\dagger+G$ | 83.81 | 79.43 | 90.88 | 91.56 | 84.54 | 83.44 |

기하 변환으로 증강한 학습 집합에 생성 점군을 더했을 때 SPoTr의 mIoU는 여섯 범주 모두에서 높아졌다.

## 자동차 후드와 비행기 동체의 잠재점을 고정한 편집

편집에서는 입력 형상을 잠재점으로 바꾼 뒤, 보존 대상 파트에 속한 잠재점을 동결한다. 나머지 잠재점만 전체 확산 길이 $T$보다 짧은 $\tau$단계 동안 교란하고, 같은 수의 역확산 단계를 적용한다. 역확산의 확률성으로 갱신된 잠재점에 변이가 생기고, 이를 디코딩하면 해당 파트의 좌표에 변형이 나타난다.

논문은 자동차의 후드와 비행기의 동체를 각각 고정 대상으로 삼았다. 그림 7의 위아래에서 같은 번호를 비교하면 회색 파트의 형태를 유지하면서 차체나 날개 등 녹색 영역에 변형을 준 사례를 볼 수 있다.

![자동차 후드와 비행기 동체를 고정한 파트 단위 편집 전후 비교](/assets/img/posts/sealion-semantic-part-aware-latent-point-diffusi/figure7.jpg){: w="700" }
_그림 7. 위는 원본 점군, 아래는 편집 결과다. 회색은 두 패널에서 고정한 파트이며, 아래 패널의 녹색은 부분 역확산으로 변형한 파트다._
