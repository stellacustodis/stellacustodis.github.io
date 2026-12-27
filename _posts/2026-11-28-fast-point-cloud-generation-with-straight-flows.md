---
title: "Fast Point Cloud Generation with Straight Flows"
seo_title: "Point Straight Flow 논문 리뷰: 한 스텝으로 3D 점군 생성하기"
date: 2026-11-28 19:37:42 +0900
permalink: /posts/fast-point-cloud-generation-with-straight-flows/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, rectified-flow, knowledge-distillation, fast-sampling]
description: "Point Straight Flow는 점군 생성 경로를 리플로로 곧게 만들고, 다단계 갱신을 샴퍼 거리로 증류해 한 스텝으로 샘플링한다. 논문은 무조건부 생성, 텍스트 유도 생성, 부분 점군 보완에서 품질과 지연을 비교한다."
related: [rectified-flow, flow-matching, ddim]
paper:
  authors: "Lemeng Wu, Dilin Wang, Chengyue Gong, Xingchao Liu, Yunyang Xiong, Rakesh Ranjan, Raghuraman Krishnamoorthi, Vikas Chandra, Qiang Liu"
  venue: "CVPR 2023"
  institutions: ["UT Austin", "Meta"]
---

## PVD의 반복 샘플링과 PSF의 한 스텝 갱신

Point Straight Flow(PSF)는 가우시안 잡음으로부터 3차원 점군(point cloud)을 한 번의 속도장 평가로 생성한다. 비교 대상인 PVD는 확률미분방정식(stochastic differential equation, SDE)에 기반해 매 스텝에 확률적 항을 더한다. [DDIM](/posts/ddim/)으로 샘플링 경로를 상미분방정식(ordinary differential equation, ODE)으로 다뤄도 경로를 따라 속도가 달라질 수 있다. 이 경로를 소수의 스텝으로 증류하려면 여러 갱신에 걸쳐 누적된 변위를 한꺼번에 맞춰야 한다.

PSF는 [Flow Matching](/posts/flow-matching/)과 [Rectified Flow](/posts/rectified-flow/)의 아이디어를 적용해 생성 경로의 속도가 일정해지도록 학습한다. 속도가 일정하면 시작점에서 한 번 평가한 속도로 전체 변위를 계산할 수 있다. PSF는 리플로로 경로를 곧게 만든 뒤, 한 스텝으로 생성한 점군을 다단계 생성 결과에 맞춰 증류한다.

![확산 경로와 PSF의 초기 속도장, 리플로, 한 스텝 증류 경로를 비교한 개념도](/assets/img/posts/fast-point-cloud-generation-with-straight-flows/figure1.png){: w="800" }
_그림 1. PVD의 확률적 궤적과 PSF의 세 학습 단계에서 나타나는 궤적._

## 직선 보간으로 학습한 속도장이 생성 중에 굽는 이유

점이 $M$개인 잡음 점군 $X_0$와 실제 점군 $X_1$은 각각 $\mathbb{R}^{M\times3}$에 속한다. 행 하나가 점 하나이고, 세 열은 $x,y,z$ 좌표다. 속도장 $v_\theta(X_t,t)$는 시각 $t$의 상태 $X_t$를 받아 각 좌표의 변화율을 같은 크기의 배열로 반환한다. 생성 경로는 식 (1)을 따른다.

$$
dX_t=v_\theta(X_t,t)\,dt,\qquad t\in[0,1].
\tag{1}
$$

초기 학습에서는 실제 점군 $X_1$과 무작위로 뽑은 가우시안 잡음 $X_0$를 짝짓는다. 두 끝점 사이의 보간 상태 $X_t=(1-t)X_0+tX_1$를 $t$로 미분하면 어느 시각에서나 같은 목표 속도 $X_1-X_0$가 나온다. 식 (2)는 예측 속도와 이 목표 사이의 제곱 오차를 전체 시간 구간에 적분한다. 길이가 1인 구간에서 시각을 균등하게 뽑으면 시간 적분을 기댓값으로 쓸 수 있으므로, 실제 학습은 식 (3)을 사용한다.

$$
\min_\theta\;
\mathbb{E}\!\left[
\left\|v_\theta(X_t,t)-(X_1-X_0)\right\|^2
\right],
\qquad t\sim\mathcal U(0,1).
\tag{3}
$$

이 제곱 오차를 함수 형태에 제약 없이 최소화하면, 주어진 상태와 시각에서의 예측은 그 조건에서 가능한 목표 변위의 평균이 된다. 각 학습 쌍의 보간 경로가 직선이어도 속도장이 예측하는 값은 개별 쌍의 목표와 다를 수 있다. 생성 중에는 그 예측이 만든 상태를 다음 스텝에 다시 넣는다. 논문은 초기 속도장으로 무조건부 점군을 생성했을 때 궤적이 굽는 사례를 보고한다.

식 (4)의 오일러(Euler) 갱신을 $Y_k=X'_{k/N}$로 다시 쓰면 다음과 같다. $Y_0$는 잡음이고 $Y_N$은 생성된 끝점이다.

$$
Y_{k+1}=Y_k+\frac{1}{N}v_\theta(Y_k,k/N),
\qquad k=0,\ldots,N-1.
$$

갱신식을 모두 합하면 총변위 $Y_N-Y_0$는 경로를 따라 평가한 속도의 평균이다. 한 스텝 갱신은 이 평균을 시작점의 속도 $v_\theta(Y_0,0)$로 근사한다. 경로를 따라 속도의 방향과 크기가 일정하면 시작 속도가 평균 속도와 같아져 두 계산이 같은 끝점에 도달한다.

## 초기 속도장이 만든 끝점으로 다시 학습하는 리플로

리플로(reflow)에서는 초기 속도장을 고정하고, 새 가우시안 잡음 $X'_0$마다 $N=1000$번 오일러 갱신을 수행해 끝점 $X'_1$을 얻는다. 초기 학습에서 데이터에서 뽑았던 끝점을 이제 해당 잡음에서 실제로 생성한 끝점으로 바꾼다. 이 쌍을 직선으로 보간해 식 (3)으로 다시 학습하면, 초기 모델이 도달한 끝점까지의 변위 $X'_1-X'_0$를 경로 전반에서 일정한 속도로 예측하도록 훈련할 수 있다.

논문은 $\ell_2$ 수송 비용과 함께 식 (5)의 직선성 지표를 사용한다. 이 지표는 생성 경로의 중간 상태 $X_{\hat t/N}$에서 평가한 속도와 시작점에서 끝점까지의 변위 사이의 제곱 오차를 평균한다.

$$
\mathrm{Straightness}
=
\frac{1}{N}
\sum_{\hat t=0}^{N-1}
\left\|
(X'_1-X'_0)-v_\theta(X_{\hat t/N},\hat t/N)
\right\|^2.
\tag{5}
$$

전체 시간 길이가 1이므로 평가한 모든 시각의 속도가 끝점 변위와 같으면 지표는 0이다. 같은 방향으로 움직이더라도 속력에 변화가 있으면 그 차이가 지표에 반영된다. 논문은 무조건부 생성에서 무작위로 뽑은 점 30개의 좌표 궤적을 한 축에서 비교했다. 전후 모두 $N=1000$으로 계산했으며, 리플로를 적용한 뒤 궤적은 직선에 가까워졌다. 미세조정 중 수송 비용과 직선성 지표도 낮아졌다.

![리플로 전후의 한 좌표축 궤적과 미세조정 중 직선성 지표 및 수송 비용의 변화](/assets/img/posts/fast-point-cloud-generation-with-straight-flows/figure2.png){: w="700" }
_그림 2. 리플로 전후의 좌표 궤적과 미세조정 중 지표 변화. 오른쪽 그래프에서 1은 리플로 전의 값이고 0은 각 지표의 이상적인 값이다._

## 한 스텝의 출력을 샴퍼 거리로 증류하기

시간 구간 전체를 오일러 갱신 한 번으로 계산하면, 시각 0에서 평가한 속도를 시작 상태에 더하는 식 (6)이 된다.

$$
X'_1=X'_0+v_\theta(X'_0,0).
\tag{6}
$$

증류는 한 스텝의 출력을 같은 잡음에서 생성한 다단계 끝점에 맞춘다. 식 (7)에서 $\mathrm{Dist}$의 두 번째 인자 $X'_1$은 리플로용 쌍을 준비할 때 초기 속도장으로 $N=1000$번 갱신해 둔 목표다. 증류 단계는 리플로를 마친 속도장을 이어서 미세조정한다.

$$
\min_\theta\;
\mathbb{E}\!\left[
\mathrm{Dist}\!\left(
\underbrace{X'_0+v_\theta(X'_0,0)}_{\text{한 스텝 출력}},
\underbrace{X'_1}_{\text{다단계 생성 끝점}}
\right)
\right].
\tag{7}
$$

점군에서 같은 점들을 다른 순서로 저장하면, 같은 행끼리 비교하는 $\ell_2$ 손실은 달라질 수 있다. PSF는 식 (7)의 $\mathrm{Dist}$로 점의 순서와 무관한 샴퍼 거리(Chamfer distance, CD)를 사용한다. 두 점군 $X_i,X_j$에서 상대 점군의 최근접점까지의 유클리드 거리를 양방향으로 합산한다.

$$
\mathrm{CD}(X_i,X_j)
=
\sum_{p\in X_i}\min_{\hat p\in X_j}\|p-\hat p\|_2
+
\sum_{\hat p\in X_j}\min_{p\in X_i}\|p-\hat p\|_2.
\tag{8}
$$

첫 항만 계산하면 $X_i$의 모든 점이 $X_j$의 일부 영역에 모여 있어도 합이 작을 수 있다. 두 번째 항은 $X_j$의 각 점에서 $X_i$까지의 최근접 거리를 재므로, $X_i$가 덮지 못한 영역의 오차도 반영한다.

실험에서는 PVD의 [PVCNN](/posts/point-voxel-cnn-for-efficient-3d-deep-learning/) 스타일 U-Net을 속도장으로 사용했다. 초기 모델은 배치 크기 256, 학습률 $2\times10^{-4}$로 20만 스텝 학습했고 지수 이동 평균(exponential moving average, EMA) 계수는 0.9999였다. 이 모델로 미리 만든 5만 쌍을 리플로와 증류에 사용해 각각 1만 스텝씩 미세조정했다. 두 단계의 학습률은 $2\times10^{-5}$였다. 다단계 갱신의 비용은 학습 쌍을 준비할 때 들며, 학습을 마친 PSF는 새 잡음에 식 (6)을 한 번 적용한다.

## RTX 3090에서 측정한 단일 점군의 품질과 지연

무조건부 생성 실험은 [PointFlow](/posts/pointflow-3d-point-cloud-generation-with-continu/)와 PVD의 학습·평가 분할을 따랐다. 품질 지표는 1-최근접 이웃 정확도(1-nearest neighbor accuracy, 1-NNA)이며, 이웃을 정하는 거리에 CD와 EMD(Earth Mover’s Distance)를 각각 사용했다. 표 1에서는 낮은 1-NNA를 더 좋은 결과로 읽는다. 샘플링 시간은 NVIDIA RTX 3090에서 배치 크기 1로 무작위 시행 50회를 평균한 값이다. 저자들은 PVD 대비 1-NNA 성능 저하가 10%를 넘지 않는다는 기준으로 스텝 수를 탐색해, 시험한 PVD-DDIM 설정 중 해당 기준을 만족한 최소값인 100스텝을 보고했다.

_표 1. 단일 범주 무조건부 생성의 샘플링 시간과 1-NNA(↓)._

| 모델 | 샘플링 시간(초) | Airplane CD ↓ | Airplane EMD ↓ | Chair CD ↓ | Chair EMD ↓ | Car CD ↓ | Car EMD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1-GAN | 0.03 | 87.30 | 93.95 | 68.58 | 83.84 | 66.49 | 88.78 |
| PointFlow | 0.27 | 75.68 | 70.74 | 62.84 | 60.57 | 58.10 | 56.25 |
| DPF-Net | 0.33 | 75.18 | 65.55 | 62.00 | 58.53 | 62.35 | 54.48 |
| SoftFlow | 0.12 | 76.05 | 65.80 | 59.21 | 60.05 | 64.77 | 60.09 |
| SetVAE | 0.03 | 75.31 | 77.65 | 58.76 | 61.48 | 59.66 | 61.48 |
| ShapeGF | 0.34 | 80.00 | 76.17 | 68.96 | 65.48 | 63.20 | 56.53 |
| DPM | 22.8 | 76.42 | 86.91 | 60.05 | 74.77 | 68.89 | 79.97 |
| PVD, 1,000스텝 | 29.9 | 73.82 | 64.81 | 56.26 | 53.32 | 54.55 | 53.83 |
| PVD-DDIM, 100스텝 | 3.15 | 76.21 | 69.84 | 61.54 | 57.73 | 60.95 | 59.35 |
| PSF, 1스텝 | 0.04 | 71.11 | 61.09 | 58.92 | 54.45 | 57.19 | 56.07 |

1,000스텝 PVD와 비교했을 때 PSF의 두 1-NNA 값은 비행기에서 낮았고 의자와 자동차에서 높았다. 100스텝 PVD-DDIM과 비교하면 세 범주의 두 값이 모두 낮았다. PSF의 샘플링 시간은 0.04초로 1-GAN과 [SetVAE](/posts/setvae/)의 0.03초에 가까웠다. 이 측정 조건에서 저자들은 PSF가 1,000스텝 PVD보다 약 700배, 100스텝 PVD-DDIM보다 75배 넘게 빠르다고 보고했다.

![비행기·의자·자동차 단일 범주 모델과 55개 범주 모델의 무조건부 생성 예시](/assets/img/posts/fast-point-cloud-generation-with-straight-flows/figure3.jpg){: w="800" }
_그림 3. 무조건부 생성 결과. 저자들은 PSF의 생성 형상이 1,000스텝 PVD와 시각적으로 유사하며, 100스텝 PVD-DDIM과 500스텝 PVD의 예시보다 형태와 경계가 뚜렷하다고 보고했다._

## 가우시안 잡음을 보간했을 때의 형상 변화

논문은 가우시안 잡음에서 뽑은 두 시작점 $\tilde{x}_0,\tilde{x}_1$에 다음 가중치를 적용해 중간 입력을 만들었다.

$$
\tilde{x}_\tau
=
\sqrt{1-\tau}\,\tilde{x}_0+\sqrt{\tau}\,\tilde{x}_1,
\qquad \tau\in[0,1].
$$

두 시작점을 독립적인 표준 가우시안에서 뽑으면, 가중치의 제곱합이 1이므로 각 $\tau$의 입력도 같은 가우시안 분포를 따른다. 그림 5에서 PSF의 비행기와 의자 형상은 보간한 초기값에 따라 점진적으로 바뀌었다. PVD 예시에서는 특히 의자의 등받이와 좌석 형태가 보간 순서를 따라 일관되게 바뀌지 않았다.

![두 잡음 초기값 사이에서 PVD와 PSF가 생성한 비행기와 의자의 변화](/assets/img/posts/fast-point-cloud-generation-with-straight-flows/figure5.jpg){: w="800" }
_그림 5. 보간된 초기 잡음을 입력했을 때 PVD와 PSF가 생성한 형상._

## CLIP 손실로 초기 잡음을 최적화한 텍스트 유도 생성

텍스트 유도 생성에서는 55개 범주로 사전 학습한 PSF를 고정하고, 초기 잡음 $X_0$를 최적화한다. 식 (9)의 $\mathrm{generator}(X_0)$는 현재 잡음에서 생성한 점군이다. 서로 다른 각도에 대해 미리 정한 $\mathrm{Proj}_i$로 점군을 2차원에 투영하고, 사전 학습한 [CLIP](/posts/transferable-visual-models-from-natural-language/)으로 각 투영 결과와 텍스트 사이의 손실 $S_{\mathrm{clip}}$을 평가한다.

$$
\min_{X_0}\;
\mathbb{E}_{\{\mathrm{Proj}_i\}}\!\left[
S_{\mathrm{clip}}\!\left(
\mathrm{Proj}_i\cdot\mathrm{generator}(X_0),
\mathrm{text}
\right)
\right].
\tag{9}
$$

최적화할 때마다 생성기를 순전파해 점군을 만들고, 손실의 기울기를 생성기를 거쳐 $X_0$까지 역전파한다. 따라서 생성기가 여러 스텝을 사용하면 그 계산이 최적화 반복마다 들어간다. 논문은 PSF로 식 (9)를 100회 최적화하는 데 12초가 걸렸고, PVD로 텍스트 조건 샘플을 생성하는 데는 약 15분이 걸렸다고 보고했다. 그림 4는 물체의 범주와 탁자 상판의 모양, 선반의 높이 같은 속성이 프롬프트에 맞는지 보여주는 정성 예시다.

![텍스트 프롬프트에 맞춰 초기 잡음을 최적화한 점군 생성 결과](/assets/img/posts/fast-point-cloud-generation-with-straight-flows/figure4.jpg){: w="800" }
_그림 4. 고정된 PSF와 CLIP을 사용한 텍스트 유도 생성 예시._

## 200점으로 조건화한 형상 보완과 nuScenes 적용

점군 보완(point cloud completion)은 일부만 관측한 점군을 조건으로 받아 완성된 형상을 생성한다. 합성 형상 실험은 PVD와 GenRe의 설정을 따라 비행기, 의자, 자동차를 20개 시점에서 렌더링한 깊이 영상을 사용했다. 각 깊이 영상에서 점 200개를 뽑아 PSF 학습에 부분 점군으로 입력했다.

_표 2. 합성 형상 보완 시간과 EMD. EMD는 $10^2$를 곱한 값이다._

| 범주 | 모델 | 시간(초) ↓ | EMD ↓ |
|---|---|---:|---:|
| Airplane | SoftFlow | 0.12 | 1.198 |
| Airplane | PointFlow | 0.27 | 1.180 |
| Airplane | DPF-Net | 0.34 | 1.105 |
| Airplane | PVD, 1,000스텝 | 29.98 | 1.030 |
| Airplane | PSF, 1스텝 | 0.04 | 1.004 |
| Chair | SoftFlow | 0.12 | 3.295 |
| Chair | PointFlow | 0.27 | 3.649 |
| Chair | DPF-Net | 0.34 | 3.320 |
| Chair | PVD, 1,000스텝 | 29.98 | 2.939 |
| Chair | PSF, 1스텝 | 0.04 | 2.937 |
| Car | SoftFlow | 0.12 | 2.789 |
| Car | PointFlow | 0.27 | 2.851 |
| Car | DPF-Net | 0.34 | 2.318 |
| Car | PVD, 1,000스텝 | 29.98 | 2.146 |
| Car | PSF, 1스텝 | 0.04 | 2.194 |

비행기와 의자는 PSF의 EMD가 조금 작았고, 자동차는 PVD의 EMD가 작았다. PSF의 보완 시간은 세 범주 모두 0.04초였다.

![같은 부분 점군을 입력했을 때의 PSF와 PVD 보완 결과](/assets/img/posts/fast-point-cloud-generation-with-straight-flows/figure6.jpg){: w="700" }
_그림 6. 왼쪽부터 부분 점군 입력, PSF의 보완 결과, PVD의 보완 결과._

nuScenes 사례에서는 카메라 영상에서 2차원 탐지기로 자동차를 찾고, 대응하는 LiDAR 부분 점군을 추출해 자동차 범주로 사전 학습한 PSF에 넣었다. 논문은 이 사례에서 여러 차량의 점군을 보완하는 단계에 PSF가 0.2초, PVD가 1분 넘게 걸렸다고 보고했다.

## 샘플링 스텝과 증류 손실에 따른 1-NNA

저자들은 샘플링 스텝 수를 바꾼 실험에서 다단계 PSF에는 리플로까지 적용하고, 1스텝 PSF에만 증류를 추가했다. 리플로를 거친 속도장은 적은 스텝으로도 1-NNA를 낮게 유지했고, 증류한 1스텝 모델은 그 수준에 가까운 결과를 냈다.

_표 3. 증류 손실에 따른 1-NNA(↓). 범주별 열에서 CD와 EMD는 평가 시 최근접 이웃을 정하는 거리다._

| 방법 | 증류 손실 | Airplane CD | Airplane EMD | Chair CD | Chair EMD | Car CD | Car EMD |
|---|---|---:|---:|---:|---:|---:|---:|
| PVD-DDIM | $\ell_2$ | 85.5 | 83.1 | 82.6 | 79.3 | 80.1 | 77.9 |
| PVD-DDIM | CD | 79.9 | 73.1 | 72.4 | 68.2 | 66.3 | 65.7 |
| PSF | $\ell_2$ | 79.5 | 73.5 | 68.4 | 62.0 | 67.8 | 67.0 |
| PSF | CD | 71.1 | 65.0 | 59.9 | 54.3 | 57.1 | 56.0 |

두 방법 모두 증류 손실을 $\ell_2$에서 CD로 바꾸면 세 범주에서 1-NNA가 낮아졌다. 같은 CD 손실로 증류한 행을 비교해도, 평가에 CD를 쓰든 EMD를 쓰든 세 범주에서 PSF의 1-NNA가 더 낮았다.
