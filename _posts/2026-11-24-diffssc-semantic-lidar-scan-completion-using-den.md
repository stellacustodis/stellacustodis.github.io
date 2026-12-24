---
title: "DiffSSC: Semantic LiDAR Scan Completion using Denoising Diffusion Probabilistic Models"
seo_title: "DiffSSC 논문 리뷰: 확산 모델로 LiDAR 의미 장면 완성하기"
date: 2026-11-24 02:49:12 +0900
permalink: /posts/diffssc-semantic-lidar-scan-completion-using-den/
categories:
  - AI
  - Paper Review
tags: [paper-review, lidar, semantic-scene-completion, diffusion, point-cloud]
description: "DiffSSC는 단일 LiDAR 스캔을 조건으로 점의 좌표와 클래스 로짓을 함께 추정한다. 좌표와 로짓에 적용하는 잡음의 스케일을 나누고, 전방 벤치마크와 360° 실험에서 점유와 클래스 예측을 평가한다."
related: [ddpm, common-diffusion-noise-schedules]
paper:
  authors: "Helin Cao and Sven Behnke"
  venue: "2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS 2025)"
  url: "https://doi.org/10.1109/IROS60139.2025.11246951"
---

## LiDiff의 기하 보완을 시맨틱 점군으로 확장하기

한 번의 LiDAR 스캔에서는 물체 뒤편이 가려지고 주사선 사이에 빈틈이 생긴다. 의미 장면 완성(semantic scene completion, SSC)은 이 영역의 기하 구조와 각 위치의 클래스를 함께 추정하는 문제다. 복셀(voxel) 격자에서는 셀이 작을수록 세밀한 구조를 담을 수 있고, 같은 범위를 표현하는 데 필요한 셀 수도 늘어난다. 선행 연구 LiDiff는 3차원 점군에 직접 확산을 적용해 기하를 보완했다. DiffSSC는 이 접근을 확장해 점의 좌표와 클래스 로짓을 함께 생성한다. 하나의 관측에서 가려진 부분을 여러 방식으로 채울 수 있으므로, 저자들은 생성 결과를 관측으로 조건화한 장면 분포의 표본으로 해석한다.

Cylinder3D는 원시 스캔을 분할해 점별 클래스 로짓을 만든다. 그림 2에서 분할 직후의 시맨틱 점군은 디노이저(denoiser)에 관측 조건으로 들어간다. 다른 경로에서는 점을 복제해 확산 과정에 사용할 점의 수를 늘린다. 학습에서 교란하는 참조 장면은 정답 레이블이 붙은 여러 프레임의 점군을 합친 뒤 입력 스캔에 대응하는 영역을 잘라 얻는다. 추론의 관측 조건은 단일 스캔에서 얻는다.

![Cylinder3D 분할, 조건부 점군 확산, MinkUNet 정제로 이어지는 DiffSSC 파이프라인](/assets/img/posts/diffssc-semantic-lidar-scan-completion-using-den/fig2.jpg){: w="800" }
_그림 2. 분할 결과에서 점을 늘리는 경로와 관측 조건을 전달하는 경로가 갈라진다. 반복 잡음 제거를 거친 장면은 정제 모듈로 들어간다._

## 참조점에 좌표·로짓 잡음을 더하는 확산

잡음 제거 확산 확률 모델(denoising diffusion probabilistic model, DDPM)에서 $x_0$는 데이터 표본이고 $x_t$는 $t$ 스텝에서 교란된 상태다. 전체 스텝 수를 $T$, 스텝별 잡음 계수를 $\beta_t$라 하면 $\alpha_t=1-\beta_t$이고 $\bar\alpha_t=\prod_{i=1}^{t}\alpha_i$다. 식 (1)은 중간 상태를 계산하지 않고 $x_0$에서 $x_t$를 바로 표본화한다.

$$
x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
\tag{1}
$$

$\bar\alpha_T$가 0에 가까워지면 원래 표본에 곱하는 계수는 0에, 표준 가우시안 잡음에 곱하는 계수는 1에 가까워진다. 일반 DDPM의 역방향 한 스텝에서 디노이저는 현재 상태 $x_t$와 스텝 $t$로부터 잡음 $\epsilon_\theta(x_t,t)$를 예측한다.

$$
\begin{aligned}
x_{t-1}
&= \frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\,
\epsilon_\theta(x_t,t)\right)+\sigma_t\epsilon,\\
\sigma_t^2
&=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t.
\end{aligned}
\tag{2}
$$

괄호 안에서는 현재 상태에서 스텝에 맞게 스케일한 예측 잡음을 뺀다. $\sigma_t\epsilon$은 역방향에서 표본화한 가우시안 잡음이고, $\sigma_t^2$는 성분별 분산이다.

DiffSSC의 관측 점군 $X$는 $N$개의 점으로 이루어진다. 각 점은 3차원 좌표 $p^n\in\mathbb R^3$와 $C$개 클래스에 대한 확률 벡터 $s^n$의 쌍이다. $s^n$의 성분은 음이 아니며 합은 1이다. 학습에서 교란하는 참조 점군 $Y$의 $m$번째 점 $y^m$은 좌표 3개와 정답 원-핫 벡터를 로짓 영역으로 스케일링한 값 $C$개를 합친 $\mathbb R^{3+C}$ 벡터다.

LiDAR 장면은 공간 축마다 스케일이 다르고 클래스 빈도는 롱테일(long-tail) 분포를 보인다. 저자들은 각 점에 국소 오프셋을 더하고, 좌표와 로짓의 잡음 크기를 각각 $\sigma_p$와 $\sigma_s$로 조절한다. 식 (3)의 $\epsilon$은 한 점에 적용하는 $\mathbb R^{3+C}$의 표준 가우시안 잡음이고, $I_3$과 $I_C$는 해당 차원의 단위행렬이다.

$$
y_t^m = y^m + \sqrt{1-\bar\alpha_t}\,W\epsilon,
\qquad
W =
\begin{bmatrix}
\sigma_p I_3 & 0 \\
0 & \sigma_s I_C
\end{bmatrix}.
\tag{3}
$$

좌표 성분과 로짓 성분에 더해지는 잡음의 표준편차는 각각 $\sigma_p\sqrt{1-\bar\alpha_t}$와 $\sigma_s\sqrt{1-\bar\alpha_t}$다. 각 영역 안에서는 모든 성분에 동일한 스케일을 적용한다. 참조점의 계수가 1이고 잡음의 평균이 0이므로, 식 (3)에서 같은 참조점을 두고 교란을 반복했을 때의 평균은 어느 스텝에서나 $y^m$이다. 학습에서는 선택한 $t$에 대해 모든 점에 식 (3)을 적용해 중간 스텝을 거치지 않고 $Y_t$를 계산한다.

## 점별 잔차에 공간·시맨틱 통계를 더하는 손실

디노이저 $\epsilon_\theta(Y_t,X,t)$는 교란된 참조 장면 $Y_t$, 관측 점군 $X$, 잡음 세기를 나타내는 스텝 $t$를 받는다. 식 (4)의 회귀 표적은 식 (3)에서 $W$와 스텝 계수를 적용해 실제로 더한 오프셋이다. 교란된 점에서 예측 오프셋을 빼면 깨끗한 점을 추정할 수 있다. 복원한 로짓에는 클래스 축으로 소프트맥스(softmax)를 적용해 확률 벡터를 얻는다.

$$
L_2 =
\left\|
\sqrt{1-\bar\alpha_t}\,W\epsilon - \epsilon_\theta(Y_t,X,t)
\right\|^2.
\tag{4}
$$

점별 오프셋 오차를 줄이는 $L_2$에 더해, 전역 정규화는 예측 잡음의 공간 성분 $p$와 시맨틱 성분 $s$에 각각 분포 제약을 건다. 막대, 모자, 물결표는 각각 예측 잡음의 평균, 표준편차, 왜도(skewness)를 나타낸다.

$$
\begin{gathered}
L = L_2+\lambda_p(L_{p,\mathrm{mean}}+L_{p,\mathrm{var}})
+\lambda_s(L_{s,\mathrm{mean}}+L_{s,\mathrm{var}}+L_{s,\mathrm{skew}}),\\
L_{p,\mathrm{mean}} = \bar\epsilon_p^2,\qquad
L_{p,\mathrm{var}} = (\hat\epsilon_p-1)^2,\\
L_{s,\mathrm{mean}} = \bar\epsilon_s^2,\qquad
L_{s,\mathrm{var}} = (\hat\epsilon_s-1)^2,\qquad
L_{s,\mathrm{skew}} = \tilde\epsilon_s^2.
\end{gathered}
\tag{5}
$$

두 영역에서 평균의 목표값은 0이고, $\mathrm{var}$ 첨자가 붙은 항에서 사용하는 표준편차의 목표값은 1이다. 저자들은 클래스 빈도가 롱테일을 이루는 주행 데이터에서 시맨틱 잡음 예측이 비대칭을 띠는 경향을 근거로, 시맨틱 성분에 왜도를 0에 가깝게 만드는 벌점을 추가했다. $\lambda_p$와 $\lambda_s$는 점별 회귀 손실에 더하는 각 영역의 전역 정규화 가중치다.

## 가까운 관측점과 스텝으로 MinkUNet 특징을 조절하기

MinkUNet 디노이저는 블록 사이에서 중간 특징 $F$에 관측과 스텝 정보를 주입한다. 인코딩한 관측 점군에서 최근접 점을 찾아 $F$에 대응하는 조건 특징을 고르고, 스텝 $t$는 사인파 위치 인코딩(sinusoidal positional encoding)으로 $\tau$로 변환한다. 조건 특징과 $\tau$를 각각 다층 퍼셉트론(MLP)에 통과시킨 뒤 두 출력을 이어 붙인다. 결합한 벡터를 다시 MLP에 넣어 $F$와 차원이 맞는 가중치 $W'$를 만들고, 원소별 곱 $F'=W'\odot F$를 다음 블록에 전달한다.

![MinkUNet 블록 사이에서 관측 조건과 스텝을 결합하는 디노이저 구조](/assets/img/posts/diffssc-semantic-lidar-scan-completion-using-den/fig3.png){: w="700" }
_그림 3. 붉은 영역의 결합 층에서 최근접 관측점의 특징과 스텝 인코딩이 중간 특징에 곱할 가중치를 만든다._

추론에서는 관측 점군을 조건으로 유지한 채 가우시안 잡음 표본에서 시작해 디노이저를 반복 호출한다. 마지막 MinkUNet 정제(refinement) 모듈은 완성된 점마다 여러 3차원 위치 오프셋을 예측한다. 오프셋만큼 이동해 추가한 점에는 원래 점의 클래스 정보를 그대로 전달한다.

## SemanticKITTI 전방 평가에서 갈린 점유와 클래스 성능

SemanticKITTI 공식 SSC 벤치마크는 LiDAR 좌표계에서 전방 $x\in[0,51.2]\,\mathrm{m}$, 좌우 $y\in[-25.6,25.6]\,\mathrm{m}$, 높이 $z\in[-3.2,3.2]\,\mathrm{m}$를 $256\times256\times32$ 격자로 나눈다. 복셀 한 변은 0.2 m이고, 부피는 $0.2^3\,\mathrm{m}^3$이다. DiffSSC는 생성한 점군을 이 격자에 복셀화해 공식 서버에서 평가한다. IoU는 클래스 구분 없이 점유를 평가하고, mIoU는 클래스별 IoU의 평균으로 시맨틱 완성을 평가한다.

공식 분할에서 학습은 시퀀스 00–07과 09–10, 검증은 08, 테스트는 11–21을 사용했다. 저자들은 NVIDIA A6000에서 20에포크를 학습했다. 확산 스케줄의 전체 스텝 수는 $T=1000$, 잡음 스케일은 $\sigma_p=1.0$, $\sigma_s=0.2$, 이 실험의 전역 정규화 가중치는 $\lambda_p=5.0$, $\lambda_s=4.0$이다. 논문은 $\beta_0=3.5\times10^{-5}$와 $\beta_T=0.007$을 별도로 지정하고, 내부 스텝 $t=1,\ldots,T-1$의 계수를 식 (6)으로 정의한다.

$$
\beta_t=\beta_0+\frac{1}{2}
\left(1+\cos\left(\frac{t}{T}\pi\right)\right)
(\beta_T-\beta_0).
\tag{6}
$$

식 (6)의 우변에 양 끝을 대입하면 $t=0$에서 $\beta_T$, $t=T$에서 $\beta_0$가 나와 별도로 지정한 두 경계값과 서로 뒤바뀐다.

| 방법 | 점유 IoU (%) | 시맨틱 mIoU (%) |
|---|---:|---:|
| LMSCNet | 55.3 | 17.0 |
| S3CNet | 45.0 | 29.5 |
| SSA-SC | 58.8 | 23.5 |
| JS3C-Net | 56.6 | 23.8 |
| LODE | 51.2 | 23.4 |
| SCPNet | 56.1 | 36.7 |
| TALoS | 60.2 | **37.9** |
| DiffSSC | **63.4** | 27.4 |

DiffSSC의 점유 IoU는 표에서 가장 높고, 시맨틱 mIoU는 TALoS, SCPNet, S3CNet보다 낮다. DiffSSC는 단일 프레임과 고정된 모델로 추론한다. SCPNet은 다중 프레임에서 얻은 지식을 증류해 현재 프레임의 예측에 활용하고, TALoS는 다중 프레임 관측과 미래 데이터를 시험 시 적응(test-time adaptation)에 사용한다.

## 스캔 전체를 한 번에 사용하는 360° 완성

공식 SSC 벤치마크의 평가 범위는 스캔의 전방 $[-90^\circ,90^\circ]$다. 저자들은 기존 직육면체에 같은 크기의 후방 영역을 붙여 전후방 범위를 $x\in[-51.2,51.2]\,\mathrm{m}$까지 넓히고 좌우와 높이 범위는 유지했다. 프레임별 자세로 시맨틱 스캔을 정렬해 전역 지도를 만든 뒤 LiDAR 중심 영역을 잘라 정답 장면을 구성했다. 데이터셋이 미확인으로 표시한 영역은 자세 정보를 이용해 같은 좌표계로 옮겨 평가에서 제외했다.

DiffSSC는 학습과 추론에서 LiDAR 중심 반경 60 m의 구를 생성 범위로 사용한다. 학습에 쓰는 장면 정보는 전후방 직육면체에서 취하며, 평가에서는 생성 점군을 복셀화한 뒤 그 직육면체에 해당하는 영역을 사용한다. 비교군은 전방에서 학습된 공식 체크포인트로 360° 스캔의 두 반쪽을 각각 추론한다. 후방은 180° 회전시켜 입력하고, 두 예측을 합쳐 전방위 장면을 구성한다.

전방위 DiffSSC의 학습과 검증에는 각각 SemanticKITTI 시퀀스 00–07과 09–10을 사용했다. 아래 표의 평가는 두 데이터셋의 공식 검증 시퀀스인 SemanticKITTI 08과 SSCBench-KITTI360 07에서 이뤄졌다. DiffSSC와 비교군 모두 SSCBench-KITTI360에서 추가 미세조정 없이 평가했다.

| 방법 | SemanticKITTI IoU (%) | SemanticKITTI mIoU (%) | SSCBench-KITTI360 IoU (%) | SSCBench-KITTI360 mIoU (%) |
|---|---:|---:|---:|---:|
| LMSCNet | 48.2 | 15.4 | 33.6 | 13.5 |
| JS3C-Net | 51.3 | 21.4 | 35.6 | 17.0 |
| LODE | 50.6 | 18.2 | 38.2 | 15.4 |
| DiffSSC | **60.3** | **26.7** | **47.3** | **20.4** |

전방위 입력으로 학습한 DiffSSC는 전방 학습 체크포인트를 분할 추론으로 확장한 세 비교군보다 두 데이터셋의 두 지표에서 모두 높았다. 논문의 정성 비교에서는 복셀 기반 예측을 점유 복셀의 중심점으로 시각화했다. 두 반쪽을 독립적으로 추론한 예측에는 전후방 접합부의 불연속이 보였다. 저자들은 그림 4에 제시된 사례에서 DiffSSC가 배경 클래스를 더 정확하게 구분하고 전경 물체의 형태를 더 세밀하게 표현했다고 분석했다.

## 점을 늘리는 정제와 빈 영역을 추정하는 확산의 기여

구성 요소 제거 실험(ablation study)의 모든 변형은 Cylinder3D 분할을 사용한다. A는 확산과 정제를 모두 사용한 완전 모델이다. 평가는 전방위 비교와 같은 두 검증 세트에서 이뤄졌다.

| 변형 | Cylinder3D 이후 구성 | SemanticKITTI IoU (%) | SemanticKITTI mIoU (%) | SSCBench-KITTI360 IoU (%) | SSCBench-KITTI360 mIoU (%) |
|---|---|---:|---:|---:|---:|
| A | 확산과 정제, 코사인, 국소·전역 정규화 | **60.3** | **26.7** | **47.3** | **20.4** |
| B | 정제만 적용 | 23.4 | 7.6 | 20.7 | 7.2 |
| C | 확산, 코사인, 국소·전역 정규화 | 58.7 | 26.3 | 42.1 | 19.3 |
| D | 확산, 선형, 국소·전역 정규화 | 52.6 | 20.7 | 37.1 | 16.3 |
| E | 확산, 시그모이드, 국소·전역 정규화 | 56.9 | 25.8 | 40.9 | 18.5 |
| F | 확산, 코사인, 국소 정규화 | 40.3 | 10.9 | 30.7 | 9.6 |

확산을 빼고 Cylinder3D 출력을 곧바로 정제한 B의 점수는 두 데이터셋에서 크게 떨어졌다. 저자들은 이 결과를 토대로 관측점 주변에 점을 추가하는 정제만으로는 미관측 영역의 기하와 클래스를 충분히 예측하기 어렵다고 해석했다. 확산 결과에 정제를 추가한 A는 C보다 점유 IoU가 SemanticKITTI에서 1.6%p, SSCBench-KITTI360에서 5.2%p 높았다.

정제 없이 스케줄을 비교한 C–E에서는 두 데이터셋의 두 지표에서 코사인, 시그모이드, 선형 순으로 높았다. 논문의 표 III에서 같은 코사인 스케줄을 사용한 C와 F를 보면, 전역 정규화가 빠진 F의 점유 IoU와 시맨틱 mIoU가 두 데이터셋에서 모두 낮다. 이 비교에서 제거한 단위는 평균·표준편차·시맨틱 왜도를 포함한 전역 항 전체다.

학습에서는 선택한 스텝의 교란을 한 번에 계산할 수 있지만, 추론에서는 장면을 생성할 때 디노이저를 여러 차례 호출한다. 저자들은 추론 효율을 높이고 자원 사용량을 줄이는 경량화와 함께, 교차 모달 신호와 프롬프트 기반 학습을 활용한 장면 이해를 후속 과제로 제시한다.
