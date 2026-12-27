---
title: "TripleMixer: A 3D Point Cloud Denoising Model for Adverse Weather"
seo_title: "TripleMixer 논문 리뷰: 악천후 LiDAR 점군의 날씨 잡음 제거"
date: 2026-11-27 16:58:50 +0900
permalink: /posts/triplemixer-a-3d-point-cloud-denoising-model-for/
categories:
  - AI
  - Paper Review
tags: [paper-review, lidar, point-cloud, denoising, wavelet]
description: "TripleMixer가 3차원 이웃과 세 평면의 웨이블릿 특징을 결합해 LiDAR 날씨 잡음을 검출하는 방법을 살펴본다. 실제 강설 데이터와 합성 눈·안개·비 데이터의 평가 범위를 구분한다."
related: [weather-influence-and-classification-with-automo, lidar-snowfall-simulation-for-robust-3d-object-d, enhancing-robustness-of-lidar-based-perception-i, survey-on-lidar-perception-in-adverse-weather-co]
paper:
  authors: "Xiongwei Zhao, Congcong Wen, Yang Wang, Haojie Bai and Wenhao Dou"
  venue: "IEEE TIP 2025"
  institutions: ["Harbin Institute of Technology, Shenzhen", "New York University Abu Dhabi"]
  arxiv: "https://arxiv.org/abs/2408.13802v1"
  code: "https://github.com/Grandzxw/TripleMixer"
---

## 반사 강도와 점별 날씨 레이블을 함께 남기는 합성 스캔

눈·안개·비가 끼면 LiDAR가 받아들이는 반사 신호가 달라져 점의 위치와 강도가 바뀌고, 일부 점은 관측에서 사라진다. TripleMixer는 관측된 점마다 레이블을 예측해 날씨로 생긴 이상점을 걸러낸다. 모델은 3차원 이웃의 기하 특징을 모은 뒤 세 평면에서 웨이블릿으로 여러 스케일의 특징을 분해하고, 이를 채널 방향으로 섞어 점별 분류에 활용한다.

실제로 수집한 WADS는 점별 날씨 레이블을 제공하지만 강설 장면이 중심이고 수작업 레이블링으로 규모가 제한된다. 합성 데이터인 SnowKITTI는 눈을 다루며 원래 LiDAR의 강도 정보가 빠져 있다. 저자들이 제안한 Weather-KITTI는 SemanticKITTI를 바탕으로 22개 시퀀스에 걸쳐 130,656개 스캔을, Weather-NuScenes는 nuScenes-lidarseg를 바탕으로 10개 시퀀스에 걸쳐 84,390개 스캔을 구성한다. 두 데이터셋은 점별 반사 강도 필드를 제공하며, 모든 시퀀스에서 눈·안개·비에 각각 110·111·112를 부여한다. Weather-KITTI에서 날씨 이외의 점별 시맨틱 레이블은 원본의 제공 범위에 따라 처음 10개 시퀀스에서 사용할 수 있다.

눈에는 LiDAR Snowfall Simulation(LSS), 안개에는 LiDAR Fog Simulation(LFS), 비에는 LiDAR Light Scattering Augmentation(LISA)을 적용한다. 눈과 안개는 시뮬레이션으로 3차원 위치가 바뀐 점을 해당 날씨 클래스로 지정한다. 비는 좌표에 곱하는 계수 $\gamma$가 1과 다른 점을 비 클래스로 지정한다.

안개 시뮬레이션은 표적에서 돌아온 반사와 안개 입자에 의한 후방산란 중 어느 쪽이 강한지에 따라 관측값을 정한다. $\mathbf q=(x,y,z)$는 원래 점의 위치, $i$는 반사 강도, $R_0$는 표적까지의 거리다. 식 (5)는 감쇠 계수 $\alpha$를 적용한 표적 반사 $i_{\mathrm{hard}}$를, 식 (6)은 안개의 후방산란 응답 $i_{\mathrm{soft}}$를 계산한다. $\beta$는 안개의 후방산란 계수, $\beta_0$는 표적의 미분 반사율, $i_{\mathrm{tmp}}$는 안개 성분의 최대 응답이다.

$$
\begin{aligned}
i_{\mathrm{hard}} &= i\exp(-2\alpha R_0), && \text{(5)}\\
i_{\mathrm{soft}} &= i\frac{R_0^2}{\beta_0}\beta\,i_{\mathrm{tmp}}. && \text{(6)}
\end{aligned}
$$

안개 응답이 더 크면 식 (7)은 스케일 계수 $s$와 잡음 계수 $n$을 좌표에 곱하고 안개 응답을 강도로 기록한다. 그 외에는 원래 좌표에 감쇠된 표적 반사 강도를 기록한다. 따라서 표적의 위치가 그대로인 점에도 강도 변화가 생길 수 있으며, 안개 클래스의 레이블은 좌표 변화 여부로 정한다.

$$
p_{\mathrm{fog}} =
\begin{cases}
(sn\mathbf q,\ i_{\mathrm{soft}}), & i_{\mathrm{soft}}>i_{\mathrm{hard}},\\
(\mathbf q,\ i_{\mathrm{hard}}), & \text{그 외}.
\end{cases}
\qquad\text{(7)}
$$

표 II는 날씨별 시뮬레이션 매개변수의 범위를 세 강도 수준으로 나눈다. 각 강도 수준에 배정할 LiDAR 프레임은 무작위로 선택한다.

| 시뮬레이션 변수 | 약함 | 보통 | 강함 |
|---|---:|---:|---:|
| 강설률 $r_s$ (mm/h) | 0.5–1.0 | 1.5–2.0 | 2.5–3.0 |
| 안개 후방산란 계수 $\beta$ | 0.01–0.05 | 0.08–0.14 | 0.18–0.25 |
| 강우율 $r_r$ (mm/h) | 1.0–1.5 | 1.8–2.4 | 2.6–3.0 |

## 복셀 평균으로 줄인 점군에서 3차원 이웃을 집계한다

통계 필터는 이웃 점의 거리나 밀도로 이상점을 판별한다. DROR는 탐색 반경을, DSOR는 거리 임계값을 조정해 점 밀도가 일정하지 않은 상황에 대응한다. 학습 기반 방법 중 4DenoiseNet은 거리 영상(range image)과 연속 스캔에서 시공간 정보를 얻는다. 거리 영상은 계산을 줄이는 데 유리하지만 투영 과정에서 3차원 공간 정보가 줄 수 있다. 3D-OutDet은 3차원 점군에서 직접 이웃 연산을 수행해 눈 입자를 검출한다. TripleMixer도 3차원에서 이웃을 처리하고, 이후 주파수 분석을 위해 집계된 특징을 여러 2차원 평면에 투영한다.

스캔 $i$의 점군 $P_i\in\mathbb R^{n_i\times5}$는 $n_i$개 점을 담는다. 각 행에는 센서 기준 좌표 $(x,y,z)$, 반사 강도, 센서 중심에서 점까지의 거리 $r$이 들어간다. 정답 $L_i$와 예측 $\hat L_i$는 각각 $n_i$개의 점 레이블을 담는 정수 벡터다. 모델 $\Phi$의 파라미터 $\theta$는 정답 레이블에 맞춰 학습한다. 예측에서 날씨 잡음으로 분류한 점을 입력 스캔에서 제거한다.

$$
\hat L_i=\Phi(P_i;\theta).
\qquad\text{(11)}
$$

기하 믹서(Geometry Mixer, GMX)는 같은 복셀의 점 특징을 평균한 뒤 다층 퍼셉트론(MLP)을 적용해 5차원 대표 특징 $p_i$를 만든다. 이 절에서 첨자 $i$는 대표점, $k=1,\ldots,K$는 그 점의 최근접 이웃 순번이다. $p_i^k$는 $k$번째 이웃의 5차원 특징이고, $\oplus$는 연결(concatenation)을 뜻한다.

$$
l_i^k = \operatorname{MLP}\bigl(p_i \oplus p_i^k \oplus (p_i-p_i^k)\bigr).
\qquad\text{(12)}
$$

MLP에 들어가는 15개 성분에는 중심과 이웃의 특징값 및 두 특징의 차이가 함께 들어간다. 식 (13)–(15)에서는 완전연결층과 소프트맥스로 이웃 특징의 가중치를 구하고, 같은 중심점에 속한 이웃의 특징을 가중합해 $f_i$를 얻는다. 식 (15)의 최대 연산은 $f_i$에 MLP를 적용한 결과에 수행한다. 여기에 중심 특징 $p_i$를 연결해 GMX 출력 $F_i$를 구성한다.

## 세 투영면의 짝수·홀수 격자를 네 주파수 대역으로 나눈다

주파수 믹서(Frequency Mixer, FMX)는 GMX 출력 $F_i$를 XY·XZ·YZ 격자에 투영한다. 희소 텐서 연산으로 투영 인덱스를 구성하고, 같은 픽셀에 들어온 3차원 특징을 평균한다. XY 투영에서 합쳐지는 높이 정보는 Z축을 포함하는 XZ·YZ 평면에서도 살필 수 있다. 논문은 세 평면을 사용하는 이유로 3차원 합성곱의 계산 부담과 단일 조감도 투영의 높이 정보 손실을 든다.

각 평면의 분해 단계 $t$에서 입력 특징 $x_i^t$의 격자 높이와 너비를 $H$와 $V$, 채널 수를 $C$로 쓴다. 리프팅 웨이블릿(lifting wavelet)은 먼저 가로축의 짝수 위치 특징 $x_e^t$와 홀수 위치 특징 $x_o^t$를 분리한다. 예측 연산자 $P$는 짝수 위치에서 홀수 위치의 특징을 예측하고, 갱신 연산자 $U$는 예측 잔차를 이용해 짝수 위치 특징을 보정한다.

$$
\begin{aligned}
d^t &= x_o^t - P(x_e^t), && \text{(16)}\\
c^t &= x_e^t + U(d^t). && \text{(17)}
\end{aligned}
$$

디테일 $d^t$에는 $P$가 설명하지 못한 성분이 남고, 근사 $c^t$에는 그 디테일을 반영한 짝수 위치 특징이 남는다. 두 연산자는 반사 패딩으로 길이를 맞춘 뒤 $1\times3$ 합성곱, ReLU, $1\times1$ 합성곱, Tanh를 적용한다.

가로 분해에 이어 두 독립적인 세로 분해 연산(VWD)을 각각 $d^t$와 $c^t$에 적용한다. 서브밴드 첨자의 첫 글자는 가로 방향, 둘째 글자는 세로 방향을 가리킨다. L은 저주파, H는 고주파다.

$$
\begin{aligned}
[x_{HL}^t,x_{HH}^t] &= \operatorname{VWD}(d^t), && \text{(18)}\\
[x_{LL}^t,x_{LH}^t] &= \operatorname{VWD}(c^t), && \text{(19)}\\
x_w^t &= x_{LL}^t \oplus x_{LH}^t \oplus x_{HL}^t \oplus x_{HH}^t. && \text{(20)}
\end{aligned}
$$

식 (18)–(20)의 차원 표기에서 각 서브밴드는 $(H/2)\times(V/2)\times C$이고, 네 밴드를 채널 축에 연결한 $x_w^t$는 $(H/2)\times(V/2)\times4C$다. 두 공간 축을 정확히 반으로 나눌 수 있는 단계에서 전체 원소 수는 $HVC$로 유지된다. 분해의 가역성은 식 (16)과 (17)을 역순으로 풀어 확인할 수 있다. 먼저 $x_e^t=c^t-U(d^t)$를 복원하고, 같은 $P$를 써서 $x_o^t=d^t+P(x_e^t)$를 얻는다. 두 세로 분해에서 각각 $d^t$와 $c^t$를 복원한 뒤 가로 분해를 역으로 적용하면, 네 밴드로부터 이 리프팅 연산에 들어간 특징을 복원할 수 있다.

고주파 밴드에는 물체의 세부 구조와 날씨 잡음이 함께 담길 수 있다. 다중 해상도 특징 혼합(MFM)은 네 밴드를 연결한 $x_w^t$를 받아 MLP로 채널을 섞고, 전치 합성곱(TConv)으로 현재 단계의 격자 해상도까지 업샘플링한다. 이어서 배치 정규화(BN)를 적용한 결과에 이 단계의 입력 $x_i^t$를 연결한다.

$$
W_i^t=\operatorname{BN}\bigl(\operatorname{TConv}(\operatorname{MLP}(x_w^t))\bigr)\oplus x_i^t.
\qquad\text{(21)}
$$

다음 단계는 현재 단계의 $x_{LL}^t$를 입력으로 받는다. 평면마다 이 과정을 반복하면 각 스케일에서 네 밴드를 혼합한 특징을 얻고, 더 거친 스케일에서는 가로·세로가 모두 저주파인 성분을 다시 분해한다.

![세 평면 투영과 가로·세로 웨이블릿 분해, 해상도 복원을 보여주는 주파수 믹서](/assets/img/posts/triplemixer-a-3d-point-cloud-denoising-model-for/figure6.png){: w="800" }
_그림 6. 주파수 믹서의 세 평면 투영(TPP), 리프팅 웨이블릿(LWL), 다중 해상도 특징 혼합(MFM) 블록._

## 평면 특징을 점별 예측에 연결하는 채널 혼합과 손실

채널 믹서(Channel Mixer, CMX)는 FMX에서 처리한 2차원 특징을 다시 3차원 점에 대응시키고, 다중 해상도 특징 $W_i$의 채널 정보를 섞는다. 식 (22)의 채널 경로는 배치 정규화, MLP, 그룹 합성곱(GConv), 드롭아웃(Drop) 순으로 진행된다. 그 결과에 우회 경로의 입력 특징 $x_i$를 연결해 점별 예측에 쓰는 특징 $C_i$를 얻는다.

$$
C_i = \operatorname{Drop}\bigl(\operatorname{GConv}(\operatorname{MLP}(\operatorname{BN}(W_i)))\bigr)\oplus x_i.
\qquad\text{(22)}
$$

학습 손실은 교차 엔트로피 $\mathcal L_{\mathrm{ce}}$, 클래스 불균형을 다루기 위한 Lovász 손실 $\mathcal L_{\mathrm{lov\acute{a}sz}}$, 웨이블릿 정규화 $\mathcal L_{\mathrm{wr}}$의 합이다.

$$
\mathcal L=\mathcal L_{\mathrm{ce}}+\mathcal L_{\mathrm{lov\acute{a}sz}}+\mathcal L_{\mathrm{wr}}.
\qquad\text{(23)}
$$

식 (24)에서 $t=1,\ldots,N$은 웨이블릿 분해 단계를 나타낸다. $\mathcal D_t$는 단계 $t$의 디테일 서브밴드 평균이고, $\mathcal A_t$와 $\mathcal A_{t-1}$은 인접 단계의 근사 서브밴드 평균이다. $\lambda_1$과 $\lambda_2$는 두 항의 가중치이며, 저자들은 모든 실험에서 각각 0.1로 설정했다.

$$
\mathcal L_{\mathrm{wr}}
= \lambda_1\sum_{t=1}^N \lVert \mathcal D_t\rVert_2^2
+ \lambda_2\sum_{t=1}^N \lVert \mathcal A_t-\mathcal A_{t-1}\rVert_2^2.
\qquad\text{(24)}
$$

첫 항은 디테일의 **평균**이 0에서 멀어질수록 커진다. 양수와 음수 계수가 상쇄되면 개별 디테일이 남아 있어도 이 항은 작을 수 있다. 두 번째 항은 분해 단계가 바뀔 때 근사 평균이 크게 이동하는 데 벌점을 준다. 저자들은 이 항을 입력 신호의 평균을 보존하는 방향의 제약으로 사용한다.

## 실제 강설과 합성 눈·안개·비에서 측정한 잡음 검출

실험은 주로 도심 강설 주행에서 수집한 WADS와 두 합성 데이터셋을 사용했다. WADS는 3D-OutDet의 시퀀스 분할 프로토콜을 따랐으며, 저자들은 비교 대상인 학습 기반 모델을 그 분할에 맞춰 재학습했다. 두 합성 데이터셋은 날씨 시나리오별로 시퀀스 단위의 학습·검증·테스트 분할을 적용했다. TripleMixer는 10 cm 복셀마다 하나의 대표점을 두고 X·Y·Z축의 투영 격자 해상도를 각각 256, 256, 32로 설정했다. AdamW로 20에폭을 학습했으며 GPU당 배치 크기는 4였다. 학습률은 처음 2에폭에 0에서 0.001까지 올린 뒤 코사인 스케줄로 마지막 에폭에서 $10^{-5}$까지 낮췄다.

이 비교에서 양성은 날씨 잡음이다. $TP$는 맞게 찾은 잡음 점, $FP$는 잡음으로 잘못 분류한 정상 점, $FN$은 놓친 잡음 점이다. 정밀도는 $TP/(TP+FP)$, 재현율은 $TP/(TP+FN)$이다. 식 (25)의 F1은 두 값의 조화평균이다. 논문이 잡음 검출 실험에서 mIoU로 표기한 식 (26)은 잡음 클래스의 $TP/(TP+FP+FN)$이다. 과잉 제거와 제거 누락이 모두 이 값의 분모에 반영된다. 표 V와 VI에 따로 표시된 평균 mIoU는 눈·안개·비 시나리오별 점수의 평균이다.

| 모델 | WADS mIoU (%) | Weather-KITTI 평균 mIoU (%) | Weather-NuScenes 평균 mIoU (%) |
|---|---:|---:|---:|
| Cylinder3D | 90.13 | 94.28 | 95.41 |
| 4DenoiseNet | 83.38 | 82.85 | 84.38 |
| 3D-OutDet | 89.78 | 90.55 | 90.87 |
| TripleMixer | **90.73** | **96.31** | **97.21** |

WADS에서 TripleMixer는 비교 모델 중 가장 높은 재현율인 93.93%를 기록했고, 정밀도 최고치는 Cylinder3D의 97.12%였다. 두 합성 데이터셋에서 TripleMixer는 비교 모델 중 날씨별 mIoU가 모두 가장 높았다. Weather-KITTI의 눈 시나리오에서 DROR의 재현율은 97.36%로 TripleMixer의 97.18%보다 높았다. 이때 DROR의 정밀도는 44.18%, mIoU는 43.66%였다. DROR가 잡음으로 지목한 점 중 절반 이상은 정상 점이었다.

![WADS와 두 합성 데이터셋의 정답 및 네 모델의 점별 잡음 판정](/assets/img/posts/triplemixer-a-3d-point-cloud-denoising-model-for/figure8.jpg){: w="700" }
_그림 8. 왼쪽 정답 열에서 갈색은 잡음 점이다. 모델별 예측 열에서 회색은 정답과 일치한 점, 빨간색은 잘못 분류한 점이다._

## WADS에서 비교한 믹서 구성과 투영 해상도

표 VII는 WADS에서 세 믹서를 모두 사용한 구성과 하나씩 제거한 구성을 비교한다. 제거 실험 중 주파수 믹서(FMX)를 뺐을 때 mIoU가 가장 낮았다.

| 실험 | 제외한 믹서 | mIoU (%) |
|---|---|---:|
| I | GMX | 89.83 |
| II | FMX | 89.35 |
| III | CMX | 90.48 |
| IV | 없음 | **90.73** |

투영 해상도 실험에서는 Z축을 32로 고정하고 X·Y축을 바꿨을 때 $256\times256$에서 mIoU가 가장 높았다. X·Y축을 그 값으로 고정하고 Z축을 바꾼 실험에서도 32가 가장 높았다. 시험한 Z축 해상도의 양 끝인 16과 48에서는 각각 90.57%, 90.48%였다.

Z축을 포함하는 평면에서 길이 32인 축은 세 번 분해한 뒤 4, 네 번 분해한 뒤 2가 된다. 저자들은 길이가 2 이하로 줄어들면 유효한 특징을 얻기 어렵다고 보고 3단계까지 시험했다. 표 X에서 웨이블릿을 사용하지 않은 구성은 mIoU 89.35%였으며, 2단계가 시험한 구성 중 가장 높은 90.73%를 기록했다. 3단계에서는 90.41%로 낮아졌다.

표 XI에서 교차 엔트로피만 쓴 구성의 mIoU는 90.19%였다. 여기에 Lovász 손실만 더한 구성은 0.37%p, 웨이블릿 정규화만 더한 구성은 0.26%p 높았다. 두 항을 함께 더한 구성이 비교한 손실 조합 가운데 mIoU와 F1이 가장 높았다.

## WADS 눈 제거 전후의 시맨틱 분할

저자들은 WADS에서 TripleMixer로 눈을 제거한 뒤 SalsaNext, Cylinder3D, PolarNet의 시맨틱 분할 성능을 비교했다. 표 XII의 mIoU는 후속 분할 모델의 출력에서 계산한 값이다.

| 분할 모델 | 눈 제거 전 mIoU (%) | TripleMixer 적용 후 mIoU (%) | 변화 (%p) |
|---|---:|---:|---:|
| SalsaNext | 14.32 | 15.61 | +1.29 |
| Cylinder3D | 19.40 | 21.03 | +1.63 |
| PolarNet | 19.28 | 20.36 | +1.08 |

세 모델 모두 분할 mIoU가 높아졌고, `other-vehicle`과 `person` 점수는 0에서 양수로 올라갔다. PolarNet에서는 `building` 점수가 72.30%에서 68.40%로 내려갔다. 후속 분할의 평가는 실제 강설 중심의 WADS에서 이뤄졌고, 눈·안개·비를 모두 비교한 범위는 두 합성 데이터셋의 잡음 검출까지다. 저자들은 극한 기상에서 카메라와 IMU를 결합한 인식을 후속 과제로 제시한다.
