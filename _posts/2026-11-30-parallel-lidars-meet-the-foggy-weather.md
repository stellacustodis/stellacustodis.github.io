---
title: "Parallel LiDARs Meet the Foggy Weather"
seo_title: "LiDAR 안개 모델링 논문 리뷰: 안개가 3D 객체 검출에 주는 영향"
date: 2026-11-30 00:59:15 +0900
permalink: /posts/parallel-lidars-meet-the-foggy-weather/
categories:
  - AI
  - Paper Review
tags: [paper-review, lidar, point-cloud, fog-simulation, autonomous-driving]
description: "물방울 크기 분포와 미 산란 이론으로 안개 속 라이다의 감쇠와 후방산란을 모델링한다. 네 가지 합성 안개 조건에서 KITTI 3D 객체 검출기의 클래스별 AP 변화를 비교한다."
related: [effect-of-fog-particle-size-distribution-on-3d-o, survey-on-lidar-perception-in-adverse-weather-co]
paper:
  authors: "Yuhang Liu, Yonglin Tian, Boyi Sun, Yiyao Wang, and Fei-Yue Wang"
  venue: "IEEE JRFID 2022"
  institutions: ["Chinese Academy of Sciences", "University of Chinese Academy of Sciences"]
  url: "https://doi.org/10.1109/JRFID.2022.3203733"
---

## 안개 속 물체 반사와 물방울 후방산란

안개 속에서 라이다(LiDAR)가 보낸 빛은 물체에 닿고 돌아오는 동안 약해진다. 경로에 있는 물방울도 일부 빛을 센서 쪽으로 되돌려 허위 표적(false target)을 만들 수 있다. 이 논문은 패럴렐 라이다(Parallel LiDARs)의 물리 모델에 물방울 크기 분포를 적용해 네 가지 안개 조건을 모사하고, 원본 KITTI로 학습한 3D 객체 검출기의 성능을 조건과 클래스별로 비교한다.

실제 악천후에서 라이다 데이터를 수집하려면 비용과 시간이 들고 안전 위험도 따른다. Hahner 등의 선행 연구 [8]은 맑은 날의 점군(point cloud)에 안개를 모사해 데이터를 보강하는 방법을 제안했다. 이 방법은 감쇠 계수를 근삿값으로 정하고 후방산란 계수를 가시거리로부터 단순화해 계산한다. Liu 등은 물체 반사와 물방울 후방산란을 구분하는 기존 모델에서 두 계수의 산정 방식을 바꾼다.

라이다의 수신 전력 $P_R(R)$은 식 (1)에서 송신 펄스 전력 $P_T(t)$와 임펄스 응답 $H$의 합성곱으로 주어진다. $R$은 수신 전력 파형을 평가하는 거리 좌표, $t$는 적분에 쓰이는 시간 변수, $c$는 빛의 속도, $C_A$는 비례 상수다.

$$
P_R(R)=C_A\int_0^{2R/c} P_T(t)H\left(R-\frac{ct}{2}\right)\,dt.
$$

식 (2)의 송신 펄스에서 $P_0$는 최대 송신 전력이고 $\tau_H$는 반전력 펄스 폭이다. 송신 전력은 다음 시간 구간에서 사인 제곱 파형을 따른다.

$$
P_T(t)=\begin{cases}
P_0\sin^2\!\left(\dfrac{\pi t}{2\tau_H}\right), & 0\le t\le 2\tau_H,\\
0, & \text{otherwise}.
\end{cases}
$$

식 (3)은 임펄스 응답을 전파 성분 $H_C$와 표적 반사 성분 $H_T$의 곱 $H(R)=H_C(R)H_T(R)$으로 표현한다. 맑은 날의 전파 성분은 식 (4)의 $H_C(R)=\xi(R)/R^2$로 주어진다. 분모의 $R^2$는 거리에 따른 전력 저하를, $\xi(R)$는 송신기와 수신기의 범위가 겹치는 효과를 반영한다. 차량 같은 물체 표적(hard target)은 식 (5)의 $H_T^{\mathrm{hard}}(R)=\beta_0\delta(R-R_0)$로 모델링한다. $\beta_0$는 차등 반사도(differential reflectivity)이며, 디랙 델타 $\delta$는 반사 성분을 물체 거리 $R_0$에 집중시킨다.

안개 속 전파 성분은 식 (7)에 따라 맑은 날의 전파 성분에 왕복 감쇠 $T(R)^2$를 곱해 구한다. 식 (8)의 일방향 감쇠 항은 $T(R)=\exp(-\alpha R)$이며, $\alpha$는 안개 조건의 감쇠 계수다. 물체 반환 신호의 왕복 감쇠에는 물체 거리 $R_0$를 대입한다. 식 (12)는 이 감쇠를 맑은 날의 수신 전력 파형 $P_{R,\mathrm{clear}}(R)$에 적용한다.

$$
P_{R,\mathrm{fog}}^{\mathrm{hard}}(R)
=\exp(-2\alpha R_0)\,P_{R,\mathrm{clear}}(R).
$$

양의 $\alpha$에서 표적이 멀어질수록 맑은 날 대비 남는 전력의 비율은 작아진다. 계산할 때는 지수의 $\alpha R_0$가 무차원이 되도록 계수와 거리의 단위를 맞춘다.

물방울은 분포 표적(soft target)으로 다룬다. 후방산란 계수를 $\beta$, 헤비사이드 계단 함수를 $U$라 하면 식 (9)의 반사 성분은 $H_T^{\mathrm{soft}}(R)=\beta U(R_0-R)$이다. 계단 함수는 물체까지의 전파 경로에서 물방울 후방산란이 기여하는 구간을 정한다. 논문은 이 성분의 수신 전력 $P_{R,\mathrm{fog}}^{\mathrm{soft}}(R)$을 심프슨 1/3 법칙으로 수치 적분한다. 식 (11)에서 안개 조건의 전체 수신 전력은 두 성분의 합이다.

$$
P_{R,\mathrm{fog}}(R)
=P_{R,\mathrm{fog}}^{\mathrm{hard}}(R)+P_{R,\mathrm{fog}}^{\mathrm{soft}}(R).
$$

## 905 nm에서 물방울 분포로 계산한 감쇠와 후방산란 계수

논문은 물방울 하나를 액체 구로 보고 미 산란 이론(Mie theory)을 적용한다. 물방울 지름을 $D$라 할 때 소광 효율(extinction efficiency) $Q_{\mathrm{EXT}}(D)$와 후방산란 효율(backscattering efficiency) $Q_B(D)$는 지름과 레이저 파장에 따라 달라진다.

![905 nm에서 물방울 지름에 따른 소광 효율과 후방산란 효율](/assets/img/posts/parallel-lidars-meet-the-foggy-weather/fig1.png){: w="700" }
_그림 1. 905 nm에서 물방울 지름에 따른 두 효율 곡선. 빨간색은 소광 효율, 파란색은 후방산란 효율이다._

논문은 Rasshofer 등의 물리 모델 [10]을 바탕으로 네 안개 조건의 물방울 지름 분포를 감마 분포(gamma distribution)로 모델링한다. Table I에서 같은 유형의 강한 조건과 중간 세기 조건은 $\rho$, $a$, $\gamma$가 같고 $r_C$가 다르다. 원문 그림 2의 두 비말 조건은 이류 안개 두 조건보다 작은 지름에서 분포의 정점에 이른다.

_Table I. 네 안개 조건의 물방울 분포 매개변수._

| 안개 조건 | $\rho$ ($\mathrm{cm}^{-3}$) | $a$ | $\gamma$ | $r_C$ ($\mu\mathrm{m}$) |
| --- | ---: | ---: | ---: | ---: |
| 강한 이류 안개 (strong advection fog) | 20 | 3 | 1.0 | 10.00 |
| 중간 세기의 이류 안개 | 20 | 3 | 1.0 | 8.00 |
| 강한 비말 (strong spray) | 100 | 6 | 1.0 | 4.00 |
| 중간 세기의 비말 | 100 | 6 | 1.0 | 2.00 |

식 (15)와 (16)은 지름별 효율에 지름의 제곱 $D^2$과 해당 조건의 물방울 분포 $N(D)$를 곱한 뒤 지름 $0$부터 무한대까지 적분한다. 두 식은 공통 인자 $\pi/8$을 쓰며, 감쇠 계수 $\alpha$에는 소광 효율 $Q_{\mathrm{EXT}}(D)$를, 후방산란 계수 $\beta$에는 후방산란 효율 $Q_B(D)$를 사용한다.

$$
\begin{aligned}
\alpha &= \frac{\pi}{8}\int_0^{\infty}D^2 Q_{\mathrm{EXT}}(D)N(D)\,dD,\\
\beta &= \frac{\pi}{8}\int_0^{\infty}D^2 Q_B(D)N(D)\,dD.
\end{aligned}
$$

같은 파장에서도 안개 조건에 따라 $N(D)$가 달라지면 두 적분에 대한 지름별 기여가 달라진다. $\alpha$가 클수록 같은 거리의 물체 반환 신호가 더 많이 감쇠하며, 저자들은 $\beta$가 클수록 물방울 후방산란에 따른 허위 표적이 나타나기 쉽다고 해석한다.

_Table II. 네 안개 조건의 감쇠 계수와 후방산란 계수._

| 안개 조건 | 감쇠 계수 $\alpha$ | 후방산란 계수 $\beta$ |
| --- | ---: | ---: |
| 강한 이류 안개 | 0.028995 | 0.020228 |
| 중간 세기의 이류 안개 | 0.018727 | 0.013097 |
| 강한 비말 | 0.017067 | 0.012338 |
| 중간 세기의 비말 | 0.004486 | 0.003204 |

## KITTI에서 안개 조건과 점군 변화에 따른 검출 AP

원문 그림 3은 같은 KITTI 장면의 맑은 날 점군과 네 가지 안개 모사 결과를 보여 준다. 강한 이류 안개에서 센서 주변 허위 표적이 가장 뚜렷하다. 중간 세기의 이류 안개와 강한 비말은 비슷한 영향을 보이며, 중간 세기의 비말에서는 맑은 날과 비교해 차이가 작다.

정량 실험에서는 OpenPCDet으로 PointPillars, SECOND, PointRCNN을 원본 KITTI 학습 세트에서 학습했다. Table III은 원본 검증 세트, 개선한 라이다 모델로 변환한 네 안개 조건의 검증 세트, Hahner 등의 모사 방법 [8]을 적용한 비교 조건에서 3D 평균 정밀도(average precision, AP)를 제시한다. 각 모델은 자동차(Car), 보행자(Pedestrian), 자전거 탑승자(Cyclist) 순서로 비교한다.

_Table III. KITTI 검증 세트의 안개 조건별 3D AP._

| 조건 | PointPillars Car | PointPillars Pedestrian | PointPillars Cyclist | SECOND Car | SECOND Pedestrian | SECOND Cyclist | PointRCNN Car | PointRCNN Pedestrian | PointRCNN Cyclist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 맑은 날 | 77.28 | 52.29 | 62.60 | 78.62 | 52.98 | 67.16 | 78.77 | 54.40 | 72.14 |
| 선행 안개 모사 [8] | 71.31 | 36.82 | 43.28 | 77.63 | 45.40 | 55.64 | 74.74 | 48.73 | 51.90 |
| 강한 이류 안개 | 70.78 | 42.66 | 40.00 | 76.69 | 46.92 | 47.73 | 70.33 | 53.18 | 51.49 |
| 중간 세기의 이류 안개 | 75.59 | 45.89 | 52.41 | 78.11 | 47.39 | 58.40 | 76.30 | 53.55 | 61.37 |
| 강한 비말 | 76.34 | 45.72 | 54.62 | 78.34 | 48.24 | 58.48 | 77.78 | 53.77 | 67.18 |
| 중간 세기의 비말 | 77.39 | 52.05 | 62.30 | 78.60 | 51.80 | 65.63 | 78.65 | 55.08 | 67.02 |

제안한 네 안개 조건 중 강한 이류 안개는 모델과 클래스의 아홉 조합 모두에서 AP가 가장 낮았다. 별도 비교 행인 선행 모사 [8]과 비교하면, 강한 이류 안개에서 세 모델 모두 자동차와 자전거 탑승자 AP가 낮고 보행자 AP는 높았다. PointPillars의 경우 자동차 AP는 0.53점 낮았고 보행자 AP는 5.84점 높았다. 이 수치는 Table III에 제시된 두 모사 조건의 비교다.

중간 세기의 비말은 대체로 맑은 날에 가까웠다. 이 조건에서 PointPillars의 자동차와 PointRCNN의 보행자 AP는 맑은 날보다 각각 0.11점, 0.68점 높았다. PointRCNN의 자전거 탑승자 AP는 5.12점 하락해 같은 모델의 강한 비말 조건에서 나타난 4.96점 하락보다 감소폭이 컸다.

맑은 날과 강한 이류 안개를 비교하면, 세 모델 모두 자전거 탑승자 AP의 하락폭이 가장 컸다. 보행자 AP는 PointPillars와 SECOND에서 자동차 AP보다 크게 떨어졌고, PointRCNN에서는 자동차 AP의 하락폭이 더 컸다. 저자들은 보행자와 자전거 탑승자를 구성하는 점이 상대적으로 적어 반환 강도(intensity) 변화나 점 누락에 민감할 수 있다고 설명한다.

Table IV에서는 강한 이류 안개를 대상으로 반환 강도 변화, 점 누락, 잡음 점을 각각 적용했다. 무조작 기준 대비 세 모델 모두 자동차와 자전거 탑승자는 점 누락에서, 보행자는 반환 강도 변화에서 AP 하락폭이 가장 컸다. 잡음 점 적용 시 아홉 조합 중 여덟 조합에서 AP 변화의 절댓값은 0.78점 이하였다. PointRCNN의 보행자 AP는 4.37점 상승했다.

_Table IV. 강한 이류 안개의 점군 변화를 개별 적용한 3D AP._

| 적용한 변화 | PointPillars Car | PointPillars Pedestrian | PointPillars Cyclist | SECOND Car | SECOND Pedestrian | SECOND Cyclist | PointRCNN Car | PointRCNN Pedestrian | PointRCNN Cyclist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 없음 | 77.28 | 52.29 | 62.60 | 78.62 | 52.98 | 67.16 | 78.77 | 54.40 | 72.14 |
| 반환 강도 변화 | 76.21 | 39.59 | 51.60 | 78.27 | 46.05 | 57.09 | 78.02 | 52.35 | 60.34 |
| 점 누락 | 71.48 | 50.96 | 45.59 | 76.97 | 50.61 | 50.20 | 75.12 | 54.38 | 50.98 |
| 잡음 점 | 77.13 | 51.65 | 61.82 | 78.57 | 52.99 | 66.71 | 78.72 | 58.77 | 71.36 |

## 검출 거리 감소와 센서 주변 허위 표적의 재현

저자들은 현재 모델의 후속 과제로 안개에 따른 라이다 검출 거리 감소를 반영하는 일을 제시한다. 논문은 검출 거리 감소의 근거로 연구 [14]를 인용한다. 저자들은 현재 모델에서 허위 표적을 생성하는 원리가 실제 현상과 다르다고도 지적한다. 실제 센서 가까이에서는 레이저 광선 밀도가 높아 수신기가 물방울에서 돌아오는 산란 전력을 더 크게 받으므로, 이 구간에서 허위 표적이 생기는 과정을 더 정밀하게 모델링해야 한다는 설명이다.

Table III의 AP는 원본 KITTI로 학습한 모델을 합성 안개에서 평가한 값이다. 실제 안개에서도 같은 클래스별 경향이 나타나는지와 합성 안개를 학습에 추가했을 때 AP가 얼마나 달라지는지는 각각 별도의 검증 대상이다.
