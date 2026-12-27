---
title: "Effect of Fog Particle Size Distribution on 3D Object Detection Under Adverse Weather Conditions"
seo_title: "안개 입자 분포 논문 리뷰: 악천후 LiDAR 3D 객체 검출 영향"
date: 2026-11-26 05:04:50 +0900
permalink: /posts/effect-of-fog-particle-size-distribution-on-3d-o/
categories:
  - AI
  - Paper Review
tags: [paper-review, lidar, 3d-object-detection, fog-simulation, mie-scattering]
description: "물방울 크기 분포를 반영한 라이다 안개 합성과 기상광학거리 기반 후방산란 근사를 비교한다. 합성 KITTI에서 PV-RCNN++의 검출 성능이 안개 조건, 객체 클래스, 난이도에 따라 어떻게 달라지는지 살펴본다."
related: [fog-simulation-ona-real-lidar-point-clouds-for-3, parallel-lidars-meet-the-foggy-weather, lidar-light-scattering-augmentation-lisa-physics, benchmark-for-lidar-sensors-in-fog-is-detection, pv-rcnn-point-voxel-feature-set-abstraction-with]
paper:
  authors: "Ajinkya Shinde, Gaurav Sharma, Manisha Pattanaik, Sri Niwas Singh"
  venue: "arXiv 2024"
  institutions: ["Atal Bihari Vajpayee-Indian Institute of Information Technology and Management, Gwalior"]
  arxiv: "https://arxiv.org/abs/2408.01085v1"
---

## 기상광학거리로 근사한 후방산란

안개 속에서 라이다(LiDAR)는 약해진 물체 반사와 물방울에서 되돌아온 신호를 함께 받는다. 이 연구는 물방울의 크기 분포를 반영해 KITTI의 포인트 클라우드(point cloud)에 안개를 합성하고, 후방산란 계수를 기상광학거리(meteorological optical range, MOR)로 근사한 경우와 비교한다. 중간 강도의 안개를 감마와 Junge 분포로 각각 합성했을 때 차량의 검출 성능은 비슷했고, 자전거 이용자와 보행자의 성능은 분포에 따라 더 큰 차이를 보였다.

실제 안개에서 라이다 데이터를 수집하려면 비용이 많이 들고 조건을 맞추기도 어렵다. Hahner 등의 선행 연구는 기존 포인트 클라우드에 안개를 합성하는 방식을 제안했다. 이 논문이 비교 기준으로 삼은 식 (17)은 후방산란 계수 $\beta$를 $0.046/\mathrm{MOR}$로 근사한다. 이 식에서는 MOR가 같으면 물방울의 크기 구성이 달라도 같은 $\beta$가 나온다.

## 물체까지의 왕복 감쇠와 경로상의 물방울 반사

거리 좌표 $R$에서의 수신 전력 $P_R(R)$은 송신 펄스의 전력 $P_T(t)$와 거리별 임펄스 응답(impulse response) $H$를 식 (1)로 결합해 구한다. $c$는 빛의 속도이고, $C_A$는 시간과 거리에 무관한 센서 상수다.

$$
P_R(R)=C_A\int_0^{2R/c}P_T(t)H\left(R-\frac{ct}{2}\right)\,dt.
$$

식 (2)의 송신 전력은 $0\le t\le 2\tau_H$에서 $P_0\sin^2\!\bigl(\pi t/(2\tau_H)\bigr)$이고 그 밖에서는 0이다. $P_0$는 펄스의 최대 전력이고, $\tau_H$는 반전력 펄스 폭(half-power pulse width)이다. 적분 안의 $r=R-ct/2$는 펄스 시각 $t$에 따라 응답을 평가하는 거리다.

식 (3)은 $H$를 광학 채널 응답과 표적 응답의 곱으로 쓴다. 식 (4)~(6)에 따르면 감쇠 계수(attenuation coefficient) $\alpha$가 경로 전체에서 일정할 때 광학 채널의 거리 가중치는 $r>0$에서 다음과 같다.

$$
H_C(r)=\frac{\xi(r)}{r^2}T^2(r)
      =\frac{\xi(r)}{r^2}e^{-2\alpha r}.
$$

$T(r)=e^{-\alpha r}$는 편도 투과를 나타내므로 왕복 경로에서는 제곱한다. $r^{-2}$는 거리에 따른 기하학적 감소를, 교차 함수(crossover function) $\xi(r)$는 송신기가 비추는 영역과 수신기가 보는 영역의 겹침을 반영한다. 수치 계산에서는 $\alpha r$가 무차원이 되도록 계수와 거리의 단위를 맞춰야 한다.

식 (7), (11), (12)는 표적 응답을 실제 물체에서 돌아오는 성분(hard target)과 물방울에서 돌아오는 성분(soft target)으로 나눈다. 실제 물체는 거리 $R_0$에 있고, 이 성분의 계수는 물체의 미분 반사율(differential reflectivity) $\beta_0$다. 물방울 성분에는 후방산란 계수(backscattering coefficient) $\beta$가 곱해지며, 헤비사이드 함수(Heaviside function) $U(R_0-r)$는 표적보다 먼 물방울의 기여를 차단한다. 식 (4), (6), (12)를 식 (1)의 적분항에 대입하면 $r>0$에서 물방울 성분의 거리 가중치는 다음과 같다.

$$
\frac{\xi(r)}{r^2}e^{-2\alpha r}\,\beta U(R_0-r),
\qquad r=R-\frac{ct}{2}.
$$

논문은 식 (15)의 물방울 성분을 심프슨 1/3 법칙(Simpson’s 1/3 rule)으로 적분하고, 식 (16)에서 물체와 물방울 성분의 수신 전력을 더한다. 식 (1)의 상한 $2R/c$에서는 $r=0$에 도달한다. 식 (15)의 상한은 $2\tau_H$이므로, $R<c\tau_H$이면 펄스 적분 구간에 $r<0$인 부분이 생긴다. 수치 적분을 재현할 때는 적분 범위와 $r=0$에서의 $\xi(r)/r^2$ 처리 방식을 확인해야 한다.

## 905 nm에서 물방울 지름으로 구하는 감쇠와 후방산란

논문은 물방울을 액체 구로 가정하고, 송신 파장 905 nm에서 미 이론(Mie theory)으로 지름 $D$에 따른 소광 효율(extinction efficiency) $Q_{\mathrm{ext}}(D)$와 후방산란 효율(backscattering efficiency) $Q_b(D)$를 계산한다. 저자들은 식 (18)과 (19)를 제시할 때 비탄성 산란(non-elastic scattering)을 가정한다. 두 적분에는 물방울 크기 분포 $N(D)$와 면적에 비례하는 $D^2$가 공통 가중치로 들어간다.

$$
\alpha=\frac{\pi}{8}\int_0^\infty D^2Q_{\mathrm{ext}}(D)N(D)\,dD,
\qquad
\beta=\frac{\pi}{8}\int_0^\infty D^2Q_b(D)N(D)\,dD.
$$

그림 1의 큰 지름 구간에서 $Q_{\mathrm{ext}}$는 2 부근에 머물고 $Q_b$는 지름에 따라 크게 변한다. 크기 분포가 바뀌면 두 계수의 변화 폭도 달라질 수 있다.

![물방울 지름에 따른 소광 효율과 후방산란 효율](/assets/img/posts/effect-of-fog-particle-size-distribution-on-3d-o/fig1.png){: w="700" }
_그림 1. 송신 파장 905 nm에서 물방울 지름에 따른 소광 효율과 후방산란 효율._

강한 이류 안개(advection fog)와 중간 강도의 이류 안개에는 네 매개변수 감마 분포(Gamma distribution)를 적용한다. 표 I에서 두 조건은 $\rho$, $a$, $\gamma$를 공유하며, 크기 매개변수 $r_C$가 다르다.

| 이류 안개 강도 | $\rho$ ($\mathrm{cm}^{-3}$) | $a$ | $\gamma$ | $r_C$ ($\mu\mathrm{m}$) |
|---|---:|---:|---:|---:|
| 강함 | 20 | 3 | 1 | 10 |
| 중간 | 20 | 3 | 1 | 8 |

식 (20)은 지름 $D$에 대응하는 반지름 $D/2$로 분포를 표현한다.

$$
N(D)=
\frac{\gamma\rho b^{(a+1)/\gamma}}
     {\Gamma\!\left((a+1)/\gamma\right)}
\left(\frac{D}{2}\right)^a
\exp\!\left[-b\left(\frac{D}{2}\right)^\gamma\right].
$$

양의 정수 $a$는 반지름의 거듭제곱을 정하고, 양의 매개변수 $b$와 $\gamma$는 큰 반지름에서 감소하는 지수항에 들어간다. $\rho$는 분포의 크기를 조절하고, $\Gamma$는 감마 함수다. 식 (20)을 반지름 $s=D/2$로 바꾸고 $u=bs^\gamma$로 치환하면 $\int_0^\infty N(2s)\,ds=\rho$다. 같은 식을 지름에 대해 적분하면 $dD=2\,ds$이므로 $\int_0^\infty N(D)\,dD=2\rho$가 된다. 계수를 재현할 때는 분포의 밀도와 적분 간격을 어느 변수와 길이 단위에 맞췄는지 확인해야 한다.

표 II에서 같은 강도의 감마 조건을 비교하면 $\alpha$는 거의 같다. 분포 적분으로 구한 $\beta$는 표에 보고된 MOR 값의 약 18배와 23배로, 각각 강한 안개와 중간 안개에 해당한다. 중간 안개에서 감마 분포를 멱법칙(power law) 계열의 Junge 분포로 바꾸면 $\alpha$와 $\beta$가 함께 달라진다.

| 이류 안개 강도 | 크기 분포 | $\alpha$ | $\beta$ | $\beta$ 산정 |
|---|---|---:|---:|---|
| 강함 | 감마 | 0.028995 | 0.0011 | MOR 40 m |
| 강함 | 감마 | 0.028996 | 0.020243 | 분포 적분 |
| 중간 | 감마 | 0.018727 | 0.00057 | MOR 80 m |
| 중간 | 감마 | 0.018721 | 0.012894 | 분포 적분 |
| 중간 | Junge | 0.026201 | 0.019104 | 분포 적분 |

## 합성 KITTI에서 클래스에 따라 달라진 AP

그림 4의 예시에서 저자들은 두 안개 강도 모두 크기 분포로 $\beta$를 구했을 때 MOR 근사를 썼을 때보다 장면에 점이 더 많이 생성됐다고 보고한다. $\beta$ 산정 방식에 따라 검출기에 들어가는 포인트 클라우드가 달라진 사례다.

![안개 강도와 후방산란 계수 산정 방식에 따른 포인트 클라우드](/assets/img/posts/effect-of-fog-particle-size-distribution-on-3d-o/fig4.jpg){: w="700" }
_그림 4. (a)·(b)는 감마 분포 적분, (c)·(d)는 MOR 근사를 사용한 장면이며, 각 쌍은 강한 안개와 중간 안개 순서다. (e)는 중간 안개에 Junge 분포를 적용한 장면이다._

저자들은 안개를 합성한 KITTI로 PV-RCNN++를 200에폭 학습했다. 이 검출기는 3D 복셀(voxel) CNN으로 영역 후보를 만드는 PV-RCNN 계열에, 제안 영역 중심의 섹터별 샘플링(sectorized proposal-centric sampling)과 국소 특징을 모으는 VectorPool 집계를 더한다. 평가 대상은 차량(Car), 자전거 이용자(Cyclist), 보행자(Pedestrian)다.

표 III는 클래스별 평균 정밀도(average precision, AP)와 세 클래스의 AP를 평균한 mAP를 보고한다. 교집합 대비 합집합 비율(intersection over union, IoU)의 임계값은 차량에서 0.7, 자전거 이용자와 보행자에서 0.5다. 각 셀의 수치는 백분율이며 **easy / medium / hard** 순서다.

| 이류 안개 조건 | 차량 AP@0.7 | 자전거 이용자 AP@0.5 | 보행자 AP@0.5 | mAP |
|---|---:|---:|---:|---:|
| 강함 · MOR | 98.85 / 90.64 / 88.09 | 91.18 / 86.83 / 84.27 | 82.31 / 76.81 / 73.41 | 90.78 / 84.76 / 81.92 |
| 강함 · 감마 분포 적분 | 98.10 / 91.17 / 88.51 | 86.49 / 84.40 / 81.85 | 79.73 / 74.45 / 71.60 | 88.10 / 83.34 / 80.65 |
| 중간 · MOR | 97.91 / 91.60 / 89.27 | 95.59 / 91.55 / 87.84 | 85.52 / 81.82 / 78.50 | 93.01 / 88.32 / 85.20 |
| 중간 · 감마 분포 적분 | 98.93 / 91.47 / 88.83 | 94.80 / 91.36 / 88.16 | 83.76 / 80.17 / 77.31 | 92.50 / 87.66 / 84.77 |
| 중간 · Junge 분포 적분 | 98.92 / 91.08 / 88.42 | 92.46 / 86.92 / 84.33 | 81.95 / 76.06 / 72.79 | 91.11 / 84.69 / 81.85 |

강한 안개에서 차량의 medium과 hard AP는 감마 분포 적분을 쓴 조건이 MOR보다 높았다. 자전거 이용자와 보행자의 AP는 세 난이도 모두 MOR 쪽이 높았고, mAP도 MOR에서 1.27~2.68%p 높았다. 중간 안개에서 MOR의 mAP는 감마 분포를 쓴 조건보다 난이도별로 0.43~0.66%p 높았다.

중간 안개에서 감마와 Junge를 비교하면 차량 AP 차이는 어느 난이도에서도 0.5%p에 이르지 않았다. 감마 쪽이 높았던 자전거 이용자 medium과 보행자 hard의 차이는 각각 4.44%p와 4.52%p였다. 차량 성능만으로 분포를 선택하면 다른 클래스에서 나타나는 차이를 가릴 수 있다.

## 3D 상자와 BEV 상자에서 달라지는 난이도 효과

강한 안개를 감마 분포로 합성한 조건에서 3D 상자 검출 성능은 에폭이 늘면서 상승하다가 완만해졌다. 같은 조건의 조감도(bird’s-eye view, BEV) 평가에서도 세 난이도에서 차량 곡선이 가장 높고 보행자 곡선이 가장 낮았다. 논문 본문은 hard 보행자의 BEV 성능을 약 77%로 보고한다. 그림 6(c)에서 같은 클래스의 200에폭 끝점은 눈금상 약 74%다.

중간 안개를 감마와 Junge 분포로 합성한 3D 상자 평가에서는 medium과 hard에서 차량과 자전거 이용자의 곡선이 가까워졌다. 중간 안개의 MOR 조건에서도 비슷한 양상이 보고됐다. 저자들은 대상 크기와 차폐, 물체를 나타내는 점의 희소성을 클래스별 차이의 가능한 설명으로 들었다.

![중간 안개에서 감마와 Junge 분포를 적용한 3D 상자 검출 곡선](/assets/img/posts/effect-of-fog-particle-size-distribution-on-3d-o/fig7.png){: w="700" }
_그림 7. 3D 상자 검출의 에폭별 성능. 실선은 감마 분포, 점선은 Junge 분포다. (a)~(c)는 easy, medium, hard 순서다._

감마와 Junge를 적용한 중간 안개의 BEV 평가에서는 3D 상자 평가보다 medium과 hard 난이도의 영향이 작았다. 두 난이도에서도 차량과 자전거 이용자의 BEV 성능 곡선은 구분됐다.

![중간 안개에서 감마와 Junge 분포를 적용한 BEV 상자 검출 곡선](/assets/img/posts/effect-of-fog-particle-size-distribution-on-3d-o/fig8.png){: w="700" }
_그림 8. 그림 7과 같은 안개 분포와 난이도 순서로 비교한 BEV 상자 검출의 에폭별 성능._

## 합성 장면의 점 밀도와 실측 안개에서의 검출

저자들은 물방울 크기 분포를 반영해 더 많은 점이 생성된 장면이 실제 안개의 영향을 더 충실하게 나타낼 수 있다고 해석했다. 그림 4와 표 III가 보여주는 범위는 합성 안개에서의 포인트 클라우드 변화와 검출 성능이다. 실제 도로에서 어느 방식이 라이다 반사와 검출 오차를 더 잘 재현하는지 판단하려면 실측 안개 장면과 대조해야 한다. 저자들은 눈·연무·비가 안개와 함께 나타나는 조건을 후속 과제로 제시했다.
