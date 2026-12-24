---
title: "Simulating Realistic Rain, Snow, and Fog Variations For Comprehensive Performance Characterization of LiDAR Perception"
seo_title: "LiDAR 비·눈·안개 시뮬레이션 논문 리뷰: 검출 성능 변화 분석"
date: 2026-11-30 01:54:15 +0900
permalink: /posts/simulating-realistic-rain-snow-and-fog-variation/
categories:
  - AI
  - Paper Review
tags: [paper-review, lidar, point-cloud, adverse-weather, object-detection]
description: "맑은 날의 라이다 점군에 비·눈·안개를 모사하는 방법과 악천후 기록을 이용한 보정 절차를 살펴본다. KITTI에서 기상 강도에 따른 PointPillars의 전체 검출 성능과 클래스별 AP 변화를 비교한다."
related: [lidar-snowfall-simulation-for-robust-3d-object-d, fog-simulation-ona-real-lidar-point-clouds-for-3, lidar-light-scattering-augmentation-lisa-physics, simulating-road-spray-effects-in-automotive-lida, weather-influence-and-classification-with-automo]
paper:
  authors: "Sven Teufel, Georg Volk, Alexander von Bernuth and Oliver Bringmann"
  venue: "2022 IEEE 95th Vehicular Technology Conference (VTC2022-Spring)"
  url: "https://doi.org/10.1109/VTC2022-Spring54318.2022.9860868"
---

## 악천후에서 달라지는 라이다 점의 유무·위치·강도

같은 주행 장면에 강수율이나 가시거리를 달리 적용하면 검출기의 성능이 기상 강도에 따라 어떻게 변하는지 비교할 수 있다. 이 논문은 맑은 날 취득한 라이다(LiDAR) 점군(point cloud)에 비와 눈은 광선 추적(ray tracing)으로, 안개는 거리 기반 확률 모델로 적용한다. 악천후 조건에서 측정한 점군으로 시뮬레이터를 보정한 뒤, 기상 변형 없이 학습한 PointPillars에서 전체 검출 성능과 클래스별 변화를 측정했다. [논문 DOI](https://doi.org/10.1109/VTC2022-Spring54318.2022.9860868)

레이저가 입자에 흡수되거나 산란되면 물체에서 돌아오는 신호가 약해져 관측점이 줄어든다. 입자에서 후방 산란(backscattering)된 빛은 센서 가까이에 허위점(false point)을 만든다. 젖은 노면에서는 반사 강도가 낮아질 수 있고, 눈 덮인 노면에서는 높아질 수 있다. 이 효과를 재현하려면 어떤 점을 남길지, 남긴 점의 위치와 강도를 어떻게 정할지 결정해야 한다.

실제 악천후 기록으로 평가할 수 있는 범위는 촬영한 장면과 기상 조건에 한정된다. 논문은 Waymo와 DENSE처럼 악천후를 포함한 자료에서도 일부 기록의 기상 강도를 알기 어렵다고 지적한다. 선행 비 모델 가운데 Hasirlioglu 등의 방식은 광선이 빗방울에 충분히 닿으면 점을 가장 가까운 교차 위치로 옮겼고, Goodin 등의 방식은 점 삭제도 지원했다.

## 비 모델에서 점의 이동과 삭제를 결정하는 두 교차 비율

비 모델은 센서의 시야 안에 구형 빗방울의 위치를 균일하게 배치한다. 안정적인 빗방울의 최대 지름으로 제시된 6 mm를 상한으로 두며, 그림 2의 강우 예시에서는 Feingold–Levin 로그정규분포(lognormal distribution)로 지름을 정했다.

센서에서 원래 관측점 $P$를 향하는 벡터를 $\vec{P}$라 하고, $\vec{P}$와 $Z$축의 외적으로 초기 회전축을 만든다. 원형 빔의 발산각(beam divergence)을 $\phi$, 반경 방향의 광선 수를 $N_r$, 중심에서 뻗는 방사선 수를 $N_c$라 하면 반경 방향의 각 간격 $\delta$와 방사선 사이의 회전 간격 $\alpha$는 다음과 같다.

$$
\delta=\frac{\phi}{2N_r},\qquad \alpha=\frac{360^\circ}{N_c}.
$$

회전축을 $\vec{P}$ 둘레로 $\alpha$씩 돌리고, 각 회전축 주위로 $\vec{P}$를 $\delta$ 간격으로 돌려 광선을 만든다. 광선의 끝점은 원래 관측점을 중심으로 별 모양을 이룬다. $\vec{P}$가 $Z$축과 평행하면 외적이 영벡터가 되므로 구현에는 이 경우에 쓸 유효한 회전축이 필요하다.

![원래 관측점을 중심으로 방사형 광선을 배치한 빔 발산 근사](/assets/img/posts/simulating-realistic-rain-snow-and-fog-variation/fig1.png){: w="500" }
_그림 1. 반경 방향 광선 수가 2이고 방사선 수가 12인 예시다. 빨간 점은 원래 관측점이고 회색 점은 생성한 광선의 끝점이다._

한 관측점에서 생성한 전체 광선 수를 $N_{\mathrm{rays}}$, 빗방울에 닿은 광선 수를 $N_{\mathrm{intersects}}$라 한다. $N_{\mathrm{most}}$는 교차가 가장 많은 빗방울에 닿은 광선 수다. 전체 교차 비율 $R_{\mathrm{all}}$은 관측점을 수정할지 결정하고, 교차 광선이 한 빗방울에 집중된 비율 $R_{\mathrm{most}}$는 이동과 삭제를 가른다.

$$
R_{\mathrm{all}}=\frac{N_{\mathrm{intersects}}}{N_{\mathrm{rays}}},
\qquad
R_{\mathrm{most}}=\frac{N_{\mathrm{most}}}{N_{\mathrm{intersects}}}.
$$

저자들은 광선이 가장 많이 닿은 빗방울에서 가장 강한 반사가 돌아올 것으로 보아 그 위치를 이동 분기에 사용했다. 삭제 분기는 흡수와 산란으로 관측점이 사라지는 효과를 모사한다.

```text
R_all을 계산한다.
R_all이 T_all 이하이면 점을 원래 위치에 남긴다.
R_all이 T_all을 초과하면 R_most를 계산한다.
    R_most가 T_most보다 크면 점을 최다 교차 빗방울 위치로 옮긴다.
    R_most가 T_most보다 작으면 점을 삭제한다.
```

논문에서 사용한 양의 $T_{\mathrm{all}}$에서는 교차한 광선이 0개일 때 첫 분기에서 처리되므로 두 번째 비율의 분모가 0이 되는 경우를 피할 수 있다. 구현에서는 $R_{\mathrm{most}}=T_{\mathrm{most}}$인 경계의 동작을 별도로 정해야 한다.

비 실험에는 $T_{\mathrm{all}}=0.15$, $T_{\mathrm{most}}=0.8$, $N_r=5$, $N_c=20$, $\phi=0.1146^\circ$를 적용했다. CEREMA 기록에서 비로 생긴 허위점의 99.3%가 최대 강도의 0.5% 미만이었다. 이에 따라 이동한 점의 강도는 최대 강도의 0–0.5%에서 균일하게 뽑고, 원래 위치에 남은 점의 강도는 젖은 표면을 반영해 기존의 90%로 낮췄다.

## 눈송이의 녹인 지름과 질량 농도

눈 모델도 광선 추적을 사용한다. 강수율 $R$의 수치를 $\mathrm{mm/h}$ 단위로 넣고, $D$를 눈송이를 녹였을 때의 지름으로 둔다. 지름 구간당 수밀도 $N(D)$는 Gunn–Marshall 분포에 Sekhon과 Srivastava의 보정을 적용한 형태다.

$$
\begin{aligned}
N(D)&=N_0 e^{-\Lambda D},\\
N_0&=2500R^{-0.94}\,\mathrm{m^{-3}\,mm^{-1}},\\
\Lambda&=2.29R^{-0.48}\,\mathrm{mm^{-1}}.
\end{aligned}
$$

이 식은 $R>0$에서 적용되며, $D$를 mm로 넣으면 지수의 $\Lambda D$는 무차원이다. $N_0$는 수밀도의 크기를, $\Lambda$는 지름이 커질 때 수밀도가 감소하는 속도를 정한다. 광선 추적에 쓰는 실제 눈송이 지름은 $D$에 1–5의 배율을 곱해 얻는다. 수분이 많은 눈에는 작은 배율을, 마른 눈이나 가지가 발달한 결정에는 큰 배율을 사용한다. 질량 농도 $M_s$는 짙은 눈에서 $0.30R$, 약한 눈에서 $0.47R$로 설정한다. $M_s$를 평균 눈송이 질량 $m_d$로 나눈 $N_s=M_s/m_d$가 단위 부피당 눈송이 수다. 이 계산에서는 $M_s$와 $m_d$의 질량 단위를 맞춰야 한다.

눈에는 비와 같은 빔 발산 설정을 쓰고, 교차 임계값은 $T_{\mathrm{all}}=0.6$, $T_{\mathrm{most}}=0.2$로 바꿨다. 눈송이에서 돌아온 허위점의 강도 $x$에는 DENSE 실제 주행 기록에 맞춘 이동 로그정규분포를 적용했다. 논문의 확률밀도는 $x>\Theta$에서 다음과 같다.

$$
I(x)=
\frac{1}{(x-\Theta)\sigma\sqrt{2\pi}}
\exp\!\left[-\frac{\left(\ln\!\frac{x-\Theta}{m}\right)^2}{2\sigma^2}\right].
$$

적합값은 이동량 $\Theta=0.105$, 척도 $m=0.204$, 로그 항의 표준편차 $\sigma=0.649$다. 원래 위치에 남은 점에는 표면별 강도 보정을 적용한다. 눈 덮인 도로의 관측 강도가 눈이 덮이지 않은 도로보다 평균 약 25% 높았던 결과를 바탕으로 눈 덮인 표면의 강도를 25% 높였고, 젖은 표면에서는 10% 낮췄다.

## 안개의 점 수정 확률과 왕복 감쇠

논문이 인용한 입자 수밀도는 안개가 약 $100\,\mathrm{cm^{-3}}$, 비가 약 $0.001\,\mathrm{cm^{-3}}$로, 안개가 약 $10^5$배 높다. 입자마다 광선 교차를 검사하는 계산 부담을 줄이기 위해 저자들은 공간적으로 균일한 안개를 가정하고 맑은 날의 관측점을 확률적으로 변형했다.

센서에서 원래 점까지의 편도 거리를 $r$, 기상 가시거리를 $V>0$이라 하며 둘 다 m 단위로 잰다. 보정 모수 $\epsilon$은 거리 $r$에 따른 수정 확률을 정한다. 삭제 확률 $p_{\mathrm{delete}}$는 수정 대상으로 뽑힌 점에만 적용하며, $a$와 $b$는 가시거리에 대한 삭제 확률 곡선을 정하는 보정 모수다.

$$
p_{\mathrm{modify}}(r)=1-e^{-r\epsilon},
\qquad
p_{\mathrm{delete}}=a e^{bV}+1.
$$

원래 관측점 하나가 삭제될 확률은 두 확률의 곱 $p_{\mathrm{modify}}(r)p_{\mathrm{delete}}$다. 수정 대상으로 뽑혔으나 삭제되지 않은 점에는 센서 근처의 후방 산란점을 모사할 새 거리를 할당한다. 센서의 최소 측정 거리 $d_{\min}$에 척도가 $\lambda$인 지수분포의 표본 $x$를 더해 새 거리 $d_{\min}+x$를 얻는다.

$$
f(x)=\frac{1}{\lambda}\exp\!\left(-\frac{x}{\lambda}\right),
\qquad x\ge0,\quad \lambda>0.
$$

최소 측정 거리를 더하면 새 거리의 하한이 보장된다. 원래 점보다 가까워지는 조건은 $d_{\min}+x<r$, 즉 $x<r-d_{\min}$이다. 논문이 제시한 지수분포에는 원래 거리에 따른 상한이 없어 이 범위를 벗어나는 표본도 가능하다.

새 거리를 받은 허위점의 강도는 최대 강도의 0–32%에서 균일하게 뽑는다. 보정에 쓴 기록에서 후방 산란점의 95.7%가 최대 강도의 32% 미만이었다. 원래 위치에 남은 점에는 비어–람베르트 법칙(Beer–Lambert law)을 적용한다. $I_0$를 원래 강도, $d$를 안개 속 광경로 길이, $\gamma$를 소광 계수(extinction coefficient)로 두면 논문의 감쇠식은 다음과 같다.

$$
I(d)=I_0 e^{-\gamma d},
\qquad
\gamma=\frac{-\ln(0.05)}{V}.
$$

레이저는 점까지 갔다가 센서로 돌아오므로 광경로 길이는 $d=2r$이다. 따라서 원래 강도에 곱하는 감쇠 계수는 $e^{-2\gamma r}$이다.

## 샴퍼 거리와 센서 거리 분포로 얻은 안개 보정값

DENSE 자료 가운데 눈에는 실제 주행 기록을, 비와 안개에는 CEREMA 기상 모사 시설의 기록을 사용했다. 안개 모수는 시뮬레이션 점군과 가시거리를 아는 실측 점군 사이의 차이를 두 기준으로 각각 최소화해 얻었다. 샴퍼 거리(Chamfer distance)는 두 점군 $P$, $Q$의 각 점에서 상대 점군의 최근접점까지 잰 제곱거리를 양방향으로 합한다.

$$
\mathrm{CD}(P,Q)=\sum_{p\in P}\min_{q\in Q}\lVert p-q\rVert_2^2+\sum_{q\in Q}\min_{p\in P}\lVert p-q\rVert_2^2.
$$

센서 거리 분포 기준은 각 점에서 센서까지의 거리를 모아 두 분포의 바서슈타인 거리(Wasserstein distance)를 계산한다. 각 점의 센서 거리를 유지한 채 방향을 바꾸면 이 거리 분포는 그대로 유지된다.

| 안개 보정 기준 | 수정 확률의 모수 $\epsilon$ | 새 거리 분포의 척도 $\lambda$ | 조건부 삭제 확률의 모수 $(a,b)$ |
|---|---:|---:|---:|
| 샴퍼 거리 | $0.23e^{-0.0082V}$ | $-0.00600V+2.31$ | $(-0.70,-0.024)$ |
| 센서 거리 분포 | $0.32e^{-0.0220V}$ | $-0.00846V+2.29$ | $(-0.63,-0.020)$ |

표의 식에는 가시거리 $V$를 m 단위로 대입한다. 두 기준 모두 가시거리가 길어질수록 $\lambda$가 작아진다. 선형 적합식을 적용할 때는 지수분포의 척도 조건인 $\lambda>0$을 만족해야 한다.

그림 2는 같은 KITTI 장면에 비와 눈을 각각 $4\,\mathrm{mm/h}$로 적용하고, 안개는 가시거리 80 m로 적용한 예다. 눈에는 약한 눈 설정에서 지름 배율 2와 평균 눈송이 질량 2 mg을 사용했고, 안개에는 샴퍼 거리로 얻은 보정값을 사용했다.

![동일한 KITTI 장면의 원본 점군과 비·눈·안개를 각각 적용한 점군](/assets/img/posts/simulating-realistic-rain-snow-and-fog-variation/fig2.jpg){: w="700" }
_그림 2. 원본과 기상별 점군의 조감도다. 점의 색은 반사 강도를 나타낸다._

## PointPillars의 mAP는 안개에서 가장 크게 하락했다

PointPillars는 기상 시뮬레이션을 적용하지 않은 KITTI 3D 물체 검출 데이터로 학습했다. 전체 평가는 KITTI raw에서 길이가 30초 이상이고 레이블이 달린 물체를 10개 이상 포함한 기록을 사용했다. 조감도(bird’s-eye view)에서 겹침 기준 50%를 적용해 참양성 검출을 판정하고, 자동차·보행자·자전거 이용자의 평균 정밀도(average precision, AP)를 평균해 mAP를 구했다. 종합 안전 지표(comprehensive safety metric, CSM)는 물체 추적을 생략한 검출 전용 설정으로 계산했다. 클래스별 평가는 보행자와 자전거 이용자 사례가 더 많은 KITTI 3D 물체 검출 데이터의 첫 300프레임에서 별도로 진행했다.

| 기상 | KITTI raw의 설정별 mAP 하락폭(논문 p. 5) | 최대 CSM 하락폭 보고값(논문 p. 5) |
|---|---|---:|
| 비 | Deirmendjian 32.45%p, Feingold–Levin과 Marshall–Palmer 각각 32.39%p | 3.34%p |
| 눈 | 약한 눈 25.68%p, 짙은 눈 28.11%p | 3.99%p |
| 안개 | 센서 거리 분포 보정 37.42%p, 샴퍼 거리 보정 40.25%p | 7.27%p |

빗방울 지름 분포 세 가지에서 보고된 mAP 하락폭은 비슷했다. 안개에서는 점군을 실측값에 맞추는 기준에 따라 가시거리별 성능 곡선이 달라졌다. 샴퍼 거리로 보정한 안개는 센서 거리 분포로 보정한 안개보다 가시거리가 비교적 긴 구간에서도 더 낮은 mAP를 보였다.

논문 그림 3의 가운데 행에서 읽은 CSM 하락폭은 세 기상 모두에서 논문 본문의 보고값보다 컸다. 기상 변형 없이 평가한 점선 기준은 약 0.715다. 비의 Deirmendjian 분포와 짙은 눈 곡선은 각각 약 0.677과 0.671까지 내려가 기준보다 약 3.8%p와 4.4%p 낮다. 센서 거리 분포로 보정한 안개에서는 가시거리 60 m의 CSM이 약 0.620으로, 기준보다 약 9.5%p 낮다. 이 차이는 그래프에서 읽은 근삿값이다.

![안개, 비, 눈의 조건별 검출 성능과 종합 안전 지표](/assets/img/posts/simulating-realistic-rain-snow-and-fog-variation/fig3.png){: w="800" }
_그림 3. 위 두 행은 KITTI raw의 mAP와 CSM이다. 아래 행은 KITTI 3D 물체 검출 데이터에서의 클래스별 AP다._

저자들은 KITTI raw에서 자차 속도가 비교적 낮아 제동 시간이 짧고 자차와 다른 물체의 경로가 교차하는 경우도 드물어, 안전에 직접 관련된 물체가 거의 없었다고 설명한다. 이 실험의 CSM은 해당 기록의 주행 상황에 한정된 추정치다.

## 짙은 안개에서 보행자와 자전거 이용자의 AP가 0%에 도달했다

클래스별 평가는 안개에 센서 거리 분포 보정, 비에 Feingold–Levin 분포, 눈에 짙은 눈 설정을 사용했다. 저자들은 기상 변형 전에도 보행자와 자전거 이용자의 검출 성능이 자동차보다 낮았다고 설명한다. 논문 그림 3의 아래 행에서는 가시거리가 가장 짧은 조건에서 두 클래스의 AP가 모두 0%에 도달했다. 비에서는 강수율이 늘어나는 일부 구간에서 보행자 AP가 소폭 상승했다. 저자들은 해당 구간에서 참양성 검출이 유지되는 동안 오검출이 줄었다고 보고했다. 자동차의 AP 곡선은 별도의 KITTI raw 평가에서 얻은 mAP 곡선과 비슷한 형태를 보였다.

저자들은 같은 시뮬레이터를 학습 데이터 증강에도 활용할 수 있다고 제안한다. 합성 날씨를 추가해 재학습했을 때 실제 악천후에서 검출 성능이 얼마나 달라지는지는 별도의 학습·평가 비교가 필요한 질문이다.
