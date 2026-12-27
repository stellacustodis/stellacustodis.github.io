---
title: "Sunshine to Rainstorm: Cross-Weather Knowledge Distillation for Robust 3D Object Detection"
seo_title: "DRET·SRKD 논문 리뷰: 비 오는 날에도 강한 LiDAR 3D 검출"
date: 2026-11-27 13:56:27 +0900
permalink: /posts/sunshine-to-rainstorm-cross-weather-knowledge-di/
categories:
  - AI
  - Paper Review
tags: [paper-review, lidar, 3d-object-detection, knowledge-distillation, adverse-weather]
description: "DRET는 차량 물보라와 LiDAR 반사점 손실을 모사하고, SRKD는 같은 장면의 맑은 입력에서 얻은 특징과 예측을 강우 입력을 보는 검출기에 전달한다. Waymo 강우 평가에서 두 방법을 결합하자 세 검출기의 전체 L2 mAP가 3.0–4.3%p 올랐다."
related: [realistic-rainy-weather-simulation-for-lidars-in]
paper:
  authors: "Xun Huang, Hai Wu, Xin Li, Xiaoliang Fan, Chenglu Wen, Cheng Wang"
  venue: "AAAI 2024"
  institutions: ["Xiamen University", "Texas A&M University"]
---

## 물보라와 점 손실이 차량 검출에 만드는 오류

비가 오면 차량 주변의 물보라가 LiDAR 반사점으로 들어오고, 원래 물체에서 돌아오던 신호는 약해져 일부 점이 사라진다. 밀집된 물보라는 별도 물체처럼 검출되거나 실제 물체에 대한 예측 신뢰도를 낮출 수 있다. 듬성듬성 남은 배경점이 오탐으로 이어지는 경우도 있으며, 물체 자체의 점이 줄면 검출기가 물체를 놓치기 쉬워진다. Waymo Open Dataset의 Perception 부분집합(WOD-P)에서 비가 오는 샘플은 0.6%에 그친다.

원문 표 1의 Voxel-RCNN 차량 검출 결과에서는 세 IoU(intersection over union) 임곗값 모두에서 비가 올 때 정밀도와 재현율이 떨어졌다. 정밀도 하락 폭이 재현율 하락 폭보다 컸다.

| IoU 임곗값 | 맑음 정밀도 (%) | 비 정밀도 (%) | 맑음 재현율 (%) | 비 재현율 (%) |
|---:|---:|---:|---:|---:|
| 0.3 | 46.8 | 33.6 | 87.3 | 83.2 |
| 0.5 | 44.8 | 32.3 | 84.1 | 80.0 |
| 0.7 | 34.6 | 27.3 | 69.7 | 66.7 |

![비가 오는 장면의 LiDAR 점과 차량 정답·예측 상자](/assets/img/posts/sunshine-to-rainstorm-cross-weather-knowledge-di/figure5.png){: w="700" }
_그림 5. 빨간색은 예측 상자, 파란색은 정답 상자다. 물보라가 밀집한 ①과 배경점이 듬성듬성 남은 ③에는 오탐이 보인다. ②와 ④에는 예측 상자가 없는 정답 상자가 보인다._

LISA는 LiDAR 빛의 산란을 모사한다. 저자들은 이 방식이 차량 주변의 밀집된 비 잡음을 충분히 재현하지 못한다고 지적한다. SPRAY는 주행 차량의 물보라를 동역학으로 생성하며, 여기에 수신 전력 저하로 점이 사라지는 현상까지 재현하는 것이 DRET의 설계 과제다. 검출 단계에서 기존 잡음 제거와 점 보완 연구는 각각 잡음과 점 손실에 대응했다. LDNet은 맑은 날의 교사 검출기에서 악천후 입력을 받는 학생 검출기로 지식을 전달하는 방식을 제시했다.

이 논문은 DRET(Dynamics and Rainy Environment Theory)로 같은 장면의 합성 강우 입력을 만들고, 맑음-강우 지식 증류(Sunny-to-Rainy Knowledge Distillation, SRKD)로 교사의 특징과 예측을 학생에게 전달한다. 객체의 관측이 얼마나 달라졌는지에 따라 특징 증류의 강도를 조절하고, 합성 과정에서 얻은 비 잡음 레이블로 잡음에 의한 오탐을 억제한다.

![DRET의 물보라 생성과 장면 처리, SRKD의 교사·학생 학습 구조](/assets/img/posts/sunshine-to-rainstorm-cross-weather-knowledge-di/figure3.jpg){: w="800" }
_그림 3. 교사는 맑은 원본을, 학생은 DRET로 변환한 같은 장면을 입력받는다. (c)는 형상과 밀도에 같은 모자 기호를 표시한다. 두 항의 기호는 식 (3)–(4)에서 구분한다._

## DRET의 물보라 생성과 LiDAR 반사 재계산

첫 단계는 Unity3D에서 움직이는 차량의 물보라를 입자로 생성한다. SPRAY의 차량 앞쪽 파동(bow wave), 측면 파동(side wave), 타이어가 들어 올리는 물(tread pickup)을 재현하고, 펄린 노이즈(Perlin noise)로 세 좌표축에 무작위 가속도를 주어 바람의 교란을 모사한다. 두 번째 단계에서는 LiDAR의 위치, 개수, 기울기, 최대 측정 거리를 이용해 맑은 점 집합 $D$의 점 $D_i$와 물 입자 $P_j$를 같은 레이저 빔에 대응시킨다.

원래 점 $D_i$의 반사 강도와 거리는 각각 $I_i$, $R_i$이고, 대응하는 입자 $P_j$의 거리는 $R_j$다. 식 (1)은 이 입자의 반사 강도 $I_j$를 계산한다. 시간 변수 $t$는 0부터 반전력 펄스 폭(half-power pulse width) $\tau_H$의 두 배까지 움직인다. $c$는 빛의 속도, $\alpha$는 감쇠 계수, $\beta$는 산란율, $\beta_0$는 원래 점의 미분 반사율이다.

$$
\begin{aligned}
I_j = C_A P_0\beta\int_0^{2\tau_H}
&\sin^2\!\left(\frac{\pi t}{2\tau_H}\right)
\frac{\exp[-2\alpha(R_j-ct/2)]}{(R_j-ct/2)^2}\\
&\cdot\gamma(R_j-ct/2)\,U(R_i-R_j+ct/2)\,dt .
\end{aligned}
\tag{1}
$$

$$
C_A P_0 = I_i\frac{R_i^2}{\beta_0},
\qquad
\gamma(R)=
\begin{cases}
0 & R\le R_1,\\
(R-R_1)/(R_2-R_1) & R_1<R<R_2,\\
1 & R_2\le R.
\end{cases}
$$

계수 $C_A P_0$는 원래 반사점의 강도·거리·반사율로 새 반사 강도의 스케일을 정한다. 적분 안의 사인 제곱은 펄스의 시간별 기여를 가중하고, 지수항과 거리 제곱의 역수는 거리 $R_j-ct/2$에 따른 신호 약화를 반영한다. 센서의 광학 응답 $\gamma$는 $R_1$과 $R_2$ 사이에서 0부터 1까지 선형으로 증가한다. 헤비사이드 함수(Heaviside function) $U$는 $R_j-ct/2>R_i$인 구간의 적분항을 0으로 만든다. 논문은 이 적분을 심프슨 1/3 법칙으로 계산한다.

반사 강도를 계산한 물 입자로 대응하는 원래 점을 교체해 물보라가 기존 반사를 가리는 효과를 $D'$에 반영한다. 이어 $D'$에 남은 원래 점을 강우 조건에 맞게 보정한다. 필터는 각 점의 강도와 거리로 수신 전력 $\mathcal P_i=I_i/R_i^2$를 계산하고, 최소 수신 전력 $\mathcal P_{\min}$ 이상인 점을 남겨 합성 강우 점 집합 $D^*$를 만든다.

$$
D^*=\{D'_i\mid \mathcal P_i\ge\mathcal P_{\min}\}.
\tag{2}
$$

저자들은 LISA, SPRAY, DRET 각각으로 강우 포인트 클라우드 1만 개를 생성해 실제 비 데이터와 비교했다. DRET는 LISA보다 비 잡음점과 전체 점의 평균 강도 차이가 작았다. 원래 장면에서 온 점만 보면 LISA의 강도 차이가 더 작았다. 거리 구간별 점 개수 차이는 DRET가 대체로 작았으며, 30–40 m 구간에서는 LISA가 DRET보다 실제 데이터에 가까웠다.

![실제 강우와 합성 강우 사이의 평균 반사 강도 및 거리별 점 개수 차이](/assets/img/posts/sunshine-to-rainstorm-cross-weather-knowledge-di/figure4.png){: w="700" }
_그림 4. 왼쪽은 점 종류별 평균 반사 강도 차이, 오른쪽은 0–50 m를 나눈 거리 구간별 평균 점 개수 차이다._

## AWID의 객체별 특징 증류 가중치

같은 정답 상자도 비가 오면 점 개수나 분포가 달라진다. 관심 영역(region of interest, RoI) 특징을 모든 상자에서 같은 강도로 맞추면 관측이 크게 달라진 객체에도 동일한 제약이 걸린다. 적응 가중 인스턴스 증류(Adaptively Weighted Instance Distillation, AWID)는 2단계 검출기의 RoI 헤드에서 상자별 유사도로 특징 증류의 강도를 조절한다.

정답 상자 $B_i$ 안에 있는 맑은 입력과 합성 강우 입력의 점 집합을 각각 $PC_i^s$, $PC_i^r$라 하고, 점 개수를 $d_i^s$, $d_i^r$라 한다. 밀도 유사도 $\hat S_i$는 두 점 개수의 차이를 더 작은 점 개수와 함께 고려한다. 형상 유사도 $\tilde S_i$는 두 점 집합 사이의 챔퍼 거리(Chamfer distance) $d_{CD}$를 반영한다. $\epsilon=10^{-6}$은 밀도 항의 분모가 0이 되는 것을 막는다.

$$
\hat S_i=\tanh\!\left(
\frac{\min(d_i^s,d_i^r)}{|d_i^s-d_i^r|+\epsilon}
\right)
\tag{3}
$$

$$
\tilde S_i=1-\tanh\!\bigl(d_{CD}(PC_i^s,PC_i^r)\bigr)
\tag{4}
$$

$$
S_i=\hat S_i\cdot\tilde S_i
\tag{5}
$$

식 (3)에서 두 점 개수 중 작은 값이 양수로 고정돼 있으면, 점 개수 차이가 커질수록 밀도 가중치가 작아진다. 한쪽 점 집합이 비면 밀도 항은 0이 되며, 챔퍼 거리 계산에는 빈 집합을 처리하는 별도 규칙이 필요하다. 식 (4)는 거리가 커질수록 형상 가중치를 낮춘다. 두 유사도의 곱이 최종 가중치 $S_i$이므로 어느 한쪽이 낮아도 그 상자의 증류 기여가 작아진다.

$I_i^s$와 $I_i^r$는 상자 $i$의 교사와 학생 특징이다. 정답 상자 집합 $B$에서 대응 특징 사이의 Smooth L1 오차에 $S_i$를 곱하고, 정답 상자 개수 $|B|$로 나눈다.

$$
\mathcal L_{\mathrm{ins}}
=\frac{1}{|B|}\sum_{i\in B}
S_i\,\mathcal L_{\mathrm{sml1}}(I_i^s,I_i^r).
\tag{6}
$$

## PRD의 전경 분류 신뢰도 필터와 상자 회귀

정밀 응답 증류(Precise Response Distillation, PRD)는 같은 장면에 대한 분류와 상자 회귀 출력에 교사 신호를 전달한다. $G$는 추정 전경 위치의 집합이다. $c_i^s$와 $c_i^r$는 위치 $i$의 교사와 학생 분류 출력이고, $b^s$와 $b^r$는 각각의 상자 회귀 출력이다. 분류 증류에는 시그모이드 $\phi$를 적용한 교사 점수가 $\mathcal T=0.5$ 이상인 위치의 오차가 들어간다.

$$
\mathcal L_{\mathrm{cls}}^r
=\frac{1}{|G|}\sum_{i\in G}
\mathbb I\bigl(\phi(c_i^s)\ge \mathcal T\bigr)\,
\mathcal L_{\mathrm{mse}}(c_i^r,c_i^s).
\tag{7}
$$

$$
\mathcal L_{\mathrm{reg}}^r
=\mathcal L_{\mathrm{reg}}^{3D}(b^r,b^s).
\tag{8}
$$

$$
\mathcal L_{\mathrm{rsp}}
=\lambda_1\mathcal L_{\mathrm{cls}}^r
+\lambda_2\mathcal L_{\mathrm{reg}}^r.
\tag{9}
$$

식 (7)에서 시그모이드 값은 지시 함수가 위치를 고르는 데 쓰이고, 평균제곱오차(MSE)는 시그모이드 적용 전의 두 분류 출력으로 계산한다. 임곗값에 미달한 위치의 기여분은 분자에서 0이 되고, 분모는 전체 추정 전경 위치의 개수 $|G|$로 유지된다. 식 (8)은 3D 회귀 손실로 교사와 학생의 상자 출력을 맞춘다. 식 (9)에서 분류 항과 회귀 항의 계수는 각각 $\lambda_1=15$, $\lambda_2=0.2$다.

## NAPC의 잡음 비율과 전체 학습 손실

잡음 인식 예측 보정(Noise-Aware Prediction Correction, NAPC)은 합성 강우 데이터의 비 잡음 레이블을 사용한다. 학생의 예측 상자 $\mathcal B_i$ 안의 점 $\mathcal K$개를 잡음점 $\hat{\mathcal K}$개와 비잡음점 $\tilde{\mathcal K}$개로 나누어 센다. $\hat{\mathcal K}+\tilde{\mathcal K}=\mathcal K$이며, $\epsilon=10^{-6}$은 비잡음점이 없을 때 분모가 0이 되는 것을 막는다. $\mathcal B$는 예측 상자 집합이고 $\mathcal C_i$는 상자 $i$의 예측 신뢰도다.

$$
\mathcal R_i=\frac{\hat{\mathcal K}}{\tilde{\mathcal K}+\epsilon}
\tag{10}
$$

$$
\mathcal L_{\mathrm{napc}}
=\frac{1}{|\mathcal B|}\sum_{i\in\mathcal B}\tanh(\mathcal R_i)\,\mathcal C_i.
\tag{11}
$$

식 (10)의 분모는 비잡음점 개수를 기준으로 하므로 $\mathcal R_i$는 1보다 커질 수 있다. 식 (11)의 $\tanh$는 신뢰도에 곱하는 가중치를 0 이상 1 미만으로 제한한다. 신뢰도가 같으면 비잡음점 대비 잡음점이 많은 상자가 손실에 더 크게 기여한다. 잡음점이 없는 상자의 기여는 0이다.

SRKD는 사전 학습한 맑은 교사의 파라미터를 고정하고, 학생의 기본 분류·회귀 손실에 AWID, PRD, NAPC의 세 손실을 더해 학생을 학습한다. 실험의 가중치는 $(\eta_1,\eta_2,\eta_3)=(2.0,0.5,2.0)$이다.

$$
\mathcal L
=\mathcal L_{\mathrm{cls}}+\mathcal L_{\mathrm{reg}}
+\eta_1\mathcal L_{\mathrm{ins}}
+\eta_2\mathcal L_{\mathrm{rsp}}
+\eta_3\mathcal L_{\mathrm{napc}}.
\tag{12}
$$

## Waymo 강우 평가에서 더 크게 오른 보행자 L2 성능

세 검출기는 모두 WOD-P 훈련셋의 단일 프레임과 LiDAR 리턴 두 개를 사용해 학습했다. 강우 평가는 Waymo의 Domain Adaptation 부분집합(WOD-DA)에서 선별한 약 3천 프레임으로 진행했다. 이 평가의 라벨 범위는 차량과 보행자다. 맑은 날 평가는 맑은 장면이 대부분인 WOD-P 검증셋을 그대로 사용했다. L1과 L2는 WOD의 난이도 구분이다. 아래 표의 점수 쌍은 클래스별 AP의 평균인 mAP와 방향(heading)을 반영한 mAPH 순서이고, 단위는 %다.

원문 표 2와 표 6에서 WOD-P 훈련 데이터 100%를 사용한 모델의 WOD-DA 강우 평가 결과 중 전체 L2 점수를 모았다.

| 검출기 | 기준 mAP / mAPH | DRET 증강 mAP / mAPH | DRET 증강 + SRKD mAP / mAPH |
|---|---:|---:|---:|
| Voxel-RCNN | 55.8 / 53.7 | 56.6 / 54.7 | 60.1 / 57.3 |
| PV-RCNN++ | 56.8 / 54.5 | 57.8 / 55.4 | 59.8 / 57.6 |
| DSVT | 60.4 / 57.9 | 61.0 / 58.7 | 63.6 / 61.1 |

기준 모델 대비 전체 L2 mAP 상승 폭은 DRET 증강에서 0.6–1.0%p, SRKD까지 적용했을 때 3.0–4.3%p였다. 결합 설정에서는 세 검출기 모두 차량보다 보행자 L2 mAP의 상승 폭이 컸다. Voxel-RCNN의 보행자 L2 mAP는 45.1%에서 51.6%로 6.5%p 올랐다.

원문 표 3의 WOD-P 검증 결과에서도 DRET 증강과 SRKD를 결합하자 세 검출기의 전체 L1·L2 mAP와 mAPH가 소폭 상승했다. 전체 L2 mAP 상승 폭은 0.3–0.6%p였다. 클래스별로는 DSVT의 자전거 L1 mAP/mAPH가 76.9%/75.8%에서 76.8%/75.7%로 소폭 하락했다.

| 검출기 | 기준 전체 L1 | 결합 전체 L1 | 기준 전체 L2 | 결합 전체 L2 |
|---|---:|---:|---:|---:|
| Voxel-RCNN | 77.3 / 74.9 | 77.6 / 75.2 | 70.6 / 68.4 | 71.0 / 68.6 |
| PV-RCNN++ | 77.6 / 75.0 | 78.1 / 75.6 | 70.8 / 68.6 | 71.4 / 69.0 |
| DSVT | 79.5 / 76.9 | 79.6 / 77.1 | 73.4 / 70.9 | 73.7 / 71.2 |

## 강우 증강 방식과 SRKD 구성 요소의 비교

원문 표 4의 강우 증강 비교에서는 SPRAY-Aug가 전체 L1 mAP에서 근소하게 앞섰고 DRET-Aug가 전체 L2 mAP에서 가장 높았다. 원문 표 4와 표 5는 WOD-P 훈련 데이터 100%를 사용한 WOD-DA 평가다.

| 강우 증강 설정 | 전체 L1 mAP / mAPH (%) | 전체 L2 mAP / mAPH (%) |
|---|---:|---:|
| 기준 모델 | 65.3 / 62.6 | 55.8 / 53.7 |
| LISA-Aug | 65.5 / 63.2 | 56.1 / 54.3 |
| SPRAY-Aug | 66.0 / 63.0 | 56.0 / 53.9 |
| DRET-Aug | 65.9 / 63.4 | 56.6 / 54.7 |

원문 표 5의 강우 대응 방법 비교에서 SRKD 행의 전체 L2 mAP는 잡음 제거보다 4.0%p, 의미적 점 생성(Semantic Point Generation, SPG)보다 2.1%p 높았다.

| 강우 검출 설정 | 전체 L1 mAP / mAPH (%) | 전체 L2 mAP / mAPH (%) |
|---|---:|---:|
| 기준 모델 | 65.3 / 62.6 | 55.8 / 53.7 |
| De-Noising | 66.9 / 64.1 | 56.1 / 55.4 |
| SPG | 67.5 / 64.7 | 58.0 / 55.9 |
| SRKD | 69.5 / 66.2 | 60.1 / 57.3 |

원문 표 7의 구성 요소 비교에서는 WOD-P 훈련 데이터의 20%로 DRET 증강을 적용한 Voxel-RCNN을 썼다. AWID, PRD, NAPC를 차례로 추가했을 때 전체 L1 mAP는 직전 설정보다 각각 2.0%p, 0.9%p, 0.7%p 올랐다.

| 적용한 SRKD 구성 요소 | 전체 L1 mAP / mAPH (%) |
|---|---:|
| 적용 없음 | 63.3 / 60.7 |
| AWID | 65.3 / 62.7 |
| AWID + PRD | 66.2 / 63.7 |
| AWID + PRD + NAPC | 66.9 / 64.2 |

원문 표 8에서 두 유사도를 결합한 AWID의 전체 L1 mAP는 모든 객체에 같은 가중치를 준 경우보다 2.5%p 높았다. 표 8을 설명하는 문단은 두 기호를 식 (3)–(4)의 정의와 반대로 붙인다. 단일 가중치 행은 표에 인쇄된 기호로 표시했다.

| Voxel-RCNN + AWID의 가중치 | 전체 L1 mAP / mAPH (%) |
|---|---:|
| 미가중 | 62.8 / 60.2 |
| $\hat S$만 | 64.0 / 61.4 |
| $\tilde S$만 | 64.8 / 62.3 |
| $\hat S$와 $\tilde S$ | 65.3 / 62.7 |

DRET에는 입자 집합을 미리 생성하는 별도 전처리가 필요하다. 저자들은 SRKD에서 형상 유사도 계산을 학습 시간이 늘어나는 주된 원인으로 지목했고, 추론 효율은 유지됐다고 보고했다.
