---
title: "Metric Flow Matching for Smooth Interpolations on the Data Manifold"
seo_title: "Metric Flow Matching 논문 리뷰: 데이터 다양체를 따르는 보간"
date: 2026-11-26 15:54:08 +0900
permalink: /posts/metric-flow-matching-for-smooth-interpolations-o/
categories:
  - AI
  - Paper Review
tags: [paper-review, flow-matching, riemannian-geometry, optimal-transport, trajectory-inference]
description: "Metric Flow Matching은 데이터에서 구성한 리만 계량으로 근사 측지선 보간기를 학습한 뒤 그 위치와 속도로 벡터장을 회귀한다. 계량과 끝점 결합의 역할을 합성 데이터, 이미지 변환, 단일세포 분포 복원 실험으로 살펴본다."
related: [flow-matching, rectified-flow]
paper:
  authors: "Kacper Kapuśniak, Peter Potaptchik, Teodora Reu, Leo Zhang, Alexander Tong, Michael Bronstein, Avishek Joey Bose, Francesco Di Giovanni"
  venue: "NeurIPS 2024"
  presentation: "Poster"
  institutions: ["University of Oxford", "Mila", "Université de Montréal", "AITHYRA"]
  notable_authors: ["Michael M. Bronstein"]
  code: "https://github.com/kksniak/metric-flow-matching"
---

## 휘어진 데이터 다양체를 벗어나는 직선 보간

시점별 표본만 관측하면 같은 시작 분포와 끝 분포를 잇는 여러 경로가 가능하다. 조건부 플로 매칭(conditional flow matching, CFM)에서 흔히 쓰는 직선 보간은 두 끝점을 잇는 가장 단순한 경로다. 데이터가 휘어진 표면을 따라 분포하면 그 선분의 중간은 표면 밖으로 나갈 수 있다. Metric Flow Matching(MFM)은 표본에서 만든 리만 계량(Riemannian metric)으로 경로의 운동 에너지를 측정한다. 이 에너지를 줄이는 보간기를 먼저 학습한 뒤, 그 보간기의 위치와 속도로 벡터장의 회귀 목표를 구성한다.

시간을 $t\in[0,1]$로 두고, $\mathbb R^d$의 시작 분포 $p_0$과 끝 분포 $p_1$을 주변분포로 갖는 결합분포(coupling)를 $q$라 하자. $q$에서 뽑은 $(x_0,x_1)$마다 보간 위치 $x_t\in\mathbb R^d$와 그 시간 미분 $\dot x_t$를 계산한다. 식 (1)의 CFM은 해당 위치에서 벡터장 $v_{t,\theta}$가 보간 속도를 예측하도록 학습한다.

$$
\mathcal L_{\mathrm{CFM}}(\theta)
=
\mathbb E_{t,(x_0,x_1)\sim q}
\left[\|v_{t,\theta}(x_t)-\dot x_t\|^2\right].
$$

조건부 확률 경로를 $q$에 대해 섞으면 주변분포 경로 $p_t$를 얻는다. 각 조건부 분포가 $x_t$ 주변에 집중된다는 디랙 근사 아래에서는 끝점 쌍과 보간 규칙이 중간 시점의 질량이 놓일 위치를 함께 정한다. 직선 보간 $x_t=(1-t)x_0+tx_1$을 쓰면 그 질량은 두 표본을 잇는 선분을 따라 움직인다. 식 (3)이 가정하듯 실제 동역학의 분포가 저차원 다양체(manifold)에 놓인다면, 두 끝점을 모두 다양체에서 골라도 직선 보간의 중간 분포는 실제 분포가 놓이는 영역을 벗어날 수 있다.

## 표본 근방의 우회 경로가 계량에서 더 짧아지는 조건

MFM은 표본 집합 $\mathcal D$로부터 주변공간(ambient space) $\mathbb R^d$의 각 위치에 매끄러운 대칭 양의 정부호 행렬 $G(x;\mathcal D)\in\mathbb R^{d\times d}$를 정의한다. 이 행렬이 정하는 계량 $g$에서 속도 $u$의 제곱 노름은 $\|u\|_{g(x)}^2=u^\top G(x;\mathcal D)u$다. 식 (2)에서 두 끝점을 잇는 최단 측지선(geodesic)은 다음 길이를 최소화한다.

$$
\operatorname{Len}_g(\gamma)
=
\int_0^1
\sqrt{\dot\gamma_t^\top G(\gamma_t;\mathcal D)\dot\gamma_t}\,dt.
$$

같은 유클리드 속도라도 위치와 방향에 따라 리만 길이에 기여하는 양이 달라진다. 부록 정리 B.1은 이러한 차이로 최단 경로가 표본 근방에 머무는 조건을 제시한다. $B_r(\mathcal D)$는 닫힌 표본 집합 $\mathcal D$까지의 유클리드 거리가 $r$ 이하인 영역이다. 정리는 결합 $q$에서 뽑는 각 끝점 쌍에 대해 $B_\delta(\mathcal D)$에 머물면서 유클리드 길이가 $\Gamma$ 이하인 경로가 있다고 가정한다. $\kappa>0$, $\rho>\delta>0$에 대해 $B_\rho(\mathcal D)$ 바깥에서 모든 $u$에 대해 $u^\top G(x;\mathcal D)u\ge\kappa\|u\|^2$이고, $B_\delta(\mathcal D)$ 안에서 $\|G(x;\mathcal D)\|\le\kappa(\rho/\Gamma)^2$이면 최단 측지선은 $B_{2\rho}(\mathcal D)$에 머문다.

경로가 $B_{2\rho}(\mathcal D)$를 벗어나는 지점까지 간다고 하자. 그 지점에 도달하기 전 $B_\rho(\mathcal D)$의 경계를 마지막으로 지난 곳과의 유클리드 거리는 삼각부등식에 따라 $\rho$보다 크다. 바깥 구간에서는 이차형식에 제곱근을 취해 속도 노름의 하한 $\sqrt{\kappa}\|\dot\gamma_t\|$를 얻는다. 따라서 이 구간만으로 리만 길이가 $\sqrt{\kappa}\rho$를 넘는다. $B_\delta(\mathcal D)$ 안의 대체 경로는 유클리드 속도에 붙는 배율이 최대 $\sqrt{\kappa}\rho/\Gamma$이고 유클리드 길이가 최대 $\Gamma$이므로, 리만 길이는 $\sqrt{\kappa}\rho$ 이하다. 이 비교로 얻는 거리 경계는 정리의 가정을 만족하는 끝점 쌍의 정확한 최단 경로에 적용된다.

이 절에 쓰인 식의 유도는 [측지선과 지수사상, 리만 계량](/posts/math-riemannian/)에서 다룬다.

## 끝점 제약을 만족하는 보간기와 벡터장 회귀

일반적인 데이터 계량에서 측지선을 직접 계산하려면 2차 비선형 오일러–라그랑주 방정식을 풀어야 한다. MFM은 신경망 $\varphi_{t,\eta}(x_0,x_1)\in\mathbb R^d$로 직선 경로를 보정한다. 식 (4)의 계수 $t(1-t)$는 양 끝에서 0이 되므로 학습 중에도 경로가 지정된 끝점을 지난다.

$$
x_{t,\eta}=(1-t)x_0+tx_1+t(1-t)\varphi_{t,\eta}(x_0,x_1).
$$

끝점을 고정하고 식 (4)를 시간으로 미분하면 알고리즘 1의 속도식을 얻는다.

$$
\dot x_{t,\eta}
=
x_1-x_0
+
t(1-t)\partial_t\varphi_{t,\eta}(x_0,x_1)
+
(1-2t)\varphi_{t,\eta}(x_0,x_1).
$$

첫 항은 직선 경로의 속도다. 두 번째 항은 보정망 출력의 시간 변화에서, 세 번째 항은 보정 계수의 시간 변화에서 나온다. $t=0$에서 위치 보정이 0이어도 속도에는 세 번째 항의 $\varphi_{0,\eta}(x_0,x_1)$가 남을 수 있다.

식 (5)의 운동 에너지는 계량 속도의 제곱을 시간에 대해 평균한다. 계량 속도를 $s_t=\|\dot\gamma_t\|_{g(\gamma_t)}$라 두면 단위 시간 구간에서 $\bar s=\int_0^1 s_t\,dt$는 경로의 길이다. 에너지와 길이 제곱의 차이는 $\int_0^1s_t^2\,dt-\bar s^2=\int_0^1(s_t-\bar s)^2\,dt$다. 따라서 최단 경로를 일정한 계량 속도로 매개화하면 길이 제곱에 해당하는 에너지 하한에 도달한다. MFM은 식 (4)로 표현할 수 있는 경로를 대상으로 모든 끝점 쌍에 같은 $\eta$를 사용해 식 (6)을 최소화한다.

$$
\mathcal L_g(\eta)
=
\mathbb E_{(x_0,x_1)\sim q,\,t}
\left[\dot x_{t,\eta}^{\top}G(x_{t,\eta};\mathcal D)\dot x_{t,\eta}\right].
$$

두 학습 단계 모두 끝점 쌍은 $q$에서, 시간은 $\mathcal U(0,1)$에서 뽑는다. 알고리즘 1은 현재 위치에서 $G$를 평가하고 식 (6)의 기울기로 $\eta$를 갱신한다. 계량의 파라미터를 고정해도 보간 위치가 바뀌면 그 위치에서 적용되는 $G$가 달라지므로, 기울기에는 위치와 속도의 변화가 함께 들어간다. 알고리즘 2는 식 (6)에서 학습한 $\eta^*$를 고정하고, 같은 방식으로 계산한 위치와 목표 속도를 사용해 식 (7)의 $\theta$를 갱신한다.

$$
\mathcal L_{\mathrm{MFM}}(\theta)
=
\mathbb E_{t,(x_0,x_1)\sim q}
\left[
\|v_{t,\theta}(x_{t,\eta^*})-\dot x_{t,\eta^*}\|_{g(x_{t,\eta^*})}^2
\right].
$$

부록 B.1은 계량을 도입해도 같은 결합에서 표본을 뽑을 수 있는 이유를 밀도로 설명한다. $J(x)=\sqrt{\det G(x;\mathcal D)}$라 두면 리만 부피요소는 $d\mathrm{vol}=J(x)\,dx$다. 르베그 밀도 $p$를 갖는 동일한 확률측도의 리만 부피에 대한 밀도는 $\hat p=p/J$다. 결합밀도에서도 $\hat q$의 분모에 있는 $J(x_0)J(x_1)$와 곱공간의 부피 인자가 소거된다. 같은 부록은 고차원에서 벡터장 회귀를 안정화하기 위해 $G^{-1/2}$를 쓰는 정규화를 설명한다. 고정된 위치에서 잔차를 $r$이라 두면, 정규화된 잔차의 리만 제곱 노름은 $\|G^{-1/2}r\|_g^2=r^\top r$이다.

같은 데이터 계량에 리만 플로 매칭(Riemannian Flow Matching, RFM)을 적용하는 식 (8)의 비교에서는 회귀에 정확한 측지선 $\gamma_t^*$와 그 속도 $\dot\gamma_t^*$가 들어간다. MFM에서는 샘플링한 시점의 보간기 값과 시간 미분으로 회귀 입력과 목표를 계산한다. 추론에서는 시작 분포의 표본을 학습된 벡터장에 따라 적분해 원하는 시점의 분포를 얻는다. 부록 B.1은 작은 스텝의 주변공간 오일러 갱신을 리만 지수 사상(exponential map)의 1차 근사로 설명한다.

## LAND의 표본 커널과 RBF의 군집 중심

대각 계량에서는 각 대각 원소가 해당 좌표의 속도 비용을 정한다. LAND는 표본 집합 $\mathcal D=\{x_i\}_{i=1}^N$ 전체를 사용한다. $\alpha$를 좌표 인덱스, $\sigma>0$을 커널 폭으로 두면 식 (9)는 다음과 같다.

$$
h_\alpha(x)
=
\sum_{i=1}^{N}(x_i^\alpha-x^\alpha)^2
\exp\!\left(-\frac{\|x-x_i\|^2}{2\sigma^2}\right),
\qquad 1\le\alpha\le d.
$$

LAND의 $\alpha$번째 대각 원소는 $1/(h_\alpha(x)+\varepsilon)$이며 $\varepsilon>0$이다. 지수항은 전체 좌표에서의 거리에 따라 각 표본의 영향 범위를 정하고, 제곱차는 해당 축에서의 기여를 정한다. 모든 표본에서 멀어져 $h_\alpha(x)$가 작아지면 그 축의 속도 비용은 $1/\varepsilon$에 가까워진다. $x$와 일치하는 표본은 제곱차가 0이므로, 그 위치의 비용은 나머지 표본의 기여와 $\varepsilon$가 정한다.

방사 기저 함수(radial basis function, RBF) 계량의 $\tilde h_\alpha(x)$는 식 (10)에서 $K$개 군집 중심까지의 제곱거리에 따라 감쇠하는 지수 기저들을 양의 가중치로 합산해 얻는다. 부록 C에서는 k-means로 중심을 찾고, 학습 표본에서 $\tilde h_\alpha(x_i)$가 1에 가까워지도록 제곱오차로 가중치를 맞춘다. 이 목표는 관측 영역에 비슷한 비용을 부여하기 위한 것이다. LAND는 평가 위치마다 $N$개 표본을 합산하며 커널 폭 $\sigma$를 정해야 한다. RBF는 계량 사전 학습을 거쳐 평가에 $K$개 중심을 사용한다. 저자들은 고차원에서 LAND의 커널 폭을 고르기 어렵다는 점을 RBF를 채택한 이유로 든다.

RBF의 대각 원소 $1/(\tilde h_\alpha(x)+\varepsilon)$를 식 (6)에 대입하면 식 (11)을 얻는다.

$$
\mathcal L_{g_{\mathrm{RBF}}}(\eta)
=
\mathbb E_{t,(x_0,x_1)\sim q}
\left[
\sum_{\alpha=1}^{d}
\frac{(\dot x_{t,\eta})_\alpha^2}{\tilde h_\alpha(x_{t,\eta})+\varepsilon}
\right].
$$

분자는 좌표별 속도의 제곱이고, 분모는 그 속도에 부과하는 비용을 위치에 따라 바꾼다. 군집 중심에서 멀어 $\tilde h_\alpha$가 작아지는 곳에서는 같은 속도 성분의 비용이 커진다. 부록 C는 LAND가 일부 밀집 구역에 지나치게 낮은 비용을 부여하면 서로 다른 끝점의 경로가 그곳으로 모일 수 있다고 지적한다. 저자들이 LAND를 사용한 저차원 실험에서는 이 문제가 관찰되지 않았다.

$G=I$이면 식 (6)은 Shaul et al.이 다룬 유클리드 운동 에너지로 돌아간다. 식 (14)와 부록 C.1의 분해는 $G=I+(G-I)$로 두어 유클리드 운동 에너지에 $\dot x_{t,\eta}^\top(G(x_{t,\eta};\mathcal D)-I)\dot x_{t,\eta}$를 더하는 형태다. 논문이 비교하는 일반화 슈뢰딩거 브리지 매칭(Generalized Schrödinger Bridge Matching, GSBM)의 CFM 적용 형태에서는 위치 퍼텐셜 $V_t(x_t)$를 사용한다. MFM의 계량 보정항은 위치와 속도에 함께 의존하므로 $\eta$를 갱신하면 보정항에 들어가는 두 값도 달라진다.

## 유클리드 OT가 정한 끝점과 데이터 계량이 정한 경로

OT-MFM은 결합 $q$에 최적수송(optimal transport, OT)을 사용한다. $\Pi(p_0,p_1)$를 주변분포가 $p_0,p_1$인 결합의 집합이라 하면, 논문이 식 (12)에서 채택한 2-Wasserstein 수송 계획은 다음과 같다.

$$
\pi^*
=
\arg\min_{\pi\in\Pi(p_0,p_1)}
\int_{\mathbb R^d\times\mathbb R^d}\|x-y\|^2\,d\pi(x,y).
$$

저자들은 결합을 구하는 추가 계산을 줄이고, 유클리드 비용으로 짝지은 끝점에서도 학습 보간의 효과를 살피기 위해 이 비용을 선택했다. 식 (13)은 식 (7)의 결합을 $\pi^*$로, 계량을 RBF로 정한 경우다. LAND에도 같은 구성이 적용된다. I-MFM은 독립 결합 $q=p_0\otimes p_1$에서 끝점 쌍을 뽑아 학습 보간을 적용한다.

Arch는 반지름에 잡음을 더한 반원에 표본을 배치하고, 정확한 중간 OT 보간에서 참조 분포를 구성한 합성 실험이다. 원문 표 1은 $t=1/2$의 복원 분포와 참조 분포 사이의 Earth Mover’s Distance(EMD)를 비교한다. 값은 독립 실행 5회의 평균 ± 표준편차다.

| 방법 | Arch $t=1/2$ EMD ↓ |
|---|---:|
| I-CFM | 0.6120 ± 0.014 |
| OT-CFM | 0.6081 ± 0.023 |
| I-MFM-LAND | 0.1210 ± 0.020 |
| OT-MFM-LAND | **0.0813 ± 0.009** |

Arch에서는 직선 CFM의 결합을 독립에서 OT로 바꿨을 때 평균 EMD 차이가 작았다. 독립 결합을 유지하고 LAND 보간을 학습한 I-MFM-LAND에서는 평균 EMD가 낮아졌으며, OT와 LAND 보간을 함께 사용한 모델의 평균이 가장 낮았다.

Sphere 실험은 잡음 없이 단위 구면에 표본을 놓았다. 원문 표 7과 8은 $t=1/2$에서 복원된 경로가 구면에 얼마나 가까운지와 중간 분포가 참조 분포에 얼마나 가까운지를 각각 측정한다. 두 지표 모두 독립 실행 5회의 평균 ± 표준편차다.

| 방법 | 경로 중점에서 구면까지의 평균 거리 ↓ | 중간 분포 EMD ↓ |
|---|---:|---:|
| OT-CFM | 0.519 ± 0.002 | 0.525 ± 0.003 |
| OT-MFM-LAND | **0.085 ± 0.005** | **0.340 ± 0.074** |

OT-MFM-LAND는 두 지표에서 모두 평균이 낮았다. Mt. Rainier LiDAR 실험은 산 표면의 점군 위에서 직선 경로와 LAND 계량으로 학습한 경로를 정성적으로 비교했다.

![Arch, Sphere, Mt. Rainier LiDAR에서 OT-CFM과 OT-MFM-LAND의 경로 비교](/assets/img/posts/metric-flow-matching-for-smooth-interpolations-o/figure2.jpg){: w="700" }
_그림 2. 위에서부터 Arch, Sphere, LiDAR의 보간 경로다. 가운데 행의 왼쪽 열에서는 직선 경로가 구 내부를 가로지르고, 오른쪽 열에서는 보간 경로가 구면 근방으로 굽는다._

## AFHQ 잠재공간에서 RBF 이탈 비용을 높이는 방법

AFHQ 실험은 학습에 대응 이미지 쌍을 제공하지 않고 개 이미지를 고양이 이미지로 변환한다. 저자들은 $128\times128$로 전처리한 이미지를 사전 학습된 Stable Diffusion v1 변분 오토인코더(variational autoencoder, VAE)로 인코딩하고, 그 잠재공간에서 보간과 벡터장 회귀를 학습했다. RBF 사전 학습의 k-means 군집화는 원래 주변공간에서 수행했다.

이 실험의 보간기 학습에서는 식 (11)의 분모에 있는 $\tilde h_\alpha(x)$를 $\tilde h_\alpha(x)^8$로 바꿨다. $0<\tilde h_\alpha(x)<1$인 위치에서는 8제곱한 값이 더 작다. 같은 $\varepsilon$를 더해도 분모가 줄어들므로 해당 위치를 같은 속도로 지나는 비용이 커진다.

원문 표 2의 FID(Fréchet Inception Distance)는 생성 이미지 집합을 고양이 검증 집합과 비교한다. LPIPS(Learned Perceptual Image Patch Similarity)는 생성된 고양이 이미지와 이에 대응하는 입력 개 이미지 사이의 지각적 거리를 측정한다. 보고된 OT-MFM-RBF 구성에서는 두 지표가 함께 낮아졌다.

| 방법 | 고양이 검증 세트 대비 FID ↓ | 원본 개와 생성 고양이 사이 LPIPS ↓ |
|---|---:|---:|
| OT-CFM | 41.42 | 0.512 |
| OT-MFM-RBF | **37.87** | **0.502** |

## 제외한 단일세포 시점의 집단 분포 복원

단일세포 RNA 시퀀싱(scRNA-seq) 실험에서는 시점별로 짝이 없는 세포 집단 표본을 사용한다. 각 실행에서 중간 시점 하나를 학습과 검증 양쪽에서 제외하고, 남은 시점 중 서로 이웃한 주변분포 쌍마다 보간을 학습한다. 보간망과 벡터장의 파라미터는 구간 사이에 공유한다. 평가는 가린 시점까지 벡터장을 적분해 얻은 세포 집단 분포와 그 시점의 관측 분포 사이의 Wasserstein-1 거리로 한다.

식 (20)의 보간 계수는 두 관측 시점 사이의 간격을 반영한다. $t_i\le t\le t_{i+1}$이고 $\Delta_i=t_{i+1}-t_i>0$일 때, $a=(t_{i+1}-t)/\Delta_i$, $b=(t-t_i)/\Delta_i$로 두면 선형항은 $a x_{t_i}+b x_{t_{i+1}}$이다. 보정 계수 $1-a^2-b^2$는 $a+b=1$이므로 $2ab$와 같고, 구간 양 끝에서 0이다. 실제 시간 $t$로 미분하면 선형항의 속도는 $(x_{t_{i+1}}-x_{t_i})/\Delta_i$이고 보정 계수의 미분은 $2(a-b)/\Delta_i$다. 같은 보간망을 공유해도 구간 길이가 달라지면 속도 목표에 그 차이가 반영된다.

원문 표 3, 4, 6의 주요 비교를 모았다. 주성분 분석(principal component analysis, PCA) 5차원에서는 LAND를, 50·100차원에서는 RBF를 사용했다. 값은 제외한 주변분포에 대한 Wasserstein-1 거리의 평균 ± 표준편차다. 저자들은 5회 실행을 집계했으며, 표준편차 계산에 시드와 제외 시점을 함께 반영했다고 설명한다.

| PCA 차원·데이터 | OT-CFM ↓ | OT-MFM ↓ | 기타 비교군 중 최저 평균 ↓ |
|---|---:|---:|---|
| 5 · Cite | 0.882 ± 0.058 | **0.724 ± 0.070** | WLF-UOT 0.733 ± 0.063 |
| 5 · EB | 0.790 ± 0.068 | **0.713 ± 0.039** | WLF-UOT 0.738 ± 0.014 |
| 5 · Multi | 0.937 ± 0.054 | **0.890 ± 0.123** | WLF-UOT 0.911 ± 0.147 |
| 50 · Cite | 38.756 ± 0.398 | **36.394 ± 1.886** | WLF-UOT 37.007 ± 1.200 |
| 50 · Multi | 47.576 ± 6.622 | 45.16 ± 4.96 | **SF²M-Geo 44.795 ± 1.911** |
| 100 · Cite | 45.393 ± 0.416 | **41.784 ± 1.020** | WLF-UOT 43.731 ± 1.375 |
| 100 · Multi | 54.814 ± 5.858 | **50.906 ± 4.627** | SF²M-Geo 52.203 ± 1.957 |

OT-MFM은 표의 모든 조건에서 OT-CFM보다 평균 거리가 낮았다. Multi 50차원에서는 결합을 구할 때 측지 비용을 사용하는 SF²M-Geo가 더 낮은 평균을 기록했다. 부록 E에 따르면 이 비교군의 해당 수치는 기존 보고값이다. Cite 100차원에서 독립 결합을 사용한 I-MFM-RBF의 $45.987\pm4.014$는 같은 독립 결합을 쓰는 I-CFM의 $48.276\pm3.281$보다 낮았다. 같은 조건에서 OT-CFM의 평균은 I-MFM-RBF보다 낮았으며, 가장 낮은 평균은 OT 결합에서 보간기를 학습한 OT-MFM-RBF가 기록했다.

## 보간기 학습과 추론 적분에 드는 비용

MFM은 훈련용 경로마다 측지선 방정식을 적분하는 계산을 보간기 학습으로 대체한다. RBF를 사용하면 계량 사전 학습이 추가된다. 부록 D에 따르면 LiDAR와 5차원 단일세포 실험은 단일 CPU에서 한 실행에 10분 미만이 걸렸고, 고차원 단일세포 실험은 대체로 1시간 미만이었다. AFHQ 학습 시간은 A100에서 12시간, V100에서 하루였다. 합성·LiDAR·단일세포 실험의 추론에는 100스텝 오일러 적분을 사용했다. AFHQ의 최종 시점 추론에는 적응형 스텝 크기의 Tsit5를 사용했으며, 부록 D.2에 기록된 스텝 수는 100이다.

식 (4)의 보간은 데이터가 유클리드 공간에 임베딩되어 있다는 전제에서 정의된다. 주변공간 자체가 비유클리드인 경우의 보간과 과업별 제약을 반영하는 계량 설계는 저자들이 제시한 후속 과제다. OT-MFM에는 대규모 고차원 데이터에서 끝점 결합을 구하는 비용도 따른다.
