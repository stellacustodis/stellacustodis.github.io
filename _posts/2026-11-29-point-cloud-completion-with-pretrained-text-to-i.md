---
title: "Point-Cloud Completion with Pretrained Text-to-image Diffusion Models"
seo_title: "SDS-Complete 논문 리뷰: 이미지 확산 모델로 부분 점군 완성하기"
date: 2026-11-29 19:11:04 +0900
permalink: /posts/point-cloud-completion-with-pretrained-text-to-i/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, 3d-reconstruction, diffusion, score-distillation]
description: "SDS-Complete는 센서 관측을 제약으로 삼고, 사전 학습된 이미지 확산 모델로 부분 점군의 가려진 표면을 복원한다. 신경 부호 거리 함수, 센서 손실, 시점 샘플링의 역할을 Redwood와 Semantic KITTI 실험에서 살펴본다."
related: [compc-completing-a-3d-point-cloud-with-2d-diffus, genpc-zero-shot-point-cloud-completion-via-3d-ge]
paper:
  authors: "Yoni Kasten, Ohad Rahamim, Gal Chechik"
  venue: "NeurIPS 2023"
  presentation: "Poster"
  institutions: ["NVIDIA", "Bar-Ilan University"]
  url: "https://sds-complete.github.io/"
---

## 정렬된 CAD 점군에서 실제 센서 점군으로

SDS-Complete는 단일 객체의 부분 점군(point cloud)과 텍스트 설명을 받아 연속적인 3D 표면을 복원한다. 점군 완성 모델은 보통 완전한 CAD 형상에서 부분 점군을 합성하고, 이를 완전한 형상으로 변환하도록 학습한다. PoinTr와 ShapeFormer는 여러 범주를 한 모델로 다룬다. 실제 센서 스캔에서는 물체의 형상과 가림, 점을 수집하는 방식, 입력의 정렬 상태가 합성 학습 데이터와 다르다. 학습에 포함되지 않은 범주에서는 성능이 더 떨어질 수 있다.

DreamFusion은 여러 시점에서 텍스트와 일치하는 이미지가 렌더링되도록 3D 표현을 최적화한다. SDS-Complete는 이 발상을 센서가 이미 물체의 일부 형상과 자세를 정한 문제에 적용한다. 가령 의자의 뒷면부터 렌더링해 텍스트 조건을 주면 의자다운 모양이 나오더라도 관측된 앞면과 맞물리지 않을 수 있다. SDS-Complete는 점과 센서 광선으로 관측된 형상을 제한하면서, 원래 센서 시점에서 시작해 가려진 쪽으로 렌더링 범위를 넓힌다. 사전 학습된 텍스트-이미지 확산 모델은 고정한 채 물체마다 표면을 새로 최적화한다.

## 영수준집합에 관측점을 놓고 광선으로 표면을 제한한다

입력은 원래 스캔에서 단일 객체로 분할한 점 집합 $P=\{\mathbf p_1,\ldots,\mathbf p_N\}\subset\mathbb R^3$와 텍스트 설명의 임베딩 $y$다. 각 점은 센서 위치를 기준으로 측정된다. 신경 부호 거리 함수(signed distance function, SDF) $f_\theta\colon\mathbb R^3\to\mathbb R$는 위치마다 표면까지의 부호 있는 거리를 나타내고, 색상 함수 $c_\varphi\colon\mathbb R^3\to\mathbb R^3$는 위치마다 RGB를 반환한다. 부록 식 (10)의 부호 규약에서 내부는 음수, 외부는 양수이며, 식 (11)의 영수준집합 $\{\mathbf x:f_\theta(\mathbf x)=0\}$이 출력 표면이다.

![점군과 텍스트에서 신경 표면을 최적화하는 SDS-Complete의 구성](/assets/img/posts/point-cloud-completion-with-pretrained-text-to-i/figure2.png){: w="700" }
_그림 2. 센서 손실은 입력 점군과 원래 센서의 관측을 사용하고, 텍스트 조건은 여러 시점에서 렌더링한 이미지에 적용한다._

관측점 일치 손실은 각 관측점에서 SDF의 절댓값을 줄여 표면이 그 점을 지나도록 유도한다.

$$
\mathcal L_p=\frac{1}{N}\sum_{i=1}^{N}|f_\theta(\mathbf p_i)|.
\tag{1}
$$

식 (1)은 $f_\theta$의 부호를 뒤집어도 값이 같다. 관측점을 통과한다는 조건만으로는 표면의 어느 쪽이 내부인지 구별하기 어렵고, 관측점이 없는 광선에도 복원 형상이 나타날 수 있다. 마스크와 거리 손실은 원래 센서 광선을 사용해 표면이 센서에서 어떻게 보이는지 제한한다.

마스크 손실에서 $M_i\in\{0,1\}$는 센서 광선 $i$가 객체 점군 $P$에 점을 남겼는지를 나타내고, $\widetilde M_i\in[0,1]$는 같은 광선의 렌더링 불투명도(opacity)다. 식 (2)는 점을 남긴 광선에서는 불투명도를 높이고 나머지 광선에서는 낮춰, 센서 시점에서의 객체 실루엣을 제한한다.

$$
\mathcal L_m=\frac{1}{K}\sum_{i=1}^{K}|M_i-\widetilde M_i|.
\tag{2}
$$

거리 손실은 관측점마다 센서에서 잰 거리 $D_i$와 그 점을 만든 광선의 렌더링 거리 $\widetilde D_i$ 사이의 제곱 오차를 평균한다. 마스크는 검출 여부와 관계없이 $K$개 광선을 다루며, 거리 비교는 측정값이 있는 $N$개 대응으로 계산한다.

$$
\mathcal L_d=\frac{1}{N}\sum_{i=1}^{N}\|D_i-\widetilde D_i\|^2.
\tag{3}
$$

아이코날(Eikonal) 정규화는 관측점과 관심 영역에서 균일하게 뽑은 점을 모은 집합 $P_{\mathrm{eik}}$에서 SDF의 공간 그래디언트 크기가 1에서 벗어난 정도를 줄인다. 지면 손실은 지면 아래 관심 영역에서 균일하게 뽑은 점들의 집합 $P_{\mathrm{uniform}}$에 적용한다. 내부가 음수이므로 지면 아래 표본에서 $f_\theta$가 음수일 때 페널티가 생긴다.

$$
\mathcal L_{\mathrm{plane}}
=\sum_{\mathbf p\in P_{\mathrm{uniform}}}
\max(-f_\theta(\mathbf p),0).
\tag{5}
$$

전체 목적 함수는 센서 손실과 정규화 항을 점수 증류 샘플링(score distillation sampling, SDS) 손실과 합한다. 논문은 하이퍼파라미터 탐색으로 고른 $\delta_m=\delta_d=\delta_p=\delta_{\mathrm{plane}}=10^5$, $\delta_{\mathrm{eikonal}}=10^4$를 모든 실험에 적용했다.

$$
\mathcal L_{\mathrm{total}}=
\delta_m\mathcal L_m+
\delta_d\mathcal L_d+
\delta_p\mathcal L_p+
\delta_{\mathrm{eikonal}}\mathcal L_{\mathrm{eikonal}}+
\delta_{\mathrm{plane}}\mathcal L_{\mathrm{plane}}+
\mathcal L_{\mathrm{SDS}}.
\tag{6}
$$

## SDF 밀도 변환과 SDS 그래디언트

새 시점의 이미지를 만들려면 광선을 따라 어느 구간의 색이 얼마나 보이는지 계산해야 한다. 논문은 VolSDF를 따라 SDF의 부호를 뒤집어, 평균이 0이고 척도가 $\beta>0$인 라플라스 분포의 누적분포함수 $\Psi_\beta$에 넣는다. 실험에서는 밀도 스케일 $\alpha=100$과 전이 폭을 정하는 $\beta=10^{-3}$을 고정했다.

$$
\sigma(\mathbf x)=\alpha\,\Psi_\beta(-f_\theta(\mathbf x)).
\tag{12}
$$

$$
\Psi_\beta(s)=
\begin{cases}
\frac12\exp(s/\beta), & s\le 0,\\
1-\frac12\exp(-s/\beta), & s>0.
\end{cases}
\tag{13}
$$

두 식에 $f_\theta(\mathbf x)=0$을 대입하면 표면에서의 밀도는 $\alpha/2$다. SDF 값이 큰 음수가 되는 안쪽에서는 밀도가 $\alpha$에 가까워지고, 큰 양수가 되는 바깥쪽에서는 0에 가까워진다. 부록의 볼륨 렌더링 식 (8)은 광선 위 각 구간의 색에 그 구간의 불투명도와 앞선 구간들을 통과하는 비율을 곱해 더한다. 한 구간의 SDF가 달라지면 그 구간의 색이 기여하는 양과 뒤쪽 색이 보이는 정도가 함께 바뀐다.

SDS는 렌더링 경로를 통해 2D 확산 모델의 신호를 3D 파라미터에 전달한다. 부록이 DreamFusion을 설명할 때 사용한 표기에서 $\theta_{\mathrm{NeRF}}$는 렌더러의 학습 파라미터, $I_0$는 한 시점에서 렌더링한 이미지, $y_0$는 텍스트 임베딩이다. 확산 일정의 누적 계수 $\bar\alpha_t=\prod_{i=1}^t\alpha_i$를 사용해 $I_0$에 단계 $t$에 해당하는 가우시안 잡음 $\epsilon$을 섞는다. 고정된 확산 모델 $\Phi$는 잡음이 섞인 입력과 시간 단계, 텍스트 조건으로부터 잡음을 예측한다. 논문 부록은 이 업데이트를 다음과 같이 적는다.

$$
\nabla_{\theta_{\mathrm{NeRF}}}\mathcal L_{\mathrm{SDS}}(I_0)
=
\mathbb E_{t,\epsilon}
\left[
\left(
w(t)\Phi\bigl(\sqrt{\bar\alpha_t}I_0+
\sqrt{1-\bar\alpha_t}\epsilon;\,t,y_0\bigr)-\epsilon
\right)
\nabla_{\theta_{\mathrm{NeRF}}}I_0
\right].
\tag{15}
$$

괄호 안은 시간 가중치 $w(t)$를 적용한 잡음 예측과 실제 주입한 잡음의 차이다. 이 신호를 렌더링의 파라미터 미분과 곱하고 시간 단계와 잡음에 대해 평균한다. 부록은 안정성과 효율을 위해 확산 모델의 야코비안(Jacobian)을 생략한다고 설명한다. SDS-Complete의 Full 변형은 고정된 Stable Diffusion v2의 예측을 사용해 렌더링을 거쳐 SDF 파라미터 $\theta$와 색상 파라미터 $\varphi$를 갱신한다.

## 원래 센서 자세에서 뒤쪽 시점까지 회전 범위를 넓힌다

입력 점군이 이미 물체의 자세를 정하므로, 새 시점에서 물체가 기울거나 뒤집혀 보이지 않도록 지면을 기준으로 회전축을 잡는다. 원래 센서의 카메라-월드 자세를 $C_0=(R_0,\mathbf t_0)$, 지면의 단위 법선을 $\mathbf n_l$, 원래 카메라의 정규화된 주축 방향을 $\mathbf a_0$라 하자. 방위각(azimuth) 회전 $R_{\mathrm{azimuth}}$은 $\mathbf n_l$을 축으로 삼고, 고도각(elevation) 회전 $R_{\mathrm{elevation}}$은 $\mathbf n_l\times\mathbf a_0$ 방향을 축으로 삼는다.

$$
C_{\mathrm{update}}
=
\bigl(R_{\mathrm{azimuth}}R_{\mathrm{elevation}}R_0,\,
R_{\mathrm{azimuth}}R_{\mathrm{elevation}}\mathbf t_0\bigr).
\tag{7}
$$

식 (7)은 물체 중심을 원점으로 두고 고도 회전과 방위 회전을 차례로 카메라 방향과 위치에 적용한다. 위치도 회전하므로 카메라가 물체 주위를 돈다. 로드리게스(Rodrigues) 공식의 단위축 조건을 만족하려면 고도 회전에 쓰는 외적을 정규화해야 한다. 두 벡터가 평행하면 외적이 영벡터가 되어 고도 회전축이 정의되지 않는다.

첫 렌더링 시점은 $C_0$이다. 방위각 편차는 $[-\nu,\nu]$에서 균일하게 뽑는다. $\nu$는 $0^\circ$에서 시작해 20, 50, 80, 100, 120 에포크에 각각 $30^\circ$, $45^\circ$, $60^\circ$, $90^\circ$, $180^\circ$로 늘어난다. 첫 20 에포크 동안 고도 편차는 0이다. 이후 원래 센서의 지면 기준 고도를 $\xi_0$라 하면 Redwood에서는 $[-\xi_0,0]$, KITTI에서는 $[-\xi_0,\xi_0]$에서 균일하게 뽑는다. KITTI에서는 이때부터 센서와 물체 사이 거리에도 $[1,2]$에서 균일하게 뽑은 배율을 적용한다.

한 반복에서 마스크와 거리 손실에는 원래 센서 광선을 쓰고, SDS에는 그때의 범위에서 고른 카메라 자세를 쓴다. Redwood에서는 깊이 카메라의 내부 파라미터로 SDS용 $80\times80$ 이미지를 렌더링하고, 마스크와 거리 손실에는 매 반복 무작위로 뽑은 2,000픽셀을 사용한다. KITTI에서는 LiDAR 점을 높이 64픽셀, 너비 1,024픽셀의 구면 영상으로 투영한다. 전체 높이를 유지하면서 객체의 가로 범위에 좌우 5픽셀씩을 더해 렌더링 영역을 잡는다. 원래 센서 자세에서는 이 영역의 광선을 모두 사용하고, SDS용 시점에서는 같은 광선을 객체 중심 주위로 회전시킨다. 배경색은 매 반복 무작위로 바꿔, 물체에 배경색을 칠해 형상을 감추는 경향을 억제한다.

Full은 원래 관측이 물체의 어느 방향에서 이뤄졌는지를 나타내는 초기 방위각을 사용자에게 받는다. 이 값과 샘플링한 방위각, 지면 기준 고도로 시점을 분류해 `front view`, `side view`, `back view` 같은 문구를 텍스트에 붙인다. Simple은 초기 방위각 입력과 시점 문구를 생략하고, RGB 네트워크 없이 회색 음영으로 형상을 렌더링한다.

## Redwood의 평균 챔퍼 거리와 벤치의 반례

Redwood 실험에는 360도 기준 복원이 있는 실제 깊이 스캔 14개가 쓰였다. 저자들은 대상 물체를 수동으로 분할하고, 평가용 기준 스캔을 부분 점군에 수동 정렬한 뒤 ICP로 정렬을 정제했다. 지면은 원래 스캔에서 RANSAC으로 추정했다. 비교 모델의 입력 정렬에도 지면과 물체의 관측 방향 정보를 사용했으며, ShapeFormer는 출력한 형상 다섯 개 중 가장 좋은 결과를 골랐다. 평가 지표는 복원과 기준 형상 사이의 챔퍼 거리(Chamfer distance)로, 단위는 mm이고 낮을수록 좋다.

**표 1. Redwood 의자·테이블의 챔퍼 거리(mm)**

| 객체 | ShapeFormer | PoinTr | cGAN | Sinv | Full | Simple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old chair | 23.2 | 34.1 | 33.2 | 36.7 | 19.3 | **18.9** |
| Outside chair | 25.9 | 29.6 | 42.8 | 28.7 | 22.6 | **22.4** |
| One lag table | 39.7 | 21.6 | 99.4 | 24.9 | 20.3 | **18.1** |
| Executive chair | 33.6 | 43.9 | 208 | **20.6** | 23.7 | 22.0 |
| 평균 | 30.6 | 32.3 | 95.8 | 27.7 | 21.5 | **20.4** |

**표 2. Redwood 일반 물체의 챔퍼 거리(mm)**

| 객체 | ShapeFormer | PoinTr | Full | Simple |
| --- | ---: | ---: | ---: | ---: |
| Trash can | 136.4 | 137 | **36.4** | 43.1 |
| Plant in a vase | 60.8 | 41 | 29.5 | **27.4** |
| Vespa | 79.4 | 70.3 | 57.6 | **35.7** |
| Tricycle | 65.2 | 60.4 | **39** | 41.3 |
| Couch | 43.9 | 87.4 | **36.5** | 50.1 |
| Office trash | 68.8 | 49.7 | 20.5 | **18.7** |
| Plant in a vase 2 | 31.3 | 37.6 | 28.1 | **26.3** |
| Park trash can | 130 | 119.9 | 33.8 | **26.4** |
| Bench | **29** | 32.6 | 55.4 | 98 |
| Sofa | 106.6 | 129.3 | **40.6** | 43.2 |
| 평균 | 75.1 | 76.5 | **37.8** | 41.0 |

표 1의 의자와 테이블은 모든 비교 모델의 학습에 포함된 범주다. 이 평가군에서는 Simple의 평균 오차가 가장 낮았다. 표 2의 일반 물체는 대부분 점군 완성 비교 모델의 학습에 없던 범주로, Full의 평균 오차가 두 비교 모델의 약 절반이었다. Full과 Simple의 비교에는 색상 네트워크와 시점 문구의 변경이 함께 반영된다. 개별 스캔에서는 Executive chair의 Sinv와 Bench의 ShapeFormer가 두 SDS-Complete 변형보다 낮은 오차를 기록했다.

![Redwood에서 여러 점군 완성 방법을 비교한 결과](/assets/img/posts/point-cloud-completion-with-pretrained-text-to-i/figure3.jpg){: w="700" }
_그림 3. Redwood 일반 물체의 부분 관측, 기준 형상, 각 방법의 완성 결과를 비교한다._

**표 5. Redwood 구성 요소 제거·대체 실험의 평균 챔퍼 거리(mm)**

| 평가군 | 기본 카메라 샘플링 | SDS 제외 | SDF를 밀도 함수로 대체 | 거리 손실 제외 | 마스크 손실 제외 | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 의자·테이블 | 36.6 | 44.0 | 59.9 | 28.0 | 58.0 | **21.5** |
| 일반 물체 | 44.6 | 48.1 | 81.0 | 45.1 | 99.1 | **37.8** |
| 전체 | 42.3 | 46.9 | 75.0 | 40.2 | 87.4 | **33.1** |

검출 광선과 미검출 광선의 불투명도를 함께 제한하는 마스크 손실을 빼면 전체 평균 오차가 가장 크게 늘었다. SDF를 밀도 함수로 대체한 조건에서는 관측점을 영수준집합에 맞추는 제약을 적용할 수 없었다. SDS를 뺀 그림 6의 의자에서는 다리와 등받이가 제대로 복원되지 않았다. 기본 카메라 샘플링 조건에서는 논문 3.4절의 지면 기준 자세 설정과 원래 시점에서 출발하는 각도 일정을 함께 생략했다.

부록의 입력점 제거 실험에서는 Full에 기존 관측점의 50% 또는 10%를 무작위로 남겨 입력했다. Bench를 제외하면 평균 챔퍼 거리 차이가 1.5 mm 이내였다. Bench는 50%를 남겼을 때 차이가 작았고, 10%를 남겼을 때는 오차가 55.4 mm에서 149 mm로 커졌다.

## 물체 이름이 가려진 부분의 모양을 바꾼다

그림 4는 부분적으로 스캔한 주전자에 주전자, 커피포트, 물뿌리개, 피처(pitcher), 컵이라는 설명을 각각 입력한 결과다. 관측된 손잡이와 윗부분은 입력 점군의 제약을 받는다. 그 반대편에서는 주둥이의 유무와 모양이 텍스트에 따라 달라졌다.

**표 3. 프롬프트별 Redwood 14개 스캔의 평균 챔퍼 거리(mm)**

| 프롬프트 | `An object` | `A thing` | 물체 범주명 | 상세 묘사 |
| --- | ---: | ---: | ---: | ---: |
| 평균 챔퍼 거리 | 52.0 | 52.7 | 33.8 | 33.1 |

이 평가에서는 범용 문구를 범주명으로 바꿀 때의 오차 감소가 범주명에 세부 묘사를 더할 때보다 컸다. 부록 그림 11에서 의자에 테이블이라는 이름을 주는 식의 오입력은 세 예 중 두 예에서 완성 품질을 떨어뜨렸다. 나머지 의자 사례에서는 저자들의 설명에 따르면 관측점의 제약이 강해 잘못된 이름에도 의자 형태가 복원됐다.

![범용 문구와 범주명 및 상세 설명으로 화분을 복원한 비교](/assets/img/posts/point-cloud-completion-with-pretrained-text-to-i/figure5.png){: w="800" }
_그림 5. 같은 화분 점군에 범용 문구 두 가지, 물체 범주명, 상세 묘사를 적용한 결과다._

## Semantic KITTI의 표면 선호도와 범주 일치도

Semantic KITTI에서는 자동차, 오토바이, 트럭을 각각 5개씩 골라 실제 LiDAR 스캔 15개를 평가했다. 각 스캔은 5개 타임스탬프의 관측을 합친 것이다. 참가자 11명은 객체마다 순서를 섞어 제시한 익명 표면 3개 중 복원 품질과 입력 점군에 대한 충실도를 기준으로 가장 나은 결과를 골랐다. 점군을 출력하는 PoinTr에는 Screened Poisson 표면 복원을 적용했다. 객체별 다수결에서 SDS-Complete가 15개 중 14개 사례에서 선택됐다.

**표 4. Semantic KITTI 정량 평가**

| 지표 | ShapeFormer | PoinTr | SDS-Complete |
| --- | ---: | ---: | ---: |
| 사람 평가에서 이긴 사례 비율(%) ↑ | 7.0 | 0.0 | **93** |
| 평균 MMD ↓ | 0.036 | 0.052 | **0.027** |
| CLIP R-Precision ↑ | 0.61 | 0.43 | **0.76** |

최소 매칭 거리(Minimal Matching Distance, MMD)는 먼저 입력 부분 점군과 챔퍼 거리가 가장 가까운 ShapeNet 표면을 고른 뒤, 그 참조 표면과 복원 표면 사이의 챔퍼 거리를 계산한다. 대응하는 ShapeNet 하위 집합이 있는 자동차와 오토바이에 적용했다. CLIP R-Precision은 세 범주 모두에 대해 표면마다 방위각을 $2^\circ$씩 바꿔 렌더링한 180개 이미지를 평가한다. 각 이미지와 코사인 유사도가 가장 높은 범주 문구를 선택해 실제 범주와 일치하는 비율을 계산한다.

![Semantic KITTI의 LiDAR 점군 완성 비교](/assets/img/posts/point-cloud-completion-with-pretrained-text-to-i/figure7.jpg){: w="700" }
_그림 7. KITTI의 정성 비교에서 저자들은 특히 오토바이의 복원 결과가 개선됐다고 보고했다._

## 물체별 최적화 시간과 얇은 구조의 복원 한계

SDS-Complete는 사전 학습된 이미지 확산 모델을 사용하고, 입력마다 렌더링과 잡음 예측을 반복한다. 저자들은 여러 시점에서 계산하는 SDS 손실을 실행 시간의 주된 요인으로 들었다. 논문의 실행 설정은 에포크당 100회 반복으로 총 2,000 에포크이며, Adam 최적화의 학습률은 $10^{-4}$다. NVIDIA RTX A6000에서 Full은 Redwood와 KITTI 스캔에 각각 약 1,950분과 1,380분, Simple은 약 1,256분과 924분이 걸렸다.

저자들은 전체 최적화 시간의 약 5%를 사용한 시점에도 평균 오차가 비교 모델보다 낮았다고 보고했다. 그림 8에서 초반 우위가 나타난 것은 Redwood 14개 전체 평가군이다. 의자·테이블만 보면 초반에는 두 변형 모두 그림에 표시된 비교 모델보다 오차가 높았다. 전체 평가군의 Full 곡선도 2,000 에포크에서 1,000 에포크보다 오차가 소폭 높다. 저자들은 더 적은 반복으로 수렴하는 스캔이 많았으며, 의자 다리 같은 세부 구조에는 많은 반복이 필요했다고 설명한다.

![Redwood에서 최적화 에포크 수에 따른 챔퍼 거리 변화](/assets/img/posts/point-cloud-completion-with-pretrained-text-to-i/figure8.png){: w="800" }
_그림 8. 왼쪽은 의자·테이블 평가군, 오른쪽은 Redwood 전체 평가군의 평균 챔퍼 거리다. 수평선은 각 비교 모델의 오차다._

얇은 표면에서의 실패 사례로는 입간판과 피크닉 테이블이 제시됐다. 저자들은 구 형태로 SDF를 초기화하면 가려진 부분을 초기에 충분히 줄이기 어렵고, 그 결과 SDS가 불필요한 형상을 텍스트에 맞게 채색할 수 있다고 가설을 제시한다. 별도의 의자 사례에서는 다리를 관측한 점이 가느다란 선에 가까워 복원 표면이 끊겼다. 끊긴 구간에서도 SDF 값의 절댓값이 $\beta$에 비해 작으면 식 (12)의 밀도는 $\alpha/2$에 가깝다. 이 밀도로 저해상도 이미지에서 다리가 이어져 보이면 SDS가 표면의 단절을 바로잡기 어렵다.

![얇은 관측점과 끊긴 의자 다리 표면 및 저해상도 렌더링](/assets/img/posts/point-cloud-completion-with-pretrained-text-to-i/figure10.png){: w="700" }
_그림 10. 가운데의 복원 표면에서 끊긴 의자 다리가 오른쪽의 저해상도 렌더링에서는 이어져 보인다._

실험은 장면에서 분할된 단일 객체를 대상으로 했다. 깊이 영상에서 부분 점군을 추출하려면 카메라 내부 파라미터가 필요하며, 시점 커리큘럼은 원래 센서 자세와 지면을 사용한다. 여러 객체가 섞인 장면의 복원은 저자들이 후속 과제로 남겼다.
