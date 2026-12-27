---
title: "CrowdDiff: Multi-hypothesis Crowd Density Estimation using Diffusion Models"
seo_title: "CrowdDiff 논문 리뷰: 확산 모델로 군중 수 세기"
date: 2026-11-25 23:16:33 +0900
permalink: /posts/crowddiff-multi-hypothesis-crowd-density-estimat/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-model, crowd-counting, density-estimation]
description: "CrowdDiff는 군중 이미지에 조건화한 확산 모델로 좁은 가우시안 커널이 담긴 밀도 맵을 생성한다. 여러 생성 맵에서 검출한 머리 위치를 병합해 인원을 세고, 생성 수에 따른 검출 성능과 추론 시간을 비교한다."
related: [ddpm, ddim]
paper:
  authors: "Yasiru Ranasinghe, Nithin Gopalakrishnan Nair, Wele Gedara Chaminda Bandara, and Vishal M. Patel"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Johns Hopkins University"]
  notable_authors: ["Vishal M. Patel"]
---

## 좁은 가우시안 커널로 밀도 맵에서 머리 위치를 검출한다

CrowdDiff는 군중 이미지를 조건으로 밀도 맵(density map)을 생성하고, 맵에 나타난 좁은 가우시안 커널의 위치를 검출해 인원을 센다. 같은 이미지에서 생성한 여러 맵의 검출 위치를 병합하면 한 번의 생성에서 놓친 위치를 보완할 수 있다. [CrowdDiff 프로젝트 페이지](https://dylran.github.io/crowddiff.github.io)

밀도 기반 인원 계수는 일반적으로 맵의 픽셀값을 모두 합한다. 배경 픽셀의 예측값이 작아도 넓은 영역에서 누적되면 인원수 오차가 커질 수 있다. 학습 표적을 만들 때 넓은 가우시안 커널을 쓰면 밀집 영역에서 인접한 커널이 겹친다. 겹치는 정도에 따라 밀도값 분포가 장면마다 달라지고, 밀도값을 일정 범위로 제한하는 과정에서 상한을 넘는 픽셀이 잘리면 밀집 영역의 정보가 손실될 수 있다.

위치 추정(localization) 계열은 검출한 머리 위치를 세므로 픽셀값을 합산할 때 생기는 배경 잡음 누적을 피한다. 일부 위치 추정 방식은 후보를 설정할 때 군중 밀도에 관한 휴리스틱을 사용한다. 논문이 인용한 밀도 회귀 연구에서는 좁은 커널을 썼을 때 성능이 낮았고, 서론에서 열거한 생성적 적대 신경망(GAN) 기반 접근은 넓은 커널을 사용해 이미지당 밀도 맵 한 장을 생성했다. CrowdDiff는 머리 위치를 표시한 점 지도에 좁은 가우시안 커널을 합성곱해 정답 밀도 맵을 만들고, 이 밀도 맵의 조건부 분포를 확산 모델로 학습한다.

![가우시안 커널의 픽셀값과 밀집 장면에서 만든 밀도 맵의 픽셀값 비교](/assets/img/posts/crowddiff-multi-hypothesis-crowd-density-estimat/figure3.png){: w="800" }
_그림 3. 3,547명이 있는 장면에 대해 커널 자체의 값 분포를 빨간색, 그 커널로 만든 밀도 맵의 값 분포를 파란색으로 표시했다. 왼쪽은 $3\times3$, $\sigma=0.5$이고 오른쪽은 $9\times9$, $\sigma=1.0$이다._

커널 설정을 바꾼 절제 실험(원문 Table 7)에서 $1\times1$과 $3\times3$의 MAE는 각각 69.21과 68.95였다. $5\times5$에 $\sigma=1$을 적용했을 때는 81.87, $9\times9$에 $\sigma=2$를 적용했을 때는 94.68이었다. 위치 검출의 F 점수는 $3\times3$, $\sigma=0.5$에서 81.48%, $9\times9$, $\sigma=2$에서 33.88%였다. 이 실험에서는 커널 크기와 표준편차가 함께 달라졌다. 좁은 커널을 사용한 원문 그림 6의 밀집 사례에서는 정답 1,174명에 대해 CrowdDiff가 1,168명, GAN 기반 ACSCP가 1,765.36명을 예측했다.

CrowdDiff는 생성된 밀도 맵에 임계값을 적용해 낮은 배경값을 거르고, 남은 영역에서 검출한 커널 위치를 점으로 기록한다. 이 점 지도를 군중 맵(crowd map)이라고 부르며, 점 하나를 인원 한 명으로 센다. 원문 Table 8은 데이터셋별로 성능이 가장 좋았던 개별 생성 맵을 골라, 같은 맵에서 임계값 검출과 밀도 합산으로 계산한 인원수 오차를 비교한다.

| 데이터셋 | 임계값 검출 MAE ↓ | 밀도 합산 MAE ↓ | 임계값 검출 MSE ↓ | 밀도 합산 MSE ↓ |
|---|---:|---:|---:|---:|
| JHU-Crowd++ | 48.24 | 215.40 | 201.54 | 515.63 |
| ShanghaiTech A | 47.81 | 156.96 | 75.91 | 243.70 |
| UCF-CC-50 | 163.56 | 180.58 | 228.32 | 254.91 |

## 군중 이미지를 조건으로 밀도 맵에 섞인 잡음을 예측한다

$y$는 군중 이미지이고, $\mathbf{x}_0\in\mathbb{R}^{H\times W}$는 높이 $H$, 너비 $W$인 정답 밀도 맵이다. $t\in\{1,\ldots,T\}$는 확산 시간 단계, $\beta_t$는 $t$번째 단계에서 새로 주입하는 잡음의 분산, $I$는 밀도 맵을 벡터로 보았을 때의 항등행렬이다. 잡음은 밀도 맵에 가하며, 순방향 전이는 다음 정규분포를 따른다.

$$
q(\mathbf{x}_t\mid\mathbf{x}_{t-1})
=
\mathcal{N}\!\left(
\mathbf{x}_t\mid
\sqrt{1-\beta_t}\,\mathbf{x}_{t-1},\,
\beta_t I
\right).
$$

$\alpha_t=1-\beta_t$, $\bar{\alpha}_t=\prod_{\tau=1}^t\alpha_\tau$로 두면, 정답 맵과 표준 가우시안 잡음 $\epsilon\sim\mathcal{N}(0,I)$로 원하는 단계의 맵을 직접 얻는다.

$$
\mathbf{x}_t=
\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0+
\sqrt{1-\bar{\alpha}_t}\,\epsilon.
$$

이 식의 계수는 순방향 전이를 누적해 확인할 수 있다. 매 단계에서 이전 신호의 진폭에 $\sqrt{\alpha_t}$를 곱하므로, $t$단계까지 남는 정답 신호의 계수는 $\sqrt{\bar{\alpha}_t}$다. 잡음 분산은 이전 단계에서 남은 몫과 독립적으로 새로 주입한 몫을 더한다. 첫 단계의 분산 계수는 $\beta_1=1-\bar{\alpha}_1$이다. $t\geq2$에서 이전까지의 누적 잡음 분산 계수가 $1-\bar{\alpha}_{t-1}$이면, 다음 계수는 $\alpha_t(1-\bar{\alpha}_{t-1})+\beta_t=1-\bar{\alpha}_t$다.

학습에서는 $t$를 무작위로 고른 뒤 직접 변환식으로 $\mathbf{x}_t$를 한 번에 만든다. 디노이징 U-Net은 $\mathbf{x}_t$, 조건 영상 $y$, 시간 단계 $t$를 받아 맵에 섞인 잡음 $\hat{\epsilon}$을 예측한다. 논문은 잡음 예측 오차에 식 (1)의 가중치를 적용한다.

$$
\lambda_t
=
\frac{(1-\beta_t)(1-\bar{\alpha}_t)}
{\beta_t\bigl(k+\mathrm{SNR}(t)\bigr)^\gamma},
\qquad
\mathrm{SNR}(t)=\frac{\bar{\alpha}_t}{1-\bar{\alpha}_t}.
$$

신호 대 잡음비(signal-to-noise ratio, SNR)는 순방향 변환에서 정답 맵에 곱하는 계수의 제곱을 표준 잡음에 곱하는 계수의 제곱으로 나눈 값이다. $k=1$, $\gamma=0.5$일 때 SNR에 따른 조정 항은 낮은 SNR에서 커진다. 저자들은 이 가중 방식으로 잡음이 많은 단계에서 거친 특징의 학습을 유도했다.

혼합 손실의 $\hat{\epsilon}_{(\mathbf{x}_0,\mathbf{y},t)}$ 표기는 잡음 예측이 어느 학습 표본과 시간 단계에 해당하는지 나타낸다. U-Net에는 $\mathbf{x}_0$에서 만든 $\mathbf{x}_t$가 들어간다.

$$
\mathcal{L}_{\mathrm{hybrid}}
=
\mathbb{E}_{\mathbf{x}_0,\mathbf{y},\epsilon}
\left[
\lambda_t
\left\lVert
\hat{\epsilon}_{(\mathbf{x}_0,\mathbf{y},t)}-\epsilon
\right\rVert_2^2
\right]
+
\lambda_{\mathrm{vlb}}\mathcal{L}_{\mathrm{vlb}}.
$$

첫 항은 실제로 주입한 잡음에 대한 가중 제곱 오차다. $\mathcal{L}_{\mathrm{vlb}}$는 논문이 선행 확산 모델에서 가져온 변분 하한(variational lower bound) 항이며, $\lambda_{\mathrm{vlb}}=10^{-3}$으로 손실 내 비중을 조절한다.

## U-Net 중간 특징에 총인원 회귀 손실을 더한다

CrowdDiff는 U-Net 디코더의 여러 깊이에서 나온 중간 특징마다 전역 평균 풀링(global average pooling)을 적용한다. 공간 크기가 다른 특징을 이렇게 벡터로 바꾼 뒤 채널 방향으로 이어 붙인다. 회귀 분기는 이 벡터로 시간 단계 $t$의 인원수 $\bar{c}_t$를 예측한다. 정답 인원수 $c$는 같은 학습 표본의 총인원이며, 단계별 인원수 절대오차에는 식 (1)의 가중치를 적용한다.

$$
\begin{aligned}
\mathcal{L}_{\mathrm{count}}
&=
\mathbb{E}_{\mathbf{x}_0,\mathbf{y},t}
\left[\lambda_t\lvert\bar{c}_t-c\rvert\right],\\
\mathcal{L}_{\mathrm{overall}}
&=
\mathcal{L}_{\mathrm{hybrid}}
+
\lambda_{\mathrm{count}}\mathcal{L}_{\mathrm{count}}.
\end{aligned}
$$

총인원 회귀 손실은 중간 특징에도 계수 오차를 줄이는 학습 신호를 전달한다. 저자들은 이 항의 크기를 혼합 손실에 맞추기 위해 $\lambda_{\mathrm{count}}=5\times10^{-3}$으로 설정했다. 병합 전 개별 생성의 오차를 비교한 원문 Table 3에서는 회귀 분기를 함께 학습했을 때 세 데이터셋 모두에서 MAE와 MSE의 생성별 평균과 분산이 줄었다. UCF-QNRF에서는 생성별 MAE의 평균이 78.35에서 73.08로, 분산이 2.3092에서 0.64로 낮아졌다. 회귀 분기의 출력만 평가한 원문 Table 4에서는 세 데이터셋 모두 두 비교 방법보다 MAE가 낮았다. JHU-Crowd++의 MSE는 회귀 분기가 223.5로 TransCrowd의 193.6과 MATT의 210.4보다 높았다.

확산 스케줄은 $T=1{,}000$단계이며, 잡음 분산은 $10^{-3}$에서 $0.02$까지 선형으로 증가한다. 학습에는 $256\times256$ 이미지와 배치 크기 8을 사용해 $2\times10^5$회 반복했다. 입출력 층을 제외한 디노이징 네트워크는 초해상도에 쓰인 ImageNet 사전학습 가중치로 초기화했다. 최적화에는 AdamW를 사용했으며, $5\times10^3$ 스텝의 선형 웜업 이후 학습률은 $10^{-4}$였다.

추론에서는 밀도 맵을 생성할 때마다 표준 가우시안에서 초기 맵 $\mathbf{x}_T$를 뽑는다. U-Net은 같은 군중 이미지 $y$를 조건으로 현재 맵의 잡음을 예측하고, DDIM 샘플러는 그 예측을 이용해 더 이른 시간 단계의 맵을 계산한다. 이 갱신을 반복해 최종 밀도 맵을 얻는다. 회귀 분기는 학습에만 사용하며, 추론 시에는 생성한 밀도 맵을 점 지도로 변환해 병합한다.

![학습 중 총인원 회귀와 추론 중 밀도 맵 생성·병합의 흐름](/assets/img/posts/crowddiff-multi-hypothesis-crowd-density-estimat/figure2.jpg){: w="700" }
_그림 2. 상단의 회귀 분기는 디노이징 U-Net의 중간 특징을 사용한다. 하단은 군중 이미지를 조건으로 잡음이 섞인 맵을 반복 갱신하는 역확산 과정을 보여준다._

## SSIM 오름차순으로 군중 맵을 병합하고 가까운 중복점을 거른다

같은 이미지에서 생성한 두 군중 맵에는 한쪽에서만 발견된 점, 위치가 조금 어긋난 점, 같은 위치에 찍힌 점이 함께 나타난다. 위치가 어긋난 검출을 모두 추가하면 같은 사람을 두 번 셀 수 있다. CrowdDiff는 맵의 순서를 먼저 정하고, 병합할 때 기준 맵의 각 점 주변에서 중복 후보를 걸러낸다.

![두 번의 생성에서 새로 검출된 점과 위치가 어긋난 점](/assets/img/posts/crowddiff-multi-hypothesis-crowd-density-estimat/figure7.jpg){: w="700" }
_그림 7. 초록색 상자는 한쪽 생성에서만 나타난 점, 파란색 상자는 두 생성에서 위치가 어긋난 점, 분홍색 상자는 같은 위치에 검출된 점을 보여준다._

맵의 순서는 구조적 유사도 지수(structural similarity index measure, SSIM)로 정한다. 예측 점 지도가 $M$개일 때, 논문의 점수 정의를 식으로 옮기면 각 점 지도 $D_i$의 점수는 다음과 같다.

$$
s_i=\sum_{\substack{1\le j\le M\\ j\ne i}}
\operatorname{SSIM}(D_i,D_j).
$$

점수가 낮을수록 나머지 점 지도와의 누적 유사도가 작다. 저자들은 서로 덜 닮은 맵이 서로 다른 검출을 담고 있을 가능성에 주목해, 점수가 가장 낮은 맵을 초기 기준으로 삼고 오름차순으로 병합한다. 정렬에는 예측 점 지도 간 SSIM을 사용한다. 병합 단계에서는 검출 좌표 간 거리와 이미지 크기로 중복을 판단하므로 정답 머리 좌표 없이 처리할 수 있다.

기준 맵의 각 점에서 검색 범위 안에 든 최근접 이웃을 최대 $k$개 사용한다. $n$번째 기준점의 실제 이웃 수가 $\tilde{k}$이고 $i$번째 이웃까지의 거리가 $r_{ni}$이면, 그 점의 배제 반경은 다음과 같다.

$$
r_n
=
\beta\frac{\sum_{i=1}^{\tilde{k}}r_{ni}}{2\tilde{k}}.
$$

배제 반경은 이웃 평균 거리의 절반에 스케일 계수 $\beta$를 곱한 값이다. 같은 $\beta$에서도 이웃이 가까운 기준점 주변에서는 반경이 작아진다. 논문의 설정은 $\beta=0.85$, 최대 이웃 수 4이며, 이웃 검색 반경은 이미지의 높이와 너비 중 작은 값의 0.05배다. 검색 범위에 이웃이 하나도 없으면 식의 분모가 0이 되므로 별도 처리가 필요한 경계 사례다.

다음 맵의 후보 점이 현재 기준 맵의 배제 반경 중 하나에 들어오면 제외하고, 남은 점을 기준 맵에 추가한다. 마지막 맵까지 같은 절차를 반복한 뒤 기준 맵에 남은 점의 수를 센다.

![기준점의 이웃 거리로 배제 반경을 정하고 새 점을 거르는 과정](/assets/img/posts/crowddiff-multi-hypothesis-crowd-density-estimat/figure4.png){: w="500" }
_그림 4. 바깥 원은 이웃 검색 범위, 안쪽 원은 배제 범위다. 검은 점은 배제 반경 계산에 사용한 이웃이다. 배제 반경 안의 빨간 후보는 버리고 초록 후보를 기준 맵에 추가한다._

원문 Table 5에서 SSIM 오름차순은 생성 순서 그대로 병합한 경우와 SSIM 내림차순 모두보다 세 데이터셋에서 낮은 MAE와 MSE를 기록했다. UCF-QNRF의 MAE는 생성 순서(`Random`)에서 71.04, 오름차순에서 68.95, 내림차순에서 71.73이었다.

병합 단계는 새 후보에 배제 규칙을 적용하므로 초기 맵의 오검출은 최종 결과에 남을 수 있다. 배제 반경이 작으면 중복 검출이 통과하기 쉽고, 크면 가까이 있는 실제 머리 위치까지 제거될 수 있다. 원문 Table 9에서 최대 이웃 수를 $k=4$로 고정했을 때 $\beta=0.80$과 $0.85$는 $0.75$와 $0.90$보다 낮은 계수 오차를 보였다. $\beta=0.85$에서 최대 이웃 수를 3에서 5까지 바꿨을 때의 MAE 차이는 상대적으로 작았다.

## 여섯 벤치마크의 계수 오차와 NWPU-Crowd의 장면·조도별 결과

원문 Table 1의 여섯 벤치마크에서 CrowdDiff와 각 지표의 기존 비교군 최저값을 대조했다. MAE는 이미지별 인원수 절대오차의 평균이다. MSE는 논문의 표기를 따랐으며, 두 지표 모두 낮을수록 좋다.

| 데이터셋 | CrowdDiff MAE ↓ | 기존 최저 MAE ↓ | CrowdDiff MSE ↓ | 기존 최저 MSE ↓ |
|---|---:|---:|---:|---:|
| JHU-Crowd++ | 47.3 | 52.3 | 198.9 | 209.9 |
| ShanghaiTech A | 47.4 | 49.3 | 75.0 | 78.8 |
| ShanghaiTech B | 5.7 | 5.7 | 8.2 | 8.5 |
| UCF-CC-50 | 160.8 | 184.1 | 225.0 | 256.5 |
| UCF-QNRF | 68.9 | 74.3 | 125.6 | 126.7 |
| NWPU-Crowd | 57.8 | 63.7 | 221.2 | 296.9 |

ShanghaiTech B의 MAE는 비교군 최저값과 같았다. UCF-QNRF에서 CrowdDiff는 표에서 가장 낮은 MSE를 기록했고, 비교군 최저값과의 차이는 JHU-Crowd++와 NWPU-Crowd에서보다 작았다.

NWPU-Crowd 테스트 세트의 세부 결과인 원문 Table 2에서 CrowdDiff는 전체 NAE 0.120을 기록했다. 장면 S0의 MAE는 4.1명으로 CLTR의 4.2명과 비슷했고, S4에서는 1,322.4명으로 CrowdHat의 1,625.3명보다 낮았다. S3에서는 STEERER의 158.3명이 CrowdDiff의 166.2명보다 낮았고, 조도 구간 L2에서는 CrowdHat의 39.6명이 CrowdDiff의 54.3명보다 낮았다.

그림 1에서 CrowdDiff는 정답이 1,155명인 전체 장면을 1,142명으로 추정했고, 확대 영역은 정답과 같은 4명으로 셌다.

![밀집 군중 장면의 정답 머리 위치와 세 방법의 밀도 맵 비교](/assets/img/posts/crowddiff-multi-hypothesis-crowd-density-estimat/figure1.jpg){: w="700" }
_그림 1. 괄호 안의 숫자는 확대 영역의 인원수다._

## UCF-QNRF에서 생성 수에 따른 검출 성능과 추론 시간

원문 Table 6은 UCF-QNRF에서 단일 생성 결과로 인원을 세는 경우와 여러 생성 결과를 병합하는 경우를 비교한다. 계수 오차와 함께 머리 위치 검출의 정밀도, 재현율, F 점수를 보고했다.

| 생성 수 | 추론 시간 (ms) | MAE ↓ | MSE ↓ | 정밀도 (%) ↑ | 재현율 (%) ↑ | F 점수 (%) ↑ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 210 | 74.59 | 134.78 | 68.45 | 67.34 | 67.89 |
| 2 | 430 | 71.94 | 130.49 | 77.24 | 75.94 | 76.58 |
| 4 | 770 | 68.95 | 125.65 | 82.18 | 80.79 | 81.48 |
| 8 | 1,360 | 66.97 | 122.44 | 83.06 | 81.67 | 82.36 |

한 장에서 네 장으로 늘렸을 때 F 점수는 67.89%에서 81.48%로 올랐다. 네 장에서 여덟 장으로 늘렸을 때는 추론 시간이 590 ms 늘고 F 점수가 0.88%p 올랐다. 저자들은 이 추가 지연과 개선 폭을 고려해 네 장을 선택했다.
