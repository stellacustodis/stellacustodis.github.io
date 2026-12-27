---
title: "MoveBench: A Benchmark for Global-Scale Wildlife Movement Forecasting"
seo_title: "MoveBench 논문 리뷰: 야생동물의 이동을 확률로 예측하기"
date: 2026-12-25 08:15:00 +0900
permalink: /posts/movebench/
categories:
  - AI
  - Paper Review
tags: [paper-review, benchmark, trajectory-forecasting, energy-score, ecology]
description: "110종 800개체의 GPS 경로와 160개 환경 변수로 이동 분포를 예측하는 MoveBench를 정리한다. L2 오차 대신 에너지 점수를 쓰는 이유를 계산으로 확인하고, 새로운 개체에서 딥러닝의 우위가 사라지는 결과와 분할 설계를 살펴본다."
related: [generative-image-dynamics, planning-with-diffusion-for-flexible-behavior-sy, vint-a-foundation-model-for-visual-navigation]
paper:
  authors: "Justin Kay, Shir Bar, Ellen O. Aikens, Martin Becker, Francesca Cagnacci, Juliet Cohen, Scott W. Forrest, Jessica Kendall-Bar 외"
  venue: "NeurIPS 2026"
  presentation: "Oral"
  institutions: ["MIT", "University of Wyoming", "Marburg University", "Fondazione Edmund Mach", "UC Santa Barbara", "Queensland University of Technology", "UC San Diego", "Colorado State University", "Yale University", "Harvard University", "University of St Andrews", "UNIS", "Nanyang Technological University", "Max Planck Institute of Animal Behavior", "UC Berkeley", "Senckenberg Biodiversity and Climate Research Centre", "North Carolina State University", "Smithsonian National Zoological Park and Conservation Biology Institute", "Smithsonian Institution", "Giraffe Conservation Foundation"]
  url: "https://openreview.net/forum?id=6ss3Wyzv27"
  arxiv: "https://arxiv.org/abs/2609.15780"
  code: "https://data.csail.mit.edu/movebench"
---

차량과 사람의 경로 예측은 대부분 도로 위에서 이뤄진다. 야생동물에게는 그런 지도가 없다. 같은 자리에서도 먹이를 찾아 나설 수도, 그대로 머물 수도 있고, 어느 쪽을 택하는지는 식생, 날씨, 지형에 따라 달라진다. MoveBench는 이 문제를 하나의 정답 위치가 아니라 위치의 확률분포를 예측하는 과제로 정의하고, 같은 조건에서 방법을 비교할 데이터와 지표를 제공한다. NeurIPS 2026 Evaluations & Datasets Track의 Best Paper다.

![MoveBench의 데이터 분포, 환경 변수, 예측 과제](/assets/img/posts/movebench/figure1.png){: w="800" }
_그림 1. (A) GPS 경로, (B) 환경 변수, (C) 다섯 종의 이동 예, (D) 예측 과제, (E) 종 분류, (F) 종별 이동 거리. 논문 Figure 1._

## 147개 연구를 하나의 과제로 묶기

데이터는 따로 수행된 147개 추적 연구에서 왔다. 원래 234개 연구의 GPS 위치 8,900만 개를 시간당 최대 하나로 줄이고, 기록이 200개보다 적은 개체를 뺀 뒤, 연구마다 최대 여섯 개체를 남겼다. 최종 규모는 110종, 800개체, 위치 260만 개다.

각 위치에는 주변 환경을 담은 $101\times101$ 래스터 160장이 붙는다. 기온과 강수, 식생과 토지 피복, 고도, 해수면 온도와 해류, 인간 활동 지수가 있고, 160장 가운데 64장은 위성 관측을 압축한 AlphaEarth 임베딩이다. 래스터 한 장이 담는 범위는 종과 예측 시간에 맞춰 바뀐다. 한 시간에 십여 미터를 가는 육지거북과 일주일에 1,000km 넘게 이동하기도 하는 황새에게 같은 크기의 지도를 줄 수는 없기 때문이다. 훈련 데이터에서 잰 이동 거리의 분위수로 반경을 정한다.

과제는 현재 시각 $t$까지의 이동 기록 $\tau_{\le t}$와 환경 정보 $c_{\le t}$로 $\Delta$시간 뒤 위치의 분포를 내놓는 것이다.

$$
P_{t,\Delta}(\cdot\mid\tau_{\le t},c_{\le t}),\qquad
\Delta\in\{1\text{시간},\ 12\text{시간},\ 1\text{일},\ 7\text{일}\}
$$

## L2 오차로 재면 "움직이지 않는다"가 이긴다

경로 예측에서 흔히 쓰는 지표는 예측 위치와 실제 위치의 거리다. 분포를 예측하는 과제에 이 지표를 쓰면 문제가 생긴다.

![두 봉우리 분포에서 L2 최적 예측과 지표별 승수](/assets/img/posts/movebench/figure2.png){: w="450" }
_그림 2. (a) 두 지역 중 하나로 갈 때 L2 오차가 좋아하는 예측은 그 사이의 빈 곳이다. (b) L2 기준에서는 정지 예측이 이긴다. (c) 에너지 점수에서는 이동 모형이 이긴다. 논문 Figure 2._

MoveBench는 에너지 점수(energy score)를 쓴다. 예측 분포에서 독립으로 뽑은 두 위치를 $X,X'$, 실제 위치를 $\ell$이라 하면

$$
\mathrm{ES}(P,\ell)=\mathbb E\lVert X-\ell\rVert_2-\frac12\,\mathbb E\lVert X-X'\rVert_2
$$

이다. 첫 항은 예측이 실제 위치에서 얼마나 먼지, 둘째 항은 예측이 얼마나 퍼져 있는지를 잰다. 값이 작을수록 좋다. 둘째 항을 빼 주므로 불확실성을 솔직하게 표현한 예측이 벌을 받지 않는다. 무작정 넓게 퍼뜨리면 첫 항이 커져서 이득이 없다.

간단한 예로 직접 확인할 수 있다. 어떤 동물이 1시간 뒤 오른쪽 1km 지점에 확률 0.6으로, 왼쪽 1km 지점에 확률 0.4로 간다고 하자. 세 가지 예측의 기댓값은 다음과 같다.

| 예측 | 기대 L2 오차 (km) | 기대 에너지 점수 (km) |
|---|---|---|
| 제자리에 머문다 | 1.00 | 1.00 |
| 항상 오른쪽으로 간다 | 0.80 | 0.80 |
| 실제 분포를 그대로 예측 | 0.96 | 0.48 |

L2 오차는 실제 분포를 맞힌 예측보다 한쪽만 찍은 예측을 높게 평가한다. 에너지 점수는 실제 분포에서 가장 작아진다. 이런 성질을 가진 점수를 적절한 점수 규칙(proper scoring rule)이라 한다. 로그 우도도 적절한 점수 규칙이지만 확률밀도를 계산할 수 있어야 한다. 에너지 점수는 표본만 있으면 되므로 한 점만 내놓는 예측기와도 비교할 수 있다. 한 점 예측에서는 둘째 항이 0이라 L2 오차와 같아진다.

연구마다 이동 거리가 다르므로 점수를 평균 이동 거리로 나눈다. 정지 예측의 에너지 점수가 바로 평균 이동 거리이므로, 정규화한 정지 예측은 항상 1이다. 결과를 읽을 때 1보다 작아야 "가만히 있다"보다 낫다.

## 비교한 네 방법

| 방법 | 후보 위치를 평가하는 방식 | 학습 범위 |
|---|---|---|
| iSSF Linear | 환경·이동 변수의 선형 결합과 상호작용 | 연구별 |
| iSSF MLP | 같은 변수를 MLP로 결합 | 연구별 |
| deepSSF | 주변 래스터 전체를 CNN으로 읽음 | 연구별 |
| MoveFormer | 과거 이동 기록을 트랜스포머로 요약, 종 정보 사용 | 모든 연구 |

기준선은 정지 예측과 상관 무작위 보행(correlated random walk, CRW)이다. CRW는 훈련 데이터의 보폭과 회전각 분포만 따르고 환경은 보지 않는다. CRW를 이기지 못했다면 환경 정보를 더 쓰고도 예측이 나아지지 않은 것이다.

## 같은 개체의 미래는 맞히고, 새로운 개체에서는 흔들린다

평가 분할은 두 가지다. 시간 분할은 훈련한 개체의 이후 기록으로, 개체 분할은 훈련에 없던 같은 집단의 다른 개체로 평가한다.

![집단·시간별 정규화 에너지 점수](/assets/img/posts/movebench/figure3-bottom.png){: w="800" }
_그림 3. 위는 시간 분할, 아래는 개체 분할. 낮을수록 좋고 가로 점선 1은 정지 예측이다. 논문 Figure 3 아래쪽._

시간 분할에서는 대부분의 방법이 CRW보다 낫고 deepSSF가 전체 1위, MoveFormer가 근소한 차이로 2위다. 개체 분할에서는 대부분이 CRW를 꾸준히 넘지 못한다. 가장 크게 무너지는 방법이 deepSSF다. 저자들은 deepSSF가 훈련 개체에만 통하는 환경 단서를 배웠다고 해석한다. 두 분할을 함께 보면 여러 연구를 묶어 학습하고 과거 기록을 쓰는 MoveFormer의 평균이 가장 좋다.

본문은 deepSSF가 새로운 개체에서 최하위라고 쓰지만, 그림의 전체 평균 패널에서는 iSSF MLP가 deepSSF보다 높다. 하락 폭이 가장 큰 방법과 점수가 가장 나쁜 방법은 구분해 읽어야 한다. 딥러닝이라고 선형 모형보다 낫지도 않다. iSSF Linear는 개체 분할에서 CRW와 비슷한 수준을 유지하지만, 같은 변수를 쓰는 iSSF MLP의 전체 평균은 두 분할 모두에서 대체로 그보다 나쁘다.

같은 종이라도 다른 집단으로 옮기면 더 어려워진다.

![같은 종의 다른 집단에서 평가한 결과](/assets/img/posts/movebench/figure5.png){: w="800" }
_그림 4. 실선은 같은 집단, 점선은 같은 종의 다른 집단에서 평가한 점수다. 세로축은 로그 눈금이다. 논문 Figure 5._

전체 평균에서 iSSF Linear와 deepSSF 모두 다른 집단에 적용하면 정지 예측인 1보다 나빠지고, 새에서 특히 심하다. 환경을 보지 않는 CRW(노란 점선)도 1을 넘으므로 이동 거리의 분포부터 집단마다 다르다. 두 모형은 그 CRW보다도 더 나빠서, 한 지역에서 배운 환경 선호가 다른 지역에서는 오히려 해가 될 수 있음을 보여 준다.

## 환경 변수는 많을수록 좋지 않다

열 개 연구만 모은 MoveBench-Mini에서 입력 변수를 바꿔 비교했다. 식생 지수와 고도처럼 흔히 쓰는 몇 개, AlphaEarth를 뺀 환경 변수 96개, AlphaEarth 64개, 160개 전부의 네 가지다.

![환경 변수 조합에 따른 에너지 점수](/assets/img/posts/movebench/figure3-top.png){: w="800" }
_그림 5. 방법별로 네 가지 변수 조합을 비교한 결과. 회색 점선은 CRW다. 논문 Figure 3 위쪽._

평균으로는 AlphaEarth만 쓴 경우가 가장 좋았고, 환경 변수를 더해도 대체로 나아지지 않았다. 선형 모형은 변수를 모두 넣으면 7일 예측이 크게 나빠진다. 학습된 위성 임베딩이 손으로 고른 변수를 대신할 가능성을 보여 주지만, 어떤 환경 요인이 이동을 이끌었는지 설명하기는 어려워진다. 예측이 목적인지 해석이 목적인지에 따라 선택이 갈린다.

## 확률은 아직 믿을 만큼 맞지 않는다

부록의 보정 곡선은 예측 분포가 말하는 확률과 실제 빈도를 비교한다. 90% 영역이라면 실제 위치가 90%의 경우에 그 안에 있어야 한다. 어느 방법도 모든 시간에서 잘 맞지 않는다. 대부분 낮은 확률의 영역에서는 실제보다 넓고, 높은 확률의 영역에서는 좁다. 새로운 개체에서는 더 나빠진다. 도로나 울타리의 영향을 판단할 때 "95% 영역 밖이니 괜찮다"고 말할 수 있는 단계는 아니다.

## 순위를 읽기 전에 볼 실험 설정

**시간 분할은 깨끗한 시험 세트가 아니다.** 부록 F에 따르면 학습 중 검증에 시간 분할의 시험 데이터를 썼고, 그 손실이 가장 낮은 체크포인트를 두 분할에서 평가했다. 시간 분할의 점수에는 체크포인트 선택의 이점이 들어 있다. 개체 분할과의 격차에도 이 효과가 섞여 있어, 격차 전부를 개체 간 일반화의 어려움으로 볼 수는 없다. 검증 세트를 훈련 구간에서 따로 떼어 낸 재실험이 필요하다.

**변수와 하이퍼파라미터도 시험 데이터에서 골랐다.** AlphaEarth를 고른 근거는 MoveBench-Mini의 두 시험 분할 점수이고, Mini의 연구들은 전체 벤치마크에 포함된다. 하이퍼파라미터도 Mini에서 정했다.

**예측 시점 이후의 관측이 일부 들어간다.** 토지 피복을 나타내는 Dynamic World는 기준 시각 앞뒤 15일의 중앙값을 쓰고, AlphaEarth는 그해의 연간 임베딩을 쓴다. 느리게 변하는 환경을 구름 없이 얻으려는 선택으로 이해할 수 있지만, 실시간 예보에 쓰려면 시각 $t$까지의 영상만으로 다시 구성해야 한다. AlphaEarth는 2017–2025년만 제공하므로 그 밖의 시기에는 가장 가까운 해의 값을 쓴다.

**예측 시간에는 폭이 있다.** 기록 간격이 연구마다 달라 목표 시각에 $\pm\Delta/2$의 오차를 허용한다. 7일 예측이라면 실제로는 3.5일에서 10.5일 뒤의 위치일 수 있다.

저자들은 기존 연구의 종과 지역 편향이 그대로 남아 있고, 평균 점수로 생태학적 결론을 내려서는 안 된다고 밝힌다. 전체 래스터는 6.8TB지만 필요한 변수와 연구만 내려받을 수 있고, 흔히 쓰는 변수만 담은 Mini는 약 20GB다.

새 모형을 만든다면 먼저 CRW와 iSSF Linear를 개체 분할에서 꾸준히 넘는지 확인하는 것이 좋은 출발점이다. 확산 모형으로 경로 전체를 표본으로 뽑는 [Diffuser](/posts/planning-with-diffusion-for-flexible-behavior-sy/) 같은 접근은 확률밀도를 계산하지 않아도 에너지 점수로 평가할 수 있다. MoveBench의 지표가 표본만 요구하므로, 지금까지 비교하기 어려웠던 생성 모형도 같은 표에 올릴 수 있다.
