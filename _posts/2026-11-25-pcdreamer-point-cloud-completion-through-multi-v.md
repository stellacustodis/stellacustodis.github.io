---
title: "PCDreamer: Point Cloud Completion Through Multi-view Diffusion Priors"
seo_title: "PCDreamer 논문 리뷰: 다중 시점 확산으로 점군 완성하기"
date: 2026-11-25 11:34:00 +0900
permalink: /posts/pcdreamer-point-cloud-completion-through-multi-v/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, 3d-vision, diffusion, multi-view]
description: "PCDreamer는 단일 시점의 깊이 관측에서 다중 시점 이미지를 생성하고, 그 형상 단서를 관측 점군과 융합한다. PCN과 ShapeNet에서 점군 완성 성능을 비교하고 생성 시점 간 불일치가 남는 사례를 살핀다."
related: [genpc-zero-shot-point-cloud-completion-via-3d-ge]
paper:
  authors: "Guangshun Wei, Yuan Feng, Long Ma, Chen Wang, Yuanfeng Zhou, Changjian Li"
  venue: "CVPR 2025"
  presentation: "Poster"
  institutions: ["Shandong University", "University of Edinburgh"]
  url: "https://gsw-d.github.io/PCDreamer/"
---

## 단일 시점에서 사라지는 대칭 부품과 얇은 지지대

자기 가림(self-occlusion)이 심하면 입력 점군에서 물체의 절반 이상이 빠질 수 있다. 의자 한쪽의 등받이 지지대가 가려지거나 램프 갓을 받치는 얇은 지지대가 보이지 않는 경우가 그 예다. 같은 관측에 들어맞는 완성 후보가 여러 개이므로, 입력 좌표에서 세밀한 특징을 뽑아도 가려진 부분의 형상을 하나로 정하기 어렵다.

PCN은 점 좌표를 직접 처리해 거친 형상에서 세부 점을 생성했고, CRA-PCN은 어텐션(attention)을 사용해 국소 구조의 생성을 개선했다. ViPC는 RGB 관측에서 보완 단서를 얻지만 실제 환경에서 부분 점군과 짝을 이루는 이미지를 확보하기 어렵다. SVDFormer는 부분 점군을 여러 시점의 깊이 이미지로 렌더링한다. 이때 렌더링할 수 있는 기하는 입력 점군에 담긴 범위에 한정된다. PCDreamer는 다중 시점 확산 사전 지식(multi-view diffusion prior)을 이용해 가려진 표면의 형상 후보를 만들고, 그 단서를 실제 관측 점군과 결합한다.

## 깊이 관측에서 출발해 여섯 시점의 깊이 단서를 만든다

입력 $P_{\mathrm{in}}\in\mathbb R^{N\times 3}$은 $N$개의 3차원 점으로 구성된 비균일 부분 점군이다. 목표는 전역 형상과 국소 구조를 보존하면서 $RN$개의 점을 갖는 조밀하고 균일한 출력 $P_r\in\mathbb R^{RN\times 3}$을 만드는 것이다. 여기서 $R$은 후단에서 기준점 하나당 생성하는 점의 개수다.

이 파이프라인에서 사용하는 다중 시점 생성기는 RGB를 입력으로 받으므로, 먼저 ControlNet으로 관측 시점의 깊이 이미지를 RGB 이미지로 변환한다. 논문은 ControlNet의 제어 강도를 1.0, 가이던스 스케일을 5.0으로 설정했다. Wonder3D는 카메라 자세가 부여된 여섯 시점의 이미지를 생성한다. Stable Video Diffusion을 사용한 변형인 SVD-MV는 고도각을 5도로 설정하고, 생성한 21프레임 중 고정된 여섯 프레임을 사용한다.

이후 DepthAnything으로 각 시점 $i$의 깊이 이미지 $I_d^i$를 추정하고, 이를 해당 카메라 자세 $I_{\mathrm{cam}}^i$와 짝지어 전달한다. 생성 깊이값은 $[0,1]$ 범위로 정규화한다. 깊이 이미지는 각 시점에서 보이는 표면의 2.5D 형상 단서를 제공한다. 생성된 표면이 시점마다 어긋날 수 있어, 후속 네트워크는 깊이 이미지와 카메라 자세를 특징으로 인코딩해 융합한다.

![다중 시점 이미지 생성과 점군 융합 및 정제 흐름](/assets/img/posts/pcdreamer-point-cloud-completion-through-multi-v/figure2.jpg){: w="800" }
_그림 2. 생성한 다중 시점 깊이와 관측 점군을 별도로 인코딩한다. 융합 모듈이 초기 점군을 만들고, 정제 모듈이 최종 점군을 생성한다._

## 패치 중심과 카메라 자세를 붙여 두 입력을 융합한다

점군 인코더는 부분 점군에서 $K$개의 시드점을 골라 고정 반경 $r$에 기반한 패치를 구성한다. 실험의 설정은 $K=128$, $r=0.2$다. $i$번째 패치 $P_{\mathrm{in}}^i$에서 DGCNN이 국소 형상 특징을 뽑고, 사인파 위치 인코딩 $\operatorname{Sins}$가 패치 중심 $P_{\mathrm{center}}^i$의 위치를 표현한다. 두 특징을 이어 붙인 패치별 입력을 트랜스포머 $T_P^e$로 처리한 뒤 평균 풀링을 적용하면 128차원 점군 특징 $\mathcal F_P$를 얻는다.

$$
\mathcal F_P =
\operatorname{AvgPool}\!\left(
T_P^e\!\left(
\operatorname{concat}\!\left(
\operatorname{DGCNN}(P_{\mathrm{in}}^i),
\operatorname{Sins}(P_{\mathrm{center}}^i)
\right)
\right)
\right).
\tag{1}
$$

이미지 인코더는 시점별 깊이 이미지 $I_d^i$를 ResNet으로 처리하고, 카메라 자세 $I_{\mathrm{cam}}^i$를 두 층의 다층 퍼셉트론(multilayer perceptron, MLP)으로 인코딩한다. 깊이 특징에 카메라 자세를 붙이면 트랜스포머 $T_I^e$가 서로 다른 방향에서 얻은 특징을 자세 정보와 함께 처리할 수 있다. 평균 풀링의 출력 $\mathcal F_I$ 역시 128차원이다. 식 (1)의 $i$는 점군 패치를, 식 (2)의 $i$는 이미지 시점을 가리킨다.

$$
\mathcal F_I =
\operatorname{AvgPool}\!\left(
T_I^e\!\left(
\operatorname{concat}\!\left(
\operatorname{ResNet}(I_d^i),
\operatorname{MLP}(I_{\mathrm{cam}}^i)
\right)
\right)
\right).
\tag{2}
$$

![부분 점군과 다중 시점 깊이 이미지의 인코더 구성](/assets/img/posts/pcdreamer-point-cloud-completion-through-multi-v/figure3.png){: w="700" }
_그림 3. 점군 분기는 패치 중심을, 이미지 분기는 카메라 자세를 위치 단서로 사용한다._

융합 모듈에서는 관측 점군의 특징이 쿼리(query)를 제공하고, 생성 이미지의 특징이 키(key)와 값(value)을 제공한다. 식 (3)의 $W^Q$, $W^K$, $W^V$는 각 역할에 맞는 학습 가능한 투영이다.

$$
Q=W^Q\mathcal F_P,\qquad
K=W^K\mathcal F_I,\qquad
V=W^V\mathcal F_I.
\tag{3}
$$

점군에서 만든 쿼리와 이미지에서 만든 키로 어텐션 점수를 계산한다. 점수를 $\sqrt{128}$로 나누고 소프트맥스를 적용해 이미지 값에 줄 가중치를 얻는다. 이 융합 특징 $\mathcal F_{\mathrm{fusion}}$을 세 층의 MLP에 전달하면 초기 점군 $P_c$가 나온다.

## 신뢰도로 거친 점을 걸러내고 기준점마다 오프셋을 더한다

생성 깊이 이미지의 시점 간 불일치와 네트워크의 근사 한계로 $P_c$에 잡음이나 국소적인 빈 영역이 생길 수 있다. 논문의 방법 절에서는 $P_c$의 각 점 좌표를 MLP로 인코딩하고 이미지 특징 $\mathcal F_I$를 이어 붙인다. 점과 다중 시점 특징 사이의 일관성 및 점들 사이의 일치도를 반영하기 위해 결합 특징의 자기 어텐션(self-attention) 점수를 평균하고 시그모이드를 적용한다. 신뢰도가 높은 75%를 남겨 중간 점군 $P_f$를 얻는다. 그림 2의 필터링 확대도에는 이 결합이 $\mathcal F_{\mathrm{fusion}}$과의 원소별 덧셈으로 그려져 있다.

방법 절에서는 $P_f$와 초기 점군 $P_c$를 병합한 뒤, 최원점 샘플링(farthest point sampling, FPS)으로 $N$개의 기준점을 골라 $P_{de}\in\mathbb R^{N\times3}$를 만든다고 설명한다. 그림 2에는 관측 점군에서 디코더로 이어지는 경로가 보이며, 필터링 절제 실험은 신뢰도가 높은 점을 입력과 합친다고 서술한다.

각 기준점에서 뽑은 128차원 특징에 $\mathcal F_{\mathrm{fusion}}$을 이어 붙이면 점당 256차원 특징이 된다. 식 (6)의 $\mathfrak{R}$은 이 $N\times256$ 표현을 $RN\times(256/R)$로 재배열한다. 이 재배열에는 $256/R$이 정수라는 조건이 따른다. 재배열 뒤의 단층 MLP는 각 행을 3차원 오프셋으로 변환한다.

$$
P_{\mathrm{offset}} =
\operatorname{MLP}\!\left(
\mathfrak{R}\!\left(
\operatorname{concat}\!\left(
\operatorname{MLP}(P_{de}),\mathcal F_{\mathrm{fusion}}
\right)
\right)
\right).
\tag{6}
$$

식 (6)의 출력을 기준점별로 묶으면 기준점 $j$에 대응하는 $R$개 오프셋 $\delta_{j,k}$를 얻는다. 좌표를 더할 때는 재배열에서 정해진 기준점과 오프셋의 대응을 유지한다. 이 덧셈을 1부터 시작하는 인덱스로 쓰면 다음과 같다.

```text
for j in 1..N:
    for k in 1..R:
        P_r[(j - 1) * R + k] ← P_de[j] + delta[j, k]
```

## 양방향 최근접 거리로 초기 점군과 최종 점군을 학습한다

식 (7)의 $X$와 $Y$는 비어 있지 않은 3차원 점 집합이다. 챔퍼 거리(Chamfer distance, CD)의 첫 항은 $X$의 각 점에서 $Y$의 최근접점까지의 제곱 거리를 평균한다. 둘째 항은 방향을 뒤집는다. $X$를 예측, $Y$를 정답으로 두면 첫 항은 예측 점이 가장 가까운 정답 점에서 얼마나 벗어났는지를, 둘째 항은 정답의 각 부분을 예측 점군이 얼마나 가까이 덮는지를 반영한다.

$$
\mathcal L_{\mathrm{CD}}(X,Y)=
\frac{1}{|X|}\sum_{x\in X}\min_{y\in Y}\|x-y\|_2^2+
\frac{1}{|Y|}\sum_{y\in Y}\min_{x\in X}\|x-y\|_2^2.
\tag{7}
$$

저자들은 잡음과 이상점의 영향을 다루기 위해 두 방향의 평균을 합친 뒤 역쌍곡코사인(arcosh)을 적용한 쌍곡 챔퍼 거리(hyperbolic Chamfer distance, HyperCD)를 사용한다. CD는 비음수이므로 $1+\mathcal L_{\mathrm{CD}}$는 arcosh의 실수 정의역에 놓인다.

$$
\mathcal L_{\mathrm{HCD}}(X,Y)=
\operatorname{arcosh}\!\left(1+\mathcal L_{\mathrm{CD}}(X,Y)\right).
\tag{8}
$$

정답 점군을 $G$라 하면, 학습 손실은 초기 점군과 최종 점군에 대한 두 HyperCD 항의 합이다. 첫 항은 융합 모듈이 만드는 거친 형상을 직접 감독하고, 둘째 항은 정제와 오프셋 예측을 거친 결과를 감독한다.

$$
\mathcal L =
\mathcal L_{\mathrm{HCD}}(P_c,G)+
\mathcal L_{\mathrm{HCD}}(P_r,G).
\tag{9}
$$

## PCN과 ShapeNet-55에서 달라진 지표별 순위

PCN 실험에서는 정답 메시(mesh)의 단위 구면상 $+z$축 방향에 고정 시점을 두고 깊이 이미지를 얻었다. 이를 역투영해 2,048점의 부분 점군을 만들고, 메시 표면에서 16,384점을 균일하게 샘플링해 정답으로 사용했다. PCN에서 구성한 표본은 30,974개이며, 55개 범주를 포함한 ShapeNet-55에도 같은 구성 절차를 적용했다. 비교 대상 점군 완성 네트워크는 재구성한 데이터에서 각 방법의 기본 설정으로 새로 학습했다.

저자들은 두 데이터셋에서 각각 NVIDIA 4090 GPU 네 장으로 PCDreamer를 300에폭 학습했다. 배치 크기는 24, Adam의 초기 학습률은 $10^{-4}$다. PCN에서는 40에폭마다 학습률에 0.7을, ShapeNet-55에서는 2에폭마다 0.98을 곱했다. 평가에서 PCN은 $\ell^1$ CD, ShapeNet-55와 ShapeNet-34는 $\ell^2$ CD를 사용한다. 이하 표의 CD는 원문과 같이 $10^3$을 곱한 값이다. CD와 밀도 인식 챔퍼 거리(density-aware Chamfer distance, DCD)는 낮을수록, F1@1%는 높을수록 좋다.

PCN의 표 1에서 Wonder3D 변형이 세 평균 지표 모두 가장 좋은 값을 보였다. 램프에서는 CRA-PCN의 CD가 더 낮았다. 저자들은 지지대가 꺾이거나 휜 램프에서 생성 시점 간 불일치와 완성 정확도 저하를 관찰했다.

| 모델 | Lamp CD ↓ | 평균 CD ↓ | 평균 DCD ↓ | F1@1% ↑ |
|---|---:|---:|---:|---:|
| SVDFormer | 5.64 | 6.61 | 0.534 | 0.848 |
| CRA-PCN | 5.46 | 6.56 | 0.537 | 0.846 |
| PCDreamer · SVD-MV | 5.66 | 6.52 | 0.531 | 0.856 |
| PCDreamer · Wonder3D | 5.64 | 6.49 | 0.518 | 0.859 |

![PCN에서 부분 점군과 대표 깊이 이미지 및 완성 결과 비교](/assets/img/posts/pcdreamer-point-cloud-completion-through-multi-v/figure4.jpg){: w="800" }
_그림 4. 두 번째 열은 생성된 다중 시점 깊이 이미지 가운데 대표 시점이다. 첫 행은 비행기 날개 양쪽의 대칭 엔진을 복원한 결과를 비교한다._

ShapeNet-55의 표 2는 전체 55개 범주 중 대표 10개 범주의 CD를 보여준다. 아래에 옮긴 Mailbox는 CD 차이가 뚜렷한 범주다. 두 PCDreamer 변형은 SVDFormer보다 평균 CD와 DCD가 낮았고, F1@1%에서는 SVDFormer가 앞섰다. 저자들은 학습 중 간헐적인 NaN을 관찰해 SeedFormer 계열을 이 비교에서 제외했다.

| 모델 | Mailbox CD ↓ | 평균 CD ↓ | 평균 DCD ↓ | F1@1% ↑ |
|---|---:|---:|---:|---:|
| SVDFormer | 0.76 | 0.938 | 0.621 | 0.447 |
| PCDreamer · SVD-MV | 0.61 | 0.907 | 0.559 | 0.408 |
| PCDreamer · Wonder3D | 0.60 | 0.895 | 0.569 | 0.418 |

단일 RGB에서 3D 형상을 만드는 One-2-3-45++와 Craftsman도 정성 비교에 포함됐다. 두 모델에는 ControlNet으로 만든 RGB를 입력하고, 생성한 3D 형상에서 포아송 디스크 샘플링(Poisson disk sampling)으로 점군을 얻었다. 원문 그림 6에서 두 방법은 물체의 전체 윤곽을 복원하는 과정에서 의자 등받이와 비행기의 대칭 엔진 일부를 놓쳤다.

## ShapeNet-34에서 처음 보는 범주의 완성 성능

ShapeNet-34에서는 같은 데이터 구성 절차를 적용하고 학습에 사용한 34개 범주와 학습에 포함되지 않은 21개 범주를 나누어 평가했다. 미관측 범주에서 두 PCDreamer 변형은 두 비교 모델보다 CD와 DCD가 낮았으며, 그중 SVD-MV 변형의 두 거리 지표가 가장 낮았다. 미관측 범주의 F1@1%는 Wonder3D 변형이 가장 높았고, SVDFormer의 점수는 두 PCDreamer 변형 사이에 놓였다.

| 모델 | 관측 CD ↓ | 관측 DCD ↓ | 관측 F1@1% ↑ | 미관측 CD ↓ | 미관측 DCD ↓ | 미관측 F1@1% ↑ |
|---|---:|---:|---:|---:|---:|---:|
| SVDFormer | 0.839 | 0.625 | 0.402 | 1.129 | 0.617 | 0.348 |
| CRA-PCN | 0.818 | 0.591 | 0.387 | 1.277 | 0.601 | 0.317 |
| PCDreamer · SVD-MV | 0.765 | 0.562 | 0.396 | 1.040 | 0.574 | 0.339 |
| PCDreamer · Wonder3D | 0.758 | 0.573 | 0.403 | 1.094 | 0.582 | 0.352 |

## PCN에서 깊이 특징과 신뢰도 필터링을 각각 바꿔 본 결과

PCN에서 입력 분기를 제거한 표 4의 실험에서는 생성 깊이만 쓴 모델이 부분 점군만 쓴 모델보다 세 지표에서 성능이 낮았다. 두 입력을 함께 사용했을 때는 부분 점군만 사용한 경우보다 세 지표가 모두 개선됐다. 부분 관측이 완성의 기준을 제공하고, 생성 뷰가 관측만으로 부족한 단서를 보완하는 설계와 일치하는 결과다. 표 5는 부분 점군을 유지한 채 이미지 분기의 입력을 바꾼 비교다. 이미지 분기에 깊이만 넣었을 때 세 지표가 가장 좋았다. 저자들은 ControlNet으로 생성한 RGB에 간혹 나타나는 비현실적인 표현과 불일치를 그 이유로 제시했다.

| 비교 | 조건 | 평균 CD ↓ | 평균 DCD ↓ | F1@1% ↑ |
|---|---|---:|---:|---:|
| 기준 · 표 4·5·6·8 | 부분 점군과 다중 시점 깊이, 25% 필터링 | 6.49 | 0.518 | 0.858 |
| 입력 조합 · 표 4 | 다중 시점 깊이만 | 17.69 | 0.823 | 0.401 |
| 입력 조합 · 표 4 | 부분 점군만 | 6.91 | 0.534 | 0.840 |
| 이미지 표현 · 표 5 | 이미지 분기에 다중 시점 RGB만 사용 | 6.63 | 0.530 | 0.851 |
| 이미지 표현 · 표 5 | 이미지 분기에 다중 시점 RGB와 깊이 사용 | 6.59 | 0.535 | 0.851 |
| 필터링 유무 · 표 6 | 신뢰도 필터링 제거 | 6.76 | 0.525 | 0.845 |
| 제거 비율 · 표 8 | 12% 제거 | 6.92 | 0.533 | 0.840 |
| 제거 비율 · 표 8 | 50% 제거 | 6.47 | 0.530 | 0.857 |

신뢰도 필터링을 적용한 기준 설정은 필터링을 제거한 설정보다 세 지표에서 앞섰다. 제거 비율을 높이면 잡음과 함께 형상에 필요한 점도 사라질 수 있다. 실험에서는 50% 제거에서 평균 CD가 가장 낮았고, 논문이 채택한 25% 제거에서 평균 DCD와 F1@1%가 가장 좋았다.

## SVD-MV의 뷰 수 실험과 이어폰의 시점 불일치

뷰 수 실험에서는 SVD-MV가 생성한 21프레임을 후보로 삼아, 설정마다 지정된 개수의 뷰를 무작위로 선택해 별도로 학습했다. 표 7의 네 설정 중 여섯 뷰가 세 지표에서 가장 좋았다. 저자들은 뷰가 적으면 물체를 덮는 범위가 좁고, 충분히 덮은 뒤 뷰를 추가하면 네트워크 파라미터가 늘어도 성능 개선이 작다고 설명한다.

| 사용한 뷰 수 | 평균 CD ↓ | 평균 DCD ↓ | F1@1% ↑ |
|---:|---:|---:|---:|
| 2 | 6.65 | 0.542 | 0.842 |
| 4 | 6.64 | 0.539 | 0.848 |
| 6 | 6.52 | 0.531 | 0.856 |
| 8 | 6.62 | 0.536 | 0.846 |

원문 그림 9의 이어폰은 단일 시점에서 드러난 정보가 적고, 가느다란 구조가 생성 깊이 이미지마다 달랐다. 이 사례에서는 PCDreamer와 그림에 나온 비교 방법 모두 형상 완성에 실패했다.
