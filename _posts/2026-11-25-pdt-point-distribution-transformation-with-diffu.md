---
title: "PDT: Point Distribution Transformation with Diffusion Models"
seo_title: "PDT 논문 리뷰: 확산 모델로 점의 분포를 원하는 구조로 바꾸기"
date: 2026-11-25 12:00:52 +0900
permalink: /posts/pdt-point-distribution-transformation-with-diffu/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, diffusion-models, remeshing, skeletal-rigging]
description: "PDT는 표면 참조점으로 역확산을 조건화해 메시 키포인트, 골격 관절, 의류 특징선을 점 집합으로 생성한다. 최근접 대응과 지수형 잡음 스케줄이 점의 배치에 어떤 역할을 하는지 세 과제의 실험으로 살펴본다."
related: [ddpm, dit]
paper:
  authors: "Jionghao Wang, Cheng Lin, Yuan Liu, Rui Xu, Zhiyang Dou, Xiaoxiao Long, Haoxiang Guo, Taku Komura, Wenping Wang, and Xin Li"
  venue: "SIGGRAPH 2025"
  institutions: ["Texas A&M University", "The University of Hong Kong", "The Hong Kong University of Science and Technology", "Nanjing University", "Skywork AI"]
  url: "https://doi.org/10.1145/3721238.3730717"
---

## 표면 참조점과 목표 구조의 최근접 대응

같은 형상의 점 구름(point cloud)을 입력해도 메시 단순화에는 표면 키포인트(surface keypoint)가, 캐릭터 리깅에는 형상 내부의 골격 관절(skeletal joint)이 필요하다. 점 구름을 전역 특징으로 요약해 구조 좌표를 회귀하는 접근에서는 각 출력점과 입력 표면의 대응을 명시하기 어렵다. PDT는 표면점 분포를 학습한 Geometry Distributions의 접근을 조건부 분포 변환으로 확장한다. 표면에서 뽑은 참조점마다 하나의 확산 궤적을 연결하고, 가우시안(Gaussian) 잡음에서 출발한 좌표를 그 참조점에 대응하는 구조 위치로 옮긴다. 의류의 봉제선과 경계를 따라 점을 배치하는 데도 같은 구성을 사용한다.

입력 표면 분포 $p_S$에서 샘플링한 $N$개의 참조점을 $P_{\mathrm{ref}}=\{p_{\mathrm{ref}}^i\}_{i=1}^N$이라 하자. 학습할 때 매칭 함수 $F\colon\mathbb R^3\to\mathbb R^3$는 각 참조점 $p_{\mathrm{ref}}^i$에 정답 구조에서 가장 가까운 점 $p_{\mathrm{target}}^i$를 배정한다. 여러 참조점이 같은 정답 꼭짓점이나 관절을 공유할 수 있으므로, 목표 좌표 배열에 $N$개의 행이 있어도 고유한 구조 위치는 더 적을 수 있다.

잡음 제거(denoising) 과정에서 $i$번째 좌표는 계속 $i$번째 참조점과 대응한다. 참조점을 재정렬할 때 함께 처리하는 목표 좌표나 확산 상태에도 같은 순열을 적용하면 이 관계가 유지된다. 생성된 키포인트는 임계값을 기준으로 군집화해 가까운 좌표를 묶는다.

## PVCNN의 점별 특징과 DiT의 시간 조건

$X_0\in\mathbb R^{N\times3}$는 참조점 순서대로 쌓은 목표 좌표 배열이다. $X_t$와 잡음 $\epsilon$도 같은 크기를 가지며, 각 행은 한 점에 대응한다. 잡음 제거 확산 확률 모델(denoising diffusion probabilistic model, DDPM)에서 $t=1,\ldots,T$는 확산 스텝이고 $\beta_t$는 해당 스텝의 순방향 잡음 분산이다. $\alpha_t=1-\beta_t$, $\bar\alpha_t=\prod_{s=1}^t\alpha_s$로 두면 식 (1)을 사용해 중간 스텝을 거치지 않고 $X_t$를 직접 샘플링할 수 있다. $I$는 좌표 배열을 펼쳤을 때의 항등행렬이다.

$$
X_t=\sqrt{\bar\alpha_t}\,X_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
\qquad\text{(1)}
$$

첫 항은 목표 좌표에 남아 있는 신호이고, 둘째 항의 계수는 누적 잡음의 표준편차다. $X_0$가 주어졌을 때 $X_t$의 공분산은 $(1-\bar\alpha_t)I$다. $\bar\alpha_t$가 작아질수록 목표 좌표의 기여는 줄고 공분산은 $I$에 가까워진다. 학습에서는 최근접 대응으로 구성한 목표 좌표에 이 식으로 잡음을 더한다. 추론에서는 표준 가우시안에서 $X_T$를 뽑고, 잡음 예측기 $\boldsymbol\epsilon_\theta(X_t,t,P_{\mathrm{ref}})$로 참조점에 조건화한 역확산을 수행한다.

점-복셀 합성곱 신경망(Point Voxel CNN, PVCNN)은 참조점의 국소 기하를 추출한다. 출력 $F_{\mathrm{ref}}\in\mathbb R^{N\times C}$의 각 행은 참조점 하나의 $C$차원 특징이다. 학습 가능한 위치 임베딩은 3차원 좌표를 $C$차원 위치 특징 $F_{\mathrm{pos}}$로 바꾼다. 두 특징을 더한 $F_{\mathrm{in}}=F_{\mathrm{ref}}+F_{\mathrm{pos}}$가 확산 트랜스포머(diffusion transformer, DiT)의 입력 토큰이다. 자기 어텐션(self-attention)은 점 사이에 정보를 전달하고, 순방향 신경망(feed-forward network, FFN)은 각 점의 특징을 개별적으로 변환한다. 두 경로의 적응형 층 정규화와 스케일·시프트 연산은 $C$차원 시간 임베딩을 조건으로 받는다.

그림 2는 ‘Noise’를 3D 위치 임베딩에 연결한다. 논문 §3.3의 모델 설명은 위치 임베딩의 입력을 참조점 좌표로 명시한다.

![점별 참조 특징과 시간 조건을 사용하는 PDT 구조](/assets/img/posts/pdt-point-distribution-transformation-with-diffu/fig2.jpg){: w="800" }
_그림 2. PVCNN의 참조점 특징과 위치 특징을 더한 토큰을 시간 임베딩과 함께 DiT에 전달한다._

## 지수형 잡음 스케줄과 표면 거리 보정

여러 점이 같은 꼭짓점에 모여야 하는 리메싱에서는 역확산 후반의 작은 좌표 오차도 임계값 기반 군집화에 영향을 준다. 저자들은 기존 스케줄에서 생성점이 목표 꼭짓점 주변에 퍼지는 현상을 관찰하고, 작은 $t$ 구간의 $\beta_t$를 낮춘 지수형 스케줄을 사용했다. 식 (1)에서 이 구간의 $\beta_t$가 작을수록 $\bar\alpha_t$가 크게 유지돼 목표 좌표에 더 적은 잡음이 섞인다. 순방향 과정의 마지막에서는 추론의 시작 분포인 표준 가우시안에 가까워지도록 큰 $\beta_t$를 쓴다. 저자들이 사용한 끝점은 $\beta_{1000}=0.1$이며, 전체 스케줄을 적용한 마지막 잡음 계수는 $\sqrt{1-\bar\alpha_{1000}}\approx0.9998$이었다.

표면 키포인트 실험에서는 같은 구조의 모델을 선형, 웜업(warmup), 지수형 스케줄로 각각 학습하고 나머지 실험 설정을 동일하게 유지했다. 그림 5의 선형과 웜업 설정에서는 목표 위치 주변에 점이 퍼진 영역이 남았다. 지수형 설정에서는 점이 더 조밀하게 모였고, 임계값 처리 후 남은 군집도 더 적었다.

![세 잡음 스케줄의 역확산 진행 비교](/assets/img/posts/pdt-point-distribution-transformation-with-diffu/fig5.jpg){: w="700" }
_그림 5. 선형, 웜업, 지수형 스케줄로 학습한 모델의 표면 키포인트 생성 과정._

알고리즘 1의 기본 DDPM 갱신에서 $\sigma_t$는 역확산 스텝의 잡음 계수다. 마지막 $t=1$에서는 $z$가 영배열이므로 추가 가우시안 잡음이 사라진다. 기하 보정을 적용하기 전의 기본 갱신을 의사코드로 쓰면 다음과 같다.

```text
X[T] ← 표준 가우시안에서 뽑은 N×3 좌표
for t = T, ..., 1:
    e ← 현재 좌표 X[t], 시간 t, 참조점 P_ref를 조건으로 예측한 잡음
    z ← t > 1이면 표준 가우시안에서 뽑은 N×3 배열, t = 1이면 영배열
    X[t−1] ← (X[t] − (1 − α[t]) * e / sqrt(1 − α_bar[t])) / sqrt(α[t]) + σ[t] * z
return X[0]
```

샘플링 그래디언트 조정(sampling gradient adjustment, SGA)은 추론 중 각 기본 갱신을 기하 제약에 따라 보정한다. 표면 키포인트를 생성할 때는 현재 스텝에서 추정한 깨끗한 좌표 $\hat x_0$마다 입력 메시 $\mathcal M$ 위의 최근접점 $c$를 찾는다. 알고리즘 1은 기본 갱신의 잡음 예측기에 참조점 $P_{\mathrm{ref}}$를 명시한다. 같은 알고리즘의 $\hat x_0$ 추정식에는 현재 상태와 시간 스텝만 인수로 적혀 있다. 보정의 기준은 두 점 사이의 제곱 거리 $\|\hat x_0-c\|_2^2$이며, 스텝 크기 $\rho$로 보정량을 조절한다. 이 스칼라 거리에서 좌표 보정 벡터를 얻는 미분 경로는 알고리즘에 명시돼 있지 않다.

내부 관절에는 표면 법선의 반대 방향을 이용해 형상의 중심축(medial axis) 쪽으로 유도하는 선택지를 제시한다. 논문의 그림 6에서 SGA를 적용한 키포인트는 표면 이탈이 줄었고, 관절은 중심축에 더 가까이 배치됐다.

## 과제별 데이터셋과 DiT 학습 설정

세 과제에는 같은 변환 구조를 쓰고 과제마다 별도의 모델을 학습했다. 추론에는 DDPM 잡음 제거 1,000스텝을 사용했다. 표의 입력점 수는 형상 하나의 표면에서 균일하게 샘플링한 점의 수다.

| 과제 | 데이터셋 | 학습 / 테스트 샘플 | 입력점 수 | DiT 층 / 어텐션 헤드 / 은닉 차원 | 학습 자원 |
|---|---|---:|---:|---:|---|
| 표면 키포인트와 리메싱 | Objaverse | 약 80,000 / 약 500 | 8,192 | 24 / 12 / 768 | NVIDIA A6000 8장, 약 7일 |
| 골격 관절 예측 | ModelsResource RigNetv1 | 2,163 / 270 | 2,048 | 8 / 8 / 512 | NVIDIA 3090 2장, 약 2일 |
| 의류 특징선 추출 | GarmentCode | 9,000 / 1,000 | 2,048 | 8 / 8 / 512 | NVIDIA 3090 2장, 약 2일 |

Objaverse에서는 아티스트가 설계한 원본 메시 구조를 보존하고, 꼭짓점이 8,192개를 넘거나 품질이 낮은 메시를 제외했다. RigNetv1에는 사람형과 동물형을 포함한 관절 캐릭터가 들어 있다. GarmentCode 실험은 봉제 패턴이 짝지어진 합성 맞춤 의류에서 무작위로 뽑은 부분집합을 사용했다.

## 키포인트를 위치 제약으로 쓰는 QEM 리메싱

리메싱(remeshing)에서는 PDT가 배치할 꼭짓점을 제안한다. 예측한 키포인트를 입력 메시에서 가장 가까운 표면 삼각형 꼭짓점에 투영하고, 그 위치를 제약으로 넣어 이차 오차 척도(Quadric Error Metrics, QEM) 기반 단순화를 수행한다. 표 1의 기하 지표는 입력 메시와 단순화한 메시의 표면에서 각각 8,192점을 균일하게 추출해 계산하고 테스트셋에서 평균했다. CD는 챔퍼 거리(Chamfer Distance), MMD는 논문에서 Maximum Mean Discrepancy로 표기한 지표, COV는 커버리지(Coverage), 1-NNA는 1-최근접 이웃 정확도(1-Nearest Neighbor Accuracy)다. 꼭짓점 수와 면 수는 결과 메시의 복잡도를 나타낸다.

| 방법 | CD ($\times10^{-2}$) ↓ | MMD ($\times10^{-2}$) ↓ | COV ↑ | 1-NNA ↓ | 꼭짓점 수 | 면 수 |
|---|---:|---:|---:|---:|---:|---:|
| QEM | 3.11 | 1.22 | **0.56** | **0.56** | 103 | 203 |
| Blender | 5.62 | 1.39 | 0.47 | 0.83 | 275 | 543 |
| Spectral | 4.50 | 1.20 | 0.51 | 0.74 | 269 | 546 |
| CWF | 5.52 | 2.12 | 0.52 | 0.69 | 124 | 250 |
| PDT | **2.82** | **1.10** | 0.53 | 0.72 | 106 | 201 |

QEM과 PDT의 결과는 꼭짓점 수와 면 수가 비슷했다. PDT는 표에서 CD와 MMD가 가장 낮았다. QEM은 COV가 가장 높았고, 1-NNA는 논문 표의 화살표가 가리키는 방향으로 가장 낮았다.

![PDT의 꼭짓점 제안, 방법별 리메싱 결과, 입력 메시](/assets/img/posts/pdt-point-distribution-transformation-with-diffu/fig10.jpg){: w="700" }
_그림 10. 왼쪽은 PDT가 제안한 꼭짓점 위치, 가운데는 방법별 단순화 결과, 오른쪽 끝은 입력 메시다._

표 2의 사용자 평가에서는 24명이 대표 메시 8개에 대해 PDT, QEM, CWF, Spectral의 결과를 비교했다. 아래는 날카로운 특징 보존 항목의 방법별 선호율이다.

| 평가 항목 | CWF | QEM | Spectral | PDT |
|---|---:|---:|---:|---:|
| 날카로운 특징 보존 | 14.1% | 15.1% | 1.0% | **69.8%** |

저자들은 아티스트가 만든 메시와의 유사성과 전반적인 시각적 선호에서도 PDT가 가장 많이 선택됐다고 보고했다.

## 내부 관절 예측의 정밀도와 재현율

관절 예측에서는 캐릭터 표면을 샘플링한 점으로부터 무릎이나 발목처럼 형상 내부의 관절 위치를 생성한다. 관절 간 챔퍼 거리(CD-J2J)는 예측 관절에서 가장 가까운 정답 관절까지의 거리와 그 반대 방향의 거리를 함께 평가한다. 교집합 대 합집합 비율(Intersection over Union, IoU)은 헝가리안 매칭(Hungarian matching)으로 대응시킨 관절 중 거리 허용치 0.1을 만족하는 매치를 기준으로 계산한다. 정밀도(precision)는 예측 관절 중 허용치 안에서 매칭된 비율이고, 재현율(recall)은 정답 관절을 기준으로 같은 비율을 계산한다.

| 방법 | CD-J2J ($\times10^{-3}$) ↓ | IoU ↑ | 정밀도 ↑ | 재현율 ↑ |
|---|---:|---:|---:|---:|
| Pinocchio | 9.01 | 53.0% | 72.1% | 64.6% |
| RigNet | 7.62 | 47.0% | 70.4% | 60.7% |
| PDT | **6.24** | **57.5%** | **84.8%** | **65.2%** |

표 3에서 PDT는 네 지표 모두 비교군보다 좋은 값을 기록했다. Pinocchio 대비 정밀도는 12.7%p 높았고, 재현율은 0.6%p 높았다.

![PDT, Pinocchio, RigNet의 골격 관절 예측과 정답 위치](/assets/img/posts/pdt-point-distribution-transformation-with-diffu/fig4.jpg){: w="700" }
_그림 4. 캐릭터별 관절 예측을 아래쪽 정답 행과 비교한 사례._

파라미터 수가 더 많은 PVCNN 기반 직접 예측 모델(feedforward baseline)은 골격 관절을 평균 56.9개 예측했다. 정답 관절은 평균 20.8개였다. 리메싱에서도 이 모델은 키포인트를 평균 700개 과다하게 예측했다. 이 비교에서는 예측기 구조와 반복 잡음 제거 과정이 함께 달라진다. 스케줄의 영향은 그림 5에서 같은 구조의 모델을 스케줄별로 학습한 비교에서 볼 수 있다.

## 입력 표면점 밀도에 따른 의류 특징선

의류의 특징선(feature line)은 패턴을 잇는 봉제선이나 의류의 경계를 나타낸다. PDT는 표면 샘플을 대응하는 특징선 위의 위치로 옮겨 연속 경로를 점 집합으로 근사한다. 그림 11은 정답 특징선 점 2,048개를 사용해 학습한 모델에 2,048개, 4,096개, 8,192개의 표면점을 각각 입력한 정성 비교다. 그림에 나온 의류에서는 학습 때보다 입력을 조밀하게 샘플링해도 봉제선과 경계의 형태가 유지됐다.

![입력 표면점 수에 따른 의류 특징선과 정답 점 집합](/assets/img/posts/pdt-point-distribution-transformation-with-diffu/fig11.jpg){: w="700" }
_그림 11. 위에서부터 표면점 8,192개, 4,096개, 2,048개를 입력한 결과와 정답 특징선 점 집합이다._

그림은 Wang 외의 논문에서 가져왔다. [논문 원문](https://doi.org/10.1145/3721238.3730717) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
