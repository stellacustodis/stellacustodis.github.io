---
title: "Generating Images of Rare Concepts Using Pre-trained Diffusion Models"
seo_title: "SeedSelect 논문 리뷰: 초기 노이즈를 골라 희귀 개념 이미지 생성"
date: 2026-11-26 07:58:36 +0900
permalink: /posts/generating-images-of-rare-concepts-using-pre-tra/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, long-tail, seed-optimization, data-augmentation]
description: "SeedSelect는 참조 이미지로 Stable Diffusion의 초기 노이즈를 최적화한다. 희귀 개념의 클래스 일치도를 높이면서 ImageNet의 FID와 다양성 지표에서 기본 모델에 가까운 값을 기록했다."
related: [ldm, ddpm]
paper:
  authors: "Dvir Samuel, Rami Ben-Ari, Simon Raviv, Nir Darshan, Gal Chechik"
  venue: "AAAI 2024"
  institutions: ["Bar-Ilan University", "OriginAI", "NVIDIA"]
---

## LAION2B 빈도 하위 25%에서 떨어지는 클래스 일치도

Stable Diffusion에 공중전화나 산소 마스크처럼 학습 데이터에서 드물게 등장하는 개념을 입력하면, 외관이 자연스러운 이미지도 프롬프트의 목표 클래스를 빗나갈 수 있다. 저자들은 LAION2B 이미지 캡션에서 명사구를 추출하고, 등장 빈도에 따라 ImageNet의 1,000개 클래스를 정렬했다. Stable Diffusion에 클래스 이름을 프롬프트로 주고 클래스당 100장을 생성한 뒤, 균형 잡힌 ImageNet 데이터로 학습한 분류기가 생성 이미지를 목표 클래스로 판별하는 비율을 측정했다. 분류 정확도는 빈도 하위 25%에서 특히 크게 떨어졌다. 이 구간에는 LAION2B에서 수천 번 관찰된 개념도 있었다.

저자들은 흔한 개념을 올바르게 생성하는 초기 노이즈 영역은 넓고, 희귀 개념을 올바르게 생성하는 영역은 좁다는 가설을 세웠다. 빈도 분석이 측정한 것은 클래스 등장 빈도와 생성 충실도(faithfulness)의 관계다. SeedSelect는 이 가설을 바탕으로 같은 클래스의 참조 이미지를 활용해 초기 노이즈를 탐색한다. 그림 2에서 빈도 하위 25% 클래스의 평균 분류 정확도는 기본 Stable Diffusion이 52.2%, SeedSelect가 76.1%였다.

![LAION2B 등장 빈도로 정렬한 ImageNet 클래스별 합성 이미지 분류 정확도](/assets/img/posts/generating-images-of-rare-concepts-using-pre-tra/figure2.png){: w="700" }
_그림 2. 빨간색은 기본 Stable Diffusion, 파란색은 SeedSelect다. 오른쪽 점선은 빈도 하위 사분위에 속한 클래스의 평균 정확도를 나타낸다._

참조 이미지를 사용하는 방법들은 생성 과정의 서로 다른 지점에 개입한다. Real Guidance(RG)는 참조 이미지에 노이즈를 더해 디노이징을 시작하고, Real Filtering(RF)은 참조 이미지의 특징을 기준으로 생성 결과를 선별한다. 클래스별 미세조정은 생성기 가중치를 갱신한다. SeedSelect는 생성 결과를 참조 이미지와 비교한 손실을 초기 노이즈까지 역전파해 같은 클래스의 새 이미지를 생성할 시작점을 찾는다.

## CLIP 의미 중심과 VAE 잠재 평균이 정하는 시드 손실

목표 개념을 지정하는 프롬프트를 $y$, 해당 개념의 참조 이미지 $k$장을 $I^1,\ldots,I^k$로 둔다. 논문은 방법을 설명하며 일반적인 참조 수로 3~5장을 제시한다. $z_T^G$는 생성의 시작점인 초기 노이즈 텐서이고, $z_0^G$는 $y$를 조건으로 디노이징을 마친 공간 잠재 코드다. 변분 오토인코더([VAE](/posts/auto-encoding-variational-bayes/))의 디코더 $\mathcal{D}$가 $z_0^G$를 이미지 $I^G=\mathcal{D}(z_0^G)$로 변환한다. SeedSelect는 모델 가중치를 고정한 채 $z_T^G$만 갱신한다.

![생성 이미지와 잠재 표현을 참조 이미지와 비교하는 SeedSelect](/assets/img/posts/generating-images-of-rare-concepts-using-pre-tra/figure3.png){: w="700" }
_그림 3. 공중전화 생성 예시에서 CLIP 특징은 의미 손실에, VAE 잠재 코드는 외관 손실에 쓰인다._

[CLIP](/posts/transferable-visual-models-from-natural-language/) 이미지 인코더로 참조 이미지의 특징 벡터 $v^1,\ldots,v^k$와 생성 이미지의 특징 벡터 $v^G$를 얻는다. 참조 벡터의 산술평균을 $\mu_v$로 두면, 식 (1)의 의미 손실은 생성 벡터와 참조 집합의 중심 사이의 유클리드 거리 $\operatorname{dist}_v$다.

$$
\mathcal{L}_{\mathrm{Semantic}}
= \operatorname{dist}_v(\mu_v,v^G)
\tag{1}
$$

외관 손실은 디코딩 전의 공간 잠재 코드에 적용한다. VAE 인코더를 $\mathcal{E}$, $i$번째 참조 잠재 코드를 $z^i=\mathcal{E}(I^i)$로 두면, $\operatorname{dist}_z$는 같은 위치의 잠재 원소 사이 평균제곱오차(MSE)다. 식 (2)는 이 오차를 참조 이미지별로 계산한 뒤 $k$장에 대해 평균한다.

$$
\mathcal{L}_{\mathrm{Appearance}}
= \frac{1}{k}\sum_{i=1}^{k}\operatorname{dist}_z(z^i,z_0^G)
\tag{2}
$$

식 (2)의 MSE를 전개하면 생성 잠재에 작용하는 기울기를 확인할 수 있다. 참조 잠재의 평균을 $\bar z=\frac{1}{k}\sum_{i=1}^{k}z^i$라 두고 $z^i-z_0^G$를 $(z^i-\bar z)+(\bar z-z_0^G)$로 분해한다. 참조별 편차 $z^i-\bar z$의 합이 0이므로 제곱을 전개할 때 교차항이 사라진다.

$$
\mathcal{L}_{\mathrm{Appearance}}
= \operatorname{dist}_z(\bar z,z_0^G)
+ \frac{1}{k}\sum_{i=1}^{k}\operatorname{dist}_z(z^i,\bar z)
$$

두 번째 항은 참조 집합을 고정하면 상수다. 외관 손실이 생성 잠재에 주는 기울기는 생성 잠재와 참조 잠재 평균의 차이에서 나온다. 의미와 외관에 주는 상대적 가중치는 식 (3)의 $\lambda$가 정한다.

$$
\mathcal{L}_{\mathrm{Total}}
= \lambda\mathcal{L}_{\mathrm{Semantic}}
+ (1-\lambda)\mathcal{L}_{\mathrm{Appearance}}
\tag{3}
$$

여러 클래스의 집합 $C$에서 목표 클래스 $c\in C$의 이미지를 생성할 때는 의미 손실을 식 (4)로 바꿀 수 있다. $\mu_v^{c'}$는 클래스 $c'$의 CLIP 참조 중심이다. 각 중심까지의 거리에 음의 부호를 붙여 지수화하고, 모든 클래스의 지수 항을 합한 값으로 정규화한다. 다른 거리가 주어졌을 때 목표 중심에 가까워지거나 경쟁 중심에서 멀어지면 목표 항의 비중이 커져 손실이 줄어든다.

$$
\mathcal{L}_{\mathrm{Semantic}}
= -\log
\frac{e^{-\operatorname{dist}(\mu_v^c,v^G)}}
{\sum_{c'\in C}e^{-\operatorname{dist}(\mu_v^{c'},v^G)}}
\tag{4}
$$

## 디노이징 마지막 단계의 손실 합산과 부트스트랩

식 (1)~(3)을 사용하는 기본 최적화 절차는 다음과 같다.

```text
참조 이미지의 CLIP 중심과 VAE 잠재 코드를 계산한다
표준 정규분포에서 초기 노이즈를 샘플링한다

종료 조건에 도달할 때까지 반복한다
    프롬프트를 조건으로 초기 노이즈를 디노이징해 최종 잠재 코드를 얻는다
    최종 잠재 코드를 디코딩하고 생성 이미지의 CLIP 특징을 계산한다
    CLIP 특징과 잠재 코드에서 식 (1)~(3)의 총손실을 계산한다
    총손실을 초기 노이즈까지 역전파해 초기 노이즈 텐서를 갱신한다

최적화한 초기 노이즈에서 디노이징과 디코딩을 실행해 이미지를 생성한다
```

의미 손실의 기울기는 CLIP 이미지 인코더와 VAE 디코더를 거쳐 디노이징 경로로 전달된다. 외관 손실의 기울기는 최종 잠재에서 같은 경로로 들어간다. 모델 가중치를 고정한 상태에서도 두 손실에서 $z_T^G$까지의 미분 경로가 이어져야 한다. 논문은 Stable Diffusion v2.1에서 가이던스 스케일 7.5와 `EulerDiscreteScheduler`의 디노이징 7스텝을 사용했다. 총손실이 정체되거나 3회를 넘는 반복에 걸쳐 증가하면 최적화를 멈춘다.

수렴을 안정화하는 설정에서는 $z_t,\ldots,z_0$에서 얻은 이미지의 의미 손실을 합산한다. $\mathcal{L}_{\mathrm{Semantic}}^{i}$는 $z_i$에서 얻은 이미지의 의미 손실이며, 논문은 $t=2$를 사용했다.

$$
\mathcal{L}_{\mathrm{Semantic}} = \sum_{i=0}^{t}\mathcal{L}_{\mathrm{Semantic}}^{i}
$$

새로운 무작위 노이즈에서 시드를 최적화하는 데는 NVIDIA A100에서 보통 1~4분이 걸렸다. 여러 장을 생성할 때는 전체 참조 집합으로 먼저 반복 횟수를 줄여 공통 시드를 구한다. 이후 부트스트랩(bootstrap)으로 참조 부분집합을 뽑고, 각각의 탐색을 같은 공통 시드에서 시작한다. CLIP 중심과 VAE 외관 손실의 기준은 부분집합에 맞춰 달라진다. 저자들의 A100 시간 비교에서 부트스트랩을 적용한 SeedSelect는 개념 적응에 1~5분, 이후 이미지 한 장을 추가하는 데 1~2초가 걸렸다. 개인화 방법인 [Textual Inversion](/posts/image-is-worth-one-word-personalizing-text-to-im/)과 [DreamBooth](/posts/dreambooth/)의 30~60분은 단일 개념을 학습하는 데 걸린 시간이다.

## ImageNet·CUB·iNaturalist에서 측정한 클래스 일치도

희귀 개념 실험은 ImageNet, 조류 200개 범주를 구분하는 CUB, 종을 세분해 분류하는 iNaturalist에서 진행됐다. 비교군은 기본 Stable Diffusion, RG와 RF를 결합한 방식, 실제 학습 이미지로 클래스별 미세조정을 한 SD다. 저자들은 Stable Diffusion v2.1로 비교군을 재현했고, 참조 이미지는 각 데이터셋의 학습 세트에서 클래스별로 무작위 추출했다. 생성 결과의 클래스 일치도를 평가하는 데 사용한 분류기들의 실제 테스트 세트 정확도는 ImageNet 88.2%, CUB 93.1%, iNaturalist 83.8%였다.

그림 4의 실선은 LAION2B 등장 빈도순으로 배치한 클래스별 정확도에 적합한 다항 곡선이다. 세 데이터셋 모두에서 낮은 빈도 구간의 SeedSelect 곡선이 비교군보다 높았다.

![ImageNet·CUB·iNaturalist에서 생성 방법에 따른 클래스별 분류 정확도](/assets/img/posts/generating-images-of-rare-concepts-using-pre-tra/figure4.jpg){: w="800" }
_그림 4. 각 패널의 오른쪽으로 갈수록 LAION2B 등장 빈도가 낮은 클래스다._

그림 5의 파인워블러(pine warbler) 행에서는 기본 SD가 새 대신 소나무 가지와 솔방울을 그린 사례가 보인다. 이런 오류는 이미지가 자연스러워 보여도 클래스 일치도를 따로 평가해야 하는 이유를 보여준다.

![희귀 클래스 5개의 실제 참조 이미지와 생성 방법별 결과](/assets/img/posts/generating-images-of-rare-concepts-using-pre-tra/figure5.jpg){: w="800" }
_그림 5. CUB의 새 두 종류, iNaturalist의 꽃, ImageNet의 산소 마스크와 공중전화 예시다. 실제 참조 이미지 옆에 기본 SD, 미세조정 SD, SeedSelect의 결과를 배치했다._

사람 평가에서는 ImageNet의 빈도 구간별로 30개 클래스씩, CUB와 iNaturalist에서 각각 30개 클래스를 골랐다. 응답자는 클래스 이름과 실제 참조 사진 3장, SeedSelect와 미세조정 SD가 생성한 이미지 한 장씩을 보고 어느 결과가 클래스와 참조에 더 잘 맞는지 골랐다. 표의 단위는 선택 비율(%)이며 $n$은 LAION2B의 클래스 등장 횟수다.

| 평가 집단 | 미세조정 SD | SeedSelect | 둘 다 아님 |
| --- | ---: | ---: | ---: |
| ImageNet Many ($n>10^6$) | 48.01 ± 1.01 | 50.12 ± 1.00 | 1.87 ± 1.12 |
| ImageNet Med ($10^6>n>10^4$) | 41.55 ± 1.55 | 55.33 ± 1.42 | 3.12 ± 1.48 |
| ImageNet Few ($n<10^4$) | 15.84 ± 2.29 | 69.08 ± 2.46 | 15.08 ± 2.22 |
| CUB | 20.18 ± 2.31 | 68.98 ± 2.71 | 10.84 ± 3.11 |
| iNaturalist | 14.45 ± 2.77 | 72.44 ± 2.13 | 13.11 ± 2.79 |

ImageNet에서는 빈도가 낮은 구간일수록 SeedSelect와 미세조정 SD의 선택률 격차가 컸다. 가장 드문 구간에서는 두 이미지 모두 선택받지 못한 비율도 높았다.

## ImageNet 합성 이미지의 FID와 분포 커버리지

논문의 표 1과 표 3은 각각 FID와 다양성 관련 지표를 보고한다. 두 평가 모두 생성 이미지 5만 장과 실제 ImageNet 테스트 이미지 5만 장을 비교했다. FID는 두 이미지 집합의 분포 차이를 재고, NDB는 모드 붕괴 관점에서 다양성을 평가한다. Diversity는 생성 샘플이 실제 이미지의 분포를 얼마나 포괄하는지 측정한다.

| 생성 방법 | FID ↓ | NDB ↓ | Precision ↑ | Recall ↑ | Fidelity ↑ | Diversity ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SD | 6.4 | 2.48 | 0.79 | 0.2 | 0.85 | 0.37 |
| SD + RG + RF | 6.9 | 2.6 | 0.70 | 0.15 | 0.79 | 0.28 |
| 미세조정 SD | 10.2 | 2.9 | 0.61 | 0.11 | 0.71 | 0.20 |
| SeedSelect | 6.5 | 2.52 | 0.77 | 0.18 | 0.83 | 0.36 |

이 ImageNet 표본 집합에서는 기본 SD가 표의 모든 지표에서 가장 좋은 값을 기록했다. SeedSelect와 기본 SD의 차이는 FID에서 0.1, Diversity에서 0.01이었다.

## 손 생성에서의 프롬프트 일치와 현실감

저자들은 손의 자세와 물체를 잡는 방식처럼 형태 구성이 중요한 프롬프트에도 참조 기반 시드 탐색을 적용했다. 사람 평가에서는 기본 SD와 SeedSelect의 결과를 프롬프트 일치와 현실감이라는 두 기준으로 비교했다.

![병이나 펜을 쥔 손과 악수 등 다섯 프롬프트의 생성 결과](/assets/img/posts/generating-images-of-rare-concepts-using-pre-tra/figure6.jpg){: w="700" }
_그림 6. 각 행에 실제 참조 이미지, 기본 Stable Diffusion의 결과, SeedSelect의 결과를 차례로 배치했다._

| 평가 기준 | Stable Diffusion | SeedSelect | 둘 다 아님 |
| --- | ---: | ---: | ---: |
| 프롬프트 일치 | 16.22 ± 2.6 | 70.21 ± 2.6 | 13.57 ± 4.1 |
| 현실감 | 16.19 ± 5.8 | 62.46 ± 6.5 | 21.35 ± 7.2 |

단위는 응답자의 선택 비율(%)이다. SeedSelect의 선택률은 두 기준 모두에서 높았다. 두 결과 모두 선택받지 못한 비율은 프롬프트 일치보다 현실감에서 더 높았다.

## 클래스당 합성 이미지 800장으로 미세조정한 CLIP-RN50

소수 샷(few-shot) 분류 실험에서는 적은 수의 실제 학습 이미지를 참조로 SeedSelect를 적용해 클래스당 합성 이미지 800장을 생성했다. 생성 단계에서는 확산 모델의 초기 노이즈를 최적화했고, 분류 단계에서는 실제 이미지와 합성 이미지를 함께 사용해 사전학습된 CLIP-RN50 분류기를 미세조정했다.

비교 기준에는 제로샷 CLIP과 기본 SD의 합성 이미지로 미세조정한 분류기가 포함됐다. ImageNet에서는 연속 프롬프트 토큰을 학습하는 CooP와 특징 어댑터인 Tip Adapter도 비교했다. CUB에서는 Textual Inversion으로 생성한 이미지를 사용하는 방법을 비교했다. 두 데이터셋에서 SeedSelect로 증강한 분류기가 그림 7에 표시된 1·2·4·8·16샷 모두에서 가장 높은 정확도를 기록했다.

![ImageNet과 CUB에서 실제 학습 이미지 수에 따른 분류 정확도](/assets/img/posts/generating-images-of-rare-concepts-using-pre-tra/figure7.png){: w="700" }
_그림 7. 가로축은 클래스당 실제 학습 이미지 수다. 파란색은 SeedSelect 합성 이미지로 증강한 결과이며, 빨간 삼각형은 제로샷 CLIP의 정확도다._

## 프롬프트에 묶인 시드와 극희귀 개념의 생성 품질

최적화한 초기 노이즈는 탐색에 사용한 프롬프트에 종속되므로 다른 프롬프트에 그대로 적용하기 어렵다. 참조 이미지의 스타일을 재현하는 데도 어려움이 있었다. 개의 스케치를 참조로 주면 사진에 가까운 개 이미지가 생성되곤 했다. LAION2B에 사례가 몇 개뿐인 극희귀 개념에서는 생성 품질이 낮았다.
