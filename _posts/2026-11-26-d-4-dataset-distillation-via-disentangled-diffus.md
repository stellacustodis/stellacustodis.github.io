---
title: "D⁴M: Dataset Distillation via Disentangled Diffusion Model"
seo_title: "D⁴M 논문 리뷰: 확산 모델로 데이터셋 증류하기"
date: 2026-11-26 04:08:23 +0900
permalink: /posts/d-4-dataset-distillation-via-disentangled-diffus/
categories:
  - AI
  - Paper Review
tags: [paper-review, dataset-distillation, latent-diffusion, prototype-learning, knowledge-distillation]
description: "D⁴M은 범주별 잠재 원형으로 합성 이미지를 만들고 학생을 학습할 때 교사의 예측 분포를 사용한다. ImageNet-1K에서의 정확도와 합성 비용, 낮은 IPC에서의 성능 한계를 살펴본다."
related: [ldm, ddpm]
paper:
  authors: "Duo Su, Junjie Hou, Weizhi Gao, Yingjie Tian, Bowen Tang"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["University of Chinese Academy of Sciences", "North Carolina State University", "Chinese Academy of Sciences"]
  url: "https://junjie31.github.io/D4M/"
---

## 분류기의 매칭을 이미지 합성 이후로 옮기기

데이터셋 증류(dataset distillation)는 원본 데이터의 정보를 훨씬 적은 수의 합성 이미지에 담아, 그 이미지로 학습한 분류기가 원본 테스트 데이터에서도 성능을 내도록 하는 문제다. D⁴M은 원본 이미지의 잠재 표현을 범주별 원형(prototype)으로 집약하고, 잠재 확산 모델(latent diffusion model, [LDM](/posts/ldm/))로 원형에서 이미지를 생성한다. [D⁴M 프로젝트 페이지](https://junjie31.github.io/D4M/)

합성 시점 매칭(synthesis-time matching, STM)은 합성 이미지가 원본 데이터의 학습 신호를 재현하도록 이미지를 최적화한다. 대표적인 이중 수준 최적화(bi-level optimization)에서는 내부 루프가 네트워크를 갱신하고, 외부 루프가 기울기(gradient), 특징 분포, 학습 궤적 등을 맞추도록 합성 이미지를 갱신한다. 저자들은 고정된 분류기의 학습 신호에 맞춰 이미지를 갱신하면 합성 이미지의 표현 공간이 그 분류기에 편향되어, 다른 아키텍처에서의 일반화가 어려워질 수 있다고 본다. MTT는 학습 궤적을 비교하고 TESLA는 궤적 매칭의 기울기 계산에 드는 메모리 부담을 줄인다. GlaD는 생성 모델을 사용하면서도 내부 루프에서 합성 이미지를 매칭한다.

SRe²L의 이중 시점 매칭(dual-time matching, DTM)은 합성 단계의 이미지 복원과 학생 학습에 쓰는 재레이블링을 분리해 중첩 최적화의 부담을 낮춘다. D⁴M에서 사전 학습된 LDM은 분류기 매칭 없이 이미지를 생성한다. 분류기 간 예측 정렬은 학습 시점 매칭(training-time matching, TTM)에서 이루어진다. 학생 모델의 아키텍처를 바꿔도 같은 합성 이미지를 쓸 수 있고, 교사 모델을 바꾸면 학생에게 전달되는 예측 분포가 달라질 수 있다.

![합성 시점, 이중 시점, 학습 시점 매칭의 비교](/assets/img/posts/d-4-dataset-distillation-via-disentangled-diffus/figure1.png){: w="700" }
_그림 1. 합성 시점 매칭은 이미지 생성 중에, 학습 시점 매칭은 학생 학습 중에 분류기의 신호를 사용한다. 이중 시점 매칭은 두 단계에서 모두 매칭한다._

## 범주별 잠재 원형으로 확산 초기화하기

잡음 제거 확산 확률 모델(denoising diffusion probabilistic model, [DDPM](/posts/ddpm/))은 고정된 정방향 마르코프 연쇄(Markov chain)의 역과정을 학습한다. LDM은 이 계산을 픽셀 공간에서 인코더와 디코더가 구성하는 압축된 잠재 공간으로 옮긴다. D⁴M은 이 잠재 공간을 원본 데이터를 집약하는 데도 사용한다. 사전 학습된 인코더 $\mathcal E$로 원본 이미지를 변환하고, 같은 범주에 속하는 잠재 표현끼리 미니배치 k-평균(Mini-Batch k-Means)으로 군집화한다. 미니배치 처리는 대규모 군집화에서 한 번에 다루는 샘플 수를 줄인다.

한 범주에서 $z$는 인코더가 만든 샘플의 잠재 표현이고, $z^c$는 같은 공간에 있는 $c$번째 군집 중심이다. 범주당 중심은 $C$개다. 식 (4)의 할당 조건을 선택된 중심 인덱스 $c_\ast$로 쓰면 다음과 같다.

$$
c_\ast \in \underset{c\in\{1,\ldots,C\}}{\arg\min}\;\|z-z^c\|^2
$$

선택된 중심에는 식 (5)의 갱신을 적용한다. $\eta$는 현재 샘플에 부여하는 갱신 가중치이며, $1-\eta$는 기존 중심의 가중치다.

$$
z^{c_\ast}\leftarrow (1-\eta)z^{c_\ast}+\eta z
$$

갱신 후 중심에서 갱신 전 중심을 빼면 이동량은 $\eta(z-z^{c_\ast})$다. 이 갱신으로 중심이 할당된 샘플 쪽으로 이동한다. 이렇게 얻은 군집 중심을 범주 원형으로 사용한다.

Algorithm 1은 레이블 텍스트 집합 $\mathcal L$의 각 레이블 $L$을 순회한다. 저자들은 합성 단계에서 분류기 매칭을 생략할 때 생길 수 있는 정보 손실을 줄이기 위해, 잡음 제거에 범주 레이블의 의미를 반영한다. 텍스트 인코더 $\tau_\theta$로 레이블 $L$을 임베딩하고, 원형 $z^c$에 잡음을 더해 $z_t^c$를 만든다. 시간 조건부 U-Net $\mathcal U_t$은 교차 어텐션(cross-attention)으로 레이블 임베딩을 받아 잡음을 제거한다. 마지막으로 디코더 $\mathcal D$가 잡음을 제거한 잠재 표현을 합성 이미지로 변환한다. Algorithm 1의 생성 흐름에서는 원형마다 이미지 한 장을 생성하므로, 범주별 원형 수 $C$는 범주당 이미지 수(images per class, IPC)에 대응한다.

![범주별 군집화, 원형의 잡음 추가, 레이블 조건부 잡음 제거 및 이미지 복호화](/assets/img/posts/d-4-dataset-distillation-via-disentangled-diffus/figure3.jpg){: w="800" }
_그림 3. 위쪽 경로는 원본 이미지의 잠재 표현을 범주별 원형으로 집약한다. 아래쪽 경로는 잡음이 더해진 원형과 레이블 임베딩으로 합성 이미지를 만든다._

## 교사와 학생의 예측 분포를 맞추는 학습

저자들은 예비 실험에서 대규모 증류 데이터셋에 정답 범주만 주는 경성 레이블(hard label)을 사용했을 때 테스트 정확도가 낮아지기 쉬웠다고 보고한다. TTM은 합성 이미지 $x$에 대한 고정된 교사의 범주별 예측 분포 $T(x)$를 연성 레이블(soft label)로 사용한다. $S_\theta(x)$는 같은 이미지에 대한 학생의 예측 분포이고, $\Theta$는 학생 파라미터의 탐색 공간이다. 식 (7)은 교사 분포와 학생 분포 사이의 쿨백–라이블러 발산(Kullback–Leibler divergence)을 최소화한다.

$$
\theta_{\mathrm{student}} =
\underset{\theta\in\Theta}{\arg\min}\;
L_{\mathrm{KL}}\bigl(T(x),S_\theta(x)\bigr)
$$

학생은 정답 범주에 대한 신호와 함께 교사가 다른 범주에 부여한 확률도 전달받는다. 레이블 텍스트 임베딩은 이미지 생성에 쓰이고, 연성 레이블은 생성이 끝난 이미지에 대한 분류 출력을 제공한다. 논문은 FKD와 유사한 저장 방식을 사용하며, 각 학습 에폭에 대응하는 연성 레이블을 생성해 해당 에폭의 학생 예측과 매칭한다고 설명한다. 식 (8)의 위첨자 $t$는 이때의 학습 에폭을 가리킨다.

## CIFAR와 ImageNet의 IPC별 정확도 및 Tiny-ImageNet으로의 재사용

논문은 PyTorch와 NVIDIA V100 GPU를 사용해 성능을 검증했다. CIFAR-10과 CIFAR-100에서는 증류 데이터로 ConvNet-W128을 처음부터 다섯 번 학습한 뒤 원본 테스트 세트에서 Top-1 정확도의 평균과 표준편차를 구했다. 아래는 Table 1에서 D⁴M과 같은 IPC에서 가장 높은 평균을 기록한 경쟁 방법을 뽑은 결과다.

| 데이터셋 | IPC | D⁴M Top-1 (%) | 같은 IPC의 최고 경쟁 결과 (%) |
|---|---:|---:|---|
| CIFAR-10 | 10 | 56.2 ± 0.4 | TESLA 66.4 ± 0.8 |
| CIFAR-10 | 50 | 72.8 ± 0.5 | TESLA 72.6 ± 0.7 |
| CIFAR-100 | 10 | 45.0 ± 0.1 | FRePO 42.5 ± 0.2 |
| CIFAR-100 | 50 | 48.8 ± 0.3 | TESLA 47.9 ± 0.3 |

CIFAR-10에서는 IPC-10에서 TESLA가 앞섰고, IPC-50에서 두 방법의 보고 평균이 가까워졌다. CIFAR-100에서는 두 IPC 모두 D⁴M의 보고 평균이 가장 높았다. Table 1의 CIFAR-10 SRe²L 결과 60.2%는 IPC-1,000에서 얻은 값이다.

ImageNet-1K의 Table 2에서 D⁴M과 SRe²L은 모두 ResNet-18 교사로 연성 레이블을 만들었다. 아래 각 셀은 동일한 IPC와 학생에서 얻은 **SRe²L / D⁴M** 순서의 Top-1 정확도(%)다. Table 2의 캡션에 따르면 표준편차는 모두 1%p 미만이다.

| IPC | ResNet-18 학생 | ResNet-50 학생 | ResNet-101 학생 |
|---:|---:|---:|---:|
| 10 | 21.3 / 27.9 | 28.4 / 33.5 | 30.9 / 34.2 |
| 50 | 46.8 / 55.2 | 55.6 / 62.4 | 60.8 / 63.4 |
| 100 | 52.8 / 59.3 | 61.0 / 65.4 | 65.8 / 66.5 |
| 200 | 57.0 / 62.6 | 64.6 / 67.8 | 65.9 / 68.1 |

이 비교의 모든 IPC와 학생에서 D⁴M이 SRe²L보다 높은 정확도를 기록했다. Table 2의 TESLA는 ConvNetD4 조건에서 IPC-10의 ResNet-18 학생 정확도가 7.7%였다. 전체 ImageNet-1K로 학습한 ResNet-101의 공식 PyTorch 결과는 81.9%로, 같은 아키텍처의 증류 결과를 해석할 때 참고하는 별도 기준이다.

D⁴M-G 실험에서는 사전에 정의된 범주 매핑에 따라 증류된 ImageNet-1K에서 200개 범주의 합성 이미지를 골라 Tiny-ImageNet용 데이터로 재사용했다. Table 2의 Tiny-ImageNet 결과에서 D⁴M은 Tiny-ImageNet을 직접 증류한 경우, D⁴M-G는 ImageNet-1K의 합성 이미지를 재사용한 경우다.

| 방법 | IPC | ResNet-18 Top-1 (%) | ResNet-50 Top-1 (%) | ResNet-101 Top-1 (%) |
|---|---:|---:|---:|---:|
| SRe²L | 50 | 44.0 | 47.7 | 49.1 |
| SRe²L | 100 | 50.8 | 53.5 | 54.2 |
| D⁴M | 50 | 46.2 | 51.8 | 51.0 |
| D⁴M | 100 | 51.4 | 54.8 | 55.3 |
| D⁴M-G | 50 | 46.8 | 51.9 | 53.2 |
| D⁴M-G | 100 | 53.3 | 54.9 | 54.5 |

이 범주 매핑에서 IPC-50의 재사용 결과는 세 학생 모두 직접 증류 결과를 앞섰다. IPC-100에서는 ResNet-18과 ResNet-50에서 재사용 쪽이 앞섰고, ResNet-101에서 직접 증류 쪽이 앞섰다.

D⁴M은 디코더의 출력을 증류 이미지로 사용한다. 원문의 그림 4는 ImageNet 계열에서 SRe²L, CIFAR 계열에서 MTT와 합성 이미지를 비교한다. 그림 5의 금붕어 예시에서는 같은 범주 안에서 물고기의 자세와 색, 배경이 달라지는 모습을 볼 수 있다.

![D⁴M과 SRe²L이 합성한 금붕어 이미지](/assets/img/posts/d-4-dataset-distillation-via-disentangled-diffus/figure5.jpg){: w="800" }
_그림 5. 금붕어 범주에서 위쪽은 D⁴M, 아래쪽은 SRe²L의 합성 결과다._

## 원형 초기화와 합성 단계의 BN 매칭 효과

Table 4는 확산의 무작위 초기화와 범주별 원형 초기화를 비교한다. 캡션에는 두 데이터셋의 평가 조건이 IPC-10으로 적혀 있다. Tiny-ImageNet의 원형 사용 행에 나온 절대 정확도 세 값은 Table 2의 IPC-50 직접 증류 행과 일치한다. 아래 차이는 Table 4 안에서 원형을 사용한 행과 무작위 초기화 행을 비교해 구한 값이다.

| 데이터셋 | ResNet-18 학생 (%p) | ResNet-50 학생 (%p) | ResNet-101 학생 (%p) |
|---|---:|---:|---:|
| ImageNet-1K | +12.3 | +12.8 | +13.6 |
| Tiny-ImageNet | +15.7 | +16.2 | +13.7 |

Tiny-ImageNet의 정성 비교에서는 ResNet-18로 추출한 특징을 t-SNE로 투영했다. 그림 7에 제시된 세 범주에서 D⁴M의 특징은 MTT와 SRe²L에 비해 범주 안에서 더 조밀하고 범주 사이에서 더 구분되는 모습을 보였다.

![Tiny-ImageNet에서 MTT, SRe²L, D⁴M의 특징을 비교한 t-SNE 투영](/assets/img/posts/d-4-dataset-distillation-via-disentangled-diffus/figure7.png){: w="700" }
_그림 7. Tiny-ImageNet의 세 범주에서 합성 이미지의 ResNet-18 특징을 비교한다._

Table 3은 D⁴M이 생성한 이미지에 ResNet-18의 배치 정규화(batch normalization, BN) 통계를 맞추는 합성 단계 매칭을 추가했을 때의 영향을 비교한다. IPC-10에서 각 셀은 **매칭 추가 / 매칭 생략** 순서의 Top-1 정확도(%)다. 행의 교사는 학생 학습에 쓰는 연성 레이블을 생성한다.

| 교사 | ResNet-18 학생 | ResNet-50 학생 | ResNet-101 학생 |
|---|---:|---:|---:|
| ResNet-18 | 23.6 / 27.9 | 29.7 / 33.5 | 32.3 / 34.2 |
| ResNet-50 | 15.8 / 20.7 | 20.6 / 24.7 | 22.3 / 26.7 |
| ResNet-101 | 12.5 / 19.4 | 16.0 / 23.0 | 17.6 / 24.2 |

합성 단계 매칭을 생략한 쪽이 아홉 교사·학생 조합 모두에서 1.9~7.0%p 높았다. 저자들은 원본 이미지로 학습한 네트워크의 통계에 맞추는 과정에서 원형과 텍스트를 결합한 특징이 약해졌을 가능성을 제시한다.

## IPC와 교사·학생 아키텍처에 따른 정확도

그림 6의 ImageNet-1K 실험에서는 IPC가 커질수록 [ResNet](/posts/deep-residual-learning/) 학생의 Top-1 정확도가 전반적으로 높아졌다. ResNet-101 교사 패널에서 IPC 100과 200을 잇는 세 학생의 선분은 수평으로 그려져 있다. 저자들은 IPC가 10이나 50일 때 더 큰 교사를 사용한 일부 조합에서 정확도가 낮아지는 현상을 과적합 가능성과 연결한다.

![ImageNet-1K에서 IPC에 따른 ResNet 교사와 학생 조합별 정확도](/assets/img/posts/d-4-dataset-distillation-via-disentangled-diffus/figure6.png){: w="800" }
_그림 6. 각 패널에서 교사를 고정하고 ResNet-18·50·101 학생의 정확도를 IPC별로 비교한다._

Table 5는 ImageNet-1K의 IPC-50에서 CNN과 비전 트랜스포머(vision transformer, [ViT](/posts/image-is-worth-16x16-words-transformers-for-imag/)) 계열을 조합한 결과다. 같은 합성 이미지로 여러 계열의 학생을 학습할 수 있고, Top-1 정확도(%)는 조합에 따라 달라진다.

| 교사 | ResNet-18 학생 | MobileNet-V2 학생 | EfficientNet-B0 학생 | Swin-T 학생 | ViT-B 학생 |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 55.2 | 47.9 | 55.4 | 58.1 | 45.5 |
| MobileNet-V2 | 47.6 | 42.9 | 49.8 | 58.9 | 50.4 |
| Swin-T | 27.5 | 21.9 | 26.4 | 38.1 | 34.2 |

Swin-T 학생은 표의 세 교사 모두에서 가장 높았으며, MobileNet-V2 교사와 조합했을 때 이 표의 최고 정확도를 기록했다. ResNet-18 교사와 조합한 경우에는 EfficientNet-B0 학생이 ViT-B 학생보다 앞섰다.

## 512×512 이미지의 합성 시간과 GPU 메모리

Table 6에서 ImageNet-1K의 MTT와 TESLA 합성 시간은 10회 반복, 총 500 매칭 스텝을 기준으로 측정했다.

| 데이터셋 | 방법 | 합성 해상도 | 시간 (초) | GPU 메모리 (GB) |
|---|---|---|---:|---:|
| ImageNet-1K | MTT | 128×128 | 45.0 | 79.9 |
| ImageNet-1K | TESLA | 64×64 | 46.0 | 13.9 |
| ImageNet-1K | SRe²L | 224×224 | 5.2 | 34.8 |
| ImageNet-1K | D⁴M | 512×512 | 2.7 | 6.1 |
| Tiny-ImageNet | MTT | 64×64 | 5.4 | 48.9 |
| Tiny-ImageNet | SRe²L | 64×64 | 11.0 | 33.8 |
| Tiny-ImageNet | D⁴M | 512×512 | 2.7 | 6.1 |

표의 측정 조건에서 D⁴M은 두 데이터셋 모두 가장 높은 해상도로 합성하면서 가장 짧은 시간과 가장 적은 GPU 메모리 사용량을 기록했다. 합성에 분류기 매칭이 포함되면 매칭 모델과 반복 횟수가 비용에 영향을 준다. 논문에서 SRe²L로 64×64 이미지를 복원할 때 최대 GPU 메모리는 ConvNet에서 4.2 GB, ResNet-50에서 33.8 GB였다. D⁴M의 합성 경로는 원형과 LDM을 사용하므로, 생성 설정이 같으면 이미지당 합성 비용을 학생 아키텍처와 별개로 추산할 수 있다. 전체 비용을 추산할 때는 원본 인코딩과 군집화, 생성할 이미지 수, 교사 예측과 학생 학습도 고려해야 한다.

![ImageNet-1K와 Tiny-ImageNet에서 이미지당 합성 시간과 Top-1 정확도의 관계](/assets/img/posts/d-4-dataset-distillation-via-disentangled-diffus/figure8.png){: w="700" }
_그림 8. 가로축은 이미지당 합성 시간(초), 세로축은 학생의 Top-1 정확도(%)다. 같은 데이터셋에서 D⁴M의 두 학생 결과는 같은 합성 시간에 표시된다._

저자들은 IPC가 1 또는 10인 극단적 증류에서 정확도가 크게 떨어졌다고 보고한다. 극단적 증류에서의 성능 개선과 실제 멀티모달 데이터셋의 증류를 후속 과제로 제시한다.
