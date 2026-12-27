---
title: "Boosting Diffusion Models with Moving Average Sampling in Frequency Domain"
seo_title: "MASF 논문 리뷰: 주파수 영역 이동 평균으로 확산 샘플링 개선"
date: 2026-11-25 22:20:36 +0900
permalink: /posts/boosting-diffusion-models-with-moving-average-sa/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, sampling, wavelet, moving-average]
description: "MASF는 깨끗한 이미지 추정치를 Haar 웨이블릿 대역별로 누적해 다음 확산 샘플링 단계에 반영한다. 같은 함수 평가 횟수에서도 FID 감소 폭은 솔버와 생성 조건에 따라 달랐다."
related: [ddim, ddpm, dpm-solver, u-vit]
paper:
  authors: "Yurui Qian, Qi Cai, Yingwei Pan, Yehao Li, Ting Yao, Qibin Sun, and Tao Mei"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["University of Science and Technology of China", "HiDream.ai"]
  notable_authors: ["Tao Mei"]
---

## 역방향 궤적의 진동과 깨끗한 이미지 추정치

확산 모델(diffusion model)의 샘플러는 잡음에서 출발해 점차 잡음이 적은 상태로 이동한다. [DDIM](/posts/ddim/)처럼 깨끗한 이미지 추정치를 갱신식에서 직접 쓰는 솔버가 있고, [DDPM](/posts/ddpm/)처럼 잡음 예측을 쓰는 솔버도 있다. 주파수 영역 이동평균 샘플링(Moving Average Sampling in Frequency Domain, MASF)은 두 경우 모두 깨끗한 이미지 추정치를 구해 웨이블릿 대역별로 누적한다. 기존 모델을 재학습하지 않고 샘플러에 결합할 수 있으며, 논문은 같은 함수 평가 횟수에서 생성 결과를 비교한다.

논문의 ImageNet-64 예시에서는 ADM 모델의 중간 상태 $\boldsymbol{x}_t$의 픽셀값이 참조 궤적 주변에서 오르내린다. 이 참조 궤적은 샘플링의 시작과 끝 상태를 각각 잡음 이미지와 깨끗한 이미지의 기준점으로 삼아 순방향 과정으로 계산했다. 저자들은 각 단계의 이산화 오차가 이후 갱신에 누적되면 역방향 샘플링이 불안정해질 수 있다고 설명한다. [DPM-Solver](/posts/dpm-solver/)와 UniPC 같은 고차 솔버는 최근 몇 단계의 정보를 갱신에 활용한다. MASF는 앞선 추정치의 정보를 이동평균에 누적해 현재 추정치의 진동이 다음 갱신에 전달되는 정도를 줄이도록 설계했다.

![ImageNet-64 샘플링 중 픽셀값과 순방향 과정으로 계산한 참조 궤적](/assets/img/posts/boosting-diffusion-models-with-moving-average-sa/figure1.png){: w="700" }
_그림 1. 샘플링 도중의 픽셀값을 같은 시점에 계산한 참조값과 비교한다._

$\boldsymbol{x}_0$는 순방향 과정의 깨끗한 입력, $\boldsymbol{x}_t$는 시점 $t$의 잡음 상태다. $t\in\{1,\ldots,T\}$에서 $\alpha_t$는 스케줄 값이고, $\bar{\alpha}_t=\prod_{i=1}^{t}\alpha_i$는 그 누적곱이다. 식 (2)는 시점별 계수가 원신호와 표준 가우시안 잡음 $\boldsymbol{\epsilon}$을 어떻게 섞는지 나타낸다.

$$
\boldsymbol{x}_t
= \sqrt{\bar{\alpha}_t}\boldsymbol{x}_0
+ \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon},
\qquad
\boldsymbol{\epsilon}\sim\mathcal{N}(\boldsymbol{0},\boldsymbol{I}).
\tag{2}
$$

$\bar{\alpha}_t>0$에서 식 (2)를 $\boldsymbol{x}_0$에 대해 정리한 뒤 실제 잡음 대신 네트워크의 잡음 예측 $\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)$을 넣으면 식 (8)을 얻는다.

$$
\boldsymbol{x}_0^t
=
\frac{\boldsymbol{x}_t-\sqrt{1-\bar{\alpha}_t}\,
\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t)}
{\sqrt{\bar{\alpha}_t}}.
\tag{8}
$$

분자에서는 해당 시점의 스케일을 적용한 예측 잡음을 빼고, 분모에서는 남은 신호를 원래 데이터 스케일로 되돌린다. $\boldsymbol{x}_t$를 시점에 걸쳐 바로 평균하면 서로 다른 신호·잡음 비율이 섞인다. MASF는 같은 깨끗한 이미지를 목표로 하는 $\boldsymbol{x}_0^t$를 평균해 이러한 시점별 스케일 차이의 영향을 줄인다.

## 데이터 공간에서 누적하는 위치별 이동평균

인접 시점을 사용하는 역방향 샘플링에서 $t+1$은 먼저 처리한 단계다. 식 (9)는 $0\le t<T$에서 직전 누적값 $\bar{\boldsymbol{x}}_0^{t+1}$과 현재 추정치 $\boldsymbol{x}_0^t$를 섞으며, $\gamma$가 직전 누적값의 비중을 정한다.

$$
\bar{\boldsymbol{x}}_0^t
=(1-\gamma)\boldsymbol{x}_0^t
+\gamma\bar{\boldsymbol{x}}_0^{t+1}.
\tag{9}
$$

식 (9)를 갱신 범위에 속하는 인접 정수 시점에 반복 적용하면, $1\le k\le T-t$인 정수 $k$에 대해 다음과 같이 전개된다.

$$
\bar{\boldsymbol{x}}_0^t
=(1-\gamma)\sum_{j=0}^{k-1}\gamma^j\boldsymbol{x}_0^{t+j}
+\gamma^k\bar{\boldsymbol{x}}_0^{t+k}.
$$

$j$가 클수록 샘플링에서 더 먼저 얻은 추정치이며, 마지막 항에는 전개한 $k$개 단계보다 앞선 이력이 들어 있다. 고정된 $0<\gamma<1$에서 오래된 추정치의 비중은 기하급수적으로 감소한다. 한 번의 갱신에 필요한 과거 상태는 직전 누적값 하나다.

그림 2의 고양이 예시에서는 깨끗한 이미지 공간으로 옮긴 뒤에도 얼굴이 배경보다 빠르게 변한다. 식 (10)은 현재 추정치와 직전 누적값의 위치별 편차에서 가중치 $\boldsymbol{w}_t$를 구해 편차가 큰 위치에서 직전 누적값의 비중을 높인다. $\circ$는 원소별 곱이고, $\boldsymbol{1}$은 각 위치에 1을 둔 배열이다.

$$
\bar{\boldsymbol{x}}_0^t
=(\boldsymbol{1}-\gamma\boldsymbol{w}_t)\circ\boldsymbol{x}_0^t
+\gamma\boldsymbol{w}_t\circ\bar{\boldsymbol{x}}_0^{t+1}.
\tag{10}
$$

각 위치에서 두 계수의 합은 1이다. 그 위치의 $\gamma\boldsymbol{w}_t$가 $[0,1]$에 있으면 갱신값은 두 추정치 사이의 보간값이 된다.

![샘플링 중 잡음 상태, 깨끗한 이미지 추정치, 웨이블릿 대역의 변화](/assets/img/posts/boosting-diffusion-models-with-moving-average-sa/figure2.jpg){: w="700" }
_그림 2. 위에서부터 시점별 잡음 상태, 깨끗한 이미지 추정치, 추정치를 분해한 네 웨이블릿 대역이다._

## Haar 대역별 평균과 이미지 복원 가중치

ImageNet-64의 ADM 모델에서 대역별 $\ell_2$ 노름을 추적한 원문 그림 4에서는 저주파 대역이 초기에 크게 진동한 뒤 변화가 완만해진다. 고주파 대역의 노름은 초기에 빠르게 작아졌다가 이후 점차 커진다. MASF는 대역별로 이동평균을 갱신한 뒤, 이미지를 복원할 때 샘플링 진행에 따라 각 대역의 크기를 조정한다.

논문의 공간 표기에서 $\boldsymbol{x}_0^t\in\mathbb{R}^{H\times W}$에 Haar 이산 웨이블릿 변환(discrete wavelet transform, DWT)을 적용하면 $H/2\times W/2$ 크기의 대역 네 개를 얻는다. $ll$은 이미지의 큰 구조를 담는 저주파 대역이고, $lh$, $hl$, $hh$는 질감 등 세부 성분을 담는 고주파 대역이다. 각 대역 $f$의 이동평균은 다음과 같다.

$$
\bar{\boldsymbol{x}}_f^t
=(\boldsymbol{1}-\gamma\boldsymbol{w}_f^t)\circ\boldsymbol{x}_f^t
+\gamma\boldsymbol{w}_f^t\circ\bar{\boldsymbol{x}}_f^{t+1}.
\tag{11}
$$

선형 편차 가중은 $\boldsymbol{w}_f^t=|\boldsymbol{x}_f^t-\bar{\boldsymbol{x}}_f^{t+1}|$로 계산한다. 각 대역의 현재값과 직전 누적값만 비교하므로 이동평균 계수도 대역별로 정해진다.

역이산 웨이블릿 변환(inverse discrete wavelet transform, IDWT) 직전에는 대역별 스칼라 $\beta_f(t)$를 곱한다. 식 (13)의 이동평균 항을 식 (11)의 $\bar{\boldsymbol{x}}_f^t$로 표기하면 다음과 같다.

$$
\tilde{\boldsymbol{x}}_0^t
=
\operatorname{IDWT}
\left(
  \bigl(\beta_f(t)\bar{\boldsymbol{x}}_f^t\bigr)_{f\in\{ll,lh,hl,hh\}}
\right).
$$

이동평균 상태 $\bar{\boldsymbol{x}}_f^t$는 다음 단계로 전달하고, $\beta_f(t)$를 곱한 대역은 현재 단계의 이미지 복원에 사용한다. 표 9의 결합 설정에서는 디노이징이 진행되는 방향으로 저주파 가중치 $\beta_{ll}$을 $1.03$에서 $1$로 선형 감소시키고, 세 고주파 대역의 가중치를 $1$에서 $1.13$으로 선형 증가시킨다. 초기에 큰 구조를 강조하고 후반에 세부 성분의 비중을 높이는 설정이다.

## DDIM의 추정치 치환과 잡음 예측으로의 변환

DDIM에 전체 MASF를 결합할 때는 식 (7)에 나오는 두 $\boldsymbol{x}_0^t$ 자리에 같은 정제값 $\tilde{\boldsymbol{x}}_0^t$를 넣는다. 잡음 예측을 사용하는 솔버에는 식 (8)의 관계에서 정제된 이미지 추정치에 대응하는 잡음을 구해 넘긴다. 이 역변환은 $1-\bar{\alpha}_t>0$에서 정의된다.

$$
\bar{\boldsymbol{\epsilon}}_\theta(\boldsymbol{x}_t,t)
=
\frac{\boldsymbol{x}_t-\sqrt{\bar{\alpha}_t}\tilde{\boldsymbol{x}}_0^t}
{\sqrt{1-\bar{\alpha}_t}}.
$$

논문의 재귀식은 인접한 시점 $t+1$을 사용한다. 건너뛰는 스케줄에 이 재귀를 적용하는 한 가지 방법은 직전에 실행한 단계의 누적값을 받아 갱신하는 것이다. 대역별 누적값이 이미 있는 한 단계의 계산 순서는 다음과 같다.

```text
현재 솔버의 깨끗한 이미지 추정치를 가져오거나, 잡음 예측에서 식 (8)로 구한다.
Haar DWT로 네 대역을 얻고 식 (11)로 각 대역의 누적값을 갱신한다.
현재 시점의 대역 가중치를 곱하고 IDWT로 정제된 추정치를 복원한다.
솔버 갱신에 정제된 추정치 또는 그에 대응하는 잡음 예측을 사용한다.
다음 단계에는 대역별 누적값을 전달한다.
```

대역별 재귀 상태를 유지하는 데 필요한 저장량은 샘플링 단계 수가 늘어도 일정하다. 논문은 ImageNet 클래스 조건부 실험에서 MASF의 추가 계산 비용을 전체 샘플링 비용 대비 0.97%로 보고했다.

## ImageNet과 MS-COCO 조건부 생성의 FID

아래 표는 논문의 표 1·2를 합친 것이다. 함수 평가 횟수(number of function evaluations, NFE)별로 기준 솔버와 MASF 결합의 프레셰 인셉션 거리(Fréchet Inception Distance, FID)를 `기준 솔버 → MASF 결합`으로 표기했다. FID는 낮을수록 좋다. ImageNet 클래스 조건부 비교에는 ADM의 사전학습 픽셀 공간 모델로 생성한 이미지 50,000장을 사용했다. MS-COCO 텍스트 조건부 비교에는 검증 세트에서 무작위로 고른 프롬프트 30,000개를 사용해 사전학습 [U-ViT](/posts/u-vit/)로 $256\times256$ 이미지를 생성했다.

| 데이터셋과 해상도 | 솔버 | NFE 10 | NFE 15 | NFE 20 | NFE 25 |
|---|---|---:|---:|---:|---:|
| ImageNet $64\times64$ | DDIM | 52.19 → 22.63 | 24.56 → 11.23 | 15.18 → 7.64 | 11.04 → 6.32 |
| ImageNet $128\times128$ | DDIM | 20.36 → 17.19 | 14.87 → 12.22 | 12.63 → 10.16 | 11.48 → 9.37 |
| ImageNet $256\times256$ | DDIM | 25.68 → 22.64 | 19.49 → 17.67 | 17.23 → 16.08 | 16.56 → 15.51 |
| MS-COCO $256\times256$ | DDIM | 35.10 → 25.67 | 31.05 → 23.04 | 29.18 → 22.00 | 28.51 → 21.80 |
| MS-COCO $256\times256$ | DPM-Solver++ (3Fast) | 6.35 → 6.20 | 6.03 → 6.01 | 6.03 → 5.97 | 5.76 → 5.69 |

ImageNet의 세 해상도에서 DDIM에 MASF를 결합했을 때 FID 감소 폭은 NFE 10에서 가장 컸다. MS-COCO에서는 같은 U-ViT와 NFE 10에서도 기준 솔버에 따라 감소 폭이 달랐다. DDIM에서는 9.43, DPM-Solver++ (3Fast)에서는 0.15였다.

![MS-COCO에서 DPM-Solver++와 MASF 결합의 생성 예시 비교](/assets/img/posts/boosting-diffusion-models-with-moving-average-sa/figure5.jpg){: w="700" }
_그림 5. 위는 DPM-Solver++, 아래는 여기에 MASF를 결합한 네 가지 생성 예시다._

## LSUN과 FFHQ 무조건 생성의 FID

표 3과 표 4는 각각 샘플 50,000장 기준의 FID를 보고한다. LSUN에서는 범주별로 사전학습한 ADM 픽셀 공간 모델에서 $256\times256$ 이미지를 NFE 25로 생성했다. DDIM에 MASF를 결합했을 때 세 범주 모두에서 FID가 낮아졌다.

| 방법 | Horse | Bedroom | Cat |
|---|---:|---:|---:|
| DDIM | 18.41 | 4.11 | 12.42 |
| DDIM + MASF | 16.07 | 3.76 | 11.65 |

FFHQ의 표 4는 잠재 공간 확산 모델을 DDIM으로 샘플링한 결과다. 네 NFE 모두에서 MASF 결합의 FID가 같은 예산의 DDIM보다 낮았다. MASF를 결합한 모델의 FID는 NFE를 20에서 25로 늘렸을 때 5.04에서 5.17로 상승했다.

| 방법 | NFE 10 | NFE 15 | NFE 20 | NFE 25 |
|---|---:|---:|---:|---:|
| DDIM | 11.92 | 6.92 | 5.85 | 5.67 |
| DDIM + MASF | 10.10 | 6.03 | 5.04 | 5.17 |

## 분류기 가이던스 스케일과 솔버별 개선 폭

분류기 가이던스(classifier guidance)는 목표 클래스에 대한 사전학습 분류기의 기울기를 샘플링에 사용한다. 스케일은 기울기의 크기를 조절하며, 스케일 0은 가이던스를 끈 조건이다. 표 5는 ImageNet $128\times128$ 이미지 50,000장에서 스케일과 NFE를 바꾼 결과다. 각 칸은 `DDIM → DDIM + MASF`의 FID다.

| 가이던스 스케일 | NFE 10 | NFE 15 | NFE 20 | NFE 25 |
|---|---:|---:|---:|---:|
| 0.0 | 20.36 → 17.19 | 14.87 → 12.22 | 12.63 → 10.16 | 11.48 → 9.37 |
| 0.5 | 13.61 → 11.29 | 9.60 → 7.63 | 8.01 → 6.17 | 7.16 → 5.49 |
| 1.0 | 11.18 → 9.39 | 8.07 → 6.53 | 6.86 → 5.32 | 6.14 → 4.73 |
| 2.0 | 10.35 → 8.95 | 8.11 → 6.82 | 7.19 → 5.92 | 6.66 → 5.42 |
| 4.0 | 11.61 → 10.29 | 10.01 → 8.73 | 9.26 → 8.06 | 8.94 → 7.72 |

시험한 스케일과 NFE의 모든 조합에서 MASF를 결합했을 때 FID가 낮았다. 두 방법 모두 NFE 10에서는 스케일 2.0, NFE 25에서는 스케일 1.0에서 가장 낮은 FID를 냈다.

표 6의 솔버 비교는 동일한 해상도와 샘플 수에서 가이던스 스케일을 1.0으로 고정했다. 각 칸은 `기준 솔버 → MASF 결합`의 FID다. F-PNDM에는 최소 12 NFE가 필요하다.

| 솔버 | NFE 10 | NFE 15 | NFE 20 | NFE 25 |
|---|---:|---:|---:|---:|
| DDPM | 25.24 → 19.03 | 14.74 → 10.60 | 10.38 → 7.33 | 8.37 → 5.87 |
| DDIM | 11.18 → 9.39 | 8.07 → 6.53 | 6.86 → 5.32 | 6.14 → 4.73 |
| DPM-Solver++ (2M) | 5.45 → 5.25 | 4.54 → 4.30 | 4.18 → 3.96 | 3.98 → 3.79 |
| UniPC | 6.61 → 6.26 | 4.39 → 3.94 | 4.12 → 3.68 | 3.95 → 3.50 |
| F-PNDM | 적용 불가 | 5.98 → 5.60 | 4.56 → 4.13 | 3.30 → 3.26 |

비교 가능한 모든 칸에서 MASF 결합의 FID가 낮았다. NFE 25에서의 감소 폭은 DDPM에서 2.50, F-PNDM에서 0.04였다.

## 픽셀 이동평균과 Haar 대역 가중치의 기여

설계 비교에는 사전학습 ADM으로 생성한 ImageNet $128\times128$ 이미지 10,000장을 사용했다. 표 7의 `+MA`는 깨끗한 이미지 추정치에 픽셀 공간 이동평균을 적용한 변형이다. NFE 10과 25를 비교하면 픽셀 이동평균만으로 얻은 FID 감소 폭은 NFE 10에서 더 컸고, `+MA`에서 `+MASF`로 바꿀 때의 추가 감소 폭은 NFE 25에서 더 컸다.

| 방법 | NFE 10 | NFE 15 | NFE 20 | NFE 25 |
|---|---:|---:|---:|---:|
| DDIM | 23.00 | 17.97 | 15.73 | 14.70 |
| DDIM + MA | 21.88 | 17.48 | 15.42 | 14.58 |
| DDIM + MASF | 21.76 | 16.11 | 13.70 | 12.80 |

논문 본문은 픽셀 공간 이동평균에서 $\gamma=0.1$부터 $0.8$까지 기준 DDIM보다 FID가 낮았다고 서술한다. 원문 그림 6에서 NFE 25, $\gamma=0.8$의 점은 FID 차이 0을 나타내는 기준선 바로 위에 있어, 기준 DDIM보다 FID가 근소하게 높은 것으로 읽힌다. 작은 NFE에서는 과거 평균의 비중을 높이는 설정이 유리한 경향을 보였다. 이 픽셀 공간 실험에서 $\gamma=0$이면 기본 DDIM과 같아진다. 전체 MASF의 식 (13)에서는 $\gamma=0$이어도 대역별 복원 가중치 $\beta_f(t)$가 적용된다.

표 8에서는 현재 추정치와 직전 평균 간 편차의 절댓값을 쓰는 선형 가중이 네 NFE 모두에서 가장 낮은 FID를 냈다. $\gamma>0$에서 편차의 절댓값이 0과 1 사이이면 제곱 가중을 쓸 때 직전 누적값의 계수가 더 작아진다. 저자들은 실험에서 편차가 대체로 1보다 작았다는 관찰을 바탕으로, 이 차이가 FID에 영향을 줬을 가능성을 제시한다.

| 적응 가중 방식 | NFE 10 | NFE 15 | NFE 20 | NFE 25 |
|---|---:|---:|---:|---:|
| 상수 1 | 22.05 | 16.24 | 13.84 | 12.85 |
| 편차의 절댓값 | 21.76 | 16.11 | 13.70 | 12.80 |
| 편차의 절댓값 제곱 | 22.06 | 16.21 | 13.83 | 12.84 |

표 9의 증가와 감소는 디노이징이 진행될 때 해당 대역의 복원 가중치가 선형으로 변하는 방향을 뜻한다.

| 복원 가중치 설정 | NFE 10 | NFE 15 | NFE 20 | NFE 25 |
|---|---:|---:|---:|---:|
| 저주파 증가 | 25.49 | 21.08 | 19.27 | 18.34 |
| 저주파 감소 | 22.80 | 17.00 | 14.42 | 13.42 |
| 고주파 감소 | 27.18 | 20.43 | 20.43 | 19.63 |
| 고주파 증가 | 21.96 | 16.15 | 13.74 | 12.84 |
| 고주파 증가와 저주파 감소 | 21.76 | 16.11 | 13.70 | 12.80 |

저주파를 높이거나 고주파를 낮추는 변형은 네 NFE에서 모두 표 7의 기본 DDIM보다 FID가 높았다. 고주파를 높이고 저주파를 낮추는 조합은 표 9의 모든 열에서 가장 낮은 FID를 기록했다. 고주파 증가만 적용한 설정과의 차이는 작았다.
