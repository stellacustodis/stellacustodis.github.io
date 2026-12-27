---
title: "TFDM: Time-Variant Frequency-Based Point Cloud Diffusion with Mamba"
seo_title: "TFDM 논문 리뷰: 주파수와 Mamba를 활용한 점군 확산 모델"
date: 2026-11-25 17:27:59 +0900
permalink: /posts/tfdm-time-variant-frequency-based-point-cloud-di/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, diffusion, mamba, graph-filter]
description: "TFDM은 역확산 말기에 고역 통과 필터로 세부 형상을 담는 점을 더 많이 고르고, 잠재점을 두 순서로 직렬화해 Mamba로 처리한다. ShapeNet-v2에서 범주별 생성 성능과 단일·이중 스트림 변형의 계산 비용을 비교한다."
related: [mamba, DiT-3D]
paper:
  authors: "Jiaxu Liu, Li Li, Hubert P. H. Shum, Toby P. Breckon"
  venue: "arXiv 2025"
  institutions: ["Durham University", "King's College London"]
  arxiv: "https://arxiv.org/abs/2503.13004v1"
---

## 좌표 역확산과 잠재점 시퀀스

TFDM은 점 구름(point cloud)의 좌표에 더한 노이즈를 여러 역확산 단계에 걸쳐 제거한다. 역확산 말기에는 모서리나 윤곽처럼 국소 변화가 큰 점을 더 많이 고르고, 그 위치의 잠재 특성을 [Mamba](/posts/mamba/)로 처리한다. ShapeNet-v2 자동차 실험에서는 EMD 기준 두 생성 지표에서 비교 모델보다 앞섰고, 추론 시간은 비교 대상과 TFDM 변형에 따라 달랐다.

PVD는 점과 복셀(voxel) 표현을 함께 쓰고, LION은 계층적 잠재 공간에서 형상을 모델링한다. FrePolad는 주파수 정보를 3D 점 구름 확산에 활용한다. TFDM은 점·복셀 U-Net 내부에서 주파수 정보를 이용해 잠재 특성을 읽을 위치를 고른다. 점 구름에는 입력 순서가 주어지지 않으므로 Mamba에 넘기기 전에 좌표를 기준으로 시퀀스를 구성한다.

시점 $t$의 점 구름을 $X_t\in\mathbb R^{N\times3}$이라 하자. 행은 점, 열은 세 좌표 성분이다. 학습에서는 $t\in\{1,\ldots,T\}$에서 네트워크가 예측한 노이즈 $\epsilon_\theta(X_t,t)$와 실제로 더한 노이즈 $\epsilon_0$ 사이의 제곱 오차를 줄인다.

$$
\mathbb E_{t\sim[1,T]}
\left[\left\|\epsilon_\theta(X_t,t)-\epsilon_0\right\|_2^2\right].
$$

예측 노이즈는 역전이 $p_\theta(X_{t-1}\mid X_t)$의 평균을 모델링하는 데 쓰이며, 분산은 미리 정해 둔다. 생성할 때는 표준 가우시안에서 $X_T$를 뽑고, $T$에서 $0$까지 단계마다 노이즈 예측기를 호출한다. 이 반복 호출이 생성 비용을 높인다. TFDM은 예측기 내부의 TF-Encoder에서 $N$개 점을 $M$개 잠재점으로 줄여 이중 잠재 Mamba 블록(DM-Block)이 단계마다 처리하는 시퀀스를 짧게 만든다.

![TF-Encoder, 두 Mamba 스트림, 디코더를 거치는 TFDM 구조](/assets/img/posts/tfdm-time-variant-frequency-based-point-cloud-di/figure2.png){: w="800" }
_그림 2. TF-Encoder에서 얻은 잠재점을 두 순서로 직렬화한다. 디코더는 융합한 특성을 원래 입력 점의 좌표에서 읽어 역확산 단계의 노이즈 예측에 사용한다._

## 이웃 좌표의 가중 결합과 고주파 점 선택

점 구름의 각 점 $x_i\in\mathbb R^3$을 노드로 보고 $k$-최근접 이웃($k$-nearest neighbors, k-NN) 그래프를 만든다. 식 (1)의 비가중 연결은 $x_j$가 $x_i$의 이웃일 때 1이고 그 외에는 0이다. 가중 연결은 비가중 연결에 비음수 함수 $\kappa(\lVert x_i-x_j\rVert^2)$를 곱한다. 정규화 가중 인접행렬 $\widetilde A_w\in\mathbb R^{N\times N}$의 $i$번째 행은 $x_i$의 이웃을 결합하는 계수다.

고역 통과 필터(high-pass filter)는 $h(\widetilde A_w)=I-\widetilde A_w$다. 시점 $t$의 좌표에 적용한 식 (3)의 행별 계산은 다음과 같다. 여기서 $x_i$는 $X_t$의 $i$번째 점이다.

$$
\bigl(h(\widetilde A_w)X_t\bigr)_i
= x_i-\sum_{j=1}^{N}(\widetilde A_w)_{ij}x_j.
$$

필터는 중심점의 좌표에서 이웃 좌표의 가중 결합을 뺀다. 이 3차원 잔차의 $\ell_2$ 노름이 큰 점에 높은 순위를 매기면 모서리나 윤곽처럼 국소 변화가 큰 위치를 우선해서 고를 수 있다.

식 (2)의 $\widehat h$는 고유성분별 주파수 응답을 나타낸다. $\widetilde\lambda_i$를 $\widetilde A_w$의 고윳값이라 하면 필터가 해당 고유벡터에 곱하는 계수는 $1-\widetilde\lambda_i$다.

$$
\widehat h(\widetilde A_w)=\operatorname{diag}(1-\widetilde\lambda_1,\ldots,1-\widetilde\lambda_N).
$$

논문이 제시한 고윳값 순서에서는 작은 고윳값으로 갈수록 응답이 커진다. 1에 가까운 고윳값에 대응하는 성분은 응답이 작아진다.

## 역확산 말기에 고주파 점을 더 남기는 TF-Encoder

역확산의 정성 예시에서는 전체 형상이 먼저 잡히고 세부가 마지막에 나타난다. TF-Encoder는 역확산 초반인 $T$ 쪽에서 가장 먼 점 샘플링(farthest point sampling, FPS)을 쓰고, 말기인 $0$ 쪽에서 그래프 필터와 FPS를 함께 쓴다. 혼합 구간에서는 목표 $M$개 중 $\zeta M$개를 고역 통과 점수로 고르고, 나머지 $(1-\zeta)M$개는 FPS로 샘플링한다. $\tau$는 두 전략을 가르는 임계 시점이다.

특성은 PVCNN 백본에서 복셀 격자로 모은다. 정규화 좌표 $(x_i,y_i,z_i)$와 복셀 해상도 $r$를 사용해 각 점의 격자 인덱스를 $(\lfloor rx_i\rfloor,\lfloor ry_i\rfloor,\lfloor rz_i\rfloor)$로 계산한다. 식 (4)의 지시함수 합을 복셀 $(m,p,q)$에 속한 점 인덱스 집합 $S_{m,p,q}$의 합으로 풀어 쓰면, 점 개수 $K_{m,p,q}=|S_{m,p,q}|>0$인 복셀의 특성은 다음과 같다.

$$
\mathbf V_{m,p,q}=\frac{1}{K_{m,p,q}}\sum_{i\in S_{m,p,q}} f_i.
$$

$f_i$는 점 $i$의 입력 특성이다. 복셀 격자에 3D 합성곱, Swish, GroupNorm을 적용하면 공간 크기 $L\times L\times L$에 채널 $D$개를 가진 잠재 볼륨 $\widetilde V$가 나온다. 샘플링 결과 $X_t^\star$로 이 볼륨을 삼선형 보간(trilinear interpolation)해 조회하면 $M<N$개의 잠재 특성을 담은 $\widehat X_t\in\mathbb R^{M\times D}$를 얻는다. $X_t^\star$와 입력 점 구름 $X_t$의 좌표는 위치 임베딩과 업샘플링에 사용하도록 보존한다.

![시점에 따라 FPS 또는 FPS와 고역 통과 필터를 사용해 잠재 볼륨을 조회하는 도식](/assets/img/posts/tfdm-time-variant-frequency-based-point-cloud-di/figure4.png){: w="700" }
_그림 4. 역확산의 시점에 따라 다운샘플링 전략이 달라진다. 샘플링 결과로 복셀의 잠재 특성을 조회한다._

## 같은 잠재점을 두 공간 순서로 읽는 DM-Block

DM-Block은 공간 채움 곡선(space-filling curve)으로 잠재점에 순서를 부여한다. 식 (6)을 행 인덱스로 풀면, $X_t^\star$의 좌표에 곡선 $c$를 적용해 정한 순열을 $\pi_c$라 할 때 직렬화 결과의 $i$번째 행은 $\widehat X_t$의 $\pi_c(i)$번째 행이다. $i$는 1부터 $M$까지이고, 각 행의 특성 차원은 $D$다. 이 순서는 공간상 가까운 점의 관계를 시퀀스에서도 보존하기 위해 쓰인다.

두 스트림은 같은 점 집합을 각각 첫 블록에서 직렬화한다. 최종 모델이 사용하는 순서는 Z 순서와 전치 Z 순서다. 각 스트림 안에서는 양방향 상태 공간 모델(state space model, SSM)이 하나의 순서를 앞뒤로 읽는다. Mamba 블록은 입력 $\mathcal Z_{l-1}$을 층 정규화하고, 선형층과 인과적 1D 합성곱을 거쳐 순방향 출력 $\mathcal Z_l^f$와 역방향 출력 $\mathcal Z_l^b$를 구한다. 정규화한 입력을 별도의 선형층과 SiLU에 통과시키면 게이트 $\mathcal Z'$를 얻는다. 식 (7)의 마지막 줄은 두 방향의 출력을 더한 뒤 게이트를 원소별로 곱하고, 선형층의 출력에 블록 입력을 잔차로 더한다.

$$
\mathcal Z_l=\operatorname{Linear}\bigl(\mathcal Z'\odot(\mathcal Z_l^f+\mathcal Z_l^b)\bigr)+\mathcal Z_{l-1}.
$$

두 스트림이 각각 내놓은 $M\times D$ 특성에는 학습 가능한 채널별 스케일과 이동을 적용한다. 이어 채널 축으로 연결해 $M\times2D$를 만들고, 투영층으로 $M\times D$에 되돌린다. 채널별 아핀 변환은 행 순서를 보존하므로, 같은 점의 특성을 연결하려면 두 스트림의 행이 같은 점을 가리켜야 한다.

디코더는 융합된 잠재점을 좌표와 함께 복셀화한 뒤 3D 합성곱을 적용한다. 인코더에서 보존한 $X_t$의 $N$개 좌표로 디코더 볼륨을 삼선형 보간해 조회하고, 각 점의 세 좌표 성분에 대한 노이즈를 예측한다.

## ShapeNet-v2 의자·비행기·자동차 생성

ShapeNet-v2의 의자·비행기·자동차 실험은 학습과 테스트에서 형상당 5,000점 중 2,048점을 샘플링한다. 데이터셋 전체에 정규화를 적용하고, 전처리와 분할은 PointFlow를 따른다. 설정값은 $k=32$, $T=1{,}000$, $\tau=50$, $\zeta=0.875$다. Mamba는 256개 잠재점에 적용하며, 스트림당 블록 8개와 잠재 크기 512를 사용한다. 범주별 학습은 A100 80 GB에서 배치 크기 32로 10,000에폭 진행했다. 논문에 명시된 최적화 설정은 Adam, 학습률 0.0002, 가중치 감쇠 0.98이다.

1-NNA는 생성 형상과 실제 형상을 합쳐 두고 하나씩 제외하며 평가한 1-최근접 이웃 분류 정확도다. 정확도를 백분율 $a$로 쓰면 1-NNA-Abs50은 $|a-50|$이다. 이 값이 작을수록 분류 정확도가 50%에 가깝다. 커버리지(coverage, COV)는 생성 형상과 한 번 이상 대응된 참조 형상의 비율이다. 두 지표에서 형상 간 거리는 최근접 점 거리에 기반한 CD(Chamfer distance)나 점 집합 간 운송 비용을 재는 EMD(Earth mover’s distance)로 구한다. 원문 표 1의 캡션에서 거리 배율은 CD에 $10^3$, EMD에 $10^2$다.

표 1에서 범주별 주요 비교를 발췌했다. 네 지표의 단위는 %다.

| 범주 | 모델 | 1-NNA-Abs50 CD ↓ | 1-NNA-Abs50 EMD ↓ | COV CD ↑ | COV EMD ↑ |
|---|---|---:|---:|---:|---:|
| 의자 | DiT-3D | 0.89 | 0.73 | 52.45 | 54.32 |
| 의자 | TFDM | 3.25 | 1.68 | 49.84 | 54.98 |
| 비행기 | DiT-3D | 12.35 | 8.67 | 53.16 | 54.39 |
| 비행기 | TFDM | 18.31 | 8.88 | 51.38 | 52.25 |
| 자동차 | DiT-3D | 1.76 | 0.65 | 50.00 | 56.38 |
| 자동차 | FrePolad | 1.89 | 0.26 | 50.14 | 55.23 |
| 자동차 | TFDM | 4.21 | 0.14 | 50.56 | 57.90 |

자동차에서 TFDM은 원문 표 1의 EMD 기준 두 지표와 CD 기준 COV에서 가장 좋은 값을 기록했다. 같은 범주의 CD 기준 1-NNA-Abs50에서는 [DiT-3D](/posts/DiT-3D/)와 FrePolad가 앞섰다. 의자에서 TFDM이 DiT-3D보다 앞선 지표는 COV EMD였고, 비행기에서는 DiT-3D가 네 지표에서 모두 앞섰다.

![비행기, 의자, 자동차의 점 구름 생성 예시를 여러 모델과 비교한 그림](/assets/img/posts/tfdm-time-variant-frequency-based-point-cloud-di/figure3.jpg){: w="800" }
_그림 3. 위에서부터 비행기, 의자, 자동차의 생성 예시다. 세로 구분선 오른쪽 세 열은 TFDM의 결과다._

## 자동차의 구성 비교와 의자의 샘플링 설정

표 2는 ShapeNet-v2 자동차 범주에서 잠재 블록, 직렬화, 주파수 기반 샘플링을 바꾼 결과다. 지표의 단위는 %다.

| 행 | 직렬화 | 주파수 샘플링 | 잠재 블록 | 1-NNA-Abs50 CD ↓ | 1-NNA-Abs50 EMD ↓ | COV CD ↑ | COV EMD ↑ |
|---|---|---|---|---:|---:|---:|---:|
| (a) | 없음 | 없음 | Conv | 9.24 | 5.95 | 45.26 | 50.43 |
| (b) | 없음 | 없음 | Transformer | 6.21 | 1.43 | 49.65 | 54.15 |
| (c) | Hilbert | 없음 | Mamba | 5.98 | 1.10 | 49.10 | 54.21 |
| (d) | Hilbert | 적용 | Mamba | 4.76 | 0.85 | 49.99 | 56.10 |
| (e) | Hilbert + 전치 Hilbert | 없음 | Mamba | 4.64 | 0.64 | 50.11 | 55.73 |
| (f) | Hilbert + 전치 Hilbert | 적용 | Mamba | 4.53 | 0.35 | 50.25 | 56.65 |
| (g) | Z + 전치 Z | 적용 | Mamba | 4.21 | 0.14 | 50.56 | 57.90 |

직렬화와 잠재 블록이 같은 (c)와 (d), (e)와 (f)에서는 주파수 샘플링을 적용한 행의 네 지표가 모두 좋았다. 주파수 샘플링을 적용한 단일 Hilbert 구성 (d)와 전치 Hilbert를 더한 구성 (f)의 1-NNA-Abs50 EMD는 각각 0.85%, 0.35%였다. 같은 두 스트림 구성에서 곡선 쌍을 바꾼 (f)와 (g)에서는 Z 계열이 네 지표에서 앞섰다.

직렬화 없는 Transformer (b)와 Hilbert 직렬화를 적용한 Mamba (c)를 비교하면, Mamba 구성에서 두 1-NNA-Abs50 값은 낮아지고 COV CD는 49.65%에서 49.10%로 떨어진다. 두 행에서는 잠재 블록과 직렬화가 함께 바뀐다.

의자 범주의 표 5는 임계 시점과 고주파 비율을 바꾼 결과다. 시험한 세 조합에서는 $\tau=50$, $\zeta=0.875$가 네 지표에서 가장 좋은 값을 기록했다.

| $\tau$ | $\zeta$ | 1-NNA-Abs50 CD (%) ↓ | 1-NNA-Abs50 EMD (%) ↓ | COV CD (%) ↑ | COV EMD (%) ↑ |
|---:|---:|---:|---:|---:|---:|
| 25 | 0.875 | 3.54 | 1.99 | 49.01 | 53.99 |
| 50 | 0.875 | 3.25 | 1.68 | 49.84 | 54.98 |
| 50 | 0.75 | 4.15 | 2.37 | 48.93 | 53.46 |

TF-Encoder는 학습 파라미터가 없는 그래프 필터로 주파수 점수를 구하고, 미리 정한 임계 시점과 고주파 점의 비율로 샘플링 전략을 바꾼다. 저자들은 주파수 분석을 신경망에 직접 결합해 함께 학습하는 방식을 후속 과제로 제안한다.

## V100에서 측정한 단일·이중 스트림 변형의 비용

표 3의 비용 비교는 V100에서 배치 크기 32로 측정했다. 학습 시간과 추론 시간은 의자·비행기·자동차 세 범주의 평균이다.

| 모델 | 파라미터(백만) | 학습 시간(GPU 시간) | 추론 시간(초) | 1-NNA-Abs50 EMD (%) ↓ |
|---|---:|---:|---:|---:|
| TIGER | 70.11 | 164 | 9.73 | 2.24 |
| DiT-3D | 711.88 | 1,688 | 100.13 | 0.65 |
| LION | 144.25 | 550 | 27.12 | 1.14 |
| TFDM 단일 스트림 | 48.84 | 138 | 8.12 | 0.85 |
| TFDM 두 스트림 | 70.25 | 192 | 11.41 | 0.14 |

DiT-3D의 파라미터 수와 추론 시간은 두 스트림 TFDM의 각각 약 10배와 8.8배였다. TIGER는 두 스트림 TFDM과 파라미터 수가 비슷하고 학습과 추론이 더 빨랐다. 단일 스트림 TFDM은 표에 나온 모델 중 파라미터 수와 두 시간 지표가 가장 작았다. 두 TFDM 변형의 추론 시간은 단일 스트림 8.12초, 두 스트림 11.41초였으며, 같은 표의 EMD 기준 1-NNA-Abs50은 각각 0.85%, 0.14%였다.

## 범주 조건을 주지 않은 ShapeNet-v2 공동 생성

저자들은 ShapeNet-v2의 열 범주를 범주 조건 없이 한 모델로 공동 학습했다. 같은 조건에서 학습한 비교 모델 가운데 TFDM이 표 4의 네 지표에서 가장 좋은 값을 기록했다.

| 모델 | 1-NNA-Abs50 CD (%) ↓ | 1-NNA-Abs50 EMD (%) ↓ | COV CD (%) ↑ | COV EMD (%) ↑ |
|---|---:|---:|---:|---:|
| DPM | 9.71 | 21.54 | 43.65 | 38.94 |
| PVD | 7.52 | 17.43 | 44.12 | 44.32 |
| TIGER | 0.88 | 0.98 | 56.25 | 57.64 |
| TFDM | 0.85 | 0.43 | 56.41 | 60.68 |
