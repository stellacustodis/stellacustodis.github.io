---
title: "Genuine Knowledge from Practice: Diffusion Test-Time Adaptation for Video Adverse Weather Removal"
seo_title: "Diff-TTA 논문 리뷰: 시험 시점 적응으로 영상 속 악천후 제거"
date: 2026-11-26 01:09:09 +0900
permalink: /posts/genuine-knowledge-from-practice-diffusion-test-t/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, test-time-adaptation, video-restoration, adverse-weather]
description: "Diff-TTA는 프레임 간 상관을 갖는 노이즈를 학습하고, 직전 클립에서 자른 튜블릿으로 현재 클립의 복원 모델을 시험 시점에 보정한다."
related: [ddpm, ddim]
paper:
  authors: "Yijun Yang, Hongtao Wu, Angelica I. Aviles-Rivero, Yulun Zhang, Jing Qin, Lei Zhu"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["The Hong Kong University of Science and Technology (Guangzhou)", "University of Cambridge", "ETH Zurich", "The Hong Kong Polytechnic University", "The Hong Kong University of Science and Technology"]
  arxiv: "https://arxiv.org/abs/2403.07684v1"
  code: "https://github.com/scott-yjyang/DiffTTA"
---

## 프레임 간 정보와 미관측 기상에 대한 적응

비·안개·눈을 한 모델로 다뤄도 빗줄기와 빗방울처럼 학습에 없던 조합에서는 복원 성능이 떨어질 수 있다. 단일 기상 제거 모델은 대상이 바뀌면 별도 학습이나 가중치 교체가 필요할 수 있다. 이미지용 통합 모델인 TransWeather와 WeatherDiffusion은 여러 기상 조건을 한 모델로 다룬다. 동영상에 프레임별로 적용할 경우에는 인접 프레임의 정보를 함께 쓰기 어렵다. 동영상용 ViWS-Net은 기상 토큰으로 프레임 간 정보를 전달하고 적대적 학습으로 기상 유형에 덜 의존하는 특징을 얻는다. 논문에서 비교한 ViWS-Net은 추론 중 가중치를 고정한다.

Diff-TTA는 프레임 간 상관을 갖는 노이즈를 예측하도록 확산 모델을 학습하고, 시험 시점에 가중치를 갱신한다. $k$번째 열화 클립 $\mathbf V_k$는 $N_f$개의 프레임 $I_i$로 구성되며, $\phi$는 이를 복원 클립 $\hat{\mathbf V}_k$로 보내는 DDIM 기반 함수다.

$$
\hat{\mathbf V}_k=\phi(\mathbf V_k),
\qquad
\mathbf V_k=\{I_i\}_{i=1}^{N_f}.
\tag{2}
$$

분류용 시험 시점 적응(test-time adaptation) 방법인 TENT는 시험 데이터의 예측 엔트로피를 낮춰 모델을 갱신한다. 복원 모델인 Diff-TTA는 학습에 사용한 노이즈 예측 손실을 보정에도 쓴다. 직전 클립에서 자른 시공간 패치인 튜블릿(tubelet)에 주입한 노이즈가 예측 목표이므로, 시험 영상에 대응하는 깨끗한 정답 없이도 손실을 계산할 수 있다.

## 양방향 프레임 노이즈를 만드는 두 순회

확산 시간점 $t\in\{1,\ldots,T\}$에서 $\beta_t$는 해당 단계의 노이즈 스케줄 값이고, $\bar\alpha_t=\prod_{s=1}^{t}(1-\beta_s)$는 신호 계수를 정하는 누적곱이다. 깨끗한 입력을 $x_0$, 같은 크기의 표준 가우시안 노이즈를 $\epsilon$이라 하면, 논문이 출발점으로 삼는 DDPM의 노이즈 예측 손실은 다음과 같다.

$$
\mathcal L_S=
\left\|
\epsilon-\epsilon_\theta\left(
\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\ t
\right)
\right\|_2^2.
\tag{1}
$$

$\sqrt{\bar\alpha_t}$는 입력에 남길 신호의 크기를, $\sqrt{1-\bar\alpha_t}$는 섞을 노이즈의 크기를 정한다. 모델은 두 항의 합과 시간점 $t$를 받아 실제로 섞은 노이즈 $\epsilon$을 예측한다.

저자들은 이미지 확산 모델로 동영상의 각 프레임을 개별적으로 노이즈 공간으로 되돌렸을 때 프레임별 노이즈 맵 사이에 상관이 나타났다고 보고한다. 이를 바탕으로 학습에 사용할 노이즈를 시계열로 구성한다. 출발점은 자기회귀 이동평균(autoregressive moving average, ARMA)이다. 식 (3)에서 $t$는 확산 시간점과 별개인 시계열 위치다. $X_t$는 시계열 값, $\varepsilon_t$는 오차, $c$는 상수항이다. 자기회귀항은 이전 값 $p$개를 계수 $\varphi_i$로, 이동평균항은 이전 오차 $q$개를 계수 $\tau_j$로 반영한다.

$$
X_t=c+\varepsilon_t+
\sum_{i=1}^{p}\varphi_i X_{t-i}+
\sum_{j=1}^{q}\tau_j\varepsilon_{t-j}.
\tag{3}
$$

Diff-TTA는 상수항을 0으로 두고, 프레임 위치 $i$의 앞뒤 한 프레임을 반영한다. $\bar\epsilon_i$는 프레임에 적용할 노이즈이고, $\varepsilon_i$는 시퀀스를 구성하는 데 쓰는 오차다. 알고리즘 1은 각 프레임의 두 항을 표준 가우시안에서 표집한다. 각 항의 크기는 $1\times c\times h\times w$이며, 첫 축은 한 프레임을 나타내고 $c,h,w$는 채널·높이·너비다. 식 (4)의 세 항은 현재 프레임의 오차, 이웃 프레임의 노이즈 평균, 이웃 프레임의 오차 평균을 각각 반영한다.

$$
\bar\epsilon_i
=(1-\varphi-\tau)\varepsilon_i
+\varphi\frac{\bar\epsilon_{i-1}+\bar\epsilon_{i+1}}{2}
+\tau\frac{\varepsilon_{i-1}+\varepsilon_{i+1}}{2}.
\tag{4}
$$

논문의 설정값 $\varphi=0.6$, $\tau=0.3$을 대입하면 현재 프레임 오차의 계수는 0.1이다. 이웃의 노이즈 항은 갱신된 값의 영향을 프레임을 따라 전달하고, 이웃의 오차 항은 표집한 오차를 직접 섞는다.

알고리즘 1은 정방향으로 $i=2$부터 $N_f$까지 직전 프레임의 값을 읽어 갱신한다. 이어 같은 시퀀스를 $i=N_f-1$부터 1까지 역방향으로 순회하며 직후 프레임의 값을 읽는다. 식 (4)는 앞뒤 항을 평균한다. 알고리즘은 각 순회에서 해당 방향의 한 이웃에 $\varphi$와 $\tau$를 적용하고 직전에 갱신한 값을 참조한다. 두 순회가 끝난 뒤 시퀀스를 정규화하며, 논문은 이렇게 얻은 시간 노이즈 모델을 $\mathcal T(0,\mathbf I)$로 표기한다.

## 열화 클립을 조건으로 삼는 NAFNet의 노이즈 예측

식 (5)에서 $\hat{\mathbf V}$는 시간 노이즈 $\bar\epsilon$을 섞기 전의 입력이고, $\mathbf V$는 대응하는 열화 조건이다. 학습에서는 깨끗한 정답 클립과 같은 장면의 열화 클립을 사용한다. 시험 시점 보정에서는 직전 클립의 복원 튜블릿과 같은 위치의 열화 튜블릿이 각각 두 자리에 들어간다.

$$
\mathcal L_S=
\left\|
\bar\epsilon-\epsilon_\theta\left(
\sqrt{\bar\alpha_t}\hat{\mathbf V}+
\sqrt{1-\bar\alpha_t}\bar\epsilon,\ \mathbf V,\ t
\right)
\right\|_1.
\tag{5}
$$

추정기는 시간점 $t$에 맞춰 교란한 입력과 열화 조건을 함께 받는다. 손실은 주입한 시간 노이즈와 예측 노이즈의 차이를 $L_1$ 노름으로 계산한다.

노이즈 추정기인 NAFNet은 첫 층과 마지막 층에 3D 합성곱을 적용해 프레임 축을 함께 다룬다. 보충자료에 따르면 네트워크의 폭은 64이고 블록은 44개다. 각 블록에는 SimpleGate와 선형층으로 구성된 시간 임베딩(time embedding)용 MLP가 추가된다.

![Diff-TTA의 학습과 시험 시점 적응 흐름](/assets/img/posts/genuine-knowledge-from-practice-diffusion-test-t/figure3.jpg){: w="800" }
_그림 3. 위는 깨끗한 클립에 섞은 시간 노이즈를 예측하는 학습 과정이다. 아래는 직전 클립에서 얻은 튜블릿으로 가중치를 보정하며 현재 클립을 복원하는 추론 과정이다._

## 직전 클립으로 갱신하는 현재 클립의 DDIM 역과정

확산 튜블릿 자기 보정(Diffusion Tubelet Self-Calibration, Diff-TSC)은 직전의 열화 클립 $\mathbf V_{k-1}$과 복원 결과 $\hat{\mathbf V}_{k-1}$에서 서로 대응하는 시공간 패치를 무작위로 자른다. 열화 튜블릿 $\mathbf A$를 조건으로 두고, 현재 역과정의 시간점 $t$에 맞춰 복원 튜블릿 $\hat{\mathbf A}$에 시간 노이즈를 섞은 뒤 식 (5)의 손실을 계산한다. 가중치 갱신에 쓰는 입력의 크기를 줄이기 위해 실험에서는 공간 크기가 $128\times128$인 튜블릿을 다섯 개 사용했다.

알고리즘 2의 입력은 서로 겹치는 $K$개 클립이다. 사전 학습 가중치를 $\theta$, 현재 적응 가중치를 $\bar\theta$라 하면 처리 순서는 다음과 같다.

```text
각 클립 k를 스트림 순서대로 처리한다.
    θ̄를 사전 학습 가중치 θ로 초기화한다.
    현재 역과정 상태를 알고리즘 1의 시간 노이즈로 초기화한다.
    k > 1이면 직전 열화 클립과 직전 복원 클립에서 튜블릿 쌍을 자른다.

    DDIM이 사용하는 각 시간점 t를 역순으로 방문한다.
        k > 1이면 식 (5)의 튜블릿 손실로 θ̄를 갱신한다.
        현재 열화 클립을 조건으로, 현재 θ̄를 사용해 DDIM 한 단계를 실행한다.

    k > 1이면 현재 복원과 직전 복원의 겹치는 구간을 결합한다.
    현재 복원 결과를 저장한다.
```

한 클립 안에서 보정한 가중치는 같은 시간점의 DDIM 계산과 다음 시간점의 보정에 쓰인다. 다음 클립이 시작되면 가중치는 사전 학습값에서 다시 출발하고, 직전 클립의 열화 입력과 복원 결과가 새 보정 신호를 제공한다. 실험에서는 마지막 층을 고정하고 나머지 네트워크를 학습률 $10^{-6}$의 Lion으로 갱신했다. 결정론적 DDIM 샘플링에는 25스텝을 사용했다.

직전 복원의 잔류 열화가 무작위로 자른 영역에 포함되면 그 성분도 보정에 사용하는 $\hat{\mathbf A}$에 들어간다. 클립 사이에서 기상 조건이 급변하면 직전 클립에서 얻은 보정 신호가 현재 클립의 열화를 충분히 반영하기 어려울 수 있다.

## 혼합 학습의 평균 성능과 안개·눈에서의 순위

학습에는 RainMotion, REVIDE, KITTI-snow의 학습 세트를 합쳐 사용했다. NVIDIA RTX 4090 GPU에서 PyTorch로 학습했으며, 한 배치는 클립 4개, 한 클립은 프레임 5개로 구성했다. 프레임을 $256\times256$으로 무작위 크롭하고 60만 회 반복 학습했다. Lion의 두 계수는 0.9와 0.99였으며, 학습률은 코사인 스케줄로 $2\times10^{-5}$에서 $2\times10^{-7}$까지 낮췄다. 학습의 확산 스케줄은 $T=1000$에서 $\beta_1=0.0001$부터 $\beta_T=0.02$까지 선형 증가한다.

원문 표 1의 `Original Weather` 열은 해당 기상 데이터로 학습하고 같은 기상의 시험 세트에서 평가한 값이다. 아래는 혼합 세트로 학습한 뒤 기상별 시험 세트에서 평가한 결과 중 일부다. 저자들은 비교 모델을 공식 코드로 재학습했다고 보고했다. 값은 PSNR(peak signal-to-noise ratio)과 SSIM(structural similarity) 순이며, 두 지표 모두 높을수록 좋다.

| 방법 | 비 | 안개 | 눈 | 세 조건 보고 평균 |
|---|---:|---:|---:|---:|
| DDMSNET | 29.01 / 0.9188 | 19.50 / 0.8615 | 32.43 / 0.9694 | 26.98 / 0.9166 |
| WeatherDiffusion | 25.86 / 0.9125 | 20.10 / 0.8442 | 26.40 / 0.9113 | 24.12 / 0.8893 |
| ViWS-Net | 31.52 / 0.9433 | 24.51 / 0.9187 | 31.49 / 0.9562 | 29.17 / 0.9394 |
| Diff-TTA | 32.43 / 0.9573 | 24.56 / 0.9148 | 31.86 / 0.9640 | 29.63 / 0.9453 |

Diff-TTA는 표 1 전체에서 세 기상 조건의 보고 평균 PSNR과 SSIM이 가장 높았으며, ViWS-Net보다 각각 0.46과 0.0059 높았다. 안개에서는 Diff-TTA의 PSNR이 더 높고 ViWS-Net의 SSIM이 더 높아 지표에 따라 순위가 갈렸다. 눈에서는 눈 제거용 DDMSNET이 혼합 학습 설정에서도 Diff-TTA보다 두 지표가 모두 높았다.

![학습에서 다룬 비·안개·눈의 프레임 복원 비교](/assets/img/posts/genuine-knowledge-from-practice-diffusion-test-t/figure4.jpg){: w="800" }
_그림 4. 위에서부터 비·안개·눈 예제의 입력, 방법별 복원 결과, 정답을 비교한다. 색상 상자는 잔류 열화와 배경의 세부를 비교하는 확대 영역이다._

## 빗줄기와 빗방울, 눈과 안개가 함께 나타날 때

미관측 기상 실험은 빗줄기와 빗방울이 함께 나타나는 합성 데이터 VRDS와 렌더링으로 눈과 안개를 함께 넣은 RVSD를 사용했다. 전체 데이터는 각각 102개와 110개 영상이며, 저자들은 각 데이터셋에서 20프레임짜리 영상 8개를 무작위로 뽑아 평가했다.

| 방법 | VRDS PSNR | VRDS SSIM | RVSD PSNR | RVSD SSIM |
|---|---:|---:|---:|---:|
| All-in-one | 20.44 | 0.5944 | 19.79 | 0.7509 |
| TransWeather | 21.36 | 0.7136 | 20.25 | 0.7514 |
| TKL | 20.49 | 0.7003 | 19.71 | 0.7370 |
| WeatherDiffusion | 20.73 | 0.6943 | 18.08 | 0.6588 |
| ViWS-Net | 21.57 | 0.7094 | 19.83 | 0.7590 |
| Diff-TTA | **22.57** | **0.7281** | **22.35** | **0.7719** |

표 2에서 Diff-TTA는 두 데이터셋의 평가 표본에서 모두 PSNR과 SSIM이 가장 높았다. RVSD에서는 다음으로 높은 PSNR을 기록한 TransWeather와의 차이가 2.10이었다.

저자들은 별도로 수집한 실제 영상의 예시 프레임을 원문 그림 5에서 비교했다. 제시된 장면에서 Diff-TTA가 비교 방법보다 빗줄기·안개·눈송이를 더 효과적으로 제거했다고 보고했다.

## 확산·시간 노이즈·적응을 차례로 추가한 결과

표 3은 혼합 세트로 학습하고 비·안개·눈 시험 세트에서 평가한 구성 요소 비교 실험(ablation study)이다. 값은 PSNR / SSIM이다.

| 구성 | 비 | 안개 | 눈 | 세 조건 보고 평균 |
|---|---:|---:|---:|---:|
| M1 기본 NAFNet | 29.07 / 0.9514 | 22.64 / 0.8930 | 28.79 / 0.9350 | 26.83 / 0.9264 |
| M2 확산 및 노이즈 예측 추가 | 31.55 / 0.9466 | 23.58 / 0.9041 | 30.48 / 0.9520 | 28.52 / 0.9342 |
| M3 시간 노이즈로 교체 | 32.10 / 0.9530 | 24.31 / 0.9124 | 31.04 / 0.9621 | 29.15 / 0.9425 |
| Diff-TTA 시험 시점 적응 추가 | 32.43 / 0.9573 | 24.56 / 0.9148 | 31.86 / 0.9640 | 29.63 / 0.9453 |

표에 보고된 평균 PSNR의 가장 큰 증가는 기본 NAFNet에 확산을 추가할 때의 1.69였다. 같은 전환에서 비의 SSIM은 0.9514에서 0.9466으로 떨어졌다. M2의 독립 노이즈를 시간 노이즈로 교체한 M3에서는 평균 PSNR이 0.63 높아졌다. 여기에 시험 시점 적응을 더하면 평균 PSNR과 SSIM이 각각 0.48과 0.0028 높아졌다. 그림 6의 미관측 복합 열화 평가에서도 적응을 적용하면 두 데이터셋의 각 평가 영상에서 PSNR이 높아졌다.

![두 미관측 기상 데이터셋에서 적응 적용 여부에 따른 영상별 PSNR 비교](/assets/img/posts/genuine-knowledge-from-practice-diffusion-test-t/figure6.png){: w="700" }
_그림 6. 각 막대는 평가 영상 하나의 PSNR을 비교한다. 왼쪽 패널에는 `VRSD`로 적혀 있고, 원문 캡션과 표 2에서는 해당 데이터셋을 `VRDS`로 표기한다._

## 25스텝 복원의 실행 시간과 적용 범위

보충자료의 표 4는 RTX 4090 GPU에서 $256\times256$ 패치의 5프레임 클립을 처리한 비교다. FLOPs는 논문이 제시한 스텝 수와 함께 표시했다.

| 방법 | FLOPs(G) × 스텝 수 | 실행 시간(초) |
|---|---:|---:|
| IR-SDE | 1896.67 × 100 | 23.42 |
| Refusion | 372.38 × 100 | 12.55 |
| WeatherDiffusion | 1242.01 × 1000 | 542.76 |
| Diff-TTA | 385.14 × 25 | 6.01 |

논문은 시험 시점 적응을 통합한 Diff-TTA의 평균 실행 시간을 6.01초로 보고했다. 같은 입력 크기와 GPU에서 WeatherDiffusion은 약 90배의 시간이 걸렸다. Refusion의 스텝당 FLOPs는 Diff-TTA보다 작았고, Diff-TTA는 스텝 수와 전체 실행 시간이 더 작았다. 저자들은 실시간 적용을 위한 추론 가속과 다른 영상 복원 과제로의 확장을 후속 과제로 남겼다.
