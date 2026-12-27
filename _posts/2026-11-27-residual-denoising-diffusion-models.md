---
title: "Residual Denoising Diffusion Models"
seo_title: "RDDM 논문 리뷰: 잔차와 잡음을 나눈 확산으로 영상 복원"
date: 2026-11-27 09:46:46 +0900
permalink: /posts/residual-denoising-diffusion-models/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-restoration, residual-learning, image-generation]
description: "RDDM은 목표 영상에서 열화 입력으로 향하는 잔차와 가우시안 잡음에 별도의 확산 스케줄을 둔다. 이 구성으로 영상 생성과 복원의 출발점을 정하고, 과제마다 잔차와 잡음 중 무엇을 직접 예측할지 비교한다."
related: [ddpm, ddim]
paper:
  authors: "Jiawei Liu, Qiang Wang, Huijie Fan, Yinong Wang, Yandong Tang, Liangqiong Qu"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Chinese Academy of Sciences", "University of Chinese Academy of Sciences", "Shenyang University", "The University of Hong Kong"]
  code: "https://github.com/nachifur/RDDM"
---

## 목표 영상을 열화 입력으로 이동시키는 잔차

그림자가 있는 사진을 복원할 때는 출발점으로 삼을 입력 영상이 이미 주어진다. Residual Denoising Diffusion Models(RDDM)는 깨끗한 목표 영상에서 이 입력으로 향하는 변화와 무작위 잡음을 정방향 과정에 따로 넣는다. 복원 역과정은 잡음이 섞인 입력에서 시작해 두 성분을 제거한다.

[DDPM](/posts/ddpm/)과 [DDIM](/posts/ddim/)의 정방향 과정은 목표 영상과 가우시안 잡음을 섞는다. 이를 복원에 적용한 여러 방법은 열화 영상을 역과정의 네트워크에 조건으로 제공한다. InDI와 I2SB는 정방향 혼합에도 입력 영상을 포함한다. 논문은 두 방법이 목표 영상이나 그 선형 변환을 추정한다고 설명한다. RDDM에서는 입력으로 향하는 잔차(residual)와 잡음을 각각 예측 대상으로 삼는다.

목표 영상을 $I_0$, 열화 입력을 $I_{\mathrm{in}}$, 시점 $t$의 중간 영상을 $I_t$로 둔다. 잔차는 $I_{\mathrm{res}}=I_{\mathrm{in}}-I_0$이다. 식 (6)의 한 스텝은 $I_{t-1}$에 평균이 $\alpha_t I_{\mathrm{res}}$이고 공분산이 $\beta_t^2\mathbf I$인 가우시안 증분을 더한다. $\alpha_t$는 입력 방향으로 이동하는 양을, $\beta_t^2$는 이 스텝이 추가하는 잡음의 분산을 정한다. $\mathbf I$는 단위행렬이다.

목표 영상과 잔차를 고정하고 식 (6)의 전이를 누적하면 잔차 이동 계수와 독립 가우시안 증분의 분산이 각각 더해진다. 식 (7)은 이 주변분포(marginal distribution)에서 $I_t$를 직접 샘플링하는 형태다.

$$
\begin{aligned}
\bar\alpha_t &= \sum_{i=1}^{t}\alpha_i,
&
\bar\beta_t &= \sqrt{\sum_{i=1}^{t}\beta_i^2},\\
I_t &= I_0+\bar\alpha_t I_{\mathrm{res}}+\bar\beta_t\epsilon,
&
\epsilon &\sim \mathcal N(0,\mathbf I).
\end{aligned}
$$

이 식으로 중간 상태 $I_1,\ldots,I_{t-1}$을 거치지 않고 학습용 $I_t$를 합성할 수 있다. $\bar\alpha_T=1$이면 평균은 $I_{\mathrm{in}}$에 도달하고 끝점은 $I_T=I_{\mathrm{in}}+\bar\beta_T\epsilon$이 된다. 논문은 그림자 제거의 끝점 분산으로 $\bar\beta_T^2=0.01$을 예로 든다. 무조건 영상 생성에서는 $I_{\mathrm{in}}=0$, $\bar\beta_T^2=1$로 두어 역과정을 표준정규 잡음에서 시작한다.

![순수 잡음에서 시작하는 생성과 잡음이 섞인 열화 영상에서 시작하는 복원](/assets/img/posts/residual-denoising-diffusion-models/figure3.jpg){: w="800" }
_그림 3. 위쪽의 얼굴 생성은 순수 잡음에서 시작하고, 아래쪽의 그림자 제거는 잡음이 더해진 입력에서 시작한다. 주황색 화살표는 정방향, 회색 화살표는 역방향을 가리킨다._

## 역전이에서 잔차를 되돌리고 잡음 분산을 배분하는 법

역과정에서 잔차와 잡음의 추정값을 각각 $I_{\mathrm{res}}^\theta$, $\epsilon_\theta$로 쓰면, 식 (7)에서 목표 영상의 추정값은 $I_0^\theta=I_t-\bar\alpha_t I_{\mathrm{res}}^\theta-\bar\beta_t\epsilon_\theta$다. 식 (10)은 목표 영상과 잔차 추정값을 식 (11)의 가우시안 역전이에 대입한다.

식 (11)은 이전 시점의 기준점 $I_0+\bar\alpha_{t-1}I_{\mathrm{res}}$에 현재 상태의 표준화 잡음을 $\sqrt{\bar\beta_{t-1}^2-\sigma_t^2}$만큼 남긴다. 여기에 독립 표준정규 잡음 $\epsilon_t$를 $\sigma_t$만큼 더한다. 실제 목표 영상과 잔차를 고정하고 정방향 주변분포를 따르는 $I_t$에 이 전이를 적용하면, 두 잡음 항의 분산 합은 $\bar\beta_{t-1}^2$가 된다. 현재 상태 $I_t$가 주어졌을 때 역전이의 조건부 공분산은 새 잡음이 만드는 $\sigma_t^2\mathbf I$다. 표준화 편차에 두 추정값을 대입하면 $\epsilon_\theta$가 남고, $I_0^\theta$를 풀어 쓰면 식 (12)의 업데이트가 된다.

$$
\begin{aligned}
I_{t-1}={}&I_t-(\bar\alpha_t-\bar\alpha_{t-1})I_{\mathrm{res}}^\theta\\
&-\left(\bar\beta_t-\sqrt{\bar\beta_{t-1}^2-\sigma_t^2}\right)\epsilon_\theta
+\sigma_t\epsilon_t,\\
\sigma_t^2={}&\eta\,\frac{\beta_t^2\bar\beta_{t-1}^2}{\bar\beta_t^2},
\qquad \epsilon_t\sim\mathcal N(0,\mathbf I).
\end{aligned}
$$

첫 차감 항은 한 스텝의 잔차 이동을 되돌린다. 두 번째 차감 항은 현재 잡음 진폭과 이전 시점에 남겨 둘 잡음 진폭의 차이를 제거한다. $\eta=0$이면 새 잡음 항이 사라지고 두 번째 차감 계수는 식 (13)의 $\bar\beta_t-\bar\beta_{t-1}$이 된다. 시작 영상 $I_T$가 주어지면 이후 업데이트는 결정적이다. $\eta=1$인 경우에도 $\bar\beta_t>0$이면 $\beta_t^2\leq\bar\beta_t^2$이므로 $\sigma_t^2\leq\bar\beta_{t-1}^2$가 성립해 근호 안의 값은 0 이상이다. 마지막 $t=1$ 전이에 $\bar\alpha_0=\bar\beta_0=0$을 대입하면, 두 성분의 추정값으로 얻는 출력은 그 스텝의 $I_0^\theta$다.

## 한 성분을 예측하고 다른 성분을 환산할 때의 경계

학습에서는 $I_0$와 $I_{\mathrm{in}}$으로 잔차를 만들고, 표준정규 잡음을 뽑아 식 (7)로 $I_t$를 합성한다. 기본 정식화에서 네트워크의 입력은 $(I_t,t,I_{\mathrm{in}})$이다. 식 (14)와 (15)는 각각 실제 잔차와 실제 잡음에 대한 제곱 노름 오차의 기댓값이며, 가중치 $\lambda_{\mathrm{res}},\lambda_\epsilon\in\{0,1\}$이 어느 성분을 학습할지 정한다.

샘플링에서는 $I_t$와 $I_{\mathrm{in}}$이 주어진다. 식 (7)에 $I_0=I_{\mathrm{in}}-I_{\mathrm{res}}$를 대입한 식 (16)을 이용하면 한 성분의 예측값으로 다른 성분을 계산할 수 있다.

$$
I_t=I_{\mathrm{in}}+(\bar\alpha_t-1)I_{\mathrm{res}}+\bar\beta_t\epsilon.
$$

| 방식 | 네트워크가 직접 예측하는 값 | 식 (16)으로 얻는 값 |
|---|---|---|
| SM-Res | $I_{\mathrm{res}}^\theta$ | $\epsilon_\theta=(I_t-I_{\mathrm{in}}-(\bar\alpha_t-1)I_{\mathrm{res}}^\theta)/\bar\beta_t$ |
| SM-N | $\epsilon_\theta$ | $I_{\mathrm{res}}^\theta=(I_t-I_{\mathrm{in}}-\bar\beta_t\epsilon_\theta)/(\bar\alpha_t-1)$ |
| SM-Res-N | $I_{\mathrm{res}}^\theta$, $\epsilon_\theta$ | 두 예측값을 역전이에 직접 사용 |

환산은 분모가 0이 아닌 구간에서 성립한다. $\bar\beta_t=0$이면 상태에서 잡음 항이 사라져 SM-Res의 잡음 환산이 정의되지 않는다. $\bar\alpha_t=1$이면 정방향 평균이 입력에 도달하면서 식 (16)의 잔차 항이 사라져 SM-N의 잔차 환산이 정의되지 않는다.

표 1은 과제별로 샘플링 스텝 수를 고정하고 예측 대상을 바꿨을 때의 결과다.

| 과제·데이터셋 | 스텝 | 지표 | SM-Res | SM-N | SM-Res-N |
|---|---:|---|---:|---:|---:|
| 생성 · CelebA $64\times64$ | 10 | FID ↓ | 31.47 | 23.25 | 28.90 |
| 생성 · CelebA $64\times64$ | 10 | IS ↑ | 1.73 | 2.05 | 1.78 |
| 그림자 제거 · ISTD | 5 | MAE ↓ | 4.76 | 81.01 | 4.67 |
| 그림자 제거 · ISTD | 5 | PSNR ↑ | 30.72 | 11.34 | 30.91 |
| 그림자 제거 · ISTD | 5 | SSIM ↑ | 0.959 | 0.175 | 0.962 |
| 저조도 향상 · LOL | 2 | PSNR ↑ | 25.39 | 16.30 | 23.90 |
| 저조도 향상 · LOL | 2 | SSIM ↑ | 0.937 | 0.649 | 0.931 |
| 빗방울 제거 · RainDrop | 5 | PSNR ↑ | 31.96 | 19.15 | 32.51 |
| 빗방울 제거 · RainDrop | 5 | SSIM ↑ | 0.9509 | 0.7179 | 0.9563 |

SM-N은 얼굴 생성에서 FID와 IS가 가장 좋았고, 세 복원 과제에서는 PSNR이 가장 낮았다. 그림자 제거와 빗방울 제거에서는 두 성분을 직접 예측하는 SM-Res-N이, 저조도 향상에서는 잔차만 예측하는 SM-Res가 가장 높은 PSNR을 기록했다. 저자들은 잡음 추정값을 잔차로 환산하는 방식이 이 복원 과제들에 적합하지 않을 가능성을 제시한다.

자동 목적 선택 알고리즘(Automatic Objective Selection Algorithm, AOSA)은 새 과제에서 SM-Res와 SM-N 중 하나를 고르는 방법이다. 하나의 네트워크로 잔차와 잡음을 함께 학습하다가 단일 성분 예측으로 전환한다. 논문이 보고한 추가 학습은 1,000회 미만이다.

## DDIM 계수 변환과 CelebA 스케줄 비교

무조건 생성에서는 $I_{\mathrm{in}}=0$이므로 $I_{\mathrm{res}}=-I_0$이다. 식 (7)에 이를 대입하면 목표 영상의 계수는 $1-\bar\alpha_t$, 표준정규 잡음의 계수는 $\bar\beta_t$가 된다. 기존 확산의 식 (3)에 나오는 단계별 누적곱을 $A_t$로 쓰면, 두 계수의 대응은 $1-\bar\alpha_t=\sqrt{A_t}$와 $\bar\beta_t=\sqrt{1-A_t}$다. RDDM의 $\bar\alpha_t$는 단계별 잔차 이동 계수의 합이다. 논문은 식 (17)에서 계수를 변환하고 역전이 분산을 대응시켜 DDPM과 DDIM의 샘플링을 RDDM의 SM-N으로 표현한다.

표 3(a)는 사전학습된 모델을 변환해 CelebA $256\times256$에서 측정한 FID를 비교한다. 5~20스텝에서 두 결과의 차이는 최대 0.16이고, 100스텝에서는 1.26이다. 저자들은 계수 변환 과정의 수치 표현 오차가 스텝을 거치며 누적됐을 가능성을 제시한다.

| 샘플러 | 5스텝 FID ↓ | 10스텝 | 15스텝 | 20스텝 | 100스텝 |
|---|---:|---:|---:|---:|---:|
| DDIM | 69.60 | 40.45 | 32.67 | 30.61 | 23.66 |
| DDIM → RDDM | 69.60 | 40.41 | 32.71 | 30.77 | 24.92 |

표 2의 CelebA $64\times64$ 실험에서는 스케줄마다 같은 네트워크 구조와 학습·평가 조건으로 재학습하고, SM-N의 결정적 샘플링을 10스텝 적용했다. 표에서 잔차 이동량과 잡음 분산 증분은 각각 $\alpha_t$와 $\beta_t^2$에 해당한다.

| 스케줄 | FID ↓ | IS ↑ |
|---|---:|---:|
| 선형 DDIM | 28.39 | 2.05 |
| Scaled linear | 28.15 | 2.00 |
| Squared cosine | 47.21 | 2.64 |
| 잔차 이동량 일정 · 잡음 분산 증분 일정 | 38.35 | 2.22 |
| 잔차 이동량 선형 증가 · 잡음 분산 증분 선형 증가 | 40.03 | 2.45 |
| 잔차 이동량 선형 감소 · 잡음 분산 증분 선형 감소 | 27.82 | 2.26 |
| 잔차 이동량 선형 감소 · 잡음 분산 증분 선형 증가 | 23.25 | 2.05 |

잔차 이동량을 선형으로 줄이고 잡음 분산 증분을 선형으로 늘리는 조합이 가장 낮은 FID를 얻었다. 정방향에서 $t$가 작은 구간에 더 큰 잔차 이동량과 더 작은 잡음 분산 증분을 배정하는 조합이다. 역과정에서는 이 구간에 마지막으로 도달하므로, 후반에 잔차를 더 크게 되돌린다는 설계와 맞는다. 제곱 코사인 스케줄은 IS와 FID가 모두 가장 높아 두 지표에서 순위가 갈렸다.

## 누적량 시간 조건과 부분적 경로 독립성

그림 5(e, f)는 사전학습된 CelebA $256\times256$ 모델을 10스텝으로 샘플링하며 잔차와 잡음 스케줄을 각각 바꾼 결과다. 잔차 스케줄만 바꿨을 때 잡음 제거는 대체로 유지됐고 얼굴의 특성이 크게 달라진 예가 나왔다. 저자들은 식 (16)에서 잡음 예측값을 잔차로 환산하는 계수가 달라지는 점을 가능한 원인으로 제시한다. 잡음 스케줄을 바꾼 실험에서는 같은 시점 $t$가 학습 때와 다른 잡음 강도를 가리키면서 잡음 제거가 실패했다. 스케줄 조정에는 식 (18)의 정규화 거듭제곱 함수 $P(x,a)=x^a/\int_0^1 u^a\,du$를 사용했다. $x=t/T$이고 $a$는 곡선 형태를 조절한다.

그림 6(c)의 구성은 두 성분을 별도 네트워크로 직접 예측하고, 잔차 네트워크에는 $\bar\alpha_t T$, 잡음 네트워크에는 $\bar\beta_t T$를 시간 조건으로 준다. 스케줄이 바뀌면 각 네트워크의 시간 조건도 해당 성분의 누적 계수를 따라 바뀐다. 식 (19)는 결정적 전이의 상태 차이를 두 누적 계수의 증분으로 표현한다. 이를 연속형으로 쓴 식 (20)은 영상 변화량을 잔차 계수 방향과 잡음 계수 방향으로 분해한다.

$$
dI(t)=
I_{\mathrm{res}}^\theta\bigl(I(t),\bar\alpha(t)T,0\bigr)\,d\bar\alpha(t)
+
\epsilon_\theta\bigl(I(t),\bar\beta(t)T,0\bigr)\,d\bar\beta(t).
$$

두 네트워크가 공유하는 $I(t)$에는 두 성분이 모두 들어 있다. 시간 조건을 나눈 뒤에도 잡음 강도가 잔차 추정을, 잔차 이동량이 잡음 추정을 바꿀 수 있다. 식 (21)은 이 두 교차 편미분이 각각 0에 가깝다는 근사다. 두 예측을 계수 평면 위의 매끄러운 벡터장으로 놓으면, 그린 정리(Green’s theorem)에 따라 같은 시작점과 끝점을 잇는 두 경로의 적분 차이는 두 경로 사이 영역에서 교차 편미분의 차이를 적분한 값과 연결된다. 논문은 교차 민감도가 작은 범위에서 스케줄을 바꿔도 영상의 의미가 비슷하게 유지된 관찰을 이 근사로 설명한다. 두 스케줄을 $P(x,5)$로 바꾼 경우에는 시각적 불일치가 나타났다.

끝점 $I_T$에서 잔차를 먼저 제거하는 경로는 $I_0+\bar\beta_T\epsilon$을 거쳐 잡음을 제거한다. 잡음을 먼저 제거하는 경로는 $I_{\mathrm{in}}$을 거쳐 잔차를 제거한다. 그림 6(d2)에서는 잔차를 제거하는 동안 영상의 의미가 바뀌었고, 그림 6(d3)에서는 잡음을 먼저 제거했을 때 생성 다양성이 크게 줄었다. 저자들은 이 관찰을 잔차가 이동 방향을 정하고 잡음이 결과의 다양성에 기여한다는 해석의 근거로 삼는다.

## 배치 크기 1과 2~5스텝에서의 복원 비교

논문은 복원 과제에 동일한 U-Net 구조를 쓰고, 배치 크기 1과 $\ell_1$ 손실로 학습했다고 보고한다. 표 3(b–d)에서 RDDM은 ISTD 그림자 제거와 RainDrop 빗방울 제거에 각각 5스텝, LOL 저조도 향상에 2스텝을 사용했다.

| 과제·데이터셋 | 방법 | PSNR ↑ | SSIM ↑ | MAE ↓ | LPIPS ↓ |
|---|---|---:|---:|---:|---:|
| 그림자 제거 · ISTD 전체 영상 | RDDM | 30.91 | 0.962 | 4.67 | — |
| 그림자 제거 · ISTD 전체 영상 | DMTN | 30.42 | 0.965 | 4.72 | — |
| 저조도 향상 · LOL | RDDM | 25.392 | 0.937 | — | 0.116 |
| 저조도 향상 · LOL | LLFlow | 25.19 | 0.93 | — | 0.11 |
| 빗방울 제거 · RainDrop | RDDM | 32.51 | 0.9563 | — | — |
| 빗방울 제거 · RainDrop | RainDiff64 | 32.29 | 0.9422 | — | — |
| 빗방울 제거 · RainDrop | RainDiff128 | 32.43 | 0.9334 | — | — |

세 과제에서 RDDM은 표 3에 보고된 전체 영상 PSNR 가운데 가장 높았다. ISTD의 전체 영상 SSIM은 DMTN이, LOL의 LPIPS는 LLFlow가 RDDM보다 좋았다. RainDrop의 비교 모델 가운데 RDDM에 가장 가까운 값은 PSNR에서 RainDiff128, SSIM에서 RainDiff64가 기록했다.

논문은 복원 평가에 흐림 제거도 포함했다. 인페인팅에는 중앙 마스크와 불규칙 마스크를 적용했다. 영상 변환 예제에서는 잔차를 제거해 영상의 의미를 옮긴 뒤 잡음을 제거해 세부를 생성한다. 저자들은 실험 범위를 주어진 설정의 과제별 비교와 적용 예시로 두었다.

![얼굴 생성, 그림자 제거, 저조도 향상, 인페인팅과 영상 변환 예제](/assets/img/posts/residual-denoising-diffusion-models/figure7.jpg){: w="800" }
_그림 7. 패널 (d)는 두 종류의 마스크를 사용한 인페인팅을, 패널 (e)는 잔차 제거와 잡음 제거를 나눈 영상 변환을 보여 준다._
