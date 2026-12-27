---
title: "Perception Prioritized Training of Diffusion Models"
seo_title: "P2 가중치 논문 리뷰: 지각을 우선하는 확산 모델 학습"
date: 2026-11-30 00:59:41 +0900
permalink: /posts/perception-prioritized-training-of-diffusion-mod/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, snr, loss-weighting, image-generation]
description: "지각 우선 가중치(P2)는 높은 SNR에서의 노이즈 예측 손실을 줄여 이미지의 구조와 내용을 복원하는 구간에 상대적으로 더 큰 비중을 준다. 논문은 지각 거리와 확률적 복원으로 설계 근거를 제시하고, 생성 품질과 샘플링 스텝 수의 관계를 비교한다."
related: [ddpm, diffusion-models-beat-gans, ddim]
paper:
  authors: "Jooyoung Choi, Jungbeom Lee, Chaehun Shin, Sungwon Kim, Hyunwoo Kim, Sungroh Yoon"
  venue: "CVPR 2022"
  presentation: "Poster"
  institutions: ["Seoul National University", "LG AI Research"]
---

## 정방향 확산의 누적 신호 계수와 SNR

이 논문은 단일 확산 모델의 비조건부 이미지 생성 품질을 높이기 위해 시간별 학습 손실의 가중치를 다시 설계한다. 같은 노이즈 예측기가 거의 깨끗한 이미지부터 원래 내용을 알아보기 어려운 이미지까지 처리하지만, 복원에 필요한 정보는 오염 정도에 따라 달라진다. 저자들은 이 차이를 신호 대 잡음비(signal-to-noise ratio, SNR)로 분석하고, SNR이 높은 구간의 손실 비중을 낮추는 지각 우선 가중치(Perception Prioritized Weighting, P2)를 제안한다.

깨끗한 이미지 $x_0$는 데이터 분포 $p_{\mathrm{data}}$에서 뽑는다. 정방향 확산의 시간은 $t=1,\ldots,T$이고, $\beta_t\in(0,1)$는 한 단계에서 추가하는 노이즈의 분산 계수다. 식 (1)의 전이는 이전 상태 $x_{t-1}$에 $\sqrt{1-\beta_t}$를 곱한 뒤 공분산이 $\beta_t I$인 가우시안 노이즈를 더한다. $I$는 이미지와 같은 차원에 작용하는 항등행렬이다.

$$
q(x_t\mid x_{t-1})
=\mathcal N\bigl(x_t;\sqrt{1-\beta_t}\,x_{t-1},\beta_t I\bigr).
$$

식 (2)를 쓰면 $x_0$에서 $x_t$를 직접 샘플링할 수 있다. $\alpha_t=\prod_{s=1}^{t}(1-\beta_s)$는 시점 $t$까지 원본 신호가 얼마나 남는지 정하는 누적 계수다. 원본 $x_0$, 오염된 이미지 $x_t$, 표준 가우시안 노이즈 $\epsilon\sim\mathcal N(0,I)$는 차원이 같다.

$$
x_t=\sqrt{\alpha_t}\,x_0+\sqrt{1-\alpha_t}\,\epsilon.
$$

식 (4)의 SNR은 신호와 노이즈에 곱한 계수의 제곱 비다.

$$
\mathrm{SNR}(t)=\frac{\alpha_t}{1-\alpha_t}.
$$

누적곱의 각 인자 $1-\beta_t$가 0과 1 사이에 있으므로 $\alpha_t$가 감소하고 SNR도 함께 감소한다. 선형 노이즈 스케줄은 단계별 $\beta_t$를 선형으로 늘린다. 코사인 스케줄은 누적 계수 $\alpha_t$가 코사인 형태를 따르도록 잡는다. 같은 $t$에서도 스케줄에 따라 입력에 남는 신호의 양이 달라진다.

정방향 확산에서는 단계별 변화가 작도록 $\beta_t$를 작게 두고, 종점의 누적 계수 $\alpha_T$가 0에 가까워지도록 스케줄을 설정한다. 식 (2)에서 $\alpha_T$가 0에 가까워지면 원본 신호의 계수는 0에, 노이즈 계수는 1에 접근한다. 생성은 이 종점을 근사하는 표준 가우시안 $x_T\sim\mathcal N(0,I)$에서 출발한다. 식 (3)의 역전이는 노이즈 예측값 $\epsilon_\theta(x_t,t)$로 역전이 평균을 계산하고 분산이 $\sigma_t^2$인 확률 항을 더한다.

$$
x_{t-1}
=
\frac{1}{\sqrt{1-\beta_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\alpha_t}}\epsilon_\theta(x_t,t)\right)
+\sigma_t z,
\qquad z\sim\mathcal N(0,I).
$$

## 지각 거리와 확률적 복원이 보여 주는 SNR 구간

저자들은 CelebA-HQ에서 임의로 뽑은 200개 삼중항의 지각 거리(LPIPS)를 평균했다. 같은 원본에서 만든 두 노이즈 이미지의 거리와 서로 다른 원본에서 만든 두 노이즈 이미지의 거리를 SNR별로 비교했다. SNR이 높을 때는 같은 원본 쌍이 가깝고 다른 원본 쌍은 멀다. SNR이 낮아지면 두 거리가 비슷한 값으로 수렴한다.

![SNR에 따른 두 종류의 이미지 쌍의 LPIPS와 정방향 확산 도식](/assets/img/posts/perception-prioritized-training-of-diffusion-mod/figure1.jpg){: w="800" }
_그림 1. 파란색은 같은 원본에서 나온 쌍, 주황색은 서로 다른 원본에서 나온 쌍의 평균 LPIPS다._

확률적 복원(stochastic reconstruction) 실험에서는 원본 $x_0$를 여러 수준의 $x_t$로 오염시킨 뒤, 각 $x_t$에서 시작하는 전체 역방향 샘플링 경로를 따라 $\hat{x}_0$를 얻는다. 그림 2에서 시작 SNR이 낮은 복원은 원본과 전역 색감 같은 거친 속성을 공유한다. 중간 수준에서는 이미지를 식별하는 데 필요한 내용이 보존되고, 높은 수준에서는 복원이 지각적으로 원본과 거의 같다.

![시작 SNR을 바꿨을 때 원본과 확률적 복원이 공유하는 속성](/assets/img/posts/perception-prioritized-training-of-diffusion-mod/figure2.jpg){: w="800" }
_그림 2. 오른쪽 끝 열은 원본이며, 복원 열 아래에는 역확산을 시작한 SNR이 표시된다._

그림 1의 녹색 영역과 그림 2의 복원 결과를 바탕으로 저자들은 SNR $0$–$10^{-2}$에서는 거친 구조(coarse), $10^{-2}$–$10^0$에서는 식별 가능한 내용(content), $10^0$–$10^4$에서는 잔류 노이즈 제거(clean-up)를 주로 학습한다는 가설을 세운다. 높은 SNR에서는 이미지를 식별할 정보가 입력에 남아 있어 주변 신호만으로도 작은 오차를 복원할 수 있다. P2는 이 구간의 손실 비중을 낮춰 오염으로 사라진 정보를 복원하는 과제에 상대적으로 더 큰 비중을 준다.

## 노이즈 예측 오차에 남는 P2 배율

논문은 변분 하한(variational lower bound, VLB)의 시간별 디노이징 손실 $L_t$를 원본을 아는 정방향 사후분포 $q(x_{t-1}\mid x_t,x_0)$에서 학습된 역전이 $p_\theta(x_{t-1}\mid x_t)$로의 쿨백–라이블러 발산으로 설명한다. 식 (5)에 제시된 노이즈 예측 항에서는 시점에 따라 달라지는 계수가 제곱 오차에 곱해진다.

$$
L_t=
\mathbb E_{x_0,\epsilon}
\left[
\frac{\beta_t}{(1-\beta_t)(1-\alpha_t)}
\left\lVert\epsilon-\epsilon_\theta(x_t,t)\right\rVert^2
\right].
$$

Ho 등의 단순화 목적함수 $L_{\mathrm{simple}}$은 식 (6)에서 노이즈 예측 제곱 오차의 기댓값을 시간에 대해 합한다. 식 (5)의 계수를 소거하는 가중치 $\lambda_t$를 곱하면 같은 목적함수를 얻는다.

$$
L_{\mathrm{simple}}=\sum_t\lambda_t L_t,
\qquad
\lambda_t=\frac{(1-\beta_t)(1-\alpha_t)}{\beta_t}.
$$

논문은 연속시간의 기준 가중치를 식 (7)로 나타낸다. 이 식에서 프라임은 $t$에 대한 미분이다. 로그 SNR을 미분하면 우변을 얻고, 로그 SNR의 미분값이 음수인 곳에서 가중치는 양수다.

$$
\lambda_t=-\frac{1}{(\log\mathrm{SNR}(t))'}
=-\frac{\mathrm{SNR}(t)}{\mathrm{SNR}'(t)}.
$$

P2는 식 (8)의 가중치 $\lambda_t'$를 시간별 손실 $L_t$에 적용한다.

$$
\lambda_t'=\frac{\lambda_t}{(k+\mathrm{SNR}(t))^\gamma}.
$$

$\gamma=0$이면 $\lambda_t'=\lambda_t$다. $\gamma>0$이면 SNR이 높을수록 배율 $\lambda_t'/\lambda_t$가 작아진다. 두 SNR을 고정하고 $\gamma$를 키우면 낮은 SNR에 견준 높은 SNR의 배율은 더 작아진다. 양의 $k$는 SNR이 0에 접근할 때 배율이 유한한 값에 머물도록 한다. 그림 3에서 기준선의 정규화 가중치도 내용 구간 부근에서 높다. P2는 높은 SNR의 가중치를 더 낮춰 거친 구조와 내용 구간의 상대 비중을 키운다.

![선형·코사인 노이즈 스케줄의 SNR과 기준선·P2 가중치](/assets/img/posts/perception-prioritized-training-of-diffusion-mod/figure3.png){: w="800" }
_그림 3. 왼쪽은 두 스케줄의 SNR이다. 가운데와 오른쪽은 각각 코사인과 선형 스케줄에서의 정규화된 가중치다._

구현에서는 $k=1$을 사용한다. 식 (4)를 대입하면 $1/(1+\mathrm{SNR}(t))=1-\alpha_t$이고, 식 (5)의 계수는 $\lambda_t$와 소거된다. 따라서 식 (2)에서 $x_t$를 만드는 데 사용한 $\epsilon$을 예측 대상으로 삼고, 그 제곱 오차에 같은 시점의 $(1-\alpha_t)^\gamma$를 곱한다. 논문은 역전이 분산을 학습하는 Nichol 등의 혼합 목적함수를 사용해 이 가중 손실에 $10^{-3}L_{\mathrm{VLB}}$를 더한다.

실험은 경량화한 ADM에서 학습용 확산 단계 수를 $T=1000$으로 두고 $\gamma=0.5$ 또는 $1$을 사용했다. 저자들은 $\gamma$가 2를 넘을 때 생성 이미지에 노이즈 아티팩트가 나타났다고 보고했고, 이를 잔류 노이즈 제거 구간의 가중치가 거의 0이 되는 현상과 연결했다.

## 선형·코사인 스케줄과 256×256 이미지 생성 결과

FFHQ에서 $\gamma=1$인 P2는 선형·코사인 스케줄 모두에서 학습 중 해당 기준선보다 낮은 FID-10k를 기록했다. 평가는 생성 샘플 1만 장을 사용하며, 각 샘플은 250스텝으로 생성한다. 이 실험에서 선형 스케줄의 FID는 코사인 스케줄보다 낮았다. 노이즈 스케줄이 식 (2)의 오염된 입력과 식 (5)의 시간별 손실 계수를 함께 결정하므로, 같은 P2 식을 적용해도 스케줄마다 복원 과제와 가중치가 달라진다.

![FFHQ에서 학습 이미지 수에 따른 선형·코사인 스케줄의 FID-10k](/assets/img/posts/perception-prioritized-training-of-diffusion-mod/figure4.png){: w="700" }
_그림 4. 가로축은 모델이 학습 중 본 이미지의 누적 수다._

데이터셋 비교에서는 리사이즈와 중앙 크롭을 거쳐 이미지를 256×256으로 맞췄다. 프레셰 인셉션 거리(Fréchet Inception Distance, FID)와 커널 인셉션 거리(Kernel Inception Distance, KID)는 생성 이미지 5만 장과 전체 학습 세트 사이에서 계산했다. 두 지표 모두 낮을수록 좋으며, 표 1의 스텝 수는 생성에 사용한 샘플링 단계 수다.

| 데이터셋 | 샘플링 스텝 | FID-50k 기준선 | FID-50k P2 | KID-50k 기준선 ($\times10^3$) | KID-50k P2 ($\times10^3$) |
|---|---:|---:|---:|---:|---:|
| FFHQ | 1,000 | 7.86 | 6.92 | 3.85 | 3.46 |
| FFHQ | 500 | 8.41 | 6.97 | 4.48 | 3.56 |
| CUB | 1,000 | 9.60 | 6.95 | 3.49 | 2.38 |
| CUB | 250 | 10.26 | 6.32 | 4.06 | 1.93 |
| AFHQ-D | 1,000 | 12.47 | 11.55 | 4.79 | 4.10 |
| AFHQ-D | 250 | 12.95 | 11.66 | 5.25 | 4.20 |
| Oxford Flowers | 250 | 20.01 | 17.29 | 16.8 | 14.8 |
| MetFaces | 250 | 44.34 | 36.80 | 22.1 | 17.6 |

표 1의 모든 행에서 P2는 같은 데이터셋과 스텝 수의 기준선보다 두 지표가 낮았다. 약 1천 장 규모인 MetFaces에서 FID 차이가 가장 컸다. CUB의 P2 모델에서는 250스텝의 FID와 KID가 모두 1,000스텝보다 낮았다.

학습 도중 선별 없이 뽑은 샘플에서는 FFHQ 기준선의 학습 초기와 MetFaces 기준선의 수렴 시점에 색조 이동이 관찰됐다. 저자들은 기준선에서 미세한 디테일의 학습 비중이 높으면 전역 색 구성을 익히기 어려울 수 있다고 해석한다.

![FFHQ와 MetFaces에서 학습 중 생성한 기준선과 P2의 색조 비교](/assets/img/posts/perception-prioritized-training-of-diffusion-mod/figure6.jpg){: w="800" }
_그림 6. 위 행은 기준선, 아래 행은 P2가 생성한 샘플이다._

표 2의 256×256 비교에서 P2는 Oxford Flowers와 CelebA-HQ의 선행 방법 중 최저 FID를 밑돌았다. FFHQ에서는 StyleGAN2가 가장 낮은 FID를 기록했다.

| 데이터셋 | 선행 모델 | 선행 모델 FID | P2 샘플링 스텝 | P2 FID |
|---|---|---:|---:|---:|
| FFHQ | StyleGAN2 | 3.73 | 1,000 | 6.92 |
| Oxford Flowers | MSG-GAN | 19.60 | 250 | 17.29 |
| CelebA-HQ | LSGM | 7.22 | 500 | 6.91 |

## 잔차 블록과 어텐션 배치에 따른 개선 폭

표 3은 MetFaces에서 모델이 학습 이미지를 누적 80만 장 처리한 시점의 결과다. 생성에는 250스텝을 사용하고, 생성 샘플 1만 장으로 평가했다. 기본 구성은 BigGAN 잔차 블록 1개와 학습률 $2\times10^{-5}$를 사용한다.

| MetFaces 모델 구성 | FID-10k 기준선 | FID-10k P2 | KID-10k 기준선 | KID-10k P2 |
|---|---:|---:|---:|---:|
| 기본 구성 | 46.80 | 41.93 | 22.6 | 20.5 |
| BigGAN 잔차 블록을 Ho 등의 잔차 블록으로 교체 | 47.62 | 47.37 | 23.4 | 22.7 |
| 자기 어텐션을 8×8 병목에만 사용 | 49.56 | 43.09 | 24.3 | 20.6 |
| BigGAN 잔차 블록 2개 사용 | 45.45 | 42.06 | 21.1 | 18.9 |
| 학습률 $2.5\times10^{-5}$ | 46.34 | 39.51 | 23.0 | 17.4 |

다섯 구성에서 FID-10k와 KID-10k가 모두 낮아졌고, FID 개선 폭은 Ho 등의 잔차 블록으로 교체한 구성에서 0.25로 가장 작았다. 16×16 자기 어텐션을 제거해 8×8 병목에만 남긴 구성에서는 FID가 6.47 낮아졌다. 저자들은 이 결과를 P2가 이미지의 전역 의존성을 학습하는 데 도움이 될 가능성과 연결한다.

## 샘플링 단계의 개수와 배분을 바꾼 비교

저자들은 학습된 FFHQ 모델을 Nichol 등의 방식과 DDIM(Denoising Diffusion Implicit Models)으로 각각 샘플링해 스텝 수에 따른 FID를 비교했다. 그림 7에서 P2 모델은 같은 스텝 수의 기준선보다 낮은 FID를 기록했고, 기준선의 절반 수준의 스텝으로 더 낮은 FID를 얻은 비교도 있었다.

![FFHQ에서 두 샘플링 방식과 스텝 수에 따른 기준선 및 P2의 FID](/assets/img/posts/perception-prioritized-training-of-diffusion-mod/figure7.png){: w="700" }
_그림 7. 실선은 Nichol 등의 방식, 점선은 DDIM으로 생성한 결과다._

표 4에서는 확산 시간축을 길이가 같은 세 구간으로 나눠 샘플링 스텝을 배분했다. `130–60–60`은 $t=0$에 가까운 구간에 130스텝을, 나머지 두 구간에 각각 60스텝을 배정한다는 뜻이다.

| 학습 가중치 | 샘플링 단계 배분 | FID-10k | KID-10k |
|---|---|---:|---:|
| 기준선 | 균등 250스텝 | 10.88 | 5.91 |
| 기준선 | 130–60–60 | 10.62 | 5.14 |
| 기준선 | 60–130–60 | 12.23 | 7.54 |
| 기준선 | 균등 500스텝 | 9.74 | 4.48 |
| P2 | 균등 250스텝 | 8.92 | 4.24 |

기준선에서 250스텝을 $t=0$ 근처에 더 배정하면 균등 배치보다 두 지표가 조금 낮아졌고, 가운데 구간에 더 배정하면 높아졌다. P2의 균등 250스텝은 표에 실린 기준선 배분 가운데 두 지표가 가장 낮은 균등 500스텝보다도 낮았다. 여기서 추론 비용의 비교 기준은 이미지 한 장을 생성하는 데 쓰는 샘플링 스텝 수다.

저자들은 노이즈 스케줄이 다른 점수 기반 모델(score-based model)에서는 적합한 $\gamma$와 $k$가 달라질 수 있다고 보고, 가중치 함수의 추가 설계를 후속 과제로 남겼다.
