---
title: "DREAM: Diffusion Rectification and Estimation-Adaptive Models"
seo_title: "DREAM 논문 리뷰: 학습과 샘플링의 차이를 줄이는 확산 초해상도"
date: 2026-11-26 00:56:16 +0900
permalink: /posts/dream-diffusion-rectification-and-estimation-ada/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, super-resolution, ddpm, image-restoration]
description: "DREAM은 첫 잡음 예측의 잔차를 두 번째 학습 입력과 회귀 목표에 함께 반영한다. 얼굴과 일반 장면의 초해상도 실험에서 보정 강도에 따라 왜곡과 지각 품질이 어떻게 달라지는지 살펴본다."
related: [ddpm, common-diffusion-noise-schedules]
paper:
  authors: "Jinxin Zhou, Tianyu Ding, Tianyi Chen, Jiachen Jiang, Ilya Zharkov, Zhihui Zhu, Luming Liang"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Ohio State University", "Microsoft"]
---

## 조건부 DDPM의 학습 입력과 샘플링 상태

DREAM은 확산 기반 단일 이미지 초해상도에서 모델의 첫 잡음 예측 오차를 두 번째 학습 입력과 회귀 목표에 함께 반영한다. 잡음이 많은 스텝에서는 보정에 더 큰 가중치를 주고, 잡음이 적은 스텝에서는 정답 고해상도 이미지에 더 가까운 상태로 학습한다.

하나의 저해상도(low resolution, LR) 이미지에 서로 다른 고해상도(high resolution, HR) 이미지가 대응할 수 있다. 픽셀 단위 회귀에서 여러 복원 후보의 세부 묘사가 평균화되면 결과가 매끈해질 수 있다. SR3는 LR 이미지에 조건을 건 [DDPM](/posts/ddpm/)으로 여러 가능한 HR 복원을 다룬다. 이때 학습 중에 접하는 잡음 상태와 샘플링 중에 접하는 잡음 상태가 달라진다.

논문은 LR과 HR의 짝을 $(x_0,y_0)$로 둔다. 학습에서는 정수 스텝 $t$를 $1$부터 $T$까지 균등하게 뽑고, 표준 가우시안 잡음 $\epsilon_t$를 생성한다. 분산 스케줄 $\beta_t\in(0,1)$에 대해 $\alpha_t=1-\beta_t$와 $\bar\alpha_t=\prod_{i=1}^{t}\alpha_i$를 정의한다. 식 (3)에서 정답 $y_0$가 주어졌을 때 $y_t$의 조건부 분포는 평균 $\sqrt{\bar\alpha_t}y_0$와 공분산 $(1-\bar\alpha_t)I$를 갖는 가우시안이다. 여기서 $I$는 항등행렬이다. 신호 계수 $s_t=\sqrt{\bar\alpha_t}$와 잡음 계수 $n_t=\sqrt{1-\bar\alpha_t}$를 쓰면 Algorithm 1의 입력은 $y_t=s_ty_0+n_t\epsilon_t$다. 식 (6)은 예측기 $\epsilon_\theta(x_0,y_t,t)$가 실제 주입한 잡음 $\epsilon_t$를 맞추도록 학습하는 $L_1$ 손실이다.

$$
\mathcal L(\theta)
=\mathbb E_{(x_0,y_0),\,\epsilon_t,\,t}
\left[\left\|\epsilon_t-\epsilon_\theta(x_0,y_t,t)\right\|_1\right].
$$

샘플링에서는 표준 가우시안 상태 $y_T$에서 출발한다. 각 스텝은 LR 조건 $x_0$와 현재 상태 $y_t$를 받아 다음 상태 $y_{t-1}$의 평균을 계산한다. 식 (7)은 현재 상태에서 잡음 예측에 $(1-\alpha_t)/\sqrt{1-\bar\alpha_t}$를 곱한 값을 빼고, 그 결과를 $\sqrt{\alpha_t}$로 나눈다.

$$
\mu_\theta(x_0,y_t,t)
=\frac{1}{\sqrt{\alpha_t}}
\left(y_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_0,y_t,t)\right).
$$

Algorithm 2는 $t>1$이면 이 평균에 $\beta_t$와 관련된 계수 $\sigma_t$를 곱한 표준 가우시안 잡음을 더하고, 마지막 $t=1$에서는 평균을 사용한다. 표준 학습은 각 스텝의 입력을 정답 HR에서 직접 만든다. 샘플링에서는 직전 스텝 $t+1$에서 만든 상태를 다음 예측에 사용하므로 그 상태에 남은 추정 오차도 전달된다.

저자들은 FFHQ 100개 샘플과 $T=2000$인 설정에서 이 차이를 측정했다. 정답 HR에 잡음을 더해 만든 상태와 역방향 체인이 만든 상태에 각각 식 (8)을 적용했다. 식 (8)은 현재 상태 $y_t$에서 스케일을 조정한 잡음 예측을 뺀 뒤, 신호 계수 $s_t$로 나누어 HR을 추정한다.

$$
\tilde y_0
=\frac{y_t-n_t\epsilon_\theta(x_0,y_t,t)}{s_t}.
$$

그림 3(a)에서 표준 학습을 적용한 SR3는 역방향 체인에서 얻은 상태를 입력받을 때 정답 HR 대비 평균제곱오차(MSE)와 지각 거리(LPIPS)가 더 큰 경향을 보였다. 그림 3(b)에서는 같은 SR3 구조를 DREAM으로 학습했을 때 두 입력에서 얻은 평균 오차 곡선의 간격이 대체로 좁아졌다. 작은 $t$에서는 두 입력 사이의 오차 차이가 남는다.

비조건부 확산의 선행 연구들은 추정 오차를 가우시안으로 모델링하거나 신호 대 잡음비에 따라 학습 손실의 가중치를 바꿨다. DREAM은 깊이 추정과 텍스트 생성에서 사용한 단계 전개(step unrolling)처럼 현재 모델의 예측을 다음 학습 계산에 사용한다. 이때 LR 조건을 유지하고, 정답 HR과 자체 추정치의 혼합 비율을 스텝마다 조절한다.

## 첫 잡음 예측의 잔차로 보정하는 입력과 목표

확산 보정(diffusion rectification)은 표준 학습 입력 $y_t$를 만드는 단계에서 시작한다. 첫 순전파에서 구한 잔차 $\Delta\epsilon_{t,\theta}$는 실제 잡음 $\epsilon_t$에서 모델의 잡음 예측을 뺀 값이다. 표준 학습 입력을 식 (8)에 대입하면 식 (9)의 자체 추정 HR을 얻는다. 아래는 그 결과를 앞에서 정의한 계수로 쓴 식이다.

$$
\tilde y_0^{\mathrm{train}}=y_0+\frac{n_t}{s_t}\Delta\epsilon_{t,\theta}.
$$

추정 적응(estimation adaptation)은 식 (12)에서 자체 추정치에 $\lambda_t$, 정답 HR에 $1-\lambda_t$의 가중치를 준다. 식 (13)은 이렇게 섞은 HR $\hat y_0$에 같은 스텝 $t$의 가우시안 잡음 $\epsilon'_t\sim\mathcal N(0,I)$를 더해 두 번째 입력 $\hat y_t$를 만든다. 혼합 HR에 $s_t$를 곱하면 자체 추정 오차의 분모 $s_t$가 상쇄된다.

$$
\begin{aligned}
\hat y_0 &= \lambda_t\tilde y_0^{\mathrm{train}}+(1-\lambda_t)y_0,\\
\hat y_t &= s_t\hat y_0+n_t\epsilon'_t\\
         &= s_ty_0+n_t(\epsilon'_t+\lambda_t\Delta\epsilon_{t,\theta}).
\end{aligned}
$$

식 (14)는 $n_t$가 곱해지기 전의 잡음 $\epsilon'_t+\lambda_t\Delta\epsilon_{t,\theta}$를 목표로 삼는다. 두 번째 순전파의 예측과 이 목표 사이의 $L_1$ 오차를 LR·HR 쌍, 두 잡음, 스텝에 대해 평균한다.

$$
\mathcal L^{\mathrm{DREAM}}(\theta)
=\mathbb E_{(x_0,y_0),\,\epsilon_t,\,\epsilon'_t,\,t}
\left[\left\|(\epsilon'_t+\lambda_t\Delta\epsilon_{t,\theta})
-\epsilon_\theta(x_0,\hat y_t,t)\right\|_1\right].
$$

![정답 HR과 자체 추정 HR을 혼합해 두 번째 잡음 예측의 입력을 만드는 과정](/assets/img/posts/dream-diffusion-rectification-and-estimation-ada/figure2.jpg){: w="800" }
_그림 2. 첫 순전파의 HR 추정치를 정답 HR과 섞고, 이 혼합 결과로 두 번째 순전파의 학습 입력을 만든다._

논문은 보정 강도를 $\lambda_t=n_t^p$로 정한다. $p=0$이면 모든 스텝에서 $\lambda_t=1$이므로 자체 추정치만 쓰는 확산 보정 모델(DRM)이 된다. 양의 $p$에서는 잡음 비중이 낮은 스텝에 정답 HR의 가중치가 커진다. 같은 스텝에서 $p$를 키우면 보정이 약해지며, $0<n_t<1$이므로 고정된 스텝에서 $p\to\infty$일 때 $\lambda_t\to0$으로 수렴해 표준 학습에 가까워진다.

저자들은 $\epsilon'_t=\epsilon_t$로 두고 첫 입력의 잡음을 재사용했을 때 성능이 더 좋았다고 보고한다. 이 경우 표준 학습 입력을 $y_t^{\mathrm{train}}$으로 쓰면 식 (15)는 $\hat y_t=y_t^{\mathrm{train}}+n_t\lambda_t\Delta\epsilon_{t,\theta}$가 된다. 두 순전파는 현재 네트워크의 가중치를 공유한다. Algorithm 3은 첫 예측의 기울기를 차단해 두 번째 입력과 회귀 목표에 들어가는 잔차를 해당 업데이트에서 상수로 취급한다. 두 순전파에 같은 LR 조건과 스텝을 사용한다.

```text
residual = epsilon - stop_gradient(denoiser(x0, yt, t))
correction = lambda_t * residual
corrected_yt = yt + n_t * correction
prediction = denoiser(x0, corrected_yt, t)
update(theta, L1((epsilon + correction) - prediction))
```

## CelebA-HQ 얼굴 8배 복원의 왜곡과 세부 묘사

얼굴 실험은 FFHQ에서 학습한 SR3와 IDM을 CelebA-HQ에서 평가하며, $16\times16$ 입력을 $128\times128$로 복원한다. 논문 표 1의 CelebA-HQ SR3 결과에서 고정 보정을 적용한 DRM은 왜곡 지표를 개선했지만 지각 지표는 표준 학습보다 나빠졌다. 원문 그림 4의 DRM 출력에서도 얼굴의 세부 질감이 매끈해지는 경향이 나타난다.

| 학습 설정 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | FID ↓ |
|---|---:|---:|---:|---:|
| 표준 학습, $p\to\infty$ | 23.85 | 0.71 | 0.184 | 61.98 |
| DRM, $p=0$ | 25.04 | 0.76 | 0.204 | 77.51 |
| DREAM, $p=1$ | 24.63 | 0.74 | 0.177 | 56.01 |
| DREAM, $p=2$ | 24.62 | 0.74 | 0.180 | 61.72 |
| DREAM, $p=3$ | 24.15 | 0.71 | 0.182 | 58.89 |

$p=1$은 이 비교에서 두 지각 지표가 가장 낮고, 표준 SR3보다 높은 PSNR과 SSIM을 유지한다. 보정을 더 약하게 하면 FID는 $p=2$에서 높아졌다가 $p=3$에서 다시 낮아진다.

논문 표 2의 입력 일관성은 복원 결과를 다운샘플링한 이미지와 원래 LR 사이의 MSE로 측정한다.

| 모델 | 표준 학습 MSE ↓ ($\times 10^{-5}$) | DREAM 적용 MSE ↓ ($\times 10^{-5}$) |
|---|---:|---:|
| SR3 | 2.33 | 2.12 |
| IDM | 2.14 | 1.26 |

표 2의 전체 비교군에서 DREAM을 적용한 SR3는 PSNR과 SSIM이 가장 높았고, DREAM을 적용한 IDM은 일관성 MSE가 가장 낮았다.

## DIV2K 4배 복원에서 보정 강도에 따라 달라진 지각 지표

일반 장면의 표 1 비교는 DIV2K 4배 복원에서 SR3와 ResShift를 사용한다. SR3와 IDM은 픽셀 공간에서, ResShift는 잠재 공간에서 확산을 수행한다. 저자들은 이 비교에 사용하는 ResShift의 전이 커널을 DDPM 방식의 잡음 예측에 맞췄다. 표 1에서 ResShift의 $p=1$을 $p=3$으로 바꾸면 PSNR이 29.24 dB에서 28.44 dB로 내려가고, LPIPS는 0.158에서 0.124로, FID는 16.23에서 15.67로 줄어든다. 저자들은 여러 모델을 아우르는 후속 실험의 기본값으로 $p=1$을 골랐다.

논문 표 3은 DIV2K와 Flickr2K를 함께 사용해 학습한 모델들의 DIV2K 4배 복원 결과를 비교한다.

| 방법 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| RRDB | 29.44 | 0.84 | 0.253 |
| HCFlow++ | 26.61 | 0.74 | 0.110 |
| SR3 | 27.02 | 0.76 | 0.121 |
| SR3 + DREAM | 28.10 | 0.79 | 0.121 |
| ResShift | 25.30 | 0.68 | 0.211 |
| ResShift + DREAM | 28.44 | 0.79 | 0.124 |

DREAM을 적용한 두 확산 모델은 모두 PSNR과 SSIM이 높아졌다. LPIPS는 SR3에서 0.121을 유지했고 ResShift에서 0.087 감소했다. 표 3 전체에서 회귀 기반 RRDB는 PSNR과 SSIM이 가장 높았고, Flow+GAN 계열 HCFlow++는 LPIPS가 가장 낮았다. 저자들은 네트워크 설계와 GAN 손실을 통한 지각 품질 개선을 후속 과제로 남겼다.

## SR3 수렴 반복 수와 샘플링 스텝의 변화

논문 실험 당시 공식 SR3 코드가 공개되어 있지 않아 저자들은 별도의 SR3 구현을 사용했다. 이 구현을 사용한 그림 1의 비교에서 DREAM은 약 10만~15만 학습 반복에서 수렴했고, 표준 학습은 약 40만 반복에서 수렴했다. 논문은 그림 7에서 DIV2K의 SR3 학습 중 PSNR, SSIM, LPIPS, FID를 추적했다고 설명한다. 저자들은 이 비교에서 DREAM이 자체 수렴에 도달하기 전에 표준 SR3의 최종 성능을 넘어섰다고 보고했다. DREAM은 업데이트마다 기울기를 추적하지 않는 순전파를 한 번 더 수행하므로, 전체 학습 시간을 비교하려면 반복 횟수와 업데이트당 비용을 함께 봐야 한다.

추론에는 기존 Algorithm 2를 사용한다. 논문은 초해상도 실험에서 비슷한 품질에 도달하는 데 필요한 샘플링 스텝 수가 표준 학습 대비 10~20분의 1로 줄었다고 요약한다. 분포 밖(out-of-distribution, OOD) 실험에서는 DIV2K로 학습한 SR3를 CAT과 LSUN에서 평가했고, 저자들은 이 조건에서도 기준 모델 대비 개선을 보고했다.
