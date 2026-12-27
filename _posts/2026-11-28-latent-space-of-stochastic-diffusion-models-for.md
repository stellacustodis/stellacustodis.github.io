---
title: "A Latent Space of Stochastic Diffusion Models for Zero-Shot Image Editing and Guidance"
seo_title: "CycleDiffusion 논문 리뷰: 확률적 확산의 잠재 공간과 제로샷 편집"
date: 2026-11-28 00:00:00 +0900
permalink: /posts/latent-space-of-stochastic-diffusion-models-for/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, image-editing, latent-space, clip-guidance]
description: "CycleDiffusion은 확률적 확산 경로의 초기 상태와 단계별 잡음을 잠재 코드에 기록해 이미지 변환과 제로샷 편집에 재사용한다. 논문은 같은 잠재 공간에서 사전 학습 CLIP으로 생성 분포를 유도하는 방법도 제시한다."
related: [ddpm, ddim, image-inversion-a-survey-from-gans-to-diffusion]
paper:
  authors: "Chen Henry Wu, Fernando De la Torre"
  venue: "ICCV 2023"
  presentation: "Poster"
  institutions: ["Carnegie Mellon University"]
---

## DPM-Encoder의 잠재 코드와 경로 재구성

ODE 기반 결정론적 확산에서는 표준 가우시안에서 뽑은 초기 상태 $x_T$를 고정하면 최종 이미지 $x_0$까지의 경로가 정해진다. 식 (2)의 갱신에서 $t$는 잡음 제거 단계, $\mu_T$는 현재 상태에서 다음 상태를 예측하는 추정기다. 식 (3)은 이 경로를 정하는 초기 상태를 잠재 코드 $z$로 정의한다.

$$
z:=x_T,\qquad x_{t-1}=\mu_T(x_t,t),\qquad t=T,\ldots,1.
\tag{3}
$$

기존 이미지 편집은 결정론적 경로를 거슬러 실제 이미지의 코드를 얻고, 다른 모델이나 텍스트 조건으로 그 코드를 복호화한다. 확률적 확산에서는 $x_T$를 고정한 뒤에도 단계마다 뽑는 잡음 $\epsilon_t$에 따라 경로가 달라진다. 논문은 식 (1)의 확률적 갱신을 그대로 사용하면서 초기 상태와 모든 단계의 잡음을 한 코드로 묶는다. $\oplus$는 이어 붙이기, $\sigma_t$는 단계별 잡음 스케일, $\odot$는 성분별 곱이다.

$$
\begin{aligned}
z&:=\bigl(x_T\oplus\epsilon_T\oplus\cdots\oplus\epsilon_1\bigr)
\sim\mathcal{N}(\mathbf{0},\mathbf{I}),\\
x_{t-1}&=\mu_T(x_t,t)+\sigma_t\odot\epsilon_t,\qquad t=T,\ldots,1.
\end{aligned}
\tag{4}
$$

식 (4)의 표준 가우시안은 생성을 위한 코드의 사전분포다. 이미 뽑은 코드 $z$를 입력으로 주면 단계별 난수까지 고정되므로 복호화는 결정론적 사상 $G(z)=x_0$이 된다. 초기 상태와 각 잡음을 각각 $d$개 좌표로 기록한다면 코드의 좌표 수는 결정론적 경로에서 $d$, $T$단계 확률적 경로에서 $(T+1)d$다.

![결정론적 확산과 확률적 확산의 잠재 코드 구성](/assets/img/posts/latent-space-of-stochastic-diffusion-models-for/figure2.png){: w="800" }
_그림 2. 파란색은 잠재 코드의 구성 요소다. 결정론적 생성기는 초기 상태를, 확률적 생성기는 초기 상태와 단계별 잡음을 코드로 사용한다._

실제 이미지 $x_0$를 인코딩할 때 DPM-Encoder는 별도 학습 없이 순방향 확산에서 잡음 상태의 경로 $x_{1:T}\sim q(x_{1:T}\mid x_0)$를 하나 샘플링한다. 이를 역순으로 읽으면 각 단계에서 도달해야 할 상태 $x_{t-1}$를 알 수 있다. 식 (5)는 그 상태에서 모델의 평균 예측을 뺀 뒤 단계별 잡음 스케일로 나누어 $\epsilon_t$를 구한다. 나눗셈은 스케일이 0이 아닌 성분에 대해 정의된다.

$$
\epsilon_t=\bigl(x_{t-1}-\mu_T(x_t,t)\bigr)/\sigma_t,\qquad t=T,\ldots,1.
$$

이렇게 구한 잡음을 식 (4)의 순서로 묶어 복호화하면, 같은 $x_T$에서 시작한 같은 모델이 매 단계 평균 예측에 $\sigma_t\odot\epsilon_t$를 더해 샘플링한 경로를 재현한다. 논문의 정확 재구성 성질은 이처럼 인코딩에 사용한 생성기로 코드를 복호화할 때 성립한다. 순방향 경로를 다시 뽑으면 같은 이미지에서도 다른 코드를 얻을 수 있다.

## CycleDiffusion의 원본·목표 경로 공유

짝 없는 이미지 변환(unpaired image-to-image translation)에서는 원본 도메인 모델 $G_1$으로 이미지 $x$를 인코딩하고, 목표 도메인 모델 $G_2$로 복호화해 편집 결과 $\hat{x}$를 만든다. 식 (6)에서 $\mathrm{DPMEnc}$는 원본 이미지와 생성기를 받아 잠재 코드를 샘플링하는 절차다.

$$
z\sim\mathrm{DPMEnc}(z\mid x,G_1),\qquad \hat{x}=G_2(z).
\tag{6}
$$

텍스트 편집에서는 하나의 텍스트-이미지 모델에서 조건을 바꾼다. 아래에서는 시간 인덱스와 구분하기 위해 원문의 프롬프트 기호 $t,\hat{t}$를 $s,\hat{s}$로 적는다. $G_s$는 원본을 묘사하는 프롬프트 $s$로, $G_{\hat{s}}$는 편집 목표를 묘사하는 프롬프트 $\hat{s}$로 조건화한 생성기다. 이 논문에서 제로샷(zero-shot)은 사전 학습한 모델을 별도의 이미지 편집 학습 없이 사용하는 설정을 뜻한다.

$$
z\sim\mathrm{DPMEnc}(z\mid x,G_s),\qquad \hat{x}=G_{\hat{s}}(z).
\tag{7}
$$

CycleDiffusion은 SDEdit의 사실감과 원본 충실도 사이 절충을 참고해 시작 단계 $T_{\mathrm{es}}\le T$를 정한다. 알고리즘 1은 해당 잡음 수준에서 원본 상태를 한 번 샘플링해 원본과 목표 경로의 공통 시작점으로 사용한다. 이후 $t=T_{\mathrm{es}},\ldots,1$에서 현재 원본 상태 $x_t$와 깨끗한 원본 이미지 $x_0$를 조건으로 다음 원본 상태 $x_{t-1}\sim q(x_{t-1}\mid x_t,x_0)$를 샘플링한다. 이 상태로부터 원본 프롬프트에서의 잡음을 역산하고, 목표 경로의 현재 상태 $\hat{x}_t$에서 예측한 평균에 같은 잡음을 더한다. 알고리즘 1의 3·4행은 각각 다음 계산이다.

$$
\begin{aligned}
\epsilon_t&=\bigl(x_{t-1}-\mu_T(x_t,t\mid s)\bigr)/\sigma_t,\\
\hat{x}_{t-1}&=\mu_T(\hat{x}_t,t\mid\hat{s})+\sigma_t\odot\epsilon_t.
\end{aligned}
$$

두 경로가 시작점과 단계별 잡음을 공유해도 프롬프트에 따라 평균 예측이 달라지므로 목표 경로는 다른 최종 상태 $\hat{x}_0$에 도달할 수 있다. 논문의 유사도 분석은 같은 프롬프트에서 평균 예측이 입력 상태에 대해 $K_j$-립시츠(Lipschitz)이고, 같은 상태에서 프롬프트를 바꿨을 때 두 평균 예측의 차이가 $S_j$ 이내라고 가정한다. 여기서 $j$는 시간 인덱스다. 두 상태 사이의 거리 $\|x_j-\hat{x}_j\|_2$의 상한을 $B_j$로 두면, 전체 경로의 공유 시작점에서 $B_T=0$이다. 논문은 다음 관계를 제시한다.

$$
B_{j-1}\le(K_j+1)B_j+S_j.
\tag{8}
$$

이 점화식을 반복 적용하면 각 단계의 프롬프트 차이 항이 이후 단계의 계수를 거쳐 최종 이미지 거리의 상한에 기여한다. 시작 상태를 공유해도 프롬프트에 따른 평균 예측의 차이가 크면 상한이 느슨해질 수 있다.

## AFHQ 변환의 FID와 원본 충실도

논문은 AFHQ 테스트 세트의 $256\times256$ 이미지에서 Cat → Dog와 Wild → Dog 변환을 평가했다. ILVR, SDEdit, EGSDE와 CycleDiffusion은 같은 사전 학습 Dog 모델을 썼다. CycleDiffusion에는 원본 도메인 모델도 필요하므로 저자들은 Cat과 Wild 모델을 각각 학습했다. CycleDiffusion으로 변환한 뒤에는 아티팩트를 줄이기 위해 SDEdit을 적용했다. 전체 단계 수 $T=1000$에서 후처리 단계 수는 Cat → Dog에 100, Wild → Dog에 125였다.

FID와 KID는 생성 이미지 집합을 목표 도메인의 이미지 집합과 비교한다. PSNR과 SSIM은 생성 이미지를 각각의 원본 이미지와 비교한다. 표 1의 비교군 수치는 논문이 EGSDE 연구에서 인용한 값이다.

| 방법 | Cat → Dog FID ↓ | Cat → Dog KID × 10³ ↓ | Cat → Dog PSNR ↑ | Cat → Dog SSIM ↑ | Wild → Dog FID ↓ | Wild → Dog KID × 10³ ↓ | Wild → Dog PSNR ↑ | Wild → Dog SSIM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CUT | 76.21 | — | 17.48 | 0.601 | 92.94 | — | 17.20 | 0.592 |
| ILVR | 74.37 | — | 17.77 | 0.363 | 75.33 | — | 16.85 | 0.287 |
| SDEdit | 74.17 | — | 19.19 | 0.423 | 68.51 | — | 17.98 | 0.343 |
| EGSDE | 65.82 | — | 19.31 | 0.415 | 59.75 | — | 18.14 | 0.343 |
| CycleDiffusion + DDIM ($\eta=0.1$) | 58.87 | 20.3 | 18.50 | 0.557 | 56.45 | 19.5 | 17.82 | 0.479 |

두 과제에서 CycleDiffusion의 FID는 전체 비교군 중 가장 낮았다. SSIM은 전체 비교군에서 GAN 기반 CUT이, 확산 기반 방법에서는 CycleDiffusion이 가장 높았다. PSNR은 두 과제 모두 EGSDE가 가장 높았다. 표 1의 KID는 CycleDiffusion만 보고되어 방법 간 비교는 FID, PSNR, SSIM에 한정된다.

## 제로샷 편집의 방향성 CLIP 점수와 후보 선택

제로샷 편집 평가는 원본 이미지, 원본 프롬프트, 목표 프롬프트로 이루어진 150개 사례를 사용했다. 논문은 LAION-400M으로 학습한 14.5억 파라미터 LDM-400M과 LAION-5B로 학습한 9.8억 파라미터 Stable Diffusion v1-4를 사용했다. 비교군 SDEdit은 원본에 잡음을 더한 후 목표 프롬프트로 잡음을 제거한다. DDIB는 결정론적 확산으로 원본을 인코딩한 뒤 목표 프롬프트로 복호화한다.

$S_{\mathrm{CLIP}}$은 편집 결과와 목표 프롬프트의 CLIP 임베딩 사이 코사인 유사도다. 목표 문장만으로 새 이미지를 생성해도 $S_{\mathrm{CLIP}}$이 높을 수 있고, 원본을 그대로 복사하면 PSNR과 SSIM이 높아질 수 있다. 방향성 CLIP 점수(directional CLIP score)는 실제 이미지의 변화와 프롬프트가 요구한 변화 사이의 정렬을 측정한다. $I(\cdot)$와 $U(\cdot)$는 각각 정규화된 CLIP 이미지 임베딩과 텍스트 임베딩이고, $\operatorname{cosim}$은 두 벡터의 코사인 유사도다.

$$
S_{\mathrm{D\text{-}CLIP}}
=\operatorname{cosim}\!\bigl(I(\hat{x})-I(x),\,U(\hat{s})-U(s)\bigr).
\tag{10}
$$

표 2는 입력별로 후보를 탐색한 결과다. 저자들은 각 입력의 하이퍼파라미터 조합마다 무작위 시행을 15회 수행하고, 그 입력의 후보 중 $S_{\mathrm{D\text{-}CLIP}}$가 가장 높은 결과를 골랐다. 가능한 경우 방법 간에 같은 하이퍼파라미터 조합을 사용했다.

| 사전 학습 모델 | 방법 | $S_{\mathrm{CLIP}}$ ↑ | $S_{\mathrm{D\text{-}CLIP}}$ ↑ | PSNR ↑ | SSIM ↑ |
|---|---|---:|---:|---:|---:|
| LDM-400M | SDEdit | 0.332 | 0.264 | 13.68 | 0.390 |
| LDM-400M | DDIB | 0.324 | 0.195 | 15.82 | 0.544 |
| LDM-400M | CycleDiffusion + DDIM ($\eta=0.1$) | 0.333 | 0.275 | 18.72 | 0.625 |
| Stable Diffusion v1-4 | SDEdit | 0.344 | 0.258 | 15.93 | 0.512 |
| Stable Diffusion v1-4 | DDIB | 0.331 | 0.209 | 18.10 | 0.653 |
| Stable Diffusion v1-4 | CycleDiffusion + DDIM ($\eta=0.1$) | 0.334 | 0.272 | 21.92 | 0.731 |

이 선택 절차에서 CycleDiffusion은 두 모델 모두 방향성 CLIP 점수, PSNR, SSIM이 가장 높았다. Stable Diffusion v1-4에서 목표 문장과 결과 이미지의 유사도인 $S_{\mathrm{CLIP}}$은 SDEdit이 가장 높았다. 논문의 정성 사례에는 객체 교체와 추가, 스타일과 속성 변경이 포함된다.

![원본 이미지와 원본·목표 프롬프트에 따른 CycleDiffusion 편집 예시](/assets/img/posts/latent-space-of-stochastic-diffusion-models-for/figure4.jpg){: w="800" }
_그림 4. 보라색 테두리는 원본 이미지다. 목표 프롬프트의 `[…]`는 원본 프롬프트와 겹치는 구절을 가리킨다._

교차 어텐션 제어(Cross Attention Control, CAC)는 두 프롬프트의 차이가 적용 조건을 충족할 때 결합할 수 있다. 원본 프롬프트로 계산한 교차 어텐션 맵을 목표 경로의 평균 예측에 적용하는 방식이다. 사과나 자동차의 색을 바꾸는 예에서는 CAC가 배경 보존에 도움이 됐다. 말을 코끼리로 바꾸는 예에서는 결과의 윤곽이 원래 말의 형태에 가까워져 의도한 형태 변화가 제한됐다.

![색 변경과 동물 형태 변경에서 교차 어텐션 제어의 효과 비교](/assets/img/posts/latent-space-of-stochastic-diffusion-models-for/figure6.jpg){: w="800" }
_그림 6. 각 예시에서 원본, CycleDiffusion, CycleDiffusion에 CAC를 결합한 결과를 차례로 보여 준다._

## CLIP 에너지로 유도하는 잠재 샘플링

기존 GAN의 잠재 공간에서 쓰인 에너지 기반 가이던스는 생성기 밖의 평가 모델로 샘플 분포를 조절한다. 이 논문은 결정론적 확산과 확률적 확산을 모두 $G(z)$로 표현해 같은 방식을 적용한다. 사전 학습 CLIP은 복호화가 끝난 이미지를 평가하므로, 이 설정에서는 잡음이 섞인 이미지로 CLIP을 미세 조정할 필요가 없다.

조건을 $C$, 생성 이미지의 기본 분포를 $p_x$, 잠재 사전분포를 $p_z$로 둔다. $E(x\mid C)$는 이미지와 조건의 부합 정도를 나타내는 에너지이고, $\lambda_C$는 그 가중치다. 논문은 이미지 공간과 잠재 공간의 조건부 분포를 각각 다음과 같이 정의한다.

$$
p(x\mid C)\propto p_x(x)\exp[-\lambda_C E(x\mid C)],\qquad
p(z\mid C)\propto p_z(z)\exp[-\lambda_C E(G(z)\mid C)].
$$

$p_z$에서 뽑은 코드를 $G$로 복호화하면 기본 이미지 분포 $p_x$가 생긴다. 가중치가 복호화된 이미지에만 의존하므로 같은 이미지로 복호화되는 코드에는 같은 가중치가 붙는다. 따라서 잠재 분포를 재가중한 뒤 복호화하면 이미지 공간에서 직접 재가중했을 때와 같은 분포를 얻는다.

실험에서 조건은 텍스트 프롬프트 $s$다. $\mathrm{DiffAug}_l$을 $l$번째 미분 가능한 이미지 증강(differentiable augmentation), $L$을 증강 항의 수라고 하면 CLIP 에너지는 다음과 같다.

$$
E_{\mathrm{CLIP}}(x\mid s)=\frac{1}{L}\sum_{l=1}^{L}
\left[1-\operatorname{cosim}\!\bigl(I(\mathrm{DiffAug}_l(x)),U(s)\bigr)\right].
$$

증강 이미지의 임베딩이 프롬프트의 임베딩과 유사할수록 에너지가 작아진다. 저자들은 가이던스의 적대적 효과를 완화하기 위해 여러 증강에 걸쳐 에너지를 평균했다. 랑주뱅 동역학(Langevin dynamics)은 $z^{\langle0\rangle}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$에서 시작해 복호화와 CLIP 평가를 거쳐 잠재 코드에 대한 기울기를 계산한다. $k$는 잠재 샘플러의 반복 인덱스, $\sigma$는 갱신 스케일이다. 논문에 인쇄된 식 (9)는 다음과 같다.

$$
\begin{aligned}
z^{\langle k+1\rangle}&=z^{\langle k\rangle}+\frac{\sigma}{2}\nabla_z\bigl(\log p_z(z^{\langle k\rangle})-E(G(z^{\langle k\rangle})\mid C)\bigr)
+\sqrt{\sigma}\,\omega^{\langle k\rangle},\\
\omega^{\langle k\rangle}&\sim\mathcal{N}(\mathbf{0},\mathbf{I}).
\end{aligned}
\tag{9}
$$

분포 정의에서는 에너지에 $\lambda_C$를 곱하고, 인쇄된 식 (9)에서는 에너지 $E$가 그대로 들어간다. 논문의 가이던스 실험 설정은 $n=200$, $\sigma=0.05$다. 여기서 $n$은 확산의 잡음 제거 단계 수와 별개인 잠재 샘플러의 반복 수다.

논문의 그림 7은 선별하지 않은 정성 샘플을 제시한다. 확률적 SN-DDPM과 결정론적 LDM-DDIM, 확산 변형인 DiffAE와 DDGAN에서 안경, 안경과 노란 모자, 고령 인물 등의 텍스트 조건에 따른 생성 결과를 보여 준다.
