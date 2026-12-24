---
title: "LIGHTNING-FAST IMAGE INVERSION AND EDITING FOR TEXT-TO-IMAGE DIFFUSION MODELS"
seo_title: "GNRI 논문 리뷰: 뉴턴 방법으로 빠른 이미지 역변환과 편집"
date: 2026-11-26 14:13:15 +0900
permalink: /posts/lightning-fast-image-inversion-and-editing-for-t/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-inversion, image-editing, newton-raphson]
description: "GNRI는 결정적 확산 역변환을 좌표별 뉴턴 갱신으로 풀고, 조건부 가우시안 평균을 기준으로 잠재 후보를 유도한다. DDIM과 Euler에서의 갱신식과 복원·편집 실험의 품질 및 실행 비용을 살펴본다."
related: [ddim, image-inversion-a-survey-from-gans-to-diffusion, diffusion-model-based-image-editing-a-survey]
paper:
  authors: "Dvir Samuel, Barak Meiri, Haggai Maron, Yoad Tewel, Nir Darshan, Shai Avidan, Gal Chechik, Rami Ben-Ari"
  venue: "ICLR 2025"
---

## 시간 간격이 벌어질 때 DDIM 역변환에 남는 오차

확산 역변환(diffusion inversion)은 입력 이미지와 그 이미지의 설명을 받아, 같은 설명으로 디노이징(denoising)했을 때 원본을 재현할 노이즈 시드(noise seed)를 찾는 문제다. 디노이징 스텝이 적어 시간 간격이 커지면, 이전 잠재 벡터에서 계산한 노이즈 예측값을 현재 잠재 벡터에 그대로 쓰는 근사의 오차가 커질 수 있다. Guided Newton-Raphson Inversion(GNRI)은 각 스텝의 역변환 방정식을 반복해서 풀고, 순방향 과정이 정의한 조건부 노이즈 분포로 잠재 후보의 갱신을 유도한다.

$z_0\in\mathbb{R}^D$는 입력 이미지의 잠재 표현이고, $z_t\in\mathbb{R}^D$는 스케줄의 $t$번째 잠재 벡터다. 결정적 디노이징은 $z_T$에서 $z_0$으로 진행한다. 역변환은 $t=1,\ldots,T$ 순서로, 이미 구한 $z_{t-1}$과 원본 프롬프트 $p$를 사용해 $z_t$를 찾는다.

DDIM의 디노이징 식 (2)에서 양변에 $\sqrt{\alpha_t/\alpha_{t-1}}$를 곱하고 노이즈 예측 항을 옮기면 역변환 식 (4)를 얻는다. 각 스텝에서 $z_{t-1}$과 $p$를 고정하므로 논문의 $f$를 $f_t$로 적는다.

$$
z_t=f_t(z_t), \qquad
f_t(z)=\sqrt{\frac{\alpha_t}{\alpha_{t-1}}}\,z_{t-1}
+\sqrt{\alpha_t}\,\Delta\psi(\alpha_t)\,\epsilon_\theta(z,t,p).
$$

$\alpha_t$는 DDIM 디노이징의 스케줄 계수다. $\Delta\psi(\alpha_t)=\psi(\alpha_t)-\psi(\alpha_{t-1})$이며 $\psi(\alpha)=\sqrt{1/\alpha-1}$이다. 첫 항은 이미 구한 잠재 벡터의 크기를 조정한다. 둘째 항은 네트워크의 노이즈 예측 $\epsilon_\theta$에 스케줄 계수를 곱해 더한다. 예측의 입력에 구하려는 $z_t$가 들어가므로 식 (4)는 $z_t$에 대한 암시적 방정식이다.

기본 DDIM 역변환은 식 (5)에서 네트워크 입력을 $z_{t-1}$로 대체해 $f_t(z_{t-1})$를 한 번 계산한다. 근사 오차는 두 잠재 벡터의 차이와 그 구간에서 노이즈 예측이 얼마나 변하는지에 달려 있다. 논문은 특히 디노이징이 2~4스텝인 모델에서 스텝별 오차가 누적돼 복원과 편집 품질이 떨어질 수 있다고 설명한다. AIDI와 ReNoise는 고정점 반복(fixed-point iteration)으로 새 후보에서 노이즈 예측을 다시 계산한다. ExactDPM은 고차항을 포함한 역변환 방정식의 잔차를 경사하강법(gradient descent)으로 줄인다.

Euler 스케줄러에서도 식 (3)의 디노이징 항을 이항하면 $f_t(z)=z_{t-1}+(\sigma_t-\sigma_{t-1})v_\theta(z,t,p)$를 얻는다. $\sigma_t$는 스케줄 계수이고 $v_\theta$는 속도 예측이다. 두 스케줄러 모두 각자의 $f_t$를 사용해 $z_t=f_t(z_t)$를 푼다.

## L1 잔차로 계산하는 좌표별 뉴턴 갱신

벡터 잔차 $r_t(z)=z-f_t(z)$에 식 (6)의 뉴턴–랩슨(Newton–Raphson) 방법을 적용하면 $D\times D$ 야코비안(Jacobian)으로 선형화한 방정식을 풀어야 한다. 논문이 예로 든 Stable Diffusion의 잠재 벡터는 약 1만 6천 차원이다. Newton-Raphson Inversion(NRI)은 식 (7)에서 좌표별 절대 잔차를 합쳐 스칼라 함수 $\hat r_t(z)=\lVert z-f_t(z)\rVert_1$를 만든다. 합의 각 항이 음이 아니므로 $\hat r_t(z)=0$인 후보는 모든 좌표의 잔차가 0인 후보와 일치한다.

부록 A의 1차 선형화를 따라 스칼라 목적함수를 $h$, 현재 후보 $z$에서의 편미분을 $g_i=\partial h/\partial z(i)$라고 두자. 미분 가능한 지점에서 보정 벡터 $\delta$가 만족해야 하는 선형화 방정식은 다음과 같다.

$$
h(z)+\sum_{i=1}^{D}g_i\delta_i=0.
$$

이 방정식 하나로는 $D$개 좌표의 보정량이 정해지지 않는다. 부록 A의 식 (A2)는 각 좌표가 같은 양만큼 1차 항에 기여하도록 $\delta_i=-h(z)/(Dg_i)$를 택한다. 모든 $g_i$가 0이 아니면 각 $g_i\delta_i$는 $-h(z)/D$이고, $D$개를 더한 값이 현재 함수값을 상쇄한다. 필요한 $D$개 편미분은 스칼라 함수의 자동 미분으로 함께 구할 수 있다.

## 조건부 가우시안 평균으로 유도하는 GNRI

스텝 방정식에 여러 해가 있으면 잔차만으로는 어떤 후보가 모델이 학습한 잠재 분포에 가까운지 판단하기 어렵다. GNRI는 식 (1)의 순방향 전이 $q(z_t\mid z_{t-1})$를 기준으로 삼는다. 이 전이는 평균 $\mu_t=\gamma_t z_{t-1}$, 공분산 $\beta_t I$인 가우시안이다. $I$는 단위행렬이고, DDIM에서 $\gamma_t=\sqrt{1-\beta_t}$이다. 논문의 Euler 설정은 $\beta_t=\gamma_t=1$이므로 $\mu_t=z_{t-1}$이다.

식 (1)에서 계산한 음의 로그 밀도의 $z$ 의존 항은 $\sum_{i=1}^{D}(z(i)-\mu_t(i))^2/(2\beta_t)$이며, $\mu_t$에서 최소다. 식 (8)의 유도항(guidance term)은 같은 평균에서 최소가 되는 거리형 벌점을 사용한다.

$$
G(z)=
\begin{cases}
\frac{1}{\beta_t}\lVert z-\mu_t\rVert & \text{DDIM},\\[2pt]
\lVert z-\mu_t\rVert & \text{Euler}.
\end{cases}
$$

식 (9)의 목적함수 $F_t(z)=\hat r_t(z)+\lambda G(z)$에서 $\lambda>0$은 방정식의 잔차와 조건부 평균까지의 거리 사이의 비중을 정한다. DDIM에서는 같은 거리에 대해 $\beta_t$가 작을수록 벌점이 커진다. 두 항이 모두 음이 아니므로 $F_t$가 정확히 0이 되려면 $z=f_t(z)$인 동시에 $z=\mu_t$여야 한다. 부록 B는 정확한 영점이 없을 때의 반복 거동을 논의하고, 이 경우의 일반적인 수렴 분석을 후속 과제로 남긴다.

식 (10)은 $z_t^0=z_{t-1}$에서 시작한다. $k$번째 반복에서 현재 후보에 대한 $F_t$의 편미분을 구하고, 수치 안정성을 위해 분모에 작은 상수 $\eta$를 더한다.

$$
g_i(z_t^k)=\frac{\partial F_t}{\partial z(i)}(z_t^k),
\qquad
z_t^{k+1}(i)=z_t^k(i)-\frac{1}{D}
\frac{F_t(z_t^k)}{g_i(z_t^k)+\eta},
\qquad i=1,\ldots,D.
$$

다음 의사코드는 각 스텝이 수렴한 경우의 계산 순서를 보여 준다.

```text
z[0] = 입력 이미지의 잠재 표현

for t = 1, ..., T:
    previous = z[t - 1]
    F_t = previous, 원본 프롬프트, 스케줄 계수로 정한 목적함수
    current = previous
    repeat:
        value, gradient = current에서 계산한 F_t 값과 좌표별 편미분
        current = current - (value / D) / (gradient + η)
    until 현재 스텝의 수렴 조건을 만족
    z[t] = current

return z[T]
```

스텝 안에서는 후보가 바뀔 때마다 네트워크 예측과 목적함수의 기울기를 다시 계산한다. 논문은 사전학습 모델을 그대로 사용하고 PyTorch의 자동 미분으로 기울기를 구했다. 의사코드의 나눗셈은 좌표별 연산이다. 절대 잔차가 0인 좌표에서는 절댓값의 미분 처리가 필요하고, $g_i+\eta$가 0에 가까우면 한 번의 보정이 커질 수 있다. 원본 프롬프트를 유지해 $z_T$를 디노이징하면 복원 결과를 얻는다. 편집 실험에서는 이 시드를 바탕으로 목표 프롬프트를 적용한다.

![스텝 내부의 뉴턴 갱신과 이미지 잠재 벡터에서 노이즈 시드로 이어지는 역변환 경로](/assets/img/posts/lightning-fast-image-inversion-and-editing-for-t/figure2.png){: w="800" }
_그림 2. 직전 스텝의 잠재 벡터에서 시작해 현재 후보를 반복 갱신하고, 그 결과를 다음 스텝으로 넘긴다._

## 낮은 잔차에서 갈린 NRI와 GNRI의 복원 품질

SDXL-Turbo로 COCO 이미지와 캡션 5,000쌍을 역변환한 실험에서 고정점 반복, 경사하강법, 유도항 없는 NRI는 모두 낮은 잔차에 도달했다. NRI는 초기에 잔차를 빠르게 줄였지만 복원 PSNR은 다른 방법보다 낮은 수준에 머물렀다. GNRI는 NRI보다 잔차가 빠르게 감소했고, 복원 PSNR이 높았으며 추정 노이즈의 음의 로그 가능도는 낮았다. 스텝 방정식에 가까운 후보로 이루어진 경로라도 복원 품질은 달라질 수 있다.

![경사하강법, 고정점 반복, NRI, GNRI의 잔차·PSNR·음의 로그 가능도 곡선](/assets/img/posts/lightning-fast-image-inversion-and-editing-for-t/figure3.png){: w="800" }
_그림 3. SDXL-Turbo와 COCO 5,000쌍에서 반복 횟수에 따른 평균 잔차, 복원 PSNR, 추정 노이즈의 음의 로그 가능도 $-\log(q)$를 비교한다._

부록 E의 실험에서는 유도항을 끈 $\lambda=0$에서 복원 품질이 낮았고, $\lambda=0.1$에서 가장 높은 복원 정확도를 얻었다. 가중치를 더 높이자 PSNR이 내려갔으며 $\lambda=1$에서는 하락이 빨라졌다. 저자들은 조건부 평균까지의 거리에 큰 비중을 주면 스텝 방정식의 잔차를 줄이기 어려워질 수 있다고 해석한다.

부록 I에서 비교한 Anderson 가속(Anderson acceleration)은 이전 반복의 함수값과 잔차를 이용한다. GNRI의 유도항은 스케줄이 정한 조건부 평균을 기준으로 삼는다. 저자들이 가능도가 낮다고 분류한 COCO 이미지 300장에서 Anderson 가속과 GNRI 유도항의 평균 조건부 가능도 지표는 각각 0.34와 0.82였고, 복원 PSNR은 18.3과 25.8이었다.

부록 C는 안정화 상수 $\eta$를 생략한 갱신 함수 $\tilde f$를 둔다. 식 (C3)의 고정점 잔차 $\tilde r(z^k)=\lVert\tilde f(z^k)-z^k\rVert$는 그 함수에서 다음 후보와 현재 후보 사이의 거리다. COCO 5,000쌍에서 보고한 수축률은 GNRI가 첫 반복에서 약 0.50, 고정점 반복이 약 0.90이었다. 이 값은 관측한 반복 궤적에서 연속 갱신 길이가 줄어드는 비율이다. 영역 전체의 수축성을 보이려면 그 영역 안의 임의의 두 점에도 거리 부등식이 성립해야 한다.

부록 D의 COCO 2017 이미지·캡션 약 11만 8천 쌍 실험에서는 95.4%가 수렴했다. 수렴 사례에서 저자들이 보고한 잔차는 DDIM의 약 1에서 $10^{-4}$ 미만으로 줄었고 PSNR은 25.7을 넘었다. 나머지 4.6%는 캡션이 이미지와 일치하지 않은 사례였다.

## COCO 복원의 PSNR과 네트워크 평가 횟수

저자들은 MS-COCO 2017 검증 이미지 5,000장의 첫 번째 캡션을 사용해 역변환하고 같은 캡션으로 복원했다. 기본 실험에서 SD2.1은 50스텝, SDXL-Turbo와 플로 매칭(flow matching) 모델 Flux.1-schnell은 각각 4스텝을 사용했다. 비교는 단일 A100에서 수행했다. 그림 4의 SDXL-Turbo와 Flux.1 그래프에서 GNRI는 표시된 방법 중 평균 PSNR이 가장 높았고, VAE 복원으로 정한 기준선에 가까웠다.

![SDXL-Turbo와 Flux.1의 복원 예시 및 COCO 검증 세트 평균 PSNR 비교](/assets/img/posts/lightning-fast-image-inversion-and-editing-for-t/figure4.jpg){: w="800" }
_그림 4. 왼쪽은 모델별 이미지 복원 예시다. 오른쪽 두 그래프의 가로축 표기는 ‘Backward-Forward Time [sec]’이다._

표 H1의 네트워크 평가 횟수(neural function evaluations, NFE)는 SDXL-Turbo의 COCO 검증 결과다. GNRI의 NFE 6회는 4스텝에서 역변환 반복을 스텝당 평균 1.5회 수행한 값이다.

| 방법 | PSNR ↑ | NFE ↓ |
|---|---:|---:|
| ReNoise | 18.1 | 36 |
| ExactDPM | 20.0 | 40 |
| TurboEdit | 22 | 8 |
| GNRI | 23.9 | 6 |

표 H2는 같은 모델과 검증 세트에서 확률적 DDPM 역변환인 EditFriendly와 GNRI를 비교한다. EditFriendly는 스텝마다 추가 노이즈 행렬을 저장해 높은 복원 PSNR을 얻는다. 시드만 조합해 새 이미지를 생성하는 절차에 적용하려면 이 스텝별 복원 정보도 다뤄야 한다.

| 방법 | PSNR ↑ | 역변환 시간(초) ↓ |
|---|---:|---:|
| EditFriendly | 26.1 | 32.3 |
| GNRI | 23.9 | 0.521 |

GPU별 비용을 비교한 표 J1에서 GNRI는 두 GPU 모두 ExactDPM과 비슷한 메모리를 사용하면서 역변환 시간이 짧았다. AIDI보다 역변환 시간은 짧고 메모리 사용량은 컸다.

| 방법 | A100 40 GB 메모리 | A100 역변환 시간(초) | RTX 3090 Ti 24 GB 메모리 | RTX 3090 Ti 역변환 시간(초) |
|---|---:|---:|---:|---:|
| AIDI | 15 GB | 5 | 16 GB | 13 |
| ExactDPM | 30 GB | 17 | 20 GB | 25 |
| GNRI | 28 GB | 0.4 | 19 GB | 1 |

## PIE-Bench의 배경 보존과 편집 프롬프트 부합도

논문은 반복형 역변환 기법의 편집에 Prompt-to-Prompt를 사용했다. Flux.1-schnell 데모에서는 실사 이미지의 피자를 빵으로 바꾼 결과에 다시 편집을 적용해 조리용 칼을 추가했다. 그림 5의 비교에서는 GNRI가 고양이를 개로 바꾸면서 표지판 문구를 보존했다. MS-COCO 이미지 100장을 쓴 정량 비교에서 GNRI는 그림에 표시된 방법 중 원본 구조와의 차이를 측정하는 LPIPS가 가장 낮고 프롬프트 부합도를 평가하는 CLIP 기반 점수가 가장 높았다.

![SDXL-Turbo와 Flux.1의 편집 예시 및 LPIPS와 CLIP 점수 비교](/assets/img/posts/lightning-fast-image-inversion-and-editing-for-t/figure5.jpg){: w="800" }
_그림 5. 왼쪽은 프롬프트 편집 예시다. 오른쪽 그래프에서는 LPIPS가 낮을수록 원본에 가깝고 CLIP 점수가 높을수록 편집 프롬프트에 가깝다._

표 1은 설명형 텍스트를 사용한 PIE-Bench의 SDXL-Turbo 결과다. 배경 보존은 배경 영역의 네 지표로, 텍스트 부합도는 전체 이미지와 편집 영역의 CLIP 유사도로 평가한다. 시간은 단일 A100에서 역변환과 정방향 처리를 각각 측정한 값이다.

| 방법 | 배경 PSNR ↑ | 배경 LPIPS × $10^3$ ↓ | 배경 MSE × $10^4$ ↓ | 배경 SSIM × $10^2$ ↑ | 전체 CLIP ↑ | 편집 영역 CLIP ↑ | 역변환(초) ↓ | 정방향(초) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DDIM | 18.59 | 177.96 | 184.69 | 66.86 | 23.62 | 21.20 | 0.454 | 0.445 |
| ReNoise | 27.11 | 49.25 | 31.23 | 72.3 | 23.98 | 21.26 | 5.41 | 0.445 |
| ExactDPM | 24.54 | 59.88 | 36.49 | 69.18 | 23.77 | 21.23 | 15.11 | 0.445 |
| EditFriendly | 24.55 | 91.88 | 95.58 | 81.57 | 23.97 | 21.03 | 32.3 | 23.1 |
| Direct Inv | 27.22 | 54.55 | 62.86 | 84.76 | 25.02 | 22.10 | 4.3 | 50 |
| TurboEdit | 29.52 | 44.74 | 26.08 | 91.59 | 25.05 | 22.34 | 0.981 | 0.569 |
| GNRI | 30.22 | 40.15 | 20.10 | 98.66 | 26.15 | 23.26 | 0.521 | 0.445 |

역변환 시간이 가장 짧은 방법은 DDIM이었다. GNRI의 역변환은 DDIM보다 0.067초 더 걸렸고 정방향 시간은 같았다. 배경 보존과 텍스트 부합도에서는 GNRI가 여섯 지표 모두에서 가장 좋은 값을 보였다.

별도의 사용자 평가는 이미지 100장을 대상으로 이미지 한 장마다 평가자 3명이 수행했다. 평가자들은 요청된 편집을 반영하면서 원본을 잘 보존한 결과를 골랐다. 비교한 세 방법의 선호도는 GNRI 71.6%, ReNoise 15.9%, ExactDPM 12.5%였다.

## 역변환 시드의 보간과 희소 개념 생성

이미지 보간은 두 입력의 역변환 시드 사이에서 새 이미지를 생성하고, 중심점 탐색은 여러 입력의 역변환 시드로부터 중심을 구한다. 표 2는 두 작업에서 생성한 이미지를 사전학습 분류기의 정확도(ACC)와 FID로 평가한 결과다.

| 역변환 | 보간 ACC ↑ | 보간 FID ↓ | 중심점 ACC ↑ | 중심점 FID ↓ |
|---|---:|---:|---:|---:|
| DDIM | 51.59 | 6.78 | 67.24 | 5.48 |
| ExactDPM | 52.01 | 6.13 | 68.14 | 5.32 |
| ReNoise | 52.51 | 6.0 | 69.14 | 5.22 |
| GNRI | 54.98 | 5.91 | 70.18 | 4.59 |

GNRI 시드로 얻은 보간 이미지와 중심점 이미지는 비교한 방법 중 분류 정확도가 가장 높고 FID가 가장 낮았다. 두 작업은 여러 시드를 조합해 새 이미지를 생성하므로, 이미지별 임베딩이나 스텝별 노이즈가 필요한 역변환을 적용하려면 시드 외의 정보도 조합하는 절차가 필요하다.

희소 개념 생성에서는 NAO의 중심점으로 SeedSelect를 초기화하고, 초기 시드를 얻는 역변환 기법을 비교했다. 표 3은 ImageNet1k 클래스를 LAION2B 내 등장 빈도로 나눈 결과다. Head는 100만 건 초과인 235개 클래스, Medium은 1만 건 초과·100만 건 미만인 509개 클래스, Tail은 1만 건 미만인 256개 클래스다. 그룹별 값은 사전학습 분류기의 클래스별 정확도를 그룹 안에서 평균낸 값이다.

| 역변환 | Head 정확도 ↑ | Medium 정확도 ↑ | Tail 정확도 ↑ | 전체 정확도 ↑ | FID ↓ | 초기화(초) ↓ | 최적화(초) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| DDIM | 98.5 | 96.9 | 85.1 | 94.3 | 6.4 | 25 | 29 |
| ExactDPM | 98.1 | 96.8 | 85.3 | 94.1 | 7.1 | 240 | 32 |
| ReNoise | 98.5 | 97.0 | 85.3 | 94.4 | 6.9 | 24 | 28 |
| GNRI | 98.6 | 97.9 | 89.1 | 95.8 | 6.3 | 17 | 25 |

GNRI와 비교 방법들의 정확도 차이는 Tail에서 가장 컸다. 이 NAO·SeedSelect 설정에서 GNRI를 사용한 경우 초기화와 이후 시드 최적화에 걸린 시간도 각각 가장 짧았다.
