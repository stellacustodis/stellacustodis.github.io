---
title: "LIGHTNING-FAST IMAGE INVERSION AND EDITING FOR TEXT-TO-IMAGE DIFFUSION MODELS"
seo_title: "GNRI 논문 리뷰: 고정점 잔차로 푸는 텍스트-이미지 확산 역변환"
date: 2026-11-28 15:10:09 +0900
permalink: /posts/fixed-point-inversion-for-text-to-image-diffusio/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-inversion, image-editing, newton-raphson, flow-matching]
description: "GNRI는 결정론적 이미지 반전의 고정점 잔차에 전이 분포의 유도 항을 더하고 좌표별 뉴턴 갱신으로 노이즈 시드를 찾는다. COCO 복원과 PIE-Bench 편집 실험에서 반전 시간과 이미지 품질을 비교한다."
related: [ddim, flow-matching, image-inversion-a-survey-from-gans-to-diffusion, diffusion-model-based-image-editing-a-survey]
paper:
  authors: "Dvir Samuel, Barak Meiri, Haggai Maron, Yoad Tewel, Nir Darshan, Shai Avidan, Gal Chechik, Rami Ben-Ari"
  venue: "ICLR 2025"
  presentation: "Poster"
  institutions: ["OriginAI", "NVIDIA", "Tel Aviv University", "Bar-Ilan University", "Technion"]
  arxiv: "https://arxiv.org/abs/2312.12540v5"
---

## DDIM 반전에서 한 스텝 앞의 잠재 변수가 필요한 이유

이미지 반전(image inversion)은 입력 이미지와 이를 설명하는 프롬프트 $p$로부터, 같은 프롬프트로 디노이징했을 때 입력을 복원하는 노이즈 시드를 찾는 문제다. $z_0$을 입력 이미지의 잠재 표현, $z_T$를 찾으려는 시드로 두면, 디노이징은 $z_t$에서 $z_{t-1}$로 진행한다. 반전은 알려진 $z_{t-1}$을 만들어 낼 $z_t\in\mathbb R^D$를 찾는 계산을 $t=1$부터 $T$까지 수행한다.

[DDIM](/posts/ddim/)의 식 (2)에서 $\epsilon_\theta(z_t,t,p)$는 제거할 노이즈를 예측한다. 논문의 표기에서 $\alpha_t=1-\beta_t$이고, 스케줄 함수 $\psi(\alpha)=\sqrt{1/\alpha-1}$의 두 시점 간 차이는 $\Delta\psi(\alpha_t)=\psi(\alpha_t)-\psi(\alpha_{t-1})$다.

$$
z_{t-1}
= \sqrt{\frac{\alpha_{t-1}}{\alpha_t}}\,z_t
- \sqrt{\alpha_{t-1}}\,\Delta\psi(\alpha_t)\,
  \epsilon_\theta(z_t,t,p).
$$

예측 노이즈 항을 좌변으로 옮기고 $z_t$의 계수로 나누면 식 (4)의 고정점(fixed point) 방정식이 된다. 반전 스텝 안에서 $z_{t-1},t,p$를 고정하고 후보 잠재 변수를 $z$로 쓰면 다음과 같다.

$$
z_t=f(z_t),\qquad
f(z)=
\sqrt{\frac{\alpha_t}{\alpha_{t-1}}}\,z_{t-1}
+ \sqrt{\alpha_t}\,\Delta\psi(\alpha_t)\,\epsilon_\theta(z,t,p).
$$

둘째 항은 디노이징에서 뺀 노이즈를 더하는데, 예측기에 넣어야 할 값이 바로 미지수 $z_t$다. 표준 DDIM 반전은 식 (5)에서 예측기를 $z_{t-1}$에 한 번 적용해 $f(z_{t-1})$을 다음 잠재 변수로 삼는다. $f(z_t)$와 이 근삿값의 차이는 두 후보에서 얻은 노이즈 예측값의 차이에 $\sqrt{\alpha_t}\,\Delta\psi(\alpha_t)$를 곱한 값이다. 인접 잠재 변수의 간격과 그 구간에서 예측기의 민감도가 오차에 함께 영향을 준다. 디노이징을 2~4스텝으로 수행하는 모델에서는 인접 시점 사이의 간격이 커서 이 오차가 두드러질 수 있다.

AIDI와 ReNoise는 고정점 반복으로 해를 찾고, ExactDPM은 고차 항을 포함한 반전 방정식에 기울기 하강법을 적용한다. 이 논문의 GNRI(Guided Newton-Raphson Inversion)는 잔차에 전이 분포 기반 유도 항을 더한 뒤 그 스칼라 목적함수를 미분해 뉴턴–랩슨 갱신에 사용한다. 오일러(Euler) 스케줄러에도 같은 고정점 구조가 생긴다. 속도 예측기 $v_\theta$와 스케줄 계수 $\sigma_t$를 쓰는 식 (3)을 $z_t$에 대해 정리하면 $f(z)=z_{t-1}+(\sigma_t-\sigma_{t-1})v_\theta(z,t,p)$다.

## 벡터 잔차를 스칼라로 줄여 좌표별 갱신 구하기

고정점 방정식의 벡터 잔차를 $r(z)=z-f(z)$로 두면, 식 (6)의 벡터 뉴턴 갱신은 잔차의 야코비안(Jacobian)으로 선형계를 푼다. 논문이 예로 든 Stable Diffusion의 잠재 차원은 약 16K다. 이 차원에서 전체 $D\times D$ 야코비안을 명시적으로 구성하는 방식은 계산 부담이 크다. 식 (7)은 잔차를 성분별 절댓값의 합으로 바꾼다.

$$
\hat r(z)=\|z-f(z)\|_1
=\sum_{i=1}^{D}|r_i(z)|.
$$

성분별 절댓값은 서로 상쇄되지 않으므로 $\hat r(z)=0$과 $r(z)=0$의 해는 같다. 스칼라 $\hat r$을 미분하면 좌표당 하나씩 총 $D$개의 편미분을 얻는다. 논문은 이 스칼라 잔차에 좌표별 뉴턴 갱신을 적용하는 방법을 NRI(Newton-Raphson Inversion)라고 부른다.

부록 A의 식 (A1)에서 일차항까지만 취하면 갱신 방향의 선택을 설명할 수 있다. 현재 후보 $z$에서 미분 가능한 스칼라 목적함수를 $S$, 편미분을 $g_i=\partial S(z)/\partial z_i$, 좌표별 이동량을 $\delta_i$로 두면 선형화한 방정식은 다음과 같다.

$$
S(z)+\sum_{i=1}^{D}g_i\delta_i=0.
$$

좌표 $D$개에 제약식 하나가 걸리므로 해가 여럿일 수 있다. 부록 A의 식 (A2)는 각 좌표가 일차항에 같은 양 $-S(z)/D$를 기여하도록 정한다. 모든 $g_i$가 0이 아닌 곳에서 $\delta_i=-S(z)/(Dg_i)$를 대입하면, $D$개 기여의 합이 $-S(z)$가 되어 현재 함수값을 상쇄한다. 식 (A3)은 이렇게 구한 이동량을 현재 좌표에 더하는 갱신이다.

## 가우시안 전이의 평균으로 뉴턴 갱신 유도하기

식 (1)의 정방향 전이는 평균 $\mu_t=\gamma_t z_{t-1}$, 공분산 $\Sigma_t=\beta_t I$인 가우시안이다. $I$는 잠재 공간의 항등행렬이다. 논문은 DDIM에 $\gamma_t=\sqrt{1-\beta_t}$를, 오일러 스케줄러에 $\gamma_t=\beta_t=1$을 둔다. 조건부 전이 밀도가 가장 큰 위치는 $\mu_t$다. 식 (8)의 유도 항은 이 평균으로부터 후보가 얼마나 떨어져 있는지 계산한다.

$$
G(z)=
\begin{cases}
\beta_t^{-1}\|z-\mu_t\| & \text{DDIM},\\
\|z-\mu_t\| & \text{Euler}.
\end{cases}
$$

DDIM에서는 같은 거리에 대해 $\beta_t$가 작을수록 유도 항이 커진다. 식 (9)의 $\lambda>0$는 전이 평균으로부터의 거리와 반전 방정식의 잔차 사이에서 가중치를 조절한다.

$$
\mathcal F(z)=\underbrace{\|z-f(z)\|_1}_{\text{반전 방정식의 잔차}}
+\lambda\underbrace{G(z)}_{\text{전이 평균에 기반한 유도 항}}.
$$

두 항은 모두 음이 아니므로, $\mathcal F(z)=0$이 되려면 $z=f(z)$와 $z=\mu_t$가 동시에 성립해야 한다. 공통 해가 없는 스텝에서는 $\mathcal F$를 작은 값으로 줄이는 것이 목적이다. 부록 B는 양의 국소 최솟값 근처에서의 거동을 논의하며, 이 경우의 수렴 분석을 후속 과제로 남긴다.

식 (10)에서 $k$는 한 스케줄러 스텝 안의 반복 번호이고, $g_i(z)$는 유도 항을 포함한 $\mathcal F$의 편미분이다. 초기 후보는 이전 스텝에서 구한 $z_{t-1}$이다. 분모의 $\eta$는 수치 안정성을 위해 더하는 작은 상수다.

$$
z_t^0=z_{t-1},\qquad
z_t^{k+1}(i)=z_t^k(i)-
\frac{1}{D}\frac{\mathcal F(z_t^k)}{g_i(z_t^k)+\eta}.
$$

![각 반전 시점에서 이전 잠재 변수로 초기화하고 뉴턴 갱신을 적용하는 흐름](/assets/img/posts/fixed-point-inversion-for-text-to-image-diffusio/figure2.png){: w="700" }
_그림 2. 확대 상자는 반전 한 스텝을 나타낸다. 녹색 점은 스텝 안에서 뉴턴 갱신으로 얻은 중간 후보다._

```text
z_prev ← 입력 이미지의 잠재 표현 z_0
각 반전 시점 t = 1, …, T에 대해:
    z_prev, t, p를 고정해 f와 G를 구성한다
    z ← z_prev
    반복을 종료할 때까지:
        value ← L1(z - f(z)) + λG(z)
        grad ← 현재 z에 대한 value의 기울기
        z ← z - (value / D) / (grad + η)    # 좌표별 나눗셈
    z_prev ← z
반환 z_prev
```

같은 후보 $z$에서 목적함수와 모든 편미분을 계산한 뒤 좌표를 함께 갱신한다. $f(z)$ 안의 예측기도 $z$에 의존하므로, 예측값을 상수로 고정하면 식 (10)에 필요한 편미분이 달라진다. 논문은 모델 파라미터를 고정한 채 PyTorch 자동 미분으로 잠재 변수에 대한 기울기를 계산한다. 모델 재학습, 미세조정, 프롬프트 최적화는 필요 없다.

잔차 성분이 0인 곳에서는 절댓값을 포함한 목적함수가 미분 가능하지 않을 수 있다. 오일러 스케줄러에서는 초기 후보 $z_{t-1}$이 $\mu_t$와 같아 유도 항도 노름의 원점에서 평가된다. $g_i+\eta$가 0에 가까운 좌표에서는 목적함수 값이 작아도 갱신 폭이 커질 수 있다.

## 낮은 잔차에서 갈라진 복원 PSNR

SDXL-Turbo로 COCO 이미지·캡션 5,000쌍을 반전했을 때, 고정점 반복, 기울기 하강법, 유도 항을 뺀 NRI는 모두 낮은 잔차에 도달했다. NRI는 잔차가 빠르게 줄었지만 복원의 최대 신호 대 잡음비(PSNR)와 추정 노이즈의 우도가 낮았다. GNRI는 NRI보다 잔차를 더 줄였고 복원 PSNR과 우도도 높았다.

$\hat r$은 한 스텝에서 방정식에 얼마나 근접했는지를 재고, PSNR은 전체 디노이징을 마친 이미지에서 측정한다. DDIM의 식 (2)에 후보 $z$를 넣어 얻는 디노이징 출력을 $h_t(z)$라고 하면, 식 (4)를 대입해 $h_t(z)-z_{t-1}=\sqrt{\alpha_{t-1}/\alpha_t}\,r(z)$를 얻는다. 같은 프롬프트와 스케줄에서 이 잔차가 모든 전이에서 0이면 디노이징은 반전 경로를 거슬러 $z_0$을 복원한다. 그림 3은 유한한 반복에서 얻은 스텝별 잔차와 복원 PSNR을 비교한다.

![SDXL-Turbo에서 반복별 반전 잔차, 복원 PSNR, 추정 노이즈의 음의 로그 우도를 비교한 그래프](/assets/img/posts/fixed-point-inversion-for-text-to-image-diffusio/figure3.png){: w="800" }
_그림 3. 왼쪽부터 잠재 차원으로 나눈 반전 잔차, 복원 PSNR, 추정 노이즈의 음의 로그 우도다. 오른쪽 값이 낮을수록 우도가 높다. 초록색은 NRI, 파란색은 GNRI다._

부록 E의 실험에서는 $\lambda=0$일 때 복원 성능이 낮았고, 시험한 값 중 $\lambda=0.1$에서 가장 높았다. 가중치를 더 키우면 PSNR이 떨어졌으며, $\lambda=1$에서 하락이 더 가팔라지기 시작했다. 저자들은 가중치가 너무 커지면 전이 평균과의 거리를 줄이는 쪽에 갱신이 치우쳐 반전 방정식을 맞추기 어려워질 수 있다고 해석한다.

부록 I의 Anderson 가속은 이전 고정점 함수값과 잔차를 활용하고, GNRI는 전이 평균 $\mu_t$를 활용한다. 표 I1은 저자들이 $q(z_0)$ 우도가 낮은 COCO 이미지 300장을 골라 비교한 결과다. 이 표본에서 GNRI가 찾은 후보는 평균 전이 우도와 복원 PSNR이 모두 높았다.

| 방법 | 평균 전이 우도 $q(z_t\mid z_{t-1})$ ↑ | PSNR ↑ | 반전 (초) ↓ |
| --- | ---: | ---: | ---: |
| Anderson 가속 | 0.34 | 18.3 | `Inf` |
| GNRI | 0.82 | 25.8 | 0.4 |

## 갱신 폭이 줄어드는 궤적과 캡션 불일치 사례

부록 C는 방정식 잔차 $\hat r(z^k)$와 별도로 연속 후보 사이의 거리를 측정한다. 부록 C의 갱신 사상을 $\tilde f$라고 두면 식 (C3)은 다음과 같다.

$$
\tilde r(z^k)=\|\tilde f(z^k)-z^k\|=\|z^{k+1}-z^k\|.
$$

이 사상의 수축 부등식이 두 연속 후보에 성립하면 다음 갱신 폭이 이전 갱신 폭의 $\rho$배 이하라는 식 (C5)가 나온다. 이 관계가 궤적을 따라 같은 $\rho<1$로 이어지면 갱신 폭은 기하급수적으로 줄어든다.

COCO 이미지·캡션 5,000쌍을 사용한 그림 C1에서 SDXL-Turbo와 Flux.1의 갱신 폭은 초기에 줄어들고 2~3회 무렵부터 변화가 작아졌다. 저자들은 GNRI의 첫 반복에서 약 0.50의 비율을 보고했으며, 비교한 고정점 반복의 값은 약 0.90이었다. 이 값은 관측한 반복 궤적의 갱신 폭을 비교한다. 수축 사상임을 보이려면 관심 영역의 모든 점 쌍에서 수축 부등식이 성립해야 한다.

부록 D의 COCO 2017 이미지·캡션 11만 8천 쌍 분석에서 저자들은 95.4%가 수렴했다고 보고했다. 이 사례에서 반전 잔차는 DDIM의 약 1에서 $10^{-4}$ 미만으로 내려갔고, 복원 PSNR은 25.7을 넘었다. 저자들은 나머지 4.6%를 캡션이 이미지와 맞지 않는 사례로 분류했다. 수렴 실패를 프롬프트와 이미지의 불일치 신호로 사용할 수 있는지는 후속 검증 과제로 남아 있다.

## COCO 복원에서 네트워크 평가 횟수와 GPU 메모리

주요 실험은 A100 한 장에서 SD2.1을 50스텝, SDXL-Turbo와 Flux.1-schnell을 각각 4스텝으로 설정했다. 복원 평가에서는 MS-COCO 2017 검증 이미지 5,000장의 첫 번째 캡션으로 시드를 찾고, 같은 캡션으로 디노이징한 이미지의 PSNR을 측정했다. 그림 4의 SDXL-Turbo와 Flux.1 비교에서 GNRI는 가장 높은 PSNR을 기록했고, 저자들이 [VAE](/posts/auto-encoding-variational-bayes/) 복원 상한으로 제시한 기준선에 가까웠다. 두 모델 모두 GNRI의 반전·복원 시간은 ReNoise와 ExactDPM보다 짧았고, DDIM의 점은 GNRI보다 시간 축에서 왼쪽에 있다.

![COCO 이미지 복원 예시와 모델별 PSNR 및 반전·복원 시간 비교](/assets/img/posts/fixed-point-inversion-for-text-to-image-diffusio/figure4.jpg){: w="800" }
_그림 4. 왼쪽은 복원 예시, 오른쪽은 모델별 복원 PSNR과 반전·복원 시간이다. 점선은 VAE 복원 기준선이다._

표 H1은 SDXL-Turbo와 COCO 검증 세트에서 반전 비용을 네트워크 평가 횟수(neural function evaluations, NFE)로 비교한다. GNRI의 6회는 4스텝에 스텝당 평균 1.5회의 뉴턴 반복을 곱한 값이다. GNRI는 반복마다 목적함수의 기울기도 계산하므로 실행 시간은 별도로 측정한다.

| 방법 | 복원 PSNR ↑ | NFE ↓ |
| --- | ---: | ---: |
| ReNoise | 18.1 | 36 |
| ExactDPM | 20.0 | 40 |
| TurboEdit | 22 | 8 |
| GNRI | 23.9 | 6 |

같은 모델과 검증 세트에서 확률적 [DDPM](/posts/ddpm/) 반전인 EditFriendly는 스텝마다 추가 노이즈를 저장한다. 표 H2에서는 EditFriendly가 더 높은 복원 PSNR을 얻고, GNRI는 더 짧은 시간에 반전을 마친다.

| 방법 | 복원 PSNR ↑ | 반전 (초) ↓ |
| --- | ---: | ---: |
| EditFriendly | 26.1 | 32.3 |
| GNRI | 23.9 | 0.521 |

표 J1의 두 GPU에서는 GNRI가 ExactDPM과 비슷한 메모리를 쓰면서 더 빨리 반전했다. 두 GPU에서 메모리 사용량이 가장 낮은 방법은 AIDI였다.

| 방법 | A100 40GB 메모리 (GB) ↓ | A100 반전 (초) ↓ | RTX 3090 Ti 24GB 메모리 (GB) ↓ | RTX 3090 Ti 반전 (초) ↓ |
| --- | ---: | ---: | ---: | ---: |
| AIDI | 15 | 5 | 16 | 13 |
| ExactDPM | 30 | 17 | 20 | 25 |
| GNRI | 28 | 0.4 | 19 | 1 |

## PIE-Bench에서 배경을 보존하며 프롬프트 바꾸기

논문은 반복 기반 반전법의 편집에 [Prompt-to-Prompt](/posts/prompt-to-prompt-image-editing-with-cross-attent/)를 사용했다. 그림 5의 MS-COCO 이미지 100장 평가에서는 구조 보존을 LPIPS로, 대상 프롬프트와의 일치도를 [CLIP](/posts/transferable-visual-models-from-natural-language/) 점수로 측정했다. 정성 비교의 첫 사례에서 GNRI는 표지판의 글자를 유지하면서 고양이를 개로 바꿨다.

![실제 이미지에서 프롬프트에 따른 편집 결과와 LPIPS 및 CLIP 점수 비교](/assets/img/posts/fixed-point-inversion-for-text-to-image-diffusio/figure5.jpg){: w="800" }
_그림 5. 왼쪽은 실제 이미지의 편집 예시, 오른쪽은 원본 구조 보존과 대상 프롬프트 일치도 비교다._

표 1은 단일 A100에서 SDXL-Turbo로 PIE-Bench의 묘사형 프롬프트를 사용해 편집한 결과다. GNRI는 배경 보존 네 지표와 전체 이미지·편집 영역의 CLIP 유사도에서 모두 가장 좋은 값을 기록했다. 반전 시간은 DDIM이 0.454초로 가장 짧았고, GNRI는 0.521초였다. 두 방법의 `Forward` 시간은 0.445초로 같았다.

| 방법 | 배경 PSNR ↑ | 배경 LPIPS ×10³ ↓ | 배경 MSE ×10⁴ ↓ | 배경 SSIM ×10² ↑ | 전체 CLIP ↑ | 편집 영역 CLIP ↑ | 반전 (초) ↓ | Forward (초) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DDIM | 18.59 | 177.96 | 184.69 | 66.86 | 23.62 | 21.20 | 0.454 | 0.445 |
| ReNoise | 27.11 | 49.25 | 31.23 | 72.3 | 23.98 | 21.26 | 5.41 | 0.445 |
| ExactDPM | 24.54 | 59.88 | 36.49 | 69.18 | 23.77 | 21.23 | 15.11 | 0.445 |
| EditFriendly | 24.55 | 91.88 | 95.58 | 81.57 | 23.97 | 21.03 | 32.3 | 23.1 |
| Direct Inv | 27.22 | 54.55 | 62.86 | 84.76 | 25.02 | 22.10 | 4.3 | 50 |
| TurboEdit | 29.52 | 44.74 | 26.08 | 91.59 | 25.05 | 22.34 | 0.981 | 0.569 |
| GNRI | 30.22 | 40.15 | 20.10 | 98.66 | 26.15 | 23.26 | 0.521 | 0.445 |

사용자 평가에서는 이미지 100장을 장당 평가자 3명이 보고, 요청한 편집을 반영하면서 원본을 잘 보존하는 결과를 골랐다. 비교한 세 방법의 선호도는 GNRI 71.6%, ReNoise 15.9%, ExactDPM 12.5%였다. 그림 1은 A100에서 Flux.1-schnell을 사용한 연속 편집 예에서 한 차례 반전·편집에 0.4초를 제시한다. 부록 K는 여러 마리의 개를 고양이로 바꾸거나 한 접시의 두 음식을 동시에 바꾸는 정성 예시를 제시한다.

## 보간과 희소 개념 생성에서 반전 시드 바꾸기

시드 보간(seed interpolation)은 두 이미지에서 각각 얻은 시드 사이를 탐색한다. 중심점(centroid) 탐색은 여러 이미지를 반전한 시드 집합에서 대표점을 찾는다. 두 작업은 공통 시드 공간에서 좌표를 조작하므로, 복원에 이미지별 임베딩이나 스텝별 추가 노이즈가 필요한 방법은 같은 방식으로 적용하기 어렵다. 표 2에서 GNRI로 얻은 시드를 사용했을 때 보간과 중심점 생성 모두 사전학습 분류기의 정확도(ACC)가 가장 높고 FID가 가장 낮았다.

| 반전 방법 | 보간 ACC ↑ | 보간 FID ↓ | 중심점 ACC ↑ | 중심점 FID ↓ |
| --- | ---: | ---: | ---: | ---: |
| DDIM | 51.59 | 6.78 | 67.24 | 5.48 |
| ExactDPM | 52.01 | 6.13 | 68.14 | 5.32 |
| ReNoise | 52.51 | 6.0 | 69.14 | 5.22 |
| GNRI | 54.98 | 5.91 | 70.18 | 4.59 |

희소 개념 생성 실험에서는 반전기로 얻은 시드에서 NAO 중심점을 계산해 SeedSelect를 초기화했다. SeedSelect는 이 출발점에서 시드를 반복적으로 다듬어 소수의 예시 이미지가 보여 주는 개념의 새 이미지를 생성한다. 표 3은 같은 절차에서 반전기를 바꿔 비교한다. ImageNet1k 클래스는 LAION2B 내 표본 수가 100만 개 초과인 Head 235개 클래스, 1만 개 초과 100만 개 미만인 Medium 509개 클래스, 1만 개 미만인 Tail 256개 클래스로 나뉜다. 각 그룹의 ACC는 클래스별 정확도의 평균이다.

| 반전 방법 | Head ACC ↑ | Medium ACC ↑ | Tail ACC ↑ | 전체 ACC ↑ | FID ↓ | 초기화 (초) ↓ | 최적화 (초) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DDIM | 98.5 | 96.9 | 85.1 | 94.3 | 6.4 | 25 | 29 |
| ExactDPM | 98.1 | 96.8 | 85.3 | 94.1 | 7.1 | 240 | 32 |
| ReNoise | 98.5 | 97.0 | 85.3 | 94.4 | 6.9 | 24 | 28 |
| GNRI | 98.6 | 97.9 | 89.1 | 95.8 | 6.3 | 17 | 25 |

GNRI의 정확도 개선 폭은 Tail에서 가장 컸다. Head 정확도는 다른 반전기와 비슷한 수준이었고, SeedSelect의 초기화와 후속 최적화 시간은 모두 GNRI를 사용했을 때 가장 짧았다.
