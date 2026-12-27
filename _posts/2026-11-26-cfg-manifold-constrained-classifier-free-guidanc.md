---
title: "CFG++: MANIFOLD-CONSTRAINED CLASSIFIER FREE GUIDANCE FOR DIFFUSION MODELS"
seo_title: "CFG++ 논문 리뷰: 다양체를 벗어나지 않는 Classifier-Free Guidance"
date: 2026-11-26 03:45:43 +0900
permalink: /posts/cfg-manifold-constrained-classifier-free-guidanc/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, classifier-free-guidance, ddim, inverse-problems]
description: "CFG++는 DDIM의 깨끗한 추정치에 텍스트 조건을 반영하고 재노이징에 무조건 노이즈 예측을 사용한다. 이 갱신의 유도와 이미지 생성, 역변환, 얼굴 복원에서의 실험 결과를 살펴본다."
related: [ddim]
paper:
  authors: "Hyungjin Chung∗, Jeongsol Kim∗, Geon Yeong Park∗, Hyelin Nam∗, Jong Chul Ye"
  venue: "ICLR 2025"
  presentation: "Poster"
  institutions: ["KAIST"]
  url: "https://cfgpp-diffusion.github.io"
---

## DDIM에서 조건 차이가 들어가는 두 지점

분류기 없는 가이던스(classifier-free guidance, CFG)는 텍스트 조건에서 얻은 노이즈 예측과 무조건 예측의 차이를 증폭한다. [DDIM](/posts/ddim/)에서는 이 차이가 깨끗한 샘플을 추정할 때와 다음 노이즈 상태를 만드는 재노이징(renoising)에 모두 들어간다. CFG++는 텍스트 조건을 깨끗한 추정치에 반영하고, 재노이징에는 무조건 예측을 사용한다. 저자들은 이 갱신을 확산 역문제에서 유도하고 이미지 생성, DDIM 역변환, 이미지 복원에서 평가했다. [논문 프로젝트 페이지](https://cfgpp-diffusion.github.io)

텍스트 조건만 넣어 샘플링하면 조건이 생성 결과에 약하게 반영될 수 있다. 기존 CFG는 무조건 스코어에 조건부 스코어와의 차이를 가중해 더한다. 식 (5)는 $p^\omega(x\mid c)\propto p(x)p(c\mid x)^\omega$의 스코어를 이 형태로 쓴다. $\omega$가 커지면 조건 성분의 비중이 높아진다. 논문은 큰 가중치에서 샘플 다양성이 줄거나 DDIM 역변환 오차가 커질 수 있다고 지적한다.

$x_t$는 시간 $t$의 노이즈 상태, $c$는 텍스트 조건, $\varnothing$은 빈 조건이다. 같은 $x_t$에서 얻은 무조건·조건부 노이즈 예측을 각각 $\hat\epsilon_\varnothing(x_t)$, $\hat\epsilon_c(x_t)$로 둔다. 두 예측은 $x_t$와 같은 공간의 벡터다. 논문은 픽셀과 잠재 공간에 같은 기호를 쓴다. 식 (6)의 혼합을 일반 가중치 $g$로 쓰면 다음과 같다.

$$
\delta\hat\epsilon_c(x_t)=\hat\epsilon_c(x_t)-\hat\epsilon_\varnothing(x_t),
\qquad
\hat\epsilon_c^g(x_t)=\hat\epsilon_\varnothing(x_t)+g\,\delta\hat\epsilon_c(x_t).
$$

$\sqrt{\bar\alpha_t}$는 분산 보존(variance preserving, VP) 스케줄에서 깨끗한 신호에 곱하는 계수다. 트위디 공식(Tweedie’s formula)에 따른 식 (2)는 $x_t$에서 $\sqrt{1-\bar\alpha_t}\,\hat\epsilon_\varnothing(x_t)$를 빼고 $\sqrt{\bar\alpha_t}$로 나눠 깨끗한 샘플의 추정치 $\hat x_\varnothing(x_t)$를 얻는다. 같은 계산에 $\hat\epsilon_c(x_t)$를 쓰면 조건부 추정치 $\hat x_c(x_t)$를 얻는다. 알고리즘 1의 CFG는 이 계산에 $\hat\epsilon_c^\omega(x_t)$를 쓰고, $x_{t-1}$을 만들 때 같은 예측에 $\sqrt{1-\bar\alpha_{t-1}}$를 곱해 더한다.

## 텍스트 점수 매칭에서 깨끗한 추정치의 보간으로

확산 역문제 풀이에서는 무조건 모델이 제공하는 데이터 다양체(manifold) $\mathcal M$ 위에서 관측이나 조건에 맞는 해를 찾는다. 확산 사후 샘플링(diffusion posterior sampling, DPS)은 깨끗한 추정치에서 손실을 평가하고 그 손실을 노이즈 상태 $x_t$에 대해 미분한다. 분해 확산 샘플링(decomposed diffusion sampling, DDS)은 다양체에 대한 추가 가정 아래 깨끗한 추정치에서 직접 갱신 방향을 계산한다. 식 (7)에서 식 (8)로 미분 대상을 바꾸는 이 근사를 쓰면 노이즈 예측 신경망의 야코비안(Jacobian) 계산을 피할 수 있다.

CFG++는 DDS에 텍스트 조건부 점수 매칭 손실(text-conditioned score matching loss)을 넣는다. 논문이 점수 증류 샘플링(score distillation sampling, SDS) 손실이라고도 부르는 식 (9)에서 $x\in\mathcal M$은 깨끗한 후보고, $\epsilon$은 후보에 섞는 노이즈다.

$$
\min_{x\in\mathcal M}\ell_{\mathrm{sds}}(x),
\qquad
\ell_{\mathrm{sds}}(x)
=\left\|
\epsilon_\theta\!\left(\sqrt{\bar\alpha_t}\,x+
\sqrt{1-\bar\alpha_t}\,\epsilon,\ c\right)-\epsilon
\right\|_2^2.
$$

$0<\bar\alpha_t<1$인 스텝에서 $x_t=\sqrt{\bar\alpha_t}x+\sqrt{1-\bar\alpha_t}\epsilon$으로 놓고 $\epsilon$을 소거하면, 잔차는 $\sqrt{\bar\alpha_t/(1-\bar\alpha_t)}\,[x-\hat x_c(x_t)]$가 된다. 여기서 $x_t$와 조건부 추정치 $\hat x_c(x_t)$를 고정한 한 스텝의 손실을 미분하면, 기울기는 $2\bar\alpha_t[x-\hat x_c(x_t)]/(1-\bar\alpha_t)$다. 식 (10)의 DDS 갱신을 $x=\hat x_\varnothing(x_t)$에서 시작하므로 음의 기울기는 무조건 추정치에서 조건부 추정치로 향한다. 스텝 크기 $\gamma_t>0$와 손실 계수를 $\lambda=2\bar\alpha_t\gamma_t/(1-\bar\alpha_t)$로 묶으면 식 (11)의 갱신을 얻는다.

$$
x_{t-1}=
\sqrt{\bar\alpha_{t-1}}\,
\bigl[\hat x_\varnothing(x_t)+\lambda(\hat x_c(x_t)-\hat x_\varnothing(x_t))\bigr]
+\sqrt{1-\bar\alpha_{t-1}}\,\hat\epsilon_\varnothing(x_t).
$$

대괄호 안은 식 (16)의 보간 $(1-\lambda)\hat x_\varnothing+\lambda\hat x_c$다. $\lambda=0$이면 무조건 DDIM으로 돌아가고, $\lambda=1$이면 깨끗한 추정치가 조건부 추정치에 도달한다. 재노이징에는 두 경우 모두 무조건 예측을 쓴다. 고정된 $x_t$에서 트위디 추정은 노이즈 예측의 아핀(affine) 변환이다. 보간 가중치의 합이 1이므로 노이즈 예측을 먼저 섞고 트위디 추정을 한 번 적용해도 같은 깨끗한 추정치를 얻는다. 알고리즘 2는 식 (12)와 (13)을 다음 순서로 실행한다.

```text
입력 조건: λ ∈ [0, 1]
x_T ← 표준 가우시안에서 샘플링
for t = T, T−1, ..., 1:
    ε_uncond ← 같은 x_t에서 빈 조건으로 노이즈 예측
    ε_cond   ← 같은 x_t에서 텍스트 조건으로 노이즈 예측
    ε_guided ← ε_uncond + λ × (ε_cond − ε_uncond)
    x_clean  ← (x_t − sqrt(1 − ᾱ_t) × ε_guided) / sqrt(ᾱ_t)
    x_(t−1)  ← sqrt(ᾱ_(t−1)) × x_clean + sqrt(1 − ᾱ_(t−1)) × ε_uncond
return x_0
```

깨끗한 추정치를 계산할 때는 현재 시간 $t$의 계수를 쓰고, 다음 상태를 만들 때는 $t-1$의 계수를 쓴다. 재노이징에는 혼합 예측을 만들 때 계산한 $\epsilon_{\mathrm{uncond}}$를 재사용하므로 기존 CFG와 같은 신경망 평가 횟수로 갱신할 수 있다.

## 외삽과 재노이징이 만드는 두 종류의 이동

식 (16)에서 두 추정치가 서로 다르고 $\omega>1$이면 CFG의 깨끗한 추정치는 조건부 추정치를 지나 외삽(extrapolation)한다. 저자들의 기하학적 설명은 깨끗한 데이터 다양체를 구간별 선형으로 본다. 같은 선형 구간에 놓인 두 추정치를 $\lambda\in[0,1]$에서 보간하면 그 스텝의 깨끗한 추정치는 구간 안에 머문다. 재노이징에서도 별도의 편차가 생긴다. 입력 $x_t$와 혼합 가중치 $g$를 고정하고 CFG 갱신에서 CFG++ 갱신을 빼면, 재노이징의 조건 성분 $\sqrt{1-\bar\alpha_{t-1}}\,g\,\delta\hat\epsilon_c(x_t)$가 남는다.

![깨끗한 추정치의 외삽과 재노이징 중 조건 성분에 의한 이동](/assets/img/posts/cfg-manifold-constrained-classifier-free-guidanc/figure3.png){: w="700" }
_그림 3. (a) 깨끗한 추정치의 외삽과 (b) 다음 노이즈 상태의 재노이징 편차._

가중치 $g$를 고정한 채 알고리즘 1과 2의 $t+1\to t$ 갱신을 시간 $t$의 트위디 추정식에 대입하면 인접 스텝의 깨끗한 추정치 차이를 얻는다. $\epsilon_{\mathrm{re}}(x_{t+1})$는 직전 스텝의 재노이징에 쓴 예측이다.

$$
\hat x_c^g(x_t)-\hat x_c^g(x_{t+1})
=
\frac{\sqrt{1-\bar\alpha_t}}{\sqrt{\bar\alpha_t}}
\left[\epsilon_{\mathrm{re}}(x_{t+1})-\hat\epsilon_c^g(x_t)\right].
$$

직전 추정치에 곱한 $\sqrt{\bar\alpha_t}$가 현재 추정식의 분모와 소거된 결과다. CFG에서는 직전 스텝과 현재 스텝의 조건 차이가 대괄호에 반대 부호로 들어간다. 인접한 두 조건 차이가 비슷하면 서로 일부 상쇄된다. CFG++에서는 직전 스텝에 무조건 예측을 써서 대괄호의 조건 성분이 현재 스텝의 예측에서만 나온다.

논문 3.2절은 식 (9)의 시간별 계수를 제거한 정규화 손실을 $\|x-\hat x_c(x_t)\|_2^2$로 쓴다. SDXL에서 프롬프트 55개로 평균을 낸 그림 4에서는 역확산 초반에 CFG++ 곡선이 CFG보다 낮고 변동 폭이 작다. 가이던스 적용 구간을 제한한 Kynkäänniemi 등의 연구도 초반 CFG가 샘플 다양성을 낮출 수 있다고 보고했다.

![SDXL에서 프롬프트 55개로 평균 낸 역확산 중 점수 매칭 손실](/assets/img/posts/cfg-manifold-constrained-classifier-free-guidanc/figure4.jpg){: w="700" }
_그림 4. SDXL 역확산 중 CFG와 CFG++의 점수 매칭 손실. 논문 본문은 제곱 노름으로 손실을 정의하며, 그림의 세로축에는 제곱 지수 없이 노름만 적혀 있다._

같은 $x_t$에서 두 갱신의 조건 성분은 모두 $\delta\hat\epsilon_c(x_t)$의 스칼라배이며, 그 계수는 노이즈 스케줄에 따라 달라진다. 노이즈가 줄어드는 DDIM 스텝에서는 §5의 설명처럼 기존 CFG의 가중치를 시간별로 조정해 CFG++와 같은 $x_{t-1}$을 얻을 수 있다. 부록 D의 식 (46)은 깨끗한 추정치와 재노이징의 가중치를 따로 둔다. 재노이징 가중치 $\omega'=0$이 CFG++ 끝점이고, 두 가중치가 같으면 CFG 끝점이다. 가이던스 스케줄의 적분을 1로 맞춘 COCO-1k 비교에서 $\omega'$가 커질수록 FID는 올라갔고 ImageReward는 내려갔다.

| 재노이징 가중치 $\omega'$ (표 4) | 0.0 (CFG++) | 0.4 | 0.6 | 0.8 | 1.0 (CFG) |
|---|---:|---:|---:|---:|---:|
| FID ↓ | 66.52 | 66.60 | 66.78 | 67.50 | 68.10 |
| ImageReward ↑ | −0.112 | −0.125 | −0.126 | −0.153 | −0.420 |

## DDIM 역변환에서 증폭되는 인접 스텝 오차

DDIM 역변환(inversion)은 깨끗한 상태 $x_0$에서 시작해, 다시 샘플링했을 때 원본을 재구성할 수 있는 노이즈 상태 $x_T$를 찾는다. $x_{t-1}$에서 $x_t$를 복원할 때 샘플링 식에는 아직 모르는 $x_t$에서의 노이즈 예측이 들어 있다. 무조건 DDIM의 식 (17)과 (18)은 인접 스텝의 예측이 비슷하다고 가정하고, 이미 알고 있는 $x_{t-1}$에서 예측을 계산한다.

CFG 역변환의 알고리즘 3은 $x_{t-1}$에서 계산한 혼합 예측을 두 번 쓴다. 먼저 $t-1$의 노이즈 계수를 곱해 빼고 깨끗한 추정치를 구한다. 이어서 같은 혼합 예측에 $t$의 노이즈 계수를 곱해 더하고 $x_t$를 근사한다. CFG++의 알고리즘 4는 두 계산에 서로 다른 예측을 쓴다. 식 (19)에서는 샘플링 중 재노이징에 썼던 무조건 성분을 $x_{t-1}$에서 제거해 깨끗한 추정치를 구하고, 식 (20)에서는 혼합 성분으로 $x_t$를 근사한다. 두 예측 모두 현재 알고 있는 $x_{t-1}$에서 계산한다.

식 (21)을 고정된 인접 상태 쌍에 대해 전개하면, 혼합 노이즈 예측의 차이는 무조건 예측의 차이와 조건 방향 변화의 가중합이다.

$$
\hat\epsilon_c^g(x_t)-\hat\epsilon_c^g(x_{t-1})
=
\hat\epsilon_\varnothing(x_t)-\hat\epsilon_\varnothing(x_{t-1})
+g\,[\delta\hat\epsilon_c(x_t)-\delta\hat\epsilon_c(x_{t-1})].
$$

무조건 예측 차이를 무시할 수 있는 근사에서 조건 방향이 실제로 변하면, 식 (22)처럼 $0\le\lambda<\omega$일 때 조건 방향 변화에서 오는 오차가 작아진다. 이는 고정된 인접 상태 쌍에서 노이즈 예측을 바꿔 쓰며 생기는 국소 오차의 비교다. 실제 복원 품질은 역변환과 재샘플링을 거친 이미지로 평가했다.

그림 6(b)는 COCO 2014 검증 세트 5천 장에서 CFG++의 신경망 함수 평가 횟수(neural function evaluation, NFE) 10 설정을 CFG의 10 NFE 및 20 NFE 설정과 비교한다. 그림에 표시된 가중치 쌍 다섯 개 모두에서 CFG++의 PSNR이 두 CFG 설정보다 높고 RMSE는 낮았다. 그림 6(c)의 SDXL 편집 예시는 역변환에 5 NFE를 사용했다. 원본 프롬프트로 역변환한 뒤 편집할 단어를 바꿔 다시 샘플링했으며, 저자들이 제시한 사례에서 CFG++는 대상 개념을 바꾸면서 배경의 물보라를 보존했다.

![DDIM 역변환 후 재구성 예시와 정량 비교, SDXL 편집 예시](/assets/img/posts/cfg-manifold-constrained-classifier-free-guidanc/figure6.jpg){: w="800" }
_그림 6. (a) 재구성 이미지, (b) 원본 대비 재구성 지표, (c) 텍스트 조건을 바꾼 SDXL 편집 결과._

## 50 NFE DDIM과 가속 샘플러의 생성 결과

저자들은 지정한 $\lambda$마다 CFG와 CFG++에서 같은 시드로 이미지를 생성하고, 결과 사이의 LPIPS 거리가 가장 작은 $\omega$를 찾았다. 표 1은 50 NFE DDIM에서 SD v1.5로 COCO 캡션 1만 개의 이미지를 생성한 결과다. 표 1과 표 2의 지표는 **CFG → CFG++** 순서로 읽는다.

| 가중치 쌍 $(\omega,\lambda)$ | FID ↓ | CLIP 유사도 ↑ | ImageReward ↑ |
|---|---:|---:|---:|
| $(2.0,0.2)$ | 13.84 → 12.75 | 0.298 → 0.303 | −0.235 → −0.218 |
| $(5.0,0.4)$ | 15.08 → 14.95 | 0.310 → 0.310 | 0.068 → 0.071 |
| $(7.5,0.6)$ | 17.71 → 17.47 | 0.312 → 0.312 | 0.152 → 0.156 |
| $(9.0,0.8)$ | 20.01 → 19.34 | 0.312 → 0.313 | 0.170 → 0.208 |
| $(12.5,1.0)$ | 21.23 → 20.88 | 0.313 → 0.313 | 0.192 → 0.194 |

대응 가중치 다섯 쌍에서 CFG++의 FID는 모두 낮았고, CLIP 유사도는 같거나 높았다. 각 방법에서 가중치를 높이면 CLIP 유사도가 올라가거나 유지되는 동안 FID도 높아졌다. 이 비교에서는 강한 가이던스가 프롬프트 정합성과 생성 분포 품질에 서로 다른 영향을 보였다.

CFG++를 적용한 DPM-Solver++ 2M의 첫 스텝은 가이던스를 적용한 깨끗한 추정치에 현재 상태와 무조건 추정치의 차이를 스케줄 계수로 조정해 더한다. 이후 식 (26)은 현재 상태의 깨끗한 추정치에 가이던스를 적용하고, 고차 보정에는 직전 두 상태의 무조건 추정치 차이를 사용한다. 따라서 다음 스텝의 보정에 넘길 이력은 무조건 추정치다.

표 2의 증류 모델 SDXL-Turbo와 SDXL-Lightning은 같은 5천 개 프롬프트로 6 NFE에서 평가했다. 각각 DreamShaper XL과 Leosam’s HelloWorld XL을 사용했다.

| 모델·샘플러 | NFE | FID ↓ | CLIP 유사도 ↑ | ImageReward ↑ |
|---|---:|---:|---:|---:|
| SDXL-Turbo | 6 | 59.67 → 59.21 | 0.320 → 0.325 | 0.777 → 0.968 |
| SDXL-Lightning | 6 | 56.11 → 55.19 | 0.322 → 0.324 | 0.691 → 0.829 |
| SD v1.5 · DPM++ 2M | 20 | 32.72 → 32.58 | 0.313 → 0.312 | 0.086 → 0.023 |

증류 모델 두 종에서는 세 지표가 모두 개선됐다. DPM++ 2M에서는 FID가 소폭 내려갔고 CLIP 유사도와 ImageReward도 내려갔다. 이 설정에서는 $\omega=5.0$에 $\lambda=1.0$이 대응했다. 50 NFE DDIM에서 같은 $\omega$에 대응한 값은 $\lambda=0.4$였다. 저자들은 20 NFE 2M에서 더 강한 가이던스를 얻으려면 $\lambda$를 1보다 조금 높여야 했다고 보고했다. 이 범위에서 깨끗한 추정치는 조건부 추정치를 지나 외삽한다.

![6 NFE에서 SDXL-Turbo와 SDXL-Lightning의 CFG 및 CFG++ 생성 결과](/assets/img/posts/cfg-manifold-constrained-classifier-free-guidanc/figure5.jpg){: w="800" }
_그림 5. 6 NFE에서 두 증류 모델의 텍스트 기반 이미지 생성 예시._

부록 B는 플로 매칭(flow matching)에서도 끝점 추정치와 잔차에 서로 다른 예측을 쓸 수 있음을 보인다. 두 끝점을 잇는 $x_t=(1-t)x_0+tx_1$의 내부 시각 $t\in(0,1)$에서, 속도 예측 $v_\theta(x_t,t)$로 끝점 $x_0$의 추정치 $D_\theta(x_t,t)=x_t-tv_\theta(x_t,t)$를 정의한다. 이를 전개하면 $D_\theta-x_0=t[(x_1-x_0)-v_\theta]$다. 따라서 끝점 잔차의 제곱에 식 (32)의 $1/t^2$를 곱하면 식 (31)의 속도 잔차 제곱이 된다.

식 (33)의 상미분방정식(ODE)은 같은 속도장을 $\dot x_t=v_\theta(x_t,t)=[x_t-D_\theta(x_t,t)]/t$로 쓴다. 식 (34)의 CFG는 이 속도장에 무조건 속도 $v_\theta(x_t,t,\varnothing)$를 놓고, 조건부 속도와의 차이 $v_\theta(x_t,t,c)-v_\theta(x_t,t,\varnothing)$를 $\omega$로 가중해 더한다. 오일러(Euler) 갱신에서 CFG는 혼합 속도로 만든 끝점 추정치를 끝점 항과 잔차 항에 모두 쓴다. CFG++는 $\lambda$로 가이던스한 끝점 추정치에 무조건 끝점 추정치로 구한 잔차를 $t_{i+1}/t_i$로 스케일해 더한다. 이 부록은 선형 보간 경로에서의 갱신을 유도한다. 논문의 정량 평가는 확산 모델을 대상으로 했다.

## PSLD 얼굴 복원에서 지표마다 달라진 결과

텍스트 조건부 역문제에서는 열화 연산자 $A$와 관측 잡음 $n$이 만든 $y=A(x)+n$에서 원본 $x$를 복원한다. 논문은 잠재 확산 역문제 풀이기 PSLD에 CFG와 CFG++를 각각 결합했다. SD v1.5를 기반으로 FFHQ의 $512\times512$ 얼굴 이미지 1천 장을 평가했고, 텍스트 조건은 “a high-quality photo of a face”로 고정했다. 인페인팅에서는 자유형 마스크로 10–20%를 가리고 평가할 때 마스크 바깥을 정답 이미지로 채웠다.

표 3의 각 칸은 **FID ↓ / LPIPS ↓ / PSNR ↑** 순서다.

| 복원 과제 | PSLD | PSLD + CFG | PSLD + CFG++ |
|---|---|---|---|
| 8배 초해상도 | 46.24 / 0.413 / 24.41 | 41.24 / 0.394 / 24.91 | 36.58 / 0.385 / 24.87 |
| 모션 디블러링 | 97.51 / 0.500 / 21.83 | 91.90 / 0.493 / 22.29 | 65.67 / 0.482 / 21.93 |
| 가우시안 디블러링 | 41.65 / 0.388 / 26.88 | 41.52 / 0.390 / 26.94 | 39.85 / 0.400 / 26.90 |
| 인페인팅 | 10.27 / 0.053 / 30.15 | 9.36 / 0.055 / 30.27 | 9.78 / 0.052 / 30.31 |

모션 디블러링에서 CFG++는 가장 낮은 FID와 LPIPS를 기록했고, PSNR은 CFG가 가장 높았다. 가우시안 디블러링에서는 CFG++의 FID가 가장 낮고 LPIPS는 세 구성 중 가장 높았다. 인페인팅에서는 CFG++가 LPIPS와 PSNR에서 앞섰고, CFG의 FID가 가장 낮았다. 복원 이미지 집합과 개별 이미지의 원본 충실도를 평가하는 지표에서 방법의 순위가 달랐다.

부록 E에서 PSLD와 PSLD + CFG는 모든 과제에 복원 스텝 크기 $\eta=1.0$, $\gamma=0.1$을 사용했다. 표 5는 PSLD + CFG++의 과제별 설정과 PSLD + CFG에 적용한 대응 가중치 $\omega$를 보여 준다. 초해상도와 두 디블러링 과제에서는 가이던스 설정과 복원 스텝 크기가 함께 바뀌므로 표 3만으로는 가이던스 변경의 효과를 따로 추정하기 어렵다.

| 복원 과제 | CFG++의 $\eta$ | CFG++의 $\gamma$ | CFG++의 $\lambda$ | CFG의 $\omega$ |
|---|---:|---:|---:|---:|
| 8배 초해상도 | 1.3 | 0.1 | 0.1 | 1.5 |
| 모션 디블러링 | 0.4 | 0.025 | 0.2 | 2.0 |
| 가우시안 디블러링 | 1.0 | 0.12 | 0.2 | 2.0 |
| 인페인팅 | 1.0 | 0.1 | 0.6 | 7.5 |

![PSLD의 8배 초해상도와 모션 디블러링 결과](/assets/img/posts/cfg-manifold-constrained-classifier-free-guidanc/figure7.jpg){: w="800" }
_그림 7. PSLD에 CFG와 CFG++를 적용한 8배 초해상도와 모션 디블러링의 얼굴 복원 예시._
