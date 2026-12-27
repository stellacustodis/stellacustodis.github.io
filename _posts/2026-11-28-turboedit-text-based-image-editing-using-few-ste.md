---
title: "TurboEdit: Text-Based Image Editing Using Few-Step Diffusion Models"
seo_title: "TurboEdit 논문 리뷰: SDXL-Turbo로 3~4스텝 이미지 편집"
date: 2026-11-28 07:15:54 +0900
permalink: /posts/turboedit-text-based-image-editing-using-few-ste/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-editing, diffusion-inversion, sdxl-turbo]
description: "TurboEdit은 SDXL-Turbo의 역방향 시점을 이동해 노이즈 역산의 아티팩트를 줄이고, 프롬프트 교체로 생긴 예측 차이를 증폭해 3~4스텝으로 이미지를 편집한다. DDPM 역산의 갱신식과 원본 보존·편집 강도·속도 사이의 관계를 살펴본다."
related: [ddpm, ddim, edit-friendly-ddpm-noise-space-inversion-and-man]
paper:
  authors: "Gilad Deutch, Rinon Gal, Daniel Garibi, Or Patashnik, and Daniel Cohen-Or"
  venue: "SIGGRAPH Asia 2024"
  institutions: ["Tel Aviv University", "NVIDIA"]
  notable_authors: ["Daniel Cohen-Or"]
  arxiv: "https://arxiv.org/abs/2408.00735v1"
---

## SDXL-Turbo의 소수 스텝 이미지 편집

TurboEdit은 SDXL-Turbo를 사용해 실제 이미지를 텍스트로 편집한다. 기존 [DDPM](/posts/ddpm/) 노이즈 역산(noise inversion)을 소수 스텝 모델에 그대로 적용하면 이미지에 아티팩트(artifact)가 생기고, 프롬프트를 바꿔도 원하는 변화가 약하게 나타난다. TurboEdit은 역방향 시점을 옮겨 역산 보정량과 스케줄 사이의 노이즈 스케일 차이를 줄이고, 편집 상태에서 프롬프트를 바꿨을 때 생기는 예측 차이를 증폭한다. 논문에서 NVIDIA A5000 한 장으로 측정한 3스텝 편집 시간은 역산과 생성을 합쳐 0.321초다. [TurboEdit 프로젝트 페이지](https://turboedit-paper.github.io/)

## DDPM의 단계별 잔차로 원본을 복원한다

확산 모델의 고속 샘플링에는 기존 디노이저(denoiser)를 그대로 쓰는 수치적 샘플러와 모델을 소수 스텝 생성에 맞춰 미세조정하는 증류(distillation)가 있다. 논문이 소개하는 증류 모델은 1~8스텝으로 이미지를 생성할 수 있다. 실제 이미지를 편집하려면 원본을 재현할 경로도 필요하다. 결정론적 [DDIM](/posts/ddim/) 역산은 원본을 복원할 초기 상태를 찾으며, 고정점 반복으로 역산을 개선하는 방식은 생성이 빨라도 역산에 수십 스텝을 쓸 수 있다. TurboEdit의 출발점인 [Edit-Friendly(EF) DDPM 역산](/posts/edit-friendly-ddpm-noise-space-inversion-and-man/)은 **각 역방향 전이에서 원본 경로로 돌아오는 데 필요한 보정량**을 계산한다.

$x_0$는 원본 상태, $x_t$는 시점 $t$에 노이즈를 더한 원본 상태, $\hat x_t$는 같은 시점의 편집 상태다. $c$와 $\hat c$는 각각 원본을 설명하는 프롬프트와 편집 목표 프롬프트다. $\alpha_t$와 $\sigma_t$는 스케줄에서 정해지는 스칼라이고, $\bar\alpha_t=\prod_{s=1}^{t}\alpha_s$는 누적곱이다. 표준 DDPM 생성에서 식 (1)은 역방향 평균에 표준 정규 노이즈 $z_t$를 스케일링해 더한다. $I$는 항등행렬이다.

$$
x_{t-1}=\mu_t(x_t,c)+\sigma_tz_t,\qquad
z_t\sim\mathcal N(0,I),\qquad t=T,\ldots,1.
$$

$\mu_t$는 네트워크의 노이즈 예측 $\epsilon_\theta(x_t,t,c)$를 이전 시점의 상태에 대한 역방향 평균으로 바꾼 결과다. 식 (2)에서 $\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}$는 모델이 예측한 노이즈를 현재 상태에서 얼마만큼 뺄지 정하고, $\frac{1}{\sqrt{\alpha_t}}$는 그 차이를 역방향 평균의 스케일로 바꾼다.

$$
\mu_t(x_t,c)=\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t,c)\right).
$$

EF는 식 (3)으로 각 $x_t$를 $x_0$에서 직접 만든다. $\sqrt{\bar\alpha_t}$는 원본 성분의 계수이고, $\sqrt{1-\bar\alpha_t}$는 노이즈의 스케일이다. 시점마다 $\tilde\epsilon_t\sim\mathcal N(0,I)$를 독립적으로 뽑는다.

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\tilde\epsilon_t,\qquad t=1,\ldots,T.
$$

식 (1)에서 왼쪽을 원본의 기준 상태 $x_{t-1}$로 고정하면 식 (4)의 역산 보정량 $\sigma_t z_t=x_{t-1}-\mu_t(x_t,c)$를 얻는다. 편집은 $\hat x_T=x_T$에서 시작한다. 역방향 평균은 편집 상태와 목표 프롬프트로 계산하고, 보정량은 원본에서 계산한 값을 재사용한다. 식 (5)의 갱신은 다음과 같다.

$$
\hat x_{t-1}=\mu_t(\hat x_t,\hat c)+x_{t-1}-\mu_t(x_t,c).
$$

$\hat x_t=x_t$이고 $\hat c=c$이면 두 평균 예측이 상쇄되어 $\hat x_{t-1}=x_{t-1}$이 된다. 프롬프트를 교체하면 원본 기준점에서 편집 예측과 원본 예측의 차이만큼 이동한다.

## 시간 이동과 마지막 보정량의 노름 제한

저자들은 소수 스텝 스케줄을 적용한 SDXL에서 역산 보정량 $x_{t-1}-\mu_t(x_t,c)$의 픽셀별 표준편차를 DDPM 생성 스케줄의 $\sigma_t$와 비교했다. 그림 2에서 두 값을 함께 비교할 수 있는 시점마다 역산 보정량의 표준편차가 더 컸다. 부록 B에서는 각 보정량의 스케일과 가장 가까운 스케줄 시점을 찾았다. 기본 EF의 오프셋은 대부분 100~300타임스텝에 있었고, 200만큼 이동한 뒤에는 0 근처에 더 집중됐다. 저자들은 소수 스텝 편집에서는 후속 전이가 이 통계 차이를 충분히 보정하기 어려워 아티팩트가 생긴다고 해석한다.

![역산 보정량과 DDPM 스케줄의 픽셀별 표준편차](/assets/img/posts/turboedit-text-based-image-editing-using-few-ste/figure2.png){: w="700" }
_그림 2. 표준 EF의 보정량(빨강), DDPM 스케줄(초록), 시간 이동을 적용한 보정량(파랑), 마지막 보정량에 노름 제한까지 적용한 결과(보라). 음영은 68% 신뢰구간이다._

식 (6)은 원본 기준 상태 $x_t$와 $x_{t-1}$을 기존 순방향 스케줄에서 구하고, 보정량을 계산하는 디노이저와 역방향 스케줄러에 더 큰 시간 인덱스 $t+\Delta$를 전달한다. 보정량은 $x_{t-1}-\mu_{t+\Delta}(x_t,c)$다. 식 (7)은 편집 쪽 평균 예측에도 같은 이동을 적용한다.

$$
\hat x_{t-1}=\mu_{t+\Delta}(\hat x_t,\hat c)+
\bigl(x_{t-1}-\mu_{t+\Delta}(x_t,c)\bigr).
$$

식 (7)에서는 상태와 프롬프트가 일치하면 두 평균 예측이 상쇄된다. 이 식에 더해 TurboEdit은 마지막 전이에서 역산 보정량의 노름을 제한한다. 소수 스텝에서는 마지막 보정량에도 원본 디테일이 남아 있으므로, 보정량의 크기에 상한을 두어 디테일을 유지하면서 과도한 보정으로 인한 아티팩트를 줄인다.

## 편집 궤적에서 프롬프트 차이만 증폭한다

시간 이동을 적용한 뒤에도 프롬프트 교체만으로는 편집이 약할 수 있다. 식 (5)를 정리한 식 (8)은 편집 상태와 원본 상태의 예측 차이를 원본의 다음 상태에 더한다. 식 (9)는 여기에 $\mu_t(\hat x_t,c)$를 더하고 빼서 어떤 입력이 달라졌는지에 따라 두 항으로 나눈다.

$$
\begin{aligned}
P_t &= \mu_t(\hat x_t,\hat c)-\mu_t(\hat x_t,c),\\
D_t(c) &= \mu_t(\hat x_t,c)-\mu_t(x_t,c),\\
\hat x_{t-1} &= x_{t-1}+P_t+D_t(c).
\end{aligned}
$$

$P_t$는 편집 상태 $\hat x_t$를 고정하고 프롬프트만 바꾼 차이(cross-prompt)다. $D_t(c)$는 원본 프롬프트 $c$를 고정하고 원본 상태에서 편집 상태로 바꾼 차이(cross-trajectory)다. 그림 3에서 $D_t(c)$의 가중치를 높이면 과포화와 아티팩트가 나타난다. 식 (10)의 의사 가이던스(pseudo-guidance)는 궤적 간 차이의 계수를 1로 두고 프롬프트 간 차이에만 $w$를 곱해 $\hat x_{t-1}=x_{t-1}+D_t(c)+wP_t$로 갱신한다. $w=1$이면 식 (9)와 같다.

![프롬프트 간 차이와 궤적 간 차이의 가중치를 바꾼 결과](/assets/img/posts/turboedit-text-based-image-editing-using-few-ste/figure3.jpg){: w="700" }
_그림 3. 고양이와 토끼를 다각형 일러스트로 편집한 결과. 열은 프롬프트 항의 가중치 $w_p$, 행은 궤적 항의 가중치 $w_t$를 바꾼다._

### 역산과 생성 양쪽에 CFG를 적용했을 때

빈 프롬프트를 $\phi$, 분류기 없는 가이던스(classifier-free guidance, CFG)의 가중치를 $\lambda_s$라고 하자. 부록 A의 식 (13)은 고정된 상태와 시점에서 CFG 평균 예측을 빈 프롬프트 예측에 조건부 예측과의 차이를 가중해 더하는 형태로 쓴다. 같은 가중치의 CFG를 역산과 생성에 적용한 식 (14)에 이를 대입하고, $D_t(\phi)=\mu_t(\hat x_t,\phi)-\mu_t(x_t,\phi)$로 두면 다음과 같이 정리된다.

$$
\hat x_{t-1}
=x_{t-1}+D_t(c)+\lambda_s P_t
+(\lambda_s-1)\bigl(D_t(c)-D_t(\phi)\bigr).
$$

$D_t(c)$와 $D_t(\phi)$가 같으면 마지막 항이 0이 되어 $w=\lambda_s$인 의사 가이던스와 일치한다. 식 (11)처럼 두 벡터가 근사적으로 같을 때 남는 오차는 두 벡터의 차이와 $\lambda_s-1$에 함께 의존한다. CFG를 한쪽에만 적용하면 궤적 간 차이의 가중치도 커질 수 있다.

저자들이 SDXL-Turbo에서 측정한 $D_t(c)$와 $D_t(\phi)$의 평균 코사인 유사도는 0.93이었다. 각 벡터와 $P_t$ 사이의 코사인 유사도를 평균한 값은 −0.04였다. 부록 A에서는 3·4스텝 설정에서 식 (11)의 관계가 자주 성립했다고 보고한다. 코사인 유사도는 방향의 일치를 측정하며, 위 식의 근사 오차에는 벡터의 크기 차이도 영향을 준다. 양쪽에 CFG를 적용할 때는 원본 상태와 편집 상태에서 각각 조건부·무조건부 예측을 계산해 스텝마다 평가할 입력이 4개다. 의사 가이던스는 편집 상태에서 원본·목표 프롬프트로 두 개, 원본 상태에서 원본 프롬프트로 한 개를 평가한다.

## 원본 예측과 편집 예측을 한 배치에서 계산한다

식 (3)의 원본 기준 상태는 $x_0$에서 바로 계산할 수 있다. 따라서 원본에 대한 사전 디노이징 패스 없이, 매 스텝의 원본 예측을 편집 상태에 대한 두 예측과 같은 배치에서 계산할 수 있다. 논문의 SDXL-Turbo 기본 설정은 4스텝, 시작 시점 $t=599$, 이동량 $\Delta=200$, 의사 가이던스 가중치 $w=1.5$, 마지막 역산 보정량의 최대 노름 15.5다.

식 (7)의 갱신에는 목표 프롬프트 예측이 이미 들어 있으므로, 프롬프트 간 차이를 $(w-1)$만큼 더하면 식 (10)의 가중치 $w$가 된다. 아래 의사코드에서 `reverse_schedule`은 현재 시점과 다음 시점, 마지막 전이 여부를 순서대로 제공한다. `reverse_means`는 세 입력을 한 배치로 평가하고 이동된 시점을 디노이저와 역방향 스케줄러에 함께 전달한다.

```text
reference = forward_noise(original, first_t)
edited = reference

for t, next_t, is_final in reverse_schedule:
    next_reference = original if is_final else forward_noise(original, next_t)

    target_mean, source_edit_mean, source_reference_mean = reverse_means(
        t + delta,
        [(edited, target_prompt), (edited, source_prompt), (reference, source_prompt)]
    )

    correction = next_reference - source_reference_mean
    if is_final:
        correction = clip_norm(correction, 15.5)

    edited = target_mean + correction + (w - 1) * (target_mean - source_edit_mean)
    reference = next_reference
```

`forward_noise`는 각 시점의 기준 상태를 만들 때 식 (3)의 독립 노이즈를 한 번 뽑는다. 직전 반복에서 계산한 `next_reference`를 다음 반복의 `reference`로 넘겨 같은 시점의 원본 상태를 재사용한다. 마지막에 노름을 제한하는 `correction`은 원본 기준 상태와 원본 평균 예측의 차이다.

## 순차 DDS가 Edit-Friendly와 같은 갱신을 만드는 조건

델타 디노이징 점수(Delta Denoising Score, DDS)는 노이즈를 더한 편집 상태와 원본 상태에서 모델의 노이즈 예측 차이를 구한 뒤, 이를 노이즈가 없는 편집 상태의 최적화 기울기로 사용한다. 부록 C에서는 시점을 역방향 스케줄의 순서대로 선택하고 학습률을 식 (23)의 $\gamma_t=b_t/c_t$로 정한다. 이 전개에서 원본과 편집 상태는 같은 시점의 노이즈 표본을 공유한다.

부록의 표기에 따라 $a_t=1/\sqrt{\alpha_t}$, $b_t=(1-\alpha_t)/\sqrt{1-\bar\alpha_t}$, $c_t=\sqrt{\bar\alpha_t}$, $d_t=\sqrt{1-\bar\alpha_t}$로 둔다. $c_t$와 $d_t$는 순방향 노이즈화에서 각각 원본 성분과 노이즈에 곱하는 계수다. 시점 $t$의 노이즈 없는 DDS 편집 상태를 $y_t$라고 하면, 식 (20)을 두 상태에 적용할 때 공통 노이즈가 상쇄되어 $\hat x_t-x_t=c_t(y_t-x_0)$가 된다. $E_t$를 식 (21)의 편집 쪽과 원본 쪽 노이즈 예측 차이라고 하면, 식 (19)의 역방향 평균 차이는 다음과 같이 정리된다.

$$
\frac{\mu_t(\hat x_t,\hat c)-\mu_t(x_t,c)}{a_tc_t}
= y_t-x_0-\frac{b_t}{c_t}E_t.
$$

식 (22)에 시간별 학습률을 넣으면 $y_{t-1}=y_t-\frac{b_t}{c_t}E_t$다. 이를 위 등식으로 바꿔 쓰고, 시점 $t-1$의 원본 기준 상태를 만드는 데 쓰인 $\tilde\epsilon_{t-1}$로 다시 노이즈화하면 다음과 같다.

$$
\begin{aligned}
\hat x_{t-1}
&=c_{t-1}y_{t-1}+d_{t-1}\tilde\epsilon_{t-1}\\
&=x_{t-1}+\frac{c_{t-1}}{a_tc_t}
\bigl(\mu_t(\hat x_t,\hat c)-\mu_t(x_t,c)\bigr)\\
&=x_{t-1}+\mu_t(\hat x_t,\hat c)-\mu_t(x_t,c).
\end{aligned}
$$

둘째 줄의 $x_{t-1}$은 $c_{t-1}x_0+d_{t-1}\tilde\epsilon_{t-1}$이다. 마지막 줄에서는 식 (25)의 관계 $a_tc_t=\sqrt{\bar\alpha_t/\alpha_t}=c_{t-1}$에 따라 평균 차이의 계수가 1이 된다. 이렇게 얻은 갱신은 식 (5)의 기본 EF 전이와 같다.

![같은 스텝 수와 가이던스로 실행한 DDS와 Edit-Friendly의 결과](/assets/img/posts/turboedit-text-based-image-editing-using-few-ste/figure13.jpg){: w="700" }
_그림 13. DDS에 순차 시점과 식 (23)의 학습률을 적용한 예. 저자들은 같은 스텝 수와 가이던스에서 EF와 시각적으로 동일한 결과를 보고한다._

## 세 스텝과 네 스텝에서 달라지는 편집 품질과 시간

저자들은 4스텝으로 물체의 속성을 바꾸거나, 스타일을 변환하거나, 물체를 교체한 예를 제시한다.

![네 스텝으로 편집한 물체 속성, 스타일, 물체 교체 예시](/assets/img/posts/turboedit-text-based-image-editing-using-few-ste/figure4.jpg){: w="800" }
_그림 4. 왼쪽 열은 각 행의 원본이고, 오른쪽 여섯 열은 목표 프롬프트별 TurboEdit 4스텝 결과다._

표 1의 CLIP-T는 편집 결과와 목표 텍스트의 CLIP 유사도, CLIP-I는 편집 전후 이미지의 CLIP 유사도다. CLIP-Dir는 편집 전후 이미지 임베딩의 변화와 원본에서 목표로 바뀐 프롬프트 임베딩의 변화 사이의 코사인 유사도다. LPIPS는 편집 전후 이미지의 지각적 거리를 측정한다. 편집 시간은 NVIDIA A5000 한 장에서 측정했으며 역산과 생성을 모두 포함한다.

| 방법 | CLIP-T ↑ | CLIP-I ↑ | CLIP-Dir ↑ | LPIPS ↓ | 시간(초) ↓ |
|---|---:|---:|---:|---:|---:|
| EF (100스텝) | 0.276 | 0.760 | 0.173 | 0.102 | 29.4 |
| EF + P2P (100스텝) | 0.266 | **0.801** | 0.159 | **0.090** | 43.2 |
| Plug & Play | 0.281 | 0.746 | 0.197 | 0.116 | 202 |
| Null-text + P2P | 0.263 | 0.779 | 0.194 | 0.091 | 150 |
| ReNoise (0.75) | 0.271 | 0.759 | 0.182 | 0.110 | 1.75 |
| ReNoise (1.0) | 0.275 | 0.727 | 0.187 | 0.123 | 2.30 |
| TurboEdit (4스텝) | 0.291 | 0.745 | **0.216** | 0.118 | 0.412 |
| TurboEdit (3스텝) | 0.291 | 0.748 | 0.211 | 0.118 | 0.321 |
| EF (4스텝) | 0.269 | 0.756 | 0.120 | 0.105 | 0.576 |
| EF (3스텝) | 0.266 | 0.737 | 0.114 | 0.115 | 0.429 |
| SDEdit (0.75) | **0.301** | 0.671 | 0.193 | 0.191 | **0.065** |
| SDEdit (0.5) | 0.281 | 0.751 | 0.163 | 0.149 | 0.098 |

4스텝 TurboEdit은 CLIP-Dir가 가장 높다. 3스텝에서는 편집 시간이 짧아지고, 표에 표시된 정밀도에서 CLIP-T와 LPIPS는 같으며 CLIP-Dir는 소폭 낮다. SDEdit (0.75)은 편집 시간이 가장 짧고 목표 텍스트 유사도가 가장 높으며, CLIP-I는 가장 낮고 LPIPS는 가장 높다. 두 원본 보존 지표에서는 100스텝 EF + P2P가 가장 좋은 값을 기록했다. ReNoise는 약 4스텝으로 생성하지만 역산에는 약 40스텝을 사용한다. 생성 스텝 수가 비슷해도 표의 전체 편집 시간은 ReNoise 쪽이 길다.

사용자 평가에서는 원본 이미지, 목표 프롬프트, 두 방법의 편집 결과를 보여주고 원본 내용을 보존하면서 프롬프트에 더 잘 맞는 결과를 고르게 했다. 기준선 5개를 TurboEdit과 각각 비교해 25명에게서 응답 202건을 수집했다. TurboEdit은 SDEdit (0.5)와 ReNoise (1.0)를 상대했을 때 더 자주 선택됐고, Plug & Play와의 직접 비교에서는 Plug & Play가 더 자주 선택됐다.

![TurboEdit과 다섯 기준선의 쌍대 선호도 비교](/assets/img/posts/turboedit-text-based-image-editing-using-few-ste/figure8.png){: w="700" }
_그림 8. 파란색은 TurboEdit을, 빨간색은 각 기준선을 선택한 비율이다. 오차 막대는 68% 신뢰구간이다._

## 마지막 스텝만 이동하면 앞선 전이의 아티팩트가 남는다

표 2는 시간 이동, 마지막 스텝의 노름 클리핑, 의사 가이던스를 각각 제거한 설정과 두 가지 대안, 기본 EF를 비교한다.

| 4스텝 설정 | CLIP-T ↑ | CLIP-I ↑ | CLIP-Dir ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| TurboEdit | 0.291 | 0.745 | **0.216** | 0.118 |
| 시간 이동 제거 | 0.291 | 0.736 | 0.183 | 0.124 |
| 마지막 노름 클리핑 제거 | 0.289 | 0.741 | 0.197 | 0.116 |
| 마지막 스텝만 이동 | **0.296** | 0.728 | 0.189 | 0.128 |
| 보정량의 표준편차를 직접 재정규화 | 0.282 | 0.701 | 0.192 | 0.155 |
| 의사 가이던스 제거 | 0.274 | **0.795** | 0.181 | **0.096** |
| 기본 EF | 0.269 | 0.756 | 0.120 | 0.105 |

시간 이동을 빼면 CLIP-T는 유지되지만 CLIP-I와 CLIP-Dir가 낮아지고, 시각 비교에서도 아티팩트가 늘어난다. 마지막 스텝만 이동한 설정의 CLIP-T는 표에서 가장 높다. 부록 B의 단계별 비교에서는 마지막 전이에서 아티팩트 일부가 줄었지만 앞선 전이에서 생긴 손상이 남았고 배경 물체의 보존도 떨어졌다. 마지막 노름 클리핑을 빼면 LPIPS는 소폭 낮아지는 동시에 CLIP-Dir가 하락하고, 시각 예시에는 아티팩트가 늘어난다. 보정량의 표준편차를 직접 맞춘 예에서는 세부 무늬가 과도하게 평활화됐다. 의사 가이던스를 제거한 설정은 CLIP-I와 LPIPS가 개선되는 동시에 CLIP-T와 CLIP-Dir가 낮아졌다.

![시간 이동, 노름 클리핑, 의사 가이던스를 바꿨을 때의 편집 결과](/assets/img/posts/turboedit-text-based-image-editing-using-few-ste/figure7.jpg){: w="700" }
_그림 7. 자동차를 오래된 차로 바꾸는 요청에 TurboEdit의 구성요소를 제거하거나 보정 방식을 바꿔 적용한 결과._

## 배경으로 번지는 속성과 바꾸기 어려운 자세

저자들은 기하 구조를 크게 바꾸거나 장면에 새 물체를 추가하는 요청에서 어려움을 보고한다. 그림 9에서는 조각상에 팔짱을 끼게 하거나 말에 모자를 씌우라는 지시가 제대로 반영되지 않았다. 자동차를 붉게 바꾸라는 지시에서는 뒤쪽 벽돌 벽까지 붉어지는 속성 누출(attribute leakage)이 나타났다. 논문은 실사와 회화 사이의 스타일 변환도 어려울 수 있다고 밝힌다.

![자동차 색상 변경의 속성 누출과 물체 추가·자세 변경의 어려움](/assets/img/posts/turboedit-text-based-image-editing-using-few-ste/figure9.jpg){: w="700" }
_그림 9. 자동차 색상 변경, 모자 추가, 팔 자세 변경 요청의 입력과 편집 결과._
