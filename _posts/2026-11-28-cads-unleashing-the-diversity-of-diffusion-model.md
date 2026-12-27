---
title: "CADS: UNLEASHING THE DIVERSITY OF DIFFUSION MODELS THROUGH CONDITION-ANNEALED SAMPLING"
seo_title: "CADS 논문 리뷰: 조건에 잡음을 섞어 생성 다양성 높이기"
date: 2026-11-28 19:13:29 +0900
permalink: /posts/cads-unleashing-the-diversity-of-diffusion-model/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, classifier-free-guidance, sampling, image-generation]
description: "CADS는 역확산 초기에 조건 입력을 가우시안 잡음으로 교란하고 후반에 원래 조건을 복원한다. 잡음 스케줄과 CFG의 두 분기를 살펴보고, 실험에서 다양성·품질·조건 정합성이 어떻게 달라졌는지 비교한다."
related: [cfg, ddpm, dit, ddim]
paper:
  authors: "Seyedmorteza Sadat, Jakob Buhmann, Derek Bradley, Otmar Hilliges, Romann M. Weber"
  venue: "ICLR 2024"
  presentation: "Spotlight"
  institutions: ["ETH Zurich", "Disney Research Studios"]
---

## 높은 CFG와 작은 데이터셋에서 반복되는 출력

같은 클래스를 조건으로 주고 초기 시드를 바꿔도 이미지 구도가 반복될 수 있다. CADS(Condition-Annealed Diffusion Sampler)는 학습된 확산 모델의 역확산 초기에 조건 입력을 가우시안 잡음으로 교란하고 후반에는 원래 조건을 복원한다. 초반에 생성 경로가 갈라질 여지를 만들고, 후반에 입력 조건의 영향을 되살리는 방식이다.

[분류기 없는 가이던스](/posts/cfg/) (classifier-free guidance, CFG)는 조건부 예측과 무조건부 예측의 차이에 가중치를 곱해 모델 예측을 조절한다. $z_t$는 시간 $t\in[0,1]$의 잡음 섞인 상태, $y$는 모델에 전달하는 조건, $y_{\mathrm{null}}$은 무조건부 분기에 전달하는 빈 조건이다. 부록 A의 식 (10)은 디노이저(denoiser) $D_\theta$의 두 예측을 다음과 같이 결합한다.

$$
\hat D_\theta(z_t,t,y)
=
D_\theta(z_t,t,y_{\mathrm{null}})
+
w_{\mathrm{CFG}}
\bigl[D_\theta(z_t,t,y)-D_\theta(z_t,t,y_{\mathrm{null}})\bigr].
\tag{10}
$$

$w_{\mathrm{CFG}}=0$이면 무조건부 예측, $w_{\mathrm{CFG}}=1$이면 조건부 예측을 얻는다. $w_{\mathrm{CFG}}>1$이면 두 예측의 차이에 $w_{\mathrm{CFG}}-1$을 곱한 만큼 조건부 예측 너머로 외삽한다. 높은 가이던스를 쓴 [DDPM](/posts/ddpm/)의 ImageNet 예제에서는 같은 클래스 안에서 구도가 반복됐다. 낮은 가이던스를 쓴 부록의 예제에서는 이미지에 아티팩트가 나타났다. 저자들은 높은 가이던스에서 조건부 분포가 뾰족해져 여러 시드에서 시작한 샘플이 일부 강한 모드에 모인다는 가설을 제시한다.

![높은 가이던스에서 DDPM과 CADS로 생성한 ImageNet 클래스별 표본](/assets/img/posts/cads-unleashing-the-diversity-of-diffusion-model/figure1.jpg){: w="700" }
_그림 1. DDPM의 코뿔새와 골든 리트리버 표본은 얼굴의 근접 구도가 반복된다. CADS 표본에는 전신과 서로 다른 배경도 나타난다._

낮은 가이던스에서도 출력이 닮을 수 있다. 포즈로 이미지를 생성하는 과제에서 약 1만 장 규모의 DeepFashion으로 학습한 모델은 같은 포즈에 유사한 이미지를 생성했다. 약 4만 장 규모의 SHHQ로 학습한 모델에서도 유사성이 일부 남았다. 이 논문에서 다양성은 **조건을 고정하고 초기 난수를 바꿨을 때 출력이 얼마나 달라지는가**를 뜻한다.

![같은 포즈에 대한 DeepFashion 모델, SHHQ 모델, DeepFashion 모델에 CADS를 적용한 결과](/assets/img/posts/cads-unleashing-the-diversity-of-diffusion-model/figure2.jpg){: w="800" }
_그림 2. 같은 포즈에서 DeepFashion 모델에 CADS를 적용하자 상의 색뿐 아니라 바지와 의상의 형태도 다양해졌다._

조건 입력에 잡음을 더하는 선행 사례인 캐스케이드 확산(cascaded diffusion)은 잡음이 섞인 입력으로 모델을 학습하고 추론 시작 시 한 번 잡음을 적용한다. CADS는 학습된 가중치를 사용하면서 역확산 스텝마다 조건을 다시 계산한다.

## 역확산 끝에서 원래 조건을 되찾는 스케줄

깨끗한 조건 $y$와 같은 형태의 표준 가우시안 잡음 $n\sim\mathcal N(0,I)$를 섞어 시간별 입력 $\hat y$를 만든다. $s$는 초기 잡음 스케일이고, $\gamma(t)$는 원래 조건과 잡음에 곱할 계수를 결정한다.

$$
\hat y
=
\sqrt{\gamma(t)}\,y
+
s\sqrt{1-\gamma(t)}\,n.
\tag{1}
$$

두 임계값이 $0\le\tau_1<\tau_2\le1$일 때 논문의 구간별 선형 스케줄은 다음과 같다.

$$
\gamma(t)=
\begin{cases}
1, & t\le\tau_1,\\[3pt]
\dfrac{\tau_2-t}{\tau_2-\tau_1}, & \tau_1<t<\tau_2,\\[6pt]
0, & t\ge\tau_2.
\end{cases}
\tag{2}
$$

역확산은 $t=1$에서 $t=0$으로 진행한다. 초반의 $t\ge\tau_2$에서는 $\gamma(t)=0$이므로 $\hat y=sn$이다. 시간이 $\tau_2$ 아래로 내려가면 원래 조건의 계수는 커지고 잡음의 계수는 작아진다. $t\le\tau_1$에서는 $\gamma(t)=1$이 되어 $\hat y=y$로 돌아온다. 부록의 표 9는 두 임계값이 같은 설정도 사용한다. 그림 15의 의사코드는 $t\le\tau_1$을 먼저 검사하므로 이 경우 경계에서 $\gamma=1$이고, 그보다 큰 $t$에서는 $\gamma=0$이다. 두 분기가 모든 $t$를 처리하므로 선형 보간에 도달하지 않는다.

원래 조건의 원소에서 계산한 스칼라 평균과 표준편차를 각각 $\mu_{\mathrm{in}}$, $\sigma_{\mathrm{in}}$이라고 하자. 재스케일링을 사용하면 잡음 조건을 표준화한 뒤 이 두 통계를 적용하고, 교란 직후의 입력과 가중합한다.

$$
\hat y_{\mathrm{rescaled}}
=
\frac{\hat y-\operatorname{mean}(\hat y)}
     {\operatorname{std}(\hat y)}
\,\sigma_{\mathrm{in}}+\mu_{\mathrm{in}}.
\tag{3}
$$

$$
\hat y_{\mathrm{final}}
=
\psi\,\hat y_{\mathrm{rescaled}}+(1-\psi)\,\hat y,
\qquad 0\le\psi\le1.
\tag{4}
$$

$\psi=0$이면 잡음 조건을 그대로 쓰고, $\psi=1$이면 원래 평균과 표준편차로 재스케일링한 조건을 쓴다. 저자들은 큰 $s$에서 재스케일링이 샘플링을 안정화하는 데 도움이 되며, $\psi$를 높이면 출력 다양성이 줄 수 있다고 보고한다.

## 조건 분기와 빈 조건 분기의 잡음 처리

알고리즘 1은 잡음을 섞는 스텝마다 원래의 $y$와 $y_{\mathrm{null}}$에서 출발해 각 분기에 별도의 새 잡음을 뽑는다. 재스케일링에 쓰는 평균과 표준편차도 각 분기의 원래 입력에서 따로 구한다. 매번 원래 입력에서 조건을 계산하므로 교란이 다음 스텝의 조건 입력에 누적되지 않는다. 아래 의사코드는 현재 상태를 `z`, 샘플러 스텝을 `step`, 스케줄용 정규화 시간을 `t`로 구분한다.

```text
z ← 초기 가우시안 표본

for step in 기본 샘플러의 역확산 스텝:
    t ← 현재 스텝에 대응하는 [0, 1] 시간
    gamma ← 스케줄 값
    condition, null_condition ← y, y_null

    if gamma < 1:
        condition ← y에 새 잡음을 뽑아 식 (1) 적용
        null_condition ← y_null에 별도의 새 잡음을 뽑아 식 (1) 적용
        if 재스케일링 사용 and psi > 0:
            두 입력에 각각 원래 입력의 통계로 식 (3)과 (4) 적용

    d_cond ← 디노이저(z, step, condition)
    d_null ← 디노이저(z, step, null_condition)
    guided ← d_null + w_CFG * (d_cond - d_null)
    z ← 기본 샘플러의 역확산 갱신(z, step, guided)

return z
```

의사코드에서 $\gamma=1$인 스텝은 원래 입력을 바로 전달하고, $\psi=0$일 때는 항등인 재스케일링·혼합을 건너뛴다. 재스케일링하는 분기에서는 식 (3)의 분모인 $\operatorname{std}(\hat y)$가 양수여야 한다. 두 분기의 디노이저 예측과 역확산 갱신은 기존 CFG와 같은 구조를 쓴다. CADS가 추가하는 작업은 조건 잡음 생성과 가중합, 재스케일링을 켰을 때의 통계 계산과 정규화다.

잡음을 주입하는 위치는 모델이 조건을 받는 방식에 맞춘다. 실험에서는 DiT-XL/2의 클래스 임베딩, ID3PM의 얼굴 정체성 임베딩, Stable Diffusion의 텍스트 임베딩을 교란했다. 포즈 모델에서는 입력 2차원 포즈 이미지에 직접 잡음을 섞었다.

## 초반에 약해지는 조건 우도 항

스코어(score)는 잡음이 섞인 상태 $z_t$에 대한 로그 밀도의 기울기다. 부록 C의 식 (14)는 조건부 스코어를 무조건부 스코어와 조건 우도 항으로 나눈다.

$$
\nabla_{z_t}\log p_t(z_t\mid y)
=
\nabla_{z_t}\log p_t(z_t)
+
\nabla_{z_t}\log p_t(y\mid z_t).
\tag{14}
$$

베이즈 규칙에서 분모에 들어가는 조건의 주변 밀도는 $z_t$에 의존하지 않으므로 미분에서 사라진다. 재스케일링 전 입력에 이 분해를 적용하면 $s>0$이고 $\gamma(t)=0$일 때 $\hat y=sn$이다. 현재 상태와 독립인 새 잡음을 사용하므로 $p_t(\hat y\mid z_t)$가 $z_t$에 의존하지 않아 조건 우도 항의 기울기가 0이 된다. 저자들은 이 관계를 바탕으로 초반에 조건의 영향이 약해지고 후반에 원래 조건의 비중이 커진다고 설명한다. 실제 샘플링에서는 두 분기에 별도 잡음을 쓰므로 같은 스텝의 디노이저 예측이 서로 달라질 수 있다. 재스케일링을 섞으면 $\gamma=0$인 입력에도 원래 조건의 평균과 표준편차가 관여한다.

부록 B는 작은 가산 교란 $\sigma_c n$이 디노이저의 예측에 어떻게 전달되는지 살핀다. 조건 $y$에 대한 야코비안(Jacobian)을 $J_y$라 두고 1차 테일러 전개를 하면, 고정된 상태와 조건에서 예측 변화는 $\sigma_c J_y n$으로 근사된다. 표준 가우시안 잡음의 공분산이 $I$이므로 이 예측 변화의 공분산은 $\sigma_c^2 J_yJ_y^\top$이다. 입력 잡음이 등방적이어도 예측에 나타나는 잡음은 방향에 따라 세기가 다를 수 있다. 저자들은 이런 잡음이 오일러 방식의 역확산 갱신에 전달되는 과정을 랑주뱅 동역학(Langevin dynamics)에 비유한다.

부록 C는 조건이 깨끗한 데이터 $x$의 선형 변환 $y=Tx$이고, $z_t$가 주어졌을 때 $x$의 분포를 고정 공분산의 가우시안으로 근사하는 경우를 분석한다. 원래 조건의 공분산을 $C_t$라고 두면 독립인 가우시안 잡음 $\sigma_c n$을 더한 조건의 공분산은 $C_t+\sigma_c^2 I$이다. $\sigma_c>0$일 때 $C_t$의 고유값이 $\ell$인 방향에서 역공분산의 가중치는 $1/(\ell+\sigma_c^2)$가 된다. 작은 고유값 방향에서 잔차가 크게 증폭되는 효과를 줄이는 방식이다. 조건 우도 항의 기울기에는 관측과 평균의 차이, 평균이 $z_t$에 따라 변하는 정도도 들어간다.

2차원 가우시안 혼합 실험에서는 25개 성분 중 하나의 ID를 조건으로 줬다. 높은 가이던스의 DDPM 샘플은 각 성분의 중심 근처에 집중됐고, CADS 샘플은 각 성분 안에서 더 넓게 퍼졌다.

![실제 2차원 가우시안 혼합 표본과 DDPM 및 CADS 표본 분포](/assets/img/posts/cads-unleashing-the-diversity-of-diffusion-model/figure8.png){: w="800" }
_그림 8. 실제 분포의 점군과 DDPM 및 CADS가 생성한 점군을 같은 축에서 비교한다._

## 같은 초기 시드로 비교한 클래스·포즈·얼굴·텍스트 생성

표 1은 DDPM을 기본 샘플러로 사용하고 CADS 적용 전후에 같은 초기화 시드를 사용한 비교다. ImageNet의 [DiT-XL/2](/posts/dit/), 얼굴 정체성 조건의 ID3PM, 텍스트 조건의 Stable Diffusion은 사전 학습 모델을 썼다. DeepFashion과 SHHQ 포즈 모델은 각 데이터셋에서 VQGAN 오토인코더를 학습한 뒤, 그 잠재 공간에서 속도 예측(velocity prediction) 방식으로 확산 모델을 학습했다. FID는 설정별로 100스텝에서 생성한 1만 장을 사용해 계산했다. Stable Diffusion은 COCO 검증 세트에서 캡션 1,000개를 무작위로 고르고 각 캡션에서 10장씩 생성했다.

FID(Fréchet Inception Distance)는 품질과 다양성을 함께 반영하며, Recall은 생성 표본이 실제 데이터 분포를 얼마나 포괄하는지 보여준다. 같은 조건에서 생성한 출력끼리는 SSCD 특징의 코사인 유사도 행렬을 구해 비교했다. 평균 유사도 점수(Mean Similarity Score, MSS)는 이 행렬의 평균을 사용하고, Vendi Score는 행렬의 폰 노이만 엔트로피에 기반해 다양성을 집계한다. 각 셀의 값은 **DDPM → CADS** 순서다.

| 평가 설정 ($w_{\mathrm{CFG}}$) | FID ↓ | Precision ↑ | Recall ↑ | MSS ↓ | Vendi Score ↑ |
|---|---:|---:|---:|---:|---:|
| DeepFashion (4) | 16.36 → 7.73 | 0.90 → 0.77 | 0.02 → 0.48 | 0.80 → 0.30 | 1.04 → 2.31 |
| SHHQ (4) | 17.93 → 10.37 | 0.74 → 0.65 | 0.17 → 0.43 | 0.61 → 0.44 | 1.22 → 1.65 |
| ImageNet 256×256 (5) | 20.83 → 9.47 | 0.92 → 0.82 | 0.32 → 0.62 | 0.19 → 0.08 | 5.07 → 7.98 |
| ImageNet 512×512 (5) | 23.10 → 9.81 | 0.82 → 0.82 | 0.28 → 0.52 | 0.20 → 0.09 | 4.88 → 7.75 |
| ID3PM (4) | 16.33 → 11.86 | 0.65 → 0.67 | 0.26 → 0.31 | 0.44 → 0.34 | 1.71 → 2.44 |
| Stable Diffusion (9) | 49.48 → 44.16 | 0.67 → 0.63 | 0.25 → 0.37 | 0.21 → 0.15 | 4.80 → 6.41 |

여섯 설정 모두에서 FID와 MSS가 낮아졌고 Recall과 Vendi Score는 높아졌다. DeepFashion은 가장 큰 Recall 상승과 가장 큰 Precision 하락을 함께 보였다. 부록 F에서는 DDPM이 실제 ImageNet 학습·평가 표본보다 Inception Score(IS)와 Precision이 높았고, FID와 Recall은 더 나빴다. 비슷한 표본이 반복되는 경우에는 높은 IS와 Precision을 분포의 포괄 범위와 함께 해석해야 한다.

표 5에서 ImageNet의 클래스 Top-1 정확도는 0.98에서 0.96으로 내려갔다. 평균 관절 포즈 오차(mean-per-joint pose error, MPJPE)와 텍스트 정합성의 CLIP 점수는 표에 제시된 자릿수에서 각각 0.02와 0.31로 같았다. 그림 4는 Stable Diffusion v2.1에서 같은 프롬프트에 유사한 이미지가 반복되는 사례를 비교한다.

![동일한 텍스트 프롬프트에 대한 Stable Diffusion v2.1의 DDPM과 CADS 결과](/assets/img/posts/cads-unleashing-the-diversity-of-diffusion-model/figure4.jpg){: w="800" }
_그림 4. 달의 우주인과 회색조 호랑이 프롬프트에서 CADS 표본은 피사체 크기와 시점이 더 다양하다._

## ImageNet 해상도마다 달랐던 최저 FID의 가이던스

저자들은 CADS의 ImageNet 벤치마크를 250스텝과 생성 이미지 5만 장으로 평가했다. 표 2의 DiT-XL/2 비교에서 CADS의 최저 FID는 256×256에서 $w_{\mathrm{CFG}}=2$, 512×512에서 $w_{\mathrm{CFG}}=2.5$로 샘플링했을 때 나왔다.

| 해상도 | 샘플링 설정 | $w_{\mathrm{CFG}}$ | FID ↓ | IS ↑ | Precision ↑ | Recall ↑ |
|---|---|---:|---:|---:|---:|---:|
| 256×256 | DiT-XL/2-G | 1.5 | 2.27 | 278.24 | 0.83 | 0.57 |
| 256×256 | DiT-XL/2 + CADS | 2 | **1.70** | 268.77 | 0.77 | 0.64 |
| 256×256 | DiT-XL/2 + CADS | 2.25 | 1.81 | 288.10 | 0.78 | 0.64 |
| 256×256 | DiT-XL/2 + CADS | 2.5 | 1.93 | 297.96 | 0.78 | 0.63 |
| 512×512 | DiT-XL/2-G | 1.5 | 3.04 | 240.82 | 0.84 | 0.54 |
| 512×512 | DiT-XL/2 + CADS | 2 | 2.53 | 219.08 | 0.80 | 0.61 |
| 512×512 | DiT-XL/2 + CADS | 2.25 | 2.32 | 233.03 | 0.80 | 0.60 |
| 512×512 | DiT-XL/2 + CADS | 2.5 | **2.31** | 239.56 | 0.80 | 0.61 |

두 최저값은 논문이 비교한 당시 결과 중 각 해상도에서 가장 낮았다. 같은 표에서 256×256의 MDT-G는 1.79, 512×512의 StyleGAN-XL은 2.41이었다. 최저 FID 행의 $(\tau_1,\tau_2,s,\psi)$는 각각 $(0.525,0.9,0.06,1)$과 $(0.575,1.0,0.07,1)$이다. 256×256에서 CADS의 가이던스를 $2$에서 $2.5$로 높인 설정은 IS가 더 높았고 FID는 더 나빴다.

별도의 256×256 가이던스 스윕에서는 강한 가이던스 구간에서 DDPM의 FID와 Recall이 CADS보다 더 크게 악화됐다. 이 비교에서는 높은 $w_{\mathrm{CFG}}$에 맞춰 $\tau_1$을 낮추고 $s$를 키워 잡음이 남는 구간과 잡음 세기를 조정했다.

![가이던스 강도에 따른 DDPM과 CADS의 FID, IS, Precision, Recall](/assets/img/posts/cads-unleashing-the-diversity-of-diffusion-model/figure5.png){: w="800" }
_그림 5. 가이던스 강도에 따른 네 지표의 변화. CADS는 가이던스 값에 맞춰 잡음 설정을 조정했다._

## Dynamic CFG를 CADS와 결합할 때 달라지는 FID

Dynamic CFG는 원래 조건과 빈 조건을 사용하고 식 (10)의 가이던스 가중치를 $\hat w_{\mathrm{CFG}}=\gamma(t)w_{\mathrm{CFG}}$로 바꾼다. 알고리즘 2에서 $\gamma=0$이면 무조건부 예측만 남고, $\gamma=1$이면 설정한 가중치의 표준 CFG로 돌아온다. CADS에서는 같은 시간 스케줄이 두 분기의 입력에 적용되므로 잡음을 섞는 구간에 디노이저 입력이 확률적으로 변한다.

표 4의 ImageNet 256×256 클래스 조건 실험에서 $w_{\mathrm{CFG}}=5$로 설정한 Dynamic CFG의 FID와 Recall은 각각 18.42와 0.39였다. 두 지표 모두 DDPM보다 개선됐고, CADS를 적용했을 때 개선 폭이 더 컸다. 포즈 생성에서도 저자들은 Dynamic CFG 결과에서 CADS보다 아티팩트가 많이 나타났다고 보고했다.

부록의 표 8에서는 $w_{\mathrm{CFG}}=5$에서 두 방법을 결합했을 때 FID가 8.14, Recall이 0.66으로 CADS 단독보다 두 지표가 개선됐다. $w_{\mathrm{CFG}}=2.5$에서는 결합 후 Recall이 0.71에서 0.74로 올랐고 FID는 5.02에서 5.43으로 악화됐다.

## 잡음의 세기와 지속 시간이 바꾸는 FID와 Recall

ImageNet 256×256에서 $w_{\mathrm{CFG}}=5$로 진행한 표 6은 잡음 스케일 $s$, 잡음 종료 시점 $\tau_1$, 재스케일링 비중 $\psi$를 각각 바꿨다. 공통으로 $\tau_2=1$을 사용했다. $s$ 비교는 $\tau_1=0.6$과 $\psi=0$, $\tau_1$ 비교는 $s=0.1$과 $\psi=0$, $\psi$ 비교는 $s=0.1$과 $\tau_1=0.6$으로 설정했다.

| 바꾼 변수 | 값 | FID ↓ | Recall ↑ |
|---|---:|---:|---:|
| 잡음 스케일 $s$ | 0.025 | 19.51 | 0.35 |
| | 0.1 | 15.79 | 0.52 |
| | 0.25 | 42.58 | 0.69 |
| 잡음 종료 시점 $\tau_1$ | 0.2 | 69.73 | 0.80 |
| | 0.6 | 15.79 | 0.52 |
| | 0.9 | 20.71 | 0.32 |
| 재스케일링 비중 $\psi$ | 0.5 | 13.48 | 0.56 |
| | 1 | 12.18 | 0.55 |

$s$를 가장 크게 잡거나 $\tau_1$을 가장 낮게 잡은 행은 각각의 비교에서 Recall이 가장 높고 FID도 가장 나빴다. 재스케일링 비중을 0.5에서 1로 올렸을 때는 FID가 개선되고 Recall이 소폭 내려갔다. 저자들은 $\psi=1$에서 시작해 다양성이 부족할 때 줄이는 방식을 권한다. 표 1의 포즈 생성 실험은 두 데이터셋에서 모두 $\psi=0$을 사용했다.

표 9에서 $\tau_1=0.5$로 고정하고 $\tau_2$를 0.9에서 0.5로 낮추면 식 (1)에서 원래 조건의 계수가 0인 초반 구간이 길어진다. $w_{\mathrm{CFG}}=5$에서는 FID가 9.47에서 8.21로, Recall이 0.62에서 0.67로 개선됐다. $w_{\mathrm{CFG}}=2.5$에서는 FID가 5.02에서 6.14로 나빠졌고, 표 9(b)의 Recall은 0.71에서 0.76으로 올랐다.

표 10에서는 $s=0.15$일 때 $\tau_1=0.6,\tau_2=0.8$의 구간별 선형 스케줄이 FID 14.20, Recall 0.51을 기록해 $\tau=0.6$인 1~4차 다항 스케줄보다 두 지표에서 앞섰다. 표 11의 ImageNet $w_{\mathrm{CFG}}=5$ 비교에서는 여러 가우시안·라플라스·감마 분포가 비슷한 결과를 냈고, 균등분포는 범위에 따라 차이가 컸다. $\operatorname{Uniform}(0,1)$의 FID와 Recall은 13.42와 0.50, $\operatorname{Uniform}(-3,3)$은 8.89와 0.63이었다. 논문의 본 실험은 가우시안 잡음을 사용했다.

## DDIM의 평가 횟수와 포즈 조건을 교란하는 위치

DiT-XL/2의 ImageNet 클래스 조건 실험에서는 표 3에 나온 다섯 샘플러 모두 CADS를 적용했을 때 FID가 낮아지고 Recall이 높아졌다.

| 기본 샘플러 | FID ↓ (기본 → CADS) | Recall ↑ (기본 → CADS) |
|---|---:|---:|
| DDIM | 18.84 → 9.80 | 0.35 → 0.59 |
| DPM++ | 18.65 → 9.63 | 0.36 → 0.61 |
| SDE-DPM++ | 19.49 → 11.25 | 0.35 → 0.56 |
| PNDM | 20.23 → 14.60 | 0.32 → 0.52 |
| UniPC | 18.90 → 10.10 | 0.35 → 0.59 |

부록의 표 7에서도 포즈 모델에 DDIM을, Stable Diffusion에 DPM++ 또는 PNDM을 썼을 때 FID와 Recall은 일관되게 개선됐고 Precision은 내려갔다. 신경망 평가 횟수(neural function evaluations, NFE)를 바꾼 실험은 적은 평가 횟수에서 DDPM의 성능이 낮아 [DDIM](/posts/ddim/)을 기준으로 삼았다. ImageNet과 DeepFashion의 모든 시험 NFE에서 CADS를 적용했을 때 FID가 낮고 Recall이 높았다. 고정 스케줄을 쓴 ImageNet의 CADS FID 곡선은 평가 횟수가 늘면서 한 차례 내려갔다가 다시 올라갔다. 같은 스케줄의 적합성이 평가 횟수에 따라 달라질 수 있음을 보여준다.

![ImageNet과 DeepFashion에서 신경망 평가 횟수에 따른 DDIM과 CADS 비교](/assets/img/posts/cads-unleashing-the-diversity-of-diffusion-model/figure9.png){: w="800" }
_그림 9. ImageNet과 DeepFashion에서 평가 횟수별로 FID와 Recall을 비교한다._

포즈 실험에서 관절 좌표에 잡음을 넣으면 역확산 스텝마다 포즈 이미지를 다시 렌더링해야 했고, 생성 이미지에서 인물과 배경의 경계가 흐려졌다. 저자들은 이후 포즈 이미지에 직접 잡음을 더했다. 잡음이 섞인 포즈로 모델을 학습한 실험에서도 DDPM 출력의 다양성은 제한적이었고, CADS를 적용했을 때의 효과도 줄었다. 저자들은 분할 맵(segmentation map)처럼 세밀한 공간 정보를 전달하는 조건에 CADS를 적용하는 일을 후속 과제로 남겼다.
