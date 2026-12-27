---
title: "NOISE MAP GUIDANCE: INVERSION WITH SPATIAL CONTEXT FOR REAL IMAGE EDITING"
seo_title: "Noise Map Guidance 논문 리뷰: 공간 문맥을 살린 이미지 역변환"
date: 2026-11-29 01:26:31 +0900
permalink: /posts/noise-map-guidance-inversion-with-spatial-contex/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, ddim-inversion, image-editing, energy-guidance]
description: "Noise Map Guidance는 DDIM 역변환에서 얻은 잠재 상태를 참조해 실제 이미지의 재구성 경로를 보정한다. 노이즈 맵과 텍스트 조건을 적용하는 순서, 편집 결과, NTI와의 재구성 비용 차이를 살펴본다."
related: [ddim, null-text-inversion, masactrl]
paper:
  authors: "Hansam Cho, Jonghyun Lee, Seoung Bum Kim, Tae-Hyun Oh, Yonghyun Jeong"
  venue: "ICLR 2024"
  presentation: "Poster"
  institutions: ["Korea University", "NAVER Cloud", "POSTECH", "Yonsei University"]
  code: "https://github.com/hansam95/NMG"
---

## DDIM 역변환 궤적과 CFG 재구성의 편차

역변환 기반 실제 이미지 편집은 입력의 잠재 상태 $z_0^*$를 노이즈 방향으로 옮기는 [DDIM](/posts/ddim/) 역변환(inversion)에서 시작한다. 이렇게 얻은 궤적 $\{z_t^*\}_{t=0}^{T}$의 마지막 상태 $z_T^*$는 재구성과 편집의 공통 출발점이다. 두 분기가 디노이징(denoising)을 진행하는 동안 재구성 분기는 원본을 복원하고, 편집 분기는 그 과정에서 얻은 정보를 활용한다. [Prompt-to-Prompt](/posts/prompt-to-prompt-image-editing-with-cross-attent/)(P2P)는 재구성 분기의 교차 어텐션(cross-attention) 맵을 편집에 사용한다. 재구성 과정에서 원본의 배치가 달라지면 편집 분기가 참조하는 위치 정보도 달라질 수 있다. Noise Map Guidance(NMG)는 역변환 중 얻은 잠재 상태를 노이즈 맵(noise map)으로 저장하고, 재구성의 매 스텝에서 참조해 궤적 편차를 줄인다.

DDIM의 역과정과 역변환은 같은 형태의 갱신식으로 표현할 수 있다. $t$는 현재 스텝, $j$는 이동할 인접 스텝, $\{\alpha_t\}_{t=0}^{T}$는 정해진 노이즈 스케줄이다. $r_t=\sqrt{1/\alpha_t-1}$로 두고 식 (3)–(5)의 공통 계수를 모으면, 상태 $z$와 노이즈 예측 $e$를 받는 한 스텝 갱신은 다음과 같다.

$$
D_{t\to j}(z,e)
=
\sqrt{\frac{\alpha_j}{\alpha_t}}\,z
+
\sqrt{\alpha_j}\,(r_j-r_t)e.
$$

첫 항은 현재 상태의 크기를 목적 스텝에 맞추고, 둘째 항은 두 스텝 사이의 스케줄 차이에 따라 노이즈 예측을 반영한다. 원문 식 (3)의 역과정은 $j=t-1$로, 식 (4)의 역변환은 $j=t+1$로 이동한다. 두 식을 합성해 보자. $e_t$를 $t$에서 사용한 예측, $z_{t+1}=D_{t\to t+1}(z_t,e_t)$를 한 단계 올라간 상태, $\hat e_{t+1}$을 그 상태에서 되돌아올 때 사용한 예측이라 하면 다음 잔차가 남는다.

$$
D_{t+1\to t}(z_{t+1},\hat e_{t+1})-z_t
=
\sqrt{\alpha_t}\,(r_{t+1}-r_t)(e_t-\hat e_{t+1}).
$$

왕복에서 상태에 곱하는 두 배율의 곱은 1이다. 두 노이즈 예측의 최종 계수는 크기가 같고 부호가 반대이므로 예측의 차이가 잔차로 남는다. 예측은 잠재 상태와 시간에 따라 달라지며, 텍스트 유도의 강도도 예측값에 영향을 준다. $c_T$를 텍스트 조건, $\emptyset$를 빈 프롬프트의 임베딩, $w$를 텍스트 유도 스케일이라 하면 분류기 없는 유도(classifier-free guidance, CFG)의 식 (2)는 다음과 같다. $\epsilon_\theta$의 시간 인자는 논문의 표기대로 생략한다.

$$
\tilde\epsilon_\theta(z_t,c_T)
=
\epsilon_\theta(z_t,\emptyset)
+
w\bigl[\epsilon_\theta(z_t,c_T)-\epsilon_\theta(z_t,\emptyset)\bigr].
$$

역변환에 사용하는 $w=1$에서는 텍스트 조건부 예측만 남는다. 재구성에서 $w>1$을 적용하면 빈 프롬프트의 예측에서 텍스트 조건부 예측을 향하는 방향으로 외삽한다. 식 (5)는 이 예측을 $D_{t\to t-1}$에 넣는다. 저자들은 외삽에서 생긴 편차가 스텝을 거치며 재구성 경로를 역변환 궤적에서 밀어낸다고 설명한다.

[Null-text Inversion](/posts/null-text-inversion/)(NTI)은 스텝마다 재구성 결과 $z_{t-1}$와 궤적상의 목표 $z^*_{t-1}$ 사이의 제곱 $L_2$ 거리 $\|z_{t-1}-z^*_{t-1}\|_2^2$를 줄이도록 빈 프롬프트 임베딩 $\emptyset_t$를 최적화한다. Negative-prompt Inversion(NPI)은 최적화된 임베딩을 근사해 이 비용을 줄이고, ProxNPI는 여기에 근접 유도(proximal guidance)를 도입한다.

## 노이즈 맵 오차의 기울기로 디노이징 보정하기

NMG는 EGSDE의 에너지 유도(energy guidance)를 이용해 노이즈 맵을 조건으로 적용한다. $p(z_t)$는 스텝 $t$에서 잠재 상태의 주변 밀도이고, 그 로그 기울기 $\nabla_{z_t}\log p(z_t)$가 스코어(score)다. 무조건부 노이즈 예측은 스코어에 $-\sqrt{1-\alpha_t}$를 곱한 값을 근사한다. 조건 $c$가 주어졌을 때 베이즈 규칙을 적용하면 $z_t$에 대해 상수인 $\log p(c)$가 미분에서 사라져 식 (7)에 쓰이는 두 항이 남는다.

$$
\nabla_{z_t}\log p(z_t\mid c)
=
\nabla_{z_t}\log p(z_t)
+
\nabla_{z_t}\log p(c\mid z_t).
$$

식 (8)은 조건 항을 $-\nabla_{z_t}E(z_t,c,t)$로 나타낸다. 조건에 잘 맞는 상태에 낮은 에너지를 부여하면, 이 항이 스코어를 에너지가 낮아지는 방향으로 보정한다.

노이즈 맵 조건 $c_N$에 대한 에너지는 현재 상태 $z_t$에서 빈 프롬프트로 한 번 디노이징한 후보 $z'_{t-1}$와 역변환 궤적의 목표 맵 $z^*_{t-1}$ 사이의 $L_1$ 거리다. 식 (9)와 그 뒤의 표시식을 공통 DDIM 갱신 표기로 옮기면 다음과 같다.

$$
z'_{t-1}
=
D_{t\to t-1}\bigl(z_t,\epsilon_\theta(z_t,\emptyset)\bigr),
\qquad
E_t(z_t)=\bigl\|z'_{t-1}-z^*_{t-1}\bigr\|_1.
$$

$L_1$ 거리는 후보와 목표 맵의 대응 성분 간 절대 편차를 합한다. 비교는 $t-1$에서 하고, 미분은 후보를 만든 $t$의 상태에 대해 한다. 목표 맵은 앞선 역변환에서 정해진 값이다. 식 (9)는 이 기울기를 현재 스텝의 노이즈 예측에 반영한다.

$$
\epsilon_\theta(z_t,c_N)
=
-\sqrt{1-\alpha_t}
\left[
\nabla_{z_t}\log p(z_t)
-
s_g\nabla_{z_t}E_t(z_t)
\right].
$$

$s_g$는 에너지 기울기와 모델 출력의 크기 차이를 보정하는 기울기 스케일(gradient scale)이다. 스코어의 보정항에는 음의 에너지 기울기가 들어가고, 바깥의 음수 계수를 곱하면 노이즈 예측의 보정항은 $+s_g\sqrt{1-\alpha_t}\nabla_{z_t}E_t(z_t)$가 된다. NMG는 스텝마다 이렇게 계산한 기울기를 노이즈 예측에 반영해 NTI의 임베딩 최적화 루프를 생략한다.

## 노이즈 맵과 텍스트 조건의 순차 적용

식 (10)의 가이던스는 빈 프롬프트 예측과 노이즈 맵 조건부 예측의 차이를 $s_N$으로 조절한다. 식 (11)은 그 예측으로 임시 상태 $z^{NM}_{t-1}$을 만든다.

$$
\begin{aligned}
\tilde\epsilon_\theta(z_t,c_N)
&=
\epsilon_\theta(z_t,\emptyset)
+
s_N\bigl[\epsilon_\theta(z_t,c_N)-\epsilon_\theta(z_t,\emptyset)\bigr],\\
z^{NM}_{t-1}
&=
D_{t\to t-1}\bigl(z_t,\tilde\epsilon_\theta(z_t,c_N)\bigr).
\end{aligned}
$$

식 (9)에서는 $s_g$가 에너지 기울기에 곱해지고, 식 (10)에서는 $s_N$이 두 예측의 차이에 곱해진다. 기본 스코어에 대응하는 노이즈 예측을 빈 프롬프트 예측으로 근사하면, 같은 $z_t$에서 가이던스를 적용한 예측과 빈 프롬프트 예측의 차이는 $s_Ns_g\sqrt{1-\alpha_t}\nabla_{z_t}E_t(z_t)$로 정리된다.

이어서 논문은 경험적 근사 $z_t^{NM}\approx z_{t-1}^{NM}$을 적용한다. 식 (11)에서 계산한 $z_{t-1}^{NM}$을 식 (12)–(13)의 $z_t^{NM}$ 자리에 대입한다. 식 (12)는 이 상태에서 스케일 $s_T$로 텍스트 CFG를 계산하고, 식 (13)은 같은 스텝 $t$의 DDIM 갱신으로 최종 $z_{t-1}$을 정한다.

$$
\begin{aligned}
\tilde\epsilon_\theta(z_t^{NM},c_T)
&=
\epsilon_\theta(z_t^{NM},\emptyset)
+
s_T\bigl[\epsilon_\theta(z_t^{NM},c_T)-\epsilon_\theta(z_t^{NM},\emptyset)\bigr],\\
z_{t-1}
&=
D_{t\to t-1}\bigl(z_t^{NM},\tilde\epsilon_\theta(z_t^{NM},c_T)\bigr).
\end{aligned}
$$

![DDIM 재구성의 궤적 이탈, NTI의 임베딩 최적화, NMG의 노이즈 맵 조건 비교](/assets/img/posts/noise-map-guidance-inversion-with-spatial-contex/figure2.png){: w="700" }
_그림 2. 위는 궤적 정렬 유무에 따른 재구성 결과다. 아래는 NTI의 임베딩 조정과 NMG의 노이즈 맵·텍스트 조건 적용 순서를 보여준다._

식 (4)와 식 (9)–(13)을 따른 재구성 의사코드에서 `reference[t-1]`은 비교할 목표 맵이다. 텍스트 예측의 시간 인자와 최종 DDIM 갱신의 시작 인덱스에는 모두 `t`를 사용한다.

```text
reference[0] = input_latent
for t = 0, ..., T-1:
    noise = predict(reference[t], t, source_text)
    reference[t+1] = ddim_step(reference[t], noise, t, t+1)

state = reference[T]
for t = T, ..., 1:
    map_state = noise_map_step(state, reference[t-1], t, s_N, s_g)  # 식 (9)–(11)
    text_noise = text_cfg(map_state, t, source_text, s_T)           # 식 (12)
    state = ddim_step(map_state, text_noise, t, t-1)                # 식 (13)
```

## Prompt-to-Prompt·MasaCtrl·pix2pix-zero의 편집 결과

P2P 실험에서 NMG는 재구성 분기를 역변환 궤적에 맞춘다. 편집 분기는 재구성에서 얻은 교차 어텐션 맵을 활용하면서 목표 프롬프트에 따라 이미지를 바꾼다. 편집 분기까지 궤적에 맞추면 원본에서 크게 벗어나야 하는 변화가 제약될 수 있다. 반 고흐 스타일 변환 예에서 편집 경로에도 역변환 유도를 적용한 ProxNPI는 원래 맥락을 강하게 유지했고, NMG와 결합한 P2P는 목표 스타일을 반영했다. 부록의 일부 객체 교체 예에서는 두 방법이 비슷한 결과를 보였다.

연구진은 상호 자기 어텐션(mutual self-attention)을 사용하는 [MasaCtrl](/posts/masactrl/)에도 NMG를 연결해 자세와 시점을 바꿨다. 부록의 ProxMasaCtrl은 재구성에 NPI를, 편집에 근접 유도를 적용한 조합이다. 자세 변경 비교에서 ProxMasaCtrl은 양을 앉히는 편집에서 원래 자세를 유지했고, 고양이를 앉히는 예에서는 꼬리가 사라졌다. pix2pix-zero 실험에서는 초기 노이즈가 가우시안 분포에 가까워지도록 정칙화 항을 추가한 해당 편집기의 DDIM 역변환을 사용했다. 이 변형에서 얻은 노이즈 맵으로 재구성했을 때도, 고양이를 개로 바꾸거나 그 반대로 바꾸는 예에서 원본의 공간 배치를 유지하는 결과가 보고됐다.

정량 평가는 P2P의 국소 편집 네 가지와 전역 편집 네 가지, MasaCtrl의 비강체 편집 두 가지에서 작업마다 이미지 20장을 편집해 평균 점수를 구했다. 국소 작업은 객체 교체, 맥락 변경, 얼굴 속성 편집, 색상 변경이다. 전역 작업은 유화, 반 고흐 스타일, 점묘화, 수채화로의 변환이다. CLIPScore는 [CLIP](/posts/transferable-visual-models-from-natural-language/) 임베딩 공간에서 편집 결과와 목표 프롬프트가 얼마나 부합하는지 측정한다. TIFA는 프롬프트에서 만든 질문에 대한 시각 질의응답 정확도로 의미 일치를 평가한다.

**Table 1. 편집 지표와 사용자 선호**

| 역변환 방법 | P2P 국소 CLIP ↑ | P2P 국소 TIFA ↑ | P2P 전역 CLIP ↑ | P2P 전역 TIFA ↑ | MasaCtrl CLIP ↑ | MasaCtrl TIFA ↑ | 사용자 선호 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DDIM | 0.2977 | 0.8436 | 0.3066 | 0.8349 | 0.2825 | 0.8253 | — |
| NTI | 0.2983 | **0.9125** | 0.3202 | 0.8302 | 0.2903 | 0.8277 | 10.0% |
| NPI | 0.2982 | 0.9076 | 0.3157 | 0.8117 | 0.2921 | 0.8188 | 5.0% |
| ProxNPI | 0.2951 | 0.8947 | 0.3006 | 0.8463 | 0.2922 | 0.8188 | 12.5% |
| NMG | **0.3007** | 0.8955 | **0.3221** | **0.8991** | **0.2955** | **0.8548** | **72.5%** |

NMG는 여섯 편집 지표 중 다섯 지표에서 가장 높은 값을 기록했다. P2P 국소 편집의 TIFA에서는 NTI와 NPI가 모두 NMG보다 높았다.

사용자 평가에서는 Prolific에서 모집한 참가자 50명에게 NTI, NPI, ProxNPI, NMG의 결과를 비교하는 40개 세트를 제시했다. 참가자는 원본 이미지와 편집 지시를 보고, 무작위 순서로 표시된 결과에서 편집 지시와 이미지 충실도를 가장 잘 만족하는 것을 골랐다. 세트마다 가장 많은 표를 받은 방법을 집계했을 때 NMG는 전체 세트의 72.5%에서 최다 선택을 받았다.

## NTI와 NMG의 재구성 품질과 시간

재구성 비교에는 MS-COCO 검증 세트에서 무작위로 뽑은 이미지 100장을 사용했다. Table 2의 두 조건 열은 빈 프롬프트 임베딩을 최적화했는지, 노이즈 맵을 조건으로 사용했는지를 나타낸다.

**Table 2. 재구성 품질과 시간**

| 방법 | 임베딩 최적화 | 노이즈 맵 조건 | MSE ↓ | SSIM ↑ | LPIPS ↓ | Time ↓ |
|---|:---:|:---:|---:|---:|---:|---:|
| NTI | ✓ | — | 0.0127 | 0.7292 | **0.1588** | 104.85 |
| NMG | — | ✓ | **0.0124** | 0.7296 | 0.1673 | **5.97** |
| NTI + NMG | ✓ | ✓ | **0.0124** | **0.7302** | 0.1668 | 107.72 |

Table 2의 Time 열에는 단위가 표시되어 있지 않다. 같은 열에서 NMG를 기준으로 비율을 구하면 NTI는 약 17.6배, 결합 방식은 약 18.0배의 재구성 시간이 걸렸다. 결합 방식은 SSIM이 가장 높고 보고된 MSE가 NMG와 같았다. LPIPS는 NTI 단독이 가장 낮았다. 부록 그림 8(c)의 편집 예에서는 NTI를 결합했을 때 NMG 단독 결과에서 흐려진 일부 세부가 복원됐다.

**Table 3. 부록의 재구성 및 편집 보존 평가**

| 역변환 방법 | MSE ↓ | SSIM ↑ | LPIPS ↓ | 추가 사용자 평가 |
|---|---:|---:|---:|---:|
| DDIM | 0.159 | 0.368 | 0.521 | — |
| NTI | 0.013 | 0.729 | 0.159 | 0.0% |
| NPI | 0.021 | 0.661 | 0.230 | 0.0% |
| ProxNPI | 0.012 | 0.737 | 0.153 | 10.0% |
| NMG | 0.012 | 0.723 | 0.167 | 90.0% |

부록의 추가 사용자 평가에서는 참가자 30명이 10개 세트를 보고, 국소 편집에서는 바꾸지 않을 영역이 보존됐는지, 전역 편집에서는 전체 구조가 유지됐는지 판단했다. ProxNPI는 이 표의 재구성 지표 중 SSIM과 LPIPS에서 가장 좋았고, 편집 결과의 보존성을 판단하는 사용자 평가에서는 NMG가 90.0%를 기록했다. 재구성 비교는 원본 복원 품질을 측정하고, 편집 보존 평가는 이미지를 바꾸는 동안 필요한 구조가 얼마나 남았는지를 살핀다.

## 노이즈 맵·텍스트·기울기 스케일의 영향

논문의 기본 실험은 Stable Diffusion에서 확산 스텝을 $T=50$으로 고정했다. 편집에는 $(s_N,s_T,s_g)=(10,10,5000)$, 재구성에는 $(10,7.5,10000)$을 사용했다.

그림 5(a)는 $s_N$과 $s_T$를 각각 3, 10, 30으로 바꾼 비교다. 텍스트 유도가 상대적으로 강하면 목표 편집이 두드러지는 대신 입력 이미지의 세부가 약해질 수 있다. 노이즈 맵 유도가 상대적으로 강하면 원본의 맥락이 남지만 원하는 변화의 폭이 줄어들 수 있다. 그림 5(b)에서는 재구성에 DDIM을 사용한 비교 결과와 $s_g$를 1000, 5000, 30000으로 바꾼 결과를 나란히 보여준다. 1000에서는 궤적 보정이 약해 DDIM을 사용한 경우와 비슷했고, 30000에서는 궤적에 대한 정렬이 강해지면서 편집 품질이 떨어졌다.

![노이즈 맵과 텍스트 유도 스케일의 조합 및 기울기 스케일 비교](/assets/img/posts/noise-map-guidance-inversion-with-spatial-contex/figure5.jpg){: w="800" }
_그림 5. 왼쪽은 노이즈 맵과 텍스트 유도 스케일의 조합을, 오른쪽은 기울기 스케일을 바꾼 결과다._

부록의 국소 편집 예에서는 텍스트를 먼저 적용해도 편집이 이루어졌다. $L_1$과 $L_2$ 에너지 모두 원하는 방향으로 편집을 유도했지만, $L_2$를 사용한 결과에서는 배경 흐림이 관찰됐다. 저자들은 이 관찰을 바탕으로 기본 에너지에 $L_1$ 거리를 사용했다.

![조건 적용 순서와 L1·L2 에너지에 따른 편집 결과](/assets/img/posts/noise-map-guidance-inversion-with-spatial-contex/figure6.jpg){: w="800" }
_그림 6. 왼쪽은 조건 적용 순서를 바꾼 비교이고, 오른쪽은 두 거리 함수를 적용한 결과다._

## 관계·형태·위치 변경에서의 제약

노이즈 맵은 재구성 분기에 원본의 위치 정보를 제공한다. 새 객체의 위치나 객체 간 관계를 바꾸는 범위는 결합한 편집기와 텍스트 조건에 달려 있다. 저자들은 장면 그래프 기반 관계 편집기 SGC-Net을 NMG의 역변환 기반 구조와 결합하기 어려웠다고 설명한다. MasaCtrl로 말에 탄 사람을 말 옆에 서 있도록 바꾸려는 시도에서도 사람이 여전히 말 위에 남았다.

P2P는 원본과 목표 텍스트 사이에 교차 어텐션 맵을 바꿔 쓰므로 구조가 크게 다른 객체를 교체하기 어렵다. 자동차를 자전거로 바꾸려는 예에서는 편집 결과에 차체와 비슷한 형태가 남았다. 그림 9(c)에서는 두 사람 중 한 사람을 제거할 수 있었고, 저자들은 특정 인물을 골라 제거하기는 어렵다고 설명한다. 해변 오른쪽에 배를 놓으라는 편집에서도 배를 추가했지만 지시한 위치를 따르지 못했다.

![사람과 말의 관계 변경, 자동차 교체, 사람 제거와 배 추가 결과](/assets/img/posts/noise-map-guidance-inversion-with-spatial-contex/figure9.jpg){: w="800" }
_그림 9. 사람과 말의 관계 변경, 자동차를 자전거로 바꾸기, 사람 한 명 제거와 해변 오른쪽에 배 추가를 시도한 사례._
