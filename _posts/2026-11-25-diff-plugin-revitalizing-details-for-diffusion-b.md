---
title: "Diff-Plugin: Revitalizing Details for Diffusion-based Low-level Tasks"
seo_title: "Diff-Plugin 논문 리뷰: 저수준 영상 작업용 확산 플러그인"
date: 2026-11-25 23:37:35 +0900
permalink: /posts/diff-plugin-revitalizing-details-for-diffusion-b/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-restoration, stable-diffusion, contrastive-learning]
description: "Diff-Plugin은 작업별 시각 가이드와 공간 특징을 사전학습된 Stable Diffusion에 주입한다. 두 분기의 역할과 자연어 기반 플러그인 선택을 살펴보고, 복원 지표와 실제 장면 보존을 함께 비교한다."
related: [ddim]
paper:
  authors: "Yuhao Liu, Zhanghan Ke, Fang Liu, Nanxuan Zhao, Rynson W.H. Lau"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["City University of Hong Kong", "Adobe Research"]
  url: "https://yuhaoliu7456.github.io/Diff-Plugin"
---

## 눈 제거 프롬프트에서 드러난 얼굴 윤곽 변화

사진에서 눈을 지울 때는 눈송이를 없애면서 얼굴 윤곽과 배경의 세부를 보존해야 한다. Diff-Plugin은 사전학습된 Stable Diffusion(SD)에 작업별 플러그인을 붙여, 어떤 열화를 처리할지 알려 주는 시각 가이드와 장면의 세부를 보존하기 위한 공간 특징을 별도 경로로 전달한다. 사용자는 자연어로 적용할 작업을 지정한다. [Diff-Plugin 프로젝트 페이지](https://yuhaoliu7456.github.io/Diff-Plugin)

저자들은 SD로 눈, 흐림, 빗줄기, 정반사가 있는 영상을 생성했다. 이어 텍스트 설명에서 제거할 속성을 빼고 필요에 따라 새 속성을 추가한 뒤, 처음 생성한 영상을 조건으로 img2img를 실행했다. 눈 제거 예시에서는 눈과 함께 얼굴 윤곽도 달라졌다. 저자들은 이 관찰을 바탕으로, 저수준 영상 처리(low-level vision)에서는 작업의 방향을 알려 주는 조건과 함께 입력 장면의 세부를 보존할 공간 정보가 필요하다고 보았다.

![Stable Diffusion의 속성 편집 전후를 비교한 네 가지 사례](/assets/img/posts/diff-plugin-revitalizing-details-for-diffusion-b/figure2.jpg){: w="700" }
_그림 2. 눈 제거 사례에서 편집 전후의 얼굴 윤곽이 달라진다._

[DDIM](/posts/ddim/) 역변환(DDIM inversion)은 입력 영상에서 초기 잡음을 얻어 원래 장면의 정보를 역확산 시작점에 담는다. 저자들은 복잡한 장면에서 이 접근의 안정성과 처리 시간을 문제로 든다. ControlNet처럼 조건 분기를 학습하는 방법은 전체 구조를 유도할 수 있지만, 논문의 비교 예시에서는 색 왜곡이 관찰됐다. 작업마다 복원 모델을 따로 학습하면 각 작업에 특화할 수 있고, 공동 학습한 다중 작업 모델의 처리 범위는 학습에 포함한 작업으로 정해진다.

Diff-Plugin은 기반 SD를 고정한 채 작업별 Task-Plugin을 독립적으로 학습한다. 새 작업은 해당 플러그인을 학습해 등록하는 방식으로 추가하므로 기존 Task-Plugin의 재학습도 필요 없다. Plugin-Selector가 사용자 문장에 해당하는 플러그인을 고르면, 그 플러그인이 입력 영상에서 작업별 사전 정보(prior)를 추출해 확산 모델에 전달한다.

![사용자 문장에서 플러그인을 선택하고 영상의 사전 정보를 확산 모델에 전달하는 구조](/assets/img/posts/diff-plugin-revitalizing-details-for-diffusion-b/figure3.png){: w="700" }
_그림 3. 흐림 제거와 조명 개선을 함께 요청한 예에서는 흐림을 제거한 결과를 조명 개선 플러그인에 전달한다._

## 교차 어텐션에는 작업 단서를, 디코더 끝에는 공간 잔차를 넣는다

작업 프롬프트 분기(Task-Prompt Branch, TPB)는 입력 영상 $\mathbf I$에서 현재 작업과 관련된 시각 단서를 추출한다. 식 (1)의 $\mathrm{Enc}_I$는 사전학습된 CLIP 영상 인코더이며, $\mathbf F^p$는 TPB가 만든 작업별 시각 가이드다.

$$
\mathbf F^p=\mathrm{TPB}\bigl(\mathrm{Enc}_I(\mathbf I)\bigr)
\tag{1}
$$

TPB는 다층 퍼셉트론(multilayer perceptron, MLP) 층 세 개로 구성되며, 마지막 층을 제외하고 층 정규화(layer normalization)와 LeakyReLU를 적용한다. 빗줄기나 눈송이처럼 작업과 관련된 패턴을 담은 $\mathbf F^p$는 SD의 교차 어텐션(cross-attention)에 들어가 생성 방향을 유도한다. 같은 가이드가 플러그인 선택에 쓰이는 영상 표현의 출발점이기도 하다.

공간 보완 분기(Spatial Complement Branch, SCB)는 사전학습된 VAE 인코더 $\mathrm{Enc}_V$에서 얻은 입력 영상의 잠재 특징 $\mathbf F=\mathrm{Enc}_V(\mathbf I)$를 사용한다. $\mathbf F^t$는 확산 시점 $t$의 시간 임베딩이다. SCB는 시간 조건을 받은 잔차 블록의 출력과 TPB의 시각 가이드를 결합해 공간 특징 $\mathbf F^s$를 만든다.

$$
\mathbf F^s
=\mathrm{SCB}(\mathbf F,\mathbf F^t,\mathbf F^p)
=\mathrm{Att}\bigl(\mathrm{Res}(\mathbf F,\mathbf F^t),\mathbf F^t,\mathbf F^p\bigr)
\tag{2}
$$

SCB 내부 교차 어텐션에서 잔차 블록의 출력이 질의(query), $\mathbf F^p$가 키(key)와 값(value)이다. 이렇게 얻은 $\mathbf F^s$를 SD 디코더의 마지막 단계에 잔차로 더한다. 이 덧셈을 위해 SCB의 출력 차원을 주입 위치의 특징에 맞춘다.

![작업 프롬프트 분기와 공간 보완 분기의 입력과 출력](/assets/img/posts/diff-plugin-revitalizing-details-for-diffusion-b/figure4.png){: w="700" }
_그림 4. CLIP에서 출발한 작업 가이드가 공간 보완 분기에도 들어간다. 공간 보완 분기는 VAE의 영상 특징과 현재 시점도 받는다._

학습에서 플러그인 조건을 만드는 영상은 열화된 입력 $\mathbf I$다. 잡음을 섞는 기준은 복원 정답 영상 $\hat{\mathbf I}$에서 얻은 잠재 표현 $\boldsymbol z_0=\mathrm{Enc}_V(\hat{\mathbf I})$다. 시점 $t$의 스케줄 계수 $\bar\alpha_t$가 정답 잠재 표현과 가우시안 잡음 $\epsilon_t$의 비중을 조절한다.

$$
\boldsymbol z_t=\sqrt{\bar\alpha_t}\,\boldsymbol z_0+\sqrt{1-\bar\alpha_t}\,\epsilon_t
$$

식 (3)은 실제로 섞은 잡음 $\epsilon$과 두 가이드를 받은 모델의 예측 잡음 $\epsilon_\theta$ 사이의 제곱 오차를 최소화한다.

$$
\mathcal L
=\mathbb E_{\boldsymbol z_0,t,\mathbf F^p,\mathbf F^s,\epsilon\sim\mathcal N(0,1)}
\left[
\left\|
\epsilon-\epsilon_\theta(\boldsymbol z_t,t,\mathbf F^p,\mathbf F^s)
\right\|_2^2
\right]
\tag{3}
$$

단일 플러그인으로 무작위 초기 잡음에서 추론할 때, 작업 가이드와 VAE 특징은 입력 영상에서 먼저 계산할 수 있다. 공간 가이드는 시간 임베딩을 받으므로 역확산의 각 시점에 계산한다.

```text
task_guide ← TPB(CLIP_영상_인코더(입력_영상))
image_features ← VAE_인코더(입력_영상)
z ← 표준_가우시안_잡음

역확산의 각 시점 t에서:
    time_features ← 시간_임베딩(t)
    spatial_guide ← SCB(image_features, time_features, task_guide)
    predicted_noise ← SD_잡음_예측(z, t, task_guide, spatial_guide)
    z ← 역확산_갱신(z, t, predicted_noise)
```

## 사용자 문장과 작업별 시각 가이드의 유사도로 플러그인을 고른다

플러그인이 $m$개 등록돼 있으면 같은 입력 영상으로 각 플러그인 $\mathcal P_i$의 시각 가이드 $\mathbf F_i^p$를 얻는다. 식 (4)의 공유 영상 투영 헤드 $\mathrm{VP}$는 이를 비교 공간의 벡터 $\boldsymbol v_i$로 변환한다. 사용자 문장 $\mathbf T$는 텍스트 인코더 $\mathrm{Enc}_T$와 텍스트 투영 헤드 $\mathrm{TP}$를 거쳐 같은 공간의 벡터 $\boldsymbol q$가 된다.

$$
\boldsymbol v_i=\mathrm{VP}(\mathbf F_i^p),\qquad
\boldsymbol q=\mathrm{TP}\bigl(\mathrm{Enc}_T(\mathbf T)\bigr)
\tag{4}
$$

플러그인별 점수 $\boldsymbol{s}_i$는 $\operatorname{sim}(\boldsymbol v_i,\boldsymbol q)$로 구한 코사인 유사도다. 식 (5)는 점수가 임계값 $\theta$ 이상인 플러그인을 모두 선택하므로 한 문장으로 여러 작업을 요청할 수 있다. 논문의 추론 설정은 $\theta=0$이다.

$$
\mathcal P_{\mathrm{selected}}
=\{\mathcal P_i\mid\boldsymbol{s}_i\geq\theta,\ \mathcal P_i\in\mathcal P\}
\tag{5}
$$

두 투영 헤드는 대조 학습(contrastive learning)으로 맞춘다. 플러그인의 $\mathbf F_i^p$를 작업별 시각 의사 레이블(pseudo-label)로 사용하고, 해당 작업을 요청하는 문장 한 개와 다른 작업을 요청하는 문장 $N$개를 짝짓는다. 식 (6)에서 $i$는 영상 쪽 기준 예시, $j$는 양성 문장, $k$는 후보 문장 인덱스다. $i_c$와 $k_c$는 각 예시의 작업 유형이며, $\tau$는 온도(temperature)다.

$$
\ell_{i,j}
=-\log
\frac{\exp\!\left(\operatorname{sim}(\boldsymbol v_i,\boldsymbol q_j)/\tau\right)}
{\displaystyle\sum_{k=1}^{N+1}
\mathbf 1_{[k_c\ne i_c]}
\exp\!\left(\operatorname{sim}(\boldsymbol v_i,\boldsymbol q_k)/\tau\right)}
\tag{6}
$$

식 (6)의 지시함수는 분모에 기준 영상과 작업 유형이 다른 문장만 남긴다. 로그를 전개하면 음성 문장들의 지수 점수 합에 로그를 취한 값에서 양성 쌍의 유사도를 온도로 나눈 값을 뺀다. 기본 설정은 양성 문장 하나와 음성 문장 일곱 개다. 선택기 학습에는 작업마다 무작위로 뽑은 영상 5,000장과 GPT로 생성한 작업별 문장을 사용했으며, 여러 작업의 문장을 무작위로 결합해 입력을 확장했다.

무관용 정확도(zero-tolerance accuracy, ZTA)는 평가 기준에 따라 문장에 관련된 작업을 모두 양성으로, 무관한 작업을 모두 음성으로 분류한 비율이다. 테스트 샘플 $i$에서 $Y_i$는 요청된 작업의 인덱스 집합, $H_i$는 무관한 작업의 인덱스 집합, $S_{ij}$는 작업 $j$의 예측 점수다. 전체 샘플 수가 $Q$일 때, 식 (7)은 요청 작업의 최저 점수가 임계값을 넘고 무관한 작업의 최고 점수가 임계값 이하인 문장에 1을 부여한다.

$$
\mathrm{ZTA}
=\frac{1}{Q}\sum_{i=1}^{Q}
\left[
\left(\min_{j\in Y_i}S_{ij}>\theta\right)
\land
\left(\max_{k\in H_i}S_{ik}\leq\theta\right)
\right]
\tag{7}
$$

점수가 정확히 임계값이면 식 (5)의 추론에서는 플러그인을 선택하고, 식 (7)의 평가에서는 해당 작업을 음성으로 분류한다.

## 실제 영상 복원에서 FID와 내용 보존을 함께 본다

저자들은 학습과 평가에서 영상을 $512\times512$로 맞췄다. Task-Plugin은 기본 설정의 AdamW, 고정 학습률 $10^{-5}$, 배치 크기 64로 학습했으며, 각 80 GB 메모리를 갖춘 A100 GPU 네 장을 사용했다. Plugin-Selector는 같은 학습률과 배치 크기 8을 사용했다.

실제 영상에는 복원 정답이 항상 있지는 않아, 논문은 지각 품질 비교에 FID와 KID를 사용했다. 두 지표 모두 낮을수록 좋고, KID는 논문 표 1과 같이 100배한 값으로 표시한다. 아래 표는 평가 데이터 표기를 확인할 수 있는 일곱 작업을 발췌했다. 안개 제거는 논문의 실험 절에 있는 테스트 목록과 표 1의 열 제목만으로 정확한 평가 부분집합을 특정하기 어렵다. 마지막 열의 값은 Diff-Plugin을 제외한 확산 기반 비교 모델의 지표별 최저값이며, 모델명 뒤의 별표는 저자들이 여덟 작업으로 재학습한 모델을 뜻한다.

| 작업 | Task-Plugin 학습 데이터 | 평가 데이터 (표 1 표기) | Diff-Plugin FID / KID | 비교 확산 모델 최저 FID / KID |
|---|---|---|---:|---|
| 눈 제거 | Snow100K | Realistic | 34.30 / 5.20 | 34.36 / 5.70, ControlNet\* |
| 흐림 제거 | Gopro | RealBlur-J | 51.81 / 14.63 | 52.30 / 17.19, ControlNet\* |
| 비 제거 | merged train | real test | 50.55 / 13.84 | 44.49 / 13.94, P2P |
| 저조도 개선 | LOL | merged low. | 48.98 / 11.73 | 51.56, ControlNet\* / 12.79, Null-Text |
| 얼굴 복원 | FFHQ | LFW | 20.07 / 6.91 | 21.59 / 7.84, ControlNet\* |
| 모아레 제거 | LCDMoire | LCDMoire | 29.77 / 1.75 | 33.72, Null-Text / 4.73, InstructP2P |
| 정반사 제거 | SHIQ | SHIQ | 12.58 / 6.37 | 14.65 / 6.52, Null-Text |

비 제거에서는 P2P의 FID가 더 낮았고 Diff-Plugin의 KID가 더 낮았다. 회귀 기반 모델까지 비교하면 LFW 얼굴 복원에서 특화 모델 VQFR이 19.28 / 6.72를 기록했다. 여덟 작업으로 재학습한 회귀 기반 모델 가운데 PromptIR\*은 모아레 제거에서 29.01 / 1.56, WGWS-Net\*은 정반사 제거에서 8.28 / 3.05로 Diff-Plugin보다 두 지표가 모두 낮았다.

FID와 KID는 영상 집합의 분포를 비교한다. 얼굴 윤곽이나 작은 물체가 보존됐는지는 입력과 출력의 대응에서 확인할 수 있다. 저자들은 PNP와 InstructP2P가 낮은 FID·KID를 얻는 경우에도 입력 내용이 크게 달라질 수 있다고 보고했다. 그림 5의 안개 제거 예에서는 Null-Text(5열)와 PNP(6열)의 출력에 입력과 다른 장면 구조가 보였다. SD의 img2img에서도 장면이 크게 달라졌고, ControlNet에서는 색 왜곡이 관찰됐다.

![복원 작업별 입력과 Diff-Plugin, 비교 방법의 출력](/assets/img/posts/diff-plugin-revitalizing-details-for-diffusion-b/figure5-restoration-comparison.png){: w="800" }
_그림 5. 여덟 복원 작업의 입력과 출력 비교. 방법 이름은 각 열 아래에 표시돼 있다._

사용자 평가에서는 참가자 46명이 내용 일관성, 열화 제거, 전반적 품질을 기준으로 순위를 매겼다. 여덟 작업에서 집계한 순위 평가 1,840건을 바탕으로 계산한 표 2에서 평균 순위가 가장 낮은 두 방법은 다음과 같다.

| 모델 | 평균 순위(AR) ↓ |
|---|---:|
| Diff-Plugin | 1.17 |
| WGWS-Net | 2.75 |

## 입력을 그대로 복원하는 분기는 안개도 되돌려 놓는다

눈과 안개 제거에 대한 구성 요소 제거 실험(ablation)에서는 역변환을 명시한 경우를 제외하고 무작위 초기 잡음에서 추론했다. 표 3은 여섯 구성의 FID를 비교한다.

| Task-Plugin 변형 | 눈 제거 FID ↓ | 안개 제거 FID ↓ |
|---|---:|---:|
| DDIM 역변환 + 텍스트 편집 | 48.54 | 35.05 |
| TPB만 학습 | 36.02 | 37.73 |
| TPB만 학습 + 추론 시 DDIM 역변환 | 34.87 | 33.05 |
| SCB만 학습 | 34.71 | 36.16 |
| SCB를 입력 복원으로 먼저 학습한 뒤 고정하고 TPB 학습 | 34.50 | 35.94 |
| TPB + SCB, Diff-Plugin | 34.30 | 34.68 |

TPB만 사용하면 작업 단서는 남지만 작은 물체의 위치와 형태를 붙잡을 공간 조건이 약해진다. DDIM 역변환을 더한 구성은 큰 건물처럼 구조가 뚜렷한 장면에서 잘 작동했고 안개 제거 FID도 가장 낮았다. 같은 구성의 시각 비교에서는 색이 짙어지거나 작은 물체가 새로 생성되는 사례도 있었다.

SCB만 사용하면 입력의 세부가 잘 남지만 눈이나 안개도 충분히 제거되지 않는다. SCB를 입력 자체의 복원으로 먼저 학습했을 때는 고정된 SCB가 역확산의 매 반복에서 입력 특징을 주입해, 장면의 세부와 함께 원래 안개도 돌아왔다. 최종 구성에서는 식 (2)의 공간 분기가 작업 가이드를 참조하고, 식 (3)의 잡음 예측 목표는 열화가 제거된 정답의 잠재 표현을 기준으로 삼는다.

저자들은 눈 제거를 대상으로 SCB의 주입 위치를 비교했다. 표 4의 디코더 두 단계에서 KID는 같았고, 마지막 단계 D-1은 D-2보다 FID가 조금 높고 파라미터 크기가 작았다. 저자들은 이 절충을 고려해 D-1을 선택했다.

| 디코더 주입 위치 | FID ↓ | KID ↓ | 파라미터 크기 (MB) |
|---|---:|---:|---:|
| D-2 | 34.20 | 5.20 | 48.77 |
| D-1 | 34.30 | 5.20 | 14.88 |

논문에 보고된 Task-Plugin의 파라미터 규모는 SD의 1.67%다. 개별 플러그인은 학습 데이터가 500개 미만인 작업부터 50,000개를 초과하는 작업까지 적용됐다.

## 복합 요청의 플러그인 선택과 영역 편집의 한계

표 5의 `Single + Non.`은 등록된 작업 하나에 플러그인과 무관한 요청을 섞은 조건이다. 단일 작업 행의 대시는 해당 조건에 전체 재현율(OR)을 적용하지 않았음을 뜻한다.

| 평가 요청 | ZTA ↑ | 전체 재현율(OR) ↑ | mAP ↑ |
|---|---:|---:|---:|
| 단일 작업 | 0.998 | — | 0.998 |
| 다중 작업 | 0.979 | 0.927 | 0.933 |
| 다중 작업, 평가 샘플 120,000개 | 0.969 | 0.936 | 0.936 |
| 단일 작업 + 무관한 요청 | 0.779 | 0.941 | 0.775 |

표 6은 같은 `Single + Non.` 조건에서 두 투영 헤드의 역할과 음성 문장 수의 영향을 살핀다. 영상 투영 헤드를 제거한 학습은 수렴하지 않았다. 음성 문장 수를 비교한 범위에서는 다른 작업의 문장을 더 많이 사용한 설정에서 ZTA가 높았다.

| 선택기 구성 | ZTA ↑ |
|---|---:|
| 영상 투영 헤드 제거 | 학습 미수렴 |
| 텍스트 투영 헤드 제거 | 0.625 |
| 음성 문장 1개 | 0.559 |
| 음성 문장 3개 | 0.648 |
| 음성 문장 5개 | 0.725 |
| 음성 문장 7개 | 0.779 |
| 음성 문장 15개 | 0.817 |

복합 요청은 사전 정의한 매핑을 통해 하위 작업으로 나눌 수 있다. 그림 1의 하단은 같은 장면에서 눈 제거와 안개 제거를 각각 적용한 경우와 두 작업을 조합한 경우를 보여 준다.

![자연어로 단일 작업과 눈·안개 제거 조합을 요청한 예시](/assets/img/posts/diff-plugin-revitalizing-details-for-diffusion-b/figure1.jpg){: w="800" }
_그림 1. 자연어로 지정한 단일 작업과 눈·안개 제거 조합의 예시._

그림 7은 오래된 사진의 복원과 채색을 조합한 결과, 그리고 비와 눈을 만들어 넣는 응용을 보여 준다. 저자들이 밝힌 한계는 영역 단위 편집이다. 강 위의 눈만 지우고 하늘의 눈은 남기려면 눈 제거 플러그인을 선택한 뒤 적용 영역도 지정해야 한다. 저자들은 언어 모델로 작업 영역을 지정하는 방식을 후속 방향으로 제안한다.
