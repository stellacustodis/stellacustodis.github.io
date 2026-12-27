---
title: "VistaDream: Sampling multiview consistent images for single-view scene reconstruction"
seo_title: "VistaDream 논문 리뷰: 사진 한 장으로 3D 장면 복원하기"
date: 2026-11-25 18:13:38 +0900
permalink: /posts/vistadream-sampling-multiview-consistent-images/
categories:
  - AI
  - Paper Review
tags: [paper-review, 3d-gaussian-splatting, novel-view-synthesis, diffusion-models, multiview-consistency]
description: "VistaDream은 사진 한 장의 시야를 넓혀 초기 3D 장면을 만들고, 역확산 단계마다 여러 시점의 예측을 공유 가우시안 필드로 보정한다."
related: [ddpm]
paper:
  authors: "Haiping Wang, Yuan Liu, Ziwei Liu, Wenping Wang, Zhen Dong, Bisheng Yang"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["Wuhan University", "The Hong Kong University of Science and Technology", "Nanyang Technological University", "Texas A&M University"]
  notable_authors: ["Ziwei Liu"]
  code: "https://vistadream-project-page.github.io/"
---

## 사진 한 장에서 여러 시점이 공유하는 3D 장면 만들기

사진 한 장에서 새 시점의 이미지를 만들면, 각 이미지가 자연스러워 보여도 여러 뷰에서 같은 물체의 3D 위치나 형태가 서로 맞지 않을 수 있다. VistaDream은 먼저 입력 카메라의 시야각을 넓혀 장면의 대략적인 기하를 만들고, 이를 바탕으로 3D 가우시안 스플래팅(3D Gaussian Splatting, 3DGS) 장면을 구성한다. 이후 확산 모델의 역확산 단계마다 여러 시점의 예측을 하나의 가우시안 필드에 맞추고, 그렇게 얻은 이미지로 장면을 정련한다.

## 카메라의 시야각을 넓혀 만든 공통 깊이 기준

깊이를 추정해 이미지를 새 시점으로 워핑(warping)하고 빈 영역을 채우는 방식에서는, 생성한 영역을 다른 경로로 다시 볼 때 구조가 어긋날 수 있다. 단안 깊이 추정의 스케일이 시점마다 달라지는 것도 정렬을 어렵게 한다. RealmDreamer 계열의 이동 기반 스캐폴드(scaffold)는 카메라를 움직이며 여러 시점에서 시야 밖을 채워 전체 장면의 기준을 만든다. 이때 각 시점에서 생성한 영역을 이어 붙이는 과정에서 기하 왜곡이 생길 수 있다.

VistaDream은 입력 카메라의 시야각(field of view, FoV)을 넓히고, 사방에 생긴 빈 테두리를 Fooocus로 한 번에 인페인팅(inpainting)한다. 넓은 영역에 무엇을 생성할지는 비전 언어 모델(vision-language model, VLM)인 LLaVA가 만든 상세한 장면 설명으로 유도한다. 저자들은 BLIP의 짧은 설명을 사용한 예에서 스캐폴드가 왜곡됐다고 보고한다. 확장 이미지의 각 픽셀에서 미터법 깊이(metric depth)를 추정하면, 후속 시점들이 공유할 색상과 깊이 기준이 생긴다.

새 시점마다 확장 이미지와 깊이 맵을 해당 카메라로 워핑하고, 빈 영역을 LLaVA 프롬프트로 유도한 Fooocus 인페인팅으로 채운다. 완성된 뷰에서 깊이를 다시 추정해 스캐폴드에 정렬하고, 전역 깊이 맵과 맞도록 최적화한다. 이렇게 얻은 RGB-D 뷰와 전역 스캐폴드로 초기 가우시안 필드를 학습한다. 각 뷰의 깊이를 공통 기준에 맞춰도 시점마다 별도로 채운 세부 구조는 어긋날 수 있다.

![시야각 확장과 RGB-D 워핑으로 초기 가우시안 필드를 만드는 과정](/assets/img/posts/vistadream-sampling-multiview-consistent-images/figure2.jpg){: w="800" }
_그림 2. 위는 시야각을 넓혀 만든 공통 스캐폴드를 기준으로 새 시점의 RGB-D를 채우는 과정이다. 아래는 카메라 이동과 시야각 확장으로 각각 만든 스캐폴드를 비교한다._

## 역확산의 깨끗한 이미지 예측을 공유 가우시안 필드로 보정

다중 시점 확산 모델을 학습하는 접근은 여러 이미지를 함께 생성해 일관성을 높인다. 논문은 이 접근의 제약으로 한 번에 생성할 수 있는 뷰 수와 학습 데이터·연산 비용을 든다. VistaDream의 다중 시점 일관성 샘플링(Multiview Consistency Sampling, MCS)은 사전 학습된 Latent Consistency Model(LCM)의 가중치를 고정하고, 여러 시점의 예측으로 장면별 가우시안 필드를 최적화한다.

초기 필드를 미리 정한 $N$개 카메라에서 렌더링한 이미지를 $\mathbf{x}^{(n)}$이라 하자. 뷰 인덱스 $n$은 $1$부터 $N$까지다. 각 렌더링에 정방향 확산으로 노이즈를 추가해 단계 $T$의 상태 $\hat{\mathbf{x}}_T^{(n)}$를 얻는다. 역확산에서 $\hat{\mathbf{x}}_t^{(n)}$은 단계 $t$의 뷰별 상태다. 논문은 이 상태를 갱신하는 원리를 [DDPM](/posts/ddpm/)으로 설명한다. 모델이 예측한 노이즈 $\epsilon_\theta(\hat{\mathbf{x}}_t^{(n)},t)$를 사용해 노이즈가 제거된 단계 0 이미지의 추정치 $\hat{\mu}_t^{(n)}$를 다음과 같이 구한다.

$$
\hat{\mu}_t^{(n)}
=
\frac{
  \hat{\mathbf{x}}_t^{(n)}
  -\bar{\beta}_t\epsilon_\theta(\hat{\mathbf{x}}_t^{(n)},t)
}{\bar{\alpha}_t}.
\tag{1}
$$

$\bar{\beta}_t$는 현재 상태에서 뺄 예측 노이즈에 곱하는 계수이고, $\bar{\alpha}_t$는 남은 신호를 깨끗한 샘플의 스케일로 환산하는 계수다. 두 값은 단계별로 미리 정해진다. 식 (2)는 이 추정치를 사용해 다음 역확산 상태를 계산한다.

$$
\hat{\mathbf{x}}_{t-1}^{(n)}
=
s_t\hat{\mathbf{x}}_t^{(n)}
+d_t\hat{\mu}_t^{(n)}
+\sigma_t\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I).
\tag{2}
$$

단계별 계수 $s_t$, $d_t$, $\sigma_t$는 각각 현재 상태, 깨끗한 샘플 추정치, 표준 가우시안 노이즈가 다음 상태에 반영되는 크기를 정한다. MCS는 이 중 $d_t$가 곱해지는 추정치를 보정한다.

같은 단계 $t$에서 얻은 $N$개 추정치에 임시 가우시안 필드 하나를 맞춘 뒤, 같은 카메라에서 이 필드를 다시 렌더링해 $\bar{\mu}_t^{(n)}$을 얻는다. 이 렌더링들은 하나의 장면을 공유하므로 각 뷰의 보정에 공통 기하를 반영할 수 있다. 공유 필드를 맞추는 과정에서 일부 영역이 과도하게 평활화될 수 있어, 식 (3)은 재렌더링과 확산 모델의 직접 예측을 혼합한다.

$$
\tilde{\mu}_t^{(n)}
=
w_t\gamma_t^{(n)}\bar{\mu}_t^{(n)}
+(1-w_t)\hat{\mu}_t^{(n)}.
\tag{3}
$$

$w_t$는 공유 필드의 렌더링과 뷰별 예측의 비중을 정하는 가중치로, 단계별로 미리 정한다. 논문은 $\gamma_t$를 표준편차 비율 $\operatorname{std}(\hat{\mu}_t)/\operatorname{std}(\bar{\mu}_t)$로 설명한다. 이 비율은 재렌더링 값의 스케일을 조정해 과노출을 줄이는 데 쓰인다.

식 (3)을 식 (2)에 대입하면 보정이 다음 상태에 얼마나 반영되는지 계산할 수 있다. 현재 상태와 노이즈 표본을 고정하면 두 항이 소거되고, 보정 전후의 다음 상태 차이로 $d_tw_t\bigl(\gamma_t^{(n)}\bar{\mu}_t^{(n)}-\hat{\mu}_t^{(n)}\bigr)$가 남는다. 따라서 같은 추정치 차이의 영향도 혼합 가중치 $w_t$와 역확산 계수 $d_t$에 함께 좌우된다.

```text
초기 필드를 N개 카메라에서 렌더링하고 단계 T까지 노이즈를 추가한다.
t = T, ..., 1을 순서대로 반복한다.
    모든 뷰의 깨끗한 샘플을 추정한다.
    같은 단계의 예측 전체에 임시 가우시안 필드 하나를 맞춘다.
    그 필드를 같은 카메라에서 렌더링하고 식 (3)으로 각 뷰의 예측을 보정한다.
    식 (2)의 추정치 자리에 보정한 예측을 넣어 모든 뷰를 t-1로 갱신한다.
단계 0의 이미지들을 사용해 초기 가우시안 필드를 정련한다.
```

![여러 뷰의 예측으로 임시 가우시안 필드를 맞추고 역확산에 되돌리는 과정](/assets/img/posts/vistadream-sampling-multiview-consistent-images/figure3.jpg){: w="700" }
_그림 3. 아래 패널은 역확산이 진행되면서 선반 주변의 렌더링 품질(빨간 상자)과 화분의 시점 간 일관성(노란 상자)이 어떻게 달라지는지 보여 준다._

## 사진 11장의 정량 비교에서 본 품질과 장면당 비용

평가에는 실내·실외와 실제·합성 장면을 포함한 단일 이미지 32장을 사용했다. 표 1의 정량 비교는 이 중 RealmDreamer에서 가져온 11장을 대상으로 한다. 기하 정확도는 TSED로, 입력 사진에 대한 충실도는 PSNR로 평가했다. 렌더링에는 VLM 기반 이미지 품질 평가(VLM-IQA)를 사용했다. 표 1의 LLaVA, InternVL, Qwen2.5-VL 점수는 각 모델이 평가한 노이즈 억제, 경계 선명도, 구조, 세부 명료도, 전체 품질의 다섯 항목을 평균한 값이다. 저자들은 GenWarp, MVGenMaster, SEVA의 공식 구현을 실행했고, CAT3D와 RealmDreamer는 프로젝트 페이지의 결과를 사용했다.

| 방법 | 단일 시점 재구성 과제 학습 필요 | TSED | LLaVA | InternVL | Qwen2.5-VL | PSNR | 장면당 시간(분) / GPU |
|---|---|---:|---:|---:|---:|---:|---|
| RealmDreamer | 예 | 0.706 | 0.513 | 0.695 | 0.601 | 15.2 | 약 150 / A10 1장(24G) |
| CAT3D | 예 | 0.822 | 0.684 | **0.806** | 0.870 | — | 약 1 / A100 16장(각 80G) |
| MVGenMaster | 예 | 0.801 | 0.655 | 0.774 | 0.849 | 24.5 | 약 4 / 4090 1장(24G) |
| SEVA | 예 | 0.789 | 0.632 | 0.766 | 0.779 | 23.9 | 약 5 / 4090 1장(24G) |
| VistaDream | 아니요 | **0.846** | **0.718** | 0.798 | **0.874** | **26.6** | 약 7 / 4090 1장(24G) |

VistaDream은 TSED와 보고된 PSNR에서 가장 높은 값을 기록했다. 렌더링 품질은 LLaVA와 Qwen2.5-VL에서 VistaDream이 가장 높았고, InternVL에서는 CAT3D가 앞섰다. CAT3D의 장면당 시간은 표에서 가장 짧으며 GPU 구성은 A100 16장이다. 4090 한 장을 사용한 행끼리 보면 VistaDream의 장면당 시간은 MVGenMaster와 SEVA보다 길었다.

그림 4의 정성 비교에서 RealmDreamer와 GenWarp는 구조가 뒤틀리거나 노이즈가 남는 사례를 보였다. MVGenMaster와 SEVA의 일부 뷰에서도 흐림과 왜곡이 보인다. CAT3D와 VistaDream의 거실 비교에서는 두 방법 모두 새 시점에 걸쳐 소파와 테이블을 일관되게 렌더링했다. GenWarp와 비교한 주방 사례에서는 VistaDream 렌더링의 탁자와 의자 경계가 더 뚜렷하다.

![VistaDream과 비교 방법들의 새 시점 렌더링](/assets/img/posts/vistadream-sampling-multiview-consistent-images/figure4.jpg){: w="700" }
_그림 4. 입력 이미지와 방법별 새 시점 렌더링을 나란히 보여 준다. 일부 비교에서는 세 번째 결과 패널을 RGB 렌더링과 깊이 맵으로 나눠 표시한다._

## SDS와 MCS의 정련 비교 및 Realm-DP·InstantSplat 적용

초기 필드와 MCS 정련을 비교한 예에서는 복잡한 영역의 흐트러진 구조와 뒤틀린 물체 경계가 줄었다. 저자들은 시점 간 일관성을 맞추는 과정에서 일부 세부가 다소 흐려질 수 있다고 보고한다.

![초기 가우시안 필드와 MCS 정련 이후의 렌더링 비교](/assets/img/posts/vistadream-sampling-multiview-consistent-images/figure5.jpg){: w="800" }
_그림 5. 빨간 상자는 초기 필드에서 흐트러졌던 물체 경계와 복잡한 영역을 정련 전후에 짚어 준다._

DreamFusion 계열의 점수 증류 샘플링(Score Distillation Sampling, SDS) 정련은 최적화 단계마다 한 시점의 렌더링에서 얻은 한 단계 확산 예측으로 3D 장면을 갱신한다. 저자들은 반복마다 생성 내용이 달라지면 여러 예측을 하나의 장면에 맞추는 과정에서 결과가 평균화되어 흐릿해질 수 있다고 설명한다. MCS는 같은 역확산 단계의 여러 뷰에 공통 기하를 반영한다. 그림 6의 MCS 결과에서는 차량 윤곽과 수풀의 질감이 SDS 결과보다 선명하다.

![SDS와 MCS로 각각 정련한 가우시안 장면의 렌더링](/assets/img/posts/vistadream-sampling-multiview-consistent-images/figure6.jpg){: w="800" }
_그림 6. 위는 SDS, 아래는 MCS 결과다. 확대 영역에서 물체의 윤곽과 질감을 비교할 수 있다._

저자들은 단일 시점 방법인 Realm-DP와 희소 시점 방법인 InstantSplat의 가우시안 필드에도 MCS를 적용했다. Realm-DP는 RealmDreamer의 깊이 추정에 Depth-Pro를 사용한 구성이다. 표 2는 두 구성의 MCS 적용 전후 렌더링을 LLaVA로 평가한 결과다.

| 방법 | 노이즈 억제 ↑ | 경계 선명도 ↑ | 구조 ↑ | 세부 명료도 ↑ | 전체 품질 ↑ |
|---|---:|---:|---:|---:|---:|
| Realm-DP | 0.81 | 0.16 | 0.47 | 0.86 | 0.56 |
| Realm-DP + MCS | 0.84 | 0.21 | 0.52 | 0.90 | 0.64 |
| InstantSplat | 0.39 | 0.09 | 0.34 | 0.83 | 0.41 |
| InstantSplat + MCS | 0.57 | 0.30 | 0.59 | 0.88 | 0.59 |

다섯 항목의 절대 점수 증가분을 평균하면 Realm-DP는 0.05, InstantSplat은 약 0.17이다. Realm-DP는 전체 품질에서, InstantSplat은 구조에서 가장 큰 상승을 보였다.

![InstantSplat의 희소 시점 재구성을 MCS로 정련한 결과](/assets/img/posts/vistadream-sampling-multiview-consistent-images/figure7.jpg){: w="700" }
_그림 7. 왼쪽의 InstantSplat 결과와 오른쪽의 MCS 적용 결과를 비교하면 탁자 다리와 책상 위 물체 주변의 왜곡이 줄어든다._
