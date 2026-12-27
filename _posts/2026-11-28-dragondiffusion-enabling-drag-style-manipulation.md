---
title: "DRAGONDIFFUSION: ENABLING DRAG-STYLE MANIPULATION ON DIFFUSION MODELS"
seo_title: "DragonDiffusion 논문 리뷰: 확산 모델에서 드래그로 이미지 편집"
date: 2026-11-28 14:02:03 +0900
permalink: /posts/dragondiffusion-enabling-drag-style-manipulation/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-model, image-editing, feature-correspondence, attention]
description: "DragonDiffusion은 사전학습된 확산 모델의 이미지 특징 대응을 기울기 가이드로 바꾸고, DDIM 역변환에서 저장한 키와 값으로 편집 결과의 시각적 일관성을 높인다. 편집 에너지와 시각 교차 어텐션의 역할을 얼굴 편집 비교와 객체 이동 실험으로 살펴본다."
related: [ddim, drag-your-gan-interactive-point-based-manipulati]
paper:
  authors: "Chong Mou, Xintao Wang, Jiechong Song, Ying Shan, Jian Zhang"
  venue: "ICLR 2024"
  presentation: "Spotlight"
  institutions: ["Peking University", "Tencent"]
  arxiv: "https://arxiv.org/abs/2307.02421v2"
---

## 이미지 특징 대응과 DDIM 역변환

이미지에서 컵을 옮기려면 새 위치에 컵을 만들고, 원래 자리를 채우고, 컵의 외형과 주변 장면을 유지해야 한다. DragonDiffusion은 이 요구를 사전학습된 확산 모델의 이미지 특징 간 대응(feature correspondence)으로 표현한다. 이동과 보존에 필요한 조건은 샘플링 중 기울기로 전달하고, 원본과 참조 이미지의 시각 정보는 DDIM 역변환(inversion)에서 저장한 어텐션(attention)의 키와 값으로 전달한다. [DragonDiffusion 프로젝트 페이지](https://mc-e.github.io/project/DragonDiffusion/)

[DragGAN](/posts/drag-your-gan-interactive-point-based-manipulati/)은 StyleGAN의 잠재 공간에서 시작점과 도착점을 대응시켜 정밀한 위치 제어를 구현했다. 확산 모델의 Self-guidance는 텍스트와 이미지 사이의 어텐션으로 객체의 위치와 크기를 추정하고, 그 속성을 바꾸는 기울기를 계산한다. 객체가 여럿인 장면에서는 프롬프트로 편집할 객체와 위치를 특정하기 어렵다. DragonDiffusion은 확산 U-Net의 중간 이미지 특징이 의미상 유사한 지점을 대응시킬 수 있다는 DIFT의 관찰에서 출발한다. 같은 시기의 DragDiffusion은 LoRA로 원본과의 일관성을 높이고 특정 스텝의 잠재를 최적화한다. DragonDiffusion은 사전학습 가중치를 고정한 채 샘플링 경로에 편집 조건을 넣는다.

원본 이미지 $x_0$를 인코딩한 뒤 [DDIM](/posts/ddim/)으로 역변환하면 편집 샘플링의 시작점 $z_T^{\mathrm{gen}}$을 얻는다. 역변환이 근사이므로, 이 시작점에서 다시 생성한 중간 상태는 역변환 중의 상태와 달라질 수 있다. 메모리 뱅크(memory bank)는 역변환의 각 스텝 $t$에서 원본 잠재 $z_t^{\mathrm{gud}}$와 U-Net 디코더 자기 어텐션의 키 $K_t^{\mathrm{gud}}$, 값 $V_t^{\mathrm{gud}}$를 저장한다. 외형 교체와 객체 붙여넣기에는 참조 이미지도 역변환해 $z_t^{\mathrm{ref}},K_t^{\mathrm{ref}},V_t^{\mathrm{ref}}$를 같은 방식으로 저장한다.

![DDIM 역변환과 메모리 뱅크를 거쳐 컵의 외형을 교체하거나 위치를 옮기는 과정](/assets/img/posts/dragondiffusion-enabling-drag-style-manipulation/figure1.jpg){: w="800" }
_그림 1. 저장한 잠재에서 기울기 가이드에 쓸 특징을 추출하고, 저장한 키와 값은 시각 교차 어텐션에 직접 넣는다._

## 위치별 특징 대응과 영역 평균으로 정의한 편집 에너지

편집 중인 스텝 $t$에서 U-Net 디코더의 동일한 블록으로 생성 잠재 $z_t^{\mathrm{gen}}$의 특징 $F_t^{\mathrm{gen}}$과 저장된 원본 잠재 $z_t^{\mathrm{gud}}$의 특징 $F_t^{\mathrm{gud}}$를 얻는다. 이진 마스크 $m^{\mathrm{gen}}$은 생성 결과의 편집 위치를 지정하고, $m^{\mathrm{gud}}$는 그 위치에 대응시킬 원본 또는 참조 이미지의 영역을 지정한다. $m^{\mathrm{share}}$는 원본과 일치시킬 영역이다. $F[m]$은 특징 맵에서 마스크가 선택한 위치의 특징을 뜻한다.

위치를 세밀하게 맞출 때는 생성 영역과 원본 영역의 대응 위치를 같은 순서로 놓고 코사인 유사도(cosine similarity)를 계산한다. 논문은 $\operatorname{sg}$를 기울기 클리핑(gradient clipping) 연산으로 설명한다.

$$
S_{\mathrm{local}}\!\left(F_t^{\mathrm{gen}},m^{\mathrm{gen}},F_t^{\mathrm{gud}},m^{\mathrm{gud}}\right)
=
0.5\cos\!\left(
F_t^{\mathrm{gen}}[m^{\mathrm{gen}}],
\operatorname{sg}\!\left(F_t^{\mathrm{gud}}[m^{\mathrm{gud}}]\right)
\right)+0.5.
\tag{3}
$$

전역 유사도는 각 영역의 공간 축에서 특징을 합하고 선택한 위치 수로 나눈 뒤, 두 평균 특징 벡터를 비교한다. 평균을 취하면 특징의 개별 위치가 사라지므로, 참조 객체의 위치별 배치까지 맞출 필요가 없는 외형 교체에 이 유사도를 쓴다.

$$
S_{\mathrm{global}}\!\left(F_t^{\mathrm{gen}},m^{\mathrm{gen}},F_t^{\mathrm{gud}},m^{\mathrm{gud}}\right)
=
0.5\cos\!\left(
\frac{\sum F_t^{\mathrm{gen}}[m^{\mathrm{gen}}]}{\sum m^{\mathrm{gen}}},
\operatorname{sg}\!\left(
\frac{\sum F_t^{\mathrm{gud}}[m^{\mathrm{gud}}]}{\sum m^{\mathrm{gud}}}
\right)
\right)+0.5.
\tag{4}
$$

두 식의 $0.5\cos(\cdot)+0.5$는 코사인 유사도의 범위를 $[-1,1]$에서 $[0,1]$로 옮긴다. 식 (4)에서 각 마스크는 하나 이상의 위치를 선택해야 평균의 분모가 양수가 된다. 코사인 유사도를 계산하려면 비교하는 벡터의 노름도 양수여야 한다.

편집 에너지에는 작업에 맞는 유사도를 넣는다. 보존 에너지는 원본과 생성 결과의 같은 위치를 비교하도록 양쪽에 $m^{\mathrm{share}}$를 적용한다.

$$
E_{\mathrm{edit}}
=
\frac{1}{\alpha+\beta S(F_t^{\mathrm{gen}},m^{\mathrm{gen}},F_t^{\mathrm{gud}},m^{\mathrm{gud}})},
\qquad S\in\{S_{\mathrm{local}},S_{\mathrm{global}}\}.
\tag{5}
$$

$$
E_{\mathrm{content}}
=
\frac{1}{\alpha+\beta S_{\mathrm{local}}(F_t^{\mathrm{gen}},m^{\mathrm{share}},F_t^{\mathrm{gud}},m^{\mathrm{share}})}.
\tag{6}
$$

논문은 $\alpha=1$, $\beta=4$를 사용한다. 두 식의 공통 형태를 $S$에 대해 미분하면 $-\beta/(\alpha+\beta S)^2$이므로 유사도가 커질수록 에너지가 낮아진다. 편집, 보존, 작업별 추가 제약은 다음 가중합으로 묶는다.

$$
E=w_eE_{\mathrm{edit}}+w_cE_{\mathrm{content}}+w_oE_{\mathrm{opt}}.
\tag{7}
$$

$w_e,w_c,w_o$는 각 항의 상대적 비중을 조절하며 같은 편집 작업 안에서는 고정한다. $E_{\mathrm{opt}}$는 객체를 옮긴 뒤의 빈자리처럼 별도 제약이 필요한 경우에 사용한다.

## 객체 이동으로 비워진 영역의 인페인팅

객체를 옮길 때 보존 영역은 출발 마스크와 도착 마스크의 합집합 바깥이다. 편집 항은 도착 영역을 원본의 출발 영역과 대응시킨다. 출발 영역 가운데 도착 영역과 겹치지 않는 $m^{\mathrm{ipt}}=m^{\mathrm{gud}}\setminus m^{\mathrm{gen}}$는 생성 결과에서 두 항의 제약이 닿지 않는 영역이다. 논문의 그림 4에서는 두 항만 사용해 빵을 옮겼을 때 빵 일부가 원래 위치에 남았다.

논문은 빈자리가 닮아야 할 원본 영역을 $m^{\mathrm{ref}}$로 지정하고, 다음 에너지를 더한다.

$$
E_{\mathrm{opt}}
=
\frac{w_i}{\alpha+\beta S_{\mathrm{global}}(F_t^{\mathrm{gen}},m^{\mathrm{ipt}},F_t^{\mathrm{gud}},m^{\mathrm{ref}})}
+
S_{\mathrm{local}}(F_t^{\mathrm{gen}},m^{\mathrm{ipt}},F_t^{\mathrm{gud}},m^{\mathrm{ipt}}),
\qquad w_i=2.5.
\tag{9}
$$

첫 항은 빈자리의 평균 특징이 지정한 영역과 가까워지면 작아진다. 둘째 항은 빈자리와 그 자리에 있던 객체의 위치별 특징이 비슷해지면 커진다. 두 항을 함께 낮추면 빈자리를 지정 영역의 외형에 가깝게 채우면서 기존 객체의 흔적을 줄일 수 있다.

다른 편집에서는 같은 에너지 구조에 비교 영역과 참조 특징을 다르게 지정한다.

| 작업 | 마스크와 특징의 구성 |
|---|---|
| 객체 크기 조절 | 이동과 같은 에너지를 사용한다. 양의 배율 $\gamma$로 원본 마스크와 특징 맵을 보간한 뒤 객체 특징을 추출한다. 생성 마스크도 같은 배율로 조절한 뒤 중심에서 원래 마스크 크기의 창을 취한다. 축소해 비는 곳은 0으로 채운다. |
| 외형 교체 | 원본의 편집 객체와 참조 이미지의 같은 범주 객체를 지정한다. 편집 항은 생성 특징과 참조 특징 $F_t^{\mathrm{ref}}$의 전역 유사도를 사용하고, 보존 항은 생성 마스크 바깥에 적용한다. |
| 객체 붙여넣기 | 참조 이미지의 객체와 편집 이미지의 목표 영역을 대응시키고, 목표 마스크 바깥을 보존한다. 논문의 예에서 직접 복사한 객체는 주변과 경계가 뚜렷했고, DragonDiffusion으로 생성한 객체는 주변 장면과 더 자연스럽게 이어졌다. |
| 점 드래그 | 시작점과 도착점을 각각 중심으로 하는 $3\times3$ 패치를 대응시킨다. 사용자가 보존 영역을 지정한다. |

![객체 이동과 크기 조절, 외형 교체, 붙여넣기와 점 드래그 사례](/assets/img/posts/dragondiffusion-enabling-drag-style-manipulation/figure6.jpg){: w="800" }
_그림 6. 위쪽 두 행은 다섯 편집 작업의 결과를, 마지막 행은 연속 드래그와 연속 이동의 결과를 보여 준다._

## 생성 쿼리와 역변환에서 저장한 키·값의 교차 어텐션

시각 교차 어텐션(visual cross-attention)은 U-Net 디코더 자기 어텐션의 생성 쿼리(query)를 유지하고, 키와 값을 같은 스텝의 메모리 뱅크 항목으로 교체한다. 이미지 한 장을 편집할 때는 원본의 $K_t^{\mathrm{gud}},V_t^{\mathrm{gud}}$를 쓴다. 외형 교체와 붙여넣기에서는 원본과 참조의 키를 길이 축에서 연결하고, 값도 같은 순서로 연결한다.

$$
\operatorname{Att}(Q_t,K_t,V_t)
=
\operatorname{softmax}\!\left(\frac{Q_tK_t^\top}{\sqrt d}\right)V_t,
\qquad Q_t=Q_t^{\mathrm{gen}}.
\tag{10}
$$

생성 쿼리가 $N_q$개이고 저장된 키가 $N_k$개라면, $Q_tK_t^\top$은 $N_q\times N_k$ 점수 행렬이다. $d$는 쿼리와 키가 공유하는 내적 차원이다. 소프트맥스(softmax)는 생성 위치마다 키에 걸쳐 가중치를 만들고, 그 가중치로 대응하는 값 벡터를 합한다. 키와 값에서 이미지 연결 순서를 맞추면 각 키에 배정된 가중치가 해당 값에 적용된다.

## 디코더 2·3번 블록의 기울기와 DDIM 샘플링

저자들은 디코더의 블록별 특징을 비교하기 위해 시작 잠재를 가우시안 잡음으로 초기화하고, 전체 이미지를 보존 영역으로 지정해 보존 에너지만으로 복원했다. 1번 블록의 특징은 원본을 세밀하게 복원하기에 추상적이었고, 4번 블록은 특징 대응이 약해 원본과 차이가 컸다. 2번 블록은 의미가 비슷한 장면을 만들었으나 세부 내용이 달랐고, 3번 블록은 위치와 저수준 특징을 반영했으나 결과가 흐렸다. DragonDiffusion은 두 중간 블록에서 기울기를 계산해 의미와 기하를 함께 제어한다.

식 (8)은 편집 위치와 보존 영역 $y=[m^{\mathrm{gen}},m^{\mathrm{share}}]$에 따른 조건 항을 기본 스코어에 더한다. 부록의 Algorithm 1에서는 메모리 뱅크의 키와 값을 사용해 노이즈 $\hat\epsilon_t$를 예측한 다음, 현재 생성 잠재 $z_t^{\mathrm{gen}}$에 대한 에너지 기울기에 계수 $\eta$를 곱해 예측값에 더한다.

```text
원본을 인코딩하고 DDIM 역변환으로 시작 잠재와 메모리 뱅크를 얻는다.
참조 이미지가 필요한 작업에서는 참조 이미지의 역변환 기록도 저장한다.

t = T, ..., 1
    같은 스텝의 원본 기록과 필요한 참조 기록을 읽는다.
    현재 잠재와 저장된 잠재에서 마스크 비교에 쓸 특징을 얻는다.
    저장한 키와 값을 사용해 현재 잠재의 노이즈를 예측한다.
    T − t < n이면 전체 에너지의 기울기로 노이즈 예측을 보정한다.
    DDIM으로 다음 잠재를 계산한다.

마지막 잠재를 디코딩한다.
```

저자들은 후반 스텝까지 기울기 가이드를 적용하면 질감 생성이 저해된다고 보고했다. 실험에서는 Stable Diffusion v1.5를 사용하고, DDIM 50스텝 중 처음 30스텝에 노이즈 예측을 기울기로 보정했다. $T$가 시작 스텝일 때 $T-t<n$이 이 보정 구간을 지정한다. 시각 교차 어텐션과 DDIM 잠재 갱신은 매 스텝 수행한다. 분류기 없는 가이드(classifier-free guidance)의 스케일은 5로 설정했다.

## 얼굴 키포인트 거리, FID, 준비·추론 시간

정량 비교에는 CelebA-HQ 훈련 집합에서 무작위로 뽑은 정렬 얼굴 800장을 사용했다. 연구진은 방법별 비교에서 고정 영역을 지정하지 않았다. 위치 정확도는 편집된 키포인트와 목표점 사이의 유클리드 거리로 평가했다. 편집 전 거리는 17점 조건에서 57.19, 68점 조건에서 36.36이었다. FID는 편집 결과 집합과 CelebA-HQ 훈련 집합 사이에서 계산했다.

준비·추론 시간은 $512\times512$ 이미지의 한 점을 드래그하는 별도 실험에서 NVIDIA A100과 Float32 정밀도로 측정했다. 준비 시간은 각 방법에서 필요한 역변환이나 모델 미세조정에 쓰인 시간이고, 추론 시간은 편집 결과를 생성하는 데 걸린 시간이다.

| 방법 | 준비 시간(초) ↓ | 추론 시간(초) ↓ | 비정렬 얼굴 편집 | 17점 거리 ↓ | 68점 거리 ↓ | 17점 FID ↓ | 68점 FID ↓ |
|---|---:|---:|:---:|---:|---:|---:|---:|
| UserControllableLT | **1.2** | **0.05** | ✗ | 32.32 | 24.15 | 51.20 | 50.32 |
| DragGAN | 52.40 | 6.71 | ✗ | **15.96** | **10.60** | 39.27 | 39.50 |
| DragDiffusion | 48.25 | 19.71 | ✓ | 22.95 | 17.32 | 38.06 | 36.55 |
| DragonDiffusion | 3.62 | 15.93 | ✓ | 18.51 | 13.94 | **35.75** | **34.58** |

_표 1. 정렬 얼굴의 키포인트 거리와 FID, 한 점 드래그의 준비·추론 시간, 비정렬 얼굴 편집 지원 여부._

17점과 68점 조건 모두에서 DragGAN의 키포인트 거리가 가장 작았고, DragonDiffusion의 FID가 가장 낮았다. 두 지표는 각각 목표점까지 남은 거리와 결과 집합의 분포 차이를 측정한다. DragonDiffusion은 DragGAN과 DragDiffusion보다 준비 시간이 짧았다. 추론 시간은 DragGAN보다 길고 DragDiffusion보다 짧았다.

정렬하지 않은 신체와 얼굴은 별도의 시각 비교에서 다뤘다. 저자들은 그림 8의 사례에서 DragGAN에 적용한 입력 정렬이 신체의 배경을 잘라내거나 얼굴 자세를 바꿀 수 있다고 지적했다.

부록에서는 개, 말, 자동차, 코끼리, 교회, 얼굴을 대상으로 드래그 결과를 비교했다. 이 비교에서 DragonDiffusion과 DragDiffusion은 각각 하나의 Stable Diffusion 기반 모델로 여러 범주를 다뤘다. 사용자 연구에서는 참가자 20명이 16개 이미지 그룹에서 DragGAN, DragDiffusion, DragonDiffusion을 평가했다. DragonDiffusion은 생성 품질 148표(46%), 원본 일관성 158표(49%), 편집 정확도 128표(40%)로 세 기준에서 각각 가장 많은 표를 받았다. 사용자 연구의 편집 정확도는 참가자의 선택을 집계한 결과이며, 표 1의 정확도는 키포인트 거리로 측정했다.

![DragGAN, DragDiffusion, DragonDiffusion의 생성 품질·원본 일관성·편집 정확도 투표 결과](/assets/img/posts/dragondiffusion-enabling-drag-style-manipulation/figure18.png){: w="800" }
_그림 18. 같은 이미지 그룹에서 세 편집 결과를 비교한 사용자 연구의 항목별 득표 분포._

## 객체 이동에서 시작 잠재, 보존 에너지, 시각 어텐션의 역할

객체 이동의 구성 요소 제거 실험에서 DDIM 역변환으로 얻은 시작점을 임의 초기화로 바꾸자 편집 결과가 원본에서 크게 벗어났다. $E_{\mathrm{content}}$를 빼자 손가락이 비틀리는 국소 왜곡이 나타났다. 시각 교차 어텐션을 빼자 이동한 컵의 외형이 원본의 컵과 달라졌다.

![컵 이동에서 역변환 시작점, 보존 에너지, 시각 교차 어텐션의 영향을 비교한 결과](/assets/img/posts/dragondiffusion-enabling-drag-style-manipulation/figure9.jpg){: w="800" }
_그림 9. 원본 이미지, 구성 요소를 하나씩 제외한 세 결과, 전체 방법을 적용한 결과를 왼쪽부터 보여 준다._

부록에서는 어텐션 가이드용 키와 값을 얻는 세 가지 방법을 비교했다. 저자들은 DDIM 역변환의 끝점에서 별도 생성 경로를 실행할 때 생긴 외형 차이를 근사 역변환의 오차로 설명했다. 널 텍스트 최적화(null-text optimization)를 추가한 사례는 원본에 더 가까운 결과를 보였다. 그림 12에서 기본 DDIM 역변환과 메모리 뱅크를 사용한 DDIM 역변환에는 각각 3.62초, 널 텍스트 역변환에는 180초가 표시됐다. 메모리 뱅크는 스텝별 잠재와 키·값을 저장해 가이드 정보를 다시 만드는 별도 생성 경로를 생략한다.
