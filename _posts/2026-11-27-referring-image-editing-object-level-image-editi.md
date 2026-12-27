---
title: "Referring Image Editing: Object-level Image Editing via Referring Expressions"
seo_title: "ReferDiffusion 논문 리뷰: 말로 지목한 객체만 편집하기"
date: 2026-11-27 09:20:27 +0900
permalink: /posts/referring-image-editing-object-level-image-editi/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-editing, latent-diffusion, referring-expressions, cross-attention]
description: "ReferDiffusion은 자연어 지시에서 편집할 객체와 편집 목표를 구분해 잠재 확산 모델의 조건으로 사용한다. RefCOCO-Edit에서 대상 선택, 전경 편집, 배경 보존을 어떻게 평가했는지 살펴본다."
related: [instructpix2pix]
paper:
  authors: "Chang Liu, Xiangtai Li, Henghui Ding"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Fudan University", "Nanyang Technological University", "A*STAR"]
---

## 선수의 윤곽과 트럭을 그릴 영역

사진에 소가 여러 마리 있을 때 “뒤쪽 소를 판다로 바꿔”라는 지시를 처리하려면 먼저 어느 소를 가리키는지 알아야 한다. 그다음 판다의 형태에 맞게 주변을 다시 그리면서 편집과 무관한 부분을 보존해야 한다. 이 논문은 이 과제를 지칭 표현 기반 이미지 편집(Referring Image Editing, RIE)으로 정의한다. 제안 모델인 ReferDiffusion은 원본 객체를 가리키는 정보와 원하는 변경을 별개의 임베딩으로 만들어 잠재 확산에 사용한다.

지칭 표현 분할(Referring Expression Segmentation, RES)은 “맨 오른쪽 선수” 같은 표현을 이미지 속 특정 객체의 마스크에 대응시킨다. 이 마스크를 인페인팅의 편집 경계로 고정하면 대상을 정확히 찾더라도 새 객체의 형태가 제약된다. 그림 3에서 선수의 마스크를 사용한 인페인팅은 트럭을 좁은 영역 안에 그린다. RIE 결과에서는 트럭이 선수의 기존 윤곽보다 넓은 영역을 차지한다.

![맨 오른쪽 선수를 트럭으로 바꾸는 RIE와 분할 후 인페인팅의 비교](/assets/img/posts/referring-image-editing-object-level-image-editi/figure3.jpg){: w="800" }
_그림 3. 왼쪽부터 편집 대상이 표시된 원본, 분할 후 인페인팅 결과, 지칭 표현 기반 편집 결과._

RIE의 입력은 원본 이미지 $I_s$와 프롬프트 $\mathcal P$이고, 출력은 편집 이미지 $I_e$다. 프롬프트에는 원본 객체를 지정하는 지칭 구절 $\mathcal P_r$과 원하는 변경을 설명하는 편집 구절 $\mathcal P_e$가 한 문장으로 들어간다. 모델은 이 문장과 이미지를 받아 대상을 식별하고 편집한다. 편집 범위는 새 객체의 형태와 장면에 따라 원본 객체의 분할 마스크 밖으로도 확장할 수 있다.

## RefCOCO-Edit의 원본 객체 마스크와 편집 영역 마스크

RefCOCO-Edit은 RefCOCO에서 고른 이미지 400장으로 구성되며, 대부분의 이미지에 편집 샘플이 두 개 이상 있다. 주석 작업자는 장면에서 유일하게 두드러지는 객체를 편집 대상으로 삼지 않는다. 대상과 의미 범주가 같거나 색·형태 등 시각적 특징이 비슷한 다른 객체가 있어야 한다. 비슷한 객체가 함께 있으면 어느 쪽을 편집할지 결정하는 데 위치나 관계를 나타내는 표현이 중요해진다.

각 샘플에는 원본 이미지 $I_s$, 프롬프트 $\mathcal P$, 참조 편집 이미지 $I_e$, 원본 객체 마스크 $M$, 참조 이미지의 대략적인 편집 영역을 나타내는 마스크 $M_e$가 들어 있다. 프롬프트에는 각 구절에 속하는 단어도 표시한다. $M$은 모델이 원본 객체의 위치를 학습하는 데 쓰인다. $M_e$는 영역 제어 손실에 쓰이며 평가에서 전경과 배경을 구분하는 기준이 된다.

참조 이미지는 객체 합성, 수동으로 영역을 지정한 편집, 객체 제거용 인페인팅으로 만든다. 저자들은 합성에 Paint-by-Example을, 영역 편집과 인페인팅에 Blended Latent Diffusion을 사용했다. 대규모 언어 모델로 프롬프트 표현을 다양화했고, 사람이 프롬프트와 참조 편집 결과를 검토했다.

## 이미지와 편집 조건을 사용하는 잡음 예측

ReferDiffusion의 확산 U-Net은 인코더 $\mathcal E$로 잠재 공간에 옮긴 이미지 조건 $\mathcal E(\mathbf c_I)$와 영역 임베더 모듈(Region-Embedder Module, REM)이 만든 조건 $\mathbf c$를 받는다. 시점 $t$에서 잡음이 섞인 잠재 변수 $\mathbf z_t$를 받아 그 안의 잡음을 예측한다. 논문은 두 조건에 분류기 없는 가이던스(classifier-free guidance)를 적용하며, 잡음 예측의 학습 목적함수를 다음과 같이 제시한다.

$$
\mathcal L=
\mathbb E_{\mathcal E(x),\,\mathbf c_I,\,\mathbf c,\,\epsilon\sim\mathcal N(0,1),\,t}
\left[\left\|\epsilon-\epsilon_\theta(\mathbf z_t,t,\mathcal E(\mathbf c_I),\mathbf c)\right\|_2^2\right].
\tag{1}
$$

$\mathcal E(x)$는 데이터의 잠재 표현이고, $\epsilon$은 표준 정규분포에서 뽑아 섞은 잡음이다. U-Net $\epsilon_\theta$는 두 조건과 시점이 주어졌을 때 예측 잡음과 실제로 섞은 잡음 사이의 제곱 오차를 줄이도록 학습한다. 추론에서는 $\mathbf z_T$에서 $\mathbf z_0$까지 반복적으로 잡음을 제거하고, 디코더 $\mathcal D$가 최종 잠재 표현을 편집 이미지로 복원한다.

![ReferDiffusion에서 이미지와 프롬프트가 확산 U-Net에 전달되는 경로](/assets/img/posts/referring-image-editing-object-level-image-editi/figure4.png){: w="800" }
_그림 4. REM은 원본 이미지와 프롬프트에서 얻은 특징을 결합해 반복적인 잡음 제거에 쓰이는 조건을 만든다._

## REM의 객체 마스크 예측과 조건 융합

REM은 인코딩된 원본 이미지 특징 $F_s\in\mathbb R^{H\times W\times C_e}$와 전체 프롬프트 특징 $F_{\mathcal P}\in\mathbb R^{N_e\times C_e}$를 받는다. $H,W$는 이미지 특징의 높이와 너비, $C_e$는 채널 수, $N_e$는 CLIP의 토큰 수다.

편집 추출기는 $F_{\mathcal P}$에 자기 어텐션을 적용한 뒤 토큰 축을 평균해 편집 임베딩 $\mathbf e_e$를 만든다. 학습에서는 $\mathcal P_e$에 속한 토큰 특징의 평균을 지도 신호로 사용한다. 뒤쪽 소를 판다로 바꾸는 지시에서는 판다를 나타내는 구절이 이 경로의 지도 신호가 된다.

지칭 추출기도 자기 어텐션과 평균 풀링을 거쳐 $F_{er}\in\mathbb R^{1\times C_e}$를 만든다. 이 특징을 다층 퍼셉트론(MLP)에 통과시켜 이미지 특징에 적용할 채널 필터로 사용한다. 논문의 원본 객체 마스크 예측식은 다음과 같다.

$$
\hat M=F_s\,\operatorname{MLP}(F_{er})^\top
$$

필터를 $a=\operatorname{MLP}(F_{er})$라고 두면, 위 식은 각 공간 위치에서 필터와 이미지 특징의 채널별 내적을 구하는 연산으로 풀어 쓸 수 있다.

$$
\hat M_{i,j}=\sum_{k=1}^{C_e}(F_s)_{i,j,k}\,a_{1,k},
\qquad 1\le i\le H,\quad 1\le j\le W
$$

채널만 합산하므로 원본 객체 마스크 $M$으로 감독할 위치별 예측값이 남는다. REM은 예측 마스크 $\hat M$을 사용해 이미지 특징을 집계하고 원본 객체의 시각 임베딩 $\mathbf e_v$를 얻는다. 별도의 MLP는 $F_{er}$에서 지칭 임베딩 $\mathbf e_r$을 만든다.

마지막 교차 어텐션의 쿼리는 $F_{\mathcal P}$다. 키와 값에는 $F_{\mathcal P}$와 $\mathbf e_v,\mathbf e_r,\mathbf e_e$를 토큰 축으로 이어 붙인 시퀀스를 넣는다. 이렇게 만든 조건 $\mathbf c$는 전체 문장에 원본 객체의 시각 특징, 지칭 위치, 편집 목표를 함께 반영한다.

![문장 특징과 이미지 특징에서 세 임베딩을 만드는 REM 구조](/assets/img/posts/referring-image-editing-object-level-image-editi/figure5.png){: w="800" }
_그림 5. 지칭 경로에서 예측한 객체 마스크는 시각 특징 집계에 쓰이고, 편집 경로는 편집 구절의 특징을 복원하도록 학습한다._

## 영역 제어 손실의 마스크 적용 범위

영역 제어 손실(Region-Control Loss, RCL)은 참조 편집 영역 마스크 $M_e$를 사용한다. 저자들은 확산의 각 단계에서 편집 영역 밖의 잠재 표현을 유지하도록 감독한다고 설명한다. 식 (2)에서 $\mathbf z'_0$는 잡음이 없는 이미지 잠재 표현, $\operatorname{sg}$는 해당 항으로 흐르는 기울기를 차단하는 연산, $\odot$는 원소별 곱이다. 논문에 인쇄된 식은 다음과 같다.

$$
L_r=\left\|\mathbf z_t-\operatorname{sg}[\mathbf z'_0]\odot(\mathbb{1}-M_e)\right\|_1.
\tag{2}
$$

인쇄된 식에서 $\mathbb{1}-M_e$는 기준 잠재 표현 항에만 곱해진다. $M_e=1$을 대입하면 해당 위치의 기준 항이 0이 되고 $\mathbf z_t$는 $L_1$ 노름 안에 남는다. 편집 영역 밖을 감독한다는 설명과 인쇄된 식만으로 실제 구현의 마스킹 범위를 특정하기는 어렵다.

## 색으로 가린 객체의 복원에서 실제 장면 편집으로

첫 단계는 지칭 표현 분할 샘플을 복원 문제로 바꾼다. 원본 객체 마스크를 확장해 임의의 색으로 채우고 지칭 표현에서 객체 이름을 뽑는다. “오른쪽 샌드위치”에서 샌드위치를 뽑았다면, 해당 부분을 파란색으로 가린 이미지와 “파란 마스크에 샌드위치를 그려”라는 프롬프트로 원래 내용을 복원하도록 학습한다. 무작위 자르기, 뒤집기, 언어 모델을 이용한 문장 바꿔쓰기로 샘플을 다양화한다. 색으로 표시한 영역은 쉽게 찾을 수 있으므로, 이 자기지도 단계는 지정 영역을 채우면서 주변을 보존하는 학습에 집중한다.

![지칭 표현 분할 샘플을 색 마스크 복원 문제로 바꾸는 과정](/assets/img/posts/referring-image-editing-object-level-image-editi/figure6.png){: w="700" }
_그림 6. 분할 샘플을 증강한 뒤 원본 객체를 색으로 가린다. 가린 이미지로부터 가리기 전의 이미지를 복원하도록 학습한다._

두 번째 단계는 RefCOCO-Edit의 참조 편집 이미지와 주석을 사용한 완전 지도 학습이다. 모델은 실제 장면에서 자연어가 가리키는 객체를 찾아 그 객체에 편집을 적용하는 전 과정을 학습한다. 논문은 Stable Diffusion v1.5를 기반으로 [InstructPix2Pix](/posts/instructpix2pix/)의 편집 모델과 학습 설정을 활용한다. 저자들은 학습 이미지 크기를 $480\times480$, 학습률을 $5\times10^{-5}$로 고정하고 NVIDIA V100 GPU 8대로 2일간 학습했다. 추론에는 DDIM 샘플러를 사용해 50스텝을 실행했다.

## RefCOCO-Edit에서의 전경 유사도와 배경 보존

편집 지시가 새 객체의 색이나 형태를 세세하게 정하지 않으면 참조 이미지와 전경 픽셀이 달라도 유효한 편집일 수 있다. 논문은 참조 편집 마스크 $M_e$로 전경과 배경을 구분하고 전체 이미지의 미적 품질(AP), 배경의 $L_2$ 점수($L2_{\mathrm{bg}}$), 전경 CLIP 유사도($\mathrm{CLIP\text{-}Sim}_{\mathrm{fg}}$)를 보고한다. §5.2는 전경 CLIP 유사도를 편집된 영역과 프롬프트의 지칭 구절 $\mathcal P_r$ 사이의 유사도로 정의한다.

영역 기반 비교 모델인 Blend Diffusion에는 정답 원본 객체 마스크 $M$과 편집 구절 $\mathcal P_e$를 제공했다. 이 모델의 배경 점수는 집계에서 제외했다. 저자들은 일부 지시 기반 모델의 프롬프트 끝에 다른 픽셀을 유지하라는 문구를 붙였고, 기본 설정과 무작위 시드를 사용하는 자동화된 비교 절차를 적용했다.

_표 1. RefCOCO-Edit에서 편집 모델 비교._

| 모델 | AP ↑ | 배경 $L_2$ ↓ | 전경 CLIP 유사도 ↑ |
|---|---:|---:|---:|
| _영역 기반 편집_ | | | |
| Blend Diffusion | 4.47 | — | 23.40 |
| _일반 지시 기반 편집_ | | | |
| InstructPix2Pix | 4.58 | 0.031 | 23.72 |
| InstructDiffusion | 4.50 | 0.044 | 24.07 |
| MagicBrush | **4.62** | 0.034 | 24.32 |
| **ReferDiffusion** | 4.60 | **0.028** | **25.06** |

ReferDiffusion은 배경 점수가 집계된 모델 가운데 오차가 가장 낮았고, 전경 유사도가 가장 높았다. 미적 품질 점수는 MagicBrush가 가장 높았다.

### REM·RCL·자기지도 학습을 차례로 추가한 결과

구성 요소 비교의 출발점은 RefCOCO-Edit으로 미세조정한 InstructPix2Pix다. 표 1의 비교 행과 학습 조건이 다르다.

_표 2. ReferDiffusion의 구성 요소 비교._

| 구성 | AP ↑ | 배경 $L_2$ ↓ | 전경 CLIP 유사도 ↑ |
|---|---:|---:|---:|
| 미세조정 | 4.56 | 0.049 | 24.28 |
| + REM | 4.64 | 0.032 | 24.17 |
| + RCL | 4.58 | 0.026 | 24.72 |
| **+ 자기지도 학습** | 4.60 | 0.028 | 25.06 |

REM을 추가하면 배경 오차는 0.049에서 0.032로 줄고, 전경 유사도는 24.28에서 24.17로 내려간다. RCL까지 추가한 구성은 배경 오차가 가장 낮다. 자기지도를 포함한 최종 구성은 전경 유사도가 가장 높으며 배경 오차는 직전 구성보다 0.002 커진다.

## 교체 결과와 지칭 구절에 따른 편집 위치

그림 7(a)에서 접시 위 샌드위치를 케이크로 바꾸라는 지시에 ReferDiffusion은 샌드위치가 놓인 자리에 케이크를 그렸다. InstructPix2Pix의 결과에는 원래 샌드위치가 남아 있고, MagicBrush는 주변의 그릇과 음식 배치까지 바꿨다. 샌드위치를 버거로 바꾸는 그림 7(b)에서는 비교 모델들이 같은 음식 영역을 편집했지만, InstructDiffusion과 InstructPix2Pix의 결과에는 샌드위치와 버거의 특징이 섞여 남았다. 대상 선택과 교체 결과의 품질이 서로 다른 지점에서 어긋날 수 있음을 보여 주는 예들이다.

지칭 능력을 살펴본 그림 8에서는 편집 목표를 고정하고 대상을 가리키는 구절만 바꿨다. 같은 이미지에서 파스타와 샐러드 중 어느 쪽을 피자로 바꿀지 달리 지시하자 ReferDiffusion의 편집 위치도 달라졌다. 생일 케이크를 놓을 접시를 왼쪽과 가운데로 달리 지정한 예에서도 위치가 바뀌었다.

![접시의 위치와 음식 이름을 바꿨을 때 편집 대상을 비교한 예시](/assets/img/posts/referring-image-editing-object-level-image-editi/figure8.jpg){: w="700" }
_그림 8. 위는 케이크를 놓을 접시의 위치를, 아래는 피자로 바꿀 음식의 이름을 바꾼 결과다._

### 사용자 평가의 이미지 품질과 프롬프트 일치도

사용자 평가에서는 참가자 50명에게 원본 이미지, 편집 프롬프트, 모델별 편집 결과를 보여 줬다. 참가자들은 이미지 품질과 프롬프트 일치도를 각각 1점에서 5점으로 평가했다.

_표 3. 사용자 평가의 항목별 평균._

| 모델 | 이미지 품질 ↑ | 프롬프트 일치도 ↑ |
|---|---:|---:|
| InstructPix2Pix | 3.09 | 3.02 |
| InstructDiffusion | **3.14** | 3.15 |
| MagicBrush | 3.11 | 3.27 |
| **ReferDiffusion** | 3.12 | **3.63** |

ReferDiffusion은 이미지 품질에서 InstructDiffusion에 근접했고, 프롬프트 일치도에서는 비교 모델 가운데 가장 높은 평균을 받았다.

## 여러 객체의 관계를 읽어야 할 때 남는 실패

저자들은 긴 프롬프트를 처리하거나 여러 객체의 복잡한 관계를 해석해야 할 때 ReferDiffusion의 대상 식별 능력이 전문 지칭 표현 분할 모델보다 제한적이라고 설명한다. 그림 9(a)에서는 여행 가방 위의 비닐봉지를 배낭으로 바꾸라는 지시에도 비닐봉지가 남아 있다. 저자들은 생성 품질 역시 기반 확산 모델과 합성 학습 데이터에 영향을 받으며, 복잡한 장면에서는 편집 결과가 부자연스러울 수 있다고 설명한다.

![여행 가방 위 비닐봉지와 위쪽의 갈색 개를 편집하도록 지시한 실패 사례](/assets/img/posts/referring-image-editing-object-level-image-editi/figure9.jpg){: w="800" }
_그림 9. 왼쪽은 여행 가방 위 비닐봉지를 배낭으로, 오른쪽은 위쪽의 갈색 개를 고양이로 바꾸라는 지시에 대한 실패 사례다._
