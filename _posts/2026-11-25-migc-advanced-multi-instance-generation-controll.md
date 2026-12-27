---
title: "MIGC++: Advanced Multi-Instance Generation Controller for Image Synthesis"
seo_title: "MIGC++ 논문 리뷰: 여러 물체의 위치와 속성을 제어하는 이미지 생성"
date: 2026-11-25 09:47:55 +0900
permalink: /posts/migc-advanced-multi-instance-generation-controll/
categories:
  - AI
  - Paper Review
tags: [paper-review, stable-diffusion, cross-attention, layout-to-image, multimodal-generation]
description: "MIGC++는 인스턴스별 어텐션을 분리하고, 박스·마스크로 위치를, 텍스트·참조 이미지로 속성을 제어한다. 셰이더의 배치와 반복 편집의 상태 재사용을 살펴보고, COCO-MIG에서 개별 인스턴스의 성공률과 장면 전체의 성공률을 비교한다."
related: [ldm, multidiffusion]
paper:
  authors: "Dewei Zhou, You Li, Fan Ma, Zongxin Yang, and Yi Yang"
  venue: "IEEE TPAMI 2025"
  institutions: ["Zhejiang University", "Harvard University"]
  arxiv: "https://arxiv.org/abs/2407.02329v3"
  code: "https://github.com/limuloo/MIGC"
---

## 공유 교차 어텐션에서 속성이 섞이는 두 경로

보라색 모자를 쓴 고양이와 빨간 안경을 쓴 개를 한 장면에 요청하면, Stable Diffusion(SD)은 모자를 빨갛게 그리거나 개를 빠뜨릴 수 있다. 다중 인스턴스 생성(Multi-Instance Generation, MIG)은 전역 장면 설명에 더해 각 인스턴스의 위치와 속성을 지정하고, 생성 결과가 이 조건을 함께 충족하도록 요구한다.

논문은 **속성 누출(attribute leakage)**이 일어나는 경로를 두 곳에서 찾는다. SD의 텍스트 인코더가 전역 설명 $c$를 문맥화된 임베딩 $W_c=\mathrm{CLIP}_{\mathrm{text}}(c)$로 변환할 때, 앞에 등장한 빨간 안경의 설명이 뒤에 등장한 보라색 모자의 임베딩에 영향을 줄 수 있다. 교차 어텐션(cross-attention)에서는 이미지 특징의 각 위치가 공유 텍스트 토큰을 참조하므로, 개를 그리는 데 쓰일 특징이 고양이 위치에도 반영될 수 있다.

$X\in\mathbb R^{H\times W\times C}$는 U-Net 블록의 이미지 특징이다. $H,W$는 공간 크기이고 $C$는 채널 수다. 식 (1)의 쿼리 $Q_c$는 이미지 특징에서, 키 $K_c$와 값 $V_c$는 텍스트 임베딩에서 투영한다. $d$는 쿼리와 키의 내적 차원이다.

$$
R_c=\mathrm{CA}(X,c)
=\operatorname{Softmax}\left(\frac{Q_cK_c^\top}{\sqrt d}\right)V_c.
\tag{1}
$$

점수 행렬은 공간 위치 $HW$개를 행에, 조건 토큰을 열에 놓는다. 각 위치에서 조건 토큰 축으로 정규화한 뒤 값의 가중합을 구한다. 출력 $R_c$는 $X$와 같은 공간 및 채널 크기로 돌아와 $X$에 더해진다. 논문에서 **셰이딩(shading)**은 이처럼 조건을 이미지 특징에 반영하는 연산을 가리킨다.

GLIGEN과 InstanceDiffusion은 텍스트와 위치를 결합한 토큰을 추가하고 게이트가 있는 자기 어텐션(self-attention)으로 이미지 특징에 주입한다. 교차 어텐션 맵에서 레이아웃 손실을 계산해 샘플링을 유도하는 방식도 있다. MIGC는 각 인스턴스의 조건으로 셰이딩을 따로 계산하고, 장면의 배치를 반영한 템플릿과 함께 집계한다.

## 위치를 토큰과 마스크에 나눠 넣는 Instance Shader

Instance Shader에는 인스턴스별 특징을 만드는 Enhance Attention(EA), 장면의 배치를 반영한 템플릿을 만드는 Layout Attention(LA), 두 결과를 위치별로 가중합하는 Shading Aggregation Controller(SAC)가 들어간다.

### Enhance Attention의 위치 임베딩과 출력 마스크

같은 속성 텍스트를 두 인스턴스의 독립 조건으로 넣으면 위치 정보가 없는 교차 어텐션에서는 동일한 키와 값이 만들어진다. 두 인스턴스가 가깝거나 박스가 겹치면 셰이딩을 합치는 과정에서 하나로 뭉칠 수 있다. 저자들은 초기 노이즈가 지정 위치에서의 인스턴스 형성을 뒷받침하지 않을 때 사전학습된 교차 어텐션의 응답이 약해져 객체가 빠질 수 있다고 설명한다.

EA는 인스턴스 $i$의 속성 텍스트를 따로 인코딩해 $W_{\mathrm{text}}^i$를 얻는다. 박스 좌표 $\mathrm{box}_i=[x_1^i,y_1^i,x_2^i,y_2^i]$는 푸리에 임베딩과 MLP를 거쳐 $W_{\mathrm{pos}}^i$가 된다. 이 위치 임베딩은 같은 속성 텍스트를 받은 분기도 구분해 준다. 두 임베딩을 이어 붙인 $G_i$에서 학습 가능한 교차 어텐션의 키와 값을 얻는다.

$$
W_{\mathrm{pos}}^i
=\mathrm{MLP}\bigl(\mathrm{Fourier}(\mathrm{box}_i)\bigr).
\tag{3}
$$

$$
G_i=[W_{\mathrm{pos}}^i,W_{\mathrm{text}}^i].
\tag{4}
$$

EA의 쿼리는 이미지 특징 $X$에서 얻는다. 값의 가중합에 2차원 위치 맵 $M_i$를 곱해 인스턴스 분기의 출력 $R_{\mathrm{ea}}^i\in\mathbb R^{H\times W\times C}$를 지정 영역에 제한한다. MIGC의 위치 맵은 박스 내부가 1이고 외부가 0이다. 같은 위치의 마스크 값은 모든 채널에 적용한다.

$$
R_{\mathrm{ea}}^i
=\left[
\operatorname{Softmax}\left(
\frac{Q_{\mathrm{ea}}^i(K_{\mathrm{ea}}^i)^\top}{\sqrt d}
\right)V_{\mathrm{ea}}^i
\right]\cdot M_i.
\tag{5}
$$

### Layout Attention의 참조 범위와 SAC의 위치별 집계

LA는 $X$에서 쿼리·키·값을 모두 얻고, 레이아웃으로 위치 간 참조 범위를 제한한다. 식 (6)은 쿼리 위치 $p$와 키 위치 $q$가 하나 이상의 인스턴스 마스크를 공유하거나 둘 다 배경에 속할 때 참조를 허용한다. 배경 마스크는 인스턴스 마스크 합집합의 여집합이다. 겹치는 영역의 토큰은 자신이 속한 여러 마스크 중 하나를 공유하는 위치를 참조할 수 있다. LA의 출력 $R_{\mathrm{la}}$는 개별 인스턴스 특징을 한 장면으로 합칠 때 쓰는 템플릿이다.

SAC는 $n$개의 인스턴스 특징과 템플릿 하나를 쌓는다. $1\times1$ 합성곱으로 각 특징의 공간 점수를 만들고, 재배열한 점수를 합성곱 블록 어텐션 모듈(Convolutional Block Attention Module, CBAM)에 전달한다. 추론에서는 CBAM의 고정 채널 수 $N$에 맞춰 입력을 0으로 패딩한다. CBAM을 거친 뒤 실제 $n+1$개 분기의 점수를 꺼내 각 공간 위치에서 분기 축을 따라 소프트맥스를 적용한다. 최종 출력은 이 가중치로 합친 하나의 특징 맵이다.

$$
R_{\mathrm{inst}}
=\mathrm{SAC}(R_{\mathrm{ea}}^1,\ldots,R_{\mathrm{ea}}^n,R_{\mathrm{la}}),
\qquad R_{\mathrm{inst}}\in\mathbb R^{H\times W\times C}.
\tag{8}
$$

논문의 그림 21에서는 mid-block에서 지정 영역의 인스턴스 분기에 큰 가중치가 배정되고, 템플릿이 인스턴스와 배경을 연결한다. 박스가 겹치는 사례에서는 겹친 영역 안에서도 분기별 가중치가 달라지고, 마스크를 입력한 사례에서는 가중치 분포가 마스크 모양을 따른다.

## 마스크의 윤곽과 참조 이미지의 세부를 전달하는 두 분기

MIGC++의 Multimodal Enhance Attention(MEA)은 한 장면에서 인스턴스마다 속성을 텍스트 또는 참조 이미지로 지정할 수 있게 한다. 위치 임베딩을 만들 때는 두 위치 형식을 모두 박스로 표준화해 식 (3)의 Grounding MLP에 넣는다. 식 (5)의 출력에 곱하는 $M_i$는 입력이 지정한 영역에서 직접 만든다. 마스크 입력의 경우 위치 임베딩은 박스에서 얻고, 원래의 윤곽은 $M_i$에 보존한다. 텍스트와 이미지 속성에는 각각 별도의 교차 어텐션을 사용한다.

깊은 블록과 고노이즈 구간의 Instance Shader는 위치와 범주·색·형태 같은 큰 특징을 제어한다. 기본 교차 어텐션이 남은 블록에서는 바나나에 사과와 비슷한 세부가 들어가는 문제가 관찰됐다. MIGC++의 Refined Shader는 세부를 계산할 때도 전역 조건과 각 인스턴스의 셰이딩을 분리한다. 전역 설명 $c$에는 식 (1)을 적용한다. 인스턴스 속성 $\mathrm{attr}_i$가 텍스트면 같은 교차 어텐션을, 참조 이미지면 사전학습된 이미지 프로젝터(image projector)를 사용한다.

참조 이미지 $e$는 $\mathrm{CLIP}_{\mathrm{image}}$로 인코딩한 뒤 프로젝터를 거친다. 이미지에서 얻은 특징을 $K_e,V_e$로 투영하고, 쿼리 $Q_c$는 식 (1)과 공유한다. 인스턴스 분기에서는 모달리티에 따라 키와 값의 출처가 달라진다.

$$
R_e=\mathrm{IP}(X,e)
=\operatorname{Softmax}\left(\frac{Q_cK_e^\top}{\sqrt d}\right)V_e.
\tag{2}
$$

$$
R_{\mathrm{ref}}^i=
\begin{cases}
\mathrm{CA}(X,\mathrm{attr}_i), & \mathrm{attr}_i\text{가 텍스트일 때},\\
\mathrm{IP}(X,\mathrm{attr}_i), & \mathrm{attr}_i\text{가 참조 이미지일 때}.
\end{cases}
\tag{9}
$$

Refined Shader의 집계 점수는 지정 영역에서 $m_i=\alpha$, 영역 밖에서 $m_i=0$이다. 전역 분기의 점수 $m_c$는 모든 위치에서 $\beta$다. 각 위치에서 전역 분기와 인스턴스 분기 전체에 소프트맥스를 적용해 $\bar m_c,\bar m_1,\ldots,\bar m_n$을 얻고, 각 가중치를 해당 위치의 모든 특징 채널에 공통으로 곱한다. $R_{\mathrm{ref}}^c$는 전역 설명의 교차 어텐션 출력이다.

$$
R_{\mathrm{ref}}
=\bar m_c\cdot R_{\mathrm{ref}}^c
+\sum_{i=1}^{n}\bar m_i\cdot R_{\mathrm{ref}}^i.
\tag{10}
$$

식 (5)의 이진 마스크는 지정 영역 밖에서 해당 분기의 출력을 0으로 만든다. 식 (10)에서는 영역 밖의 점수 0도 소프트맥스에서 $\exp(0)=1$로 변환된다. 점수가 유한하면 영역 밖에서도 해당 분기의 집계 가중치는 양수다.

## mid-block과 up-1에서 잡는 초기 배치

MIGC는 고노이즈 샘플링 구간에 mid-block과 깊은 up-block의 교차 어텐션을 Instance Shader로 교체한다. 나머지 교차 어텐션은 전역 이미지 설명을 사용한다. MIGC++는 Instance Shader 배치를 유지하면서 모든 블록의 교차 어텐션 자리에 Refined Shader를 둔다. 두 셰이더가 동시에 활성화되는 위치에서는 학습 가능한 스칼라 $\gamma$로 Instance Shader의 기여도를 조절한다.

$$
R_{\mathrm{merge}}=R_{\mathrm{inst}}\cdot\tanh(\gamma)+R_{\mathrm{ref}}.
\tag{11}
$$

$\gamma$를 0으로 초기화하므로 병합의 초기 출력은 $R_{\mathrm{ref}}$다. Refined Shader 자체는 사전학습된 교차 어텐션과 이미지 프로젝터를 사용하며, 적용 위치마다 전역 분기 하나와 인스턴스별 분기 $n$개의 결과를 계산한다. 그림 3의 비교에서 별도 학습이 필요한 방법 중 MIGC와 MIGC++의 학습 대상 파라미터 수가 가장 적었다.

![MIGC와 MIGC++의 U-Net 내 셰이더 배치 비교](/assets/img/posts/migc-advanced-multi-instance-generation-controll/fig2.jpg){: w="700" }
_그림 2. 초기 Instance Shader 배치와 후기 세부 처리의 차이를 과일 바구니 예시로 보여 준다. 바나나의 확대 영역은 두 방식이 만든 세부를 비교한다._

_논문 표 5의 Instance Shader 배치별 주요 결과_

| Instance Shader 배치 | COCO-MIG-BOX 인스턴스 성공률 (%) ↑ | COCO-Position AP ↑ |
|---|---:|---:|
| up-1 | 68.4 | 62.1 |
| mid-block, up-1 | 71.4 | 63.6 |
| mid-block, up-1, up-2 | 66.5 | 69.2 |
| 전체 블록 | 65.7 | 63.8 |

mid-block과 up-1을 함께 사용한 배치에서 COCO-MIG-BOX 인스턴스 성공률이 가장 높았다. up-2를 추가하면 COCO-Position의 평균 정밀도(average precision, AP)는 높아지고, 위치와 색을 함께 판정하는 COCO-MIG-BOX 인스턴스 성공률은 낮아졌다. 어느 블록에 셰이더를 추가하느냐에 따라 개선되는 지표가 달라진다.

_논문 표 6의 학습·추론 중 초기 Instance Shader 적용 구간별 결과_

| 적용 구간 | BOX 인스턴스 성공률 (%) ↑ | BOX 이미지 성공률 (%) ↑ | BOX MIoU (%) ↑ | COCO-Position 위치 성공률 ↑ | COCO-Position AP ↑ | COCO-Position MIoU ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 처음 30% | 66.9 | 29.1 | 55.1 | 76.8 | 52.3 | 75.8 |
| 처음 40% | 70.9 | 33.1 | 59.4 | 80.9 | 60.9 | 79.5 |
| 처음 50% | 71.4 | 33.4 | 60.4 | 82.5 | 63.6 | 81.0 |
| 처음 60% | 69.8 | 31.2 | 59.1 | 81.3 | 63.7 | 80.6 |

고노이즈 쪽의 처음 50%에 Instance Shader를 적용했을 때 COCO-MIG-BOX의 세 지표가 가장 높았다. COCO-Position AP는 처음 60%를 적용한 설정이 근소하게 높았다.

_논문 표 8의 Refined Shader 미적용과 전체 적용 비교_

| Refined Shader 배치 | COCO-MIG-BOX 인스턴스 성공률 (%) ↑ | COCO-Position 위치 성공률 ↑ |
|---|---:|---:|
| 미적용 | 67.2 | 79.9 |
| 전체 블록 | 71.4 | 82.5 |

## 배경 어텐션을 억제하는 손실과 모달리티별 학습

식 (13)은 잡음 예측과 목표 잡음 사이 제곱 오차의 기댓값을 줄이는 SD의 학습 목적을 유지한다. $z_t$는 시점 $t$의 잠재 상태, $c$는 전역 설명, $\mathbb I$는 인스턴스 설명 묶음이다. 잡음 예측기 $f_{\theta,\theta'}$에서 Instance Shader의 파라미터 $\theta'$를 갱신하고 SD의 파라미터 $\theta$는 고정한다.

식 (14)의 억제 손실(inhibition loss)은 배경 영역에 높은 인스턴스 어텐션이 생기는 것을 억제한다. $16\times16$ 디코더 블록에서 Refined Shader가 사용하는 동결된 교차 어텐션으로 인스턴스별 어텐션 맵을 얻는다. 각 인스턴스의 어텐션 맵과 배경 평균 연산으로 잡음을 줄인 맵 사이의 원소별 절대 차이에 배경 마스크를 곱하고, 그 결과를 인스턴스에 대해 합산한다. 식 (15)의 $\gamma$는 억제 손실에 곱하는 고정 계수이며, 식 (11)의 학습 가능한 병합 스칼라와 구분한다.

$$
\mathcal L=\mathcal L_{\mathrm{ldm}}+\gamma\mathcal L_{\mathrm{ihbt}}.
\tag{15}
$$

_논문 표 9의 억제 손실 가중치별 MIGC++ COCO-Position 결과_

| 억제 손실 가중치 | AP ↑ | FID ↓ |
|---|---:|---:|
| 0.0 | 61.48 | 24.56 |
| 0.1 | 63.56 | 24.42 |
| 1.0 | 64.12 | 25.16 |

저자가 기본값으로 택한 0.1에서는 억제 손실이 없을 때보다 AP가 높았으며, 세 설정 중 FID가 가장 낮았다.

학습에는 COCO 2014를 사용한다. Stanza로 장면 설명에서 인스턴스 텍스트를 찾고, Grounding-DINO와 Grounded-SAM으로 박스와 마스크를 얻는다. 참조 이미지는 해당 박스로 잘라 만든다. 텍스트 모달리티는 사전학습된 SD1.4를 기반으로 학습한다. 이미지 모달리티를 학습할 때는 텍스트 모달리티의 가중치를 동결하고 별도의 이미지 EA를 추가한다.

| 학습 설정 | 이미지당 슬롯 | 에폭 | 배치 크기 |
|---|---|---:|---:|
| 텍스트 | 텍스트 6개 | 300 | 320 |
| 이미지 EA | 텍스트 6개, 참조 이미지 4개 | 200 | 312 |

텍스트 학습에서 인스턴스가 슬롯 수를 넘으면 슬롯을 채울 인스턴스를 무작위로 고른다. 빈 텍스트 슬롯에는 빈 텍스트와 좌표가 모두 0인 박스 또는 전부 0인 마스크를 넣고, 부족한 이미지 슬롯에는 흰 이미지를 넣는다. 두 학습 모두 AdamW를 사용하며 학습률은 $10^{-4}$, 가중치 감쇠는 $10^{-2}$다. 추론은 `EulerDiscreteScheduler`로 50스텝을 실행하고, 분류기 없는 유도(classifier-free guidance, CFG) 스케일은 7.5로 둔다. 참조 이미지의 배경을 비운 뒤 ELITE를 이미지 프로젝터로 사용한다.

## 이전 라운드의 잠재 상태와 키·값을 재사용하는 편집

Consistent-MIG는 인스턴스의 추가·삭제·수정에 앞서 두 편집 라운드의 인스턴스 설명을 비교하고, 변경 영역이 1인 마스크 $m_{\mathrm{modify}}$를 만든다. $z_{t,\mathrm{cur}}$와 $z_{t,\mathrm{prev}}$는 각각 현재와 이전 라운드에서 얻은 같은 샘플링 시점 $t$의 상태다. 식 (12)는 변경 영역에 현재 상태를, 나머지 영역에 이전 상태를 적용한다.

$$
z'_{t,\mathrm{cur}}
=m_{\mathrm{modify}}\cdot z_{t,\mathrm{cur}}
+(1-m_{\mathrm{modify}})\cdot z_{t,\mathrm{prev}}.
\tag{12}
$$

편집하는 인스턴스의 정체성(identity, ID)은 자기 어텐션에서 다룬다. 이전 라운드의 키와 값을 현재 라운드의 키와 값에 각각 이어 붙여, 현재 쿼리가 두 라운드의 토큰을 함께 참조하게 한다.

논문의 그림 19에서 Consistent-MIG를 적용한 결과는 곰 추가, 나무 수정, 꽃 삭제를 거치는 동안 배경의 탑을 유지한다. 그림 20에서 저자들은 Blended Diffusion과 비교해, 해 질 녘 조명으로 바꾼 사례에서는 인물의 정체성을, 색상 편집 사례에서는 소파의 구조를 더 잘 유지했다고 보고한다. 두 비교는 정성적 편집 사례다.

## COCO-MIG에서 인스턴스 수에 따라 달라지는 성공률

COCO-MIG는 COCO에서 가져온 레이아웃에 인스턴스별 색을 지정한다. 한 변의 길이가 이미지의 해당 크기의 8분의 1보다 작은 객체는 제외하고, 목표 개수가 2개인 L2부터 6개인 L6까지 나눈다. 목표보다 객체가 많으면 면적이 큰 순으로 선택하고, 부족하면 레이아웃을 다시 샘플링한다. 7가지 색으로 조건을 만들고, 750개 레이아웃에서 프롬프트당 8장씩 방법별 6,000장을 생성한다. BOX는 위치를 박스로 주고 MASK는 마스크로 준다.

평가는 위치를 먼저 통과해야 색을 판정하는 구조다. BOX에서는 Grounding-DINO로 얻은 박스와 목표 박스의 교집합 대 합집합 비율(Intersection over Union, IoU)이 0.5 이상이면 위치가 맞은 것으로 본다. 박스 후보가 여러 개면 목표에 가장 가까운 후보를 사용한다. MASK에서는 마스크 IoU가 0.5를 초과해야 한다. 이어 Grounded-SAM으로 분할한 인스턴스 영역에서 지정 색에 해당하는 픽셀의 비율을 HSV 공간에서 계산하며, 그 비율이 0.2 이상이면 최종 성공으로 판정한다. 인스턴스 성공률은 이 판정을 통과한 인스턴스의 비율이고, 이미지 성공률은 요청한 인스턴스가 모두 통과한 이미지의 비율이다. 평균 IoU(MIoU)를 계산할 때 최종 판정에 실패한 인스턴스의 IoU는 0으로 기록한다.

_논문 표 1과 표 2의 주요 방법별 AVG 열_

| 벤치마크 | 방법 | 인스턴스 성공률 (%) ↑ | 이미지 성공률 (%) ↑ | MIoU (%) ↑ |
|---|---|---:|---:|---:|
| COCO-MIG-BOX | GLIGEN | 31.8 | 4.2 | 25.7 |
| COCO-MIG-BOX | RECO | 56.9 | 18.8 | 47.6 |
| COCO-MIG-BOX | MIGC | 69.2 | 31.0 | 56.5 |
| COCO-MIG-BOX | MIGC++ | 71.4 | 33.4 | 60.4 |
| COCO-MIG-MASK | InstanceDiffusion | 51.5 | 16.3 | 41.5 |
| COCO-MIG-MASK | MIGC† | 53.4 | 16.9 | 37.6 |
| COCO-MIG-MASK | MIGC++ | 67.5 | 28.8 | 54.8 |

† MASK에서 비교한 MIGC는 박스 주석 데이터만으로 학습했다.

박스 평가의 L2에서 인스턴스 성공률은 MIGC 76.2%, MIGC++ 74.6%였고, L6에서는 각각 67.7%, 71.3%였다. L6에서 MIGC++의 **이미지** 성공률은 21.6%였다. 개별 인스턴스의 위치와 색을 맞추는 비율이 높아도 여섯 개를 한 장에서 모두 맞추는 경우는 드물었다. 마스크 평가에서 L2 대비 L6 인스턴스 성공률 하락 폭은 MIGC++가 6.2%p, InstanceDiffusion이 16.5%p였다. 논문은 SD1.5를 미세조정한 RV6.0에도 MIGC++를 적용한 정성적 사례를 제시한다.

![COCO-MIG-MASK에서 마스크 조건과 각 생성기의 결과 비교](/assets/img/posts/migc-advanced-multi-instance-generation-controll/fig12.jpg){: w="700" }
_그림 12. 마스크가 지정한 모양과 색을 생성 결과에서 비교한다. MIGC++의 두 열은 SD1.4와 RV6.0을 기반으로 한 사례다._

## COCO-Position의 배치 정확도와 위치 임베딩 제거 실험

COCO-Position은 COCO의 실제 장면 레이아웃 800개에서 총 6,400장을 생성해 위치 제어를 평가한다. AP는 원치 않는 인스턴스의 검출까지 살피는 지표다. CLIP 점수는 텍스트와 이미지 전체의 정합성(global), 텍스트와 개별 인스턴스의 정합성(local)을 각각 평가한다.

_논문 표 3의 COCO-Position 주요 비교_

| 방법 | 위치 성공률 ↑ | MIoU ↑ | AP ↑ | CLIP global ↑ | CLIP local ↑ | FID ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SD | 5.95 | 21.60 | 0.80 | 25.69 | 17.34 | 23.56 |
| GLIGEN | 70.52 | 71.61 | 40.68 | 24.61 | 19.69 | 26.80 |
| MIGC | 80.29 | 77.38 | 54.69 | 24.66 | 20.25 | 24.52 |
| MIGC++ | 82.54 | 81.02 | 63.56 | 24.71 | 20.85 | 24.42 |
| 실제 이미지 | 83.75 | 85.49 | 65.97 | 24.22 | 19.74 | — |

생성 방법 중 MIGC++는 위치 지표 세 가지와 개별 인스턴스의 CLIP 점수가 가장 높았다. 전역 CLIP 점수와 FID에서는 SD가 각각 가장 높은 값과 가장 낮은 값을 기록했다.

_논문 표 7의 구성요소별 MIGC++ COCO-Position AP_

| Instance Shader 구성 | AP ↑ |
|---|---:|
| SAC | 2.5 |
| SAC + LA | 12.9 |
| SAC + EA | 57.4 |
| EA + LA | 59.2 |
| SAC + EA + LA | 63.6 |

SAC 단독 구성에 EA를 추가했을 때 AP가 크게 올랐다. EA와 LA를 함께 쓴 구성에서는 SAC를 더했을 때 AP가 추가로 높아졌다. 논문의 그림 17에서는 EA를 제거하자 새가 빠졌고, EA를 유지한 채 위치 임베딩을 빼자 두 박스에 지정된 개가 하나로 합쳐졌다. 두 사례는 개별 인스턴스의 특징을 강화하는 연산과 같은 설명을 받은 인스턴스를 위치로 구분하는 조건을 각각 보여 준다.

## DrawBench의 텍스트 제어와 Multimodal-MIG의 참조 이미지 평가

DrawBench에서는 GPT-4로 장면 설명에서 인스턴스 설명을 만들고, 프롬프트마다 8장씩 방법별 512장을 생성했다. A는 요구된 인스턴스가 모두 맞는 이미지의 비율을 재는 자동 평가, M은 평가자 10명이 참여한 수동 평가다.

_논문 표 4의 DrawBench 주요 비교_

| 방법 | 위치 A (%) | 위치 M (%) | 속성 A (%) | 속성 M (%) | 개수 A (%) | 개수 M (%) |
|---|---:|---:|---:|---:|---:|---:|
| MultiDiff | 10.6 | 55.6 | 18.5 | 65.5 | 17.8 | 36.2 |
| GLIGEN | 61.3 | 78.8 | 51.0 | 48.2 | 44.1 | 55.9 |
| MIGC | 69.4 | 93.1 | 79.0 | 97.5 | 67.8 | 67.5 |
| MIGC++ | 73.8 | 93.1 | 82.0 | 98.5 | 72.4 | 71.7 |

MIGC와 MIGC++의 수동 위치 정확도는 93.1%로 같았다. MIGC++는 자동 위치 평가와 속성·개수 평가에서 MIGC보다 높은 점수를 얻었다. 98.5%는 DrawBench의 수동 속성 정확도다.

Multimodal-MIG에서는 텍스트와 참조 이미지를 조합한 20개 프롬프트로 방법별 200장을 생성했다. 이 평가에서도 GPT-4로 인스턴스 설명을 만들었다. 논문의 그림 14에서 가방은 참조 이미지로, 파란 탁자와 검은 사과는 텍스트로 지정한다. MIGC++는 가방의 외형을 반영하면서 검은 사과를 생성했다. 정성 비교에는 ELITE, SSR-Encoder, Custom Diffusion이 포함됐다. 그림 15의 쌍대 사용자 평가에서 MIGC++의 텍스트·이미지 정합성과 참조 이미지 유사성 선호율은 ELITE와 비교할 때 각각 92%와 78%, SSR-Encoder와 비교할 때 각각 87%와 66%였다.
