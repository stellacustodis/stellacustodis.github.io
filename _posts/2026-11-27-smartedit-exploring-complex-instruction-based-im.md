---
title: "SmartEdit: Exploring Complex Instruction-based Image Editing with Multimodal Large Language Models"
seo_title: "SmartEdit 논문 리뷰: 멀티모달 LLM으로 복잡한 편집 지시 이해하기"
date: 2026-11-27 12:27:06 +0900
permalink: /posts/smartedit-exploring-complex-instruction-based-im/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-editing, multimodal-llm, diffusion, cross-attention]
description: "SmartEdit은 LLaVA와 양방향 상호작용 모듈을 사용해 원본 이미지와 복합 편집 지시를 확산 모델의 조건으로 전달한다. Reason-Edit 실험을 통해 조건 결합 방식과 학습 데이터 구성이 지시 이행과 배경 보존에 미치는 영향을 살펴본다."
related: [instructpix2pix, ldm]
paper:
  authors: "Yuzhou Huang, Liangbin Xie, Xintao Wang, Ziyang Yuan, Xiaodong Cun, Yixiao Ge, Jiantao Zhou, Chao Dong, Rui Huang, Ruimao Zhang, Ying Shan"
  venue: "CVPR 2024"
  presentation: "Highlight"
  institutions: ["The Chinese University of Hong Kong, Shenzhen", "Tencent", "University of Macau", "Shenzhen Institute of Advanced Technology, Chinese Academy of Sciences", "Shanghai AI Laboratory", "Tsinghua University"]
  code: "https://github.com/TencentARC/SmartEdit"
---

## 위치와 용도가 편집 대상을 가리킬 때

“거울 속 개를 호랑이로 바꿔라”는 지시를 따르려면 원본 장면에서 거울에 비친 개를 골라야 한다. SmartEdit은 위치, 색, 상대적 크기, 거울 안팎 같은 속성으로 여러 후보 중 대상을 고르는 경우를 **복합 이해(complex understanding)**로 분류한다. “시간을 알려 주는 물건을 지워라”처럼 사물의 용도나 상식으로 대상을 식별해야 하는 경우는 **복합 추론(complex reasoning)**에 해당한다.

![위치, 상대적 크기, 색, 거울 안팎, 사물의 용도로 편집 대상을 지정하는 예시](/assets/img/posts/smartedit-exploring-complex-instruction-based-im/figure1.jpg){: w="800" }
_그림 1. 가운데 사과를 오렌지로 바꾸는 위치 지시와 벽시계를 지우는 용도 지시._

[InstructPix2Pix](/posts/instructpix2pix/)는 사전학습된 텍스트-이미지 확산 모델(text-to-image diffusion model)을 편집에 활용한다. 원본 이미지는 잠재표현(latent representation)으로 UNet에 들어가고, CLIP 텍스트 인코더는 지시문을 처리한다. SmartEdit은 원본 잠재표현 경로를 유지하면서, 멀티모달 대형 언어 모델(multimodal large language model, MLLM)인 LLaVA로 원본 이미지와 지시문을 함께 처리한다. 이렇게 얻은 지시 특징은 다시 원본 이미지 특징과 상호작용한 뒤 UNet에 전달된다.

MagicBrush는 사람이 주석을 단 실이미지 편집 데이터셋을 제공했고, InstructDiffusion은 분할과 편집을 포함한 여러 시각 과제를 공동 학습했다. SmartEdit은 분할 데이터를 편집 학습에 함께 사용하고, 복합 지시가 가리키는 대상을 골라 편집하는 능력을 Reason-Edit에서 평가한다.

## InstructPix2Pix에서 이어받은 원본 잠재 조건

원본 이미지가 $x$, 학습용 목표 이미지가 $y$일 때, 확산 모델의 인코더 $\mathcal{E}$는 각각 $\mathcal{E}(x)$와 $\mathcal{E}(y)$를 만든다. 학습에서는 목표 잠재표현 $z=\mathcal{E}(y)$에 시간 단계 $t$에 따른 잡음을 섞어 $z_t$를 만든다. 원본 잠재표현 $\mathcal{E}(x)$는 $z_t$에 이어 붙이는 조건이며, $c_T$는 텍스트 지시 조건이다. InstructPix2Pix의 학습 목적함수는 식 (1)과 같다.

$$
L_{\mathrm{diffusion}} =
\mathbb{E}_{\mathcal{E}(y),\,\mathcal{E}(x),\,c_T,\,\epsilon\sim\mathcal{N}(0,1),\,t}
\left[
\left\|
\epsilon -
\epsilon_\delta\!\left(t,\operatorname{concat}[z_t,\mathcal{E}(x)],c_T\right)
\right\|_2^2
\right]
$$

$\epsilon$은 $z_t$를 만들 때 사용한 스케일링 전의 잡음이고, $\epsilon_\delta$는 이를 추정하는 UNet이다. 학습은 실제 잡음과 예측값 사이의 제곱 오차를 줄인다.

## `[IMG]` 토큰의 은닉 상태를 읽는 QFormer

지시문 $c$를 토큰열 $(s_1,\ldots,s_T)$로 나타내고, 이미지 인코더와 완전연결층(fully connected layer)을 거친 원본 이미지 특징을 $v_\mu(x)$라 하자. LLaVA의 언어 모델은 $v_\mu(x)$와 지시 토큰의 임베딩을 함께 받는다. SmartEdit은 GILL의 설계를 따라 어휘에 특수 토큰 $[\mathrm{IMG}_1],\ldots,[\mathrm{IMG}_r]$을 추가하고 지시문의 끝에 배치한다. $\mathbf{E}$는 이 토큰들의 학습 가능한 임베딩 행렬이고, $\theta$는 언어 모델의 파라미터다. 식 (2)는 각 특수 토큰의 조건부 음의 로그우도(negative log-likelihood)를 합한다.

$$
L_{\mathrm{LLM}}(c)
=
-\sum_{i=1}^{r}
\log p_{\{\theta\cup\mathbf{E}\}}
\left(
[\mathrm{IMG}_i]\mid
v_\mu(x),s_1,\ldots,s_T,[\mathrm{IMG}_1],\ldots,[\mathrm{IMG}_{i-1}]
\right)
$$

각 항은 원본 이미지 특징, 지시 토큰, 앞선 특수 토큰을 조건으로 현재 위치의 특수 토큰을 예측하게 한다. QFormer는 이 $r$개 위치의 은닉 상태(hidden state) $h$를 받아 확산 모델의 기존 CLIP 텍스트 인코더 특징 공간에 맞는 연속 표현 $f$로 변환한다.

실험에서는 LLaVA-1.1-7B와 LLaVA-1.1-13B를 사용했다. LLaVA의 기존 가중치를 동결하고 저랭크 적응(low-rank adaptation, LoRA)으로 미세 조정했다. LoRA의 `dim`은 16, `alpha`는 27이며, 특수 토큰은 32개다. QFormer는 6층 트랜스포머(transformer)와 학습 가능한 쿼리(query) 77개를 사용한다.

## BIM에서 이미지와 지시 조건이 오가는 순서

MLLM 출력을 UNet 교차 어텐션(cross-attention)의 키(key)와 값(value)으로 공급하면, 해당 연산은 지시 표현을 읽어 UNet의 이미지 특징을 갱신한다. SmartEdit의 양방향 상호작용 모듈(Bidirectional Interaction Module, BIM)은 그에 앞서 지시 특징도 원본 이미지 특징을 읽도록 한다. 식 (3)에서 $Q_\beta$는 QFormer, $E_\phi$는 LLaVA의 이미지 인코더다. BIM은 지시 특징 $f$와 원본 이미지 특징 $v$를 받아 각각 $f'$와 $v'$를 만든다.

$$
\begin{aligned}
h &= \operatorname{LLaVA}(x,c),\\
f &= Q_\beta(h),\\
v &= E_\phi(x),\\
f',v' &= \operatorname{BIM}(f,v).
\end{aligned}
$$

첫 번째 교차 어텐션에서는 자기 어텐션(self-attention)을 거친 $f$가 쿼리가 되고, $v$가 키와 값이 된다. 그 출력을 위치별 다층 퍼셉트론(pointwise MLP)에 통과시켜 갱신된 지시 특징 $f'$를 얻는다. 두 번째 교차 어텐션에서는 $v$가 쿼리가 되고, $f'$가 키와 값이 되어 갱신된 이미지 특징 $v'$를 만든다.

확산 모델은 $f'$를 UNet 교차 어텐션의 키와 값으로 사용하고, $v'$를 UNet 입력 특징에 잔차(residual)로 더한다. 식 (4)는 식 (1)과 같은 잡음 예측 오차를 사용하면서 두 조건을 전달하는 경로를 바꾼다.

$$
L_{\mathrm{diffusion}} =
\mathbb{E}_{\mathcal{E}(y),\,\mathcal{E}(x),\,c_T,\,\epsilon\sim\mathcal{N}(0,1),\,t}
\left[
\left\|
\epsilon -
\epsilon_\delta\!\left(t,\operatorname{concat}[z_t,\mathcal{E}(x)] + v',f'\right)
\right\|_2^2
\right]
$$

식 (4)에는 합성곱(Conv) 연산이 생략되어 있다. 그림 3에서는 $z_t$와 $\mathcal{E}(x)$를 이어 붙인 특징에 합성곱을 적용하고, 그 출력에 $v'$를 더한 뒤 UNet으로 보낸다. 편집 시에는 원본 $x$와 지시 $c$로 조건을 구성하고, 확산 모델이 생성한 잠재표현을 이미지로 디코딩한다.

![LLaVA에서 QFormer와 BIM을 거쳐 두 편집 조건을 확산 모델에 전달하는 구조](/assets/img/posts/smartedit-exploring-complex-instruction-based-im/figure3.png){: w="800" }
_그림 3. 원본 이미지에서 출발하는 LLaVA 특징 경로와 확산 모델의 잠재표현 경로._

## Reason-Edit에서 갈라지는 배경 보존과 지시 이행

Reason-Edit은 복합 이해와 복합 추론으로 나눈 이미지–텍스트 쌍 219개로 구성된다. 이 평가 세트와 복합 지시용 합성 학습 세트는 서로 겹치지 않는다. 비교 대상인 InstructPix2Pix, MagicBrush, InstructDiffusion도 SmartEdit과 동일한 학습 데이터로 미세 조정한 뒤 평가했다.

배경 보존은 PSNR, SSIM, LPIPS로 평가한다. PSNR의 단위는 dB이며, LPIPS는 낮을수록 좋다. 전경은 편집 결과의 전경 영역과 사람이 주석한 정답 레이블 사이의 CLIP Score(ViT-L/14)로 평가한다. 지시 일치도(Instruction-Alignment, Ins-align)는 평가자 4명이 편집 결과가 지시를 따랐는지 판단한 값을 평균한 지표다.

**표 1. Reason-Edit 복합 이해 시나리오**

| 방법 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | CLIP Score ↑ | Ins-align ↑ |
|---|---:|---:|---:|---:|---:|
| InstructPix2Pix | 21.576 | 0.721 | 0.089 | 22.762 | 0.537 |
| MagicBrush | 18.120 | 0.68 | 0.143 | 22.620 | 0.290 |
| InstructDiffusion | 23.258 | 0.743 | 0.067 | 23.080 | 0.697 |
| SmartEdit-7B | 22.049 | 0.731 | 0.087 | 23.611 | **0.712** |
| SmartEdit-13B | 23.596 | 0.751 | 0.068 | 23.536 | **0.771** |

**표 1. Reason-Edit 복합 추론 시나리오**

| 방법 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | CLIP Score ↑ | Ins-align ↑ |
|---|---:|---:|---:|---:|---:|
| InstructPix2Pix | 24.234 | 0.707 | 0.083 | 19.413 | 0.344 |
| MagicBrush | 22.101 | 0.694 | 0.113 | 19.755 | 0.283 |
| InstructDiffusion | 21.453 | 0.666 | 0.117 | 19.523 | 0.483 |
| SmartEdit-7B | 25.258 | 0.742 | 0.055 | 20.950 | **0.789** |
| SmartEdit-13B | 25.757 | 0.747 | 0.051 | 20.777 | **0.817** |

복합 추론에서는 SmartEdit 두 모델이 기존 세 방법보다 다섯 지표에서 모두 앞섰다. 복합 이해에서는 InstructDiffusion이 7B보다 배경 지표 세 개에서 앞섰다. 13B는 InstructDiffusion보다 PSNR과 SSIM이 높았고, LPIPS는 InstructDiffusion 0.067, 13B 0.068이었다. 두 SmartEdit 모델은 InstructDiffusion보다 Ins-align이 높았으며, 저자들은 그림 5의 복합 이해 예시 두 개에서 두 모델의 결과를 시각적으로도 더 낫게 평가했다. 배경 지표는 원본과의 유사성을 측정하므로, 요청한 변경을 대상에 적용했는지는 Ins-align과 정성 사례를 함께 살펴야 한다.

두 지시 유형 모두 13B의 Ins-align이 더 높았고, 7B의 전경 CLIP Score가 더 높았다. 그림 5의 첫 번째 추론 예시에서 두 SmartEdit 모델 모두 과일을 자르는 칼을 지웠다. 세 번째 예시에서 13B는 숟가락을 제거하고 도시락 뚜껑을 보존했다. 7B 결과에서는 뚜껑도 사라졌다.

![Reason-Edit에서 복합 추론과 복합 이해 지시를 다섯 모델에 적용한 결과](/assets/img/posts/smartedit-exploring-complex-instruction-based-im/figure5.jpg){: w="800" }
_그림 5. Reason-Edit의 지시별 입력 이미지와 다섯 모델의 편집 결과._

## 단방향 SimpleCA에서 일부만 지워진 물체

SmartEdit-7B의 구성 요소 제거 실험(ablation study)에서 Plain은 QFormer의 출력을 확산 모델에 직접 전달한다. SimpleCA는 이미지 특징 분기의 교차 어텐션 블록만 남겨 지시 특징에서 이미지 특징으로 정보를 보낸다. 표 2에서 두 구성 모두 완전한 BIM보다 Ins-align이 낮다. 복합 이해의 전경 CLIP Score는 SimpleCA가 23.66으로 BIM의 23.61을 앞선다.

**표 2. Reason-Edit에서 SmartEdit-7B의 조건 결합 방식 비교, 주요 지표**

| 구성 | 이해 CLIP Score ↑ | 이해 Ins-align ↑ | 추론 Ins-align ↑ |
|---|---:|---:|---:|
| Plain | 23.36 | 0.695 | 0.694 |
| SimpleCA | 23.66 | 0.692 | 0.722 |
| BIM | 23.61 | **0.712** | **0.789** |

그림 6의 Plain 결과에는 개 옆의 밥그릇과 케이크 옆의 포크가 보인다. SimpleCA 열의 붉은 원은 밥그릇 자리에 남은 흔적을 가리키며, 둘째 줄에는 포크 일부가 보인다. BIM 열에서는 두 물체가 모두 제거됐다. SimpleCA에서는 정보 흐름의 방향과 함께 자기 어텐션과 MLP의 유무도 달라지므로, 표 2는 각 구성 전체의 효과를 비교한 결과다.

![Plain, SimpleCA, BIM에서 개 밥그릇과 포크를 제거한 결과 비교](/assets/img/posts/smartedit-exploring-complex-instruction-based-im/figure6.jpg){: w="700" }
_그림 6. 개 밥그릇과 포크에 같은 제거 지시를 적용한 결과._

## 분할과 합성 편집 데이터를 함께 넣었을 때

저자들은 일반 편집 데이터만으로 학습했을 때 나타난 위치·개념 인식의 약점을 보완하기 위해 COCOStuff, RefCOCO, GRefCOCO, LISA의 추론 분할 데이터를 포함했다. 복합 지시를 학습할 사례는 LISA의 추론 분할 연구에서 착안해 별도로 합성했다. 합성 편집 데이터 476개는 각각 원본 이미지, 지시문, 합성 목표 이미지로 구성된다. 전체 학습에는 InstructPix2Pix와 MagicBrush의 편집 데이터, 시각 질의응답(visual question answering, VQA)용 LLaVA-Instruct-150k도 사용됐다.

표 3은 SmartEdit-7B에서 일반 편집 데이터를 공통으로 두고, 분할과 합성 편집 데이터의 포함 여부를 바꾼 결과다. 일반 편집에 분할을 추가하면 두 유형에서 Ins-align이 높아졌고, 복합 추론에서는 PSNR과 SSIM이 낮아지고 LPIPS가 높아졌다. 일반 편집에 합성 편집을 더한 조건은 분할을 더한 조건보다 두 유형의 Ins-align이 높았다. 분할과 합성 편집을 함께 추가한 조건에서 지시 일치도와 추론 배경 보존 지표가 가장 좋았다.

**표 3. Reason-Edit에서 SmartEdit-7B의 학습 데이터 구성 비교, 주요 지표**

| 학습 데이터 구성 | 이해 Ins-align ↑ | 추론 PSNR (dB) ↑ | 추론 SSIM ↑ | 추론 LPIPS ↓ | 추론 Ins-align ↑ |
|---|---:|---:|---:|---:|---:|
| 일반 편집 | 0.201 | 22.400 | 0.706 | 0.102 | 0.233 |
| 일반 편집 + 분할 | 0.361 | 21.774 | 0.693 | 0.116 | 0.311 |
| 일반 편집 + 합성 편집 | 0.440 | 23.595 | 0.715 | 0.079 | 0.567 |
| 일반 편집 + 분할 + 합성 편집 | **0.712** | 25.258 | 0.742 | 0.055 | **0.789** |

그림 7의 `Edit+Reason-Edit` 열은 §5.4에서 설명하는 일반 편집과 합성 편집의 조합에 해당한다. 이 조건에서는 지시가 가리킨 대상을 찾았지만, 생성한 여우에 눈에 띄는 아티팩트(artifact)가 생겼고 호박은 두 개가 생성됐다. 분할 데이터까지 함께 사용한 `Total` 조건에서는 여우의 형태가 개선됐고 흰 호박 하나가 생성됐다. 두 장면은 대상 식별이 맞아도 생성 결과의 형태와 개수에서 오류가 생길 수 있음을 보여 준다.

![일반 편집 데이터에 분할과 합성 편집을 추가했을 때의 여우 및 호박 편집 결과](/assets/img/posts/smartedit-exploring-complex-instruction-based-im/figure7.jpg){: w="700" }
_그림 7. 잔디에 누운 동물을 여우로, 빨간 딸기를 흰 호박으로 바꾸는 지시에 대한 학습 구성별 결과._
