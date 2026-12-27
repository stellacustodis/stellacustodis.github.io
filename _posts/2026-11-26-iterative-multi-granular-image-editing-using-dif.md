---
title: "Iterative Multi-granular Image Editing using Diffusion Models"
seo_title: "EMILIE 논문 리뷰: 연속 지시로 반복하는 이미지 편집"
date: 2026-11-26 01:16:24 +0900
permalink: /posts/iterative-multi-granular-image-editing-using-dif/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, latent-diffusion, image-editing, spatial-control]
description: "EMILIE는 사전 학습된 InstructPix2Pix에서 편집 잠재를 재사용해 연속 지시를 처리하고, 노이즈 예측에 마스크를 적용해 편집 범위를 제어한다. 논문은 IMIE-Bench와 EditBench에서 각각 반복 편집과 국소 편집의 결과를 비교한다."
related: [instructpix2pix, ldm, multidiffusion, diffusion-model-based-image-editing-a-survey]
paper:
  authors: "K J Joseph, Prateksha Udhayanan, Tripti Shukla, Aishwarya Agarwal, Srikrishna Karanam, Koustava Goswami, Balaji Vasan Srinivasan"
  venue: "WACV 2024"
  institutions: ["Adobe Research"]
---

## 배경 변경부터 위치를 지정한 객체 추가까지

이미지의 배경을 바꾼 뒤 새 물체를 추가하려면 두 번째 편집이 첫 번째 결과 위에서 이루어져야 한다. Adobe Research의 EMILIE는 사전 학습된 [InstructPix2Pix](/posts/instructpix2pix/)를 확장해 편집 결과의 잠재 표현(latent representation)을 다음 지시의 이미지 조건으로 넘긴다. 사용자가 편집 영역을 지정하면 디노이징(denoising)의 노이즈 예측 항에 마스크를 적용한다. 두 연산은 모델을 재학습하지 않고 추론 중에 수행한다.

![여우 이미지에 배경과 피사체 변경을 순서대로 적용한 뒤 지정 영역에 물체를 추가하는 예시](/assets/img/posts/iterative-multi-granular-image-editing-using-dif/figure1.jpg){: w="800" }
_그림 1. 여우가 있는 장면의 배경을 화성으로 바꾸고, 여우를 고양이로 교체한 뒤 비를 추가한다. 마지막 지시는 크리스마스트리가 들어갈 위치도 지정한다._

## 단발 편집기의 이미지 조건

논문은 Plug and Play(PnP)와 [DiffEdit](/posts/diffedit/)을 [DDIM](/posts/ddim/) 역전(DDIM inversion) 계열의 편집기로 설명한다. 입력 이미지를 확산 모델의 시작 잠재에 대응시킨 뒤 텍스트 조건을 걸어 디노이징하는 방식이다. InstructPix2Pix는 편집할 이미지의 잠재를 디노이저 입력에 채널로 붙여 이미지 조건을 직접 전달한다. EMILIE는 이 입력 구조를 활용해 첫 편집 이후에는 직전 디노이징에서 얻은 잠재를 이미지 조건으로 공급한다.

앞선 반복 편집 연구에는 회전·대비 조정·자르기 같은 조작을 이어 가는 방식과 CLEVR 합성 장면에 물체를 차례로 추가하는 방식이 있었다. EMILIE가 다루는 입력은 자연 이미지와 순서가 있는 의미적 편집 지시다. 지시마다 마스크를 선택적으로 지정할 수 있어, 배경 전체의 분위기를 바꾸는 편집과 지정한 위치에 물체를 넣는 편집을 한 흐름에서 조합할 수 있다.

## 마스크가 제어하는 노이즈 예측 항

디노이징 시점 $t$의 갱신 대상 잠재를 $z_t\in\mathbb{R}^{w\times h\times 4}$로 둔다. $w,h$는 잠재의 공간 축이며, $\epsilon_\theta(z_t,t)$는 같은 공간과 채널에서 예측한 노이즈다. 논문은 식 (5)에서 역확산 갱신을 현재 잠재, 노이즈 예측에 따른 이동, 가우시안 섭동의 합으로 나타낸다. $\mathbf I$는 잠재를 펼친 공간의 항등행렬이고, $\sigma_t$는 섭동의 스케일을 정한다.

$$
z_{t-1}=z_t-\epsilon_\theta(z_t,t)
+\mathcal{N}(\mathbf 0,\sigma_t^2\mathbf I)
\tag{5}
$$

논문은 에너지 기반 모델(energy-based model)의 샘플링 구조를 이용해 마스크를 곱할 항을 설명한다. 식 (6)의 $E_\psi(z)$는 잠재 $z$에 스칼라 에너지를 부여한다. 분자는 에너지가 낮은 잠재에 더 큰 가중치를 주고, 분모는 잠재 공간 전체에서 가중치를 적분해 밀도를 정규화한다. 아래에서 $u$는 적분 변수다.

$$
p_\psi(z)=
\frac{\exp(-E_\psi(z))}
{\int \exp(-E_\psi(u))\,du}
\tag{6}
$$

식 (6)의 로그를 잠재 $z$에 대해 미분하면, 고정된 $\psi$에서 분모는 $z$에 무관하므로 $\nabla_z\log p_\psi(z)=-\nabla_z E_\psi(z)$가 된다. 논문이 제시한 랑주뱅 샘플링(Langevin sampling)은 이 방향으로 이동하면서 가우시안 섭동을 더한다. $\lambda/2$는 에너지 기울기에 따른 이동량을 조절하고, $\omega_t$는 섭동의 스케일을 정한다. 식 (7)에서 $t$는 랑주뱅 사슬의 순서다.

$$
z_t=z_{t-1}-\frac{\lambda}{2}\nabla_z E_\psi(z_{t-1})
+\mathcal{N}(\mathbf 0,\omega_t^2\mathbf I)
\tag{7}
$$

논문은 식 (5)와 (7)이 방향성 있는 이동과 확률적 섭동을 함께 사용한다는 점에 착안해 노이즈 예측을 에너지 기울기에 대응하는 항으로 해석한다. 잠재 공간에 맞춘 이진 마스크 $m\in\{0,1\}^{w\times h\times 1}$의 각 공간 값을 네 예측 채널에 공통으로 적용하면 식 (8)이 된다.

$$
z_{t-1}=z_t-m\odot\epsilon_\theta(z_t,t)
+\mathcal{N}(\mathbf 0,\sigma_t^2\mathbf I)
\tag{8}
$$

마스크 값이 1인 위치에서는 노이즈 예측에 따른 이동이 그대로 반영된다. 0인 위치에서는 이 이동이 사라지고 가우시안 섭동이 남는다. 마스크 바깥 픽셀의 보존 정도는 디코딩된 이미지에서 따로 평가할 문제다.

## 잠재를 재사용하는 반복 편집

직전 출력 이미지를 다음 편집에 넣으면 새 지시마다 그 이미지를 다시 인코딩한다. 저자들은 편집 지시를 비운 채 전체 편집기를 반복 실행한 결과와, 오토인코더의 인코더 $\mathcal E$와 디코더 $\mathcal D$만 사용해 $\mathcal D(\mathcal E(I))$를 반복한 결과를 비교했다. 논문의 그림 2는 4·8·12·16회 시점의 결과를 나란히 보여 준다. 오토인코더만 반복해도 아티팩트가 누적됐고, 직전 편집의 잠재를 전달한 경우에는 누적이 줄었다. 이 비교는 반복적인 인코딩과 디코딩이 품질 저하에 기여할 수 있음을 보여 준다.

한 인물 예시에서 네 번째 지시로 배경에 벚꽃을 추가했을 때, 잠재 전달 방식은 앞선 단계에서 추가한 선글라스 테와 가죽 머리 덮개의 세부를 이미지 재입력 방식보다 잘 보존했다. 저자들은 배경 일부에서 잡음이 줄어든 점도 짚었다.

![네 번째 편집에서 이미지 재입력과 잠재 전달이 선글라스와 가죽 머리 덮개를 보존한 정도 비교](/assets/img/posts/iterative-multi-granular-image-editing-using-dif/figure5.jpg){: w="700" }
_그림 5. 왼쪽은 이미지 재입력, 오른쪽은 잠재 전달 결과다. 3번 상자는 선글라스 테를, 2번과 5번 상자는 가죽 머리 덮개를 비교한다._

편집 번호 $e$는 사용자 지시의 순서이고, $t$는 한 지시 안의 디노이징 시점이다. 알고리즘 1은 표준 가우시안에서 초기 노이즈 $z_{\mathrm{init}}$을 한 번 샘플링해 각 지시에 재사용한다. 첫 편집에서는 원본 이미지 $I_0$를 논문이 [VQ-VAE](/posts/neural-discrete-representation-learning/)의 인코더로 표기한 $\mathcal E$에 통과시켜 이미지 조건 $z_{\mathrm{img}}^e$를 얻는다. 이후에는 직전 편집에서 저장한 최종 잠재가 이미지 조건이 된다. 디노이저는 네 채널의 노이즈 잠재와 네 채널의 이미지 조건을 채널 축으로 결합한 입력을 받는다. 각 디노이징 단계에서 현재 지시 $y_e$를 조건으로 노이즈를 예측하고, 마스크 $m_e$가 주어지면 예측의 네 채널에 위치별로 곱한다.

알고리즘 1의 7행은 초기 노이즈와 이미지 조건의 결합 입력을 $z_T$로 표기한다. 8행의 범위는 $t\in\{T,\ldots,0\}$이고, 9행의 갱신 결과는 $z_{t-1}$이다. 범위의 끝값을 대입하면 갱신 결과의 첨자는 $-1$이 된다. 10–11행은 $z_0$을 디코딩해 결과 목록에 추가하고 다음 편집을 위해 그 잠재를 저장한다. 실제 반복의 종료 처리와 결합 입력에서 갱신 상태를 분리하는 방식은 이 표기만으로 확정하기 어렵다.

실험 구현에서는 다음 지시로 넘길 잠재의 스케일을 보정한다. 저자들은 디노이징이 만든 최종 잠재 $z_{\mathrm{img}}^{e+1}$의 값 크기가 출력 이미지 $I^{e+1}$를 다시 인코딩한 $\mathcal E(I^{e+1})$보다 작게 나타났다고 보고했다. 이에 최종 잠재에 다음 배율을 곱한다.

$$
f=\frac{\operatorname{avg}(\mathcal E(I^{e+1}))}
        {\operatorname{avg}(z_{\mathrm{img}}^{e+1})}
$$

재인코딩 결과는 배율의 분자에 들어갈 평균을 구하는 데 쓰이고, 다음 편집에 전달되는 이미지 조건은 배율을 적용한 최종 잠재다. 저자들은 InstructPix2Pix 구현의 하이퍼파라미터를 유지하고 오일러 조상 샘플링(Euler ancestral sampling)을 사용했다. 단일 NVIDIA A100에서 편집 지시 하나를 처리하는 데 평균 6.67초가 걸렸다.

## IMIE-Bench에서 본 이전 편집의 보존

IMIE-Bench는 LAION에서 수작업으로 고른 이미지 40장으로 구성된다. 인물, 풍경, 그림, 기념물에 의미적으로 이어지는 편집 지시를 이미지마다 최소 네 개 붙였고, 일부 지시에는 국소 편집을 위한 마스크를 추가했다. 반복 편집 비교군은 직전 출력 이미지를 재입력하는 PnP와 InstructPix2Pix, 그리고 그때까지 받은 지시를 이어 붙여 매번 원본 이미지를 편집하는 InstructPix2Pix다.

IMIE-Bench의 정성 예시에서 반복 InstructPix2Pix는 EMILIE에 가장 가까운 결과를 보였고, 편집을 거치며 잡음이 늘었다. 누적 지시 방식은 여러 개념을 한 이미지에 담으려는 과정에서 이전 단계의 편집 결과와 일관성을 유지하는 데 어려움을 보였다. 반복 PnP는 제시된 사례에서 지시 반영과 이미지 유지에 가장 큰 어려움을 겪었다. 저자들은 DDIM 역전을 가능한 요인으로 해석했다. 이 비교에서는 역전 사용 여부와 기반 편집기가 함께 달라진다.

![IMIE-Bench 이미지에서 반복 PnP, 반복 InstructPix2Pix, 누적 지시, EMILIE의 단계별 출력 비교](/assets/img/posts/iterative-multi-granular-image-editing-using-dif/figure6.jpg){: w="700" }
_그림 6. 인물과 피사의 사탑 예시에서 같은 지시열을 따라 결과를 비교한다. 마스크가 있는 마지막 열은 EMILIE의 결과만 제시한다._

IMIE-Bench와 EditBench 결과를 평가한 사용자 연구에는 총 30명이 참여했다. 논문 표 3은 IMIE-Bench 반복 편집 결과의 선택 비율을 보여 준다.

| 방법 | 선택 비율 |
|---|---:|
| 누적 지시를 원본에 적용 | 18.18% |
| 반복 InstructPix2Pix | 19.32% |
| EMILIE | 62.50% |

## EditBench에서 지정 영역에 지시가 반영된 정도

EditBench에서는 영역 마스크를 사용하는 DiffEdit, Blended Latent Diffusion(BLD)과 EMILIE를 비교했다. 제시된 예시에서는 세 방법 모두 지정 영역에 편집을 집중시켰다. 저자들은 EMILIE의 결과가 해당 영역 안에서 대상의 형태와 속성 등 텍스트 지시의 세부를 더 풍부하게 반영했다고 평가했다.

![지정된 마스크 안에서 DiffEdit, BLD, EMILIE가 생성한 EditBench 국소 편집 결과](/assets/img/posts/iterative-multi-granular-image-editing-using-dif/figure7.jpg){: w="700" }
_그림 7. 맨 위 행의 입력 마스크와 지시를 기준으로 아래 세 방법의 국소 편집 결과를 비교한다._

기울기 제어를 끈 제거 실험(ablation)에서는 자홍색 꽃을 추가하라는 지시에 고양이의 몸까지 자홍색으로 바뀌었고, 생일 케이크는 장면의 큰 부분을 차지했다. 제어를 켰을 때는 두 예시 모두 마스크로 지정한 고양이 옆 영역에 요청한 물체가 나타났다.

논문 표 1의 [CLIP](/posts/transferable-visual-models-from-natural-language/) 점수는 편집 이미지와 입력 지시의 유사도를 측정한다. BLIP 점수는 편집 이미지에서 캡션을 만든 뒤 그 캡션과 지시의 텍스트 유사도를 계산한다. 두 지표는 EditBench 국소 편집에서 지시의 의미가 결과에 반영된 정도를 평가하며, EMILIE가 두 지표에서 가장 높았다. 괄호 안의 값은 각 기준선 점수에서 같은 행의 EMILIE 점수를 뺀 값이다.

| 지표 | DiffEdit | BLD | EMILIE |
|---|---:|---:|---:|
| 평균 CLIP 점수 | 0.272 (−0.039) | 0.280 (−0.031) | **0.311** |
| 평균 BLIP 점수 | 0.582 (−0.038) | 0.596 (−0.024) | **0.620** |

같은 사용자 연구에서 EditBench의 국소 편집 결과에 대한 선택 비율은 논문 표 2와 같다.

| 방법 | 선택 비율 |
|---|---:|
| DiffEdit | 4.87% |
| BLD | 13.33% |
| EMILIE | 81.79% |

## 배치 마스크를 활용한 객체 삽입과 삭제 지시의 한계

객체를 삽입할 때는 배치 모델이 후보 영역을 제공할 수 있다. 논문의 OPA 예시에서는 GracoNet이 원본 이미지와 삽입할 객체 이미지를 받아 배치 마스크를 제안한다. EMILIE는 원본 이미지, 배치 마스크, 객체 이미지에서 생성한 캡션을 받아 지정 영역에 새 객체를 합성한다. 저자들은 제시된 사례에서 합성 결과가 GracoNet의 배치 결과보다 배경과 자연스럽게 어우러졌다고 평가했다.

저자들은 첫 지시로 선글라스를 추가한 뒤 두 번째 지시로 제거를 요청했을 때 원본 이미지가 복원되지 않았다고 보고했다. 논문은 이를 앞선 변경을 되돌리는 지시의 한계로 설명하고, 편집별 특징 표현을 분리하는 방안을 후속 연구로 제시한다.
