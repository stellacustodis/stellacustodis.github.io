---
title: "PAIR Diffusion: A Comprehensive Multimodal Object-Level Image Editor"
seo_title: "PAIR Diffusion 논문 리뷰: 구조와 외형을 나눈 객체 단위 편집"
date: 2026-11-26 16:02:02 +0900
permalink: /posts/pair-diffusion-a-comprehensive-multimodal-object/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-editing, controlnet, classifier-free-guidance]
description: "PAIR Diffusion은 객체의 범주와 마스크를 구조 조건으로, 참조 이미지의 시각적 특징을 외형 조건으로 사용한다. 객체 단위 편집에 두 조건을 넣는 방식과 텍스트의 영향을 조절하는 가이던스를 살펴본다."
related: [ldm, ddim]
paper:
  authors: "Vidit Goel, Elia Peruzzo, Yifan Jiang, Dejia Xu, Xingqian Xu, Nicu Sebe, Trevor Darrell, Zhangyang Wang, Humphrey Shi"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Picsart AI Research", "Georgia Institute of Technology", "University of Illinois Urbana-Champaign", "University of Trento", "UT Austin", "UC Berkeley"]
  notable_authors: ["Trevor Darrell"]
  code: "https://github.com/Picsart-AI-Research/PAIR-Diffusion"
---

## 팬옵틱 마스크로 만드는 구조 조건과 외형 벡터

사진에서 자동차의 색과 하늘의 질감을 각각 바꾸려면 어떤 영역에 어떤 외형을 적용할지 지정해야 한다. 텍스트만으로 여러 객체의 윤곽과 질감을 동시에 기술하기는 어렵다. PAIR Diffusion은 객체의 범주와 마스크를 **구조**(structure)로, 색상과 질감 같은 시각적 특징을 **외형**(appearance)으로 나타낸다. 실제 사진에서 두 조건을 얻고 편집할 속성을 바꾼 뒤 새 이미지를 샘플링하므로 원본의 확산 역변환(inversion)이 필요 없다.

논문이 식 (1)에서 모델링하는 분포는 $p(x\mid O,y)$다. 이미지 $x\in\mathbb R^{3\times H\times W}$에 대해 $O$는 객체 조건의 집합이며, $i$번째 객체의 조건은 $o_i=(s_i,f_i)$다. 팬옵틱 분할(panoptic segmentation)에서 얻는 구조 $s_i=(c_i,m_i)$는 범주 $c_i$와 이진 마스크 $m_i\in\{0,1\}^{H\times W}$로 구성된다. 외형 $f_i$를 계산할 때도 같은 객체의 마스크를 쓴다. $y$는 기반 모델이 원래 사용하던 조건이며, Stable Diffusion에서는 텍스트 프롬프트다.

인코더의 $l$번째 블록에서 얻은 특징 맵 $E_G^l(x)$의 크기는 $C\times h\times w$다. $C$는 채널 수이고 $h,w$는 그 블록의 공간 크기다. 식 (2)는 특징 맵에서 객체에 해당하는 위치를 평균해 벡터 $g_i^l\in\mathbb R^C$를 구한다.

$$
g_i^l
=
\frac{\sum_{j,k} E_G^l(x)\odot m_i}
     {\sum_{j,k}m_i}
$$

$j,k$는 공간 위치다. 특징 맵과 마스크를 같은 공간 격자에서 대응시키면 각 채널에서 마스크가 선택한 위치만 더할 수 있다. 이진 마스크의 합은 선택된 위치의 수이므로, 이를 분모로 써서 채널별 평균을 얻는다. 선택된 위치가 하나도 없으면 분모는 0이다.

외형 $f_i=(g_i^{V l_1},g_i^{D l_2},g_i^{D l_3})$는 VGG 초기 블록에서 얻은 벡터 하나와 DINOv2 중간 블록 두 곳에서 얻은 벡터를 담는다. $l_2<l_3$이며, VGG 특징은 색상과 질감 같은 저수준 특성을, DINOv2 특징은 복잡한 객체의 고수준 특성을 전달한다. 공간 평균으로 얻은 외형 벡터를 새 마스크에 배치할 수 있으므로 참조에서 외형을 가져오면서 대상의 윤곽을 따로 지정할 수 있다.

## 외형 벡터를 섞고 마스크를 다시 그린다

| 편집 | 객체 조건에서 바꾸는 값 |
|---|---|
| 외형 변경 | 구조를 유지하고 대상 외형 $f_i$와 참조 이미지의 $j$번째 객체 외형 $f_j^R$을 가중합해 $f'_i=a_0f_i+a_1f_j^R$을 만든다. |
| 형태 변경 | 객체의 범주와 외형을 유지하고 마스크 $m_i$를 새 마스크 $m'_i$로 바꾼다. |
| 객체 추가 | 범주·마스크·외형을 지정한 객체를 조건 집합에 넣는다. 구조와 외형을 모두 참조에서 얻거나, 사용자 스케치로 구조를 지정하고 외형을 참조에서 가져온다. |
| 외형 변주 | 같은 객체 조건으로 다시 샘플링한다. 마스크 평균은 위치별 세부 정보를 압축하며, 확률적 샘플링은 그 조건에서 여러 외형을 만들어 낸다. |

한 객체의 마스크와 외형을 함께 수정하거나 여러 객체에 편집을 조합할 수 있다. 수정한 객체 조건의 집합을 $O'$라고 하면, 편집 결과는 학습된 분포 $p(x\mid O',y)$에서 샘플링한 이미지다.

## Stable Diffusion과 LDM에 공간 조건을 넣는 위치

잡음 제거 모델에 객체별 벡터를 전달할 때는 층별 외형 벡터를 채널 축으로 L2 정규화한 다음 각 객체의 마스크 위치에 채운다. 한 층에서 얻는 외형 맵의 크기는 $C\times H\times W$다. 구조 맵 $S$는 $2\times H\times W$ 크기이며 첫 채널은 범주, 둘째 채널은 객체 형태 정보를 담는다. 세 외형 맵의 묶음을 $F$라 하고, 각 맵에 $S$를 채널 방향으로 이어 붙인 묶음을 $F_s$라 한다.

![객체의 구조와 외형을 추출해 확산 모델을 학습하고 추론에서 두 조건을 편집하는 흐름](/assets/img/posts/pair-diffusion-a-comprehensive-multimodal-object/figure2.jpg){: w="800" }
_그림 2. 왼쪽은 구조와 외형을 조건으로 학습하는 과정이다. 오른쪽은 침대의 외형을 참조에서 가져오고 분할 맵을 수정해 새 이미지를 만드는 과정이다._

Stable Diffusion에서는 구조를 이어 붙인 VGG 기반 조건을 ControlNet의 입력에 넣는다. 두 DINOv2 기반 조건은 각각 제어 모듈의 첫 번째와 두 번째 인코더 블록에서 교차 어텐션(cross-attention)을 거친 특징에 더한다. UC-PAIR Diffusion은 텍스트 조건이 없는 [잠재 확산 모델(latent diffusion model, LDM)](/posts/ldm/)을 기반으로 한다. 이 경우 $F_s$의 특징을 모델 입력에 이어 붙이고 입력 채널 수를 늘린다.

두 모델은 잠재 표현에 더한 잡음과 모델이 예측한 잡음 사이의 제곱 L2 오차를 최소화한다. $z_t$는 시점 $t$에 잡음을 섞은 이미지 잠재 표현이며, $\epsilon$은 그때 사용한 잡음이다. $\epsilon_\theta$는 잠재 표현과 시점, 편집 조건을 받아 잡음을 예측한다. UC-PAIR Diffusion의 학습에서는 텍스트 조건 $y$가 빠진다.

$$
\mathcal L=\left\|\epsilon-\epsilon_\theta(z_t,S,F,y,t)\right\|_2^2
$$

## 텍스트 가이던스는 텍스트 단독 예측에서 구한다

참조 이미지가 공원의 색과 질감을 제공하고 프롬프트가 눈 덮인 공원을 요청하면, 편집 결과에는 두 조건의 영향이 함께 드러나야 한다. 저자들은 외형 조건에 정보가 집중된 학습 설정에서는 외형이 주어졌을 때 텍스트의 영향이 약해질 수 있다고 설명한다. PAIR Diffusion은 텍스트가 만드는 예측 변화량을 구하는 분기에서 구조와 외형을 모두 비운다.

논문은 잡음 잠재 표현 $z_t$에 대한 조건부 로그 밀도의 기울기인 점수(score)를 식 (3)과 같이 분해한다.

$$
\begin{aligned}
\nabla_{z_t}\log p(z_t\mid S,F,y)
={}&\nabla_{z_t}\log p(z_t\mid S,F)\\
 &+\nabla_{z_t}\log p(z_t\mid y)
 -\nabla_{z_t}\log p(z_t).
\end{aligned}
$$

이 등식의 성립 조건은 베이즈 규칙으로 볼 수 있다. 일반적인 결합 점수에는 우변에 더해 $p(S,F,y\mid z_t)/[p(S,F\mid z_t)p(y\mid z_t)]$의 로그 기울기가 생긴다. 두 조건 묶음 $(S,F)$와 $y$가 $z_t$를 주었을 때 조건부 독립이면 이 기울기는 0이다.

분류기 없는 가이던스(classifier-free guidance, CFG)는 점수의 차분을 같은 모델의 잡음 예측으로 계산한다. 모델은 학습 중 조건을 일정 확률로 비워 여러 조건 조합을 처리하도록 학습한다. 같은 $z_t,t$에서 조건을 모두 비운 예측을 $e_0$, 구조만 준 예측을 $e_S$, 구조와 외형을 준 예측을 $e_{SF}$, 텍스트만 준 예측을 $e_y$라 두면, 식 (4)의 가이던스를 적용한 잡음 예측은 다음과 같다.

$$
e_0
+ s_S(e_S-e_0)
+ s_F(e_{SF}-e_S)
+ s_y(e_y-e_0)
$$

$s_S$는 무조건 예측에 구조를 추가한 변화량에, $s_F$는 같은 구조에 외형을 추가한 변화량에 곱한다. $s_y$는 무조건 예측에 텍스트만 추가한 변화량에 곱한다. 식에 필요한 서로 다른 조건 조합은 Stable Diffusion에서 스텝당 네 가지다. 텍스트 항을 생략하는 UC-PAIR Diffusion에서는 세 가지다.

비교에 사용한 식 (5)은 구조와 외형을 준 상태에서 텍스트를 추가하므로 마지막 차분이 $e_{SFy}-e_{SF}$다. $e_{SFy}$는 세 조건을 전부 넣은 예측이다. 그림 6에서 저자들은 같은 시드를 썼고, $(s_S,s_F)$는 위쪽 공원 예시에서 $(8,3)$, 아래쪽 열기구 예시에서 $(6,4)$로 설정했다. 두 방식 모두 $s_y=8$로 비교했을 때 식 (4)의 결과에만 공원의 눈과 하늘의 새가 나타났다. 식 (5)에서 $s_y$를 15와 20으로 높인 결과에도 두 요소는 나타나지 않았다.

![같은 시드에서 제안 가이던스와 텍스트 강도를 높인 비교 가이던스의 결과](/assets/img/posts/pair-diffusion-a-comprehensive-multimodal-object/figure6.jpg){: w="800" }
_그림 6. 열 (a)와 (b)는 같은 가이던스 강도에서 식 (4)와 식 (5)를 비교한다. 열 (c)와 (d)는 식 (5)의 텍스트 강도를 높인 결과다._

## COCO로 미세조정한 모델의 외형·형태 편집

저자들은 COCO로 미세조정한 Stable Diffusion 기반 모델을 실제 사진 편집의 정성 평가에 사용했다. 국소 편집에는 마스크를 사용한 샘플링으로 대상 영역을 제한했다. 그림에 별도 프롬프트가 표시되지 않은 경우에는 편집 객체의 범주로 `A picture of {category}`를 구성했다. 텍스트의 영향을 높이는 예시에는 $s_y>s_F$를, 참조 외형을 더 강조하는 예시에는 $s_y<s_F$를 사용했다.

외형 편집의 비교 모델은 마스크와 잘라낸 참조 이미지를 입력하도록 조정한 Prompt-Free Diffusion(PFD)이다. 그림 3에서 PAIR Diffusion은 참조 이미지에 따라 하늘의 색과 구름을 바꾸면서 텍스트로 요청한 새를 추가했다. 자동차 편집 결과에서는 참조 이미지의 차체 색이 반영됐으며, PFD의 일부 결과에서는 차체 세부가 뭉개졌다.

![자동차, 하늘, 잔디밭의 외형 편집에서 참조 이미지와 PFD 및 PAIR Diffusion 결과를 나란히 배치한 비교](/assets/img/posts/pair-diffusion-a-comprehensive-multimodal-object/figure3.jpg){: w="800" }
_그림 3. 각 행에서 같은 입력 이미지에 서로 다른 참조 외형을 적용한다. 하늘과 잔디밭 예시에는 새, 꽃, 건초 더미를 지정하는 텍스트 조건도 있다._

객체 추가와 형태 편집은 Paint-by-Example(PBE)과 비교했다. 논문 그림 4에서 PAIR Diffusion은 원형 케이크의 스프링클과 흘러내리는 초콜릿을 각각 사각형 케이크로 옮겼다. 호수 추가 사례에서는 지정한 윤곽을 따라 물과 잔디가 만나는 경계가 생겼다. PBE 결과에서는 케이크가 둥근 형태를 유지했고, 호수 예시 중 하나에서는 물이 추가되지 않았다.

## LSUN Bedroom의 외형 충실도와 CelebA-HQ의 얼굴 구조

저자들은 LSUN의 Bedroom과 Church, CelebA-HQ에서 UC-PAIR Diffusion을 학습했다. 표 1의 외형 제어 실험은 LSUN Bedroom 검증 세트에서 E2EVE의 절차를 따른다. 입력 이미지 집합과 편집 이미지 집합 사이의 FID로 자연스러움을 간접 평가하고, L1으로 편집 영역 밖의 변화를 측정한다. SSIM은 편집 영역이 참조와 얼마나 유사한지 평가한다.

| 모델 | FID ↓ | L1 ↓ | SSIM ↑ |
|---|---:|---:|---:|
| Copy-Paste | 21.37 | 0.0 | 0.87 |
| Inpainting | 8.25 | 0.02 | 0.17 |
| Copy-Paste + Denoise | 9.15 | 0.02 | 0.32 |
| E2EVE | 13.59 | 0.05 | 0.34 |
| PAIR Diffusion | 12.81 | 0.02 | 0.51 |

참조를 직접 붙이는 Copy-Paste는 L1과 SSIM에서 가장 좋은 값을 기록했고 FID는 가장 높았다. Copy-Paste + Denoise는 붙여 넣은 이미지를 [DDIM](/posts/ddim/)으로 역변환한 뒤 LDM으로 잡음을 제거한다. PAIR Diffusion은 Inpainting과 Copy-Paste + Denoise보다 FID와 SSIM이 모두 높아 자연스러움 지표와 참조 충실도 지표의 순위가 갈렸다. E2EVE와 비교하면 표 1의 세 지표에서 모두 앞섰다.

![LSUN Bedroom에서 입력과 참조를 공유하는 세 편집 방법의 결과. 붉은 상자에 편집 영역이 표시됨](/assets/img/posts/pair-diffusion-a-comprehensive-multimodal-object/figure5.jpg){: w="700" }
_그림 5. 각 행은 입력과 참조 이미지 한 쌍을 공유한다. 붉은 상자는 Copy-Paste + Denoise, E2EVE, PAIR Diffusion의 결과에서 편집 영역을 표시한다._

표 2의 구조 제어 실험에는 CelebA-HQ 검증 세트 5,000개를 사용했다. 저자들은 정답 구조 맵으로 이미지를 생성한 뒤, 사전학습한 분할 모델로 생성 이미지를 다시 분할했다. mIoU는 이 분할 결과를 정답 맵과 비교한 값이다. 저자들은 외형 유지를 평가하는 지표로 SSIM도 함께 보고했다.

| 모델 | mIoU ↑ | SSIM ↑ |
|---|---:|---:|
| SEAN | 0.64 | 0.32 |
| PAIR Diffusion | 0.67 | 0.52 |

## VGG와 DINOv2의 L1·LPIPS 비교

표 3은 같은 학습 하이퍼파라미터로 훈련한 외형 인코더 구성을 COCO 검증 세트에서 비교한다. 저자들은 이미지 쌍의 저수준 차이를 L1으로, 지각적 차이를 LPIPS로 평가했다.

| 외형 특징 | L1 ↓ | LPIPS ↓ |
|---|---:|---:|
| VGG만 사용 | 0.1893 | 0.555 |
| DINOv2만 사용 | 0.1953 | 0.549 |
| VGG와 DINOv2 결합 | 0.1891 | 0.545 |

단독 구성에서는 VGG의 L1이 더 낮고 DINOv2의 LPIPS가 더 낮다. 결합 구성은 두 지표에서 모두 가장 낮은 값을 기록했으며, L1에서 VGG 단독 구성과의 차이는 0.0002다.

외형 조건에는 질감만 담긴 이미지도 참조로 쓸 수 있다. 이렇게 얻은 벡터가 전달하는 것은 참조의 시각적 특징이다. 저자들은 참조 객체의 정체성을 더 잘 보존하는 방법과 조명·자세를 독립적으로 제어하는 방법을 후속 과제로 제시했다. 객체 단위 편집을 일관되게 비교할 평가 지표의 표준화도 제안했다.
