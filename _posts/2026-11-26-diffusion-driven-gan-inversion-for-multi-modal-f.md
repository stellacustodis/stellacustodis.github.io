---
title: "Diffusion-driven GAN Inversion for Multi-Modal Face Image Generation"
seo_title: "확산 기반 GAN 역변환 논문 리뷰: 텍스트와 마스크로 얼굴 생성하기"
date: 2026-11-26 00:00:00 +0900
permalink: /posts/diffusion-driven-gan-inversion-for-multi-modal-f/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, gan-inversion, face-generation, multimodal, 3d-aware]
description: "ControlNet이 텍스트와 시각 조건에서 얻은 특징을 StyleGAN과 EG3D의 잠재 코드로 옮기는 방법을 살펴본다. CelebAMask-HQ 실험에서 마스크 정합도와 FID가 어떻게 달라지는지 비교한다."
related: [gan-inversion-a-survey, image-inversion-a-survey-from-gans-to-diffusion, drag-your-gan-interactive-point-based-manipulati, ldm]
paper:
  authors: "Jihyun Kim, Changjae Oh, Hoseok Do, Soohyun Kim, Kwanghoon Sohn"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Yonsei University", "LG Electronics", "Queen Mary University of London", "Korea Institute of Science and Technology (KIST)"]
  code: "https://github.com/1211sh/Diffusion-driven_GAN-Inversion/"
---

## ControlNet의 중간 특징에서 GAN 잠재 코드로

시맨틱 마스크가 얼굴 윤곽과 입 모양을 지정하고 텍스트가 머리색과 안경을 지정하면, 생성된 얼굴은 두 조건을 함께 반영해야 한다. TediGAN은 시각 입력을 잠재 코드로 변환한 뒤 CLIP으로 텍스트 조건에 맞게 코드를 최적화한다. 논문의 비교 사례에서는 텍스트 속성이 반영되면서 얼굴 구조가 입력 마스크와 어긋나기도 했다.

저자들은 웹에서 수집한 비정형 데이터로 학습한 오토인코더와 텍스트 인코더에 의존하는 확산 모델이 얼굴을 직접 생성할 때 사실감이 떨어질 수 있다고 지적한다. 3D 정답 데이터의 부족은 여러 시점의 영상을 직접 생성하도록 학습하는 데도 제약이 된다. 제안 방법은 ControlNet의 교차 어텐션(cross-attention)이 결합한 조건 정보를 특징으로 읽고, 얼굴 합성은 사전 학습된 생성적 적대 신경망(generative adversarial network, GAN) 생성기에 맡긴다. StyleGAN은 2D 얼굴을 생성하고, EG3D는 카메라 시점을 바꿔 얼굴을 렌더링한다.

텍스트 프롬프트를 $c$, 시맨틱 마스크나 스크리블 맵(scribble map)을 $x$라 하자. 잡음 제거(denoising) 단계 $t$에서 인코더 $\mathcal E$는 ControlNet U-Net의 중간 블록에서 특징 $h_t$를, 디코더 블록에서 중간 특징 $f_t$와 교차 어텐션 맵 $a_t$를 가져온다. 식 (1)은 기준 얼굴 $I^{gt}$와 GAN 생성기 $\mathcal G$의 출력 사이의 손실 $\mathcal L$을 최소화하는 잠재 코드 $w_t$를 찾는 문제를 나타낸다.

$$
w_t^* = \operatorname*{arg\,min}_{w_t}
\mathcal L\bigl(I^{gt},\mathcal G(w_t)\bigr).
\tag{1}
$$

논문은 이 문제를 학습 기반 GAN 역변환(GAN inversion)으로 푼다. pSp의 map2style 블록을 바탕으로 만든 매핑 네트워크 $\mathcal M$은 합성곱으로 $h_t$의 공간 해상도를 줄이고, 완전연결층으로 512차원 벡터 $L$개로 구성된 잠재 코드 $w_t^m\in\mathbb R^{L\times512}$를 만든다.

$$
w_t^m=\mathcal M(h_t).
\tag{2}
$$

어텐션 기반 스타일 변조 네트워크(attention-based style modulation network, AbSMNet) $\mathcal T$는 디코더의 $f_t$와 $a_t$에서 기본 코드를 조절할 스케일과 시프트를 계산한다. ControlNet과 GAN 생성기의 가중치는 고정하고 두 연결 모듈을 학습한다.

![ControlNet U-Net에서 가져온 특징이 GAN 잠재 코드로 변환되는 경로](/assets/img/posts/diffusion-driven-gan-inversion-for-multi-modal-f/figure2.png){: w="800" }
_그림 2. 점선으로 표시된 매핑과 스타일 변조 모듈이 같은 잡음 제거 단계의 U-Net 특징을 받는다._

## 디코더의 교차 어텐션과 스케일·시프트 변조

중간 블록의 $h_t$는 얼굴의 대략적인 구조를 담지만, 공간 해상도가 제한돼 세부 속성을 보존하기 어렵다. 디코더는 스킵 연결(skip connection)을 통해 인코더의 특징도 받는다. $\mathcal T$는 여러 해상도의 디코더 특징에 교차 어텐션 맵을 곱해 머리색이나 입이 벌어진 정도처럼 입력이 지정한 속성과 관련된 영역을 강조한다.

디코더 블록 $n=1,\ldots,N$의 특징을 공통 높이 $H$와 너비 $W$로 업샘플하면 $F_t^n\in\mathbb R^{H\times W\times C_n}$이 된다. $C_n$은 블록 $n$의 특징 채널 수다. 같은 단계와 블록에서 나온 교차 어텐션 출력을 최대 풀링(max pooling)하고 업샘플해 같은 크기의 $A_t^n$을 만든다. 블록별 강조 연산은 $\hat F_t^n=F_t^n\odot A_t^n$이며, $\odot$는 원소별 곱이다.

지역 경로는 블록별 $\hat F_t^n$을 이어 붙여 얼굴 부위별 신호를 전달한다. 전역 경로는 최대 풀링한 어텐션을 프롬프트 단어에 대해 평균한 뒤 $H\times W$로 업샘플해 단일 채널 어텐션 맵 $\bar A_t$를 만든다. 여러 블록의 특징을 집계한 단일 채널 맵 $\bar F_t$에 $\bar A_t$를 원소별로 곱하면 얼굴 전체를 나타내는 $\hat{\bar F}_t$를 얻는다.

지역 특징과 전역 특징은 합성곱과 Leaky ReLU로 구성된 스케일·시프트 네트워크에 들어간다. 식 (3)의 스케일 경로는 지역 출력 $\hat F_t^{\gamma l}$에 학습 가능한 가중치 $\alpha_t^\gamma$를, 전역 출력 $\hat F_t^{\gamma g}$에 $1-\alpha_t^\gamma$를 곱해 합친다. map2style은 스케일과 시프트의 특징을 각각 $w_t^\gamma,w_t^\beta\in\mathbb R^{L\times512}$로 변환한다.

![지역 특징과 전역 특징에서 스케일·시프트 코드를 만드는 구조](/assets/img/posts/diffusion-driven-gan-inversion-for-multi-modal-f/figure4.png){: w="700" }
_그림 4. 지역 특징은 블록별 맵을 이어 붙인 뒤 스케일·시프트 경로에 들어가고, 전역 특징은 단일 맵으로 들어간다._

기본 코드에 $w_t^\gamma$를 원소별로 곱하고 $w_t^\beta$를 원소별로 더하면 최종 코드 $w_t$를 얻는다. 세 코드의 크기가 같으므로 $w_t$도 $L\times512$를 유지한다. GAN 생성기는 이 코드에서 단계 $t$의 출력 $I'_t$를 생성한다.

$$
w_t=w_t^m\odot w_t^\gamma\oplus w_t^\beta.
\tag{4}
$$

$$
I'_t=\mathcal G(w_t).
\tag{5}
$$

## 원본 얼굴과 최종 확산 영상을 사용하는 손실

$I_0^d$는 전체 역확산이 끝났을 때 ControlNet이 생성한 영상이다. 두 연결 모듈은 각각 상대 모듈을 고정한 상태에서 학습하며, 모듈에 따라 GAN 생성기에 넣는 코드와 재구성·지각 손실의 기준 영상이 달라진다.

| 학습 모듈 | 고정하는 연결 모듈 | GAN 출력 | 재구성·지각 손실의 기준 | 정체성 손실의 기준 |
|---|---|---|---|---|
| $\mathcal M$, 식 (6) | $\mathcal T$ | $\mathcal G(w_t^m)$ | 원본 얼굴 $I^{gt}$ | $I^{gt}$ |
| $\mathcal T$, 식 (7) | $\mathcal M$ | $\mathcal G(w_t)$ | ControlNet 최종 출력 $I_0^d$ | $I^{gt}$ |

GAN 출력을 $I$, 표의 재구성 기준을 $J$라 두면, 재구성 항 $\lVert J-I\rVert_2$는 픽셀 공간의 차이를 줄인다. 지각 손실(perceptual loss)은 특징 추출기 $\mathcal F$가 얻은 표현 사이의 차이를 줄인다. 얼굴 정체성(identity) 손실 $1-\cos(\mathcal R(I^{gt}),\mathcal R(I))$은 사전 학습된 ArcFace $\mathcal R$로 원본과 출력의 얼굴 임베딩을 비교한다. 이 구성에서 $\mathcal T$는 $I_0^d$가 반영한 텍스트와 시각 조건을 픽셀과 특징 수준에서 따라가면서도 원본 얼굴과의 정체성 유사도를 유지하도록 학습된다. 두 손실에는 잠재 코드가 평균 잠재 코드 $\bar w$에 가까워지도록 유도하는 정규화 항도 포함된다.

역확산은 $t=T$에서 $t=0$으로 진행한다. 그림 3에서 저자들은 초반에 텍스트 관련 특징이 더 뚜렷하고, 끝에 가까워지면 시각 입력의 구조가 더 잘 보존되는 양상을 관찰했다. 논문은 이렇게 단계마다 달라지는 신호를 활용하기 위해 여러 $t$에서 두 모듈을 학습한다. 변조 모듈의 재구성·지각 손실은 각 $t$의 특징으로 만든 GAN 출력을 최종 확산 영상 $I_0^d$와 비교한다.

![잡음 제거 초반과 마지막 단계의 교차 어텐션 및 강조된 중간 특징](/assets/img/posts/diffusion-driven-gan-inversion-for-multi-modal-f/figure3.jpg){: w="700" }
_그림 3. (b)는 역확산의 양 끝 단계에서 얻은 어텐션 맵을 비교하고, (c)는 첫 번째 블록에서 어텐션을 적용한 특징을 보여 준다._

## CelebAMask-HQ에서 갈린 FID와 마스크 정합도

CelebAMask-HQ는 RGB 얼굴 영상 30,000장과 피부·눈·입 등의 얼굴 구성 요소 19개 범주를 표시한 시맨틱 마스크를 제공한다. 실험에는 각 얼굴에 대응하는 속성 설명을 사용했으며, 스크리블 입력은 RGB 영상에 PiDiNet을 적용해 만들었다. 저자들은 StyleGAN을 사용하는 2D 설정과 EG3D를 사용하는 다시점 설정에 공통 데이터와 손실 항을 적용했다. 3D 얼굴을 렌더링하는 데 필요한 카메라 파라미터는 별도로 계산했다.

정량 평가에서 보고한 입력 샘플 규모는 2천 쌍이며, 비교 출력은 $256\times256$으로 다운샘플했다. FID는 생성 영상과 실제 영상의 특징 분포 차이를, LPIPS는 영상 사이의 지각적 거리를 측정한다. 평가 절은 구조 유사도 지표를 MS-SSIM으로 설명하고, 표 1에서는 SSIM으로 표기한다. ID는 텍스트 적용 전후의 평균 얼굴 정체성 유사도다. 픽셀 정확도(ACC)와 평균 교집합 대 합집합 비율(mIoU)은 마스크 조건에서 입력과 생성 결과의 공간적 정합도를 측정한다.

| 입력 조건 | 방법 | 생성 모델 계열 | 도메인 | FID ↓ | LPIPS ↓ | SSIM ↑ | ID ↑ | ACC (%) ↑ | mIoU (%) ↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 텍스트 + 마스크 | TediGAN | GAN | 2D | 54.83 | 0.31 | 0.62 | 0.63 | 81.68 | 40.01 |
| 텍스트 + 마스크 | IDE-3D | GAN | 3D | 39.05 | 0.40 | 0.41 | 0.54 | 47.07 | 10.98 |
| 텍스트 + 마스크 | Unite and Conquer (UaC) | 확산 | 2D | 45.87 | 0.38 | 0.59 | 0.32 | 81.49 | 42.68 |
| 텍스트 + 마스크 | ControlNet | 확산 | 2D | 46.41 | 0.41 | 0.53 | 0.30 | 82.42 | 42.77 |
| 텍스트 + 마스크 | Collaborative Diffusion | 확산 | 2D | 48.23 | 0.39 | 0.62 | 0.31 | 74.06 | 30.69 |
| 텍스트 + 마스크 | 제안 방법 | GAN | 2D | 46.68 | 0.30 | 0.63 | 0.76 | 83.41 | 43.82 |
| 텍스트 + 마스크 | 제안 방법 | GAN | 3D | 44.91 | 0.28 | 0.64 | 0.78 | 83.05 | 43.74 |
| 텍스트 + 스크리블 | ControlNet | 확산 | 2D | 93.26 | 0.52 | 0.25 | 0.21 | — | — |
| 텍스트 + 스크리블 | 제안 방법 | GAN | 2D | 55.60 | 0.32 | 0.56 | 0.72 | — | — |
| 텍스트 + 스크리블 | 제안 방법 | GAN | 3D | 48.76 | 0.34 | 0.49 | 0.62 | — | — |

마스크 조건에서 제안한 2D 모델은 ACC와 mIoU가 가장 높고, 제안한 3D 모델은 LPIPS가 가장 낮고 SSIM과 ID가 가장 높았다. 2D 비교에서는 UaC와 ControlNet의 FID가 제안한 2D 모델보다 낮았고, 3D 비교에서는 IDE-3D가 가장 낮은 FID를 기록했다. 이 비교의 IDE-3D는 텍스트 조건을 처리하도록 CLIP 손실로 학습했으며, 얼굴 잠재 코드 추정에 RGB 영상도 입력받았다.

스크리블 조건에서는 제안한 2D·3D 모델 모두 2D ControlNet보다 FID와 LPIPS가 낮고 SSIM과 ID가 높았다. 제안 모델끼리 비교하면 3D 모델이 더 낮은 FID를 얻었고, 2D 모델이 LPIPS·SSIM·ID에서 앞섰다.

## 마스크를 고정한 속성 변경과 EG3D의 다시점 출력

2D 비교에서는 같은 시맨틱 마스크에 세 문장을 적용했다. 제시된 사례에서 TediGAN은 텍스트 속성을 반영하면서 마스크 구조와 어긋나는 영역을 만들었고, UaC는 마스크 구조를 따르면서 입력에 없던 안경을 추가하기도 했다. 제안 방법의 예시는 머리선, 얼굴 위치, 입 모양을 유지하면서 문장에 따라 속성을 바꿨다.

![같은 시맨틱 마스크에 세 가지 텍스트를 적용한 2D 얼굴 비교](/assets/img/posts/diffusion-driven-gan-inversion-for-multi-modal-f/figure5.jpg){: w="800" }
_그림 5. 각 마스크의 (a)–(c)는 서로 다른 텍스트 조건에 대응한다._

3D 비교에서 저자들은 IDE-3D가 정면 마스크와 잘 맞았지만, 비정면 마스크와 텍스트 속성의 반영에는 어려움을 보였다고 보고했다. 제안 방법이 비정면 마스크와 텍스트를 반영한 얼굴을 여러 카메라 시점에서 렌더링한 예도 제시했다.

![텍스트와 시맨틱 마스크를 조건으로 생성한 얼굴의 여러 카메라 시점](/assets/img/posts/diffusion-driven-gan-inversion-for-multi-modal-f/figure6.jpg){: w="800" }
_그림 6. (a)와 (b)는 같은 마스크에 서로 다른 텍스트를 적용하고, (c)와 (d)는 같은 텍스트에 서로 다른 마스크를 적용한다._

텍스트와 스크리블을 함께 사용한 사례에서는 ControlNet과 제안 방법 모두 두 조건을 반영했다. 저자들은 ControlNet이 일부 조건의 특징을 강하게 강조하는 경향을 관찰했다.

![스크리블 조건에서 ControlNet 결과와 EG3D의 여러 시점 결과 비교](/assets/img/posts/diffusion-driven-gan-inversion-for-multi-modal-f/figure7.jpg){: w="700" }
_그림 7. 두 방법의 출력을 입력 시점에서 비교하고, EG3D를 사용한 결과는 새 카메라 시점에서도 제시한다._

## 스타일 변조와 학습 기준 영상의 구성 요소 비교

표 2는 텍스트와 시맨틱 마스크를 쓰는 3D 얼굴 생성의 구성 요소 제거 실험(ablation study)이다. (a), (b), (e)는 변조 모듈과 교차 어텐션의 효과를, (c), (d), (e)는 학습 기준 영상의 효과를 비교한다. (a)는 매핑만 활성화한 행으로, 원본과 최종 확산 출력 열에 모두 체크가 있다. 이 체크는 행 단위의 기준 영상 조건을 나타낸다. 앞 절의 손실 표는 일반 학습에서 각 손실 항에 적용하는 기준 영상을 보여 준다.

| 행 | 매핑 $\mathcal M$ | 변조 $\mathcal T$ | 어텐션 $A_t$ | 원본 $I^{gt}$ | 확산 출력 $I_0^d$ | FID ↓ | LPIPS ↓ | ID ↑ | ACC (%) ↑ |
|---|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|---:|
| (a) | ✓ | — | — | ✓ | ✓ | 62.08 | 0.29 | 0.62 | 81.09 |
| (b) | ✓ | ✓ | — | ✓ | ✓ | 48.68 | 0.28 | 0.66 | 82.86 |
| (c) | ✓ | ✓ | ✓ | — | ✓ | 54.27 | 0.31 | 0.58 | 80.58 |
| (d) | ✓ | ✓ | ✓ | ✓ | — | 61.60 | 0.29 | 0.62 | 80.04 |
| (e) | ✓ | ✓ | ✓ | ✓ | ✓ | 44.91 | 0.28 | 0.78 | 83.05 |

그림 8(b)의 매핑만 사용한 결과는 얼굴과 눈의 대략적인 윤곽을 보존했다. 교차 어텐션 없이 스타일 변조를 추가한 그림 8(c)의 사례에서는 머리색과 입이 벌어진 정도가 더 잘 드러났다. 같은 두 설정을 비교한 표 2의 (a)에서 (b)로 갈 때 FID는 62.08에서 48.68로 낮아졌고 ACC는 81.09에서 82.86으로 높아졌다. 교차 어텐션까지 적용한 표 2(e)는 (b)보다 FID가 낮고 ID가 높았다. 두 행의 LPIPS는 표에 표시된 정밀도에서 0.28로 같았다.

표 2에서 $I_0^d$를 쓴 (c)는 $I^{gt}$를 쓴 (d)보다 ACC가 높았다. 표 2(c)와 대응하는 그림 9(b)에서는 턱수염과 머리 윤곽이 입력에 더 가깝게 표현됐다. 표 2(d)는 (c)보다 LPIPS가 낮고 ID가 높았다. 두 기준 영상을 사용한 표 2(e)는 이 실험에서 가장 낮은 FID와 가장 높은 ID·ACC를 기록했다.

## 실사 얼굴 GAN의 다시점 스타일 전이와 적용 범위

3D 얼굴 스타일 전이에서는 손실의 기준 얼굴 $I^{gt}$를 $I_0^d$로 대체해 학습했다. 저자들은 추가 데이터셋이나 CLIP 손실 없이 은발 엘프, 그리스 조각상, 좀비를 여러 시점에서 렌더링한 예를 제시했다.

![은발 엘프, 그리스 조각상, 좀비 조건에서 생성한 다시점 얼굴](/assets/img/posts/diffusion-driven-gan-inversion-for-multi-modal-f/figure10.jpg){: w="700" }
_그림 10. 텍스트로 지정한 스타일의 확산 특징을 EG3D 잠재 공간에 매핑한 결과다._

저자들은 예술적 스타일의 개별 속성이 GAN의 실사 얼굴 도메인과 크게 다를수록 전이에 제약이 있다고 설명한다. 3D 스타일 전이를 개선하기 위한 후속 과제로는 입력 포즈에 대응하는 확산 특징을 GAN 잠재 공간에 매핑하는 방법을 제시했다.
