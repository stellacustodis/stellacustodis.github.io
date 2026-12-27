---
title: "Text-Driven Image Editing via Learnable Regions"
seo_title: "Learnable Regions 논문 리뷰: 마스크 없이 하는 텍스트 이미지 편집"
date: 2026-11-27 14:10:18 +0900
permalink: /posts/text-driven-image-editing-via-learnable-regions/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-editing, clip, stable-diffusion, maskgit]
description: "DINO의 어텐션으로 편집 후보 위치를 찾고, CLIP 기반 손실로 학습한 영역 생성 네트워크가 박스 크기를 고른다. 사용자가 마스크를 그리는 단계 없이 사전학습 편집기로 국소 편집을 수행한다."
related: [diffedit, masactrl, instructpix2pix]
paper:
  authors: "Yuanze Lin, Yi-Wen Chen, Yi-Hsuan Tsai, Lu Jiang, Ming-Hsuan Yang"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["University of Oxford", "UC Merced", "Google"]
  notable_authors: ["Ming-Hsuan Yang"]
  url: "https://yuanze-lin.me/LearnableRegions_page"
---

## 마스크 기반 편집기에 전달할 영역을 찾는다

“빵 옆에 커피 한 잔”이라는 요청에는 그릴 대상과 배치 관계가 담겨 있지만, 이미지에서 바꿀 좌표까지 주어지지는 않는다. 이 논문은 입력 이미지에서 편집 후보를 찾고, 선택한 후보를 박스형 마스크로 만들어 사전학습 이미지 편집기에 넘기는 영역 생성 네트워크(region generation network, RGN)를 제안한다. RGN은 이미지 특징으로 박스 크기를 고른다. 편집 문구는 사전학습 편집기의 입력이며, 편집 결과를 평가해 RGN을 학습하고 추론에서 최종 이미지를 고를 때에도 쓰인다.

마스크 기반 편집은 사용자가 바꿀 픽셀을 지정할 수 있어 국소 편집에 적합하다. 편집할 때마다 경계를 직접 그리는 비용이 든다. 사용자가 마스크를 그리지 않아도 편집 영역을 추정하는 방법이 있다. [DiffEdit](/posts/diffedit/)은 서로 다른 텍스트 조건에서 확산 모델의 예측 차이로 마스크를 만들고, [MasaCtrl](/posts/masactrl/)은 교차 어텐션(cross-attention) 지도에서 마스크를 추출한다.

바운딩 박스(bounding box)는 중심과 크기를 조정해 편집 범위를 지정할 수 있다. 그림 2의 커피 예시에서 가장 넓은 후보 박스를 사용하자 커피가 생기면서 빵의 모양도 달라졌다.

![같은 이미지와 편집 문구에 다른 후보 영역을 적용한 결과](/assets/img/posts/text-driven-image-editing-via-learnable-regions/figure2.jpg){: w="800" }
_그림 2. DINO 자기 어텐션에서 얻은 두 후보와 RGN이 고른 영역에 각각 편집을 적용한다._

## DINO 어텐션이 중심을 정하고 RGN이 크기를 고른다

입력 이미지 $X\in\mathbb R^{3\times H\times W}$에서 $H$와 $W$는 이미지의 높이와 너비이며, $T$는 편집 문구다. DINO의 자기지도 학습(self-supervised learning) 목표로 사전학습한 ViT-B/16에서 두 가지 출력을 가져온다. 마지막 층의 특징 맵 $F\in\mathbb R^{d\times h\times w}$는 후보 박스의 특징을 읽는 데 쓴다. 여기서 $d$는 채널 수이고 $h,w$는 특징 격자의 높이와 너비다. `[CLS]` 토큰을 쿼리로 하는 자기 어텐션(self-attention) 지도에서 점수가 높은 패치 $K$개를 앵커(anchor) $C_1,\ldots,C_K$로 잡는다.

앵커 $C_i$ 하나를 고정하면, $B_j$는 그 앵커를 중심으로 하는 $j\times j$ 정사각형 후보이고 $j=1,\ldots,M$이다. 식 (1)의 관심 영역 풀링(region-of-interest pooling, ROI pooling)은 크기가 다른 박스에서 특징을 읽어 모두 $f_j\in\mathbb R^{d\times l\times l}$로 맞춘다.

$$
f_j = \operatorname{ROI\text{-}pool}(F,B_j).
\tag{1}
$$

식 (2)의 대괄호는 입력 특징을 채널 축으로 이어 붙이는 연산이다. 따라서 한 앵커에 대한 RGN $S$의 입력은 $Md\times l\times l$이고, 출력은 후보별 로짓(logit) $\pi_j$를 담은 길이 $M$의 벡터다. RGN은 합성곱 층 두 개와 선형 층 두 개로 구성되며 연속한 층 사이에 ReLU를 둔다. 실험에서는 앵커당 후보 수 $M$과 풀링 출력의 한 변 $l$을 각각 7로 설정했다.

$$
S([f_1,\ldots,f_M])=[\pi_1,\ldots,\pi_M].
\tag{2}
$$

$\operatorname{softmax}$는 한 앵커에 속한 $M$개 후보의 로짓에 적용한다. 학습에서는 검벨 소프트맥스(Gumbel-Softmax)를 사용해 각 로짓에 $u_j\sim\operatorname{Uniform}(0,1)$에서 얻은 잡음 $g_j=-\log(-\log(u_j))$를 더한다. Straight-through 기울기 추정은 순전파에서 $\arg\max$로 박스 하나를 고르고, 역전파에서는 미분 가능한 소프트맥스 출력을 사용한다. 이 구조로 순전파의 박스 선택을 유지하면서 선택 점수에 학습 신호를 전달할 수 있다.

편집기에는 선택한 박스로 만든 마스크, 원본 이미지 $X$, 편집 문구 $T$를 전달한다. 식 (1)은 특징 맵에서 박스에 해당하는 특징을 읽고, 마스크는 편집기에 같은 이미지 영역을 지정한다. 구현에서는 두 연산에 전달하는 좌표가 원본의 같은 영역을 가리키도록 맞춰야 한다.

![DINO 앵커 초기화, RGN 박스 선택, 이미지 편집, CLIP 학습 신호의 흐름](/assets/img/posts/text-driven-image-editing-via-learnable-regions/figure3.jpg){: w="800" }
_그림 3. 왼쪽은 편집 결과를 CLIP으로 평가해 RGN을 학습하는 과정이고, 오른쪽은 학습한 영역 생성 모델을 사용해 최종 이미지를 고르는 과정이다. 그림에는 앵커당 박스 후보 세 개를 예시로 표시했다._

## CLIP으로 편집의 목표, 변화 방향, 구조를 평가한다

RGN이 선택한 박스로 생성한 이미지를 $X_o$라고 하자. 학습 손실은 결과가 목표 문구에 가까운지, 편집 전후의 변화가 요청한 방향을 따르는지, 원본의 시각적 구조를 보존하는지를 함께 평가한다. 식 (3)의 가중치 $\lambda_C,\lambda_S,\lambda_D$는 실험에서 모두 1이다.

$$
\mathcal L
=\lambda_C\mathcal L_{\text{Clip}}
+\lambda_S\mathcal L_{\text{Str}}
+\lambda_D\mathcal L_{\text{Dir}}.
\tag{3}
$$

$E_v$와 $E_t$는 각각 CLIP의 이미지 인코더와 텍스트 인코더이며, $\mathcal{D}_{\cos}$는 코사인 거리(cosine distance)다. 식 (4)는 두 인코더의 마지막 층에서 얻은 표현을 사용해 편집 결과 $X_o$와 목표 문구 $T$ 사이의 거리를 줄인다.

$$
\mathcal L_{\text{Clip}}=\mathcal{D}_{\cos}(E_v(X_o),E_t(T)).
\tag{4}
$$

식 (5)에서 $f_{X_o}$와 $f_X$는 각각 편집 이미지와 원본 이미지에 대한 CLIP 이미지 인코더의 마지막 층 특징이다. $Q(f)$는 특징의 자기 유사도(self-similarity) 행렬을 뜻한다. 두 행렬의 차이에 노름을 적용하면 편집으로 특징 사이의 관계가 얼마나 달라졌는지 손실에 반영할 수 있다. 저자들은 이 항으로 질감이나 외형을 바꾸면서도 원본 객체의 공간 배치를 보존하도록 유도한다.

$$
\mathcal L_{\text{Str}}=\left\|Q(f_{X_o})-Q(f_X)\right\|_2.
\tag{5}
$$

식 (6)은 이미지와 텍스트 양쪽에서 편집 전후의 임베딩 차분을 구하고, 두 변화 벡터 사이의 코사인 거리를 줄인다. $T_{\text{ROI}}$는 원본에서 편집할 관심 영역을 가리키는 텍스트다. 예를 들어 목표 문구가 꽃이 많이 핀 큰 나무를 묘사한다면, 원문의 예에서 기준 텍스트는 `tree`다. 이때 이미지 변화는 `tree`에서 목표 문구로 향하는 텍스트 임베딩의 방향과 비교된다.

$$
\mathcal L_{\text{Dir}}
=\mathcal{D}_{\cos}\!\left(E_v(X_o)-E_v(X),\,E_t(T)-E_t(T_{\text{ROI}})\right).
\tag{6}
$$

저자들은 그림 8의 손실 제거 실험(ablation study)에서 방향 손실을 뺀 결과가 문구의 맥락을 충분히 따르지 못했다고 설명한다. 구조 손실을 뺀 결과에서는 원본 고양이의 앉은 자세가 사라졌고, 전체 손실을 사용한 결과에서는 개가 앉은 자세를 유지했다.

![방향 손실과 구조 손실을 각각 제거한 결과 및 전체 손실을 사용한 결과](/assets/img/posts/text-driven-image-editing-via-learnable-regions/figure8.jpg){: w="700" }
_그림 8. 편집 문구는 ‘사랑스러운 개의 고화질 사진’이다. 왼쪽부터 원본, 방향 손실을 뺀 결과, 구조 손실을 뺀 결과, 전체 손실을 적용한 결과다._

## 앵커별 편집 결과를 텍스트와 원본으로 순위화한다

식 (7)의 $S$는 편집 이미지 한 장의 품질 점수다. $S_{\text{t2i}}$는 편집 문구와 편집 이미지의 코사인 유사도이고, $S_{\text{i2i}}$는 원본과 편집 이미지의 코사인 유사도다. 두 점수 모두 CLIP 인코더의 마지막 층 특징으로 계산한다.

$$
S=\alpha\cdot S_{\text{t2i}}+\beta\cdot S_{\text{i2i}}.
\tag{7}
$$

논문의 설정은 $\alpha=2,\ \beta=1$이다. 이 가중치에서 두 후보를 비교하면, 원본 유사도가 상대보다 $\delta>0$만큼 낮은 후보는 텍스트 유사도에서 상대를 $\delta/2$보다 큰 차이로 앞설 때 더 높은 최종 점수를 받는다.

```text
F와 앵커 목록 ← 입력 이미지 X에서 DINO 특징과 [CLS] 어텐션으로 계산
각 앵커 C_i에 대해
    C_i 중심의 M개 박스 특징을 풀링하고 RGN으로 점수화
    최고점 박스의 마스크와 문구 T를 편집기에 전달해 원본 X에서 편집 이미지 X_o를 생성
    식 (7)로 X_o의 품질 점수를 계산
품질 점수가 가장 높은 편집 이미지를 반환
```

한 앵커에서 박스 $M$개를 점수화한 뒤 하나를 편집기에 넘기므로, 최종 순위에 오르는 편집 이미지는 $K$장이다. 앵커를 늘려 후보 위치를 더 탐색하면 편집기로 생성할 이미지 수도 늘어난다.

## Unsplash 이미지 편집에서 문구 정합성과 원본 충실도를 비교했다

저자들은 Unsplash에서 다양한 객체를 담은 고해상도 이미지를 수집했다. 기본 편집 모델은 사전학습된 Stable Diffusion-v-1-2이며, 편집 결과를 평가하는 CLIP에는 ViT-B/16 가중치를 사용했다. 주요 실험에서 RGN은 A5000 GPU 두 장으로 5에폭 학습했으며, Adam의 초기 학습률은 0.003이었다. 결과 이미지에 초해상도 모델을 적용하지 않았다.

기본 편집 모델을 사용한 정성 평가에는 단일 객체, 복수 객체, 객체 간 공간 관계, 여러 문장으로 이루어진 프롬프트가 포함됐다. 그림 5에서 저자들은 [InstructPix2Pix](/posts/instructpix2pix/)가 배경까지 바꾼 사례와 DiffEdit·MasaCtrl이 여러 객체를 요청한 문구를 충분히 따르지 못한 사례를 보고한다. 비교 방법은 공식 구현으로 실행했으며, DiffEdit의 결과는 제3자 구현으로 얻었다.

![입력 이미지와 다섯 비교 방법 및 RGN을 적용한 편집 결과](/assets/img/posts/text-driven-image-editing-via-learnable-regions/figure5.jpg){: w="800" }
_그림 5. 같은 입력과 문구에서 요청한 객체가 반영되는지, 배경 등 원본의 내용이 보존되는지를 함께 비교한다._

사용자 연구에는 입력 이미지 60장과 대응 프롬프트를 사용했다. 참가자 203명은 각자 40쌍을 평가했다. 참가자는 원본 이미지와 편집 문구를 보고, 제안 방법과 비교 방법 하나의 결과 중 문구를 더 잘 따르면서 원본에 충실한 쪽을 골랐다. 연구진은 참가자별로 이미지와 비교 방법을 무작위로 선택하고, 쌍 안에서 두 결과의 제시 순서를 섞었다. 표 1의 쌍대 비교에서는 각 비교 방법을 같은 횟수로 평가했다.

| 비교 방법 | 제안 방법 선호율 (평균 ± 표준편차) |
|---|---:|
| Plug-and-Play | 80.5% ± 1.9% |
| InstructPix2Pix | 73.2% ± 2.2% |
| Null-text Inversion | 88.2% ± 1.6% |
| DiffEdit | 91.9% ± 1.3% |
| MasaCtrl | 90.8% ± 1.4% |
| 전체 평균 | 84.9% |

제안 방법은 다섯 비교에서 모두 과반의 선택을 받았다. 제안 방법의 선호율은 InstructPix2Pix와 비교했을 때 가장 낮았고, DiffEdit과 비교했을 때 가장 높았다.

## 학습된 박스와 무작위 크기 박스의 쌍대 비교

표 2의 영역 생성 비교에서 저자들은 두 대조군에 제안 방법과 같은 수의 앵커를 사용했다. 각 대조군에서 식 (7)의 점수가 가장 높은 편집 이미지를 골라 사용자에게 제시했다. 한 대조군은 이미지 전체에서 앵커를 균등 샘플링하고, 다른 대조군은 제안 방법과 동일한 DINO 앵커를 사용한다. 두 대조군 모두 박스의 높이와 너비를 각각 $[0,H]$와 $[0,W]$에서 균등 샘플링한다. 저자들은 무작위 앵커 대조군에서 이미지 경계를 넘어가는 박스를 잘라 경계 안으로 맞췄다고 명시한다.

| 박스 생성 대조군 | 제안 방법 선호율 (평균 ± 표준편차) |
|---|---:|
| 무작위 앵커 + 무작위 크기 | 83.9% ± 2.6% |
| DINO 앵커 + 무작위 크기 | 71.0% ± 3.2% |

표 2에서 DINO 대조군과의 비교는 앵커 위치와 최종 순위 기준을 공유한 상태에서도 제안 방법이 더 자주 선택됐음을 보여 준다. 제안 방법은 정사각형 후보를 학습된 점수로 고르고, 대조군은 높이와 너비를 별도로 샘플링한다. 따라서 이 비교에는 후보 박스의 형태와 크기 선택 방식의 차이가 함께 반영된다.

## MaskGIT에도 박스형 마스크를 연결할 수 있다

Stable Diffusion은 연속 잠재공간에서 확산 U-Net을 사용한다. MaskGIT와 Muse는 벡터 양자화(vector quantization, VQ) 오토인코더가 만든 이산 토큰 위에서 동작하는 비자기회귀 트랜스포머(non-autoregressive transformer) 계열이다. 논문은 이 두 트랜스포머의 잠재공간에서 편집 마스크를 박스형 영역으로 다룬다. 박스는 RGN과 서로 다른 편집 모델을 연결하는 공통 입력이 된다.

트랜스포머 실험에는 공식 MaskGIT 모델을 사용했고, 편집 문구를 해당 모델이 학습한 클래스 어휘로 제한했다. 그림 6에서 저자들은 배경을 보존하면서 지정된 클래스에 맞게 편집한 예시를 제시한다.

![MaskGIT에 사자, 수탉, 고양이 얼굴을 요청한 편집 예시](/assets/img/posts/text-driven-image-editing-via-learnable-regions/figure6.jpg){: w="800" }
_그림 6. 왼쪽부터 사자, 수탉, 고양이 얼굴을 요청한 MaskGIT 편집 결과다._

## 배경에 잡힌 앵커는 박스 선택의 범위를 제한한다

저자들은 그림 7의 실패 사례에서 앵커가 배경에 놓이는 등 초기 위치가 부적절하면 편집에 실패할 수 있다고 분석한다. 후보 구성에서 각 박스의 중심은 초기 앵커로 고정된다. 크기 선택으로 박스의 범위를 바꿀 수 있지만, 선택한 박스가 편집 대상과 배경을 함께 포함하면 배경도 의도치 않게 변할 수 있다.

![새와 물고기가 겹친 결과와 고양이의 크기와 자세가 달라진 결과](/assets/img/posts/text-driven-image-editing-via-learnable-regions/figure7.jpg){: w="700" }
_그림 7. 왼쪽은 공중을 날아다니는 큰 물고기, 오른쪽은 선글라스를 쓴 고양이를 요청한 편집에서 나온 실패 사례다._

저자들은 앵커를 초기화하는 자기지도 모델에 따라 편집 성능이 달라질 수 있다고 지적한다. 편집 영역을 더 세밀하게 지정하기 위한 후속 방향으로는 패치 단위의 마스크 표현을 제안한다.
