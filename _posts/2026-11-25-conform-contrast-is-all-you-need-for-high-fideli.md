---
title: "CONFORM: Contrast is All You Need For High-Fidelity Text-to-Image Diffusion Models"
seo_title: "CONFORM 논문 리뷰: 대조 손실로 텍스트-이미지 정합 높이기"
date: 2026-11-25 22:37:53 +0900
permalink: /posts/conform-contrast-is-all-you-need-for-high-fideli/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, text-to-image, cross-attention, contrastive-learning]
description: "CONFORM은 객체와 속성 토큰의 교차 어텐션 지도에 대조 손실을 적용해 생성 중간 상태를 갱신한다. Stable Diffusion과 Imagen에서 객체 누락, 속성 결합, 수량 오류를 어떻게 줄였는지 살펴본다."
related: [attend-and-excite-attention-based-semantic-guida, enhancing-mmdit-based-text-to-image-models-for-s, prompt-to-prompt-image-editing-with-cross-attent, generating-images-of-rare-concepts-using-pre-tra]
paper:
  authors: "Tuna Han Salih Meral, Enis Simsar, Federico Tombari, Pinar Yanardag"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Virginia Tech", "ETH Zurich", "Technical University of Munich", "Google"]
  url: "https://conform-diffusion.github.io"
---

## 객체가 빠지거나 색이 뒤섞일 때의 교차 어텐션

CONFORM은 같은 대상에 속하는 토큰의 교차 어텐션(cross-attention) 지도는 서로 가까워지고, 다른 대상에 속하는 지도의 유사도는 낮아지도록 대조 손실을 구성한다. 이 손실로 Stable Diffusion(SD)과 Imagen의 생성 중간 상태를 갱신한다. 사전 학습된 모델의 가중치는 고정한다. [CONFORM 프로젝트](https://conform-diffusion.github.io)

논문의 그림 2는 세 가지 생성 오류를 토큰별 어텐션 지도와 함께 보여 준다. 곰과 코끼리를 함께 요청했을 때 기본 모델에서 두 명사의 지도가 크게 겹쳤고, 코끼리만 나왔다. 보라색 왕관과 노란색 여행 가방을 요청한 SD 사례에서는 색 토큰의 반응 영역이 각 물체에 제대로 대응하지 않았고, 노란색이 왕관에 섞였다. 개 한 마리와 고양이 두 마리를 요청한 Imagen 사례에서는 고양이 토큰의 반응이 한 영역에 집중됐고, 이미지에도 고양이 한 마리만 나타났다.

Attend & Excite(A&E)는 누락된 토큰에 대한 반응을 높인다. 논문은 서로 다른 대상의 최대 반응 위치가 가까운 경우 이 접근이 대상 분리를 충분히 유도하기 어렵다고 지적한다. Divide & Bind(D&B)는 객체 누락 방지와 속성 결합에 별도의 목적함수를 사용한다. A-Star는 개념 간 중첩과 역확산 단계 사이의 어텐션 지도 변화를 줄인다.

## 색과 물체를 묶는 양성 쌍, 대상을 가르는 음성 쌍

SD는 오토인코더의 잠재 공간에서 확산을 수행하고, Imagen은 픽셀 공간에서 생성한 결과를 두 단계의 초해상도 확산 모델로 확대한다. 논문의 표기에서 $z_t$는 역확산 시간 $t$의 상태이며, 각각 잠재 표현과 픽셀 표현에 해당한다. 프롬프트 $\mathcal P$를 인코딩한 조건 $c(\mathcal P)$는 U-Net에 전달된다. 텍스트 인코더는 SD에서 CLIP, Imagen에서 T5 XL이다.

시간 $t$의 교차 어텐션 지도 $A_t$는 $\mathbb R^{h\times w\times l}$ 형태로 볼 수 있다. $h,w$는 공간 특징 맵의 높이와 너비이고, $l$은 텍스트 임베딩의 시퀀스 길이다. CONFORM은 주로 $16\times16$ 해상도의 지도를 사용한다. 토큰 하나에 해당하는 지도의 두 공간축을 펼치면, 같은 해상도의 토큰별 공간 반응을 길이 $hw$의 벡터로 비교할 수 있다.

‘빨간 배낭과 초록색 여행 가방’에서는 `red`와 `backpack`이 한 그룹을, `green`과 `suitcase`가 다른 그룹을 이룬다. 같은 그룹의 지도끼리는 양성 쌍(positive pair), 다른 그룹의 지도끼리는 음성 쌍(negative pair)이다. 현재 단계의 `red`를 기준으로 보면 같은 단계의 `backpack`은 양성이고 `green`, `suitcase`는 음성이다.

그림 3에서 기본 SD의 색 속성 지도는 역확산이 진행되면서 반응이 흩어지는 양상을 보인다. CONFORM은 반응의 공간적 일관성을 유지하기 위해 현재 $t$의 지도와 역확산 순서상 직전인 $t+1$의 지도를 함께 비교한다. 현재 `red`를 기준으로 직전 단계의 `red`와 `backpack`을 양성 후보에, `green`과 `suitcase`를 음성 후보에 더한다. 단계 사이의 양성 쌍은 현재 속성 지도가 직전 단계의 같은 속성 및 물체 지도와 비슷한 위치에 반응하도록 유도한다.

![초록색 안경과 노란색 시계에 대한 Stable Diffusion과 CONFORM의 단계별 어텐션](/assets/img/posts/conform-contrast-is-all-you-need-for-high-fideli/figure3.jpg){: w="700" }
_그림 3. ‘초록색 안경과 노란색 시계’에서 색과 물체 토큰의 평균 및 단계별 어텐션 지도. (a) 기본 SD. (b) CONFORM._

## InfoNCE 경사로 역확산 상태 갱신하기

기준 지도 $A^j$에서 $j$는 토큰과 역확산 단계의 조합을 가리킨다. $j^+$는 기준 지도와 같은 그룹에 속하는 양성 한 개의 인덱스이고, $j^-_1,\ldots,j^-_N$은 다른 그룹에 속하는 음성 $N$개의 인덱스다. 논문은 양성 쌍 하나에 대한 InfoNCE 손실을 식 (3)으로 정의한다.

$$
\mathcal L =
-\log
\frac{\exp\!\left(\mathrm{sim}(A^j,A^{j^+})/\tau\right)}
{\displaystyle\sum_{n\in\{j^+,j^-_1,\ldots,j^-_N\}}
\exp\!\left(\mathrm{sim}(A^j,A^n)/\tau\right)}
\tag{3}
$$

분모에서는 양성 한 개가 기준 지도의 모든 음성과 경쟁한다. CONFORM은 양성 쌍마다 이 손실을 계산하고 모든 양성 쌍에 대해 평균한다.

$\mathrm{sim}$은 두 지도를 펼친 공간 벡터 $u,v\in\mathbb R^{hw}$의 코사인 유사도(cosine similarity)다. 식 (4)는 두 벡터의 노름이 양수일 때 정의된다. 어느 한 지도의 공간 반응 전체에 양의 배율을 곱하면 분자와 분모에서 그 배율이 상쇄된다. 따라서 두 지도의 유사도는 공간 반응의 분포에 따라 달라진다.

$$
\mathrm{sim}(u,v)=\frac{u^\top v}{\lVert u\rVert\,\lVert v\rVert}
\tag{4}
$$

$s_+=\mathrm{sim}(A^j,A^{j^+})$, $s_n=\mathrm{sim}(A^j,A^n)$이라 두고 식 (3)의 분자와 분모를 양성 지수항으로 나누면 다음과 같이 정리된다.

$$
\mathcal L =
\log\!\left(
1+\sum_{n\in\{j^-_1,\ldots,j^-_N\}}
\exp\!\left(\frac{s_n-s_+}{\tau}\right)
\right).
$$

온도(temperature) $\tau$가 양수일 때 $s_n>s_+$인 음성의 지수항은 정규화된 양성 항 $1$보다 크다. 그 음성 항이 전체 합에서 차지하는 비중은 다른 음성 항의 크기에도 달려 있다. $\tau$가 작을수록 같은 유사도 차이가 지수의 크기에 더 강하게 반영된다. 음성 후보가 없고 유사도가 정의된다면 손실은 $\log 1=0$이므로 이 양성 쌍이 상태 갱신에 기여하는 경사도 0이다.

확산 모델의 학습 목적함수인 식 (1)은 실제 잡음 $\epsilon\sim\mathrm{N}(0,I)$와 U-Net의 예측 $\epsilon_\theta(z_t,c(\mathcal P),t)$ 사이의 제곱 오차를 평균한다. CONFORM의 추론 시 최적화(test-time optimization)는 양성 쌍별 InfoNCE를 평균한 손실 $\mathcal L$을 현재 상태 $z_t$에 대해 미분한다. 식 (5)의 $\alpha_t$는 그 경사를 상태에 얼마나 반영할지 정하는 갱신 계수다.

$$
z'_t=z_t-\alpha_t\nabla_{z_t}\mathcal L
\tag{5}
$$

직전 단계의 지도가 있는 경우, 한 번의 상태 갱신은 다음 순서로 계산한다.

```text
현재 상태 z_t에서 그룹에 속한 토큰의 교차 어텐션 지도를 얻는다
현재와 직전 단계 t+1의 지도로 양성 쌍과 음성 쌍을 구성한다
양성 쌍마다 식 (3)을 계산하고 평균한다
평균 손실을 현재 상태 z_t에 대해 미분해 식 (5)로 갱신한다
```

논문의 실험 설정은 프롬프트당 서로 다른 시드 64개와 역확산 반복 50회를 사용했다. 갱신 계수 $\alpha$는 20, 온도 $\tau$는 0.5였다. 생성 루프의 반복 인덱스 $i\in\{0,10,20\}$에서는 역확산 스텝에 들어가기 전에 상태 최적화를 여러 번 수행했다. 저자들은 출력의 아티팩트를 피하기 위해 $i=25$ 이후에는 상태 최적화를 중단했다. 논문은 SD v1.5를 실행한 NVIDIA L4 GPU에서 약 20초의 처리 시간을 보고했다.

## SD의 객체 누락과 Imagen의 분할 토큰

정량 벤치마크는 두 동물, 동물과 색을 지정한 사물, 각각 색을 지정한 두 사물, 수량을 지정한 다중 객체 프롬프트를 사용했다. SD 기반 방법의 비교군에는 A&E, D&B, ComposableDiffusion, StructureDiffusion이 포함됐으며, 지표마다 비교군이 다르다. 저자들은 A-Star의 코드를 확보할 수 없어 비교에서 제외했다.

SD의 정성 비교에서는 방법마다 동일한 입력 시드를 사용했다. 그림 5의 ‘새와 말’ 사례에서는 기본 SD가 새를 빠뜨렸고, CONFORM 결과에는 두 대상이 함께 나타났다. ‘보라색 의자와 회색 벤치’에서는 두 물체를 각각 지정된 색으로 생성한 사례를 볼 수 있다. 수량을 지정한 ‘파인애플 한 개와 사과 두 개’에서도 요청한 수량을 맞춘 예가 있다.

![Stable Diffusion, CONFORM, Attend & Excite, Divide & Bind의 프롬프트별 생성 결과](/assets/img/posts/conform-contrast-is-all-you-need-for-high-fideli/figure5.jpg){: w="700" }
_그림 5. SD 기반 네 방법의 동일 시드 정성 비교. 왼쪽에 프롬프트, 위쪽에 방법을 표시했다._

Imagen 비교에는 대상 단어를 구성하는 여러 토큰의 반응을 높이도록 조정한 A&E를 사용했다. 논문은 D&B의 속성 결합 항을 분할 토큰에 적용하는 방식이 불명확하다고 설명한다. CONFORM에서는 `zebra`가 `ze`, `bra`로 나뉘면 두 토큰의 어텐션 지도를 같은 객체 그룹의 양성 쌍으로 취급한다. 그림 6의 다리 장면에서는 기본 Imagen과 A&E가 고양이 두 마리를 생성한 사례가 있고, CONFORM 결과에는 고양이와 개가 함께 나타난다.

![Imagen과 Attend & Excite, CONFORM의 프롬프트별 생성 결과](/assets/img/posts/conform-contrast-is-all-you-need-for-high-fideli/figure6.jpg){: w="800" }
_그림 6. Imagen에 객체 조합, 색 속성, 수량을 지정한 프롬프트를 입력한 정성 비교._

## 전체 프롬프트와 개별 객체의 CLIP 유사도, TIFA 정답률

CLIP-full은 생성 이미지와 전체 프롬프트의 유사도다. CLIP-min은 이미지와 두 대상별 프롬프트의 유사도를 각각 구한 뒤 작은 값을 취한다. 한 대상의 점수가 높아도 다른 대상의 낮은 점수가 CLIP-min에 드러난다. 논문은 기본 SD와 비교해 두 지표가 대부분의 벤치마크에서 개선됐고 일부에서는 비슷했다고 보고한다. 저자들은 SD 계열 비교 모델이 이미 CLIP 임베딩을 조건으로 사용한다는 점을 들어 이 점수의 해석에 주의를 둔다.

![SD 기반 방법의 전체 프롬프트 및 최소 객체 CLIP 유사도 비교](/assets/img/posts/conform-contrast-is-all-you-need-for-high-fideli/figure7.png){: w="800" }
_그림 7. 세 프롬프트 유형에서 SD 기반 방법의 평균 CLIP-full과 CLIP-min을 비교했다._

텍스트–텍스트 평가는 BLIP으로 생성 이미지의 캡션을 만든 뒤 캡션과 입력 프롬프트의 CLIP 유사도를 계산한다. 표 1에서 CONFORM은 SD 기반 비교군의 세 유형 모두에서 가장 높은 점수를 기록했다.

_표 1. SD 기반 방법의 입력 프롬프트와 BLIP 캡션 간 평균 CLIP 유사도._

| 방법 | 동물–동물 | 동물–사물 | 사물–사물 |
|---|---:|---:|---:|
| SD | 0.76 | 0.78 | 0.77 |
| ComposableDiffusion | 0.69 | 0.77 | 0.76 |
| StructureDiffusion | 0.76 | 0.78 | 0.76 |
| A&E | 0.80 | 0.83 | 0.81 |
| D&B | 0.81 | 0.83 | 0.81 |
| CONFORM | **0.82** | **0.85** | **0.82** |

TIFA는 프롬프트에서 질문과 정답의 쌍을 만든 다음, 생성 이미지를 바탕으로 답한 결과가 정답과 일치한 비율을 계산한다. 표 2에서 SD 기반 CONFORM은 네 유형 모두 가장 높은 점수를 기록했다. Imagen에서는 동물–동물 점수가 세 방법 모두 0.84였고, 나머지 세 유형에서는 CONFORM이 가장 높았다. 다중 객체 유형에서 CONFORM과 최고 비교군의 점수 차이는 SD에서 0.01, Imagen에서 0.03이었다.

_표 2. 기반 모델과 프롬프트 유형별 평균 TIFA 점수._

| 기반 모델 | 방법 | 동물–동물 | 동물–사물 | 사물–사물 | 다중 객체 |
|---|---|---:|---:|---:|---:|
| SD | 기본 모델 | 0.68 | 0.80 | 0.65 | 0.59 |
| SD | A&E | 0.92 | 0.91 | 0.82 | 0.72 |
| SD | D&B | 0.93 | 0.91 | 0.83 | 0.73 |
| SD | CONFORM | **0.95** | **0.94** | **0.88** | **0.74** |
| Imagen | 기본 모델 | **0.84** | 0.93 | 0.88 | 0.73 |
| Imagen | A&E | **0.84** | 0.93 | 0.88 | 0.73 |
| Imagen | CONFORM | **0.84** | **0.94** | **0.91** | **0.76** |

사용자 평가에서는 무작위로 선택한 프롬프트 10개에 각각 서로 다른 시드 4개를 사용했다. 참가자 25명은 프롬프트와 시드의 조합마다 문장을 가장 잘 반영한 이미지를 골랐다. 평가는 SD 계열 네 방법과 Imagen 계열 두 방법을 대상으로 각각 진행됐으며, CONFORM은 두 계열의 모든 프롬프트 유형에서 가장 많이 선택됐다.

_표 3. 각 기반 모델의 후보군에서 생성 이미지가 프롬프트를 가장 잘 반영한다고 판단한 응답 비율._

| 기반 모델 | 방법 | 동물–동물 | 동물–사물 | 사물–사물 | 다중 객체 |
|---|---|---:|---:|---:|---:|
| SD | 기본 모델 | 5% | 3% | 0% | 5% |
| SD | A&E | 14.75% | 2% | 7.5% | 2% |
| SD | D&B | 8.25% | 1% | 4.5% | 2% |
| SD | CONFORM | **72%** | **94%** | **88%** | **91%** |
| Imagen | 기본 모델 | 3.25% | 4% | 2% | 3.5% |
| Imagen | CONFORM | **96.75%** | **96%** | **98%** | **96.5%** |

## SD의 초기 어텐션 누락과 Imagen의 객체 분리

SD의 초기 어텐션 지도가 특정 대상을 거의 포착하지 못하면 CONFORM도 자연스러운 장면을 생성하기 어려울 수 있다. 그림 8(a)의 보정 결과에는 곰과 코끼리가 모두 나타나지만, 코끼리 일부가 오른쪽 프레임 밖으로 잘려 있다. 논문은 불리한 초기 어텐션 지도에서는 다른 보정 방법도 어려움을 겪는다고 설명한다.

그림 8(b)의 Imagen 사례에서 CONFORM은 요청된 새와 코끼리를 모두 생성했지만 두 대상은 화면을 양분한 영역에 나타난다. 프롬프트에 명시된 객체가 모두 나오는지와 두 객체가 한 장면에 자연스럽게 놓이는지는 별개의 평가 기준이다.

![초기 대상 누락이 심한 Stable Diffusion 사례와 Imagen에서 객체가 분리된 사례](/assets/img/posts/conform-contrast-is-all-you-need-for-high-fideli/figure8.jpg){: w="800" }
_그림 8. (a) SD의 곰과 코끼리 사례. (b) Imagen의 새와 코끼리 사례._
