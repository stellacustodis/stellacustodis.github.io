---
title: "JeDi: Joint-Image Diffusion Models for Finetuning-Free Personalized Text-to-Image Generation"
seo_title: "JeDi 논문 리뷰: 미세조정 없이 하는 개인화 이미지 생성"
date: 2026-11-26 01:27:22 +0900
permalink: /posts/jedi-joint-image-diffusion-models-for-finetuning/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, text-to-image, personalization, attention]
description: "JeDi는 같은 피사체의 이미지들을 함께 디노이징하도록 학습한다. 추론에서는 참조 사진이 들어 있는 이미지 세트의 빈자리를 새 프롬프트에 맞게 채워 피사체별 미세조정 없이 개인화한다."
related: [dreambooth, image-is-worth-one-word-personalizing-text-to-im, ms-diffusion-multi-subject-zero-shot-image-perso, personalized-residuals-for-concept-driven-text-t]
paper:
  authors: "Yu Zeng, Vishal M. Patel, Haochen Wang, Xun Huang, Ting-Chun Wang, Ming-Yu Liu, Yogesh Balaji"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Johns Hopkins University", "Toyota Technological Institute at Chicago", "NVIDIA"]
  notable_authors: ["Vishal M. Patel"]
---

## 참조 사진이 확산 모델에 들어가는 세 가지 경로

참조 사진 속 장난감을 눈밭에 그리려면 장난감의 고유한 외형을 유지하면서 배경과 자세를 바꿀 수 있어야 한다. JeDi는 같은 피사체를 담은 이미지와 각각의 캡션을 한 세트로 묶어 결합분포(joint distribution)를 학습한다. 추론에서는 가변 개수의 참조 사진을 세트의 관측값으로 넣고, 새 프롬프트에 대응하는 빈 이미지 위치를 채운다. 피사체가 바뀌어도 학습된 모델 가중치를 그대로 사용한다.

[DreamBooth](/posts/dreambooth/)는 참조 사진으로 사전 학습 모델의 전체 가중치를 미세조정(finetuning)하고, 유사 개념의 이미지에 대한 손실을 정규화에 쓴다. CustomDiffusion은 업데이트하는 파라미터의 범위를 줄인다. 두 접근 모두 피사체마다 최적화를 수행한다.

ELITE와 BLIPDiffusion은 참조를 인코딩한 표현으로 확산 모델을 조건화한다. JeDi는 참조 이미지와 생성할 이미지의 공간 특징을 확산 U-Net 안에서 직접 연결한다. 표 1의 이미지 인코더는 참조 사진을 별도의 개인화 조건 임베딩으로 바꾸는 모듈을 가리킨다.

_표 1. 개인화에 필요한 미세조정과 참조 이미지 인코더._

| 방법 | 미세조정 없이 개인화 | 별도 참조 이미지 인코더 없이 개인화 |
|---|---|---|
| DreamBooth | 불가 | 가능 |
| CustomDiffusion | 불가 | 가능 |
| ELITE | 가능 | 불가 |
| BLIPDiffusion | 가능, 미세조정은 선택 사항 | 불가 |
| JeDi | 가능 | 가능 |

![JeDi의 데이터 생성, 공동 디노이징 학습, 개인화 추론](/assets/img/posts/jedi-joint-image-diffusion-models-for-finetuning/figure2.jpg){: w="800" }
_그림 2. 합성한 동일 피사체 이미지로 공동 디노이징을 학습한다. 아래의 추론 예시에서는 장난감 사진 세 장을 참조해 촛불이 켜진 선술집 장면을 생성한다._

## S3는 콜라주에서 같은 피사체를 찾고 배경을 바꾼다

저자들이 검토한 기존 동일 피사체 데이터셋은 규모가 작고 학습에 필요한 변형이 부족했다. 이미지 증강과 배경 제거를 이용한 기존 구성 방식에서도 같은 피사체의 변형을 충분히 확보하기 어려운 경우가 있었다. JeDi는 자세와 장면이 다른 동일 피사체 이미지를 얻기 위해 Synthetic Same-Subject(S3) 데이터셋을 합성한다.

1. ChatGPT로 객체 목록의 각 항목에 외형 설명을 붙이고, 그 설명을 `photos of the same`이라는 문구와 결합해 사전 학습된 [SDXL](/posts/sdxl-improving-latent-diffusion-models-for-high/)에 입력한다. 저자들은 이 프롬프트로 같은 피사체가 여러 자세로 등장하는 콜라주를 얻었다. 결과는 단순한 배경의 근접 촬영 구도에 치우치는 경향이 있었다.
2. 객체 검출과 분할로 전경 인스턴스를 분리하고, [CLIP](/posts/transferable-visual-models-from-natural-language/) 이미지 점수가 0.95 미만인 쌍을 제외한다. 이 필터는 다른 피사체가 같은 세트에 묶이는 경우를 줄이기 위한 것이다.
3. 전경을 빈 이미지의 임의 위치에 붙이고, 같은 객체 이름과 관련된 새 프롬프트를 사용해 Stable Diffusion 인페인팅(inpainting) 모델로 배경을 채운다. 생성 샘플에는 확률 0.5로 무작위 스타일 프롬프트를 사용해 [InstructPix2Pix](/posts/instructpix2pix/)를 적용한다.

![S3에서 같은 피사체를 분리하고 서로 다른 배경을 입히는 과정](/assets/img/posts/jedi-joint-image-diffusion-models-for-finetuning/figure3.jpg){: w="800" }
_그림 3. 위쪽 경로는 콜라주에서 피사체의 여러 자세를 얻는 과정이다. 아래쪽 경로에서는 분리한 전경에 바위 해안이나 나무 아래처럼 서로 다른 장면을 입힌다._

## 결합 자기 어텐션은 이미지 사이의 공간 위치를 연결한다

한 U-Net 어텐션 층에서 세트 안의 이미지가 $N$장이고, 각 이미지의 특징 맵이 $H\times W$개의 공간 위치에 $C$개 채널을 갖는다고 두자. $L=HW$로 놓으면 일반 자기 어텐션(self-attention)은 이미지마다 $L$개 위치를 연결한다. 결합 자기 어텐션(coupled self-attention)은 한 이미지의 각 위치가 같은 세트에 있는 모든 이미지의 $NL$개 위치를 참조할 수 있게 한다.

논문이 설명한 두 번의 형태 변환을 풀어 쓰면, 한 세트의 특징을 $(N,L,C)$에서 $(NL,C)$로 펼쳐 자기 어텐션을 적용한 뒤 $(N,L,C)$로 되돌린다. 배치에 여러 세트가 들어오면 이 연산은 세트별로 수행한다. 이어지는 교차 어텐션(cross-attention)은 각 이미지의 시각 특징을 그 이미지에 대응하는 텍스트 임베딩에 연결한다.

전체 위치 쌍을 세면 결합 자기 어텐션의 헤드당 점수 항은 $(NL)^2$개다. 이미지별로 독립 계산하면 $N$장에 각각 $L^2$개씩, 총 $NL^2$개다. 따라서 해상도가 같을 때 결합 자기 어텐션이 다루는 위치 쌍의 수는 세트 크기의 제곱에 비례한다.

JeDi는 이 연산을 U-Net의 여러 해상도에 적용한다. 저자들은 $8\times8$과 $16\times16$ 층의 시각화에서 서로 다른 이미지의 유사한 영역이 높은 어텐션 가중치로 연결되는 사례를 관찰했다.

![8×8 및 16×16 층의 이미지 간 어텐션 히트맵과 대응 지도](/assets/img/posts/jedi-joint-image-diffusion-models-for-finetuning/figure5.jpg){: w="800" }
_그림 5. 각 해상도의 왼쪽 히트맵은 빨간 상자로 표시한 위치가 다른 이미지에 부여한 어텐션 가중치의 분포를 보여준다. 오른쪽 대응 지도는 가장 높은 가중치로 연결된 위치 쌍을 선으로 표시한다._

깨끗한 이미지 세트를 $\boldsymbol{x}=[x^1,\ldots,x^N]$, 등방성 가우시안 잡음을 더해 확산 시점 $t$에서 얻은 세트를 $\boldsymbol{x}_t$라고 하자. 윗첨자 $i$는 세트 안의 이미지 인덱스다. $T$는 전체 확산 단계 수이고, $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$는 파라미터 $\boldsymbol{\theta}$를 가진 잡음 예측기다. 논문의 식 (1)은 예측기에 주는 프롬프트와 시간 조건을 표기상 생략한다.

$$
L = \mathbb{E}_{\boldsymbol{\epsilon}\sim\mathcal{N}(0,1),\,t\sim[1,T]}
\left[\left\|\boldsymbol{\epsilon}-
\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\boldsymbol{x}_t)\right\|_2^2\right].
$$

손실은 세트에 더한 잡음 $\boldsymbol{\epsilon}$과 예측 잡음의 제곱 오차를 사용한다. 결합 자기 어텐션을 쓰면 각 이미지의 잡음을 예측할 때 같은 세트의 다른 이미지에서 얻은 특징을 활용할 수 있다.

## 참조 위치를 매 단계의 잡음 수준에 맞춰 교체한다

개인화 학습에서는 잡음이 든 이미지 세트, 참조 조건 이미지, 이진 마스크를 연결한 입력을 받도록 U-Net의 입력층을 수정한다. 세트의 각 이미지에 대해 확률 0.5로 깨끗한 이미지를 참조 조건으로 제공한다. 생성할 위치의 참조 조건에는 빈 검은 이미지를 넣는다. 마스크는 참조 조건의 사용 여부를 나타내는 이미지별 값을 공간 위치에 반복한 것이다. 식 (2)의 손실은 이 입력에서 예측한 잡음과 실제 잡음의 제곱 오차를 사용한다.

샘플링에서는 프롬프트에 대한 텍스트 가이던스에 참조 외형을 보존하기 위한 이미지 가이던스를 더한다. 식 (3)에서 조건부 잡음 예측을 $c$, 무조건부 잡음 예측 $\boldsymbol{\epsilon}^{0}$를 $u$로 두면, 가이던스를 적용한 잡음 예측은 다음과 같다. 두 예측은 같은 잡음 상태와 마스크를 사용한다. $c$에는 참조 이미지와 텍스트를 모두 제공하고, $u$에서는 두 조건을 비운다.

$$
u+\lambda(c-u).
$$

$c-u$는 참조와 텍스트를 함께 제공했을 때의 예측 변화다. 가이던스 강도 $\lambda$가 1이면 조건부 예측 $c$를 사용한다. $\lambda>1$이면 $c$에서 같은 방향으로 $(\lambda-1)(c-u)$만큼 더 이동한다.

추론에서 깨끗한 참조는 U-Net의 조건 입력에 남는다. 세트의 알려진 위치에는 매 단계 그 시점까지 순방향 확산한 참조를 넣어 생성 위치와 잡음 수준을 맞춘다. 역확산 결과는 생성 위치에만 유지한다. 이 교체(replacement)를 포함한 한 단계의 갱신은 다음과 같이 쓸 수 있다.

```text
각 샘플링 단계에서
    c ← 현재 세트, 깨끗한 참조 이미지, 이미지별 텍스트, 마스크로 잡음 예측
    u ← 같은 세트와 마스크로 잡음 예측하되 참조와 텍스트 조건은 모두 비움
    u + λ(c − u)를 잡음 예측값으로 사용해 역확산 결과를 구함
    갱신된 세트의 생성 위치에는 역확산 결과를 유지함
    갱신된 세트의 참조 위치에는 해당 시점까지 순방향 확산한 참조를 넣음
```

## DreamBooth 테스트에서 전경 보존과 텍스트 정렬을 비교한다

학습에는 CLIP 필터링을 거친 S3 세트 160만 개를 사용했다. 각 세트에는 이미지가 2~4장 들어 있다. WebVid10M 프레임과 Objaverse의 다중 시점 이미지에는 각각 같은 동영상 또는 자산의 캡션을 공유시켰다. LAION aesthetic 이미지는 한 장짜리 세트로 넣었다. 네 소스에서 같은 확률로 세트를 샘플링했고, LAION 외 소스의 학습 세트 크기는 2~4장 중 무작위로 골랐다. Stable Diffusion V1.4의 가중치로 초기화해 배치 크기 2,048, 학습률 $5\times10^{-5}$로 학습했다. A100 GPU 32개로 14만 스텝을 학습하는 데 36시간이 걸렸다.

DreamBooth 테스트셋은 실제 피사체 30개로 구성되며, 피사체마다 이미지 4~6장과 프롬프트 25개가 있다. CLIP-T는 생성 이미지와 프롬프트의 유사도다. CLIP-I와 DINO는 각각 CLIP과 DINO 이미지 임베딩으로 생성 이미지와 참조 이미지 사이의 코사인 유사도를 계산한다. MCLIP-I와 MDINO는 검출·분할로 분리한 전경에 같은 계산을 적용한다. 배경을 바꾸는 과제에서 전경 지표를 함께 보면 피사체 자체의 보존 정도를 따로 비교할 수 있다.

_표 2. DreamBooth 테스트셋의 정량 비교. 미세조정 기준선은 참조 3장, 미세조정 없는 기준선은 참조 1장을 사용했다. JeDi는 참조 1장과 3장 조건에서 평가했다. 모든 지표는 높을수록 좋다._

| 방법 | 참조 수 | CLIP-T | CLIP-I | MCLIP-I | DINO | MDINO |
|---|---:|---:|---:|---:|---:|---:|
| DreamBooth | 3 | 0.2812 | 0.8135 | 0.8683 | 0.6341 | 0.7115 |
| CustomDiffusion | 3 | 0.3015 | 0.7952 | 0.8640 | 0.6343 | 0.7109 |
| BLIPDiffusion | 1 | 0.2934 | 0.7899 | 0.8620 | 0.5855 | 0.6692 |
| ELITE | 1 | 0.2961 | 0.7924 | 0.8615 | 0.5922 | 0.6805 |
| JeDi | 1 | 0.3040 | 0.7818 | 0.8764 | 0.6190 | 0.7510 |
| JeDi | 3 | 0.2932 | 0.8139 | 0.9011 | 0.6791 | 0.8037 |

참조 한 장에서는 JeDi가 BLIPDiffusion과 ELITE보다 두 전경 지표와 DINO, CLIP-T에서 높았다. 전체 이미지의 CLIP-I는 두 기준선보다 낮았다. 세 장에서는 JeDi가 DreamBooth와 CustomDiffusion보다 네 이미지 유사도 지표에서 높았다. 이 조건의 CLIP-T는 CustomDiffusion이 가장 높았다. JeDi의 두 설정을 비교하면 참조를 한 장에서 세 장으로 늘렸을 때 이미지 유사도 네 지표가 모두 올라가고 CLIP-T는 내려갔다.

그림 8의 첫 행에서 ELITE와 BLIPDiffusion도 참조와 같은 품종의 개를 생성했다. 개의 털 모양이나 장난감의 얼굴과 팔다리처럼 개별 피사체를 구별하는 특징은 달라지는 경우가 있었다.

![ELITE, BLIPDiffusion, 참조 한 장을 사용한 JeDi의 예시 비교](/assets/img/posts/jedi-joint-image-diffusion-models-for-finetuning/figure8.jpg){: w="800" }
_그림 8. 왼쪽 열이 참조 사진이다. 각 행에서 배경이나 피사체의 속성을 바꾸는 두 프롬프트를 세 모델에 적용한다._

![DreamBooth, CustomDiffusion, JeDi의 새 배경 생성 예시](/assets/img/posts/jedi-joint-image-diffusion-models-for-finetuning/figure9.jpg){: w="800" }
_그림 9. 배낭이 놓인 장소를 바꾸는 두 요청에서 DreamBooth는 참조 사진의 울타리를 되풀이한다. CustomDiffusion은 배낭 앞면의 눈과 코 모양이 달라지고, JeDi는 앞면의 형태를 유지하면서 장면을 바꾼다._

## S3 규모와 이미지 가이던스에 따른 유사도 변화

_표 3. S3 데이터 규모에 따른 이미지 유사도와 텍스트 정렬._

| 지표 | 0 | 0.6M | 1.2M | 1.6M |
|---|---:|---:|---:|---:|
| DINO (↑) | 0.8895 | 0.7501 | 0.7443 | 0.7467 |
| MDINO (↑) | 0.8931 | 0.8639 | 0.8572 | 0.8636 |
| CLIP-T (↑) | 0.2524 | 0.3020 | 0.3017 | 0.3015 |

S3 규모가 0인 열은 동영상 프레임과 다중 시점 이미지만으로 학습한 조건이다. 이 조건에서 DINO와 MDINO는 가장 높았고 CLIP-T는 가장 낮았다. 저자들은 모델이 프롬프트를 무시하고 참조를 복제하는 지름길을 학습한 결과로 해석한다. S3를 포함한 세 조건에서는 규모를 늘려도 지표 변화가 작았다.

_표 4. 결합 이미지 확산의 참조 조건화와 이미지 가이던스 비교._

| 지표 | CLIP 인코더 기준선 | JeDi | JeDi에 CLIP 임베딩 추가 | JeDi에서 이미지 가이던스 제거 |
|---|---:|---:|---:|---:|
| DINO (↑) | 0.3411 | 0.7501 | 0.7432 | 0.4652 |
| MDINO (↑) | 0.4394 | 0.8639 | 0.8617 | 0.5922 |
| CLIP-T (↑) | 0.3325 | 0.3020 | 0.3041 | 0.3259 |

CLIP 인코더 기준선은 참조의 CLIP 이미지 특징으로 조건화한 단일 이미지 확산 모델이다. 이 기준선은 표에서 CLIP-T가 가장 높았고 DINO와 MDINO는 가장 낮았다. JeDi에 CLIP 이미지 임베딩을 추가했을 때는 CLIP-T가 소폭 오르고 DINO와 MDINO는 소폭 내려갔다. 마지막 열은 식 (3)에서 다룬 이미지 가이던스를 빼고 텍스트 가이던스를 유지한 결과다. 이 경우 CLIP-T는 올랐고 DINO와 MDINO는 임베딩을 추가했을 때보다 큰 폭으로 떨어졌다.
