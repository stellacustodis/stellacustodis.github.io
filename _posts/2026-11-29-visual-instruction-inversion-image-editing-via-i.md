---
title: "Visual Instruction Inversion: Image Editing via Visual Prompting"
seo_title: "VISII 논문 리뷰: 편집 전후 사진으로 지시를 배우는 이미지 편집"
date: 2026-11-29 22:04:21 +0900
permalink: /posts/visual-instruction-inversion-image-editing-via-i/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-editing, visual-prompting, prompt-tuning]
description: "VISII는 편집 전후 이미지 쌍에서 지시 임베딩을 학습해 새 이미지에 같은 변환을 적용한다. 잡음 예측과 CLIP 변화 방향으로 지시를 최적화하고, 추론 시 자연어를 결합해 편집을 세분화한다."
related: [instructpix2pix]
paper:
  authors: "Thao Nguyen, Yuheng Li, Utkarsh Ojha, Yong Jae Lee"
  venue: "NeurIPS 2023"
  presentation: "Poster"
  institutions: ["University of Wisconsin–Madison"]
  url: "https://thaoshibe.github.io/visii/"
---

## 편집 전후의 차이를 사전학습된 지시 공간에 담기

“수채화로 바꿔라”라는 지시만으로는 원하는 화풍을 특정하기 어렵다. 시각 지시 역변환(Visual Instruction Inversion, VISII)은 편집 전후 이미지 한 쌍을 받아, 고정된 확산 편집기가 그 변화를 재현하도록 지시 임베딩을 최적화한다. 학습한 지시는 새 이미지에 재사용할 수 있다. 자연어를 덧붙이면 예제의 화풍과 사용자가 지정한 대상을 하나의 지시에 담을 수 있다.

도로 지도를 항공사진으로 바꾸는 작업에서도 지도에서 색으로 구분한 영역의 의미를 말로 전달하기 어렵다. 전후 예제는 각 영역이 어떻게 바뀌어야 하는지 보여준다. 격자 인페인팅 기반 시각 프롬프팅은 예제의 전후 이미지와 테스트 이미지를 격자에 배치하고 빈칸을 인페인팅으로 채운다. 논문은 분할이나 채색처럼 학습 데이터를 구성할 수 있는 작업에서 출발한 이 접근을 다양한 편집으로 확대하기 어려운 이유로, 임의의 편집에 대한 대규모 학습 데이터가 부족하다는 점을 든다.

VISII는 텍스트 역변환(Textual Inversion)의 임베딩 최적화 방식을 가져온다. 텍스트 역변환은 예제 이미지에 담긴 사물이나 개념을 새 장면에서 생성할 수 있도록 토큰을 학습한다. 부록 A에서 저자들이 텍스트 역변환으로 대상과 스타일의 토큰을 각각 학습해 조합했을 때도 입력 이미지의 세부가 달라지는 사례가 있었다. VISII는 편집 전 이미지 $x$를 편집 후 이미지 $y$로 바꾸는 지시 $c_T$를 학습하고, 새 입력 이미지 자체를 편집기의 조건으로 사용한다.

편집기로는 Stable Diffusion을 바탕으로 약 45만 개의 `(텍스트 지시, 편집 전 이미지, 편집 후 이미지)` 삼중항에서 학습한 [InstructPix2Pix](/posts/instructpix2pix/)를 쓴다. 새 편집 지시를 최적화하는 동안 편집기의 가중치는 고정한다.

## 편집 후 잠재의 잡음 예측과 CLIP 변화 방향

InstructPix2Pix의 이미지 인코더 $\mathcal E$는 편집 전 이미지 $x$와 편집 후 이미지 $y$를 각각 $z_x=\mathcal E(x)$와 $z_y=\mathcal E(y)$로 바꾼다. 확산 시점 $t$에 편집 후 잠재 $z_y$에 표준정규분포에서 뽑은 잡음 $\epsilon$을 더해 $z_{y_t}$를 만든다. 잡음 예측기 $\epsilon_\theta$는 $z_{y_t}$와 편집 전 이미지 조건 $c_I=z_x$를 이어 붙인 입력을 받고, 지시 표현 $c_T$는 교차 어텐션(cross-attention)으로 받는다. 아래 식의 오차는 실제로 넣은 잡음과 예측한 잡음의 차이다.

$$
\mathcal L
= \mathbb E_{\mathcal E(y),c_T,c_I,\epsilon\sim\mathcal N(0,1),t}
\left[\left\lVert
\epsilon-\epsilon_\theta(z_{y_t},t,c_T,c_I)
\right\rVert_2\right].
\tag{1}
$$

InstructPix2Pix의 학습 목적함수인 식 (1)을 바탕으로 VISII는 편집 전 잠재 $z_x$를 이미지 조건으로 사용해 식 (2)의 복원 항을 구성한다. 이 복원 항의 기울기는 지시 임베딩 갱신에 쓰인다. 예제의 잠재 $z_x$, $z_y$와 현재 지시 $c_T$를 고정하면 복원 목적함수는 잡음 $\epsilon$과 확산 시점 $t$에 대한 기댓값이다. 알고리즘 1에서는 매 반복에 시점과 잡음을 한 번씩 뽑아 해당 표본으로 손실을 계산한다.

$$
\mathcal L_{\mathrm{mse}}
= \mathbb E_{\mathcal E(y),c_T,z_x,\epsilon\sim\mathcal N(0,1),t}
\left[\left\lVert
\epsilon-\epsilon_\theta(z_{y_t},t,c_T,z_x)
\right\rVert_2\right].
\tag{2}
$$

복원 항만 사용하면 지시가 편집 후 이미지 $y$의 외형을 묘사하는 데 치우칠 수 있다. 새 이미지에도 적용할 변화를 지시에 담기 위해 VISII는 CLIP 이미지 인코더 $\mathcal E_{\mathrm{clip}}$로 두 이미지를 표현하고, 편집 후 벡터에서 편집 전 벡터를 뺀다.

$$
\Delta_{x\to y}=\mathcal E_{\mathrm{clip}}(y)-\mathcal E_{\mathrm{clip}}(x).
$$

식 (3)에서 $\operatorname{cosine}$은 코사인 거리를 가리킨다. 이 거리를 줄이면 지시 $c_T$가 CLIP 공간에서 예제의 변화 방향 $\Delta_{x\to y}$에 가까워진다.

$$
\mathcal L_{\mathrm{clip}}=\operatorname{cosine}(\Delta_{x\to y},c_T).
\tag{3}
$$

![VISII의 지시 최적화, CLIP 변화 방향, 새 이미지 편집 과정](/assets/img/posts/visual-instruction-inversion-image-editing-via-i/figure3.png){: w="800" }
_그림 3. 고양이에게 모자를 씌우는 전후 예제에서 지시를 학습해 다른 고양이 사진에 적용한다._

## `<ins>` 임베딩 최적화와 혼합 지시

논문의 구현에서는 편집 후 이미지에 대해 10토큰 길이의 캡션을 생성해 지시를 초기화한다. 최적화에서는 시작·종료 토큰 사이의 임베딩만 갱신하며, 이 부분을 `<ins>`라 부른다. 시작·종료 토큰과 뒤따르는 패딩의 임베딩은 고정한다. 논문이 사용한 CLIP 인코더는 `clip-vit-large-patch14`다.

알고리즘 1은 잡음 예측 오차의 $\ell_2$ 노름과 CLIP 거리를 가중합하고, 그 기울기로 `<ins>`를 갱신한다.

```text
지시 c_T를 초기화한다
편집 전후 이미지를 인코딩해 z_x와 z_y를 준비한다
CLIP 특징의 전후 차이 Δ를 계산한다

N회 반복:
    t ∼ U(0, T)에서 확산 시점을, ε ∼ N(0, 1)에서 잡음을 뽑는다
    시점 t에 해당하는 방식으로 z_y에 ε을 넣어 z_y_t를 만든다
    z_y_t, t, c_T, z_x를 편집기에 주고 잡음 예측값을 얻는다
    잡음 예측 오차의 L2 노름과 코사인 거리를 가중합한다
    지시에서 <ins>에 해당하는 임베딩만 갱신한다

학습된 지시 c_T를 반환한다
```

예제가 $n$쌍이면 CLIP 항에 쓰는 방향은 전체 예제의 변화 벡터 평균이다. 복원 항에는 최적화 반복마다 무작위로 뽑은 예제 한 쌍을 사용한다.

$$
\frac{1}{n}\sum_{j=1}^{n}\left[\mathcal E_{\mathrm{clip}}(y_j)-\mathcal E_{\mathrm{clip}}(x_j)\right].
$$

실험에서 지시 최적화는 $N=1{,}000$회였고 확산 시점 수는 $T=1{,}000$이었다. AdamW의 학습률은 $0.001$이며 복원 항과 CLIP 항의 가중치는 각각 $4$와 $0.1$이다. 텍스트 및 이미지 가이던스 값은 각각 $7.5$와 $1.5$다.

추론에서는 새 입력 $x'$를 이미지 조건으로 넣고 학습된 지시를 사용해 편집 결과 $y'$를 생성한다. `<ins>` 뒤에 사용자의 자연어를 이어 붙이면 혼합 지시(hybrid instruction)가 된다. 그림 4에서는 케이크를 갈색으로 바꾸는 지시를 학습한 뒤, 추가 텍스트로 촛불이나 오렌지 조각도 올린다.

![학습한 케이크 편집 지시에 촛불 또는 오렌지 조각을 지정하는 텍스트를 결합한 결과](/assets/img/posts/visual-instruction-inversion-image-editing-via-i/figure4.png){: w="800" }
_그림 4. 왼쪽은 최적화할 토큰 위치를, 오른쪽은 학습한 지시에 자연어를 결합하는 방법과 편집 결과를 보여준다._

실험 장비는 NVIDIA RTX 3090 4장이 장착된 시스템이었다. 부록 C에서 저자들은 편집 한 종류의 지시를 최적화하는 데 약 7분, 학습한 지시를 새 이미지에 적용하는 데 약 4초가 걸렸다고 보고한다.

## 원본 보존과 편집 방향을 비교하는 CLIP 지표

정량 비교에는 Clean-InstructPix2Pix에서 무작위로 뽑은 편집 방향 300개와 총 1,030개의 이미지 쌍을 썼다. 기준 모델인 InstructPix2Pix에는 정답 편집 지시를, SDEdit에는 편집 후 이미지의 설명을 제공했다. 실사진을 사용한 정성 비교에서는 두 모델에 줄 텍스트를 저자들이 직접 작성했다. 편집된 짝이 없는 일부 실사진의 경우 수동 프롬프트로 편집 후 이미지를 생성했다. 격자 인페인팅 방식의 Visual Prompting은 정성 비교에서 편집이 제대로 이루어지지 않아 정량 비교에서 제외됐다.

그림 5에서는 VISII가 테스트 이미지의 늑대를 개로 바꿨다. 저자들은 편집 후 예제에 나타난 개의 털 색도 결과에 반영됐다고 설명한다. 그림 6은 “그림으로 바꿔라”라는 말에 해당할 수 있는 여러 화풍을 전후 예제로 제시한다. VISII는 같은 테스트 이미지에 예제별로 다른 화풍을 적용했다.

**Image CLIP 유사도**는 테스트 입력과 편집 결과 사이의 유사도를 측정한다. **Directional CLIP 유사도**는 테스트 이미지의 변화가 텍스트가 지정한 변화 방향과 얼마나 일치하는지 측정한다. **Visual CLIP 유사도**는 테스트 이미지의 변화 방향을 전후 예제의 변화 방향과 비교한다. $\Delta_{x'\to y'}$를 테스트 쌍의 편집 후 임베딩에서 편집 전 임베딩을 뺀 벡터로 두면, Visual 점수는 두 변화 벡터 사이의 코사인 거리를 1에서 뺀 값이다.

$$
s_{\mathrm{visual}}
= 1-\operatorname{cosine}(\Delta_{x\to y},\Delta_{x'\to y'}).
$$

그림 7의 비교에서 저자들은 VISII의 Image 유사도가 가장 높았다고 보고한다. Directional 유사도는 InstructPix2Pix가 가장 높았고, VISII와 SDEdit은 비슷했다. Visual 유사도의 분포는 세 방법에서 거의 같았다.

![VISII, InstructPix2Pix, SDEdit의 CLIP 유사도 점수 분포](/assets/img/posts/visual-instruction-inversion-image-editing-via-i/figure7.png){: w="800" }
_그림 7. 왼쪽부터 Image, Directional, Visual CLIP 유사도 분포다._

## CLIP 손실과 잡음 재사용이 바꾸는 점수

표 1은 주 평가와 별도로 Clean-InstructPix2Pix의 편집 방향 100개와 전후 이미지 쌍 400개를 사용한 분석이다. `GT`는 사용자가 준 대략적인 지시를 모사하기 위해 사용한 데이터셋의 정답 지시이며, `캡션`은 편집 후 이미지의 설명이다. 고정 잡음 조건에서는 지시 최적화 때 사용한 시점별 잡음을 추론의 역과정에서 대응하는 시점에 재사용한다. 세 지표 모두 값이 높을수록 해당 지표의 유사도가 높다.

| 학습 예제 쌍 수 | 최적화 손실 | 지시 또는 초기화 | 무작위 Img ↑ | 무작위 Direct. ↑ | 무작위 Visual ↑ | 고정 Img ↑ | 고정 Direct. ↑ | 고정 Visual ↑ |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| — | — | 정답 지시 직접 사용 | 0.824 | 0.196 | 0.301 | — | — | — |
| — | — | 캡션 직접 사용 | 0.866 | 0.090 | 0.199 | — | — | — |
| 1 | MSE | GT | 0.841 | 0.120 | 0.247 | 0.854 | 0.105 | 0.223 |
| 1 | MSE | 캡션 | 0.845 | 0.115 | 0.254 | 0.861 | 0.110 | 0.225 |
| 1 | MSE + CLIP | GT | 0.838 | 0.131 | 0.231 | 0.852 | 0.102 | 0.236 |
| 1 | MSE + CLIP | 캡션 | 0.823 | 0.126 | 0.299 | 0.847 | 0.113 | 0.251 |
| 2 | MSE + CLIP | 캡션 | 0.791 | 0.141 | 0.292 | 0.826 | 0.117 | 0.253 |
| 3 | MSE + CLIP | 캡션 | 0.780 | 0.148 | 0.283 | 0.805 | 0.132 | 0.256 |
| 4 | MSE + CLIP | 캡션 | 0.798 | 0.148 | 0.280 | 0.812 | 0.133 | 0.260 |

캡션을 바로 편집 지시로 사용한 결과는 표에서 Image가 가장 높고 두 방향 지표가 가장 낮다. 예제 한 쌍과 무작위 잡음을 사용한 실험에서 캡션으로 초기화한 지시에 CLIP 항을 더하면 Visual은 0.254에서 0.299로 오르고 Image는 0.845에서 0.823으로 내려간다. 같은 실험에서 정답 지시로 초기화하면 CLIP 항을 더했을 때 Directional은 0.120에서 0.131로 오르지만 Visual은 0.247에서 0.231로 내려간다. 고정 잡음에서는 두 초기화 모두 CLIP 항을 더했을 때 Visual이 올랐다.

표에 제시된 모든 최적화 설정에서 잡음을 재사용하면 Image가 오르고 Directional은 내려갔다. Visual의 증감은 설정에 따라 달랐다. 저자들은 잡음 재사용이 입력의 특징을 보존하는 데 유리하며 편집이 적용되는 강도에는 영향을 줄 수 있다고 해석한다. 캡션 초기화와 두 손실 항을 유지한 채 예제를 한 쌍에서 네 쌍으로 늘렸을 때는 두 잡음 조건 모두 Directional이 올랐다. 이때 Visual은 무작위 잡음에서 내리고 고정 잡음에서 올랐다.

![지시 최적화 때의 잡음을 재사용한 결과와 새 잡음을 사용한 결과](/assets/img/posts/visual-instruction-inversion-image-editing-via-i/figure8.jpg){: w="800" }
_그림 8. 각 행에서 같은 지시를 적용한 고정 잡음 결과 한 개와 무작위 잡음 결과 세 개를 비교한다._

## 공룡 추가 실패와 예제 선택

그림 9에서는 같은 예제로 편집에 성공한 입력과 실패한 입력이 함께 나온다. 공룡을 추가하는 편집을 학습하지 못한 사례에서 저자들은 예제 속 공룡의 작은 크기를 가능한 원인으로 제시한다. 어떤 예제 쌍이 여러 입력에 걸쳐 편집을 잘 전달하는지는 열린 문제다. 저자들은 사전학습된 InstructPix2Pix의 편집 능력이 적용 범위를 제한하며, 기반 모델의 편향을 이어받을 수 있다고 지적한다.

같은 그림에는 전경을 녹색으로 표시한 전후 예제에서 지시를 학습해 새 이미지의 전경을 표시한 사례도 있다. 전경 분할(segmentation)의 가능성을 보여주는 정성 사례이며, 다운스트림 컴퓨터 비전 작업에서의 성능 평가는 후속 연구로 남는다.

![작은 공룡 추가 실패, 전경 표시의 전이, 테스트 이미지별 편집 결과](/assets/img/posts/visual-instruction-inversion-image-editing-via-i/figure9.jpg){: w="800" }
_그림 9. 왼쪽 위는 공룡 추가 실패, 왼쪽 아래는 고양이 전경 표시, 오른쪽은 동일한 예제에서 학습한 지시를 서로 다른 입력에 적용한 결과다._
