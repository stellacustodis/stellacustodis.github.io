---
title: "SCEdit: Efficient and Controllable Image Diffusion Generation via Skip Connection Editing"
seo_title: "SCEdit 논문 리뷰: 스킵 연결만 편집하는 효율적 확산 튜닝"
date: 2026-11-27 10:09:00 +0900
permalink: /posts/scedit-efficient-and-controllable-image-diffusio/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, stable-diffusion, parameter-efficient-fine-tuning, controllable-generation]
description: "SCEdit는 사전학습된 확산 U-Net의 스킵 특징을 편집해 미세조정과 조건부 생성에 활용한다. 튜너의 역전파 경로와 COCO2017 및 LAION Canny 실험에서의 FID·학습 비용을 살펴본다."
related: [ddpm, ldm]
paper:
  authors: "Zeyinzi Jiang, Chaojie Mao, Yulin Pan, Zhen Han, Jingfeng Zhang"
  venue: "CVPR 2024"
  presentation: "Highlight"
  institutions: ["Alibaba Group"]
  url: "https://scedit.github.io/"
---

## 디코더로 세부 구조를 전달하는 스킵 연결

SCEdit는 사전학습된 확산 U-Net에서 인코더 특징이 디코더로 넘어가는 스킵 연결(skip connection)을 편집한다. 텍스트-이미지 미세조정에는 스킵 특징에 보정값을 더하는 SC-Tuner를 쓰고, 제어 가능한 이미지 생성에는 에지나 색상 같은 조건을 같은 위치에 주입하는 CSC-Tuner를 쓴다. 두 방식 모두 튜너를 인코더 뒤에 배치해 학습 파라미터를 줄이고 U-Net 인코더를 역전파 경로에서 제외한다.

저랭크 적응(low-rank adaptation, LoRA)은 가중치 변화량을 저랭크 행렬로 학습한다. 논문에서 설명하는 U-Net 적용 방식은 인코더와 디코더의 여러 멀티헤드 어텐션(multi-head attention) 층에 이 행렬을 배치한다. 이 구성에서는 손실의 기울기가 인코더에 배치된 모듈까지 전달된다. 미세조정 비용은 학습 파라미터 수와 역전파가 통과하는 블록에 함께 좌우된다.

스킵 연결을 다룬 선행 연구는 이 경로가 전달하는 신호에 주목했다. ScaleLong은 스킵 특징의 스케일과 학습 안정성의 관계를 분석했고, FreeU는 U-Net 본체의 노이즈 제거와 스킵 연결이 전달하는 고주파 특징에 주목했다. SCEdit는 이 특징 전달 경로를 새 생성 작업에 적응시키는 데 사용한다.

논문의 그림 3은 사전학습된 U-Net에서 스킵 연결을 유지한 경우와 절반 또는 전부 제거한 경우를 비교한다. 제거 범위가 넓어질수록 최종 디코더 출력의 특징값 분산이 낮아졌다. 절반을 제거했을 때 6번째와 11번째 디코더 블록의 특징 맵에서 세부 구조가 약해졌고, 전부 제거했을 때는 이 변화가 더 뚜렷했다.

## 노이즈 예측 U-Net에서 스킵 특징이 들어가는 자리

확산 과정에서 $x_0$는 잡음을 섞기 전의 입력이고, $x_t$는 $t\in\{1,\ldots,T\}$에서의 잡음 섞인 입력이다. 단계별 잡음 스케줄을 $\beta_t$, 신호 보존 계수를 $\alpha_t=1-\beta_t$, 시점 $t$까지의 누적곱을 $\bar{\alpha}_t=\prod_{s=1}^{t}\alpha_s$로 둔다. 식 (1)은 이 누적곱으로 원 신호와 잡음에 곱하는 계수를 정한다.

$$
x_t=\sqrt{\bar{\alpha}_t}\,x_0+
\sqrt{1-\bar{\alpha}_t}\,\epsilon,
\qquad \epsilon\sim\mathcal{N}(0,1).
\tag{1}
$$

파라미터 $\theta$를 가진 네트워크의 출력 $\epsilon_\theta(x_t,t)$는 $x_t$를 만들 때 사용한 잡음 $\epsilon$의 추정값이다. 식 (2)는 입력, 시점, 잡음에 대해 예측 오차의 제곱 노름을 평균한다. 스킵 특징을 편집하는 튜너도 이 오차를 통해 학습 신호를 받는다.

$$
\ell_{\text{simple}}^t(\theta)=
\mathbb{E}_{x_0,t,\epsilon}
\left[\left\|\epsilon_\theta(x_t,t)-\epsilon\right\|_2^2\right].
\tag{2}
$$

식 (3)의 블록 표기에서 $x_0$는 첫 인코더 블록의 입력이다. 인코더와 디코더는 각각 $N$개 블록을 갖는다. $\mathcal{F}_i$는 $i$번째 인코더 블록의 연산이고 $x_{i+1}$은 그 출력이다. $\mathcal{G}_j$는 $j$번째 디코더 블록의 연산이며 $g_0$는 디코더 직전 블록의 출력이다.

$$
x_{i+1}=\mathcal{F}_i(x_i),
\qquad 0\leq i\leq N-1.
\tag{3}
$$

$$
g_{j+1}=\mathcal{G}_j([x_{N-j};g_j]),
\qquad 0\leq j\leq N-1.
\tag{4}
$$

$[\cdot;\cdot]$는 이어 붙이기(concatenation)다. 식 (4)의 인덱스를 풀어 쓰면 첫 디코더 블록은 $x_N$과 $g_0$를 받고, 마지막 블록은 $x_1$과 $g_{N-1}$을 받는다. 튜너는 이때 들어가는 $x_{N-j}$를 편집하므로 디코더 블록별로 대응하는 스킵 특징의 순서를 맞춰야 한다.

## 스킵 잔차 보정과 조건별 특징 주입

SC-Tuner는 스킵 특징 $x_{N-j}$에 학습한 보정값 $\mathcal{T}_j(x_{N-j})$를 더한다. 논문에서 사용한 어댑터(adapter) 연산은 학습 가능한 하향 투영 $\mathbf{W}^{\mathrm{down}}_j$으로 특징 차원을 낮추고 GELU를 적용한 뒤, 상향 투영 $\mathbf{W}^{\mathrm{up}}_j$으로 잔차 덧셈에 필요한 차원으로 되돌린다. 식 (5)의 항등 경로는 기존 특징을 전달하고, 식 (6)은 그 특징에 더할 변화를 계산한다.

$$
\mathrm{O}^{\mathrm{SC}}_j(x_{N-j})=
\mathcal{T}_j(x_{N-j})+x_{N-j}.
\tag{5}
$$

$$
\mathcal{T}_j(x_{N-j})=
\mathbf{W}^{\mathrm{up}}_j
\phi\!\left(\mathbf{W}^{\mathrm{down}}_j x_{N-j}\right),
\qquad \phi=\mathrm{GELU}.
\tag{6}
$$

CSC-Tuner에서 $C_j$는 레벨 $j$에 들어가는 $M$개 조건의 특징을 담고, $c_j^m$은 그중 $m$번째 조건의 $j$번째 힌트 블록(hint block) 출력이다. 조건을 인코딩하는 단계적 합성곱 네트워크는 다층 힌트 블록과 여러 밀집 모듈로 구성된다. 각 레벨은 제로 합성곱(zero convolution)과 SiLU를 사용해 조건 특징을 대응하는 스킵 특징과 더할 수 있는 차원으로 맞춘다.

$$
\begin{aligned}
\mathrm{O}^{\mathrm{CSC}}_j(x_{N-j},C_j)
&=\sum_{m=1}^{M}\alpha^m
\left[\mathcal{T}_j^m(x_{N-j}+c_j^m)+c_j^m\right]\\
&\quad+x_{N-j}.
\end{aligned}
\tag{7}
$$

분기별 튜너 $\mathcal{T}_j^m$는 스킵 특징과 조건 특징의 합 $x_{N-j}+c_j^m$을 받아 보정값을 계산한다. 바깥의 $+c_j^m$은 조건 특징 자체를 분기 출력에 전달한다. 각 분기 출력에 가중치 $\alpha^m$을 곱해 합한 뒤 공통 스킵 특징을 한 번 더한다. 가중치는 $\sum_{m=1}^{M}\alpha^m=1$을 만족한다. 단일 조건에서는 $M=1$이므로 $\alpha^1=1$이고, 식 (7)의 출력은 $x_{N-j}+\mathcal{T}_j^1(x_{N-j}+c_j^1)+c_j^1$이 된다.

식 (8)은 튜너의 출력과 현재 디코더 특징 $g_j$를 이어 붙여 다음 블록 입력을 만든다. 텍스트-이미지 미세조정에서는 모든 스킵 연결에 SC-Tuner를 배치하고, 에지 맵 같은 제어 입력을 사용하는 생성에서는 CSC-Tuner를 배치한다.

$$
g_{j+1}=\mathcal{G}_j([\mathrm{O}_j(x_{N-j},C_j);g_j]).
\tag{8}
$$

![동결된 U-Net의 스킵 연결에 배치한 튜너와 조건 인코더의 연결도](/assets/img/posts/scedit-efficient-and-controllable-image-diffusio/figure4.png){: w="800" }
_그림 4. (a)는 SC-Tuner의 잔차 경로, (b)는 CSC-Tuner의 가중 조건 분기, (c)는 각 스킵 연결로 조건 특징을 보내는 합성곱 네트워크다._

식 (2)와 (5)–(8)을 스킵 편집에 필요한 학습 순서로 풀면 다음과 같다.

```text
x[1..N], g ← 동결된 U-Net의 디코더 이전 특징 계산(역전파 추적 제외)
조건부 생성에서는 각 조건의 레벨별 힌트 특징을 계산

for j = 0, ..., N - 1:
    s ← x[N - j]
    edited ← 해당 작업의 튜너로 s를 편집(조건부 생성이면 j번째 힌트 사용)
    g ← 디코더 블록 j(concat(edited, g))

U-Net의 잡음 예측값과 실제 잡음으로 식 (2)의 손실을 계산
손실에서 디코더 연산을 거쳐 튜너로 기울기를 전달
조건부 생성에서는 튜너의 조건 입력을 따라 조건 인코더에도 기울기를 전달
```

디코더의 가중치를 동결한 상태에서도 튜너를 학습하려면 디코더 연산을 미분 가능하게 추적해야 한다. 튜너가 디코더의 입력을 바꾸므로 손실에서 튜너로 가는 기울기가 해당 블록을 통과하기 때문이다.

## COCO2017에서 스킵 튜닝이 줄인 학습 메모리

텍스트-이미지 미세조정에는 Stable Diffusion v1.5를, 조건부 생성에는 v2.1을 사용했다. 두 작업의 학습 입력 해상도는 $512\times512$다. 옵티마이저는 AdamW, 학습률은 $5\times10^{-5}$로 고정했으며 별도 표기가 없는 실험은 10만 스텝으로 설정했다.

텍스트-이미지 실험은 이미지 약 11만 8천 장과 학습 프롬프트 약 59만 1천 개가 포함된 COCO2017을 사용했다. FID는 SD v1.5의 기본 설정을 따라 무작위로 뽑은 이미지-텍스트 쌍 10,000개로 평가했다. FID는 낮을수록 좋으며 학습 시간 배수의 기준은 전체 미세조정(Full)이다.

_표 1. COCO2017 텍스트-이미지 생성의 FID와 학습 비용_

| 방법 | FID ↓ | 학습 파라미터 (M) | 학습 메모리 (GB) | 상대 학습 시간 |
|---|---:|---:|---:|---:|
| SD v1.5 | 15.48 | — | — | — |
| 전체 미세조정 | 14.15 | 859.52 | 53.46 | ×1.0 |
| LoRA, $r=64$ | 13.96 | 23.94 | 60.57 | ×1.24 |
| LoRA, $r=6$ | 15.12 | 2.24 | 59.94 | ×1.20 |
| SCEdit | 13.82 | 19.68 | 29.02 | ×0.78 |
| $\mathrm{SCEdit}_{10}$ | 13.99 | 1.98 | 28.06 | ×0.77 |

SCEdit는 전체 미세조정의 2.29%에 해당하는 학습 파라미터로 FID를 0.33 낮췄다. 랭크 64 LoRA와 비교하면 학습 메모리는 52.1% 적었다. LoRA 자체에서 랭크를 64에서 6으로 줄였을 때는 학습 파라미터가 23.94M에서 2.24M으로 감소했고 학습 메모리는 60.57GB에서 59.94GB로 소폭 줄었다. 이 비교에서는 학습 파라미터 수에 비해 메모리 사용량의 변화가 작았다.

$\mathrm{SCEdit}_{10}$은 튜너의 은닉 차원을 기본 SCEdit의 10분의 1로 줄인 설정이다. 기본 설정에서 이 설정으로 바꾸면 학습 파라미터는 19.68M에서 1.98M으로 감소하고 FID는 13.82에서 13.99로 올라갔다. 학습 파라미터가 2.24M인 랭크 6 LoRA와 비교하면 $\mathrm{SCEdit}_{10}$의 FID가 1.13 낮았다.

![같은 프롬프트를 사용한 SD v1.5와 전체 미세조정, LoRA, SCEdit의 생성 결과](/assets/img/posts/scedit-efficient-and-controllable-image-diffusio/figure5.jpg){: w="700" }
_그림 5. 열은 왼쪽부터 미세조정 전 SD v1.5, 전체 미세조정, LoRA, SCEdit다. 저자들은 아래쪽 예시에서 새 머리의 세부 묘사를 비교했다._

### 스타일당 30쌍을 사용한 전이

소수 예제 전이(few-shot transfer) 실험은 3D, 애니메이션, 평면 일러스트, 유화, 스케치, 수채화에 각각 이미지-텍스트 쌍 30개를 사용했다. 저자들은 기존 프롬프트에서 스타일 관련 단어를 제거하고 학습 시 트리거 문자열 `<sce>`를 넣었다. 같은 학습 설정에서 LoRA와 SCEdit를 비교해 화풍과 텍스트 묘사가 함께 반영되는지 살폈다. SCEdit의 평면 일러스트 예시에는 위장무늬 스카프가 남았고, 스케치 예시에는 흑백 선화의 특징이 나타났다.

![스타일 여섯 종에 동일 프롬프트를 적용한 LoRA와 SCEdit의 비교](/assets/img/posts/scedit-efficient-and-controllable-image-diffusio/figure6.jpg){: w="800" }
_그림 6. 동일한 인물 묘사에 대해 위 행은 LoRA, 아래 행은 SCEdit의 생성 결과다._

## Canny 조건에서 합성곱 커널 크기에 따른 FID와 학습 비용

조건부 생성은 조건 유형별로 중복, 저해상도, 저품질, 유해 가능성이 있는 항목을 걸러낸 약 60만 장 규모의 LAION 예술 이미지 데이터를 사용했다. 표 2의 정량 비교는 Canny 에지 맵을 조건으로 사용했다. $k$는 조건부 모델의 합성곱 커널 크기이고, 상대 학습 시간의 기준은 ControlNet이다.

_표 2. LAION Canny 조건부 생성의 FID와 학습 비용_

| 방법 | FID ↓ | 학습 파라미터 (M) | 학습 메모리 (GB) | 상대 학습 시간 |
|---|---:|---:|---:|---:|
| ControlNet | 74.86 | 364.23 | 49.51 | ×1.0 |
| T2I-Adapter | 73.37 | 77.37 | 37.01 | ×0.92 |
| ControlNet-XS | 75.63 | 55.30 | 48.32 | ×0.97 |
| ControlLoRA | 74.14 | 21.52 | 68.92 | ×1.34 |
| SCEdit, $k=1$ | 73.18 | 28.82 | 34.78 | ×0.87 |
| SCEdit, $k=3$ | 71.78 | 99.11 | 35.28 | ×0.87 |

$k=1$인 SCEdit의 학습 파라미터는 ControlNet의 7.9%였고 학습 메모리는 약 30% 적었다. $k=3$으로 키우면 FID는 1.40 낮아지고 학습 파라미터는 28.82M에서 99.11M으로 늘었다. 학습 메모리는 34.78GB에서 35.28GB로 늘었으며, 표에 표시된 상대 학습 시간은 두 설정 모두 ×0.87이다.

논문의 그림 7은 Canny 에지와 함께 깊이, HED 경계, 의미 분할, 포즈 관절점, 색상, 인페인팅 마스크를 입력으로 쓴 생성 예시를 보여준다. 그림 8의 방법 간 비교에서 저자들은 Canny 에지로 제어한 협곡의 수면 반사와 의미 분할로 제어한 차량의 질감을 정성적으로 살폈다.

## 추론에서 따로 학습한 에지와 색상 분기 결합

식 (7)의 분기 구조는 여러 조건을 함께 학습하거나, 조건별로 학습한 모듈을 추론에서 결합하는 데 쓸 수 있다. 논문의 결합 실험은 따로 학습한 Canny 에지 모델과 색상 맵 모델을 짝이 없는 조건 입력에 적용했다. 에지 맵과 텍스트를 고정하고 색상 맵을 바꾸자 산의 윤곽을 유지하면서 계절감이 달라졌다. 저자들은 두 조건의 표현 사이를 보간한 생성 결과도 제시했다.

![Canny 에지와 색상 맵을 조합해 산의 계절감을 바꾸고 조건 사이를 보간한 예시](/assets/img/posts/scedit-efficient-and-controllable-image-diffusio/figure9.jpg){: w="800" }
_그림 9. (a)는 에지와 텍스트를 고정하고 색상 맵을 바꾼 결과다. (b)는 에지와 색상의 상대적 비중을 바꿔 보간한 결과로, 화면 앞쪽의 부두와 수면이 달라진다._

논문의 그림 10에서는 에지 조건 모델에 손그림을 넣어 스케치 기반 생성을 보여주고, 인페인팅 모델을 아웃페인팅에 적용해 입력 이미지의 바깥 영역을 채웠다. 각각 손그림에 대한 별도 적응과 아웃페인팅용 마스크 생성 패턴 조정 없이 적용한 사례다. 조건 결합과 두 전이는 정성 예시로 제시됐으며, 표 2의 FID와 학습 비용은 단일 Canny 조건에서 측정됐다.
