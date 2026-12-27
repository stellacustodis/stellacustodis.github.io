---
title: "Don’t drop your samples! Coherence-aware training benefits Conditional diffusion"
seo_title: "Coherence-Aware Diffusion 논문 리뷰: 어긋난 캡션도 학습에 쓰기"
date: 2026-11-26 00:47:25 +0900
permalink: /posts/don-t-drop-your-samples-coherence-aware-training/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, conditional-generation, noisy-labels, classifier-free-guidance]
description: "Coherence-Aware Diffusion은 이미지와 조건의 일치도를 추가 입력으로 사용해, 캡션이나 레이블이 어긋난 이미지도 학습에 활용한다. 텍스트, 클래스, 시맨틱 맵 실험에서 일치도가 생성 결과에 미치는 영향을 살펴본다."
related: [ddim]
paper:
  authors: "Nicolas Dufour, Victor Besnier, Vicky Kalogeiton, David Picard"
  venue: "CVPR 2024"
  presentation: "Highlight"
  institutions: ["École des Ponts ParisTech", "École Polytechnique", "Valeo.ai", "Univ Gustave Eiffel"]
---

## 어긋난 캡션을 걸러낼 때 함께 사라지는 학습 신호

LAION-5B나 CC12M처럼 웹에서 모은 데이터에는 이미지의 일부만 설명하거나 다른 대상을 가리키는 캡션이 섞인다. CLIP 유사도에 임계값을 두어 일치도가 낮은 쌍을 걸러내면, 잡음 제거를 학습하는 데 쓸 수 있는 이미지도 함께 빠진다. 일치도 인식 확산(Coherence-Aware Diffusion, CAD)은 각 학습 쌍에 이미지와 조건의 일치도 점수가 주어진다고 가정한다. 과제에 맞는 추정기로 얻은 점수를 기존 조건과 함께 입력하면, 모델은 이미지를 학습에 활용하면서 점수에 따라 조건을 얼마나 따를지 학습할 수 있다.

관련 연구에서 논의한 재캡셔닝(re-captioning)은 캡션을 다시 생성해 이미지와의 대응을 개선한다. 이 접근에는 상세한 캡션을 생성할 모델이 필요하며, 새 캡션의 분포와 실제 생성 요청에 쓰이는 프롬프트의 차이도 다뤄야 한다. 저자들은 CLIP 점수로 이미지 캡셔너를 조건화한 연구와의 유사성을 언급한다. CAD에서 점수로 조건화하는 대상은 이미지를 생성하는 확산 모델이다.

이미지 $X$와 조건 $y$는 학습 데이터 분포 $p_{\mathrm{data}}$에서 뽑는다. 순방향 확산에서는 시점 $t\in[0,1]$에서 아래와 같이 잡음이 섞인 입력 $X_t$를 만든다. $\gamma(t)$는 잡음 스케줄이고 $\epsilon\sim\mathcal N(0,1)$은 예측할 잡음이다.

$$
X_t=\sqrt{\gamma(t)}X+\sqrt{1-\gamma(t)}\epsilon
$$

잡음 예측기 $\epsilon_\theta$는 $X_t$, $y$, $t$를 받는다. 식 (1)은 데이터 쌍과 균등하게 뽑은 시점에 대해 예측 오차의 $L_2$ 노름을 평균한다.

$$
L_{\mathrm{simple}}
=
\mathbb{E}_{(X,y)\sim p_{\mathrm{data}},\,t\sim\mathcal{U}[0,1]}
\left[\left\lVert
\epsilon-\epsilon_\theta(X_t,y,t)
\right\rVert\right].
\tag{1}
$$

학습 목표가 이미지에 섞인 잡음이므로 캡션이 어긋난 이미지에도 잡음 제거를 학습할 신호가 남는다. CAD는 각 쌍에 주어진 일치도 $c\in[0,1]$을 사용한다. $c=1$은 $y$가 $X$에 가장 잘 맞는 경우를, $c=0$은 일치도가 가장 낮은 경우를 나타낸다. 식 (2)는 데이터에서 $(X,y,c)$를 함께 뽑고 잡음 예측기의 입력에 $c$를 추가한다.

$$
L_{\mathrm{simple}}
=
\mathbb{E}_{(X,y,c)\sim p_{\mathrm{data}},\,t\sim\mathcal{U}[0,1]}
\left[\left\lVert
\epsilon-\epsilon_\theta(X_t,y,c,t)
\right\rVert\right].
\tag{2}
$$

식 (2)는 점수가 낮은 쌍의 오차도 같은 방식으로 평균한다. 일치도는 예측기에 들어가 모델이 $y$의 활용 정도를 학습하는 데 쓰인다. 손실 가중 방식(Weighted)에서는 일치도가 낮을수록 해당 샘플의 오차가 손실에 기여하는 정도를 줄인다.

## 높은 일치도와 낮은 일치도의 예측 차이로 가이던스 만들기

분류기 없는 가이던스(classifier-free guidance, CFG)는 같은 잡음 상태에서 조건부 예측과 무조건 예측을 구한다. 일반 CFG는 학습 중 일부 샘플에서 조건을 제거해 두 분기를 학습한다. 식 (3)의 $x_t$는 역확산 중 시점 $t$의 현재 상태다. 논문은 식 (3)과 식 (4)에서 네트워크의 시점 입력 $t$를 표기상 생략한다. $\varnothing$는 조건을 제거한 입력이고, $\omega$는 두 예측의 차이를 얼마나 더할지 정하는 가이던스 강도다.

$$
\hat{\epsilon}_\theta(x_t,y)
=
\epsilon_\theta(x_t,y)+
\omega\bigl(
\epsilon_\theta(x_t,y)-\epsilon_\theta(x_t,\varnothing)
\bigr).
\tag{3}
$$

최대 일치도를 입력했을 때 모델이 $y$를 활용하는 정도도 학습 결과에 달려 있다. 조건의 영향을 강화하기 위해 일치도 인식 CFG(Coherence-Aware CFG, CA-CFG)는 $c=1$의 예측을 기준으로 삼고, $c=0$의 예측과의 차이를 더한다. 두 분기는 서로 다른 일치도를 학습한 하나의 모델에서 얻으므로 CFG를 위한 별도의 조건 제거가 필요 없어진다.

$$
\hat{\epsilon}_\theta(x_t,y)
=
\epsilon_\theta(x_t,y,1)+
\omega\bigl(
\epsilon_\theta(x_t,y,1)-\epsilon_\theta(x_t,y,0)
\bigr).
\tag{4}
$$

식 (4)의 높은 점수 예측을 $h$, 낮은 점수 예측을 $\ell$로 두고 전개하면 $(1+\omega)h-\omega\ell$이다. $\omega=0$에서는 $h$ 한 번만 계산하면 된다. 두 예측이 같으면 $\omega$를 높여도 보정항은 0이다. 두 예측을 모두 계산할 때는 같은 $x_t$와 $t$를 입력해 동일한 잡음 상태에서 비교한다.

아래 의사코드에서 식 (4)를 구현하려면 `y_high`와 `y_low`에 같은 $y$를 넣는다. 논문의 텍스트 실험에서는 낮은 점수 분기에 무작위 문자로 만든 네거티브 프롬프트를 넣었다.

```python
def guided_noise(predict_noise, x_t, t, y_high, y_low, omega):
    high = predict_noise(x_t, y_high, 1, t)
    if omega == 0:
        return high

    low = predict_noise(x_t, y_low, 0, t)
    return high + omega * (high - low)
```

## COCO-10K에서 갈라지는 FID와 CLIPScore 순위

텍스트 실험에서는 CC12M과 LAION Aesthetics 6+를 섞어 파라미터 1억 8,800만 개 규모의 수정된 RIN을 24만 스텝 학습했다. 고정된 FLAN-T5 XL이 만든 텍스트 임베딩은 LayerScale로 초기화한 셀프 어텐션(self-attention) 트랜스포머 층 두 개를 거친다. 텍스트 조건은 각 RIN 블록의 교차 어텐션(cross-attention)을 통해 잠재 분기에 들어간다.

학습 쌍의 일치도를 구할 때는 MetaCLIP H/14 점수를 논문이 균등 분포로 기술한 8개 이산 구간에 배정하고, 구간 인덱스를 0에서 1로 정규화했다. CAD는 이렇게 얻은 일치도 점수를 잠재 벡터로 임베딩해 기존 조건과 결합한다.

같은 CAD 모델에서 생성 시 $c$를 높이자 전반적으로 CLIPScore는 올라가고 FID는 내려갔다. 아보카도 모양 안락의자 예시에서는 $c$를 낮추면서 아보카도의 특징이 먼저 약해졌다. 너구리 예시에서는 낮은 점수에서도 우주복과 별이 보이는 밤하늘이 남았다. 텍스트 조건의 영향이 약해져도 일부 단서는 남을 수 있다. 저자들은 CLIP이 배경보다 주요 피사체에 더 민감할 수 있다는 점을 가능한 설명으로 제시했다.

![일치도를 바꿔 생성한 우주복 차림의 너구리와 아보카도 모양 안락의자, 그리고 CLIPScore와 FID 곡선](/assets/img/posts/don-t-drop-your-samples-coherence-aware-training/figure2.jpg){: w="800" }
_그림 2. 생성 예시(a)는 왼쪽에서 오른쪽으로 일치도가 높아진다. CLIPScore와 FID 그래프(b)의 가로축은 오른쪽에서 왼쪽으로 일치도가 높아진다._

Baseline은 일치도 정보를 사용하지 않고 학습한다. 논문의 실험 설정 절은 Filtered가 하위 3개 구간을 제외한다고 설명하며, 정량 결과 절에서는 CLIPScore 0.41 미만을 제거 기준으로 제시한다. Weighted는 실험 설정 절에 따르면 정규화한 일치도로 샘플별 손실에 가중치를 준다.

그림 3(a)는 COCO 표본 1만 개를 사용한 제로샷(zero-shot) 평가다. 각 방법에서 FID가 가장 낮은 $\omega$를 골랐으므로 행마다 가이던스 강도가 다를 수 있다. FID는 생성 이미지와 실제 이미지의 특징 분포 사이의 차이를 평가하며, CLIPScore는 이미지와 텍스트의 대응을 평가한다. 정밀도(precision, P), 재현율(recall, R), 밀도(density, D), 커버리지(coverage, C)는 실제 이미지와 생성 이미지의 분포가 특징 공간에서 겹치는 양상을 서로 다른 방식으로 평가한다. 이 실험에서는 분포 비교에 CLIP 특징을 사용했다.

| 학습 방식 | $\omega$ | FID ↓ | CLIPScore ↑ | P ↑ | R ↑ | D ↑ | C ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 10 | 91.9 | 25.96 | 0.281 | 0.047 | 0.181 | 0.222 |
| Weighted | 5 | 98.3 | 25.15 | 0.192 | 0.046 | 0.111 | 0.155 |
| Filtered | 10 | 85.8 | 26.52 | 0.281 | 0.061 | 0.175 | 0.233 |
| CAD | 15 | 69.4 | 26.16 | 0.373 | 0.078 | 0.265 | 0.315 |

이 설정에서 CAD의 FID가 가장 낮았고 P·R·D·C가 모두 가장 높았다. CLIPScore는 Filtered에서 가장 높았다. 그림 3(c)의 곡선에서도 CLIPScore가 비슷한 구간에서 CAD의 FID가 더 낮았다.

사용자 평가에서는 무작위로 뽑은 COCO 캡션에 대해 비교 방법별로 이미지 쌍 10개를 만들고, 36명에게 이미지 품질과 프롬프트 일치도를 따로 판단하도록 했다. 그림 3(b)의 세 쌍별 비교에서 CAD는 두 질문 모두 과반의 선택을 받았다. 프롬프트 일치도에 대한 사람의 선택은 표의 CLIPScore 순위와 달랐다.

![COCO-10K 정량 결과, 사용자 선호도, 방법별 FID와 CLIPScore 곡선](/assets/img/posts/don-t-drop-your-samples-coherence-aware-training/figure3.png){: w="800" }
_그림 3. 방법별 최저 FID 설정(a), 이미지 품질과 텍스트 일치도에 대한 사용자 선호(b), 방법별 FID–CLIPScore 곡선(c)._

## ImageNet-64와 CIFAR-10에서 달라지는 필터링 효과

클래스 조건 실험은 RIN으로 CIFAR-10과 ImageNet-64를 학습했다. 레이블 잡음은 사전 학습 분류기의 예측 분포에 온도 $\beta$를 적용해 레이블을 다시 뽑는 방식으로 만들었다. 저자들은 분류기가 예측한 분포의 엔트로피를 일치도 추정에 썼다. 점수에 사인파 위치 임베딩을 적용하고 다층 퍼셉트론(multilayer perceptron, MLP)으로 변환한 뒤, 클래스 토큰과 마찬가지로 RIN의 잠재 분기에 일치도 토큰을 넣었다.

클래스 정확도(Acc)는 생성 시 요청한 클래스와 평가 분류기가 예측한 클래스가 일치한 비율이다. 평가에는 CIFAR-10으로 학습한 Vision Transformer와 ImageNet용 DeiT를 사용했다. 아래 표는 그림 5(d)에서 FID와 Acc를 발췌했다. Baseline·Filtered·CAD의 레이블 재표본화 온도는 $\beta=0.5$이며, Filtered는 일치도 0.5 미만인 쌍을 제거했다. Conditional은 별도로 제시된 조건부 참조 행이다.

| 학습 방식 | ImageNet-64 FID ↓ | ImageNet-64 Acc ↑ | CIFAR-10 FID ↓ | CIFAR-10 Acc ↑ |
|---|---:|---:|---:|---:|
| Conditional | 7.56 | 0.475 | 8.97 | 0.954 |
| Baseline | 14.38 | 0.168 | 5.66 | 0.507 |
| Filtered | 10.20 | 0.338 | 9.48 | 0.634 |
| CAD | 9.11 | 0.327 | 4.75 | 0.906 |

ImageNet-64에서 필터링은 Baseline보다 FID와 정확도를 모두 개선했다. 재표본화한 세 방법 중 FID는 CAD가 가장 낮았고 정확도는 Filtered가 가장 높았다. CIFAR-10에서는 필터링이 Baseline보다 정확도를 높이는 동시에 FID를 악화시켰다. CAD는 CIFAR-10의 두 잡음 레이블 비교군보다 FID가 낮고 정확도가 높았다.

재표본화한 ImageNet-64로 학습한 CAD에서 저자들은 일치도가 0으로 갈 때 클래스 정확도가 $1/N$ 수준까지 떨어졌다고 보고했다. $N$은 클래스 수다. FID도 높아졌으며 저자들은 조건부 생성에서의 FID에 비교적 가까운 수준을 유지했다고 설명했다. DDPM 샘플링에서 요청 클래스가 달라도 동일한 잡음을 쓰도록 시드를 맞추자, 낮은 $c$에서 서로 다른 클래스 요청이 비슷한 이미지로 수렴했다. 별도의 CIFAR-10 실험에서는 클래스와 일치도를 MLP로 하나의 토큰에 합쳤다. 일치도가 낮아질수록 클래스별 토큰이 t-SNE 투영의 중심에 모였다.

![ImageNet의 일치도와 가이던스 강도별 결과, 클래스별 정량 비교, CIFAR-10 결합 토큰의 t-SNE 투영](/assets/img/posts/don-t-drop-your-samples-coherence-aware-training/figure5.jpg){: w="800" }
_그림 5. 일치도에 따른 정확도와 FID(a), CA-CFG의 정확도–FID 관계(b), 동일한 잡음에서 일치도와 요청 클래스를 바꾼 결과(c), 학습 방식 비교(d), 결합 토큰의 t-SNE 투영(e)._

250스텝 [DDIM](/posts/ddim/)으로 가이던스 강도를 바꾼 클래스 실험에서 저자들은 $\omega=1$일 때 FID가 가장 낮았고 정확도는 $\omega=0$보다 높았다고 보고했다. 가이던스를 더 높인 구간에서는 정확도와 FID가 함께 상승했다. 그림 4에서 $\omega=20$으로 생성한 말라뮤트는 혀를 내민 모습이 여러 샘플에서 반복됐고, 아이스크림에서는 흰 스쿱과 붉은 토핑이 자주 나타났다.

![가이던스 강도를 바꿔 생성한 말라뮤트와 아이스크림](/assets/img/posts/don-t-drop-your-samples-coherence-aware-training/figure4.jpg){: w="800" }
_그림 4. 가이던스 강도 $\omega=0,1,5,20$에서 생성한 말라뮤트와 아이스크림._

## 시맨틱 맵의 경계와 객체 삽입을 조절하는 픽셀별 일치도

장면을 지정하는 시맨틱 맵(semantic map)에서는 위치마다 조건의 신뢰도가 다를 수 있다. 논문은 사전 학습된 Stable Diffusion에 ControlNet을 붙이고, 시맨틱 맵과 픽셀별 일치도 맵을 연결해 입력했다. ADE20K 이미지의 캡션은 BLIP2로 생성했다. 분할 맵은 COCO로 학습한 MaskFormer가 예측했으며, 픽셀별 최대 소프트맥스 확률을 일치도로 사용했다. 두 맵을 연결할 때는 분할 레이블과 일치도가 같은 위치를 가리킨다.

그림 6(a)에서 모든 픽셀을 $c=1$로 두었을 때는 분할 맵을 따르면서도 장면이 부자연스러운 예시가 나왔다. 시맨틱 맵에 캐니 경계 검출(Canny edge detection)을 적용해 클래스 경계의 일치도를 낮추자 물체 윤곽을 조절할 여지가 생겼다. 저자들은 특정 영역의 일치도를 낮추고 프롬프트를 바꿔 분할 맵에 없던 물체를 그 영역에 생성하기도 했다. 다른 이미지에서 얻은 어린이 두 명의 일치도 패턴을 덧붙이고 프롬프트에도 어린이 두 명을 추가한 사례에서는, 낮은 점수의 영역이 새 객체의 위치와 형태를 유도했다.

아래 표는 그림 6(b)의 데이터셋별 비교를 발췌했다. 평균 교집합 대 합집합 비율(mean Intersection over Union, mIoU)은 클래스별 영역의 교집합을 합집합으로 나눈 값을 평균한 지표다.

| 지표 | ADE20K Baseline | ADE20K CAD | COCO Baseline | COCO CAD |
|---|---:|---:|---:|---:|
| FID ↓ | 33.67 | 30.88 | 20.1 | 18.1 |
| mIoU ↑ | 22.6 | 23.7 | 35.1 | 35.3 |
| P ↑ | 0.785 | 0.844 | 0.7876 | 0.8404 |
| R ↑ | 0.757 | 0.824 | 0.6760 | 0.8060 |
| C ↑ | 0.904 | 0.934 | 0.8956 | 0.9304 |

저자들은 정량 결과 절에서 텍스트 입력을 사용하는 설정과 사용하지 않는 설정 모두 일치도 맵을 추가했을 때 FID가 낮아졌다고 보고했다.

## 낮은 일치도에서 남는 조건과 점수 추정의 한계

낮은 일치도에서 ImageNet-64의 클래스 구분은 약해졌고, 텍스트 생성에는 우주복과 밤하늘 같은 단서가 남았다. 같은 점수로도 약해지는 정보의 범위가 과제에 따라 달랐다. FID에서 앞선 CAD가 조건과의 일치를 평가하는 지표까지 모두 앞서지는 않았다. COCO-10K의 방법별 최저 FID 설정에서는 Filtered의 CLIPScore가 가장 높았고, ImageNet-64의 재표본화 실험에서도 Filtered의 클래스 정확도가 더 높았다.

저자들은 일치도 추정의 신뢰성을 CAD의 주된 한계로 꼽았다. 잘못 추정한 점수가 학습에 쓰이면 생성 모델에 편향이 생길 수 있다. 분할 모델을 학습에 사용한 이미지에 적용하면 신뢰도가 전반적으로 높게 나올 수 있다. 저자들은 이 점을 고려해 ADE20K의 일치도를 추정할 때 COCO로 학습한 MaskFormer를 사용했다.
