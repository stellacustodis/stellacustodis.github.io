---
title: "Compositional Visual Generation with Composable Diffusion Models"
seo_title: "Composable Diffusion 논문 리뷰: 여러 개념을 조합하는 이미지 생성"
date: 2026-11-29 23:58:39 +0900
permalink: /posts/compositional-visual-generation-with-composable/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, compositional-generation, energy-based-models, classifier-free-guidance]
description: "확산 모델의 역전이에서 조건별 보정량을 더하거나 빼 여러 개념을 조합하는 방법을 살펴본다. CLEVR의 객체 위치와 관계 실험에서 조건 충족 정확도와 FID가 어떻게 달라지는지 비교한다."
related: [reduce-reuse-recycle-compositional-generation-wi, tutorial-on-energy-based-learning, cfg, evaluating-and-improving-compositional-text-to-v, multidiffusion]
paper:
  authors: "Nan Liu, Shuang Li, Yilun Du, Antonio Torralba, and Joshua B. Tenenbaum"
  venue: "ECCV 2022"
  institutions: ["University of Illinois Urbana-Champaign", "MIT"]
  notable_authors: ["Antonio Torralba", "Joshua B. Tenenbaum"]
  url: "https://energy-based-model.github.io/Compositional-Visual-Generation-with-Composable-Diffusion-Models/"
---

## 복합 장면의 속성 결합과 조건별 보정

텍스트 조건부 확산 모델(diffusion model)은 여러 객체가 등장하는 장면에서 속성을 다른 객체에 붙이거나 상대 위치를 뒤바꿀 수 있다. 저자들은 장면 설명이 복잡해질수록 고정 크기 표현에 더 많은 정보를 담아야 한다는 점을 가능한 원인으로 제시한다. 제안법은 장면을 여러 조건으로 나누고, 각 역확산 단계에서 조건별 보정량을 계산해 결합한다. 같은 연산을 텍스트 설명, 객체 위치, 객체 관계, 얼굴 속성에 적용한다. [논문 프로젝트 페이지](https://energy-based-model.github.io/Compositional-Visual-Generation-with-Composable-Diffusion-Models/)

![텍스트 설명, 객체 위치, 객체 관계, 얼굴 속성을 조합한 생성 예시](/assets/img/posts/compositional-visual-generation-with-composable/fig1.jpg){: w="700" }
_그림 1. 텍스트 구절, 2차원 좌표, 객체 사이의 관계, 얼굴 속성을 조건으로 조합한 결과다._

개념별 정보를 결합하는 연산은 선행 에너지 기반 모델(energy-based model, EBM)에서도 쓰였다. 저자들은 EBM을 직접 학습할 때의 불안정성과 확장 어려움을 배경으로, 학습된 확산 모델의 출력에 같은 조합 원리를 적용한다.

## 에너지의 합을 역확산의 평균 보정량으로 옮기기

이미지 $x$와 시점 $t$의 잡음 섞인 이미지 $x_t$는 $\mathbb{R}^D$의 벡터다. 식 (1)에서 정방향 경로의 결합분포는 실제 데이터 분포 $q(x_0)$에 $t=1$부터 $T$까지의 마르코프 전이 $q(x_t\mid x_{t-1})$를 곱해 얻는다. 이 전이들은 이미지에 가우시안 잡음을 단계적으로 더한다. 생성 경로의 결합분포는 표준 가우시안 사전분포 $p(x_T)$에 $t=T$부터 $1$까지의 모델 전이 $p_\theta(x_{t-1}\mid x_t)$를 곱해 얻는다. 생성할 때는 이 순서로 $x_T$에서 출발해 최종 이미지 $x_0$에 도달한다. 식 (2)와 (3)에서 역전이의 평균은 $x_t+\epsilon_\theta(x_t,t)$이고 분산 표기는 $\sigma_t^2$다. 이 표기에서 $\epsilon_\theta$는 현재 상태에 더할 평균 보정 벡터다.

스칼라 에너지 $E_\theta(x)$는 식 (4)의 비정규화 밀도 $e^{-E_\theta(x)}$를 정한다. 로그 밀도를 $x$로 미분하면 정규화 상수가 사라져 스코어(score)는 $\nabla_x\log p_\theta(x)=-\nabla_x E_\theta(x)$가 된다. 식 (5)의 랑주뱅 동역학(Langevin dynamics)은 현재 상태에 스코어의 $\lambda/2$배와 가우시안 잡음을 더한다. 역확산도 현재 상태에 모델의 보정량과 가우시안 잡음을 더하는 구조를 공유한다. 저자들은 확산 단계 수가 무한대로 늘어나는 극한에서 잡음 제거 네트워크가 분포의 스코어를 예측한다는 해석을 바탕으로, 유한한 역확산의 각 단계에서 $\epsilon_\theta$를 조합에 쓰는 스코어로 취급한다.

식 (6)에서 여러 EBM의 밀도를 곱하면 지수 안의 에너지가 합쳐진다.

$$
p_{\mathrm{compose}}(x)
\propto \prod_{i=1}^{n} p^i_\theta(x)
\propto \exp\left(-\sum_{i=1}^{n} E^i_\theta(x)\right).
$$

식 (6)의 로그를 미분하면 조합 분포의 스코어는 개별 스코어의 합이 된다. 식 (7)은 이 합에 $\lambda/2$를 곱해 한 번의 랑주뱅 갱신에 사용한다. 확산 모델에 대응하는 식 (8)은 같은 $x_t$와 $t$에서 얻은 모델별 보정량 $\epsilon^i_\theta(x_t,t)$를 더해 역전이 평균을 정한다. 하나의 스칼라 에너지 함수의 기울기로 표현하려면 벡터장이 보존적(conservative)이어야 한다. 저자들은 확산 모델이 학습한 스코어장이 이 성질을 벗어날 수 있다고 지적한다.

## AND의 조건별 밀도비와 NOT의 역수 가중치

### AND는 무조건부 기준에서 각 조건의 보정량을 더한다

$c_i$는 이미지에 포함할 $i$번째 조건이다. 식 (9)는 이미지 $x$가 주어졌을 때 조건들이 서로 독립이라고 두고, 결합 우도를 $\prod_{i=1}^{n} p(c_i\mid x)$로 분해한다. 베이즈 규칙에 따라 $p(c_i\mid x)=p(x\mid c_i)p(c_i)/p(x)$를 대입하면, 고정된 조건의 $p(c_i)$는 $x$에 대한 비례 상수에 들어간다. 식 (10)의 조합 분포는 다음과 같다.

$$
p(x\mid c_1,\ldots,c_n)
\propto
p(x)\prod_{i=1}^{n}\frac{p(x\mid c_i)}{p(x)}.
$$

앞의 $p(x)$는 무조건부 이미지 분포다. 각 밀도비는 해당 조건이 붙었을 때 이미지의 밀도가 이 기준에 비해 얼마나 달라지는지 나타낸다. $p(x)>0$인 범위에서 식 (10)을 전개하면 $p(x)^{1-n}\prod_i p(x\mid c_i)$가 된다. 조건부 밀도마다 들어 있는 공통 기준을 분모의 $p(x)$로 보정하고, 앞에 기준 분포를 한 번 남기는 구조다.

밀도비의 로그가 정의되는 곳에서 이를 미분하면 조건부 스코어에서 무조건부 스코어를 뺀 값이 나온다. 같은 구조를 시점 $t$의 모델 출력에 적용한다. 무조건부 보정량을 $b_t=\epsilon_\theta(x_t,t)$, 조건별 차분을 $\Delta_i=\epsilon_\theta(x_t,t\mid c_i)-b_t$로 쓰면 식 (11)은 다음과 같다.

$$
\epsilon^*(x_t,t)=b_t+\alpha\sum_{i=1}^{n}\Delta_i.
$$

$\alpha$는 각 밀도비의 온도 조절(temperature scaling)에 대응하는 계수다. 조건이 하나면 식 (11)은 분류기 없는 가이던스(classifier-free guidance)의 형태가 된다.

### NOT은 제외할 개념의 조건별 보정량을 뺀다

제외할 개념을 $\tilde c_j$로 두면 식 (13)은 AND의 조건별 우도 곱을 $p(\tilde c_j\mid x)^\beta$로 나눈다. 식 (14)는 이를 베이즈 규칙으로 치환해 AND 분포에 $(p(x)/p(x\mid\tilde c_j))^\beta$를 곱하는 형태로 쓴다. 제외 조건의 우도가 양수이고 $\beta>0$이면, 그 우도가 작을수록 논문의 역수 가중치가 커진다. 이진 사건의 여집합 확률은 $1-p(\tilde c_j\mid x)$이며, 논문의 NOT은 우도의 역수에 기반한 가중치로 정의된다.

식 (14)의 로그에서 역수 항을 미분하면 제외 조건의 스코어 차분에 음의 부호가 붙는다. $\tilde\Delta_j=\epsilon_\theta(x_t,t\mid\tilde c_j)-b_t$로 두면 식 (15)은 다음과 같다.

$$
\epsilon^*(x_t,t)=b_t+\alpha\left(
\sum_{i=1}^{n}\Delta_i-\beta\tilde\Delta_j
\right).
$$

$\beta$는 포함 조건들의 차분에 대한 제외 항의 상대 강도를 정하고, $\alpha$는 괄호 안의 조합 전체에 적용된다.

## 같은 이미지 상태에서 모든 조건을 평가하는 샘플러

AND와 NOT 모두 합성 보정량 $\epsilon^*$를 역전이 평균 $x_t+\epsilon^*$에 넣는다. 식 (12)는 그 평균과 분산 $\sigma_t^2$를 쓰는 가우시안에서 다음 상태를 한 번 뽑는다. 아래 의사코드는 Algorithm 1의 두 경우를 하나의 반복문으로 나타낸다.

```text
x ← 표준 가우시안 N(0, I)에서 샘플링

for t = T, ..., 1:
    base ← εθ(x, t)
    guidance ← 각 포함 조건 c에 대한 (εθ(x, t | c) - base)의 합

    if 제외 조건이 주어졌으면:
        excluded ← εθ(x, t | 제외 조건) - base
        guidance ← guidance - β × excluded

    mean ← x + base + α × guidance
    x ← N(mean, σ_t²)에서 샘플링

return x
```

한 반복에서는 모든 모델 출력에 같은 $x_t$와 $t$를 사용한다. 그래야 각 차분이 같은 지점에서 계산된다. 무조건부 출력은 그 시점에서 한 번 계산해 모든 차분에 공유한다. 포함 조건이 $n$개면 한 단계에 필요한 모델 출력은 $n+1$개이고, 제외 조건 하나를 추가하면 $n+2$개다. 사전학습 모델을 추가 학습 없이 재사용할 수 있으며, 각 역전이에서 평가할 출력 수는 조건 수에 따라 늘어난다.

![같은 시점의 이미지에서 조건별 스코어를 계산해 조합하는 구조](/assets/img/posts/compositional-visual-generation-with-composable/fig2.png){: w="800" }
_그림 2. 산으로 이어지는 길과 길가의 노란 나무를 조건으로 입력한다. 각 단계에서 조건별 보정량을 합성해 다음 상태를 샘플링하고, 이를 반복해 최종 이미지 $x_0$를 얻는다._

## 긴 문장과 개별 구절로 조건을 준 GLIDE

텍스트 실험에서는 분류기 없는 가이던스를 지원하는 공개 소형 GLIDE를 사용한다. 원래 GLIDE는 분홍빛 하늘, 바다의 돛단배, 수상 방갈로를 한 문장으로 받는다. Composed GLIDE는 세 구절을 각각 조건으로 평가해 AND로 합친다. 추가 학습 없이 조건을 입력하고 결합하는 방식만 바꾼 비교다. 저자들은 그림 3의 정성 예시에서 Composed GLIDE가 수상 방갈로와 같은 세부 요소를 더 잘 반영했다고 보고한다.

![한 문장으로 입력한 GLIDE와 짧은 구절을 합성한 Composed GLIDE의 생성 결과](/assets/img/posts/compositional-visual-generation-with-composable/fig3.jpg){: w="700" }
_그림 3. GLIDE와 Composed GLIDE에 같은 장면 설명을 주었을 때의 생성 결과다._

## 좌표 하나로 학습한 모델에 여러 객체 위치를 지정하기

CLEVR 학습 데이터는 $128\times128$ 이미지 30,000장이다. 한 이미지에 객체가 1~5개 있고, 그중 임의로 고른 객체 하나의 2차원 좌표를 학습 레이블로 제공한다. 추론에서는 여러 좌표를 AND로 묶어 지정된 위치에 객체를 생성한다. 저자들은 좌표가 이진 속성으로 표현되지 않아 부정의 의미를 해석하기 어렵다고 설명한다.

![다섯 개와 일곱 개의 좌표를 입력한 CLEVR 객체 배치 예시](/assets/img/posts/compositional-visual-generation-with-composable/fig4.jpg){: w="800" }
_그림 4. 다섯 개 또는 일곱 개의 좌표를 AND로 조합한 정성 비교다. 지정한 위치의 누락과 추가 객체를 함께 살펴볼 수 있다._

정량 평가에서는 실제 학습 이미지로 이진 판별기를 훈련한다. 판별기는 생성 이미지와 조건 하나를 받아 해당 조건이 충족됐는지 판정한다. 정확도는 **지정한 조건을 모두 통과한 이미지의 비율**이다. CLEVR에서 이 지표가 검사하는 범위는 지정된 위치의 충족 여부다. 조건 하나는 학습 때와 같은 설정이며, 두 개와 세 개는 새로운 조합을 평가하는 설정이다. 각 평가 설정에서 방법별로 5,000장을 생성한다. 프레셰 인셉션 거리(Fréchet Inception Distance, FID)는 Clean-FID로 측정하며, 낮을수록 생성 이미지와 실제 이미지의 특징 분포가 가깝다. 저자들은 통상적인 50,000장보다 적은 5,000장을 사용한 것이 FID를 높이는 요인이라고 설명한다.

비교군에는 이미지 공간에서 조건을 조합하는 EBM, 판별 손실을 줄이도록 잠재 코드를 최적화하는 StyleGAN2, StyleGAN2의 잠재 공간에서 사전학습 판별기로 에너지를 구성하는 LACE가 포함된다. 텍스트 설명 조합 이외의 과제에서 비교군 GLIDE는 제안법과 같은 데이터로 학습했다.

_표 1. CLEVR 객체 위치 조건을 적용한 $128\times128$ 이미지의 평가 결과._

| 모델 | 1개 정확도 ↑ (%) | 1개 FID ↓ | 2개 정확도 ↑ (%) | 2개 FID ↓ | 3개 정확도 ↑ (%) | 3개 FID ↓ |
|---|---:|---:|---:|---:|---:|---:|
| EBM | 70.54 | 78.63 | 28.22 | 65.45 | 7.34 | 58.33 |
| StyleGAN2 | 1.04 | 51.37 | 0.04 | 23.29 | 0.00 | 19.01 |
| LACE | 0.70 | 50.92 | 0.00 | 22.83 | 0.00 | 19.62 |
| GLIDE | 0.86 | 61.68 | 0.06 | 38.26 | 0.00 | 37.18 |
| 제안법 | **86.42** | **29.29** | **59.20** | **15.94** | **31.36** | **10.51** |

세 위치를 모두 만족하는 정확도는 제안법이 31.36%로, 이 설정에서 정확도가 가장 높은 비교군인 EBM보다 24.02%p 높다. 제안법에서도 지정 위치를 모두 만족한 비율은 조건 수가 늘수록 낮아졌다.

## 객체 관계에서는 정확도와 FID의 순위가 갈린다

Relational CLEVR는 $128\times128$ 학습 이미지 50,000장으로 구성된다. 각 이미지에 객체가 1~5개 있으며, 레이블 하나가 두 객체의 관계를 묘사한다. 객체가 하나인 경우 두 번째 객체는 비어 있다. 제안법은 한 관계를 조건으로 학습하고, 추론에서 한 객체가 여러 관계에 걸쳐 등장하는 장면을 합성한다.

![두 공간 관계를 동시에 지정한 Relational CLEVR 생성 결과 비교](/assets/img/posts/compositional-visual-generation-with-composable/fig5.jpg){: w="700" }
_그림 5. 첫 예시는 같은 파란 큐브를 노란 구의 왼쪽이면서 청록색 원기둥의 앞에 놓도록 요구한다._

_표 2. Relational CLEVR 객체 관계 조건을 적용한 $128\times128$ 이미지의 평가 결과._

| 모델 | 1개 정확도 ↑ (%) | 1개 FID ↓ | 2개 정확도 ↑ (%) | 2개 FID ↓ | 3개 정확도 ↑ (%) | 3개 FID ↓ |
|---|---:|---:|---:|---:|---:|---:|
| EBM | **78.14** | 44.41 | **24.16** | 55.89 | **4.26** | 58.66 |
| StyleGAN2 | 20.18 | **22.29** | 1.66 | 30.58 | 0.16 | 31.30 |
| LACE | 1.10 | 40.54 | 0.10 | 40.61 | 0.04 | 40.60 |
| GLIDE | 32.68 | 57.48 | 7.48 | 59.47 | 2.14 | 61.52 |
| 제안법 | 60.40 | 29.06 | 21.84 | **29.82** | 2.80 | **26.11** |

관계 충족 정확도는 EBM이 세 설정에서 가장 높다. FID는 관계 한 개에서 StyleGAN2, 두 개와 세 개에서 제안법이 가장 낮다. 세 관계 조건에서 제안법은 FID 26.11을 기록했고, 모든 관계를 만족한 이미지는 2.80%였다. 그림 5에서 저자들은 GLIDE와 DALLE-2가 시각적으로 그럴듯한 이미지를 생성하면서 입력의 공간 관계를 놓친 사례를 보고한다.

## 얼굴 속성은 포함 조건과 제외 조건을 함께 쓴다

FFHQ 원본은 레이블 없는 얼굴 이미지 70,000장으로 구성된다. 논문이 사용한 레이블은 사전학습 판별기로 만든 미소, 성별, 안경 착용 여부의 세 이진 속성이며, 레이블이 붙은 이미지는 51,067장이다. 그림 1(d)의 왼쪽 예시는 미소를 포함하고 ‘여성’과 ‘안경 착용’으로 표시된 속성을 제외하도록 지정한다.

## 조건을 나눠 넣어도 남는 속성 혼동과 객체 융합

그림 6은 개별 조건과 조합 결과를 나란히 보여준다. 사람 이미지 생성을 피하도록 학습된 GLIDE에서는 버스와 사람을 함께 요청했을 때 사람 조건이 누락됐다. 그림 6(c)의 왼쪽 패널에서는 ‘붉은 숲 속의 곰’이라는 단일 조건을 주었을 때 숲에 붙어야 할 붉은색이 곰에 나타났다. 새와 꽃을 함께 요청한 사례에서는 새의 형태와 꽃의 색을 가진 물체가 나타났다. 저자들은 이런 융합을 객체가 이미지 중앙에 있는 사례에서 자주 관찰했다.

![개별 조건과 조합 결과를 나란히 놓은 성공 및 실패 예시](/assets/img/posts/compositional-visual-generation-with-composable/fig6.jpg){: w="700" }
_그림 6. 낙타와 숲이 함께 나온 성공 예시와 개념 누락, 속성 혼동, 객체 융합 사례를 비교한다._

실험에서 성공적으로 조합한 모델들은 같은 모델의 인스턴스였다. 저자들은 서로 다른 데이터셋에서 학습한 확산 모델끼리 조합했을 때 성공이 제한적이었다고 보고한다. 별도로 학습한 EBM을 조합한 선행 사례를 바탕으로, 보존적 스코어장 같은 구조를 확산 모델에 도입하는 방향을 제안한다.
