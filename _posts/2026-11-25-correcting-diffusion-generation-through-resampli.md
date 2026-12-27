---
title: "Correcting Diffusion Generation through Resampling"
seo_title: "확산 재표본화 논문 리뷰: 입자 필터링으로 생성 오류 바로잡기"
date: 2026-11-25 23:10:07 +0900
permalink: /posts/correcting-diffusion-generation-through-resampli/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, particle-filtering, text-to-image, density-ratio-estimation]
description: "확산 모델의 디노이징 중간에 생성 경로를 재표본화하는 입자 필터링을 살펴본다. 판별기와 객체 검출기로 구성한 가중치가 객체 출현율, FID, 계산 비용에 어떤 영향을 주는지 비교한다."
related: [edm, ldm]
paper:
  authors: "Yujian Liu, Yang Zhang, Tommi Jaakkola, Shiyu Chang"
  venue: "CVPR 2024"
  presentation: "Highlight"
  institutions: ["UC Santa Barbara", "MIT-IBM Watson AI Lab", "MIT"]
  notable_authors: ["Tommi Jaakkola"]
  code: "https://github.com/UCSB-NLP-Chang/diffusion_resampling.git"
---

## 객체 검출 확률로 완성 이미지를 고르는 OBJECTSELECT

텍스트를 조건으로 이미지를 생성하는 확산 모델은 캡션에 언급된 객체를 빠뜨리거나 부자연스러운 형태를 만들 수 있다. 원문 그림 1의 Stable Diffusion v2.1 예시에서는 음료 잔이 누락되고, 다른 이미지에서는 사람의 왼쪽 종아리가 빠진다. 저자들은 이런 오류를 실제 이미지와 생성 이미지 사이의 분포 차이와 연결한다. 디노이징 네트워크의 표현력과 연속 경로를 수치적으로 풀 때 생기는 오차가 생성 분포에 영향을 줄 수 있기 때문이다.

캡션 $\boldsymbol{C}$에 객체 범주 $i$가 언급되면 $O_{Ci}=1$, 최종 이미지 $\boldsymbol{X}_0$에 해당 범주의 객체가 나타나면 $O_{Xi}=1$이다. 객체 누락은 $O_{Ci}=1$이고 $O_{Xi}=0$인 경우다. 교차 어텐션을 조정하는 선행 방법들은 캡션의 명사구에 따로 주의를 주거나 지정된 영역에서 특정 객체에 대한 어텐션을 높인다. 이 논문은 여러 생성 경로의 표본에 가중치를 매겨 다음 단계로 보낼 후보 집합을 바꾼다.

OBJECTSELECT는 한 캡션에서 이미지 $K$장을 완성한 뒤, 언급된 범주의 검출 확률을 곱한 점수가 가장 높은 이미지를 고른다. 한 객체의 검출 확률이 낮으면 곱 전체가 작아진다. GPT-Synthetic과 MS-COCO에서는 이 최종 선택만으로도 여러 객체 충실도 개선 방법보다 높은 출현율을 얻었다. 선택할 만한 후보를 확보하려면 여러 경로를 끝까지 계산해야 하고, 검출 확률이 높아도 이미지의 형태나 질감은 부자연스러울 수 있다.

## 입자 필터링에서 부모 보정값을 나누는 이유

$\boldsymbol{X}_t$는 노이즈 수준 $t$의 이미지 상태다. $t=0$은 깨끗한 이미지이고, $t$가 커질수록 노이즈가 증가한다. 생성은 $\boldsymbol{X}_T$에서 $\boldsymbol{X}_0$ 방향으로 진행한다. 식 (1)의 경로 밀도는 가우시안 초기 밀도 $q(\boldsymbol{X}_T)$에 $t=0,\ldots,T-1$의 전이 밀도 $q(\boldsymbol{X}_t\mid\boldsymbol{X}_{t+1},\boldsymbol{C})$를 곱한 것이다. 전이 밀도는 샘플러에 따라 달라진다. $p(\boldsymbol{X}_t\mid\boldsymbol{C})$는 캡션에 대응하는 실제 이미지에 수준 $t$의 가우시안 노이즈를 더한 분포이고, $q(\boldsymbol{X}_t\mid\boldsymbol{C})$는 생성 과정의 시점 $t$ 주변분포다.

논문이 소개한 선행 입자 필터링 연구는 비조건부 확산 모델에서 조건부 표본을 얻는 데 이 기법을 적용했다. 이 논문의 생성 모델은 이미 조건 $\boldsymbol{C}$를 받는다. 재표본화의 목표는 각 시점의 생성 분포 $q$와 실제 이미지에서 얻은 분포 $p$ 사이의 격차를 줄이는 것이다.

식 (3)의 제안 분포 $r$은 기존 디노이징 전이 $q$를 그대로 사용한다. 재표본화 가중치 $w$는 후보의 보정값 $\phi_t$를 그 후보를 제안한 부모의 보정값 $\phi_{t+1}$로 나눈 값이다.

$$
\begin{aligned}
r(\boldsymbol{X}_t\mid\boldsymbol{X}_{t+1},\boldsymbol{C}) &= q(\boldsymbol{X}_t\mid\boldsymbol{X}_{t+1},\boldsymbol{C}),\\
w(\boldsymbol{X}_{t+1},\boldsymbol{X}_t\mid\boldsymbol{C}) &=
\frac{\phi_t(\boldsymbol{X}_t\mid\boldsymbol{C})}{\phi_{t+1}(\boldsymbol{X}_{t+1}\mid\boldsymbol{C})}.
\end{aligned}
$$

분모가 하는 일은 부모 세대의 밀도에 반영된 보정을 소거하는 것이다. 이를 보려면 $\boldsymbol{C}$를 고정하고 $y$를 시점 $t+1$의 부모 상태, $x$를 시점 $t$의 후보 상태로 두면 된다. 부모 밀도가 $q(y\mid\boldsymbol{C})\phi_{t+1}(y\mid\boldsymbol{C})$에 비례하고 $q(y\mid\boldsymbol{C})>0$인 영역에서 부모 보정값이 양수이면, 가중치를 적용한 후보 밀도 $v_t$는 다음과 같이 전개된다.

$$
\begin{aligned}
v_t(x\mid\boldsymbol{C})
&\propto \int q(y\mid\boldsymbol{C})\phi_{t+1}(y\mid\boldsymbol{C})\,
q(x\mid y,\boldsymbol{C})\,
\frac{\phi_t(x\mid\boldsymbol{C})}{\phi_{t+1}(y\mid\boldsymbol{C})}\,dy\\
&= \phi_t(x\mid\boldsymbol{C})\int q(y\mid\boldsymbol{C})q(x\mid y,\boldsymbol{C})\,dy\\
&= q(x\mid\boldsymbol{C})\phi_t(x\mid\boldsymbol{C}).
\end{aligned}
$$

마지막 줄은 식 (4)의 곱 형태다. 이 곱을 적분한 정규화 상수가 양수이고 유한하면 $v_t$를 확률밀도로 정규화할 수 있다. 목표분포의 질량이 $q>0$인 영역에 있고 식 (5)처럼 $\phi_t=p/q$를 쓰면, 이 이상화된 밀도는 $p$와 일치한다. 첫 단계부터 같은 관계를 적용하려면 초기 입자도 보정된 초기 분포에서 뽑아야 한다. $\phi_T$가 상태에 무관한 양의 상수이면 초기 분포는 가우시안 $q(\boldsymbol{X}_T)$다. 실제 실행에서는 추정한 보정값과 유한한 입자로 목표 분포를 근사한다.

후보마다 제안에 사용한 부모를 기록해야 가중치의 분모를 계산할 수 있다. 후보 가중치의 합이 양수이고 유한할 때 이를 정규화하고 $K$번 복원추출한다. 같은 후보가 다음 세대의 여러 자리를 차지할 수 있다.

```text
particles ← q(X_T)에서 뽑은 초기 입자 K개

for t = T-1, ..., 0:
    for k = 1, ..., K:
        parent[k] ← particles[k]
        candidate[k] ← q(X_t | parent[k], C)에서 제안한 상태
        weight[k] ← φ_t(candidate[k] | C) / φ_{t+1}(parent[k] | C)

    total_weight ← sum(weight)
    require 0 < total_weight < ∞
    probabilities ← weight / total_weight
    indices ← probabilities를 사용해 복원추출한 인덱스 K개
    particles ← indices가 가리키는 candidate 상태들
```

Restart 샘플러에서는 ODE를 따라 $t+N$에서 $t$까지 디노이징한 뒤, 노이즈를 다시 추가하기 직전에 구간 양 끝의 보정값 비 $\phi_t/\phi_{t+N}$로 재표본화한다. 선택된 입자에 노이즈를 더해 수준 $t+N$으로 되돌린 뒤 같은 구간을 다시 디노이징한다. 그 뒤 노이즈 추가를 반복하거나 다음 구간의 도착점 $t-N'$까지 디노이징한다.

![일반 입자 필터링과 Restart 샘플러의 재표본화 위치](/assets/img/posts/correcting-diffusion-generation-through-resampli/figure2.png){: w="700" }
_그림 2. (a)는 한 단계의 제안과 재표본화, (b)는 Restart 구간에 결합한 절차다._

## 판별기의 이미지 밀도비와 검출기의 객체 언급 비율

PF-DISCRIMINATOR는 실제 이미지와 생성 이미지를 구분하는 판별기로 조건부 밀도비를 추정한다. 주어진 캡션에 대응하는 실제 이미지와 그 캡션으로 완성한 생성 이미지에 각각 가우시안 노이즈를 더해 학습 예시를 만든다. 판별기 $d$는 노이즈가 섞인 상태 $\boldsymbol{X}_t$, 캡션 $\boldsymbol{C}$, 시점 $t$를 받는다. 식 (6)은 $p(\boldsymbol{X}_t\mid\boldsymbol{C})$에서의 $-\log d$와 $q(\boldsymbol{X}_t\mid\boldsymbol{C})$에서의 $-\log(1-d)$를 각각 평균해 같은 비중으로 더하고, 그 합을 캡션과 시점에 대해 평균한다. 식 (7)은 이 손실을 최소화하는 판별기 $d^*$의 오즈 $d^*/(1-d^*)$를 조건부 밀도비에 연결한다. 실제로 학습한 판별기의 오즈를 밀도비 추정값으로 사용한다. 저자들은 판별기의 표현력과 최적화에 제약이 있어 학습된 판별기가 개별 객체 누락 신호를 놓칠 수 있다고 설명한다.

PF-HYBRID는 이미지 품질과 객체 누락에 별도의 신호를 쓴다. 객체 언급 벡터 $\boldsymbol{O}_C$는 캡션 $\boldsymbol{C}$에서 결정되므로 식 (8)에서 이를 조건에 추가해도 밀도비는 같다. 베이즈 규칙을 적용하면 캡션과 객체 언급 벡터의 사전확률 비, 이미지의 비조건부 밀도비, 객체 언급 확률의 비, 같은 객체 목록에서 남는 캡션 정합성의 비로 분해된다. 첫 항은 실제와 생성에 같은 캡션 사전분포를 적용하므로 1이다. 하이브리드 방식은 비조건부 이미지 밀도비와 객체 누락에 해당하는 언급 확률 비를 사용한다. 이미지 밀도비를 추정하는 판별기는 $\boldsymbol{X}_t$와 $t$만 받으므로 학습용 실제 이미지에 캡션이 없어도 된다.

식 (9)는 $\boldsymbol{X}_t$가 주어졌을 때 범주별 언급 여부가 조건부 독립이라고 가정해, 언급된 범주와 미언급 범주 각각에서 범주별 확률 비의 곱을 얻는다. 식 (13)의 하이브리드 보정값은 그중 언급된 범주의 곱에 이미지의 비조건부 밀도비를 곱한 값이다.

$$
\phi_t(\boldsymbol{X}_t\mid\boldsymbol{C})
= \frac{p(\boldsymbol{X}_t)}{q(\boldsymbol{X}_t)}
\cdot \frac{\prod_{i:O_{Ci}=1}p(O_{Ci}=1\mid\boldsymbol{X}_t)}
{\prod_{i:O_{Ci}=1}q(O_{Ci}=1\mid\boldsymbol{X}_t)}.
$$

언급 확률 비의 분자는 $\boldsymbol{X}_t$가 실제 이미지에서 왔을 때 캡션에 객체 $i$가 언급될 확률이다. 실제 이미지의 캡션이 이미지 내용을 대체로 반영한다는 전제에서, 식 (10)은 이 확률을 한 단계로 예측한 깨끗한 이미지 $f(\boldsymbol{X}_t)$에 대한 검출기의 객체 출현 확률로 근사한다. 분모는 $\boldsymbol{X}_t$가 생성 과정에서 왔을 때 입력 캡션에 그 객체가 언급됐을 확률이다. 생성 모델은 언급된 객체를 빠뜨릴 수 있으므로 식 (11)은 출현 확률에 미출현 확률과 계수 $a_{it}$의 곱을 더한다.

$$
a_{it} = \frac{(1-\kappa_{it})\pi_{it}}
{(1-\kappa_{it})\pi_{it}+1-\pi_{it}}.
$$

$\kappa_{it}$는 범주 $i$와 시점 $t$에서의 사전 출현율이고, $\pi_{it}$는 하이퍼파라미터다. $0<\pi_{it}<1$로 고정하면 $\kappa_{it}$가 낮을수록 $a_{it}$가 커진다. 평소 자주 누락되는 범주일수록 이미지에서 객체를 찾지 못했을 때도 캡션에 언급됐을 가능성을 더 크게 반영한다.

식 (12)의 사전 출현율을 구하기 위해 주어진 캡션 집합으로 입자 필터링 없이 이미지 집합을 한 차례 생성한다. 범주 $i$를 언급한 캡션 수가 분모이고, 그 캡션에 대응하는 $f(\boldsymbol{X}_t)$에서 검출기 출력이 $0.5$를 초과한 쌍의 수가 분자다. 이 임곗값은 사전 출현율을 집계할 때 적용한다. 재표본화 가중치의 언급 확률 비에는 검출기의 확률 출력을 사용한다. 미언급 객체의 출현과 색상·위치의 불일치는 하이브리드 가중치가 사용하지 않는 분해 항에 해당한다.

![조건부 판별기 방식과 하이브리드 방식의 보정값 계산 흐름](/assets/img/posts/correcting-diffusion-generation-through-resampli/figure3.png){: w="700" }
_그림 3. 조건부 판별기는 조건부 밀도비를 추정한다. 하이브리드 방식은 비조건부 밀도비에 검출기로 계산한 객체 언급 확률 비를 곱한다._

## 텍스트 조건 이미지 생성의 객체 출현율과 FID

객체 출현율은 각 캡션에서 언급된 객체 중 생성 이미지에 나타난 비율을 구한 뒤 캡션별로 평균한다. GPT-Synthetic은 MS-COCO 범주의 객체 2~5개와 임의의 색상·공간 관계를 포함한 캡션 500개로 구성된다. MS-COCO 객체 출현율에는 객체가 4개 이상 언급된 검증 캡션 261개를 사용한다. 프레셰 인셉션 거리(Fréchet Inception Distance, FID)는 객체가 하나 이상 언급된 MS-COCO 검증 캡션 5,000개를 기준으로 계산한다. 생성에 쓰는 객체 검출기는 ResNet-50을 백본으로 한 DETR이고, 출현율 평가에는 ResNet-101을 백본으로 한 DETR을 쓴다.

비교에는 기본 Stable Diffusion(SD), D-GUIDANCE, 어텐션을 제어하는 SPATIAL-TEMPORAL과 ATTEND-EXCITE, 완성 이미지를 고르는 OBJECTSELECT·TIFASELECT·REWARDSELECT가 포함된다. 텍스트 실험의 D-GUIDANCE는 하이브리드 방식으로 조건부 밀도비를 추정하고, 그 밀도비 로그의 이미지 상태에 대한 기울기를 스코어에 더한다. 기본 모델은 SD v2.1-base이며 SPATIAL-TEMPORAL은 v1.5를 사용한다. 두 어텐션 방법은 각자의 기존 샘플러를 쓰고 다른 방법들은 Restart를 사용한다. 저자 비교에서 Restart는 [EDM](/posts/edm/)의 SDE 샘플러보다 대체로 객체 출현율과 이미지 품질이 좋았다. 후보를 선택하는 방법끼리는 이미지당 디노이징 네트워크 평가 횟수(number of function evaluations, NFE)를 고정한다. 각 캡션에서 후보 수 $K=5,10,15$에 대해 각 방법의 기준으로 선택한 이미지를 평가한다.

![GPT-Synthetic과 MS-COCO의 객체 출현율 및 MS-COCO FID 비교](/assets/img/posts/correcting-diffusion-generation-through-resampli/figure4.png){: w="700" }
_그림 4. 왼쪽 패널의 객체 출현율은 GPT-Synthetic, 오른쪽 패널은 MS-COCO 기준이다. 두 패널의 FID는 모두 MS-COCO 기준이며, 후보를 선택하는 방법에서 큰 점은 더 많은 후보를 뜻한다._

그림 4에서 OBJECTSELECT는 높은 객체 출현율을 얻었고, FID는 같은 후보 수의 PF-HYBRID보다 높았다. PF-DISCRIMINATOR는 PF-HYBRID보다 FID와 객체 출현율이 모두 낮았다. 두 방법 사이에서 PF-HYBRID는 높은 출현율을 유지하면서 FID를 낮췄다. 저자들은 초록에서 MS-COCO의 기존 비교법 대비 객체 출현율 5% 개선과 FID 1.0 감소를 보고한다. 저자들의 범주별 분석에서는 세부 묘사가 필요한 작은 객체에서 개선이 두드러졌다.

![기본 SD, OBJECTSELECT, PF-HYBRID가 같은 캡션에서 생성한 이미지 비교](/assets/img/posts/correcting-diffusion-generation-through-resampli/figure5.jpg){: w="800" }
_그림 5. 기본 SD가 캡션의 객체를 빠뜨린 사례와 OBJECTSELECT에서 나이프와 포크의 형태가 부자연스럽게 나타난 사례가 포함돼 있다._

논문은 그림 5의 비교 예시와 함께 제안법 자체의 실패 사례도 부록 F에서 보고한다.

사람 평가에는 데이터셋별 캡션 100개를 사용했고 이미지마다 평가자 두 명이 참여했다. MS-COCO에서는 객체 범주의 쏠림을 줄이기 위해 사람을 언급한 캡션 25개와 언급하지 않은 캡션 75개를 뽑았다. 평가자는 이미지에 나타난 객체를 식별하고, 같은 캡션으로 생성한 두 이미지 중 더 실제 같고 자연스러운 쪽을 골랐다. 표 1의 품질 점수는 100쌍 중 해당 방법이 PF-HYBRID보다 선호된 횟수에서 50을 뺀 값이다. 음수는 PF-HYBRID가 더 자주 선택됐다는 뜻이다.

| 방법 | GPT-Synthetic 객체 출현율 (%) ↑ | GPT-Synthetic 품질 점수 ↑ | MS-COCO 객체 출현율 (%) ↑ | MS-COCO 품질 점수 ↑ |
|---|---:|---:|---:|---:|
| SD | 64.48 | -6.00 | 59.87 | -3.00 |
| REWARDSELECT | 71.97 | -3.00 | 63.25 | -3.00 |
| OBJECTSELECT | 70.96 | -11.00 | 67.35 | -9.00 |
| PF-DISCRIMINATOR | 68.87 | -8.00 | 59.98 | -2.00 |
| PF-HYBRID | 75.79 | – | 68.13 | – |

_표 1. 사람이 판정한 객체 출현율과 PF-HYBRID를 기준으로 한 쌍대 품질 비교._

MS-COCO에서 OBJECTSELECT의 객체 출현율은 PF-HYBRID에 가까웠고, 쌍대 품질 비교에서는 두 데이터셋 모두 가장 적게 선택됐다.

## 중간 재표본화와 가중치 구성 요소의 제거 실험

입자 필터링의 효과를 분리하기 위해 저자들은 일반 Restart로 후보 $K$개를 완성하고, 각 PF 방식과 같은 방법으로 계산한 최종 보정값 $\phi_0(\boldsymbol{X}_0\mid\boldsymbol{C})$가 가장 큰 이미지를 골랐다. 표 2의 두 `− PF` 행이 이 설정이다. `− Discriminator`는 하이브리드 가중치에서 비조건부 이미지 밀도비를 빼고 객체 언급 확률 비만 쓴다. `Object only`는 PF-DISCRIMINATOR의 판별기를 객체 검출기의 확률 출력을 특징으로 삼아 학습한 변형이다.

| 설정 | GPT-Synthetic 객체 출현율 (%) ↑ | MS-COCO 객체 출현율 (%) ↑ | MS-COCO FID ↓ |
|---|---:|---:|---:|
| PF-HYBRID | 72.96 | 83.84 | 24.03 |
| PF-HYBRID − PF | 67.16 | 80.49 | 24.18 |
| PF-HYBRID − Discriminator | 75.67 | 85.79 | 25.77 |
| PF-DISCRIMINATOR | 56.86 | 70.96 | 22.91 |
| PF-DISCRIMINATOR − PF | 57.09 | 72.13 | 23.28 |
| PF-DISCRIMINATOR의 Object only 변형 | 63.15 | 77.81 | 25.31 |

_표 2. 중간 재표본화와 보정 가중치의 구성 요소를 바꾼 결과._

하이브리드 가중치로 완성 이미지만 고르면 두 데이터셋의 객체 출현율이 낮아지고 FID도 나빠졌다. 조건부 판별기 방식에서 중간 재표본화를 빼면 FID는 나빠졌고 표의 출현율은 소폭 올랐다. 객체 언급 확률 비만 쓰거나 검출기 출력을 판별기 특징으로 쓰면, 각 원래 방식보다 출현율이 높아지고 FID도 높아졌다. 이 실험에서는 가중치가 객체 신호에 더 집중할 때 출현율 개선과 FID 악화가 함께 나타났다.

## FFHQ·ImageNet-64에서 NFE와 판별기 계산 비용

FFHQ 비조건부 생성에서는 조건을 비우고, ImageNet-64 클래스 조건부 생성에서는 클래스 레이블을 조건으로 쓴다. 두 설정에는 객체 언급을 추출할 캡션이 없으므로 저자들은 판별기 기반 입자 필터링을 적용하고 생성 이미지 50,000장으로 FID를 계산했다. 기반 모델은 Karras 등의 사전학습 확산 모델이고 판별기는 Kim 등의 절차에 따라 학습했다.

비교 대상은 기본 Restart, 판별기로 스코어를 보정하는 D-GUIDANCE, 최종 이미지의 밀도비로 후보를 고르는 D-SELECT다. PF와 D-SELECT는 이미지당 NFE를 고정하고 후보 수를 $K=2,4,6$으로 바꿨다. 기본 Restart와 D-GUIDANCE는 디노이징 스텝을 늘려 총 NFE를 맞췄다. 원문 그림 6은 세 번 실행한 FID의 평균을 그리고, 오차 막대로 표준편차를 나타낸다. 낮은 총 NFE에서는 D-GUIDANCE의 FID도 경쟁력이 있었고, 높은 총 NFE에서는 PF가 두 데이터셋에서 가장 낮은 FID를 얻었다. 저자들은 후보 4개를 165 NFE로 생성한 별도 Restart 설정에서 ImageNet-64 FID 1.02를 보고한다.

NFE는 디노이징 U-Net의 평가 횟수다. D-GUIDANCE는 디노이징 단계마다 판별기를 평가해 스코어 보정에 필요한 기울기를 구한다. PF는 재표본화하는 일부 단계에서 판별기의 순전파만 수행한다. 이 실험에서 PF의 NFE당 계산 비용은 D-GUIDANCE 대비 0.66배였다. 저자들은 이 차이를 반영한 비교에서 평가한 비용 범위 전체에 걸쳐 PF의 FID가 더 낮았다고 보고한다.
