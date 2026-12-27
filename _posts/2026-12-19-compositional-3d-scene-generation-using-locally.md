---
title: "Compositional 3D Scene Generation using Locally Conditioned Diffusion"
seo_title: "국소 조건 확산 논문 리뷰: 박스와 텍스트로 3D 장면 구도 잡기"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/compositional-3d-scene-generation-using-locally/
categories:
  - AI
  - Paper Review
tags: [paper-review, text-to-3d, score-distillation, diffusion, compositional-generation]
description: "박스 렌더를 분할 마스크로 삼아 영역마다 다른 프롬프트의 분류기 없는 가이던스를 적용하는 국소 조건 확산을 SDS에 결합해, 3D 바운딩 박스와 텍스트 프롬프트로 장면 구도를 제어하는 방법을 정리한다."
related: [dreamfusion-text-to-3d-using-2d-diffusion, compositional-visual-generation-with-composable, multidiffusion]
paper:
  authors: "Ryan Po, Gordon Wetzstein"
  venue: "3DV 2024"
  institutions: ["Stanford University"]
  notable_authors: ["Gordon Wetzstein"]
  url: "https://doi.org/10.1109/3DV62453.2024.00026"
---

SDS(score distillation sampling) 기반 text-to-3D는 사전학습된 2D 확산(diffusion) 모델에 프롬프트 하나를 전역 조건으로 걸고, 미분 가능한 3D 표현을 여러 시점에서 렌더한 뷰가 그 조건을 따르도록 최적화한다. 이 방식은 단일 객체는 잘 만들지만 여러 요소가 놓인 장면은 만들기 어렵고, 요소의 위치와 크기를 지정할 입력도 없다.

Po와 Wetzstein은 분할 마스크(segmentation mask)의 영역마다 다른 텍스트 프롬프트로 노이즈 예측을 고르는 국소 조건 확산(locally conditioned diffusion)을 제안하고, 이를 SDS 파이프라인에 적용해 3D 바운딩 박스(bounding box)와 박스별 프롬프트로 장면을 생성한다. 3D에서는 박스를 현재 카메라 시점으로 렌더한 결과가 분할 마스크 역할을 한다. 사전학습된 텍스트 조건 2D 확산 모델은 다시 학습하지 않고 그대로 쓰며, SDS 쪽에서 바뀌는 것은 노이즈 추정 방식과 카메라 포즈 샘플링이다. 저자들은 SDS 파이프라인을 직접 수정하는 방식이므로 바탕이 되는 SDS 기법과 무관하게 쓸 수 있다고 주장하고, 그 근거로 SJC와 Magic3D 위에서 만든 결과를 제시한다.

![사용자 정의 바운딩 박스·프롬프트와 SJC, Magic3D 기반 생성 결과](/assets/img/posts/compositional-3d-scene-generation-using-locally/figure1.jpg){: w="700" }
_그림 1. 입력 박스와 프롬프트(왼쪽), 같은 방법을 SJC(가운데)와 Magic3D(오른쪽) 파이프라인에 적용한 결과. 원문 Fig. 1_

## 단일 프롬프트 SDS와 박스 조건 2D 모델 사이의 빈자리

논문은 다음 네 갈래의 선행 접근에서 출발한다.

| 접근 | 조건을 거는 방식 | 논문이 지적한 한계 |
|---|---|---|
| 3D-aware GAN | 객체 범주별로 학습한 생성기 | 범주에 묶여 결과의 다양성이 작고, 장면 단위 text-to-3D가 어렵다 |
| SDS 기반 text-to-3D (DreamFusion, SJC, Magic3D) | 렌더한 뷰 전체에 프롬프트 하나를 전역 조건으로 적용 | 결과가 객체 중심이고, 여러 요소가 있는 장면을 만들기 어려우며, 배치를 지정할 수 없다 |
| 바운딩 박스 조건 2D 확산 | 의미 박스를 조건으로 받도록 학습 | 주석 데이터(예: COCO-Stuff)로 학습해야 하고, 그 데이터 규모가 작아 모델의 다양성이 제한된다 |
| Composable-Diffusion | 프롬프트별 디노이저 출력을 분류기 없는 가이던스와 비슷한 방식으로 합성 | 합성을 이미지 전체에 적용하므로 개념별 위치와 크기를 정할 수 없다 |

SDS 계열의 세 방법은 서로 다른 2D 사전(prior)을 쓴다. [DreamFusion](/posts/dreamfusion-text-to-3d-using-2d-diffusion/)은 Imagen을, SJC(Score Jacobian Chaining)는 StableDiffusion을, Magic3D는 eDiff-I와 StableDiffusion을 쓴다. 이 계열은 미분 가능한 3D 표현의 렌더 뷰를 디노이즈하는 과정으로 3D를 합성하며, DreamFusion의 저자들이 이 과정에 SDS라는 이름을 붙였다. SDS의 직관은 모든 렌더 뷰가 텍스트 조건 2D 확산 모델이 만든 이미지처럼 보이도록 미는 것이다. 논문은 이 방법들이 특정 구도의 장면을 만들지 못하는 이유를, 사용자 입력이 프롬프트 하나로 제한되어 배치를 제어할 수 없다는 데서 찾는다.

2D 쪽의 두 접근은 각자 한쪽이 비어 있다. 박스 조건 모델은 위치를 입력으로 받지만 주석 데이터로 학습해야 하고, [Composable-Diffusion](/posts/compositional-visual-generation-with-composable/)은 여러 프롬프트를 합성하지만 각 개념이 놓일 위치를 정하지 못한다. 이 논문은 사전학습된 텍스트 조건 모델을 그대로 두고, 노이즈 예측을 합치는 단계에만 위치 정보를 넣는다. 저자들은 이 설계로 사용자 프롬프트의 복잡도를 제한하지 않으면서 구도를 제어할 수 있다고 설명한다.

## 분류기 없는 가이던스를 마스크 영역별로 고르는 식 (6)

시간 단계 $t$의 노이즈 이미지를 $x_t$라 하자. 노이즈 예측기 $\epsilon_\phi$는 $t$를 $\{1,\dots,T\}$에서 균등하게 뽑고, $x_t$에 섞인 노이즈 $\epsilon$을 맞히도록 DDPM의 단순화된 목적함수로 학습된다.

$$
\mathcal{L}_{\mathrm{DDPM}} = \mathbb{E}_{t,x,\epsilon}\Big[\big\|\epsilon - \epsilon_\phi(x_t, t)\big\|^2\Big] \tag{2}
$$

텍스트 조건 모델 $\epsilon_\phi(x_t, t, y)$도 같은 방식으로 학습하되, 학습 중에 조건 $y$를 무작위로 빼므로 같은 네트워크가 무조건 예측 $\epsilon_\phi(x_t, t, \emptyset)$도 낼 수 있다. 추론 시에는 분류기 없는 가이던스(classifier-free guidance, CFG)로 두 예측을 섞는다.

$$
\hat{\epsilon}_\phi(x_t, t, y) = \epsilon_\phi(x_t, t, \emptyset) + s\Big(\epsilon_\phi(x_t, t, y) - \epsilon_\phi(x_t, t, \emptyset)\Big) \tag{4}
$$

괄호 안의 차는 조건이 노이즈 예측에 더하는 방향이고, 사용자 상수 $s$는 그 방향으로 얼마나 나아갈지를 정한다. $s = 1$이면 식 (4)는 조건부 예측 $\epsilon_\phi(x_t,t,y)$ 자체가 되고, $s > 1$이면 무조건 예측에서 조건 방향으로 더 멀리 외삽한다.

국소 조건 확산은 프롬프트 $P$개 $\{y_1, \dots, y_P\}$와 의미 분할 마스크 $m$을 받는다. $m$의 각 픽셀 $m[j]$는 1부터 $P$ 사이의 정수 레이블을 하나 가진다. 먼저 프롬프트마다 식 (5)로 CFG 예측을 만들고, 레이블이 $i$인 픽셀에서는 $i$번째 예측만 남긴다.

$$
\hat{\epsilon}_\phi(x_t, t, y_i) = \epsilon_\phi(x_t, t, \emptyset) + s\Big(\epsilon_\phi(x_t, t, y_i) - \epsilon_\phi(x_t, t, \emptyset)\Big) \tag{5}
$$

$$
\hat{\epsilon}_\phi(x_t, t, y_{1:P}, m) = \sum_{i=1}^{P} \mathbb{1}_i(m) \odot \hat{\epsilon}_\phi(x_t, t, y_i) \tag{6}
$$

$$
\mathbb{1}_i(m)[j] = \begin{cases} 1, & \text{if } m[j] = i \\ 0, & \text{otherwise} \end{cases} \tag{7}
$$

$\mathbb{1}_i(m)$은 $m$과 같은 차원의 0/1 지시 이미지(indicator image)이고, $\odot$는 원소별 곱이다. 위치 정보는 이 지시 이미지에만 들어 있다. 각 프롬프트의 예측은 이미지 전체 $x_t$를 입력으로 계산하며, 마스크는 출력에만 적용된다.

식 (5)를 식 (6)에 대입하면 구조가 더 분명해진다. 모든 픽셀이 정확히 하나의 레이블을 가지므로, 모든 픽셀에서 $\sum_{i} \mathbb{1}_i(m) = 1$이다. 따라서

$$
\hat{\epsilon}_\phi(x_t,t,y_{1:P},m) = \epsilon_\phi(x_t,t,\emptyset) + \sum_{i=1}^{P}\mathbb{1}_i(m)\odot s\Big(\epsilon_\phi(x_t,t,y_i)-\epsilon_\phi(x_t,t,\emptyset)\Big)
$$

가 된다. 무조건 예측은 이미지 전체가 공유하고, 영역마다 달라지는 것은 가이던스 방향뿐이다. 지시 이미지를 빼고 프롬프트별 가이던스를 이미지 전체에 더하면 어떤 개념이 어디에 놓일지 정할 수 없는데, 논문이 Composable-Diffusion에 대해 지적한 한계가 이것이다.

알고리즘 1은 이 과정을 샘플링 루프로 적는다. $x_T \sim \mathcal{N}(0, I)$에서 시작해 $t = T, \dots, 1$마다 다음을 계산한다.

- 프롬프트별 예측 $\epsilon_i \leftarrow \hat{\epsilon}_\phi(x_t,t,y_i)$
- 무조건 예측 $\epsilon \leftarrow \hat{\epsilon}_\phi(x_t,t,\emptyset)$
- 이를 합친 $\epsilon_{\mathrm{sem}} \leftarrow \sum_i \mathbb{1}_i(m)\odot s(\epsilon_i - \epsilon)$을 $\mathrm{Update}(x_t, \epsilon_{\mathrm{sem}})$에 넘긴다.

이 표기를 그대로 구현하면 식 (6)과 어긋나는 부분이 생긴다.

- 무조건 예측 $\hat{\epsilon}_\phi(x_t,t,\emptyset)$는 식 (4)에 $y=\emptyset$을 넣은 것이므로 $\epsilon_\phi(x_t,t,\emptyset)$와 같다.
- $\epsilon_i$는 식 (5)의 가이던스 적용 결과로 정의되어 있다. 따라서 합치는 줄을 그대로 옮기면 $s^2\big(\epsilon_\phi(x_t,t,y_i) - \epsilon_\phi(x_t,t,\emptyset)\big)$처럼 $s$가 두 번 곱해지고, 위 정리식의 무조건 예측 항도 빠진다.
- $\epsilon_i$를 가이던스 이전의 조건부 예측 $\epsilon_\phi(x_t,t,y_i)$로 읽으면 $\epsilon_{\mathrm{sem}}$은 정리식의 둘째 항과 같아지고, 무조건 예측을 더하는 일은 $\mathrm{Update}$가 맡아야 한다.

알고리즘은 $\mathrm{Update}$의 내용을 적지 않으므로, 식 (6)으로 노이즈 추정을 완성한 뒤 갱신에 넘기는 쪽이 원문 수식과 어긋나지 않는다.

마스크 밖에서 버려지는 예측이 많지만, 호출하는 네트워크는 $\epsilon_\phi$ 하나다. 조건만 다른 호출을 한 배치로 묶을 수 있다는 점이 비용 측면에서 이 설계의 이점이다.

2D 실험은 GLIDE와 StableDiffusion의 저자들이 공개한 사전학습 모델에 이 방법을 그대로 적용한다. NVIDIA A100 한 장에서 이미지 한 장을 만드는 데 10~15초가 걸리며, 정확한 시간은 의미 영역의 수에 따라 달라진다. 논문은 프롬프트별 호출을 한 배치로 처리하므로 샘플링 시간이 영역 수에 대해 선형보다 느리게(아선형으로) 늘어난다고 설명한다. 이 방법은 마스크 경계를 정확히 따르는 것을 목표로 하지 않고, 영역 사이가 이음매 없이 이어지는 결과를 목표로 한다. 저자들은 두 text-to-image 확산 모델 GLIDE와 StableDiffusion에서 모두 동작한다는 점을 들어 이 방법이 네트워크 구조에 무관하다고 주장한다.

![GLIDE와 StableDiffusion으로 만든 2D 국소 조건 확산 결과](/assets/img/posts/compositional-3d-scene-generation-using-locally/figure4.jpg){: w="700" }
_그림 2. 거친 분할 마스크를 입력으로 한 2D 결과. 첫 행은 GLIDE, 둘째·셋째 행은 StableDiffusion으로 생성했다. 원문 Fig. 4_

## 바운딩 박스 렌더를 분할 마스크로 쓰는 SDS 그래디언트

SDS에서 $\theta$는 3D 장면 표현의 파라미터다. 이 논문은 SJC를 바탕으로 하므로 장면 표현으로 Voxel NeRF를, 렌더러로 볼륨 렌더러를 쓴다. 원문은 렌더 이미지와 노이즈를 섞은 입력을 기호로 엄밀히 구분하지 않으므로, 이 글에서는 SDS의 통상 표기를 따라 샘플한 카메라 포즈에서 미분 가능하게 렌더한 이미지를 $x = g(\theta)$, 여기에 시간 $t$의 노이즈 $\epsilon$을 섞은 입력을 $x_t$로 쓴다. 고정된 확산 사전은 다음 그래디언트로 $\theta$의 갱신 방향을 준다.

$$
\nabla_\theta \mathcal{L}_{\mathrm{SDS}}(\phi, g(\theta)) = \mathbb{E}_{t,\epsilon}\left[w(t)\big(\hat{\epsilon}(x_t, y, t) - \epsilon\big)\frac{\partial x}{\partial \theta}\right] \tag{8}
$$

식의 각 항은 다음과 같다.

- 잔차 $\hat{\epsilon} - \epsilon$은 사전이 예측한 노이즈와 실제로 섞은 노이즈의 차이다. 논문은 이 갱신이 렌더 이미지를 데이터 분포의 고밀도 영역 쪽으로 민다고 설명한다.
- $\partial x / \partial \theta$는 렌더러를 거쳐 이 잔차를 장면 파라미터로 보내는 야코비안이다.
- $w(t)$는 시간 단계별 가중치이며, 논문은 구체적 형태를 정하지 않는다.

식 (8)에는 $\hat{\epsilon}$을 $x$로 미분한 항이 없으므로 확산 모델은 역전파 대상이 아니다. 잔차를 렌더 이미지에 대한 그래디언트로 넣고 렌더러만 거쳐 역전파하면 식 (8)의 형태가 된다. 이 과정을 무작위로 샘플한 카메라 포즈마다 반복한다.

국소 조건 버전은 같은 카메라 포즈로 사용자 박스도 렌더한다. 이렇게 얻은 박스 렌더 $m$은 각 픽셀에 사용자 프롬프트 하나에 대응하는 정수를 담은 분할 마스크다. 그 포즈에서 박스가 보이는 프롬프트에 대해서만 노이즈 예측을 만들고, 이를 마스크에 따라 선택적으로 적용한 뒤 평소처럼 3D 장면으로 역전파한다. 논문은 이것이 식 (6)의 노이즈 추정기를 SDS 갱신에 넣은 것과 같다고 정리한다.

$$
\nabla_\theta \mathcal{L}_{\mathrm{SDS}}(\phi, g(\theta), m) = \mathbb{E}_{t,\epsilon}\left[w(t)\big(\hat{\epsilon}_\phi(x_t, t, y_{1:P}, m) - \epsilon\big)\frac{\partial x}{\partial \theta}\right] \tag{9}
$$

앞 절과 같이 $\sum_i \mathbb{1}_i(m) = 1$을 쓰면 식 (9)의 잔차는

$$
\hat{\epsilon}_\phi(x_t,t,y_{1:P},m)-\epsilon = \sum_{i=1}^{P}\mathbb{1}_i(m)\odot\big(\hat{\epsilon}_\phi(x_t,t,y_i)-\epsilon\big)
$$

로 나뉜다. 즉 레이블이 $i$인 픽셀이 받는 잔차는 프롬프트 $y_i$ 하나로 계산한 SDS 잔차와 같다. 마스크는 사용자 박스와 카메라 포즈로만 정해지고 $\theta$에 의존하지 않으므로, 마스크를 거쳐 흐르는 그래디언트는 없다. 반면 $\partial x/\partial\theta$는 모든 픽셀의 잔차를 장면 파라미터로 모으므로, 여러 레이블의 픽셀에 기여하는 3D 영역에는 여러 프롬프트의 신호가 함께 쌓인다고 읽을 수 있다. 저자들은 이 갱신이 모든 렌더 뷰를 프롬프트 조건 분포의 고밀도 영역에 두는 동시에 렌더된 박스 마스크와도 맞춘다고 설명한다.

SJC는 이미지 공간이 아니라 StableDiffusion의 잠재 공간에서 사전을 쓰므로, 볼륨 렌더 결과도 잠재 공간에 놓인다. 논문은 잠재 공간이 사실상 이미지 공간을 다운샘플한 것이라는 선행 연구의 관찰을 근거로, 국소 조건 확산을 잠재 공간에도 그대로 적용한다. 식 (7)에서 $\mathbb{1}_i(m)$은 $m$과 같은 차원이고 식 (6)의 원소별 곱은 노이즈 예측과 차원이 같아야 하므로, 잠재 공간에서는 마스크도 잠재 격자 위에 있어야 한다. 박스 렌더를 잠재 해상도로 만드는 구체적 방법은 설명되지 않는다.

![VoxNeRF, 박스 렌더, 고정 확산 사전으로 이루어진 파이프라인](/assets/img/posts/compositional-3d-scene-generation-using-locally/figure3.jpg){: w="700" }
_그림 3. 방법 개요. 고정된 잠재 확산 사전이 Voxel NeRF 장면을 최적화하며, 입력 프롬프트마다 노이즈 추정을 만들고 박스 렌더에서 얻은 분할 마스크에 따라 적용한다. 원문 Fig. 3_

## 높은 가이던스가 중심 밖 박스를 비우는 문제와 객체 중심 카메라 샘플링

선행 연구는 SDS가 동작하려면 높은 CFG 가중치가 필요하다고 논의해 왔다. 논문에 따르면 이미지 생성은 보통 $[2, 50]$ 범위의 가이던스 가중치를 쓰는 반면, DreamFusion은 100까지 쓴다. 높은 가이던스는 모드 추구(mode-seeking) 성질을 만들며, SDS에서는 이 성질이 바람직하다. 문제는 모드 추구 성향의 이미지 확산 사전이 객체를 화면 중앙에 두는 이미지를 만드는 경향이 있다는 점이다.

이 경향은 국소 조건과 결합할 때 충돌을 일으킨다. 확산 모델은 프롬프트가 묘사하는 객체가 중앙에 있기를 기대하는데, 마스크는 중심에서 벗어난 영역에서만 그 프롬프트의 그래디언트를 적용한다. 논문은 이 때문에 중심 밖 영역의 프롬프트가 무시될 수 있으며, 이 방법에서는 중심 밖 바운딩 박스 영역이 비어 버린다고 설명한다.

저자들은 이 효과에 객체 중심 카메라 포즈 샘플링(object-centric camera pose sampling)으로 대응한다. 기존 SDS 방법들은 항상 장면 원점을 바라보는 카메라를 샘플하지만, 이 방법은 각 객체 바운딩 박스의 중심을 바라보는 카메라를 샘플한다. 그러면 최적화 중에 모든 박스 영역이 확산 사전 입력의 중앙에 놓일 기회를 얻는다. 보충자료는 이 절차를 더 구체적으로 적는다. 학습 중 $i$번째 장면 성분을 확률 $p_i$로 뽑고, 뽑힌 경우 카메라 포즈를 해당 박스 중심을 향하도록 옮긴다. $p_i$는 하이퍼파라미터로 남겨 두었고, 저자들은 중심 밖 성분에는 더 높은 샘플링 확률이 필요한 경우가 많았다고 보고한다.

어블레이션(ablation)에서 저자들은 이 샘플링이 여러 성분을 합성하는 데 필수적이며, 원점에서 멀리 떨어진 박스일수록 더 그렇다고 결론짓는다. 근거는 원문 Fig. 8의 정성 비교다. "a small castle"/"a field of red flowers"와 "a lighthouse"/"a beach" 두 장면에서 객체 중심 샘플링을 끄면, 성은 작고 불완전하게 생성되고 등대는 거의 보이지 않는다.

## 국소 조건 SDS 한 반복의 계산 순서

식 (6), (9)와 카메라 샘플링, 시점 의존 프롬프트를 한 반복으로 묶으면 다음과 같다. 함수 이름은 설명용이며 특정 라이브러리의 호출을 뜻하지 않는다.

```python
def local_sds_step(theta, boxes, prompts, p, s):
    # 1) 카메라: 확률 p[i]로 i번째 박스 중심을 바라보고, 뽑히지 않으면 원점을 바라본다
    target = sample_target(boxes, p)
    cam = sample_camera(look_at=target)

    # 2) 같은 포즈에서 장면과 박스를 각각 렌더
    x = render_scene(theta, cam)          # SJC에서는 잠재 공간의 렌더
    m = render_box_labels(boxes, cam)     # 마스크는 x와 같은 격자, theta와 무관
    visible = unique_labels(m)            # 이 포즈에서 보이는 박스의 프롬프트만 평가

    # 3) 시간 t를 뽑아 노이즈를 섞는다 (순방향 과정)
    t = sample_t()
    eps = gaussian_like(x)
    x_t = add_noise(x, eps, t)

    # 4) 무조건 예측과 보이는 프롬프트들의 조건부 예측을 한 배치로 계산
    conds = [NULL] + [view_prefix(prompts[i], cam) for i in visible]
    preds = eps_model(x_t, t, conds)      # 확산 모델은 고정, 미분하지 않는다
    e_null, e_cond = preds[0], preds[1:]

    # 5) 식 (5)·(6): 공유하는 무조건 예측 + 영역별 가이던스 방향
    e_hat = e_null
    for k, i in enumerate(visible):
        e_hat = e_hat + indicator(m, i) * s * (e_cond[k] - e_null)

    # 6) 식 (9): 잔차를 렌더 이미지의 그래디언트로 넣어 theta까지 역전파
    grad_x = w(t) * (e_hat - eps)
    backprop(x, grad_x)
```

5단계는 알고리즘 1의 표기가 아니라 식 (6)을 따른다. 다음 두 부분은 논문 서술만으로 정해지지 않아 구현에서 판단해야 한다.

- 1단계는 어떤 성분도 뽑히지 않으면 원점을 바라보게 두었다. "성분이 뽑히면 해당 박스 중심을 향하도록 포즈를 옮긴다"는 보충자료 서술과, 원점을 향하는 SJC의 기본 카메라 샘플링을 합쳐 읽은 해석이다.
- 5단계의 정리식은 마스크의 모든 픽셀이 정확히 하나의 레이블을 가진다는 전제에서 식 (6)과 같다. 2D에서는 $m[j] \in [1, P]$라는 정의에 이 전제가 포함되어 있고, 3D에서도 논문은 박스 렌더의 각 픽셀이 프롬프트 하나에 대응하는 정수를 담는다고 쓴다. 그러나 어떤 박스에도 닿지 않는 픽셀이나 박스가 겹친 픽셀의 레이블을 정하는 규칙은 설명되지 않는다.

시점 의존 프롬프트(view-dependent prompting)는 다른 SDS 기반 방법을 따른다. 현재 카메라의 방위각과 고도에 따라 "overhead view of", "front view of", "backside view of", "side view of" 같은 접두어를 입력 프롬프트 앞에 붙이며, 선행 연구에 따르면 이는 한 객체에 얼굴이 여러 개 생기는 Janus 문제를 완화한다. 방위각·고도의 경계값은 제시되지 않는다. 저자들은 여기에 "a zoomed out photo of" 접두어와 "highly detailed" 접미어를 더하면 결과가 나아질 때가 있었다고 적는다. SJC가 장면 품질을 높이려고 쓰는 비어 있음 손실(emptiness loss) 스케줄러도 그대로 사용하며, 세부 형태는 SJC를 따른다.

별도 언급이 없는 결과는 이 반복을 10000회, 학습률 0.05로 NVIDIA RTX A6000 한 장에서 돌린 것이다. 장면 표현인 Voxel NeRF의 해상도는 $100^3$이고, 이 설정에서 GPU 메모리를 약 10GB 쓴다. threestudio 구현은 박스-프롬프트 쌍과 함께, 프롬프트별 가이던스 스케일과 프롬프트별 객체 중심 카메라 샘플링 설정을 선택 인자로 받는다. Magic3D 결과(그림 1)는 threestudio 기반 Magic3D 구현에 이 방법을 적용해 얻었다. 실험에 쓴 $s$와 $p_i$의 값은 보고되지 않았다.

## SJC 변형 네 가지와의 비교와 CLIP R-Precision

3D 비교의 기준선은 모두 SJC 변형이다.

- (i) 장면 전체를 프롬프트 하나로 생성한 SJC
- (ii) 성분마다 따로 생성한 SJC
- (iii) 개별 SJC 결과를 손으로 배치한 수동 합성
- (iv) Composable-Diffusion을 SJC에 결합한 구현

기준선 비교 실험은 장면 성분 두 개를 합성한다. 한쪽은 개별 객체를 묘사하는 객체 중심 프롬프트이고, 다른 쪽은 배경이나 환경을 묘사하는 장면 중심 프롬프트다. 단일 프롬프트 기준선의 프롬프트는 두 프롬프트를 "in the middle of"로 이어 만든다(예: "a lighthouse in the middle of a beach").

![SJC 변형 기준선과 제안 방법의 비교](/assets/img/posts/compositional-3d-scene-generation-using-locally/figure5.jpg){: w="700" }
_그림 4. 왼쪽부터 단일 프롬프트 SJC, 성분별 개별 SJC(두 칸), 수동 합성, Composable-Diffusion + SJC, 박스·프롬프트를 쓴 제안 방법. 행마다 오른쪽에 적힌 프롬프트 쌍을 쓴다. 원문 Fig. 5_

정성 비교에서 저자들은 다음을 관찰했다.

- 여러 성분을 한 프롬프트로 묶으면 SJC는 일부 성분을 담지 못한다.
- SJC는 객체 중심 프롬프트에서는 좋은 3D 결과를 낸다. 그러나 "a desert"나 "a beach" 같은 장면 중심 프롬프트에서는 여러 각도에서 렌더하면 프롬프트처럼 보이는 빽빽한 볼륨을 만들 뿐, 합리적인 기하를 복원하지 못한다.
- 제안 방법은 성분마다 박스를 정의하므로 장면 기하에 거친 가이드를 준다. 논문은 이 덕분에 떠다니는 아티팩트(floater)가 줄어든다고 설명한다.
- 박스 크기와 위치를 바꾸면 같은 프롬프트로도 구도가 다른 장면이 생성된다(그림 5).

![박스 크기·위치에 따른 구도 변화](/assets/img/posts/compositional-3d-scene-generation-using-locally/figure6.jpg){: w="700" }
_그림 5. 같은 프롬프트 쌍에서 박스만 바꾼 결과. 왼쪽 세 열은 벚나무 박스의 크기를, 오른쪽 세 열은 등대 박스의 위치를 바꿨다. 원문 Fig. 6_

수동 합성에 대해 저자들은 따로 만든 성분을 이음매 없이 섞는 데 상당한 노력이 든다는 점을 든다. 그림 6에서 벚나무와 보라색 반사 호수는 서로 다른 박스 영역에 속하지만, 수면에 나무의 반사가 생성된다. 저자들은 성분을 따로 생성한 뒤 수동으로 합치면 이런 효과가 생기지 않는다고 주장한다.

![벚나무와 반사 호수 사이의 전이](/assets/img/posts/compositional-3d-scene-generation-using-locally/figure7.jpg){: w="500" }
_그림 6. "a cherry blossom tree"와 "a reflective purple lake"는 서로 다른 박스에 속하지만, 수면에 벚나무의 반사가 생성된다. 붉은 점선 부분을 아래에 확대했다. 원문 Fig. 7_

Composable-Diffusion + SJC는 저자들이 직접 구현한 기준선이다. SJC의 디노이징 단계를 Composable-Diffusion으로 합성한 디노이징 단계로 바꾼 형태이며, 그림 4의 장면에서는 일관된 장면으로 수렴하지 않았다. 보충자료는 이 구현이 다른 프롬프트에서는 동작함을 보이려고 추가 결과("Obama statue | Trump statue", "A green avocado | A chair")를 싣는다. 저자들은 이 구현이 객체 중심 프롬프트끼리 합성할 때 가장 잘 동작했고, 장면 전체를 묘사하는 프롬프트에서는 수렴하지 못했다고 보고한다. 따라서 이 기준선의 실패는 장면 중심 프롬프트가 섞인 실험 설정과 저자들의 구현 조건에서 관찰된 결과로 보아야 한다.

정량 평가 지표는 CLIP R-Precision이다. 이 지표는 CLIP 유사도를 써서, 이미지가 방해 캡션들 사이에서 올바른 캡션을 찾아내는 정확도를 잰다. 캡션 후보는 DreamFusion 갤러리에서 무작위로 고른 프롬프트 267개에, 장면마다 합성 프롬프트와 합성에 쓴 개별 프롬프트 두 개를 더해 구성한다. 표의 값은 그림 4의 합성 장면 4개를 렌더한 뷰에 대한 평균이다.

| 방법 | B/32 | B/16 | L/14 |
|---|---:|---:|---:|
| Single Prompt (SJC) | 27.8 | 31.5 | 28.5 |
| Manual Composition (SJC) | 10.6 | 33.1 | 10.1 |
| Composed (Ours) | 38.6 | 54.3 | 29.8 |

_원문 Table 1. CLIP R-Precision, 높을수록 좋음. 열은 원문 표의 CLIP 평가 설정이다._

제안 방법은 세 열 모두에서 가장 높지만, 차이의 크기는 평가 설정에 따라 다르다. B/16에서는 단일 프롬프트 SJC가 31.5, 제안 방법이 54.3으로 차이가 크고, L/14에서는 28.5와 29.8로 거의 붙어 있다. 기준선 사이의 순위도 설정에 따라 바뀐다. 수동 합성은 B/16에서 33.1로 단일 프롬프트의 31.5보다 높지만, B/32와 L/14에서는 10.6과 10.1로 가장 낮다.

논문은 이 표를 단일 프롬프트 SJC와의 비교로 설명하며, Composable-Diffusion 기준선은 표에 들어 있지 않다. 평균을 낸 장면이 4개뿐이라는 점까지 고려하면, 이 표는 정성 비교를 보조하는 근거로 읽는 것이 적절하다. 장면마다 추가한 세 프롬프트 중 어느 것을 정답 캡션으로 셌는지, 장면당 몇 개의 뷰를 렌더했는지도 설명되지 않는다.

## 프롬프트 수에 따른 생성 시간: 배치 호출의 효과

프롬프트가 늘면 생성 시간도 늘지만, 늘어나는 방식은 두 방법이 다르다. SJC로 성분을 하나씩 생성하면 시간이 프롬프트 수에 비례해 늘어난다. 제안 방법은 서로 다른 프롬프트로 조건을 건 같은 확산 사전 호출을 한 배치로 묶는다. 아래 표는 3000 디노이징 반복 기준의 생성 시간이다.

| 방법 | 프롬프트 1개 | 2개 | 3개 |
|---|---:|---:|---:|
| Individual (SJC) | 8분 | 16분 | 24분 |
| Composed (Ours) | 8분 | 12분 | 15분 |

_원문 Table 2. 개별 프롬프트로 SJC를 돌린 시간과 제안 방법으로 여러 프롬프트를 합성한 시간._

개별 생성은 8분, 16분, 24분으로 프롬프트 수에 비례하고, 합성은 8분, 12분, 15분으로 증가 폭이 점점 줄어든다. 논문은 이 차이를 프롬프트별 호출을 한 배치로 묶을 수 있다는 점으로 설명하며, 2D에서 샘플링 시간이 영역 수에 대해 선형보다 느리게 늘어난 것과 같은 이유다. 배치로 묶어도 매 반복의 배치 크기는 보이는 프롬프트 수만큼 커지므로 합성 쪽 시간도 프롬프트 수와 함께 계속 늘어난다. 개별 생성 행은 성분별 생성 시간만 담고 있어, 결과를 수동으로 배치하는 작업 시간은 이 비교에 들어 있지 않다.

## 다른 영역의 프롬프트를 빼는 개념 부정(식 11)

보충자료는 Composable-Diffusion처럼 국소 조건 확산에서도 개념 부정(concept negation)이 가능함을 보인다. 식 (10)은 식 (4)의 CFG와 같다. 부정할 개념 $y_n$이 주어지면, 가이던스 방향의 기준점을 무조건 예측에서 $y_n$의 조건부 예측으로 바꾼다.

$$
\hat{\epsilon}_{\phi}(x_t, t, y, y_n) = \epsilon_{\phi}(x_t, t, \emptyset) + s\Big(\epsilon_{\phi}(x_t, t, y) - \epsilon_{\phi}(x_t, t, y_n)\Big) \tag{11}
$$

기저 예측은 여전히 무조건 예측이지만, 가이던스는 "조건 없음에서 $y$ 쪽"이 아니라 "$y_n$에서 $y$ 쪽"을 향한다. 국소 조건 확산에서는 각 의미 영역에 평소처럼 식 (6)을 적용하되, 영역별 예측을 식 (11)로 계산한다. 이때 부정 개념으로는 의미 지도의 다른 프롬프트를 쓴다. 논문의 예시는 프롬프트가 두 개인 경우이며, 세 개 이상일 때 부정 개념을 고르는 방법은 설명되지 않는다.

![개념 부정 유무에 따른 2D 결과](/assets/img/posts/compositional-3d-scene-generation-using-locally/figure10.jpg){: w="700" }
_그림 7. "yellow flower field"와 "blue flower field" 마스크에 대해 개념 부정 없이(위), 개념 부정을 써서(아래) 생성한 2D 결과. 개념 부정을 쓰면 입력 분할 마스크를 더 가깝게 따른다. 원문 Fig. 10_

저자들은 2D에서 개념 부정이 입력 의미 지도를 더 잘 따르는 데 도움이 될 수 있었지만, 3D 설정에서는 눈에 띄는 차이가 없었다고 보고한다. 본문과 보충자료의 3D 결과는 모두 개념 부정 없이 생성했다.

## 수천 번의 SDS 반복과 높은 가이던스 의존

저자들이 밝힌 한계는 바탕이 되는 SDS 자체에서 나온다. 이미지 확산 모델의 샘플링은 이제 수십 스텝으로도 좋은 결과를 내지만, SDS는 3D 장면 하나를 학습하는 데 여전히 수천 번의 반복이 필요하다. SDS 기반 방법은 이례적으로 높은 가이던스 스케일에도 의존한다. 높은 가이던스는 모드 추구를 돕지만 결과의 다양성을 낮춘다. 객체 중심 카메라 샘플링이 해결하는 문제 역시 이 높은 가이던스에서 생긴 것이다.

동시기 연구인 [MultiDiffusion](/posts/multidiffusion/)과 Mixture of Diffusers도 거친 분할 마스크로 text-to-image 확산을 제어한다. 저자들은 이 방법들이 한 이미지를 만들기 전에 여러 이미지 패치에 확산 사전을 돌려야 해서 디노이징 한 스텝의 시간이 크게 늘어난다고 지적한다. 이론적으로는 제안 방법과 결합할 수 있지만, 그러면 장면 하나를 생성하는 시간도 크게 늘어난다. 제안 방법은 프롬프트별 예측을 이미지 전체에 대해 계산하고 대부분을 버리지만, 그 계산을 한 배치 호출로 끝낸다. 두 접근은 스텝당 계산량과 제어 방식 사이에서 서로 다른 선택을 한 것으로 볼 수 있다.

저자들은 윤리적 고려도 함께 밝힌다. 생성 모델이 허위 정보 유포에 쓰일 수 있고, StableDiffusion을 이미지 사전으로 쓰므로 2D 확산 모델의 편향과 한계를 물려받을 수 있다는 점이다.

저자들이 한계로 꼽지는 않았지만, 실험 설정으로 보면 근거의 범위도 제한적이다. 기준선 비교는 객체 중심 프롬프트 하나와 장면 중심 프롬프트 하나를 합성하는 설정이고, 정량 평가는 그중 4개 장면에 대한 R-Precision이다. 다른 SDS 방법으로의 이식은 Magic3D 정성 결과(그림 1)로만 제시되었고, threestudio의 다른 방법에 대해서는 모듈식 구조라 이론상 함께 쓸 수 있다고 서술하는 데 그친다. $s$와 $p_i$의 실험값이 보고되지 않았고 구현은 채택 이후 공개하겠다고만 밝혀 두었으므로, 보고된 결과를 재현하려면 이 값들을 직접 탐색해야 할 것으로 보인다.
