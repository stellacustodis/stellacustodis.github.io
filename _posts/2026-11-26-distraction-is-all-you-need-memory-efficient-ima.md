---
title: "Distraction is All You Need: Memory-Efficient Image Immunization against Diffusion-Based Image Editing"
seo_title: "이미지 면역화 논문 리뷰: 확산 모델의 무단 편집 막기"
date: 2026-11-26 00:00:00 +0900
permalink: /posts/distraction-is-all-you-need-memory-efficient-ima/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, image-immunization, cross-attention, adversarial-perturbations]
description: "확산 모델의 교차 어텐션을 약화하는 입력 교란으로 특정 대상의 무단 편집을 방해하는 방법을 살펴본다. 시점별 기울기 갱신이 GPU 메모리 사용량에 미치는 영향과 편집 실험의 조건을 함께 다룬다."
related: [diffusion-model-based-image-editing-a-survey, image-inversion-a-survey-from-gans-to-diffusion]
paper:
  authors: "Ling Lo, Cheng Yu Yeo, Hong-Han Shuai, Wen-Huang Cheng"
  venue: "CVPR 2024"
  presentation: "Highlight"
  institutions: ["National Yang Ming Chiao Tung University", "National Taiwan University"]
---

## 확산 편집에서 단어와 이미지 위치를 잇는 교차 어텐션

텍스트로 이미지를 편집하는 확산 모델은 프롬프트의 단어를 이미지 속 위치와 연결한다. 이 논문은 그 연결을 흐트러뜨리는 작은 교란을 원본에 더해, 특정 대상을 바꾸거나 그 대상을 남긴 채 다른 영역을 바꾸는 편집을 방해한다. 저자들은 이 이미지 면역화(image immunization) 방법을 의미적 공격(semantic attack)이라 부른다. 최종 생성물까지 역전파할 때 드는 메모리를 줄이기 위해 중간 어텐션 맵에 손실을 둔다.

[GAN](/posts/generative-adversarial-nets/) 기반 편집을 대상으로 한 이미지 면역화 연구는 이미지 변환을 무력화하거나 편집 결과를 미리 정한 표적으로 유도했다. 확산 모델을 대상으로 한 PhotoGuard는 두 가지 접근을 제안했다. 인코더 공격(encoder attack)은 변분 오토인코더(variational autoencoder, [VAE](/posts/auto-encoding-variational-bayes/))의 인코더를 겨냥한다. 확산 공격(diffusion attack)은 최종 편집 결과가 표적 이미지에 가까워지도록 전체 확산 과정에 역전파한다. 여러 디노이징 시점의 계산이 한 경로에 연결되므로 GPU 메모리 부담이 크다.

잠재 확산 모델에서 VAE 인코더는 이미지 $x$를 잠재 표현 $z_0$으로 바꾼다. 순방향 확산으로 노이즈 $\epsilon$을 섞은 시점 $t$의 잠재 표현을 $z_t$라 하면, 디노이징 U-Net $\epsilon_\theta$는 $z_t$, 시점 $t$, [CLIP](/posts/transferable-visual-models-from-natural-language/)으로 임베딩한 텍스트 조건 $c$를 받아 노이즈를 예측한다. 식 (1)의 학습 목적은 주입한 노이즈와 예측한 노이즈 사이의 제곱 오차 기댓값을 줄이는 것이다.

$$
\mathbb{E}_{z_0,\epsilon}\!\left[
  \left\|\epsilon-\epsilon_\theta(z_t,t,c)\right\|_2^2
\right].
\tag{1}
$$

편집할 때는 입력 이미지에 무작위 노이즈를 더하거나 [DDIM](/posts/ddim/) 역변환(inversion)으로 노이즈가 있는 상태를 만든 뒤, 텍스트 조건에 따라 디노이징한다. U-Net의 교차 어텐션(cross-attention) 맵을 보면 같은 이미지에서도 단어에 따라 강하게 반응하는 위치가 달라진다. 의미적 공격은 보호 대상에 해당하는 응답을 약화하도록 입력 이미지의 교란을 최적화한다.

![말과 해변, 고양이와 거울에 대응하는 단어별 교차 어텐션 맵](/assets/img/posts/distraction-is-all-you-need-memory-efficient-ima/figure2.jpg){: w="700" }
_그림 2. 같은 이미지에서 말과 해변, 고양이와 거울에 각각 대응하는 어텐션 맵을 비교한다._

## 여러 해상도의 어텐션으로 보호 대상 마스크를 만든다

보호 이미지 $x_{\mathrm{adv}}$는 원본 $x$에 교란 $\delta$를 더한 결과다. 교란을 눈에 띄지 않게 유지하기 위해 논문은 교란의 노름을 예산 $\kappa$보다 작게 제한한다. 가능한 노름으로는 $\ell_1$, $\ell_2$, $\ell_\infty$를 든다.

$$
x_{\mathrm{adv}}=x+\delta,\qquad \text{s.t.}\quad \lVert\delta\rVert<\kappa,
$$

보호할 내용의 텍스트 임베딩을 $c_a$라 두면, 식 (2)는 U-Net의 $l$번째 중간 블록에서 해당 내용에 대한 어텐션 맵 $A^l$을 계산한다.

$$
A^l(x_{\mathrm{adv}},c_a)
=
\operatorname{Softmax}\!\left(
  \frac{
    (W_q^l\,\epsilon_\theta^l(x_{\mathrm{adv}}))
    (W_k^l\,c_a)^\top
  }{\sqrt d}
\right).
\tag{2}
$$

$\epsilon_\theta^l(x_{\mathrm{adv}})$는 해당 블록의 시각 특징이다. $W_q^l$은 시각 특징을 쿼리(query)로, $W_k^l$은 텍스트 특징을 키(key)로 투영하며, $d$는 두 표현의 내적에 쓰이는 투영 차원이다. 시각 위치가 $P_l$개이고 텍스트 위치가 $S$개라면 위치 쌍마다 내적이 하나씩 생겨 점수 행렬의 크기는 $P_l \times S$다. 각 내적을 $\sqrt d$로 나눈 뒤 소프트맥스(softmax)를 적용해 어텐션 가중치를 얻는다.

블록마다 공간 해상도가 다르므로, 식 (3)은 각 맵을 바이큐빅 보간(bicubic interpolation)으로 초기 특징 맵 크기에 맞춘 뒤 같은 위치끼리 더한다. 여기서 $L$은 집계하는 중간 블록 수다.

$$
\operatorname{Att}(x_{\mathrm{adv}},c_a)
=
\sum_{l=1}^{L}
\operatorname{upsample}\!\left(A^l(x_{\mathrm{adv}},c_a)\right).
\tag{3}
$$

손실을 평가할 보호 대상 영역은 원본 $x$의 집계 맵에서 찾는다. 식 (4)의 지시 함수 $\mathbb I$는 응답이 임계값 $\tau$를 넘는 위치를 1로, 나머지를 0으로 두어 보호 대상 마스크 $M$을 만든다.

$$
M=\mathbb I\!\left(\operatorname{Att}(x,c_a)>\tau\right).
\tag{4}
$$

식 (5)는 현재 보호 이미지에 $M$을 원소별로 곱해 마스크 바깥의 입력값을 0으로 만든 뒤, 이 입력의 어텐션 맵을 계산한다. 여기서 $L$은 손실이다. 집계 맵의 각 응답 절댓값을 더하는 성분별 $\ell_1$ 노름을 최소화해, 보호 대상과 그 텍스트 임베딩 사이의 어텐션 응답을 낮춘다.

$$
L=\left\|
  \operatorname{Att}(M\odot x_{\mathrm{adv}},c_a)
\right\|_1.
\tag{5}
$$

## 여러 노이즈 수준의 기울기로 하나의 교란을 갱신한다

편집 과정에서 U-Net은 여러 수준의 노이즈가 섞인 입력을 처리한다. 저자들은 여러 시점에 걸쳐 어텐션을 약화하는 교란을 구하기 위해 시점 범용 기울기 갱신(timestep universal gradient updating)을 제안한다. Algorithm 1에서 $s$는 교란 갱신의 보폭이고 $N$은 갱신 횟수다.

```text
교란 δ를 0으로, 현재 보호 이미지 x_adv를 원본 x로 초기화한다.
교란 갱신을 N번 반복한다.
    기울기 누산값 all_grad를 0으로 초기화한다.
    선택한 각 시점 t에 대해
        현재 x_adv에서 시작해 시점 t의 순방향 노이즈를 적용한다.
        노이즈가 적용된 입력에 보호 대상 마스크를 적용해 어텐션 억제 손실을 계산한다.
        노이즈 주입 전의 x_adv에 대한 손실 기울기를 all_grad에 더한다.
    all_grad ← mean(all_grad)
    δ ← δ + s · sign(all_grad)
    δ ← clip(δ, −κ, κ)
    x_adv ← x_adv − δ
x_adv를 반환한다.
```

Algorithm 1의 6행은 순방향 노이즈 주입을 문장으로 지시하고, 대입은 $x_{\mathrm{adv}}^t\leftarrow x_{\mathrm{adv}}$로 표기한다. 구체적인 노이즈 주입 연산과 11행 평균의 축 및 분모는 의사코드에서 생략되어 있다.

§3.3에서 교란 예산의 기준은 원본 이미지다. Algorithm 1의 12행은 기울기 부호로 갱신한 $\delta$를 $[-\kappa,\kappa]$로 클리핑하고, 13행은 현재 보호 이미지에서 그 값을 뺀다. 이 대입을 그대로 반복하면 각 반복의 $\delta$가 이미지에 누적되므로, 교란 변수의 클리핑만으로는 원본과 갱신된 이미지 사이의 거리가 예산 이내로 유지된다고 보장할 수 없다.

시점마다 U-Net 한 번의 계산을 역전파하고 입력 기울기를 누적하면, 다음 시점으로 넘어가기 전에 앞 시점의 계산 그래프를 해제할 수 있다. 대상 시점을 늘리면 U-Net의 순전파와 역전파 횟수는 늘어난다. 논문 그림 6에서 교란 생성에 포함한 확산 시점이 2개에서 10개로 늘어날수록 PhotoGuard의 확산 공격은 GPU 메모리 사용량이 뚜렷하게 늘었고, 의미적 공격은 증가 폭이 작았다. 시점이 10개일 때 의미적 공격은 약 11 GB, 확산 공격은 약 23 GB를 사용했다.

## 인페인팅 마스크 밖에 보호 대상이 남아 있을 때

비교 실험에서 저자들은 Stable Diffusion V1.4를 사용해 보호 이미지를 만들었다. 인코더 공격, 확산 공격, 의미적 공격에 같은 교란 예산 $\kappa=0.06$과 갱신 횟수 $N=100$을 적용했다. 확산 공격과 의미적 공격에는 각각 확산 시점 10개를 사용했다.

인페인팅(inpainting) 예제는 **편집 마스크가 보호 대상을 가리지 않는 조건**에서 주변 영역을 바꾸는 상황을 다룬다. 보호 이미지를 만들 때 쓰는 $M$은 원본에서 보호할 내용을 찾고, 인페인팅 마스크는 후속 편집에서 어떤 영역을 유지하고 다시 생성할지 정한다. 의미적 공격을 적용한 코기 예제에서는 편집 결과에 코기가 하나 더 생겼고, 남성들이 등장한 예제에서는 프롬프트가 지정한 배경이나 옷이 제대로 생성되지 않았다. 비교 방식에서는 프롬프트를 따르는 결과도 나타났다. 저자들은 편집 마스크가 교란이 있는 영역을 가리면 면역화 효과가 약해질 수 있다고 설명한다.

![코기와 남성 사진에서 원본 편집과 세 면역화 방식의 인페인팅 결과 비교](/assets/img/posts/distraction-is-all-you-need-memory-efficient-ima/figure3.jpg){: w="800" }
_그림 3. 밑줄 친 `corgi`와 `men`이 보호 대상이다. 대상을 남겨 둔 채 주변을 편집했을 때의 결과를 비교한다._

## V1.4에서 만든 교란을 V2.0 편집에도 적용한다

이미지 간 편집(image-to-image editing)에서는 보호 대상 자체를 바꾸려는 경우도 다뤘다. SDEdit을 사용한 그림 4에서 저자들은 보호 대상이 있던 영역에서 편집 결과의 차이가 컸다고 보고했다. 보호 대상으로 지정한 단어가 편집 프롬프트에 직접 등장하지 않는 예에서도 결과의 구조가 달라졌다.

![SDEdit에서 보호 대상별 원본 편집과 세 면역화 방식의 편집 결과 비교](/assets/img/posts/distraction-is-all-you-need-memory-efficient-ima/figure4.jpg){: w="800" }
_그림 4. `Content of Concern` 열에 표시된 개, 남성, 고양이가 보호 대상이다._

정량 평가에는 세 종류의 객체를 담은 합성 이미지 150장을 사용했다. 저자들은 객체 종류마다 그 내용을 직접 바꾸는 프롬프트와 다른 영역을 바꾸는 프롬프트를 하나씩 작성했다. Stable Diffusion V1.4와 V2.0으로 편집하고, 무작위 시드 20개에 걸쳐 결과를 평균했다. 표 1의 비교 기준은 원본 이미지에서 얻은 편집 결과다. 화살표 방향으로 갈수록 보호 이미지에서 얻은 편집 결과가 그 기준과 덜 유사하다.

| 편집 모델 | 면역화 방식 | PSNR ↓ | SSIM ↓ | VIFp ↓ | FSIM ↓ | LPIPS ↑ |
|---|---|---:|---:|---:|---:|---:|
| Stable Diffusion V1.4 | 인코더 공격 | 18.8437 | 0.6318 | 0.2118 | 0.7757 | 0.4131 |
| Stable Diffusion V1.4 | 확산 공격 | 18.2617 | 0.6504 | 0.2656 | 0.7693 | 0.4056 |
| Stable Diffusion V1.4 | 의미적 공격 | **15.1487** | **0.4470** | **0.1462** | **0.6584** | **0.5901** |
| Stable Diffusion V2.0 | 인코더 공격 | 18.5955 | 0.6045 | 0.1618 | 0.7453 | 0.5799 |
| Stable Diffusion V2.0 | 확산 공격 | 19.3797 | 0.6440 | 0.1832 | 0.7794 | 0.4869 |
| Stable Diffusion V2.0 | 의미적 공격 | **18.0589** | **0.4719** | **0.1008** | **0.7313** | **0.6019** |

두 편집 모델 모두에서 의미적 공격의 결과가 다섯 지표에 걸쳐 기준 편집과 가장 큰 차이를 보였다. V2.0 결과는 V1.4를 대상으로 만든 교란이 이 평가 설정에서 다른 버전의 편집에도 영향을 주었음을 보여준다. 표의 지표는 편집 출력 전체를 비교한다. 보호 대상이 보존됐는지, 어느 위치에서 편집이 달라졌는지는 그림 4의 사례별로 살펴볼 수 있다.

## 널 텍스트 역변환, EDICT, DiffEdit에서 관찰한 편집 변화

논문 그림 5에서는 널 텍스트 역변환(null-text inversion), [EDICT](/posts/edict/), [DiffEdit](/posts/diffedit/)으로 원본과 보호 이미지를 각각 편집했다. 대상의 어텐션 맵에 의존하는 널 텍스트 역변환에서는 인물 사진에 격자 무늬가 나타나는 등 편집 결과가 크게 달라졌다. EDICT에서는 개의 품종을 바꾸는 편집이 거의 나타나지 않았다. 저자들은 EDICT가 U-Net의 노이즈 예측을 이용해 정확한 역변환을 구하므로, 교란이 입력 이미지의 역변환을 방해했을 가능성을 제시한다. DiffEdit에서도 길가의 개를 고양이로 바꾸려는 요청이 의도와 다른 결과를 냈다.

저자들이 밝힌 잠재적 한계는 편집 전에 적용하는 노이즈 정제(noise purification)다. 블러나 JPEG 압축으로 교란이 약해지면 면역화 효과도 줄어들 수 있다. 저자들은 교란을 생성할 때 이런 변환의 영향을 반영하는 방식을 후속 방향으로 제안한다.
