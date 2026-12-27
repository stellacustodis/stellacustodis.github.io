---
title: "Plug-and-Play Diffusion Features for Text-Driven Image-to-Image Translation"
seo_title: "Plug-and-Play 논문 리뷰: 확산 특징 주입으로 이미지 변환하기"
date: 2026-09-07 00:00:00 +0900
permalink: /posts/plug-and-play-diffusion-features/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-to-image, attention, zero-shot]
description: "고정된 Stable Diffusion의 공간 특성과 셀프 어텐션을 주입해, 추가 학습 없이 텍스트 기반 이미지 변환에서 구조 보존과 외관 변경을 함께 제어하는 방법을 정리한다."
related: [ddim, masactrl, prompt-to-prompt-image-editing-with-cross-attent, zero-shot-image-to-image-translation, ldm]
paper:
  authors: "Narek Tumanyan*, Michal Geyer*, Shai Bagon, Tali Dekel (* Equal contribution)"
  venue: "CVPR 2023"
  institutions: ["Weizmann Institute of Science"]
  url: "https://pnp-diffusion.github.io"
---

이 논문은 실제 이미지나 생성된 이미지를 가이던스 이미지로 삼아, 구조와 배치를 보존하면서 텍스트가 지정한 의미와 외관으로 변환하는 방법을 제안한다.

핵심은 Stable Diffusion을 다시 학습하지 않고, 가이던스 이미지의 [DDIM](/posts/ddim/) 역과정에서 U-Net 내부의 공간 특성(spatial feature)과 셀프 어텐션(self-attention)을 추출해 새로운 디노이징 과정에 주입하는 것이다.

중간 레이어의 특성은 객체 부위와 같은 의미적 대응을 제공하고, 디코더 전반의 셀프 어텐션은 세밀한 형상과 레이아웃을 보완한다. 두 신호를 분리해 사용함으로써 구조 보존과 외관 변경 사이의 균형을 맞추려 한다.

## SDEdit과 P2P가 남긴 구조 보존 문제

대규모 텍스트-투-이미지 파운데이션 모델은 텍스트만으로도 복잡한 시각적 개념을 높은 품질로 생성한다. 그러나 텍스트 프롬프트만으로는 사용자가 원하는 구조와 장면 배치를 정밀하게 지정하기 어렵다. 예를 들어 입력 이미지의 객체가 어디에 놓여 있는지, 객체의 특정 부위가 어떤 모양인지, 여러 객체 사이의 공간적 관계가 무엇인지를 프롬프트만으로 완전히 고정하기는 어렵다.

이 문제를 풀기 위한 접근은 몇 가지 갈래로 나뉜다.

첫째, 사용자 마스크 같은 추가 신호를 모델 입력에 명시적으로 넣고 학습하는 방법이 있다. [Make-A-Scene](/posts/make-a-scene-scene-based-text-to-image-generatio/)과 같은 방식은 사용자가 제공하는 구조 정보를 활용할 수 있지만, 이를 위해 대규모 텍스트-가이던스-이미지 훈련 튜플과 상당한 계산량이 필요하다. 또한 학습 과정에서 정의한 입력 유형에 테스트가 제한될 수 있다.

둘째, [GAN](/posts/generative-adversarial-nets/) 기반 이미지-투-이미지(image-to-image, I2I) 변환 방법이 있다. 이 계열은 소스 도메인과 타깃 도메인의 대규모 이미지 데이터셋을 필요로 하는 경우가 많고, 새로운 변환 작업마다 모델을 처음부터 학습해야 하는 부담이 있다.

셋째, 사전학습 모델에 [CLIP](/posts/transferable-visual-models-from-natural-language/)을 결합하는 방식이 있다. [DiffusionCLIP](/posts/diffusionclip/)은 텍스트 안내 조작을 위해 디퓨전 모델을 파인튜닝한다. [Text2LIVE](/posts/text2live-text-driven-layered-image-and-video-ed/)는 추가 훈련 데이터 없이 단일 이미지-텍스트 쌍으로 생성기를 학습한다. 동시 연구인 DiffuseIT는 CLIP과 시맨틱 손실을 사용해 디퓨전 과정을 유도한다.

가장 직접적인 비교 대상은 SDEdit이다. SDEdit은 가이던스 이미지에 일정 수준까지 노이즈를 추가한 뒤, 타깃 프롬프트를 사용해 디노이징한다. 노이즈가 적으면 입력 구조는 비교적 잘 남지만 외관이 거의 바뀌지 않는다. 반대로 노이즈가 많으면 타깃 프롬프트에 맞춰 외관을 크게 바꿀 수 있지만 원래 레이아웃과 구조가 훼손된다. 즉, 하나의 노이즈 레벨만으로 구조 보존과 텍스트 충실도를 동시에 조절하기 어렵다.

[Prompt-to-Prompt](/posts/prompt-to-prompt-image-editing-with-cross-attent/)(P2P)는 크로스 어텐션(cross-attention)을 조작해 소스 프롬프트의 단어와 이미지 공간의 대응을 유지한다. 하지만 소스 프롬프트와 타깃 프롬프트 사이의 단어 단위 정렬(word-to-word alignment)이 필요하다. 소스 텍스트에 기술되지 않은 국소적 공간 정보, 예를 들면 객체의 특정 부위에 대한 구조 보존은 보장되지 않는다. 실제 이미지에 적용할 때는 DDIM 인버전 제약도 생겨 외관 변경 능력이 제한될 수 있다.

이 논문은 텍스트를 추가 조건으로 학습하거나 입력 이미지에 노이즈를 많이 넣어 구조를 포기하는 대신, 이미 학습된 디퓨전 U-Net이 가이던스 이미지에서 계산한 내부 신호를 활용한다. 핵심 질문은 다음과 같다.

> 디퓨전 모델 내부의 어떤 표현이 입력 이미지의 구조를 보존하고, 어떤 표현이 외관을 결정하는가?

## 레이어 4 특성과 셀프 어텐션의 역할 분담

Plug-and-Play Diffusion Features의 입력은 가이던스 이미지와 타깃 텍스트 프롬프트다. 가이던스 이미지에서 DDIM 인버전을 수행해 초기 노이즈 잠재 상태를 얻고, 그 역과정에서 U-Net 디코더 내부의 특성과 어텐션을 기록한다. 이후 같은 초기 노이즈에서 타깃 프롬프트로 새로운 디노이징 과정을 시작하되, 특정 U-Net 내부 계산을 가이던스 경로에서 추출한 값으로 치환한다.

초기 노이즈를 동일하게 사용하므로 두 경로는 같은 출발점에서 시작한다. 그러나 타깃 경로의 텍스트 조건은 달라지므로 외관과 의미는 바뀔 수 있다. 여기에 가이던스 경로의 구조 관련 내부 신호를 주입하면, 타깃 텍스트를 따르면서 입력 이미지의 구조적 대응을 유지할 수 있다는 설계다.

논문이 구분하는 두 신호의 역할은 다음과 같다.

- 디코더 레이어 4의 공간 특성 $f^4_t$는 다리, 몸통, 머리와 같은 국소화된 시각적 의미 정보를 담는다. 이 특성은 외관이나 도메인이 달라져도 공유되는 객체 부위의 의미적 대응을 제공한다.
- 셀프 어텐션 행렬 $A^l_t$는 특성 위치 사이의 친화도와 연결 구조를 담는다. 초기 레이어에서는 의미적 레이아웃에 맞춰 영역을 그룹화하고, 점차 고해상도·고주파 정보를 포착한다.

공간 특성을 깊은 레이어까지 주입하면 색상과 질감 같은 외관이 타깃 이미지로 새어 들어간다. 반대로 셀프 어텐션만 주입하면 위치 간 연결은 남지만 가이던스와 생성 내용 사이의 의미적 대응이 부족해 구조가 왜곡될 수 있다. 논문은 레이어 4의 공간 특성과 디코더 전반의 셀프 어텐션을 결합하는 방식으로 이 문제를 다룬다.

## U-Net 특성과 어텐션을 주입하는 절차

### 순방향 디퓨전

논문은 잠재 공간에서 디퓨전 과정을 정의한다. 깨끗한 이미지의 잠재 표현을 $x_0$, 타임스텝 $t$의 노이즈 상태를 $x_t$라고 하면 다음과 같다.

$$
x_t = \sqrt{\alpha_t} \cdot x_0 + \sqrt{1 - \alpha_t} \cdot z
$$

여기서 $z \sim \mathcal{N}(0, I)$는 가우시안 노이즈이고, $\{\alpha_t\}$는 노이즈 스케줄 파라미터다. $\sqrt{\alpha_t}$는 원본 잠재 표현의 기여도를 조절하고, $\sqrt{1-\alpha_t}$는 노이즈의 기여도를 조절한다.

이 식 자체가 새 손실 함수는 아니다. 가이던스 이미지에서 역과정을 거슬러 올라가 초기 노이즈를 찾고, 다시 그 노이즈에서 타깃 이미지를 생성하기 위한 상태 정의다. SDEdit처럼 입력을 임의의 한 노이즈 레벨까지 훼손한 뒤 복원하는 것이 아니라, 가이던스 이미지의 잠재 경로와 U-Net 내부 계산을 함께 활용한다는 점이 다르다.

이 방법에서 중요한 초기화는 다음이다.

$$
x^*_T = x^G_T
$$

$G$는 가이던스 경로, $\ast$는 번역 경로를 뜻한다. 실제 가이던스 이미지 $I^G$에 DDIM 인버전을 적용해 $x_T^G$를 얻고, 번역 이미지의 초기 상태 $x_T^{\ast}$를 이 값과 동일하게 설정한다.

가이던스 이미지가 실제 이미지라면 가이던스 경로에서 빈 프롬프트 조건을 사용한다.

$$
z^G_{t-1} = \epsilon_\theta(x^G_t, \emptyset, t)
$$

반면 가이던스 이미지가 디퓨전 모델로 생성된 이미지라면 생성 당시 사용한 프롬프트 $P_G$를 사용한다.

$$
z^G_{t-1} = \epsilon_\theta(x^G_t, P_G, t)
$$

### U-Net 레이어의 세 블록

사전학습된 잠재 디퓨전 모델은 U-Net 기반의 노이즈 예측기 $\epsilon_\theta(x_t, P, t)$다. 여기서 $\theta$는 고정된 모델 파라미터이고, $P$는 텍스트 프롬프트다.

각 U-Net 레이어 $l$은 Residual Block, Self-Attention Block, Cross-Attention Block으로 구성된다.

Residual Block은 이전 레이어 특성 $\phi^{l-1}_t$를 컨볼루션해 중간 공간 특성 $f^l_t$를 만든다. 이 $f^l_t$는 이미지의 공간 위치별 표현이며, 이후 셀프 어텐션 블록의 입력이 된다.

Self-Attention Block은 $f^l_t$를 쿼리, 키, 밸류로 선형 투영한다.

$$
q^l_t, k^l_t, v^l_t
=
\operatorname{Linear}(f^l_t)
$$

어텐션 연산은 다음과 같다.

$$
\hat{f}^l_t = A^l_t v^l_t
\quad \text{where} \quad
A^l_t = \operatorname{Softmax}\left(q^l_t {k^l_t}^{T}\right)
$$

$A^l_t$는 공간 특성 간의 친화도를 나타내는 행렬이다. 행렬의 한 행은 특정 위치가 다른 위치들을 얼마나 참고하는지를 나타내고, $A^l_t v^l_t$는 그 친화도를 이용해 밸류 정보를 집계한다. 따라서 이 행렬은 단순한 채널 값이 아니라 위치 사이의 연결 패턴을 표현한다.

타깃 경로에서 계산된 $v^l_t$에 가이던스 경로의 $A^l_t$를 사용하면, 타깃 경로의 내용과 가이던스 경로의 공간적 연결 구조를 결합할 수 있다. 논문은 가이던스에서 얻은 셀프 어텐션 행렬을 이 연산에 치환해 주입한다.

Cross-Attention Block은 이미지 공간 특성과 텍스트 프롬프트의 토큰 임베딩 사이의 상호작용을 계산한다. 이 블록은 타깃 프롬프트 $P$가 새로운 의미와 외관을 전달하는 경로다. 논문의 주입 설계는 텍스트 조건 자체를 가이던스 프롬프트로 덮어쓰지 않고, 공간 특성과 셀프 어텐션을 선택적으로 덮어쓴다.

### 공간 특성과 셀프 어텐션 주입

가이던스 경로의 특성을 이용해 수정한 디노이징 함수를 다음처럼 쓸 수 있다.

$$
z^*_{t-1}
=
\hat{\epsilon}_\theta
\left(
x^*_t, P, t \,;\, \{f^l_t\}
\right)
$$

기호 $\hat{\epsilon}_\theta$는 내부 특성이 주입된 수정된 디노이징 함수를 뜻한다. 주입이 없으면 다음과 같이 원래의 노이즈 예측 함수로 돌아간다.

$$
\hat{\epsilon}_\theta(x_t, P, t \,;\, \emptyset)
=
\epsilon_\theta(x_t, P, t)
$$

하지만 모든 레이어의 특성을 복사하는 것은 바람직하지 않다. 논문은 디코더 레이어 4의 공간 특성만 주입하는 설계를 선택한다. 중간 레이어인 레이어 4의 특성은 객체 부위 같은 국소 의미 정보를 전달하면서, 더 깊은 레이어의 외관 정보가 함께 복사되는 것을 줄이는 역할을 한다.

레이어 4의 공간 특성과 모든 디코더 레이어의 셀프 어텐션을 함께 주입하면 최종 식은 다음과 같다.

$$
z^*_{t-1}
=
\hat{\epsilon}_\theta
\left(
x_t, P, t \,;\,
f^4_t, \{A^l_t\}
\right)
$$

여기서 $f^4_t$는 가이던스 이미지의 디코더 레이어 4 공간 특성이다. $\{A^l_t\}$는 디코더 각 레이어에서 추출한 가이던스 셀프 어텐션 행렬들의 집합이다.

![가이던스 경로에서 U-Net 특성과 셀프 어텐션을 기록하고 번역 경로에 주입하는 전체 파이프라인](/assets/img/posts/plug-and-play-diffusion-features/figure2.jpg){: w="700" }
_그림 1. 가이던스 이미지의 DDIM 인버전 경로에서 내부 표현을 기록하고, 동일한 초기 노이즈에서 시작한 타깃 디노이징 경로에 선택적으로 주입하는 전체 파이프라인._

![U-Net 디코더 레이어 1, 4, 7, 11의 공간 특성 PCA 시각화](/assets/img/posts/plug-and-play-diffusion-features/figure3.jpg){: w="700" }
_그림 2. 레이어별 공간 특성의 차이를 비교하는 시각화. 논문은 중간 레이어 4가 객체 부위와 같은 국소적 의미 구조를 일관되게 표현한다고 해석한다._

### 시간 임계값

공간 특성과 셀프 어텐션을 모든 디노이징 타임스텝에서 주입하지는 않는다. 두 종류의 주입에는 각각 별도의 임계값이 있다.

- $\tau_f$: 공간 특성 $f^4_t$의 주입을 제어한다. $t > \tau_f$일 때 특성을 주입하고, 그 이후에는 주입을 중단한다.
- $\tau_A$: 셀프 어텐션 $A^l_t$의 주입을 제어한다. $t > \tau_A$일 때 어텐션을 주입하고, 그 이후에는 주입을 중단한다.

$\tau_f$, $\tau_A$, 전체 샘플링 스텝 수 $T$는 보충자료의 설정을 확인해 정해야 한다.

## 네거티브 프롬프트로 외관 분리하기

특성 주입만으로는 가이던스 이미지의 외관 정보가 완전히 분리되지 않을 수 있다. 논문은 이를 보완하기 위해 가이던스 이미지를 설명하는 네거티브 프롬프트 $P_n$을 비조건부 예측에 활용한다.

먼저 빈 프롬프트와 네거티브 프롬프트의 예측을 섞는다.

$$
\tilde{\epsilon}
=
\alpha \epsilon_\theta(x_t, \emptyset, t)
+
(1-\alpha)\epsilon_\theta(x_t, P_n, t)
$$

$\emptyset$는 비조건부 예측에 사용하는 빈 텍스트이고, $P_n$은 가이던스 이미지를 묘사하는 프롬프트다. $\alpha \in [0,1]$는 두 예측의 균형을 조절한다.

그 다음 최종 노이즈 예측은 classifier-free guidance scale $w$를 이용해 계산한다.

$$
\epsilon
=
w\epsilon_\theta(x_t, P, t)
+
(1-w)\tilde{\epsilon}
$$

여기서 $P$는 타깃 텍스트 프롬프트다. 첫 번째 항은 타깃 프롬프트 조건부 예측이고, 두 번째 항은 수정된 비조건부 또는 네거티브 예측이다.

이 구조는 이미지 내부 표현과 텍스트 조건을 서로 다른 제어 축으로 사용한다. 구조는 내부 특성과 어텐션 주입으로 유지하고, 외관과 의미의 분리는 네거티브 프롬프트를 포함한 노이즈 예측 조합으로 보완한다.

## 가이던스 경로와 번역 경로를 함께 돌리기

이 방법은 추가 학습이나 파인튜닝이 필요 없는 zero-shot 방식이다. 파라미터를 업데이트하거나 손실을 역전파하는 학습 루프 대신, 두 개의 디노이징 경로를 같은 시간축에서 관리한다.

| 경로 | 입력 조건 | 계산 결과 | 사용 목적 |
|---|---|---|---|
| 가이던스 경로 | 실제 이미지에는 $\emptyset$, 생성 이미지에는 $P_G$ | $f^4_t$, $\{A^l_t\}$, 가이던스 노이즈 예측 | 구조 관련 내부 표현 추출 |
| 번역 경로 | 타깃 프롬프트 $P$ | 수정된 노이즈 예측과 $x^*_{t-1}$ | 타깃 이미지 생성 |

구현상 핵심 상태는 가이던스 잠재 상태 $x^G_t$, 번역 잠재 상태 $x^*_t$, 가이던스 레이어 4 특성 $f^{4,G}_t$, 그리고 가이던스 디코더 셀프 어텐션 $\{A^{l,G}_t\}$다.

```python
xG_T = ddim_invert(guide_image)
xStar_T = xG_T

for t in reverse_diffusion_timesteps:
    if guide_is_generated:
        zG_prev, cache = unet_with_cache(xG_t, P_G, t)
    else:
        zG_prev, cache = unet_with_cache(xG_t, empty_prompt, t)

    f4G_t = cache.decoder_feature[layer=4]
    AG_t = cache.decoder_self_attention

    injected_features = None
    injected_attention = None

    if t > tau_f:
        injected_features = {4: f4G_t}

    if t > tau_A:
        injected_attention = AG_t

    eps_target = unet(
        xStar_t,
        target_prompt,
        t,
        feature_override=injected_features,
        attention_override=injected_attention,
    )

    eps_empty = unet(
        xStar_t,
        empty_prompt,
        t,
        feature_override=injected_features,
        attention_override=injected_attention,
    )

    eps_negative = unet(
        xStar_t,
        negative_prompt,
        t,
        feature_override=injected_features,
        attention_override=injected_attention,
    )

    eps_tilde = alpha * eps_empty + (1 - alpha) * eps_negative
    eps = w * eps_target + (1 - w) * eps_tilde

    xStar_prev = diffusion_step(xStar_t, eps, t)
    xG_prev = diffusion_step(xG_t, zG_prev, t)

    xStar_t = xStar_prev
    xG_t = xG_prev

translated_image = decode_latent(xStar_0)
```

위 코드는 논문의 수식과 알고리즘 흐름을 표현한 의사코드다. `ddim_invert`, `unet_with_cache`, `feature_override`, `attention_override` 같은 API가 논문에 정의되어 있다는 뜻은 아니다.

공간 특성은 레이어 4만 사용하고, 셀프 어텐션은 디코더의 모든 레이어에 주입한다. 또한 $\tau_f$와 $\tau_A$는 별도 파라미터이므로 하나의 공통 스위치로 처리하면 안 된다. 논문에 제시된 조건은 $t > \tau_f$와 $t > \tau_A$다.

## 세 벤치마크의 CLIP 유사도와 DINO 거리

### 데이터셋과 비교 방법

논문은 세 종류의 텍스트-이미지 변환 벤치마크를 사용한다.

- Wild-TI2I는 저자들이 구축한 148개의 다양한 텍스트-이미지 쌍으로 구성된다. 이 중 53%는 웹에서 수집한 실제 가이던스 이미지다.
- ImageNet-R-TI2I는 ImageNet-R의 10개 클래스에서 클래스당 고품질 이미지 3장, 총 30장을 선택해 구성한다. 소스 클래스별 타깃 카테고리와 스타일 템플릿을 조합해 총 150개의 이미지-텍스트 쌍을 만든다.
- Generated-ImageNet-R-TI2I는 ImageNet-R의 클래스와 렌디션 프롬프트로 생성한 이미지를 가이던스로 사용하는 벤치마크다.

정량·정성 비교에는 SDEdit, P2P, DiffuseIT, VQGAN-CLIP을 사용한다. SDEdit은 노이징 레벨 $n=0.6$, $0.75$, $0.85$로 비교한다. 추가 정성 비교에는 Text2LIVE, DiffusionCLIP, FlexIT이 포함된다.

P2P는 소스 프롬프트와 타깃 프롬프트 사이의 단어 정렬이 필요하다. 따라서 정렬된 프롬프트 쌍이 제공되는 ImageNet-R-TI2I와 Generated-ImageNet-R-TI2I에서는 정량 평가가 가능하지만, Wild-TI2I에서는 정렬된 일부 서브셋에 대해서만 정성 비교가 수행된다.

평가 지표는 두 가지다.

- 프롬프트 충실도(prompt fidelity): Text-Image CLIP cosine similarity. 높을수록 타깃 텍스트와 생성 이미지의 의미적 일치도가 높다.
- 구조 보존도(structure preservation): DINO-ViT self-similarity distance. 낮을수록 가이던스 이미지의 구조가 더 잘 보존된다.

### 정량 평가와 정성적 결과

본문에는 번호가 붙은 정량 Table이 없다. 정량 결과는 세 벤치마크를 비교한 Figure 9의 산점도로 제시된다. 좋은 결과는 낮은 DINO self-similarity distance와 높은 CLIP cosine similarity가 함께 나타나는 위치다.

![세 벤치마크에서 CLIP 유사도와 DINO 구조 거리로 제안 방법 및 베이스라인을 비교한 산점도](/assets/img/posts/plug-and-play-diffusion-features/figure8.png){: w="800" }
_그림 3. 논문 Figure 9의 정량 평가. 가로축은 Text-Image CLIP cosine similarity, 세로축은 DINO self-similarity distance이며 각각 높을수록, 낮을수록 좋다._

제안 방법은 Wild-TI2I, ImageNet-R-TI2I, Generated-ImageNet-R-TI2I에서 낮은 구조 거리와 높은 텍스트 유사도를 함께 달성해 베이스라인보다 균형이 좋다고 보고된다.

SDEdit에서는 노이징 레벨에 따른 트레이드오프가 나타난다. $n=0.6$에서는 구조 보존이 우수하지만 외관 변화가 거의 없고, $n=0.85$에서는 외관 변형 폭이 커지지만 구조 거리가 증가해 구조가 훼손된다. VQGAN-CLIP도 SDEdit과 유사한 트레이드오프를 보이며 전반적인 화질이 낮다고 보고된다. DiffuseIT는 구조 보존성은 높지만 외관 변화 폭이 작다.

P2P는 실제 이미지에 적용할 때 외관 편집성이 제한되는 것으로 저자들이 추측한다. 실제 이미지에 대한 DDIM 인버전을 소스 텍스트와 함께 수행하므로, 샘플링에서 낮은 guidance scale을 사용해야 하기 때문이라는 설명이다. 또한 Generated-ImageNet-R-TI2I에서 여러 단어가 교체되는 경우 구조에서 크게 벗어나는 사례가 나타난다.

![Generated-ImageNet-R-TI2I에서 P2P와 제안 방법을 비교한 결과](/assets/img/posts/plug-and-play-diffusion-features/figure10.jpg){: w="700" }
_그림 4. 여러 단어가 교체되는 상황에서 P2P의 구조 이탈과 제안 방법의 구조 보존을 비교한다._

Wild-TI2I와 ImageNet-R-TI2I에서 제안 방법은 실제 가이던스 이미지와 생성된 가이던스 이미지 모두에 대해 가이던스 형상을 유지하면서 다양한 타깃 프롬프트에 맞는 변환 결과를 만든다.

![실제 및 생성된 가이던스 이미지에 대한 다양한 텍스트 기반 변환 결과](/assets/img/posts/plug-and-play-diffusion-features/figure7.jpg){: w="700" }
_그림 5. 실제 입력과 생성 입력에 대해 가이던스 형상은 유지하면서 타깃 프롬프트의 의미와 외관을 반영한 샘플 결과._

![하나의 실제 입력 이미지에서 구조와 장면 배치를 유지하며 여러 의미와 외관으로 변환한 대표 결과](/assets/img/posts/plug-and-play-diffusion-features/figure1.jpg){: w="700" }
_그림 6. 동일한 입력 구조에서 타깃 프롬프트를 바꿨을 때 의미와 외관이 어떻게 달라지는지 보여주는 대표 결과._

Text2LIVE, DiffusionCLIP, FlexIT과의 추가 정성 비교에서는 세 방법이 가이던스 구조에서 충분히 벗어나지 못해 원하는 편집을 전달하지 못하거나, 눈에 띄는 시각적 아티팩트를 생성하는 한계가 나타난다.

![Text2LIVE, DiffusionCLIP, FlexIT과의 정성적 비교](/assets/img/posts/plug-and-play-diffusion-features/figure11.jpg){: w="700" }
_그림 7. 추가 베이스라인에서 나타나는 구조 이탈과 시각적 아티팩트를 제안 방법의 결과와 비교한다._

## 특성 주입 범위와 셀프 어텐션 ablation

논문의 ablation은 공간 특성과 셀프 어텐션이 서로 대체 가능한 하나의 신호가 아니라는 점을 보여준다.

### 공간 특성을 제거한 경우

`Ours w/o features`는 $f^4_t$를 제외하고 셀프 어텐션만 주입하는 구성이다. 이 경우 셀프 어텐션이 제공하는 특성 간 친화도는 남지만, 가이던스 이미지와 타깃 생성 내용 사이의 의미적 대응을 연결하는 공간 특성이 사라진다. 그 결과 구조적 불일치와 왜곡이 발생한다.

### 셀프 어텐션을 제거한 경우

`Ours w/o self-att.`는 레이어 4 공간 특성만 주입하는 구성이다. 이 경우 구조 보존이 충분하지 않다.

더 깊은 레이어의 공간 특성, 즉 Layers 4-8 또는 Layers 4-11까지 추가 주입하면 구조 보존도는 개선된다. 그러나 그 대가로 원본의 색상과 질감이 타깃 이미지에 심각하게 누출된다. 논문은 빨간 티셔츠와 파란 청바지의 음영이 로봇 생성물에 유입되는 사례를 제시한다.

### 전체 구성

`Ours (full)`은 레이어 4 공간 특성 $f^4_t$와 디코더 모든 레이어의 셀프 어텐션 $\{A^l_t\}$를 함께 주입한다.

- $f^4_t$: 가이던스와 타깃 이미지 사이의 국소 의미 대응을 제공한다.
- $\{A^l_t\}$: 세밀한 기하학적 구조와 레이아웃을 유지한다.
- 타깃 프롬프트 $P$: 새로운 의미와 외관을 제공한다.
- 네거티브 프롬프트와 $\alpha$: 가이던스 외관으로부터 분리되는 정도를 조절한다.

![공간 특성 단독, 셀프 어텐션 단독, 두 신호의 결합을 비교한 ablation](/assets/img/posts/plug-and-play-diffusion-features/figure5.jpg){: w="700" }
_그림 8. 공간 특성만 사용하면 세부 구조가 부족하고, Layers 4-8 또는 Layers 4-11까지 특성을 사용하면 외관이 누출된다. 셀프 어텐션만 사용하면 의미적 대응이 부족해 구조가 왜곡될 수 있으며, 두 신호를 결합한 전체 구성이 균형을 만든다._

## 학습은 없지만 남는 인버전과 캐시 비용

이 방법은 모델 파인튜닝이나 새로운 변환 작업마다 생성기를 다시 학습하지 않고, 고정된 텍스트-투-이미지 잠재 디퓨전 모델을 사용한다. 따라서 작업별 학습 데이터와 파라미터 업데이트 비용을 줄인다.

다만 zero-shot이라고 해서 계산 비용이 사라지는 것은 아니다. 가이던스 이미지에 DDIM 인버전을 수행하고, 역과정의 각 타임스텝에서 U-Net 내부 특성과 어텐션을 추출해야 한다. 이후 타깃 이미지 생성에서도 U-Net을 반복 실행한다.

Zero-shot이라는 특성만으로 GPU 시간이나 메모리 절감률을 계산할 수는 없다. 실제 비용은 하드웨어, 샘플링 스텝 수, 내부 표현의 저장 방식에 따라 달라진다.

구현 시에는 가이던스 경로에서 저장하는 내부 표현이 메모리 병목이 될 수 있다. 시간별 $f^4_t$와 디코더 각 레이어의 $A^l_t$를 모두 보관하면, 타임스텝과 레이어 수에 비례해 캐시가 커진다. 반대로 가이던스 경로의 한 스텝을 계산한 직후 같은 $t$의 번역 경로에 사용하고 버리는 방식이라면 전체 시간축을 한꺼번에 저장할 필요가 줄어든다.

셀프 어텐션 행렬은 공간 위치 간 관계를 담기 때문에, 경량화 관점에서는 이 내부 상태를 어떻게 캐싱하고 재사용하는지가 실용적인 고려사항이 된다. 이는 논문이 직접 보고한 메모리 측정이 아니라 제안된 계산 경로에서 따라오는 구현상 판단이다.

## 의미적 연관이 없는 가이던스와 외관 누출

### 저자가 밝힌 한계

첫 번째 한계는 가이던스 이미지의 내용과 타깃 텍스트 사이에 디퓨전 특성 공간상의 의미적 연관성(semantic association)이 존재하지 않으면 변환이 실패할 수 있다는 점이다. 예로 임의의 색상으로 칠해진 세그멘테이션 마스크가 제시된다.

![가이던스 이미지와 타깃 프롬프트 사이의 의미적 대응이 없을 때 발생하는 실패 사례](/assets/img/posts/plug-and-play-diffusion-features/figure12.png){: w="700" }
_그림 9. 임의의 색상으로 구성된 세그멘테이션 마스크처럼 가이던스 내용과 타깃 텍스트 사이의 의미적 연관성이 부족한 경우의 실패 사례._

두 번째 한계는 텍스처가 없는 미니멀 또는 원시적 이미지에서 외관 누출이 생길 수 있다는 점이다. 단순 실루엣 같은 이미지에서는 DDIM 인버전의 잠재 표현에 저주파 외관 정보가 지배적으로 인코딩될 수 있다. 그 결과 타깃 프롬프트로 외관을 바꾸려 해도 가이던스 이미지의 외관 정보가 결과물에 남을 수 있다.

이 방법의 일반화 가능성은 모델 내부 표현이 새로운 입력에서도 의미적 대응을 제공하는가에 달려 있다. 레이어 4의 선택은 모든 모델과 데이터에 보편적으로 적용되는 법칙이라기보다, 논문이 분석한 Stable Diffusion U-Net 표현에 기반한 설계로 이해하는 편이 안전하다.

재현과 적용을 위해서는 다음 항목을 함께 확인해야 한다.

- 구체적인 $\tau_f$, $\tau_A$ 값과 전체 샘플링 스텝 수 $T$
- 하드웨어 모델과 이미지 한 장당 생성 시간
- 주입으로 증가하는 실제 메모리 사용량
- $\alpha$와 $w$의 실험 설정 및 민감도
- 다른 Stable Diffusion 버전이나 다른 잠재 디퓨전 모델에서의 성능
- 보충자료에 포함된 추가 ablation의 구체적 수치
- 결과의 시드별 분산과 재현성

## 내부 표현을 두 신호로 나눈 제어

이 논문은 텍스트-투-이미지 디퓨전 모델을 새로운 작업마다 다시 학습하지 않고도, 가이던스 이미지의 구조를 텍스트 기반 외관 변환에 연결하는 방법을 제시한다.

핵심은 U-Net 내부 표현을 하나의 덩어리로 취급하지 않는 데 있다. 레이어 4 공간 특성은 객체 부위와 같은 의미적 국소 대응을 제공하고, 디코더 셀프 어텐션은 위치 사이의 연결과 세밀한 기하학을 유지한다. 공간 특성을 깊은 레이어까지 복사하면 외관 누출이 발생하고, 셀프 어텐션만 사용하면 의미적 대응이 부족해 구조가 왜곡된다.

따라서 이 논문의 의의는 모든 입력을 해결하는 범용 편집기가 되었다는 데 있기보다, 고정된 디퓨전 모델의 내부 표현을 분석해 구조 보존과 외관 변환을 서로 다른 주입 신호로 제어한 데 있다.