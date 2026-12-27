---
title: "Lazy Diffusion Transformer for Interactive Image Editing"
seo_title: "LazyDiffusion 논문 리뷰: 필요한 패치만 그리는 대화형 이미지 편집"
date: 2026-11-25 09:33:55 +0900
permalink: /posts/lazy-diffusion-transformer-for-interactive-image/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-transformer, inpainting, image-editing, latent-diffusion]
description: "LazyDiffusion은 캔버스 전체의 문맥을 한 번 인코딩하고 마스크에 걸친 패치만 반복해서 디노이징한다. 작은 마스크에서의 실행 시간과 압축된 문맥이 인페인팅 품질에 미치는 영향을 살펴본다."
related: [ldm, dit, pixart-alpha]
paper:
  authors: "Yotam Nitzan, Zongze Wu, Richard Zhang, Eli Shechtman, Daniel Cohen-Or, Taesung Park, Michaël Gharbi"
  venue: "ECCV 2024"
  presentation: "Poster"
  institutions: ["Adobe Research", "Tel Aviv University"]
  notable_authors: ["Eli Shechtman", "Daniel Cohen-Or"]
  arxiv: "https://arxiv.org/abs/2404.12382v1"
---

## 전체 캔버스의 문맥을 편집 위치에 모으기

텍스트 인페인팅(inpainting)에서 사용자는 마스크로 바꿀 위치를, 프롬프트로 채울 내용을 지정한다. GLIDE와 Stable Diffusion Inpaint 계열은 마스크와 가려진 이미지를 조건으로 전체 캔버스를 생성한 뒤 필요한 부분을 가져온다. 마스크 주위만 잘라 생성하는 방식은 반복 계산을 줄이지만, 크롭 밖에 있는 물체와의 관계를 반영하기 어렵다.

LazyDiffusion은 편집할 때마다 전체 캔버스의 문맥을 한 번 인코딩하고, 확산 디코더는 마스크에 걸친 패치만 반복해서 갱신한다. [잠재 확산 모델](/posts/ldm/)의 압축 공간과 [PixArt-α](/posts/pixart-alpha/)의 텍스트 조건부 확산 트랜스포머를 사용한다. 마스킹 오토인코더(MAE)에서 영감을 받아 비대칭 구조의 배치를 뒤집었다. 인코더가 전체 토큰을 읽고 디코더는 선택된 토큰을 처리한다. 샘플러 개선이나 증류가 반복 횟수를 줄일 수 있는 것처럼, 이 토큰 선택은 각 반복에서 처리하는 이미지 데이터의 양을 줄인다.

입력은 RGB 이미지 $I\in\mathbb R^{h\times w\times3}$, 이진 마스크 $M\in\{0,1\}^{h\times w}$, 텍스트 프롬프트다. 마스크 값 1은 채울 위치, 0은 보존할 위치를 나타낸다. Stable Diffusion에서 가져온 사전 학습 변분 오토인코더(VAE)의 인코더 $\mathcal E$는 편집 영역을 가린 이미지를 잠재 표현 $Z$로 옮긴다. $\odot$는 공간 위치별 곱이며, 마스크는 RGB 채널에 공통으로 적용된다.

$$
Z=\mathcal E\!\left(I\odot(1-M)\right)
\in\mathbb R^{(h/8)\times(w/8)\times4}.
\tag{1}
$$

기본 해상도 $1024\times1024$에서 $Z$의 크기는 $128\times128\times4$다. 문맥 인코더 $E$는 학습된 합성곱으로 $M$의 공간 해상도를 $Z$에 맞추고, 둘을 채널 축으로 결합한다. 이 입력을 가장자리가 겹치는 $4\times4$ 패치로 나누고, 각 패치를 선형 임베딩한 뒤 위치 임베딩을 더한다. 비전 트랜스포머(ViT)는 $64\times64$ 격자의 토큰을 모두 처리해 같은 수의 문맥 토큰 $\boldsymbol\tau_i$를 반환한다.

$$
\mathcal T_{\mathrm{all}}
=\{\boldsymbol\tau_1,\ldots,\boldsymbol\tau_N\}
=E(Z,M),
\qquad
N=4096,\quad \boldsymbol\tau_i\in\mathbb R^{1152}.
\tag{2}
$$

패치를 선택할 때는 원래 마스크를 별도로 최대 풀링(max pooling)한다. $64\times64$로 줄인 마스크를 토큰 순서에 맞춰 펼친 값이 $(m_i)_{i=1}^{N}$이다. 이 중 $m_i=1$인 위치의 문맥을 디코더에 전달한다.

$$
\mathcal T_{\mathrm{hole}}
=\{\boldsymbol\tau_i\mid m_i=1\}
\subseteq\mathcal T_{\mathrm{all}}.
\tag{3}
$$

토큰 선택은 전체 캔버스에 대한 자기 어텐션 이후에 이뤄진다. 따라서 남은 토큰은 마스크 위치에 대응하면서 다른 위치의 물체나 장면 정보도 담을 수 있다. 최대 풀링은 일부만 가려진 위치도 선택하므로, 같은 픽셀 면적을 가려도 마스크가 격자에 걸치는 모양에 따라 토큰 수는 달라질 수 있다.

![전체 캔버스에서 인코딩한 문맥 중 마스크 위치의 토큰을 디코더에 전달하는 구조](/assets/img/posts/lazy-diffusion-transformer-for-interactive-image/figure4.jpg){: w="800" }
_그림 4. 선택된 문맥 토큰과 텍스트 프롬프트를 각 디노이징 스텝에 전달한다. 그림에서는 입력과 패치를 RGB로 나타냈으며, 모델은 잠재 공간에서 작동한다._

## 같은 위치의 노이즈와 문맥을 은닉 축에서 결합하기

$k=|\mathcal T_{\mathrm{hole}}|$라 두면 디코더의 확산 상태 $\mathcal X_{\mathrm{hole}}^t$에는 패치 토큰 $k$개가 있다. 텍스트 인페인팅에서는 이 위치들의 초기 상태를 표준 가우시안에서 뽑는다. 각 스텝에는 현재 상태, 시간 $t$, T5로 인코딩한 프롬프트 $\mathbf c$, 앞에서 계산한 문맥이 들어간다. 본문의 식 (4)를 구체화한 부록의 식 (6)은 문맥과 노이즈를 결합한 뒤 디코더 백본의 은닉 폭으로 투영하는 과정을 보여준다.

$$
\mathcal X_{\mathrm{hole}}^{t-1}
=\operatorname{DiT}\!\left(
  \operatorname{linear}\!\left(
    \mathcal X_{\mathrm{hole}}^t\oplus\mathcal T_{\mathrm{hole}}
  \right);
  t,\mathbf c
\right).
\tag{6}
$$

$\oplus$는 같은 패치 위치의 두 토큰을 은닉 축에서 이어 붙인다. 토큰마다 조건 벡터를 추가하므로 시퀀스 길이는 $k$로 유지된다. 문맥을 모은 순서와 노이즈 토큰에 부여한 위치 순서를 일치시켜야 각 노이즈 토큰에 해당 위치의 문맥이 들어간다. 식 (6)의 $t-1$은 한 번의 갱신을 나타내며, 실제 추론에서 호출하는 스텝 수는 샘플러 설정을 따른다.

텍스트 조건부 디코더는 PixArt-α의 공개 가중치로 공유 레이어를 초기화한다. 새 입력 투영은 초기화 시 노이즈 성분만 그대로 통과시킨다. 이 상태에서 전체 마스크를 주면 디코더가 모든 토큰을 처리하므로 PixArt-α와 같은 결과를 낸다. 문맥 인코더는 처음부터 학습하고, 두 모듈을 마스크 영역의 잠재 표현을 복원하는 Improved DDPM 목적함수로 공동 학습한다.

## 잠재 패치를 합성한 뒤 RGB 경계의 색을 맞추기

샘플링이 끝나면 최종 토큰을 선형 레이어로 잠재 패치에 매핑하고, 선택에 사용한 인덱스에 따라 격자로 되돌려 놓는다. 나머지 위치는 0으로 채워 부분 잠재 이미지 $\hat Z_{\mathrm{hole}}$을 얻는다. 원문 식 (5)의 마스크는 잠재 격자에서 적용되므로, 입력 해상도의 마스크와 구분해 $M_{\mathrm{lat}}$으로 쓴다.

$$
\hat Z=(1-M_{\mathrm{lat}})\odot Z
      +M_{\mathrm{lat}}\odot\hat Z_{\mathrm{hole}}.
\tag{5}
$$

첫 항은 보이는 영역의 입력 잠재값을, 둘째 항은 편집 영역의 생성 잠재값을 가져온다. 패치 선택용 $m_i$는 디코더에서 갱신할 토큰을 정하고, 합성용 $M_{\mathrm{lat}}$은 잠재 격자에서 교체할 위치를 정한다. 경계에 걸친 패치를 생성하더라도 같은 패치 안의 가시 영역에는 입력 잠재값을 유지할 수 있다.

합성 잠재값을 VAE로 디코딩하면 보이는 영역과 생성 영역 사이에 미세한 색 차이와 이음새가 생기는 경우가 있었다. 저자들은 VAE 디코딩 뒤 RGB 공간에서 푸아송 블렌딩(Poisson blending)을 적용했다. 부록의 비교에서 후처리에 평균 35 ms가 들었고, 기본 디코더를 800 ms가 걸리는 전용 잠재 디코더로 교체했을 때와 비슷한 경계 개선을 보였다.

![잠재 합성 후 남는 경계와 푸아송 블렌딩을 적용한 결과의 비교](/assets/img/posts/lazy-diffusion-transformer-for-interactive-image/figure10.jpg){: w="700" }
_그림 10. 기본 VAE 디코더, 전용 잠재 디코더, 푸아송 블렌딩을 적용한 결과의 경계를 비교한다._

## 10% 마스크의 속도 이득과 25%에서의 크롭 비교

텍스트 조건부 모델은 내부 이미지 2억 2천만 장을 사용해 $1024\times1024$ 해상도로 학습했다. 객체 단위 분할로 마스크를 만들고 BLIP-2로 객체별 캡션을 붙였다. 사용자의 거친 마스크를 모사하기 위해 마스크를 무작위로 팽창시켰다. NVIDIA A100 56대에서 전역 배치 224, AdamW, 학습률 $2\times10^{-5}$, 가중치 감쇠 $3\times10^{-2}$로 100,000회 갱신했다. 학습에서는 $T=1000$개의 확산 시간 스텝을 사용했다. 기본 추론 설정은 Improved DDPM 샘플러 50스텝과 분류기 없는 가이던스(classifier-free guidance) 4.5다.

저자들이 학습한 PixArt-α 기준선 가운데 RegenerateImage는 $1024\times1024$ 전체 캔버스를 처리하고, RegenerateCrop은 마스크 주변을 감싸는 정사각형 크롭을 $512\times512$로 맞춰 처리한다. 두 기준선은 잡음을 제거할 잠재값 4채널, 가려진 입력의 잠재값 4채널, 축소된 마스크 1채널을 결합하는 GLIDE 방식으로 인페인팅에 맞췄다. 두 기준선의 디코더 입력 크기는 고정돼 있다. LazyDiffusion의 디코더 입력 크기는 마스크가 덮는 패치 수에 따라 달라진다.

그림 5의 단일 A100 실험에서 마스크가 $1024\times1024$ 캔버스의 10%를 덮을 때 LazyDiffusion의 전체 실행 시간은 RegenerateImage의 약 10분의 1이었다. 이 실험에서 마스크 비율이 25% 미만일 때는 RegenerateCrop보다 빨랐고, 25%에서는 두 방법이 생성하는 픽셀 수와 실행 시간이 비슷했다. 더 큰 마스크에서는 RegenerateCrop이 빨랐지만, 낮은 해상도에서 생성한 크롭을 원래 크기로 확대하면서 선명도가 떨어질 수 있었다.

![마스크 비율에 따른 LazyDiffusion과 두 PixArt 기준선의 전체 실행 시간](/assets/img/posts/lazy-diffusion-transformer-for-interactive-image/figure5.png){: w="700" }
_그림 5. 마스크 비율별 실행 시간. 주황색 파선은 확대가 필요한 크롭 기준선의 구간을 표시한다._

LazyDiffusion 디코더의 단일 호출은 전체 마스크에서 374 ms, 10% 마스크에서 28 ms로 약 13.4배 차이가 났다. 문맥 인코더는 한 번 실행하는 데 73 ms가 들었다. 공통 구성요소인 VAE 인코더와 디코더에는 각각 97 ms와 176 ms, T5 인코더에는 21 ms가 들었다. 스텝 수가 늘면 디코더에서 절약한 시간이 누적되고, 문맥 인코딩의 일회성 비용이 전체 시간에서 차지하는 비중은 작아진다.

## 로컬 CLIPScore와 물체 사이의 일관성

논문은 OpenImages에서 무작위로 뽑은 10,000장에 대한 제로샷 결과를 보고한다. FID는 생성 이미지와 실제 이미지의 특징 분포 사이의 차이를 평가하며 낮을수록 좋다. 로컬 CLIPScore는 생성 물체 주변의 크롭과 물체를 설명하는 텍스트의 일치도를 평가하며 높을수록 좋다. SD2-crop과 SDXL은 아키텍처와 학습 데이터가 달라 참고값으로 제시됐다.

| 방법 | CLIPScore ↑ | FID ↓ |
| --- | ---: | ---: |
| SD2-crop | 0.21 | 6.95 |
| SDXL | 0.21 | 6.88 |
| RegenerateCrop | 0.19 | 9.35 |
| RegenerateImage | 0.19 | 7.38 |
| LazyDiffusion | 0.19 | 7.70 |

표 1에서 PixArt-α를 바탕으로 한 세 모델의 로컬 CLIPScore는 보고된 정밀도에서 같았다. LazyDiffusion의 FID는 전체 캔버스를 쓰는 기준선보다 높고, 크롭 기준선보다 낮았다. 정성 비교에서 햄버거 옆에 감자튀김을 추가하는 편집은 가까운 문맥만으로도 자연스러운 결과를 낼 수 있었다. 같은 빵이 늘어선 쟁반에서 빵 하나를 채울 때는 기존 빵의 형태와 외관을 맞춰야 한다. 이 경우 크롭 모델이 생성한 빵은 따로 보면 자연스러워도 전체 장면에는 어울리지 않는 경우가 있었다.

![마스크 입력과 네 기준선, LazyDiffusion의 인페인팅 결과 비교](/assets/img/posts/lazy-diffusion-transformer-for-interactive-image/figure7.jpg){: w="800" }
_그림 7. 왼쪽부터 마스크 입력, 크롭 재생성(SD2, PixArt-α), 전체 이미지 재생성(SDXL, PixArt-α), LazyDiffusion 결과다._

사용자 평가는 비슷한 물체가 여럿 있는 장면에서 그중 하나를 가린 사례로 구성했다. 참가자는 마스크를 적용한 입력과 프롬프트를 보고, LazyDiffusion과 기준선의 결과 중 전체 이미지가 더 좋아 보이는 쪽을 골랐다. 48명에게서 1,778건의 응답을 모았으며 LazyDiffusion 선택률은 RegenerateCrop 대비 81%, SD2-crop 대비 82.5%, RegenerateImage 대비 46.1%, SDXL 대비 48.5%였다.

부록의 초밥 예시에서 LazyDiffusion은 기존 초밥의 주황색 겉면과 참깨를 맞췄지만 속재료는 다르게 생성했다. 자동으로 만든 마스크와 프롬프트를 사용한 예시에서는 마스크 형태와 텍스트 지시가 충돌할 때 일부 지시가 누락됐다. 보라색 모자를 쓴 햄버거를 요청했을 때 햄버거만 생성된 사례가 이에 해당한다.

## 문맥 주입 방식에 따른 디코더 비용과 FID

부록의 구조 비교는 ImageNet의 $256\times256$ 무조건부 인페인팅에서 진행됐다. DeepFillV2 마스킹 프로토콜을 적용하고, ViT XL/2와 [DiT](/posts/dit/) XL/2를 바탕으로 인코더와 디코더를 학습했다. 모든 변형에 EDM 확산 정식화를 사용했으며, 학습 500,000회 동안 FID-50K를 추적했다. 표 2의 디코더 복잡도에서 $N$은 전체 패치 수, $k$는 마스크에 걸린 패치 수다.

| 디코더 복잡도 | 모델 | 레이어 수 | 은닉 차원 |
| --- | --- | ---: | ---: |
| $O(k^2)$ | Concat Hidden | 28 | 1152 |
| $O(k^2)$ | Weighted Sum | 28 | 1152 |
| $O(k^2)$ | Concat Length | 24 | 1024 |
| $O(k^2)$ | 압축 문맥 교차 어텐션 | 26 | 1152 |
| $O(Nk)$ | 전체 문맥 교차 어텐션 | 28 | 1152 |
| $O(N^2)$ | RegenerateImage | 28 | 1152 |

부록의 식 (7)에서 Concat Length는 생성 토큰 $k$개와 투영한 문맥 토큰 $k$개를 시퀀스 축으로 이어 길이 $2\,k$를 만든다. 식 (8)의 Weighted Sum은 같은 위치의 문맥을 투영하고 은닉 차원별 학습 가중치를 곱한 뒤 노이즈 토큰에 더한다. 압축 문맥 교차 어텐션은 첫 DiT 블록에서 선택된 문맥 토큰을 참조한다. 전체 문맥 교차 어텐션에서는 마스크에 걸린 생성 토큰이 문맥 토큰 $N$개를 참조한다. 저자들은 $O(k^2)$ 변형의 연산량을 비슷하게 맞추기 위해 일부 모델의 폭과 깊이를 조정했다. 그림 9(a)에서 전체 마스크를 처리할 때 Concat Hidden과 Weighted Sum의 연산량은 RegenerateImage에 가까웠다.

무조건부 실험의 학습 후반에는 생성 토큰마다 같은 위치의 문맥을 직접 주는 Concat Hidden과 Weighted Sum이 가장 낮은 FID를 보였다. 교차 어텐션끼리 비교해도 압축 문맥을 사용한 변형의 FID가 더 낮았다. 저자들은 일대일 대응이 디코더가 여러 문맥 토큰에서 관련 정보를 찾는 부담을 줄였을 가능성을 제시한다. 텍스트 조건부 실험에서는 표 1의 RegenerateImage가 LazyDiffusion보다 낮은 FID를 기록했다. 저자들은 주변 질감을 이어 가는 복원과 텍스트로 새 물체를 생성하는 편집에 필요한 문맥이 다를 수 있다고 설명한다.

![문맥 주입 방식의 마스크 비율별 FLOPs와 학습 중 FID 비교](/assets/img/posts/lazy-diffusion-transformer-for-interactive-image/figure9.png){: w="700" }
_그림 9. 위는 마스크 비율에 따른 연산량, 아래는 학습 단계별 FID-50K다. 실선은 압축 문맥을 사용하는 변형, 파선은 전체 문맥을 쓰는 변형이다._

## 연속 편집에서 문맥을 재사용하는 조건

문맥 인코더의 입력은 현재 캔버스와 마스크다. 두 입력을 유지한 채 프롬프트나 초기 노이즈만 바꿔 여러 결과를 생성하면 인코딩한 문맥을 재사용할 수 있다. 편집 결과를 캔버스에 반영하고 새 마스크를 적용하면 새 입력으로 문맥을 다시 계산한다.

그림 1은 $1024\times1024$ 빈 캔버스를 편집마다 20스텝으로 채운 예시다. 하늘, 산맥, 풀밭을 순서대로 그린 뒤 같은 위치에서 다른 동물을 생성했다. 마지막 두 패널은 같은 7% 마스크에서 가젤과 새끼 사자를 각각 0.96초, 0.89초에 생성한 결과다.

![하늘과 산맥, 풀밭을 차례로 채우고 같은 위치에서 두 동물을 생성한 예시](/assets/img/posts/lazy-diffusion-transformer-for-interactive-image/figure1.jpg){: w="800" }
_그림 1. 각 패널에 프롬프트, 마스크 비율, 실행 시간이 표시돼 있다._

색 스케치로 편집을 유도한 예시에서는 SDEdit과 같이 스케치가 있는 입력에 일부 노이즈를 추가한 상태에서 디노이징을 시작한다. 마스크가 편집 범위를 지정하고, 스케치는 그 안에 생성할 물체의 색과 형태에 대한 단서를 제공한다.

매우 높은 해상도에서는 문맥 인코더도 병목이 될 수 있다. 편집당 한 번 실행되지만 편집 영역이 작아도 전체 패치를 처리하며, 자기 어텐션의 계산량은 입력 토큰 수의 제곱에 비례해 증가한다.
