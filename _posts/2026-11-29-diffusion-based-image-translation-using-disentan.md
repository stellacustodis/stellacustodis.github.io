---
title: "DIFFUSION-BASED IMAGE TRANSLATION USING DISENTANGLED STYLE AND CONTENT REPRESENTATION"
seo_title: "DiffuseIT 논문 리뷰: 스타일과 내용을 분리한 이미지 변환"
date: 2026-11-29 22:51:02 +0900
permalink: /posts/diffusion-based-image-translation-using-disentan/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-translation, vision-transformer, clip]
description: "DiffuseIT는 DINO ViT의 패치 키로 원본 구조를 보존하고, CLIP이나 참조 이미지의 [CLS] 표현으로 목표 외형을 유도한다. 두 가이던스가 DDPM 역스텝에 들어가는 방식과 구조 보존·외형 변화 사이의 절충을 살펴본다."
related: [ddpm, diffusionclip, diffusion-models-beat-gans]
paper:
  authors: "Gihyun Kwon, Jong Chul Ye"
  venue: "ICLR 2023"
  presentation: "Poster"
  institutions: ["KAIST"]
  arxiv: "https://arxiv.org/abs/2209.15264v2"
  code: "https://github.com/anon294384/DiffuseIT"
---

## 소스에 노이즈를 더하고 복원 추정치에서 손실을 계산한다

사진 속 동물의 종을 바꾸는 작업에서는 얼굴의 방향과 배치를 유지하면서 외형을 바꿔야 한다. DiffuseIT는 DINO로 사전학습한 비전 트랜스포머(Vision Transformer, ViT)의 어텐션 키를 소스 구조를 유지하는 데 쓰고, CLIP 임베딩이나 참조 이미지의 `[CLS]` 토큰을 목표 외형에 가까워지는 데 쓴다. 사전학습한 무조건부 확산 모델의 가중치를 고정한 채 역확산(reverse diffusion)의 각 상태를 손실의 기울기로 보정한다.

입력과 정답 이미지가 짝지어진 조건부 확산 모델은 학습에서 두 도메인 사이의 대응을 이용한다. 계절이나 동물의 종을 바꾸는 작업에서는 그런 쌍을 모으기 어렵다. [DiffusionCLIP](/posts/diffusionclip/)은 DDIM과 픽셀 단위 규제를 쓰고, 새 목표 도메인에 맞춰 확산 모델을 미세조정한다. 픽셀 단위 규제의 가중치가 크면 외형 변화가 제한되고, 작으면 배치까지 달라질 수 있다.

DiffuseIT의 기반은 [잡음 제거 확산 확률 모델(DDPM)](/posts/ddpm/)이다. $x_0$는 깨끗한 이미지, $x_t$는 시점 $t$의 잡음 섞인 이미지, $\beta_t$는 순방향 전이의 잡음 분산이다. $\alpha_t=1-\beta_t$와 $\bar\alpha_t=\prod_{s=1}^{t}\alpha_s$를 쓰면, 식 (2)는 $x_0$에서 원하는 시점의 이미지를 한 번에 샘플링하는 식이 된다.

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
$$

$\sqrt{\bar\alpha_t}$는 이미지 신호의 계수이고, $\sqrt{1-\bar\alpha_t}$는 잡음의 계수다. 식 (5)는 모델 $\epsilon_\theta(x_t,t)$가 이때 넣은 잡음 $\epsilon$을 예측하도록 제곱오차의 기댓값을 최소화한다. DiffuseIT는 식 (2)에 소스 이미지 $x_{\rm src}$와 시작 시점 $T$를 대입해 $x_T$를 만든다.

식 (2)를 $x_0$에 대해 풀면 $x_t$에서 잡음 성분을 빼고 남은 신호를 $\sqrt{\bar\alpha_t}$로 나누게 된다. 여기에 실제 잡음 대신 모델의 예측값을 넣으면, 논문이 식 (10)에서 사용하는 깨끗한 이미지의 추정치를 얻는다.

$$
\hat x_0(x_t)
=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}
{\sqrt{\bar\alpha_t}}.
$$

식 (8)의 $x'_{t-1}$은 다음 역확산 상태의 후보다. 잡음 예측값으로 계산한 역전이 평균에 표준 가우시안에서 새로 뽑은 잡음 $z$를 표준편차 $\sigma_t$만큼 더한다. 매니폴드 제약 그래디언트(manifold constrained gradient, MCG)를 적용하는 식 (9)는 이 후보에서 전체 손실의 $x_t$에 대한 기울기를 뺀다.

$$
\begin{aligned}
x'_{t-1}&=\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right)+\sigma_t z,\\
x_{t-1}&=x'_{t-1}-\nabla_{x_t}\ell_{\rm total}\bigl(\hat x_0(x_t)\bigr).
\end{aligned}
$$

손실의 평가점은 $\hat x_0(x_t)$이고 미분 변수는 $x_t$다. 연쇄법칙에 따라 복원 추정치에서 구한 손실 기울기는 $\hat x_0$의 $x_t$에 대한 미분을 거친다. 확산 모델의 가중치를 고정하더라도 복원 추정치와 $x_t$ 사이의 미분 경로는 유지해야 이 보정을 계산할 수 있다.

## 패치 사이의 관계와 같은 위치의 키를 함께 맞춘다

Splicing ViT는 DINO ViT의 중간 어텐션 키를 구조 표현으로, 마지막 층의 `[CLS]` 분류 토큰을 의미적 외형의 표현으로 사용했다. DiffuseIT는 이 표현을 역확산 과정에 가져온다. 아래에서 $x$는 현재 복원 추정치 $\hat x_0(x_t)$이며, $k_i^l(x)$는 ViT의 $l$번째 멀티헤드 셀프 어텐션 층에서 이미지 $x$의 $i$번째 패치 위치에 대응하는 키다.

식 (11)은 한 이미지 안에서 패치 키 쌍의 코사인 유사도를 모아 자기유사도 행렬을 만든다. 행과 열은 각각 패치 위치에 대응하고, 손실은 소스와 복원 추정치의 행렬 차이에 대한 프로베니우스 노름이다.

$$
[S^l(x)]_{ij}=\cos\bigl(k_i^l(x),k_j^l(x)\bigr),\qquad
\ell_{\rm ssim}(x_{\rm src},x)=\|S^l(x_{\rm src})-S^l(x)\|_F.
$$

자기유사도 손실은 각 이미지 내부에서 패치들이 맺는 관계를 맞춘다. 저자들은 DDPM에서 이 항만 사용했을 때 구조 규제가 약하다고 관찰했다. 그래서 복원 추정치의 패치를 소스의 같은 위치에 직접 대응시키는 패치 대조 손실을 추가했다. $a_{ij}=\operatorname{sim}(k_i^l(x),k_j^l(x_{\rm src}))/\tau$는 두 키의 코사인 유사도를 온도 $\tau$로 나눈 점수다. 식 (12)의 분모에 빠진 양성항의 닫는 괄호를 보완해 양성항과 음성항의 합을 쓰면 다음과 같다.

$$
\ell_{\rm cont}(x_{\rm src},x)
=-\sum_i\log
\frac{\exp(a_{ii})}{\exp(a_{ii})+\sum_{j\ne i}\exp(a_{ij})}.
$$

분자의 양성 쌍은 같은 패치 위치 $(i,i)$다. 분모에는 이 양성 쌍과 소스의 다른 위치에서 가져온 음성 쌍이 함께 들어간다. 손실을 최소화하면 복원 추정치의 $i$번째 키와 소스의 같은 위치 키 사이의 유사도가 다른 위치 키와의 유사도에 비해 높아진다. 실험에서는 11번째 층의 키를 사용했다.

## 텍스트는 CLIP의 목표 벡터를 만들고 참조 이미지는 `[CLS]`를 제공한다

기존 CLIP 유도는 식 (13)처럼 목표 텍스트 임베딩과 현재 이미지 임베딩의 유사도를 높인다. DiffuseIT에서는 목표 텍스트 $d_{\rm trg}$에 소스 텍스트 $d_{\rm src}$와 소스 이미지 $x_{\rm src}$를 함께 사용한다. $E_T$와 $E_I$를 각각 CLIP의 텍스트와 이미지 인코더라 하면, 식 (14)와 (15)는 다음의 방향성 손실을 정의한다.

$$
\begin{aligned}
v_{\rm trg}
&=E_T(d_{\rm trg})+\lambda_i E_I(x_{\rm src})-\lambda_s E_T(d_{\rm src}),\\
v_{\rm src}&=E_I(\operatorname{aug}(x)),\\
\ell_{\rm CLIP}(x;d_{\rm trg},x_{\rm src},d_{\rm src})
&=-\operatorname{sim}(v_{\rm trg},v_{\rm src}).
\end{aligned}
$$

목표 벡터에는 소스 이미지 정보를 반영하는 항과 소스 도메인을 묘사한 텍스트의 영향을 줄이는 항이 들어간다. 실험에서 두 계수는 $\lambda_i=0.2$, $\lambda_s=0.4$였다. $\operatorname{aug}$는 CLIP 유도에서 생기는 인공물을 줄이기 위한 이미지 증강이다. 저자들은 기하 증강과 잡음 증강을 적용하고, RN50, RN50x4, ViT-B/32, RN50x16, ViT-B/16에서 얻은 임베딩을 이어 붙여 사용했다.

목표가 참조 이미지 $x_{\rm trg}$일 때는 DINO ViT 마지막 층 $L$의 `[CLS]` 토큰 $e^L_{[{\rm CLS}]}$을 비교한다. 식 (16)에서 첫 항은 의미적 외형을 맞추고, 두 번째 항은 전체 색조의 어긋남을 줄이기 위한 픽셀 거리다.

$$
\ell_{\rm sty}(x_{\rm trg},x)=
\|e^L_{[{\rm CLS}]}(x_{\rm trg})-e^L_{[{\rm CLS}]}(x)\|_2
+\lambda_{\rm mse}\|x_{\rm trg}-x\|_2.
$$

이미지 조건 실험에서는 $\lambda_{\rm mse}=1.5$를 썼다. 그림 11에서 픽셀 거리 항을 뺀 결과도 목표 이미지의 의미적 특성을 반영했지만, 전체 색조는 참조 이미지와 덜 일치했다. ViT와 CLIP에 넣는 이미지는 손실 계산 전에 $224\times224$로 조정했다.

![픽셀 거리 항의 유무에 따른 이미지 조건 변환 비교](/assets/img/posts/diffusion-based-image-translation-using-disentan/figure11.jpg){: w="700" }
_그림 11. 소스, 참조 이미지, 전체 설정, 픽셀 거리 항을 뺀 설정의 출력._

## 연속한 복원 결과의 의미를 벌리고 시작 상태를 다시 샘플링한다

저자들은 목표 조건을 향하는 손실을 적용해도 원하는 외형에 도달하기까지 많은 역스텝이 필요한 경우를 관찰했다. 의미 발산(semantic divergence) 손실은 연속한 두 복원 추정치를 비교한다. 식 (17)에서 $t$는 현재 시점이고 $t+1$은 시간이 감소하는 역확산 순서에서 직전 시점이다. 손실은 각 복원 추정치의 마지막 층 `[CLS]` 토큰 사이 거리의 음수다.

$$
\ell_{\rm sem}(x_t;x_{t+1})
=-\|e^L_{[{\rm CLS}]}(\hat x_0(x_t))-
e^L_{[{\rm CLS}]}(\hat x_0(x_{t+1}))\|_2.
$$

이 항을 최소화하는 방향은 연속 스텝의 `[CLS]` 표현을 멀어지게 한다. 목표 조건을 향하는 방향은 $\ell_{\rm CLIP}$ 또는 $\ell_{\rm sty}$가 제공한다. 저자들은 발산 대상을 픽셀이나 지각적 특징 거리로 바꿨을 때 구조가 손상되는 사례를 관찰했다.

텍스트 조건의 전체 손실은 식 (18)이다. 이미지 조건에서는 세 번째 항을 $\lambda_3\ell_{\rm sty}$로 교체한다. $\ell_{\rm rng}$는 불규칙한 역확산 스텝을 억제하기 위한 규제 항이다. 실험에서 가중치 $(\lambda_1,\lambda_2,\lambda_3,\lambda_4,\lambda_5)$는 $(200,100,2000,1000,200)$이었다.

$$
\ell_{\rm total}=
\lambda_1\ell_{\rm cont}+\lambda_2\ell_{\rm ssim}
+\lambda_3\ell_{\rm CLIP}+\lambda_4\ell_{\rm sem}
+\lambda_5\ell_{\rm rng}.
$$

초기 재샘플링은 시점 $T$에서 손실로 보정한 역스텝을 밟고, 순방향으로 한 스텝 확산해 다시 $T$로 돌아오는 절차다. 이 왕복을 $N$회 반복한 뒤 갱신된 $x_T$에서 역확산을 이어 간다. 초기 왕복의 역스텝도 추론 비용에 포함된다. 저자들은 이렇게 시작 상태를 조정하면 이후 변환에 필요한 역스텝 수를 줄일 수 있었다고 보고했다.

부록 A.1에서 텍스트 조건은 100스텝 중 처음 40스텝을 건너뛰고 재샘플링 10회를 더해 총 70회를 사용했다. 이미지 조건은 200스텝 중 처음 80스텝을 건너뛰고 재샘플링 10회를 더해 총 130회를 사용했다. 본문 §4.1은 모든 실험의 역스텝 수를 총 70회로 서술해 이미지 조건의 반복 수를 부록 A.1과 다르게 보고한다.

## Animals와 Landscapes에서 목표 반영과 원본 유지가 갈리는 지점

DiffuseIT의 주 실험은 $256\times256$ ImageNet 이미지로 사전학습한 무조건부 확산 백본을 사용했다. Animals는 원래 21개 범주에서 저자들이 얼굴 형상의 차이가 크다고 본 범주를 제외해 동물 얼굴 14개 범주를 남겼다. 표 1의 Animals 정량 점수는 이 선별 데이터에 해당한다. Landscapes에서는 7개 범주에서 소스 이미지 8장씩을 골라 각각 나머지 범주로 변환한 결과 336장을 평가했다. 정량 비교에서는 정성 결과에 사용한 초기 손실 기반 재시작을 껐다.

저자들은 생성 표본 수가 적을 때 기본 FID가 불안정하다는 관찰을 바탕으로 단순화된 FID인 SFID를 사용했다. CSFID는 변환 결과의 SFID를 목표 클래스별로 측정하는 지표다. LPIPS는 소스와 출력 사이의 평균 지각 거리다. 사용자 평가에서는 13개 텍스트 조건에서 생성한 결과 130장 중 65장을 무작위로 골랐다. 참가자 30명은 텍스트 일치도, 사실성, 내용 보존을 각각 1~5점으로 평가했다.

| 방법 | Animals SFID ↓ | Animals CSFID ↓ | Animals LPIPS ↓ | Landscapes SFID ↓ | Landscapes CSFID ↓ | Landscapes LPIPS ↓ | 텍스트 일치도 ↑ | 사실성 ↑ | 내용 보존 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VQGAN-CLIP | 30.01 | 65.51 | 0.462 | 33.31 | 82.92 | 0.571 | 2.78 | 2.05 | 2.16 |
| CLIP-GD | 12.50 | 53.05 | 0.468 | 18.13 | 62.19 | 0.458 | 2.61 | 2.24 | 2.28 |
| DiffusionCLIP | 25.09 | 66.50 | 0.379 | 29.85 | 76.29 | 0.568 | 2.50 | 2.54 | 3.06 |
| FlexIT | 32.71 | 57.87 | 0.215 | 18.04 | 60.04 | 0.243 | 2.22 | 3.15 | 3.89 |
| DiffuseIT | 9.98 | 41.07 | 0.372 | 16.86 | 54.48 | 0.417 | 3.68 | 4.28 | 4.11 |

_표 1. 텍스트 조건 변환의 데이터셋별 자동 지표와 사용자 평가 점수._

DiffuseIT는 두 데이터셋에서 SFID와 CSFID가 가장 낮았고, 사용자 평가 세 항목에서 가장 높은 점수를 받았다. 두 데이터셋의 LPIPS가 가장 낮은 방법은 FlexIT였으며, DiffuseIT는 두 번째였다. 그림 4에서 FlexIT가 사막을 초지로 바꾼 결과에는 모래언덕의 외형이 많이 남아 있다. 낮은 LPIPS는 소스와의 지각적 차이가 작음을 나타내므로 목표 외형이 반영됐는지는 별도로 살펴야 한다.

![동물 외형을 바꾸는 텍스트 조건 변환 예시](/assets/img/posts/diffusion-based-image-translation-using-disentan/figure3.jpg){: w="700" }
_그림 3. 각 방법이 소스 얼굴의 배치와 목표 동물의 외형을 반영한 결과. 정성 예시에는 표 1의 평가 범위 밖인 새도 포함된다._

![풍경의 텍스트 조건 변환 비교](/assets/img/posts/diffusion-based-image-translation-using-disentan/figure4.jpg){: w="700" }
_그림 4. 목표 풍경의 외형과 소스에서 이어지는 장면 구성을 비교한다._

ADE20K로 사전학습한 분할 모델을 이용한 추가 비교에서도 비슷한 양상이 나타났다. 저자들이 제시한 예에서 FlexIT의 분할 지도는 소스에 가까웠고 외형 변화는 약했다. DiffuseIT에서는 목표 외형이 나타나면서도 소스와 유사한 분할 배치가 남았다.

## 참조 이미지의 스타일 점수와 장당 추론 시간

단일 이미지 조건 실험은 동물 얼굴에 AFHQ, 자연 풍경에 Landscapes 이미지를 사용했다. 자연 풍경의 이미지 조건 변환에는 출력의 색 분포를 목표 이미지에 맞추는 처리도 적용했다. 사용자 평가에서는 8가지 이미지 조건으로 40장의 결과를 만들고 스타일 일치도, 사실성, 내용 보존을 1~5점 척도로 평가했다.

| 방법 | 스타일 일치도 ↑ | 사실성 ↑ | 내용 보존 ↑ |
|---|---:|---:|---:|
| SANet | 2.75 | 4.08 | 4.37 |
| WCT2 | 2.59 | 4.64 | 4.90 |
| STROTSS | 3.92 | 2.91 | 3.17 |
| Splicing ViT | 3.50 | 2.08 | 2.15 |
| DiffuseIT | 4.23 | 4.25 | 4.51 |

_표 2. 참조 이미지 조건의 사용자 평가 점수._

DiffuseIT는 스타일 일치도에서 1위, 사실성과 내용 보존에서 2위였다. WCT2는 사실성과 내용 보존 점수가 가장 높고 스타일 일치도는 가장 낮았다. 그림 5의 개와 표범 예시에서 WCT2의 출력은 색이 달라지면서도 소스인 개의 외형을 상당 부분 유지했다.

![참조 이미지 조건의 DiffuseIT와 비교 모델 결과](/assets/img/posts/diffusion-based-image-translation-using-disentan/figure5.jpg){: w="700" }
_그림 5. 동물 얼굴과 자연 풍경에서 소스 구조와 참조 이미지의 외형을 결합한 결과._

| 방법 | 이미지 한 장 변환 시간 |
|---|---:|
| DiffuseIT | 37초 |
| Splicing ViT | 25분 30초 |
| STROTSS | 53초 |
| WCT2 | 0.18초 |
| SANet | 0.12초 |

_표 4. 부록 E에서 동일한 하드웨어·소프트웨어 환경의 단일 RTX 3090으로 측정한 $256\times256$ 참조 이미지 조건의 장당 변환 시간._

이 비교에서 DDPM 역스텝을 반복하는 DiffuseIT는 이미지마다 U-Net을 최적화하는 Splicing ViT와 텍스처 매칭을 수행하는 STROTSS보다 빨랐다. 사전학습한 네트워크의 한 번의 순전파로 결과를 내는 WCT2와 SANet은 DiffuseIT보다 빨랐다.

## 패치 대조 손실을 제거했을 때의 구조 손상

Animals의 텍스트 조건 절제 실험은 목표 클래스의 분포에 가까워진 결과가 개별 소스의 구조를 얼마나 유지하는지 함께 평가한다.

| 설정 | SFID ↓ | CSFID ↓ | LPIPS ↓ |
|---|---:|---:|---:|
| (g) DINO ViT를 VGG16으로 교체 | 9.72 | 43.08 | 0.518 |
| (f) 재샘플링 제거 | 11.88 | 59.09 | 0.316 |
| (e) $\ell_{\rm sem}$을 픽셀 $\ell_2$ 거리 최대화로 교체 | 13.18 | 49.47 | 0.324 |
| (d) $\ell_{\rm cont}$를 LPIPS 손실로 교체 | 11.15 | 58.67 | 0.400 |
| (c) $\ell_{\rm cont}$ 제거 | 9.90 | 33.07 | 0.477 |
| (b) $\ell_{\rm sem}$ 제거 | 15.00 | 53.43 | 0.347 |
| (a) 전체 설정 | 9.98 | 41.07 | 0.372 |

_표 3. Animals의 구성 요소별 정량 비교. 설정 기호는 그림 6의 열과 같다._

자기유사도 손실을 유지한 채 패치 대조 손실 $\ell_{\rm cont}$를 제거하면 CSFID는 낮아지고 LPIPS는 높아졌다. 그림 6의 (c)에서는 정면을 보던 사자가 측면을 보이는 호랑이로 바뀌었다. 패치 대조 손실을 LPIPS 손실로 바꾼 사례에는 소스의 대략적인 배치가 남았다. DINO ViT를 VGG16으로 교체한 설정은 SFID가 가장 낮고 LPIPS가 가장 높았다. 저자들은 이 설정의 결과에서 구조 왜곡과 인공물을 관찰했다.

의미 발산 손실이나 재샘플링을 빼면 SFID와 CSFID가 모두 높아졌다. 정성 사례에서는 소스의 외형이 남거나 목표 의미가 충분히 반영되지 않았다. 의미 발산 손실을 픽셀 $\ell_2$ 거리 최대화로 교체하면 의미 발산을 제거한 설정보다 두 FID 계열 점수는 낮아졌지만 출력에는 인공물이 나타났다.

![전체 설정과 손실, 재샘플링, 특징 추출기를 바꾼 Animals 변환 예시](/assets/img/posts/diffusion-based-image-translation-using-disentan/figure6.jpg){: w="800" }
_그림 6. 사자에서 호랑이로, 돼지에서 사슴으로 변환할 때 각 구성 요소를 바꾼 결과._

ViT 기반 손실을 SANet에 옮긴 부록 실험에서는 기존 손실을 $\ell_{\rm cont}$와 $\ell_{\rm sty}$로 대체했을 때 학습이 원활하지 않았다. 기존 VGG 기반 손실에 ViT 기반 손실을 함께 사용하자 기본 SANet보다 복잡한 텍스처가 나타났지만, 저자들이 제시한 예에서는 의미적 외형 변환이 여전히 제한적이었다.

## 화풍과 얼굴로의 확장, 건물에서 호랑이로의 실패

저자들은 텍스트를 바꾸거나 회화를 참조 이미지로 넣어 화풍 변환을 시연했다. 사람 얼굴 실험에서는 FFHQ로 사전학습한 확산 백본을 사용했다. 얼굴의 신원을 보존하기 위해 소스와 복원 추정치 사이의 ArcFace 기반 손실을 가중치 100으로 추가했다.

소스와 목표의 의미적 거리가 큰 경우에는 변환이 실패할 수 있다. 그림 12에서 건물을 호랑이로 바꾸라는 텍스트를 적용하자 줄무늬가 나타났지만 건물의 윤곽이 남았다. 저자들은 CLIP의 텍스트·이미지 임베딩 정렬이 부정확할 가능성을 원인으로 제안했다. 생성 품질이 사전학습한 확산 모델의 품질에 크게 의존한다는 점도 한계로 밝혔다.

![텍스트와 참조 이미지 조건에서 의미적 변환에 실패한 사례](/assets/img/posts/diffusion-based-image-translation-using-disentan/figure12.jpg){: w="700" }
_그림 12. 건물에서 호랑이로의 텍스트 조건 변환과 서로 다른 대상 사이의 참조 이미지 조건 변환에서 소스의 외형이 강하게 남은 사례._
