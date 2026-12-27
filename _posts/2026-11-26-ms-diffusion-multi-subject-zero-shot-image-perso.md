---
title: "MS-DIFFUSION: MULTI-SUBJECT ZERO-SHOT IMAGE PERSONALIZATION WITH LAYOUT GUIDANCE"
seo_title: "MS-Diffusion 논문 리뷰: 여러 피사체를 배치하는 제로샷 개인화"
date: 2026-11-26 15:20:14 +0900
permalink: /posts/ms-diffusion-multi-subject-zero-shot-image-perso/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-personalization, cross-attention, layout-guidance]
description: "MS-Diffusion은 피사체별 참조 이미지와 목표 상자를 이용해 여러 피사체를 한 장면에 배치한다. 그라운딩 리샘플러와 이미지 교차 어텐션 마스크의 역할을 설명하고, DreamBench와 MS-Bench에서 이미지 유사도와 프롬프트 충실도를 비교한다."
related: [ldm]
paper:
  authors: "Xierui Wang, Siming Fu, Qihan Huang, Wanggui He, Hao Jiang"
  venue: "ICLR 2025"
  presentation: "Poster"
  institutions: ["Alibaba Group", "Zhejiang University"]
  url: "https://MS-Diffusion.github.io"
---

## 여러 참조 이미지의 누락·과잉 제어·충돌

MS-Diffusion은 여러 참조 이미지의 피사체를 한 장면에 배치하는 제로샷 이미지 개인화(zero-shot image personalization) 방법이다. 프롬프트와 함께 피사체마다 참조 이미지, 개체명, 생성 이미지에서의 목표 바운딩 박스(bounding box)를 입력으로 받는다. 추가한 이미지 조건 모듈을 학습할 때는 기본 확산 모델의 가중치를 고정한다. 추론에서는 새 피사체마다 별도의 미세조정 없이 참조 이미지로 외형을 지정한다.

[DreamBooth](/posts/dreambooth/)와 [Textual Inversion](/posts/image-is-worth-one-word-personalizing-text-to-im/)은 개별 피사체의 시각 개념을 텍스트 식별자와 연결하기 위해 피사체별 최적화를 수행한다. IP-Adapter는 참조 이미지를 별도의 어텐션 조건으로 투영해 추론 시 새 피사체를 지정할 수 있게 했다. 논문의 표 1에서 λ-ECLIPSE와 SSR-Encoder는 여러 피사체를 함께 참조하며, MS-Diffusion은 여기에 피사체별 목표 영역을 입력받는 기능을 더한다.

그림 2의 개와 고양이 예시에서 저자들은 세 가지 실패를 구분한다. 피사체 누락(subject neglect)은 요청한 피사체가 빠지는 경우다. 피사체 과잉 제어(subject overcontrol)는 참조 이미지 조건이 배경처럼 피사체 밖의 영역에까지 영향을 주어 프롬프트를 따르기 어려워지는 경우다. 피사체 간 충돌(subject-subject conflict)은 여러 참조의 특징이 섞여 각 피사체의 외형이 흐려지는 경우다. 텍스트 교차 어텐션(cross-attention)을 조정하면 장면 배치를 통해 이미지 조건에 간접적으로 영향을 줄 수 있다. MS-Diffusion은 이미지 교차 어텐션에 상자 마스크를 적용해 각 참조가 작용하는 영역을 직접 제한한다.

![개와 고양이 장면에서의 피사체 누락, 과잉 제어, 피사체 간 충돌 예시](/assets/img/posts/ms-diffusion-multi-subject-zero-shot-image-perso/figure2.jpg){: w="800" }
_그림 2. 해변에 있는 개와 고양이를 요청했을 때 나타나는 세 가지 실패 유형과 MS-Diffusion의 생성 결과._

## 참조 프레임에서 외형을, 목표 프레임에서 배치를 얻는다

한 이미지에서 피사체를 오려 내고 같은 이미지를 복원하도록 학습하면 참조 이미지의 포즈와 구도까지 복제하는 경향이 생길 수 있다. MS-Diffusion은 같은 영상에서 두 프레임을 뽑아 참조와 생성 목표로 나눈다. 같은 피사체가 서로 다른 각도나 포즈로 등장할 때, 한 프레임의 외형을 조건으로 다른 프레임의 장면을 학습할 수 있다.

두 프레임에 BLIP-2로 캡션을 붙이고 개체명 인식(named entity recognition, NER)으로 개체를 뽑는다. Grounding DINO가 개체의 상자를 검출하면, 참조 프레임에서는 그 상자를 SAM에 넣어 피사체를 분리한다. 프레임 간 대응은 개체 이미지 임베딩에 헝가리안 알고리즘(Hungarian algorithm)을 적용해 찾는다. 학습 조건에 들어가는 개체명과 상자는 **목표 프레임**에서 가져온다. 대응을 찾지 못한 목표 피사체는 목표 프레임의 해당 부분을 참조로 사용한다. 크기나 비율이 극단적인 피사체를 걸러 낸 뒤 샘플당 최대 네 피사체를 쓰고, 네 개 미만이면 패딩한다.

![두 영상 프레임에서 참조 피사체와 목표 개체명 및 목표 상자를 구성하는 과정](/assets/img/posts/ms-diffusion-multi-subject-zero-shot-image-perso/figure7.jpg){: w="700" }
_그림 7. 참조 프레임에서 분리한 모자, 셔츠, 청바지를 목표 프레임의 개체명 및 상자에 연결하는 학습 데이터 구성._

## SDXL의 노이즈 예측에 이미지 조건을 더한다

목표 이미지를 변분 오토인코더(variational autoencoder, [VAE](/posts/auto-encoding-variational-bayes/))로 부호화한 잠재 표현을 $z$, 시점 $t$에서 노이즈가 섞인 표현을 $z_t$로 둔다. $c_t$는 프롬프트의 텍스트 조건이고 $c_i$는 참조 이미지에서 만든 시각 조건이다. 식 (1)의 $c$는 기대값에 포함되는 조건을 가리킨다. $t$는 정해진 범위에서 균일하게 뽑고, 주입하는 노이즈는 $\epsilon\sim\mathcal N(0,I)$를 따른다. 논문은 이 목적함수를 [SDXL](/posts/sdxl-improving-latent-diffusion-models-for-high/)에 적용하며, 식에서는 SDXL의 추가 조건을 생략한다.

$$
\mathcal L_{\mathrm{IP}}
=
\mathbb E_{z,c,\epsilon,t}
\left[
\left\|
\epsilon-\epsilon_\theta(z_t\mid c_t,c_i,t)
\right\|_2^2
\right].
\tag{1}
$$

학습은 모델의 노이즈 예측 $\epsilon_\theta$와 실제로 주입한 노이즈 $\epsilon$ 사이의 제곱 오차를 줄인다. 두 조건은 U-Net의 교차 어텐션에 들어간다. 식 (2)에서 $z$는 해당 층의 잠재 특징을 가리키며, 이를 투영한 쿼리 $Q=zW_q$는 이미지와 텍스트 경로가 공유한다. 키와 값은 경로별로 투영한다. 이미지 경로는 $K_i=c_iW_k^i,\ V_i=c_iW_v^i$, 텍스트 경로는 $K_t=c_tW_k^t,\ V_t=c_tW_v^t$를 사용한다.

$$
\begin{aligned}
\operatorname{Attn}(Q,K_i,K_t,V_i,V_t)
&=\gamma z_{\mathrm{img}}+z_{\mathrm{txt}}\\
&=\gamma\,\operatorname{Softmax}
 \left(\frac{QK_i^\top}{\sqrt d}\right)V_i
 +\operatorname{Softmax}
 \left(\frac{QK_t^\top}{\sqrt d}\right)V_t.
\end{aligned}
\tag{2}
$$

쿼리 위치가 $P$개이고 조건 경로 $s\in\{i,t\}$의 토큰이 $L_s$개라면 점수 행렬 $QK_s^\top$의 크기는 $P\times L_s$다. $d$는 키 벡터의 차원이다. 소프트맥스는 쿼리 위치마다 해당 경로의 키 축을 따라 가중치를 정규화한다. 이미지와 텍스트의 가중치 분포는 별도로 계산되며, $\gamma$는 두 출력을 더할 때 이미지 경로의 기여를 조절한다. MS-Diffusion은 이 구조에서 $c_i$를 만드는 방식과 $z_{\mathrm{img}}$를 계산하는 방식을 바꾼다.

![이미지와 텍스트 조건이 U-Net에 들어가는 경로와 그라운딩 리샘플러 및 다중 피사체 교차 어텐션의 구조](/assets/img/posts/ms-diffusion-multi-subject-zero-shot-image-perso/figure3.jpg){: w="800" }
_그림 3. 그라운딩 리샘플러가 피사체별 시각 토큰을 구성한다. 오른쪽 아래는 배경 마스크의 보수 $1-M_{\mathrm{bg}}$와 개·고양이의 어텐션 맵 $A_{\mathrm{dog}}$, $A_{\mathrm{cat}}$를 표시한다._

## 그라운딩 토큰으로 피사체별 시각 특징을 읽는다

이미지 인코더의 풀링 출력을 쓰면 세부 특징 일부가 사라질 수 있다. 그라운딩 리샘플러(grounding resampler)는 학습 가능한 쿼리 토큰 $f_q$를 통해 피사체 이미지의 특징 토큰 $f_i$에서 정보를 읽는다. 식 (3)에서 $[f_i,f_q]$는 토큰 축을 따라 연결한 시퀀스이며, $Q(\cdot)$, $K(\cdot)$, $V(\cdot)$는 리샘플러 안의 투영이다. 여기서 $d$는 이 어텐션의 키 차원이다.

$$
\operatorname{RSAttn}
=
\operatorname{Softmax}\left(
\frac{Q(f_q)K([f_i,f_q])^\top}{\sqrt d}
\right)V([f_i,f_q]).
\tag{3}
$$

식 (3)에서 이미지 특징과 쿼리 토큰은 모두 키와 값의 입력이 된다. 이미지 특징이 $L$개이고 쿼리 토큰이 $n_t$개라면 점수 행렬은 $n_t\times(L+n_t)$다. 각 쿼리가 연결된 시퀀스에서 특징을 모으므로 출력에는 쿼리당 하나씩 $n_t$개의 토큰이 남는다. 리샘플러는 이러한 어텐션과 순전파 신경망(feed-forward network, FFN)을 사용한다.

MS-Diffusion은 개체명의 텍스트 임베딩과 목표 상자의 푸리에 임베딩(Fourier embedding)으로 그라운딩 토큰 $f_g$를 만들고, 이를 $f_q$의 초기값으로 쓴다. 개체명은 피사체의 의미 정보를, 상자는 생성될 위치에 관한 사전 정보를 제공한다. 학습 중에는 확률 $0.1$로 그라운딩 토큰을 원래의 학습 가능한 쿼리로 대체해 이 입력에 대한 의존을 줄인다. 각 참조 이미지를 독립적으로 투영한 뒤 출력 토큰을 이어 붙이면, $n$개 피사체에 대해 $n\,n_t$개의 피사체 토큰이 생긴다.

## 목표 상자로 참조 가능한 시각 토큰을 제한한다

쿼리 위치를 $(x,y)$, 피사체 $j$의 목표 상자에 속하는 좌표 집합을 $B_j$로 둔다. 식 (4)의 $M_j(x,y)$는 그 위치에서 해당 피사체의 키 토큰에 공통으로 적용하는 점수 보정값이다.

$$
M_j(x,y)=
\begin{cases}
0, & (x,y)\in B_j,\\
-\infty, & (x,y)\notin B_j.
\end{cases}
\tag{4}
$$

논문은 식 (5) 아래에서 피사체별 마스크를 이어 붙인 $M$을 $\operatorname{Concat}(M_0,\ldots,M_n)$으로 표기한다. 각 피사체의 마스크는 이미지 점수 행렬에서 그 피사체의 키에 해당하는 열에 적용된다. 소프트맥스 전에 마스크를 더하므로, 유효한 키가 있는 행에서는 상자 밖 피사체의 키가 받는 가중치가 0이다. 두 상자가 겹치는 위치에서는 두 피사체의 키가 같은 행의 정규화에 참여하며, 상대 가중치는 그 행의 점수에 따라 달라진다.

$$
\hat z_{\mathrm{img}}
=
\operatorname{Softmax}\left(
\frac{QK_i^\top}{\sqrt d}+M
\right)V_i.
\tag{5}
$$

어느 상자에도 속하지 않는 쿼리에서 피사체 키만 사용하면 점수가 모두 $-\infty$가 되어 소프트맥스의 분모가 0이 된다. 논문은 피사체 토큰 앞에 무작위로 초기화한 배경용 더미 토큰을 붙여 이런 위치에서 참조할 키를 마련한다. 이어서 이미지 어텐션 출력에 이진 마스크 $M_{\mathrm{bg}}$를 적용한다. 마스크는 어느 피사체 상자에든 속하는 위치에서 0이고 나머지 위치에서 1이다.

$$
z_{\mathrm{img}}=(1-M_{\mathrm{bg}})\cdot\hat z_{\mathrm{img}}.
\tag{6}
$$

식 (6)은 쿼리 위치마다 이미지 출력의 특징 전체에 같은 마스크 값을 곱한다. 이렇게 얻은 $z_{\mathrm{img}}$에 $\gamma$를 곱하고 식 (2)의 텍스트 출력에 더한다. 모든 상자 밖에서는 이미지 출력이 0이므로 그 위치의 교차 어텐션 조건 출력은 $z_{\mathrm{txt}}$다.

## DreamBench와 MS-Bench에서 갈린 이미지 유사도와 텍스트 충실도

저자들은 내부 영상 360만 클립으로 어댑터를 학습했다. 부록 C의 SDXL 학습 설정은 A100 GPU 16장, 12만 스텝, 배치 크기 8, 학습률 $10^{-4}$다. 이미지 경로의 가중치 $\gamma$는 학습에서 1.0, 평가 추론에서 0.6이었다. 평가 추론에서는 가이던스 스케일을 7.5로 두고 샘플당 이미지 다섯 장을 생성했다.

단일 피사체 평가는 30개 피사체와 25개 프롬프트를 포함하는 DreamBench에서 진행했고, 입력 상자는 `[0.25, 0.25, 0.75, 0.75]`로 고정했다. 다중 피사체 평가용 MS-Bench는 40개 피사체에서 만든 1,148개 조합과 4,488개 평가 샘플을 포함한다. 두세 피사체의 병렬 배치, 착용, 배경 결합 등을 13개 유형으로 구성하고 유형별 프롬프트와 상자를 정했다. 예를 들어 생물과 몸통에 입는 옷을 결합하는 유형은 두 피사체에 같은 상자를 쓰며, 생물과 배경 장면을 결합하는 유형은 장면 상자에 화면 전체를 지정한다.

CLIP-I와 DINO는 생성 결과와 참조 이미지의 코사인 유사도를 각각 [CLIP](/posts/transferable-visual-models-from-natural-language/)과 DINO 표현 공간에서 측정한다. CLIP-T는 생성 결과와 프롬프트의 CLIP 코사인 유사도다. MS-Bench에서는 평균 이미지 유사도가 개별 피사체의 누락을 가릴 수 있어, 피사체별 DINO 유사도를 곱한 M-DINO도 보고한다.

| 모델 | DreamBench CLIP-I | DreamBench DINO | DreamBench CLIP-T | MS-Bench CLIP-I | MS-Bench DINO | MS-Bench M-DINO | MS-Bench CLIP-T |
|---|---:|---:|---:|---:|---:|---:|---:|
| IP-Adapter | 0.810 | 0.613 | 0.292 | — | — | — | — |
| Kosmos-G | 0.822 | 0.618 | 0.250 | — | — | — | — |
| λ-ECLIPSE | 0.783 | 0.613 | 0.307 | 0.724 | 0.419 | 0.094 | 0.316 |
| SSR-Encoder | 0.821 | 0.612 | 0.308 | 0.725 | 0.425 | 0.107 | 0.303 |
| MS-Diffusion | 0.792 | 0.671 | 0.321 | 0.698 | 0.425 | 0.108 | 0.341 |

_표 2의 제로샷 비교에서 주요 행을 발췌했다. IP-Adapter와 Kosmos-G의 단일 피사체 점수는 논문이 λ-ECLIPSE에서 인용한 값이다. 대시는 원문 표에 점수가 보고되지 않은 경우다._

DreamBench의 제로샷 비교에서 MS-Diffusion은 DINO와 CLIP-T가 가장 높았고, CLIP-I에서는 IP-Adapter, Kosmos-G, SSR-Encoder보다 낮았다. 저자들은 배경까지 비슷하게 재현한 경우에도 CLIP-I가 높을 수 있다고 설명한다. 별도의 DreamBench 미세조정 비교에서 MS-Diffusion은 DINO 0.702와 CLIP-T 0.313을 기록했고, CLIP-I 0.805는 미세조정한 BLIP-Diffusion과 동률이었다.

MS-Bench에서 MS-Diffusion의 CLIP-T는 두 비교 모델보다 높았다. DINO는 SSR-Encoder와 동률이었고 M-DINO는 0.108로 SSR-Encoder의 0.107과 가까웠다. CLIP-I는 두 비교 모델보다 낮았다. 그림 5는 나란히 놓인 물체뿐 아니라 옷을 입거나 특정 장면을 배경으로 삼는 프롬프트도 비교한다.

![고양이와 주전자, 옷을 입은 개, 헛간을 배경으로 한 꽃, 티셔츠와 반바지를 착용한 여성의 생성 결과 비교](/assets/img/posts/ms-diffusion-multi-subject-zero-shot-image-perso/figure5.jpg){: w="800" }
_그림 5. 배치, 착용, 배경 결합 프롬프트에서 λ-ECLIPSE, SSR-Encoder, MS-Diffusion을 비교한 결과._

## 리샘플러와 상자 마스크가 바꾸는 DINO와 CLIP-T

표 3은 그라운딩 리샘플러를 선형 투영 또는 일반 리샘플러로 교체한 구성과 다중 피사체 교차 어텐션을 제거한 구성을 비교한다. 그라운딩 토큰과 다중 피사체 교차 어텐션을 포함하는 명시적 레이아웃 지시를 없앤 구성에서는 학습 때 이미지 어텐션 손실(image attention loss, IAL)을 적용하거나 텍스트 어텐션 손실(text attention loss, TAL)을 함께 적용했다.

| 구성 | 단일 CLIP-I | 단일 DINO | 다중 DINO | 다중 M-DINO | 다중 CLIP-T |
|---|---:|---:|---:|---:|---:|
| MS-Diffusion | 0.792 | 0.671 | 0.425 | 0.108 | 0.341 |
| 선형 투영으로 교체 | 0.775 | 0.583 | 0.372 | 0.082 | 0.336 |
| 일반 리샘플러로 교체 | 0.777 | 0.646 | 0.389 | 0.090 | 0.331 |
| 다중 피사체 교차 어텐션 제거 | 0.798 | 0.662 | 0.422 | 0.100 | 0.309 |
| 명시적 레이아웃 제거, IAL 적용 | 0.761 | 0.577 | 0.377 | 0.080 | 0.305 |
| 명시적 레이아웃 제거, IAL과 TAL 적용 | 0.809 | 0.660 | 0.413 | 0.093 | 0.316 |

_표 3에서 리샘플러와 레이아웃 제어의 효과를 비교하는 데 쓰인 지표를 발췌했다._

일반 리샘플러는 선형 투영보다 단일·다중 피사체 평가에서 모두 DINO가 높았고, 그라운딩을 더한 구성에서 두 점수가 다시 높아졌다. 다중 피사체 교차 어텐션을 제거했을 때 다중 DINO는 0.425에서 0.422로, 다중 CLIP-T는 0.341에서 0.309로 떨어졌다. 단일 CLIP-I는 다중 피사체 교차 어텐션을 제거한 구성과 명시적 레이아웃을 제거하고 두 어텐션 손실을 적용한 구성에서 더 높았다.

![선형 투영, 일반 리샘플러, 다중 피사체 교차 어텐션 제거, 전체 MS-Diffusion의 생성 결과](/assets/img/posts/ms-diffusion-multi-subject-zero-shot-image-perso/figure6.jpg){: w="800" }
_그림 6. 투영 모듈에 따른 세부 묘사와 다중 피사체 교차 어텐션 제거에 따른 피사체 충돌을 비교한 결과._

부록 G의 어텐션 손실에서 $A_{[x,y],j}$는 한 교차 어텐션 층의 쿼리 위치 $[x,y]$에서 피사체 $j$에 대응하는 어텐션이다. 분모는 그 피사체의 모든 쿼리 위치에 걸친 어텐션 합이고, 분자는 합산 범위를 목표 상자 $B_j$ 내부로 제한한 값이다.

$$
\mathcal L_{\mathrm{am}}^j
=
\left(
1-
\frac{\sum_{[x,y]\in B_j} A_{[x,y],j}}
     {\sum_{[x,y]} A_{[x,y],j}}
\right)^2.
\tag{7}
$$

전체 어텐션 합이 양수일 때 괄호 안은 상자 바깥 어텐션이 차지하는 비율이다. 이 비율의 제곱을 줄이면 학습 중 해당 피사체의 어텐션이 상자 안에 모이도록 유도할 수 있다. 저자들은 층과 피사체에 대해 손실을 평균하고 최종 목적함수에 가중치 0.01로 더했다. TAL을 적용하는 구성은 기존 텍스트 교차 어텐션 층도 학습하므로 학습 가능 파라미터가 약 70% 늘었다. 두 손실을 함께 쓴 구성은 IAL만 쓴 구성보다 다중 CLIP-T가 높았다. 표 3에서 가장 높은 다중 CLIP-T는 추론에도 상자 마스크를 적용하는 MS-Diffusion에서 나왔다.

## 생성 위치의 편차와 텍스트 어텐션 기반 의사 레이아웃

상자 마스크는 참조 이미지 조건의 작용 영역을 제한한다. 최종 피사체의 위치, 윤곽, 자세에는 기본 모델과 텍스트 조건도 관여한다. 부록의 정성 결과에는 착용이나 배경 결합에서 상자가 겹쳐도 두 참조가 반영된 경우가 있다. 풀밭에 고양이 두 마리를 배치한 예시에서는 생성 위치가 입력 배치와 어긋났다. 저자들은 피사체 간 상호작용이 복잡한 장면에서 상자만으로 위치 관계를 표현하기 어렵다고 지적한다.

![목표 상자에 대응하는 색 테두리의 참조 이미지와 단일 및 다중 피사체 생성 결과](/assets/img/posts/ms-diffusion-multi-subject-zero-shot-image-perso/figure15.jpg){: w="700" }
_그림 15. 색 테두리로 피사체와 목표 상자를 대응시켰다. 풀밭의 고양이 두 마리 예시에서는 목표 위치와 생성 위치 사이에 편차가 나타난다._

참조 이미지의 배경도 시각 조건에 들어갈 수 있다. 저자들은 이미지 전체를 참조했을 때 잔디나 찻주전자 받침이 생성 결과에 남는 사례를 들며, 배경을 제외하려면 마스킹한 참조 이미지를 권한다. 드물거나 복잡한 피사체에서는 CLIP 이미지 인코더를 거치면서 일부 세부 특징이 손실된 사례도 보고한다.

추론에 필요한 레이아웃 입력을 줄이기 위해 저자들은 텍스트 교차 어텐션에서 의사 레이아웃(pseudo layout)을 얻는 방법도 시험했다. 처음 $T$번의 디노이징 단계에서는 레이아웃을 끄거나 대략적인 상자를 쓰고, 이후에는 개체에 대응하는 텍스트 어텐션 맵에 임계값을 적용해 만든 마스크를 사용한다. 초반 레이아웃을 끈 실험에서는 피사체 일관성이 낮아졌다.

![텍스트 어텐션으로 의사 레이아웃을 만들기 전 초기 상자 사용 여부에 따른 비교](/assets/img/posts/ms-diffusion-multi-subject-zero-shot-image-perso/figure11.jpg){: w="800" }
_그림 11. 의사 레이아웃을 적용하기 전 대략적인 상자를 쓴 `pse-lg`와 초기 레이아웃을 끈 `pse`의 생성 결과._

피사체마다 한 장의 참조 이미지로 추론하는 구조는 개별 피사체용 미세조정과 모델 조합에 드는 비용을 줄인다. 부록 F의 Mix-of-Show, Cones2, Break-A-Scene과의 다중 피사체 비교는 정성 사례로 제시됐다. 깊이, Canny 경계, OpenPose를 추가 조건으로 쓴 ControlNet 결합도 정성 예시로 보고됐다. 저자들은 여러 참조를 조합하는 능력이 현실에 존재하지 않는 장면을 사실처럼 보이게 하는 데 쓰일 수 있다고 지적한다.
