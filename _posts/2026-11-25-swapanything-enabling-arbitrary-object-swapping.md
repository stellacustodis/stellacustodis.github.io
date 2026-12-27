---
title: "SwapAnything: Enabling Arbitrary Object Swapping in Personalized Image Editing"
seo_title: "SwapAnything 논문 리뷰: 사진 속 물체를 원하는 물체로 바꾸기"
date: 2026-11-25 17:15:35 +0900
permalink: /posts/swapanything-enabling-arbitrary-object-swapping/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-editing, object-swapping, attention]
description: "SwapAnything은 확산 모델의 잠재 특징과 어텐션 변수를 마스크로 혼합해 참조 물체를 원본 장면에 끼워 넣는다. 원본의 스타일과 형태를 반영하는 방법을 살펴보고, 단일 물체 교체의 사람 평가와 구성 요소 제거 실험을 읽는다."
related: [ldm, dreambooth, ddim, null-text-inversion]
paper:
  authors: "Jing Gu, Nanxuan Zhao, Wei Xiong, Qing Liu, Zhifei Zhang, He Zhang, Jianming Zhang, HyunJoon Jung, Yilin Wang, Xin Eric Wang"
  venue: "ECCV 2024"
  presentation: "Poster"
  institutions: ["UC Santa Cruz", "Adobe"]
  url: "https://swap-anything.github.io/"
---

## 참조 물체의 정체성과 원본 장면의 자세·질감

사진 속 물체를 참조 이미지의 물체로 바꾸려면 교체할 위치를 지정하고, 새 물체의 정체성을 옮기면서 원본의 자세와 질감을 이어받아야 한다. 저자들은 빈 영역을 단계적으로 채우는 DreamEdit이 원본 물체의 자세나 표정을 새 물체에 이어 주기 어렵다고 설명한다. PhotoSwap처럼 확산 과정의 중간 변수를 조작하는 방법은 개인화된 물체를 생성할 수 있지만, 변경을 작은 부위에 가두기 어렵다.

SwapAnything은 원본을 복원할 때 얻은 변수와 새 물체를 생성할 때 얻은 변수를 마스크로 합친다. 교체 영역에서는 원본의 특징 통계로 스타일을 조정하고, 어텐션에서 읽은 형태로 새 물체의 크기와 윤곽을 맞춘다. [SwapAnything 프로젝트](https://swap-anything.github.io/)

## DDIM 기반 역변환과 두 확산 경로

SwapAnything의 백본은 Stable Diffusion 2.1이다. [DreamBooth](/posts/dreambooth/)로 참조 이미지의 물체를 텍스트 조건에 사용할 수 있는 개념 토큰으로 표현한다. 원본 이미지 $I_{\mathrm{src}}$에는 [DDIM 역변환](/posts/ddim/)에 기반한 [널 텍스트 역변환(null-text inversion)](/posts/null-text-inversion/)을 적용해 초기 잠재 노이즈를 얻는다. 원본 경로는 이 노이즈에서 원본 프롬프트로 이미지를 복원하며 U-Net 변수를 얻는다. 교체 경로는 같은 초기 잠재 노이즈에 참조 물체의 토큰을 넣은 프롬프트를 적용해 교체에 쓸 변수를 생성한다.

## 마스크 밖의 잠재 특징을 원본 복원 경로에서 가져온다

식 (1)은 현재 잠재 상태 $z_t$, 프롬프트 $P$, 확산 시점 $t$를 사용해 다음 상태 $z_{t-1}$을 얻는 흐름을 나타낸다. 이 과정에서 제어할 대상은 잠재 특징 $z$와 U-Net 내부의 어텐션 변수다. 자기 어텐션(self-attention)의 질의 $Q_{\mathrm{self}}$, 키 $K_{\mathrm{self}}$, 값 $V_{\mathrm{self}}$는 이미지 특징에서 나온다. 식 (2)의 자기 어텐션 지도 $M$은 질의와 키의 내적을 $\sqrt d$로 나눈 뒤 소프트맥스(softmax)를 적용한 가중치다. 출력 $\phi$는 그 가중치로 값 벡터를 모은 결과다.

$$
M=\operatorname{softmax}\!\left(\frac{Q_{\mathrm{self}}K_{\mathrm{self}}^\top}{\sqrt d}\right),
\qquad \phi=MV_{\mathrm{self}}.
$$

교차 어텐션(cross-attention)에서는 앞선 자기 어텐션 층의 출력에서 질의 $Q_{\mathrm{cross}}$를 만들고, 프롬프트 임베딩에서 키 $K_{\mathrm{cross}}$를 만든다. 식 (3)의 교차 어텐션 지도 $A$에서 행은 이미지 쪽 질의 위치, 열은 텍스트 쪽 토큰 위치에 대응한다. 이 대응을 이용해 특정 물체 토큰이 이미지의 어느 영역에 반응하는지 읽을 수 있다.

$$
A=\operatorname{softmax}\!\left(\frac{Q_{\mathrm{cross}}K_{\mathrm{cross}}^\top}{\sqrt d}\right).
$$

저자들은 전체 확산 스텝에서 평균한 잠재 특징의 주요 성분을 시각화했을 때 생성 이미지와 영역별 대응이 나타났다고 보고한다. 잠재 특징 전체를 원본으로 덮으면 새 물체의 세부 정보도 사라진다. 영역을 나눠 잠재 특징만 합친 경우에도 서로 다른 이미지가 붙은 듯한 결과가 나왔다. 그림 3의 오른쪽처럼 어텐션 지도와 출력을 먼저 교체하면 두 경로의 잠재 특징을 정렬하는 데 도움이 된다. 잠재 특징 자체의 교체는 노이즈 제거 초기에 적용해 뒤따르는 스텝에서 경계의 불일치를 완화한다.

![잠재 특징의 공간 대응과 U-Net 내부의 영역별 변수 교체](/assets/img/posts/swapanything-enabling-arbitrary-object-swapping/fig3.jpg){: w="700" }
_그림 3. 왼쪽은 잠재 특징의 시각화와 생성 이미지다. 오른쪽은 어텐션 변수 교체와 잠재 특징 교체가 일어나는 위치를 보여 준다._

원본과 같은 높이와 너비를 갖는 이진 마스크 $M_{\mathrm{src}}$에서 1은 교체할 위치다. 식 (4)의 $f$는 각 변수를 마스크와 곱할 수 있는 형태로 바꾸고, $g$는 혼합값을 변수의 원래 형태로 되돌린다. $\odot$는 원소별 곱이다. 우변의 $V_{\mathrm{target}}$은 해당 스텝에서 혼합하기 전 값이고, 좌변은 혼합 결과다.

$$
V_{\mathrm{target}} = g\!\left(
f(V_{\mathrm{src}})\odot(1-M_{\mathrm{src}}) + f(V_{\mathrm{target}})\odot M_{\mathrm{src}}
\right).
$$

$g$를 적용하기 전 마스크 좌표에서는 마스크가 0인 위치에 $f(V_{\mathrm{src}})$, 1인 위치에 $f(V_{\mathrm{target}})$가 들어간다. 이 배정으로 교체 경로의 변수가 기여할 영역을 지정한다.

확산이 진행되면서 잠재 공간에서 물체에 대응하는 위치가 달라질 수 있다. 각 스텝의 잠재 상태를 디코딩해 마스크를 갱신하는 방법도 가능하지만, 저자들은 확산 도중 마스크가 바뀌면 결과가 나빠지는 경향을 관찰했다. SwapAnything은 원본 이미지에 기성 모델을 적용하거나 생성 과정에서 얻은 마스크를 확산 전반의 기준으로 삼는다. 경계의 혼합 가중치는 이 기준 마스크에서 계산한다.

## 마스크 안의 특징 통계와 어텐션 형태를 맞춘다

참조 물체의 토큰에는 정체성과 함께 참조 이미지의 스타일 속성이 들어갈 수 있다. 스타일 적응에는 마스크 영역의 평균과 분산을 사용하는 적응형 인스턴스 정규화(adaptive instance normalization, AdaIN)를 적용한다. $V_{\mathrm{src}}$는 원본 복원 경로의 변수이고, $V_{\mathrm{concept}}$는 새 프롬프트로 생성한 변수다. 아래는 마스크에 맞춘 변수에 적용하는 식 (5)–(8)이다. 식 (6)의 첫 인자는 원문에 $V_{\mathrm{scr}}$로 인쇄되어 있으며, 여기서는 같은 절에서 원본 통계의 출처로 정의한 $V_{\mathrm{src}}$로 표기한다.

$$
\begin{aligned}
V_{\mathrm{target}}^{\mathrm{bg}} &= V_{\mathrm{src}}\odot(1-M_{\mathrm{src}}),\\
V_{\mathrm{concept}}' &= \operatorname{MaskedAdaIN}(V_{\mathrm{src}},V_{\mathrm{concept}},M_{\mathrm{src}}),\\
V_{\mathrm{target}}^{\mathrm{fg}} &= V_{\mathrm{concept}}'\odot M_{\mathrm{src}},\\
V_{\mathrm{target}} &= V_{\mathrm{target}}^{\mathrm{fg}}+V_{\mathrm{target}}^{\mathrm{bg}}.
\end{aligned}
$$

각 스텝에서 MaskedAdaIN은 마스크 안의 원본 특징 통계로 생성 특징을 조정한다. 이진 마스크에서 값이 1인 위치는 조정된 생성 특징이 전경 항으로 채우고, 값이 0인 위치는 원본 복원 경로의 특징이 배경 항으로 채운다.

형태와 크기는 노이즈 예측에 별도의 가이던스(guidance)를 더해 조정한다. 식 (9)에서 $y$는 텍스트 조건, $\emptyset$은 무조건 분기의 입력, $s$는 분류기 없는 가이던스(classifier-free guidance)의 강도다. $\operatorname{Shape}(M_{\mathrm{src}})(k)$는 교차 어텐션에서 물체 토큰 $k$의 반응으로 식별한 형태다.

$$
\begin{aligned}
\hat{\epsilon}_t &= (1+s)\epsilon_\theta(z_t;t,y)-s\epsilon_\theta(z_t;t,\emptyset)\\
&\quad+v\sigma_t\nabla_{z_t}\left\|M_{\mathrm{src}}-\operatorname{Shape}(M_{\mathrm{src}})(k)\right\|_1.
\end{aligned}
$$

첫 줄은 조건부 예측과 무조건 예측을 결합한다. 둘째 줄은 원본 물체 마스크와 현재 스텝에서 읽은 형태 사이의 $L_1$ 오차를 $z_t$로 미분해 노이즈 예측을 보정한다. $v$는 추가 항의 가중치이고, $\sigma_t$는 점수 함수에서 노이즈 예측으로 옮길 때 쓰는 스케일이다. 이 보정을 계산하려면 형태 오차에서 교차 어텐션을 거쳐 현재 잠재 상태 $z_t$로 이어지는 미분 경로가 필요하다.

## 공간 팽창과 스텝별 가중치로 경계를 완화한다

이진 마스크로 두 확산 경로의 변수를 합치면 경계에서 혼합 가중치가 0에서 1로 급격히 바뀐다. 저자들은 이 불연속이 계단 모양 윤곽이나 테두리 번짐을 만들 수 있다고 보고, 가중치 전환을 공간과 시간에서 각각 완화한다.

공간 평활화는 식 (10)에 따라 기준 마스크 $M_{\mathrm{src}}$를 구조 요소 $K$로 팽창한 뒤 가우시안 커널 $G$와 합성곱한다. 최종 소프트 마스크는 기준 마스크가 1인 위치에 1을, 그 밖의 위치에 평활화된 값을 부여한다. 이 소프트 마스크를 식 (4)에 쓰면 가중치가 $0<m<1$인 경계에서 원본 특징과 생성 특징이 각각 $1-m$과 $m$으로 가중된다.

시간 평활화는 식 (11)에 따라 $t\leq K$이면서 원래 값이 1인 위치에만 $t/K$를 곱하고, 나머지 위치에는 입력값을 적용한다. 여기서 $K$는 초기 스텝 구간의 길이이며, 식 (10)의 $K$는 공간 팽창에 쓰는 구조 요소다. 식 (11)의 스텝이 진행됨에 따라 고정된 교체 영역에서 생성 특징의 가중치가 선형으로 증가한다.

## 단일 물체 교체의 선호도와 구성 요소 제거 실험

저자들은 단일 물체 교체의 주 평가 지표로 사람의 선호를 사용했다. 평가 항목은 물체 교체, 원본 물체의 자세, 배경 보존, 전체 품질이다. 저자들은 어텐션 기반 비교법인 PhotoSwap, Prompt-to-Prompt(P2P), Plug-and-Play(PnP), MasaCtrl에 마스크 기반 잠재 특징 혼합과 위치 적응을 추가해 비교했다.

아래 표는 논문 표 1의 다섯 비교를 옮긴 것이다. 각 칸에는 SwapAnything 선호, 비교법 선호, 동률의 비율을 차례로 적었다.

| 비교법 | 물체 교체 (%) | 물체 자세 (%) | 배경 보존 (%) | 전체 품질 (%) |
|---|---:|---:|---:|---:|
| PhotoSwap | 52.3 / 12.5 / 35.2 | 44.5 / 34.0 / 21.5 | 41.5 / 32.0 / 26.5 | 49.3 / 27.8 / 22.9 |
| MasaCtrl | 64.3 / 20.0 / 15.7 | 65.3 / 18.8 / 15.9 | 55.2 / 23.1 / 21.7 | 59.4 / 20.1 / 20.5 |
| BLIP-Diffusion | 55.3 / 16.5 / 28.2 | 41.5 / 39.6 / 18.9 | 40.0 / 27.5 / 32.5 | 48.1 / 25.3 / 26.6 |
| DreamEdit | 55.1 / 20.1 / 24.8 | 44.3 / 18.8 / 36.9 | 44.0 / 18.9 / 37.1 | 53.1 / 19.9 / 27.0 |
| CopyPaste | 60.1 / 17.3 / 22.6 | 54.3 / 20.5 / 25.2 | 54.1 / 13.1 / 32.8 | 71.1 / 10.5 / 18.4 |

표에 실은 다섯 비교에서는 네 항목 모두 SwapAnything을 선택한 비율이 비교법을 선택한 비율보다 높았다. BLIP-Diffusion과의 물체 자세 비교에서는 격차가 1.9퍼센트포인트였다. 배경 보존 열은 평가자의 선택을 집계한 값이다. 픽셀 단위의 일치 여부는 원본과 결과의 교체 영역 밖 픽셀을 직접 대조해야 알 수 있다.

그림 4의 정성 비교에서 보강한 어텐션 기반 비교법도 배경을 보존했다. 저자들은 새 물체가 원본 장면의 외관에 어울리는 정도에서 SwapAnything이 더 나은 결과를 보였다고 설명한다.

![참조 이미지, 원본 이미지, 교체 마스크와 방법별 편집 결과](/assets/img/posts/swapanything-enabling-arbitrary-object-swapping/fig4.jpg){: w="800" }
_그림 4. 각 행은 하나의 교체 사례다. 왼쪽 세 열에 참조 이미지, 원본 이미지, 교체 마스크를 놓고 오른쪽에 방법별 결과를 나란히 배치했다._

구성 요소 제거 실험에서 마스크와 어텐션 변수 교체를 적용하고 잠재 특징 교체를 빼자 교체 영역 주변의 픽셀도 달라졌다. 저자들은 잠재 특징과 어텐션 변수 모두 원본 정보 보존에 기여한다고 해석했다. 스타일 적응을 적용한 결과에서는 질감이 원본에 가까웠고, 스케일 적응을 뺀 사례에서는 형태가 어긋났다. 마스크를 적용한 상태에서 외관 적응을 모두 빼면 배낭 중앙의 교체 부위가 원본과 덜 어우러졌다. 외관 적응과 마스크를 함께 제거한 사례에서는 교체 대상과 배경이 모두 달라졌다.

![배낭 편집에서 변수 교체, 외관 적응, 마스크 적용 조건을 바꾼 결과](/assets/img/posts/swapanything-enabling-arbitrary-object-swapping/fig9.png){: w="800" }
_그림 9. 왼쪽은 잠재 특징과 어텐션 변수의 교체 조건, 오른쪽은 외관 적응과 마스크의 적용 조건에 따른 결과다._

## 순차 교체, 부분 교체와 도메인 간 편집

다중 물체 교체는 한 물체를 바꾼 결과를 다음 교체의 원본으로 사용하는 방식이다. 교체 대상 수만큼 단일 물체 편집을 반복하므로, 각 단계에서 마스크 밖에 생긴 변화가 다음 편집으로 이어져 누적될 수 있다.

부분 교체와 도메인 간 교체는 단일 물체 교체와 같은 흐름을 사용한다. 부분 교체에서는 물체에 붙어 있는 작은 부위까지 마스크로 지정한다. 교체 영역의 경계가 기존 물체와 맞닿으므로 새 부위의 정체성과 함께 원래 물체로 이어지는 형태와 질감이 중요하다. 저자들은 논문에 제시한 부분 교체 사례에서 비교법들이 같은 수준의 교체 결과를 내지 못했다고 보고한다.

![원본 물체의 일부를 참조 이미지의 특징으로 바꾼 결과와 확대 컷](/assets/img/posts/swapanything-enabling-arbitrary-object-swapping/fig6.jpg){: w="800" }
_그림 6. 아래쪽 확대 컷에서 컵의 로고, 그림 속 창문, 고양이의 눈이 주변에 이어지는 경계를 볼 수 있다._

도메인 간 교체는 일반 사진의 참조 개념을 시각적 스타일이 다른 원본에 적용한다. 그림 7의 왼쪽 두 사례는 그림 속 농구공을 각각 지구와 호박으로 바꾸면서 원본의 붓질과 주변 구도를 살린다.

![지구, 호박, 독수리 사진의 특징을 회화풍 장면에 적용한 결과](/assets/img/posts/swapanything-enabling-arbitrary-object-swapping/fig7.jpg){: w="800" }
_그림 7. 각 묶음은 참조 사진, 스타일을 가져올 원본, 교체 결과 순서로 배치했다._

텍스트 기반 교체에서는 개인화 토큰을 `new_obj`처럼 새 물체를 묘사하는 텍스트로 바꿔 `A photo of new_obj` 형태의 프롬프트를 구성할 수 있다. 저자들은 위치 적응을 물체 삽입에도 적용할 수 있다고 보고한다.

논문은 다중 물체, 부분 영역, 도메인 간 교체와 여러 종횡비의 결과를 정성 사례로 제시하며, 3D와 비디오의 개인화 교체는 후속 과제로 둔다. 저자들은 사람 얼굴을 편집할 때 당사자의 명시적 동의를 요구하고, 편집 이력을 추적할 수단으로 디지털 워터마킹을 제안한다.
