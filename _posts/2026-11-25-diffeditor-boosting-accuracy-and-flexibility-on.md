---
title: "DiffEditor: Boosting Accuracy and Flexibility on Diffusion-based Image Editing"
seo_title: "DiffEditor 논문 리뷰: 확산 기반 이미지 편집의 정확도와 유연성"
date: 2026-11-25 23:42:47 +0900
permalink: /posts/diffeditor-boosting-accuracy-and-flexibility-on/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-editing, image-prompt, stable-diffusion]
description: "DiffEditor가 이미지 프롬프트로 세부 묘사를 유지하고, 영역별 확률 샘플링과 기울기 가이던스로 편집을 제어하는 방법을 살펴본다. 얼굴 랜드마크와 객체 편집 평가에서 드러난 성능 차이도 함께 비교한다."
related: [dragondiffusion-enabling-drag-style-manipulation, drag-your-noise, masactrl, pair-diffusion-a-comprehensive-multimodal-object, drag-your-gan-interactive-point-based-manipulati]
paper:
  authors: "Chong Mou, Xintao Wang, Jiechong Song, Ying Shan, Jian Zhang"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Peking University", "Tencent", "Rabbitpre"]
  code: "https://github.com/MC-E/DragonDiffusion"
---

## 사자의 입을 벌릴 때 드러나는 원본 보존의 제약

점으로 사자의 입을 벌리려면 입 주변을 이동시키는 동시에 원본에 보이지 않던 입 안을 생성해야 한다. DiffEditor는 이미지 프롬프트(image prompt)로 원본의 질감과 세부 묘사를 전달하고, 편집 위치와 샘플링 구간에 따라 확률성과 기울기 가이던스(gradient guidance)를 조절한다. 같은 파이프라인으로 한 이미지 안의 객체 이동·크기 조절·콘텐츠 드래그와 참조 이미지를 이용한 객체 붙여넣기·외형 교체를 수행한다.

[DragGAN](/posts/drag-your-gan-interactive-point-based-manipulati/)은 점을 끌어 이미지의 내용을 조작하는 방식을 제시했다. 편집 대상의 범위는 기반 생성적 적대 신경망([GAN](/posts/generative-adversarial-nets/))이 표현할 수 있는 이미지에 좌우된다. 텍스트-이미지(T2I) 확산 모델은 더 다양한 이미지에 적용할 수 있지만, 텍스트만으로 세부 위치와 이동량을 지정하기는 어렵다. DragDiff와 DragonDiff는 사전 학습된 Stable Diffusion의 이미지 특징 대응(feature correspondence)을 이용해 점이나 영역 단위의 편집을 제어한다.

DragDiff는 저랭크 적응(LoRA)으로 원본의 내용을 보존하고 특정 확산 스텝에서 잠재 상태를 최적화한다. DragonDiff는 시각 교차 어텐션(visual cross-attention)으로 원본 특징을 전달하고 샘플링 중에 편집 기울기를 주입한다. 논문의 사자 예제에서는 두 방법 모두 닫힌 입을 크게 벌리는 데 어려움을 보였다. 입 안을 생성해야 하는 위치에도 원본 보존 제약이 작용하는 사례다.

![사자의 입을 벌리는 편집에서 원본과 DragDiff, DragonDiff, DiffEditor의 결과를 비교한 그림](/assets/img/posts/diffeditor-boosting-accuracy-and-flexibility-on/figure2.jpg){: w="700" }
_그림 2. 닫힌 입을 크게 벌리는 예제에서 세 편집 방법의 결과를 비교한다._

## 반전 경로의 메모리 뱅크와 이미지 토큰

편집할 원본 이미지 $x_0$에서 이미지 임베딩 $c_{\mathrm{im}}$을 만들고, 텍스트 임베딩 $c$와 함께 노이즈 예측에 사용한다. [DDIM](/posts/ddim/) 반전(inversion)은 $x_0$에서 편집 샘플링의 출발점인 잠재 상태 $z_T^{\mathrm{gen}}$을 구한다. 이때 각 스텝의 잠재 상태와 시각 교차 어텐션에 쓰일 키·값을 메모리 뱅크에 저장한다. 객체 붙여넣기와 외형 교체에서는 참조 이미지도 반전하고, 원본과 참조에 해당하는 기록을 구분한다. 편집 샘플링에서는 저장한 특징, 이미지·텍스트 프롬프트, 편집 기울기를 함께 사용한다.

![이미지 프롬프트 인코더와 반전 및 편집 샘플링을 연결한 DiffEditor 구조](/assets/img/posts/diffeditor-boosting-accuracy-and-flexibility-on/figure3.jpg){: w="800" }
_그림 3. DDIM 반전으로 구성한 메모리 뱅크와 두 프롬프트가 편집 샘플링에 연결된다._

사전 학습된 [CLIP](/posts/transferable-visual-models-from-natural-language/) 이미지 인코더는 이미지 한 장을 257개 토큰으로 변환한다. 선형층으로 채널 차원을 맞춘 뒤, QFormer가 학습 가능한 쿼리 64개로 이미지 토큰을 읽는다. QFormer는 교차 어텐션과 순방향 신경망으로 이루어진 블록을 기본 8개 쌓으며, 셀프 어텐션 층은 사용하지 않는다. 257개 이미지 토큰은 각 블록에서 키와 값의 역할을 맡고, 최종 출력 $c_{\mathrm{im}}$은 이미지당 64개 토큰이다.

식 (5)의 $Q$는 Stable Diffusion 교차 어텐션의 쿼리다. $(K',V')$는 텍스트 프롬프트, $(K'',V'')$는 이미지 프롬프트의 키와 값이다. 쿼리와 키의 내적 차원을 $d$, 키 토큰 축에 적용하는 소프트맥스(softmax)를 $\mathcal S$, 이미지 분기의 가중치를 $\gamma$로 둔다.

$$
\operatorname{Att}(Q,K',V',K'',V'')
=
\mathcal S\!\left(\frac{Q(K')^\top}{\sqrt d}\right)V'
+
\gamma\,\mathcal S\!\left(\frac{Q(K'')^\top}{\sqrt d}\right)V''.
$$

각 분기의 내적 행렬에서 행은 쿼리 토큰, 열은 해당 분기의 키 토큰에 대응한다. 텍스트와 이미지는 각자의 키 토큰 안에서 정규화되며, $\gamma$는 정규화 이후 이미지 분기의 출력을 조절한다. 참조 이미지를 쓰는 작업에서는 원본과 참조의 토큰을 이어 붙여 이미지 분기의 키와 값을 만든다. 이미지당 64개이므로 이때 이미지 분기의 키 토큰은 128개이며, 두 이미지의 토큰이 같은 분기 안에서 함께 정규화된다.

인코더를 사전 학습할 때는 Stable Diffusion V1.5와 CLIP 이미지 인코더를 고정하고 선형 임베딩 층과 QFormer를 갱신한다. 식 (6)은 원본 이미지 $x_0$와 스텝 $t$를 표본화하고 가우시안 노이즈 $\epsilon_t$를 더한 뒤, 잠재 상태 $z_t$와 두 프롬프트를 조건으로 예측한 노이즈의 제곱오차를 평균한다.

$$
\mathbb E_{x_0,t,\epsilon_t\sim\mathcal N(0,1)}\!\left[
\left\|\epsilon_t-\epsilon_\theta^t(z_t,c,c_{\mathrm{im}})\right\|_2^2
\right].
$$

분류기 없는 가이던스(classifier-free guidance)에 필요한 무조건 이미지 분기는 학습 중 입력 이미지를 무작위로 0으로 설정해 함께 익힌다. 학습에는 $512\times512$로 처리한 LAION 이미지와 Adam을 사용했다. 초기 학습률은 $10^{-5}$, 배치 크기는 16이며, NVIDIA A100 GPU 4개에서 $10^6$스텝 학습했다. 각 편집 작업은 이렇게 학습한 인코더를 재사용하고, 작업별 추가 학습 없이 반전과 가이던스를 적용한 샘플링으로 결과를 생성한다.

논문의 그림 10은 용 인형을 사용해 DDIM 반전 후 재구성과 콘텐츠 드래그를 각각 비교한다. 텍스트 조건으로 반전한 재구성은 프롬프트에 따라 왜곡이 나타났고, 이미지 조건의 재구성은 원본을 더 충실하게 유지했다. 드래그 결과에서도 이미지 조건을 쓴 경우 인형의 형태가 덜 왜곡됐다. 그림 9의 얼굴 편집 사례에서는 객체 맞춤화용 IP-Adapter-plus를 결합했을 때보다 DiffEditor의 인코더를 사용했을 때 귀걸이의 세부가 더 잘 유지됐다.

## 편집 마스크 안팎의 DDIM 확률성

DragonDiff에서 반전으로 얻은 $z_T$를 무작위 초기 상태로 바꾸거나 시각 교차 어텐션을 제거하면, 그림 5의 예제에서 편집 자유도가 커졌다. 두 변경을 함께 적용했을 때는 사자의 입을 벌릴 수 있었지만 원본과의 일관성이 크게 떨어졌다. DiffEditor는 반전 초기화와 시각 교차 어텐션을 유지하면서 역방향 업데이트의 확률성을 위치와 시간에 따라 조절한다.

![DragonDiff의 초기 잠재 상태와 시각 교차 어텐션을 바꾼 편집 비교](/assets/img/posts/diffeditor-boosting-accuracy-and-flexibility-on/figure5.jpg){: w="700" }
_그림 5. 잠재 상태의 무작위 초기화와 시각 교차 어텐션 제거를 각각 적용한 결과와 함께 적용한 결과를 비교한다._

논문의 DDIM 표기에서 $x_t$는 스텝 $t$의 노이즈가 섞인 상태이고, $\alpha_t$는 원본 신호의 크기를 정하는 계수다. 순방향 분포 $q(x_t\mid x_0)=\mathcal N(\sqrt{\alpha_t}x_0,(1-\alpha_t)I)$의 표본은 $x_t=\sqrt{\alpha_t}x_0+\sqrt{1-\alpha_t}\epsilon_t$로 쓸 수 있다. 표준 가우시안 노이즈 $\epsilon_t$를 모델의 노이즈 예측 $\epsilon_\theta^t(x_t)$로 바꾸고 $x_0$에 대해 풀면, 식 (2)의 분수 항인 원본 상태 추정치가 나온다.

$$
\begin{aligned}
x_{t-1} &=
\sqrt{\alpha_{t-1}}\,
\frac{x_t-\sqrt{1-\alpha_t}\,\epsilon_\theta^t(x_t)}{\sqrt{\alpha_t}}\\
&\quad+\sqrt{1-\alpha_{t-1}-\sigma_t^2}\,\epsilon_\theta^t(x_t)
+\sigma_t\epsilon.
\end{aligned}
$$

첫 항은 추정한 원본을 다음 스텝의 신호 크기로 조정한다. 둘째 항은 현재 상태의 노이즈 방향을 반영하고, 셋째 항은 새 노이즈 $\epsilon$을 더한다. 식 (2) 아래의 정의에서 $\eta$는 이 두 항에 들어가는 $\sigma_t$의 크기를 정한다.

$$
\sigma_t=\eta\sqrt{\frac{1-\alpha_{t-1}}{1-\alpha_t}}\,\sqrt{1-\frac{\alpha_t}{\alpha_{t-1}}}.
$$

$\eta=0$이면 $\sigma_t=0$이므로 새 노이즈 항이 사라지고, 현재 상태와 노이즈 예측으로 다음 상태가 결정된다. 논문은 이 경우를 상미분방정식(ODE) 샘플링으로 설명한다.

DiffEditor는 이 업데이트를 잠재 상태 $z_t$에 적용한다. $\mathcal F(z_t;\eta)$를 위의 $\eta$로 $\sigma_t$를 정한 한 스텝의 잠재 업데이트로 쓴다. $m_{\mathrm{edit}}$는 편집 위치에 대응하는 마스크이고, $\tau_{\mathrm{SDE}}$는 지역 확률미분방정식(SDE) 샘플링을 적용하는 시간 구간이다. 식 (7)은 두 업데이트를 마스크로 결합한다.

$$
\begin{aligned}
z_{t-1}
&=m_{\mathrm{edit}}\odot\mathcal F(z_t;\eta_1(t))
 +(1-m_{\mathrm{edit}})\odot\mathcal F(z_t;\eta_2(t)),\\
(\eta_1(t),\eta_2(t))
&=
\begin{cases}
(0.4,0.2), & t\in\tau_{\mathrm{SDE}},\\
(0,0), & t\notin\tau_{\mathrm{SDE}}.
\end{cases}
\end{aligned}
$$

$\odot$는 잠재 상태의 대응 위치에 마스크를 적용하는 원소별 곱이다. 식 (7)을 실행하는 스텝 중 $\tau_{\mathrm{SDE}}$ 안에서는 마스크가 1인 편집 위치에 0.4를, 마스크가 0인 위치에는 더 작은 0.2를 적용한다. 이 구간에서는 편집 영역 밖에도 확률성이 남는다. 구간 밖에서는 두 업데이트가 모두 결정론적이다.

## 편집 기울기의 마스킹과 타임 트래블

편집 목표를 $y$라고 하면, 식 (3)은 조건부 점수(score) $\nabla_{x_t}\log q(x_t\mid y)$를 베이즈 규칙으로 분해한다. 고정된 $y$에 대해 $\log q(y)$는 $x_t$에 의존하지 않아 미분에서 사라진다. 남는 항은 현재 상태의 점수 $\nabla_{x_t}\log q(x_t)$와 편집 조건의 점수 $\nabla_{x_t}\log q(y\mid x_t)$다. 논문은 에너지를 $\mathcal E(x_t,y)=\log q(y\mid x_t)$로 두고, 식 (4)에서 그 기울기로 노이즈 예측을 보정한다.

$$
\widetilde{\epsilon}_\theta^t(x_t)
=\epsilon_\theta^t(x_t)+\eta\,\nabla_{x_t}\mathcal E(x_t,y).
$$

식 (4)의 $\eta$는 기울기 보정의 크기를 정하는 학습률이다. 식 (7)의 $\eta_1$, $\eta_2$는 샘플링의 확률성을 정한다.

DiffEditor는 DragonDiff의 특징 대응을 이용해 편집 에너지 $\mathcal E_{\mathrm{edit}}$와 콘텐츠 일관성 에너지 $\mathcal E_{\mathrm{content}}$를 계산한다. 두 에너지가 서로 다른 영역을 대상으로 해도 계산한 기울기는 그 영역 밖까지 퍼질 수 있다. 식 (8)은 편집 기울기에 편집 마스크를, 일관성 기울기에 그 여집합을 곱해 더한다. 식 (8)의 좌변은 $z_t$에 대한 조건부 점수이고, 우변의 두 에너지 기울기는 논문 표기에서 모두 $x_t$에 대한 미분이다.

논문의 그림 11은 일관성 기울기를 두 조건에서 모두 제거한 뒤 컵을 옮겨 마스크의 효과를 비교한다. 전역 편집 기울기를 적용한 결과에서는 배경의 손가락이 왜곡됐다. 편집 기울기를 마스크로 제한하자 같은 조건에서도 배경이 원본과 더 비슷하게 유지됐다.

타임 트래블(time travel)은 한 확산 스텝 안에서 편집을 반복해 다듬는 절차다. $z_t$에서 $z_{t-1}$을 계산한 뒤 결정론적 DDIM 반전으로 $t$로 돌아오고, 다음 내부 반복에서는 갱신된 상태에서 노이즈를 다시 예측한다. 알고리즘 1은 내부 반복 횟수와 기울기 적용 시점을 별도 조건으로 정한다. $T$는 시작 스텝이고, $n$은 역방향 샘플링 시작점부터 기울기 가이던스를 허용하는 구간의 길이다. 타임 트래블 구간 $\tau_{\mathrm{TT}}$의 짝수 스텝에서는 내부 반복 횟수 $U$를 사용하며, 논문 설정은 $U=3$이다.

```text
텍스트 임베딩 c와 이미지 임베딩 c_im을 계산한다.
DDIM 반전으로 초기 잠재 상태 z_T^gen과 메모리 뱅크를 준비한다.

t를 T에서 1까지 내리며:
    t가 짝수이고 타임 트래블 구간에 있으면 U회, 그 외에는 1회 반복한다.
        현재 z_t에서 텍스트와 이미지 조건으로 노이즈를 예측한다.
        T − t < n이고 t가 짝수이면:
            편집·일관성 기울기를 영역별로 결합해 가이던스에 반영한다.
            식 (7)로 z_{t−1}을 계산한다.
        그 외에는:
            식 (2)에서 σ_t = 0으로 두고 z_{t−1}을 계산한다.
        내부 반복 횟수가 1보다 크면 결정론적 DDIM 반전으로 t로 돌아온다.

최종 잠재 상태 z_0을 디코딩한다.
```

새 노이즈를 추가하는 스텝은 식 (7)을 호출하는 초기 짝수 스텝 가운데 $\tau_{\mathrm{SDE}}$에도 속하는 스텝이다. 타임 트래블과 기울기 가이던스가 겹치는 스텝에서는 한 스텝 내의 가이던스 적용이 반복된다. 논문의 그림 12에서 타임 트래블 없이 찻잔을 옮긴 경우 주변 다기에도 왜곡이 나타났다. 무작위 복귀를 쓴 경우에도 다기와 손이 달라졌으며, 결정론적 반전으로 복귀한 결과는 주변 다기와 손의 형태를 더 잘 유지했다.

## 정렬 얼굴의 랜드마크 오차와 단일 점 편집 시간

얼굴 편집 평가에는 DragonDiff와 같은 평가 표본을 사용했다. CelebA-HQ 학습 세트에서 가져온 정렬 얼굴 800장이다. 편집 결과의 랜드마크와 목표 랜드마크 사이의 평균제곱오차(mean squared error, MSE)가 위치 정확도 지표다. 편집 전 MSE는 17점 조건에서 57.19, 68점 조건에서 36.36이다. FID는 각 조건의 편집 결과와 CelebA-HQ 학습 세트 사이에서 계산했다.

시간은 별도로 **512×512 이미지의 단일 점 드래그**에서 NVIDIA A100 한 개와 Float32를 사용해 측정했다. 준비 시간에는 방법에 따라 반전과 모델 조정이 포함된다. 추론 시간은 잠재 표현에서 편집 결과를 만드는 데 걸린 시간이다. DiffEditor의 추론 설정은 DDIM 50스텝과 분류기 없는 가이던스 스케일 5다.

| 방법 | 준비 시간 (초) ↓ | 추론 시간 (초) ↓ | 비정렬 얼굴 | 17점 MSE ↓ | 68점 MSE ↓ | FID 17점 / 68점 ↓ |
|---|---:|---:|:---:|---:|---:|---:|
| UserControllableLT | 1.1 | 0.04 | ✗ | 32.32 | 24.15 | 51.20 / 50.32 |
| DragGAN | 50.22 | 6.28 | ✗ | 15.96 | 10.60 | 39.27 / 39.50 |
| DragDiff | 42.37 | 19.52 | ✓ | 22.95 | 17.32 | 38.06 / 36.55 |
| DragonDiff | 3.53 | 15.00 | ✓ | 18.51 | 13.94 | 35.75 / 34.58 |
| DiffEditor | 3.53 | 13.88 | ✓ | 17.05 | 11.52 | 33.10 / 33.02 |

_표 1. 정렬 얼굴의 랜드마크 오차와 FID, 비정렬 얼굴 적용 여부, 단일 점 드래그의 준비·추론 시간._

DiffEditor는 비교한 확산 기반 방법 중 두 랜드마크 조건에서 MSE가 가장 낮았고, 전체 비교에서도 두 조건의 FID가 가장 낮았다. 정렬 얼굴의 랜드마크 오차는 DragGAN이 두 조건 모두에서 가장 낮았다. 단일 점 편집에서 DiffEditor의 준비 시간은 DragonDiff와 같았고, 추론 시간은 비교한 확산 기반 방법 중 가장 짧았다. 이 측정은 이미지 한 장을 편집하는 데 드는 시간으로, 인코더 사전 학습 비용은 별도다.

그림 7의 입 편집 예제에서 DiffEditor는 원본에 드러나지 않은 치아를 생성했다. 같은 그림의 마지막 행은 비정렬 얼굴의 정성 비교다. 저자들은 정렬 얼굴에 맞춰 학습된 DragGAN이 이 사례에서 얼굴 하단을 제대로 보존하지 못했다고 설명한다.

![17점과 68점 얼굴 편집 및 비정렬 얼굴의 정성 비교](/assets/img/posts/diffeditor-boosting-accuracy-and-flexibility-on/figure7.jpg){: w="800" }
_그림 7. 위 두 행의 빨간 점은 현재 랜드마크, 파란 점은 목표 랜드마크다. 마지막 행은 비정렬 얼굴 편집 결과다._

## 참조 객체의 질감 보존과 차량 회전의 난점

객체 붙여넣기, 객체 이동, 외형 교체는 작업별로 편집 예제 16개를 골라 평가했다. 논문은 편집 결과와 목표 설명을 CLIP으로 비교했으며, 표에서는 높은 점수가 더 좋은 결과를 뜻한다.

| 방법 | 객체 붙여넣기 ↑ | 객체 이동 ↑ | 외형 교체 ↑ |
|---|---:|---:|---:|
| Paint-by-example | 0.265 | — | — |
| Self-Guidance | — | 0.246 | 0.243 |
| DragonDiff | 0.260 | 0.282 | 0.263 |
| DiffEditor | 0.274 | 0.288 | 0.281 |

_표 2. 작업별 편집 결과와 목표 설명의 CLIP 기반 비교._

DiffEditor는 이 예제 집합의 세 작업에서 가장 높은 점수를 기록했다. 그림 8의 붙여넣기 사례에서 Paint-by-example은 객체를 배경에 자연스럽게 합성했지만 참조 객체의 정체성을 유지하는 데 어려움을 보였다. 저자들은 같은 비교에서 DiffEditor가 DragonDiff보다 참조 객체의 정체성을 잘 유지하고 질감의 세부를 더 충실하게 표현했다고 보고했다. 이동과 외형 교체 사례에서는 Self-Guidance가 원본 내용을 바꾸는 경우가 있었고, DragonDiff는 색과 세부 묘사에서 목표와 차이를 보였다. 저자들은 이 사례의 DiffEditor 결과에서 원본 내용의 일관성과 편집 정확도가 개선됐다고 평가했다.

![객체 붙여넣기, 객체 이동, 외형 교체의 정성 비교](/assets/img/posts/diffeditor-boosting-accuracy-and-flexibility-on/figure8.jpg){: w="800" }
_그림 8. 위에서부터 객체 붙여넣기, 외형 교체, 객체 이동의 결과를 비교한다._

저자들은 원본에 없던 내용을 많이 만들어야 하는 사례의 한계로, 자동차 앞부분을 드래그해 차를 회전시키는 편집을 들었다. 기반 Stable Diffusion이 개별 객체의 3차원 구조를 충분히 파악하지 못하는 점을 이 난점의 가능한 원인으로 제시했다.
