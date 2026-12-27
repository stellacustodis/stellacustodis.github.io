---
title: "Adaptive Sliding Score Distillation for Zero-Shot Video Editing"
seo_title: "ASSD 논문 리뷰: 스코어 증류로 하는 제로샷 비디오 편집"
date: 2026-11-28 09:18:00 +0900
permalink: /posts/zero-shot-video-editing-through-adaptive-sliding/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-editing, diffusion, score-distillation, zero-shot]
description: "ASSD는 영상 확산 모델을 고정한 채 원본 영상의 잠재 표현을 갱신한다. 기준 분기의 노이즈 예측을 선택적으로 평활화하고 이미지 모델의 보조 신호와 원본 어텐션을 결합해 편집 강도와 원본 보존을 조절한다."
related: [ldm]
paper:
  authors: "Lianghan Zhu, Yanqi Bao, Jing Huo, Jing Wu, Yu-Kun Lai, Wenbin Li, Yang Gao"
  venue: "Pattern Recognition 2027"
  institutions: ["Nanjing University", "Cardiff University"]
  arxiv: "https://arxiv.org/abs/2406.04888v2"
---

## 역변환에서 원본 잠재 표현의 직접 갱신으로

텍스트로 영상 속 지프를 람보르기니로 바꿀 때는 차체의 형태를 바꾸면서 배경과 차량의 움직임을 유지해야 한다. 적응형 슬라이딩 점수 증류(Adaptive Sliding Score Distillation, ASSD)는 사전 학습된 확산 모델의 가중치를 고정하고 원본 영상의 잠재 표현(latent representation)을 직접 최적화한다. 영상 모델의 두 노이즈 예측으로 갱신 방향을 구하고, 프레임 간 평활화와 이미지 모델의 보조 신호, 원본 특징을 읽는 어텐션으로 편집 범위를 조절한다.

Tune-A-Video는 입력 영상 한 편으로 사전 학습 모델을 미세 조정하는 원샷(one-shot) 접근이다. FateZero와 Video-P2P 같은 제로샷(zero-shot) 편집은 DDIM 역변환(inversion) 계열 기법으로 원본의 정보를 담은 노이즈 잠재를 구한 뒤, 프롬프트와 어텐션을 제어하며 편집 영상을 복원한다. FLATTEN은 광학 흐름(optical flow)으로 프레임 사이의 어텐션을 안내하고, TokenFlow는 특징 대응을 이용해 편집을 다른 프레임으로 전달한다. 논문은 DDIM 역변환을 사용해도 이후 복원 과정에서 편집할 필요가 없는 구조나 움직임이 달라질 수 있다고 지적한다.

직접 갱신의 출발점은 DreamFusion에서 사용한 점수 증류 샘플링(Score Distillation Sampling, SDS)이다. 사전 학습된 이미지 확산 모델의 예측에서 최적화 방향을 얻는 방식이다. 이미지 편집용 델타 노이즈 제거 점수(Delta Denoising Score, DDS)는 여기에 원본 프롬프트를 받는 기준 분기를 추가한다. 식 (3)의 두 예측은 각각 편집 중인 잠재와 목표 프롬프트, 원본 잠재와 원본 프롬프트에 대응한다. 두 예측에 공통으로 나타나는 성분은 차이에서 소거되므로, 차이는 목표 편집에 필요한 변화의 방향을 추정하는 데 쓰인다. Video-DDS는 이 계산을 프레임 시퀀스 전체로 확장한다.

## 두 분기의 단일 스텝 예측과 Video-DDS 갱신

인코더 $\mathcal E$는 원본 영상 $X_0=\{x_0^1,\ldots,x_0^N\}$을 $N$개 프레임의 잠재 시퀀스로 변환한다. $i\in\{1,\ldots,N\}$는 영상의 프레임 번호이고, $t\in\{1,\ldots,T\}$는 확산 과정의 시점이다. 원본 잠재는 $\hat Z_0=\mathcal E(X_0)$, 원본에서 초기화해 최적화할 편집 잠재는 $Z_0(\phi)$로 둔다. $y$와 $y^*$는 각각 원본과 목표 프롬프트의 텍스트 조건이다.

식 (1)의 순방향 과정은 깨끗한 잠재 $Z_0$에 가우시안 노이즈 $\epsilon$을 섞는다. 분산 스케줄 $\beta_s$가 정하는 누적 계수 $\bar\alpha_t=\prod_{s=1}^{t}(1-\beta_s)$가 원본 신호와 노이즈의 비중을 결정한다.

$$
Z_t=\sqrt{\bar\alpha_t}Z_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
$$

사전 학습에서 3D 노이즈 제거 U-Net $\epsilon_\theta$는 식 (2)의 예측 오차 $\|\epsilon-\epsilon_\theta(Z_t,t,y)\|_2^2$의 기댓값을 최소화한다. 편집 단계에서는 두 분기에 같은 확산 시점 $t$와 노이즈 $\epsilon$을 사용한다. 편집 잠재와 목표 조건으로 얻은 예측을 $a_t$, 원본 잠재와 원본 조건으로 얻은 예측을 $b_t$로 둔다. 식 (3)과 (4)에서 예측기의 위첨자 $w$는 분류기 없는 가이던스(classifier-free guidance, CFG)의 가중치를 뜻한다. 식 (4)는 시퀀스 전체에서 두 예측 차이의 제곱 노름을 정의한다. 식 (5)의 잠재 갱신 방향을 두 예측의 축약 기호로 쓰면 다음과 같다.

$$
\nabla_\phi\mathcal L_{\mathrm{Video\text{-}DDS}}
=(a_t-b_t)\frac{\partial Z}{\partial\phi}.
$$

$a_t-b_t$가 잠재 공간의 갱신 신호이고, 오른쪽의 잠재 야코비안이 그 신호를 최적화 변수 $\phi$에 전달한다. 식 (4)의 제곱 노름을 예측기를 거쳐 미분하면 연쇄법칙에 따라 예측기의 입력 야코비안도 생긴다. 위 식은 논문에서 실제 잠재 갱신에 사용하는 방향이다.

Video-DDS 결과에는 편집 대상 주변의 아티팩트와 의도하지 않은 색 변화가 나타났다. 논문은 이 현상을 오염(contamination)이라고 부르고, 영상 확산 모델의 한 스텝 예측 오차를 원인 후보로 본다. 저자들은 $t=250$과 $t=750$에서 Stable Diffusion, ModelScopeT2V, ZeroScope의 단일 스텝 노이즈 예측으로 복원한 잠재를 시각화했다. $t=750$의 예시에서는 두 영상 모델의 결과에 색과 형태 왜곡이 더 두드러진다. [원문 그림 5](https://arxiv.org/pdf/2406.04888v2#page=6)

식 (1)을 $Z_0$에 대해 풀면 이 시각화에서 노이즈 예측 오차가 복원 결과에 어떻게 반영되는지 알 수 있다. 같은 $Z_t$에서 실제 노이즈 $\epsilon$과 예측값 $\tilde\epsilon$으로 각각 복원한 결과의 차이는 $\bar\alpha_t>0$일 때 다음과 같다.

$$
\widetilde Z_0-Z_0
=-\sqrt{\frac{1-\bar\alpha_t}{\bar\alpha_t}}\,
  (\tilde\epsilon-\epsilon).
$$

노이즈 예측 오차가 같아도 $\bar\alpha_t$가 작을수록 그 오차가 복원된 잠재에 더 크게 반영된다.

## 기준 분기의 세 프레임 평활화와 시간축 마스크

편집 분기의 예측은 목표에 맞춰 대상을 바꾸므로 프레임마다 달라질 수 있다. ASSD는 원본 조건을 받는 기준 분기의 예측이 시간축에서 더 완만하리라는 가정으로 시작한다. $b_t^i$를 같은 확산 시점 $t$에서 얻은 $i$번째 기준 프레임의 노이즈 예측이라 하면, 식 (6)의 $\operatorname{Smooth}$는 두 이웃이 있는 프레임에 다음 가중합을 적용한다.

$$
\operatorname{Smooth}(b_t^i)
=\gamma_{i-1}b_t^{i-1}+\gamma_i b_t^i+\gamma_{i+1}b_t^{i+1},
\qquad \gamma_{i-1}+\gamma_i+\gamma_{i+1}=1.
$$

실험에서 중앙 가중치는 $0.67$이고 양쪽 가중치는 같다. 가중치 합 조건에 따라 양쪽은 각각 $(1-0.67)/2=0.165$다. 이 창은 $t$를 고정하고 프레임 축 $i$를 따라 이동한다. 식은 양옆 프레임을 모두 참조하므로 첫 프레임과 마지막 프레임에는 별도의 경계 처리가 필요하다.

영상 전체에 같은 평활화를 적용하면 의도한 편집의 시간 변화까지 약해져 흐려질 수 있다. 식 (7)은 두 예측의 원소별 차이 $D_t=|a_t-b_t|$에서 마스크 $m$을 만든다. $u$를 프레임 축을 제외한 나머지 좌표로 두면, 각 좌표의 임계값은 영상 전체의 시간축 최댓값에서 $\tau$를 뺀 값이다.

$$
m_{i,u}=
\begin{cases}
1, & D_t[i,u]<\max_{1\le j\le N}D_t[j,u]-\tau,\\
0, & \text{그 외}.
\end{cases}
$$

같은 $u$의 임계값을 모든 프레임에 적용하며, 임계값과 같은 원소에는 $0$이 들어간다. $D_t$를 고정하면 $\tau$가 커질수록 임계값이 내려가므로 $m=1$인 위치의 집합은 그대로이거나 줄어든다. 식 (8)을 기준 예측에 해당하는 항끼리 묶으면 갱신 방향은 다음과 같다. $\odot$는 원소별 곱이다.

$$
\nabla_\phi\mathcal L_{\mathrm{ASSD}}
=
\left[
a_t-
\left(
m\odot\operatorname{Smooth}(b_t)
+(1-m)\odot b_t
\right)
\right]\frac{\partial Z}{\partial\phi}.
$$

$m=1$인 위치에서는 평활화한 기준 예측을 빼고, $m=0$인 위치에서는 Video-DDS의 원래 차이를 쓴다. 편집 분기 예측 $a_t$는 두 경우에 공통이다. 세 프레임 창은 평활화한 예측을 만들고, 영상 전체의 시간축 최댓값은 그 예측을 적용할 위치를 정하는 데 쓰인다.

![기준·편집 분기의 노이즈 예측과 슬라이딩 창을 이용한 ASSD 갱신 도식](/assets/img/posts/zero-shot-video-editing-through-adaptive-sliding/figure2.jpg){: w="800" }
_그림 2. 기준·편집 분기의 예측 차이를 잠재 갱신에 쓰고, 슬라이딩 창과 마스크로 기준 예측의 평활화 범위를 정한다._

## 선택 프레임의 이미지 DDS와 원본 공간 특징 주입

이미지 기반 공동 가이던스(Image-based Joint Guidance)는 고정 간격으로 고른 프레임에 Stable Diffusion V1.5의 DDS 신호를 더한다. $\epsilon_\Omega^\omega$를 이 이미지 모델의 가이던스를 적용한 노이즈 예측기라 하고, $z_t^i$와 $\hat z_t^i$를 각각 편집 및 기준 잠재의 $i$번째 프레임이라 하면, 식 (9)의 프레임별 갱신 방향은 다음과 같다.

$$
\nabla_\phi\mathcal L_{\mathrm{DDS\text{-}StableDiffusion}}
=
\left(
\epsilon_\Omega^\omega(z_t^i,y^*,t)
-\epsilon_\Omega^\omega(\hat z_t^i,y,t)
\right)\frac{\partial z^i}{\partial\phi}.
$$

식 (10)은 영상 전체에서 구한 ASSD 기울기와 선택 프레임에서 얻은 이미지 DDS 기울기를 합한다. 이미지 모델은 선택된 프레임에서 편집 세부사항을 보정할 신호를 제공하고, 영상 모델은 프레임 시퀀스의 시간적 관계를 반영한 갱신 신호를 제공한다. 프레임을 고정 간격으로 고르는 설계는 이미지 모델의 평가 횟수를 제한한다.

가중 어텐션 융합(Weighted Attention Fusion)은 편집 분기 U-Net의 마지막 일부 공간 자기 어텐션(spatial self-attention) 층에 적용한다. 이 층에서 $z^i$와 $\hat z^i$는 각각 편집 분기와 기준 분기의 같은 프레임에 대응하는 입력이다. $W_q$, $W_k$, $W_v$는 쿼리·키·값을 만드는 선형 투영이고, 쿼리와 키의 내적은 $\sqrt d$로 나눈다. 식 (11)과 (12)는 편집 분기의 쿼리를 공유하며 키와 값의 출처가 다르다.

$$
\begin{aligned}
\operatorname{SelfAttn}_i
&=\operatorname{Softmax}\left(
\frac{W_q(z^i)W_k(z^i)^\top}{\sqrt d}
\right)W_v(z^i),\\
\operatorname{RefAttn}_i
&=\operatorname{Softmax}\left(
\frac{W_q(z^i)W_k(\hat z^i)^\top}{\sqrt d}
\right)W_v(\hat z^i).
\end{aligned}
$$

각 쿼리가 키 위치에 부여한 가중치로 값을 모으므로 두 출력은 편집 쿼리의 공간 좌표를 공유한다. 식 (13)은 이 두 출력을 섞는다.

$$
\operatorname{AttnFusion}_i
=(1-\lambda)\operatorname{SelfAttn}_i+\lambda\operatorname{RefAttn}_i,
\qquad \lambda\in[0,1].
$$

$\lambda=0$에서는 편집 분기의 자기 어텐션이 그대로 쓰인다. $\lambda=1$에서는 편집 쿼리가 기준 분기의 키와 값만 읽는다. 논문은 대부분의 사례에서 $\lambda=0.8$을 사용했다. 이 융합은 편집 분기의 노이즈 예측 $a_t$를 계산하는 과정에 들어가므로, 원본 특징이 식 (8)의 갱신 방향에 영향을 준다.

```text
원본 영상의 인코딩으로 기준 잠재와 편집 잠재를 초기화한다
각 잠재 갱신 반복에서
    같은 확산 시점과 노이즈로 기준·편집 분기의 입력을 만든다
    기준 분기의 예측과 공간 특징을 구한다
    지정된 공간 층에서 기준 특징을 읽어 편집 분기의 예측을 구한다
    두 예측으로 ASSD 기울기를 계산한다
    선택 프레임의 이미지 DDS 기울기를 더해 SGD로 편집 잠재를 갱신한다
디코더로 갱신된 잠재를 편집 영상으로 변환한다
```

## 형태를 바꾸는 편집과 미편집 영역의 보존

저자들은 DAVIS, WebVid, YouTube 등에서 30개가 넘는 텍스트·영상 쌍을 모으고 각 영상에서 8개 또는 16개의 프레임을 균등 간격으로 선택했다. ModelScopeT2V와 ZeroScope를 기반으로 각 반복에서 한 확산 시점의 예측으로 갱신 방향을 구했다. 영상 한 편의 잠재를 학습률 $0.1$의 SGD로 200회 갱신하는 데 단일 V100 GPU에서 약 3~4분이 걸렸다.

정성 비교에서 ControlVideo와 Tune-A-Video는 대상의 형태를 바꿀 수 있었고, 배경까지 달라진 사례가 있었다. FateZero, FLATTEN, TokenFlow의 결과는 미편집 영역의 구조를 더 잘 유지하는 경향을 보였으며, 대상의 형태가 원본에 가깝게 남은 사례가 있었다. ASSD는 배를 돛단배로 바꾼 예시에서 수평선과 하늘색을 원본과 비슷하게 유지했다.

![토끼, 에펠탑, 배의 형태를 바꾸는 영상 편집 결과 비교](/assets/img/posts/zero-shot-video-editing-through-adaptive-sliding/figure3.jpg){: w="800" }
_그림 3. 토끼에서 개, 에펠탑에서 자유의 여신상, 배에서 돛단배로 바꾸는 편집을 비교한다._

표 1의 CLIP 텍스트 정렬은 편집 프레임의 이미지 임베딩과 목표 프롬프트 임베딩 사이 평균 코사인 유사도다. CLIP 프레임 일관성은 편집 영상 내 프레임 임베딩 사이의 평균 코사인 유사도다. 사용자 평가에서는 참가자 40명이 세 기준마다 여섯 방법 중 가장 나은 결과를 골랐다. 정렬은 목표 문장과의 일치도, 일관성은 프레임 간 일관성과 인접 프레임의 움직임 연속성, 보존은 원본의 움직임 패턴과 미편집 영역의 유지 정도를 뜻한다. 사용자 평가 열은 각 방법이 해당 기준에서 최고로 선택된 비율을 표시한다.

| 방법 | CLIP 텍스트 정렬 | CLIP 프레임 일관성 | 사용자 정렬 (%) | 사용자 일관성 (%) | 사용자 보존 (%) |
|---|---:|---:|---:|---:|---:|
| Tune-A-Video | 0.2988 | 0.9086 | 19.06 | 2.64 | 4.25 |
| FateZero | 0.2738 | 0.9324 | 20.63 | 26.17 | **30.62** |
| ControlVideo | 0.2916 | 0.9301 | 8.48 | 5.30 | 3.70 |
| FLATTEN | 0.2931 | 0.9249 | 14.82 | 17.99 | 11.11 |
| TokenFlow | 0.2910 | 0.9561 | 12.67 | 20.11 | 24.40 |
| ASSD | 0.2899 | 0.9113 | **24.34** | **27.79** | 25.93 |

ASSD는 두 CLIP 지표에서 모두 6개 방법 중 5위였고, 사용자 평가의 텍스트 정렬과 일관성에서는 가장 자주 선택됐다. CLIP 프레임 일관성의 관측 대상은 프레임 간 의미 유사도다. 물체가 인접 프레임에서 같은 정체성을 유지하며 연속적으로 움직이는지는 별도의 판단이 필요하다. CLIP 텍스트 정렬은 편집 결과를 목표 문장과 비교하고, 사용자 보존 평가는 편집 결과를 원본 영상과 비교한다. 보존 평가에서는 FateZero가 가장 자주 선택됐다. 저자들은 정성 비교에서 FateZero의 편집이 주로 색과 질감에 집중된 점을 이 결과와 연결했다.

## 구성 요소별 오염 감소와 기준 어텐션 가중치

구성 요소 제거 실험(ablation study)은 지프를 람보르기니로, 다람쥐를 토끼로 바꾸는 예시를 비교한다. Video-DDS에서 지프 차체에 퍼졌던 색 왜곡은 적응형 평활화를 적용한 행에서 줄었다. 가중 어텐션 융합을 더한 행에서는 차량 색이 원본에 가까워졌고, 다람쥐 예시에서 당근에 남은 색 왜곡은 이미지 DDS를 더한 마지막 행에서 줄었다. 이 비교는 각 구성을 차례로 추가했을 때의 정성 관찰이다.

![Video-DDS부터 적응형 평활화, 가중 어텐션 융합, 이미지 DDS를 추가한 결과 비교](/assets/img/posts/zero-shot-video-editing-through-adaptive-sliding/figure4.jpg){: w="700" }
_그림 4. 지프와 다람쥐 편집에서 구성 요소를 추가할 때 대상 주변의 오염과 세부 묘사가 어떻게 달라지는지 비교한다._

고양이를 개로 바꾸는 그림 7의 예시에서는 $\lambda$가 작을수록 편집이 강해지고 색 왜곡이 두드러진다. $\lambda=0.2$와 $\lambda=0$에서는 대상의 얼굴과 주변에 강한 색 왜곡이 보인다. 기준 비중이 큰 열은 원본의 색과 배경을 더 많이 유지하며 대상의 외형 변화도 완만하다.

![고양이를 개로 편집할 때 가중 어텐션 융합의 람다를 바꾼 결과](/assets/img/posts/zero-shot-video-editing-through-adaptive-sliding/figure7.jpg){: w="700" }
_그림 7. 각 열은 다른 $\lambda$ 값을, 세로 방향은 프레임 순서를 나타낸다._

저자들이 밝힌 성능 한계는 사전 학습된 영상 확산 모델이 얼마나 유효한 갱신 방향을 제공하느냐에 달려 있다. 시간축에서 기준 예측을 조정하고 선택 프레임에 이미지 모델 신호를 보태는 구성에서도, 영상 전체를 갱신할 때는 기반 영상 모델의 예측을 사용한다. 보고된 품질과 실행 시간은 8개 또는 16개 프레임을 사용한 설정의 결과다. 더 긴 시퀀스에서 같은 특성이 유지되는지는 별도의 검증이 필요하다.
