---
title: "Collaborative Score Distillation for Consistent Visual Synthesis"
seo_title: "Collaborative Score Distillation 논문 리뷰: 일관된 영상·3D 편집"
date: 2026-11-28 11:36:06 +0900
permalink: /posts/collaborative-score-distillation-for-consistent/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, score-distillation, svgd, visual-editing]
description: "여러 이미지의 증류 갱신을 커널로 연결하는 CSD와, 원본 이미지의 노이즈 예측을 기준선으로 쓰는 CSD-Edit를 살펴본다. 파노라마·비디오·NeRF 편집과 텍스트 기반 3D 생성에서 어떤 일관성을 측정했는지 비교한다."
related: [ldm]
paper:
  authors: "Subin Kim, Kyungmin Lee, June Suk Choi, Jongheon Jeong, Kihyuk Sohn, Jinwoo Shin"
  venue: "NeurIPS 2023"
  presentation: "Poster"
  institutions: ["KAIST", "Google Research"]
  url: "https://subin-kim-cv.github.io/CSD"
  arxiv: "https://arxiv.org/abs/2307.04787v1"
---

## 파노라마·영상·3D 장면의 편집 일관성

파노라마의 겹치는 패치, 비디오의 여러 프레임, 3D 장면의 여러 시점은 같은 내용을 공유한다. 각 이미지를 텍스트 조건으로 따로 편집하면 패치 경계에서 색이 달라지거나 같은 물체가 프레임마다 다른 모습으로 바뀔 수 있다. 협업 스코어 증류(Collaborative Score Distillation, CSD)는 여러 이미지를 한 배치로 다루고 이미지 사이의 유사도를 증류 갱신에 반영한다. 편집용 변형인 CSD-Edit는 원본 이미지의 조건부 노이즈 예측을 기준선으로 삼아 원본의 구조와 세부를 보존하면서 지시를 반영한다.

![여러 이미지에서 얻은 증류 신호를 생성기 갱신에 사용하는 CSD-Edit 개요](/assets/img/posts/collaborative-score-distillation-for-consistent/figure1.jpg){: w="800" }
_그림 1. 편집 대상에 따라 파노라마 패치, 비디오 프레임, 3D 장면의 렌더링 뷰를 묶어 갱신한다._

## SDS가 노이즈 예측을 생성기 갱신으로 바꾸는 법

[DreamFusion](/posts/dreamfusion-text-to-3d-using-2d-diffusion/)의 스코어 증류 샘플링(Score Distillation Sampling, SDS)은 사전학습된 이미지 확산 모델을 이용해 미분 가능한 생성기 $g$를 최적화한다. $x=g(\theta)$는 파라미터 $\theta$로 생성한 이미지다. 확산 시점 $t$의 순방향 분포 $q(x_t\mid x)$는 평균 $\alpha_t x$, 공분산 $\sigma_t^2 I$인 가우시안이므로, 표준 가우시안 노이즈 $\epsilon$을 뽑아 $x_t=\alpha_t x+\sigma_t\epsilon$으로 표현할 수 있다. 논문 식 (1)에는 노이즈 계수에도 $\alpha_t$가 인쇄되어 있다. 위 샘플링 표현의 $\sigma_t$는 §2.1의 공분산에서 나온다.

$p_\phi^\omega(x_t;y,t)$는 텍스트 $y$에 대해 분류기 없는 가이던스(classifier-free guidance, CFG)를 적용한 목표 분포다. 식 (2)의 가이던스는 무조건부 노이즈 예측에 텍스트 조건을 추가했을 때의 예측 차이를 $\omega_y$배해 더한다. 식 (4)의 목적함수는 $q(x_t\mid x)$와 $p_\phi^\omega(x_t;y,t)$ 사이의 쿨백–라이블러(Kullback–Leibler, KL) 발산을 $\alpha_t/\sigma_t$로 가중해 평균한다. 생성기 최적화는 이 목적함수를 줄여, 현재 이미지에 노이즈를 더했을 때의 분포를 텍스트 조건부 확산 모델이 부여하는 분포에 가깝게 옮긴다.

이미지 표현을 $D$차원 열벡터로 두고 $J_g=\partial x/\partial\theta$라 하면, 식 (5)의 갱신을 다음과 같이 쓸 수 있다.

$$
\nabla_\theta \mathcal L_{\mathrm{SDS}}
=
\mathbb E_{t,\epsilon}
\left[
w(t)J_g^\top
\left(\epsilon_\phi^\omega(x_t;y,t)-\epsilon\right)
\right].
$$

매 갱신에서 $t\sim\mathcal U(t_{\min},t_{\max})$와 $\epsilon$을 뽑는다. 예측값에서 실제 주입한 $\epsilon$을 빼는 것은 기울기 추정의 분산을 줄이기 위한 것이다. $w(t)$는 시점별 기여를 조정하고, $J_g^\top$은 $D$차원 오차를 생성기 파라미터 공간으로 전달한다. 구현에서는 계산 비용이 큰 확산 U-Net의 야코비안을 생략하고 이 신호를 생성기 쪽으로 역전파한다.

DreamFusion에서는 여러 렌더링 뷰가 신경 복사장(Neural Radiance Field, [NeRF](/posts/nerf-representing-scenes-as-neural-radiance-fiel/))의 파라미터를 공유한다. CSD는 이미지 공간에도 결합을 추가해, 한 이미지의 증류 갱신 신호를 구성할 때 같은 배치에 있는 다른 이미지의 노이즈 예측을 참조한다.

## 노이즈가 섞인 입자 사이에서 증류 오차를 공유하는 커널

슈타인 변분 경사 하강법(Stein variational gradient descent, SVGD)은 분포 $q$를 목표 분포 $p$에 가깝게 옮기는 방향을 구한다. 목표 스코어 $\nabla_x\log p(x)$는 각 위치에서 로그 밀도가 증가하는 방향이다. 식 (6)은 매끄러운 벡터장 $f:\mathbb R^D\to\mathbb R^D$에 대해 스코어와 이동 방향의 내적에 벡터장의 발산을 더하고, 이를 $q$에서 평균한다. 첫 항은 이동이 목표 로그 밀도에 미치는 영향을, 발산 항은 이동에 따른 국소적인 팽창과 수축을 반영한다. 논문이 둔 경계 조건에서 기댓값을 $p$에 대해 취하면 두 항이 상쇄된다. 벡터장을 재생 커널 힐베르트 공간(reproducing kernel Hilbert space, RKHS)으로 제한하면 입자 간 커널과 그 미분으로 갱신을 표현할 수 있다.

부록 A는 확산 시점 $t$의 텍스트 조건부 스코어를 노이즈 예측으로 근사한다.

$$
\nabla_{x_t^{(i)}}\log p_\phi(x_t^{(i)};y,t)
\approx
-\frac{\epsilon_\phi(x_t^{(i)};y,t)}{\sigma_t}.
$$

식 (10)의 첫 등식은 이 이미지 공간의 스코어를 연쇄법칙으로 생성기 파라미터에 연결한다. 식 (8)에서는 그 전달에 앞서 다른 입자의 신호를 모은다. $N$개 이미지 $x^{(i)}=g(\theta_i)$에 대해, 같은 갱신에서 고른 $t$에서 갱신 대상 $i$와 신호를 제공하는 $j$의 노이즈 표현을 비교한다. 기본 방사 기저 함수(radial basis function, RBF) 커널은 다음과 같다.

$$
k(a,b)=\exp\!\left(-\frac{\lVert a-b\rVert_2^2}{h}\right),
\qquad a,b\in\mathbb R^D,\quad h>0.
$$

식 (8)에서 노이즈 오차를 집계하는 부분은 다음과 같다.

$$
\frac{w(t)}{N}\sum_{j=1}^N
k(x_t^{(j)},x_t^{(i)})
\left(\epsilon_\phi^\omega(x_t^{(j)};y,t)-\epsilon\right).
$$

노이즈 표현 사이의 거리가 가까울수록 입자 $j$의 오차에 더 큰 가중치가 붙는다. 식 (8)은 이 합을 입자 수 $N$으로 나누므로, 커널 값은 각 입자의 상대적 기여와 집계된 신호의 크기에 모두 영향을 준다. 전체 갱신에는 커널 미분 항도 들어간다. 두 항을 합친 이미지 공간의 신호는 $x^{(i)}$의 생성기 야코비안을 통해 전달한다. 입자가 하나라면 자기 자신과의 RBF 값이 1이고 그 점에서 커널 미분은 0이므로, 갱신은 SDS와 같아진다.

식 (8)은 입력을 순서 없는 이미지 집합으로 다룬다. 어떤 이미지를 함께 갱신할지는 작업별로 정하고, 선택된 집합에서 어느 쌍이 강하게 결합할지는 커널이 결정한다.

## 원본 이미지의 조건부 예측을 기준선으로 쓰는 CSD-Edit

CSD-Edit는 편집 대상을 원본의 파라미터로 초기화하고, 확산 모델을 고정한 채 대상을 최적화한다. Instruct-Pix2Pix는 같은 노이즈 입력 $z$에서 무조건부 예측 $e_\varnothing(z)$, 원본 이미지 조건부 예측 $e_s(z)$, 원본과 지시문 $y$를 함께 넣은 예측 $e_{s,y}(z)$를 계산한다. 식 (3)을 이미지 가이던스와 텍스트 가이던스로 묶으면 다음과 같다.

$$
\begin{aligned}
B_{\omega_s}(z)
&= e_\varnothing(z)
   +\omega_s\bigl(e_s(z)-e_\varnothing(z)\bigr),\\
e_{\mathrm{edit}}(z)
&= B_{\omega_s}(z)
   +\omega_y\bigl(e_{s,y}(z)-e_s(z)\bigr).
\end{aligned}
$$

$\omega_s$는 원본 이미지 조건의 영향을 조절한다. $\omega_y$는 원본 조건을 유지한 상태에서 지시문을 추가했을 때의 예측 차이에 곱한다. 식 (9)는 편집 대상의 노이즈 표현 $x_t^{(i)}$에서 얻은 $e_{\mathrm{edit}}$에서, 대응 원본의 노이즈 표현 $\tilde x_t^{(i)}$에서 얻은 기준선 $B_{\omega_s}$를 뺀다. 원본 이미지가 기준 조건을 제공하므로 CSD-Edit에서 사용자가 넣는 텍스트는 편집 지시 하나다. 델타 디노이징 스코어([Delta Denoising Score](/posts/delta-denoising-score/), DDS)는 기준선도 텍스트로 지정하므로 원본과 대상의 프롬프트를 각각 사용한다.

식 (3)과 식 (9)의 차분을 전개하면 다음 두 성분이 남는다.

$$
\begin{aligned}
\Delta E_t^{(i)}
={}& B_{\omega_s}(x_t^{(i)})
     -B_{\omega_s}(\tilde x_t^{(i)}) \\
 &+\omega_y\bigl(e_{s,y}(x_t^{(i)})-e_s(x_t^{(i)})\bigr).
\end{aligned}
$$

두 노이즈 입력이 같을 때 첫 줄이 소거되어 지시문에 따른 예측 차이만 남는다. 편집이 진행되어 두 입력이 달라지면 이미지 조건부 예측의 차이도 갱신에 들어간다.

원문 식 (9)에서 오차의 인덱스는 갱신 대상 $i$다. 오차 항만 묶으면 $\Delta E_t^{(i)}$에 $\frac{w(t)}{N}\sum_{j=1}^N k(x_t^{(j)},x_t^{(i)})$를 곱한다. 앞선 식 (8)에서는 입자 $j$마다 노이즈 예측 오차가 달라지므로, 각 오차에 커널 가중치를 곱한 뒤 더한다.

식 (8)과 식 (9)에는 모두 커널의 첫 번째 인수에 대한 미분 항이 더해진다. 논문은 이 항을 입자 쏠림을 줄이는 반발 항으로 설명한다. RBF 커널의 이 미분 벡터는 첫 번째 입자에서 두 번째 입자를 향한다. 항등 생성기와 양의 $w(t)$에서 인쇄된 미분 항만으로 경사 하강을 하면, 갱신 대상인 두 번째 입자가 첫 번째 입자 쪽으로 움직인다.

## 512×512 겹침 패치에서 파노라마를 편집하는 법

파노라마를 $512\times512$ 정사각형으로 축소하면 편집 입력의 화면 비율이 달라진다. 원래 크기에서 패치별로 독립 편집하면 겹치는 위치에 서로 다른 편집이 들어갈 수 있다. CSD-Edit는 Stable Diffusion의 잠재 공간에서 원본 해상도 기준 $512\times512$에 해당하는 겹침 패치를 사용한다. 인코딩하면 각 공간 축의 길이가 8분의 1이 되므로, 잠재 공간에서는 한 변이 64인 패치를 스트라이드 16으로 자른다. 논문의 $1920\times512$ 예에서는 패치 12개 중 4개를 한 배치에 사용했다.

선택한 패치들의 갱신 신호를 파노라마 좌표에 모을 때는 겹치는 위치의 기울기를 더하고, 해당 위치를 덮은 패치 수로 나눈다. 이렇게 하면 여러 패치에 포함된 위치가 그 횟수만큼 큰 갱신을 받는 일을 줄일 수 있다. 부록 B.1의 영역별 편집에서는 각 지시 영역과 패치가 겹치는 면적을 해당 텍스트 조건부 예측의 가중치로 사용한다. 패치마다 이 가중치의 합을 1로 맞춰, 영역 경계에 걸친 패치에는 여러 지시의 신호가 함께 들어가도록 한다.

저자들은 화면 비율이 3을 넘는 파노라마 32장에 다섯 가지 화풍 지시를 적용했다. 이미지 가이던스는 1.5로 두었으며, 그림 5는 텍스트 가이던스 $\omega_y\in\{3.0,5.0,7.5,10.0\}$에서의 결과를 비교한다. [CLIP](/posts/transferable-visual-models-from-natural-language/) 이미지 유사도는 원본과 편집 결과의 유사성을, CLIP 방향 유사도는 이미지의 변화가 텍스트의 변화 방향과 얼마나 맞는지를 측정한다. 그림 5에서 방향 유사도가 비슷한 구간을 비교하면, CSD-Edit가 축소 후 Instruct-Pix2Pix를 적용한 방법과 Instruct-Pix2Pix에 [MultiDiffusion](/posts/multidiffusion/)을 결합한 방법보다 원본과의 이미지 유사도가 높았다.

![패치별 편집, MultiDiffusion, CSD-Edit의 파노라마 화풍 변환 비교](/assets/img/posts/collaborative-score-distillation-for-consistent/figure2.jpg){: w="700" }
_그림 2. 반 고흐 화풍 편집의 정성 비교. 독립 편집에서는 강물에 패치 경계가 보인다. $\omega_y=7.5$와 $15$에서 MultiDiffusion과 CSD-Edit의 화풍 반영 정도를 비교한다._

## DAVIS 영상의 프레임을 한 배치에서 갱신하기

비디오 편집에서는 프레임을 무작위로 뽑아 함께 갱신한다. DAVIS 2017 실험에서는 각 시퀀스에서 $1920\times1080$ 프레임 24개를 선택하고, 각각 $512\times512$로 변환한 뒤 인코딩했다. CLIP 방향 유사도는 지시와 편집 변화의 정렬을 측정한다. 시간적 일관성은 연속 프레임 사이의 CLIP 이미지 일관성과 학습된 지각 거리(Learned Perceptual Image Patch Similarity, LPIPS)로 평가했다.

_표 1. DAVIS 2017 비디오 편집 비교_

| 방법 | CLIP 방향 유사도 ↑ | CLIP 이미지 일관성 ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| FateZero | 0.314 | 0.948 | 0.267 |
| Pix2Video | 0.230 | 0.949 | 0.283 |
| CSD-Edit | **0.320** | **0.957** | **0.236** |

표 1에서 CSD-Edit는 두 제로샷(zero-shot) 기준 방법보다 지시 방향에 더 잘 정렬됐고, 인접 프레임 간 지각 거리도 더 작았다. 대규모 비디오 데이터에서 학습한 Gen-1은 그림 3의 정성 비교에 포함됐다. 이 예에서 CSD-Edit는 인물의 움직임과 배경의 배치를 유지하면서 프레임에 비슷한 색조를 적용했다.

![DAVIS lucia 시퀀스의 화풍 편집 결과 비교](/assets/img/posts/collaborative-score-distillation-for-consistent/figure3.jpg){: w="700" }
_그림 3. 모네 화풍을 적용한 DAVIS의 lucia 시퀀스에서 프레임별 편집 결과를 비교한다._

## NeRF의 학습 뷰를 배치로 교체한 결과

재구성된 NeRF를 편집할 때, 편집한 학습 이미지가 시점마다 다른 얼굴이나 색을 보여주면 같은 3D 장면을 최적화하는 데 상충하는 관측이 들어간다. CSD-Edit는 학습 뷰를 함께 편집한 뒤 그 결과로 NeRF를 미세조정한다. 부록 D.3의 실험에서는 Nerfstudio의 nerfacto를 30,000스텝 사전학습했다. 이후 CSD-Edit는 NeRF 갱신 2,000스텝마다 중복 없이 뽑은 학습 뷰 16개를 함께 편집했다. 비교 대상인 Instruct-NeRF2NeRF(IN2N)는 10스텝마다 뷰 하나를 편집했다.

_표 2. 3D NeRF 장면 편집 비교_

| 방법 | CLIP 방향 유사도 ↑ | CLIP 이미지 일관성 ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| IN2N | 0.230 | 0.994 | 0.048 |
| CSD-Edit | **0.239** | **0.995** | **0.043** |

표 2의 일관성 지표는 학습에 쓰지 않은 시점에서 렌더링한 영상의 연속 프레임을 비교한다. 두 방법의 CLIP 이미지 일관성 차이는 0.001이고, CSD-Edit의 LPIPS는 0.005 낮았다. 표의 차이에는 학습 뷰를 교체하는 주기와 배치 구성의 영향도 포함된다.

![Fangzhou NeRF의 애니메이션 스타일과 얼굴 표정 편집 비교](/assets/img/posts/collaborative-score-distillation-for-consistent/figure4.jpg){: w="800" }
_그림 4. 새 시점에서 렌더링한 Fangzhou 장면. 왼쪽은 애니메이션 화풍으로 바꾼 얼굴, 오른쪽은 미소를 적용한 얼굴로 IN2N 결과에는 수염도 보인다._

## 네 시점의 증류 신호로 처음부터 3D 객체를 생성하기

원본 이미지가 없는 텍스트 기반 3D 생성에는 CSD를 적용했다. 연구진은 Stable-DreamFusion 재구현에서 좌표 기반 다층 퍼셉트론 NeRF를 처음부터 학습했고, DeepFloyd-IF-XL-v1.0을 확산 모델로 사용했다. DreamFusion 갤러리에서 고른 프롬프트 30개에 대해 SDS와 CSD를 같은 시드로 비교했다. 배치 크기는 4였고, 총 10,000스텝을 최적화했다.

이 설정에서는 $64\times64$로 렌더링한 뷰 사이의 LPIPS를 RBF 커널의 거리로 사용했다. 대역폭은 $h=\mathrm{med}^2/\log B$로 정했다. $\mathrm{med}$는 배치 내 뷰 쌍의 LPIPS 거리 중앙값이고, $B$는 배치 크기다. 논문은 LPIPS 기반 커널이 $\ell_2$ 거리 기반 커널보다 계산 비용이 크다고 밝힌다. 이 생성 실험 한 회에는 A100 80GB 한 장에서 약 5시간이 걸렸다.

_표 3. Stable-DreamFusion 기반 텍스트-3D 생성 비교_

| 방법 | RGB 뷰 CLIP 유사도 ↑ | 깊이 뷰 CLIP 유사도 ↑ | FID ↓ |
|---|---:|---:|---:|
| SDS | 0.437 | 0.322 | 259.4 |
| CSD | **0.447** | **0.345** | **247.1** |

표 3은 고도각을 30도로 고정하고 방위각을 30도씩 바꿔 렌더링한 결과를 바탕으로 한다. 두 CLIP 열은 각각 텍스처가 있는 RGB 뷰와 텍스처를 제외한 깊이 뷰를 입력 프롬프트에 비교한 값이다. 프레셰 인셉션 거리(Fréchet Inception Distance, FID)는 렌더링한 RGB 이미지와 ImageNet 검증 이미지 사이에서 계산했다. 이 설정에서 CSD는 두 종류의 뷰 모두에서 프롬프트와의 CLIP 유사도가 더 높았고, RGB 이미지의 FID는 더 낮았다. 부록의 정성 비교에서는 여러 얼굴이 한 객체에 나타나는 야누스(Janus) 현상이 줄거나, 같은 시드에서 큰 형태와 색을 유지하면서 세부가 달라진 사례를 제시했다.

![SDS와 CSD의 3D 객체 및 시점 조건부 이미지 생성 비교](/assets/img/posts/collaborative-score-distillation-for-consistent/figure6.jpg){: w="800" }
_그림 6. 왼쪽은 3D 객체의 RGB·깊이 렌더링이고, 오른쪽은 시점별 프롬프트를 조건으로 생성한 2D 이미지다._

## SVGD와 원본 기준선을 제거했을 때의 변화

영상에 모자를 추가하는 실험에서 SVGD를 제거하자 파란 모자와 빨간 모자가 프레임에 따라 섞였다. 주입한 무작위 노이즈를 기준선으로 사용한 경우에는 다리와 배경의 세부가 흐려졌다.

![SVGD 제거와 무작위 노이즈 기준선의 영상 편집 비교](/assets/img/posts/collaborative-score-distillation-for-consistent/figure7.jpg){: w="800" }
_그림 7. 같은 모자 추가 지시에서 SVGD 유무와 기준선 선택에 따른 편집 결과를 비교한다._

부록 C는 파노라마 16장에 다섯 가지 화풍을 적용해 같은 두 요소를 비교했다. 그림 8에서 CLIP 방향 유사도가 비슷한 구간을 비교하면, SVGD를 제거하거나 무작위 노이즈를 기준선으로 사용했을 때 원본과의 CLIP 이미지 유사도가 더 낮았다.

## 모서리 이음새와 영상 깜빡임이 남는 조건

CSD-Edit의 편집 범위는 Instruct-Pix2Pix의 능력에 의존한다. 저자들은 시점을 바꾸거나, 특정 객체 하나에만 변화를 국한하거나, 이미지 안의 객체를 재배치하는 지시가 어려울 수 있다고 밝힌다. 모델이 학습 데이터에서 물려받은 편향은 지시와 관계없는 내용의 변화로 이어질 수 있다.

겹침 위치의 기울기를 정규화해도, 파노라마 모서리처럼 관련 패치가 자주 선택되지 않는 곳에는 경계 흔적이 남을 수 있다. 비디오에서도 공동 갱신 뒤 깜빡임이 관찰됐다. 저자들은 이를 Stable Diffusion 오토인코더의 영상 압축 한계와 연결하고, 비디오 데이터로 학습한 확산 모델의 활용을 후속 방향으로 제시한다. 일관된 편집이 허위 시각 콘텐츠 제작에 악용될 가능성도 지적한다.

![지시와 관계없는 내용 변화 및 패치 경계 흔적이 남은 사례](/assets/img/posts/collaborative-score-distillation-for-consistent/figure14.jpg){: w="800" }
_그림 14. 위는 꽃을 붉은 장미로 바꾸라는 지시가 나무에도 적용된 사례다. 아래는 오래된 사진으로 바꾸는 과정에서 오른쪽 가장자리에 세로 경계가 남은 사례다._
