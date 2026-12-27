---
title: "RealmDreamer: Text-Driven 3D Scene Generation with Inpainting and Depth Diffusion"
seo_title: "RealmDreamer 논문 리뷰: 텍스트로 3D 가우시안 장면 만들기"
date: 2026-11-25 14:07:26 +0900
permalink: /posts/realmdreamer-text-driven-3d-scene-generation-wit/
categories:
  - AI
  - Paper Review
tags: [paper-review, 3d-generation, gaussian-splatting, inpainting, depth-diffusion]
description: "RealmDreamer는 초기 점군을 조건으로 새 시점의 RGB와 깊이 표적을 생성하고, 이를 하나의 3D 가우시안 스플래팅 장면에 증류한다. 가림 부피가 초기화와 인페인팅에 어떻게 쓰이는지 살펴본다."
related: [ddim]
paper:
  authors: "Jaidev Shriram, Alex Trevithick, Lingjie Liu, Ravi Ramamoorthi"
  venue: "3DV 2025"
  presentation: "Poster"
  institutions: ["UC San Diego", "University of Pennsylvania"]
  notable_authors: ["Ravi Ramamoorthi"]
  url: "https://realmdreamer.github.io"
---

## 새 시점의 증류 표적에 기존 장면을 반영하는 이유

RealmDreamer는 텍스트 프롬프트와 카메라 자세를 받아 전방 장면을 3D 가우시안 스플래팅(3D Gaussian Splatting, 3DGS)으로 생성한다. DreamFusion과 ProlificDreamer처럼 사전학습된 2D 확산 모델에서 3D 표현으로 지식을 옮기는 방법은 주로 객체 합성에 쓰였다. 장면을 합성할 때는 카메라 이동에 따른 시차(parallax)로 앞쪽 표면에 가려져 있던 넓은 영역이 드러날 수 있다. Text2Room이나 LucidDreamer처럼 새 시점을 인페인팅(inpainting)해 장면을 순차적으로 확장하면, 한 시점에서 생성된 오류가 다음 시점을 채우는 조건에 들어갈 수 있다.

점수 증류 샘플링(score distillation sampling, SDS)에서는 현재 3D 표현을 한 카메라에서 렌더링한 영상 $x$에 시간 단계 $t$에 맞는 노이즈 $\epsilon$을 섞는다. 텍스트 조건 디노이저가 한 스텝으로 추정한 깨끗한 영상 $\hat x$를 기울기가 차단된 표적으로 두면, 논문이 제시한 SDS 손실은 다음과 같다.

$$
L_{\mathrm{sds}}
=
\mathbb{E}_{t,\epsilon}
\left[w(t)\lVert x-\hat{x}\rVert_2^2\right].
\tag{3}
$$

$w(t)$는 시간 단계별 오차 가중치이며, $t$의 표집 분포는 렌더에 섞이는 노이즈의 강도를 결정한다. RealmDreamer는 목표 시점에서 보이는 초기 점군과 채울 영역을 인페인팅 확산 모델의 조건으로 넣고, 여러 [DDIM](/posts/ddim/) 스텝을 거쳐 표적을 얻는다. 기존 장면 구조를 조건으로 삼아 표적 이미지의 변동을 줄이고, 각 시점의 표적을 하나의 3DGS에 반영한다. 증류에 필요한 시점별 영상은 이 과정에서 생성하므로 외부 다중 시점 영상이나 비디오가 필요하지 않다.

![점군 초기화, 인페인팅·깊이 증류, 장면 정제로 이어지는 RealmDreamer의 구성](/assets/img/posts/realmdreamer-text-driven-3d-scene-generation-wit/figure3.jpg){: w="800" }
_그림 3. 인페인팅 샘플은 외관 손실의 표적이자 깊이 확산 모델의 입력이다._

## 점군과 가림 부피로 가우시안 중심 초기화

3DGS의 각 가우시안은 3차원 중심 $\mu_i$, 스케일 벡터, 회전, 불투명도, RGB 색 $c_i$를 가진다. 영상 평면에 투영된 가우시안과 불투명도로 픽셀별 기여도 $\alpha_i$를 계산한다. $N$개의 가우시안을 카메라에서 가까운 순서로 정렬하면 픽셀 색 $C$는 다음과 같다.

$$
C
=
\sum_{i=1}^{N}
\alpha_i c_i
\prod_{j=1}^{i-1}(1-\alpha_j).
\tag{1}
$$

곱 항은 앞쪽 가우시안들을 지나 남은 투과율이다. 앞쪽 표면의 불투명도가 높으면 뒤쪽 가우시안의 색 기여가 작아진다. RealmDreamer는 다중 시점 촬영에서 복원한 희소 점군을 얻기 어려운 장면 생성 문제에서, 기준 이미지로부터 추정한 표면과 그 뒤에 가려진 공간에 초기 중심을 배치한다.

먼저 프롬프트 $T_{\mathrm{ref}}$에서 기준 이미지 $I_{\mathrm{ref}}$를 생성하고, 단안 깊이(monocular depth)와 기준 카메라 자세 $P_{\mathrm{ref}}$로 이미지의 픽셀을 3D 점에 대응시킨다. 이어 카메라를 좌우 보조 자세 $P_{\mathrm{aux}}$로 옮겨 새로 드러난 부분을 아웃페인팅(outpainting)하고, 생성한 픽셀도 깊이를 이용해 3D로 옮긴다. 기준 시점과 보조 시점에서 얻은 점을 합친 것이 초기 점군 $\mathcal P$다. 구현에서는 Stable Diffusion으로 아웃페인팅하고, Marigold가 예측한 상대 깊이를 DepthAnything의 절대 척도 깊이 예측에 정렬한다.

가림 부피(occlusion volume) $\mathcal O$는 장면의 복셀 격자에서 기준 자세 $P_{\mathrm{ref}}$로 보았을 때 $\mathcal P$에 가려지는 복셀 중심의 집합이다. 초기 가우시안 중심은 다음과 같이 정한다.

$$
\{\mu_i\}_{i=1}^{N}=\mathcal P\cup\mathcal O.
\tag{4}
$$

$\mathcal P$는 기준 이미지와 보조 이미지에서 추정한 표면의 위치를 제공한다. $\mathcal O$는 아직 표면이 추정되지 않은 공간에 초기 중심을 제공하며, 이후 목표 카메라에서 어느 픽셀을 채울지 정하는 데도 쓰인다.

## 가림 마스크와 앵커 손실

목표 카메라에서 초기 점군 $\mathcal P$와 가림 부피 $\mathcal O$를 렌더링한다. $\mathcal O$가 보이는 픽셀의 마스크 $M_{\mathrm{occl}}$은 $0$, 나머지는 $1$이다. 초기 점군이 목표 시점에서도 가림 부피를 가리면 해당 픽셀은 $1$을 유지한다. 같은 카메라에서 얻은 초기 점군의 RGB 렌더 $I_{\mathrm{pc}}$, 이 마스크, 프롬프트 $T_{\mathrm{ref}}$가 인페인팅 모델의 조건이다.

현재 3DGS의 RGB 렌더를 $x$라 하면 인코더 $E$는 잠재 변수 $z=E(x)$를 만든다. 표집한 시간 단계 $t$에 맞춰 $z$에 노이즈를 섞고, 그 결과인 $z_t$에서 여러 DDIM 스텝을 진행해 깨끗한 잠재 표적 $\hat z$를 얻는다. 디코더 $D$로 복원한 $\hat x=D(\hat z)$가 같은 카메라의 RGB 표적이다.

$$
\begin{aligned}
L_{\mathrm{inpaint}}
={}&
\lambda_{\mathrm{latent}}\lVert z-\hat z\rVert_2^2
+\lambda_{\mathrm{image}}\lVert x-\hat x\rVert_2^2 \\
&+\lambda_{\mathrm{lpips}}\operatorname{LPIPS}(x,\hat x)
+\lambda_{\mathrm{anchor}}
\lVert M_{\mathrm{occl}}(x-I_{\mathrm{pc}})\rVert_2^2.
\end{aligned}
\tag{5}
$$

각 $\lambda$는 해당 손실 항의 가중치다. 첫 두 항은 표적과의 차이를 잠재 공간과 픽셀 공간에서 줄이며, LPIPS 항은 RGB 영상의 지각적 차이를 줄인다. 앵커 항(anchor loss)은 $M_{\mathrm{occl}}=1$인 픽셀에서 현재 렌더 $x$를 초기 점군 렌더 $I_{\mathrm{pc}}$에 가깝게 유지한다. 새로 채울 픽셀에서는 $M_{\mathrm{occl}}=0$이어서 앵커 오차가 사라지므로 확산 표적에 맞춰 외관을 갱신할 수 있다.

구현은 Stable Diffusion 2.0의 인페인팅 변형에 이미지 가이던스 가중치 $1.8$, 텍스트 가이던스 가중치 $7.5$를 사용한다. 시간 단계는 $t\sim U(0.1,0.95)$에서 뽑는다. 저자들은 이미지 가이던스를 높였을 때 샘플의 전체적인 응집성이 좋아졌다고 보고한다.

## 인페인팅 샘플과 같은 시점의 깊이를 맞추는 상관 손실

최적화 초반의 RGB 렌더 $x$에는 빈 영역과 불완전한 구조가 남아 있을 수 있다. 깊이 확산 모델 Marigold는 인페인팅 샘플 $\hat x$를 조건으로 받아, 외관 표적에 합성된 내용에 대응하는 깊이 표적을 생성한다. 깊이 모델의 DDIM 샘플링은 표준 정규 노이즈 $d_1\sim\mathcal N(0,I)$에서 시작해 정규화된 깊이 맵을 예측한다.

같은 카메라에서 얻은 렌더 깊이와 샘플 깊이의 $i$번째 픽셀을 각각 $d_i$, $\hat d_i$라 하자. $n$은 픽셀 수이고, $\bar d=\frac{1}{n}\sum_{k=1}^{n}d_k$와 $\overline{\hat d}=\frac{1}{n}\sum_{k=1}^{n}\hat d_k$는 두 맵의 픽셀 평균이다. 이 표기로 식 (6)을 쓰면 다음과 같다.

$$
L_{\mathrm{depth}}
=
-\frac{
\sum_{i=1}^{n}(d_i-\bar d)(\hat d_i-\overline{\hat d})
}{
\sqrt{
\left(\sum_{i=1}^{n}(d_i-\bar d)^2\right)
\left(\sum_{i=1}^{n}(\hat d_i-\overline{\hat d})^2\right)
}
}.
\tag{6}
$$

분자는 대응하는 픽셀의 깊이가 각 맵의 평균에서 같은 방향으로 벗어나는 정도를 집계한다. 분모는 두 맵의 편차 크기로 이를 정규화한다. 앞의 음수 부호 때문에 이 손실의 최소화는 피어슨 상관계수(Pearson correlation)를 높이는 방향으로 작용한다.

식 (6)에서 렌더 깊이를 $d_i'=a d_i+b$로 바꾸면 평균을 뺀 편차는 $a(d_i-\bar d)$가 된다. 두 맵에 깊이 편차가 있고 $a>0$이면 분자와 분모의 배율이 소거되므로, 손실은 양의 배율과 오프셋 변화에 불변이다. 어느 한 맵의 깊이가 모든 픽셀에서 같으면 분모가 $0$이 되어 식 (6)의 상관계수가 정의되지 않는다.

점군 초기화 뒤의 3DGS 최적화에서는 외관 손실과 깊이 손실을 합한다.

$$
L_{\mathrm{init}}=L_{\mathrm{inpaint}}+L_{\mathrm{depth}}.
\tag{7}
$$

그림 3에서 기울기 차단 표시는 인페인팅 RGB 샘플에서 외관 손실로, 깊이 샘플에서 깊이 손실로, 정제 RGB 샘플에서 정제 손실로 이어지는 세 경로에 있다. 인페인팅과 깊이 증류에서 목표 카메라 하나에 대한 갱신은 다음과 같이 구성된다.

```text
x, d ← 현재 3DGS의 RGB와 깊이를 같은 카메라에서 렌더링
I_pc, M_occl ← 같은 카메라에서 초기 점군과 가림 부피로 조건 구성
z ← E(x)
z_t ← z에 시간 단계 t의 노이즈를 추가
z_hat ← z_t에서 시작해 T_ref, I_pc, M_occl 조건으로 DDIM 샘플링
x_hat ← D(z_hat)
d_hat ← 표준 정규 노이즈에서 시작해 x_hat 조건으로 깊이 DDIM 샘플링
3DGS ← 식 (5)의 z_hat과 x_hat, 식 (6)의 d_hat을 표적으로 써서 식 (7)로 갱신
```

## 낮은 노이즈와 샤프닝을 쓰는 장면 정제

인페인팅과 깊이 증류를 마친 뒤에도 기준 이미지 영역과 새로 채운 영역 사이에 외관 차이가 남을 수 있다. 정제 단계에서는 기준 이미지에 맞춰 DreamBooth로 개인화한 Stable Diffusion 2.0 텍스트-이미지 모델을 쓴다. 저자들은 인페인팅 단계의 이미지 조건이 빠지면서 커지는 표적의 변동을 줄이기 위해 노이즈 시간 단계의 표집 범위를 $t\sim U(0.1,0.3)$으로 좁혔다. 텍스트 가이던스 가중치는 $7.5$다.

정제 손실의 $L_{\mathrm{text}}$는 식 (5)의 구조를 따르며, 이 모델에서 샘플링한 잠재 표적 $\hat z$와 RGB 표적 $\hat x$를 사용한다. 이미지 공간의 확산 손실을 계산할 때는 RGB 표적에 샤프닝 필터(sharpening filter)를 적용한 $S(\hat x)$를 쓴다. 여기에 각 가우시안의 불투명도를 $0$이나 $1$에 가깝게 유도하는 손실 $L_{\mathrm{opacity}}$를 가중치 $\lambda_{\mathrm{opacity}}$로 더한다.

$$
L_{\mathrm{refine}}
=
L_{\mathrm{text}}+\lambda_{\mathrm{opacity}}L_{\mathrm{opacity}}.
\tag{8}
$$

![기준 이미지와 점군 초기화·인페인팅·정제 후의 렌더](/assets/img/posts/realmdreamer-text-driven-3d-scene-generation-wit/figure4.jpg){: w="800" }
_그림 4. 초기 점군의 빈 영역은 인페인팅 단계에서 채워지고, 정제 단계는 영역 사이의 외관과 세부를 다듬는다._

논문의 최적화되지 않은 초기화 구현에는 2.5시간이 걸렸다. 인페인팅·깊이 증류는 24 GB NVIDIA A10 GPU에서 15,000회 반복에 8시간이 걸렸고, 정제는 같은 GPU에서 3,000회 반복에 2.5시간이 걸렸다.

## 가림이 풀리는 카메라 경로에서의 장면 비교

저자들은 20개 프롬프트로 평가 세트를 구성했다. 전문가는 초기 장면을 웹 뷰어로 보면서 시차와 가림 해제(disocclusion)가 드러나는 카메라 자세를 직접 골랐다. 저자들의 정성 비교에서는 DreamFusion과 ProlificDreamer에 과포화된 색과 부정확한 장면 구조가 나타났다. Text2Room은 방 이외의 장면에서 프롬프트를 유지하기 어려웠고, LucidDreamer에는 새로 드러난 영역에 노이즈가 남는 사례가 있었다. 침실 장면을 비교한 원문 그림 2에서는 LucidDreamer에 RealmDreamer와 같은 입력을 주고 깊이 추정기도 갱신했다.

![애니메이션 스타일의 바다 장면에서 방법별로 비교한 두 시점의 렌더와 깊이 맵](/assets/img/posts/realmdreamer-text-driven-3d-scene-generation-wit/figure6.jpg){: w="800" }
_그림 6. 은하수 아래 바다에서 보트에 앉은 소년을 애니메이션 스타일로 묘사한 프롬프트의 결과를 비교한다._

표 1은 사용자 연구에서 각 기준선과 비교했을 때 참가자가 RealmDreamer의 결과를 선호한 비율이다.

| ProlificDreamer와 비교 | DreamFusion과 비교 | Text2Room과 비교 | LucidDreamer와 비교 |
|---:|---:|---:|---:|
| 95.5% | 94.5% | 88% | 88.5% |

정량 비교에서는 프롬프트와 렌더링 궤적을 맞췄다. 초기 자세에서 멀어질수록 품질이 크게 저하된 Text2Room의 CLIP 점수에 한해 초기 자세의 렌더를 사용했다. CLIP은 텍스트와 렌더의 정합성을, Inception Score(IS)는 렌더 품질을 평가한다. 깊이 피어슨 상관은 렌더 깊이와 DepthAnythingV2가 추정한 깊이를 비교한다. 정답 영상이 없어 정량 평가에서는 PSNR과 LPIPS를 생략했다.

| 방법 | CLIP × 100 ↑ | 깊이 피어슨 상관 ↑ | IS ↑ |
|---|---:|---:|---:|
| RealmDreamer | **31.69** | **0.89** | **6.99** |
| Text2Room | 28.11 | 0.77 | 5.10 |
| DreamFusion | 29.48 | 0.09 | 6.80 |
| ProlificDreamer | 29.39 | 0.16 | 6.89 |
| LucidDreamer | 29.97 | 0.80 | 5.73 |

표 2에서 DreamFusion과 ProlificDreamer의 IS는 RealmDreamer에 가까웠지만, 깊이 상관의 차이는 컸다. 이 실험의 깊이 상관은 단안 추정치를 기준으로 삼은 대리 지표다. 점수가 높을수록 대응 픽셀의 깊이가 각 맵의 평균에서 벗어나는 양상이 비슷하다는 뜻이다.

## 초기화·인페인팅 제거 실험에서의 발산

표 3은 그림 7의 박물관 흉상 프롬프트에서 구성 요소를 제거한 설정과 완전 모델을 비교한다. 인페인팅 모델을 제거한 설정에서는 일반 텍스트-이미지 확산 모델로 교체했다.

| 설정 | 깊이 피어슨 상관 ↑ | CLIP × 100 ↑ |
|---|---:|---:|
| 깊이 손실 제거 | 0.86 | 31.55 |
| 식 (4)의 초기화 제거 | 0.42 | 20.31 |
| 인페인팅 모델 제거 | 0.50 | 21.14 |
| 아웃페인팅 제거 | 0.79 | 31.00 |
| RealmDreamer | **0.90** | **33.10** |

두 지표의 하락 폭은 식 (4)의 중심 초기화를 제거했을 때와 인페인팅 모델을 교체했을 때 가장 컸다. 저자들은 두 설정에서 각각 최적화가 발산했다고 보고했다. 인페인팅 모델을 교체한 경우에는 증류 표적의 변동도 커졌다. 아웃페인팅을 빼고 기준 이미지로만 초기화하면 좌우 보조 시점에서 보완하던 영역의 품질이 저하됐다. 깊이 손실을 제거했을 때는 두 지표의 하락 폭이 가장 작았고, 좌우 렌더에서 배경 구조가 어긋나는 사례가 나타났다.

![초기화, 인페인팅, 깊이 손실, 아웃페인팅을 제거했을 때의 장면 비교](/assets/img/posts/realmdreamer-text-driven-3d-scene-generation-wit/figure7.jpg){: w="700" }
_그림 7. 화살표는 각 제거 실험에서 문제가 드러난 영역을 가리킨다._

## 한 장의 이미지에서 시작하는 전방 장면 합성

사용자가 이미지를 제공하면 그 이미지를 $I_{\mathrm{ref}}$로 쓰고, 이미지 캡셔닝(image captioning) 모델에서 얻은 설명을 $T_{\mathrm{ref}}$로 사용한다. 이후 점군 초기화와 증류는 같은 흐름을 따른다.

![회의실 입력 사진 한 장과 합성된 두 새 시점](/assets/img/posts/realmdreamer-text-driven-3d-scene-generation-wit/figure8.jpg){: w="700" }
_그림 8. 주어진 이미지를 기준 뷰로 삼아 새 시점에서 드러나는 영역을 생성한 예다._

논문이 검증한 범위는 전방 장면이다. 저자들은 장면이 복잡하고 시점 이동으로 새로 노출되는 영역이 크면 결과가 흐릿해질 수 있다고 보고한다. 360도 장면 생성을 위한 조건화와 학습 시간 단축은 후속 과제로 제시한다. [RealmDreamer 프로젝트 페이지](https://realmdreamer.github.io)
