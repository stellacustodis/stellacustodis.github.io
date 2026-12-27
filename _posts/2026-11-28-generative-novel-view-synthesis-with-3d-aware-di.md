---
title: "Generative Novel View Synthesis with 3D-Aware Diffusion Models"
seo_title: "3D 인식 확산 모델 논문 리뷰: 일관된 새 시점 이미지 합성"
date: 2026-11-28 20:51:26 +0900
permalink: /posts/generative-novel-view-synthesis-with-3d-aware-di/
categories:
  - AI
  - Paper Review
tags: [paper-review, novel-view-synthesis, diffusion, volume-rendering, multi-view]
description: "입력 영상의 3차원 특징을 목표 카메라에서 렌더링해 2차원 확산 모델을 조건화한다. 이미 합성한 프레임을 다음 생성에 활용해 카메라 경로에서 시점 간 일관성을 높인다."
related: [edm]
paper:
  authors: "Eric R. Chan, Koki Nagano, Matthew A. Chan, Alexander W. Bergman, Jeong Joon Park, Axel Levy, Miika Aittala, Shalini De Mello, Tero Karras, and Gordon Wetzstein"
  venue: "ICCV 2023"
  presentation: "Oral"
  institutions: ["Stanford University", "NVIDIA"]
  notable_authors: ["Tero Karras", "Gordon Wetzstein"]
---

## 관측 범위를 벗어나면 회귀 예측이 흐려지는 이유

새 시점 합성(novel view synthesis, NVS)은 입력 영상과 카메라 파라미터를 바탕으로 지정한 새 카메라 시점의 장면을 생성하는 문제다. 입력과 가까운 시점에서는 두 카메라가 보는 영역이 많이 겹쳐, 입력 영상의 특징을 3차원 공간에 배치한 뒤 재투영하는 방식으로 장면의 구조를 맞출 수 있다. 가림 영역이 새로 드러나는 시점에서는 입력 영상에 부합하는 결과가 여럿 가능하다. 후보마다 경계나 질감의 위치가 다르면, 제곱오차를 최소화하는 평균 예측에서 세부 묘사가 흐려진다.

![입력에 가까운 시점과 먼 시점에서의 회귀 및 생성 방식 비교](/assets/img/posts/generative-novel-view-synthesis-with-3d-aware-di/figure2.jpg){: w="700" }
_그림 2. 입력에서 더 멀어진 50번째 프레임에서 PixelNeRF의 소화전 윤곽이 크게 흐려진다._

생성 모델은 관측 범위 밖에서도 가능한 결과를 하나씩 표본으로 뽑을 수 있다. 3DiM은 입력 영상과 카메라 자세로 확산 모델을 조건화하고, 추론 중 여러 관측을 확률적 조건화로 통합한다. 기하 구조에 대한 사전 정보(geometry prior)가 약한 생성 방식에서는 연속 프레임에 같은 물체 구조를 유지하기 어렵다. 이 논문은 입력 영상의 특징을 3차원 볼륨에 배치하고, 목표 카메라에서 렌더링한 특징 영상으로 2차원 확산 모델을 조건화한다. 학습된 모델은 장면별 최적화 없이 입력 영상에서 목표 시점에 맞는 조건을 계산한다.

## 입력 카메라의 볼륨을 목표 카메라로 렌더링하기

$\boldsymbol{x}^{\mathrm{inputs}}$는 입력 영상 집합이고, $\mathbf P^{\mathrm{inputs}}$는 각 영상에 대응하는 카메라 파라미터 집합이다. $\mathbf P^{\mathrm{target}}$은 목표 카메라의 파라미터다. 각 카메라 파라미터에는 자세와 내부 파라미터가 포함된다. 합성의 목표는 식 (1)의 조건부 분포에서 목표 영상 $\boldsymbol{x}^{\mathrm{target}}$을 표본으로 얻는 것이다.

$$
p\!\left(
\boldsymbol{x}^{\mathrm{target}}
\mid
\boldsymbol{x}^{\mathrm{inputs}},
\mathbf P^{\mathrm{inputs}},
\mathbf P^{\mathrm{target}}
\right).
\tag{1}
$$

입력 한 장 $\boldsymbol{x}$에 대해 영상 변환 네트워크 $T$는 공간 위치마다 $cd$개 채널을 출력한다. 특징 격자의 높이와 너비를 $H_T, W_T$라고 두면, $H_T\times W_T\times(cd)$의 채널 축을 나누어 $H_T\times W_T\times d\times c$로 배열할 수 있다. 앞의 두 축은 입력 영상에 정렬된 위치이고, $d$는 깊이 축의 칸 수, $c$는 볼륨 셀마다 저장하는 특징 채널 수다. 일반적으로 $d=64$, $c=16$을 사용한다. 이렇게 만든 특징 볼륨 $W$는 입력 카메라 $\mathbf P$의 시야 절두체(view frustum)를 덮는다.

목표 카메라에서 광선을 쏘고, 광선 위의 3차원 점 $\mathbf r$에서 삼선형 보간(trilinear interpolation)으로 $w=W(\mathbf r)\in\mathbb R^c$를 읽는다. 다층 퍼셉트론(MLP) $f$는 이 값을 스칼라 밀도 $\tau$와 렌더링에 사용할 특징 벡터 $\mathbf c$로 바꾼다.

$$
(\tau,\mathbf c)=f(w).
\tag{2}
$$

볼륨 렌더링(volume rendering)은 밀도를 이용해 광선 위 각 위치의 기여도를 구하고, 그 가중치로 특징 벡터를 합친다. 목표 영상의 광선마다 이 계산을 수행하면 특징 영상 $F$가 만들어진다. 식 (3)은 입력 영상의 특징 계산, 입력 카메라에 맞춘 볼륨 배치, 목표 카메라에서의 렌더링을 묶어 나타낸다.

$$
F(\boldsymbol{x},\mathbf P,\mathbf P^{\mathrm{target}})
=
\operatorname{render}\!\left(
f\circ T(\boldsymbol{x}),\mathbf P,\mathbf P^{\mathrm{target}}
\right).
\tag{3}
$$

논문은 $T$에 DeepLabV3+를, $f$에 64채널의 2층 ReLU MLP를 사용한다. 모든 실험에서 입출력 영상의 해상도는 $128\times128$이다. 목표 시점에서 공간 위치가 대응하는 특징 영상 $F$와 잡음 영상 $y$를 채널 축으로 이어 붙인다. DDPM++ 기반 U-Net $U$는 이 입력과 잡음 표준편차 $\sigma$를 받아 깨끗한 목표 영상을 예측한다.

$$
D\!\left(
y;\boldsymbol{x}^{\mathrm{inputs}},\mathbf P^{\mathrm{inputs}},
\mathbf P^{\mathrm{target}},\sigma
\right)=U(y,F;\sigma).
\tag{4}
$$

![입력 특징의 3차원 배치, 목표 시점 렌더링, U-Net 잡음 제거 경로](/assets/img/posts/generative-novel-view-synthesis-with-3d-aware-di/figure3.png){: w="700" }
_그림 3. 입력 카메라의 특징 볼륨을 목표 카메라에서 렌더링해 U-Net의 조건으로 사용한다._

입력이 $n$장일 때는 영상마다 별도의 볼륨 $W_j$를 만든다. 목표 광선 위의 같은 점 $\mathbf r$을 각 입력 카메라의 볼륨 좌표계에서 찾아 $w_j=W_j(\mathbf r)$를 얻는다. 이 특징들을 평균한 뒤 디코더 $f$를 적용한다.

$$
(\tau,\mathbf c)
=
f\!\left(\frac{1}{n}\sum_{j=1}^{n}w_j\right).
\tag{5}
$$

$n=1$이면 식 (5)는 단일 입력의 식 (2)로 돌아간다. 여러 시점에서 구조나 외관을 더 많이 관측하면 관측과 양립하는 완성의 범위도 좁아진다.

## 같은 잡음 제거기로 평균을 예측하거나 표본을 생성하기

학습할 때는 같은 장면에서 목표 영상, 조건 영상, 각각의 카메라 파라미터를 뽑는다. 조건 영상 수는 매 반복에서 $\{1,2,3\}$ 중 균등하게 고르고, 잡음 표준편차 $\sigma$는 [EDM](/posts/edm/)의 학습 전략에 따라 표본을 뽑는다. 목표 영상에 가우시안 잡음 $\varepsilon$을 더한 뒤, 모델이 복원한 영상과 실제 목표 영상 사이의 제곱오차로 전체 네트워크를 처음부터 함께 학습한다.

$$
\begin{aligned}
L := {}&
\mathbb E_{
(\boldsymbol{x}^{\mathrm{target}},\boldsymbol{x}^{\mathrm{inputs}},
\mathbf P^{\mathrm{target}},\mathbf P^{\mathrm{inputs}})
\sim p_{\mathrm{data}}
}
\mathbb E_{\varepsilon\sim\mathcal N(0,\sigma^2\mathbf I)}
\\
&\left[
\left\|
D\!\left(
\boldsymbol{x}^{\mathrm{target}}+\varepsilon;
\boldsymbol{x}^{\mathrm{inputs}},\mathbf P^{\mathrm{inputs}},
\mathbf P^{\mathrm{target}},\sigma
\right)
-\boldsymbol{x}^{\mathrm{target}}
\right\|_2^2
\right].
\end{aligned}
\tag{6}
$$

바깥 기댓값은 같은 장면에서 뽑은 영상과 카메라 조합에 대한 평균이고, 안쪽 기댓값은 주어진 $\sigma$에서 목표 영상에 더하는 잡음에 대한 평균이다. 학습 중에는 $U$에 비누출 증강(non-leaking augmentation)을 적용하고, 조건 영상에도 소량의 무작위 잡음을 더한다.

식 (6)의 제곱오차에서 잡음 영상 $y$, 입력 영상, 카메라 파라미터, $\sigma$를 묶어 $q$라고 하자. 깨끗한 목표 영상을 확률변수 $X$, 조건부 평균을 $\mu(q)=\mathbb E[X\mid q]$, 이 조건에서 모델이 내놓는 영상을 $a$로 두면 다음과 같이 전개할 수 있다.

$$
\mathbb E[\|a-X\|_2^2\mid q]
=
\|a-\mu(q)\|_2^2
+
\mathbb E[\|X-\mu(q)\|_2^2\mid q].
$$

교차항은 $\mathbb E[X-\mu(q)\mid q]=0$이어서 사라진다. 오른쪽 둘째 항은 $a$에 의존하지 않으므로, 조건 $q$에서 제곱오차를 최소화하는 예측은 $\mu(q)$다. 논문의 결정론적 한 스텝 추론(One-Step)은 같은 학습 모델로 잡음 제거를 한 번 수행한다. 실험에서 이 방식은 픽셀 회귀와 비슷한 평균 추정 동작을 보였다.

반복 샘플링은 최대 잡음 수준의 가우시안 영상에서 시작해 잡음 수준을 0까지 낮춘다. 논문은 결정론적 2차 샘플러를 사용해 25스텝 이내로 합성한다. 초기 잡음을 새로 뽑으면 같은 관측과 목표 카메라에서도 다른 영상을 얻을 수 있다. 특징 영상 $F$는 현재 잡음 영상이나 잡음 수준에 의존하지 않으므로, 입력 조건과 목표 카메라를 정한 뒤 한 번 렌더링해 샘플러가 요청하는 $U$ 평가에 재사용한다.

```text
F = 입력 볼륨을 목표 카메라로 렌더링한 특징 영상
y0 = 최대 잡음 수준의 가우시안 영상

잡음 제거(y, σ) = U(y, F; σ)
목표 영상 = 2차 샘플러(y0, 잡음 수준 수열, 잡음 제거)
```

## 직전 프레임과 과거 관측을 함께 쓰는 카메라 경로

원본 영상만 조건으로 삼아 각 프레임을 독립적으로 뽑으면, 가림 영역의 세부 구조가 시점마다 달라질 수 있다. 자기회귀(autoregressive) 생성은 이미 합성한 영상과 그 카메라 파라미터를 다음 목표 시점의 조건에 보탠다. 논문의 기본 설정은 원본 입력과 직전 생성 프레임을 사용하고, 생성 이력이 충분하면 다른 과거 프레임 중 다섯 장을 무작위로 추가한다. 직전 프레임은 새 시점과 바로 앞 시점이 겹치는 영역의 단서를 주고, 과거 프레임은 경로가 이미 지나온 영역을 다시 볼 때 단서를 제공한다. 조건이나 목표 카메라가 달라지면 새 프레임에 맞춰 $F$를 렌더링한다.

![독립 샘플링과 자기회귀 조건화의 자동차 후면 비교](/assets/img/posts/generative-novel-view-synthesis-with-3d-aware-di/figure11.png){: w="700" }
_그림 11. 자기회귀 조건화(아래)를 적용하면 독립 생성(위)보다 프레임 사이에서 자동차 후미등 형태가 더 일관되게 유지된다._

## ShapeNet 자동차에서 갈린 분포 품질과 픽셀 점수

ShapeNet 자동차 실험에서는 학습용 자동차 2,458대에 대해 구면 위에 시점을 무작위로 배치해 대당 50장의 렌더링을 사용한다. 테스트에는 자동차 704대와 대당 250장의 아르키메데스 나선 경로 렌더링을 사용한다. 평가를 시작할 때 주어지는 영상은 한 장이며, 제안 모델의 독립 생성과 자기회귀 생성을 각각 평가했다.

FID와 KID는 합성 영상 집합과 기준 영상 집합의 분포를 비교한다. LPIPS와 DISTS는 목표 시점의 정답 영상과 지각적 유사도를 비교한다. PSNR은 픽셀 오차에 기반하고 SSIM은 구조적 유사도를 측정한다. 입력에서 가려진 영역을 여러 방식으로 완성할 수 있으면, 기준 영상의 분포를 잘 재현하는 방식과 특정 정답 영상에 가까운 예측을 내는 방식의 순위가 달라질 수 있다.

_표 1. ShapeNet 자동차의 단일 입력 시점 합성. 3DiM 행은 해당 연구의 보고값이다._

| 모델 | FID ↓ | LPIPS ↓ | DISTS ↓ | PSNR ↑ | SSIM ↑ |
|---|---:|---:|---:|---:|---:|
| PixelNeRF | 65.83 | 0.146 | 0.203 | 23.2 | 0.90 |
| ViewFormer | 20.82 | 0.146 | 0.161 | 19.0 | 0.83 |
| EG3D-PTI | 27.23 | 0.150 | 0.310 | 19.0 | 0.85 |
| 3DiM (자기회귀) | 8.99 | — | — | 21.01 | 0.57 |
| 제안 모델 · Explicit | 8.09 | 0.129 | 0.158 | 19.1 | 0.86 |
| 제안 모델 · Geom.-Free | 16.68 | 0.342 | 0.329 | 13.1 | 0.74 |
| 제안 모델 · One-Step | 42.07 | 0.150 | 0.178 | 23.2 | 0.91 |
| 제안 모델 · Full (자기회귀) | 11.08 | 0.120 | 0.146 | 20.6 | 0.89 |
| 제안 모델 · Full (독립 생성) | 6.47 | 0.104 | 0.145 | 20.7 | 0.89 |

독립 생성 Full은 보고된 FID·LPIPS·DISTS에서 가장 낮은 값을 기록했다. One-Step은 PixelNeRF와 PSNR이 같고 SSIM이 조금 높았으며, FID는 독립 생성 Full이 더 낮았다. 정성 비교에서 PixelNeRF는 흐린 평균에 가까운 영상을 만들었다. ViewFormer는 선명한 영상을 생성했으나 헤드라이트 모양처럼 입력에서 보이는 세부 특징을 일부 놓쳤다. 논문의 그림 5는 같은 입력과 목표 카메라에서 생성한 표본 50개로 픽셀별 표준편차를 계산했다. 입력에서 가려져 있던 영역의 픽셀이 표본마다 더 크게 달라졌다.

중간 표현을 바꾼 비교에서는 3차원 조건을 쓰는 변형들이 입력 영상을 직접 이어 붙이는 Geom.-Free보다 낮은 LPIPS와 DISTS를 기록했다. MLP 디코더를 뺀 Explicit는 논문에서 조금 더 빠르다고 보고됐고, 독립 생성 Full은 표의 다섯 지표에서 Explicit보다 좋은 값을 얻었다. 저자들은 모델 용량과 교차 어텐션(cross-attention)이 기하 사전 정보 없이 조건화하는 설계의 성능을 개선할 가능성도 언급한다.

자기회귀 Full은 독립 생성 Full보다 FID가 높았다. 자기회귀 설정끼리 비교하면 FID와 PSNR은 3DiM이, SSIM은 제안 모델이 앞섰다. 이 비교에서 제안 모델은 전체 학습 가능 파라미터 9,000만 개와 확산 25스텝을, 3DiM은 파라미터 4억 7,100만 개와 확산 512스텝을 사용했다.

## Matterport3D에서 가림 뒤를 생성하고 같은 방향으로 돌아오기

Matterport3D에서는 제공된 61/18 학습·테스트 분할에서 이동 경로를 뽑아 학습 영상 6,000개와 테스트 영상 200개를 구성했다. 학습 입력의 절반은 목표 프레임의 10프레임 이내에서 고르고, 나머지는 같은 영상 전체에서 무작위로 골랐다. 평가에서는 테스트 영상마다 무작위 프레임 한 장을 입력으로 주고, 테스트 카메라 경로를 따라 10개 프레임을 자기회귀로 생성해 모두 평가했다. 저자들은 10프레임을 넘어서면 입력과 목표 카메라의 시야가 겹치는 경우가 드물어져, 대응하는 정답 프레임과의 비교가 덜 의미 있다고 설명한다.

비교 모델의 출력은 지표를 계산하기 전에 제안 모델과 같은 $128\times128$ 해상도로 다운샘플링했다. 저자들은 10프레임 평가의 2,000장처럼 표본 수가 작을 때의 추정 편향을 고려해 FID 대신 KID를 사용했다.

_표 2. Matterport3D의 단일 입력 시점 합성. SynSin-6X와 GeoGPT의 렌더링은 LOTR 저자들이 제공했으며, 제안 모델과 LOTR의 평가에 사용된 경로와 다른 무작위 경로에서 얻었다._

| 생성 프레임 수 | 모델 | KID ↓ | LPIPS ↓ | DISTS ↓ | PSNR ↑ | SSIM ↑ |
|---:|---|---:|---:|---:|---:|---:|
| 10 | Look Outside the Room (LOTR) | 0.050 | 0.33 | 0.27 | 16.57 | 0.49 |
| 10 | 제안 모델 | 0.002 | 0.14 | 0.14 | 20.80 | 0.71 |
| 5 | SynSin-6X | 0.072 | 0.48 | 0.34 | 14.89 | 0.41 |
| 5 | GeoGPT | 0.039 | 0.33 | 0.27 | 16.47 | 0.49 |
| 5 | LOTR | 0.027 | 0.25 | 0.22 | 18.00 | 0.55 |
| 5 | 제안 모델 | 0.002 | 0.09 | 0.11 | 22.79 | 0.79 |

제안 모델은 5프레임과 10프레임 평가 모두에서 LOTR보다 다섯 지표가 우수했다. 논문의 그림 8에서 One-Step 예측은 입력에서 멀어지면서 흐려졌다. 반복 샘플링에 자기회귀 조건화를 결합한 방식은 입력에서 완전히 가려졌던 영역까지 그럴듯하게 합성했다.

루프 폐쇄(loop closure) 실험에서 그림 9가 비교하는 방향은 $0^\circ\to15^\circ\to45^\circ\to15^\circ$다. 같은 $15^\circ$ 방향을 다시 방문했을 때 제안 모델은 LOTR보다 앞서 생성한 영상의 장면 배치를 더 잘 유지했다.

![Matterport3D에서 15도 방향을 다시 방문하는 루프 폐쇄 비교](/assets/img/posts/generative-novel-view-synthesis-with-3d-aware-di/figure9.jpg){: w="700" }
_그림 9. 열 B와 D는 같은 방향을 처음 바라본 시점과 다시 방문한 시점이다._

## CO3D 소화전에서 배경까지 포함한 시점 합성

CO3D(Common Objects in 3D)에서는 배경을 포함한 소화전 범주를 사용했다. RGB 영상 726개를 학습과 테스트에 95 대 5로 나눴다. 대부분의 영상은 소화전 주위를 $60^\circ$에서 $360^\circ$ 범위로 이동하며 촬영했고, 약 200프레임으로 구성된다. 장면 크기, 카메라 내부 파라미터, 조명과 배경이 달라지는 실사 조건이다. 학습에 물체 마스크가 필요한 ViewFormer는 정성 비교에만 포함됐다.

_표 3. 배경을 포함한 CO3D 소화전의 단일 입력 시점 합성._

| 모델 | KID ↓ | LPIPS ↓ | DISTS ↓ | PSNR ↑ | SSIM ↑ |
|---|---:|---:|---:|---:|---:|
| PixelNeRF | 0.210 | 0.705 | 0.487 | 16.26 | 0.271 |
| 제안 모델 · One-Step | 0.106 | 0.641 | 0.492 | 16.78 | 0.331 |
| 제안 모델 · Full | 0.012 | 0.369 | 0.446 | 15.48 | 0.266 |

Full은 KID·LPIPS·DISTS가 가장 낮았고, One-Step은 PSNR·SSIM이 가장 높았다. PixelNeRF와 비교하면 One-Step의 LPIPS는 낮고 DISTS는 높았다. 입력에서 먼 시점의 예시에서는 PixelNeRF에 큰 아티팩트가 나타났고, 제안 모델은 소화전과 주변 배경을 모두 선명하게 생성했다.

![CO3D 소화전의 목표 시점에서 전경과 배경 합성 비교](/assets/img/posts/generative-novel-view-synthesis-with-3d-aware-di/figure10.jpg){: w="800" }
_그림 10. 네 목표 프레임에서 실제 영상과 PixelNeRF, ViewFormer, 제안 모델의 결과를 비교한다._

## COLMAP 재구성으로 본 일관성과 남은 드리프트

저자들은 생성 시퀀스의 기하 일관성을 평가하기 위해 COLMAP으로 점군을 복원하고, 정답 영상에서 복원한 점군과의 챔퍼 거리(Chamfer distance)를 계산했다. 여러 프레임에서 같은 구조가 반복해서 관측되면, 서로 대응하는 위치를 바탕으로 형태가 뚜렷한 점군을 얻을 수 있다. 논문의 그림 6은 ShapeNet, Matterport3D, CO3D에서 생성한 시퀀스로부터 정답 영상의 재구성과 유사한 조밀한 점군을 얻은 예를 보여준다.

저자들은 어려운 실사 경로에서 작은 불일치와 드리프트가 남는다고 보고한다. 단일 영상으로 합성을 시작할 수 있는 것은 추론 조건이며, 학습에는 정확한 카메라 자세를 갖춘 다중 시점 감독이 필요하다. 논문 구현의 출력 해상도는 $128\times128$로 제한되며, 확산 샘플링은 대화형 시각화에 충분히 빠르지 않았다.
