---
title: "XCube: Large-Scale 3D Generative Modeling using Sparse Voxel Hierarchies"
seo_title: "XCube 논문 리뷰: 희소 복셀 계층으로 큰 3D 장면 생성하기"
date: 2026-11-28 08:40:12 +0900
permalink: /posts/xcube-large-scale-3d-generative-modeling-using-s/
categories:
  - AI
  - Paper Review
tags: [paper-review, 3d-generation, sparse-voxels, latent-diffusion, scene-generation]
description: "XCube는 거친 격자에서 장면의 전체 구조를 생성하고, 이를 조건으로 표면 주변의 세밀한 복셀을 생성한다. 희소 구조 VAE와 계층별 잠재 확산을 결합해 최대 유효 해상도 1024³의 3D 객체와 도로 장면을 합성한다."
related: [auto-encoding-variational-bayes, ddpm, diffusion-models-beat-gans]
paper:
  authors: "Xuanchi Ren, Jiahui Huang, Xiaohui Zeng, Ken Museth, Sanja Fidler, Francis Williams"
  venue: "CVPR 2024"
  presentation: "Highlight"
  institutions: ["NVIDIA", "University of Toronto", "Vector Institute"]
  notable_authors: ["Sanja Fidler"]
---

## 장면 배치와 표면 세부 구조를 나누는 희소 복셀 계층

도로의 배치와 차량의 얇은 구조를 같은 3D 장면에 담으려면 넓은 공간과 작은 구조를 함께 표현해야 한다. XCube는 표면 주변에 활성 복셀을 배치하는 희소 복셀 계층(sparse voxel hierarchy)을 사용한다. 거친 격자에서 전체 구조를 생성한 뒤 그 구조를 조건으로 세밀한 격자를 채운다. 가장 세밀한 격자의 유효 해상도는 최대 $1024^3$이며, 복셀 속성으로 복호화한 절단 부호 거리 함수(truncated signed distance function, TSDF)에서 메시를 추출할 수 있다.

2D 이미지 사전분포를 역렌더링으로 3D에 옮기는 방법은 대규모 이미지 데이터의 다양성을 활용한다. 논문은 이 계열에서 시점 간 형상이 일관되지 않는 문제와 샘플별 최적화 비용을 지적한다. 2D·3D 혼합 방법은 이미지에서 얻은 다양성과 3D 사전분포가 제공하는 공간 일관성을 결합한다. XCube는 3D 데이터에서 직접 학습한 사전분포를 대규모 장면 생성으로 확장하기 위해, 장면의 배치와 표면의 세부 구조를 서로 다른 해상도에서 모델링한다.

거친 단계부터 세밀한 단계까지 $L$개의 복셀 격자를 $\mathcal G=\{G_1,\ldots,G_L\}$, 각 격자에 대응하는 복셀별 속성을 $\mathcal A=\{A_1,\ldots,A_L\}$로 둔다. $G_l$은 레벨 $l$의 활성 복셀 위치를 나타내고, $A_l$은 그 위치에 대응하는 법선이나 의미 레이블 등의 값을 담는다. $G_{l+1}$의 활성 복셀은 $G_l$의 활성 영역 안에 놓인다. 거친 단계에서 정한 공간 범위가 다음 단계에서 세부 구조를 생성할 영역이 된다.

![XCube의 희소 구조 VAE와 계층별 잠재 확산](/assets/img/posts/xcube-large-scale-3d-generative-modeling-using-s/figure2.jpg){: w="800" }
_그림 2. 왼쪽의 VAE는 레벨별 격자와 속성을 잠재 표현으로 압축한다. 오른쪽의 생성 과정에서는 복호화한 격자와 속성이 다음 레벨의 확산 조건이 된다._

## 복셀 구조와 연속·이산 속성을 함께 복호화하는 VAE

복셀의 활성 여부와 의미 레이블은 이산적이고, 법선과 거리는 연속적이다. 희소 구조 변분 오토인코더(sparse structure variational autoencoder, VAE)는 레벨마다 이들을 하나의 연속 잠재 격자 $X_l$로 압축한다. 전체 잠재 격자 계층은 $\mathcal X=\{X_1,\ldots,X_L\}$이다. 인코더는 희소 합성곱과 최대 풀링을 번갈아 적용해 공간 해상도를 낮춘다. $l\geq 2$에서 $X_l$은 바로 앞 단계인 $G_{l-1}$과 복셀 크기와 격자 구조를 공유한다. 첫 잠재 격자 $X_1$은 밀집 격자이며, 그림 2에서는 구조가 드러나도록 희소 격자처럼 그렸다.

디코더는 $X_l$에서 시작해 복셀을 여덟 자식 영역으로 분할하고, 예측한 마스크에 따라 불필요한 위치를 가지치기한다. 여러 업샘플링 층을 거쳐 $G_l$의 해상도에 도달하며, 이 과정에서 입력 잠재 격자에 없던 세부 복셀 위치도 예측한다.

레벨 $l$의 인코더 $q_\phi(X_l\mid G_l,A_l)$에서 잠재 표본을 뽑고, 디코더가 예측한 격자와 속성을 각각 $\tilde G_l$, $\tilde A_l$로 둔다. 식 (6)의 $q_\phi(X_l)$는 해당 입력에 대한 사후분포를 가리킨다.

$$
\mathcal L_l^{\mathrm{VAE}}
=
\mathbb E_{G_l,A_l}\!\left[
  \mathbb E_{X_l\sim q_\phi}\!\left[
    \mathrm{BCE}(G_l,\tilde G_l)
    +\mathcal L_l^{\mathrm{Attr}}(A_l,\tilde A_l)
  \right]
  +\lambda\,\mathrm{KL}\!\left(q_\phi(X_l)\,\|\,p(X_l)\right)
\right].
\tag{6}
$$

이진 교차 엔트로피(binary cross entropy, BCE)는 어느 복셀이 활성인지 감독하고, $\mathcal L_l^{\mathrm{Attr}}$는 법선, 의미 레이블, TSDF 같은 복셀별 값의 예측을 감독한다. 쿨백–라이블러 발산(Kullback–Leibler divergence, KL)은 잠재 사후분포를 표준 가우시안 사전분포 $p(X_l)=\mathcal N(0,I)$ 쪽으로 정규화한다. $\lambda$는 재구성 손실에 대한 이 항의 비중을 조절한다.

ShapeNet 의자의 $16^3\rightarrow128^3$ VAE에서 점진적 가지치기를 한 번의 가지치기로 바꾸자 격자 IoU(intersection over union)가 92.88%에서 89.68%로 낮아지고 GPU 메모리 사용량은 3배로 늘었다. 이 설정에서는 중간 단계부터 후보 복셀을 줄이는 처리가 메모리 사용량을 낮추면서 격자 재구성 정확도도 높였다.

## 복호화한 거친 격자를 조건으로 쓰는 잠재 확산

전역 조건 $c$는 선택 사항이며, 범주 레이블이나 텍스트 프롬프트가 될 수 있다. XCube는 레벨 $l$의 잠재 격자를 생성하는 분포 $p_{\theta_l}$와 격자·속성을 복호화하는 분포 $p_{\psi_l}$를 다음과 같이 연결한다.

$$
p(\mathcal G,\mathcal A,\mathcal X)
=
\prod_{l=1}^{L}
p_{\psi_l}(G_l,A_l\mid X_l)\,
p_{\theta_l}(X_l\mid C_{l-1}).
\tag{1}
$$

$$
C_l=
\begin{cases}
c, & l=0,\\
\{G_l,A_l,c\}, & l>0.
\end{cases}
\tag{2}
$$

첫 레벨은 전역 조건만 받는다. 이후에는 더 앞선 단계에서 정한 구조가 직전 레벨의 격자와 속성을 거쳐 전달되는 마르코프 구조를 가정한다. $X_l$과 $G_{l-1}$의 복셀 위치가 대응하므로, 같은 위치의 $A_{l-1}$ 특징을 확산 모델 입력의 특징 축에 이어 붙일 수 있다. 확산 시점은 적응형 그룹 정규화(adaptive group normalization, AdaGN)로 주입한다. 텍스트 조건은 CLIP으로 인코딩한 뒤 교차 어텐션(cross-attention)에 넣는다.

### 복셀 위치를 유지하는 잡음 전이와 $v$ 예측

레벨 첨자 $l$을 잠시 생략하면 $X_t$는 한 레벨에서 확산 시점 $t$의 잠재 특징이다. $I$는 잠재 특징 공간의 항등행렬이고, $0<\beta_t\ll1$인 $\beta_t$는 한 단계에서 더하는 잡음의 분산을 정한다. 식 (3)은 시간 첨자가 늘어나는 방향으로 이전 특징을 $\sqrt{1-\beta_t}$만큼 줄이고 가우시안 잡음을 더한다.

$$
X_t\mid X_{t-1}
\sim \mathcal N\!\left(\sqrt{1-\beta_t}\,X_{t-1},\,\beta_t I\right).
\tag{3}
$$

역전이에서는 $t$에서 $t-1$로 이동하며 잡음을 제거한다. 원문은 $\alpha_t=1-\beta_t$, $\bar\alpha_t=\prod_{s=0}^{t}\alpha_s$로 표기한다. 식 (4)의 분산은 이 스케줄 계수로 정해진다. 식 (5)는 현재 특징을 스케일한 $\sqrt{\alpha_t}X_t$에서, 모델이 예측한 $v_\theta$에 시점별 계수를 곱한 보정량을 빼서 평균을 계산한다.

$$
X_{t-1}\mid X_t
\sim \mathcal N\!\left(
  \mu_\theta(X_t,t),
  \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t I
\right).
\tag{4}
$$

$$
\mu_\theta
=
\sqrt{\alpha_t}\,X_t
-
\beta_t\sqrt{\frac{\bar\alpha_{t-1}}{1-\bar\alpha_t}}\,v_\theta.
\tag{5}
$$

VAE와 확산 모델은 레벨별로 독립적으로 학습한다. 확산 학습에서는 해당 VAE의 사후분포에서 잡음을 더하기 전의 잠재 표본 $X_l$을 뽑고, 시점 $t\in\{1,\ldots,T\}$와 표준 가우시안 잡음 $\varepsilon\sim\mathcal N(0,I)$으로 입력과 예측 목표를 구성한다. 아래 연산은 같은 잠재 특징 공간에서 수행하며, 희소 예측기의 출력도 입력과 같은 격자 구조를 유지한다.

$$
\begin{aligned}
X_{l,t} &= \sqrt{\bar\alpha_t}\,X_l + \sqrt{1-\bar\alpha_t}\,\varepsilon,\\
v_{\mathrm{ref}} &= \sqrt{\bar\alpha_t}\,\varepsilon - \sqrt{1-\bar\alpha_t}\,X_l.
\end{aligned}
$$

$$
\mathcal L_l^{\mathrm{DM}}
=
\mathbb E_{t,X_l,\varepsilon}\!\left[
  \left\|v_{\theta_l}(X_{l,t},t)-v_{\mathrm{ref}}\right\|_2^2
\right].
\tag{7}
$$

두 선형 결합은 원래 잠재 표본과 잡음에 대해 다시 풀 수 있다. $a_t=\sqrt{\bar\alpha_t}$, $b_t=\sqrt{1-\bar\alpha_t}$로 두면 $a_t^2+b_t^2=1$이다. 이에 따라 교차항이 소거되어 $a_tX_{l,t}-b_tv_{\mathrm{ref}}=X_l$, $b_tX_{l,t}+a_tv_{\mathrm{ref}}=\varepsilon$가 된다. 주어진 $X_{l,t}$와 시점에서 $v$는 원래 특징과 잡음을 계산하는 데 필요한 나머지 성분이다. 식 (7)은 이 성분의 제곱오차를 줄이고, 식 (5)는 예측한 값을 역전이 평균에 반영한다.

## 거친 격자에서 시작하는 DDIM 샘플링과 형상 편집

논문은 각 레벨에서 DDIM(denoising diffusion implicit models)으로 잠재 격자를 샘플링한다. 현재 잠재 격자를 복호화하고 격자와 속성을 얻은 뒤 다음 레벨의 확산을 시작한다.

```text
condition ← optional global condition c
for l from 1 to L:
    X_l ← DDIM sample from the level-l diffusion model given condition
    G_l, A_l ← decode X_l with the level-l VAE
    if refinement is enabled at this level:
        G_l, A_l ← refine G_l, A_l
    condition ← (G_l, A_l, c)
return G_L, A_L
```

앞 단계에서 활성 영역을 잘못 정하면 세밀한 단계에서 수정하기 어렵다. XCube는 이 오류가 누적되는 것을 줄이기 위해 VAE 디코더 뒤에 격자와 속성을 보정하는 정제 네트워크(refinement network)를 둔다. VAE 사후분포의 잠재 표본에 잡음을 더한 뒤 복호화해 정제 네트워크의 학습 데이터를 증강한다. 복셀 크기가 큰 네트워크 층에서는 희소 격자를 한 복셀만큼 팽창시켜 활성 영역 둘레에도 특징을 두고, 뒤쪽 층이 주변 문맥을 포착하도록 한다.

같은 조건 전달 경로를 편집에도 쓸 수 있다. 논문은 3D 복셀 편집기 Goxel에서 거친 격자의 복셀을 추가하거나 삭제한 뒤, 편집된 격자를 조건으로 세밀한 단계를 다시 생성하는 예를 보인다. 모든 실험에서 최종 레벨의 속성에 메시 추출용 TSDF를 포함한다.

![거친 복셀의 추가와 삭제를 반영한 의자 형상](/assets/img/posts/xcube-large-scale-3d-generative-modeling-using-s/figure6.jpg){: w="700" }
_그림 6. 윗줄의 초록색과 빨간색은 각각 추가한 복셀과 삭제 대상으로 표시한 복셀이다. 아랫줄은 각 거친 격자에서 생성한 의자다._

저자들은 340만 개의 복셀을 담은 VDB 격자 표현의 크기가 11 MB였다고 보고한다. 격자 구성까지 GPU에서 처리하는 자체 희소 연산 프레임워크는 TorchSparse와 비교해 약 3배 빠르고 메모리를 약 절반 사용했다. 모델의 형상 생성 실험에서는 유효 해상도 $1024^3$에서 수백만 개의 복셀을 포함한 결과를 30초 미만에 생성했다고 보고한다.

## ShapeNet에서 비교한 형상 분포와 계층 깊이

ShapeNet 무조건 생성 실험은 Airplane 4,145개, Chair 6,778개, Car 7,496개의 형상을 사용한다. 학습용 기준 계층을 만들 때 각 메시를 $512^3$ 해상도로 복셀화했다. 생성 형상과 검증 형상의 분포 유사도는 1-최근접 이웃 정확도(1-nearest neighbor accuracy, 1-NNA)로 비교한다. 표의 CD와 EMD는 최근접 이웃을 고르는 기준인 Chamfer distance와 Earth Mover’s Distance를 가리킨다. 표에 기록한 값은 각 거리로 계산한 1-NNA이며, 논문은 이 비교에서 낮은 값을 우수한 결과로 표시한다.

| 방법 | Airplane CD | Airplane EMD | Chair CD | Chair EMD | Car CD | Car EMD |
|---|---:|---:|---:|---:|---:|---:|
| PVD | 69.55 | 60.89 | 57.68 | 54.95 | 64.89 | 54.61 |
| LION | 65.10 | 60.15 | 56.72 | 54.28 | 60.61 | 54.94 |
| NFD | 57.55 | 53.47 | 54.87 | 54.06 | 69.49 | 71.96 |
| NWD | 59.78 | 53.84 | 56.35 | 57.98 | 61.75 | 58.54 |
| LAS-Diffusion | 71.29 | 56.93 | 55.17 | 55.02 | 75.03 | 72.10 |
| 3DShape2VecSet | 62.75 | 61.01 | 54.06 | 56.79 | 86.85 | 80.91 |
| **XCube** | **52.85** | **49.75** | **53.99** | **48.60** | **57.96** | **54.43** |

_표 1. ShapeNet의 세 범주에서 보고한 1-NNA._

XCube는 여섯 열 모두에서 가장 낮은 값을 기록했다. 트라이플레인(tri-plane)을 사용하는 NFD는 Airplane과 Chair에 비해 Car에서 두 지표의 순위가 모두 낮았다. 저자들은 이 차이를 자동차의 서스펜션처럼 복잡한 구조를 표현하는 데 따르는 어려움과 연결한다.

![자동차와 비행기의 법선 색상 복셀 격자와 추출 메시](/assets/img/posts/xcube-large-scale-3d-generative-modeling-using-s/figure5.jpg){: w="700" }
_그림 5. XCube가 생성한 자동차 내부와 비행기 프로펠러를 복셀 격자와 메시에서 각각 확대한 모습._

ShapeNet Chair의 계층 비교에서는 최종 해상도를 $512^3$로 고정한다. 경로의 첫 값은 초기 잠재 격자의 해상도이며, 이후의 각 값은 한 레벨의 복호화 출력 해상도에 해당한다.

| 해상도 경로 | 1-NNA CD (%) | 1-NNA EMD (%) |
|---|---:|---:|
| $16^3\rightarrow512^3$ | 59.31 | 57.46 |
| $16^3\rightarrow128^3\rightarrow512^3$ | 53.99 | **48.60** |
| $32^3\rightarrow128^3\rightarrow512^3$ | 55.39 | 51.40 |
| $4^3\rightarrow16^3\rightarrow128^3\rightarrow512^3$ | **52.88** | 53.62 |

_표 2. ShapeNet Chair에서 비교한 초기 해상도와 계층 깊이._

같은 $16^3$에서 시작할 때 $128^3$ 중간 단계를 넣은 두 단계 구성은 한 단계 구성보다 두 지표에서 모두 낮았다. 두 단계 구성끼리 비교하면 초기 해상도를 $32^3$로 높인 쪽의 값이 두 열에서 모두 높았다. 세 단계 구성은 CD 기준 최저값을, $16^3$에서 시작한 두 단계 구성은 EMD 기준 최저값을 얻었다. 저자들은 빠른 무조건 생성을 위해 두 단계를, 거친 격자의 편집을 쉽게 하기 위해 세 단계를 사용했다.

## Objaverse의 텍스트·범주 조건 생성과 형상 평가

Objaverse 실험은 객체를 $512^3$로 복셀화해 기준 계층을 만들었다. 텍스트 조건 실험은 Cap3D가 생성한 설명으로 학습했고, 범주 조건 실험은 약 4만 개의 객체를 담은 LVIS 분류 하위 집합을 사용했다. 논문은 같은 텍스트나 범주 레이블에서도 서로 다른 형상이 생성되는 사례를 보여준다.

텍스트 조건 사용자 평가에서는 30개 프롬프트마다 참가자 30명이 XCube와 Shap·E의 형상을 텍스처 없이 비교했다. 참가자는 프롬프트에 더 잘 맞고 형상 충실도가 높은 쪽을 골랐으며, 총 900건 중 79.2%에서 XCube 결과가 선택됐다.

![텍스트에서 생성한 복셀 격자와 추출 메시 및 텍스처 적용 결과](/assets/img/posts/xcube-large-scale-3d-generative-modeling-using-s/figure7.jpg){: w="800" }
_그림 7. 프롬프트별로 예측 법선을 입힌 복셀 격자, 추출한 메시, 텍스처를 적용한 메시를 보여준다._

텍스처는 외부 합성 방법으로 입힌다. 논문이 보고한 객체 하나의 전체 처리 시간은 약 1분으로, 형상 생성과 텍스처 합성이 각각 약 30초를 차지한다. 저자들은 이미지 데이터에 비해 3D 데이터가 제한된 상황에서 복잡한 프롬프트를 처리하기 어렵다고 설명하고, 이미지 조건 생성을 후속 과제로 제시한다.

## 10 cm 복셀의 도로 장면과 단일 LiDAR 스캔 완성

Waymo Open Dataset에는 1,000개의 LiDAR 시퀀스가 있다. 실험에서는 스캔을 누적하고 의미 레이블을 전파해 기준 장면을 구성했다. 장면을 $102.4\,\mathrm m\times102.4\,\mathrm m$ 구역으로 자른 뒤 점과 메시를 $1024^3$ 해상도로 복셀화했다. 복셀 한 변의 길이는 10 cm다. 합성 도시 데이터인 Karton City에도 같은 해상도 설정을 적용했다. 20개 블록을 학습용과 검증용으로 나눈 뒤 각 분할에서 구역을 무작위로 잘라 각각 900개와 100개의 장면을 만들었다.

장면 현실감 평가에서는 참가자 30명에게 검증 장면과 무작위 생성 장면을 짝지은 30쌍을 보여주고, 각 쌍에서 더 현실적으로 보이는 장면을 고르게 했다. 총 900건 중 66.3%에서 생성 장면이 선택됐다.

![Waymo 데이터로 학습한 모델이 무조건 생성한 도로 장면](/assets/img/posts/xcube-large-scale-3d-generative-modeling-using-s/figure10.jpg){: w="800" }
_그림 10. 도로, 보도, 차량 등의 의미 레이블을 색으로 구분했다. 점선 상자는 확대 영역을, 실선 상자는 추출 메시의 법선 지도를 보여준다._

단일 스캔 조건 실험에는 의미 레이블이 없는 LiDAR 스캔 하나를 입력한다. 모델은 관측을 조건으로 장면을 완성하면서 법선과 의미 레이블을 함께 예측한다. 논문 그림 11의 정성 사례에서는 관측점이 드문 교차로에서도 이어지는 도로와 보도, 주변 물체가 포함된 의미 메시를 생성한다.
