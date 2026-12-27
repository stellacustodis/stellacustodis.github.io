---
title: "NeuSDFusion: A Spatial-Aware Generative Model for 3D Shape Completion, Reconstruction, and Generation"
seo_title: "NeuSDFusion 논문 리뷰: 세 평면과 잠재 확산으로 3D 형상 생성·완성"
date: 2026-11-25 10:52:25 +0900
permalink: /posts/neusdfusion-a-spatial-aware-generative-model-for/
categories:
  - AI
  - Paper Review
tags: [paper-review, 3d-generation, triplane, signed-distance-function, latent-diffusion]
description: "NeuSDFusion은 세 직교 평면으로 3D 형상의 부호 거리 함수를 표현하고, 압축한 평면에서 잠재 확산을 수행한다. 평면 사이의 관계를 학습하는 오토인코더와 네 가지 형상 생성·복원 실험을 살펴본다."
related: [ddpm, auto-encoding-variational-bayes]
paper:
  authors: "Ruikai Cui, Weizhe Liu, Weixuan Sun, Senbo Wang, Taizhang Shang, Yang Li, Xibin Song, Han Yan, Zhennan Wu, Shenzhou Chen, Hongdong Li, and Pan Ji"
  venue: "ECCV 2024"
  presentation: "Poster"
  institutions: ["Australian National University", "Tencent", "Shanghai Jiao Tong University", "University of Tokyo"]
  url: "https://weizheliu.github.io/NeuSDFusion/"
---

## 객체별 NeuSDF 피팅에서 잠재 확산까지

NeuSDFusion은 3D 형상을 세 직교 평면의 특징으로 표현한다. 세 평면에서 읽은 특징으로 3D 좌표의 부호 거리 함수(signed distance function, SDF)를 계산한다. 공간 인식 오토인코더는 평면 사이의 관계를 학습하면서 이 표현을 압축하고, 확산 모델은 압축된 평면을 생성한다. 같은 잠재 표현을 무조건 생성, 부분 형상 완성, 단일 이미지 복원, 텍스트 기반 형상 생성에 사용한다.

![객체 피팅, 트라이플레인 압축, 잠재 확산과 메시 추출을 잇는 NeuSDFusion 구성](/assets/img/posts/neusdfusion-a-spatial-aware-generative-model-for/fig2.jpg){: w="800" }
_그림 2. 학습용 메시에서 객체별 평면을 피팅한다. 생성한 잠재 평면은 디코더와 SDF 조회를 거쳐 메시로 변환된다._

## 3D 좌표 하나를 세 평면에 투영해 거리를 읽는다

SDFusion과 3DQD는 절단 부호 거리 함수(truncated signed distance function, T-SDF)를 3D 복셀 격자에 저장한다. 해상도를 올리면 세 축 방향으로 저장할 격자점이 늘어나므로, 표면이 차지하는 공간이 작아도 전체 격자에 메모리가 든다. NFD는 이산 점유 격자에서 트라이플레인을 학습하므로 그 격자의 해상도가 세부 형상을 제약한다. NeuSDFusion은 트라이플레인(tri-plane)을 연속 좌표에서 읽을 수 있는 특징 격자로 사용하고, 샘플 좌표의 거리값과 표면 법선으로 이를 피팅한다.

조회점 $p=(p_x,p_y,p_z)\in\mathbb{R}^3$를 $XY$, $XZ$, $YZ$ 평면에 각각 투영한다. 각 투영 위치 $(p_x,p_y)$, $(p_x,p_z)$, $(p_y,p_z)$에서 평면의 특징을 쌍선형 보간(bilinear interpolation)해 같은 채널 차원의 벡터 $F_{xy}$, $F_{xz}$, $F_{yz}$를 얻는다. 식 (1)의 $\oplus$는 원소별 합이다. 다층 퍼셉트론(multilayer perceptron, MLP)은 합쳐진 특징 벡터를 받아 스칼라 부호 거리값을 반환한다.

$$
\Phi(p)=\operatorname{MLP}_{\phi}(F_{xy}\oplus F_{xz}\oplus F_{yz})
$$

모델이 표현하는 표면은 $\Phi(p)=0$인 점들의 집합이다.

### 표면의 위치와 법선으로 평면을 피팅한다

학습용 메시는 Blender의 복셀 리메싱으로 닫힌 메시(watertight mesh)로 바꾼 뒤 $[-1,1]^3$에 정규화한다. 표면에서 점 집합 $\Omega_0$를 무작위로 뽑고 각 점의 법선 $n_p$를 얻는다. 정규화 상자에서는 표면에 놓이지 않은 점 집합 $\Omega$를 균일하게 뽑고 각 점의 정답 SDF $d_p$를 사용한다. 객체 피팅에서는 트라이플레인과 MLP 파라미터 $\phi$를 함께 최적화한다.

식 (2)의 기하 손실은 거리, 법선, 아이코날(Eikonal) 손실을 합친다. 세 항은 식 (3)–(5)에 순서대로 해당하며, $\lambda_1,\ldots,\lambda_4$는 각 오차 합의 가중치다.

$$
\begin{aligned}
\mathcal{L}_{\mathrm{geo}}
&=\mathcal{L}_{\mathrm{sdf}}+\mathcal{L}_{\mathrm{normal}}+\mathcal{L}_{\mathrm{eikonal}} \\
\mathcal{L}_{\mathrm{sdf}}
&=\lambda_1\sum_{p\in\Omega_0}\|\Phi(p)\|
+\lambda_2\sum_{p\in\Omega}\|\Phi(p)-d_p\| \\
\mathcal{L}_{\mathrm{normal}}
&=\lambda_3\sum_{p\in\Omega_0}\|\nabla_p\Phi(p)-n_p\| \\
\mathcal{L}_{\mathrm{eikonal}}
&=\lambda_4\sum_{p\in\Omega_0}\big\|\|\nabla_p\Phi(p)\|-1\big\|
\end{aligned}
$$

거리 항은 표면에서 출력값을 0으로, 표면에서 떨어진 좌표에서는 정답 거리값으로 맞춘다. 표면 샘플 $\Omega_0$에서 법선 항은 SDF의 공간 기울기를 표면 법선에 맞추고, 아이코날 항은 기울기 크기가 1에 가까워지도록 벌점을 준다.

논문은 공간 기울기를 구하는 방법으로 유한차분(finite difference)을 제시한다. $X$ 성분은 정규화 좌표 $p$에서 $X$ 방향으로 각각 $\delta$만큼 더하고 뺀 두 점의 SDF 차이를 $2\delta$로 나눠 근사한다. 이때 두 좌표의 SDF도 식 (1)과 같은 방식으로 조회한다.

## 평면별 합성곱과 평면 간 어텐션

오토인코더의 입력 $x\in\mathbb{R}^{3\times C\times H\times W}$에서 첫 축은 세 평면, $C$는 특징 채널 수, $H,W$는 평면의 공간 크기다. 인코더 $\mathcal E$는 이를 $z=\mathcal E(x)\in\mathbb{R}^{3\times c\times h\times w}$로 압축한다. 잠재 표현에서도 첫 축이 평면을 구분하며, $c$는 잠재 특징 채널 수이고 $h,w$는 잠재 평면의 공간 크기다. 디코더 $\mathcal D$는 잠재 평면에서 원래 해상도의 트라이플레인을 복원한다.

U자형 인코더와 디코더는 해상도 변환과 평면 간 정보 교환을 각 단계에서 따로 처리한다. 인코더는 평면을 채널 축에 이어 붙인 뒤 그룹 합성곱(group convolution)으로 평면마다 별도 커널을 적용해 다운샘플링한다. 다운샘플링한 평면의 채널 수와 공간 크기를 $C,H,W$로 놓으면, 세 평면을 $C\times 3HW$ 배열로 펼쳐 트랜스포머에 넣는다. 각 토큰은 한 평면의 한 위치를 나타내며, 어텐션은 세 평면에 걸쳐 토큰을 참조한다.

첫 단계의 시퀀스 길이는 $3\times64\times64=12{,}288$이다. 논문은 시퀀스 길이의 제곱으로 커지는 자기 어텐션(self-attention) 비용을 줄이기 위해 선형 어텐션(linear attention)을 사용한다. 배열의 같은 두 인덱스가 $XY$ 평면에서는 $X,Y$ 좌표를, $XZ$ 평면에서는 $X,Z$ 좌표를 가리킨다. 평면마다 별도의 학습 가능한 공간 인식 위치 임베딩(spatial-aware position embedding, SAPE)을 더하면 어텐션이 각 토큰의 소속 평면을 구분하면서 평면 간 특징 관계를 학습할 수 있다.

![평면 배치 방식과 공간 인식 오토인코더의 토큰 처리 구조](/assets/img/posts/neusdfusion-a-spatial-aware-generative-model-for/fig3.png){: w="800" }
_그림 3. 인코더는 평면별 다운샘플링 뒤 트랜스포머 블록을 적용하고, 디코더는 트랜스포머 블록 뒤 평면별 해상도를 높인다._

식 (6)은 복원한 특징 격자와 그 격자가 표현하는 3D 형상을 함께 평가한다.

$$
\mathcal L_{\mathrm{ae}}
=\mathcal L_{\mathrm{rec}}\bigl(x,\mathcal D(\mathcal E(x))\bigr)
+\mathcal L_{\mathrm{KL}}(x,\mathcal D,\mathcal E)
+\mathcal L_{\mathrm{geo}}
$$

$\mathcal L_{\mathrm{rec}}$는 입력과 복원 트라이플레인 사이의 $L_1$ 오차다. 약한 KL 벌점은 학습한 잠재 분포를 표준 정규분포 쪽으로 유도해 분산이 과도하게 커지는 것을 억제한다. 기하 손실 $\mathcal L_{\mathrm{geo}}$는 복원 평면에서 읽어 낸 SDF와 표면 기울기를 지도한다.

## 확산 U-Net이 잡음이 섞이기 전의 세 평면을 예측한다

확산 모델의 깨끗한 입력 $z_0$는 피팅한 트라이플레인을 압축한 결과다. 시점 $t\in\{1,\ldots,T\}$의 잡음 잠재 표현 $z_t$도 같은 형태를 유지한다. 분산 스케줄 $\beta_t$가 주어지면 식 (7)의 정방향 전이는 이전 잠재값을 $\sqrt{1-\beta_t}$로 축소하고 각 원소에 분산 $\beta_t$의 가우스 잡음을 더한다. $I$는 잠재 표현의 전체 원소에 대응하는 항등행렬이다.

$$
q(z_t\mid z_{t-1})=\mathcal N\bigl(z_t;\sqrt{1-\beta_t}\,z_{t-1},\,\beta_t I\bigr)
$$

식 (7)을 전개하면 학습에서 선택한 시점의 $z_t$를 $z_0$로부터 바로 표집할 수 있다. $\alpha_t=1-\beta_t$, $\bar\alpha_t=\prod_{s=1}^t\alpha_s$, $\bar\alpha_0=1$로 놓으면 평균의 계수는 $\sqrt{\bar\alpha_t}$가 된다. 이전 단계의 잡음 분산을 $\alpha_t$만큼 축소하고 새 분산 $\beta_t$를 더하면 $\alpha_t(1-\bar\alpha_{t-1})+\beta_t=1-\bar\alpha_t$다. 따라서 $\epsilon\sim\mathcal N(0,I)$에 대해 다음 식을 얻는다.

$$
z_t=\sqrt{\bar\alpha_t}\,z_0+\sqrt{1-\bar\alpha_t}\,\epsilon
$$

학습에서는 $t$를 균일하게 뽑고 잡음이 섞인 $z_t$와 시간 임베딩 $\gamma(t)$를 U-Net $\Psi$에 준다. 식 (8)의 회귀 타깃은 깨끗한 잠재 트라이플레인 $z_0$이며, 손실은 평균 제곱 오차(mean squared error, MSE)로 계산한다.

$$
\mathcal L_{\mathrm{ldm}}=\big\|\Psi(z_t,\gamma(t))-z_0\big\|^2
$$

부분 점군, 이미지, 텍스트가 주어지면 입력 $y$를 해당 모달리티용 인코더 $\Upsilon$로 변환해 조건 특징 $\pi=\Upsilon(y)$를 얻는다. U-Net의 각 블록은 교차 어텐션(cross-attention)으로 조건을 읽는다. 식 (9)에서 $i$번째 블록의 중간 특징 $\psi_i(z_t,\gamma(t))$는 질의 $Q$의 입력이고, 조건 특징 $\pi$는 키 $K$와 값 $V$의 입력이다. $W_Q^{(i)},W_K^{(i)},W_V^{(i)}$는 각 입력을 투영하는 학습 파라미터다.

$$
\begin{aligned}
Q &= W_Q^{(i)}\cdot\psi_i(z_t,\gamma(t)), &
K &= W_K^{(i)}\cdot\pi, &
V &= W_V^{(i)}\cdot\pi \\
\operatorname{Attention}(Q,K,V)
&=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
\end{aligned}
$$

각 질의는 조건의 키와 내적해 가중치를 구하고, 그 가중치로 조건의 값 벡터를 합친다. $\sqrt{d_k}$는 키 차원에 따른 내적 크기를 조정한다. 조건부 학습에서는 분류기 없는 가이던스(classifier-free guidance)를 위해 10% 확률로 조건 특징을 제로 마스크로 바꾼다.

정방향 과정의 끝에서 $\bar\alpha_T$가 0에 가까우면 $z_0$의 기여가 작아지고 잡음 분산은 1에 가까워진다. 추론은 표준 정규 잡음에서 시작한다. 잠재 공간에서 반복적으로 잡음을 제거한 뒤 디코더를 한 번 적용한다. 아래의 `sdf`는 복원한 평면과 학습된 MLP로 조회한 스칼라값을 담는 3D 격자다.

```text
조건 입력이 있으면 π ← Υ(y)
z_T ← 잠재 트라이플레인 크기의 표준 정규 잡음
z′ ← z_T에서 Ψ로 반복 역확산
     조건 특징 π가 있으면 교차 어텐션에 사용
x′ ← D(z′)

각 격자점 g의 3D 좌표 p에 대해:
    sdf[g] ← 복원 평면 x′와 학습된 MLP로 식 (1)을 평가한 값

mesh ← Marching Cubes(sdf, 등위값 0)
```

## ShapeNet 무조건 생성의 1-NNA 비교

무조건 생성은 ShapeNet의 비행기, 의자, 자동차를 대상으로 평가했다. 1-최근접 이웃 정확도(1-nearest neighbour accuracy, 1-NNA)는 생성 형상과 참조 형상의 분포 유사성을 비교한다. 표의 CD와 EMD는 각각 챔퍼 거리(Chamfer Distance)와 Earth Mover Distance로 이웃을 고른 뒤 계산한 1-NNA다. 비교표에는 점군을 쓰는 LION과 T-SDF를 쓰는 3DQD를 함께 실었다.

| 방법 | 표현 | 비행기 CD ↓ | 비행기 EMD ↓ | 의자 CD ↓ | 의자 EMD ↓ | 자동차 CD ↓ | 자동차 EMD ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| LION | 점군 | 67.41 | 61.23 | 53.70 | **52.34** | 53.41 | 51.14 |
| 3DQD | T-SDF | 56.29 | 54.78 | 55.61 | 52.94 | 55.75 | 52.80 |
| NeuSDFusion | NeuSDF | **52.33** | **52.47** | **51.95** | 52.60 | **53.06** | **51.11** |

NeuSDFusion은 논문 표 1 전체에서 범주와 거리의 조합 6개 중 5개에서 가장 낮은 1-NNA를 기록했다. 의자 EMD 기준에서는 LION의 52.34가 NeuSDFusion의 52.60보다 낮았다.

## 부분 형상 완성에서 정답과의 거리와 후보의 다양성

형상 완성은 DISN의 학습·평가 분할을 따라 ShapeNet 13개 범주에서 평가했다. 입력은 정답 형상의 아래쪽 절반 또는 앞쪽·왼쪽·아래쪽 절반의 교집합인 옥탄트다. 생성 기반 방법의 평가에서는 입력마다 만든 후보 10개를 사용한다. 최소 매칭 거리(Minimum Matching Distance, MMD)와 평균 매칭 거리(Average Matching Distance, AMD)는 정답에서 후보까지 계산한 챔퍼 거리의 최솟값과 평균이다. 총 상호 차이(Total Mutual Difference, TMD)는 후보 사이의 다양성을 나타낸다. 표 2의 세 지표는 모두 $10^2$배로 표시한다.

| 방법 | 아래 절반 MMD ↓ | 아래 절반 AMD ↓ | 아래 절반 TMD ↑ | 옥탄트 MMD ↓ | 옥탄트 AMD ↓ | 옥탄트 TMD ↑ |
|---|---:|---:|---:|---:|---:|---:|
| PoinTr | 5.32 | N/A | N/A | 21.57 | N/A | N/A |
| SeedFormer | 4.97 | N/A | N/A | 23.99 | N/A | N/A |
| AutoSDF | 3.51 | 8.20 | 4.66 | 5.72 | 12.79 | 8.26 |
| 3DQD | 2.93 | 6.30 | **4.78** | 4.69 | 10.93 | **9.60** |
| NeuSDFusion | **2.29** | **5.90** | 4.76 | **3.03** | **9.59** | 8.32 |

두 입력 설정에서 NeuSDFusion은 MMD와 AMD가 가장 낮았다. 3DQD는 두 설정에서 TMD가 가장 높았고, NeuSDFusion과의 TMD 격차는 옥탄트 입력에서 더 컸다.

![부분 형상과 정답을 기준으로 여러 모델의 완성 결과를 나란히 놓은 비교](/assets/img/posts/neusdfusion-a-spatial-aware-generative-model-for/fig4.jpg){: w="800" }
_그림 4. 같은 부분 입력에서 각 방법이 완성한 자동차, 비행기, 조명, 소파 형상을 비교한다._

## Pix3D의 단일 이미지 복원과 ShapeGlot의 텍스트 기반 생성

Pix3D의 단일 이미지 복원에서는 의자에 공식 학습·평가 분할을 사용했다. 다른 범주에는 선행 방법의 분할 절차를 따랐으며 공식 평가 스크립트로 측정했다. 표 3에서 NeuSDFusion은 두 지표에서 가장 좋은 비교군인 SDFusion보다 CD를 약 50% 줄였고 F-Score를 0.18 높였다.

| 방법 | CD ↓ | F-Score ↑ |
|---|---:|---:|
| Pix2Vox | 3.00 | 0.39 |
| AutoSDF | 2.28 | 0.42 |
| SDFusion | 1.85 | 0.43 |
| NeuSDFusion | **0.92** | **0.61** |

논문 그림 5의 NeuSDFusion 복원 예시에서는 의자 등받이의 교차 구조와 원형 스툴 좌판의 구멍이 보인다.

텍스트 기반 생성에는 ShapeNet에서 대상 형상을 두 비교 형상과 구별하도록 작성한 설명으로 구성된 ShapeGlot을 사용한다. 학습·평가 분할은 AutoSDF를 따랐다. CLIP-S는 프롬프트마다 생성한 9개 형상과 텍스트 사이의 코사인 유사도 중 최댓값을 사용한다. CLIP에 입력할 이미지는 각 형상을 20개 시점에서 렌더링해 얻는다. 쌍별 최소 매칭 거리(Pairwise Minimum Matching Distance, PMMD)와 프레셰 점군 거리(Fréchet-Pointcloud Distance, FPD)는 정답과 생성 결과 사이의 거리를 평가하며, TMD는 후보의 다양성을 평가한다. 표 4의 $10^2$ 배율은 PMMD, CLIP-S, TMD에 적용된다.

| 방법 | PMMD ↓ | CLIP-S ↑ | FPD ↓ | TMD ↑ |
|---|---:|---:|---:|---:|
| Shape-IMLE | 1.68 | 31.42 | 82.34 | 0.54 |
| AutoSDF | 1.96 | 31.65 | 141.87 | 1.30 |
| 3DQD | 1.49 | 32.11 | 59.00 | 2.80 |
| NeuSDFusion | **1.49** | **32.52** | **55.01** | **3.20** |

표시값 기준으로 NeuSDFusion과 3DQD의 PMMD는 1.49로 같다. NeuSDFusion은 CLIP-S와 TMD가 더 높고 FPD가 더 낮다.

![텍스트 프롬프트의 형상 지시와 텍스처 지시를 나눠 적용한 의자 생성 예시](/assets/img/posts/neusdfusion-a-spatial-aware-generative-model-for/fig6.jpg){: w="800" }
_그림 6. 주황색 프롬프트는 NeuSDFusion의 형상 생성에, 파란색 프롬프트는 Meshy의 텍스처 생성에 사용했다._

## 평면 결합 방식에 따른 의자 복원 결함

저자들은 ShapeNet의 의자 부분집합에서 공간 인식 오토인코더와 Stable Diffusion의 CNN 기반 오토인코더를 학습해 비교했다. CNN에는 평면을 가로로 이어 붙이는 롤아웃(roll out)과 채널 방향 결합을 각각 적용했다. 롤아웃에서는 서로 다른 평면의 끝이 같은 합성곱 창에 들어가며, 저자들은 그 경계 부근에서 복원 결함을 관찰했다. 채널 방향 결합에서도 서로 다른 평면의 동일 배열 인덱스를 한 위치의 채널 묶음으로 다루는 구성에서 결함이 나타났다. 제안한 오토인코더의 예시에서는 두 비교군에 표시된 부위가 매끄럽게 복원됐다.

![채널 방향 결합, 롤아웃, 공간 인식 오토인코더의 의자 형상 복원 비교](/assets/img/posts/neusdfusion-a-spatial-aware-generative-model-for/fig7.png){: w="666" }
_그림 7. 빨간 상자는 채널 방향 결합과 롤아웃에서 나타난 표면 결함을 표시한다._

이 실험에서 비교한 단위는 오토인코더 구성 전체다. 압축은 확산 모델이 처리하는 표현의 크기를 줄이고, 선형 어텐션은 오토인코더의 토큰 처리 비용을 줄인다. 전체 파이프라인에는 학습용 객체마다 수행하는 메시 전처리와 SDF 피팅, 생성 후 메시를 추출할 때의 3D 격자 조회도 포함된다.
