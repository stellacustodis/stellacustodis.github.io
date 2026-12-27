---
title: "Native and Compact Structured Latents for 3D Generation"
seo_title: "O-Voxel 논문 리뷰: 형상과 재질을 함께 담는 3D 생성"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/native-and-compact-structured-latents-for-3d-gen/
categories:
  - AI
  - Paper Review
tags: [paper-review, 3d-generation, sparse-voxel, vae, flow-matching]
description: "3D 자산의 형상과 PBR 재질을 희소 복셀 표현 O-Voxel에 담고, 16× 공간 압축 SC-VAE와 플로 매칭 DiT로 이미지 조건 3D 자산을 생성하는 방법을 수식과 표 중심으로 정리한다."
related: [xcube-large-scale-3d-generative-modeling-using-s, dit, flow-matching, ldm, pixart-alpha, 3d-gaussian-splatting-for-real-time-radiance-fie]
paper:
  authors: "Jianfeng Xiang, Xiaoxue Chen, Sicheng Xu, Ruicheng Wang, Zelong Lv, Yu Deng, Hongyuan Zhu, Yue Dong, Hao Zhao, Nicholas Jing Yuan, Jiaolong Yang"
  venue: "CVPR 2026"
  institutions: ["Tsinghua University", "Microsoft Research", "University of Science and Technology of China", "Microsoft AI"]
---

이 논문은 3D 자산의 형상과 PBR(physically-based rendering) 재질을 하나의 희소 복셀(sparse voxel) 구조에 담는 O-Voxel을 정의한다. 이 구조를 축마다 16배 줄이는 Sparse Compression VAE(SC-VAE)로 잠재 공간을 만들고, 그 위에서 플로 매칭(flow matching)으로 학습한 DiT가 이미지를 조건으로 3D 자산을 생성한다. O-Voxel은 SDF 같은 필드를 거치지 않고 메시 표면에서 직접 만들어진다. 논문은 이 덕분에 열린 면, 비다양체(non-manifold) 면, 완전히 갇힌 내부 구조가 손실을 주는 전처리 없이 유지된다고 설명한다. 형상 재구성 비교에서 1024³ 설정은 9.6K 토큰으로 두 평가셋의 모든 형상 품질 지표에서 비교 대상 중 가장 좋은 값을 기록한다.

## SDF 등위면과 다중 뷰 특징 기반 잠재가 남긴 공백

최근 대형 3D 생성 모델은 대부분 SDF(signed distance function)나 FlexiCubes 같은 등위면 필드(iso-surface field)로 형상을 표현한다. 논문은 이 계열이 열린 면, 비다양체 기하, 내부에 갇힌 구조를 다루는 데 본질적인 한계가 있다고 본다. 부호가 바뀌는 지점에서 면을 찾는 방식은 안과 밖이 정의되어야 성립한다. 그래서 두께 없는 판처럼 안팎이 없는 면은 그대로 담기지 않는다고 해석할 수 있다. 논문은 기존 방법이 치르는 비용으로 SDF 평가, flood-fill, 반복 최적화를 꼽는다.

외형 쪽에도 공백이 있다. 형상만 생성하는 연구가 많다. 형상과 외형을 함께 다룬 TRELLIS의 구조화 잠재(structured latent, SLAT)는 다중 뷰 2D 이미지 특징을 입력으로 쓰고 렌더링 기반 감독만으로 학습한다. 저자들은 이 방식 때문에 복잡한 구조와 재질을 포착하는 데 부족함이 생긴다고 진단한다. 텍스처를 입히는 단계에서는 형상 생성 뒤에 다중 뷰 텍스처 합성을 붙이는 2단계 구성이 흔하다. 이 구성에는 다중 뷰 렌더링·베이킹·텍스처 정렬이 필요하다. 논문은 이것이 확장성을 떨어뜨리고 외형 불일치를 낳는다고 지적한다. TRELLIS 역시 생성된 메시와 3D Gaussian을 합칠 때 다중 뷰 베이킹을 쓴다.

잠재 표현의 선택지에도 트레이드오프가 있다. Perceiver 계열 구조로 3D 데이터를 순서 없는 특징 벡터 집합으로 인코딩하는 비구조화 잠재는 압축률이 높지만 재구성 충실도가 제약을 받는다. 희소성 사전(sparsity prior)에 기반한 SLAT과 그 확장(SparseFlex, Sparc3D)은 기하 정확도가 높지만 잠재 토큰이 많이 필요하다. 일부 연구는 잠재를 줄이는 대신 네트워크 연산을 최적화하는 방향을 택했다. 이 논문은 세 문제에 각각 다음과 같이 대응한다.

- 필드를 쓰지 않는 표현(O-Voxel)
- 네이티브 3D 입력에서 직접 학습하면서 공간 다운샘플 배율을 높인 잠재(SC-VAE)
- 뷰 의존 후처리 없이 3D 잠재 안에서 재질까지 생성하는 파이프라인

## O-Voxel 형상: 부호 판정 없이 메시 교차로 세우는 Flexible Dual Grid

해상도 $N$의 정규 격자 $N\times N\times N$ 위에서 O-Voxel은 자산을 활성 복셀의 특징 튜플 집합으로 표현한다.

$$
\boldsymbol{f} = \{(\boldsymbol{f}_{i}^{\mathrm{shape}}, \boldsymbol{f}_{i}^{\mathrm{mat}}, \boldsymbol{p}_{i})\}_{i=1}^{L} \tag{1}
$$

$\boldsymbol{p}_i \in \{0,1,\dots,N-1\}^3$은 $i$번째 활성 복셀의 정수 좌표다. $\boldsymbol{f}_i^{\mathrm{shape}}$는 국소 기하 정보, $\boldsymbol{f}_i^{\mathrm{mat}}$은 재질 속성이다. 자산과 교차하지 않는 복셀은 비활성으로 둔다. 따라서 $L$은 $N^3$이 아니라 표면이 지나가는 복셀 수로 정해진다.

형상 표현은 Dual Contouring(DC)에서 출발한 Flexible Dual Grid다. dual grid는 primal 셀마다 꼭짓점 하나를 둔다. 또 primal 모서리마다, 그 모서리에 인접한 셀들의 dual vertex를 잇는 사각형 면 하나를 둔다. 원래의 DC는 SDF 같은 이산 스칼라 필드에서 모서리 양 끝의 부호 변화로 교차를 판정한다. 그다음 Hermite 데이터(교차점과 법선)로 dual vertex 위치를 정한다. O-Voxel은 필드를 만들지 않는다. 메시 표면이 모서리와 교차하는지를 직접 판정해 교차 플래그로 쓰고, 교차점과 법선은 메시 삼각형에서 해석적으로 계산한다. 교차한 모서리는 대응하는 dual 면을 활성화하고, 그 Hermite 데이터는 dual vertex 위치를 정하는 데 쓰인다.

### 식 (2): 평면 거리에 경계선 거리와 평균점 정규화를 더한 QEF

셀 안의 Hermite 데이터 $\{\boldsymbol{q}_i, \boldsymbol{n}_i\}$가 주어지면 dual vertex $\boldsymbol{v}$를 이차 오차 함수(quadratic error function, QEF)로 정한다. 이 식의 첨자 $i$는 셀 안 교차점의 번호이며, 식 (1)의 복셀 번호와 다르다.

$$
\min_{\boldsymbol{v} \in \mathrm{voxel}} e(\boldsymbol{v}) = \sum_{i} d_{\Pi,i}^{2} + \lambda_{\mathrm{bound}} \sum_{j} d_{L,j}^{2} + \lambda_{\mathrm{reg}}\, d_{\hat{\boldsymbol{q}}}^{2} \tag{2}
$$

| 항 | 정의 | 역할 |
|---|---|---|
| $d_{\Pi,i}^2$ | $(\boldsymbol{n}_i\cdot(\boldsymbol{v}-\boldsymbol{q}_i))^2$ | $\boldsymbol{v}$에서 $\{\boldsymbol{q}_i,\boldsymbol{n}_i\}$가 정하는 평면까지의 거리 제곱. 원래 DC의 QEF는 이 항만 가진다 |
| $d_{L,j}^2$ | $\lVert(\boldsymbol{v}-\boldsymbol{o}_j)-((\boldsymbol{v}-\boldsymbol{o}_j)\cdot\boldsymbol{d}_j)\boldsymbol{d}_j\rVert^2$ | 셀과 교차하는 메시 경계 모서리와 $\boldsymbol{v}$ 사이의 거리. dual vertex를 경계 모서리에 맞춰 열린 면 표현을 개선한다 |
| $d_{\hat{\boldsymbol{q}}}^2$ | $\lVert\boldsymbol{v}-\bar{\boldsymbol{q}}\rVert^2$ | 교차점 평균 $\bar{\boldsymbol{q}}$에 가깝게 두는 정규화. 꼭짓점 분포를 매끄럽게 하고 특이(singular)한 경우에 QEF를 안정화한다 |

경계 항의 $\boldsymbol{o}_j$와 $\boldsymbol{d}_j$는 식의 형태로 보아 경계 모서리 위의 한 점과 그 방향으로 읽힌다. 각 항을 $\boldsymbol{v}$에 대한 이차형식으로 풀어쓰면 "닫힌 형태로 계산한다"는 풀이가 어떤 선형계인지 드러난다. $\boldsymbol{d}_j$를 단위 벡터로 두자. 그러면 $P_j = I - \boldsymbol{d}_j\boldsymbol{d}_j^\top$는 $P_j^\top = P_j$, $P_j^2 = P_j$인 사영 행렬이고, $d_{L,j}^2 = (\boldsymbol{v}-\boldsymbol{o}_j)^\top P_j(\boldsymbol{v}-\boldsymbol{o}_j)$는 $\boldsymbol{o}_j$를 지나 $\boldsymbol{d}_j$ 방향으로 뻗은 직선까지의 거리 제곱이 된다. 평면 항도 $(\boldsymbol{v}-\boldsymbol{q}_i)^\top\boldsymbol{n}_i\boldsymbol{n}_i^\top(\boldsymbol{v}-\boldsymbol{q}_i)$로 쓸 수 있다. 셀 범위 제약을 잠시 빼고 기울기를 0으로 두면 다음 3×3 선형계가 나온다.

$$
\Big(\sum_i \boldsymbol{n}_i\boldsymbol{n}_i^\top + \lambda_{\mathrm{bound}}\sum_j P_j + \lambda_{\mathrm{reg}} I\Big)\boldsymbol{v}
= \sum_i \boldsymbol{n}_i\boldsymbol{n}_i^\top \boldsymbol{q}_i + \lambda_{\mathrm{bound}}\sum_j P_j \boldsymbol{o}_j + \lambda_{\mathrm{reg}}\bar{\boldsymbol{q}}
$$

평면 항만 있으면 좌변 행렬은 $\sum_i \boldsymbol{n}_i\boldsymbol{n}_i^\top$뿐이다. 셀 안의 면이 평평해 법선이 모두 평행하면 이 행렬의 랭크는 1이 된다. 그러면 $\boldsymbol{v}$는 평면 위 방향으로 정해지지 않는다. 가중치가 $\lambda_{\mathrm{bound}}\ge 0$, $\lambda_{\mathrm{reg}}>0$이면 좌변 행렬은 양의 정부호가 되어 해가 하나로 정해진다. 평면 항이 구속하지 않는 방향에서는 해가 $\bar{\boldsymbol{q}}$ 쪽으로 끌린다. 논문이 정규화 항의 역할로 든 특이점에 대한 안정화와 매끄러운 꼭짓점 분포가 이 구조에 대응한다. $P_j$는 랭크 2 행렬이다. 경계 모서리 방향을 제외한 두 방향에서 $\boldsymbol{v}$를 그 직선 쪽으로 당긴다. 열린 면의 가장자리에서 평면 항은 면의 법선 방향만 구속하므로, 경계 항이 없으면 dual vertex가 경계선에서 벗어난 자리에 놓일 수 있다고 해석할 수 있다.

식 (2)는 최소화 범위를 해당 복셀 안으로 제한한다. 위 선형계의 해가 셀 밖에 놓이는 경우의 처리 방식은 3.1.1절 본문에 기술되어 있지 않으므로, 구현할 때 확인해야 한다. $\lambda_{\mathrm{bound}}$와 $\lambda_{\mathrm{reg}}$의 값도 본문에는 제시되지 않는다.

### 복셀 하나에 저장되는 세 가지 형상 특징

활성 복셀마다 $\boldsymbol{f}_i^{\mathrm{shape}}$는 다음 셋으로 구성된다.

- dual vertex $\boldsymbol{v}_i \in \mathbb{R}^3_{[0,1]}$: 국소 표면 형태를 나타내는 격자 안의 꼭짓점.
- 모서리 교차 플래그 $\boldsymbol{\delta}_i \in \{0,1\}^3$: 이웃 dual vertex 사이에 사각형을 이을지 정한다. X·Y·Z 방향으로 미리 정한 세 모서리(예: 최소 좌표 꼭짓점을 공유하는 모서리)의 교차만 저장한다. 나머지 9개 모서리의 플래그는 이웃 복셀에 저장된다.
- 분할 가중치 $\gamma_i \in \mathbb{R}_{>0}$: FlexiCubes의 유연한 위상 규칙을 따라 사각형을 삼각형으로 나누는 방식을 조절한다.

세 모서리만으로 충분한 이유는 격자 구조에서 바로 나온다. 정육면체 셀에는 모서리가 12개 있고, 정규 격자에서 모서리 하나는 셀 네 개가 공유한다. 따라서 셀마다 최소 좌표 꼭짓점에서 뻗은 세 모서리를 맡기면 격자의 모든 모서리가 정확히 한 셀에 한 번 배정된다. 메시→O-Voxel 변환은 교차 모서리의 이웃 복셀을 활성화한다. 이 이웃을 모서리를 공유하는 네 셀로 읽으면, 그 모서리를 맡는 셀도 반드시 활성 상태가 되어 플래그를 저장할 자리가 생긴다. 사각형 한 장을 이루는 dual vertex 네 개도 모두 확보된다.

dual vertex 위치와 분할 가중치는 렌더링 손실 같은 다른 감독으로 신경망이 학습 과정에서 조정할 수 있는 값이기도 하다. 논문은 이를 기하 정밀도를 높이는 추가 수단으로 제시한다.

### 메시와 O-Voxel 사이의 최적화 없는 왕복 변환

메시→O-Voxel 변환은 세 단계로 진행된다. 먼저 메시 표면과 교차하는 모든 복셀 모서리를 찾아 이웃 복셀을 활성화한다. 다음으로 메시 삼각형에서 교차점과 법선을 해석적으로 계산해 Hermite 데이터를 얻는다. 마지막으로 활성 복셀마다 식 (2)를 풀어 dual vertex를 정한다. 반대 방향인 O-Voxel→메시 변환은 교차 모서리를 사이에 둔 이웃 활성 복셀의 dual vertex를 이어 사각형을 만든다. 그다음 분할 가중치에 따라 각 사각형을 삼각형 두 개로 나눈다.

두 방향 모두 최적화와 렌더링이 필요 없다. 메시를 O-Voxel로 바꾸는 데는 단일 CPU에서 몇 초, O-Voxel에서 표면과 재질을 복원하는 데는 수십 밀리초가 걸린다고 논문은 보고한다. 이 구성은 watertight·manifold 제약에서 자유롭다. 그래서 자기 교차 면과 완전히 갇힌 내부 구조도 그대로 다룰 수 있다. dual vertex는 DC의 설계대로 국소 기하 특징에 정렬되므로 날카로운 모서리와 법선 불연속도 보존된다.

![O-Voxel의 Flexible Dual Grid 구성과 메시·텍스처와의 양방향 변환 절차](/assets/img/posts/native-and-compact-structured-latents-for-3d-gen/figure3.png){: w="600" }
_그림 1. 논문 Figure 3. 위쪽 상자는 형상(Flexible Dual Grid)의 메시→O-Voxel 변환(오른쪽 화살표 행)과 메시 복원(왼쪽 화살표 행), 아래쪽 상자는 재질 속성의 텍스처 샘플링과 삼선형 보간 질의다. 오른쪽 패널은 복셀마다 저장되는 형상·재질 특징과 값의 범위다._

## 재질: 활성 복셀마다 저장하는 여섯 채널 PBR 속성

재질 특징은 활성 복셀마다 여섯 채널로 구성된다.

$$
\boldsymbol{f}_{i}^{\mathrm{mat}} = (\boldsymbol{c}_{i}, m_{i}, r_{i}, \alpha_{i}) \tag{3}
$$

$\boldsymbol{c}_i \in \mathbb{R}^3_{[0,1]}$는 base color, $m_i$는 metallic 비율, $r_i$는 roughness, $\alpha_i$는 불투명도이며 스칼라 세 개는 모두 $[0,1]$ 범위다. 구성은 표준 PBR 관례를 따른다. 저자들은 불투명도 채널 덕분에 반투명 표면을 다룰 수 있고, 이 기능이 이전 방법에는 없었다고 주장한다.

텍스처→O-Voxel 변환은 활성 복셀의 중심을 교차하는 각 삼각형에 투영하는 데서 시작한다. 투영점의 UV 좌표와 적절한 mipmap 수준으로 텍스처 맵에서 속성을 샘플링하고, 점-표면 거리에 따른 가중 평균으로 최종값을 정한다. 이 과정의 세부는 보충자료로 미뤄져 있다. 반대 방향에서는 질의점마다 이웃 복셀 속성을 삼선형 보간(trilinear interpolation)한다. 질의점은 vertex coloring이면 메시 꼭짓점이고, 텍스처 맵이면 텍셀에 대응하는 3D 표면점이다. 복원된 메시는 추가 후처리 없이 바로 렌더링할 수 있다.

이 정의에서 바로 따라 나오는 제약이 하나 있다. 재질 값은 활성 복셀마다 하나씩만 있고 질의점은 이웃 값의 삼선형 보간으로 얻는다. 따라서 복셀 간격보다 촘촘한 텍스처 변화는 이 표현에 담기지 않으며, 재질의 세밀도는 격자 해상도 $N$에 묶인다.

## SC-VAE: 공간-채널 재배치로 16× 다운샘플을 견디는 희소 합성곱 VAE

TRELLIS와 SparseFlex의 VAE는 transformer 기반이다. SC-VAE는 이와 달리 전부 희소 합성곱(sparse convolution)으로 구성된다. 저자들은 이 선택이 고해상도에서 계산 효율이 좋고 스케일이 달라져도 일반화가 잘 된다고 설명한다. 구조는 U자형 VAE 설계를 따른다. 인코더는 여러 잔차 블록을 거치며 희소 복셀 특징을 단계적으로 다운샘플하고, 디코더는 이 과정을 거꾸로 밟아 복원한다. 형상용 SC-VAE와 재질용 SC-VAE를 따로 두며, 재질 디코더는 업샘플링 중에 형상 디코더의 세분(subdivision) 구조를 공유한다.

![SC-VAE의 형상·재질 인코더-디코더와 다운샘플·업샘플 블록 구조](/assets/img/posts/native-and-compact-structured-latents-for-3d-gen/figure4.png){: w="700" }
_그림 2. 논문 Figure 4. 오른쪽 Sparse Residual Autoencoding 상자의 Spatial to Ch·Ch Average(다운샘플)와 Ch Duplicate·Ch to Spatial(업샘플) 경로가 식 (4)·(5)의 지름길이며, Add로 블록 출력에 더해진다. 재질 디코더는 Share Subdiv 화살표로 형상 디코더의 세분 구조를 공유한다._

### 식 (4)·(5): 자식 여덟 칸을 채널로 접고 다시 펴는 지름길

DC-AE의 residual autoencoding 원리를 희소 복셀로 옮긴 부분이다. 다운샘플·업샘플 블록 안에 파라미터 없는 잔차 지름길(shortcut)을 두고, 희소 격자에서 공간 차원과 채널 차원 사이로 정보를 재배치한다. 다운샘플 배율 2에서 세밀한 단계 특징이 $F_{\mathrm{fine}} \in \mathbb{R}^C$, 거친 단계 특징이 $F_{\mathrm{coarse}} \in \mathbb{R}^{C'}$이면(보통 $C' = 2C$) 다음과 같다.

$$
\begin{aligned}
F_{\mathrm{coarse}}^{\mathrm{raw}} &= \mathrm{stack}\left(F_{\mathrm{child}_{1}}, \dots, F_{\mathrm{child}_{8}}\right) \in \mathbb{R}^{8C}, \\
F_{\mathrm{coarse}} &= \mathrm{avg\_groups}\left(F_{\mathrm{coarse}}^{\mathrm{raw}}\right) \in \mathbb{R}^{C'}
\end{aligned} \tag{4}
$$

$$
\begin{aligned}
F_{\mathrm{fine}}^{\mathrm{raw}} &= \mathrm{unstack}\left(F_{\mathrm{coarse}}\right) \in \mathbb{R}^{8C'/8}, \\
F_{\mathrm{fine}} &= \mathrm{dup\_groups}\left(F_{\mathrm{fine}}^{\mathrm{raw}}\right) \in \mathbb{R}^{C}
\end{aligned} \tag{5}
$$

다운샘플 쪽은 부모 복셀 하나의 자식 여덟 칸 특징을 채널로 쌓아 $8C$ 채널을 만든다. 그다음 그룹 단위로 채널을 평균해 거친 잔차 추정을 얻는다. 희소 격자라 자식 여덟 칸이 다 차 있지 않을 수 있는데, 빈 칸은 0 벡터로 채운다. 업샘플 쪽은 거친 특징을 이웃 자식들에게 다시 분배한다. 식 (5)의 $\mathbb{R}^{8C'/8}$은 자식 8칸이 각각 $C'/8$ 채널을 받는다는 뜻으로 읽힌다. $\mathrm{dup\_groups}$는 그룹 안의 채널을 복사해 목표 차원 $C$에 맞춘다.

$C' = 2C$를 대입하면 차원 흐름이 구체적으로 보인다. 다운샘플은 $8C$ 채널을 $2C$개 그룹으로 나누므로 그룹마다 4채널을 평균한다. 업샘플은 $2C$ 채널을 자식 8칸에 $C/4$씩 나눈 뒤, 채널 복사로 4배 늘려 $C$를 맞춘다. 두 연산 모두 학습 파라미터가 없다. 그림 2에서 이 경로의 출력은 학습되는 블록 출력에 더해진다(Add). 따라서 학습 경로는 공간-채널 재배치로 얻은 추정에서 벗어난 부분을 맡는 구조가 된다. 저자들은 이 지름길이 높은 공간 압축에서 생기는 최적화 어려움을 완화한다고 설명하며, 근거는 아래 Table 3의 ablation이다.

```python
# 식 (4)·(5)의 파라미터 없는 지름길, 다운샘플 배율 2
# C: 세밀한 단계 채널 수, C_out: 거친 단계 채널 수 (논문의 전형적 설정은 C_out = 2C)
# 어느 채널끼리 그룹을 이루는지는 식 (4)·(5)가 정하지 않으므로 group_mean / group_repeat로 추상화한다

def space_to_channel(children):            # children: 부모 하나의 자식 8칸, 각 칸은 R^C 또는 None
    feats = [c if c is not None else zeros(C) for c in children]   # 빈 자식은 0 벡터
    raw = concat(feats)                     # R^{8C}            (stack)
    return group_mean(raw, num_groups=C_out)    # R^{C_out}, 그룹당 8C/C_out 채널 평균 (avg_groups)

def channel_to_space(parent):               # parent: R^{C_out}
    parts = split(parent, 8)                # 자식 8칸, 각 R^{C_out/8}  (unstack)
    return [group_repeat(p, C) for p in parts]  # 각 R^C, 채널 복사로 C에 맞춤 (dup_groups)
```

### 조기 가지치기 업샘플러와 합성곱 한 겹의 잔차 블록

업샘플러에는 [XCube](/posts/xcube-large-scale-3d-generative-modeling-using-s/)에서 쓰인 조기 가지치기(early-pruning)를 적용한다. 매 업샘플 단계 전에 각 부모 노드에 대해 자식 8칸 중 활성 자식을 가리키는 이진 마스크 $\hat{\boldsymbol{\rho}} \in \{0,1\}^8$을 예측한다. 비활성으로 판정된 노드는 이후 단계에서 건너뛰므로 실행 시간과 메모리가 줄어든다. 구현할 때 주의할 점이 이 정의에서 따라 나온다. 상위 단계에서 비활성으로 잘린 노드는 자손이 생기지 않는다. 따라서 거친 단계의 마스크 오류는 같은 디코딩 경로 안에서 하위 단계가 복구할 수 없다. 재질 디코더는 형상 디코더의 세분 구조를 공유하므로 같은 구조 위에서 재질을 복원한다.

잔차 블록도 다시 설계했다. 논문은 희소성이 높은 데이터에서 희소 합성곱의 실효 연산량과 파라미터 효율이 낮다고 지적한다. 그래서 표준 잔차 블록의 합성곱 두 겹을 합성곱 한 겹(submanifold convolution)과 더 적은 정규화·활성화 층으로 바꿨다. ConvNeXt식 단순화를 따른 것이다. 두 번째 합성곱 자리에는 Transformer FFN처럼 채널을 넓히는 point-wise MLP를 넣었다. 저자들은 이 변경이 효율을 해치지 않으면서 재구성 품질을 높인다고 주장하며, 이 역시 Table 3에서 검증한다.

### 두 단계 학습: O-Voxel 직접 감독 뒤 렌더링 감독 (식 6, 7)

1단계는 저해상도 데이터에서 O-Voxel 자체를 재구성 대상으로 삼아 학습을 빠르게 안정화한다.

$$
\begin{aligned}
\mathcal{L}_{\mathrm{s1}} &= \lambda_{\mathrm{v}} \lvert\hat{\boldsymbol{v}} - \boldsymbol{v}\rvert_{2}^{2} + \lambda_{\delta}\, \mathrm{BCE}(\hat{\boldsymbol{\delta}}, \boldsymbol{\delta}) + \lambda_{\rho}\, \mathrm{BCE}(\hat{\boldsymbol{\rho}}, \boldsymbol{\rho}) \\
&\quad + \lambda_{\mathrm{mat}} \lvert\hat{\boldsymbol{f}}^{\mathrm{mat}} - \boldsymbol{f}^{\mathrm{mat}}\rvert_{1} + \lambda_{\mathrm{KL}} \mathcal{L}_{\mathrm{KL}}
\end{aligned} \tag{6}
$$

각 항은 O-Voxel의 서로 다른 구성 요소를 맡는다.

- dual vertex 위치 $\boldsymbol{v}$: MSE로 표면의 위치를 맞춘다.
- dual 면 플래그 $\boldsymbol{\delta}$: BCE로 어느 사각형이 존재하는지, 즉 위상을 맞춘다.
- 가지치기 마스크 $\boldsymbol{\rho}$: BCE로 디코더가 어떤 자식 복셀을 만들지 정하는 희소 구조를 맞춘다.
- 재질 속성: L1로 맞춘다.
- KL 항: 잠재 분포를 정규화한다.

식 (6)에는 분할 가중치 $\gamma$에 대한 직접 항이 없고, 메시→O-Voxel 절차 설명에도 $\gamma$를 계산하는 단계가 나오지 않는다. 3.1.1절은 분할 가중치가 렌더링 손실 같은 다른 감독으로 조정될 수 있다고 적는다. 따라서 $\gamma$는 2단계 렌더링 감독을 통해 학습되는 값으로 읽힌다.

2단계는 고해상도에서 렌더링 기반 지각 감독을 더한다.

$$
\mathcal{L}_{\mathrm{s2}} = \mathcal{L}_{\mathrm{s1}} + \mathcal{L}_{\mathrm{render}} \tag{7}
$$

mask·depth·normal 맵을 렌더링해 L1로 감독하고, normal에는 SSIM과 LPIPS 항을 추가한다. 재질 속성도 렌더링해 같은 지각 손실로 감독한다. 카메라는 무작위로 배치하되 near plane을 얕게 둬 표면을 잘라 보게 한다. 외부와 내부 구조를 함께 학습시키기 위한 장치다. 손실의 세부는 보충자료로 미뤄져 있고, 가중치 $\lambda$ 값들은 본문에 제시되지 않는다.

형상과 재질을 두 SC-VAE로 나눈 이유도 논문에 명시되어 있다. 형상을 먼저 생성하고 재질을 뒤이어 생성하는 순차 구성을 가능하게 하기 위해서다. 특히 주어진 형상에 재질만 생성하는 용도를 열어 두기 위해서다.

## 희소 구조, 형상 잠재, 재질 잠재로 나눈 세 개의 DiT

생성은 TRELLIS의 전체 설계를 따르되, [플로 매칭](/posts/flow-matching/)으로 학습하는 [DiT](/posts/dit/) 세 개로 구성된다.

```text
이미지 특징(DINOv3-L)
  ├─[1] 희소 구조 DiT : 희소 복셀 격자의 점유 배치 예측
  ├─[2] 형상 DiT     : 활성 위치마다 형상 잠재 생성 ──► 형상 SC-VAE 디코더 ──► 메시
  └─[3] 재질 DiT     : 이미지 + 생성된 형상 잠재를 조건으로 재질 잠재 생성
                       ──► 재질 SC-VAE 디코더(형상 디코더의 세분 구조 공유) ──► PBR 속성
```

앞의 두 단계는 대체로 TRELLIS의 전략을 따른다. 새로 추가된 재질 단계는 희소 DiT가 입력 이미지와 생성된 형상 잠재를 함께 조건으로 받아 재질 잠재를 예측하는 구조다. 논문은 형상과 재질을 같은 네이티브 3D 잠재 영역에서 생성하므로 위상이 복잡해도 둘의 공간 정렬이 보장된다고 설명한다. 모든 DiT는 AdaLN-single 변조와 RoPE(rotary position embedding)를 쓰며, 논문은 이를 확장성과 해상도 간 일반화를 위한 선택으로 설명한다. 저자들은 SC-VAE의 높은 공간 압축 덕분에 TRELLIS의 합성곱 패킹과 스킵 연결을 없애고 vanilla 형태의 DiT를 쓸 수 있었다고 설명한다.

학습은 점진적으로 진행된다. 희소 구조 생성기는 512×512 조건 이미지로 먼저 학습해 거친 점유 사전과 전역 배치를 익힌다. 형상·재질 생성기는 출력 해상도를 512³(잠재 해상도 32³)에서 1024³(잠재 해상도 64³)로 올리고, 조건 이미지 해상도도 1024로 함께 올린다. 두 쌍 모두 축마다 512/32 = 16, 1024/64 = 16으로 SC-VAE의 16× 다운샘플과 맞는다.

| 항목 | SC-VAE | 생성 DiT (각각) |
|---|---|---|
| 데이터 | Trellis-500K 설정에서 PBR 재질이 없는 자산을 뺀 Objaverse-XL·ABO·HSSD | TexVerse를 더한 약 800K 자산, 자산당 무작위 FoV·조명으로 Blender 16뷰 렌더 |
| 규모 | – | 약 1.3B (폭 1536, 블록 30, 헤드 12, MLP 폭 8192) |
| 하드웨어·배치 | H100 16장, 배치 128 | H100 32장, 배치 256 |
| 최적화 | AdamW, 학습률 1×10⁻⁴, weight decay 0.01 | AdamW, 학습률 1×10⁻⁴, weight decay 0.01, classifier-free guidance drop rate 0.1 |
| 기타 | Submanifold 합성곱의 최적화된 Triton 구현 | 이미지 특징은 DINOv3-L |

서론은 전체 생성 모델을 약 40억 파라미터로 소개한다. 생성 시간은 NVIDIA H100에서 텍스처를 포함한 512³ 자산에 약 3초, 1024³에 약 17초, 1536³에 약 60초라고 보고하며, 논문 Figure 1 캡션은 1536³ 자산 하나에 형상 약 35초와 텍스처 약 25초를 적는다. 반면 실험 절은 모든 실행 시간 통계를 A100 기준으로 보고한다고 명시한다. 따라서 서론의 생성 시간과 아래 Table 1의 디코딩 시간은 같은 하드웨어에서 잰 값으로 묶어 읽으면 안 된다. 서론은 기존 대형 3D 생성 모델보다 훨씬 빠르다고 쓰지만, 본문 범위에서 비교 대상의 생성 시간은 수치로 제시되지 않는다.

## Table 1: 1024³ 형상을 9.6K 토큰으로 재구성할 때의 충실도와 디코딩 시간

재구성 평가는 Toys4K 벤치마크와 Sketchfab 자산 90개로 구성된 평가셋에서 진행한다. Sketchfab 평가셋은 최근 2년 안에 공개되었고 복잡한 PBR 재질과 세밀한 형상을 가진 자산으로 골랐다. 두 평가셋 모두 학습에 쓰이지 않았다. 비교 대상은 다음 네 방법이다.

- Shape2Vecset 기반: Dora
- 희소 복셀 기반: TRELLIS, Direct3D-S2, SparseFlex

지표는 세 묶음이다.

- MD와 그 F1: 양방향 점-메시 거리로, 내부 구조를 포함한 전체 표면(All Surface)을 본다.
- CD와 그 F1: 보이는 표면에서 샘플링한 점구름 사이의 Chamfer 거리로, 바깥 면(Outer Surface)만 본다.
- PSNR·LPIPS: 렌더링한 normal map의 품질을 본다.

MD와 CD는 ×10⁶을 곱한 값이고, 디코딩 시간은 A100 기준이다.

**Toys4K**

| 방법 | #Token (#Dim) | $f_{\text{down}}$ | Dec. (s)↓ | MD↓ | F1$_{1\text{e-}8}$↑ | CD↓ | F1$_{1\text{e-}6}$↑ | PSNR↑ | LPIPS↓ |
|---|---|---|---|---|---|---|---|---|---|
| Dora | 2.0K (131K) | – | 37.7 | 366.1 | 0.019 | 325.3 | 0.140 | 27.26 | 0.117 |
| Dora | 4.1K (262K) | – | 43.0 | 360.8 | 0.019 | 327.3 | 0.138 | 27.32 | 0.115 |
| TRELLIS | 9.6K (77K) | 4× | 0.108 | 85.07 | 0.074 | 2.755 | 0.544 | 30.29 | 0.067 |
| Direct3D-S2 512 | 3.0K (48K) | 8× | 1.86 | 137.6 | 0.002 | 23.85 | 0.027 | 26.34 | 0.138 |
| Direct3D-S2 1024 | 17K (271K) | 8× | 13.0 | 73.17 | 0.001 | 13.45 | 0.001 | 27.38 | 0.134 |
| SparseFlex 512 | 56K (452K) | 4× | 1.22 | 1.303 | 0.735 | 0.8366 | 0.840 | 36.56 | 0.027 |
| SparseFlex 1024 | 225K (1799K) | 4× | 3.21 | 0.3132 | 0.845 | 0.8062 | 0.843 | 37.34 | 0.042 |
| Ours 512 | 2.2K (70K) | 16× | 0.077 | 0.0323 | 0.888 | 0.5890 | 0.851 | 39.54 | 0.013 |
| Ours 1024 | 9.6K (306K) | 16× | 0.301 | 0.0042 | 0.971 | 0.5660 | 0.855 | 43.11 | 0.005 |

**Sketchfab Featured** (#Token, $f_{\text{down}}$, Dec.는 위 표와 같다)

| 방법 | MD↓ | F1$_{1\text{e-}8}$↑ | CD↓ | F1$_{1\text{e-}6}$↑ | PSNR↑ | LPIPS↓ |
|---|---|---|---|---|---|---|
| Dora 2.0K | 987.2 | 0.020 | 1182. | 0.130 | 22.02 | 0.175 |
| Dora 4.1K | 1139. | 0.020 | 1351. | 0.130 | 22.09 | 0.174 |
| TRELLIS | 49.20 | 0.031 | 8.171 | 0.286 | 24.31 | 0.110 |
| Direct3D-S2 512 | 128.0 | 0.002 | 26.64 | 0.032 | 22.76 | 0.159 |
| Direct3D-S2 1024 | 70.13 | 0.001 | 14.06 | 0.000 | 23.82 | 0.138 |
| SparseFlex 512 | 3.221 | 0.487 | 1.881 | 0.783 | 29.46 | 0.055 |
| SparseFlex 1024 | 0.7593 | 0.684 | 1.129 | 0.828 | 32.12 | 0.036 |
| Ours 512 | 0.1572 | 0.613 | 0.7447 | 0.833 | 31.00 | 0.034 |
| Ours 1024 | 0.0170 | 0.868 | 0.6402 | 0.850 | 35.26 | 0.013 |

Ours 1024는 두 평가셋의 여섯 품질 지표 모두에서 가장 좋은 값이다. 가장 강한 비교 대상인 SparseFlex 1024와 비교하면 내부를 포함하는 MD의 격차가 바깥 면만 보는 CD의 격차보다 훨씬 크다.

| 평가셋 | MD (SparseFlex 1024 → Ours 1024) | CD (SparseFlex 1024 → Ours 1024) |
|---|---|---|
| Toys4K | 0.3132 → 0.0042 | 0.8062 → 0.5660 |
| Sketchfab | 0.7593 → 0.0170 | 1.129 → 0.6402 |

이 차이는 필드 기반 표현과의 격차가 주로 내부·비다양체 구조에서 벌어진다는 해석과 양립한다.

저자들은 모든 지표에서 비교 대상을 큰 차이로 앞선다고 쓴다. 표를 행 단위로 보면 이 주장에는 조건이 붙는다. Ours 512는 Sketchfab에서 225K 토큰을 쓰는 SparseFlex 1024보다 두 지표에서 낮다.

- F1$_{1\text{e-}8}$: 0.613 대 0.684
- normal PSNR: 31.00 대 32.12

디코딩 시간에서는 Ours 512가 0.077초로 가장 빠르다. 반면 Ours 1024의 0.301초는 TRELLIS의 0.108초보다 느리다. Direct3D-S2 1024의 13.0초, SparseFlex 1024의 3.21초보다는 빠르다.

토큰 수와 전체 잠재 크기도 구분해서 읽어야 한다. Ours 1024는 TRELLIS와 같은 9.6K 토큰을 쓰지만, 괄호의 #Dim은 TRELLIS가 77K, Ours 1024가 306K다. Direct3D-S2 1024는 토큰이 17K로 더 많지만 #Dim은 271K로 Ours 1024보다 작다. 이 표현이 줄인 것은 토큰 수이며, 전체 잠재 크기는 같은 토큰 수의 TRELLIS보다 크다. DiT가 처리하는 시퀀스 길이는 토큰 수로 정해지므로, 생성 단계 비용에서는 토큰 수가 더 직접적인 지표라고 해석할 수 있다.

재질 재구성에는 형상이 주어졌을 때 재질만 인코딩하는 마땅한 비교 대상이 없다. 그래서 이 방법의 수치만 보고된다. 직접 렌더링한 PBR 속성 맵에서 PSNR 38.89 dB와 LPIPS 0.033, 셰이딩한 이미지에서 38.69 dB와 0.026이다.

## AI 생성 이미지 100장 기준 생성 비교와 형상 조건 텍스처 생성

이미지 조건 생성은 학습-테스트 분리를 위해 AI로 생성한 이미지 프롬프트 100장으로 평가한다. 비교 대상은 TRELLIS, Hi3DGen, Direct3D-S2, Step1X-3D, Hunyuan3D 2.1이다. 지표는 다음과 같다.

- 시각 정렬: CLIP 점수
- 기하 유사도: 멀티모달 모델 ULIP-2와 Uni3D
- 접미사 -N: normal map으로 잰 값
- 사용자 연구: 약 40명이 같은 100개 프롬프트에 대해 투표한 선호도. 결과물은 모든 방법을 같은 조건에서 선별 없이 생성했다.

PBR 자산 렌더링에는 nvdiffrec의 split-sum 렌더러를 쓴다.

| 방법 | CLIP↑ | CLIP-N↑ | ULIP-2↑ | Uni3D↑ | Pref%↑ | Pref-N%↑ |
|---|---|---|---|---|---|---|
| TRELLIS | 0.876 | 0.748 | 0.470 | 0.414 | 6.40% | 2.82% |
| Hi3DGen | – | 0.753 | 0.395 | 0.373 | – | 6.57% |
| Direct3D-S2 | – | 0.746 | 0.420 | 0.392 | – | 12.2% |
| Step1X-3D | 0.875 | 0.738 | 0.464 | 0.411 | 11.8% | 0.469% |
| Hunyuan3D 2.1 | 0.869 | 0.753 | 0.474 | 0.427 | 13.3% | 7.51% |
| Ours | 0.894 | 0.758 | 0.477 | 0.436 | 66.5% | 69.0% |

이 방법이 여섯 열 모두에서 가장 높지만, 정렬 지표와 선호도의 격차는 크기가 다르다.

- 정렬 지표: CLIP이 TRELLIS의 0.876 대 0.894, ULIP-2가 Hunyuan3D 2.1의 0.474 대 0.477, Uni3D가 0.427 대 0.436으로 차이가 작다. 표에는 표준편차나 신뢰구간이 없다.
- 사용자 선호: Pref% 66.5%, Pref-N% 69.0%로, 각 열의 다음 순위인 13.3%(Hunyuan3D 2.1)와 12.2%(Direct3D-S2)와 차이가 크다.

Hi3DGen과 Direct3D-S2는 CLIP과 Pref% 칸이 비어 있다. 여섯 방법을 모두 같은 기준으로 비교할 수 있는 열은 normal map 기반 지표와 ULIP-2·Uni3D다.

정성 결과로 논문은 세밀한 기어, 닫힌 조종석, 열린 잎과 꽃처럼 내부가 복잡하거나 비다양체인 형상을 예로 든다. 새로운 조명 아래에서 유리·금속 같은 반투명·반사 재질을 재현하는 사례도 제시한다.

![여러 생성 시스템과의 normal 및 렌더·PBR 속성 시각 비교](/assets/img/posts/native-and-compact-structured-latents-for-3d-gen/figure6.jpg){: w="800" }
_그림 3. 논문 Figure 6. 왼쪽 입력 이미지 다음으로 Ours, Hunyuan3D 2.1, Step1X-3D, TRELLIS, Direct3D-S2, Hi3DGen 순서다. 큰 이미지가 normal, 작은 이미지가 최종 렌더와 base color·metallic·roughness이며, Step1X-3D와 TRELLIS는 최종 렌더만 있고(No PBR) Direct3D-S2와 Hi3DGen은 normal만 표시된다._

세 번째 단계인 재질 DiT는 3D 메시와 참조 이미지를 받아 단독 PBR 텍스처 합성 모델로도 쓸 수 있다. 비교 대상은 다중 뷰 PBR 생성 후 융합하는 Hunyuan3D-Paint와 UV 기반 TEXGen이다. 논문은 다중 뷰 방식이 형상과 합성 이미지 사이, 그리고 뷰 사이의 불일치 때문에 고스팅이나 흐린 텍스처를 자주 보이고, UV 기반 방식은 모호한 UV 차트와 이음매 아티팩트로 품질이 떨어진다고 지적한다. 반면 이 방법은 외형을 3D 안에서 바로 추론하므로 더 선명한 텍스처와 일관된 형상-재질 정렬을 얻고, 가려진 내부 표면에도 텍스처를 합성한다고 설명한다. 이 비교의 근거는 Figure 7의 정성 비교이며, 4.3절에는 텍스처 생성의 정량 표가 없다.

![형상과 참조 이미지가 주어졌을 때의 PBR 텍스처 생성 비교](/assets/img/posts/native-and-compact-structured-latents-for-3d-gen/figure7.jpg){: w="600" }
_그림 4. 논문 Figure 7. 맨 위 행의 참조 이미지와 형상에 대해 Ours, Hunyuan3D 2.1, TEXGen의 텍스처 결과와 빨간 상자 확대 영역을 비교한다. 본문은 Hunyuan3D 2.1 행의 방법을 Hunyuan3D-Paint로 부르며, TEXGen은 PBR 속성 없이 색 텍스처만 낸다._

## Table 3: 잔차 지름길과 최적화 잔차 블록을 뺀 SC-VAE

ablation은 Sketchfab 큐레이션 자산에서 256³ 해상도로, 형상 재구성 지표만으로 수행했다. 설정 이름의 f는 본문이 16×, 32× 압축이라고 부르는 공간 다운샘플 배율이다. c는 잠재 채널 수로 읽히며, Table 1의 Ours 1024가 9.6K 토큰에 306K 차원으로 토큰당 약 32차원인 것과 맞는다.

| 설정 | #Token | Dec. (ms)↓ | MD↓ | F1$_{1\text{e-}8}$↑ | PSNR↑ | LPIPS↓ |
|---|---|---|---|---|---|---|
| SC-VAE f16c32 | 503 | 28.6 | 1.032 | 0.312 | 27.26 | 0.072 |
| w/o Residual AE | 503 | 28.7 | 1.747 | 0.268 | 26.73 | 0.081 |
| w/o Opt. ResBlock | 503 | 29.6 | 1.198 | 0.285 | 26.67 | 0.083 |
| SC-VAE f32c128 | 118 | 33.9 | 1.405 | 0.273 | 26.65 | 0.081 |
| w/o Residual AE | 118 | 34.0 | 7.394 | 0.192 | 25.01 | 0.102 |

잔차 지름길 대신 평균 풀링과 최근접 이웃 업샘플링을 쓰면 압축 배율에 따라 저하 폭이 달라진다.

| 압축 | MD (지름길 있음 → 없음) | PSNR (지름길 있음 → 없음) | 본문의 표현 |
|---|---|---|---|
| 16× | 1.032 → 1.747 | 27.26 → 26.73 | MD 69% 증가, PSNR 0.5 dB 하락 |
| 32× | 1.405 → 7.394 | 26.65 → 25.01 | 526%, 1.6 dB |

7.394는 1.405의 약 5.26배다. 따라서 32×의 526%는 증가분이 아니라 원래 값 대비 배율로 읽어야 수치와 맞는다. 저자들은 이 두 쌍의 비교를 근거로, 잔차 지름길을 둔 설계가 강한 공간 병목에서도 충실도를 유지한다고 결론짓는다.

최적화 잔차 블록을 표준 잔차 블록으로 바꾸면 MD가 1.032에서 1.198로(본문 표현 16% 증가), PSNR이 27.26에서 26.67 dB로(0.6 dB 하락) 나빠진다. 본문은 실행 시간이 변하지 않는다고 적는다. 표의 디코딩 시간은 최적화 블록 쪽이 28.6 ms, 표준 블록 쪽이 29.6 ms다.

지름길을 유지한 채 f16c32에서 f32c128로 가면 토큰은 503에서 118로 준다. 대신 MD는 1.032에서 1.405로 오르고, 디코딩 시간은 28.6 ms에서 33.9 ms로 늘어난다. 이 디코딩 시간 증가의 원인은 본문에서 설명되지 않는다. 이 표는 형상 SC-VAE만 256³에서 다룬다. 재질 SC-VAE, 1024³ 설정, 조기 가지치기, 두 단계 학습 각각의 기여는 여기서 분리되지 않는다.

## 형상 생성기를 재귀 적용하는 테스트 시간 해상도 확장

형상 SC-VAE는 희소 구조를 16배 업샘플하면서도 토큰을 적게 쓴다. 논문은 이 성질을 이용해 두 번째 단계의 형상 생성기를 재귀적으로 적용하면 학습 해상도보다 높은 해상도의 형상을 만들 수 있다고 설명한다. Figure 8은 1024³에서 1536³으로 올리는 예를 보인다. 학습한 해상도 범위 안에서도 중간 정제 단계를 넣을 수 있다. 다운샘플한 희소 구조에 먼저 모델을 적용하는 방식이며, 국소 오류를 고치고 이후 고해상도 생성의 배치를 깨끗하게 만든다고 한다. 저자들은 재귀 깊이를 늘릴수록 더 세밀하고 안정된 출력을 얻는 효율-충실도 조절 수단으로 제시한다. 이 절의 근거는 Figure 8의 정성 비교이며, 재귀 깊이에 따른 수치 평가는 본문에 함께 제시되지 않는다.

서론과 Figure 1이 보고한 1536³ 생성 예는 형상과 텍스처를 모두 포함하며, 생성기 학습에 쓴 최대 출력 해상도 1024³를 넘는다. 재질의 세밀도가 격자 해상도에 묶여 있다는 앞의 분석과 함께 보면, 해상도를 올리는 이 경로는 형상뿐 아니라 재질 표현의 해상도를 올리는 수단으로도 읽힌다.
