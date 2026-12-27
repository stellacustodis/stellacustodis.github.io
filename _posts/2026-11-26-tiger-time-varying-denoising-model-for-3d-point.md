---
title: "TIGER: Time-Varying Denoising Model for 3D Point Cloud Generation with Diffusion Process"
seo_title: "TIGER 논문 리뷰: 시점마다 가중치를 바꾸는 3D 점군 확산"
date: 2026-11-26 01:42:10 +0900
permalink: /posts/tiger-time-varying-denoising-model-for-3d-point/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-model, point-cloud, transformer, position-encoding]
description: "TIGER는 3D 점군의 역확산 시점마다 트랜스포머의 전역 특성과 합성곱의 국소 특성에 주는 가중치를 바꾼다. ShapeNetv2 실험에서 고정 균등 가중치와 시점별 마스크를 비교하고, 표본 추출 조건별로 PVD와 LION의 생성 결과를 대조한다."
related: [tfdm-time-variant-frequency-based-point-cloud-di]
paper:
  authors: "Zhiyuan Ren, Minchul Kim, Feng Liu, Xiaoming Liu"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Michigan State University"]
  code: "https://github.com/Zhiyuan-R/Tiger-Diffusion"
---

## 점군의 윤곽이 잡히는 시점과 표면이 다듬어지는 시점

TIGER는 3D 점군(point cloud)의 역확산 시점에 따라 어텐션(attention)과 합성곱에 다른 가중치를 준다. 저자들의 비교에서 어텐션 기반 모델은 잡음 제거 초기에 물체의 윤곽을 더 빨리 형성했고, 합성곱 기반 모델은 최종 출력에서 국소 표면의 세부를 더 잘 나타냈다. TIGER는 트랜스포머([Transformer](/posts/attention-is-all-you-need/))로 잠재점 사이의 전역 관계를 집계하고, 얕은 합성곱 신경망(convolutional neural network, CNN)으로 국소 특성을 추출한다. 시점별 가중치를 학습해 두 특성을 합친다.

[PointFlow](/posts/pointflow-3d-point-cloud-generation-with-continu/)는 연속 정규화 흐름(continuous normalizing flow)으로 점군의 점 분포를 모델링했다. PVD와 LION은 점과 복셀(voxel)을 함께 사용하는 표현에 확산을 적용했고, LION은 점군을 잠재 공간에 인코딩했다. 두 확산 모델은 잡음 제거기에 점-복셀 합성곱 신경망(Point-Voxel CNN, [PVCNN](/posts/point-voxel-cnn-for-efficient-3d-deep-learning/))을 사용한다.

## 희소 잠재점에서 전역 관계를 계산하고 입력 점마다 잡음을 예측한다

점이 $N$개인 원본 점군은 $X_0\in\mathbb R^{N\times3}$이다. 정방향 확산은 시점별 잡음 스케일 $\beta_1,\ldots,\beta_T$를 따른다. 식 (1)에서 $X_{t-1}$에서 $X_t$로 가는 가우시안 전이의 평균은 $\sqrt{1-\beta_t}X_{t-1}$이고 공분산은 $\beta_t I$다. 식 (2)의 역전이에서는 분산 $\sigma_t^2$를 고정 스케줄에 두고 평균 $\mu_\theta(X_t,t)$를 모델링한다. $I$는 단위행렬이다.

$$
p_\theta(X_{t-1}\mid X_t)
=\mathcal N\!\left(\mu_\theta(X_t,t),\,\sigma_t^2 I\right).
$$

잡음 제거기의 직접 출력은 $X_t$의 각 점에 대응하는 3차원 잡음 예측 $\epsilon_\theta(X_t,t)\in\mathbb R^{N\times3}$이다. 식 (3)의 잡음 예측 손실에서 $\epsilon$은 정답 잡음이다. 손실은 정답과 예측의 제곱 오차를 학습 시점 $t$에 대해 평균한다.

$$
\mathcal L_{\mathrm{simple}}
=\mathbb E_{t\sim[1,T]}
\left[\left\|\epsilon-\epsilon_\theta(X_t,t)\right\|_2^2\right].
$$

생성은 가우시안 잡음 $X_T$에서 시작한다. 각 단계에서 현재 점군 $X_t$의 잡음을 예측하고, 예측한 잡음으로 역전이 분포의 평균을 정한다. 그 가우시안 분포에서 이전 시점의 점군 $X_{t-1}$을 샘플링하는 과정을 $T$번 반복한다.

![잠재점군에서 국소·전역 특성을 계산해 시점별로 합치는 TIGER 구조](/assets/img/posts/tiger-time-varying-denoising-model-for-3d-point/figure2.png){: w="800" }
_그림 2. 두 분기는 같은 잠재점군에서 특성을 계산한다. 두 특성을 시점별로 융합해 잡음을 예측하고, 역전이로 이전 시점의 점군을 얻는다._

인코더는 $X_t$를 한 축의 해상도가 $L$인 복셀 격자로 옮긴다. 식 (4)의 합 $\sum_{n=1}^{N}$은 각 복셀에 속하는 점의 특성을 모은다. 3D 합성곱과 Swish 활성화, 그룹 정규화(GroupNorm)를 거쳐 복셀마다 $d$개 채널을 갖는 잠재 볼륨 $\hat V\in\mathbb R^{L\times L\times L\times d}$를 만든다. 별도로 가장 먼 점 샘플링(farthest point sampling)을 적용해 $X_t$에서 $M<N$개의 점을 뽑는다. 그 좌표 $X_t^s\in\mathbb R^{M\times3}$에서 $\hat V$를 삼선형 보간(trilinear interpolation)하면 잠재점 특성 $\hat X_t\in\mathbb R^{M\times d}$를 얻는다. 이때 보간 질의와 특성의 행이 대응하므로, 각 잠재점의 좌표를 뒤에서 해당 토큰의 위치 인코딩에 사용할 수 있다.

## 축마다 위상을 옮기는 PSPE와 좌표를 한 스칼라로 합치는 BλPE

트랜스포머는 식 (5)의 이중 PatchNorm으로 잠재점 특성을 토큰으로 바꾼다. 다층 퍼셉트론(multilayer perceptron, MLP) 앞뒤에 층 정규화(LayerNorm, LN)를 배치한다. 출력 $T=\mathrm{LN}(\mathrm{MLP}(\mathrm{LN}(\hat X_t)))$의 크기는 $M\times D$이고, 논문은 $D=2d$로 둔다. 토큰 배열 순서는 임의이므로 공간적 위치는 각 토큰에 대응하는 $X_t^s$의 좌표로 표현한다.

위상 이동 위치 인코딩(Phase Shift Position Encoding, PSPE)은 한 주파수에서 $x,y,z$ 각 축에 사인·코사인 두 채널씩을 할당한다. 식 (6)과 (7)의 공통 분모를 $a_i=10000^{2i/D}$로 둔다. $i$는 주파수 인덱스이고, $j=1,2,3$은 각각 $x,y,z$에 해당한다. 한 점의 $j$번째 좌표 $pos_j$는 다음 두 채널에 들어간다.

$$
\begin{aligned}
\phi_{ij} &= \frac{pos_j}{a_i}+(j-1)\frac{2\pi}{3},\\
P_{\mathrm{emb}}(pos_j,6i+2(j-1)) &= \sin\phi_{ij},\\
P_{\mathrm{emb}}(pos_j,6i+2(j-1)+1) &= \cos\phi_{ij}.
\end{aligned}
$$

기수 $\lambda$ 위치 인코딩(Base-$\lambda$ Position Encoding, BλPE)은 식 (8)에서 좌표를 $s=x+\lambda y+\lambda^2z$로 합친다. 식 (9)와 (10)의 채널 $2i,2i+1$에는 각각 $\sin(s/a_i)$와 $\cos(s/a_i)$를 넣는다. 논문에서 $\lambda$는 $1000$이다. PSPE는 축별 성분을 표현하는 데 주파수당 6개 채널을 쓰고, BλPE는 합쳐진 스칼라를 표현하는 데 2개를 쓴다.

식 (6)~(10)에 삼각함수의 덧셈 공식을 적용하면, 좌표 이동 후의 인코딩을 기존 사인·코사인 쌍의 선형 변환으로 쓸 수 있다. 한 쌍의 위상을 $\phi$, 좌표 이동에 따른 위상 변화를 $\Delta\phi$라 하면 다음 관계가 성립한다.

$$
\begin{bmatrix}
\sin(\phi+\Delta\phi)\\
\cos(\phi+\Delta\phi)
\end{bmatrix}
=
\begin{bmatrix}
\cos\Delta\phi & \sin\Delta\phi\\
-\sin\Delta\phi & \cos\Delta\phi
\end{bmatrix}
\begin{bmatrix}
\sin\phi\\
\cos\phi
\end{bmatrix}.
$$

PSPE에서는 고정 위상 오프셋이 위상 차에서 소거되어 각 축의 변환이 $\Delta\phi=\Delta pos_j/a_i$로 정해진다. BλPE에서는 $\Delta\phi=(\Delta x+\lambda\Delta y+\lambda^2\Delta z)/a_i$이므로 같은 스칼라 변화를 만드는 좌표 이동은 같은 위상 변환을 준다.

## 위치 관계 행렬을 각 어텐션 블록의 내적 점수에 곱한다

식 (11)에서 트랜스포머 블록은 층 정규화한 $T_{l-1}$에 다중 헤드 자기 어텐션(multi-head self-attention, MHA)을 적용하고 $T_{l-1}$을 잔차로 더한다. 이어서 층 정규화와 MLP를 거친 뒤 다시 잔차를 더한다. 마지막 블록의 출력이 전역 특성 $X_{\mathrm{tr}}\in\mathbb R^{M\times D}$다. TIGER는 블록을 쌓는 동안에도 좌표 정보가 점수에 반영되도록 각 MHA에 위치 관계 행렬 $H$를 사용한다.

위치 임베딩 행렬 $P_{\mathrm{emb}}\in\mathbb R^{M\times D}$를 $W_p\in\mathbb R^{D\times Z}$로 투영하면, 식 (14)의 $H$는 다음과 같다.

$$
H=\operatorname{Softmax}\!\left((P_{\mathrm{emb}}W_p)(P_{\mathrm{emb}}W_p)^\top\right)
\in \mathbb R^{M\times M}.
$$

식 (15)는 세 투영의 입력을 $T_l$, 출력을 $T_{l\ast}$로 표기한다. 점수 연산을 풀어 쓸 때는 어텐션에 들어가는 토큰 행렬을 $U\in\mathbb R^{M\times D}$로 둔다. 투영 행렬 $W_q,W_k,W_v$는 각각 $D\times Z$이며, $Q=UW_q$, $K=UW_k$, $V=UW_v$다. $QK^\top$의 행과 열은 각각 질의점과 키 점을 나타낸다. 같은 크기의 $H$를 내적 점수에 원소별로 곱한 뒤, 토큰 차원 $D$의 제곱근으로 나눈다.

$$
A=\operatorname{Softmax}\!\left(
\frac{QK^\top\odot H}{\sqrt D}
\right).
$$

$AV$는 식 (15)에서 값 투영을 가중합한 결과다. 같은 내적에 더 작은 $H$ 성분을 곱하면 정규화 전 점수의 절댓값이 작아진다. 최종 가중치는 바뀐 점수들에 소프트맥스(softmax)를 적용한 결과다. 점을 $N$개에서 $M$개로 줄이면 어텐션에 쓰이는 점 쌍 행렬의 크기는 $N\times N$에서 $M\times M$으로 줄어든다.

## 시점별 상보 가중치로 특성을 합치고 입력 좌표에서 잡음을 읽는다

깊이 2의 PVCNN이 국소 특성 $X_c$를 만들고, 잠재점 트랜스포머가 전역 특성 $X_{\mathrm{tr}}$을 만든다. 두 특성은 모두 $M\times D$다. 식 (16)은 각 분기에 MLP와 시그모이드(sigmoid)를 순서대로 적용해 융합할 특성의 차원과 스케일을 맞춘다.

마스크 생성기는 시점 $t$를 사인파 임베딩 $t_{\mathrm{emb}}\in\mathbb R^c$로 바꾼다. 식 (17)은 이 임베딩에 MLP, LeakyReLU, 두 번째 MLP, 시그모이드를 차례로 적용해 CNN 가중치 $M_c$를 만든다. 식 (18)은 트랜스포머 가중치를 $M_{\mathrm{tr}}=1-M_c$로 정한다. 채널별 설정에서는 같은 시점의 모든 잠재점에 동일한 $D$차원 마스크 쌍을 적용하며, 각 채널에서 두 가중치의 합은 1이다.

식 (19)의 인쇄식에는 두 항의 마스크가 모두 $M_c$로 적혀 있다. 그림 2와 §3.4의 설계 설명에 따르면 국소 특성에는 $M_c$를, 전역 특성에는 $M_{\mathrm{tr}}$을 곱한다. 두 결과를 더해 MLP에 통과시키면 융합 특성 $\hat X_F\in\mathbb R^{M\times D}$를 얻는다.

그림 6은 복셀화와 삼선형 보간 사이에 3D CNN을 배치한다. 식 (20)의 보간 질의는 원래 입력 좌표 $X_t$다. 디코더는 $N$개의 입력 좌표를 모두 조회하고, 보간으로 얻은 $N\times D$ 특성에 $D\times3$ 투영 행렬을 곱해 $N\times3$ 잡음을 예측한다. 예측의 각 행은 해당 질의 좌표의 점과 대응한다.

![3D CNN을 거친 복셀 특성을 원래 입력 좌표에서 보간하는 디코더](/assets/img/posts/tiger-time-varying-denoising-model-for-3d-point/figure6.png){: w="700" }
_그림 6. 입력 좌표 $X_t$에서 융합 특성을 보간한다. 오른쪽의 $X_{t-1}$은 디코더의 점별 잡음 예측을 사용해 역전이로 얻는 점군이다._

## ShapeNetv2에서 PVD와 LION을 각각의 점 선택 방식으로 비교한다

논문은 PointFlow 방식으로 전처리한 ShapeNetv2의 비행기·의자·자동차 범주를 사용한다. 형상 하나당 2,048점을 표본으로 뽑고 데이터셋 전체를 기준으로 정규화한다. 학습 데이터는 범주 순서대로 2,832개, 4,612개, 2,458개 형상이고, 평가 데이터는 405개, 662개, 352개다.

평가 지표는 1-최근접 이웃(1-nearest neighbor, 1-NN) 분류 정확도다. 점군 사이의 거리 행렬을 챔퍼 거리(Chamfer Distance, CD) 또는 지구 이동 거리(Earth Mover’s Distance, EMD)로 계산하고, 가장 가까운 이웃을 사용해 생성 표본과 실제 표본을 얼마나 잘 구별할 수 있는지 측정한다. 정확도가 50%에 가까울수록 이 비교에서 두 표본 집합을 구별하기 어렵다. 논문은 이 값을 생성 품질과 다양성을 함께 평가하는 데 사용한다.

LION은 앞쪽 10,000점에서 표본을 뽑고, 다른 비교 방법의 표준 설정은 뒤쪽 5,000점에서 뽑는다. TIGER는 두 방식으로 각각 평가됐다. 아래는 표 1의 주요 비교 행이다. 원문 캡션에 적힌 거리 배율은 CD에 $10^3$, EMD에 $10^2$다. 각 셀은 해당 거리로 계산한 1-NN 정확도(%)를 나타낸다.

| 방법 | 비행기 CD | 비행기 EMD | 의자 CD | 의자 EMD | 자동차 CD | 자동차 EMD |
|---|---:|---:|---:|---:|---:|---:|
| SetVAE | 76.54 | 67.65 | 58.84 | 60.57 | 59.95 | 59.94 |
| DPM | 76.42 | 86.91 | 60.05 | 74.77 | 68.89 | 79.97 |
| PVD | 73.82 | 64.81 | 56.26 | 53.32 | 54.55 | 53.83 |
| TIGER, 표준 설정 | 71.85 | 55.82 | 54.61 | 52.71 | 54.31 | 52.24 |
| LION | 67.41 | 61.23 | 53.70 | 52.34 | 53.41 | 51.14 |
| TIGER, LION 설정 | 67.21 | 56.26 | 54.32 | 51.71 | 54.12 | 50.24 |

TIGER는 표준 설정의 여섯 열 모두에서 PVD보다 50%에 가까웠다. LION과 같은 설정에서는 세 범주의 EMD와 비행기 CD에서 TIGER가 앞섰고, 의자와 자동차의 CD에서는 LION이 앞섰다.

표 2는 NVIDIA V100에서 측정한 실행 시간을 보고한다. 학습 시간은 비행기·의자·자동차 세 범주의 평균이다.

| 방법 | 학습 시간(GPU 시간) | 추론 시간(초) |
|---|---:|---:|
| PVD | 142 | 8.46 |
| LION | 550 | 27.12 |
| TIGER | 164 | 9.73 |

이 비교에서 TIGER는 PVD보다 학습과 추론에 시간이 더 들었고, LION보다 두 시간이 모두 짧았다. 저자들은 두 하위 네트워크에서 특성을 각각 계산하는 비용을 한계로 들고, 더 적은 에폭에서 수렴한 점을 학습 효율의 이점으로 설명한다.

## 고정 균등 가중치에서 채널별 시간 마스크까지

표 3에서 $W_1$은 합성곱 분기의 가중치, $W_2$는 트랜스포머 분기의 가중치다. 두 분기에 가중치를 0.5씩 고정한 구성은 두 단독 모델보다 Mean CD와 Mean EMD가 모두 높았다. 시점별 가중치를 학습한 두 구성은 두 지표에서 모두 개선됐으며, 채널별 마스크의 점수가 가장 낮았다.

| 분기 구성 | $W_1$ | $W_2$ | Mean CD | Mean EMD |
|---|---|---|---:|---:|
| 합성곱 단독 | 1 | 0 | 61.34 | 56.31 |
| 트랜스포머 단독 | 0 | 1 | 62.41 | 55.85 |
| 두 분기, 고정 균등 가중치 | 0.5 | 0.5 | 64.45 | 57.92 |
| 두 분기, 시점별 스칼라 가중치 | $M_c$ | $M_{\mathrm{tr}}$ | 60.79 | 54.12 |
| 두 분기, 시점별 채널 가중치 | $M_c$ | $M_{\mathrm{tr}}$ | 59.43 | 53.51 |

저자들은 채널별 마스크에서 국소 특성 가중치를 전역 특성 가중치로 나눈 비율로 합성곱 분기의 상대적 중요도를 살폈다. 세 범주 모두 잡음 제거가 진행될수록 비율이 전반적으로 상승했다. 비행기와 의자의 곡선은 자동차보다 더 크게 요동쳤고, 저자들은 형상 복잡도의 차이를 가능한 원인으로 제시했다.

![비행기·의자·자동차의 잡음 제거 시점별 합성곱 분기 중요도](/assets/img/posts/tiger-time-varying-denoising-model-for-3d-point/figure9.jpg){: w="800" }
_그림 9. 세 패널의 가로축은 왼쪽 1,000에서 오른쪽 0으로 진행한다. 굵은 곡선은 가우시안 평활화 결과다._

## 위치 인코딩과 위치 인식 자기 어텐션의 조합을 비교한다

표 4의 PE는 위치 인코딩, AP는 자기 어텐션 전략을 비교할 때 사용한 추가 위치 정보를 가리킨다. [Point Transformer](/posts/point-transformer/)와 TIGER에서 두 열이 모두 ‘학습형’으로 표시된 행을 비교하면 TIGER의 두 점수가 더 낮다. 이 비교가 맞추는 조건은 표에 표시된 위치 정보의 유형이다. PCT나 Point Transformer를 TIGER의 PSPE·BλPE 구성과 비교할 때는 백본과 위치 정보 유형이 함께 달라진다.

| 트랜스포머 백본 | PE | AP | Mean CD | Mean EMD |
|---|---|---|---:|---:|
| PCT | 학습형 | 없음 | 65.82 | 60.21 |
| Point Transformer | 학습형 | 학습형 | 66.42 | 62.39 |
| TIGER | 없음 | 없음 | 63.51 | 57.98 |
| TIGER | 학습형 | 학습형 | 62.17 | 56.13 |
| TIGER | PSPE | 없음 | 60.11 | 55.74 |
| TIGER | PSPE | 학습형 | 61.48 | 55.97 |
| TIGER | PSPE | PSPE | 59.02 | 54.49 |
| TIGER | BλPE | 없음 | 61.35 | 54.27 |
| TIGER | BλPE | 학습형 | 61.89 | 56.02 |
| TIGER | BλPE | BλPE | 59.43 | 53.51 |

TIGER 백본에서 PE와 AP에 같은 인코딩을 쓴 행은 해당 PE를 두고 AP를 생략한 행보다 두 점수가 모두 낮았다. 두 열에 PSPE를 쓴 행은 Mean CD가 가장 낮았고, 두 열에 BλPE를 쓴 행은 Mean EMD가 가장 낮았다. PE에 PSPE나 BλPE를 두고 AP에 학습형 위치 정보를 쓴 행에서는 AP를 생략한 대응 구성보다 두 점수가 모두 높았다.

그림 8의 첫 행에서 비행기의 기수를 질의점으로 삼으면, 위치 인식 자기 어텐션(position-aware self-attention)은 표준 자기 어텐션에 비해 오른쪽 날개와 왼쪽 승강타에 더 강한 응답을 보인다. 위치 관계 행렬을 적용했을 때 질의점에서 떨어진 부위의 어텐션 점수가 어떻게 달라지는지 보여 주는 사례다.

![비행기·의자·자동차의 표준 자기 어텐션과 위치 인식 자기 어텐션 비교](/assets/img/posts/tiger-time-varying-denoising-model-for-3d-point/figure8.jpg){: w="700" }
_그림 8. 왼쪽부터 질의점, 표준 자기 어텐션, 위치 인식 자기 어텐션이다._

## ShapeNetv2 55개 범주의 무조건 생성

저자들은 ShapeNetv2의 전체 55개 범주로 단일 TIGER 모델을 학습했다. 그림 10은 무조건 생성(unconditional generation)으로 얻은 여러 범주의 형상을 보여 준다. 이 모델은 생성할 범주를 지정할 수 없어서, 저자들은 범주를 잠재 코드로 인코딩하고 그 코드에 조건을 거는 확산 모델을 후속 방향으로 제안했다. 시점별 융합을 다른 확산 과제에 적용하는 것도 후속 과제로 남겼다.

![ShapeNetv2 전체 범주를 함께 학습한 모델의 무조건 생성 샘플](/assets/img/posts/tiger-time-varying-denoising-model-for-3d-point/figure10.jpg){: w="800" }
_그림 10. 범주 조건 없이 하나의 모델에서 생성한 여러 형태의 점군이다._
