---
title: "Geometric Alignment and Prior Modulation for View-Guided Point Cloud Completion on Unseen Categories"
seo_title: "GAPM 논문 리뷰: 이미지를 참고해 처음 보는 범주의 점군 완성하기"
date: 2026-11-24 17:17:32 +0900
permalink: /posts/geometric-alignment-and-prior-modulation-for-vie/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud-completion, depth-estimation, 3d-vision, unseen-categories]
description: "GAPM은 기준 이미지의 깊이를 3차원으로 역투영하고, 여러 영역이 공유하는 국소 사전형상을 영역마다 변조해 부분 점군을 완성한다. ShapeNet-ViPC에서 EGIInet 대비 평균 챔퍼 거리 차이는 학습 범주보다 미학습 범주에서 컸다."
related: [pcdreamer-point-cloud-completion-through-multi-v, genpc-zero-shot-point-cloud-completion-via-3d-ge, compc-completing-a-3d-point-cloud-with-2d-diffus, comprehensive-review-of-deep-learning-based-3d-p]
paper:
  authors: "Jingqiao Xiu, Yicong Li, Na Zhao, Han Fang, Xiang Wang, Angela Yao"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["National University of Singapore", "Singapore University of Technology and Design", "University of Science and Technology of China"]
---

## 이미지의 외관과 물체의 국소 형상

부분 점군에서 관측되지 않은 공간은 여러 형상으로 설명할 수 있다. PCN은 거친 점군을 생성한 뒤 점을 늘리고, PoinTr는 누락 영역을 나타내는 대리 특징을 생성한다. SeedFormer는 업샘플링 중 국소 패턴을 보존하기 위해 패치 시드(patch seed)를 사용한다. 시점 유도 점군 완성(view-guided point cloud completion, VG-PCC)은 단일 기준 이미지를 함께 받아 부분 점군에 없는 구조 단서를 보충한다. ViPC가 이 과제를 제안한 뒤, XMFnet은 어텐션으로 두 입력의 특징을 융합했고, CSDN은 폴딩 기반 디코딩 중 이미지의 스타일을 부분 점군에 전달했다. EGIInet은 특징 전이 손실로 두 입력의 상호작용을 지도했다.

저자들은 기존 인코더가 2차원 이미지와 3차원 점군의 특징을 직접 맞추는 과정에서 학습 범주에 특유한 외관 패턴에 의존할 수 있다고 본다. 물체 전체를 한꺼번에 복원하는 디코더는 범주별 전역 형상에 의존하기 쉽다는 것이 저자들의 분석이다. GAPM의 기하 정렬 인코더(Geometry Aligned Encoder, GAE)는 이미지에서 얻은 깊이를 역투영해 두 입력을 모두 3차원 점으로 표현한다. 사전형상 변조 디코더(Prior Modulated Decoder, PMD)는 여러 영역이 공유하는 국소 사전형상(local prior)을 영역별로 변조한다. 물체의 전체 윤곽이 달라져도 평면이나 곡면처럼 여러 범주에서 반복되는 구조를 재사용할 수 있는 설계다.

![깊이 역투영, 점군 인코딩, 영역별 사전형상 변조를 연결한 GAPM 구조](/assets/img/posts/geometric-alignment-and-prior-modulation-for-vie/figure2.jpg){: w="800" }
_그림 2. 희소 예측에서 얻은 영역 중심을 밀집 영역에 더해 전체 점군을 조립한다. 예측 점군의 색은 영역을 구분한다._

## 깊이 역투영과 두 번의 교차 어텐션

입력은 부분 점군 $P_X\in\mathbb{R}^{N_D\times3}$과 그에 대응하는 RGB 이미지 $I\in\mathbb{R}^{H\times W\times3}$이다. $H$와 $W$는 이미지의 높이와 너비이며, 정답 점군 $P_Y$도 $N_D$개의 3차원 점으로 이루어진다. GAE는 깊이 추정기에서 깊이 맵 $D\in\mathbb{R}^{H\times W}$와 카메라 내부 파라미터 행렬 $K\in\mathbb{R}^{3\times3}$를 함께 얻는다. 픽셀 $(h,w)$의 3차원 좌표는 식 (1)로 계산한다.

$$
\tilde I[h,w]=D[h,w]\cdot K^{-1}(h,w,1)^\mathsf{T}.
\tag{1}
$$

$K^{-1}$은 픽셀의 동차 좌표를 카메라 좌표계의 방향으로 바꾼다. 여기에 깊이 $D[h,w]$를 곱하면 해당 픽셀의 3차원 점을 얻는다. 구현할 때는 픽셀 벡터의 좌표 순서를 $K$의 좌표 규약에 맞춰야 한다. 역투영 결과에서 물체의 전경을 분리하고 평균이 0, 스케일이 1이 되도록 정규화해 이미지 유래 점군 $P_I$를 만든다.

Point-BERT 방식의 토크나이저는 두 점군 각각에 최원점 샘플링(farthest point sampling, FPS)을 적용해 중심점을 고르고, 각 중심의 $k$개 최근접 이웃으로 패치를 구성한다. PointNet이 패치를 $C$차원 토큰으로 변환하면, 중심점 좌표를 선형 투영한 위치 임베딩을 더한다. 부분 점군의 $N_X$개 토큰과 이미지 유래 점군의 $N_I$개 토큰은 가중치를 공유하는 3차원 백본을 각각 통과해 특징 $F_X$와 $F_I$가 된다.

융합은 이미지 유래 토큰이 부분 점군의 특징을 읽는 단계에서 시작한다. $\operatorname{Attention}$의 인자 순서는 질의(query), 키(key), 값(value)이다.

$$
F_U=\operatorname{Attention}(F_I,F_X,F_X).
\tag{2}
$$

$$
F_M=\mathrm{MLP\text{-}Mixer}(F_U).
\tag{3}
$$

$$
F=\operatorname{Attention}(F_X,F_M,F_M).
\tag{4}
$$

식 (2)의 출력은 질의 $F_I$의 토큰 축을 따라 $N_I\times C$가 된다. MLP-Mixer는 이 특징을 토큰 축과 채널 축에서 섞으며 같은 형태를 유지한다. 식 (4)에서는 부분 점군 토큰이 이 결과를 다시 읽으므로, 디코더로 넘어가는 $F$는 부분 점군의 토큰 축을 따르는 $N_X\times C$ 배열이다.

## 영역 질의에서 희소 점군으로

PMD는 $N$개의 영역 질의 $Q\in\mathbb{R}^{N\times C}$를 무작위로 초기화한다. 각 반복에서 영역 질의와 인코더 특징을 각각 $W_Q,W_K\in\mathbb{R}^{C\times C}$로 투영한 뒤, 식 (5)에서 $N_X$개 토큰과 $N$개 영역의 모든 쌍에 대한 점수를 구한다.

$$
S=\frac{FW_K(QW_Q)^\mathsf{T}}{\sqrt C},
\qquad
S\in\mathbb{R}^{N_X\times N}.
\tag{5}
$$

$S$의 한 행에는 토큰 하나와 모든 영역 질의 사이의 점수가 들어 있다. 각 행을 영역 축에서 소프트맥스(softmax)로 정규화해 할당 가중치 $A$를 얻는다. 한 토큰에 대한 영역별 가중치의 합은 1이므로 영역 질의들은 그 토큰을 두고 경쟁한다. 이어서 각 영역은 자신에게 할당된 가중치로 값 투영 $FW_V$의 토큰 특징을 가중평균한다. 이때 $W_V\in\mathbb{R}^{C\times C}$이며, 영역마다 하나씩 계산한 평균을 모아 업데이트 $U\in\mathbb{R}^{N\times C}$를 구성한다.

$$
Q\leftarrow Q'+\operatorname{MLP}(Q'),
\qquad
Q'=\operatorname{GRU}(Q,U).
\tag{8}
$$

게이트 순환 유닛(gated recurrent unit, GRU)과 잔차 MLP를 거치는 갱신을 세 번 반복한다. 그 뒤 각 영역 특징 $Q^n\in\mathbb{R}^{C}$에서 $3N_S$개의 값을 예측해 $N_S$개의 3차원 점으로 배열한다.

$$
P_S=\bigcup_{n=1}^{N}R_S^n,
\qquad
R_S^n=\operatorname{Reshape}\bigl(\operatorname{MLP}(Q^n)\bigr).
\tag{9}
$$

$R_S^n\in\mathbb{R}^{N_S\times3}$는 $n$번째 영역의 희소 예측이다. 영역별 점을 모두 모은 $P_S$는 전체 형상을 근사하는 중간 출력으로, 정답 점군과 직접 비교해 학습한다.

## 격자를 접어 국소 형상을 만들고 영역 중심에 놓기

모든 영역은 $M$개의 사전형상을 공유한다. $m$번째 사전형상은 파라미터 $\theta^m$을 갖는 폴딩(folding) MLP가 2차원 격자 $G\in\mathbb{R}^{N_G\times2}$를 3차원으로 변형한 결과다. 격자의 점 수는 유지되므로 $P_G^m\in\mathbb{R}^{N_G\times3}$이다.

$$
P_G^m=\operatorname{MLP}(G;\theta^m).
\tag{10}
$$

같은 사전형상도 영역마다 다르게 변조된다. 식 (11)의 두 MLP는 $Q^n$을 받아 채널별 크기 계수 $\alpha^n$과 이동 계수 $\beta^n$을 예측한다.

$$
\alpha^n=\operatorname{MLP}_{\alpha}(Q^n),
\qquad
\beta^n=\operatorname{MLP}_{\beta}(Q^n).
\tag{11}
$$

식 (12)는 변조를 단일 층으로 단순화한 경우다. 사전형상마다 채널 평균 $\mu$와 표준편차 $\sigma$로 정규화한 뒤, 해당 영역의 $\alpha^n$으로 채널별 크기를 조절하고 $\beta^n$으로 이동한다. 변조된 $M$개 사전형상의 점을 모으면 $R_D^n\in\mathbb{R}^{MN_G\times3}$이 된다.

$$
R_D^n=
\left\{
\alpha^n\frac{P_G^m-\mu(P_G^m)}{\sigma(P_G^m)}+\beta^n
\right\}_{m=1}^{M}.
\tag{12}
$$

![영역 특징에서 구한 두 계수를 정규화된 특징에 적용하는 변조 층](/assets/img/posts/geometric-alignment-and-prior-modulation-for-vie/figure4.png){: w="500" }
_그림 4. 변조 층은 선형 변환과 정규화를 거친 특징에 영역별 크기 계수를 곱하고 이동 계수를 더한다._

같은 영역에서 예측한 희소 점의 평균 좌표를 밀집 영역의 모든 점에 더한 뒤, 영역별 결과를 모아 최종 밀집 점군을 만든다.

$$
P_D=\bigcup_{n=1}^{N}\left\{R_D^n+\operatorname{Mean}(R_S^n)\right\}.
\tag{13}
$$

식 (13)에서 같은 영역의 두 점을 빼면 공통으로 더한 중심 좌표가 소거된다. 사전형상 변조가 영역 내부의 상대적인 점 배치를 만들고, 희소 예측에서 얻은 중심 좌표가 그 배치를 물체 좌표계에 놓는다. 식 (9)와 (13)에서 영역별 점 배열을 이어 붙이면 희소 출력은 $NN_S$점, 밀집 출력은 $N_D=NMN_G$점이다.

## 희소·밀집 예측의 공동 학습과 2,048점 평가

전체 모델은 희소 점군 $P_S$와 밀집 점군 $P_D$를 각각 정답 $P_Y$와 비교하며 종단 간 학습한다. 논문이 학습에 사용하는 $L_1$ 챔퍼 거리(Chamfer distance, CD)는 두 점군 사이의 최근접점 거리를 각 방향에서 평균해 더한다.

$$
\mathcal{L}_{dis}=\operatorname{CD}(P_S,P_Y)+\operatorname{CD}(P_D,P_Y).
\tag{14}
$$

$$
\operatorname{CD}(X,Y)
=
\frac{1}{|X|}\sum_{x\in X}\min_{y\in Y}\lVert x-y\rVert
+
\frac{1}{|Y|}\sum_{y\in Y}\min_{x\in X}\lVert y-x\rVert.
$$

$X$가 예측이고 $Y$가 정답이면 첫 항은 예측점이 정답 형상에서 얼마나 벗어나는지 측정하고, 둘째 항은 정답에서 예측이 덮지 못한 부분을 반영한다. 각 방향을 출발 점군의 크기로 나누므로 점 수가 다른 희소·밀집 예측에도 같은 계산을 적용할 수 있다. 확장 페널티(expansion penalty, EP)는 각 희소·밀집 영역 내부의 점들이 조밀하게 모이도록 제약한다.

$$
\mathcal{L}_{reg}=\sum_{n=1}^{N}\operatorname{EP}(R_S^n)
+\sum_{n=1}^{N}\operatorname{EP}(R_D^n).
\tag{15}
$$

$$
\mathcal{L}=\mathcal{L}_{dis}+\lambda\mathcal{L}_{reg}.
\tag{16}
$$

ShapeNet-ViPC 설정에서 입력 이미지는 $224\times224$이고 두 입력의 토큰 수는 $N_X=N_I=256$이다. 공유 백본은 트랜스포머 층 4개로 구성된다. 영역 8개에서 각각 희소 점 32개를 생성하므로 중간 출력은 256점이다. 영역마다 32점짜리 사전형상 8개를 사용하므로 밀집 출력은 $8\times8\times32=2{,}048$점이다. 식 (16)의 영역 규제항 가중치는 $\lambda=0.1$이다. 평가에서는 밀집 출력에 관측 부분 점군을 이어 붙인 뒤 2,048점으로 다운샘플링한다.

## 미학습 범주에서 커진 EGIInet 대비 CD 차이

ShapeNet-ViPC는 ShapeNet 메시 표면을 균일하게 샘플링해 정답 점군을 만든다. 물체마다 24개 시점에서 렌더링한 이미지와 이에 대응하는 부분 점군이 있고, 부분 점군에는 가림이 반영된다. 부분 점군과 정답 점군에는 각각 2,048점이 들어 있다. 점군은 반지름 1인 구 안에 정규화한 뒤 무작위로 고른 기준 이미지 시점에 맞춰 회전한다. 학습 범주(seen) 8개에서는 물체의 80%를 학습에, 나머지 20%를 평가에 사용한다. Bench, Monitor, Speaker, Cellphone 네 범주는 미학습 범주(unseen) 평가에 사용한다.

평가 지표는 $L_2$ CD와 F-Score다. 거리 임계값 0.001에서 정밀도는 예측점 중 정답 점군에 충분히 가까운 비율을, 재현율은 정답점 중 예측 점군에 충분히 가까운 비율을 나타낸다. 아래는 원문 표 1과 표 2의 평균이며, CD는 점당 평균을 $10^{-3}$ 단위로 표시한다.

| 모델 | 학습 범주 CD ↓ | 학습 범주 F-Score ↑ | 미학습 범주 CD ↓ | 미학습 범주 F-Score ↑ |
|---|---:|---:|---:|---:|
| ViPC | 3.308 | 0.591 | 4.601 | 0.498 |
| CSDN | 2.570 | 0.695 | 3.656 | 0.631 |
| XMFnet | 1.443 | 0.796 | 2.671 | 0.710 |
| EGIInet | 1.211 | 0.836 | 2.354 | 0.750 |
| GAPM | 1.107 | 0.860 | 1.684 | 0.802 |

GAPM의 평균 CD는 표의 단위로 EGIInet보다 학습 범주에서 0.104, 미학습 범주에서 0.670 낮다. GAPM에서도 미학습 범주로 평가 대상을 바꾸면 평균 CD는 높아지고 F-Score는 낮아진다. 학습 범주인 Watercraft에서 EGIInet의 F-Score는 0.927로 GAPM의 0.923보다 높다.

저자들은 원문 그림 5에서 의자·소파·탁자의 가는 다리를 이미지가 보충한 세부 구조로 짚는다. 원문 그림 6에서는 미학습 범주인 벤치·모니터·스피커의 표면에 GAPM의 점이 EGIInet보다 고르게 분포하는 모습을, 범주를 넘어 비슷한 국소 구조를 복원한 사례로 제시한다.

## RGB 토큰과 원시 격자로 대체한 실험

표 3에서 미학습 범주 CD가 가장 높아진 두 설정은 RGB 패치 임베딩을 사용한 경우와 학습된 사전형상 대신 2차원 격자를 변조한 경우다. 각각 인코더가 받는 이미지 표현과 디코더가 변조하는 국소 구조를 바꾼 실험이다.

| 변경 | 학습 범주 CD ↓ | 학습 범주 F-Score ↑ | 미학습 범주 CD ↓ | 미학습 범주 F-Score ↑ |
|---|---:|---:|---:|---:|
| 깊이 역투영을 RGB 패치 임베딩으로 대체 | 1.166 | 0.845 | 1.932 | 0.784 |
| MLP-Mixer를 포함한 융합 블록을 교차 어텐션으로 대체 | 1.130 | 0.853 | 1.791 | 0.795 |
| 반복 그룹화를 MLP 기반 가중 집계로 대체 | 1.121 | 0.857 | 1.747 | 0.798 |
| 학습된 사전형상 대신 격자를 직접 변조 | 1.151 | 0.849 | 1.889 | 0.788 |
| 중간 희소 예측 제거 | 1.143 | 0.850 | 1.821 | 0.793 |
| 전체 GAPM | 1.107 | 0.860 | 1.684 | 0.802 |

중간 희소 예측 제거 실험에서는 희소 출력과 관련 손실, 희소 점의 평균으로 밀집 영역을 배치하는 연산을 함께 뺐다. 표의 차이는 세 요소가 함께 빠진 설정에서 관측한 결과다.

저자들은 학습된 폴딩 MLP에 더 촘촘한 격자를 입력해 국소 사전형상을 시각화했다.

![학습된 국소 사전형상의 곡면과 평면 예시](/assets/img/posts/geometric-alignment-and-prior-modulation-for-vie/figure7.png){: w="700" }
_그림 7. 위쪽 사전형상은 곡률이 다양한 표면을 이루고, 아래쪽은 서로 다른 윤곽의 조밀한 평면을 이룬다._

표 5에서 비교한 4개, 8개, 16개 설정 중 8개가 학습·미학습 범주 모두에서 가장 낮은 CD와 가장 높은 F-Score를 기록했다.

| 사전형상 수 | 학습 범주 CD ↓ | 학습 범주 F-Score ↑ | 미학습 범주 CD ↓ | 미학습 범주 F-Score ↑ |
|---|---:|---:|---:|---:|
| 4 | 1.116 | 0.858 | 1.725 | 0.799 |
| 8 | 1.107 | 0.860 | 1.684 | 0.802 |
| 16 | 1.128 | 0.855 | 1.762 | 0.797 |

영역 수와 전체 밀집 점 수가 고정되어 있으면 $N_D=NMN_G$에 따라 사전형상 수 $M$을 늘릴수록 사전형상당 점 수 $N_G$는 줄어든다. 저자들은 16개 설정에서 성능이 낮아진 이유로, 각 사전형상에 배정된 점이 줄면서 사전형상 하나가 받는 지도 신호도 약해질 수 있다고 해석한다.

## 깊이 추정기 교체와 ScanNet 기반 형상에서의 평가

학습된 GAPM에 Depth Pro가 만든 깊이와 카메라 파라미터를 넣자 추가 미세조정 없이 두 범주 분할의 CD가 UniDepth 설정보다 낮아졌다. LeReS 설정에서는 두 분할의 CD가 높아졌다. 저자들은 역투영 후 정규화가 추정기 사이의 스케일 차이를 줄인다고 설명한다.

| 깊이 추정기 (표 6) | 학습 범주 CD ↓ | 학습 범주 F-Score ↑ | 미학습 범주 CD ↓ | 미학습 범주 F-Score ↑ |
|---|---:|---:|---:|---:|
| UniDepth | 1.107 | 0.860 | 1.684 | 0.802 |
| Depth Pro | 1.095 | 0.862 | 1.643 | 0.806 |
| LeReS | 1.133 | 0.852 | 1.813 | 0.791 |

ScanNet-ViPC는 실제 ScanNet 스캔을 바탕으로 사람이 제작한 SCoDA 물체 메시 800개로 구성된다. 메시마다 Blender로 RGB 기준 이미지 24장을 렌더링하고 표면에서 정답 점 2,048개를 균일하게 샘플링한 뒤 부분 입력과 짝지었다. 학습 범주는 bed, car, chair, sofa이고 미학습 범주는 desk와 lamp다. 논문은 이 벤치마크의 범주 내 분할 비율을 80/20으로 보고한다.

| 모델 (표 4) | 학습 범주 CD ↓ | 학습 범주 F-Score ↑ | 미학습 범주 CD ↓ | 미학습 범주 F-Score ↑ |
|---|---:|---:|---:|---:|
| EGIInet | 3.188 | 0.662 | 11.553 | 0.387 |
| GAPM | 2.923 | 0.701 | 8.162 | 0.410 |

GAPM은 EGIInet보다 두 분할의 CD가 낮고 F-Score가 높다. 스캔 기반 메시를 렌더링한 기준 이미지로 평가한 이 설정에서도 GAPM의 F-Score는 학습 범주 0.701에서 미학습 범주 0.410으로 낮아진다.
