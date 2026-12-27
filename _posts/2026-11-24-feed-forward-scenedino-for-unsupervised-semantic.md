---
title: "Feed-Forward SceneDINO for Unsupervised Semantic Scene Completion"
seo_title: "SceneDINO 논문 리뷰: 사진 한 장으로 하는 비지도 3D 장면 완성"
date: 2026-11-24 15:21:07 +0900
permalink: /posts/feed-forward-scenedino-for-unsupervised-semantic/
categories:
  - AI
  - Paper Review
tags: [paper-review, semantic-scene-completion, self-supervised-learning, feature-field, volume-rendering, feature-distillation]
description: "여러 시점의 영상과 DINO 특징으로 3D 특징장을 학습하고, 한 장의 RGB 영상에서 장면의 점유와 의미 범주를 추정하는 SceneDINO를 살펴본다."
related: [Emerging Properties in Self-Supervised Vision Transformers, dinov2-learning-robust-visual-features-without-s, semi-supervised-3d-semantic-scene-completion-wit, nerf-representing-scenes-as-neural-radiance-fiel, vishall3d-monocular-semantic-scene-completion-fr]
paper:
  authors: "Aleksandar Jevtić, Christoph Reich, Felix Wimbauer, Oliver Hahn, Christian Rupprecht, Stefan Roth, Daniel Cremers"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["Technical University of Munich", "TU Darmstadt", "University of Oxford", "Munich Center for Machine Learning", "ELIZA", "hessian.AI"]
  notable_authors: ["Daniel Cremers"]
  url: "https://visinf.github.io/scenedino"
---

## BTS의 밀도장에 DINO 특징을 더한다

의미론적 장면 완성(semantic scene completion, SSC)은 한 장의 이미지에서 가려진 영역까지 포함해 3D 공간의 점유 여부와 의미 범주를 함께 추정한다. 단안 영상에는 가려진 영역의 직접 관측이 없고, 영상에서 반복되는 시각적 패턴이 사람이 정한 클래스와 일대일로 대응한다는 보장도 없다. 기존 단안 SSC인 S4C는 지도학습한 2D 모델의 예측을 여러 학습 시점에서 얻어 3D로 옮긴다. SceneDINO는 다중 시점 자기지도 학습(self-supervised learning, SSL)으로 단안 밀도장을 구축한 Behind the Scenes(BTS)의 구조에 DINO 특징을 결합한다. 이렇게 얻은 3D 특징을 증류하고 군집화해 의미 예측에 사용한다. 특징장과 군집을 학습하는 데 의미나 기하 정답 레이블은 쓰지 않는다.

입력 영상은 $I_0\in[0,1]^{3\times H\times W}$이며, $H$와 $W$는 영상의 높이와 너비다. 카메라 자세 $T_0\in\mathbb R^{4\times4}$와 투영 행렬 $K_0\in\mathbb R^{3\times4}$는 세계 좌표의 점 $\mathbf x\in\mathbb R^3$을 입력 영상에 투영하는 데 쓰인다. 2D 인코더·디코더 $\xi$는 픽셀당 $D_E$차원 임베딩을 담은 $E\in\mathbb R^{D_E\times H\times W}$를 계산한다. 입력 카메라의 시야 절두체 안에 있는 점 $\mathbf x$를 $\mathbf u=\pi_0(\mathbf x)$로 투영한 뒤, $E$에서 이중선형 보간(bilinear interpolation)으로 국소 임베딩 $\mathbf e_{\mathbf u}$를 읽는다. 두 층의 다층 퍼셉트론(multilayer perceptron, MLP) $\phi$는 이 임베딩과 픽셀 위치 $\mathbf u$, 입력 카메라에서 점까지의 거리 $d_{\mathbf x}$를 이용해 체적 밀도 $\sigma_{\mathbf x}$와 $D$차원 특징 $\mathbf f_{\mathbf x}$를 예측한다.

$$
(\sigma_{\mathbf x},\mathbf f_{\mathbf x})
=\phi\!\left(\mathbf e_{\mathbf u},\gamma(\mathbf u,d_{\mathbf x})\right).
\tag{1}
$$

$\gamma$는 픽셀 위치와 거리의 위치 인코딩(positional encoding)이다. 같은 입력 광선에 놓인 점들은 투영 위치와 국소 임베딩을 공유한다. 거리 인코딩이 달라지므로 디코더는 같은 광선의 앞뒤에 서로 다른 밀도와 특징을 줄 수 있다. 추론에서는 영상 한 장의 임베딩 $E$를 한 번 계산하고, 입력 카메라의 시야 절두체 안에서 질의할 3D 위치마다 식 (1)을 평가한다. 이 연속 좌표 질의가 특징장(feature field)의 기본 연산이다.

![단안 영상에서 3D 밀도와 특징을 질의하고 학습용 뷰로 렌더링하는 SceneDINO 구조](/assets/img/posts/feed-forward-scenedino-for-unsupervised-semantic/figure2.jpg){: w="800" }
_그림 2. 입력 영상의 임베딩에서 3D 특징장을 만들고, 타깃 시점의 광선을 따라 깊이와 특징을 렌더링한다. RGB 재구성에 필요한 색은 소스 영상에서 가져온다._

## 광선의 밀도 가중치로 깊이와 특징을 렌더링한다

렌더링할 시점의 픽셀 $\mathbf u_r$을 지나는 광선 위에 점 $\mathbf x_i$를 카메라에 가까운 순으로 $L$개 샘플링한다. $\delta_i$는 $\mathbf x_i$와 $\mathbf x_{i+1}$ 사이의 거리다. 밀도와 구간 길이의 곱 $\sigma_{\mathbf x_i}\delta_i$로 해당 구간에 도달한 광선이 그 구간에서 종료될 확률 $\alpha_i$를 계산한다. 샘플 $\mathbf x_i$에 도달할 확률 $V_i$는 앞선 구간들을 통과할 확률의 곱이다.

$$
V_i=\prod_{j=1}^{i-1}(1-\alpha_j),
\qquad
\alpha_i=1-\exp(-\sigma_{\mathbf x_i}\delta_i).
\tag{2}
$$

곱 $V_i\alpha_i$는 광선이 그 구간에 도달해 종료될 확률이다. 이 가중치로 $D$차원 특징을 합하면 렌더링된 특징 $\tilde{\mathbf f}_{\mathbf u_r}$을 얻고, 렌더링 시점의 카메라에서 각 샘플까지의 거리 $d_{\mathbf x_i}$를 가중합하면 렌더링된 깊이 $\tilde d_{\mathbf u_r}$을 얻는다.

$$
\tilde{\mathbf f}_{\mathbf u_r}
=\sum_{i=1}^L V_i\alpha_i\mathbf f_{\mathbf x_i},
\qquad
\tilde d_{\mathbf u_r}
=\sum_{i=1}^L V_i\alpha_i d_{\mathbf x_i}.
\tag{3}
$$

식 (2)에서 $V_{i+1}=V_i(1-\alpha_i)$이므로 $V_i\alpha_i=V_i-V_{i+1}$이다. 이를 모든 구간에 대해 더하면 중간 항이 상쇄되어 가중치의 합은 $1-V_{L+1}$이 된다. $V_{L+1}$은 모든 샘플 구간을 통과할 확률이며, 식 (3)은 이 가중치를 그대로 사용한다. 앞쪽 밀도가 높아지면 해당 구간의 가중치가 커지고 뒤쪽으로 전달되는 확률은 작아진다. 따라서 하나의 밀도 예측이 깊이와 특징의 렌더링을 함께 바꾼다.

## RGB 패치와 ViT 특징으로 같은 밀도장을 학습한다

학습에서는 카메라 정보가 있는 여러 시점의 영상을 소스와 타깃 집합으로 무작위 분할한다. SceneDINO는 입력 영상 한 장에서 특징장을 만들고 타깃 시점으로 광선을 쏜다. RGB를 복원할 때는 광선 위 각 3D 샘플을 소스 시점 $s$에 투영해 색을 읽고, 밀도가 정한 가중치로 누적해 $\hat I_{t,s}$를 얻는다. 미분 가능한 렌더링으로 영상 재구성 오차를 밀도 예측까지 전달한다. 타깃 영상 $I_t$와의 광도 손실(photometric loss)은 절대 오차 $L_1$과 구조적 유사도(structural similarity, SSIM) 손실의 가중합이다. 실제 학습에서는 무작위로 뽑은 패치마다 이 가중합이 가장 낮은 소스를 사용한다.

$$
L_p=\min_{I_s\in\mathcal V_{\mathrm{source}}}
\left(
\lambda_1 L_1(I_t,\hat I_{t,s})
+\lambda_{\mathrm{SSIM}}L_{\mathrm{SSIM}}(I_t,\hat I_{t,s})
\right).
\tag{4}
$$

특징 재구성에는 자기지도 비전 트랜스포머(vision transformer, ViT)가 타깃 영상에서 얻은 특징 $F_t\in\mathbb R^{D\times(H/p)\times(W/p)}$을 사용한다. $p$는 ViT의 패치 크기다. 영상 해상도에서 렌더링한 특징 $\hat F_t\in\mathbb R^{D\times H\times W}$에 다운샘플러 $\psi$를 적용해 타깃의 패치 격자와 공간 해상도를 맞춘다. 같은 영상 내용도 ViT 입력에서 위치가 달라지면 위치 인코딩의 영향으로 특징이 달라질 수 있다. 이를 보정하기 위해 패치 격자에 고정된 공통 성분 $\bar F$를 학습한다. 특징 손실은 다운샘플링한 렌더링에 이 성분을 더하고 타깃 특징과의 코사인 유사도(cosine similarity)를 계산한다.

$$
L_f = 1-\operatorname{cos\text{-}sim}\!\left(F_t,\psi(\hat F_t)+\bar F\right).
\tag{6}
$$

깊이와 특징의 평활화 손실은 같은 영상 경계를 기준으로 작동한다. $\tilde d_t^*$는 평균 정규화한 역깊이이며, $\nabla_x,\nabla_y$는 영상의 가로·세로 방향 공간 미분이다.

$$
L_s=
|\nabla_x\tilde d_t^*|e^{-|\nabla_x I_t|}
+|\nabla_y\tilde d_t^*|e^{-|\nabla_y I_t|}.
\tag{5}
$$

$$
L_{fs}=
|\nabla_x\hat F_t|e^{-|\nabla_x I_t|}
+|\nabla_y\hat F_t|e^{-|\nabla_y I_t|}.
\tag{7}
$$

영상 변화가 작은 곳에서는 깊이와 특징의 공간 변화에 큰 벌점을 주고, 영상 경계에서는 같은 크기의 변화에 더 작은 벌점을 준다. 특징장 학습은 광도 손실 $L_p$, 깊이 평활화 $L_s$, 특징 재구성 $L_f$, 특징 평활화 $L_{fs}$를 가중합하고 픽셀·특징·시점에 걸쳐 평균한다.

기본 KITTI-360 설정은 데이터셋의 카메라 자세와 여덟 시점을 사용한다. DINO-B/8을 인코더 백본과 타깃 특징 추출에 쓰며, 체적 렌더링 비용을 줄이기 위해 $\phi$의 특징 출력은 64차원으로 두고 별도 MLP로 타깃 차원 $D=768$에 맞춘다. 영상마다 ViT 패치에 맞춰 $8\times8$ 패치 32개를 뽑고, 광선마다 3–80 m 범위에서 역깊이 좌표를 기준으로 샘플 32개를 균등 배치한다. 식 (2)의 $\delta_i$에는 그렇게 배치한 샘플 간의 실제 광선 구간 거리가 들어간다. 특징장은 배치 크기 4, Adam 기본 학습률 $10^{-4}$로 10만 스텝 학습했으며, V100 GPU 한 장에서 약 이틀이 걸렸다.

## 3D 표면 주변의 특징 쌍을 증류한다

SceneDINO는 2D 비지도 분할 방법인 STEGO의 특징 대응 증류를 3D 점 쌍에 적용한다. 점별 분할 헤드 $h$는 특징장의 $D$차원 벡터 $\mathbf f_{\mathbf x}$를 $K$차원 벡터 $\mathbf z_{\mathbf x}=h(\mathbf f_{\mathbf x})$로 옮긴다. $K$는 원래의 특징 차원 $D$보다 훨씬 작은 증류 표현의 차원이고, $C$는 군집화에서 사용하는 의사 클래스(pseudo class) 수다. 점 배치 $X=(\mathbf x_1,\ldots,\mathbf x_N)$와 $Y=(\mathbf y_1,\ldots,\mathbf y_N)$에 대해 원래 특징의 코사인 유사도를 $S_{i,j}$, 증류 특징의 코사인 유사도를 $S^h_{i,j}$라 두면 두 값의 범위는 각각 $[-1,1]$이다. 식 (8)은 각 배치에서 점 하나씩을 고르는 모든 $N^2$개 조합을 사용한다.

$$
L_{\mathrm{corr}}(\mathbf f_X,\mathbf f_Y,b)
=-\sum_{i=1}^N\sum_{j=1}^N
(S_{i,j}-b)\max(S^h_{i,j},0).
\tag{8}
$$

$S_{i,j}>b$인 쌍은 증류 후 유사도 $S^h_{i,j}$가 양수인 구간에서 1에 가까워질수록 손실이 작아진다. $S_{i,j}<b$인 쌍에는 양의 $S^h_{i,j}$만큼 벌점이 붙고, 0 이하에서는 해당 항이 0이다. $S_{i,j}=b$인 쌍의 기여도 0이다. 원문의 식 (9)는 이 손실을 같은 배치 내부의 점 쌍, 특징 공간의 근접 배치와 이루는 점 쌍, 무작위 배치와 이루는 점 쌍에 각각 적용한다. 세 관계에 임계값과 가중치를 따로 두고 각 손실을 합한다. 무작위 배치와 비교하는 항의 임계값은 $b_{\mathrm{rand}}$다.

![특징장에서 얻은 3D 특징 배치와 버퍼의 배치로 분할 헤드를 학습하는 구조](/assets/img/posts/feed-forward-scenedino-for-unsupervised-semantic/figure3.png){: w="700" }
_그림 3. 현재 장면과 버퍼에서 가져온 3D 특징 배치로 분할 헤드의 증류 손실을 계산한다._

특징 배치는 관측 가능한 3D 표면에서 시작한다. 표면점을 카메라 깊이순으로 정렬하고 같은 크기의 묶음으로 나눈 뒤, 묶음마다 중심점 하나를 균등하게 뽑는다. 이렇게 하면 중심점을 여러 깊이 구간에서 확보할 수 있다. 각 중심점의 반경 0.5 m 안에서 후보를 뽑고, 특징장이 예측한 밀도가 $\sigma>0.5$인 점만 채택한다. 중심점마다 유효한 점이 $N$개 모이면 그 특징을 $D\times N$ 배치로 구성한다. 구현에서는 중심점 5개를 뽑고 중심점마다 특징 576개를 사용한다.

![중심점 주위에서 후보를 뽑고 특징장 밀도가 충분한 점을 채택하는 과정](/assets/img/posts/feed-forward-scenedino-for-unsupervised-semantic/figure4.png){: w="500" }
_그림 4. 중심점의 반경 안에서 뽑은 후보 중 밀도 조건을 만족한 점이 특징 배치에 들어간다._

버퍼는 이전에 얻은 특징 배치를 최대 256개 보관한다. 근접 배치를 찾을 때는 배치 평균 특징을 사용하며, 보고된 설정에서 최근접 후보 수 $k$는 4다.

```text
현재 장면의 각 특징 배치에 대해
    배치 평균 특징으로 버퍼에서 최근접 후보 k개를 찾는다.
    후보 중 하나를 무작위로 고르고 버퍼 전체에서도 임의 배치를 하나 뽑는다.
    현재 배치 내부의 점 쌍과 두 비교 배치에서 얻은 점 쌍의 손실을 계산한다.
현재 특징 배치들을 버퍼에 넣고 용량을 넘긴 만큼 오래된 배치를 제거한다.
```

증류 중에는 코사인 유사도 기반 미니배치 $k$-평균(k-means)으로 군집 중심 $\theta\in\mathbb R^{K\times C}$를 갱신한다. 추론에서는 질의점의 증류 특징과 중심 $C$개 사이의 코사인 유사도를 각각 계산하고, 군집 축에 소프트맥스(softmax)를 적용해 의사 클래스 점수 $\mathbf p_{\mathbf x}$를 얻는다.

## SSC의 기하 재현율과 클래스별 IoU

SSCBench-KITTI-360 테스트에서는 평가할 때 헝가리안 매칭(Hungarian matching)으로 의사 클래스와 정답 클래스의 대응을 정한다. 2D 평가에는 Cityscapes의 19개 범주를 사용하고, 3D SSC 평가에는 범주를 합쳐 SSCBench의 15개 클래스 기준을 적용한다. 논문의 비지도 기준선 S4C + STEGO는 STEGO의 2D 의사 레이블로 S4C를 학습한다. 2D 지도학습을 사용하는 S4C도 비교에 포함한다.

| 학습 방식과 모델 | 평가 범위 | 의미 mIoU (%) | 기하 IoU (%) | 정밀도 (%) | 재현율 (%) |
|---|---:|---:|---:|---:|---:|
| 비지도 S4C + STEGO | 12.8 m | 10.53 | 49.32 | 54.04 | 84.95 |
| 비지도 SceneDINO | 12.8 m | 10.76 | 49.54 | 53.27 | 87.61 |
| 2D 지도 S4C | 12.8 m | 16.94 | 54.64 | 59.75 | 86.47 |
| 비지도 S4C + STEGO | 25.6 m | 9.26 | 41.08 | 46.23 | 78.69 |
| 비지도 SceneDINO | 25.6 m | 10.01 | 42.27 | 46.10 | 83.59 |
| 2D 지도 S4C | 25.6 m | 13.94 | 45.57 | 50.34 | 82.79 |
| 비지도 S4C + STEGO | 51.2 m | 6.60 | 36.39 | 41.91 | 73.43 |
| 비지도 SceneDINO | 51.2 m | 8.00 | 37.60 | 41.59 | 79.67 |
| 2D 지도 S4C | 51.2 m | 10.19 | 39.35 | 43.59 | 80.16 |

원문 표 1에서 SceneDINO의 의미 mIoU는 비지도 기준선 S4C + STEGO보다 세 범위 모두 높았고, 차이는 51.2 m에서 1.40%p로 가장 컸다. 기하 평가에서는 같은 기준선보다 세 범위 모두 재현율이 높고 정밀도가 낮았다. 51.2 m에서 식생 IoU는 S4C + STEGO의 11.30%에서 SceneDINO의 19.85%로 올랐고, 건물은 17.81%에서 14.32%로 내렸다. SceneDINO의 자전거·보행자·교통표지 IoU는 세 범위 모두 0.00%로 보고됐다.

![KITTI-360 입력 영상과 SceneDINO의 특징장 및 SSC 예측, 기준선과 정답 비교](/assets/img/posts/feed-forward-scenedino-for-unsupervised-semantic/figure5.jpg){: w="800" }
_그림 5. 증류 전 특징장의 첫 세 주성분과 증류 후 SSC 예측을 함께 보여 준다. SSC 시각화에는 표면 복셀을 표시한다._

## 렌더링한 2D 분할과 시점 간 특징 일관성

SceneDINO와 S4C + STEGO의 2D 분할은 3D 의미 예측을 영상 평면에 렌더링해서 얻는다. 모든 모델의 2D 예측에 조밀 조건부 무작위장(dense conditional random field)을 적용한 뒤 전체 픽셀 정확도(Acc)와 의미 mIoU를 계산한다. 원문 표 2와 표 3은 각각 SSCBench-KITTI-360 테스트와 외부 주행 데이터의 검증 분할을 평가한다. 아래 수치는 모두 19개 클래스 기준의 백분율이다.

| 모델과 특징 | KITTI-360 Acc | KITTI-360 mIoU | Cityscapes Acc | Cityscapes mIoU | BDD100K Acc | BDD100K mIoU |
|---|---:|---:|---:|---:|---:|---:|
| U2Seg | 72.89 | 23.43 | 75.57 | 18.62 | 69.00 | 17.99 |
| STEGO · DINO | 73.32 | 23.57 | 71.21 | 19.42 | 75.02 | 21.41 |
| STEGO · DINOv2 | 64.54 | 24.82 | 68.41 | 19.73 | 65.72 | 21.77 |
| STEGO · FiT3D와 DINOv2 연결 | 54.19 | 22.29 | 66.94 | 21.01 | 65.96 | 20.99 |
| STEGO · FiT3D 단독 | 57.25 | 18.95 | 64.76 | 17.17 | 60.83 | 19.09 |
| S4C + STEGO · DINO | 65.16 | 21.67 | 54.80 | 14.04 | 44.98 | 11.62 |
| SceneDINO · DINO | 77.74 | 25.81 | 73.17 | 22.81 | 72.28 | 22.09 |

KITTI-360에서는 SceneDINO가 같은 계열의 DINO 특징을 쓰는 STEGO보다 mIoU가 2.24%p 높다. KITTI-360에서 학습한 SceneDINO는 Cityscapes와 BDD100K의 2D 검증에서도 표의 비교 모델 중 가장 높은 mIoU를 기록했다. 픽셀 정확도는 Cityscapes에서 U2Seg, BDD100K에서 STEGO · DINO가 가장 높았다. U2Seg는 ImageNet과 COCO에서 STEGO 의사 레이블을 사용해 학습했다.

시점 일관성은 두 비디오 프레임에서 측정한다. RAFT로 광학 흐름(optical flow)과 가림을 추정하고, 두 번째 프레임의 특징을 첫 번째 프레임 좌표로 역워핑(backward warping)한다. 가려진 위치를 제외한 뒤 정렬된 특징의 $L_1$ 거리, $L_2$ 거리, 코사인 유사도를 비교한다. 원문 표 4의 RealEstate10K 결과는 해당 데이터에서 세 시점으로 학습한 SceneDINO를 평가한 것이다.

| 특징 | KITTI-360 $L_1$ ↓ | KITTI-360 $L_2$ ↓ | KITTI-360 코사인 ↑ | RealEstate10K $L_1$ ↓ | RealEstate10K $L_2$ ↓ | RealEstate10K 코사인 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| DINO | 16.06 | 0.74 | 0.70 | 14.41 | 0.66 | 0.75 |
| SceneDINO · DINO | 6.45 | 0.33 | 0.93 | 5.87 | 0.28 | 0.95 |
| DINOv2 | 15.83 | 0.73 | 0.70 | 14.20 | 0.66 | 0.75 |
| FiT3D와 DINOv2 연결 | 22.86 | 0.81 | 0.82 | 19.88 | 0.72 | 0.85 |
| FiT3D 단독 | 7.02 | 0.33 | 0.93 | 5.67 | 0.27 | 0.95 |
| SceneDINO · DINOv2 | 5.24 | 0.24 | 0.96 | 4.87 | 0.22 | 0.97 |

DINO를 타깃으로 학습한 특징장은 원래 DINO 특징보다 두 데이터셋에서 시점 일관성이 높다. DINOv2를 타깃으로 한 특징장은 FiT3D 단독 특징과 비교해도 두 데이터셋의 세 지표에서 모두 앞섰다. FiT3D 단독 특징은 원래 DINOv2보다 시점 일관성이 높았고, KITTI-360의 STEGO 분할에서는 더 낮은 mIoU를 기록했다. 같은 두 특징을 비교해도 시점 일관성과 의미 분할의 순위가 달라질 수 있다.

## 특징 재구성과 3D 증류의 구성요소별 효과

원문 표 5와 표 6은 SSCBench-KITTI-360 테스트의 51.2 m 범위에서 기본 DINO 기반 SceneDINO의 mIoU 8.00%를 기준으로 삼는다. 특징장 학습이나 증류에 쓰이는 구성을 개별적으로 바꿔 측정한 결과다.

| 변경한 단계 | 개별 변경 | mIoU (%) | 기준 대비 차이 (%p) |
|---|---|---:|---:|
| 특징장 학습 | 다운샘플러를 빼고 타깃에 이중선형 업샘플링과 다중 크롭 증강 적용 | 6.82 | −1.18 |
| 특징장 학습 | 특징 평활화 손실 제거 | 6.83 | −1.17 |
| 특징장 학습 | 위치 인코딩 공통 성분 분해 제거 | 7.26 | −0.74 |
| 특징장 학습 | 데이터셋 자세를 ORB-SLAM3 추정 자세로 교체 | 7.88 | −0.12 |
| 특징장 학습 | DINO 타깃 특징을 DINOv2로 교체 | 9.08 | +1.08 |
| 특징 증류 | 증류 없이 원래 특징을 직접 군집화 | 6.39 | −1.61 |
| 특징 증류 | 최근접 배치의 상관 손실 제거 | 6.65 | −1.35 |
| 특징 증류 | 이웃 샘플링을 빼고 중심점만 사용 | 7.03 | −0.97 |
| 특징 증류 | 3D 샘플링을 STEGO의 5-crop 샘플링으로 교체 | 7.53 | −0.47 |

다운샘플러를 제거한 실험은 타깃 특징도 업샘플링과 증강을 거쳐 생성하므로, 두 해상도 정렬 절차를 각각 적용한 학습 구성의 비교다. 카메라 자세는 데이터셋에서 제공한 값을 ORB-SLAM3로 추정한 값으로 바꿔도 이 설정에서 mIoU가 0.12%p 낮아지는 데 그쳤다. 증류 단계에서는 특징을 직접 군집화하거나 최근접 배치의 상관 손실을 제거했을 때 하락 폭이 가장 컸다. 중심점만 사용한 결과는 깊이별로 중심점을 나누는 것에 더해 밀도 조건을 만족하는 주변 점까지 샘플링하는 것이 이 설정에서 분할 성능에 기여했음을 보여 준다.

## 2D 레이블로 읽어낸 증류 특징의 의미 정보

원문 표 7의 선형 프로브(linear probe)는 증류 후 특징에 선형 층 하나를 붙여 **2D 의미 레이블**로 학습한다. DINO를 사용하는 비지도 결과와 2D 지도 S4C의 값은 앞의 3D 비교 표에 있다. 추가 설정의 SSCBench-KITTI-360 테스트 mIoU는 다음과 같다.

| 프로빙 | 타깃 특징 | 12.8 m (%) | 25.6 m (%) | 51.2 m (%) |
|---|---|---:|---:|---:|
| 비지도 | DINOv2 | 13.76 | 11.78 | 9.08 |
| 선형 · 2D 레이블 사용 | DINO | 13.63 | 12.07 | 9.34 |
| 선형 · 2D 레이블 사용 | DINOv2 | 15.85 | 13.70 | 10.57 |

타깃 특징을 고정해 비교하면 선형 프로브는 세 범위 모두 비지도 군집화보다 mIoU가 높다. DINOv2 선형 프로브는 51.2 m에서 2D 지도 S4C보다 0.38%p 높았고, 12.8 m와 25.6 m에서는 S4C가 앞섰다.
