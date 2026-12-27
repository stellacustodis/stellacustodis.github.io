---
title: "SOAP: Vision-Centric 3D Semantic Scene Completion with Scene-Adaptive Decoder and Occluded Region-Aware View Projection"
seo_title: "SOAP 논문 리뷰: 가려진 영역을 보정하는 3D 의미 장면 완성"
date: 2026-11-25 16:54:36 +0900
permalink: /posts/soap-vision-centric-3d-semantic-scene-completion/
categories:
  - AI
  - Paper Review
tags: [paper-review, scene-completion, 3d-perception, voxel, temporal-fusion]
description: "SOAP은 과거 프레임의 복셀 특징으로 카메라 가림을 보정하고, 여러 주행 장면에서 모은 토큰으로 현재 장면의 의미를 예측한다."
related: [sdformer-vision-based-3d-semantic-scene-completi, sgformer-satellite-ground-fusion-for-3d-semantic, disentangling-instance-and-scene-contexts-for-3d, vlscene-vision-language-guidance-distillation-fo]
paper:
  authors: "Hyo-Jun Lee, Yeong Jun Koh, Hanul Kim, Hyunseop Kim, Yonguk Lee, Jinu Lee"
  venue: "CVPR 2025"
  presentation: "Poster"
  institutions: ["Kangwon National University", "Chungnam National University", "Seoul National University of Science and Technology", "42dot"]
  code: "https://github.com/gywns6287/SOAP"
---

## 차량 뒤에 복제되는 특징과 장면마다 달라지는 클래스 외형

3D 의미 장면 완성(semantic scene completion, SSC)은 관측을 바탕으로 3차원 공간의 각 복셀(voxel)에 대해 점유 여부와 의미 클래스를 예측한다. SOAP이 다루는 비전 중심 SSC에서는 카메라 영상에서 얻은 단서로 관측이 가려진 공간까지 추론한다.

카메라 광선이 차량에 먼저 닿으면 해당 픽셀의 특징은 앞쪽 차량에서 온다. 이 특징을 광선 위 여러 깊이로 투영하면 차량 뒤쪽 복셀에도 유사한 특징이 들어갈 수 있다. SOAP의 가림 영역 인식 투영(occluded region-aware view projection, OAP)은 이렇게 가려진 위치를 찾아 과거 프레임에서 구성한 복셀 특징을 참조한다. 현재 가려진 위치가 이전 시점에 보였다면 당시의 관측 단서가 보정에 쓰일 수 있다.

도로의 색과 질감은 주행 환경에 따라 달라져 외형이 비슷한 도로와 보도를 구분하기 어려워질 수 있다. 장면 적응형 디코더(scene-adaptive decoder, SAD)는 여러 주행 장면에서 모은 토큰을 참조해 현재 장면의 복셀 마스크와 클래스를 예측한다.

![카메라 광선의 가림과 주행 지역에 따른 클래스 외형 변화](/assets/img/posts/soap-vision-centric-3d-semantic-scene-completion/figure1.jpg){: w="700" }
_그림 1. 앞쪽 물체의 특징이 같은 광선 뒤쪽에 복제되는 현상과 주행 지역에 따라 같은 클래스의 외형이 달라지는 사례._

MonoScene은 시선 방향으로 투영한 특징을 3D U-Net으로 처리한다. VoxFormer 계열은 스테레오 깊이 추정으로 점유 후보를 찾아 특징을 갱신하고, HTCL은 과거 프레임을 활용해 현재 특징을 보정한다. SOAP은 깊이 추정값으로 가림을 판정해 복셀마다 과거 특징의 결합 방식을 정한다. 디코더는 OccFormer와 LowRankOcc가 사용하는 Mask2Former 계열의 토큰 구조를 따른다. SOAP은 고정 쿼리에서 출발하는 이 구조에 의미 저장소를 조회하는 교차 어텐션(cross-attention)을 추가한다.

![SOAP의 다중 스케일 복셀 투영과 장면 적응형 디코더](/assets/img/posts/soap-vision-centric-3d-semantic-scene-completion/figure2.jpg){: w="800" }
_그림 2. 투영 모듈은 복셀 특징을 만들고, 디코더는 복셀 특징과 의미 저장소를 조회해 최종 장면을 예측한다._

## 깊이별 특징을 투영하고 과거 복셀을 현재 좌표계로 옮긴다

이미지 인코더는 현재 RGB 영상에서 스케일 $i=1,\ldots,N$마다 영상 특징 $\mathbf{F}_i^{\mathrm{2D}}\in\mathbb{R}^{H_i\times W_i\times C}$를 만든다. $H_i,W_i$는 해당 스케일의 영상 높이와 너비이고, $C$는 특징 채널 수다. 깊이 맵은 별도의 스테레오 모델로 추정한다. OAP는 깊이 맵을 $(H_i,W_i)$에 맞춰 리사이즈하고, 각 픽셀의 연속 깊이를 $D$개 깊이 빈(depth bin) 중 하나로 이산화한다. 원-핫 벡터에 가우시안 필터를 적용하면 픽셀별 깊이 분포 $\mathbf{D}_i\in\mathbb{R}^{H_i\times W_i\times D}$를 얻는다.

픽셀 $(h,w)$에서 영상 특징 벡터와 깊이 분포 벡터의 외적을 취하면, 각 깊이 빈 $d$에 영상 특징을 $\mathbf{D}_i(h,w,d)$로 가중한 벡터가 놓인다. 그 결과인 $\mathbf{F}_i^{\mathrm{depth}}$의 크기는 $H_i\times W_i\times D\times C$다. Lift, Splat, Shoot(LSS)의 복셀 풀링(voxel pooling) $\varphi$는 카메라 내·외부 파라미터를 사용해 이 특징을 초기 복셀 특징 $\tilde{\mathbf{F}}_i^{\mathrm{3D}}=\varphi(\mathbf{F}_i^{\mathrm{depth}})$로 옮긴다. 격자의 세 공간 축은 $X_i,Y_i,Z_i$이며, 복셀마다 $C$개 채널이 있다.

과거 프레임에도 같은 투영을 적용한다. 현재 시각을 $t$, 참조할 과거 프레임 수를 $P$라 두면, 식 (1)은 각 과거 특징을 현재 복셀 좌표계로 워핑(warping)한 뒤 합한다. $\mathcal{W}$는 상대 자세를 적용하는 워핑 함수이고, $\mathcal{G}_t$와 $\mathcal{G}_{t-p}$는 각 시각의 자차 자세 행렬(ego-pose matrix)이다.

$$
\mathbf{F}_i^{\mathrm{hist}}
=
\sum_{p=1}^{P}
\mathcal{W}\!\left(
\varphi(\mathbf{F}_{i,t-p}^{\mathrm{depth}}),
\mathcal{G}_t^{-1}\mathcal{G}_{t-p}
\right)
\tag{1}
$$

$\mathbf{F}_i^{\mathrm{hist}}$는 현재 격자의 공간 축과 채널을 공유한다. 구현할 때는 변환 행렬의 곱 순서와 워핑의 입출력 좌표계를 함께 맞춘다.

## 가림 맵으로 복셀별 보정 경로를 정한다

식 (2)는 픽셀마다 깊이 분포에서 확률이 가장 높은 빈을 가장 가까운 점유 위치의 기준으로 삼는다. 깊이 빈 $d\in\{1,\ldots,D\}$가 이 기준보다 멀 때 가림으로 표시한다. 기준 빈 자체에는 $0$을 부여한다.

$$
\mathbf{O}_i(h,w,d)=
\begin{cases}
1,&
d>\displaystyle\operatorname*{arg\,max}_{\tilde d\in\{1,\ldots,D\}}
\mathbf{D}_i(h,w,\tilde d),\\
0,&\text{그 외}.
\end{cases}
\tag{2}
$$

$\mathbf{O}_i$는 픽셀과 깊이 빈에 정의된 이진 맵이다. 복셀 풀링을 적용한 $\varphi(\mathbf{O}_i)$는 복셀마다 스칼라 값을 갖는다. 복셀 위치를 $u=(x,y,z)$로 쓰면, 식 (3)의 3D 변형 가능 교차 어텐션(deformable cross-attention, DCA)은 $\varphi(\mathbf{O}_i)(u)\geq 1$인 위치에서 현재 특징을 쿼리로 사용해 정렬된 과거 복셀 특징을 참조한다. 어텐션 출력은 그 위치의 현재 특징에 더한다.

$$
\mathbf{F}_i^{\mathrm{occ}}(u)=
\begin{cases}
\tilde{\mathbf{F}}_i^{\mathrm{3D}}(u)
+\mathsf{DCA}\!\left(
\tilde{\mathbf{F}}_i^{\mathrm{3D}}(u),\mathbf{F}_i^{\mathrm{hist}}
\right),
&\varphi(\mathbf{O}_i)(u)\geq 1,\\
0,&\text{그 외}.
\end{cases}
\tag{3}
$$

깊이 분포에서 확률이 가장 높은 빈이 달라지면 식 (2)가 표시하는 광선상의 가림 구간이 바뀐다. 이 변화가 복셀 풀링을 거쳐 식 (3)의 임계값 충족 여부까지 바꿀 때 해당 복셀의 DCA 적용 여부가 달라진다.

현재 카메라에서 특징이 들어오지 않은 복셀을 채우는 경로는 식 (4)에 해당한다. 해당 위치의 초기 특징 합이 0이면 같은 위치의 과거 특징을 가져온다. 식 (5)는 투영된 가림 맵의 값이 0인 곳에서 초기 특징을 그대로 전달한다.

$$
\mathbf{F}_i^{\mathrm{inv}}(u)=
\begin{cases}
\mathbf{F}_i^{\mathrm{hist}}(u),&
\sum \tilde{\mathbf{F}}_i^{\mathrm{3D}}(u)=0,\\
0,&\text{그 외}.
\end{cases}
\tag{4}
$$

$$
\mathbf{F}_i^{\mathrm{vis}}(u)=
\begin{cases}
\tilde{\mathbf{F}}_i^{\mathrm{3D}}(u),&
\varphi(\mathbf{O}_i)(u)=0,\\
0,&\text{그 외}.
\end{cases}
\tag{5}
$$

복셀 인코더는 식 (3)~(5)의 출력을 더한 값을 받는다. 식 (4)의 초기 특징 합과 식 (5)의 가림 맵 값은 서로 다른 계산에서 나온다. 구현에서 특징의 합이 0이라는 조건을 모든 채널이 0이라는 검사로 바꾸려면 특징의 부호와 빈 복셀의 표현을 확인해야 한다. 인코더는 합쳐진 격자를 높이 방향으로 $Z_i$장의 조감도(bird’s-eye view, BEV) 평면으로 나누고, 각 $X_i\times Y_i$ 평면에 윈도우 자기 어텐션(windowed self-attention) 블록 두 개를 순차 적용한다.

![깊이 분포로 가림을 판정하고 영역별 복셀 특징을 결합하는 과정](/assets/img/posts/soap-vision-centric-3d-semantic-scene-completion/figure3.jpg){: w="800" }
_그림 3. 왼쪽은 깊이 빈에서 만든 가림 맵을 복셀 격자로 옮기는 과정이다. 오른쪽은 가림·미관측·가시 영역에서 얻은 특징을 합쳐 복셀 인코더에 전달하는 과정이다._

저자들은 가려진 복셀의 특징을 t-SNE로 시각화했다. 보정 전에는 같은 카메라 광선에 놓인 복셀들의 특징이 서로 비슷한 패턴을 보였고, 보정 뒤에는 가려진 위치의 특징이 더 다양한 패턴을 보였다.

![가려진 복셀에서 보정 전후의 특징 분포](/assets/img/posts/soap-vision-centric-3d-semantic-scene-completion/figure4.jpg){: w="700" }
_그림 4. 점 하나는 복셀 위치 하나를 나타내고, 같은 색은 같은 카메라 광선을 뜻한다._

## 쿼리가 의미 저장소와 현재 복셀을 차례로 조회한다

각 디코더 블록에서 쿼리 임베딩(query embedding)은 첫 교차 어텐션으로 의미 저장소에서 여러 장면의 단서를 가져온다. 갱신한 쿼리는 두 번째 교차 어텐션에서 현재 장면의 복셀 특징을 조회한다. 이어서 자기 어텐션과 순전파 신경망(feed-forward network)을 적용한다. 이 블록을 $L$번 거쳐 $N_q$개 토큰 $\mathbf{Q}\in\mathbb{R}^{N_q\times C}$를 얻는다.

디코더는 최종 토큰에서 클래스 예측 $\mathbf{S}^{\mathrm{cls}}\in\mathbb{R}^{N_q\times S}$를 얻고, 토큰을 복셀 특징과 결합해 복셀 마스크 $\mathbf{M}\in\mathbb{R}^{X\times Y\times Z\times N_q}$를 예측한다. $S$는 빈 공간 클래스까지 포함한 클래스 수다. 식 (6)에서 $\mathcal{F}$는 마스크의 세 공간 축을 펴서 $(XYZ)\times N_q$ 행렬로 만든다. 이 행렬에 클래스 예측 행렬을 오른쪽에서 곱하고, $\mathcal{F}^{-1}$로 공간 축을 되살려 $X\times Y\times Z\times S$ 예측을 얻는다.

$$
\mathbf{V}=\mathcal{F}^{-1}\!\left(
\mathcal{F}(\mathbf{M})\mathbf{S}^{\mathrm{cls}}
\right)
\tag{6}
$$

식 (6)을 한 복셀 $(x,y,z)$와 한 클래스 $s$에 대해 전개하면 다음과 같다.

$$
\mathbf{V}(x,y,z,s)
=
\sum_{n=1}^{N_q}
\mathbf{M}(x,y,z,n)\,\mathbf{S}^{\mathrm{cls}}(n,s)
$$

각 토큰은 해당 복셀의 마스크 값과 해당 클래스의 예측값을 곱한 만큼 복셀의 클래스별 출력에 기여한다.

## 후보 토큰과 클래스 평균의 코사인 유사도로 새로움을 평가한다

의미 저장소(semantic repository) $\mathbf{R}\in\mathbb{R}^{(S K)\times C}$는 클래스마다 대표 토큰 $K$개를 보관한다. 분류 점수가 높은 토큰만 남기면 비슷한 특징이 저장소에 쌓일 수 있다. SOAP은 클래스 $s$의 기존 토큰 $K$개를 평균한 벡터 $\bar{\mathbf{R}}(s)\in\mathbb{R}^{C}$와 후보 토큰 $n$ 사이의 코사인 유사도를 이용해 새로움 점수(novelty score)를 계산한다.

$$
\mathbf{S}^{\mathrm{nov}}(n,s)
=
-\cos\!\left(\mathbf{Q}(n),\bar{\mathbf{R}}(s)\right)
\tag{7}
$$

후보 점수는 $\mathbf{S}=\mathbf{S}^{\mathrm{cls}}+\alpha\mathbf{S}^{\mathrm{nov}}$다. 실험에서는 $\alpha=0.2$이므로 분류 점수가 같은 두 후보 중 클래스 평균과 코사인 유사도가 낮은 쪽이 더 높은 점수를 받는다. 저장소 빌더는 클래스별로 새 후보와 기존 토큰의 점수를 비교해 상위 $K=10$개를 유지한다. 이 갱신은 학습 중에만 이루어지며, 추론에서는 학습한 저장소를 조회한다.

## 복셀 마스크 매칭과 학습 손실

학습에서는 예측 복셀 마스크와 정답 복셀 마스크를 헝가리안 매칭(Hungarian matching)으로 짝짓는다. 식 (8)은 매칭된 쌍에 대해 마스크 손실, 마스크 중첩을 평가하는 다이스 손실(Dice loss), 클래스 손실을 합한다. 마스크 관련 두 항에는 각각 5, 클래스 항에는 2의 가중치를 준다.

$$
L=\lambda_{\mathrm{mask}}L_{\mathrm{mask}}
+\lambda_{\mathrm{dice}}L_{\mathrm{dice}}
+\lambda_{\mathrm{cls}}L_{\mathrm{cls}}
\tag{8}
$$

## SemanticKITTI와 SSCBench-KITTI360의 점유·클래스 예측

기본 모델은 EfficientNetB7로 입력 영상의 $1/4$, $1/8$, $1/16$, $1/32$ 해상도에서 특징을 추출한다. 기본 복셀 격자는 $128\times128\times16$이고, 복셀 특징의 네 스케일은 이 격자의 각 공간 축을 기준으로 $1$, $1/2$, $1/4$, $1/8$이다. 특징 채널 $C$는 192, 깊이 빈 $D$는 112, 과거 프레임 수 $P$는 4, 토큰 수 $N_q$는 100, 디코더 블록 수 $L$은 9다. 평가할 때는 출력을 삼선형 보간(trilinear interpolation)으로 $256\times256\times32$까지 업샘플링한다.

저자들은 RTX A6000 GPU 4장과 미니배치 크기 4를 사용해 30에폭 동안 학습했다. AdamW의 초기 학습률은 $0.0001$이며 20, 25에폭에서 각각 10으로 나눴다. 영상에는 무작위 크기 조정·회전·반전을, 복셀 공간에는 3D 반전을 적용했다.

두 데이터셋은 차량 전방의 $51.2\,\mathrm{m}\times51.2\,\mathrm{m}\times6.4\,\mathrm{m}$ 영역을 $256\times256\times32$ 복셀 격자로 라벨링한다. SemanticKITTI는 학습·검증·테스트 시퀀스를 각각 10·1·11개 사용하며, 입력 영상의 해상도는 cam-2 기준 $1280\times384$다. 라벨은 의미 클래스 19개와 `free`, `unknown`으로 구성된다. SSCBench-KITTI360은 시퀀스를 7·1·1개로 나누고 $1408\times384$ RGB 영상을 입력으로 사용한다. 라벨에는 의미 클래스 18개와 `free`, `unknown`이 있다.

SC IoU는 클래스 구분 없이 점유 영역의 겹침을 측정하고, SSC mIoU는 의미 클래스별 IoU를 평균한다. 논문 표 1과 표 2에서 SOAP과 두 지표의 상위 비교 방법을 추렸다. 저자들은 비교 방법의 점수를 각 방법의 논문에서 가져왔다. †는 과거 프레임 등 시간 정보를 사용하는 방법이다.

| 테스트 세트 | 방법 | SC IoU (%) | SSC mIoU (%) |
|---|---|---:|---:|
| SemanticKITTI | HTCL† | 44.23 | 17.09 |
| SemanticKITTI | SGN† | 45.42 | 15.76 |
| SemanticKITTI | SOAP† | **46.09** | **19.09** |
| SSCBench-KITTI360 | Symphonies | 44.12 | 18.58 |
| SSCBench-KITTI360 | SGN† | 47.06 | 18.25 |
| SSCBench-KITTI360 | SOAP† | **48.12** | **20.92** |

SemanticKITTI에서 논문이 비교 기준으로 삼은 HTCL보다 SOAP의 SC IoU는 1.86%p, SSC mIoU는 2.00%p 높았다. SC IoU 차순위인 SGN과의 차이는 0.67%p다. SSCBench-KITTI360에서 논문이 비교 기준으로 삼은 SGN과의 차이는 SC IoU 1.06%p, SSC mIoU 2.67%p다. SSC mIoU 차순위인 Symphonies와의 차이는 2.34%p다.

SemanticKITTI의 도로 IoU는 SOAP이 63.6%, HTCL이 64.4%였고, SSCBench-KITTI360의 트럭 IoU는 SOAP이 14.4%, Symphonies가 25.1%였다. SemanticKITTI 검증 세트의 정성 비교에서는 OccFormer가 하나로 이어 그린 차량을 SOAP이 분리한 사례와 SOAP이 도로와 보도의 경계를 구분한 사례를 제시한다.

![SemanticKITTI 검증 세트에서 차량 분리와 도로·보도 구분을 비교한 결과](/assets/img/posts/soap-vision-centric-3d-semantic-scene-completion/figure5.jpg){: w="700" }
_그림 5. 위 예시는 가림이 있는 장면의 차량 분리를, 아래 예시는 도로와 보도의 경계를 비교한다._

## 과거 특징을 일괄 결합할 때와 가림을 구분할 때

논문 표 4의 SemanticKITTI 검증 실험에서 OAP를 끄면 초기 복셀 특징을 그대로 인코더에 넣으므로 과거 프레임 특징도 빠진다. SAD를 끄면 표준 트랜스포머 디코더로 대체한다.

| OAP | SAD | SC IoU (%) | SSC mIoU (%) |
|:---:|:---:|---:|---:|
| 끔 | 끔 | 43.32 | 16.86 |
| 끔 | 켬 | 43.51 | 17.22 |
| 켬 | 끔 | 46.50 | 18.99 |
| 켬 | 켬 | **47.24** | **19.21** |

이 검증 세트에서는 OAP 유무에 따른 점수 차이가 SAD 유무에 따른 차이보다 컸다. OAP만 사용한 구성과 두 모듈을 함께 쓴 구성의 SSC mIoU 차이는 0.22%p였다. 논문 표 5에서는 과거 특징을 공통으로 사용하고, 이를 초기 복셀 특징과 결합하는 방식을 바꿔 비교했다.

| 과거 특징 결합 방식 | SC IoU (%) | SSC mIoU (%) |
|---|---:|---:|
| 초기 특징에 과거 특징을 더함 | 45.00 | 18.05 |
| 가림 구분 없이 DCA 적용 | 45.90 | 18.53 |
| OAP | **47.24** | **19.21** |

가림 판정과 영역별 결합을 함께 적용한 OAP는 가림 구분 없이 DCA를 적용한 구성보다 SC IoU가 1.34%p, SSC mIoU가 0.68%p 높았다.

## 이미지 인코더를 바꿨을 때의 연산량과 정확도

논문 표 3은 SemanticKITTI 검증 세트에서 이미지 인코더별로 파라미터 수와 연산량을 비교한다.

| 이미지 인코더 | 방법 | 파라미터 (백만) | GFLOPs | SC IoU (%) | SSC mIoU (%) |
|---|---|---:|---:|---:|---:|
| EfficientNetB7 | OccFormer | 202.7 | 973.1 | 36.50 | 13.46 |
| EfficientNetB7 | HTCL† | 181.4 | 2622.4 | 45.51 | 17.13 |
| EfficientNetB7 | SOAP† | 85.2 | 705.3 | 47.24 | 19.21 |
| ResNet50 | Symphonies | 59.3 | 611.9 | 41.92 | 14.89 |
| ResNet50 | HASSC† | 58.1 | 313.9 | 44.58 | 14.74 |
| ResNet50 | SGN† | 27.9 | 723.7 | 46.21 | 15.32 |
| ResNet50 | SOAP† | 45.1 | 627.8 | 48.12 | 18.80 |

EfficientNetB7을 공통으로 쓴 비교에서 SOAP은 파라미터 수와 GFLOPs가 가장 낮고 두 정확도 지표가 가장 높았다. SOAP의 인코더를 ResNet50으로 바꾸면 파라미터 수와 연산량이 줄면서 검증 SC IoU는 0.88%p 높아지고 SSC mIoU는 0.41%p 낮아졌다. ResNet50 비교군에서 두 정확도 지표가 가장 높은 방법은 SOAP이었다. 연산량은 HASSC가 가장 낮았고, 파라미터 수는 SGN이 가장 적었다.
