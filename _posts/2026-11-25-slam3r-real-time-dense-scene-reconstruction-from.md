---
title: "SLAM3R: Real-Time Dense Scene Reconstruction from Monocular RGB Videos"
seo_title: "SLAM3R 논문 리뷰: 단안 RGB 영상으로 실시간 3D 장면 복원"
date: 2026-11-25 16:49:22 +0900
permalink: /posts/slam3r-real-time-dense-scene-reconstruction-from/
categories:
  - AI
  - Paper Review
tags: [paper-review, slam, 3d-reconstruction, multi-view, pointmap]
description: "SLAM3R는 단안 RGB 영상의 짧은 윈도에서 픽셀별 3D 좌표를 예측하고, 앞서 등록한 프레임을 참조해 하나의 장면 좌표계에 통합한다. 7 Scenes와 Replica에서 재구성 오차와 처리율을 비교하고, 윈도 길이와 참조 프레임 검색이 두 지표에 미치는 영향을 살펴본다."
related: [bolt3d-generating-3d-scenes-in-seconds, ipod-implicit-field-learning-with-point-diffusio, scenecompleter-dense-3d-scene-completion-for-gen, tapir-tracking-any-point-with-per-frame-initiali]
paper:
  authors: "Yuzheng Liu, Siyan Dong, Shuzhe Wang, Yingda Yin, Yanchao Yang, Qingnan Fan, Baoquan Chen"
  venue: "CVPR 2025"
  presentation: "Highlight"
  institutions: ["Peking University", "The University of Hong Kong", "Aalto University", "VIVO"]
  code: "https://github.com/PKU-VCL-3DV/SLAM3R"
---

## 이미지 쌍을 정합하는 DUSt3R에서 겹치는 비디오 윈도로

SLAM3R는 정적 장면을 촬영한 단안 RGB 영상에서 픽셀별 3D 좌표를 회귀해 밀집 점군을 만든다. 전통적인 밀집 재구성은 희소 SLAM이나 SfM(Structure-from-Motion)으로 카메라 파라미터를 추정한 뒤, 다중 뷰 스테레오(Multi-View Stereo, MVS)로 장면의 세부 형상을 채운다. 논문에서 검토한 기존 단안 밀집 SLAM 방법들은 카메라 자세와 장면 표현을 번갈아 추정한다. DUSt3R는 두 이미지의 밀집 좌표를 종단 간(end-to-end)으로 예측하며, 다중 뷰에서는 이미지 쌍을 구성한 뒤 그 결과를 전역 최적화로 정합한다. Spann3R는 공간 메모리(spatial memory)로 프레임을 증분 등록해 처리 속도를 높였고, SLAM3R 논문은 이 방식에서 누적 드리프트(drift)가 나타났다고 보고한다.

SLAM3R는 로컬 재구성과 전역 정합 양쪽에 여러 뷰를 사용한다. 높이 $H$, 너비 $W$인 RGB 프레임 $I_i\in\mathbb R^{H\times W\times 3}$의 시퀀스에서 길이 $L$인 윈도를 만들고, 기본 설정에서는 한 프레임씩 이동한다. Image-to-Points(I2P)는 각 윈도의 키프레임을 기준으로 픽셀별 3D 좌표를 담은 점맵(pointmap)을 예측한다. 윈도마다 기준 프레임이 다르므로 로컬 점맵을 합치려면 좌표계를 맞춰야 한다. Local-to-World(L2W)는 앞서 등록한 프레임의 점맵을 참조해 새 점을 장면 좌표계에 놓는다. 두 단계가 순전파(feed-forward)로 좌표를 직접 회귀하므로 재구성에서 명시적인 카메라 파라미터 추정과 전역 최적화를 생략한다.

![겹치는 비디오 윈도의 로컬 점맵을 순차적으로 월드 좌표계에 등록하는 SLAM3R 구조](/assets/img/posts/slam3r-real-time-dense-scene-reconstruction-from/figure2.jpg){: w="800" }
_그림 2. 첫 윈도의 점맵으로 월드 좌표계를 정하고, 이후 윈도의 키프레임을 순차적으로 등록한다._

## 보조 뷰별 교차 어텐션을 최대 풀링하는 I2P

I2P는 기본적으로 윈도 중앙의 프레임을 키프레임으로 택한다. 저자들은 중앙 프레임이 다른 프레임과 더 많이 겹칠 가능성이 높다고 본다. 나머지 $L-1$개는 보조 프레임이다. 공유 비전 트랜스포머(Vision Transformer, ViT) 인코더 $E_{\mathrm{img}}$는 프레임을 독립적으로 처리해 $F_i=E_{\mathrm{img}}(I_i)\in\mathbb R^{T\times d}$를 만든다. $T$는 토큰 수, $d$는 토큰 차원이다.

키프레임 디코더 $D_{\mathrm{key}}$는 키프레임 토큰에 자기 어텐션(self-attention)을 적용하고, 각 보조 프레임과 교차 어텐션(cross-attention)을 계산한다. 쿼리(query)는 키프레임에서, 키(key)와 값(value)은 해당 보조 프레임에서 가져온다. 보조 프레임별 교차 어텐션을 병렬로 계산한 뒤, 같은 키프레임 토큰에 대한 응답을 보조 뷰 축으로 최대 풀링(max-pooling)한다. 이 집계로 보조 뷰 수가 달라져도 다음 블록이 받는 키프레임 토큰 수는 같다.

![키프레임 쿼리가 보조 프레임별 토큰과 교차 어텐션을 계산한 뒤 최대 풀링하는 디코더 블록](/assets/img/posts/slam3r-real-time-dense-scene-reconstruction-from/figure3.png){: w="700" }
_그림 3. I2P 키프레임 디코더의 블록 구조._

키프레임과 각 보조 프레임의 디코딩 결과를 각각 $G_{\mathrm{key}}$와 $G_{\mathrm{sup}_i}$로 쓴다. 보조 프레임들은 같은 디코더 $D_{\mathrm{sup}}$를 공유하며, 이 디코더에서 각 보조 프레임은 키프레임과 정보를 교환한다.

$$
\begin{aligned}
G_{\mathrm{key}}
&=D_{\mathrm{key}}(F_{\mathrm{key}},F_{\mathrm{sup}_1},\ldots,F_{\mathrm{sup}_{L-1}}),\\
G_{\mathrm{sup}_i}
&=D_{\mathrm{sup}}(F_{\mathrm{sup}_i},F_{\mathrm{key}}),
\qquad i=1,\ldots,L-1.
\end{aligned}
$$

마지막 선형 헤드 $\mathrm H$는 윈도의 각 프레임에서 디코딩된 토큰 $G_i\in\mathbb R^{T\times d}$를 받아 점맵 $\hat X_i\in\mathbb R^{H\times W\times 3}$와 신뢰도 맵 $\hat C_i\in\mathbb R^{H\times W\times 1}$을 함께 예측한다. 보조 프레임의 점맵도 키프레임이 정한 로컬 좌표계에 놓인다.

학습에서 $X_i$는 정답 점맵이고 $M_i$는 정답이 있는 픽셀을 선택하는 마스크다. 정답 스케일 $z$와 예측 스케일 $\hat z$는 각각 윈도 내 유효점에서 원점까지의 거리 평균이다. I2P는 두 점맵을 각자의 스케일로 나눈 뒤 신뢰도 가중 손실을 계산한다.

$$
\mathcal L_{\mathrm{I2P}}
=\sum_{i=1}^{L} M_i\cdot
\left[
\hat C_i\cdot
\mathrm{L1}\!\left(\frac{\hat X_i}{\hat z},\frac{X_i}{z}\right)
-\alpha\log\hat C_i
\right].
$$

$\cdot$는 원소별 곱이고, 논문의 $\mathrm{L1}$은 대응하는 두 3D 점 사이의 유클리드 거리를 뜻한다. 각 점맵을 정규화하면 윈도 전체의 배율 차이를 제거한 좌표를 비교할 수 있다. 유효 픽셀의 정규화된 거리 오차를 $e$, 신뢰도를 $c>0$이라고 두면 손실 항은 $ce-\alpha\log c$다. $\alpha$는 로그 정규화 항의 가중치다. $\alpha>0$일 때 신뢰도를 낮추면 거리 오차에 곱하는 가중치는 작아지고, $c$가 0에 가까워질수록 로그 항의 벌점은 커진다.

## 첫 윈도의 좌표계를 유지하는 L2W 등록

첫 윈도에서는 프레임마다 한 번씩 키프레임으로 지정해 I2P를 $L$회 실행한다. 총 신뢰도 점수가 가장 높은 결과로 장면의 월드 좌표계를 잡고, 이 결과에 속한 프레임들을 장면 프레임(scene frame)으로 등록해 버퍼를 초기화한다.

버퍼는 각 장면 프레임의 시각 토큰과 등록된 점맵을 보관한다. 리저버 샘플링(reservoir sampling)으로 용량을 최대 $B$개로 제한하면서 최근 구간 밖의 프레임도 검색 후보로 남긴다. 검색 모듈은 I2P 디코더의 앞쪽 $r$개 블록에 선형 투영과 평균 풀링을 연결해 후보마다 상관 점수를 계산한다. 점수는 시각적 유사도와 뷰 사이의 베이스라인(baseline) 적합성을 함께 반영한다. 아래 절차는 버퍼에 등록된 장면 프레임이 $K$개 이상인 경우다.

```text
후속 윈도마다:
    중앙 키프레임의 로컬 점맵을 I2P로 예측
    현재 버퍼에서 키프레임과의 상관 점수가 높은 장면 프레임 K개를 선택
    새 키프레임과 선택한 장면 프레임을 L2W에 입력
    새 키프레임의 전역 점맵을 장면에 통합

    새 키프레임의 등록 순번을 j라 할 때:
        j가 B 이하이면 버퍼에 삽입
        j가 B보다 크면 B/j 확률로 버퍼의 기존 프레임 하나를 무작위 교체
```

L2W는 새 키프레임의 로컬 점맵과 검색한 장면 프레임의 등록 점맵을 사용한다. 점맵을 패치 단위로 인코딩한 기하 토큰 $\mathcal P_i\in\mathbb R^{T\times d}$를 대응하는 시각 토큰 $F_i$에 더한다. 한 키프레임과 $K$개 장면 프레임의 결합 토큰은 $\mathcal F_i=F_i+\mathcal P_i$, $i=1,\ldots,K+1$이다. 기하 토큰은 인접한 디코더 블록 사이에서도 다시 더한다.

$$
\begin{aligned}
\mathcal G_{\mathrm{key}}
&=D_{\mathrm{reg}}(\mathcal F_{\mathrm{key}},\mathcal F_{\mathrm{sce}_1},\ldots,\mathcal F_{\mathrm{sce}_K}),\\
\mathcal G_{\mathrm{sce}_i}
&=D_{\mathrm{sce}}(\mathcal F_{\mathrm{sce}_i},\mathcal F_{\mathrm{key}}),
\qquad i=1,\ldots,K.
\end{aligned}
$$

등록 디코더 $D_{\mathrm{reg}}$와 장면 디코더 $D_{\mathrm{sce}}$는 모두 I2P 키프레임 디코더 $D_{\mathrm{key}}$의 구조를 재사용한다. 등록 디코더는 새 키프레임의 쿼리와 각 장면 프레임의 키·값으로 교차 어텐션을 계산하고, 참조 뷰별 응답을 최대 풀링해 새 키프레임의 토큰 $\mathcal G_{\mathrm{key}}$를 만든다. 기본 설정에서는 키프레임을 한 장씩 등록한다. 장면 디코더는 각 참조 프레임에서 새 키프레임과 정보를 교환해 $\mathcal G_{\mathrm{sce}_i}$를 만들고, 기존 좌표계 안에서 참조 프레임의 기하를 다듬는다. 출력 헤드는 $K+1$개 프레임 각각의 전역 점맵 $\tilde X_i\in\mathbb R^{H\times W\times 3}$와 신뢰도 맵 $\tilde C_i\in\mathbb R^{H\times W\times 1}$을 예측한다.

L2W도 유효점에서 신뢰도로 가중한 거리 오차와 로그 정규화 항으로 학습한다. 출력 점맵을 기존 장면에 바로 통합할 수 있도록 손실을 계산할 때 예측 점맵의 스케일을 유지한다.

## 7 Scenes와 Replica의 점군 오차와 처리율

저자들은 ScanNet++, Aria Synthetic Environments, CO3D-v2에서 뽑은 약 85만 개 클립으로 I2P와 L2W를 학습했다. 입력은 중앙을 잘라 $224\times224$ 픽셀로 맞췄고, 인코더 블록 24개와 디코더 블록 12개, 선형 헤드를 사용하는 DUSt3R의 가중치로 두 모델을 초기화했다. 학습은 GPU당 24 GB 메모리를 갖춘 NVIDIA 4090D 8대로 약 하루 걸렸다. 테스트에서는 초기화에 5프레임, 이후 증분 윈도에 11프레임을 사용했다.

평가에서는 정답 깊이와 카메라 파라미터로 만든 점군에 재구성 결과를 Umeyama와 ICP(Iterative Closest Point)로 정렬했다. 정확도(accuracy, Acc.)와 완전성(completeness, Comp.)은 모두 값이 낮을수록 좋다. SLAM3R의 전체 재구성 처리율은 단일 NVIDIA 4090D에서 측정했다.

실제 부분 장면을 담은 7 Scenes에서는 각 테스트 시퀀스에서 프레임의 20분의 1을 균일하게 샘플링했다. 이 평가에서 SLAM3R-NoConf는 전체 예측 점맵을 통합했고, SLAM3R는 신뢰도 임계값 3을 적용한 뒤 점군을 구성했다. 합성 전체 장면을 담은 Replica에서는 메모리 제약으로 DUSt3R와 MASt3R가 전체 프레임의 20분의 1을 처리했다.

| 방법 | 7 Scenes 평균 Acc. / Comp. (cm) | 7 Scenes FPS | Replica 평균 Acc. / Comp. (cm) | Replica FPS |
|---|---:|---:|---:|---:|
| DUSt3R | 2.19 / 3.24 | 1 미만 | 3.49 / 2.48 | 1 미만 |
| MASt3R | 3.04 / 3.90 | ≪1 | 4.71 / 3.36 | ≪1 |
| NICER-SLAM† | — | — | 3.65 / 4.16 | ≪1 |
| DROID-SLAM† | — | — | 5.50 / 12.29 | 약 20 |
| DIM-SLAM† | — | — | 11.60 / 7.85 | 약 3 |
| GO-SLAM | — | — | 3.81 / 4.79 | 약 8 |
| Spann3R | 3.42 / 2.41 | 50 초과 | 10.32 / 13.33 | 50 초과 |
| SLAM3R-NoConf | 2.40 / 2.24 | 약 25 | 3.76 / 2.62 | 약 24 |
| SLAM3R | 2.13 / 2.34 | 약 25 | 3.57 / 2.62 | 약 24 |

_원문 표 1·2의 평균과 FPS. 7 Scenes 평균은 전체 테스트 시퀀스를 기준으로 한다. †가 붙은 Replica 결과는 NICER-SLAM 논문의 보고값이다._

7 Scenes에서 두 SLAM3R 설정은 모두 약 25 FPS를 기록했다. 표에서 평균 정확도 오차가 가장 낮은 설정은 신뢰도 필터링을 적용한 SLAM3R였고, 평균 완전성 오차가 가장 낮은 설정은 전체 점을 통합한 NoConf였다. Stairs에서는 Spann3R의 완전성 오차가 5.15 cm로, 필터링을 적용한 SLAM3R의 6.91 cm보다 낮았다.

Replica에서 SLAM3R는 약 24 FPS를 기록하며 1 FPS를 넘는 기존 비교 방법보다 두 평균 오차가 모두 낮았다. SLAM3R의 평균 정확도 오차는 NoConf보다 낮았고, 평균 완전성 오차는 표에 표시된 정밀도에서 같았다. 두 평균 오차가 SLAM3R보다 낮았던 DUSt3R의 처리율은 입력을 20분의 1로 줄인 조건에서 1 FPS 미만이었다.

![7 Scenes의 Office-09와 Replica의 Office 2에서 비교한 장면 재구성](/assets/img/posts/slam3r-real-time-dense-scene-reconstruction-from/figure4.jpg){: w="800" }
_그림 4. 위쪽 Office-09는 Spann3R보다 누적 드리프트가 적은 사례이고, 아래쪽 Replica의 Office 2는 전역 정합의 일관성을 보여주는 사례다._

## 11프레임 이후 줄어드는 추가 뷰의 이득

원문 표 4는 Replica에서 I2P의 윈도 길이를 바꿔 키프레임 점맵을 평가하고 두 프레임을 쓰는 DUSt3R와 비교한 결과다. 표의 FPS는 윈도 안에서 수행하는 로컬 재구성의 처리율이다.

| 방법 | 윈도 프레임 수 | Acc. | Comp. | FPS |
|---|---:|---:|---:|---:|
| DUSt3R | 2 | 3.16 | 2.89 | 42.55 |
| I2P | 2 | 3.39 | 3.04 | 42.55 |
| I2P | 5 | 2.62 | 2.28 | 40.82 |
| I2P (기본 설정) | 11 | 2.38 | 2.03 | 40.11 |
| I2P | 15 | 2.27 | 1.94 | 35.51 |
| I2P | 51 | 2.23 | 1.86 | 11.97 |

두 프레임을 쓴 조건에서 I2P의 두 오차는 DUSt3R보다 컸다. I2P에서 보조 뷰를 늘리면 오차가 줄었고, 11프레임까지 처리율은 40 FPS 이상이었다. 11프레임에서 51프레임으로 늘리면 오차는 소폭 줄고 처리율은 크게 떨어졌다. 저자들은 품질과 처리율을 함께 고려해 증분 윈도의 기본값을 11프레임으로 정했다. 가운데 프레임을 키프레임으로 쓰는 11프레임 윈도에는 그 뒤의 프레임 5개가 들어간다. 스트림에서 키프레임 결과가 나오는 시점을 계산할 때는 이 프레임들이 들어오기까지의 대기도 고려해야 한다.

## 직전 10개 프레임과 리저버 검색의 정합 비교

원문 표 5의 Replica 정합 비교에서는 11프레임 I2P가 생성한 로컬 결과를 공통으로 사용했다. 새 프레임 정합에 쓰는 뷰 수에 맞춰 전역 최적화 방식의 윈도 크기도 10으로 설정했다. 표의 FPS에는 정합 단계만 포함된다.

| 정합 방식 | Acc. | Comp. | 정합 FPS |
|---|---:|---:|---:|
| I2P + DUSt3R 전역 최적화 | 4.87 | 3.00 | 약 3 |
| I2P + Umeyama 및 ICP | 7.47 | 3.86 | 약 1 |
| I2P + L2W, 직전 프레임 10개 | 6.19 | 3.54 | 약 92 |
| I2P + L2W, 리저버 검색 | 3.62 | 2.70 | 약 43 |

직전 프레임을 참조하는 L2W의 정합 처리율이 가장 높았다. 리저버에서 과거 프레임을 찾아 참조하는 방식은 저자들이 암묵적 재지역화(implicit re-localization)라고 부르는 절차다. 이 검색을 적용하면 정합 처리율이 떨어지는 대신 두 재구성 오차가 모두 줄었다. 검색을 포함한 설정의 정합 처리율은 전역 최적화와 Umeyama 및 ICP를 사용한 두 비교 설정보다 높았다.

## 미학습 장면 재구성과 카메라 궤적 오차

저자들은 정량 평가에 쓴 실내 장면 외에도 기관차와 건물 외벽 등 규모가 다른 장면을 재구성한 결과를 제시했다.

![여러 공개 데이터셋과 저자 촬영 영상에서 재구성한 점군](/assets/img/posts/slam3r-real-time-dense-scene-reconstruction-from/figure5.jpg){: w="800" }
_그림 5. Tanks and Temples, BlendedMVS, Map-free Reloc, LLFF, ETH3D와 저자들이 촬영한 영상에서 재구성한 점군의 정성 예시._

별도의 자세 평가에서 저자들은 SLAM3R가 예측한 점과 각 프레임의 정답 카메라 내부 파라미터를 OpenCV의 PnP-RANSAC에 넣어 카메라 자세를 역산했다. 원문 표 3에서 두 방법의 절대 궤적 오차 제곱평균제곱근(ATE-RMSE)을 발췌했다.

| 데이터셋 | SLAM3R (cm) | DROID-SLAM\* (cm) |
|---|---:|---:|
| 7 Scenes | 8.41 | 5.66 |
| Replica | 6.61 | 0.33 |

_별표는 원문 표 3의 표기를 따른다._

Replica에서 SLAM3R는 DROID-SLAM보다 두 재구성 오차가 모두 낮았고, 궤적 오차는 더 컸다. 저자들은 현재의 점맵 회귀 구조에서 명시적으로 추정한 카메라 파라미터가 없어 전역 번들 조정(global bundle adjustment)을 수행할 수 없다는 점을 한계로 든다. 점맵에서 역산한 자세의 정확도도 카메라 위치 추정에 특화된 SLAM 시스템에 미치지 못한다.
