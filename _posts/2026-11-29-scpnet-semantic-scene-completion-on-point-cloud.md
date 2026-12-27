---
title: "SCPNet: Semantic Scene Completion on Point Cloud"
seo_title: "SCPNet 논문 리뷰: LiDAR 한 프레임으로 의미 장면 완성"
date: 2026-11-29 20:55:29 +0900
permalink: /posts/scpnet-semantic-scene-completion-on-point-cloud/
categories:
  - AI
  - Paper Review
tags: [paper-review, lidar, semantic-scene-completion, knowledge-distillation, point-cloud]
description: "SCPNet은 단일 라이다 프레임에서 복셀 격자의 해상도를 유지한 채 장면을 완성한다. 다중 프레임 교사의 복셀 간 관계를 증류하고, 팬옵틱 인스턴스 라벨로 이동 물체의 흔적을 보정한다."
related: [soap-vision-centric-3d-semantic-scene-completion]
paper:
  authors: "Zhaoyang Xia, Youquan Liu, Xin Li, Xinge Zhu, Yuexin Ma, Yikang Li, Yuenan Hou, and Yu Qiao"
  venue: "CVPR 2023"
  presentation: "Highlight"
  institutions: ["Shanghai AI Laboratory", "East China Normal University", "The Chinese University of Hong Kong", "ShanghaiTech University"]
---

## 해상도를 유지하는 복셀 완성과 다중 경로 블록

의미적 장면 완성(semantic scene completion, SSC)은 희소하고 불완전한 관측에서 장면의 점유 구조와 점유 복셀의 의미 범주를 추정하는 문제다. SCPNet의 학생 모델은 단일 라이다(LiDAR) 프레임에서 복셀 특징을 먼저 확장한 뒤 각 복셀을 분류한다. 관측이 드문 곳의 특징을 학습할 수 있도록 다중 프레임 교사의 복셀 간 관계를 증류한다. 여러 프레임을 합쳐 만든 완료 라벨에는 이동 물체의 흔적을 걸러내는 별도 보정 절차를 적용한다.

실내 장면에 비해 실외 포인트 클라우드의 관측 범위는 넓고 점 밀도는 위치에 따라 달라진다. LMSCNet은 2D와 3D 합성곱을 섞어 완성 백본을 구성했고, S3CNet은 2D와 3D 완성 결과를 동적 복셀 융합 모듈로 합쳤다. JS3C-Net은 의미 분할을 먼저 수행하고 그 특징을 완성 모듈에 전달했다. SCPNet의 완성 모듈은 복셀화 직후의 특징을 직접 처리한다. 작은 물체나 밀집 장면의 세부 구조를 유지하기 위해 완성 모듈에서 다운샘플링과 업샘플링을 제거했다.

입력 $\mathbf{X}\in\mathbb{R}^{N\times3}$의 각 행은 점 하나의 3차원 좌표다. 다층 퍼셉트론(multilayer perceptron, MLP)이 점 특징을 만들고, 복셀화(voxelization)가 이를 $L\times W\times H$ 공간 격자에 배치한다. 완성 모듈이 이웃 복셀로 특징을 확장하면 분할 모듈은 각 복셀이 비어 있는지, 어느 의미 클래스에 속하는지 예측한다. 논문은 복셀별 출력을 $\mathbf{O}\in\mathbb{R}^{L\times W\times H\times C}$로 표기하며, 마지막 축은 클래스 수 $C$에 해당한다.

![단일 프레임 학생과 다중 프레임 교사의 SCPNet 구조](/assets/img/posts/scpnet-semantic-scene-completion-on-point-cloud/figure2.jpg){: w="800" }
_그림 2. 교사와 학생은 같은 구조를 사용한다. 학습 중에는 두 모델의 분할 인코더에서 얻은 복셀 특징의 관계를 맞춘다._

다중 경로 블록(Multi-Path Block, MPB)은 $3\times3\times3$, $5\times5\times5$, $7\times7\times7$ 합성곱 블록을 병렬로 적용하고 결과를 원소별로 더한다. 같은 격자 해상도에서 가까운 이웃과 더 넓은 문맥을 함께 집계하기 위한 구성이다. 완성 모듈의 상단 경로에는 MPB 하나가 있고, 중간 경로는 $3\times3\times3$ 합성곱 블록으로 시작해 MPB 두 개를 거쳐 $3\times3\times3$ 합성곱 블록으로 끝난다. 하단은 잔차 연결(residual connection)이다.

완성 단계는 밀집 합성곱(dense convolution)을 사용하므로 중심 복셀이 비어 있어도 주변 복셀의 특징을 모을 수 있다. 수용 영역 전체가 0이면 편향 없는 합성곱과 ReLU의 출력도 0이다. 합성곱 편향이나 배치 정규화(batch normalization)의 평균과 오프셋은 이런 위치에도 0이 아닌 값을 만들 수 있다. SCPNet은 완성 모듈에서 편향과 배치 정규화를 제거하고, 완성 후에는 0이 아닌 특징과 그 복셀 좌표를 추려 희소 합성곱(sparse convolution) 기반의 분할 모듈로 넘긴다. 분할 모듈은 Cylinder3D의 원통형 공간 분할을 완료 라벨과 같은 입방 격자로 바꾼다. GPU 메모리 사용량에 비해 성능 이득이 작았던 점 단위 정제 모듈도 제거한다.

![복셀 격자 해상도를 유지하는 SCPNet 완성 모듈과 다중 경로 블록](/assets/img/posts/scpnet-semantic-scene-completion-on-point-cloud/figure3.png){: w="700" }
_그림 3. 완성 모듈의 잔차 경로는 입력 특징을 출력 합산 지점까지 전달한다. 파란 복셀은 입력에서 관측된 위치, 붉은 복셀은 완성 과정에서 특징이 채워진 위치를 나타낸다._

## 같은 복셀 좌표에서 교사의 관계를 증류하기

단일 프레임에서는 한 물체를 이루는 점이 드물거나 일부만 보인다. 여러 프레임을 입력받는 교사는 같은 구조에서도 더 촘촘한 관측으로 특징을 계산한다. SCPNet의 밀집-희소 지식 증류(Dense-to-Sparse Knowledge Distillation, DSKD)는 라이다 의미 분할의 PVKD에서 관계 기반 증류의 아이디어를 가져와, 교사가 계산한 복셀 쌍의 유사도를 학생의 학습 목표에 넣는다. 단일 프레임 추론에는 학생 모델을 사용한다.

교사와 학생의 희소 복셀 특징은 각각 $F_T\in\mathbb{R}^{N_m\times C_f}$, $F_S\in\mathbb{R}^{N_s\times C_f}$다. $N_m$과 $N_s$는 각 모델에서 비어 있지 않은 복셀 특징의 수이고, $C_f$는 특징 채널 수다. 대응하는 좌표 배열은 $\mathcal{I}_T\in\mathbb{R}^{N_m\times3}$과 $\mathcal{I}_S\in\mathbb{R}^{N_s\times3}$이다. 논문은 행을 정렬한 뒤 학생의 각 행과 비교에 쓰는 교사 행이 세 축에서 같은 복셀 좌표를 가리킨다고 둔다.

학생의 복셀 $i$와 $j$ 사이 관계는 두 특징의 코사인 유사도(cosine similarity)다.

$$
\mathbf{P}_S(i,j)=
\frac{F_S(i)^\mathsf{T}F_S(j)}
     {\lVert F_S(i)\rVert_2\lVert F_S(j)\rVert_2},
\qquad i,j\in\{1,\ldots,N_s\}.
\tag{1}
$$

특징 벡터의 내적을 두 $\ell_2$ 노름의 곱으로 나누면 벡터의 크기와 무관하게 방향의 유사도를 비교할 수 있다. 교사도 학생 좌표에 대응하는 특징으로 같은 유사도를 계산한다. 각 특징의 노름이 양수이면, 정렬된 학생·교사 특징의 행을 단위 노름으로 바꾼 $Q_S,Q_T\in\mathbb{R}^{N_s\times C_f}$로부터 두 관계 행렬을 각각 $Q_SQ_S^\mathsf{T}$와 $Q_TQ_T^\mathsf{T}$로 얻을 수 있다.

$$
\mathcal{L}_{\mathrm{dskd}}(\mathbf{P}_S,\mathbf{P}_T)=
\frac{1}{N_s^2}
\sum_{i=1}^{N_s}\sum_{j=1}^{N_s}
\lVert \mathbf{P}_S(i,j)-\mathbf{P}_T(i,j)\rVert_2^2.
\tag{2}
$$

유사도가 정의되어 있고 $N_s>0$이면, 식 (2)는 학생 좌표에서 고른 모든 복셀 쌍에 대해 두 모델의 스칼라 유사도 차이를 제곱해 평균한다. 대칭성을 이용해 대각선을 포함한 한쪽 삼각 영역만 합산할 경우, 대각항은 한 번, 비대각항은 두 번 더한 뒤 $N_s^2$로 나누면 같은 값을 얻는다. 관계 행렬 하나를 직접 만들 때 내적 계산량은 $O(N_s^2C_f)$이고, 결과 저장 공간은 $O(N_s^2)$다.

## 현재 프레임의 인스턴스 경계로 이동 흔적 걸러내기

완료 라벨은 기준 프레임과 그 뒤의 연속 프레임을 한 좌표계에 모아 단일 스캔의 관측 빈틈을 보완한다. $L_t^s$는 $t$번째 프레임의 분할 라벨이고, $T$는 결합하는 프레임 수다. $T_{t+k\to t}$는 $t+k$번째 프레임에서 라벨이 붙은 점의 좌표를 $t$번째 프레임의 좌표계로 옮긴다.

$$
L_t^c=\operatorname{concat}\!\left[
L_t^s;\,
T_{t+1\to t}L_{t+1}^s;\,
\ldots;\,
T_{t+T-1\to t}L_{t+T-1}^s
\right].
\tag{3}
$$

프레임의 좌표계가 맞춰져도 자동차나 보행자의 위치는 시점마다 달라진다. 결합된 완료 라벨에는 같은 물체가 여러 곳을 동시에 점유한 것처럼 흔적이 남는다. SCPNet은 기준 프레임의 팬옵틱 분할(panoptic segmentation) 라벨에서 인스턴스 ID를 가져와 이동 물체가 포함된 클래스별로 그 흔적을 걸러낸다.

Algorithm 1은 기준 프레임의 점 좌표, 의미 클래스, 팬옵틱 인스턴스 ID가 점 단위로 대응한다는 조건에서 적용한다. 복셀 좌표는 완료 라벨과 같은 격자에서 비교한다.

```text
이동 물체가 포함된 각 클래스에 대해:
    후보 = 완료 라벨에서 해당 클래스가 붙은 복셀 집합
    ID = 기준 프레임에서 해당 클래스에 속하는 점의 인스턴스 ID

    ID가 없으면:
        후보 전체의 라벨을 미라벨(unlabeled) 값으로 변경
        다음 클래스로 이동

    후보가 비어 있으면:
        다음 클래스로 이동

    클래스 점 = 기준 프레임에서 해당 클래스에 속하는 점의 좌표
    클래스 점을 복셀 좌표로 변환
    복셀 좌표를 대응하는 인스턴스 ID별로 묶음
    유지 영역 = 각 인스턴스의 축별 경계로 만든 상자들의 합집합
    후보에서 유지 영역을 뺀 복셀의 라벨을 미라벨 값으로 변경
```

상자 안에 있는 후보의 라벨은 유지된다. 따라서 보정 결과는 기준 프레임에서 관측된 인스턴스와 그 축 정렬 경계에 의존한다.

![원본 완료 라벨과 이동 물체의 흔적을 보정한 완료 라벨](/assets/img/posts/scpnet-semantic-scene-completion-on-point-cloud/figure5.jpg){: w="700" }
_그림 5. 위는 원본 라벨, 아래는 기준 프레임의 인스턴스 경계를 적용한 완료 라벨이다. 노란 타원은 자동차와 보행자의 이동 흔적이 남았던 영역을 표시한다._

## SemanticKITTI와 SemanticPOSS의 의미·점유 성능

학생의 학습 목적에는 복셀별 클래스 예측을 위한 교차 엔트로피(cross-entropy), 교집합 대 합집합 비율(intersection over union, IoU)의 대리 손실인 Lovász-Softmax, 교사와 학생의 복셀 간 관계를 맞추는 DSKD가 들어간다.

$$
\mathcal{L}=\mathcal{L}_{\mathrm{ce}}
+\alpha\mathcal{L}_{\mathrm{lovasz}}
+\beta\mathcal{L}_{\mathrm{dskd}}.
\tag{4}
$$

손실 가중치는 $\alpha=1$, $\beta=3{,}000$이다. 저자들은 Adam으로 30에폭을 학습했고 초기 학습률을 0.0015, 그래디언트 노름 클리핑 기준을 10으로 설정했다. 완료 라벨과 출력의 공간 크기는 $256\times256\times32$이며, 라벨이 정의된 범위 밖의 점은 입력에서 걸러낸다.

SemanticKITTI는 이동 상태가 다른 클래스를 합치고 점이 매우 적은 클래스를 제외한 19개 클래스를 학습과 평가에 사용한다. 저자들은 학습 세트에서 먼저 모델을 학습한 뒤 학습·검증 세트로 미세 조정하고 테스트 예측을 서버에 제출했다. SemanticPOSS 데이터셋 전체는 2,988프레임이며, 평가에는 11개 클래스가 쓰인다. 논문은 SemanticPOSS에 보행자나 탑승자 같은 이동 물체가 더 많다고 설명한다.

주 지표인 mIoU는 의미 클래스별 IoU를 평균한 값이다. 원문 표의 `completion`은 의미 범주를 무시한 점유 IoU다. SemanticKITTI 테스트 서버는 원본 완료 라벨을 사용한다(표 1). SemanticPOSS 검증 결과는 보정된 완료 라벨을 기준으로 한다(표 2).

| 데이터셋과 평가 라벨 | 모델 | mIoU (%) | 점유 IoU (%) |
|---|---|---:|---:|
| SemanticKITTI 테스트 · 원본 | UDNet | 19.5 | 59.4 |
| SemanticKITTI 테스트 · 원본 | S3CNet | 29.5 | 45.6 |
| SemanticKITTI 테스트 · 원본 | SCPNet · 1프레임 | 36.7 | 56.1 |
| SemanticKITTI 테스트 · 원본 | SCPNet · 4프레임 | 47.5 | 68.5 |
| SemanticPOSS 검증 · 보정 | JS3C-Net | 22.7 | 58.1 |
| SemanticPOSS 검증 · 보정 | SCPNet · 1프레임 | 26.3 | 56.3 |
| SemanticPOSS 검증 · 보정 | SCPNet · 4프레임 | 33.6 | 60.7 |

SemanticKITTI에서 단일 프레임 SCPNet의 mIoU는 S3CNet보다 7.2%p 높았다. 클래스별로는 SCPNet이 자동차와 도로에서 앞섰고, S3CNet은 자전거와 보행자에서 앞섰다. 점유 IoU는 UDNet이 단일 프레임 SCPNet보다 높았다. 저자들이 보고한 SemanticKITTI 장면 완성 챌린지 1위는 2022년 11월 12일 00:00 태평양 시간 기준이다.

SemanticPOSS에서 단일 프레임 SCPNet은 JS3C-Net보다 mIoU가 3.6%p 높았고 점유 IoU는 1.8%p 낮았다. 보행자 IoU는 SCPNet 9.2%, JS3C-Net 18.9%였다. 두 벤치마크의 4프레임 SCPNet 점수는 추론 시 네 프레임을 입력한 결과다.

SemanticKITTI 검증 세트의 정성 비교에서 저자들은 단일 프레임 SCPNet이 JS3C-Net보다 도로와 식생, 가느다란 기둥을 더 잘 복원한 사례를 제시한다.

![SemanticKITTI 검증 장면의 JS3C-Net과 SCPNet 예측 및 정답 비교](/assets/img/posts/scpnet-semantic-scene-completion-on-point-cloud/figure6.jpg){: w="800" }
_그림 6. 왼쪽부터 JS3C-Net, 단일 프레임 SCPNet, 4프레임 SCPNet, 정답 라벨이다. 붉은 타원은 예측 오차가 큰 영역을 표시한다._

## 다운샘플링과 증류 목표에 따른 검증 mIoU

SemanticKITTI 검증 세트에서 저자들은 JS3C-Net에 완성 모듈을 추가하는 실험과 SCPNet의 완성 모듈에 다운샘플링을 넣는 실험을 수행했다. 다운샘플링을 넣은 구성에서는 mIoU가 4.1%p 낮아졌다.

| 논문 표 6의 실험 | 구성 | mIoU (%) |
|---|---|---:|
| (a) 완성 모듈 | JS3C-Net | 24.0 |
| (a) 완성 모듈 | JS3C-Net + SCPNet 완성 모듈 | 30.8 |
| (c) 다운샘플링 | SCPNet · 다운샘플링 없음 | 37.2 |
| (c) 다운샘플링 | SCPNet · 다운샘플링 적용 | 33.1 |

같은 검증 세트의 증류 비교에서 저자들은 GPU 메모리 사용량에 비해 이득이 작았던 PVKD의 점 단위 출력 및 점 간 친화도 증류 항을 제외했다.

| 논문 표 4의 증류 목표 | mIoU (%) |
|---|---:|
| 증류 없음 | 34.4 |
| 기본 KD · 소프트 로짓 | 33.8 |
| FitNets · 교사 특징 모방 | 33.8 |
| PKT · 관계의 확률분포 | 34.6 |
| PVKD · 복셀 출력과 복셀 간 친화도 | 36.2 |
| NST · 특징 분포 간 최대 평균 불일치 | 36.3 |
| DSKD · 좌표를 맞춘 복셀 쌍의 유사도 | 37.2 |

DSKD는 증류를 사용하지 않은 기준보다 2.8%p 높았고, 기본 KD와 FitNets는 각각 0.6%p 낮았다. 표 6(b)에서도 DSKD 적용 전후의 mIoU는 같은 값이다.

## 이동 물체 라벨 보정의 클래스별 편차와 분할 전이

논문의 표 5는 SemanticKITTI 검증 세트에서 원본 완료 라벨 조건과 보정 완료 라벨 조건을 비교한다.

| 지표 또는 클래스 | 원본 라벨 조건 (%) | 보정 라벨 조건 (%) |
|---|---:|---:|
| mIoU | 37.2 | 40.8 |
| 점유 IoU | 49.9 | 52.1 |
| 자동차 | 50.5 | 58.6 |
| 보행자 | 19.4 | 43.9 |
| 자전거 탑승자 | 19.9 | 46.0 |
| 오토바이 탑승자 | 0.2 | 17.8 |
| 트럭 | 58.4 | 54.2 |
| 기타 지면 | 20.2 | 7.7 |

보정 라벨 조건에서 mIoU는 3.6%p 높았다. 보행자와 탑승자의 IoU는 크게 증가했고 트럭과 기타 지면의 IoU는 낮아졌다. 학습 라벨 보정만의 효과를 분리하려면 평가 라벨을 고정한 비교가 필요하다.

장면 완성에서 학습한 가중치의 전이는 별도의 라이다 의미 분할 실험에서 확인했다. 저자들은 SCPNet의 분할 모듈 가중치로 Cylinder3D를 초기화한 뒤 SemanticKITTI의 의미 분할을 학습했다. 기본 Cylinder3D와 비교해 테스트 mIoU가 2.6%p 높았다.

| 논문 표 3의 의미 분할 모델 | mIoU (%) | 자동차 IoU (%) |
|---|---:|---:|
| Cylinder3D | 68.9 | 97.1 |
| C3D + SCPNet | 71.5 | 97.5 |

표 3의 지연 시간 열은 Cylinder3D와 C3D + SCPNet에 걸친 한 셀에 170 ms를 표시한다.
