---
title: "VisHall3D: Monocular Semantic Scene Completion from Reconstructing the Visible Regions to Hallucinating the Invisible Regions"
seo_title: "VisHall3D 논문 리뷰: 보이는 영역부터 채우는 단안 3D 장면 완성"
date: 2026-11-25 18:12:45 +0900
permalink: /posts/vishall3d-monocular-semantic-scene-completion-fr/
categories:
  - AI
  - Paper Review
tags: [paper-review, semantic-scene-completion, monocular-vision, voxel-occupancy, masked-autoencoder]
description: "VisHall3D는 단일 RGB 이미지에서 가시 영역의 점유를 먼저 예측하고, 그 결과와 정련된 특징을 이용해 전체 3차원 장면을 완성한다. 시각 경계의 거리 인코딩과 OcclusionMAE의 이웃값 교란이 점유 IoU와 의미 mIoU에 미치는 영향을 살펴본다."
related: [disentangling-instance-and-scene-contexts-for-3d, vlscene-vision-language-guidance-distillation-fo, masked-autoencoders-are-scalable-vision-learners, soap-vision-centric-3d-semantic-scene-completion]
paper:
  authors: "Haoang Lu, Yuanqi Su*, Xiaoning Zhang, Longjun Gao, Yu Xue, Le Wang"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["Xi'an Jiaotong University"]
  code: "https://github.com/luang321/vishall3d"
---

## 한 장의 이미지가 가리키는 표면과 그 뒤의 복셀

단안 의미 장면 완성(monocular semantic scene completion, SSC)은 RGB 이미지 한 장에서 3차원 복셀의 점유 여부와 의미 클래스를 예측한다. 정답 격자는 보통 인접한 여러 LiDAR 프레임을 누적해 만들기 때문에 현재 이미지에서 가려진 곳과 카메라 시야 밖의 복셀도 포함할 수 있다. 카메라에 드러난 표면에는 대응하는 픽셀이 있고, 관측되지 않은 영역의 점유와 클래스는 장면 문맥으로 추론해야 한다.

VisHall3D는 두 예측을 한 과정에서 처리하면 가시·비가시 영역의 특징이 얽히고(feature entanglement), 복원한 구조가 서로 어긋날 수 있다(geometric inconsistency)는 문제에서 출발한다. VisFrontierNet은 추정 깊이로 가시 범위를 정해 그 안의 점유를 예측한다. OcclusionMAE는 이 점유 예측과 정련된 특징을 바탕으로 가림 뒤와 시야 밖을 포함한 전체 격자를 다시 예측한다.

![관측 표면과 시야 내 가림, 시야 밖 영역을 구분한 VisHall3D의 두 단계](/assets/img/posts/vishall3d-monocular-semantic-scene-completion-fr/figure1.jpg){: w="700" }
_그림 1. 검은색은 시야 밖 복셀, 어두운 음영은 시야 안에서 가려진 복셀을 나타낸다._

초기 SSC는 LiDAR나 깊이 영상에서 얻은 기하 정보를 입력으로 썼다. 카메라 기반 연구는 다중 시점과 스테레오를 거쳐 MonoScene의 단일 이미지 예측으로 범위를 넓혔다. 이후 NDC-Scene은 3차원 좌표 표현을 바꿨고, VoxFormer는 예측 깊이를 활용해 이미지 특징을 3차원으로 옮겼다. VisHall3D는 이 특징 변환에 가시 범위 판정을 결합해 첫 단계가 다룰 복셀을 제한한다.

![VisFrontierNet의 거리 인코딩과 특징 정련, OcclusionMAE의 장면 완성 구조](/assets/img/posts/vishall3d-monocular-semantic-scene-completion-fr/figure2.jpg){: w="800" }
_그림 2. VisFrontierNet (a)의 가시 복셀 예측과 정련된 3차원 특징이 OcclusionMAE (b)로 전달된다._

## VisFrontierNet의 가시 범위 판정과 표면 거리 인코딩

시각 경계(visual frontier)는 카메라에 직접 드러난 장면 표면에 해당한다. VisFrontierNet은 3차원 격자 $G$의 복셀 $v$를 카메라 좌표계로 변환한 뒤 이미지 평면에 투영한다. $\pi$는 이 변환과 투영을 나타내며, $(x_v,y_v)$는 영상 좌표, $d_v$는 카메라에서 본 복셀의 깊이다.

$$
(x_v,y_v,d_v)=\pi(v)
\tag{1}
$$

추정 깊이 맵 $D$는 영상 좌표마다 표면 깊이를 준다. 복셀이 영상 안에 투영되어 $D(x_v,y_v)$를 읽을 수 있으면, 논문은 다음 조건으로 가시 복셀 집합 $V$를 정한다.

$$
V:=\{v\mid v\in G,\ d_v<D(x_v,y_v)+\theta_d\}
\tag{2}
$$

식 (2)를 깊이 차이로 정리하면 $d_v-D(x_v,y_v)<\theta_d$다. 양의 완화 임계값 $\theta_d$는 깊이 추정 오차를 고려해 추정 표면 뒤에서도 깊이 차이가 임계값보다 작은 복셀을 허용한다. 추정 표면 앞의 빈 공간도 $V$에 들어갈 수 있다. 이 집합은 첫 단계가 점유 여부를 예측할 범위다.

![카메라 시점에서 본 추정 깊이와 가시 범위의 측면도](/assets/img/posts/vishall3d-monocular-semantic-scene-completion-fr/figure3.png){: w="700" }
_그림 3. 실선은 추정 표면을, (b)의 점선은 깊이 완화 임계값을 적용한 가시 판정 경계를 나타낸다._

픽셀마다 복셀 하나를 고르는 하드 리프팅(hard lifting)은 먼 영역에서 기하 특징이 희소해질 수 있다. VisFrontierNet은 같은 영상 좌표에서 복셀 깊이와 추정 표면 깊이의 차이 $dist_v=|d_v-D(x_v,y_v)|$를 구해, 절단된 부호 없는 거리 맵(truncated unsigned distance map) $D_u$를 계산한다.

$$
D_u=
\begin{cases}
2-2\sigma(\gamma\,dist_v), & dist_v<\theta,\\
0, & \text{그 외}.
\end{cases}
\tag{3}
$$

$\sigma$는 시그모이드 함수다. 논문은 감소율을 조절하는 $\gamma$를 10, 절단 경계 $\theta$를 1로 둔다. 추정 표면에서는 $dist_v=0$이고 $\sigma(0)=1/2$이므로 맵의 값은 1이다. 표면에서 멀어질수록 값이 줄고, $dist_v\geq\theta$이면 0으로 절단된다. 절댓값을 취하므로 추정 표면 앞뒤에서 깊이 차이의 크기가 같으면 같은 값이 나온다. $\theta_d$는 첫 단계에 포함할 복셀의 범위를, $\theta$는 거리 특징을 남길 범위를 제어한다.

![하드 리프팅과 부호 없는 거리 맵의 기하 표현 비교](/assets/img/posts/vishall3d-monocular-semantic-scene-completion-fr/figure4.jpg){: w="700" }
_그림 4. (a)는 하드 리프팅의 결과, (b)는 부호 없는 거리 맵으로 표현한 기하 정보다._

$D_u$는 3차원 합성곱을 거쳐 복셀별 기하 특징 $\mathrm{Enc}_g(v)$가 된다. 영상 특징 $F_{2D}$는 ResNet-50에서 추출한 여러 스케일의 특징을 MaskDINO의 넥(neck)으로 통합한 맵이다. 복셀 $v$를 영상에 투영해 얻은 바운딩 박스 $bbox_v$에서 관심 영역 풀링(RoI pooling)을 적용하고, 그 결과를 기하 특징과 결합해 초기 3차원 특징 $F_{3D,1}(v)$를 만든다.

$$
F_{3D,1}(v)=\mathrm{Enc}_g(v)\oplus\mathrm{RoI}(F_{2D},bbox_v)
\tag{4}
$$

특징 정련에는 픽셀마다 깊이 구간별 확률을 담은 $D_p$를 쓴다. 이 확률을 이용해 $F_{2D}$를 3차원으로 옮겨 이산화한 카메라 절두체(view frustum) 격자에 배치한다. 이어 3차원 변형 가능 어텐션(3D deformable attention)이 입력 특징에 따라 샘플링 위치와 수용 영역을 조절해 $F_{3D,2}$를 만든다.

$$
F_{3D,2}\leftarrow\mathrm{Deform3D}(F_{3D,1},F_{2D},D_p)
\tag{5}
$$

## OcclusionMAE의 이웃값 교란과 전체 격자 예측

OcclusionMAE는 가시 집합 $V$의 점유 예측 $O_V$를 입력으로 받는 잡음 제거 마스크 오토인코더(denoising masked autoencoder)다. 각 가시 복셀에 수평 방향 $R_h$와 깊이 방향 $R_d$로 지정된 범위 안에서 이웃 복셀의 값을 무작위로 할당한다. 두 범위는 복셀 단위다. 실험 격자는 수평·깊이 방향이 각각 256칸이고 수직 방향은 32칸이다. 논문은 이 해상도를 고려해 수평과 깊이 방향에만 교란을 적용한다. 저자들은 이 연산을 이웃의 기존 클래스 값을 이용해 점유 위치를 교란하는 방식으로 설명한다.

$$
\tilde{O}_V=\mathrm{AddNoise}(O_V,t(R_h,R_d))
\tag{6}
$$

$t$는 두 방향의 교란 범위로 정해지는 잡음 수준이다. 교란된 $\tilde{O}_V$를 패치 임베딩(patch embedding)과 3차원 합성곱으로 처리한 특징을 $F$라고 하면, 적응형 배치 정규화(adaptive batch normalization)는 복셀 위치의 특징 $F(v)$를 다음과 같이 변환한다.

$$
\mathrm{ada.BN}(F(v))=
\gamma\cdot\frac{F(v)-\mu}{\sqrt{\delta^2+\epsilon}}+\beta
\tag{7}
$$

$\mu$와 $\delta^2$는 $F$의 평균과 분산이며, $\epsilon$은 분모의 안정화 항이다. 잡음 수준 $t$에서 생성한 척도 $\gamma$와 오프셋 $\beta$를 써서 같은 정규화 특징에도 교란 범위에 따라 다른 변환을 적용한다. 식 (3)에서 같은 기호로 적은 $\gamma$는 거리 감쇠 계수다. 변환된 특징은 VisFrontierNet의 $F_{3D,2}$와 연결(concatenation)해 3차원 U-Net에 넣는다. U-Net은 가려진 영역, 시야 밖 영역, 첫 단계가 다룬 가시 복셀까지 포함한 전체 점유 격자를 출력한다.

학습에는 두 네트워크를 지도하는 클래스 빈도 가중 교차 엔트로피 $\mathcal L_{\mathrm{ce}}$를 사용한다. MonoScene에서 착안한 장면-클래스 친화도 손실(scene-class affinity loss) $\mathcal L_{\mathrm{geo}}$와 $\mathcal L_{\mathrm{sem}}$은 각각 점유 기하와 의미 예측의 재현율, 정밀도, 특이도를 제약한다. 깊이 손실 $\mathcal L_d$는 깊이 확률 분포 $D_p$와 깊이 맵 $D$가 일관되도록 학습을 유도한다.

## SemanticKITTI와 SSCBench-KITTI-360의 점유·의미 점수

두 벤치마크는 $51.2\,\mathrm{m}\times51.2\,\mathrm{m}\times6.4\,\mathrm{m}$ 범위를 한 변이 $0.2\,\mathrm{m}$인 복셀로 나눈 $256\times256\times32$ 격자를 사용한다. 학습·검증·테스트 샘플 수는 SemanticKITTI가 각각 3,834·815·3,992개, SSCBench-KITTI-360이 8,487·1,812·2,566개다. 논문은 깊이 예측에 MobileStereoNet을 사용하고 VisHall3D를 단안 단일 프레임 방식으로 평가한다. 점유 IoU는 예측과 정답의 점유 복셀 집합이 얼마나 겹치는지 나타내며, mIoU는 의미 클래스별 IoU를 평균한 값이다.

| 테스트셋 | 방법 | 입력 조건 | 점유 IoU (%) ↑ | mIoU (%) ↑ |
|---|---|---|---:|---:|
| SemanticKITTI 비공개 테스트 | StereoScene | 스테레오 | 43.34 | 15.36 |
| SemanticKITTI 비공개 테스트 | HTCL | 단안 시계열 | 44.23 | 17.09 |
| SemanticKITTI 비공개 테스트 | DepthSSC | 단안 단일 프레임 | 44.58 | 13.11 |
| SemanticKITTI 비공개 테스트 | CGFormer | 단안 단일 프레임 | 44.41 | 16.63 |
| SemanticKITTI 비공개 테스트 | VisHall3D | 단안 단일 프레임 | 46.50 | 17.46 |
| SSCBench-KITTI-360 테스트 | SSCNet | LiDAR | 53.58 | 16.95 |
| SSCBench-KITTI-360 테스트 | LMSCNet | LiDAR | 47.35 | 13.65 |
| SSCBench-KITTI-360 테스트 | CGFormer | 단안 카메라 | 48.07 | 20.05 |
| SSCBench-KITTI-360 테스트 | VisHall3D | 단안 단일 프레임 | 49.12 | 20.95 |

SemanticKITTI의 Table 1에서 VisHall3D는 각 지표에 수치가 보고된 단안 단일 프레임 비교군 가운데 가장 높은 점수를 기록했다. 스테레오 방식의 StereoScene과 단안 시계열 방식의 HTCL보다도 두 지표에서 높았다. CGFormer와 비교하면 트럭 IoU는 7.50% 대 4.30%로 높았고, 자전거 IoU는 2.90% 대 3.70%로 낮았다.

SSCBench-KITTI-360의 Table 2에서 VisHall3D의 mIoU는 CGFormer보다 0.90%p 높았다. 점유 IoU에서는 LiDAR 기반 SSCNet이 VisHall3D보다 높았다.

SemanticKITTI의 정성 비교에서 저자들은 전경 물체에 가려진 영역이 MonoScene보다 더 완전하게 복원된 사례를 제시한다. 세 번째 장면에서는 VisHall3D의 예측에도 주도로와 교차하는 도로의 일부가 나타난다.

![SemanticKITTI에서 VisHall3D와 MonoScene의 예측을 정답 격자와 나란히 비교](/assets/img/posts/vishall3d-monocular-semantic-scene-completion-fr/figure5.jpg){: w="800" }
_그림 5. 왼쪽부터 입력 이미지, MonoScene의 예측, VisHall3D의 예측, 정답 격자다._

## VisFrontierNet과 OcclusionMAE의 구성별 효과

SemanticKITTI 검증셋의 Table 4는 백본과 넥을 유지하면서 픽셀당 복셀 하나를 할당하고 3차원 U-Net으로 예측하는 기준 모델에서 출발한다. 이후 행은 거리 인코딩을 사용하는 VisFrontierNet을 적용하고, OcclusionMAE와 3차원 특징 정련, 잡음 제거를 순서대로 추가한 결과다.

| 구성 | 점유 IoU (%) ↑ | mIoU (%) ↑ | 파라미터 (M) | 메모리 (M) |
|---|---:|---:|---:|---:|
| 하드 리프팅 기준 모델 | 42.11 | 14.56 | 57.2 | 15,260 |
| VisFrontierNet, 특징 정련 미적용 | **46.44** | 15.11 | 74.3 | 17,349 |
| + OcclusionMAE, 잡음 제거 미적용 | 46.38 | 15.99 | 86.7 | 18,746 |
| + 3차원 특징 정련 | 45.88 | 16.59 | 125.5 | 21,246 |
| + 잡음 제거 | 46.14 | **17.06** | 127.8 | 22,597 |

하드 리프팅에서 특징 정련을 적용하지 않은 VisFrontierNet으로 바꾸자 점유 IoU가 4.33%p 올라 표에서 가장 높은 46.44%를 기록했다. OcclusionMAE와 특징 정련을 차례로 더한 두 변경에서는 각각 mIoU가 오르고 점유 IoU가 내려갔다. 마지막 잡음 제거를 추가하자 직전 설정보다 두 지표가 높아졌고, mIoU는 표에서 가장 높은 17.06%에 도달했다.

## 미터로 정한 가시 여유와 복셀로 정한 교란 범위

SemanticKITTI 검증셋의 Table 5에서는 영상 내 투영 여부만 검사하는 기준 설정에 비해 추정 깊이로 시야 내 가림까지 판정한 네 설정 모두에서 두 점수가 높았다. 식 (2)에서 같은 $D$에 대해 $\theta_d$를 늘리면 가시로 판정할 수 있는 깊이 범위가 넓어진다. 시험한 값 중 두 점수는 $3.5\,\mathrm{m}$에서 가장 높았고, 범위를 $4.5\,\mathrm{m}$까지 넓힌 설정에서는 함께 낮아졌다.

| 비가시 영역 판정 | $\theta_d$ (m) | 점유 IoU (%) ↑ | mIoU (%) ↑ |
|---|---:|---:|---:|
| 시야 밖만 확인 | — | 43.98 | 15.89 |
| 시야 밖과 시야 내 가림 확인 | 1.5 | 45.87 | 16.65 |
| 시야 밖과 시야 내 가림 확인 | 2.5 | 45.83 | 16.92 |
| 시야 밖과 시야 내 가림 확인 | 3.5 | **46.14** | **17.06** |
| 시야 밖과 시야 내 가림 확인 | 4.5 | 45.94 | 16.95 |

Table 6은 $\theta_d=2.5\,\mathrm{m}$로 고정하고 OcclusionMAE의 잡음 범위를 바꾼 실험이다. 표에서 두 지표의 최고값은 모두 깊이 교란이 3복셀인 설정에서 나왔다. 수평 교란이 0복셀일 때는 mIoU가, 1복셀일 때는 점유 IoU가 가장 높았다.

| $R_h$ (복셀) | $R_d$ (복셀) | 점유 IoU (%) ↑ | mIoU (%) ↑ |
|---:|---:|---:|---:|
| 0 | 0 | 46.03 | 16.32 |
| 0 | 2 | 45.92 | 16.79 |
| 0 | 3 | 45.83 | **16.92** |
| 0 | 4 | 45.73 | 16.66 |
| 1 | 3 | **46.19** | 16.52 |
| 1 | 4 | 46.12 | 16.69 |

두 벤치마크는 같은 크기의 복셀을 쓰는 실외 주행 장면이다. 복셀 크기가 달라지면 $R_h$와 $R_d$를 같은 값으로 설정해도 교란의 물리적 범위가 바뀐다.

## 동일 조건에서 비교한 실행 시간과 메모리

논문이 Table 3에서 동일 조건으로 비교한 세 모델 중 VisHall3D는 실행 시간이 가장 짧고 메모리 사용량이 가장 컸다. 파라미터 수는 CGFormer와 비슷했다.

| 모델 | 파라미터 (M) ↓ | 메모리 (M) ↓ | 실행 시간 (초) ↓ |
|---|---:|---:|---:|
| MonoScene | 149.5 | 19,041 | 0.49 |
| CGFormer | 122.4 | 19,330 | 0.41 |
| VisHall3D | 127.8 | 22,597 | 0.34 |
