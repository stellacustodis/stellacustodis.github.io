---
title: "GenPC: Zero-shot Point Cloud Completion via 3D Generative Priors"
seo_title: "GenPC 논문 리뷰: 3D 생성 모델로 하는 제로샷 점군 완성"
date: 2026-11-24 16:41:58 +0900
permalink: /posts/genpc-zero-shot-point-cloud-completion-via-3d-ge/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, 3d-generation, zero-shot, depth-conditioning]
description: "GenPC는 부분 점군에서 얻은 깊이와 텍스트를 조건으로 RGB 이미지를 생성하고, 사전학습된 3D 생성 모델이 만든 형상을 관측 점군에 정합해 누락 영역을 채운다."
related: [3d-point-cloud-generation-via-autoregressive-up, eagle-contextual-point-cloud-generation-via-adap]
paper:
  authors: "An Li, Zhe Zhu, Mingqiang Wei"
  venue: "CVPR 2025"
  presentation: "Poster"
  institutions: ["Nanjing University of Aeronautics and Astronautics"]
  code: "https://github.com/liannuaa/GenPC"
---

## SDS-Complete의 테스트 시점 최적화와 GenPC의 3D 초기 형상

실제 스캔에서는 가려진 표면과 센서 해상도의 한계 때문에 물체의 일부만 점군(point cloud)으로 남는다. PoinTr와 SnowflakeNet 같은 학습 기반 완성 모델은 학습 데이터에서 익힌 형상 패턴을 이용한다. 학습 때 본 의자 범주라도 합성 데이터와 실제 스캔의 관측 조건이 다르면 성능이 떨어질 수 있다.

SDS-Complete는 부분 점군에 부호 거리 함수(signed distance function, SDF)를 맞추고, 점수 증류 샘플링(score distillation sampling, SDS)으로 사전학습된 2D 확산 모델의 정보를 이용해 누락 영역을 최적화한다. 이 제로샷(zero-shot) 접근은 입력마다 3D 표현을 처음부터 최적화하는 비용이 든다.

GenPC는 부분 점군의 깊이와 텍스트 프롬프트를 조건으로 RGB 이미지를 생성한 뒤, 사전학습된 이미지 기반 3D 생성 모델에 넣어 완성 후보를 얻는다. LRM과 InstantMesh로 대표되는 순전파(feed-forward) 모델이 단일 이미지에서 3D 형상을 예측하는 능력을 완성에 활용하는 방식이다. SVDFormer와 GeoFormer에서도 부분 점군을 깊이 이미지로 투영한다. GenPC에서 깊이는 RGB 생성을 거쳐 스캔의 형상 정보를 사전학습된 3D 생성 모델에 전달한다. 생성한 형상을 관측 점군에 정합하고 겹치는 생성점을 제거하면 융합 결과를 바로 사용할 수 있다. SDS로 추가 정제할 때도 이 결과에서 시작한다.

![부분 점군과 텍스트 프롬프트에서 RGB와 3D 후보를 생성하고 관측 점군과 융합하는 GenPC 구조](/assets/img/posts/genpc-zero-shot-point-cloud-completion-via-3d-ge/figure2.jpg){: w="800" }
_그림 2. 깊이 프롬프팅(Depth Prompting)이 3D 생성 모델에 넣을 이미지를 만들고, 기하 보존 융합(Geometric Preserving Fusion)이 생성 형상을 관측 점군에 맞춘다._

## 볼록 껍질로 스캔 시점을 골라 깊이 조건 RGB 만들기

입력은 $N$개의 3차원 점으로 이루어진 부분 점군 $P_{\mathrm{in}}$과 그 물체를 설명하는 텍스트 프롬프트 $T_{\mathrm{in}}$이다. 초기 깊이 맵의 투영 방향은 숨은 점 제거(hidden point removal) 방식으로 추정한다. 점군 주위에 후보 카메라 $V_1,\ldots,V_M$을 균일하게 배치하고, 각 카메라에서 $P_{\mathrm{in}}$에 구면 반전(spherical flip)을 적용한다. 반전된 점들과 카메라 위치를 포함하는 볼록 껍질(convex hull)을 구한 뒤, 껍질 위에 놓인 반전 점을 가시점으로 센다. 가시점이 가장 많은 후보를 스캔 시점 $V_{\mathrm{scan}}$으로 고른다.

$V_{\mathrm{scan}}$에서 점군을 투영해 초기 깊이 맵 $D_{\mathrm{raw}}$를 만든다. 점군이 희소하면 투영에도 빈 픽셀이 많다. 더 큰 픽셀 크기로 얻은 투영으로 마스크 범위를 잡고, 사전학습된 2D 인페인팅(inpainting) 확산 모델로 마스크가 지정한 빈 영역을 채워 깊이 맵 $D_c$를 얻는다. 깊이 조건 ControlNet은 $D_c$와 $T_{\mathrm{in}}$을 받아 RGB 이미지 $I_{\mathrm{gen}}$을 생성한다. 이 이미지는 3D 생성 모델의 입력이면서 관측 점군에 입힐 RGB의 출처이기도 하다.

![시점별 가시점을 세고 선택한 시점에서 깊이를 투영한 뒤 RGB 이미지를 만드는 과정](/assets/img/posts/genpc-zero-shot-point-cloud-completion-via-3d-ge/figure3.png){: w="700" }
_그림 3. 오른쪽 예시에서 실제 스캔 시점 쪽의 볼록 껍질에는 반대 시점의 껍질보다 많은 점이 놓인다._

## XYZ와 RGB 거리로 스케일을 골라 생성점 합치기

이미지 기반 3D 생성 모델이 만든 형상을 $P_{\mathrm{gen}}$, 입력 점군에 $I_{\mathrm{gen}}$의 RGB를 입힌 결과를 $P_{\mathrm{partial}}$이라 한다. 동적 스케일 조정(Dynamic Scale Adaptation)은 두 점군을 $[-0.5,0.5]$ 범위로 정규화한 뒤, 생성 점군의 스케일을 바꿔 가며 반복 최근접점(iterative closest point, ICP) 정합을 수행한다. 논문의 스케일 선택 목적식은 다음과 같다.

$$
\arg\min_{s\in[0.8,1.2]}
\left(
\alpha\,CD_{\mathrm{XYZ}}(P_{\mathrm{partial}},s\cdot P_{\mathrm{gen}})
+
\beta\,CD_{\mathrm{RGB}}(P_{\mathrm{partial}},s\cdot P_{\mathrm{gen}})
\right).
$$

$s$는 생성 점군의 좌표에 곱하는 스케일이다. $CD_{\mathrm{XYZ}}$는 좌표의 유클리드 거리를 쓰는 챔퍼 거리(Chamfer Distance, CD)로 두 점군의 공간적 일치를 평가한다. $CD_{\mathrm{RGB}}$는 색의 일치를 평가한다. 생성 이미지에서 가져온 색은 물체의 서로 다른 부분을 구분하는 단서로 쓰이며, $\alpha$와 $\beta$가 두 항의 비중을 조절한다.

스케일은 $0.1$ 간격으로 탐색하며, 결합 점수는 후보별 ICP 정합 결과에서 계산한다. 논문의 실행 순서를 의사코드로 풀면 다음과 같다.

```text
for s in [0.8, 0.9, 1.0, 1.1, 1.2]:
    aligned[s] ← P_gen의 좌표를 s배 한 뒤 P_partial에 ICP 정합
    score[s] ← 정합된 점군과 P_partial 사이의 XYZ·RGB 결합 거리

best ← score가 최소인 정합 결과
P_miss ← best에서 P_partial에 인접한 생성점을 제거한 점군
P_all ← P_partial과 P_miss를 합친 점군
```

겹침 제거는 생성점에 적용하므로, 관측 영역과 생성 영역이 만나는 곳에서도 $P_{\mathrm{partial}}$의 점은 $P_{\mathrm{all}}$에 남는다.

## 관측점의 가우시안을 고정하고 누락 영역을 정제하기

추가 정제(Refining)를 적용할 경우, $P_{\mathrm{all}}$의 관측 영역과 누락 영역에서 각각 3D 가우시안(3D Gaussian) $G_{\mathrm{partial}}$과 $G_{\mathrm{miss}}$를 초기화한다. 관측 영역의 좌표, 색, 스케일, 불투명도는 고정한다. 누락 영역에서는 메시 표면에서 균일하게 샘플링한 점의 가우시안 스케일을 고정하고, 불투명도를 $1$로 유지한다. 색은 낮은 학습률로 조정하고, 좌표를 주요 최적화 대상으로 삼는다.

스캔 시점 $V_{\mathrm{scan}}$에서 $G_{\mathrm{partial}}$만 렌더링해 참조 RGB $I_{\mathrm{optim}}$과 참조 깊이 $D_{\mathrm{optim}}$을 얻는다. 정제 중에는 두 영역을 합친 $G_{\mathrm{all}}$을 무작위 시점에서 렌더링한다. 스캔 시점의 참조 RGB와 상대 카메라 자세를 이용해 새 시점 합성 모델 Zero123에서 SDS 신호를 얻고, 그 신호로 $G_{\mathrm{miss}}$를 보정한다.

관측점의 좌표가 고정돼 있어도 누락 영역의 가우시안이 스캔 시점에서 보이는 색과 깊이를 바꿀 수 있다. 그래서 반복 $i$마다 $G_{\mathrm{all}}$을 스캔 시점에서도 렌더링해 RGB $I_{\mathrm{optim}}^i$와 깊이 $D_{\mathrm{optim}}^i$를 얻는다. 보존 손실은 이 결과를 관측 영역만 렌더링한 참조와 비교한다.

$$
L_{\mathrm{Presv}} =
w_1\,\operatorname{MSE}(I_{\mathrm{optim}}, I_{\mathrm{optim}}^i)
+
w_2\,\operatorname{MSE}(D_{\mathrm{optim}}, D_{\mathrm{optim}}^i).
$$

$w_1$과 $w_2$는 RGB와 깊이의 평균제곱오차(mean squared error, MSE) 비중을 조절한다.

![동적 스케일 조정으로 융합한 뒤 선택적으로 누락 영역의 가우시안을 정제하는 과정](/assets/img/posts/genpc-zero-shot-point-cloud-completion-via-3d-ge/figure4.jpg){: w="800" }
_그림 4. 오른쪽의 선택적 정제 단계에서는 같은 스캔 시점에서 전체 가우시안과 관측 영역만을 각각 렌더링해 비교한다._

## Redwood 평균 개선과 ScanNet 범주별 비교

Redwood에서는 단일 시점 스캔을 입력으로, 여러 프레임을 합친 점군을 정답으로 사용했다. 합성 데이터로 학습한 비교 모델의 입력 조건에 맞춰 점군을 $[-0.5,0.5]$로 정규화하고 고도각을 $0^\circ$로 맞췄다. ScanNet에서는 RGB-D 스캔에서 추출한 테이블과 의자를 범주별로 16개씩 평가했다. 정량 비교에는 최원점 샘플링(farthest point sampling, FPS)으로 Redwood에서 16,384점, ScanNet에서 2,048점을 뽑았다. 정량 결과 표의 $\ell_1$ CD와 지구 이동 거리(Earth Mover’s Distance, EMD)는 모두 원래 값의 100배이며 낮을수록 좋다.

| Redwood 비교 방법 | 평균 CD | 평균 EMD |
|---|---:|---:|
| PoinTr | 2.89 | 5.24 |
| SnowflakeNet | 2.96 | 5.64 |
| AdaPoinTr | 4.45 | 6.19 |
| SDS-Complete | 2.72 | 4.06 |
| GenPC · 정제 생략(변형 F) | 1.98 | 3.16 |
| GenPC · 정제 포함 | 1.74 | 2.88 |

정제까지 적용한 GenPC의 Redwood 평균 CD와 EMD는 SDS-Complete보다 각각 약 36%, 29% 낮았다. 정제 생략형도 표 1의 비교군보다 두 평균이 낮았다. 개별 사례인 Off-Can의 EMD는 SDS-Complete가 4.36, 정제 생략형이 4.62였고, 정제 포함형은 4.36이었다.

논문 그림 1의 의자 예시에는 처리 시간이 SDS-Complete 40시간, GenPC 1분으로 표시돼 있다. GenPC에서 융합 결과를 바로 반환하는 변형 F는 반복 렌더링과 정제에 드는 계산을 생략한다.

![Redwood에서 입력 점군, 정답 점군과 각 방법의 완성 형상을 비교한 결과](/assets/img/posts/genpc-zero-shot-point-cloud-completion-via-3d-ge/figure5.jpg){: w="700" }
_그림 5. Redwood의 부분 입력과 정답 점군을 각 방법의 완성 결과와 나란히 배치한 비교다._

| ScanNet 범주 | SnowflakeNet CD / EMD | AdaPoinTr CD / EMD | GenPC CD / EMD |
|---|---:|---:|---:|
| 테이블 | 1.80 / 4.78 | 2.34 / 6.12 | 1.67 / 3.86 |
| 의자 | 1.68 / 3.76 | 2.07 / 3.09 | 1.57 / 3.24 |

ScanNet에서 GenPC는 테이블과 의자 모두 CD가 가장 낮았다. 테이블의 EMD는 GenPC가 가장 낮았고, 의자의 EMD는 AdaPoinTr가 3.09로 GenPC의 3.24보다 낮았다.

## KITTI 차량 스캔에서 관측 크기에 맞춘 완성

KITTI의 희소 라이다(LiDAR) 스캔은 정성적으로 평가했다. 그림 7의 차량 사례에서 AdaPoinTr의 완성 점군은 부분 입력보다 작게 나타났고, 동적 스케일 조정을 적용한 GenPC의 결과는 입력 스케일을 따랐다.

![KITTI 차량에서 부분 입력과 AdaPoinTr 및 GenPC의 완성 점군을 겹쳐 비교한 결과](/assets/img/posts/genpc-zero-shot-point-cloud-completion-via-3d-ge/figure7.jpg){: w="700" }
_그림 7. 아래쪽 오버레이에서 파란색은 부분 입력, 빨간색은 AdaPoinTr, 회색은 GenPC의 결과다._

## 희소 투영에서 커지는 인페인팅 효과와 3D 초기화의 역할

Redwood 구성 요소 제거 실험(ablation study)에서는 시점 선택, RGB 생성, 3D 초기화, 스케일 정합을 바꾼 변형을 비교했다.

| 변형 | Redwood CD | Redwood EMD |
|---|---:|---:|
| A · 가시점 기반 시점 선택을 거리 기반 추정으로 교체 | 2.44 | 3.79 |
| B · ControlNet을 빼고 복원 깊이를 3D 생성 모델에 직접 입력 | 4.31 | 6.80 |
| D · 생성 3D 형상을 가우시안 노이즈 점군으로 교체 | 4.65 | 6.13 |
| E · 스케일 탐색 없이 직접 정합 | 4.38 | 4.52 |

거리 기반 시점 추정(A)이 반대편 카메라를 선택한 사례에서는 깊이가 뒤집혀 생성 RGB의 의자 형태도 달라졌다. 복원 깊이를 3D 생성 모델에 직접 입력한 변형 B는 일부 사례에서 형태를 생성할 수 있었으나, 생성 형상에 색이 없어 후속 SDS 정제에 쓰기 어려웠다.

| 데이터셋 | 깊이 인페인팅 생략(C) CD / EMD | 전체 GenPC CD / EMD |
|---|---:|---:|
| Redwood | 2.23 / 3.60 | 1.74 / 2.88 |
| ScanNet | 3.57 / 6.10 | 1.62 / 3.55 |

깊이 인페인팅을 생략한 변형 C에서는 희소한 투영이 그대로 RGB 생성에 전달된다. 두 오차 모두 상대적으로 조밀한 Redwood보다 희소한 ScanNet에서 증가 폭이 컸다.

가우시안 노이즈에서 출발한 변형 D는 5,000회에 걸쳐 정제한 뒤에도 전체 GenPC보다 두 오차가 높았다. 이 실험에서 생성 모델의 초기 형상이 주는 이점은 정제 반복만으로 회복되지 않았다. 생성 형상을 사용한 변형 E에서도 크기 후보를 탐색하지 않고 직접 정합하면 전체 GenPC보다 두 오차가 커졌다.
