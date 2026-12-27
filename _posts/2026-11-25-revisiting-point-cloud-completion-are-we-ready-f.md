---
title: "Revisiting Point Cloud Completion: Are We Ready For The Real-World?"
seo_title: "RealPC 논문 리뷰: 점군 완성 모델은 실제 환경에서도 통할까"
date: 2026-11-25 14:32:12 +0900
permalink: /posts/revisiting-point-cloud-completion-are-we-ready-f/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, shape-completion, persistent-homology, topological-data-analysis]
description: "실제 철도 스캔으로 구축한 RealPC에서 기존 점군 완성 모델을 평가하고, 연결 성분의 위상 정보와 정답 표면에서 샘플링한 대리 골격이 복원에 어떻게 쓰이는지 살펴본다."
related: [parametric-point-cloud-completion-for-polygonal, pcdreamer-point-cloud-completion-through-multi-v]
paper:
  authors: "Stuti Pathak, Prashant Kumar, Dheeraj Baiju, Nicholus Mboga, Gunther Steenackers, Rudi Penne"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["University of Antwerp", "IIT Delhi", "BITS Pilani", "GIM"]
  code: "https://github.com/stutipathak5/Point-Cloud-Completion"
---

## 철도 장면에서 완전·부분 점군 쌍을 만드는 과정

포인트 클라우드 완성(point cloud completion)은 부분 관측에서 물체의 전체 3차원 형태를 복원하는 문제다. 실제 스캔에서는 가려진 영역을 복원하면서 관측 영역 안의 불균일한 점 밀도와 잡음도 다뤄야 한다. 이 논문은 철도 시설물 스캔으로 구축한 RealPC에서 기존 모델을 평가하고, 복원 과정에 물체의 전역 연결 구조를 반영하는 두 가지 학습 방식을 실험한다.

PCN, MVP, ShapeNet 계열의 완성 벤치마크는 CAD 모델에서 형태를 샘플링한다. 논문이 검토한 실제 장면 데이터에서는 부분 관측에 대응하는 완전한 물체 점군을 확보하기 어려워 지도학습 쌍을 구성하기 까다롭다. RealPC는 공개 철도 장면 데이터셋 네 개에서 주석이 붙은 구조물 점을 모으고, 계층적 밀도 기반 군집화(HDBSCAN)로 개별 물체를 분리한다. 사람이 완전한 구조물로 선별한 점군을 정답(ground truth)으로 삼고, 기하 형태를 기준으로 분류한 21개 범주에서 약 4만 쌍을 구성했다.

| 부분 입력의 유형 | 정답 점군에 적용하는 연산 |
|---|---|
| 영역 결손 | 임의의 시점에서 가장 먼 점 $N$개를 제거한다. 여러 시점과 $N$값을 사용한다. |
| 비균일 희소화 | 임의 시점까지 거리의 세제곱에 비례하거나 반비례하는 확률을 점마다 부여하고 $N$개를 뽑는다. 여러 시점과 $N$값을 사용한다. |
| 균일 희소화 | 정답 점군에서 $N$개를 무작위로 뽑는다. 여러 $N$값을 사용한다. |

부분 입력에는 여러 센서에서 얻은 정답 스캔의 특성과 가공 과정에서 생긴 결손 또는 희소화가 함께 반영된다.

## 연결 성분과 고리가 유지되는 거리 범위

지속 호몰로지(persistent homology, PH)는 거리 기준을 바꾸면서 점군의 연결 구조를 추적한다. 각 점을 정점으로 두고 반지름 $\alpha\ge 0$인 이웃 구를 생각한다. 두 점 사이의 거리가 $2\alpha$ 이하이면 두 구가 만나므로 간선을 추가한다. $\alpha$가 커질 때 기존 정점과 간선을 유지하면서 새 간선과 삼각형을 더하면, 작은 복합체가 큰 복합체에 포함되는 여과(filtration)가 구성된다.

0차 호몰로지 $H_0$는 연결 성분을 추적한다. 두 성분을 잇는 간선이 생기면 한 성분이 다른 성분에 합쳐진다. 1차 호몰로지 $H_1$은 고리를 추적한다. 네 점이 직사각형의 가장자리를 이루면 고리가 생기고, 내부가 삼각형으로 채워지면 그 고리는 사라진다. 특징이 나타난 척도를 $b$, 사라진 척도를 $d$라 하면 지속성 도표(persistence diagram)의 한 점은 $(b,d)$로 표시된다. $d-b$가 클수록 그 특징은 더 넓은 거리 범위에 걸쳐 유지되며, 도표의 대각선에서 더 멀리 놓인다.

![거리 기준에 따라 바뀌는 복합체와 지속성 도표](/assets/img/posts/revisiting-point-cloud-completion-are-we-ready-f/figure2.png){: w="800" }
_그림 2. (a)~(c)는 거리 기준을 늘리는 여과 과정이고, (d)는 발생과 소멸 척도를 기록한 지속성 도표다._

논문의 표 1은 위상 특징의 평균 지속성과 함께 점 배치의 두 특성을 측정한다. 비균일성은 한 점군에서 점마다 구한 최근접 이웃 거리의 표준편차다. 잡음 지표는 각 점의 $k$개 최근접 이웃에 선형회귀로 평면을 맞춘 뒤, 점과 그 평면 사이의 수직 거리를 점군 전체에서 평균한 값이다. 아래 표는 데이터셋마다 전체 클래스를 집계한 평균 열을 옮겼다. 모든 지표의 표기 배율은 $\times 10^{-4}$다.

| 데이터셋 | 잡음 | 비균일성 | $H_0$ 평균 지속성 | $H_1$ 평균 지속성 |
|---|---:|---:|---:|---:|
| PCN | 12.2 | 19.7 | 86.0 | 37.5 |
| MVP | 41.4 | 16.0 | 185.5 | 41.2 |
| ShapeNet-34 | 21.5 | 29.1 | 92.7 | 38.7 |
| ShapeNet-55 | 23.7 | 31.8 | 101.3 | 41.0 |
| RealPC | 113.7 | 173.8 | 345.2 | 155.5 |

RealPC에서는 최근접 이웃 거리의 편차와 국소 평면까지의 거리가 모두 더 컸고, 연결 성분과 고리의 평균 지속성도 더 높았다. 논문의 그림 1(b)는 철도 구조물 한 점군의 지속성 도표에서 대각선과 떨어진 특징이 여럿 나타나는 사례를 보여준다.

## RealPC에서 커진 완성·재구성 오차

논문의 표 4에서 동일 모델의 평균 챔퍼 거리(Chamfer distance, CD) L1 보고값은 모두 PCN보다 RealPC에서 컸다. RealPC에서 SeedFormer는 표 4의 가장 낮은 평균 CD-L1과 CD-L2를 기록했고, 보고된 F점수(F-score) 가운데 가장 높았다. 아래는 원문의 집계 열을 옮긴 표다. SnowflakeNet의 일부 클래스별 값과 F점수, SVDFormer의 클래스별 값은 원문에서 대시로 표시돼 있다.

| 모델 | RealPC 평균 CD-L1 | RealPC 평균 CD-L2 | RealPC F점수 | PCN 평균 CD-L1 |
|---|---:|---:|---:|---:|
| ODGNet | 119 | 111 | 0.004 | 6 |
| PoinTr | 114 | 58 | 0.022 | 8 |
| AdaPoinTr | 69 | 26 | 0.031 | 7 |
| FoldingNet | 167 | 127 | 0.013 | 14 |
| PCN | 143 | 92 | 0.005 | 10 |
| TopNet | 341 | 1103 | 0.009 | 12 |
| SnowflakeNet | 60 | 72 | — | 7 |
| GRNet | 84 | 27 | 0.019 | 9 |
| AnchorFormer | 72 | 28 | 0.033 | 7 |
| SeedFormer | 51 | 21 | 0.167 | 7 |
| SVDFormer | 84 | 38 | 0.145 | 7 |

표 2는 비신경망 처리 결과를 원래 점군과 비교해 클래스 전체에서 평균한다. 단순화에는 WLOP(Weighted Locally Optimal Projection)를 써 점 수를 0.3배로 줄였고, 표면 재구성은 알파 형상(alpha shape)의 $\alpha=0.05,0.1,0.15$에서 얻은 거리도 평균했다. 업샘플링은 점 수를 2배로 늘렸다. 표 3의 오른쪽은 신경망 모델의 재구성 결과다. 아래 거리의 표기 배율은 모두 $\times 10^{-3}$이다.

| 원문 표 | 작업 또는 모델 | 지표 | ShapeNet | RealPC |
|---|---|---|---:|---:|
| 표 2 | WLOP 단순화 | CD | 0.522 | 8.817 |
| 표 2 | 알파 형상 표면 재구성 | 하우스도르프 거리(Hausdorff distance) | 68.198 | 494.591 |
| 표 2 | 업샘플링 | CD | 0.043 | 0.838 |
| 표 3 오른쪽 | FoldingNet 재구성 | CD | 5 | 27 |
| 표 3 오른쪽 | DGCNN 재구성 | CD | 49 | 58 |
| 표 3 오른쪽 | SnowflakeNet 재구성 | CD | 19 | 23 |

여섯 비교에서 RealPC의 거리가 모두 더 컸다. 표 3의 왼쪽은 확산 모델 LION의 형태 생성 실험이다. 생성 표본과 검증 집합의 분포 유사도를 1-NNA로 평가하며, 표본 사이의 거리로 CD와 어스 무버 거리(Earth Mover Distance, EMD)를 각각 사용했다.

## TopODGNet은 디코더 시드의 연결 구조를 제약한다

TopODGNet은 ODGNet의 디코더에서 저수준·중간 수준·전역 특징에 대응하는 시드 점군(seed point cloud)을 꺼낸다. 시드에 들어 있는 점 수는 256~1,024개다. 논문의 계산 경로에서는 비에토리스–립스 복합체(Vietoris–Rips complex)를 구성한 뒤 지속성을 구하며, 점 수가 늘수록 복합체를 이루는 심플렉스 수가 빠르게 늘어난다. 희소한 중간 시드에 0차 PH 손실을 적용해 계산 부담을 줄이면서 연결 구조를 제약한다. 업샘플링한 완성 출력에는 CD 손실을 적용한다.

시드에서 얻은 0차 특징의 발생·소멸 척도를 $(b_i,d_i)$로 쓰자. 논문의 식 (1)은 아래와 같이 $b_i-d_i$를 합산하는 형태로 인쇄돼 있다.

$$
\operatorname{TopoLoss}
= \sum_{i=0}^{n} \mathbf{1}\{i>k\}(b_i-d_i)
= \sum_{i=k+1}^{n} (b_i-d_i)
\tag{1}
$$

$n$은 합의 마지막 인덱스이고, 지시함수 $\mathbf{1}\{i>k\}$는 인덱스가 기준 $k$보다 큰 쌍만 합에 포함한다. 저자는 부분 입력이 여러 성분으로 나뉠 때 $k\ge 2$로 두어 여러 골격(backbone)이 각 부분을 담당하도록 설계했다. 식에 인쇄된 항의 부호는 앞서 본 지속성의 길이 $d_i-b_i$와 반대다. 논문은 지속성의 합을 최소화한다고 설명하므로, 실제 최적화 방향을 해석하려면 구현에서 적용한 부호를 확인해야 한다. 골격은 학습 중인 시드에서 나오므로 초기에는 잡음이 많고 학습이 진행되면서 선명해진다.

## BOSHNet은 정답 표면에서 학습용 골격을 샘플링한다

BOSHNet은 정답 점군의 표면에서 희소도가 다른 점군을 직접 뽑아 0차 PH 골격의 대리 입력으로 쓴다. 이 방식은 골격을 얻는 데 드는 복합체 구성과 지속성 계산을 생략하며, 학습 초기부터 모델에 골격을 제공한다.

$n$개 학습 쌍에서 $c_i$와 $p_i$는 각각 $i$번째 정답 점군과 부분 점군이다. $\operatorname{BOSH}(c_i,j)$는 정답 표면에서 뽑은 $j$번째 대리 골격이고, $k$는 정답 하나에서 뽑는 골격 수다. 완성 모델 $\operatorname{Net}$의 출력과 정답 사이의 거리는 CD를 계산하는 $M$으로 측정한다.

$$
\sum_{i=1}^{n}\sum_{j=1}^{k}
M\bigl(\operatorname{Net}(\operatorname{BOSH}(c_i,j)),c_i\bigr)
+
\sum_{i=1}^{n}
M\bigl(\operatorname{Net}(p_i),c_i\bigr)
\tag{2}
$$

한 학습 쌍에서 첫째 합에는 서로 다른 희소도의 골격 입력에 대한 거리 항 $k$개가 들어가고, 둘째 합에는 부분 입력에 대한 거리 항 하나가 들어간다. 두 경로는 같은 정답 $c_i$를 복원하도록 학습한다. 새 부분 점군을 완성하는 경로는 식의 $\operatorname{Net}(p_i)$에 해당한다.

## 위상 손실과 대리 골격의 CD-L1·CD-L2 결과

표 5는 RealPC에서 ODGNet 기반 시드에 0차 위상 제약을 추가한 TopODGNet과 정답 표면의 대리 골격을 추가 학습 입력으로 사용하는 BOSHNet을 비교한다. TopODGNet은 ODGNet보다 두 거리 값이 모두 낮았다. 표 5의 네 모델 가운데 CD-L2는 BOSHNet이, CD-L1은 SnowflakeNet이 가장 낮았다.

| 모델 | CD-L1 | CD-L2 |
|---|---:|---:|
| ODGNet | 119 | 111 |
| TopODGNet | 103 | 80 |
| SnowflakeNet | 60 | 72 |
| BOSHNet | 69 | 5.4 |

논문의 그림 9에서는 두 ODGNet 계열 출력에 잡음이 남아 있고, TopODGNet이 구조물 상부가 좁아지는 윤곽을 정답에 더 가깝게 복원했다. 논문은 0차 PH 사전정보를 KITTI의 장면 완성과 재구성에도 적용해 평가했으며, 해당 실험은 보충자료에 설명한다.
