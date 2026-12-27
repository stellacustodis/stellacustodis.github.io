---
title: "PointRWKV: Efficient RWKV-Like Model for Hierarchical Point Cloud Learning"
seo_title: "PointRWKV 논문 리뷰: RWKV로 점군을 효율적으로 학습하기"
date: 2026-11-25 13:18:27 +0900
permalink: /posts/pointrwkv-efficient-rwkv-like-model-for-hierarch/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, rwkv, graph-neural-network, self-supervised-learning]
description: "PointRWKV는 다중 스케일 점군의 전역 문맥을 양방향 RWKV로 집계하고, 고정 반경 그래프로 국소 형상을 학습한다. 분류와 부위 분할에서 보고한 정확도와 연산량을 비교한다."
related: [point-transformer-v3-simpler-faster-stronger, mamba, dynamic-graph-cnn-for-learning-on-point-clouds, masked-autoencoders-are-scalable-vision-learners]
paper:
  authors: "Qingdong He, Jiangning Zhang, Jinlong Peng, Haoyang He, Xiangtai Li, Yabiao Wang, Chengjie Wang"
  venue: "AAAI 2025"
  institutions: ["Tencent", "Zhejiang University", "Nanyang Technological University"]
  code: "https://hithqd.github.io/projects/PointRWKV/"
---

## 점군 시퀀스의 전역 문맥과 국소 형상

점군(point cloud)에서 물체 전체의 형상을 파악하려면 멀리 떨어진 패치의 관계를 읽어야 하고, 점마다 부위 레이블을 붙이려면 가까운 이웃의 배치를 구분해야 한다. PointNet과 PointNet++는 다층 퍼셉트론(MLP)으로 점군을 처리했고, 후속 연구는 그래프나 어텐션(attention)으로 점 사이의 관계를 모델링했다. Point-MAE는 트랜스포머와 마스킹을 결합해 레이블 없이 점군 표현을 학습한다. 모든 토큰 쌍의 어텐션 점수를 계산하고 저장하면, 계산량과 점수 행렬의 크기는 패치 토큰 수의 제곱에 비례한다.

PointMamba 계열은 상태 공간 모델(state-space model, SSM)로 점군을 처리하기 위해 입력에 순서를 부여한다. 논문이 지적한 한계는 단방향 상태 갱신에서 한 토큰이 참조할 수 있는 문맥이 그 순서에 제약된다는 점이다. PointRWKV는 시퀀스 길이에 대해 선형 계산을 목표로 RWKV를 도입하고, 각 토큰이 양쪽 문맥을 볼 수 있도록 전역 집계의 범위를 확장한다. 좌표상 가까운 점의 관계는 별도 그래프에서 집계한다.

## 거친 스케일에서 선택한 영역을 세밀한 스케일로 역투영한다

입력은 점 $$N$$개의 3차원 좌표를 담은 $$P\in\mathbb{R}^{N\times3}$$이다. 사전학습의 다중 스케일 마스킹은 원본 점군에서 시작해 최원점 샘플링(FPS)과 $$k$$-최근접 이웃($$k$$-NN) 그룹화를 반복한다. 점 수가 가장 적은 스케일에서 시드 일부를 무작위로 가린 뒤, 가시 시드에 연결된 $$k$$개 이웃의 인덱스를 따라 더 세밀한 스케일의 가시 위치를 정한다. 각 스케일의 가시 영역은 이렇게 같은 시드 선택에서 비롯된다.

경량 PointNet으로 각 스케일의 국소 패치를 임베딩하고 위치 인코딩을 더하면 초기 토큰 시퀀스 $$E_0\in\mathbb{R}^{T\times C}$$를 얻는다. 여기서 $$T$$는 토큰 수, $$C$$는 토큰당 채널 수다. 인코더는 PRWKV 블록을 쌓고 얕은 층과 깊은 층 사이에 긴 스킵 연결을 둔다. 각 블록에서는 전역 집계와 채널 혼합을 맡는 통합 특징 변조(integrative feature modulation, IFM) 분기와 국소 그래프 병합(local graph-based merging, LGM) 분기가 같은 입력을 병렬로 처리한다. 블록은 두 분기의 출력을 이어 붙여 다음 층으로 보낸다.

![계층형 PointRWKV와 PRWKV 블록의 두 분기](/assets/img/posts/pointrwkv-efficient-rwkv-like-model-for-hierarch/figure3.png){: w="700" }
_그림 3. 왼쪽은 다중 스케일 패치의 처리 흐름, 오른쪽은 전역 특징 변조와 국소 그래프 병합을 결합하는 블록이다._

## 채널별 토큰 이동과 입력 의존적 전역 집계

공간 혼합(spatial mixing)은 블록 입력에 LayerNorm을 먼저 적용한다. 정규화한 토큰을 $$X$$라 하면, 양방향 이차 확장(bidirectional quadratic expansion, BQE)은 식 (2)처럼 현재 위치의 특징에 이웃 위치에서 가져온 채널을 더한다. 인덱스 $$\ell\in\{R,K,V,G,w\}$$는 BQE가 쓰이는 경로를, $$\mu_\ell$$은 이웃 성분의 채널별 기여를 조절하는 학습 벡터를 나타낸다.

$$
\begin{aligned}
\mathrm{BQE}_{\ell}(X)&=X+(1-\mu_\ell)X^\star,\\
X^\star&=\mathrm{Concat}(X_1,X_2,X_3,X_4).
\end{aligned}
$$

원문의 위치 인덱스 $$b,n$$을 기준으로 처음 두 채널 구간은 각각 $$b-1$$과 $$b+1$$에서, 나머지 두 구간은 각각 $$n-1$$과 $$n+1$$에서 가져온다. 원문처럼 네 구간을 같은 폭으로 나누려면 $$C$$가 4의 배수여야 한다. 패치의 배치 순서가 바뀌면 같은 인덱스 이동으로 참조하는 토큰도 달라진다. 식 (1)은 각 경로에 BQE와 선형 투영을 적용해 다중 헤드 벡터 $$R_S,K_S,V_S,G_S$$를 만든다. $$\mathbf W_q^S$$는 경로별 투영 행렬이다.

$$
q_S=\mathrm{BQE}_q(X)\mathbf W_q^S,\qquad q\in\{R,K,V,G\}.
$$

키 $$K_S$$와 값 $$V_S$$는 헤드별 행렬 상태를 사용하는 양방향 전역 집계 Bi-WKV의 입력이다. 감쇠 $$w$$는 입력에 따라 달라지고, 채널별 학습 가중치 $$u$$는 현재 토큰의 기여를 조절한다. 논문은 전역 집계 범위를 현재 위치에서 시퀀스의 끝까지 확장해 각 토큰이 앞뒤 문맥을 참조하도록 한다.

식 (5)에서는 $$R_S$$로 전역 집계 결과 $$wkv$$를 변조한 뒤 정규화하고, $$G_S$$로 정규화된 특징에 게이트를 적용한다. 마지막 선형층 $$\mathbf W_O^S$$는 이어 붙인 헤드 출력을 투영한다. $$\sigma$$는 SiLU, $$\otimes$$는 원소별 곱이다.

$$
O_S=
\mathrm{Concat}\!\left(
\sigma(G_S)\otimes\mathrm{LayerNorm}(R_S\otimes wkv)
\right)\mathbf W_O^S.
$$

이어지는 채널 혼합(channel mixing)에서는 다시 사전 LayerNorm을 적용하고, 식 (6)의 BQE와 두 선형 투영으로 $$R_C,K_C$$를 만든다. 식 (7)에서 $$K_C$$는 제곱 ReLU와 $$\mathbf W_V^C$$를 거치는 특징 경로를, $$R_C$$는 그 특징을 조절하는 게이트 경로를 맡는다. $$\mathbf W_O^C$$는 두 경로를 결합한 결과를 투영한다.

$$
O_C=
\left(
\sigma(R_C)\otimes
\bigl(\mathrm{SquaredReLU}(K_C)\mathbf W_V^C\bigr)
\right)\mathbf W_O^C.
$$

## 반경 그래프에서 중심점 특징으로 상대 좌표를 보정한다

국소 분기는 좌표가 $$x_i\in\mathbb{R}^3$$인 점 $$p_i$$를 정점으로 사용한다. 두 점의 유클리드 거리가 고정 반경 $$r$$보다 짧을 때 간선 집합 $$E$$에 두 점을 연결한다. 논문은 셀 리스트(cell list)의 이웃 탐색 비용을 $$O(cN)$$으로 제시한다. 여기서 $$c$$는 반경 안의 최대 이웃 수다.

식 (8)은 반복 $$t$$에서 이웃 정점 $$j$$의 특징 $$v_j^t$$와 상대 좌표 $$x_j-x_i$$를 간선 함수 $$f^t$$에 입력한다. 집계 함수 $$\varrho$$가 중심점 $$i$$에 연결된 간선 특징을 모으면, 갱신 함수 $$g^t$$가 그 결과와 현재 중심점 특징 $$v_i^t$$로 다음 특징을 계산한다. 이웃과 간선을 고정한 채 중심점만 $$\delta$$만큼 옮기면, 연결된 모든 간선의 좌표 입력에 $$-\delta$$가 더해진다.

그래프 안정화기(graph stabilizer, GS)는 이런 국소 이동의 영향을 줄이기 위해 식 (9)에서 중심점 특징으로 좌표 오프셋 $$\Delta x_i^t$$를 계산한다. 한 중심점의 오프셋은 그 점에 연결된 이웃들의 상대 좌표에 공통으로 더해진다.

$$
\begin{aligned}
\Delta x_i^t &= h^t(v_i^t),\\
v_i^{t+1} &= g^t\!\left(
  \varrho\!\left(f^t(x_j-x_i+\Delta x_i^t,\ v_j^t)\mid(i,j)\in E\right),
  v_i^t
\right).
\end{aligned}
$$

좌표 항을 $$x_j-(x_i-\Delta x_i^t)$$로 묶으면, 오프셋이 간선 특징을 계산할 때 기준으로 삼는 중심 좌표를 옮긴다는 것을 볼 수 있다. 논문은 $$h^t,f^t,g^t$$를 각각 MLP로 구현하고 $$g^t$$에 잔차 연결을 둔다. 식 (9)는 중심점과 이웃 특징을 모두 같은 반복 $$t$$의 상태에서 읽어 다음 반복의 특징을 계산한다.

## ScanObjectNN·ModelNet40 분류와 ShapeNetPart 부위 분할

저자들은 ShapeNet 학습 세트에서 자기지도 사전학습한 모델을 실내 환경에서 수집한 ScanObjectNN과 합성 CAD 모델로 구성된 ModelNet40의 물체 분류에 평가했다. 표 1에서 ScanObjectNN의 세 열은 각각 전체 정확도(overall accuracy, OA)이며, ModelNet40은 OA와 평균 정확도(mAcc)를 함께 보고한다. PointRWKV 결과는 평가 시 투표(voting) 적용 여부에 따라 두 행으로 제시된다.

| 방법 | ScanObjectNN OBJ-BG OA (%) ↑ | OBJ-ONLY OA (%) ↑ | PB-T50-RS OA (%) ↑ | ModelNet40 OA (%) ↑ | ModelNet40 mAcc (%) ↑ | 파라미터 (백만) ↓ | FLOPs (십억) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| PointNet++ | 82.3 | 84.3 | 77.9 | 90.7 | — | 1.5 | 1.7 |
| Point-M2AE | 91.22 | 88.81 | 86.43 | 94.0 | — | 15.3 | 3.6 |
| PointMamba | 90.71 | 88.47 | 84.87 | 93.6 | — | 12.3 | 3.6 |
| Mamba3D | 95.18 | 92.60 | 88.97 | 95.1 | — | 16.9 | 3.9 |
| PointRWKV, 투표 미적용 | 96.01 | 95.62 | 93.05 | 96.16 | 92.25 | 10.6 | 2.1 |
| PointRWKV, 투표 적용 | 97.52 | 96.58 | 93.63 | 96.89 | 93.08 | 10.6 | 2.1 |

_표 1. ScanObjectNN과 ModelNet40 물체 분류의 주요 비교 결과._

PointRWKV는 투표를 적용하기 전에도 ScanObjectNN의 세 변형과 ModelNet40 OA에서 표의 Mamba3D 결과를 앞섰다. PB-T50-RS에서 PointRWKV에 투표를 적용하면 Mamba3D와의 격차는 4.66%p였다. 보고된 분류 연산량은 Mamba3D의 3.9 GFLOPs 대비 2.1 GFLOPs로 약 46.2% 적었다. PointNet++는 파라미터 수 1.5M와 1.7 GFLOPs로 분류 비용이 더 낮았고, 표에 보고된 분류 정확도도 PointRWKV보다 낮았다.

ShapeNetPart에서는 점마다 부위 레이블을 예측한다. 표 3의 클래스 mIoU(Cls. mIoU)와 인스턴스 mIoU(Inst. mIoU)는 교집합 대 합집합 비율을 각각 클래스 단위와 인스턴스 단위로 평균한 값이다.

| 방법 | Cls. mIoU (%) ↑ | Inst. mIoU (%) ↑ | 파라미터 (백만) ↓ | FLOPs (십억) ↓ |
|---|---:|---:|---:|---:|
| Point-M2AE | 84.86 | 86.51 | — | — |
| PCM | 85.6 | 87.1 | 34.2 | 45.0 |
| PointMamba | 84.42 | 86.0 | 17.4 | 14.3 |
| Mamba3D | 84.1 | 85.7 | 21.9 | 9.5 |
| PointRWKV | 89.87 | 90.26 | 15.2 | 6.5 |

_표 3. ShapeNetPart 부위 분할의 주요 비교 결과._

두 mIoU 지표에서 기존 비교군 중 가장 높은 PCM과 비교하면 PointRWKV의 이득은 클래스 기준 4.27%p, 인스턴스 기준 3.16%p다. 분할에서 보고된 연산량은 6.5 GFLOPs로, 같은 과제의 Mamba3D 9.5 GFLOPs보다 낮다.

![ShapeNetPart 정답과 PointRWKV의 부위 분할 예시](/assets/img/posts/pointrwkv-efficient-rwkv-like-model-for-hierarch/figure4.png){: w="700" }
_그림 4. 윗줄은 ShapeNetPart 정답, 아랫줄은 PointRWKV 예측이다._

패치 시퀀스를 늘린 별도 실험에서는 PointRWKV의 GFLOPs가 시퀀스 길이에 따라 선형으로 증가하는 양상을 보였다. 이 비교의 지표는 연산량이다. 반경 그래프의 이웃 탐색은 점 수 $$N$$과 최대 이웃 수 $$c$$에 함께 의존하므로, 점군의 밀도가 달라지면 같은 점 수에서도 탐색 비용이 달라질 수 있다.

## ModelNet40에서 클래스당 10개 또는 20개로 미세조정한다

소수 표본(few-shot) 분류의 $$n$$-way, $$m$$-shot 설정은 클래스 $$n$$개를 무작위로 고르고 클래스마다 표본 $$m$$개를 뽑는다. 표 2는 ModelNet40에서 투표 없이 독립 실험 10회를 수행한 정확도의 평균과 표준편차다.

| 방법 | 5-way 10-shot (%) | 5-way 20-shot (%) | 10-way 10-shot (%) | 10-way 20-shot (%) |
|---|---:|---:|---:|---:|
| Point-M2AE | 96.8 ± 1.8 | 98.3 ± 1.4 | 92.3 ± 4.5 | 95.0 ± 3.0 |
| Mamba3D | 96.4 ± 2.2 | 98.2 ± 1.2 | 92.4 ± 4.1 | 95.2 ± 2.9 |
| PointRWKV | 97.9 ± 1.2 | 99.2 ± 0.6 | 94.8 ± 2.8 | 96.7 ± 2.6 |

_표 2. ModelNet40 소수 표본 분류의 주요 비교 결과._

PointRWKV는 네 설정 모두에서 비교 모델보다 평균 정확도가 높았다. 10-way 10-shot에서 기존 비교군 중 평균이 가장 높았던 Mamba3D와의 차이는 2.4%p였고, 표준편차는 Mamba3D의 4.1%에서 PointRWKV의 2.8%로 줄었다.

## 그래프 안정화, 갱신 횟수, 점군 스케일의 영향

구성 요소 비교의 기준 모델은 단일 스케일 1,024점을 사용한다. 표 4는 BQE, 양방향 어텐션, 다중 스케일, 국소 그래프 병합을 순서대로 추가하고 마지막 단계에서 그래프 안정화기를 적용한 결과다.

| 누적 구성 | OA (%) ↑ | mAcc (%) ↑ |
|---|---:|---:|
| 기준 모델 | 89.6 | 88.3 |
| BQE 추가 | 90.4 | 89.0 |
| 양방향 어텐션 추가 | 91.6 | 90.2 |
| 다중 스케일 추가 | 92.8 | 90.6 |
| 안정화기 없는 LGM 추가 | 93.0 | 91.1 |
| LGM에 안정화기 추가 | 93.6 | 91.7 |

_표 4. PRWKV 구성 요소의 누적 추가 비교._

앞 단계의 구성을 유지한 상태에서 다중 스케일을 적용하자 OA가 1.2%p 올랐다. 이어 안정화기 없는 그래프 분기를 붙였을 때는 0.2%p, 그 분기에 중심점 오프셋을 도입했을 때는 0.6%p가 더 올랐다.

| 그래프 반복 횟수 | OA (%) ↑ | mAcc (%) ↑ |
|---:|---:|---:|
| 0 | 91.2 | 90.5 |
| 1 | 92.1 | 91.2 |
| 2 | 92.4 | 91.4 |
| 3 | 92.5 | 91.7 |
| 4 | 92.3 | 91.5 |

_표 5. 국소 그래프 갱신 반복 횟수 비교._

한 번 이상 갱신한 설정은 모두 0회보다 OA와 mAcc가 높았다. 시험한 횟수 중 3회에서 두 지표가 모두 가장 높았고, 4회에서는 두 지표가 내려갔다.

| 스케일별 점 수 | OA (%) ↑ | mAcc (%) ↑ |
|---|---:|---:|
| 512 | 90.3 | 88.9 |
| 1,024 | 89.6 | 88.3 |
| 2,048 | 90.2 | 89.5 |
| 4,096 | 89.7 | 88.8 |
| 512·1,024·2,048 | 92.8 | 91.6 |
| 1,024·2,048·4,096 | 91.5 | 90.1 |

_표 6. 단일 스케일과 다중 스케일 조합 비교._

두 다중 스케일 조합은 모두 단일 스케일의 최고 OA인 90.3%를 넘었다. 세 스케일을 함께 쓴 두 설정에서는 각 스케일의 점 수가 더 적은 512·1,024·2,048 조합이 OA와 mAcc 모두에서 앞섰다.
