---
title: "Riemann-based Multi-scale Attention Reasoning Network for Text-3D Retrieval"
seo_title: "RMARN 논문 리뷰: 리만 기하를 이용한 텍스트-3D 검색"
date: 2026-11-25 15:10:41 +0900
permalink: /posts/riemann-based-multi-scale-attention-reasoning-ne/
categories:
  - AI
  - Paper Review
tags: [paper-review, text-3d-retrieval, point-cloud, riemannian-geometry, contrastive-learning]
description: "RMARN이 전역 코사인 유사도와 리만 기하에 기반한 토큰 쌍 점수를 결합하는 방식을 살펴본다. T3DR-HIT에서 특징 추출기와 모듈 구성에 따라 양방향 검색 모델의 집계 점수가 어떻게 달라지는지 비교한다."
related: [pointcloud-text-matching-benchmark-dataset-and-b]
paper:
  authors: "Wenrui Li, Wei Han, Yandu Chen, Yeyu Chai, Yidan Lu, Xingtao Wang, Xiaopeng Fan"
  venue: "AAAI 2025"
  institutions: ["Harbin Institute of Technology", "Harbin Institute of Technology Suzhou Research Institute", "Peng Cheng Laboratory"]
  code: "https://github.com/liwrui/RMARN"
---

## 장면 전체의 일치도와 토큰 쌍의 일치도

텍스트–3D 검색(text–3D retrieval)은 설명에 맞는 포인트 클라우드(point cloud, 이하 점군)를 찾거나 점군에 맞는 설명을 찾는 작업이다. 텍스트와 점군을 짝지은 데이터를 확보하기 어렵고, 점군은 불규칙한 구조를 갖는다. RMARN은 전역 풀링 유사도(Global Pooling Similarity, GPS)로 두 시퀀스의 요약 벡터를 비교하고, 리만 국소 유사도(Riemann Local Similarity, RLS)로 텍스트 토큰과 점군 토큰의 쌍을 비교한다. 장면 전체가 비슷한 후보를 비교할 때 국소 분기는 풀링 과정에서 사라질 수 있는 토큰별 대응을 점수에 반영한다.

RLS의 출발점은 서로 다른 위치에 놓인 벡터 쌍이 같은 코사인 유사도를 가질 수 있다는 관찰이다. 벡터 성분만으로 계산한 코사인 값은 각 벡터가 놓인 위치의 관계를 구별하지 못한다. 논문은 리만 기하(Riemannian geometry)에서 한 벡터를 상대 벡터의 위치로 옮긴 뒤 그 위치에서 비교하는 연산을 토큰 유사도 설계에 사용한다.

![실내 점군과 문장 속 표현을 연결한 유클리드 방식과 리만 기하의 벡터 비교 개념도](/assets/img/posts/riemann-based-multi-scale-attention-reasoning-ne/figure1.jpg){: w="700" }
_그림 1. 서로 다른 위치에 놓인 벡터를 비교할 때 다양체를 따라 이동하는 방식을 보여준다._

## CLIP과 PointNet의 특징을 정제하는 두 AFR

기본 구성은 사전 학습된 [CLIP](/posts/transferable-visual-models-from-natural-language/) 텍스트 인코더와 [PointNet](/posts/pointnet-deep-learning-on-point-sets-for-3d-clas/)으로 각 모달리티에서 특징을 뽑는다. 이어서 모달리티마다 적응형 특징 정제기(Adaptive Feature Refiner, AFR)를 적용한다. AFR의 출력은 텍스트의 경우 $\mathbf T\in\mathbb R^{s_T\times h_T}$, 점군의 경우 $\mathbf P\in\mathbb R^{s_P\times h_P}$이다. $s_T,s_P$는 각 시퀀스의 토큰 수이고 $h_T,h_P$는 토큰 하나의 특징 차원이다. GPS는 각 시퀀스를 토큰 축으로 평균 풀링하고, 두 요약 벡터의 정규화 내적인 코사인 유사도를 계산한다.

방법 절의 두 AFR은 각각 여섯 개의 자기 어텐션(self-attention) 인코더 층으로 구성된다. 한 모달리티에서 입력 토큰을 행으로 쌓은 배열을 $\mathbf X\in\mathbb R^{n\times d}$라고 하면, 식 (1)의 쿼리·키·값 투영 $\mathbf W_Q,\mathbf W_K,\mathbf W_V$는 각각 $d\times d_e$이다.

$$
\begin{aligned}
(\mathbf Q,\mathbf K,\mathbf V)
  &= (\mathbf X\mathbf W_Q,\mathbf X\mathbf W_K,\mathbf X\mathbf W_V),\\
\operatorname{Attention}(\mathbf Q,\mathbf K,\mathbf V)
  &= \operatorname{softmax}\!\left(
       \frac{\mathbf Q\mathbf K^\top}{\sqrt{d_e}}
     \right)\mathbf V.
\end{aligned}
$$

$\mathbf Q\mathbf K^\top$의 $n\times n$ 점수 배열에서 한 행은 쿼리 토큰 하나가 같은 시퀀스의 키를 비교한 결과다. $\sqrt{d_e}$로 스케일을 조절하고 키 축으로 소프트맥스를 적용하면, 해당 행의 가중치로 $\mathbf V$의 토큰 특징을 섞을 수 있다. 식 (2)의 순방향 신경망(feed-forward network, FFN)은 이렇게 섞인 토큰 표현에 두 선형 변환과 그 사이의 GELU를 적용한다. 식 (3)의 잔차 연결과 층 정규화는 어텐션과 FFN 각각에 붙는다.

## 텍스트 토큰을 점군 토큰의 위치로 옮기는 리만 어텐션

RLS는 텍스트와 점군 시퀀스를 다양체 위 두 장(field)의 표본으로 해석한다. 텍스트 토큰의 위치를 $P$, 점군 토큰의 위치를 $Q$라 하자. $\mathbf T_\mu^{(P)}$와 $\mathbf P_\gamma^{(Q)}$는 각 위치에서의 토큰 성분이다. 식 (4)는 연결 계수(connection coefficient) $\Gamma^\alpha_{\mu\gamma}$와 변위 성분 $dx^\gamma$를 사용해 텍스트 토큰을 $Q$에서 표현한다. 아래 식에서 반복되는 $\alpha,\gamma$는 해당 성분에 대해 합산한다.

$$
\mathbf T_\mu^{(P\to Q)}
=
\mathbf T_\mu^{(P)}
+
\Gamma^\alpha_{\mu\gamma}\mathbf T_\alpha^{(P)}dx^\gamma.
$$

첫 항은 텍스트 토큰의 원래 성분이고, 둘째 항은 변위에 따른 1차 보정이다. 식 (5)의 내적에서 두 토큰의 아래첨자를 공변 성분(covariant component)으로 읽으면, 윗첨자로 표기한 $g^{\mu\gamma}$는 $Q$의 역계량(inverse metric)이다. 두 토큰 성분을 역계량과 수축하면 스칼라 점수를 얻는다.

$$
\operatorname{sim}\bigl(\mathbf T^{(P\to Q)},\mathbf P^{(Q)}\bigr)
=
\sum_{\mu,\gamma} g^{\mu\gamma}
  \mathbf T_\mu^{(P\to Q)}\mathbf P_\gamma^{(Q)}.
$$

식 (7)은 위치에 따라 달라지는 결합을 토큰 특징의 쌍선형 항 $(At)^\top(Bp)$와 두 위치에만 의존하는 가산 항 $e^{(P,Q)}$의 합으로 근사한다. 여기서 $t\in\mathbb R^{h_T}$와 $p\in\mathbb R^{h_P}$는 각각 텍스트와 점군의 토큰 특징이다. 공통 투영 차원을 $r$이라 두면 $A$는 $r\times h_T$, $B$는 $r\times h_P$이다. 채널마다 같은 투영 행렬을 모든 위치 쌍에 사용하므로, 시퀀스별 투영을 한 번씩 계산한 뒤 행렬곱으로 모든 쌍의 점수를 얻을 수 있다.

```text
for each channel c:
    text_proj = T @ transpose(A[c])
    cloud_proj = P @ transpose(B[c])
    M[c] = text_proj @ transpose(cloud_proj) + position_scores[c]
```

`position_scores[c]`의 각 원소는 해당 텍스트 토큰과 점군 토큰의 위치 쌍에 대응한다. $k$개 채널을 쌓은 $\mathbf M$의 축은 채널, 텍스트 토큰, 점군 토큰 순이다. 전체 국소 점수 맵 $\mathbf M\in\mathbb R^{k\times s_T\times s_P}$을 저장하면 $ks_Ts_P$개의 점수가 필요하다.

## 희소 필터와 합성곱이 국소 점수를 모으는 방식

식 (8)의 합성곱 네트워크 $C$는 채널별 토큰 대응 점수를 모아 텍스트–점군 샘플 쌍의 국소 점수 하나를 만든다. 저랭크 필터(Low-Rank Filter, LRF)는 중복을 줄이기 위해 변환 계수의 희소성을 이용한다. 원문 그림 2에서는 텍스트와 점군의 리만 투영 뒤에 각각 LRF가 배치된다. 식 (9)–(11)은 다채널 국소 유사도 맵 $\mathbf M$을 입력으로 두고 필터와 합성곱의 관계를 설명한다. 복원 후보를 $x$, 계수를 변환하는 연산을 $D$라고 두면 식 (9)의 목적함수는 다음과 같다.

$$
\mathbf X
=
\operatorname*{arg\,min}_{x}
\left\{
  \|\mathbf M-x\|_F^2+\lambda\|Dx\|_1
\right\}.
$$

제곱 프로베니우스(Frobenius) 노름 항은 입력과 복원 후보의 차이에 벌점을 준다. $\ell_1$ 항은 변환 공간의 계수에 희소성을 유도하며, $\lambda$는 두 항의 상대적인 비중을 조절한다. 식 (10)의 연성 임계화(soft thresholding)는 절댓값이 임계값 이하인 계수를 0으로 보내고, 남은 계수의 크기도 임계값만큼 줄인다.

$D$가 직교 변환이면 식 (9)의 복원 오차는 변환 공간에서도 보존된다. $y$와 $z$를 각각 $Dx$와 $D\mathbf M$의 대응 원소로 놓으면 각 위치에서 $(y-z)^2+\lambda|y|$를 최소화하는 문제가 된다. $y=0$에서 최솟값을 얻는 조건은 $|2z|\le\lambda$이므로 식 (9)에 적힌 목적함수의 임계값은 $\lambda/2$이다. 식 (11)은 연성 임계화의 인수를 $\lambda$로 표기한다. 저자들은 변환 $D$와 임계화 이후의 합성 연산 $CD^{-1}$을 신경망으로 근사하는 방식을 제시한다. 합성곱을 거친 국소 점수는 GPS의 전역 점수와 함께 최종 유사도에 들어간다.

## 검색 방향에 따라 달라지는 소프트맥스 분모

식 (12)에서 $t,p$는 각각 하나의 텍스트와 하나의 점군 샘플이고, $f(t,p)$는 RMARN의 최종 유사도다. 대조 학습(contrastive learning) 목적함수는 정답 쌍이 두 검색 방향에서 얻는 로그 확률의 가중합을 최대화한다. $S$는 데이터셋에서 샘플링한 정답 쌍에 대한 기댓값이다.

$$
\mathcal L
=
-S\left(
  \alpha_1\log
  \frac{\exp\!\left(f(t,p)/\tau_1\right)}
       {\sum_{p'}\exp\!\left(f(t,p')/\tau_1\right)}
  +
  \alpha_2\log
  \frac{\exp\!\left(f(t,p)/\tau_2\right)}
       {\sum_{t'}\exp\!\left(f(t',p)/\tau_2\right)}
\right).
$$

첫 항은 텍스트 $t$를 고정하고 점군 후보 $p'$ 사이에서 정규화한다. 둘째 항은 점군 $p$를 고정하고 텍스트 후보 $t'$ 사이에서 정규화한다. 유사도 배열의 행을 텍스트, 열을 점군으로 잡으면 두 항의 소프트맥스는 각각 행 안과 열 안에서 계산된다. 온도 $\tau_1,\tau_2$는 각 방향의 점수 스케일을, 가중치 $\alpha_1,\alpha_2$는 두 방향이 전체 손실에 기여하는 비중을 조절한다.

## 실내 파노라마와 유물 메시에서 만든 T3DR-HIT

T3DR-HIT의 실내 장면 하위집합에는 1,380쌍, 중국 유물 하위집합에는 2,000쌍을 넘는 텍스트–점군 쌍이 있다. 실내 장면은 Stanford 2D-3D-Semantics의 파노라마를 GPT-4o로 설명하고, 방마다 생성한 여러 캡션을 대응하는 점군에 연결했다. 유물 데이터는 Elephant Meta Dataset의 컬러 메시를 Open3D로 렌더링하고, 화면 캡처에서 `llava-v1.6-mistral-7b-hf`로 캡션을 생성했다. 유물 점군은 메시 하나마다 표면에서 100,000점을 균일하게 샘플링해 만들었다.

![Elephant Meta Dataset의 물체 점군과 이를 설명하는 캡션 예시](/assets/img/posts/riemann-based-multi-scale-attention-reasoning-ne/figure3.jpg){: w="800" }
_그림 3. 도자기와 조각상 등 개별 물체의 점군과 형태·표면 특징을 설명하는 캡션 예시._

## 더 높은 Rsum과 더 낮은 R@1이 함께 나온 설정

기본 구현의 인코더는 어텐션과 FFN에 512차원을 사용한다. 구현 절은 GELU 계수 $\epsilon=0.5$, $\rho=0.044715$, 드롭아웃 0.1, Adam 학습률 0.008, Adam의 $\beta=(0.91,0.9993)$과 100에폭 학습을 보고한다. 원문 표 1은 T3DR-HIT에서 특징 추출기와 학습 설정을 바꾼 RMARN 구성들을 비교한다. R@$k$는 상위 $k$개 후보를 기준으로 한 검색 점수이고, Rsum은 R@1·R@5·R@10의 합이다.

| 모델 유형 | 텍스트 추출기 | 점군 추출기 | R@1 | R@5 | R@10 | Rsum | Low Rank | 에폭 | 배치 크기 | 헤드 | 자기 어텐션 층 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fast Model | GNN | PointNet | 0 | 1 | 3 | 4 | 128 | 20 | 32 | 16 | 4 |
| Fast Model | CLIP | PointNet | 0 | 0 | 5 | 5 | 128 | 20 | 32 | 16 | 4 |
| Fast Model | GNN | PointNet++ | 1 | 4 | 6 | 11 | 128 | 20 | 32 | 16 | 4 |
| Fast Model | CLIP | PointNet | 0 | 8 | 8 | 16 | 128 | 20 | 32 | 16 | 4 |
| Base Model | CLIP | PointNet | 21 | 31 | 37 | 89 | 256 | 100 | 32 | 16 | 6 |
| Base Model | CLIP | PointNet | 13 | 39 | 47 | 99 | 256 | 100 | 64 | 16 | 6 |
| Base Model | CLIP | PointNet | 19 | 50 | 53 | 122 | 256 | 80 | 32 | 32 | 6 |
| Base Model | BERT | PointNet++ | 25 | 58 | 62 | 145 | 256 | 100 | 64 | 32 | 6 |
| Base Model | BERT | PointNet++ | 31 | 61 | 69 | 161 | 256 | 100 | 64 | 32 | 8 |

Fast Model의 두 CLIP–PointNet 행은 표에 기재된 설정이 같고 Rsum은 각각 5와 16이다. Base Model의 첫 두 CLIP–PointNet 행은 표에 기재된 설정 중 배치 크기만 다르다. 배치 크기 64인 행은 32인 행보다 Rsum이 89에서 99로 높았고, R@1은 21에서 13으로 낮았다. [BERT](/posts/bert-pre-training-of-deep-bidirectional-transfor/)–[PointNet++](/posts/pointnet-deep-hierarchical-feature-learning-on-p/)의 두 행에서는 기재된 설정 중 자기 어텐션 층 수만 다르며, 8층 구성에서 표 전체의 최고 Rsum인 161을 기록했다. CLIP–PointNet과 BERT–PointNet++ 사이의 비교에는 두 특징 추출기와 인코더 설정의 변화가 함께 들어 있다.

## 전역 분기를 제거했을 때 가장 크게 하락한 Rsum

원문 표 2는 전체 RMARN에서 모듈을 제거했을 때의 T3DR-HIT 검색 점수를 비교한다.

| 구성 | R@1 | R@5 | R@10 | Rsum |
|---|---:|---:|---:|---:|
| GPS 제거 | 16 | 24 | 35 | 75 |
| AFR과 RLS 제거 | 23 | 56 | 61 | 140 |
| RLS 제거 | 28 | 55 | 65 | 148 |
| AFR 제거 | 28 | 58 | 67 | 153 |
| 전체 RMARN | 31 | 61 | 69 | 161 |

GPS를 제거했을 때 Rsum이 161에서 75로 떨어져 하락 폭이 가장 컸다. GPS를 유지한 상태에서 RLS만 제거했을 때는 R@1이 31에서 28로 내려갔고 R@5와 R@10도 낮아졌다. 표 1과 표 2는 구성별 집계 점수를 보여준다. 실내 장면과 유물 각각의 개선폭이나 정답과 유사한 오답 쌍(hard negative pair)에 대한 효과를 판단하려면 하위집합별·난이도별 검색 결과가 필요하다.

그림 4의 헤드 수 비교에서는 헤드 8개와 64개에서 Rsum이 각각 67과 161이었다. Low Rank 비교에서는 설정값 64와 512에서 Rsum이 각각 21과 131이었다. 그림 4에서 Rsum 161이 나온 헤드 수는 64개이며, 표 1에서 Rsum 161을 보고한 8층 구성의 헤드 수는 32개다.

![어텐션 헤드 수와 Low Rank 설정값에 따른 Rsum 막대그래프](/assets/img/posts/riemann-based-multi-scale-attention-reasoning-ne/figure4.png){: w="700" }
_그림 4. 왼쪽은 헤드 수, 오른쪽은 Low Rank 설정값에 따른 T3DR-HIT의 Rsum._
