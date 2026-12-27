---
title: "PointCloud-Text Matching: Benchmark Dataset and Baseline"
seo_title: "RoMa 논문 리뷰: 점군-텍스트 검색 벤치마크와 기준 모델"
date: 2026-11-25 12:28:14 +0900
permalink: /posts/pointcloud-text-matching-benchmark-dataset-and-b/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, cross-modal-retrieval, noisy-correspondence, benchmark-dataset]
description: "SceneDepict-3D2T가 객체 설명을 장면 단위 검색에 맞게 구성하는 과정과 RoMa의 이중 어텐션 및 음성 쌍 손실을 살펴본다. 네 설명 세트의 양방향 검색 결과와 구성 요소 비교를 정리한다."
related: [point-cloud-based-scene-segmentation-a-survey]
paper:
  authors: "Yanglin Feng, Yang Qin, Dezhong Peng, Hongyuan Zhu, Xi Peng, Peng Hu"
  venue: "IEEE TMM 2025"
  institutions: ["Sichuan University", "Sichuan National Innovation New Vision UHD Video Technology Company, Ltd.", "Tianfu Jincheng Laboratory", "Institute for Infocomm Research (I2R)"]
  url: "https://doi.org/10.1109/TMM.2025.3590931"
  code: "https://github.com/Yangl1nFeng/RoMa"
---

## 객체와 배치로 3D 장면을 구분하는 PTM

포인트클라우드–텍스트 매칭(PointCloud-Text Matching, PTM)은 자연어 설명에 대응하는 특정 3D 장면을 찾고, 주어진 장면에 대응하는 설명도 찾는 양방향 검색 과제다. Feng 등은 객체의 속성과 배치가 담긴 장면 설명 데이터셋 SceneDepict-3D2T를 구축하고, 포인트클라우드와 텍스트를 같은 임베딩 공간에 표현하는 기준 모델 RoMa를 제안한다.

기존 포인트클라우드–텍스트 검색(PointCloud-Text Retrieval, PTR)은 주로 3D 형상과 짧은 범주 설명을 연결한다. 3D 시각적 그라운딩(visual grounding)은 장면 안에서 설명이 가리키는 객체를 찾는다. PTM의 검색 단위는 장면 전체다. 여러 스캔에 같은 종류의 객체가 있으면 색상, 크기, 객체 간 위치 관계까지 고려해야 설명이 가리키는 스캔을 구분할 수 있다.

이미지–텍스트 검색에서 전역 매칭은 모달리티별로 하나의 표현을 만들어 비교하고, 세밀한 매칭은 이미지 영역과 단어의 대응을 이용한다. PTM에서는 희소하고 순서가 없는 점 집합에서 장면을 요약해야 하며, 자유 형식 설명에는 장면의 일부 속성과 관계만 담길 수 있다. 설명이 모호하면 정답으로 등록된 쌍의 대응이 부정확해질 수 있고, 서로 다른 장면을 묶은 음성 쌍에서도 의미가 겹칠 수 있다.

## ScanNet의 객체 설명을 장면 설명으로 묶는 SceneDepict-3D2T

SceneDepict-3D2T의 포인트클라우드는 ScanNet에서 가져온다. 장면 설명을 만들 때는 스캔을 여러 구역으로 나누고, 색상과 크기 등으로 구분할 수 있는 객체를 찾는다. 서로 다른 구역에서 공간적으로 관련된 객체의 설명을 무작위로 모은 뒤, ScanRefer, Nr3d, ScanQA 중 하나를 무작위로 선택한다. 선택한 말뭉치의 객체 설명과 그 문체에 맞춘 프롬프트를 대규모 언어 모델(LLM)에 입력해 장면 설명을 생성한다. ScanRefer 기반 설명은 객체 배치를 상세히 서술하고, Nr3d 기반 설명은 일부 배치를 간결하게 요약하며, ScanQA 기반 설명은 객체 특성과 관계를 기술한다. 사람이 생성 결과의 장면 구분 정확성, 문법, 서술의 일관성을 검토한다. 이 과정을 반복해 스캔마다 서로 다른 설명 10개를 만든다.

![장면 분석, LLM을 사용한 설명 생성, 사람의 검증을 순서대로 나타낸 도식](/assets/img/posts/pointcloud-text-matching-benchmark-dataset-and-b/fig4.png){: w="700" }
_그림 4. 여러 구역에서 고른 객체의 설명을 장면 단위 설명 하나로 만드는 과정._

설명 하나에는 평균 10.7개 객체, 8.8개 객체 범주, 6.6개 객체 간 상호작용이 담긴다. 그림 6에서 다른 장면 설명 데이터셋인 3D-LLM-Scene의 상호작용 수는 설명당 평균 1.0개다. 장면을 넓게 묘사해도 대응의 모호성은 남는다. 저자들이 무작위로 뽑은 설명 100개를 수동 점검했을 때, 13개에서 대응 오류를 일으킬 수 있는 표현이 발견됐다.

## 공유 키로 패치와 단어의 가중치를 정하는 DAP

이중 어텐션 지각(Dual Attention Perception, DAP) 모듈은 두 모달리티에 각각 적용된다. 포인트클라우드 백본은 스캔 $X_i^p$에서 패치 특징 $Z_i^p\in\mathbb{R}^{p_n\times d_c}$를, 텍스트 백본은 설명 $X_j^t$에서 단어 특징 $Z_j^t\in\mathbb{R}^{t_n\times d_c}$를 얻는다. $p_n$과 $t_n$은 각 샘플의 토큰 수이고, $d_c$는 특징 차원이다. 두 행렬에서 행은 토큰, 열은 특징 채널이다. 완전연결층은 각 모달리티에서 토큰 수와 특징 차원을 유지한 쿼리 $Q$와 값 $V$를 계산한다. 쿼리로 구한 어텐션 가중치를 값에 적용한다.

![RoMa의 DAP·RNCL 흐름과 포인트클라우드 쪽 DAP의 토큰·특징 수준 계산](/assets/img/posts/pointcloud-text-matching-benchmark-dataset-and-b/fig7.jpg){: w="800" }
_그림 7. 왼쪽은 두 모달리티의 공통 표현과 음성 쌍의 학습 흐름이다. 오른쪽은 포인트클라우드 쪽 DAP가 두 수준의 가중치를 결합하는 과정이다._

패치 위치는 포인트클라우드의 토큰 가중치를 계산할 때 쓰인다. $h_{i,j}$와 $v_{i,j}$는 스캔 $i$의 패치 $j$ 중심에서 얻은 정규화된 수평·수직 좌표다. 식 (2)와 (3)은 각 좌표를 사인과 코사인으로 인코딩한다. $\epsilon$과 $\omega$는 각각 짝수·홀수 차원 인덱스다.

$$
\begin{aligned}
E^x_{i,j,\epsilon}&=\sin\!\left(\frac{h_{i,j}p_n}{10000^{\epsilon/d_c}}\right), &
E^x_{i,j,\omega}&=\cos\!\left(\frac{h_{i,j}p_n}{10000^{(\omega-1)/d_c}}\right),\\
E^y_{i,j,\epsilon}&=\sin\!\left(\frac{v_{i,j}p_n}{10000^{\epsilon/d_c}}\right), &
E^y_{i,j,\omega}&=\cos\!\left(\frac{v_{i,j}p_n}{10000^{(\omega-1)/d_c}}\right).
\end{aligned}
$$

식 (1)의 결합 함수 $f$는 패치마다 두 좌표 임베딩을 하나로 합친다. 결과 $E_i$는 $Q_i^p$에 더할 수 있도록 $p_n\times d_c$ 크기를 갖는다.

DAP의 키(Generic-Key)는 모달리티별 학습 파라미터이며, 해당 모달리티의 모든 샘플에 공유된다. 토큰 수준 키 $\bar K^p,\bar K^t\in\mathbb{R}^{d_c}$는 쿼리의 각 행과 내적해 패치나 단어 하나당 점수 하나를 만든다. 식 (4)의 $\varphi$는 이 점수에 토큰 축 소프트맥스를 적용한다. 포인트클라우드 쪽은 내적에 앞서 쿼리에 패치 위치 임베딩을 더한다.

$$
\bar a_i^p=\varphi\big((Q_i^p+E_i)\bar K^{p\top}\big),
\qquad
\bar a_i^t=\varphi\big(Q_i^t\bar K^{t\top}\big).
$$

특징 수준 키 $\hat K^p,\hat K^t\in\mathbb{R}^{d_c\times d_c}$는 각 토큰의 쿼리와 곱해 채널별 점수를 만든다. 식 (5)의 $\hat A$는 입력 쿼리와 같은 토큰 수와 채널 수를 갖는다. 식 (4)의 토큰 축 정의를 식 (5)의 같은 기호에 적용하면, 각 채널에서 토큰 방향으로 점수를 정규화한다.

$$
\hat A_i^p=\varphi\big(Q_i^p\hat K^{p\top}\big),
\qquad
\hat A_i^t=\varphi\big(Q_i^t\hat K^{t\top}\big).
$$

토큰 수준 벡터 $\bar a$를 모든 채널에 펼친 행렬이 $\bar A$다. 식 (6)은 이 행렬과 $\hat A$를 원소별로 곱해 $A=\bar A\odot\hat A$를 얻는다. 토큰 가중치는 패치나 단어 전체의 기여를 조절하고, 특징 가중치는 같은 토큰에서도 채널별로 다른 가중치를 줄 수 있다. 식 (7)과 (8)은 $A$와 $V$를 같은 위치끼리 곱해 토큰 축으로 평균하고, 벡터를 $\ell_2$ 정규화한다. 아래에서 $j$는 각 모달리티의 토큰 위치다.

$$
\begin{aligned}
p_i&=\operatorname{Norm}\!\left(\frac{1}{p_n}\sum_{j=1}^{p_n} A^p_{i,j}\odot V^p_{i,j}\right),\\
t_i&=\operatorname{Norm}\!\left(\frac{1}{t_n}\sum_{j=1}^{t_n} A^t_{i,j}\odot V^t_{i,j}\right).
\end{aligned}
$$

공통 표현 $p_i,t_i\in\mathbb{R}^{d_c}$는 각 입력에서 독립적으로 계산되므로 검색 전에 후보 벡터를 준비할 수 있다.

## 유사도가 높은 음성 쌍의 학습 방향을 바꾸는 RNCL

포인트클라우드 $i$와 텍스트 $j$의 등록된 대응을 $y_{i,j}\in\{0,1\}$로 두면, $y_{i,j}=1$은 양성 쌍이고 $y_{i,j}=0$은 음성 쌍이다. 강건 음성 대조 학습(Robust Negative Contrastive Learning, RNCL)은 음성 쌍에 직접 손실을 부과한다. 식 (12)는 반대 모달리티의 배치 내 후보 $K$개를 질의별로 정규화한다. $\tau$는 내적 점수의 온도다.

$$
S^{p\to t}_{i,j}=\frac{\exp(p_i^\top t_j/\tau)}{\sum_{k=1}^{K}\exp(p_i^\top t_k/\tau)},
\qquad
S^{t\to p}_{i,j}=\frac{\exp(t_i^\top p_j/\tau)}{\sum_{k=1}^{K}\exp(t_i^\top p_k/\tau)}.
$$

한 쌍의 내적이 같아도 배치의 후보 구성이 달라지면 정규화된 점수 $S$가 바뀔 수 있다. 식 (9)–(11)의 보완 대조 학습(complementary contrastive learning)은 두 방향에서 음성 쌍마다 $-\log(1-S)$를 적용한다. 포인트클라우드가 질의인 식 (10)을 쓰면 다음과 같다.

$$
\mathcal L'_{p\to t}=\frac{1}{K}\sum_{i,j=1}^{K}(1-y_{i,j})\big[-\log(1-S^{p\to t}_{i,j})\big].
$$

$1-y_{i,j}$는 직접 손실에 들어갈 쌍을 고른다. 양성 후보의 점수도 소프트맥스 분모에 남아 같은 질의의 음성 점수에 영향을 준다. $-\log(1-S)$는 $S$가 커질수록 증가하므로, 객체 구성이나 배치가 비슷해 의미가 겹치는 음성 쌍에도 $S$를 낮추는 방향을 준다.

RNCL은 식 (13)–(15)에서 각 음성 쌍의 손실에 $(1-S)^{1/\alpha}$를 곱하고 양방향 손실을 더한다. 음성 쌍 하나의 점수를 $s$로 쓰면 식 (14)의 단일 항과 포인트클라우드 질의 방향의 손실은 다음과 같다.

$$
\ell(s)=-(1-s)^{1/\alpha}\log(1-s),
\qquad
\mathcal L_{p\to t}=\frac{1}{K}\sum_{i,j=1}^{K}(1-y_{i,j})\,\ell(S^{p\to t}_{i,j}).
$$

$\alpha>0$, $0<s<1$에서 식 (14)의 단일 항을 직접 미분할 수 있다. $u=1-s$로 두면 $du/ds=-1$이므로 다음 도함수를 얻는다.

$$
\frac{d\ell}{ds}=u^{1/\alpha-1}\left(1+\frac{\log u}{\alpha}\right).
$$

앞의 인자는 양수다. 괄호가 0이 되는 $u=e^{-\alpha}$에서 손실이 최대가 되며, 이때의 점수 $s_\star=1-e^{-\alpha}$가 방향을 가르는 임계값이다. $s<s_\star$이면 도함수가 양수여서 개별 항을 줄이는 방향은 $s$를 낮추는 쪽이다. $s>s_\star$이면 도함수가 음수가 되어 $s$를 높이는 방향으로 바뀐다. 이 유도에서 얻은 경사 부호와 임계값은 식 (15) 뒤에 인쇄된 설명과 차이가 있다. 실제 모델 갱신에는 같은 소프트맥스에 포함된 다른 후보와 양방향 손실도 함께 작용한다.

식 (11)과 (15)의 역방향 항에는 $1-y_{i,j}$가 인쇄되어 있다. 대응 행렬 $Y$를 포인트클라우드가 행, 텍스트가 열인 순서로 고정하면, 식 (12)에서 텍스트 $i$를 질의로 포인트클라우드 $j$를 비교하는 항은 $Y_{j,i}$를 조회해야 같은 쌍의 대응을 참조한다. 다음 의사코드는 이 인덱스 규약에 따른 식 (13)–(15)의 배치 계산이다.

```text
D ← 배치의 포인트클라우드와 텍스트 간 내적 행렬 / τ
S_p_to_t ← D에서 질의 행마다 소프트맥스
S_t_to_p ← D의 전치에서 질의 행마다 소프트맥스

forward ← Y가 0인 위치의 S_p_to_t에 ℓ을 적용한 합
reverse ← Y의 전치가 0인 위치의 S_t_to_p에 ℓ을 적용한 합
loss ← (forward + reverse) / K
```

마스크는 소프트맥스 이후에 적용한다. 정규화 전에 음성 후보만 남기면 식 (12)의 분모가 달라진다. 검색할 때는 고정된 질의의 후보들이 같은 분모를 공유하고, $\tau>0$에서 지수 변환은 내적의 순서를 보존한다. 따라서 질의 벡터와 후보 벡터의 내적으로 검색 순위를 정할 수 있다.

## 네 설명 세트에서 비교한 양방향 검색

실험은 ScanNet 포인트클라우드에 SceneDepict-3D2T, ScanRefer, Nr3d, 3D-LLM-Scene 설명을 각각 연결해 진행했다. 포인트클라우드의 패치 특징에는 DGCNN을 사용하고, 텍스트 특징은 Bi-GRU와 BERT를 각각 적용해 얻었다. 저자들은 RoMa를 PyTorch로 구현해 GeForce RTX 3090 한 장에서 실행했고, 전체 실험에서 교차 모달 매칭 방법 14개와 비교했다. Recall at $K$는 정답 대응이 상위 $K$개 후보 안에 드는 질의의 비율이다. SceneDepict-3D2T에서는 R@1·R@5·R@10과 그 합을, 기존 세 설명 세트에서는 R@5·R@30과 그 합을 보고했다.

그림 2에서 DIVE, CHAN, HREM, CRCL 가운데 가장 높은 R@1은 기존 세 설명 세트에서 각각 10% 아래였고, SceneDepict-3D2T에서 31.0%였다. 같은 그림의 RoMa 막대는 SceneDepict-3D2T에서 35.7%다. 백본과 검색 방향을 구분한 값은 Table I에 제시된다.

![네 설명 세트의 R@1에서 비교 방법 중 최고값과 RoMa를 나란히 표시한 막대그래프](/assets/img/posts/pointcloud-text-matching-benchmark-dataset-and-b/fig2.png){: w="700" }
_그림 2. 파란색은 DIVE·CHAN·HREM·CRCL 중 최고값이고, 초록색은 RoMa의 결과다._

**Table I. SceneDepict-3D2T에서 RoMa와 대표 비교 방법의 양방향 Recall (%)**

| 텍스트 백본 | 검색 방향 | 방법 | R@1 | R@5 | R@10 | 원문 합계 |
|---|---|---|---:|---:|---:|---:|
| Bi-GRU | 포인트클라우드→텍스트 | ESA | 36.2 | 66.0 | 77.3 | 179.5 |
| Bi-GRU | 포인트클라우드→텍스트 | RoMa | 42.0 | 73.0 | 84.4 | 199.4 |
| Bi-GRU | 텍스트→포인트클라우드 | CRCL | 28.8 | 64.7 | 77.1 | 170.6 |
| Bi-GRU | 텍스트→포인트클라우드 | RoMa | 29.3 | 68.9 | 82.1 | 180.3 |
| BERT | 포인트클라우드→텍스트 | ESA | 41.8 | 70.2 | 81.4 | 193.4 |
| BERT | 포인트클라우드→텍스트 | RoMa | 44.1 | 70.9 | 82.9 | 195.9 |
| BERT | 텍스트→포인트클라우드 | HREM | 31.5 | 68.7 | 81.2 | 181.4 |
| BERT | 텍스트→포인트클라우드 | RoMa | 32.5 | 71.0 | 82.8 | 186.3 |

BERT의 포인트클라우드→텍스트에서 RoMa의 합계는 원문에 195.9로 인쇄되어 있다. 같은 행의 세 Recall 값을 더하면 197.9다. 이 조건의 R@5는 HREM과 RoMa가 70.9%로 같다. Bi-GRU의 같은 방향에서는 SGR에 NCR을 붙였을 때 R@1이 2.1%에서 5.8%로, SAF에 RCL을 붙였을 때 9.9%에서 17.6%로 높아졌다. 저자들은 강건 학습을 결합한 뒤의 개선을 대응 잡음이 검색 성능에 영향을 준다는 해석과 연결한다.

**Table II. 기존 세 설명 세트에서 RoMa의 양방향 Recall (%)**

| 텍스트 백본 | 설명 세트 | 검색 방향 | R@5 | R@30 | 합계 |
|---|---|---|---:|---:|---:|
| Bi-GRU | ScanRefer | 포인트클라우드→텍스트 | 41.8 | 82.3 | 124.1 |
| Bi-GRU | ScanRefer | 텍스트→포인트클라우드 | 33.1 | 76.0 | 109.1 |
| Bi-GRU | Nr3d | 포인트클라우드→텍스트 | 31.9 | 61.7 | 93.6 |
| Bi-GRU | Nr3d | 텍스트→포인트클라우드 | 26.0 | 61.3 | 87.3 |
| Bi-GRU | 3D-LLM-Scene | 포인트클라우드→텍스트 | 15.7 | 47.5 | 63.2 |
| Bi-GRU | 3D-LLM-Scene | 텍스트→포인트클라우드 | 16.2 | 55.3 | 71.5 |
| BERT | ScanRefer | 포인트클라우드→텍스트 | 49.6 | 88.3 | 137.9 |
| BERT | ScanRefer | 텍스트→포인트클라우드 | 32.8 | 84.3 | 117.1 |
| BERT | Nr3d | 포인트클라우드→텍스트 | 31.9 | 58.9 | 90.8 |
| BERT | Nr3d | 텍스트→포인트클라우드 | 27.9 | 65.6 | 93.5 |
| BERT | 3D-LLM-Scene | 포인트클라우드→텍스트 | 16.2 | 47.5 | 63.7 |
| BERT | 3D-LLM-Scene | 텍스트→포인트클라우드 | 16.1 | 58.2 | 74.3 |

Table II의 두 Recall 합계는 각 백본·데이터셋·방향에서 RoMa가 가장 높다. 개별 지표에는 예외가 있다. 텍스트→포인트클라우드 방향에서 BERT를 쓴 ESA는 ScanRefer의 R@5가 34.3%로 RoMa의 32.8%보다 높다. 3D-LLM-Scene의 같은 방향에서는 Bi-GRU를 쓴 SAF+RCL의 R@30이 57.5%로 RoMa의 55.3%보다 높고, BERT를 쓴 ESA의 R@30이 58.6%로 RoMa의 58.2%보다 높다.

## DAP 구성 요소와 RNCL 매개변수가 Recall에 미치는 영향

SceneDepict-3D2T에서 DAP와 RNCL을 따로 살펴보기 위해 저자들은 DAP를 GPO나 ESA로 바꾸거나 RNCL의 손실 $\mathcal L$을 일반 대조 손실 $\mathcal L_c$ 또는 보완 대조 손실 $\mathcal L'$로 교체했다. DAP 내부의 비교에서는 패치 위치 임베딩 $E$, 토큰 수준 어텐션 $\bar A$, 특징 수준 어텐션 $\hat A$를 각각 제외한 조건을 비교했다.

**Table III. SceneDepict-3D2T에서 구성 요소별 양방향 Recall (%)**

| 특징 집계 | 손실 | 점군→텍스트 R@1 | 점군→텍스트 R@5 | 텍스트→점군 R@1 | 텍스트→점군 R@5 | 원문 합계 |
|---|---|---:|---:|---:|---:|---:|
| GPO | $\mathcal L$ | 37.2 | 66.0 | 27.4 | 65.9 | 196.5 |
| ESA | $\mathcal L$ | 40.8 | 68.1 | 28.1 | 67.5 | 204.5 |
| DAP | $\mathcal L_c$ | 37.4 | 59.6 | 27.4 | 63.2 | 187.6 |
| DAP | $\mathcal L'$ | 43.3 | 65.2 | 27.4 | 66.7 | 202.6 |
| DAP에서 토큰 수준 어텐션 제외 | $\mathcal L$ | 41.6 | 72.7 | 28.1 | 64.8 | 208.2 |
| DAP에서 특징 수준 어텐션 제외 | $\mathcal L$ | 29.1 | 61.7 | 21.6 | 57.7 | 170.1 |
| DAP에서 패치 위치 임베딩 제외 | $\mathcal L$ | 37.6 | 72.0 | 28.5 | 68.0 | 206.1 |
| DAP (전체 RoMa) | $\mathcal L$ | 42.0 | 73.0 | 29.3 | 68.9 | 213.2 |

토큰 수준 어텐션을 제외한 행의 합계는 208.2로 인쇄되어 있고, 네 Recall 값의 합은 207.2다. 세 가지 DAP 내부 비교에서 합계가 가장 낮은 조건은 특징 수준 어텐션을 제외했을 때다. DAP를 고정한 손실 비교에서는 $\mathcal L$의 합계가 가장 높고, 포인트클라우드→텍스트 R@1은 $\mathcal L'$을 쓴 조건이 43.3%로 가장 높다.

같은 점수 분포에서 $\alpha$를 낮추면 $1-e^{-\alpha}$가 작아져 더 많은 음성 쌍이 역방향 구간에 들어간다. 저자들은 $\alpha$가 너무 작으면 신뢰할 만한 음성 쌍까지 역방향으로 갱신되고, 너무 크면 신뢰하기 어려운 음성 쌍을 가려내기 어렵다고 해석한다. $\tau$는 소프트맥스에 들어가는 내적의 스케일을 바꾼다. 두 매개변수의 검색 성능은 그림 8에서 방향별 Recall 합계 곡선으로 비교할 수 있다.

![SceneDepict-3D2T에서 알파와 온도를 바꿨을 때 양방향 Recall 합계의 변화](/assets/img/posts/pointcloud-text-matching-benchmark-dataset-and-b/fig8.png){: w="700" }
_그림 8. 각 검색 방향의 R@1·R@5·R@10 합계다. 회색 영역은 논문에서 표시한 매개변수 선택 범위다._

## 의미가 비슷한 오답이 1위에 오르는 경우

그림 9의 오른쪽 아래 질의는 침대와 책상, 사무용 의자가 있는 방을 묘사한다. 검색 결과에도 침대와 의자가 보이지만, 이 장면은 질의에 등록된 스캔과 대응하지 않는다. 객체와 배치가 일부 들어맞아도 장면 인스턴스 단위 평가의 정답은 특정 스캔과의 등록 대응으로 정해진다.

![텍스트 질의별 1위 포인트클라우드와 단어 및 패치의 어텐션 가중치](/assets/img/posts/pointcloud-text-matching-benchmark-dataset-and-b/fig9.jpg){: w="800" }
_그림 9. 각 텍스트 질의의 1위 결과다. 단어와 패치의 붉은색이 진할수록 어텐션 가중치가 높다._

저자들은 그림 10의 SceneDepict-3D2T 학습 곡선에서 VSE∞와 HREM의 검색 성능이 후반에 떨어졌고, RoMa는 더 높은 성능을 유지했다고 보고했다.
