---
title: "Scalable Graph Generative Modeling via Substructure Sequences"
seo_title: "G2PM 논문 리뷰: 부분구조 시퀀스로 사전학습하는 그래프 모델"
date: 2026-11-25 15:57:41 +0900
permalink: /posts/scalable-graph-generative-modeling-via-substruct/
categories:
  - AI
  - Paper Review
tags: [paper-review, graph-learning, transformer, masked-modeling, random-walk]
description: "G2PM은 그래프에서 뽑은 랜덤 워크를 부분구조 토큰으로 만들고, 가려진 토큰의 EMA 임베딩을 예측해 사전학습한다. 워크 토큰화와 복원 손실을 살펴보고, 모델 크기와 사전학습 데이터 비율이 분류 및 전이 실험에 어떤 영향을 주었는지 비교한다."
related: [generative-pretraining-from-pixels, dynamic-graph-cnn-for-learning-on-point-clouds, masked-autoencoders-are-scalable-vision-learners, bert-pre-training-of-deep-bidirectional-transfor]
paper:
  authors: "Zehong Wang, Zheyuan Zhang, Tianyi Ma, Chuxu Zhang, Yanfang Ye"
  venue: "NeurIPS 2025"
  institutions: ["University of Notre Dame", "University of Connecticut"]
  arxiv: "https://arxiv.org/abs/2505.16130v1"
  code: "https://github.com/Zehong-Wang/G2PM"
---

## 랜덤 워크로 만드는 부분구조 토큰

그래프에서 한 노드를 분류할 때 그 노드 주변에서 반복되는 연결 패턴이 단서가 될 수 있다. 메시지 전달(message passing) 그래프 신경망은 인접 노드의 정보를 층마다 집계한다. 논문은 이 방식에서 층을 늘릴 때 노드 표상이 비슷해지는 과도한 평활화(over-smoothing)와 먼 곳에서 온 정보가 제한된 표상에 몰리는 과도한 압축(over-squashing)을 확장성의 제약으로 꼽는다. 노드마다 토큰을 두고 전역 어텐션을 적용하는 그래프 트랜스포머는 노드 쌍을 직접 비교하며, 비교하는 쌍의 수는 노드 수의 제곱에 비례한다.

선행 모델 GPM은 여러 부분구조를 토큰으로 삼아 트랜스포머에 넣는다. Generative Graph Pattern Machine(G2PM)은 이 토큰화 단위에 가려진 임베딩을 복원하는 생성 사전학습을 결합한다. 소셜 네트워크에서는 삼각형이, 분자 그래프에서는 고리가 의미 있는 패턴이 될 수 있다. G2PM은 도메인마다 유효한 패턴이 다르다는 점과 부분그래프 매칭 비용을 고려해, 사전에 정의한 패턴 목록 없이 그래프 인스턴스마다 여러 개의 고정 길이 랜덤 워크(random walk)를 뽑는다.

노드 집합을 $V$, 간선 집합을 $\mathcal{E}$, 현재 노드 $v_i$의 차수를 $D(v_i)$라 두자. 식 (1)은 $D(v_i)>0$인 노드에서 다음 방문점을 정하는 비편향 전이 확률이다.

$$
P(v_{i+1}\mid v_0,\ldots,v_i)
=
\frac{\mathbf{1}[(v_i,v_{i+1})\in\mathcal{E}]}{D(v_i)}.
$$

분자의 지시 함수는 현재 노드와 연결된 후보만 남기고, 분모는 그 후보들에 같은 확률을 부여한다. 다음 방문점은 현재 노드에만 조건화되므로 이미 방문한 노드도 다시 등장할 수 있다. 논문의 예인 $[1,2,3,1,4,3]$에서 이동 방향을 제외하고 방문 간선을 읽으면, 간선 $1$–$3$을 공유하는 두 삼각형이 드러난다. 노드 수준 과제에서는 대상 노드, 간선 수준 과제에서는 대상 간선의 양 끝점, 그래프 수준 과제에서는 그래프에서 무작위로 고른 노드를 출발점으로 삼는다.

G2PM은 워크를 방문 시퀀스로 인코딩한다. 방문 위치 $i$의 입력 $\mathbf{x}_i$에는 해당 노드의 특성이 들어가며, 간선 특성을 사용하는 설정에서는 두 특성 벡터를 이어 붙인다. 워크 $w$에 방문 위치가 $m$개라면 식 (2)는 각 입력을 선형 투영한 뒤 트랜스포머 $f$로 임베딩 $\mathbf{p}$ 하나를 계산한다.

$$
\mathbf{h}_i=\mathbf{W}\mathbf{x}_i+\mathbf{b},
\qquad
\mathbf{p}=f(w)=f([\mathbf{h}_1,\ldots,\mathbf{h}_m]).
$$

워크 인코더는 한 경로에서 함께 관측된 방문 위치들을 처리한다. 이렇게 얻은 워크별 임베딩 $\mathbf p$를 부분구조 토큰으로 삼으면, 다음 트랜스포머는 서로 다른 워크 사이의 문맥을 계산할 수 있다. 이 과정에서 그래프의 인접 관계는 워크의 다음 방문점을 뽑는 데 쓰이며, 인코딩은 트랜스포머가 맡는다.

## 가시 워크를 이용한 EMA 임베딩 복원

가린 부분구조를 예측하려면 남아 있는 부분구조가 단서를 제공해야 한다. 부록 A는 삼각형과 더 큰 클릭(clique)처럼 작은 패턴이 큰 패턴의 구성 요소가 되는 계층 관계, 특정 패턴들이 통계적으로 함께 나타나는 관계, 트리형 가지가 많은 구조와 큰 클릭처럼 함께 나타나기 어려운 관계를 예로 든다. 이런 관계는 마스크를 씌운 뒤에도 남은 워크에서 예측 신호를 얻을 수 있다는 설계 가설이다.

한 인스턴스에서 얻은 전체 토큰 수를 $n$, 가시 토큰 수를 $k$, 가린 위치의 집합을 $M\subseteq\{1,\ldots,n\}$으로 둔다. 식 (5)에서 $x_t$는 위치 $t$의 토큰, $x_{/M}$은 가시 토큰 집합이다.

$$
p(x_1,\ldots,x_n)
=
p(x_{/M})\prod_{t\in M}p(x_t\mid x_{/M}).
$$

식 (5)는 가시 토큰이 주어졌을 때 가린 토큰들의 결합 조건부 분포를 위치별 조건부 항의 곱으로 두는 모델링 가정이다. G2PM의 마스크 부분구조 모델링(masked substructure modeling, MSM)은 이 가정에 따라 같은 가시 문맥에서 각 위치의 임베딩을 예측한다.

인코더와 디코더의 백본은 트랜스포머다. 어텐션 입력 행렬 $\mathbf P$의 각 행은 부분구조 토큰 하나를 나타낸다. 식 (4)는 학습 가능한 투영 행렬로 쿼리, 키, 값(query, key, value)을 만든다.

$$
\mathbf Q=\mathbf P\mathbf W_Q,\qquad
\mathbf K=\mathbf P\mathbf W_K,\qquad
\mathbf V=\mathbf P\mathbf W_V.
$$

식 (3)에서는 쿼리와 키의 내적을 $\sqrt{d_{\mathrm{out}}}$으로 나누고, 각 쿼리 행에 소프트맥스를 적용해 값 벡터를 가중합한다. 여기서 $d_{\mathrm{out}}$은 논문 표기의 출력 임베딩 차원이다. 각 토큰은 자기 입력에 이 문맥 벡터를 더한 뒤 피드포워드 네트워크(feed-forward network, FFN)를 통과한다.

$$
\operatorname{Attn}(\mathbf P)
=
\operatorname{softmax}\!\left(
\frac{\mathbf Q\mathbf K^\top}{\sqrt{d_{\mathrm{out}}}}
\right)\mathbf V,
\qquad
\mathbf P'=\operatorname{FFN}(\mathbf P+\operatorname{Attn}(\mathbf P)).
$$

식 (6)에서 인코더는 $\mathbf P_{\mathrm{vis}}$의 $k$개 토큰만 받아 문맥 임베딩 $\mathbf H_{\mathrm{vis}}$를 만든다. 가렸던 위치마다 동일한 학습 가능 마스크 벡터를 삽입해 길이 $n$의 입력 $\mathbf H$를 만들면 디코더가 위치별 복원 벡터 $\mathbf r_i$를 출력한다.

$$
\mathbf H_{\mathrm{vis}}=\operatorname{Encoder}(\mathbf P_{\mathrm{vis}}),
\qquad
\mathbf H=\operatorname{Add}_{[M]}(\mathbf H_{\mathrm{vis}}),
\qquad
\mathbf R=\operatorname{Decoder}(\mathbf H).
$$

복원 목표 $\hat{\mathbf p}_i$는 위치 $i$의 워크 $w_i$를 부분구조 인코더의 지수이동평균(exponential moving average, EMA) 모델에 통과시킨 임베딩이다. 식 (7)의 지시 함수는 가린 위치의 예측 벡터와 목표 벡터 사이의 제곱 $\ell_2$ 거리만 손실에 포함한다. 기울기 차단(stop-gradient) 연산자 $\operatorname{sg}$는 손실의 역전파를 목표 임베딩에서 차단하며, 목표 인코더의 가중치는 별도의 EMA 갱신을 따른다.

$$
\mathcal L
=
\frac{1}{n}
\sum_{i=1}^{n}
\operatorname{is\_masked}(\mathbf p_i)
\left\|\mathbf r_i-\operatorname{sg}[\hat{\mathbf p}_i]\right\|_2^2,
\qquad
\hat{\mathbf p}_i=f_{\mathrm{EMA}}(w_i).
$$

복원 벡터와 목표 임베딩을 같은 워크에 대응시키려면 처음에 가린 위치를 디코더 입력 구성과 손실 계산에서 일관되게 사용해야 한다. 식 (7)의 분모는 전체 토큰 수 $n$이다. 가린 위치가 하나 이상이라면 손실은 그 위치들에서 계산한 제곱 $\ell_2$ 거리의 평균에 $|M|/n$을 곱한 값과 같다. 따라서 가린 위치에서의 평균 거리가 같아도 마스킹 비율에 따라 손실 크기는 달라진다.

![랜덤 워크 토큰화와 가시 토큰 인코딩, 마스크 삽입, EMA 목표 복원 과정](/assets/img/posts/scalable-graph-generative-modeling-via-substruct/figure4.png){: w="800" }
_그림 4. 워크 인코더가 각 워크를 토큰 하나로 만들고, 디코더는 가려진 위치에서 해당 워크의 EMA 임베딩을 예측한다._

사전학습의 혼합 증강(mixed augmentation)은 인스턴스마다 특성 수준과 구조 수준에서 각각 한 종류를 적용한다. 특성 수준에서는 일부 특성 값을 0으로 만들거나 노드의 특성 전체를 가린다. 구조 수준에서는 워크 내부에서 노드를 제거하거나 임의의 노드로 교체한다. 증강은 워크 내부 정보를 바꾸고, MSM의 토큰 마스킹은 그중 어떤 워크를 인코더에 보여 줄지 정한다.

다운스트림 과제에서는 복원 디코더를 떼고 모든 부분구조 토큰을 G2PM 인코더에 넣는다. 마지막 층의 토큰 표상을 평균 풀링(mean pooling)한 뒤 선형 예측 헤드에 전달한다.

## 워크 인코더·마스크·복원 목표의 절제 실험

Table 1은 ogbn-arxiv와 ogbg-HIV의 선형 탐침(linear probe) 결과를 정확도(%)로 표기한다. 기준 설정은 워크 인코더로 트랜스포머를 쓰고, 학습형 마스크와 혼합 증강을 적용하며, EMA 임베딩을 제곱 $\ell_2$ 손실로 복원한다. EMA 모멘텀은 $0.99$, 갱신 간격은 10스텝이다.

| 비교 항목 | 설정 | ogbn-arxiv (%) | ogbg-HIV (%) |
|---|---|---:|---:|
| 기준 | 기본 G2PM | 72.3 | 78.7 |
| 워크 토큰화 | GIN | 71.0 | 73.2 |
| 워크 토큰화 | 노드 위치 인코딩 추가 | 72.4 | 78.6 |
| 마스크 벡터 | 고정 벡터 | 71.8 | 76.9 |
| 증강 | 증강 없음 | 70.8 | 73.9 |
| 증강 | 워크 내부 노드 제거, $p=0.8$ | 71.3 | 74.4 |
| 증강 | 워크 내부 노드 교체, $p=0.8$ | 72.1 | 72.4 |
| 복원 목표 | 워크 특성 평균 | 71.4 | 73.5 |
| 복원 목표 | 워크 특성 이어 붙이기 | 71.2 | 64.0 |
| 복원 손실 | $\ell_1$로 변경 | 72.1 | 72.3 |
| 복원 목표 | EMA 임베딩에 위상 복원 추가 | 72.9 | 78.9 |
| EMA 갱신 | 모멘텀 $0.99$, 20스텝마다 갱신 | 72.3 | 76.6 |
| EMA 갱신 | 갱신 없음 | 25.2 | 69.1 |

워크 인코더로는 트랜스포머가 평균 풀링, GRU, GIN보다 두 데이터셋에서 높은 점수를 기록했다. 노드 위치 인코딩(positional encoding)을 추가했을 때 ogbn-arxiv의 라플라시안 방식은 점수가 소폭 올랐고, ogbg-HIV의 랜덤 워크 방식은 소폭 내려갔다. 기본 설정은 이 노드 위치 인코딩을 생략한다.

혼합 증강은 두 데이터셋 모두에서 개별 증강보다 높은 점수를 냈다. 두 구조 증강을 비교하면 ogbn-arxiv에서는 워크 내부 노드 교체가, ogbg-HIV에서는 제거가 앞섰다. 부록 B의 최종 설정에서도 증강 강도는 데이터셋마다 다르다. 예를 들어 ogbn-arxiv와 ogbn-products는 특성 증강 비율이 $0.0$, 구조 증강 비율이 $0.8$이다.

복원 실험에서는 목표 표현과 손실 선택이 ogbg-HIV의 결과를 크게 바꿨다. 특히 워크 특성을 이어 붙인 벡터를 직접 복원하는 설정의 성능이 낮았다. EMA 임베딩 복원에 익명 워크(anonymous walk)의 위상 패턴을 예측하는 병렬 헤드를 추가하자 두 데이터셋에서 점수가 더 올랐다. 모멘텀을 $0.99$로 고정하고 갱신 간격을 20스텝으로 넓혔을 때 ogbn-arxiv의 보고 점수는 같았고 ogbg-HIV의 점수는 내려갔다.

## 가시 토큰을 처리하는 인코더와 얕은 복원 디코더

그림 5(a)의 마스크 오토인코더(masked autoencoder, MAE) 계열 비교에서는 디코더를 한 층으로 고정하고 인코더를 깊게 만들었을 때 두 데이터셋 모두 점수가 높아졌다. 인코더를 세 층으로 고정하고 디코더를 두 층으로 늘리자 두 점수가 모두 내려갔고, ogbg-HIV의 하락 폭이 더 컸다.

| 구조 | 인코더 층 | 디코더 층 | 인코더 파라미터 | 디코더 파라미터 | ogbn-arxiv 점수 | ogbg-HIV 점수 |
|---|---:|---:|---:|---:|---:|---:|
| MAE | 1 | 1 | 약 7.1M | 약 7.1M | 71.1 | 75.9 |
| MAE | 2 | 1 | 약 14.2M | 약 7.1M | 72.2 | 77.6 |
| MAE | 3 | 1 | 약 21.3M | 약 7.1M | 72.3 | 78.7 |
| MAE | 3 | 2 | 약 21.3M | 약 14.2M | 72.0 | 71.9 |
| SimMIM | 3 | 1 | 약 21.3M | 약 0.6M | 71.1 | 74.7 |
| SimMIM | 3 | 2 | 약 21.3M | 약 1.2M | 71.7 | 74.1 |

논문의 기본 구성은 인코더 세 층과 디코더 한 층의 MAE다. 비교한 SimMIM 변형은 이 구성보다 디코더 파라미터가 적고 두 데이터셋의 점수도 낮았다. 그림 5(b)에서 정확도는 마스킹 비율이 높아지면서 전반적으로 올랐고, 마지막 관측점에서는 직전 정점보다 소폭 낮아졌다. 저자들은 여러 워크에서 중복 단서가 나올 수 있어 높은 마스킹 비율이 복원 과제를 더 어렵게 만든다고 해석한다.

식 (3)과 (6)을 함께 보면 가시 토큰 $k$개를 받는 인코더는 헤드마다 $k^2$개의 위치 쌍을 계산한다. 전체 토큰 $n$개를 넣었을 때의 $(k/n)^2$에 해당한다. 디코더는 마스크를 삽입한 전체 길이의 입력을 받아 헤드마다 $n^2$개의 쌍을 계산하며, 사전학습에는 워크 인코딩과 EMA 목표 계산 비용도 들어간다. 부록 B에 따르면 대부분의 실험은 Nvidia A40 GPU 네 대를 장착한 서버에서 진행했다. 기본 학습 설정은 AdamW, 배치 크기 256, 100에폭이며, 실험은 서로 다른 시드로 다섯 번 반복했다.

## 모델 폭과 사전학습 데이터 비율에 따른 정확도

그림 2의 ogbn-arxiv 선형 탐침에서는 G2PM이 평가한 범위에서 파라미터 수가 늘수록 정확도가 올랐고, 60M으로 표기한 지점에서 72.31%를 기록했다. 같은 비교에서 GraphMAE와 BGRL은 모델 크기를 늘렸을 때 일부 구간에서 성능이 하락했다. 폭을 바꾼 Table 1(a)에서도 은닉 차원을 64에서 768로 늘리는 동안 ogbn-arxiv의 점수는 68.2에서 72.3으로, ogbg-HIV의 점수는 69.7에서 78.7로 올랐다. 이 표의 양 끝 설정은 각각 약 0.4M과 약 64.5M 파라미터로 보고됐다.

![모델 파라미터 수에 따른 ogbn-arxiv 선형 탐침 정확도](/assets/img/posts/scalable-graph-generative-modeling-via-substruct/figure2.png){: w="700" }
_그림 2. ogbn-arxiv에서 모델 파라미터 수에 따른 선형 탐침 정확도._

그림 3은 노드 169,343개의 ogbn-arxiv와 2,449,029개의 ogbn-products에서 사전학습 데이터 비율을 바꿨을 때의 결과다. 두 데이터셋에서 G2PM은 평가한 데이터 비율 범위에서 선형 탐침 정확도가 올랐다. GraphMAE와 BGRL은 100%보다 낮은 비율에서 정점을 기록한 뒤 하락했다.

![사전학습 데이터 비율에 따른 ogbn-arxiv와 ogbn-products 선형 탐침 정확도](/assets/img/posts/scalable-graph-generative-modeling-via-substruct/figure3.png){: w="700" }
_그림 3. 두 대규모 그래프에서 사전학습 데이터 사용 비율에 따른 정확도._

## 노드·그래프 분류에서의 사전학습 효과와 워크 수용 범위

동종 선호(homophily) 그래프의 노드 분류에서는 전체 그래프로 사전학습한 뒤 노드 임베딩을 고정하고 분류기를 학습했다. Pubmed, Photo, Computers에는 10/10/80 무작위 분할을, WikiCS, Flickr, ogbn-arxiv, ogbn-products에는 공식 분할을 사용했다. Table 2의 일곱 데이터셋 평균 순위는 G2PM이 2.0, 지도학습 GPM이 1.3이었다.

| 데이터셋 | G2PM 정확도 (%) | G2PM 사전학습 없음 (%) | 자기지도 비교군 최고 정확도 (%) |
|---|---:|---:|---|
| Computers | 88.8 ± 0.3 | 87.1 ± 0.3 | GraphMAE 89.2 ± 0.5 |
| ogbn-arxiv | 72.31 ± 0.07 | 69.64 ± 0.08 | GraphMAE 2 71.89 ± 0.03 |
| ogbn-products | 80.56 ± 0.01 | 76.90 ± 0.16 | GraphMAE 2 79.33 ± 0.01 |

Computers에서는 GraphMAE가 앞섰다. ogbn-arxiv와 ogbn-products에서는 G2PM이 자기지도 비교군을 앞섰고, 사전학습 유무에 따른 점수 차이도 Computers보다 컸다. 그림 6은 ogbn-arxiv에서 전체 모델을 미세조정하는 별도의 비교다. 사전학습 가중치로 시작한 모델의 정확도 곡선이 처음부터 학습한 모델보다 높았다.

이종 선호(heterophily) 그래프에서는 Chameleon, Actor, Pokec으로 수용 범위(receptive field)의 영향을 비교했다. 그림 7에서 GraphMAE의 층 수가 $k$인 설정은 G2PM의 워크 길이가 $2^k$인 설정에 대응한다. G2PM은 세 데이터셋에서 비교한 모든 설정에서 GraphMAE보다 높은 정확도를 기록했다. G2PM의 점수는 워크가 길어질수록 Chameleon과 Pokec에서 올랐으며, Actor에서는 뚜렷한 추세가 나타나지 않았다.

그래프 분류에서는 HIV, PCBA, SIDER, MUV, ClinTox의 공개 분할과 IMDB-B, REDDIT-M12K의 80/10/10 무작위 분할을 사용해 선형 탐침으로 평가했다. G2PM은 Table 3의 일곱 데이터셋에서 자기지도 비교군을 앞섰다. 아래 표의 앞 세 행은 해당 데이터셋의 최고 자기지도 비교군을 보여 주며, 마지막 행은 REDDIT-M12K에서 G2PM보다 높은 점수를 낸 지도학습 GPM을 보여 준다.

| 데이터셋 | G2PM 점수 | G2PM 사전학습 없음 | 비교 모델과 점수 |
|---|---:|---:|---|
| HIV | 78.7 ± 0.1 | 69.8 ± 0.1 | GraphMAE 77.8 ± 0.9 |
| PCBA | 75.6 ± 0.1 | 68.4 ± 0.0 | InfoGCL 74.6 ± 0.7 |
| ClinTox | 86.6 ± 0.8 | 80.0 ± 1.8 | GraphMAE 84.8 ± 0.5 |
| REDDIT-M12K | 41.8 ± 0.3 | 37.5 ± 0.3 | 지도학습 GPM 43.1 ± 0.3 |

## 선형 투영을 이용한 전이와 텍스트 정렬을 이용한 공동 사전학습

도메인 간 전이에서는 출발 그래프에서 사전학습하고 목표 그래프에서 전체 모델을 미세조정했다. 그래프마다 특성 공간이 달라, 저자들은 사전학습 인코더 앞에 학습 가능한 선형 투영층을 붙였다. 이 층도 목표 그래프에서 인코더와 함께 갱신했다. Table 4의 캡션은 괄호 안의 변화량을 목표 그래프에서 처음부터 학습한 경우와의 차이로 설명한다.

| 사전학습 → 목표 | G2PM 점수 | Table 4의 기준 대비 변화량 | 비교군 최고 점수 |
|---|---:|---:|---|
| ogbn-arxiv → ogbn-products | 81.3 | +0.7 | GPM 82.0 |
| ogbn-arxiv → HIV | 76.8 | 1.9 하락 | GraphMAE 74.7 |
| HIV → ogbn-arxiv | 72.6 | +0.3 | GPM 71.4 |
| HIV → PCBA | 77.9 | +2.3 | GPM 76.4 |

G2PM은 네 방향 중 세 방향에서 양의 변화량을 보였다. ogbn-arxiv에서 HIV로 옮긴 G2PM은 전이한 비교 모델들보다 높은 점수를 기록했고, Table 4의 목표 그래프 기준보다 1.9 낮았다. 이 기준은 78.7로 역산되며, Table 3에서 별도로 평가한 ‘사전학습 없음’ 행의 HIV 점수는 69.8이다. ogbn-products로 옮겼을 때는 G2PM의 점수가 표의 기준보다 올랐고, 전이 후 최고 점수는 GPM이 기록했다.

Table 5의 공동 사전학습에서는 공통 텍스트 인코더로 각 그래프의 노드 설명을 같은 특성 공간에 투영했다. 표의 사전학습 데이터는 Arxiv, FB15K237, ChemBL이며, 다운스트림 평가 데이터는 Arxiv, FB15K237, HIV다.

| 모델 | Arxiv | FB15K237 | HIV |
|---|---:|---:|---:|
| GFT | 71.9 ± 0.1 | 89.3 ± 0.2 | 72.3 ± 2.0 |
| G2PM | 72.5 ± 0.1 | 88.9 ± 0.5 | 74.1 ± 1.3 |

이 조건에서 G2PM은 Arxiv와 HIV에서 비교 모델 중 가장 높은 점수를, FB15K237에서는 GFT에 이어 두 번째 점수를 기록했다.

## 부분구조 토큰의 순서와 토크나이저 학습

현재 G2PM은 순서가 정의되지 않은 부분구조 토큰 집합에서 가린 토큰을 복원한다. 저자들은 부분구조 사이에 순서를 부여해 다음 토큰 예측으로 확장하는 방법과, 랜덤 워크 샘플링을 학습 가능한 적응형 토크나이저로 확장하는 방법을 후속 과제로 제시한다.
