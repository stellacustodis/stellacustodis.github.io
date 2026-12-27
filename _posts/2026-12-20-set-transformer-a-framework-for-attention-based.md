---
title: "Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks"
seo_title: "Set Transformer 논문 리뷰: 집합을 다루는 순열 불변 어텐션"
date: 2026-12-20 10:00:00 +0900
permalink: /posts/set-transformer-a-framework-for-attention-based/
categories:
  - AI
  - Paper Review
tags: [paper-review, attention, permutation-invariance, set-learning, inducing-points]
description: "Set Transformer는 자기 어텐션 기반 SAB·ISAB 인코더와 학습된 seed 벡터를 질의로 쓰는 PMA 디코더로 순열 불변 집합 함수를 만든다. inducing point로 자기 어텐션 비용을 O(n²)에서 O(nm)으로 줄이고, 문자 세기·클러스터링·이상 탐지·점군 분류에서 풀링 기반 구조와 비교한다."
related: [pointnet-deep-learning-on-point-sets-for-3d-clas, setvae, paper-review-transformer]
paper:
  authors: "Juho Lee, Yoonho Lee, Jungtaek Kim, Adam R. Kosiorek, Seungjin Choi, Yee Whye Teh"
  venue: "ICML 2019"
  presentation: "Oral"
  institutions: ["University of Oxford", "AITRICS", "Kakao Corporation", "POSTECH", "Oxford Robotics Institute"]
  notable_authors: ["Yee Whye Teh"]
---

Set Transformer는 원소 순서와 무관한 답을 내야 하는 집합 입력 문제를 위한 신경망으로, 인코더와 디코더를 모두 어텐션(attention)으로 구성한다. 기존 집합 풀링 구조는 원소를 하나씩 독립적으로 임베딩한 뒤 평균·합·최댓값으로 모으기 때문에, 원소 사이의 상호작용 정보 일부를 인코딩 단계에서 버리게 된다. 논문은 이 상호작용을 자기 어텐션(self-attention)으로 인코딩한다. 그 비용은 희소 가우시안 과정(sparse Gaussian process)의 inducing point에서 착안한 블록으로 줄이는데, 집합 크기 $n$에 대한 이차에서 선형으로 낮아진다. 집계 단계도 학습되는 seed 벡터를 질의로 쓰는 다중 헤드 어텐션으로 바꾼다.

## 원소별 임베딩을 풀링하는 집합 구조가 놓치는 원소 간 상호작용

집합 입력 문제는 원소들의 집합을 받아 집합 전체에 대한 목표값을 낸다. 논문은 다중 인스턴스 학습(multiple instance learning)과 3D 형상 인식을 예로 든다. 메타러닝 문제도 집합 입력 과제로 볼 수 있다. 한 과제의 학습 데이터셋이 곧 입력 집합이 되기 때문이다. few-shot 이미지 분류가 그 예로, support set 이미지로 분류기를 만들고 query 이미지로 평가한다. 집합 입력 모델은 두 조건을 만족해야 한다. 첫째, 원소 순서를 어떻게 바꿔도 출력이 같아야 한다(순열 불변성, permutation invariance). 둘째, 크기가 제각각인 집합을 받을 수 있어야 한다. 논문은 고전적인 피드포워드 신경망이 두 조건을 모두 어기고 RNN은 입력 순서에 민감하다고 지적한다.

두 조건을 함께 만족하는 기존 구조를 논문은 집합 풀링(set pooling)이라 부른다(Edwards & Storkey, 2017; Zaheer et al., 2017).

$$
\mathrm{net}(\{x_1, \dots, x_n\}) = \rho\big(\mathrm{pool}(\{\phi(x_1), \dots, \phi(x_n)\})\big) \tag{1}
$$

$\phi$는 각 원소에 독립적으로 적용되는 인코더다. $\mathrm{pool}$은 평균·합·최댓값 같은 순서 무관 집계다. $\rho$는 집계 결과를 비선형 처리해 출력을 만드는 디코더다. $\phi$가 원소마다 따로 적용되므로, 이 구조에서 순열 불변성은 $\mathrm{pool}$이 책임진다. 논문 2.1절은 Zaheer et al. (2017)의 결과를 이렇게 소개한다. $\mathrm{pool}$을 합으로 두고 $\rho, \phi$를 연속 함수로 잡으면 모든 순열 불변 함수를 식 (1)로 나타낼 수 있다. 4절 관련 연구에서는 Zaheer et al.이 풀링 구조의 보편성에 대해 부분적 증명(partial proof)을 제공했다고 적고, 풀링 구조의 한계는 Wagstaff et al. (2019)이 더 논의했다고 덧붙인다.

Zaheer et al.은 인코더를 원소별 함수 대신 순열 등변(permutation equivariant) 층으로 쌓아도 불변성이 유지된다는 점도 관찰했다. 인덱스 $\{1,\dots,n\}$의 모든 순열 집합을 $S_n$이라 하자. 함수 $f: X^n \to Y^n$이 모든 $\pi \in S_n$에 대해 $f(\pi x) = \pi f(x)$를 만족하면 순열 등변이다(Definition 1). 등변 층은 입력이 섞인 순서대로 출력을 섞을 뿐이므로, 마지막 $\mathrm{pool}$이 순서를 지우면 전체 출력은 불변이 된다. 논문이 드는 등변 층의 예는 다음과 같다.

$$
f_i(x; \{x_1, \dots, x_n\}) = \sigma_i\big(\lambda x + \gamma\, \mathrm{pool}(\{x_1, \dots, x_n\})\big) \tag{2}
$$

$\lambda, \gamma$는 학습되는 스칼라이고 $\sigma$는 비선형 활성화다. $\lambda x$는 원소 자신의 정보를 싣고, $\gamma\,\mathrm{pool}(\cdot)$은 집합 전체의 요약을 싣는다. 식의 형태상 한 원소가 다른 원소에 대해 얻는 정보는 고정된 풀링 연산이 만든 요약 하나뿐이다.

저자들은 이런 보편성이 있더라도, 원소별 특징 추출기와 단순 풀링만으로 복잡한 사상을 잘 근사할 수 있는지는 분명하지 않다고 본다. 식 (1)은 각 원소를 독립적으로 처리하므로, 논문의 표현대로 원소 간 상호작용에 관한 정보 일부가 버려질 수밖에 없다.

대표 예가 상각 클러스터링(amortized clustering)이다. 점 집합을 받아 그 안의 군집 중심을 바로 출력하는 매개변수화된 사상을 학습하는 문제다. 이 사상은 각 점을 해당 군집에 배정하면서, 여러 군집이 입력의 겹치는 부분집합을 중복해서 설명하지 않도록 하는 explaining away 패턴도 모델링해야 한다. 그래서 클러스터링은 보통 무작위로 초기화한 군집을 수렴할 때까지 다듬는 반복 알고리즘으로 푼다. 집합 풀링 신경망도 공간을 양자화하도록 학습하면 이 사상을 근사할 수 있다. 하지만 그 양자화는 입력 집합의 내용에 따라 달라질 수 없다. 저자들은 이 점이 해의 품질을 제한하고 최적화를 어렵게 할 수 있다고 보며, 풀링 구조가 과소적합(under-fitting)을 겪는다는 것을 5절 실험으로 보이겠다고 한다.

원소 간 상호작용을 직접 다룬 선행 구조도 있다. Santoro et al. (2017)의 relational network는 모든 원소 쌍의 상호작용을 합으로 풀링하지만 고차 상호작용은 다루지 않는다. Ma et al. (2018)은 비디오 속 객체 간 상호작용을 Transformer로 모델링한 뒤, 평균 풀링한 특징을 LSTM에 넣는다.

이 절에 쓰인 식의 유도는 [등변성과 구면조화](/posts/math-equivariance/)에서 다룬다.

## 위치 인코딩을 뺀 Transformer 블록으로 만든 MAB와 SAB

Set Transformer의 모든 블록은 하나의 어텐션 연산에서 출발한다. 원소 $n$개짜리 집합에 대응하는 질의 $Q \in \mathbb{R}^{n\times d_q}$가 있고, 키·값 쌍은 $n_v$개로 $K \in \mathbb{R}^{n_v \times d_q}$, $V \in \mathbb{R}^{n_v\times d_v}$라 하자. 어텐션은 다음과 같다.

$$
\mathrm{Att}(Q,K,V;\omega) = \omega\left(QK^\top\right)V \tag{3}
$$

$QK^\top \in \mathbb{R}^{n\times n_v}$는 질의와 키의 모든 쌍에 대한 내적 유사도다. 활성화 함수 $\omega$가 이를 가중치로 바꾸고, 출력은 $V$의 행들을 가중합한 것이 된다. 질의와 내적이 큰 키에 대응하는 값일수록 가중치가 크다. 출력 행 수는 질의 행 수 $n$을 따르고, 키·값 개수 $n_v$는 $n$과 달라도 된다. 뒤의 ISAB와 PMA는 이 성질 위에 서 있다.

다중 헤드 어텐션(multi-head attention)은 $Q, K, V$를 $h$개의 저차원 공간으로 사영하고, 사영마다 어텐션을 따로 계산한 뒤 결과를 이어 붙여 선형 변환한다.

$$
\mathrm{Multihead}(Q,K,V;\lambda,\omega) = \mathrm{concat}(O_1,\cdots,O_h)W^O \tag{4}
$$

$$
O_j = \mathrm{Att}(QW_j^Q, KW_j^K, VW_j^V; \omega_j) \tag{5}
$$

학습 파라미터는 $\lambda = \{W_j^Q, W_j^K, W_j^V\}_{j=1}^h$와 $W^O$다. 크기는 $W_j^Q, W_j^K \in \mathbb{R}^{d_q\times d_q^M}$, $W_j^V \in \mathbb{R}^{d_v\times d_v^M}$, $W^O \in \mathbb{R}^{h d_v^M\times d}$이다. 논문은 이후 전체에서 $d_q = d_v = d$, $d_q^M = d_v^M = d/h$로 둔다. 따로 밝히지 않으면 $\omega_j(\cdot) = \mathrm{softmax}(\cdot/\sqrt{d})$를 쓰며, 논문은 이 스케일된 softmax가 대부분의 설정에서 안정적으로 동작했다고 적는다. 헤드 하나의 차원은 $d/h$인데 스케일 분모는 $\sqrt{d}$라는 점은 구현할 때 따로 확인해야 하는 지점이다.

두 집합을 나타내는 행렬 $X, Y$에 대해 Multihead Attention Block(MAB)을 다음과 같이 정의한다.

$$
\mathrm{MAB}(X,Y) = \mathrm{LayerNorm}(H + \mathrm{rFF}(H)) \tag{6}
$$

$$
H = \mathrm{LayerNorm}(X + \mathrm{Multihead}(X,Y,Y;\omega)) \tag{7}
$$

$X$가 질의이고 $Y$가 키이자 값이다. 각 항의 역할은 다음과 같다.

- $\mathrm{Multihead}(X,Y,Y)$: $X$의 각 행이 $Y$ 전체를 참조해 정보를 모은다. 원소 사이의 정보 교환은 이 항에서만 일어난다.
- 잔차 $X + (\cdot)$: 원소 자신의 표현을 보존한다. 식 (2)의 $\lambda x$와 같은 자리로 볼 수 있다.
- $\mathrm{rFF}$: 각 행을 독립적이고 동일하게 처리하는 행별(row-wise) 피드포워드 층이다. 원소 사이를 섞지 않는다.
- $\mathrm{LayerNorm}$: layer normalization(Ba et al., 2016).

MAB는 Transformer 인코더 블록에서 위치 인코딩(positional encoding)과 드롭아웃을 뺀 형태다. 본문은 두 요소를 뺀 이유를 따로 설명하지 않는다. 위치 인코딩은 원소의 인덱스를 표현에 넣는 장치이므로, 이를 빼야 출력이 원소 순서에 묶이지 않는다고 해석할 수 있다.

정의에서는 $X, Y \in \mathbb{R}^{n\times d}$로 적었지만, 식 (9)~(11)은 행 수가 다른 두 행렬에 MAB를 적용한다. 식 (3)과 $W^O$의 크기를 따라가 보면 이유가 보인다. $\mathrm{Multihead}(X,Y,Y)$의 출력은 ($X$의 행 수)$\times d$이므로, 잔차 덧셈은 $X$의 행 수와 상관없이 성립한다. 필요한 조건은 두 입력의 열 수가 $d$라는 것뿐이고, $Y$의 행 수는 자유롭다.

Set Attention Block(SAB)은 MAB의 두 입력에 같은 집합을 넣은 것이다.

$$
\mathrm{SAB}(X) := \mathrm{MAB}(X,X) \tag{8}
$$

SAB는 집합 안 원소끼리 자기 어텐션을 수행해 같은 크기의 집합을 낸다. 출력이 원소 쌍의 상호작용 정보를 담으므로, SAB를 쌓으면 더 고차의 상호작용을 인코딩할 수 있다. 저자들은 $Q=K=V=X$이므로 SAB가 $X$에 대한 잔차 블록으로 퇴화할 수도 있다고 인정하면서, 실제로는 헤드 안의 선형 사영(식 (3), (5)) 덕분에 더 복잡한 함수를 학습한다고 설명한다. 대가는 $O(n^2)$ 시간 복잡도다. $n\times n$ 점수 행렬을 계산해야 하기 때문이다. 저자들은 $n \gg 1$인 큰 집합에서는 이 비용이 지나치게 클 수 있다고 본다.

## 학습되는 inducing point m개를 거쳐 O(n²)를 O(nm)으로 줄이는 ISAB

Induced Set Attention Block(ISAB)은 입력 집합 $X\in\mathbb{R}^{n\times d}$ 외에 $d$차원 벡터 $m$개, 즉 $I\in\mathbb{R}^{m\times d}$를 둔다. 이 inducing point는 ISAB 자체에 속한 학습 파라미터이며, 네트워크의 다른 파라미터와 함께 학습된다.

$$
\mathrm{ISAB}_m(X) = \mathrm{MAB}(X,H) \in \mathbb{R}^{n\times d} \tag{9}
$$

$$
H = \mathrm{MAB}(I,X) \in \mathbb{R}^{m\times d} \tag{10}
$$

계산은 두 단계로 진행된다. 식 (10)에서는 $I$가 질의가 되어 입력 집합 $X$를 참조하고, 그 결과 $H$는 $X$의 정보를 담은 벡터 $m$개가 된다. 식 (9)에서는 다시 $X$가 질의가 되어 $H$를 참조하고, 원소 $n$개의 출력을 만든다. 점수 행렬은 식 (10)에서 $m\times n$, 식 (9)에서 $n\times m$이므로 블록의 시간 복잡도는 $O(nm)$이다. 그 대신 원소 $x_a$와 $x_b$ 사이의 정보는 직접 오가지 않고 $m$개 벡터 $H$를 거쳐서만 전달된다.

저자들은 이 구조를 저랭크 사영(low-rank projection)이나 오토인코더에 비유한다. 입력 $X$를 저차원 객체 $H$로 사영했다가 다시 출력으로 복원한다는 점은 같고, 차이는 목표에 있다. 그 방법들의 목표는 복원이고, ISAB의 목표는 최종 과제에 좋은 특징이다. 저자들은 학습된 inducing point가 입력을 설명하는 전역 구조를 인코딩하기를 기대한다. 2D 평면의 상각 클러스터링이라면 inducing point가 평면에 적절히 퍼진 점이 될 수 있고, 그러면 인코더는 원소들을 이 격자점들과의 근접성을 통해 간접적으로 비교할 수 있다.

학습 벡터가 데이터와 직접 상호작용한다는 발상은 희소 가우시안 과정의 inducing point 방법(Snelson & Ghahramani, 2005)과 행렬 분해의 Nyström 방법(Fowlkes et al., 2004)에 느슨하게 기대고 있다. 저자들은 $m$개의 inducing point를 어텐션으로 접근하는 독립 메모리 셀로 볼 수도 있다고 한다. differential neural dictionary(Pritzel et al., 2017)는 이전 경험을 키·값 쌍으로 저장해 질의를 처리하는데, ISAB는 이 발상을 뒤집어 질의 $I$를 저장하고 입력 특징을 키·값으로 쓰는 구조다.

논문은 SAB와 $\mathrm{ISAB}_m$이 모두 순열 등변이라고 명시한다(Property 1). 이 성질은 식 (3)의 형태에서 나온다. 식 (3)의 설명대로 $\omega$가 각 질의마다 키 방향으로 가중치를 정해 값을 가중합한다고 읽으면, 질의 $q_i$의 출력은 $\sum_l w_{il} v_l$이다. 가중치 $w_{il}$은 $q_i$와 키 집합으로 정해지고, softmax의 분모도 키 전체에 대한 합이다. 여기서 두 가지가 따라 나온다.

- 키·값 행을 같은 순열로 섞으면 합하는 순서만 바뀌므로 각 질의의 출력은 그대로다.
- 질의 행을 섞으면 출력 행이 같은 순열로 섞인다.

식 (10)에서 $X$는 키·값으로만 쓰이므로 $H$는 $X$의 행 순서와 무관하다. 식 (9)에서 $X$는 질의로 쓰이므로 출력이 $X$의 순서를 따라간다.

같은 정의에 $m=1$을 대입해 풀어쓰면 inducing point가 하는 일이 더 선명해진다. 식 (10)의 $H\in\mathbb{R}^{1\times d}$는 단일 질의 $I$가 $X$의 모든 행에 가중치를 주어 모은 집합 요약이다. 식 (9)의 $\mathrm{MAB}(X,H)$에서는 키가 $H$ 한 행뿐이므로, 키 방향으로 정규화한 softmax 가중치는 모든 질의 행과 모든 헤드에서 1이 된다. 그러면 다중 헤드 출력은 모든 원소에 똑같은 벡터 $c$가 된다. $c$는 각 헤드의 $HW_j^V$를 이어 붙여 $W^O$를 곱한 것이다. 각 원소는 $x_i + c$를 거쳐 정규화와 rFF로 넘어간다. 원소 자신에 집합 요약을 더한다는 점에서 식 (2)의 $\lambda x + \gamma\,\mathrm{pool}(\cdot)$과 같은 꼴이고, 차이는 요약을 고정된 평균·최댓값이 아니라 학습된 질의의 어텐션으로 얻는다는 점이다. $m$을 늘리면 각 원소는 $m$개의 요약 벡터 중 무엇을 얼마나 참조할지 고를 수 있게 된다.

어텐션 점수 행렬의 원소 수만 세면 SAB는 $n^2$이고, ISAB는 식 (10)과 식 (9)를 합쳐 $2nm$이다. 이 기준에서 ISAB가 더 작으려면 $n > 2m$이어야 한다. 이 비교에는 사영과 rFF 비용을 넣지 않았고, ISAB 하나는 MAB 두 개로 이루어진다. 따라서 $n$이 $m$에 가까운 작은 집합에서는 SAB 대비 비용 이득이 없거나 오히려 비용이 커질 수 있다.

이 절에 쓰인 원리는 [복잡도와 분할 상환 분석](/posts/cs-complexity/)에서 다룬다.

## 학습되는 seed 벡터를 질의로 쓰는 PMA와 풀링 뒤의 SAB

순열 불변 네트워크의 흔한 집계 방식은 특징 벡터의 차원별 평균이나 최댓값이다. Set Transformer는 대신 학습 가능한 seed 벡터 $k$개, 즉 $S\in\mathbb{R}^{k\times d}$에 다중 헤드 어텐션을 적용해 집계한다. 인코더가 만든 특징 집합을 $Z\in\mathbb{R}^{n\times d}$라 하면, Pooling by Multihead Attention(PMA)은 다음과 같다.

$$
\mathrm{PMA}_k(Z) = \mathrm{MAB}(S, \mathrm{rFF}(Z)) \tag{11}
$$

질의가 $S$이므로 출력은 $n$과 무관하게 항상 $k$개 항목이다. $Z$는 행별 rFF를 거친 뒤 키·값으로만 들어가므로, 앞 절의 논리대로 출력은 $Z$의 행 순서와 무관하다. 고정 크기 출력과 순열 불변성이 같은 구조에서 함께 나오는 셈이다.

대부분의 과제에는 seed 하나($k=1$)를 쓴다. 상각 클러스터링처럼 서로 연관된 출력 $k$개가 필요한 문제에는 seed $k$개를 쓰고, $k$개 출력 사이의 상호작용까지 모델링하려고 풀링 뒤에 SAB를 붙인다.

$$
H = \mathrm{SAB}(\mathrm{PMA}_k(Z)) \tag{12}
$$

논문 도입부는 여러 출력이 서로 의존하는 문제의 예로 메타 클러스터링을 든다. 각 군집 중심의 의미가 다른 군집에 대한 상대 위치에 크게 좌우된다는 것이다. 저자들은 풀링 뒤의 자기 어텐션이 군집 사이의 explaining away를 모델링하는 데 도움이 된다는 점을 뒤의 실험으로 보이겠다고 한다.

어텐션으로 집계하는 또 다른 동기는 원소마다 목표값에 미치는 영향이 같지 않다는 점이다. 실수 집합의 최댓값을 맞히는 문제에서는 가장 큰 원소 하나만으로 답이 정해지므로, 집계 단계에서 그 원소를 찾아 어텐션하는 편이 유리하다.

어텐션 가중합으로 집합을 풀링하는 선행 연구로는 Vinyals et al. (2016), 다중 시점 3D 재구성을 위한 AttSets(Yang et al., 2018), 어텐션 기반 가중합 풀링을 다중 인스턴스 학습에 쓴 Ilse et al. (2018)이 있다. 저자들은 seed 하나와 단일 헤드를 쓰는 PMA가 대략 이들 방법에 해당한다고 보고, 차이로 두 가지를 든다. 하나는 집계에 다중 헤드 어텐션을 쓴다는 점이고, 다른 하나는 여러 출력 사이의 상관을 위해 풀링 뒤에 자기 어텐션을 적용한다는 점이다. 실험의 rFF + Dotprod 기준선이 이 선행 계열에 해당한다.

## SAB·ISAB 인코더와 PMA 디코더의 조립, 그리고 구현에서 어긋나기 쉬운 지점

인코더는 SAB나 ISAB를 쌓아 만든다.

$$
\mathrm{Encoder}(X) = \mathrm{SAB}(\mathrm{SAB}(X)) \tag{13}
$$

$$
\mathrm{Encoder}(X) = \mathrm{ISAB}_m(\mathrm{ISAB}_m(X)) \tag{14}
$$

블록을 $\ell$개 쌓으면 시간 복잡도는 SAB가 $O(\ell n^2)$, ISAB가 $O(\ell nm)$이다. 인코더는 $X\in\mathbb{R}^{n\times d_x}$를 $Z\in\mathbb{R}^{n\times d}$로 바꾸고, 디코더는 이를 벡터 하나 또는 벡터 집합으로 모아 피드포워드 층에 넣는다.

$$
\mathrm{Decoder}(Z;\lambda) = \mathrm{rFF}(\mathrm{SAB}(\mathrm{PMA}_k(Z))) \in \mathbb{R}^{k\times d} \tag{15}
$$

$$
\mathrm{PMA}_k(Z) = \mathrm{MAB}(S, \mathrm{rFF}(Z)) \in \mathbb{R}^{k\times d} \tag{16}
$$

논문은 이 대목에서 seed가 여러 개($k>1$)인 PMA 뒤에는 SAB를 둬야 $k$개 출력의 상관을 모델링할 수 있다고 다시 강조한다.

인코더 블록(SAB, ISAB)이 모두 순열 등변이므로 인코더 $X\to Z$도 등변이고, 디코더의 PMA는 순열 불변이다. 따라서 Set Transformer 전체는 순열 불변이다(Proposition 1). 논문은 Set Transformer가 순열 불변 함수의 보편 근사기(universal approximator)라는 Proposition 2도 제시하는데, 증명은 보충 자료로 넘긴다. 본문은 순열 불변 함수의 보편 근사에 관한 기존 결과 위에서 증명한다고만 밝히므로, 어떤 가정과 구성으로 보편성이 성립하는지는 본문만으로 따라갈 수 없다.

식 (3)~(16)을 실행 순서대로 옮기면 다음과 같다.

```python
# 기호는 식 (3)~(16)을 따른다. d: 모델 차원, h: 헤드 수, 헤드 차원 d/h
# MAB 내부의 rFF·layernorm, PMA 입력의 rFF_pma, 출력의 rFF_out,
# ISAB의 I, PMA의 S는 블록마다 자기 파라미터를 가진다.

def multihead(Q, K, V):                  # Q: (n_q, d), K, V: (n_kv, d)
    outs = []
    for j in range(h):
        q, k, v = Q @ Wq[j], K @ Wk[j], V @ Wv[j]  # (n_q, d/h), (n_kv, d/h), (n_kv, d/h)
        A = softmax_over_keys(q @ k.T / sqrt(d))  # (n_q, n_kv), 분모는 sqrt(d)
        outs.append(A @ v)                         # (n_q, d/h)
    return concat_features(outs) @ Wo              # (n_q, d), 식 (4)

def MAB(X, Y):                           # X: (n_x, d) 질의, Y: (n_y, d) 키·값
    H = layernorm(X + multihead(X, Y, Y))          # 식 (7)
    return layernorm(H + rFF(H))                   # 식 (6), (n_x, d)

def SAB(X):                              # (n, d) -> (n, d), 점수 행렬 (n, n)
    return MAB(X, X)                               # 식 (8)

def ISAB(X, I):                          # X: (n, d), I: (m, d)
    H = MAB(I, X)                                  # (m, d), 점수 행렬 (m, n), 식 (10)
    return MAB(X, H)                               # (n, d), 점수 행렬 (n, m), 식 (9)

def PMA(Z, S):                           # Z: (n, d), S: (k, d)
    return MAB(S, rFF_pma(Z))                      # (k, d), 식 (11)

def set_transformer(X):                  # X: (n, d), d_x를 d로 맞추는 단계는 식 (13)~(16)에 없다
    Z = ISAB(ISAB(X, I_1), I_2)                    # 식 (14), 또는 SAB(SAB(X)) 식 (13)
    return rFF_out(SAB(PMA(Z, S)))                 # 식 (15), (k, d)
```

이 흐름에서 원문 식과 어긋나기 쉬운 지점은 다음과 같다.

- **입력 차원**: MAB의 두 입력은 열 수가 $d$여야 하지만, 원 입력 $X\in\mathbb{R}^{n\times d_x}$를 $d$차원으로 맞추는 처리는 식 (13)~(16)에 드러나 있지 않다. 클러스터링 실험의 경우 저자들은 네트워크 구조 세부를 보충 자료에 두었다고 밝힌다.
- **파라미터 소유**: 3.1절은 각 블록이 자기 파라미터를 갖는다고 하고, inducing point를 ISAB의 일부로 정의한다. 이를 따르면 식 (14)처럼 ISAB를 두 번 쌓을 때 $I$도 두 벌이다. ISAB 하나는 MAB 두 개(식 (9), (10))로 이루어진다.
- **디코더의 rFF 두 개**: PMA 안에서 $Z$에 먼저 적용하는 rFF(식 (16), 코드의 `rFF_pma`)와 마지막 출력 rFF(식 (15), 코드의 `rFF_out`)는 서로 다른 층이다.

> 기호가 여러 뜻으로 쓰인다. $\lambda$는 식 (2)의 학습 스칼라, 식 (4)의 다중 헤드 사영 파라미터 집합, 식 (15)·(18)의 네트워크 파라미터, 문자 세기 실험의 포아송 rate를 가리킨다. $H$는 식 (7)의 MAB 내부 중간값, 식 (10)의 변환된 inducing point, 식 (12)의 디코더 중간 출력을 가리킨다. 아래 그림 2의 $\mathrm{ISAB}_n$에서 $n$은 집합 크기가 아니라 inducing point 수다.
{: .prompt-info }

## 인코더·디코더 교차 비교와 최댓값 회귀

실험은 인코더에 어텐션을 쓰는지, 디코더에 어텐션을 쓰는지 두 축을 교차해 비교한다. 모든 실험은 다섯 번 반복하고, 해당 테스트 데이터셋에서 성능을 보고한다. 따로 밝히지 않으면 "단순 풀링"은 평균 풀링이다. 아래 표에서 SAB·ISAB·PMA가 들어간 구성이 논문의 제안이며, 실험 절에서 "Set Transformer"라고 부르는 것은 SAB(ISAB) + PMA 구성이다.

| 구성 | 인코더 | 디코더 |
|---|---|---|
| rFF + Pooling (Zaheer et al., 2017) | rFF | 단순 풀링 + rFF |
| rFFp-mean / rFFp-max + Pooling (Zaheer et al., 2017) | rFF의 순열 등변 변형 | 단순 풀링 + rFF |
| rFF + Dotprod (Yang et al., 2018; Ilse et al., 2018) | rFF | 내적 어텐션 가중합 풀링 + rFF |
| SAB (ISAB) + Pooling | SAB(ISAB) 스택 | 단순 풀링 + rFF |
| rFF + PMA | rFF | PMA + SAB 스택 |
| SAB (ISAB) + PMA | SAB(ISAB) 스택 | PMA + SAB 스택 |

결과 표의 ± 뒤 값이 어떤 통계량인지는 본문 표 설명에 적혀 있지 않다.

첫 실험은 어텐션 집계가 단순 풀링보다 나은지 보는 장난감 문제다. 모델은 실수 집합 $\{x_1,\dots,x_n\}$을 받아 $\max(x_1,\dots,x_n)$을 맞히고, 예측 $p$에 대해 $\lvert p-\max(x_1,\dots,x_n)\rvert$를 손실로 쓴다. 단순 풀링 모델은 풀링 연산만 max, mean, sum으로 바꿔 만든다.

| 구성 | MAE |
|---|---|
| rFF + Pooling (mean) | 2.133 ± 0.190 |
| rFF + Pooling (sum) | 1.902 ± 0.137 |
| rFF + Pooling (max) | 0.1355 ± 0.0074 |
| SAB + PMA | 0.2085 ± 0.0127 |

평균·합 풀링은 MAE가 크다. max 풀링 모델은 인코더가 항등 함수만 배우면 출력을 정확히 맞힐 수 있어 가장 좋은 성능을 낸다. SAB + PMA의 MAE 0.2085는 평균·합 풀링보다 훨씬 작지만 max 풀링의 0.1355보다는 크다. 저자들은 이를 max 풀링에 견줄 만한 성능으로 보고, 어텐션이 최대 원소를 찾아 집중하도록 학습할 수 있다는 근거로 든다. 정답과 같은 형태의 집계(max)를 미리 고를 수 있는 과제에서는 학습된 어텐션 집계가 그 성능에 이르지 못했다는 결과이기도 하다.

## Omniglot 고유 문자 세기: SAB 인코더의 효과와 inducing point 수

저자들은 원소 간 상호작용을 모델링하는 능력을 시험하려고, 입력 집합 안의 서로 다른 원소 개수를 세는 과제를 새로 만든다. Omniglot은 여러 알파벳의 손글씨 문자 1,623종으로 이루어지며, 문자마다 이미지가 20장이다. 학습·검증·테스트는 문자 단위로 나누고, 학습 문자 클래스의 이미지로만 학습한다. 입력 집합은 이미지 6~10장을 뽑아 만들고, 모델은 집합 안의 서로 다른 문자 수를 예측한다.

예측에는 포아송 회귀를 쓴다. 신경망 출력이 rate $\lambda$가 되고, 로그우도를 확률적 경사 상승으로 최대화한다. 평가는 테스트 문자에서 뽑은 집합으로 하며, 정확도는 네트워크가 정한 포아송 분포의 최빈값이 실제 문자 수와 일치하는 빈도다.

![Omniglot에서 무작위로 뽑은 이미지 20장 예시](/assets/img/posts/set-transformer-a-framework-for-attention-based/figure2.png){: w="700" }
_그림 1. 무작위로 뽑은 Omniglot 이미지 20장으로, 서로 다른 문자 14개가 들어 있다. 개수를 세려면 같은 문자의 서로 다른 손글씨를 하나로 묶어야 하므로, 원소끼리의 비교가 과제의 핵심이 된다._

| 구성 | 정확도 |
|---|---|
| rFF + Pooling | 0.4382 ± 0.0072 |
| rFFp-mean + Pooling | 0.4617 ± 0.0076 |
| rFFp-max + Pooling | 0.4359 ± 0.0077 |
| rFF + Dotprod | 0.4471 ± 0.0076 |
| rFF + PMA | 0.4572 ± 0.0076 |
| SAB + Pooling | 0.5659 ± 0.0077 |
| SAB + PMA | 0.6037 ± 0.0075 |

rFF + Pooling(0.4382)에서 출발해 인코더만 SAB로 바꾸면 0.5659, 디코더만 PMA로 바꾸면 0.4572다. 이 과제에서는 인코더 쪽 자기 어텐션의 효과가 더 크다. 둘을 함께 바꾼 SAB + PMA가 0.6037로 가장 높고, SAB 인코더에서도 디코더를 PMA로 바꾸면 0.5659에서 0.6037로 오른다.

저자들은 inducing point 수 $n$을 바꿔 가며 $\mathrm{ISAB}_n$ + PMA도 학습했다(그림 2). inducing point를 하나만 쓴 $\mathrm{ISAB}_1$ + PMA도 rFF + Pooling과 rFF + PMA를 앞섰고, inducing point를 늘릴수록 성능이 오르는 경향이 있다고 보고한다. 앞의 $m=1$ 풀어쓰기를 적용하면 $\mathrm{ISAB}_1$은 원소마다 학습된 집합 요약을 더해 주는 등변 층이다. 원소를 독립적으로 처리하는 rFF 인코더와는 이 점에서 구조적으로 다르다고 해석할 수 있다.

![inducing point 수에 따른 ISAB + PMA의 정확도](/assets/img/posts/set-transformer-a-framework-for-attention-based/figure3.png){: w="600" }
_그림 2. 가로축은 inducing point 수, 세로축은 고유 문자 세기 정확도다. 다른 구성은 수평선으로 표시되어 있어, ISAB + PMA가 rFF 기반 구성과 SAB 기반 구성 사이 어디에 놓이는지 비교할 수 있다._

## 가우시안 혼합 상각 최대우도에서 oracle을 넘은 ISAB(16) + PMA

군집 수 $k$인 가우시안 혼합(mixture of Gaussians, MoG)에서 생성된 데이터셋 $X=\{x_1,\dots,x_n\}$의 로그우도는 다음과 같다.

$$
\log p(X;\theta) = \sum_{i=1}^{n}\log\sum_{j=1}^{k}\pi_j\,\mathcal{N}(x_i;\mu_j,\mathrm{diag}(\sigma_j^2)) \tag{17}
$$

목표는 $\theta^*(X) = \arg\max_\theta \log p(X;\theta)$다. 보통은 EM 같은 반복 알고리즘을 수렴할 때까지 돌리지만, 이 실험은 입력 집합 $X$를 $\theta^*(X)$로 바로 보내는 범용 메타 알고리즘을 학습한다. 저자들은 이를 상각된 최대우도 학습(amortized maximum likelihood learning)으로 본다. 집합 입력 네트워크 $f(X;\lambda) = \{\pi(X), \{\mu_j(X),\sigma_j(X)\}_{j=1}^k\}$의 파라미터 $\lambda$는 다음 기댓값을 최대화하도록 학습하고, 기울기는 데이터셋들의 미니배치로 근사한다.

$$
\mathbb{E}_X\left[\sum_{i=1}^{|X|}\log\sum_{j=1}^{k}\pi_j(X)\,\mathcal{N}(x_i;\mu_j(X),\mathrm{diag}(\sigma_j^2(X)))\right] \tag{18}
$$

식 (18)은 식 (17)의 $\theta$ 자리에 네트워크 출력을 넣고, 데이터셋 분포에 대한 기댓값을 취한 것이다. 식에는 정답 파라미터나 군집 레이블이 들어가지 않는다. 또 안쪽 합이 $j$에 대해 대칭이어서, 어느 seed가 어느 군집의 파라미터를 내든 목적함수 값이 같다. 학습 중에 seed와 실제 군집을 짝지을 필요가 없다.

PMA에는 seed 4개($S\in\mathbb{R}^{4\times d}$)를 쓰고, seed 하나가 군집 하나의 파라미터를 낸다. 데이터셋은 두 종류다.

- **합성 2D MoG**: 데이터셋마다 2D 평면 위의 점 $n\in[100,500]$개가 있고, 각 점은 가우시안 네 개 중 하나에서 샘플링된다.
- **CIFAR-100**: 데이터셋마다 무작위로 고른 클래스 네 개에서 뽑은 이미지 $n\in[100,500]$장이 있고, 각 이미지는 사전학습된 VGG에서 얻은 512차원 벡터로 표현된다.

합성 데이터는 데이터 점당 평균 로그우도(LL/data)로, CIFAR-100은 조정 랜드 지수(adjusted rand index, ARI)로 평가한다. 지표 이름 끝의 1은 네트워크 출력에서 EM 업데이트를 한 번 수행한 뒤의 값이고, 0은 EM 없이 네트워크 출력 그대로의 값이다. oracle의 정의도 데이터셋마다 다르다. 합성 데이터에서는 데이터 생성에 실제로 쓴 파라미터의 로그우도이고, CIFAR-100에서는 EM을 수렴할 때까지 돌린 결과다. 괄호 안 숫자는 인코더 ISAB의 inducing point 수다.

| 구성 | 합성 LL0/data | 합성 LL1/data | CIFAR-100 ARI0 | CIFAR-100 ARI1 |
|---|---|---|---|---|
| Oracle | -1.4726 |  | 0.9150 |  |
| rFF + Pooling | -2.0006 ± 0.0123 | -1.6186 ± 0.0042 | 0.5593 ± 0.0149 | 0.5693 ± 0.0171 |
| rFFp-mean + Pooling | -1.7606 ± 0.0213 | -1.5191 ± 0.0026 | 0.5673 ± 0.0053 | 0.5798 ± 0.0058 |
| rFFp-max + Pooling | -1.7692 ± 0.0130 | -1.5103 ± 0.0035 | 0.5369 ± 0.0154 | 0.5536 ± 0.0186 |
| rFF + Dotprod | -1.8549 ± 0.0128 | -1.5621 ± 0.0046 | 0.5666 ± 0.0221 | 0.5763 ± 0.0212 |
| SAB + Pooling | -1.6772 ± 0.0066 | -1.5070 ± 0.0115 | 0.5831 ± 0.0341 | 0.5943 ± 0.0337 |
| ISAB (16) + Pooling | -1.6955 ± 0.0730 | -1.4742 ± 0.0158 | 0.5672 ± 0.0124 | 0.5805 ± 0.0122 |
| rFF + PMA | -1.6680 ± 0.0040 | -1.5409 ± 0.0037 | 0.7612 ± 0.0237 | 0.7670 ± 0.0231 |
| SAB + PMA | -1.5145 ± 0.0046 | -1.4619 ± 0.0048 | 0.9015 ± 0.0097 | 0.9024 ± 0.0097 |
| ISAB (16) + PMA | -1.5009 ± 0.0068 | -1.4530 ± 0.0037 | 0.9210 ± 0.0055 | 0.9223 ± 0.0056 |

이 표에서 읽을 것은 세 가지다.

첫째, CIFAR-100에서는 디코더 교체의 효과가 인코더 교체보다 크다. rFF + Pooling의 ARI0 0.5593은 디코더만 PMA로 바꾸면 0.7612, 인코더만 SAB로 바꾸면 0.5831이 된다. 저자들은 결과를 종합해 PMA의 개선이 SAB보다 크며 어텐션 기반 디코더가 중요하다고 해석한다. 합성 데이터에서는 이 차이가 뚜렷하지 않다. LL0에서는 rFF + PMA가 -1.6680, SAB + Pooling이 -1.6772로 비슷하고, EM 한 번 뒤의 LL1에서는 오히려 SAB + Pooling의 -1.5070이 rFF + PMA의 -1.5409보다 높다. 그리고 "+ PMA" 구성에는 PMA 뒤의 SAB 스택이 항상 포함되므로, 본문 표만으로는 PMA 자체의 기여와 풀링 뒤 SAB(식 (12))의 기여를 나눌 수 없다.

둘째, oracle을 넘는 값이 나온다. ISAB(16) + PMA의 EM 한 번 뒤 값은 두 데이터셋 모두에서 oracle보다 높다. 합성 데이터에서는 -1.4530으로 oracle -1.4726보다 높고, CIFAR-100에서는 0.9223으로 oracle 0.9150보다 높다. CIFAR-100에서는 EM 없이도 ARI0 0.9210이 oracle을 넘지만, 합성 데이터의 LL0 -1.5009는 아직 oracle -1.4726에 못 미친다. 저자들은 입력 집합이 비교적 작다는 점을 원인으로 추정한다. 일부 군집은 점이 10개 미만이어서 표본 통계가 모집단 통계와 크게 다를 수 있고, 이것이 oracle의 성능을 제한하는 반면 Set Transformer는 그에 맞춰 적응할 수 있다는 설명이다. 이 설명은 $\theta^*(X)$의 정의와도 맞는다. 생성에 쓴 참 파라미터를 $\theta_{\text{true}}$라 하면, $\theta^*(X)$는 그 표본의 로그우도를 최대화하므로 $\log p(X;\theta^*(X)) \ge \log p(X;\theta_{\text{true}})$다. 즉 합성 데이터의 oracle은 식 (17)을 최대화하는 문제의 상한이 아니다.

셋째, PMA 디코더와 함께 쓸 때는 inducing point 16개짜리 ISAB가 전체 SAB보다 낫다. ISAB(16) + PMA는 LL0 -1.5009, ARI0 0.9210이고, SAB + PMA는 LL0 -1.5145, ARI0 0.9015다. 저자들은 그 이유를 inducing point를 통한 지식 전이와 정규화에서 찾으며, 이것이 네트워크의 전역 구조 학습을 돕는다고 믿는다고 쓴다. 그러나 단순 풀링 디코더에서는 이 순서가 유지되지 않는다. LL1을 제외한 세 지표에서 SAB + Pooling(LL0 -1.6772, ARI0 0.5831, ARI1 0.5943)이 ISAB(16) + Pooling(각각 -1.6955, 0.5672, 0.5805)보다 높다. ISAB(16)이 SAB를 앞선다는 결과는 본문 표에서 PMA 디코더와 결합한 경우로 한정되고, 정규화 효과라는 설명은 저자들의 추정이다. 저자들은 inducing point 수를 바꾼 추가 실험과 생성 과정, 네트워크 구조, 학습 설정을 보충 자료에 두었다고 밝힌다.

![테스트 데이터셋 10개에 대한 네 구성의 클러스터링 결과](/assets/img/posts/set-transformer-a-framework-for-attention-based/figure4.jpg){: w="700" }
_그림 3. 테스트 데이터셋 10개에 대한 클러스터링 결과로, 추정된 중심과 공분산이 함께 표시되어 있다. 왼쪽 위는 rFF+Pooling, 오른쪽 위는 SAB+Pooling, 왼쪽 아래는 rFF+PMA, 오른쪽 아래는 Set Transformer다. 위 표의 수치 차이가 군집 배치에서 어떻게 드러나는지 비교할 수 있다._

## CelebA 집합 이상 탐지: 두 속성을 공유하지 않는 한 장 찾기

CelebA는 이미지 202,599장으로 이루어지고 속성은 모두 40개다. 저자들은 이미지 집합 1,000개를 무작위로 만든다. 집합마다 속성 두 개를 무작위로 고르고, 두 속성을 모두 가진 이미지 7장과 둘 다 없는 이미지 1장으로 집합을 구성한다. 목표는 집합에 속하지 않는 이미지를 찾는 것이다. 논문 그림 5의 예시 집합들에서 정상 이미지가 공유하는 속성 쌍은 Black hair & Goatee, Oval face & Wearing earrings, Eyeglasses & Mustache, Mustache & Mouth slightly open이다. 기준 속성이 집합마다 바뀌므로 이미지 한 장만 보고는 이상 여부를 정할 수 없고, 같은 집합의 다른 이미지와 비교해야 한다. 평가 지표는 ROC 곡선 아래 면적(AUROC)과 정밀도-재현율 곡선 아래 면적(AUPR)이며, 세부 설정은 보충 자료에 있다.

| 구성 | Test AUROC | Test AUPR |
|---|---|---|
| Random guess | 0.5 | 0.125 |
| rFF + Pooling | 0.5643 ± 0.0139 | 0.4126 ± 0.0108 |
| rFFp-mean + Pooling | 0.5687 ± 0.0061 | 0.4125 ± 0.0127 |
| rFFp-max + Pooling | 0.5717 ± 0.0117 | 0.4135 ± 0.0162 |
| rFF + Dotprod | 0.5671 ± 0.0139 | 0.4155 ± 0.0115 |
| SAB + Pooling | 0.5757 ± 0.0143 | 0.4189 ± 0.0167 |
| rFF + PMA | 0.5756 ± 0.0130 | 0.4227 ± 0.0127 |
| SAB + PMA | 0.5941 ± 0.0170 | 0.4386 ± 0.0089 |

SAB + PMA가 AUROC 0.5941 ± 0.0170, AUPR 0.4386 ± 0.0089로 두 지표 모두 가장 높고, 저자들은 Set Transformer가 다른 모든 방법을 큰 차이로 앞섰다고 쓴다. 두 번째로 높은 AUROC는 SAB + Pooling의 0.5757 ± 0.0143이다. 같은 인코더 안에서 비교해도 PMA가 단순 풀링보다 높아, rFF 인코더에서는 0.5643에서 0.5756으로, SAB 인코더에서는 0.5757에서 0.5941로 오른다. 지표 수준도 함께 봐야 한다. 모든 구성의 AUROC는 0.5643~0.5941 범위로 무작위 추측의 0.5에서 멀지 않은 반면, AUPR은 모든 구성이 0.4125 이상으로 무작위 추측의 0.125보다 높다.

## ModelNet40 점군 분류: 집합이 커지면 단순 풀링에 밀린 PMA

ModelNet40은 40개 범주의 3차원 객체로 이루어진다. 각 객체를 점군으로 보고, 이를 $\mathbb{R}^3$ 벡터 $n$개의 집합으로 다룬다. 실험은 $n\in\{100, 1000, 5000\}$에서 진행하며, 데이터셋은 Zaheer et al. (2017)의 저자들에게서 직접 받았다. 논문은 집합이 커서 $O(n^2)$인 MAB가 감당하기 어려울 만큼 오래 걸린다고 쓰고, 아래 표의 어텐션 인코더는 모두 ISAB(16)이다.

| 구성 | 100점 | 1000점 | 5000점 |
|---|---|---|---|
| rFF + Pooling (Zaheer et al., 2017) | - | 0.83 ± 0.01 | - |
| rFFp-max + Pooling (Zaheer et al., 2017) | 0.82 ± 0.02 | 0.87 ± 0.01 | 0.90 ± 0.003 |
| rFF + Pooling | 0.7951 ± 0.0166 | 0.8551 ± 0.0142 | 0.8933 ± 0.0156 |
| rFF + PMA | 0.8076 ± 0.0160 | 0.8534 ± 0.0152 | 0.8628 ± 0.0136 |
| ISAB (16) + Pooling | 0.8273 ± 0.0159 | 0.8915 ± 0.0144 | 0.9040 ± 0.0173 |
| ISAB (16) + PMA | 0.8454 ± 0.0144 | 0.8662 ± 0.0149 | 0.8779 ± 0.0122 |

같은 인코더에서 디코더만 바꿔 보면 우열이 집합 크기에 따라 갈린다. 100점에서는 두 인코더 모두 PMA가 높다. rFF 인코더에서는 0.7951에서 0.8076으로, ISAB(16) 인코더에서는 0.8273에서 0.8454로 오르며, ISAB(16) + PMA의 0.8454는 이 열의 최고값이다. 1000점과 5000점에서는 두 인코더 모두 단순 풀링이 높다. ISAB(16) + Pooling이 0.8915와 0.9040으로 가장 높고, ISAB(16) + PMA는 0.8662와 0.8779에 그친다. rFF 인코더의 5000점에서는 rFF + Pooling이 0.8933, rFF + PMA가 0.8628이고, 1000점에서는 0.8551과 0.8534로 차이가 작다.

저자들은 이 결과를 Set Transformer가 작은 집합에서는 우세했지만 큰 집합에서는 ISAB(16) + Pooling에 밀렸다고 요약하고, 점이 적을수록 분류가 어렵다는 점도 짚는다. 큰 집합에서 밀린 이유로는 정보량을 든다. 점이 많은 집합에는 분류에 충분한 정보가 이미 담겨 있어, 점 사이의 복잡한 상호작용을 모델링할 필요가 줄었다고 생각한다는 것이다. 이 설명을 직접 검증한 실험은 본문에 제시되지 않는다. 저자들은 이 실험을 제외한 모든 실험에서 PMA가 단순 풀링보다 나았다는 점도 함께 밝힌다.

5000점 비교에는 조건 차이가 있다. 논문에 따르면 Zaheer et al. (2017)은 5000점 실험에만 훨씬 많은 엔지니어링을 들여, 스케일링·회전 데이터 증강을 하고 다른 옵티마이저(Adamax)와 다른 학습률 스케줄을 썼다. 따라서 표의 0.90 ± 0.003과 ISAB(16) + Pooling의 0.9040은 같은 학습 조건에서 나온 값이 아니다.

## seed 수 k와 inducing point 수 m을 고정하는 설계의 검증 범위

PMA의 출력 개수는 seed 수 $k$로 미리 정해진다. 클러스터링 실험의 데이터셋은 모두 가우시안 네 개 또는 클래스 네 개로 만들어지고 seed도 네 개여서, 데이터셋마다 군집 수가 달라지는 경우는 본문 실험에 포함되지 않는다. inducing point 수 $m$도 미리 정하는 하이퍼파라미터다. 그림 2에서는 inducing point를 늘릴수록 정확도가 오르는 경향을 보였고, 클러스터링에서는 PMA 디코더와 결합한 ISAB(16)이 SAB를 앞섰다. 그러나 과제별로 $m$을 고르는 기준은 본문에 제시되지 않는다.

본문 실험이 다룬 집합 크기는 Omniglot 6~10장, CelebA 정상 7장과 이상 1장, MoG 100~500개, ModelNet40 100·1000·5000점이다. $O(nm)$은 점근 복잡도이고, 본문 표와 그림은 MAE·정확도·우도·ARI·AUROC·AUPR만 보고한다. 따라서 ISAB가 실제 실행 시간을 얼마나 줄이는지는 본문 수치로 확인되지 않는다. Omniglot처럼 집합이 작으면 그림 2의 inducing point 범위(1~11개) 중 상당 부분이 앞의 점수 행렬 기준 $n > 2m$을 만족하지 못한다. 이 실험은 계산 절감보다는 inducing point 수에 따른 정확도 변화를 보여 준다고 읽을 수 있다.

같은 인코더에서 PMA가 단순 풀링보다 높았던 경우는 문자 세기, 클러스터링, 이상 탐지, 그리고 ModelNet40의 100점 설정이다. 반대로 같은 ModelNet40의 1000점과 5000점에서는 rFF와 ISAB(16) 두 인코더 모두에서 단순 풀링이 높았다. 점군 분류라는 한 과제 안에서도 집합 크기에 따라 우열이 바뀌었으므로, 과제 종류만으로 PMA의 이득을 예상하기는 어렵다고 해석할 수 있다.

저자들은 후속 과제로 두 방향을 제시한다. 하나는 베이지안 모델의 사후 추론을 Set Transformer로 메타 학습하는 방향이고, 다른 하나는 노이즈 변수를 원리적인 방식으로 주입해 집합 함수의 불확실성을 모델링하는 확장이다.
