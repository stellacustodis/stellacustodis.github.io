---
title: "Improving Image Captioning with Better Use of Captions"
seo_title: "이미지 캡셔닝 논문 리뷰: 캡션에서 시각 관계 그래프 배우기"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/improving-image-captioning-with-better-use-of-ca/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-captioning, visual-relationship, multi-instance-learning, multi-task-learning]
description: "캡션에서 뽑은 관계 트리플을 다중 인스턴스 학습의 약한 감독으로 써서 시각 관계 그래프를 만들고, 단어와 object·predicate·none 태그를 함께 예측하는 디코더로 MSCOCO 캡셔닝 성능을 높인 ACL 2020 논문을 정리한다."
related: [deep-residual-learning]
paper:
  authors: "Zhan Shi, Xu Zhou, Xipeng Qiu, Xiaodan Zhu"
  venue: "ACL 2020"
  institutions: ["Queen's University", "Fudan University"]
  code: "https://github.com/Gitsamshi/WeakVRD-Captioning"
---

ACL 2020에 실린 이 논문은 이미지 캡셔닝(image captioning)에 쓰는 시각 관계 그래프를 사전학습된 관계 검출기의 출력으로 만들지 않는다. 대신 학습 캡션의 관계 트리플로 약지도 학습한 검출 모듈을 써서 그래프를 만든다. 캡션 트리플은 이미지 전체에 붙은 레이블이어서 어느 영역 쌍을 가리키는지 알 수 없다. 그래서 검출 모듈은 다중 인스턴스 학습(multi-instance learning, MIL)으로 영역 쌍별 술어 확률을 배운다. 이렇게 만든 그래프는 그래프 합성곱(graph convolution)으로 인코딩한다. 디코더는 단어와 함께 그 단어가 객체(object)·술어(predicate)·해당 없음(none) 중 무엇인지 나타내는 태그를 예측한다. MSCOCO Karpathy split에서 제안 모델(MT-I)은 Up-Down 기준선 대비 CIDEr-D를 교차 엔트로피(cross-entropy) 학습 단계에서 113.5에서 119.0으로, CIDEr-D 최적화 단계에서 120.1에서 129.6으로 높였다고 보고한다.

## 사전학습 VRD 그래프가 놓치는 캡션의 술어

이미지 캡셔닝의 주류는 사전학습 CNN으로 이미지를 인코딩하고 시각 어텐션을 갖춘 RNN으로 문장을 생성하는 인코더-디코더 구조다. 각 디코딩 스텝에서 시각 특징과 언어 모델 상태 중 어느 쪽에 기댈지 정하는 adaptive attention(Lu et al., 2017)이 이 구조 위에서 나왔다. 바운딩 박스 단위로 관련 영역을 찾는 bottom-up attention(Anderson et al., 2018)도 같은 계열이다. 이미지 표현과 문장 생성 사이의 간격을 줄이기 위해 이미지에서 고수준 개념·속성을 검출해 넣는 연구가 이어졌다. Yao et al.(2018), Guo et al.(2019), Yang et al.(2019)은 객체 쌍과 술어로 이루어진 시각 관계 그래프를 그래프 합성곱으로 인코딩했다. 이 계열의 그래프는 Visual Genome 같은 시각 관계 검출(visual relationship detection, VRD) 데이터셋에서 사전학습한 모델이 만든다.

논문이 겨냥하는 지점은 사전학습 VRD 모델의 출력과 캡션에 필요한 의미 사이의 차이다. 원문 Figure 1은 같은 이미지에서 사전학습 검출 모델(Yao et al., 2018)이 만든 그래프와 정답 캡션으로 만든 그래프를 비교한다. 검출 모델의 그래프는 두드러진 객체와 흔한 술어는 잡지만, 캡션에 필요한 'grab' 같은 술어를 빠뜨린다. 저자들은 캡셔닝 데이터의 도메인이 VRD 사전학습 데이터에서 멀수록 이 간극이 더 커질 수 있다고 본다.

캡션에서 관계 트리플을 직접 뽑아 감독 신호로 쓰면 이번에는 영역과의 대응이 모호해진다. 캡션에서 얻은 (obj1, pred, obj2)는 이미지 단위 레이블이고, 이미지 안에는 obj1과 obj2에 해당하는 영역이 각각 여러 개 있을 수 있다. 여자 둘과 모자 둘이 있는 이미지에서 (woman, in, hat)은 네 가지 여자-모자 영역 조합 중 어느 것이 'in' 관계인지 알려 주지 않는다.

논문은 이 문제를 세 구성요소로 다룬다. 첫째, 약지도(weakly supervised) 다중 인스턴스 학습으로 영역 쌍마다 술어 확률을 학습해 캡션 유도 시각 관계 그래프(caption-guided visual relationship graph, CGVRG)를 만든다. 둘째, 그래프 노드에 텍스트·시각 특징을 함께 넣고 이웃 노드로 갱신해 문맥 인식(context-aware) CGVRG를 만든다. 셋째, 생성 단계에서 단어 시퀀스와 태그 시퀀스를 함께 예측하는 다중 과제 학습(multi-task learning)으로 디코더가 객체·술어 정보를 명시적으로 고려하도록 정규화한다.

![제안 프레임워크 중 그래프 인코딩과 다중 과제 디코더 부분](/assets/img/posts/improving-image-captioning-with-better-use-of-ca/figure2.png){: w="700" }
_그림 1. 원문 Figure 2(전체 프레임워크)의 오른쪽 부분. CGVRG를 GCN으로 인코딩해 객체 노드(빨강)와 술어 노드(파랑)를 얻고, 2층 LSTM이 두 노드 집합에 어텐션해 단어 $y_t$와 태그 $z_t$를 함께 예측한다. 그림의 예시는 입력 단어 'is' 다음에 단어 'eating'과 태그 predicate를 내는 스텝이다. 왼쪽 아래의 Mean pooling → $h^2_0$은 검출된 술어 표현을 평균 풀링해 상단 LSTM의 초기 상태를 만드는 경로다._

## 캡션 트리플을 영역 쌍 bag으로 학습하는 noisy-OR 손실

입력은 캡션과 이미지 두 쪽에서 준비한다. 캡션에서는 텍스트 장면 그래프 파서(Schuster et al., 2015)로 (객체, 술어, 객체) 트리플을 뽑는다. 이미지에서는 Faster R-CNN으로 객체 영역 $V=\{v_1,\dots,v_n\}$을 얻는다. 영역 $n$개에서 만든 영역 쌍 집합 $U=\{\mathbf{u}_1,\dots,\mathbf{u}_N\}$의 크기는 $N=n(n-1)$이다. 이 값은 자기 자신과의 쌍을 빼고 순서를 구분한 쌍의 수이므로, (주어 영역, 목적어 영역)의 방향이 구분된다고 읽을 수 있다. 각 쌍 $\mathbf{u}_n$에 대해 피드포워드 네트워크가 두 영역의 시각 특징과 두 영역의 합집합 박스(union box) 특징을 받아 확률 $p^{r_j}_{\mathbf{u}_n}$을 낸다. 이 값은 쌍 $\mathbf{u}_n$이 술어 $r_j$와 연관될 확률이다. 술어 집합 $R=\{r_1,\dots,r_M\}$은 학습 캡션에서 자주 나오는 술어로 구성된다.

어떤 영역 쌍을 bag에 넣을지는 캡션의 객체 단어를 검출 영역의 범주에 맞추는 방식에 달려 있다. 논문은 원래의 80개 객체 범주를 캡션 토큰 목록으로 413개 세분 범주까지 수작업으로 확장한다(예: 'person' → 'boy', 'man', …). 그다음 두 객체가 모두 이 목록에 있는 트리플에서 가장 빈번한 술어 200개를 술어 범주로 정한다. 이 200개가 술어 집합 $R$에 해당한다고 읽으면 실험 설정에서 $M=200$이다.

MIL(Fang et al., 2015)은 인스턴스 집합인 bag 단위로 레이블을 받는다. bag 안의 인스턴스가 모두 음성이면 bag은 음성이고, 하나라도 양성이면 양성이다. 여기서 인스턴스는 영역 쌍이다. 트리플의 두 객체에 해당하는 영역 쌍 집합, 즉 술어 $r$에 대응하는 쌍들을 $\mathcal{N}_r$이라 하자. $r$이 캡션 $S$에 나오면 $\mathcal{N}_r$은 양성 bag이고 $\mathcal{N}\setminus\mathcal{N}_r$은 음성 bag이다. $r$이 캡션에 없으면 영역 쌍 전체 $\mathcal{N}$이 음성 bag이다. 앞의 예에서 (woman, in, hat)의 양성 bag은 (w0, h0), (w0, h1), (w1, h0), (w1, h1) 네 쌍이다. bag $b$가 술어 $r_j$를 가질 확률은 noisy-OR로 계산한다.

$$
p_b^{r_j} = 1 - \prod_{n \in b} \left(1 - p_{\mathbf{u}_n}^{r_j}\right) \tag{4}
$$

식 (4)는 각 쌍이 서로 독립이라고 볼 때 '적어도 한 쌍이 $r_j$를 가질 확률'과 같은 형태다. 손실은 이 bag 확률에 교차 엔트로피를 건다.

$$
\begin{aligned}
L(\boldsymbol{I}) = -\sum_{j=1}^{M} \Big[ &\mathbb{1}_{(r_j \in \boldsymbol{S})} \left(\log p_{\mathcal{N}_{r_j}}^{r_j} + \log(1 - p_{\mathcal{N} \setminus \mathcal{N}_{r_j}}^{r_j})\right) \\
&+ \mathbb{1}_{(r_j \notin \boldsymbol{S})} \left(\log(1 - p_{\mathcal{N}}^{r_j})\right) \Big]
\end{aligned} \tag{5}
$$

$\mathbb{1}$은 조건이 참이면 1, 거짓이면 0인 지시 함수다. 세 로그항은 각각 다른 일을 한다.

- $\log p^{r_j}_{\mathcal{N}_{r_j}}$: 캡션에 $r_j$가 있으면 트리플에 해당하는 쌍 중 적어도 하나가 $r_j$를 갖도록 확률을 올린다. 그 쌍이 어느 것인지는 지정하지 않는다.
- $\log(1-p^{r_j}_{\mathcal{N}\setminus\mathcal{N}_{r_j}})$: 같은 이미지에서 트리플과 무관한 쌍의 $r_j$ 확률을 낮춘다. 이 항이 없으면 캡션에 $r_j$가 있는 이미지의 나머지 쌍은 $r_j$에 대한 신호를 받지 못한다.
- $\log(1-p^{r_j}_{\mathcal{N}})$: 캡션에 없는 술어는 이미지의 모든 쌍에서 확률을 낮춘다. 정의상 캡션이 언급하지 않았을 뿐 실제로 성립하는 관계도 음성으로 처리된다.

식 (4)를 로그로 바꾸면 음성 bag 항은 쌍별 항의 합으로 나뉜다.

$$
\log\left(1-p^{r_j}_b\right) = \sum_{n\in b}\log\left(1-p^{r_j}_{\mathbf{u}_n}\right)
$$

따라서 음성 bag 항은 bag 안의 모든 쌍에 음성 레이블을 붙인 이진 교차 엔트로피의 합과 같다. 양성 bag 항은 다르게 동작한다. 식 (4)를 쌍 하나의 확률로 미분하면 다음 식을 얻는다.

$$
\frac{\partial \log p^{r_j}_b}{\partial p^{r_j}_{\mathbf{u}_n}} = \frac{\prod_{m\in b,\, m\neq n}\left(1-p^{r_j}_{\mathbf{u}_m}\right)}{p^{r_j}_b}
$$

분자의 곱에는 자기 자신을 뺀 다른 쌍들의 $(1-p)$가 들어간다. bag 안의 어떤 쌍 $\mathbf{u}_k$의 확률이 이미 높으면, $\mathbf{u}_k$를 제외한 다른 쌍들의 기울기에는 작은 인자 $(1-p^{r_j}_{\mathbf{u}_k})$가 곱해진다. 즉 양성 bag의 기울기는 확률이 가장 높은 쌍에 몰린다. 한 쌍의 확률만 높아도 $p^{r_j}_b$가 1에 가까워져 양성 항의 손실이 작아지므로, 네 가지 여자-모자 조합을 모두 'in'으로 만들 필요가 없다.

식 (4)와 (5)를 이미지 한 장에 대해 계산 순서대로 풀면 다음과 같다. 음성 bag 항에는 위의 로그 합 분해를 그대로 쓴다.

```python
from math import exp, log

def log_one_minus_bag(p, bag, j):
    # 식 (4)에서 log(1 - p_b^{r_j}) = Σ_{n∈b} log(1 - p[n][j])
    return sum(log(1.0 - p[n][j]) for n in bag)

def mil_loss(p, all_pairs, pos_bag, in_caption, M):
    # p[n][j]       : 영역 쌍 u_n이 술어 r_j와 연관될 확률
    # all_pairs     : 이미지의 영역 쌍 전체 N (인덱스 집합)
    # pos_bag[j]    : r_j가 캡션에 있을 때 트리플의 두 객체에 해당하는 영역 쌍 N_{r_j}
    # in_caption[j] : 1(r_j ∈ S)
    loss = 0.0
    for j in range(M):
        if in_caption[j]:
            pos = pos_bag[j]
            neg = all_pairs - pos
            log_p_pos = log(1.0 - exp(log_one_minus_bag(p, pos, j)))  # log p_{N_{r_j}}^{r_j}
            loss -= log_p_pos + log_one_minus_bag(p, neg, j)
        else:
            loss -= log_one_minus_bag(p, all_pairs, j)
    return loss
```

구현할 때 확인할 지점은 두 가지다. 첫째, 캡션에 $r_j$가 있는데 트리플의 객체에 해당하는 검출 영역이 없으면 $\mathcal{N}_{r_j}$는 공집합이 된다. 이때 식 (4)에 따라 $p^{r_j}_{\mathcal{N}_{r_j}}=0$이므로 로그가 정의되지 않는다. 식 (5)만으로는 이 경우의 처리 방식이 정해지지 않으므로 별도 규칙이 필요하다. 둘째, 영역 쌍 수 $n(n-1)$은 영역 수에 대해 제곱으로 늘어난다. 실험에서 이미지당 영역 수 $n$은 입력 이미지와 신뢰도 임계값에 따라 10에서 100 사이로 달라진다.

## 객체·술어 노드를 방향별로 집계하는 CGVRG 인코딩

학습한 검출 모듈로 이미지마다 그래프 $G=(V,E)$를 만든다. 노드는 객체 노드 $o_i$와, $o_i$와 $o_j$를 잇는 술어 노드 $r_{ij}$ 두 종류다. 트리플 $(o_i, r_{ij}, o_j)$마다 $o_i\to r_{ij}$, $r_{ij}\to o_j$ 두 방향 간선을 추가한다. 술어가 간선 레이블이 아니라 노드이므로 술어도 자기 표현 벡터를 갖고, 디코더는 술어 노드에 따로 어텐션할 수 있다. 술어 후보는 캡션에서 온 $R$이다. 그래서 기존 VRD 모델에는 없지만 캡션에는 있는 술어가 그래프에 들어갈 수 있다. 저자들은 이 점이 캡션 품질을 높인다고 주장한다.

노드의 초기 특징은 두 모달리티를 합친다. 텍스트 특징은 단어 임베딩이고, 시각 특징은 Faster R-CNN의 RoI 풀링으로 얻은 영역 표현이다.

$$
\mathbf{g}_{o_i} = \phi_o([\mathbf{g}_{o_i}^t; \mathbf{g}_{o_i}^v]) \tag{6}
$$

$$
\mathbf{g}_{r_{ij}} = \phi_r(\mathbf{g}_{r_{ij}}^t) \tag{7}
$$

$\phi_o$와 $\phi_r$은 ReLU를 쓰는 피드포워드 네트워크다. 위 첨자 $t$는 텍스트 특징, $v$는 시각 특징을 뜻한다. 객체 노드는 두 특징을 이어 붙이지만 술어 노드는 텍스트 특징만 쓴다. 초기 특징은 이웃과 함께 다시 변환되어 문맥 인식 표현 $X$가 된다.

$$
\mathbf{x}_{r_{ij}} = f_r([\mathbf{g}_{o_i}; \mathbf{g}_{o_j}; \mathbf{g}_{r_{ij}}]) \tag{8}
$$

$$
\mathbf{x}_{o_i} = \frac{1}{N_i} \left[ \sum_{r \in \mathcal{N}_{out}(o_i)} f_{out}([\mathbf{g}_{o_i}; \mathbf{g}_r]) + \sum_{r \in \mathcal{N}_{in}(o_i)} f_{in}([\mathbf{g}_{o_i}; \mathbf{g}_r]) \right] \tag{9}
$$

$f_r$, $f_{in}$, $f_{out}$도 ReLU 피드포워드 네트워크이고 $N_i$는 $o_i$에 인접한 노드 수다. 논문은 $\mathcal{N}_{in}$과 $\mathcal{N}_{out}$을 각각 $o_i$가 head인 경우와 tail인 경우의 인접 노드로 정의한다.

식 (8)에서 술어 노드는 양 끝 객체의 특징과 자기 특징을 이어 붙인다. 식 (7)의 술어 특징에는 시각 정보가 없으므로 술어 표현에 이미지 내용이 들어가는 경로는 식 (8)의 $\mathbf{g}_{o_i}$와 $\mathbf{g}_{o_j}$뿐이다. 그래서 같은 'in'이라도 어느 두 영역 사이의 관계인지가 이 연결로 표현된다. 식 (9)에서 객체 노드는 인접 술어마다 자기 특징과 이어 붙여 변환한 뒤 그 결과를 평균한다. $f_{out}$과 $f_{in}$을 방향별로 나누었으므로 같은 술어라도 $o_i$가 관계의 어느 쪽 끝에 있느냐에 따라 다르게 변환된다. 예를 들어 man-eat-food에서 man과 food가 'eat'으로부터 서로 다른 정보를 받을 수 있다.

식 (8)과 (9)의 입력은 모두 식 (6)과 (7)의 $\mathbf{g}$이므로 두 식은 이웃 집계를 한 번 수행한다. 식 (9)에는 객체 자신만의 항이 따로 없고 모든 항이 인접 술어와 짝지어져 있다. 따라서 인접 술어가 없는 객체 노드는 $N_i=0$이 되어 식이 정의되지 않는다. 추론할 때는 캡션이 없으므로 검출 모듈의 술어 예측만으로 그래프를 만든다. 이때 어떤 영역 쌍과 술어를 간선으로 채택하는지가 그래프의 밀도와 고립 노드 수를 함께 결정한다.

## 단어와 object·predicate·none 태그를 함께 예측하는 2층 LSTM

디코더는 하단과 상단 두 층의 LSTM으로 이루어진다. 비교 기준선은 Up-Down(Anderson et al., 2018)을 바탕으로 구축했다. 하단 LSTM은 텍스트 상태를 그래프 노드 표현에 정렬한다.

$$
\mathbf{h}_t^1 = \mathrm{LSTM}(\mathbf{h}_{t-1}^1, [\mathbf{h}_{t-1}^2; \bar{\mathbf{x}}; \mathbf{e}_{w_t}]) \tag{10}
$$

입력은 직전 스텝 상단 LSTM의 은닉 상태 $\mathbf{h}^2_{t-1}$, 그래프 전체 노드를 평균 풀링한 표현 $\bar{\mathbf{x}}$, 단어 임베딩 테이블 $\mathbf{e}$에서 꺼낸 단어 $w_t$의 임베딩을 이어 붙인 벡터다. 하단 LSTM의 은닉 상태 $\mathbf{h}^1_t$를 쿼리로 삼아 술어 노드와 객체 노드에 각각 소프트 어텐션을 적용한다.

$$
\hat{\mathbf{x}}_t^r = \mathrm{ATT}(\mathbf{h}_t^1, \{\mathbf{x}_r\}) \tag{11}
$$

$$
\hat{\mathbf{x}}_t^o = \mathrm{ATT}(\mathbf{h}_t^1, \{\mathbf{x}_o\}) \tag{12}
$$

상단 LSTM은 언어 모델 디코더 역할을 한다. 초기 은닉 상태 $\mathbf{h}^2_0$은 검출된 모든 술어 $\{r\}$의 의미 표현을 평균 풀링해 정한다. 매 스텝에는 하단 LSTM의 출력과 두 어텐션 결과를 입력으로 받는다.

$$
\mathbf{h}_t^2 = \mathrm{LSTM}(\mathbf{h}_{t-1}^2, [\mathbf{h}_t^1; \hat{\mathbf{x}}_t^o; \hat{\mathbf{x}}_t^r]) \tag{13}
$$

어텐션을 노드 종류별로 나누었기 때문에 술어 문맥 $\hat{\mathbf{x}}^r_t$와 객체 문맥 $\hat{\mathbf{x}}^o_t$는 섞이지 않은 채 다음 단계로 넘어간다. 다중 과제 블록 MT-II는 이 구분을 이용한다.

학습 캡션의 각 단어에는 object, predicate, none 중 하나의 태그가 붙는다. 생성 모듈은 단어 시퀀스 $y=\{y_1,\dots,y_T\}$와 태그 시퀀스 $z=\{z_1,\dots,z_T\}$를 함께 출력한다. 논문이 밝히는 태그 예측의 목적은 단어를 생성할 때 술어 노드 특징, 객체 노드 특징, 언어 디코더의 현재 상태 중 어느 쪽을 더 고려할지 정규화하는 것이다. 이를 위해 두 가지 블록을 비교한다. MT-I은 두 과제를 서로 독립으로 다룬다.

$$
p(z_t \mid y_{<t}, \boldsymbol{I}) = \mathrm{softmax}(f_z(\mathbf{h}_t^2)) \tag{14}
$$

$$
p(y_t \mid y_{<t}, \boldsymbol{I}) = \mathrm{softmax}(f_y(\mathbf{h}_t^2)) \tag{15}
$$

$f_z$와 $f_y$는 ReLU 피드포워드 네트워크다. MT-I에서 두 과제는 $\mathbf{h}^2_t$를 공유하지만 태그 출력은 단어 예측에 들어가지 않는다. 따라서 태그 과제는 공유 은닉 상태를 거쳐 작용하는 보조 손실 역할만 한다. MT-II는 adaptive attention(Lu et al., 2017)에서 착안했다고 밝히며, 태그 확률로 은닉 상태와 그래프 특징을 섞는다.

$$
p(y_t \mid y_{<t}, \boldsymbol{I}) = \mathrm{softmax}(f_y(\hat{\mathbf{h}}_t^2)) \tag{16}
$$

$$
\hat{\mathbf{h}}_t^2 = \mathbf{h}_t^2 p_{na} + \hat{\mathbf{x}}_t^r p_r + \hat{\mathbf{x}}_t^o p_o \tag{17}
$$

$$
p(z_t \mid y_{<t}, \boldsymbol{I}) = \mathrm{softmax}(f_z(\mathbf{h}_t^2)) \tag{18}
$$

$p_{na}$, $p_r$, $p_o$는 $z_t$가 각각 none, predicate, object일 확률이다. 식 (18)의 softmax는 세 태그에 대한 분포이므로 $p_{na}+p_r+p_o=1$이고, 식 (17)의 $\hat{\mathbf{h}}^2_t$는 언어 상태·술어 문맥·객체 문맥의 볼록 결합이 된다. none일 확률이 높은 스텝에서는 단어 예측이 언어 모델 상태에 기대고, predicate일 확률이 높은 스텝에서는 술어 노드 어텐션 결과에 기댄다. 태그 확률은 같은 $\mathbf{h}^2_t$에서 단어보다 먼저 계산되어 단어 예측을 조절한다.

![다중 과제 캡션 생성 모듈](/assets/img/posts/improving-image-captioning-with-better-use-of-ca/figure4.png){: w="700" }
_그림 2. 원문 Figure 4. (a) 2층 LSTM, (b) 두 종류의 다중 과제 블록 MT-I과 MT-II._

식 (17)을 구현하려면 세 벡터의 차원이 같아야 한다. 상단 LSTM의 은닉 차원은 1,000으로 보고되어 있으므로 두 어텐션 출력도 이 차원에 맞춰야 한다. 식 (16)~(18)만 보면 단어 손실의 기울기가 $p_{na}$, $p_r$, $p_o$를 거쳐 $f_z$에도 흐른다. 이 경로를 끊는지는 식에 나타나지 않는다. 학습 단어마다 정답 태그를 어떤 규칙으로 붙이는지도 재현할 때 공개 코드에서 확인해야 하는 부분이다.

두 과제는 식 (19)로 함께 학습한다.

$$
L_{MT}(\boldsymbol{I}) = -\sum_{t=1}^{T} \log p(y_t \mid y_{<t}, \boldsymbol{I}) + \gamma \log p(z_t \mid y_{<t}, \boldsymbol{I}) \tag{19}
$$

$\gamma$는 두 과제의 균형을 맞추는 하이퍼파라미터이고 실험값은 0.15다. 두 과제를 함께 학습한다는 설명에 맞게 부호와 시간 합의 범위를 명시하면 다음과 같다.

$$
L_{MT}(\boldsymbol{I}) = -\sum_{t=1}^{T}\left[\log p(y_t \mid y_{<t}, \boldsymbol{I}) + \gamma\log p(z_t \mid y_{<t}, \boldsymbol{I})\right]
$$

태그 항에도 음의 부호가 걸려야 손실을 최소화할 때 태그 우도가 높아진다.

원문 Figure 8은 생성 스텝마다 세 태그의 확률을 시각화한다. 논문은 모델이 각 스텝에서 예측 단어의 태그와 일치하는 범주를 구분한다고 설명한다. 예를 들어 'flying over'를 생성하는 스텝에서는 predicate 확률이 가장 높다.

## 검출 모듈 학습에서 SCST까지의 학습 순서와 설정

캡션 생성의 기본 목적함수는 정답 캡션 $S^*=\{w^*_1,\dots,w^*_T\}$의 음의 로그우도다.

$$
L_{XE} = -\log p(\boldsymbol{S}^* \mid \boldsymbol{I}) \tag{1}
$$

$$
= -\sum_{t=1}^{T} \log p(w_t^* \mid w_{<t}^*, \boldsymbol{I}) \tag{2}
$$

식 (2)는 확률의 연쇄 법칙(chain rule)으로 문장 확률을 단어별 조건부 확률로 나눈 형태다. 다중 과제 모델에서는 식 (19)가 이 자리를 대신한다. 교차 엔트로피 학습 뒤에는 생성 문장 $S$에 대한 문장 단위 점수 $d$의 기댓값을 최대화한다.

$$
J_{RL} = E_{\boldsymbol{S}\sim p(\boldsymbol{S} \mid \boldsymbol{I})}(d(\boldsymbol{S}, \boldsymbol{S}^*)) \tag{3}
$$

이 논문에서 $d$는 CIDEr-D이고, 식 (3)은 self-critical sequence training(SCST, Rennie et al., 2017)으로 직접 최적화한다. 논문의 비교 모델 설명에 따르면 SCST는 모델 자신의 추론 출력으로 보상을 정규화하는 개선된 정책 경사(policy gradient) 알고리즘이다. 식 (3)의 보상에는 태그 항이 없다. 전체 학습과 추론 순서는 다음과 같다.

```text
1. 검출 모듈 학습      : 영역 쌍 술어 분류기를 식 (5)의 MIL 손실로 학습
2. 생성기 교차 엔트로피 : 식 (19), 최대 30 에폭
3. 생성기 CIDEr-D 최적화: 식 (3), SCST, 최대 30 에폭
추론: 검출 모듈로 그래프 구성 → 그래프 합성곱 인코딩 → 2층 LSTM + 다중 과제 블록 → beam search (beam 크기 3)
```

| 항목 | 값 |
|---|---|
| 객체 검출기 | Faster R-CNN, ResNet-101, Visual Genome 사전학습 |
| 영역 특징 | RoI 풀링 뒤 pool5 층의 2,048차원 벡터 |
| 이미지당 영역 수 $n$ | 10~100 (입력 이미지와 신뢰도 임계값에 따라 변동) |
| 범주 | 객체 413개(80개에서 확장), 술어 200개 |
| 단어 임베딩 차원 | 1,000 |
| LSTM 은닉 차원 | 상단 1,000 / 하단 512 |
| 태그 손실 가중치 $\gamma$ | 0.15 |
| 최적화 | Adam, 초기 학습률 0.0005, 미니배치 100 |
| beam 크기 | 3 |

검출기는 Visual Genome의 108K장을 Anderson et al.(2018)의 설정대로 학습 98K, 검증 5K, 테스트 5K로 나누어 사전학습한다. Visual Genome 이미지 중 51K장 가까이가 MSCOCO에도 들어 있으므로, 이 분할은 MSCOCO 검증·테스트 세트의 오염을 피하도록 선택되었다. MSCOCO에서는 Karpathy split(학습 113K, 검증 5K, 테스트 5K)으로 모델 선택과 오프라인 테스트를 한다. 온라인 테스트 서버에 제출하는 모델은 학습·검증 세트 전체인 123K장으로 학습한다. 평가 지표는 SPICE, CIDEr-D, METEOR, ROUGE-L, BLEU다.

## Karpathy split과 COCO 온라인 서버에서의 CIDEr-D

| 모델 | XE B4 | XE CD | XE SP | RL B4 | RL CD | RL SP |
|---|---:|---:|---:|---:|---:|---:|
| Up-Down (Baseline) | 36.2 | 113.5 | 20.3 | 36.3 | 120.1 | 21.4 |
| GCN-LSTM | 36.8 | 116.3 | 20.9 | 38.2 | 127.6 | 22.0 |
| CAVP | - | - | - | 38.6 | 126.3 | 21.6 |
| VSUA | - | - | - | 38.4 | 128.6 | 22.0 |
| SGAE | 36.9 | 116.7 | 20.9 | 38.4 | 127.8 | 22.1 |
| This Work (MT-I) | 38.4 | 119.0 | 21.1 | 38.9 | 129.6 | 22.3 |
| This Work (MT-II) | 38.0 | 117.8 | 21.3 | 38.6 | 128.7 | 22.4 |

_표 1. MSCOCO Karpathy split의 단일 모델 결과(원문 Table 1에서 일부 행·열 발췌). XE는 교차 엔트로피 학습, RL은 CIDEr-D 최적화 단계다. B4=BLEU-4, CD=CIDEr-D, SP=SPICE이며 '-'는 원문 표에 값이 없는 칸이다._

비교 모델 중 GCN-LSTM은 검출된 객체와 관계에 그래프 합성곱을 적용한다. VSUA는 단어와 여러 종류의 그래프 노드를 정렬하고, SGAE는 추가 그래프 인코더로 언어의 귀납 편향을 인코더-디코더에 넣는다. 기준선과 비교하면 MT-I은 CIDEr-D를 교차 엔트로피 단계에서 113.5에서 119.0으로, CIDEr-D 최적화 단계에서 120.1에서 129.6으로 높였다. 그래프를 쓰는 모델의 RL 단계 CIDEr-D는 GCN-LSTM 127.6, SGAE 127.8, VSUA 128.6이고 MT-I은 129.6이다.

MT-I과 MT-II를 비교하면 BLEU-4와 CIDEr-D는 두 학습 단계 모두에서 MT-I이 높다. SPICE는 교차 엔트로피 단계에서 21.3 대 21.1, RL 단계에서 22.4 대 22.3으로 MT-II가 높다. 저자들은 이 SPICE 우위를 MT-II의 적응형 시각 어텐션이 작동한다는 근거로 해석한다. 표의 각 칸은 단일 모델의 단일 수치이므로 이 SPICE 차이가 실행 간 변동보다 큰지는 표만으로 판단할 수 없다.

| 모델 | B4 c5 | B4 c40 | ME c5 | ME c40 | RG c5 | RG c40 | CD c5 | CD c40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GCN-LSTM* | 38.7 | 69.7 | 28.5 | 37.6 | 58.5 | 73.4 | 125.3 | 126.5 |
| VSUA | 37.4 | 68.3 | 28.2 | 37.1 | 57.9 | 72.8 | 123.1 | 125.5 |
| SGAE | 38.5 | 69.7 | 28.2 | 37.2 | 58.6 | 73.6 | 123.8 | 126.5 |
| Baseline | 36.9 | 68.5 | 27.6 | 36.7 | 57.1 | 72.4 | 117.9 | 120.5 |
| This Work | 38.6 | 70.1 | 28.6 | 37.8 | 58.8 | 74.5 | 125.1 | 126.7 |

_표 2. COCO 온라인 테스트 서버 결과(원문 Table 2). ME=METEOR, RG=ROUGE-L이며 c40은 참조 캡션 40개 기준이다. *GCN-LSTM은 학습 배치 크기와 에폭이 일반적인 설정(Anderson et al., 2018; Yang et al., 2019)보다 훨씬 크다고 표기되어 있다._

온라인 서버에서는 시각 관계 그래프를 쓰는 세 모델과 기준선을 비교한다. 기준선 대비 CIDEr-D(c40)는 120.5에서 126.7로 올랐고, c40 열에서는 네 지표 모두 제안 모델이 가장 높다. c5 열에서는 BLEU-4(38.7 대 38.6)와 CIDEr-D(125.3 대 125.1)에서 GCN-LSTM이 더 높은데, 이 모델에는 배치 크기와 에폭이 일반 설정보다 훨씬 크다는 단서가 붙어 있다. 표 2와 해당 서술은 제출 모델이 MT-I과 MT-II 중 어느 블록을 썼는지 명시하지 않는다.

## 태그 손실 가중치 γ와 구성요소 제거, 사람 평가

원문 Figure 5는 교차 엔트로피 학습에서 $\gamma$를 바꾸며 CIDEr-D와 SPICE를 측정한 결과다. 논문은 두 다중 과제 블록 모두 $\gamma$가 0.15 부근일 때 가장 좋다고 보고하며, 실험 설정의 0.15가 이 값이다.

![가중치 γ에 따른 CIDEr-D와 SPICE](/assets/img/posts/improving-image-captioning-with-better-use-of-ca/figure5.png){: w="700" }
_그림 3. 원문 Figure 5. 교차 엔트로피 학습에서 γ에 따른 CIDEr-D(왼쪽)와 SPICE(오른쪽). 원문 범례 기준으로 실선·사각 표식이 MT-I, 파선·원 표식이 MT-II다._

원문 Figure 6은 CIDEr-D 최적화 단계의 ablation으로, Baseline, CGVRG, CA-CGVRG, CGVRG+MT, CA-CGVRG+MT 다섯 설정의 CIDEr-D와 SPICE를 막대로 비교한다. 설정 이름을 3.2절·3.3절에 대응시키면 CA는 그래프 합성곱을 거친 문맥 인식 표현, MT는 다중 과제 생성을 붙인 구성으로 읽을 수 있다. 본문은 이 비교를 다중 과제 생성과 그래프 합성곱 연산을 각각 제거한 실험으로 설명하고, 두 구성요소 모두 생성 캡션의 품질 향상에 기여한다고 결론짓는다.

![구성요소 제거 결과](/assets/img/posts/improving-image-captioning-with-better-use-of-ca/figure6.png){: w="700" }
_그림 4. 원문 Figure 6. CIDEr-D 최적화 단계에서 Baseline, CGVRG, CA-CGVRG, CGVRG+MT, CA-CGVRG+MT 다섯 설정의 CIDEr-D·SPICE. 세로축은 CIDEr-D 116, SPICE 20.5에서 시작한다._

사람 평가에는 저자가 아닌 평가자 3명이 참여해 MT-I을 Up-Down, GCN-LSTM, SGAE와 각각 비교했다. 비교 쌍마다 Karpathy 테스트 세트에서 이미지 50장을 무작위로 뽑았다. 평가자는 두 시스템의 캡션을 보고 첫 번째 캡션이 두 번째보다 훨씬 낫다(2), 낫다(1), 같다(0), 못하다(−1), 훨씬 못하다(−2) 중 하나를 고르는 5단계 리커트 척도로 답했다. 평가 항목은 충실도(fidelity, 오류가 적은가), 정보량(informativeness, 더 자세하고 정보가 많은가), 유창성(fluency) 세 가지다. 이미지마다 세 평가자의 점수를 평균해 0.5보다 크면 우세, $[-0.5, 0.5]$이면 동등, $-0.5$보다 작으면 열세로 센다.

| MT-I과 비교한 모델 | 충실도 (우세/동등/열세) | 정보량 (우세/동등/열세) | 유창성 (우세/동등/열세) |
|---|---|---|---|
| Up-Down | 44 / 46 / 10 | 60 / 34 / 6 | 18 / 72 / 10 |
| GCN-LSTM | 40 / 52 / 8 | 32 / 50 / 18 | 12 / 76 / 12 |
| SGAE | 36 / 56 / 8 | 30 / 48 / 22 | 6 / 90 / 4 |

_표 3. 사람 평가 결과. 단위는 비교 쌍별 이미지 50장 중 비율(%)이다._

충실도에서는 세 비교 모두 우세 비율이 열세 비율보다 높다. 정보량은 Up-Down 대비 60% 대 6%로 차이가 크지만, 그래프를 쓰는 GCN-LSTM과 SGAE에 대해서는 32% 대 18%, 30% 대 22%로 좁아진다. 유창성은 세 비교에서 동등 판정이 각각 72%, 76%, 90%로 대부분을 차지한다. 비교 규모는 쌍마다 이미지 50장, 평가자 3명이며, 이 절에는 평가자 간 일치도가 제시되지 않는다.

## 캡션 유도 그래프의 효과를 분리해 읽을 수 있는 범위

원문 Figure 7은 이미지, 검출된 캡션 유도 시각 관계 그래프, 정답 문장, 생성 문장, 학습된 관계 조합을 함께 보여 주는 정성 사례다. 논문은 위쪽 가운데 예시에서 모델이 'filled with'와 'in front of'처럼 이미지 이해에 핵심적인 술어를 그래프에 포함하고, 이를 바탕으로 더 포괄적인 설명을 생성한다고 설명한다. 같은 예시에서 모델이 만든 (table, filled with, food)는 학습 세트에 나타나지 않은 새 조합이라고 한다.

정량 실험에는 그래프 출처만 바꿔 캡션 유도의 효과를 분리한 비교가 없다. Figure 6에서 Baseline을 뺀 네 설정은 모두 CGVRG를 쓰고 그 위에 그래프 합성곱과 다중 과제 생성을 더하거나 뺀다. 같은 디코더에서 그래프만 사전학습 VRD 그래프로 바꾼 설정은 들어 있지 않다. 설정 이름대로라면 Baseline과 CGVRG의 비교는 기준선에 캡션 유도 그래프를 더한 효과를 보여 주지만, 그 차이에는 그래프를 쓴다는 사실과 그 그래프를 캡션으로 유도했다는 사실이 섞여 있다. 사전학습 VRD 그래프를 쓰는 GCN-LSTM과의 비교(표 1, 2)에서는 다중 과제 생성 여부도 함께 다르므로, 이 차이도 그래프 출처만의 효과로 볼 수 없다. 저자들이 동기로 든 'VRD 사전학습 도메인과 멀수록 커지는 간극'도 서술된 실험에서는 MSCOCO 밖의 데이터로 확인하지 않는다.

설계에서 직접 따라 나오는 범위도 있다. 술어 범주는 학습 캡션의 상위 빈도 200개로 정해지므로 그래프에 들어갈 수 있는 술어는 이 목록으로 제한된다. bag 레이블은 장면 그래프 파서가 뽑은 트리플에서 나오므로, 파서가 트리플을 잘못 뽑으면 그 오류가 식 (5)의 양성·음성 bag에 그대로 들어간다고 해석할 수 있다. 학습 파이프라인에는 생성기 학습 앞에 검출 모듈 학습 단계가 하나 더 있다. 영역 쌍 분류의 계산량은 영역 수에 대해 제곱으로 늘지만, 학습 시간이나 메모리 수치는 실험 절에 제시되지 않는다. 저자들은 결론에서 이 방법을 다른 언어-시각 모델링 과제로 확장할 계획을 밝힌다.
