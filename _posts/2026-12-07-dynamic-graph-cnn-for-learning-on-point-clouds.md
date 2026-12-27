---
title: "Dynamic Graph CNN for Learning on Point Clouds"
seo_title: "DGCNN 논문 리뷰: EdgeConv로 점군의 그래프를 매층 다시 그리기"
date: 2026-12-07 10:00:00 +0900
permalink: /posts/dynamic-graph-cnn-for-learning-on-point-clouds/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, edgeconv, graph-neural-network, 3d-vision]
description: "점마다 k-NN 그래프를 만들고 층마다 특징 공간에서 그래프를 다시 계산하는 EdgeConv·DGCNN의 수식과 구조를 정리한다. ModelNet40, ShapeNet Part, S3DIS 결과를 비교 조건과 비용과 함께 살펴본다."
related: [adaptive-graph-convolution-for-point-cloud-analy, point-transformer, learning-for-3d-point-clouds-a-survey]
paper:
  authors: "Yue Wang, Yongbin Sun, Ziwei Liu, Sanjay E. Sarma, Michael M. Bronstein, Justin M. Solomon"
  venue: "ACM TOG 2019"
  institutions: ["MIT", "UC Berkeley", "Imperial College London"]
  notable_authors: ["Ziwei Liu", "Michael M. Bronstein"]
  url: "https://doi.org/10.1145/3326362"
---

DGCNN(Dynamic Graph CNN)은 점군(point cloud)의 각 점을 k-최근접 이웃(k-nearest neighbor, k-NN)과 연결해 그래프를 만든다. 그 위에서 EdgeConv 연산이 점과 이웃 사이의 관계를 에지 특징(edge feature)으로 학습한다. 이 그래프는 고정되어 있지 않고 층마다 직전 층의 특징 공간에서 다시 계산된다. 그래서 입력 좌표에서 멀리 떨어진 점도 깊은 층에서는 서로의 이웃이 될 수 있다. 논문은 이 구조를 ModelNet40 분류, ShapeNet Part 부품 분할, S3DIS 실내 장면 분할에서 평가한다.

## PointNet의 점별 독립 처리와 그래프 CNN의 고정 그래프

점군은 LiDAR 스캐너나 스테레오 복원 같은 3D 센싱 기술이 내놓는 출력이다. 점의 위치는 공간에 연속적으로 흩어져 있고, 나열 순서를 바꿔도 같은 형상을 나타낸다. 그래서 규칙 격자를 전제로 하는 표준 CNN에 그대로 넣을 수 없다. 점군을 3D 격자로 바꾸는 방식도 있다. 하지만 논문은 이 방식이 양자화 아티팩트(quantization artifact)와 과도한 메모리 사용 때문에 고해상도의 세부 특징을 잡기 어렵다고 정리한다.

PointNet은 점마다 독립적으로 특징을 계산한 뒤 대칭 함수로 모아 점 순서에 대한 불변성(permutation invariance)을 얻는다. PointNet++ 등 후속 연구는 점 하나가 아니라 이웃 단위로 처리해 국소 특징을 활용한다. 그러나 논문은 이 방법들도 순서 불변성을 유지하려고 국소 규모에서 점을 독립적으로 다루며, 그 결과 점들 사이의 기하학적 관계를 놓친다고 진단한다. 그래프 위에서 합성곱을 정의하는 계열은 라플라시안 고유벡터를 쓰는 스펙트럼 방식부터 국소 패치를 직접 정의하는 공간 방식(GCNN, MoNet 등)까지 다양하다. 다만 이들은 모두 주어진 고정 그래프 위에서 동작한다.

논문은 EdgeConv를 이 두 한계에 대한 대응으로 제시한다. 점 특징을 점 자신의 임베딩에서 바로 만들지 않고, 점과 이웃의 관계를 나타내는 에지 특징에서 만든다. 이웃 관계는 층마다 새로 정한다. EdgeConv는 미분 가능해서 기존 구조에 끼워 넣을 수 있다. 논문 서론은 특징 변환(feature transformation)을 쓰지 않는 PointNet 기본 버전에 EdgeConv를 넣었다고 설명한다. 실제 변환 블록 구성은 과제마다 다르다. 분류망은 입력 좌표를 정렬하는 공간 변환 네트워크(spatial transformer network)까지 뺀다. 반면 분할망은 입력 점군을 3×3 행렬로 정렬하는 공간 변환 네트워크를 EdgeConv 앞에 둔다. 논문은 동영상 인식 분야에서 비슷한 착상을 다룬 연구로 Non-local Neural Networks를 함께 언급한다.

## EdgeConv: 이웃 에지마다 에지 함수를 계산하고 채널별 대칭 연산으로 모은다

$n$개 점으로 이루어진 $F$차원 점군을 $\mathbf{X}=\{\mathbf{x}_1,\dots,\mathbf{x}_n\}\subseteq\mathbb{R}^F$로 쓴다. 입력층의 가장 단순한 경우는 $F=3$, 즉 $\mathbf{x}_i=(x_i,y_i,z_i)$이며, 여기에 색이나 표면 법선을 덧붙일 수 있다. 신경망 안에서는 각 층이 직전 층의 출력을 받으므로 $F$는 그 층의 특징 차원이 된다. 이 점군 위에 방향 그래프 $\mathcal{G}=(\mathcal{V},\mathcal{E})$를 만든다. 여기서 $\mathcal{V}=\{1,\dots,n\}$, $\mathcal{E}\subseteq\mathcal{V}\times\mathcal{V}$다. 가장 단순한 경우 $\mathcal{G}$는 $\mathbb{R}^F$에서의 k-NN 그래프이고, 각 노드가 자기 자신을 가리키는 self-loop를 포함한다.

에지 특징은 $\mathbf{e}_{ij}=h_\Theta(\mathbf{x}_i,\mathbf{x}_j)$로 정의한다. $h_\Theta:\mathbb{R}^F\times\mathbb{R}^F\to\mathbb{R}^{F'}$는 학습 파라미터 집합 $\Theta$를 가진 비선형 함수다. EdgeConv는 점 $i$에서 나가는 모든 에지의 특징에 채널별 대칭 집계 연산 $\square$(예: 합 $\sum$ 또는 max)를 적용한다.

$$
\mathbf{x}'_i=\mathop{\square}_{j:(i,j)\in\mathcal{E}} h_\Theta(\mathbf{x}_i,\mathbf{x}_j) \tag{1}
$$

이미지 합성곱에 대응시키면 $\mathbf{x}_i$가 중심 픽셀이고 $\{\mathbf{x}_j:(i,j)\in\mathcal{E}\}$가 그 주위 패치다. 이 연산은 $n$개의 $F$차원 점을 받아 같은 수의 $F'$차원 점을 내놓으므로 층을 그대로 쌓을 수 있다. $\square$가 대칭 연산이어야 하는 이유는 이웃 집합에 순서가 없기 때문이다. 같은 이웃 집합을 어떤 순서로 나열해도 $\mathbf{x}'_i$는 같아야 한다.

식 (1)에서 정해야 하는 것은 에지 함수 $h$와 집계 $\square$이고, 논문은 이 선택이 EdgeConv의 성질에 결정적인 영향을 준다고 본다. 예를 들어 점이 규칙 격자 위의 픽셀이고, 그래프가 각 픽셀 주위의 고정 크기 패치를 연결한다고 하자. 이때 에지 함수로 $\boldsymbol\theta_m\cdot\mathbf{x}_j$를, 집계로 합(sum)을 고르면 표준 합성곱이 된다.

$$
x'_{im}=\sum_{j:(i,j)\in\mathcal{E}}\boldsymbol\theta_m\cdot\mathbf{x}_j \tag{2}
$$

$\Theta=(\boldsymbol\theta_1,\dots,\boldsymbol\theta_M)$는 $M$개 필터의 가중치이고, 각 $\boldsymbol\theta_m$은 $\mathbf{x}$와 같은 차원이며, $\cdot$은 유클리드 내적이다. 점군에서는 $h$에 무엇을 입력하느냐에 따라 기존 방법들이 구분된다.

| 식 | 에지 함수 $h_\Theta(\mathbf{x}_i,\mathbf{x}_j)$ | 사용하는 정보 | 논문이 대응시킨 방법 |
|---|---|---|---|
| (3) | $h_\Theta(\mathbf{x}_i)$ | 중심점만 사용. 국소 이웃 구조를 보지 않는 전역 형상 정보 | PointNet |
| (4) | $h_\Theta(\mathbf{x}_j)$ | 이웃점만 사용 | Atzmon et al.(PCNN)이 채택. 3.4절은 PointNet++의 에지 함수도 이 형태로 분류 |
| (6) | $h_\Theta(\mathbf{x}_j-\mathbf{x}_i)$ | 상대 좌표만 사용. 형상을 작은 패치의 모음으로 보며 전역 구조를 잃음 | — |
| (7) | $\bar h_\Theta(\mathbf{x}_i,\mathbf{x}_j-\mathbf{x}_i)$ | 패치 중심(전역 구조)과 상대 좌표(국소 이웃)를 함께 사용 | DGCNN |

식 (3)은 이웃 구조를 전혀 보지 않는다. 이 선택에서 PointNet은 EdgeConv의 특수한 경우가 된다. 반대로 식 (6)은 이웃과의 차이만 보므로 패치가 형상 전체의 어디에 있는지 알 수 없다. 논문이 채택한 식 (7)은 두 인자가 대칭적으로 들어가지 않는 비대칭(asymmetric) 에지 함수로, 패치 중심 $\mathbf{x}_i$와 상대 좌표 $\mathbf{x}_j-\mathbf{x}_i$를 함께 받는다. 논문은 이를 다음 연산자로 구체화한다.

$$
e'_{ijm}=\mathrm{ReLU}\big(\boldsymbol\theta_m\cdot(\mathbf{x}_j-\mathbf{x}_i)+\boldsymbol\phi_m\cdot\mathbf{x}_i\big) \tag{8}
$$

$$
x'_{im}=\max_{j:(i,j)\in\mathcal{E}} e'_{ijm} \tag{9}
$$

$m=1,\dots,M$은 출력 채널이므로 한 층의 출력 차원은 $F'=M$이다. $\boldsymbol\theta_m$과 $\boldsymbol\phi_m$은 $\mathbf{x}$와 내적하므로 $F$차원이고, 전체 파라미터는 $\Theta=(\boldsymbol\theta_1,\dots,\boldsymbol\theta_M,\boldsymbol\phi_1,\dots,\boldsymbol\phi_M)$이다. $\boldsymbol\theta_m$은 이웃의 상대 위치, 즉 패치의 국소 형상에 반응한다. $\boldsymbol\phi_m$은 패치 중심의 위치, 즉 전역 형상 안에서 패치가 차지하는 자리에 반응한다. max는 채널마다 이웃 가운데 가장 큰 응답을 남긴다.

논문은 식 (8)을 공유 MLP(shared MLP)로 구현할 수 있다고 적는다. 식 (8)의 ReLU 안쪽 항은 다음과 같이 다시 쓸 수 있다.

$$
\boldsymbol\theta_m\cdot(\mathbf{x}_j-\mathbf{x}_i)+\boldsymbol\phi_m\cdot\mathbf{x}_i=
\begin{bmatrix}\boldsymbol\phi_m\\ \boldsymbol\theta_m\end{bmatrix}\cdot
\begin{bmatrix}\mathbf{x}_i\\ \mathbf{x}_j-\mathbf{x}_i\end{bmatrix}
$$

따라서 $M$개 채널 전체는 에지마다 만든 $2F$차원 벡터 $[\mathbf{x}_i;\,\mathbf{x}_j-\mathbf{x}_i]$에 $M\times 2F$ 가중치 행렬 하나를 곱하고 ReLU를 적용하는 연산이다. 같은 가중치를 모든 에지 $(i,j)$에 적용하므로 "공유"라고 부른다. MLP 층을 더 쌓으면 식 (7)의 더 일반적인 $\bar h_\Theta$를 구현하게 된다. 뒤의 그림 3에 있는 EdgeConv 블록이 에지 특징에 다층 퍼셉트론을 적용하는 구성이 바로 이 형태다.

![중심점과 이웃점 쌍에서 에지 특징을 계산하고 점마다 모으는 EdgeConv](/assets/img/posts/dynamic-graph-cnn-for-learning-on-point-clouds/fig2.png){: w="800" }
_그림 1. 왼쪽은 점 쌍에서 에지 특징을 계산하는 과정(이 예에서 에지 함수는 완전연결층), 오른쪽은 각 점에서 나가는 에지들의 특징을 집계하는 EdgeConv 연산이다 (논문 Figure 2)._

## 중심 좌표를 남겨 둔 대가: 순서 불변성과 부분적 평행이동 불변성

식 (9)의 max를 일반적인 에지 함수에 대해 쓰면 다음과 같다.

$$
\mathbf{x}'_i=\max_{j:(i,j)\in\mathcal{E}} h_\Theta(\mathbf{x}_i,\mathbf{x}_j) \tag{10}
$$

max는 대칭 함수이므로 이웃 $\mathbf{x}_j$의 나열 순서가 바뀌어도 $\mathbf{x}'_i$는 같다. 마지막에 점 특징을 모으는 전역 max 풀링도 순서에 불변이다. 논문은 다른 대칭 함수도 같은 성질을 준다고 적는다. 정의를 따라가 보면, 입력 점의 인덱스를 바꿔도 각 점의 이웃 집합은 그대로이고 점별 출력은 자기 점을 따라 재배열될 뿐이다. 따라서 전역 풀링을 거친 형상 특징은 바뀌지 않는다.

평행이동에 대해서는 결과가 다르다. 모든 점에 같은 벡터 $\mathbf{T}$를 더한 경우, 논문은 식 (8)의 ReLU를 생략하고 그 안쪽의 선형 항을 다음과 같이 전개한다.

$$
\begin{aligned}
e'_{ijm} &= \boldsymbol\theta_m\cdot(\mathbf{x}_j+\mathbf{T}-(\mathbf{x}_i+\mathbf{T}))+\boldsymbol\phi_m\cdot(\mathbf{x}_i+\mathbf{T})\\
&=\boldsymbol\theta_m\cdot(\mathbf{x}_j-\mathbf{x}_i)+\boldsymbol\phi_m\cdot(\mathbf{x}_i+\mathbf{T})
\end{aligned}
$$

$\boldsymbol\theta_m$ 쪽 항에서는 $\mathbf{T}$가 상쇄된다. 남는 변화는 $\boldsymbol\phi_m\cdot\mathbf{T}$ 하나이고, 이 값은 $i$와 $j$에 의존하지 않는다. 같은 전개를 식 (8)~(9)에 이어 적용하면, 평행이동이 출력 채널 $m$에 영향을 주는 경로는 모든 에지에 공통으로 더해지는 스칼라 $\boldsymbol\phi_m\cdot\mathbf{T}$뿐이다. 논문은 이 성질을 "부분적(partial)" 평행이동 불변성이라고 부른다. 식 (7)의 형태가 평행이동에 의존할 수 있는 부분을 명시적으로 드러내므로, 필요하면 그 부분을 끌 수 있다는 설명이다.

$\boldsymbol\phi_m=0$으로 두면 연산은 평행이동에 완전히 불변이 된다. 이때 에지 함수는 $\mathbf{x}_j-\mathbf{x}_i$만 보는 식 (6)과 같은 형태가 된다. 논문의 표현을 빌리면, 모델이 패치의 위치와 방향을 무시한 채 순서 없는 패치 집합만으로 물체를 인식하는 셈이다. DGCNN은 $\mathbf{x}_i$를 남겨 패치의 국소 기하와 전역 형상 정보를 함께 쓰고, 그 대가로 완전한 평행이동 불변성을 포기한다.

## 층마다 특징 공간에서 다시 고르는 k-NN 이웃

논문은 각 층이 만든 특징 공간에서 최근접 이웃으로 그래프를 다시 계산하는 편이 실험상 유리하다고 밝힌다. 그리고 이 동적 그래프 갱신을 고정된 입력 그래프에서 동작하는 그래프 CNN과의 핵심 차이로 둔다. $l$번째 층은 자기 그래프 $\mathcal{G}^{(l)}=(\mathcal{V}^{(l)},\mathcal{E}^{(l)})$를 가지며, 점 $i$의 에지는 $(i,j_{i1}),\dots,(i,j_{ik_l})$이다. 여기서 $\mathbf{x}^{(l)}_{j_{i1}},\dots,\mathbf{x}^{(l)}_{j_{ik_l}}$은 $\mathbf{x}^{(l)}_i$에 가장 가까운 $k_l$개 점이다. 구현에서는 특징 공간에서 쌍별 거리 행렬을 계산한 뒤 점마다 가장 가까운 $k$개를 고른다. 즉 그래프는 신경망을 평가하기 전에 정해 두는 상수가 아니라 각 층의 특징에 따라 정해진다.

논문은 이 갱신의 효과를 두 가지로 설명한다. 첫째, 이웃이 특징 공간에서 정해지므로 정보가 입력 공간의 근접성과 무관하게 비국소적으로 퍼진다. 둘째, 각 층의 그래프는 희소하지만 수용 영역(receptive field)은 점군의 지름만큼 커진다. 논문은 EdgeConv의 성질이 평행이동 불변성과 비국소성(non-locality)의 중간에 있다고 표현한다.

![입력 공간, 점군 변환 뒤, 마지막 층 특징 공간에서 빨간 점까지의 거리](/assets/img/posts/dynamic-graph-cnn-for-learning-on-point-clouds/fig4.jpg){: w="700" }
_그림 2. 분류망에서 빨간 점과 나머지 점 사이의 거리(노랑: 가까움, 파랑: 멂). 각 묶음의 왼쪽은 입력 3차원 공간의 유클리드 거리, 가운데는 점군 변환 단계 뒤의 거리, 오른쪽은 마지막 층 특징 공간의 거리다. 입력 좌표에서는 떨어져 있는 책장의 선반들, 테이블의 다리들이 마지막 층에서는 가깝게 모인다 (논문 Figure 4)._

그림 2는 정성적 관찰이다. 의미가 비슷한 구조가 깊은 층에서 가까워지는 경향을 보여 주지만, 이를 정량화한 지표는 아니다. 또 논문 캡션은 가운데 열을 점군 변환 단계 뒤의 거리로 설명하는데, 4.1절의 분류 실험 구성은 이 변환 블록을 쓰지 않는다. 그래서 그림이 어느 구성의 분류망에서 나왔는지는 원문만으로 분명하지 않다.

한 층의 계산 순서는 식 (7)~(9)와 뒤의 그림 3에 있는 EdgeConv 블록 설명을 바탕으로 다음처럼 정리할 수 있다.

```text
# EdgeConv 한 층: 식 (7)~(9). 그래프는 이 층의 입력 특징으로 매번 새로 만든다.
입력  X : n × F        # 첫 층은 좌표(F = 3), 이후는 직전 EdgeConv 층의 출력
1. D  ← X의 모든 점 쌍 사이 거리                       # n × n
2. N  ← D의 각 행에서 거리가 가장 작은 k개 열 인덱스       # n × k
3. E[i, a] ← concat( X[i], X[N[i, a]] − X[i] )         # n × k × 2F
4. H  ← 공유 MLP(E)                                   # n × k × F', 모든 에지에 같은 가중치
5. X'[i] ← 채널별 max over a ( H[i, a] )               # n × F'
출력  X' : n × F'      # 다음 층은 X'로 1단계부터 다시 계산
```

이 의사코드는 뒤에 나오는 Table 4 기준으로 중심화와 동적 그래프를 모두 켠 구성이다. 동적 그래프를 끄면 1~2단계를 입력 좌표에서 한 번만 계산해 모든 층에 재사용하고, 중심화를 끄면 3단계의 에지 입력이 $[\mathbf{x}_i;\,\mathbf{x}_j]$가 된다. Table 2·3의 고정 그래프 baseline(Ours (baseline))은 정확도가 Table 4에서 둘 다 끈 첫째 행과 같으므로, 두 요소를 모두 끈 구성으로 읽힌다. 구현할 때 확인할 지점은 다음과 같다.

- 2단계의 인덱스 선택은 특징값에 대해 구간별로 상수다. 따라서 기울기는 선택된 이웃의 에지 특징(3~5단계)을 통해서만 흐르고, 그래프 자체는 학습 중 파라미터가 바뀌면서 간접적으로 바뀐다. 논문도 같은 입력에서조차 학습 중에 그래프가 바뀐다고 적는다.
- 그래프가 self-loop를 포함하므로 $\mathbf{x}_j-\mathbf{x}_i=\mathbf{0}$인 자기 자신과의 에지도 집계에 들어간다. 자기 자신은 거리가 0이어서 최근접 후보의 맨 앞에 온다. 이것을 $k$개 안에 포함할지 따로 더할지에 따라 실제로 보는 다른 점의 수가 $k-1$개와 $k$개로 달라지므로, 구현에서 한쪽으로 정해 두어야 한다.

## PointNet, PointNet++, MoNet을 EdgeConv의 설정값으로 다시 읽기

논문 Table 1은 기존 방법을 집계 연산, 에지 함수, 학습 파라미터로 정리한다.

| 방법 | 집계 | 에지 함수 | 학습 파라미터 |
|---|:---:|---|:---:|
| PointNet | — | $h_\Theta(\mathbf{x}_i,\mathbf{x}_j)=h_\Theta(\mathbf{x}_i)$ | $\Theta$ |
| PointNet++ | max | $h_\Theta(\mathbf{x}_i,\mathbf{x}_j)=h_\Theta(\mathbf{x}_j)$ | $\Theta$ |
| MoNet | $\sum$ | $h_{\boldsymbol\theta_m,\boldsymbol{w}_n}(\mathbf{x}_i,\mathbf{x}_j)=\boldsymbol\theta_m\cdot\big(\mathbf{x}_j\odot g_{\boldsymbol{w}_n}(u(\mathbf{x}_i,\mathbf{x}_j))\big)$ | $\boldsymbol{w}_n,\boldsymbol\theta_m$ |
| PCNN | $\sum$ | $h_{\boldsymbol\theta_m}(\mathbf{x}_i,\mathbf{x}_j)=(\boldsymbol\theta_m\cdot\mathbf{x}_j)\,g(u(\mathbf{x}_i,\mathbf{x}_j))$ | $\boldsymbol\theta_m$ |

표의 각주는 PCNN의 점별 가중치 $w_i$가 사실상 첫 층에서 계산되어 추가 특징으로 넘길 수 있으므로, 단순화를 위해 생략했다고 밝힌다.

논문은 PointNet을 $k=1$이어서 에지 집합이 비어 있는($\mathcal{E}=\emptyset$) 특수한 경우로 본다. 에지 함수는 식 (3)이므로 전역 기하만 보고 국소 기하는 보지 않는다. 앞에서 정의한 대로 그래프가 self-loop를 포함한다는 점과 함께 읽으면, 이는 각 점이 자기 자신만 이웃으로 갖는 경우로 해석할 수 있다. 그러면 식 (7)의 상대 좌표 입력은 $\mathbf{0}$이 되어 $\bar h_\Theta(\mathbf{x}_i,\mathbf{0})$, 즉 점별 함수만 남는다. 이는 식 (3)과 같은 꼴이다.

논문의 설명에 따르면 PointNet++는 입력 좌표의 유클리드 거리로 그래프를 만든다. 그리고 층마다 그래프 축소(coarsening)를 적용한다. 최원점 샘플링(farthest point sampling, FPS)으로 일부 점만 남기고 나머지는 버리므로, 그래프가 층을 거칠수록 작아진다. 쌍별 거리를 입력 좌표로 계산하므로 그래프는 학습 중 고정되어 있다. 위 표처럼 에지 함수는 식 (4)의 형태이고 집계는 max다.

논문은 그래프 CNN 가운데 가장 가까운 연구로 MoNet, ECC, Graph Attention Networks, 그리고 동시기 연구인 Atzmon et al.(PCNN)을 꼽는다. 이들의 공통점은 그래프 위의 국소 패치에서 합성곱형 연산을 정의한다는 것이다. MoNet은 그래프 구조로 국소 의사좌표(pseudo-coordinate) $u$를 계산하고(논문은 $u$가 노드 차수(degree)를 바탕으로 만들어진다고 적는다), 그 위에서 $M$개 성분 가우시안 혼합으로 합성곱을 정의한다. 위 표의 MoNet 에지 함수에서 $g$는 가우시안 커널, $\odot$는 원소별(Hadamard) 곱, $\boldsymbol{w}_1,\dots,\boldsymbol{w}_N$은 가우시안의 평균과 공분산을 나타내는 학습 파라미터, $\boldsymbol\theta_1,\dots,\boldsymbol\theta_M$은 학습되는 필터 계수다. 이 에지 함수를 이웃 에지 $j:(i,j)\in\mathcal{E}$에 대해 합한 것이 논문의 식 (11)이고, 이는 식 (1)에서 $\square=\sum$로 둔 경우다. ECC와 Graph Attention Networks는 가중치를 그래프 구조 대신 인접 노드의 특징으로 만든다는 점을 빼면 MoNet의 사례로 볼 수 있다.

PCNN은 MoNet의 특수한 경우로 정리된다. 가우시안 커널 $g$를 미리 정한 함수로 두어 가우시안의 학습 파라미터 $(w_1,\dots,w_N)$를 없애고, 점군에서 조밀한(dense) 그래프를 만들며, $u$로 $\mathbf{x}_i$와 $\mathbf{x}_j$ 사이의 유클리드 쌍별 거리를 쓴다.

$$
x'_{im}=\sum_{j:j\in\mathcal{V}}(\boldsymbol\theta_m\cdot\mathbf{x}_j)\,g(u(\mathbf{x}_i,\mathbf{x}_j)) \tag{12}
$$

합의 범위가 이웃 에지 $\mathcal{E}$가 아니라 모든 점 $\mathcal{V}$라는 것이 조밀한 그래프의 의미다. 필터 계수 $\boldsymbol\theta_m$은 PCNN에서도 학습 대상이다.

이 방법들은 모두 주어진 고정 그래프 위에서 합성곱형 연산을 적용한다. 논문은 자신들이 아는 한 DGCNN이 그래프가 층마다 바뀌는 첫 방법이며, 학습 중 파라미터가 갱신되면 같은 입력에서도 그래프가 바뀐다고 주장한다. 논문의 설명으로는 이 덕분에 모델이 국소 기하 특징을 추출하는 방법과 함께 점을 묶는(grouping) 방법도 학습한다.

## 4층 EdgeConv 분류망과 3층 EdgeConv 분할망

분류망은 그림 3의 위 분기에서 공간 변환 네트워크를 뺀 구성이다. 도식의 위 분기에는 이 변환 블록이 그려져 있고, EdgeConv 출력 채널도 64, 64, 64, 128로 표기되어 4.1절 본문의 64, 64, 128, 256과 다르다. 아래 설명은 이어 붙인 차원을 512로 적은 4.1절 본문을 따른다. EdgeConv 네 층을 쌓고, 각 층의 출력 특징으로 k-NN 그래프를 다시 계산해 다음 층에 쓴다. 모든 층에서 $k=20$이며, 2,048점 실험만 $k=40$이다. 지름길 연결(shortcut connection)로 네 층의 출력을 이어 붙여 다중 스케일 점 특징을 만든다. 공유 완전연결층(1,024)이 이를 통합하고, 전역 풀링으로 점군 전체의 특징을 얻는다. 원문은 이 풀링을 max/sum으로 표기한다. 차원 흐름은 다음과 같다.

```text
입력 점군             n × 3      (ModelNet40: n = 1,024, x·y·z만 사용)
EdgeConv 1           n × 64     ─┐
EdgeConv 2           n × 64     ─┤ 각 층의 출력 특징으로 k-NN 그래프를 다시 계산
EdgeConv 3           n × 128    ─┤
EdgeConv 4           n × 256    ─┘
이어 붙이기            n × 512    (64 + 64 + 128 + 256)
공유 완전연결층          n × 1024
전역 max/sum 풀링       1024
완전연결 512 → 완전연결 256 → c개 클래스 점수
```

마지막 두 완전연결층(512, 256)에는 keep probability 0.5의 dropout을 적용한다. 모든 층에는 LeakyReLU와 배치 정규화를 쓴다.

분할망은 공간 변환 네트워크 뒤에 EdgeConv 세 층을 두고, 공유 완전연결층(1,024)으로 앞 층들의 정보를 모은다. 그림 3의 점군 변환 블록(point cloud transform block)은 각 점의 좌표와, 그 점과 $k$개 이웃 사이의 좌표 차를 이어 붙인 텐서로 3×3 행렬을 추정한다. 그리고 이 행렬로 입력 점군을 정준 공간(canonical space)에 정렬한다. 지름길 연결은 모든 EdgeConv 출력을 국소 특징 기술자로 포함시킨다. 논문 Figure 3 캡션에 따르면, 이 국소 특징을 점군 전체를 요약한 전역 기술자 벡터(1D global descriptor)와 점마다 이어 붙인다. 도식에서는 범주 벡터(categorical vector)도 mlp {64}를 거쳐 1,024차원 전역 특징에 이어 붙고, 점마다 반복되어 n × 1088 텐서가 된다. 그 뒤 세 공유 완전연결층(256, 256, 128)을 거쳐 점마다 $p$개 의미 레이블의 점수를 낸다. 배치 정규화, dropout, ReLU는 분류망과 비슷한 방식으로 넣는다. 활성화 함수 표기는 서로 다르다. 식 (8)과 분할망 설명은 ReLU로, 분류망 설명은 LeakyReLU로 적는다.

![분류망과 분할망의 구조](/assets/img/posts/dynamic-graph-cnn-for-learning-on-point-clouds/fig3.jpg){: w="800" }
_그림 3. 분류망(위 분기)과 분할망(아래 분기)의 구조. 위 분기에는 점군 변환 블록이 포함되어 있지만, 논문의 분류 실험은 이 블록을 뺀 4.1절 본문의 구성을 쓴다. 분할망은 전역 기술자 벡터와 각 EdgeConv 출력을 점마다 이어 붙인다. 아래 두 상자는 점군 변환 블록과 EdgeConv 블록의 내부다 (논문 Figure 3)._

학습에는 SGD를 쓴다. 학습률은 0.1에서 시작해 cosine annealing으로 0.001까지 줄이며, momentum은 0.9, 배치 크기는 32다. 배치 정규화의 momentum은 0.9이고 배치 정규화 decay는 쓰지 않는다. $k$는 학습 데이터를 학습 80%와 검증 20%로 나눠 고른 뒤, 전체 학습 데이터로 다시 학습해 테스트한다. 논문은 다른 하이퍼파라미터도 비슷한 방식으로 골랐다고 적는다. 부품 분할 학습도 같은 설정을 쓰되, 배치 크기를 유지하려고 NVIDIA TITAN X GPU 2장에서 분산 학습했다.

## ModelNet40 분류 정확도와 Table 3의 크기·속도 비교

ModelNet40은 40개 범주, 12,311개 CAD 메쉬로 이루어지며, 9,843개를 학습에, 2,468개를 테스트에 쓴다. 실험 설정은 PointNet(Qi et al. 2017b)을 그대로 따른다. 모델마다 메쉬 면에서 1,024점을 균일하게 샘플링하고, 단위 구에 들어가도록 크기를 조정한다. 샘플링한 점의 $(x,y,z)$ 좌표만 쓴다. 학습 중에는 물체 크기를 무작위로 바꾸고 물체와 점의 위치를 섭동해 데이터를 증강한다.

| 방법 | Mean class accuracy | Overall accuracy |
|---|---:|---:|
| 3DShapeNets | 77.3 | 84.7 |
| VoxNet | 83.0 | 85.9 |
| Subvolume | 86.0 | 89.2 |
| VRN (single view) | 88.98 | — |
| VRN (multiple views) | 91.33 | — |
| ECC | 83.2 | 87.4 |
| PointNet | 86.0 | 89.2 |
| PointNet++ | — | 90.7 |
| Kd-net | — | 90.6 |
| PointCNN | 88.1 | 92.2 |
| PCNN | — | 92.3 |
| Ours (baseline) | 88.9 | 91.7 |
| Ours | 90.2 | 92.9 |
| Ours (2048 points) | 90.7 | 93.5 |

위 표는 논문 Table 2다. Ours 계열은 마지막 행만 2,048점 입력이고 나머지는 1,024점 입력이다. 전체 정확도(overall accuracy) 열에서는 Ours(2048 points)의 93.5%가 가장 높고, 1,024점 Ours의 92.9%가 그다음이다. 입력 점군의 근접성으로 정한 고정 그래프를 쓰는 baseline도 91.7%로, PointNet++의 90.7%보다 1.0%p 높다. 2,048점 실험에서 $k=40$을 쓴 것은 1,024점·$k=20$과 같은 밀도를 유지하기 위해서다.

비교 조건이 다른 행도 있다. PCNN은 1,200점 중 1,024점을 무작위로 뽑는 추가 증강을 학습과 테스트 모두에 쓴다. 클래스 평균 정확도(mean class accuracy) 열에서는 VRN(multiple views)의 91.33%가 Ours(2048 points)의 90.7%보다 높다. VRN은 전체 정확도를 보고하지 않는다.

| 모델 | Model size (MB) | Time (ms) | Accuracy (%) |
|---|---:|---:|---:|
| PointNet (Baseline) | 9.4 | 6.8 | 87.1 |
| PointNet | 40 | 16.6 | 89.2 |
| PointNet++ | 12 | 163.2 | 90.7 |
| PCNN | 94 | 117.0 | 92.3 |
| Ours (Baseline) | 11 | 19.7 | 91.7 |
| Ours | 21 | 27.2 | 92.9 |

논문 Table 3은 같은 ModelNet40 분류 실험(1,024점)에서 모델 크기, 순전파 시간, 정확도를 함께 비교한다. 논문은 DGCNN이 이 세 항목 사이에서 가장 좋은 균형을 보인다고 주장한다. 고정 그래프 baseline의 순전파 시간 19.7 ms는 PointNet++의 163.2 ms보다 약 8.3배 짧다. 논문 본문은 이를 "일곱 배 빠르다"고 요약한다.

동적 그래프 버전을 PCNN과 비교하면 모델 크기(94 MB 대 21 MB)와 시간(117.0 ms 대 27.2 ms)이 모두 작고, 정확도는 92.3%에서 92.9%로 0.6%p 높다. PointNet++와 비교하면 시간은 163.2 ms 대 27.2 ms로 짧지만, 모델 크기는 12 MB 대 21 MB로 오히려 크다.

고정 그래프 baseline에서 동적 버전으로 바꾸면 모델 크기는 11 MB에서 21 MB로, 시간은 19.7 ms에서 27.2 ms로 늘고, 정확도는 91.7%에서 92.9%로 오른다. 두 행의 정확도는 다음 절 Table 4의 첫째 행(중심화·동적 그래프 모두 끔)과 셋째 행(둘 다 켬)의 값과 같다. 따라서 이 정확도 차이는 동적 그래프 하나가 아니라 중심화와 동적 그래프를 함께 켠 결과로 읽어야 한다. Table 3은 크기·시간 증가를 두 요소별로 나누어 보고하지 않는다.

## 중심화·동적 그래프·k가 각각 움직인 ModelNet40 정확도

| CENT | DYN | MPOINTS | Mean class accuracy (%) | Overall accuracy (%) |
|:---:|:---:|:---:|---:|---:|
| | | | 88.9 | 91.7 |
| x | | | 89.3 | 92.2 |
| x | x | | 90.2 | 92.9 |
| x | x | x | 90.7 | 93.5 |

논문 Table 4에서 x는 해당 구성 요소를 켰다는 뜻이다. CENT는 중심화(centralization), DYN은 층마다 그래프를 다시 계산하는 것, MPOINTS는 2,048점 입력이다. 논문 본문은 전체 정확도 기준으로 중심화가 약 0.5%p(91.7%→92.2%), 동적 그래프가 약 0.7%p(92.2%→92.9%), 2,048점 입력이 0.6%p(92.9%→93.5%)의 향상을 냈다고 적는다. 표는 구성 요소를 하나씩 누적해 켜므로, 중심화 없이 동적 그래프만 켠 조합은 들어 있지 않다. 논문은 동적 그래프의 효과에 대한 정성적 근거로 그림 2(논문 Figure 4)를 함께 든다.

중심화는 에지 입력을 $[\mathbf{x}_i;\,\mathbf{x}_j]$ 대신 $[\mathbf{x}_i;\,\mathbf{x}_i-\mathbf{x}_j]$로 이어 붙이는 것이다. 공유 MLP의 첫 선형층만 놓고 보면, 임의의 가중치 $\mathbf{a},\mathbf{b}$에 대해 다음이 성립한다.

$$
\mathbf{a}\cdot\mathbf{x}_i+\mathbf{b}\cdot\mathbf{x}_j=(\mathbf{a}+\mathbf{b})\cdot\mathbf{x}_i-\mathbf{b}\cdot(\mathbf{x}_i-\mathbf{x}_j)
$$

따라서 두 입력 방식이 첫 선형층에서 표현할 수 있는 함수의 집합은 같고, 차이는 가중치를 매개변수화하는 방식에 있다. 이 항등식만으로는 중심화를 켰을 때 전체 정확도가 91.7%에서 92.2%로 오른 원인을 설명할 수 없고, Table 4도 그 원인을 따로 분석하지 않는다. 같은 항등식에 따라, 식 (7)의 $\mathbf{x}_j-\mathbf{x}_i$와 Table 4 설명의 $\mathbf{x}_i-\mathbf{x}_j$는 부호 차이를 가중치가 흡수하므로 어느 쪽으로 구현해도 표현할 수 있는 함수는 같다.

| k | Mean class accuracy (%) | Overall accuracy (%) |
|---:|---:|---:|
| 5 | 88.0 | 90.5 |
| 10 | 88.9 | 91.4 |
| 20 | 90.2 | 92.9 |
| 40 | 89.4 | 92.4 |

논문 Table 5는 1,024점 입력에서 이웃 수 $k$를 바꾼 결과다. 두 지표 모두 $k=20$에서 가장 높다. $k=40$에서는 전체 정확도가 92.9%에서 92.4%로 0.5%p 떨어진다. 논문은 가능한 모든 $k$를 실험하지는 않았다고 밝힌다. 그리고 이 결과가 "일정한 밀도에서 $k$가 크면 유클리드 거리가 측지(geodesic) 거리를 더 이상 근사하지 못해 패치의 기하가 무너진다"는 가설을 확인한다고 적는다. 다만 표가 직접 보여 주는 것은 $k$에 따른 정확도 변화이고, 측지 거리 근사를 따로 측정한 결과는 아니다. 2,048점에서 같은 밀도를 위해 $k=40$을 쓴 설정과 함께 보면, 논문은 $k$를 점 밀도와 함께 조정해야 하는 값으로 다룬다.

점 밀도 변화에 대한 견고성은 1,024점·$k=20$으로 학습한 모델에서, 테스트 때 입력 점을 무작위로 떨어뜨려 측정했다. 논문은 점의 절반을 떨어뜨려도 합리적인 결과를 유지하지만, 512점보다 적어지면 성능이 크게 떨어진다고 보고한다.

![입력 점을 무작위로 떨어뜨렸을 때의 결과와 점 개수별 점군](/assets/img/posts/dynamic-graph-cnn-for-learning-on-point-clouds/fig5.png){: w="600" }
_그림 4. 왼쪽은 테스트 때 입력 점을 무작위로 떨어뜨린 결과(학습은 1,024점, k = 20), 오른쪽은 점 개수가 다른 점군 예시다 (논문 Figure 5)._

## 부품 분할과 실내 장면 분할: 평균 mIoU에서 PointCNN이 앞선 비교

ShapeNet Part 데이터셋은 16개 물체 범주의 3D 형상 16,881개로 이루어지며, 모두 50개 부품으로 주석되어 있다. 각 점을 미리 정한 부품 레이블 중 하나로 분류하는 과제다. 학습 형상마다 2,048점을 샘플링했고, 샘플링된 점 집합 대부분은 여섯 개 미만의 부품 레이블을 갖는다. 데이터 분할은 공식 학습·검증·테스트 분할을 따른다. 평가는 PointNet과 같은 방식이다. 한 형상의 IoU는 그 형상에 나타난 부품별 IoU의 평균이고, 평균 mIoU는 모든 테스트 형상의 IoU를 평균한 값이다. 범주 평균이 아니라 형상 평균이므로, 테스트 형상이 많은 범주가 결과에 더 크게 영향을 준다.

| 방법 | 평균 mIoU (%) |
|---|---:|
| PointNet | 83.7 |
| PointNet++ | 85.1 |
| Kd-Net | 82.3 |
| LocalFeatureNet | 84.3 |
| PCNN | 85.1 |
| PointCNN | 86.1 |
| Ours | 85.2 |

위 표는 논문 Table 6의 평균 열이다. DGCNN의 85.2%는 PointNet++와 PCNN의 85.1%와 비슷하고, PointCNN의 86.1%보다 0.9%p 낮다. 범주별로 보면 16개 범주 가운데 DGCNN이 최고값을 기록한 범주는 없다. 형상이 66개인 rocket에서는 63.5%로 PointCNN의 64.2% 다음이다. 형상이 202개인 motor에서는 66.3%로, PointNet++ 71.6%, PCNN 73.2%, PointCNN 77.2%보다 낮다.

정량 지표 밖의 관찰도 있다. 분할 모델의 셋째 EdgeConv 층 특징 공간에서는 한 점군의 점이 같은 범주의 다른 점군에서도 의미가 비슷한 부위의 점들과 가깝다(논문 Figure 8). 또 여섯 방향(위, 아래, 좌, 우, 앞, 뒤) 중 한쪽에서 점을 여러 비율로 잘라낸 부분 데이터에서는, 남긴 점의 비율이 커질수록 mean IoU가 오른다. 논문은 이를 근거로 모델이 부분 데이터에 견고하다고 적는다.

![남긴 점 비율에 따른 mean IoU와 부분 데이터 분할 결과](/assets/img/posts/dynamic-graph-cnn-for-learning-on-point-clouds/fig9.png){: w="600" }
_그림 5. 왼쪽은 여섯 방향 중 한쪽에서 점을 잘라냈을 때 남긴 점 비율(keep ratio)에 따른 mean IoU, 오른쪽은 행마다 같은 방향에서 점을 잘라낸 비행기 모델의 분할 결과다. 논문은 남긴 점이 많아질수록 엔진(turbine) 부분의 분할이 나아진다고 적는다 (논문 Figure 9)._

S3DIS는 6개 실내 구역, 총 272개 방의 3D 스캔 점군이다. 각 점은 13개 의미 범주(board, bookcase, chair, ceiling, beam 등)와 clutter 가운데 하나로 레이블된다. PointNet의 설정을 따라 방을 1m×1m 블록으로 나누고, 각 점을 XYZ, RGB, 정규화된 공간 좌표로 이루어진 9차원 벡터로 표현한다. 학습 때는 블록마다 4,096점을 샘플링하고, 테스트에서는 모든 점을 쓴다. 결과는 여섯 구역에 대한 6-fold 교차 검증의 평균이다. 모델은 부품 분할 모델과 비슷하지만, 범주 벡터를 쓰지 않고 점마다 의미 범주의 확률분포를 낸다. 비교 대상 가운데 PointNet baseline은 국소 점 밀도, 국소 곡률, 법선으로 만든 수작업 특징을 MLP 분류기에 넣는다. MS+CU와 G+RCU는 3D 장면에서 수용 영역을 넓히려고 Engelmann et al.이 제안한 두 구조다.

| 방법 | Mean IoU | Overall accuracy |
|---|---:|---:|
| PointNet (baseline) | 20.1 | 53.2 |
| PointNet | 47.6 | 78.5 |
| MS + CU(2) | 47.8 | 79.2 |
| G + RCU | 49.7 | 81.1 |
| PointCNN | 65.39 | — |
| Ours | 56.1 | 84.1 |

논문 Table 7에서 DGCNN의 전체 정확도 84.1은 이 지표를 보고한 방법 가운데 가장 높다. mean IoU 56.1은 G+RCU의 49.7, PointNet의 47.6보다 높지만 PointCNN의 65.39보다 낮다. PointCNN은 전체 정확도를 보고하지 않는다. 논문 도입부는 ModelNet40과 함께 S3DIS 결과를 특히 내세우지만, mean IoU 기준으로는 비교군 중 PointCNN이 더 높다. 정성적으로는 DGCNN의 분할 결과가 PointNet보다 매끄럽다는 것이 논문의 관찰이다.

![S3DIS 분할 결과 비교](/assets/img/posts/dynamic-graph-cnn-for-learning-on-point-clouds/fig10.jpg){: w="700" }
_그림 6. S3DIS 분할 결과. 왼쪽부터 PointNet, DGCNN, 정답, 원래 색의 점군이다. 논문은 위 두 행의 벽(청록), 아래 두 행의 의자(빨강)와 기둥(자홍)에서 DGCNN의 결과가 더 매끄럽다고 설명한다 (논문 Figure 10)._

## 쌍별 거리 행렬과 쌍 단위 관계에 묶인 확장 방향

논문은 이 결과를 근거로, 딥러닝 구성 요소를 도입한 뒤에도 3D 인식에서 국소 기하 특징이 중요하다고 해석한다. 동시에 다음과 같은 확장 방향을 제시한다.

- 효율과 확장성: k-NN 질의를 쌍별 거리 계산 대신 빠른 자료구조로 처리하는 등, 구현 세부를 다시 설계할 여지가 있다. 3.2절의 구현은 층마다 특징 공간에서 쌍별 거리 행렬을 만든다. 점이 $n$개이면 층마다 $n\times n$개의 거리를 계산하므로, 이 비용은 점 수의 제곱에 비례해 늘어난다.
- 쌍 단위 관계: 에지 함수가 두 점만 입력받으므로, 더 큰 점 튜플 사이의 고차 관계를 다루도록 확장할 수 있다.
- 공유되지 않는 변환 네트워크: 국소 패치마다 다르게 작동하는 변환 네트워크를 두면 모델의 유연성을 높일 수 있다.
- 내재적·외재적 정보의 균형: 저자들은 실험 결과가 내재적(intrinsic) 특징이 점 좌표만큼, 혹은 그 이상으로 가치 있음을 시사한다고 본다. 그리고 둘의 균형을 실용적이면서 이론적으로 정당화된 틀로 잡으려면 기하 처리의 이론과 실무가 모두 필요하다고 적는다.
- 3D 기하 밖의 점군: 문서 검색이나 영상 처리에서 나오는 추상적인 점군에 이 기법을 적용해 볼 수 있다.

저자들이 제시한 확장 방향과 별개로, 실험 결과에는 다음 조건이 걸려 있다. ModelNet40에서 $k$는 점 밀도와 함께 조정되었다(1,024점에 $k=20$, 2,048점에 $k=40$). 1,024점으로 학습한 분류 모델은 테스트 입력이 512점 미만으로 줄면 성능이 크게 떨어진다. 부품 분할과 S3DIS의 mean IoU에서는 비교군 중 PointCNN이 앞선다. Table 3에서 중심화와 동적 그래프를 쓴 버전은 고정 그래프 baseline보다 모델 크기와 순전파 시간이 늘었으므로, 정확도 향상은 이 비용과 함께 평가해야 한다.
