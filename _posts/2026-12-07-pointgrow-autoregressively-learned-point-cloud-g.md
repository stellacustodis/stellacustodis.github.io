---
title: "PointGrow: Autoregressively Learned Point Cloud Generation with Self-Attention"
seo_title: "PointGrow 논문 리뷰: 점을 하나씩 그리는 자기회귀 점군 생성"
date: 2026-12-07 10:00:00 +0900
permalink: /posts/pointgrow-autoregressively-learned-point-cloud-g/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, autoregressive-model, self-attention, 3d-generation]
description: "점군의 결합확률을 z→y→x 좌표별 조건부 분포의 곱으로 분해해 점을 하나씩 샘플링하고, 앞선 점들의 문맥을 학습된 가중치로 모으는 SACA 모듈을 더한 자기회귀 점군 생성 모델 PointGrow를 수식과 구현 관점에서 정리한다."
related: [3d-point-cloud-generation-via-autoregressive-up, autoregressive-models-in-vision-a-survey, point-transformer]
paper:
  authors: "Yongbin Sun, Yue Wang, Ziwei Liu, Joshua E Siegel, Sanjay E Sarma"
  venue: "WACV 2020"
  institutions: ["MIT", "The Chinese University of Hong Kong", "Michigan State University"]
  notable_authors: ["Ziwei Liu"]
---

PointGrow는 점군(point cloud)의 결합확률을 점 단위 조건부확률의 곱으로 분해하는 자기회귀(autoregressive) 생성 모델이다. 이미 생성된 점들을 조건으로 다음 점의 z, y, x 좌표를 차례로 샘플링한다. 좌표를 200개 값으로 양자화한 범주형 분포로 다루므로 Chamfer Distance나 Earth Mover's Distance 같은 집합 간 거리 손실 없이 교차 엔트로피(cross-entropy)로 학습한다. 앞선 점들의 정보는 두 가지 자기 어텐션(self-attention) 모듈로 모은다. 이 모듈들은 평균 풀링 대신 학습된 가중치로 특징을 누적한다. 논문은 이 구조를 무조건 생성과 형상 완성, 범주·이미지 조건 생성, 비지도 특징 학습으로 평가한다.

## Chamfer·EMD 손실로는 드러나지 않는 점 사이의 상관

메시와 점군은 표준 격자 연산을 바로 적용하기 어려운 불규칙한 표현이다. 꼭짓점이나 점의 위치는 공간에 연속적으로 분포하고, 점의 순서를 바꿔도 같은 형상을 나타낸다. 이를 3D 격자로 이산화하는 볼륨 기반 접근은 메모리를 많이 쓰고 양자화 아티팩트를 남긴다. 그래서 고해상도 형상과 세밀한 표면을 만들기 어렵다. 논문은 대부분의 3D 센서가 내놓는 표현이라는 이유로 점군을 직접 생성하는 쪽을 택한다.

기존 학습 기반 점군 생성의 대부분은 Chamfer Distance(CD)와 Earth Mover's Distance(EMD)를 손실로 쓴다. 두 거리는 점 순서에 불변이라 점군에 바로 적용할 수 있다. 또 생성 집합과 정답 집합의 차이를 벌해 그럴듯한 형상을 학습시킨다. 저자들은 집합 간 거리라는 성질 때문에 이 방식으로는 생성 과정을 해석하기 어렵다고 지적한다. 기존 생성 방식이 집합 간 차이를 재는 데 집중하므로 한 점군 안의 점 사이 관계도 잘 이해되지 않았다고 본다.

출발점은 형상을 이루는 점들이 서로 상관되어 있다는 관찰이다. 인공물은 대개 대칭이다(테이블의 네 다리). 점들은 부품 단위로 함께 분포한다(비행기를 만들려면 일부 점은 날개를, 다른 점은 동체를 이뤄야 한다). 논문은 이 상관을 명시적으로 쓰기 위해 한 형상의 모든 점에 대한 결합분포를 모델링한다. 그럴듯한 형상에는 높은 결합확률이, 그럴듯하지 않은 형상에는 낮은 결합확률이 대응하도록 학습한다. 그러면 생성은 이 분포에서 샘플링하는 문제가 된다.

결합분포를 조건부 분포의 곱으로 바꾸는 자기회귀 네트워크는 이미지 모델과 오디오 모델에서 쓰였다. 이미지 쪽은 Pixel Recurrent Neural Networks, PixelCNN 디코더, [PixelCNN++](/posts/pixelcnn-improving-the-pixelcnn-with-discretized/)이고 오디오 쪽은 WaveNet이다. 각 조건부 분포는 신경망이 맡는다. 이 신경망은 앞서 생성된 값을 입력받아 현재 값의 분포를 출력한다. 논문은 점군의 불규칙성 때문에 이 틀을 점군에 옮기는 일이 자명하지 않다고 본다. 특히 멀리 떨어진 점에 담긴 정보를 모으기 어렵다는 점을 별도의 자기 어텐션 모듈을 두는 이유로 제시한다.

## 1,024개 점의 결합확률을 z→y→x 조건부 곱으로 쓰기

점 n개로 된 점군을 $\mathbf{S}=\{\mathbf{s}_1,\dots,\mathbf{s}_n\}$, i번째 점을 $\mathbf{s}_i=\{x_i,y_i,z_i\}$로 둔다. 목표는 각 점군에 확률 $p(\mathbf{S})$를 주는 것이다. 이를 점 단위 조건부확률의 곱으로 쓴다.

$$
p(\mathbf{S}) = \prod_{i=1}^{n} p(\mathbf{s}_i \mid \mathbf{s}_1, \dots, \mathbf{s}_{i-1}) = \prod_{i=1}^{n} p(\mathbf{s}_i \mid \mathbf{s}_{\le i-1}) \tag{1}
$$

$$
p(\mathbf{s}_i \mid \mathbf{s}_{\le i-1}) = p(z_i \mid \mathbf{s}_{\le i-1})\cdot p(y_i \mid \mathbf{s}_{\le i-1}, z_i)\cdot p(x_i \mid \mathbf{s}_{\le i-1}, z_i, y_i) \tag{2}
$$

식 (1)은 점 사이의 순서를 정하고, 식 (2)는 한 점 안의 좌표 순서를 정한다. i번째 점의 z를 먼저 정한다. 그 z를 조건으로 y를 정하고, z와 y를 조건으로 x를 정한다. 연쇄법칙은 어떤 순서에서도 성립하므로 두 식 자체에는 근사가 없다. 순서는 설계 선택이며, 네트워크가 학습해야 할 조건부 분포의 모양을 정한다.

논문은 학습 점들을 z 좌표로 정렬한다. 3D 프린팅처럼 형상이 주축을 따라 쌓이도록 유도하려는 설계다. 저자들은 이렇게 하면 의미 정보가 더 잘 포착되어 형상이 일관되기를 기대한다고 쓴다. 예로 나중에 생성될 자동차 뒷부분이 이미 생성된 앞부분과 맞아야 하는 경우를 든다. 그러나 샘플링 기반이므로 생성된 좌표가 이전 좌표보다 반드시 크지는 않다. 그래서 저자들은 앞선 점들을 처리하는 모듈이 점 순서에 불변이어야 한다고 명시한다.

각 좌표의 조건부 분포는 softmax 이산 분포로 둔다. 근거로는 Pixel Recurrent Neural Networks를 든다. 이 선행 연구는 softmax 이산 분포가 연속 분포보다 임의의 분포를 표현하는 데 유연하다고 보였다. 좌표를 [0, 1]로 스케일한 뒤 균일한 d개 값으로 양자화한다. 따라서 각 좌표는 d개 값 중 하나를 고르는 범주형 변수다. 네트워크 출력은 좌표 3개 × 점 n개 × 값 d개의 $3\times n\times d$ 확률 텐서다. 복셀 기반 방법은 $d^3$ 크기 볼륨을 다룬다. PointGrow는 이와 달리 희소한 점 표현 위에서 직접 동작한다. 논문은 형상 볼륨의 해상도를 고려하면 이 출력이 대개 $d^3$보다 훨씬 작다고 설명한다. 실험에서는 $n=1024$, $d=200$을 쓴다. 생성 성능과 양자화 아티팩트 사이의 절충이다. n과 d를 키우면 시각적으로 더 나은 결과를 얻지만 속도가 느려진다.

식 (1)과 (2)에 로그를 취하면 학습 목적함수를 다음과 같이 풀어쓸 수 있다.

$$
-\log p(\mathbf{S}) = -\sum_{i=1}^{n}\Big[\log p(z_i \mid \mathbf{s}_{\le i-1}) + \log p(y_i \mid \mathbf{s}_{\le i-1}, z_i) + \log p(x_i \mid \mathbf{s}_{\le i-1}, z_i, y_i)\Big]
$$

각 항은 d개 값에 대한 범주형 분포의 음의 로그확률이다. 따라서 각 항은 양자화된 정답 좌표를 타깃으로 한 교차 엔트로피가 된다. 점군 하나의 음의 로그우도는 좌표 3n개에 대한 교차 엔트로피의 합이다. 논문은 계산량이 큰 집합-집합 거리 손실 없이 교차 엔트로피만으로 형상을 학습할 수 있다고 쓴다. 좌표 분포를 범주형으로 모델링하기 때문에 가능한 일이다.

## 앞선 점들을 평균하는 CA와 가중치를 학습하는 SACA-A·SACA-B

i번째 점의 분포를 추정하려면 $\mathbf{s}_{\le i-1}$의 정보를 고정 크기 벡터로 모아야 한다. [PointNet](/posts/pointnet-deep-learning-on-point-sets-for-3d-clas/)과 Dynamic Graph CNN은 특징 차원마다 max pooling을 적용해 전역 특징을 얻는다. 이 전역 특징은 분할 문제의 문맥 정보로 쓰인다. PointGrow도 생성 과정의 각 시점마다 그때까지 생성된 점들의 문맥 특징을 만든다. 논문은 이를 문맥 인지(Context Awareness, CA) 연산이라 부른다. 결과 행렬의 각 행은 이전에 생성된 점들의 특징을 가져와 평균한 값이다. CA는 플러그인 모듈로 구현되며 실험에서는 평균 풀링을 쓴다.

CA는 풀링이라는 고정된 방식으로 특징을 누적하므로, 평균 풀링이면 모든 점이 같은 비중으로 섞인다. 논문은 이를 개선하려고 집계 가중치를 학습하는 두 연산을 제안한다. 이름은 Self-Attention Context Awareness(SACA)다. 점 특징 행렬 $\mathbf{F}$는 $n\times f$ 크기이고, i번째 행 $\mathbf{f}_i$가 i번째 점의 특징 벡터다. SACA-A는 i번째 자기 어텐션 가중치 벡터 $\mathbf{w}_i$와 문맥 특징 $\mathbf{c}_i$를 다음처럼 계산한다.

$$
\mathbf{w}_i = \mathrm{MLP}\Big(\underset{1\le j\le i}{\mathrm{Mean}}\{\mathbf{f}_j\} \oplus \mathbf{f}_i\Big) \tag{3}
$$

$$
\mathbf{c}_i = \sum_{m=1}^{i} \mathbf{f}_m \otimes \mathbf{w}_m = \sum_{m=1}^{i} \mathbf{f}_m \otimes \mathrm{MLP}\Big(\underset{1\le j\le m}{\mathrm{Mean}}\{\mathbf{f}_j\} \oplus \mathbf{f}_m\Big) \tag{4}
$$

$\mathrm{Mean}$은 평균 풀링, $\oplus$는 이어 붙이기, $\otimes$는 원소별 곱이다. MLP는 완전연결층의 연쇄다. 식 (3)의 MLP 입력은 길이 $2f$ 벡터다. i번째 점의 특징과, 첫 점부터 그 점까지의 평균(CA 출력)을 이어 붙인 것이다. 논문은 각 점 특징이 문맥 안에서 자신의 중요도를 판단하도록 두 벡터를 함께 넣는다고 설명한다. $\otimes$가 원소별 곱이므로 $\mathbf{w}_i$는 $\mathbf{f}_i$와 같은 길이 $f$의 벡터다. 그림 1의 SACA 다이어그램에서도 자기 어텐션 가중치는 $n\times f$ 행렬로 그려져 있다. 점마다 스칼라 하나가 곱해지는 것이 아니라, 채널마다 다른 가중치가 곱해진다. 식 (4)와 (5)에는 점 쌍 사이의 유사도 항이 없다. 가중치는 (문맥 평균, 자기 특징) 한 쌍에 MLP를 적용해 만들어진다.

식 (4)에서 $\mathbf{w}_m$은 $\mathbf{f}_1,\dots,\mathbf{f}_m$에만 의존한다. 빈 합을 영벡터로 두고 식 (4)를 전개하면 $\mathbf{c}_i=\mathbf{c}_{i-1}+\mathbf{f}_i\otimes\mathbf{w}_i$가 된다. 즉 점 m의 가중치는 그 점이 들어온 시점의 문맥으로 한 번 정해지고 이후 바뀌지 않는다. 논문은 SACA-A의 가중치가 점마다 고유하며, 새로 생성된 점 하나가 일으킨 문맥 변화를 담는다고 설명한다.

SACA-B는 가중치를 계산하는 문맥만 다르다.

$$
\mathbf{c}_i = \sum_{m=1}^{i} \mathbf{f}_m \otimes \mathbf{w}_m = \sum_{m=1}^{i} \mathbf{f}_m \otimes \mathrm{MLP}\Big(\underset{1\le j\le i}{\mathrm{Mean}}\{\mathbf{f}_j\} \oplus \mathbf{f}_m\Big) \tag{5}
$$

식 (4)와 (5)의 차이는 하나뿐이다. 평균의 범위가 $m$까지인지 $i$까지인지다. SACA-B에서는 i번째 CA 출력을 첫 i개 점 특징이 모두 공유한다. 논문 표현으로는 공통 문맥 아래에서 각 점 특징의 중요도를 인코딩한다. 식 (5)는 기호를 $\mathbf{w}_m$으로 쓰지만 평균의 범위가 $i$까지다. 따라서 같은 점 m의 가중치도 $i$가 바뀌면 다시 계산해야 한다. SACA-A처럼 누적합 하나로 $\mathbf{c}_i$를 갱신할 수 없다. 식을 그대로 계산하면 $i$마다 $m=1,\dots,i$ 전체에 MLP를 적용해야 한다.

두 식은 앞선 점의 순서에 대한 성질도 다르다. 입력 특징 $\mathbf{F}$를 고정하고 보면, 식 (5)의 $\mathbf{c}_i$는 $i$까지의 평균과 $m$에 대한 합으로만 이루어지므로 $\mathbf{f}_1,\dots,\mathbf{f}_i$의 순서를 바꿔도 값이 같다. 식 (4)에서는 각 항의 가중치가 접두사 평균 $\mathrm{Mean}_{1\le j\le m}$에 의존한다. 예컨대 $\mathbf{f}_1$과 $\mathbf{f}_2$를 맞바꾸면 첫 항이 $\mathbf{f}_2\otimes\mathrm{MLP}(\mathbf{f}_2\oplus\mathbf{f}_2)$로 바뀌어 합이 일반적으로 달라진다. 가중치가 점이 들어온 시점의 문맥에 묶인다는 이 성질은 SACA-A 가중치가 점 하나가 일으킨 문맥 변화를 담는다는 저자 설명과 들어맞는다. 논문은 처리 모듈이 점 순서에 불변이어야 한다고 쓰지만, 식 그대로 보면 이 불변성은 CA와 SACA-B의 $i$번째 출력이 첫 $i$개 입력 행에 대해 갖는 성질이다. 아래 그림 1의 상단 분기에서는 SACA 앞에 CA 연산이 하나 더 있고, 그 출력이 점 특징에 이어 붙는다. CA의 각 행은 그 행까지의 접두사 평균이므로, SACA-B를 쓰더라도 SACA에 들어오는 특징에는 이미 생성 순서가 반영된다.

마지막으로 문맥 특징을 한 행 아래로 민다. i번째 점 $\mathbf{s}_i$의 분포를 추정할 때는 $\mathbf{s}_{\le i-1}$만 쓸 수 있기 때문이다. 맨 앞에는 같은 크기의 영벡터를 붙여, 첫 점에는 사전 문맥이 없음을 나타낸다. 계산 순서를 의사코드로 풀면 다음과 같다. 학습 때는 $\mathbf{F}$ 전체가 주어지므로 아래의 $i$ 반복을 한꺼번에 계산할 수 있다.

```python
# F: n개 행을 가진 점 특징 행렬. F[i]는 (0부터 센) i번째 점의 특징 f_i, 길이 f
# mlp: 길이 2f 입력(⊕) -> 길이 f 출력(⊗로 f_m과 원소별 곱)
# concat, zeros_like는 벡터 연산을 나타내는 의사 함수

def causal_mean(F, i):
    return sum(F[j] for j in range(i + 1)) / (i + 1)     # Mean_{1<=j<=i} f_j (CA 출력)

def saca_a(F, mlp):
    C, acc = [], zeros_like(F[0])
    for i in range(len(F)):
        w_i = mlp(concat(causal_mean(F, i), F[i]))        # 식 (3)
        acc = acc + F[i] * w_i                             # 식 (4): c_i = c_{i-1} + f_i ⊗ w_i
        C.append(acc)
    return shift_down(C)

def saca_b(F, mlp):
    C = []
    for i in range(len(F)):
        mu = causal_mean(F, i)                             # i 시점의 공통 문맥
        C.append(sum(F[m] * mlp(concat(mu, F[m]))          # 식 (5): i마다 모든 m의 가중치를 다시 계산
                     for m in range(i + 1)))
    return shift_down(C)

def shift_down(C):
    # 점 i의 분포에는 c_{i-1}만 쓴다. 맨 앞 행은 '사전 문맥 없음'을 뜻하는 영벡터
    return [zeros_like(C[0])] + C[:-1]
```

> `shift_down`을 빠뜨리면 i번째 점의 분포가 $\mathbf{f}_i$ 자신을 포함한 $\mathbf{c}_i$를 보게 된다. 그림 1의 상단 분기는 세 좌표가 모두 담긴 n×3 점군을 입력으로 받으므로, 이 경우 $z_i$를 예측하는 입력에 점 i 자신의 좌표에서 나온 특징이 섞인다. 생성 시점에는 이 정보가 아직 없어 학습 조건과 생성 조건이 어긋난다. 또 SACA-B를 SACA-A처럼 누적합으로 구현하면 식 (5)가 아니라 식 (4)가 계산된다.
{: .prompt-warning }

![PointGrow 전체 구조와 CA·SACA 연산](/assets/img/posts/pointgrow-autoregressively-learned-point-cloud-g/figure2.png){: w="800" }
_그림 1. z, y, x 조건부 분포를 출력하는 세 분기 구조(위)와 CA·SACA-A·SACA-B 연산(아래)(원논문 Figure 2). ⊗는 원소별 곱, ⊕는 이어 붙이기다._

## 학습은 병렬, 생성은 3n번의 순차 샘플링

그림 1 위쪽은 세 조건부 분포를 출력하는 네트워크다. 상단 분기는 입력 점군(n×3)을 MLP로 n×128 특징으로 바꾸고, 여기에 CA 출력을 이어 붙여 n×256으로 만든다. 이를 다시 MLP로 n×128로 줄인 뒤 SACA 연산으로 문맥 특징을 얻고, MLP와 softmax로 n×d 크기의 z 분포 $p(z_i\mid\mathbf{s}_{\le i-1})$를 낸다. 중간 분기는 z 열만 남긴 n×1 입력을, 하단 분기는 z·y 열을 남긴 n×2 입력을 각각 MLP로 n×32 특징으로 바꾼다. 두 분기는 이 특징을 상단 분기의 문맥 특징과 이어 붙여 $p(y_i\mid\mathbf{s}_{\le i-1},z_i)$와 $p(x_i\mid\mathbf{s}_{\le i-1},z_i,y_i)$를 출력한다. 논문은 뒤의 두 분기에서 입력 점을 마스킹해 아직 생성되지 않은 정보를 보지 못하게 한다고 쓰며, 그림의 n×1, n×2 입력이 이 마스킹에 해당한다. 식 (2)에 비추어 보면 i번째 점에 대해 y 분기에는 $z_i$까지, x 분기에는 $z_i$와 $y_i$까지만 노출되어야 하고, 앞선 점들의 정보는 한 행 밀린 문맥 특징으로 들어온다.

학습과 생성의 계산 구조는 다르다. 학습 때는 모든 점이 주어져 있으므로 문맥 특징을 한 번에 계산할 수 있고, 좌표 분포도 병렬로 추정된다. 생성 때는 추정된 softmax 분포에서 좌표를 뽑고, 그 좌표를 다시 네트워크 입력으로 넣어야 한다. 점마다 세 좌표를 따로 뽑으므로 점군 하나를 만드는 데 3n번의 순차 샘플링이 필요하다.

```text
S ← 빈 점 목록                                  # 조건부 버전이면 모든 분포에 h를 함께 넣는다
for i = 1 .. n:
    z_i ~ softmax 분포 p(z_i | S)               # 상단 분기, d개 값 중 하나
    y_i ~ softmax 분포 p(y_i | S, z_i)          # 중간 분기, 입력 마스킹
    x_i ~ softmax 분포 p(x_i | S, z_i, y_i)     # 하단 분기, 입력 마스킹
    S ← S ∪ {(x_i, y_i, z_i)}
```

이 점 단위 과정을 거치면 각 시점의 조건부 분포를 그대로 들여다볼 수 있다. 논문의 Figure 1 캡션은 512번째 점의 x 분포를 대칭인 날개 모양 분포라고 쓴다. 본문은 비행기 생성 과정에서 네트워크가 X축 방향으로 대략 대칭인 분포를 내고, 이 분포가 날개를 묘사한다고 설명한다. 저자들은 부품마다 다른 조건부 분포가 나온다는 관찰을 생성 과정이 해석 가능하다는 근거로 든다. 논문이 softmax 이산 분포를 택한 근거가 임의의 분포 모양을 표현할 수 있다는 점이었으므로, 이런 대칭 분포는 그 유연성이 별도의 분포 가정 없이 드러난 사례로 읽을 수 있다. 다만 해석 가능성 주장은 정량 지표가 아니라 시각화에 기댄 정성적 관찰이다. 근거로 든 것은 아래 그림 2와 뒤의 그림 4다.

![PointGrow의 점 단위 생성 과정](/assets/img/posts/pointgrow-autoregressively-learned-point-cloud-g/figure1.png){: w="700" }
_그림 2. i−1개 점이 주어졌을 때 z, y, x의 조건부 분포를 차례로 추정하고 값을 뽑는 과정(원논문 Figure 1). 빨간 막대가 샘플된 값이고, 512번째 점의 x 분포는 날개 모양의 대칭 분포를 보인다._

## 원-핫 레이블과 이미지 임베딩을 층마다 더하는 조건부 PointGrow

조건 또는 임베딩 벡터 $\mathbf{h}$가 주어지면, 그 의미를 만족하는 형상을 생성해야 한다. 이를 위해 식 (1)과 (2)의 모든 조건부 분포에 $\mathbf{h}$를 추가한다.

$$
p(\mathbf{S}) = \prod_{i=1}^{n} p(\mathbf{s}_i \mid \mathbf{s}_1, \dots, \mathbf{s}_{i-1}, \mathbf{h}) = \prod_{i=1}^{n} p(\mathbf{s}_i \mid \mathbf{s}_{\le i-1}, \mathbf{h}) \tag{6}
$$

$$
p(\mathbf{s}_i \mid \mathbf{s}_{\le i-1}, \mathbf{h}) = p(z_i \mid \mathbf{s}_{\le i-1}, \mathbf{h}) \cdot p(y_i \mid \mathbf{s}_{\le i-1}, z_i, \mathbf{h}) \cdot p(x_i \mid \mathbf{s}_{\le i-1}, z_i, y_i, \mathbf{h}) \tag{7}
$$

구현에서는 인접한 완전연결층 사이의 연산을 바꾼다. 원래 연산은 $\mathbf{x}^{i+1}=f(\mathbf{W}\mathbf{x}^{i})$이고, 바뀐 연산은 $\mathbf{x}^{i+1}=f(\mathbf{W}\mathbf{x}^{i}+\mathbf{H}\mathbf{h})$이다. 여기서 위첨자 $i$는 점 번호가 아니라 층 번호다. $\mathbf{x}^{i}$와 $\mathbf{x}^{i+1}$은 각각 i번째 층과 i+1번째 층의 특징 벡터다. $\mathbf{W}$는 가중치 행렬이다. $\mathbf{H}$는 $\mathbf{h}$를 $\mathbf{W}\mathbf{x}^{i}$와 같은 차원의 벡터로 바꾸는 행렬이고, $f(\cdot)$는 비선형 활성 함수다. 논문은 조건이 생성 과정에 바이어스와 잠재적 제약을 더한다고 설명한다.

조건으로는 두 종류를 쓴다. 첫째는 범주를 나타내는 원-핫 벡터로, 클래스별 바이어스를 더한다. $\mathbf{h}$가 k번째 범주를 가리키는 원-핫 벡터이면 $\mathbf{H}\mathbf{h}$는 $\mathbf{H}$의 k번째 열이다. 따라서 각 층에는 범주마다 하나씩 학습된 바이어스 벡터가 더해진다. 둘째는 2D 이미지의 고차원 임베딩 벡터로, 기하 제약을 부과한다. 이미지 조건 벡터는 이미지 인코더로 얻는다. 인코더는 나머지 구성요소와 함께 처음부터 학습한다.

범주 조건을 주면 여러 범주를 한 모델로 학습할 수 있다. 무조건 모델은 처음부터 샘플링할 때 목표 형상에 대한 정보가 없어서 범주마다 따로 학습했다. 범주 조건 모델에서는 실패 사례도 관찰된다. 생성 형상에 다른 범주의 기하 성질이 섞이는 경우다. 비행기가 날개 없이 자동차 같은 몸체를 만들거나, 램프와 자동차에 의자 다리 구조가 생긴다.

![범주 조건 생성 결과와 실패 사례](/assets/img/posts/pointgrow-autoregressively-learned-point-cloud-g/figure6.png){: w="700" }
_그림 3. 원-핫 범주 레이블로 조건을 준 생성 결과(원논문 Figure 6). 왼쪽 네 개는 airplane·car·lamp·chair 조건의 생성 예이고, 오른쪽 네 개는 다른 범주의 구조가 섞인 실패 사례다._

## 음의 로그우도가 더 낮은 CA-Max가 날개를 잃는 문제와 PointNet 기반 평가

실험의 기본 데이터는 [ShapeNet](/posts/shapenet-an-information-rich-3d-model-repository/) CAD 모델 중 7개 범주 17,687개로 이루어진 부분집합이다. 범주는 airplane, car, table, chair, bench, cabinet, lamp다. 각 메시에서 점 10,000개를 균일하게 뽑은 뒤 최원점 샘플링(farthest point sampling)으로 1,024개를 고른다. 범주마다 0.9/0.1 비율로 학습·테스트를 나눈다. ModelNet40과 PASCAL3D+는 추가 분석과 시연에 쓴다.

무조건 생성 결과에서는 비행기의 제트 엔진, 테이블·의자 다리 같은 세부 구조가 보인다. 그림 4 아래쪽은 쿼리 점(빨간 점)을 생성할 때의 어텐션 필드를 보여 준다. 어텐션 필드는 쿼리 점의 문맥 특징과 이전 점들의 SACA 이전 특징 사이의 유클리드 거리로 그린다. 학습된 가중치 $\mathbf{w}$를 직접 그린 그림은 아니다. 날개 점을 생성할 때 모델은 이미 생성된 날개 점들에서 구조 정보를 모은다. 테이블 다리 근처 점을 생성할 때는 앞서 생성된 다리 점들이 가장 크게 기여한다. 램프 갓을 생성할 때는 갓과 받침 영역이 모두 반영된다. 날개 점 중에는 공간적으로 멀지만 의미적으로 가까운 점도 포함된다. 논문은 이를 모듈이 공간적 상관뿐 아니라 의미적 상관도 포착한다는 근거로 든다.

![SACA-A·SACA-B 생성 형상과 어텐션 필드](/assets/img/posts/pointgrow-autoregressively-learned-point-cloud-g/figure3.jpg){: w="800" }
_그림 4. 두 열씩 묶인 형상 쌍의 왼쪽은 SACA-A, 오른쪽은 SACA-B의 생성 결과다(원논문 Figure 3). 아래 두 행은 쿼리 점(빨간 점)에 대한 특징 공간 거리 기반 어텐션 필드로, 노란색이 가깝고 파란색이 멀다._

이미지·오디오 자기회귀 모델은 흔히 음의 로그우도(negative log-likelihood, NLL)로 평가한다. 그러나 논문은 3D 형상에서는 이 값이 시각 품질과 어긋난다고 보고한다. 비교 대상은 두 기준선이다. CA-Mean은 SACA를 평균 풀링 CA로, CA-Max는 max pooling CA로 바꾼 모델이다. 측정 단위는 좌표당 비트(bits per coordinate)다. ShapeNet airplane 테스트셋에서 CA-Max는 3.14, CA-Mean은 3.68이고, car 테스트셋에서는 각각 3.64와 4.11로 두 범주 모두 CA-Max의 NLL이 더 낮다. 그런데도 CA-Max가 생성한 비행기는 날개를, 자동차는 뒷부분을 잃는다.

![CA-Max와 CA-Mean의 음의 로그우도와 대표 생성 결과](/assets/img/posts/pointgrow-autoregressively-learned-point-cloud-g/figure5.png){: w="700" }
_그림 5. ShapeNet airplane·car 테스트셋에서 CA-Max와 CA-Mean의 대표 결과(원논문 Figure 5). 괄호 안 수치가 좌표당 비트 단위의 음의 로그우도이며, 이 값이 더 낮은 CA-Max가 시각적으로 덜 그럴듯한 형상을 만든다._

그래서 논문은 분류 기반으로 품질을 잰다. 생성 형상이 실제 형상과 같은 의미적 특징을 가진다고 가정한다. 그렇다면 실제 형상으로 학습한 분류기가 생성 형상을 잘 맞혀야 하고, 그 반대도 성립해야 한다. 생성 형상은 범주마다 300개, 7개 범주 합계 2,100개를 만들고, 분류기로는 PointNet을 쓴다. SG는 ShapeNet 학습셋으로 학습하고 생성 형상으로 테스트한 정확도다. GS는 생성 형상으로 학습하고 ShapeNet 테스트셋으로 테스트한 정확도다. [GAN](/posts/generative-adversarial-nets/) 기반 비교 방법 두 개는 저자들이 직접 구현했다.

| Methods | SG | GS | # parameters |
|---|---|---|---|
| 3D-GAN | 82.7 | 83.4 | 22.53M |
| Latent-GAN | 81.6 | 82.7 | 15.78M |
| Baseline (CA-Max) | 71.9 | 83.4 | 0.23M |
| Baseline (CA-Mean) | 82.1 | 84.4 | 0.23M |
| Ours (SACA-A) | 90.3 | 91.8 | 0.29M |
| Ours (SACA-B) | 89.4 | 91.9 | 0.25M |

_표 1. PointNet 분류 정확도와 파라미터 수(원논문 Table 1)._

SG에서는 SACA-A가 90.3으로 가장 높고 SACA-B가 89.4로 뒤따른다. GAN 두 방법은 82.7과 81.6이다. GS에서는 SACA-B 91.9, SACA-A 91.8로 두 변형이 비슷하다. CA-Max는 GS가 83.4로 3D-GAN과 같지만 SG는 71.9로 표에서 가장 낮다. 실제 형상으로 학습한 분류기가 CA-Max의 생성 형상을 가장 못 맞혔다는 뜻이다. 이는 그림 5에서 본 날개·뒷부분 소실과 같은 방향의 결과로 읽을 수 있다. 파라미터 수는 두 기준선이 0.23M, SACA-A가 0.29M, SACA-B가 0.25M이고, GAN 두 방법은 15.78M과 22.53M이다.

자기 어텐션 모듈의 기여는 PointNet Distance(PND)로 따로 측정한다. PND는 생성 이미지 품질 지표인 Fréchet Inception Distance(FID)와 같은 가정과 공식을 따른다. 차이는 특징 추출기뿐이다. PND는 ModelNet40으로 사전학습한 PointNet의 128차원 전역 특징을 쓴다. 비교 구성은 세 가지다. 두 번째 CA 모듈을 뺀 구성(No CA), CA-Mean 기준선, SACA-A다. 구성마다 범주당 200개를 생성해 범주별로 계산한다.

| | airplane | car | table | chair | bench | cabinet | lamp | Avg. |
|---|---|---|---|---|---|---|---|---|
| No CA | 54.08 | 58.30 | 219.54 | 181.18 | 104.38 | 318.89 | 165.52 | 157.41 |
| CA-Mean | 7.05 | 4.33 | 12.83 | 27.47 | 6.09 | 20.67 | 88.14 | 23.79 |
| SACA-A | 1.92 | 0.53 | 2.40 | 4.61 | 1.24 | 3.67 | 8.34 | 3.24 |

_표 2. 범주별 PND(원논문 Table 2). 낮을수록 좋다._

평균 PND는 No CA 157.41, CA-Mean 23.79, SACA-A 3.24 순으로 낮아지고, 7개 범주 모두에서 같은 순서다. 두 번째 CA 모듈을 빼면 품질이 가장 크게 나빠지고, 평균 풀링을 학습된 가중치로 바꾸면 다시 개선된다. 범주별로는 lamp가 CA-Mean(88.14)과 SACA-A(8.34) 모두에서 가장 높은 PND를 보인다. No CA에서 가장 높은 범주는 cabinet(318.89)이다. 이 ablation에는 SACA-B와 CA-Max가 빠져 있다. 따라서 두 SACA 변형의 생성 품질을 정량으로 비교할 수 있는 지표는 표 1의 분류 정확도뿐이다. 표 1의 분류 정확도와 표 2의 PND는 모두 PointNet이 뽑은 표현에 기댄다. 그래서 두 지표의 우열은 PointNet이 포착하는 형상 특징을 기준으로 한 품질로 읽을 수 있다.

## ModelNet40 분류로 본 SACA 앞단 특징

학습된 표현의 품질은 비지도 특징 학습 실험으로 확인한다. SACA 연산 직전 각 층의 특징에 min·max·mean 풀링을 적용한다. 이는 PointNet이 설명한 대칭 함수들이다. 세 풀링 결과를 모두 이어 붙인 벡터가 형상 특징이 된다. 3D-GAN을 따라 ShapeNet 7개 범주로 모델을 사전학습한다. 이 모델로 ModelNet40 학습·테스트 형상의 특징을 뽑는다. 분류기는 두 가지다. 선형 SVM은 3D-GAN의 설정을, 단일층 분류기(SL)는 MTN의 설정을 따른다. 논문은 이 표에 가장 좋은 결과를 보고했다고 밝힌다.

| Methods | SVM | SL |
|---|---|---|
| SPH | 68.2 | - |
| LFD | 75.2 | - |
| T-L Network | 74.4 | - |
| VConv-DAE | 75.5 | - |
| 3D-GAN | 83.3 | - |
| Latent-GAN-EMD | 84.0 | - |
| Latent-GAN-CD | 84.5 | - |
| MTN | - | 86.4 |
| Ours (SACA-A) | 85.8 | 86.3 |
| Ours (SACA-B) | 84.4 | 85.3 |

_표 3. ModelNet40에서 비지도 방법들의 분류 정확도(원논문 Table 3)._

선형 SVM에서는 SACA-A가 85.8이다. 비교 방법 중 가장 높은 Latent-GAN-CD의 84.5보다 높다. 단일층 분류기에서는 SACA-A가 86.3으로 MTN의 86.4보다 약간 낮다. SACA-B는 두 분류기 모두에서 SACA-A보다 낮은 84.4와 85.3이다. 사전학습 데이터는 ShapeNet 7개 범주이고 평가는 ModelNet40에서 이루어졌다. 따라서 이 결과는 다른 데이터셋으로 표현을 옮겼을 때의 성능이다.

## 단일 이미지 조건 생성: 복셀 중심 정답에 대한 IoU와 양방향 점 거리

이미지 조건 모델은 합성 ShapeNet 데이터로 학습한다. 조건 이미지는 3D-R2N2가 제공한 형상당 24개 뷰 중 하나를 고른다. 저자들은 일반화를 보이기 위해 PASCAL3D+ 이미지의 전경 물체에도 모델을 적용한다. 이 이미지는 실제 환경에서 촬영되었으며, 결과는 정성적으로만 제시된다.

정량 평가에는 두 지표를 쓴다. 3D-R2N2 방식의 평균 Intersection-over-Union(mIoU)과, Lin et al. 방식의 점 단위 3D 유클리드 거리다. 정답 점은 3D-R2N2가 제공한 3D 볼륨의 복셀 중심이다. 점유 복셀이 500개를 넘는 형상만 쓰며, 그중 500개를 균일하게 뽑아 형상을 나타낸다. PointGrow 샘플링의 무작위성을 보정하기 위해 생성 점을 정렬한다. 각 점은 반경 2복셀 안에서 가장 가까운 복셀에 맞춰진다. 표면 간 거리를 계산할 때는 공정한 비교를 위해 내부 점을 정답 점에서 뺀다. 내부 점은 26개 이웃이 모두 비어 있지 않은 점이다. 아래 수치는 PointGrow 출력에 이 정렬을 적용한 평가 조건에서 나온 비교다.

| | airplane | bench | cabinet | car | chair | monitor | lamp | speaker | firearm | couch | table | cellphone | watercraft | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3D-R2N2 (1 view) | 0.513 | 0.421 | 0.716 | 0.798 | 0.466 | 0.468 | 0.381 | 0.662 | 0.544 | 0.628 | 0.513 | 0.661 | 0.513 | 0.560 |
| 3D-R2N2 (5 views) | 0.561 | 0.527 | 0.772 | 0.836 | 0.550 | 0.565 | 0.421 | 0.717 | 0.600 | 0.706 | 0.580 | 0.754 | 0.610 | 0.631 |
| PointSetGen | 0.601 | 0.550 | 0.771 | 0.831 | 0.544 | 0.552 | 0.462 | 0.737 | 0.604 | 0.708 | 0.606 | 0.749 | 0.611 | 0.640 |
| Ours | 0.742 | 0.629 | 0.675 | 0.839 | 0.537 | 0.567 | 0.560 | 0.569 | 0.674 | 0.676 | 0.590 | 0.729 | 0.737 | 0.656 |

_표 4. ShapeNet 13개 범주에 대한 범주별 IoU(원논문 Table 4). 높을수록 좋다._

평균 IoU는 PointGrow가 0.656이다. PointSetGen의 0.640과 5개 뷰를 쓰는 3D-R2N2의 0.631보다 높다. 범주별로는 13개 중 7개에서 가장 높다. airplane, bench, car, monitor, lamp, firearm, watercraft다. cabinet(0.675)과 speaker(0.569)는 세 비교 방법보다 모두 낮다. 각 범주의 최고값은 cabinet이 3D-R2N2 5개 뷰의 0.772, speaker가 PointSetGen의 0.737이다. 나머지 chair, couch, table, cellphone은 최고값에는 못 미치지만 1개 뷰 3D-R2N2보다는 높다. 예컨대 table은 0.590이다. 3D-R2N2 5개 뷰의 0.580보다 높고 PointSetGen의 0.606보다 낮다.

| Methods | pred→GT Avg. | GT→pred Avg. |
|---|---|---|
| 3D-R2N2 (1 view) | 3.345 | 4.102 |
| 3D-R2N2 (5 views) | 2.588 | 3.342 |
| PointSetGen (1 view) | 1.982 | 2.146 |
| Lin et al. (1 view) | 1.846 | 1.701 |
| MRTNet (1 view) | 1.559 | 1.529 |
| Ours (1 view) | 1.401 | 1.413 |

_표 5. 단일 이미지 형상 추론의 13개 범주 평균 오차(원논문 Table 5의 Avg. 열). 예측→정답(pred→GT), 정답→예측(GT→pred) 방향 오차 모두 100배 스케일이며, 오차이므로 낮을수록 가깝다._

두 방향 평균 오차 모두 PointGrow가 가장 낮다. pred→GT는 1.401로 [MRTNet](/posts/multiresolution-tree-networks-for-3d-point-cloud/)의 1.559보다, GT→pred는 1.413으로 MRTNet의 1.529보다 낮다. 범주별로는 우열이 갈린다. pred→GT에서는 bench, chair, monitor, lamp, firearm, table에서 MRTNet이 가장 낮다. 이 가운데 chair의 PointGrow 오차는 1.775로, MRTNet(1.650)에만 뒤진다. table은 1.974로 MRTNet(1.570), Lin et al.(1.689), PointSetGen(1.874)보다 높다. GT→pred에서 가장 낮은 방법은 범주에 따라 다르다. cabinet, monitor, speaker는 Lin et al.이고, bench, chair, firearm, table은 MRTNet이다. 두 표를 함께 보면 airplane, car, watercraft는 IoU와 두 방향 거리 모두에서 PointGrow가 가장 좋다. 반대로 chair와 table은 IoU와 pred→GT 거리 모두에서 선두 방법에 못 미친다. 그래도 두 범주 모두 두 지표에서 1개 뷰 3D-R2N2보다는 낫다.

조건 임베딩 공간은 생성을 조작하는 수단으로도 쓰인다. 이미지 쌍의 조건 벡터를 선형 보간하면 중간 형상이 생성된다. 그림 6 아래쪽은 양 끝 이미지의 조건 벡터를 끝점으로 한 자동차와 비행기 보간 예다. 조건 벡터에 산술 연산을 적용하면 여러 형상의 특징을 조합한 형상도 만들 수 있다. 그림 6 오른쪽 위 예시는 세 의자 이미지의 조건 벡터를 0.2, 0.6, 0.2의 가중치로 더한 벡터를 조건으로 쓴다.

![이미지 조건 생성, 조건 산술, 조건 보간 결과](/assets/img/posts/pointgrow-autoregressively-learned-point-cloud-g/figure7.jpg){: w="800" }
_그림 6. 왼쪽 위는 합성 렌더링 이미지(앞 3열)와 실제 사진(뒤 2열)을 조건으로 한 자동차·비행기 생성 결과로, 원논문은 각각 ShapeNet 테스트 이미지와 PASCAL3D+ 이미지라고 밝힌다. 오른쪽 위는 의자 이미지 조건 산술, 아래는 양 끝 이미지의 조건 벡터를 끝점으로 한 자동차·비행기 보간이다(원논문 Figure 7)._

## 주축 방향 순차 생성이 남긴 제약: 형상 완성과 큰 점군

논문은 형상 완성(shape completion)으로 생성의 다양성을 보인다. 학습에 쓰지 않은 ShapeNet 테스트셋 형상에서 점 일부를 시작점으로 주면, 모델이 이어지는 점을 여러 방식으로 샘플링한다. 원논문 Figure 4는 비행기·자동차·램프의 앞부분(빨간 점)에서 이어 생성한 여섯 개 샘플(초록 점)을 정답 점군과 나란히 보여 준다. 저자들은 생성된 형상이 원래 정답과 다르지만 여전히 그럴듯하다고 평가한다. 이는 주어진 k개 점을 자기회귀 분해의 앞쪽 조건 $\mathbf{s}_{\le k}$로 고정하고 그 뒤부터 샘플링하는 구조로 볼 수 있다.

제약도 같은 구조에서 나온다. 저자들은 입력 점이 주축을 따른 형상의 앞부분으로 주어질 때만 완성이 동작한다고 밝힌다. 결론에서도 모델이 학습 때 정해진 주축 방향으로만 점군을 생성한다는 점을 한계로 든다. 처음부터 샘플링할 때는 이 제약이 생성 성능을 해치지 않는다. 하지만 형상 완성 같은 응용을 제한한다. 이는 학습 점을 z로 정렬한 설계가 생성 순서까지 고정한 결과로 읽을 수 있다. 저자들은 임의 방향에서 주어진 부분 점군의 완성을 향후 과제로 둔다.

두 번째 한계는 확장성이다. 저자들은 자기회귀 모델에 내재한 반복적 성질 때문에 큰 점군을 생성할 때 규모를 키우기 어렵다고 쓴다. 앞에서 본 3n번의 순차 샘플링이 이 비용에 해당하며, 점 수 n을 키우면 순차 단계도 그만큼 늘어난다. 표 1의 작은 파라미터 수는 모델 크기에 관한 수치이므로 순차 생성 시간과는 별개의 축이다. 저자들은 오디오 자기회귀 생성을 가속한 두 연구, Parallel WaveNet과 Fast generation for convolutional autoregressive models를 들어 비슷한 기법을 점군에도 적용할 수 있다고 본다. 예로는 점군을 순차가 아니라 계층적으로 생성하는 방식을 든다. 다만 이 방식은 결론에서 가능성으로 제시한 수준이다.
