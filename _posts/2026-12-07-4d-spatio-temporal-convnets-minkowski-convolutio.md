---
title: "4D Spatio-Temporal ConvNets: Minkowski Convolutional Neural Networks"
seo_title: "MinkowskiNet 논문 리뷰: 희소 합성곱으로 4D 시공간 처리하기"
date: 2026-12-07 10:00:00 +0900
permalink: /posts/4d-spatio-temporal-convnets-minkowski-convolutio/
categories:
  - AI
  - Paper Review
tags: [paper-review, sparse-convolution, point-cloud, semantic-segmentation, spatio-temporal]
description: "입력·출력 좌표와 커널 모양을 분리한 일반화 희소 합성곱과 Minkowski Engine으로 3D 비디오를 4D 합성곱 신경망에서 처리하는 논문을 정리한다. 하이브리드 커널, 7D TS-CRF, ScanNet·S3DIS·Synthia 4D 결과를 실험 조건과 함께 본다."
related: [deep-residual-learning, point-cloud-based-scene-segmentation-a-survey, learning-for-3d-point-clouds-a-survey, point-transformer-v3-simpler-faster-stronger]
paper:
  authors: "Christopher Choy, JunYoung Gwak, Silvio Savarese"
  venue: "CVPR 2019"
  presentation: "Poster"
  institutions: ["Stanford University"]
  notable_authors: ["Silvio Savarese"]
  code: "https://github.com/StanfordVL/MinkowskiEngine"
---

깊이 카메라 영상이나 LIDAR 스캔의 연속처럼 3D 스캔이 시간 순서로 이어진 데이터는 많은 경우 2D 합성곱망이나 3D 인식 알고리즘으로 프레임마다 따로 처리된다. 이 논문은 점이 있는 좌표만 저장하는 희소 텐서(sparse tensor) 위에 일반화 희소 합성곱(generalized sparse convolution)을 정의한다. 이 합성곱은 입력 좌표, 출력 좌표, 커널 모양을 각각 따로 정할 수 있다. 저자들은 이를 구현한 자동 미분 라이브러리 Minkowski Engine으로 시간을 네 번째 축으로 다루는 4D 합성곱 신경망을 만든다. 4D로 넓힐 때 커지는 커널 비용은 공간과 시간에 서로 다른 모양을 쓰는 하이브리드 커널(hybrid kernel)로 줄이고, 시공간 예측의 일관성은 공간·시간·색상으로 이루어진 7D 공간의 조건부 랜덤 필드(conditional random field, CRF)로 다룬다.

## 3D 비디오를 프레임마다 처리하던 방식과 기존 3D 표현의 비용

3D 비디오는 깊이 카메라 영상, LIDAR 스캔의 연속, 같은 대상이나 신체 부위를 여러 번 찍은 MRI처럼 3D 스캔이 시간 순서로 이어진 데이터다. 저자들은 이 데이터를 고수준 인식에 쓰기 어려운 이유를 세 가지로 든다. 첫째, 3D 데이터는 이질적인 표현과 처리 방식을 요구해 큰 시스템에 통합하기 어렵다. 둘째, 3D 합성곱 신경망의 성능은 2D 합성곱 신경망보다 낮거나 비슷했다. 셋째, 대규모 3D 데이터를 빠르게 처리하는 오픈소스 라이브러리가 적었다.

논문은 신경망을 쓴 4D 인식 선행 연구가 없다는 이유로 3D 분할을 중심으로 관련 연구를 정리한다. 4D 데이터를 시간 축으로 자른 한 단면이 곧 3D 스캔이므로, 4D 인식은 3D 인식을 전제로 한다는 것이 저자들의 설명이다.

| 계열 | 방식 | 논문의 서술 |
|---|---|---|
| 밀집 3D 합성곱 [31, 5] | 정규 격자에서 빈 공간을 0 또는 부호 거리 함수(signed distance function)로 채운다 | 모든 주요 라이브러리가 지원하지만, 3D 스캔은 대부분 빈 공간이라 메모리 사용이 크고 계산이 느리다 |
| OctNet [25] | 옥트리 구조로 3D 공간을 표현하고 그 위에서 합성곱한다 | 밀집 격자의 메모리 문제를 줄이는 방향으로 소개된다 |
| 희소 3D 합성곱 [29, 9] | 퍼뮤토헤드럴 격자(permutohedral lattice) [29] 또는 직교 격자 [9]로 양자화한다 | 이 논문은 [8, 9]의 희소 합성곱을 일반화한다 |
| 의사 연속 합성곱 [12, 16] | 연속 공간에서 연속 커널로 합성곱을 정의한다 | 이웃 탐색에 해시 테이블 대신 KD-tree가 필요해 비싸고, 점 분포가 고르지 않으면 취약하다 |
| 표면 위 2D 합성곱 [21, 30] | 3D 스캔이 얇은 관측 표면으로 이루어진다는 점을 이용해 표면 위에서 2D 합성곱을 한다 | 3D 합성곱을 쓰지 않는 계열이다 |
| PointNet 계열 [23, 24] | 입력 좌표 집합을 다층 퍼셉트론의 특징으로 쓴다 | 처리할 수 있는 점 수가 제한된다. 넓은 공간은 슬라이딩 윈도로 잘라 처리하므로 수용 영역(receptive field)이 제한된다 |

PointNet의 한계에 대한 보완으로 [15]는 여러 PointNet 위에 순환망을 올렸고, [16]은 PointNet 하위 층에 3D 연속 합성곱 변형을 넣어 성능을 높였다. 시간 축을 다룬 연구로는 다음 세 가지가 소개된다. 4D 심장 영상 분석용 동적 변형 풍선 모델 [19], 심장 분할용 4D 마르코프 랜덤 필드 [17], 그리고 공간용 3D-UNet과 시간용 1D 오토인코더를 결합해 뇌 fMRI를 오토인코딩한 연구 [35]다. 저자들은 시간 정보를 순환 신경망이나 얕은 모델로 따로 결합하는 접근과 자신들의 방법을 구분한다. 이 논문의 네트워크는 처음부터 끝까지 같은 표현과 합성곱을 쓴다. 저자들은 4D 시공간 데이터를 포함한 고차원 공간용 합성곱 신경망은 이 논문이 처음이라고 주장한다.

여러 표현 중 희소 텐서를 고른 근거로 저자들은 다음을 든다.

- 고차원 공간에 대한 표현력과 일반화 가능성이 있다.
- 대부분의 신경망 라이브러리가 희소 텐서를 지원하므로 기존 라이브러리 안에서 동질적인 데이터 표현을 쓸 수 있다.
- 희소 합성곱은 표준 합성곱과 매우 비슷해서 잔차 연결이나 배치 정규화 같은 2D 구조를 거의 수정 없이 고차원으로 옮길 수 있다.
- 미리 정한 좌표에서만 출력을 계산하므로 공간 대부분이 빈 데이터에서 메모리와 계산을 아낀다.

네트워크 이름은 물리학의 시공간 연속체인 민코프스키 공간(Minkowski space)에서 따왔다.

## COO 좌표 행렬과 식 (3): 입력·출력 좌표와 커널 모양을 분리한 합성곱

음성·텍스트·이미지는 특징을 촘촘하게 추출하지만, 3D 스캔은 공간 대부분이 비어 있어 같은 방식이 비효율적이다. 논문은 비어 있지 않은 좌표와 그 특징만 저장한다. 이는 희소 행렬을 N차원으로 확장한 표현이며, 이웃 질의에 효율적이라는 이유로 COO 형식을 따른다. 4D 좌표를 가진 점 $N$개는 좌표 행렬 $C$와 특징 행렬 $F$로 쓴다.

$$
C = \begin{bmatrix} x_1 & y_1 & z_1 & t_1 & b_1 \\ & & \vdots & & \\ x_N & y_N & z_N & t_N & b_N \end{bmatrix}, \quad F = \begin{bmatrix} \mathbf{f}_1^T \\ \vdots \\ \mathbf{f}_N^T \end{bmatrix} \tag{1}
$$

$C$의 $i$번째 행은 점의 4D 좌표 $(x_i, y_i, z_i, t_i)$ 뒤에 배치 인덱스 $b_i$를 붙인 것이다. $F$의 $i$번째 행은 그 점의 특징 벡터 $\mathbf{f}_i$다. 마지막 축을 배치 인덱스로 예약하는 이유는 서로 다른 배치 샘플에서 같은 위치에 놓인 점을 구분하기 위해서다. 뒤의 CRF는 이 4D 좌표에 색상 3축을 더해 7D 희소 텐서를 만든다.

합성곱에 쓰는 기호는 다음과 같다.

| 기호 | 의미 |
|---|---|
| $D$ | 좌표 공간의 차원. 3D 공간이면 3, 시공간이면 4, CRF에서는 7 |
| $\mathbf{x}^{\text{in}}_{\mathbf{u}} \in \mathbb{R}^{N^{\text{in}}}$ | 좌표 $\mathbf{u}\in\mathbb{R}^D$에 놓인 $N^{\text{in}}$차원 입력 특징 벡터 |
| $\mathbf{W} \in \mathbb{R}^{K^D\times N^{\text{out}}\times N^{\text{in}}}$ | 커널 가중치. 오프셋 $\mathbf{i}$마다 $N^{\text{out}}\times N^{\text{in}}$ 행렬 $W_{\mathbf{i}}$ 하나 (초입방체 기준 표기) |
| $\mathcal{V}^D(K)$ | 원점을 중심으로 한 $D$차원 초입방체의 오프셋 목록. 예: $\mathcal{V}^1(3)=\{-1,0,1\}$ |
| $\mathcal{C}^{\text{in}}, \mathcal{C}^{\text{out}}$ | 미리 정한 입력·출력 희소 텐서 좌표 |
| $\mathcal{N}^D$ | 커널 모양을 정하는 오프셋 집합 |

밀집 합성곱은 모든 격자점 $\mathbf{u}\in\mathbb{Z}^D$에서 초입방체 오프셋 전체를 더한다.

$$
\mathbf{x}_{\mathbf{u}}^{\text{out}} = \sum_{\mathbf{i} \in \mathcal{V}^D(K)} W_{\mathbf{i}} \mathbf{x}_{\mathbf{u}+\mathbf{i}}^{\text{in}} \quad \text{for } \mathbf{u} \in \mathbb{Z}^D \tag{2}
$$

일반화 희소 합성곱은 이 식에서 출력 위치와 합의 범위를 바꾼다.

$$
\mathbf{x}_{\mathbf{u}}^{\text{out}} = \sum_{\mathbf{i} \in \mathcal{N}^D(\mathbf{u}, \mathcal{C}^{\text{in}})} W_{\mathbf{i}} \mathbf{x}_{\mathbf{u}+\mathbf{i}}^{\text{in}} \quad \text{for } \mathbf{u} \in \mathcal{C}^{\text{out}} \tag{3}
$$

여기서 합의 범위는 다음과 같다.

$$
\mathcal{N}^D(\mathbf{u}, \mathcal{C}^{\text{in}}) = \{\mathbf{i} \mid \mathbf{u}+\mathbf{i}\in\mathcal{C}^{\text{in}},\ \mathbf{i}\in\mathcal{N}^D\}
$$

즉 커널 오프셋 가운데, 중심 $\mathbf{u}$에서 이동한 위치가 실제 입력 좌표에 존재하는 것만 남긴 집합이다.

두 식의 관계는 빈 좌표의 특징을 0으로 두면 드러난다. 식 (3)에서 출발해 $\mathbf{v}\notin\mathcal{C}^{\text{in}}$인 모든 좌표에 $\mathbf{x}^{\text{in}}_{\mathbf{v}}=\mathbf{0}$을 두자. 그러면 $\mathcal{N}^D$ 가운데 입력이 없는 오프셋의 항은 0이 되므로 다음이 성립한다.

$$
\sum_{\mathbf{i}\in\mathcal{N}^D(\mathbf{u},\mathcal{C}^{\text{in}})} W_{\mathbf{i}}\mathbf{x}^{\text{in}}_{\mathbf{u}+\mathbf{i}} = \sum_{\mathbf{i}\in\mathcal{N}^D} W_{\mathbf{i}}\mathbf{x}^{\text{in}}_{\mathbf{u}+\mathbf{i}}
$$

따라서 식 (3)은 식 (2)의 오프셋 목록 $\mathcal{V}^D(K)$를 임의의 $\mathcal{N}^D$로 바꾸고, 그 결과를 $\mathcal{C}^{\text{out}}$의 좌표에서만 계산한 것과 같다. 설계 변수는 데이터가 놓인 $\mathcal{C}^{\text{in}}$, 출력을 계산할 $\mathcal{C}^{\text{out}}$, 커널 모양 $\mathcal{N}^D$ 세 가지로 나뉘며, 논문이 드는 특수한 경우는 모두 이 세 값으로 설명된다.

| 연산 | 세 값의 설정 |
|---|---|
| 희소 서브매니폴드 합성곱(sparse submanifold convolution) [9] | $\mathcal{C}^{\text{out}}=\mathcal{C}^{\text{in}}$, $\mathcal{N}^D=\mathcal{V}^D(K)$ |
| 식 (2)의 밀집 합성곱 | $\mathcal{C}^{\text{in}}=\mathcal{C}^{\text{out}}=\mathbb{Z}^D$, $\mathcal{N}^D=\mathcal{V}^D(K)$ |
| 스트라이드 합성곱 | $\mathcal{C}^{\text{out}}\neq\mathcal{C}^{\text{in}}$ |
| dilated 커널, 초입방체 커널, 뒤에 나오는 하이브리드 커널 | $\mathcal{N}^D$를 해당 모양으로 지정 |

희소 서브매니폴드 합성곱은 출력 좌표가 입력 좌표와 같으므로 층을 거쳐도 점유 좌표 집합이 늘지 않는다. 밀집 합성곱은 빈 격자점까지 포함해 모든 위치에 출력을 만든다.

정의에서 바로 따라 나오는 비용 구조도 있다. 가중치가 오프셋 하나당 $N^{\text{out}}\times N^{\text{in}}$ 행렬이므로, 한 층의 커널 파라미터 수는 오프셋 개수 $\lvert\mathcal{N}^D\rvert$에 $N^{\text{out}}N^{\text{in}}$을 곱한 값이다. 초입방체 커널이면 오프셋은 $K^D$개다. 4D로 넘어갈 때의 비용 문제가 여기서 생긴다.

> 논문은 $N$을 여러 뜻으로 쓴다. 식 (1)과 Algorithm 1의 $N$은 점 개수, $N^{\text{in}}$·$N^{\text{out}}$은 채널 수, $\mathcal{N}^D$·$\mathcal{N}^7$은 오프셋(이웃) 집합, Algorithm 4의 $N$은 출력별 입력 개수, Algorithm 5의 $N$은 반복 횟수다.
{: .prompt-info }

## Minkowski Engine의 해시 양자화, 커널 맵, 오프셋별 행렬곱

Minkowski Engine은 희소 텐서와 일반화 희소 합성곱을 위한 자동 미분 라이브러리다. C++/CUDA로 구현했고 PyTorch로 감쌌으며, 공개 저장소는 StanfordVL/MinkowskiEngine이다. 논문 본문은 이 가운데 엔지니어링 부담이 큰 GPU 순전파 함수를 중심으로 설명한다.

이 절에 쓰인 원리는 [해시 테이블과 블룸 필터, LSH](/posts/cs-hash-table/)에서 다룬다.

### Algorithm 1: 좌표를 복셀로 모으고 레이블 충돌을 지우는 양자화

입력은 다음 네 가지다.

- 점 좌표 $C_p\in\mathbb{R}^{N\times D}$
- 특징 $F_p\in\mathbb{R}^{N\times N_f}$
- 목표 레이블 $\mathbf{l}\in\mathbb{Z}^N_+$
- 양자화 간격 $v_l$

```text
C'_p ← floor(C_p / v_l)                                     # 정수 복셀 좌표
k ← hash(C'_p),  i ← sequence(N)
((i', l'), k')    ← SortByKey((i, l), key=k)                 # 같은 복셀 키끼리 인접하게 정렬
(i'', (k'', l'')) ← UniqueByKey(i', key=(k', l'))            # (복셀, 레이블) 쌍마다 하나만 남김
(l''', i''')      ← ReduceByKey((l'', i''), key=k'', fn=f)   # 복셀 키마다 하나로 축약
return C'_p[i''', :], F_p[i''', :], l'''
```

SortByKey, UniqueByKey, ReduceByKey는 모두 Thrust 라이브러리의 표준 함수다. 축약 함수 $f$는 두 원소 $(l_x,i_x)$, $(l_y,i_y)$를 받으면 항상 `(IGNORE_LABEL, i_x)`를 돌려준다. 앞 단계의 UniqueByKey가 (복셀, 레이블) 쌍의 중복을 이미 지웠다. 따라서 ReduceByKey에서 한 복셀 키에 원소가 둘 이상 남았다면, 그 복셀 안에 서로 다른 레이블이 섞여 있다는 뜻이다. 이런 복셀은 학습에서 무시된다. CPU 버전은 정렬과 축약을 직렬로 처리한다는 점만 다르다.

구현에서 확인할 점이 두 가지 있다.

- 반환하는 특징은 $F_p[\mathbf{i}''',:]$이다. 복셀마다 고른 대표 점 하나의 특징이며, 복셀 안 점들의 평균이 아니다.
- 레이블이 섞인 복셀은 손실에서 빠진다. 따라서 간격 $v_l$을 키울수록 경계 근처에서 학습 신호를 잃는 복셀이 늘 수 있다. 무시되는 복셀의 비율은 복셀 크기와 함께 확인할 값이다.

실험에서는 병렬 데이터 프로세스가 점 구름을 읽고 데이터 증강을 적용한 뒤, 이 양자화를 즉석에서(on the fly) 수행한다. 평가할 때는 복셀 단위 예측을 가장 가까운 복셀 중심의 예측으로 점 단위에 전파한다.

### 커널 맵과 Algorithm 2: 오프셋마다 모으고, 곱하고, 누적한다

일반적인 신경망에서 출력 좌표 $\mathcal{C}^{\text{out}}$는 세 가지 정보만으로 만든다. 합성곱(또는 풀링) 층의 스트라이드, 입력 좌표, 입력 텐서의 스트라이드(좌표 사이의 최소 거리)다. 구체적인 생성 알고리즘은 보충 자료로 넘겨져 있다. 임의의 출력 좌표를 동적으로 지정하는 것도 지원한다.

좌표가 정해지면, 어떤 입력이 어떤 출력에 기여하는지를 담은 커널 맵(kernel map) $\mathbf{M}=\{(I_{\mathbf{i}}, O_{\mathbf{i}})\}_{\mathbf{i}\in\mathcal{N}^D}$을 만든다. 오프셋 $\mathbf{i}$마다 입력 인덱스 목록 $I_{\mathbf{i}}$와 출력 인덱스 목록 $O_{\mathbf{i}}$를 쌍으로 둔다. Algorithm 2는 이 맵을 오프셋 단위로 순회한다. 출력 특징을 0으로 초기화한 다음, 오프셋마다 $I_{\mathbf{i}}$가 가리키는 입력 특징을 모아 $W_{\mathbf{i}}$를 곱하고((cu)BLAS 호출로 표시), 결과를 $O_{\mathbf{i}}$가 가리키는 출력 특징에 더한다.

아래 코드는 식 (3)의 정의와 Algorithm 2를 그대로 옮긴 것이다. 커널 맵 생성은 정의를 문자 그대로 계산한 참조용이며, 엔진의 실제 구현 방식은 아니다.

```python
# 식 (3)과 Algorithm 2를 옮긴 참조용 의사코드 (병렬화·최적화 없음, 배열은 NumPy식 행 인덱싱을 가정)
# coords_in[n], coords_out[m] : (u, b) 쌍. u는 D차원 정수 좌표 튜플, b는 배치 인덱스
# feats_in      : (num_in, N_in)   입력 특징 행렬
# W[i]          : (N_out, N_in)    오프셋 i의 가중치 행렬
# offsets       : 커널 모양 N^D 의 오프셋 목록 (D차원 튜플)

def shift(u, i):
    return tuple(a + d for a, d in zip(u, i))            # 좌표 성분별 덧셈

def build_kernel_map(coords_in, coords_out, offsets):
    index_of = {c: n for n, c in enumerate(coords_in)}   # 입력 좌표가 유일해야 성립
    kernel_map = {}
    for i in offsets:
        I_i, O_i = [], []
        for m, (u, b) in enumerate(coords_out):
            n = index_of.get((shift(u, i), b))            # 같은 배치 안에서 u + i ∈ C_in 일 때만 기여
            if n is not None:
                I_i.append(n)
                O_i.append(m)
        kernel_map[i] = (I_i, O_i)
    return kernel_map

def generalized_sparse_conv(feats_in, W, kernel_map, num_out, N_out):
    feats_out = zeros(num_out, N_out)                    # Alg. 2, 1행
    for i, (I_i, O_i) in kernel_map.items():             # Alg. 2, 2행
        tmp = feats_in[I_i] @ W[i].T                     # 3행: (len(I_i), N_out)
        feats_out[O_i] = feats_out[O_i] + tmp            # 4~5행: 해당 출력 행에 누적
    return feats_out
```

Algorithm 2의 3행은 입력 특징을 열로 쌓은 행렬에 $W_{\mathbf{i}}$를 왼쪽에서 곱하는 형태로 적혀 있다. 위 코드는 같은 계산을 행 단위로 쓴 것이다.

식 (3)에서 바로 따라 나오는 성질이 하나 있다. 오프셋 $\mathbf{i}$를 고정하면 출력 $\mathbf{u}$마다 입력 후보는 $\mathbf{u}+\mathbf{i}$ 하나뿐이다. 따라서 한 오프셋 안에서는 $O_{\mathbf{i}}$에 같은 출력이 두 번 나오지 않는다. 한 출력에 여러 입력이 합쳐지는 일은 서로 다른 오프셋 사이에서만 일어나며, Algorithm 2는 이를 바깥 루프의 누적으로 처리한다. 또 계산량은 오프셋마다 $I_{\mathbf{i}}$의 길이만큼의 행에 대한 행렬곱이므로, 실제로 존재하는 입력·출력 쌍의 수에 비례하고 빈 공간에는 비용이 들지 않는다.

구현할 때 조심할 지점은 다음과 같다.

- 좌표에서 인덱스를 찾는 조회는 입력 좌표가 유일할 때만 성립한다. 이 유일성은 Algorithm 1이 만든다.
- 식 (3)의 오프셋은 $D$차원 공간에서만 정의된다. 위 코드처럼 배치 인덱스는 그대로 두고 공간(·시간) 좌표에만 오프셋을 더해야, 배치 축을 따로 둔 목적대로 다른 샘플의 점이 섞이지 않는다.
- 전치 일반화 희소 합성곱(deconvolution)은 입력과 출력 좌표의 역할을 바꿔 같은 방식으로 계산한다.

### 출력마다 입력 개수가 다른 풀링: Algorithm 3·4

밀집 텐서와 달리 희소 텐서에서는 출력 좌표마다 걸리는 입력의 수가 다르다. 그래서 풀링 구현이 까다롭다.

최대 풀링(Algorithm 3)은 모든 오프셋의 $\{I_{\mathbf{i}}\}$, $\{O_{\mathbf{i}}\}$를 이어 붙인 벡터 $\mathbf{I}$, $\mathbf{O}$에서 출발한다.

1. $\mathbf{O}$를 키로 $\mathbf{I}$를 정렬하면, 같은 출력에 걸리는 입력이 연속 구간에 모인다.
2. 0부터 $n-1$까지의 정수열 $\mathbf{S}$를 만들고, 정렬된 $\mathbf{O}'$를 키로 최솟값 축약을 한다. 그러면 각 출력 구간의 시작 위치 $\mathbf{S}'$와 출력 인덱스 $\mathbf{O}''$를 얻는다.
3. 맞춤 CUDA 커널 MaxPoolKernel이 이 시작 위치를 따라 특징을 축약한다.

평균 풀링과 전역 풀링(Algorithm 4)은 커널 맵을 희소 행렬로 바꿔 계산한다.

$$
S_M = \text{coo2csr}(\text{row}=\mathbf{O}, \text{col}=\mathbf{I}, \text{val}=\mathbf{1}),\quad F' = S_M F,\quad N = S_M\mathbf{1},\quad \text{출력} = F'/N
$$

$S_M$의 행은 출력, 열은 입력에 대응한다. 따라서 $S_M F$는 출력마다 걸린 입력 특징의 합이고, $S_M\mathbf{1}$은 걸린 입력의 개수다. 마지막에 행별로 나누면 평균이 된다. 행렬곱과 행렬-벡터곱에는 cuSPARSE의 `cusparse_csrmm`, `cusparse_csrmv`를 쓴다.

같은 틀에서 세 가지 변형이 나온다.

- 전역 풀링: 배치 샘플마다 모든 입력 좌표를 원점 하나에 잇는 커널 맵을 만들어 같은 알고리즘을 적용한다.
- 합 풀링(sum pooling): $N$을 계산하지 않고 나누지도 않는다. 저자들은 나누지 않으면 출력에 영역의 밀도 정보가 남는다는 점을 들어 이를 별도 변형으로 제안한다.
- 전치 풀링(unpooling): 비슷한 방식으로 동작한다.

좌표가 필요 없는 함수는 $F$에 바로 적용한다. ReLU 같은 비선형 함수가 여기에 속한다. $F$의 각 행이 한 점의 특징이므로 배치 정규화도 1D 배치 정규화를 그대로 쓴다. 이때 $F$에는 비어 있지 않은 좌표의 행만 있으므로, 정규화 통계도 점유된 점에서만 계산된다.

## 625개 가중치의 4D 초입방체 대신 공간 정육면체·시간 십자 하이브리드 커널

4D 합성곱 신경망은 시간 축을 공간 축이 하나 더 있는 것처럼 다룬다. 저자들은 이렇게 차원을 올릴 때 두 가지 문제가 생긴다고 본다.

- 계산 비용과 파라미터 수가 차원에 따라 지수적으로 늘어나는데, 실험상 그 증가가 성능 향상으로 반드시 이어지지는 않는다.
- 교차 엔트로피 손실만으로는 네트워크가 공간과 시간에 걸쳐 일관된 예측을 낼 유인이 없다.

첫째 문제는 커널 모양으로, 둘째 문제는 다음 절의 CRF로 다룬다.

크기 5의 커널은 2D에서 $5^2=25$개, 3D에서 $5^3=125$개, 4D에서 625개의 가중치가 필요하다. 앞 절의 정의대로 각 가중치는 $N^{\text{out}}\times N^{\text{in}}$ 행렬이므로, 실제 파라미터 수는 여기에 채널 수의 곱을 곱한 값이다. 논문은 3D 데이터의 표면적이 시간에는 선형으로, 공간 해상도에는 제곱으로 늘어난다고 지적한다. 반면 4D 초입방체(tesseract) 커널의 지수적 파라미터 증가는 과매개변수화와 과적합, 높은 계산 비용과 메모리 사용으로 이어질 가능성이 크다고 쓴다.

![1D 선분부터 4D 테서랙트까지 초입방체의 2D 투영](/assets/img/posts/4d-spatio-temporal-convnets-minkowski-convolutio/figure2.png){: w="700" }
_그림 1. 1D 선분, 2D 정사각형, 3D 정육면체, 4D 테서랙트의 2D 투영(논문 Figure 2). 초입방체 커널의 오프셋 수는 차원 $D$에 대해 $K^D$로 늘어난다._

해결책은 식 (3)의 $\mathcal{N}^D$를 임의로 정할 수 있다는 점을 이용한다. 논문은 십자형(cross) 커널과 정육면체(cubic) 커널을 정의하고 둘을 결합한다. 공간 차원에는 기하 구조를 정확히 포착하도록 정육면체 커널을 쓰고, 시간 차원에는 같은 공간 위치를 시간에 걸쳐 잇는 십자형 커널을 쓴다. 이것이 초입방체도 퍼뮤토헤드럴도 아닌 하이브리드 커널이다.

뒤의 구조 그림(그림 2·3)에 쓰인 `3×3×3+3` 표기에서 `×`는 초입방체 커널, `+`는 초십자(hypercross) 커널을 뜻한다. 따라서 이 표기는 공간 3×3×3 정육면체와 시간 방향 십자를 묶은 커널로 읽힌다. 저자들은 하이브리드 커널이 테서랙트 커널보다 성능이 높고 훨씬 빠르다고 주장하며, 정확도 쪽 근거는 뒤의 Synthia 4D 결과에 있다. 3D 네트워크 대비 4D 네트워크에 추가되는 파라미터는 6.4% 미만이다.

시간 십자 커널이 "같은 공간 위치"를 잇는다는 설계는, 여러 프레임이 공통 좌표계에 놓여 있어야 같은 물리적 점을 잇는다는 의미를 갖는다. 논문은 CRF 노드에 대해 이 정렬을 명시한다. 카메라 외부 파라미터(extrinsics)로 공간 좌표를 월드 좌표계로 바꿔, 관측자가 움직여도 정적인 점이 같은 좌표에 머물게 한다. 4D 네트워크 입력을 만들 때도 같은 정렬이 되어 있는지는 구현할 때 먼저 확인할 조건이다.

일반화 희소 합성곱으로 스트라이드와 커널 모양을 모두 정할 수 있으므로, 네트워크 전체를 같은 연산으로 구성할 수 있다. 저자들은 [ResNet](/posts/deep-residual-learning/) [11]을 거의 그대로 따른 고차원 네트워크를 여러 크기로 만든다. 첫 층은 7×7 2D 합성곱 대신 5×5×5×1 일반화 희소 합성곱을 쓰고, 나머지 층 구성은 원래 설계를 따른다. 표기대로라면 첫 층 커널은 시간 축 크기가 1이므로 한 시간 단계 안에서만 이웃을 모은다.

![ResNet18과 MinkowskiNet18의 층 구성 비교](/assets/img/posts/4d-spatio-temporal-convnets-minkowski-convolutio/figure4.png){: w="500" }
_그림 2. ResNet18(왼쪽)과 MinkowskiNet18(오른쪽)의 구조(논문 Figure 4). 첫 층이 7×7에서 5×5×5×1로 바뀌고, 이후 층은 3×3 합성곱 자리에 3×3×3+3 커널이 같은 채널 수(64·128·256·512)로 들어간다._

분할 실험에는 이 구조의 U자형 변형을 쓴다. 스트라이드 희소 합성곱과 스트라이드 희소 전치 합성곱을 여러 단 쌓고, 스트라이드 크기가 같은 층끼리 스킵 연결로 잇는다.

![MinkowskiUNet32의 인코더-디코더 구조](/assets/img/posts/4d-spatio-temporal-convnets-minkowski-convolutio/figure5.png){: w="800" }
_그림 3. 분할 실험에 쓰는 U자형 구조인 MinkowskiUNet32(논문 Figure 5). 2×2×2×1 스트라이드 합성곱(/2)으로 내려가고 전치 합성곱(×2)으로 올라오며, 마지막 1×1×1×1 합성곱이 클래스 점수를 낸다._

## 7D 공간·시간·색상 CRF의 평균장 갱신을 희소 합성곱으로 쓰기

MinkowskiNet이 시간 단계마다 내는 예측은 시간 축을 따라 일관된다는 보장이 없다. 저자들은 일관성을 명시적으로 부과하려고 삼중 정상 CRF(Trilateral Stationary-CRF, TS-CRF)를 정의한다. 삼중 공간(trilateral space)은 3D 공간, 1D 시간, 3D 색 공간으로 이루어진 7D 공간이며, 이미지 처리의 쌍방(bilateral) 공간을 확장한 것이다. 색 축을 넣으면 경계처럼 공간적으로는 붙어 있지만 색이 다른 두 점이 색 공간에서 멀리 떨어진다. 가우시안 에지 포텐셜과 조밀한 연결을 쓰는 기존 CRF [14, 36]와 달리, 이 CRF는 호환성 함수(compatibility function)의 형태를 정상성 외에는 제약하지 않는다.

7D 공간의 CRF 노드를 $x_i$라 하자. 단항 포텐셜 $\phi_u(x_i)$와, 이웃 $\mathcal{N}^7(x_i)$에 대한 쌍 포텐셜 $\phi_p(x_i,x_j)$로 분포를 다음과 같이 정의한다.

$$
P(X) = \frac{1}{Z}\exp\sum_i\Big(\phi_u(x_i) + \sum_{j\in\mathcal{N}^7(x_i)}\phi_p(x_i,x_j)\Big)
$$

$Z$는 분할 함수(partition function), $X$는 모든 노드의 집합이다. 쌍 포텐셜에는 정상성(stationarity) 조건 $\phi_p(\mathbf{u},\mathbf{v}) = \phi_p(\mathbf{u}+\tau_{\mathbf{u}}, \mathbf{v}+\tau_{\mathbf{v}})$, $\tau_{\mathbf{u}},\tau_{\mathbf{v}}\in\mathbb{R}^D$가 붙는다.

단항 포텐셜은 4D 네트워크의 로짓으로 채워지는 노드별 점수이고, 쌍 포텐셜은 7D 이웃 사이의 레이블 조합에 점수를 매긴다. 쌍 포텐셜을 빼면 $P(X)$는 노드별 인자의 곱으로 분해된다. 그러면 각 노드는 $\phi_u$만으로 독립적으로 결정되고, CRF는 4D 네트워크의 예측을 그대로 돌려준다.

$\arg\max_X P(X)$는 직접 풀 수 없다(intractable). 그래서 근사 분포 $Q(X)$와 $P(X)$ 사이의 발산을 최소화하는 변분 추론을 쓴다. 근사는 평균장(mean-field) $Q=\prod_i Q_i(x_i)$이며, 논문은 닫힌 해가 존재한다는 점을 이유로 든다. [13]의 Theorem 11.9에 따르면, $Q$가 국소 최대일 필요충분조건은 다음과 같다.

$$
Q_i(x_i) = \frac{1}{Z_i}\exp\ \mathbb{E}_{X_{-i}\sim Q_{-i}}\Big[\phi_u(x_i) + \sum_{j\in\mathcal{N}^7(x_i)}\phi_p(x_i,x_j)\Big]
$$

$X_{-i}$, $Q_{-i}$는 $i$번째를 뺀 나머지 노드와 그 분포다. 최종 고정점 방정식은 식 (4)이며, 유도는 보충 자료에 있다고 적혀 있다.

$$
Q_i^+(x_i) = \frac{1}{Z_i}\exp\Big\{\phi_u(x_i) + \sum_{j\in\mathcal{N}^7(x_i)}\sum_{x_j}\phi_p(x_i,x_j)Q_j(x_j)\Big\} \tag{4}
$$

위 정리의 식에서 기댓값을 전개하면 식 (4)에 닿는다.

- $\phi_u(x_i)$는 다른 노드에 의존하지 않으므로 기댓값을 취해도 그대로 남는다.
- $\phi_p(x_i,x_j)$는 $x_i$ 외에 $x_j$ 하나에만 의존한다. 평균장 분해에서 $x_j$의 주변 분포는 $Q_j$이므로, 그 기댓값은 $\sum_{x_j}\phi_p(x_i,x_j)Q_j(x_j)$다.

기댓값의 선형성으로 두 결과를 더하면 지수 안의 항이 식 (4)와 같아진다. 뒤의 Algorithm 5에서 $\phi_u$가 로짓으로 쓰이므로 $\sum_{x_j}$는 노드 $j$가 가질 수 있는 클래스 레이블에 대한 합이다. 좌변의 $Q_i^+$는 우변의 현재 $Q_j$로 계산한 갱신값이며, 이 대입을 반복하는 것이 고정점 반복이다.

식 (4)의 이웃 가중합을 식 (3)과 대응시켜 보자. 각 노드의 특징은 레이블별 확률 벡터 $Q_j$이고, 이웃은 7D 오프셋 집합 $\mathcal{N}^7$로 정해진다. 논문은 $\phi_p$가 정상적이고 이웃을 $\mathcal{N}^7$로 정의할 수 있으므로, 이 가중합이 7D 일반화 희소 합성곱과 같다고 쓴다. 식 (3)에서 가중치 $W_{\mathbf{i}}$는 절대 위치 $\mathbf{u}$가 아니라 오프셋 $\mathbf{i}$에만 붙고, 합성곱 결과가 로짓 $\phi_u$에 더해지므로 입출력 채널은 모두 클래스 수다. 이 대응은 $\phi_p$를 오프셋마다 하나씩 있는 (클래스 수)×(클래스 수) 행렬로 표현한 것으로 읽을 수 있고, 이 행렬들이 학습되는 커널이다. 가우시안 같은 고정 형태를 가정하지 않는다는 앞의 설명과도 맞는다. Algorithm 5는 이 과정을 정리한 것이다.

```text
입력: 모든 노드의 로짓 φ_u, 좌표 C, 색 F, 시간 T
C_crf = [C, F, T]                                              # 7D 좌표
Q^0 = exp(φ_u)
for n = 1, ..., N:                                             # N: 평균장 반복 횟수
    Q̃^n = SparseConvolution((C_crf, Q^{n-1}), kernel = φ_p)   # 식 (4)의 이웃 가중합
    Q^n  = Softmax(φ_u + Q̃^n)                                  # 식 (4)의 exp와 1/Z_i
return Q^N
```

$\phi_u$는 4D Minkowski 네트워크의 로짓 예측이고, $\phi_p$는 7D Minkowski 네트워크의 커널이다. 4D와 7D 네트워크를 하나씩 두고, 식 (5)의 기울기로 끝단 간(end-to-end) 학습한다.

$$
\frac{\partial L}{\partial \phi_p} = \sum_n^N \frac{\partial L}{\partial Q^{n+}}\frac{\partial Q^{n+}}{\partial \phi_p},\qquad \frac{\partial L}{\partial \phi_u} = \sum_n^N \frac{\partial L}{\partial Q^{n+}}\frac{\partial Q^{n+}}{\partial \phi_u} \tag{5}
$$

같은 $\phi_p$와 $\phi_u$가 $N$번의 반복 모두에 쓰이므로, 손실의 기울기는 반복 단계마다 들어오는 기여의 합이 된다. 논문 도입부는 이 반복을 미분 가능한 순환 층(recurrent layers)으로 바꾼다고 표현하며, 고정점 갱신을 바꾸는 방식은 [36]과 유사하다고 밝힌다. TS-CRF가 추가하는 파라미터 비율은 6e-3%로 제시된다.

7D 텐서도 희소 텐서이므로, 두 값이 CRF의 이웃 범위와 계산량을 정한다. 하나는 색·시간 축 좌표를 정수 격자로 양자화하는 간격이고, 다른 하나는 반복 횟수 $N$이다. 둘 다 구현할 때 따로 정해야 하는 설정이다.

## 2D 영상 없이 3D 합성곱만으로 측정한 ScanNet·S3DIS 분할 결과

학습 설정은 다음과 같다.

- 최적화: 모멘텀 SGD, Poly 스케줄러, 시작 학습률 1e-1
- 데이터 증강: 무작위 스케일, 중력 축 회전, 공간 이동, 공간 탄성 왜곡(elastic distortion), 색 이동과 지터
- 평가 지표: 평균 IoU(mIoU)와 평균 정확도(mAcc)

데이터셋은 두 가지다. ScanNet [5]은 실제 방을 3D로 재구성한 데이터로, 1.5k개의 방을 담고 있으며 일부는 같은 방을 다른 센서로 찍은 것이다. 방 전체를 자르지 않고 완전 합성곱 방식으로 네트워크에 넣는다. S3DIS [2]는 세 건물 여섯 층의 3D 스캔이다. Fold #1 분할(Area 5 테스트)을 쓰고, 5cm 복셀을 쓰며 회전 평균(rotation averaging)은 쓰지 않는다.

ScanNet 결과(Table 1)는 다음과 같다.

| 방법 | mIoU |
|---|---|
| ScanNet [5] | 30.6 |
| SSC-UNet [10] | 30.8 |
| PointNet++ [24] | 33.9 |
| ScanNet-FTSDF | 38.3 |
| SPLATNet [29] | 39.3 |
| TangetConv [30] | 43.8 |
| SurfaceConv [21] | 44.2 |
| 3DMV‡ [6] | 48.4 |
| 3DMV-FTSDF‡ | 50.1 |
| PointNet++SW | 52.3 |
| MinkowskiNet42 (5cm) | 67.9 |
| MinkowskiNet42 (2cm)† | 72.1 |
| SparseConvNet [10]† | 72.5 |

†는 CVPR 제출 이후 결과, ‡는 2D 이미지를 추가로 쓰는 방법이며, 괄호 안 값은 복셀 크기다.

제출 시점의 비교는 †가 없는 행이다. 다음 방법들은 모두 3D 합성곱만 쓴 MinkowskiNet42 (5cm)의 67.9보다 낮다.

- 2D 이미지를 함께 쓰는 3DMV‡ (48.4), 3DMV-FTSDF‡ (50.1)
- 표면 위 2D 합성곱인 TangentConv (43.8), SurfaceConv (44.2)
- PointNet++SW (52.3)

논문은 마감 당시 동료 심사를 거친 연구 중 최고였던 3DMV [6]보다 19% mIoU 높았다고 적는다.

마감 이후에는 같은 네트워크를 2cm 복셀로 60k 반복 학습해 72.1을 얻었다. 그런데 같은 † 표시의 SparseConvNet [10]이 72.5로 이보다 높다. 따라서 ScanNet 최고 성능이라는 서술은 제출 시점 기준이다. 또 5cm에서 2cm로 가며 생긴 차이를 해상도만의 효과로 읽으려면, 5cm 모델의 학습 반복 수와 함께 비교해야 한다.

S3DIS Area 5(Table 4)의 결과는 다음과 같다.

| 방법 | mIoU | mAcc |
|---|---|---|
| MinkowskiNet20 | 62.60 | 69.62 |
| MinkowskiNet32 | 65.35 | 71.71 |
| SuperpointGraph [15] (기존 방법 중 mIoU 최고) | 58.04 | 66.5 |
| 3D RNN [33] (기존 방법 중 mAcc 최고) | 53.4 | 71.3 |

mAcc에서는 3D RNN의 71.3이 MinkowskiNet20의 69.62보다 높다. 논문은 S3DIS에서 기존 최고 대비 +7%라고 적는다.

저자들은 두 데이터셋의 성능을 네트워크의 깊이와 공간의 세밀한 해상도로 설명한다. 깊이에 대한 근거로 읽을 수 있는 비교는 두 가지다. S3DIS의 MinkowskiNet20→32 (mIoU 62.60→65.35)와, Synthia 4D에서 TS-CRF를 포함한 MinkNet20→32 (78.30→78.67)다. 저자들은 제출 시점에 20층이 넘는 매우 깊은 3D 합성곱망은 이 방법이 처음이었다고 주장한다.

## Synthia 4D에서 시간 평균과 4D 합성곱이 잡음에 다르게 반응한 결과

Synthia 4D는 Synthia [28]의 주행 시나리오로 만든 3D 비디오 데이터셋이다.

- 구성: 6개 시퀀스, 9가지 날씨 조건. 이동하는 차량 위에서 찍은 스테레오 RGB-D 이미지의 깊이를 3D로 역투영(back-project)해 3D 비디오를 만든다.
- 학습: 시퀀스 1~4 중 sunset, spring, fog를 제외한 것
- 검증: 시퀀스 5의 foggy
- 테스트: 시퀀스 6의 sunset과 spring
- 규모: 학습/검증/테스트 3D 장면 수 20k/815/1886
- 잡음 실험: 순수 합성 데이터이므로, 입력 점 구름에 탄성 왜곡, 가우시안 잡음, 색 이동을 더해 잡음 있는 관측을 흉내 낸다.

저자들은 이 데이터셋의 3D 스캔 수가 다른 데이터셋보다 한 자릿수 많아 ablation에 적합하다고 본다. Table 2는 잡음을 더하지 않은 Synthia 4D, Table 3은 잡음을 더한 Synthia 4D의 결과다.

| 방법 (Table 2, 잡음 추가 없음) | mIoU | mAcc |
|---|---|---|
| 3D MinkNet20 | 76.24 | 89.31 |
| 3D MinkNet20 + TA | 77.03 | 89.20 |
| 4D Tesseract MinkNet20 | 75.34 | 89.27 |
| 4D MinkNet20 | 77.46 | 88.013 |
| 4D MinkNet20 + TS-CRF | 78.30 | 90.23 |
| 4D MinkNet32 + TS-CRF | 78.67 | 90.51 |

TA는 시간 평균(temporal averaging)이다. 잡음 실험(Table 3)은 11개 클래스의 IoU를 모두 싣고 있으며, 아래에는 논의에 쓰는 열만 옮겼다.

| 방법 (Table 3, 잡음 입력) | Sidewalk | Car | Traffic Sign | Pedestrian | Lanemarking | mIoU |
|---|---|---|---|---|---|---|
| 3D MinkNet42 | 78.346 | 87.370 | 42.705 | 66.666 | 52.665 | 76.717 |
| 3D MinkNet42 + TA | 78.500 | 85.248 | 43.723 | 62.048 | 50.319 | 75.865 |
| 4D Tesseract MinkNet42 | 81.755 | 91.196 | 52.149 | 51.824 | 70.388 | 78.871 |
| 4D MinkNet42 | 85.206 | 92.209 | 61.794 | 61.647 | 55.673 | 79.836 |

**시간 평균.** 시간 평균은 두 조건에서 반대로 작용한다. 잡음을 더하지 않은 입력에서는 3D MinkNet20의 mIoU를 76.24에서 77.03으로 올린다. 잡음 입력에서는 3D MinkNet42의 mIoU가 76.717에서 75.865로 내려간다. Table 3의 주석은 입력 좌표에 잡음이 있으므로 시간 축으로 평균하면 잡음이 섞여 들어온다고 설명한다.

**4D 합성곱과 커널 모양.** TS-CRF가 없는 행 중 mIoU가 가장 높은 것은 두 표 모두 4D MinkNet이다(77.46, 79.836). 테서랙트 커널의 위치는 조건에 따라 다르다. 잡음을 더하지 않은 입력에서는 75.34로 3D(76.24)보다도 낮다. 잡음 입력에서는 78.871로 3D(76.717)보다 높지만 하이브리드 커널의 4D(79.836)보다는 낮다. 하이브리드 커널이 테서랙트 커널보다 낫다는 주장은 mIoU 기준으로는 두 표 모두에서 성립하지만, Table 2의 mAcc에서는 테서랙트(89.27)가 하이브리드(88.013)보다 높다. 속도 쪽 주장에 대해서는, 뒤의 처리 시간 표(Table 6)에 테서랙트 커널이 포함되지 않는다.

**mAcc와 TS-CRF.** 4D MinkNet20은 mIoU가 3D보다 높지만, mAcc는 3D의 89.31보다 낮은 88.013이다. 여기에 TS-CRF를 붙이면 mIoU는 77.46에서 78.30으로, mAcc는 88.013에서 90.23으로 오른다.

**클래스별 반례.** 잡음 입력의 클래스별 IoU를 보면 4D가 모든 클래스에서 앞서지는 않는다.

- 4D가 앞서는 클래스: Sidewalk(78.346→85.206), Traffic Sign(42.705→61.794)
- Pedestrian: 3D MinkNet42가 66.666으로 가장 높고, 4D는 61.647, 테서랙트는 51.824다.
- Lanemarking: 테서랙트가 70.388로 4D의 55.673보다 높다.

**강건성 결론의 범위.** 두 표는 깊이가 다른 모델(MinkNet20, MinkNet42)을 쓴다. 따라서 같은 모델에 잡음을 넣었을 때 3D와 4D가 각각 얼마나 떨어지는지를 비교한 결과는 아니다. "4D가 잡음에 강건하다"는 결론은 잡음 조건 안에서 4D가 3D보다 높다는 Table 3의 비교에 기댄다. Table 3에는 TS-CRF 행이 없다.

![Synthia에서 3D 네트워크와 4D 네트워크의 분할 결과 비교](/assets/img/posts/4d-spatio-temporal-convnets-minkowski-convolutio/figure6.png){: w="700" }
_그림 4. Synthia에서 3D(위)와 4D(아래) 네트워크의 예측(논문 Figure 6). 3D 네트워크는 차에서 먼 도로(파랑)를 인도(초록)로 혼동하고, 이 오류는 시간 평균 뒤에도 남는다. 4D 네트워크는 이 영역을 맞힌다._

RueMonge 2014(Varcity) [26]는 거리의 다시점 3D 재구성에 의미 레이블을 단 데이터다. 저자들은 이 재구성을 즉석에서 잘라 시간 시퀀스를 만들고 공식 분할을 쓴다. Table 5의 결과는 다음과 같다.

| 방법 | mIoU |
|---|---|
| SPLATNet (3D) [29] (기존 방법 중 최고) | 65.4 |
| 3D MinkNet20 | 66.46 |
| 4D MinkNet20 | 66.56 |
| 4D MinkNet20 + TS-CRF | 66.59 |

저자들은 이 데이터셋이 거리 한 구간만 담은 작은 데이터셋이라서, 가장 작은 네트워크로 최고 결과를 냈지만 결과가 빠르게 포화한다고 쓴다. 이 데이터셋에서는 3D와 4D, CRF 유무 사이의 차이가 작아 시간 구성 요소의 효과를 판별하기 어렵다.

## 복셀 크기에 따라 뒤집히는 3D·4D 처리 시간과 4D 검증의 범위

저자들은 4D 네트워크로 시간 시퀀스를 배치 방식으로 처리하면 속도 이득도 얻을 수 있다고 쓴다. Table 6은 복셀 크기와 비디오 길이를 바꿔 가며 처리 시간을 잰 것이다. 각 시간 단계의 스캔 부피는 50m×50m×50m이고, 단위는 초다.

| 복셀 크기 | 비디오 길이 (s) | 3D | 4D | 4D-CRF |
|---|---|---|---|---|
| 0.6m | 3 | 0.18 | 0.14 | 0.17 |
| 0.6m | 5 | 0.31 | 0.23 | 0.27 |
| 0.6m | 7 | 0.43 | 0.31 | 0.38 |
| 0.45m | 3 | 0.25 | 0.22 | 0.27 |
| 0.45m | 5 | 0.41 | 0.39 | 0.47 |
| 0.45m | 7 | 0.58 | 0.61 | 0.74 |
| 0.3m | 3 | 0.43 | 0.49 | 0.59 |
| 0.3m | 5 | 0.71 | 0.94 | 1.13 |
| 0.3m | 7 | 0.99 | 1.59 | 2.02 |

표에서 속도 이득은 복셀 크기에 따라 달라진다.

- 0.6m: 세 길이 모두 4D가 3D보다 빠르다. 예를 들어 7초 비디오에서 3D는 0.43, 4D는 0.31이다.
- 0.45m: 3초와 5초에서는 4D가 약간 빠르지만, 7초에서는 3D 0.58, 4D 0.61로 뒤집힌다.
- 0.3m: 세 길이 모두 4D가 느리다. 길이가 3초에서 7초로 늘 때 3D는 0.43에서 0.99로, 4D는 0.49에서 1.59로 늘어 격차가 커진다.

TS-CRF는 모든 칸에서 시간을 더하며, 0.3m·7초에서는 4D의 1.59가 4D-CRF에서 2.02가 된다. 파라미터 기준으로 4D와 TS-CRF의 추가분은 작지만, 처리 시간은 같은 비율로 움직이지 않는다. 0.3m·7초에서 3D는 0.99, 4D-CRF는 2.02다. 측정 하드웨어와 측정에 쓴 네트워크 깊이는 이 표와 함께 주어지지 않으므로, 절대값보다는 같은 표 안의 상대 비교로 읽어야 한다.

4D에 대한 근거는 두 데이터셋에서 나온다. Synthia 4D는 순수 합성 데이터에 잡음을 인위적으로 더한 것이다. RueMonge 4D는 하나의 재구성을 잘라 만든 시퀀스이고, 작은 학습 세트 때문에 결과가 포화한다. 깊이 카메라나 LIDAR로 실제 얻은 3D 비디오에서의 4D 분할 결과는 본문 표에 포함되지 않는다. 따라서 도입부가 동기로 든 실제 센서 시퀀스에서도 4D 합성곱의 이점이 유지되는지는 이 논문의 실험으로 확인되지 않는다. 반면 3D 쪽 결과인 ScanNet과 S3DIS는 실제 스캔 데이터에서 측정됐다.
