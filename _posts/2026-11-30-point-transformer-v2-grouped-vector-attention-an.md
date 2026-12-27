---
title: "Point Transformer V2: Grouped Vector Attention and Partition-based Pooling"
seo_title: "Point Transformer V2 논문 리뷰: 그룹 벡터 어텐션과 격자 풀링"
date: 2026-11-30 01:22:05 +0900
permalink: /posts/point-transformer-v2-grouped-vector-attention-an/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, self-attention, semantic-segmentation, pooling]
description: "Point Transformer V2가 kNN 이웃의 특징을 채널 그룹별로 집계하고, 상대 위치와 격자 소속을 어텐션과 풀링에 활용하는 방식을 살펴본다. ScanNet v2의 모듈별 비교에서 분할 성능과 순전파 지연이 어떻게 달라지는지 확인한다."
related: [point-transformer-v3-simpler-faster-stronger]
paper:
  authors: "Xiaoyang Wu, Yixing Lao, Li Jiang, Xihui Liu, Hengshuang Zhao"
  venue: "NeurIPS 2022"
  presentation: "Poster"
  institutions: ["The University of Hong Kong", "Intel Labs", "Max Planck Institute"]
  arxiv: "https://arxiv.org/abs/2210.05666v2"
  code: "https://github.com/Gofinge/PointTransformerV2"
---

## kNN이 고르는 이웃과 GVA가 묶는 채널

Point Transformer V2(PTv2)는 3D 점군(point cloud)에서 이웃의 특징을 모으는 방식과 점군의 해상도를 낮추는 방식을 바꾼다. 그룹 벡터 어텐션(grouped vector attention, GVA)은 한 그룹의 값 채널에 같은 어텐션 가중치를 적용한다. 상대 위치는 쿼리와 키의 관계 벡터를 조절하는 데 쓰고, 격자 셀의 소속 정보는 풀링에서 언풀링으로 이어진다.

PCT처럼 점군 전체에 전역 어텐션을 적용하면 장면의 점 수가 늘어날수록 메모리와 계산 부담이 커진다. Point Transformer V1(PTv1)은 각 점의 최근접 이웃 $k$개(k-nearest neighbors, kNN)에서 어텐션을 계산하며, PTv2도 이웃 어텐션(neighborhood attention)을 유지한다. 이동 격자 어텐션(shifted-grid attention)은 같은 셀의 점을 참조하고 격자를 옮겨 셀 사이의 정보 교환을 허용한다. 이때 셀마다 점 밀도가 다르면 참조하는 점의 수도 달라진다. PTv2에서 **어텐션의 참조 집합은 kNN으로 정하고, 다운샘플링의 집계 집합은 격자로 정한다.**

점 $x_i=(\boldsymbol p_i,\boldsymbol f_i)$의 위치는 $\boldsymbol p_i\in\mathbb R^3$이고, $\boldsymbol f_i$는 점 특징이다. 특징을 투영해 쿼리 $\boldsymbol q_i$, 키 $\boldsymbol k_i$, 값 $\boldsymbol v_i$를 만든다. $\mathcal N_i$는 점 $i$가 참조하는 이웃의 인덱스 집합이다. 채널 폭이 $c_h$인 스칼라 어텐션(scalar attention)의 식 (1)은 다음과 같다.

$$
w_{ij}=\frac{\langle\boldsymbol q_i,\boldsymbol k_j\rangle}{\sqrt{c_h}},
\qquad
\boldsymbol f_i^{\mathrm{attn}}
=\sum_{j\in\mathcal N_i}\operatorname{Softmax}(\boldsymbol w_i)_j\,\boldsymbol v_j.
$$

$\sqrt{c_h}$로 나눈 내적이 이웃 $j$의 점수다. 소프트맥스는 $\mathcal N_i$의 이웃들 사이에서 점수를 정규화한다. 이웃 하나에 배정된 스칼라 가중치는 해당 값 벡터의 모든 채널에 적용된다. 멀티헤드 자기 어텐션(multi-head self-attention, MSA)은 이 계산을 헤드별로 수행한다.

PTv1의 벡터 어텐션(vector attention, VA)은 관계 함수 $\gamma$로 쿼리와 키를 결합하고, 학습 가능한 가중치 인코더 $\omega$로 관계 벡터를 채널별 점수로 변환한다. $\gamma$의 한 예는 쿼리에서 키를 빼는 연산이다. 관계 벡터와 값 벡터의 폭을 $c$로 두면 식 (2)의 $\omega$는 $\mathbb R^c$에서 $\mathbb R^c$로 매핑한다.

$$
\boldsymbol w_{ij}=\omega(\gamma(\boldsymbol q_i,\boldsymbol k_j)),
\qquad
\boldsymbol f_i^{\mathrm{attn}}
=\sum_{j\in\mathcal N_i}\operatorname{Softmax}(\boldsymbol W_i)_j\odot\boldsymbol v_j.
$$

$\boldsymbol W_i$의 행은 이웃별 점수 벡터다. 각 채널의 점수를 이웃 축으로 정규화한 뒤 원소별 곱 $\odot$으로 값 벡터에 적용한다. 저자들은 깊고 넓은 PTv1에서 채널별 점수를 만드는 인코더의 파라미터가 크게 늘어나 과적합이 심해진다고 지적한다.

GVA는 $c$개 값 채널을 같은 크기의 $g$개 그룹으로 나눈다. $g$는 $c$의 약수이고 그룹당 채널 수는 $c_g=c/g$다. $\omega$는 이웃당 $g$개의 그룹 점수를 출력하며, 그룹 안의 값 채널 $c_g$개는 해당 점수에서 얻은 가중치 하나를 공유한다. 논문 3.2절의 채널 공유 규칙을 점 $i$ 하나의 배열 연산으로 풀어쓰면 다음과 같다. $K_i=|\mathcal N_i|$이며 점수와 값 배열의 이웃 순서는 같다.

```text
scores ← 이웃별 관계 벡터를 ω로 인코딩한 점수    # [K_i, g]
values ← 이웃별 값 벡터의 채널을 그룹으로 재배열  # [K_i, g, c_g]
weights ← scores를 이웃 축으로 소프트맥스         # [K_i, g]

각 그룹 ℓ에 대해
    output[ℓ, :] ← Σ_j weights[j, ℓ] × values[j, ℓ, :]

그룹 순서대로 output을 펼쳐 c채널 특징으로 반환
```

$g=c$이면 그룹마다 채널 하나가 배정되어 VA가 된다. MSA는 관계 함수가 쿼리와 키의 채널별 곱을 만들고, 식 (4)의 인코더가 그룹별로 그 성분을 합해 $\sqrt{c_g}$로 나누는 경우다. 이렇게 얻은 점수는 식 (1)을 폭 $c_g$인 헤드마다 적용한 결과와 같다.

## 그룹 내부 투영과 그룹 사이의 점수 결합

$c$차원 관계 벡터 $\boldsymbol r$을 $g$차원 점수로 보내는 완전연결층은 각 점수를 만들 때 입력 채널 $c$개를 모두 사용한다. 논문의 그룹 선형층(grouped linear layer) $\zeta$는 $\boldsymbol r$을 폭 $c_g$인 블록 $\boldsymbol r_\ell$로 나누고, 각 블록을 해당 그룹의 학습 가능한 계수 벡터와 내적해 스칼라 하나로 줄인다. 첫 투영에 필요한 가중치 수는 $gc_g=c$개다. 같은 입출력 폭의 완전연결 투영은 $cg$개의 가중치를 쓴다.

PTv2는 그룹별 투영 뒤에 배치 정규화(batch normalization), 활성화 함수, 완전연결층을 차례로 적용한다. 식 (6)에서 $\circ$는 함수 합성을 뜻한다.

$$
\omega(\boldsymbol r)
=(\operatorname{Linear}\circ\operatorname{Act}\circ\operatorname{Norm})(\zeta(\boldsymbol r)).
$$

마지막 완전연결층은 $g$개 그룹의 출력을 섞으므로 각 그룹의 최종 점수에 다른 그룹의 관계 정보도 반영할 수 있다.

![관계 벡터에서 점수를 만들고 값 채널에 적용하는 네 가지 방식](/assets/img/posts/point-transformer-v2-grouped-vector-attention-an/figure2.png){: w="800" }
_그림 2. 네 패널 모두 특징 채널 4개를 사용한다. (b), (c), (d)에서는 채널을 2개 그룹으로 나누며, 주황색 선은 같은 점수를 공유하는 값 채널을 나타낸다._

## 위치 승수가 조절하는 쿼리–키 관계

저자들은 PTv1의 가중치 인코더가 과적합으로 일반화에 제약을 받는 상황에서 위치 인코딩의 용량만 늘려서는 성능 개선이 어렵다고 보았다. PTv2에서는 GVA로 가중치 인코더의 용량을 줄인 구성에 위치 승수(position encoding multiplier)를 추가해 상대 좌표가 관계 벡터에 미치는 영향을 강화했다.

PTv1의 위치 인코딩은 상대 좌표로 계산한 편향 $\delta_{\mathrm{bias}}$를 쿼리–키 관계에 더한다. PTv2는 같은 상대 좌표에서 기존 관계 성분에 곱할 계수 $\delta_{\mathrm{mul}}$도 계산한다. $\Delta\boldsymbol p_{ij}=\boldsymbol p_i-\boldsymbol p_j$로 두면 식 (7)은 다음과 같다.

$$
\boldsymbol w_{ij}
=\omega\!\left(
  \delta_{\mathrm{mul}}(\Delta\boldsymbol p_{ij})\odot\gamma(\boldsymbol q_i,\boldsymbol k_j)
  +\delta_{\mathrm{bias}}(\Delta\boldsymbol p_{ij})
\right).
$$

두 다층 퍼셉트론(multilayer perceptron, MLP)은 쿼리 위치에서 이웃 위치를 뺀 변위를 입력받는다. 승수는 관계 벡터의 각 성분에 위치에 따른 계수를 곱하고, 편향은 그 결과에 위치에서 계산한 성분을 더한다. 두 출력의 채널은 원소별 연산을 수행할 수 있도록 관계 벡터와 맞아야 한다. 이 계산은 $\omega$가 관계 벡터를 $g$개의 그룹 점수로 변환하기 전에 일어난다.

## 격자 소속을 재사용하는 풀링과 언풀링

PTv1의 샘플링 기반 풀링은 다음 단계에 남길 점을 먼저 고르고, 선택한 점마다 이웃을 조회해 특징을 모은다. 여러 대표점의 조회 집합은 겹칠 수 있다. PTv2는 공간을 겹치지 않는 균일 격자로 나누고, 점이 있는 셀마다 대표점 하나를 만든다. 각 입력점은 자신이 속한 셀의 집계에 참여한다.

셀 $s$의 좌표 집합을 $\mathcal P_s$, 특징 집합을 $\mathcal F_s$라 하자. 입력 특징 $\boldsymbol f_j$를 행벡터로 두면 선형 투영 $\boldsymbol U\in\mathbb R^{c\times c'}$는 특징 폭을 $c$에서 $c'$로 바꾼다. 식 (8)은 다음 단계의 특징과 좌표를 계산한다.

$$
\boldsymbol f'_s
=\operatorname{MaxPool}\!\left(\{\boldsymbol f_j\boldsymbol U\mid\boldsymbol f_j\in\mathcal F_s\}\right),
\qquad
\boldsymbol p'_s
=\operatorname{MeanPool}\!\left(\{\boldsymbol p_j\mid\boldsymbol p_j\in\mathcal P_s\}\right).
$$

특징은 **점마다 투영한 다음** 셀 안의 점 축에서 채널별 최댓값을 취한다. 대표점의 좌표는 셀 안에 있던 점의 평균이다. 디코더에서 해상도를 되돌릴 때는 풀링 단계에 기록한 점별 소속을 사용한다. 식 (9)에 따르면 입력점 $i$가 셀 $s$에 속할 때 언풀링 특징은 $\boldsymbol f_i^{\mathrm{up}}=\boldsymbol f'_s$다. 각 입력점에 대응하는 풀링 출력 인덱스를 보관하면 언풀링에서 인덱스 조회로 특징을 가져올 수 있다. 이 경로에서 같은 셀의 점들은 동일한 특징을 받고, U-Net의 스킵 연결은 대응하는 해상도의 특징을 디코더에 전달한다.

백본은 네 단계의 인코더와 디코더로 구성된다. 인코더의 단계별 블록 수는 `[2, 2, 6, 2]`, 디코더는 `[1, 1, 1, 1]`이다. 입력 임베딩은 48채널과 6그룹을 사용한다. 인코더의 채널 수는 `[96, 192, 384, 384]`, 그룹 수는 `[12, 24, 48, 48]`이다. 입력 임베딩과 네 인코더 단계의 그룹 폭은 모두 8채널이다. 기본 격자 배율 `[×3.0, ×2.5, ×2.5, ×2.5]`의 각 항은 직전 격자 크기에 곱한다. 의미 분할 헤드는 디코더가 출력한 점별 특징을 MLP로 로짓으로 바꾸고, 형상 분류 헤드는 인코더의 점별 특징을 전역 평균 풀링한 뒤 MLP로 분류한다.

## 실내 장면의 점별 분할과 CAD 형상 분류

ScanNet v2의 입력점은 RGB-D로 재구성한 메시의 정점에서 샘플링한다. 학습에 1,201개 장면, 검증에 312개 장면을 사용한다. 평가 지표인 mIoU(mean intersection over union)는 20개 클래스의 교집합 대 합집합 비율을 평균한 값이다. 표 1에서 PTv2의 검증 mIoU는 PTv1보다 4.8%p 높다.

| 모델 | 입력 표현 | 검증 mIoU (%) | 테스트 mIoU (%) |
|---|---|---:|---:|
| PTv1 | 점 | 70.6 | — |
| MinkUNet | 복셀 | 72.2 | 73.6 |
| PTv2 | 점 | 75.4 | 75.2 |

S3DIS에서는 여섯 구역 중 Area 5를 테스트에 사용하고 나머지 구역으로 학습한다. 메시 표면에서 조밀하게 샘플링한 점을 13개 클래스로 분할한다. 표 2의 OA(overall accuracy)는 전체 점 기준 정확도이고, mAcc는 클래스별 정확도의 평균이다.

| 모델 | 입력 표현 | OA (%) | mAcc (%) | mIoU (%) |
|---|---|---:|---:|---:|
| PTv1 | 점 | 90.8 | 76.5 | 70.4 |
| PTv2 | 점 | 91.1 | 77.9 | 71.6 |

![S3DIS 장면의 입력, 정답 레이블, PTv2 예측 비교](/assets/img/posts/point-transformer-v2-grouped-vector-attention-an/figure4.jpg){: w="800" }
_그림 4. S3DIS 장면의 입력 점군, 정답 분할, PTv2의 점별 예측. 저자들은 의자 다리와 팔걸이까지 의자 클래스로 분할한 사례를 제시한다._

ModelNet40에서는 40개 범주의 CAD 모델 중 9,843개로 학습하고 2,468개로 테스트한다. 표 3에서 OA는 전체 테스트 모델에 대한 분류 정확도다. 논문 표 3에 수록된 비교군 중 PTv2는 보고된 mAcc가 가장 높았고, OA는 CurveNet과 공동 최고였다.

| 모델 | mAcc (%) | OA (%) |
|---|---:|---:|
| GBNet | 91.0 | 93.8 |
| CurveNet | — | 94.2 |
| PTv1 | 90.6 | 93.7 |
| PTv2 | 91.6 | 94.2 |

## ScanNet v2에서 바꿔 본 참조 집합과 가중치 인코더

표 4는 PTv1의 위치 인코딩과 PTv2의 파티션 기반 풀링을 고정하고, ScanNet v2 검증 세트에서 참조 집합과 어텐션 방식을 바꾼 결과다. 어텐션 방식을 고정한 상태에서 이동 격자를 kNN 이웃으로 바꾸면 mIoU가 MSA에서 2.3%p, GVA에서 2.5%p 높아졌다. 참조 집합을 고정한 비교에서는 두 경우 모두 GVA가 MSA보다 높았다.

| 참조 집합 | MSA mIoU (%) | GVA mIoU (%) |
|---|---:|---:|
| 이동 격자 | 71.6 | 72.5 |
| kNN 이웃 | 73.9 | 75.0 |

표 6은 같은 검증 세트에서 PTv1의 위치 인코딩과 격자 풀링을 사용하고 가중치 인코더를 비교한다. 그룹 선형층 하나를 사용한 구성은 MSA보다 0.2%p 높았다. 그룹 선형층에 배치 정규화, 활성화, 그룹 출력을 섞는 선형층을 함께 추가하자 그룹 선형층 하나를 사용한 구성보다 0.9%p 높아졌다.

| 가중치 인코더 | mIoU (%) |
|---|---:|
| MSA의 그룹별 고정 계수 집계 | 73.9 |
| 선형층 | 73.8 |
| 그룹 선형층 | 74.1 |
| 선형층 → 배치 정규화 → 활성화 → 선형층 | 74.7 |
| 그룹 선형층 → 배치 정규화 → 활성화 → 선형층 | 75.0 |

표 7의 시작점은 구조 파라미터와 데이터 처리를 조정한 PTv1이다. 이 기준선의 mIoU는 72.3%로, 표 1에 보고된 PTv1의 70.6%보다 높다. II행부터 각 모듈을 직전 구성에 누적해 적용했다. 위치 승수의 비교는 GVA가 들어간 상태에서, 소속 매핑 언풀링의 비교는 격자 풀링까지 들어간 상태에서 이뤄졌다.

| 실험 | GVA | 위치 승수 | 격자 풀링 | 소속 매핑 언풀링 | mIoU (%) |
|---|---|---|---|---|---:|
| I | — | — | — | — | 72.3 |
| II | 적용 | — | — | — | 73.8 |
| III | 적용 | 적용 | — | — | 74.4 |
| IV | 적용 | 적용 | 적용 | — | 74.9 |
| V | 적용 | 적용 | 적용 | 적용 | 75.4 |

## 격자 배율에 따른 점 유지 비율과 순전파 지연

표 5의 격자 풀링 실험은 전처리 복셀 크기와 같은 0.02m를 기준으로 삼는다. 예를 들어 `[×4.0, ×2.0, ×2.0, ×2.0]`을 적용하면 각 단계의 셀 크기는 `[0.08, 0.16, 0.32, 0.64]`m다. 저자들은 후속 단계에서 셀 크기를 ×2.0과 ×2.5로 늘렸을 때 남는 점의 비율을 각각 약 1/4과 1/6로 관찰했고, 최원점 샘플링(farthest point sampling, FPS)에도 대응하는 유지 비율을 적용했다.

| 풀링 방식 | 점 유지 비율 | 단계별 격자 배율 | mIoU (%) |
|---|---:|---|---:|
| FPS | 1/4 | — | 74.4 |
| FPS | 1/6 | — | 72.9 |
| 격자 풀링 | 약 1/4 | `[×3.0, ×2.0, ×2.0, ×2.0]` | 75.2 |
| 격자 풀링 | 약 1/4 | `[×4.0, ×2.0, ×2.0, ×2.0]` | 75.0 |
| 격자 풀링 | 약 1/6 | `[×3.0, ×2.5, ×2.5, ×2.5]` | 75.4 |
| 격자 풀링 | 약 1/6 | `[×4.0, ×2.5, ×2.5, ×2.5]` | 74.7 |

격자 풀링에서 점 유지 비율을 약 1/4에서 약 1/6로 낮췄을 때, 초기 배율이 ×3.0이면 mIoU가 소폭 올랐고 ×4.0이면 소폭 하락했다. 후속 배율을 ×2.5로 고정하면 초기 배율이 ×4.0인 구성의 mIoU가 ×3.0인 구성보다 0.7%p 낮았다. 저자들은 실험한 배율 범위에서 관찰한 성능 변화를 바탕으로, 더 큰 격자를 사용해 단계별 점 수와 메모리 부담을 줄이는 방안을 제시한다.

표 8은 FPS로 대표점을 고른 뒤 kNN을 조회하는 방식, 격자에서 대표점을 고른 뒤 kNN을 조회하는 방식, 셀 안의 점을 직접 합치는 격자 풀링을 비교한다. 순전파 지연은 단일 TITAN RTX에서 배치 크기 4로 ScanNet v2 검증 세트를 처리하고 스캔당으로 환산한 시간이다.

| 풀링 방식 | 점 유지 비율 | 스캔당 순전파 (ms) | mIoU (%) |
|---|---:|---:|---:|
| FPS-kNN | 1/4 | 1007 | 74.4 |
| FPS-kNN | 1/6 | 785 | 72.9 |
| Grid-kNN | 약 1/4 | 389 | 74.1 |
| Grid-kNN | 약 1/6 | 356 | 73.4 |
| 격자 풀링 | 약 1/4 | 318 | 75.2 |
| 격자 풀링 | 약 1/6 | 266 | 75.4 |

측정한 두 비율에서 격자 풀링은 세 방식 중 순전파 시간이 가장 짧았다. 유지 비율이 낮은 조건에서 두 샘플링·조회 방식의 지연과 mIoU는 함께 내려갔다. 표 8에 사용된 격자 풀링 설정에서는 지연이 내려가면서 mIoU가 소폭 올랐다.

표 9는 PTv1의 깊이와 특징 폭을 PTv2에 맞춘 뒤 모델 전체의 파라미터와 지연을 비교한다. 측정에서는 GPU 준비를 위한 첫 배치의 시간을 제외했다.

| 구성 | 파라미터 (백만 개) | 스캔당 순전파 (ms) | mIoU (%) |
|---|---:|---:|---:|
| ① PTv1 기준선 | 11.4 | 1023 | 72.3 |
| ② ①에 GVA 적용, 선형 인코더 | 9.8 | 991 | 73.0 |
| ③ ①에 GVA 적용, 그룹 선형 인코더 | 9.6 | 951 | 73.2 |
| ④ ①에 GVA 적용, 그룹 선형·정규화·활성화·선형 인코더 | 9.6 | 971 | 74.2 |
| ⑤ ④에 격자 풀링 적용 | 9.6 | 220 | 75.0 |
| ⑥ ⑤에 위치 승수 추가 | 12.8 | 266 | 75.4 |

표 9에서 가장 큰 지연 감소는 ④에 격자 풀링을 적용할 때 나왔다. 파라미터 수는 표의 정밀도에서 960만 개로 같았고, 스캔당 순전파 시간은 751ms 줄었다. ⑤에 위치 승수를 더하자 파라미터가 320만 개, 스캔당 순전파 시간이 46ms 늘었다. mIoU는 0.4%p 올라 표 9의 구성 중 가장 높았다.
