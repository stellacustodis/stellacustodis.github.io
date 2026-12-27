---
title: "Parametric Point Cloud Completion for Polygonal Surface Reconstruction"
seo_title: "PaCo 논문 리뷰: 평면 파라미터로 점군 완성과 다각형 표면 복원"
date: 2026-11-25 11:09:59 +0900
permalink: /posts/parametric-point-cloud-completion-for-polygonal/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, shape-completion, surface-reconstruction, plane-primitives]
description: "PaCo는 불완전한 점군에서 평면 파라미터와 인라이어 점을 함께 복원해 다각형 표면 조립에 사용한다. ABC 데이터셋의 평면 CAD 모델에서 완성 방식과 조립 솔버에 따른 메시 품질을 비교한다."
related: [edgediff-edge-aware-diffusion-network-for-buildi, comprehensive-review-of-deep-learning-based-3d-p, end-to-end-object-detection-with-transformers, revisiting-point-cloud-completion-are-we-ready-f]
paper:
  authors: "Zhaiyu Chen, Yuqing Wang, Liangliang Nan, Xiao Xiang Zhu"
  venue: "CVPR 2025"
  presentation: "Poster"
  institutions: ["Technical University of Munich", "Delft University of Technology", "Munich Center for Machine Learning"]
---

## 평면 조립에 필요한 파라미터와 인라이어

PolyFit, KSR, COMPOD 같은 원시요소 조립(primitive assembly) 솔버는 입력 평면의 품질에 의존한다. 가림이나 센서의 관측 한계로 면 전체가 빠지면 그 평면을 추정할 지지점도 사라진다. PoinTr과 AdaPoinTr 같은 점군 완성 모델은 누락 영역에 점을 채운다. 논문의 비교 실험에서는 이렇게 완성한 점군에서 GoCoPP로 평면을 추출해 조립 솔버에 전달했다.

PaCo는 불완전한 점군(point cloud)에서 평면 파라미터와 그 평면을 지지하는 인라이어(inlier) 점을 함께 예측한다. 평면 파라미터는 점이 놓일 평면을 정하고, 인라이어 분포는 그 평면에서 물체 표면이 차지하는 영역을 나타낸다. 같은 평면 위에서도 지지 영역은 달라질 수 있다. 두 정보를 묶은 평면 원시요소(plane primitive)는 조립 솔버에 바로 전달할 수 있다. [PaCo 프로젝트 페이지](https://parametric-completion.github.io)

![AdaPoinTr의 점군 완성과 PaCo의 평면 원시요소 예측 비교](/assets/img/posts/parametric-point-cloud-completion-for-polygonal/figure1.jpg){: w="700" }
_그림 1. 가운데의 붉은 점은 AdaPoinTr 출력의 비평면 점이다. 오른쪽에서는 PaCo가 예측한 평면 원시요소마다 다른 색을 사용했다._

## 관측 패치에서 누락 평면까지 이어지는 프록시

입력 점군 $X=\{x_i\}_{i=1}^{N_x}$를 GoCoPP로 평면 세그먼트 집합 $S=\{s_i\}_{i=1}^{N_s}$으로 나눈다. PoinTr 방식의 인코더는 각 점 패치(point patch)의 국소 특징을 점 프록시(point proxy)로 표현한다. 각 패치의 중심점은 입력 점군에서 가져온다. PaCo는 입력 점과 세그먼트의 대응으로 조회 테이블을 만들어 점 프록시를 평면 단위로 모은다.

$i$번째 평면에 속한 점 프록시의 집합을 $X'_i$, 그 평면의 법선(normal)을 $n_i$라고 하자. 식 (1)은 합 풀링(sum pooling)으로 누적한 패치 특징에 다층 퍼셉트론(MLP) $\Phi$로 임베딩한 법선 특징을 더해 평면 프록시(plane proxy) $v_i$를 만든다.

$$
v_i=\operatorname{sum}(X'_i)+\Phi(n_i).
\tag{1}
$$

관측 평면 프록시 집합 $V=\{v_i\}_{i=1}^{K}$의 크기는 입력마다 달라진다. 후보 생성기는 $V$를 고정 길이로 패딩한 뒤 MLP를 적용해 관측 원시요소를 위한 질의 $Q_I$를 만든다. 별도의 질의 생성기는 $V$에서 누락 원시요소를 위한 질의 $Q_G$를 만든다. AdaPoinTr의 질의 순위화(query ranking)를 두 집합을 합친 전체에 적용해 상위 $M$개를 고른다. 트랜스포머(Transformer) 블록은 선택된 질의와 관측 평면 프록시를 받아 완성 표면을 위한 평면 프록시 후보를 생성한다.

![계층 인코딩, 프록시 생성, 파라미터와 점 복원, 원시요소 조립을 연결한 PaCo 구조](/assets/img/posts/parametric-point-cloud-completion-for-polygonal/figure2.jpg){: w="800" }
_그림 2. 관측 점에서 만든 평면 프록시로 후보를 생성한다. 복원 모듈은 각 후보에서 평면 파라미터, 인라이어 점, 선택 신뢰도를 예측한다._

## 점의 각도와 평면 제약으로 반지름 계산하기

파라미터 추정기는 MLP로 각 후보 평면의 극좌표(polar coordinates) 파라미터 $(r_i,\theta_i,\varphi_i)$를 예측한다. 저자들은 좌표축에 평행한 평면에서 직교좌표 표현이 겪는 퇴화를 피하기 위해 이 방식을 사용한다. 점 분포 헤드는 $i$번째 평면 위 $j$번째 점의 각도 $(\theta_{ij},\varphi_{ij})$를 예측한다. 각도 차이를 $\Delta\varphi=\varphi_{ij}-\varphi_i$로 두면 점의 반지름 $r_{ij}$는 식 (2)로 정해진다.

$$
r_{ij}
=
\frac{r_i}{
\cos(\Delta\varphi)\sin(\theta_{ij})\sin(\theta_i)
+\cos(\theta_{ij})\cos(\theta_i)
}.
\tag{2}
$$

식 (2)의 분모는 두 단위 방향 벡터의 내적이다. $\mathbf u(\theta,\varphi)=(\sin\theta\cos\varphi,\sin\theta\sin\varphi,\cos\theta)$로 두고 $\mathbf u(\theta_{ij},\varphi_{ij})\cdot\mathbf u(\theta_i,\varphi_i)$를 전개하면 코사인 차각 공식에 의해 분모와 일치한다. 분모가 0이 아닐 때, 점의 방향 벡터에 $r_{ij}$를 곱해 얻은 위치를 평면의 단위 법선 $\mathbf u(\theta_i,\varphi_i)$와 내적하면 $r_i$가 된다. 같은 원시요소의 점들은 이렇게 하나의 평면 제약을 공유한다. 분모가 0이면 나눗셈은 정의되지 않으며, 0이 아닌 $r_i$가 고정된 상태에서 분모의 절댓값이 0에 가까워지면 $|r_{ij}|$가 커진다.

세 번째 헤드인 원시요소 선택기는 각 후보에 $[0,1]$ 범위의 신뢰도를 부여한다. 프록시 생성 단계에서 상위 $M$개 질의를 고르면 복원할 후보 수가 정해진다. 추론에서는 복원 뒤의 신뢰도로 그중 표면 조립에 사용할 원시요소를 선택하므로 최종 평면 수는 입력마다 달라질 수 있다.

## 빈 슬롯을 포함한 평면 집합 매칭

정답 평면 집합에는 순서가 없고 물체마다 평면 수가 다르다. 학습에서는 평면이 없음을 나타내는 $\varnothing$을 정답 집합에 추가해 예측 후보 수 $M$에 맞춘다. $p_i$를 패딩한 정답의 $i$번째 항목, $\hat p_j$를 $j$번째 예측 후보라고 하자. 식 (3)은 정답 항목과 예측 후보 사이의 비용을 분류 손실과 가중 기하 손실로 구성한다. $\beta_1,\beta_2,\beta_3$는 각각 법선, 평면별 점 정렬, 점 분포의 반발 항에 곱하는 가중치다.

$$
C(p_i,\hat p_{\sigma(i)})
=
\mathcal L_{\mathrm{cls}}
+\beta_1\mathcal L_{\mathrm{norm}}
+\beta_2\mathcal L_{\mathrm{cp}}
+\beta_3\mathcal L_{\mathrm{rep}}.
\tag{3}
$$

$\Pi$를 $M$개 후보 인덱스의 순열 집합이라고 하면, 식 (4)는 총비용이 가장 작은 일대일 대응 $\hat\sigma$를 고른다. 이 할당은 헝가리안 알고리즘(Hungarian algorithm)으로 구한다. $\sigma(i)$는 주어진 순열에서 비교할 후보 인덱스이고, $\hat\sigma(i)$는 최적 할당에서 선택된 후보 인덱스다.

$$
\hat\sigma
=
\arg\min_{\sigma\in\Pi}
\sum_{i=1}^{M}C(p_i,\hat p_{\sigma(i)}).
\tag{4}
$$

식 (5)에서 $\hat c_i$는 학습용 매칭 레이블이다. 실제 원시요소와 대응하면 1, $\varnothing$에 대응하면 0이다. $\kappa_{\hat\sigma(i)}$는 선택 헤드가 예측한 신뢰도다. 분류 손실은 모든 후보에 적용되며, 빈 슬롯과 짝지어진 후보의 신뢰도를 낮추는 방향으로 작용한다.

$$
\mathcal L_{\mathrm{cls}}
=
-\mathbb 1_{\{\hat c_i=1\}}\log\kappa_{\hat\sigma(i)}
-\mathbb 1_{\{\hat c_i=0\}}\log\bigl(1-\kappa_{\hat\sigma(i)}\bigr).
\tag{5}
$$

- **법선 손실 (식 6).** 실제 평면과 대응한 후보에 대해 두 법선 사이 각도 $\alpha_i$의 $1-\cos\alpha_i$에 계수 $\lambda$를 곱하고, 법선 벡터 차이의 제곱 노름 $\|n_i-\hat n_{\hat\sigma(i)}\|^2$를 더한다.
- **평면별 챔퍼 거리(Chamfer distance, CD) (식 7).** 실제 평면과 대응한 후보의 인라이어 집합을 비교한다. 점이 예측 평면 위에 있어도 잘못된 영역에 몰릴 수 있으므로 대응한 평면 쌍마다 지지 영역을 맞춘다.
- **전체 챔퍼 거리 (식 8).** 정답 원시요소의 점을 한 집합으로, 선택된 예측 원시요소의 점을 다른 집합으로 모아 표면 전체에 대해 CD를 계산한다.
- **반발 손실(repulsion loss) (식 9).** 평면별 CD만으로 학습할 때 점들이 평면의 투영 중심 부근에 몰리는 경향을 줄이기 위해 예측 점과 그 이웃 사이의 거리에 손실을 적용한다.

한 후보에 예측 점이 $T$개 있고, $K(i)$가 $i$번째 점 $\hat x_i$의 $k$-최근접 이웃 인덱스 집합이라 하자. 식 (9)는 각 쌍의 거리에 음수 부호를 붙이고, 거리의 제곱으로 계산한 지수 가중치를 곱한다. $\omega$는 가중치에 쓰이는 상수다. 두 점이 겹치면 해당 쌍의 항은 0이다. 겹친 점 사이에 작은 양의 거리가 생기면 이 항이 낮아져 가까운 점의 뭉침을 줄이는 데 기여한다.

$$
\mathcal L_{\mathrm{rep}}
=
\sum_{i=1}^{T}\sum_{i'\in K(i)}
-\|\hat x_{i'}-\hat x_i\|
\exp\!\left(-\omega\|\hat x_{i'}-\hat x_i\|^2\right).
\tag{9}
$$

최종 손실인 식 (10)은 매칭에 사용한 항을 같은 가중치로 후보별 합산한다. 전체 CD는 매칭 뒤에 표면 점을 모아 계산한 다음 $\beta_4$를 곱해 한 번 더한다.

$$
\mathcal L_{\mathrm{total}}
=
\sum_{i=1}^{M}\left(
\mathcal L_{\mathrm{cls}}^{(i)}
+\beta_1\mathcal L_{\mathrm{norm}}^{(i)}
+\beta_2\mathcal L_{\mathrm{cp}}^{(i)}
+\beta_3\mathcal L_{\mathrm{rep}}^{(i)}
\right)
+\beta_4\mathcal L_{\mathrm{co}}.
\tag{10}
$$

![예측과 정답 평면 집합의 일대일 매칭 및 네 가지 비용 항](/assets/img/posts/parametric-point-cloud-completion-for-polygonal/figure3.png){: w="700" }
_그림 3. 예측 후보를 실제 평면과 빈 슬롯이 포함된 정답 집합에 대응시킨다. 아래 네 패널은 분류, 법선, 평면별 점 정렬, 반발 항을 보여준다._

## PolyFit·COMPOD·KSR의 메시 품질과 실패율

저자들은 ABC 데이터셋에서 평면으로만 구성된 CAD 모델 15,339개를 골랐다. 점 누락률 25%, 50%, 75% 각각에 대해 모델당 8개 뷰를 생성해 총 368,136개 점군을 만들었고, 2,375개 CAD 모델과 그 점군을 평가용으로 분리했다. 모든 데이터는 물체의 대각선 길이가 1이 되도록 정규화했다. 구성 요소 제거 실험(ablation)은 200 에폭, 별도 조건이 명시되지 않은 나머지 실험은 600 에폭 학습했다.

복원 메시의 표면에서 점 10,000개를 샘플링해 대칭 CD, 하우스도르프 거리(Hausdorff distance, HD), 법선 일관성(normal consistency, NC)을 계산했다. 실패율(failure rate, FR)은 복원에 실패한 샘플의 비율이다. 실패 샘플에는 단위 정육면체를 사용해 형상 지표를 계산했다.

표 1의 기존 완성 방법 여섯 가지는 GoCoPP를 거쳐 조립 솔버에 평면을 전달했다. 세 솔버에서 PaCo는 CD·HD·NC가 가장 좋았고, ODGNet은 같은 세 지표에서 그다음이었다. FR은 PolyFit과 KSR에서 PaCo가 가장 낮았고, COMPOD에서는 FoldingNet의 0.04가 가장 낮았다. 아래 표는 이 비교에 해당하는 행을 뽑은 것이다. CD, HD, FR은 원래 값에 100을 곱한 표시값이다.

| 솔버 | 완성 방법 | CD ↓ | HD ↓ | NC ↑ | FR ↓ |
|---|---|---:|---:|---:|---:|
| PolyFit | ODGNet | 2.73 | 6.41 | 0.933 | 4.28 |
| PolyFit | PaCo | 1.87 | 4.09 | 0.943 | 0.48 |
| COMPOD | FoldingNet | 7.40 | 18.60 | 0.805 | 0.04 |
| COMPOD | ODGNet | 3.22 | 8.01 | 0.927 | 1.05 |
| COMPOD | PaCo | 1.94 | 4.42 | 0.940 | 0.25 |
| KSR | ODGNet | 2.90 | 8.56 | 0.934 | 0.36 |
| KSR | PaCo | 1.91 | 4.14 | 0.940 | 0.25 |

![누락률이 다른 입력에 대해 완성 방법별 PolyFit 복원 결과를 나열한 비교](/assets/img/posts/parametric-point-cloud-completion-for-polygonal/figure4.jpg){: w="800" }
_그림 4. 위에서부터 누락률 25%, 50%, 75%의 복원 예시다. 복원에 실패한 칸에는 해당 방법이 완성한 점군을 표시한다._

### 25%·50%·75% 누락에서 달라진 비교 순위

표 5에서 25% 누락 조건의 ODGNet은 PaCo보다 CD가 낮고 NC가 높았다. 이 조건에서 AdaPoinTr도 PaCo보다 높은 NC를 기록했다. 50%와 75% 누락에서는 PaCo가 두 지표에서 가장 좋은 값을 기록했다. PaCo의 CD도 누락률에 따라 상승했지만 ODGNet보다 증가 폭이 작았고, 두 방법의 CD 차이는 75% 누락에서 가장 컸다.

| 완성 방법 | CD 25% ↓ | CD 50% ↓ | CD 75% ↓ | NC 25% ↑ | NC 50% ↑ | NC 75% ↑ |
|---|---:|---:|---:|---:|---:|---:|
| AdaPoinTr | 1.55 | 2.12 | 5.81 | 0.965 | 0.949 | 0.846 |
| ODGNet | 1.48 | 2.01 | 4.72 | 0.969 | 0.950 | 0.879 |
| PaCo | 1.52 | 1.66 | 2.43 | 0.959 | 0.952 | 0.919 |

### 불완전 점군의 직접 복원과 평면 완성 후 복원

표 2에서 PolyFit에 불완전 점군을 바로 넣었을 때 CD는 15.11, FR은 63.28이었다. PaCo로 평면을 먼저 완성하고 같은 솔버를 적용하면 각각 1.87과 0.48이었다. BSP-Net과 SECAD-Net에는 점군과 같은 누락 수준의 복셀(voxel)을 입력했다. 두 신경망 방식의 FR 보고값은 0.00이었고, 세 형상 지표에서는 PaCo와 PolyFit의 조합이 두 방식보다 좋은 값을 기록했다.

| 방법 | CD ↓ | HD ↓ | NC ↑ | FR ↓ |
|---|---:|---:|---:|---:|
| PolyFit | 15.11 | 24.26 | 0.618 | 63.28 |
| KSR | 9.18 | 22.01 | 0.822 | 10.82 |
| COMPOD | 6.87 | 18.88 | 0.826 | 9.64 |
| BSP-Net | 7.69 | 20.14 | 0.652 | 0.00 |
| SECAD-Net | 4.35 | 11.33 | 0.850 | 0.00 |
| PaCo + PolyFit | 1.87 | 4.09 | 0.943 | 0.48 |

![불완전 입력에서 PaCo, BSP-Net, SECAD-Net이 복원한 표면 비교](/assets/img/posts/parametric-point-cloud-completion-for-polygonal/figure5.png){: w="700" }
_그림 5. 아래 행에서 PaCo는 정답 형상의 상자 내부를 복원한다. BSP-Net은 윗면이 닫힌 형상을, SECAD-Net은 안쪽이 얕은 형상을 만든다._

### 포아송 메시 단순화와 삼각분할 후 면 수

표 3의 단순화 비교에서는 ODGNet이 완성한 점군을 포아송 복원(Poisson reconstruction)으로 메시화하고, 그 결과에 QEM 또는 RoLoPM을 적용했다. 무작위로 고른 50개 샘플을 평가했으며, 두 단순화 방식의 목표 면 수는 PaCo 메시를 삼각분할한 결과에 가깝게 설정했다.

| 방법 | 면 수 | 정점 수 | CD ↓ | HD ↓ | NC ↑ |
|---|---:|---:|---:|---:|---:|
| QEM | 39 | 22 | 2.67 | 11.32 | 0.900 |
| RoLoPM | 44 | 23 | 2.43 | 9.05 | 0.918 |
| PaCo + PolyFit | 13 (삼각분할 후 평균 39) | 22 | 1.72 | 4.13 | 0.934 |

표에서 QEM의 면 수와 PaCo 메시의 삼각분할 후 평균 면 수는 모두 39다. 이 비교에서 PaCo와 PolyFit 조합의 CD와 HD는 더 낮고 NC는 더 높았다. PaCo의 13면은 삼각분할 전 다각형 면 수다.

## 극좌표·합 풀링·반발 손실의 기여

표 6은 기본 구성에서 좌표 표현, 평면 프록시, 집계 방식을 각각 바꾼 결과다. 극좌표를 직교좌표로 바꾼 행에서 CD·HD가 가장 크게 증가했고 NC가 가장 크게 낮아졌다.

| 좌표 표현 | 평면 프록시 | 집계 | CD ↓ | HD ↓ | NC ↑ |
|---|---|---|---:|---:|---:|
| 직교좌표 | 사용 | 합 | 3.34 | 7.87 | 0.879 |
| 극좌표 | 미사용 | 해당 없음 | 2.45 | 6.49 | 0.916 |
| 극좌표 | 사용 | 평균 | 2.31 | 5.90 | 0.924 |
| 극좌표 | 사용 | 합 | 2.11 | 5.26 | 0.941 |

![직교좌표와 극좌표 표현이 생성한 평면 구조를 정답과 비교](/assets/img/posts/parametric-point-cloud-completion-for-polygonal/figure8.png){: w="700" }
_그림 8. 극좌표를 사용한 예시에서는 지면에 수직인 평면이 정답 구조에 더 가깝게 배치된다._

합 풀링이 보존하는 규모 정보는 같은 프록시 벡터가 한 평면에 여러 개 들어오는 경우로 설명할 수 있다. 식 (1)의 합은 그 벡터에 프록시 개수를 곱한 값이고, 평균은 개수와 관계없이 벡터 하나의 값이다. 저자들은 평균 풀링으로 바꾼 행의 성능 저하를 이런 집계 규모 정보의 손실로 해석했다.

표 7에서는 반발 항, 전체 CD 항, 법선 항 가운데 어느 하나를 빼도 세 형상 지표가 함께 악화됐다. 반발 항을 뺀 행의 변화 폭이 각 지표에서 가장 컸다. 평면별 CD를 유지한 조건에서도 평면 위 점의 분포를 제어하는 항이 메시 복원 결과에 영향을 줬다.

| 제외한 항 | CD ↓ | HD ↓ | NC ↑ |
|---|---:|---:|---:|
| 반발 손실 | 2.48 | 6.37 | 0.916 |
| 전체 CD | 2.45 | 6.15 | 0.918 |
| 평면 법선 손실 | 2.22 | 5.42 | 0.928 |
| 세 항 모두 사용 | 2.11 | 5.26 | 0.941 |

## 가우시안 잡음과 관측 평면이 정하는 적용 범위

가우시안 잡음(Gaussian noise) 실험에서는 초기 평면 구조를 유지하고, 물체의 대각선 길이를 기준으로 정한 잡음 수준마다 모델을 별도로 200 에폭 학습했다. 표 4에서 1.5%와 3.0% 조건의 결과는 가까웠다. 4.5%에서는 CD·HD·FR이 증가하고 NC가 낮아졌으며, 원문 그림 7의 복원 예시에서도 면 구조에 변화가 나타났다.

| 잡음 비율 | CD ↓ | HD ↓ | NC ↑ | FR ↓ |
|---|---:|---:|---:|---:|
| 0.0% | 2.11 | 5.26 | 0.941 | 0.48 |
| 1.5% | 2.29 | 5.07 | 0.925 | 0.44 |
| 3.0% | 2.32 | 5.06 | 0.925 | 0.48 |
| 4.5% | 3.75 | 7.97 | 0.872 | 0.65 |

PaCo의 계층 인코딩은 입력에서 관측한 평면으로 시작한다. 관측 점군에 평면 구조가 없으면 의미 있는 평면 프록시를 만들기 어려울 수 있다. 저자들은 어려운 가림 조건을 포함한 실험에서도 이 원인에 해당하는 실패를 관찰하지 않았다고 보고했다. 보충자료에는 실제 항공 LiDAR 점군으로 건물을 복원한 사례도 제시했다.

PaCo의 학습 목표는 다각형 표면 조립에 필요한 평면과 지지 영역을 복원하는 데 맞춰져 있다. 저자들은 개별 점의 분포가 목표인 일반 점군 완성에서 이 설계의 적용 범위가 제한되며, 비평면 형상을 가진 물체에서는 현재 구현이 실패할 수 있다고 설명한다. 구와 원기둥은 저자들이 제안한 확장 대상이다.
