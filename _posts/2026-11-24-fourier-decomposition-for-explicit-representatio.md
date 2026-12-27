---
title: "Fourier Decomposition for Explicit Representation of 3D Point Cloud Attributes"
seo_title: "점군 푸리에 분해 논문 리뷰: 색상 점군의 진폭과 위상 활용하기"
date: 2026-11-24 16:19:03 +0900
permalink: /posts/fourier-decomposition-for-explicit-representatio/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, fourier-transform, voxelization, style-transfer]
description: "색상 포인트 클라우드를 RGB와 점유 채널을 가진 복셀 격자로 바꾸고, 3차원 푸리에 변환의 진폭과 위상을 분류·스타일 전이·데이터 증강에 활용하는 방법을 살펴본다."
related: [tfdm-time-variant-frequency-based-point-cloud-di, point-voxel-cnn-for-efficient-3d-deep-learning, pointnet-deep-learning-on-point-sets-for-3d-clas, learning-for-3d-point-clouds-a-survey]
paper:
  authors: "Donghyun Kim, Hyunah Ko, Chanyoung Kim, Seong Jae Hwang"
  venue: "arXiv 2025"
  institutions: ["Yonsei University"]
  arxiv: "https://arxiv.org/abs/2503.10055v1"
---

## 점별 RGB 인코딩에서 RGB·점유 복셀 격자로

색상 포인트 클라우드(point cloud)의 각 점에는 3차원 좌표와 RGB 값이 들어 있다. XYZ와 RGB를 별도 인코더에 넣으면 두 속성을 따로 다룰 수 있다. 인코더가 각 점을 독립적으로 처리하는 경우에는 여러 점에 걸친 색 패턴을 포착하기 어렵다. PointNet은 점별 특징을 대칭적으로 집계해 전역 특징을 만들고, PointNet++은 점을 계층적으로 묶어 이웃의 구조도 반영한다. 이 논문은 색상과 기하를 별도로 처리하면서 여러 위치의 정보를 함께 쓰기 위해 3차원 푸리에 변환을 도입한다. 2D 영상에서는 FACT가 진폭 스펙트럼을 보간했고, FDA는 저주파 진폭을 교환해 영상의 외관을 조절했다. 논문은 이러한 주파수 영역 연산을 3D 점 집합에 적용하기 위해 점들을 규칙적인 격자에 배치한다.

입력은 $n$개 점의 XYZ와 RGB를 담은 $n\times 6$ 배열이다. 복셀화(voxelization)에서는 축별 좌표 최솟값과 최댓값으로 격자의 범위를 정하고, 한 복셀에 최대 한 점이 들어가도록 복셀 크기 $v$를 충분히 작게 잡는다. 식 (1)은 각 축의 좌표 범위를 $v$로 나누어 격자의 너비, 높이, 깊이 $W,H,D$를 계산한다.

$$
(W,H,D)=
\left(
\frac{x_{\max}-x_{\min}}{v},
\frac{y_{\max}-y_{\min}}{v},
\frac{z_{\max}-z_{\min}}{v}
\right).
$$

격자에는 RGB와 함께 점유(occupancy) 채널 $\pi$를 둔다. 점이 있는 복셀에는 $\pi=1$, 빈 복셀에는 $\pi=0$을 기록해 $W\times H\times D\times 4$ 배열을 만든다. 이진 점유값은 같은 복셀에 들어간 점의 개수를 구별할 수 없다. 좌표를 실제 인덱스로 옮길 때는 선택한 $v$에서 점이 한 칸에 겹치는지, 축별 최댓값에 놓인 점이 격자에 포함되는지 확인해야 한다.

## 진폭과 위상을 교환하면 색상과 형상이 어떻게 달라지는가

부록 A의 식 (8)은 세 공간 축에 대한 이산 푸리에 변환(discrete Fourier transform, DFT)이다. $f(x,y,z)$는 한 채널의 복셀 값이다. $x,y,z$는 길이가 각각 $N,M,L$인 격자의 정수 인덱스이고, $k,l,m$은 각 축에 대응하는 주파수 인덱스다.

$$
F(k,l,m)=
\sum_{x=0}^{N-1}\sum_{y=0}^{M-1}\sum_{z=0}^{L-1}
f(x,y,z)\exp\!\left[
-2\pi\mathrm{i}
\left(\frac{kx}{N}+\frac{ly}{M}+\frac{mz}{L}\right)
\right].
$$

주파수 계수 하나는 전체 격자의 값에 위치별 복소 가중치를 곱해 합한 결과다. 식 (9)의 진폭(amplitude) $|F(k,l,m)|$는 해당 계수의 크기이고, 식 (10)의 위상(phase) $\arg F(k,l,m)$는 복소 평면에서 그 계수의 각도다. R, G, B, $\pi$를 채널별로 변환하면 진폭 $\mathcal A$와 위상 $\mathcal P$가 각각 $W\times H\times D\times 4$ 형태로 나온다. 인코더가 주파수 격자의 일부에 합성곱을 적용할 때도, 그 범위에 들어가는 계수는 각각 공간 격자 전체의 값을 합산해 얻은 것이다.

식 (8)에서 위치에 따른 위상 변화를 유도할 수 있다. 고정된 복셀 격자에서 $x$축으로 $\Delta$칸 원형 이동한 배열을 $f_\Delta(x,y,z)=f((x-\Delta)\bmod N,y,z)$로 두고 합의 인덱스를 치환하면 $F_\Delta(k,l,m)=e^{-2\pi\mathrm{i}k\Delta/N}F(k,l,m)$이 된다. 곱해진 인자의 절댓값이 1이므로 진폭은 유지되고, 0이 아닌 계수의 위상은 $-2\pi k\Delta/N$만큼 변한다. 위상은 $2\pi$를 주기로 같은 각도를 나타낸다. 한편 입력 점유 채널에서는 $k=l=m=0$일 때 지수항이 모두 1이므로 영주파수 진폭이 점유 복셀 수와 같다. 진폭 배열에는 RGB 채널의 주파수 성분과 함께 점유 정보도 들어 있다.

복원할 때는 같은 주파수 칸의 진폭 $a$와 위상 $\phi$를 $ae^{\mathrm{i}\phi}$로 결합하고 역 DFT로 복셀 값을 얻는다. 원래 짝을 사용하면 복셀화된 입력이 복원된다. 서로 다른 입력에서 가져온 성분을 결합하면 복원 격자에 잡음이 생길 수 있다. 논문은 RGB와 함께 복원한 점유값에 임계값을 적용해 출력 점을 생성할 복셀을 고르고, 해당 복셀의 RGB를 사용한다.

![RGB와 점유 채널의 3차원 푸리에 분해 및 복원](/assets/img/posts/fourier-decomposition-for-explicit-representatio/figure2.jpg){: w="700" }
_그림 2. 복셀화와 채널별 푸리에 분해(a), 역변환 후 점유값에 따른 복셀 선택(b)._

식 (2)는 두 입력 점 집합 $\mathbf P_i$를 각각 $(\mathcal A_i,\mathcal P_i)=\mathcal F(\mathbf P_i)$로 분해한다. $\mathcal F$는 복셀화와 푸리에 분해를 포함하며, $\mathcal F^{-1}$은 논문의 점 집합 복원 절차를 가리킨다. 식 (3)은 진폭을, 식 (4)는 위상을 상대 입력의 성분으로 바꾼다. 두 식에서 $i\in\{1,2\}$이며 $3-i$가 상대 입력을 가리킨다.

$$
\begin{aligned}
\mathbf P_i^{\mathrm{AmpSwap}}
&=\mathcal F^{-1}(\mathcal A_{3-i},\mathcal P_i),\\
\mathbf P_i^{\mathrm{PhaSwap}}
&=\mathcal F^{-1}(\mathcal A_i,\mathcal P_{3-i}).
\end{aligned}
$$

원소별로 성분을 결합하려면 두 배열의 축 크기와 채널 순서가 맞고, 같은 인덱스가 서로 대응하는 주파수 칸을 가리켜야 한다. 그림 3의 진폭 교환에서는 원래 형상에 상대 입력의 색상 특성이 나타난다. 위상 교환에서는 원래 색상 특성이 남으면서 형상이 상대 입력을 닮는다. 논문은 이 관찰을 바탕으로 분류 모델의 색상 분기에 진폭을, 기하 분기에 위상을 넣는다.

![오토바이와 의자의 진폭 교환 및 자동차와 헤드폰의 위상 교환](/assets/img/posts/fourier-decomposition-for-explicit-representatio/figure3.jpg){: w="800" }
_그림 3. 오토바이와 의자의 진폭 교환(a), 자동차와 헤드폰의 위상 교환(b)._

## 진폭과 위상의 128차원 특징을 결합하는 분류기

분류 모델은 식 (11)처럼 진폭을 색상 인코더 $\mathcal E_{\mathrm{col}}$에 넣어 $\mathbf f_{\mathrm{col}}$을, 위상을 기하 인코더 $\mathcal E_{\mathrm{geo}}$에 넣어 $\mathbf f_{\mathrm{geo}}$를 얻는다. 두 인코더는 같은 구조를 따르며, 각각 커널 크기가 5 또는 7인 3D 합성곱층 6개, 음수 입력에 대한 기울기가 0.1인 Leaky ReLU, 3D 최대 풀링(max pooling) 3개를 사용한다. 마지막 완전연결층은 각 분기의 특징 맵을 128차원 벡터로 바꾼다.

식 (12)는 두 벡터를 특징 축에서 이어 붙여 256차원 $\mathbf f_{\mathrm{concat}}$을 만든다. 식 (13)의 융합 모듈 $\mathcal M_{\mathrm{fus}}$는 이 벡터를 받아 128차원 중간 표현을 거쳐 DensePoint의 16개 클래스에 대한 로짓(logit)을 출력한다. 두 인코더와 분류 헤드는 식 (15)의 교차 엔트로피(cross-entropy)로 함께 학습한다.

$$
\mathcal L_{\mathrm{CE}}
= -\sum_{c=1}^{C} y_c
\log \frac{\exp(z_c)}{\sum_{j=1}^{C}\exp(z_j)}.
$$

$z_c$는 클래스 $c$의 로짓이고, $y_c$는 정답 클래스에서만 1인 지시값이다. 분수는 $C$개 로짓에 대한 소프트맥스 확률이다. 합에는 정답 항만 남으므로, 손실은 모델이 정답 클래스에 높은 확률을 부여할수록 작아진다.

DensePoint는 16개 클래스에 속한 색상 포인트 클라우드 10,454개로 구성된다. 저자들은 공식 학습·테스트 분할을 사용했다. 학습 분할에서는 테이블과 의자처럼 표본이 많은 클래스에서 각각 300개를 무작위로 뽑았고, 모든 포인트 클라우드를 $[-1,1]$ 범위로 정규화했다. 실험에는 NVIDIA RTX A6000 한 대를 사용했다. 분류 모델은 배치 크기 64, 초기 학습률 0.001로 Adam을 사용해 100에폭 학습했다.

표 1에서 제안 모델은 전체 정확도(OA)와 클래스별 정확도의 평균(mAcc) 모두 가장 높았다. OA는 비교군에서 가장 높은 DGCNN보다 0.17%p, mAcc는 비교군에서 가장 높은 PointNet보다 0.07%p 높았다.

| 모델 | OA (%) ↑ | mAcc (%) ↑ | 파라미터 수 (백만) |
|---|---:|---:|---:|
| PointNet | 97.97 | 97.85 | 3.47 |
| PointNet++ | 97.54 | 97.28 | 1.48 |
| DGCNN | 98.26 | 97.56 | 1.82 |
| PointConv | 97.54 | 96.01 | 19.56 |
| CurveNet | 97.40 | 96.48 | 2.14 |
| PointTransformer | 96.46 | 95.91 | 9.58 |
| PointMLP | 97.25 | 95.82 | 13.23 |
| 제안 모델 | **98.43** | **97.92** | 3.46 |

논문은 위상 분기의 $\mathbf f_{\mathrm{geo}}$와 XYZ를 PointNet 인코더에 넣어 얻은 $\mathbf f_{\mathrm{xyz}}$를 t-SNE로 시각화했다. 위상 분기의 특징에서 클래스별 군집이 더 뚜렷했다. 입력 표현과 인코더 구조가 함께 달라지므로, 관찰된 차이는 두 특징 추출 경로 전체를 비교한 결과로 해석해야 한다.

![위상 분기 특징과 XYZ 기반 PointNet 특징의 t-SNE 비교](/assets/img/posts/fourier-decomposition-for-explicit-representatio/figure8.png){: w="700" }
_그림 8. 위상 분기의 특징(a)과 XYZ를 PointNet으로 인코딩한 특징(b)의 t-SNE 분포._

## 콘텐츠 위상을 고정하고 스타일 진폭을 최적화한다

콘텐츠와 스타일 포인트 클라우드의 구조나 색상이 크게 다르면 단순 진폭 교환으로는 스타일 전이 품질을 확보하기 어려웠다. 논문은 출력 위상 $\mathcal P_{\mathrm{stylized}}$을 콘텐츠 위상 $\mathcal P_{\mathrm{content}}$으로 고정하고, 식 (5)의 선형 보간값에서 출력 진폭의 반복 최적화를 시작한다. $\gamma$가 커질수록 초기 진폭에서 스타일 입력의 비중이 커진다.

$$
\mathcal A_{\mathrm{stylized}}
=(1-\gamma)\mathcal A_{\mathrm{content}}
+\gamma\mathcal A_{\mathrm{style}}.
$$

최적화에는 색상 인코더의 $l$번째 층에서 얻는 특징 맵 $\mathcal E_{\mathrm{col}}^l$을 사용한다. 식 (6)은 현재 출력 진폭의 특징이 콘텐츠 쪽에서 얼마나 벗어났는지, 식 (7)은 스타일 쪽에서 얼마나 벗어났는지를 계산한다. 두 항 모두 $l\in\{2,4,7,8\}$의 특징 맵 차이에 제곱 노름을 적용해 합산한다.

$$
\begin{aligned}
L_{\mathrm{content}}
&=\sum_{l\in\{2,4,7,8\}}
\left\|
\mathcal E_{\mathrm{col}}^l(\mathcal A_{\mathrm{content}})
-\mathcal E_{\mathrm{col}}^l(\mathcal A_{\mathrm{stylized}})
\right\|^2,\\
L_{\mathrm{style}}
&=\sum_{l\in\{2,4,7,8\}}
\left\|
\mathcal E_{\mathrm{col}}^l(\mathcal A_{\mathrm{style}})
-\mathcal E_{\mathrm{col}}^l(\mathcal A_{\mathrm{stylized}})
\right\|^2.
\end{aligned}
$$

두 항을 $L_{\mathrm{amp}}=L_{\mathrm{content}}+\alpha L_{\mathrm{style}}$로 결합한다. $\alpha$는 출력 진폭을 갱신할 때 스타일 특징에 맞추는 항의 가중치다. 저자들은 $\gamma=1$로 두어 스타일 진폭에서 시작했고, $\alpha=10$을 적용한 손실로 진폭을 5,000회 갱신했다. 이때 최적화에는 초기 학습률 0.01의 Adam을 사용했다. 이후 갱신된 진폭과 콘텐츠 위상을 결합해 포인트 클라우드를 복원한다. 부록의 그림 14에서는 $\alpha$와 $\gamma$를 함께 높였을 때 스타일 입력의 색상 특성이 더 강하게 나타났다.

저자들은 표준화된 평가 지표의 부재를 이유로 스타일 전이를 정성적으로 평가했다. 그림 6의 예시에서는 콘텐츠의 형상이 유지되면서 스타일 입력의 색상 특성이 옮겨갔다. 부록의 PSNet 비교에서도 저자들은 제안법이 예시의 색 패턴을 더 잘 보존했다고 평가했다.

![스타일 포인트 클라우드의 색상 특성을 옮긴 결과](/assets/img/posts/fourier-decomposition-for-explicit-representatio/figure6.jpg){: w="700" }
_그림 6. 왼쪽에 콘텐츠 포인트 클라우드, 위쪽에 스타일 포인트 클라우드를 배치한 교차 비교._

2D 이미지를 스타일 입력으로 사용할 때는 먼저 콘텐츠 복셀 격자의 너비 $W$와 높이 $H$에 맞게 이미지 크기를 조정한다. 그 배열을 깊이 $D$ 방향으로 반복해 3D 격자 형태로 만든 뒤, 푸리에 분해에서 얻은 진폭을 $\mathcal A_{\mathrm{style}}$로 사용한다.

![2D 이미지의 색상 특성을 포인트 클라우드로 옮긴 결과](/assets/img/posts/fourier-decomposition-for-explicit-representatio/figure7.jpg){: w="700" }
_그림 7. 왼쪽의 콘텐츠 포인트 클라우드에 위쪽 이미지의 스타일을 적용한 결과._

콘텐츠 위상을 고정해도 점유 채널의 진폭이 달라지면 역변환 후 점유값이 달라질 수 있다. 이 값에 적용하는 임계값이 출력 점을 생성할 복셀을 결정한다. 그림 9에서 낮은 임계값은 잡음을 남겼고, 지나치게 높은 임계값에서는 형상을 이루는 점까지 사라졌다. 저자들은 이 비교를 바탕으로 스타일 전이 실험에서 임계값을 0.5로 설정했다.

![점유 임계값에 따른 잔류 잡음과 점 손실 비교](/assets/img/posts/fourier-decomposition-for-explicit-representatio/figure9.png){: w="700" }
_그림 9. 점유 임계값을 0.0에서 0.8까지 높였을 때의 복원 결과._

## 진폭 교환 증강에서 갈린 두 정확도 지표

분류용 증강은 식 (3)의 진폭 교환을 재사용한다. 학습 입력의 위상을 유지하면서 다른 포인트 클라우드의 진폭을 넣고 복원해 색상 변형을 만든다. 표 2에서 이 증강을 적용하면 네 모델 모두 OA가 올랐다. mAcc는 세 모델에서 올랐고, PointTransformer에서는 95.91%에서 95.89%로 0.02%p 내렸다.

| 모델 | 진폭 교환 증강 | OA (%) ↑ | mAcc (%) ↑ |
|---|:---:|---:|---:|
| CurveNet | 미적용 | 97.40 | 96.48 |
| CurveNet | 적용 | 98.31 | 97.25 |
| PointTransformer | 미적용 | 96.46 | 95.91 |
| PointTransformer | 적용 | 97.08 | 95.89 |
| PointMLP | 미적용 | 97.25 | 95.82 |
| PointMLP | 적용 | 97.92 | 96.41 |
| 제안 모델 | 미적용 | 98.43 | 97.92 |
| 제안 모델 | 적용 | 98.56 | 98.07 |

## 복셀 크기가 미세 구조와 배열 크기를 함께 좌우한다

저자들은 부록 D.1에서 복셀이 크면 미세 구조가 사라질 수 있고, 인코더의 3D 합성곱에는 상대적으로 높은 연산 비용이 든다고 설명한다. 좌표 범위를 고정하고 식 (1)의 크기 비율을 그대로 적용하면 $v$를 절반으로 줄일 때 각 축 길이는 두 배가 되고, $WHD$는 여덟 배가 된다. 채널 수가 같으므로 복셀 배열과 주파수 배열의 원소 수도 여덟 배가 된다. 입력 배열의 저장 공간을 가늠하려면 표 1의 파라미터 수와 별도로 복셀 격자의 해상도를 살펴야 한다.

분류와 증강의 정량 결과는 DensePoint에서 나왔으며, 2D 이미지의 스타일을 3D로 옮기는 효과는 시각 예시로 평가했다. 저자들은 부록 D.2에서 색상 포인트 클라우드 데이터셋이 부족하다는 점을 들어 생성과 부품 분할(part segmentation)을 후속 과제로 남겼다.
