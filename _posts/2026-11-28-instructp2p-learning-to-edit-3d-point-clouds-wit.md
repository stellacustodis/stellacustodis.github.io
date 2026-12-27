---
title: "InstructP2P: Learning to Edit 3D Point Clouds with Text Instructions"
seo_title: "InstructP2P 논문 리뷰: 텍스트 지시로 3D 점군 편집하기"
date: 2026-11-28 22:10:39 +0900
permalink: /posts/instructp2p-learning-to-edit-3d-point-clouds-wit/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, diffusion, 3d-editing, instruction-following]
description: "InstructP2P는 Point-E에 원본 점군을 조건으로 추가해 자연어 지시를 따르는 색상·형상 편집 모델을 학습한다. 편집 데이터 생성, 형상 점군의 대응 정합, DDIM 역변환과의 비교를 살펴본다."
related: [instructpix2pix, ddim]
paper:
  authors: "Jiale Xu, Xintao Wang, Yan-Pei Cao, Weihao Cheng, Ying Shan, Shenghua Gao"
  venue: "arXiv 2023"
  institutions: ["Tencent", "ShanghaiTech University", "Shanghai Engineering Research Center of Intelligent Vision and Imaging", "Shanghai Engineering Research Center of Energy Efficient and Custom AI IC"]
  arxiv: "https://arxiv.org/abs/2306.07154v1"
---

## Point-E의 텍스트 조건에 원본 점군을 더한다

의자 다리를 금색으로 바꾸거나 팔걸이를 추가하려면 모델은 지시가 가리키는 부위와 원본에서 유지할 부분을 함께 파악해야 한다. InstructP2P는 컬러 점군(point cloud)을 생성하는 Point-E에 원본 점군을 조건으로 추가하고, 편집 전후의 점군과 자연어 지시를 묶어 미세조정한다. 형상 편집용 점군 쌍은 학습 전에 점의 순서를 맞춘다. 두 표면에서 점을 따로 뽑을 때 생기는 임의의 대응이 모델이 학습할 점 이동량에 영향을 주기 때문이다.

[CLIP](/posts/transferable-visual-models-from-natural-language/) 기반 메시(mesh) 편집은 여러 시점에서 렌더링한 이미지와 목표 문장의 유사도를 높이도록 정점 위치나 색을 반복 최적화한다. 논문은 이 방식이 단순한 정점 변형과 색 변화에 머무를 수 있으며 요청마다 최적화 비용이 든다고 설명한다. ChangeIt3D는 형상 인코더와 언어 비교 모듈을 먼저 학습하고, 그다음 잠재 공간에서 지시를 충족하는 최소 변경을 학습한다. 논문의 기능 비교는 편집 유형, 학습 방식, 적용 범주를 기준으로 한다.

_표 4. 논문이 제시한 ChangeIt3D와 InstructP2P의 기능 비교._

| 방법 | 색상 편집 | 형상 편집 | 종단 간 학습 | 적용 범주 |
|---|---|---|---|---|
| ChangeIt3D | 미지원 | 지원 | 아니요 | 제한적 |
| InstructP2P | 지원 | 지원 | 예 | 폭넓음 |

[InstructPix2Pix](/posts/instructpix2pix/)는 [Prompt-to-Prompt](/posts/prompt-to-prompt-image-editing-with-cross-attent/)로 만든 편집 전후의 이미지 쌍과 지시문을 사용해 사전학습된 이미지 생성기를 편집기로 바꾼다. InstructP2P는 이 학습 방식을 3D에 적용한다. 편집 부위와 변경 내용을 지정할 수 있도록 부품 주석과 형상 프로그램으로 점군 쌍을 만들고, 수백만 개의 3D 모델로 학습한 Point-E에서 CLIP 텍스트 임베딩을 조건으로 받는 `40M-textvec` 체크포인트를 가져온다.

## 부품 주석과 형상 파라미터로 만드는 편집 쌍

학습 예제는 원본 점군 $P$, 목표 점군 $P'$, 편집 지시문 $\tau$의 삼중항이다. $P$와 $P'$는 모두 $\mathbb R^{N\times6}$에 속한다. 각 행은 점 하나이며, 6개 성분은 XYZ 좌표와 RGB 값이다.

| 편집 유형 | 목표 점군을 만드는 방법 | 지시문을 만드는 기준 |
|---|---|---|
| 색상 | PartNet의 첫 번째 계층 부품 주석을 사용한다. 부품마다 원본에서 해당 부품의 RGB만 무작위로 고른 색으로 바꾼 목표를 만든다. 좌표와 점 순서는 유지한다. | 부품 이름과 새 색을 템플릿에 넣는다. |
| 형상 | GeoCode의 의자·꽃병·탁자 프로그램에 무작위 파라미터를 넣어 원본 메시를 만들고, 파라미터를 하나씩 바꿔 각각의 목표 메시를 만든다. 두 메시의 표면에서 각각 $N$점을 균일하게 샘플링하고 기본 RGB $(0.5,0.5,0.5)$를 부여한다. | 파라미터별 증가·감소 지시를 준비하고, 원래 값과 변경한 값을 비교해 문장을 고른다. |

의자의 `seat_pos`는 좌판 높이, 꽃병의 `body_profile_blend`는 몸체의 둥근 정도, 탁자의 `table_top_thickness`는 상판 두께를 조절한다. 목표 메시를 만들 때 바꾼 파라미터가 하나이므로, 좌판 높이를 올리는 식의 조작을 대응하는 지시문에 연결할 수 있다.

논문은 이 절차로 색상 편집 98,763쌍과 형상 편집 80,270쌍을 만들었다. 같은 점군 쌍에 여러 표현을 연결하기 위해 ChatGPT에 템플릿 지시문마다 의미를 유지한 문장 세 개를 요청했다. 저자들은 API 호출 비용을 줄이기 위해 한 번에 지시문 40개를 보냈다. 응답 형식은 입력 인덱스를 키로, 다시 쓴 문장 목록을 값으로 갖는 JSON 객체였다.

![편집 쌍 생성, 지시문 다양화, 학습된 모델의 색상·형상 편집 예시](/assets/img/posts/instructp2p-learning-to-edit-3d-point-clouds-wit/figure2.jpg){: w="700" }
_그림 2. 가방과 탁자의 편집 예제를 만들고, 같은 편집을 여러 문장으로 표현한다. 오른쪽은 의자 다리의 색과 의자의 높이를 각각 바꾼 결과다._

## 형상 편집 쌍의 강체 정합과 점 순서 재배열

학습 시 모델은 노이즈를 섞은 목표 점군과 원본 점군을 같은 행끼리 이어 붙인다. 입력 점 토큰의 순서가 출력 순서에도 이어지므로 두 점군의 행 대응이 중요하다. 색상 편집 쌍은 원본의 RGB만 바꿔 만들기 때문에 두 점군의 행 순서가 맞는다. 형상 편집 쌍은 서로 다른 메시 표면에서 점을 따로 뽑으므로 같은 인덱스에 놓인 두 점이 서로 다른 부위에 속할 수 있다.

논문은 반복 최근접점(iterative closest point, ICP) 정합으로 구한 $\mathrm{SE}(3)$ 강체 변환을 목표 점군에 적용해 전체 자세를 맞춘다. 그다음 원본의 $j$번째 위치 $p_j$와 정합된 목표 위치 $f(p_j)$ 사이의 제곱 거리를 합산하고, 이 합이 최소가 되는 전단사 $f$를 구한다.

$$
f=\operatorname*{arg\,min}_{f\,\text{전단사}}
\sum_{j=1}^{N}\left\|p_j-f(p_j)\right\|_2^2.
\tag{4}
$$

각 원본·목표 점의 XYZ 제곱 거리를 비용으로 두면 선형합 할당(linear sum assignment) 문제로 풀 수 있다. 전단사 제약은 각 목표 점이 정확히 한 번 배정되도록 한다. 논문은 이 할당에 SciPy를 사용한다. 배정 결과로 목표를 원본 행 순서에 맞출 때 좌표와 RGB에 같은 순열을 적용한다.

```text
aligned_xyz ← apply the target-to-source ICP transform to target_xyz
cost[j, k] ← squared Euclidean distance(source_xyz[j], aligned_xyz[k])
target_index[j] ← target row matched to source row j by minimum-cost assignment
ordered_target[j] ← (aligned_xyz[target_index[j]], target_rgb[target_index[j]])
```

강체 변환을 적용한 뒤의 재배열은 목표 점의 위치를 그대로 두면서 대응점 거리의 제곱합을 최소화한다. 저자들은 이동량이 작은 대응을 사용하면 지시에 따른 점 변위를 학습하기 쉬워진다고 설명한다.

![점군 정합 전후의 원본·목표 점 대응](/assets/img/posts/instructp2p-learning-to-edit-3d-point-clouds-wit/figure9.jpg){: w="700" }
_그림 9. 파란색은 원본 점군, 빨간색은 목표 점군이다. 높이 변경과 팔걸이 제거 예제에서 왼쪽은 정합 전, 오른쪽은 정합 후의 대응을 초록색 선으로 표시한다._

## 원본 점군과 지시문을 조건으로 목표의 노이즈를 예측한다

확산 시간 인덱스는 $t\in\{1,\ldots,T\}$, 편집 지시문은 $\tau$로 표기한다. 분산 스케줄 $0<\beta_1<\cdots<\beta_T<1$에 대한 순방향 확산의 한 단계는 다음과 같다.

$$
q(x_t\mid x_{t-1})=\mathcal N\!\left(x_t;\sqrt{1-\beta_t}\,x_{t-1},\,\beta_t\mathbf I\right).
$$

전이의 평균은 이전 상태 $x_{t-1}$에 $\sqrt{1-\beta_t}$를 곱한 값이고, 공분산은 단위행렬 $\mathbf I$에 $\beta_t$를 곱한 값이다. $\alpha_t=1-\beta_t$, $\bar\alpha_t=\prod_{i=1}^{t}\alpha_i$로 두면 표준 가우시안 노이즈 $\epsilon_t$를 뽑아 원본 데이터 $x_0$에서 원하는 시점의 입력 $x_t$를 바로 계산할 수 있다.

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon_t.
$$

$\bar\alpha_t$가 작아질수록 $x_0$에 곱하는 계수는 작아지고 노이즈에 곱하는 계수는 커진다. 다음 식에서 $\epsilon_\theta$는 노이즈를 예측하는 네트워크이고, 실제로 섞은 $\epsilon_t$가 학습 목표다. 원문의 식 (1)은 위에서 정의한 $x_t$를 쓰면 다음과 같이 정리된다.

$$
\mathcal L
=\mathbb E_{x_0,t,\epsilon_t}
\left\|\epsilon_t-\epsilon_\theta(x_t;t)\right\|_2^2.
\tag{1}
$$

조건부 확산은 같은 노이즈 예측에 조건 $y$를 추가한다. Point-E의 `40M-textvec`에서는 $y$가 텍스트의 CLIP 임베딩이다.

$$
\mathcal L
=\mathbb E_{x_0,t,\epsilon_t,y}
\left\|\epsilon_t-\epsilon_\theta(x_t;t,y)\right\|_2^2.
\tag{2}
$$

InstructP2P에서 노이즈를 섞기 전의 데이터 $x_0$는 편집된 목표 $P'$다. 형상 편집 예제에서는 정합과 재배열을 거친 목표를 사용한다. 조건으로 들어가는 원본 $P$는 유지할 외형의 정보를 제공하며, CLIP 텍스트 인코더 $E_T$로 얻은 $E_T(\tau)$는 요청한 변경을 전달한다.

$$
\mathcal L
=\mathbb E_{P',t,\epsilon_t,\tau,P}
\left\|
\epsilon_t-
\epsilon_\theta\!\left(
\sqrt{\bar\alpha_t}\,P'+
\sqrt{1-\bar\alpha_t}\,\epsilon_t;
t,E_T(\tau),P
\right)
\right\|_2^2.
\tag{3}
$$

식 (3)은 목표 점군에 섞은 노이즈의 예측 오차를 줄인다. 편집할 부위를 지정하는 신호는 학습 쌍에 들어 있다. 예를 들어 PartNet 색상 학습 쌍에서 목표 점군은 지시가 가리키는 부품에 새 RGB 값을 담고 나머지 부품에는 원본 값을 담는다.

모델은 $x_t$와 $P$를 **채널 축**으로 연결해 $N\times12$ 입력을 만든다. 입력 선형층이 각 행을 $D$차원으로 투영하므로 트랜스포머에 들어가는 점 토큰은 $N$개다. 확산 시점과 768차원 CLIP 텍스트 임베딩은 각각 별도의 선형층을 거쳐 토큰 하나씩으로 들어간다.

기존 입력 채널의 가중치는 Point-E에서 가져오고, 새로 추가한 원본 점군 채널 6개의 가중치는 0으로 초기화한다. 선형 투영을 채널별로 나눠 쓰면 원본 점군의 $j$번째 행이 더하는 항은 $W_P P_{j,:}^{\mathsf T}$이고 $W_P\in\mathbb R^{D\times6}$이다. 초기에는 이 항이 0이므로 같은 $x_t$에 대한 점 토큰 투영은 사전학습된 체크포인트와 같다.

저자들은 XYZ와 RGB를 $[-1,1]$로 정규화하고, Point-E 학습률의 10분의 1인 $10^{-5}$를 사용했다. 배치 크기 64로 200,000스텝을 학습하는 데 NVIDIA A100 두 대에서 약 48시간이 걸렸다. 추론에서는 원본 점군과 편집 지시문을 조건으로 가우시안 노이즈를 단계적으로 제거한다. 논문의 비교 실험에서는 InstructP2P로 64스텝을 샘플링했다.

## DDIM 역변환 강도에 따른 편집과 원본 보존

논문의 비교 기준선은 원본 점군과 원본·목표 캡션을 받는다. 예를 들어 등받이 색을 빨갛게 바꾸려면 원본 캡션에 의자를, 목표 캡션에 빨간 등받이가 달린 의자를 기술한다. 먼저 원본 캡션을 조건으로 [DDIM](/posts/ddim/) 역변환(inversion)을 실행하고, 그 결과를 목표 캡션으로 디노이징한다. 기본 DDIM 스텝 수는 64다. 역변환 강도 $s\in(0,1]$는 역변환을 얼마나 진행할지 정한다. $s=1.0$이면 역변환을 끝까지 진행하고, 더 작은 값에서는 중간 노이즈 수준에서 디노이징을 시작한다.

정성 비교에서 높은 강도는 원본 형상을 크게 바꾸기도 했고, 낮은 강도에서는 요청한 변화가 거의 나타나지 않는 사례가 많았다. 기준선으로도 팔걸이를 제거한 사례가 있었으며, 저자들은 해당 비교에서 InstructP2P가 편집 지시와 관계없는 형상 세부를 더 잘 유지했다고 보고했다.

![InstructP2P와 세 가지 DDIM 역변환 강도의 편집 결과](/assets/img/posts/instructp2p-learning-to-edit-3d-point-clouds-wit/figure4.jpg){: w="800" }
_그림 4. 왼쪽은 좌판과 조명 받침대 등의 색상 편집, 오른쪽은 화면 폭과 팔걸이 등의 형상 편집이다._

저자들은 학습 데이터와 같은 절차로 색상과 형상 테스트 세트를 수동으로 만들었다. 각 테스트 세트에는 편집 삼중항 100개가 들어 있다. DDIM 기준선에 사용할 원본·목표 캡션도 별도로 작성했다. 형상은 생성 결과와 목표 점군의 XYZ를 2,048점으로 평가한 Chamfer-$L_1$ 거리로 비교한다. 색상은 생성 결과와 목표 점군을 앞의 정합·할당 절차로 대응시킨 뒤 RGB 평균제곱오차(MSE)를 계산한다. 각 예제의 목표 점군은 모든 방법에 공통으로 적용한 참조다. 한 지시를 충족하는 형상은 여럿일 수 있으므로 두 지표는 이 참조에 얼마나 가까웠는지를 보여준다.

_표 1. 형상 편집의 Chamfer-$L_1$ 거리와 색상 편집의 RGB MSE._

| 지표 | DDIM 역변환 $s=1.0$ | DDIM 역변환 $s=0.75$ | DDIM 역변환 $s=0.5$ | InstructP2P |
|---|---:|---:|---:|---:|
| Chamfer-$L_1$ ($\times10^{-2}$, 낮을수록 좋음) | 9.72 | 6.12 | 10.16 | **4.09** |
| RGB MSE ($\times10^{-2}$, 낮을수록 좋음) | 59.73 | 99.71 | 89.75 | **3.28** |

InstructP2P는 두 지표 모두 비교한 기준선의 세 강도보다 낮은 오차를 기록했다. 기준선에서는 형상 오차가 $s=0.75$, 색상 오차가 $s=1.0$일 때 가장 작았다. 형상 오차가 가장 컸던 $s=0.5$에 대해 저자들은 편집이 거의 일어나지 않고 원본을 재구성하는 경향을 지목했다.

## 지시문 다양화, 공동 학습, Point-E 체크포인트의 효과

| 바꾼 조건 | 논문이 보고한 관찰 |
|---|---|
| 템플릿 지시문만 사용 | 템플릿을 따르는 지시에서는 편집이 나타났다. 자유 형식의 지시에서는 ChatGPT로 표현을 다양화해 학습한 모델이 요청한 편집을 더 일관되게 생성했다. |
| 색상과 형상 데이터를 따로 학습 | 그림 6(b)에서 색상만 학습한 모델은 팔걸이를 제거하지 못했고, 형상만 학습한 모델은 조명 받침대를 분홍색으로 바꾸지 못했다. 두 데이터를 함께 학습한 모델은 두 유형의 편집을 처리했다. |
| `40M-imagevec`, `40M`, `300M`에서 미세조정 | 각 체크포인트에서도 학습 데이터의 편집 예제를 잘 맞췄으나, 학습에 쓰이지 않은 형상에서는 `40M-textvec`에서 시작한 모델보다 일반화가 약했다. |

`40M-imagevec`은 렌더링 이미지의 CLIP 임베딩을, `40M`과 `300M`은 CLIP ViT 이미지 인코더의 격자 특징을 조건으로 사전학습됐다. 저자들은 이 모델들을 편집 지시문의 CLIP 텍스트 임베딩으로 미세조정할 때 이미지와 텍스트 조건의 차이가 일반화에 영향을 줬을 가능성을 제시한다.

![지시문 표현, 단일 유형 학습, Point-E 초기 체크포인트별 미세조정 비교](/assets/img/posts/instructp2p-learning-to-edit-3d-point-clouds-wit/figure6.jpg){: w="800" }
_그림 6. (a)의 빨간 글씨는 템플릿 지시, 파란 글씨는 자유 형식 지시다. (b)는 편집 유형별 단독 학습 결과, (c)는 Point-E 체크포인트별로 미세조정한 자동차 바퀴 색 편집 결과다._

## 미학습 범주와 실측 점군 편집에서 남는 제약

논문은 편집 학습 데이터에 없던 자동차·비행기·코기를 편집한 결과를 제시한다. 부록에는 배의 돛을 편집한 예와 의자 실측 스캔 한 건에 색상·형상 지시 다섯 가지를 각각 적용한 예가 실려 있다. 일반화에 대한 근거는 이 객체와 지시에 대한 정성 사례다.

![자동차, 비행기, 코기의 편집 결과](/assets/img/posts/instructp2p-learning-to-edit-3d-point-clouds-wit/figure5.jpg){: w="800" }
_그림 5. 자동차의 폭과 바퀴 색을 각각 바꾸고, 비행기의 날개를 늘리며, 코기의 귀를 갈색으로 바꾼 사례다._

연속 편집에서는 앞 단계의 출력이 다음 단계의 원본이 된다. 논문의 의자 예제에서는 등받이 모양, 다리 색, 전체 높이를 차례로 바꾼 뒤 팔걸이를 추가하고 하늘색으로 칠한다. 그림 1에서는 마지막 단계에서도 앞서 바꾼 등받이 모양과 다리 색이 남아 있다.

입력과 출력에 각각 $N$개의 점을 쓰는 구조이므로 팔걸이를 추가하거나 제거하는 변화도 고정된 점 개수 안에서 표현해야 한다. 저자들은 이 제약이 부품 추가·삭제를 직관적으로 처리하기 어렵게 한다고 설명한다. 컬러 점군 표현은 복잡한 텍스처 합성에도 제약이 있다. 높이를 정확히 0.2m 늘리는 식의 정량 지시는 학습 데이터 규모와 Point-E의 생성 역량 때문에 어렵다고 보고한다.
