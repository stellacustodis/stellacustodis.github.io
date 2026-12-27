---
title: "EAGLE: Contextual Point Cloud Generation via Adaptive Continuous Normalizing Flow with Self-Attention"
seo_title: "EAGLE 논문 리뷰: 자기 어텐션을 더한 CNF 점군 생성"
date: 2026-11-23 23:53:54 +0900
permalink: /posts/eagle-contextual-point-cloud-generation-via-adap/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, normalizing-flow, self-attention, generative-models]
description: "EAGLE은 PointFlow의 두 단계 CNF에 자기 어텐션 인코더와 문맥 편향을 보정하는 디코더를 결합한다. ShapeNet 생성 실험에서 PointFlow 대비 커버리지가 높아졌으며, 1-NNA 순위는 형상 범주와 거리 기준에 따라 달랐다."
related: [auto-encoding-variational-bayes]
paper:
  authors: "Linhao Wang, Qichang Zhang, Yifan Yang, Ye Su, Hao Wang"
  venue: "arXiv 2025"
  institutions: ["Shandong Normal University", "University of Macau", "Huazhong University of Science and Technology"]
  arxiv: "https://arxiv.org/abs/2503.13479v4"
---

## 점별 특징에서 형상 전체의 문맥으로

점군은 순서가 없는 3차원 좌표 집합이다. 점 수를 모델 입력 크기에 고정하면 점이 적은 형상에는 업샘플링이 필요하고, 점이 많은 형상에서는 다운샘플링으로 세부 구조가 사라질 수 있다. [PointFlow](/posts/pointflow-3d-point-cloud-generation-with-continu/)는 형상의 분포와 형상별 점 위치 분포를 두 개의 연속 정규화 플로(continuous normalizing flow, CNF)로 학습한다. 이 구조에서는 하나의 형상 잠재벡터를 조건으로 점을 원하는 개수만큼 샘플링할 수 있다. DPM도 형상 잠재변수를 사용하며 점군 데이터에 확산 과정을 적용한다.

EAGLE은 PointFlow의 두 단계 확률 모형을 이어받아 인코더와 조건부 디코더를 수정한다. [PointNet](/posts/pointnet-deep-learning-on-point-sets-for-3d-clas/) 계열 인코더의 대칭 풀링은 점 순서와 무관하게 전역 특징을 모은다. 풀링 전까지 각 점을 독립적으로 변환하면 두 점의 관계가 특징 계산에 직접 들어가는 경로가 없다. [PointGrow](/posts/pointgrow-autoregressively-learned-point-cloud-g/)는 자기회귀 생성에서 자기 어텐션(self-attention)으로 점 쌍을 연결했고, EAGLE은 이 연산을 인코더에 배치한다. 점 쌍의 관계를 반영한 특징에서 형상 잠재벡터를 얻고, 디코더에서는 이 잠재벡터와 적분 시각으로 계산하는 편향을 조절한다.

## 형상 사전분포와 점 위치에 각각 흐르는 ODE

점군을 $X$, 형상 잠재벡터를 $z$, 개별 점의 위치를 $x$로 두자. 사전 CNF의 상태 $\omega(t)$는 잠재 공간에서 움직이고, 디코더 CNF의 상태 $y(t)$는 3차원 점 공간에서 움직인다. 원문의 식 (16), (17)은 각 상태의 변화율을 상미분방정식(ordinary differential equation, ODE)으로 정의한다.

$$
\begin{aligned}
\frac{d\omega(t)}{dt} &= f_\eta(\omega(t),t),\\
\frac{dy(t)}{dt} &= g_\alpha(y(t),c,t).
\end{aligned}
$$

사전 플로의 벡터장 $f_\eta$는 기준분포에서 뽑은 상태를 $\omega(t_1)=z$로 옮긴다. 디코더의 벡터장 $g_\alpha$는 점의 기준분포에서 뽑은 상태를 $y(t_1)=x$로 옮긴다. 한 형상의 점들은 $z$를 공유하며, 적분 시각 $t$와 $z$를 연결한 벡터 $c=[t,z]$가 디코더의 문맥이 된다.

이산 정규화 플로의 식 (1), (2)는 각 가역 변환의 야코비안(Jacobian) 행렬식 절댓값의 역수를 곱해 밀도를 보정한다. CNF에서는 벡터장의 상태 야코비안 대각합(trace)을 경로를 따라 적분한다. 식 (3)–(6)의 상태를 공통 기호 $u(t)$, 벡터장을 $f$, 시각 $t$의 밀도를 $p_t$로 쓰면 순방향 상태, 역방향 상태, 로그 밀도가 다음과 같이 연결된다.

$$
\begin{aligned}
u(t_1) &= u(t_0)+\int_{t_0}^{t_1} f(u(t),t)\,dt,\\
u(t_0) &= u(t_1)+\int_{t_1}^{t_0} f(u(t),t)\,dt,\\
\log p_{t_1}(u(t_1))
&=\log p_{t_0}(u(t_0))
-\int_{t_0}^{t_1}
\operatorname{tr}\!\left(\frac{\partial f(u(t),t)}{\partial u(t)}\right)dt.
\end{aligned}
$$

우변의 첫 로그 밀도는 역추적한 시작 상태에서 평가한다. 대각합의 적분이 양수인 경로에서는 국소 부피가 팽창하므로 끝점의 로그 밀도가 시작점보다 낮아진다. 조건부 점 로그 밀도인 식 (8)은 식 (11)의 역변환 $G_\alpha^{-1}(x,z)$로 시작점을 찾고, $z$를 고정한 채 점 상태 $y(t)$에 대한 야코비안을 쓴다. 형상 사전 로그 밀도인 식 (9)는 식 (10)의 역변환 $F_\eta^{-1}(z)$에서 얻은 기준 상태와 잠재 상태 $\omega(t)$에 대한 야코비안을 쓴다.

## 모든 점을 연결하는 128채널 인코더

인코더 입력 $X$의 형태는 $(B,N,3)$이다. $B$는 배치 크기이고 $N$은 형상당 점 수다. 좌표 축을 채널 위치로 옮긴 $(B,3,N)$ 배열에 커널 크기 1인 1차원 합성곱을 적용해 점마다 128채널을 만든다. 식 (14)의 행렬 곱에 맞춰 점을 행에 두면 질의(query) $Q$와 키(key) $K$는 각각 $(B,N,16)$, 값(value) $V$는 $(B,N,128)$이다.

식 (12), (14)에서 $K^\top$는 각 배치의 마지막 두 축을 바꾸고, 소프트맥스는 키 축 $j$에 적용한다.

$$
S=\frac{QK^\top}{\sqrt{d_k}},\qquad
A=\operatorname{softmax}_{j}(S),\qquad
\Lambda=AV,\qquad d_k=16.
$$

$S$와 $A$의 형태는 $(B,N,N)$이다. $S_{ij}$는 질의점 $i$와 키 점 $j$의 내적을 키 차원 $d_k$의 제곱근으로 나눈 점수다. $A$의 각 행은 한 질의점에서 모든 키 점에 부여한 가중치이며, 행의 합은 1이다. 이 가중치로 전체 점의 값 벡터를 합산하므로 출력 $\Lambda$는 점마다 128채널을 유지한다.

식 (15)의 인코더는 초기 점별 특징을 첫 번째 잔차 블록에 통과시킨 뒤 자기 어텐션을 한 번 적용하고, 두 번째 잔차 블록으로 보낸다. 어텐션 블록 자체도 출력에 입력 특징을 더한 뒤 ReLU를 적용한다. 양쪽 잔차 블록은 각각 두 개의 1차원 합성곱과 배치 정규화, ReLU를 쓴다. 그림 1(A)에서는 두 번째 잔차 블록 뒤에 합성곱 블록을 거치고 최대 풀링(max pooling)으로 점 축을 모은다. 잠재 블록은 이렇게 얻은 전역 특징을 근사 사후분포의 파라미터로 변환한다.

## 시간과 형상 잠재벡터가 만드는 편향 이동

기존 조건부 층은 식 (18)의 $\mathbf b(c)=\phi(c)$로 문맥 편향을 계산한다. $\phi$는 자체 편향 항이 없는 학습 가능한 선형 하이퍼네트워크다. 식 (19), (20)의 1차 근사는 벡터장을 상태 항 $Wy(t)$와 문맥 편향 $\mathbf b(c)$의 합으로 나타낸다. 이 근사에서 적분 구간 $[0,T]$ 동안 문맥을 고정하면 편향 항의 직접 기여는 $T\mathbf b(c)$다. 문맥 분포에서 $\mathbb E[\mathbf b(c)]=\mu_b$이면 이 항의 평균 기여는 $T\mu_b$다. 끝점에는 $Wy(t)$의 경로 적분도 함께 반영된다. 실제 디코더에서는 같은 $z$를 유지하면서도 벡터장을 평가하는 시각마다 $c=[t,z]$가 바뀐다. 이 시간 의존성을 가법 근사에 넣으면 편향의 직접 기여는 $\int_0^T \mathbf b([t,z])\,dt$가 된다.

EAGLE의 적응형 CNF(adaptive CNF, A-CNF)는 디코더 ODE 층에서 문맥에 층 정규화(layer normalization, LN)를 적용한 뒤 선형 변환하고, 그 출력에 학습 가능한 스칼라 $\gamma$를 곱한다. 식 (21)–(24)의 층별 계산은 다음과 같다.

$$
\begin{aligned}
c &= [t,z],\\
\operatorname{LN}(c) &= \frac{c-\mu}{\sqrt{\sigma^2+\epsilon}},\\
\mathbf b(c) &= \gamma\,\phi(\operatorname{LN}(c)),\\
g_\alpha(y(t),z,t) &= \sigma\!\left(Wy(t)+\mathbf b(c)\right).
\end{aligned}
$$

$\mu$와 $\sigma^2$는 현재 문맥 벡터의 좌표 평균과 분산이다. $\epsilon$은 분모를 안정화하고, 마지막 줄의 $\sigma(\cdot)$는 비선형 활성화 함수다. 층 정규화는 각 문맥 벡터의 좌표 평균을 0으로 맞춘다. 여러 문맥에 걸친 편향의 벡터 평균은 $\phi$의 선형성에 따라 $\gamma\,\phi(\mathbb E[\operatorname{LN}(c)])$다. 이 값은 정규화된 각 좌표가 문맥 분포에서 어떤 평균을 갖는지와 $\phi$, $\gamma$에 좌우된다. 저자들은 이 보정의 효과를 ODE 종료 상태의 분포로 비교했다.

## 역적분으로 가능도를 평가하고 순방향으로 점을 생성한다

변분 오토인코더(variational autoencoder, [VAE](/posts/auto-encoding-variational-bayes/))의 인코더 $Q_\varphi(z\mid X)$는 입력 점군에 대한 근사 사후분포다. 학습에서는 재매개변수화(reparameterization)로 $z$를 뽑아, 샘플을 사용하는 목적함수에서 인코더의 분포 파라미터로 기울기가 전달되게 한다. 식 (7)의 증거 하한(evidence lower bound, ELBO)에서 음의 KL 발산을 전개하면 최대화할 식 (25)의 세 항이 나온다.

$$
\begin{aligned}
L_{\mathrm{total}}
&=L_{\mathrm{recon}}+L_{\mathrm{prior}}+L_{\mathrm{entro}}\\
&=\mathbb E_{Q_\varphi(z\mid X)}[\log P_\alpha(X\mid z)]
 +\mathbb E_{Q_\varphi(z\mid X)}[\log P_\eta(z)]
 +H[Q_\varphi(z\mid X)].
\end{aligned}
$$

재구성 항은 $z$가 주어졌을 때 관측 점군의 조건부 로그 가능도를 높인다. 사전 항은 인코더가 뽑은 $z$를 형상 사전분포가 설명하도록 하고, 엔트로피 항은 근사 사후분포의 불확실성을 반영한다. 학습에서 두 로그 밀도를 평가할 때는 관측점과 잠재벡터를 각각 플로의 끝점으로 놓고, 역적분으로 찾은 시작 상태에서 기준 로그 밀도를 계산한다. 생성 시에는 두 플로를 순서대로 순방향 적분한다.

```text
초기 잠재 상태 ← 표준 가우시안에서 샘플링
형상 잠재벡터 z ← 사전 CNF를 t₀에서 t₁까지 적분한 끝점

생성할 점마다
    초기 점 상태 ← 점 공간의 표준 가우시안에서 샘플링
    출력 좌표 ← 같은 z로 조건화한 디코더 CNF를 t₀에서 t₁까지 적분한 끝점
```

![EAGLE의 학습 경로와 샘플링 경로](/assets/img/posts/eagle-contextual-point-cloud-generation-via-adap/figure1.png){: w="800" }
_그림 1. (A)는 학습 목적함수의 계산 경로, (B)는 형상 잠재벡터를 먼저 뽑고 이를 조건으로 새 점군을 생성하는 경로다._

## 인코더 문맥으로 비교한 종료 상태의 평균 이동

저자들은 학습된 인코더에서 얻은 형상 잠재벡터 $z$를 적분 시각과 연결해 실제 디코더와 같은 형식의 문맥 $[t,z]$를 구성했다. 표준 가우시안 $\mathcal N(0,I)$에서 독립적인 초기 상태 10,000개를 뽑고, 이 문맥으로 조건화한 ODE를 $t\in[0,1]$에서 적분했다. 목표 평균을 0으로 둔 이 실험에서 기본 CNF의 종료 상태 분포 중심은 양의 방향으로 이동했고, A-CNF의 분포 중심은 0 부근에 놓였다.

![기본 CNF와 적응형 CNF의 종료 상태 히스토그램](/assets/img/posts/eagle-contextual-point-cloud-generation-via-adap/figure4.png){: w="700" }
_그림 4. 두 히스토그램은 ODE 종료 상태 $y(T)$의 분포를 보여 준다. 검은 점선은 목표 평균 0, 왼쪽 패널의 빨간 점선은 기본 CNF 분포의 이동 중심이다._

## ShapeNet에서 높아진 커버리지와 엇갈린 1-NNA 순위

생성 실험은 [ShapeNet](/posts/shapenet-an-information-rich-3d-model-repository/)의 의자, 비행기, 자동차를 대상으로 하며 학습과 평가에 형상당 2,048점을 사용한다. 점군 사이의 거리는 챔퍼 거리(Chamfer Distance, CD)와 지구 이동 거리(Earth Mover’s Distance, EMD)로 계산한다. 커버리지(Coverage, COV)는 생성 샘플이 참조 형상을 얼마나 넓게 덮는지 측정한다. 최소 매칭 거리(Minimum Matching Distance, MMD)는 가까운 형상끼리 얼마나 잘 맞는지 평가하는 지표로, 생성 집합에 섞인 품질이 낮은 샘플에는 둔감하다. 옌센–섀넌 발산(Jensen–Shannon Divergence, JSD)은 각 집합의 점을 복셀 격자에 합쳐 주변분포를 비교하므로 개별 형상의 기하 구조를 평가하는 데 제약이 있다.

아래는 원문 표 1의 PointFlow와 EAGLE 행이다. 원표의 표시값은 MMD-CD에 $10^3$, MMD-EMD와 JSD에 각각 $10^2$를 곱한 값이다. COV의 단위는 %다.

| 범주 | 모델 | MMD-CD ↓ | MMD-EMD ↓ | COV-CD ↑ | COV-EMD ↑ | JSD ↓ |
|---|---|---:|---:|---:|---:|---:|
| 의자 | PointFlow | 2.42 | 7.87 | 46.83 | 46.98 | 1.74 |
| 의자 | EAGLE | 2.35 | 7.73 | 51.19 | 51.30 | 1.53 |
| 비행기 | PointFlow | 0.217 | 3.24 | 46.91 | 48.40 | 4.92 |
| 비행기 | EAGLE | 0.216 | 3.11 | 52.84 | 52.59 | 4.61 |
| 자동차 | PointFlow | 0.91 | 5.22 | 44.03 | 46.59 | 0.87 |
| 자동차 | EAGLE | 0.90 | 5.15 | 49.72 | 52.66 | 0.79 |

PointFlow와 비교하면 세 범주 모두 CD와 EMD 기준의 매칭 거리가 낮아지고 커버리지가 높아졌다. 원문 표 1의 비행기 JSD에서는 l-GAN (EMD)이 3.61로 EAGLE의 4.61보다 낮았다. MMD, COV, JSD의 공식 수치를 공개한 모델의 범위가 제한되어 표 1과 표 2의 비교군도 다르다.

1-최근접 이웃 정확도(1-Nearest Neighbor Accuracy, 1-NNA)는 최근접 이웃을 이용한 분류기가 실제 샘플과 생성 샘플을 얼마나 잘 구분하는지 측정한다. 실제 샘플과 생성 샘플의 수가 같고 출처를 구분하기 어려울 때의 기준점은 50%다. 원문 표 2에 보고된 범위에서는 값이 낮을수록 이 기준에 가깝다. 아래에는 PointFlow와 EAGLE 및 원문의 두 비교 구간을 합쳐 각 열에서 최솟값을 기록한 모델을 실었다. 굵은 값은 두 구간을 합친 열별 최솟값이며 단위는 %다.

| 모델 | 비행기 CD | 비행기 EMD | 자동차 CD | 자동차 EMD | 의자 CD | 의자 EMD |
|---|---:|---:|---:|---:|---:|---:|
| PointFlow | 75.68 | 70.74 | 60.65 | 62.36 | 62.84 | 60.57 |
| PVD | 73.82 | 64.81 | **54.55** | 53.83 | 56.26 | **53.32** |
| MeshDiffusion | **66.44** | 76.26 | 81.43 | 87.84 | **53.69** | 57.63 |
| NSOT | 68.64 | **61.85** | 59.66 | 53.55 | 55.51 | 57.63 |
| EAGLE | 71.85 | 65.02 | 57.39 | **53.26** | 58.39 | 58.16 |

EAGLE은 PointFlow보다 여섯 조건 모두에서 50%에 가까웠다. 자동차에서는 EMD 기준 최솟값을 EAGLE이, CD 기준 최솟값을 PVD가 기록했다. 같은 범주에서도 점군 사이의 거리를 계산하는 방식에 따라 모델 순위가 달라졌다.

![EAGLE과 비교 모델이 생성한 비행기, 의자, 자동차 점군](/assets/img/posts/eagle-contextual-point-cloud-generation-via-adap/figure3.jpg){: w="800" }
_그림 3. 위에서부터 비행기, 의자, 자동차의 생성 예시다. 오른쪽이 EAGLE 결과이며, 저자들은 왼쪽의 비교 모델 시각화를 LION에서 가져왔다._

## 기본층 교체와 어텐션 추가를 나눠 본 절제 실험

원문 표 4는 비행기, 자동차, 의자의 1-NNA 평균을 CD와 EMD로 나눠 보고한다. CL은 PointFlow의 기본 층인 ConcatLinear이고, ACL은 문맥 편향을 보정하는 Adaptive-ConcatLinear다. SA는 자기 어텐션, RB는 어텐션 앞뒤의 잔차 블록이다.

| 기본층 | SA | RB | 평균 CD 1-NNA (%) ↓ | 평균 EMD 1-NNA (%) ↓ |
|---|---|---|---:|---:|
| CL | — | — | 66.39 | 64.56 |
| ACL | — | — | 65.79 | 64.02 |
| CL | 적용 | — | 63.85 | 61.88 |
| ACL | 적용 | — | 63.11 | 59.87 |
| CL | 적용 | 적용 | 63.01 | 59.97 |
| ACL | 적용 | 적용 | **62.74** | **58.81** |

기본 구성에서 CL을 ACL로 교체하면 두 평균이 소폭 낮아진다. CL을 유지하고 SA를 추가했을 때는 두 지표의 감소 폭이 더 컸다. SA가 포함된 구성에서는 RB를 추가했을 때 CL과 ACL 모두에서 두 평균이 더 낮아졌다. 표 2의 EAGLE 결과에서 세 범주의 CD 기준 1-NNA를 동일한 가중치로 평균하면 약 62.54%이고, 표 4의 보고 평균은 62.74%다. 구성 간 변화는 표 4에 보고된 값으로 비교한다.

## ModelNet에서의 형상 잠재벡터 분류

저자들은 전체 ShapeNet에서 모델을 학습한 뒤, 추출한 잠재 표현을 입력으로 선형 서포트 벡터 머신(support vector machine, SVM)을 훈련했다. EAGLE은 ModelNet10에서 TGN과 같은 정확도를 기록했고, ModelNet40에서는 PointFlow, DPM, TGN보다 낮았다.

| 모델 | ModelNet10 정확도 (%) | ModelNet40 정확도 (%) |
|---|---:|---:|
| PointFlow | 86.8 | 93.7 |
| DPM | 87.6 | 94.2 |
| TGN | 87.7 | 94.2 |
| EAGLE | 87.7 | 93.5 |

_표 3. 원문 표 3의 분류 정확도 발췌._

## 전역 어텐션의 점수 행렬과 두 플로의 적분 비용

전역 어텐션에서 질의와 키를 16채널로 투영하면 점 쌍 하나의 내적에 쓰는 채널 수가 줄어든다. 점수 행렬을 명시적으로 저장할 때 필요한 원소 수는 $BN^2$이므로 같은 배치 크기에서 형상당 점 수에 대해 저장량이 제곱으로 증가한다.

저자들이 밝힌 주요 계산 병목은 학습과 추론에서 ODE를 반복해 푸는 비용이다. 논문은 RealNVP와 Glow 같은 이산 플로에 초기의 큰 변환을 맡기고, 이후의 세밀한 밀도 변환에 CNF를 쓰는 혼합 구조를 후속 과제로 제시한다.
