---
title: "EdgeDiff: Edge-aware Diffusion Network for Building Reconstruction from Point Clouds"
seo_title: "EdgeDiff 논문 리뷰: 점군에서 건물 와이어프레임 복원하기"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/edgediff-edge-aware-diffusion-network-for-buildi/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-model, point-cloud, wireframe-reconstruction, building-reconstruction]
description: "EdgeDiff는 건물 와이어프레임을 중점·오프셋 6차원 엣지 집합으로 표현하고, 점군을 조건으로 노이즈 엣지를 DDIM 방식으로 반복 정제하는 조건부 확산 모델이다. Building3D의 두 subset에서 엣지 회귀 방법 PBWR과 같거나 높은 지표를 보고한다."
related: [ddim, improved-ddpm, point-transformer]
paper:
  authors: "Yujun Liu, Ruisheng Wang, Shangfeng Huang, Guorong Cai"
  venue: "CVPR 2025"
  presentation: "Poster"
  institutions: ["Shenzhen University", "University of Calgary", "Jimei University"]
---

EdgeDiff는 건물 점군(point cloud)에서 3D 와이어프레임(wireframe)을 복원하는 방법으로, 이 문제를 엣지 집합에 대한 조건부 확산(conditional diffusion) 생성 문제로 다시 정의한다. 각 엣지는 중점과 오프셋으로 이루어진 6차원 벡터로 표현한다. 학습에서는 정답(ground truth, GT) 엣지 집합에 가우시안 노이즈를 주입한다. 추론에서는 무작위 엣지 집합에서 출발해, 점군 특징을 조건으로 DDIM(denoising diffusion implicit model) 방식에 따라 반복해서 정제한다. 여기에 edge attention 모듈을 더한다. 이 모듈은 점마다 와이어프레임까지의 거리와 엣지 위 투영 위치를 반영한 가중치를 예측하고, 디노이저가 참조하는 점 특징에 그 가중치를 준다. 논문은 Building3D의 두 subset에서 기존 엣지 회귀 방법 PBWR [14]과 같거나 더 높은 지표를 보고한다.

## 꼭짓점 검출에서 엣지 회귀로, 다시 노이즈 엣지 집합으로

논문은 딥러닝 기반 건물 와이어프레임 복원을 두 계열로 나눈다.

- **꼭짓점 검출(vertex detection) 계열:** PC2WF [26]와 Point2Roof [23]는 점군에서 꼭짓점을 먼저 찾은 뒤 엣지 연결을 예측한다. 저자들은 이 분해가 직관적이지만 단계 사이에 오류가 누적되는 구조라고 지적한다.
- **엣지 회귀(edge regression) 계열:** 논문이 이 계열로 분류하는 PBWR [14]과 NerVE [55]는 학습 가능한 쿼리(learnable query)로 파라미터화된 엣지를 직접 회귀한다. 이 가운데 PBWR은 Building3D [44]에서 EdgeDiff 이전의 최고 성능 방법으로 비교된다.

논문은 전통적인 메시 기반 방법과 초기 시도의 한계도 정리한다. 2.5D Dual Contouring [54]과 Topology Aware [1] 같은 메시 기반 방법은 세부를 잡을 수 있지만 공간 복잡도가 크다. City3D [13]는 원하는 결과를 얻으려면 하이퍼파라미터를 시행착오로 조정해야 한다. 엣지 점 검출에 집중한 초기 시도 [10, 12, 51]는 완결된 와이어프레임을 만들지 못했다.

저자들은 이 흐름을 단서 탐색 기반 추론에서 엣지 분포의 회귀로 옮겨 가는 과정으로 읽는다. 다음 단계의 근거로는 확산 모델(diffusion model)이 이미지에서 표준 트랜스포머 기반 방법보다 강한 분포 회귀 능력을 보였다는 점을 든다. 확산 모델을 회귀 문제에 쓴 선례로는 다음 연구가 인용된다.

- DiffusionDet [2]: 무작위 박스를 검출 결과로 정제한다.
- DDP [17]: 이미지 조건의 조밀 예측(dense prediction)을 다룬다.
- DiffusionTrack [48]: 대상을 점 집합으로 표현해 추적을 점 집합 확산으로 다룬다.

EdgeDiff는 같은 발상을 와이어프레임에 옮겨, 노이즈 엣지 집합에서 출발해 점군을 조건으로 엣지를 반복 정제한다. 저자들은 이를 확산 모델로 와이어프레임을 만드는 첫 noise-to-wireframe 패러다임으로 제시한다.

PBWR과 구조적으로 갈리는 지점은 쿼리를 무엇으로 두는가다. PBWR [14]은 고정된 학습 가능 쿼리를 쓰고, EdgeDiff의 초기 엣지는 가우시안에서 뽑은 표본이다. 논문은 이 대비를 근거로, EdgeDiff가 재학습 없이 추론 시 엣지 개수를 바꿀 수 있다고 설명한다(Sec. 3.4).

![꼭짓점 검출, 엣지 회귀, 엣지 확산 세 가지 복원 패러다임 비교](/assets/img/posts/edgediff-edge-aware-diffusion-network-for-buildi/figure1.jpg){: w="500" }
_그림 1. 꼭짓점 검출(a), 엣지 회귀(b), EdgeDiff(c)의 처리 흐름 비교(논문 Fig. 1). (c)는 노이즈가 섞인 엣지에서 출발해 edge-aware 디노이징으로 엣지 파라미터를 정제한다._

## 중점·오프셋 6차원 엣지와 끝점 표현의 EF1 격차

**입력과 출력.** 입력 점군은 $P \in \mathbb{R}^{N\times 7}$이고, 각 점은 좌표, RGB, 반사 강도(reflection intensity)를 담는다. 출력 와이어프레임은 엣지 $M$개의 집합 $W \in \mathbb{R}^{M\times 6}$이다. 엣지 $e_i$는 다음 두 3차원 벡터를 이어 붙인 6차원 벡터다.

- 중점 $(x_c^i, y_c^i, z_c^i)$
- 중점에서 한 끝점까지의 오프셋 $(\Delta x_c^i, \Delta y_c^i, \Delta z_c^i)$

이 글에서는 중점을 $c_i$, 오프셋을 $\delta_i$로 줄여 쓴다.

**정의에서 바로 나오는 성질.** 중점의 정의에 따라 두 끝점은 $c_i + \delta_i$와 $c_i - \delta_i$이고, 엣지 길이는 $2\lVert\delta_i\rVert$다. 따라서 길이와 방향은 오프셋 하나가 정하고, 중점은 위치만 맡는다. 같은 정의에 따르면 한 엣지가 $(c_i, \delta_i)$와 $(c_i, -\delta_i)$ 두 벡터로 표현된다. 이 부호 모호성을 회귀 목표나 손실에서 어떻게 처리하는지는 논문 본문에서 다루지 않는다. 본문은 학습 손실로 PBWR [14]의 기하 손실 항을 따른다고만 밝힌다. 따라서 구현할 때는 [14]의 손실 정의에서 이 대칭이 어떻게 다뤄지는지 확인해야 한다.

**끝점 표현과의 비교.** Table 2의 표현 비교는 Entry-level에서 수행되었다. ACO는 m 단위로 낮을수록 좋고, 나머지 지표는 높을수록 좋다.

| 엣지 표현 | ACO (m) | CP | CR | CF1 | EP | ER | EF1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Endpoint | 0.52 | 0.26 | 0.50 | 0.34 | 0.13 | 0.35 | 0.19 |
| Midpoint-Offset (기본) | 0.22 | 0.99 | 0.85 | 0.91 | 0.96 | 0.82 | 0.88 |

CF1은 0.34에서 0.91로, EF1은 0.19에서 0.88로 올랐다. 논문이 밝힌 57%와 69% 개선은 두 쌍의 차이 0.57과 0.69를 백분율 포인트로 적은 값과 같다. 끝점 표현의 EF1 0.19는 Table 1에서 꼭짓점 검출 방법 Point2Roof가 같은 Entry-level에서 얻은 EF1 0.38보다도 낮다. 같은 확산 틀 안에서도 엣지 표현의 선택이 결과를 크게 가른다는 뜻이다.

**저자들의 해석과 그 근거.** 저자들은 이 격차를 두 가지로 설명한다.

- 중점이 안정적인 중심 앵커(anchor) 역할을 한다.
- 방향과 길이는 오프셋으로 분리되어 명시적으로 인코딩된다.

Fig. 6에서 끝점 표현은 예측이 흩어져 후처리를 방해하고, 중점·오프셋 표현은 공간적 일관성을 유지한다. 저자들은 나아가 디노이징 중 정제된 중점이 오프셋 최적화의 기반이 된다고 해석한다. 이 해석의 근거로 제시된 것은 최종 지표와 Fig. 6의 정성 비교다.

![끝점 표현과 중점·오프셋 표현의 복원 결과 비교](/assets/img/posts/edgediff-edge-aware-diffusion-network-for-buildi/figure6.png){: w="700" }
_그림 2. 입력 점군(a), 끝점 표현(b), 중점·오프셋 표현(c)으로 얻은 와이어프레임(논문 Fig. 6). Table 2의 지표 격차를 정성적으로 보여 준다._

## 식 (1)~(3): 패딩된 엣지 행렬을 점군 조건으로 되돌리는 확산

EdgeDiff는 조건부 확산 모델 [39, 52]의 틀을 따른다. GT 와이어프레임을 데이터 표본 $z_0$로, 건물 점군을 조건 $x$로 둔다. 학습에서 $z_0$는 GT 엣지를 고정 개수 $N_{\text{train}}$으로 패딩하고 배율을 적용한 $N_{\text{train}}\times 6$ 행렬이다.

**전방 과정.** 전방 과정(forward process)은 $T$ 스텝에 걸쳐 $z_0$에 가우시안 노이즈 $\epsilon\sim\mathcal{N}(0,\mathbf{I})$를 섞는다.

$$
q(z_t \mid z_0) = \mathcal{N}\!\left(z_t;\ \sqrt{\bar{\alpha}_t}\, z_0,\ (1-\bar{\alpha}_t)\mathbf{I}\right) \tag{1}
$$

여기서 $\bar\alpha_t=\prod_{k=1}^{t}(1-\beta_k)$이고, $\beta_t\in(0,1)$은 미리 정한 분산 스케줄 [35]이다. $\sqrt{\bar\alpha_t}$는 GT 엣지를 얼마나 남길지 정하고, $1-\bar\alpha_t$는 섞이는 노이즈의 분산이다. 곱의 각 인자 $1-\beta_k$가 0과 1 사이에 있으므로 $\bar\alpha_t$는 $t$가 커질수록 줄어든다. Sec. 3.3은 이 계수를 막대 없이 $\alpha_t$로 적으면서 식 (1)을 가리키고, cosine schedule [35]에서 $t$에 따라 단조 감소한다고 설명한다. 구현에서는 $T=1000$을 쓴다.

식 (1)을 표본 형태로 풀어 쓰면 다음과 같다.

$$
z_t = \sqrt{\bar{\alpha}_t}\, z_0 + \sqrt{1-\bar{\alpha}_t}\, \epsilon
$$

$t$가 커질수록 GT 엣지의 비중은 줄고 노이즈의 비중은 커진다. 학습 중 임의의 $t$에서 $z_t$를 한 번에 만들 수 있는 것도 이 형태 덕분이다.

**역과정.** 역과정(reverse process)은 점군 $x$를 조건으로 받는 가우시안으로 둔다. $\mu_\theta$와 $\Sigma_\theta$는 학습되는 평균 함수와 분산 함수다.

$$
p_\theta(z_{t-1} \mid z_t, x) = \mathcal{N}\!\left(z_{t-1};\ \mu_\theta(z_t, x, t),\ \Sigma_\theta(z_t, x, t)\right) \tag{2}
$$

**목적함수.** 이 과정을 학습하기 위해 네트워크 $f_\theta$는 노이즈가 섞인 $z_t$에서 깨끗한 표본 $z_0$를 직접 예측하도록 학습된다.

$$
L_{\text{train}} = \mathbb{E}_{z_0,\ \epsilon \sim \mathcal{N}(0,\mathbf{I})}\left[\, \lVert f_\theta(z_t, x, t) - z_0 \rVert^2 \,\right] \tag{3}
$$

$f_\theta(z_t, x, t)$는 노이즈 엣지 $z_t$, 점군 $x$, 시점 $t$를 받아 깨끗한 엣지 집합의 추정치를 낸다. 제곱 오차 항은 그 추정치를 $z_0$에 묶는다.

- **$t$를 입력으로 받는 이유:** 식 (1)에서 같은 $z_0$로 만든 $z_t$라도 분포가 $t$마다 다르다. 따라서 $t$를 받는 것은 현재 노이즈 수준에 맞는 추정을 내기 위한 조건으로 읽을 수 있다. 논문도 추론에서 모델이 현재 노이즈 수준을 조건으로 엣지 파라미터를 예측한다고 쓴다(Sec. 3.4).
- **식에 드러나지 않는 부분:** 식 (3)의 기댓값 첨자에는 $z_0$와 $\epsilon$만 있어, 학습 시 $t$의 표집 분포가 식에 나타나지 않는다. $t$를 네트워크에 주입하는 방식도 논문 본문에서 설명하지 않는다.
- **단일 스텝 샘플링과의 관계:** 출력이 언제나 $z_0$의 추정치이므로 어느 스텝에서든 $f_\theta$의 출력은 곧 엣지 집합이다. 논문이 단일 스텝과 다중 스텝 샘플링을 모두 지원한다고 밝힌 것은 이 구조와 양립한다.

**실제 학습 손실.** 식 (3)은 Preliminaries에서 조건부 확산의 일반 목적함수로 제시된 형태다. EdgeDiff의 실제 학습 손실은 Sec. 3.3에 따로 적혀 있으며 두 부분으로 이루어진다.

- GT 와이어프레임 감독: PBWR [14]의 기하 손실 항을 그대로 가져온다.
- 점별 edge attention 가중치 감독: 평균제곱오차(MSE) 손실을 더한다.

기하 손실 항의 구성은 [14]로 미뤄져 있다. 예측 헤드가 내는 엣지 신뢰도(confidence)의 감독 방식도 논문 본문에서 따로 설명하지 않는다.

## 거리와 투영 위치로 점 가중치를 매기는 Algorithm 1과 edge-aware cross-attention

EdgeDiff는 점 인코더(point encoder), edge attention 생성 모듈, edge-aware 디노이징 모듈의 세 부분으로 이루어진다.

**점 인코더.** point transformer 계열 구조 [33, 43, 53]를 참고했다. 먼저 점 임베딩 모듈이 초기 특징 $F_{\text{embed}}$를 만든다. 이어 셀프 어텐션(self-attention) 기반 트랜스포머 인코더가 점군의 전역 구조를 반영한 $F_{\text{enc}}$를 낸다. 인코더는 3층이며, 은닉 차원은 256, 피드포워드 차원은 128이다.

**edge attention 생성 모듈.** 이 모듈은 두 관찰에서 출발한다.

- 조건 신호의 품질이 생성 정확도에 직접 영향을 준다는 조건부 확산 선행 연구 [39, 52]의 결과
- 점군의 엣지 점이 와이어프레임 복원에 중요한 기하 정보를 담는다는 저자들의 관찰 [18, 38, 47]

경량 MLP가 $F_{\text{embed}}$를 처리하고, 시그모이드를 거쳐 점마다 $A\in(0,1)$의 가중치를 낸다. 가중치 예측은 인코더 출력 $F_{\text{enc}}$가 아니라 임베딩 $F_{\text{embed}}$에서 갈라진다.

**GT 가중치를 만드는 Algorithm 1.** 예측을 감독할 GT 가중치는 Algorithm 1로 만든다. 입력은 GT 와이어프레임의 꼭짓점 집합 $V$와 엣지 집합 $E$다. 점 $P_i$마다 다음 순서로 계산한다.

1. 가장 가까운 꼭짓점과 엣지까지의 유클리드 거리 $d_{vi}$, $d_{ei}$를 구한다.
2. $d_{vi}>d_{ei}$이면 투영 계수 $F_i$를 거리 $f_i$로 바꾼다. $f_i$는 $P_i$를 엣지에 투영한 점에서 엣지 끝점까지의 거리다.
3. 그렇지 않으면 $F_i$는 기본 투영 계수 $\alpha\in[0,1]$로 남는다. 이 $\alpha$는 식 (1)의 확산 계수와 무관한 Algorithm 1의 하이퍼파라미터다.

Algorithm 1의 각 줄을 점 단위 식으로 풀어 쓰면 다음과 같다.

$$
d_i = \min(d_{vi},\, d_{ei}),\qquad
F_i = \begin{cases} f_i & d_{vi} > d_{ei} \\ \alpha & \text{otherwise}\end{cases}
$$

$$
D_i = 1 - \frac{d_i}{\max_j d_j},\qquad
A_i = D_i\left((1-r) + r\,\lvert 2F_i - 1\rvert\right)
$$

두 인자의 역할은 다음과 같다.

- **$D_i$ (거리 인자):** 와이어프레임까지의 거리를 점군 안의 최대 거리로 나눠 뒤집은 값이다. 와이어프레임에 가까운 점일수록 1에 가깝고, 가장 먼 점은 0이 된다.
- **두 번째 인자 (투영 위치 인자):** 균형 비율 $r\in(0,1)$이 투영 위치를 얼마나 반영할지 정한다. $F_i\in[0,1]$이면 $\lvert 2F_i-1\rvert\in[0,1]$이므로 이 인자는 $[1-r,\,1]$ 범위에 든다. $F_i=0.5$에서 최솟값 $1-r$, $F_i$가 0이나 1일 때 최댓값 1이다.

$f_i$를 엣지 길이로 나눈 비율로 읽어 보자. 엣지 가운데에 투영되는 점은 가중치가 $1-r$배 쪽으로 줄고, 끝점 쪽 점은 그대로 남는다. 또 $\lvert 2F-1\rvert$는 $F$와 $1-F$에서 같은 값을 가지므로, 어느 끝점을 기준으로 재도 결과가 같다.

구현 전에 정해야 할 부분도 있다. Algorithm 1은 $f_i$를 거리라고만 쓰고 정규화를 명시하지 않는다. $f_i$가 1을 넘으면 $\lvert 2F_i-1\rvert$가 1을 넘는다. 그러면 GT 가중치가 시그모이드 출력 범위 $(0,1)$을 벗어날 수 있으므로, 이 정규화를 먼저 정해야 한다. $r$과 $\alpha$의 기본값도 논문 본문에는 제시되지 않는다.

조건문 $d_{vi}>d_{ei}$의 의미는 거리 정의에 따라 달라진다. 엣지까지의 거리를 점-선분 거리로 재고, 모든 꼭짓점이 어떤 엣지의 끝점이라고 하자. 그러면 가장 가까운 꼭짓점을 끝점으로 갖는 엣지까지의 거리가 이미 $d_{vi}$ 이하이므로, 항상 $d_{ei}\le d_{vi}$가 성립한다. 이 경우 조건문은 와이어프레임 위의 최근접 지점이 엣지 내부인지(참) 꼭짓점인지(거짓)를 가른다. $d_i$는 와이어프레임까지의 거리가 된다. 이렇게 읽으면 GT 가중치는 세 가지 일을 한다.

- 와이어프레임에 가까운 점을 강조한다.
- 엣지 내부에 투영되는 점들 사이에 투영 위치로 차등을 둔다.
- 꼭짓점이 최근접인 점에는 $\alpha$로 정한 고정 인자를 준다.

저자들은 이를 꼭짓점 거리, 엣지 거리, 엣지 투영 위치를 결합한 기하 사전 정보(prior)라고 부른다. 감독 손실의 표기는 두 곳에서 다르다. Sec. 3.2는 가중 평균제곱오차(weighted MSE)로, Sec. 3.3은 단순 MSE로 적었고, 가중 방식은 설명하지 않는다.

**edge-aware 디노이징 모듈.** diffusion layer 8개를 쌓는다. 각 층은 다음 세 구성 요소를 포함한다.

- **셀프 어텐션:** 노이즈 엣지에서 Q·K·V를 계산해 엣지 쿼리 사이의 전역 맥락을 모델링한다.
- **선형 모듈:** 정규화 층을 포함한 경량 피드포워드 네트워크다.
- **edge-aware 크로스 어텐션(cross-attention):** 셀프 어텐션 출력을 쿼리로 쓰고, $F_{\text{enc}}$와 $A$의 가중 결합으로 K와 V를 계산한다. 논문은 이 가중치가 디노이징 과정을 엣지 관련 특징에 집중시킨다고 설명한다.

마지막 층 뒤의 MLP 예측 헤드는 엣지 신뢰도 점수, 중점, 오프셋을 낸다. 디노이저 층은 은닉 상태와 피드포워드 모두 256차원이다. 인코더와 디노이저는 모두 4-헤드 어텐션과 드롭아웃 0.1을 쓴다.

![EdgeDiff 전체 구조: 점 인코더, edge attention 생성, edge-aware 디노이징 모듈](/assets/img/posts/edgediff-edge-aware-diffusion-network-for-buildi/figure2.jpg){: w="800" }
_그림 3. EdgeDiff의 전체 구조(논문 Fig. 2). 학습 때는 GT 와이어프레임을 패딩해 가우시안 노이즈로 확산시키고, 추론 때는 무작위 가우시안에서 출발해 edge-aware 디노이징으로 와이어프레임을 만든다._

**edge attention ablation.** Table 2의 edge attention 비교(Entry-level)를 보면, 가중치를 감독하지 않고 attention만 넣은 설정은 attention이 없는 설정보다 재현율과 F1이 낮다.

| 설정 | ACO (m) | CP | CR | CF1 | EP | ER | EF1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| w/o Edge Attention | 0.29 | 0.96 | 0.83 | 0.89 | 0.88 | 0.80 | 0.83 |
| w/ Edge Attention | 0.25 | 0.97 | 0.60 | 0.74 | 0.92 | 0.66 | 0.77 |
| w/ Edge Attention + Supervised (기본) | 0.22 | 0.99 | 0.85 | 0.91 | 0.96 | 0.82 | 0.88 |
| w/ GT Edge Attention | 0.22 | 0.99 | 0.88 | 0.93 | 0.94 | 0.87 | 0.90 |

- **감독 없이 넣은 경우:** EP는 0.88에서 0.92로 오르지만, CR은 0.83에서 0.60으로, EF1은 0.83에서 0.77로 내려간다. 저자들은 이를 감독 부족에 따른 저하로 설명한다.
- **Algorithm 1의 GT로 감독한 경우:** CR이 0.60에서 0.85로, ER이 0.66에서 0.82로 오른다. 논문의 25%와 16% 개선은 이 차이 0.25와 0.16을 백분율 포인트로 적은 값과 같다.
- **예측 대신 GT 가중치를 넣은 경우:** CR 0.88, ER 0.87, EF1 0.90으로 기본 설정보다 높지만, EP는 0.96에서 0.94로 낮다. 저자들은 이 결과를 edge attention이 유효하다는 근거로 읽는다. 동시에 attention 예측을 더 개선할 여지로도 해석한다.

**Table 1의 PBWR과의 대조.** Table 2의 기본 설정 행은 Table 1의 EdgeDiff Entry-level 행과 일곱 지표가 모두 같다. 따라서 두 표는 같은 평가 조건으로 읽을 수 있다. 이 전제에서 attention을 뺀 모델의 EF1 0.83과 ACO 0.29는 Table 1의 PBWR(EF1 0.86, ACO 0.22)에 못 미친다. 저자들은 attention 없이도 성능이 강하다는 점을 noise-to-wireframe 패러다임의 근거로 든다. 그러나 Entry-level에서 PBWR을 앞선 결과는 감독된 edge attention을 포함한 구성에서 관찰된다.

## 반복 패딩과 신호 배율 2.0으로 만드는 학습 표본

**GT 패딩.** GT 와이어프레임마다 엣지 수 $M$이 다르다. 그래서 EdgeDiff는 모든 GT를 미리 정한 $N_{\text{train}}$개로 패딩해 $z_0$의 크기를 고정한다. 패딩 전략은 확산 기반 회귀 연구 [2, 28]를 참고해 세 가지를 비교했다. 그중 기존 엣지를 반복해 채우는 repeat 패딩이 가장 좋았다. Gaussian과 Uniform은 본문의 "random sampling approaches" 서술로 보아, 해당 분포에서 뽑은 값으로 채우는 방식으로 읽힌다. $M$이 $N_{\text{train}}$보다 큰 건물의 처리는 논문 본문에서 다루지 않는다.

**신호 배율.** 노이즈를 넣기 전에 정규화된 GT 엣지 파라미터에 배율을 곱하고, 출력에는 역배율을 적용한다. 저자들은 엣지 디노이징이 이미지 생성 [3, 5]보다 덜 정밀한 세부를 요구한다는 관찰에서 이 장치를 도입했다. 신호 대 노이즈 비(signal-to-noise ratio)를 높여 학습 목표를 단순화한다는 것이 저자들의 설명이다.

배율을 $s$, 패딩한 정규화 GT를 $W_{\text{pad}}$로 두자. 식 (1)의 표본 형태에 $z_0 = sW_{\text{pad}}$를 넣으면 다음과 같다.

$$
z_t = s\sqrt{\bar{\alpha}_t}\, W_{\text{pad}} + \sqrt{1-\bar{\alpha}_t}\, \epsilon
$$

노이즈 항은 그대로이고 신호 항의 계수만 $s$배가 된다. 따라서 같은 $t$에서 신호 계수와 노이즈 표준편차의 비 $s\sqrt{\bar\alpha_t/(1-\bar\alpha_t)}$가 $s$에 비례해 커진다. 같은 스케줄을 쓰면서 각 시점의 노이즈를 상대적으로 약하게 만드는 셈이다.

**두 선택의 ablation.** 아래 표는 Table 2의 해당 행이며 Entry-level 결과다.

| 비교 | 설정 | ACO (m) | CP | CR | CF1 | EP | ER | EF1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 패딩 | Gaussian | 0.23 | 0.98 | 0.81 | 0.89 | 0.94 | 0.77 | 0.84 |
| 패딩 | Uniform | 0.23 | 0.98 | 0.82 | 0.89 | 0.94 | 0.78 | 0.85 |
| 패딩 | Repeat (기본) | 0.22 | 0.99 | 0.85 | 0.91 | 0.96 | 0.82 | 0.88 |
| 신호 배율 | 1.0 | 0.25 | 0.98 | 0.78 | 0.87 | 0.94 | 0.74 | 0.82 |
| 신호 배율 | 2.0 (기본) | 0.22 | 0.99 | 0.85 | 0.91 | 0.96 | 0.82 | 0.88 |
| 신호 배율 | 3.0 | 0.23 | 0.98 | 0.82 | 0.89 | 0.94 | 0.78 | 0.85 |

두 비교 모두 차이는 주로 재현율에서 난다.

- **패딩:** ER은 Gaussian 0.77, Uniform 0.78, Repeat 0.82이고, EP는 0.94, 0.94, 0.96이다. 저자들의 해석은 두 가지다. 건물 와이어프레임에서는 비슷한 엣지 패턴이 반복되는데, repeat 패딩이 이 성질을 보존한다는 것이다. 반면 무작위 표본은 불필요한 기하 불확실성을 더한다고 본다. 이 해석을 따로 분리해 검증한 실험은 Table 2에 없다.
- **신호 배율:** EF1은 1.0에서 0.82, 2.0에서 0.88, 3.0에서 0.85로 2.0이 가장 높다. 저자들은 1.0에서는 노이즈 대비 신호가 약해 특징 학습이 방해받는다고 설명한다. 3.0에서는 과도한 증폭이 왜곡을 낳는다고 본다. 위 식의 비를 키울수록 단조롭게 좋아지지는 않는다는 결과다. 다만 최적점은 1.0, 2.0, 3.0 세 점에서만 비교되었다.

## 추론 엣지 수를 학습과 다르게 두는 DDIM 샘플링과 PBWR식 후처리

**샘플링 과정.** 추론은 $X_T\sim\mathcal{N}(0,\mathbf{I})$에서 뽑은 무작위 엣지 집합에서 시작해 최종 와이어프레임 $X_0$를 얻는다. Sec. 3.4의 $X_T$, $X_0$는 Sec. 3.1의 $z_T$, $z_0$에 해당한다. 시점 $T$에서 간격 $\Delta t$로 0까지 내려가며 스텝마다 두 가지를 한다.

1. 모델이 현재 노이즈 수준을 조건으로 엣지 파라미터를 예측한다.
2. DDIM [41]을 따라 다음 스텝의 노이즈 입력을 만든다.

스텝 수는 하나로도 여럿으로도 설정할 수 있어, 복원 품질과 계산 비용을 맞바꾼다. 구조 서술대로라면 점 인코더와 edge attention 생성 모듈은 노이즈 엣지나 $t$를 입력으로 받지 않는다. 따라서 스텝마다 반복되는 계산은 디노이징 모듈로 한정할 수 있다.

**동적 추론.** 학습은 $N_{\text{train}}$개 엣지로 하지만, 추론은 재학습 없이 다른 개수 $N_{\text{eval}}$로 할 수 있다. Fig. 7은 두 가지 비교를 보여 준다.

- **왼쪽:** $N_{\text{train}}=N_{\text{eval}}\in\{100, 200, 300, 500\}$ 네 설정의 EF1을 샘플링 스텝 수 1~4에 걸쳐 그렸다. 본문은 엣지 수가 많을수록 EF1이 일관되게 높았다고 서술하며, 스텝 수에 따른 변화는 따로 해석하지 않는다.
- **오른쪽:** 범례에 적힌 조건은 1스텝 샘플링과 $N_{\text{train}}=300$이다. 이 조건에서 $N_{\text{eval}}$을 100에서 1000까지 바꿨다. 본문에 따르면 $N_{\text{eval}}$을 늘리면 성능이 오르지만 추론 시간도 늘어난다. 그림의 EF1 곡선은 $N_{\text{eval}}$ 300 부근까지 가파르게 오르고, 그 뒤로는 거의 평평하다.

저자들은 $N_{\text{train}}=N_{\text{eval}}=300$을 품질과 계산 효율의 균형점으로 택한다. Table 1·2의 결과가 몇 스텝 샘플링에서 나왔는지는 본문에 적혀 있지 않다.

![학습·추론 엣지 수에 따른 EF1 변화](/assets/img/posts/edgediff-edge-aware-diffusion-network-for-buildi/figure7.png){: w="700" }
_그림 4. 왼쪽은 학습·추론 엣지 수를 함께 바꾼 네 설정의 샘플링 스텝 수별 EF1(%), 오른쪽은 학습 엣지 수 300·1스텝 샘플링에서 추론 엣지 수만 바꾼 경우의 EF1(%)(논문 Fig. 7)._

**후처리.** 위상적 완결성을 위해 PBWR [14]의 후처리 방식을 따른다. 신뢰도 기반 비최대 억제(non-maximum suppression, NMS)와 DBSCAN [6] 군집화를 거쳐 인접한 끝점을 병합한다. 거리·신뢰도·NMS 임계값은 학습 때 0.2, 0.5, 0.2이고 테스트 때 0.1, 0.7, 0.15다. $N_{\text{eval}}$개의 예측 가운데 건물의 실제 엣지 수를 넘는 몫은 이 단계에서 걸러져야 한다. 따라서 $N_{\text{eval}}$과 신뢰도·NMS 임계값은 서로 맞물린 설정으로 볼 수 있다.

**실행 순서.** 학습 한 스텝과 추론을 위 설명의 순서대로 적으면 다음과 같다. DDIM 갱신식과 기하 손실은 각각 [41]과 [14]의 정의를 따르므로 함수 이름으로만 적었다. 논문이 밝히지 않은 손실 계산 공간은 주석에 가정으로 표시했다.

```python
# 학습 한 스텝
# P: (N, 7) 점군, W: (M, 6) 정규화된 GT 엣지(중점 3 + 오프셋 3)
# V_gt, E_gt: GT 와이어프레임의 꼭짓점·엣지 집합 (Algorithm 1 입력)
W_pad = repeat_pad(W, N_train)              # (N_train, 6), 저자들이 균형점으로 택한 N_train = 300
z0 = W_pad * s                               # 신호 배율, 기본 s = 2.0
t = sample_timestep(T)                       # T = 1000, cosine schedule
eps = randn_like(z0)
zt = sqrt(abar[t]) * z0 + sqrt(1 - abar[t]) * eps    # 식 (1)의 표본 형태

F_embed = point_embedding(P)
F_enc = transformer_encoder(F_embed)         # 3층
A_pred = sigmoid(edge_mlp(F_embed))          # 점마다 스칼라 하나
conf, mid, off = denoiser(zt, t, F_enc, A_pred)      # 8개 diffusion layer + MLP 헤드, z0의 추정치

A_gt = edge_attention_gt(P, V_gt, E_gt, r, alpha)    # Algorithm 1
pred = concat(mid, off) / s                  # 추론과 같은 역배율 후 W와 비교한다고 가정했다.
                                             # 손실 계산 공간(배율 전후)과 예측·GT 엣지의 대응 방식은 논문 본문에 없다
loss = geometric_loss(conf, pred, W) + attention_mse(A_pred, A_gt)   # 기하 손실은 PBWR [14]의 항

# 추론
F_embed = point_embedding(P)
F_enc = transformer_encoder(F_embed)
A_pred = sigmoid(edge_mlp(F_embed))
z = randn(N_eval, 6)                         # N_eval은 N_train과 달라도 된다
for t, t_next in timesteps(T, dt):           # T에서 dt 간격으로 0까지, 단일 스텝이면 한 번
    conf, mid, off = denoiser(z, t, F_enc, A_pred)
    z0_hat = concat(mid, off)
    z = ddim_update(z, z0_hat, t, t_next)    # DDIM [41]
edges = z0_hat / s                           # 역배율
ends = stack(edges[:, :3] + edges[:, 3:], edges[:, :3] - edges[:, 3:])   # 중점 ± 오프셋
wireframe = postprocess(ends, conf)          # 신뢰도 NMS + DBSCAN 끝점 병합 (PBWR [14]), 테스트 임계값 0.1 / 0.7 / 0.15
```

## Building3D Entry-level과 Tallinn에서 갈린 정밀도·재현율 개선

**데이터셋.** Building3D [44]는 점군에서 와이어프레임을 학습하도록 만든 대규모 실측 데이터셋이며, 두 subset으로 평가한다.

| Subset | 구성 | 학습 표본 | 테스트 표본 |
|---|---|---:|---:|
| Entry-level | Tallinn에서 단순한 건물을 모은 부분집합 | 5,698 | 583 |
| Tallinn | 도시 환경의 전체 규모와 복잡도 | 32,618 | 3,472 |

**평가 지표.** Building3D의 기준을 따른다.

- **ACO (Average Corner Offset):** 예측 꼭짓점과 GT 꼭짓점 사이의 평균 유클리드 거리(m)다.
- **CP·CR·CF1:** 꼭짓점의 정밀도, 재현율, F1이다.
- **EP·ER·EF1:** 엣지의 정밀도, 재현율, F1이다.

**구현 환경.** PyTorch로 구현하고 단일 NVIDIA A100 GPU에서 실험했다. 옵티마이저는 AdamW($\beta_1=0.9$, $\beta_2=0.999$, 학습률 $5\times10^{-4}$)다.

| Subset | 방법 (계열) | ACO (m) | CP | CR | CF1 | EP | ER | EF1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Entry-level | Supervised (Building3D 벤치마크) | 0.26 | 0.89 | 0.66 | 0.76 | 0.91 | 0.46 | 0.61 |
| Entry-level | PC2WF (꼭짓점 검출) | 0.45 | 0.24 | 0.13 | 0.16 | 0.02 | 0.14 | 0.04 |
| Entry-level | Point2Roof (꼭짓점 검출) | 0.30 | 0.66 | 0.48 | 0.56 | 0.71 | 0.26 | 0.38 |
| Entry-level | PBWR (엣지 회귀) | 0.22 | 0.97 | 0.85 | 0.91 | 0.91 | 0.82 | 0.86 |
| Entry-level | EdgeDiff (엣지 확산) | 0.22 | 0.99 | 0.85 | 0.91 | 0.96 | 0.82 | 0.88 |
| Tallinn | Supervised (Building3D 벤치마크) | 0.29 | 0.90 | 0.53 | 0.66 | 0.88 | 0.23 | 0.36 |
| Tallinn | PC2WF (꼭짓점 검출) | 0.52 | 0.18 | 0.67 | 0.28 | 0.02 | 0.15 | 0.01 |
| Tallinn | Point2Roof (꼭짓점 검출) | 0.39 | 0.65 | 0.30 | 0.41 | 0.66 | 0.08 | 0.14 |
| Tallinn | PBWR (엣지 회귀) | 0.22 | 0.96 | 0.68 | 0.80 | 0.91 | 0.65 | 0.76 |
| Tallinn | EdgeDiff (엣지 확산) | 0.22 | 0.98 | 0.74 | 0.84 | 0.92 | 0.70 | 0.79 |

표는 Table 1에서 일부 행만 옮겼다. 생략한 행은 다음과 같다.

- 벤치마크 베이스라인 네트워크의 특징 추출기만 바꾼 PointMAE, PointNet++, Stratified Transformer, PointM2AE 행
- Tallinn의 Linear self-supervised 행

**PBWR 대비 개선의 성격.** 두 subset에서 EdgeDiff가 PBWR을 앞서는 지표가 다르다.

- **Entry-level:** ACO, CR, CF1, ER은 PBWR과 같다. 차이는 CP(0.97에서 0.99로), EP(0.91에서 0.96으로), EF1(0.86에서 0.88로)에서 난다. 단순한 건물에서는 PBWR과 같은 만큼의 구조를 찾으면서 잘못된 꼭짓점과 엣지를 덜 내는 방향의 개선이다.
- **Tallinn:** 더 복잡한 건물이 많은 이 subset에서는 재현율과 F1이 함께 오른다. CR은 0.68에서 0.74로, ER은 0.65에서 0.70으로, CF1은 0.80에서 0.84로, EF1은 0.76에서 0.79로 높아진다. 이 subset에서는 GT 구조를 더 많이 복원하는 재현율 쪽 개선이 두드러진다.

꼭짓점 검출 계열은 Tallinn에서 크게 떨어진다. Point2Roof의 CR과 ER은 각각 0.30과 0.08이며, 저자들은 이를 복잡한 건물 모델링에서 드러나는 구조적 한계로 본다. 표는 실행별 분산 없이 단일 값만 제시한다. 따라서 Entry-level EF1 0.86과 0.88처럼 차이가 작은 비교는 이 점을 감안해 읽어야 한다.

**정성 비교.** Fig. 3에 대한 저자들의 설명은 다음과 같다.

- EC-Net [51]과 PIE-Net [46]은 엣지 점의 일부만 추출해 완결된 와이어프레임을 만들지 못한다.
- PC2WF와 Point2Roof는 와이어프레임을 출력하지만, 꼭짓점에 의존하는 구조 탓에 복잡한 건물에서 기하 불일치와 잘못된 엣지 연결이 생긴다.

Fig. 4는 Tallinn 중심부 1000 × 2000 m 영역의 와이어프레임 복원 결과를 지붕·파사드 메시로 변환해 보여 준다. Fig. 5에서는 메시 복원 방법과 비교한다. 저자들에 따르면 메시 방법은 완전한 메시를 만들지만 중복된 면(facet)이 구조를 복잡하게 한다. 반면 EdgeDiff는 구조적 특징을 유지하면서 모델 복잡도를 줄인다는 것이 저자들의 설명이다. 두 비교는 모두 정성 결과다.

![Building3D에서 EdgeDiff와 기존 방법의 정성 비교](/assets/img/posts/edgediff-edge-aware-diffusion-network-for-buildi/figure3.png){: w="800" }
_그림 5. Building3D에서의 정성 비교(논문 Fig. 3). GT 와이어프레임을 옅은 색으로 겹쳐 그려 방법별 누락과 연결 오류를 비교할 수 있게 했다._

## 후처리 의존과 Entry-level에 한정된 ablation

**향후 과제.** 저자들은 후처리 없이 전역 와이어프레임을 직접 생성하는 더 간결한 프레임워크를 다음 연구 방향으로 든다. 현재 구조는 신뢰도 NMS와 DBSCAN 끝점 병합을 거쳐야 위상이 연결된 와이어프레임이 된다. 그 임계값도 학습과 테스트에서 서로 다르게 설정되어 있다.

**검증 범위.**

- 정량 평가는 Building3D의 두 subset에 한정된다.
- Table 2의 ablation은 모두 Entry-level에서 수행되었다. 재현율 개선이 컸던 Tallinn에서도 패딩, 신호 배율, edge attention의 우열이 유지되는지는 표로 확인되지 않는다.
- Fig. 3 캡션은 보충자료의 추가 시각화가 일반화를 보여 준다고 적지만, 다른 데이터셋에 대한 수치는 논문 본문에 없다.

**분리되지 않은 기여.** Table 2의 ablation 항목은 엣지 표현, 패딩, 신호 배율, edge attention 네 가지다. 다음 두 비교는 여기에 포함되지 않는다.

- 같은 디노이저를 확산 없이 한 번에 회귀하도록 학습한 비교
- 입력 7채널 가운데 RGB와 반사 강도의 기여를 보는 비교

저자들은 EdgeDiff의 정확한 결과를 생성적 노이즈 주입이 가능하게 한 강건한 특징 학습 덕분으로 설명한다. 그러나 확산 과정 자체의 기여는 아키텍처나 edge attention의 기여와 분리되어 측정되지 않았다.
