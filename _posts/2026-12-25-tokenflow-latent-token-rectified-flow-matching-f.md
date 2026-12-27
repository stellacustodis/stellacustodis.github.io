---
title: "TokenFlow: Latent Token Rectified Flow Matching for 3D Point Cloud Generation"
seo_title: "TokenFlow 논문 리뷰: 잠재 토큰 흐름으로 3D 점군 생성"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/tokenflow-latent-token-rectified-flow-matching-f/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, flow-matching, 3d-generation, latent-tokens]
description: "3D 점구름을 잠재 토큰 집합으로 표현하고 토큰 흐름과 조건부 점 흐름을 잇는 TokenFlow의 구조, 손실, 실험을 정리한다. 절제 실험이 보여주는 범위와 구현할 때 확인할 조건도 함께 다룬다."
related: [pointflow-3d-point-cloud-generation-with-continu, rectified-flow, flow-matching, lion-latent-point-diffusion-models-for-3d-shape]
paper:
  authors: "Linhao Wang, Dongjin Huang"
  venue: "arXiv 2026"
  institutions: ["Shanghai University"]
  arxiv: "https://arxiv.org/abs/2610.27418"
---

TokenFlow는 3D 점구름(point cloud)의 형상을 잠재 토큰(latent token) 집합으로 표현하는 계층형 플로 매칭(flow matching) 모델이다. 첫 번째 정류 흐름(rectified flow)이 가우시안 노이즈를 토큰 집합으로 옮기고, 두 번째 흐름이 그 토큰을 조건으로 점 좌표를 만든다. 점 $N$개의 정보를 $M \ll N$개 토큰에 교차 어텐션(cross-attention)으로 모아 상호작용 비용을 $O(NM)$으로 낮추며, ShapeNet 생성과 ModelNet 선형 분류로 평가했다.

## 벡터 하나로 압축한 형상이 잃는 부품 배치

의자를 생성하려면 좌판·등받이·다리가 서로 맞는 위치에 놓여야 하고, 다리 하나하나의 표면도 제대로 형성되어야 한다. 앞의 조건은 부품 사이의 관계이고 뒤의 조건은 점 수준의 기하다. 점구름은 순서 없는 집합이므로 모델은 점의 순열에 대해 등변(permutation equivariant)이어야 한다는 제약도 따른다.

[PointFlow](/posts/pointflow-3d-point-cloud-generation-with-continu/)는 이 문제를 두 단계로 나눴다. 사전분포에서 형상 코드 $Z$를 뽑고, $Z$가 주어졌을 때 점들을 조건부로 뽑는다. TokenFlow는 이 계층을 유지하면서 두 가지를 바꾼다.

첫째는 학습 방식이다. PointFlow는 연속 정규화 흐름(continuous normalizing flow, CNF)을 쓴다. 논문은 CNF가 정확한 밀도를 주는 대신 학습에서 세 가지 비용을 치른다고 정리한다. 매 스텝 야코비안 대각합을 추정해야 하고, 벡터장이 다루기 쉬운 형태로 제한되며, ODE 솔버를 통과해 기울기를 흘려야 한다. 둘째는 $Z$의 형태다. 형상 전체를 전역 벡터 하나에 담으면 부품 수준의 구조를 명시적으로 보존하기 어렵다. 토큰 여러 개를 두면 토큰마다 형상의 다른 측면을 담을 수 있지만, 이를 다시 $N$개 점과 연결해야 한다. 점 사이의 전체 어텐션은 $O(N^2)$이라 해상도가 올라갈수록 부담이 커진다.

토큰 집합이나 어텐션 병목 자체가 새로운 것은 아니다. 3DShape2VecSet은 형상을 잠재 벡터 집합으로 표현했고, Perceiver는 소수의 학습 쿼리로 큰 입력을 읽는 구조를 제시했다. Hierarchical Flow Matching은 생성을 잠재 흐름과 조건부 점 흐름으로 분해했다. 저자들도 병목은 기존 기법이라고 밝히고, 병목을 점별 특징 추출 뒤에 두는 배치와 쿼리·키 폭을 값(value) 폭보다 작게 잡는 비대칭 투영을 자신들의 기여로 든다.

## PointFlow의 두 우도 항을 속도 회귀로 바꾸기

이 글에서 쓰는 텐서의 크기는 다음과 같다. 논문의 기본 설정은 $N=2048$, $M=64$, $C=d=128$이다.

| 기호 | 크기 | 의미 |
| --- | --- | --- |
| $X$ | $N \times 3$ | 입력 점구름 |
| $H$ | $N \times C$ | 점별 특징 |
| $Q$ | $M \times C$ | 학습되는 토큰 쿼리 |
| $Z_0,\ Z_1$ | $M \times d$ | 토큰 흐름의 노이즈 시작점, 인코더 사후분포에서 뽑은 토큰 |
| $Y_0,\ Y_t$ | $N \times 3$ | 점 흐름의 노이즈 시작점, 시각 $t$의 상태 |

[정류 흐름](/posts/rectified-flow/)은 노이즈 $a_0 \sim \mathcal{N}(0, I)$과 데이터 $a_1$을 직선으로 잇고, 그 직선의 속도를 회귀한다.

$$
a_t = (1 - t) a_0 + t a_1, \qquad t \in [0, 1] \tag{2}
$$

$$
\mathcal{L}_{\mathrm{FM}} = \mathbb{E}\left\lVert v_\vartheta(a_t, t) - (a_1 - a_0)\right\rVert^2 \tag{3}
$$

식 (2)를 $t$로 미분하면 $a_1 - a_0$이므로 회귀 목표는 시간에 따라 변하지 않는다. 정확한 밀도를 포기하는 대신 ODE를 풀지 않고 학습할 수 있고, 가역성 제약이 없어 $v_\vartheta$에 어떤 네트워크든 쓸 수 있다. 조건 $c$는 네트워크의 인자로 추가하면 된다.

이 회귀가 두 단계 생성의 어디에 들어가는지는 PointFlow의 ELBO에서 드러난다.

$$
\log P_\alpha(X) \ge \mathbb{E}_{Q_\varphi(Z \mid X)}\big[\log P_\alpha(X \mid Z)\big] - D_{KL}\big(Q_\varphi(Z \mid X) \parallel P_\eta(Z)\big) \tag{4}
$$

식 (4)의 KL 항을 정의대로 전개하면 사전분포의 로그우도와 사후분포의 엔트로피로 나뉜다.

$$
-D_{KL}\big(Q_\varphi \parallel P_\eta\big) = \mathbb{E}_{Q_\varphi}\big[\log P_\eta(Z)\big] + H\big[Q_\varphi(Z \mid X)\big]
$$

TokenFlow는 점의 우도 $\log P_\alpha(X \mid Z)$ 자리에 조건부 흐름의 회귀 손실을, 사전분포의 우도 $\log P_\eta(Z)$ 자리에 토큰 흐름의 회귀 손실을 넣고 엔트로피는 남긴다. 여기에 표준정규분포로 당기는 KL 항을 더한 것이 전체 손실이다.

$$
\mathcal{L}_{\mathrm{total}} = \lambda_p \mathcal{L}_{\mathrm{prior}} + \lambda_c \mathcal{L}_{\mathrm{cond}} + \lambda_{kl} \mathcal{L}_{KL} - \lambda_H \mathcal{L}_{entro} \tag{17}
$$

$$
\mathcal{L}_{KL} = \sum_{m=1}^{M} D_{KL}\big(\mathcal{N}(\mu_m, \sigma_m^2) \parallel \mathcal{N}(0, I)\big) \tag{18}
$$

$$
\mathcal{L}_{entro} = H\big[Q_\varphi(Z \mid X)\big] \tag{19}
$$

$\mathcal{L}_{\mathrm{cond}}$는 형상을 복원할 정보를 토큰에 남기게 하고, $\mathcal{L}_{\mathrm{prior}}$와 $\mathcal{L}_{KL}$은 토큰의 분포를 표준정규분포 쪽으로 맞춰 샘플링이 가능하게 한다. 엔트로피 항은 사후분포가 고립된 코드로 수축해 다양성을 잃는 것을 막는다. 회귀 손실은 로그우도 값이 아니므로, 치환 뒤의 $\mathcal{L}_{\mathrm{total}}$을 식 (4)의 하한 값으로 읽을 수는 없다.

$\mathcal{L}_{KL}$과 엔트로피 항은 서로 독립이 아니다. 토큰별 사후분포가 대각 가우시안이라는 정의를 넣고 토큰 $m$, 좌표 $j$에 대해 풀어 쓰면 다음과 같다.

$$
\mathcal{L}_{KL} = \sum_{m,j}\left[\tfrac{1}{2}\big(\mu_{mj}^2 + \sigma_{mj}^2 - 1\big) - \log \sigma_{mj}\right], \qquad
\mathcal{L}_{entro} = \sum_{m,j}\left[\log \sigma_{mj} + \tfrac{1}{2}\log(2\pi e)\right]
$$

$\log \sigma$가 양쪽에 모두 있으므로, 분산을 키우는 압력은 KL에 이미 들어 있고 엔트로피 항이 이를 한 번 더 더한다. 두 항만 떼어 $\sigma$로 미분하면 최소점은 $\mu = 0$, $\sigma^2 = 1 + \lambda_H / \lambda_{kl}$이다. 논문처럼 두 가중치를 모두 1로 두면 정규화 항이 선호하는 분산은 1이 아니라 2가 된다. 실제 분산은 $\mathcal{L}_{\mathrm{cond}}$와 $\mathcal{L}_{\mathrm{prior}}$의 기울기까지 합쳐 정해지지만, $\lambda_H$를 조정하면 목표 분산도 함께 움직인다는 점은 튜닝할 때 고려해야 한다.

## 점 2,048개를 토큰 64개로 모으는 CBA 블록

인코더는 먼저 공유 1×1 합성곱으로 각 점을 $C$차원 특징으로 바꾼다. 이 연산은 $O(NC)$이고 순열 등변이지만 점 사이의 정보 교환은 없다. 교환은 컨텍스트 병목 집계(Context Bottleneck Aggregation, CBA) 블록이 맡는다. 첫 단계는 학습 토큰 $Q$가 점 특징을 읽는 교차 어텐션이다.

$$
\tilde{Z} = \mathrm{LN}\left(Q + \mathrm{softmax}\left(\frac{(Q W_Q)(H W_K)^\top}{\sqrt{C}}\right)(H W_V)\right) \tag{6}
$$

소프트맥스 안의 행렬은 $M \times N$이고, 정규화는 토큰마다 $N$개 점에 대해 이루어진다. 토큰 하나는 자신이 고른 점들의 가중 평균을 받으므로, 고정된 평균 풀링과 달리 입력 내용에 따라 요약 대상이 달라진다. 이어서 토큰끼리 정보를 교환하고, 갱신된 토큰이 점 특징을 다시 읽은 뒤 피드포워드 층을 지난다.

$$
\hat{Z} = \mathrm{LN}\left(\tilde{Z} + \mathrm{SelfAttn}(\tilde{Z})\right) \tag{7}
$$

$$
Z' = \mathrm{LN}\left(\hat{Z} + \mathrm{softmax}\left(\frac{(\hat{Z} W'_Q)(H W'_K)^\top}{\sqrt{C}}\right)(H W'_V)\right) \tag{8}
$$

$$
Z'' = \mathrm{LN}\left(Z' + \mathrm{FFN}(Z')\right) \tag{9}
$$

식 (6)의 쿼리는 모든 형상이 공유하는 학습 파라미터다. 식 (8)의 쿼리 $\hat{Z}$에는 이미 해당 형상의 정보와 다른 토큰의 상태가 반영되어 있어, 두 번째 읽기에서 점의 배정을 보정할 수 있다. 논문은 이 블록을 $L_b = 2$개 쌓고 어텐션 헤드를 4개 쓴다. 점의 순서를 바꾸면 키와 값의 행이 함께 바뀌어 가중합은 그대로이므로, 인코더 출력은 점의 순서에 불변이다.

![CBA 블록의 교차 어텐션, 셀프 어텐션, 두 번째 교차 어텐션, 피드포워드 순서](/assets/img/posts/tokenflow-latent-token-rectified-flow-matching-f/figure4.png){: w="300" }
_그림 1. CBA 블록의 구조(원문 Figure 4). TE는 토큰 임베딩, PE는 점 임베딩이며 점 특징을 두 번 읽는다._

$N=2048$, $M=64$에서 쌍별 상호작용은 $N^2 \approx 4.2 \times 10^6$에서 $NM \approx 1.3 \times 10^5$로 줄어든다. 토큰 사이의 셀프 어텐션이 $O(M^2 C)$를 더하지만 $M \ll N$이면 작다.

여기서 병목은 어텐션에 참여하는 원소의 수에 걸린다. 토큰 64개가 각각 128차원이면 잠재 변수의 스칼라는 8,192개이고, 점 2,048개의 좌표는 3개씩 6,144개다. 총차원으로 보면 토큰 집합이 입력 좌표보다 작지 않으므로, $M \ll N$을 저장 용량의 압축으로 해석하면 안 된다.

비대칭 투영은 쿼리와 키의 폭을 $C/8$로 줄이고 값의 폭은 $C$로 유지한다. $C=128$이면 $C/8$은 16이다. 어텐션 맵의 크기는 폭과 무관하게 $M \times N$이므로 이 선택이 줄이는 것은 맵의 메모리가 아니라 맵의 각 원소를 계산하는 내적과 투영의 비용이다. 토큰으로 전달되는 정보는 $C$차원 값이 담당한다.

병목을 좌표가 아닌 점별 임베딩 뒤에 두는 이유로 저자들은 교차 어텐션이 저수준 기하를 처음부터 배우지 않고 점의 묶음만 학습하면 된다는 점을 든다. 다만 1×1 합성곱은 점 하나의 좌표만 보므로, 이 특징에는 이웃 점과의 관계가 들어 있지 않다. 곡률처럼 이웃이 필요한 정보는 CBA의 가중합 단계에서야 만들어질 수 있다.

마지막으로 선형 헤드가 토큰마다 대각 가우시안의 파라미터를 내고, 재매개변수화(reparameterization)로 토큰을 뽑는다.

$$
(\mu_m, \log \sigma_m) = \mathrm{Head}(z_m) \tag{10}
$$

$$
q_\varphi(z_m \mid X) = \mathcal{N}\big(z_m; \mu_m, \mathrm{diag}(\sigma_m^2)\big) \tag{11}
$$

## 토큰 흐름의 짝짓기와 점별 속도장

첫 번째 흐름은 인코더가 만든 토큰 $Z_1$을 목표로 노이즈 $Z_0$을 옮긴다. $Z_t = (1-t)Z_0 + tZ_1$ 위에서 다음을 최소화한다.

$$
\mathcal{L}_{\mathrm{prior}} = \mathbb{E}_{t, Z_0, Z_1} \big\lVert v_\theta(Z_t, t) - (Z_1 - Z_0) \big\rVert^2 \tag{12}
$$

$v_\theta$는 토큰에 대해 순열 등변인 4층 트랜스포머이며, 본문 설명으로는 시간 $t$를 적응형 층 정규화(adaptive layer normalization, AdaLN)로 받는다. 식 (12)는 제곱오차이므로 $Z_t$와 $t$를 고정했을 때의 최적 예측은 가능한 $Z_1 - Z_0$의 조건부 평균이다. 노이즈와 데이터를 무작위로 짝지으면 같은 $Z_t$를 지나는 서로 다른 방향이 섞여 목표의 분산이 커진다. 학습에 쓰는 개별 경로가 직선이어도 평균 속도를 따라가는 샘플링 궤적은 휠 수 있다.

그래서 TokenFlow는 미니배치 안에서 $\sum_{ij} \pi_{ij} \lVert Z_0^{(i)} - Z_1^{(j)} \rVert^2$를 최소화하는 최적수송(optimal transport) 계획으로 짝을 정한다. 가까운 노이즈와 토큰 집합을 이어 회귀 목표의 분산을 낮추고, 적은 오일러 스텝으로 적분할 수 있게 하려는 것이다. 논문은 이 짝짓기를 토큰 흐름에 적용한다.

두 번째 흐름은 토큰을 조건으로 좌표를 생성한다.

$$
Y_t = (1 - t)Y_0 + tX, \qquad \frac{dY_t}{dt} = v_\psi(Y_t, t; Z) \tag{13}
$$

$$
\mathcal{L}_{\mathrm{cond}} = \mathbb{E}_{t, Y_0, X, Z} \big\lVert v_\psi(Y_t, t; Z) - (X - Y_0) \big\rVert^2 \tag{14}
$$

속도장은 점마다 독립적으로 계산되는 두 갈래의 합이다.

$$
\begin{aligned}
v_\psi(Y_t, t; Z)_i &= W_g \, \mathrm{AdaLN}(\mathrm{MLP}(y_{t,i}); \bar{z}, t) \\
&\quad + W_l \, \mathrm{CrossAttn}(\mathrm{MLP}(y_{t,i}), Z, Z)
\end{aligned} \tag{15}
$$

$$
\mathrm{AdaLN}(h; \bar{z}, t) = \gamma(\bar{z}, t) \odot \frac{h - \mu(h)}{\sigma(h)} + \beta(\bar{z}, t) \tag{16}
$$

첫 갈래는 풀링한 토큰 $\bar{z} = \mathrm{Pool}(Z)$와 시간 임베딩에서 스케일 $\gamma$와 이동 $\beta$를 만들어 모든 점에 같은 전역 조건을 준다. 둘째 갈래는 각 점이 자신의 특징을 쿼리로 삼아 토큰을 읽으므로 점마다 다른 정보를 받는다. 전역 갈래만 있으면 풀링에서 사라진 부품 정보를 되찾을 길이 없고, 토큰 갈래만 있으면 시간 $t$가 명시적으로 들어오지 않는다. 식 (15)에서 $t$를 인자로 받는 쪽은 AdaLN 갈래뿐이다. 식 (16)의 $\mu(h), \sigma(h)$는 층 정규화의 통계량으로, 식 (10)의 사후분포 파라미터와는 다른 값이다.

![노이즈에서 토큰 집합을 만드는 사전 흐름과 토큰을 조건으로 점구름을 만드는 점 흐름](/assets/img/posts/tokenflow-latent-token-rectified-flow-matching-f/figure1.png){: w="700" }
_그림 2. TokenFlow의 두 단계 흐름(원문 Figure 1). 점 흐름에서 풀링된 코드 경로와 토큰 교차 어텐션 경로가 더해진다._

이 도식은 본문과 두 군데에서 다르게 읽힌다. 본문은 $v_\theta$가 시간을 AdaLN으로 받는다고 적지만, 도식에서는 시간에서 만든 $\gamma$를 트랜스포머 인코더의 출력에 곱한 뒤 선형층을 지나고, 캡션도 출력을 $\gamma$로 재조정한다고 설명한다. 점 흐름 쪽 도식은 $z_1$을 풀링 블록에만 연결하지만, 식 (15)의 교차 어텐션은 풀링하지 않은 토큰 집합 $Z$를 키와 값으로 쓴다. 점 흐름은 식 (15)를 따르면 되는 반면, 토큰 흐름의 시간 조건은 어느 쪽이 실제 구현인지 논문의 서술만으로 정하기 어렵다.

$v_\psi$는 점들 사이의 상호작용을 계산하지 않는다. $Z$와 $t$가 주어지면 한 점의 속도는 다른 점의 위치에 의존하지 않는다. 덕분에 생성할 점의 수 $N'$을 추론 때 바꿀 수 있고 비용도 $N'$에 선형이다. 반대로 이웃한 점들이 서로의 위치를 보고 간격을 맞추는 경로는 없으므로, 점 사이의 일관성은 모두 공유 조건 $Z$에서 나와야 한다.

## 토큰을 먼저 적분하고 점을 옮기는 실행 순서

알고리즘 1의 학습 한 스텝을 배치 차원까지 넣어 쓰면 다음과 같다. 기본 설정에서는 $C=d=128$이라 CBA 출력과 헤드 출력의 폭이 같다.

```text
# X: (B, N, 3)
H           = ReLU(Conv1d(X))              # (B, N, C), 점별 임베딩
Z           = CBA(H)                       # (B, M, C)
mu, log_sig = Head(Z)                      # 각각 (B, M, d)
Z1          = mu + exp(log_sig) * eps      # (B, M, d), eps ~ N(0, I)

Z0 ~ N(0, I)                               # (B, M, d)
pi = argmin_pi  sum_ij pi_ij * ||Z0[i] - Z1[j]||^2   # i, j는 배치 안의 샘플 번호
Z0 = Z0[pi]                                # Z1은 X와 짝이므로 그대로 둔다

t_p ~ U[0, 1];  Zt = (1 - t_p) * Z0 + t_p * Z1
L_prior = ||v_theta(Zt, t_p) - (Z1 - Z0)||^2

Y0 ~ N(0, I);  t_c ~ U[0, 1];  Yt = (1 - t_c) * Y0 + t_c * X
L_cond  = ||v_psi(Yt, t_c; Z1) - (X - Y0)||^2

L_KL    = sum_m KL(N(mu_m, sigma_m^2) || N(0, I))
L_entro = H[Q(Z | X)]

L = lambda_p * L_prior + lambda_c * L_cond + lambda_kl * L_KL - lambda_H * L_entro
backpropagate(L)
```

추론에서는 인코더를 쓰지 않는다. 토큰 흐름을 끝까지 적분한 뒤, 얻은 토큰을 고정하고 점 흐름을 적분한다.

```text
Z ~ N(0, I)                                # (M, d)
for i in 0 .. K_p - 1:
    Z = Z + (1 / K_p) * v_theta(Z, i / K_p)

Y ~ N(0, I)                                # (N', 3)
for i in 0 .. K_c - 1:
    Y = Y + (1 / K_c) * v_psi(Y, i / K_c; Z)
return Y
```

논문은 $K_p = K_c = 20$을 쓴다. 토큰 흐름의 비용은 $N$과 무관하고, 점 흐름은 스텝마다 $N'$개 점이 $M$개 토큰을 읽는다. 구현할 때 어긋나기 쉬운 지점은 다음과 같다.

- **재배열 대상**: 최적수송 결과로는 $Z_0$만 재배열한다. $Z_1$의 순서를 바꾸면 $\mathcal{L}_{\mathrm{cond}}$에서 다른 샘플의 $X$와 짝지어진다.
- **시간 변수**: $t_p$와 $t_c$는 따로 뽑는다. 추론에서 두 흐름이 순차적으로 실행되므로 두 시각을 묶을 이유가 없다.
- **적분 시각**: 오일러 적분은 각 구간의 왼쪽 끝 $i/K$에서 속도를 평가하며, $t=1$에서는 네트워크를 호출하지 않는다.
- **손실의 합과 평균**: 네 가중치가 모두 1이고 식 (12), (14), (18)은 제곱노름과 합으로 적혀 있다. 일부 항만 토큰이나 좌표에 대해 평균을 내면 같은 가중치라도 항 사이의 비율이 달라진다.
- **어텐션 스케일**: 식 (6)과 (8)은 쿼리·키 폭이 $C/8$인데도 $\sqrt{C}$로 나눈다. 내적 길이의 제곱근으로 나누는 어텐션 구현을 그대로 쓰면 소프트맥스의 온도가 식과 달라진다. 헤드 4개가 $C/8$을 나눠 갖는지, 헤드마다 $C/8$을 쓰는지도 식만으로는 정해지지 않는다.

학습에서 $v_\psi$가 보는 토큰은 인코더 사후분포의 표본이고, 추론에서 보는 토큰은 $v_\theta$가 적분해 낸 결과다. 토큰 흐름이 사후분포를 잘 따라가지 못하면 점 흐름은 학습 때 보지 못한 조건을 받는다. 알고리즘 1에는 $\mathcal{L}_{\mathrm{prior}}$의 기울기가 $Z_1$을 거쳐 인코더로 흐르는 것을 막는 단계가 없고 모든 파라미터를 함께 학습하므로, 인코더도 흐름이 맞추기 쉬운 토큰을 만들도록 압력을 받는다.

학습에는 NVIDIA A800 80G GPU 4장을 썼다. Adam($\beta_1=0.9$, $\beta_2=0.999$, 가중치 감쇠 없음)으로 배치 128, 4,000에폭을 돌리며, 학습률은 전반부에 $2 \times 10^{-3}$으로 고정하고 후반부에 0까지 선형으로 줄인다.

## ShapeNet 세 클래스에서 LION과 갈리는 칸

생성 실험은 ShapeNet의 airplane·chair·car를 대상으로 하며, 형상마다 2,048개 점을 샘플링한다. 지표는 충실도를 보는 MMD(minimum matching distance), 모드 붕괴를 보는 COV(coverage), 주변분포를 비교하는 JSD, 다양성과 품질을 함께 보는 1-NNA(1-nearest neighbor accuracy)다. 거리로는 Chamfer Distance(CD)와 Earth Mover's Distance(EMD)를 쓴다.

아래 표는 원문 Table 2에서 TokenFlow의 값과 비교 방법 중 가장 좋은 값을 나란히 놓은 것이다. MMD-CD는 $10^3$, MMD-EMD와 JSD는 $10^2$을 곱한 값이다.

| 클래스 | 지표 | TokenFlow | 비교 방법 중 최고 |
| --- | --- | ---: | --- |
| Chair | MMD-CD ↓ | 2.35 | 2.42 (PointFlow) |
| Chair | MMD-EMD ↓ | 7.63 | 7.85 (l-GAN EMD) |
| Chair | COV-CD (%) ↑ | 51.28 | 48.84 (PVD) |
| Chair | COV-EMD (%) ↑ | 51.37 | 50.60 (PVD) |
| Chair | JSD ↓ | 1.51 | 1.74 (PointFlow) |
| Airplane | MMD-CD ↓ | 0.211 | 0.217 (PointFlow) |
| Airplane | MMD-EMD ↓ | 3.07 | 3.24 (PointFlow) |
| Airplane | COV-CD (%) ↑ | 52.91 | 48.88 (PVD) |
| Airplane | COV-EMD (%) ↑ | 52.72 | 52.09 (PVD) |
| Airplane | JSD ↓ | 4.52 | 3.61 (l-GAN EMD) |
| Car | MMD-CD ↓ | 0.88 | 0.91 (PointFlow) |
| Car | MMD-EMD ↓ | 5.12 | 5.22 (PointFlow) |
| Car | COV-CD (%) ↑ | 49.75 | 45.74 (DPF-Net) |
| Car | COV-EMD (%) ↑ | 52.76 | 50.56 (PVD) |
| Car | JSD ↓ | 0.75 | 0.87 (PointFlow) |

TokenFlow는 airplane의 JSD를 제외한 모든 항목에서 앞선다. 다만 이 표에는 [LION](/posts/lion-latent-point-diffusion-models-for-3d-shape/), PSF, NSOT가 없다. 저자들은 여러 방법이 MMD·COV·JSD의 공식 결과를 제공하지 않아 비교 대상이 적다고 밝힌다. 최근 방법과의 비교는 1-NNA로 봐야 하며, 아래는 원문 Table 4에서 주요 행을 고른 것이다. 단위는 %이고 낮을수록 좋다.

| 방법 | Airplane CD | Airplane EMD | Car CD | Car EMD | Chair CD | Chair EMD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PointFlow | 75.68 | 70.74 | 60.65 | 62.36 | 62.84 | 60.57 |
| PVD | 73.82 | 64.81 | 54.55 | 53.83 | 56.26 | 53.32 |
| LION | 67.41 | 61.23 | **53.41** | 51.14 | **53.70** | 52.34 |
| PSF | 71.11 | 61.09 | 57.19 | 56.07 | 58.92 | 54.45 |
| NSOT | 68.64 | 61.85 | 59.66 | 53.55 | 55.51 | 57.63 |
| TokenFlow | **66.65** | **60.55** | 53.44 | **50.87** | 54.26 | **52.21** |

같은 2단계 계층을 CNF로 학습한 PointFlow와는 모든 열에서 차이가 크다. LION과의 차이는 작고 방향도 엇갈려, car와 chair의 CD에서는 LION이 앞선다. 표의 값은 방법마다 하나씩이므로 car CD의 53.44와 53.41 같은 차이가 학습 시드에 따른 변동보다 큰지는 이 표로 판단할 수 없다. 원문 Figure 2는 기존 여섯 방법의 샘플을 클래스마다 하나씩, TokenFlow의 샘플을 셋씩 보여준다. 서로 다른 형상을 나열한 정성 자료이므로 이런 작은 차이를 판정하는 근거로 쓰기는 어렵다.

토큰 표현은 분류로도 평가했다. ShapeNet 전체로 TokenFlow를 학습한 뒤 추출한 잠재 표현에 선형 SVM을 학습하는 방식이다. ModelNet10에서는 87.9%로 TGN의 87.7%보다 높고, ModelNet40에서는 93.9%로 DPM과 TGN의 94.2%, DualGAN의 94.1%보다 낮다. 토큰 집합을 어떤 형태의 입력 벡터로 만드느냐에 따라 SVM의 입력 차원이 달라지므로, 이 수치를 재현하려면 그 조건을 먼저 확인해야 한다.

원문 Figure 3은 잠재 코드를 계수 -0.2에서 1.2까지 바꿔 가며 보간하고 외삽한 결과다. 계수 0과 1의 형상은 윤곽이 뚜렷한 반면, 0.4와 0.6 부근에서는 점이 퍼져 부품의 경계가 흐려진다. 잠재 공간의 변화가 연속적이라는 것과 중간 지점이 온전한 형상이라는 것은 구분해서 봐야 한다.

## 토큰 64개까지 내려가다 128개에서 오르는 1-NNA

절제 실험은 airplane 클래스에서 컨텍스트 모듈과 토큰 수 $M$을 바꾼다. 먼저 인코더의 컨텍스트 모듈만 교체한 결과를 점근 비용과 함께 정리하면 다음과 같다.

| 컨텍스트 모듈 | 시간 | 메모리 | 1-NNA-CD (%) ↓ | 1-NNA-EMD (%) ↓ |
| --- | --- | --- | ---: | ---: |
| Transformer | $O(N^2C)$ | $O(N^2)$ | 72.43 | 68.91 |
| PointTransformer | $O(NkC)$ | $O(Nk)$ | 71.54 | 67.96 |
| Performer | $O(NC^2)$ | $O(NC)$ | 76.23 | 75.60 |
| CBA | $O(NMC)$ | $O(NM)$ | **66.65** | **60.55** |

저자들은 이 순위를 각 모듈이 점을 묶는 방식으로 설명한다. Transformer는 모든 점 쌍을 섞은 뒤 벡터 하나로 풀링하면서 점과 부품의 대응을 버린다. PointTransformer는 유클리드 거리로 이웃을 정하므로 서로 떨어진 의자 다리들이 한 묶음에 들어가지 못한다. Performer는 커널 근사 때문에 어텐션이 여러 점으로 퍼져 뚜렷한 묶음이 생기지 않는다. 이 설명은 결과와 양립하지만, 위 표가 측정한 것은 생성 품질이며 토큰과 부품의 대응을 직접 잰 값은 아니다.

메모리에 대한 설명은 설정값을 넣어 다시 볼 필요가 있다. 논문은 Performer가 CBA보다 메모리를 적게 쓰는 유일한 모듈이라고 적는다. 그런데 표의 차수에 $C=128$, $M=64$를 대입하면 $M < C$이므로 $O(NM)$이 $O(NC)$보다 작다. 상수항을 뺀 비교이므로 실제 사용량의 순서는 측정해야 알 수 있다.

토큰 수를 바꾼 결과는 다음과 같다.

| 토큰 수 | 1-NNA-CD (%) ↓ | 1-NNA-EMD (%) ↓ |
| --- | ---: | ---: |
| $M=1$ | 81.59 | 80.72 |
| $M=8$ | 76.57 | 73.68 |
| $M=32$ | 72.30 | 67.84 |
| $M=64$ | **66.65** | **60.55** |
| $M=128$ | 70.03 | 66.49 |

$M=1$은 토큰 사이의 교환이 사라져 기존 2단계 모델의 단일 벡터 코드에 해당한다. 토큰이 적으면 부품을 모두 담지 못한다. $M=128$에서 나빠지는 이유로 저자들은 남는 토큰의 중복, 같은 데이터로 더 높은 차원의 토큰 분포를 학습해야 하는 사전 흐름의 부담, 토큰 좌표 전체에 대해 합산되어 $M$과 함께 커지는 KL 항을 든다. 세 요인을 분리한 실험은 아니므로, $M$을 늘릴 때 $\lambda_{kl}$을 함께 조정하면 최적점이 옮겨 갈 가능성은 남아 있다.

두 표를 겹쳐 보면 표현의 형태와 집계 방식의 효과가 섞여 있다. 논문의 설명대로라면 Transformer 대조군은 벡터 하나로 풀링하는데, 1-NNA-CD가 72.43으로 $M=1$인 CBA의 81.59보다 낮다. 단일 벡터라는 조건이 같아도 집계 모듈에 따라 결과가 크게 다르다는 뜻이다. 따라서 $M=64$인 CBA와 Transformer의 차이를 토큰 집합 표현만의 효과로 돌리기는 어렵다. 이를 가르려면 대조군에도 같은 수의 토큰을 출력하게 한 비교가 필요하다.

## 절제 실험 밖에 있는 비대칭 투영과 최적수송 짝짓기

저자들이 기여로 든 두 설계는 점별 임베딩 뒤의 병목 배치와 $C/8$ 투영이다. 논문은 그 비용을 점근 차수로 비교하지만, $C/8$은 상수 배라 차수에 나타나지 않고 병목의 위치도 표에서 구분되지 않는다. 절제 실험은 모듈 전체와 $M$을 바꾸므로, 좌표에 병목을 바로 적용하거나 쿼리·키 폭을 $C$로 둔 경우에 품질이 어떻게 달라지는지는 보여주지 않는다. 최적수송 짝짓기, 엔트로피 항, 식 (15)의 두 갈래가 각각 기여하는 정도도 마찬가지다. 20스텝이면 충분하다는 주장 역시 경로가 직선이 되도록 학습했다는 논리에 기대고 있어, 스텝을 더 줄이려면 품질을 따로 측정해야 한다.

도입부의 동기와 구현 사이에도 구분할 점이 있다. 논문은 수송 초반에는 목표 형상의 정보가 적고 후반으로 갈수록 뚜렷해진다는 점에서 출발한다. 완성된 모델에서는 토큰 흐름이 끝난 뒤 점 흐름이 시작되며, 점 흐름이 진행되는 동안 $Z$는 바뀌지 않는다. 시간에 따라 전역 정보와 국소 정보의 비중을 조절할 여지는 AdaLN에 들어가는 $t$와, $Y_t$에 따라 달라지는 교차 어텐션 쿼리에 있다.

정량 생성 평가는 세 클래스와 2,048개 점에서 이루어졌다. 저자들은 55개 카테고리 전체로 학습한 모델의 생성 예시도 제시하지만 이는 정성 결과다. $O(NM)$의 이점은 $N$이 커질수록 뚜렷해지는 반면, 해상도나 형상의 복잡도가 올라갈 때 $M=64$가 계속 적절한지는 다시 정해야 한다. 저자들이 향후 과제로 든 것은 대규모 장면 수준 점구름과 멀티모달 조건부 생성이다.
