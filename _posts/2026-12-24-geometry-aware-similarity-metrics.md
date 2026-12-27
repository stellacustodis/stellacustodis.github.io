---
title: "Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds"
seo_title: "MSA 논문 리뷰: 신경망 표현의 내재 기하를 비교하는 거리"
date: 2026-12-24 23:58:00 +0900
permalink: /posts/geometry-aware-similarity-metrics/
categories:
  - AI
  - Paper Review
tags: [paper-review, representation-similarity, riemannian-geometry, information-geometry, diffusion]
description: "CKA와 Procrustes가 놓치는 표현의 내재 기하를 풀백 계량과 스펙트럼 비로 비교하는 MSA를 유도하고, rich/lazy 학습, RNN과 SSM, SDXL 가이던스 실험의 의미와 한계를 살펴본다."
related: [riemannian-metric-learning-closer-to-you-than-yo, understanding-the-latent-space-of-diffusion-mode, categorical-flow-matching-on-statistical-manifol, sdxl-improving-latent-diffusion-models-for-high]
paper:
  authors: "N Alex Cayco-Gajic, Arthur Pellegrino"
  venue: "NeurIPS 2026"
  presentation: "Oral"
  institutions: ["École Normale Supérieure"]
  url: "https://openreview.net/forum?id=evbVz4WWXN"
  arxiv: "https://arxiv.org/abs/2603.28764"
---

두 신경망이 같은 과제를 풀 때 내부 계산도 같은지 확인하려면 은닉층 표현을 비교해야 한다. 널리 쓰이는 CKA, RSA, Procrustes는 활성값이 상태 공간에 놓인 모양, 곧 외재 기하(extrinsic geometry)를 비교한다. 이 논문이 제안하는 계량 유사도 분석(metric similarity analysis, MSA)은 입력 다양체가 신경망을 지나며 늘어나고 휘어진 방식, 곧 내재 기하(intrinsic geometry)를 비교한다. 논문은 NeurIPS 2026 Main Track의 Best Paper 가운데 하나로 선정됐다.

## 평면과 스위스 롤은 같은 표현인가

2차원 입력을 한 신경망은 평면으로, 다른 신경망은 늘이지 않고 돌돌 만 스위스 롤로 표현했다고 하자. 표면을 따라 잰 거리와 각도는 두 표현에서 같지만, 활성값의 좌표는 크게 다르다. Procrustes는 회전으로 두 점구름을 맞춘 뒤 남는 차이를 재므로 둘을 다르다고 판정한다. 반대로 평면의 좌표만 안에서 비틀어 놓으면, 점들의 위치는 비슷한데 표면을 따라 잰 거리는 달라진다.

![평면과 스위스 롤, 평면과 비유클리드 평면의 내재·외재 유사도 비교](/assets/img/posts/geometry-aware-similarity-metrics/figure1.png){: w="600" }
_그림 1. 왼쪽 쌍은 내재 유사도(주황)가 높고 외재 유사도(검정)가 낮다. 오른쪽 쌍은 반대다._

부록 A1.5는 이 차이를 극단까지 밀어붙인다. $\mathcal M=[-1,1]^2$에서 다음 두 사상을 비교한다.

$$
\varphi_k^1(x)=(k\pi x_1,\;x_2,\;0),\qquad
\varphi_k^2(x)=(\cos k\pi x_1,\;\sin k\pi x_1,\;x_2)
$$

앞의 것은 길게 늘인 평면이고 뒤의 것은 원기둥에 $k$번 감은 면이다. 두 사상의 야코비안으로 $J^\top J$를 계산하면 모두 $\mathrm{diag}((k\pi)^2,1)$이므로 내재 기하는 정확히 같다. 반면 크기 조정까지 허용한 Procrustes 거리는 표본이 조밀한 극한에서 아래 값이 되어 $k$가 커질수록 1에 가까워진다.

$$
d_{\mathrm{Proc}}(\varphi_k^1,\varphi_k^2)=\sqrt{1-\frac{4}{k^2\pi^2+1}}
$$

논문은 반대 방향의 예도 구성해, 두 종류의 유사도가 임의로 크게 어긋날 수 있음을 보인다. 어느 쪽이 옳은지가 아니라 서로 다른 것을 잰다는 뜻이다.

## 풀백 계량: 입력의 작은 변화가 은닉층에서 얼마나 늘어나는가

신경망을 입력 다양체 $\mathcal M$에서 시작하는 합성 사상으로 쓴다. $\psi$는 입력을 픽셀 같은 관측 공간에 놓는 임베딩, $\varphi$는 비교할 은닉층까지의 신경망이다.

$$
\mathcal M \xrightarrow{\ \psi\ } \mathbb R^{n_{\mathrm{in}}}
\xrightarrow{\ \varphi\ } \mathbb R^{n}
$$

점 $p$에서 방향 $\mathbf v$로 조금 움직이면 은닉층에서는 $J(p)\mathbf v$만큼 움직인다. $J(p)$는 $\varphi\circ\psi$의 야코비안이다. 은닉층에서 잰 내적을 원래 접공간의 내적으로 가져온 것이 풀백 계량(pullback metric)이다.

$$
\langle \mathbf v_i,\mathbf v_j\rangle_p=\mathbf v_i^\top G(p)\,\mathbf v_j,
\qquad G(p)=J(p)^\top J(p)\in\mathbb R^{m\times m}
$$

$m$은 입력 다양체의 차원이다. 은닉층 폭이 달라도 $G(p)$의 크기는 $m\times m$으로 같으므로, 폭이 다른 두 신경망을 추가 정렬 없이 비교할 수 있다. 은닉 상태를 직교행렬 $Q$로 돌려도 $J^\top Q^\top QJ=J^\top J$이므로 값이 바뀌지 않는다. $J(p)$가 단사이면 $G(p)$는 대칭 양의 정부호(symmetric positive definite, SPD) 행렬이다.

## 스펙트럼 비: 두 계량을 0과 1 사이의 거리로 비교한다

남은 문제는 두 SPD 행렬 $G,G'$의 거리다. 성분을 그대로 빼면 좌표를 바꿀 때 값이 달라진다. 논문은 일반화 고유값 문제 $G\mathbf v_i=\lambda_iG'\mathbf v_i$를 풀고, 가장 큰 $\lambda_1$과 가장 작은 $\lambda_m$으로 스펙트럼 비(spectral ratio, SR)를 정의한다.

$$
d_{\mathrm{SR}}(G,G')=1-\sqrt{\frac{\lambda_m}{\lambda_1}}\in[0,1]
$$

$\lambda$는 같은 방향의 제곱 길이를 두 계량으로 잰 비율이다. 모든 방향에서 비율이 같으면 거리는 0이고, 한 방향만 유난히 늘어날수록 1에 가까워진다. 제곱근은 제곱 길이의 비율을 길이의 비율로 되돌린다.

이 정의에서 필요한 불변성이 따라 나온다.

- **좌표 변환**: 두 계량이 함께 $J_{kj}^\top GJ_{kj}$, $J_{kj}^\top G'J_{kj}$로 바뀌면 고유벡터는 달라져도 $\lambda_i$는 그대로다.
- **크기 조정**: $G$에 $s>0$를 곱하면 모든 $\lambda_i$가 $s$배가 되어 비율에서 소거된다.
- **대칭성**: $G$와 $G'$를 바꾸면 고유값이 역수가 되고 순서가 뒤집혀 $\lambda_m/\lambda_1$은 유지된다.

삼각부등식은 힐베르트 사영 거리(Hilbert projective metric)와의 관계로 짧게 확인할 수 있다. 논문은 각주에서 다음 관계를 제시한다.

$$
d_{\mathrm{SR}}=1-e^{-d_H/2},\qquad d_H=\log\frac{\lambda_1}{\lambda_m}
$$

$d_H$가 삼각부등식을 만족하고, $f(t)=1-e^{-t/2}$는 $f(0)=0$인 증가하는 오목함수다. 이런 함수를 씌워도 삼각부등식은 보존된다. 논문의 부록은 힐베르트 거리 이론에 기대지 않고 레일리 몫(Rayleigh quotient)의 상·하한으로 같은 결론을 증명한다.

## MSA: 점별 거리를 입력 다양체 전체에서 평균한다

두 신경망의 거리는 점마다 구한 SR을 입력 다양체에서 평균한 값이다.

$$
d_{\mathrm{MSA}}(\varphi^1,\varphi^2)
=\frac{1}{\mathrm{Vol}_g(\mathcal M)}
\int_{\mathcal M} d_{\mathrm{SR}}\!\left(G^{\varphi^1}(p),G^{\varphi^2}(p)\right)d\mathrm{vol}_g(p)
$$

$g$는 입력 다양체의 기준 계량이며, 논문은 이것이 입력 데이터의 표집 밀도와 맞는다고 가정한다. 유사도로 쓸 때는 $1-d_{\mathrm{MSA}}$를 쓴다. $G\ne G'$여도 거리가 0일 수 있으므로 엄밀하게는 의사거리(pseudodistance)다.

알고리즘 1을 야코비안 함수만 받는 형태로 옮기면 다음과 같다.

```python
import numpy as np
from scipy.linalg import eigh

def msa_distance(jac1, jac2, points, weights):
    """jac(p): (hidden_dim, m) 야코비안. 두 모델의 hidden_dim은 달라도 된다."""
    total = 0.0
    for p, w in zip(points, weights):
        J1, J2 = jac1(p), jac2(p)
        G1, G2 = J1.T @ J1, J2.T @ J2              # (m, m)
        lam = eigh(G1, G2, eigvals_only=True)      # 오름차순
        total += w * (1.0 - np.sqrt(lam[0] / lam[-1]))
    return total / np.sum(weights)
```

구현할 때 조심할 곳은 `G2`다. 야코비안의 계수가 $m$보다 작으면 `G2`가 특이행렬이 되어 일반화 고유값 문제의 전제가 깨진다. 특이값이 0에 가까운 점에서는 추정도 불안정해진다. 부록 A1.6은 야코비안의 추정 오차가 $\epsilon$ 이하일 때 MSA의 오차가 $O(\epsilon)$임을 보인다. 다만 그 계수에는 $1/(1-d_{\mathrm{SR}}(G^{\varphi^i},I_m))$의 평균이 들어 있어, 한 방향이 거의 눌린 표현일수록 한계가 느슨해진다.

## CKA가 방향별 변형을 놓치는 경우

부록 A1.7은 RBF 커널 CKA도 풀백 계량으로 쓸 수 있음을 보인다. 커널 폭이 0으로 가고 표본이 조밀한 극한에서 CKA는 다음 적분에 비례한다.

$$
\mathrm{CKA}(\varphi^1,\varphi^2)\propto
\int_{\mathcal M}\frac{1}{\sqrt{\det \bar G(p)}}\,d\mathrm{vol}_g(p),
\qquad \bar G=\tfrac12\left(G^{\varphi^1}+G^{\varphi^2}\right)
$$

두 계량을 산술평균한 뒤 행렬식만 남기므로 어느 방향이 늘어났는지는 사라진다. 논문의 예에서 $I_2$를 $\mathrm{diag}(c,c^{-1})$과 비교하든 $cI_2$와 비교하든 정규화한 CKA는 모두 $2\sqrt c/(1+c)$다. 앞의 것은 한 방향을 늘리고 다른 방향을 줄인 변형이고, 뒤의 것은 전체를 같은 비율로 키운 변형이다.

같은 예를 SR에 넣으면 차이가 드러난다. $\mathrm{diag}(c,c^{-1})$의 유사도는 $c>1$일 때 $\sqrt{c^{-1}/c}=1/c$이고, $cI_2$의 유사도는 1이다. 이 분석은 좁은 RBF 커널의 극한에 관한 것이므로 선형 CKA나 넓은 커널에 그대로 옮길 수는 없다.

논문은 여러 척도의 성질을 다음과 같이 비교한다. 왼쪽 세 열은 MSA의 틀에 서로 다른 SPD 거리를 넣은 경우이며, AIRM은 아핀 불변 리만 계량(affine-invariant Riemannian metric)이다.

| 성질 | MSA (SR) | MSA (AIRM) | MSA (Hilbert) | Procrustes | CKA | RSA |
|---|---|---|---|---|---|---|
| 회전 불변 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 크기 불변 | ✓ | × | ✓ | × | ✓ | ✓ |
| 유계 | ✓ | × | × | × | ✓ | ✓ |
| 내재 기하 | ✓ | ✓ | ✓ | × | × | × |

## Rich와 lazy 학습: 외재 유사도는 높고 내재 유사도는 낮다

첫 실험은 은닉층이 하나인 신경망으로 2차원 입력을 부채꼴 클래스로 분류한다. 초기 가중치의 표준편차를 0.1로 두면 특징을 학습하는 rich 체제가, 10으로 두면 무작위 초기화 근처에 머무는 lazy 체제가 된다. 입력 차원은 100, 은닉층 폭은 500이다.

![Rich와 lazy 신경망의 외재 기하와 내재 기하 비교](/assets/img/posts/geometry-aware-similarity-metrics/figure5.png){: w="800" }
_그림 2. PCA로 본 모양은 비슷하지만(b), 풀백 계량의 측지선 격자는 다르다(c). 논문 Figure 5._

Procrustes는 두 신경망을 거의 같다고 본다. MSA 유사도는 같은 체제 안에서 시드만 바꾼 경우보다 낮다. 점별 SR을 보면 차이는 주로 클래스 경계 근처에서 생긴다. Rich 신경망은 클래스 중심으로 점을 모으고 경계를 늘리지만, lazy 신경망은 학습 뒤에도 시드에 따라 정해진 초기 기하를 유지한다.

![MSA와 다른 척도로 비교한 학습 체제·과제·시드별 유사도](/assets/img/posts/geometry-aware-similarity-metrics/figure6.png){: w="650" }
_그림 3. 기준 모델과 공유하는 하이퍼파라미터가 늘수록 MSA 유사도가 고르게 커진다. 논문 Figure 6._

이 결과를 읽을 때 순위와 크기를 나눠야 한다. 부록 A3.2에 따르면 그림 3의 (b)에서 Procrustes, RSA, kCKA의 순위는 MSA와 같아 스피어만 상관이 모두 1이다. CCA는 0.74, 대칭화한 최소제곱은 0.8이다. 이 실험에서 MSA가 Procrustes, RSA, kCKA보다 나은 점은 모델을 다른 순서로 세운다는 데 있지 않다. 다른 척도가 1 근처에 몰아 놓은 차이를 넓은 범위로 펼쳐 보인다는 데 있다.

## RNN과 SSM: 시간까지 계량에 넣으면 동역학도 비교된다

두 번째 실험의 과제는 두 각도 $\theta_1,\theta_2$를 차례로 받아 지연 시간 동안 기억했다가 재현하는 것이다. 입력 다양체는 2차원 토러스다. 특정 시점의 표현만 비교할 때는 $2\times2$ 계량을 쓰고, 동역학까지 비교할 때는 상태의 시간 미분을 야코비안에 한 열로 추가해 $3\times3$ 계량을 만든다.

![RNN과 SSM의 시점별 유사도와 모델 간 유사도](/assets/img/posts/geometry-aware-similarity-metrics/figure7.png){: w="800" }
_그림 4. 지연 구간에서 RNN의 기하는 유지되고 SSM의 기하는 계속 변한다(c). f는 학습된 RNN을 기준으로 한 유사도다. 논문 Figure 7._

RNN은 지연 구간 내내 높은 자기 유사도를 유지했지만 SSM은 그렇지 않았다. 저자들은 선형 SSM 동역학이 고리나 토러스 모양의 끌개를 만들 수 없다는 점을 가능한 설명으로 든다. 여기서 SSM은 HiPPO로 초기화한 선형 블록 두 개를 비선형 함수와 잔차 연결로 이은 모델이다. [Mamba](/posts/mamba/)처럼 입력에 따라 전이가 바뀌는 모델에 같은 결론을 적용할 근거는 이 실험에 없다.

학습된 RNN을 기준으로 삼으면 척도마다 다른 정보를 쓴다는 점이 보인다. RSA는 학습 전 SSM과 학습 후 SSM에 비슷한 유사도를 준다. 동역학을 선형 연산자로 근사해 비교하는 DSA(dynamical similarity analysis)는 학습된 SSM보다 학습 전 RNN을 더 가깝게 본다. MSA는 학습 여부와 구조가 모두 같을 때 가장 높고, 둘 다 다를 때 가장 낮다. 이 실험에서는 MSA와 RSA, MSA와 DSA의 스피어만 상관이 모두 0.8이므로, rich/lazy 실험과 달리 순위 자체도 달라진다.

## SDXL: 프롬프트 다양체의 피셔 정보를 비교한다

확산 모델에서는 프롬프트 하나가 이미지 하나가 아니라 분포 하나를 정한다. 그래서 논문은 은닉층의 야코비안 대신 분포의 변화를 재는 피셔 정보 행렬(Fisher information matrix)을 계량으로 쓴다.

$$
I(\pi)=\mathbb E_{x\sim p_\pi}\!\left[\nabla_\pi\log p_\pi(x)\otimes\nabla_\pi\log p_\pi(x)\right]
$$

$I(\pi)$는 조건 $\pi$를 조금 움직일 때 생성 분포가 얼마나 달라지는지를 방향별로 나타낸다. 피셔 계량으로 분포 공간의 길이를 재는 관점은 [통계 다양체 위의 범주형 플로 매칭](/posts/categorical-flow-matching-on-statistical-manifol/)과 같다. 두 확산 모델이 조건 변수 $\pi$를 공유하면 각자의 $I(\pi)$를 SR로 비교하고 $\pi$에 대해 평균할 수 있다.

실험은 [SDXL](/posts/sdxl-improving-latent-diffusion-models-for-high/)에서 "green leaf", "blue leaf", "green branch", "blue branch"의 텍스트 임베딩 네 개를 쌍선형 보간해 2차원 다양체를 만든다.

![SDXL의 텍스트 임베딩 보간으로 만든 통계 다양체](/assets/img/posts/geometry-aware-similarity-metrics/figure9.png){: w="800" }
_그림 5. 네 프롬프트 임베딩을 보간한 좌표가 생성 분포의 좌표가 된다. 논문 Figure 9._

가이던스 실험은 조건부 출력과 빈 문자열 출력을 $\gamma$와 $1-\gamma$로 섞고, 가이던스가 없는 $\gamma=1$과 나머지 수준을 비교한다. 사용한 값은 1, 2.5, 4.0, 5.5, 7.0, 8.5다.

![확산 시점과 가이던스 수준에 따른 정보 기하의 유사도](/assets/img/posts/geometry-aware-similarity-metrics/figure10.png){: w="700" }
_그림 6. 시점 사이의 유사도(a), MDS 궤적(b), 가이던스가 없는 모델과의 유사도(c). 논문 Figure 10._

유사도는 $\gamma=2.5$에서 크게 떨어지고 5.5에서 가장 낮아진 뒤 다시 오른다. 가이던스를 키울수록 기하가 원래 모델에서 계속 멀어지는 단조로운 관계는 아니다. 논문은 이를 체계적인 변화로 보고 하이퍼파라미터 조정에 쓸 가능성을 언급하지만, 유사도와 이미지 품질·다양성 지표의 관계는 측정하지 않았다. 저자들도 확산 모델 실험의 주된 목적이 확장성을 보이는 데 있다고 적었다.

## 방향의 차이만 보는 척도에서 빠지는 정보

SR의 크기 불변성은 점마다 따로 작용한다. $G(p)$를 양의 함수 $\Omega(p)$배로 바꿔도 각 점의 SR은 그대로이므로, MSA는 등각 변환(conformal transformation)에 불변이다. 논문은 이를 장점으로 제시하면서 1차원 다양체에서는 방향이 하나뿐이라 MSA가 정보를 주지 못한다고 밝힌다.

이 성질은 2차원 이상에서도 해석을 제한한다. 한 신경망이 특정 영역을 모든 방향으로 똑같이 확대했다면, 표현의 해상도가 크게 달라져도 MSA 거리는 0이다. 저자들이 rich/lazy 실험에서 부피 밀도 $\sqrt{\det G}$와 디리클레 밀도를 함께 분석한 부록은 이 점에서 유용하다. 어느 영역이 얼마나 확대됐는지는 이런 양으로 따로 확인해야 한다.

SR은 고유값의 양 끝만 쓴다. $m$이 커지면 중간 고유값의 차이는 거리에 나타나지 않는다. 본문의 실험은 2차원 다양체와 여기에 시간을 더한 3차원에서 이뤄졌으므로, 고차원에서 이 선택이 어떤 영향을 주는지는 확인되지 않았다.

저자들이 밝힌 한계는 두 가지다. MSA는 신경망 함수 $\varphi$를 알아야 하므로, 신경 기록처럼 활성값만 있으면 먼저 매개변수 모델을 맞춰야 한다. 표본이 드문 데이터에는 RSA와 CKA가 더 잘 맞는다. 또 입력 다양체를 잘 알아야 하므로 자연 이미지처럼 차원이 높고 구조를 모르는 입력에서는 보간으로 만든 저차원 단면에 의존한다. ResNet18 실험도 이미지 세 장을 VAE 잠재 공간에서 보간한 단면을 썼다. 이때 결론은 선택한 단면에 한정된다.

활성값 표본만 있고 전체 배치를 비교하려면 CKA나 Procrustes가 여전히 맞는 도구다. 미분 가능한 모델과 의미가 분명한 저차원 조건 변수가 있고, 모델이 그 변수를 방향별로 어떻게 변형하는지 묻는다면 MSA가 맞는다. 확산 모델의 잠재 공간을 풀백 계량으로 분석한 [이전 연구](/posts/understanding-the-latent-space-of-diffusion-mode/)와 함께 보면, 한 모델 안에서 의미 있는 방향을 찾는 문제와 두 모델의 방향별 변형을 비교하는 문제를 구분할 수 있다.
