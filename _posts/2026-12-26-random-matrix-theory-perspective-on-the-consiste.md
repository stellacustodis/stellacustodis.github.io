---
title: "A Random Matrix Theory Perspective on the Consistency of Diffusion Models"
seo_title: "확산 모델 일관성 논문 리뷰: 랜덤 행렬 이론으로 본 이유"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/random-matrix-theory-perspective-on-the-consiste/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, random-matrix-theory, generalization, denoiser]
description: "겹치지 않는 데이터로 학습한 확산 모델이 같은 시드에서 비슷한 이미지를 내는 현상을 공유된 가우시안 통계로 설명하고, 유한 표본이 선형 디노이저와 샘플링 맵의 평균·분산에 주는 영향을 랜덤 행렬 이론으로 계산한 논문이다."
related: [edm, score-sde, dit]
paper:
  authors: "Binxu Wang, Jacob A. Zavatone-Veth, Cengiz Pehlevan"
  venue: "Proceedings of the 43rd International Conference on Machine Learning, PMLR 306, 2026"
  arxiv: "https://arxiv.org/abs/2602.02908"
---

같은 분포에서 뽑았지만 한 장도 겹치지 않는 두 데이터셋으로 확산 모델(diffusion model)을 각각 학습해도, 같은 노이즈 시드를 넣으면 비슷한 이미지가 나온다. 이 논문은 그 일관성의 상당 부분이 두 분할이 공유하는 평균과 공분산, 즉 가우시안 통계에서 나온다고 본다. 이어서 랜덤 행렬 이론(random matrix theory, RMT)으로 유한한 표본이 선형 디노이저와 샘플링 결과의 기댓값·분산을 어떻게 바꾸는지 계산하고, 그 예측이 UNet과 DiT에서 어디까지 맞는지 확인한다.

## 겹치지 않는 FFHQ 두 벌이 같은 얼굴을 그리는 이유

출발점은 FFHQ32에서 30,000장씩 겹치지 않는 분할 두 개를 만들고, EDM 프레임워크에서 UNet과 DiT를 분할마다 따로 학습한 실험이다. 결정론적 솔버로 같은 시드에서 샘플을 뽑으면 분할과 아키텍처가 달라도 결과가 닮는다. 픽셀 MSE로 재면 생성 이미지는 학습 집합의 최근접 이웃보다 다른 분할로 학습한 모델의 출력에 더 가깝다. 따라서 이 조건의 일관성은 학습 이미지를 외운 결과로 설명되지 않는다.

각 분할의 평균과 공분산만 쓰는 선형 가우시안 예측기도 비슷한 이미지를 낸다. 두 분할의 선형 예측은 서로 거의 같고, UNet·DiT 샘플과도 시각적으로 닮았다. 샘플 단위로는 가우시안 해에 가까운 샘플일수록 분할 간 일관성도 높았지만, 상관은 Pearson $r=0.244$로 강하지 않다.

![분할과 아키텍처가 다른 모델의 동일 시드 샘플과 쌍별 MSE](/assets/img/posts/random-matrix-theory-perspective-on-the-consiste/figure1.jpg){: w="700" }
_그림 1. 겹치지 않는 분할로 학습한 네 신경망과 선형 예측기의 샘플 비교. 오른쪽 MSE 행렬은 초기 노이즈 512개에 대한 평균이다._

공유 통계가 원인이라면, 통계를 일부러 어긋나게 했을 때 일관성이 깨져야 한다. 저자들은 FFHQ32를 두 번째 주성분(PC2) 투영값으로 층화해 평균이나 분산이 다른 3,000장짜리 분할을 만들었다. 이렇게 학습한 모델들은 무작위 분할로 학습한 모델들보다 분할 간 MSE가 컸다(논문 Figure 13, 14). 처음 두 모멘트의 일치가 신경망의 일관성에도 중요하다는 근거다. 한편 고차 통계까지 활용할 수 있는 심층 신경망은 선형 확산보다 분할 간 일관성이 낮다. 저자들은 선형 확산을 필요한 기준선으로 두고, 가우시안 통계부터 다르면 심층 모델도 일관된 샘플을 내지 못할 수 있다고 본다.

## 선형 디노이저에서는 표본 공분산만 흔들린다

모집단의 평균과 공분산을 $\mu\in\mathbb{R}^d$, $\Sigma\in\mathbb{R}^{d\times d}$, 표본 $n$개로 구한 값을 $\hat\mu$, $\hat\Sigma$라 하자. 노이즈 표준편차 $\sigma$에서 디노이저 $D$는 다음 디노이징 점수 매칭(denoising score matching, DSM) 손실을 최소화한다.

$$
\mathcal{L}_\sigma=\mathbb{E}_{x_0\sim p_0,\;z\sim\mathcal{N}(0,I)}\left\lVert D_\theta(x_0+\sigma z;\sigma)-x_0\right\rVert_2^2
$$

디노이저를 $D(x;\sigma)=W_\sigma x+b_\sigma$로 제한하면 이 손실은 선형 회귀가 되고, 학습 데이터는 1·2차 모멘트로만 해에 들어간다.

$$
D^*_{\hat\Sigma}(x;\sigma)=\hat\mu+(\hat\Sigma+\sigma^2I)^{-1}\hat\Sigma(x-\hat\mu)
\tag{2}
$$

공분산의 고유값이 $\lambda_k$인 방향의 계수는 $\lambda_k/(\lambda_k+\sigma^2)$다. 분산이 노이즈보다 큰 방향은 통과시키고 작은 방향은 평균으로 당긴다. 여기서 $\sigma^2$은 릿지(ridge) 회귀의 정규화 계수와 같은 자리에 있다.

샘플링은 확률 흐름 ODE $dx/d\sigma=-\sigma\nabla_x\log p(x;\sigma)$를 따른다. 선형 점수를 대입해 평균을 뺀 상태의 고유벡터 방향 성분 $c$만 보면 $dc/d\sigma=\sigma c/(\lambda_k+\sigma^2)$이고, 적분하면 $c(\sigma)\propto\sqrt{\lambda_k+\sigma^2}$이다. 이를 행렬로 모은 것이 식 (3)이다.

$$
x_{\hat\Sigma}(x_{\sigma_T},\sigma)=\hat\mu+(\hat\Sigma+\sigma^2I)^{1/2}(\hat\Sigma+\sigma_T^2I)^{-1/2}(x_{\sigma_T}-\hat\mu)
\tag{3}
$$

초기 노이즈 $x_{\sigma_T}$에서 최종 샘플로 가는 이 샘플링 맵이 데이터셋마다 얼마나 달라지는지가 곧 일관성 문제다. 이론은 $\hat\mu=\mu$로 두고 $\hat\Sigma$의 요동만 분석한다.

## 유한 표본은 노이즈 분산 σ²을 κ(σ²)로 키운다

핵심 도구는 결정론적 등가(deterministic equivalence)다. $d,n\to\infty$이고 $d/n\to\gamma$일 때, 랜덤 행렬 $\hat\Sigma$가 들어간 식을 모집단 $\Sigma$의 식으로 바꿔도 대각합 형태의 측정값이 같아진다. 아래에서 $\lambda$는 정규화 계수 자리에 들어가는 양수다.

$$
\hat\Sigma(\hat\Sigma+\lambda I)^{-1}\asymp\Sigma(\Sigma+\kappa(\lambda)I)^{-1}
\tag{DE}
$$

표본의 무작위성은 스칼라 $\kappa(\lambda)$ 하나로 흡수된다. $\kappa$는 다음 자기일관 방정식의 유일한 양의 해다. $\mathrm{tr}$은 $d$로 나눈 정규화 대각합이고, $\mathrm{Tr}$은 정규화하지 않은 대각합이다.

$$
\kappa(\lambda)-\lambda=\gamma\,\kappa(\lambda)\,\mathrm{tr}\!\left[\Sigma(\Sigma+\kappa(\lambda)I)^{-1}\right]
\tag{4}
$$

우변이 음수가 될 수 없으므로 $\kappa(\lambda)\ge\lambda$다. 디노이저에서는 $\lambda=\sigma^2$이므로 $\kappa(\sigma^2)$은 재정규화된 노이즈 분산이 된다. FFHQ 스펙트럼으로 계산하면 이 효과는 노이즈가 작을 때, 그리고 표본 수가 차원보다 훨씬 적을 때($\gamma\gg1$) 가장 두드러진다.

이후 식에는 자유도 함수가 반복해서 나온다.

$$
\mathrm{df}_1(\lambda)=\mathrm{Tr}[\Sigma(\Sigma+\lambda I)^{-1}],\qquad
\mathrm{df}_2(\lambda,\lambda')=\mathrm{Tr}[\Sigma^2(\Sigma+\lambda I)^{-1}(\Sigma+\lambda' I)^{-1}]
$$

$\mathrm{df}_2(\lambda)$는 두 인자가 같은 경우다. $\mathrm{df}_1$은 해당 정규화 수준에서 살아남는 유효 방향의 수로 읽을 수 있다. 식 (4)를 다시 쓰면 부록의 식 (16)이 된다.

$$
\mathrm{df}_1(\kappa)=\left(1-\frac{\lambda}{\kappa}\right)n<n
\tag{16}
$$

이 식은 $\kappa$가 커지는 까닭을 보여 준다. 표본이 $n$개면 유효 자유도가 $n$을 넘을 수 없으므로, 넘칠 상황에서는 $\kappa$가 커져 방향을 더 눌러야 한다. 식 (16)에서 $\lambda\to0$으로 보내면 결과가 더 분명하다. $n<\mathrm{rank}(\Sigma)$일 때 $\kappa$는 0으로 가지 않고 $\mathrm{df}_1(\kappa)=n$을 만족하는 양수에 머문다. 그림 2B에서 표본이 차원보다 적은 $\gamma=3$, $\gamma=10$ 곡선이 작은 $\sigma^2$에서 평평해지는 부분이 이 하한이다. 노이즈를 없애도 유효 노이즈는 남는다.

![노이즈 재정규화 곡선과 고유방향별 수축 계수](/assets/img/posts/random-matrix-theory-perspective-on-the-consiste/figure2.jpg){: w="800" }
_그림 2. FFHQ32 스펙트럼으로 계산한 κ(σ²)과 선형 디노이저의 수축. 수축 계수 비교는 n=1000, γ≈3.1 조건이다._

## 평균 디노이저는 중간 이하 분산 방향을 더 세게 누른다

식 (DE)를 식 (2)에 적용하면 고정된 방향 $v$에 대한 기댓값이 나온다.

$$
\mathbb{E}_{\hat\Sigma}\!\left[v^\top D^*_{\hat\Sigma}(x;\sigma)\right]\asymp v^\top\!\left[\mu+\Sigma(\Sigma+\kappa(\sigma^2)I)^{-1}(x-\mu)\right]
\tag{6}
$$

고차원 극한에서 유한 표본 디노이저의 평균은 노이즈 분산이 $\kappa(\sigma^2)$인 모집단 디노이저와 같다. 노이즈 수준에 따라 세기가 달라지는 릿지 벌점을 DSM 손실에 추가한 것과 같은 효과다.

모집단 해와의 차이를 고유벡터 $u_k$ 방향으로 보면 어느 모드가 손해를 보는지 드러난다.

$$
\mathbb{E}_{\hat\Sigma}\!\left[u_k^\top(D^*_{\hat\Sigma}-D^*_\Sigma)\right]\asymp\frac{\lambda_k(\kappa-\sigma^2)}{(\lambda_k+\sigma^2)(\lambda_k+\kappa)}\,u_k^\top(\mu-x)
$$

부호가 $\mu-x$ 쪽이므로 출력은 데이터셋 평균으로 더 당겨진다. 계수는 $\lambda_k=\sqrt{\sigma^2\kappa}$에서 최대이고, 그 값은 $(\sqrt\kappa-\sigma)/(\sqrt\kappa+\sigma)$다. 분산이 아주 큰 방향은 $\kappa$와 $\sigma^2$의 차이를 거의 느끼지 못하고, 분산이 0에 가까운 방향은 모집단 해에서도 이미 눌려 있다. 신호와 노이즈가 비등한 방향이 가장 큰 편향을 받는다. 낮은 노이즈 단계는 이미지의 고주파 세부와 연결되므로, 세부 모드를 제대로 배우려면 더 많은 표본이 필요하다는 예측으로 이어진다.

점수 함수에 옮길 때는 계수를 하나 더 챙겨야 한다. 점수의 기댓값은 $\frac{\kappa}{\sigma^2}(\Sigma+\kappa I)^{-1}(\mu-x)$와 등가다. 모집단 점수의 $\sigma^2$을 $\kappa$로 바꾸기만 하면 앞의 $\kappa/\sigma^2$이 빠진다.

## 두 디노이저가 갈라지는 방향과 위치

기댓값은 유한 표본의 편향을, 분산은 분할 간 불일치를 나타낸다. $y=x-\mu$로 두고 $(v^\top\hat\Sigma(\hat\Sigma+\sigma^2I)^{-1}y)^2$의 기댓값에 2점 등가식을 적용하면 항이 두 개 나온다. 첫 항은 1차 모멘트의 제곱과 같아서 분산을 계산할 때 소거되고, 두 번째 항만 남는다. 논문 식 (7)의 이차형식을 정의대로 펼쳐 쓰면 다음과 같다.

$$
\mathrm{Var}_{\hat\Sigma}\!\left[v^\top D^*_{\hat\Sigma}(x;\sigma)\right]\asymp
\frac{\kappa^2}{n-\mathrm{df}_2(\kappa)}
\left(v^\top(\Sigma+\kappa I)^{-2}\Sigma v\right)
\left((x-\mu)^\top(\Sigma+\kappa I)^{-2}\Sigma(x-\mu)\right)
\tag{7}
$$

여기서 $\kappa=\kappa(\sigma^2)$이다. 세 인자는 각각 전체 규모, 측정 방향에 대한 비등방성(anisotropy), 입력 위치에 대한 비균질성(inhomogeneity)을 맡는다.

**방향.** $v=u_k$이면 두 번째 인자는 $\chi(\lambda_k,\kappa)=\lambda_k/(\lambda_k+\kappa)^2$이다. $\lambda_k=\kappa$에서 최댓값 $1/(4\kappa)$을 갖는 종 모양이다. 노이즈 수준마다 분산이 $\kappa(\sigma^2)$과 비슷한 방향이 가장 불확실하다. $\kappa>\sigma^2$이므로 이 봉우리는 편향 계수가 최대인 $\sqrt{\sigma^2\kappa}$보다 고분산 쪽에 있다. FFHQ 선형 디노이저에서 높은 노이즈의 차이는 저주파 얼굴 윤곽으로, 낮은 노이즈의 차이는 고주파 패턴으로 나타난다.

**위치.** 노이즈가 섞인 입력은 $u_k$ 방향으로 대략 $\sqrt{\sigma^2+\lambda_k}$만큼 떨어져 있다. 이를 대입하면 세 번째 인자는 $(\sigma^2+\lambda_k)\chi(\lambda_k,\kappa)$이고, 이 값은 $\lambda_k$에 대해 단조 증가한다. 방향 인자와 같은 이차형식이지만, 입력의 크기가 함께 커지기 때문에 봉우리가 사라진다. 고분산 방향으로 멀리 놓인 입력일수록 두 디노이저의 답이 더 갈린다.

**규모.** 방향을 합하고 입력을 평균하면 스펙트럼, $n$, $\sigma^2$만의 함수가 남는다.

$$
\Delta(n,\sigma^2,\Lambda)=\frac{(\mathrm{df}_1(\kappa)-\mathrm{df}_2(\kappa))\left(\sigma^2\mathrm{df}_1(\kappa)+(\kappa-\sigma^2)\mathrm{df}_2(\kappa)\right)}{n-\mathrm{df}_2(\kappa)}
\tag{26}
$$

$n$이 크면 $\kappa\to\sigma^2$이고 분모는 $n$에 가까워져 $1/n$ 감소가 나온다. $n$이 작으면 $\kappa$ 자체가 $n$에 따라 변하므로 이 법칙에서 벗어난다.

![데이터 분할 간 선형 디노이저 편차의 방향·위치·표본 수 의존성](/assets/img/posts/random-matrix-theory-perspective-on-the-consiste/figure3.jpg){: w="800" }
_그림 3. FFHQ32에서 두 분할의 선형 디노이저가 어긋나는 구조. 방향별 편차는 고유값이 κ(σ²)과 맞는 곳에서 가장 크다._

독립이고 분포가 같은 두 추정값의 MSE 기댓값은 $2\,\mathrm{Var}$이므로, 분할 간 MSE와 비교할 때는 식 (7)에 2를 곱한다. 실험에 쓴 비중첩 분할은 독립 추출과 조금 다르지만, 저자들은 이론과 선형 디노이저의 결과가 일치한다는 점을 들어 이 차이를 무시할 만하다고 본다. 입력별 예측도 잘 맞아 $\sigma^2=1$, $n=1000$에서 Pearson $r=0.94$였다. 노이즈가 더 크면 예측이 덜 정확해지는데, 저자들은 이론이 무시한 $\hat\mu$의 차이를 원인으로 추정한다.

> 식 (7)은 $v$와 $x-\mu$가 특별히 정렬되지 않은 경우의 식이다. 둘이 강하게 정렬되면 $[v^\top\Sigma(\Sigma+\kappa I)^{-2}(x-\mu)]^2$에 비례하는 교환항이 같은 크기로 더해질 수 있다. 특정 방향을 골라 입력과 측정을 함께 맞추는 실험에는 그대로 쓰면 안 된다.
{: .prompt-warning }

### κ를 풀어 평균과 분산을 계산하는 순서

식 (4)를 $g(\kappa)=\kappa-z-\kappa\,\mathrm{df}_1(\kappa)/n=0$으로 옮기면 미분은 $g'(\kappa)=1-\mathrm{df}_2(\kappa)/n$이다. 식 (7)의 분모 $n-\mathrm{df}_2(\kappa)$가 여기서 다시 나온다. $g$는 $\kappa$에 대해 볼록하고 $g(0)=-z<0$이며, 해는 $z+\mathrm{Tr}(\Sigma)/n$을 넘지 않는다. 그래서 이 상계에서 뉴턴법을 시작하면 해로 단조롭게 내려간다. 아래는 식 (4), (6), (7)을 그대로 옮긴 예시 코드다.

```python
import numpy as np

def renormalized_noise(z, lam, n, tol=1e-10, max_iter=200):
    """z = sigma^2 > 0, lam: 모집단 공분산의 고유값 [d], n: 표본 수"""
    lam = np.asarray(lam, dtype=np.float64)
    kappa = z + lam.sum() / n                  # 해의 상계에서 시작
    for _ in range(max_iter):
        r = lam / (lam + kappa)                # [d]
        g = kappa - z - kappa * r.sum() / n    # r.sum() = df1(kappa)
        dg = 1.0 - (r ** 2).sum() / n          # 1 - df2(kappa) / n
        step = g / dg
        kappa -= step
        if abs(step) <= tol * kappa:
            break
    return kappa

def denoiser_mean_var(x, v, mu, U, lam, sigma2, n):
    """U: 고유벡터를 열로 갖는 [d, d] 행렬. x, v, mu: [d]"""
    kappa = renormalized_noise(sigma2, lam, n)
    y, a = U.T @ (x - mu), U.T @ v             # 고유기저 좌표 [d]
    shrink = lam / (lam + kappa)               # [d]
    weight = lam / (lam + kappa) ** 2          # [d]
    mean = v @ mu + (a * shrink * y).sum()     # 식 (6)
    df2 = (shrink ** 2).sum()
    # 식 (7)
    var = kappa ** 2 / (n - df2) * (weight * a ** 2).sum() * (weight * y ** 2).sum()
    return mean, var                           # 분할 간 MSE 예측은 2 * var
```

논문의 구현도 해석적 미분을 쓰는 뉴턴법이다. 다만 큰 $z$에서 시작해 직전 해를 다음 초기값으로 넘기며 작은 $z$로 내려간다. 여러 노이즈 수준을 한꺼번에 계산할 때 알맞은 방식이다. `lam`에는 모집단으로 간주할 분포의 고유값을 넣어야 한다. 논문은 FFHQ32의 경험적 스펙트럼을 극한 스펙트럼으로 놓고 $\kappa$를 계산했다. 학습에 쓴 표본 $n$개의 공분산 고유값을 대신 넣으면 유한 표본 효과가 이중으로 들어간다.

## 공분산의 제곱근을 분해식의 적분으로 바꾸기

최종 샘플을 다루려면 $\hat\Sigma^{1/2}$이 필요한데, 식 (DE)는 $(\hat\Sigma+\lambda I)^{-1}$ 형태에만 적용된다. 논문은 Balakrishnan의 분수 거듭제곱 공식으로 제곱근을 분해식(resolvent)의 적분으로 바꾼다.

$$
\hat\Sigma^{1/2}=\frac{2}{\pi}\int_0^\infty\hat\Sigma(\hat\Sigma+u^2I)^{-1}du
\asymp\frac{2}{\pi}\int_0^\infty\Sigma(\Sigma+\kappa(u^2)I)^{-1}du
$$

피적분 함수는 노이즈 표준편차가 $u$인 선형 디노이저의 계수 행렬이다. 제곱근은 이 계수를 모든 노이즈 수준에 걸쳐 적분하고 $2/\pi$를 곱한 값이 된다. 등가식이 $\lambda$에 대해 충분히 균일하게 성립한다고 가정하면 적분 안에서 식 (DE)를 그대로 쓸 수 있다.

$\sigma_T$가 크면 샘플링 맵은 정규화한 노이즈 $\bar x=(x_{\sigma_T}-\mu)/\sigma_T$에 대해 $\mu+\hat\Sigma^{1/2}\bar x$로 근사된다. $1/\sigma_T^2$로 전개할 때 버린 첫 보정항의 상대 크기는 공분산의 고유값이 $\lambda_k$인 방향에서 $\lambda_k/(2\sigma_T^2)$이므로 고분산 방향에서 가장 크다. 논문은 실제 확산 모델의 초기 노이즈 분산이 $\sigma_T^2\sim6000$으로 크다는 점을 근사의 근거로 든다. 이 근사에서 기댓값은 다음과 같다.

$$
\mathbb{E}_{\hat\Sigma}[x_{\hat\Sigma}(x_{\sigma_T},0)]\asymp\mu+\frac{2}{\pi}\int_0^\infty\Sigma\left(\Sigma+\kappa(u^2)I\right)^{-1}\bar x\,du
\tag{9}
$$

적분 구간의 모든 $u$에서 $\kappa(u^2)>u^2$이므로 $u_k$ 방향의 배율은 이상적인 값 $\sqrt{\lambda_k}$보다 작다. $\hat\Sigma$가 $\Sigma$의 불편추정량이어도 제곱근을 취하면 편향이 생긴다는 뜻이다. 생성 샘플은 평균 쪽으로 과수축(overshrinkage)되고, 저분산 방향의 생성 분산이 특히 줄어든다.

분산에는 서로 다른 두 노이즈 수준을 잇는 2점 등가식을 쓴다. $\kappa=\kappa(u^2)$, $\kappa'=\kappa(w^2)$로 두고 논문 식 (10)의 이차형식을 행렬 $M$으로 펼쳐 쓰면 다음과 같다. 원문은 두 번째 적분변수를 $v$로 쓰지만, 여기서는 측정 방향 $v$와 구별하려고 $w$로 적었다.

$$
\mathrm{Var}_{\hat\Sigma}[v^\top\hat\Sigma^{1/2}\bar x]\asymp\frac{4}{\pi^2}\int_0^\infty\!\!\int_0^\infty
\frac{\kappa\kappa'}{n-\mathrm{df}_2(\kappa,\kappa')}
\left(v^\top M v\right)\left(\bar x^\top M\bar x\right)du\,dw,
\qquad M=\Sigma(\Sigma+\kappa I)^{-1}(\Sigma+\kappa' I)^{-1}
\tag{10}
$$

식 (7)과 같은 세 인자 구조가 적분 안에 남고, 정렬에 따른 교환항을 뺀 일반적인 기여만 담는다는 조건도 같다. $u,w$를 고정하고 $v=u_k$로 두면 방향 인자는 $\lambda_k=\sqrt{\kappa\kappa'}$에서 최대다. 단일 디노이저의 $\lambda_k=\kappa$ 조건이 두 수준의 기하평균으로 바뀐 셈이다. 모든 수준을 적분한 최종 샘플에서는 절대 편차가 상위 고유공간에서 더 크다. 대신 상위 고유공간의 편차는 작은 $n$에서부터 바로 줄고, 하위 고유공간의 편차는 한동안 그대로 있다가 $n$이 더 커져야 줄기 시작한다.

![표본 수에 따른 샘플링 맵의 과수축과 고유대역별 분할 간 MSE](/assets/img/posts/random-matrix-theory-perspective-on-the-consiste/figure4.jpg){: w="800" }
_그림 4. 선형 확산의 최종 샘플에서 본 유한 표본 효과. 저분산 대역은 더 많은 표본을 쓴 뒤에야 분할 간 MSE가 감소한다._

수치 계산에서는 $u=\tan\theta$로 바꿔 $[0,\infty)$를 $[0,\pi/2)$로 옮기고 가우스–르장드르 구적법을 쓴다. 야코비안 $1/\cos^2\theta$를 곱해야 하고, $\kappa$는 $u$가 아니라 $u^2$에서 평가해야 한다.

유한한 $\sigma_T$에서는 $\hat\Sigma^{1/2}(\hat\Sigma+\sigma_T^2I)^{-1/2}$의 두 제곱근을 각각 적분으로 바꾼다. 같은 행렬의 분해식 두 개를 곱한 꼴은 차로 분해되므로 1점 등가식만으로 충분하다. 그 결과 피적분 함수에 $\frac{\kappa(\sigma_T^2+u^2)-\kappa(w^2)}{(\sigma_T^2+u^2)-w^2}$이 곱해진다. 분모가 0이 되는 지점은 극점이 아니며, 그곳에서 이 비율은 $\kappa$의 미분으로 수렴한다. 수치로 계산할 때는 0을 0으로 나누지 않도록 이 근처를 따로 처리해야 한다.

실험으로 이론을 검증할 때도 수치 문제가 생긴다. 표본이 적어 $\hat\Sigma$의 랭크가 부족하면 고유값 분해에서 음수 고유값이 나와 제곱근을 망칠 수 있다. 논문에 따르면 값을 잘라내도 작은 고유공간에 오차가 남았고, float64로 계산했을 때 이론과 가까워졌다. 확률 흐름 ODE를 $\sigma=0$까지 풀지 않고 $\sigma_0=0.002$에서 멈추면 생성 분산에 하한이 생겨 과수축이 약해진다는 점도 비교할 때 고려해야 한다.

## UNet과 DiT에서 맞은 예측과 흔들린 예측

심층 신경망 실험은 FFHQ, AFHQ, LSUN, CIFAR 계열에서 이뤄졌다. UNet은 전체 데이터셋에, DiT는 일부에 학습했다. 기본 설정은 표본 수 300~30,000의 비중첩 분할 두 개, 50,000스텝, 배치 256, Adam 학습률 $1\times10^{-4}$이며, 35스텝 Heun 솔버로 샘플링한다.

표본 수에 따라 두 구간이 나뉜다. $n\le1000$의 암기 구간에서는 모델이 학습 샘플을 대체로 재현한다. 선형 점수 모델은 개별 점을 외울 수 없으므로 이 구간은 이론의 적용 범위 밖이다. $n\ge3000$의 재정규화 구간에서는 생성 샘플과 학습 분할의 거리가 대조 분할과의 거리와 비슷해지고, $n$이 늘수록 선형 예측기에 가까워진다. FFHQ64 UNet에서는 $n=3000$까지 두 거리의 차이가 통계적으로 유의했고 $n=10{,}000$부터 유의하지 않았으므로(그림 5B), 경계에 놓인 $n=3000$을 암기가 완전히 끝난 지점으로 읽기는 어렵다. 전환 지점은 모델 용량과 해상도에 따라서도 달라진다.

과수축은 두 번째 구간에서 보인다. FFHQ64의 $n=3000$ 샘플은 질감과 배경이 매끈해지면서 평균 얼굴에 가까워졌고, 중간 이하 고유모드의 생성 분산이 모집단보다 작았다. 이 차이는 $n$이 30,000 근처일 때 사라졌다. 분할 간 편차의 감소도 주로 상위 고유공간에서 일어났다. 중간·하위 고유공간의 편차는 $n$을 늘려도 그대로이거나 오히려 커졌다. 저자들은 이를 하위 모드가 일관해지려면 더 많은 표본이 필요하다는 선형 이론의 예측과 부합하는 결과로 해석한다.

![표본 수에 따른 UNet 샘플, 최근접 이웃 거리, 고유모드별 분산과 편차](/assets/img/posts/random-matrix-theory-perspective-on-the-consiste/figure5.jpg){: w="700" }
_그림 5. 심층 신경망에서 본 암기 구간과 재정규화 구간. 시드별 예측 비교는 n=30,000에서 이뤄졌다._

어느 시드에서 분할 간 편차가 클지도 이론으로 예측할 수 있다. 이론값은 모집단 공분산과 $n$만으로 계산되며 분할이나 아키텍처 정보를 쓰지 않는다. 아래는 이론이 예측한 분산과 실제 분할 간 MSE의 Spearman 상관이다(논문 Figure 33~39). `–`는 해당 그림에 결과가 없는 조건이다.

| 데이터·모델 | n=300 | n=1,000 | n=3,000 | n=10,000 | n=30,000 | n=60,000 |
|---|---:|---:|---:|---:|---:|---:|
| FFHQ32 UNet | 0.10 | 0.11 | 0.13 | 0.30 | 0.39 | – |
| FFHQ32 DiT | 0.09 | 0.21 | 0.46 | 0.28 | 0.12 | – |
| FFHQ64 UNet | -0.01 | 0.03 | 0.03 | 0.19 | 0.33 | – |
| FFHQ64 DiT | 0.01 | 0.27 | 0.24 | 0.16 | 0.19 | – |
| CIFAR100 UNet | 0.07 | 0.14 | 0.24 | 0.24 | 0.42 (n=25,000) | – |
| LSUN bedroom32 UNet | 0.06 | 0.12 | 0.21 | 0.39 | 0.59 | 0.56 |
| LSUN bedroom64 UNet | 0.03 | 0.03 | 0.16 | 0.48 | 0.46 | 0.29 |
| LSUN church32 UNet | 0.05 | 0.13 | 0.11 | 0.29 | 0.44 | 0.24 |
| LSUN church64 UNet | 0.01 | 0.02 | 0.11 | 0.32 | 0.08 | 0.15 |

$n=300$에서 상관이 약하다는 점은 모든 행에서 같다. 저자들은 표본이 많은 비암기 구간에서 예측력이 대체로 강해진다고 정리하지만, 증가가 단조롭지는 않다. FFHQ32 DiT는 $n=3{,}000$의 0.46이 가장 높고 $n=30{,}000$에서 0.12로 내려간다. FFHQ64 DiT는 $n=1{,}000$의 0.27이, LSUN church64는 $n=10{,}000$의 0.32가 최고다. 초기 노이즈 시드를 어긋나게 짝지은 대조군에서는 상관이 사라졌으므로 신호 자체는 시드에 묶여 있다. 이 이론값은 어느 시드가 불안정할지 가리키는 약하거나 중간 정도의 신호로 쓰는 편이 적절하다.

절대 크기는 맞지 않는다. FFHQ64 UNet의 $n=30{,}000$ 산점도(그림 5F)에서 축 눈금은 이론의 MSE 예측이 0.0017~0.0021, 실제 MSE가 0.02~0.10이다. 저자들은 이 격차를 분할마다 달라지는 비선형 요인으로 해석한다.

학습 시간을 늘린 실험은 공유 통계 가설을 다른 각도에서 뒷받침한다. FFHQ64 UNet을 250,000스텝까지 학습하면 샘플은 처음에 선형 예측기로 다가갔다가 나중에 멀어지고, 그때 분할 간 일관성도 함께 떨어진다. 표본이 적은 암기 구간에서는 더 일찍, 더 크게 벗어난다.

## 가우시안 기준선으로 말할 수 있는 범위

이 이론의 실용적인 쓰임은 재현성의 기준선이다. 모집단 공분산의 스펙트럼과 $n$만 있으면 어느 고유대역이 표본 부족의 영향을 크게 받는지, 어느 노이즈 수준에서 수축이 심한지를 신경망 학습 없이 계산할 수 있다. 신경망에서 같은 것을 확인하려면 데이터셋 크기와 분할마다 따로 학습해야 한다. 논문이 밝힌 비용은 A100 또는 H100에서 $32\times32$ 모델이 보통 5~8시간, FFHQ64 DiT가 회당 약 24시간이다.

계산의 전제는 데이터가 $x_i=\mu+\Sigma^{1/2}z_i$ 꼴의 표본 공분산 모형이나 같은 등가식이 성립하는 보편성 부류를 따르고, 측정 방향과 입력이 $\hat\Sigma$와 독립이라는 것이다. 여기에 $\hat\mu=\mu$ 가정과 교환항 생략이 더해지므로, 평균 추정 오차가 크거나 입력과 측정 방향을 일부러 맞춘 상황에서는 예측이 어긋날 수 있다. 논문이 유도한 유한 $\sigma_T$ 식은 샘플링 맵의 기댓값에 대한 것이고, 분산은 $\sigma_T\to\infty$ 근사로 다룬다.

저자들은 선형 대리 모형이 표현력 높은 모델의 변동을 과소평가하고 아키텍처별 귀납 편향을 담지 못한다고 밝힌다. 이론을 랜덤 피처 모델로 확장하면 암기에서 재정규화로 넘어가는 전환을 더 잘 설명하고, 모델 용량에 따라 필요한 표본 수가 어떻게 달라지는지 정량화하는 데 도움이 될 것으로 본다.

선형 이론이 비선형 신경망에도 일부 통하는 까닭은 노이즈 수준으로 설명한다. 높은 노이즈에서는 선형 가우시안 점수 근사가 대체로 정확하고, 샘플의 고분산·저주파 성분은 주로 이 구간에서 정해진다. 그래서 신경망도 공유된 가우시안 구조의 안정성을 물려받을 수 있다는 것이다. 다른 생성 모델과의 차이로는 학습 대상의 유일성을 든다. 점수 함수 $\nabla\log p(x;\sigma)$는 분포가 정해지면 하나로 결정되지만, VAE와 GAN의 잠재 공간은 직교 변환을 해도 생성 분포가 같다. 독립적으로 학습한 두 모델의 잠재 좌표가 서로 회전되어 있을 수 있으므로, 같은 잠재 벡터가 비슷한 출력을 낸다는 보장이 없다. VAE·GAN의 일관성에 대한 본격적인 분석은 후속 과제로 남아 있다.

샘플링 맵이 공분산에 묶여 있다면 초기 노이즈의 각 방향이 결과에 미치는 영향도 다르다. FFHQ64 UNet에서 상위 50개 고유공간의 노이즈를 줄이면 배경이 회색으로 단순해지고, 키우면 아티팩트가 늘었다. 하위 200개 고유공간을 조작했을 때는 눈에 띄는 변화가 거의 없었다. 저자들은 이 구조가 특정 시드에서 더 좋은 결과가 나오는 현상을 설명할 수도 있다고 보지만, 이 논문에서 검증한 내용은 아니다.
