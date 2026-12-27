---
title: "Assessing Generative Models via Precision and Recall"
seo_title: "생성 모델 Precision·Recall 논문 리뷰: FID 하나로 부족한 이유"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/assessing-generative-models-via-precision-and-re/
categories:
  - AI
  - Paper Review
tags: [paper-review, generative-model, evaluation-metric, precision-recall, gan]
description: "숫자 하나로 요약되던 생성모델 평가를 precision과 recall 두 축으로 나누는 PRD 정의, 두 히스토그램의 점별 최솟값 합으로 PRD 곡선을 계산하는 알고리즘, FID가 비슷한 GAN과 VAE를 구별한 실험을 정리한다."
related: [auto-encoding-variational-bayes]
paper:
  authors: "Mehdi S. M. Sajjadi, Olivier Bachem, Mario Lucic, Olivier Bousquet, Sylvain Gelly"
  venue: "NeurIPS 2018"
  presentation: "Poster"
  institutions: ["Max Planck Institute for Intelligent Systems", "Google Brain"]
  notable_authors: ["Sylvain Gelly"]
  code: "https://github.com/msmsajjadi/precision-recall-distributions"
---

FID나 IS처럼 숫자 하나로 생성모델을 평가하면, 샘플 품질이 낮은 모델과 목표 분포의 일부를 빠뜨린 모델이 비슷한 점수를 받을 수 있다. Sajjadi 등(NeurIPS 2018)은 기준 분포 $P$와 학습된 분포 $Q$의 차이를 정밀도(precision)와 재현율(recall)의 두 축으로 나눈다. 이를 위해 두 분포를 혼합분포(mixture)로 분해하는 정의를 세우고, 두 값의 트레이드오프를 PRD(Precision and Recall for Distributions) 곡선으로 그린다. 논문의 Theorem 2가 이 정의를 점별 $\min$ 연산의 합으로 바꾸므로, 곡선은 두 히스토그램만으로 계산된다. 저자들은 이 계산을 사전학습 특징 공간의 클러스터 히스토그램에 적용해 GAN과 VAE를 비교한다.

## 비슷한 FID를 받은 GAN들이 서로 다르게 실패하는 방식

[VAE](/posts/auto-encoding-variational-bayes/)와 GAN 같은 심층 생성모델은 샘플을 뽑을 수는 있지만, 분포가 암묵적으로만 정해져 있어 우도(likelihood)를 효율적으로 계산하기 어렵다. 논문은 우도를 계산할 수 있더라도 고차원 문제에서는 우도가 부적절하거나 오해를 낳을 수 있다는 선행 지적을 근거로 든다. 그래서 실제 평가에서는 대리 지표가 쓰인다.

대표적인 대리 지표 두 개는 성격이 다르다. Inception Score(IS)는 의미 있는 물체를 담은 샘플이라면 분류기의 조건부 레이블 분포 $p(y\mid x)$는 엔트로피가 낮고, 데이터 전체의 레이블 분포 $p(y)$는 엔트로피가 높아야 한다는 직관을 KL 발산 기댓값의 지수로 묶는다. IS는 ImageNet으로 학습한 Inception 분류기로 계산하고 레이블된 데이터셋을 전제하며, 기준 분포를 참조하지 않는다. Fréchet Inception Distance(FID)는 레이블이 필요 없다. 샘플을 Inception 네트워크의 특정 층 특징으로 옮긴 뒤 두 샘플 집합에 각각 다변량 가우시안을 맞추고 다음 거리를 잰다.

$$
\mathrm{FID}(x, g) = \lVert \mu_x - \mu_g \rVert_2^2 + \mathrm{Tr}\left(\Sigma_x + \Sigma_g - 2(\Sigma_x \Sigma_g)^{1/2}\right)
$$

$\mu$와 $\Sigma$는 각 샘플 집합의 평균과 공분산이다. 논문은 FID가 이미지 손상에 강건하고 샘플의 시각적 충실도와 상관이 높으며, 가짜 모드가 추가되는 경우와 모드가 빠지는 경우 모두에 민감하다고 정리한다. FID의 비편향 대안인 Kernel Inception Distance에 대해서는, 비편향이지만 FID와의 Spearman 순위 상관이 매우 높다는 결과를 인용한다.

이 지표들은 모두 숫자 하나만 낸다. 그림 1의 MNIST GAN 두 개는 FID가 32와 29이고, CelebA GAN 두 개는 65와 62다. 점수는 비슷하지만 샘플은 다르다. MNIST 왼쪽 모델은 사실적인 숫자를 만들지만 일부 숫자만 생성한다. 오른쪽 모델은 모든 숫자를 덮는 것처럼 보이지만 품질이 낮다. CelebA에서도 왼쪽 모델은 그럴듯한 얼굴을 만들지만 어두운 이미지가 지나치게 많고, 오른쪽 모델은 아티팩트가 더 많은 대신 이미지가 더 다양하다.

![MNIST와 CelebA에서 FID가 비슷한 GAN 쌍의 샘플과 PRD 곡선](/assets/img/posts/assessing-generative-models-via-precision-and-re/figure1.jpg){: w="800" }
_그림 1. 원 논문 Figure 1. 왼쪽과 오른쪽은 MNIST(위)와 CelebA(아래)에서 FID가 비슷한 GAN 쌍의 샘플이고, 가운데는 네 모델의 PRD 곡선이다. 논문은 왼쪽 모델들이 오른쪽 모델들보다 precision이 높고 recall이 낮다고 설명한다._

실제 샘플과 생성 샘플을 가르는 분류기를 학습해 그 테스트 정확도를 품질의 대리값으로 쓰는 방법도 있다. 이 방식은 모델마다 분류기를 새로 학습해야 하고, 분류기가 거의 보이지 않는 아티팩트 같은 차원 하나만 잡아 높은 정확도를 내면 더 나은 모델을 더 낮게 평가할 위험이 있다. 저자들은 생성모델 평가에 흔히 쓰이는 지표가 모두 점수나 거리 하나만 낸다고 본다. 앞서 Lucic 등의 대규모 GAN 비교 연구("Are GANs Created Equal? A Large-Scale Study")가 실제 데이터 다양체까지의 거리를 precision과 recall의 대리값으로 썼지만, 이 값은 합성 데이터셋에서만 계산되었고 더 복잡한 데이터셋에서는 계산할 수 없다. 이 논문은 precision과 recall을 분포 자체에 대해 정의하고 샘플만으로 계산하는 방식을 제안한다.

## 지지집합 교집합 S와 공통 성분 μ로 쪼갠 두 분포

정의는 유한 상태 공간 $\Omega$ 위의 분포에서 시작한다. 지지집합(support)은 $\mathrm{supp}(P)=\{\omega\in\Omega \mid P(\omega)>0\}$이고, 두 지지집합의 교집합 $S=\mathrm{supp}(P)\cap\mathrm{supp}(Q)$는 비어 있지 않다고 둔다. 저자들의 직관에 따르면 precision은 "$Q$의 얼마만큼을 $P$의 일부가 생성할 수 있는가"를, recall은 "$P$의 얼마만큼을 $Q$의 일부가 생성할 수 있는가"를 재야 한다.

식 (1)은 각 분포를 $S$ 안과 밖으로 가른다. 어떤 $\bar\alpha,\bar\beta\in(0,1]$에 대해

$$
P = \bar{\beta} P_S + (1 - \bar{\beta}) P_{\overline{S}} \quad \text{and} \quad Q = \bar{\alpha} Q_S + (1 - \bar{\alpha}) Q_{\overline{S}}. \tag{1}
$$

로 쓴다. $P_S$와 $Q_S$는 $S$ 위의 확률분포이고, $P_{\overline{S}}$와 $Q_{\overline{S}}$는 $S$의 여집합 위에 정의된 성분이다. $P_{\overline{S}}$는 $Q$가 생성할 수 없는 $P$의 부분이므로 그 가중치 $1-\bar\beta$를 recall 손실로 본다. 같은 이유로 $Q_{\overline{S}}$는 $P$가 생성할 수 없는 $Q$의 부분이고, $1-\bar\alpha$는 precision 손실이다. $P_S=Q_S$, 즉 두 분포가 $S$ 위에서 배율을 제외하면 일치하는 경우에는 $(\bar\alpha,\bar\beta)$ 두 숫자로 차이를 요약할 수 있다.

$P_S\neq Q_S$이면 $S$ 안의 차이를 precision 손실로 볼지 recall 손실로 볼지 하나로 정할 수 없다. $Q_S$가 $P_S$를 충분히 덮지 못한 것인지, 불필요한 잡음을 만든 것인지의 문제다. 저자들은 이진 분류의 PR 곡선에서 착안해, 하나의 배분을 고르지 않고 가능한 트레이드오프 전체를 제시한다. 이를 위해 $S$ 위의 분포 $\mu$를 $P_S$와 $Q_S$의 "참 공통 성분"으로 두고 두 분포를 다시 쪼갠다.

$$
P_S = \beta' \mu + (1 - \beta') P_\mu \quad \text{and} \quad Q_S = \alpha' \mu + (1 - \alpha') Q_\mu. \tag{2}
$$

$P_\mu$는 $P_S$ 중 $Q_S$가 놓친 부분이므로 recall 손실로 센다. $Q_\mu$는 $Q_S$의 잡음이므로 precision 손실로 센다. $\mu$를 바꾸면 손실이 두 쪽 사이에서 옮겨 가며 트레이드오프가 생긴다. 이진 분류의 PR 곡선에서는 임계값마다 다른 분류기가 대응하지만, PRD 곡선 위의 점들은 서로 다른 모델이나 분포를 뜻하지 않는다. 논문은 PRD 곡선을 한 모델이 목표 분포에 대해 갖는 특성의 기술로 규정한다.

두 분해를 합친 것이 정의 1이다. $\alpha,\beta\in(0,1]$에 대해 다음을 만족하는 분포 $\mu,\nu_P,\nu_Q$가 존재하면, $Q$는 $P$에 대해 recall $\beta$에서 precision $\alpha$를 갖는다.

$$
P = \beta \mu + (1 - \beta) \nu_P \quad \text{and} \quad Q = \alpha \mu + (1 - \alpha) \nu_Q. \tag{3}
$$

식 (2)를 식 (1)에 대입하면 $\mu$의 계수는 $P$ 쪽에서 $\bar\beta\beta'$, $Q$ 쪽에서 $\bar\alpha\alpha'$가 되고, 나머지 성분을 정규화한 것이 $\nu_P$와 $\nu_Q$다. 논문도 $\nu_P$를 식 (1)의 $P_{\overline{S}}$와 식 (2)의 $P_\mu$를 함께 담은 "$Q$가 놓친 $P$"로, $\nu_Q$를 $Q_{\overline{S}}$와 $Q_\mu$를 함께 담은 "$Q$의 잡음"으로 설명한다. 정의 2는 정의 1을 만족하는 모든 $(\alpha,\beta)$와 원점 $(0,0)$을 모은 집합을 $\mathrm{PRD}(Q,P)$로 부른다. 논문은 단순화를 위해 유한 상태 공간을 택했고, 이 개념을 임의의 분포로 확장할 수 있다고 적는다.

## PRD 집합의 여섯 가지 성질과 장난감 예시 (a)–(f)

논문은 장난감 분포 쌍(원 논문 Figure 2)으로 정의가 지켜야 할 동작을 먼저 제시한다. (a) $P$가 두 모드를 갖고 $Q$가 그중 하나만 잡으면 precision은 완전하고 recall은 제한된다. (b) 반대 경우에는 recall이 완전하고 precision이 제한된다. (c) $Q=P$이면 두 값이 모두 완전하다. (d) 지지집합이 겹치지 않으면 두 값이 모두 0이다. Theorem 1은 유한 상태 공간 위의 $\mathrm{PRD}(Q,P)$가 다음 성질을 가짐을 보이며, 증명은 논문 부록 A.1에 있다.

$$
\begin{aligned}
&(i)\quad (1, 1) \in \mathrm{PRD}(Q, P) \iff Q = P \\
&(ii)\quad \mathrm{PRD}(Q, P) = \{(0, 0)\} \iff \mathrm{supp}(Q) \cap \mathrm{supp}(P) = \emptyset \\
&(iii)\quad Q(\mathrm{supp}(P)) = \bar{\alpha} = \max_{(\alpha, \beta) \in \mathrm{PRD}(Q, P)} \alpha \\
&(iv)\quad P(\mathrm{supp}(Q)) = \bar{\beta} = \max_{(\alpha, \beta) \in \mathrm{PRD}(Q, P)} \beta \\
&(v)\quad (\alpha', \beta') \in \mathrm{PRD}(Q, P) \text{ if } \alpha' \in (0, \alpha],\ \beta' \in (0, \beta],\ (\alpha, \beta) \in \mathrm{PRD}(Q, P) \\
&(vi)\quad (\alpha, \beta) \in \mathrm{PRD}(Q, P) \iff (\beta, \alpha) \in \mathrm{PRD}(P, Q)
\end{aligned}
$$

(i)은 동등성, (ii)는 서로소 지지집합, (iii)과 (iv)는 최대 precision과 최대 recall, (v)는 단조성, (vi)은 쌍대성에 관한 성질이다. (i)과 (v)를 함께 쓰면 $Q=P$일 때 $(1,1)$이 집합에 들어가고, 단조성에 의해 $(0,1]^2$ 전체가 집합에 포함된다. 논문은 반대로 집합이 단위 정사각형의 내부를 포함하면 $Q=P$임이 보장된다고 정리한다. 이것이 예시 (c)에 해당한다. (ii)는 겹침이 없으면 집합이 원점 하나로 줄어든다는 성질이며 예시 (d)에 해당한다.

(iii)과 (iv)는 식 (1)의 가중치가 달성 가능한 precision과 recall의 최댓값임을 말한다. $S=\mathrm{supp}(P)\cap\mathrm{supp}(Q)$이므로 $Q$의 $S$ 위 질량은 $Q(\mathrm{supp}(P))$와 같다. 즉 "$P$가 질량을 두는 곳에 놓인 $Q$의 비율"이 달성 가능한 최대 precision이다. 예시 (a)의 $Q$는 최대 precision 1과 최대 recall 0.5를 갖고, (b)의 $Q$는 최대 recall 1과 최대 precision 0.5를 갖는다. 논문은 FID 같은 대칭적 평가 방법이 크게 다른 (a)와 (b)에 같은 점수를 준다고 지적한다. (vi)의 쌍대성은 이 비대칭이 어디서 오는지 보여 준다. $Q$의 $P$에 대한 precision은 $P$의 $Q$에 대한 recall과 같으므로, 두 인자를 맞바꾸면 축이 서로 바뀐다. 인자를 바꿔도 값이 같은 대칭 거리로는 이 방향 정보를 담을 수 없다고 해석할 수 있다.

예시 (e)와 (f)는 곡선 전체가 필요한 이유를 보여 준다. 두 경우 모두 $P$와 $Q$의 지지집합이 같으므로 (iii)과 (iv)에 의해 최대 precision과 최대 recall이 둘 다 1이고, 최댓값만으로는 두 경우가 구별되지 않는다. 그러나 $S$ 위에서 분포 모양이 다르므로 (e)의 $Q$는 precision이 높고 recall이 낮은 쪽으로, (f)의 $Q$는 그 반대쪽으로 PRD 집합이 치우친다. 논문은 (e)와 (f)를 (a)와 (b)에 잡음이 섞인 형태로 본다.

![장난감 예시 (a)–(e)에 대한 PRD 집합](/assets/img/posts/assessing-generative-models-via-precision-and-re/figure2.png){: w="700" }
_그림 2. 원 논문 Figure 3 중 예시 (a)–(e)의 PRD(Q, P). 가로축은 recall β, 세로축은 precision α이고 칠해진 영역이 달성 가능한 쌍이다. (a)는 recall 0.5까지, (b)는 precision 0.5까지만 칠해지고 (d)는 원점만 남는다._

## min(λP, Q)의 합으로 바뀐 존재 조건과 각도 격자

정의 1을 그대로 계산하려면 가능한 모든 $(\alpha,\beta)$에 대해 적절한 $\mu,\nu_P,\nu_Q$가 존재하는지 확인해야 한다. Theorem 2는 이 존재 조건을 분포의 점별 최솟값 합으로 바꾼다. $\lambda>0$에 대해

$$
\alpha(\lambda) = \sum_{\omega \in \Omega} \min (\lambda P(\omega), Q(\omega)) \quad \text{and} \quad \beta(\lambda) = \sum_{\omega \in \Omega} \min \left(P(\omega), \frac{Q(\omega)}{\lambda}\right) \tag{4}
$$

로 정의하면 다음이 성립한다.

$$
\mathrm{PRD}(Q, P) = \{(\theta \alpha(\lambda), \theta \beta(\lambda)) \mid \lambda \in (0, \infty),\ \theta \in [0, 1]\}.
$$

논문의 증명은 부록 A.2에 있다. 아래 전개는 정의 1에서 같은 결론의 구조를 확인하는 해설이다. 식 (3)에서 $\nu_P,\nu_Q$는 음이 아닌 분포이므로 모든 $\omega$에서 $\beta\mu(\omega)\le P(\omega)$와 $\alpha\mu(\omega)\le Q(\omega)$가 성립한다. 따라서 $\mu(\omega)\le\min(P(\omega)/\beta,\,Q(\omega)/\alpha)$다. 이 부등식은 $\mu$가 $S$ 밖에 질량을 둘 수 없다는 사실도 함께 포함한다. 양변을 $\omega$에 대해 더하고 $\sum_\omega\mu(\omega)=1$과 $\lambda=\alpha/\beta$를 쓰면 다음을 얻는다.

$$
\alpha \le \sum_{\omega}\min\!\left(\frac{\alpha}{\beta}P(\omega),\,Q(\omega)\right)=\alpha(\lambda),
\qquad
\beta=\frac{\alpha}{\lambda}\le\frac{\alpha(\lambda)}{\lambda}=\beta(\lambda).
$$

마지막 등호는 $\min(\lambda P,Q)=\lambda\min(P,Q/\lambda)$에서 나오는 관계 $\alpha(\lambda)=\lambda\beta(\lambda)$다. 즉 기울기 $\lambda$인 반직선 위에서 달성 가능한 점은 $(\alpha(\lambda),\beta(\lambda))$를 넘을 수 없다. 반대로 $\mu^*(\omega)=\min(\lambda P(\omega),Q(\omega))/\alpha(\lambda)$로 두면 $\alpha(\lambda)\mu^*\le Q$이고 $\beta(\lambda)\mu^*=\min(P,Q/\lambda)\le P$다. 남는 질량을 각각 정규화해 $\nu_Q$와 $\nu_P$로 쓰면 끝점 자체가 정의 1을 만족한다. 이 구성에는 $\alpha(\lambda)>0$, 즉 $S$가 비어 있지 않다는 조건이 필요하다. 끝점이 집합에 들어가므로 (v)의 단조성에 의해 원점까지의 선분이 채워진다. Theorem 2의 $\theta$는 그 선분 위의 위치를 나타낸다.

$\mu^*$는 $\lambda$배한 $P$와 $Q$가 점별로 겹치는 부분을 정규화한 분포다. $\lambda$가 커지면 $P$ 쪽 제약이 느슨해지므로 $\alpha(\lambda)$는 줄지 않고 $\beta(\lambda)$는 늘지 않는다. 극한도 Theorem 1과 맞는다. $\lambda\to\infty$이면 $P(\omega)>0$인 상태에서 $\min(\lambda P(\omega),Q(\omega))\to Q(\omega)$이므로 $\alpha(\lambda)\to Q(\mathrm{supp}(P))=\bar\alpha$다. $\lambda\to 0$이면 같은 방식으로 $\beta(\lambda)\to P(\mathrm{supp}(Q))=\bar\beta$다.

원 논문 Figure 4는 이 구조를 $\lambda=2, 1, 0.5$의 세 직선으로 보여 준다. 가로축을 recall $\beta$, 세로축을 precision $\alpha$로 두면 $\mathrm{PRD}(Q,P)$는 직선 $\alpha=\lambda\beta$ 위에서 원점부터 $(\alpha(\lambda),\beta(\lambda))$까지 이어지는 선분들의 합집합이다. 계산 알고리즘은 $\lambda$를 각도 격자에서 고른다. 각 분해능 $m\in\mathbb{N}$에 대해 다음을 계산한다.

$$
\widehat{\mathrm{PRD}}(Q, P) = \{(\alpha(\lambda), \beta(\lambda)) \mid \lambda \in \Lambda\}, \quad \Lambda = \left\{\tan\left(\frac{i}{m+1}\frac{\pi}{2}\right) \mid i = 1, 2, \dots, m\right\}.
$$

이 축 배치에서 직선 $\alpha=\lambda\beta$가 recall 축과 이루는 각 $\varphi$는 $\tan\varphi=\lambda$를 만족한다. 따라서 $\Lambda$는 $(0,\pi/2)$를 $m+1$등분한 각도에 대응하고, 양 끝인 $\lambda=0$과 $\lambda=\infty$는 제외된다. 여러 분포 $Q_i$를 비교할 때는 각각의 $\widehat{\mathrm{PRD}}(Q_i,P)$ 곡선을 함께 그린다. 집합 전체가 필요하면 곡선과 원점 사이를 보간해 근사한다. 저자 구현은 https://github.com/msmsajjadi/precision-recall-distributions 에 공개되어 있다.

$\lambda=1$에서는 식 (4)의 두 값이 같아진다.

$$
\alpha(1) = \beta(1) = \sum_{\omega \in \Omega} \min (P(\omega), Q(\omega)) = \sum_{\omega \in \Omega} \left[P(\omega) - (P(\omega) - Q(\omega))^+\right] = 1 - \delta(P, Q)
$$

$\delta(P,Q)$는 총변동 거리(total variation distance)다. PRD 곡선과 대각선 $\alpha=\beta$의 교점 좌표가 $1-\delta(P,Q)$라는 뜻이다. 논문은 이를 근거로 PRD를 총변동 거리의 일반화로 본다. 숫자 하나로 요약되던 거리가 곡선 위의 한 점에 해당하고, 다른 $\lambda$의 점들은 손실을 precision 쪽과 recall 쪽에 다르게 배분했을 때의 값을 보여 준다고 해석할 수 있다.

## Inception 특징을 k=20 클러스터 히스토그램으로 이산화하기

Theorem 2는 유한 상태 공간에서 성립한다. 실제 평가에서는 샘플 $\hat P\sim P$와 $\hat Q\sim Q$만 주어지고 두 분포는 연속이다. 연속분포에서는 $Q$에서 뽑은 점과 정확히 같은 점이 생성될 확률이 0이므로 샘플 점을 그대로 상태로 삼기 어렵다. 논문은 이미지 공간에서 샘플을 직접 비교하면 더 나쁜 모델을 더 높게 평가할 위험이 있다는 경험적 근거도 든다. 그래서 자연 이미지로 사전학습한 분류기의 특징 수준에서 $\hat P$와 $\hat Q$를 비교한다.

저자들은 사전학습 Inception 네트워크의 Pool3 층으로 샘플을 임베딩한다. 이어서 $\hat P\cup\hat Q$ 전체를 mini-batch k-means($k=20$)로 군집화한다. 그러면 문제가 클러스터 배정 히스토그램 두 개를 비교하는 1차원 문제로 줄어든다. 실제 샘플이 많이 모인 클러스터에 생성 샘플을 내지 못하면 recall이 떨어진다. 실제 샘플이 적은 클러스터에 생성 샘플을 내면 precision이 떨어진다. k-means는 무작위성을 가지므로 이 절차를 여러 번 실행해 PRD 곡선을 평균한다. 논문은 이 군집화가 의미 있다는 근거로 부록 Figure 9를 든다.

히스토그램 한 쌍이 정해지면 곡선 하나는 아래 함수로 계산된다. 분해능 $m$은 함수 인자이고, k-means를 여러 번 실행해 얻은 곡선들의 평균은 이 함수 바깥에서 처리하는 단계다.

```python
import math

def prd_curve(p_hist, q_hist, m):
    # p_hist, q_hist: 같은 k개 클러스터 위의 확률 (각각 합 1)
    curve = []
    for i in range(1, m + 1):
        lam = math.tan(i / (m + 1) * math.pi / 2)   # 각도 격자, 0과 π/2는 제외
        alpha = sum(min(lam * p, q) for p, q in zip(p_hist, q_hist))  # 식 (4)의 α(λ)
        beta = alpha / lam  # α(λ) = λβ(λ)이므로 식 (4)의 β(λ)와 같다
        curve.append((alpha, beta))  # (precision, recall)
    return curve
```

이 함수는 $\lambda$ 하나당 $k$개 항의 최솟값을 더하므로, 곡선 하나를 $m\cdot k$번의 최솟값 연산으로 계산하고 표본 수에 의존하지 않는다. 표본 수가 늘어날 때 영향을 받는 단계는 임베딩과 군집화이며, 논문은 이 군집화가 매우 큰 표본 크기로도 효율적으로 확장된다고 적는다.

구현에서 확인할 지점은 다음과 같다. 첫째, 클러스터별 $\hat P$와 $\hat Q$의 개수를 각각 자기 표본 크기로 나눠야 두 히스토그램이 확률분포가 된다. 식 (4)는 두 분포의 질량을 직접 비교하기 때문이다. 둘째, 식 (4)에는 $P$나 $Q$로 나누는 항이 없다. 실제 샘플이 하나도 없는 클러스터는 모든 $\lambda$에서 $\alpha(\lambda)$에 0을 더하므로, 정의상 그대로 precision 손실이 된다. 격자의 $\lambda$는 유한한 양수이므로 $\lambda$로 나누는 연산도 안전하다. 셋째, 군집화 대상이 $\hat P$만이 아니라 $\hat P\cup\hat Q$다. 논문 4절은 이 절차를 샘플 한 쌍에 대해 기술하므로, 그대로 모델마다 적용하면 상태 공간 $\Omega$가 모델마다 달라진다. 넷째, $k$는 히스토그램의 해상도다. 서로 다른 모드가 한 클러스터에 묶이면 그 사이의 누락이나 추가는 곡선에 드러나지 않는다고 볼 수 있다.

저자들은 이 알고리즘에 필요한 것이 의미 있는 임베딩뿐이므로 다른 데이터 양식에도 적용할 수 있다고 강조하고, 이미지 외에 텍스트 생성 과제에도 같은 방법을 적용한다.

## CIFAR-10 클래스 수를 바꿀 때 FID는 겹치고 PRD는 갈라지는 지점

모드 누락(mode dropping)과 모드 추가(mode inventing)에 대한 민감도를 보이기 위해 저자들은 10개의 균형 잡힌 클래스로 이뤄진 MNIST, Fashion-MNIST, CIFAR-10을 쓴다. $\hat P$는 각 데이터셋 테스트셋의 처음 5개 클래스에서 뽑은 샘플로 고정한다. $\hat Q_i$는 학습셋의 처음 $i$개 클래스($i=1,\dots,10$)에서 뽑은 샘플이다. $i$가 5까지 커지는 동안 $\hat Q_i$는 $\hat P$의 클래스를 더 많이 덮으므로 recall이 올라가야 한다. $i$가 5를 넘으면 $\hat P$에 없는 클래스가 섞이므로 precision은 떨어지되, 기존 클래스가 이미 덮여 있어 recall은 떨어지지 않아야 한다. $\hat Q_5$는 $\hat P$와 같은 클래스를 덮으므로 precision과 recall이 모두 높아야 한다.

CIFAR-10 결과(그림 3 왼쪽)에서 IS는 기준 분포를 참조하지 않아 $\hat P$의 선택과 무관하다. 그래서 클래스를 추가할수록 IS는 대체로 증가하기만 한다. FID는 $\hat Q_5$까지 감소하다가 가짜 모드가 더해지면서 다시 증가한다. FID는 두 방향의 실패 모두에 반응하지만, 모드 누락과 모드 추가를 구별하지 못한다. $\hat Q_4$와 $\hat Q_6$의 FID가 비슷한 것이 그 예다. 같은 실험의 PRD 곡선(가운데)에서는 $Q_1$–$Q_4$가 recall 손실로, $Q_6$–$Q_{10}$이 precision 손실로 나뉜다. FID가 비슷한 $Q_4$와 $Q_6$도 각각 recall 쪽과 precision 쪽 손실을 보이는 확연히 다른 곡선을 갖는다. 다른 두 데이터셋의 결과는 논문 부록 Figure 11에 있다.

텍스트 실험은 주제와 함의(entailment) 정보가 달린 크라우드소싱 문장쌍 말뭉치인 MultiNLI를 쓴다. 함의 레이블을 버리고 같은 주제의 고유 문장을 모은 뒤, 방향마다 2048개 셀을 가진 BiLSTM과 max pooling으로 4096차원 임베딩을 만든다. 주제 클래스 5개를 쓰고 $\hat P$에는 모든 클래스를 넣어 $Q_i$마다 recall 손실을 잰다. 그림 3 오른쪽의 곡선은 recall이 모드 누락에 민감하게 반응함을 보여 준다.

![CIFAR-10 클래스 추가·제거 실험의 IS·FID와 PRD 곡선, MultiNLI 텍스트 실험의 PRD 곡선](/assets/img/posts/assessing-generative-models-via-precision-and-re/figure5.png){: w="800" }
_그림 3. 원 논문 Figure 5. 왼쪽은 Q의 클래스 수에 따른 CIFAR-10의 IS와 FID, 가운데는 같은 실험의 PRD 곡선, 오른쪽은 P가 5개 클래스를 모두 포함하는 텍스트 실험의 PRD 곡선이다._

## FID 49인 두 MNIST GAN에서 recall 0.6 부근을 경계로 뒤바뀌는 우열

그림 4의 두 GAN은 MNIST에서 FID가 둘 다 49다. 왼쪽 모델은 일부 숫자만 높은 품질로 만들고, 오른쪽 모델은 모든 숫자를 만들지만 각각의 품질이 낮다. PRD 곡선은 이 차이를 recall 수준별 우열로 보여 준다. 원하는 recall이 약 0.6보다 낮으면 몇몇 숫자를 높은 품질로 만드는 왼쪽 모델의 precision이 높다. 약 0.6보다 높은 recall을 원하면 모든 숫자를 덮는 오른쪽 모델의 precision이 높다.

저자들은 이 해석을 레이블로 검증한다. $\hat P$의 임베딩과 정답 레이블로 MNIST 분류기를 학습한 뒤, 두 모델 샘플의 예측 클래스 분포를 히스토그램으로 그린다. 왼쪽 모델은 모든 클래스를 생성하지 못했고(recall 손실), 오른쪽 모델은 클래스 분포가 더 균형적이다. 분류기의 평균 확신도는 왼쪽 모델 샘플에서 96.7%, 오른쪽 모델 샘플에서 88.6%다. 여기서 확신도는 softmax 출력의 최댓값이며, 논문은 이 차이를 왼쪽 샘플의 품질이 더 높다는 근거로 읽는다. 이 검증에는 레이블과 분류기가 필요하지만 PRD 계산 자체에는 필요하지 않다.

![FID 49로 같은 두 MNIST GAN의 PRD 곡선과 예측 클래스 히스토그램](/assets/img/posts/assessing-generative-models-via-precision-and-re/figure6.png){: w="800" }
_그림 4. 원 논문 Figure 6. 위쪽은 두 모델의 샘플이다. 가운데 PRD 곡선은 recall 약 0.6 부근에서 교차하고, 양옆 히스토그램은 MNIST 분류기로 예측한 두 모델의 클래스 분포다._

이 분석은 IS와도 연결된다. IS는 $p(y\mid x)$의 엔트로피는 낮고 생성 분포의 주변분포 $p(y)=\int p(y\mid x=G(z))\,dz$의 엔트로피는 높아야 한다는 전제를 둔다. 논문 부록 Figure 10은 많은 GAN과 VAE에 대해 $p(y\mid x)$를 precision에, $p(y)$를 recall에 대응시켜 그렸다. Spearman 상관계수는 precision 쪽이 −0.83, recall 쪽이 0.89다. 저자들은 두 접근의 차이를 두 가지로 정리한다. 첫째, IS의 양을 계산하려면 분류기와 레이블된 데이터셋이 필요하지만 PRD는 레이블 없이 적용된다. 둘째, IS는 클래스 단위의 recall 손실만 포착하는 반면 PRD는 더 세밀한 recall 손실을 측정한다. 후자의 근거는 부록 Figure 8에 있다.

## F8과 F1/8로 압축한 GAN·VAE 하이퍼파라미터 탐색

대규모 비교에서는 곡선을 요약해야 한다. 저자들은 Lucic 등의 대규모 연구가 제공한 7종의 GAN과 VAE 모델을 평가하며, 각 유형마다 100개 하이퍼파라미터 설정이 있다. precision과 recall의 조화평균인 F1의 최댓값을 쓰면 요약은 간단하지만, F1은 두 값에 대해 대칭이므로 앞에서 본 방향 정보를 다시 잃는다. 대신 F1을 일반화한

$$
F_\beta = (1 + \beta^2)\frac{p \cdot r}{(\beta^2 p) + r}
$$

로 두 값의 상대적 중요도를 조절한다. $p$와 $r$은 precision과 recall이다. $\beta>1$이면 recall을, $\beta<1$이면 precision을 더 무겁게 본다. 식에서 직접 확인하면 $p, r>0$일 때 $\beta\to\infty$이면 $F_\beta\to r$, $\beta\to 0$이면 $F_\beta\to p$이므로, $F_8$과 $F_{1/8}$은 각각 recall과 precision에 가까운 요약으로 볼 수 있다. 저자들은 각 PRD 곡선을 $(F_\beta, F_{1/\beta})$ 쌍으로 압축한다.

구현할 때는 표기 충돌에 주의해야 한다. $F_\beta$의 $\beta$는 가중치 하이퍼파라미터이고, 앞 절들의 recall $\beta$와 다른 기호다. 각 모델의 값은 곡선의 점 $(\alpha(\lambda),\beta(\lambda))$를 (precision, recall) 쌍으로 넣어 $F_\beta$를 계산하고 그 최댓값을 취한 것으로 읽을 수 있다.

Fashion-MNIST 결과(그림 5)는 각 모델의 최대 $F_8$을 가로축에, 최대 $F_{1/8}$을 세로축에 놓는다. 저자들은 $\beta=8$이 precision과 recall 사이의 치우침을 잘 보여 준다는 이유로 이 값을 택했다. $F_8$은 recall을, $F_{1/8}$은 precision을 더 무겁게 보므로, recall이 precision보다 높은 모델은 대각선 $F_8=F_{1/8}$ 아래에 놓이고 반대 모델은 위에 놓인다. 결과에서 VAE는 GAN보다 대체로 precision이 낮거나 recall이 높거나 두 성질을 함께 보인다. 저자들은 이를 "GAN은 선명하지만 mode collapse를 겪고, VAE는 흐릿하지만 더 많은 모드를 덮는다"는 통념과 맞는 정량적 근거로 제시하면서 "적어도 이 데이터셋에서는"이라는 단서를 단다. MNIST, CIFAR-10, CelebA의 같은 형식 그래프는 부록에 있다.

![Fashion-MNIST에서 GAN과 VAE 모델의 최대 F8 대 최대 F1/8 산점도](/assets/img/posts/assessing-generative-models-via-precision-and-re/figure7.jpg){: w="700" }
_그림 5. 원 논문 Figure 7. Fashion-MNIST에서 GAN(파랑)과 VAE(초록) 각 모델의 최대 F8(가로축)과 최대 F1/8(세로축)이다. A–D는 precision·recall 조합이 극단인 네 모델의 위치이며, 오른쪽 샘플 격자 중 A는 높은 precision·낮은 recall, C는 둘 다 낮은 모델의 샘플이다._

## 유한 상태 공간의 정리와 클러스터 근사 사이에서 읽어야 할 범위

Theorem 1과 2는 유한 상태 공간에서 증명되었고, 실험에서 계산하는 대상은 임베딩 공간의 $k=20$ 클러스터 히스토그램이다. 따라서 실험의 precision과 recall은 "생성 샘플이 실제 샘플과 같은 클러스터에 같은 비율로 떨어지는가"를 잰 값으로 해석할 수 있고, 같은 클러스터에 배정된 샘플 사이의 차이는 이 값에 나타나지 않는다. 저자들은 군집화가 의미 있다는 근거로 부록 Figure 9를 제시하고 임베딩만 의미 있으면 된다고 적는다. 이를 뒤집어 보면 임베딩이 구별하지 못하는 차이는 PRD에도 드러나지 않는다고 볼 수 있다. 그림 4의 확신도 검증도 MNIST 분류기라는 별도의 판정자에 의존한다.

여러 모델을 한 그래프에 놓은 비교(그림 3 가운데, 그림 5)에서 모델들이 같은 클러스터 기준을 공유했는지는 논문 본문에 명시되어 있지 않다. 구현 절에서 본 쌍 단위 절차를 모델마다 적용했다면 각 곡선은 서로 다른 이산화 위에서 계산된 평균이므로, 곡선 사이의 간격을 같은 상태 공간 위의 차이로 단정하지 않고 읽어야 한다. $(F_8, F_{1/8})$ 쌍도 곡선을 다시 두 숫자로 줄인 요약이므로, 그림 4처럼 곡선이 교차하는 경우의 세부는 곡선 자체로 확인해야 한다. GAN과 VAE에 대한 결론은 앞 절의 단서대로 Fashion-MNIST 하이퍼파라미터 탐색 모델에 대한 관찰이다. IS 구성 요소와의 큰 Spearman 상관도 여러 모델에 걸친 순위 관계이며, 저자들이 두 접근의 차이를 따로 정리했듯 두 지표가 같은 양을 잰다는 근거로 읽기는 어렵다.
