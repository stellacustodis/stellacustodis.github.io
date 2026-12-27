---
title: "To Grok Grokking: Provable Grokking in Ridge Regression"
seo_title: "그로킹 논문 리뷰: 릿지 회귀에서 증명한 지연된 일반화"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/to-grok-grokking-provable-grokking-in-ridge-regr/
categories:
  - AI
  - Paper Review
tags: [paper-review, grokking, ridge-regression, weight-decay, generalization]
description: "과매개변수화된 릿지 회귀에서 그로킹을 증명하고, 훈련 손실이 수렴하는 시점의 상한과 일반화가 시작되는 시점의 하한을 가중치 감쇠·초기화 규모 등 하이퍼파라미터의 식으로 제시한 논문을 정리한다."
related: [decoupled-weight-decay-regularization]
paper:
  authors: "Mingyue Xu, Gal Vardi, Itay Safran"
  venue: "ICML 2026"
  presentation: "Oral"
  institutions: ["Purdue University", "Weizmann Institute of Science", "Ben-Gurion University of the Negev"]
  arxiv: "https://arxiv.org/abs/2601.19791"
---

그로킹(grokking)은 모델이 훈련 데이터를 이미 맞춘 뒤 한참 지나서야 일반화가 시작되는 현상이다. 이 논문은 교사 함수가 학생과 같은 특징 맵으로 정확히 표현되는 설정에서, 가중치 감쇠(weight decay)를 쓰는 경사하강법(GD)으로 과매개변수화된 릿지 회귀(ridge regression)를 학습할 때 그로킹이 일어남을 처음부터 끝까지 증명한다. 훈련 오차가 작아지는 시점의 상한과 테스트 오차가 높게 유지되는 시점의 하한을 하이퍼파라미터의 식으로 주므로, 지연을 늘리거나 줄이는 방법도 식에서 읽을 수 있다.

## 지연 자체는 증명되지 않았던 그로킹

그로킹을 증명하려면 세 가지를 함께 보여야 한다. 모델이 일찍 과적합하고, 과적합 이후에도 나쁜 일반화가 오래 지속되며, 결국 일반화 오차가 작아져야 한다. 논문은 기존 이론 연구가 이 가운데 일부만 다뤘다고 정리한다.

| 선행 연구 | 설정 | 논문이 지적한 빈틈 |
|---|---|---|
| Lyu et al. (2024) | 동차(homogeneous) 신경망, 가중치 감쇠를 쓴 gradient flow | KKT 점 수렴만 보장하며, 이것만으로 그로킹이 따라 나오지 않음 |
| Mohamadi et al. (2024) | 모듈러 덧셈, 2층 이차 네트워크 | GD가 노름이 작고 일반화하는 해로 수렴한다는 점은 실험으로만 확인 |
| Xu et al. (2024) | 고차원 XOR 군집 데이터 분류 | 1스텝 과적합과 최종 일반화는 보였으나, 일반화가 첫 스텝 이후로 더 지연된다는 점은 미증명 |
| Boursier et al. (2025) | 매끄러운 손실, 가중치 감쇠를 쓴 gradient flow | 무정규화 해가 일반화에 실패하고 릿지 해가 성공한다는 점은 미증명 |
| Levi et al. (2024) | 가우시안 데이터 선형 회귀, 가중치 감쇠 없음 | 랜덤 행렬 이론에 기댄 비엄밀 분석, 특징 차원이 표본 수와 비슷한 영역에 한정 |

많은 선행 연구는 그로킹을 lazy 영역에서 rich 영역으로 넘어가는 전이로 설명한다. 이 논문의 모델은 고정된 특징 위의 선형 모델이라 특징 학습이 없다. 그런데도 그로킹이 나타나므로, 깊이나 비선형성은 그로킹의 필수 조건이 아니다.

![훈련 손실과 테스트 손실을 로그 스케일 스텝 축에서 비교한 그래프](/assets/img/posts/to-grok-grokking-provable-grokking-in-ridge-regr/figure1.png){: w="800" }
_그림 1. 영 교사(zero teacher)를 학습할 때의 훈련·테스트 제곱 손실(독립 실행 50회). 왼쪽은 릿지 회귀(n=100, m=10000, λ=10⁻⁵, ν²=1, η=1), 오른쪽은 두 층을 모두 학습한 2층 ReLU 네트워크(d=50, n=50, m=1000, λ=0.1, ν²=1, η=10⁻⁴)다._

## 데이터가 닿지 않는 m−n차원의 초기값

학생 모델은 $N(x;\theta)=\langle\theta,\phi(x)\rangle$이고 $\phi:\mathbb{R}^d\to\mathbb{R}^m$은 고정된 특징 맵이다. 교사는 $N^\ast(x)=\langle\theta^\ast,\phi(x)\rangle$로, 같은 특징 맵으로 정확히 표현된다고 가정한다. 이를 실현 가능한(realizable) 교사라 부른다. 학습 목적함수는 다음과 같다.

$$
L_n(\theta;\lambda)=\frac{1}{2n}\sum_{i=1}^{n}\left(N(x_i;\theta)-N^\ast(x_i)\right)^2+\frac{\lambda}{2}\lVert\theta\rVert_2^2 \tag{1}
$$

첫 항은 데이터에 맞추는 힘이고, 둘째 항은 모든 방향의 가중치를 똑같이 0으로 당기는 힘이다. GD 갱신은 다음과 같다.

$$
\theta^{(t+1)}=\theta^{(t)}-\frac{\eta}{n}\sum_{i=1}^{n}\left\langle\theta^{(t)}-\theta^\ast,\phi(x_i)\right\rangle\phi(x_i)-\eta\lambda\theta^{(t)} \tag{2}
$$

논문은 비슷한 글자를 여러 뜻으로 쓰므로 구분해 둔다.

| 기호 | 뜻 |
|---|---|
| $\Phi\in\mathbb{R}^{n\times m}$ | 각 행이 $\phi(x_i)^\top$인 특징 행렬 |
| $L_n(\theta)$ | 정규화 항을 뺀 훈련 손실, 계수 $1/(2n)$ |
| $L(\theta)$ | 모집단 제곱 손실 $\mathbb{E}_x[(N(x;\theta)-N^\ast(x))^2]$, 계수 1/2 없음 |
| $L$ | 특징 노름의 평균 $\frac{1}{n}\lVert\Phi\rVert_F^2$ (손실이 아님) |
| $\Sigma\in\mathbb{R}^{m\times m}$ | 모집단 공분산 $\mathbb{E}_x[\phi(x)\phi(x)^\top]$ |
| $\lambda_{\min}^{+}(\Phi^\top\Phi)$ | $\Phi^\top\Phi$의 가장 작은 양의 고윳값 |
| $\nu^2$ | 초기화 분산, $\theta^{(0)}\sim\mathcal{N}(0,\nu^2I_m)$ |

증명의 출발점은 $\theta$를 $\Phi$의 행공간 성분 $\theta_\parallel$과 그 직교 성분, 즉 영공간(null space) 성분 $\theta_\perp$로 나누는 것이다. $\Phi\theta_\perp=0$이므로 훈련 손실은 $\theta_\parallel$에만 의존한다. 데이터 항의 그래디언트도 행공간 안에 있어서 $\theta_\perp$에는 가중치 감쇠만 작용한다.

$$
\theta_\perp^{(t)}=(1-\eta\lambda)^t\,\theta_\perp^{(0)}
$$

$m>n$이면 이 직교 공간의 차원은 최소 $m-n$이다. 등방 가우시안 초기화는 모든 방향의 분산이 같으므로, 제곱 노름의 기댓값 가운데 직교 공간이 차지하는 몫은 $(m-n)/m$ 이상이다. $m$이 $n$을 조금 넘는 정도라면 이 몫이 작을 수 있지만, 논문이 직관의 전제로 두는 $m\gg n$에서는 초기값의 대부분이 데이터가 닿지 않는 방향에 놓인다. 카이제곱 집중 부등식에 따르면 확률 $1-2e^{-(m-n)/32}$ 이상으로 $\lVert\theta_\perp^{(0)}\rVert_2^2\ge(m-n)\nu^2/2$이다. 남는 양의 하한과 그 확률이 모두 $m-n$의 크기에 달려 있다.

훈련 손실은 $\theta_\perp$를 볼 수 없다. 테스트 손실이 이 성분을 드러내는지는 모집단 공분산 $\Sigma$가 정한다. 교사가 0인 경우($\theta^\ast=0$) $L(\theta)=\theta^\top\Sigma\theta\ge\lambda_{\min}(\Sigma)\lVert\theta\rVert_2^2$이므로, $\lambda_{\min}(\Sigma)>0$이면 $\theta_\perp$에 남은 노름이 새 입력에 대한 평균 오차로 나타난다. 정리 4.1은 $\eta\le2/(L+2\lambda)$를 가정하고 이 구조를 두 속도로 정리한다.

$$
L_n(\theta^{(t)})\le\frac{L}{2}\left(1-\frac{\eta\lambda_{\min}^{+}(\Phi^\top\Phi)}{n}-\eta\lambda\right)^{2t}\lVert\theta^{(0)}\rVert_2^2
$$

$$
L(\theta^{(t)})\ge\lambda_{\min}(\Sigma)\,(1-\eta\lambda)^{2t}\,\frac{(m-n)\nu^2}{2}
$$

첫 식은 훈련 손실의 상한이고, 둘째 식은 위의 확률로 성립하는 테스트 손실의 하한이다. 두 수축률의 차이는 $\eta\lambda_{\min}^{+}(\Phi^\top\Phi)/n$ 항 하나뿐이다. $\lambda\ll\lambda_{\min}^{+}(\Phi^\top\Phi)/n$이면 훈련 손실의 속도는 데이터가 정하고 $\lambda$의 영향은 거의 없다. 반면 테스트 손실 하한의 속도는 $\eta\lambda$만으로 정해지므로 $\lambda$를 줄이는 만큼 느려진다. 같은 학습률 조건에서 $\lVert\theta^{(t)}\rVert_2\le(1-\eta\lambda)^t\lVert\theta^{(0)}\rVert_2$도 성립한다. 이 조건은 $\eta\lambda<1$을 포함하므로 가중치는 결국 정답인 0으로 수렴하고, 영 교사에서는 이것이 곧 일반화다.

여기서 양의 최소 고윳값을 쓰는 것이 중요하다. 릿지 회귀의 표준적인 수렴 분석은 $\Gamma=\frac{1}{n}\Phi^\top\Phi+\lambda I_m$의 최소 고윳값을 쓴다. 그런데 $m>n$이면 $\Phi^\top\Phi$에 영 고윳값이 있어 $\lambda_{\min}(\Gamma)=\lambda$가 된다. 그러면 훈련 손실의 상한이 테스트 손실의 하한과 같은 속도가 되어 둘을 분리할 수 없다. 훈련 손실이 행공간에서만 정의된다는 점을 이용해야 더 빠른 속도를 얻는다.

## 정리 4.2: t₁은 위에서, t₂는 아래에서 누른다

일반적인 실현 가능한 교사에 대해 논문은 두 시점을 정의한다. 임계값은 $c\ge\epsilon>0$이다.

$$
t_1=\max\{t: L_n(\theta^{(t)})\ge\epsilon\},\qquad t_2=\min\{t: L(\theta^{(t)})\le c\}
$$

$t_1$은 훈련 손실이 마지막으로 $\epsilon$ 이상인 스텝이고, $t_2$는 테스트 손실이 처음으로 $c$ 이하가 되는 스텝이다. $t_2-t_1$이 그로킹 시간이다. 특징이 $\lVert\phi(x)\rVert_2\le b$로 유계이고 다음 세 조건이 성립한다고 하자.

$$
n=\Omega\!\left(\frac{b^4\lVert\theta^\ast\rVert_2^4}{\epsilon^2}\log\frac{1}{\delta}\right) \tag{3}
$$

$$
m=n+\Omega\!\left(\max\left\{\log\frac{1}{\delta},\ \frac{\lVert\theta^\ast\rVert_2^2}{\nu^2},\ \frac{c}{\lambda_{\min}(\Sigma)\nu^2}\right\}\right) \tag{4}
$$

$$
\lambda=O\!\left(\min\left\{\frac{\epsilon}{\lVert\theta^\ast\rVert_2^2},\ \frac{b\sqrt{\epsilon}}{\lVert\theta^\ast\rVert_2}\right\}\right) \tag{5}
$$

그러면 $\eta<1/(\lambda+b^2)$일 때 확률 $1-\delta$ 이상으로 다음이 성립하고, 충분히 큰 모든 $t$에서 $L(\theta^{(t)})\le\epsilon$이다.

$$
t_1\le\frac{n\ln\left(6b^2\lVert\theta^{(0)}\rVert_2^2/\epsilon\right)}{2\eta\,\lambda_{\min}^{+}(\Phi^\top\Phi)} \tag{6}
$$

$$
t_2\ge\frac{1}{4\eta\lambda}\ln\left(\frac{(m-n)\nu^2}{2}\left(\sqrt{\frac{c}{\lambda_{\min}(\Sigma)}}+\lVert\theta^\ast\rVert_2\right)^{-2}\right) \tag{7}
$$

식 (6)에는 $\lambda$가 없고 식 (7)에는 $1/\lambda$가 있다. 다른 값을 고정하고 $\lambda\to0$으로 보내면 $t_2-t_1$은 얼마든지 커진다.

### 훈련 오차: 교사 대신 릿지 해까지의 거리

교사가 0이 아니면 GD의 수렴점은 $\theta^\ast$가 아니라 정규화된 목적함수의 최소점 $\theta_\lambda^\ast$다. $u^{(t)}=\theta^{(t)}-\theta_\lambda^\ast$로 두면 교사에 관한 항이 최적성 조건으로 소거되고, 영 교사와 같은 선형 점화식이 남는다. 다만 $\nabla L_n(\theta_\lambda^\ast)\ne0$이어서 손실 차이에 교차항이 생긴다. $m=\Omega(\max\{\log(1/\delta),\lVert\theta^\ast\rVert_2^2/\nu^2\})$이면 높은 확률로 $\lVert\theta^\ast\rVert_2\le\lVert\theta^{(0)}\rVert_2$이므로 초기 거리 $\lVert u^{(0)}\rVert_2$는 $2\lVert\theta^{(0)}\rVert_2$ 이하로 묶인다. 이를 정리하면 다음 상한이 나온다. $\rho=1-\eta\lambda_{\min}^{+}(\Phi^\top\Phi)/n-\eta\lambda$로 줄여 썼다.

$$
L_n(\theta^{(t)})\le 2L\rho^{2t}\lVert\theta^{(0)}\rVert_2^2+2\lambda\rho^{t}\lVert\theta^{(0)}\rVert_2\lVert\theta^\ast\rVert_2+\frac{\lambda}{2}\lVert\theta^\ast\rVert_2^2
$$

첫 항은 초기값을 잊는 비용, 둘째 항은 교차항, 셋째 항은 릿지 해 자체의 편향이다. 셋을 각각 $\epsilon/3$ 이하로 만드는 조건이 $t$의 하한과 $\lambda$의 상한이 된다. 셋째 항은 $t$를 늘려도 줄지 않으므로 $\lambda$를 작게 잡아야만 해결된다.

### 테스트 오차: 영공간 노름이 버티는 시간

교사가 있어도 $\theta_\perp$의 갱신식은 바뀌지 않는다. 삼각부등식으로 $\lVert\theta^{(t)}-\theta^\ast\rVert_2\ge\lVert\theta_\perp^{(t)}\rVert_2-\lVert\theta^\ast\rVert_2$를 얻고 앞에서 본 $\lVert\theta_\perp^{(0)}\rVert_2^2$의 하한을 대입하면, 그 하한이 성립하는 확률로 다음이 따라온다.

$$
L(\theta^{(t)})\ge\lambda_{\min}(\Sigma)\left((1-\eta\lambda)^t\sqrt{\frac{(m-n)\nu^2}{2}}-\lVert\theta^\ast\rVert_2\right)^2
$$

이 하한은 괄호 안이 음수가 아닌 구간에서 의미가 있다. 괄호가 $\sqrt{c/\lambda_{\min}(\Sigma)}$ 이상으로 남는 $t$를 풀고, $\lambda$가 충분히 작을 때 성립하는 $\ln(1-\eta\lambda)\ge-2\eta\lambda$를 적용하면 식 (7)이 된다. 증명은 $m\ge n+8\lVert\theta^\ast\rVert_2^2/\nu^2$과 $m\ge n+8c/(\lambda_{\min}(\Sigma)\nu^2)$을 요구한다. 두 조건을 합치면 $\sqrt{(m-n)\nu^2/2}\ge\lVert\theta^\ast\rVert_2+\sqrt{c/\lambda_{\min}(\Sigma)}$이므로 $t=0$에서 이미 $L\ge c$이고 식 (7)의 로그도 음수가 되지 않는다.

같은 식에서 두 가지를 더 읽을 수 있다. $\lambda_{\min}(\Sigma)=0$이면 하한이 0이 되어 지연을 보장하지 못한다. 또 $\theta^{(0)}=0$으로 시작하면 $\theta_\perp$는 계속 0이므로 이 메커니즘에 따른 지연은 생기지 않는다.

### 최종 일반화: 표본 수 조건이 따로 필요한 이유

영 교사에서는 노름이 0으로 줄기만 하면 일반화가 끝난다. 교사가 0이 아니면 사정이 다르다. 최적성 조건을 풀어 쓰면 $\theta_\lambda^\ast$는 $\Phi$의 행공간에 놓인다. 따라서 교사의 영공간 성분 $\theta_\perp^\ast$는 끝까지 학습되지 않는다. 초기값을 잊은 뒤에 남는 이 오차가 작다는 것은 별도로 증명해야 한다.

정리 4.6이 이 역할을 한다. $\theta_\lambda^\ast$가 최소점이고 $L_n(\theta^\ast)=0$이므로 $\lVert\theta_\lambda^\ast\rVert_2\le\lVert\theta^\ast\rVert_2$이다. 가중치 감쇠가 최종 해를 반지름 $\lVert\theta^\ast\rVert_2$인 공 안에 가두는 셈이다. 이 공에 속한 선형 모델의 라데마허 복잡도(Rademacher complexity)는 $\lVert\theta^\ast\rVert_2\sqrt{L/n}$ 이하로, 특징 차원 $m$이 직접 나타나지 않는다. 제곱 손실은 전역에서는 립시츠가 아니지만, 유계 특징 가정 덕분에 이 공 위에서는 립시츠이고 유계다. 여기에 균등 수렴을 적용하면 식 (3)의 표본 수에서 확률 $1-\delta$ 이상으로 다음을 얻는다.

$$
L(\theta_\lambda^\ast)\le 2L_n(\theta_\lambda^\ast)+\epsilon
$$

계수 2는 $L_n$에만 1/2이 붙어 있어서 생긴다. $2L_n(\theta_\lambda^\ast)\le\lambda\lVert\theta^\ast\rVert_2^2$이므로 $\lambda$가 작으면 우변의 첫 항도 작아진다.

> 부록의 식을 따라갈 때는 세 곳을 주의한다. 정리 A.7은 $m$ 조건의 셋째 항을 $c^2/(\lambda_{\min}^2(\Sigma)\nu^2)$으로 적었지만, 이를 유도하는 정리 A.9의 증명은 본문 식 (4)와 같은 $c/(\lambda_{\min}(\Sigma)\nu^2)$ 꼴이다. 식 (10) 바로 다음의 $\theta_\parallel$ 갱신식에는 $\Phi^\top\Phi$ 앞의 $1/n$이 빠져 있다. 또 식 (5)의 $b\sqrt{\epsilon}$은 정리 4.4와 부록에서 $\sqrt{L\epsilon}$이며, $L\le b^2$이므로 $\sqrt{L\epsilon}$ 쪽이 더 엄격하다.
{: .prompt-info }

## λ는 t₂를, n은 t₁을 움직인다

식 (6)과 (7)의 $\lambda_{\min}^{+}(\Phi^\top\Phi)$와 $\lambda_{\min}(\Sigma)$는 특징 분포를 정하지 않으면 값을 알기 어렵다. 논문은 특징이 i.i.d. $\mathcal{N}(0,\frac{1}{m}I_m)$이고 $c=\epsilon$, $\eta\lambda\le0.01$인 경우로 좁힌 뒤 $m=\Omega(\lVert\theta^\ast\rVert_2^2/\epsilon)$을 추가로 가정해 더 명시적인 경계를 얻는다. 이때 $\lambda_{\min}(\Sigma)=1/m$이다.

$$
t_2\ge\frac{\ln\left(\frac{(m-n)\nu^2}{8m\epsilon}\right)}{2.02\,\eta\lambda},\qquad t_1\le\frac{n\ln\left(\frac{14m\nu^2}{\epsilon}\right)}{2\eta\,\lambda_{\min}^{+}(\Phi^\top\Phi)} \tag{8}
$$

검증 실험은 $\phi(x)=x$, $\lVert\theta^\ast\rVert_2=1$, $\eta=1$, $c=\epsilon=0.01$로 하고, 기본값은 $n=100$, $m=1000$, $\nu^2=1$, $\lambda=10^{-4}$이다. 한 번에 한 값씩 바꾼 결과는 다음과 같다.

| 바꾼 값 | 식 (8)의 예측 | 그림 2의 관찰 |
|---|---|---|
| $\lambda$ 감소 | $t_2$ 하한이 $1/\lambda$에 비례해 증가, $t_1$ 상한은 불변 | 일반화 지연이 길어짐 |
| $n$ 감소 | $t_1$ 상한의 $n$이 감소하나 $\lambda_{\min}^{+}$도 함께 변함 | 훈련 손실이 빨리 수렴해 그로킹 증폭 |
| $m$ 증가 | $t_2$ 하한의 $(m-n)/m$은 1에 가까워지며 포화 | $t_1$, $t_2$ 모두 거의 변화 없음 |
| $\nu^2$ 증가 | $t_1$ 상한과 $t_2$ 하한이 $\ln(\nu^2)$의 일차식으로 증가 | 둘 다 로그 속도로 증가 |

![가중치 감쇠, 표본 수, 특징 차원, 초기화 규모에 따른 t1과 t2의 변화](/assets/img/posts/to-grok-grokking-provable-grokking-in-ridge-regr/figure2.png){: w="700" }
_그림 2. 릿지 회귀에서 하이퍼파라미터별 $t_1$, $t_2$. 실선은 측정값, 점선은 식 (8)의 경계다. $t_1$의 점선은 상한이라 실선 위에, $t_2$의 점선은 하한이라 실선 아래에 놓이며, 변화 양상은 서로 비슷하다._

$\nu^2$를 키우면 두 시점이 함께 늦어지지만 증가 폭은 다르다. $\ln(\nu^2)$의 계수가 $t_1$ 쪽은 $n/(2\eta\lambda_{\min}^{+})$, $t_2$ 쪽은 $1/(2.02\eta\lambda)$이므로, $\lambda$가 충분히 작으면 $t_2$가 더 많이 밀려 간격도 벌어진다.

$n$과 $m$의 효과는 부분적으로만 이론이 뒷받침한다. $\lambda_{\min}^{+}(\Phi^\top\Phi)$가 $n$, $m$에 어떻게 의존하는지에 대한 정량적 유한 표본 경계가 알려져 있지 않기 때문이다. 논문은 $m/n\to\gamma$일 때의 점근 결과인 Marchenko–Pastur 법칙만 언급하고, 유한한 $n$과 $m$에서의 경향은 실험으로 확인한다.

식 (6)과 (7)을 나누면 학습률의 역할도 보인다. 두 로그의 인수를 각각 $A$, $B$라 하면 경계의 비는 다음과 같다.

$$
\frac{\text{식 (7)의 하한}}{\text{식 (6)의 상한}}=\frac{\lambda_{\min}^{+}(\Phi^\top\Phi)}{2n\lambda}\cdot\frac{\ln B}{\ln A}
$$

$\eta$는 약분된다. 안정 조건 안에서 학습률을 바꾸면 두 시점의 경계가 같은 비율로 움직인다. 로그 항을 빼면 상대적 지연을 정하는 것은 $\lambda$와 $\lambda_{\min}^{+}(\Phi^\top\Phi)/n$의 비다. 지연을 줄이려면 $\lambda$를 키우면 되지만, 릿지 해의 훈련 오차 상한 $\frac{\lambda}{2}\lVert\theta^\ast\rVert_2^2$도 함께 커진다. 허용 오차 $\epsilon$이 $\lambda$를 키울 수 있는 한도를 정한다고 해석할 수 있다.

## 가우시안 특징에서 t₁과 t₂를 재는 루프

등방 가우시안 특징에서는 $\Sigma=\frac{1}{m}I_m$이므로 모집단 손실이 $\lVert\theta-\theta^\ast\rVert_2^2/m$로 닫힌다. 테스트 집합을 따로 뽑지 않고도 $t_2$를 잴 수 있다. 다음은 식 (2)와 두 시점의 정의를 옮긴 스케치이며 저자의 구현은 아니다. 실행은 `max_steps`에서 끊기므로 각 임계값에 실제로 도달했는지도 함께 반환한다.

```python
import numpy as np

def grokking_times(theta_star, n, m, lam, nu2, eta, eps, c, max_steps, rng):
    Phi = rng.normal(0.0, np.sqrt(1.0 / m), size=(n, m))    # (n, m)
    y = Phi @ theta_star                                    # (n,)
    theta = rng.normal(0.0, np.sqrt(nu2), size=m)           # (m,)
    last_above, t2 = None, None

    for t in range(max_steps + 1):
        resid = Phi @ theta - y                             # (n,)
        train = 0.5 * np.mean(resid ** 2)                   # L_n: 정규화 항 제외
        test = np.sum((theta - theta_star) ** 2) / m        # L: 계수 1/2 없음

        if train >= eps:
            last_above = t                                  # 지금까지 eps 이상인 마지막 스텝
        if t2 is None and test <= c:
            t2 = t                                          # 처음으로 c 이하인 스텝

        theta = theta - eta * (Phi.T @ resid / n + lam * theta)

    train_reached = train < eps                             # 마지막 스텝에서 eps 미만인가
    test_reached = t2 is not None
    t1 = last_above if train_reached else None              # 미도달이면 t1을 확정하지 않음
    return t1, t2, train_reached, test_reached
```

`train_reached`가 거짓이면 `max_steps`에서도 훈련 손실이 $\epsilon$ 아래로 내려가지 않은 것이므로 $t_1$은 아직 정해지지 않았다. `test_reached`가 거짓이면 `max_steps`까지 테스트 손실이 $c$ 이하로 내려가지 않았다는 사실만 알 수 있고, 지연이 더 긴 것인지 일반화에 실패한 것인지는 구분되지 않는다. $t_2$의 하한이 $1/(\eta\lambda)$에 비례하므로 $\lambda$를 줄일 때는 `max_steps`도 그만큼 늘려야 한다. 두 임계값을 비교할 때는 1/2이 $L_n$에만 붙는다는 점도 영향을 준다. $c=\epsilon$으로 두어도 두 임계값이 뜻하는 평균 제곱 오차는 서로 다르다.

학습률은 정리의 조건과 실험값이 어긋나는 지점이다. 논문은 이 특징 분포에서 $b^2=3/2$이 높은 확률로 성립한다고 두는데, 이 값을 넣으면 실험의 $\eta=1$은 정리 4.2의 조건 $\eta<1/(\lambda+b^2)$을 벗어난다. 훈련 손실의 수렴과 테스트 손실의 하한만 따로 보면 조건이 더 느슨해서, 각각 $\eta<1/(\lambda+\lambda_{\max}(\Phi^\top\Phi)/n)$과 $\eta<1/\lambda$이면 된다. 실제 $\Phi$의 최대 고윳값으로 확인하는 편이 정확하다.

## ReLU 네트워크로 옮겼을 때 남는 경향

은닉층을 고정하고 출력층만 학습하는 2층 랜덤 ReLU 특징 네트워크는 $\phi_j(x)=\sigma(\langle w_j,x\rangle)$인 선형 회귀의 특수한 경우다. 논문은 노름이 1인 단일 ReLU 뉴런을 교사로 두고 $d=100$, $n=100$, $m=10000$, $\lambda=10^{-5}$, $\nu^2=1$, $\eta=1$을 기본값으로 실험한다. 교사가 학생의 특징과 독립적으로 뽑히므로 엄밀히는 실현 가능한 설정이 아니지만, 폭이 충분히 넓으면 그에 가까워진다.

![랜덤 ReLU 특징 네트워크의 훈련 손실과 테스트 손실 비교](/assets/img/posts/to-grok-grokking-provable-grokking-in-ridge-regr/figure3.png){: w="700" }
_그림 3. 랜덤 ReLU 특징 네트워크의 훈련 손실(점선)과 테스트 손실(실선). $\lambda$와 $n$의 효과는 릿지 회귀와 같은 방향이지만 초기화 규모의 효과는 다르다._

$\lambda$를 줄이면 $t_2$가 늘고 $n$을 줄이면 $t_1$이 줄며, 폭의 영향은 크지 않다. 반면 초기화 규모를 키워도 그로킹은 크게 길어지지 않고, 과적합 구간에서 두 손실의 간격만 벌어진다. 이 실험은 학습되는 출력층을 $a_j^{(0)}\sim\mathcal{N}(0,1)$로, 고정되는 은닉층을 $w_j\sim\mathcal{N}(0,\frac{\nu^2}{dm}I_d)$로 초기화한다. $\nu^2$가 $\theta^{(0)}$이 아니라 특징의 크기를 바꾸므로, 그림 2의 초기화 규모와 같은 변수로 비교할 수 없다.

두 층을 모두 학습하는 2층 ReLU 네트워크는 정리의 적용 범위 밖이다. 영 교사, $d=50$, $n=50$, $m=1000$, $\lambda=0.05$, $\nu^2=1$, $\eta=10^{-4}$를 기본값으로 한 실험에서 $t_1$과 $t_2$의 하이퍼파라미터 의존성은 릿지 회귀와 정성적으로 일치했다.

![두 층을 모두 학습한 ReLU 네트워크에서 하이퍼파라미터별 t1과 t2](/assets/img/posts/to-grok-grokking-provable-grokking-in-ridge-regr/figure4.png){: w="700" }
_그림 4. 두 층을 모두 학습한 ReLU 네트워크의 하이퍼파라미터 효과(영 교사). 증명된 경계와의 비교가 아니라 경향의 비교다._

회귀의 그로킹 곡선은 분류의 것과 모양이 다르다. 분류에서 흔히 보이는 테스트 오차의 평탄 구간(plateau)은 연속적인 손실 대신 이산적인 정확도를 재기 때문에 생기는 경우가 많고, 회귀의 제곱 손실은 대체로 매끄럽게 줄어든다. 논문은 $\mathbb{P}_x\left((N(x;\theta^{(t)})-N^\ast(x))^2\le\epsilon\right)$를 정확도의 대용 지표로 정의하고, 선형 회귀에서도 이 지표로는 평탄 구간이 나타남을 보인다. 같은 학습 과정도 지표에 따라 갑작스러운 전이로 보일 수도, 완만한 감소로 보일 수도 있다.

![대용 정확도 지표와 실제 손실로 본 같은 학습 과정](/assets/img/posts/to-grok-grokking-provable-grokking-in-ridge-regr/figure5.png){: w="800" }
_그림 5. 한 번의 시뮬레이션을 대용 정확도 지표(왼쪽)와 실제 손실(오른쪽)로 각각 그린 결과(m=10000, d=100, n=100, η=1, λ=10⁻⁵, ε=0.01)._

## 실현 가능한 교사와 작은 λ가 정하는 적용 범위

정리 4.2는 라벨에 잡음이 없고 교사가 특징 맵으로 정확히 표현되는 경우만 다룬다. 저자들은 실현 불가능한 설정으로 넓히는 일을 열린 문제로 남긴다. 현재의 증명 기법에서는 $\lambda$를 임의로 작게 잡으면 그런 설정에서 일반화 자체가 막힐 수 있다. 부록 실험에서는 표준편차 0.1의 가우시안 라벨 잡음을 넣어도 그로킹이 관찰되었고, 잡음 수준은 그로킹 시간에 큰 영향을 주지 않았다. 랜덤 푸리에 특징에서도 그로킹이 나타났지만 하이퍼파라미터를 세심하게 조정해야 했다.

$\lambda$가 큰 영역도 분석의 초점이 아니다. 이때는 $t_1$의 분모에 $\eta\lambda$ 항이 들어가야 하므로 식 (6)은 일반적으로 느슨하다. 옵티마이저는 고정 학습률의 GD이며, 저자들은 학습률을 줄여 가는 GD와 gradient flow에도 분석이 성립할 것으로 본다.

lazy에서 rich로의 전이가 만드는 그로킹을 엄밀하게 증명하는 일도 저자들이 꼽은 열린 문제다. 교사가 0이고 은닉층만 학습하는 단순한 설정에서도 과적합이 일어남을 증명하기가 어렵다. NTK 분석으로 각 뉴런이 초기값 근처에 머문다는 점을 보여도, $m$개 뉴런의 기여가 합쳐져 네트워크가 정답인 영 함수로 수렴할 수 있어 나쁜 일반화의 지속이 보장되지 않는다.

그림 2를 읽을 때도 범위를 구분할 필요가 있다. 등방 가우시안 특징에서 항상 0을 출력하는 모델의 테스트 손실은 $L(0)=\lVert\theta^\ast\rVert_2^2/m$이다. 실험의 $\lVert\theta^\ast\rVert_2=1$과 기본값 $m=1000$을 넣으면 0.001로, 임계값 0.01보다 작다. 식 (8)의 유도 역시 $\epsilon>\lVert\theta^\ast\rVert_2^2/m$을 가정한다. 따라서 이 설정에서 $t_2$는 교사를 배우는 데 걸린 시간보다 초기값을 잊는 데 걸린 시간에 가깝다고 해석할 수 있다. 또 정리 4.6의 증명이 쓰는 충분조건에는 $2048\,b^4\lVert\theta^\ast\rVert_2^4\log(4/\delta)/\epsilon^2$이 들어 있어, $n=100$과 $\epsilon=0.01$은 이를 만족하지 않는다. 충분조건이므로 실험과 모순되지는 않지만, 그림 2는 지연 시간의 경계를 확인하는 근거이지 식 (3)의 표본 수 조건을 확인하는 근거는 아니다.

저자들은 이 설정의 그로킹을 잘못 설정된 사전(prior)에서 올바르게 설정된 사전으로의 전이로 설명한다. $\lambda$가 작을 때 초기의 과적합 해는 가중치 감쇠 없이 학습한 해에 해당하고, 최종 해는 영 초기화에서 가중치 감쇠 없이 학습한 최소 노름 보간 해에 해당한다. 가중치 감쇠는 큰 무작위 초기값이 영공간에 남긴 성분을 $1/(\eta\lambda)$ 규모의 시간에 걸쳐 지운다. 이 관점에서 그로킹은 딥러닝 고유의 실패라기보다 초기화 규모, 표본 수, 가중치 감쇠가 특정하게 맞물린 학습 조건의 결과다.
