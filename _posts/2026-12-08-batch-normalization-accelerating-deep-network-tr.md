---
title: "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift"
seo_title: "Batch Normalization 논문 리뷰: 배치 정규화의 원리와 학습 가속"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/batch-normalization-accelerating-deep-network-tr/
categories:
  - AI
  - Paper Review
tags: [paper-review, batch-normalization, normalization, optimization, imagenet]
description: "미니배치 통계로 층 입력을 차원별 표준화하고 학습 가능한 γ, β로 표현력을 되돌리는 Batch Normalization의 학습·추론 절차와 역전파를 정리하고, Inception의 72.2% 검증 정확도에 학습 단계 14배 적게 도달한 ImageNet 실험의 조건을 살핀다."
related: [deep-residual-learning, transformers-without-normalization]
paper:
  authors: "Sergey Ioffe, Christian Szegedy"
  venue: "ICML 2015"
  institutions: ["Google"]
  notable_authors: ["Christian Szegedy"]
---

배치 정규화(Batch Normalization, BN)는 신경망 내부의 활성값을 차원별로 미니배치 평균과 분산을 써서 표준화한 뒤, 학습 가능한 스케일 $\gamma$와 이동 $\beta$를 다시 적용하는 층이다. 저자들은 학습 중 하위 층 파라미터가 바뀌면서 상위 층 입력 분포가 움직이는 현상을 내부 공변량 이동(internal covariate shift)이라 부른다. 이 논문은 정규화를 모델 구조 안에 넣어, 경사가 정규화 통계까지 거쳐 흐르게 하는 방식으로 이 문제를 다룬다. ImageNet에서 BN과 학습 설정 변경을 함께 적용한 Inception 변형은 원래 모델의 최고 검증 정확도 72.2%에 $2.1\cdot10^6$ 단계 만에 도달했다. 원래 모델은 같은 정확도에 $31.0\cdot10^6$ 단계가 걸렸다. BN 네트워크 6개로 만든 앙상블은 테스트 서버에서 top-5 오류 4.82%를 기록했다.

## 하위 층 갱신이 상위 층 입력 분포를 흔드는 내부 공변량 이동

SGD는 학습 집합 $x_1,\dots,x_N$에 대한 평균 손실을 최소화하는 파라미터를 찾는다.

$$
\Theta = \arg\min_{\Theta} \frac{1}{N}\sum_{i=1}^{N} \ell(x_i, \Theta)
$$

각 단계는 크기 $m$의 미니배치로 전체 경사를 추정하며, 배치가 클수록 추정의 품질이 좋아진다. 어려움은 각 층의 입력이 앞선 모든 층의 파라미터에 영향을 받는다는 데서 생긴다. 그래서 파라미터의 작은 변화가 깊이를 따라 증폭된다.

원문은 학습 시스템의 입력 분포가 바뀌는 공변량 이동(covariate shift) 개념을 하위 네트워크나 층 단위로 넓힌다. 손실이 $\ell = F_2(F_1(u, \Theta_1), \Theta_2)$로 계산되는 망에서 $x = F_1(u, \Theta_1)$로 두면, $\Theta_2$의 학습은 $x$를 입력으로 받는 하위 네트워크 $\ell = F_2(x, \Theta_2)$의 학습으로 볼 수 있다. 학습률 $\alpha$, 미니배치 크기 $m$의 경사 단계

$$
\Theta_2 \leftarrow \Theta_2 - \frac{\alpha}{m}\sum_{i=1}^{m} \frac{\partial F_2(x_i, \Theta_2)}{\partial \Theta_2}
$$

는 입력이 $x$인 독립 망 $F_2$의 경사 단계와 정확히 같다. 따라서 학습·테스트 분포를 같게 유지하는 조건처럼 망의 일반화를 돕는 입력 분포의 성질은 하위 네트워크의 학습에도 그대로 적용된다. $x$의 분포가 시간에 따라 고정되어 있으면 $\Theta_2$는 분포 변화를 보상하려고 다시 적응할 필요가 없다.

분포 고정의 효과는 하위 네트워크 바깥의 층에도 미친다. sigmoid 층 $z = g(Wu + b)$, $g(x) = 1/(1+\exp(-x))$를 예로 들면, $|x|$가 커질수록 $g'(x)$는 0으로 간다. 따라서 $x = Wu + b$에서 절댓값이 작은 차원을 제외하면 $u$로 내려가는 경사가 사라진다. $x$는 $W$, $b$뿐 아니라 아래 모든 층의 파라미터에 의존한다. 그래서 학습 중 파라미터가 바뀌면 $x$의 여러 차원이 포화 영역으로 밀려 수렴이 느려질 수 있고, 이 효과는 망이 깊을수록 커진다. 원문은 이 문제를 그동안 ReLU, 신중한 초기화, 작은 학습률로 다뤄 왔다고 정리한다. 그리고 비선형 함수 입력의 분포를 안정시키면 최적화가 포화 영역에 덜 갇혀 학습이 빨라질 것이라고 본다.

원문 2절은 학습 중 파라미터 변화 때문에 네트워크 활성값의 분포가 바뀌는 현상을 내부 공변량 이동으로 정의한다. 출발점은 입력을 화이트닝(whitening)하면 학습이 더 빨리 수렴한다는 기존 결과다. 여기서 화이트닝은 평균 0, 분산 1로 선형 변환하고 상관을 제거하는 것을 말하며, 원문은 이 결과의 근거로 LeCun et al.(1998b)과 Wiesler & Ney(2011)를 인용한다. 각 층은 아래 층이 만든 값을 입력으로 받으므로, 같은 화이트닝을 모든 층의 입력에 적용하자는 것이 이 논문의 방향이다.

## 정규화를 경사 단계 밖에서 계산하면 편향 b가 끝없이 자란다

활성값 화이트닝은 망을 직접 수정하거나 최적화 알고리즘의 파라미터가 활성값에 의존하도록 바꾸는 방식으로 할 수 있다. 원문은 이런 수정이 최적화 단계와 번갈아 일어나면, 경사 단계가 정규화까지 다시 갱신해야 하는 방향으로 파라미터를 바꾸려 해 경사 단계의 효과가 줄어들 수 있다고 지적하고, 이를 편향 예시로 보인다.

층 입력 $u$에 학습 편향 $b$를 더해 $x = u + b$를 만들고, 학습 집합에서 구한 평균을 빼서 $\widehat{x} = x - \mathrm{E}[x]$로 중심화한다고 하자. 여기서 $\mathrm{E}[x] = \frac{1}{N}\sum_{i=1}^{N} x_i$는 학습 집합의 값 $\mathcal{X} = \{x_{1\dots N}\}$에 대한 평균이다. 경사 단계가 $\mathrm{E}[x]$의 $b$ 의존성을 무시하면 $\Delta b \propto -\partial\ell/\partial\widehat{x}$로 잡아 $b \leftarrow b + \Delta b$로 갱신한다. 그런데 정규화를 다시 계산한 뒤의 출력은

$$
u + (b + \Delta b) - \mathrm{E}[u + (b + \Delta b)] = u + b - \mathrm{E}[u + b]
$$

로 갱신 전과 같다. $b$의 갱신과 뒤따른 정규화 변화가 합쳐져 층 출력도, 따라서 손실도 바뀌지 않는다. 원문은 학습이 계속되면 손실은 고정된 채 $b$만 무한히 커진다고 설명하고, 정규화가 중심화뿐 아니라 스케일까지 조정하면 문제가 더 심해질 수 있다고 덧붙인다. 저자들은 초기 실험에서 정규화 파라미터를 경사 단계 밖에서 계산했을 때 모델이 발산하는 것을 관찰했다고 적는다.

원인은 경사 하강 최적화가 정규화가 일어난다는 사실을 반영하지 않는 데 있다. 그래서 저자들은 어떤 파라미터 값에서도 망이 항상 원하는 분포의 활성값을 내도록 해, 모델 파라미터에 대한 손실의 경사가 정규화와 그 $\Theta$ 의존성까지 반영하게 하려 한다. 층 입력 $x$와 학습 집합 전체의 입력 모음 $\mathcal{X}$에 대해 정규화는 다음 변환으로 쓸 수 있다.

$$
\widehat{x} = \mathrm{Norm}(x, \mathcal{X})
$$

이 변환은 주어진 예제 $x$뿐 아니라 $\mathcal{X}$ 전체에 의존하고, $x$가 다른 층의 출력이라면 $\mathcal{X}$의 각 원소도 $\Theta$에 의존한다. 따라서 역전파에는 야코비안 $\partial\,\mathrm{Norm}(x,\mathcal{X})/\partial x$와 $\partial\,\mathrm{Norm}(x,\mathcal{X})/\partial \mathcal{X}$가 모두 필요하며, 원문은 뒤의 항을 무시하면 위와 같은 발산이 생긴다고 적는다.

이 틀 안에서 완전한 화이트닝은 비싸다. 공분산 $\mathrm{Cov}[x] = \mathrm{E}_{x\in\mathcal{X}}[xx^\top] - \mathrm{E}[x]\mathrm{E}[x]^\top$와 그 역제곱근을 구해 $\mathrm{Cov}[x]^{-1/2}(x - \mathrm{E}[x])$를 만들어야 하고, 역전파를 위해 이 변환들의 미분까지 계산해야 한다. 그래서 저자들은 미분 가능하면서도 파라미터를 갱신할 때마다 학습 집합 전체를 분석하지 않아도 되는 정규화를 찾는다. 선행 연구 중에는 한 예제 안의 통계나, 이미지를 다루는 신경망에서 한 위치의 여러 특징 맵에 걸친 통계로 정규화하는 방법도 있다(Lyu & Simoncelli, 2008 등). 원문은 이 방식이 활성값의 절대 스케일을 버려 표현 능력을 바꾼다고 지적한다. 대신 학습 데이터 전체의 통계를 기준으로 정규화하는 것을 목표로 둔다.

## 차원별 미니배치 표준화와 표현력을 되돌리는 γ, β

BN은 화이트닝을 두 가지로 단순화한다.

첫째, 층 입력의 특징들을 함께 화이트닝하지 않고 스칼라 특징 하나하나를 독립적으로 평균 0, 분산 1로 표준화한다. $d$차원 입력 $x = (x^{(1)}, \dots, x^{(d)})$의 각 차원 $k$는 다음처럼 정규화한다.

$$
\widehat{x}^{(k)} = \frac{x^{(k)} - \mathrm{E}[x^{(k)}]}{\sqrt{\mathrm{Var}[x^{(k)}]}}
$$

여기서 기댓값과 분산은 학습 집합 전체에서 계산한다. 원문은 특징 사이의 상관을 제거하지 않아도 이런 정규화가 수렴을 빠르게 한다는 LeCun et al.(1998b)의 결과를 근거로 든다.

둘째, 학습 집합 전체 대신 미니배치마다 각 활성값의 평균과 분산을 추정한다. 매 단계가 학습 집합 전체를 쓰는 배치 설정이라면 전체 집합으로 정규화하겠지만, 확률적 최적화에서는 이것이 비현실적이기 때문이다. 미니배치 통계를 쓰면 정규화에 쓰는 통계가 경사 역전파에 그대로 참여한다. 미니배치 추정이 가능한 것은 첫째 단순화 덕분이다. 공분산 행렬 전체를 미니배치로 추정하면, 미니배치 크기가 화이트닝할 활성값 수보다 작기 쉬워 공분산 행렬이 특이(singular)해진다. 그러면 별도의 정규화(regularization)가 필요하다. 차원별 분산은 이 문제를 피한다.

표준화만 하면 층이 표현할 수 있는 함수가 바뀔 수 있다. 원문이 드는 예로, sigmoid의 입력을 표준화하면 입력이 비선형 함수의 선형 구간에 묶인다. 그래서 삽입한 변환이 항등 변환까지 표현할 수 있도록 활성값 $x^{(k)}$마다 학습 파라미터 쌍 $\gamma^{(k)}, \beta^{(k)}$를 두고, 표준화된 값을 스케일하고 이동한다.

$$
y^{(k)} = \gamma^{(k)}\widehat{x}^{(k)} + \beta^{(k)}
$$

두 파라미터는 원래 모델 파라미터와 함께 학습된다. 원문은 $\gamma^{(k)} = \sqrt{\mathrm{Var}[x^{(k)}]}$, $\beta^{(k)} = \mathrm{E}[x^{(k)}]$로 두면 원래 활성값을 복원할 수 있다고 설명한다. 원래 활성값이 최적이라면 그 상태도 표현할 수 있다는 뜻이다.

정규화는 활성값마다 독립적으로 적용되므로 한 활성값에 집중해 첨자 $k$를 생략한다. 미니배치 $\mathcal{B} = \{x_{1\dots m}\}$에 대한 Algorithm 1은 다음 네 줄이다.

$$
\begin{aligned}
\mu_{\mathcal{B}} &\leftarrow \frac{1}{m}\sum_{i=1}^{m} x_i \\
\sigma_{\mathcal{B}}^2 &\leftarrow \frac{1}{m}\sum_{i=1}^{m} (x_i - \mu_{\mathcal{B}})^2 \\
\widehat{x}_i &\leftarrow \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} \\
y_i &\leftarrow \gamma\widehat{x}_i + \beta \equiv \mathrm{BN}_{\gamma,\beta}(x_i)
\end{aligned}
$$

1~2행이 미니배치 평균과 분산, 3행이 정규화, 4행이 스케일과 이동이다. $\epsilon$은 수치 안정을 위해 미니배치 분산에 더하는 상수다. 원문은 $\mathrm{BN}_{\gamma,\beta}: x_{1\dots m} \to y_{1\dots m}$을 배치 정규화 변환(Batch Normalizing Transform)이라 부른다. $y = \mathrm{BN}_{\gamma,\beta}(x)$라는 표기는 예제 하나의 함수처럼 보이지만, $y_i$는 $\mu_\mathcal{B}$와 $\sigma_\mathcal{B}^2$를 통해 같은 미니배치의 다른 예제에도 의존한다. 이 의존성은 아래의 역전파 구현과 뒤의 정규화(regularization) 효과 해석에서 다시 등장한다. 앞의 항등 복원을 이 식으로 옮기면, $\epsilon$을 무시하고 $\gamma = \sigma_\mathcal{B}$, $\beta = \mu_\mathcal{B}$를 넣었을 때 $y_i = x_i$가 되는 계산이다.

다음 층으로 넘어가는 것은 $y$이고 $\widehat{x}$는 변환 내부의 값이지만, 원문은 $\widehat{x}$의 존재가 핵심이라고 본다. 1~2행의 정의에서 $\epsilon$을 무시하면 $\sum_{i=1}^{m}\widehat{x}_i = 0$, $\frac{1}{m}\sum_{i=1}^{m}\widehat{x}_i^2 = 1$이 성립한다($\epsilon > 0$이면 제곱 평균은 $\sigma_\mathcal{B}^2/(\sigma_\mathcal{B}^2+\epsilon)$이다). 원문은 이 두 식에 기댓값을 취해, 미니배치 원소들이 같은 분포에서 뽑히고 $\epsilon$을 무시하면 $\widehat{x}$의 분포는 기댓값 0, 분산 1을 갖는다고 설명한다. 그리고 정규화된 활성값 $\widehat{x}^{(k)}$ 각각을, 선형 변환 $y^{(k)} = \gamma^{(k)}\widehat{x}^{(k)} + \beta^{(k)}$와 원래 망의 나머지 처리로 이루어진 하위 네트워크의 입력으로 본다. 이 입력들의 결합 분포는 학습 중 바뀔 수 있지만 평균과 분산은 고정되므로, 하위 네트워크와 망 전체의 학습이 빨라질 것이라는 것이 저자들의 기대다.

### 평균과 분산을 거쳐 흐르는 역전파

앞 절의 발산을 피하려면 $\mu_\mathcal{B}$와 $\sigma_\mathcal{B}^2$를 상수로 취급하지 말고 이들을 통과해 역전파해야 한다. 원문은 연쇄 법칙으로 다음 경사를 유도한다.

$$
\begin{aligned}
\frac{\partial \ell}{\partial \widehat{x}_i} &= \frac{\partial \ell}{\partial y_i} \cdot \gamma \\
\frac{\partial \ell}{\partial \sigma_{\mathcal{B}}^2} &= \sum_{i=1}^{m} \frac{\partial \ell}{\partial \widehat{x}_i} \cdot (x_i - \mu_{\mathcal{B}}) \cdot \frac{-1}{2}(\sigma_{\mathcal{B}}^2 + \epsilon)^{-3/2} \\
\frac{\partial \ell}{\partial \mu_{\mathcal{B}}} &= \sum_{i=1}^{m} \frac{\partial \ell}{\partial \widehat{x}_i} \cdot \frac{-1}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} \\
\frac{\partial \ell}{\partial x_i} &= \frac{\partial \ell}{\partial \widehat{x}_i} \cdot \frac{1}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} + \frac{\partial \ell}{\partial \sigma_{\mathcal{B}}^2} \cdot \frac{2(x_i - \mu_{\mathcal{B}})}{m} + \frac{\partial \ell}{\partial \mu_{\mathcal{B}}} \cdot \frac{1}{m} \\
\frac{\partial \ell}{\partial \gamma} &= \sum_{i=1}^{m} \frac{\partial \ell}{\partial y_i} \cdot \widehat{x}_i \\
\frac{\partial \ell}{\partial \beta} &= \sum_{i=1}^{m} \frac{\partial \ell}{\partial y_i}
\end{aligned}
$$

넷째 식의 세 항이 $x_i$에서 손실로 가는 세 경로다. 첫째 항은 $x_i$가 자기 정규화 값 $\widehat{x}_i$에 직접 들어가는 경로다. 둘째 항은 분산을 거치는 경로로, $\mu_\mathcal{B}$를 고정했을 때의 $\partial\sigma_\mathcal{B}^2/\partial x_i = 2(x_i-\mu_\mathcal{B})/m$이 곱해진다. 셋째 항은 평균을 거치는 경로로, $\partial\mu_\mathcal{B}/\partial x_i = 1/m$이 곱해진다. 셋째 식에 분산을 거쳐 평균으로 가는 항이 없는 것은, 보충 계산으로 보면 $\partial\sigma_\mathcal{B}^2/\partial\mu_\mathcal{B} = -\frac{2}{m}\sum_{i}(x_i-\mu_\mathcal{B}) = 0$이기 때문이다.

$\partial\ell/\partial\mu_\mathcal{B}$와 $\partial\ell/\partial\sigma_\mathcal{B}^2$는 미니배치 전체에 걸친 합이므로, 한 예제의 경사에는 같은 미니배치에 있는 다른 예제들의 손실 경사가 섞인다. 통계를 거치는 두 경로를 빼고 직접 경로만 남기는 것은 앞 절에서 $\partial\,\mathrm{Norm}/\partial\mathcal{X}$ 항을 버린 계산에 대응한다고 볼 수 있다. 자동 미분으로 구현할 때 $\mu_\mathcal{B}$와 $\sigma_\mathcal{B}^2$를 역전파 그래프에서 떼어내면 안 되는 이유다. 원문은 이렇게 미분 가능한 변환이 정규화된 활성값을 망에 도입하고, 학습되는 아핀 변환이 항등 변환을 표현할 수 있게 해 망의 용량을 보존한다고 정리한다.

## 추론에서는 모집단 통계로 고정해 선형 변환 하나로 접는다

Algorithm 2는 망 전체의 절차를 정한다. 먼저 정규화할 활성값 부분집합 $\{x^{(k)}\}_{k=1}^K$를 고른다. 그리고 각각에 BN 변환을 추가해, 원래 $x^{(k)}$를 받던 층이 $y^{(k)}$를 받게 한다. 이렇게 만든 학습용 망 $N^{\mathrm{tr}}_{\mathrm{BN}}$에서 $\Theta \cup \{\gamma^{(k)},\beta^{(k)}\}_{k=1}^K$를 함께 학습한다. 학습에는 배치 경사 하강, 미니배치 크기 $m > 1$인 SGD, Adagrad 같은 SGD 변형을 쓸 수 있다.

미니배치에 의존하는 정규화는 학습을 효율적으로 만든다. 하지만 원문은 이 의존성이 추론에서는 필요하지도 바람직하지도 않다고 말한다. 추론 출력은 입력에만 결정적으로 의존해야 하기 때문이다. 그래서 학습이 끝난 뒤에는 미니배치 통계 대신 모집단 통계로 정규화한다.

$$
\widehat{x} = \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}}
$$

원문은 $\epsilon$을 무시하면 이렇게 정규화한 값도 학습 때와 같이 평균 0, 분산 1을 갖는다고 설명한다. 모집단 통계는 Algorithm 2의 10행에서 정한다. 파라미터를 고정한 추론용 망 $N^{\mathrm{inf}}_{\mathrm{BN}}$을 만든 뒤, 크기 $m$인 학습 미니배치 여러 개를 처리해 통계를 평균한다.

$$
\mathrm{E}[x] \leftarrow \mathrm{E}_{\mathcal{B}}[\mu_\mathcal{B}], \qquad
\mathrm{Var}[x] \leftarrow \frac{m}{m-1}\,\mathrm{E}_{\mathcal{B}}[\sigma_\mathcal{B}^2]
$$

Algorithm 1의 미니배치 분산은 $1/m$로 나눈 값이고, 원문은 그 평균에 $m/(m-1)$을 곱한 비편향 추정(unbiased estimate)을 모집단 분산으로 쓴다. 학습 도중에는 이 대신 이동 평균을 써서 모델 정확도를 추적할 수 있다고 원문은 덧붙인다. 통계가 고정되면 정규화는 활성값마다 적용되는 선형 변환이 된다. 이를 $\gamma$ 스케일·$\beta$ 이동과 합치면 BN 전체가 하나의 선형 변환으로 바뀐다(11행).

$$
y = \frac{\gamma}{\sqrt{\mathrm{Var}[x] + \epsilon}}\cdot x + \left(\beta - \frac{\gamma\,\mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}}\right)
$$

이 식은 $y = \gamma\widehat{x} + \beta$에 위의 모집단 정규화를 넣어 정리한 것과 같다. 학습 시 출력식의 $\mu_\mathcal{B}$, $\sigma_\mathcal{B}^2$ 자리에 모집단 통계를 넣은 형태다.

한 활성값에 대해 학습 시 순전파와 추론용 접기를 계산 순서대로 옮기면 다음과 같다. 합성곱 층이라면 `bn_forward_train`의 `xs`는 한 특징 맵에 속한 값 $m\cdot pq$개가 된다(다음 절 참조).

```python
def bn_forward_train(xs, gamma, beta, eps):
    # xs: 한 활성값의 미니배치 값 m개 (m > 1)
    m = len(xs)
    mu = sum(xs) / m                                   # 미니배치 평균
    var = sum((x - mu) ** 2 for x in xs) / m           # 1/m로 나눈 미니배치 분산
    ys = [gamma * (x - mu) / (var + eps) ** 0.5 + beta for x in xs]
    return ys, mu, var   # 역전파는 mu, var를 거치는 경로까지 포함해야 한다

def fold_for_inference(batch_mus, batch_vars, m, gamma, beta, eps):
    # 학습이 끝난 뒤, 크기 m인 학습 미니배치 여러 개에서 얻은 통계를 평균한다
    n = len(batch_mus)
    mean = sum(batch_mus) / n
    var = m / (m - 1) * sum(batch_vars) / n            # 비편향 보정
    scale = gamma / (var + eps) ** 0.5
    shift = beta - gamma * mean / (var + eps) ** 0.5
    return scale, shift                                # 추론: y = scale * x + shift
```

Algorithm 1과 2를 옮길 때 혼동하기 쉬운 지점이 두 곳 있다. 하나는 분산 추정량과 그에 걸린 미니배치 크기 조건이다. 학습 중 표준화에는 $1/m$로 나눈 미니배치 분산을 쓰고, 추론용 모집단 분산에는 $m/(m-1)$ 보정을 적용한다. 두 곳을 같은 추정량으로 통일하면 Algorithm 2와 다른 결과가 나온다. 이 보정은 $m > 1$에서만 정의되며, 원문 3.1절도 SGD 학습의 미니배치 크기를 $m > 1$로 명시한다. 학습 시 출력식 자체는 $m = 1$에서도 계산되지만, 이때는 $\mu_\mathcal{B} = x_1$, $\sigma_\mathcal{B}^2 = 0$이어서 분자가 0이 되므로 정규화된 값은 항상 0이고 출력은 입력과 관계없이 $\beta$가 된다. 다른 하나는 미니배치 의존성이다. 학습 시 출력은 같은 미니배치에 어떤 예제가 함께 들어왔는지에 따라 달라지므로, 추론 경로에서 미니배치 통계를 계속 쓰면 원문이 요구하는 결정적 출력 조건이 깨진다.

## 비선형 함수 앞의 Wu, 합성곱에서는 특징 맵 단위의 m·p·q개

BN은 망의 어떤 활성값 집합에도 적용할 수 있다. 원문은 그중 아핀 변환 뒤에 원소별 비선형 함수가 오는 형태에 집중한다.

$$
z = g(Wu + b)
$$

$W$와 $b$는 학습 파라미터이고 $g$는 sigmoid나 ReLU다. 이 형태는 완전연결 층과 합성곱 층을 모두 포함한다. BN은 비선형 함수 바로 앞, 즉 $x = Wu + b$에 넣는다.

층 입력 $u$를 정규화할 수도 있었다. 하지만 원문은 $u$가 다른 비선형 함수의 출력일 가능성이 크다고 본다. 그러면 분포의 모양 자체가 학습 중 바뀌기 쉬워, 1차·2차 모멘트만 고정해서는 공변량 이동이 없어지지 않는다. 반면 $Wu + b$는 대칭이고 희소하지 않은, 원문 표현으로 "더 가우시안에 가까운" 분포를 가질 가능성이 크다. 그래서 이것을 정규화하면 분포가 안정되기 쉽다는 것이 원문의 설명이다.

$Wu + b$를 정규화하면 편향 $b$는 뒤따르는 평균 빼기에서 상쇄된다. 미니배치 평균의 정의로 보면 $Wu_i + b$의 평균은 $Wu$의 평균에 $b$를 더한 값이어서, 빼고 나면 $b$가 사라진다. 원문은 $b$의 역할을 Algorithm 1의 $\beta$가 대신한다고 정리하고, 층을 다음과 같이 바꾼다.

$$
z = g(\mathrm{BN}(Wu))
$$

BN은 $x = Wu$의 각 차원에 독립적으로 적용되며, 차원마다 별도의 $\gamma^{(k)}, \beta^{(k)}$를 둔다.

합성곱 층에서는 합성곱 성질도 지켜야 한다. 같은 특징 맵의 서로 다른 위치에 있는 원소가 같은 방식으로 정규화되어야 한다는 조건이다. 그래서 Algorithm 1의 $\mathcal{B}$를 한 특징 맵에 속한 값 전체로 잡는다. 미니배치의 모든 원소와 모든 공간 위치를 함께 묶는 것이다. 미니배치 크기가 $m$, 특징 맵 크기가 $p\times q$이면 유효 미니배치 크기는 $m' = |\mathcal{B}| = m\cdot pq$다. $\gamma^{(k)}, \beta^{(k)}$도 활성값마다가 아니라 특징 맵마다 한 쌍을 학습한다. Algorithm 2도 같은 방식으로 바뀌어, 추론 때는 한 특징 맵의 모든 활성값에 같은 선형 변환을 적용한다.

## 가중치 스케일 a가 야코비안에서 사라지는 계산과 높은 학습률

전통적인 깊은 망에서는 학습률이 너무 높으면 경사가 폭발하거나 소실될 수 있고, 나쁜 국소 최솟값에 갇힐 수도 있다. 원문은 BN이 망 전체의 활성값을 정규화해 층 파라미터의 작은 변화가 깊이를 따라 증폭되지 않게 막는다고 설명한다. 예를 들어 sigmoid가 비포화 영역에 머물기 쉬워진다.

원문이 드는 두 번째 근거는 파라미터 스케일이다. 큰 학습률은 층 파라미터의 스케일을 키울 수 있다. 커진 파라미터는 역전파에서 경사를 증폭해 모델 발산으로 이어진다. BN을 쓰면 스칼라 $a$에 대해

$$
\mathrm{BN}(Wu) = \mathrm{BN}((aW)u)
$$

이므로 $\partial\,\mathrm{BN}((aW)u)/\partial u = \partial\,\mathrm{BN}(Wu)/\partial u$다. 즉 가중치 스케일이 층 야코비안에도, 따라서 경사 전파에도 영향을 주지 않는다. 또 $\partial\,\mathrm{BN}((aW)u)/\partial (aW) = \frac{1}{a}\,\partial\,\mathrm{BN}(Wu)/\partial W$이므로 가중치가 클수록 경사가 작아진다. 원문은 이 성질 때문에 BN이 파라미터의 증가를 안정시킨다고 설명한다.

원문은 이 등식을 스칼라 $a$에 대해 적지만, 학습 시 출력식에 넣어 보면 성립 조건이 드러난다. $x = Wu$의 한 차원에서 $W$를 $a$배 하면 그 차원의 값과 미니배치 평균은 $a$배, 표준편차는 $|a|$배가 되어 정규화된 값은 다음과 같다.

$$
\frac{a(x_i - \mu_\mathcal{B})}{\sqrt{a^2\sigma_\mathcal{B}^2 + \epsilon}} = \operatorname{sign}(a)\,\frac{x_i - \mu_\mathcal{B}}{\sqrt{\sigma_\mathcal{B}^2 + \epsilon/a^2}}
$$

$a < 0$이면 부호가 뒤집히므로 등식은 $a > 0$인 경우로 한정된다. $a > 0$에서 $\epsilon$을 무시하면 등식은 정확히 성립하고, $\epsilon > 0$이면 $\epsilon$과 $\epsilon/a^2$이 모두 $\sigma_\mathcal{B}^2$보다 충분히 작을 때 근사로 성립한다.

원문은 BN이 층 야코비안의 특이값을 1에 가깝게 만들 수 있다고도 추측하고, Saxe et al.(2013)을 인용해 이 성질이 학습에 유리하다고 설명한다. 정규화된 입력을 받는 연속된 두 층에서, 정규화된 벡터 사이의 변환을 $\widehat{z} = F(\widehat{x})$라 하자. $\widehat{x}$와 $\widehat{z}$가 가우시안이고 상관이 없으며, $F(\widehat{x}) \approx J\widehat{x}$가 주어진 파라미터에서의 선형 변환이라고 가정한다. 그러면 두 벡터 모두 공분산이 단위행렬이므로

$$
I = \mathrm{Cov}[\widehat{z}] = J\,\mathrm{Cov}[\widehat{x}]\,J^\top = JJ^\top
$$

이 되어 $J$는 직교 행렬이고, 역전파에서 경사 크기를 보존한다. 저자들은 이 가정들이 실제로는 성립하지 않는다고 명시하면서, BN이 경사 전파를 더 안정적으로 만들 것이라는 기대는 추가 연구 과제로 남겨 둔다.

## MNIST sigmoid 망에서 본 입력 분포의 15·50·85 백분위수

내부 공변량 이동이 학습에 주는 영향과 BN의 효과를 보려고, 저자들은 MNIST 숫자 분류에 매우 단순한 망을 썼다. 입력은 28×28 이진 이미지이고, 활성값 100개짜리 완전연결 은닉층 3개를 쌓았다. 각 은닉층은 sigmoid로 $y = g(Wu + b)$를 계산하고, $W$는 작은 무작위 가우시안 값으로 초기화했다. 마지막 은닉층 뒤에는 클래스당 하나씩 활성값 10개를 내는 완전연결 층과 교차 엔트로피 손실을 붙였다. 미니배치당 60개 예제로 50000 단계 학습했고, BN은 3.1절 방식대로 각 은닉층에 넣었다. 저자들은 이 구조가 MNIST 최고 성능에 미치지 못하며, 목적은 기준선과 BN 망의 비교라고 밝힌다.

Figure 1(a)는 학습이 진행됨에 따라 두 망이 보류(held-out) 테스트 데이터에서 맞힌 비율을 보여 주며, BN 망의 테스트 정확도가 더 높다. 원인을 보려고 저자들은 각 망의 마지막 은닉층에서 전형적인 활성값 하나를 골라, sigmoid 입력 분포가 학습 중 어떻게 바뀌는지 15·50·85 백분위수로 추적했다(Figure 1(b, c)). 원래 망에서는 분포의 평균과 분산이 모두 시간에 따라 크게 바뀌었다. 원문은 이것이 다음 층의 학습을 어렵게 한다고 해석한다. BN 망의 분포는 학습 내내 훨씬 안정적이었다.

![MNIST 망의 테스트 정확도와 sigmoid 입력 분포의 변화](/assets/img/posts/batch-normalization-accelerating-deep-network-tr/figure1.png){: w="800" }
_그림 1. 왼쪽: BN 유무에 따른 MNIST 망의 학습 단계별 테스트 정확도(점선 BN 없음, 실선 BN 있음). 가운데(BN 없음)와 오른쪽(BN 있음): 마지막 은닉층의 전형적인 sigmoid 입력 분포를 15·50·85 백분위수로 나타낸 변화. 원문은 BN 망의 더 안정적인 분포를 내부 공변량 이동 감소로 설명한다._

이 실험은 기준선과 BN 망을 비교한 것이다. 분포 안정과 테스트 정확도 향상이 같은 비교에서 함께 관찰되었지만, 둘의 인과 연결은 저자들의 해석이다. 3.3절의 스케일 불변성처럼 BN이 학습에 영향을 주는 다른 경로와 분포 안정의 효과를 이 실험이 따로 분리하지는 않는다.

## BN-Inception: 학습률 30배와 일곱 가지 설정 변경

ImageNet 실험의 기준 모델은 새로운 Inception 변형이다. 1000개 클래스를 softmax로 예측하고, 합성곱 층에는 ReLU를 쓴다. Szegedy et al.(2014)의 원래 망과 가장 큰 차이는 5×5 합성곱 층을 필터가 최대 128개인 3×3 합성곱 층 두 개로 바꾼 점이다. 파라미터는 $13.6\cdot10^6$개이고, 최상단 softmax 층 외에는 완전연결 층이 없다. 원문은 이 모델을 이후 Inception이라 부른다. 학습은 대규모 분산 환경에서 모델 복제본 10개가 각각 5개 단계를 동시에 진행하는 방식으로 했다. 최적화는 모멘텀을 쓴 비동기 SGD, 미니배치 크기는 32다. 평가는 보류된 검증 데이터에서 이미지당 crop 하나로 잰 top-1 정확도로 한다. BN은 모든 변형에서 각 비선형 함수의 입력에 3.2절의 합성곱 방식으로 넣었고, 나머지 구조는 그대로 두었다.

원문은 BN을 넣기만 해서는 방법의 이점을 다 쓰지 못한다고 보고, 다음 설정을 함께 바꿨다.

- 학습률 증가: 3.3절의 근거대로 더 높은 학습률로 학습 속도를 높였고, 원문은 부작용이 없었다고 적는다.
- Dropout 제거: BN-Inception에서 Dropout을 빼자 검증 정확도가 높아졌다.
- 학습 예제를 더 철저히 셔플: 샤드 내부 셔플(within-shard shuffling)로 같은 예제들이 늘 같은 미니배치에 묶이지 않게 했다. 검증 정확도가 약 1% 개선되었다.
- L2 가중치 정규화 축소: L2 손실의 가중치를 5분의 1로 줄였고, 보류 검증 데이터의 정확도가 개선되었다.
- 학습률 감쇠 가속: Inception은 학습률을 지수적으로 감쇠했는데, 망이 더 빨리 학습되므로 학습률을 6배 빠르게 낮췄다.
- Local Response Normalization 제거: BN과 함께 쓰면 필요 없다고 보았다.
- 광도 왜곡 축소: BN 망은 더 빨리 학습해 각 예제를 더 적은 횟수만 보므로, 왜곡을 줄여 더 "실제에 가까운" 이미지에 집중하게 했다.

모든 망은 LSVRC2012 학습 데이터로 학습하고 검증 데이터로 평가했다. 비교 대상은 다섯 가지다.

- Inception: 초기 학습률 0.0015.
- BN-Baseline: Inception의 각 비선형 함수 앞에 BN만 추가했다.
- BN-x5: BN에 위의 설정 변경을 더하고 초기 학습률을 5배인 0.0075로 올렸다. 원래 Inception에 같은 학습률을 쓰면 파라미터가 기계 무한대(machine infinity)에 도달했다.
- BN-x30: BN-x5와 같되 초기 학습률을 Inception의 30배인 0.045로 올렸다.
- BN-x5-Sigmoid: BN-x5에서 ReLU 대신 sigmoid를 썼다.

![Inception과 BN 변형들의 학습 단계별 검증 정확도](/assets/img/posts/batch-normalization-accelerating-deep-network-tr/figure2.png){: w="700" }
_그림 2. Inception과 BN 변형들의 학습 단계별 단일 crop 검증 정확도. 마름모는 각 망이 Inception의 최고 정확도에 도달한 지점이다._

원문 Figure 3은 각 망이 Inception의 최고 정확도 72.2%에 도달하는 데 걸린 학습 단계 수와 각 망의 최고 검증 정확도를 표로 보여 준다.

| 모델 | 72.2% 도달 단계 | 최고 정확도 |
|---|---|---|
| Inception | $31.0 \cdot 10^6$ | 72.2% |
| BN-Baseline | $13.3 \cdot 10^6$ | 72.7% |
| BN-x5 | $2.1 \cdot 10^6$ | 73.0% |
| BN-x30 | $2.7 \cdot 10^6$ | 74.8% |
| BN-x5-Sigmoid | — | 69.8% |

BN만 넣은 BN-Baseline도 Inception의 절반이 안 되는 단계로 같은 정확도에 닿는다. 설정 변경까지 더한 BN-x5는 $2.1\cdot10^6$ 단계로, 원문은 이를 Inception의 $31.0\cdot10^6$ 단계보다 14배 적다고 표현한다. 서론은 같은 비교를 학습 단계의 7%만으로 성능을 맞췄다고 표현한다. BN-x30은 72.2%에 닿는 데 $2.7\cdot10^6$ 단계가 걸려 BN-x5의 $2.1\cdot10^6$ 단계보다 초반에 다소 느렸다. 하지만 최고 정확도는 74.8%로 BN-x5의 73.0%보다 높았고, 74.8%에 도달한 시점은 $6\cdot10^6$ 단계였다. 원문은 이를 Inception이 72.2%에 닿는 데 필요한 단계보다 5배 적다고 쓴다. 학습률을 더 올렸을 때 초반에는 느리고 최종 정확도는 높아지는 이 현상을 저자들은 직관에 반한다고 보고 추가 조사가 필요하다고 적는다.

BN-x5-Sigmoid의 단계 칸이 비어 있는 것은 최고 정확도 69.8%가 72.2%보다 낮기 때문이다. BN 없이 sigmoid를 쓴 Inception은 1/1000보다 나은 정확도, 즉 우연 수준을 넘지 못했다. 저자들은 이 비교를 내부 공변량 이동이 줄어든 덕분에 sigmoid 깊은 망도 학습된다는 근거로 제시한다. 다만 BN 쪽 망에는 BN-x5의 설정 변경과 높은 학습률도 함께 들어 있으므로, 이 비교만으로 학습 가능해진 원인을 내부 공변량 이동 감소 하나로 좁히기는 어렵다.

설계 판단에 쓸 때 주의할 점이 두 가지 있다. 첫째, BN-x5와 BN-x30은 BN과 위의 일곱 가지 변경(학습률 증가 포함)을 한꺼번에 적용한 결과다. 그래서 BN-Baseline의 $13.3\cdot10^6$ 단계에서 BN-x5의 $2.1\cdot10^6$ 단계로 줄어든 효과를 학습률 하나나 특정 변경 하나의 몫으로 나눌 수 없다. 개별 변경에 대해 원문이 적은 근거는 셔플링의 약 1% 개선과 Dropout 제거·L2 축소에 따른 검증 정확도 향상이라는 서술이다. 둘째, 속도 비교의 단위는 학습 단계 수다. 단계당 계산량의 차이는 이 수치에 담기지 않는다.

## 6개 BN-x30 변형 앙상블의 4.82% top-5 오류와 비교 조건

원문 작성 시점에 ImageNet Large Scale Visual Recognition Competition에서 가장 좋은 결과는 기존 모델들의 Deep Image 앙상블(Wu et al., 2015)과 He et al.(2015)의 앙상블이었다. 후자는 ILSVRC 테스트 서버 기준 top-5 오류 4.94%를 보고했다. BN 앙상블은 같은 테스트 서버에서 4.82%를 기록했다. 원문은 이 결과가 이전 최고 결과를 넘고, Russakovsky et al.(2014)이 추정한 사람 평가자의 정확도보다도 높다고 적는다.

앙상블은 망 6개로 구성했다. 각 망은 BN-x30을 바탕으로 다음 수정 중 일부를 적용했다.

- 합성곱 층의 초기 가중치를 키웠다.
- Dropout을 썼다. 확률은 5% 또는 10%로, 원래 Inception의 40%보다 낮다.
- 모델의 마지막 은닉층들에 합성곱 방식이 아닌 BN을 적용했다.

각 망은 약 $6\cdot10^6$ 단계 뒤 최고 정확도에 도달했다. 앙상블 예측은 구성 망들이 예측한 클래스 확률의 산술 평균이며, 앙상블과 multi-crop 추론의 세부 사항은 Szegedy et al.(2014)과 비슷하다고 원문은 적는다.

원문 Figure 4는 BN-Inception을 이전 최고 결과들과 비교하는 표다.

| 모델 | 해상도 | crop 수 | 모델 수 | Top-1 오류 | Top-5 오류 |
|---|---|---|---|---|---|
| GoogLeNet ensemble | 224 | 144 | 7 | - | 6.67% |
| Deep Image low-res | 256 | - | 1 | - | 7.96% |
| Deep Image high-res | 512 | - | 1 | 24.88 | 7.42% |
| Deep Image ensemble | up to 512 | - | - | - | 5.98% |
| MSRA multicrop | up to 480 | - | - | - | 5.71% |
| MSRA ensemble | up to 480 | - | - | - | 4.94%\* |
| BN-Inception single crop | 224 | 1 | 1 | 25.2% | 7.82% |
| BN-Inception multicrop | 224 | 144 | 1 | 21.99% | 5.82% |
| BN-Inception ensemble | 224 | 144 | 6 | 20.1% | 4.82%\* |

이 표를 읽을 때는 평가 집합이 행마다 다르다는 점을 먼저 확인해야 한다. \* 표시가 붙은 앙상블 결과는 테스트 서버에서 잰 테스트 집합 결과이고, 나머지는 이미지 50000장의 검증 집합 결과다. 같은 BN-Inception을 검증 집합 top-5 오류로 보면 단일 crop 7.82%, crop 144개 5.82%, 6개 모델 앙상블 4.9%로 내려가고, 앙상블의 테스트 서버 결과가 4.82%다. 다른 행과 비교할 때는 해상도 조건도 함께 봐야 한다. BN-Inception은 해상도 224를 쓰고, Deep Image 행은 256, 512, 최대 512를, MSRA 행은 최대 480을 쓴다.

## 미니배치 구성에서 오는 정규화 효과와 저자가 남긴 질문

Dropout을 빼도 정확도가 오른 이유에 대해, 저자들은 BN이 Dropout과 비슷한 정규화(regularization) 효과를 낸다고 추측한다. 한 학습 예제에서 관찰되는 활성값이 같은 미니배치에 무작위로 함께 뽑힌 예제들에 따라 달라지기 때문이다. 앞 절의 역전파 구조에서 본 대로 같은 미니배치의 다른 예제가 출력과 경사 모두에 섞인다. 셔플링으로 같은 예제들이 늘 같은 미니배치에 묶이지 않게 했을 때 검증 정확도가 약 1% 오른 결과를, 원문은 이 해석과 일관된 관찰로 제시한다. 같은 예제가 볼 때마다 다르게 영향을 받을 때 무작위성의 이점이 가장 크다는 논리다. 원문의 표현은 BN이 "일부 경우"나 "자주" Dropout을 불필요하게 만든다는 정도이고, 최고 결과를 낸 앙상블의 구성 망에 적용한 수정 후보에도 5% 또는 10% 확률의 Dropout이 들어 있다. 저자들은 결론에서 BN의 정규화 성질에 대한 추가 연구가 필요하다고 적는다.

원문은 비슷한 선행 기법으로 Gülçehre & Bengio(2013)의 표준화 층(standardization layer)을 들고 목적이 다르다고 구분한다. BN은 학습 내내 활성값 분포를 안정시키려고 비선형 함수의 입력을 정규화한다. 모멘트를 맞추는 것이 분포 안정에 더 효과적인 위치라고 보기 때문이다. 표준화 층은 비선형 함수의 출력에 적용되어 활성값이 더 희소해진다. 저자들은 BN 유무와 상관없이 비선형 함수의 입력이 희소한 것으로 관찰되지 않았다고 적는다. 그 밖에 BN의 차이로는 항등 변환을 표현하는 학습된 스케일·이동, 합성곱 층 처리, 미니배치에 의존하지 않는 결정적 추론을 든다.

결론에서 저자들이 남긴 과제는 세 갈래다.

- 순환 신경망(RNN) 적용: 내부 공변량 이동과 경사 소실·폭발이 특히 심할 수 있는 구조로, 3.3절의 경사 전파 가설을 더 철저히 시험할 수 있다고 본다.
- 도메인 적응: 새 데이터 분포에서 Algorithm 2의 모집단 평균과 분산만 다시 계산해도 일반화가 쉬워지는지 확인하려 한다.
- 알고리즘의 이론적 분석.

본문에서도 3.3절 야코비안 논증의 가정과 BN-x30의 학습 곡선은 추가 연구 대상으로 남아 있다.

보고된 결과는 미니배치 크기 60(MNIST)과 32(ImageNet) 설정에서 나온 것이다. 학습 시 출력이 미니배치 구성에 의존하는 구조이므로, 이 크기는 결과를 다른 설정으로 옮길 때 함께 확인해야 할 조건이다. 추가 파라미터는 원문 정리대로 활성값당 두 개이고, 합성곱 층에서는 특징 맵당 두 개다.
