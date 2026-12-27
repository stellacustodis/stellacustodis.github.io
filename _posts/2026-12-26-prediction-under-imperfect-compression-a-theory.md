---
title: "Prediction Under Imperfect Compression: A Theory of Approximate MDL"
seo_title: "근사 MDL 논문 리뷰: 불완전한 압축으로도 예측이 되는 조건"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/prediction-under-imperfect-compression-a-theory/
categories:
  - AI
  - Paper Review
tags: [paper-review, mdl, learning-theory, kolmogorov-complexity, sequential-prediction]
description: "MDL 목적함수를 근사로만 최소화할 때 순차 예측의 누적 오차 보장이 언제 남는지를 가른 이론 논문. 고정된 덧셈 오차는 λ ≥ 1에서 견디지만, λ < 1이거나 곱셈 오차를 허용하면 보편 모델 클래스에서 보장이 사라진다."
paper:
  authors: "Qian Li, Xinyu Mao, Shang-Hua Teng, Guangxu Yang"
  venue: "NeurIPS 2026"
  presentation: "Oral"
  institutions: ["Shenzhen Research Institute of Big Data", "University of Southern California"]
  arxiv: "https://arxiv.org/abs/2606.04834"
---

최소 기술 길이(Minimum Description Length, MDL)는 모델을 적는 데 드는 비트와 그 모델로 데이터를 적는 데 드는 비트의 합이 가장 작은 모델을 고르는 원리다. 이 목적함수를 정확히 최소화하면 순차 예측의 누적 기대 제곱 오차가 유한하다는 것이 고전 결과인데, 실제 학습은 대개 근사 최적화에 머문다. 이 논문은 최적값에서 어떤 방식으로 벗어나도 그 보장이 남는지를 정리로 가른다. 고정된 $C$비트의 덧셈 오차는 모델 복잡도 계수 $\lambda \ge 1$에서 견딜 수 있고, $\lambda < 1$이거나 오차를 최적값의 $(1+\varepsilon)$배로 허용하면 보편 모델 클래스에서 보장이 사라진다.

## 최적값에서 C비트 벗어난 모델과 (1+ε)배 벗어난 모델

유한 알파벳 $\mathcal{X}$ 위의 무한 수열을 생성하는 확률측도들의 가산 집합 $\mathcal{M}$이 있고, 데이터를 만드는 참 환경 $\mu$가 $\mathcal{M}$ 안에 있다고 가정한다. 이를 실현 가능(realizable) 설정이라 한다. 각 모델 $\nu$에는 $\sum_{\nu} w_\nu \le 1$을 만족하는 양의 가중치 $w_\nu$가 붙는다. 시점 $t$에서 접두열 $x_{<t} = x_1 \cdots x_{t-1}$을 관측했을 때 모델의 점수는 다음과 같다.

$$
L_{\lambda, w}(\nu; x_{<t}) = \lambda \log_2 \frac{1}{w_\nu} + \log_2 \frac{1}{\nu(x_{<t})} \tag{1}
$$

첫 항은 모델을 적는 비트이고 둘째 항은 그 모델로 접두열을 부호화하는 비트다. $\lambda = 1$이 표준 MDL이며, $\lambda$가 클수록 복잡한 모델이 더 큰 벌점을 받는다. 대표적인 모델 클래스는 추정 가능한(estimable) 측도 전체인 보편 클래스 $\mathcal{M}_U$다. 이때 가중치는 $w_\nu = 2^{-K(\nu)}$이고, $K(\nu)$는 $\nu$의 접두열 확률을 임의의 정밀도로 계산하는 가장 짧은 자기 구분(self-delimiting) 프로그램의 길이, 즉 접두 콜모고로프 복잡도(prefix Kolmogorov complexity)다.

근사 최적화는 두 방식으로 정의된다. 덧셈 근사는 매 시점 최적 점수와의 차이가 $C \ge 0$비트 이내인 모델을, 곱셈 근사는 점수가 최적값의 $(1+\varepsilon)$배 이내인 모델을 고른다.

$$
L_{\lambda, w}(\tilde{\rho}_t^{+}; x_{<t}) \le \inf_{\nu \in \mathcal{M}} L_{\lambda, w}(\nu; x_{<t}) + C \tag{2}
$$

$$
L_{\lambda, w}(\tilde{\rho}_t^{\times}; x_{<t}) \le (1+\varepsilon) \inf_{\nu \in \mathcal{M}} L_{\lambda, w}(\nu; x_{<t}) \tag{3}
$$

예측기는 고른 모델의 조건부 분포로 다음 기호를 예측한다. 성능은 한 시점의 기대 제곱 오차 $e_t$와 그 누적합 $S_\infty$로 잰다.

$$
e_t(\mu, \rho) = \mathbb{E}_{X_{<t} \sim \mu}\left[ \sum_{a \in \mathcal{X}} \big( \mu(a \mid X_{<t}) - \rho_t(a \mid X_{<t}) \big)^2 \right] \tag{4}
$$

$$
S_\infty(\mu, \rho) = \sum_{t=1}^{\infty} e_t(\mu, \rho) \tag{5}
$$

$e_t \ge 0$이므로 $S_\infty$가 유한하면 $e_t \to 0$이다. 아래 표는 논문의 요약 표에 정리 A.1과 각 결과의 적용 범위를 더한 것이다.

| 선택 방식 | $\lambda$ | 누적 오차 | 적용 범위 |
|---|---|---|---|
| 정확한 최소화 (Poland and Hutter, 2005) | $\lambda = 1$ | 유한 | 참 환경을 포함하는 가산 클래스 |
| 정확한 최소화 (Milovanov, 2024) | $\lambda > 2$ | 유한 | 보편 예측기, Martin-Löf 랜덤 수열마다 |
| 덧셈 근사 (정리 3.1) | $\lambda \ge 1$ | 유한 | 참 환경을 포함하는 모든 가산 클래스, 식 (2)를 만족하는 모든 예측기 |
| 덧셈 근사 (정리 3.2) | $0 < \lambda < 1$ | $+\infty$ | $\mathcal{M}_U$, 여유 $C_\lambda$를 만족하는 어떤 예측기 |
| 덧셈 근사 (정리 A.1) | $0 < \lambda < 1$ | $+\infty$ | $\mathcal{M}_U$, 모든 $C \ge 0$과 식 (2)를 만족하는 모든 예측기 |
| 곱셈 근사 (정리 4.1) | $\lambda > 0$ | $+\infty$ | $\mathcal{M}_U$, 식 (3)을 만족하는 어떤 예측기 |

정리 A.1은 조건을 만족하는 모든 예측기가 실패한다는 결과이고, 정리 3.2와 4.1은 실패하는 예측기가 존재한다는 결과다. 정확한 최소화도 식 (3)을 만족하며 $\lambda \ge 1$에서는 누적 오차가 유한하므로, 곱셈 근사 예측기가 전부 실패하는 것은 아니다. 식 (3)이라는 기준만으로는 실패하는 예측기를 걸러낼 수 없다는 것이 정리 4.1의 내용이다. 정리 3.1에 $C=0$을 넣으면 정확한 최소화에서 미해결로 남아 있던 $\lambda \in (1, 2]$ 구간도 유한으로 채워진다.

선행 연구 가운데 Hutter(2009)는 이산 MDL이 고른 모델의 예측이 전변동(total variation) 의미에서 참 환경에 수렴함을 보였는데, 이 역시 정확한 최소화가 전제다. Adriaans and Vitányi(2009)는 근사 2부 부호(two-part code)가 점점 짧아져도 모델의 적합도가 단조롭게 좋아지지 않을 수 있음을 보였다. 저자들은 자신들의 결과를 이 경고의 순차 예측판으로 볼 수 있다고 설명한다.

## 선택된 모델이 넘어야 하는 우도비 문턱

정리 3.1의 내용은 다음과 같다. $\lambda \ge 1$, $C \ge 0$이면 식 (2)를 만족하는 모든 예측기에 대해

$$
S_\infty(\mu, \tilde{\rho}^{+}) \le 16 K_{\mathrm{PH}}\, \lambda\, 2^{C/\lambda}\, w_\mu^{-1}
$$

이다. $K_{\mathrm{PH}}$는 Poland and Hutter(2005)의 정확한 정적 MDL 제곱 손실 상한에 나오는 상수로, 21로 잡을 수 있다.

증명은 "모델 $\nu$가 선택되었다"는 사건을 우도비 조건으로 바꾸는 데서 시작한다. 식 (2)의 $\inf$는 $\mu$의 점수보다 클 수 없으므로, $\nu$가 선택된 시점에는 $w_\nu^\lambda \nu(X_{<t}) \ge 2^{-C} w_\mu^\lambda \mu(X_{<t})$가 성립한다. 정리하면

$$
\Lambda_t^\nu := \frac{\nu(X_{<t})}{\mu(X_{<t})} \ge c_\nu, \qquad c_\nu := 2^{-C}\left(\frac{w_\mu}{w_\nu}\right)^{\lambda}
$$

이다. 가중치가 작은 모델일수록 문턱 $c_\nu$가 높고, 여유 $C$는 모든 모델의 문턱을 $2^{-C}$배로 낮춘다. 선택 사건을 이 필요조건으로 대체하면 누적 오차가 모델별 항의 합으로 묶인다.

$$
S_\infty(\mu, \tilde{\rho}^{+}) \le \sum_{\nu \in \mathcal{M}} J_\nu, \qquad
J_\nu = \mathbb{E}_\mu \sum_{t \ge 1} \mathbf{1}\{\Lambda_t^\nu \ge c_\nu\} \sum_{a \in \mathcal{X}} \big(\mu(a \mid X_{<t}) - \nu(a \mid X_{<t})\big)^2 \tag{10}
$$

이 부등식은 실제로 어느 모델이 선택되었는지에 관한 정보를 버린다. 문턱을 넘은 모델의 오차를 모두 더하므로 값은 느슨해지지만, 근사 최적화가 어떤 규칙으로 모델을 골랐는지와 무관한 상한이 된다.

### 우도비 거듭제곱의 망원합과 문턱 도달 시각

$J_\nu$의 첫 번째 상한(보조정리 A.2)은 $\alpha \in (0,1)$에 대해 $R_t = (\Lambda_t^\nu)^\alpha$를 추적한다. 두 예측 분포의 어긋남을

$$
d_t = 1 - \sum_{a \in \mathcal{X}} \mu(a \mid X_{<t})^{1-\alpha}\, \nu(a \mid X_{<t})^{\alpha}
$$

로 두면, 보조정리 A.1에 의해 제곱 오차는 $\frac{2}{\alpha(1-\alpha)} d_t$ 이하다. 한편 $\mu$ 아래에서 조건부 기댓값을 계산하면 $\mathbb{E}[R_{t+1} \mid X_{<t}] = R_t(1 - d_t)$가 된다. $R_1 = 1$에서 출발한 $R_t$의 기댓값이 시점마다 $R_t d_t$의 기댓값만큼 줄어들므로 합이 망원급수로 접히고, $R_{T+1} \ge 0$이라 1을 넘지 못한다.

$$
\mathbb{E}_\mu \sum_{t=1}^{T} R_t d_t = 1 - \mathbb{E}_\mu[R_{T+1}] \le 1
$$

문턱을 넘은 시점에는 $\mathbf{1}\{\Lambda_t^\nu \ge c_\nu\} \le c_\nu^{-\alpha} R_t$이므로 $J_\nu \le \frac{2}{\alpha(1-\alpha)} c_\nu^{-\alpha}$를 얻는다.

두 번째 상한(보조정리 A.3)은 우도비가 처음 $c_\nu$ 이상이 되는 시각 $\tau$에서 문제를 다시 시작한다. 그 이후 "우도비가 $c_\nu$ 이상이면 $\nu$를 쓴다"는 규칙은 $\mu$와 $\nu$ 두 모델에 가중치 $1$과 $\Lambda_\tau / c_\nu$를 준 정확한 정적 MDL과 같다. 따라서 고전 상한 $K_{\mathrm{PH}}(1 + \Lambda_\tau / c_\nu)$를 쓸 수 있다. 우도비는 비음 초마팅게일이므로 문턱에 닿을 확률은 $1/c_\nu$ 이하이고 $\mathbb{E}[\Lambda_\tau \mathbf{1}\{\tau < \infty\}] \le 1$이다. 두 기여를 더하면 $J_\nu \le 2K_{\mathrm{PH}} c_\nu^{-1}$이 된다.

### 지수를 1/λ에 맞추는 이유

두 상한은 $c_\nu^{-1/\lambda}$라는 공통 형태로 합쳐진다. 정의를 대입하면

$$
c_\nu^{-1/\lambda} = 2^{C/\lambda}\, \frac{w_\nu}{w_\mu}
$$

이므로 가중치가 정확히 1제곱으로 나타나고, $\sum_\nu w_\nu \le 1$로 무한 합이 닫힌다. $c_\nu \le 1$이면 첫 번째 상한에 $\alpha = 1/(2\lambda)$를 넣어 $J_\nu \le 8\lambda\, c_\nu^{-1/\lambda}$를 얻는다. $c_\nu > 1$이면 두 번째 상한에서 $J_\nu \le 2K_{\mathrm{PH}}\, c_\nu^{-1} \le 2K_{\mathrm{PH}}\, c_\nu^{-1/\lambda}$를 얻는데, 마지막 부등식에 $\lambda \ge 1$이 필요하다. 두 경우의 계수가 모두 $16K_{\mathrm{PH}}\lambda$ 이하이므로 정리가 따라온다.

두 보조정리를 함께 쓰는 효과는 첫 번째 상한만으로 같은 지수를 만들어 보면 드러난다. $\alpha = 1/\lambda$로 두면 계수 $\frac{2}{\alpha(1-\alpha)}$는 $\frac{2\lambda^2}{\lambda - 1}$이 되어 $\lambda \to 1$에서 발산하고, $\lambda = 1$에서는 $\alpha < 1$ 조건을 어긴다. $c_\nu > 1$인 모델을 보조정리 A.3에 맡기면 첫 번째 상한은 $c_\nu \le 1$에서 $\alpha = 1/(2\lambda)$로 충분하므로, 표준 MDL인 $\lambda = 1$까지 이 발산 없이 다룰 수 있다.

$2^{C/\lambda}$는 점수의 단위로 해석할 수 있다. 식 (1)에서 모델 복잡도 1비트의 가격이 $\lambda$이므로, 점수 여유 $C$는 모델 복잡도 $C/\lambda$비트만큼의 여유에 해당한다. $\lambda$를 키우면 이 지수는 줄지만 앞의 계수 $\lambda$가 커진다. 상한의 $\lambda 2^{C/\lambda}$를 $\lambda$로 미분하면 $C \ln 2 \ge 1$일 때 $\lambda = C \ln 2$에서 최소이고, 그 값은 $e\,C \ln 2$로 $C$에 선형이다. 이는 상한을 가장 작게 만드는 $\lambda$이며, 실제 오차를 최소화하는 값이라는 보장은 아니다.

## 거짓 모델 m개를 k번씩 돌려 쓰는 하한

명제 3.1은 이 상한의 모양이 최악의 경우 거의 최선임을 보인다. 임의의 $\lambda \ge 1$, $C \ge 0$과 $(0,1)$ 안의 $w_\mu$에 대해, 다음을 만족하는 유한 모델 클래스와 덧셈 근사 예측기가 존재한다.

$$
S_\infty(\mu, \tilde{\rho}^{+}) \ge \frac{\lambda}{8}\left( 2^{C/\lambda}(w_\mu^{-1} - 1) - 1 \right)_+
$$

참 환경 $\mu$는 항상 0만 내는 결정론적 측도다. 거짓 모델 $\nu_1, \dots, \nu_m$은 각각 $k$개의 지정된 시점에서만 공정한 동전을 예측하고 나머지에서는 0을 예측한다. 예측기는 지정된 시점마다 해당 거짓 모델을 고르고, 그때마다 제곱 오차 $1/2$을 낸다. 총 $km$번이므로 누적 오차는 $km/2$ 이상이다.

$m$과 $k$를 제한하는 조건은 두 가지다. 거짓 모델의 가중치를 $r w_\mu$라 하면 가중치 합 조건에서 $mr \le w_\mu^{-1} - 1$이 나온다. 거짓 모델은 동전을 예측할 때마다 데이터 비트를 1비트씩 더 쓰므로, $k$번째 선택까지 여유 $C$ 안에 남으려면 $r^\lambda 2^{-(k-1)} \ge 2^{-C}$여야 한다. 이를 만족하는 가장 작은 $r$은 $2^{(k-1-C)/\lambda}$이고, $r$이 작을수록 거짓 모델을 많이 넣을 수 있다.

하한의 계수 $\lambda$는 거짓 모델 하나를 재사용하는 횟수 $k$에서 나온다. $A = 2^{C/\lambda}(w_\mu^{-1} - 1)$로 두면, $A > 2$인 경우 증명은 $k = \lceil \lambda \rceil$로 잡아 각 모델이 $\lambda$번 이상 오차를 내게 한다. 이때 필요한 $r$은 $k = 1$일 때의 $2^{(k-1)/\lambda}$배인데, $k - 1 \le \lambda$이므로 이 배수는 2를 넘지 않는다. 그래서 $m$은 $\lfloor A/2 \rfloor$ 이상, 곧 $A/4$ 이상으로 유지되고 누적 오차 $km/2$는 $\lambda A / 8$ 이상이 된다. $1 < A \le 2$에서는 $k = \lceil \lambda \log_2 A \rceil$로 잡아 같은 하한을 얻으며, $A \le 1$이면 하한이 0이라 따로 보일 것이 없다.

"거의 일치"는 함수 형태에 대한 말이다. 상한의 상수는 $K_{\mathrm{PH}} = 21$일 때 $16 \times 21 = 336$이고 하한의 상수는 $1/8$이어서, 상수 자체의 간격은 크다.

## λ가 1보다 작을 때 관측열을 외우는 결정론적 모델

보편 클래스에서 $\lambda < 1$이 되면 데이터 비트를 모델 비트로 옮기는 쪽이 이득이 된다. 이를 정량화하는 도구가 보조정리 A.4다. 추정 가능한 측도 $\nu$와 $\nu(x) > 0$인 유한열 $x$에 대해 $B = -\log_2 \nu(x)$라 하면, $x$를 확률 1로 내는 결정론적 측도 $\delta_\omega$가 존재하고

$$
K(\delta_\omega) \le K(\nu) + B + c_{\mathrm{det}} \log_2(B + 2) + c_{\mathrm{det}}
$$

이다. 증명은 $[0,1)$ 구간을 $\nu$의 조건부 확률대로 계속 쪼갠다. $x$에 대응하는 구간의 길이가 $\nu(x) = 2^{-B}$이므로, 그 안에 들어가는 작은 이진 구간 하나를 약 $B$비트로 지정할 수 있다. $\nu$의 프로그램과 이 비트열이 있으면 $x$로 시작하는 무한열 $\omega$를 순서대로 복원할 수 있다. 로그 항은 비트열의 길이까지 자기 구분 방식으로 적는 비용이다.

정확한 최소해 $\nu^\star$에 이 구성을 적용해 얻은 결정론적 모델을 $\nu_x$라 하자. $\nu_x$는 데이터 비트가 0이므로 점수 차이는 다음과 같다.

$$
L_{\lambda, w^U}(\nu_x; x) - \mathrm{OPT}_{\lambda, w^U}(x) \le \lambda c_{\mathrm{det}} \log_2(B + 2) + \lambda c_{\mathrm{det}} - (1 - \lambda)B
$$

여기서 $\mathrm{OPT}_{\lambda, w^U}(x)$는 보편 클래스에서의 최적 점수이고 $B$는 $\nu^\star$가 $x$에 쓰는 데이터 비트다. 데이터 비트 $B$를 없애고 모델 쪽 점수로 $\lambda B$를 냈으니 로그 비용을 빼기 전의 이득이 $(1-\lambda)B$다. $\lambda < 1$이면 이 선형 이득이 로그 비용을 이기므로 우변은 $x$와 무관한 상수 $C_\lambda = c_1 \log_2 \frac{1}{1-\lambda} + c_2$로 눌린다. $\lambda = 1$에서는 선형 항이 사라지고 로그 비용이 $B$와 함께 커져, 이 구성으로는 고정된 여유 안에 머문다고 말할 수 없다. 정리 3.1이 보장하는 경계와 맞물리는 지점이다.

정리 3.2는 참 환경을 공정한 동전 $\mathrm{Bern}(1/2)^\infty$로 놓는다. 예측기가 매 시점 $\nu_x$를 고르면 식 (2)를 여유 $C_\lambda$로 만족하면서도 다음 비트를 0 또는 1로 단정한다. 제곱 오차는 $(1/2 - 1)^2 + (1/2 - 0)^2 = 1/2$로 매 시점 같고, 누적 오차는 발산한다.

### 정확한 MDL도 피하지 못한다

정리 A.1은 실패의 범위를 특정한 예측기에서 허용 조건을 만족하는 예측기 전체로 넓힌다. 같은 공정한 동전 환경에서 모든 $\lambda \in (0,1)$과 유한한 $C \ge 0$에 대해, 식 (2)를 만족하는 **모든** 예측기가

$$
\sum_{t=1}^{T} e_t(\mu, \tilde{\rho}^{+}) \ge c \left\lfloor \frac{T}{N} \right\rfloor
$$

을 따른다. $N$과 $c > 0$은 $\lambda$, $C$, 기준 기계와 부호화 규약에만 의존하는 상수다. $C = 0$인 정확한 MDL도 포함되므로, $\lambda < 1$에서의 발산은 최적화가 부정확해서 생기는 현상이 아니다.

증명은 네 단계로 이어진다.

1. 허용된 모델 $\nu$를 자신의 결정론적 정제본 $\delta_\omega$와 비교하면 $(1-\lambda)B \le \lambda c_{\mathrm{det}} \log_2(B+2) + \lambda c_{\mathrm{det}} + C$가 나온다. 따라서 $B$가 유계이고, 허용된 모델은 관측열이 아무리 길어도 그 전체에 일정한 상수 $\beta > 0$ 이상의 확률을 준다. 허용된 모델이 결정론적이어야 한다는 뜻은 아니어서, 남은 단계는 두 비트에 고르게 확률을 주는 모델이 언제 허용되는지를 따진다.
2. 허용된 모델이 $x$에서 두 비트에 모두 $1/4$ 이상의 확률을 준다면, $x$는 $\nu$가 양쪽에 상당한 확률을 주는 소수의 분기점 가운데 하나다. 이런 분기점의 수가 상수로 제한되므로 $x$를 $\nu$의 프로그램과 상수 비트로 적을 수 있다.
3. 1로 끝나는 문자열 $y$ 뒤에 0을 $k$개 붙인 $y0^k$를 본다. $y0^\infty$를 내는 모델이 후보이므로 허용된 모델의 복잡도는 $y$의 복잡도에 상수를 더한 값 이하다. 2단계와 합치면, $y0^k$에서 두 비트에 고르게 확률을 주는 허용 모델이 있는 $k$는 $y$와 그 복잡도가 주어졌을 때 상수 비트로 적을 수 있어야 한다. 그런 $k$는 상수 개뿐이다.
4. 그러므로 0이 일정 개수 이어지는 동안 허용된 모델 전부가 한쪽으로 치우친 예측을 하는 위치가 반드시 있고, 그곳의 제곱 오차는 $1/8$ 이상이다. 공정한 동전은 길이 $N$인 블록마다 이런 패턴을 고정된 양의 확률로 만든다.

정리 3.2와 달리 매 시점의 오차가 아니라 블록당 오차의 하한이다. 누적 오차가 적어도 $T$에 선형으로 자란다는 결론에는 이것으로 충분하다.

## 공정한 동전 앞에서 선형으로 커지는 곱셈 여유

식 (3)을 덧셈 형태로 옮기면 여유가 $\varepsilon \cdot \mathrm{OPT}_\lambda(x_{<t})$다. 확률적 환경에서는 최적 점수가 길이에 비례해 커질 수 있고, 그러면 이 여유도 함께 커진다. 보조정리 4.1이 최적 점수의 하한을 준다. $\lambda \ge 1$이고 $X_{1:\infty} \sim \mu$이면 확률 $1 - 2^{-c}$ 이상으로

$$
\mathrm{OPT}_{\lambda, w^U}(X_{1:n}) \ge \log_2 \frac{1}{\mu(X_{1:n})} - c
$$

이다. 혼합 $\xi_\lambda(x) = \sum_\nu 2^{-\lambda K(\nu)} \nu(x)$는 $\lambda \ge 1$일 때 길이 $n$인 문자열 전체에서 합이 1 이하이고, $-\log_2 \xi_\lambda(x) \le \mathrm{OPT}_{\lambda, w^U}(x)$다. 비율 $\xi_\lambda / \mu$의 기댓값이 1 이하이므로 마르코프 부등식으로 결론이 나온다. 공정한 동전에서는 $\log_2 \frac{1}{\mu(X_{1:n})} = n$이다. 따라서 $\lambda \ge 1$이면 $\mathrm{OPT}_\lambda/n$이 1로 확률수렴하고, 곱셈 여유는 약 $\varepsilon n$비트가 된다.

정리 4.1의 반례는 $\lambda$에 따라 다른 모델을 쓴다.

- **$0 < \lambda < 1$**: 앞의 암기 모델 $\nu_x$를 그대로 쓴다. $\mathrm{OPT}_\lambda \ge \lambda\, \mathrm{OPT}_1$이 확률적으로 발산하므로, 상수 $C_\lambda$가 $\varepsilon \cdot \mathrm{OPT}_\lambda$ 안에 들어올 확률이 1로 간다. $\nu_x$가 선택된 시점의 오차는 $1/2$이다.
- **$\lambda \ge 1$**: 1/2에 가까운 유리수 $\theta \ne 1/2$의 베르누이 측도 $\nu_\theta$를 쓴다. 공정한 동전 데이터에서 $\nu_\theta$의 비트당 부호 길이는 $h_\theta = -\frac{1}{2}\log_2 \theta - \frac{1}{2}\log_2(1-\theta)$로 확률수렴한다. $h_\theta < 1 + \varepsilon$이 되도록 $\theta$를 잡으면 $\nu_\theta$가 허용될 확률이 1로 간다. $\nu_\theta$가 선택된 시점의 오차는 $2(\theta - 1/2)^2$이다.

후보가 식 (3)을 어기는 히스토리에서는 정확한 최소해를 고르도록 정의하므로, 예측기는 모든 시점에서 유효한 곱셈 근사다. $\lambda$를 아무리 키워도 막을 수 없는 이유는 $\nu_\theta$가 고정된 모델이기 때문이다. 벌점 $\lambda K(\nu_\theta)$는 상수라서 $n$으로 나누면 0으로 사라진다.

$\lambda \ge 1$ 반례의 오차 크기는 $\varepsilon$에서 직접 계산할 수 있다. $h_\theta < 1 + \varepsilon$을 $\theta$에 대해 풀면 $(\theta - 1/2)^2 < \frac{1}{4}(1 - 2^{-2\varepsilon})$이므로, 시점당 오차는 $\frac{1}{2}(1 - 2^{-2\varepsilon})$보다 작고 $\varepsilon$이 작을 때 이 한계는 약 $\varepsilon \ln 2$다. 누적합은 발산하지만 이 구성이 만드는 시점당 오차의 한계는 작은 $\varepsilon$에서 $\varepsilon$에 비례해 줄어든다. 특정 반례에서 나온 값이므로 곱셈 근사 전체의 오차 상한으로 읽으면 안 된다.

반대로 $\mu$가 결정론적이면 사정이 다르다. 관측되는 접두열에서 $\mu(x_{<t}) = 1$이므로 $\mathrm{OPT}_\lambda \le \lambda \log_2 \frac{1}{w_\mu}$이고, 곱셈 여유는 상수 $\varepsilon \lambda \log_2 \frac{1}{w_\mu}$를 넘지 않는다. 정리 3.1의 증명은 $\mu$가 양의 확률을 주는 히스토리만 사용하므로 이 값을 $C$에 넣을 수 있고, $\lambda \ge 1$에서 상한 $16K_{\mathrm{PH}} \lambda\, w_\mu^{-(1+\varepsilon)}$을 얻는다. 논문이 따로 제시한 정리는 아니지만, $\lambda \ge 1$에서 곱셈 근사가 실패하려면 참 환경이 확률적이어야 함을 보여 준다.

## 토큰당 평균 손실로는 C를 고정할 수 없다

다음은 식 (2)와 (3)의 허용 조건을 유한 모델 클래스에 옮긴 해설용 예시다. 두 조건의 차이는 `limit`을 정하는 한 줄뿐이다.

```python
import math

def admissible(weights, log2_probs, lam, C=0.0, eps=None):
    """허용 오차 안에 드는 모델의 인덱스.

    log2_probs[i]는 접두열 전체의 로그확률 log2 nu_i(x_{<t})이다.
    토큰 수로 나눈 평균이 아니다.
    """
    scores = [-lam * math.log2(w) - lp for w, lp in zip(weights, log2_probs)]
    opt = min(scores)
    limit = opt + C if eps is None else (1 + eps) * opt
    return [i for i, s in enumerate(scores) if s <= limit]
```

구현에서 어긋나기 쉬운 부분은 단위다. 정리 3.1의 $C$는 접두열 전체의 부호 길이와 모델 비트를 합한 총 점수에 대한 여유이며, 모든 시점에서 같은 상수여야 한다. 손실을 토큰당 평균으로 관리하면서 평균 격차 $\delta$를 허용하면 길이 $n$에서의 총 여유는 $\delta n$비트로 커진다.

논문이 이 설정을 직접 다루지는 않지만, 정리 4.1의 $\lambda \ge 1$ 반례를 그대로 적용할 수 있다. 공정한 동전 데이터에서 $\nu_\theta$와 최적 점수의 격차를 $n$으로 나누면 $h_\theta - 1$로 수렴한다. $h_\theta - 1 < \delta$인 $\theta \ne 1/2$를 잡으면 $\nu_\theta$가 허용 범위에 들 확률이 1로 가고, 이 모델을 고르는 예측기의 시점당 오차는 0으로 가지 않는다. 따라서 평균 손실이 최적에 가깝다는 사실만으로는 정리 3.1의 결론을 가져올 수 없다. 정리를 적용하려면 데이터가 길어질수록 평균 격차가 $C/n$ 수준으로 줄어야 한다.

자연로그 손실을 쓴다면 $C$도 비트로 환산해야 $2^{C/\lambda}$ 형태를 그대로 적용할 수 있다.

## 실현 가능성 가정과 계산할 수 없는 K(ν)

정리 3.1은 참 환경이 모델 클래스 안에 있다고 가정한다. 따름정리 3.2는 이를 일부 완화한다. $\mu \notin \mathcal{M}$이어도 기준 가중치 $w_\mu \in (0, 1]$을 부여했을 때 모든 히스토리 $x$에서 $\mathrm{OPT}_{\lambda, w}(x) \le L_{\lambda, w}(\mu; x) + C_{\mathrm{rep}}$이면, $\lambda \ge 1$에서 최적화 여유 $C_{\mathrm{opt}}$인 예측기의 누적 오차는

$$
O\left( \lambda\, 2^{(C_{\mathrm{opt}} + C_{\mathrm{rep}})/\lambda}\, w_\mu^{-1} \right)
$$

이다. 표현 오차와 최적화 오차가 같은 지수 안에서 더해진다. 이때 $C_{\mathrm{rep}}$는 길이와 무관한 단일 상수여야 하므로, 클래스의 최선 모델이 $\mu$보다 토큰마다 일정 비트씩 손해를 본다면 조건이 깨진다. 저자들도 불가지론적(agnostic) 설정과 상호작용이 있는 설정으로의 확장을 남은 과제로 둔다.

부정적 결과의 범위도 좁게 읽어야 한다. 정리 3.2, A.1, 4.1은 보편 클래스 $\mathcal{M}_U$와 가중치 $2^{-K(\nu)}$에 대한 것이다. 제한된 모델 클래스에서 $\lambda < 1$이 언제나 실패한다는 주장은 아니다. 암기 모델이 클래스 안에 있고 그 비용이 $K(\nu) + B$ 수준이라는 점이 논증의 핵심이기 때문이다.

유한한 상한이 작은 상한을 뜻하지도 않는다. 보편 클래스에서 $w_\mu^{-1} = 2^{K(\mu)}$이므로 상한은 참 환경의 복잡도에 지수적으로 커진다.

계산 문제는 그대로 남는다. $K(\nu)$는 계산할 수 없고, 매 시점의 최적화 오차를 허용한다고 해서 이 장벽이 사라지지는 않는다. 저자들은 필요한 근사를 달성하는 알고리즘을 제시하지 않는다고 밝힌다. 보완적인 방향으로는 계산 시간을 제한한 콜모고로프 복잡도를 들고, 이 방향에서 솔로모노프 귀납의 효율적으로 계산 가능한 형태를 다룬 Hirahara and Nanashima(2026)를 소개한다. 계산이 제한된 모델 클래스와 근사 최적화를 결합하는 일은 다음 단계로 제안한다.

대규모 언어 모델과의 연결은 결론에서 질문으로만 제기된다. 스케일링 법칙이나 Transformer의 성공을 이 이론으로 설명하려면, 실제 학습 목적함수가 어떤 근사에 해당하는지를 형식화하고 현대 아키텍처가 유도하는 모델 복잡도 정규화를 더 잘 이해해야 한다.
