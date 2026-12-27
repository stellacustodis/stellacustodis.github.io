---
title: "Uniform-in-Time Weak Propagation-of-Chaos in Shallow Neural Networks"
seo_title: "혼돈의 전파 논문 리뷰: 유한 폭 신경망의 평균장 수렴"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/uniform-in-time-weak-propagation-of-chaos-in-sha/
categories:
  - AI
  - Paper Review
tags: [paper-review, mean-field, propagation-of-chaos, wasserstein-gradient-flow, shallow-neural-network]
description: "평균장 손실이 충분히 빨리 줄면 유한 폭 2층 신경망의 출력이 무한 폭 극한을 모든 학습 시간에 걸쳐 따라간다는 정리와, 그 증명에서 손실 감쇠 속도가 폭의 수렴률을 정하는 과정을 정리한다."
related: [scaling-laws-for-neural-language-models]
paper:
  authors: "Margalit Glasgow, Joan Bruna"
  venue: "NeurIPS 2026"
  presentation: "Oral"
  institutions: ["MIT", "New York University"]
  arxiv: "https://arxiv.org/abs/2605.22010"
---

은닉층이 하나인 신경망의 폭을 무한대로 보내면 학습은 뉴런 분포의 평균장(mean-field) 흐름이 되고, 이 극한에서는 수렴을 분석하기가 쉬워진다. 문제는 폭이 $m$인 실제 네트워크가 그 극한을 얼마나 오래 따라가는가이다. 표준적인 그뢴발(Grönwall) 추정은 오차 상한이 학습 시간에 지수적으로 커져 짧은 시간 구간에서만 의미가 있다.

이 논문은 평균장 손실 $\mathcal L_t$가 충분히 빨리 줄어 $\int_0^\infty\sqrt{\mathcal L_t}\,dt$가 유한하면, 활성화 함수와 데이터에 대한 정칙성 가정 아래 두 네트워크의 출력 차이를 높은 확률로 모든 시간에 대해 한꺼번에 묶을 수 있음을 증명한다. 학습에 노이즈를 넣지 않고, 최적점 근처의 강볼록성도 가정하지 않는다.

폭에 대한 구체적인 비율은 표본 추출과 시간 이산화의 오차가 없는 설정, 즉 두 네트워크가 같은 데이터 분포의 손실을 연속 시간 경사 흐름으로 줄이는 경우에 주어진다. 손실이 본격적으로 줄기 전의 번인(burn-in) 시간 $B$가 $1\le B<d$이고, 그 뒤 손실이 $t^{-c}$($c>2$) 이상의 속도로 감쇠하며, 폭이 입력 차원 $d$에 비해 충분히 크다고 하자. 이때 제곱 출력 오차의 상한은 로그 인수를 빼고 $m^{-\min(1,c/6)}$ 비율로 감소한다. 번인이 길수록 이 상한에 붙는 상수는 지수적으로 커진다. 학습 표본 수와 스텝 크기가 유한할 때의 상한에는 그에 따른 오차 항이 추가된다.

## 초기화의 1/m 오차가 학습 시간과 함께 커지는 경로

대상 모델은 다음과 같다.

$$
f(x)=\frac1m\sum_{i=1}^m\sigma(w_i^\top x),\qquad w_i\in\mathcal S \tag{1.1}
$$

$\mathcal S$는 $\mathbb R^d$ 또는 단위구 $\mathbb S^{d-1}$이다. 뉴런의 순서는 출력에 영향을 주지 않으므로 네트워크를 뉴런 분포 $\rho$로 나타내 $f_\rho(x)=\mathbb E_{w\sim\rho}[\sigma(w^\top x)]$로 쓸 수 있다. 학습 목표는 초과 제곱 손실(excess squared loss)이다.

$$
\mathcal L(\rho)=\mathbb E(f_\rho(x)-y)^2-\mathbb E(f^\ast(x)-y)^2,\qquad f^\ast(x)=\mathbb E[y\mid x]
$$

뉴런 $m$개를 $\rho_0$에서 독립으로 뽑으면 초기 출력의 제곱 오차는 $1/m$ 규모다. 학습이 시작되면 뉴런들이 서로의 출력을 통해 상호작용하므로 독립성이 깨진다. 초기의 독립성이 시간이 지나도 근사적으로 유지되는지를 묻는 것이 혼돈의 전파(propagation of chaos, PoC)다. 약한(weak) PoC는 입자들의 결합분포 전체 대신 특정 관측량의 수렴만 요구하며, 여기서 관측량은 함수 오차 $\lVert f_{\hat\rho_t^m}-f_{\rho_t^{\rm MF}}\rVert^2$이다. 함수의 노름은 데이터 분포에 대한 $L^2$ 노름이다.

증명은 세 분포를 비교한다.

| 분포 | 시작점 | 움직이는 규칙 |
|---|---|---|
| $\rho_t^{\rm MF}$ | $\rho_0$ | 무한 폭, 모집단 손실의 연속 시간 흐름 |
| $\bar\rho_t^m$ | $\rho_0$에서 뽑은 $w_1,\dots,w_m$ | 평균장이 정한 속도 |
| $\hat\rho_t^m$ | 위와 같은 $w_1,\dots,w_m$ | 폭 $m$, 학습 표본 $n$개, 스텝 크기 $\eta$의 경사하강 |

$\bar\rho_t^m$은 매 시점 $\rho_t^{\rm MF}$에서 독립 추출한 표본과 분포가 같으므로 $\rho_t^{\rm MF}$와의 오차는 몬테카를로 규모다. 어려운 부분은 $\bar\rho_t^m$과 $\hat\rho_t^m$의 차이다. 속도장의 립시츠 상수 $L$만 쓰면 이 차이의 상한은 $\exp(Lt)\,O(\mathrm{poly}(d)/m)$이 된다.

논문은 긴 시간의 보장이 필요한 이유로 두 가지를 든다. 고차원 문제에서는 안장점을 벗어나는 번인이 길 수 있고, 최적점 근처가 평평하면 손실 $\epsilon$에 도달하는 데 $1/\epsilon$의 다항식만큼 시간이 걸릴 수 있다. 기존의 대표적 해법인 평균장 랑주뱅 동역학은 노이즈를 더해 로그 소볼레프 부등식(LSI)에서 수축성을 얻는다. 다만 LSI에 의존하면 지수적 의존성이 학습 시간 쪽으로 옮겨 가는 경우가 많다고 논문은 지적한다.

## 뉴런별 결합 오차를 증폭, 소산, 표본 오차로 나누기

뉴런 하나가 받는 속도는 다음과 같다.

$$
\nu(w,\rho)=P_w\nabla_wF(w)-P_w\nabla_w\mathbb E_{w'\sim\rho}K(w,w')
$$

$$
F(w)=\mathbb E[y\,\sigma(w^\top x)],\qquad K(w,w')=\mathbb E[\sigma(w^\top x)\sigma(w'^\top x)]
$$

$P_w$는 접공간으로의 사영이며 구면에서는 $I-ww^\top$, 유클리드 공간에서는 $I$다. $F(w)$는 뉴런 출력과 레이블의 곱의 기댓값이고, $\mathbb E_{w'\sim\rho}K(w,w')=\mathbb E[\sigma(w^\top x)f_\rho(x)]$는 뉴런 출력과 현재 네트워크 출력의 곱의 기댓값이다. $\rho$를 고정하고 두 항을 합치면 속도는 잔차에 대한 기울기로 정리된다.

$$
\nu(w,\rho)=P_w\nabla_w\,\mathbb E\big[(f^\ast(x)-f_\rho(x))\,\sigma(w^\top x)\big]
$$

같은 초기값 $w_i$에서 출발한 평균장 궤적을 $\xi_t(w_i)$, 유한 네트워크의 궤적을 $\hat\xi_t(w_i)$라 하면 결합 오차는 $\Delta_t(i)=\hat\xi_t(w_i)-\xi_t(w_i)\in\mathbb R^d$이고 $\Delta_0=0$이다. Lemma 2는 이 오차의 시간 변화를 네 항으로 분해한다.

$$
\frac{d}{dt}\Delta_t(i)=D_t(i)\Delta_t(i)-\mathbb E_{j\sim[m]}H_t(i,j)\Delta_t(j)-\beta_t(i)+\epsilon_t(i)
$$

- **국소 헤시안 $D_t(i)$**: 뉴런 자신의 위치가 바뀔 때 속도가 변하는 정도다. 비볼록 영역을 지나는 뉴런의 오차를 키울 수 있는 항이다.
- **상호작용 헤시안 $H_t(i,j)$**: $P\,\nabla_{w'}\nabla_wK\,P$ 꼴의 $d\times d$ 블록이며, 전체는 양의 준정부호(PSD) 연산자다. 앞에 음의 부호가 붙어 오차를 소산시킨다.
- **표본 오차 $\beta_t(i)$**: 평균장 분포 대신 뉴런 $m$개의 평균을 쓴 데서 생기며, 로그와 상수를 빼면 $\epsilon_m$ 규모다. $\beta_t(i)=P(\mathbb E_j\nabla K_t(i,j)-\mathbb E_{w\sim\rho_0}\nabla K_t(w_i,w))$를 속도의 정의에 대입하면 $\nu(\cdot,\bar\rho_t^m)-\nu(\cdot,\rho_t^{\rm MF})=-\beta_t$이므로 음의 부호로 들어간다.
- **나머지 $\epsilon_t(i)$**: 유한 데이터 오차 $\epsilon_n$, 이산 시간 오차 $\epsilon_\eta$, 그리고 $\epsilon_m\lVert\Delta_t\rVert$와 $\lVert\Delta_t\rVert^2$ 규모의 고차항이다.

세 이산화 오차의 크기는 다음과 같이 정의된다.

$$
\epsilon_m=\frac{C_{\rm reg}^6\sqrt d\,\log(dm)}{\sqrt m},\qquad
\epsilon_n=\frac{C_{\rm reg}^5\sqrt d\,\log(dn)}{\sqrt n},\qquad
\epsilon_\eta=2C_{\rm reg}^2(\eta+\eta^2)
$$

$C_{\rm reg}$는 활성화 함수, 데이터, 초기화의 정칙성을 한꺼번에 재는 상수다. $\epsilon_n$의 로그 인수는 이 정의에서 $\log(dn)$이지만, 정칙성 가정에서 학습 표본에 대한 균등 수렴을 끌어내는 부록 Lemma 19는 $\log^2(dn)$으로 적는다. 로그와 $C_{\rm reg}$를 뺀 $\sqrt{d/n}$ 비율은 같다.

저자들이 Denny Wu와 함께 쓴 선행 연구(Glasgow, Wu, Bruna, 2025)의 분해와 비교하면 구면 밖의 $\mathbb R^d$까지 다룬다는 점, 그리고 표본 오차를 $\beta_t$로 따로 떼어 냈다는 점이 다르다. $\beta_t$는 학습이 수렴하면서 상수 $\beta_\infty$에 가까워진다. 크기가 $\epsilon_m$ 이하라는 사실만 아는 외란은 시간에 비례해 누적된다고 볼 수밖에 없지만, 상수로 수렴하는 외란은 함수 공간에서 소산항과 균형을 이룬다. 뒤의 증명은 이 차이를 이용한다.

## 평균장 손실이 증폭을 누른 뒤에도 남는 t

증폭항은 손실로 제어된다. Lemma 3은 모든 $w$에 대해 다음을 보인다.

$$
\lVert D_t(w)\rVert\le C_{\rm reg}\sqrt{\mathcal L(\rho_t^{\rm MF})}
$$

$\mathcal S=\mathbb R^d$에서 잔차로 정리한 속도를 한 번 더 미분하면 이유가 드러난다.

$$
D_t(w)=-\mathbb E_x\big[(f_{\rho_t^{\rm MF}}(x)-f^\ast(x))\,\sigma''(\xi_t(w)^\top x)\,xx^\top\big]
$$

$D_t$는 잔차와의 내적이므로, 코시-슈바르츠 부등식을 쓰면 잔차의 $L^2$ 노름인 $\sqrt{\mathcal L_t}$가 앞으로 나온다. 구면에서는 사영을 미분한 항이 하나 더 생기지만 그 항도 $\sqrt{\mathcal L_t}$에 비례하는 상한을 갖는다. 잔차가 줄면 증폭항도 함께 줄어든다. 이 착안은 Chen, Rotskoff, Bruna, Vanden-Eijnden의 2020년 연구에서 먼저 쓰였다.

$H_t$가 PSD이므로 $D_t-H_t$의 최대 고윳값은 $C_{\rm reg}\sqrt{\mathcal L_t}$를 넘지 않는다. $S=\int_0^\infty\sqrt{\mathcal L_s}\,ds$가 유한할 때 그뢴발 부등식을 적용하면, 고차항과 $\epsilon_n,\epsilon_\eta$를 뺀 상태에서 다음을 얻는다.

$$
\lVert\Delta_t\rVert\le\exp(C_{\rm reg}S)\,t\,\epsilon_m\approx\frac{t}{\sqrt m}
$$

$\exp(Lt)$가 시간과 무관한 $\exp(C_{\rm reg}S)$로 바뀌었다. 그러나 크기 $\epsilon_m$의 외란이 계속 들어오므로 $t$에 비례하는 성장이 남고, 이 부등식만으로는 시간에 균일한 상한이 나오지 않는다.

## 파라미터 오차는 커져도 함수 오차는 묶이는 선형계

수렴 근처에서는 $D_t\approx0$이고 $H_t$와 외란이 거의 상수다. 논문은 이 상황을 선형계 $\dot X_t=-HX_t+e$, $X_0=0$으로 줄여 본다. $H$의 고윳값을 $\lambda_i$, 그 방향의 외란 성분을 $e_i$라 하면 해의 성분은 $\frac{e_i}{\lambda_i}(1-e^{-\lambda_it})$이다. 조건 $e^\top H^\dagger e\le\varepsilon^2$ 아래에서 두 양이 다르게 움직인다.

**파라미터 노름은 얼마든지 커질 수 있다.** 한 방향에만 $e_1=\sqrt{\lambda_1}\,\varepsilon$을 넣고 $\lambda_1=\varepsilon^2/(4M^2)$, $t=4M^2/\varepsilon^2$으로 잡으면 $\lVert X_t\rVert=2M(1-e^{-1})\ge M$이다. 고윳값이 작은 방향에서는 소산이 약해 오차가 오래 쌓인다.

**$H$로 잰 크기는 묶인다.** 같은 해를 대입하면 다음과 같다.

$$
X_t^\top HX_t=\sum_i\lambda_i\,\frac{e_i^2}{\lambda_i^2}(1-e^{-\lambda_it})^2\le\sum_i\frac{e_i^2}{\lambda_i}\le\varepsilon^2
$$

오차가 많이 쌓이는 방향은 $\lambda_i$가 작은 방향이고, 바로 그 방향이 $X^\top HX$에는 적게 기여한다.

실제 학습에서 $e^\top H^\dagger e$가 작다는 조건은 $\beta_t$의 구조에서 나온다. 뉴런 위치의 변화를 출력 함수의 1차 변화로 보내는 선형 연산자를 $V_t$라 하면 $H_t=V_t^\ast V_t$이고 $\beta_t=V_t^\ast g_t$다. $g_t=f_{\bar\rho_t^m}-f_{\rho_t^{\rm MF}}$는 몬테카를로 오차이므로 $\beta_t^\top H_t^\dagger\beta_t\le\lVert g_t\rVert^2\lesssim1/m$이 성립한다. 표본 오차는 $H_t$가 소산시키는 방향으로만 들어온다.

$\Delta_t^\top H_t\Delta_t=\lVert V_t\Delta_t\rVert^2$는 함수 오차의 1차 항이기도 하다. Lemma 4를 상수와 로그, 뉴런 노름에 붙는 인수를 생략해 쓰면 다음과 같다.

$$
\lVert f_{\hat\rho_t^m}-f_{\rho_t^{\rm MF}}\rVert^2\lesssim\Delta_t^\top H_t\Delta_t+\frac1m+\mathbb E_i\lVert\Delta_t(i)\rVert^4
$$

첫 항은 결합 오차의 선형 효과, 둘째 항은 $\bar\rho_t^m$의 표본 오차, 셋째 항은 테일러 전개의 나머지다. 논문은 $H_\infty$의 스펙트럼이 0으로 감쇠하면 바서슈타인 거리로 재는 강한 PoC는 시간에 균일하게 성립하지 않을 수 있다고 본다. 함수 오차만 재는 약한 PoC에서는 작은 고윳값 방향에 쌓인 파라미터 오차가 첫 항에 거의 나타나지 않으므로 같은 현상이 장애가 되지 않는다.

## 폭의 1/6제곱 시점에서 손실 단조성으로 넘기는 증명

선형계와 달리 실제로는 $H_t$와 $\beta_t$가 변하고 고차항도 있다. 논문은 $Y_t=V_t\Delta_t$에 극한값 $g_\infty$를 더한 양을 추적한다.

$$
\frac{d}{dt}(Y_t+g_\infty)=-V_tV_t^\ast(Y_t+g_\infty)+V_tV_t^\ast(g_\infty-g_t)+V_tD_t\Delta_t+V_t\epsilon_t+\dot V_t\Delta_t
$$

$g_\infty$를 더하면 상수 외란이 첫 번째 소산항 안으로 흡수된다. 남은 항들은 각각 제어할 근거가 있다.

- $g_t-g_\infty$: 뉴런의 남은 이동 거리가 $C_{\rm reg}\int_t^\infty\sqrt{\mathcal L_s}\,ds$ 이하이므로, 표본 오차의 변화량도 $\epsilon_m$에 이 꼬리 적분을 곱한 규모로 줄어든다.
- $V_tD_t\Delta_t$와 $\dot V_t\Delta_t$: 둘 다 $\sqrt{\mathcal L_t}\,\lVert\Delta_t\rVert$에 비례하는 상한을 갖는다.
- $V_t\epsilon_t$: $\lVert\Delta_t\rVert\,\lVert\Delta_t\rVert_\infty$ 꼴의 고차항을 포함한다.

첫 항목을 시간에 대해 적분하면 정리에 등장하는 $\tilde S(t)$가 나온다. 적분 순서를 바꾸면 그 모양을 확인할 수 있다.

$$
\int_0^t\int_s^\infty\sqrt{\mathcal L_u}\,du\,ds=\int_0^\infty\min(t,u)\sqrt{\mathcal L_u}\,du
$$

$$
\tilde S(t)=1+\min\Big(t,\int_0^\infty\min(t,s)\sqrt{\mathcal L_s}\,ds\Big)
$$

이제 $\lVert\Delta_t\rVert$, 뉴런별 최댓값 $\lVert\Delta_t\rVert_\infty$, 함수 공간의 $\lVert V_t\Delta_t\rVert$를 동시에 귀납으로 묶는다. 유한 폭만 고려해 $\epsilon_n=\epsilon_\eta=0$으로 두고, $C_{\rm reg}$와 $S$에 의존하는 상수를 생략하면 결과는 다음과 같다. 여기서 $\bar\epsilon_m=2C_{\rm reg}(1+S)\log(m)\,\epsilon_m$이다.

$$
\lVert\Delta_t\rVert\lesssim(t+1)\bar\epsilon_m,\qquad
\lVert V_t\Delta_t\rVert\lesssim\tilde S(t)\bar\epsilon_m,\qquad
\lVert\Delta_t\rVert_\infty\lesssim\tilde S(t)(t+1)\bar\epsilon_m
$$

세 양은 서로를 필요로 한다. 함수 오차의 고차항을 누르려면 $\lVert\Delta_t\rVert_\infty$가 필요하고, $\lVert\Delta_t\rVert_\infty$를 누를 때는 $V_t^\ast$가 유계라는 사실을 통해 함수 공간의 상한을 다시 쓴다.

이 귀납은 무한히 이어지지 않는다. 고차항의 누적량은 $t^3\tilde S(t)\bar\epsilon_m^2$ 규모이고, 이것이 목표 상한 $\tilde S(t)\bar\epsilon_m$보다 작으려면 $t\lesssim\bar\epsilon_m^{-1/3}$이어야 한다. $\bar\epsilon_m$이 $m^{-1/2}$ 규모이므로 추적이 보장되는 시간은 $t^\ast\approx m^{1/6}$이다.

그 뒤에는 다른 논리를 쓴다. 유한 네트워크의 손실은 거의 증가하지 않는다. 표본이 유한할 때도 $\eta\le0.1/C_{\rm reg}$이면 $t\ge s$에 대해 $\mathcal L(\hat\rho_t^m)\le\mathcal L(\hat\rho_s^m)+4\epsilon_n$이다. $\epsilon_n=0$인 경우 $t\ge t^\ast$에서 삼각부등식을 두 번 쓰면 다음이 나온다.

$$
\lVert f_{\hat\rho_t^m}-f_{\rho_t^{\rm MF}}\rVert
\le\sqrt{\mathcal L(\hat\rho_{t^\ast}^m)}+\sqrt{\mathcal L(\rho_{t^\ast}^{\rm MF})}
\le\lVert f_{\hat\rho_{t^\ast}^m}-f_{\rho_{t^\ast}^{\rm MF}}\rVert+2\sqrt{\mathcal L(\rho_{t^\ast}^{\rm MF})}
$$

$t^\ast$ 이후의 보장은 두 출력이 모두 $f^\ast$ 근처에 머문다는 데서 나온다. 두 네트워크의 뉴런 궤적이 계속 가깝다는 것까지 보장하지는 않는다.

## 손실 감쇠 지수 c가 정하는 폭의 수렴률

두 단계를 합친 것이 Theorem 2다. 여기서는 $S=1+\int_0^\infty\sqrt{\mathcal L_t}\,dt$로 정의하며, 확률 $1-\min(m,n)^{-\Theta(1)}$ 이상으로 모든 $t$에서 함수 오차가 $4\mathcal L_R$ 이하다.

$$
\mathcal L_R=\inf_{t\le t^\ast}\;2\mathcal L_t+O\Big(C_{\rm reg}^6S^2e^{2C_{\rm reg}S}\big(\bar\epsilon_m^2\tilde S(t)^2+(\epsilon_n+\epsilon_\eta)^{1/2}\big)\Big)
$$

$$
t^\ast=\frac{1}{64\,C_{\rm reg}^3S^{4/3}e^{5C_{\rm reg}S/3}}\min\Big(\bar\epsilon_m^{-1/3},(\epsilon_n+\epsilon_\eta)^{-1/4}\Big)
$$

$\mathcal L_t$는 넘겨주는 시점을 늦출수록 줄고, 괄호 안의 요동항은 늦출수록 커진다. 하한(inf)은 $t^\ast$ 안에서 이 둘이 가장 잘 맞는 시점을 고른다. 표본과 스텝 오차가 없는 $\epsilon_n=\epsilon_\eta=0$ 설정에서 폭에 대한 결과를 손실 조건별로 모으면 다음과 같다.

| 평균장 손실 조건 | 제곱 함수 오차의 $m$ 의존성 | 출처 |
|---|---|---|
| $\int\sqrt{\mathcal L_t}\,dt<\infty$ | $m^{-1/3}$ | Theorem 1 |
| 번인 $B$ 이후 $t^{-c}$ 감쇠, $c>2$ | $m^{-\min(c,6)/6}$ | Corollary 6 |
| $\int t^2\sqrt{\mathcal L_t}\,dt<\infty$ | $m^{-1}$ | Theorem 1 |
| 번인 $B$ 이후 $t^{-2}$ 감쇠 | $m^{-1/(3+5C_{\rm reg})}$ | Remark 6 |

앞에 붙는 로그 인수와 $d$, $C_{\rm reg}$, $B$, 손실 적분값에 의존하는 인수는 표에서 뺐다. 마지막 행의 $c=2$에서는 $\int\sqrt{\mathcal L_t}\,dt$가 로그로 발산한다. 논문은 이 경우의 결과를 제시하면서 Theorem 2의 증명을 어떻게 고치는지 개요만 적는다.

지수 $c/6$은 $t^\ast\approx m^{1/6}$에서 남은 손실 $(t^\ast)^{-c}$에서 온다. $c<6$이면 이 값이 병목이다. 예를 들어 $2<c<4$에서 $\tilde S(t)$는 $t^{2-c/2}$ 규모이므로 요동항은 $\bar\epsilon_m^{(c+2)/3}$, 손실항은 $\bar\epsilon_m^{c/3}$ 규모가 되어 손실항이 더 크다. 이 범위에서 상한을 개선하려면 $t^\ast$를 늘려야 하고, 그러려면 고차항을 더 정밀하게 제어해야 한다고 해석할 수 있다. $c$가 6을 넘으면 남은 손실보다 $1/m$ 규모의 요동항이 커지므로 비율은 $m^{-1}$에서 멈춘다.

상수의 크기도 확인해야 한다. Corollary 6은 경험 분포 대신 데이터 분포를 그대로 쓰고 $\eta=0$으로 둔 설정에서, $1\le B<d$인 번인 시간 $B$와 $c>2$에 대해 $\mathcal L_t\le\max(1,t+1-B)^{-c}$가 성립하고 $m$이 $d$에 비해 충분히 크다고 가정한다. 이때 확률 $1-m^{-\Theta(1)}$로 성립하는 상한은 다음과 같다.

$$
\sup_{t\ge0}\lVert f_{\hat\rho_t^m}-f_{\rho_t^{\rm MF}}\rVert^2\le\tilde O_{C_{\rm reg}}\left(\left(\frac{\exp\big(20C_{\rm reg}(B+\frac{c}{c-2})\big)\,d}{m}\right)^{\min(c,6)/6}\right)
$$

번인 시간 $B$가 지수 안에 있으므로, 이 상한이 요구하는 폭이 $d$의 다항식에 머물려면 $B$가 $\log d$ 규모 이하여야 한다. 정보 지수(information exponent)나 도약 복잡도(leap complexity)가 2인 단일·다중 지표 모델이 $\log d$ 규모의 번인을 갖는 예다. $c$가 2에 가까워지면 $c/(c-2)$ 때문에 상수가 발산한다.

논문은 $\int_0^\infty\sqrt{\mathcal L_t}\,dt=O(\log d)$이면 뉴런, 학습 표본, 경사하강 스텝을 모두 $\mathrm{poly}(d/\epsilon)$ 규모로 써서 모집단 손실 $\epsilon$에 도달할 수 있다고 정리한다. 자원별 지수는 Theorem 2에서 읽을 수 있다. 학습 표본 수와 스텝 크기의 영향은 $(\epsilon_n+\epsilon_\eta)^{1/2}$ 항으로 들어온다. 제곱 함수 오차의 목표를 $\epsilon$이라 하고 $C_{\rm reg}$, $S$, 로그를 고정하면, 이 항을 $\epsilon$ 규모로 낮추는 데는 $n\gtrsim d/\epsilon^4$, $\eta\lesssim\epsilon^2$이면 충분하다. 번인과 $c$도 고정하고 Corollary 6에서 읽은 폭 조건은 $m\gtrsim d/\epsilon^{6/\min(c,6)}$이다. $c>2$이면 이 지수가 표본 수 조건의 지수보다 작으므로, 같은 $\epsilon$에 대해 이 상한은 폭보다 표본 수를 더 많이 요구한다. 두 조건 모두 상한에서 읽은 충분조건이며 실제로 그만큼 필요하다는 하한은 아니다.

가장 가까운 선행 결과인 Chen 등(2020)은 경험 손실 최소화(ERM) 설정에서 $\mathcal L_t=O(t^{-4})$일 때 시간에 균일한 PoC를 얻지만, $m\to\infty$를 먼저 보낸 뒤 $t\to\infty$를 보낸다. 이 순서에서는 고차항이 사라지는 대신 유한한 $m$에 대한 상한이 나오지 않고, $H_t$ 극한의 0이 아닌 최소 고윳값에 대한 의존성이 숨는다. 이번 결과는 $d$ 의존성을 명시하고 그 고윳값을 가정하지 않지만, $1/m$ 비율을 얻으려면 $t^{-6}$이라는 더 빠른 감쇠가 필요하다.

## 유한 폭 경사하강과 손실 적분을 계산할 때의 스케일

논문의 동역학을 코드로 옮길 때 먼저 맞춰야 하는 것은 속도의 스케일이다. 식 (1.1)의 손실을 $w_i$로 미분하면 $1/m$이 붙고 제곱에서 2가 나오므로 $\nu(w_i,\hat\rho^m)=-\frac m2P_{w_i}\nabla_{w_i}\mathcal L$이다. 자동 미분으로 얻은 기울기에 $\eta$를 그대로 곱하면 폭이 커질수록 뉴런이 덜 움직여, 논문이 말하는 시간 $t$와 어긋난다.

시간 이산화 방식도 구분해야 한다. 논문의 식 (2.2)는 속도를 $\eta$의 배수 시점에서만 평가하고, 다음 배수 시점까지 그 값을 쓰면서 연속 시간으로 움직이는 동역학이다. $\mathcal S=\mathbb R^d$이면 배수 시점의 위치가 명시적 오일러(Euler) 갱신과 같다. 구면에서는 식 (2.2)의 사영이 현재 위치를 따라 계속 바뀌므로, 접공간 방향으로 한 스텝 이동한 뒤 정규화하는 아래 구현은 식 (2.2)를 그대로 푼 것이 아니라 오일러 방식으로 근사한 것이다. 이 코드는 논문에 실린 알고리즘이 아니라 위 식들을 옮긴 예시다.

```python
import numpy as np

def velocity(W, X, y, sigma, dsigma):
    # W: (m, d), 각 행의 노름은 1 / X: (n, d) / y: (n,)
    Z = X @ W.T                                   # (n, m)
    residual = y - sigma(Z).mean(axis=1)          # (n,)
    G = (dsigma(Z) * residual[:, None]).T @ X / X.shape[0]  # (m, d)
    radial = np.sum(G * W, axis=1, keepdims=True)  # (m, 1)
    return G - radial * W                         # 접공간 사영

def train(W, X, y, sigma, dsigma, excess_loss, eta, steps):
    R = 0.0
    for _ in range(steps):
        R += eta * np.sqrt(excess_loss(W))        # sqrt(L_t)의 시간 적분
        W = W + eta * velocity(W, X, y, sigma, dsigma)  # 오일러 스텝
        W = W / np.linalg.norm(W, axis=1, keepdims=True)  # 구면으로 복귀
    return W, R
```

$\mathcal S=\mathbb R^d$이면 접공간 사영과 마지막 정규화를 뺀다. `R`은 정리의 조건인 $\int\sqrt{\mathcal L_t}\,dt$를 근사하는 진단값이며, 두 가지를 주의해야 한다.

- `excess_loss`는 모집단 기준의 초과 손실이다. 레이블에 노이즈가 있을 때 일반 MSE를 넣으면 줄지 않는 노이즈 분산 때문에 적분이 시간에 비례해 커진다.
- 정리의 $\mathcal L_t$는 평균장 네트워크의 손실이다. 유한 폭에서 잰 값은 폭이 충분히 클 때만 그 대용이 된다.

활성화 함수에도 조건이 있다. 뉴런이 구면에 있으면 준가우시안 입력에서 $\sigma$부터 3차 도함수까지 4차 모멘트가 유계이면 된다. $\mathbb R^d$ 전체를 움직이면 $\sigma,\sigma',\sigma''$의 전변동과 $\sigma'''$의 최댓값이 유계여야 하고, 모집단 손실로 학습할 때는 $\sigma$ 자체의 전변동 조건을 뺄 수 있어 매끄럽게 만든 ReLU가 포함된다. ReLU 자체는 이 조건을 만족하지 않는다. 저자들은 구면에서는 증명을 고쳐 ReLU를 다룰 수 있으리라 보지만, 뉴런이 0에 가까워질 수 있으면 기울기가 불안정해 현재 기법이 통하지 않는다고 밝힌다. 데이터는 준가우시안, 초기 뉴런은 유계 집합 위에 있어야 한다.

## ReLU 단일 지표 실험에서 손실 적분이 수렴한 조건

실험은 정리의 가정인 손실 감쇠 속도를 확인한다. 첫 번째 과제는 입력의 첫 좌표에만 의존하는 목표 함수 $f^\ast(x)=\varphi(x_1)$의 학습이다. 매개변수 $\gamma\in\{1,2,4,8\}$는 목표 함수를 만드는 뉴런 분포의 소볼레프 매끄러움을 정하며, 클수록 목표가 매끄럽다. 설정은 폭 $m=32768$, 표본 $n=1024$, 스텝 크기 $\eta=0.1$, 학습 시간 $T=512$다. $n$이나 $m$을 두 배로 늘리거나 $\eta$를 절반으로 줄여도 결과는 매우 비슷했다고 보고한다.

| 입력 차원 | $R_t=\int_0^t\sqrt{\mathcal L_s}\,ds$의 거동 |
|---|---|
| $d=2$ | $\gamma=1$에서 수렴하지 않고, 더 큰 $\gamma$에서는 수렴 |
| $d=128$ | 모든 $\gamma$에서 수렴하며, $\gamma$가 작을수록 값이 큼 |

$d=2$, $\gamma=1$의 결과는 이론의 경계와 맞는다. 논문이 인용한 Chizat 등(2026)은 두 층을 모두 학습할 때 $d=2$에서 이와 동등한 변형 문제의 국소 수렴 속도가 $t^{-(\gamma+1)}$임을 보였다. $\gamma=1$을 넣으면 $t^{-2}$이고, 이때 $\sqrt{\mathcal L_t}$는 $1/t$ 규모라 적분이 로그로 발산한다. 논문은 모든 경우에 손실의 전역 수렴을 관찰했다고 적으므로, 이 사례는 평균장 손실이 수렴하더라도 정리의 적분 조건은 채워지지 않을 수 있음을 보여 준다.

두 번째 과제는 뉴런 공간을 $\mathcal S=\mathbb S^2$로 두고, ReLU에서 나온 아크코사인 커널로 목표 분포를 맞추는 것이다. 정의역을 격자로 나누고 풍상(upwind) 적분으로 평균장 흐름을 직접 계산한다. 매끄러운 목표 밀도에서는 손실이 충분히 빨리 줄었고, 특이 측도(singular measure)를 목표로 하면 전역 수렴은 관찰되지만 감쇠 조건은 만족하지 않았다.

이 실험들이 그리는 양은 손실과 $R_t$이므로 $m^{-\min(1,c/6)}$ 비율을 직접 잰 것으로 읽으면 안 된다. 또한 단일 지표 실험은 ReLU를 쓰고 두 층을 모두 학습하는 반면, Theorem 2는 매끄러운 활성화와 첫 층 학습을 다룬다.

## t^-2보다 느린 감쇠와 2층 가중치에 남은 문제

$\int\sqrt{\mathcal L_t}\,dt<\infty$는 최적화 속도에 관한 조건이면서 목표 함수에 관한 조건이기도 하다. 손실의 소산식 $\dot{\mathcal L}_t=-2\,\mathbb E_{w\sim\rho_t^{\rm MF}}\lVert\nu(w,\rho_t^{\rm MF})\rVert^2$에서 출발하면, 이 적분이 유한할 때 뉴런의 총 이동 거리도 유한해 분포가 어떤 $\rho^\ast$로 수렴한다. 손실이 0으로 가므로 $f^\ast=f_{\rho^\ast}$, 즉 목표는 무한 폭 네트워크로 정확히 표현되는 함수여야 한다(Lemma 5). 이 경우 손실은 $\rho$와 $\rho^\ast$ 사이의 커널 평균 불일치(kernel mean discrepancy) 손실과 같아지며, 커널의 매끄러움 가정이 성립하면 같은 정리가 이 손실의 입자 경사 흐름에도 적용된다.

저자들이 남긴 주요 과제는 감쇠 조건의 필요성이다. $c<2$에서도 균일한 PoC가 성립하는지, 아니면 반례가 있는지는 열려 있다. [경험적 스케일링 법칙](/posts/scaling-laws-for-neural-language-models/)을 보면 $t^{-2}$만큼 빠르게 수렴하지 않는 과제가 많고, 번인 시간이 차원에 의존하는 문제도 많다. 두 경우 모두 지수적 의존성을 피하려면 새로운 기법이 필요하다고 논문은 적는다. 정리는 손실 감쇠를 가정으로 받으므로, 특정 과제에 적용하려면 평균장 흐름의 수렴 속도를 별도로 확보해야 한다.

2층 가중치까지 학습하는 확장은 부록 C에 개요가 있다. 파라미터 최대 노름 $X_t$가 $\dot X_t\le C_{\rm reg}\sqrt{\mathcal L_t}\,X_t$를 만족하므로 $X_t\le\exp(C_{\rm reg}\int_0^\infty\sqrt{\mathcal L_s}\,ds)X_0$로 묶이고, 필요한 커널 미분도 유계가 된다는 논리다. 저자들은 이것이 완전한 증명이 아니며, 유한 데이터에서는 2층 가중치의 유계성 같은 추가 가정이 필요할 수 있다고 밝힌다. 손실 이외의 범함수, ResNet과 트랜스포머의 평균장 모델로 확장할 수 있는지도 후속 질문으로 남아 있다.
