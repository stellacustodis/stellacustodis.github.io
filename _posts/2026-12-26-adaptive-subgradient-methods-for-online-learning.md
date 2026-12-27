---
title: "Adaptive Subgradient Methods for Online Learning and Stochastic Optimization"
seo_title: "AdaGrad 논문 리뷰: 좌표마다 달라지는 학습률"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/adaptive-subgradient-methods-for-online-learning/
categories:
  - AI
  - Paper Review
tags: [paper-review, optimization, adagrad, online-learning, convex-optimization]
description: "AdaGrad의 좌표별 보폭이 후회 경계의 기울기 항을 줄이는 문제에서 나오는 과정을 따라가고, ℓ1 정규화 갱신식의 구현과 텍스트·이미지·인구조사 실험 결과를 정리한다."
related: [adam-a-method-for-stochastic-optimization, stochastic-approximation-method]
paper:
  authors: "John Duchi, Elad Hazan, Yoram Singer"
  venue: "JMLR 2011"
  institutions: ["UC Berkeley", "Technion", "Google"]
  notable_authors: ["Yoram Singer"]
---

AdaGrad는 좌표마다 지금까지 관측한 서브그래디언트(subgradient)의 제곱을 누적하고, 그 제곱근으로 보폭을 나누는 볼록 최적화 알고리즘이다. 이 논문은 이 규칙을 “후회(regret) 경계의 기울기 항을 가장 작게 만드는 근접 함수(proximal function)는 무엇인가”라는 최적화 문제에서 유도한다. 분석은 합성 미러 디센트(composite mirror descent)와 쌍대 평균(dual averaging) 양쪽에 적용되며, $\ell_1$ 같은 정규화 항과 영역 제약을 갱신식 안에 그대로 둔다.

## 라운드 수만 세는 학습률이 드문 특징을 놓치는 과정

텍스트 분류의 입력은 차원이 매우 높지만 한 예제에서 0이 아닌 특징은 일부다. 드물게 나오는 특징이 판별력을 갖는 경우가 많아서, 실무에서는 TF-IDF처럼 희귀 특징에 가중치를 주는 전처리를 써 왔다. 이 논문은 같은 발상을 입력 가중치가 아닌 보폭에 적용한다.

설정은 온라인 학습이다. 라운드 $t$마다 학습기는 닫힌 볼록 집합 $\mathcal{X}\subseteq\mathbb{R}^d$에서 예측 $x_t$를 고르고, 볼록 손실 $f_t$와 서브그래디언트 $g_t\in\partial f_t(x_t)$를 받는다. 고정된 볼록 정규화 함수 $\varphi$를 더한 $\phi_t=f_t+\varphi$에 대해, 고정 예측기 $x^*$ 대비 누적 손실 차이가 후회다.

$$
R_\phi(T)=\sum_{t=1}^{T}\left[f_t(x_t)+\varphi(x_t)-f_t(x^*)-\varphi(x^*)\right]
\tag{2}
$$

목표는 $R_\phi(T)=o(T)$, 즉 라운드당 평균 손해를 0으로 보내는 것이다. 비교 기준인 Zinkevich의 온라인 경사 하강은 $x_{t+1}=\Pi_{\mathcal{X}}(x_t-(\eta/\sqrt{t})g_t)$로 움직인다. $\varphi\equiv 0$이고 $\mathcal{X}$의 $\ell_2$ 지름이 $D_2$ 이하일 때, 사후에 고른 최적의 $\eta$로 얻는 경계는 다음과 같다.

$$
\sum_{t=1}^{T}f_t(x_t)-\inf_{x\in\mathcal{X}}\sum_{t=1}^{T}f_t(x)\le\sqrt{2}\,D_2\sqrt{\sum_{t=1}^{T}\|g_t\|_2^2}
\tag{6}
$$

이 식에는 좌표 구분이 없다. $\|g_t\|_2^2$은 모든 좌표의 기울기를 합친 값이고, 보폭 $\eta/\sqrt{t}$는 어떤 특징이 나왔는지와 무관하게 라운드 수만 센다.

논문은 이 차이가 드러나는 적대적 수열을 만든다. 영역은 상자 $\{x:\|x\|_\infty\le1\}$, 손실은 힌지 손실(hinge loss) $[1-y_t\langle z_t,x\rangle]_+$, 초기값은 $x_1=0$이다. 처음 $\eta^2/\varepsilon^2$ 라운드에는 첫 번째 단위벡터 $e_1$만 보여 주고, 그 뒤에는 나머지 좌표에서 고른 $\pm e_i$를 보여 준다. 레이블은 $x^*=\mathbf{1}$이 손실 0을 얻도록 정한다.

- **온라인 경사 하강**: 새 좌표가 등장할 때 보폭이 이미 $\eta/\sqrt{t}\le\varepsilon$으로 줄어 있다. 각 좌표를 조금씩만 올릴 수 있어 남은 라운드에서 적어도 $d/(2\varepsilon)$의 손실을 본다. $\varepsilon$은 임의로 작게 잡을 수 있으므로 이 손실은 원하는 만큼 커진다.
- **대각 AdaGrad**: 처음 보는 좌표는 누적값이 비어 있으므로 기울기가 자기 크기로 정규화된다. $\eta=\sqrt{2}$이면 이동량이 $\sqrt{2}$이고 상자 투영에서 1로 잘린다. 좌표마다 한 번만 틀리면 되므로 손실은 $d-1$번 더 발생하고 끝난다.

## RDA와 미러 디센트가 근접 함수 ψ에 남겨 둔 자유도

AdaGrad는 두 갱신 계열 위에 얹힌다. 하나는 Nesterov의 원-쌍대 서브그래디언트 방법과 이를 확장한 Xiao의 정규화 쌍대 평균(regularized dual averaging, RDA)이고, 다른 하나는 전방-후방 분할(forward-backward splitting, FOBOS)을 포함하는 합성 미러 디센트다. $\bar g_t=\frac1t\sum_{\tau=1}^{t}g_\tau$로 쓰면 각각 다음과 같다.

$$
x_{t+1}=\operatorname*{argmin}_{x\in\mathcal{X}}\left\{\eta\langle\bar g_t,x\rangle+\eta\varphi(x)+\frac1t\psi_t(x)\right\}
\tag{3}
$$

$$
x_{t+1}=\operatorname*{argmin}_{x\in\mathcal{X}}\left\{\eta\langle g_t,x\rangle+\eta\varphi(x)+B_{\psi_t}(x,x_t)\right\}
\tag{4}
$$

첫 항은 손실을 줄이는 방향, 둘째 항은 정규화, 셋째 항은 이동 비용이다. 식 (3)은 평균 기울기에 대해 매번 문제를 새로 풀고 $\psi_t$가 해의 크기를 제어한다. 식 (4)는 현재 기울기만 보고 브레그만 발산 $B_\psi(x,y)=\psi(x)-\psi(y)-\langle\nabla\psi(y),x-y\rangle$으로 직전 점 $x_t$에서 멀어지는 비용을 매긴다.

이전 연구는 $\psi_t$를 고정하거나 $\sqrt{t}\,\psi$, $t\,\psi$처럼 스칼라만 곱했다. 이 경우 어느 좌표로 움직이는 것이 더 비싼지는 학습 전에 정해져 있다. 논문은 이 상대 비용을 데이터에 따라 바꾸도록 허용하고, $\psi_t$가 라운드마다 줄지 않으며($\psi_{t+1}\ge\psi_t$) 시간에 따라 변하는 반노름 $\|\cdot\|_{\psi_t}$에 대해 1-강볼록이라는 조건에서 후회를 묶는다. RDA 갱신에 대한 Proposition 2는 다음과 같다.

$$
R_\phi(T)\le\frac1\eta\psi_T(x^*)+\frac\eta2\sum_{t=1}^{T}\|g_t\|_{\psi_{t-1}^*}^2
\tag{10}
$$

미러 디센트에 대한 Proposition 3은 $\varphi(x_1)=0$으로 두고 다음을 준다.

$$
R_\phi(T)\le\frac1\eta B_{\psi_1}(x^*,x_1)+\frac1\eta\sum_{t=1}^{T-1}\left[B_{\psi_{t+1}}(x^*,x_{t+1})-B_{\psi_t}(x^*,x_{t+1})\right]+\frac\eta2\sum_{t=1}^{T}\|g_t\|_{\psi_t^*}^2
\tag{11}
$$

마지막 기울기 항이 쌍대 노름으로 나타나는 이유는 한 스텝 분석(부록 Lemma 16)에서 보인다. 갱신의 최적성 조건을 쓰고 나면 $\eta\langle x_t-x_{t+1},g_t\rangle$가 남는데, Fenchel 부등식이 이를 $\frac12\|x_t-x_{t+1}\|_{\psi_t}^2+\frac{\eta^2}{2}\|g_t\|_{\psi_t^*}^2$으로 나눈다. 앞부분은 강볼록성에서 나온 $-B_{\psi_t}(x_{t+1},x_t)$가 상쇄하고, 뒷부분만 라운드마다 쌓인다.

식 (11)의 가운데 합은 $\psi_t$를 바꾸는 대가다. $\psi_t\equiv\psi$로 고정하면 이 항은 사라진다. 따라서 적응이 이득이 되려면 쌍대 노름 합을 줄인 만큼이 이 대가보다 커야 한다.

이 절에 쓰인 식의 유도는 [라그랑주 쌍대와 KKT 조건](/posts/math-convex-duality/)에서 다룬다.

## 사후 최적 대각 행렬에서 나오는 제곱근

$\psi(x)=\frac12\langle x,\operatorname{diag}(s)x\rangle$로 두면 $\|g\|_{\psi^*}^2=\langle g,\operatorname{diag}(s)^{-1}g\rangle$이다. $s$를 키우면 기울기 항은 줄지만 $\psi_T(x^*)$나 브레그만 항은 커진다. 그래서 $s$의 총량을 $c$로 묶고, 모든 기울기를 알고 있다고 가정했을 때 가장 좋은 배분을 묻는다.

$$
\inf_s\left\{\sum_{t=1}^{T}\sum_{i=1}^{d}\frac{g_{t,i}^2}{s_i}:\ s\succeq0,\ \langle\mathbf1,s\rangle\le c\right\}=\frac1c\left(\sum_{i=1}^{d}\|g_{1:T,i}\|_2\right)^2
\tag{12}
$$

여기서 $g_{1:T,i}$는 $i$번째 좌표의 기울기를 시간순으로 이어 붙인 벡터다. 총량 제약의 승수를 $\theta$라 하면 정류 조건은 $-\|g_{1:T,i}\|_2^2/s_i^2+\theta=0$이고, 해는 $s_i\propto\|g_{1:T,i}\|_2$가 된다. 비용이 $1/s_i$ 꼴이라 미분하면 $1/s_i^2$이 나오고, 이를 풀 때 제곱합에 제곱근이 씌워진다. AdaGrad의 제곱근은 이 계산에서 나온다.

실제로는 미래의 기울기를 모르므로 $T$까지의 노름 대신 $t$까지의 노름을 쓴다. 외적 행렬 $G_t=\sum_{\tau=1}^{t}g_\tau g_\tau^\top$로 쓰면 다음 두 버전이 된다.

$$
H_t=\delta I+\operatorname{diag}(G_t)^{1/2}\ \text{(Diagonal)},\qquad H_t=\delta I+G_t^{1/2}\ \text{(Full)}
\tag{5}
$$

| 기호 | 정의 | 역할 |
|---|---|---|
| $s_{t,i}$ | $\lVert g_{1:t,i}\rVert_2$, 즉 $\operatorname{diag}(G_t)^{1/2}$의 $i$번째 성분 | 좌표별 누적 기울기 크기 |
| $H_t$ | 식 (5) | 이동 비용 행렬, $\psi_t(x)=\frac12\langle x,H_tx\rangle$ |
| $\delta\ge0$ | 고정 상수 | RDA 경계의 조건, 역행렬의 안정성 |
| $\eta>0$ | 고정 보폭 | 시간에 따라 줄이지 않는 전역 배율 |
| $\gamma_T$ | $\sum_{i=1}^{d}\lVert g_{1:T,i}\rVert_2$ | 대각 버전 후회 경계의 데이터 의존 항 |

$\varphi\equiv0$, $\delta=0$인 대각 미러 디센트는 익숙한 형태가 된다.

$$
x_{t+1}=\Pi_{\mathcal{X}}^{\operatorname{diag}(G_t)^{1/2}}\left(x_t-\eta\operatorname{diag}(G_t)^{-1/2}g_t\right)
\tag{1}
$$

투영 $\Pi_{\mathcal{X}}^{A}(y)=\operatorname{argmin}_{x\in\mathcal{X}}\langle x-y,A(x-y)\rangle$도 유클리드 거리가 아니라 $\operatorname{diag}(G_t)^{1/2}$가 정하는 거리로 한다. $\operatorname{diag}(G_t)$의 제곱근과 역은 차원에 선형인 시간에 계산된다. 식 (1)에서 모든 기울기에 같은 양의 상수를 곱하면 $\operatorname{diag}(G_t)^{-1/2}$가 이를 상쇄하므로, 갱신은 손실의 전체 스케일에 영향받지 않는다.

제곱근은 AROW(adaptive regularization of weights)와 갈리는 지점이기도 하다. AROW는 평균 벡터와 공분산 행렬 $\Sigma_t$를 유지하며 $\Sigma_t$를 직접 곱해 갱신하는 반면, AdaGrad는 역공분산의 제곱근을 쓴다. 저자들은 이 차이를 형식적 분석의 결과라고 설명한다. 대각 행렬을 쓰면 두 방법의 실행 시간은 모두 대체로 $d$에 선형이다.

## 기울기를 보며 키운 대각 행렬이 치르는 상수 2

사후 최적의 비율을 온라인으로 추정하면 얼마나 손해를 보는가가 증명의 핵심이다. Lemma 4가 이를 묶는다.

$$
\sum_{t=1}^{T}\langle g_t,\operatorname{diag}(s_t)^{-1}g_t\rangle\le2\sum_{i=1}^{d}\|g_{1:T,i}\|_2
$$

왼쪽의 $s_t$를 최종값 $s_T$로 고정하면 합은 정확히 $\gamma_T$다. 즉 이 보조정리는 매 라운드의 불완전한 $s_t$를 써도 기울기 항이 $2\gamma_T$를 넘지 않는다는 뜻이다.

증명은 좌표마다 독립이다. 실수열 $a_t$에 대해 $\sum_t a_t^2/\|a_{1:t}\|_2\le2\|a_{1:T}\|_2$를 귀납법으로 보인다. $b_T=\sum_{t=1}^{T}a_t^2$로 놓으면 귀납 가정에서 $2\sqrt{b_T-a_T^2}+a_T^2/\sqrt{b_T}$가 남고, 제곱근의 오목성이 이를 정리한다.

$$
\sqrt{b_T-a_T^2}\le\sqrt{b_T}-\frac{a_T^2}{2\sqrt{b_T}}
\quad\Longrightarrow\quad
2\sqrt{b_T-a_T^2}+\frac{a_T^2}{\sqrt{b_T}}\le2\sqrt{b_T}
$$

새 항 $a_T^2/\sqrt{b_T}$가 제곱근의 1차 근사에서 빠지는 양과 정확히 상쇄된다. 분모가 현재 기울기까지 포함한 제곱합의 제곱근이어야 하는 이유다.

$\psi_t$를 바꾸는 대가는 $s_t$의 단조성으로 처리한다. $s_{t+1}\succeq s_t$이므로 라운드별 증가분의 $\ell_1$ 노름이 절댓값 없는 합으로 바뀌고, 전체가 망원합(telescoping sum)이 된다.

$$
\sum_{t=1}^{T-1}\left[B_{\psi_{t+1}}(x^*,x_{t+1})-B_{\psi_t}(x^*,x_{t+1})\right]\le\frac12\max_{t\le T}\|x^*-x_t\|_\infty^2\,\gamma_T-\frac12\|x^*-x_1\|_\infty^2\langle s_1,\mathbf1\rangle
\tag{14}
$$

끝의 음수 항은 식 (11)의 초기 항 $B_{\psi_1}(x^*,x_1)$을 상쇄한다. 이를 모으면 미러 디센트에 대한 Theorem 5가 나온다.

$$
R_\phi(T)\le\frac{1}{2\eta}\max_{t\le T}\|x^*-x_t\|_\infty^2\,\gamma_T+\eta\,\gamma_T
$$

RDA에서는 $\delta\ge\max_t\|g_t\|_\infty$를 요구하고 다음 경계를 얻는다.

$$
R_\phi(T)\le\frac\delta\eta\|x^*\|_2^2+\frac1\eta\|x^*\|_\infty^2\,\gamma_T+\eta\,\gamma_T
$$

두 갱신의 $\delta$ 조건이 다른 이유는 쌍대 노름의 첨자에 있다. 식 (11)은 현재 기울기가 이미 들어간 $\psi_t$를 쓰지만, 식 (10)은 $g_t$를 아직 모르는 $\psi_{t-1}$을 쓴다. 처음 보는 좌표에 큰 기울기가 들어오면 $s_{t-1,i}$로는 이를 감당할 수 없으므로 $\delta$가 빈자리를 메운다. $\delta\ge\lvert g_{t,i}\rvert$이면 $\delta+s_{t-1,i}\ge s_{t,i}$가 성립해 Lemma 4를 다시 쓸 수 있다.

논문은 도입부에서 실제로는 $\delta=0$으로 둘 수 있다고 적는데, 이 실용 설정과 정리의 조건은 구분해야 한다. 0이 아닌 기울기가 한 번이라도 나오면 $\delta=0$은 $\delta\ge\max_t\|g_t\|_\infty$를 어기므로, 그렇게 돌린 RDA에는 위 경계가 적용되지 않는다.

미러 디센트 쪽은 반대로 $\delta=0$에서 경계가 그대로 성립한다. 증명은 $B_{\psi_1}(x^*,x_1)\le\frac12\|x^*-x_1\|_\infty^2\langle\mathbf1,s_1\rangle$을 쓰는데, $H_1=\delta I+\operatorname{diag}(s_1)$을 대입하면 $\frac\delta2\|x^*-x_1\|_2^2$이 더 생긴다. 양의 $\delta$를 쓸 때는 $\frac{\delta}{2\eta}\|x^*-x_1\|_2^2$만큼의 상수 항을 더해 읽는 편이 안전하다.

### 보폭이 영역 크기만으로 정해지는 이유

$D_\infty=\sup_{x\in\mathcal{X}}\|x-x^*\|_\infty$로 두면 미러 디센트 경계는 $\left(\frac{D_\infty^2}{2\eta}+\eta\right)\gamma_T$다. 데이터에 의존하는 $\gamma_T$가 공통 인수로 빠지므로 최적의 $\eta$는 데이터와 무관하게 $D_\infty/\sqrt2$이고, Corollary 6의 경계는 다음과 같다.

$$
R_\phi(T)\le\sqrt2\,D_\infty\,\gamma_T
$$

식 (6)은 최적 보폭을 사후에 골라야 얻는 값이지만, 여기서는 영역 크기만 알면 미리 정할 수 있다. 저자들도 보폭을 사전에 정하기 쉽다는 점을 이 경계의 중요한 특징으로 꼽는다.

식 (12)에 $c=d$를 넣으면 같은 경계를 식 (6)과 나란히 놓을 수 있다.

$$
\sqrt2\,D_\infty\,\gamma_T=\sqrt{2d}\,D_\infty\sqrt{\inf_{s\succeq0,\ \langle\mathbf1,s\rangle\le d}\ \sum_{t=1}^{T}\|g_t\|_{\operatorname{diag}(s)^{-1}}^2}
$$

상자 $\{x:\|x\|_\infty\le1\}$에서는 $D_2=2\sqrt d$, $D_\infty=2$이므로 $s=\mathbf1$을 넣은 값이 식 (6)의 우변과 같다. 하한을 취하는 집합에 $s=\mathbf1$이 들어 있으니 이 영역에서 AdaGrad의 경계는 식 (6)보다 나빠질 수 없다.

이득의 크기는 특징 빈도 분포에 달렸다. 논문은 $z_t\in\{-1,0,1\}^d$에서 특징 $i$가 확률 $p_i=\min\{1,ci^{-\alpha}\}$로 나타나는 경우를 든다. Jensen 부등식으로 $\mathbb{E}\,\gamma_T\le\sum_i\sqrt{p_iT}$를 얻고, 상자 영역에서 경계를 비교하면 다음과 같다.

| 꼬리 지수 | AdaGrad 경계 | 온라인 경사 하강 경계 |
|---|---|---|
| $\alpha\ge2$ | $O(\log d\cdot\sqrt T)$ | $O(\sqrt{dT})$ |
| $\alpha\in(1,2)$ | $O(d^{1-\alpha/2}\sqrt T)$ | $O(\sqrt{dT})$ |

논문이 말하는 “차원에 대해 지수적으로 작은” 경계는 $\log d$와 $\sqrt d$가 맞붙는 첫 행에 해당한다. 둘째 행에서는 $d$의 지수가 작아지는 다항 차이다. 두 행 모두 상한의 비교다.

## 외적 행렬 전체의 제곱근으로 좌표축을 벗어나기

대각 버전은 희소성이 좌표축을 따라 나타날 때 유리하다. 기울기가 회전된 기저에서 희소하다면 $\operatorname{diag}(G_t)$로는 이를 볼 수 없다. 전체 행렬 버전은 식 (12)를 행렬로 확장한 문제에서 출발한다.

$$
\min_S\ \sum_{t=1}^{T}\langle g_t,S^{-1}g_t\rangle\quad\text{s.t. } S\succeq0,\ \operatorname{tr}(S)\le c
\tag{15}
$$

해는 $S=c\,G_T^{1/2}/\operatorname{tr}(G_T^{1/2})$이고, $G_T$가 완전 계수가 아니면 유사역행렬을 쓴다(부록 Lemma 15). 라그랑주 조건 $S^{-1}G_TS^{-1}=\theta I$에서 $G_T=\theta S^2$이 되어 다시 제곱근이 나온다.

$S_t=G_t^{1/2}$로 두면 대각 버전에서 쓴 스칼라 부등식은 각각 다음 행렬 부등식으로 대체된다.

- **기울기 항**: Lemma 10이 $\sum_t\langle g_t,S_t^\dagger g_t\rangle\le2\operatorname{tr}(G_T^{1/2})$를 준다. 스칼라 제곱근의 오목성 자리에 $\operatorname{tr}(A^{1/2})$의 오목성(Lemma 8)이 들어간다. $B=G_T$, $\nu=1$, $g=g_T$를 넣으면 $2\operatorname{tr}(G_{T-1}^{1/2})+\langle g_T,(G_T^\dagger)^{1/2}g_T\rangle\le2\operatorname{tr}(G_T^{1/2})$가 되어 귀납이 닫힌다.
- **브레그만 항**: $A\succeq B\succeq0$이면 $A^{1/2}\succeq B^{1/2}$라는 Lemma 13으로 $G_{t+1}^{1/2}-G_t^{1/2}\succeq0$을 얻는다. 고유값이 모두 음이 아니므로 최대 고유값을 대각합으로 묶을 수 있고, 대각합이 망원합이 된다.
- **RDA의 $\delta$**: 조건이 $\delta\ge\max_t\|g_t\|_2$로 바뀐다. $\psi_{t-1}$로 잰 $g_t$의 쌍대 노름 제곱을 $\langle g_t,S_t^\dagger g_t\rangle$로 묶는 단계는 Lemma 9가 맡는다.

$\sup_{x\in\mathcal{X}}\|x-x^*\|_2\le D$이고 $\eta=D/\sqrt2$, $\delta=0$이면 미러 디센트의 경계는 $R_\phi(T)\le\sqrt2\,D\operatorname{tr}(G_T^{1/2})$다(Corollary 11). 영역을 재는 노름이 $\ell_\infty$에서 $\ell_2$로, 데이터 항이 $\gamma_T$에서 $\operatorname{tr}(G_T^{1/2})$로 바뀐다. 앞의 적대적 예제에서 단위벡터를 임의의 정규직교 벡터 $v_i$로 바꾸고 영역을 $\{x:\|x\|_2\le\sqrt d\}$로 두면, 전체 행렬 버전의 손실은 $d$ 이하인 반면 투영 경사 하강은 $\Omega(d/\varepsilon)$의 손실을 본다.

비용은 행렬 제곱근이다. 저자들은 전체 행렬 버전이 수천 차원 정도에 머물 것으로 보고, 같은 전체 행렬이라도 $O(d^2)$인 AROW가 더 빠르다고 적는다. 결론에서는 기울기를 $k$개 블록으로 나눠 블록 대각 $G_t$를 쓰는 중간 형태를 제안한다. RDA 갱신에 대한 경계(Corollary 12)는 $\frac1\eta\max_i\|x_{[i]}^*\|_2^2\operatorname{tr}(G_T^{1/2})+\eta\operatorname{tr}(G_T^{1/2})$로, 영역 항이 블록별 $\ell_2$ 노름의 최댓값으로 정해져 두 버전 사이를 잇는다.

## ℓ1 정규화에서 RDA는 보폭만, FOBOS는 임계값까지 달라진다

$\varphi(x)=\lambda\|x\|_1$, $\mathcal{X}=\mathbb{R}^d$이고 $H_t$가 대각이면 두 갱신 모두 좌표별 닫힌 해를 갖는다. $H_{t,ii}=\delta+\|g_{1:t,i}\|_2$일 때 RDA는 다음과 같다.

$$
x_{t+1,i}=\operatorname{sign}(-\bar g_{t,i})\,\frac{\eta t}{H_{t,ii}}\left[|\bar g_{t,i}|-\lambda\right]_+
\tag{19}
$$

기존 RDA에서는 $\eta t/H_{t,ii}$ 자리에 모든 좌표가 공유하는 $\eta\sqrt t$가 있다. 미러 디센트 쪽은 축소-임계(shrinkage and thresholding) 형태다.

$$
x_{t+1,i}=\operatorname{sign}\!\left(x_{t,i}-\frac{\eta}{H_{t,ii}}g_{t,i}\right)\left[\left|x_{t,i}-\frac{\eta}{H_{t,ii}}g_{t,i}\right|-\frac{\lambda\eta}{H_{t,ii}}\right]_+
$$

식 (19)에서 좌표가 0이 되는 조건은 $\lvert\bar g_{t,i}\rvert\le\lambda$로, $H_t$와 무관하다. 적응은 살아남은 좌표의 크기만 바꾼다. 미러 디센트에서는 임계값 $\lambda\eta/H_{t,ii}$가 좌표마다 다르고 누적 기울기가 커질수록 작아진다.

두 식 모두 기울기가 0인 라운드에서는 $H_{t,ii}$가 변하지 않으므로 갱신을 미룰 수 있다. RDA는 기울기의 합 $u_t=t\bar g_t$만 저장하고 필요할 때 식 (19)를 계산한다. FOBOS는 마지막 반영 시점 $t_0$ 이후 밀린 축소를 한 번에 적용한다.

$$
x_{t,i}=\operatorname{sign}(x_{t_0,i})\left[|x_{t_0,i}|-\frac{\lambda\eta}{H_{t_0,ii}}(t-t_0)\right]_+
$$

힌지 손실의 이진 분류에 두 식을 옮기면 다음과 같다. 한 라운드의 비용은 그 예제에서 0이 아닌 특징 수에 비례한다. 기본값 `delta=0.0`은 논문이 언급한 실용 설정이다. RDA 경계의 조건까지 지키려면 `delta`를 기울기 성분의 최대 절댓값 이상으로 잡아야 하며, 0/1 특징에 힌지 손실을 쓰면 1로 충분하다.

```python
import math
from collections import defaultdict

def soft(v, tau):
    return math.copysign(max(abs(v) - tau, 0.0), v)

# --- RDA: 가중치를 저장하지 않고 누적량에서 계산한다 ---
def rda_weight(u_i, q_i, n, eta, lam, delta=0.0):
    # n번 갱신한 뒤의 가중치. 식 (19)에서 t = n
    h = delta + math.sqrt(q_i)
    if n == 0 or h == 0.0:          # x_1 = 0, 또는 기울기를 받은 적 없는 좌표
        return 0.0
    return -(eta * n / h) * soft(u_i / n, lam)

def adagrad_rda(stream, eta, lam, delta=0.0):
    u = defaultdict(float)          # 서브그래디언트의 합
    q = defaultdict(float)          # 서브그래디언트 제곱의 합
    for t, (z, y) in enumerate(stream, start=1):   # z: {좌표: 값}, y: -1 또는 +1
        w = {i: rda_weight(u[i], q[i], t - 1, eta, lam, delta) for i in z}
        margin = y * sum(w[i] * v for i, v in z.items())
        if margin < 1.0:
            for i, v in z.items():
                g = -y * v
                u[i] += g
                q[i] += g * g
    return u, q

# --- FOBOS: 밀린 축소를 먼저 반영한 뒤 갱신한다 ---
def fobos_catch_up(x_i, q_i, skipped, eta, lam, delta=0.0):
    # 기울기가 0이던 skipped번의 축소를 한 번에 적용
    h = delta + math.sqrt(q_i)
    return soft(x_i, skipped * lam * eta / h) if h > 0.0 else x_i

def fobos_step(x_i, q_i, g, eta, lam, delta=0.0):
    # g가 0이 아닌 좌표에만 호출한다
    q_i += g * g                    # 현재 기울기를 H_t에 먼저 더한다
    h = delta + math.sqrt(q_i)
    return soft(x_i - eta * g / h, lam * eta / h), q_i
```

구현에서 어긋나기 쉬운 곳은 세 군데다.

- **누적과 나눗셈의 순서**: 미러 디센트의 $H_t$는 $g_t$를 포함한다. 나눗셈을 먼저 하면 처음 보는 좌표에서 분모가 $\delta$만 남고, Lemma 4의 상쇄도 성립하지 않는다.
- **$\psi_t$의 계수**: 논문의 도입부는 $\psi_t(x)=\langle x,H_tx\rangle$로, Algorithm 1은 $\frac12\langle x,H_tx\rangle$로 적는다. 식 (19)의 계수와 맞는 쪽은 $\frac12$이 있는 정의다.
- **RDA의 라운드 수**: 식 (19)의 $t$는 해당 좌표의 등장 횟수가 아니라 전체 라운드 수다. 기울기가 없는 동안에도 $\lvert u_{t,i}\rvert/t$가 줄어 가중치가 0이 될 수 있다.

## ℓ1 공 투영과 ℓ2 이분 탐색에서 의사코드와 유도가 갈리는 곳

다른 정규화와 제약도 하나의 형태로 모인다.

$$
x_{t+1}=\operatorname*{argmin}_{x\in\mathcal{X}}\left\{\langle u,x\rangle+\varphi(x)+\frac12\langle x,H_tx\rangle\right\}
\tag{18}
$$

이 식은 보폭을 생략한 표기다. 식 (3)에 $t$를 곱해 맞추면 RDA는 $u=\eta t\bar g_t$이고 정규화 계수가 $\eta t\lambda$가 된다. 식 (4)에서는 $u=\eta g_t-H_tx_t$이고 계수가 $\eta\lambda$다. 아래 해법의 $\lambda$에는 이 값을 넣어야 한다.

| 정규화·제약 | 대각 $H$에서의 해법 |
|---|---|
| $\lVert x\rVert_1\le c$ | $z=H^{1/2}x$로 바꿔 가중 $\ell_1$ 공에 투영, 정렬 기반 $O(d\log d)$ |
| $\lambda\lVert x\rVert_2$ | $\lVert u\rVert_2\le\lambda$이면 $x=0$, 아니면 쌍대 변수의 스칼라 $\theta$를 이분 탐색 |
| $\lambda\lVert x\rVert_\infty$ | 쌍대가 $\lVert\alpha\rVert_1\le\lambda$ 제약 문제이므로 일반화된 $\ell_1$ 투영 후 $x=-H^{-1}(u+\alpha^*)$ |
| $\lambda\sum_i\lVert x_i\rVert_p$, $p\in\{2,\infty\}$ | 행마다 위의 해법을 독립적으로 적용 |

$\ell_2$, $\ell_\infty$, 혼합 노름은 변수 묶음을 통째로 0으로 만들기 때문에 다중 클래스·다중 과제에서 행 단위 희소성을 얻는 데 쓰인다.

**$\ell_1$ 공 투영.** $a_i=H_{ii}^{-1/2}$로 두면 문제는 $\sum_ia_i\lvert z_i\rvert\le c$ 아래에서 $\frac12\|z-v\|_2^2$을 최소화하는 것이고, 부호를 떼어 $v\succeq0$으로 만들면 해는 $z_i^*=[v_i-\theta^*a_i]_+$다. $v_i/a_i$를 내림차순으로 정렬해 살아남는 좌표 수 $\rho$를 찾고 $\theta^*=(\sum_{i\le\rho}a_iv_i-c)/\sum_{i\le\rho}a_i^2$를 계산한다. 그런데 Figure 3의 의사코드는 투영이 필요 없는 조건을 $\sum_iv_i\le c$로 적고, 부록 G의 유도는 $\langle a,v\rangle\le c$로 적는다. 제약식과 맞는 것은 후자다. $a_i>1$인 좌표가 있으면 $\sum_iv_i\le c$여도 $\langle a,v\rangle$는 $c$를 넘을 수 있다.

**$\ell_2$ 정규화.** $\|u\|_2>\lambda$일 때 $v=H^{-1}u$, $\alpha(\theta)=-(H^{-1}+\theta I)^{-1}v$로 두고 $\|\alpha(\theta)\|_2=\lambda$가 되는 $\theta$를 찾는다. $\alpha(0)=-u$의 노름이 $\lambda$보다 크고 $\theta\ge0$에서 노름이 단조 감소하므로, 해는 양수 쪽에 있고 이분 탐색으로 찾을 수 있다.

탐색 구간의 두 끝은 논문 안에서 표기가 갈린다. 5.3절 본문의 문장은 $\theta_{\max}$에 $\sigma_{\max}(H)$를, $\theta_{\min}$에 $\sigma_{\min}(H)$를 쓰고, Figure 4의 의사코드는 둘을 반대로 짝짓는다. 어느 쪽을 쓸지는 고유값으로 확인할 수 있다. $H^{-1}+\theta I$의 고유값은 $1/\sigma_{\max}(H)+\theta$ 이상 $1/\sigma_{\min}(H)+\theta$ 이하이고, 역행렬을 취하면 순서가 뒤집힌다.

$$
\left(\frac{1}{\sigma_{\min}(H)}+\theta\right)^{-1}\|v\|_2\le\|\alpha(\theta)\|_2\le\left(\frac{1}{\sigma_{\max}(H)}+\theta\right)^{-1}\|v\|_2
$$

오른쪽 상한이 $\lambda$ 이하가 되는 경계가 위쪽 끝이고, 왼쪽 하한이 $\lambda$ 이상으로 유지되는 경계가 아래쪽 끝이다.

$$
\theta_{\max}=\frac{\|v\|_2}{\lambda}-\frac{1}{\sigma_{\max}(H)},\qquad
\theta_{\min}=\frac{\|v\|_2}{\lambda}-\frac{1}{\sigma_{\min}(H)}
$$

이 결과는 본문 문장의 짝과 같다. 다만 본문에 인쇄된 노름 부등식은 $\sigma_{\max}$와 $\sigma_{\min}$의 자리가 위 유도와 반대여서, 그 식에서 출발하면 Figure 4의 짝이 나온다.

> $1/\sigma_{\min}(H)\ge1/\sigma_{\max}(H)$이므로 Figure 4의 짝을 그대로 옮기면 $\theta_{\max}\le\theta_{\min}$이 되어 반복문이 한 번도 실행되지 않는다. 구현할 때는 위에서 유도한 구간을 쓰되 $\theta_{\min}$이 음수이면 0으로 올리고, 종료 후 $\|\alpha(\theta)\|_2\approx\lambda$인지 확인한다.
{: .prompt-warning }

## RCV1의 희소 특징과 MNIST의 조밀한 커널에서 갈린 순위

실험은 모두 대각 버전을 쓰고 한 번에 예제 하나로 갱신한다. RCV1, MNIST, 인구조사 실험은 훈련 데이터를 한 번 통과한 예측기를 평가한다. ImageNet 실험은 데이터를 한 번 훑는 방식이 아니라, 클래스마다 이미지 쌍을 무작위로 뽑아 정해진 횟수만큼 갱신한 순위 모델을 평가한다. 보폭 매개변수는 데이터셋에 따라 교차 검증이나 앞쪽 훈련 예제로 골랐다.

비교 대상은 비적응 RDA와 FOBOS(표의 FB), 비적응 온라인 방법인 Passive-Aggressive(PA), 2차 정보를 유지하는 AROW다.

### 텍스트 분류: 오류율과 희소성이 함께 움직이지 않는 FOBOS

Reuters RCV1은 약 80만 건의 기사이고, 0/1 바이그램 특징이 약 200만 차원이다. 대부분의 예제는 0이 아닌 특징이 5000개보다 적다. 아래 표는 힌지 손실로 네 상위 범주의 이진 분류기를 학습한 결과다. 데이터의 25%를 테스트로 떼어 낸 실험 네 번의 평균이며, 괄호는 0이 아닌 가중치의 비율이다. RDA와 FOBOS 계열은 같은 $\ell_1$ 계수를 쓰고, 이 계수는 RDA의 비율이 약 10%가 되도록 골랐다.

| 범주 | RDA | FB | AdaGrad-RDA | AdaGrad-FB | PA | AROW |
|---|---:|---:|---:|---:|---:|---:|
| ECAT | .051 (.099) | .058 (.194) | .044 (.086) | .044 (.238) | .059 | .049 |
| CCAT | .064 (.123) | .111 (.226) | .053 (.105) | .053 (.276) | .107 | .061 |
| GCAT | .046 (.092) | .056 (.183) | .040 (.080) | .040 (.225) | .066 | .044 |
| MCAT | .037 (.074) | .056 (.146) | .035 (.063) | .034 (.176) | .053 | .039 |

AdaGrad의 두 변형은 네 범주 모두에서 나머지 방법보다 오류율이 낮다. 희소성은 기반 알고리즘에 따라 다르게 움직인다. RDA는 적응을 넣으면 오류율과 0이 아닌 비율이 함께 내려가지만, FOBOS는 오류율이 내려가는 대신 비율이 올라간다. CCAT에서 FB의 .111 (.226)이 AdaGrad-FB에서 .053 (.276)이 된 것이 그 예다.

논문은 AROW와 AdaGrad를 적응형으로 묶고, 적응형의 테스트 오류율이 비적응형보다 훨씬 낮다고 정리한다. AdaGrad는 네 범주 모두에서 이 서술에 맞지만, MCAT에서는 비적응 RDA가 .037로 AROW의 .039보다 낮다.

$\lambda$를 $10^{-8}$에서 $10^{-1}$까지 바꿔 보면 희소성의 대가가 드러난다. 정규화가 강하면 예측기가 지나치게 비어 오류율이 높고, 0이 아닌 계수가 1%를 넘으면 AdaGrad-RDA의 성능이 조밀한 AROW와 같은 수준에 이른다.

![RCV1 네 범주에서 0이 아닌 가중치 비율에 따른 AdaGrad의 테스트 오류율과 AROW 기준선](/assets/img/posts/adaptive-subgradient-methods-for-online-learning/figure7.png){: w="700" }
_그림 7. ECAT, CCAT, GCAT, MCAT에서 0이 아닌 가중치 비율에 따른 테스트 오류율. 가로선은 조밀한 예측기를 내는 AROW다._

### 이미지 순위: 평균 정밀도와 상위 k 정밀도의 순위가 다르다

ImageNet 실험은 명사 15,000개마다 순위 모델을 따로 학습한다. 특징은 이미지 패치에서 만든 10,000차원 벡터다. 매 스텝 해당 클래스의 양성 이미지 하나와 훈련 집합의 이미지 하나를 무작위로 뽑아 순위 힌지 손실로 갱신하고, 이를 클래스마다 100,000번 반복한다. 평가에서는 클래스별 양성 이미지에 하나당 10개꼴로 음성 이미지를 섞어 순위를 매긴다.

| 알고리즘 | 평균 정밀도 | P@1 | P@3 | P@5 | P@10 | 0이 아닌 비율 |
|---|---:|---:|---:|---:|---:|---:|
| AdaGrad RDA | 0.6022 | 0.8502 | 0.8307 | 0.8130 | 0.7811 | 0.7267 |
| AROW | 0.5813 | 0.8597 | 0.8369 | 0.8165 | 0.7816 | 1.0000 |
| PA | 0.5581 | 0.8455 | 0.8184 | 0.7957 | 0.7576 | 1.0000 |
| RDA | 0.5042 | 0.7496 | 0.7185 | 0.6950 | 0.6545 | 0.8996 |

평균 정밀도는 AdaGrad RDA가 가장 높지만 상위 10개까지의 정밀도는 AROW가 높다. P@1에서 0.8597과 0.8502였던 두 값은 P@10에서 0.7816과 0.7811로 좁혀지고, 논문은 $k$가 더 커지면 AdaGrad가 앞선다고 설명한다. 최상위 몇 개만 쓰는 검색이라면 이 표에서는 AROW가 유리하다.

### MNIST: 특징이 희소하지 않을 때

MNIST 실험은 약 3000개의 지지 이미지로 만든 가우시안 커널 특징 위에서 클래스별 가중치를 학습하며, 전체 차원은 30,000이다. 앞의 실험과 달리 특징이 희소하지 않다. 저자들은 알려진 다중 클래스 AROW가 없다는 이유로 AROW를 비교에서 뺐다. 비율은 0이 아닌 행의 비율이고, $\lambda$는 $\ell_1/\ell_2$ 정규화 계수다.

| 방법 | 테스트 오류율 | 0이 아닌 비율 |
|---|---:|---:|
| PA | 0.062 | 1.000 |
| Ada-RDA | 0.066 | 1.000 |
| RDA | 0.108 | 1.000 |
| Ada-RDA, $\lambda=5\cdot10^{-4}$ | 0.100 | 0.569 |
| RDA, $\lambda=5\cdot10^{-4}$ | 0.138 | 0.878 |
| Ada-RDA, $\lambda=10^{-3}$ | 0.137 | 0.144 |
| RDA, $\lambda=10^{-3}$ | 0.192 | 0.532 |

오류율이 가장 낮은 것은 비적응 방법인 PA다. 적응의 효과는 같은 RDA끼리 비교할 때 보인다. 정규화가 없을 때 오류율은 0.108에서 0.066으로 내려가고, 두 $\lambda$에서도 적응 버전이 오류율과 0이 아닌 행의 비율 모두 낮다. 행을 비우는 데는 비용이 들어서, Ada-RDA의 비율을 1.000에서 0.144로 줄이면 오류율은 0.066에서 0.137로 오른다. 학습 도중의 누적 오분류 수도 PA, Ada-RDA, RDA 순으로 적다.

![MNIST에서 본 예제 수에 따른 PA, RDA, 적응 RDA의 누적 오분류 수](/assets/img/posts/adaptive-subgradient-methods-for-online-learning/figure5.png){: w="700" }
_그림 5. MNIST 온라인 학습 중의 누적 오분류 수. 가로축은 학습기가 본 예제 수이며 단위는 1만 개다. L1/L2는 혼합 노름 정규화를 넣은 버전이다._

### 인구조사 소득 예측: 희소한 해의 비용

UCI KDD 인구조사 데이터는 40개 변수를 구간화하고 곱해 만든 4001차원 0/1 특징으로 소득이 5만 달러를 넘는지 예측한다. 훈련 예제는 199,523개, 테스트 예제는 99,762개이며, 훈련 데이터를 섞어 열 번 반복했다. 훈련 데이터 전체를 쓴 오류율은 AROW 0.044, Ada-RDA 0.047, PA 0.048, RDA 0.050 순이다. $\ell_1$을 넣은 Ada-RDA는 0이 아닌 가중치 비율 0.037로 오류율 0.049를 얻어, $\ell_1$ RDA의 0.051(비율 0.050)보다 낫지만 조밀한 PA의 0.048에는 조금 못 미친다.

## 상자를 벗어난 영역, 비볼록 손실, 줄어들기만 하는 보폭

대각 버전의 보장은 영역의 모양에 묶여 있다. 경계가 $\|x^*-x_t\|_\infty$로 표현되므로 상자에 가까운 영역과 조밀한 최적해에서 유리하다. McMahan과 Streeter의 동시기 결과에 따르면, $\mathcal{X}$가 반지름 $R$인 $\ell_\infty$ 공에 들어가고 반지름 $r$인 $\ell_\infty$ 공을 포함할 때 이 경계는 사후에 고른 최선의 대각 근접 행렬이 내는 후회의 $\sqrt{2}\,R/r$배 이내다. $\ell_p$ 공에서는 $R/r=d^{1/p}$이므로 $p$가 작을수록 최적성 보장이 약해진다.

이론은 $f_t$와 $\varphi$가 볼록이라고 가정하고, 실험도 선형 예측기와 고정된 커널 특징 위의 예측기에 한정된다. 신경망 같은 비볼록 손실에 대한 보장은 이 정리들에서 나오지 않는다.

누적 방식에도 이유가 있다. 식 (14)의 망원합은 $s_{t+1}\succeq s_t$를 쓰고, Proposition 2와 3은 $\psi_t$가 줄지 않는다고 가정한다. 이 조건 때문에 미러 디센트의 좌표별 유효 보폭 $\eta/H_{t,ii}$는 커지지 않는다. 오래된 기울기를 잊도록 누적식을 바꾸면 보폭을 회복할 수는 있지만, 위의 증명은 그대로 적용되지 않는다.

저자들은 전체 외적 행렬이 대각 근사보다 실제 성능을 높이는지는 아직 시험하지 않았다고 밝힌다. 열린 문제로는 전체 행렬을 효율적으로 쓰는 방법, 상대 엔트로피 같은 비유클리드 근접 함수의 사용 가능성, $f_t$나 $\varphi$가 강볼록인 경우의 분석을 든다.
