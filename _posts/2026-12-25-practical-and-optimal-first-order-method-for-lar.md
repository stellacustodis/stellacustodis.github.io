---
title: "A Practical and Optimal First-Order Method for Large-Scale Convex Quadratic Programming"
seo_title: "PDQP 논문 리뷰: 행렬 분해 없이 푸는 대규모 볼록 QP"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/practical-and-optimal-first-order-method-for-lar/
categories:
  - AI
  - Paper Review
tags: [paper-review, convex-optimization, quadratic-programming, primal-dual, gpu]
description: "행렬 인수분해 없이 볼록 QP를 푸는 rAPDHG의 재시작·가속 구조와 선형 수렴 증명을 따라가고, Julia 솔버 PDQP.jl의 벤치마크 결과를 문제 크기와 정밀도별로 정리한다."
paper:
  authors: "Haihao Lu, Jinwen Yang"
  venue: "Mathematical Programming 2026"
  institutions: ["MIT", "University of Chicago"]
  arxiv: "https://arxiv.org/abs/2311.07710"
  code: "https://github.com/jinwen-yang/PDQP.jl"
---

이 논문은 볼록 이차계획법(convex quadratic programming, QP)을 행렬 인수분해 없이 푸는 1차 방법 rAPDHG(restarted accelerated primal-dual hybrid gradient)를 제안한다. 가속 PDHG를 일정 횟수 돌린 뒤 평균점에서 다시 시작하면 선형 수렴하고, 그 속도가 span-respecting 1차 원시-쌍대 방법의 하한과 $\lVert Q \rVert/\lVert A \rVert$ 항을 제외하고 맞는다는 것이 이론의 중심이다. 저자들은 이 알고리즘에 실용적 휴리스틱을 더한 Julia 솔버 PDQP.jl을 만들어 SCS, OSQP, Gurobi와 비교했다.

## 인수분해를 버려도 재시작 PDHG로는 부족한 이유

대상 문제는 다음과 같다.

$$
\min_{x \in \mathbb{R}^n} \ \frac{1}{2} x^T Q x + c^T x \quad \text{s.t.} \ Ax \le b \tag{1}
$$

여기서 $Q \in \mathbb{R}^{n \times n}$는 양의 준정부호, $A \in \mathbb{R}^{m \times n}$, $b \in \mathbb{R}^m$, $c \in \mathbb{R}^n$이다. 단체법(simplex)과 내부점법(interior-point method)의 병목은 선형계를 풀기 위한 행렬 인수분해다. 인수분해는 본질적으로 순차적이어서 대규모 병렬화가 어렵고, $Q$와 $A$가 희소해도 인수는 훨씬 조밀해져 메모리를 많이 쓴다. ADMM 기반 솔버인 SCS와 OSQP도 직접법에서는 인수분해 하나를 저장해 재사용한다. 켤레기울기법으로 선형계를 푸는 간접법은 인수분해를 피하지만, 논문에 따르면 반복마다 보통 20회 이상의 켤레기울기 스텝이 든다.

행렬-벡터 곱만 쓰는 1차 방법은 이 병목을 피한다. LP에서는 재시작 PDHG를 기반으로 한 PDLP가 이 방향의 선례다. $\lbrace x : Ax \le b \rbrace$로의 투영은 어렵기 때문에 (1)을 안장점 문제로 바꾸면 투영은 $y \ge 0$에만 남는다.

$$
\min_x \max_{y \ge 0} \ \mathcal{L}(x, y) := \frac{1}{2} x^T Q x + c^T x + y^T A x - b^T y \tag{2}
$$

재시작 PDHG는 (2)에도 적용할 수 있지만 최적 속도가 나오지 않는다. 제약이 없는 QP에서 재시작 PDHG는 재시작 경사하강법이 되고, 이는 이차함수 최소화의 최적 알고리즘이 아니다. 저자들은 원시 공간을 $\ker(Q)$와 $\mathrm{range}(Q)$로 나누어 설명한다. $\ker(Q)$ 방향에서 문제는 사실상 LP이므로 재시작 PDHG가 최적이고, $\mathrm{range}(Q)$ 방향은 이차 문제이므로 모멘텀이 필요하다. rAPDHG는 재시작과 가속을 결합해 두 방향을 함께 처리한다.

## 가속 PDHG 내부 루프와 평균점 재시작

외부 반복을 $n$, 내부 반복을 $k = 0, \dots, K-1$로 쓴다. 외부 인덱스를 생략하면 내부 반복은 다음 순서로 진행된다.

$$
\begin{aligned}
x^{md}_k &= (1 - \beta_k^{-1})\bar{x}_k + \beta_k^{-1} x_k \\
y_{k+1} &= \mathrm{proj}_{\mathbb{R}_+^m}\left\{y_k + \tau_k\left(A(\theta_k(x_k - x_{k-1}) + x_k) - b\right)\right\} \\
x_{k+1} &= x_k - \eta_k\left(Q x^{md}_k + c + A^T y_{k+1}\right) \\
\bar{x}_{k+1} &= (1 - \beta_k^{-1})\bar{x}_k + \beta_k^{-1} x_{k+1} \\
\bar{y}_{k+1} &= (1 - \beta_k^{-1})\bar{y}_k + \beta_k^{-1} y_{k+1}
\end{aligned}
$$

$K$번 반복한 뒤 평균점 $(\bar{x}_K, \bar{y}_K)$를 다음 외부 반복의 시작점으로 삼는다. 이차항의 기울기를 현재점 $x_k$ 대신 평균과 섞은 $x^{md}_k$에서 계산하는 부분이 가속에 해당하고, 쌍대 갱신에 들어가는 외삽 $\theta_k(x_k - x_{k-1}) + x_k$는 표준 PDHG의 구조다. 정리에서 쓰는 계수는 다음과 같다.

$$
\beta_k = \frac{k+2}{2}, \quad \theta_k = \frac{k}{k+1}, \quad \eta_k = \frac{k+1}{2(\lVert Q \rVert + K \lVert A \rVert)}, \quad \tau_k = \frac{k+1}{2K\lVert A \rVert} \tag{4}
$$

$\eta_k$는 원시 스텝, $\tau_k$는 쌍대 스텝이며 둘 다 내부 반복이 진행될수록 선형으로 커진다. 식 (4)에서 $\lVert Q \rVert$가 $K\lVert A \rVert$보다 훨씬 크면 $\eta_k \approx (k+1)/(2\lVert Q \rVert)$가 되어 이차항의 곡률이 원시 스텝을 정한다. 반대로 $Q = 0$이면 $\eta_k = \tau_k$가 되어 $\lVert A \rVert$만 남는다.

같은 정의를 계산 순서로 풀어쓴 최소 구현은 다음과 같다. 수렴 판정 대신 외부 반복 횟수를 고정했고, 시작점은 논문 실험과 같이 영벡터로 두었다.

```python
import numpy as np

def rapdhg(Q, A, b, c, K, norm_Q, norm_A, n_outer):
    # Q: (n, n), A: (m, n), b: (m,), c: (n,)
    m, n = A.shape
    x0, y0 = np.zeros(n), np.zeros(m)

    for _ in range(n_outer):
        x_prev, x, y = x0, x0, y0
        x_bar, y_bar = x0, y0

        for k in range(K):
            beta = (k + 2) / 2
            theta = k / (k + 1)
            eta = (k + 1) / (2 * (norm_Q + K * norm_A))  # primal step
            tau = (k + 1) / (2 * K * norm_A)             # dual step

            x_md = (1 - 1 / beta) * x_bar + x / beta
            x_ext = x + theta * (x - x_prev)

            y_new = np.maximum(y + tau * (A @ x_ext - b), 0.0)   # (m,)
            x_new = x - eta * (Q @ x_md + c + A.T @ y_new)       # (n,)

            x_bar = (1 - 1 / beta) * x_bar + x_new / beta
            y_bar = (1 - 1 / beta) * y_bar + y_new / beta
            x_prev, x, y = x, x_new, y_new

        x0, y0 = x_bar, y_bar  # restart from the average

    return x0, y0
```

내부 반복 한 번에 필요한 행렬 연산은 $A$, $A^T$, $Q$와의 곱 각각 한 번이다. 코드로 옮길 때 결과를 바꾸기 쉬운 지점은 세 곳이다.

- 원시 갱신은 새 쌍대 변수 $y_{k+1}$을 쓴다. $y_k$를 쓰면 다른 알고리즘이 된다.
- $\theta_0 = 0$, $\beta_0 = 1$이므로 재시작 직후에는 외삽과 평균의 이력이 모두 사라진다. 외부 반복을 넘어 `x_prev`나 `k`를 유지하면 정리의 설정에서 벗어난다.
- $\eta_k$와 $\tau_k$의 분모에 $K$가 들어 있다. 내부 루프 길이를 실행 중에 바꾸면 이미 사용한 스텝 크기가 식 (4)와 맞지 않는다.

## 부선형 상한이 재시작마다 $e^{-1}$ 수축으로 바뀌는 과정

원시-쌍대 쌍을 $z = (x, y)$, 최적해 집합을 $\mathcal{Z}^\ast$로 쓴다. 분석의 출발점은 두 점 사이의 라그랑지안 차이다.

$$
Q(z, \hat{z}) := \mathcal{L}(x, \hat{y}) - \mathcal{L}(\hat{x}, y)
$$

인자가 둘인 $Q(z, \hat{z})$는 논문의 표기로, 목적 행렬 $Q$와 다른 함수다.

**내부 루프의 상한.** 가속 PDHG의 기존 보조정리(Lemma 1)는 $\hat{z}$까지의 거리 차를 가중합한 상한을 준다. 가중치 $\gamma_k$는 $\gamma_k = \theta_k^{-1}\gamma_{k-1}$로 정의된다. 식 (4)의 계수는 $\theta_{k+1} = \eta_k/\eta_{k+1} = \tau_k/\tau_{k+1}$을 만족하므로 $\gamma_i/\eta_i$와 $\gamma_i/\tau_i$가 $i$에 무관한 상수가 되고, 합의 중간 항이 모두 소거된다. 남는 교차항은 다음과 같이 나눈다.

$$
-\langle A(x_{k+1} - x_k), \hat{y} - y_{k+1} \rangle \le \frac{\tau_k \lVert A \rVert^2}{2}\lVert x_{k+1} - x_k \rVert^2 + \frac{1}{2\tau_k}\lVert \hat{y} - y_{k+1} \rVert^2
$$

둘째 항은 소거 뒤 남아 있던 $-\frac{1}{2\tau_k}\lVert \hat{y} - y_{k+1} \rVert^2$와 상쇄된다. 첫째 항은 Lemma 1의 스텝 크기 조건 $\frac{1}{\eta_k} - \frac{\lVert Q \rVert}{\beta_k} - 4\lVert A \rVert^2 \tau_k \ge 0$이 흡수하며, 이 단계에서 실제로 쓰이는 것은 $\lVert A \rVert^2\tau_k$의 계수가 1인 더 약한 부등식이다. 원시 스텝을 $\lVert Q \rVert$만 보고 키우면 이 조건이 깨질 수 있으므로, $\eta_k$의 분모에는 $K\lVert A \rVert$가 함께 들어간다. 마지막으로 $k = K-1$을 대입하면 Lemma 2의 결과가 나온다.

$$
Q(\bar{z}_K, \hat{z}) \le 8\left(\frac{\lVert Q \rVert}{K^2} + \frac{\lVert A \rVert}{K}\right)\lVert z_0 - \hat{z} \rVert^2
$$

$\lVert Q \rVert$ 항은 가속 덕분에 $1/K^2$로, 쌍선형 결합에서 오는 $\lVert A \rVert$ 항은 $1/K$로 줄어든다.

**거리로 되돌리는 척도.** 이 상한만으로는 부선형 수렴이다. 재시작으로 선형 수렴을 얻으려면 gap이 작을 때 최적해까지의 거리도 작다는 역방향 부등식이 필요하다. 일반적인 duality gap은 제약 집합이 유계가 아니면 무한대가 될 수 있고, LP 분석에 쓰인 normalized duality gap은 QP의 이차항 때문에 더 이상 sharp하지 않다. 논문은 거리 벌점을 넣은 평활화 쌍대 간극(smoothed duality gap)을 가져온다.

$$
G_\xi(z; \dot{z}) := \max_{\hat{z} \in \mathcal{Z}} \left\{ Q(z, \hat{z}) - \frac{\xi}{2}\lVert \hat{z} - \dot{z} \rVert^2 \right\}
$$

벌점 $\frac{\xi}{2}\lVert \hat{z} - \dot{z} \rVert^2$가 최댓값을 유한하게 만든다. QP에서는 이 값이 유계 집합 위에서 이차 성장(quadratic growth) 조건 $G_\xi(z; z^\ast) \ge \alpha_\xi \mathrm{dist}^2(z, \mathcal{Z}^\ast)$를 만족한다.

Lemma 2의 상한에서 벌점을 빼고 $\hat{z}$에 대해 최대화하려면 벌점의 곡률이 상한의 곡률보다 커야 한다. $K \ge \max\left\lbrace\sqrt{64\lVert Q \rVert/\xi},\ 64\lVert A \rVert/\xi\right\rbrace$가 이를 보장하며, 이때 Lemma 3은 $G_\xi(\bar{z}_K; \dot{z}) \le 16\left(\frac{\lVert Q \rVert}{K^2} + \frac{\lVert A \rVert}{K}\right)\lVert z_0 - \dot{z} \rVert^2$를 준다. Lemma 3의 증명에는 좌변의 벌점 계수를 $\xi$로 적은 식이 있지만, 우변은 $\frac{\xi}{2}$로 계산되어 있어 정의대로 $\frac{\xi}{2}$를 써도 같은 상한이 성립한다.

**한 번의 재시작.** $z^\ast$를 $z^{n,0}$에서 가장 가까운 최적해로 잡고 두 부등식을 이으면 다음과 같다.

$$
\mathrm{dist}^2(z^{n+1,0}, \mathcal{Z}^\ast) \le \frac{1}{\alpha_\xi} G_\xi(z^{n+1,0}; z^\ast) \le \frac{16}{\alpha_\xi}\left(\frac{\lVert Q \rVert}{K^2} + \frac{\lVert A \rVert}{K}\right)\mathrm{dist}^2(z^{n,0}, \mathcal{Z}^\ast) \le \frac{1}{e^2}\mathrm{dist}^2(z^{n,0}, \mathcal{Z}^\ast)
$$

마지막 부등식이 성립하도록 $K$를 고른 것이 Theorem 1의 조건이다.

$$
K \ge \max \left\{ \sqrt{\frac{32e^2\lVert Q \rVert}{\alpha_\xi}},\ \frac{32e^2\lVert A \rVert}{\alpha_\xi},\ \sqrt{\frac{64\lVert Q \rVert}{\xi}},\ \frac{64\lVert A \rVert}{\xi},\ \frac{\lVert Q \rVert}{\lVert A \rVert} \right\}
$$

앞의 두 항은 수축률을, 다음 두 항은 Lemma 3의 최대화를 담당한다. 마지막 항 $\lVert Q \rVert/\lVert A \rVert$는 반복점이 멀리 달아나지 않는다는 유계성 증명에 쓰인다. 이차 성장은 유계 집합에서만 보장되므로 유계성이 필요하다. 논문은 재시작 사이의 이동 거리를 $3\,\mathrm{dist}(z^{t,0}, \mathcal{Z}^\ast)$로 누르고 등비급수로 합쳐, 모든 $z^{n,0}$이 반지름 $\frac{3}{1-1/e}\mathrm{dist}(z^{0,0}, \mathcal{Z}^\ast)$인 공 안에 머문다는 것을 귀납법으로 보인다.

결론은 $\mathrm{dist}(z^{n,0}, \mathcal{Z}^\ast) \le e^{-n}\mathrm{dist}(z^{0,0}, \mathcal{Z}^\ast)$이고, $\epsilon$ 거리까지의 총 반복 수는 다음과 같다.

$$
\mathcal{O} \left( \max \left\{ \sqrt{\frac{\lVert Q \rVert}{\alpha_\xi}}, \frac{\lVert A \rVert}{\alpha_\xi}, \sqrt{\frac{\lVert Q \rVert}{\xi}}, \frac{\lVert A \rVert}{\xi}, \frac{\lVert Q \rVert}{\lVert A \rVert} \right\} \log \frac{\mathrm{dist}(z^{0,0}, \mathcal{Z}^\ast)}{\epsilon} \right)
$$

$\xi$는 알고리즘의 갱신식에 나타나지 않고 $K$의 선택에만 영향을 준다. $\alpha_\xi$와 $\xi$로 나눈 항을 보면 $\lVert Q \rVert$에는 제곱근이 붙고 $\lVert A \rVert$에는 붙지 않는다. 첫 절에서 나눈 이차 방향과 선형 방향의 차이가 복잡도에 나타난 것으로 해석할 수 있다.

## KKT 잔차의 sharpness로 읽는 성장 상수 $\alpha_\xi$

$\alpha_\xi$는 추상적인 상수여서 어떤 QP가 어려운지 바로 알려 주지 않는다. 논문은 이를 KKT 조건의 잔차와 연결한다. 상보성 조건 $y_i(b - Ax)_i = 0$은 이차식이라 다루기 불편하므로, 동치인 고정점 조건 $y - [y - \eta(b - Ax)]_+ = 0$으로 바꾼다. 여기에 $\eta = 1/\xi$를 넣고 쌍대 잔차에 가중치를 준 것이 척도화된 KKT 잔차다.

$$
F_\xi(z) = \begin{pmatrix} [Ax - b]_+ \\ \left( I + \frac{1}{\xi} Q \right)^{-1/2} (Qx + c + A^T y) \\ y - \left[ y - \frac{1}{\xi}(b - Ax) \right]_+ \end{pmatrix}
$$

$F_\xi(z) = 0$은 $z$가 최적이라는 것과 같다. 각 성분이 $z$의 조각별 선형 함수이므로, $\lVert z \rVert \le R$에서 $\gamma_\xi \mathrm{dist}(z, \mathcal{Z}^\ast) \le \lVert F_\xi(z) \rVert$를 만족하는 $\gamma_\xi > 0$가 존재한다(식 (9)). 가중치 $(I + \frac{1}{\xi}Q)^{-1}$은 평활화 쌍대 간극을 $\hat{x}$에 대해 최대화할 때 생긴다. 목적함수의 이차항과 벌점의 이차항이 합쳐져 최댓값이 이 역행렬로 가중된 노름으로 표현되기 때문이다.

Theorem 2는 같은 범위 $\lVert z \rVert \le R$에서 두 상수를 다음 식으로 잇는다.

$$
\frac{\gamma_\xi^2}{4\xi + 2\lVert Q \rVert + 3/\xi}\, \mathrm{dist}^2(z, \mathcal{Z}^\ast) \le G_\xi(z; z^\ast)
$$

증명은 간극을 $G_\xi((x,y); z^\ast) = G_\xi((x, y^\ast); z^\ast) + G_\xi((x^\ast, y); z^\ast)$로 분리하는 데서 시작한다. 이후 $(x, y^\ast)$와 $(x^\ast, y)$ 각각의 KKT 잔차 제곱을 $G_\xi(z; z^\ast)$의 상수배로 누른다(Lemma 7).

| 잔차 | 평가점 | $G_\xi(z; z^\ast)$에 곱하는 계수 |
|---|---|---|
| 원시 실행가능성 | $(x, y^\ast)$ | $2\xi$ |
| 쌍대 실행가능성 | $(x, y^\ast)$ | $2\lVert Q \rVert$ |
| 상보성 | $(x, y^\ast)$ | $2/\xi$ |
| 쌍대 실행가능성(가중 노름) | $(x^\ast, y)$ | $2\xi$ |
| 상보성 | $(x^\ast, y)$ | $1/\xi$ |

계수를 모두 더한 값이 Theorem 2의 분모다. $\xi$를 키우면 실행가능성 쪽 계수가, 줄이면 상보성 쪽 계수가 커진다. 분자의 $\gamma_\xi$도 $\xi$에 따라 달라지므로 $\xi$의 유불리는 분자와 분모를 함께 보아야 정해진다.

Theorem 1과 합치면 rAPDHG의 수렴 속도는 최적해 집합에서 멀어질 때 KKT 잔차가 얼마나 가파르게 커지는지에 따라 정해진다. $\gamma_\xi$가 작은 문제, 즉 잔차는 작은데 최적해까지는 먼 문제에서 필요한 $K$가 커진다.

이 절에 쓰인 식의 유도는 [라그랑주 쌍대와 KKT 조건](/posts/math-convex-duality/)에서 다룬다.

## 쌍선형 게임과 강볼록 이차식으로 만든 하한

비교 대상은 span-respecting 알고리즘이다. $x^k$와 $y^k$가 초기점에 지금까지 계산한 $\nabla_x \mathcal{L}$, $\nabla_y \mathcal{L}$의 선형결합을 더한 공간 안에 있는 방법을 말하며, PDHG, extra-gradient, gradient descent-ascent가 여기에 속한다. Theorem 3은 두 개의 최악 사례를 따로 제시한다.

$$
\Omega\left( \min_{\xi > 0} \left\{ \max \left\{ \frac{\lVert A \rVert}{\alpha_\xi}, \frac{\lVert A \rVert}{\xi} \right\} \right\} \log \frac{1}{\epsilon} \right) \tag{22}
$$

$$
\Omega \left( \min_{\xi > 0} \left\{ \max \left\{ \sqrt{\frac{\lVert Q \rVert}{\alpha_\xi}}, \sqrt{\frac{\lVert Q \rVert}{\xi}} \right\} \right\} \log \frac{1}{\epsilon} \right) \tag{23}
$$

식 (22)의 사례는 이차항이 없는 쌍선형 게임이다. 이때 $\alpha_\xi = \sigma_{\min}^+(A)^2/(2\xi)$이고, $\sigma_{\min}^+(A)$는 $A$의 가장 작은 양의 특잇값이다. 이 값을 대입하면 두 항은 $2\xi\lVert A \rVert/\sigma_{\min}^+(A)^2$와 $\lVert A \rVert/\xi$가 되고, $\xi = \sigma_{\min}^+(A)/\sqrt{2}$에서 균형을 이룬다. 결과는 $\lVert A \rVert/\sigma_{\min}^+(A)$에 비례하며, 기존에 알려진 쌍선형 게임의 하한과 일치한다.

식 (23)의 사례는 Nesterov의 강볼록 이차함수 최악 사례에 좌표 하나를 덧붙인 문제다. 강볼록 상수를 $\mu$라 하면 $\alpha_\xi = \min\lbrace\mu^2/(2\xi), \mu/2\rbrace$이다. $\xi = \mu$로 두면 두 항이 모두 $\sqrt{\lVert Q \rVert/\mu}$의 상수배가 되어 가속 방법의 하한과 맞는다.

두 하한을 Theorem 1의 상한과 비교하면 $\lVert Q \rVert/\lVert A \rVert$ 항만 추가로 남는다. 저자들은 이 항이 노름의 변환에서 생기며 제약이나 목적함수의 척도를 조정해 줄일 수 있다고 설명한다. 결론 절에는 어떤 1차 방법도 더 빠를 수 없다는 표현이 있지만, 증명된 범위는 span-respecting 방법이다. 또한 이 부류의 정의와 두 최악 사례는 $y \ge 0$ 제약이 없는 안장점 문제를 대상으로 한다.

## Maros–Mészáros 134개에서 분리한 재시작과 모멘텀

첫 번째 실험은 가속과 재시작의 유무가 다른 네 알고리즘을 비교한다. 네 알고리즘 모두 대각 전처리로 척도를 조정한 문제를 영벡터에서 시작해 푼다. 종료 기준은 상대 원시 잔차, 쌍대 잔차, 원시-쌍대 간극의 최댓값인 relKKT이고, 반복 한도는 200000회다. SGM10은 이동량 10을 쓴 반복 횟수의 이동 기하평균(shifted geometric mean)이며, 풀지 못한 문제는 200000회로 계산한다. 재시작은 평균점의 relKKT가 외부 반복 시작점의 절반 이하가 될 때 실행하는 적응형 방식을 썼다.

| 알고리즘 | 해결 수 ($10^{-3}$) | SGM10 ($10^{-3}$) | 해결 수 ($10^{-6}$) | SGM10 ($10^{-6}$) |
|---|---:|---:|---:|---:|
| rAPDHG | 96 | 3535.26 | 69 | 12803.94 |
| 재시작 PDHG | 89 | 6333.12 | 58 | 22136.86 |
| 가속 PDHG | 86 | 7189.47 | 33 | 91482.46 |
| PDHG | 44 | 74611.79 | 1 | 177231.76 |

$10^{-3}$에서는 재시작만 쓴 방법과 가속만 쓴 방법의 차이가 크지 않다. $10^{-6}$으로 가면 가속만 쓴 방법은 33개, 재시작만 쓴 방법은 58개를 풀어 격차가 벌어진다. 재시작이 없는 방법은 부선형으로, 재시작한 방법은 선형으로 수렴한다는 분석과 방향이 같다. 재시작이 있는 상태에서 가속을 더하면 두 정밀도 모두에서 SGM10이 줄고 해결 수가 늘어난다.

![세 QP 인스턴스에서 네 알고리즘의 상대 KKT 오차와 재시작 주기별 수렴 비교](/assets/img/posts/practical-and-optimal-first-order-method-for-lar/figure1.jpg){: w="800" }
_그림 1. DUAL3, PRIMALC5, QSCSD1에서의 수렴. 가로축은 반복 수, 세로축은 로그 눈금의 상대 KKT 오차이고, 범례의 APD는 가속 PDHG다. 윗줄은 네 알고리즘을, 아랫줄은 rAPDHG의 고정 주기 재시작과 적응형 재시작을 비교한다._

고정 주기는 $\lbrace 10, 100, 1000 \rbrace$에서 골랐다. 이론대로 $K$를 정하려면 $\alpha_\xi$를 추정해야 하므로 실제로는 여러 주기를 돌려 보는 탐색이 필요하다. 그림 1의 세 문제에서 적응형 재시작의 반복 수는 가장 좋은 고정 주기와 비슷했고, 주기 탐색 비용은 들지 않는다.

## 정리가 보장하는 rAPDHG와 PDQP.jl이 실행하는 알고리즘

PDQP.jl은 rAPDHG에 대각 전처리, 적응형 재시작, 적응형 스텝 크기를 더한다. 저자들은 각 변경이 이론적 보장을 유지하는지도 구분해 밝힌다.

**대각 전처리는 보장을 유지한다.** 앞 절의 예비 실험과 같은 전처리로, $\tilde{A} = D_1 A D_2$, $\tilde{Q} = D_2 Q D_2$, $\tilde{b} = D_1 b$, $\tilde{c} = D_2 c$로 데이터를 바꾼다. $D_1$과 $D_2$는 Ruiz scaling 10회에 $\ell_2$ scaling과 Pock–Chambolle scaling을 이어서 얻는다. 데이터가 바뀐 QP에 rAPDHG를 적용하는 것과 같으므로 정리가 그대로 적용된다.

**적응형 재시작의 수렴은 추측으로 남아 있다.** 현재점과 평균점 중 relKKT가 작은 쪽을 재시작 후보 $z_c$로 두고, 다음 중 하나가 성립하면 재시작한다.

- 충분한 감소: 후보의 relKKT가 시작점의 relKKT에 $\beta_{\text{sufficient}} = 0.2$를 곱한 값 이하다.
- 필요한 감소와 정체: 후보의 relKKT가 시작점의 relKKT에 $\beta_{\text{necessary}} = 0.8$을 곱한 값 이하이고, 직전 후보보다 커졌다.
- 긴 내부 루프: $t \ge \beta_{\text{artificial}}\, k$이며 $\beta_{\text{artificial}} = 0.36$이다.

정리와 달리 재시작점이 평균점이 아닐 수 있다. 마지막 조건의 $k$를 논문은 현재 epoch의 반복 수로 설명하는데, 이를 내부 반복 $t$와 같은 양으로 읽으면 계수가 1보다 작아 조건이 항상 참이 된다. 구현할 때는 공개 코드에서 $k$가 세는 대상을 확인해야 한다. 저자들은 고정 주기의 결과를 바탕으로 수렴을 증명할 수 있으리라고 추측하지만 증명은 제시하지 않는다.

**적응형 스텝 크기에는 수렴 증명이 없다.** 원시 스텝을 $\eta/\omega$, 쌍대 스텝을 $\eta\omega$로 놓고, $\eta$로 전체 크기를, 원시 가중치(primal weight) $\omega$로 두 변수의 진행 균형을 조절한다. 내부 반복 $k$에서 쓰는 $\eta$는 다음과 같다.

$$
\eta^{n,k} =
\begin{cases}
\dfrac{1.98}{\frac{\lVert Q \rVert}{\omega} + \sqrt{4\lVert A \rVert^2 + \frac{\lVert Q \rVert^2}{\omega^2}}}, & k = 0 \\[2ex]
\min\left\{ \left(1 + \dfrac{1}{k}\right)\eta^{n,k-1},\ \dfrac{0.99(k+2)}{\frac{\lVert Q \rVert}{\omega} + \sqrt{\lVert A \rVert^2(k+2)^2 + \frac{\lVert Q \rVert^2}{\omega^2}}} \right\}, & k \ge 1
\end{cases}
$$

논문은 이 식의 유도를 싣지 않았지만, $\beta_k$와 $\theta_k$를 식 (4)와 같게 두면 두 후보를 앞의 분석에 나온 조건과 대응시킬 수 있다. Lemma 1은 $\theta_{k+1} \le \min\lbrace\eta_k/\eta_{k+1},\ \tau_k/\tau_{k+1}\rbrace$을 요구한다. 여기에 $\theta_k = k/(k+1)$을 넣으면 스텝은 직전 값에 $1 + 1/k$를 곱한 크기까지만 커질 수 있고, 이것이 첫째 후보다. 둘째 후보는 교차항을 흡수하던 약한 부등식 $\frac{1}{\eta_k} - \frac{\lVert Q \rVert}{\beta_k} - \lVert A \rVert^2\tau_k \ge 0$에서 나온다. 원시 스텝과 쌍대 스텝 자리에 $\eta/\omega$와 $\eta\omega$를, $\beta_k$에 $(k+2)/2$를 넣고 $\eta$에 대해 풀면 허용되는 최댓값은 둘째 후보에서 계수 0.99를 제외한 식이 된다.

식 (4)와 달리 이 스텝에는 $K$가 없다. 내부 루프 길이를 미리 정할 필요가 없으므로 적응형 재시작과 함께 쓸 수 있다. 대신 이 대응에서 드러나듯 Lemma 1이 가정한 계수 4의 조건보다 느슨한 기준을 따르므로 Theorem 1의 가정을 그대로 만족한다고 볼 수 없다.

$\omega$는 재시작할 때만 갱신하며, 직전 두 시작점 사이의 원시·쌍대 이동 거리의 비를 로그 공간에서 평활화 계수 0.2로 반영한다. 이 부분에서 논문은 원시 스텝을 $\tau$, 쌍대 스텝을 $\sigma$로 표기한다. 알고리즘 본문에서는 $\eta_k$가 원시, $\tau_k$가 쌍대 스텝이므로 두 부분을 함께 구현하면 $\tau$의 역할이 뒤바뀌기 쉽다.

## 문제 크기와 정밀도에 따라 뒤집히는 PDQP와 직접법의 순위

솔버 비교는 실행 시간으로 한다. 시간 한도는 3600초이고, SGM10에서 풀지 못한 문제는 3600초로 계산한다. GPU 솔버는 NVIDIA H100-PCIe-80GB, CPU 솔버는 160GB RAM의 Intel Xeon Gold 6248R에서 실행했다. OSQP는 원시-쌍대 간극을 검사하지 않으므로, 간극 조건을 만족할 때까지 허용오차를 절반씩 줄여 다시 풀고 마지막 실행만 집계했다.

다음은 표준 벤치마크의 $10^{-6}$ 결과로, 각 칸은 해결 수 / SGM10(초)이다. 마지막 열은 두 벤치마크에서 변수와 제약 수의 합이 10000을 넘는 문제만 모은 것이다.

| 솔버 | Maros–Mészáros (134) | QPLIB (33) | 크기 10000 초과 (50) |
|---|---:|---:|---:|
| PDQP (GPU) | 122 / 31.26 | 27 / 49.86 | 38 / 159.38 |
| PDQP (CPU) | 118 / 26.81 | 26 / 74.64 | 33 / 303.83 |
| SCS (GPU) | 108 / 108.47 | 23 / 245.59 | 29 / 603.93 |
| SCS (CPU, 간접법) | 113 / 64.63 | 22 / 275.27 | 28 / 771.07 |
| SCS (CPU, 직접법) | 126 / 16.86 | 26 / 67.81 | 38 / 153.10 |
| OSQP (CPU) | 110 / 44.03 | 22 / 138.97 | 36 / 250.47 |
| Gurobi (barrier) | 132 / 1.25 | 32 / 4.77 | 47 / 6.82 |

세 집합 모두에서 가장 많은 문제를 가장 빨리 푼 솔버는 인수분해를 쓰는 Gurobi다. 같은 행렬-벡터 곱 계열인 SCS 간접법과 비교하면 PDQP가 CPU와 GPU 모두에서 더 많이, 더 빨리 푼다. SCS 직접법과의 순위는 집합마다 다르다. 작은 문제가 많은 Maros–Mészáros에서는 직접법이 PDQP보다 앞서고, QPLIB에서는 PDQP(GPU)가 27개를 49.86초에 풀어 직접법의 26개, 67.81초보다 낫다.

크기 10000을 넘는 집합에서는 정밀도에 따라 순위가 바뀐다. $10^{-3}$에서는 PDQP(GPU)가 47개를 18.22초에 풀어 SCS 직접법의 44개, 23.89초보다 나았다. $10^{-6}$에서는 해결 수가 38개로 같고 시간은 159.38초 대 153.10초로 직접법이 약간 빠르다. 저자들은 큰 문제에서 PDQP가 직접법보다 유리하다고 해석하지만, 이 집합에서 SCS 직접법 대비 우위는 낮은 정밀도에 한정된다.

더 큰 규모는 합성 QP로 시험했다. 무작위 QP, 등식 제약 QP, 제어, 포트폴리오, Huber 회귀, Lasso, SVM의 7개 부류에서 총 63개를 만들고, 비영 원소 수가 약 300K, 3M, 30M인 소·중·대로 나누었다. 다음은 $10^{-6}$ 결과이며 칸의 형식은 위와 같다.

| 솔버 | 소 (21) | 중 (21) | 대 (21) |
|---|---:|---:|---:|
| PDQP (GPU) | 21 / 2.08 | 21 / 3.40 | 21 / 12.17 |
| PDQP (CPU) | 21 / 5.55 | 21 / 54.18 | 17 / 647.42 |
| SCS (GPU) | 21 / 5.69 | 21 / 24.38 | 18 / 196.75 |
| SCS (CPU, 간접법) | 21 / 23.90 | 20 / 267.27 | 12 / 1593.95 |
| SCS (CPU, 직접법) | 21 / 3.09 | 21 / 30.25 | 20 / 395.85 |
| OSQP (CPU) | 21 / 3.31 | 21 / 30.70 | 21 / 375.24 |
| Gurobi (barrier) | 21 / 1.17 | 21 / 10.48 | 18 / 131.85 |

중간 크기부터 PDQP(GPU)가 가장 빠르고, 대형 21개를 모두 풀면서 SGM10은 12.17초에 머문다. $10^{-3}$에서도 63개 전체의 SGM10이 PDQP(GPU) 2.92초, 차순위인 SCS(GPU) 16.97초로 약 5.8배 차이가 난다. 소형에서는 순서가 다르다. $10^{-6}$에서는 Gurobi가 1.17초로 PDQP(GPU)의 2.08초보다 빠르다.

![저정밀도와 고정밀도에서 시간에 따른 솔버별 해결 비율](/assets/img/posts/practical-and-optimal-first-order-method-for-lar/figure2.png){: w="800" }
_그림 2. 합성 QP 63개의 해결 비율. 가로축은 로그 눈금의 경과 시간(초), 세로축은 그 시간 안에 해결한 문제의 비율이다. 왼쪽이 낮은 정밀도($10^{-3}$), 오른쪽이 높은 정밀도($10^{-6}$)다._

이 결과에서 알고리즘의 기여와 하드웨어의 기여는 나누어 읽어야 한다. 같은 GPU 솔버인 SCS(GPU)보다 대형 문제에서 크게 빠르다는 점은 알고리즘과 구현의 차이를 보여 준다. 반면 CPU에서 실행한 PDQP는 대형 문제에서 17개, 647.42초로 SCS 직접법, OSQP, Gurobi보다 느리다. 대형 문제의 이점은 행렬-벡터 곱 중심의 알고리즘을 GPU에서 실행할 때 나타나며, CPU만 쓸 수 있는 환경까지 일반화되지 않는다. 가장 큰 구간의 근거가 합성 문제라는 점도 적용 범위를 제한한다. 저자들은 기존 벤치마크에 대형 문제가 없어 합성 문제로 보완했다고 설명하며, PDQP.jl을 초기 프로토타입으로 규정한다.
