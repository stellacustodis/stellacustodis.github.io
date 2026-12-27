---
title: "Convergence of potential-preserving annealed Sinkhorn algorithm"
seo_title: "어닐링 Sinkhorn 논문 리뷰: 퍼텐셜 유지 방식의 수렴 조건"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/convergence-of-potential-preserving-annealed-sin/
categories:
  - AI
  - Paper Review
tags: [paper-review, optimal-transport, sinkhorn, annealing, mirror-descent]
description: "어닐링 Sinkhorn에서 온도가 바뀔 때 이중 퍼텐셜을 유지하는 방식(PAS)의 수렴 이론을 정리한다. 역온도 역수 합의 발산이 부분수열 수렴의 날카로운 조건이고, 상대 증분의 제곱합 조건을 더하면 선형 스케줄에서도 전체 수열이 최대 엔트로피 OT 계획으로 수렴한다."
paper:
  authors: "Dawid Lipinski, Maciej Buze"
  venue: "arXiv 2026"
  institutions: ["Lancaster University"]
  arxiv: "https://arxiv.org/abs/2611.30984"
---

어닐링 Sinkhorn(annealed Sinkhorn)은 엔트로피 정규화 세기 $\varepsilon_t=\beta_t^{-1}$을 점점 줄이면서 각 정규화 수준을 직전 반복값으로 웜스타트해 최적 수송(optimal transport, OT) 문제의 해를 근사하는 반복법이다. 온도가 바뀔 때 곱셈 스케일링 $(u,v)$를 넘길지, 이중 퍼텐셜(dual potential) $(f,g)$를 넘길지에 따라 알고리즘이 달라진다. 실무에서는 퍼텐셜을 넘기는 쪽이 더 흔히 쓰이지만 그 수렴은 확립되어 있지 않았고, 스케일링을 넘기는 쪽에 대해서는 선형 역온도 스케줄에서 원래 OT 문제의 해에 수렴하지 않는다는 Chizat의 분석 [10]이 있다. 이 논문은 양수이고 감소하지 않으며 무한대로 가는 역온도 스케줄에서 퍼텐셜을 넘기는 방식(PAS)을 분석한다. 역온도 역수의 합이 발산하면 부분수열이 최대 엔트로피 OT 계획으로 수렴하고, 합이 수렴하는 모든 스케줄에 대해서는 원천 주변분포를 어기는 반례가 있다. 여기에 상대 증분의 제곱합 조건을 더하면 전체 수열이 수렴하며, 이 조건은 선형 스케줄을 포함한다. $\beta_t=(t+1)^\kappa$($0<\kappa\le1$)에서는 주변분포 KL이 $O(t^{-1})$로 줄고, $1/2\le\kappa\le1$에서 반올림 후 비용 간극의 상한은 $O(t^{-1/2})$로 스케일링 보존 반복에 대해 알려진 상한 $O(t^{-1/3})$보다 좋다.

## 고정 온도에서는 같은 반복인 스케일링 좌표와 퍼텐셜 좌표

원천 분포 $p\in\Delta_m^{\ast}$와 목표 분포 $q\in\Delta_n^{\ast}$는 모든 원소가 양수이고 합이 1인 벡터다. $C\in\mathbb R_+^{m\times n}$은 비용 행렬이다. OT 문제와 그 엔트로피 정규화는 다음과 같다.

$$
\mathrm{OT}(p,q)=\min_{\pi\in\Gamma(p,q)}\langle C,\pi\rangle,\qquad \Gamma(p,q)=\{\pi\ge0:\ \pi\mathbf 1=p,\ \pi^\top\mathbf 1=q\} \tag{1}
$$

$$
\mathrm{EOT}_\beta(p,q)=\min_{\pi\in\Gamma(p,q)}\Big\{\langle C,\pi\rangle+\frac1\beta\,\mathrm{KL}(\pi\mid\pi^{\mathrm{ref}})\Big\} \tag{2}
$$

$\beta>0$는 역온도(inverse temperature)이고, $\pi^{\mathrm{ref}}=(mn)^{-1}\mathbf 1\mathbf 1^\top$은 균일 기준측도다. KL은 $\mathrm{KL}(x\mid y)=\sum_i\big(x_i\log(x_i/y_i)-x_i+y_i\big)$로 정의한다. 이 정의에서는 두 대상의 질량이 달라도 KL이 음수가 되지 않는다. 증명에서 $\mathbf 1\mathbf 1^\top$처럼 질량이 1이 아닌 기준과 비교할 때도 이 정의를 쓴다. 음의 엔트로피는 $\mathcal H(\pi)=\sum_{ij}\pi_{ij}\log\pi_{ij}$로 쓴다.

$K_\beta=e^{-\beta C}$(원소별)라 하면 (2)의 유일한 최소해는 $\mathrm{diag}(u)K_\beta\mathrm{diag}(v)$ 꼴이다. Sinkhorn 알고리즘은 행과 열을 번갈아 맞춘다.

$$
u\leftarrow p\oslash(K_\beta v),\qquad v\leftarrow q\oslash(K_\beta^\top u) \tag{3}
$$

$f=\beta^{-1}\log u$, $g=\beta^{-1}\log v$로 바꾸면 같은 반복이 다음과 같이 쓰인다.

$$
f\leftarrow f+\frac1\beta\log(p\oslash\pi\mathbf 1),\qquad g\leftarrow g+\frac1\beta\log(q\oslash\pi^\top\mathbf 1) \tag{4}
$$

두 좌표의 관계는 $\pi_{ij}=u_ie^{-\beta C_{ij}}v_j=\exp\big(\beta(f_i+g_j-C_{ij})\big)$에 드러난다. $f_i,g_j$는 $C_{ij}$와 같은 단위의 가격이고, $u,v$는 그 가격을 현재 온도로 지수화한 값이다. $\beta$가 고정되어 있으면 두 좌표가 일대일로 대응하므로 어느 쪽으로 구현해도 반복은 같다.

$\beta$를 고르는 데는 상충이 있다. 정규화가 강하면 OT 해와의 편향이 크고, 약하면 Sinkhorn이 느리게 수렴한다. 어닐링은 $\beta_t$를 키우면서 직전 상태로 웜스타트해 이 둘을 절충한다. 최근의 대규모 OT·Gromov-Wasserstein 솔버도 이 전략을 명시적으로 채택했다.

이 절에 쓰인 식의 유도는 [Wasserstein 거리와 Sinkhorn 알고리즘](/posts/math-optimal-transport/)에서 다룬다.

## 역온도를 올릴 때 스케일링을 넘기는 SAS와 퍼텐셜을 넘기는 PAS

$\beta$가 $\beta'>\beta$로 바뀌면 두 좌표 중 어느 쪽을 유지하느냐가 문제가 된다. 대응 $f=\beta^{-1}\log u$가 온도에 의존하므로, 같은 $u$라도 새 온도에서는 다른 퍼텐셜 $\beta'^{-1}\log u$를 뜻한다. 현재 상태를 $\pi=\mathrm{diag}(u)K_\beta\mathrm{diag}(v)$라 하자. 두 방식은 모두 먼저 $\beta$에서 행을 투영해 $\widehat u=p\oslash(K_\beta v)$와 그 퍼텐셜 $\widehat f=\beta^{-1}\log\widehat u$를 얻고, 이것을 새 온도로 넘기는 규칙에서만 다르다. 이후 새 커널로 열을 투영하는 $v^+=q\oslash(K_{\beta'}^\top u^+)$는 같다.

| 방식 | 넘기는 행 스케일링 | 대응하는 행 퍼텐셜 $f^+=\beta'^{-1}\log u^+$ |
|---|---|---|
| SAS (scaling-preserving annealed Sinkhorn) | $u^+=\widehat u$ | $\frac{\beta}{\beta'}\widehat f$ |
| PAS (potential-preserving annealed Sinkhorn) | $u^+=\widehat u^{\,\beta'/\beta}$ | $\widehat f$ |

SAS는 스케일링을 그대로 두므로 퍼텐셜이 온도 비율 $\beta/\beta'$만큼 줄고, PAS는 퍼텐셜을 그대로 두므로 스케일링이 $\beta'/\beta$제곱된다. 고정 온도($\beta'=\beta$)에서는 두 규칙이 일치한다. 현재 상태가 $\mathrm{EOT}_\beta$의 정확한 해라면 행 투영이 상태를 바꾸지 않으므로($\widehat u=u$, $\widehat f=f$) 다음이 성립한다.

$$
f^+_{\mathrm{SP}}=\frac{\beta}{\beta'}f,\qquad f^+_{\mathrm{PP}}=f
$$

해에 이미 도달해 있어도 SAS는 온도가 바뀌었다는 이유만으로 가격을 수축시키고, 다음 반복은 줄어든 가격에서 다시 출발한다. Chizat [10]은 SAS의 오차를 현재 온도가 통제하는 엔트로피 오차와 주변분포 불일치가 통제하는 이완 오차(relaxation error)로 나누었다. 이 논문은 위의 구분을 근거로, 스케일링 보존이 이 이완 오차를 낳는 이유를 휴리스틱하게 설명한다.

[10]의 SAS 결과는 이 논문의 비교 기준이다. 오목(concave) 역온도 스케줄에서 SAS 반복은 $\beta_t\to\infty$이고 $\beta_t-\beta_{t-1}\to0$일 때, 그리고 그때에만 OT 해로 수렴한다. $\beta_t\sim t$인 선형 스케줄에서는 반 불균형(semi-unbalanced) 문제의 해로 수렴한다. [10]은 계산 가능한 정규화 경로 대리 수열(regularisation-path proxy)에 대해 최선 속도 $O(t^{-1/2})$를 보였다. 스케일링 보존의 편향을 줄이는 디바이어스(debiased) 변형도 제안했다. 수치 실험은 이 변형이 더 빠른 어닐링을 허용함을 시사하지만, 균형 OT 해로의 수렴은 증명되지 않았다.

디바이어스 SAS는 연속한 세 역온도 $\beta^-<\beta<\beta'$를 쓰는 교정이다. 투영 전 상태의 $u$와 $f=\beta^{-1}\log u$를 함께 쓰며, 논문의 Remark 1에 정리된 전달은 다음과 같다.

$$
u^+=\widehat u\,u^{1-\beta^-/\beta},\qquad f^+=\frac{\beta}{\beta'}\widehat f+\frac{\beta-\beta^-}{\beta'}f
$$

첫 항은 SAS의 퍼텐셜이고 둘째 항이 교정이다. 현재 온도 $\beta$의 정확한 해에서는 $\widehat f=f$이므로 $f^+=\frac{2\beta-\beta^-}{\beta'}f$로 줄어든다. 선형 스케줄에서는 $\beta'-\beta=\beta-\beta^-$, 즉 $\beta'=2\beta-\beta^-$이므로 계수가 1이 되어 정확히 퍼텐셜 보존이 된다. 일반 스케줄에서 이 계수가 1이 되려면 교정 계수의 분자가 다음 증분 $\beta'-\beta$여야 하는데, 디바이어스 SAS는 직전 증분 $\beta-\beta^-$를 쓴다. 논문은 디바이어스 전달을 스케일링 보존 전달에 대한 지연된(lagged) 교정으로, PAS를 새 이중 퍼텐셜을 직접 보존하는 방식으로 대비하며, PAS가 디바이어스 SAS와 같은 문제를 더 직접적으로 다룬다고 자리매김한다. 저자들은 편향 교정을 단순화하려던 시도가 결국 Schmitzer [37]의 안정화 스케일링 알고리즘이 제시한 퍼텐셜 보존으로 되돌아왔다고 밝힌다.

IPOT(Inexact Proximal point method for exact Optimal Transport) [42]와의 관계도 같은 관점으로 정리된다. IPOT은 고정된 $\eta>0$에 대해 각 반복에서 근접점 $\widehat P_t=\arg\min_{\pi\in\Gamma(p,q)}\{\langle C,\pi\rangle+\eta\,\mathrm{KL}(\pi\mid P_{t-1})\}$를 근사한다. 이는 역온도 $\eta^{-1}$, 기준측도 $P_{t-1}$인 식 (2)이고, 그 해는 $Q_t=P_{t-1}\odot e^{-C/\eta}$의 대각 스케일링이다. IPOT은 $K_\beta$ 대신 $Q_t$를 쓴 갱신 (3)을 유한 번 적용해 이 해를 근사한다. $P_{t-1}=\mathrm{diag}(a)e^{-\beta_{t-1}C}\mathrm{diag}(b)$이면 $Q_t=\mathrm{diag}(a)e^{-(\beta_{t-1}+\eta^{-1})C}\mathrm{diag}(b)$가 되므로, $P_0=\pi^{\mathrm{ref}}$에서 시작하면 $\beta_t=t/\eta$인 선형 어닐링이다. $Q_t$와 $K_{\beta_t}$는 양의 대각 인자만 다르므로, 바깥 반복 하나는 다음 온도에서 식 (2)에 대한 유한 번의 Sinkhorn 갱신이다.

바깥 반복마다 행·열을 한 번씩 갱신하는 경우, Chin과 Schiffer [9]가 누적 스케일링에 대해 유도한 점화식을 퍼텐셜로 쓰면 다음과 같다.

$$
\widetilde g=\frac{2\beta}{\beta'}g-\frac{\beta^-}{\beta'}g^-=g+\frac{\beta^-}{\beta'}(g-g^-),\qquad\beta'=2\beta-\beta^-
$$

$g^-,g$는 연속한 두 역온도 $\beta^-,\beta$에서의 열 퍼텐셜이다. 직전 증분 $g-g^-$의 배수를 더하므로, 퍼텐셜 보존에 관성(inertial) 교정이 붙은 형태다. 이 관성 항과, 두 주변분포 투영을 모두 새 온도에서 수행한다는 차이 때문에 논문의 수렴 결과는 IPOT에 직접 적용되지 않는다.

## Algorithm 1의 순서: 이전 커널로 행을, 새 커널로 열을 투영

PAS를 역온도 스케줄 $(\beta_t)_{t\ge0}$를 따라 반복한 것이 Algorithm 1이다. 스케줄은 양수이고 감소하지 않아야 한다.

```text
입력: p (길이 m, 모든 원소 > 0, 합 1), q (길이 n, 모든 원소 > 0, 합 1), C (m×n, 원소 >= 0)
      0 < beta[0] <= beta[1] <= ...
u = 1_m ; v = 1_n ; K = exp(-beta[0] * C)        # π_0 = K_0
for t = 1, 2, ...:
    u_hat = p ⊘ (K v)                     # 이전 커널 K_{t-1}로 행 투영
    u = u_hat ^ (beta[t] / beta[t-1])     # PAS 전달 규칙 (SAS라면 u = u_hat)
    K = exp(-beta[t] * C)                 # 역온도 갱신
    v = q ⊘ (Kᵀ u)                        # 새 커널 K_t로 열 투영
    π_t = diag(u) K diag(v)               # 열 합은 정확히 q, 행 합은 p의 근사
```

열 투영이 마지막에 오므로 $t\ge1$의 $\pi_t$는 $\pi_t^\top\mathbf 1=q$를 정확히 만족한다. $q$의 질량이 1이므로 $\pi_t$는 확률 행렬이고, $\Gamma(\ast,q):=\{\pi\in\mathbb R_+^{m\times n}:\pi^\top\mathbf 1=q\}$(식 (5))에 속한다. 남는 오차는 행 주변분포 $\pi_t\mathbf 1$과 $p$의 차이뿐이고, 이후의 분석은 주로 이 차이를 KL이나 $\ell_1$으로 잰다.

행 단계를 퍼텐셜로 옮기면 PAS가 무엇을 보존하는지 분명해진다. $f_t=\beta_t^{-1}\log u_t$에 위의 $u_t$를 대입하고 $\pi_{t-1}\mathbf 1=u_{t-1}\odot(K_{t-1}v_{t-1})$을 쓰면 다음을 얻는다.

$$
f_t=\frac1{\beta_t}\cdot\frac{\beta_t}{\beta_{t-1}}\log\big(p\oslash(K_{t-1}v_{t-1})\big)=f_{t-1}+\frac1{\beta_{t-1}}\log\big(p\oslash(\pi_{t-1}\mathbf 1)\big)
$$

즉 PAS의 행 단계는 이전 온도 $\beta_{t-1}$에서 식 (4)의 $f$ 갱신을 한 번 하고, 그 값을 그대로 새 온도로 넘긴다.

행렬 수준에서도 같은 갱신을 읽을 수 있다. $K_t=e^{-\beta_tC}$는 $K_{t-1}$을 원소별로 $\theta_t=\beta_t/\beta_{t-1}$제곱한 것이다. 이를 이용하면, $\pi_t$는 행 투영된 계획

$$
\mathcal P_p(\pi_{t-1})=\mathrm{diag}(\widehat u)K_{t-1}\mathrm{diag}(v_{t-1})=\big[(p\oslash(\pi_{t-1}\mathbf 1))\mathbf 1^\top\big]\odot\pi_{t-1} \tag{20}
$$

의 원소를 $\theta_t$제곱한 뒤 열마다 합이 $q_j$가 되게 정규화한 결과와 같다. 여기서 $\widehat u=p\oslash(K_{t-1}v_{t-1})$는 Algorithm 1의 행 투영 결과이고, $\mathcal P_p(\pi_{t-1})\mathbf 1=p$이므로 이 계획의 질량은 1이다. 논문도 Theorem 6의 증명에서 이 표현(식 (24))을 쓴다. $\theta_t>1$일 때 거듭제곱 후 정규화하면 각 열에서 큰 원소로 질량이 더 몰린다. 계획 수준에서 보면 온도를 낮추는 효과가 이 연산으로 나타난다.

구현에서 실수하기 쉬운 지점은 다음과 같다.

- 행 투영에는 $K_{t-1}$, 열 투영에는 $K_t$를 쓴다. 두 투영을 모두 새 온도에서 하면 다른 반복이 된다. 앞의 IPOT이 바로 그런 구조다.
- 스케줄이 같은 값을 반복하면 $\theta_t=1$이 되어 그 스텝은 표준 Sinkhorn 한 번이다. 따라서 온도마다 여러 번 반복하는 계단식 스케줄도 Algorithm 1의 특수한 경우다.
- 로그 영역에서 $(f,g)$를 유지하는 구현은 온도를 바꿀 때 별도 처리를 하지 않으면 PAS가 되고, 스케일링 $(u,v)$를 유지하는 구현은 SAS가 된다. 논문은 수치 표현과 전달 규칙이 서로 독립적인 선택이라고 강조한다. 온도가 $\beta\to\beta'$로 바뀔 때 스케일링에 $u^+=\widehat u^{\,\beta'/\beta}$, $v^+=\widehat v^{\,\beta'/\beta}$를 적용하면 스케일링 변수만으로 PAS가 되고, 퍼텐셜에 $f^+=\frac{\beta}{\beta'}\widehat f$, $g^+=\frac{\beta}{\beta'}\widehat g$를 적용하면 퍼텐셜 변수로 SAS를 표현할 수 있다. 여기서 모자 기호는 온도를 바꾸기 직전의 값이다.

## PAS 한 스텝을 미러 디센트로 쓰면 얻는 KL 항등식 (16)

수렴 분석의 출발점은 PAS 한 스텝을 온라인 미러 디센트(online mirror descent, OMD) 한 스텝으로 다시 쓰는 것이다. 이 관점은 Chizat [10]과 Ballu·Berthet [3]의 온라인 미러 디센트 관점을 퍼텐셜 보존에 맞게 고친 것이다. 기호는 $\alpha_t:=\beta_t-\beta_{t-1}$, $\theta_t:=\beta_t/\beta_{t-1}$이다(식 (9)). 직전 반복에 의존하는 기준 벡터를 $p_t=p\odot u_{t-1}^{(\theta_t-1)/\theta_t}$로 두는데, 이 벡터의 질량은 1이 아닐 수 있다. 다음 문제를 생각한다.

$$
\tilde\pi_t=\arg\min_{\pi\in\mathbb R_+^{m\times n}}\Big\{\langle\alpha_tC,\pi\rangle+\big\langle\theta_t\log\big((\pi_{t-1}\mathbf 1)\oslash p_t\big)\mathbf 1^\top,\pi\big\rangle+\iota_{\{q\}}(\pi^\top\mathbf 1)+\mathrm{KL}(\pi\mid\pi_{t-1})\Big\}
$$

각 항의 역할은 다음과 같다.

- $\langle\alpha_tC,\pi\rangle$: 역온도 증가분만큼의 선형 비용이다. 1차 조건에서 커널 갱신 $K_t=K_{t-1}\odot\exp(-\alpha_tC)$로 바뀐다.
- 두 번째 항: 행 주변분포 KL $\mathrm{KL}(x\mid p_t)$의 $x=\pi_{t-1}\mathbf 1$에서의 기울기 $\log((\pi_{t-1}\mathbf 1)\oslash p_t)$에 $\theta_t$를 곱한 선형화 항으로 읽을 수 있다.
- 지시함수 $\iota_{\{q\}}$: 열 제약을 정확히 강제한다.
- $\mathrm{KL}(\pi\mid\pi_{t-1})$: 직전 계획에 대한 근접 항이다.

열 제약의 라그랑주 승수를 $\lambda$라 하자. $\pi_t$에서의 1차 조건은 비용 항, 행 방향 항, 열 방향 항으로 갈라진다. 그 결과 $K_t=K_{t-1}\odot\exp(-\alpha_tC)$, $\lambda=-\log(v_t\oslash v_{t-1})$, 그리고 행 방향 조건이 나온다. 행 방향 조건에서는 $p_t$의 지수가 작동한다.

$$
\theta_t\log\big((u_{t-1}\odot K_{t-1}v_{t-1})\oslash p_t\big)=\log u_{t-1}+\theta_t\log\big((K_{t-1}v_{t-1})\oslash p\big)
$$

지수 $(\theta_t-1)/\theta_t$ 때문에 $u_{t-1}$의 로그가 계수 $\theta_t\cdot(1/\theta_t)=1$로 정확히 한 번 남는다. 이 항이 $\log(u_t\oslash u_{t-1})$의 $-\log u_{t-1}$과 상쇄되므로 $u_t=(p\oslash(K_{t-1}v_{t-1}))^{\theta_t}$가 된다. 이것은 Algorithm 1의 행 단계다. 목적함수가 엄밀 볼록(strictly convex)이므로 실행 가능한 점에서 1차 조건을 확인하면 충분하고, 열 투영이 제약을 만족시키므로 $\tilde\pi_t=\pi_t$다. 즉 $\theta_t$는 온도 전달을 OMD 안에서 명시적으로 나타내는 계수다.

이 1차 조건을 임의의 수송 계획 $\pi\in\Gamma(p,q)$와의 차 $\pi-\pi_t$에 대해 내적하면 식 (15)를 얻는다. 여기에 세 점 항등식

$$
\langle\log(X\oslash Y),X-Z\rangle=\mathrm{KL}(X\mid Y)+\mathrm{KL}(Z\mid X)-\mathrm{KL}(Z\mid Y) \tag{12}
$$

을 주변분포 수준, 계획 수준, 그리고 $\mathbf 1\mathbf 1^\top$ 기준(엔트로피 항 생성)에 적용하면 내적이 모두 KL과 엔트로피로 바뀐다. $t\ge2$에서 근사 없이 다음 항등식이 성립한다.

$$
\begin{aligned}
&\frac1{\beta_{t-1}}\Big[\mathrm{KL}(\pi_t\mathbf 1\mid p)+\mathrm{KL}(p\mid\pi_{t-1}\mathbf 1)+\mathrm{KL}(\pi_t\mid\pi_{t-1})-\mathrm{KL}(\pi_t\mathbf 1\mid\pi_{t-1}\mathbf 1)\Big]\\
&=\frac1{\beta_{t-1}}\mathrm{KL}(\pi\mid\pi_{t-1})-\frac1{\beta_t}\mathrm{KL}(\pi\mid\pi_t)+\Big(\frac1{\beta_{t-1}}-\frac1{\beta_t}\Big)\big[\mathcal H(\pi_t)-\mathcal H(\pi)\big]
\end{aligned}\tag{16}
$$

좌변에는 줄이고 싶은 행 주변분포 오차 $\mathrm{KL}(\pi_t\mathbf 1\mid p)$와 음이 아닌 여분 항들이 있다. 우변의 앞 두 항은 $\beta^{-1}\mathrm{KL}(\pi\mid\pi_t)$의 망원 차이이고, 마지막 항은 온도가 바뀌면서 생기는 엔트로피 이동이다. 고정 온도라면 마지막 항의 계수가 0이 되어 망원 차이만 남는다. 어닐링에서는 이 엔트로피 항을 따로 통제해야 한다.

## 역온도 역수의 합이 발산해야 하는 이유와 쌍대값의 단조 증가

OT 해 집합을 $\mathcal S_{\mathrm{OT}}$라 하자. $\pi^\star$는 그중 $\mathcal H$를 최소화하는, 즉 엔트로피가 가장 큰 계획이다(MaxEnt). $\mathcal H$가 엄밀 볼록이고 $\mathcal S_{\mathrm{OT}}$가 볼록이므로 $\pi^\star$는 유일하다. Theorem 3의 가정은 다음과 같다.

$$
\beta_t\to\infty,\qquad\sum_{t=0}^\infty\beta_t^{-1}=\infty \tag{A1}
$$

양수이고 감소하지 않는 스케줄이 (A1)을 만족하면 두 가지가 성립한다. 첫째, 어떤 부분수열 $\pi_{t_j}$가 $\pi^\star$로 수렴한다. 둘째, 쌍대값 $L_t:=p^\top f_t+q^\top g_t$($f_t=\beta_t^{-1}\log u_t$, $g_t=\beta_t^{-1}\log v_t$)는 $t\ge1$에서 감소하지 않으며 $\mathrm{OT}(p,q)$로 수렴한다.

증명은 (16)에 임의의 OT 해 $\bar\pi$를 넣는 데서 시작한다. 좌변 괄호에서 $\mathrm{KL}(p\mid\pi_{t-1}\mathbf 1)\ge0$이다. 데이터 처리 부등식 $\mathrm{KL}(X\mid Y)\ge\mathrm{KL}(X\mathbf 1\mid Y\mathbf 1)$(식 (11))에 의해 $\mathrm{KL}(\pi_t\mid\pi_{t-1})-\mathrm{KL}(\pi_t\mathbf 1\mid\pi_{t-1}\mathbf 1)\ge0$이다. 이 둘을 버리면 부등식 (17)이 된다. 확률 행렬의 음의 엔트로피는 $[-\log(mn),0]$에 있으므로 $\mathcal H(\pi_t)-\mathcal H(\bar\pi)\le\log(mn)$이다. 이 상한을 엔트로피 항에 적용하려면 계수 $\beta_{t-1}^{-1}-\beta_t^{-1}$가 음수가 아니어야 하는데, 스케줄이 감소하지 않는다는 가정이 여기서 쓰인다. $t=t_0+1$부터 $T$까지 더하면 KL 항이 망원합으로 소거된다.

$$
\sum_{t=t_0+1}^{T}\frac1{\beta_{t-1}}\mathrm{KL}(\pi_t\mathbf 1\mid p)\le\frac1{\beta_{t_0}}\mathrm{KL}(\bar\pi\mid\pi_{t_0})+\Big(\frac1{\beta_{t_0}}-\frac1{\beta_T}\Big)\log(mn) \tag{18}
$$

우변은 $T$와 무관하게 유계다. 증명 개요의 식 (6)은 $\bar\pi$ 자리에 $\pi^\star$를 넣은 같은 부등식이다. (A1)에 의해 가중치 합 $\sum_t\beta_{t-1}^{-1}$은 발산한다. 그런데 가중합이 유한하므로 $\liminf_t\mathrm{KL}(\pi_t\mathbf 1\mid p)=0$이어야 한다. 그 부분수열에서 Pinsker 부등식 $2\,\mathrm{KL}(X\mid Y)\ge\lVert X-Y\rVert_1^2$(식 (13))으로 $\pi_{t_j}\mathbf 1\to p$를 얻는다. 열 주변분포는 항상 $q$이므로 콤팩트성으로 다시 수렴 부분수열을 뽑을 수 있다. Chizat [10]의 Lemma B.1(논문의 Lemma 12)에 따르면, Gibbs 꼴 계획의 주변분포가 $p,q$로 가고 $\beta_t\to\infty$이면 극한은 OT 해다.

(18)이 보장하는 것은 주변분포 오차의 $\beta_{t-1}^{-1}$ 가중합이 유한하다는 사실뿐이다. 가중치 합 자체가 유한하면, 오차가 0으로 가지 않아도 이 부등식과 모순되지 않는다. 다음 절의 Proposition 4는 그런 스케줄마다 수렴이 실제로 실패하는 문제가 존재함을 보인다.

쌍대값의 단조성은 (16)을 쌍대값으로 다시 읽어서 얻는다. $\log\pi_t=\beta_t(f_t\mathbf 1^\top+\mathbf 1g_t^\top-C)$를 KL 정의에 대입한다. $\bar\pi$와 $\pi_t$의 질량이 모두 1이고 $\bar\pi$의 주변분포가 $p,q$이므로 $\mathrm{KL}(\bar\pi\mid\pi_t)=\mathcal H(\bar\pi)-\beta_t\big(L_t-\langle C,\bar\pi\rangle\big)$이다. 정리하면 다음과 같다.

$$
\frac1{\beta_t}\mathrm{KL}(\bar\pi\mid\pi_t)=\langle C,\bar\pi\rangle-L_t+\frac1{\beta_t}\mathcal H(\bar\pi) \tag{19}
$$

(19)를 (17)에 대입하면 망원 항이 쌍대값 차이로 바뀐다.

$$
\frac1{\beta_{t-1}}\mathrm{KL}(\pi_t\mathbf 1\mid p)\le L_t-L_{t-1}+\Big(\frac1{\beta_{t-1}}-\frac1{\beta_t}\Big)\mathcal H(\pi_t)
$$

$\mathcal H(\pi_t)\le0$이므로 $L_t\ge L_{t-1}+\beta_{t-1}^{-1}\mathrm{KL}(\pi_t\mathbf 1\mid p)\ge L_{t-1}$이다. 쌍대값의 증가분은 가중된 주변분포 오차 이상이다. 위로는, 열 합이 $q$이므로 원소가 1 이하이고 $f_{t,i}+g_{t,j}-C_{ij}=\beta_t^{-1}\log\pi_{t,ij}\le0$이다. 따라서 $L_t=\sum_{ij}(f_{t,i}+g_{t,j})\bar\pi_{ij}\le\langle C,\bar\pi\rangle=\mathrm{OT}(p,q)$이다. 앞의 부분수열에서는 $\mathrm{OT}(p,q)-L_{t_j}=\beta_{t_j}^{-1}\big(\mathrm{KL}(\bar\pi\mid\pi_{t_j})-\mathcal H(\bar\pi)\big)$에서 KL은 0으로 가고 $\beta_{t_j}$는 무한대로 가므로 $L_{t_j}\to\mathrm{OT}(p,q)$이다. 단조성 때문에 전체 수열도 수렴한다.

극한을 $\pi^\star$로 특정하는 데도 (19)를 쓴다. 두 OT 해 $\pi^\star$와 $\bar\pi$는 비용이 같으므로, (19)를 두 번 쓰면 $\mathrm{KL}(\pi^\star\mid\pi_{t_j})-\mathcal H(\pi^\star)=\mathrm{KL}(\bar\pi\mid\pi_{t_j})-\mathcal H(\bar\pi)$이다. $\bar\pi$가 부분수열의 극한이므로 우변 KL은 0으로 간다. 좌변 KL이 음이 아니므로 극한에서 $\mathcal H(\pi^\star)\ge\mathcal H(\bar\pi)$이다. $\pi^\star$의 최소성에서 반대 부등호도 성립하고, 최소해가 유일하므로 $\bar\pi=\pi^\star$다.

## 두 반례: 합이 유한한 스케줄의 2×2 문제와 두 배씩 뛰는 스케줄

Proposition 4는 (A1)의 합 발산 조건을 뺄 수 없음을 보인다. 양수이고 감소하지 않는 스케줄이 $S=\sum_{t\ge0}\beta_t^{-1}<\infty$를 만족한다고 하자. 다음 문제를 잡는다.

$$
C=\begin{bmatrix}0&1\\1&0\end{bmatrix},\qquad q=(1/2,\,1/2),\qquad p=(1/2+\eta,\ 1/2-\eta)
$$

$\eta>0$는 $S\log\frac{1/2+\eta}{1/2-\eta}<1$이 되도록 작게 잡는다. 예를 들어 $\eta<(4S+2)^{-1}$이면 충분하다. 행 퍼텐셜 차이를 $x_t=\beta_t^{-1}\log(u_{t,1}/u_{t,2})$, 열 쪽 차이를 $y_t$, $\ell=\log(p_1/p_2)$로 둔다. 목표 $q$가 대칭이므로 열 투영 후에는 $-x_t\le y_t\le0$이다. 이를 다음 행 투영에 넣으면 $0<x_{t+1}\le x_t+\ell/\beta_t$를 얻는다. 첫 행 갱신은 $x_1=\ell/\beta_0$이므로 다음이 성립한다.

$$
0<x_t\le\ell\sum_{s=0}^{t-1}\frac1{\beta_s}\le\ell S<1
$$

Gibbs 꼴에서 열마다 원소 비를 계산하면 다음과 같다.

$$
\frac{\pi_{t,11}}{\pi_{t,21}}=e^{\beta_t(1+x_t)}\to\infty,\qquad\frac{\pi_{t,12}}{\pi_{t,22}}=e^{-\beta_t(1-x_t)}\to0
$$

두 열의 합이 모두 1/2이므로 $\pi_t\to\mathrm{diag}(1/2,1/2)$다. 이 극한의 원천 주변분포 $(1/2,1/2)$는 $p$와 다르다.

두 번째 비에서 반례가 작동하는 방식을 다음과 같이 읽을 수 있다. $p_1>1/2$를 맞추려면 행 1의 질량 일부가 비용 1을 치르고 열 2로 가야 한다. 그러려면 비대각 원소 $\pi_{12}$가 질량을 유지해야 하고, 지수 $-\beta_t(1-x_t)$를 보면 퍼텐셜 차이 $x_t$가 비용 차 1에 다가가야 한다. 그런데 행 투영 한 번이 $x_t$를 올릴 수 있는 폭은 $\ell/\beta_t$로 묶여 있다. 그 총합 $\ell S$가 1보다 작으면 가격이 필요한 수준에 닿기 전에 온도가 0으로 가고, 계획은 대각에 갇힌다.

Example 5는 반대 방향의 반례다. (A1)이 성립해도 계획 전체는 수렴하지 않을 수 있다. $p=(a,1-a)$($a\in(0,1)\setminus\{1/2\}$), 목표점이 하나인 $q=(1)$, $C=(0,1)^\top$을 잡는다. 스케줄은 $\beta_0=1$이고, $2^k\le t<2^{k+1}$에서 $\beta_t=2^k$이다. 각 블록에서 $2^k$개의 항이 $2^{-k}$씩 기여하므로 $\sum_t\beta_t^{-1}=\infty$다. $\theta_t$는 $t=2^k$($k\ge1$)에서 2이고 나머지 $t\ge1$에서는 1이다. 목표점이 하나이면 열 투영은 정규화일 뿐이다. 앞의 행렬 수준 표현대로, $t\ge1$에서는 행 투영으로 정확히 $p$가 된 열을 $\theta_t$제곱하고 다시 정규화한 것이 $\pi_t\mathbf 1$이 된다.

$$
(\pi_t\mathbf 1)_i=\frac{p_i^{\theta_t}}{Z_{\theta_t}},\qquad Z_\theta=a^\theta+(1-a)^\theta
$$

따라서 $\pi_{2^k}\mathbf 1=(a^2,(1-a)^2)/Z_2$이고, 그 밖의 $t\ge1$에서는 $\pi_t\mathbf 1=p$다. 두 값이 무한히 번갈아 나타나므로 극한점이 두 개다. 그동안에도 쌍대값은 $0\le(1-a)-L_t\le M/\beta_t$($M=M(a)>0$)를 만족하며 $\mathrm{OT}(p,q)=1-a$로 단조 수렴한다. 쌍대값이 수렴한다고 계획이 수렴하는 것은 아니다. 역온도가 두 배로 뛸 때마다 행 주변분포가 제곱 후 정규화되어 다시 어긋나고, 점프가 무한히 반복되므로 오차도 무한히 되살아난다.

## 상대 증분 제곱합 (A2)로 온도 점프 항을 흡수하는 식 (7)

Example 5의 실패는 역온도의 급격한 변화에서 왔다. Theorem 6은 이 변화를 제곱합으로 묶는 조건

$$
\sum_{t=1}^\infty\Big(\frac{\beta_t-\beta_{t-1}}{\beta_{t-1}}\Big)^2<\infty \tag{A2}
$$

을 (A1)에 더하면 $\lim_{t\to\infty}\mathrm{KL}(\pi^\star\mid\pi_t)=0$, 즉 전체 수열이 $\pi^\star$로 수렴함을 보인다. 핵심은 $t\ge2$에서 성립하는 거의 하강하는 부등식이다. $C_0>0$는 $t$와 무관한 상수다.

$$
\mathrm{KL}(\pi_t\mathbf 1\mid p)\le\mathrm{KL}(\pi_{t-1}\mathbf 1\mid p)-\frac12\mathrm{KL}(\pi_{t-1}\mid\pi_t)+C_0\Big(\frac{\beta_t-\beta_{t-1}}{\beta_t}\Big)^2 \tag{7}
$$

이 부등식의 유도는 네 단계로 나뉜다.

1. **표준 Sinkhorn 하강과 어닐링 항의 분리.** 식 (15)는 비교 계획 $\pi$가 $\Gamma(\ast,q)$에 있기만 하면 성립한다. 여기에 $\pi=\pi_{t-1}$을 넣고 $\theta_t=1+\alpha_t/\beta_{t-1}$로 쪼갠다. 세 점 항등식을 다시 쓰고 데이터 처리 부등식으로 음이 아닌 괄호를 버리면 다음을 얻는다.

$$
\mathrm{KL}(\pi_t\mathbf 1\mid p)\le\mathrm{KL}(\pi_{t-1}\mathbf 1\mid p)-\mathrm{KL}(\pi_{t-1}\mid\pi_t)+\frac{\alpha_t}{\beta_{t-1}}\mathcal A_t,\qquad\mathcal A_t:=\langle\log\mathcal P_p(\pi_{t-1}),\,\pi_t-\pi_{t-1}\rangle \tag{21}
$$

   앞의 두 항은 표준 Sinkhorn의 주변분포 KL 감소이고, $\mathcal A_t$ 항은 어닐링에서 생긴다. 이 항이 없다면 $\mathrm{KL}(\pi_t\mathbf 1\mid p)$는 증가하지 않는다.

2. **$\mathcal A_t$를 Hellinger 거리와 2차 모멘트로 나누기.** $\pi_t$와 $\pi_{t-1}$은 열 주변분포가 모두 $q$이므로, $\mathcal P_p(\pi_{t-1})$의 각 열을 합 $\ell_j$로 나눈 $z_{ij}$(식 (22))로 바꿔도 $\mathcal A_t$는 변하지 않는다. 그다음 Cauchy–Schwarz 부등식으로 $\lvert\mathcal A_t\rvert$를 두 인자의 곱으로 묶는다.

$$
\lvert\mathcal A_t\rvert\le\Big(\sum_{ij}(\sqrt{\pi_t}-\sqrt{\pi_{t-1}})_{ij}^2\Big)^{1/2}\Big(\sum_{ij}(\sqrt{\pi_t}+\sqrt{\pi_{t-1}})_{ij}^2(\log z_{ij})^2\Big)^{1/2}
$$

   첫 인자는 Hellinger 거리다. Hellinger 거리의 제곱은 KL을 넘지 않으므로 첫 인자는 $\sqrt{\mathrm{KL}(\pi_{t-1}\mid\pi_t)}$ 이하다. 두 번째 인자는 $\log z$의 가중 2차 모멘트의 제곱근이다.

3. **2차 모멘트를 $t$와 무관한 상수로 묶기.** 두 번째 인자의 제곱은 Young 부등식으로 $2\sum_{ij}\pi_{t,ij}(\log z_{ij})^2+2\sum_{ij}\pi_{t-1,ij}(\log z_{ij})^2$ 이하로 나뉜다(식 (23)). $\pi_{t-1}$ 쪽 합은 $\pi_{t-1,ij}\le z_{ij}\ell_j/p_{\min}$, $(0,1]$에서의 $x(\log x)^2\le4/e^2$, $\sum_j\ell_j=1$을 쓰면 $C_1=4m/(p_{\min}e^2)$ 이하다. $\pi_t$ 쪽 합은 식 (24)의 $\pi_{t,ij}=q_jz_{ij}^{\theta_t}/Z_j$($Z_j=\sum_kz_{kj}^{\theta_t}$)를 쓴다. $z^{\theta_t}\le z$이고, Jensen 부등식으로 $Z_j\ge m^{1-\theta_t}\ge m^{1-\Theta}$이므로 $\pi_{t,ij}\le C_zq_jz_{ij}$가 되어 이 합은 $C_2=4mC_z/e^2$($C_z=m^{\Theta-1}$) 이하다. 여기서 $\Theta$는 $\theta_t$의 상한이고, (A2)에서 $\theta_t\to1$이 따라 나오므로 존재한다. 논문은 열 정규화가 필요한 이유도 밝힌다. 정규화하지 않으면 분모의 하한이 $m^{1-\Theta}\ell_j^{\theta_t}$밖에 되지 않는데, 개별 열 질량 $\ell_j$가 매우 작아질 수 있어 $\pi_{t-1}$에 무관한 상수를 얻을 수 없다. 두 상수로 두 번째 인자가 $t$와 무관하게 유계가 되므로, 논문은 $B=2C_1+2C_2$로 두어 $\lvert\mathcal A_t\rvert\le\sqrt{2B\,\mathrm{KL}(\pi_{t-1}\mid\pi_t)}$로 정리한다.

4. **Young 부등식으로 흡수하기.** $a=\sqrt{\mathrm{KL}(\pi_{t-1}\mid\pi_t)}$, $b=\sqrt{2B}\,\alpha_t/\beta_{t-1}$에 $ab\le\frac12(a^2+b^2)$를 적용하면 어닐링 항이 KL 감소분의 절반과 제곱 오차로 갈라진다.

$$
\frac{\alpha_t}{\beta_{t-1}}\mathcal A_t\le\frac{\alpha_t}{\beta_{t-1}}\sqrt{2B\,\mathrm{KL}(\pi_{t-1}\mid\pi_t)}\le\frac12\mathrm{KL}(\pi_{t-1}\mid\pi_t)+B\Big(\frac{\alpha_t}{\beta_{t-1}}\Big)^2
$$

   이를 (21)에 넣으면 $-\mathrm{KL}(\pi_{t-1}\mid\pi_t)$ 중 절반이 남는다. 여기에 $\beta_t/\beta_{t-1}\le\Theta$로 분모를 $\beta_t$로 바꾸면 $C_0=B\Theta^2$인 (7)(=식 (25))이 된다.

상수 $C_1$에 $p_{\min}=\min_ip_i$가 들어가므로 이 논증은 원천 분포의 모든 원소가 양수라는 가정($p\in\Delta^{\ast}_m$)에 기대며, 원소가 0인 원천점은 이 정리의 가정 밖이다.

$\beta_t\ge\beta_{t-1}$이므로 (A2)에서 $\sum_t(\alpha_t/\beta_t)^2<\infty$가 나오고, (7)의 오차항은 합산 가능하다. 그래서 꼬리 합을 더한 $D_t=\mathrm{KL}(\pi_t\mathbf 1\mid p)+C_0\sum_{j>t}(\alpha_j/\beta_j)^2$은 음이 아니고 증가하지 않으며 수렴한다. 꼬리 합이 0으로 가므로 $\mathrm{KL}(\pi_t\mathbf 1\mid p)$도 수렴하고, Theorem 3의 $\liminf=0$에 의해 극한은 0이다. 두 조건의 역할이 나뉜다. (A2)는 주변분포 KL이 수렴하게 만들고, (A1)은 그 극한이 0임을 정한다. 이제 모든 극한점이 원천 주변분포 $p$를 가지므로 Lemma 12에 의해 OT 해이고, 앞 절의 엔트로피 비교로 $\pi^\star$와 같다. 콤팩트성에서 $\pi_t\to\pi^\star$가 나온다.

논문은 이 논증을 Robbins–Siegmund 수렴 정리의 결정론적 경우로 정리한다. $d_t=\mathrm{KL}(\pi_t\mathbf 1\mid p)$, $S_t=\mathrm{KL}(\pi_t\mid\pi_{t+1})$, $e_t=C_0(\alpha_{t+1}/\beta_{t+1})^2$, $c=1/2$로 두면 (7)은 $d_{t+1}\le d_t-cS_t+e_t$이고 $\sum_te_t<\infty$이다. quasi-Fejér 분석과 같은 합산 가능 오차 원리다.

Remark 7은 조건을 확인하기 쉬운 형태로 바꾼다. $\beta_t\to\infty$인 양수·비감소 스케줄에서 증분이 유계, 즉 $\sup_{t\ge1}(\beta_t-\beta_{t-1})<\infty$이면 (A1)과 (A2)가 모두 성립한다. 따라서 $0<\kappa\le1$인 $\beta_t=(1+t)^\kappa$와 선형 스케줄 $\beta_t=1+t$가 모두 Theorem 6에 들어간다. 같은 선형 스케줄에서 SAS는 반 불균형 문제의 해로 간다는 점이 PAS와의 대비다. 증분이 유계가 아닌 $\beta_t=(t+2)\log(t+2)$도 두 조건을 만족한다. 반면 Example 5의 두 배 스케줄은 (A1)만 만족하고 (A2)를 어긴다.

![2×2 문제에서 κ별 PAS의 원천 주변분포 오차와, 선형 스케줄에서 SAS와 PAS의 원천 주변분포 오차](/assets/img/posts/convergence-of-potential-preserving-annealed-sin/figure2.png){: w="800" }
_그림 1. 논문 Figure 2. 반복에 따른 원천 주변분포 오차의 ℓ1 노름. (a) $p=(0.64,0.36)$, $q=(0.5,0.5)$, 대각 0·비대각 1인 2×2 비용, 역온도 스케줄 $(1+t)^\kappa$. (b) 2성분 가우시안 혼합에서 뽑은 원천점·목표점 각 96개, 역온도 스케줄 $1+0.2t$에서의 SAS와 PAS._

그림 1은 수렴을 위한 스케줄 조건을 보여 주는 예시이며, 세로축은 $D_t=\lVert\pi_t\mathbf 1-p\rVert_1$이다. 모든 실행은 $u=v=\mathbf 1$에서 시작한다. (a)에서 $\kappa\in\{1/2,1\}$은 Theorem 6에 따라 $D_t\to0$이다. $\kappa=2$는 $\sum_t\beta_t^{-1}$이 유한하므로 Proposition 4의 구성에 해당하며, $\pi_t\to\mathrm{diag}(1/2,1/2)$이고 $D_t\to0.28$이다. 0.28은 극한의 원천 주변분포 $(1/2,1/2)$와 $p=(0.64,0.36)$의 $\ell_1$ 거리다. (b)의 가중치는 정규화한 로그정규 가중치(로그 표준편차 0.7)이고, 비용은 제곱 유클리드 거리를 중앙값으로 나눈 것이다. 논문은 PAS 오차가 감소하고 SAS 오차가 0이 아닌 값에서 정체되는 모습이 균형 극한과 반 불균형 극한의 차이를 보여 준다고 설명한다.

## 다항 역온도 스케줄 (t+1)^κ에서 주변분포 KL O(1/t)와 반올림 후 비용 간극

PAS 반복은 행 주변분포가 정확하지 않으므로, 비용은 실행 가능 계획으로 반올림한 뒤에 잰다. 논문은 Altschuler 등 [1]의 반올림을 쓰며, $\pi\in\Gamma(\ast,q)$에 대해 다음 두 단계로 이루어진다.

$$
\widehat\pi=\mathrm{diag}\big(\min\{\mathbf 1,\,p\oslash(\pi\mathbf 1)\}\big)\,\pi,\qquad R(\pi):=\widehat\pi+\frac{(p-\widehat\pi\mathbf 1)(q-\widehat\pi^\top\mathbf 1)^\top}{1-\mathbf 1^\top\widehat\pi\mathbf 1} \tag{8}
$$

첫 단계는 행 합이 $p_i$를 넘는 행만 축소한다. 두 번째 단계는 남은 행 부족분과 열 부족분의 외적을 전체 부족 질량으로 나눠 더한다. $\widehat\pi\le\pi$이고 $\pi^\top\mathbf 1=q$이므로 두 부족분은 모두 음이 아니다. $\mathbf 1^\top q=1$이므로 행 합을 계산하면 $\widehat\pi\mathbf 1+(p-\widehat\pi\mathbf 1)\cdot\mathbf 1^\top(q-\widehat\pi^\top\mathbf 1)/(1-\mathbf 1^\top\widehat\pi\mathbf 1)=p$이고, 열 합도 같은 방식으로 $q$가 되므로 $R(\pi)\in\Gamma(p,q)$다. $\pi\mathbf 1=p$이면 분모가 0이 되는데, 논문은 이 경우 $R(\pi)=\pi$로 정의한다. 구현에서도 이 분기를 따로 처리해야 한다.

Theorem 8은 $\beta_t=(t+1)^\kappa$, $0<\kappa\le1$을 다룬다. $p,q,C,\kappa$에만 의존하는 상수 $A,B>0$가 있어서 모든 $t\ge1$에서 다음이 성립한다.

$$
\mathrm{KL}(\pi_t\mathbf 1\mid p)\le At^{-1},\qquad\lVert\pi_t\mathbf 1-p\rVert_1\le\sqrt{2A}\,t^{-1/2},\qquad0\le\langle C,R(\pi_t)\rangle-\mathrm{OT}(p,q)\le B\big(t^{-\kappa}+t^{-1/2}\big)
$$

증명은 구간 합에 대한 통제를 마지막 반복으로 옮기는 두 단계로 되어 있다.

1. **구간 안의 최솟값 통제.** $T\ge2$로 두고 $a=\lfloor T/2\rfloor\ge1$로 잡아 (18)과 같은 망원 부등식(식 (26))을 $a<t\le T$에 쓴다. Theorem 6에서 $\mathrm{KL}(\pi^\star\mid\pi_t)\to0$이므로 $\sup_t\mathrm{KL}(\pi^\star\mid\pi_t)<A_0$인 $A_0$가 있다. 또 $\beta_{T-1}/\beta_a\le(2T/(T+1))^\kappa\le2$이므로 $\sum_{t=a+1}^T\mathrm{KL}(\pi_t\mathbf 1\mid p)\le2(A_0+\log(mn))$이다. 항이 $T-a\ge T/2$개이므로 구간 안의 최솟값은 $A_1/T$ 이하다($A_1=4(A_0+\log(mn))$).

2. **최솟값에서 마지막 반복까지의 증가 통제.** 최솟값을 주는 $s>T/2$부터 $T$까지 (7)을 쓰면 누적 오차는 $C_0\sum_{t=s+1}^T(\alpha_t/\beta_t)^2$이다. $\kappa\le1$에서 $x^\kappa$가 오목이므로 $\alpha_t\le\kappa t^{\kappa-1}$이고, $(\alpha_t/\beta_t)^2\le\kappa^2/t^2$이다. 이 합은 $2/T$ 이하이므로 $\mathrm{KL}(\pi_T\mathbf 1\mid p)\le(A_1+2C_0)/T$가 된다. $T=1$은 $A\ge\mathrm{KL}(\pi_1\mathbf 1\mid p)$가 되도록 $A$를 키워 포함한다.

$\ell_1$ 상한은 Pinsker 부등식에서 나온다. 비용 상한은 Chizat [10]의 Lemma 2.3에서 나온다.

$$
\langle C,R(\pi_T)\rangle-\mathrm{OT}(p,q)\le\frac{\log(mn)}{\beta_T}+4\big(\lVert\pi_T\mathbf 1-p\rVert_1+\lVert\pi_T^\top\mathbf 1-q\rVert_1\big)\lVert C\rVert_{\mathrm{osc}}
$$

열 주변분포 항은 0이다. $\lVert C\rVert_{\mathrm{osc}}=\max_{ij}C_{ij}-\min_{ij}C_{ij}$이다.

비용 상한의 두 항은 출처가 다르다. $t^{-\kappa}$는 현재 온도의 엔트로피 편향이고, $t^{-1/2}$는 주변분포 오차다. $\kappa\ge1/2$이면 주변분포 항이 지배해 $O(t^{-1/2})$가 되고, $\kappa<1/2$이면 편향 항 $t^{-\kappa}$가 지배한다. $\kappa>1$이면 $\sum_t\beta_t^{-1}$이 유한해 (A1)이 깨지고, Proposition 4에 따라 극한이 원천 주변분포를 어기는 문제가 존재한다. 따라서 이 논문의 보장 범위에서 가장 빠른 다항 어닐링은 선형이다. 또 증명 구조상 $A_0$는 Theorem 6의 수렴으로부터 존재만 보장되므로, $A$는 문제 데이터로 계산 가능한 명시적 상수로 주어지지 않는다.

기존 결과와의 비교는 Remark 9와 10에 있다. Theorem 8은 표준 Sinkhorn($\kappa=0$)에서 알려진 주변분포 KL $O(t^{-1})$ 상한(Aubin-Frankowski 등 [2])을 $0<\kappa\le1$의 퍼텐셜 보존 어닐링으로 확장한다. 고정 온도에서는 적절한 가정 아래 $O(t^{-2})$ 같은 더 빠른 속도도 알려져 있다(Ghosal과 Nutz [21]). $1/2\le\kappa\le1$에서 반올림 비용 간극 $O(t^{-1/2})$는 [10]이 SAS 반복에 대해 얻은 $O(t^{-1/3})$보다 좋고, 대리 수열의 $O(t^{-1/2})$와 같다. 이것은 상한끼리의 비교이며, 저자들도 PAS 상한이 날카롭지 않을 수 있다고 밝힌다. 감쇠 지수는 $\kappa\in[1/2,1]$ 전체에서 같지만 상수는 $\kappa$에 의존할 수 있으며, 지수 자체가 $\kappa$에 의존하는지는 더 정밀한 추정이 있어야 알 수 있다고 쓴다.

![SAS, PAS, 디바이어스 SAS의 반올림 후 OT 비용 간극을 반복 수에 따라 그린 두 패널](/assets/img/posts/convergence-of-potential-preserving-annealed-sin/figure1.png){: w="800" }
_그림 2. 논문 Figure 1. 반올림 후 OT 비용 간극 $\langle C,R(\pi)\rangle-\mathrm{OT}(p,q)$의 중앙값. (a) 100×100 표준 가우시안 비용, (b) 300점 평면 점구름 사이의 제곱 유클리드 비용. 세 방법 모두 역온도 스케줄 $10(1+t)^\kappa$를 쓰고, 각 방법의 $\kappa$는 200회 반복 시점의 중앙값 간극이 최소가 되도록 따로 골랐다._

그림 2의 설정은 다음과 같다. 두 비용 행렬은 최솟값 0, 최댓값 1로 이동·스케일링한 것이다. (a)의 주변분포는 독립 $\mathrm{Unif}(0,1)$ 가중치를 정규화한 것이고, (b)는 균일 가중치다. 모든 실행은 $u=v=\mathbf 1$에서 시작하며, 한 반복은 행 갱신 한 번과 열 갱신 한 번이다. 곡선은 무작위 인스턴스 20개의 중앙값, 띠는 사분위 범위다. $\kappa$ 후보는 $\{0,1/24,\dots,1\}\cup\{1.1\}$이다. 범례에 반올림해 표기된 선택 지수는 (a)에서 SAS 0.5, PAS 0.62, 디바이어스 0.62, (b)에서 SAS 0.54, PAS 0.83, 디바이어스 0.79다. 같은 선택 기준에서 PAS와 디바이어스 쪽이 더 큰 $\kappa$, 즉 더 빠른 스케줄을 골랐고, 두 패널 모두 PAS와 디바이어스 곡선은 거의 겹치며 SAS 곡선보다 아래에 있다. 회색 점선은 10부터 4800까지 기하적으로 배치한 고정 역온도 25개 중 각 $t$에서 가장 좋은 값을 이은 포락선이다. 시점마다 다른 $\beta$를 고른 것이므로 하나의 실행으로 얻을 수 있는 곡선은 아니며, (b)에서는 후반 반복에서 PAS와 디바이어스 곡선이 이 포락선보다도 아래에 있다. 논문은 두 그림을 수렴 결과에 대한 단순한 수치 예시로 제시하며, 실험 규모는 수백 개 점 이하다. 그림 2의 스케줄에는 계수 10이 붙어 있어 Theorem 8의 $(t+1)^\kappa$와 형태가 같지 않다.

## 라이브러리의 ε-scaling 구현과 계단식 기하 냉각에 대한 함의

부록 A.1은 2026년 11월 23일 기준 저장소 스냅샷에서 주요 OT 라이브러리가 어떤 전달 규칙을 쓰는지 기록한다.

| 라이브러리 (커밋) | 온도 사이에 유지하는 상태 | 전달 규칙 |
|---|---|---|
| POT (367355d), `sinkhorn_epsilon_scaling` | 각 ε에서 안정화 Sinkhorn 수행, 비용 단위로 흡수된 이중 변수 유지 | PAS |
| GeomLoss (00e493f) | 비용 단위 이중 퍼텐셜. 대칭 갱신, 선택적 디바이어싱·멀티스케일 연산 포함 | PAS (전체 반복은 교대형 PAS와 다름) |
| OTT-JAX (b8fbb2b), `lse_mode=True` | 이중 퍼텐셜 $(f,g)$ | PAS |
| OTT-JAX (b8fbb2b), `lse_mode=False` | 곱셈 스케일링 $(u,v)$ | SAS |
| OptimalTransport.jl (7c0a196), `SinkhornGibbs` | 곱셈 스케일링 $(u,v)$ | SAS |
| OptimalTransport.jl (7c0a196), `SinkhornStabilized` | 비용 단위 흡수 성분과 잔여 스케일링을 함께 유지 | 일반적으로 SAS도 PAS도 아니며 이전 흡수 단계에 의존 |
| FlashSinkhorn (888540b) | 시프트된 이중 퍼텐셜, 대칭 갱신 | PAS (대칭 반복은 교대형 PAS와 다름) |

OTT-JAX에서는 같은 라이브러리 안에서도 수치 모드에 따라 알고리즘이 달라진다. 논문이 정리한 OTT-JAX 문서 설명에 따르면 kernel mode는 행렬곱을 써서 반복당 더 빠르고, log-sum-exp mode는 작은 ε에서 더 안정적이다. 문서는 두 모드를 같은 고정 온도 반복의 두 수치 구현으로 소개하지만, 어닐링에서는 이 선택이 SAS와 PAS의 선택이 된다. GeomLoss와 FlashSinkhorn은 전달 규칙이 PAS여도 온도 내부에서 대칭 갱신을 쓰므로, 논문은 전체 반복이 여기서 분석한 교대형 PAS와 다르다고 명시한다.

표준적인 ε-scaling은 온도를 기하적으로 낮추고 온도마다 Sinkhorn을 여러 번 반복하며, 논문은 위 라이브러리들도 이와 가까운 스케줄을 쓴다고 정리한다. OTT-JAX와 OptimalTransport.jl은 기하적으로 냉각하고, GeomLoss는 $\varepsilon^{1/p}$ 척도에서 기하적으로 줄인다(이 $p$는 원천 분포가 아니라 지수다). POT는 $\varepsilon-\varepsilon^\star$를 지정된 최종 온도를 향해 기하적으로 줄인다. 온도마다 여러 번 반복하는 계단식 스케줄은 앞서 본 대로 $\theta_t=1$인 스텝을 포함하는 Algorithm 1의 특수한 경우다.

Corollary 13은 이런 계단식 스케줄을 다룬다. 양수·비감소이고 무한대로 가는 $\bar\beta_\ell$을 각각 $M_\ell\ge1$번 반복해 만든 스케줄은 $\sum_\ell M_\ell\bar\beta_\ell^{-1}=\infty$이면 (A1)을 만족한다. 이 경우 부분수열이 $\pi^\star$로 수렴한다. 반면 $\bar\beta_{\ell+1}/\bar\beta_\ell=\rho>1$로 고정하면 온도가 바뀔 때마다 상대 증분이 $\rho-1$이다. 따라서 단계 길이와 무관하게 (A2)가 깨지고, Theorem 6의 전체 수렴 보장은 적용되지 않는다.

$\bar\beta_\ell=\beta_0\rho^\ell$이면 조건은 $\beta_0^{-1}\sum_\ell M_\ell\rho^{-\ell}=\infty$이므로, $M_\ell$이 기하 성장을 상쇄해야 한다. 논문이 제시하는 충분한 선택은 $M_\ell=\lceil\rho^\ell/\ell\rceil$로, $M_\ell/\bar\beta_\ell\ge1/(\beta_0\ell)$이 되어 조화급수처럼 발산한다. 반대로 단계 길이 $M$이 상수이고 $\bar\beta_\ell$이 끝없이 기하적으로 커지는 스케줄은 $\sum_t\beta_t^{-1}<\infty$이므로 Proposition 4의 가정에 해당한다. Proposition 4의 진술을 이 경우에 적용하면, 그 스케줄에 대해 극한이 원천 주변분포를 어기는 2×2 문제가 존재한다.

| $\rho$ | $L$ | $\bar\varepsilon_L$ | $M_L$ | $\sum_{\ell=1}^L M_\ell$ |
|---:|---:|---:|---:|---:|
| 1.25 | 31 | $9.90\times10^{-5}$ | 33 | 212 |
| 2 | 10 | $9.77\times10^{-5}$ | 103 | 240 |
| 2 | 12 | $2.44\times10^{-5}$ | 342 | 769 |
| 2 | 15 | $3.05\times10^{-6}$ | 2,185 | 4,756 |
| 2 | 18 | $3.81\times10^{-7}$ | 14,564 | 31,127 |
| 4 | 5 | $9.77\times10^{-5}$ | 205 | 303 |
| 4 | 7 | $6.10\times10^{-6}$ | 2,341 | 3,327 |
| 4 | 8 | $1.53\times10^{-6}$ | 8,192 | 11,519 |

표는 $\beta_0=10$, $\max C-\min C=1$, $M_\ell=\lceil\rho^\ell/\ell\rceil$에서 마지막 단계 $L$까지의 최종 온도와 반복 수다. 최종 온도가 $10^{-4}$ 수준인 세 행을 비교하면 $\rho=1.25,2,4$에서 총 반복이 각각 212, 240, 303이다. 온도를 더 내리면 마지막 단계가 총량을 좌우한다. $\rho=2$, $L=18$에서는 총 31,127회 중 14,564회가 마지막 단계에 몰린다. 논문은 이 충분조건이 상당한 유한 범위에서 계산적으로 감당할 만하지만, 결국 $M_\ell$이 $\bar\beta_\ell$의 기하 성장을 물려받는다고 정리한다. 이 조건은 최악의 경우에 대한 충분조건이며, 필요조건으로 제시된 것은 아니다.
