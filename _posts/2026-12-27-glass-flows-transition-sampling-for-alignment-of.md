---
title: "GLASS Flows: Transition Sampling for Alignment of Flow and Diffusion Models"
seo_title: "GLASS Flows 논문 리뷰: 재학습 없이 뽑는 확률적 전이"
date: 2026-12-27 10:00:00 +0900
permalink: /posts/glass-flows-transition-sampling-for-alignment-of/
categories:
  - AI
  - Paper Review
tags: [paper-review, flow-matching, diffusion, reward-alignment, inference-time-scaling]
description: "흐름 매칭·확산 모델의 확률적 전이를 SDE 대신 내부 흐름 매칭 ODE로 뽑는 GLASS Flows 리뷰. 충분통계량으로 사전학습 속도장의 입력과 시각을 바꿔 재학습 없이 전이를 샘플링하고, 이를 추론 시점 보상 정렬에 적용한다."
related: [flow-matching, ddim, ddpm, score-sde, flow-matching-guide-and-code]
paper:
  authors: "Peter Holderrieth, Uriel Singer, Tommi Jaakkola, Ricky T. Q. Chen, Yaron Lipman, Brian Karrer"
  venue: "ICLR 2026"
  presentation: "Oral"
  institutions: ["MIT", "Meta"]
  notable_authors: ["Tommi Jaakkola"]
  arxiv: "https://arxiv.org/abs/2509.25170"
  code: "https://github.com/PeterHolderrieth/glass_flows_tutorial"
---

흐름 매칭(flow matching)과 확산 모델의 추론 시점 보상 정렬(reward alignment)은 현재 상태 하나에서 여러 미래 상태를 뽑는 확률적 전이를 필요로 한다. 이 전이를 뽑는 데 쓰이는 확률미분방정식(SDE) 샘플링은 상미분방정식(ODE) 샘플링보다 효율이 크게 낮고 성능도 뒤처지는 경우가 많다. 그렇다고 ODE로 바꾸면 미래가 하나로 정해져 분기가 사라진다. GLASS(Gaussian Latent Sufficient Statistic) Flows는 전이 분포를 목표로 하는 흐름 매칭 모델을 기존 모델 안에 세워 ODE로 전이를 뽑는다. 이 내부 모델은 재학습 없이, 사전학습된 속도장을 호출할 때 입력과 시각을 바꾸는 것만으로 얻는다.

FLUX로 이미지를 생성한 비교에서 프롬프트 정합성을 재는 GenEval 전체 점수는 ODE가 0.6327, SDE가 0.4435, DDPM과 같은 전이를 GLASS로 뽑은 경우가 0.6357이다. 입자 8개를 쓰는 Feynman-Kac Steering(FKS)의 전이를 GLASS로 바꾼 설정은 CLIP, Pick, HPSv2, ImageReward 네 보상 모두에서 나머지 비교 방법보다 높은 보상을 얻었다.

## SDE 전이가 보상 정렬의 병목이 되는 지점

이 글은 논문의 시간 규약을 따른다. $t=0$이 노이즈, $t=1$이 데이터다. 데이터 $z\in\mathbb{R}^d$를 다음과 같이 노이즈화한다.

$$
x_t=\alpha_t z+\sigma_t\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I_d) \tag{2}
$$

$\alpha_t$는 신호의 크기로 0에서 1까지 증가하고, $\sigma_t$는 노이즈의 크기로 1에서 0까지 감소한다. 두 스케줄은 강한 단조이면서 연속 미분 가능하다고 가정한다. 단조성은 노이즈 수준에서 시각을 역산할 때, 미분 가능성은 속도장과 디노이저를 서로 변환할 때 쓰인다. 흐름 매칭 모델은 이 경로의 주변분포 $p_t$를 따라가는 속도장 $u_t(x)$를 학습한다. ODE $\frac{d}{dt}X_t=u_t(X_t)$를 풀면 각 시각의 표본이 $p_t$를 따른다. 같은 주변분포를 갖는 시간 역전 SDE도 있다.

$$
dX_t=\left[u_t(X_t)+\frac{\nu_t^2}{2}\nabla\log p_t(X_t)\right]dt+\nu_t\,dW_t,\qquad
\nu_t^2=2\frac{\dot\alpha_t}{\alpha_t}\sigma_t^2-2\sigma_t\dot\sigma_t \tag{5}
$$

논문은 스케줄과 관계없이 이 SDE를 푸는 방식을 DDPM 샘플링이라고 부른다. ODE에서는 $x_t$가 정해지면 $x_{t'}$도 정해지지만, SDE에서는 $x_{t'}$가 전이 커널 $p_{t'\mid t}(x_{t'}\mid x_t)$에서 뽑힌다.

보상 정렬의 목표는 보상 함수 $r$로 기울인 분포 $p^r(z)=\frac{1}{Z_r}p_{\mathrm{data}}(z)\exp(r(z))$에서 표본을 얻는 것이다. 대표적인 세 계열이 모두 확률적 전이에 기댄다.

| 계열 | 전이를 쓰는 곳 |
|---|---|
| 순차 몬테카를로(SMC) | 여러 입자를 전이 커널로 전진시키고, 퍼텐셜(예: $\exp(r(x_{t'})-r(x_t))$)에 비례해 재표집한다 |
| 탐색(search) | 전이 표본이 탐색 트리의 가지가 되고, 가치 함수로 노드를 고른다 |
| 유도(guidance) | 속도장에 중간 보상의 그래디언트를 더하고, 근사 오차를 SMC와 SDE 샘플링으로 보정하기도 한다 |

탐색에서 노드를 평가하는 가치 함수도 전이 문제로 돌아온다.

$$
V_t(x_t)=\log\mathbb{E}_{z\sim p_{1\mid t}(\cdot\mid x_t)}\left[\exp(r(z))\right] \tag{8}
$$

기댓값을 취하는 사후분포 $p_{1\mid t}(z\mid x_t)$는 $t'=1$로 가는 DDPM 전이와 같다. 정확히 추정하려면 노드마다 SDE를 여러 번 풀어야 하므로 탐색 방법 대부분은 근사로 대신한다. 정렬 알고리즘은 계산을 더 써서 품질을 올리는데, 그 알고리즘을 쓰기 위해 효율이 낮은 SDE로 옮겨야 하는 모순이 여기서 생긴다. GLASS Flows는 새 정렬 알고리즘을 제안하는 대신 이들이 공유하는 전이 샘플러를 교체한다.

![사전학습 모델의 속도장을 변환해 전이를 뽑는 GLASS Flows의 구조와 보상 정렬 결과 예시](/assets/img/posts/glass-flows-transition-sampling-for-alignment-of/figure1.jpg){: w="700" }
_그림 1. 왼쪽은 내부 시간 s를 따라 가우시안 표본을 전이 표본으로 옮기는 과정, 오른쪽은 보상 정렬에 적용한 예시다 (원문 Figure 1)_

## 상관계수 ρ로 정의하는 전이 커널

$z$를 고정하면 $X_t$와 $X_{t'}$ 각각의 평균과 분산은 식 (2)가 정한다. 남는 자유도는 두 시점의 노이즈가 얼마나 상관되는가, 즉 $\rho\in[-1,1]$ 하나다. 두 시점의 평균 계수와 공분산은 다음과 같다.

$$
\mu=\begin{pmatrix}\alpha_t\\ \alpha_{t'}\end{pmatrix},\qquad
\Sigma=\begin{pmatrix}\sigma_t^2&\rho\sigma_t\sigma_{t'}\\ \rho\sigma_t\sigma_{t'}&\sigma_{t'}^2\end{pmatrix}
$$

$d$개 좌표에 같은 $\mu,\Sigma$를 독립으로 적용하므로 상관은 시간 방향에만 있고 좌표 사이에는 없다. 이 결합분포의 조건부 $p_{t'\mid t}$가 GLASS 전이다.

**DDPM 전이는 이 가족의 한 점이다.** 명제 1에 따르면 $\rho=\frac{\alpha_t\sigma_{t'}}{\sigma_t\alpha_{t'}}$일 때 GLASS 전이는 DDPM 전이와 일치한다. 증명은 DDPM이 마르코프 노이즈화 과정의 역방향이라는 사실을 쓴다. 덜 노이즈화된 $X_{t'}$에 노이즈를 더해 $X_t$를 만들면 $z$가 주어졌을 때의 공분산은 $\frac{\alpha_t}{\alpha_{t'}}\sigma_{t'}^2$이고, 이를 $\rho\sigma_t\sigma_{t'}$와 같게 놓으면 위의 $\rho$가 나온다. 스케줄의 단조성 때문에 $\frac{\sigma_{t'}}{\sigma_t}$와 $\frac{\alpha_t}{\alpha_{t'}}$가 모두 1보다 작아 유효한 상관계수가 된다.

$z$까지 알려졌을 때의 전이는 가우시안이다.

$$
p_{t'\mid t}(x_{t'}\mid x_t,z)=\mathcal{N}\left(x_{t'};\,\bar\alpha z+\bar\gamma x_t,\,\bar\sigma^2 I_d\right) \tag{16}
$$

$$
\bar\gamma=\rho\,\sigma_{t'}\sigma_t^{-1},\qquad
\bar\alpha=\alpha_{t'}-\bar\gamma\alpha_t,\qquad
\bar\sigma^2=\sigma_{t'}^2(1-\rho^2) \tag{17}
$$

식 (17)을 식 (16)의 평균에 대입해 정리하면 $\alpha_{t'}z+\bar\gamma(x_t-\alpha_t z)$가 되며, 부록 B.2의 식 (53)도 같은 형태로 전이를 쓴다. 괄호 안은 $x_t$에 들어 있던 노이즈이므로, $\bar\gamma$는 기존 노이즈를 얼마나 이어받는지를, $\bar\sigma$는 새 노이즈를 얼마나 넣는지를 정한다.

$\rho=1$이면 $\bar\sigma=0$이지만 전이가 결정론적으로 변하지는 않는다. $x_t$만으로는 $z$를 알 수 없어서 실제 전이는 식 (16)을 사후분포 $p_{1\mid t}(z\mid x_t)$로 적분한 것이고, 이 사후분포의 무작위성은 $\rho$와 무관하게 남는다. 논문은 $\rho=1$이 ODE 샘플링에 해당하지 않는다고 명시하며, 시간 간격 $t'-t$와 사후분포의 분산도 전이의 분산을 정하는 데 똑같이 중요하다고 설명한다. 반대로 $t'=1$에서는 $\sigma_{t'}=0$이므로 식 (17)에서 $\bar\gamma=\bar\sigma=0$, $\bar\alpha=1$이 되어 $\rho$가 사라진다. 데이터까지 한 번에 가는 전이는 어떤 $\rho$를 골라도 사후분포 $p_{1\mid t}$ 그 자체다.

## 두 가우시안 측정을 시각 t* 하나로 접기

전이를 만드는 재료는 디노이저(denoiser)다. 디노이저는 $x$를 봤을 때 $z$의 사후 평균이며, 속도장을 재매개변수화하면 바로 얻는다.

$$
D_t(x)=\int z\,p_{1\mid t}(z\mid x)\,dz=\frac{1}{\dot\alpha_t\sigma_t-\alpha_t\dot\sigma_t}\left(\sigma_t u_t(x)-\dot\sigma_t x\right) \tag{14}
$$

내부 흐름에서는 $x_t$와 함께 생성 중인 두 번째 변수도 $z$에 대한 정보를 갖는다. 따라서 두 개의 상관된 측정을 모두 조건으로 하는 사후 평균 $D_{\mu,\Sigma}(\mathbf{x})=\mathbb{E}[z\mid\mathbf{X}=\mathbf{x}]$가 필요하다. 사전학습 모델은 측정 하나를 받도록 학습됐으므로 두 측정을 하나로 줄여야 한다. 그 역할을 충분통계량(sufficient statistic)이 맡는다.

$$
S(\mathbf{x})=\frac{\mu^T\Sigma^{-1}\mathbf{x}}{\mu^T\Sigma^{-1}\mu}
$$

$S$는 두 측정의 가중 평균이며, 분산이 작고 신호 계수가 큰 측정에 더 큰 가중치를 준다. 보조정리 1의 논법은 완전제곱이다. 가우시안 로그우도 $\log p(\mathbf{X}\mid z)$를 $z$에 대해 정리하면 $z$가 들어간 항이 모두

$$
-\frac{(z-S(\mathbf{X}))^2}{2(\mu^T\Sigma^{-1}\mu)^{-1}}
$$

로 묶이고, 나머지는 $z$와 무관한 상수로 빠진다. 사후분포를 정규화할 때 이 상수가 소거되므로 $\mathbf{X}$를 관측하는 것과 $S(\mathbf{X})\sim\mathcal{N}\left(z,(\mu^T\Sigma^{-1}\mu)^{-1}\right)$ 하나를 관측하는 것이 같은 사후분포를 준다. 이 과정에서 $p_{\mathrm{data}}$의 형태는 쓰이지 않는다. 보조정리 1에 필요한 가정은 노이즈가 가우시안이고 $\Sigma$가 양의 정부호라는 것이다. 노이즈가 가우시안이 아니면 로그우도가 $z$의 이차식으로 묶이지 않아 이 논법을 쓸 수 없다.

남은 일은 줄인 측정을 모델이 아는 형식으로 맞추는 것이다. 시각 $t$의 모델 입력은 $z$에 대한 유효 노이즈 분산이 $g(t)=\sigma_t^2/\alpha_t^2$인 측정이다. $\alpha_t$와 $\sigma_t$의 단조성 덕분에 $g$는 역함수를 가지므로, 분산이 일치하는 시각을 찾아 스케일만 맞추면 된다(명제 2).

$$
D_{\mu,\Sigma}(\mathbf{x})=D_{t^{\ast}}\left(\alpha_{t^{\ast}}S(\mathbf{x})\right),\qquad
t^{\ast}=g^{-1}\left((\mu^T\Sigma^{-1}\mu)^{-1}\right)
$$

측정 두 개를 조건으로 하는 디노이저를 네트워크 호출 한 번으로 얻는다. $g^{-1}$은 스케줄에 따라 닫힌 형태로 쓸 수 있다.

| 스케줄 | $\alpha_t,\ \sigma_t$ | $g(t)$ | $g^{-1}(y)$ |
|---|---|---|---|
| 선형 | $t,\ 1-t$ | $\left(\frac{1}{t}-1\right)^2$ | $\frac{1}{1+\sqrt{y}}$ |
| 분산 보존 | $\sqrt{t},\ \sqrt{1-t}$ | $\frac{1}{t}-1$ | $\frac{1}{1+y}$ |

부록 B.6은 분산 폭발 스케줄($\alpha_t=1,\ \sigma_t=\sqrt{t}$)도 싣는데, $g(t)=t$와 $g^{-1}(y)=\frac{1}{y}$를 함께 적고 있다. $g(t)=t$의 역함수는 $y$이므로 이 항목은 그대로 옮기지 말고 직접 유도해야 한다. $\sigma_t$가 $t$와 함께 커지는 것도 앞의 시간 규약과 반대다.

## x_t를 조건으로 하는 내부 ODE의 속도장

내부 시간 $s\in[0,1]$을 새로 두고, $s=0$의 가우시안을 $s=1$의 GLASS 전이로 옮기는 경로를 설계한다.

$$
p_s(\bar x_s\mid x_t,z)=\mathcal{N}\left(\bar x_s;\,\bar\alpha_s z+\bar\gamma x_t,\,\bar\sigma_s^2 I_d\right) \tag{18}
$$

경계 조건은 $\bar\alpha_0=0$, $\bar\alpha_1=\bar\alpha$, $\bar\sigma_1=\bar\sigma$, $\bar\sigma_0^2>0$이다. $s=0$에서는 $z$가 사라져 $x_t$만으로 표본을 뽑을 수 있고, $s=1$에서는 식 (16)과 일치한다. 논문이 자연스러운 선택으로 드는 CondOT 스케줄은 $\bar\alpha_s=s\bar\alpha$, $\bar\sigma_s=(1-s)\bar\sigma_0+s\bar\sigma$다.

속도장은 이 경로를 표본으로 쓴 식을 미분해 얻는다. $\bar X_s=\bar\alpha_s Z+\bar\gamma X_t+\bar\sigma_s\epsilon$을 $s$로 미분하면 $\partial_s\bar\alpha_s Z+\partial_s\bar\sigma_s\epsilon$이 된다. $\epsilon$을 $\bar X_s,Z,X_t$로 바꿔 쓰고 $(X_t,\bar X_s)$에 대한 조건부 기댓값을 취하면 알 수 없는 $Z$가 GLASS 디노이저로 바뀐다.

$$
u_s(\bar x_s\mid x_t,t)=w_1(s)\bar x_s+w_2(s)D_{\mu(s),\Sigma(s)}(x_t,\bar x_s)+w_3(s)x_t \tag{19}
$$

$$
w_1(s)=\frac{\partial_s\bar\sigma_s}{\bar\sigma_s},\qquad
w_2(s)=\partial_s\bar\alpha_s-\bar\alpha_s w_1(s),\qquad
w_3(s)=-\bar\gamma w_1(s) \tag{21}
$$

$w_1$은 노이즈 크기를 스케줄에 맞게 조절하고, $w_2$는 추정한 데이터 방향으로 끌어당긴다. $w_3$은 평균에 고정으로 들어 있는 $\bar\gamma x_t$까지 $w_1$이 함께 줄이거나 키우지 않도록 상쇄한다. 디노이저에 넣을 평균 계수와 공분산은 $x_t$와 $\bar x_s$를 $z$에 대한 두 측정으로 볼 때의 값이다.

$$
\mu(s)=\begin{pmatrix}\alpha_t\\ \bar\alpha_s+\bar\gamma\alpha_t\end{pmatrix},\qquad
\Sigma(s)=\begin{pmatrix}\sigma_t^2&\sigma_t^2\bar\gamma\\ \sigma_t^2\bar\gamma&\bar\sigma_s^2+\bar\gamma^2\sigma_t^2\end{pmatrix} \tag{20}
$$

정리 1은 $\bar X_0\sim\mathcal{N}(\bar\gamma x_t,\bar\sigma_0^2 I_d)$에서 출발해 이 속도장의 ODE를 풀면 $\bar X_1$이 GLASS 전이의 표본이 된다고 말한다. 증명의 마지막 단계는 임의의 시험 함수에 대해 부분적분을 적용해, 조건부 기댓값으로 정의한 $u_s$가 $p_s(\cdot\mid x_t)$의 연속방정식을 만족함을 보이는 것이다. 무작위성은 초기값 $\bar X_0$에만 있고 이후 궤적은 결정론적이다. SDE 전이가 고정된 초기값에서 출발해 증분마다 노이즈를 넣는 것과 반대다.

여기에 보충 유도를 하나 더하면 $t^{\ast}$의 의미가 더 분명해진다. 식 (20)의 $2\times2$ 행렬을 직접 역산하면 다음을 얻는다.

$$
\frac{1}{g(t^{\ast})}=\frac{\alpha_t^2}{\sigma_t^2}+\frac{\bar\alpha_s^2}{\bar\sigma_s^2},\qquad
S=\frac{\frac{\alpha_t}{\sigma_t^2}x_t+\frac{\bar\alpha_s}{\bar\sigma_s^2}(\bar x_s-\bar\gamma x_t)}{\frac{\alpha_t^2}{\sigma_t^2}+\frac{\bar\alpha_s^2}{\bar\sigma_s^2}}
$$

$\bar x_s-\bar\gamma x_t$는 $x_t$의 노이즈와 독립인 두 번째 측정이고, 두 측정의 신호 대 잡음비가 그대로 더해진다. 여기서 두 가지가 따라 나온다.

- $s=0$에서는 $\bar\alpha_0=0$이므로 $t^{\ast}=t$다. CondOT 스케줄에서 $\bar\alpha_s/\bar\sigma_s$는 $s$에 따라 증가하므로 네트워크를 호출하는 시각도 $t$에서 앞으로만 움직인다. 노이즈를 다시 넣어 과거 시각으로 돌아가는 재시작(restart) 샘플링과 다른 점이다.
- $s\to1$의 도착 시각은 $\rho$에 달려 있다. $a=\alpha_t/\sigma_t$, $b=\alpha_{t'}/\sigma_{t'}$로 놓으면 $t'<1$, $\lvert\rho\rvert<1$일 때 $\frac{1}{g(t^{\ast})}=b^2+\frac{(a-\rho b)^2}{1-\rho^2}$이다. DDPM 상관 $\rho=a/b$에서는 $t^{\ast}=t'$에 도착하고, 다른 $\rho$에서는 $t'$를 지나친다. $\rho$는 전이의 상관뿐 아니라 사전학습 모델을 어느 시각 구간에서 호출할지도 바꾼다.

## 전이 하나를 M번의 네트워크 호출로 실행하기

저자들은 Algorithm 1의 최소 구현을 `github.com/PeterHolderrieth/glass_flows_tutorial`에 공개했다. 다음은 그 저장소의 코드가 아니라, Algorithm 1을 선형 스케줄($\alpha_t=t,\ \sigma_t=1-t$)과 CondOT 내부 스케줄에 맞춰 쓴 의사코드다. 행렬 역산 자리에는 위에서 전개한 닫힌 형태를 넣었다.

```python
# 시간 규약: t=0 노이즈, t=1 데이터
# velocity(x, t): 사전학습된 속도장 u_t(x)

def denoise(x, t):
    # 식 (14). 선형 스케줄에서는 분모가 1이 된다
    return x + (1 - t) * velocity(x, t)

def glass_transition(x_t, t, t_next, rho, M, sigma0_bar):
    # 조건: 0 <= t < t_next <= 1, sigma0_bar > 0
    alpha, sigma = t, 1 - t
    alpha_next, sigma_next = t_next, 1 - t_next

    gamma = rho * sigma_next / sigma                 # 식 (17)
    alpha_end = alpha_next - gamma * alpha
    sigma_end = sigma_next * sqrt(1 - rho**2)

    # 무작위성은 이 초기값에만 들어간다
    x_bar = gamma * x_t + sigma0_bar * standard_normal(x_t.shape)

    for m in range(M):
        s = m / M                                    # s <= 1 - 1/M
        a = s * alpha_end
        b = (1 - s) * sigma0_bar + s * sigma_end     # s < 1 이면 양수

        if m == 0:
            z_hat = denoise(x_t, t)                  # s=0 분기
        else:
            precision = alpha**2 / sigma**2 + a**2 / b**2
            S = (alpha / sigma**2 * x_t
                 + a / b**2 * (x_bar - gamma * x_t)) / precision
            t_star = 1 / (1 + sqrt(1 / precision))   # 선형 스케줄의 g^{-1}
            z_hat = denoise(t_star * S, t_star)      # alpha_{t*} = t*

        w1 = (sigma_end - sigma0_bar) / b            # 식 (21)
        w2 = alpha_end - a * w1
        w3 = -gamma * w1
        x_bar = x_bar + (w1 * x_bar + w2 * z_hat + w3 * x_t) / M

    return x_bar
```

데이터를 생성하려면 $0\le t_0<t_1<\cdots<t_K=1$을 정하고 이 함수를 $K$번 이어 호출한다. 재매개변수화 비용은 네트워크 평가에 비해 무시할 수 있으므로 총비용은 $K\cdot M$번의 네트워크 호출이다. 구현에서 틀리기 쉬운 지점은 경계와 정밀도에 몰려 있다.

- **$s=0$ 분기.** $\bar X_0$는 $\bar\gamma x_t$에 독립 노이즈를 더한 값이라 $z$에 대한 추가 정보가 없고, 디노이저는 $D_t(x_t)$와 같다. 첫 전이가 $t=0$에서 출발하면 $\alpha_0=0$이라 정밀도 합까지 0이 되므로, 이 분기가 없으면 $S$의 계산이 0으로 나누기가 된다.
- **$s=1$ 끝점.** $\det\Sigma(s)=\sigma_t^2\bar\sigma_s^2$이므로 $t'=1$ 또는 $\rho=\pm1$이면 $s=1$에서 $\Sigma$가 특이행렬이 되고 $w_1$도 정의되지 않는다. 오일러 적분은 $s\le1-\frac{1}{M}$까지만 평가하므로 문제가 없고, 논문도 $\rho=\pm1$에서 수치 불안정을 겪지 않았다고 보고한다. 끝점을 평가하는 적분기로 바꾸면 이 보호가 사라진다. 논문은 $\Sigma$의 대각에 작은 값을 더하는 방법도 제시한다.
- **정밀도.** 네트워크 평가를 제외한 모든 연산을 float64로 수행하도록 권장한다.
- **분류기 없는 유도(CFG).** 유도 가중치 $w$를 적용한 $u_t^w(x\mid c)=(1+w)u_t(x\mid c)-wu_t(x)$를 원래 속도장으로 간주하고 모든 변환을 그 위에서 수행한다.
- **다른 매개변수화.** 스코어나 노이즈를 예측하는 모델은 먼저 디노이저 $D_t$로 변환한 뒤 같은 절차를 쓴다.

## K=1이면 흐름 매칭, M=1이면 DDIM

이산화 오차가 없고 학습이 완벽하다고 가정하면 $X_{t_k}\sim p_{t_k}$일 때 다음 상태도 $p_{t_{k+1}}$을 따른다. 이 성질은 DDPM 상관뿐 아니라 임의의 $\rho$에서 성립한다. $\rho$를 바꿔도 최종 분포는 그대로이고 중간 상태의 결합 방식만 달라진다.

두 극단은 기존 샘플러와 이어진다. $K=1$이면 $t_0=0$의 조건이 무시되어 표준 [흐름 매칭](/posts/flow-matching/) ODE가 된다. $M=1$에서 CondOT 스케줄을 쓰면 $\bar\sigma_0$가 소거되어 다음 식만 남는다.

$$
\bar x_1=\bar\gamma x_t+\bar\alpha D_t(x_t)+\bar\sigma\epsilon \tag{51}
$$

식 (16)의 $z$ 자리에 사후 평균 $D_t(x_t)$를 넣은 전이다. $\alpha_t=\sqrt{\alpha_t^D}$, $\sigma_t^2=1-\alpha_t^D$, $\rho=\sqrt{1-\frac{(\sigma_{t,t'}^D)^2}{1-\alpha_{t'}^D}}$로 놓으면 [DDIM](/posts/ddim/)의 전이 커널과 같아진다(위첨자 $D$는 DDIM의 매개변수). 식 (16)과 비교하면 $M=1$은 $z$의 불확실성을 점 하나로 바꾼 근사이고, $M$을 늘리면 $\bar x_s$가 움직일 때마다 $z$의 추정을 갱신해 사후분포의 퍼짐을 반영한다고 해석할 수 있다. 총예산 $K\cdot M$이 고정되면 $K$를 늘릴수록 확률적 분기의 기회가 많아지고, $M$을 늘릴수록 전이 하나의 적분이 정밀해진다.

사후분포에서 $z$를 먼저 뽑고 식 (16)으로 $x_{t'}$를 뽑는 두 단계 방식도 적분 관계로는 같은 전이를 정의한다. 그러나 저자들이 시험한 결과 이 경로는 $x_{t'}$로 바로 가는 GLASS 전이보다 성능이 크게 낮았다.

## 적은 스텝에서 갈리는 사후분포와 가치 함수 추정

첫 실험은 가장 먼 전이인 사후분포 $p_{1\mid t}$를 대상으로 한다. ImageNet256에서 학습한 DiT/SiT 모델로 이미지를 만들고 시각 $t$까지 노이즈화한 뒤, DDPM 샘플링과 GLASS Flows로 각각 복원한다. $t$와 스텝 수 $M$의 조합마다 이미지 5만 장으로 FID를 측정했고, 같은 스텝 수에서 GLASS Flows의 FID가 더 낮았다. $M=200$에서는 두 방법 모두 고품질 표본을 냈다.

이 이득이 가치 함수 추정으로 이어지는지도 확인했다. 보상은 ResNet ImageNet 분류기의 로그우도이고, 기준값은 $M=200$으로 뽑은 표본 200개로 계산했다. 적은 스텝에서 GLASS Flows의 추정값이 기준값과 더 높은 상관을 보였다.

![사후분포 복원 예시, 스텝 수에 따른 FID, 가치 함수 추정의 상관계수를 DDPM과 GLASS로 비교한 그래프](/assets/img/posts/glass-flows-transition-sampling-for-alignment-of/figure2.jpg){: w="700" }
_그림 2. 왼쪽은 t=0.2, M=6의 복원 예시, 가운데는 FID, 오른쪽은 가치 함수 추정의 상관계수다 (원문 Figure 2)_

차이는 노이즈가 많고 스텝이 적은 구간에 집중된다. $t=0.7$에서는 사후분포의 분산이 작아 어느 방법이든 적은 스텝으로도 쓸 만한 복원이 나왔다. 논문은 탐색 알고리즘 자체를 실험하지 않았지만, 이 결과에 비추면 탐색에서의 이득은 궤적 초반의 노드 평가에서 클 것으로 추정할 수 있다.

## 다섯 번의 GLASS 전이로 생성한 이미지와 ODE의 비교

다음 실험은 GLASS 전이를 이어 붙여 처음부터 이미지를 생성한다. SiT와 FLUX의 모든 방법에 총 50회의 네트워크 평가(NFE)를 쓰고, GLASS는 이를 등간격 전이 5회에 10스텝씩 배정한다. FLUX의 해상도는 768×1360이다. 표의 GLASS (DDPM)은 명제 1의 $\rho$를 쓰되 ODE로 뽑는 방식이며, SDE (DDPM)과 목표 전이는 같고 샘플러가 다르다.

| 방법 | SiT FID | FLUX CLIP | FLUX Pick | FLUX HPSv2 | FLUX ImageReward |
|---|---:|---:|---:|---:|---:|
| ODE | 2.34 | 33.82 | 22.80 | 0.291 | 1.060 |
| SDE (DDPM) | 4.36 | 33.70 | 22.55 | 0.287 | 1.017 |
| GLASS (DDPM) | 2.58 | 33.81 | 22.73 | 0.273 | 1.079 |
| GLASS (ρ = 0.4) | 2.54 | 33.90 | 22.72 | 0.293 | 1.049 |

_FID는 낮을수록, 나머지 지표는 높을수록 좋다 (원문 Table 4)._

FLUX가 프롬프트의 객체, 색, 위치, 개수를 맞췄는지는 같은 50 NFE 조건에서 GenEval로 따로 측정했다.

| 방법 | 전체 | 객체 1개 | 객체 2개 | 색 | 색 속성 | 위치 | 개수 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ODE | 0.6327 | 0.9843 | 0.8005 | 0.7154 | 0.4313 | 0.1900 | 0.6719 |
| SDE (DDPM) | 0.4435 | 0.6938 | 0.4596 | 0.5186 | 0.2720 | 0.1200 | 0.5969 |
| GLASS (DDPM) | 0.6357 | 0.9812 | 0.8030 | 0.7074 | 0.4746 | 0.1475 | 0.7031 |
| GLASS (ρ = 0.4) | 0.6304 | 0.9844 | 0.7904 | 0.7101 | 0.4449 | 0.1400 | 0.7125 |

_모든 항목은 높을수록 좋다 (원문 Table 3)._

샘플러의 효과는 목표 전이가 같은 SDE (DDPM)과 GLASS (DDPM)을 비교하면 드러난다. GenEval 전체 점수는 0.4435에서 0.6357로 올라가고, SiT의 FID는 4.36에서 2.58로 내려간다. HPSv2만은 SDE의 0.287보다 낮은 0.273이다.

ODE와의 비교는 지표마다 갈린다. SiT의 FID는 두 GLASS 설정 모두 ODE의 2.34에 미치지 못했다. GenEval 전체 점수는 ODE와 비슷하지만 세부 항목을 보면 위치는 ODE보다 낮고, 색 속성과 개수는 높다. 논문의 "ODE와 동등하다"는 평가는 전체 점수를 기준으로 읽어야 한다.

![SiT와 FLUX에서 ODE, DDPM, GLASS 샘플링의 품질을 비교한 결과와 생성 예시](/assets/img/posts/glass-flows-transition-sampling-for-alignment-of/figure3.jpg){: w="700" }
_그림 3. 왼쪽의 FLUX 생성 예시에서 DDPM 표본이 더 흐리다. 가운데는 SiT의 FID, 오른쪽은 FLUX의 GenEval 점수다 (원문 Figure 3)_

DreamSim으로 잰 표본 다양성은 100 NFE에서 DDPM, ODE, GLASS가 비슷했다. 세 방법이 같은 분포를 목표로 한다는 이론과 맞는 결과다.

$\rho$의 영향은 두 방식으로 조사했다. 하나는 모든 전이에 같은 상수를 쓰는 것이고, 다른 하나는 DDPM 상관을 거듭제곱한 $\rho=\left(\frac{\alpha_t\sigma_{t'}}{\sigma_t\alpha_{t'}}\right)^{\kappa}$이다. 거의 모든 설정이 ODE 수준의 성능을 냈고 차이는 작았다. 저자들은 상수 가운데 GenEval이 가장 좋았던 $\rho=0.4$와 이론적으로 중요한 DDPM 상관($\kappa=1$)을 이후 실험에 사용했다.

논문 본문은 FLUX에서 $\rho=0.4$가 가장 좋았다고 적지만, 생성 품질만으로 DDPM 상관보다 낫다고 보기는 어렵다. 위 GenEval 표에서는 GLASS (DDPM)이 0.6357, $\rho=0.4$가 0.6304이고, 그림 4에서도 $\kappa=1$의 GenEval이 $\rho=0.4$보다 조금 높다. 저자들도 최적의 $\rho$가 데이터와 모델에 따라 달라질 수 있다고 적는다.

![상수 상관계수와 DDPM 기반 시간 의존 상관계수에 대한 GenEval 및 다양성 절제 실험](/assets/img/posts/glass-flows-transition-sampling-for-alignment-of/figure7.png){: w="700" }
_그림 4. 왼쪽은 상수 ρ, 오른쪽은 지수 κ를 바꾼 결과다. κ=1이 DDPM 상관이며, 두 그래프의 세로축 범위는 서로 다르다 (원문 Figure 7)_

## FKS의 SDE 전이를 GLASS로 바꿨을 때

FKS는 여러 입자를 전진시키면서 보상에 따라 재표집하는 SMC 방법이다. 저자들은 재표집 사이의 전이만 SDE에서 GLASS로 교체하고, 기반 모델을 FLUX로 바꾼 것 외에는 선행 연구의 하이퍼파라미터를 유지했다. 비교 대상인 Best-of-N(BoN)은 이미지 N장을 독립으로 뽑아 보상이 가장 높은 것을 고른다. 입자 수는 8이고, 50 NFE를 쓰는 Flow baseline을 제외한 모든 행이 400 NFE를 쓴다. 보상만 올리고 실제 품질을 잃는 보상 해킹을 확인하려고 보상 모델마다 GenEval을 함께 측정했다.

| 방법 | CLIP | GenEval | Pick | GenEval | HPSv2 | GenEval | ImageReward | GenEval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flow baseline | 34.9 | 63.2 | 23.4 | 63.2 | 0.302 | 63.2 | 0.88 | 63.2 |
| BoN-SDE | 36.9 | 60.8 | 23.1 | 63.5 | 0.303 | 60.9 | 1.16 | 65.3 |
| BoN-ODE | 38.5 | 70.6 | 23.8 | 69.3 | 0.315 | 69.8 | 1.31 | 71.8 |
| FKS-SDE (DDPM) | 39.0 | 64.1 | 23.4 | 63.0 | 0.295 | 63.6 | 1.19 | 63.8 |
| BoN-GLASS (DDPM) | 38.6 | 70.8 | 23.8 | 71.5 | 0.316 | 68.8 | 1.33 | 71.8 |
| BoN-GLASS (ρ = 0.4) | 38.8 | 71.8 | 23.8 | 69.9 | 0.316 | 69.1 | 1.32 | 71.9 |
| FKS-GLASS (DDPM) | 39.7 | 70.5 | **24.1** | 68.8 | 0.317 | 68.3 | 1.37 | 68.2 |
| FKS-GLASS (ρ = 0.4) | **39.8** | **72.6** | **24.1** | **72.2** | **0.318** | **70.3** | **1.40** | **74.3** |

_각 보상 열 오른쪽의 GenEval은 그 보상으로 정렬한 표본의 점수다 (원문 Table 1)._

먼저 볼 것은 FKS-SDE와 BoN-ODE다. 더 정교한 FKS가 Pick, HPSv2, ImageReward에서 단순한 BoN-ODE보다 낮다. CLIP에서는 39.0으로 BoN-ODE의 38.5를 넘지만 GenEval이 64.1로 BoN-ODE의 70.6보다 낮다. 저자들은 SDE 대신 ODE를 쓰는 이득이 Best-of-N 대신 SMC를 쓰는 이득보다 크기 때문이라고 설명한다. 전이를 GLASS로 바꾸면 둘 중 하나를 고를 필요가 없어지고, FKS-GLASS ($\rho=0.4$)는 네 보상과 각각의 GenEval에서 모두 BoN-ODE를 앞선다.

$\rho$의 선택은 이 실험에서 더 크게 작용한다. FKS-GLASS (DDPM)은 보상에서는 BoN-ODE를 앞서지만 GenEval은 네 경우 모두 BoN-ODE보다 낮다. ImageReward로 정렬한 경우 BoN-ODE가 71.8, FKS-GLASS (DDPM)이 68.2, $\rho=0.4$가 74.3이다. 단독 샘플링에서 두 $\rho$의 차이가 작았던 것과 대조적이므로, FKS에 적용할 때는 $\rho$를 별도로 조정할 근거가 된다.

PartiPrompts에서는 네 보상으로 각각 정렬하고 네 보상으로 모두 평가한 16개 값을 순위와 정규화 점수로 집계했으며, 여기서도 FKS-GLASS가 가장 좋은 성능을 냈다. 추가 비용이 없다는 논문의 주장은 같은 NFE에서 전이 샘플러만 교체할 때의 이야기다. 50 NFE의 기본 샘플링과 비교하면 정렬 자체가 400 NFE를 요구한다.

## 보상 그래디언트를 내부 속도장에 더하기

유도도 같은 재매개변수화로 옮겨진다. 기울인 분포의 디노이저는 $D_t^r(x)=D_t(x)+\frac{\sigma_t^2}{\alpha_t}\nabla V_t(x)$이고, 가치 함수는 $V_t(x)\approx\beta_t r(D_t(x))$로 근사한다. 이를 명제 2와 식 (19)에 넣으면 보정항 하나가 더해진다.

$$
u_s^r(\bar x_s\mid x_t,t)=u_s(\bar x_s\mid x_t,t)+\beta_{t^{\ast}}\frac{\sigma_{t^{\ast}}^2}{\alpha_{t^{\ast}}}w_2(s)\left.\nabla_y r(D_{t^{\ast}}(y))\right|_{y=\alpha_{t^{\ast}}S(x_t,\bar x_s)} \tag{50}
$$

그래디언트를 평가하는 위치는 $\bar x_s$가 아니라 네트워크에 실제로 넣는 입력 $\alpha_{t^{\ast}}S$다. 가치 함수의 추정이 완벽하면 $\beta_t=1$이 최적이지만, 근사는 사후분포 전체의 기댓값을 사후 평균 한 점의 보상으로 바꾼 것이라 논문은 $\beta_t$의 조정을 권한다.

FLUX에서는 이 그래디언트가 메모리에 걸린다. 80GB A100에서 혼합 정밀도를 써도 역전파가 메모리를 초과해, 저자들은 해상도를 낮추고 디노이저를 계산 그래프에서 분리한 뒤 그 출력 지점에서 그래디언트를 구했다. VAE 디코더와 보상 모델만 역전파하고 디노이저의 야코비안은 버리는 근사다. 유도는 $t\in[0.2,0.7]$에서만 적용한다고 설명하는데, 같은 문장의 앞부분은 이 구간에서 $c_t=0$이라고 적어 서로 맞지 않는다. 재현할 때 확인이 필요하다. 낮춘 해상도도 본문은 672×672, 부록은 676×676으로 다르게 적혀 있다.

FKS-GLASS에 ImageReward 유도를 더한 결과는 다음과 같다. 해상도가 달라 앞의 FKS 표와 직접 비교할 수 없다.

| 방법 | ImageReward | GenEval |
|---|---:|---:|
| Flow baseline | 0.88 | 63.8 |
| FKS-GLASS | 1.45 | 72.7 |
| FKS-GLASS + 유도 | **1.52** | **73.1** |

_두 지표 모두 높을수록 좋다 (원문 Table 2)._

입자 없이 유도만 쓴 결과는 더 복합적이다. 50스텝으로 샘플링했고, 유도 강도는 $c_t=\lambda\nu_t^2/2$, $\lambda=0.4$다.

| 방법 | CLIP | GenEval | Pick | GenEval | HPSv2 | GenEval | ImageReward | GenEval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flow baseline | 34.9 | 63.8 | 23.4 | 63.8 | 0.302 | 63.8 | 0.884 | 63.8 |
| SDE baseline | 34.7 | 57.0 | 22.9 | 57.0 | 0.280 | 57.0 | 0.621 | 57.0 |
| Flow 유도 | 37.3 | 63.0 | 24.3 | 63.4 | 0.320 | 63.0 | 1.387 | 62.7 |
| SDE 유도 | 36.9 | 60.1 | 23.5 | 61.2 | 0.294 | 60.9 | 1.267 | 61.3 |
| GLASS 유도 | 36.6 | 63.4 | 23.9 | 63.6 | 0.314 | 63.9 | 1.315 | 64.7 |

_유도 행에서 각 보상 열 오른쪽의 GenEval은 그 보상으로 유도한 표본의 점수다 (원문 Table 5)._

보상 값만 보면 Flow 유도가 네 경우 모두 가장 높다. GLASS 유도는 네 경우 모두 유도 방법 중 GenEval이 가장 높지만, 유도하지 않은 Flow baseline의 63.8을 넘은 것은 HPSv2(63.9)와 ImageReward(64.7)뿐이고 CLIP과 Pick에서는 약간 낮다. 원문 표의 설명은 GLASS 유도가 GenEval과 보상을 모두 개선한다고 적지만, CLIP과 Pick의 GenEval에는 맞지 않는다.

같은 $\lambda$라도 방법마다 효과가 달라, 저자들은 강도를 바꿔 가며 곡선으로도 비교했다. 세 곡선이 겹치는 구간 중 ImageReward가 1.6보다 낮은 곳에서는 GLASS의 GenEval이 가장 높다. 이미지 아티팩트가 나타난다고 표시된 1.6 이상에서는 ODE가 GLASS를 앞서는 지점도 있으므로, GLASS의 우위는 유도 강도가 지나치지 않은 범위의 결과로 읽어야 한다.

![유도 강도를 바꿀 때 ImageReward와 GenEval의 관계를 ODE, SDE, GLASS로 비교한 그래프](/assets/img/posts/glass-flows-transition-sampling-for-alignment-of/figure8.png){: w="600" }
_그림 5. 유도 강도에 따른 ImageReward와 GenEval. 붉은 영역은 아티팩트가 나타나는 구간이며, 이 지표들은 아티팩트를 제대로 포착하지 못한다 (원문 Figure 8)_

## 연속 시각 t*를 요구하는 샘플러의 적용 범위

**모델의 시간 매개변수화.** $t^{\ast}$는 연속값이라 이산 시각에서만 학습한 모델에는 학습 범위 밖의 입력이 된다. 저자들이 선행 FKS 연구와 다른 기반 모델을 쓴 이유 중 하나도 이것이다. 이산시간 모델에는 $t,t'$와 $t^{\ast}(s)$가 모두 학습 격자에 놓이도록 내부 시각 $s$를 제한하면 적용할 수 있다. 일반적인 스케줄에서는 허용되는 $s$의 집합에 닫힌 형태가 없어 수치적으로 구해야 한다.

**정확성의 의미.** 정리 1은 연속시간 ODE와 정확한 디노이저를 전제하므로, 실제 표본에는 유한한 $M$의 이산화 오차와 사전학습 모델의 오차가 남는다. 논문은 GLASS 전이의 이산화 오차가 SDE보다 작다고 설명한다. 이를 직접 뒷받침하는 실험은 ImageNet256 모델의 사후분포 샘플링이며, 여기서 확인된 것은 같은 스텝 수의 DDPM 샘플링보다 FID가 낮았다는 결과다. 다른 모델과 전이에서도 같은 폭의 차이가 난다는 뜻은 아니다. 목표 분포는 사전학습 모델이 정하므로, 모델이 잘못 배운 분포는 GLASS로도 고쳐지지 않는다.

**검증한 영역.** 실험은 ImageNet256과 텍스트-이미지 생성에서 이뤄졌다. 전이와 속도장을 도출하는 데 필요한 조건은 가우시안 확률 경로와 연속 미분 가능한 단조 스케줄이므로 다른 모달리티에도 형식상 적용할 수 있지만, 적은 스텝에서의 이득이 유지되는지는 이 실험만으로 알 수 없다. $\rho$도 FLUX에서 고른 값이며, 저자들은 $\rho$를 학습하거나 동적으로 조절하는 방법을 후속 과제로 남긴다.

가까운 연구 가운데 TADA는 같은 충분통계량 원리를 증강된 상태 공간의 샘플링 가속에 썼고, Transition Matching은 사전학습과 네트워크 구조를 바꿔 전이를 학습한다. GLASS Flows는 이미 학습된 모델의 추론 단계만 바꾼다는 점에서 구별된다. 논문은 보상 미세조정에서 탐색용으로 쓰는 SDE 샘플링과 SDE 기반 이미지 편집도 교체 대상으로 제안하지만, 이 적용은 실험이 아니라 향후 과제다.
