---
title: "Distilling ODE Solvers of Diffusion Models into Smaller Steps"
seo_title: "D-ODE 논문 리뷰: 확산 ODE solver를 적은 스텝으로 증류하기"
date: 2026-11-26 00:25:47 +0900
permalink: /posts/distilling-ode-solvers-of-diffusion-models-into/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, ode-solvers, knowledge-distillation, sampling]
description: "D-ODE는 사전 학습한 잡음 제거 신경망을 고정한 채, 교사의 여러 갱신을 학생의 한 갱신으로 근사하도록 시점별 계수를 맞춘다. 신경망 평가 횟수가 적을 때 FID가 개선되는 폭은 기본 풀이기와 평가 조건에 따라 달랐다."
related: [ddim, dpm-solver, edm, score-sde]
paper:
  authors: "Sanghwan Kim, Hao Tang, Fisher Yu"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["ETH Zurich", "Carnegie Mellon University"]
  notable_authors: ["Fisher Yu"]
---

## 확률 흐름 ODE의 상태 갱신과 스코어 추정

D-ODE(Distilled-ODE) 풀이기는 확산 모델(diffusion model)에서 교사(teacher)가 여러 번에 나누어 갱신한 시간 구간을 학생(student)의 한 번의 갱신으로 처리한다. 교사와 학생은 동일한 사전 학습 잡음 제거 신경망을 고정해 사용한다. 지식 증류(knowledge distillation)에서 맞추는 값은 학생의 각 갱신에 직전 출력을 얼마나 반영할지 정하는 스칼라 계수다.

전방 확산의 상태 $\boldsymbol{x}_t\in\mathbb{R}^D$는 깨끗한 데이터 $\boldsymbol{x}_0$가 주어졌을 때 평균 $\alpha_t\boldsymbol{x}_0$, 공분산 $\sigma_t^2\boldsymbol{I}$인 가우시안 분포를 따른다(식 (1)). 잡음 스케줄 $(\alpha_t,\sigma_t)$에서 신호 대 잡음비 $\alpha_t^2/\sigma_t^2$는 시간 $t$가 증가함에 따라 엄격히 감소한다. 시간 $t$에서의 주변밀도를 $q_t$라고 하면, [확률 흐름 상미분방정식](/posts/score-sde/)(probability flow ODE)은 $\boldsymbol{x}_T\sim q_T$에서 시작해 시간을 $T$에서 $0$으로 되돌린다. 식 (5)는 이때의 상태 변화를 다음과 같이 정의한다.

$$
d\boldsymbol{x}_t
=
\left[
f(t)\boldsymbol{x}_t
-\frac{1}{2}g^2(t)\nabla_{\boldsymbol{x}}\log q_t(\boldsymbol{x}_t)
\right]dt.
$$

$f(t)$와 $g(t)$는 잡음 스케줄에서 정해진다. 첫 항은 현재 상태에 비례하는 선형 드리프트이고, 둘째 항은 로그 밀도의 기울기인 스코어(score)를 반영한다. 잡음 제거 신경망은 풀이기가 도달한 상태에서 섞인 잡음이나 원래 데이터를 예측하며, 두 유형의 출력 모두 스코어를 추정하는 데 쓰인다. 논문은 적은 갱신으로 전체 시간 구간을 진행할 때 수치 궤적이 목표 궤적에서 벗어날 수 있고, 해당 시점의 데이터가 밀집한 영역 밖에서는 신경망 출력의 신뢰도도 떨어질 수 있다고 지적한다.

[DDIM](/posts/ddim/)과 PNDM은 사전 학습 모델에 적용하는 빠른 샘플링 방법이다. [EDM](/posts/edm/)은 Heun의 2차 방법을 쓰고, [DPM-Solver](/posts/dpm-solver/)와 DEIS는 확산 ODE의 반선형 구조를 이용하는 지수 적분기(exponential integrator) 계열이다. 신경망 평가 횟수(number of function evaluations, NFE)는 갱신마다 사용한 평가를 합산한다. 한 번의 갱신에 들어가는 평가 횟수가 풀이기마다 다르면 같은 NFE에서도 갱신 횟수가 달라질 수 있다. 점진적 증류(progressive distillation)와 일관성 모델(consistency model) 계열은 적은 갱신으로도 샘플을 만들도록 신경망을 추가 학습한다. D-ODE는 이 문제를 풀이기의 갱신 규칙에서 다룬다.

## 현재 출력에 직전 출력과의 차이를 더한다

저자들은 CIFAR-10에서 1,000스텝 DDIM을 실행하고 시점별 잡음 제거 출력 사이의 코사인 유사도를 비교했다. 잡음 예측 모델과 데이터 예측 모델 모두 이웃한 시점의 출력에서 유사도가 1에 가까웠다. 이 관찰이 이미 계산한 출력을 다음 갱신에 활용하는 출발점이다.

![CIFAR-10의 1,000스텝 DDIM에서 시점별 잡음 제거 출력의 코사인 유사도](/assets/img/posts/distilling-ode-solvers-of-diffusion-models-into/figure2.png){: w="700" }
_그림 2. 왼쪽은 잡음 예측 모델, 오른쪽은 데이터 예측 모델이다. 대각선 주변은 서로 가까운 시점의 출력을 비교한 영역이다._

학생의 이산 갱신에서 $\hat{\boldsymbol{x}}_t$는 현재 상태, $\boldsymbol{d}_t=D_\theta(\hat{\boldsymbol{x}}_t,t)$는 잡음 제거 신경망의 출력이다. 샘플링은 큰 시간 인덱스에서 작은 쪽으로 진행하므로 $\boldsymbol{d}_{t+1}$은 직전 갱신에서 계산한 출력이다. 식 (8)처럼 현재 출력과 이력을 자유롭게 가중합하면 학습한 가중치에 따라 합성 출력이 크게 달라질 수 있다. 저자들은 이를 제약하기 위해 식 (9)에서 현재 출력을 기준으로 두고, 이전 출력들과의 차이를 가중해 더한다. 직전 출력 하나로도 교사 샘플링을 증류하기에 충분했다는 관찰에 따라 식 (10)에서는 차분 합의 첫 항만 남긴다.

$$
\begin{aligned}
\boldsymbol{O}_t
&=
\boldsymbol{d}_t
+
\sum_{k=t+1}^{T}\lambda_{k-1}
\bigl(\boldsymbol{d}_t-\boldsymbol{d}_k\bigr)\\
&\approx
\boldsymbol{d}_t
+
\lambda_t\bigl(\boldsymbol{d}_t-\boldsymbol{d}_{t+1}\bigr).
\end{aligned}
$$

식 (10)의 우변으로 한 항 보정 출력 $\widetilde{\boldsymbol{O}}_t:=\boldsymbol{d}_t+\lambda_t(\boldsymbol{d}_t-\boldsymbol{d}_{t+1})$를 정의한다. $\lambda_t=0$이거나 두 출력이 같으면 보정량은 0이다. 배치가 계수를 공유하므로 평균 보정량은 두 시점의 평균 출력 차이에 $\lambda_t$를 곱한 값이다. 저자들은 충분히 큰 배치에서 이웃 시점의 평균 출력 차이가 작다는 점을 설계 근거로 들었다. 고차 풀이기에는 각 시점의 신경망 출력 자리에 해당 풀이기의 고차 근삿값을 넣어 같은 차분 보정을 적용한다.

잡음 예측 D-DDIM의 식 (12)는 DDIM의 식 (11)에 두 번 나오는 $\boldsymbol{d}_t$를 식 (10)의 한 항 보정 출력 $\widetilde{\boldsymbol{O}}_t$로 바꾼 갱신이다.

$$
\hat{\boldsymbol{x}}_{t-1}
=
\alpha_{t-1}
\left(
\frac{\hat{\boldsymbol{x}}_t-\sigma_t\widetilde{\boldsymbol{O}}_t}{\alpha_t}
\right)
+
\sigma_{t-1}\widetilde{\boldsymbol{O}}_t.
$$

괄호 안에서는 현재 상태에서 보정된 잡음 성분을 빼고 $\alpha_t$로 나누어 깨끗한 상태를 추정한다. 괄호 밖에서는 그 추정값과 보정 출력을 다음 시점의 스케줄에 맞춰 합친다. 첫 역방향 갱신에는 아직 직전 출력이 없으므로 차분 보정을 적용하려면 별도의 이력 처리가 필요하다.

## 교사의 끝 상태에 맞추는 시점별 증류

학생이 $t$에서 $t-1$로 한 번 갱신하는 동안, 교사는 $Ct$에서 $C(t-1)$까지 $C$번 갱신한다. 위첨자 $\mathrm{t}$와 $\mathrm{s}$는 각각 교사와 학생을 나타낸다. 식 (13)은 계수 $\lambda_t$를 넣은 학생 풀이기 $S_d(\boldsymbol{d}_t^{(\mathrm{s})},\hat{\boldsymbol{x}}_t^{(\mathrm{s})};\lambda_t)$의 출력과 교사의 끝 상태를 비교한다. 식 (14)는 같은 목적함수를 두 끝 상태의 배치 평균 제곱오차로 쓴다.

$$
\lambda_t^*
=
\arg\min_{\lambda_t}
\mathbb{E}_{\boldsymbol{x}\in B}
\left\|
\hat{\boldsymbol{x}}^{(\mathrm{t})}_{C(t-1)}
-
\hat{\boldsymbol{x}}^{(\mathrm{s})}_{t-1}
\right\|_2^2.
$$

$B$는 계수를 맞추는 데 쓰는 배치다. 손실은 풀이기가 도달한 상태에서 계산하므로, 같은 크기의 출력 보정이라도 풀이기가 상태 갱신에 얼마나 반영하는지에 따라 손실에 미치는 효과가 달라진다.

![교사의 여러 갱신과 학생의 한 갱신이 도달한 상태를 비교하는 D-ODE 증류 과정](/assets/img/posts/distilling-ode-solvers-of-diffusion-models-into/figure1.jpg){: w="700" }
_그림 1. 교사와 학생은 고정된 잡음 제거 신경망을 공유한다. 학생의 계수는 같은 구간 끝에서 두 상태의 차이가 작아지도록 맞춘다._

현재 학생 상태와 두 출력을 고정한 D-DDIM의 한 갱신에서는 식 (12)의 한 항 보정을 전개해 $\lambda_t$의 효과를 계산할 수 있다. $\boldsymbol{u}_t$를 $\lambda_t=0$일 때의 다음 상태로 두면 $\boldsymbol{v}_t$는 계수가 다음 상태를 바꾸는 방향이다.

$$
\begin{aligned}
\hat{\boldsymbol{x}}_{t-1}^{(\mathrm{s})}
&=\boldsymbol{u}_t+\lambda_t\boldsymbol{v}_t,\\
\boldsymbol{v}_t
&=
\left(
\sigma_{t-1}-\frac{\alpha_{t-1}\sigma_t}{\alpha_t}
\right)
(\boldsymbol{d}_t-\boldsymbol{d}_{t+1}).
\end{aligned}
$$

이를 식 (14)에 넣으면 해당 갱신에서 배치가 공유하는 계수 하나의 최소제곱 문제가 된다. 배치의 $i$번째 교사 끝 상태를 $\boldsymbol{y}_{t,i}$라고 하면, 최적 계수는 $\boldsymbol{y}_{t,i}-\boldsymbol{u}_{t,i}$와 $\boldsymbol{v}_{t,i}$의 내적을 배치 전체에서 더한 뒤 $\sum_{i=1}^{|B|}\|\boldsymbol{v}_{t,i}\|_2^2$로 나눈 값이다. 분모가 0이면 배치의 모든 보정 방향이 0이어서 손실이 $\lambda_t$에 무관하다. 이 전개는 학생 상태와 출력을 고정한 한 번의 갱신에 해당한다.

알고리즘 1에서 학생의 총 갱신 횟수는 $T$다. 계수는 첫 배치에서 한 번 추정하며, 첫 배치를 포함해 같은 설정으로 샘플을 생성하는 모든 배치에서 재사용한다. 알고리즘 1의 9행은 추정 계수의 첨자를 $1$부터 $T$까지, 식 (14) 바로 뒤의 설명은 $0$부터 $T-1$까지 표기한다. 식 (14)에서 $\lambda_t^*$가 대응하는 학생 갱신은 $t\to t-1$이다.

```text
각 생성 배치에 대해
    첫 배치이면
        기본 풀이기로 교사를 CT회 갱신하며 중간 상태를 저장
        D-ODE 풀이기로 학생을 T회 갱신해 계수 추정용 상태를 확보
        학생의 각 갱신에 대해 식 (14)로 계수를 추정
    추정한 계수로 학생을 T회 갱신하고 마지막 상태를 저장
```

## 적은 NFE에서 개선 폭은 기본 풀이기에 따라 달랐다

저자들은 조건별로 생성 이미지 5만 장의 프레셰 인셉션 거리(Fréchet Inception Distance, FID)를 계산하고, 서로 다른 시드로 실행한 세 실험의 점수를 평균했다. FID는 낮을수록 좋다. 교사 배율은 $C=10$이고, 계수 추정 배치는 기본 100개다. LSUN bedroom에서는 GPU 메모리 제약으로 25개를 사용했다. 기본 교사인 DDIM은 갱신마다 중간 상태 하나를 내므로 학생의 갱신 결과와 짝을 이루기 쉽다.

**잡음 예측 모델.** 그림 3은 CIFAR-10(32×32)과 CelebA(64×64)에서 DDIM, iPNDM, DPM-Solver3, DEIS3를 각각의 보정형과 비교한다. ImageNet(128×128)과 LSUN bedroom(256×256)에서는 두 3차 풀이기를 각각의 보정형과 비교한다. 평가 지점은 2, 5, 10, 25, 50, 100, 250 NFE이며, 출력이 최소 3개 필요한 DPM-Solver3와 DEIS3는 첫 평가 지점을 3 NFE로 잡았다. CIFAR-10과 CelebA에서는 5 NFE를 넘긴 뒤 D-DDIM의 FID가 기본 DDIM보다 낮았다. 저자들은 2 또는 5 NFE에서 DDIM이 의미 있는 이미지를 만들기 어려웠고 D-DDIM에도 이 한계가 드러났다고 보고했다. iPNDM에서는 2 NFE를 제외한 평가 지점에서 보정형의 FID가 낮았다. D-DPM-Solver3는 매우 적은 NFE에서 기본 다단계 풀이기의 높은 FID를 크게 낮췄고, D-DEIS3도 여러 평가 지점에서 FID를 낮췄다.

**데이터 예측 모델.** 그림 4는 CIFAR-10(32×32), FFHQ(64×64), ImageNet(64×64)에서 DDIM과 Heun 기반 EDM을 각각의 보정형과 비교한다. DDIM 계열은 2, 5, 10, 25, 50, 100, 250 NFE, EDM 계열은 3, 5, 9, 25, 49, 99, 249 NFE에서 평가했다. 적은 NFE 구간에서 D-DDIM과 D-EDM은 각각 기본 풀이기보다 낮은 FID를 보이는 경향이 있었다. 25 NFE의 D-DDIM이 250 NFE의 DDIM과 비슷한 FID를 낸 사례에서 신경망 평가 횟수는 10분의 1이었다. 2 NFE에서는 기본 DDIM의 FID가 조금 낮은 경우도 있었다. NFE가 커지면 기본 풀이기와 보정형의 FID 차이는 줄어드는 경향을 보였다.

저자들은 그림 6의 ImageNet과 FFHQ 예시에서 D-DDIM의 경계와 색 대비가 더 뚜렷했고, D-EDM은 5 NFE에서도 비교적 선명한 물체를 생성했다고 보고했다.

## CIFAR-10에서 FID 3까지 걸린 증류와 생성 시간

표 1은 같은 사전 학습 잡음 제거 신경망을 사용해 CIFAR-10에서 FID 3을 달성한 설정의 시간을 비교한다. 증류와 이미지 5만 장 생성 시간을 합산했으며, 10스텝 DDIM으로 5만 장을 생성하는 시간을 단위 1로 썼다.

| 방법 | 정규화된 총 소요 시간 |
| --- | ---: |
| D-EDM | 2.55 |
| 일관성 증류(CD) | 187.25 |
| 점진적 증류(PD) | 106.16 |

D-EDM은 교사 궤적을 만들고 계수를 맞추는 작업을 첫 배치에서 한 번 수행한다. 저자들은 계수 추정에 보통 CPU로 수 분이 걸린다고 보고했다. CD와 PD의 총시간은 신경망을 갱신하는 증류 구간의 비중이 커서, 적용한 학습 설정에 따라 비교값이 달라질 수 있다.

## 열 번의 갱신에서 비교한 상태 노름과 두 픽셀

궤적 분석은 CIFAR-10 잡음 예측 모델의 표본 1,000개에서 기본 풀이기와 D-ODE 풀이기를 각각 10스텝으로 실행하고, 1,000스텝 DDIM을 기준 궤적으로 삼았다. D-ODE의 상태 노름 변화는 기본 풀이기의 곡선과 비슷했다. 무작위로 고른 두 픽셀의 값을 좌표로 그린 경로는 그림 5에서 보정형이 대체로 기준 궤적에 더 가까웠다.

![CIFAR-10에서 10스텝 풀이기의 상태 노름과 두 픽셀의 경로를 1,000스텝 DDIM과 비교한 결과](/assets/img/posts/distilling-ode-solvers-of-diffusion-models-into/figure5.jpg){: w="800" }
_그림 5. 위 행은 상태 노름의 변화를, 아래 행은 두 픽셀 값이 이루는 경로를 나타낸다. 파란색은 1,000스텝 DDIM, 주황색은 기본 풀이기, 녹색은 보정형이다._

고해상도 생성에서는 한 시점의 상태 전체에 적용하는 계수 하나로는 보정이 충분하지 않을 수 있다. 저자들은 이미지 격자를 나누거나 잠재 공간을 활용해 국소 계수를 두는 방식을 후속 연구 방향으로 제시했다.
