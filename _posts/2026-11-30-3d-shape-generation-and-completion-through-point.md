---
title: "3D Shape Generation and Completion through Point-Voxel Diffusion"
seo_title: "Point-Voxel Diffusion 논문 리뷰: 3D 형상 생성과 완성"
date: 2026-11-30 02:46:14 +0900
permalink: /posts/3d-shape-generation-and-completion-through-point/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-model, point-cloud, shape-completion, 3d-generation]
description: "Point-Voxel Diffusion은 3D 점군 좌표의 잡음을 제거해 형상을 생성하고, 부분 관측을 고정한 채 여러 복원 후보를 샘플링한다. 점·복셀 표현이 생성에 쓰이는 방식과 실험에서 복원 지표가 엇갈린 이유를 살펴본다."
related: [ddpm, lion-latent-point-diffusion-models-for-3d-shape]
paper:
  authors: "Linqi Zhou, Yilun Du, Jiajun Wu"
  venue: "ICCV 2021"
  institutions: ["Stanford University", "MIT"]
  notable_authors: ["Jiajun Wu"]
---

## 단일 깊이 관측에서 가능한 의자 형상

의자의 뒷면만 보이는 깊이 영상에서는 팔걸이가 있는 의자와 없는 의자가 모두 관측과 들어맞을 수 있다. Point-Voxel Diffusion(PVD)은 3D 점군(point cloud)의 좌표에 확산(diffusion)을 적용해 가우시안 잡음에서 전체 형상을 생성한다. 부분 관측이 주어지면 관측점의 좌표를 고정한 채 나머지 점을 샘플링해 같은 입력에서도 여러 복원 후보를 얻을 수 있다. [PVD 프로젝트 페이지](https://alexzhou907.github.io/pvd)

## 점 좌표의 확산과 복셀 합성곱

복셀(voxel) 격자에서는 3D 합성곱으로 공간 이웃을 처리할 수 있지만, 조밀한 격자의 셀 수는 한 축 해상도의 세제곱으로 증가한다. 점군은 표면 위의 위치를 좌표로 나타내며, 점의 나열 순서가 바뀌어도 같은 형상을 표현한다. PVD는 [잡음 제거 확산 확률 모델(DDPM)](/posts/ddpm/)을 점군에 적용한다. 확산 상태와 최종 출력은 점 좌표로 유지하고, 잡음 예측에 사용하는 Point-Voxel CNN 내부에서는 점을 복셀화해 이웃의 공간 정보를 3D 합성곱으로 처리한다.

PointFlow 계열은 형상 수준 분포와 점 수준 분포를 따로 모델링한다. PVD의 무조건 생성은 전체 점군을 하나의 확산 상태로 두고 매 역전이에서 모든 점의 좌표를 갱신한다. 이 과정에는 별도의 형상 인코더가 필요하지 않다.

## 순방향 잡음의 누적과 역전이의 학습 표적

깨끗한 점군 $x_0$와 단계 $t$에서 잡음이 섞인 점군 $x_t$는 각각 $N\times3$ 배열이다. 행은 점, 열은 $x,y,z$ 좌표를 나타낸다. 가우시안 공분산에 쓰이는 $I$는 배열을 펼친 $3N$개 좌표에 대응하는 항등행렬이다. $T$는 전체 단계 수이고, $\beta_t$는 미리 정한 증가 잡음 스케줄의 $t$번째 값이다.

식 (1)에서 순방향 경로 $q(x_{0:T})$는 데이터 분포 $q(x_0)$에서 출발해 순방향 전이 $q(x_t\mid x_{t-1})$를 차례로 적용한다. 생성 경로 $p_\theta(x_{0:T})$는 표준 가우시안 사전분포 $p(x_T)$에서 출발해 생성 전이 $p_\theta(x_{t-1}\mid x_t)$를 역순으로 적용한다. 식 (2)는 두 전이를 다음과 같이 정의한다.

$$
\begin{aligned}
q(x_t\mid x_{t-1})
&=\mathcal N\!\left(\sqrt{1-\beta_t}\,x_{t-1},\,\beta_t I\right),\\
p_\theta(x_{t-1}\mid x_t)
&=\mathcal N\!\left(\mu_\theta(x_t,t),\,\sigma_t^2 I\right).
\end{aligned}
$$

순방향 전이는 이전 좌표에 $\sqrt{1-\beta_t}$를 곱하고 좌표별 분산이 $\beta_t$인 잡음을 더한다. 생성 전이에서는 네트워크의 예측값으로 이전 상태의 평균 $\mu_\theta$를 계산한다. 논문은 생성 전이의 분산에 $\sigma_t^2=\beta_t$를 사용한다.

![점군에 잡음을 더하는 순방향 과정과 잡음에서 점군을 생성하는 역방향 과정](/assets/img/posts/3d-shape-generation-and-completion-through-point/figure2.png){: w="500" }
_그림 2. 왼쪽의 $x_T$에서 오른쪽의 $x_0$로 가는 경로가 생성 과정이다. 순방향 확산은 반대 방향으로 진행한다._

식 (2)를 반복 전개하면 중간 상태를 모두 만들지 않고도 임의 시점의 학습 입력을 얻을 수 있다. $\alpha_t=1-\beta_t$, $\tilde\alpha_t=\prod_{s=1}^{t}\alpha_s$, $\tilde\alpha_0=1$로 두면 평균에서 $x_0$에 곱하는 계수는 단계별 $\sqrt{\alpha_s}$의 곱인 $\sqrt{\tilde\alpha_t}$다. 누적 잡음 분산은 $\alpha_t(1-\tilde\alpha_{t-1})+\beta_t=1-\tilde\alpha_t$가 된다. 따라서 표준 가우시안 잡음 $\epsilon$을 한 번 뽑아 $x_t$를 계산할 수 있다.

$$
x_t=\sqrt{\tilde\alpha_t}\,x_0+\sqrt{1-\tilde\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
$$

고정된 $x_0$의 주변우도 $p_\theta(x_0)$는 비율 $p_\theta(x_{0:T})/q(x_{1:T}\mid x_0)$를 순방향 경로 $q(x_{1:T}\mid x_0)$에 대해 평균한 값이다. 로그는 오목함수이므로 옌센 부등식에 따라 이 평균에 로그를 취한 값은 로그 비율의 평균 이상이다. 이를 데이터 분포 $q(x_0)$에 대해서도 평균하면 식 (3)의 변분 하한(variational lower bound)을 얻는다.

$$
\mathbb E_{q(x_0)}[\log p_\theta(x_0)]
\ge
\mathbb E_{q(x_{0:T})}\!\left[
\log\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}
\right].
$$

식 (1)을 대입하면 가우시안 사전분포와 순방향 경로에서 나온 로그 항은 $\theta$에 대해 상수다. 식 (4)는 각 생성 전이의 로그 확률 $\log p_\theta(x_{t-1}\mid x_t)$을 합산하고 순방향 경로에 대해 평균한 값을 최대화한다. 학습 중에는 $x_0$를 알고 있으므로 단계별 표적에 해당하는 사후분포 $q(x_{t-1}\mid x_t,x_0)$를 계산할 수 있다. 식 (5)의 사후 평균 $m_t$와 공분산 $\Sigma_t$는 다음과 같다.

$$
\begin{aligned}
m_t
&=\frac{\sqrt{\tilde\alpha_{t-1}}\beta_t}{1-\tilde\alpha_t}\,x_0
+\frac{\sqrt{\alpha_t}(1-\tilde\alpha_{t-1})}{1-\tilde\alpha_t}\,x_t,\\
\Sigma_t
&=\frac{1-\tilde\alpha_{t-1}}{1-\tilde\alpha_t}\,\beta_t I.
\end{aligned}
$$

사후 평균은 깨끗한 좌표 $x_0$와 잡음이 섞인 좌표 $x_t$의 가중합이다. 생성 순서에서 마지막 전이 $x_1\to x_0$에 해당하는 $t=1$을 대입하면 $\tilde\alpha_0=1$이므로 사후 평균은 $x_0$, 공분산은 0이다. 이때 학습 표적의 확률 질량은 이미 조건으로 주어진 $x_0$에 집중된다.

## 잡음 회귀와 점군 좌표의 샘플링

식 (5)에 $x_0=(x_t-\sqrt{1-\tilde\alpha_t}\,\epsilon)/\sqrt{\tilde\alpha_t}$를 대입하면 사후 평균을 $x_t$와 $\epsilon$으로 쓸 수 있다. $x_t$의 두 계수를 합치면 $1/\sqrt{\alpha_t}$가 되고, $\epsilon$의 계수는 $-\beta_t/(\sqrt{\alpha_t}\sqrt{1-\tilde\alpha_t})$가 된다. 모델은 같은 식에 예측 잡음 $\epsilon_\theta(x_t,t)$를 넣어 생성 전이의 평균을 계산한다. 이 재매개변수화(reparameterization)를 쓰면 학습 입력 $x_t$를 만들 때 사용한 $\epsilon$을 그대로 회귀 표적으로 삼을 수 있다.

식 (4)의 단계별 음의 로그우도를 학습 사후분포에 대해 평균하면, 고정 분산 $\sigma_t^2$에서 평균을 학습하는 항은 $\|m_t-\mu_\theta\|^2/(2\sigma_t^2)$다. 마지막 단계의 학습 사후분포는 $x_0$에 집중되므로 그 단계의 평균 음의 로그우도는 $-\log p_\theta(x_0\mid x_1)$이다. 평균 오차를 잡음 오차로 바꾸면 시간별 가중치 $\beta_t^2/[2\sigma_t^2\alpha_t(1-\tilde\alpha_t)]$가 나온다. 논문의 식 (6)은 이 가중치를 생략한 제곱 오차로 같은 네트워크를 학습한다. 네트워크는 $t$를 함께 받아 점 좌표와 같은 형태의 잡음을 예측한다.

$$
\|\epsilon-\epsilon_\theta(x_t,t)\|^2,
\qquad \epsilon\sim\mathcal N(0,I).
$$

생성에서는 $x_T$를 표준 가우시안에서 뽑고, $t=T,\ldots,1$ 순서로 식 (7)을 적용한다.

$$
x_{t-1}
=
\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{1-\alpha_t}{\sqrt{1-\tilde\alpha_t}}\epsilon_\theta(x_t,t)\right)
+\sqrt{\beta_t}\,z,
\qquad z\sim\mathcal N(0,I).
$$

분모의 $\sqrt{1-\tilde\alpha_t}$는 현재 좌표에 누적된 잡음의 스케일이다. 마지막 항의 $\sqrt{\beta_t}$는 모델이 정한 생성 전이의 표준편차이며, 식 (7)에 적힌 마지막 전이의 분산은 $\beta_1$이다. 한 전이의 결과가 다음 전이의 입력이므로 이 식으로 점군 하나를 생성할 때 네트워크를 $T$회 순차 실행한다.

## 관측점 고정과 자유점의 역전이

완성할 점군의 $N$개 행을 관측점 $z_0\in\mathbb R^{M\times3}$와 자유점(free points) $\tilde x_t\in\mathbb R^{(N-M)\times3}$으로 나누면 시점 $t$의 전체 입력은 $x_t=(z_0,\tilde x_t)$다. 식 (8)의 순방향 가우시안 전이는 자유점에만 적용된다. 생성 전이의 평균은 관측점을 포함한 입력에서 계산하며, 관측점은 두 경로 모두에서 처음 좌표를 유지한다.

식 (9)는 관측점에 조건을 건 자유점 역전이의 로그 확률을 합산한다. 식 (10)에서는 무조건 생성과 같은 구조의 네트워크에 관측점과 잡음이 섞인 자유점을 함께 넣는다. 관측점에 해당하는 출력 행을 마스킹하고 자유점의 예측 잡음과 실제로 더한 잡음 사이의 제곱 오차를 계산한다.

$$
\mathcal L_t=\|\epsilon-\epsilon_\theta(\tilde x_t,z_0,t)\|^2,
\qquad \epsilon\sim\mathcal N(0,I).
$$

샘플링 때는 갱신한 자유점을 처음의 $z_0$와 매번 결합해 다음 단계에도 같은 관측을 제공한다. 자유점의 초기 잡음을 다시 뽑으면 같은 관측을 조건으로 다른 후보를 얻을 수 있다.

```text
free ← 자유점 N − M개의 좌표를 표준 가우시안에서 초기화
for t = T, …, 1:
    state ← 행 방향으로 결합(z0, free)
    noise ← Point-Voxel CNN의 잡음 예측(state, t)
    free ← 식 (7)의 역전이(free, noise의 자유점 행, t)
return 행 방향으로 결합(z0, free)
```

## ShapeNet 무조건 생성에서의 1-NN 비교

저자들은 PointFlow가 제공한 ShapeNet의 Airplane, Chair, Car 데이터를 사용했다. 형상당 15,000점에서 학습과 평가에 각각 2,048점을 샘플링했다. 생성 평가에서 젠슨–섀넌 발산(JSD), 커버리지(COV), 최소 매칭 거리(MMD)는 생성 품질과 항상 일치하지 않았고, 일부 생성 결과가 실제 데이터보다 좋은 점수를 받는 사례도 있었다. 저자들은 PointFlow의 평가를 근거로 생성 품질과 더 잘 들어맞는다고 판단한 1-최근접 이웃(1-nearest neighbor, 1-NN)을 주 지표로 삼았다.

1-NN을 계산할 때 점군 사이의 거리 척도로 챔퍼 거리(Chamfer Distance, CD)와 지구 이동 거리(Earth Mover’s Distance, EMD)를 각각 사용했다. EMD 점수는 구현에 따라 달라질 수 있어 모든 비교 모델에 같은 지표 구현을 적용했다.

**표 1.** ShapeNet의 2,048점 무조건 생성에서 거리 척도별로 측정한 1-NN 점수. 이 비교에서는 모든 열에서 낮을수록 좋다.

| 모델 | Airplane CD | Airplane EMD | Chair CD | Chair EMD | Car CD | Car EMD |
|---|---:|---:|---:|---:|---:|---:|
| r-GAN | 98.40 | 96.79 | 83.69 | 99.70 | 94.46 | 99.01 |
| l-GAN (CD) | 87.30 | 93.95 | 68.58 | 83.84 | 66.49 | 88.78 |
| l-GAN (EMD) | 89.49 | 76.91 | 71.90 | 64.65 | 71.16 | 66.19 |
| PointFlow | 75.68 | 70.74 | 62.84 | 60.57 | 58.10 | 56.25 |
| SoftFlow | 76.05 | 65.80 | 59.21 | 60.05 | 64.77 | 60.09 |
| DPF-Net | 75.18 | 65.55 | 62.00 | 58.53 | 62.35 | 54.48 |
| Shape-GF | 80.00 | 76.17 | 68.96 | 65.48 | 63.20 | 56.53 |
| PVD | **73.82** | **64.81** | **56.26** | **53.32** | **54.55** | **53.83** |

PVD는 이 평가의 여섯 가지 범주·거리 조합에서 가장 낮은 점수를 기록했다. 저자들이 시험한 확산 모델의 직접 확장에서는 PointNet++ 기반 순수 점군 모델이 식별 가능한 형상을 만들지 못했고, 순수 복셀 확산인 Vox-Diff는 잡음이 많은 결과를 냈다. 저자들은 Vox-Diff의 결과를 이진 복셀 점유값과 가우시안 전이 가정 사이의 차이로 설명했다.

## 단일 시점 복원에서 엇갈린 CD와 EMD

단일 시점 복원에는 ShapeNet 형상마다 무작위 시점 20개를 렌더링한 GenRe 벤치마크를 사용했다. 깊이 영상마다 관측점 200개를 샘플링하고, 정답 형상마다 20개 시점을 모두 평가했다. 저자들은 Shape-GF도 시험했으나 부분 관측 입력에 민감했고 랑주뱅 샘플링(Langevin sampling) 후 복원 형상이 비현실적이었다고 보고해 표 2의 비교에서 제외했다.

**표 2.** GenRe 단일 시점 복원에서 정답 점군과의 거리. 두 지표 모두 낮을수록 좋다.

| 범주 | 모델 | CD ×10³ | EMD ×10² |
|---|---|---:|---:|
| Airplane | SoftFlow | 0.4042 | 1.198 |
| Airplane | PointFlow | **0.4030** | 1.180 |
| Airplane | DPF-Net | 0.5279 | 1.105 |
| Airplane | PVD | 0.4415 | **1.030** |
| Chair | SoftFlow | 2.786 | 3.295 |
| Chair | PointFlow | **2.707** | 3.649 |
| Chair | DPF-Net | 2.763 | 3.320 |
| Chair | PVD | 3.211 | **2.939** |
| Car | SoftFlow | 1.850 | 2.789 |
| Car | PointFlow | 1.803 | 2.851 |
| Car | DPF-Net | **1.396** | 2.318 |
| Car | PVD | 1.774 | **2.146** |

PVD는 세 범주에서 EMD가 가장 낮았고, CD에서는 각 범주의 최저 기준 모델보다 점수가 높았다. 점 개수가 같은 두 점군에서 EMD는 점을 일대일로 할당한 비용을 계산한다. 저자들은 이 대응이 점 밀도의 차이도 반영한다고 설명했다.

논문 그림 5의 차량 사례에서는 입력 시점에서 차체 대부분을 파악하기 어렵다. 저자들은 이런 시점에서 기준 모델이 평균적인 형상을 출력하는 경향이 있다고 해석했다. PVD가 샘플링한 밴도 입력 관측에 들어맞지만, 정답 세단과 가려진 부분의 모양이 달랐다. 이 사례에서 PVD의 CD는 SoftFlow와 DPF-Net보다 높았고, EMD는 비교 모델 중 가장 낮았다. 관측과 들어맞는 형상이 여럿이면 단일 정답까지의 거리만으로 각 후보의 타당성을 평가하기 어렵다.

| 논문 그림 5의 점수 | PointFlow | SoftFlow | DPF-Net | PVD |
|---|---:|---:|---:|---:|
| CD ×10³ | 8.633 | 1.501 | 1.197 | 1.921 |
| EMD ×10² | 1.124 | 1.856 | 1.109 | 0.919 |

## PartNet·ShapeNet·Redwood에서 관측한 복원 다양성

PartNet의 Chair, Table, Lamp 실험에서는 관측점 1,024개를 주고 자유점 1,024개를 생성해 2,048점의 완성 점군을 구성했다. 총 상호 차이(Total Mutual Difference, TMD)는 후보 사이의 다양성을 측정한다. PVD에서는 자유점만 사용했고, 기준 모델에서는 완성 결과에서 1,024점을 다시 샘플링했다. 복원 품질을 측정하는 MMD는 완성 점군 2,048점과 정답에서 다시 샘플링한 2,048점으로 계산했다. 두 지표의 거리 척도는 CD다.

**표 3.** PartNet 다중 모드 복원. TMD는 높을수록, MMD는 낮을수록 좋다.

| 모델 | Chair TMD ×10² | Table TMD ×10² | Lamp TMD ×10² | 평균 TMD ×10² | Chair MMD ×10³ | Table MMD ×10³ | Lamp MMD ×10³ | 평균 MMD ×10³ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KNN-latent | 0.96 | 1.37 | 1.95 | 1.43 | 1.42 | 1.42 | **1.88** | 1.57 |
| cGAN | 1.75 | **1.99** | 1.94 | 1.89 | 1.61 | 1.56 | 2.13 | 1.77 |
| PVD | **1.91** | 1.70 | **5.92** | **3.18** | **1.27** | **1.03** | 1.98 | **1.43** |

PVD는 두 기준 모델보다 평균 TMD가 높고 평균 MMD가 낮았다. TMD 차이는 램프에서 가장 컸고, 테이블의 TMD는 cGAN이 가장 높았다. 램프의 MMD는 KNN-latent가 가장 낮았다.

ShapeNet에서는 의자를 아래에서 렌더링한 깊이 영상에서 부분 점군을 샘플링해 앞서 학습한 단일 시점 복원 모델에 입력했다. 여섯 후보는 입력 시점에서 모두 관측과 잘 맞았고, 기준 시점(canonical viewpoint)에서는 가려졌던 부분의 형상 차이가 드러났다.

![의자 하단 깊이 영상에서 얻은 같은 부분 점군을 조건으로 생성한 여섯 복원 결과](/assets/img/posts/3d-shape-generation-and-completion-through-point/figure7.jpg){: w="800" }
_그림 7. 위 행은 깊이 영상의 입력 시점, 아래 행은 기준 시점에서 본 복원 결과다._

Redwood 3DScans 실험에서는 ShapeNet으로 학습한 모델에 실측 깊이 영상에서 얻은 부분 점군을 입력했다. GenRe에 테이블 범주가 없어 저자들은 GenRe의 절차를 따라 ShapeNet 테이블 메시에서 무작위 시점 20개를 샘플링해 학습 데이터를 만들었다. 그림 8의 정성적 비교에서 의자 전면을 본 사례는 복원끼리 비슷했고, 후면을 본 사례는 팔걸이 유무 등에서 차이가 컸다. 테이블에서도 상판만 보이는 사례에서 다리와 지지대의 형태가 더 다양했다.

![Redwood 깊이 관측으로 완성한 의자와 테이블의 복원 후보](/assets/img/posts/3d-shape-generation-and-completion-through-point/figure8.jpg){: w="800" }
_그림 8. 각 사례는 왼쪽부터 RGB·깊이 영상, 입력 시점에서 본 정답 점군, 복원 후보 세 가지를 보여준다. 모델 입력에 쓰인 부분 점군은 깊이 영상에서 얻었다._
