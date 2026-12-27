---
title: "PeRFlow: Piecewise Rectified Flow as Universal Plug-and-Play Accelerator"
seo_title: "PeRFlow 논문 리뷰: 구간별 직선화로 확산 모델 가속하기"
date: 2026-11-26 16:32:43 +0900
permalink: /posts/perflow-piecewise-rectified-flow-as-universal-pl/
categories:
  - AI
  - Paper Review
tags: [paper-review, rectified-flow, diffusion-models, distillation, stable-diffusion]
description: "PeRFlow는 확산 모델의 생성 경로를 시간 구간별로 펴서 적은 스텝으로 샘플링한다. 구간별 학습 표적, 기준 분포별 FID, SD-v1.5 워크플로에 대한 가중치 이식 결과를 살펴본다."
related: [rectified-flow, ddim, dpm-solver, flow-matching]
paper:
  authors: "Hanshu Yan, Xingchao Liu, Jiachun Pan, Jun Hao Liew, Qiang Liu, Jiashi Feng"
  venue: "NeurIPS 2024"
  presentation: "Poster"
  institutions: ["ByteDance", "UT Austin", "National University of Singapore"]
  code: "https://github.com/magic-research/piecewise-rectified-flow"
---

## 확률 흐름 ODE와 구간별 리플로

[DDIM](/posts/ddim/)과 [DPM-Solver](/posts/dpm-solver/) 같은 샘플러는 사전학습 확산 모델의 확률 흐름 상미분방정식(probability flow ODE, PF-ODE)을 더 적은 스텝으로 푼다. PeRFlow는 생성 경로를 여러 시간 구간으로 나누고, 각 구간에서 리플로(reflow)를 적용한다. 구간 끝점 사이 직선의 기울기를 속도 표적으로 삼아 적은 스텝으로도 따라가기 쉬운 경로를 학습한다.

논문의 시간 좌표에서 $t\in[0,1]$이고, $z_t$는 시각 $t$의 상태다. $\pi_1$은 시각 1의 잡음 분포, $\pi_0$은 시각 0의 데이터 분포다. 식 (1)은 잡음에서 시작해 $t=1$부터 $t=0$까지 적분하는 생성 과정을 정의한다.

$$
\mathrm{d}z_t = v_\theta(z_t,t)\,\mathrm{d}t,\qquad z_1\sim\pi_1.
$$

[정류 흐름(rectified flow)](/posts/rectified-flow/)의 식 (2)는 짝지은 끝점 $z_1,z_0$을 직선으로 보간한다. 이 직선의 미분은 $z_1-z_0$으로 일정하다. 속도장 $v_\theta$는 이 기울기와의 제곱 오차를 줄이도록 학습한다.

$$
\min_\theta\;\mathbb{E}_{z_1\sim\pi_1,\,z_0\sim\pi_0}
\left[\int_0^1\lVert (z_1-z_0)-v_\theta(z_t,t)\rVert^2\,\mathrm{d}t\right],
\qquad z_t=(1-t)z_0+tz_1.
$$

기울기는 시간이 증가하는 방향으로 정의된다. 생성할 때는 음의 시간 증분을 곱해 잡음 쪽에서 데이터 쪽으로 이동한다.

InstaFlow는 잡음 $z_1$을 뽑은 뒤 교사의 ODE 해법 $\Phi$로 $z_0=\Phi(z_1,1,0)$을 구해 텍스트·잡음·이미지 삼중항을 만든다. 삼중항마다 교사의 전체 경로를 적분하고, 그 결과를 합성 데이터셋으로 저장한다. PeRFlow는 교사가 적분하는 범위를 한 구간으로 줄이고, 각 구간의 시작점을 실제 학습 데이터에서 구성한다.

![원본 확률 흐름의 곡선 경로와 PeRFlow의 구간별 직선 경로](/assets/img/posts/perflow-piecewise-rectified-flow-as-universal-pl/figure1.png){: w="800" }
_그림 1. 두 시간 구간을 사용한 개념도. 붉은 점선은 구간 경계이고 주황색 선은 생성 궤적이다._

## 실제 데이터로 만드는 구간별 교사 표적

시간 경계를 $1=t_K>\cdots>t_0=0$으로 나눈다. 알고리즘 1에서 구간 $k$는 $(t_{k-1},t_k]$이고, 생성 방향의 시작점은 $t_k$다. 교사의 잡음 스케줄 $\sigma(t)$에 따라 실제 데이터 $z_0$에서 가우시안 잡음 $\xi\sim\mathcal N(0,I)$을 섞어 상태 $z_{t_k}$를 만든다. 이 상태는 순방향 확산의 시각 $t_k$ 주변분포 $\pi_{t_k}$를 따른다. 원문 식 (3)은 이 분포를 구간 인덱스로 써서 $\pi_k$라 부른다. 교사의 PF-ODE를 이 시작점에서 $t_{k-1}$까지 풀어 끝점을 얻는다.

$$
z_{t_k}=\sqrt{1-\sigma^2(t_k)}\,z_0+\sigma(t_k)\xi,
\qquad z_{t_{k-1}}=\Phi(z_{t_k},t_k,t_{k-1}).
$$

$\Delta_k=t_k-t_{k-1}>0$으로 두면, 보간점 $z_t$와 그 시간 미분인 속도 표적 $u_k$는 다음과 같다.

$$
z_t=\frac{t-t_{k-1}}{\Delta_k}z_{t_k}+\frac{t_k-t}{\Delta_k}z_{t_{k-1}},
\qquad u_k=\frac{z_{t_k}-z_{t_{k-1}}}{\Delta_k}.
$$

식 (3)은 구간마다 시작점과 시각에 걸쳐 속도 예측의 제곱 오차를 계산한다.

$$
\min_\theta\sum_{k=1}^K\mathbb{E}_{z_{t_k}\sim\pi_{t_k}}
\left[\int_{t_{k-1}}^{t_k}\lVert u_k-v_\theta(z_t,t)\rVert^2\,\mathrm{d}t\right].
$$

역방향 시간 증분을 곱하면 $-\Delta_k u_k=z_{t_{k-1}}-z_{t_k}$이므로, 개별 학습 쌍의 기울기를 그대로 쓸 때는 한 스텝에 끝점에 닿는다. 추론에서는 여러 쌍으로 학습한 속도장을 따르므로 생성 궤적의 직선성은 근사다.

교사 적분을 한 구간으로 줄이면 학습 반복 안에서 끝점을 합성할 수 있어 전체 경로를 미리 생성해 저장할 필요가 없어진다. 저자들은 InstaFlow 대비 반복당 **교사 표적 합성에 쓰는 적분 스텝 수**를 $1/K$로 제시한다. 짧은 구간만 적분하면 교사 끝점의 수치 오차도 줄일 수 있다는 것이 저자들의 설명이다.

## 잡음 예측을 구간 속도로 바꾸는 식

PeRFlow는 학생 가중치 $\theta$를 교사 가중치 $\phi$로 초기화한다. 속도 예측(velocity prediction) 교사에서 시작하는 학생은 식 (3)의 구간 기울기를 직접 회귀한다. 잡음 예측($\epsilon$-prediction) 교사에서 시작하는 학생은 출력 형식을 이어받는다. 이때 식 (4)는 끝점을 시작점의 스케일 항과 잔차 항으로 표현한다.

$$
z_{t_{k-1}}=\lambda_k z_{t_k}+\eta_k e_k,
\qquad e_k=\frac{z_{t_{k-1}}-\lambda_k z_{t_k}}{\eta_k}.
$$

$\lambda_k>1$은 시작점의 스케일이고 $\eta_k$는 잔차의 스케일이다. 표적 $e_k$는 논문의 식 (4)에서 $\epsilon$으로 표기한 값이며, 시작점을 만들 때 쓰는 가우시안 잡음 $\xi$와 구별하기 위해 기호를 바꿨다. $e_k$를 계산하려면 $\eta_k\ne0$이어야 한다. 식 (5)는 식 (3)과 같은 시작점 분포와 보간점에서 학생의 잡음 예측을 이 표적에 맞춘다.

$$
\min_\theta\sum_{k=1}^K\mathbb{E}_{z_{t_k}\sim\pi_{t_k}}
\left[\int_{t_{k-1}}^{t_k}\lVert e_k-\epsilon_\theta(z_t,t)\rVert^2\,\mathrm{d}t\right].
$$

식 (3)의 보간식을 정리하면 $z_{t_k}=z_t+(t_k-t)u_k$다. 이를 식 (4)에 대입하고 $z_{t_{k-1}}=z_{t_k}-\Delta_k u_k$를 이용해 경계 상태를 소거하면 다음 관계를 얻는다.

$$
\big[(t-t_{k-1})+\lambda_k(t_k-t)\big]u_k
=(1-\lambda_k)z_t-\eta_k e_k.
$$

제곱 오차를 최소화하는 출력은 시각 $t$를 고정했을 때 각 표적의 조건부 평균이다.

$$
v^*(z_t,t)=\mathbb{E}[u_k\mid z_t],\qquad
\epsilon^*(z_t,t)=\mathbb{E}[e_k\mid z_t].
$$

시각과 구간을 고정하면 위 관계의 계수도 고정된다. 따라서 양변에 $z_t$를 조건으로 기댓값을 취하고 속도에 대해 풀면 식 (6)이 된다.

$$
v^*(z_t,t)=
\frac{(1-\lambda_k)z_t-\eta_k\epsilon^*(z_t,t)}
     {(t-t_{k-1})+\lambda_k(t_k-t)}.
$$

분모는 두 경계까지의 시간 거리를 가중해 더한 값이다. $t\in[t_{k-1},t_k]$이고 $\lambda_k>1$이면 두 거리 중 적어도 하나가 양수이므로 분모도 양수다. 샘플링에서는 학생 출력 $\epsilon_\theta(z_t,t)$를 식 (6)에 넣어 속도를 계산한다.

논문은 $\sigma_k=\sigma(t_k)$, $\alpha_k=1-\sigma_k^2$를 써서 두 가지 계수 선택을 제시한다. **매개변수화 A**의 식 (7)은 두 경계 상태를 잇는 순방향 확산식을 $z_{t_{k-1}}$에 대해 푼 결과다.

$$
\lambda_k=\frac{\sqrt{1-\sigma_{k-1}^2}}{\sqrt{1-\sigma_k^2}},
\qquad \eta_k=-\frac{\sqrt{\sigma_k^2-\sigma_{k-1}^2}}{\sqrt{1-\sigma_k^2}}.
$$

**매개변수화 B**의 식 (8)은 DDIM의 한 구간 갱신에서 시작점과 잡음 예측에 곱하는 계수를 가져온다. 식 (8)의 $\alpha_{t_{k-1}}$와 $\alpha_{k-1}$은 같은 경계 시각의 스케줄 값을 가리킨다.

$$
\lambda_k=\frac{\sqrt{\alpha_{k-1}}}{\sqrt{\alpha_k}},
\qquad \eta_k=\sqrt{1-\alpha_{t_{k-1}}}-\frac{\sqrt{\alpha_{k-1}}}{\sqrt{\alpha_k}}\sqrt{1-\alpha_k}.
$$

두 방식에서 계수와 잡음 회귀 표적을 계산하려면 분모에 들어가는 $\alpha_k$가 양수이고 $\eta_k$가 0이 아니어야 한다. 식 (6)을 $t=t_k$에서 계산하면 분모가 $\Delta_k$가 된다. 이 속도에 오일러(Euler) 증분 $-\Delta_k$를 곱해 시작점에 더하면 $\lambda_k z_{t_k}+\eta_k\epsilon_\theta(z_{t_k},t_k)$로 정리된다. B의 계수를 쓰고 학생을 교사 가중치로 초기화하면, 이 한 스텝 갱신은 동일한 상태와 조건에서의 교사 DDIM 경계 갱신과 일치한다. 저자들은 B에서 더 빠른 학습 수렴을 관찰했다.

이 절에 쓰인 식의 유도는 [Euler, Heun, 지수 적분기로 푸는 샘플링 ODE](/posts/math-ode-solvers/)에서 다룬다.

## 알고리즘 1과 추론 스텝 배분

알고리즘 1은 구간 인덱스 $k$를 균등하게 뽑고 해당 구간에서 학습 시각 $t$를 무작위로 고른다. 교사가 끝점을 구한 뒤 학생의 입력인 보간점과 회귀 표적을 계산한다.

```text
학생 가중치를 교사 가중치로 초기화한다

학습 반복마다
    실제 데이터 z_0, 구간 k, 구간 안의 시각 t, 가우시안 잡음 ξ를 뽑는다
    z_0와 ξ로 시작 상태 z_start를 만든다
    교사의 ODE를 t_k에서 t_{k-1}까지 풀어 z_end를 구한다

    slope = (z_start - z_end) / (t_k - t_{k-1})
    z_t = z_start + (t - t_k) * slope

    잡음 예측이면 target = (z_end - λ_k * z_start) / η_k
    속도 예측이면 target = slope

    학생의 (z_t, t) 예측과 target 사이의 제곱 오차로 학생 가중치를 갱신한다

수렴하면 학생 모델과 가중치 차이 ΔW = θ - φ를 반환한다
```

실험에서는 $[0,1]$을 균등한 네 구간으로 나눴고, 교사는 구간 끝점 하나를 구하는 데 DDIM 8스텝을 사용했다. 텍스트 캡션은 학습 중 10% 확률로 제거해 샘플링에서 분류기 없는 가이던스(classifier-free guidance, CFG)를 사용할 수 있게 했다. 이미지 모델에는 LAION-Aesthetics-5+의 중앙 크롭 이미지를 사용했고, 실험은 NVIDIA A100 GPU 16장에서 수행했다.

| 학생 모델 | 학습 입력 크기 | 학생의 회귀 표적 |
|---|---:|---|
| PeRFlow-SD-v1.5 | $512\times512$ | 잡음 예측 A |
| PeRFlow-SD-v2.1 | $768\times768$ | 구간 속도 |
| PeRFlow-SDXL | $1024\times1024$ | 잡음 예측 B |
| PeRFlow-AnimateDiff | $16\times384\times384$ | 잡음 예측 B |

생성에서는 $t_K$부터 학생의 속도장을 따라가며, 한 구간의 끝 상태를 다음 구간의 시작 상태로 넘긴다. 오일러 스텝은 $z_{t'}=z_t+(t'-t)v(z_t,t)$이며 $t'<t$다. 시간 $t'$가 현재 구간의 하한 $t_{k-1}$에 닿으면 이후 갱신에는 다음 구간의 속도 규칙을 적용한다. 구간마다 속도를 적어도 한 번 계산하므로 일반적인 추론 예산은 $N\ge K$다.

각 구간에 $\lfloor N/K\rfloor$스텝을 배정하고, 남은 $N\bmod K$스텝은 잡음이 큰 구간부터 하나씩 준다. 네 구간에서 5스텝을 쓰면 가장 잡음이 큰 구간부터 $2,1,1,1$스텝이다. 저자들은 오토바이의 바퀴와 엔진처럼 복잡한 구조를 생성할 때 구간당 한 스텝보다 더 많은 계산이 필요할 수 있다고 보고한다.

## 교사 ODE에 적용하는 두 CFG 모드

CFG 모드는 교사가 학습 표적의 끝점을 적분할 때 결정한다. **CFG-sync**는 교사 적분에서 $w=1$로 두어 CFG를 끈다. 학생은 추론 시 원본 모델과 비슷한 스케일로 CFG를 적용할 수 있다. 저자들의 비교에서는 원본의 샘플 다양성을 유지하는 편이었고, 복잡한 구조에서 간헐적으로 실패했다. **CFG-fixed**는 미리 정한 $w^\ast>1$로 교사를 적분해 해당 가이던스가 반영된 경로를 학습한다. 이 설정에서는 구조 생성 실패와 샘플 다양성이 모두 줄었다. 저자들은 CFG-fixed 학생의 추론에 1.0~2.5 정도의 작은 스케일을 제안한다.

높은 CFG가 색 블록을 과포화시킬 수 있어, 논문은 잡음이 많은 초기 구간에 더 높은 스케일을 배정한다. 5스텝 예시에서 잡음이 큰 구간부터 CFG-sync는 $7.5,4.0,4.0,4.0$, CFG-fixed는 $2.5,1.5,1.5,1.5$를 사용한다. 값은 네 구간에 대응하므로 첫 구간의 두 스텝에는 같은 스케일을 적용한다.

## 기준 분포별 FID와 CLIP 비교

표 1은 SD-v1.5 계열에서 생성 이미지 30,000장, SDXL 계열에서 10,000장으로 프레셰 인셉션 거리(Fréchet Inception Distance, FID)를 비교한다. 값이 낮을수록 해당 기준 분포와의 거리가 작다. 기준은 LAION-5B-Aesthetics, COCO2014 검증 세트, JourneyDB 프롬프트로 해당 원본 SD 모델이 생성한 이미지다. 각 열의 4·8스텝은 비교 대상인 가속 모델의 추론 스텝 수다.

| 백본 | 가속 방식 | LAION-5B 4스텝 | LAION-5B 8스텝 | COCO2014 4스텝 | COCO2014 8스텝 | 원본 SD 기준 4스텝 | 원본 SD 기준 8스텝 |
|---|---|---:|---:|---:|---:|---:|---:|
| SD-v1.5 | InstaFlow | 14.32 | 10.98 | 13.86 | 11.40 | 16.67 | 10.45 |
| SD-v1.5 | LCM-LoRA | 15.28 | 19.21 | 23.49 | 29.63 | 15.63 | 21.19 |
| SD-v1.5 | PeRFlow | **8.60** | **8.52** | **11.31** | 14.16 | **8.28** | **5.03** |
| SDXL | Lightning | 15.47 | 14.37 | 22.86 | 20.44 | 11.41 | 10.49 |
| SDXL | LCM-LoRA | 13.66 | 13.31 | 19.74 | 21.70 | 9.42 | 9.90 |
| SDXL | PeRFlow | **13.30** | **13.06** | **18.48** | **19.21** | **9.28** | **9.12** |

원본 SD 생성물을 기준으로 하면 PeRFlow는 두 백본의 4·8스텝 모두에서 비교 방법보다 낮은 FID를 기록했다. PeRFlow의 스텝을 4에서 8로 늘리면 두 백본 모두 원본 SD 기준 FID는 내려가고 COCO2014 기준 FID는 올라간다. SD-v1.5의 COCO2014 8스텝에서는 InstaFlow가 11.40으로 가장 낮다. LCM-LoRA도 SDXL의 LAION-5B 기준에서는 4스텝보다 8스텝에서 FID가 낮았다.

SDXL의 정성 비교에서 저자들은 PeRFlow 샘플의 질감과 프롬프트 정합성이 다른 가속 방법보다 나았다고 평가했다. 그림 2는 4스텝 Lightning의 샘플에서 컵 속 배가 빠진 사례와, PeRFlow의 4·5스텝 샘플에서 배가 나타난 사례를 나란히 보여 준다.

![SDXL에서 DDIM과 세 가지 가속 방법의 1024×1024 샘플 비교](/assets/img/posts/perflow-piecewise-rectified-flow-as-universal-pl/figure2.jpg){: w="800" }
_그림 2. Base-DDIM 24스텝, LCM-LoRA 4·5스텝, Lightning 4·8스텝, PeRFlow 4·5스텝의 생성 결과._

부록 표 2는 COCO2014 프롬프트 5,000개에 대해 각각 한 장씩 생성한 뒤 CLIP 코사인 유사도를 비교한다. 4스텝 PeRFlow와 25스텝 SDXL은 표의 보고 정밀도에서 같은 점수를 기록했다.

| 표 2의 SDXL 설정 | CLIP 코사인 유사도 ↑ |
|---|---:|
| 원본 SDXL, 25스텝 | **0.337** |
| Lightning, 4스텝 | 0.330 |
| LCM-LoRA, 4스텝 | 0.327 |
| PeRFlow, 4스텝 | **0.337** |

저자들은 AnimateDiff에도 같은 학습 절차를 적용했다. 그림 4는 DreamShaper와 AnimateDiff 모션 모듈 v3를 결합한 설정에서 6스텝으로 생성한 $16\times512\times512$ 영상의 정성 예시다.

![PeRFlow-AnimateDiff의 6스텝 영상에서 발췌한 프레임](/assets/img/posts/perflow-piecewise-rectified-flow-as-universal-pl/figure4.jpg){: w="800" }
_그림 4. 공원의 인물과 눈 덮인 정원의 개를 각각 생성한 영상에서 일부 프레임을 보여 준다._

## SD-v1.5 워크플로에 가중치 차이 이식하기

학습이 끝나면 학생과 교사의 가중치 차이 $\Delta W=\theta-\phi$를 구한다. 논문의 이식 사례는 SD-v1.5에서 얻은 $\Delta W$를 같은 기반 모델을 사용하는 워크플로의 대응 백본 가중치에 더한다. 해당 백본을 $\phi+R$로 쓸 수 있다면 덧셈 결과는 $\theta+R$이다. 이 관계는 기존 워크플로의 가중치 변화 $R$과 PeRFlow의 변화량을 가중치 공간에서 어떻게 합성하는지 보여 준다.

저자들은 SD-v1.5 기반 ControlNet-Tile에 $\Delta W$를 적용해 4스텝 이미지 향상 모듈을 만들고, 이를 4스텝 PeRFlow-SD-v1.5와 결합해 $1024\times1024$ 이미지를 생성했다. 부록에는 깊이·윤곽선·포즈 ControlNet의 가속 예시도 있다.

![ControlNet-Tile을 사용한 강아지와 과일 이미지의 향상 전후 비교](/assets/img/posts/perflow-piecewise-rectified-flow-as-universal-pl/figure7.jpg){: w="800" }
_그림 7. PeRFlow-SD-v1.5와 ControlNet-Tile을 결합해 4스텝으로 해상도를 128에서 1024로 높인 사례._

맞춤형 SD 모델의 정성 비교에서 저자들은 PeRFlow가 LCM-LoRA보다 원본의 색감과 배치를 더 가깝게 유지했다고 평가했다. 동일 프롬프트로 여러 이미지를 뽑은 비교에서는 PeRFlow의 샘플 다양성이 원본 SD-v1.5와 비슷했다고 보고했다.

Wonder3D에서는 SD-v1.5의 $\Delta W$를 적용해 1스텝으로 다중 시점 이미지를 생성했다. 저자들은 이 조합에서 네 구간으로 학습한 뒤 전체 시간 범위의 경로가 거의 직선에 가까웠다고 설명한다.

![PeRFlow와 Wonder3D로 생성한 자동차와 캐릭터의 다중 시점 이미지](/assets/img/posts/perflow-piecewise-rectified-flow-as-universal-pl/figure8.jpg){: w="800" }
_그림 8. Wonder3D에서 한 스텝으로 생성한 다중 시점 이미지._

Wonder3D는 전체 경로를 한 스텝으로 적분한 특수 사례다. 저자들은 일반적인 1~2스텝 생성을 위한 다단계 학습과 교사 표적 합성을 생략하는 방법을 후속 과제로 제시한다.
