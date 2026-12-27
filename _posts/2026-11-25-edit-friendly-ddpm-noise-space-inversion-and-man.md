---
title: "An Edit Friendly DDPM Noise Space: Inversion and Manipulations"
seo_title: "Edit Friendly DDPM 논문 리뷰: 편집하기 좋은 노이즈 공간 역변환"
date: 2026-11-25 21:41:36 +0900
permalink: /posts/edit-friendly-ddpm-noise-space-inversion-and-man/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, ddpm, inversion, image-editing]
description: "시점별로 독립 표본을 뽑아 DDPM의 보조 궤적을 만들고, 역과정이 그 궤적을 따르는 데 필요한 잔차를 구한다. 이 노이즈 코드로 이동·색·텍스트 편집을 수행한 결과를 살펴본다."
related: [ddpm, ddim, ldm]
paper:
  authors: "Inbar Huberman-Spiegelglas, Vladimir Kulikov, Tomer Michaeli (Technion – Israel Institute of Technology)"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Technion"]
---

## 프롬프트 편집에 쓰는 DDPM 노이즈 코드

역산(inversion) 기반 편집은 원본 이미지를 재구성할 수 있는 잠재 코드(latent code)에서 출발한다. [DDPM](/posts/ddpm/)에서는 서로 다른 노이즈 맵 조합으로 같은 이미지를 만들 수 있다. 프롬프트를 바꾼 뒤에도 원본의 구도를 유지하려면 어떤 조합을 쓰는지가 중요하다. 제안법은 원본에 서로 독립적인 노이즈를 더해 시점별 중간 상태를 만들고, 역과정이 그 상태들을 지나도록 단계별 잔차를 계산한다. 단독 편집에서는 사전학습 가중치와 어텐션 계산 방식을 유지한 채, 추출한 노이즈 맵을 재사용하면서 텍스트 조건을 바꾼다.

## DDPM의 역과정에서 재구성 잔차 구하기

결정론적 [DDIM](/posts/ddim/)은 초기 노이즈 맵 하나로 출력을 결정한다. DDIM의 근사 역산은 시점마다 오차를 남기며, 논문은 분류기 없는 가이던스(classifier-free guidance)를 적용할 때 이 오차가 누적될 수 있다고 설명한다. Null-text inversion은 시점별 무조건부 임베딩을 최적화해 오차를 줄인다. [EDICT](/posts/edict/)는 두 벡터가 서로를 번갈아 역산하도록 결합해 정확한 DDIM 역산을 구현한다. 논문에 따르면 이 결합 방식의 확산 과정 계산 시간은 두 배다.

DDPM에서는 초기 상태와 각 역방향 단계에서 주입하는 노이즈가 함께 출력을 결정한다. 입력을 $x_0$, 시점 $t$의 상태를 $x_t$, 전체 단계 수를 $T$라 두자. $x_t$와 각 노이즈 맵은 확산이 수행되는 공간에서 $x_0$와 크기가 같다. 식 (1)의 순방향 과정은 분산 스케줄 $\beta_t$에 따라 이전 상태를 줄이고, 독립 표준정규 벡터 $n_t$에 단계별 계수를 곱해 더한다.

$$
x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,n_t,
\qquad t=1,\ldots,T.
$$

$\alpha_t=1-\beta_t$, $\bar\alpha_t=\prod_{s=1}^{t}\alpha_s$로 두면, 식 (2)는 시점 $t$의 상태를 원본 신호와 그 시점까지 누적된 노이즈로 표현한다.

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon_t,
\qquad \epsilon_t\sim\mathcal N(0,I).
$$

$\sqrt{\bar\alpha_t}$는 원본 신호에 곱하는 계수이고, $\sqrt{1-\bar\alpha_t}$는 누적 노이즈의 크기를 정한다. 식 (1)로 생성한 궤적에서 $\epsilon_t$와 $\epsilon_{t-1}$는 앞선 단계의 $n_s$를 공유한다. 각 $\epsilon_t$의 주변분포가 표준정규여도 시점 사이에는 의존성이 남는다.

일반 DDPM 샘플링은 $x_T\sim\mathcal N(0,I)$에서 시작해 식 (3)을 적용한다. 노이즈를 주입하는 단계의 $z_t$는 서로 독립인 표준정규 벡터다. 논문은 초기 상태와 단계별 노이즈 맵을 묶은 $\{x_T,z_T,\ldots,z_1\}$을 잠재 코드로 본다.

$$
x_{t-1}=\hat\mu_t(x_t)+\sigma_t z_t,
\qquad t=T,\ldots,1.
$$

$\hat\mu_t(x_t)$는 디노이저가 정하는 결정적 갱신 항이고, $\sigma_t$는 해당 단계에서 $z_t$가 만드는 변화의 크기를 조절한다. 식 (4)는 깨끗한 상태의 예측값에 계수를 곱한 항과 현재 상태 쪽을 향하는 방향 성분의 합으로 $\hat\mu_t(x_t)$를 구성한다.

$$
\hat\mu_t(x_t)
=\sqrt{\bar\alpha_{t-1}}\,P(f_t(x_t))+D(f_t(x_t)).
$$

$f_t$는 $x_t$에서 $\epsilon_t$를 예측하는 신경망이다. 식 (2)를 $x_0$에 대해 정리하고 $\epsilon_t$에 $f_t(x_t)$를 대입하면 깨끗한 상태의 예측값 $P(f_t(x_t))$를 얻는다. 방향 성분 $D(f_t(x_t))$는 같은 노이즈 예측에 별도의 계수를 곱한다.

$$
\begin{aligned}
P(f_t(x_t))
&=\frac{x_t-\sqrt{1-\bar\alpha_t}\,f_t(x_t)}
{\sqrt{\bar\alpha_t}},\\
D(f_t(x_t))
&=\sqrt{1-\bar\alpha_{t-1}-\sigma_t^2}\,f_t(x_t).
\end{aligned}
$$

이제 $x_0$부터 $x_T$까지의 보조 상태를 먼저 정한다고 하자. $\sigma_t>0$인 단계에서는 식 (3)을 $z_t$에 대해 풀어, 디노이저의 갱신 항과 목표 상태 사이의 잔차를 구할 수 있다. 이것이 식 (5)다.

$$
z_t=\frac{x_{t-1}-\hat\mu_t(x_t)}{\sigma_t}.
$$

이 값을 같은 $\hat\mu_t(x_t)$와 $\sigma_t$를 쓰는 식 (3)에 넣으면 해당 단계의 목표 상태 $x_{t-1}$를 얻는다. 편집에서는 보조 상태를 어떻게 뽑는지도 중요하다. 보조 상태가 디노이저의 학습 입력 분포에서 크게 벗어나면, 그 궤적을 재구성하는 맵을 구했더라도 프롬프트를 바꿨을 때 결과가 나쁠 수 있다. 그림 2는 일반 DDPM이 원본을 생성할 때 실제로 사용한 맵으로도 구조가 달라질 수 있음을 보여 준다. 맵을 고정하고 프롬프트를 바꾸거나, 맵 자체를 좌우로 뒤집거나 이동했을 때 출력 구조가 크게 달라진 사례다.

![일반 DDPM과 편집용 노이즈 맵에 프롬프트 변경, 좌우 뒤집기, 이동을 적용한 결과](/assets/img/posts/edit-friendly-ddpm-noise-space-inversion-and-man/figure2.jpg){: w="700" }
_그림 2. 왼쪽은 생성 이미지, 가운데는 일반 DDPM 코드의 편집 결과, 오른쪽은 제안 코드의 편집 결과다._

## 시점별 독립 표본으로 편집용 궤적 만들기

[CycleDiffusion](/posts/latent-space-of-stochastic-diffusion-models-for/)은 $x_T\sim\mathcal N(0,I)$에서 시작한다. 역방향으로 진행하면서 현재 $x_t$와 실제 $x_0$를 식 (2)에 넣어 얻은 $\epsilon_t$를 디노이저 예측 대신 사용해 다음 보조 상태를 만든다. 이 방식으로 역산한 맵의 결합분포는 일반 DDPM 샘플링에 가깝다. 그림 4의 텍스트 편집 예시에서는 이 맵을 고정하고 프롬프트를 바꿨을 때 원본 구조가 달라지는 사례가 나왔다.

제안법은 원본 $x_0$에서 각 시점의 보조 상태를 직접 뽑는다. 식 (6)의 $\tilde\epsilon_t\sim\mathcal N(0,I)$는 시점마다 독립이다.

$$
x_t=\sqrt{\bar\alpha_t}\,x_0
+\sqrt{1-\bar\alpha_t}\,\tilde\epsilon_t,
\qquad t=1,\ldots,T.
$$

$x_0$를 고정하면 식 (2)와 식 (6)에서 각 시점 상태의 평균과 공분산은 같다. 인접 상태의 관계는 달라진다. 식 (1)에서 $n_t$는 이전 상태와 독립이므로 $x_t$와 $x_{t-1}$의 조건부 교차 공분산은 $\sqrt{1-\beta_t}\operatorname{Cov}(x_{t-1}\mid x_0)$다. 식 (6)에서는 이 교차 공분산이 0이다. 두 상태 사이의 제곱 거리 기댓값은 각 상태의 분산과 평균 차이로 정해지는 항에서 교차 공분산의 대각합의 두 배를 뺀 값이다. 따라서 식 (1)의 인접 상태가 이전 노이즈를 양의 계수로 공유하는 구간에서는 식 (6)으로 뽑은 인접 상태 사이의 제곱 거리 기댓값이 더 크다.

논문은 인접 보조 상태가 더 멀어지는 구성에서, 디노이저의 갱신 항을 목표 상태에 맞추는 잔차 맵의 분산이 커진다고 설명한다. 보조 상태를 만드는 $\tilde\epsilon_t$는 독립이지만, 식 (5)에서 얻는 인접 잔차 맵 $z_t$와 $z_{t-1}$는 $x_{t-1}$를 공유한다. 40단계의 일반 DDPM 궤적과 비교한 2차원 가우시안 예제에서, 편집용 코드의 인접 노이즈 벡터 사이 각도는 $180^\circ$ 부근에 가장 많이 모였다. ImageNet으로 학습한 무조건부 모델에서 생성한 이미지 10장의 100단계 통계에서도 편집용 맵의 픽셀별 표준편차가 더 컸고, 인접 단계 맵 사이에는 음의 상관이 나타났다. 저자들은 분산이 큰 이 잔차 맵에 입력의 구조가 더 강하게 담긴다고 해석하고, 맵을 직접 조작하거나 텍스트 조건을 바꾸는 실험에서 구조 보존을 비교했다.

![ImageNet 생성 이미지에서 단계별 노이즈 맵의 픽셀별 표준편차와 인접 단계 상관을 비교한 그래프](/assets/img/posts/edit-friendly-ddpm-noise-space-inversion-and-man/figure6.png){: w="700" }
_그림 6. 왼쪽은 단계별 픽셀 표준편차, 오른쪽은 인접 노이즈 맵 사이의 픽셀별 상관이다._

알고리즘 1은 보조 상태를 모두 만든 뒤 높은 시점부터 잔차를 구한다. 잔차를 계산하자마자 식 (3)으로 구한 $x_{t-1}$를 다음 단계의 역산 입력으로 사용해, 유한 정밀도에서 역산과 재생 사이의 오차가 누적되는 것을 줄인다. 알고리즘 본문은 역방향 루프의 끝을 $t=1$로 표기한다. 아래 의사코드는 원문 각주 1의 관례에 따라 $z_1=0$으로 두고, 잔차를 계산하는 $t=T,\ldots,2$에서는 $\sigma_t>0$을 전제로 한다.

```text
states[0] ← x0
for t = 1, ..., T:
    states[t] ← 새 표준정규 벡터를 뽑아 식 (6)으로 계산

z[1] ← 0
for t = T, ..., 2:
    mean ← μ̂_t(states[t])
    z[t] ← (states[t - 1] - mean) / σ_t
    states[t - 1] ← mean + σ_t * z[t]

return {states[T], z[T], ..., z[1]}
```

논문은 수치 오차 누적을 보정했을 때 기계 정밀도까지 입력을 재구성한다고 보고한다. 식 (5)를 재대입해 얻는 등식은 같은 디노이저 조건과 스케줄을 쓰는 양수 계수 단계에 적용된다. $\sigma_t=0$이거나 $z_t$를 0으로 고정한 단계에서는 식 (3)의 출력이 $\hat\mu_t(x_t)$로 결정되므로, 정확한 재구성에는 그 값이 목표 상태와 같아야 한다. 제안법의 적용 범위는 $\eta\in(0,1]$이다. $\eta=0$인 결정론적 DDIM에서는 노이즈 계수가 0이 되어 식 (5)의 나눗셈이 정의되지 않는다.

## 노이즈 맵의 공간 이동과 마스크 색 보정

이미지를 오른쪽으로 옮기는 실험에서는 $x_T$와 각 $z_t$를 같은 방향으로 같은 거리만큼 이동시킨 뒤 역과정을 재생한다. ImageNet으로 학습한 무조건부 모델이 생성한 $256\times256$ 이미지에서 1, 2, 4, 8, 12, 16픽셀 이동을 비교했다. 이동 거리가 커지면서 일반 샘플링에 사용한 맵과 CycleDiffusion으로 역산한 맵에서는 원본 구조가 무너졌다. 편집용 맵으로는 구조가 대체로 유지됐고, 논문은 경미한 품질 저하를 보고했다.

![일반 DDPM, CycleDiffusion, 편집용 역산 코드에서 노이즈 맵을 오른쪽으로 이동한 결과](/assets/img/posts/edit-friendly-ddpm-noise-space-inversion-and-man/figure7.jpg){: w="700" }
_그림 7. 각 열은 같은 거리만큼 이동한 세 종류의 코드에서 얻은 출력을 보여 준다._

색 편집에서는 바꿀 위치를 나타내는 이진 마스크 $B$와 목표 색을 담은 마스크 $M$을 사용한다. 원본에서 역산한 $z_t$에 대해 지정한 시점 구간 $[T_1,T_2]$에서 식 (7)을 적용한다.

$$
z_t^{\mathrm{edited}}
=z_t+sB\odot\bigl(M-P(f_t(x_t))\bigr).
$$

괄호 안의 항은 목표 색에서 해당 시점의 깨끗한 이미지 예측값을 뺀 차이다. 원소별 곱 $\odot$는 잔차 보정을 마스크 내부에 적용하고, $s$는 보정 강도를 정한다. 같은 $x_t$를 입력으로 식 (7)을 식 (3)에 대입하면, 한 단계의 상태 갱신에 더해지는 보정에는 $\sigma_t$가 곱해진다. 따라서 같은 $s$를 쓰더라도 상태에 가해지는 보정의 크기는 단계별 노이즈 계수와 색 차이에 따라 달라진다.

그림 8의 두 방법은 모두 ImageNet으로 학습한 무조건부 모델에 추론 100단계를 사용했다. 제안법은 $T_2=70$에서 $T_1=20$까지 $s=0.05$를 적용해 색을 바꾸면서 질감과 구조를 보존했다. 같은 예시에서 SDEdit은 노이즈를 적게 주면 마스크의 색을 충분히 반영하지 못했고, 많이 주면 원본 구조가 달라졌다.

![실제 이미지에서 마스크 기반 색 편집을 SDEdit과 비교한 결과](/assets/img/posts/edit-friendly-ddpm-noise-space-inversion-and-man/figure8.jpg){: w="700" }
_그림 8. 위쪽은 입력과 색 마스크, 제안법의 결과다. 아래쪽은 SDEdit에서 노이즈 수준을 바꾼 결과다._

## 원본 프롬프트로 역산하고 대상 프롬프트로 재생하기

텍스트 편집에서는 원본 프롬프트 $p_{\mathrm{src}}$를 디노이저에 넣어 보조 궤적의 잔차를 구한다. 편집할 때는 그 노이즈 맵을 고정한 채 대상 프롬프트 $p_{\mathrm{tar}}$를 사용한다. 역과정은 $T-T_{\mathrm{skip}}$에 대응하는 역산 상태에서 출발해 이후 각 단계에서 해당 인덱스의 $z_t$를 쓴다. 재생 시작 시점을 정하는 $T_{\mathrm{skip}}$과 텍스트 조건의 반영 정도를 조절하는 가이던스 강도가 원본 충실도와 대상 프롬프트 준수 사이의 균형에 관여한다.

시작 상태와 $\sigma_t z_t$가 같으면 식 (3)에서 첫 갱신의 차이는 두 프롬프트로 계산한 $\hat\mu_t$의 차이에 해당한다. 이 차이가 이후 단계의 입력 상태에도 전달된다. 같은 원본에서 식 (6)의 표본을 새로 뽑아 역산하면, 같은 대상 프롬프트에도 다른 편집 결과를 얻을 수 있다. 그림 1은 한 고양이 스케치를 웃는 고양이로 바꾸는 요청에서 표정이 다른 출력을 보여 준다. 기본적인 결정론적 DDIM 역산과 재생은 입력·프롬프트·설정을 고정하면 항상 같은 출력을 내므로, 이런 다양성을 얻으려면 별도의 변화를 주어야 한다.

실제 이미지의 텍스트 편집 실험은 사전학습된 이미지 오토인코더를 쓰는 Stable Diffusion에서 진행했다. 이미지 크기는 $512\times512\times3$이고, 역산과 재생은 $64\times64\times4$ 잠재 공간에서 수행한다. 이 실험에서 재구성 등식의 $x_0$은 인코딩된 잠재 상태다. 별도 설정이 표시되지 않은 실험에서는 가이던스 강도 15, $T_{\mathrm{skip}}=36$, $\eta=1$, 추론 100단계를 사용했다. 저자들은 [CLIP](/posts/transferable-visual-models-from-natural-language/) 가이던스를 적용한 무조건부 픽셀 공간 모델에도 같은 역산을 적용할 수 있으며, 텍스트 편집에서는 Stable Diffusion의 결과가 더 좋았다고 보고한다.

## ImageNet-R-TI2I와 Zero-Shot I2IT의 편집 결과

수정된 ImageNet-R-TI2I는 실제 이미지 48장에 이미지당 대상 프롬프트 3~5개를 연결한 212쌍으로 구성된다. 논문은 원본 구조 보존을 낮을수록 좋은 LPIPS로, 대상 프롬프트 준수 정도를 높을수록 좋은 CLIP 기반 점수로 측정했다. CycleDiffusion은 제안법과 같은 $\eta=1$에서 비교했다. CycleDiffusion의 매개변수는 실험 내 모든 이미지에 동일하게 적용했다.

그림 10에서 제안법 단독은 $T_{\mathrm{skip}}=36$을 고정하고 가이던스 강도 15, 12, 9를 비교했다. 중간 시점에서 시작하는 DDIM은 가이던스 강도 9에서 $T_{\mathrm{skip}}$을 20, 40, 60으로 바꿨다. 두 값의 순서를 가이던스 강도와 $T_{\mathrm{skip}}$으로 두면, [Prompt-to-Prompt](/posts/prompt-to-prompt-image-editing-with-cross-attent/) 결합 구성은 $(7.5,8)$, $(7.5,12)$, $(9,20)$, CycleDiffusion은 $(3,30)$, $(4,25)$, $(4,15)$에서 비교했다. 그래프에서 제안법 단독은 비슷한 CLIP 점수에서 CycleDiffusion보다 낮은 LPIPS를 보였다. Prompt-to-Prompt에 제안 역산을 결합한 구성은 세 설정 모두 단독 기준보다 LPIPS가 낮았고, 그중 일부는 CLIP 점수도 높았다.

![수정된 ImageNet-R-TI2I에서 LPIPS와 CLIP 기반 점수를 비교한 산점도](/assets/img/posts/edit-friendly-ddpm-noise-space-inversion-and-man/figure10.png){: w="700" }
_그림 10. 가로축은 대상 프롬프트에 대한 CLIP 기반 점수, 세로축은 원본과의 LPIPS 거리다._

실제 이미지의 정성 비교에서 Plug-and-Play(PnP)와 null-text inversion도 구조를 보존하는 사례가 있었고, EDICT의 일부 결과에는 아티팩트가 나타났다. 그림 9에 표기된 이미지 한 장의 편집 시간은 제안법과 CycleDiffusion이 각각 36초, null-text inversion이 160초, PnP가 206초, EDICT가 520초였다. 제안법의 역산에는 보조 상태 표본화와 역방향 단계별 $\hat\mu_t$ 계산이 필요하다. 고정 해상도에서 맵을 명시적으로 보관하면 저장량은 보관하는 맵 수에 비례한다.

수정된 Zero-Shot I2IT는 고양이, 개, 말, 얼룩말 네 클래스에서 각 15장씩, 이미지마다 대상 프롬프트 하나를 지정한 총 60쌍이다. 두 구성 모두 추론 50단계를 사용했다. 결합 구성에서는 DDIM 역산을 제안 역산으로 교체하고 교차 어텐션(cross-attention) 하이퍼파라미터도 기본값 0.1에서 0.03으로 조정했다. 두 구성의 CLIP 정확도는 0.88이었고, LPIPS는 기존 Zero-Shot의 0.35에서 두 변경을 적용한 구성의 0.27로 낮아졌다. 그림 11의 예시에서는 털과 꽃 같은 세부 질감이 더 잘 유지됐다.

![Zero-Shot I2I와 편집용 DDPM 역산을 결합한 구성의 실제 이미지 편집 결과](/assets/img/posts/edit-friendly-ddpm-noise-space-inversion-and-man/figure11.jpg){: w="700" }
_그림 11. 왼쪽부터 원본 이미지, Zero-Shot 출력, 제안 역산을 결합한 출력이다._
