---
title: "Efficient Diffusion Transformer with Step-wise Dynamic Attention Mediators"
seo_title: "어텐션 중계 토큰 논문 리뷰: DiT 어텐션 연산을 단계별로 줄이기"
date: 2026-11-24 05:08:41 +0900
permalink: /posts/efficient-diffusion-transformer-with-step-wise-d/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-transformer, attention, efficient-inference, dynamic-network]
description: "쿼리를 공간 풀링해 만든 중계 토큰으로 확산 트랜스포머의 전역 어텐션 연산을 줄인다. 잠재 상태의 변화에 따라 중계 토큰 수를 조절하고, ImageNet에서 생성 품질과 연산량을 비교한다."
related: [dit, u-vit]
paper:
  authors: "Yifan Pu, Zhuofan Xia, Jiayi Guo, Dongchen Han, Qixiu Li, Duo Li, Yuhui Yuan, Ji Li, Yizeng Han, Shiji Song, Gao Huang, Xiu Li"
  venue: "ECCV 2024"
  presentation: "Poster"
  institutions: ["Tsinghua University", "Microsoft Research Asia"]
  code: "https://github.com/LeapLabTHU/Attention-Mediators"
---

## 노이즈 제거 초기에 겹치는 키 가중치

확산 트랜스포머(diffusion transformer)의 전역 자기 어텐션(self-attention)은 노이즈 제거 단계마다 모든 쿼리와 키의 조합을 계산한다. 잠재 이미지의 토큰 수가 늘면 조합 수는 제곱으로 증가한다. 이 논문은 생성 초기에 서로 다른 쿼리의 키 가중치가 비슷하다는 관찰을 바탕으로, 소수의 중계 토큰(mediator token)으로 값을 집계한 뒤 각 쿼리에 전달한다.

[U-ViT](/posts/u-vit/)와 [DiT](/posts/dit/)는 비전 트랜스포머를 확산 모델의 백본으로 사용했고, SiT는 DiT를 바탕으로 연속 시간 보간 프레임워크를 도입했다. 전역 어텐션의 비용을 줄이는 방법 중 윈도 기반 어텐션은 참조할 공간 범위를 제한한다. 이 논문의 구조적 출발점인 Agent Attention과 Anchored Stripe Attention은 별도 토큰을 쿼리와 키 사이에 두어 정보를 전달한다.

레이어 $l$에 들어오는 잠재 토큰을 $z_{l-1}\in\mathbb{R}^{N\times C}$로 둔다. $N$은 토큰 수, $C$는 은닉 차원이다. 식 (1)은 $C\times C$ 가중치 $W_q,W_k,W_v$로 입력을 각각 쿼리 $q$, 키 $k$, 값 $v$로 투영한다.

$$
q=z_{l-1}W_q,\qquad k=z_{l-1}W_k,\qquad v=z_{l-1}W_v.
\tag{1}
$$

채널을 $M$개 헤드로 나누면 각 헤드의 $q^{(m)},k^{(m)},v^{(m)}$은 $N\times d$이고 $d=C/M$이다. 헤드 $m$의 어텐션 맵은 다음과 같다.

$$
A^{(m)}
=\operatorname{Softmax}\!\left(
\frac{q^{(m)}k^{(m)\top}}{\sqrt d}
\right).
\tag{2}
$$

$A^{(m)}$의 각 행은 쿼리 하나에 대해 $N$개 키의 가중치를 담는다. 내적을 $\sqrt d$로 나누고 키 축에 소프트맥스(softmax)를 적용해 행의 합을 1로 맞춘다. 헤드 출력 $h^{(m)}=A^{(m)}v^{(m)}$을 채널 축으로 이어 붙인 뒤 $W_O\in\mathbb{R}^{C\times C}$로 투영하면 어텐션 레이어의 출력 $z_l$을 얻는다.

$$
z_l=\operatorname{Concat}\!\left(h^{(1)},h^{(2)},\ldots,h^{(M)}\right)W_O.
\tag{3}
$$

같은 헤드의 두 쿼리가 동일한 가중치 행을 가지면 공통의 $v^{(m)}$에 같은 가중합을 적용하므로 헤드 출력도 같다. 논문은 이 가중치 행들이 얼마나 비슷한지 젠슨–섀넌 발산(Jensen–Shannon divergence, JSD)으로 측정한다. $K$개의 값을 갖는 이산분포 $P_1,P_2$에서 $p_{a,k}=P_a(X=k)$라 하면 쿨백–라이블러 발산(Kullback–Leibler divergence)은 다음과 같다.

$$
\mathcal D_{\mathrm{KL}}(P_1\Vert P_2)
=\sum_{k=1}^{K}p_{1,k}(\ln p_{1,k}-\ln p_{2,k}).
\tag{4}
$$

어텐션 행을 비교할 때는 $K=N$이다. 식 (5)는 두 분포를 각각 공통의 혼합분포 $P_{\mathrm{mix}}=(P_1+P_2)/2$와 비교하고 그 발산을 평균한다.

$$
\mathcal D_{\mathrm{JS}}(P_1\Vert P_2)
=\frac12\left[
\mathcal D_{\mathrm{KL}}(P_1\Vert P_{\mathrm{mix}})
+\mathcal D_{\mathrm{KL}}(P_2\Vert P_{\mathrm{mix}})
\right].
\tag{5}
$$

혼합분포가 순서에 무관하므로 JSD는 대칭이다. 두 분포가 같으면 0이며 상한은 $\ln 2$다. $N\ge 2$일 때 레이어 $l$의 점수 $S_l$은 각 헤드에서 서로 다른 쿼리 쌍의 JSD를 한 번씩 계산해 평균한 값이다. $A^{(m)}_i$는 헤드 $m$의 어텐션 맵에서 쿼리 $i$에 해당하는 행이다.

$$
S_l=\frac{2}{MN(N-1)}
\sum_{m=1}^{M}
\sum_{i_1=1}^{N-1}
\sum_{i_2=i_1+1}^{N}
\mathcal D_{\mathrm{JS}}\!\left(
A^{(m)}_{i_1},A^{(m)}_{i_2}
\right).
\tag{6}
$$

평균에 들어가는 항의 수는 헤드 수 $M$과 헤드당 쿼리 쌍 수 $N(N-1)/2$의 곱이다. $S_l$이 낮을수록 쿼리별 키 가중치가 비슷해 공간 중복성이 크다. 사전학습된 DiT-S/2와 확률미분방정식(SDE) 샘플러를 쓴 SiT-S/2에서는 노이즈 제거가 진행될수록 대체로 $S_l$이 높아졌다. DiT-S/2의 10번째 레이어는 첫 몇 단계에서 점수가 거의 0이었다. 이 관찰을 바탕으로 논문은 초반에 중계 토큰을 적게 쓰고, 쿼리별 키 가중치가 다양해지는 후반에 중계 토큰 수를 늘린다.

![DiT-S/2와 SiT-S/2의 노이즈 제거 시간에 따른 레이어별 JSD 점수](/assets/img/posts/efficient-diffusion-transformer-with-step-wise-d/fig1.png){: w="700" }
_그림 1. 왼쪽 패널은 DiT-S/2, 오른쪽 패널은 SiT-S/2다. 두 패널에서 시간축은 왼쪽의 노이즈에서 오른쪽의 이미지로 진행한다._

## 쿼리 격자를 풀링해 두 번의 가중합으로 읽는다

각 헤드는 자신의 쿼리 $q^{(m)}$로 중계 토큰 $t^{(m)}\in\mathbb{R}^{n\times d}$를 만든다. $H,W$는 잠재 토큰 격자의 높이와 너비이고 $N=HW$다. 쿼리를 이 격자로 재배열한 뒤 공간 축에 적응형 풀링(adaptive pooling)을 적용해 $h\times w$로 줄인다. 채널 차원 $d$를 유지한 채 다시 토큰 열로 펴면 중계 토큰 수는 $n=hw$이며, 풀링 격자를 충분히 작게 잡으면 $n\ll N$이다.

```text
query_grid ← reshape(q_head, H, W, d)
mediator_grid ← adaptive_spatial_pool(query_grid, h, w)
mediators ← reshape(mediator_grid, h × w, d)
```

식 (7)에서 각 중계 토큰은 전체 키에 대한 가중치 한 행을 만든다. 이 $n\times N$ 행렬 $A_{tk}^{(m)}$을 값 토큰에 곱하면 전체 위치의 정보가 $n$개의 중간 값으로 집계된다.

$$
A_{tk}^{(m)}=\operatorname{Softmax}\!\left(
\frac{t^{(m)}k^{(m)\top}}{\sqrt d}
\right),\qquad
v_{\mathrm{med}}^{(m)}=A_{tk}^{(m)}v^{(m)}
\in\mathbb{R}^{n\times d}.
\tag{7}
$$

식 (8)에서는 각 쿼리가 $n$개의 중계 토큰에 가중치를 부여하고, 가중치 행렬 $A_{qt}^{(m)}$으로 중간 값을 읽는다. 첫 소프트맥스는 키 축 $N$에, 두 번째 소프트맥스는 중계 토큰 축 $n$에 적용한다. 두 단계가 끝나면 헤드 출력의 토큰 수는 다시 $N$이다.

$$
A_{qt}^{(m)}=\operatorname{Softmax}\!\left(
\frac{q^{(m)}t^{(m)\top}}{\sqrt d}
\right),\qquad
h^{(m)}=A_{qt}^{(m)}v_{\mathrm{med}}^{(m)}
\in\mathbb{R}^{N\times d}.
\tag{8}
$$

원문 식 (9)의 계산 순서는 앞에서 정의한 두 가중치 행렬로 다음과 같이 쓸 수 있다.

$$
h^{(m)}=A_{qt}^{(m)}\left(A_{tk}^{(m)}v^{(m)}\right).
\tag{9}
$$

이 식에서 쿼리 하나가 키에 부여하는 유효 가중치는 $A_{tk}^{(m)}$의 $n$개 행을 $A_{qt}^{(m)}$의 해당 행으로 혼합한 결과다. 따라서 이 집계 경로에서 유효 가중치 행렬 $A_{qt}^{(m)}A_{tk}^{(m)}$의 랭크는 최대 $n$이다. 각 중계 토큰은 전체 키를 참조하면서도 모든 쿼리가 같은 $n$개의 집계 결과를 공유한다. 논문은 이 집계에서 줄어들 수 있는 특징 다양성을 보완하기 위해 FLatten Transformer를 따라 깊이별 합성곱(depthwise convolution)을 도입한다.

가중치 행렬부터 서로 곱하면 $N\times N$ 중간 행렬이 생긴다. 식 (9)의 순서대로 값을 먼저 집계하면 각 단계는 $Nn$개 원소를 가진 가중치 행렬을 사용하며, 가중치 계산과 가중합에 각각 $O(Nnd)$가 든다. 모든 헤드를 합치면 가중치 계산과 값 집계의 비용은 기본 자기 어텐션의 $O(N^2C)$에서 $O(NnC)$로 줄어든다. $n$과 $C$를 고정하면 토큰 수 $N$에 선형이며, $n$을 $N$에 비례해 늘리면 $Nn$도 $N^2$에 비례한다.

## 첫 잠재 변화량을 기준으로 중계 토큰 수를 늘린다

생성 중 전환에 쓰는 신호는 같은 샘플의 인접 잠재 상태 사이 거리 $\Delta_t=\lVert x_t-x_{t+1}\rVert$다. 여기서 $x_0,x_1$은 생성 순서상 첫 두 잠재 상태이며, 그 사이 거리 $\Delta_0=\lVert x_0-x_1\rVert$가 샘플별 기준값이 된다. 생성은 중계 토큰 수가 작은 $n_1$ 설정에서 시작한다. 인접 상태 사이의 거리가 기준값에 임계 비율 $\rho_0$을 곱한 값 이하에 도달하면 더 큰 $n_2$ 설정으로 전환한다.

$$
n_t=
\begin{cases}
n_1, & \Delta_t>\rho_0\Delta_0,\\
n_2, & \Delta_t\leq\rho_0\Delta_0.
\end{cases}
\tag{10}
$$

$\Delta_0$는 샘플별로 보관하고 이후 인접 상태가 확보될 때마다 비교 기준으로 쓴다. 같은 $\rho_0$을 사용해도 잠재 상태의 변화에 따라 샘플별 전환 시점이 달라질 수 있다.

## SiT-S/2의 중계 토큰 수와 쿼리·키 채널 폭 비교

기본 실험은 ImageNet-1k의 256×256 클래스 조건부 이미지 생성이다. 모델은 처음부터 전역 배치 크기 256으로 40만 회 학습했다. 가중치 감쇠 없이 AdamW를 사용했고 학습률은 $10^{-4}$로 고정했다. 모델 가중치에는 감쇠율 0.9999의 지수 이동 평균(exponential moving average, EMA)을 적용했다. 표 1은 분류기 없는 가이던스(classifier-free guidance, CFG)를 사용하지 않고, 생성 내내 중계 토큰 수를 고정한 경우를 비교한다.

| SiT-S/2 설정 | GFLOPs | FID ↓ | sFID ↓ | IS ↑ | Precision ↑ | Recall ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 기본 자기 어텐션 | 6.06 | 58.61 | 9.25 | 24.31 | 0.41 | 0.59 |
| 중계 토큰 4개 | 5.49 | 57.67 | 10.01 | 26.66 | 0.42 | 0.56 |
| 중계 토큰 16개 | 5.55 | 54.55 | 9.28 | 26.55 | 0.43 | 0.59 |
| 중계 토큰 64개 | 5.78 | 53.57 | 9.01 | 27.26 | 0.43 | 0.61 |

세 중계 설정 모두 기본 모델보다 GFLOPs와 FID가 낮았다. 중계 토큰 4개 설정은 연산량이 가장 작았고, 기본 모델보다 sFID가 높고 Recall이 낮았다. 중계 토큰 64개 설정은 세 중계 설정 중 연산량이 가장 컸으며, 표에서 가장 낮은 FID와 sFID를 기록했다.

표 3의 채널 축소 실험은 SiT의 학습 방식을 유지하고 각 자기 어텐션 레이어의 $W_q,W_k$를 $C\times rC$ 크기로 줄였다. $r$은 유지하는 쿼리·키 채널의 비율이다. 이 방법은 쿼리와 키 사이 내적의 폭을 줄이면서 각 쿼리가 $N$개 키와 점수를 계산하는 구조를 유지한다. 기본 모델과 중계 토큰 64개 설정의 GFLOPs와 FID는 표 1과 같다.

| 쿼리·키 채널 유지 비율 $r$ | GFLOPs | FID ↓ |
|---|---:|---:|
| 0.875 | 5.91 | 58.98 |
| 0.750 | 5.76 | 59.18 |
| 0.625 | 5.61 | 60.30 |
| 0.500 | 5.46 | 60.02 |

채널을 줄인 네 설정은 기본 모델보다 연산량이 작고 FID가 높았다. $r=0.750$ 설정과 중계 토큰 64개 설정은 각각 5.76과 5.78 GFLOPs로 연산량이 비슷했고, FID는 각각 59.18과 53.57이었다.

## 세 정적 모델의 전환 임계값 탐색

동적 실험은 중계 토큰을 각각 4개, 16개, 64개로 고정해 학습한 세 모델을 조합한다. 첫 임계값 $\rho_0$는 0.0부터 1.0까지, 두 번째 임계값 $\rho_1$은 0.0부터 $\rho_0$까지 각각 0.1 간격으로 탐색했다. 이 범위에는 정적 모델 하나만 쓰는 경우와 두 모델을 쓰는 조합도 들어간다. 논문은 각 설정의 GFLOPs와 FID-50K·sFID-50K를 그린 뒤, 탐색 결과의 외곽선에 해당하는 임계값을 선택했다. 저자들은 이 탐색에서 인접 잠재 상태를 비교할 때 $L_1$ 거리가 $L_2$ 거리보다 유리했다고 보고했다.

![잠재 거리 함수와 전환 임계값에 따른 FID-50K 및 sFID-50K와 GFLOPs의 관계](/assets/img/posts/efficient-diffusion-transformer-with-step-wise-d/fig2.png){: w="800" }
_그림 2. 왼쪽의 세로축은 FID-50K, 오른쪽의 세로축은 sFID-50K다. 점선은 거리 함수별 탐색 결과의 외곽선이다._

선택한 임계값을 더 큰 SiT-B/2에도 적용했다. 256×256 실험에서 기본 SiT-B/2보다 적은 연산량으로 FID-50K를 1.85 낮춘 중계 설정이 있었다.

![256×256에서 모델 크기별 GFLOPs와 FID-50K를 비교한 결과](/assets/img/posts/efficient-diffusion-transformer-with-step-wise-d/fig3.png){: w="800" }
_그림 3. 왼쪽은 모델 크기별 비교, 오른쪽은 SiT-B/2 주변을 확대한 결과다. 붉은 점은 전환 임계값이 서로 다른 중계 설정이다._

## 512×512와 1024×1024에서 커지는 연산량 차이

512×512 모델은 256×256 모델에서 전역 배치 크기 64로, 1024×1024 모델은 512×512 모델에서 전역 배치 크기 16으로 각각 40만 회 미세조정했다. 두 해상도 모두 생성 이미지 1만 장으로 FID를 평가했다. 512×512는 guided-diffusion의 해당 해상도 참조 배치를 사용했다. 1024×1024는 ImageNet 검증 집합에서 무작위로 고른 이미지 1만 장을 해당 해상도로 조정하고 clean-fid로 비교했다.

1024×1024의 SiT-S/2 비교에서는 중계 모델의 FID-10K가 기본 모델보다 4.90 낮았다. SiT-B/2의 GFLOPs 절감률은 512×512에서 15.7%, 1024×1024에서 45.4%였다. 해상도가 높아져 잠재 토큰 수 $N$이 늘어날 때 중계 토큰 수 $n$을 작게 유지하면, 중계 어텐션의 $Nn$과 기본 어텐션의 $N^2$ 사이 차이가 커진다. 그림 4의 절감률은 가로축의 GFLOPs를 기준으로 하며, 실행 지연 시간은 별도의 측정 대상이다.

![512×512와 1024×1024에서 기본 SiT와 중계 모델의 FID-10K 및 GFLOPs](/assets/img/posts/efficient-diffusion-transformer-with-step-wise-d/fig4.png){: w="800" }
_그림 4. 참조 이미지 구성이 해상도별로 다르므로 각 패널 안에서 기본 모델과 중계 모델의 FID-10K를 비교한다._

## SiT-XL/2의 첫 네 어텐션 레이어를 바꾼 결과

저자들은 SiT-XL/2의 앞 네 자기 어텐션 레이어를 중계 어텐션으로 교체하고 40만 회 미세조정했다. 중계 모델은 ImageNet 256×256의 클래스 조건부 생성에서 CFG 1.5로 FID-50K 2.01을 기록했다. 논문의 표 2 전체에서 가장 낮은 FID였다. CFG가 같은 세 모델을 비교하면 DiT-XL의 IS가 가장 높았다.

| 모델 · CFG 1.5 | FID-50K ↓ | sFID ↓ | IS ↑ | Precision ↑ | Recall ↑ |
|---|---:|---:|---:|---:|---:|
| DiT-XL | 2.27 | 4.60 | 278.24 | 0.83 | 0.57 |
| SiT-XL | 2.06 | 4.50 | 270.27 | 0.82 | 0.59 |
| SiT-XL/2 + 중계 어텐션 | 2.01 | 4.49 | 271.04 | 0.82 | 0.60 |

![중계 어텐션을 적용한 SiT-XL/2의 클래스 조건부 이미지 생성 예시](/assets/img/posts/efficient-diffusion-transformer-with-step-wise-d/fig5.jpg){: w="700" }
_그림 5. 중계 어텐션을 적용한 SiT-XL/2가 CFG 4.0으로 생성한 ImageNet 256×256 샘플이다._
