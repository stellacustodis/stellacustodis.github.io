---
title: "DYNAMIC DIFFUSION TRANSFORMER"
seo_title: "DyDiT 논문 리뷰: 시점과 패치마다 연산량을 바꾸는 DiT"
date: 2026-11-26 05:06:01 +0900
permalink: /posts/dynamic-diffusion-transformer/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-transformer, dynamic-computation, model-efficiency, token-routing]
description: "DyDiT는 타임스텝마다 어텐션 헤드와 MLP 채널 그룹을 선택하고, 패치마다 MLP 실행 여부를 결정한다. ImageNet 256×256에서 DyDiT-XL은 정적 DiT-XL 대비 FLOPs를 약 51% 줄이면서 FID 2.07을 기록했다."
related: [dit, ddpm, ddim, u-vit, pixart-alpha]
paper:
  authors: "Wangbo Zhao, Yizeng Han, Jiasheng Tang, Kai Wang, Yibing Song, Gao Huang, Fan Wang, Yang You"
  venue: "ICLR 2025"
  presentation: "Poster"
  institutions: ["National University of Singapore", "Alibaba DAMO Academy", "Tsinghua University"]
  code: "https://github.com/NUS-HPC-AI-Lab/Dynamic-Diffusion-Transformer"
---

## 노이즈 예측 손실이 달라지는 시간과 공간

기본 확산 트랜스포머([DiT](/posts/dit/))는 역확산의 모든 타임스텝에서 같은 폭으로 동작하고, 한 층의 모든 이미지 패치에 같은 연산량을 쓴다. Dynamic Diffusion Transformer(DyDiT)는 타임스텝에 따라 계산할 어텐션 헤드와 은닉 채널 그룹을 고르고, 현재 토큰의 특징을 바탕으로 다층 퍼셉트론을 거칠 패치를 고른다. 두 선택은 확산 학습 손실과 연산량 목표를 함께 사용해 학습한다.

DiT-S와 DiT-XL의 ImageNet 노이즈 예측 손실 차이는 사전분포에 가까운 큰 타임스텝 $t$에서 작아졌다. 역확산은 큰 $t$의 노이즈에서 작은 $t$의 이미지로 진행하므로, 이 관찰은 생성 초반에 더 좁은 모델을 쓸 여지가 있음을 보여 준다. 패치별 손실 지도에서는 주요 객체의 손실이 높고 배경의 손실이 상대적으로 낮은 사례가 나타났다. 같은 타임스텝 안에서도 패치마다 필요한 연산이 다를 수 있다는 근거다.

![타임스텝별 DiT-S와 DiT-XL의 손실 차이, 패치별 손실 지도, 정적 DiT와 DyDiT의 연산 배치](/assets/img/posts/dynamic-diffusion-transformer/figure1.jpg){: w="800" }
_그림 1. ImageNet의 타임스텝별 모델 간 손실 차이, 정규화한 패치별 손실 지도, 정적 DiT와 DyDiT의 연산 배치._

[DDIM](/posts/ddim/) 같은 효율적 샘플러는 모델을 호출하는 횟수를 줄이고, DeepCache는 여러 타임스텝에서 특징을 재사용한다. 구조적 가지치기(structural pruning)는 헤드와 채널을 제거해 한 번의 호출에 드는 연산을 줄인다. DyDiT도 호출당 연산량을 줄인다. 사전 학습된 DiT의 헤드와 채널 그룹을 모두 갖춘 상태에서 미세조정을 시작하고, 생성 중 각 호출에 사용할 구성 요소를 선택한다.

## TDW는 타임스텝마다 합산할 헤드와 채널 그룹을 고른다

타임스텝별 동적 폭(timestep-wise dynamic width, TDW)은 다중 헤드 셀프 어텐션(multi-head self-attention, MHSA)과 다층 퍼셉트론(multilayer perceptron, MLP)의 내부 폭을 조절한다.

![타임스텝 임베딩으로 헤드와 채널 그룹을 고르고, 토큰 라우터로 MLP에 넣을 행을 고르는 DyDiT 블록](/assets/img/posts/dynamic-diffusion-transformer/figure2.png){: w="800" }
_그림 2. 왼쪽은 타임스텝에 따른 폭 선택, 오른쪽은 토큰을 모아 MLP를 계산한 뒤 원래 위치로 돌려놓는 과정이다._

한 이미지의 토큰 배열을 $X\in\mathbb{R}^{N\times C}$로 둔다. $N$은 토큰 수, $C$는 블록 입출력의 채널 수다. DiT의 어텐션 헤드는 $H$개이고 헤드당 채널은 $C_H$개라 $C=HC_H$다. 헤드 $h$에 대응하는 $W_Q^{:,h,:}$, $W_K^{:,h,:}$, $W_V^{:,h,:}$는 각각 $C\times C_H$ 크기이며, $X$를 질의·키·값으로 투영한다. 식 (1)에서 질의와 키의 내적은 $N\times N$ 점수 행렬을 만든다. 소프트맥스로 얻은 가중치로 값을 합하면 $X_{\mathrm{attn}}^h\in\mathbb{R}^{N\times C_H}$가 된다. 출력 투영은 헤드별 결과를 공통 채널 공간으로 옮겨 더한다.

$$
\mathrm{MHSA}(X)
=\sum_{h=1}^{H}X_{\mathrm{attn}}^h W_O^{h,:,:}.
$$

MLP에서도 출력 투영을 그룹별 합으로 쓸 수 있다. 은닉 폭 $D$는 기본 DiT에서 $4C$이며, 논문은 이를 $H$개 그룹으로 나눈다. 그룹당 폭은 $D_H=D/H$다. 식 (2)에서 $C\times D_H$ 크기의 $W_1^{:,h,:}$로 그룹의 은닉 특징을 만든다. 활성화 함수 $\sigma$를 적용한 뒤 $D_H\times C$ 크기의 $W_2^{h,:,:}$로 출력에 반영한다.

$$
\mathrm{MLP}(X)
=\sum_{h=1}^{H}\sigma(XW_1^{:,h,:})W_2^{h,:,:}.
$$

두 식에서 각 헤드나 그룹의 출력 투영 결과는 $N\times C$다. 따라서 활성 항의 개수와 관계없이 각 블록은 $N\times C$ 크기의 배열을 잔차 연결에 더한다.

식 (3)의 두 라우터(router)는 각 블록에서 타임스텝 임베딩 $E_t\in\mathbb{R}^{C}$를 입력받는다. 각각 선형층과 시그모이드로 $H$개의 활성 확률을 만든다.

$$
S_{\mathrm{head}}=R_{\mathrm{head}}(E_t)\in[0,1]^H,\qquad
S_{\mathrm{channel}}=R_{\mathrm{channel}}(E_t)\in[0,1]^H.
$$

임계값 $0.5$로 이진 마스크 $M_{\mathrm{head}}$와 $M_{\mathrm{channel}}$을 만든다. 식 (4)는 두 합의 인덱스를 각각 마스크 값이 1인 항으로 제한한다. 추론에서는 활성 헤드의 질의·키·값과 출력 투영, 활성 채널 그룹의 두 MLP 투영을 계산한다. 논문의 복잡도 산정에서 헤드 하나의 비용 항은 네 투영의 $4NCC_H$와 어텐션 점수 및 값의 가중합에 해당하는 $2N^2C_H$의 합이다. MLP 채널 그룹 하나의 두 투영에 해당하는 비용 항은 $2NCD_H$다. 정적 모델에서는 헤드와 그룹의 비용 항에 각각 $H$를 곱한다. TDW에서는 해당 마스크의 활성 개수인 $\tilde H_{\mathrm{head}}$ 또는 $\tilde H_{\mathrm{channel}}$을 곱한다.

DiT의 적응형 레이어 정규화(adaptive layer normalization, adaLN)는 클래스와 타임스텝 임베딩을 함께 사용한다. TDW의 폭 결정은 $E_t$에만 의존하므로 층·타임스텝별 활성 인덱스를 학습 후 미리 계산해 같은 $t$를 처리하는 배치에서 공유할 수 있다. 샘플링 간격을 바꿀 때는 샘플러의 반복 순번을 학습 시간축의 $t$에 먼저 매핑한다. 논문의 100스텝과 250스텝 DDPM 예에서 두 스케줄이 같은 $t$에 도달하면 TDW 마스크도 같다.

## SDT는 패치를 유지하면서 MLP에 들어갈 행을 줄인다

위치별 동적 토큰(spatial-wise dynamic token, SDT)은 각 MLP 앞에서 토큰 배열 $X$를 읽어 토큰마다 처리 확률을 예측한다. 식 (5)의 $R_{\mathrm{token}}$은 층마다 별도의 파라미터를 가지며, TDW와 같은 임계값 $0.5$를 사용한다.

$$
S_{\mathrm{token}}=R_{\mathrm{token}}(X)\in[0,1]^N.
$$

토큰 마스크 $M_{\mathrm{token}}\in\{0,1\}^N$에서 값이 1인 행을 모으면(gather) MLP의 입력은 $\tilde N\times C$가 된다. 여기서 $\tilde N=\sum_{i=1}^{N}M_{\mathrm{token}}^i$다. 선택된 행에 대해 현재 타임스텝의 활성 채널 그룹으로 MLP 잔차 항을 계산한다. 이 항을 선택된 토큰에 더한 뒤 원래 위치에 돌려놓는다(scatter). 우회한 토큰은 잔차 경로를 따라 다음 연산으로 전달된다. 의사코드의 `mlp_residual`은 DiT의 adaLN 조건화와 잔차 게이트를 포함한 갱신 항이다.

```text
selected = indices_where(M_token == 1)
selected_tokens = X[selected]
residual = mlp_residual(selected_tokens, active_channel_groups)
X[selected] = selected_tokens + residual
```

같은 그룹별 비용에서 처리할 행 수가 $N$에서 $\tilde N$으로 바뀌므로, TDW와 SDT를 함께 적용한 MLP의 투영 비용 항은 $\tilde H_{\mathrm{channel}}\tilde N\cdot 2CD_H$가 된다. MLP는 각 행을 독립적으로 계산하므로 배치 안의 이미지마다 선택된 토큰 수가 달라도 이 연산을 적용할 수 있다. 저자들은 생성 품질에 필요한 토큰 간 상호작용을 유지하고, 이미지마다 어텐션의 토큰 축이 달라질 때 생길 수 있는 배치 처리량 저하를 피하기 위해 SDT를 MLP에만 적용했다. MHSA는 모든 토큰 위치를 사용한다.

## 배치 평균 FLOPs를 목표에 맞추는 미세조정

학습에서는 헤드와 은닉 그룹의 특징에 폭 마스크를 곱하고, MLP 출력에 토큰 마스크를 곱한다. 라우터에는 직통 추정량(straight-through estimator)과 Gumbel-Sigmoid를 적용해 이산 선택을 학습한다. 추론에서 TDW는 비활성 헤드와 채널 그룹의 계산을 생략하고, SDT는 우회하는 토큰의 MLP 계산을 생략한다.

식 (6)은 한 배치에서 샘플별 연산량 비율을 평균한 뒤, 그 평균과 목표 비율 $\lambda$의 차이를 제곱한다. $B$는 배치 크기이며 $t_b$는 샘플 $b$에 대해 학습 타임스텝 구간 $[0,T]$에서 균일하게 표집한 시점이다. $F_{\mathrm{dynamic}}^{t_b}$는 그 샘플의 각 층에 적용된 세 마스크로 계산한 연산량이며, $F_{\mathrm{static}}$은 정적 DiT의 MHSA와 MLP 총 연산량이다.

$$
\mathcal{L}_{\mathrm{FLOPs}}
=\left(\frac{1}{B}\sum_{b=1}^{B}
\frac{F_{\mathrm{dynamic}}^{t_b}}{F_{\mathrm{static}}}
-\lambda\right)^2,
\qquad
\mathcal{L}=\mathcal{L}_{\mathrm{DiT}}+\mathcal{L}_{\mathrm{FLOPs}}.
$$

$\mathcal L_{\mathrm{DiT}}$는 원래 확산 학습 손실이다. $\mathcal L_{\mathrm{FLOPs}}$는 평균 연산량이 목표보다 높거나 낮을 때 모두 벌점을 준다. 제곱하기 전에 평균을 내므로 이미지와 타임스텝마다 다른 연산량을 배정하면서 배치 전체를 목표 비율에 맞출 수 있다.

미세조정 전에 가중치 크기(magnitude)를 기준으로 헤드와 은닉 채널의 중요도를 매긴 뒤, 각 블록에서 가장 중요한 헤드와 채널 그룹을 모든 타임스텝에 활성화한다. 이 규칙으로 각 MHSA와 MLP에 적어도 하나의 활성 헤드 또는 그룹을 확보한다. ImageNet의 XL 설정은 첫 3만 회를 워밍업으로 사용했다. 이 구간에는 전체 폭으로 동작하는 DiT에도 같은 확산 목표를 적용해 손실 항을 추가하고, 워밍업을 마친 뒤 그 항을 제거한다.

ImageNet에서 DiT-XL의 사전 학습은 700만 회였고, DyDiT-XL의 $\lambda=0.5$ 설정에는 20만 회를 추가했다. 사전 학습 반복 횟수의 약 2.86%다. $\lambda=0.7$의 기본 설정은 15만 회였다. 표 11에서 같은 15만 회를 더 학습한 정적 DiT-XL과 라우터를 추가한 정적 대조군의 FID는 각각 2.16, 2.15였다. DyDiT-XL의 FID는 2.12였고 연산량은 두 정적 대조군의 118.69 GFLOPs에서 84.33 GFLOPs로 줄었다.

사전 학습된 XL 체크포인트에서 출발한 $\lambda=0.7$ 실험은 미세조정 반복 횟수와 데이터 비율의 영향도 살폈다. 2만 5천 회와 5만 회 미세조정의 FID는 각각 2.97과 2.12였다(표 16). 미세조정에 ImageNet 데이터의 10%와 1%를 사용한 실험에서는 각각 2.13과 2.31을 기록했다(표 17).

## ImageNet에서 모델 크기와 해상도에 따른 생성 비용

기본 생성 평가는 250스텝 DDPM과 분류기 없는 가이던스(classifier-free guidance) 강도 1.5를 사용한다. 프레셰 인셉션 거리(Fréchet Inception Distance, FID)는 생성 이미지 5만 장으로 측정했다. 학습 실험은 NVIDIA A800 80 GB 8장을 갖춘 서버에서 진행했다. 이미지당 생성 시간은 샘플링 전 과정을 포함하며, 표 8은 NVIDIA V100 32 GB에서 모델별 최적 배치 크기로 측정한 값을 보고한다.

| ImageNet 256×256 모델 | FLOPs (G) ↓ | 초/장 ↓ | FID ↓ |
|---|---:|---:|---:|
| DiT-S | 6.07 | 0.65 | 21.46 |
| DyDiT-S ($\lambda=0.9$) | 5.72 | 0.63 | 21.06 |
| DyDiT-S ($\lambda=0.5$) | 3.16 | 0.42 | 28.75 |
| DiT-B | 23.02 | 2.09 | 9.07 |
| DyDiT-B ($\lambda=0.7$) | 16.28 | 1.57 | 9.40 |
| DyDiT-B ($\lambda=0.5$) | 11.90 | 1.22 | 12.92 |
| DiT-XL | 118.69 | 10.22 | 2.27 |
| DyDiT-XL ($\lambda=0.7$) | 84.33 | 7.76 | 2.12 |
| DyDiT-XL ($\lambda=0.5$) | 57.88 | 5.91 | 2.07 |
| DyDiT-XL ($\lambda=0.3$) | 38.85 | 4.26 | 3.36 |

_표 8에서 모델 크기별 기준선과 대표 연산량 목표를 발췌했다._

같은 목표 비율 $\lambda=0.5$에서 S와 B는 각 정적 기준선보다 FID가 높아졌다. XL은 FLOPs를 약 51% 줄이고 배치 생성을 1.73배 가속하면서 FID도 낮아졌다. 정적 기준선에 가까운 FID를 얻은 대표 설정은 S에서 $\lambda=0.9$, B에서 $\lambda=0.7$이었다. XL도 $\lambda=0.3$에서는 FID가 정적 기준선보다 높아졌다.

표 1의 256×256 비교에서 라우터가 추가된 XL의 파라미터 수는 675M에서 678M으로 늘었다. $\lambda=0.5$에서는 정적 기준선 대비 재현율(recall)이 0.57에서 0.61로 높아졌고, 정밀도(precision)는 0.83에서 0.80으로 낮아졌다. 인셉션 점수(Inception Score, IS)도 277.00에서 248.03으로 낮아졌다. 같은 표에서 DiffiT와 DiMR-XL의 FID는 각각 1.73과 1.70이었다.

ImageNet 512×512에서는 300만 회 사전 학습된 DiT-XL을 $\lambda=0.7$로 15만 회 미세조정했다. 표 12의 250스텝 DDPM 조건에서 타임스텝당 평균 연산량은 514.80에서 375.05 GFLOPs로, 생성 시간은 장당 45.90초에서 35.01초로 줄었다. FID는 3.04에서 2.88로 낮아졌다. 100스텝에서도 1.31배 가속을 기록했으며 FID는 3.75에서 3.61로 낮아졌다. 표 1에 함께 실린 512×512 SiT-XL은 FID 2.62를 기록했다.

## 구조적 가지치기와 토큰 병합의 FLOPs–FID 비교

ImageNet에서 저자들은 무작위, 크기, Taylor, 확산용 Diff 가지치기로 헤드와 은닉 채널을 제거하고 대응하는 DyDiT와 같은 횟수로 미세조정했다. S·B·XL의 FLOPs–FID 곡선에서 DyDiT는 유사한 연산량의 정적 가지치기 모델보다 낮은 FID를 보였다. 정적 방식 중에서는 S와 B에서 크기 기준이, XL에서는 Taylor와 Diff가 상대적으로 나았다. 토큰 병합(Token Merging, ToMe)은 B와 XL에서 무작위 가지치기를 앞서지 못했다. 저자들은 U-Net의 합성곱층과 장거리 스킵 연결이 없는 DiT에서 병합 오차를 회복하기 어려울 수 있다고 해석했다.

![ImageNet의 DiT-S, DiT-B, DiT-XL에서 동적 라우팅과 가지치기의 FLOPs–FID 곡선](/assets/img/posts/dynamic-diffusion-transformer/figure3.png){: w="800" }
_그림 3. ImageNet에서 비교한 모델 크기별 FLOPs–FID 곡선._

세부 도메인에서는 ImageNet으로 초기화한 DiT-S를 목표 데이터셋에 2만 4천 회 적응시킨 뒤, 같은 데이터에서 2만 4천 회 더 학습해 가지치기나 동적 구조를 적용했다. 직접 전이 설정에서는 ImageNet 체크포인트에서 시작해 도메인 적응과 동적 구조 학습을 4만 8천 회 동안 함께 진행했다.

| DiT-S 계열 | 초/장 ↓ | FLOPs (G) ↓ | Food FID ↓ | Artbench FID ↓ | Cars FID ↓ | Birds FID ↓ | 평균 FID ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 정적 DiT-S | 0.65 | 6.07 | 14.56 | 17.54 | 9.30 | 7.69 | 12.27 |
| 크기 기준 50% 가지치기 | 0.38 | 3.05 | 41.93 | 42.04 | 31.49 | 26.45 | 35.44 |
| ToMe 20% 병합 | 0.61 | 4.82 | 43.87 | 62.96 | 32.16 | 15.20 | 38.54 |
| DyDiT-S ($\lambda=0.5$, 같은 도메인) | 0.41 | 3.16 | 16.74 | 21.35 | 10.01 | 7.85 | 13.98 |
| DyDiT-S ($\lambda=0.5$, ImageNet에서 직접 전이) | 0.41 | 3.17 | 13.03 | 19.47 | 12.15 | 8.01 | 13.16 |

_표 2에서 정적 기준선, 대표 경량화 대조군, 두 동적 적응 경로를 발췌했다. 평균 FID는 논문 보고값이다._

같은 도메인에서 적응한 DyDiT-S는 크기 기준 가지치기보다 장당 생성 시간이 길었고, 네 데이터셋 모두에서 FID가 낮았다. 두 동적 적응 경로를 비교하면 직접 전이는 Food와 Artbench에서 FID를 낮춰 평균 FID를 개선했다. Cars와 Birds에서는 같은 도메인에서 동적 구조를 학습한 쪽의 FID가 낮았다.

![네 데이터셋에서 원본 DiT-S, 가지치기한 DiT-S, DyDiT-S가 생성한 이미지](/assets/img/posts/dynamic-diffusion-transformer/figure4-domain-comparison.png){: w="800" }
_그림 4. Food·Artbench·Cars·Birds에서 원본 DiT-S, 크기 기준으로 가지치기한 DiT-S, $\lambda=0.5$인 DyDiT-S가 생성한 예시다._

## 3.16 GFLOPs에서 폭 조절과 토큰 우회를 함께 쓴 효과

DyDiT-S의 절제 실험(ablation study)은 목표 비율 $\lambda=0.5$, 약 3.16 GFLOPs에서 라우팅 설계를 비교했다. SDT 단독이 연산을 줄일 수 있는 위치는 MLP뿐이다. 저자들은 이 예산에서 많은 토큰이 MLP를 우회해 SDT 단독의 FID가 크게 높아졌다고 설명한다. TDW와 SDT를 결합하면 타임스텝별 폭과 패치별 MLP 사용량 양쪽에 연산 감축을 배분할 수 있다.

| DyDiT-S 설계 | ImageNet FID ↓ | Food FID ↓ | Cars FID ↓ | 5개 데이터셋 평균 FID ↓ |
|---|---:|---:|---:|---:|
| 학습형 TDW만 적용 | 31.89 | 15.71 | 19.67 | 20.93 |
| SDT만 적용 | 70.06 | 23.79 | 16.90 | 35.12 |
| TDW와 SDT 결합 | 28.75 | 16.74 | 10.01 | 16.94 |
| 무작위 헤드·채널 그룹 선택 | 124.38 | 111.88 | 127.53 | 136.01 |
| 수동 타임스텝별 폭 배정 | 34.08 | 23.89 | 22.34 | 28.10 |
| TDW와 이미지 단위 MLP 건너뛰기 | 30.95 | 17.75 | 10.53 | 18.29 |

_표 3의 평균은 ImageNet과 네 세부 도메인을 대상으로 한다._

작은 $t$에 더 넓은 폭을 수동으로 배정한 방식은 무작위 선택보다 평균 FID가 낮았고, 학습형 TDW가 그보다 더 낮았다. 한 이미지의 모든 토큰에 같은 MLP 우회 결정을 적용했을 때는 토큰별로 선택했을 때보다 다섯 데이터셋 모두에서 FID가 높았다. TDW와 SDT를 결합한 설계의 평균 FID가 가장 낮았으며, Food에서는 TDW 단독의 FID가 더 낮았다.

250스텝 DDPM의 그림 5에 표시된 $t=225,100,25$ 순으로 MHSA 헤드 활성화율은 9.82%, 30.80%, 97.99%이고, MLP 채널 그룹 활성화율은 20.53%, 52.01%, 91.29%다. 그림에 제시된 세 시점에서는 이미지에 가까워질수록 두 구성 요소의 활성화율이 함께 높아졌다.

![250스텝 DDPM 생성 중 층별 헤드와 MLP 채널 그룹의 활성화 패턴](/assets/img/posts/dynamic-diffusion-transformer/figure5.png){: w="800" }
_그림 5. 가로축은 모델의 층, 세로축은 위쪽에서 MHSA 헤드, 아래쪽에서 MLP 은닉 채널 그룹을 나타낸다. 진한 칸은 활성 상태다._

패치별 비용 지도에는 세부 묘사가 많은 객체에 더 많은 연산이 배정되고, 색이 균일한 배경에 더 적은 연산이 배정된 사례가 나타났다.

![생성 이미지와 패치별 누적 연산량을 대응시킨 지도](/assets/img/posts/dynamic-diffusion-transformer/figure6.jpg){: w="800" }
_그림 6. 생성 과정 전체의 패치별 FLOPs를 $[0,1]$로 정규화해 이미지와 나란히 배치했다._

## DDIM·DPM-Solver++와 동적 연산 예산의 조합

DyDiT는 각 모델 호출에서 쓸 연산을 바꾸므로, 호출 횟수를 줄이는 DDIM과 DPM-Solver++에도 적용할 수 있다. 표 4의 ImageNet 256×256 비교에서 같은 샘플러와 스텝 수를 사용한 두 DyDiT 설정은 모두 정적 DiT-XL보다 빠르게 생성했다.

| 모델 | 50스텝 DDIM 초/장 ↓ | 50스텝 DDIM FID ↓ | 20스텝 DPM-Solver++ 초/장 ↓ | 20스텝 DPM-Solver++ FID ↓ | 10스텝 DPM-Solver++ 초/장 ↓ | 10스텝 DPM-Solver++ FID ↓ |
|---|---:|---:|---:|---:|---:|---:|
| DiT-XL | 2.00 | 2.26 | 0.84 | 4.62 | 0.42 | 11.66 |
| DyDiT-XL ($\lambda=0.7$) | 1.56 | 2.16 | 0.62 | 4.28 | 0.31 | 11.10 |
| DyDiT-XL ($\lambda=0.5$) | 1.17 | 2.36 | 0.46 | 4.22 | 0.23 | 11.31 |

DyDiT-XL의 목표 연산량 비율을 $\lambda=0.7$에서 $0.5$로 낮추면, 50스텝 DDIM에서는 생성 시간이 짧아지면서 FID가 높아져 정적 기준선의 2.26을 넘었다. DPM-Solver++에서는 20스텝을 10스텝으로 줄였을 때 세 모델 모두 더 빨라졌고 FID는 크게 높아졌다.

표 14의 4스텝 잠재 일관성 모델(Latent Consistency Model, LCM) 실험에서 $\lambda=0.9$의 DyDiT-XL은 같은 LCM을 적용한 DiT-XL 대비 장당 시간을 0.082초에서 0.076초로 줄였고, FID는 6.53에서 6.52로 바뀌었다. 이 설정에서 목표 연산량 비율을 더 낮추자 모델이 붕괴했다. 저자들은 DyDiT의 노이즈 예측 난이도에 기반한 학습 방식과 LCM의 일관성 증류 목표 사이의 차이를 가능한 원인으로 제시했다.

특징을 재사용하는 DeepCache와 조합한 DyDiT-XL은 $\lambda=0.5$, 캐시 간격 3에서 장당 2.01초와 FID 3.37을 기록했다. 정적 DiT-XL은 캐시 간격 5에서 비슷한 속도인 장당 2.03초를 기록했고, FID는 6.73이었다(표 18).

## U-ViT와 PixArt에서 확인한 동적 라우팅의 범위

스킵 연결이 있는 [U-ViT](/posts/u-vit/)에도 동적 구조를 적용했다. CIFAR-10의 U-ViT-S/2 실험은 1,000스텝 Euler–Maruyama SDE 샘플러를 사용했다. 목표 비율 $\lambda=0.4$를 적용하자 연산량은 11.34에서 4.73 GFLOPs로 줄었고, FID는 3.12에서 3.18로 바뀌었다(표 9). ImageNet의 U-ViT-H/2 실험은 50스텝 DPM-Solver++를 사용했다. $\lambda=0.5$를 적용하자 연산량은 113.00에서 67.09 GFLOPs로 줄었고, FID는 2.29에서 2.42로 바뀌었다(표 10).

텍스트 조건 이미지 생성에서는 COCO에 미세조정된 [PixArt-α](/posts/pixart-alpha/)를 초기값으로 사용했다. COCO 프롬프트로 20스텝 DPM-Solver++를 실행해 이미지 3만 장을 평가했을 때, $\lambda=0.7$의 동적 모델은 장당 시간을 0.91초에서 0.69초로 줄였고 FID는 19.88에서 19.75로 낮아졌다(표 13). 저자들은 비디오 생성과 제어 가능한 생성을 후속 적용 과제로 제시했다.
