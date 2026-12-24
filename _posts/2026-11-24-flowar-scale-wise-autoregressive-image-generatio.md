---
title: "FlowAR: Scale-wise Autoregressive Image Generation Meets Flow Matching"
seo_title: "FlowAR 논문 리뷰: 스케일별 자기회귀와 플로 매칭의 결합"
date: 2026-11-24 16:11:58 +0900
permalink: /posts/flowar-scale-wise-autoregressive-image-generatio/
categories:
  - AI
  - Paper Review
tags: [paper-review, autoregressive, flow-matching, image-generation, vae]
description: "FlowAR는 자기회귀 트랜스포머로 스케일별 조건을 만들고, 플로 매칭으로 VAE의 연속 잠재를 생성한다. Spatial-adaLN이 조건을 주입하는 방식과 ImageNet-256·512에서의 FID·IS 결과를 살펴본다."
related: [visual-autoregressive-modeling, auto-encoding-variational-bayes, flow-matching]
paper:
  authors: "Sucheng Ren, Qihang Yu, Ju He, Xiaohui Shen, Alan Yuille, Liang-Chieh Chen"
  venue: "Proceedings of the 42nd International Conference on Machine Learning, Vancouver, Canada. PMLR 267, 2025."
  code: "https://github.com/OliverRensu/FlowAR"
---

## VAR의 잔차 토크나이저와 FlowAR의 연속 잠재

FlowAR는 낮은 해상도에서 높은 해상도 순으로 이미지의 연속 잠재 맵을 생성한다. 자기회귀(autoregressive) 트랜스포머가 클래스와 이전 스케일에서 현재 스케일의 조건을 만들고, 플로 매칭(flow matching) 모듈이 그 조건에 따라 노이즈를 잠재 맵으로 바꾼다.

토큰 단위 이미지 자기회귀 모델은 이산 토큰 격자를 1차원 순서열로 펼친 다음 앞선 토큰을 조건으로 다음 토큰을 예측한다. [VAR](/posts/visual-autoregressive-modeling/)는 예측 단위를 2차원 토큰 맵으로 옮겼다. $s_k$를 $h_k\times w_k$ 격자의 $k$번째 토큰 맵, $s_{<k}$를 그보다 앞선 맵, $n$을 스케일 수, $\Theta$를 모델 파라미터라고 하면 VAR의 목적함수는 식 (4)와 같다. 각 스케일에서 앞선 맵이 주어졌을 때 현재 맵의 음의 로그 가능도를 계산해 더한다.

$$
\mathcal{L}
= -\sum_{k=1}^{n}\log p(s_k\mid s_{<k},\Theta).
$$

스케일 사이에는 생성 순서가 있고, 한 스케일에서는 $h_k w_k$개 위치의 범주형 분포(categorical distribution)를 동시에 예측한다. VAR의 다중 스케일 잔차 VQGAN이 $\{1,2,3,4,5,6,8,10,13,16\}$에서 이산 맵을 만들도록 학습되므로 생성기도 같은 스케일 구성에 맞춰진다.

FlowAR는 기성 변분 오토인코더(variational autoencoder, VAE)가 출력한 연속 잠재 맵에서 스케일을 구성한다. 연속 잠재에 확산을 적용한 MAR도 이산 코드북 없이 자기회귀 생성을 구성한다. MAR의 확산 모듈은 토큰별 분포를 모델링하고, FlowAR의 플로 매칭 모듈은 한 스케일의 공간 격자 전체를 처리한다.

![VAR와 FlowAR의 토크나이저 및 생성기 비교](/assets/img/posts/flowar-scale-wise-autoregressive-image-generatio/figure2.png){: w="800" }
_그림 2. VAR의 잔차 토크나이저는 스케일별 이산 맵을 만들고, FlowAR는 VAE 잠재를 축소해 연속 맵을 만든다._

## VAE 잠재의 다운샘플링과 자기회귀 조건

$F\in\mathbb{R}^{c\times h\times w}$는 VAE가 이미지에서 추출한 연속 잠재 맵이다. $c$는 채널 수, $h,w$는 공간 축의 크기다. FlowAR의 $i$번째 맵을 $s^i$, 전체 스케일 수를 $n$이라 두면 식 (5)는 다음과 같다.

$$
S=\{s^1,s^2,\ldots,s^n\}
=\{\operatorname{Down}(F,2^{n-1}),
\operatorname{Down}(F,2^{n-2}),\ldots,\operatorname{Down}(F,1)\}.
$$

$\operatorname{Down}(F,r)$는 잠재의 공간 축을 $r$배 축소하고, $r=1$이면 $F$를 그대로 반환한다. 각 스케일의 학습용 맵은 가장 높은 해상도의 잠재 $F$에서 직접 얻는다. 최상위 잠재가 $16\times16$인 기본 구성은 $n=5$이며, 정사각 격자의 한 변이 $1,2,4,8,16$ 순서로 커진다.

$T$를 자기회귀 트랜스포머, $C$를 클래스 조건, $\hat{s}^i$를 현재 스케일의 의미 특징(semantics)이라 두면 식 (6)의 입력은 클래스 조건 뒤에 이전 잠재 맵을 각각 두 배 확대해 이은 순서열이다.

$$
\hat{s}^i
= T\bigl([C,\operatorname{Up}(s^1,2),\ldots,
\operatorname{Up}(s^{i-1},2)]\bigr),
\qquad i=1,\ldots,n.
$$

첫 스케일에는 $C$만 들어간다. $8\times8$ 스케일의 조건을 만들 때는 앞선 $1\times1$, $2\times2$, $4\times4$ 맵을 각각 $2\times2$, $4\times4$, $8\times8$로 확대해 입력한다. 출력 $\hat{s}^i$는 현재 목표 맵 $s^i$와 같은 모양이어서 플로 매칭에서 두 맵의 공간 위치를 대응시킬 수 있다.

![VAE 잠재에서 스케일별 조건과 속도를 계산하는 FlowAR 구조](/assets/img/posts/flowar-scale-wise-autoregressive-image-generatio/figure3.jpg){: w="800" }
_그림 3. 자기회귀 트랜스포머는 클래스 조건과 앞선 맵에서 의미 특징을 만든다. 플로 매칭 모듈은 각 스케일의 속도를 예측할 때 해당 스케일의 의미 특징을 조건으로 받는다._

## 노이즈와 목표 잠재 사이의 보간 및 속도 표적

스케일 $i$에서 목표 잠재는 $s^i$, 출발점은 같은 모양의 노이즈 샘플 $F_0^i$다. 논문은 출발 분포의 예로 표준정규분포를 사용한다. 학습 중 $t\in[0,1]$을 샘플링하고 두 끝점을 보간해 식 (7)의 입력 $F_t^i$를 만든다.

$$
F_t^i=t s^i+(1-t)F_0^i.
$$

$t=0$이면 노이즈, $t=1$이면 목표 잠재에 도달한다. 식 (7)을 $F_0^i+t(s^i-F_0^i)$로 정리하고 두 끝점을 고정한 채 $t$로 미분하면 식 (8)의 표적 속도가 나온다.

$$
V_t^i=\frac{dF_t^i}{dt}=s^i-F_0^i.
$$

한 쌍이 만드는 직선의 속도는 노이즈에서 목표 잠재로 향하며 시간에 따라 일정하다. 출발 노이즈와 목표 잠재의 쌍이 달라지면 표적 속도도 달라진다. 플로 매칭 모듈 $\operatorname{FM}$은 경로 위의 위치 $F_t^i$, 앞선 스케일의 정보를 담은 $\hat{s}^i$, 시간 $t$를 받아 속도를 예측한다. 식 (9)는 모듈 파라미터 $\theta$로 예측한 속도와 표적 속도 사이의 제곱 오차를 스케일별로 더한다.

$$
\mathcal{L}
=\sum_{i=1}^{n}
\left\|\operatorname{FM}(F_t^i,\hat{s}^i,t;\theta)-V_t^i\right\|^2.
$$

## Spatial-adaLN의 위치별 배율·이동·게이트

현재 스케일의 입력 $F_t^i$와 의미 특징 $\hat{s}^i$를 각각 펼쳐 시퀀스 축으로 이어 붙이면 같은 길이의 두 시퀀스가 들어가므로 입력 토큰 수가 두 배가 된다. FlowAR의 공간 적응형 층 정규화(spatially adaptive layer normalization, Spatial-adaLN)는 각 위치의 의미 특징으로 플로 매칭 트랜스포머 블록의 정규화와 출력을 변조한다.

$F_t^{i'}$는 블록의 중간 특징이고, $\hat{F}_t^{i'}$는 어텐션 단계의 결과, $F_t^{i''}$는 블록 출력이다. $\operatorname{Attn}$은 어텐션, $\operatorname{LN}$은 층 정규화, $\operatorname{MLP}$는 다층 퍼셉트론이며 $\odot$는 공간 위치를 맞춰 적용하는 곱을 나타낸다. 식 (10)은 의미 특징과 시간으로 계산한 계수를 어텐션과 MLP에 각각 적용한다.

$$
\begin{aligned}
\alpha_1,\alpha_2,\beta_1,\beta_2,\gamma_1,\gamma_2
&=\operatorname{MLP}(\hat{s}^i+t),\\
\hat{F}_t^{i'}
&=\operatorname{Attn}\bigl(\gamma_1\odot
\operatorname{LN}(F_t^{i'})+\beta_1\bigr)\odot\alpha_1,\\
F_t^{i''}
&=\operatorname{MLP}\bigl(\gamma_2\odot
\operatorname{LN}(\hat{F}_t^{i'})+\beta_2\bigr)\odot\alpha_2.
\end{aligned}
$$

$\gamma$는 정규화된 특징의 배율, $\beta$는 이동량, $\alpha$는 각 연산의 출력 게이트다. 첨자 1은 어텐션, 2는 그 뒤의 MLP에 대응한다. 공간 평균으로 조건을 만드는 adaLN은 모든 위치에 같은 변조 계수를 적용한다. Spatial-adaLN은 위치별로 계산한 계수를 플로 매칭 모듈의 모든 트랜스포머 블록에 적용한다.

## 스케일별 속도장 적분과 생성 잠재의 재입력

학습에서는 VAE 잠재에서 얻은 이전 스케일로 $\hat{s}^i$를 계산한다. 추론에서는 클래스 조건으로 시작해, 각 스케일에서 생성한 잠재 맵을 이후 스케일의 조건 계산에 사용한다. 한 스케일을 생성하는 동안에는 $\hat{s}^i$를 고정하고, 현재 잠재와 시간에 따른 예측 속도장을 노이즈에서부터 적분한다. 표준정규 노이즈를 쓰는 기본 구성의 추론은 다음과 같이 나타낼 수 있다.

```text
context = [class_condition]
for i = 1, …, n:
    semantics = T(context)에서 현재 스케일 i에 해당하는 출력
    noise = 표준정규분포에서 semantics와 같은 모양으로 샘플링
    latent = noise에서 시작해 semantics로 조건화한 FM의 속도장을 t=0에서 t=1까지 적분
    if i < n:
        context에 Up(latent, 2) 추가
image = VAE 디코더로 마지막 latent 복원
```

자기회귀 트랜스포머는 앞선 입력의 키와 값을 KV 캐시(key-value cache)에서 재사용한다.

## ImageNet-256·512의 FID와 IS 비교

논문은 ImageNet의 클래스 조건부 생성에서 프레셰 인셉션 거리(Fréchet Inception Distance, FID), 인셉션 점수(Inception Score, IS), 정밀도(precision), 재현율(recall)을 보고한다. ImageNet-256의 VAR는 공식 코드와 사전학습 가중치로 평가했다. 부록 Table 6의 FlowAR 학습 설정에는 AdamW, 총 400에폭, 100에폭 워밍업, 배치 크기 1,024, 최대 학습률 $2\times10^{-4}$가 포함된다.

**Table 1. ImageNet-256 클래스 조건부 생성 결과 중 주요 비교**

| 모델 | 파라미터 | FID ↓ | IS ↑ | 정밀도 ↑ | 재현율 ↑ |
|---|---:|---:|---:|---:|---:|
| StyleGAN | 166M | 2.30 | 265.1 | 0.78 | 0.53 |
| DiT | 675M | 2.27 | 278.2 | 0.83 | 0.57 |
| SiT | 675M | 2.06 | 270.3 | 0.82 | 0.59 |
| LlamaGen-3B | 3.1B | 2.18 | 263.3 | 0.81 | 0.58 |
| VAR-d12 | 132M | 5.81 | 201.3 | 0.81 | 0.45 |
| FlowAR-S | 170M | 3.61 | 234.1 | 0.83 | 0.50 |
| VAR-d16 | 310M | 3.55 | 280.4 | 0.84 | 0.51 |
| FlowAR-B | 300M | 2.90 | 272.5 | 0.84 | 0.54 |
| VAR-d20 | 600M | 2.95 | 302.6 | 0.83 | 0.56 |
| FlowAR-L | 589M | 1.90 | 281.4 | 0.83 | 0.57 |
| VAR-d30 | 2.0B | 1.97 | 323.1 | 0.82 | 0.59 |
| FlowAR-H | 1.9B | 1.65 | 296.5 | 0.83 | 0.60 |

FlowAR-L은 비슷한 크기의 VAR-d20과 2.0B 파라미터의 VAR-d30보다 낮은 FID를 기록했다. 원문의 Table 1 전체에서 FID는 FlowAR-H가 가장 낮고, IS는 VAR-d30이 가장 높다.

**Table 2. ImageNet-512 클래스 조건부 생성 결과**

| 모델 | 파라미터 | FID ↓ | IS ↑ |
|---|---:|---:|---:|
| BigGAN | 158M | 8.43 | 177.9 |
| MaskGiT | 227M | 7.32 | 156.0 |
| VQGAN | 227M | 26.52 | 66.8 |
| DiT-XL/2 | 675M | 3.04 | 240.8 |
| VAR-d36 | 2.3B | 2.63 | 303.2 |
| FlowAR-L | 590M | 2.43 | 295.1 |

ImageNet-512에서 FlowAR-L은 논문 본문 기준으로 VAR-d36 파라미터의 25.6%를 사용하며 FID를 0.20 낮췄다. IS는 VAR-d36이 더 높았다. 두 표에서 모델 규모를 비교하는 기준은 파라미터 수다. 실제 생성 시간에는 각 스케일에서 속도장을 반복 평가하는 비용도 들어간다.

## 토큰별·스케일별 예측과 의미 특징 주입의 절제 실험

Table 4는 예측 단위와 분포 모델을 교차 비교한다. 토큰별 대안은 개별 토큰에 MLP를 적용한다. 스케일별 모듈은 여러 위치를 함께 처리해 토큰 간 상호작용을 모델링할 수 있다.

| 예측 단위 | 분포 모델 | FID ↓ | IS ↑ |
|---|---|---:|---:|
| 토큰별 | 확산 | 6.85 | 155.6 |
| 토큰별 | 플로 매칭 | 6.15 | 184.1 |
| 스케일별 | 확산 | 3.93 | 223.9 |
| 스케일별 | 플로 매칭 | 3.61 | 234.1 |

토큰별 MLP에서 스케일별 모듈로 바꾸면 같은 분포 모델을 사용하는 행 사이의 FID가 확산에서는 2.92, 플로 매칭에서는 2.54 낮아진다. 두 차이 모두 스케일별 구성을 유지한 채 확산에서 플로 매칭으로 바꿨을 때의 0.32보다 크다.

Table 5에서는 플로 매칭 모듈에 의미 특징을 전달하는 방식을 바꿨다.

| 조건 주입 방식 | FID ↓ | IS ↑ |
|---|---:|---:|
| 공간 평균으로 조건화한 adaLN | 14.28 | 111.9 |
| 시퀀스 축 연결 | 9.22 | 146.9 |
| 원소별 덧셈 | 6.22 | 188.2 |
| 교차 어텐션 | 5.37 | 202.5 |
| 채널 축 연결 | 4.85 | 210.9 |
| Spatial-adaLN | 3.61 | 234.1 |

대응 위치의 의미 특징을 보존하는 채널 축 연결은 공간 평균 adaLN과 시퀀스 축 연결보다 FID가 낮고 IS가 높았다. 위치별 의미 특징을 정규화와 게이트에 반영하는 Spatial-adaLN은 이 비교에서 FID가 가장 낮고 IS가 가장 높았다.

## 토크나이저 호환성과 스케일 축소의 실험 범위

Table 3에서 FlowAR는 DC-AE, SD-VAE, MAR-VAE를 각각 사용해 생성 결과를 보고했다. 표의 파라미터 수는 토크나이저 기준이다. VAR 행은 토크나이저와 생성기가 함께 달라지는 시스템 간 비교다.

| 토크나이저 | 토크나이저 파라미터 | 생성기 | FID ↓ | IS ↑ |
|---|---:|---|---:|---:|
| 다중 스케일 잔차 VQGAN | 109.0M | VAR | 5.81 | 201.3 |
| DC-AE | 323.4M | FlowAR | 4.22 | 220.9 |
| SD-VAE | 83.7M | FlowAR | 3.94 | 231.0 |
| MAR-VAE | 66.5M | FlowAR | 3.61 | 234.1 |

![MAR-VAE와 SD-VAE를 사용한 FlowAR 생성 예시](/assets/img/posts/flowar-scale-wise-autoregressive-image-generatio/figure4.jpg){: w="800" }
_그림 4. 같은 클래스에 대해 MAR-VAE를 사용한 구성(위)과 SD-VAE를 사용한 구성(아래)의 생성 예시._

부록 Table 8에서 입력 이미지를 스케일별로 줄인 뒤 VAE에 넣은 구성의 FID는 12.19였고, 식 (5)처럼 VAE가 만든 잠재를 줄인 구성의 FID는 3.61이었다.

부록 Table 9의 VARs는 VAR의 스케일을 $\{1,2,4,8,16\}$으로 바꾼 구성이다. 이 구성은 학습에 실패해 FID와 IS를 `N/A`로 표시했다.

| 생성기 | 스케일 | FID ↓ | IS ↑ |
|---|---|---:|---:|
| VAR | $\{1,2,3,4,5,6,8,10,13,16\}$ | 5.81 | 201.3 |
| VARs | $\{1,2,4,8,16\}$ | N/A | N/A |
| FlowAR | $\{1,2,4,8,16\}$ | 3.61 | 234.1 |
| FlowAR | $\{1,4,8,16\}$ | 4.88 | 200.1 |
| FlowAR | $\{1,4,16\}$ | 6.10 | 194.2 |

FlowAR는 스케일을 세 개로 줄인 구성에서도 학습됐다. 스케일 축소는 바깥 생성 루프의 반복 횟수를 줄인다. 이 실험에서 스케일 수가 줄수록 FID는 높아지고 IS는 낮아졌다. 세 스케일 FlowAR의 FID는 열 스케일 VAR의 5.81보다 높았다.

실험 범위는 ImageNet의 클래스 조건부 이미지 생성이다. 저자들은 텍스트-이미지와 텍스트-비디오 생성을 후속 확장 대상으로 제시했으며, ImageNet에서 학습한 모델이 데이터의 편향을 물려받을 수 있다고 밝혔다.
