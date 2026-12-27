---
title: "NUWA-XL: Diffusion over Diffusion for eXtremely Long Video Generation"
seo_title: "NUWA-XL 논문 리뷰: 확산 위의 확산으로 긴 비디오 생성"
date: 2026-11-29 01:35:15 +0900
permalink: /posts/nuwa-xl-diffusion-over-diffusion-for-extremely-l/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-generation, diffusion, latent-diffusion, parallel-inference]
description: "NUWA-XL은 전역 확산으로 키프레임을 만들고 같은 깊이의 로컬 구간을 병렬로 채운다. FlintstonesHD 실험에서 영상 길이와 해상도에 따른 품질 및 추론 시간을 비교한다."
related: [ldm, improved-video-vae-for-latent-video-diffusion, survey-on-video-diffusion-models]
paper:
  authors: "Shengming Yin, Chenfei Wu, Huan Yang, Jianfeng Wang, Xiaodong Wang, Minheng Ni, Zhengyuan Yang, Linjie Li, Shuguang Liu, Fan Yang, Jianlong Fu, Gong Ming, Lijuan Wang, Zicheng Liu, Houqiang Li, Nan Duan"
  venue: "ACL 2023"
  institutions: ["University of Science and Technology of China", "Microsoft Research Asia", "Microsoft Azure AI"]
  notable_authors: ["Houqiang Li"]
---

## 전역 키프레임과 로컬 확산의 시간 계층

TATS처럼 짧은 클립으로 학습한 모델을 슬라이딩 윈도(sliding window)로 이어 쓰면 장편 영상을 학습 데이터로 준비하는 부담이 줄어든다. 추론에서는 앞 구간의 생성 결과가 다음 구간의 입력이 되므로 구간을 순서대로 생성해야 한다. 학습 때 다룬 시간 범위와 추론 때 등장인물이나 장면의 일관성을 유지해야 하는 시간 범위에도 차이가 생긴다.

NUWA-XL의 전역 확산(global diffusion)은 영상 전체에 걸쳐 시간 간격이 넓은 프롬프트 $L$개를 받아 키프레임 $L$개를 생성한다. 로컬 확산(local diffusion)은 각 구간의 양끝에 놓인 인접 키프레임과 해당 구간의 프롬프트 $L$개를 조건으로 가운데 $L-2$개 프레임을 채운다. 다음 단계에서는 새로 촘촘해진 타임라인의 인접 프레임을 양끝 조건으로 삼는다. 같은 깊이의 구간은 양끝 프레임이 이미 정해져 있어 병렬로 처리할 수 있고, 다음 깊이는 이번 단계에서 만든 프레임을 기다린다.

![전역 확산으로 만든 키프레임 사이를 여러 단계의 로컬 확산으로 채우는 구조](/assets/img/posts/nuwa-xl-diffusion-over-diffusion-for-extremely-l/figure1.jpg){: w="800" }
_그림 1. 전역 확산이 만든 키프레임을 시작으로, 로컬 확산은 단계마다 더 짧은 구간을 채운다._

첫 로컬 단계까지의 프레임 수는 $L+(L-1)(L-2)$이며, 논문은 이를 $L^2$로 근사한다. 정확한 개수를 구하려면 전역 확산을 첫 단계로 세고 깊이 $d$의 프레임 수를 $N_d$로 놓는다. 모든 인접 구간을 채우고 공유 끝점을 한 번씩만 세면, $N_d-1$개 구간에 각각 $L-2$개를 삽입하므로 다음 관계가 성립한다.

$$
N_1=L,\qquad
N_{d+1}=N_d+(N_d-1)(L-2),\qquad
N_d=1+(L-1)^d.
$$

논문은 깊이 $m$까지 전개한 프레임 수의 규모를 $O(L^m)$으로 표기한다. $L=16$에서 전역 확산 한 단계와 로컬 확산 두 단계를 완전히 전개하면 $1+15^3=3{,}376$프레임이 된다.

학습에서는 장편 영상의 3,376프레임에 걸친 범위에서 시간 간격을 두고 프레임을 뽑는다. 전역 모델은 성긴 표본으로 긴 시간 범위를 다루고, 로컬 모델은 더 짧은 간격의 프레임을 본다. 로컬 모델의 양끝 조건은 학습 시 원본 클립에서, 계층 추론 시 앞 단계에서 생성한 프레임에서 가져온다.

## T-KLVAE의 시간층과 항등 초기화

NUWA-XL은 영상 프레임을 저차원 잠재 표현으로 압축한 뒤 그 공간에서 확산을 계산한다. T-KLVAE는 사전학습된 이미지 KLVAE의 공간 모듈을 유지하고 시간 합성곱(temporal convolution)과 시간 어텐션(temporal attention)을 추가한다. 영상 배치 $v\in\mathbb{R}^{b\times L\times C\times H\times W}$에서 $b$는 배치 크기, $L$은 프레임 수, $C,H,W$는 픽셀 채널 수와 공간 크기다. 각 프레임을 처리하는 공간 합성곱 뒤에 시간 합성곱을 적용해 프레임 축을 따라 정보를 섞는다. 인코더의 출력은 잠재 채널 수가 $c$, 공간 크기가 $h,w$인 $x_0\in\mathbb{R}^{b\times L\times c\times h\times w}$다.

시간 합성곱의 가중치 $W^{\mathrm{conv1d}}\in\mathbb{R}^{c_{\mathrm{out}}\times c_{\mathrm{in}}\times k}$에서 $k$는 시간 커널 길이이며 $c_{\mathrm{in}}=c_{\mathrm{out}}$이다. 모든 가중치를 0으로 둔 뒤, 채널 $i$를 같은 채널로 연결하는 커널의 가운데 위치만 1로 둔다. $\mathbin{//}$는 정수 나눗셈이다.

$$
W^{\mathrm{conv1d}}[i,i,(k-1)\mathbin{//}2]=1.
\tag{1}
$$

커널의 가운데 위치가 출력과 같은 시점의 입력을 읽도록 정렬하면 시간 합성곱은 초기 상태에서 같은 채널의 값을 그대로 전달한다. 공간 어텐션 뒤에 붙인 시간 어텐션은 출력 투영 가중치를 0으로 초기화한다.

$$
W^{\mathrm{att\_out}}=0.
\tag{2}
$$

이 초기화는 학습을 시작할 때 사전학습된 공간 경로의 동작을 보존하기 위한 설계다. 디코더에도 같은 초기화 전략을 적용하며, T-KLVAE의 학습 목적은 이미지 KLVAE와 같다.

## MTD의 시각 조건과 전체 잠재 텐서의 잡음 예측

마스크 시간 확산(Mask Temporal Diffusion, MTD)은 전역 모델과 로컬 모델에 공통으로 쓰인다. CLIP 텍스트 인코더는 프롬프트 $L$개를 $p\in\mathbb{R}^{b\times L\times \ell_p\times d_p}$로 바꾼다. $\ell_p$는 프롬프트당 토큰 수, $d_p$는 토큰 임베딩 차원이다. $t$는 $1$부터 $T$까지의 확산 시점이며, $\tau(t)$는 논문에서 같은 기호 $t$로 적은 시점 임베딩을 구분한 표기다.

순방향 확산의 한 단계는 가우시안 전이다. 평균의 계수 $\sqrt{\alpha_t}$는 이전 잠재 상태의 스케일을 조정하고, $1-\alpha_t$는 각 좌표에 더하는 잡음의 분산을 정한다. $I$는 단위행렬이다.

$$
q(x_t\mid x_{t-1})=\mathcal{N}\!\left(x_t;\sqrt{\alpha_t}\,x_{t-1},(1-\alpha_t)I\right).
\tag{3}
$$

이 전이를 반복하면 누적 계수는 $\bar\alpha_0=1$에서 시작해 $\bar\alpha_t=\alpha_t\bar\alpha_{t-1}$로 갱신된다. $x_0$가 주어졌을 때 직전 상태의 좌표별 잡음 분산이 $1-\bar\alpha_{t-1}$이면, 다음 상태의 분산은 $\alpha_t(1-\bar\alpha_{t-1})+(1-\alpha_t)=1-\bar\alpha_t$다. 초기 신호에 곱해지는 계수는 $\sqrt{\bar\alpha_t}$다. 따라서 학습에서는 $t$를 균등하게 뽑고 해당 시점의 $x_t$를 한 번에 만들 수 있다.

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal{N}(0,I).
\tag{4}
$$

시각 조건 영상 $v_0^c$는 별도 경로로 들어간다. 전역 모델은 이 영상의 픽셀 값을 모두 0으로 두고, 로컬 모델은 첫 프레임과 마지막 프레임을 남겨 가운데 $L-2$개 프레임을 마스킹한다. T-KLVAE는 조건 영상을 $x_0^c$로 인코딩한다. 마스크 3D U-Net(Mask 3D-UNet)은 $x_t,p,\tau(t),x_0^c$를 받아 $x_t$ 및 $\epsilon$과 같은 $b\times L\times c\times h\times w$ 형상의 잡음을 예측한다.

$$
\mathcal{L}_\theta=\left\|\epsilon-\epsilon_\theta(x_t,p,\tau(t),x_0^c)\right\|_2^2.
\tag{5}
$$

식 (5)는 식 (4)에서 샘플링한 잡음과 예측한 잡음의 차이를 전체 잠재 텐서에서 계산한다. 마스크는 별도의 조건 경로에서 어느 프레임을 시각 조건으로 제공했는지 표시한다.

![프롬프트와 시각 조건을 받아 잠재 영상의 잡음을 예측하는 MTD](/assets/img/posts/nuwa-xl-diffusion-over-diffusion-for-extremely-l/figure2.png){: w="800" }
_그림 2. 보라색은 확산 상태, 초록색은 시각 조건, 검은 점선은 잡음 예측 오차를 계산하는 학습 경로를 나타낸다._

## UpBlock의 시각 조건 주입과 축별 어텐션

마스크 3D U-Net은 스킵 연결(skip connection)을 가진 여러 해상도의 DownBlock과 UpBlock으로 구성된다. 시각 조건 잠재값 $x_0^c$는 연쇄 합성곱을 거쳐 각 해상도에 맞춰 전달된다. 마지막 UpBlock은 스킵 특징과 입력 특징을 채널 축으로 연결하고, 채널 수를 맞춘 뒤 시점 임베딩을 채널별로 더한다.

이 블록의 특징 채널 수를 $c_s$, 공간 크기를 $h_s,w_s$로 쓰면, 공간 합성곱은 특징을 $(bL)\times c_s\times h_s\times w_s$로 보고 프레임마다 처리한다. 시간 합성곱은 $(b h_s w_s)\times c_s\times L$로 재배열해 같은 공간 위치의 프레임들을 연결한다. 공간층은 사전학습된 텍스트-이미지 생성 모델의 가중치로 시작하고, 시간층은 항등 연산으로 초기화한다.

시각 조건 $x_0^c$는 로컬 확산에서 양끝 프레임의 내용을 전달하고, 단일 채널 이진 마스크 $x_0^m$은 어떤 프레임이 조건인지 표시한다. 각 입력을 0으로 초기화한 합성곱에 통과시켜 스케일 $w^c,w^m$과 이동량 $b^c,b^m$을 얻고, 은닉 상태 $\mathbf h$에 차례대로 적용한다.

$$
\mathbf h\leftarrow w^c\cdot\mathbf h+b^c+\mathbf h
\tag{10}
$$

$$
\mathbf h\leftarrow w^m\cdot\mathbf h+b^m+\mathbf h.
\tag{11}
$$

초기에는 두 조건 경로의 스케일 보정과 이동량이 0이므로 잔차항 $\mathbf h$가 입력 특징을 그대로 전달한다. 이어서 공간 자기 어텐션(SA)은 한 프레임의 $h_sw_s$개 공간 위치를 시퀀스로 삼는다. 쿼리 $Q^{SA}$, 키 $K^{SA}$, 값 $V^{SA}$는 모두 해당 프레임의 은닉 상태를 투영한 결과다.

$$
\widetilde{Q}^{SA}=\operatorname{Selfattn}\!\left(Q^{SA},K^{SA},V^{SA}\right).
\tag{13}
$$

프롬프트 교차 어텐션(PA)은 프레임의 공간 특징에서 쿼리 $Q^{PA}$를, 해당 프레임의 $\ell_p$개 프롬프트 토큰에서 키 $K^{PA}$와 값 $V^{PA}$를 얻는다. 공간 특징과 프롬프트를 같은 순서로 펼쳐 배치와 프레임 축을 $bL$로 묶으면, 각 프레임의 공간 위치가 그 프레임에 대응하는 프롬프트를 참조한다.

$$
\widetilde{Q}^{PA}=\operatorname{Crossattn}\!\left(Q^{PA},K^{PA},V^{PA}\right).
\tag{15}
$$

마지막으로 시간 자기 어텐션(TA)은 각 공간 위치에서 $L$개 프레임을 하나의 시퀀스로 처리한다. 세 어텐션을 거친 특징은 공간 합성곱으로 목표 해상도에 맞춰 업샘플링된다.

![마스크 3D U-Net의 마지막 UpBlock에서 시각 조건과 프롬프트를 주입하는 경로](/assets/img/posts/nuwa-xl-diffusion-over-diffusion-for-extremely-l/figure3.png){: w="700" }
_그림 3. 마지막 UpBlock에서 시각 조건과 이진 마스크는 합성곱 뒤의 특징을 조정하고, 프롬프트는 교차 어텐션의 키와 값으로 들어간다._

## 각 구간의 역확산과 픽셀 복원

추론에서 MTD는 순수 잡음 $x_T$에서 시작해 $t=T,T-1,\ldots,1$ 순으로 잠재 상태를 갱신한다. 논문의 식 (16)에서 $\alpha_t,\bar\alpha_t,\beta_t$는 확산 스케줄의 계수다.

$$
\begin{aligned}
x_{t-1}
&=\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\,
\epsilon_\theta(x_t,p,\tau(t),x_0^c)\right)\\
&\quad+\frac{(1-\bar\alpha_{t-1})\beta_t}{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal{N}(0,I).
\end{aligned}
\tag{16}
$$

첫 항은 조건부 잡음 예측으로 현재 잠재 상태를 보정하고 스케일을 조정한다. 둘째 항은 스케줄의 분수 계수를 곱한 가우시안 잡음을 더한다. $1-\bar\alpha_1\ne0$이면 마지막 갱신에서 $\bar\alpha_0=1$을 대입했을 때 이 잡음 항은 0이 된다. 역확산을 마치면 T-KLVAE 디코더가 잠재 코드 $x_0$를 픽셀 영상 $v_0$로 바꾼다.

## FlintstonesHD에서 프레임 수와 해상도에 따른 결과

FlintstonesHD는 편당 평균 38,000프레임이고 해상도가 $1440\times1080$인 원본 만화 166편을 바탕으로 만든 장편 영상 벤치마크다. 저자들은 이미지 캡셔닝 모델 GIT2로 프레임별 설명을 생성하고 일부 오류를 수작업으로 걸러냈다. 프레임별 설명은 긴 간격에서 줄거리를, 짧은 간격에서 개별 동작을 나타내는 프롬프트로 쓸 수 있다.

Avg-FID는 프레셰 인셉션 거리(Fréchet Inception Distance, FID)로 생성 프레임의 평균 품질을 평가한다. B-FVD-16은 긴 영상을 16프레임 블록으로 나눠 각 블록의 프레셰 비디오 거리(Fréchet Video Distance, FVD)를 평균한 값이다. 두 지표 모두 낮을수록 좋다.

| 생성 길이 | 지표 | Phenaki/128 | 텍스트 조건 FDM/128 | NUWA-XL/128 | NUWA-XL/256 |
| ---: | --- | ---: | ---: | ---: | ---: |
| — | 생성 구조 | AR over AR | AR over Diffusion | Diffusion over Diffusion | Diffusion over Diffusion |
| 16프레임 | Avg-FID ↓ | 40.14 | 34.47 | 35.95 | 32.66 |
| 16프레임 | B-FVD-16 ↓ | 544.72 | 532.94 | 520.19 | 580.21 |
| 16프레임 | 추론 시간 ↓ | 4초 | 7초 | 7초 | 15초 |
| 256프레임 | Avg-FID ↓ | 43.13 | 38.28 | 35.68 | 32.05 |
| 256프레임 | B-FVD-16 ↓ | 573.55 | 561.75 | 542.26 | 609.32 |
| 256프레임 | 추론 시간 ↓ | 65초 | 114초 | 17초 | 32초 |
| 1,024프레임 | Avg-FID ↓ | 48.56 | 43.24 | 35.79 | 32.07 |
| 1,024프레임 | B-FVD-16 ↓ | 622.06 | 618.42 | 572.86 | 642.87 |
| 1,024프레임 | 추론 시간 ↓ | 259초 | 453초 | 26초 | 51초 |

_표 1. 128과 256은 논문에 표기된 생성 해상도다. AR은 자기회귀(autoregressive)를 뜻한다. FDM 비교군은 저자들이 원래 FDM에 텍스트 입력을 추가한 구현이다._

해상도 128에서 NUWA-XL의 Avg-FID는 세 생성 길이에서 비슷한 수준을 유지했고, B-FVD-16의 상승 폭은 두 비교군보다 작았다. 16프레임에서는 Phenaki의 추론 시간이 가장 짧았고, 텍스트 조건 FDM의 Avg-FID가 NUWA-XL/128보다 낮았다. FDM/128 대비 NUWA-XL/128의 추론 시간 감소율은 256프레임에서 85.09%, 1,024프레임에서 94.26%였다. 1,024프레임 결과는 동일한 하드웨어 조건에서 453초와 26초를 비교한 값이다. NUWA-XL/256은 NUWA-XL/128에 비해 세 길이 모두에서 Avg-FID가 낮았고, B-FVD-16은 높았으며 추론 시간은 길었다.

B-FVD-16이 평가하는 단위는 개별 블록이다. 블록보다 멀리 떨어진 프레임의 비교는 그림 4의 정성 사례에서 볼 수 있다. 위쪽 자기회귀 확산(AR over Diffusion) 결과에서는 22번째와 1,688번째 프레임에서 프레드의 의상이 달라진다. 아래쪽 NUWA-XL 결과에서는 주황색 의상과 파란색 넥타이가 두 프레임에서 유지된다. 17~20번째 프레임 구간의 NUWA-XL 결과는 윌마에서 프레드로 숏이 바뀌는 모습을 보여 준다.

![FlintstonesHD 장편 생성에서 의상 일관성과 숏 전환을 비교한 프레임 예시](/assets/img/posts/nuwa-xl-diffusion-over-diffusion-for-extremely-l/figure4.jpg){: w="800" }
_그림 4. 각 프레임 번호는 오른쪽 아래에 있다. 노란색은 간격이 넓은 키프레임, 초록색은 간격이 좁은 프레임을 표시한다._

## 시간층 초기화와 시각 조건 주입의 효과

표 2(a)의 KLVAE는 프레임을 독립적으로 복원하는 기준 모델이다. 무작위 초기화한 시간층을 추가하면 FVD는 낮아지고 FID는 높아졌다. 시간층을 항등 초기화한 T-KLVAE는 세 설정 중 두 지표가 모두 가장 낮았다.

| 모델 | 시간층 초기화 | FID ↓ | FVD ↓ |
| --- | --- | ---: | ---: |
| KLVAE | 시간층 없음 | 4.71 | 28.07 |
| T-KLVAE-R | 무작위 | 5.44 | 12.75 |
| T-KLVAE | 항등 | 4.35 | 11.88 |

표 2(b)에서 다중 스케일 주입(multi-scale injection, MI)은 시각 조건을 넣는 해상도의 범위를, 대칭 주입(symmetry injection, SI)은 DownBlock까지 조건을 넣는지를 정한다. UpBlock에만 조건을 넣은 두 설정을 비교하면 최고 해상도에서 여러 해상도로 주입 범위를 넓힐 때 FID와 FVD가 낮아졌다. 여러 해상도에 주입하는 두 설정을 비교하면 DownBlock도 포함했을 때 두 지표가 더 낮아졌다.

| 모델 | MI | SI | FID ↓ | FVD ↓ |
| --- | :---: | :---: | ---: | ---: |
| MTD w/o MS | × | × | 39.28 | 548.90 |
| MTD w/o S | ✓ | × | 36.04 | 526.36 |
| MTD | ✓ | ✓ | 35.95 | 520.19 |

## 계층 깊이별 B-FVD-16과 로컬 길이의 메모리 한계

표 2(c)는 로컬 확산 길이 $L=16$에서 깊이 $m$을, 표 2(d)는 깊이 $m=3$에서 $L$을 바꿨다. 수치는 B-FVD-16이며 OOM은 실행 중 메모리 부족을 뜻한다.

| 깊이 $m$ | 로컬 확산 길이 $L$ | 16프레임 ↓ | 256프레임 ↓ | 1,024프레임 ↓ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 527.44 | 697.20 | 719.23 |
| 2 | 16 | 516.05 | 536.98 | 684.57 |
| 3 | 16 | 520.19 | 542.26 | 572.86 |
| 3 | 8 | 569.43 | 673.87 | 727.22 |
| 3 | 32 | OOM | OOM | OOM |

$L=16$에서 깊이 2는 16프레임과 256프레임에서 가장 낮은 B-FVD-16을 기록했고, 1,024프레임에서는 깊이 3의 점수가 가장 낮았다. 깊이 3을 고정하고 $L$을 8에서 16으로 늘리면 세 길이 모두 B-FVD-16이 낮아졌다. $L=32$에서는 논문의 실험 설정에서 세 길이 모두 메모리가 부족했다.

저자들이 검증한 도메인은 Flintstones 만화다. 이 방식으로 긴 시간 범위를 직접 학습하려면 긴 시간에 걸친 장면의 연결이 보존된 영상과 대응 프롬프트가 필요하다. 병렬 추론으로 지연 시간을 줄이려면 같은 깊이의 로컬 호출을 동시에 처리할 GPU 자원이 필요하다.
