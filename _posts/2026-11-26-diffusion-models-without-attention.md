---
title: "Diffusion Models Without Attention"
seo_title: "DiffuSSM 논문 리뷰: 어텐션 없이 상태 공간 모델로 확산하기"
date: 2026-11-26 00:05:37 +0900
permalink: /posts/diffusion-models-without-attention/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, state-space-models, image-generation, efficient-architectures]
description: "DiffuSSM은 잠재 격자의 전체 길이에서 양방향 상태 공간 모델로 문맥을 모으고, 짧은 시퀀스에서 모래시계 MLP를 계산한다. ImageNet과 LSUN 실험에서 생성 품질과 학습 연산량을 비교한다."
related: [ddpm, dit, ldm, u-vit]
paper:
  authors: "Jing Nathan Yan, Jiatao Gu, Alexander M. Rush"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Cornell University", "Apple"]
---

## 패치 크기가 정하는 어텐션의 입력 길이

고해상도 이미지의 잠재 표현을 위치별로 펼치면, 자기 어텐션(self-attention)이 처리하는 위치 쌍의 수는 시퀀스 길이의 제곱으로 늘어난다. DiffuSSM은 잠재 격자의 전체 길이에서 양방향 상태 공간 모델(state space model, SSM)로 장거리 문맥을 모으고, 피드포워드 계층(feed-forward network)의 연산은 더 짧은 시퀀스에 적용한다.

[잡음 제거 확산 확률 모델](/posts/ddpm/)(denoising diffusion probabilistic model, DDPM)의 신경망은 노이즈가 섞인 표현에서 역과정에 필요한 값을 추정한다. U-Net 계열은 여러 해상도의 특징 맵을 만들고 낮은 해상도에서 어텐션을 적용해 전역 문맥을 모은다. [DiT](/posts/dit/) 같은 확산 트랜스포머는 높이와 너비가 $H,W$인 입력을 한 변의 길이가 $P$인 패치로 나눈 뒤 패치마다 벡터 하나를 만든다. 시퀀스 길이는 $HW/P^2$다. $P$를 키우면 어텐션과 위치별 피드포워드 계층의 연산량이 함께 줄고, 패치 내부의 여러 공간 위치는 하나의 벡터로 표현된다.

논문의 실험에서 DiffuSSM은 사전 학습된 변분 오토인코더(variational autoencoder, VAE)의 잠재 공간에서 확산을 수행한다. 장거리 연산의 시퀀스 길이는 잠재 격자를 펼친 $L=HW$이며, 여기서 $H,W$는 잠재 격자의 높이와 너비다. ImageNet의 $256\times256$ 이미지는 $32\times32$ 잠재 격자의 1,024개 위치에, $512\times512$ 이미지는 $64\times64$ 잠재 격자의 4,096개 위치에 대응한다.

## 잠재 공간에서 예측하는 노이즈와 역과정 공분산

$x_0\in\mathbb R^{H\times W\times C}$를 깨끗한 잠재 표현, $x_t$를 같은 크기의 $t$번째 노이즈 상태로 둔다. $C$는 위치별 채널 수이며 $t$의 범위는 $1,\ldots,T$다. 식 (2)는 $x_0$를 조건으로 고정했을 때 시점 $t$의 주변분포를 준다.

$$
q(x_t\mid x_0)
=\mathcal N\!\left(x_t;\sqrt{\bar{\alpha_t}}\,x_0,\ (1-\bar{\alpha_t})I\right).
\tag{2}
$$

$\bar{\alpha_t}$는 원신호의 크기와 노이즈 분산을 함께 정하는 스칼라다. $I$는 잠재 표현을 벡터로 펼쳤을 때의 좌표에 대응하는 단위행렬이다. 식 (2)를 표본을 얻는 형태로 풀어쓰면 다음 관계가 성립한다.

$$
x_t=\sqrt{\bar{\alpha_t}}\,x_0
+\sqrt{1-\bar{\alpha_t}}\,\epsilon_t,
\qquad \epsilon_t\sim\mathcal N(0,I).
$$

이 관계를 이용하면 선택한 $t$와 $x_0$에서 학습용 $x_t$를 직접 만들 수 있다. 이때 사용한 $\epsilon_t$가 노이즈 예측기의 회귀 목표가 된다. 역과정은 식 (3)의 가우시안으로 매개변수화한다.

$$
p_\theta(x_{t-1}\mid x_t)
=\mathcal N\!\left(x_{t-1};\mu_\theta(x_t),\Sigma_\theta(x_t)\right).
\tag{3}
$$

평균 $\mu_\theta$는 이전 시점 $t-1$의 분포 중심을 정하고, 대각 공분산 $\Sigma_\theta$는 각 좌표의 샘플링 분산을 정한다. 논문은 DiT와 같이 평균을 예측 노이즈 $\epsilon_\theta(x_t)$의 함수로 두고, 노이즈 예측에는 제곱 오차 $\lVert\epsilon_\theta(x_t)-\epsilon_t\rVert_2^2$를 사용한다. 공분산 예측에는 전체 변분 목적함수(variational objective)를 사용한다. 학습이 끝나면 두 예측으로 정한 역과정 분포에서 이전 상태를 반복해서 샘플링한다.

## S4D의 선형 재귀를 긴 합성곱으로 계산하기

시퀀스 위치를 $k=1,\ldots,L$로 두고, 해당 위치의 스칼라 입력과 출력을 $u_k,y_k$로 쓴다. 이 절의 $x_k\in\mathbb R^N$은 SSM의 내부 상태이며 $x_0$는 그 초기 상태다. 이산 SSM은 상태를 한 위치씩 갱신한다.

$$
x_k=\overline A x_{k-1}+\overline B u_k,\qquad
y_k=\overline C x_k,
\qquad
\overline A\in\mathbb R^{N\times N},\quad
\overline B\in\mathbb R^{N\times1},\quad
\overline C\in\mathbb R^{1\times N}.
$$

$\overline B$는 현재 입력을 상태 공간에 넣고, $\overline A$는 이전 상태의 기여를 다음 위치로 전달하며, $\overline C$는 갱신된 상태에서 스칼라 출력을 읽는다. 이 재귀식을 $x_0$까지 전개하면 초기 상태와 각 입력의 기여가 드러난다.

$$
y_k=\overline C\overline A^k x_0+
\sum_{i=1}^{k}\bigl(\overline C\overline A^{k-i}\overline B\bigr)u_i.
$$

합에서 $u_i$에 곱하는 계수는 두 위치 사이의 거리 $k-i$로 정해진다. $\overline C\overline A^r\overline B$를 시차 $r$의 커널 계수로 놓으면 입력의 기여를 긴 합성곱(long convolution)으로 계산할 수 있다. 이 구조는 위치마다 같은 이산 계수를 쓰는 선형 재귀에서 나온다. 논문은 고속 푸리에 변환(fast Fourier transform, FFT)으로 길이 $L$의 합성곱을 $O(L\log L)$에 계산하고, 폭이 $D$인 입력에는 채널별 SSM의 FFT를 배치로 실행한다.

DiffuSSM은 대각 형태로 매개변수화한 S4D를 백본으로 사용한다. 연속시간 파라미터 $A,B,C$와 이산화 간격 $\Delta$를 학습해 재귀에 사용할 이산 계수를 얻는다. 장거리 블록에서는 두 방향의 SSM 출력을 같은 위치에서 이어 붙이고 다층 퍼셉트론(multilayer perceptron, MLP)에 통과시켜, 펼친 시퀀스의 각 위치가 앞쪽과 뒤쪽의 문맥을 함께 받도록 한다.

## SSM의 길이를 유지하는 모래시계 블록

모델은 노이즈가 섞인 잠재 격자를 펼쳐 길이 $L$의 시퀀스를 만든다. 모래시계(hourglass) 내부의 MLP는 길이 $J$의 축소된 표현 $\mathbf I\in\mathbb R^{J\times D}$를 사용한다. $M=L/J$는 길이의 확대·축소 비율이다. 아래 흐름은 짧은 표현을 확장해 양방향 SSM에 넣고, 그 출력을 다시 짧은 길이로 모으는 구간이다.

```text
I [J, D]
  → 짧은 위치마다 M개의 벡터로 확장
  → U [L, D]
  → 양방향 SSM
  → Y [L, 2D]
  → 긴 위치마다 2D/M개 채널로 투영하고 그룹 안에서 채널 결합
  → I′ [J, 2D]
```

확장하면 위치 수가 $JM=L$이 되므로 SSM은 잠재 격자의 전체 길이에서 동작한다. SSM 출력에서 같은 그룹에 속한 $M$개의 투영을 묶으면 짧은 위치 하나에 $M(2D/M)=2D$개 채널이 모인다. 게이트는 이 문맥 표현과 입력 경로의 투영을 짧은 위치 $j$에서 결합한다. $\sigma$는 활성화 함수이고 $\odot$는 원소별 곱이다.

$$
\mathbf O_j=\mathbf W^3
\left(
\sigma(\mathbf W^2\mathbf I'_j)
\odot
\sigma(\mathbf W^1\mathbf I_j)
\right).
$$

$\mathbf W^2$는 SSM에서 돌아온 문맥을, $\mathbf W^1$은 짧은 입력을 곱셈에 필요한 같은 폭으로 투영한다. 원소별 곱으로 입력에 따라 문맥 활성값을 조절하고, $\mathbf W^3$로 모델 폭 $D$에 맞춘다. 그림 2에서 결합 경로의 출력은 길이를 복원한 뒤 잔차 연결을 통해 블록 입력에 더해진다. 모델은 확산 스텝과 클래스 레이블을 위치별 조건으로 사용한다. 마지막 블록 뒤에서는 선형 디코더와 공간 축 재배열을 거쳐 입력 잠재 격자에 대응하는 노이즈와 역과정의 대각 공분산을 예측한다.

![잠재 표현을 펼친 뒤 양방향 SSM과 모래시계 피드포워드 계층을 적용하는 DiffuSSM 구조](/assets/img/posts/diffusion-models-without-attention/figure2.png){: w="800" }
_그림 2. 왼쪽은 잠재 표현을 펼치고 예측을 공간 격자로 되돌리는 전체 구조다. 가운데와 오른쪽은 블록의 잔차 연결, 조건 입력, 모래시계 하위 계층을 보여준다._

## 모래시계가 줄이는 선형항과 전체 길이 어텐션의 비용

블록의 선형 변환에는 $9D^2+2MD^2$개의 파라미터가 들어간다. $M=2$이면 $13D^2$로, DiT의 트랜스포머 코어에 해당하는 $12D^2$와 비슷한 규모다. DiT에는 적응형 계층 정규화(adaptive layer normalization) 같은 추가 구성 요소가 있고, 저자들은 전체 모델의 파라미터 수를 맞추기 위해 DiffuSSM 블록을 한 층 더 사용했다. 실험의 DiffuSSM-XL은 폭 $D=1152$, 블록 29개, 약 6억 7,300만 개의 파라미터를 갖는다.

논문의 층당 연산량에서 선형항만 합치면 $M=2$일 때 $13(L/2)D^2+LD^2=7.5LD^2$가 된다. 여기에는 긴 SSM 코어의 FFT 비용이 더해진다. 같은 모래시계 구조에서 전체 길이의 자기 어텐션을 쓰면 위치 쌍을 처리하는 $2DL^2$ 항이 생긴다. 이 항은 $LD^2$의 $2L/D$배다. 모델 폭에 비해 시퀀스가 길어질수록 위치 쌍의 연산이 총비용에서 더 큰 비중을 차지하므로, MLP를 짧은 길이에서 계산해 아끼는 연산량의 상대적 비중은 작아진다.

논문 그림 3은 층 수를 같게 둔 비교다. $P=2$로 패치화한 DiT는 어텐션의 입력을 줄여 비교한 길이 범위에서 낮은 연산량을 유지한다. 패치 없이 $M=2$의 모래시계를 쓴 두 모델을 비교하면, 시퀀스가 길어질수록 전체 길이에서 어텐션을 쓰는 DiT의 연산량이 DiffuSSM보다 가파르게 증가한다.

## ImageNet에서 DiT와 비교한 품질과 누적 학습량

ImageNet-1k의 1,000개 클래스와 128만 장의 이미지로 $256\times256$ 및 $512\times512$ 클래스 조건부 모델을 학습했다. 논문은 사전 학습된 VAE 인코더를 고정하고, DiT의 학습 설정과 ADM의 선형 분산 스케줄을 따랐다. 학습에는 A100 80GB GPU 8대, 전역 배치 크기 256, 혼합 정밀도(mixed precision), 가중치의 지수이동평균(exponential moving average, EMA)을 사용했다.

논문의 평가 설정에서는 DDPM 샘플링 250스텝으로 FID-50K를 보고한다. 아래 표는 원문의 표 1에서 주요 비교 행을 발췌했으며, 선행 모델의 수치는 각 연구의 보고값이다. 저자들은 유사한 잡음 제거 과정에서 모델을 비교하는 데 초점을 두어, $256\times256$에서 마스크 토큰 예측을 DDPM 학습 목표에 결합한 연구를 표 1에서 제외했다. 누적 학습 이미지 수는 학습 스텝 수와 배치 크기의 곱이며, 누적 Gflops는 여기에 이미지당 Gflops를 곱한 값이다. 발췌한 모델명에서 `-G`는 분류기 없는 가이던스(classifier-free guidance, CFG)를 적용한 결과를 가리킨다.

| 해상도 · CFG | 모델 | 누적 이미지(백만 장) | 누적 Gflops | FID ↓ | sFID ↓ | IS ↑ |
|---|---|---:|---:|---:|---:|---:|
| $256\times256$ · 미적용 | ADM-U | 507 | $3.76\times10^{11}$ | 7.49 | 5.13 | 127.49 |
| $256\times256$ · 미적용 | LDM-4 | 213 | $2.22\times10^{10}$ | 10.56 | — | 103.49 |
| $256\times256$ · 미적용 | DiT-XL/2 | 1,792 | $2.13\times10^{11}$ | 9.62 | 6.85 | 121.50 |
| $256\times256$ · 미적용 | DiffuSSM-XL | 660 | $1.85\times10^{11}$ | 9.07 | 5.52 | 118.32 |
| $256\times256$ · 적용 | U-ViT-H/2-G | 512 | $6.81\times10^{10}$ | 2.29 | — | 247.67 |
| $256\times256$ · 적용 | DiT-XL/2-G | 1,792 | $2.13\times10^{11}$ | 2.27 | 4.60 | 278.24 |
| $256\times256$ · 적용 | DiffuSSM-XL-G | 660 | $1.85\times10^{11}$ | 2.28 | 4.49 | 259.13 |
| $512\times512$ · 적용 | U-ViT/2-G | 512 | $6.81\times10^{10}$ | 4.05 | 8.44 | 261.13 |
| $512\times512$ · 적용 | DiT-XL/2-G | 768 | $4.03\times10^{11}$ | 3.04 | 5.02 | 240.82 |
| $512\times512$ · 적용 | DiffuSSM-XL-G | 302 | $3.22\times10^{11}$ | 3.41 | 5.84 | 255.06 |

$256\times256$에서 CFG를 적용하지 않았을 때 DiffuSSM은 DiT보다 적은 학습 이미지와 누적 연산량으로 더 낮은 FID와 sFID를 기록했다. ADM-U의 두 지표는 DiffuSSM보다 낮았고, LDM-4의 누적 연산량은 DiffuSSM보다 작았다. CFG를 적용하면 DiT의 FID가 0.01 낮고 DiffuSSM의 sFID가 더 낮다. [U-ViT](/posts/u-vit/)는 두 모델보다 적은 누적 연산량에서 비슷한 FID를 기록했다.

$512\times512$에서 CFG를 적용한 DiffuSSM은 DiT보다 적은 학습 이미지와 누적 연산량을 사용했다. DiT는 FID와 sFID에서 앞섰고, DiffuSSM은 인셉션 점수(Inception Score, IS)에서 앞섰다. DiffuSSM과 DiT의 정밀도(precision)는 각각 0.85와 0.84였으며, 재현율(recall)은 0.49와 0.54였다.

## LSUN에서 LDM에 근접한 무조건부 FID

LSUN에서는 Church 약 12만 6천 장과 Bedroom 약 300만 장으로 $256\times256$ 무조건부 모델을 각각 학습했다. 무조건부 생성에서는 클래스 레이블 임베딩을 제거했다. 저자들은 DiT의 무조건부 결과를 같은 학습 설정에서 비교할 수 없어 [LDM](/posts/ldm/)에 준하는 학습 예산을 사용했다. Bedroom에서 DiffuSSM의 학습 예산은 ADM의 약 25%였다고 보고했다. 아래는 원문의 표 2에서 발췌한 결과다.

| 모델 | Church FID ↓ | Church 정밀도 ↑ | Bedroom FID ↓ | Bedroom 정밀도 ↑ |
|---|---:|---:|---:|---:|
| ProjGAN | 1.59 | 0.61 | 1.52 | 0.61 |
| ADM | — | — | 1.90 | 0.66 |
| LDM | 4.02 | 0.64 | 2.95 | 0.66 |
| DiffuSSM | 3.94 | 0.64 | 3.02 | 0.62 |

DiffuSSM과 LDM의 FID는 두 범주 모두 가까웠다. Church에서는 DiffuSSM의 FID가 소폭 낮았고 정밀도는 같았다. Bedroom에서는 LDM이 두 지표에서 앞섰으며 ADM과 ProjGAN도 DiffuSSM보다 낮은 FID를 보였다.

## 패치와 양방향 처리가 바꾼 생성 결과와 학습 손실

저자들은 패치 크기 $P$와 모래시계 비율 $M$을 바꾼 DiffuSSM 변형 세 가지를 같은 배치 크기와 하이퍼파라미터로 40만 스텝 학습했다. 생성 비교에는 동일한 초기 노이즈와 노이즈 스케줄을 사용했다. 저자들은 패치를 없앤 변형이 같은 학습 단계에서 공간 구조를 더 안정적으로 재구성했고, 패치 없이 모래시계를 적용한 변형은 길이를 줄이지 않은 변형에 가까운 시각적 품질을 더 적은 연산으로 보였다고 보고한다.

![패치 크기와 모래시계 비율을 바꾼 DiffuSSM의 생성 샘플 비교](/assets/img/posts/diffusion-models-without-attention/figure5.jpg){: w="800" }
_그림 5. $P=1$은 패치화가 없는 설정이고, $M=1$은 모래시계 확대·축소가 없는 설정이다._

그림 6 왼쪽의 세로축은 초당 학습 스텝 수다. 두 해상도 모두 패치형 DiT-XL/2의 처리량은 범례의 DiffuSSM보다 높았고, 패치를 제거한 DiT-XL은 DiffuSSM보다 낮았다. 패치가 없는 두 모델의 처리량 비율은 $512\times512$에서 더 크게 벌어졌다. 별도 막대로 표시된 DiffuSSM-MP는 $512\times512$에서 DiT-XL/2보다 높은 처리량을 보였다. ImageNet 표의 누적 Gflops에는 모델별 학습 이미지 수의 차이까지 반영된다.

오른쪽 학습 곡선에서 양방향 DiffuSSM은 단방향 변형인 DiffuSSM-Uni보다 낮은 손실을 보였다. U-ViT 계열에 SSM을 적용한 UViSSM도 UViT/2보다 손실이 낮았고, DiffuSSM의 손실은 그보다 더 낮았다. UViSSM 비교에서는 백본과 패치화가 함께 달라져 각 변경의 효과를 따로 추정하기는 어렵다.

![왼쪽에는 해상도별 초당 학습 스텝 수, 오른쪽에는 SSM 구조 변형의 학습 손실을 비교한 그림](/assets/img/posts/diffusion-models-without-attention/figure6.png){: w="700" }
_그림 6. 왼쪽은 패치형과 비패치형 DiT, DiffuSSM 계열의 학습 처리량이다. 오른쪽은 단방향과 양방향 SSM 변형을 포함한 구조별 학습 손실이다._

## 텍스트 조건과 마스크 학습에 남은 검증

논문의 검증 범위는 ImageNet의 클래스 조건부 생성과 LSUN 두 범주의 무조건부 생성이다. 텍스트 조건부 생성에서의 성능은 추가 검증이 필요하다. 저자들은 마스크 이미지 학습(masked image training)을 성능 개선 가능성이 있는 별도 방법으로 언급한다. DiT를 주 비교 대상으로 삼은 DiffuSSM 실험에서는 U-ViT가 사용하는 블록 간 긴 스킵 연결의 적용을 보류했다. 저자들은 이 연결을 DiT와 DiffuSSM 양쪽에 적용하는 방안을 후속 과제로 남겼다. 오디오·비디오·3D는 장거리 확산이 필요한 응용 후보로 제시한다.
