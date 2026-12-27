---
title: "CDFormer: When Degradation Prediction Embraces Diffusion Model for Blind Image Super-Resolution"
seo_title: "CDFormer 논문 리뷰: 확산으로 열화를 추정하는 블라인드 초해상도"
date: 2026-11-26 03:36:50 +0900
permalink: /posts/cdformer-when-degradation-prediction-embraces-di/
categories:
  - AI
  - Paper Review
tags: [paper-review, blind-super-resolution, diffusion-model, image-restoration, transformer]
description: "CDFormer는 블라인드 이미지 초해상도에서 콘텐츠와 열화를 담은 벡터를 저해상도 영상으로부터 추정한다. 네 단계의 조건부 역확산으로 얻은 벡터가 복원망의 특징을 어떻게 조절하고, 블러와 잡음 조건에 따라 성능 차이가 어떻게 달라지는지 살펴본다."
related: [ddpm]
paper:
  authors: "Qingguo Liu, Chenyi Zhuang, Pan Gao, Jie Qin"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Nanjing University of Aeronautics and Astronautics"]
  code: "https://github.com/I2-Multimedia-Lab/CDFormer"
---

## 블라인드 초해상도에서 커널과 콘텐츠가 주는 정보

CDFormer는 블라인드 이미지 초해상도(blind image super-resolution)에서 영상의 열화와 콘텐츠를 하나의 벡터로 표현한다. 고해상도·저해상도 영상 쌍에서 얻은 콘텐츠·열화 사전 표현(Content Degradation Prior, CDP)을 학습 표적으로 삼고, 추론에서는 저해상도 영상만을 조건으로 CDP를 추정한다.

식 (1)은 고해상도 영상 $I_{HR}$을 블러 커널 $k_h$로 흐리게 한 뒤 배율 $s$로 다운샘플링하고, 가우시안 잡음 $n$을 더해 저해상도 영상 $I_{LR}$을 만드는 단순화된 열화 모델이다.

$$
I_{LR}=(I_{HR}\ast k_h)\downarrow_s+n.
$$

비블라인드 초해상도는 커널과 다운샘플링 조건이 알려져 있다고 가정한다. 실제 영상이 저해상도로 바뀌는 과정은 식 (1)보다 복잡할 수 있고, 블라인드 설정에서는 입력을 만든 열화 조건도 주어지지 않는다. DCLS와 같은 커널 예측(kernel prediction) 방법은 추정한 블러 커널로 복원을 유도하므로 커널 오차가 복원에 영향을 준다. 블러 커널만 추정하면 잡음처럼 커널 밖에서 생기는 열화도 다루기 어렵다. DASR과 KDSR 같은 열화 예측(degradation prediction) 방법은 열화를 학습된 특징으로 표현한다. CDFormer는 여기에 영상 콘텐츠를 포함한다. 같은 열화가 적용되더라도 경계와 텍스처를 복원하는 데 필요한 정보는 영상마다 다르기 때문이다.

SR3와 SRDiff는 반복적인 잡음 제거로 영상을 복원하고, StableSR은 잠재 확산 모델(latent diffusion model)을 활용한다. 논문의 그림 1에 제시된 ×4, 커널 폭 1.2 사례에서 StableSR은 타원형 패턴을 사각형으로 복원했고 거울 속 인물을 놓쳤다. 저자들은 사전 학습된 확산 모델의 생성 다양성을 이 사례의 가능한 원인으로 제시한다.

저자들은 확산 모델이 영상 복원을 맡는 선행 방식의 추론에 약 50~1,000단계가 쓰이며, 반복을 줄이면 복원 품질이 떨어질 수 있다고 설명한다. CDFormer는 DiffIR처럼 복원에 쓸 사전 표현을 확산으로 추정한다. 반복 갱신의 대상은 콘텐츠와 열화를 담은 CDP 벡터이며, 영상 복원은 이 벡터를 받은 초해상도 네트워크가 맡는다.

## HR–LR 쌍에서 CDP 학습 표적 만들기

첫 학습 단계에서 기준 인코더 $E_{GT}$의 열화 분기에는 $I_{HR}$에 픽셀 언셔플(Pixel-Unshuffle)을 적용한 결과와 $I_{LR}$을 이어 붙여 넣고, 콘텐츠 분기에는 $I_{HR}$을 넣는다. 식 (2)의 $\downarrow_s$는 배율 $s$의 픽셀 언셔플을 뜻한다. 식 (1)에서는 같은 표기가 열화 과정의 다운샘플링을 뜻한다.

$$
Z_0=E_{GT}\bigl(\operatorname{Concat}((I_{HR})\downarrow_s,I_{LR}),I_{HR}\bigr).
$$

$Z_0\in\mathbb R^{C_z}$는 길이 $C_z$의 CDP 벡터다. 초해상도 네트워크 $\mathrm{CDFormer}_{SR}$은 $I_{LR}$을 처리하면서 이 벡터를 중간 특징에 주입한다. 식 (10)의 재구성 손실로 인코더와 복원망을 함께 학습한다. 복원 영상 $I_{SR}$과 고해상도 영상 $I_{HR}$의 픽셀 오차를 줄이는 과정에서 $E_{GT}$는 복원에 필요한 정보를 벡터에 담도록 학습된다.

$$
\mathcal L_{rec}=\lVert I_{HR}-I_{SR}\rVert_1.
$$

![HR–LR 쌍으로 CDP를 학습하고 저해상도 조건으로 CDP를 재현하는 구조](/assets/img/posts/cdformer-when-degradation-prediction-embraces-di/figure2.jpg){: w="800" }
_그림 2. 파란 경로는 기준 인코더의 CDP를 복원망에 전달하는 첫 학습 단계다. 빨간 경로는 기준 인코더를 고정하고, LR 인코더의 조건 벡터로 역확산을 유도하는 두 번째 학습 단계다._

## CDRB의 CDP 주입과 공간·채널 특징 정제

저자들은 Transformer의 저주파 모델링에 필요한 귀납 편향이 부족하다는 문제의식에서 출발했다. 콘텐츠 인식 열화 기반 정제 블록(Content-aware Degradation-driven Refinement Block, CDRB)은 공간·채널 어텐션과 깊이별 합성곱을 결합하고, 블록 내부 네 지점에 CDP를 주입해 저주파와 고주파 정보를 함께 정제하도록 설계됐다.

콘텐츠·열화 주입 모듈(Content Degradation Injection Module, CDIM)은 식 (3)처럼 입력 특징 $F\in\mathbb R^{H\times W\times C}$에 채널별 아핀 변환을 적용한다. $H,W$는 공간 축의 크기이고 $C$는 채널 수다.

$$
F'=\operatorname{Linear}(Z_0)\odot\operatorname{Norm}(F)
   +\operatorname{Linear}(Z_0).
$$

$\operatorname{Norm}$은 층 정규화이고 $\odot$는 원소별 곱이다. 논문의 그림 3에서 CDIM의 선형층 출력은 곱셈 경로와 덧셈 경로로 갈라진다. 이 투영값은 모든 공간 위치에서 정규화된 특징의 채널별 크기를 조절하고 채널별 오프셋을 준다. 식 (4)의 $i$는 잔차 그룹 안의 $N_2$개 CDRB를, $j$는 해당 블록의 네 CDIM을 가리킨다.

$$
\hat F_i^j=\operatorname{CDIM}_{i,j}(F_i^j,Z_0),
\qquad i=1,\ldots,N_2,\quad j=1,2,3,4.
$$

두 번째 학습 단계와 추론에서는 $Z_0$ 자리에 확산 모델이 추정한 $\hat Z_0$를 넣는다.

첫 번째 주입 뒤에는 공간 윈도 자기 어텐션(Spatial Window Self-Attention, SW-SA)과 깊이별 합성곱(depth-wise convolution, DConv)이 병렬로 동작한다. 식 (5)는 $\hat F_i^1$을 편향 없는 $C\times C$ 행렬 $W_Q,W_K,W_V$로 투영해 쿼리, 키, 값 $Q,K,V$를 만든다. 이를 각각 $N_w$개 위치가 들어 있는 비중첩 윈도 $HW/N_w$개로 나눈 결과가 $Q_s,K_s,V_s$다. 식 (6)에서 $Q_sK_s^\top$은 같은 윈도 안의 위치 쌍마다 점수를 구한다. 논문은 스케일 항의 $d_k$를 어텐션 점수의 분산으로 설명한다. 소프트맥스로 얻은 가중치가 값 $V_s$를 섞어 공간 어텐션 출력 $F_i^S$를 만든다.

$$
F_i^S=\operatorname{Softmax}\bigl(Q_sK_s^\top/\sqrt{d_k}\bigr)V_s.
$$

분기 간 교환(interflow)에서는 어텐션과 합성곱이 상대 분기에서 만든 가중치를 받는다. 공간 가중치 모듈(spatial distiller) $\tilde S$는 $H\times W\times1$을 출력해 위치별로 모든 채널에 같은 가중치를 적용한다. 채널 가중치 모듈(channel distiller) $\tilde C$는 $1\times1\times C$를 출력해 각 채널의 가중치를 모든 위치에 적용한다. 식 (7)에서는 공간 어텐션 출력 $F_i^S$에 공간 가중치를, 합성곱 출력 $F_i^W$에 채널 가중치를 곱하고 입력 특징 $F_i^1$을 잔차로 더한다. 이어 두 번째 CDIM을 거친 $\hat F_i^2$를 GELU 활성화를 사용하는 순방향 신경망(feed-forward network, FFN)에 넣는다.

$$
\begin{aligned}
F_i^2 &= F_i^S\odot\tilde S(F_i^W)
       + F_i^W\odot\tilde C(F_i^S) + F_i^1,\\
F_i^3 &= \operatorname{FFN}(\hat F_i^2)+F_i^2.
\end{aligned}
$$

세 번째 주입 뒤의 채널 자기 어텐션(Channel-wise Self-Attention, CW-SA)은 채널 간 관계를 계산한다. 식 (8)은 $\hat F_i^3$에서 투영한 쿼리, 키, 값 $Q_c,K_c,V_c$와 학습 가능한 온도 $\alpha$를 사용한다.

$$
F_i^C=\operatorname{Softmax}\bigl(Q_c^\top K_c/\alpha\bigr)V_c.
$$

같은 입력을 DConv에 넣어 얻은 $\dot F_i^W$와 합칠 때는 식 (9)처럼 채널 어텐션 출력에 채널 가중치를, 합성곱 출력에 공간 가중치를 곱한다. 네 번째 CDIM을 거친 $\hat F_i^4$가 두 번째 FFN에 들어가고, 잔차 경로에는 주입 전 특징 $F_i^4$를 사용한다.

$$
\begin{aligned}
F_i^4 &= F_i^C\odot\tilde C(\dot F_i^W)
       + \dot F_i^W\odot\tilde S(F_i^C) + F_i^3,\\
F_{i+1} &= \operatorname{FFN}(\hat F_i^4)+F_i^4.
\end{aligned}
$$

논문의 그림 3은 SW-SA 출력에 채널 가중치, CW-SA 출력에 공간 가중치를 연결한다. 그림의 연결과 식 (7), (9)의 가중치 배치가 서로 다르다.

기본 CDFormer는 잔차 그룹 6개에 CDRB를 3개씩 배치한다. 각 CDRB는 $8\times32$ 윈도와 180개 채널을 쓰며, CDP 길이 $C_z$는 256이다. 경량 모델 CDFormer-S는 윈도를 $4\times16$으로 줄이고 CDRB 채널을 96개로 줄인다.

## LR 조건으로 네 단계의 CDP 역확산 수행하기

두 번째 학습 단계에서는 첫 단계에서 학습한 $E_{GT}$를 고정하고 이 인코더가 만든 $Z_0$를 표적으로 사용한다. 순방향 확산의 식 (11)은 이 표적에 표준 가우시안 잡음 벡터 $\epsilon$을 더해 학습 시 역확산의 시작 상태 $Z_T$를 만든다. $T$는 전체 단계 수이고, $\bar\alpha_T=\prod_{i=1}^{T}\alpha_i$는 미리 정한 확산 스케줄의 누적곱이다. 두 계수는 각각 시작 상태에 남는 CDP 신호와 섞이는 잡음의 크기를 정한다.

$$
Z_T=\sqrt{\bar\alpha_T}Z_0+\sqrt{1-\bar\alpha_T}\,\epsilon.
$$

LR 인코더 $E_{LR}$은 기준 인코더의 열화 분기에 해당하는 구조를 사용해 $I_{LR}$에서 조건 벡터 $c=E_{LR}(I_{LR})\in\mathbb R^{C_z}$를 만든다. 식 (12)는 매 단계 현재 상태 $\hat Z_t$에 이어 붙인 $c$와 단계 $t$를 조건으로 잡음 $\epsilon_\theta(\hat Z_t,t,c)$를 예측하고, 그 값으로 다음 상태를 계산한다. 학습에서는 $\hat Z_T$를 식 (11)의 $Z_T$로 초기화하고, 추론에서는 표준 가우시안 잡음에서 시작한다.

$$
\begin{aligned}
\hat Z_{t-1}&=\frac{1}{\sqrt{\alpha_t}}\left(\hat Z_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(\hat Z_t,t,c)\right)+\sigma_t\epsilon,\\
t&=T,\ldots,1.
\end{aligned}
$$

$\bar\alpha_t$는 $t$까지의 누적곱이고, $\sigma_t=\sqrt{1-\alpha_t}$는 식 (12)에서 추가 잡음 $\epsilon$에 곱하는 계수다.

논문이 비교 대상으로 삼은 통상적인 확산 학습은 한 단계에서 주입한 잡음과 예측 잡음의 오차를 최소화한다. CDFormer는 학습 갱신마다 전체 $T$단계를 실행하고, 최종 벡터 $\hat Z_0$에 식 (13)의 손실을 적용한다. 복원망에도 같은 $\hat Z_0$를 주입해 재구성 손실을 구한다. 확산 모듈과 복원망을 함께 학습할 때는 기준 CDP와의 거리와 복원 영상의 픽셀 오차를 가중합한다.

$$
\mathcal L_{diff}=\lVert Z_0-\hat Z_0\rVert_1,
\qquad
\mathcal L_{loss}=\mathcal L_{rec}+\alpha_{diff}\mathcal L_{diff}.
$$

실험에서 $\alpha_{diff}=0.01$, $T=4$이며, 확산 모듈의 파라미터는 약 300만 개다. 각 학습 단계는 배치 크기 4로 300에포크를 진행한다. 옵티마이저는 Adam($\beta_1=0.9$, $\beta_2=0.99$)이고 초기 학습률 $10^{-4}$를 125에포크마다 절반으로 줄인다.

## 192×192 비교에서의 복원 품질과 실행 시간

저자들은 DIV2K와 Flickr2K로 학습하고 Set5, Set14, B100, Urban100에서 평가했다. 표 1은 192×192 해상도, ×4 배율, 커널 폭 0에서 비교한 결과다. SR3는 블라인드 설정으로 재학습했다. 데이터셋별 지표는 최대 신호 대 잡음비(PSNR, dB) ↑, 구조적 유사도(SSIM) ↑, FID ↓, LPIPS ↓ 순이다. ‘—’는 미보고 값이다.

| 모델 | 파라미터 (백만) | FLOPs (조) | 시간 (초) | Set14 | Urban100 |
|---|---:|---:|---:|---|---|
| SR3 | 187.65 | 6601 | 532 | 25.41 / 0.7462 / 83.63 / 0.246 | — |
| StableSR | 1409.11 | — | 71 | 19.66 / 0.5406 / 97.84 / 0.282 | 20.56 / 0.6753 / 54.21 / 0.195 |
| DCLS | 13.63 | 0.279 | 0.55 | 28.61 / 0.7816 / 78.21 / 0.293 | 26.50 / 0.7973 / 43.25 / 0.220 |
| CDFormer-S | 11.09 | 0.355 | 0.14 | 28.80 / 0.7876 / 78.69 / 0.287 | 26.56 / 0.8023 / 26.40 / 0.214 |
| CDFormer | 24.46 | 0.725 | 0.39 | 29.00 / 0.7918 / 75.43 / 0.280 | 27.21 / 0.8189 / 23.94 / 0.197 |

기본 CDFormer는 두 데이터셋에서 보고된 PSNR·SSIM·FID가 가장 좋았다. 가장 낮은 LPIPS를 기록한 모델은 Set14에서 SR3, Urban100에서 StableSR이었다. 저자들은 NVIDIA RTX 4090의 메모리로 실행하기 어려운 조건이 있어 일부 비교 결과를 비웠다고 설명한다.

CDFormer-S는 기본 모델보다 두 데이터셋의 PSNR이 낮고 보고된 실행 시간이 짧다. DCLS와 비교하면 CDFormer-S는 파라미터 수가 적고 실행 시간이 짧으며 FLOPs는 더 많다.

## 가우시안 블러와 잡음에서 달라지는 PSNR 격차

표 2는 잡음이 없는 등방성 가우시안 커널에서 배율과 커널 폭을 바꾼 비교다. CDFormer는 표에 제시된 ×3·×4 조건에서 가장 높은 PSNR을 기록했다. ×2에서는 폭 0일 때 네 데이터셋 모두 비블라인드 비교 모델 RCAN의 PSNR이 가장 높았고, 양의 커널 폭에서는 CDFormer가 앞섰다. 아래는 Urban100의 대표 조건을 발췌한 결과다.

| 배율 | 커널 폭 | RCAN (dB) | DCLS (dB) | CDFormer (dB) |
|---|---:|---:|---:|---:|
| ×2 | 0 | 33.34 | 32.36 | 33.11 |
| ×2 | 1.8 | 23.44 | 30.23 | 30.47 |
| ×3 | 2.4 | 22.30 | 27.47 | 27.86 |
| ×4 | 0 | 26.61 | 26.50 | 27.21 |
| ×4 | 1.2 | 24.71 | 26.50 | 27.06 |
| ×4 | 3.6 | 20.99 | 25.34 | 25.72 |

Urban100 ×4에서 DCLS 대비 가장 큰 차이는 커널 폭 0의 0.71 dB였다. 커널 폭 3.6에서도 CDFormer가 앞섰고, 두 모델 모두 폭 1.2일 때보다 PSNR이 낮았다.

![Urban100의 ×4, 커널 폭 1.2 조건에서 초해상도 복원 결과 비교](/assets/img/posts/cdformer-when-degradation-prediction-embraces-di/figure4.jpg){: w="800" }
_그림 4. Urban100의 영상 네 장에서 표시한 영역을 확대해 기준 영상과 각 모델의 복원 텍스처를 비교한다._

표 3은 Set14 ×4에서 비등방성 가우시안 열화 설정의 블러 커널 9개와 잡음 수준 0, 5, 10을 조합한 실험이다. 저자들은 RCAN과 DCLS 입력에 DnCNN 잡음 제거를 적용했다. 같은 커널 열에서 CDFormer의 PSNR에서 KDSR의 PSNR을 뺀 결과는 다음과 같다.

| 잡음 수준 | CDFormer − KDSR의 PSNR 차이 (dB, 커널 9개 범위) |
|---:|---:|
| 0 | +0.22~+0.45 |
| 5 | +0.12~+0.26 |
| 10 | +0.10~+0.19 |

CDFormer는 이 조건들에서 모두 KDSR보다 높은 PSNR을 기록했다. 잡음이 커질수록 관찰된 개선 폭의 상한은 낮아졌다. 저자들은 심하게 손상된 LR 입력에서 복원에 쓸 정보가 줄어드는 점을 이 결과의 설명으로 제시한다. 이 수치 비교의 적용 범위는 표에 사용한 가우시안 블러와 잡음 조건이다.

## CDP 구성과 추정 경로에 따른 복원 성능

표 4는 Set5 ×4의 경량 설정에서 CDP의 두 구성 요소를 제거한 비교다. 두 커널 폭에서 콘텐츠만 사용한 모델이 열화만 사용한 모델보다 PSNR과 SSIM이 높았고, 둘을 함께 사용한 모델이 두 지표에서 가장 높았다.

| 모델 | 사전 표현 | 폭 1.2 PSNR (dB) | 폭 1.2 SSIM | 폭 2.4 PSNR (dB) | 폭 2.4 SSIM |
|---|---|---:|---:|---:|---:|
| model1 | 없음 | 32.074 | 0.8922 | 32.006 | 0.8894 |
| model2 | 열화 | 32.372 | 0.8958 | 32.167 | 0.8902 |
| model3 | 콘텐츠 | 32.451 | 0.8959 | 32.287 | 0.8909 |
| model4 | 열화와 콘텐츠 | 32.564 | 0.8981 | 32.393 | 0.8926 |

저자들은 이미지 100장과 열화 커널 네 종류로 구성한 t-SNE 시각화에서 CDFormer의 특징이 DASR보다 커널에 따라 더 뚜렷하게 군집했다고 보고했다. CDRB가 여러 주파수 성분을 함께 정제한다는 설계 목표에 대해, 그림 8은 CDP 주입 여부에 따른 특징 맵의 스펙트럼을 비교한다. 저자들은 이 예에서 CDP를 주입한 쪽의 저주파 성분이 더 강하게 나타났다고 해석했다.

![CDP 사용 여부에 따른 특징 맵과 푸리에 플롯](/assets/img/posts/cdformer-when-degradation-prediction-embraces-di/figure8.png){: w="700" }
_그림 8. 왼쪽은 CDP를 주입하지 않은 특징 맵과 푸리에 플롯이고, 오른쪽은 CDP를 주입한 결과다._

표 5는 Urban100에서 첫 학습 단계의 HR–LR 기반 CDP를 사용한 모델과 두 번째 학습 단계에서 LR 조건으로 CDP를 추정하는 모델을 비교한다.

| 모델 | 폭 0 PSNR (dB) | 폭 0 SSIM | 폭 1.2 PSNR (dB) | 폭 1.2 SSIM |
|---|---:|---:|---:|---:|
| CDFormer (Stage 1) | 26.945 | 0.8121 | 26.923 | 0.8096 |
| CDFormer (Stage 2) | 27.210 | 0.8189 | 27.058 | 0.8116 |

두 커널 폭에서 Stage 2 모델의 복원 지표가 더 높았다. Stage 2에서는 CDP를 얻는 경로를 바꾸면서 복원망도 함께 학습하므로, 이 차이에는 LR 조건의 CDP 추정과 복원망 갱신이 함께 반영된다.
