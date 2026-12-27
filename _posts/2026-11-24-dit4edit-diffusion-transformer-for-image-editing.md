---
title: "DiT4Edit: Diffusion Transformer for Image Editing"
seo_title: "DiT4Edit 논문 리뷰: 확산 트랜스포머로 이미지 편집하기"
date: 2026-11-24 04:10:18 +0900
permalink: /posts/dit4edit-diffusion-transformer-for-image-editing/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-transformer, image-editing, dpm-solver, attention-control, token-merging]
description: "DiT4Edit은 사전 학습된 PixArt-α에서 DPM-Solver++ 역변환과 통합 어텐션 제어로 이미지를 편집하고, 패치 병합으로 어텐션 계산량을 줄인다."
related: [pixart-alpha, dit, ddim, dpm-solver]
paper:
  authors: "Kunyu Feng, Yue Ma, Bingyuan Wang, Chenyang Qi, Haozhe Chen, Qifeng Chen, Zeyu Wang"
  venue: "AAAI 2025"
  institutions: ["Peking University", "The Hong Kong University of Science and Technology", "The Hong Kong University of Science and Technology (Guangzhou)"]
  code: "https://github.com/fkyyyy/DiT4Edit"
---

## PixArt-α의 원본 복원과 목표 편집

낙타를 말로 바꾸는 이미지 편집에서는 대상의 형태를 다시 만들면서 사막의 구도와 배경을 유지해야 한다. DiT4Edit은 사전 학습된 확산 트랜스포머(diffusion transformer, DiT) [PixArt-α](/posts/pixart-alpha/)를 미세조정 없이 사용한다. 원본을 잠재 공간에서 역변환(inversion)하고, 복원 과정의 어텐션(attention) 특징을 편집에 활용하며, 패치 병합으로 고해상도 편집의 계산 부담을 줄인다.

초기 확산 모델 편집법은 입력 이미지에 맞춰 모델을 미세조정하는 데 시간과 연산을 썼다. 이후 방법들은 [DDIM](/posts/ddim/) 역변환으로 입력을 다시 생성할 수 있는 잠재 상태를 구하고, 잡음을 제거하는 동안 어텐션을 제어했다. 이 접근에서는 역변환의 재구성 오차가 편집 결과에도 영향을 줄 수 있다. 저자들은 DDIM 기반 편집에서 50스텝을 사용하는 사례를 들어, 더 적은 스텝으로도 원본을 잘 복원할 수 있는 잠재 상태를 구하는 문제를 제기한다.

DiT4Edit은 실사 입력을 DPM-Solver++로 역변환한 뒤 원본 복원 분기에는 소스 프롬프트를, 목표 편집 분기에는 목표 프롬프트를 입력한다. 편집 분기는 복원 분기의 어텐션 특징을 통해 원본의 배치와 세부 정보를 참조한다. PixArt-α의 전역 어텐션은 멀리 떨어진 이미지 패치 사이의 관계도 직접 계산할 수 있다.

![소스 프롬프트를 사용하는 원본 복원 분기와 목표 프롬프트를 사용하는 편집 분기](/assets/img/posts/dit4edit-diffusion-transformer-for-image-editing/figure2.jpg){: w="800" }
_그림 2. 원본 복원 분기의 특징이 통합 어텐션 제어를 통해 목표 편집 분기에 전달된다._

## DPM-Solver++의 2차 스텝을 역변환에 쓰는 법

식 (2)에서 $x_0$는 깨끗한 상태, $x_t$는 시간 $t$에서 잡음이 섞인 상태다. $\alpha_t$와 $\sigma_t$는 각각 신호와 잡음의 스케일이고, $I$는 항등행렬이다.

$$
q(x_t\mid x_0)=\mathcal{N}(x_t\mid\alpha_t x_0,\sigma_t^2 I).
$$

신호 대 잡음비 $\alpha_t^2/\sigma_t^2$는 확산 시간이 커질수록 감소한다. 두 스케일이 양수인 구간에서 $\lambda_t=\log(\alpha_t/\sigma_t)$를 시간 좌표로 쓴다. $t_i$는 솔버 갱신 순서에서 $i$번째 시간점이다. 아래 적분을 계산할 때 두 시간점의 좌표 차이를 $h_i=\lambda_{t_i}-\lambda_{t_{i-1}}$로 놓는다.

식 (5)는 구간 안에서 변하는 디노이저의 예측 $x_\theta$를 시작점 $\lambda_{t_{i-1}}$에서 테일러 전개(Taylor expansion)한다. $k$는 근사 차수이고, $x_\theta^{(n)}$은 $\lambda$로 매개화한 상태 경로를 따라 취한 모델 출력의 $n$차 도함수다.

$$
\begin{aligned}
x_{t_i}
={}&\frac{\sigma_{t_i}}{\sigma_{t_{i-1}}}x_{t_{i-1}}\\
&+\sigma_{t_i}\sum_{n=0}^{k-1}
x_\theta^{(n)}(x_{\lambda_{t_{i-1}}},\lambda_{t_{i-1}})
\int_{\lambda_{t_{i-1}}}^{\lambda_{t_i}}
e^\lambda\frac{(\lambda-\lambda_{t_{i-1}})^n}{n!}\,\mathrm d\lambda\\
&+\mathcal{O}(h_i^{k+1}).
\end{aligned}
$$

첫 항은 이전 상태를 두 시간점의 잡음 스케일 비율로 조정한다. 합 안에서는 시작점의 모델 출력과 도함수에 해석적으로 계산한 적분 계수를 곱한다. 수치 갱신에는 $n=0$부터 $k-1$까지의 항을 쓰고 나머지 항을 버린다.

$k=1$이면 모델 출력의 시작점 값만 남는다. 식 (5)에서 $n=0$인 적분을 계산하고 $\sigma_t e^{\lambda_t}=\alpha_t$를 대입하면 다음 계수를 얻는다.

$$
\begin{aligned}
\sigma_{t_i}\int_{\lambda_{t_{i-1}}}^{\lambda_{t_i}}
e^\lambda\,\mathrm d\lambda
&=\sigma_{t_i}
\left(e^{\lambda_{t_i}}-e^{\lambda_{t_{i-1}}}\right)\\
&=\alpha_{t_i}(1-e^{-h_i}).
\end{aligned}
$$

이 계수는 식 (6)의 $-\alpha_{t_i}(e^{-h_i}-1)$과 같다. 논문은 이 1차 갱신을 DDIM 샘플러와 같은 형태로 제시한다. DPM-Solver++(2M)은 이전 두 시간점의 예측을 쓰는 2차 다중 스텝(multistep) 솔버다. 역변환에서는 복원 방향의 도착점 $t_i$에서 이전 상태를 찾아야 하므로, 2차 보정에 필요한 두 시간점의 상태도 추정해야 한다.

논문이 인용한 Hong 등의 후진 오일러(backward Euler) 기반 역변환은 DDIM 역변환으로 구한 보조 상태 $\hat y_{t_{i-1}}$과 $\hat y_{t_{i-2}}$에서 모델 출력의 차이를 계산해 고차 항을 근사한다. 식 (9)의 $z_\theta$는 잠재 공간 디노이저이고, $\hat z_{t_{i-1}}$은 구하려는 상태의 현재 추정값이다. $r_i$는 연속한 두 구간의 $\lambda$ 간격 비율이다.

$$
\begin{aligned}
r_i&=\frac{\lambda_{t_{i-1}}-\lambda_{t_{i-2}}}
           {\lambda_{t_i}-\lambda_{t_{i-1}}},\\
d'_i&=z_\theta(\hat z_{t_{i-1}},t_{i-1})
+\frac{z_\theta(\hat y_{t_{i-1}},t_{i-1})-
       z_\theta(\hat y_{t_{i-2}},t_{i-2})}{2r_i}.
\end{aligned}
$$

현재 추정값에서 얻은 예측에 보조 상태의 차분을 더한 $d'_i$로 복원 방향의 스텝을 계산하면 $z'_{t_i}=\frac{\sigma_{t_i}}{\sigma_{t_{i-1}}}\hat z_{t_{i-1}}-\alpha_{t_i}(e^{-h_i}-1)d'_i$를 얻는다. 식 (10)은 이 값과 이미 주어진 $\hat z_{t_i}$ 사이의 잔차로 이전 상태의 추정값을 보정한다. $\rho$는 보정의 크기를 조절한다.

$$
\hat z_{t_{i-1}}\leftarrow
\hat z_{t_{i-1}}-\rho\bigl(z'_{t_i}-\hat z_{t_i}\bigr).
$$

복원한 상태가 주어진 상태와 일치하면 잔차가 0이 되어 추정값이 유지된다. DiT4Edit 저자들은 DPM-Solver++ 역변환을 적용하면서 $\hat y$를 구하는 DDIM 보조 계산을 생략한 설정에서도 양호한 역변환 잠재 상태를 얻었다고 보고한다.

## 소스 키·값을 유지하면서 쿼리를 바꾸는 자기 어텐션

교차 어텐션(cross-attention)은 이미지 특징과 프롬프트 토큰 사이의 관계를 다룬다. DiT4Edit은 Prompt-to-Prompt의 교체와 정제 전략을 적용해 목표 프롬프트의 정보를 반영한다. 자기 어텐션(self-attention)은 이미지 패치 사이의 관계를 다룬다. 저자들은 PixArt-α의 쿼리 특징을 시각화했을 때 깊은 층에서 객체와 배치가 더 뚜렷하게 드러나는 사례를 관찰했다.

![PixArt-α의 얕은 층과 깊은 층에서 시각화한 자기 어텐션 쿼리 특징](/assets/img/posts/dit4edit-diffusion-transformer-for-image-editing/figure3.jpg){: w="800" }
_그림 3. 왼쪽에서 오른쪽으로 갈수록 깊은 층의 쿼리 특징이며, 오른쪽에서는 서 있는 말의 윤곽이 뚜렷하다._

논문이 설명한 MasaCtrl은 초기에 편집 분기의 쿼리·키·값을 사용하고, 후반에는 편집 분기의 쿼리로 복원 분기의 키와 값을 참조한다. DiT4Edit 저자들은 편집 쿼리를 계속 사용하는 방식이 일부 실패에 영향을 줄 수 있다고 보고, 상호 자기 어텐션의 쿼리 출처를 스텝에 따라 바꾼다. 식 (11)에서 $Q$, $K$, $V$는 각각 쿼리, 키, 값이다. 두 조건 모두 복원 분기($\mathrm{src}$)의 키와 값을 사용하며, 스텝 값 $t$가 임계값 $S$를 넘을 때 복원 분기의 쿼리를 사용한다. 경계인 $t=S$에서는 목표 편집 분기($\mathrm{tar}$)의 쿼리를 사용한다.

$$
\operatorname{MutualEdit}=
\begin{cases}
\operatorname{Attention}(Q_{\mathrm{src}},K_{\mathrm{src}},V_{\mathrm{src}})
& t>S,\\
\operatorname{Attention}(Q_{\mathrm{tar}},K_{\mathrm{src}},V_{\mathrm{src}})
& t\le S.
\end{cases}
$$

반복문의 순번으로 분기를 결정하는 구현에서는 순번을 식의 스텝 값 $t$에 대응시켜 경계 조건을 적용한다.

## 패치 병합으로 줄이는 전역 어텐션 연산

전역 자기 어텐션에서 패치가 $N$개면 쿼리와 키의 위치 쌍은 $N^2$개다. 패치를 $M$개로 병합한 상태에서 같은 계산을 하면 위치 쌍이 $M^2$개로 줄어든다. 전체 추론 시간에는 패치 유사도를 계산하고 병합과 위치 복원을 수행하는 비용도 포함된다.

DiT4Edit은 Token Merging에서 착안해 디노이저의 입력 특징 맵을 패치 수가 비슷한 두 그룹으로 나누고, 유사도를 계산해 가장 비슷한 패치를 병합한다. 줄어든 패치 집합에서 어텐션을 계산한 뒤, 병합 전후의 위치 대응을 사용해 출력을 다시 $N$개 위치에 배치한다. 다음 층에는 원래 패치 수에 맞춘 출력이 전달된다.

![위쪽의 쿼리 전환 식과 아래쪽의 패치 병합 및 위치 복원 도식](/assets/img/posts/dit4edit-diffusion-transformer-for-image-editing/figure4.png){: w="700" }
_그림 4. 상단은 쿼리 전환을 정의한 식 (11)이다. 하단 도식은 패치를 두 그룹으로 나누고, 유사한 패치끼리 병합해 어텐션을 계산한 뒤 원래 위치 수를 복원하는 순서를 보여 준다._

## 세 해상도에서 비교한 배경 보존과 편집 품질

저자들은 실사와 생성 이미지 모두를 편집했다. $512\times512$에는 PixArt-α XL 512×512를, 더 큰 이미지에는 PixArt-α XL 1024×1024 MS를 사용했다. 실험 설정은 DPM-Solver 30스텝, 분류기 없는 가이던스(classifier-free guidance) 4.5, 패치 병합 비율 0.3~0.7이었다. 모든 실험은 NVIDIA Tesla A100 GPU에서 수행했다.

그림 5의 낙타 편집은 사막의 구도를 유지하면서 대상의 형태를 바꾸는 사례다. 고양이를 개로 바꾸는 예시에서 DiT4Edit과 InfEdit의 출력은 1024×1024이고 나머지 비교 출력은 512×512다. 호수 예시에서 DiT4Edit은 입력과 같은 2048×1024 크기로 배를 추가했다. 같은 예시에서 InfEdit의 출력은 1024×512, 나머지 비교 출력은 512×512로 표시되어 있다.

![낙타를 말로 바꾸고, 스케이트보드를 타는 고양이를 자전거를 타는 개로 바꾸고, 호수에 배를 추가하는 편집 비교](/assets/img/posts/dit4edit-diffusion-transformer-for-image-editing/figure5.jpg){: w="800" }
_그림 5. 첫 두 행은 왼쪽부터 입력, DiT4Edit, InfEdit, Instruct-P2P, MasaCtrl, SDEdit, Pix2Pix-Zero, PnPInversion(Direct), PnPInversion(DDIM) 순이다. 호수 예시에는 각 패널의 방법과 출력 크기가 표시되어 있다._

표 1에서 FID, PSNR, CLIP은 각각 생성 품질, 배경 보존, 텍스트 정합성의 평가 지표다. 해상도 조건은 **(a) 512×512, (b) 1024×1024, (c) 1024×2048**이며, 방법 간 추론 시간은 (a)에서 측정했다. 저자들은 여섯 비교 방법의 공식 공개 코드를 사용했다.

| 방법 | 구조 | FID ↓ (a) | FID ↓ (b) | FID ↓ (c) | PSNR ↑ (a) | PSNR ↑ (b) | PSNR ↑ (c) | CLIP ↑ (a) | CLIP ↑ (b) | CLIP ↑ (c) | 추론 시간 (a, 초) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SDEdit | UNet | 93.25 | 88.56 | 143.87 | 21.54 | 20.76 | 16.35 | 22.41 | 21.39 | 20.73 | 15.62 |
| IP2P | UNet | 88.63 | 98.73 | 103.52 | 20.36 | 19.73 | 17.13 | 20.64 | 19.36 | 21.53 | 12.43 |
| Pix2Pix-Zero | UNet | 92.31 | 101.32 | 158.29 | 20.6 | 16.27 | 23.58 | 22.12 | 17.85 | 20.39 | 31.45 |
| MasaCtrl | UNet | 110.75 | 176.15 | 236.49 | 17.35 | 20.51 | 16.92 | 23.51 | 21.96 | 15.23 | 19.76 |
| InfEdit | UNet | 86.28 | 87.42 | 98.75 | 21.54 | 22.36 | 21.74 | 24.46 | 23.74 | 22.16 | **5.08** |
| PnPInversion | UNet | 84.73 | 85.33 | 110.73 | 21.71 | 23.42 | 24.59 | 21.71 | 20.76 | 19.35 | 30.48 |
| DiT4Edit | DiT | **72.36** | **62.45** | **75.43** | **22.85** | **29.75** | **27.46** | **25.39** | **26.97** | **25.66** | 5.15 |

DiT4Edit은 세 해상도 모두에서 가장 낮은 FID와 가장 높은 PSNR·CLIP을 기록했다. 512×512에서는 역변환을 생략하는 InfEdit이 5.08초로 가장 빨랐고, DiT4Edit은 5.15초를 기록했다. 생성 백본과 편집 방식이 함께 바뀌는 비교이므로 이 수치는 각 편집 파이프라인 전체의 성능을 보여 준다.

## 동일 스텝에서의 역변환 비교와 패치 병합의 시간 효과

그림 6은 DPM-Solver와 DDIM을 각각 30스텝으로 실행한 정성 비교다. 곰을 일으키는 예시에서 DPM-Solver 결과는 곰의 자세가 바뀌었고 DDIM 결과는 곰이 앉아 있다. 사람을 앉히는 예시에서 DPM-Solver 결과는 산의 구도를 유지하면서 자세를 바꿨으며, DDIM 결과에서는 배경이 크게 달라졌다.

![30스텝으로 맞춘 DPM-Solver와 DDIM의 자세 편집 결과](/assets/img/posts/dit4edit-diffusion-transformer-for-image-editing/figure6.jpg){: w="700" }
_그림 6. 왼쪽부터 입력, DPM-Solver 30스텝 결과, DDIM 30스텝 결과다._

표 2는 DiT4Edit에서 패치 병합 유무만 비교한 실험의 추론 시간이다. 세 해상도 모두 병합을 적용했을 때 시간이 줄었으며, 두 설정의 시간 차이는 1024×2048에서 23.02초로 가장 컸다.

| 이미지 크기 | 패치 병합 적용 (초) | 패치 병합 미적용 (초) |
|---|---:|---:|
| 512×512 | 6.01 | 9.13 |
| 1024×1024 | 34.27 | 41.52 |
| 1024×2048 | 99.39 | 122.41 |

편집 품질은 그림 7에서 비교했다. 저자들은 백조의 색을 바꾸는 편집과 캐릭터를 교체하는 편집에서 병합 유무에 따른 결과가 비슷하다고 평가했다.

![검은 백조를 흰 백조로, 배트맨을 아이언맨으로 바꿀 때 패치 병합 유무를 비교한 결과](/assets/img/posts/dit4edit-diffusion-transformer-for-image-editing/figure7.jpg){: w="700" }
_그림 7. 왼쪽부터 입력, 패치 병합을 적용하지 않은 편집 결과, 패치 병합을 적용한 편집 결과다._

## T5의 토큰 분할과 원본 색상 불일치

저자들은 T5 토크나이저(tokenizer)의 단어 분할이 편집 실패로 이어지는 경우를 관찰했다. 프롬프트의 단어를 기준으로 교차 어텐션 교체 위치를 고르는 구현에서는 해당 단어가 토큰화된 뒤 어떤 위치에 대응하는지 확인해야 한다. 저자들은 원본과 편집 결과 사이에 색상이 일치하지 않는 사례도 보고했다.
