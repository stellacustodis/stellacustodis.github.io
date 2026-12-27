---
title: "Infinity∞: Scaling Bitwise AutoRegressive Modeling for High-Resolution Image Synthesis"
seo_title: "Infinity 논문 리뷰: 비트 단위 자기회귀로 고해상도 이미지 생성"
date: 2026-11-26 10:51:05 +0900
permalink: /posts/infinity-scaling-bitwise-autoregressive-modeling/
categories:
  - AI
  - Paper Review
tags: [paper-review, autoregressive-model, image-generation, vector-quantization, scaling]
description: "Infinity는 해상도별 잔차를 비트로 예측하고, 앞 스케일의 오류를 반영해 다음 스케일의 학습 표적을 재양자화한다. 분류기 비용, 어휘 크기에 따른 재구성·생성 성능, 1024×1024 생성 지연 시간을 살펴본다."
related: [visual-autoregressive-modeling, vqgan, hart-efficient-visual-generation-with-hybrid-aut]
paper:
  authors: "Jian Han, Jinlai Liu, Yi Jiang, Bin Yan, Yuqi Zhang, Zehuan Yuan, Bingyue Peng, Xiaobing Liu"
  venue: "CVPR 2025"
  presentation: "Oral"
  institutions: ["ByteDance"]
  code: "https://github.com/FoundationVision/Infinity"
---

## 누적 잔차를 다음 해상도의 입력으로 쓰는 VAR

벡터 양자화(vector quantization) 기반 자기회귀 모델은 이미지 패치를 이산 코드로 바꿔 토큰을 순서대로 예측한다. [시각 자기회귀 모델링(Visual AutoRegressive Modeling, VAR)](/posts/visual-autoregressive-modeling/)은 순차 예측 단위를 해상도 스케일로 바꾼다. 낮은 해상도에서 큰 구조를 만들고, 높은 해상도에서는 직전까지 만든 특징에 잔차를 더한다. 세부를 표현하기 위해 어휘를 늘리면 코드 조합마다 클래스를 배정하는 분류기의 출력도 커진다. ByteDance의 Infinity는 VAR의 생성 순서를 유지하면서 각 위치의 잔차를 비트 단위로 예측해 텍스트에서 고해상도 이미지를 생성한다.

이미지 인코더의 연속 특징 맵을 $f\in\mathbb R^{h\times w\times C}$라 하자. $h,w$는 특징 맵의 공간 크기이고 $C$는 채널 수다. 토크나이저는 $f$를 $K$개의 잔차 맵 $r_1,\ldots,r_K$로 근사한다. $k$번째 잔차 맵의 공간 크기는 $(h_k,w_k)$이고, 뒤쪽 스케일로 갈수록 커진다. 식 (1)은 $k$번째까지의 잔차를 원래 특징 맵의 공간 크기로 이중선형 업샘플링한 뒤 누적 특징 $f_k$로 더한다.

$$
f_k = \sum_{i=1}^{k} \operatorname{up}(r_i,(h,w)).
\tag{1}
$$

다음 스케일은 이미 얻은 누적 특징을 바탕으로 아직 채워지지 않은 부분을 예측한다. 텍스트 프롬프트를 $t$, Flan-T5의 텍스트 임베딩을 $\psi(t)$라 하면, 논문은 식 (2)처럼 가능도를 스케일별로 분해한다. 좌변의 $p(r_1,\ldots,r_K)$는 프롬프트를 고정한 상태의 결합분포를 뜻한다.

$$
p(r_1,\ldots,r_K)
= \prod_{k=1}^{K} p(r_k\mid r_1,\ldots,r_{k-1},\psi(t)).
\tag{2}
$$

첫 스케일에는 텍스트 임베딩을 투영한 시작 입력 $\langle\mathrm{SOS}\rangle$을 넣는다. 이후에는 직전 스케일까지의 누적 특징 $f_{k-1}$을 현재 스케일의 크기로 이중선형 다운샘플링한다. 입력 $\widetilde f_{k-1}$과 정답 $r_k$의 공간 격자가 $(h_k,w_k)$로 맞아, 같은 스케일의 위치를 병렬로 예측할 수 있다.

$$
\widetilde f_{k-1} = \operatorname{down}(f_{k-1},(h_k,w_k)).
\tag{3}
$$

텍스트 임베딩은 각 블록의 교차 어텐션(cross-attention)에도 들어간다. 학습에서는 스케일 블록 단위의 인과 마스크로 미래 스케일에 대한 접근을 막는다. 추론에서는 스케일 순서대로 생성하면서 이전 키와 값을 캐시해 재사용한다.

## 코드북 열거가 만드는 엔트로피 계산 비용

Infinity는 각 공간 위치의 연속 잔차 벡터 $z_k\in\mathbb R^d$를 부호 기반 코드 $q_k$로 바꾼다. $d$개 좌표가 각각 두 가지 부호를 가질 수 있으므로 표현 가능한 코드 조합의 수는 $V_d=2^d$다. 식 (4)는 논문이 비교한 두 양자화 방식이다.

$$
q_k =
\begin{cases}
\operatorname{sign}(z_k), & \text{lookup-free quantizer (LFQ)},\\[4pt]
\dfrac{1}{\sqrt d}\operatorname{sign}\!\left(\dfrac{z_k}{|z_k|}\right),
& \text{binary spherical quantizer (BSQ)}.
\end{cases}
\tag{4}
$$

조회 없는 양자화기(LFQ)는 좌표별 부호를 취한다. 이진 구면 양자화기(BSQ)는 입력 벡터를 노름 $|z_k|$로 나눈 뒤 부호를 취하고 출력에 $1/\sqrt d$를 곱한다. 정규화는 $|z_k|>0$일 때 정의된다. 모든 부호가 $\pm1$인 코드는 출력의 제곱합이 $d(1/d)=1$이므로 단위 노름을 갖는다.

토크나이저를 학습할 때는 코드 사용이 일부 조합에 몰리는 것을 줄이기 위해 엔트로피 항을 더한다. 여기서 $q(z)$는 입력 $z$에 대한 코드 확률분포이고, $H$는 엔트로피, $\mathbb E$는 입력에 대한 평균이다.

$$
L_{\mathrm{entropy}}
= \mathbb E[H(q(z))] - H(\mathbb E[q(z)]).
$$

이 항을 최소화하면 첫 항은 개별 입력의 코드 분포가 집중되는 방향으로 작용하고, 둘째 항은 여러 입력에 걸쳐 더 다양한 코드가 쓰이는 방향으로 작용한다. 논문에서 비교한 LFQ 방식은 이 분포를 구하기 위해 입력과 전체 코드북의 유사도를 계산한다. 이 계산의 시간·공간 비용은 $O(2^d)$다. 기본 설정으로 채택한 BSQ는 정규화된 입력과 출력이 단위 벡터라는 구조를 이용해 엔트로피 항을 근사한다. 논문은 이 근사 계산의 복잡도를 $O(d)$로 보고한다.

논문의 표 3에서 LFQ가 학습 중 메모리 부족을 일으킨 첫 측정 차원은 $d=20$이었다. BSQ의 학습 메모리는 실험한 차원 모두에서 32.4 GB로 기록됐다.

| 양자화기 | $d=16$ | $d=18$ | $d=20$ | $d=32$ | $d=64$ |
|---|---:|---:|---:|---:|---:|
| LFQ 학습 메모리 (GB) | 37.6 | 53.7 | OOM | OOM | OOM |
| BSQ 학습 메모리 (GB) | 32.4 | 32.4 | 32.4 | 32.4 | 32.4 |

## 비트별 분류가 보존하는 감독 신호

$k$번째 스케일의 행과 열을 각각 $0\le m<h_k$, $0\le n<w_k$로 두고, 코드 좌표를 $p=0,\ldots,d-1$로 둔다. 기존 인덱스 방식은 양자화된 잔차의 양수 좌표를 모아 식 (5)의 정수 레이블을 만든다.

$$
\mathbf y_k(m,n)=
\sum_{p=0}^{d-1}
\mathbf 1_{\{r_k(m,n,p)>0\}}\cdot 2^p.
\tag{5}
$$

식 (5)에서 지시함수는 좌표의 값이 양수일 때만 그 좌표의 가중치 $2^p$를 합에 넣는다. 0에 가까운 연속 특징이 조금 움직여 $p$번째 부호만 바뀌면 인덱스는 $\pm2^p$만큼 달라지고 정답은 다른 클래스로 이동한다. 클래스 단위 교차엔트로피(cross-entropy)의 정답 레이블에는 두 코드가 나머지 좌표를 공유한다는 정보가 없다.

무한 어휘 분류기(Infinite-Vocabulary Classifier, IVC)는 한 위치의 잔차 부호를 $d$개의 이진 분류기로 병렬 예측한다. 한 좌표의 부호가 바뀌어도 나머지 좌표의 레이블은 유지된다. 트랜스포머 은닉 차원을 $D$라 하면 기존 선형 분류기의 가중치 행렬은 $D\times 2^d$ 크기다. 그림 2의 IVC는 비트당 두 개의 로짓을 출력하므로 투영 가중치는 $D\times 2\times d$ 크기다. $d$가 하나 늘 때 표현 가능한 코드 조합은 두 배가 되고, 이진 분류기는 하나 추가된다.

![코드 인덱스 분류와 좌표별 이진 분류의 차이](/assets/img/posts/infinity-scaling-bitwise-autoregressive-modeling/figure2.png){: w="700" }
_그림 2. 위쪽 예시는 연속 특징의 한 좌표가 0을 지나면서 부호 하나가 바뀌는 경우다. 아래쪽은 코드 전체를 하나의 클래스로 분류하는 방식과 비트별로 손실을 계산하는 IVC를 비교한다._

논문의 표 5는 어휘를 $2^{16}$으로 고정한 비교다. 이 설정에서 IVC는 분류기 파라미터와 VRAM을 줄이면서 잔차 재구성 손실과 검증셋 FID도 낮췄다.

| 분류기 | 파라미터 수 | VRAM | 재구성 손실 ↓ | FID ↓ | ImageReward ↑ |
|---|---:|---:|---:|---:|---:|
| 인덱스 분류기 | 124M | 2 GB | 0.184 | 5.95 | 0.79 |
| IVC | 0.65M | 10 MB | 0.180 | 5.32 | 0.91 |

## 앞 스케일에서 틀린 비트가 바꾸는 다음 정답

교사 강제(teacher forcing)로 학습하면 앞 스케일의 정답 잔차가 다음 스케일의 입력에 들어간다. 추론에서는 모델이 예측한 잔차를 누적해 다음 입력을 만든다. 초기에 틀린 비트가 누적 특징에 들어가면, 다음 스케일은 학습 중에 보았던 것과 다른 상태에서 잔차를 예측해야 한다.

비트 단위 자기 교정(bitwise self-correction)은 학습 중 $r_k$의 비트를 0~30% 범위의 확률로 무작위 반전해 $r_k^{\mathrm{flip}}$을 만든다. 식 (6)은 반전된 잔차를 누적한 특징 $f_k^{\mathrm{flip}}$에서 다음 스케일의 입력 $\widetilde f_k$를 만든다. 정답 $r_{k+1}$은 원본 특징 $f$에 도달하기 위해 이 상태에서 더해야 할 차이로부터 구한다. 차이를 다음 스케일의 격자로 다운샘플링한 뒤 $\operatorname{quant}$로 양자화한다.

$$
\begin{aligned}
f_k^{\mathrm{flip}}
&= \sum_{i=1}^{k} \operatorname{up}(r_i^{\mathrm{flip}},(h,w)),\\
\widetilde f_k
&= \operatorname{down}(f_k^{\mathrm{flip}},(h_{k+1},w_{k+1})),\\
r_{k+1}
&= \operatorname{quant}\!\left(
   \operatorname{down}(f-f_k^{\mathrm{flip}},(h_{k+1},w_{k+1}))
   \right).
\end{aligned}
\tag{6}
$$

학습 쌍의 구성 순서를 의사코드로 쓰면 다음과 같다. 현재 스케일의 정답을 먼저 기록하고, 그 정답의 반전본은 다음 스케일의 입력과 정답을 계산할 때 사용한다.

```text
scale_input, target = SOS, first_scale_target
flipped_residuals = []

for k = 1, …, K:
    record_training_pair(scale_input, target)
    if k < K:
        flipped_residuals.append(random_bit_flip(target))
        next_scale_size = (h[k + 1], w[k + 1])
        scale_input, target = equation_6(f, flipped_residuals, next_scale_size)
```

![텍스트 조건을 받는 다음 스케일 예측과 반전된 잔차를 이용한 재양자화](/assets/img/posts/infinity-scaling-bitwise-autoregressive-modeling/figure3.png){: w="800" }
_그림 3. 왼쪽은 텍스트와 이전 스케일을 조건으로 하는 비트 예측이다. 오른쪽은 반전된 비트가 다음 스케일에서 양자화할 잔차를 어떻게 바꾸는지 보여준다._

논문의 표 6은 고품질 이미지 500만 장을 사용한 $512\times512$ 실험이다. FID는 검증 이미지 4만 장에서 측정했다. 반전만 적용했을 때 FID 변화는 작았고 HPSv2.1은 하락했다. 반전된 상태에 맞춰 정답을 재양자화한 설정은 세 지표 모두에서 가장 좋은 값을 기록했다.

| 학습 설정 | FID ↓ | ImageReward ↑ | HPSv2.1 ↑ |
|---|---:|---:|---:|
| 기준 모델 | 9.76 | 0.52 | 29.53 |
| 기준 모델 + 무작위 반전 | 9.69 | 0.52 | 29.20 |
| 기준 모델 + 비트 단위 자기 교정 | 3.47 | 0.76 | 30.71 |

## 종횡비마다 격자를 바꾸고 해상도를 높이는 학습

Infinity는 목표 종횡비마다 $(h_k,w_k)$의 스케줄을 미리 정한다. 후반 스케일의 격자는 목표 종횡비에 가깝게 만들고, 같은 $k$에서 서로 다른 종횡비의 면적 $h_kw_k$는 비슷하게 맞춘다. 이 면적이 해당 스케일의 예측 위치 수를 결정하므로 종횡비가 달라도 학습 시퀀스 길이를 비슷하게 유지할 수 있다. 각 격자에는 2차원 회전 위치 임베딩(RoPE2D)을 적용하고, 학습 가능한 스케일 임베딩으로 서로 다른 스케일의 특징을 구별한다.

학습 데이터는 LAION·COYO·OpenImages 같은 공개 데이터와 내부 수집 데이터에서 마련했다. OCR과 워터마크 탐지 모델로 텍스트가 과도하게 많거나 워터마크가 포함된 이미지를 걸러냈고, Aesthetic-V2로 미적 점수가 낮은 이미지도 필터링했다. Infinity-2B는 1억 장이 넘는 사전학습 데이터로 256 해상도에서 15만 회, 512 해상도에서 11만 회 학습했다. 두 단계 모두 배치 크기는 4,096, 학습률은 $6\times10^{-5}$였다. 마지막에는 고품질 이미지 6,000만 장을 사용해 1024 해상도에서 6만 회 미세조정했다. 이때 배치 크기는 2,048, 학습률은 $2\times10^{-5}$였다. 세 단계 모두 여러 종횡비의 이미지를 사용했다.

## 어휘 확장의 효과가 달라지는 트랜스포머 규모

논문의 표 4는 스트라이드 16 토크나이저의 재구성 FID(rFID)를 비교한다. 두 ImageNet 해상도에서 이산 토크나이저의 어휘가 커질수록 rFID가 낮아졌다. ImageNet-256의 이산 설정 중 $2^{24}$, $2^{32}$, $2^{64}$는 표에 실린 연속 SD VAE보다 낮은 rFID를 기록했다.

| 토크나이저 | ImageNet-256 rFID ↓ | ImageNet-512 rFID ↓ |
|---|---:|---:|
| 이산, $V_d=2^{16}$ | 1.22 | 0.31 |
| 이산, $V_d=2^{24}$ | 0.75 | 0.30 |
| 이산, $V_d=2^{32}$ | 0.61 | 0.23 |
| 이산, $V_d=2^{64}$ | 0.33 | 0.15 |
| 연속 SD VAE | 0.87 | — |

텍스트 조건부 생성에서는 고품질 이미지 500만 장과 $256\times256$ 해상도에서 학습 하이퍼파라미터를 맞추고 $2^{16}$과 $2^{32}$ 어휘를 비교했다. 125M과 361M 모델에서는 $2^{16}$ 어휘가 더 빠르게 수렴했고 지표에서도 대체로 앞섰다. 2.2B 모델에서는 $2^{32}$ 어휘가 앞서는 시점이 지표마다 달랐다. 그림 7의 마지막 측정점에서는 $2^{32}$ 어휘가 더 높은 ImageReward와 HPSv2.1, 더 낮은 FID를 기록했다.

![모델 규모와 어휘 크기에 따른 ImageReward, HPSv2.1, FID 학습 곡선](/assets/img/posts/infinity-scaling-bitwise-autoregressive-modeling/figure7.png){: w="800" }
_그림 7. 열은 125M·361M·2.2B 모델, 행은 ImageReward·HPSv2.1·FID를 나타낸다. 가로축은 학습 반복 횟수다._

별도의 모델 규모 실험은 256 해상도에서 사전학습 이미지 1,000만 장을 사용했다. 학습 반복과 연산량이 늘어날수록 검증 손실이 낮아졌으며, 저자들은 같은 실험 범위에서 큰 모델을 짧게 학습한 경우 작은 모델을 오래 학습했을 때보다 손실 개선 폭이 큰 경향을 보고했다. 그림 8의 125M~4.7B 모델에서 검증 손실과 GenEval·ImageReward·HPSv2.1 사이의 피어슨 상관계수는 각각 $-0.983$, $-0.981$, $-0.979$였다.

## 프롬프트 재작성 조건의 GenEval과 1024 해상도 지연 시간

논문의 표 1에서 Infinity-2B는 프롬프트 재작성(prompt rewriting)을 적용한 GenEval 종합 점수로 표에서 가장 높은 값을 기록했고, 위치 항목에서는 재작성을 적용한 Emu3와 공동 최고점이었다. DPG 관계 항목에서도 보고된 점수 중 가장 높았다. DPG 종합 점수는 표의 표시 정밀도에서 DALL-E 3와 같고 SD3 ($d=24$)와 SANA-1.0보다 낮았다. 아래 표는 이 비교에 해당하는 주요 행과 지표를 발췌한 것이다.

| 모델 | 파라미터 수 | GenEval 위치 ↑ | GenEval 종합 ↑ | DPG 관계 ↑ | DPG 종합 ↑ |
|---|---:|---:|---:|---:|---:|
| Infinity | 2B | 0.49† | 0.73† | 90.76 | 83.5 |
| Emu3 | 8.5B | 0.49† | 0.66† | — | 81.6 |
| Show-o | 1.3B | 0.31 | 0.68 | — | 67.5 |
| SDXL | 2.6B | 0.15 | 0.55 | 86.76 | 74.7 |
| DALL-E 3 | — | — | 0.67† | 90.58 | 83.5 |
| SD3 ($d=24$) | 2B | 0.34 | 0.62 | — | 84.1 |
| SD3 ($d=38$) | 8B | 0.34 | 0.71 | — | — |
| SANA-1.0 | 1.6B | — | 0.66 | — | 84.8 |

†는 해당 GenEval 결과에 프롬프트 재작성을 적용했다는 뜻이다.

그림 5는 Infinity의 이미지를 HART·PixArt-Sigma·SDXL·SD3-Medium의 이미지와 각각 나란히 제시한 사람 평가다. Infinity는 전반적 품질, 프롬프트 준수, 시각적 미감의 모든 항목에서 50% 넘는 선택률을 기록했다. 별도로 논문의 표 2에 실린 자동 평가 지표에서는 Infinity가 ImageReward와 HPSv2.1에서 가장 높은 점수를 받았다. VQAScore 순위에서는 SD3-Medium이 1위, Infinity가 2위였다.

![비교 모델 네 개에 대한 품질·프롬프트 준수·시각적 미감의 선택률](/assets/img/posts/infinity-scaling-bitwise-autoregressive-modeling/figure5.png){: w="650" }
_그림 5. 두 이미지를 비교한 평가에서 Infinity를 선택한 비율. 가로 점선은 50% 기준선이다._

| 모델 | 파라미터 수 | ImageReward ↑ | HPSv2.1 ↑ | VQAScore 순위 |
|---|---:|---:|---:|---:|
| SDXL | 2.6B | 0.600 | 30.06 | 3 |
| SD3-Medium | 2B | 0.871 | 30.91 | 1 |
| PixArt Sigma | 0.6B | 0.872 | 31.47 | — |
| Infinity | 2B | 0.953 | 32.05 | 2 |

그림 4의 $1024\times1024$ 생성 비교에서 Infinity-2B는 별도의 최적화 없이 이미지 한 장을 0.8초에 생성했다. SD3-Medium의 2.1초 대비 약 2.6배 빠른 결과다. 같은 비교에서 Infinity-20B는 3.0초, FLUX-Dev 12B는 11.2초로 약 3.7배의 생성 속도 차이를 보였다.

![Infinity와 비교 모델의 1024×1024 이미지 한 장당 생성 시간](/assets/img/posts/infinity-scaling-bitwise-autoregressive-modeling/figure4.png){: w="700" }
_그림 4. 논문이 비교한 다섯 모델의 1024×1024 이미지 생성 시간._
