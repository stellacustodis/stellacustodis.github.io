---
title: "MAGVIT: Masked Generative Video Transformer"
seo_title: "MAGVIT 논문 리뷰: 마스크 토큰으로 여러 영상 생성 과제 풀기"
date: 2026-10-28 00:00:00 +0900
permalink: /posts/magvit-masked-generative-video-transformer/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-generation, masked-token-modeling, vector-quantization, transformer]
description: "MAGVIT은 3D 벡터 양자화로 영상을 토큰화하고, COMMIT으로 관측 조건을 시공간 토큰에 넣어 프레임 예측과 영상 편집 등 여러 과제를 수행한다. 조건 토큰의 정제 과정과 병렬 디코딩의 품질·속도를 논문의 비교 실험으로 살펴본다."
related: [vqgan, survey-on-video-diffusion-models]
paper:
  authors: "Lijun Yu, Yong Cheng, Kihyuk Sohn, José Lezama, Han Zhang, Huiwen Chang, Alexander G. Hauptmann, Ming-Hsuan Yang, Yuan Hao, Irfan Essa, and Lu Jiang"
  venue: "CVPR 2023"
  presentation: "Highlight"
  institutions: ["Carnegie Mellon University", "Google Research", "Georgia Institute of Technology"]
  notable_authors: ["Ming-Hsuan Yang"]
  code: "https://magvit.cs.cmu.edu"
---

## 16프레임을 1,024개의 시공간 토큰으로 압축한다

MAGVIT은 MaskGIT의 두 단계 학습을 영상으로 확장한다. 첫 단계에서는 3차원 벡터 양자화(vector quantization, VQ) 오토인코더를 학습해 픽셀을 이산 토큰으로 바꾼다. 두 번째 단계에서는 마스크 토큰 모델링(masked token modeling, MTM)으로 양방향 트랜스포머를 학습한다. 하나의 트랜스포머가 입력 조건에 따라 프레임 예측, 영상 편집, 클래스 조건 생성을 수행한다.

입력 클립은 $\mathbf V\in\mathbb R^{T\times H\times W\times 3}$이다. $T$는 프레임 수이며 $H$와 $W$는 높이와 너비다. 인코더 $f_{\mathcal T}$는 클립을 코드북 $\mathcal Z$의 원소로 이루어진 길이 $N$의 시퀀스 $\mathbf z\in\mathcal Z^N$으로 바꾸고, 디코더 $f_{\mathcal T}^{-1}$는 토큰을 픽셀로 복원한다. 16프레임, $128\times128$ 설정에서 시간·높이·너비 축의 토큰 격자는 $4\times16\times16$이며, 시퀀스에는 시각 토큰 1,024개가 들어간다. 위치마다 선택할 수 있는 코드북 항목도 1,024개다. 트랜스포머에는 시각 토큰 앞에 과제 프롬프트 토큰 하나와 클래스 토큰 하나를 붙인다.

토크나이저는 [이미지 VQGAN](/posts/vqgan/)의 2D 합성곱을 3D로 확장한다. 인코더의 앞쪽 블록은 시간과 공간을 함께 다운샘플링하고, 뒤쪽 블록의 2D 다운샘플링은 공간 축만 줄인다. 디코더는 2D 업샘플링 뒤에 3D 업샘플링을 배치한다. 각 토큰은 시공간 격자의 특정 블록에 대응하며, 인코더의 수용 영역(receptive field)은 해당 블록 바깥까지 걸친다.

UCF-101처럼 작은 데이터셋에서는 2D-VQ 가중치로 3D-VQ를 초기화한다. 중앙 인플레이션(central inflation)은 0으로 채운 3D 커널의 시간축 중앙 슬라이스에 2D 커널을 복사한다. 다른 층의 파라미터는 그대로 옮긴다. 합성곱에는 같은 내용이 다른 위치에 놓였을 때 토큰의 일관성을 높이기 위해 반사 패딩(reflect padding)을 쓴다. 토크나이저 학습에서는 프레임마다 지각 손실(perceptual loss)을 적용하고, 3D로 확장한 StyleGAN 판별기를 사용하는 적대적 학습에 LeCam 정규화를 더한다.

논문 표 7은 UCF-101 **훈련 영상의 재구성**을 평가한다. 각 셀은 `FVD / IS`이며, Fréchet Video Distance(FVD)는 낮을수록, Inception Score(IS)는 높을수록 좋다.

| 토크나이저 | 처음부터 학습 | ImageNet 초기화, 평균 인플레이션 | ImageNet 초기화, 중앙 인플레이션 |
|---|---:|---:|---:|
| MAGVIT 3D-VQ-B | 127 / 82.1 | 103 / 84.8 | 58 / 87.0 |
| MAGVIT 3D-VQ-L | 45 / 87.1 | 35 / 88.3 | 25 / 88.9 |

두 모델 크기에서 중앙 인플레이션이 평균 인플레이션보다 낮은 재구성 FVD를 기록했다. 같은 학습 절차로 처음부터 학습한 MaskGIT 2D-VQ의 재구성 FVD는 240이었다. 이 비교에서 2D-VQ는 공간을 $8\times8$로, 3D-VQ는 시공간을 $4\times8\times8$로 압축한다. MAGVIT의 3D-VQ는 시간축까지 줄여 더 짧은 시퀀스를 만들면서 재구성 FVD도 낮췄다.

## 관측 픽셀을 따로 인코딩하는 COMMIT

MaskGIT은 이진 마스크 $\mathbf m$으로 일부 토큰을 `[MASK]`로 바꿔 손상 시퀀스 $\bar{\mathbf z}$를 만든다. $\mathbf c$는 클래스처럼 시퀀스 앞에 붙는 조건이고, $p_\theta$는 양방향 트랜스포머가 각 위치에서 예측하는 코드북 토큰의 분포다. 논문 식 (1)의 학습 손실은 가려진 위치에서 정답 토큰의 음의 로그 확률을 합산한다.

$$
\mathcal L_{\mathrm{mask}}(\mathbf z;\theta)
=
\mathbb E_{\mathbf m\sim p_{\mathcal U}}
\left[
\sum_{i:\,\bar z_i=[\mathrm{MASK}]}
-\log p_\theta(z_i\mid[\mathbf c,\bar{\mathbf z}])
\right].
$$

마스크 분포 $p_{\mathcal U}$에서 표본을 뽑을 때는 위치별 점수 $s_i$와 마스크 비율을 정할 값 $r$을 각각 $\mathcal U(0,1)$에서 뽑는다. 코사인 스케줄 $\gamma$를 적용해 $\lceil\gamma(r)N\rceil$번째로 작은 점수를 임계값 $s^*$로 잡고, 점수가 그 값 이하인 위치를 가린다.

전체 영상을 먼저 토큰화한 뒤 관측 영역에 대응하는 토큰을 조건으로 제공하면, 인코더의 수용 영역을 통해 미관측 픽셀의 정보가 조건에 섞일 수 있다. 프레임 예측에서는 관측 프레임에 대응하는 토큰도 미래 프레임의 영향을 받을 수 있다. 이 토큰을 학습에 쓰면 모델은 실제 추론에서 주어지지 않는 정보를 조건으로 받는다.

COMMIT(COnditional Masked Modeling by Interior Tokens)은 전체 영상과 조건 영상을 각각 인코딩한다. 전체 영상에서 얻은 토큰 $\mathbf z$는 학습 정답이다. 조건 토큰 $\tilde{\mathbf z}$를 얻을 때는 과제 프롬프트 $\rho$를 뽑고, 해당 과제에서 관측할 수 있는 픽셀을 잘라 원본과 같은 크기로 패딩한 조건 영상 $\tilde{\mathbf V}$를 인코딩한다.

식 (2)의 $\operatorname{ispad}(\tilde z_i)$는 조건 영상에서 해당 시공간 블록 전체가 패딩인지 판정한다. $s_i\le s^*$인 위치에는 블록에 관측 픽셀이 있으면 조건 토큰 $\tilde z_i$를, 블록 전체가 패딩이면 `[MASK]`를 넣는다. $s_i>s^*$인 위치에는 학습 정답 토큰 $z_i$를 남겨 둔다. 조건을 기존 시각 토큰 위치에 배치하므로 관측 영역의 크기나 모양이 달라져도 시퀀스 길이는 일정하다.

![전체 영상과 조건 영상을 별도로 토큰화하는 MAGVIT 학습 과정](/assets/img/posts/magvit-masked-generative-video-transformer/figure2.png){: w="800" }
_그림 2. 과제별로 자르고 패딩한 영상은 조건 토큰을 만드는 데 쓰이고, 전체 영상은 모든 위치의 학습 정답을 제공한다._

## 마스크 예측·조건 정제·정답 토큰 복원

COMMIT의 트랜스포머는 손상 입력 $\bar{\mathbf z}$를 받아 모든 위치에서 전체 영상의 토큰 $z_i$를 예측한다. 한 위치의 손실은 $\ell_i=-\log p_\theta(z_i\mid[\rho,\mathbf c,\bar{\mathbf z}])$다. 논문 식 (4)의 분해를 입력 구성에 따라 풀어 쓰면, $I_{\mathrm{refine}}$은 조건 토큰을 넣은 위치, $I_{\mathrm{mask}}$는 `[MASK]`를 넣은 위치, $I_{\mathrm{recons}}$는 정답 토큰을 남긴 위치다.

$$
\sum_{i=1}^{N}\ell_i
=
\underbrace{\sum_{i\in I_{\mathrm{refine}}}\ell_i}_{\mathcal L_{\mathrm{refine}}}
+
\underbrace{\sum_{i\in I_{\mathrm{mask}}}\ell_i}_{\mathcal L_{\mathrm{mask}}}
+
\underbrace{\sum_{i\in I_{\mathrm{recons}}}\ell_i}_{\mathcal L_{\mathrm{recons}}}.
$$

조건 정제 항 $\mathcal L_{\mathrm{refine}}$은 부분 영상에서 얻은 코드를 단서로 전체 영상에 해당하는 코드를 예측한다. 마스크 예측 항 $\mathcal L_{\mathrm{mask}}$와 정답 복원 항 $\mathcal L_{\mathrm{recons}}$도 같은 정답 $z_i$를 사용한다. 조건 인코딩과 전체 영상 인코딩에서 같은 코드 값이 나올 수 있으므로, 위 분해에서는 입력을 만들 때 적용한 분기에 따라 각 위치를 한 집합에 넣는다.

논문 표 5는 같은 3D-VQ 토크나이저를 사용해 조건 표현과 손실 항의 효과를 비교한다. FP는 BAIR 프레임 예측, MT8은 BAIR 여덟 과제의 평균이다.

| 조건 표현과 학습 손실 | 시퀀스 길이 | FP FVD ↓ | MT8 FVD ↓ |
|---|---:|---:|---:|
| MaskGIT 방식의 잠재 토큰 마스킹 | 1,024 | 74 | 151 |
| 잘라낸 조건 토큰을 시퀀스 앞에 추가 | 1,024–1,792 | 55 | 수렴하지 않음 |
| COMMIT, $\mathcal L_{\mathrm{mask}}$ | 1,024 | 388 | 143 |
| COMMIT, $\mathcal L_{\mathrm{mask}}+\mathcal L_{\mathrm{recons}}$ | 1,024 | 51 | 53 |
| COMMIT, 세 손실 모두 사용 | 1,024 | 48 | 33 |

잘라낸 조건 토큰을 시퀀스 앞에 붙이면 단일 과제의 FVD가 잠재 토큰 마스킹보다 낮아졌다. 이 방식은 과제별로 입력 길이가 달라지며, 여덟 과제 공동 학습에서는 수렴하지 않았다. COMMIT에서 정답 토큰 복원 항을 추가했을 때 프레임 예측 FVD가 388에서 51로 낮아졌다. 이후 조건 토큰 정제 항을 더했을 때의 개선 폭은 여덟 과제 평균에서 더 컸다.

## 조건 토큰에서 시작하는 병렬 디코딩

COMMIT 디코딩의 첫 시각 토큰 입력은 관측 영역에서 얻은 조건 토큰과 나머지 위치의 `[MASK]`로 구성된다. 각 단계의 손상 시퀀스 $\bar{\mathbf z}$에 과제 프롬프트와 클래스 토큰을 붙인 $[\rho,\mathbf c,\bar{\mathbf z}]$를 샘플링과 예측 점수 계산에 공통으로 쓴다. 비자기회귀(non-autoregressive, NAR) 방식으로 갱신 대상 토큰을 병렬로 샘플링하고, 점수가 높은 위치부터 생성 토큰을 유지한다.

```text
과제 프롬프트, 클래스 토큰, 관측 픽셀에서 얻은 조건 토큰을 준비한다.
처음에는 모든 시각 토큰 위치를 갱신 대상으로 둔다.

K단계 동안 반복한다.
    유지할 위치에는 이전 단계에서 생성한 토큰을 넣는다.
    갱신할 위치에는 대응 블록에 관측 픽셀이 있으면 조건 토큰을 넣고, 전체가 패딩이면 [MASK]를 넣는다.
    갱신할 위치의 새 토큰을 병렬로 샘플링하고 예측 점수를 계산한다.
    다음 단계가 있으면 예측 점수와 마스크 비율로 다시 갱신할 위치를 고른다.

최종 시각 토큰 시퀀스를 3D-VQ 디코더로 영상으로 복원한다.
```

알고리즘 1은 $t=0,\ldots,K-1$에서 $\gamma((t+1)/K)$로 다음 마스크 비율을 정한다. 단계가 진행될수록 갱신 대상이 줄어들고, 위치를 고를 때 점수에 더하는 검벨(Gumbel) 잡음의 크기도 줄어든다. 논문 그림 3의 중앙 아웃페인팅 예에서는 바깥 영역을 채우는 동안 중앙의 조건 토큰도 생성 토큰으로 점차 대체된다.

## UCF-101의 클래스 조건 생성과 BAIR·Kinetics-600의 프레임 예측

단일 과제 모델은 16프레임 클립을 생성한다. 해상도는 UCF-101과 Kinetics-600에서 $128\times128$, BAIR에서 $64\times64$다. MAGVIT-B의 파라미터 수는 1억 2,800만 개, MAGVIT-L은 4억 6,400만 개다. 주 지표인 FVD에는 Kinetics-400으로 학습한 I3D의 특징을 쓰고, UCF-101의 IS에는 C3D를 쓴다. 논문 표 1과 2의 MAGVIT 수치는 네 번의 실행에서 얻은 평균과 표준편차다.

| 데이터셋과 입력 조건 | 주요 비교 모델의 FVD ↓ | MAGVIT-B FVD ↓ | MAGVIT-L FVD ↓ |
|---|---:|---:|---:|
| UCF-101, 클래스 레이블 | TATS 332 ± 18 | 159 ± 2 | 76 ± 2 |
| BAIR Robot Pushing, 관측 프레임 1장 | RaMViD 84 | 76 ± 0.1 | 62 ± 0.1 |
| Kinetics-600, 관측 프레임 5장 | Video Diffusion 16.2 ± 0.3 | 24.5 ± 0.9 | 9.9 ± 0.3 |

UCF-101에서 MAGVIT-L의 IS는 $89.27\pm0.15$로 클래스 조건 TATS의 $79.28\pm0.38$보다 높았다. 별도 해상도를 사용한 클래스 조건 Make-A-Video의 FVD와 IS는 각각 81과 82.55였다. 이 결과의 Make-A-Video는 텍스트·이미지 사전 지식과 추가 영상 1,000만 개를 활용한 사전학습 모델이다. MAGVIT이 UCF-101에서 사용한 훈련 영상은 약 9,500개다.

BAIR에서는 작은 검증 집합의 영향을 줄이기 위해 편향 보정(debiased) FVD도 보고했다. 이 프로토콜에서 B는 $48\pm0.1$, L은 $31\pm0.2$였다. Kinetics-600의 표준 FVD에서는 MAGVIT-L이 Video Diffusion보다 낮은 점수를, MAGVIT-B가 더 높은 점수를 기록했다.

논문 표 3은 BAIR 프레임 예측의 화질 지표를 함께 비교한다. PSNR과 SSIM이 모두 보고된 MCVD와 MAGVIT-L을 비교하면 두 지표 모두 MAGVIT-L이 높았다.

| 모델 | FVD ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| CCVS | 99 | — | 0.729 | — |
| MCVD | 90 | 16.9 | 0.780 | — |
| MAGVIT-L-FP | 62 | 19.3 | 0.787 | 0.123 |

## 1,024개 토큰을 12단계로 디코딩하는 데 드는 시간

BAIR 프레임 예측의 디코딩 비교에서 MaskGIT의 토크나이저를 2D-VQ에서 3D-VQ로 바꾸자, 디코딩은 12단계를 유지하면서 시퀀스 길이가 4,096개에서 1,024개로 줄었고 FVD가 222에서 122로 낮아졌다. 아래는 논문 표 6에서 동일한 3D-VQ와 파라미터 구성(VQ 4,100만 개, 트랜스포머 8,700만 개)을 사용한 비교다.

| 디코딩 | 시퀀스 길이 | 생성 단계 수 | FVD ↓ | 편향 보정 FVD ↓ |
|---|---:|---:|---:|---:|
| MaskGIT | 1,024 | 12 | 122 | 74 |
| 자기회귀 | 1,024 | 1,024 | 91 | 56 |
| MAGVIT | 1,024 | 12 | 76 | 48 |

TATS와 같은 자기회귀(autoregressive, AR) 방식은 토큰을 순차적으로 생성한다. 표의 자기회귀 비교군은 토큰마다 한 단계가 필요했고, MAGVIT은 같은 길이의 시퀀스를 12번의 병렬 갱신으로 생성하면서 이 비교에서 가장 낮은 FVD를 기록했다.

별도의 추론 시간 실험에서 $128\times128$ MAGVIT-B는 V100 GPU 한 장에서 37 fps를 기록했다. TPUv4i 한 장에서는 같은 해상도에서 B가 190 fps, L이 65 fps였으며, L의 16프레임 클립 생성에는 약 0.25초가 걸렸다.

저자들은 $128\times128$에서 같은 크기의 자기회귀 트랜스포머보다 약 60배, MaskViT와의 비교에서는 4–16배 빠르다고 보고했다. 논문 서론은 Video Diffusion과 해상도를 맞춘 비교에서 100배 규모의 속도 차이를 보고했다. 그림 5의 Video Diffusion 측정점과 삽입표의 해당 행은 $64\times64$ 설정에 해당한다.

![V100에서 해상도별 영상 생성 시간을 3D-VQ와 트랜스포머로 나눈 비교](/assets/img/posts/magvit-masked-generative-video-transformer/figure5.png){: w="700" }
_그림 5. 프레임당 평균 생성 시간을 해상도별로 비교하고, MAGVIT의 3D-VQ와 트랜스포머에 소요된 시간을 나누어 보여 준다._

## BAIR의 여덟 과제와 SSv2의 열 과제를 공동 학습한 결과

BAIR의 여덟 과제는 프레임 예측과 보간, 중앙·수직·수평·동적 아웃페인팅(outpainting), 중앙·동적 인페인팅(inpainting)이다. 아웃페인팅은 관측 영역의 바깥을 채우고, 인페인팅은 영상 내부의 빈 영역을 채운다. 일상 물체와 관련된 174개 행동을 다루는 SSv2에서는 클래스 조건 생성과 클래스 조건 프레임 예측을 더해 열 과제를 학습했다. 논문 표 4는 각 데이터셋의 다중 과제 모델을 단일 과제 비교군인 B-UNC와 B-FP에 견주어 평가한다.

| 학습 설정 | BAIR 8개 평균 FVD ↓ | BAIR 프레임 예측 FVD ↓ | BAIR 동적 아웃페인팅 FVD ↓ | SSv2 10개 평균 FVD ↓ | SSv2 클래스 조건 프레임 예측 FVD ↓ |
|---|---:|---:|---:|---:|---:|
| B, 무조건 생성 | 150.6 | 74.0 | 389.3 | 258.8 | 279.0 |
| B, 프레임 예측 | 201.1 | 47.7 | 366.3 | 402.9 | 59.3 |
| B, 다중 과제 | 32.8 | 47.2 | 32.1 | 43.4 | 59.3 |
| L, 다중 과제 | 22.8 | 31.4 | 20.9 | 27.3 | 28.5 |

BAIR 수치는 편향 보정 FVD다. 같은 B 크기에서 과제를 공동 학습했을 때의 개선 폭은 프레임 예측보다 단일 과제 모델이 학습하지 않은 동적 아웃페인팅에서 컸다. SSv2에서도 B 다중 과제 모델의 열 과제 평균 FVD는 두 단일 과제 모델보다 낮았다. 클래스 조건 프레임 예측에서는 B 다중 과제 모델과 B 프레임 예측 모델이 모두 59.3을 기록했다.

저자들은 같은 학습 절차를 nuScenes의 주행 영상, Objectron의 여러 시점에서 본 물체 영상, Web 영상에 적용해 도메인별로 모델을 학습했다. 텍스트 조건 영상 생성은 후속 과제로 남겼다.

![SSv2, Web, nuScenes, Objectron에서 생성한 영상 예시](/assets/img/posts/magvit-masked-generative-video-transformer/figure6.jpg){: w="800" }
_그림 6. 왼쪽은 SSv2의 열 과제, 오른쪽 위 여덟 행은 Web 영상의 여덟 과제를 각각 한 모델이 수행한 예시다. 오른쪽 아래에는 nuScenes 프레임 예측과 Objectron 프레임 보간이 있다._
