---
title: "Open-vocabulary Object Segmentation with Diffusion Models"
seo_title: "개방 어휘 분할 논문 리뷰: Stable Diffusion으로 객체 마스크 얻기"
date: 2026-11-29 02:30:37 +0900
permalink: /posts/open-vocabulary-object-segmentation-with-diffusi/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, open-vocabulary, semantic-segmentation, synthetic-data]
description: "Stable Diffusion의 중간 특징과 범주별 텍스트 임베딩을 결합해 생성 이미지의 분할 마스크를 얻는다. 합성 이미지에서 그라운딩을 평가하고, 생성한 마스크로 학습한 MaskFormer를 실제 이미지에서 평가한다."
related: [ldm, plug-and-play-diffusion-features]
paper:
  authors: "Ziyi Li, Qinye Zhou, Xiaoyun Zhang, Ya Zhang, Yanfeng Wang, Weidi Xie"
  venue: "ICCV 2023"
  presentation: "Poster"
  institutions: ["Shanghai Jiao Tong University", "Shanghai AI Laboratory"]
  url: "https://lipurple.github.io/Grounded_Diffusion/"
---

Stable Diffusion은 텍스트 프롬프트를 조건으로 이미지를 생성한다. 이 논문은 생성 중 얻는 U-Net의 공간 특징에 그라운딩 모듈(grounding module)을 붙여, 생성 이미지와 프롬프트에 지정된 범주의 분할 마스크를 함께 얻는다. 모듈은 제한된 범주의 마스크로 학습한 뒤 새 범주의 마스크도 생성한다. 저자들은 이렇게 얻은 이미지와 마스크로 별도의 의미 분할 모델을 학습하고 실제 이미지에서 평가했다. [논문 프로젝트 페이지](https://lipurple.github.io/Grounded_Diffusion/)

![프롬프트에 등장하는 피카추, 유니콘, 불사조의 생성 이미지와 분할 마스크](/assets/img/posts/open-vocabulary-object-segmentation-with-diffusi/figure1.jpg){: w="800" }
_그림 1. 피카추, 유니콘, 불사조가 등장하는 생성 이미지와 해당 범주의 분할 마스크다._

## 잠재 확산의 $t=5$에서 읽는 U-Net 특징

시각 그라운딩(visual grounding)은 언어로 지정한 대상을 이미지에서 찾는 문제다. 이 논문에서는 이미지가 생성되는 동안 형성되는 공간 특징을 읽어 대상의 위치와 윤곽을 마스크로 나타낸다.

Stable Diffusion은 이미지 $\mathcal I$를 잠재 표현 $z$로 인코딩한다. 학습 시 시간 단계 $t$의 입력은 $z^t=\alpha^t z+\sigma^t\epsilon$이다. 시간 단계별 계수 $\alpha^t$와 $\sigma^t$는 원래 잠재 표현과 가우스 잡음 $\epsilon$의 비중을 조절한다. $t$를 $\{1,\ldots,T\}$에서 균등하게 뽑고 프롬프트 $y$를 조건으로 넣어, 주입한 잡음과 U-Net의 예측 $\epsilon_\theta(z^t,t,y)$ 사이의 제곱 오차를 줄인다.

$$
\mathcal L_{\mathrm{diffusion}}
=
\mathbb E_{z,\epsilon\sim\mathcal N(0,1),t,y}
\left[\left\|\epsilon-\epsilon_\theta(z^t,t,y)\right\|_2^2\right]
\tag{1}
$$

생성용 U-Net의 교차 어텐션은 공간 특징을 질의(Query)로, 프롬프트 임베딩을 키(Key)와 값(Value)으로 사용한다. 생성은 가우스 잡음 $z^T$에서 시작한다. 각 역과정 단계에서 현재 잠재 표현과 예측 잡음으로 $z^{t-1}$을 얻고, 마지막 $z^0$을 복호화해 이미지를 만든다. 그라운딩 모듈은 이 역과정에서 시간 단계 $t=5$에 해당하는 U-Net의 중간 특징을 사용한다.

식 (2)에서 $\epsilon$은 생성의 시작 잡음이고 $y$는 이미지 생성 프롬프트다. 그라운딩 모듈을 붙인 시스템 $\Phi_{\mathrm{diffusion}+}$는 높이 $H$, 너비 $W$의 RGB 이미지 $\mathcal I$와 관심 대상 범주 $O$개에 대응하는 이진 마스크 $m\in\{0,1\}^{H\times W\times O}$를 함께 출력한다.

$$
\{\mathcal I,m\}=\Phi_{\mathrm{diffusion}+}(\epsilon,y)
\tag{2}
$$

## 검출기 마스크를 이용한 범주별 그라운딩

학습용 프롬프트에는 미리 정한 학습 범주에서 하나나 둘을 골라 넣는다. 예를 들어 개와 고양이가 등장하는 이미지를 생성한 뒤, COCO로 사전 학습한 Mask R-CNN을 그 이미지에 적용한다. 식 (4)의 $m_i^{\mathrm{gt}}$는 검출기가 제공하는 이진 감독 마스크다. 그라운딩 모듈은 이 마스크와 프롬프트 $y_i$, 같은 이미지를 생성하면서 얻은 중간 특징 $\mathcal F_i$를 묶어 학습한다.

$$
\mathcal I_i=\Phi_{\mathrm{diffusion}}(\epsilon,y_i),
\qquad
m_i^{\mathrm{gt}}=\Phi_{\mathrm{detector}}(\mathcal I_i)
\tag{4}
$$

![합성 이미지에 검출기 마스크를 붙이는 학습 절차와 시각·텍스트 특징을 결합하는 모듈](/assets/img/posts/open-vocabulary-object-segmentation-with-diffusi/figure2.jpg){: w="800" }
_그림 2. 왼쪽은 합성 이미지에 검출기 마스크를 붙여 감독 데이터를 만드는 과정이다. 오른쪽은 생성 중 얻은 시각 특징과 범주 임베딩으로 마스크를 계산하는 그라운딩 모듈이다._

식 (3)의 $f_i^1,\ldots,f_i^n$은 $t=5$에서 얻은 해상도별 특징이다. 시각 인코더 $\Phi_{\mathrm{v\text{-}enc}}$는 이 특징들을 하나의 공간 표현으로 통합한다. $g(y_i)$는 프롬프트 속 대상 범주명을 각각 `a photograph of a [category name]` 같은 템플릿에 넣고, 텍스트 인코더 $\Phi_{\mathrm{t\text{-}enc}}$는 각 템플릿을 범주 임베딩으로 바꾼다. 융합 모듈 $\Phi_{\mathrm{fuse}}$는 두 표현으로 실수 점수 맵 $m_i\in\mathbb R^{H\times W\times O_i}$를 계산한다. $O_i$는 프롬프트에서 마스크를 구할 대상 범주 수다.

$$
m_i=
\Phi_{\mathrm{fuse}}\!\left(
\Phi_{\mathrm{v\text{-}enc}}(f_i^1,\ldots,f_i^n),
\Phi_{\mathrm{t\text{-}enc}}(g(y_i))
\right)
\tag{3}
$$

학습 중에는 확산 모델과 CLIP 텍스트 인코더를 고정한다. 시각 인코더와 융합 모듈은 학습 범주의 마스크를 감독 신호로 받아 시각 특징과 범주 임베딩을 결합하는 방식을 익힌다. 추론에서는 새 범주명도 같은 템플릿에 넣어 질의할 수 있다. 여기서 미학습 범주(unseen)는 그라운딩 모듈의 마스크 감독에 사용하지 않은 범주를 뜻한다.

### 범주 질의와 픽셀 특징의 내적

시각 인코더는 U-Net의 인코딩 경로와 디코딩 경로에서 공간 해상도가 같은 특징을 채널 방향으로 연결한다. $1\times1$ 합성곱으로 채널 수를 줄이고, 낮은 해상도의 특징을 업샘플링해 다음 해상도의 특징과 결합한다. Mix-Conv 블록은 잔차 연결을 둔 두 번의 $3\times3$ 합성곱과 조건부 배치 정규화로 결합된 특징을 섞는다. 실험에서는 U-Net 특징을 융합해 $512\times512$의 공간 해상도로 업샘플링하고, 융합 모듈에 넣기 전에 텍스트와 시각 임베딩을 각각 512차원으로 사상했다.

![여러 해상도의 U-Net 특징을 단계적으로 업샘플링해 결합하는 시각 인코더](/assets/img/posts/open-vocabulary-object-segmentation-with-diffusi/figure3.png){: w="700" }
_그림 3. 업샘플링한 특징을 더 높은 해상도의 특징과 연결하고 Mix-Conv로 섞는 시각 인코더다._

식 (5)의 3층 트랜스포머 디코더에서는 범주 임베딩 $\mathcal E_{\mathrm{obj}_i}$가 질의이고, 통합 시각 특징 $\widehat{\mathcal F}_i$가 키와 값을 제공한다. $W^Q,W^K,W^V$는 각 입력을 해당 역할로 사상하는 학습 파라미터다. 디코더의 출력 $\mathcal E_{\mathrm{seg}_i}$에는 각 범주 질의가 이미지의 공간 특징을 읽은 결과가 담긴다.

$$
\mathcal E_{\mathrm{seg}_i}
=
\Phi_{\mathrm{TRANSFORMER\text{-}D}}\!\left(
W^Q\cdot\mathcal E_{\mathrm{obj}_i},
W^K\cdot\widehat{\mathcal F}_i,
W^V\cdot\widehat{\mathcal F}_i
\right)
\tag{5}
$$

식 (6)에서 다층 퍼셉트론(MLP)은 디코더의 출력을 공간 특징과 내적할 수 있는 범주별 벡터로 바꾼다. 각 내적의 결과가 해당 픽셀의 범주 점수다.

$$
m_i=\widehat{\mathcal F}_i\cdot
\left[\Phi_{\mathrm{MLP}}(\mathcal E_{\mathrm{seg}_i})\right]^\top
\tag{6}
$$

이 내적에 참여하는 채널 수를 $d$라 두면, 식 (6)의 공간 축을 펼친 시각 특징은 $(HW)\times d$, MLP가 만든 범주별 벡터는 $O_i\times d$로 나타낼 수 있다. 채널 축을 따라 내적하면 $(HW)\times O_i$의 점수 행렬을 얻고, 공간 축을 복원하면 $H\times W\times O_i$의 점수 맵이 된다.

### 픽셀 손실과 영 마스크의 배경 신호

논문 4.3절의 손실에서 검출기 마스크 $m_i^{\mathrm{gt}}$의 각 위치는 전경 항과 배경 항 중 어느 쪽을 적용할지 결정한다. 식의 $N$은 표본 수, $\sigma$는 시그모이드 함수다. 표시식에는 표본 축의 평균이 명시되어 있다.

$$
\mathcal L=-\frac{1}{N}\sum_{i=1}^{N}
\left[
m_i^{\mathrm{gt}}\cdot\log\!\big(\sigma(m_i)\big)
+
(1-m_i^{\mathrm{gt}})\cdot\log\!\big(\sigma(1-m_i)\big)
\right]
$$

한 픽셀에서 특정 범주의 점수를 $s$라 두면, 논문 표시식의 전경 손실은 $-\log\sigma(s)$이고 배경 손실은 $-\log\sigma(1-s)$다. 표준 이진 교차 엔트로피는 배경 손실을 $-\log(1-\sigma(s))=-\log\sigma(-s)$로 계산한다.

프롬프트에 넣은 대상이 이미지에 제대로 생성되지 않거나 생성된 대상을 검출기가 놓치면, 해당 범주의 감독 마스크가 전부 0일 수 있다. 저자들은 관찰한 실패의 다수가 검출 누락이었다고 보고한다. 이에 검출기의 모든 마스크를 쓰는 기본 학습과 전부 0인 마스크를 무시하는 학습을 비교했다. 두 번째 방식에서는 해당 범주의 영 마스크가 모든 픽셀을 배경으로 학습시키는 신호로 쓰이지 않는다.

## PASCAL-sim과 COCO-sim에서의 그라운딩 성능

첫 번째 평가는 그라운딩 모듈이 Stable Diffusion으로 생성한 이미지를 얼마나 잘 분할하는지 측정한다. PASCAL-sim의 학습·미학습 분할은 15개와 5개 범주, COCO-sim은 65개와 15개 범주다. 훈련 프롬프트에는 학습 범주만 쓰고, 테스트 세트에는 학습 범주와 미학습 범주가 모두 들어간다. 저자들은 세 범주 이상을 한 이미지에 요청했을 때 생성 품질이 불안정해지는 경향을 보고, 이 실험의 합성 이미지에 한두 범주만 사용했다. 논문이 보고한 합성 테스트 이미지 규모는 PASCAL-sim 약 1천 장, COCO-sim 약 5천 장이다. 저자들은 생성 이미지와 검출기 마스크를 직접 검토해 품질이 높다고 판단한 쌍을 평가에 남겼다.

그라운딩 모듈은 GeForce RTX 3090 GPU 2개에서 배치 크기 8로 5천 회 학습했다. Adam의 $\beta_1$과 $\beta_2$는 각각 0.9와 0.999이며, 초기 학습률과 가중치 감쇠는 각각 $10^{-4}$다. 비교 기준인 DAAM은 Stable Diffusion의 교차 어텐션 맵을 시간 단계별로 업샘플링하고 모아 프롬프트 속 단어의 영향 영역을 구한다. 평가에서는 검출기 마스크를 기준으로 범주별 교집합 대 합집합 비율 $\mathrm{IoU}_c$를 구하고, 평가 대상 $C$개 범주에 대해 평균한다.

$$
\mathrm{mIoU}=\frac{1}{C}\sum_{c=1}^{C}\mathrm{IoU}_c
$$

**표 1. 합성 이미지 분할 성능, 세 범주 분할의 평균 mIoU(%)**

| 평가 세트 | 프롬프트의 범주 구성 | DAAM | 그라운딩 모듈 |
|---|---|---:|---:|
| PASCAL-sim | 학습 1개 | 64.84 | 90.30 |
| PASCAL-sim | 미학습 1개 | 62.90 | 83.08 |
| PASCAL-sim | 학습 2개 | 48.21 | 79.10 |
| PASCAL-sim | 학습 1개 + 미학습 1개 | 49.19 | 67.86 |
| PASCAL-sim | 미학습 2개 | 50.95 | 55.74 |
| COCO-sim | 학습 1개 | 61.71 | 83.68 |
| COCO-sim | 미학습 1개 | 57.76 | 73.21 |
| COCO-sim | 학습 2개 | 49.78 | 64.16 |
| COCO-sim | 학습 1개 + 미학습 1개 | 52.19 | 56.31 |
| COCO-sim | 미학습 2개 | 40.79 | 44.40 |

세 분할을 평균하면 모든 조건에서 그라운딩 모듈의 mIoU가 DAAM보다 높다. 두 평가 세트에서 그라운딩 모듈의 평균 점수가 가장 낮은 조건은 미학습 범주 두 개를 한 프롬프트에 넣었을 때다. 이 조건의 PASCAL-sim Split 1에서 DAAM과 그라운딩 모듈은 각각 69.94%와 57.93%, COCO-sim Split 3에서는 각각 45.80%와 42.62%를 기록했다.

![PASCAL-sim과 COCO-sim에서 검출기 기준 마스크와 그라운딩 모듈의 예측을 비교한 그림](/assets/img/posts/open-vocabulary-object-segmentation-with-diffusi/figure4.jpg){: w="800" }
_그림 4. 왼쪽은 PASCAL-sim, 오른쪽은 COCO-sim이다. 학습 범주인 오토바이와 배낭, 미학습 범주인 소파와 곰 등의 마스크를 검출기 기준과 비교한다._

표 1의 정량 평가는 PASCAL VOC와 COCO에서 정한 범주 안에서 검출기 마스크와의 일치도를 측정한다. 그림 1의 피카추와 불사조는 그 범주 집합 밖의 정성 예시다.

## 영 마스크 제외와 학습 범주 수에 따른 mIoU

**표 3. 마스크 사용 방식에 따른 PASCAL-sim mIoU(%)**

| 학습 방식 | 학습 1개 | 미학습 1개 | 학습 2개 | 학습 1개 + 미학습 1개 | 미학습 2개 |
|---|---:|---:|---:|---:|---:|
| 검출기 마스크 전체 사용 | 89.88 | 71.18 | 77.66 | 57.24 | 44.22 |
| 전부 0인 마스크 제외 | 90.16 | 83.19 | 78.93 | 66.07 | 57.93 |

영 마스크를 제외했을 때 학습 범주 한 개의 점수는 0.28%p 올랐고, 미학습 범주 한 개와 두 개 조건은 각각 12.01%p와 13.71%p 올랐다. 저자들은 검출 누락에서 생긴 영 마스크를 배경으로 학습하면 모듈이 미학습 범주에서 빈 마스크를 출력하는 쪽으로 편향될 수 있다고 해석한다.

**표 4. 학습 범주 수를 바꿨을 때의 COCO-sim mIoU(%)**

| 학습 / 미학습 범주 수 | 학습 1개 | 미학습 1개 | 학습 2개 | 학습 1개 + 미학습 1개 | 미학습 2개 |
|---|---:|---:|---:|---:|---:|
| 5 / 75 | 94.81 | 72.42 | 87.19 | 49.60 | 39.00 |
| 20 / 60 | 91.91 | 73.33 | 71.59 | 56.27 | 41.91 |
| 35 / 45 | 87.23 | 73.85 | 66.91 | 55.99 | 43.28 |
| 50 / 30 | 84.55 | 73.20 | 66.41 | 54.39 | 42.71 |
| 65 / 15 | 83.85 | 76.81 | 64.64 | 57.15 | 47.77 |

다섯 범주로 학습한 모듈은 미학습 한 범주 이미지에서 72.42%, 미학습 두 범주 이미지에서 39.00%의 mIoU를 기록했다. 두 조건의 최고점은 학습 범주가 65개일 때 나왔다. 학습 범주가 35개에서 50개로 늘어난 구간에서는 두 조건의 점수가 모두 하락했다. 각 행에서 학습 범주 수와 평가 대상 범주 집합이 함께 달라진다.

## 합성 마스크로 학습한 MaskFormer의 실제 이미지 성능

두 번째 실험에서는 Stable Diffusion과 학습된 그라운딩 모듈로 PASCAL VOC의 20개 범주에 대해 이미지·마스크 쌍 1만 개, COCO의 80개 범주에 대해 11만 개를 생성했다. 이때 그라운딩 모듈은 각각 15개와 65개 범주의 마스크로 학습한 상태다. 제로샷 분할(zero-shot segmentation, ZS3) 실험에서 실제 훈련 데이터는 학습 범주로 한정되며, MaskFormer가 받는 미학습 범주의 픽셀 감독은 합성 마스크에서 온다.

분할 모델은 ResNet101을 백본으로 쓰는 MaskFormer다. 합성 데이터 학습에는 $224\times224$ 이미지, 배치 크기 8, 4만 회 반복을 사용했다. AdamW의 학습률과 가중치 감쇠는 각각 $10^{-4}$다. 실제 이미지 평가 세트는 PASCAL VOC 1,449장과 COCO 5,000장이다. 표의 조화평균은 학습 범주 mIoU와 미학습 범주 mIoU의 조화평균이다.

**표 2. 실제 이미지의 ZS3 평가 중 주요 비교, 학습·미학습·조화평균 mIoU(%)**

| 모델 | 학습 데이터 | PASCAL VOC 학습 / 미학습 / 조화 | COCO 학습 / 미학습 / 조화 |
|---|---|---:|---:|
| Joint | 실제 학습 범주 | 77.7 / 32.5 / 45.9 | 57.9 / 8.6 / 14.9 |
| ZegFormer | 실제 학습 범주 | 86.4 / 63.6 / 73.3 | 53.3 / 34.5 / 41.9 |
| Model-A | 한 범주 이미지의 합성 데이터 | 62.8 / 50.0 / 55.7 | 28.8 / 32.6 / 30.6 |
| Model-B | 두 범주 이미지의 합성 데이터 | 65.8 / 60.1 / 62.8 | 37.3 / 37.0 / 37.1 |
| Model-C | 한 범주와 두 범주 이미지의 합성 데이터 혼합 | 69.5 / 63.2 / 66.2 | 38.3 / 38.1 / 38.2 |
| Model-D | 합성 혼합 데이터로 학습한 뒤 실제 학습 범주로 미세조정 | 83.0 / 71.3 / 76.7 | 50.0 / 38.2 / 43.2 |
| Model-E | 더 구체적인 장면 프롬프트로 만든 합성 혼합 데이터와 실제 학습 범주 데이터 | 83.4 / 74.4 / 78.7 | 53.4 / 37.8 / 44.3 |

합성 데이터만 쓰는 세 설정 중에서는 한 범주 이미지와 두 범주 이미지를 섞은 Model-C가 두 벤치마크의 세 지표에서 모두 가장 높았다. 미학습 범주 점수는 PASCAL VOC에서 ZegFormer에 근접했고 COCO에서는 앞섰다. 실제 학습 범주 데이터로 미세조정한 Model-D는 두 벤치마크에서 학습 범주 점수가 크게 올랐다. 이때 COCO의 미학습 범주 점수는 38.1%에서 38.2%로 올랐다. 더 구체적인 장면 프롬프트를 쓴 Model-E는 Model-D보다 COCO의 조화평균이 높았고 미학습 범주 점수는 낮았다. Joint는 COCO에서 학습 범주 mIoU가 57.9%로 원 논문의 비교표에서 가장 높았으며, 미학습 범주 mIoU는 8.6%, 조화평균은 14.9%였다.

![PASCAL VOC 실제 이미지에서 정답 마스크와 ZegFormer 및 MaskFormer의 예측을 비교한 그림](/assets/img/posts/open-vocabulary-object-segmentation-with-diffusi/figure6.jpg){: w="800" }
_그림 6. 실제 PASCAL VOC 이미지에서 정답 마스크와 두 모델의 예측을 비교한다. 미학습 범주인 화분, 소파, TV 모니터가 예시에 포함된다._
