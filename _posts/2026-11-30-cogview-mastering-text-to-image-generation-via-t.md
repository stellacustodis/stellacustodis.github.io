---
title: "CogView: Mastering Text-to-Image Generation via Transformers"
seo_title: "CogView 논문 리뷰: Transformer로 텍스트에서 이미지 만들기"
date: 2026-11-30 03:08:01 +0900
permalink: /posts/cogview-mastering-text-to-image-generation-via-t/
categories:
  - AI
  - Paper Review
tags: [paper-review, text-to-image, vq-vae, autoregressive, transformer, mixed-precision]
description: "CogView는 중국어 설명과 이산 이미지 코드를 하나의 자기회귀 트랜스포머로 학습한다. 가우시안 블러를 적용한 MS COCO 평가에서 비교 모델 중 가장 낮은 FID를 기록했다."
related: [auto-encoding-variational-bayes, vqgan, autoregressive-models-in-vision-a-survey]
paper:
  authors: "Ming Ding, Zhuoyi Yang, Wenyi Hong, Wendi Zheng, Chang Zhou, Da Yin, Junyang Lin, Xu Zou, Zhou Shao, Hongxia Yang, Jie Tang"
  venue: "NeurIPS 2021"
  presentation: "Poster"
  institutions: ["Tsinghua University", "BAAI"]
  code: "https://github.com/THUDM/CogView"
---

## 픽셀 채널에서 이산 이미지 격자로

CogView는 중국어 문장 뒤에 붙을 이미지 토큰을 예측하는 40억 파라미터 트랜스포머([Transformer](/posts/attention-is-all-you-need/))다. 벡터 양자화 변분 오토인코더(vector-quantized variational autoencoder, [VQ-VAE](/posts/neural-discrete-representation-learning/))로 이미지를 이산 격자로 압축하고, 텍스트와 이미지 코드를 하나의 시퀀스로 학습한다. 압축하면 예측할 토큰 수가 줄고, 복원 이미지에는 흐림이 남는다. 논문은 대규모 FP16 학습에서 발생한 오버플로를 연산 순서와 잔차 분기 정규화로 줄이고, 사전학습 모델을 초해상도와 후보 재순위에 활용한다.

StackGAN은 밑그림과 세부 묘사를 나누고, AttnGAN은 단어별 어텐션(attention)을 이미지의 부분 영역에 연결했다. 논문은 이런 생성적 적대 신경망(generative adversarial network, [GAN](/posts/generative-adversarial-nets/))이 새처럼 범위가 좁은 데이터에서는 합리적인 결과를 내지만, MS COCO처럼 여러 사물과 관계가 섞인 장면에서는 합성에 어려움을 겪는다고 설명한다. PixelCNN과 Image Transformer 같은 자기회귀(autoregressive) 모델은 이미지의 확률 분포를 픽셀의 색상 채널 단위로 분해한다. 이 단위를 그대로 쓰면 해상도가 오를수록 시퀀스가 길어진다. 논문이 예로 든 ImageGPT의 ImageNet 사전학습 최대 해상도는 $96\times96$이었다.

VQ-VAE는 이미지의 공간 배열을 보존하는 작은 이산 격자를 먼저 학습하고, 그 위에서 생성 모델이 작동하게 한다. CogView와 DALL-E는 이 계보에서 텍스트 토큰과 이산 이미지 토큰을 하나의 자기회귀 모델로 학습하는 설계를 독립적으로 제안했다.

## 점질량 사후분포와 이미지 코드 예측 손실

데이터는 독립이고 동일한 분포에서 뽑은 $N$개의 이미지·설명 쌍 $(x_i,t_i)$로 이루어진다. 생성 모델은 텍스트 $t_i$를 $p(t_i;\theta)$에서, 잠재 격자 $z_i$를 $p(z_i\mid t_i;\theta)$에서, 이미지 $x_i$를 $p(x_i\mid z_i;\psi)$에서 생성한다고 가정한다. $\theta$는 텍스트와 잠재 격자의 분포를 맡고, $\psi$는 이미지 디코더의 파라미터다. 학습 중 인코더는 이미지 $x_i$에서 잠재 격자를 얻기 위한 변분분포 $q(\mathbf z\mid x_i;\phi)$를 만든다. 원문 표기에 따라 확률변수는 $\mathbf z$처럼 굵게, 개별 실현값은 $z_i$처럼 일반 글꼴로 쓴다.

식 (1)은 데이터의 결합 로그 가능도를 텍스트의 로그 가능도와 텍스트가 주어졌을 때 이미지의 조건부 로그 가능도로 나눈다.

$$
\log p(\mathbf X,\mathbf T;\theta,\psi)
=
\sum_{i=1}^{N}\log p(t_i;\theta)
+
\sum_{i=1}^{N}\log p(x_i\mid t_i;\theta,\psi).
$$

조건부 이미지 가능도는 관측하지 않은 잠재 격자에 대해 합산한 값이다. 논문은 이 항에 증거 하한(evidence lower bound, ELBO)을 적용한다. 복원 손실을 $\mathcal R_i=\mathbb E_{z\sim q(\mathbf z\mid x_i;\phi)}[-\log p(x_i\mid z;\psi)]$로 두면 식 (2)는 다음과 같다.

$$
\log p(\mathbf X,\mathbf T;\theta,\psi)
\geq
-\sum_{i=1}^{N}
\left[
-\log p(t_i;\theta)
+
\mathcal R_i
+
\mathrm{KL}\!\left(
q(\mathbf z\mid x_i;\phi)\,\|\,p(\mathbf z\mid t_i;\theta)
\right)
\right].
$$

괄호 안의 첫 항은 관측한 설명의 음의 로그 가능도(negative log-likelihood, NLL)다. 복원 항은 이미지에서 얻은 코드를 디코딩했을 때 원본을 얼마나 잘 설명하는지 측정한다. KL 항은 이미지에서 얻은 코드 분포와 텍스트만 주어졌을 때의 코드 분포가 얼마나 다른지 측정한다. 베이즈 규칙을 대입하면 표본별 조건부 로그 가능도에서 그 하한을 뺀 값은 $q(\mathbf z\mid x_i;\phi)$에서 생성 모델의 사후분포 $p(\mathbf z\mid x_i,t_i;\theta,\psi)$로 향하는 KL 발산이다. 이 차이는 음수가 될 수 없으므로 우변이 하한이 된다.

CogView는 코드북 크기 $|V|$와 공간 격자 크기 $h\times w$에 대해 $\mathbf z\in\{0,\ldots,|V|-1\}^{h\times w}$로 두고, 이미지마다 $z_i=\arg\max_{\mathbf z}q(\mathbf z\mid x_i;\phi)$ 하나를 택한다. 이 점질량 분포에서는 $z_i$에서만 확률이 1이므로 $\log q(z_i\mid x_i;\phi)=\log 1=0$이다. 따라서 식 (2)의 KL에는 텍스트 조건부 코드 NLL인 $-\log p(z_i\mid t_i;\theta)$만 남는다. 식 (3)은 이 경우의 하한이다.

$$
-\sum_{i=1}^{N}
\left[
\mathcal R_i
-\log p(t_i;\theta)
-\log p(z_i\mid t_i;\theta)
\right].
$$

먼저 인코더와 디코더를 이미지 복원에 맞춰 학습한다. 이후 이미지 토크나이저를 고정하고 단일 GPT로 텍스트와 그 뒤에 오는 이미지 코드의 두 NLL을 최소화한다. 이 순서에서는 인코더가 고정 사전분포 쪽으로 끌리면서 생길 수 있는 사후 붕괴(posterior collapse)를 피한다. 이미지마다 달라지는 코드의 분포를 텍스트에 조건부로 학습하는 일은 GPT가 맡는다.

## 이미지 코드 1,024개를 문장 뒤에 붙이는 방법

이미지 인코더는 $H\times W\times3$ 입력을 $h\times w\times d$ 특징으로 바꾼다. 앞의 두 축은 공간 위치이며, 세 번째 축은 각 위치의 특징 벡터다. 양자화는 이 벡터를 코드북의 임베딩 하나에 대응시켜 $h\times w$개의 정수 인덱스를 만든다. CogView는 $256\times256$ 이미지를 $32\times32$ 격자로 압축하고, 코드북에는 256차원 임베딩 8,192개를 둔다. 디코더에는 정수 인덱스로 찾아낸 임베딩을 공간 격자에 맞춰 넣는다.

논문은 최근접 임베딩을 선택하고 직통 추정기(straight-through estimator)로 기울기를 전달하는 방식, 검벨 샘플링(Gumbel sampling)과 직통 추정기를 결합한 방식, 최근접 임베딩에 배정된 특징 벡터의 이동평균으로 코드북을 갱신하는 방식, 최근접 임베딩을 쓰면서 초기화 뒤 코드북을 고정하는 방식을 비교했다. 아키텍처·데이터·시드를 맞춘 실험에서 네 방식의 $L_2$ 손실은 비슷한 수준으로 수렴했다. 사전학습에는 이동평균 방식으로 학습한 토크나이저를 사용했다.

텍스트에는 중국어 말뭉치로 학습한 SentencePiece 토큰 50,000개를 사용한다. 텍스트와 평탄화한 이미지 코드를 `[ROI1]`, `[BASE]`, `[BOI1]`, `[EOI1]` 경계 토큰과 함께 이어 붙인 뒤 자르거나 패딩해 길이 1,088의 시퀀스를 만든다. 48층, 은닉 크기 2,560, 어텐션 헤드 40개의 단방향 트랜스포머가 왼쪽에서 오른쪽으로 다음 토큰을 예측한다. 텍스트 토큰과 이미지 토큰에 같은 손실 가중치를 적용한다.

![텍스트 토크나이저와 이산 이미지 오토인코더의 출력을 잇는 CogView 구조](/assets/img/posts/cogview-mastering-text-to-image-generation-via-t/figure3.png){: w="700" }
_그림 3. 텍스트 토큰 뒤에 평탄화한 이미지 코드를 두고 하나의 트랜스포머에 입력한다._

생성할 때는 첫 이미지 코드 앞까지의 접두열을 고정한다. 학습 때 격자를 펼친 순서를 디코딩까지 유지해야 코드가 원래의 공간 위치에 놓인다.

```text
prefix ← [ROI1] + 텍스트 토큰 + [BASE] + [BOI1]
codes ← 빈 시퀀스
h × w개의 코드가 채워질 때까지
    prefix와 codes에 조건부로 다음 이미지 코드를 생성해 codes에 추가
codes를 공간 격자로 되돌리고 코드북 임베딩을 조회해 디코딩
```

소규모 비교에서 텍스트의 손실 가중치를 0으로 두자 모델은 입력 문장과 무관한 이미지를 생성했다. 저자들은 텍스트 예측 과정에서 은닉층이 학습한 정보가 이후 이미지 토큰 예측에 쓰인다고 가설을 제시했다. 전체 사전학습에는 중국어 텍스트·이미지 쌍 3,000만 개를 사용했다. V100 32GB GPU 512개에서 배치당 6,144개 시퀀스로 144,000스텝을 학습했다. Adam의 최대 학습률은 $3\times10^{-4}$이며, 처음 2%의 스텝에서 학습률을 올린 뒤 코사인 감쇠를 적용했다. 저자들은 사전학습을 가속하고 메모리 사용량을 줄이기 위해 세 영역 희소 어텐션(three-region sparse attention)도 설계했다.

## FP16에서 어텐션 점곱과 잔차 분기의 폭주를 막는 위치

일반적인 사전 정규화(Pre-LN) 구조로 40억 파라미터 모델을 FP16에서 학습했을 때 1,000스텝 이내에 손실이 NaN이 됐다. 저자들이 찾은 오버플로(overflow) 병목은 마지막 층 정규화(LayerNorm)와 어텐션 점수 계산이다. 정밀도 병목 완화(Precision Bottleneck Relaxation, PB-Relax)는 두 연산에서 값이 커지기 전에 입력의 스케일을 낮춘다.

마지막 층 정규화의 입력은 깊은 층에서 $10^4$에서 $10^5$ 규모까지 커져 분산 계산에서 오버플로가 발생할 수 있다. 논문은 정규화에 들어가기 전에 입력을 그 최댓값으로 나눈다. 논문에 제시된 정규화 항에서 입력을 같은 양의 상수로 나누면 중심화한 분자와 표준편차에 해당하는 분모가 같은 비율로 작아진다. 이를 이용하면 분산을 구하기 전에 값의 크기를 줄일 수 있다. 큰 고정 상수로 나누면 학습 초기에 언더플로(underflow)가 생길 수 있어 입력마다 스케일을 정한다.

어텐션에서 $Q$와 $K$는 질의와 키이고, $d$는 점곱을 정규화하는 차원이다. 점곱을 먼저 계산하면 $\sqrt d$로 나누기 전에 중간 결과가 FP16의 범위를 넘을 수 있다. 식 (4)는 점곱 전에 $Q$를 $\alpha\sqrt d$로 나누고, 점수에서 최댓값을 뺀 뒤 $\alpha$를 곱한다. 논문은 $\alpha=32$를 예로 든다.

$$
\operatorname{softmax}\!\left(\frac{Q^\top K}{\sqrt d}\right)
=
\operatorname{softmax}\!\left(
\left[
\frac{Q^\top}{\alpha\sqrt d}K
-
\max\!\left(\frac{Q^\top}{\alpha\sqrt d}K\right)
\right]\alpha
\right).
$$

우변에서 $\alpha$를 괄호 안으로 분배하면 원래 점수에서 공통 상수를 뺀 형태가 된다. 함께 정규화하는 점수에 같은 상수를 빼면 지수의 공통 인자가 소프트맥스의 분자와 분모에서 상쇄된다. 헤드별 점수의 스케일 차이가 커서 최댓값은 적어도 헤드별로 계산한다.

샌드위치 층 정규화(Sandwich LayerNorm, Sandwich-LN)는 값이 층을 거치며 커지는 경로에 개입한다. 일부 은닉 차원의 큰 값이 잔차 분기에서 증폭된 채 주 경로에 합쳐지면, 다음 층이 다시 커진 값을 받는다. Sandwich-LN은 사전 정규화의 위치를 유지하면서 각 잔차 분기의 끝에도 정규화를 넣어 주 경로에 더할 출력의 스케일을 제한한다.

![층 정규화 배치와 두 안정화 기법의 수치 실험](/assets/img/posts/cogview-mastering-text-to-image-generation-via-t/figure4.png){: w="800" }
_그림 4. (a) Post-LN, Pre-LN, Sandwich-LN의 정규화 위치. (b) 소규모 실험에서 학습 단계에 따른 마지막 임베딩의 최댓값._

64층, 은닉 크기 1,024, 배치 크기 4인 소규모 실험에서 학습률을 0.1 또는 0.01로 설정해 값의 폭주를 재현했다. 그림 4(b)에서는 주 경로 또는 어텐션에서 오버플로가 발생한 다른 설정들과 달리, 학습률 0.01에서 Sandwich-LN과 PB-Relax를 함께 적용한 설정이 학습을 이어갔다.

저자들은 Sandwich-LN을 적용한 뒤 토큰 임베딩의 기울기가 다른 파라미터의 기울기보다 크다는 점에 주목했다. 임베딩 기울기를 0.1배로 줄이면 동적 손실 스케일을 더 높여 언더플로를 예방할 수 있었다. 구현에서는 원래 임베딩과 기울기 전파를 차단한 임베딩을 각각 0.1과 0.9의 비율로 더한다. 순전파에서 임베딩 값은 유지되고, 이 연산을 거치는 역전파에서는 기울기가 0.1배로 줄어든다.

두 안정화 기법은 40억 및 83억 파라미터 CogView 학습에 적용됐다. 논문에서 말하는 FP16 학습은 순전파와 역전파를 FP16으로 계산하고, 옵티마이저 상태와 마스터 가중치를 FP32로 유지하는 구성이다. 저자들은 100억 파라미터 언어 모델 GLM에서도 PB-Relax로 오버플로를 없앴다고 보고했다. CogView의 일부 은닉 상태에서는 텍스트와 이미지 토큰의 값 스케일이 달랐다. 데이터의 이질성이 불안정성의 근본 원인인지는 후속 과제로 남겼다.

## 중앙부를 보존하는 초해상도와 캡션 손실 재순위

$32\times32$ 토큰으로 압축한 이미지는 복원 과정에서 흐려진다. 토큰 격자 전체를 키우면 밀집 어텐션의 계산량과 메모리 사용량이 시퀀스 길이의 제곱에 따라 증가한다. CogView는 $16\times16$ 저해상도 토큰을 조건으로 $32\times32$ 고해상도 토큰을 생성하도록 미세조정한다. 생성 시에는 이 모델을 $32\times32$ 입력의 패치마다 적용해 $64\times64$ 토큰 격자와 $512\times512$ 픽셀 출력을 만든다.

학습 쌍은 약 200만 장에서 잘라낸 $256\times256$ 영역과 이를 $128\times128$로 축소한 이미지에서 얻는다. 텍스트와 저해상도 이미지 뒤에 고해상도 이미지를 붙이면 기존 위치 임베딩의 최대 인덱스 1,087을 넘는다. 논문은 고해상도 구간을 여는 `[ROI2]`에서 위치 인덱스를 0부터 다시 센다. 생성할 때는 중앙의 주요 부분을 한 영역 안에서 함께 처리할 수 있도록 슬라이딩 창의 순서를 정하고, 패치가 겹치는 위치에서는 먼저 생성한 토큰을 보존한다. 저자들은 이 순서가 행 우선 순회(raster scan)보다 중앙부의 형태를 잘 보존한다고 보고했다.

![CogView 초해상도의 슬라이딩 창 순서와 호랑이 생성 예시](/assets/img/posts/cogview-mastering-text-to-image-generation-via-t/figure5.jpg){: w="800" }
_그림 5. 왼쪽은 패치 생성 순서다. 오른쪽 호랑이 예시에서는 입이나 꼬리 같은 국소 구조가 초해상도 출력에 새로 나타난다._

후보 재순위에서는 학습 시퀀스의 순서를 뒤집어 이미지 토큰 뒤에 텍스트 토큰을 예측하도록 미세조정한다. 캡션 손실(Caption Loss, CapLoss)은 후보 이미지와 앞선 캡션 토큰을 조건으로 원래 캡션을 예측하는 토큰당 교차 엔트로피다. 같은 캡션에서 생성한 후보 중 이 손실이 가장 작은 이미지를 선택한다. 저자들은 기존 CogView를 미세조정하면 별도의 대조 학습(contrastive learning) 모델인 [CLIP](/posts/transferable-visual-models-from-natural-language/)을 새로 학습할 때보다 선택기를 마련하는 데 드는 자원을 줄일 수 있다고 설명한다. 추론 시에는 캡션마다 여러 후보를 생성하고 채점해야 한다. 캡션 생성 자체에 대한 별도 벤치마크 결과는 보고하지 않았다.

논문은 각 미세조정 작업을 단일 DGX-2에서 하루 안에 완료할 수 있었다고 보고한다. 화풍 학습에서는 중국 전통 회화, 유화, 스케치, 만화에 각각 1,000장씩 사용해 사전학습 모델을 따로 미세조정했다. 학습 캡션은 화풍을 가리키는 공통 문구이고, 생성 시에는 여기에 그릴 사물을 지정한다.

패션 디자인에는 별도의 도메인 설정을 사용했다. 약 1,000만 개의 패션 이미지·캡션 쌍으로 30억 파라미터 모델을 학습하고, $50\times50$ [VQGAN](/posts/vqgan/) 토큰을 $800\times800$ 픽셀로 디코딩했다. 저자들은 세 영역 희소 어텐션을 이런 고해상도 생성에도 활용해 속도를 높일 수 있다고 설명한다.

## MS COCO에서는 가우시안 필터 반경에 따라 FID 순위가 바뀐다

기계 평가는 사전학습에 포함되지 않은 MS COCO에서 뽑은 캡션 30,000개를 사용했다. CogView에는 중국어로 기계 번역한 캡션을 입력했다. 초해상도를 적용하지 않은 후보 60개 중 CapLoss가 가장 낮은 이미지를 선택하고 대비를 1.5배 높였다. DALL-E의 평가에서는 캡션당 후보 512개 중 CLIP으로 이미지를 선택했다. CapLoss는 이미지 5,000개의 부분집합에서 평가했다. 표 1의 DALL-E와 GAN 계열 FID·IS 비교값은 저자들이 각 방법의 논문 그림에서 가져온 값이다.

FID-$k$는 실측 이미지와 생성 이미지 양쪽에 반경 $k$의 가우시안 필터를 적용해 계산한 프레셰 인셉션 거리(Fréchet Inception Distance, FID)다. FID-0은 블러 없이 측정한 값이다. FID와 CapLoss는 낮을수록, 인셉션 점수(Inception Score, IS)는 높을수록 좋다.

| 모델 | FID-0 | FID-1 | FID-2 | FID-4 | FID-8 | IS | CapLoss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AttnGAN | 35.2 | 44.0 | 72.0 | 108.0 | 100.0 | 23.3 | 3.01 |
| DM-GAN | **26.5** | 39.0 | 73.0 | 119.0 | 112.3 | **32.2** | 2.87 |
| DF-GAN | **26.5** | 33.8 | 55.9 | 91.0 | 97.0 | 18.7 | 3.09 |
| DALL-E | 27.5 | 28.0 | 45.5 | 83.5 | 85.0 | 17.9 | — |
| CogView | 27.1 | **19.4** | **13.9** | **19.4** | **23.6** | 18.2 | **2.43** |

CogView는 표에 제시된 네 가지 블러 조건에서 가장 낮은 FID를 기록했다. 반경 2에서는 13.9로 DALL-E의 45.5보다 낮았다. 블러 없이 측정했을 때는 DM-GAN과 DF-GAN이 26.5로 공동 최저였고, CogView의 27.1은 DALL-E의 27.5에 가까웠다. 저자들은 두 트랜스포머 사이의 FID 차이를 설명할 수 있는 요인으로 학습 안정성, 사전학습 데이터의 이미지 유형, 후보 선택 방식을 제시했다.

그림 9에서 CogView에 CapLoss 재순위를 적용한 경우, 후보 수가 늘수록 FID-0이 낮아졌다. 후보 60개에서 두 선택기를 비교하면 CapLoss로 선택한 쪽의 FID-0이 더 낮았고, CLIP으로 선택한 쪽의 IS가 더 높았다.

![후보 수에 따른 CogView와 DALL-E의 IS 및 FID-0 곡선](/assets/img/posts/cogview-mastering-text-to-image-generation-via-t/figure9.png){: w="800" }
_그림 9. CogView의 CapLoss·CLIP 재순위와 DALL-E의 CLIP 재순위를 비교한다. 왼쪽은 IS, 오른쪽은 FID-0이다._

## 사람 선호도와 초해상도 이미지의 선명도

사람 평가에서는 2,950개 비교 그룹을 구성했다. 복원 정답은 실측 이미지를 CogView 토크나이저로 인코딩하고 다시 디코딩해 얻었다. 그림 10(a)에서 초해상도 CogView가 최선으로 선택된 비율은 37.02%로, 비교 대상인 AttnGAN, DM-GAN, DF-GAN의 선택 비율을 크게 앞섰다. 복원 정답의 선택 비율은 59.53%였다.

그림 10(b)·(c)에서는 초해상도를 적용한 CogView가 기본형보다 종합 점수와 선명도, 질감, 캡션 관련성에서 모두 높은 점수를 받았다. 선명도는 기본형 3.03점에서 초해상도형 3.30점으로 올랐다. 복원 정답의 선명도 점수는 3.27점이었다.

![최선 선택 비율, 종합 점수, 세 가지 세부 점수를 보여 주는 사람 평가](/assets/img/posts/cogview-mastering-text-to-image-generation-via-t/figure10.png){: w="800" }
_그림 10. (a) GAN 세 모델, 초해상도 CogView, 복원 정답의 최선 선택 비율. (b)·(c)에는 기본 CogView도 포함해 종합 점수와 항목별 점수를 비교한다._

DM-GAN은 기계 평가에서 가장 높은 IS와 공동 최저 FID-0을 기록했지만, 사람 평가의 최선 선택 비율은 0.81%로 가장 낮았다. 분포 수준의 지표와 개별 캡션·이미지 쌍에 대한 평가가 엇갈린 사례다. 저자들은 이미지와 캡션의 대응을 측정하는 CapLoss가 이 실험의 사람 평가 종합 점수와 더 잘 부합한다고 설명했다.

기본 생성은 이미지 코드를 하나씩 예측하기 때문에 느리다. VQ-VAE 압축으로 복원에 남는 흐림을 보완하려면 기본 생성 뒤에 패치별 초해상도 예측이 추가된다. 저자들은 제어 가능한 이미지 생성이 허위 정보에 악용될 수 있다는 점과 사람을 생성할 때 나타나는 공정성 문제도 지적했다. 공정성 대응으로는 입력의 단어를 치환하는 방법을 소개했다.
