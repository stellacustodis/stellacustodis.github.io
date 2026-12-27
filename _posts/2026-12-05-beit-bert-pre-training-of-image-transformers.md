---
title: "BEiT: BERT Pre-Training of Image Transformers"
seo_title: "BEiT 논문 리뷰: 마스크 이미지 모델링으로 ViT 사전학습하기"
date: 2026-12-05 10:00:00 +0900
permalink: /posts/beit-bert-pre-training-of-image-transformers/
categories:
  - AI
  - Paper Review
tags: [paper-review, vision-transformer, self-supervised-learning, masked-image-modeling, discrete-vae]
description: "BEiT는 dVAE 토크나이저가 만든 시각 토큰을 가려진 패치 위치에서 예측하는 마스크 이미지 모델링으로 ViT를 사전학습한다. 블록 마스크와 ELBO 해석, ImageNet-1K·ADE20K 결과, 제거 실험과 선형 평가 결과를 정리한다."
related: [auto-encoding-variational-bayes, maskgit-masked-generative-image-transformer]
paper:
  authors: "Hangbo Bao, Li Dong, Songhao Piao, Furu Wei"
  venue: "ICLR 2022"
  presentation: "Oral"
  institutions: ["Harbin Institute of Technology", "Microsoft Research"]
  notable_authors: ["Furu Wei"]
  code: "https://github.com/microsoft/unilm"
---

## 픽셀 패치에 이산 예측 표적을 붙이는 이유

BEiT(Bidirectional Encoder representation from Image Transformers)는 이미지 일부를 가린 뒤 그 위치의 시각 토큰(visual token)을 예측하도록 비전 트랜스포머(Vision Transformer, ViT)를 사전학습한다. 논문은 이 과제를 마스크 이미지 모델링(masked image modeling, MIM)이라 부르고, 사전학습한 인코더 위에 과제 층을 붙여 이미지 분류와 의미 분할에 미세조정한다.

BERT에서는 가려진 위치의 정답을 기존 어휘에서 고를 수 있다. ViT의 입력 단위인 이미지 패치는 픽셀값의 배열이므로, 소프트맥스 분류기로 고를 미리 정해진 어휘가 없다. 가려진 패치의 픽셀값을 직접 회귀할 수도 있지만, 저자들은 이런 픽셀 복원 목적이 단거리 의존성과 고주파 세부를 학습하는 데 모델 용량을 낭비하게 한다고 지적한다.

iGPT는 RGB 픽셀을 군집화해 얻은 토큰을 입력과 예측에 모두 사용한다. ViT의 선행 마스크 패치 예측 실험에서는 가려진 패치의 평균 색을 3비트로 표현해 예측했다. BEiT는 픽셀 패치를 인코더 입력으로 유지하고, 이미지 재구성으로 학습한 코드북(codebook)의 ID를 예측 표적으로 삼는다.

원본 이미지 $x\in\mathbb{R}^{H\times W\times C}$에서 $H,W$는 높이와 너비, $C$는 채널 수다. 한 변이 $P$인 패치로 나누면 $N=HW/P^2$개가 생긴다. 각 패치를 펼치면 $N\times(P^2C)$ 배열을 얻는다. 논문의 $224\times224$ 입력과 $16\times16$ 패치 설정에서는 패치와 시각 토큰이 각각 $14\times14$ 격자를 이룬다. 패치 위치 $i$에 대응하는 코드 ID $z_i$는 어휘 $\mathcal V=\{1,\ldots,8192\}$의 원소다.

이 코드북은 이산 변분 오토인코더(discrete variational autoencoder, dVAE)에서 얻는다. 토크나이저 $q_\phi(z\mid x)$는 원본 이미지에서 코드 격자 $z$의 분포를 구하고, 디코더 $p_\psi(x\mid z)$는 그 코드로 이미지를 복원한다. 코드가 이산값이라 그대로는 미분할 수 없으므로, dVAE 학습에는 검벨 소프트맥스(Gumbel-softmax) 완화를 쓴다.

본 실험은 DALL-E의 공개 토크나이저를 그대로 사용한다. 부록 C에서는 어휘 크기를 8,192개로 유지하고 ImageNet-1K에서 레이블 없이 학습한 토크나이저를 같은 300에폭 BEiT 설정에 넣었다. 정규화된 RGB의 평균 절대 재구성 오차는 공개 토크나이저에서 0.0856, 재구현에서 0.0880이었다. ImageNet-1K 미세조정의 top-1 정확도는 각각 82.86%와 82.70%였다.

## 블록 마스크와 가려진 위치의 코드 분류

마스크 위치 집합 $\mathcal M$은 패치 격자 위에서 직사각형 블록을 여러 번 뽑아 합집합으로 만든다. 겹친 위치는 한 번만 센다. 2.3절의 Algorithm 1은 반복마다 블록 크기 $s$를 16과 남은 목표량 $0.4N-|\mathcal M|$ 사이에서 뽑고, 종횡비 $r$을 $0.3$과 $1/0.3$ 사이에서 뽑아 블록 높이 $a=\sqrt{s\cdot r}$와 너비 $b=\sqrt{s/r}$를 정한다. 블록의 왼쪽 위 좌표를 격자 안에서 무작위로 고르고, $|\mathcal M|>0.4N$이 되면 반복을 멈춘다. 마스킹 비율은 약 40%이며, 2.5절의 사전학습 설정은 196개 패치 중 최대 75개를 가린다고 적는다.

$N=196$에 Algorithm 1을 그대로 적용하면 $0.4N=78.4$이므로 79개 이상에서 반복이 멈추고, 2.5절의 최대 75개와 어긋난다. 남은 목표량이 16보다 작아졌을 때 $s$를 어떻게 뽑는지, $a$와 $b$를 정수로 어떻게 맞추는지도 의사코드에 나와 있지 않다. 재현할 때는 정확한 마스크 개수와 경계 처리를 공개 구현에서 확인해야 한다.

가려진 위치의 패치 임베딩은 공통 학습 벡터 $e_{\mathrm{[M]}}\in\mathbb{R}^D$로 치환한다. $D$는 인코더의 은닉 차원이다. 패치 임베딩에는 학습 가능한 1차원 위치 임베딩을 더하고, 시퀀스 맨 앞에는 특수 토큰 `[S]`를 붙인다. 정답 코드는 가리기 전 원본 이미지에서 계산한다.

![원본 이미지에서 패치 입력과 시각 토큰 표적을 만들고 가려진 위치에서 코드를 예측하는 구조](/assets/img/posts/beit-bert-pre-training-of-image-transformers/figure1.jpg){: w="700" }
_그림 1. BEiT 사전학습 개요. 원본 이미지는 토크나이저를 거쳐 시각 토큰 표적이 되고, 블록 마스크를 적용한 패치는 인코더 입력이 된다. 점선 상자의 디코더는 사전학습 중에는 쓰이지 않으며, 격자는 4×4로 단순화한 예시다._

마스킹된 입력을 $x^{\mathcal M}$, 인코더의 마지막 층에서 패치 위치 $i$의 벡터를 $h_i^L\in\mathbb R^D$라 하자. 분류 헤드는 $W_ch_i^L+b_c$로 그 위치의 코드별 로짓을 계산한다. $W_c\in\mathbb R^{|\mathcal V|\times D}$는 은닉 벡터를 어휘 크기로 투영하고, $b_c\in\mathbb R^{|\mathcal V|}$는 코드마다 편향을 더한다. 소프트맥스는 각 위치에서 어휘 축을 정규화한다. 식 (1)의 $p_{\mathrm{MIM}}(z_i\mid x^{\mathcal M})$는 그 위치의 분포에서 정답 코드 $z_i$에 배정한 확률이다.

$$
\max \sum_{x\in\mathcal D}\mathbb E_{\mathcal M}
\left[\sum_{i\in\mathcal M}\log p_{\mathrm{MIM}}(z_i\mid x^{\mathcal M})\right]
\tag{1}
$$

$\mathcal D$는 사전학습 이미지 집합이고, 마스크 위치 $\mathcal M$은 무작위로 뽑히므로 기대값은 마스크 분포에 대해 취한다. 보이는 패치는 인코더의 문맥으로만 쓰이고, 분류 손실은 가려진 위치의 정답 코드에 대해서만 계산한다. 한 이미지와 한 마스크에 대한 손실 계산은 다음과 같다.

```text
target_ids = 고정된 토크나이저가 원본 이미지에서 고른 코드를 패치 순서로 펼친 값
mask = 패치 격자에서 블록 단위로 뽑은 위치 집합

patch_embeddings = 원본 패치를 펼쳐 선형 투영한 값    # [N, D]
patch_embeddings[mask] = 학습 가능한 마스크 임베딩
patch_states = 위치 정보와 [S]를 포함해 인코딩한 뒤 패치 위치의 출력만 취함

loss = 0
for i in mask:
    logits = 시각 토큰 분류 헤드(patch_states[i])     # [|V|]
    loss -= 어휘 축의 log_softmax(logits)[target_ids[i]]
```

패치와 코드 격자를 펼치는 순서가 다르면 배열 길이가 같아도 각 위치에 다른 정답이 붙는다. `[S]`를 포함한 인코더 출력의 인덱스를 그대로 코드 격자에 적용해도 위치가 한 칸씩 어긋난다.

## 점질량 근사에서 음의 KL 항이 정답 코드의 로그확률이 되는 과정

논문은 BEiT 사전학습을 [변분 오토인코더(VAE)](/posts/auto-encoding-variational-bayes/) 학습으로 해석하고, 원본 이미지 $x$와 그 마스킹 버전 $\tilde x$ 사이의 조건부 로그우도 $\log p(x\mid\tilde x)$에 대한 증거 하한(evidence lower bound, ELBO)을 세운다. 식 (2)와 (3)의 $z$는 이미지 전체의 코드 격자이고, $p_\theta(z\mid\tilde x)$는 마스킹 입력에서 그 격자를 예측하는 조건부 사전분포다. 아래 식에서는 식 (1)의 패치 첨자 $i$와 겹치지 않도록 원문의 표본 첨자를 생략했다.

$$
\begin{aligned}
\sum_{(x,\tilde x)\in\mathcal D}\log p(x\mid\tilde x)
\geq
\sum_{(x,\tilde x)\in\mathcal D}
\Bigl(&\mathbb E_{z\sim q_\phi(\cdot\mid x)}
       [\log p_\psi(x\mid z)]\\
      &-D_{\mathrm{KL}}[q_\phi(z\mid x),p_\theta(z\mid\tilde x)]
\Bigr).
\end{aligned}
\tag{2}
$$

우변의 재구성 항은 코드가 원본 이미지를 복원하는 데 필요한 정보를 담도록 한다. 음의 KL 항을 최대화하면 마스킹 입력을 본 예측기의 분포가 원본 이미지를 본 토크나이저의 분포에 가까워진다. 두 항 가운데 예측기 파라미터 $\theta$에 의존하는 것은 KL 항이다.

첫 단계에서는 균등 사전분포를 두고 dVAE를 학습한다. 두 번째 단계에서는 $q_\phi$와 $p_\psi$를 고정하고, 토크나이저에서 가장 가능성이 높은 코드 격자 $\hat z=\arg\max_z q_\phi(z\mid x)$를 예측 표적으로 쓴다. 식 (2)의 KL 항에서 $q_\phi$를 $\hat z$에 확률 1을 주는 점질량으로 바꾸면 KL 합에는 $1\cdot(\log 1-\log p_\theta(\hat z\mid\tilde x))$만 남는다. ELBO의 음의 부호를 적용하면 $\log p_\theta(\hat z\mid\tilde x)$가 된다. 이 근사에서는 다른 코드 격자에 배정된 토크나이저 확률이 예측 표적에서 빠진다.

$$
\sum_{(x,\tilde x)\in\mathcal D}
\left(
\mathbb E_{z\sim q_\phi(\cdot\mid x)}[\log p_\psi(x\mid z)]
+\log p_\theta(\hat z\mid\tilde x)
\right)
\tag{3}
$$

식 (3)의 첫 항은 점질량이 아니라 원래 토크나이저 분포에 대한 재구성 기대값을 유지하며, 두 번째 단계에서는 $\theta$에 대해 상수다. 논문은 둘째 항 $\log p_\theta(\hat z\mid\tilde x)$를 BEiT의 사전학습 목적에 대응시킨다. 이 항은 코드 격자 전체에 대한 로그확률이지만 실제 학습 목적인 식 (1)은 가려진 위치의 코드만 합산하며, 2.4절은 위치별 분해나 보이는 위치를 손실에서 빼는 단계를 따로 전개하지 않는다. 따라서 이 ELBO 해석은 식 (1)의 엄밀한 유도라기보다, 토크나이저 학습과 마스크 예측을 두 단계로 나눈 구성을 설명하는 틀에 가깝다.

## 사전학습 설정과 해상도·모델 크기를 바꾼 ImageNet-1K 비교

기본 사전학습은 약 120만 장으로 이루어진 ImageNet-1K 훈련 셋에서 레이블 없이 진행했다. Base는 12층, 은닉 차원 768, 어텐션 헤드 12개이며, Large는 24층, 은닉 차원 1,024, 헤드 16개다. 두 크기 모두 배치 크기 2,048로 800에폭(약 50만 스텝) 사전학습한다. 2.5절이 보고한 Base 모델 사전학습에는 32GB V100 GPU 16장으로 약 5일이 걸렸다.

저자들은 특히 대규모 사전학습에서 트랜스포머를 안정시키는 데 초기화가 중요하다고 본다. 모든 파라미터를 $[-0.02, 0.02]$ 같은 작은 범위에서 무작위로 초기화한 뒤, $l$번째 층에서 자기 어텐션 모듈과 피드포워드 네트워크의 출력 행렬, 즉 각 하위 층의 마지막 선형 투영을 $1/\sqrt{2l}$배로 재스케일한다. 깊은 층일수록 출력 행렬이 더 작은 값에서 출발한다. 규제로는 확률적 깊이(stochastic depth) 0.1을 적용하고 드롭아웃은 쓰지 않는다.

분류에서는 마지막 층의 패치 벡터를 평균 풀링(average pooling)해 선형 분류기에 넣고 인코더와 분류기를 함께 미세조정한다. 하이퍼파라미터는 대부분 DeiT를 따르되, 사전학습을 거쳤으므로 처음부터 학습할 때보다 에폭을 줄이고(ImageNet-1K에서 Base 100에폭, Large 50에폭) 층별 학습률 감쇠(layer-wise learning rate decay)와 함께 더 큰 학습률을 쓴다. BEiT의 $384\times384$ 결과는 $224\times224$에서 미세조정한 뒤 높은 해상도에서 10에폭을 추가한 것이다. $16\times16$ 패치 크기를 유지하므로 패치 위치 수는 $14\times14=196$에서 $24\times24=576$으로 늘어난다.

논문의 표 1은 각 학습 조건에서의 ImageNet-1K top-1 정확도다. 자기지도 사전학습 모델도 최종 분류 미세조정에서는 레이블을 사용한다.

| 모델 | 초기화 또는 사전학습 조건 | 파라미터 수 | 해상도 | Top-1 (%) |
|---|---|---:|---:|---:|
| ViT-B | 무작위 초기화 | 86M | 384×384 | 77.9 |
| ViT-L | 무작위 초기화 | 307M | 384×384 | 76.5 |
| DeiT-B | 무작위 초기화 | 86M | 224×224 | 81.8 |
| DeiT-B | 무작위 초기화 | 86M | 384×384 | 83.1 |
| ViT-B | ImageNet-22K 감독 | 86M | 384×384 | 84.0 |
| ViT-L | ImageNet-22K 감독 | 307M | 384×384 | 85.2 |
| iGPT-1.36B | ImageNet-1K 자기지도 | 1.36B | 224×224 | 66.5 |
| ViT-B-JFT300M | JFT-300M 마스크 패치 예측 | 86M | 384×384 | 79.9 |
| MoCo v3-B | ImageNet-1K 자기지도 | 86M | 224×224 | 83.2 |
| MoCo v3-L | ImageNet-1K 자기지도 | 307M | 224×224 | 84.1 |
| DINO-B | ImageNet-1K 자기지도 | 86M | 224×224 | 82.8 |
| BEiT-B | ImageNet-1K 자기지도 | 86M | 224×224 | 83.2 |
| BEiT-B | ImageNet-1K 자기지도 | 86M | 384×384 | 84.6 |
| BEiT-L | ImageNet-1K 자기지도 | 307M | 224×224 | 85.2 |
| BEiT-L | ImageNet-1K 자기지도 | 307M | 384×384 | 86.3 |

$224\times224$의 Base 모델에서 BEiT와 MoCo v3는 83.2%로 같고, DINO는 82.8%다. $384\times384$에서는 레이블 없이 ImageNet-1K로만 사전학습한 BEiT가 ImageNet-22K로 감독 사전학습한 ViT보다 Base에서 0.6%p, Large에서 1.1%p 높았다. 같은 해상도에서 Base를 Large로 키울 때 BEiT는 1.7%p, 감독 사전학습 ViT는 1.2%p 올랐다. 무작위 초기화한 ViT는 오히려 Large가 Base보다 1.4%p 낮았고, 저자들은 이를 비전 트랜스포머가 많은 데이터를 요구한다는 근거로 든다.

ImageNet-1K 학습 곡선을 비교하면, 사전학습된 BEiT를 미세조정할 때가 DeiT를 무작위 초기화에서 학습할 때보다 훨씬 빨리 수렴하며 더 높은 정확도에 도달했고, 적은 에폭 안에 적정 수준의 정확도를 냈다.

## ADE20K 중간 미세조정과 블록 마스크 제거 실험

의미 분할(semantic segmentation)에는 SETR-PUP의 과제 층을 따라 사전학습 인코더 위에 전치 합성곱(deconvolution) 층 여러 개로 된 디코더를 붙이고 전체를 미세조정한다. 평가지표인 mIoU는 ADE20K의 150개 클래스에서 클래스별 교집합 대비 합집합 비율을 평균한 값이다. 기본 미세조정은 $512\times512$ 입력과 배치 크기 16으로 16만 스텝을 진행했고, 학습률 1e-3에 분류와 같은 방식의 층별 학습률 감쇠를 적용했다.

| 표 3의 사전학습·전이 조건 | ADE20K 단일 스케일 mIoU (%) |
|---|---:|
| ImageNet 감독 사전학습 | 45.3 |
| DINO | 44.1 |
| BEiT | 45.6 |
| BEiT → ImageNet 레이블로 중간 미세조정 → ADE20K | 47.7 |

자기지도 BEiT는 ImageNet 감독 사전학습 기준선보다 0.3%p 높았다. 같은 BEiT에서 ADE20K로 옮기기 전에 ImageNet 레이블로 중간 미세조정하자 mIoU가 2.1%p 올랐다.

표 4는 마스크 생성 방식과 예측 표적을 바꾼 제거 실험(ablation study)이다. 마지막 행을 제외한 사전학습은 300에폭이다.

| 사전학습 변형 | ImageNet-1K Top-1 (%) | ADE20K mIoU (%) |
|---|---:|---:|
| 기본 BEiT | 82.86 | 44.65 |
| 블록 마스크를 개별 위치 무작위 마스크로 교체 | 82.77 | 42.93 |
| 가린 위치의 시각 토큰 분류를 픽셀 회귀로 교체 | 81.04 | 41.38 |
| 픽셀 회귀와 개별 위치 무작위 마스크를 함께 사용 | 80.50 | 37.09 |
| 입력 마스크를 유지하고 모든 시각 토큰을 예측 | 82.59 | 40.93 |
| 입력 마스크 없이 모든 시각 토큰을 예측 | 81.67 | 36.73 |
| 기본 BEiT를 800에폭 사전학습 | 83.19 | 45.58 |

블록 마스크를 개별 위치 무작위 마스크로 바꾸면 ADE20K mIoU가 토큰 분류에서는 1.72%p, 픽셀 회귀에서는 4.29%p 떨어졌다. 저자들은 블록 마스크가 픽셀 회귀의 단거리 의존성 문제를 덜어 주기 때문에 픽셀 회귀 쪽에서 더 크게 작용한다고 해석한다. 예측 표적을 픽셀 회귀로 바꾼 변형은 블록 마스크를 유지해도 ImageNet-1K 정확도(81.04%)가 표 1의 $224\times224$ 무작위 초기화 DeiT-B(81.8%)보다 낮았다. 입력의 블록 마스크를 유지하면서 모든 위치의 토큰에 손실을 주면 두 지표 모두 기본 BEiT보다 낮아졌고, 사전학습을 800에폭으로 늘리면 두 지표 모두 올랐다.

## 마지막 층의 자기 어텐션과 동결 인코더의 선형 평가

저자들은 사전학습 데이터에 포함되지 않도록 MS COCO 이미지를 골라 기준점을 정하고, 마지막 층에서 기준 패치를 질의(query)로 삼아 다른 패치들의 키(key)와 내적한 자기 어텐션(self-attention) 점수를 시각화했다. 제시된 예시에서는 기준 패치를 바꾸면 높은 점수를 받는 위치가 달라지고, 그 위치들이 객체나 의미 영역에 모이는 패턴이 나타났다. 저자들은 사람이 만든 주석 없이 사전학습한 BEiT가 의미 영역을 구분한다는 근거로 이 결과를 제시한다.

![서로 다른 기준 패치를 질의로 사용한 BEiT 마지막 층의 자기 어텐션 지도](/assets/img/posts/beit-bert-pre-training-of-image-transformers/figure2.jpg){: w="700" }
_그림 2. MS COCO 이미지에서 화살표로 표시한 기준 패치별 마지막 층 자기 어텐션 지도._

인코더를 동결하고 선형 분류기만 학습하는 선형 평가(linear probing)에서는 결과가 크게 달랐다. iGPT를 따라 패치 은닉 상태를 평균 풀링하고 중간 층에 분류기를 붙였으며, BEiT의 정확도가 가장 높은 층은 Base의 9번째, Large의 14번째였다. ImageNet-1K에서 BEiT-B는 56.7%로 DINO-B(78.2%)와 MoCo v3-B(76.7%)보다 크게 낮았다. Base에서 Large로 키우면 BEiT는 73.5%로 16.8%p 올랐지만 MoCo v3는 77.6%로 0.9%p 오르는 데 그쳐 두 방법의 격차가 20.0%p에서 4.1%p로 줄었다. 저자들은 DINO와 MoCo v3가 사전학습 중 이미지 수준 특징을 전역 벡터로 집계하도록 학습하므로 선형 평가에 유리하고, 전체 미세조정에서는 이 격차가 사라진다고 설명한다.

## DINO 결합·CIFAR-100 전이와 BEiT+의 대규모 비교

부록 E에서 BEiT 단독과 BEiT+DINO 다중 과제 사전학습을 각각 300에폭 진행했을 때, ImageNet-1K 미세조정 정확도는 둘 다 82.9%였다. ADE20K 단일 스케일 SETR-PUP mIoU는 BEiT 단독 44.65%, 결합 모델 46.85%로 결합 쪽이 높았다(400에폭 DINO는 82.8%, 44.08%). 같은 배치 크기에서 BEiT 단독의 사전학습 처리량은 결합 모델의 4.2배였다. 저자들은 DINO가 자기증류(self-distillation)를 위해 트랜스포머 파라미터 사본 두 개를 두고 멀티 크롭(multi-crop) 증강을 쓴다는 점을 속도 차이의 이유로 든다.

부록 F의 CIFAR-100에서 처음부터 학습한 ViT는 48.5%(Chen et al., 2021에서 가져온 $384\times384$ 결과)에 그쳤고, $224\times224$ Base 설정에서 자기지도 사전학습한 BEiT는 90.1%였다. BEiT는 MoCo v3(87.1%)보다 높았지만 DINO(91.7%)보다는 낮았고, ImageNet-1K 레이블로 중간 미세조정을 추가하면 91.8%가 되었다.

대규모 비교에는 LayerScale과 상대 위치 편향(relative position bias)을 더한 BEiT+를 쓴다. 부록 A의 Base 모델 300에폭 사전학습 설정에서 두 변경을 함께 적용하자 기본 ViT 백본보다 ImageNet-1K 정확도가 0.36%p, UperNet을 붙인 ADE20K 단일 스케일 mIoU가 0.84%p 높았다. 저자들은 수십억 파라미터 규모에서는 기본 트랜스포머가 가장 안정적이었다는 경험적 관찰에 따라 초대형 모델에는 LayerScale을 쓰지 않는다고 밝혔다.

부록 B에서는 BEiT+를 ImageNet-22K로 150에폭 자기지도 사전학습하고, 같은 데이터의 레이블(약 1,400만 장)로 90에폭 중간 미세조정한 뒤 ImageNet-1K에서 미세조정해 평가했다. BEiT-L+(307M)는 $384\times384$에서 top-1 88.4%로, 레이블이 약 214배 많은 JFT-3B(30억 장)로 감독 사전학습한 같은 크기 ViT-L의 88.5%와 거의 같았다.

ADE20K에서는 Swin을 따라 UperNet 과제 층과 $640\times640$ 평가를 썼다. ImageNet-22K로 학습한 BEiT-L+의 단일 스케일 mIoU는 56.7%로, ImageNet-22K 감독 사전학습 Swin-L의 52.1%보다 높았다. 사내 이미지 약 7천만 장을 ImageNet-22K 자리에 넣어 자기지도 사전학습과 중간 미세조정을 모두 진행한 BEiT-L+는 ImageNet-1K $512\times512$에서 top-1 89.5%, ADE20K 다중 스케일 평가에서 mIoU 58.4%를 기록했다.

결론에서 저자들은 데이터와 모델 크기를 더 키운 사전학습, 그리고 텍스트와 이미지에 비슷한 목적 함수와 공유 구조를 쓰는 멀티모달 사전학습을 후속 과제로 제시한다.
