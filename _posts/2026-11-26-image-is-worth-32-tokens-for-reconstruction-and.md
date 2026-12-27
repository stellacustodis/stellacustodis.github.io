---
title: "An Image is Worth 32 Tokens for Reconstruction and Generation"
seo_title: "TiTok 논문 리뷰: 이미지 한 장을 32개 토큰으로 표현하기"
date: 2026-11-26 02:41:07 +0900
permalink: /posts/image-is-worth-32-tokens-for-reconstruction-and/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-tokenization, vector-quantization, vision-transformer, masked-generation]
description: "TiTok은 이미지 패치 격자에서 잠재 시퀀스의 길이를 분리하는 1차원 토크나이저다. ImageNet-1K에서 잠재 길이와 토크나이저 크기가 복원 품질, 생성 품질, 처리량에 미치는 영향을 비교한다."
related: [vqgan, dit]
paper:
  authors: "Qihang Yu, Mark Weber, Xueqing Deng, Xiaohui Shen, Daniel Cremers, Liang-Chieh Chen"
  venue: "NeurIPS 2024"
  presentation: "Poster"
  institutions: ["ByteDance", "Technical University of Munich"]
  notable_authors: ["Daniel Cremers"]
  url: "https://yucornetto.github.io/projects/titok.html"
  code: "https://github.com/bytedance/1d-tokenizer"
---

## 패치 격자에서 분리한 잠재 슬롯

TiTok(Transformer-based 1-Dimensional Tokenizer)은 이미지 패치에서 정해진 수의 잠재 벡터를 추출하고, 벡터 양자화(vector quantization, VQ)로 이를 이산 토큰으로 바꾼다. ImageNet-1K의 $256\times256$ 실험에서 TiTok-L-32는 이미지당 32개 토큰으로 256개를 쓰는 MaskGIT-VQGAN과 비슷한 복원 FID(reconstruction FID, rFID)를 얻었다.

[VQ-VAE](/posts/neural-discrete-representation-learning/) 계열은 인코더로 이미지를 압축하고, 잠재 벡터를 코드북(codebook)의 항목으로 치환한 뒤, 디코더로 이미지를 복원한다. [VQGAN](/posts/vqgan/)은 여기에 적대적 학습을 도입했고, ViT-VQGAN은 오토인코더에 트랜스포머를 적용했다. 두 접근 모두 잠재 표현에 2차원 격자를 유지한다. 다운샘플링 배율이 $f=16$이면 $256\times256$ 이미지는 $16\times16$개의 잠재 위치를 갖는다. 이 구조에서는 인접 영역의 내용이 비슷해도 각 격자 위치에 토큰을 배정한다.

TiTok의 잠재 슬롯은 객체 검출의 객체 쿼리(object query)와 퍼시버 리샘플러(Perceiver Resampler)처럼 정해진 수의 슬롯에 이미지 정보를 모은다. 이미지 복원에 쓰이는 슬롯은 물체의 종류처럼 추상적인 정보와 함께 픽셀 배치와 세부 묘사에 필요한 정보도 담아야 한다.

입력 이미지 $\mathbf{I}\in\mathbb R^{H\times W\times3}$에서 $H$와 $W$는 높이와 너비다. 두 축을 각각 $f$로 나눈 격자의 위치 수를 $G=(H/f)(W/f)$로 둔다. 표준 VQ 인코더는 격자 표현 $\mathbf{Z}_{2D}\in\mathbb R^{(H/f)\times(W/f)\times D}$를 출력한다. 각 위치의 $D$차원 벡터 $z\in\mathbb R^D$에 대해, 양자화기는 $N$개의 벡터를 담은 코드북 $\mathbb C\in\mathbb R^{N\times D}$에서 유클리드 거리가 가장 짧은 항목을 찾는다.

$$
\operatorname{Quant}(z)=c_i,\qquad
i=\operatorname*{argmin}_{j\in\{1,\ldots,N\}}\lVert z-c_j\rVert_2.
\tag{1}
$$

이산 시퀀스에 저장되는 값은 인덱스 $i$이고, 디코더 계산에 들어가는 값은 이에 대응하는 벡터 $c_i$다. 격자의 각 위치에서 이 치환을 적용한 뒤 디코더 $\operatorname{Dec}$가 복원 이미지 $\hat{\mathbf{I}}$를 만든다.

$$
\hat{\mathbf{I}}=\operatorname{Dec}\bigl(\operatorname{Quant}(\mathbf{Z}_{2D})\bigr).
\tag{2}
$$

TiTok은 패치 임베딩을 시퀀스 $\mathbf{P}\in\mathbb R^{G\times D}$로 펼치고, $K$개의 잠재 슬롯 $\mathbf{L}\in\mathbb R^{K\times D}$를 이어 붙인다. 비전 트랜스포머([Vision Transformer](/posts/image-is-worth-16x16-words-transformers-for-imag/), ViT) 인코더는 결합된 시퀀스를 처리하고, 출력에서 잠재 슬롯에 해당하는 $K$개 벡터만 남긴다. 식 (3)의 $\oplus$는 토큰 축 연결을 뜻하며, $\operatorname{Enc}$ 표기는 이 출력 선택까지 포함한다.

$$
\mathbf{Z}_{1D}=\operatorname{Enc}(\mathbf{P}\oplus\mathbf{L}).
\tag{3}
$$

식 (3)을 토큰 수로 풀어보면, 인코더에는 $G+K$개 벡터가 들어가고 이미지 표현에는 $K$개가 남는다. 따라서 생성기가 다루는 길이 $K$를 패치 격자의 크기 $G$와 별도로 정할 수 있다. 기존 2차원 잠재를 시퀀스로 펼쳐도 각 벡터는 원래의 격자 위치에 대응한다.

복원 단계에서는 $\mathbf{Z}_{1D}$를 벡터별로 양자화한 뒤, 하나의 마스크 토큰을 $G$번 반복해 만든 시퀀스 $\mathbf{M}\in\mathbb R^{G\times D}$를 붙인다. 양자화된 슬롯은 이미지에서 가져온 정보를 담고, 마스크 시퀀스는 ViT 디코더에 출력 격자에 대응하는 자리를 제공한다.

$$
\hat{\mathbf{I}}=\operatorname{Dec}\bigl(\operatorname{Quant}(\mathbf{Z}_{1D})\oplus\mathbf{M}\bigr).
\tag{4}
$$

![TiTok의 이미지 복원, 생성, 1차원 토큰화 흐름](/assets/img/posts/image-is-worth-32-tokens-for-reconstruction-and/figure3.png){: w="800" }
_그림 3. TiTok 디코더는 양자화된 잠재 슬롯과 출력 격자 크기만큼의 마스크 토큰을 함께 처리한다._

## 프록시 코드 예열과 두 디코더의 미세조정

첫 학습 단계에서는 ImageNet으로 사전학습한 MaskGIT-VQGAN으로 이미지의 프록시 코드(proxy code)를 만든다. 논문이 설명한 $256\times256$ 예제에서 TiTok 디코더는 양자화된 잠재 벡터 32개와 마스크 토큰 256개를 받는다. 마스크 위치별 출력이 MaskGIT-VQGAN의 프록시 코드 256개를 예측하도록 교차 엔트로피(cross-entropy)로 학습한다. 이 단계에서 RGB 이미지를 복원할 때는 예측한 프록시 코드를 MaskGIT-VQGAN 디코더에 넘긴다.

두 번째 단계에서는 TiTok 인코더와 양자화기를 고정해 잠재 코드로의 매핑을 유지한다. 프록시 코드를 예측하는 TiTok 디코더와 이를 RGB로 바꾸는 MaskGIT-VQGAN 디코더를 연결해 함께 미세조정한다. 픽셀 공간의 복원 목표에 $L_2$ 손실, 지각 손실(perceptual loss), 적대적 손실을 사용한다.

예비 실험은 1,024개 항목의 코드북과 예열 단계만 사용했다. 본 실험은 코드북을 4,096개로 늘려 100만 반복(200에폭) 예열한 뒤 디코더를 50만 반복 미세조정했다. 논문 표 3a는 TiTok-L-32에 이 변경을 순서대로 적용한 결과다.

| TiTok-L-32의 누적 변경 | rFID ↓ |
|---|---:|
| 기준 설정 | 6.59 |
| 코드북 확대 | 5.85 |
| 예열을 100에서 200에폭으로 연장 | 5.48 |
| 디코더 미세조정 | 2.21 |

마지막 단계에서 rFID가 5.48에서 2.21로 낮아져 누적 비교에서 가장 큰 개선 폭을 보였다. 논문 표 3c는 잠재 표현과 학습 방식을 함께 살핀다.

| 학습 설정 | 토크나이저 | rFID ↓ |
|---|---|---:|
| 단일 단계 Taming-VQGAN 설정 | Taming-VQGAN (2D) | 7.94 |
| 단일 단계 Taming-VQGAN 설정 | TiTok-B-64 (2D) | 15.58 |
| 단일 단계 Taming-VQGAN 설정 | TiTok-B-64 | 5.15 |
| 프록시 코드를 사용한 두 단계 학습 | TiTok-B-64 | 1.70 |

단일 단계에서 TiTok-B-64의 2차원 변형은 같은 아키텍처에서 잠재 슬롯 자리에 패치 출력을 이미지 표현으로 사용한다. 두 TiTok-B-64 행의 단일 단계 비교는 압축된 표현에서 잠재 슬롯을 쓰는 효과를 보여주며, 두 단계 학습은 1차원 TiTok-B-64의 복원 점수를 더 낮췄다.

## MaskGIT가 채우는 $K$개의 잠재 위치

[MaskGIT](/posts/maskgit-masked-generative-image-transformer/)의 양방향 트랜스포머(bidirectional transformer)는 한 스텝에서 여러 마스크 위치의 코드 ID를 예측한다.

```text
학습
  각 이미지를 K개의 이산 코드 ID로 미리 변환한다
  각 학습 스텝에서 무작위 비율로 ID를 가리고, 가린 위치의 원래 ID를 예측하도록 학습한다

생성
  K개 위치를 모두 마스크로 초기화한다
  각 스텝에서 가려진 위치의 ID를 예측한다
  예측 신뢰도에 따라 코드 ID를 샘플링한 뒤 시퀀스를 갱신한다
  샘플링이 끝나면 완성된 ID 시퀀스를 디코딩한다
```

$256\times256$, $f=16$, $K=32$ 설정에서 MaskGIT가 채우는 위치는 32개다. 두 단계 학습 모델에서는 TiTok 디코더가 완성된 ID에 대응하는 코드 벡터 32개와 식 (4)의 공간 마스크 토큰 256개를 받아 프록시 코드를 예측한다. 이어서 MaskGIT-VQGAN 디코더가 이 출력을 RGB 이미지로 변환한다.

샘플링 스케줄은 단계마다 남길 마스크의 비율을 정한다. 논문 표 3b는 디코더 미세조정 전의 TiTok-L-32로 스케줄별 생성 FID(generation FID, gFID)를 비교한다.

| 마스킹 스케줄 | gFID ↓ |
|---|---:|
| 코사인 | 5.17 |
| arccos | 4.94 |
| 선형 | 4.95 |
| 제곱근 | 5.63 |

원래 MaskGIT의 비교에서는 코사인 스케줄이 우세했고, TiTok의 본 실험에서는 arccos를 채택했다. 저자들은 arccos와 선형 스케줄이 초기에 코사인보다 낮은 마스크 비율을 쓰는 점을 짧은 잠재 표현의 정보 밀도와 연결해 해석했다. arccos와 선형의 gFID 차이는 표의 보고값 기준 0.01이며, 논문 체크리스트는 오차 막대 미보고를 명시한다.

## 잠재 길이에 따른 복원·분류·생성 지표

ImageNet-1K $256\times256$ 예비 실험은 패치 크기 16에서 토크나이저를 S·B·L로 바꾸고 잠재 길이 $K$를 16에서 256까지 비교했다. 그림 4와 부록 표 4에서 복원 FID는 대체로 128개까지 크게 개선되고 이후 개선 폭이 줄었다. 모델 용량을 키우면 더 짧은 표현으로 비슷한 복원 점수에 접근했다. TiTok-S의 128토큰 rFID는 5.6이고 TiTok-B의 64토큰 rFID는 5.9였다.

고정한 TiTok 인코더의 특징에 배치 정규화(batch normalization)와 선형층을 붙인 선형 평가(linear probing)에서 TiTok-L은 16토큰으로 62.10%, 256토큰으로 54.36%의 분류 정확도를 기록했다. 같은 모델의 복원 rFID는 각각 13.0과 2.5였다. 이 비교에서 짧은 표현은 클래스 구분에 유리했고, 긴 표현은 이미지 복원에 유리했다.

TiTok-L의 생성 실험에서는 gFID가 32토큰의 6.3에서 128토큰의 3.7로 개선됐고, 256토큰에서도 3.7이었다. 같은 32토큰에서 S를 L로 바꾸면 gFID가 8.7에서 6.3으로 낮아졌다. 짧은 표현을 유지하면서도 토크나이저를 키워 생성 품질을 개선할 수 있었고, TiTok-L의 128토큰 이후에는 생성 지표의 개선이 정체됐다.

![잠재 토큰 수에 따른 복원 FID, 선형 평가 정확도, 생성 FID와 처리량](/assets/img/posts/image-is-worth-32-tokens-for-reconstruction-and/figure4.png){: w="800" }
_그림 4. 왼쪽 세 패널은 S·B·L의 복원·선형 평가·생성 지표를 비교한다. 오른쪽 패널은 MaskGIT-ViT 생성기의 학습과 추론 처리량을 보여준다._

256토큰을 32토큰으로 줄인 예비 실험에서 MaskGIT-ViT의 학습 처리량은 GPU당 초당 219.7개에서 2,815.2개로 약 12.8배, 샘플링 처리량은 27.5개에서 123.1개로 약 4.5배 증가했다. 두 처리량은 A100에서 측정했다. 샘플링에는 잠재 시퀀스를 픽셀로 변환하는 TiTok-B의 디코딩 시간도 포함된다.

부록의 복원 예시에서 저자들은 잠재 슬롯이 적을 때 전체 배치나 두드러진 물체가 남는 경향을 관찰했다. 같은 수의 슬롯에서 토크나이저를 키운 예는 더 많은 세부를 복원했다.

![TiTok 모델 크기와 잠재 토큰 수에 따른 복원 예시](/assets/img/posts/image-is-worth-32-tokens-for-reconstruction-and/figure7.jpg){: w="700" }
_그림 7. 각 예시에서 가로로는 잠재 토큰 수를, 세로로는 모델 크기를 늘려 같은 입력의 복원 결과를 비교한다._

## ImageNet의 해상도별 생성 품질과 샘플링 처리량

rFID는 ImageNet 검증 세트의 복원 결과를 평가한다. gFID는 클래스 조건부 생성 샘플 5만 장을 ADM 평가 프로토콜로 평가한다. 두 지표 모두 낮을수록 좋다. 아래 표의 처리량은 디코딩을 포함하며, A100에서 float32로 측정한 초당 샘플 수다. 분류기 없는 가이던스(classifier-free guidance, CFG) 적용 결과가 있는 구성의 처리량은 해당 설정에서 측정했다. ‡ 표시가 붙은 [VAE](/posts/auto-encoding-variational-bayes/) 토크나이저의 학습 데이터는 OpenImages, LAION-Aesthetics, LAION-Humans다.

### $256\times256$ 생성 비교 (논문 표 1, 부록 표 5)

| 토크나이저 / 생성기 | 생성기 파라미터 | 스텝 | gFID, CFG 미적용 | gFID, CFG 적용 | 샘플/초 |
|---|---:|---:|---:|---:|---:|
| MaskGIT-VQGAN / MaskGIT-ViT | 177M | 8 | 6.18 | — | 50.5 |
| TiTok-L-32 / MaskGIT-ViT | 177M | 8 | 3.15 | 2.77 | 101.6 |
| TiTok-B-64 / MaskGIT-ViT | 177M | 8 | 3.08 | 2.48 | 89.8 |
| TiTok-S-128 / MaskGIT-UViT-L | 287M | 8 | 4.61 | 2.50 | 53.3 |
| TiTok-S-128 / MaskGIT-UViT-L | 287M | 64 | 4.44 | 1.97 | 7.8 |
| VAE‡ / DiT-XL/2 | 675M | 250 | 9.62 | 2.27 | 0.6 |
| LFQ / MAGVIT-v2 | 307M | 64 | 3.65 | 1.78 | 1.1 |

32토큰 TiTok-L-32의 rFID는 2.21로, 256토큰 MaskGIT-VQGAN의 2.28에 가까웠다. 같은 177M MaskGIT-ViT 구조와 8스텝에서 CFG를 적용하지 않았을 때 gFID는 MaskGIT-VQGAN 구성의 6.18, TiTok-L-32 구성의 3.15였다. 두 토크나이저의 코드북 크기는 각각 1,024개와 4,096개이며, 잠재 구조와 길이, 토크나이저 학습법도 다르다. arccos 마스킹은 TiTok의 본 실험 설정이다.

이 해상도에서 TiTok 구성 중 가장 낮은 gFID 1.97은 128토큰, MaskGIT-UViT-L 생성기, CFG 적용 64스텝을 사용한 설정에서 나왔다. 같은 스텝과 CFG 조건에서 [MAGVIT-v2](/posts/language-model-beats-diffusion-tokenizer-is-key/)의 gFID는 1.78이었다. 샘플링 처리량은 TiTok-S-128 구성이 초당 7.8개, MAGVIT-v2 구성이 초당 1.1개였다.

### $512\times512$ 생성 비교 (논문 표 2, 부록 표 6)

| 토크나이저 / 생성기 | 생성기 파라미터 | 스텝 | gFID, CFG 미적용 | gFID, CFG 적용 | 샘플/초 |
|---|---:|---:|---:|---:|---:|
| MaskGIT-VQGAN / MaskGIT-ViT | 177M | 12 | 7.32 | — | 3.9 |
| TiTok-L-64 / MaskGIT-ViT | 177M | 8 | 3.64 | 2.74 | 41.0 |
| TiTok-B-128 / MaskGIT-ViT | 177M | 8 | 3.91 | 2.49 | 33.3 |
| TiTok-B-128 / MaskGIT-ViT | 177M | 64 | 4.17 | 2.13 | 7.4 |
| VAE‡ / DiT-XL/2 | 675M | 250 | 12.03 | 3.04 | 0.1 |
| LFQ / MAGVIT-v2 | 307M | 64 | 3.07 | 1.91 | 1.0 |

$512\times512$에서는 더 높은 해상도의 세부 정보를 담기 위해 L과 B 변형의 잠재 길이를 각각 64개와 128개로 두 배 늘렸다. 이때 패치 크기도 16에서 32로 커졌으므로, 두 해상도에서 식 (3)과 (4)의 패치 및 공간 마스크 위치 수는 모두 $G=256$이다. 본 실험 표 2의 rFID는 TiTok-L-64가 1.77, TiTok-B-128이 1.52다. 부록 표 6의 rFID는 TiTok-L-64가 1.78, TiTok-B-128이 1.37이다. 두 표 모두에서 두 TiTok 변형은 1,024토큰 MaskGIT-VQGAN의 rFID 1.97보다 낮았고, DiT-XL/2와 짝을 이룬 VAE의 rFID 0.19보다 높았다.

CFG를 적용한 생성 비교에서 TiTok-L-64 구성과 DiT-XL/2의 gFID는 각각 2.74와 3.04였고, 논문에 보고된 처리량은 각각 41.0개와 0.1개로 410배 차이가 났다. 이 수치는 서로 다른 잠재 표현과 생성기를 사용하고 각각 8스텝과 250스텝으로 샘플링한 두 시스템의 비교다. TiTok-B-128의 64스텝 설정은 DiT-XL/2 대비 74배의 처리량에서 gFID 2.13을 얻었다. TiTok-B-128의 8스텝과 64스텝 설정을 비교하면 CFG 적용 gFID는 2.49에서 2.13으로 개선됐고, CFG 미적용 gFID는 3.91에서 4.17로 악화됐다.

### 토크나이저와 생성기의 학습 자원

$256\times256$의 TiTok-L-32 토크나이저는 A100 40GB 64장으로 74시간, TiTok-B-64 토크나이저는 32장으로 41시간 학습했다. 해당 토크나이저를 사용한 생성기 학습은 두 구성 모두 A100 40GB 32장에서 진행됐으며 각각 12시간과 16시간이 걸렸다. 더 큰 토크나이저로 잠재 길이를 줄인 L-32 구성은 이 비교에서 토크나이저 학습에 더 많은 자원을 썼고, 같은 GPU 수에서 생성기 학습을 더 빨리 마쳤다.

## VQ와 클래스 조건부 생성에서 확인한 범위

TiTok은 고정된 ImageNet 클래스 집합에서 VQ 토크나이저와 MaskGIT 생성기를 결합해 검증됐다. 저자들은 1D-VAE, 확산 생성기, 비디오로의 확장과 더 큰 데이터셋에서의 단일 단계 학습을 후속 연구로 남겼다. 부록은 짧은 잠재 표현을 쓰는 변형이 CFG 적용으로 얻은 개선 폭이 상대적으로 작은 사례를 보고하며, 압축된 시퀀스에 맞는 추론 방법을 연구 방향으로 제시한다.
