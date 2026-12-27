---
title: "Density-aware Single Image De-raining using a Multi-stream Dense Network"
seo_title: "DID-MDN 논문 리뷰: 비의 밀도를 구분하는 단일 이미지 비 제거"
date: 2026-12-20 10:00:00 +0900
permalink: /posts/density-aware-single-image-de-raining-using-a-mu/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-deraining, image-restoration, densenet, multi-scale-features]
description: "추정한 비 잔차로 비 밀도를 light·medium·heavy 중 하나로 분류하고, 그 레이블 맵을 커널 크기가 다른 세 dense stream의 특징에 결합해 비 줄기를 제거하는 DID-MDN을 정리한다."
related: [multi-stage-progressive-image-restoration, gan-based-rain-noise-removal-from-single-image-c]
paper:
  authors: "He Zhang, Vishal M. Patel"
  venue: "CVPR 2018"
  institutions: ["Rutgers University"]
  notable_authors: ["Vishal M. Patel"]
  code: "https://github.com/hezhangsprinter/DID-MDN"
---

단일 이미지 비 줄기 제거(single image rain streak removal)는 이미지마다 비의 밀도가 고르지 않아 어렵다. 여러 조건의 비를 섞은 대규모 데이터로 네트워크 하나를 학습한 기존 방법은 어떤 입력에서는 지워서는 안 될 부분까지 지우고(over de-rain), 어떤 입력에서는 비 줄기를 남긴다(under de-rain). DID-MDN은 입력의 비 밀도를 light·medium·heavy 세 단계 중 하나로 먼저 분류하고, 추정한 레이블을 맵으로 만들어 커널 크기가 다른 세 갈래 dense network의 특징에 결합한 뒤 비 줄기를 제거한다. 밀도 분류기는 비 이미지 대신 추정한 비 성분(잔차)을 입력으로 받는다. 학습에는 밀도 레이블이 붙은 12,000장짜리 합성 데이터셋을 새로 만들어 쓴다.

## 밀도를 모르는 단일 네트워크의 과잉·과소 제거

논문은 비 이미지를 깨끗한 배경과 비 줄기 성분의 선형 결합으로 모델링한다.

$$
\mathbf{y} = \mathbf{x} + \mathbf{r} \tag{1}
$$

$\mathbf{y}$는 관측한 비 이미지, $\mathbf{x}$는 깨끗한 배경, $\mathbf{r}$은 비 줄기 성분이다. 논문은 식 (1)에서 보듯 이 복원이 매우 ill-posed한 문제라고 지적한다. 관측값은 $\mathbf{y}$ 하나인데 같은 크기의 $\mathbf{x}$와 $\mathbf{r}$을 함께 정해야 한다는 점이 식에 그대로 드러난다. 비디오 기반 방법은 시간 정보를 이용해 비 성분을 지우지만, 단일 이미지에서는 sparse coding, low-rank 표현, GMM(Gaussian mixture model) 같은 사전(prior) 기반 방법이 제안되었다. 논문은 이들 가운데 일부가 이미지 디테일을 과하게 뭉갠다(over-smooth)고 지적한다. 최근의 CNN 기반 방법은 비 이미지에서 정답 이미지로 가는 매핑을 직접 학습한다.

서론이 문제 사례로 드는 방법은 DDN(Fu et al. [7])과 JORDER(Yang et al. [36])다. 두 방법은 방향·크기·밀도가 다양한 대규모 합성 데이터를 만들어 네트워크 하나를 학습한다. 저자들은 단일 네트워크가 학습 샘플의 모든 변화를 배우기에 충분하지 않을 수 있다고 본다. 원문 Fig. 1에서 DDN은 인물의 오른팔 같은 중요한 부분까지 지우고, JORDER는 출력에 비 줄기를 남긴다. 밀도별로 모델을 따로 학습하는 대안도 있지만, 이 경우 테스트 이미지마다 밀도 레이블을 알아야 어느 모델을 쓸지 정할 수 있어 실제 사용에서 유연성이 떨어진다.

DID-MDN은 두 방식 사이에 있다. 네트워크가 밀도 레이블을 스스로 추정하고, 하나의 제거망이 그 레이블을 조건으로 받는다. [26]은 약한 비와 강한 비를 서로 다른 두 prior로 표현했다. DID-MDN은 prior 두 개 대신 CNN 분류기가 추정한 레이블로 제거 과정을 유도한다. 전체 구조는 (a) 잔차 기반 밀도 분류기(residual-aware rain-density classifier)와 (b) multi-stream dense 제거망의 두 모듈로 이루어진다.

![DID-MDN 전체 구조: 위쪽의 잔차 기반 밀도 분류기와 아래쪽의 multi-stream dense 제거망](/assets/img/posts/density-aware-single-image-de-raining-using-a-mu/figure2.png){: w="800" }
_그림 1. 원문 Fig. 2. 위쪽 잔차 기반 밀도 분류기가 추정 잔차로 밀도 레이블을 정하고, 아래쪽 multi-stream 제거망이 업샘플한 레이블을 특징에 결합해 잔차를 추정한 뒤 입력에서 빼고 정제한다._

## 비 이미지 대신 추정 잔차를 받는 밀도 분류기

새 분류기를 학습할 때는 VGG-16, ResNet, DenseNet 같은 사전 정의 모델을 미세조정(fine-tuning)하는 방법을 흔히 쓴다. 저자들은 이 과제에서는 그런 깊은 모델을 직접 미세조정하는 방식이 효율적이지 않았다고 보고한다. 이유로는 CNN의 고수준 특징이 입력에서 판별적인 물체의 위치를 찾는 데 집중한다는 관찰 [46]을 든다. 상대적으로 작은 비 줄기는 고수준 특징에서 잘 위치화되지 않아 정보가 사라질 수 있고, 그러면 밀도 분류 성능도 떨어질 수 있다는 설명이다.

대안은 식 (1)에서 나온다. $\mathbf{r} = \mathbf{y} - \mathbf{x}$를 잔차로 보면, 배경이 빠진 이 성분이 비 밀도를 나타내는 표현이 된다. 테스트 때는 $\mathbf{x}$를 모르므로 잔차를 추정해야 한다. 논문은 label fusion 부분을 뺀 multi-stream dense-net을 잔차 추정기로 학습한다. 이 구조는 다음 절에서 설명한다. 원문은 이 추정기를 "the new dataset with heavy-density"로 학습한다고 적는데, heavy 밀도 이미지만 쓰는지와 그렇게 하는 이유는 따로 설명하지 않는다. 추정 잔차 $\hat{\mathbf{r}}$은 분류부의 입력이 된다. 따라서 잔차 추정망은 분류기의 특징 추출기 역할을 한다.

분류부는 다음과 같다.

```text
Conv(3,24) - Conv(24,64) - Conv(64,24) - AP - FC(127896,512) - FC(512,3)
```

합성곱 세 층의 커널은 모두 3×3이고, 평균 풀링(AP)의 커널은 9×9다. Conv(a,b)는 입력 a채널, 출력 b채널을 뜻한다. 첫 층의 입력 채널이 3이므로 분류부는 3채널 잔차 맵을 받는다. 마지막 FC의 뉴런 3개가 세 밀도 클래스에 대응한다. FC(127896,512)는 평탄화된 입력의 길이를 고정하므로, 분류부에 들어가는 잔차 맵의 공간 크기도 고정되어야 한다. 그런데 합성곱과 풀링의 stride·padding이 본문에 없다. 그래서 이 길이가 어떤 입력 해상도에 대응하는지, 크기가 다른 실사 이미지는 어떻게 분류하는지는 본문만으로 정할 수 없다.

논문은 분류기 학습을 두 단계(two-stage) 학습 프로토콜이라 부른다. 잔차 추정망을 먼저 학습하고, 추정 잔차를 입력으로 삼아 분류부를 밀도 정답 레이블에 맞춰 학습한 뒤, 특징 추출과 분류 두 단계를 함께 최적화한다. 분류기 학습의 전체 손실은 식 (2)다.

$$
\mathcal{L} = \mathcal{L}_{E,r} + \mathcal{L}_{C} \tag{2}
$$

$\mathcal{L}_{E,r}$은 잔차 추정에 거는 픽셀 단위 유클리드 손실이고, $\mathcal{L}_C$는 밀도 분류의 교차 엔트로피(cross-entropy) 손실이다. 결합 최적화에서 $\mathcal{L}_C$만 쓰면 특징 추출기의 출력이 분류에 유리한 다른 표현으로 바뀔 수 있다. $\mathcal{L}_{E,r}$을 함께 두면 중간 출력이 잔차라는 의미를 유지하므로, 분류부가 설계 동기대로 잔차 표현 위에서 동작한다고 해석할 수 있다.

분류기 비교(Table 3)에서는 두 분류기를 모두 Train1으로 학습하고 Test1에서 평가했다.

| 분류기 | Test1 밀도 분류 정확도 |
|---|---:|
| VGG-16 [29] | 73.32% |
| Residual-aware | 85.15% |

정확도는 73.32%에서 85.15%로 11.83%p 높다. 두 분류기는 구조부터 다르고, 논문은 VGG-16 쪽에 어떤 입력을 넣었는지와 미세조정 범위를 적지 않는다. 그래서 이 차이가 잔차라는 입력 표현에서 왔는지, 구조 차이에서 왔는지는 이 실험만으로 분리할 수 없다.

## 7×7·5×5·3×3 커널의 세 dense stream과 블록 출력 결합

원문 Fig. 3은 작은 비 줄기가 있는 이미지 (a)와 긴 비 줄기가 있는 이미지 (b)를 나란히 보여준다. 작은 줄기는 수용 영역(receptive field)이 작은 특징이, 긴 줄기는 수용 영역이 큰 특징이 잡아낸다는 것이 저자들의 관찰이다. 여러 스케일의 특징을 합치는 설계에는 선례가 있다. FCN은 skip connection으로 중간 층에 예측 층을 더하고, U-Net은 수축 경로와 대칭인 확장 경로를 두며, HED는 deep supervision으로 계층적 표현을 합친다. 비 제거 분야에서는 JORDER [36]가 dilation factor가 다른 합성곱으로 여러 스케일의 특징을 모으는 multi-stream 구조를 썼고, 논문은 이를 stream마다 합성곱 두 층만 쓰는 구조로 설명한다. DID-MDN은 각 stream의 기본 단위를 DenseNet [13]의 dense block으로 바꾸고, stream마다 커널 크기와 transition 구성을 다르게 둔다.

| stream | 커널 | transition-down | no-sampling transition | transition-up |
|---|---|---:|---:|---:|
| Dense1 | 7×7 | 3 | — | 3 |
| Dense2 | 5×5 | 2 | 2 | 2 |
| Dense3 | 3×3 | 1 | 4 | 1 |

각 stream에는 dense block이 6개 있고, 각 블록 뒤에 transition 층이 하나씩 붙는다. transition 층은 up-sampling, down-sampling, no-sampling 중 하나로 동작한다 [14]. 커널이 크고 down-sampling 횟수가 많을수록 stream이 보는 영역은 넓어진다. 따라서 Dense1은 긴 줄기를, Dense3은 짧은 줄기를 맡도록 구성되었다고 읽을 수 있다. 논문은 stream별 수용 영역을 수치로 제시하지 않는다.

stream 하나의 출력은 여섯 블록 출력을 모두 이어 붙인 값이다.

$$
\mathbf{s}_j = cat[DB_1, DB_2, ..., DB_6] \tag{3}
$$

$DB_i$ ($i = 1, \dots, 6$)는 $i$번째 dense block의 출력이고, $\mathbf{s}_j$ ($j = 1, 2, 3$)는 $j$번째 stream의 출력이며, cat은 결합(concatenation)이다. 마지막 블록의 출력만 쓰는 대신 모든 블록의 특징을 잔차 추정까지 직접 전달한다. 저자들은 이 연결이 서로 다른 스케일의 특징 사이에 짧은 경로를 만들어 특징 집계를 강화하고 수렴을 돕는다고 설명한다.

식 (3)을 구현하려면 블록 출력의 해상도를 맞춰야 한다. 각 블록 뒤에 down·up transition이 붙으므로 블록 출력의 해상도는 위치에 따라 다를 수 있는데, 결합하려면 공간 크기가 같아야 한다. Dense1의 세부 구성을 그린 원문 Fig. 4에는 앞쪽 블록에서 마지막 Concat으로 이어지는 연결에 Upsample 표기가 붙어 있어, 블록 출력을 업샘플해 크기를 맞추는 것으로 읽힌다. 다만 본문은 이 업샘플 방식과 $DB_i$가 transition 앞의 출력인지 뒤의 출력인지를 설명하지 않는다.

밀도 정보는 세 stream의 출력이 모인 지점에서 들어간다. 추정 레이블을 up-sampling한 레이블 맵을 $\mathbf{s}_1, \mathbf{s}_2, \mathbf{s}_3$와 결합하고, 이 결합 특징으로 잔차 $\hat{\mathbf{r}}$을 추정한다. 원문 각주 2에 따르면 레이블이 1일 때 레이블 맵은 각 stream의 출력 특징과 같은 차원을 가지고 모든 픽셀 값이 1이다. 이 예대로라면 레이블 맵은 클래스별 one-hot 채널이 아니라 레이블 값으로 채운 상수 맵이다. 그러면 light·medium·heavy에 어떤 수를 대응시키느냐가 입력 값의 크기 순서를 정한다. 본문은 "1"이라는 예만 들고 클래스별 값은 적지 않는다.

추정 잔차 $\hat{\mathbf{r}}$을 입력 $\mathbf{y}$에서 빼면 거친(coarse) 복원 이미지가 나온다. 디테일을 더 보존하기 위해 그 뒤에 ReLU가 붙은 합성곱 두 층을 정제(refinement) 단계로 둔다.

## 잔차·복원 이미지·VGG-16 relu1_2 특징을 함께 맞추는 손실

제거망의 손실은 픽셀 단위 유클리드 손실 두 개와 특징 손실의 가중합이다.

$$
\mathcal{L} = \mathcal{L}_{E,r} + \mathcal{L}_{E,d} + \lambda_F \mathcal{L}_F \tag{4}
$$

$$
\mathcal{L}_F = \frac{1}{CWH} \left\| F(\hat{\mathbf{x}})^{c,w,h} - F(\mathbf{x})^{c,w,h} \right\|_2^2 \tag{5}
$$

$\mathcal{L}_{E,r}$은 식 (2)와 같은 잔차의 픽셀 유클리드 손실이다. $\mathcal{L}_{E,d}$는 복원 이미지에 거는 픽셀 유클리드 손실이고, $\mathcal{L}_F$는 복원 이미지의 특징 손실이다. $F$는 비선형 CNN 변환으로, 논문은 VGG-16의 relu1_2 층을 쓴다. $\hat{\mathbf{x}}$는 복원한 이미지다. 원문은 특징의 크기를 $w \times h$, 채널 수를 $c$로 적으면서 식 (5)의 정규화 상수는 $CWH$로 쓴다. 여기서는 대문자 $C, W, H$를 크기로, 소문자 $c, w, h$를 각 축의 인덱스로 읽는다. 같은 정의를 원소 단위로 풀어 쓰면 다음과 같다.

$$
\mathcal{L}_F = \frac{1}{CWH} \sum_{c=1}^{C} \sum_{w=1}^{W} \sum_{h=1}^{H} \left( F(\hat{\mathbf{x}})^{c,w,h} - F(\mathbf{x})^{c,w,h} \right)^2
$$

$\frac{1}{CWH}$로 나누므로 $\mathcal{L}_F$는 특징 원소당 평균 제곱오차가 된다. 따라서 특징 맵의 크기가 손실의 규모를 직접 키우지 않는다. 특징 손실을 쓰는 이유에 대해 논문은 두 가지를 든다. CNN 특징 기반 손실이 의미적 경계(semantic edge) 정보를 개선한다는 관찰 [15, 17]과 복원 이미지의 시각 품질을 높인다는 점 [41]이다. 학습에서는 $\lambda_F = 1$로 둔다.

두 유클리드 항의 관계는 식 (1)로 따져 볼 수 있다. 거친 복원 결과를 $\tilde{\mathbf{x}} = \mathbf{y} - \hat{\mathbf{r}}$로 두고 $\mathbf{r} = \mathbf{y} - \mathbf{x}$를 대입하면 다음을 얻는다.

$$
\tilde{\mathbf{x}} - \mathbf{x} = (\mathbf{y} - \mathbf{x}) - \hat{\mathbf{r}} = \mathbf{r} - \hat{\mathbf{r}}
$$

따라서 거친 복원 결과에 거는 픽셀 유클리드 손실은 잔차 손실과 같은 값이다. 원문은 $\mathcal{L}_{E,d}$가 거친 결과와 정제 뒤 결과 중 어디에 걸리는지 구분해 적지 않는다. 정제 뒤 출력에 건다고 보면 역할이 나뉜다. $\mathcal{L}_{E,r}$은 잔차 추정부를 감독하고, $\mathcal{L}_{E,d}$는 정제 층까지 포함한 최종 출력을 감독한다. 거친 결과에 건다면 두 항은 같은 양을 두 번 더하는 셈이 된다. 본문의 ablation은 손실 항별 기여나 $\lambda_F$의 영향을 따로 비교하지 않는다.

## 노이즈 수준 구간으로 레이블을 붙인 Train1과 학습·추론 절차

기존의 대규모 합성 데이터셋 [7, 41, 36]에는 이미지별 밀도 레이블이 없어서 저자들은 Train1을 새로 만들었다. Train1은 12,000장이고, light·medium·heavy 레이블이 수준마다 약 4,000장씩 붙어 있다. 테스트셋 Test1은 1,200장이며, 두 데이터셋 모두 방향과 크기가 다양한 비 줄기를 포함한다. 합성에는 Photoshop을 썼고, 각주 4의 Photoshop 비 효과 튜토리얼에서 3단계의 노이즈 수준을 바꿔 밀도를 조절했다. light는 노이즈 수준 5%~35%, medium은 35%~65%, heavy는 65%~95%에 대응한다. 즉 이 논문의 밀도 레이블은 합성 파라미터의 구간으로 정의된다. 레이블을 세 단계로 둔 이유로 각주 5는 그보다 많이 나눠도 성능이 크게 오르지 않았다는 실험 관찰을 들지만, 해당 수치는 제시하지 않는다. 일반화를 시험하기 위해 Fu et al. [7]이 제공한 합성 데이터셋에서 1,000장을 무작위로 뽑은 Test2도 쓴다.

학습 설정은 다음과 같다.

| 항목 | 값 |
|---|---|
| 입력 | 586×586 이미지(또는 좌우 반전본)에서 512×512 무작위 crop |
| 최적화 | Adam, mini-batch 1 |
| 학습률 | 0.001에서 시작, 20 epoch 이후 10으로 나눔 |
| 반복 | 최대 80×12000 iteration |
| weight decay / momentum | 0.0001 / 0.9 |
| $\lambda_F$ | 1 |
| 프레임워크 | PyTorch |

논문은 Adam과 함께 momentum 0.9를 적지만, 이것이 Adam의 어느 계수에 해당하는지는 밝히지 않는다. 모든 파라미터는 검증 세트(validation set)를 이용한 교차 검증으로 정했다고 하는데, 검증 세트의 구성은 본문에 나오지 않는다.

분류기와 제거망을 연결하는 순서에도 비어 있는 부분이 있다. ablation 설명에 따르면 DID-MDN은 추정 레이블을 융합하는 절차로 학습한다. 하지만 분류기를 먼저 학습해 고정하는지, 제거망과 함께 갱신하는지는 본문에 없다. 분류기 안의 잔차 추정망이 제거망의 stream과 가중치를 공유하는지도 적혀 있지 않다. 테스트 때는 3.3절에 따라 분류기로 레이블을 추정하고, up-sampling한 레이블 맵을 입력 이미지와 함께 제거망에 넣는다. 추론 흐름을 원문 기술 범위 안에서 정리하면 다음과 같다.

```text
입력: 비 이미지 y

# (a) 잔차 기반 밀도 분류기
r_c   = ResidualNet(y)        # label fusion 없는 multi-stream dense-net, 출력은 잔차 추정값
logit = Classifier(r_c)       # Conv(3,24)-Conv(24,64)-Conv(64,24)-AP(9×9)-FC(127896,512)-FC(512,3)
l     = argmax(logit)         # light / medium / heavy 중 하나

# (b) 레이블로 유도되는 multi-stream 제거망
s1 = Dense1(y)                # 7×7, 식 (3): cat[DB1, ..., DB6]
s2 = Dense2(y)                # 5×5
s3 = Dense3(y)                # 3×3
M  = 레이블 l의 값으로 채운 레이블 맵   # 각 stream 출력 특징과 같은 차원으로 up-sampling
r_hat    = ResidualHead(cat[s1, s2, s3, M])
x_coarse = y - r_hat
x_hat    = Refine(x_coarse)   # ReLU를 둔 합성곱 2층
```

## Test1·Test2에서 DDN과 벌어진 간격

합성 데이터에서는 평균 SSIM과 PSNR로 평가한다. 다음 표는 원문 Table 1의 행과 열을 바꿔 적은 것이다.

| 방법 | Test1 SSIM | Test1 PSNR (dB) | Test2 SSIM | Test2 PSNR (dB) |
|---|---:|---:|---:|---:|
| Input | 0.7781 | 21.15 | 0.7695 | 19.31 |
| DSC [21] (ICCV'15) | 0.7896 | 21.44 | 0.7825 | 20.08 |
| GMM [19] (CVPR'16) | 0.8352 | 22.75 | 0.8105 | 20.66 |
| CNN [6] (TIP'17) | 0.8422 | 22.07 | 0.8289 | 19.73 |
| JORDER [36] (CVPR'17) | 0.8622 | 24.32 | 0.8405 | 22.26 |
| DDN [7] (CVPR'17) | 0.8978 | 27.33 | 0.8851 | 25.63 |
| JBO [47] (ICCV'17) | 0.8522 | 23.05 | 0.8356 | 22.45 |
| DID-MDN | 0.9087 | 27.95 | 0.9092 | 26.0745 |

DID-MDN은 두 테스트셋에서 SSIM과 PSNR이 모두 가장 높다. 가장 가까운 비교 대상은 DDN이다. PSNR은 Test1에서 27.33 dB에서 27.95 dB로 0.62 dB, Test2에서 25.63 dB에서 26.0745 dB로 약 0.44 dB 높다. SSIM에서는 Test1의 0.8978 대 0.9087보다 Test2의 0.8851 대 0.9092에서 간격이 더 벌어진다. 입력을 포함한 다른 모든 행은 Test2의 SSIM이 Test1보다 낮은 반면, DID-MDN은 0.9087과 0.9092로 두 테스트셋에서 비슷하다.

Test2는 DID-MDN의 학습 데이터(Train1)와 다른 합성 데이터셋에서 뽑았기 때문에 논문은 이를 일반화 시험으로 둔다. 그런데 Test2는 DDN 논문 쪽 데이터에서 뽑은 것이다. 따라서 비교 방법을 각자의 원래 학습 데이터로 학습한 모델로 평가했는지, Train1으로 다시 학습했는지가 이 표를 읽는 데 중요하다. 본문 실험 절에는 이 설정이 나오지 않는다.

정성 비교(원문 Fig. 7)는 Test1에서 한 장, Test2에서 두 장을 골라 세 밀도 조건을 모두 포함한다. JORDER와 JBO는 비 줄기 일부를 남긴다. DDN은 특히 medium·light 조건에서 비 줄기를 잘 지우지만 꽃의 디테일(둘째 행)과 창문 구조(셋째 행)까지 지운다. 서론에서 지적한 과잉 제거와 같은 양상이다.

## Single·Yang-Multi·Multi-no-label로 나눈 stream 구조와 레이블 융합의 기여

두 번째 ablation은 제거망의 구성을 바꿔 Test1에서 평균 PSNR·SSIM을 잰다(원문 Table 2).

| 구성 | 내용 | PSNR (dB) | SSIM |
|---|---|---:|---:|
| Single | 단일 dense stream(Dense2), label fusion 없음 | 26.05 | 0.8893 |
| Yang-Multi [36] | multi-stream dense-net 부분만 [36]의 multi-scale 구조로 교체, label fusion 없음 | 26.75 | 0.8901 |
| Multi-no-label | multi-stream dense-net, label fusion 없음 | 27.56 | 0.9028 |
| DID-MDN | multi-stream dense-net + 추정 레이블 융합 | 27.95 | 0.9087 |

Yang-Multi는 multi-stream dense-net 부분만 [36]의 구조로 바꾸고 나머지는 그대로 둔 구성이다(각주 6). 따라서 Multi-no-label과의 차이는 stream 구조의 차이를 보여준다. 이 차이는 26.75 dB에서 27.56 dB로 0.81 dB다. 같은 구조에 추정 레이블 융합을 더한 효과는 27.56 dB에서 27.95 dB로 0.39 dB다. Test1 PSNR 기준으로는 stream 구조를 바꾼 차이가 레이블 융합을 더한 차이보다 크다.

원문 Fig. 6의 정성 결과도 같은 방향이다. Single과 Yang-Multi는 비 줄기를 지우지만 출력이 흐려지는 과잉 제거 경향을 보인다. Multi-no-label은 조명 주변에 비 줄기를 남기며, 저자들은 그 원인을 밀도를 정확히 추정하지 못하는 데서 찾는다. 저자들은 DID-MDN이 비 줄기를 지우면서 배경 디테일을 보존한다고 설명한다.

이 표만으로는 확인할 수 없는 부분이 두 가지 있다. 첫째, 구성별 파라미터 수나 연산량이 보고되지 않는다. 그래서 Single 대비 multi-stream의 이득이 구조에서 왔는지 용량 증가에서 왔는지 분리되지 않는다. 둘째, DID-MDN 행은 추정 레이블을 쓰므로 분류기 오분류의 영향이 이미 포함된 값이다(Table 3의 residual-aware 분류기 정확도는 Test1에서 85.15%다). 정답 레이블을 넣은 상한이 보고되지 않아, 오분류가 레이블 융합의 이득을 얼마나 깎았는지는 알 수 없다.

## 512×512 한 장당 0.2초와 장치 표기가 섞인 Table 4

원문 Table 4는 512×512 이미지 1,000장에서 잰 평균 실행 시간이다.

| 방법 | 장치 표기 | 평균 시간 |
|---|---|---:|
| DSC | 표기 없음 | 189.3s |
| GMM | 표기 없음 | 674.8s |
| CNN | GPU | 2.8s |
| JORDER | GPU | 600.6s |
| DDN | GPU | 0.3s |
| JBO | CPU | 1.4s |
| DID-MDN | GPU | 0.2s |

DID-MDN은 0.2s, DDN은 0.3s이며, 논문은 둘을 비슷한 수준으로 본다. 표에는 GPU 측정, CPU 측정, 장치 표기가 없는 측정이 섞여 있고, 사용한 GPU·CPU 사양은 본문에 없다. 따라서 장치가 다른 방법끼리 시간을 직접 비교할 수는 없다. 3.3절에 따르면 DID-MDN의 추론은 분류기(잔차 추정망 포함)와 제거망을 차례로 거친다. 논문은 0.2s를 512×512 이미지 한 장의 비를 제거하는 평균 시간으로 적지만, 두 단계의 시간을 나눠 보고하지는 않는다.

## 합성 노이즈 구간으로 정의한 밀도와 실사 이미지 평가

실사 이미지 평가에는 인터넷에서 내려받은 이미지와 [41, 7]의 저자들이 공개한 이미지를 쓴다. 정답 이미지가 없으므로 평가는 시각 비교뿐이다(원문 Fig. 8). 논문은 이 결과를 근거로 여러 조건에 대응한다고 설명한다. 밀도 측면에서는 둘째 행의 강한 비와 다섯째 행의 중간 비를, 줄기 모양 측면에서는 셋째 행의 작고 둥근 줄기와 둘째 행의 길고 가는 줄기를 예로 든다.

기여 항목에서 논문은 합성 데이터로 학습한 네트워크가 실사 이미지에 잘 일반화된다고 주장한다. 논문이 일반화의 근거로 제시하는 실험은 다른 합성 데이터셋(Test2)의 정량 결과와 실사 이미지의 정성 비교다. 여기서 분류기가 배우는 밀도는 Photoshop 노이즈 수준의 세 구간이다. 이 구간이 실제 비의 밀도와 어떻게 대응하는지는 본문에서 측정하지 않는다. 실사 이미지에 분류기가 어떤 레이블을 붙였는지도 보고되지 않아, 실제 비에서 레이블이 타당한지는 확인할 수 없다. 밀도를 세 단계로 이산화했으므로 구간 경계 근처의 비는 인접한 두 레이블 중 하나로 처리된다. 앞서 본 각주 5의 관찰만으로는 이 이산화가 실사 이미지 결과에 주는 영향을 판단할 수 없다.
