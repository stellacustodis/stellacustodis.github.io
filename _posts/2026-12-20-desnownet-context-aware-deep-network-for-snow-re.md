---
title: "DesnowNet: Context-Aware Deep Network for Snow Removal"
seo_title: "DesnowNet 논문 리뷰: 사진 속 눈 제거와 Snow100K 데이터셋"
date: 2026-12-20 10:00:00 +0900
permalink: /posts/desnownet-context-aware-deep-network-for-snow-re/
categories:
  - AI
  - Paper Review
tags: [paper-review, snow-removal, image-restoration, dilated-convolution, multi-scale]
description: "눈을 반투명도 마스크와 색수차 맵으로 나눠 추정해 합성 식을 역산하고, 불투명한 눈에 가려진 부분은 잔차 모듈로 채우는 단일 이미지 눈 제거 네트워크 DesnowNet과 Snow100K 데이터셋을 정리한다."
related: [density-aware-single-image-de-raining-using-a-mu, allweathernet-unified-image-enhancement-for-auto, controllable-weather-synthesis-and-removal-with]
paper:
  authors: "Yun-Fu Liu, Da-Wei Jaw, Shih-Chia Huang, Jenq-Neng Hwang"
  venue: "IEEE TIP 2018"
  institutions: ["Viscovery", "National Taipei University of Technology", "University of Washington"]
  arxiv: "https://arxiv.org/abs/1708.04512"
---

DesnowNet은 한 장의 사진에서 떨어지는 눈 입자를 지우는 CNN이다. 이 모델은 눈을 두 개의 맵으로 나눠 추정한다. 하나는 픽셀별 반투명도(translucency)를 담는 눈 마스크이고, 다른 하나는 색수차 맵(chromatic aberration map)이다. 두 맵으로 눈 합성 식을 역산하면 반투명한 눈 뒤의 내용을 되살릴 수 있다. 불투명한 눈에 완전히 가려진 부분은 두 번째 모듈이 잔차로 채운다. 저자들은 학습과 평가를 위해 Snow100K 데이터셋도 함께 구축했다. 이 데이터셋은 눈 없는 정답과 눈 마스크가 딸린 합성 눈 이미지 10만 장과 실제 눈 사진 1,329장으로 이루어진다.

## 비·안개 제거 네트워크가 눈 앞에서 잃는 가정

논문은 대기 현상이 비전 응용을 방해한다는 문제에서 출발한다. 비·눈·안개 같은 현상은 지능형 감시 시스템 같은 응용에서 오경보 위험을 높이고 기계의 해석을 불안정하게 만든다. 저자들은 눈 내린 실제 사진과 DesnowNet의 제거 결과에 Google Vision API가 붙인 레이블과 신뢰도를 함께 보여 준다. 이를 근거로 눈 입자가 보행자·차량 같은 객체 레이블링을 방해할 수 있다고 설명한다.

기존 대기 입자 제거 연구는 주로 안개와 비를 다뤘다. 안개 제거 기법은 안개가 이미지 전체에 고르게 쌓인다는 관찰을 바탕으로 강한 가정, 감쇠 사전(attenuation prior), 특징 학습에 기대어 설계되었다. 비 제거 기법은 빗줄기의 엣지 방향·형태·패턴을 모델링했다. 학습 기반의 DerainNet과 DehazeNet은 일반화가 크게 나아져 기존 수작업 특징보다 효과적이라고 알려지면서 관심을 받았다.

초록은 기존 학습 기반 비·안개 제거 기법이 공간 주파수·궤적·반투명도에 강한 가정을 둔다고 지적한다. 눈에는 여기에 입자 크기와 형태라는 속성이 더해지고, 이 두 속성은 한 이미지 안에서도 달라질 수 있다. 본문은 눈의 어려움을 더 넓게 정리한다. 밀도가 고르지 않고, 입자 크기와 형태가 다양하며, 궤적과 투명도도 불규칙하다. 그래서 기존 모델의 가정은 각각 다른 지점에서 깨진다.

- DerainNet은 비 이미지를 고주파 디테일 층과 저주파 베이스 층으로 나누고, 빗줄기가 고주파 층에만 있다고 가정한다. 저자들은 굵은 눈 입자가 있는 흔한 장면에서 DerainNet이 실패한다고 지적한다. 특정 공간 주파수에 지나치게 맞춰져 있기 때문이라는 설명이다.
- DehazeNet의 대기 산란 모델은 맑은 이미지 위에 안개 마스크가 겹친 형태다. 이 마스크는 밝기가 같고 반투명도만 다르다. 마스크 밝기는 이미지의 전역 최댓값으로 정해져 학습되지 않으며, 저자들은 이것이 일반화에도 문제가 될 수 있다고 본다. 이 모델은 안개 입자가 반투명하고 불투명한 손상은 없다고 가정한다. 구조도 이미지 전체의 손상을 복원하도록 전역 특징 추출에 맞춰져 있어, 저자들은 눈 제거에 적용하기 어렵다고 판단한다.
- 기존 눈 제거 기법은 비 제거에서 물려받은 수작업 특징을 쓴다. HOG, 주파수 공간 분리, 색 가정이 그 예다. 저자들은 이런 특징이 눈의 일부 성질만 모델링하고 일반화를 어렵게 한다고 본다.

1장에서 밝힌 설계 방향은 이 한계에 대응한다. 눈 마스크는 좌표마다 반투명도만 담고, 미세한 색 왜곡은 독립적인 색수차 맵이 기술한다. 반투명한 눈과 불투명한 눈은 서로 다른 단계에서 처리한다. 입자 크기·형태의 변화는 문맥을 반영하는(context-aware) 다중 스케일 특징과 손실 함수로 다룬다.

## 반투명도 z와 색수차 a로 나눈 눈 합성 식

DesnowNet은 눈 내린 컬러 이미지를 눈 없는 이미지와 눈 마스크(snow mask)의 중첩으로 본다.

| 기호 | 정의역 | 역할 |
|---|---|---|
| $\mathbf{x}$ | $[0,1]^{p\times q\times 3}$ | 눈 내린 입력 이미지 |
| $\mathbf{y}$ | $[0,1]^{p\times q\times 3}$ | 눈 없는 이미지 |
| $\mathbf{z}$ | $[0,1]^{p\times q\times 1}$ | 눈의 반투명도만 담는 눈 마스크 |
| $\mathbf{a}$ | $\mathbb{R}^{p\times q\times 3}$ | 좌표마다 색 편차를 담는 색수차 맵 |

$$
\mathbf{x} = \mathbf{a} \odot \mathbf{z} + \mathbf{y} \odot (1 - \mathbf{z}) \tag{1}
$$

$\odot$는 원소별 곱이다. 어떤 픽셀에서 $z_i = 0$이면 $x_i = y_i$이므로 눈이 없다. $z_i = 1$이면 $x_i = a_i$가 되어 눈의 색만 보인다. 그 사이에서는 두 값이 $z_i$ 비율로 섞인다. $\mathbf{z}$는 채널이 하나여서 세 색 채널에 같은 반투명도가 걸리고, 채널마다 다른 색은 $\mathbf{a}$가 맡는다. 눈이 얼마나 가리는지와 가린 눈이 어떤 색인지를 별개의 맵으로 분리한 셈이다. 2.2절의 DehazeNet 모델과 비교하면, 식 (1)은 같은 중첩 구조를 유지하면서 마스크 쪽 색을 전역 최댓값 대신 네트워크가 추정하는 좌표별 맵으로 바꾼 형태로 읽을 수 있다. 저자들은 사진 속 눈이 대개 중간 회색으로 보인다고 인정한다. 그래도 $\mathbf{a}$가 미세한 색 변화를 기술하므로 색을 띤 눈과 주변광 변화에 대한 일반화에 도움이 된다고 설명한다.

식 (1)을 $\mathbf{y}$에 대해 풀면 $x_i - a_i z_i = y_i(1-z_i)$이므로, $z_i<1$에서 $y_i = (x_i - a_i z_i)/(1-z_i)$를 얻는다. 반투명도 복원 단계는 여기에 네트워크가 추정한 $\hat{z}_i$와 $a_i$를 넣어 눈 없는 추정 $\mathbf{y}'$을 만든다. 이것이 논문의 식 (5)이며, 아래첨자 $i$는 각 텐서의 $i$번째 원소를 가리킨다.

$$
y'_i = \begin{cases} \dfrac{x_i - a_i \hat{z}_i}{1-\hat{z}_i}, & \hat{z}_i < 1 \\[4pt] x_i, & \hat{z}_i = 1 \end{cases} \tag{5}
$$

$\hat{z}_i = 1$이면 식 (1)에서 $x_i = a_i$가 되어 관측값에 $y_i$가 전혀 남지 않는다. 논문은 이 경우 $y'_i$가 존재하지 않는다고 보고 입력을 그대로 둔다. 따라서 불투명한 눈 자리에서 이 단계는 아무것도 복원하지 않는다.

식 (5)는 추정 오차에 대한 민감도도 보여 준다. $a_i$에 오차 $\delta$가 섞이면 $y'_i$는 $-\delta\,\hat{z}_i/(1-\hat{z}_i)$만큼 바뀐다. $\hat{z}_i$에 대한 $y'_i$의 미분은 $(x_i - a_i)/(1-\hat{z}_i)^2$이다. 두 계수 모두 $\hat{z}_i$가 1에 가까울수록 커진다. 거의 불투명한 픽셀에서는 $\mathbf{a}$와 $\hat{\mathbf{z}}$의 작은 오차가 복원값에서 크게 증폭되므로, 이 역산은 반투명한 눈에서만 오차에 덜 민감하다. 저자들이 다단 구조의 이유로 직접 든 것은 다음 절에서 다룰 복원 내용의 확보다. 그래도 불투명한 부분을 별도 단계로 넘기는 구조는 이 성질과도 맞물린다.

## TR이 반투명한 눈을, RG가 불투명한 눈 자리를 맡는 2단 구조

전체 네트워크는 두 모듈로 이루어진다. 첫째는 반투명도 복원(translucency recovery, TR) 모듈이다. 디스크립터(descriptor) $D_t$가 입력 $\mathbf{x}$에서 다중 스케일 특징 $\mathbf{f}_t$를 뽑는다. 이어서 복원기(recoverer) $R_t$가 $\hat{\mathbf{z}}$와 $\mathbf{a}$를 추정하고, 식 (5)로 $\mathbf{y}'$을 만든다. 둘째는 잔차 생성(residual generation, RG) 모듈이다. 입력은 세 결과를 이어 붙인 $\mathbf{f}_c = \mathbf{y}' \Vert \hat{\mathbf{z}} \Vert \mathbf{a}$이다. 디스크립터 $D_r$이 여기서 특징 $\mathbf{f}_r$을 뽑고, 복원기 $R_r$이 잔차 보완(residual complement) $\mathbf{r} \in \mathbb{R}^{p\times q\times 3}$을 만든다. 최종 출력은 두 결과의 합이다.

$$
\hat{\mathbf{y}} = \mathbf{y}' + \mathbf{r} \tag{2}
$$

RG는 불투명한 눈에 완전히 가려진 부분을 채운다. 이때 근거로 삼는 것은 눈에 가려지지 않은 영역과 TR이 복원한 영역이다. 저자들은 이를 위해 RG가 세 가지를 명시적으로 알아야 한다고 설명한다. 추정된 눈 입자의 위치($\hat{\mathbf{z}}$), 그에 대응하는 색수차($\mathbf{a}$), 복원 결과($\mathbf{y}'$)다. 1장에서 밝힌 다단 설계의 목적도 같다. 불투명한 눈 때문에 잃은 디테일을 정확히 추정하려면 먼저 복원된 이미지 내용을 더 확보해야 한다는 것이다.

![DesnowNet 전체 구조](/assets/img/posts/desnownet-context-aware-deep-network-for-snow-re/fig3.png){: w="650" }
_그림 1. DesnowNet 전체 구조(원문 Fig. 3). 위쪽 TR 모듈이 $\mathbf{y}'$을, 아래쪽 RG 모듈이 잔차 $\mathbf{r}$을 만들고 식 (2)로 더해 $\hat{\mathbf{y}}$를 얻는다._

$\mathbf{r}$은 부호가 있는 값이어서 $\hat{\mathbf{y}}$가 $[0,1]$을 벗어날 수 있다. 논문은 추론에서만 $\hat{y}_i > 1$이나 $\hat{y}_i < 0$인 원소를 잘라내고, 학습 중에는 그대로 둔다. 따라서 학습 손실은 자르지 않은 $\hat{\mathbf{y}}$로 계산한다.

![추론 중 DesnowNet의 중간 변수](/assets/img/posts/desnownet-context-aware-deep-network-for-snow-re/fig4.jpg){: w="560" }
_그림 2. 추론 중 각 변수(원문 Fig. 4). (a) 입력 $\mathbf{x}$, (b) $\mathbf{a}\odot\hat{\mathbf{z}}$, (c) $\mathbf{y}'$, (d) $\mathbf{r}$, (e) $\hat{\mathbf{y}}$. (d)에서 회색은 $r=0$이고, 흰색과 검은색은 각각 양수와 음수다._

Table 6은 TR·RG·AE(색수차 추정, 뒤에서 설명)를 하나씩 뺀 비교다. 이 표를 포함한 Table 4~8의 ablation은 같은 평가 집합을 쓴다. Snow100K-S·M·L 테스트셋에서 각각 2k장씩 무작위로 고른 총 6k장이다. 이 집합에서 $\hat{\mathbf{y}}$와 정답 $\mathbf{y}$ 사이 PSNR·SSIM의 평균을 냈고, 비교 대상 외의 구성은 모두 3장의 설정과 같다. 전체 모델의 결과(30.1741 dB, 0.9303)는 다섯 표에 공통으로 들어간다. 각 표에는 단일 값만 있고, 반복 실행에 따른 편차는 표시되지 않는다.

| 구성 | PSNR (dB) | SSIM |
|---|---:|---:|
| DSN w/o TR | 27.5136 | 0.8911 |
| DSN w/o RG | 28.0149 | 0.8974 |
| DSN w/o AE | 29.086 | 0.9088 |
| DSN (전체) | 30.1741 | 0.9303 |

TR을 빼면 RG만으로 $\hat{\mathbf{y}}$를 예측하게 되므로 $\hat{\mathbf{z}}$와 $\mathbf{a}$라는 사전 정보가 사라진다. 이때 네 행 중 가장 낮은 27.5136 dB가 나온다. AE를 빼면 전체 모델의 30.1741 dB에서 29.086 dB로 내려간다. 세 제거 실험 중 하락 폭은 가장 작지만, 저자들은 이 차이를 PSNR 1.09 dB의 기여로 본다. 결론에서는 색수차 맵을 정확한 예측의 핵심 단계로 평가하는데, Table 6 안에서는 TR이나 RG를 뺄 때 하락이 더 크다. AE를 뺐을 때 식 (5)의 $\mathbf{a}$ 자리를 무엇으로 대신했는지는 ablation 설명에 나오지 않는다. 재현할 때는 이 설정부터 정해야 한다.

## Inception-v4 특징을 팽창 합성곱으로 이어 붙이는 dilation pyramid

$D_t$와 $D_r$은 목적이 다르지만 같은 형태의 디스크립터를 쓴다. 둘 다 눈 입자의 다양한 변화를 다뤄야 하기 때문이다. 백본은 Inception-v4이며, 저자들은 다중 스케일 수용 영역(receptive field)에서 고도로 최적화된 특징을 내는 점을 선택 이유로 든다. 구현에서는 Inception-v4 안의 모든 풀링 연산을 커널 3×3, stride 1×1로 설정해 공간 정보를 유지한다.

그 위에는 dilation pyramid(DP)를 얹는다. DeepLab의 ASPP(atrous spatial pyramid pooling)에서 착안한 구조다. 저자들은 DP가 스케일이 달라져도 특징을 뽑는 능력을 높여 준다고 설명한다. 내리는 눈에서 겉으로 드러나는 변화가 바로 이런 스케일 변화다.

$$
\mathbf{f}_t = \mathop{\Big\Vert}\limits_{n=0}^{\gamma} B_{2^n}\big(\Phi(\mathbf{x})\big) \tag{3}
$$

$\Phi(\mathbf{x})$는 입력 $\mathbf{x}$에 대한 Inception-v4의 출력이다. $B_{2^n}(\cdot)$은 팽창 계수(dilation factor)가 $2^n$인 팽창 합성곱(dilated convolution)이고, $\Vert$는 이어 붙이기(concatenation)다. 레벨 $n$이 올라갈수록 팽창 계수 $2^n$이 커지므로 같은 크기의 커널이 점점 넓은 영역의 문맥을 본다. 피라미드의 레벨은 $\gamma$가 정하며, 구현값은 $\gamma = 4$다. $D_r$도 같은 방식으로 $\mathbf{f}_r$을 낸다.

ASPP와 갈리는 지점은 다중 스케일 특징을 모으는 연산이다. 저자들은 ASPP처럼 특징을 그대로 합하면 중요한 공간 정보를 잃을 수 있다고 보고 이어 붙이기를 택했다. 합하면 서로 다른 수용 영역의 응답이 하나의 값으로 섞인다. 반면 이어 붙이면 각 응답이 채널 축에 따로 남아, 뒤의 복원기가 이를 구분해 쓸 수 있다고 해석할 수 있다. Table 4는 같은 6k 샘플에서 디스크립터를 비교한다.

| 디스크립터 | PSNR (dB) | SSIM |
|---|---:|---:|
| Inception-v4 | 27.898 | 0.8937 |
| Inception-v4 + ASPP | 28.7691 | 0.9181 |
| Inception-v4 + DP | 30.1741 | 0.9303 |

저자들은 DP의 이어 붙이기가 다중 스케일 팽창 합성곱의 특징 맵을 잘 모아 가장 높은 PSNR과 SSIM에 이른다고 해석한다.

## 마스크·색수차에는 pyramid maxout, 잔차에는 pyramid sum

$R_t$는 두 갈래로 나뉜다. 눈 마스크 추정(snow mask estimation, SE)은 단일 채널 $\hat{\mathbf{z}} \in [0,1]^{p\times q\times 1}$을 만든다. 색수차 추정(aberration estimation, AE)은 RGB 채널별 $\mathbf{a} \in \mathbb{R}^{p\times q\times 3}$을 만든다. 두 갈래 모두 pyramid maxout이라는 같은 구조를 쓴다.

$$
M_\beta(\mathbf{f}_t) = \max\big(\mathrm{conv}_1(\mathbf{f}_t), \mathrm{conv}_3(\mathbf{f}_t), \dots, \mathrm{conv}_{2\beta-1}(\mathbf{f}_t)\big) \tag{4}
$$

$\mathrm{conv}_n$은 $n\times n$ 커널 합성곱이고, $\max$는 원소별 최댓값이다. $\beta$는 피라미드의 규모를 정하며, 구현값 $\beta = 4$에서 커널은 1×1부터 7×7까지 1×1, 3×3, 5×5, 7×7이 된다. maxout과 같은 경쟁 방식이어서, 위치마다 여러 수용 영역의 응답 가운데 가장 큰 것이 출력으로 선택된다. 저자들은 이 구조가 서로 다른 수용 영역 중 견고한 특징 맵을 고르도록 네트워크를 강제한다고 설명한다. 입자 크기·형태가 변하는 상황을 겨냥한 설계다.

![TR 모듈의 복원기 구조](/assets/img/posts/desnownet-context-aware-deep-network-for-snow-re/fig5.png){: w="500" }
_그림 3. TR 모듈의 복원기 서브모듈(원문 Fig. 5). SE와 AE가 각각 $\hat{\mathbf{z}}$와 $\mathbf{a}$를 만들고, 입력 $\mathbf{x}$와 결합해 $\mathbf{y}'$을, 다시 $\mathbf{y}'$과 결합해 RG 모듈의 입력 특징을 만든다._

RG의 복원기 $R_r$은 같은 커널 집합을 쓰지만, 출력을 모으는 방식이 다르다.

$$
\mathbf{r} = R_r(D_r(\mathbf{f}_c)) = \Sigma_\beta(\mathbf{f}_r) = \sum_{n=1}^{\beta} \mathrm{conv}_{2n-1}(\mathbf{f}_r) \tag{6}
$$

pyramid sum $\Sigma_\beta$도 식 (4)와 같은 $\mathrm{conv}_1, \dots, \mathrm{conv}_{2\beta-1}$ 출력을 다룬다. 다만 하나를 고르지 않고 모두 더해 다중 스케일 특징을 한꺼번에 반영한다. 구현 설정에서도 식 (4)와 (6)의 $\beta$는 같은 4다. 두 구조 모두 5×5와 7×7 커널은 1×5, 1×7 크기의 벡터 커널로 구현했다.

저자들은 $\mathbf{r}$에 pyramid maxout을 쓰지 않은 이유로 두 가지를 든다. 첫째, $\mathbf{y}'$을 공정하게 보정하려면 $\mathbf{r}$이 평균 0인 분포를 가져야 하는데(그림 4(b)), maxout은 이 성질을 해친다. 둘째, 두 연산은 지향점이 다르다. maxout은 여러 스케일에 걸친 특징의 견고함에 초점을 두고, pyramid sum은 모든 스케일의 시각적 지각을 동시에 모사하려 한다. 첫 번째 이유는 식 (4)와 (6)의 차이로도 읽을 수 있다. 원소별 최댓값은 어느 분기의 출력보다도 작아지지 않는다. 그래서 각 분기 출력이 평균 0 근처라도 최댓값의 평균은 양의 방향으로 밀리기 쉽다. 합에는 이런 한쪽 방향의 선택이 없다.

![a⊙ẑ와 r의 히스토그램](/assets/img/posts/desnownet-context-aware-deep-network-for-snow-re/fig6.png){: w="600" }
_그림 4. 그림 2(b)와 (d)의 히스토그램(원문 Fig. 6). (a)는 $\mathbf{a}\odot\hat{\mathbf{z}}$의 RGB 채널별 분포로, 저자들은 여기서 미세한 색 차이를 읽는다. (b)는 $\mathbf{r}$의 분포로, 평균 0이어야 한다는 주장의 근거로 쓰인다._

Table 5는 SE·AE의 maxout을 다른 구조로 바꾼 비교이며, SE·AE 쪽 선택을 뒷받침한다. 비교 대상인 conv3×3는 특징 맵의 차원을 다음 층에 맞추기만 하는 기본 층이다.

| SE·AE 구조 | PSNR (dB) | SSIM |
|---|---:|---:|
| conv3×3 | 28.2275 | 0.9155 |
| pyramid sum | 28.5529 | 0.9232 |
| pyramid maxout | 30.1741 | 0.9303 |

pyramid sum은 conv3×3와 비슷한 수준에 머물렀다. 저자들은 그 이유로 두 가지 가능성을 든다. 눈 입자 크기·형태의 변화를 반영하지 못했거나, 이 작업에 필요한 민감도가 부족했다는 것이다. 또 $\hat{\mathbf{z}}$와 $\mathbf{a}$는 시각적 품질보다 정확도가 중요한 값이어서 pyramid sum의 성질이 필요 없다고 덧붙인다. 반대 방향, 즉 RG에 maxout을 넣은 비교는 Table 4~8에 없다. 잔차 쪽 선택은 위의 두 이유와 그림 4(b)의 분포로 설명된다.

SE·AE 출력의 활성화 함수도 결과를 크게 바꾼다(Table 8). Sigmoid를 쓰면 27.8894 dB / 0.8985, PReLU를 쓰면 30.1741 dB / 0.9303이다. 구현할 때는 이 선택이 정의역 문제와 이어진다. $\hat{\mathbf{z}}$는 $[0,1]$로 정의되고, 식 (5)도 $\hat{z}_i < 1$과 $\hat{z}_i = 1$ 두 경우만 다룬다. Sigmoid는 출력을 0과 1 사이로 묶지만 PReLU에는 상한이 없다. 그런데 정의역을 벗어난 원소(예: $\hat{z}_i > 1$)를 어떻게 처리하는지는 3장과 5.1절 어디에도 나오지 않으므로, 재현할 때 범위 처리 방식을 명시적으로 정해야 한다.

## max-pooling 피라미드 손실과 정답 없이 학습되는 색수차 맵

저자들의 문제 제기는 원소별 유클리드 손실에서 출발한다. 이 손실은 한 스케일에서만 차이를 재므로, 사람이 여러 거리에서 보는 상황을 모사하지 못하고 부자연스러운 아티팩트를 남긴다는 것이다. Johnson 등은 손실 네트워크의 특정 층에서 손실을 재는 방식으로 이 문제를 다뤘다. 저자들은 이 아이디어를 가벼운 피라미드 손실로 옮겼다. 식 (7)은 max-pooling과 제곱 L2 거리만으로 구성된다.

$$
\mathfrak{L}(\mathbf{m}, \hat{\mathbf{m}}) = \sum_{i=0}^{\tau} \big\lVert P_{2^i}(\mathbf{m}) - P_{2^i}(\hat{\mathbf{m}}) \big\rVert_2^2 \tag{7}
$$

$\mathbf{m}$과 $\hat{\mathbf{m}}$은 같은 크기의 두 이미지다. $P_n$은 커널 $n\times n$, stride $n\times n$인 겹치지 않는 max-pooling이고, $\tau$가 피라미드의 깊이를 정한다. 레벨 $i$의 커널 크기가 $2^i$이므로 $i=0$ 항은 1×1 풀링이다. 이는 풀링하지 않은 원소별 제곱 L2 거리와 같다. 레벨이 올라가면 $2^i\times 2^i$ 블록 안의 최댓값만 비교한다. 그래서 블록 내부의 정확한 위치 차이에는 둔감해지고 거친 구조를 보게 된다. 여러 관찰 거리를 흉내 낸다는 저자들의 설명은 이 구조로 읽을 수 있다. 5.1절의 구현 설정에는 $\tau$ 값이 나오지 않는다.

전체 손실은 세 출력에 이 손실을 걸고 가중치 정규화를 더한 것이다.

$$
\mathcal{L}_{overall} = \mathcal{L}_{\mathbf{y}'} + \mathcal{L}_{\hat{\mathbf{y}}} + \lambda_{\hat{\mathbf{z}}}\mathcal{L}_{\hat{\mathbf{z}}} + \lambda_{\mathbf{w}}\|\mathbf{w}\|_2^2 \tag{8}
$$

$$
\mathcal{L}_{\hat{\mathbf{z}}} = \mathfrak{L}(\mathbf{z}, \hat{\mathbf{z}}),\quad \mathcal{L}_{\hat{\mathbf{y}}} = \mathfrak{L}(\mathbf{y}, \hat{\mathbf{y}}),\quad \mathcal{L}_{\mathbf{y}'} = \mathfrak{L}(\mathbf{y}, \mathbf{y}') \tag{9}
$$

$\mathbf{z}$와 $\mathbf{y}$는 각각 마스크와 눈 없는 이미지의 정답이고, $\mathbf{w}$는 DesnowNet 전체의 가중치다. $\mathbf{y}'$과 $\hat{\mathbf{y}}$의 손실은 같은 비중을 갖는다. $\lambda_{\hat{\mathbf{z}}}$는 두 눈 없는 추정에 대한 마스크 손실의 비중을, $\lambda_{\mathbf{w}}$는 L2 정규화의 비중을 정한다. 구현값은 $\lambda_{\hat{\mathbf{z}}} = 3$, $\lambda_{\mathbf{w}} = 5\times10^{-4}$다.

각 항의 역할은 식 (2)와 함께 보면 드러난다. $\mathcal{L}_{\hat{\mathbf{y}}}$만 있으면 합 $\mathbf{y}'+\mathbf{r}$만 제약되므로, TR과 RG가 일을 어떻게 나누는지는 손실로 정해지지 않는다. 나머지 두 항이 이 분담을 잡는다. $\mathcal{L}_{\mathbf{y}'}$은 TR의 출력을 정답 $\mathbf{y}$에 따로 묶고, $\mathcal{L}_{\hat{\mathbf{z}}}$는 $\hat{\mathbf{z}}$를 합성 때 알려진 마스크 $\mathbf{z}$에 묶는다. 반면 $\mathbf{a}$에는 정답 항이 없다. Snow100K의 학습 샘플이 $(\mathbf{x}_i, \mathbf{y}_i, \mathbf{z}_i)$ 묶음이기 때문이다. 그래서 $\mathbf{a}$는 식 (5)를 거친 $\mathbf{y}'$과 그 뒤의 $\hat{\mathbf{y}}$를 통해서만 간접적으로 학습된다. 그림 4(a)의 채널별 색 차이도 이렇게 간접적으로 학습된 결과다. $\mathbf{a}$가 물리적인 눈의 색과 일치하는지는 손실이 직접 강제하지 않는다.

손실 형태의 비교는 Table 7에 있다. 단일 스케일 L2 손실은 29.223 dB / 0.9127, 피라미드 L2 손실은 30.1741 dB / 0.9303이다. 원문은 비교 대상을 한 스케일의 특징만 쓰는 L2 손실로 설명한다. 이것이 식 (7)의 $i=0$ 항만 남긴 손실과 같다면, 두 행의 차이는 거친 레벨 항을 더한 효과로 해석할 수 있다.

## Snow100K: base mask 5,800장을 겹쳐 만든 합성 눈

눈 제거용 공개 데이터셋이 없어서 저자들은 Snow100K를 구축했다. 구성 요소는 네 가지다.

- 합성 눈 이미지 $\mathbf{x}_i$ 10만 장
- 이에 대응하는 눈 없는 정답 $\mathbf{y}_i$
- 눈 마스크 $\mathbf{z}_i$
- 실제 눈 사진 1,329장

정답 이미지와 실제 눈 사진은 Flickr API로 내려받았고, 사람이 직접 눈 없는 사진과 눈 사진으로 분류했다. 모든 이미지는 긴 변을 640픽셀로 맞추고 종횡비를 유지했다.

눈은 PhotoShop으로 만든 base mask 5.8k장으로 합성한다. 각 base mask에는 Small·Medium·Large 중 한 가지 크기의 입자만 들어 있다. 같은 크기 안에서도 밀도·형태·낙하 궤적·투명도는 서로 다르게 해 변화를 늘렸다.

| 입자 크기 | Small | Medium | Large |
|---|---:|---:|---:|
| base mask 수 | 3,800 | 1,600 | 400 |

![입자 크기별 base mask 예시](/assets/img/posts/desnownet-context-aware-deep-network-for-snow-re/fig7.png){: w="700" }
_그림 5. Small·Medium·Large base mask 예시(원문 Fig. 7). 하위셋마다 이 범주들을 다르게 조합한다._

합성 이미지는 눈의 양에 따라 세 하위셋으로 나뉜다.

| 하위셋 | 겹치는 base mask | 학습 | 테스트 |
|---|---|---:|---:|
| Snow100K-S | Small 범주에서 무작위 1장 | 16,643 | 16,611 |
| Snow100K-M | Small 범주에서 무작위 1장 + Medium 범주에서 1장 | 16,622 | 16,588 |
| Snow100K-L | Small·Medium·Large 세 범주 각각에서 무작위로 고른 base mask 3장 | 16,735 | 16,801 |

겹칠 때는 무작위 요소 두 가지가 더 들어간다. 첫째, 눈의 밝기는 $[\max(\mathbf{y}_i)\times 0.7,\ \max(\mathbf{y}_i)]$ 구간에서 무작위로 정한다. 둘째, base mask가 정답 이미지보다 크므로 $\mathbf{y}_i$와 같은 크기의 패치를 무작위로 잘라 겹친다.

합성 이미지가 실제처럼 보이는지는 사용자 조사로 확인했다. 정답 이미지 중에는 눈 합성에 맞지 않는 조건에서 찍힌 사진도 있다. 실내 사진이나 해가 뜬 하늘 아래의 야외 사진이 그 예다. 그래서 공정한 비교를 위해 의미상 그럴듯한 합성 이미지 500장을 따로 모아 조사에 썼다. 조사 한 번에는 무작위로 고른 눈 이미지 30장을 보여 주고, 각각이 합성인지 실제인지 답하게 했다. 참여자는 117명이다. 이미지를 무작위로 고르므로 조사마다 합성 이미지와 실제 이미지의 수가 다를 수 있다.

| 제시된 이미지 | 합성으로 판정 | 실제로 판정 | 계 |
|---|---:|---:|---:|
| 합성 이미지 | 1057 | 589 | 1646 |
| 실제 이미지 | 698 | 1166 | 1864 |
| 계 | 1755 | 1755 | |

합성 이미지를 합성이라고 맞힌 재현율(recall)은 64.2%다. 저자들은 이 값이 구분이 불가능한 이상적인 경우인 50%에 가깝다고 해석한다. 반대로 실제 사진이 제시된 1864건 중 698건은 합성으로 판정되었다. 이 조사는 따로 모은 500장에 대한 결과다. 저자들 스스로 정답 이미지 중 일부가 합성에 맞지 않을 수 있다고 밝혔으므로, 조사 결과가 10만 장 전체의 사실성을 그대로 대표한다고 보기는 어렵다.

## 64×64 패치·배치 5로 돌리는 DesnowNet 학습 루프

학습 샘플은 Snow100K 학습셋에서 무작위로 잘라낸 64×64 패치다. 배치 크기는 5, 옵티마이저는 학습률 $3\times10^{-5}$의 Adam이고, 가중치는 Xavier 초기화로 시작한다. 아래 의사코드는 식 (2)~(9)를 학습 한 단계의 순서로 늘어놓은 것이다.

```python
# 의사코드. D_t, D_r: 식 (3)의 디스크립터 / SE, AE: 식 (4)의 pyramid maxout + 출력 PReLU
# R_r: 식 (6)의 pyramid sum / pyr_l2: 식 (7)의 피라미드 손실(τ 값은 원문에 없음)
# x, y: (p, q, 3), 값 범위 [0, 1] / z: (p, q, 1)

def forward(x, training):
    f_t = D_t(x)                                  # Inception-v4 Φ(x) 위에 dilation pyramid
    z_hat = SE(f_t)                               # (p, q, 1)
    a = AE(f_t)                                   # (p, q, 3)
    # z_hat이 [0, 1]을 벗어나는 원소의 처리는 원문에 없으므로 재현 시 따로 정한다
    full = (z_hat == 1)                           # 식 (5)의 두 번째 분기
    safe = where(full, 1, 1 - z_hat)              # 나눗셈 전에 분모 0을 치환
    y_prime = where(full, x, (x - a * z_hat) / safe)   # 식 (5), z_hat은 세 채널에 공통으로 곱한다
    f_c = concat(y_prime, z_hat, a)               # RG 입력
    r = R_r(D_r(f_c))                             # (p, q, 3), 식 (6)
    y_hat = y_prime + r                           # 식 (2)
    if not training:
        y_hat = clip(y_hat, 0, 1)                 # 추론에서만 자른다
    return y_prime, y_hat, z_hat

def loss(y, z, y_prime, y_hat, z_hat, w):
    return (pyr_l2(y, y_prime) + pyr_l2(y, y_hat)     # 식 (9)의 L_y', L_ŷ
            + 3.0 * pyr_l2(z, z_hat)                  # λ_ẑ = 3
            + 5e-4 * sq_l2_norm(w))                   # λ_w = 5e-4, 식 (8)
```

> 식 (5)의 두 분기를 모두 계산한 뒤 하나를 고르는 방식으로 구현하면, $\hat{z}_i = 1$인 원소에서 분모가 0이 된다. 위 의사코드처럼 나눗셈 전에 해당 원소를 걸러야 한다. $[0,1]$ 클리핑은 추론 경로에만 둔다.
{: .prompt-warning }

5×5와 7×7 커널을 1×5, 1×7 벡터 커널로 구현한 목적은 정확도를 떨어뜨리지 않고 속도를 높이는 것이며, 저자들은 Inception-v4 논문을 근거로 든다. 그런데 1×5 커널 하나만으로는 5×5 수용 영역을 덮지 못한다. 5.1절에는 세로 방향 커널과의 조합이 나오지 않으므로, 재현할 때 확인해야 하는 구현 세부다.

## 재구현한 DerainNet·DehazeNet·DeepLab과의 Snow100K 비교

비교 대상은 세 방법이다. DerainNet과 DehazeNet은 학습 기반 대기 입자 제거 방법이고, DeepLab은 의미 분할 방법이다. 저자들은 이들의 일반화 능력과 각 분야에서의 시각적 품질을 선택 이유로 든다. 소스 코드가 없어서 세 방법을 기본 파라미터로 재구현했고, 눈 제거에 맞춰 다음처럼 바꿨다.

- DerainNet: 눈 없는 정답 $\mathbf{y}$의 디테일 부분을 정답으로 학습한다.
- DehazeNet: 눈 마스크 $\mathbf{z}$를 정답으로 학습한다. 원래 네트워크 설계에 맞추기 위해 RG 모듈을 쓰지 않고, 추정한 $\hat{\mathbf{z}}$를 식 (5)에 넣어 $\hat{\mathbf{y}}$를 바로 계산한다.
- DeepLab: DeepLab-lfov 버전을 $\mathbf{z}$로 학습하고, 추정한 $\hat{\mathbf{z}}$를 식 (5)에 넣어 $\hat{\mathbf{y}}$를 만든다.

식 (5)에는 $\mathbf{a}$도 필요하지만, 5.3절은 기준선에 $\mathbf{a}$를 어떻게 주었는지 밝히지 않는다. 따라서 아래 수치는 원래 방법 그대로와의 비교가 아니라, 저자들이 눈 제거용으로 바꾼 구현과의 비교로 읽어야 한다.

Snow100K 테스트셋 전체에 대한 결과는 Table 9와 같다. 단위는 PSNR(dB)과 SSIM이다. Synthesized data 행은 합성 입력 $\mathbf{x}$와 정답 $\mathbf{y}$의 유사도로, 아무것도 지우지 않았을 때의 기준점이다. Overall은 전체 테스트셋에 대한 평균이다.

| 방법 | S PSNR | S SSIM | M PSNR | M SSIM | L PSNR | L SSIM | Overall PSNR | Overall SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Synthesized data | 25.1026 | 0.8627 | 22.8238 | 0.838 | 18.6777 | 0.7332 | 22.1876 | 0.8109 |
| DerainNet | 25.7457 | 0.8699 | 23.3669 | 0.8453 | 19.1831 | 0.7495 | 22.7652 | 0.8216 |
| DehazeNet | 24.9605 | 0.8832 | 24.1646 | 0.8666 | 22.6175 | 0.7975 | 23.9091 | 0.8488 |
| DeepLab | 25.9472 | 0.8783 | 24.3677 | 0.8572 | 21.2931 | 0.7747 | 23.8693 | 0.8367 |
| DesnowNet | 32.3331 | 0.95 | 30.8682 | 0.9409 | 27.1699 | 0.8983 | 30.1121 | 0.9296 |

Overall에서 입력은 22.1876 dB / 0.8109이고, DesnowNet은 이를 30.1121 dB / 0.9296으로 끌어올렸다. 저자들이 2위로 꼽은 DehazeNet은 23.9091 dB / 0.8488이다. DesnowNet의 Overall PSNR 30.1121 dB는 ablation 표의 전체 모델 값 30.1741 dB와 다르다. ablation은 6k 샘플을, Table 9는 테스트셋 전체를 쓰므로 평가 집합의 차이로 볼 수 있다. 하위셋별로 보면 기준선 사이의 순위가 일정하지 않은 지점도 있다.

- DerainNet은 모든 하위셋에서 입력보다 PSNR이 조금 높을 뿐이다(S 25.1026 → 25.7457, M 22.8238 → 23.3669, L 18.6777 → 19.1831).
- Snow100K-S에서 DehazeNet은 PSNR과 SSIM이 엇갈린다. PSNR 24.9605 dB는 입력의 25.1026 dB보다 낮지만, SSIM 0.8832는 입력의 0.8627보다 높다.
- PSNR 기준으로 S와 M에서는 DeepLab이 DehazeNet보다 높다(25.9472 대 24.9605, 24.3677 대 24.1646). 입력 PSNR이 가장 낮은 L에서는 DehazeNet이 높다(22.6175 대 21.2931).
- 모든 방법의 PSNR과 SSIM이 S에서 L로 갈수록 낮아진다. DesnowNet의 PSNR도 32.3331 dB에서 27.1699 dB로 내려간다.

정답이 없는 실제 눈 사진에서는 원문 Fig. 9의 정성 비교로 각 방법의 $\hat{\mathbf{y}}$를 비교한다. 저자들의 관찰은 다음과 같다.

- DerainNet은 눈을 거의 지우지 못한다. 공간 주파수에 대한 강한 가정 때문이다.
- DehazeNet은 반투명한 눈과 불투명한 눈을 상당수 지우지만 뚜렷한 아티팩트를 남긴다.
- DeepLab은 그보다 강한 아티팩트를 남기고, 불투명한 눈 자리에 검은 점도 남긴다.
- DesnowNet은 아티팩트가 가장 적고 시각적으로 가장 나은 결과를 냈다고 보고한다.

마스크 추정 자체의 정확도는 Table 10에서 $\mathbf{z}$와 $\hat{\mathbf{z}}$를 비교해 잰다. DerainNet은 중간 확률 추정이 없어 이 비교에서 제외되었다.

| 방법 | PSNR (dB) | SSIM |
|---|---:|---:|
| DehazeNet | 19.622 | 0.3271 |
| DeepLab | 18.8679 | 0.2942 |
| DesnowNet | 22.0054 | 0.5662 |

SSIM의 차이가 특히 크다. 저자들은 이를 공간 주파수·궤적·반투명도와 입자 크기·형태의 변화를 해석하는 능력 덕분이라고 설명한다. 원문 Fig. 10(f)에서 DehazeNet은 가는 눈 입자만 잡아낸다. 그림 6의 DeepLab 마스크는 크기가 다른 입자를 기술하지만 작은 입자를 놓친다. 저자들은 그 원인을 다운샘플링 설계로 공간 정보를 많이 잃은 데서 찾는다. DesnowNet에서 공간 정보 보존을 이유로 든 설계는 두 가지다. Inception-v4의 풀링 stride를 1로 둔 것과 DP에서 합 대신 이어 붙이기를 택한 것이다. 저자들의 DeepLab 해석은 이 설계들과 같은 방향의 설명이지만, Table 4~8에는 stride 설정만 바꾼 비교가 없다.

![합성 이미지에서 DeepLab과 DesnowNet의 ŷ와 ẑ](/assets/img/posts/desnownet-context-aware-deep-network-for-snow-re/fig10.jpg){: w="650" }
_그림 6. 합성 이미지에 대한 DeepLab과 DesnowNet의 결과(원문 Fig. 10의 (c)·(d)·(g)·(h) 패널). 위 행은 복원 결과 $\hat{\mathbf{y}}$, 아래 행은 추정 마스크 $\hat{\mathbf{z}}$다. 원문 Fig. 10의 입력·합성 마스크·DehazeNet 패널은 이 그림에 없다._

## 실제 사진의 얼룩 아티팩트와 합성 테스트셋에 묶인 평가

DesnowNet은 실제 사진에서 얼룩 같은(speckle-like) 아티팩트를 만들기도 한다. 저자들은 주된 원인으로 배경 조건을 든다. 눈에 가려지지 않은 배경이 복잡하거나 흐릿해서 가려진 영역을 복원하기 어려웠다는 것이다. 저자들은 이 작업의 본래 목적이 내리는 눈에 가려진 사람과 그 행동 같은 디테일을 구분하는 데 있다고 설명한다. 대부분의 경우 이 아티팩트가 그 목적을 해치지 않는다고 보지만, 결론에서는 더 나은 시각 품질을 위한 향후 연구 과제로 남긴다.

![실제 사진에서의 실패 사례](/assets/img/posts/desnownet-context-aware-deep-network-for-snow-re/fig11.jpg){: w="700" }
_그림 7. 실패 사례(원문 Fig. 11의 두 사례 중 하나). 왼쪽이 실제 눈 사진 $\mathbf{x}$, 오른쪽이 DesnowNet의 $\hat{\mathbf{y}}$다._

수치 결과도 이 범위 안에서 읽어야 한다. Table 4~10의 수치는 모두 Snow100K의 합성 테스트 이미지에서 나왔다. 실제 눈 사진에는 눈 없는 정답이 없어서 원문 Fig. 9와 Fig. 11 같은 정성 비교로만 다뤄진다. 합성 데이터의 사실성은 따로 모은 500장에 대한 사용자 조사로 확인되었다. 1장의 Google Vision API 예시는 한 장의 사진에 대한 시연이며, 눈 제거가 인식 성능을 얼마나 바꾸는지 측정한 표는 없다. 연산량이나 추론 시간을 비교한 표도 없다.

저자들은 결론에서 이 방법을 단일 이미지에서 눈 입자를 제거하는 첫 학습 기반 방법으로 소개한다. 5장 실험 서두에서는 데이터셋·소스 코드·학습된 가중치를 프로젝트 웹사이트에 공개할 예정이라고 밝혔다.
