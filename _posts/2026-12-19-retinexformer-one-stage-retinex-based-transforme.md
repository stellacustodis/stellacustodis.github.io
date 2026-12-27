---
title: "Retinexformer: One-stage Retinex-based Transformer for Low-light Image Enhancement"
seo_title: "Retinexformer 논문 리뷰: 한 단계 Transformer로 저조도 영상 개선"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/retinexformer-one-stage-retinex-based-transforme/
categories:
  - AI
  - Paper Review
tags: [paper-review, low-light-enhancement, retinex, transformer, image-restoration]
description: "Retinex 식에 섭동 항을 넣어 조도 추정과 손상 복원을 한 단계로 학습하는 ORF와, 채널 맵을 토큰으로 삼아 공간 크기에 선형인 비용으로 동작하는 조도 유도 어텐션 IG-MSA를 식과 실험으로 정리한다."
related: [global-structure-aware-diffusion-process-for-low, diffusion-models-for-image-restoration-and-enhan]
paper:
  authors: "Yuanhao Cai, Hao Bian, Jing Lin, Haoqian Wang, Radu Timofte, Yulun Zhang"
  venue: "ICCV 2023"
  presentation: "Poster"
  institutions: ["Tsinghua University", "ETH Zurich"]
  notable_authors: ["Radu Timofte"]
  code: "https://github.com/caiyuanhao1998/Retinexformer"
---

Retinexformer는 저조도 영상 향상(low-light image enhancement)을 위해 Retinex 분해 식에 섭동(perturbation) 항을 넣는다. 이 섭동 항은 어두운 촬영 조건에서 생긴 손상과 영상을 밝히는 과정에서 생긴 손상을 식 안에 표현한다. 조도 추정기가 입력을 먼저 밝히고, Transformer 복원기가 남은 손상을 지운다. 두 모듈은 한 번의 end-to-end 학습으로 훈련된다. 복원기의 자기 어텐션(self-attention)은 채널 맵 하나를 토큰으로 삼아 비용을 공간 크기에 선형으로 묶고, 조도 추정기가 만든 특징으로 값(value)을 조절한다. 논문은 결과를 네 가지로 제시한다. 정답 영상이 있는 8개 벤치마크에서는 정량 지표를 보고하며, Table 1의 7개는 PSNR·SSIM, FiveK는 PSNR이다. 이 밖에 정답이 없는 5개 데이터셋의 시각 비교, 사용자 평가, 저조도 객체 검출 결과가 있다.

## Retinex 계열 방법이 남긴 손상 모델링과 다단계 학습 문제

논문은 기존 저조도 향상 방법을 세 갈래로 정리한다. 히스토그램 평활화(histogram equalization)와 감마 보정(gamma correction) 같은 단순 방법은 밝기와 대비를 직접 키운다. 그러나 조도 요인을 거의 고려하지 않아 실제 정상 조도 장면과 지각적으로 어긋난 결과를 낸다. 전통적인 Retinex 방법은 영상을 반사(reflectance)와 조도(illumination)로 분해하고 반사 성분을 향상 결과로 본다. 예를 들어 Guo 등의 방법은 초기 조도 맵에 구조 사전(structure prior)을 부여해 조도 맵을 다듬는다. 이 계열은 입력에 노이즈와 색 왜곡이 없다고 가정하기 때문에, 실제 노출 부족 장면에서는 노이즈를 키우거나 국소적으로 색을 왜곡한다. 또 수작업으로 설계한 사전에 의존하므로 파라미터 조정이 까다롭고 일반화 능력이 약하다.

딥러닝 방법도 두 갈래로 나뉜다. 첫째 갈래의 CNN은 저조도 영상에서 정상 조도 영상으로 가는 사상을 직접 학습한다. 논문은 이 방식에 해석 가능성과 이론적으로 보장된 성질이 부족하다고 본다. 둘째 갈래인 RetinexNet과 KinD 계열은 Retinex 분해에서 출발한다. 이 방법들은 분해, 반사 성분 노이즈 제거, 조도 조정에 서로 다른 CNN을 쓰고, 각 CNN을 따로 학습한 뒤 연결해 미세조정한다. 논문은 이 다단계 학습을 번거롭고 시간이 드는 과정으로 지적한다. DeepUPE는 조도 맵을 직접 예측하는 1단계 Retinex CNN이다. 그러나 손상 요인을 고려하지 않으므로, 노출 부족 사진을 밝힐 때 노이즈와 색 왜곡이 증폭된다.

CNN 기반 방법 전반의 한계로 논문은 장거리 의존성(long-range dependency)과 비국소 자기 유사성(non-local self-similarity)을 포착하기 어렵다는 점을 든다. Transformer가 대안이 될 수 있지만, 기존 vision Transformer를 그대로 적용하면 계산량이 입력 공간 크기의 제곱에 비례한다. 그래서 CNN-Transformer 혼합 구조인 SNR-Net은 U자형 CNN의 가장 낮은 해상도에 전역 Transformer 층 하나만 둔다. Retinexformer는 손상을 고려하지 않는 Retinex 모델과 다단계 학습이라는 앞의 두 문제를 ORF(One-stage Retinex-based Framework)로 다룬다. 어텐션 비용 문제는 IG-MSA(Illumination-Guided Multi-head Self-Attention)로 다룬다.

## 섭동 항을 넣은 Retinex 식에서 light-up map이 나오기까지

Retinex 모델은 저조도 영상 $\mathbf{I}\in\mathbb{R}^{H\times W\times 3}$을 반사 영상 $\mathbf{R}\in\mathbb{R}^{H\times W\times 3}$과 조도 맵 $\mathbf{L}\in\mathbb{R}^{H\times W}$의 원소별 곱으로 쓴다.

$$\mathbf{I} = \mathbf{R}\odot\mathbf{L} \tag{1}$$

$\mathbf{L}$은 단일 채널이므로, 차원으로 보면 세 색 채널에 같은 조도 값이 곱해진다. 논문은 식 (1)이 손상 없는 $\mathbf{I}$를 가정한다는 점을 문제로 삼고, 손상의 원인을 둘로 나눈다. 첫째, 어두운 장면을 찍을 때 쓰는 높은 ISO와 장노출 설정이 노이즈와 아티팩트를 만든다. 둘째, 영상을 밝히는 과정이 이 노이즈와 아티팩트를 증폭하고 노출 부족·과다와 색 왜곡을 일으킨다. 논문은 이를 반영하려고 $\mathbf{R}$과 $\mathbf{L}$에 각각 섭동 $\hat{\mathbf{R}}\in\mathbb{R}^{H\times W\times 3}$, $\hat{\mathbf{L}}\in\mathbb{R}^{H\times W}$를 더한다.

$$\begin{aligned}\mathbf{I} &= (\mathbf{R}+\hat{\mathbf{R}})\odot(\mathbf{L}+\hat{\mathbf{L}}) \\ &= \mathbf{R}\odot\mathbf{L} + \mathbf{R}\odot\hat{\mathbf{L}} + \hat{\mathbf{R}}\odot(\mathbf{L}+\hat{\mathbf{L}})\end{aligned}\tag{2}$$

논문은 선행 연구들과 같이 $\mathbf{R}$을 잘 노출된 영상으로 본다. 그리고 $\bar{\mathbf{L}}\odot\mathbf{L}=\mathbf{1}$을 만족하는 light-up map $\bar{\mathbf{L}}$을 식 (2)의 양변에 원소별로 곱한다. 그러면 첫 항 $\mathbf{R}\odot\mathbf{L}\odot\bar{\mathbf{L}}$이 $\mathbf{R}$로 바뀌고 다음 식을 얻는다.

$$\mathbf{I}\odot\bar{\mathbf{L}} = \mathbf{R} + \mathbf{R}\odot(\hat{\mathbf{L}}\odot\bar{\mathbf{L}}) + (\hat{\mathbf{R}}\odot(\mathbf{L}+\hat{\mathbf{L}}))\odot\bar{\mathbf{L}} \tag{3}$$

논문은 두 섭동 항의 의미를 이렇게 정한다. $(\hat{\mathbf{R}}\odot(\mathbf{L}+\hat{\mathbf{L}}))\odot\bar{\mathbf{L}}$은 어둠 속에 숨어 있던 노이즈와 아티팩트가 $\bar{\mathbf{L}}$에 의해 증폭된 성분이다. $\mathbf{R}\odot(\hat{\mathbf{L}}\odot\bar{\mathbf{L}})$은 조도 추정 오차 $\hat{\mathbf{L}}$이 밝히는 과정을 거쳐 노출 부족·과다와 색 왜곡으로 나타난 성분이다. 셋째 항에서 관측 영상의 노이즈 성분 $\hat{\mathbf{R}}\odot(\mathbf{L}+\hat{\mathbf{L}})$에는 $\bar{\mathbf{L}}$이 곱해진다. $\bar{\mathbf{L}}\odot\mathbf{L}=\mathbf{1}$이므로 $\mathbf{L}$이 작은 어두운 위치일수록 곱해지는 값이 크다. 논문은 두 항을 전체 손상 항 $\mathbf{C}\in\mathbb{R}^{H\times W\times 3}$으로 묶어, 밝혀진 영상(lit-up image)을 다음처럼 쓴다.

$$\mathbf{I}_{lu} = \mathbf{I}\odot\bar{\mathbf{L}} = \mathbf{R}+\mathbf{C} \tag{4}$$

이 식을 바탕으로 ORF는 조도 추정기(illumination estimator) $\mathcal{E}$와 손상 복원기(corruption restorer) $\mathcal{R}$을 잇는다. 복원기 $\mathcal{R}$과 반사 영상 $\mathbf{R}$은 서로 다른 기호다.

$$(\mathbf{I}_{lu},\mathbf{F}_{lu}) = \mathcal{E}(\mathbf{I},\mathbf{L}_p),\qquad \mathbf{I}_{en} = \mathcal{R}(\mathbf{I}_{lu},\mathbf{F}_{lu}) \tag{5}$$

$\mathbf{L}_p\in\mathbb{R}^{H\times W}$는 조도 사전 맵이며, 각 화소에서 채널 방향 평균을 낸 $\mathrm{mean}_c(\mathbf{I})$로 정의한다. $\mathcal{E}$는 밝혀진 영상 $\mathbf{I}_{lu}$와 light-up 특징 $\mathbf{F}_{lu}\in\mathbb{R}^{H\times W\times C}$를 출력한다. $\mathcal{R}$은 이 둘을 받아 향상 영상 $\mathbf{I}_{en}\in\mathbb{R}^{H\times W\times 3}$을 만든다.

추정기 $\mathcal{E}$의 구조는 짧다. $\mathbf{I}$와 $\mathbf{L}_p$를 이어 붙인 입력을 conv1×1로 섞고, depth-wise separable conv9×9로 $\mathbf{F}_{lu}$를 만든다. 이어서 conv1×1로 $\mathbf{F}_{lu}$를 모아 $\bar{\mathbf{L}}\in\mathbb{R}^{H\times W\times 3}$을 출력한다. 큰 커널을 쓰는 이유에 대해 논문은 잘 노출된 영역이 노출 부족 영역에 의미적 문맥을 제공할 수 있으므로 조도가 다른 영역 사이의 상호작용을 모델링하려 한다고 설명한다. $\bar{\mathbf{L}}$을 단일 채널이 아니라 3채널 RGB 텐서로 둔 이유로는 색 향상을 위해 RGB 채널 간 비선형성을 표현하는 능력을 높이려는 것을 든다.

추정 대상을 $\mathbf{L}$이 아닌 $\bar{\mathbf{L}}$로 잡은 데에도 이유가 있다. $\mathbf{L}$을 추정하면 밝힌 영상을 원소별 나눗셈 $\mathbf{I}./\mathbf{L}$로 얻어야 한다. 텐서 값은 매우 작거나 0이 될 수 있으므로, 나눗셈은 오버플로를 일으키기 쉽고 연산 과정의 작은 오차를 증폭해 추정을 부정확하게 만든다는 것이 논문의 설명이다. 논문은 이전 Retinex 기반 딥러닝 방법이 식 (2)의 $\hat{\mathbf{R}}$, 즉 반사 영상 쪽 노이즈 억제에 집중하고 조도 쪽 오차 $\hat{\mathbf{L}}$을 간과했다고도 지적한다. 그 결과 밝히는 과정에서 노출 이상과 색 왜곡이 생긴다는 것이다. ORF는 두 종류의 손상을 모두 $\mathcal{R}$이 복원하도록 설계되었다.

## 세 스케일 U자형 IGT와 잔차로 지우는 손상 항

IGT(Illumination-Guided Transformer)는 ORF에서 손상 복원기 $\mathcal{R}$ 역할을 맡는 3스케일 U자형 구조다. 입력은 $\mathbf{I}_{lu}$다. 다운샘플링 갈래는 conv3×3, IGAB 1개, 특징 축소용 strided conv4×4, IGAB 2개, 다시 strided conv4×4를 거쳐 계층 특징 $\mathbf{F}_i\in\mathbb{R}^{\frac{H}{2^i}\times\frac{W}{2^i}\times 2^iC}$($i=0,1,2$)를 만든다. 스케일이 한 단계 내려갈 때마다 가로·세로는 절반이 되고 채널 수는 두 배가 된다. 가장 작은 스케일의 $\mathbf{F}_2$는 IGAB 2개를 더 지난다. 업샘플링 갈래는 이와 대칭으로 구성된다. stride 2의 deconv2×2로 특징을 키우고, 다운샘플링에서 잃은 정보는 skip 연결로 보완한다. 출력은 잔차 영상 $\mathbf{I}_{re}\in\mathbb{R}^{H\times W\times 3}$이고, 최종 결과는 $\mathbf{I}_{en}=\mathbf{I}_{lu}+\mathbf{I}_{re}$다.

식 (4)를 이 잔차 구조에 대입하면 $\mathbf{I}_{en}=\mathbf{R}+\mathbf{C}+\mathbf{I}_{re}$가 된다. $\mathbf{R}$을 잘 노출된 영상으로 보는 식 (3) 앞의 가정 아래에서 $\mathbf{I}_{en}$이 $\mathbf{R}$에 가까워지려면 $\mathbf{I}_{re}$가 $-\mathbf{C}$를 근사해야 한다. 식에서 따라 나오는 역할 분담으로 보면, 추정기는 밝기를 맞추고 복원기는 노이즈 증폭 항과 노출·색 오차 항을 한꺼번에 지우는 잔차를 맡는다.

IGT의 기본 단위인 IGAB(Illumination-Guided Attention Block)는 layer normalization(LN) 2개, IG-MSA 모듈, feed-forward network(FFN)로 구성된다. 추정기가 만든 $\mathbf{F}_{lu}$는 IGT 안의 모든 IG-MSA에 들어간다. 아래 그림 1(c)는 가장 큰 스케일의 IG-MSA를 그린 것이다. 작은 스케일에서는 stride 2의 conv4×4로 $\mathbf{F}_{lu}$를 줄여 공간 크기를 맞춘다.

![Retinexformer의 ORF, IGAB, IG-MSA 구조](/assets/img/posts/retinexformer-one-stage-retinex-based-transforme/figure2.jpg){: w="800" }
_그림 1. (a) 조도 추정기와 IGT 복원기로 구성된 ORF, (b) IGT의 기본 단위 IGAB, (c) light-up 특징을 받는 IG-MSA. 원문 Figure 2_

## 채널 맵 하나를 토큰으로 쓰는 IG-MSA

조도 특징으로 어텐션을 이끄는 근거로 논문은 한 영상 안에서도 영역마다 조도 조건이 다르다는 관찰을 든다. 어두운 영역은 손상이 심해 복원하기 어렵고, 조도가 좋은 영역은 어두운 영역을 향상하는 데 쓸 의미적 문맥을 제공할 수 있다. 그래서 조도 정보와 영역 간 상호작용을 담은 $\mathbf{F}_{lu}$를 자기 어텐션 계산에 넣는다.

입력 특징 $\mathbf{F}_{in}\in\mathbb{R}^{H\times W\times C}$는 토큰 $\mathbf{X}\in\mathbb{R}^{HW\times C}$로 reshape된 뒤 $k$개 헤드로 나뉜다.

$$\mathbf{X} = [\mathbf{X}_1, \mathbf{X}_2, \cdots, \mathbf{X}_k] \tag{6}$$

$\mathbf{X}_i\in\mathbb{R}^{HW\times d_k}$이고 $d_k=C/k$다. 헤드마다 bias 없는 fc 층 세 개로 query·key·value를 만든다.

$$\mathbf{Q}_i = \mathbf{X}_i\mathbf{W}_{\mathbf{Q}_i}^{\mathrm{T}},\quad \mathbf{K}_i = \mathbf{X}_i\mathbf{W}_{\mathbf{K}_i}^{\mathrm{T}},\quad \mathbf{V}_i = \mathbf{X}_i\mathbf{W}_{\mathbf{V}_i}^{\mathrm{T}} \tag{7}$$

$\mathbf{F}_{lu}$도 같은 방식으로 $\mathbf{Y}\in\mathbb{R}^{HW\times C}$로 reshape해 헤드별로 나눈다.

$$\mathbf{Y} = [\mathbf{Y}_1, \mathbf{Y}_2, \cdots, \mathbf{Y}_k] \tag{8}$$

헤드 $i$의 어텐션은 다음과 같다.

$$\mathrm{Attention}(\mathbf{Q}_i,\mathbf{K}_i,\mathbf{V}_i,\mathbf{Y}_i) = (\mathbf{Y}_i\odot\mathbf{V}_i)\,\mathrm{softmax}\!\left(\frac{\mathbf{K}_i^{\mathrm{T}}\mathbf{Q}_i}{\alpha_i}\right) \tag{9}$$

| 기호 | 크기 | 역할 |
|---|---|---|
| $\mathbf{X}_i$ | $HW\times d_k$ | 입력 특징의 $i$번째 헤드 |
| $\mathbf{W}_{\mathbf{Q}_i},\mathbf{W}_{\mathbf{K}_i},\mathbf{W}_{\mathbf{V}_i}$ | $d_k\times d_k$ | bias 없는 fc 층의 학습 파라미터 |
| $\mathbf{Y}_i$ | $HW\times d_k$ | $\mathbf{F}_{lu}$에서 온 조도 특징 |
| $\mathbf{K}_i^{\mathrm{T}}\mathbf{Q}_i$ | $d_k\times d_k$ | 채널 맵 사이의 유사도 |
| $\alpha_i$ | 스칼라 | 헤드마다 학습되는 스케일 |
| $\mathbf{P}$ | $HW\times C$ | 학습되는 위치 인코딩 |

$\mathbf{K}_i^{\mathrm{T}}\mathbf{Q}_i$는 $d_k\times HW$ 행렬과 $HW\times d_k$ 행렬의 곱이므로 $d_k\times d_k$ 행렬이다. 그 $(j,l)$ 원소는 $\mathbf{K}_i$의 $j$번째 열과 $\mathbf{Q}_i$의 $l$번째 열의 내적이다. 각 열은 $HW$개 위치 전체를 담은 채널 맵이다. 논문이 "단일 채널 특징 맵을 토큰으로 본다"고 할 때의 토큰이 바로 이 열이다. 행렬곱의 정의로 식 (9)를 풀면, 출력의 $l$번째 열은 $\mathbf{Y}_i\odot\mathbf{V}_i$의 열들을 softmax 행렬의 $l$번째 열 값으로 가중합한 채널 맵이다.

이 구조에서 각 항의 역할이 나뉜다. $\mathbf{Q}_i$와 $\mathbf{K}_i$는 어떤 채널 맵을 얼마나 섞을지 정하는 가중치를 만든다. 내적이 모든 위치에 걸쳐 계산되므로 이 가중치에는 영상 전역의 정보가 반영된다. $\mathbf{Y}_i$는 $\mathbf{V}_i$에 원소별로 곱해져 위치마다 섞일 값의 크기를 바꾼다. 식 (9)에서 $\mathbf{Y}_i$는 softmax 안에 들어가지 않으므로, 조도 특징은 어텐션 가중치를 바꾸지 않고 가중합되는 값을 위치별로 조절한다. $\alpha_i$는 $\mathbf{K}_i^{\mathrm{T}}\mathbf{Q}_i$의 크기를 조정하는 학습 스칼라다. 양수일 때 값이 커지면 softmax 분포가 평평해지고, 작아지면 날카로워진다.

논문은 IG-MSA가 장거리 의존성을 모델링한다고 설명한다. 식 (9)로 보면 이 전역성은 위치 쌍 사이의 가중치에서 오지 않는다. 모든 위치를 합산하는 채널 내적과 위치별 게이팅 $\mathbf{Y}_i\odot\mathbf{V}_i$에서 온다고 해석할 수 있다. $HW\times HW$ 크기의 위치 간 가중치 행렬은 만들어지지 않는다. $k$개 헤드의 출력은 이어 붙여 fc 층을 거친 뒤, 학습 파라미터인 위치 인코딩 $\mathbf{P}\in\mathbb{R}^{HW\times C}$를 더해 $\mathbf{X}_{out}\in\mathbb{R}^{HW\times C}$가 된다. 이를 reshape하면 출력 특징 $\mathbf{F}_{out}\in\mathbb{R}^{H\times W\times C}$를 얻는다.

추정기와 IG-MSA의 순서를 식 (4)~(9)에 맞춰 의사코드로 쓰면 다음과 같다.

```python
# 의사코드: 함수 이름은 연산의 종류만 뜻한다.
def illumination_estimator(I):                  # I: (H, W, 3)
    L_p = channel_mean(I)                       # (H, W)
    h = conv1x1(concat_channels(I, L_p))        # 입력 (H, W, 3+1)
    F_lu = depthwise_separable_conv9x9(h)       # (H, W, C)
    L_bar = conv1x1(F_lu)                       # (H, W, 3)
    return I * L_bar, F_lu                      # I_lu = I ⊙ L̄, 식 (4)

def ig_msa(F_in, F_lu_s, k, W_Q, W_K, W_V, alpha, fc, P):
    h, w, c = F_in.shape                        # F_lu_s는 같은 공간 크기로 맞춰 들어온다
    X = F_in.reshape(h * w, c)                  # 식 (6)
    Y = F_lu_s.reshape(h * w, c)                # 식 (8)
    d = c // k
    heads = []
    for i in range(k):
        s = slice(i * d, (i + 1) * d)
        X_i, Y_i = X[:, s], Y[:, s]             # (hw, d)
        Q = X_i @ W_Q[i].T                      # (hw, d), bias 없음
        K = X_i @ W_K[i].T
        V = X_i @ W_V[i].T
        A = softmax(K.T @ Q / alpha[i])         # (d, d), 정규화 축은 식 (9)에 명시되지 않음
        heads.append((Y_i * V) @ A)             # (hw, d)
    X_out = fc(concat_channels(heads)) + P      # (hw, c), P는 학습되는 위치 인코딩
    return X_out.reshape(h, w, c)

def retinexformer(I):
    I_lu, F_lu = illumination_estimator(I)
    I_re = igt(I_lu, F_lu)   # 작은 스케일에서는 stride 2 conv4x4로 F_lu를 줄여 IG-MSA에 넣는다
    return I_lu + I_re       # I_en
```

## 식 (10)·(11): 어텐션 비용이 공간 크기에 선형인 이유

식 (10)은 IG-MSA의 비용을 식 (9)의 두 행렬곱으로 센다. 헤드 하나에서 $\mathbf{K}_i^{\mathrm{T}}\mathbf{Q}_i$는 $(d_k\times HW)\cdot(HW\times d_k)$ 곱이므로 $d_k\cdot d_k\cdot HW$다. $(\mathbf{Y}_i\odot\mathbf{V}_i)$와 softmax 행렬의 곱은 $(HW\times d_k)\cdot(d_k\times d_k)$ 곱이므로 $HW\cdot d_k\cdot d_k$다. 두 값을 $k$개 헤드에 대해 더하고 $d_k=C/k$를 대입하면 다음을 얻는다.

$$\begin{aligned}\mathcal{O}(\text{IG-MSA}) &= k\cdot[d_k\cdot(d_k\cdot HW) + HW\cdot(d_k\cdot d_k)] \\ &= 2HWkd_k^2 = 2HWk\left(\frac{C}{k}\right)^2 = \frac{2HWC^2}{k}\end{aligned}\tag{10}$$

SNR-Net 같은 혼합 구조가 쓰는 전역 MSA(G-MSA)의 비용은 다음과 같다.

$$\mathcal{O}(\text{G-MSA}) = 2(HW)^2C \tag{11}$$

식 (11)을 식 (10)으로 나누면 $HWk/C$이므로, 두 방식의 비용 차이는 공간 크기에 비례해 커진다. 두 식 모두 행렬곱만 센 값이다. 같은 방식으로 식 (7)의 사영을 세면 헤드마다 $(HW\times d_k)\cdot(d_k\times d_k)$ 곱이 세 번이므로 $3HWd_k^2$, 전체로는 $3HWC^2/k$다. 이 항도 $HW$에 선형이므로, 사영을 포함해도 공간 크기에 대해 선형이라는 결론은 유지된다.

논문은 G-MSA의 제곱 비용 때문에 이전 혼합 구조가 U자형 CNN의 최저 해상도에만 G-MSA 층을 두었다고 설명한다. 반대로 IG-MSA는 비용이 선형이어서 네트워크의 모든 기본 단위 IGAB에 넣을 수 있다. 같은 위치에 G-MSA와 국소 윈도 어텐션을 넣었을 때 보고된 FLOPS는 아래 ablation 절의 Table 4c에 있다.

## 정답이 있는 8개 데이터셋과 학습 설정

정량 평가는 정답 영상이 있는 8개 벤치마크에서 한다. 4.1절은 평가 지표로 PSNR과 SSIM을 들지만, 두 지표가 함께 보고되는 것은 Table 1의 7개 벤치마크이고 FiveK(Table 2)에는 PSNR만 보고된다.

| 데이터셋 | 학습 : 테스트 | 조건 |
|---|---|---|
| LOL-v1 | 485 : 15 | |
| LOL-v2-real | 689 : 100 | |
| LOL-v2-synthetic | 900 : 100 | |
| SID | 2099 : 598 (전체 2697 RAW 쌍) | Sony α7S II 부분집합, SID의 카메라 내 신호 처리로 RAW를 RGB로 변환 |
| SMID | 15763 : 나머지 (전체 20809 RAW 쌍) | RAW를 저조도·정상 조도 RGB 쌍으로 변환 |
| SDSD-indoor | 62 : 6 비디오 쌍 | static 버전, ND 필터를 단 Canon EOS 6D Mark II로 촬영 |
| SDSD-outdoor | 116 : 10 비디오 쌍 | 위와 같음 |
| FiveK | 4500 : 500 | expert C의 보정본을 정답으로 사용, sRGB 출력 모드 |

이와 별도로 정답이 없는 LIME, NPE, MEF, DICM, VV 다섯 데이터셋에서 시각 비교를 하며, 앞의 8개와 합쳐 논문이 말하는 13개 벤치마크가 된다.

구현은 PyTorch다. Adam($\beta_1=0.9$, $\beta_2=0.999$)으로 $2.5\times10^5$ 반복 학습한다. 학습률은 $2\times10^{-4}$에서 시작해 cosine annealing으로 $1\times10^{-6}$까지 줄인다. 학습 샘플은 저조도·정상 조도 영상 쌍에서 무작위로 자른 128×128 패치이며, 배치 크기는 8이고 무작위 회전과 뒤집기로 증강한다. 학습 목표는 평균 절대 오차(MAE) 최소화로 기술된다.

## Table 1·2: SNR-Net보다 적은 연산으로 얻은 PSNR 차이

Table 1은 7개 벤치마크의 PSNR·SSIM과 FLOPS·파라미터 수를 함께 보고한다. 아래 표는 PSNR(dB)과 복잡도 열, 그리고 논문 본문이 직접 비교하는 방법들만 발췌한 것이다. 발췌한 방법은 Retinex 계열(DeepUPE, RetinexNet, RUAS, KinD), Transformer 복원 모델(IPT, Uformer, Restormer), MIRNet, SNR-Net이다.

| 방법 | FLOPS (G) | Params (M) | LOL-v1 | LOL-v2-real | LOL-v2-syn | SID | SMID | SDSD-in | SDSD-out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepUPE | 21.10 | 1.02 | 14.38 | 13.27 | 15.08 | 17.01 | 23.91 | 21.70 | 21.94 |
| RetinexNet | 587.47 | 0.84 | 16.77 | 15.47 | 17.13 | 16.48 | 22.83 | 20.84 | 20.96 |
| RUAS | 0.83 | 0.003 | 18.23 | 18.37 | 16.55 | 18.44 | 25.88 | 23.17 | 23.84 |
| KinD | 34.99 | 8.02 | 20.86 | 14.74 | 13.29 | 18.02 | 22.18 | 21.95 | 21.97 |
| IPT | 6887 | 115.31 | 16.27 | 19.80 | 18.30 | 20.53 | 27.03 | 26.11 | 27.55 |
| Uformer | 12.00 | 5.29 | 16.36 | 18.82 | 19.66 | 18.54 | 27.20 | 23.17 | 23.85 |
| Restormer | 144.25 | 26.13 | 22.43 | 19.94 | 21.41 | 22.27 | 26.97 | 25.67 | 24.79 |
| MIRNet | 785 | 31.76 | 24.14 | 20.02 | 21.94 | 20.84 | 25.66 | 24.38 | 27.13 |
| SNR-Net | 26.35 | 4.01 | 24.61 | 21.48 | 24.14 | 22.87 | 28.49 | 29.44 | 28.66 |
| Retinexformer | 15.57 | 1.61 | 25.16 | 22.80 | 25.67 | 24.44 | 29.15 | 29.77 | 29.84 |

Retinexformer는 Table 1의 모든 방법 가운데 7개 데이터셋 전부에서 PSNR이 가장 높다. 가장 가까운 SNR-Net과 비교하면 차이가 가장 작은 곳은 SDSD-indoor로 29.44 dB에서 29.77 dB, 0.33 dB 차이다. 가장 큰 곳은 SID로 22.87 dB에서 24.44 dB, 1.57 dB 차이다. 비용은 SNR-Net 대비 파라미터가 4.01M에서 1.61M(약 40%), FLOPS가 26.35G에서 15.57G(약 59%)다.

논문은 Retinex 계열과 Transformer 복원 모델에 대해서도 데이터셋별 PSNR 차이를 제시하는데, 각 값은 그 데이터셋에서 해당 계열 중 PSNR이 가장 높은 방법과의 차이다. Retinex 계열과의 차이는 LOL-v2-synthetic에서 RetinexNet의 17.13 dB와 Retinexformer의 25.67 dB 사이의 8.54 dB가 가장 크다. 논문은 노이즈와 아티팩트가 심한 SID와 SDSD에서 차이가 6 dB 이상이라고 강조한다. SID에서는 RUAS 18.44 dB 대비 24.44 dB, SDSD-indoor에서는 RUAS 23.17 dB 대비 29.77 dB, SDSD-outdoor에서는 RUAS 23.84 dB 대비 29.84 dB다. Transformer 복원 모델과 비교하면 LOL-v1에서 Restormer의 22.43 dB보다 2.73 dB 높은 25.16 dB다. 비용은 Restormer가 26.13M·144.25G, IPT가 115.31M·6887G인 데 비해 Retinexformer는 1.61M·15.57G다.

모든 지표에서 Retinexformer가 앞서는 것은 아니다. SSIM은 LOL-v2-real을 제외한 6개 데이터셋에서 가장 높지만, LOL-v2-real에서는 SNR-Net의 0.849가 Retinexformer의 0.840보다 높다. 가장 가벼운 모델도 아니다. RUAS(0.83G, 0.003M)와 3DLUT(0.075G, 0.59M)가 훨씬 가볍지만, SID PSNR은 각각 18.44 dB, 20.11 dB에 그친다. 논문도 Retinexformer의 비용을 "moderate"라고 표현한다. FLOPS를 측정한 입력 크기는 Table 1 캡션에 적혀 있지 않다. Table 4는 256×256을 명시하며, 두 표에서 Retinexformer의 FLOPS는 같은 15.57G다.

Table 2는 FiveK sRGB 출력 모드에서의 PSNR과 FLOPS다.

| 지표 | DeepUPE | MIRNet | SNR-Net | Restormer | Retinexformer |
|---|---:|---:|---:|---:|---:|
| PSNR (dB) | 23.04 | 23.73 | 23.81 | 24.13 | 24.94 |
| FLOPS (G) | 21.10 | 785.0 | 26.35 | 144.3 | 15.57 |

FiveK에서 Retinexformer는 SNR-Net의 23.81 dB보다 1.13 dB 높은 24.94 dB를 기록한다. 두 번째로 높은 Restormer의 24.13 dB보다도 높다.

정성 비교(원문 Figure 3~5, 7)에서 논문은 이전 방법의 실패 유형을 나눠 보여 준다. LOL에서는 RUAS의 색 왜곡이 나타난다. SID·SMID에서는 RetinexNet과 DeepUPE에 노출 이상과 남은 노이즈가, Restormer와 SNR-Net에 흐림이 나타난다. SDSD에서는 DRBN과 SNR-Net에 검은 반점과 부자연스러운 아티팩트가 나타난다. 정답이 없는 다섯 데이터셋은 Figure 7의 시각 비교로 제시되며, 정량 표에는 포함되지 않는다.

![SID와 SMID에서의 시각 비교](/assets/img/posts/retinexformer-one-stage-retinex-based-transforme/figure4.jpg){: w="800" }
_그림 2. SID(위)와 SMID(아래)에서 RetinexNet, DeepUPE, Restormer, SNR-Net, Retinexformer의 결과를 정답 영상과 비교한 원문 Figure 4_

## 사용자 평가와 ExDark 검출에서의 차이 폭

사용자 평가(Table 3a)에서는 23명이 정답이 있는 7개 데이터셋의 테스트 영상 156장에 대해 향상 결과를 각자 1점(최저)에서 5점(최고)으로 매겼다. 평가 기준은 노출 부족·과다 영역, 색 왜곡, 노이즈·아티팩트의 세 가지다. 평가자에게는 저조도 입력과 함께 방법 이름을 가린 결과를 보여 주었다. Retinexformer의 평균은 3.77로, SNR-Net의 3.25와 RUAS의 3.14보다 높다.

데이터셋별 점수 중에는 PSNR 순위와 어긋나는 칸이 있다. LOL-v1에서는 RUAS가 3.83으로 Retinexformer의 3.61보다 높다. SDSD-indoor에서는 RetinexNet이 3.96으로 Retinexformer의 3.65보다 높다. 같은 SDSD-indoor에서 PSNR은 RetinexNet이 20.84 dB, Retinexformer가 29.77 dB다(Table 1). 화소 충실도 지표와 세 기준의 주관 평가가 다른 순위를 낼 수 있다는 사례지만, 원인은 이 표만으로 판단할 수 없다.

ExDark 저조도 검출 실험(Table 3b)에서는 12개 범주의 바운딩 박스가 달린 7363장을 학습 5890장과 테스트 1473장으로 나눈다. 검출기는 YOLO-v3이며 처음부터 학습한다. 각 향상 방법은 파라미터를 고정한 전처리 모듈로 쓰인다. Retinexformer의 평균 AP는 66.1이다. 이는 논문이 최근 최고의 자기지도(self-supervised) 방법으로 든 SCI의 65.6보다 0.5, 완전 지도 방법으로 든 SNR-Net의 65.3보다 0.8 높은 값이다. 표 전체의 평균 AP는 MIRNet의 63.6부터 66.1 사이에 있다.

범주별로 보면 Retinexformer는 bicycle, boat, bottle, cat, dog 다섯 범주에서 가장 높다. 반면 chair는 53.5로 RUAS의 62.4보다, cup은 60.7로 RetinexNet의 68.3보다 낮다. Table 3b에는 향상 없이 저조도 원본을 그대로 넣은 행이 없으므로, 전처리 자체가 검출에 주는 이득의 크기는 이 표로 알 수 없다. 원문 Figure 6은 노출 부족 영상에서 놓치거나 위치가 부정확했던 보트가 향상 후 영상에서 검출되는 예를 보여 준다.

## SDSD-outdoor ablation: 나눗셈 입력, 조도 특징, 어텐션 방식

모든 ablation은 SDSD-outdoor에서 수행했다. 논문은 이 데이터셋을 고른 이유로 Retinexformer가 이 데이터셋에서 잘 수렴하고 성능이 안정적이라는 점을 든다. FLOPS는 256×256 입력 기준이다.

분해 실험(Table 4a)은 ORF와 IG-MSA를 모두 제거한 Baseline-1(26.47 dB, 1.01M, 9.18G)에서 출발한다. ORF만 넣으면 26.47 dB에서 27.92 dB로 1.45 dB, IG-MSA만 넣으면 28.86 dB로 2.39 dB 오른다. 둘 다 넣으면 29.84 dB로 Baseline-1 대비 3.37 dB 오르며, 이때 모델 크기는 1.61M, 15.57G가 된다. 논문 본문은 Baseline-1을 두 기법을 "제거"한 모델이라고만 설명하므로, IG-MSA 단독 효과 2.39 dB는 다른 어텐션과 비교한 값이 아니다. 그 비교는 Table 4c가 맡는다.

| 설정 | $\mathbf{I}_{lu}=\mathbf{I}$ | $\mathbf{I}_{lu}=\mathbf{I}\,./\,\mathbf{L}$ | $\mathbf{I}_{lu}=\mathbf{I}\odot\bar{\mathbf{L}}$ | $+\mathbf{F}_{lu}$ |
|---|---:|---:|---:|---:|
| PSNR (dB) | 28.86 | 28.97 | 29.26 | 29.84 |
| SSIM | 0.868 | 0.868 | 0.870 | 0.877 |
| Params (M) | 1.34 | 1.61 | 1.61 | 1.61 |
| FLOPS (G) | 13.38 | 14.01 | 14.01 | 15.57 |

Table 4b는 ORF의 구성 요소를 하나씩 바꾼다. 첫 열은 ORF를 빼고 복원기에 입력을 그대로 넣은 설정으로, 4a의 IG-MSA 단독 행과 값이 같다. 둘째 열에서는 추정기가 조도 맵 $\mathbf{L}$을 출력하고 원소별 나눗셈으로 영상을 밝힌다. 예외를 막으려고 $\mathbf{L}$에 $\epsilon=1\times10^{-4}$를 더했지만, PSNR은 28.86 dB에서 28.97 dB로 0.11 dB 오르는 데 그친다. 같은 파라미터·FLOPS에서 $\bar{\mathbf{L}}$을 곱하는 방식은 29.26 dB다. 나눗셈 설정의 28.97 dB보다 0.29 dB, 첫 열의 28.86 dB보다 0.40 dB 높은 값이며, 논문 본문이 적은 0.40 dB는 첫 열 기준이다. 두 열은 비용이 같아 연산 방식만 다른 비교다. 논문은 성능 차이를 3.1절에서 설명한 작은 값 나눗셈의 수치 불안정으로 설명하지만, 이 표에는 최종 PSNR·SSIM만 있고 오버플로 빈도 같은 불안정성의 직접 측정값은 없다. 마지막 열은 $\mathbf{F}_{lu}$로 복원기를 이끈 설정이다. PSNR은 29.26 dB에서 29.84 dB로 0.58 dB, SSIM은 0.870에서 0.877로 오른다. 파라미터는 1.61M로 같고, FLOPS는 14.01G에서 15.57G로 늘어난다.

| 설정 | Baseline-2 | G-MSA | W-MSA | IG-MSA |
|---|---:|---:|---:|---:|
| PSNR (dB) | 27.92 | 28.43 | 28.65 | 29.84 |
| SSIM | 0.857 | 0.841 | 0.845 | 0.877 |
| Params (M) | 1.27 | 1.61 | 1.61 | 1.61 |
| FLOPS (G) | 11.37 | 17.65 | 16.43 | 15.57 |

Table 4c의 Baseline-2는 IG-MSA를 뺀 모델로, 4a의 ORF 단독 행과 값이 같다. 비교를 위해 이전 CNN-Transformer 혼합 방법이 쓰던 G-MSA를 복원기의 모든 기본 단위에 넣었다. 메모리 부족을 피하려고 G-MSA의 입력 특징 맵은 1/4 크기로 줄였다. W-MSA는 Swin Transformer의 국소 윈도 어텐션이다. 파라미터가 1.61M로 같은 세 방식 중 IG-MSA가 FLOPS는 가장 낮고 PSNR·SSIM은 가장 높다. G-MSA와 비교하면 PSNR은 28.43 dB에서 29.84 dB로 1.41 dB 높고, FLOPS는 17.65G에서 15.57G로 낮다. W-MSA와의 PSNR 차이를 논문 본문은 1.34 dB로 적지만, 표의 28.65 dB와 29.84 dB의 차이는 1.19 dB다. FLOPS는 16.43G에서 15.57G로 낮다.

G-MSA와 W-MSA는 Baseline-2보다 PSNR이 높지만, SSIM은 Baseline-2의 0.857보다 낮은 0.841과 0.845다. 이 설정에서는 어텐션 층을 더해도 SSIM이 함께 오르지 않았으며, 원인은 표만으로 알 수 없다. 또 G-MSA는 축소된 특징 맵에서 동작했으므로, 이 비교는 원해상도 전역 어텐션과의 비교가 아니다.

## 학습 손실, 위치 인코딩, 3채널 light-up map에서 확인할 조건

식 (3)의 유도는 $\bar{\mathbf{L}}\odot\mathbf{L}=\mathbf{1}$을 전제로 한다. 그런데 정의상 $\mathbf{L}$은 $H\times W$ 단일 채널이고, 추정기가 실제로 출력하는 $\bar{\mathbf{L}}$은 $H\times W\times 3$이다. 한 화소에서 세 채널 값이 서로 다르면, 하나의 $\mathbf{L}$ 값에 대한 역수 관계가 모든 채널에서 동시에 성립할 수 없다. 논문이 밝힌 3채널 선택의 이유는 RGB 채널 간 비선형성을 표현하는 능력이다. 또 4.1절이 기술한 학습 목표는 MAE 하나이며, $\bar{\mathbf{L}}$이나 $\mathbf{L}$에 대한 별도 손실은 기술되어 있지 않다. 이 두 사실을 함께 보면 $\bar{\mathbf{L}}$은 조도의 역수로 감독되는 값이라기보다 end-to-end 학습으로 정해지는 채널별 이득(gain)에 가깝다. 식 (2)~(4)의 분해 역시 학습 중에 강제되는 제약이라기보다, 추정기와 복원기의 역할을 나누는 설계 근거로 해석할 수 있다.

같은 4.1절은 학습 목표를 lit-up 영상과 향상 영상 사이의 MAE를 최소화하는 것으로 적는다. $\mathbf{I}_{en}=\mathbf{I}_{lu}+\mathbf{I}_{re}$이므로 이 문장을 글자 그대로 읽으면 손실은 잔차 $\mathbf{I}_{re}$의 평균 절댓값이 되고, 정상 조도 정답 영상은 손실에 나타나지 않는다. 같은 절은 학습 샘플을 저조도·정상 조도 쌍에서 잘라 낸다고 설명한다. 재구현할 때는 손실이 비교하는 두 영상이 무엇인지 공개 코드로 먼저 확인해야 한다.

그 밖에 식과 실험 설명에서 범위를 확인해야 할 지점은 다음과 같다.

- **위치 인코딩의 크기.** 논문은 $\mathbf{P}$를 $HW\times C$ 크기의 학습 파라미터로 설명한다. 이 설명대로라면 $\mathbf{P}$가 공간 크기에 묶이므로, 128×128 패치로 학습한 모델을 다른 크기의 테스트 영상에 적용하는 방식은 공개 코드에서 확인해야 한다.
- **softmax 정규화 축.** 식 (9)는 $d_k\times d_k$ 행렬의 어느 축으로 softmax를 정규화하는지 적지 않는다. 앞의 열 단위 해석에 따르면, 입력 채널 $j$ 방향으로 정규화할 때에만 각 출력 채널 맵이 값 채널들의 볼록 결합이 된다. 축에 따라 모듈의 동작이 달라진다.
- **검증 범위.** ablation은 SDSD-outdoor 한 데이터셋에서만 수행했으므로, ORF와 IG-MSA의 기여가 LOL이나 SID에서도 같은 크기인지는 이 실험으로 확인되지 않는다. 표에는 반복 실행에 따른 편차가 보고되지 않아, SNR-Net 대비 SDSD-indoor의 0.33 dB나 ExDark에서 SCI 대비 0.5 AP 같은 작은 차이가 시행 간 변동보다 큰지는 판단하기 어렵다.
- **비용 지표.** 비용은 FLOPS와 파라미터 수로 보고되며, 실행 시간이나 활성화 메모리 측정값은 표에 없다. 식 (10)의 선형성은 연산량의 점근적 성질이므로, 고해상도 입력에서의 실제 지연 시간은 별도로 측정해야 한다.
