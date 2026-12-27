---
title: "Fast Training of Diffusion Transformer with Extreme Masking for 3D Point Clouds Generation"
seo_title: "FastDiT-3D 논문 리뷰: 극단적 마스킹으로 3D 점군 생성 빠르게 학습"
date: 2026-11-24 14:53:51 +0900
permalink: /posts/fast-training-of-diffusion-transformer-with-extr/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-transformer, point-cloud, masked-training, mixture-of-experts]
description: "FastDiT-3D는 전경과 배경의 마스킹 비율을 달리해 인코더가 처리하는 패치를 줄인다. ShapeNet 실험은 마스킹과 윈도 어텐션이 학습 시간과 점군 생성 지표에 미치는 영향을 비교한다."
related: [dit]
paper:
  authors: "Shentong Mo, Enze Xie, Yue Wu, Junsong Chen, Matthias Nießner, Zhenguo Li"
  venue: "ECCV 2024"
  presentation: "Poster"
  institutions: ["MBZUAI", "Huawei Noah's Ark Lab", "Technical University of Munich"]
  notable_authors: ["Matthias Nießner"]
---

## 복셀 해상도가 높아질수록 늘어나는 DiT-3D의 패치 수

FastDiT-3D는 대부분이 비어 있는 3D 복셀(voxel) 격자에서 일부 패치만 인코딩해 점군(point cloud) 확산 모델의 학습 비용을 줄인다. 점이 있는 전경의 패치는 배경의 패치보다 높은 비율로 남긴다. 디코더는 전체 패치 위치를 사용해 잡음 제거(denoising)를 학습한다.

DiT-3D는 순서가 없는 점군을 밀집 복셀 격자로 바꿔 트랜스포머에서 처리한다. 격자의 한 변에 있는 복셀 수를 $V$, 정육면체 패치의 한 변에 있는 복셀 수를 $p$라고 하면 패치 수는 $L=(V/p)^3$이다. $p$를 고정한 채 세 축의 해상도를 함께 높이면 패치 수는 $V^3$에 비례해 늘어난다. 기존 DiT-3D는 윈도 어텐션을 사용하면서도 패치 $L$개를 모두 처리한다. 전체 패치에 전역 어텐션(global attention)을 적용하는 경우에는 토큰 쌍의 수가 $L^2$로 늘어난다.

가리지 않은 패치만 인코더에 보내는 방식은 마스킹 오토인코더(masked autoencoder)에서 착안했다. 2D 이미지용 [MaskDiT](/posts/fast-training-of-diffusion-models-with-masked-tr/)는 사전 학습한 변이형 오토인코더에서 얻은 잠재 표현에 50% 무작위 마스킹을 적용한다. FastDiT-3D는 잡음이 섞인 점군을 복셀화한 뒤 전경과 배경의 점유 여부를 이용해 패치를 선택한다.

논문은 $128\times128\times128$ 복셀 해상도에서 DiT-3D의 학습 비용을 1,668 A100 GPU 시간으로 제시한다. 같은 해상도에서 FastDiT-3D는 기존 학습 비용의 6.5%를 사용하면서 1-최근접 이웃 정확도(1-NNA)와 커버리지(COV)를 개선했다고 보고한다.

![복셀 해상도별 DiT-3D와 FastDiT-3D의 학습 비용, 1-NNA-CD, COV-CD 비교](/assets/img/posts/fast-training-of-diffusion-transformer-with-extr/fig1.png){: w="700" }
_그림 1. 복셀 해상도별 학습 비용과 샴퍼 거리 기준 1-NNA 및 COV._

## 잡음이 섞인 점군의 전경·배경 패치 선택

클래스 조건부 [DDPM](/posts/ddpm/)에서 $\mathbf x_0\in\mathbb R^{N\times3}$는 점 $N$개의 $x,y,z$ 좌표를 담은 원본 점군이다. 학습에서는 순방향 확산을 재매개변수화(reparameterization)해 선택한 시간 단계 $t$의 $\mathbf x_t$를 한 번에 만든다.

$$
\mathbf x_t
=\sqrt{\bar\alpha_t}\,\mathbf x_0
+\sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon,
\qquad
\boldsymbol\epsilon\sim\mathcal N(0,I),
\qquad
\bar\alpha_t=\prod_{i=1}^{t}\alpha_i,\quad
\alpha_i=1-\beta_i.
$$

$\beta_i$는 $i$단계의 잡음 스케줄 값이다. 누적곱 $\bar\alpha_t$가 원본 점군과 표준 가우시안 잡음의 혼합 비중을 정한다. 이때 섞은 $\boldsymbol\epsilon$이 모델의 예측 대상이다. 모델은 $\mathbf x_t$를 $V\times V\times V\times3$ 복셀 텐서로 바꾸고, 이를 $L$개의 공간 패치로 나눈다.

표 1에서 비점유 복셀은 세 클래스 평균 97.66%다. 전체 패치를 같은 확률로 무작위 마스킹하면 드문 전경 패치도 배경 패치와 같은 확률로 가려진다. FastDiT-3D는 전경과 배경에 별도의 마스킹 비율을 적용해 전경 패치를 더 높은 비율로 남긴다.

| 클래스 | 점유 복셀 (%) | 비점유 복셀 (%) |
|---|---:|---:|
| 자동차 | 3.08 | 96.91 |
| 의자 | 2.51 | 97.49 |
| 비행기 | 1.42 | 98.58 |
| 평균 | 2.34 | 97.66 |

전경과 배경의 패치 수를 각각 $L_f$, $L_b$로 두면 $L_f+L_b=L$이다. 두 집합에서 가릴 비율을 각각 $r_f,r_b\in[0,1]$로 두고 가릴 패치 수를 집합별로 내림한다. 인코더에 들어가는 가시 패치 수는 $L_u$다.

$$
L_u=L-\lfloor r_fL_f\rfloor-\lfloor r_bL_b\rfloor.
$$

논문이 선택한 전경 마스킹 비율 $r_f$는 95%, 배경 마스킹 비율 $r_b$는 99%다. 표 1은 복셀 단위의 점유 통계다. 한 패치는 여러 복셀을 묶으므로 $L_f$와 $L_b$는 입력을 패치 단위로 분류한 뒤 각각 센 값이다.

## 가시 토큰의 전역 인코딩과 전체 격자의 윈도 디코딩

인코더의 각 어텐션 헤드는 가시 패치 사이의 $L_u\times L_u$ 토큰 쌍을 처리한다. 헤드 폭이 고정되면 토큰 수에 따른 어텐션 비용은 $O(L_u^2)$다. 마스킹으로 처리할 쌍의 수를 줄이면서도 멀리 떨어진 가시 패치 사이에서 정보를 교환할 수 있다.

디코더는 가시 토큰을 원래 패치 위치에 배치하고 마스크 토큰을 더해 전체 패치 격자를 구성한다. 논문의 3D 윈도 어텐션(window attention) 블록은 한 변에 패치 $R$개가 놓이는 창마다 $R^3$개 토큰을 모은다. 토큰의 특성 폭을 $D$라고 하면 $L\times D$ 입력을 $(L/R^3)\times(DR^3)$로 재배열한 뒤 선형층으로 각 창의 특성을 $D$차원에 투영한다. 투영 결과는 길이 $L/R^3$의 시퀀스다. 격자를 같은 크기의 창으로 빈틈없이 나누려면 축당 패치 수 $V/p$가 $R$로 나누어떨어져야 한다.

출력 선형층을 거친 패치를 복셀 텐서로 합치고, 역복셀화(devoxelization)를 통해 입력 점군과 같은 $N\times3$ 형태의 잡음을 예측한다.

![DiT-3D와 FastDiT-3D의 마스킹, 인코더, 디코더 구조 비교](/assets/img/posts/fast-training-of-diffusion-transformer-with-extr/fig2.png){: w="800" }
_그림 2. DiT-3D와 FastDiT-3D의 구조 비교. FastDiT-3D는 가시 패치를 인코딩한 뒤 전체 패치 위치를 디코딩한다._

## 가시 패치와 마스킹 패치의 잡음 예측 손실

마스크 $\mathbf m\in\{0,1\}^L$에서 $m_i=1$은 패치 $i$를 가렸다는 뜻이다. 논문은 가시 패치 쪽 예측을 $\boldsymbol\epsilon_{\boldsymbol\theta}(\mathbf x_t,t)$, 가린 패치 쪽 예측을 $\hat{\boldsymbol\epsilon}$으로 표기한다. 두 항의 표적은 모두 $\mathbf x_t$를 만들 때 사용한 가우시안 잡음 $\boldsymbol\epsilon$이다.

$$
\begin{aligned}
\mathcal L=\mathbb E_t\big[
&\|(\boldsymbol\epsilon-\boldsymbol\epsilon_{\boldsymbol\theta}(\mathbf x_t,t))
      \odot(1-\mathbf m)\|^2 \\
&+\lambda\|(\boldsymbol\epsilon-\hat{\boldsymbol\epsilon})
      \odot\mathbf m\|^2
\big].
\end{aligned}
\tag{1}
$$

식 (1)에서 $\odot$는 원소별 곱이다. $1-\mathbf m$은 가시 위치의 오차를, $\mathbf m$은 가린 위치의 오차를 선택한다. 둘째 항은 인코더가 보지 못한 위치에도 학습 신호를 주며, 가중치 $\lambda$의 기본값은 $0.1$이다. $\mathbb E_t$는 시간 단계에 대한 평균이다. 이 손실을 계산하려면 패치 마스크와 점군 공간의 오차가 같은 공간 위치를 가리키도록 대응시켜야 한다.

생성은 $\mathbf x_T\sim\mathcal N(0,I)$에서 시작한다. 클래스 $c$를 조건으로 둔 역과정 $p_\theta(\mathbf x_{t-1}\mid\mathbf x_t,c)$를 따라 점군의 잡음을 단계적으로 제거한다.

## 인코더 MoE의 상위 $k$개 전문가 선택

저자들은 여러 클래스를 하나의 밀집 모델로 학습할 때 클래스별 모델보다 생성 품질이 떨어지는 문제를 다루기 위해 혼합 전문가(Mixture-of-Experts, MoE)를 도입했다. 다중 클래스용 MoE 구성에서는 각 인코더 블록의 순방향 신경망(feed-forward network, FFN)을 MoE FFN으로 바꾼다. 식 (2)의 $\mathbf x_t$는 이 블록에 들어오는 표현이다. 라우터의 학습 가능한 다층 퍼셉트론(multilayer perceptron, MLP) $g$가 전문가 $n$개의 점수를 만들고, 소프트맥스(softmax) 결과에서 점수가 가장 높은 $k$개를 고른다. 각 전문가 $\mathcal E_j$도 MLP다.

$$
\begin{aligned}
\mathcal R(\mathbf x_t)
  &=\operatorname{TopK}\big(\operatorname{Softmax}(g(\mathbf x_t)),k\big),\\
\operatorname{MoE\!-\!FFN}(\mathbf x_t)
  &=\sum_{j=1}^{k}\mathcal R(\mathbf x_t)_j\,
      \mathcal E_j(\mathbf x_t).
\end{aligned}
\tag{2}
$$

식 (2)의 가중합은 선택된 전문가의 원래 인덱스를 사용해 아래처럼 표현할 수 있다. 각 점수는 같은 인덱스의 전문가 출력에 곱한다.

```python
scores = softmax(router_mlp(encoder_input))
selected = top_k_indices(scores, k)
output = sum(scores[i] * experts[i](encoder_input) for i in selected)
```

한 번의 학습에서 $k$는 고정한다. 논문의 MoE 실험은 전문가 $n=6$개에서 $k=1$과 $k=2$를 비교한다.

## ShapeNet에서 세 클래스의 COV와 의자의 1-NNA 비교

비교에는 [ShapeNet](/posts/shapenet-an-information-rich-3d-model-repository/)의 의자, 비행기, 자동차를 사용했다. 형상마다 제공되는 점 5,000개 중 2,048개를 뽑아 학습과 평가에 사용했고, [PointFlow](/posts/pointflow-3d-point-cloud-generation-with-continu/)와 같은 데이터셋 전체 정규화를 적용했다. 기본 모델은 소형(S) 백본이며, 입력 복셀 텐서는 $32\times32\times32\times3$, 패치 한 변은 $p=4$다. PyTorch에서 Adam을 사용해 학습률 $10^{-4}$, 배치 크기 128로 10,000 에폭 학습했다. 확산 시간 단계는 $T=1000$이다. 전역 어텐션은 모든 인코더 블록에, 3D 윈도 어텐션은 디코더의 1번과 3번 블록에 적용했다.

평가에는 샴퍼 거리(Chamfer distance, CD)와 지구 이동 거리(Earth mover’s distance, EMD)를 각각 사용한다. 1-최근접 이웃 정확도(1-nearest neighbor accuracy, 1-NNA)는 참조 점군과 생성 점군을 합친 집합에서 평가 대상 하나를 제외한 뒤, 가장 가까운 점군의 출처로 평가 대상의 출처를 맞히는 분류 정확도다. 아래 표의 화살표는 논문의 비교 방향을 따른다. 커버리지(coverage, COV)는 생성 형상이 참조 점군을 얼마나 폭넓게 포괄하는지 측정한다. COV는 다양성을 중심으로 측정하므로 생성 형상의 품질을 살피려면 1-NNA도 함께 봐야 한다.

표 2에서 서로 다른 크기의 DiT-3D-XL과 FastDiT-3D-S 결과를 발췌했다. 지표 단위는 %다.

| 클래스 | 모델 | 1-NNA CD ↓ | 1-NNA EMD ↓ | COV CD ↑ | COV EMD ↑ |
|---|---|---:|---:|---:|---:|
| 의자 | DiT-3D-XL | 49.11 | 50.73 | 52.45 | 54.32 |
| 의자 | FastDiT-3D-S | 50.35 | 50.27 | 58.53 | 60.79 |
| 비행기 | DiT-3D-XL | 62.35 | 58.67 | 53.16 | 54.39 |
| 비행기 | FastDiT-3D-S | 61.83 | 57.86 | 58.21 | 58.75 |
| 자동차 | DiT-3D-XL | 48.24 | 49.35 | 50.00 | 56.38 |
| 자동차 | FastDiT-3D-S | 47.81 | 48.83 | 53.86 | 59.62 |

FastDiT-3D-S의 COV는 세 클래스 모두에서 CD와 EMD 기준으로 높아졌다. 비행기와 자동차의 1-NNA는 두 거리에서 모두 낮아졌다. 의자의 1-NNA는 CD에서 1.24%p 높아졌고 EMD에서 0.46%p 낮아졌다.

![FastDiT-3D가 생성한 의자, 자동차, 비행기 점군](/assets/img/posts/fast-training-of-diffusion-transformer-with-extr/fig3.jpg){: w="800" }
_그림 3. FastDiT-3D가 생성한 점군. 위에서부터 의자, 자동차, 비행기 예시다._

## 복셀 마스킹과 윈도 디코더의 학습 시간

표 3에서 복셀 마스킹을 추가하자 학습 시간이 91시간에서 11시간으로 줄었고 네 지표가 모두 개선됐다. 윈도 어텐션 디코더까지 적용한 구성은 학습 시간이 8시간으로 더 줄었다. 마스킹만 적용한 구성과 비교하면 두 거리에서 1-NNA가 소폭 높아지고 COV가 낮아졌다.

| 복셀 마스킹 | 윈도 어텐션 디코더 | 학습 시간 (시간) | 1-NNA CD ↓ | 1-NNA EMD ↓ | COV CD ↑ | COV EMD ↑ |
|---|---|---:|---:|---:|---:|---:|
| 미적용 | 미적용 | 91 | 51.99 | 50.76 | 54.76 | 57.37 |
| 적용 | 미적용 | 11 | 50.09 | 50.02 | 59.79 | 61.45 |
| 적용 | 적용 | 8 | 50.35 | 50.27 | 58.53 | 60.79 |

표 4의 의자 생성 실험에서는 전체를 무작위로 99% 가린 설정과 배경 99%·전경 95%를 따로 가린 설정이 모두 11시간 걸렸다. 전경·배경을 구분한 설정에서 두 거리 모두 1-NNA가 낮고 COV가 높았다. 아래는 비교에 필요한 설정을 발췌한 결과다.

| 전체 무작위 마스킹 | 배경 마스킹 $r_b$ | 전경 마스킹 $r_f$ | 학습 시간 (시간) | 1-NNA CD ↓ | 1-NNA EMD ↓ | COV CD ↑ | COV EMD ↑ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 95% | — | — | 15 | 51.53 | 50.52 | 57.85 | 59.28 |
| 99% | — | — | 11 | 82.35 | 85.16 | 29.63 | 23.56 |
| — | 97% | 95% | 13 | 50.17 | 50.05 | 59.86 | 61.53 |
| — | 99% | 95% | 11 | 50.09 | 50.02 | 59.79 | 61.45 |
| — | 99% | 96% | 10.5 | 50.86 | 50.65 | 57.63 | 58.52 |
| — | 100% | 95% | 10 | 52.87 | 51.69 | 55.23 | 56.82 |

전경 마스킹을 95%로 고정하고 배경 마스킹을 97%에서 99%로 높이면 학습 시간과 1-NNA가 낮아지고 COV도 소폭 낮아진다. 배경 99%·전경 95% 설정에서 배경을 전부 가리거나 전경 마스킹을 96%로 높이면 학습 시간은 더 줄고 네 지표는 모두 악화된다.

## MaskDiT 가중치로 초기화한 의자 모델

표 5(a)의 의자 실험에서는 ImageNet으로 사전 학습한 MaskDiT 가중치로 인코더와 디코더를 초기화한 뒤 모든 파라미터를 미세 조정했다. 무작위 초기화에 비해 학습 시간이 8시간에서 7시간으로 줄었고, 두 거리에서 COV와 1-NNA가 각각 소폭 높아졌다.

| ImageNet 사전 학습 가중치 | 학습 시간 (시간) | 1-NNA CD ↓ | 1-NNA EMD ↓ | COV CD ↑ | COV EMD ↑ |
|---|---:|---:|---:|---:|---:|
| 미적용 | 8 | 50.35 | 50.27 | 58.53 | 60.79 |
| 적용 | 7 | 50.39 | 50.28 | 58.62 | 60.86 |

## 다중 클래스 MoE의 활성 전문가 수와 파라미터 용량

표 5(b)의 다중 클래스 실험에서 전문가를 한 개 활성화한 모델은 밀집 FFN 대비 네 지표가 모두 개선됐다. 두 개를 활성화한 실험에서는 네 지표가 더 개선됐으며, 표에 보고된 파라미터 용량은 58.26 MB에서 68.92 MB로 늘었다.

| 인코더 FFN | 파라미터 용량 (MB) | 1-NNA CD ↓ | 1-NNA EMD ↓ | COV CD ↑ | COV EMD ↑ |
|---|---:|---:|---:|---:|---:|
| 밀집 FFN | 54.73 | 52.16 | 51.05 | 56.53 | 58.17 |
| MoE, $k=1$ | 58.26 | 51.95 | 50.87 | 56.86 | 58.63 |
| MoE, $k=2$ | 68.92 | 51.72 | 50.56 | 57.38 | 59.26 |

저자들은 여러 클래스를 함께 학습할 때 서로 다른 전문가 조합이 최적화 부담을 줄일 수 있다고 설명한다. 그림 4는 클래스별 학습 샘플에서 각 인코더 블록에 가장 자주 선택된 전문가를 이어 그린 것이다. 예를 들어 블록 인덱스 9에서는 세 클래스 모두 전문가 3이 가장 자주 선택됐고, 바로 다음 블록에서는 클래스마다 최빈 전문가가 달랐다.

![의자, 자동차, 비행기의 인코더 블록별 최빈 전문가 경로](/assets/img/posts/fast-training-of-diffusion-transformer-with-extr/fig4.png){: w="700" }
_그림 4. 클래스별 학습 샘플에서 집계한 인코더 블록별 최빈 전문가._

세 ShapeNet 클래스에서 확인한 결과는 클래스 레이블로 조건을 주는 점군 생성에 해당한다. 저자들은 명시적인 텍스트 제어와 대규모 텍스트–3D 쌍을 이용한 학습을 후속 과제로 남겼다.
