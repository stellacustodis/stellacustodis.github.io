---
title: "3D Point Cloud Generation via Autoregressive Up-sampling"
seo_title: "PointARU 논문 리뷰: 다음 스케일 예측으로 3D 점군 생성하기"
date: 2026-11-24 02:03:02 +0900
permalink: /posts/3d-point-cloud-generation-via-autoregressive-up/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, autoregressive-generation, vector-quantization, upsampling]
description: "PointARU는 점군을 여러 해상도의 이산 토큰으로 표현하고 다음 스케일의 토큰을 병렬로 예측한다. 다중 스케일 잔차 양자화와 위치 인식 어텐션을 살펴보고 ShapeNet에서 생성 품질, 샘플링 시간, 형상 완성 및 업샘플링 결과를 비교한다."
related: [pointgrow-autoregressively-learned-point-cloud-g, visual-autoregressive-modeling, pointflow-3d-point-cloud-generation-with-continu, neural-discrete-representation-learning, lion-latent-point-diffusion-models-for-3d-shape]
paper:
  authors: "Ziqiao Meng, Qichao Wang, Zhipeng Zhou, Irwin King, Peilin Zhao"
  venue: "CVPR 2026"
  institutions: ["Tencent AI Lab", "The Chinese University of Hong Kong", "Nanyang Technological University"]
  arxiv: "https://arxiv.org/abs/2503.08594v1"
---

## 점군 생성의 스케일별 자기회귀

3차원 점군(point cloud)은 공간에 놓인 점들의 집합이다. 점 단위 자기회귀(autoregressive) 모델은 이 집합을 시퀀스로 바꾸기 위해 별도의 순서 규칙을 쓴다. [PointGrow](/posts/pointgrow-autoregressively-learned-point-cloud-g/)는 $z$축 좌표로 점을 정렬하고, PointGPT는 모턴 코드(Morton code)로 순서를 부여한다. PointARU는 시각 자기회귀 모델링(visual autoregressive modeling, VAR)의 다음 스케일 예측을 점군에 적용한다. 먼저 다중 스케일 오토인코더로 점군을 이산 토큰으로 바꾸고, 그 토큰으로 낮은 해상도부터 높은 해상도까지 예측하는 트랜스포머를 학습한다.

입력 $X=\{x_i\}_{i=1}^N$의 각 점 $x_i$는 $\mathbb R^3$의 좌표다. $K$개 스케일 중 $k$번째 스케일은 $s_k$개의 코드북 인덱스로 이루어진 토큰 묶음 $q_k$로 표현한다. 인덱스 하나는 코드북 $Z$의 $V$개 항목 중 하나를 가리킨다. 점 하나에 토큰 하나를 대응시키므로 시작 크기는 $s_1=1$, 마지막 크기는 $s_K=N$이다. 원문 식 (1)은 스케일을 조건부 확률의 단위로 둔다.

$$
p(q_1,\ldots,q_K)=\prod_{k=1}^K p(q_k\mid q_1,\ldots,q_{k-1}).
$$

첫 항은 주변확률 $p(q_1)$이다. 이후에는 앞서 생성한 묶음을 조건으로 다음 묶음의 토큰을 동시에 예측한다.

![점 단위 생성과 스케일 단위 생성의 비교](/assets/img/posts/3d-point-cloud-generation-via-autoregressive-up/figure2.png){: w="700" }
_그림 2. 2차원 점군 예시에서 PointARU는 낮은 해상도의 형상부터 만들고 스케일마다 점 수를 늘린다._

## 다중 스케일 잔차 양자화와 점군 복원

첫 단계의 다중 스케일 벡터 양자화 오토인코더([VQ-VAE](/posts/neural-discrete-representation-learning/))는 점군을 복셀 격자로 변환한다. 부록 식 (12)에서 복셀 하나의 특징은 그 칸에 속한 점의 특징을 채널별로 합산하고, 해당 칸의 점 수로 나눈 값이다. 점-복셀 CNN(Point-Voxel CNN, [PVCNN](/posts/point-voxel-cnn-for-efficient-3d-deep-learning/))으로 격자 특징을 보정한 뒤 원래 점 좌표에서 조회하면 $N$개 점의 $d$채널 특징 $f\in\mathbb R^{N\times d}$를 얻는다. 각 스케일의 희소 점 좌표는 최원점 샘플링(farthest point sampling, FPS)으로 고른다. 시작점을 고정하지 않으면 학습 중 같은 형상에서도 서로 다른 스케일별 표본이 나온다.

알고리즘 1은 스케일 $k$에서 FPS로 고른 $s_k$개 점에 대응하는 현재 잔차 특징을 양자화한다. 식 (2)는 각 특징에 유클리드 거리가 가장 가까운 코드북 항목의 인덱스를 배정한다. 인덱스 묶음 $q_k$를 코드북에서 조회하면 $z_k\in\mathbb R^{s_k\times d}$가 된다. 인코더는 이를 최종 해상도로 끌어올려 보정한 특징을 잔차에서 빼고, 디코더는 같은 기여분을 더한다. $\mathrm{Up}(z_k,s_K)$는 목표 점 수 $s_K$로의 업샘플링이고, $\phi_k$는 업샘플링된 특징을 보정하는 스케일별 PVCNN이다. 식 (3)과 (4)는 두 연산을 연결한다.

$$
\begin{aligned}
f[0] &= f,\\
f[k] &= f[k-1]-\phi_k\!\left(\mathrm{Up}(z_k,s_K)\right),\\
\hat f &= \sum_{k=1}^{K}\phi_k\!\left(\mathrm{Up}(z_k,s_K)\right).
\end{aligned}
$$

식 (3)을 $k=1$부터 $K$까지 전개하면 $f[K]=f-\hat f$가 된다. 각 스케일에서 갱신한 잔차를 다음 다운샘플링에 넘기므로, 뒤 스케일은 앞선 스케일이 설명하고 남은 특징을 양자화한다.

```text
residual = encode(X)
Q = []
for k = 1, ..., K:
    sampled_features = downsample(X, residual, s[k])
    q_k = quantize_to_nearest_code(sampled_features, Z)
    Q = queue_push(Q, q_k)
    embeddings = lookup(Z, q_k)
    contribution = refine_at_scale(k, upsample(embeddings, s[K]))
    residual = residual - contribution
return Q
```

식 (5)의 업샘플링은 PU-Net을 본떠 각 점의 특징을 $r$번 복제하고, 복제 축을 점 축에 합친다. 텐서 크기는 $s_k\times d$에서 $s_k\times r\times d$를 거쳐 $(s_k r)\times d$가 된다. 최종 해상도를 목표로 하면 $r=s_K/s_k$이고, 이 복제 연산에는 정수 배율이 필요하다. 복제와 모양 변경은 특징과 목표 크기만으로 수행하므로 생성 중에도 토큰을 펼칠 수 있다.

알고리즘 2의 `queue_pop`은 큐 $Q$에서 토큰 묶음을 스케일 순서대로 꺼낸다. 디코더는 각 묶음에서 얻은 특징을 업샘플링·보정해 누적하고, 그 합 $\hat f$를 다층 퍼셉트론(multilayer perceptron, MLP)에 넣어 $\hat X$를 복원한다. 식 (6)의 챔퍼 거리(Chamfer distance, CD)와 지구 이동 거리(Earth Mover’s Distance, EMD)는 입력과 복원 점군 사이의 기하 오차를 측정한다. 양자화 항 $\|\operatorname{sg}[f]-z\|_2^2$의 기울기 차단(stop-gradient) $\operatorname{sg}$는 이 항에서 인코더 특징 $f$를 양자화 잠재 벡터 $z$의 고정된 목표로 취급한다. 모든 스케일은 코드북 하나를 공유하고, 코드북 임베딩은 지수 이동 평균(exponential moving average, EMA)으로 갱신한다.

![다중 스케일 VQ-VAE 재구성과 다음 스케일 토큰 예측](/assets/img/posts/3d-point-cloud-generation-via-autoregressive-up/figure3.png){: w="800" }
_그림 3. 첫 단계에서 점 수가 1, 2, 4, 8인 네 스케일의 재구성 토큰을 얻고, 두 번째 단계에서 이 토큰으로 다음 스케일 예측을 학습한다._

## 중간 복원 좌표를 쓰는 스케일별 어텐션

두 번째 학습 단계에서 트랜스포머는 VQ-VAE가 얻은 다중 스케일 토큰으로 다음 스케일을 예측한다. 생성 시에는 식 (7)과 (8)에 따라 이미 예측한 스케일의 토큰을 코드북에서 조회하고, 업샘플링·보정한 특징을 합산해 중간 점군을 복원한다. 다음 스케일을 예측할 때 쓸 위치 임베딩은 이 중간 점군의 좌표에서 얻는다.

절대 위치 인코딩(absolute positional encoding)은 TIGER의 Base $\lambda$ Position Encoding을 따른다. 복원한 점 $(x_i,y_i,z_i)$를 식 (13)의 $\operatorname{pos}=\lambda^2z_i+\lambda y_i+x_i$로 옮기며, 논문의 설정은 $\lambda=1000$이다. 식 (14)와 (15)에서 임베딩 폭을 $D$, 주파수 쌍 인덱스를 $j$로 쓰면 다음과 같다.

$$
\begin{aligned}
P_k(\operatorname{pos},2j)
  &=\sin\!\left(\frac{\operatorname{pos}}{10000^{2j/D}}\right),\\
P_k(\operatorname{pos},2j+1)
  &=\cos\!\left(\frac{\operatorname{pos}}{10000^{2j/D}}\right).
\end{aligned}
$$

같은 주파수의 사인과 코사인이 한 쌍의 채널을 만들고, 스케일 $k$의 $s_k$개 위치 벡터를 쌓으면 $P_k\in\mathbb R^{s_k\times D}$가 된다. 식 (9)에서는 코드북 벡터 $z_k^i$에 쿼리와 키를 위한 별도 투영 $W_Q$, $W_K$를 적용한 뒤, 양쪽에 위치 임베딩 $p_k^i$와 스케일 임베딩 $\mathbf{s}_k^i$를 더한다. 스케일 임베딩은 $K$개 스케일의 원-핫(one-hot) 인코딩이며 같은 스케일의 토큰이 공유한다. 쿼리와 키는 이후 다음 스케일의 크기 $s_{k+1}$로 업샘플링된다.

스케일별 인과 마스크는 이전 스케일과 같은 스케일의 예측 위치에 대한 참조를 허용하고 미래 스케일을 차단한다. 첫 스케일에는 시작 토큰을 넣고, 이후 예측 블록의 입력은 앞선 스케일의 토큰에서 만든다. 이 구조에서는 같은 스케일의 예측 위치가 서로 정보를 주고받으면서도 식 (1)의 조건부 순서를 지킨다. 식 (10)은 스케일 내부의 위치 관계에 별도의 가중치를 준다.

$$
M_k^p=\operatorname{Softmax}\!\left((P_kW_p)(P_kW_p)^{\mathsf T}\right).
$$

$W_p$로 투영한 위치 벡터의 쌍별 내적을 사용하므로 $M_k^p$의 두 축은 모두 해당 스케일의 $s_k$개 위치다. 이 $s_k\times s_k$ 행렬을 같은 스케일의 마스크 블록에 원소별로 곱해 어텐션에 위치 관계를 반영한다.

분류층은 위치별 코드북 인덱스를 예측한다. 식 (11)은 위치별 교차 엔트로피(cross-entropy) $\mathcal L_k^i$를 스케일 내부에서 먼저 평균하고, 그 평균을 다시 스케일 전체에서 평균한다.

$$
\mathcal L_{\mathrm{seq}}
=\frac1K\sum_{k=1}^{K}\mathcal L_k,
\qquad
\mathcal L_k=\frac1{s_k}\sum_{i=1}^{s_k}\mathcal L_k^i.
$$

식을 펼치면 개별 토큰의 손실 가중치는 $1/(K s_k)$다. 한 스케일의 토큰 가중치를 모두 더하면 $1/K$이므로, 토큰 수가 다른 스케일이 전체 손실에 같은 비중으로 들어간다.

![세 스케일 예시의 토큰 업샘플링과 위치 인식 어텐션](/assets/img/posts/3d-point-cloud-generation-via-autoregressive-up/figure4.png){: w="700" }
_그림 4. 세 스케일을 예로 들어 토큰·위치·스케일 임베딩과 위치 인식 마스크의 관계를 보여준다._

## ShapeNet 단일 클래스 평균과 생성 시간

단일 클래스 실험은 [PointFlow](/posts/pointflow-3d-point-cloud-generation-with-continu/)가 전처리한 ShapeNetv2의 비행기·의자·자동차를 사용한다. 형상당 2,048점을 표본으로 삼고 데이터셋 전체 기준으로 정규화한다. 학습 세트는 범주 순서대로 2,832개·4,612개·2,458개, 평가 세트는 405개·662개·352개다. LION은 이 비교에 사용한 데이터 분할에서 재평가했다.

표 1은 두 점군 사이의 거리로 각각 CD와 EMD를 사용해 구한 1-최근접 이웃 정확도(1-NNA)를 보고한다. 논문은 생성 표본의 품질과 다양성을 평가할 때 이 정확도가 50%에 가까울수록 좋다고 설명한다. 아래 표는 주요 비교 행을 발췌한 것으로, 각 수치 쌍은 CD 기반 / EMD 기반 1-NNA이며 단위는 %다.

| 모델 | 비행기 | 의자 | 자동차 | 논문 보고 평균 |
|---|---:|---:|---:|---:|
| PSF | 71.11 / 61.09 | 58.92 / 54.45 | 57.19 / 56.07 | 62.41 / 57.20 |
| PVD | 73.82 / 64.81 | 56.26 / 53.32 | 54.55 / 53.83 | 61.54 / 57.32 |
| LION | 72.99 / 64.21 | 55.67 / 53.82 | 53.47 / 53.21 | 61.75 / 57.59 |
| DIT-3D | — | 54.58 / 53.21 | — | — |
| TIGER | 73.02 / 64.10 | 55.15 / 53.18 | 53.21 / 53.95 | 60.46 / 57.08 |
| PointGPT | 74.85 / 65.61 | 57.24 / 55.01 | 55.91 / 54.24 | 63.44 / 62.24 |
| PointARU-s | 72.92 / 63.98 | 54.89 / 53.02 | 52.86 / 52.07 | 60.22 / 56.36 |
| PointARU-m | 72.24 / 63.69 | 54.54 / 52.85 | 52.17 / 51.85 | 59.65 / 56.13 |

표에 표시된 세 범주의 단순평균을 계산하면 LION은 60.71%와 57.08%, PointGPT는 62.67%와 58.29%로 논문 보고 평균과 차이가 난다. PointARU-m은 보고 평균과 단순평균 모두 두 거리 기준에서 가장 낮고, PointARU-s도 TIGER보다 두 평균이 낮다. 비행기에서는 PSF의 CD 기반 71.11%와 EMD 기반 61.09%가 각각 PointARU-m의 72.24%와 63.69%보다 50%에 가깝다.

![PointGrow, Canonical VAE, PointARU의 중간 생성 결과](/assets/img/posts/3d-point-cloud-generation-via-autoregressive-up/figure6.png){: w="800" }
_그림 6. 비행기 생성의 중간 결과를 비교한다. PointARU 예시에서는 256점에서 날개와 동체의 윤곽이 드러난다._

표 2의 학습 시간은 세 범주의 평균 GPU 시간이다. 실험 절은 무작위 생성 표본 10개의 평균 추론 시간을 샘플링 시간으로 보고하며, 부록에 명시한 실험 환경은 32 GB Tesla V100 GPU 8장을 갖춘 워크스테이션이다.

| 모델 | 학습 시간 (GPU·시간) | 샘플링 시간 (초) | 파라미터 (백만 개) |
|---|---:|---:|---:|
| PVD | 142 | 29.9 | 45 |
| LION | 550 | 31.2 | 60 |
| TIGER | 164 | 23.6 | 55 |
| PointGrow | 156 | 5.80 | 25 |
| CanonicalVAE | 142 | 5.45 | 30 |
| PointGPT | 185 | 5.32 | 46 |
| PointARU-s | 125 | 3.21 | 22 |
| PointARU-m | 178 | 3.59 | 32 |

두 PointARU 변형의 샘플링 시간은 표 2의 기준 모델보다 짧다. 저자는 스케일마다 토큰을 병렬로 예측하는 구조를 속도 차이의 주요 이유로 설명한다. PointARU-s는 이 비교에서 평균 학습 시간이 가장 짧고 파라미터 수도 가장 적다. PointARU-m은 PointARU-s보다 단일 클래스 평균 1-NNA가 낮고 학습 시간은 길다. TIGER와 비교하면 PointARU-m의 파라미터 수는 적고 샘플링 시간은 짧으며 학습 시간은 길다.

## PU-Net 업샘플링과 FPS 시작점의 효과

표 3은 두 번째 학습 단계의 마스크, 업샘플링, 토큰 임베딩, FPS 궤적 증강을 비교한다. 증강을 사용한 행에서는 FPS 시작점을 고정하지 않는다. SE는 스케일 임베딩, PE는 위치 인코딩이다. Mean CD와 Mean EMD는 표 1과 같이 두 거리 기준의 평균 1-NNA를 가리킨다.

| 위치 인식 마스크 | 업샘플링 | FPS 증강 | 토큰 임베딩 | Mean CD | Mean EMD |
|---|---|---|---|---:|---:|
| 미사용 | PU-Net | 미사용 | SE | 64.25 | 60.53 |
| 사용 | PU-Net | 미사용 | SE + 절대 PE | 62.19 | 58.23 |
| 사용 | 복셀 | 미사용 | SE + 절대 PE | 63.05 | 58.47 |
| 사용 | PU-Net | 미사용 | 학습형 PE | 63.22 | 59.71 |
| 사용 | PU-Net | 미사용 | 절대 PE | 62.12 | 60.03 |
| 사용 | PU-Net | 사용 | 절대 PE | 61.28 | 57.32 |
| 사용 | PU-Net | 사용 | SE + 학습형 PE | 60.62 | 57.34 |
| 사용 | PU-Net | 사용 | SE + 절대 PE | 59.65 | 56.13 |

마스크와 임베딩을 맞춘 비교에서 PU-Net 방식은 복셀 방식보다 두 값이 낮다. 절대 PE만 사용한 두 행에서도 FPS 시작점을 바꿔 같은 형상에 여러 업샘플링 경로를 제공한 설정의 두 값이 더 낮다.

SE와 증강을 함께 쓴 설정에서는 절대 PE가 학습형 PE보다 두 값 모두 낮다. SE와 증강을 모두 끈 설정에서는 절대 PE의 Mean CD가 낮고 Mean EMD는 높아, 위치 인코딩의 우열이 지표와 구성에 따라 달라진다. 첫째 행과 둘째 행 사이에는 위치 인식 마스크와 절대 PE가 함께 바뀐다.

## 55개 범주 조건부 생성과 형상 완성·2배 업샘플링

다중 클래스 실험에서는 [ShapeNet](/posts/shapenet-an-information-rich-3d-model-repository/)의 55개 범주를 함께 학습하면서 클래스 정보를 조건으로 준다. 표 4는 데이터를 개별적으로 $[-1,1]$ 범위로 정규화한 설정에서 비행기·의자·자동차의 1-NNA를 제시한다. 각 수치 쌍은 CD 기반 / EMD 기반 정확도(%)다.

| 모델 | 비행기 | 의자 | 자동차 |
|---|---:|---:|---:|
| PVD | 97.53 / 99.88 | 88.37 / 96.37 | 89.77 / 94.89 |
| TIGER | 83.54 / 81.55 | 57.34 / 61.45 | 65.79 / 57.24 |
| PointGPT | 94.94 / 91.73 | 71.83 / 79.00 | 89.35 / 87.22 |
| LION | 86.30 / 77.04 | 66.50 / 63.85 | 64.52 / 54.21 |
| PointARU-s | 78.95 / 68.84 | 58.79 / 55.10 | 59.97 / 52.89 |
| PointARU-m | 75.42 / 66.54 | 56.03 / 52.22 | 57.95 / 49.55 |

공동 학습에서도 PointARU-m은 표에 보고된 세 범주의 두 지표 모두에서 50%에 가장 가깝다. PointARU-s의 의자 CD 기반 1-NNA는 58.79%로 TIGER의 57.34%보다 높다.

형상 완성은 PVD의 부분 점군 설정을 따르고, 업샘플링은 입력 2,048점을 4,096점으로 늘리는 2배 설정을 사용한다. 아래 표는 원문 표 5의 PointARU-m 결과와 함께 과제·범주별로 CD와 EMD 열의 값이 각각 가장 낮은 기준 모델을 보여준다.

| 과제 | 범주 | PointARU-m CD / EMD | 기준 모델 CD | 기준 모델 EMD |
|---|---|---:|---:|---:|
| 형상 완성 | 비행기 | 42.02 / 10.15 | PointFlow 40.30 | PVD 10.30 |
| 형상 완성 | 의자 | 28.51 / 29.83 | PointFlow 27.07 | PVD 29.39 |
| 형상 완성 | 자동차 | 16.25 / 20.71 | DPF-Net 13.96 | PVD 21.46 |
| 2배 업샘플링 | 비행기 | 68.89 / 58.86 | LION 70.41 | LION 59.65 |
| 2배 업샘플링 | 의자 | 52.04 / 51.03 | TIGER 52.80 | TIGER 52.98 |
| 2배 업샘플링 | 자동차 | 55.85 / 46.74 | LION 57.14 | LION 47.56 |

형상 완성에서 PointARU-m의 EMD는 비행기와 자동차에서 가장 낮고, 의자에서는 PVD가 앞선다. CD는 세 범주 모두에서 더 낮은 값을 기록한 기준 모델이 있다. 2배 업샘플링에서는 세 범주 모두 PointARU-m의 CD와 EMD가 비교 모델보다 낮다.

![부분 형상 완성과 점군 업샘플링 결과 비교](/assets/img/posts/3d-point-cloud-generation-via-autoregressive-up/figure7.jpg){: w="700" }
_그림 7. 위쪽은 부분 점군의 형상 완성, 아래쪽은 희소 점군의 업샘플링 결과다._
