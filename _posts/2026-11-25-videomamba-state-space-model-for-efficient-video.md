---
title: "VideoMamba: State Space Model for Efficient Video Understanding"
seo_title: "VideoMamba 논문 리뷰: 상태 공간 모델로 영상 이해하기"
date: 2026-11-25 18:04:32 +0900
permalink: /posts/videomamba-state-space-model-for-efficient-video/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-understanding, state-space-model, mamba, masked-modeling]
description: "VideoMamba는 비디오 패치를 양방향 선택적 상태 공간 모델로 읽으며, 모델 설정을 고정하면 스캔 연산량이 토큰 수에 선형으로 늘어난다. 스캔 순서와 사전학습 방식이 동작 인식과 비디오 검색 결과에 미치는 영향을 살펴본다."
related: [mamba]
paper:
  authors: "Kunchang Li, Xinhao Li, Yi Wang, Yinan He, Yali Wang, Limin Wang, Yu Qiao"
  venue: "ECCV 2024"
  presentation: "Poster"
  institutions: ["Shenzhen Institute of Advanced Technology, Chinese Academy of Sciences", "University of Chinese Academy of Sciences", "Shanghai AI Laboratory", "Nanjing University"]
  code: "https://github.com/OpenGVLab/VideoMamba"
---

## 토큰 쌍을 비교하는 어텐션과 상태를 갱신하는 스캔

짧은 비디오에는 비슷한 프레임이 반복되지만, 물체를 열고 닫는 동작을 구분하려면 프레임 사이의 작은 변화와 순서를 읽어야 한다. 긴 비디오에서는 멀리 떨어진 장면까지 연결해야 하고, 프레임 수와 해상도를 높일수록 처리할 토큰도 늘어난다. VideoMamba는 비디오 패치를 한 줄로 배열하고 양방향 선택적 상태 공간 모델(selective state space model)로 시공간 문맥을 읽는다. 모델 설정을 고정하면 스캔 연산량은 토큰 수에 선형으로 늘어난다.

3D 합성곱 신경망은 국소적인 시공간 패턴을 포착한다. TimeSformer와 ViViT 같은 비디오 트랜스포머는 어텐션으로 멀리 떨어진 토큰까지 연결한다. 공간과 시간을 함께 보는 결합 어텐션(joint attention)의 계산 복잡도는 토큰 수에 대해 이차로 증가한다. VideoSwin은 윈도 안에서 어텐션을 계산하고, UniFormer는 합성곱과 어텐션을 결합해 비용을 줄인다.

S4에서 이어진 상태 공간 모델(SSM)은 은닉 상태를 통해 시퀀스의 정보를 다음 위치로 전달한다. 연속계의 상태 $h(t)\in\mathbb{R}^N$에서 $A$는 상태의 변화를, $B$는 입력이 그 변화에 미치는 영향을 정한다. 시간 척도 $\Delta$를 사용하는 영차 유지(zero-order hold, ZOH) 방식은 $A$와 $B$를 각각 $\overline{A}$와 $\overline{B}$로 이산화한다. 식 (5)는 직전 상태 $h_{t-1}$과 현재 입력 $x_t$에 두 이산화 계수를 각각 적용해 새 상태 $h_t$를 구한다.

$$
h_t=\overline{A}h_{t-1}+\overline{B}x_t.
$$

식 (6)의 $y_t=Ch_t$에서 $C$는 갱신된 상태를 출력으로 읽는 투영이다. [Mamba](/posts/mamba/)의 선택적 스캔(selective scan, S6)은 $B$, $C$, $\Delta$를 입력에서 얻는다. 배치 크기를 $b$, 토큰 수를 $\ell$, 입력 채널 수를 $D$라 하면 입력의 모양은 $b\times\ell\times D$다. $B$와 $C$는 각각 $b\times\ell\times N$, $\Delta$는 $b\times\ell\times D$다. 상태 차원 $N$을 유지하면서 토큰마다 입력을 상태에 반영하는 방식, 상태를 출력으로 읽는 방식, 이산화에 쓰는 시간 척도가 달라진다.

Vision Mamba는 평탄화한 이미지 시퀀스를 순방향과 역방향으로 읽는 블록을 도입했다. VideoMamba는 이 블록을 시공간 패치 시퀀스에 적용한다.

![단방향 Mamba와 순방향·역방향 SSM을 갖는 양방향 Mamba 블록](/assets/img/posts/videomamba-state-space-model-for-efficient-video/fig2.png){: w="700" }
_그림 2. 양방향 블록의 두 SSM 경로. 도식은 블록 앞의 정규화와 끝의 잔차 연결을 생략했다._

## 프레임 안의 패치를 먼저 읽는 양방향 스캔

비디오 입력은 RGB 채널, 프레임 수, 높이, 너비 순서로 $3\times T\times H\times W$다. $1\times16\times16$ 크기의 3D 합성곱은 프레임마다 겹치지 않는 $16\times16$ 공간 패치를 임베딩한다. 높이와 너비가 16으로 나누어떨어지는 설정에서 패치 격자는 $t=T$, $h=H/16$, $w=W/16$이고, 전체 패치 수는 $thw$다. 공간·시간 위치 임베딩은 패치 토큰에 원래의 위치 정보를 부여한다. 시퀀스 맨 앞에 학습 가능한 분류 토큰 `[CLS]`를 추가하면 인코더 입력은 $thw+1$개가 된다. 인코더는 중간 다운샘플링 없이 양방향 Mamba 블록을 쌓고, 분류 헤드는 마지막 `[CLS]` 표현을 정규화한 뒤 선형 계층에 전달한다.

![3D 패치 임베딩, 위치 임베딩, 양방향 Mamba 인코더와 분류 헤드](/assets/img/posts/videomamba-state-space-model-for-efficient-video/fig3.png){: w="700" }
_그림 3. 왼쪽은 패치 임베딩부터 분류 헤드까지의 경로, 오른쪽은 순방향과 역방향의 시공간 스캔이다._

공간 우선(spatial-first) 스캔에서는 한 프레임의 패치를 연속으로 읽고, 시간 우선(temporal-first) 스캔에서는 같은 공간 위치의 여러 프레임을 연속으로 읽는다. 두 순서를 나타낸 코드에서 `patch[frame, site]`의 `site`는 각 프레임에 공통으로 적용하는 공간 위치 인덱스다.

```python
spatial_first = [
    patch[frame, site]
    for frame in range(t)
    for site in range(h * w)
]

temporal_first = [
    patch[frame, site]
    for site in range(h * w)
    for frame in range(t)
]
```

두 순서 모두 같은 패치를 한 번씩 방문한다. SSM 앞의 1D 합성곱은 시퀀스에서 연속한 토큰을 읽으므로 어느 축을 먼저 순회하느냐에 따라 합성곱이 보는 이웃이 달라진다. 그림 2(b)에서 두 경로는 각각 SSM 뒤에 곱셈 게이트를 거친다. 역방향 경로의 게이트 출력을 원래 토큰 순서로 되돌린 뒤 같은 위치의 순방향 경로 출력과 합한다.

![공간 우선·시간 우선과 두 혼합 방식의 스캔 순서](/assets/img/posts/videomamba-state-space-model-for-efficient-video/fig4.png){: w="800" }
_그림 4. 혼합 v1은 공간 우선과 시간 우선 스캔에서 한 방향씩 사용하고, v2는 두 순서에서 모두 양방향으로 스캔한다. 도식은 `[CLS]`를 생략했다._

ImageNet으로 사전학습한 VideoMamba-Ti를 Something-Something V2(SSV2)에 미세조정했을 때 공간 우선 양방향 스캔은 65.1%, 시간 우선은 62.4%를 기록했다. 공간 우선과 시간 우선을 교대로 적용한 구성도 65.1%였다. 두 순서를 모두 양방향으로 스캔해 스캔 계산량이 두 배인 혼합 v2는 64.2%였다. 저자들은 프레임 단위로 읽는 공간 우선 순서가 2D 사전학습 표현을 활용하기에 유리하다고 설명한다.

## ImageNet에서 큰 모델을 학습시키는 자기 증류

VideoMamba는 B-Mamba의 상태 차원을 16, 확장 비율을 2로 두고 블록 깊이와 임베딩 차원을 조정했다. 표 1의 Base는 Middle보다 얕고 넓다. 처음부터 학습한 Middle은 Small과 비슷한 성능을 냈고, Base는 과적합 경향을 보이며 Small보다 낮은 성능을 기록해 최종 모델 구성에서 제외됐다.

| 모델 | 블록 깊이 | 임베딩 차원 | 파라미터 수 |
|---|---:|---:|---:|
| Tiny | 24 | 192 | 700만 |
| Small | 24 | 384 | 2,600만 |
| Middle | 32 | 576 | 7,400만 |
| Base | 24 | 768 | 9,800만 |

ImageNet-1K에서 Middle을 학습할 때는 사전학습한 Small을 교사로 두고 두 모델의 최종 특징 맵을 $L_2$ 손실로 정렬했다. 이 자기 증류(self-distillation)는 Middle의 수렴을 개선했다. 교사의 지도를 일찍 종료하는 실험에서는 추가 개선이 관찰되지 않았다.

![자기 증류와 조기 종료에 따른 에폭별 Top-1 정확도](/assets/img/posts/videomamba-state-space-model-for-efficient-video/fig6.png){: w="800" }
_그림 6. 왼쪽은 모델 크기와 자기 증류에 따른 학습 곡선, 오른쪽은 교사의 지도를 일찍 종료한 실험이다._

표 2에서 발췌한 DeiT-B와 VideoMamba-M은 모두 다운샘플링 층이 없는 구조(iso.)다. 같은 $224\times224$ 입력에서 VideoMamba-M은 DeiT-B보다 적은 FLOPs로 더 높은 Top-1을 기록했다. VideoMamba-M을 고해상도에 맞춰 추가 미세조정하면 정확도가 높아졌고 연산량도 늘었다. 패치 크기를 고정하고 높이와 너비를 각각 두 배로 늘리면 패치 수는 네 배가 된다. 해상도를 높일 때는 토큰 수에 선형인 스캔에도 이 증가분이 반영된다.

| 모델 | 입력 해상도 | FLOPs (G) | ImageNet-1K Top-1 |
|---|---:|---:|---:|
| DeiT-B | 224 × 224 | 17.6 | 81.8% |
| VideoMamba-M | 224 × 224 | 12.7 | 82.8% |
| VideoMamba-M | 448 × 448 | 50.4 | 83.8% |
| VideoMamba-M | 576 × 576 | 83.1 | 84.0% |

## 1D 합성곱의 이웃 관계를 보존하는 마스크

UMT에서 가져온 마스크 정렬(masked alignment)은 먼저 비디오만 사용해 VideoMamba를 처음부터 학습한다. 마스크에 가려지지 않은 학생 토큰을 CLIP-ViT-B 교사의 대응 토큰과 정렬한다. 이 단계에서는 SSM 학생과 트랜스포머 교사의 최종 출력만 맞춘다. 여기서 학습한 시각 백본은 동작 인식에 미세조정하거나 텍스트 모듈을 붙여 멀티모달 공동 사전학습에 사용할 수 있다.

행 마스크는 1D 합성곱에 들어가는 연속 토큰을 보존하기 위해 도입됐다. 클립 행 마스크(clip-row)는 클립 단위로, 프레임 행 마스크(frame-row)는 프레임별로 행을 가린다. 어텐션 마스크는 의미 있는 인접 토큰이 함께 남도록 설계됐다.

![무작위·튜브·행·어텐션 마스크의 패치 배치 비교](/assets/img/posts/videomamba-state-space-model-for-efficient-video/fig5.jpg){: w="800" }
_그림 5. 붉은 칸이 가려진 패치다. 튜브 마스크는 프레임마다 같은 공간 위치를 가리고, 행 마스크는 패치를 가로줄 단위로 가린다._

CLIP-ViT-B로 VideoMamba-M을 200에폭 증류한 표 5(a)의 SSV2 비교에서 두 행 마스크는 무작위·튜브 마스크보다 높은 점수를 냈고, 어텐션 마스크가 가장 높았다.

| 마스크 | SSV2 Top-1 |
|---|---:|
| 무작위 | 67.4% |
| 튜브 | 66.3% |
| 클립 행 | 68.2% |
| 프레임 행 | 67.8% |
| 어텐션 | 68.5% |

표 5(b)에서 최종 출력만 맞춘 설정은 68.5%로 가장 높았고, 마지막 두 계층과 여섯 계층을 맞춘 설정은 각각 68.4%와 68.2%였다. 표의 `Last 6×2` 설정은 67.7%였다. 마스크 비율을 비교한 표 5(c)에서는 80%에서 68.5%, 90%에서 68.2%를 기록했다. 드롭 경로(drop path) 비율은 표 5(d)에서 시험한 0.1~0.4 범위 내에서 높일수록 점수가 올랐다.

## Kinetics-400과 SSV2에서 달라지는 입력 확장 효과

Kinetics-400(K400)은 장면 단서와 관련된 평균 10초 비디오, SSV2는 동작의 시간적 단서가 중요한 평균 4초 비디오로 평가한다. 지도 학습 설정에서는 ImageNet-1K로 사전학습한 VideoMamba를 미세조정한다. 자기지도 설정에서는 VideoMamba-M을 CLIP-ViT-B로 800에폭 증류한 뒤 각 데이터셋에 미세조정한다.

표 3·4에서 VideoMamba-M과 ViViT-L의 `iso.` 열은 ✓, UniFormer-B는 ✗다. 각 입력은 프레임 수 × 정사각형 해상도이며, 모델명이나 사전학습 조건이 두 가지로 적힌 행은 K400, SSV2 순이다. FLOPs는 각 표가 제시한 평가 배수를 포함한다. VideoMamba-M은 데이터셋별로 각 사전학습 방식에서 가장 높은 Top-1을 기록한 행을 제시했다.

| 모델 | 사전학습 조건 | K400 입력 | K400 FLOPs (G) | K400 Top-1 | SSV2 입력 | SSV2 FLOPs (G) | SSV2 Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|
| TimeSformer-L / TimeSformer-HR | ImageNet-21K | 96 × 224² | 2380 × 3 × 1 | 80.7% | 16 × 224² | 1703 × 3 × 1 | 62.5% |
| ViViT-L | ImageNet-21K / ImageNet-21K와 K400 | 16 × 224² | 3992 × 3 × 4 | 81.3% | 16 × 224² | 3992 × 3 × 4 | 65.4% |
| UniFormer-B | ImageNet-1K / ImageNet-1K와 K400 | 32 × 224² | 259 × 3 × 4 | 83.0% | 16 × 224² | 97 × 3 × 1 | 70.4% |
| VideoMamba-M | ImageNet-1K | 64 × 384² | 2368 × 3 × 4 | 83.3% | 16 × 288² | 333 × 3 × 4 | 68.4% |
| VideoMAE-B | 마스킹 사전학습 1,600 / 2,400에폭 | 16 × 224² | 180 × 3 × 5 | 81.5% | 16 × 224² | 180 × 3 × 2 | 70.8% |
| UMT-B | CLIP-400M으로 사전학습한 교사, 800에폭 | 8 × 224² | 180 × 3 × 5 | 85.7% | 8 × 224² | 180 × 3 × 2 | 70.8% |
| VideoMamba-M | CLIP-400M으로 사전학습한 교사, 800에폭 | 64 × 384² | 2368 × 3 × 4 | 85.0% | 16 × 288² | 333 × 3 × 2 | 71.4% |

보고된 지도 학습 설정에서 VideoMamba-M은 두 데이터셋 모두 ViViT-L보다 적은 FLOPs로 더 높은 Top-1을 기록했다. UniFormer-B는 VideoMamba-M보다 두 데이터셋에서 FLOPs가 낮았다. K400에서는 두 모델의 정확도가 비슷했고, SSV2에서는 UniFormer-B가 더 높았다. 이 비교에는 모델마다 다른 입력 크기와 사전학습 데이터가 쓰였다.

같은 입력 크기의 VideoMamba-M끼리 비교하면, 두 데이터셋 모두 마스킹 사전학습을 적용한 설정의 점수가 지도 사전학습 설정보다 높았다. SSV2에서 마스킹 사전학습을 적용한 VideoMamba-M은 $16\times288^2$ 입력에서 VideoMAE-B와 UMT-B를 앞섰다. UMT-B와 입력을 $8\times224^2$로 맞추면 순위가 뒤집혀 VideoMamba-M은 70.2%, UMT-B는 70.8%였다. K400에서도 UMT-B는 같은 8프레임의 VideoMamba-M(82.0%)과 64프레임 고해상도 설정을 모두 앞섰다.

그림 7(b)의 ImageNet 사전학습 VideoMamba-Ti는 $224\times224$에서 K400의 프레임 수를 8개에서 64개까지 늘릴수록 정확도가 높아졌다. 같은 해상도의 SSV2에서는 16프레임에서 32프레임으로 늘릴 때 정확도가 내려갔다. 해상도를 높였을 때도 정확도 상승이 일관되지는 않았다. 저자들은 SSV2 영상의 짧은 길이를 가능한 설명으로 제시한다.

![VideoMamba-Ti의 스캔 순서, 프레임 수, 해상도 비교](/assets/img/posts/videomamba-state-space-model-for-efficient-video/fig7.png){: w="800" }
_그림 7. 왼쪽은 SSV2의 스캔 순서 비교다. 오른쪽 두 그래프는 각각 K400과 SSV2에서 프레임 수와 해상도를 바꾼 결과다._

## 64프레임 처리 비용과 분 단위 비디오의 종단간 학습

그림 1의 64프레임 입력에서 VideoMamba-Ti의 처리량은 TimeSformer-Ti의 6배였고, GPU 메모리 사용량은 약 40분의 1이었다. 비교 대상 TimeSformer-Ti는 DeiT-Ti를 바탕으로 결합 시공간 어텐션을 사용한다.

![TimeSformer-Ti와 VideoMamba-Ti의 처리량 및 GPU 메모리 비교](/assets/img/posts/videomamba-state-space-model-for-efficient-video/fig1.png){: w="800" }
_그림 1. 왼쪽은 프레임 수에 따른 두 Tiny 모델의 처리량, 오른쪽은 GPU 메모리 사용량이다._

장기 비디오 실험의 VideoMamba는 K400에서 사전학습한 뒤 종단간(end-to-end)으로 미세조정한다. 표 6의 ViS4mer는 ImageNet-21K와 Kinetics-600으로 사전학습한 Swin-B에서 추출한 특징을 입력으로 받아 시간 관계를 모델링한다. 평가는 조리 활동을 분류하는 Breakfast와 평균 2.36분 길이의 절차적 작업을 분류하는 COIN에서 이뤄졌다. Turbo는 VideoMAE-B를 사용하는 종단간 기준선이다.

| 방법 | 학습 방식 | 사전학습 데이터 | 입력 프레임 | Breakfast Top-1 | COIN Top-1 |
|---|---|---|---:|---:|---:|
| ViS4mer | 사전 추출 특징 사용 | ImageNet-21K와 Kinetics-600 | — | 88.2% | 88.4% |
| Distant Supervision | 사전 추출 특징 사용 | ImageNet-21K와 HTM | — | 89.9% | 90.0% |
| Turbo | 종단간 | K400 | 32 | 86.8% | 82.3% |
| Turbo | 종단간 | K400과 HTM-AA | 32 | 91.3% | 87.5% |
| VideoMamba-Ti | 종단간 | K400 | 32 | 94.3% | 86.2% |
| VideoMamba-M, 마스킹 사전학습 백본 | 종단간 | K400 | 32 | 97.9% | 89.6% |
| VideoMamba-M, 마스킹 사전학습 백본 | 종단간 | K400 | 64 | 96.9% | 90.4% |

32프레임 VideoMamba-Ti는 Breakfast에서 ViS4mer와 두 Turbo 설정을 앞섰다. COIN에서는 ViS4mer와 HTM-AA를 추가로 사용한 Turbo가 Tiny보다 높았다. 마스킹 사전학습을 적용한 Middle에서 프레임을 32개에서 64개로 늘리면 COIN 점수는 오르고 Breakfast 점수는 내려갔다. 표 6의 최고점은 Breakfast에서 32프레임, COIN에서 64프레임 설정이 기록했다.

LVU는 1~3분 길이의 영화 클립에서 콘텐츠 이해, 메타데이터 예측, 사용자 반응 예측을 평가한다. 표 7에서 ViS4mer는 ViT-L의 사전 추출 특징을 사용하고, 32프레임 VideoMamba-Ti는 종단간으로 학습한다. 관계·발화자와 감독·장르는 높을수록 좋은 분류 정확도다. 좋아요와 조회수는 낮을수록 좋은 평균제곱오차(mean squared error, MSE)다.

| 모델 | 관계 정확도 | 발화자 정확도 | 감독 정확도 | 장르 정확도 | 좋아요 MSE | 조회수 MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Object Transformer | 53.10% | 39.40% | 51.20% | 54.60% | 0.23 | 3.55 |
| ViS4mer | 57.14% | 40.79% | 62.61% | 54.71% | 0.26 | 3.63 |
| VideoMamba-Ti, 32프레임 | 62.50% | 40.43% | 67.29% | 65.24% | 0.26 | 2.90 |

VideoMamba-Ti는 관계 분류와 감독·장르 예측에서 ViS4mer를 앞섰고, 발화자 정확도는 소폭 낮았다. 조회수 예측의 오차는 VideoMamba-Ti가 가장 낮았고, 좋아요 예측에서는 Object Transformer의 오차가 가장 낮았다.

## 비디오 단독 정렬에서 제로샷 텍스트→비디오 검색까지

비디오 단독 정렬을 마친 VideoMamba에 텍스트 인코더와 교차 모달 디코더를 연결한다. 공동 사전학습 절은 WebVid-2M의 비디오–텍스트 쌍과 CC3M의 이미지–텍스트 쌍을 사용하는 설정을 설명한다. 시각–텍스트 대조 학습과 매칭, 마스크 언어 모델링, 가려지지 않은 시각 토큰의 정렬을 함께 최적화한다. 비디오는 8프레임을 사용하고 이미지 토큰의 50%와 비디오 토큰의 80%를 가린 채 10에폭 학습한다. 위치 정보에 민감한 Mamba를 마스크 없는 입력에 맞추기 위해 마스크 없이 1에폭을 추가 학습한다.

표 8은 사전학습 쌍 수를 5,000,000·17,000,000·25,000,000으로 구분해 제로샷(zero-shot) 텍스트→비디오 검색 결과를 보고한다. 아래에는 사전학습 쌍 수가 같은 UMT와 VideoMamba를 나란히 배치했다. @1은 텍스트 질의의 정답 비디오를 검색 1위에서 찾은 질의의 백분율이다.

| 사전학습 쌍 | 백본 | MSRVTT @1 | DiDeMo @1 | ActivityNet @1 | LSMDC @1 | MSVD @1 |
|---:|---|---:|---:|---:|---:|---:|
| 5,000,000 | UMT의 ViT | 29.6% | 33.4% | 28.3% | 16.8% | 36.2% |
| 5,000,000 | VideoMamba | 32.0% | 36.6% | 35.9% | 18.0% | 38.0% |
| 17,000,000 | UMT의 ViT | 35.5% | 41.9% | 33.8% | 18.1% | 41.4% |
| 17,000,000 | VideoMamba | 34.7% | 42.0% | 40.1% | 18.4% | 40.3% |
| 25,000,000 | UMT의 ViT | 35.2% | 41.2% | 35.5% | 19.1% | 42.3% |
| 25,000,000 | VideoMamba | 35.6% | 43.1% | 41.0% | 20.4% | 42.6% |

저자들이 긴 비디오의 예로 든 ActivityNet과 DiDeMo에서는 세 규모 모두 VideoMamba의 @1이 더 높았다. 17,000,000 쌍 조건의 MSRVTT와 MSVD에서는 UMT가 더 높았다. 저자들은 자원 제약으로 VideoMamba-g 같은 더 큰 모델, 오디오의 추가, 대규모 언어 모델과 결합한 한 시간 규모의 비디오 이해를 충분히 검증하지 못했다고 밝혔다.
