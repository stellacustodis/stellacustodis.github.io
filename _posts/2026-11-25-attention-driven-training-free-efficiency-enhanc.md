---
title: "Attention-Driven Training-Free Efficiency Enhancement of Diffusion Models"
seo_title: "AT-EDM 논문 리뷰: 재학습 없이 SD-XL 토큰 가지치기"
date: 2026-11-25 21:58:46 +0900
permalink: /posts/attention-driven-training-free-efficiency-enhanc/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, stable-diffusion, attention, token-pruning]
description: "AT-EDM은 어텐션 맵으로 SD-XL의 토큰을 골라 재학습 없이 디노이징 단계당 연산량을 줄인다. 샘플링 시간은 어텐션 맵을 얻는 방식과 가지치기 위치에 따라 달라진다."
related: [token-merging-for-fast-stable-diffusion, deepcache, evit-expediting-vision-transformers-via-token-re, dynamicvit-efficient-vision-transformers-with-dy, clockwork-diffusion-efficient-generation-with-mo]
paper:
  authors: "Hongjie Wang, Difan Liu, Yan Kang, Yijun Li, Zhe Lin, Niraj K. Jha, Yuchen Liu"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Princeton University", "Adobe"]
---

## SD-XL에서 디노이징 한 단계의 비용을 줄이는 자리

Stable Diffusion XL(SD-XL)은 디노이징 단계마다 이미지 토큰에 어텐션(attention)을 적용한다. AT-EDM은 이때 계산한 어텐션 맵으로 토큰의 중요도를 매겨 후속 층이 처리할 토큰 수를 줄인다. 합성곱 직전에는 남은 토큰을 복사해 공간 격자의 빈 위치를 채운다. 이미지 배치가 형성되는 초기 단계에는 일부 블록에서 가지치기를 생략한다. 이 과정에 백본 재학습은 필요하지 않다. [AT-EDM 프로젝트 페이지](https://atedm.github.io)

잠재 확산 모델(latent diffusion model)은 확산 과정의 계산을 픽셀 공간에서 잠재 공간으로 옮겨 비용을 줄인다. 그 위에서 효율적인 샘플링은 디노이징 단계 수를 줄이고, 구조 경량화(architectural compression)는 단계당 비용을 줄인다. U-Net의 ResNet 블록과 어텐션 블록을 증류로 제거하는 선행 접근은 백본 재학습을 요구한다. 토큰 병합(Token Merging, ToMe)은 재학습 없이 토큰 임베딩의 유사도로 합칠 토큰을 찾는다. AT-EDM은 이미지 편집 연구에서 활용한 어텐션 맵을 토큰 순위 산정과 복원에 사용한다.

논문의 그림 2에서 1024픽셀 이미지 생성 시 SD-XL U-Net의 연산량은 어텐션 블록이 5,108 GFLOPs, 합성곱과 ResNet 부분이 1,623 GFLOPs다. 어텐션 블록 안에는 여러 층이 연이어 있으므로, 앞쪽 층에서 토큰을 줄이면 뒤쪽 층들이 더 짧은 토큰열을 처리한다. 블록을 빠져나갈 때는 합성곱이 요구하는 공간 배치를 되살려야 한다.

![한 디노이징 단계 안의 토큰 가지치기와 복원 절차, 단계에 따른 가지치기 스케줄](/assets/img/posts/attention-driven-training-free-efficiency-enhanc/figure3.png){: w="800" }
_그림 3. 위쪽 도식의 주황색 칸은 유지 토큰, 점선 칸은 제거 위치, 빨간색 칸은 복사로 채운 위치다. 아래쪽의 초록색 구간은 가지치기를 완화한 초기 디노이징 단계다._

## Query에서 Key로 전달되는 중요도와 G-WPR 순위

한 층의 한 헤드에서 어텐션 맵을 $A\in\mathbb{R}^{M\times N}$으로 둔다. $M$은 Query 토큰 수, $N$은 Key 토큰 수다. 행 $i$의 Query $q_i$가 열 $j$의 Key $k_j$에 주는 어텐션 $A_{i,j}$는 방향 그래프에서 $q_i\to k_j$ 간선의 가중치다. $s_Q^t\in\mathbb{R}^{M}$과 $s_K^t\in\mathbb{R}^{N}$은 반복 인덱스 $t$에서 각 축의 토큰 중요도를 담는다.

Zero-TPrune의 가중 페이지랭크(Weighted Page Rank, WPR)는 현재 중요도가 높은 토큰의 투표에 더 큰 가중치를 준다. 일반화된 가중 페이지랭크(Generalized Weighted Page Rank, G-WPR)의 알고리즘 1도 $A^\top s_Q^t$로 Query의 중요도를 Key 쪽에 전달한다. 이 행렬곱에서 Key $k_j$에 해당하는 성분을 전개하면 다음과 같다.

$$
s_K^{t+1}(k_j)=\sum_{i=1}^{M} A_{i,j}\,s_Q^t(q_i).
$$

현재 중요도가 높고 $k_j$에 큰 어텐션을 주는 Query일수록 해당 Key의 다음 점수에 더 크게 기여한다. $N$개 Key 점수마다 $M$개 항을 합하므로 어텐션 맵 하나에서 이 행렬곱을 한 번 계산하는 비용은 $O(MN)$이다.

자기 어텐션(self-attention)에서는 Query와 Key가 같은 이미지 토큰에 해당하므로 갱신한 Key 점수를 같은 위치의 Query에 돌려준다. 교차 어텐션(cross-attention)에서는 Query가 이미지 토큰이고 Key가 프롬프트의 텍스트 토큰이다. 원문 식 (1)은 텍스트 Key 점수를 어텐션으로 가중합한 뒤 해당 Query의 어텐션 분포 엔트로피로 나눠 이미지 Query 점수를 구한다.

$$
s_Q^{t+1}(q_i)=f(A,s_K^{t+1})=
\frac{\sum_{j=1}^{N}A_{i,j}\,s_K^{t+1}(k_j)}{-\sum_{j=1}^{N}A_{i,j}\ln A_{i,j}}.
$$

분자는 $q_i$가 높은 점수의 텍스트 Key에 어텐션을 많이 줄수록 커진다. 분모는 같은 Query의 어텐션이 여러 Key에 고르게 분산될수록 커진다. 저자들은 이 매핑을 교차 어텐션 기반 순위의 기본 설정으로 사용했다.

알고리즘 1은 모든 Query에 같은 초기 점수를 주고 최소 한 번 점수를 갱신한다. 매 반복에서 Key 점수를 Query 쪽으로 돌려준 뒤 새 Query 점수 벡터를 그 크기로 나눈다. 직전 Query 점수 벡터와의 차이가 허용 오차 $\epsilon$ 이하가 되면 마지막 점수를 반환한다. 논문은 헤드마다 이 반복을 수행한 뒤 같은 이미지 위치의 점수를 제곱평균제곱근(root mean square, RMS)으로 모은다. 일부 헤드에서 특히 높은 점수를 받은 토큰에 더 큰 비중을 주는 집계다. 상위 $k$개 토큰의 위치로 마스크를 만들고 순방향 신경망(feed-forward network, FFN) 뒤에서 적용한다.

그림 8의 비교 사례에서는 교차 어텐션 기반 순위가 배경 토큰을 많이 제거했다. 남은 배경 토큰이 적으면 뒤의 복사 단계에서도 배경을 채우기 어렵다. 기본 가지치기 구성은 자기 어텐션 기반 순위를 사용한다.

![교차 어텐션과 자기 어텐션으로 만든 토큰 마스크 및 생성 이미지 비교](/assets/img/posts/attention-driven-training-free-efficiency-enhanc/figure8.jpg){: w="700" }
_그림 8. 왼쪽 세 열에는 원본 SD-XL과 두 G-WPR 구성의 생성 이미지가 있다. 오른쪽 두 열의 마스크에서 검은색은 제거된 토큰이다._

## ResNet에 넘기기 전에 빠진 공간 위치를 채우는 법

남은 토큰은 원래 격자에서 흩어진 위치를 차지한다. ResNet의 합성곱에 넘기려면 각 빈 위치에 값을 채워야 한다. 유사도 기반 복사(similarity-based copy)는 가지치기 전에 얻은 자기 어텐션 맵을 헤드 축으로 평균한 뒤, 제거된 위치 $j$에 해당하는 **Key 열**을 본다. 그 열에서 **유지된 Query 행**만 후보로 두고, $j$에 가장 큰 어텐션을 보낸 위치를 복사 원본으로 고른다. 저자들은 같은 열 안에서는 어텐션을 받는 토큰의 중요도가 고정되므로, Query 위치에 따라 달라지는 어텐션을 유사도의 단서로 삼을 수 있다고 본다. 논문의 그림 4에서는 이 규칙으로 2번과 3번 위치의 복사 원본을 각각 1번과 4번으로 고른다.

그림 4의 선택 규칙을 논문의 기본 실험 구성에 맞춰 계산 순서로 풀어쓰면 다음과 같다.

```text
첫 번째 어텐션 층의 자기 어텐션 맵을 헤드 축으로 평균한다.
G-WPR 점수로 유지할 원래 위치의 집합 R을 고른다.
각 삭제 위치 j에 대해 R에서 평균 어텐션 A_avg[i, j]가 가장 큰 i를 기록한다.

첫 번째 층의 FFN 출력에서 R 위치의 토큰을 골라 후속 어텐션 층에 전달한다.
후속 층의 출력 토큰을 원래 유지 위치에 배치한다.
각 삭제 위치를 앞에서 기록한 유지 위치의 출력값으로 채운다.
공간 격자를 복원해 ResNet 블록에 전달한다.
```

일반 절차에서는 블록 안의 연속된 여러 층에서 가지치기를 반복할 수 있으며, ResNet 직전의 마지막 어텐션 층은 가지치기 대상에서 제외한다. 기본 실험에서는 가지치기를 적용하는 블록의 첫 어텐션 층 뒤에서만 토큰을 줄인다.

그림 9의 사례에서 영 패딩, 바이큐빅 보간(bicubic interpolation), 직접 복사(direct copy)는 달의 윤곽 일부를 잃었다. 저자들은 삭제 위치 주변에 다른 삭제 위치가 많으면 보간 값이 0에 가까워진다고 설명한다. 직접 복사는 가지치기 전의 같은 위치 값을 가져오므로 후속 어텐션 층의 갱신이 그 값에 반영되지 않는다. 유사도 기반 복사는 후속 층을 통과한 유지 토큰의 값을 사용하며, 이 사례에서 달의 윤곽을 유지했다.

![원본 SD-XL과 네 가지 토큰 복원법의 특징 맵 및 생성 이미지 비교](/assets/img/posts/attention-driven-training-free-efficiency-enhanc/figure9.jpg){: w="700" }
_그림 9. 위 행은 특징 맵, 아래 행은 생성 이미지다. 왼쪽부터 원본 SD-XL, 영 패딩, 바이큐빅 보간, 직접 복사, 유사도 기반 복사 순이다._

## 처음 15단계에서 다운·업 블록의 가지치기를 줄이는 DSAP

그림 5에서 디노이징 초반의 어텐션 맵 분산은 작고 빠르게 증가한다. 이어지는 구간에서는 분산이 커진 상태로 천천히 증가하고, 중간 단계에서는 높은 수준에서 거의 일정하다. 저자들은 초반 어텐션이 여러 토큰에 비슷한 값을 주는 상황에서는 중요도 순위로 제거할 위치를 가려내기 어렵다고 해석한다. 초반 단계가 이미지 배치를 형성한다는 점도 이 구간에서 토큰을 더 남기는 근거다.

![초기 단계와 중간 단계에서 서로 다른 추세를 보이는 어텐션 맵 분산](/assets/img/posts/attention-driven-training-free-efficiency-enhanc/figure5.png){: w="700" }
_그림 5. 가로축은 디노이징 단계 번호, 세로축은 로그 눈금으로 표시한 어텐션 맵 분산이다._

디노이징 단계별 가지치기(Denoising-Steps-Aware Pruning, DSAP)는 처음 $\tau$번의 디노이징에서 다운샘플링 단계마다 **첫 어텐션 블록**을, 업샘플링 단계마다 **마지막 어텐션 블록**을 가지치기 대상에서 제외한다. 중앙 단계의 어텐션 블록에는 초기부터 기본 가지치기를 적용한다. 초기 구간이 지나면 다운샘플링과 업샘플링 블록에도 기본 구성을 적용한다.

논문은 초기 예외 구간의 길이를 0, 5, 15, 30, 45단계로 바꾸면서 전체 FLOPs 예산을 맞추도록 가지치기 비율도 조정했다. 0단계는 DSAP를 사용하지 않은 설정이다. 비교한 후보 가운데 처음 15단계에 예외를 적용했을 때 생성 품질이 가장 좋았다. 이 경계는 어텐션 맵 분산이 커진 뒤 증가 속도가 느려진 구간에 속한다. 저자들은 초반에 가지치기를 더 강하게 적용한 스케줄도 시험했고, 초반에 완화한 스케줄보다 품질이 낮았다고 보고했다.

![초반 가지치기 완화 구간의 길이를 바꾼 생성 품질 비교](/assets/img/posts/attention-driven-training-free-efficiency-enhanc/figure10.jpg){: w="700" }
_그림 10. 원본 SD-XL 옆에 표시된 단계 수는 전체 50단계 중 가지치기를 완화한 초기 구간의 길이다._

## CFG와 연산 예산에 따른 FID·CLIP 비교

실험은 SD-XL에서 1024×1024 이미지를 생성하며, 기본 샘플러 `EulerEDMSampler`로 50단계를 실행한다. 분류기 없는 가이던스(classifier-free guidance, CFG)의 기본 스케일은 7.0이다. 단계당 평균 4.1 TFLOPs를 목표로 한 AT-EDM은 가지치기가 적용되는 블록의 첫 어텐션 층 뒤에서 토큰의 63%를 제거하고, DSAP 예외 구간을 처음 15단계로 설정한다. ToMe는 같은 예산을 맞추기 위해 병합 비율을 50%로 두고, 모든 어텐션 층의 자기 어텐션·교차 어텐션·FFN으로 적용 범위를 넓혔다.

논문의 그림 6은 6.7 TFLOPs의 원본 SD-XL과 4.1 TFLOPs로 예산을 맞춘 가속 구성을 비교한다. 같은 예산에서 저자들의 가지치기 방식이 ToMe보다 인물의 얼굴과 피사체의 질감, 사물 사이의 관계를 더 잘 유지한 사례가 나왔다. 이젤 위에 라쿤을 그린 렘브란트 그림을 요청한 예에서 DSAP를 적용하지 않은 ToMe는 이젤 위 그림과 벽의 라쿤 그림을 따로 생성했다. 저자들의 가지치기 방식은 DSAP 없이도 라쿤 그림을 이젤 위에 배치했다. ToMe에도 대응하는 초기 블록의 병합을 꺼서 DSAP를 적용했으며, 두 방법 모두 FLOPs를 고정한 비교에서 사물의 배치가 개선된 사례를 보였다.

정량 평가는 MS-COCO 2017 검증 세트의 캡션으로 제로샷(zero-shot) 이미지 5,000장을 생성해 진행했다. FID는 낮을수록, 텍스트와 이미지의 정렬을 나타내는 CLIP 점수는 높을수록 유리하다. CFG 스케일을 바꿔 비교한 그림 7에서 기본 AT-EDM은 4.1 TFLOPs의 ToMe보다 대부분의 시험 지점에서 낮은 FID와 높은 CLIP 점수를 기록했다. 그림에는 두 번째 특징 해상도(feature level)에서 가지치기를 생략한 **AT-EDM†(4.5 TFLOPs)**의 FID·CLIP 곡선도 별도로 표시된다.

![CFG 스케일에 따른 원본 SD-XL, ToMe, 기본 AT-EDM, AT-EDM†의 FID·CLIP 곡선](/assets/img/posts/attention-driven-training-free-efficiency-enhanc/figure7.png){: w="700" }
_그림 7. 가로축은 OpenCLIP ViT-g14의 CLIP 점수, 세로축은 FID다. 논문은 낮은 FID와 높은 CLIP 점수가 만나는 오른쪽 아래 구간을 확대했다._

표 1은 연산 예산별 비교다. SD-XL†의 CFG 스케일은 4.0이며, 나머지 행은 모두 7.0이다.

| 모델 | FID ↓ | CLIP ↑ | TFLOPs |
|---|---:|---:|---:|
| SD-XL | 31.94 | 0.3284 | 6.7 |
| SD-XL† | 27.30 | 0.3226 | 6.7 |
| ToMe-a | 58.76 | 0.2954 | 2.9 |
| AT-EDM-a | 52.00 | 0.2784 | 2.9 |
| ToMe-b | 40.94 | 0.3154 | 3.6 |
| AT-EDM-b | 29.80 | 0.3095 | 3.6 |
| ToMe-c | 35.27 | 0.3198 | 4.1 |
| AT-EDM-c | 28.04 | 0.3209 | 4.1 |
| ToMe-d | 32.46 | 0.3235 | 4.6 |
| AT-EDM-d | 27.23 | 0.3245 | 4.5 |

4.1 TFLOPs는 원본의 6.7 TFLOPs보다 38.8% 적은 연산량이다. 4.1 TFLOPs와 CFG 7.0에서 AT-EDM은 ToMe보다 FID가 7.23점 낮고 CLIP 점수도 높다. 논문이 별도 비교 기준으로 삼은 CFG 4.0의 SD-XL†는 FID가 27.30이다. 이 기준과의 격차는 ToMe의 7.97점에서 AT-EDM의 0.74점으로 줄어든다. 2.9 및 3.6 TFLOPs에서는 AT-EDM의 FID가 더 낮고 ToMe의 CLIP 점수가 더 높다.

## 어텐션 맵을 얻는 비용이 지연 시간을 바꾼다

논문이 사용한 당시 xFormers의 융합 연산(fused operation, FO) 구현에서는 어텐션 맵을 중간 결과로 반환하지 않았다. G-WPR과 토큰 복원을 적용하려면 이 맵을 추가로 얻어야 한다. 표 2는 융합 연산을 끈 경우, 맵을 따로 얻는 당시 구현(current implementation, CI), 맵을 중간 결과로 제공하는 설계 조건(desired implementation, DI)의 샘플링 시간을 비교한다.

| 항목 | SD-XL | ToMe | AT-EDM | AT-EDM† |
|---|---:|---:|---:|---:|
| 단계당 평균 연산량 (TFLOPs) | 6.7 | 4.1 | 4.1 | 4.5 |
| 융합 연산 미사용 (초) | 31.0 | 21.0 | 20.3 | 22.1 |
| 융합 연산 사용, CI (초) | 18.0 | 17.7 | 18.3 | 15.6 |
| 융합 연산 사용, DI (초) | 18.0 | 17.7 | 16.3 | 15.3 |

융합 연산을 끄면 기본 AT-EDM의 샘플링 시간이 원본의 31.0초에서 20.3초로 줄어 속도가 약 1.53배가 된다. CI에서는 기본 AT-EDM이 18.3초로 원본보다 0.3초 느리다. 저자들의 분석에 따르면 융합 연산을 사용할 때 두 번째 특징 해상도에서 가지치기를 적용하는 비용이 해당 구간에서 절약한 시간보다 컸다. 그림 7에서 별도 품질 곡선으로 비교한 AT-EDM†는 이 구간에서 가지치기를 생략한다. 이 변형은 단계당 평균 4.5 TFLOPs를 사용하며, CI에서는 15.6초로 표의 구성 가운데 가장 빨랐다.
