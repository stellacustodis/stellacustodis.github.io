---
title: "Atlantis: Enabling Underwater Depth Estimation with Stable Diffusion"
seo_title: "Atlantis 논문 리뷰: Stable Diffusion으로 수중 깊이 추정 학습하기"
date: 2026-11-26 02:43:09 +0900
permalink: /posts/atlantis-enabling-underwater-depth-estimation-wi/
categories:
  - AI
  - Paper Review
tags: [paper-review, depth-estimation, stable-diffusion, controlnet, synthetic-data]
description: "Atlantis는 육상 깊이 맵을 조건으로 수중 영상을 합성해 단안 깊이 추정용 학습쌍을 만든다. 네 깊이 모델을 실제 수중 영상에서 평가한 결과, Atlantis로 학습한 모델은 SQUID의 모든 측정 지표에서 육상 사전학습 모델을 앞섰고 Sea-thru에서는 두 상대 오차 지표에 예외가 있었다."
related: [ldm]
paper:
  authors: "Fan Zhang, Shaodi You, Yu Li, Ying Fu"
  venue: "CVPR 2024"
  presentation: "Highlight"
  institutions: ["Beijing Institute of Technology", "University of Amsterdam", "International Digital Economy Academy"]
  code: "https://github.com/zkawfanx/Atlantis"
---

## 수중 깊이 레이블의 수집 병목과 스타일 전이의 한계

물속에서는 빛이 이동하는 거리에 따라 감쇠(light attenuation)와 후방 산란(backscatter)의 영향이 달라진다. 탁도까지 높으면 영상에서 장면의 구조를 구별하기 어려워지고, 영상으로부터 정확한 깊이를 얻기도 어렵다. Sea-thru와 SQUID는 실제 수중 장면을 제공하지만 수집 비용이 높아 규모와 장면 다양성이 제한된다. 스테레오 영상이나 비디오에서 얻은 깊이도 유효한 픽셀이 드문 경우가 있다.

기존 연구는 수중 영상 형성 모델을 이용해 색과 산란을 설명하거나, 자기지도 학습(self-supervised learning)으로 짝지어진 깊이 레이블의 부족을 우회했다. GAN 기반 스타일 전이는 육상 영상에 수중 외관을 입혀 조밀한 깊이 레이블을 활용한다. 이때 원본 영상의 장면 내용은 그대로 남는다. Atlantis는 Stable Diffusion과 수중 영상 생성용 ControlNet을 사용해 육상 깊이 맵이 지정한 공간 배치에 새로운 수중 장면을 생성한다. 그 깊이 맵을 생성 영상의 레이블로 재사용해 단안 깊이 추정(monocular depth estimation)에 필요한 학습쌍을 만든다.

## MiDaS와 BLIP2로 Depth2Underwater를 학습한다

저자들은 UIEB 학습 세트의 수중 영상 700장 각각에 사전학습된 MiDaS와 BLIP2를 적용한다. $U$가 수중 영상이면 MiDaS는 역상대 깊이(inverse relative depth) 맵 $D$를 출력하고, BLIP2는 같은 영상의 내용을 설명하는 텍스트 $T$를 생성한다.

$$
D = \mathcal{F}_{\mathrm{MiDaS}}(U)
\tag{1}
$$

$$
T = \mathcal{F}_{\mathrm{BLIP2}}(U)
\tag{2}
$$

이렇게 만든 700개 삼중항에서 $U$는 생성 목표 영상이며, $D$와 $T$는 공간 배치와 장면 내용에 대한 생성 조건이다. 이 단계에서는 Depth2Underwater ControlNet의 가중치만 갱신하고, 사전학습된 Stable Diffusion v1.5의 나머지 모듈은 동결한다.

![중간 삼중항 구성부터 ControlNet 학습, Atlantis 생성, 깊이 모델 학습까지 이어지는 과정](/assets/img/posts/atlantis-enabling-underwater-depth-estimation-wi/figure3.jpg){: w="800" }
_그림 3. 수중 영상에서 얻은 중간 삼중항은 생성기 학습에 쓰이고, 생성 영상과 육상 깊이의 쌍은 깊이 추정기 학습에 쓰인다._

## DIODE-outdoor의 한 깊이 맵에 여러 수중 장면을 대응시킨다

생성 단계에서는 $D$에 DIODE-outdoor 표본의 육상 깊이 맵을 넣고, $T$에 수중 장면을 지정하는 프롬프트를 넣는다. 역확산(reverse diffusion) 과정의 $t$번째 단계에서 $z_t$는 현재 잠재 상태다. 식 (3)의 ControlNet은 $z_t$, $D$, $T$를 받아 깊이 조건 특징 $c$를 만든다. 식 (4)는 이 특징으로 조건화한 Stable Diffusion의 생성 결과 $\bar{U}$를 나타낸다.

$$
c = \mathcal{F}_{\mathrm{CtrlNet}}(z_t, D, T)
\tag{3}
$$

$$
\bar{U} = \mathcal{F}_{\mathrm{SD}}(z_t, T \mid c)
\tag{4}
$$

그림 3과 식 (3)–(4)를 함께 보면, 한 영상을 생성하는 동안 깊이 맵 $D$와 프롬프트 $T$를 유지하면서 단계마다 현재 잠재 상태 $z_t$로 조건 특징을 계산한다. 잡음 제거를 반복한 뒤 디코더가 최종 잠재 상태를 영상으로 변환한다.

저자들은 DIODE-outdoor의 육상 표본 400개를 사용했다. 프롬프트는 “an underwater view of Atlantis”와 “a corner of lost Atlantis”이며, 깊이 맵과 프롬프트의 각 조합에서 네 번씩 샘플링해 3,200쌍을 만들었다. 같은 깊이 맵에서 여러 영상을 생성하면 하나의 공간 배치를 공유하면서 수중 장면의 내용과 외관을 다양화할 수 있다. 깊이 맵이 유효한 레이블로 쓰이려면 생성 영상이 조건으로 준 공간 배치를 따라야 한다.

저자들은 `diffusers`로 수중 영상 한 장을 생성할 때 역확산을 20단계 수행했다. 가이던스 스케일(guidance scale)은 비현실적인 조명 표현을 피하기 위해 5로 설정했다.

깊이 모델은 생성 영상 $\bar{U}$를 입력으로 받고, 그 영상을 생성할 때 사용한 깊이 맵 $D$를 레이블로 삼아 지도학습한다. 저자들은 깊이 추정 모델의 학습 설정에서 깊이값의 상한을 20 m로 뒀다. 그보다 먼 구간에서는 후방 산란이 장면 복사휘도(scene radiance)에 지배적인 영향을 준다는 점을 근거로 들었다. 실험과 모델 학습에는 NVIDIA RTX 3090을 사용했다.

학습을 마친 깊이 모델 $\mathcal{F}_{\mathrm{Depth}}$는 새 수중 영상 $U'$를 받아 깊이 맵 $D'$를 출력한다.

$$
D' = \mathcal{F}_{\mathrm{Depth}}(U')
\tag{5}
$$

## SQUID의 지표 개선과 Sea-thru의 상대 오차 예외

저자들은 Atlantis를 사용해 기존 단안 깊이 모델을 수중 장면에 적용하는 데 연구 목표를 뒀다. iDisc, NeWCRFs, IEBins, VA-DepthNet을 Atlantis에서 각각 새로 학습하고, 같은 아키텍처의 KITTI 및 NYU Depthv2 공식 사전학습 모델과 비교했다. 인코더 초기화에는 ImageNet-22k에서 사전학습된 Swin-L을 사용했다. 정량 평가는 Sea-thru의 D3·D5 부분집합과 SQUID의 실제 수중 영상에서 수행했다. 두 데이터셋의 평가용 깊이는 움직임 기반 구조 복원(Structure-from-Motion, SfM)으로 얻었다.

두 표에는 평균제곱근 오차인 RMSE, 평균 절대 상대 오차인 A.Rel, 평균 제곱 상대 오차인 S.Rel, 그리고 $\delta_1$을 실었다. 논문에서 $\delta_i$는 임계값 $1.25^i$를 만족하는 픽셀의 비율이다. 표의 $\delta_1$에 해당하는 임계값은 1.25다. 오차는 낮을수록, $\delta_1$은 높을수록 좋다.

**Sea-thru D3·D5의 실제 수중 영상에서 평가한 결과 (논문 표 1)**

| 모델 | 학습 데이터 | RMSE ↓ | A.Rel ↓ | S.Rel ↓ | $\delta_1$ ↑ |
|---|---|---:|---:|---:|---:|
| iDisc | KITTI | 5.891 | 4.702 | 44.288 | 0.093 |
| iDisc | NYU Depthv2 | 3.144 | 0.819 | 2.471 | 0.215 |
| iDisc | Atlantis | 1.371 | 1.630 | 14.279 | 0.553 |
| NeWCRFs | KITTI | 3.251 | 2.874 | 15.768 | 0.213 |
| NeWCRFs | NYU Depthv2 | 3.390 | 0.770 | 2.350 | 0.179 |
| NeWCRFs | Atlantis | 1.435 | 1.683 | 14.764 | 0.476 |
| IEBins | KITTI | 4.217 | 3.648 | 25.007 | 0.159 |
| IEBins | NYU Depthv2 | 3.287 | 0.814 | 2.373 | 0.151 |
| IEBins | Atlantis | 1.597 | 1.687 | 13.766 | 0.425 |
| VA-DepthNet | KITTI | 7.842 | 5.999 | 76.830 | 0.025 |
| VA-DepthNet | NYU Depthv2 | 2.969 | 0.969 | 2.626 | 0.143 |
| VA-DepthNet | Atlantis | 1.204 | 1.781 | 19.937 | 0.648 |

Sea-thru에서는 네 아키텍처 각각에서 Atlantis 학습 모델이 RMSE와 $\delta_1$을 포함한 논문의 아홉 지표 중 일곱 지표에서 두 육상 사전학습 모델을 앞섰다. 나머지 두 지표인 A.Rel과 S.Rel은 모든 아키텍처에서 NYU Depthv2 모델의 오차가 가장 낮았다.

**SQUID의 실제 수중 영상에서 평가한 결과 (논문 표 2)**

| 모델 | 학습 데이터 | RMSE ↓ | A.Rel ↓ | S.Rel ↓ | $\delta_1$ ↑ |
|---|---|---:|---:|---:|---:|
| iDisc | KITTI | 7.265 | 1.039 | 8.040 | 0.156 |
| iDisc | NYU Depthv2 | 8.752 | 0.737 | 6.454 | 0.016 |
| iDisc | Atlantis | 2.663 | 0.249 | 0.920 | 0.637 |
| NeWCRFs | KITTI | 6.692 | 0.579 | 3.930 | 0.197 |
| NeWCRFs | NYU Depthv2 | 8.957 | 0.766 | 6.740 | 0.013 |
| NeWCRFs | Atlantis | 2.563 | 0.229 | 0.830 | 0.675 |
| IEBins | KITTI | 7.353 | 1.059 | 9.476 | 0.207 |
| IEBins | NYU Depthv2 | 8.839 | 0.740 | 6.532 | 0.013 |
| IEBins | Atlantis | 2.896 | 0.263 | 0.992 | 0.615 |
| VA-DepthNet | KITTI | 8.753 | 1.299 | 12.381 | 0.148 |
| VA-DepthNet | NYU Depthv2 | 8.274 | 0.657 | 5.747 | 0.042 |
| VA-DepthNet | Atlantis | 2.666 | 0.204 | 0.703 | 0.705 |

SQUID에서는 네 아키텍처 각각에서 Atlantis 학습 모델이 두 상대 오차를 포함한 논문의 아홉 지표 모두에서 두 육상 사전학습 모델을 앞섰다. 깊이 조건, 프롬프트, 샘플링 설정 각각의 효과를 알려면 해당 요소를 개별적으로 바꾼 비교가 필요하다.

## 수역과 장면 경계에서 달라지는 깊이 예측

저자들은 UIEB 테스트 세트와 Sea-thru의 정성 비교에서 육상 학습 모델이 물 영역에 안개처럼 퍼지는 깊이 예측을 내놓거나 물체 사이의 상대 거리를 잘못 표현한 사례를 제시했다. Atlantis 학습 모델은 같은 영상에서 물 영역과 물체를 더 뚜렷하게 구별했다. Sea-thru를 비교한 그림 5에서는 둥근 산호와 뒤쪽 물 영역 사이의 깊이 경계가 그 차이를 보여준다.

대규모 데이터로 학습한 MiDaS는 그림 6에서 정성 비교의 참고 모델로 등장한다. 제시된 영상에서는 Atlantis로 학습한 IEBins가 MiDaS보다 물 영역의 경계를 선명하게 표현했다. 그림 7은 물빛과 화면에 나타나는 흐림의 정도가 서로 다른 장면, 그리고 인공조명이 있는 장면의 깊이 예측을 보여준다.

## Sea-thru의 색 복원에 단안 깊이를 사용한다

Sea-thru의 수중 영상 개선(underwater image enhancement) 알고리즘은 거리 맵(range map)을 사용해 물의 영향을 제거한다. 저자들은 스테레오나 비디오에서 얻는 거리 맵 자리에 단일 수중 영상으로 추정한 깊이를 넣었다. 그림 8의 iDisc 비교에서는 KITTI 학습 모델의 깊이를 사용한 결과에 붉은 색조와 인공물이 나타났고, Atlantis 학습 모델의 깊이를 사용한 결과에서는 이런 문제가 줄었다. 두 결과는 같은 영상 개선 알고리즘에서 거리 맵을 바꿨을 때의 차이를 보여준다.

![Atlantis 학습 모델의 추정 깊이로 Sea-thru를 적용한 입력 영상과 개선 결과](/assets/img/posts/atlantis-enabling-underwater-depth-estimation-wi/figure9.jpg){: w="800" }
_그림 9. 왼쪽과 가운데는 UIEB, 오른쪽 위 세 행은 Sea-thru, 오른쪽 맨 아래는 SQUID의 입력과 개선 결과다._

## LLaVA가 구별한 수중 장면과 수중 스타일

저자들은 합성 영상의 도메인 격차(domain gap)를 살펴보기 위해 LLaVA v1.5에 각 영상이 수중 영상인지 물었다. 수중 장면으로 판정된 비율은 Atlantis 생성 영상에서 100%, UW-GAN 영상에서 18%였다. 그림 10에서 LLaVA는 UW-GAN이 수중 색조를 입힌 영상을 냉장고와 싱크대가 있는 주방으로 읽었다. 같은 깊이 맵을 사용한 Atlantis의 생성 결과는 산호초와 해양 생물이 있는 수중 장면으로 판정했다.

![수중 색조를 입힌 주방과 깊이 조건으로 생성한 장면에 대한 LLaVA 판정](/assets/img/posts/atlantis-enabling-underwater-depth-estimation-wi/figure10.png){: w="700" }
_그림 10. LLaVA v1.5가 같은 질문에 대해 두 합성 영상을 각각 주방과 수중 장면으로 판정한 예시다._

LLaVA의 응답률은 합성 영상의 장면이 수중으로 인식되는 정도를 나타낸다. 실제 수중 영상에서의 깊이 오차는 Sea-thru와 SQUID의 평가용 깊이를 기준으로 측정했다. 저자들은 학습 데이터의 규모와 다양성을 늘리거나 혼합 학습을 적용하는 방향을 후속 연구로 제안했다.
