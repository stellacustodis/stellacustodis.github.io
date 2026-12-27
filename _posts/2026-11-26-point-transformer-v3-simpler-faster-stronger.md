---
title: "Point Transformer V3: Simpler, Faster, Stronger"
seo_title: "Point Transformer V3 논문 리뷰: 점군 직렬화로 단순하고 빠르게"
date: 2026-11-26 17:53:26 +0900
permalink: /posts/point-transformer-v3-simpler-faster-stronger/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, transformer, serialization, 3d-perception]
description: "Point Transformer V3가 공간 채움 곡선으로 점군을 직렬화해 어텐션 패치를 구성하는 방법을 살펴본다. 패치 크기와 위치 인코딩의 효과를 ScanNet 검증 및 실내외 백본 효율 실험에서 비교한다."
related: [point-transformer, point-transformer-v2-grouped-vector-attention-an, pointrwkv-efficient-rwkv-like-model-for-hierarch, scatterformer-efficient-voxel-transformer-with-s, 4d-spatio-temporal-convnets-minkowski-convolutio]
paper:
  authors: "Xiaoyang Wu, Li Jiang, Peng-Shuai Wang, Zhijian Liu, Xihui Liu, Yu Qiao, Wanli Ouyang, Tong He, Hengshuang Zhao"
  venue: "CVPR 2024"
  presentation: "Oral"
  institutions: ["The University of Hong Kong", "Shanghai AI Laboratory", "The Chinese University of Hong Kong, Shenzhen", "Peking University", "MIT"]
  code: "https://github.com/Pointcept/PointTransformerV3"
---

## 점군을 정렬해 넓힌 어텐션 패치

Point Transformer V3(PTv3)는 공간 좌표를 기준으로 점군(point cloud)에 순서를 부여하고, 그 순서에서 연속한 점을 패치로 묶어 어텐션(attention)을 계산한다. 직렬화(serialization) 순서로 기하학적 근접성을 근사해 각 점의 정확한 최근접 이웃을 매번 탐색하는 비용을 줄인다. 논문은 PTv2의 16점 설정과 PTv3의 기본 1,024점 설정을 비교하고, 패치 크기와 위치 인코딩, 패치 간 정보 교환의 효과를 각각 평가한다.

## PTv2 순전파의 54%를 차지한 두 연산

불규칙하게 분포한 점군에서 PTv1은 K-최근접 이웃(K-nearest neighbors, KNN) 탐색으로 각 점 주변의 이웃을 구성했다. PTv2는 KNN 사용 횟수를 줄였지만, 논문의 측정에서 KNN 탐색은 여전히 순전파 시간의 28%를 차지했다. 점 쌍의 상대 위치를 계산해 임베딩으로 변환하는 상대 위치 인코딩(relative positional encoding, RPE)에는 26%가 들었다. 두 연산의 비용은 한 번에 참조할 이웃의 수를 늘리는 데 제약이 됐다.

![PTv2 구성 요소별 순전파 시간 비중](/assets/img/posts/point-transformer-v3-simpler-faster-stronger/figure2.png){: w="700" }
_그림 2. 직사각형의 면적은 PTv2 구성 요소별 순전파 시간 비중을 나타낸다._

PTv3의 설계에는 3차원 인식 모델의 학습 규모를 키운 선행 연구가 영향을 주었다. 논문이 인용한 희소 합성곱(sparse convolution) 기반 연구는 여러 데이터셋을 함께 활용해 ScanNet 의미 분할의 평균 교집합 대 합집합 비율(mean intersection over union, mIoU)을 72.2%에서 77.0%로 높였다. 희소 합성곱에서 커널을 키워 수용 영역(receptive field)을 넓히면 연산 비용이 늘어난다. PTv3는 어텐션에 들어가는 점을 정렬된 점열에서 가져오는 방식으로 수용 영역의 확장 비용을 낮춘다.

앞선 직렬화 계열에서 OctFormer는 옥트리(octree)를 만드는 과정에서 얻는 Z-order와 유사한 순서를 활용하고, FlatFormer는 윈도 기반으로 포인트 필러(point pillar)를 정렬해 묶는다. PTv3는 같은 점군에 여러 공간 순서를 부여하고, 블록마다 적용하는 패턴을 바꿔 패치를 구성한다.

## 격자 좌표를 64비트 정렬 키로 바꾸기

논문에서 공간 채움 곡선(space-filling curve) $\varphi$는 정수 순서와 이산 격자 좌표를 일대일로 대응시킨다. 3차원에서는 $\varphi \colon \mathbb Z \to \mathbb Z^3$이고, 역함수 $\varphi^{-1}$는 격자 좌표를 곡선 위의 순서를 나타내는 정수로 바꾼다. PTv3는 계산이 간단한 Z-order와 공간 근접성을 더 잘 보존하는 Hilbert 곡선을 사용한다. 각 곡선에 좌표축의 탐색 순서를 바꾼 Trans 변형을 더해 네 가지 정렬 패턴을 만든다.

![네 공간 채움 곡선이 같은 점군에 부여하는 순서와 패치](/assets/img/posts/point-transformer-v3-simpler-faster-stronger/figure3.png){: w="800" }
_그림 3. 각 조합의 왼쪽은 격자 위 곡선, 가운데는 곡선으로 정렬한 점열, 오른쪽은 그 점열을 나눈 패치다._

점의 위치를 $\mathbf p \in \mathbb R^3$, 격자 간격을 $g$, 배치 안에서 점군을 구분하는 정수 인덱스를 $b$로 둔다. $k$는 64비트 코드에서 위치에 할당한 하위 비트 수다. 논문 §4.1은 직렬화 코드를 다음과 같이 정의한다.

$$
\mathrm{Encode}(\mathbf p,b,g)
=
(b\ll k)\mid\varphi^{-1}\!\left(\left\lfloor\frac{\mathbf p}{g}\right\rfloor\right).
$$

$\lfloor\mathbf p/g\rfloor$는 좌표축마다 격자 셀을 구하고, $\varphi^{-1}$는 그 3차원 셀 좌표를 하나의 정수로 바꾼다. $\ll$은 비트 왼쪽 시프트이고 $\mid$는 비트 OR다. 배치 인덱스를 $k$비트 왼쪽으로 옮겨 코드의 상위 부분에 놓고, 위치 순서를 하위 부분에 넣는다.

위치 코드 $s=\varphi^{-1}(\lfloor\mathbf p/g\rfloor)$가 $0\le s<2^k$를 만족하고 전체 코드가 표현 범위 안에 있으면 두 비트 영역이 겹치지 않는다. 이 조건에서 OR의 결과는 정수 $2^k b+s$와 같다. 코드를 정렬하면 같은 점군에 속한 점들이 연속한 구간을 이루고, 구간 안에서는 곡선 위의 위치 순서가 적용된다. PTv3는 각 패턴의 정렬 결과를 인덱스 매핑으로 보관해 패턴에 따라 서로 다른 순서로 점 특성을 읽을 수 있다.

## 직렬화 패치의 구성과 블록 간 정보 교환

직렬화 어텐션(serialized attention)은 점군별 정렬 인덱스에서 연속한 구간을 읽어 일정한 크기의 패치로 나누고, 각 패치 안에서 내적 어텐션(dot-product attention)을 계산한다. 마지막 패치에 슬롯이 부족하면 같은 점군의 인접 패치에서 점의 인덱스를 빌려 채운다. 패딩(padding) 슬롯도 원래 점 배열을 가리키므로, 정렬과 패딩을 결합한 인덱스로 점 특성을 한 번에 읽을 수 있다. 이렇게 구성한 이웃은 정렬 순서에 따라 달라지며, KNN이 찾는 기하학적 최근접 이웃을 놓칠 수 있다.

같은 패치 분할을 계속 쓰면 서로 다른 패치의 점이 후속 어텐션에서 직접 상호작용할 기회가 줄어든다. **Shift Dilation**은 일정 간격으로 점을 묶고, **Shift Patch**는 패치의 분할 시작점을 옮긴다. **Shift Order**는 연속된 블록에 서로 다른 직렬화 패턴을 순환 배정한다. **Shuffle Order**는 이 순환에 쓸 패턴 목록을 섞으며, PTv3는 목록을 섞는 절차를 격자 풀링(grid pooling)에 통합한다. 곡선 순서가 바뀌면 이전 블록에서 서로 다른 패치에 있던 점이 다음 블록에서 같은 패치에 들어갈 수 있다.

![기본 패치 분할과 네 가지 패치 상호작용 방식](/assets/img/posts/point-transformer-v3-simpler-faster-stronger/figure5.png){: w="700" }
_그림 5. 위쪽 세 패널은 점을 묶는 방법을, 아래쪽 두 패널은 어텐션 블록에 직렬화 패턴을 배정하는 방법을 보여준다._

Table 2는 ScanNet 의미 분할 검증 성능과 지연 시간을 비교한다. 지연 시간은 RTX 4090 한 장에서 배치 크기 1로 전체 검증 세트를 대상으로 측정한 평균이다. 각 셀은 `검증 mIoU(%) / 지연(ms)`이고, 추가 전략 열에는 Shift Order가 기본으로 적용된다. 패턴이 하나인 경우 Shift Order와 Shuffle Order는 같은 정렬을 사용한다.

| 직렬화 패턴 | Shift Order | + Shift Dilation | + Shift Patch | + Shuffle Order |
|---|---:|---:|---:|---:|
| Z-order | 74.3 / 54 | 75.5 / 89 | 75.8 / 86 | 74.3 / 54 |
| Z-order + Trans Z-order | 76.0 / 55 | 76.3 / 92 | 76.1 / 89 | 76.9 / 55 |
| Hilbert + Trans Hilbert | 76.2 / 60 | 76.1 / 98 | 76.2 / 94 | 76.8 / 60 |
| 네 패턴 모두 | 76.5 / 61 | 76.8 / 99 | 76.6 / 97 | 77.3 / 61 |

Z-order 한 종류에서는 Shift Dilation과 Shift Patch가 검증 성능을 높였다. 저자들은 두 방식에서 늘어난 지연을 어텐션 마스크(attention mask)에 의존하는 구조와 연결한다. 네 패턴을 모두 사용한 경우 Shuffle Order는 순환 배정과 같은 61 ms에 더 높은 mIoU를 기록했다.

## xCPE의 희소 합성곱과 블록 구성

PTv3의 확장 조건부 위치 인코딩(enhanced conditional positional encoding, xCPE)은 어텐션 앞에 희소 합성곱 층을 배치하고 스킵 연결(skip connection)을 둔다. 희소 합성곱이 공간 이웃의 정보를 점 특성에 반영하면 패치 내부 어텐션은 그 특성을 입력으로 사용한다. 위치 인코딩 계산이 어텐션 바깥에서 끝나므로 어텐션 본체에는 FlashAttention을 적용할 수 있다.

블록은 사전 정규화(pre-norm) 구조를 사용해 어텐션과 MLP의 입력에 각각 층 정규화(layer normalization, LN)를 적용한다. 스테이지 사이의 격자 풀링은 PTv2에서 이어받았으며 배치 정규화(batch normalization, BN)를 유지한다. 저자들은 풀링에서 BN을 LN으로 바꾼 설정의 결과를 바탕으로 BN이 풀링 중 특성 분포를 안정화할 가능성을 제시한다. 백본은 U-Net 구조이며, 네 인코더 스테이지의 블록 수는 `[2, 2, 6, 2]`, 네 디코더 스테이지의 블록 수는 `[1, 1, 1, 1]`이다. 인코더 쪽의 네 격자 확장 비율은 직전 풀링 단계 기준으로 각각 2배다.

Table 3은 같은 ScanNet 검증 조건에서 위치 인코딩을 바꿔 측정한 결과다.

| 위치 인코딩 | 검증 mIoU (%) | 지연 (ms) |
|---|---:|---:|
| APE | 72.1 | 50 |
| RPE | 75.9 | 72 |
| cRPE | 76.8 | 101 |
| CPE | 76.6 | 58 |
| xCPE | 77.3 | 61 |

CPE에서 xCPE로 바꾸면 지연이 3 ms 늘고 mIoU는 0.7퍼센트포인트 높아졌다. xCPE는 cRPE보다 높은 mIoU를 기록하면서 지연은 40 ms 짧았다.

## ScanNet 패치 크기별 성능과 실내외 백본 효율

패치 크기 $P$는 한 패치의 어텐션에서 함께 처리하는 점 슬롯 수다. 패치를 키우면 직렬화 점열에서 읽는 구간이 길어진다. 새로 포함되는 점들의 공간 범위는 곡선과 점 분포에 따라 달라진다. 모든 패치가 크기 $P$이고 패딩 후 전체 슬롯 수가 $M$이면, 한 패치에서 자기 자신을 포함한 순서 있는 쌍은 $P^2$개다. 전체 패치의 쌍을 합하면 다음과 같다.

$$
\frac{M}{P}\,P^2=MP.
$$

전체 슬롯 수가 같을 때 쌍의 수는 $P$에 비례한다. 실제 지연과 메모리 사용량은 이 쌍들을 처리하는 방식에도 좌우된다.

Table 4는 PTv3의 패치 크기를 바꿔 ScanNet 의미 분할 검증 성능을 비교한다.

| 패치 크기 (점) | 평균 mIoU (%) | 표준편차 |
|---:|---:|---:|
| 16 | 75.0 | 0.15 |
| 32 | 75.6 | 0.22 |
| 64 | 76.3 | 0.31 |
| 128 | 76.6 | 0.36 |
| 256 | 76.8 | 0.28 |
| 1,024 | 77.3 | 0.22 |
| 4,096 | 77.1 | 0.39 |

평균 mIoU는 16점에서 1,024점까지 2.3퍼센트포인트 상승했다. 4,096점에서는 1,024점보다 평균이 0.2퍼센트포인트 낮았고 표준편차가 커졌다.

Table 1과 Table 11은 RTX 4090 한 장에서 첫 반복을 제외하고 백본의 지연과 메모리를 측정했다. 아래 표는 두 실험의 대표 설정을 비교한다. nuScenes 비교의 배치 크기는 1이다. 모델명 옆 숫자는 MinkUNet의 희소 합성곱 커널 크기 또는 PT 계열의 어텐션 패치 크기다. 메모리 단위 `G`는 논문의 표기를 따른다.

| 데이터셋 | 백본 | 파라미터 (M) | 학습 지연 (ms) | 학습 메모리 (G) | 추론 지연 (ms) | 추론 메모리 (G) |
|---|---|---:|---:|---:|---:|---:|
| nuScenes | MinkUNet / 3 | 37.9 | 163 | 3.3 | 48 | 1.7 |
| nuScenes | PTv2 / 16 | 12.8 | 213 | 10.3 | 146 | 12.3 |
| nuScenes | PTv2 / 32 | 12.8 | 354 | 21.5 | 213 | 19.4 |
| nuScenes | PTv3 / 256 | 46.2 | 120 | 3.3 | 44 | 1.2 |
| nuScenes | PTv3 / 1,024 | 46.2 | 119 | 3.3 | 44 | 1.2 |
| nuScenes | PTv3 / 4,096 | 46.2 | 125 | 3.3 | 45 | 1.2 |
| ScanNet | MinkUNet | 37.9 | 267 | 4.9 | 90 | 4.7 |
| ScanNet | PTv2 | 12.8 | 312 | 13.4 | 191 | 18.2 |
| ScanNet | PTv3 | 46.2 | 151 | 6.8 | 61 | 5.2 |

nuScenes에서 PTv3의 1,024점 설정은 PTv2의 16점 설정보다 파라미터가 많았고, 추론 지연과 메모리는 각각 약 3분의 1과 10분의 1이었다. PTv3 내부에서 패치 크기를 256점에서 4,096점으로 늘렸을 때 추론 지연은 1 ms 늘었고, 추론 메모리는 표의 정밀도에서 같았다. 논문은 이 효율에 기여한 최적화로 FlashAttention을 든다. ScanNet에서 PTv3는 MinkUNet보다 학습과 추론의 지연이 짧았고 두 단계에서 메모리를 더 사용했다.

## 실내외 의미 분할과 PointGroup 인스턴스 분할

Table 5와 Table 7은 벤치마크별 최고 성능을 보고한다. 아래 표는 두 표의 대표 평가 분할에서 처음부터 학습한 PTv2와 PTv3, 다중 데이터셋 공동 학습 방식인 Point Prompt Training(PPT)을 적용한 PTv3의 mIoU(%)를 비교한다.

| 의미 분할 벤치마크 | 평가 분할 | PTv2 처음부터 학습 | PTv3 처음부터 학습 | PTv3 공동 학습 |
|---|---|---:|---:|---:|
| ScanNet v2 | 테스트 | 74.2 | 77.9 | 79.4 |
| ScanNet200 | 검증 | 30.2 | 35.2 | 36.0 |
| nuScenes | 검증 | 80.2 | 80.4 | 81.2 |
| nuScenes | 테스트 | 82.6 | 82.7 | 83.0 |
| SemanticKITTI | 검증 | 70.3 | 70.8 | 72.3 |
| SemanticKITTI | 테스트 | 72.6 | 74.2 | 75.5 |
| Waymo | 검증 | 70.6 | 71.3 | 72.1 |

처음부터 학습한 PTv3의 개선 폭은 ScanNet v2 테스트에서 3.7퍼센트포인트, nuScenes 검증에서 0.2퍼센트포인트였다. SemanticKITTI에서 공동 학습한 PTv3의 테스트 결과는 Table 7에서 가장 높았다. 검증에서는 AF2S3Net이 74.2%로 공동 학습한 PTv3보다 높았다.

S3DIS 6-fold 교차 검증(Table 6)에서 공동 학습한 PTv3는 처음부터 학습한 PTv3보다 전체 6-fold 및 Area2의 mIoU가 높았다. Area3의 평균 클래스 정확도(mACC)는 소폭 낮아졌다.

| S3DIS 평가 구간 | 지표 (%) | PTv3 처음부터 학습 | PTv3 공동 학습 |
|---|---|---:|---:|
| 6-fold | mIoU | 77.70 | 80.81 |
| Area2 | mIoU | 63.42 | 70.11 |
| Area3 | mACC | 94.45 | 94.27 |

인스턴스 분할(Table 8)에서는 PointGroup 프레임워크를 고정하고 백본을 바꿨다. 두 검증 세트 모두 처음부터 학습한 PTv3에서 MinkUNet보다 mAP가 높았고, PPT로 사전학습한 PTv3를 미세 조정했을 때 더 높아졌다.

| PointGroup 백본 | ScanNet v2 검증 mAP | ScanNet200 검증 mAP |
|---|---:|---:|
| MinkUNet | 36.0 | 15.8 |
| PTv2 | 38.3 | 21.4 |
| PTv3 처음부터 학습 | 40.9 | 23.1 |
| PTv3 PPT 사전학습 후 미세 조정 | 42.1 | 24.0 |

## 재구성 장면과 주석점이 제한된 ScanNet

ScanNet 데이터 효율 평가(Table 9)는 사용할 재구성 장면의 비율을 제한하는 실험과 주석점 수를 제한하는 실험을 구분한다. 장면을 1%만 사용하면 처음부터 학습한 PTv3는 MinkUNet보다 낮았고, 공동 학습한 PTv3가 표에서 가장 높은 값을 기록했다. 장면을 5~20% 쓰거나 주석점을 20~200개로 제한한 설정에서는 처음부터 학습한 PTv3도 MinkUNet과 PTv2를 앞섰다.

| 모델 | 장면 1% | 장면 5% | 장면 10% | 장면 20% | 주석점 20개 | 주석점 50개 | 주석점 100개 | 주석점 200개 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MinkUNet | 26.0 | 47.8 | 56.7 | 62.9 | 41.9 | 53.9 | 62.2 | 65.5 |
| PTv2 | 24.8 | 48.1 | 59.8 | 66.3 | 58.4 | 66.1 | 70.3 | 71.2 |
| PTv3 처음부터 학습 | 25.8 | 48.9 | 61.0 | 67.0 | 60.1 | 67.9 | 71.4 | 72.7 |
| PTv3 공동 학습 | 31.3 | 52.6 | 63.3 | 68.2 | 62.4 | 69.1 | 74.3 | 75.5 |

## Waymo 입력 프레임 수와 클래스별 검출 성능

Waymo 객체 검출(Table 10)은 단일 단계 검출기를 입력 프레임 수별로 비교한다. PTv3는 CenterPoint와 결합했다. 아래 표는 FlatFormer와 PTv3의 클래스 평균 및 자전거 탑승자 검출 결과를 발췌한 것이다.

| 입력 프레임 수 | 평균 L2 mAPH · FlatFormer | 평균 L2 mAPH · PTv3 | 자전거 탑승자 L2 APH · FlatFormer | 자전거 탑승자 L2 APH · PTv3 |
|---:|---:|---:|---:|---:|
| 1 | 67.2 | 70.5 | 67.5 | 70.4 |
| 2 | 71.2 | 72.2 | 72.6 | 70.1 |
| 3 | 72.0 | 73.0 | 73.7 | 71.4 |

PTv3의 평균 L2 mAPH는 FlatFormer보다 단일 프레임에서 3.3점, 두 프레임과 세 프레임에서 각각 1.0점 높았다. 자전거 탑승자의 L2 APH는 단일 프레임에서 PTv3가 앞섰고, 두 프레임과 세 프레임에서는 FlatFormer가 앞섰다.
