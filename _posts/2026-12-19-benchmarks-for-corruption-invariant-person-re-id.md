---
title: "Benchmarks for Corruption Invariant Person Re-identification"
seo_title: "사람 재식별 오염 벤치마크 논문 리뷰: ReID 강건성 평가와 CIL"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/benchmarks-for-corruption-invariant-person-re-id/
categories:
  - AI
  - Paper Review
tags: [paper-review, person-reid, corruption-robustness, data-augmentation, benchmark]
description: "Market-1501·CUHK03·MSMT17·RegDB·SYSU-MM01 테스트 집합에 20종 오염을 입혀 21개 ReID 방법의 오염 강건성을 평가한 벤치마크와, soft random erasing·self patch mixing·consistent ID loss·BNNeck 이전 특징 추론을 묶은 기준선 CIL을 정리한다."
related: [batch-normalization-accelerating-deep-network-tr, deep-residual-learning]
paper:
  authors: "Minghui Chen, Zhiqiang Wang, Feng Zheng"
  venue: "NeurIPS 2021"
  presentation: "Poster"
  institutions: ["Southern University of Science and Technology"]
  arxiv: "https://arxiv.org/abs/2111.00880"
  code: "https://github.com/MinghuiChen43/CIL-ReID"
---

보행자 재식별(person re-identification, ReID) 연구는 그동안 깨끗한 테스트 집합의 성능으로 방법을 비교해 왔다. 이 논문은 그런 평가가 노이즈·블러·날씨·디지털 열화 같은 영상 오염(corruption)을 다루지 않는다는 문제에서 출발한다. 저자들은 Market-1501, CUHK03, MSMT17(단일 모달리티)과 RegDB, SYSU-MM01(가시광-적외선 교차 모달리티)의 테스트 집합에 20종 오염을 5단계 강도로 입혀 벤치마크를 만들고, 21개 ReID 방법을 재현해 오염 강건성을 측정한다. 이 평가에서 얻은 관찰을 바탕으로 consistent ID loss, BNNeck 이전 특징 추론, 국소 증강을 묶은 기준선 CIL을 제안한다.

## 해마다 오른 Market-1501 mAP와 오염 테스트에서 뒤집힌 순위

ReID는 서로 겹치지 않는 여러 카메라에서 찍힌 보행자 이미지를 대응시키고 순위를 매기는 세밀한 인스턴스 검색 문제다. 범주만 맞히면 되는 객체 분류·검출과 달리, 같은 사람을 가려내는 세부 정보를 안정적으로 뽑아야 한다. 그런데 현재 신경망은 노이즈·블러·눈 같은 오염에 쉽게 흔들리므로, 이 과제에서 오염에 불변인 표현을 배우는 일은 따로 다룰 만한 문제라는 것이 논문의 문제 설정이다(p.1).

오염 강건성 연구는 영상 분류용 CIFAR-10-C, CIFAR-100-C, ImageNet-C 벤치마크가 공개된 뒤 주목을 받았고, 이후 객체 검출·의미 분할·자세 추정에서도 비슷한 벤치마크가 나왔다. 강건성을 높이는 수단으로는 여러 증강 이미지를 섞는 AugMix 같은 데이터 증강이 제안되었다(p.3). ReID는 이들과 달리 query(질의 이미지)와 gallery(검색 대상 이미지 집합)로 이루어진 이미지 쌍 매칭 문제라서, 벤치마크를 만들 때 어느 쪽을 오염시킬지부터 정해야 한다. 논문은 오염 이미지를 깨끗한 이미지에 대한 이질 데이터(heterogeneous data)로 보고, 적외선·저해상도 이미지나 텍스트 설명을 다루는 open-world ReID 설정의 하나로 이 벤치마크를 위치시킨다.

그림 1이 이 문제를 보여준다. 깨끗한 Market-1501 테스트 집합에서는 최근 방법일수록 mAP가 오르는 추세가 보인다. 그러나 query와 gallery를 모두 오염시키면 전체 mAP가 크게 낮아지고, 연도 순서와 성능 순서도 어긋난다. 부록 Table 10의 Market-1501 행에서 LUPerson은 clean mAP 90.32, 오염 mAP 10.37이다. 논문이 2017년 방법으로 소개한 PCB는 clean mAP 82.19, 오염 mAP 12.72다.

![최근 ReID 방법들의 Market-1501 clean·오염 테스트 mAP 비교](/assets/img/posts/benchmarks-for-corruption-invariant-person-re-id/figure1.png){: w="700" }
_그림 1. 최근 ReID 방법의 Market-1501 mAP. (a)는 깨끗한 테스트 집합, (b)는 query와 gallery를 모두 오염시킨 테스트 집합이다. (b)에서는 전체 mAP가 크게 낮고, LUPerson 같은 최근 방법이 2017년의 PCB보다 낮다._

## query·gallery 이미지마다 20종 오염 중 하나를 뽑는 평가 프로토콜

벤치마크는 기존 ReID 데이터셋 다섯 개의 테스트 집합을 오염시켜 만든다. 오염 종류는 모델 학습에서 마주치지 않는 것으로 정한다. 실제 환경의 오염은 종류가 많고 예측하기 어렵다. 그래서 추가 학습이나 적응 없이도 오염에 일반화되는 모델을 배우는 편이 실용적이라는 것이 논문의 전제다(p.2). Table 1의 통계 중 평가 규모와 관련된 열만 옮기면 다음과 같다.

| 데이터셋 | Time | Train ID | Test ID | Train 이미지 | Query | Gallery | 카메라 |
|---|---|---|---|---|---|---|---|
| CUHK03-detected | 2014 | 767 | 700 | 7,365 | 1,400 | 5,332 | 2 |
| Market-1501 | 2015 | 751 | 750 | 12,936 | 3,368 | 19,732 | 6 |
| MSMT17 | 2018 | 1,041 | 3,060 | 32,621 | 11,659 | 82,161 | 15 |
| RegDB | 2017 | 206 | 206 | 4,120 | 2,060 | 2,060 | - |
| SYSU-MM01 | 2017 | 395 | 96 | 34,167 | 3,803 | 301 | 6 |

위 세 행은 단일 모달리티, 아래 두 행은 교차 모달리티 데이터셋이다. 오염은 ImageNet-C의 15종과 Extra ImageNet-C의 4종에, 기존 벤치마크에 없던 비(rain)를 더한 20종이다.

| 범주 | 오염 종류 |
|---|---|
| Noise | Gaussian, shot, impulse, speckle |
| Blur | defocus, frosted glass, motion, zoom, Gaussian |
| Weather | snow, frost, fog, brightness, spatter, rain |
| Digital | contrast, elastic, pixel, JPEG compression, saturate |

오염마다 강도가 5단계여서 서로 다른 오염 조건은 100가지다. 평가 설정은 오염 위치에 따라 세 가지다. query와 gallery를 모두 오염시키는 설정, query만 오염시키는 설정, gallery만 오염시키는 설정이다. 이후 표에서 Corrupted Eval. 열이 첫 번째 설정이고, Corrupted Query·Corrupted Gallery 열이 나머지 두 설정이다.

교차 모달리티 데이터셋에서는 RGB(가시광) 이미지만 오염시킨다. 이 조건은 두 곳에 조금 다르게 적혀 있다. p.4는 gallery의 RGB 이미지만 오염시킨다고 쓰고, Table 5 캡션은 RGB 이미지만 오염시킨다고만 쓴다. RegDB는 visible-to-thermal과 thermal-to-visible 두 방향으로 평가하므로, 방향마다 오염되는 집합이 query인지 gallery인지는 두 서술만으로 정해지지 않는다. 교차 모달리티 수치를 재현할 때는 오염 대상 집합을 공개 코드에서 확인해야 한다.

테스트 집합의 크기는 지표에 큰 영향을 준다. 그래서 모든 오염 종류와 강도를 테스트 집합에 덧붙여 집합을 키우지 않고, 이미지마다 오염 조건 하나를 뽑아 clean 테스트 집합과 같은 크기를 유지한다. 절차는 다음과 같다.

```text
설정 ∈ {query와 gallery 모두, query만, gallery만}
반복 횟수 R = 10 (MSMT17은 3)

for r = 1..R:
    설정이 지정한 집합의 각 테스트 이미지 x에 대해:
        오염 종류 c를 20종 중에서 무작위로 고른다
        강도 s를 1~5 중에서 무작위로 고른다
        x ← corrupt(x, c, s)        # 이미지 수는 clean 테스트 집합과 같다
    오염된 query·gallery로 mINP, mAP, Rank-k를 계산한다
R회 결과를 평균해 보고한다
```

Corrupted Eval. 값은 100가지 오염 조건이 이미지별로 섞인 집합에서 나온 값이다. 따라서 이 값만으로는 어떤 오염이 성능을 떨어뜨렸는지 알 수 없고, 강도별·종류별 결과는 부록 Table 8, 9가 따로 제공한다. 이 벤치마크의 수치와 비교하려면 같은 표본 추출 방식과 반복 횟수를 지켜야 한다.

평가 모델은 표준 학습 절차를 따른다. 기본 백본은 [ResNet50](/posts/deep-residual-learning/)이다. ImageNet 사전학습 가중치로 초기화한 뒤 마지막 완전연결층의 출력 차원을 학습 집합의 identity 수 $N$으로 바꾸고, 초기 epoch에는 warmup을 쓴다. ViT, DeiT 같은 트랜스포머 계열은 TransReID를 기반으로 한다. 별도 언급이 없으면 random cropping, 수평 뒤집기, 확률 0.5의 random erasing을 기본 증강으로 쓴다. 실험은 32GB Tesla V100 한 장에서 수행했고, 세부 설정은 공개 저장소에 정리되어 있다(p.11).

## mINP: 가장 늦게 찾힌 정답의 순위로 매기는 점수

ReID 평가에는 보통 mAP(mean average precision)와 CMC-k(cumulative matching characteristics, Rank-k 정확도)를 쓴다. 논문은 여기에 mINP(mean inverse negative penalty)를 더한다. mINP는 가장 찾기 어려운 정답을 순위표의 얼마나 앞에 올리는지를 잰다.

$$
\mathrm{mINP} = \frac{1}{n} \sum_{i} (1 - \mathrm{NP}_i) = \frac{1}{n} \sum_{i} \left(1 - \frac{R_i^{\mathrm{hard}} - |G_i|}{R_i^{\mathrm{hard}}}\right) = \frac{1}{n} \sum_{i} \frac{|G_i|}{R_i^{\mathrm{hard}}} \tag{1}
$$

$i$는 query를 가리킨다. $|G_i|$는 query $i$에 대한 정답 수이고, $R_i^{\mathrm{hard}}$는 그중 가장 어려운 정답, 즉 순위표에서 가장 뒤에 놓인 정답의 순위다. $\mathrm{NP}_i$는 negative penalty이며, INP는 $1-\mathrm{NP}_i$로 클수록 좋다.

식 (1)의 가운데 항을 정의대로 풀어 읽으면 각 항의 역할이 드러난다. 가장 뒤의 정답이 $R_i^{\mathrm{hard}}$번째에 있으므로 $|G_i|$개의 정답은 모두 상위 $R_i^{\mathrm{hard}}$개 안에 있다. 따라서 $R_i^{\mathrm{hard}}-|G_i|$는 마지막 정답보다 앞에 끼어든 오답의 수다. $\mathrm{NP}_i$는 그 구간에서 오답이 차지하는 비율이고, $|G_i|/R_i^{\mathrm{hard}}$는 마지막 정답 위치에서 순위표를 잘랐을 때의 정밀도(precision)다. 정답들이 상위 $|G_i|$자리를 빈틈없이 채우면 INP는 1이다. 반대로 정답 하나만 멀리 밀려나도 분모가 커져 값이 작아진다.

Rank-1은 맨 앞 결과 하나의 정답 여부를 보는 반면, mINP는 가장 뒤 정답의 위치를 본다. 그래서 오염 위치에 따라 두 지표가 다르게 반응한다. 논문은 이 차이를 이렇게 정리한다(p.7). query가 오염되면 쉬운 샘플조차 맨 앞에 올리기 어려워져 Rank-1이 낮아지고, gallery가 오염되면 어려운 샘플을 찾기 어려워져 mINP가 낮아진다. Table 4의 Market-1501 CIL 행이 그 예다.

| 설정 | mINP | mAP | Rank-1 |
|---|---|---|---|
| Clean | 57.90 | 84.04 | 93.38 |
| Corrupted Query | 29.99 | 52.53 | 62.29 |
| Corrupted Gallery | 3.45 | 48.95 | 85.52 |

식 (1)의 구조로 보면 이 결과를 다음과 같이 해석할 수 있다. gallery에서 한 사람의 이미지 중 하나만 심하게 열화되어도 $R_i^{\mathrm{hard}}$는 커진다. 하지만 덜 열화된 다른 정답이 맨 앞에 남아 있으면 Rank-1은 유지된다. 반면 query가 오염되면 그 query와 모든 gallery 이미지의 비교가 함께 영향을 받으므로, 맨 앞 결과부터 흔들린다. 논문은 mINP가 어려운 샘플을 찾는 능력을 재므로 오염 강건성 지표로 적합하다고 보며(p.6), 계산 효율적인 지표라고 소개한다(p.3).

## 재현한 21개 ReID 방법의 오염 성능과 노이즈 강건 방법의 한계

논문은 다음 21개 방법을 재현해 같은 프로토콜로 평가한다: AGW, BoT, ABD-Net, OS-Net, DG-Net, MHN, BDB, TransReID, LGPR, F-LGPR, TDB, LUPerson, LightMBN, PLR-OSNet, CaceNet, PCB, Pyramid, AlignedReID++, RRID, VPM, MGN. 부록 Table 7은 방법별 백본과 재현에 사용한 공개 코드 저장소를 정리한다. 이 표에서 백본은 TransReID가 ViT, OS-Net·PLR-OS·LightMBN이 OS-Net이고, 나머지는 ResNet-50이다. 그런데 Table 7에는 BoT 행이 두 번 실린 반면 VPM 행은 없어서, VPM의 백본과 코드 출처는 이 표로 확인할 수 없다.

![21개 ReID 방법의 Rank-1·mAP·mINP 버블 차트](/assets/img/posts/benchmarks-for-corruption-invariant-person-re-id/figure3.png){: w="700" }
_그림 2. x축은 Rank-1, y축은 mAP, 버블 크기는 mINP다. (a)는 깨끗한 Market-1501, (b)는 query·gallery를 모두 오염시킨 Market-1501-C다. 두 패널에서 방법들의 상대 위치가 일관되지 않는다._

논문은 두 테스트 집합의 성능 사이에 뚜렷한 트레이드오프도, 양의 상관도 없다고 정리한다(p.6). clean 성능 순위를 오염 성능의 대리 지표로 쓰기 어렵다는 뜻으로 읽을 수 있다. 기존 방법 전반이 오염 테스트에서 낮은 성능을 보여 개선 여지가 크다는 것도 논문의 관찰이다.

오염 테스트에서는 TransReID가 다른 방법을 크게 앞서고, 특히 mINP에서 차이가 두드러진다. 부록 Table 10의 Market-1501 행에서 TransReID의 오염 mINP는 1.98, 오염 mAP는 27.38이다. 같은 표에 실린 나머지 방법의 오염 mAP는 BoT의 6.60부터 LightMBN의 14.84 사이에 있다. 이 표의 Market-1501 행에는 CaceNet이 없는데, 그림 1(b)와 그림 2(b)에서 CaceNet은 TransReID 다음 자리에 있다. 논문은 두 그림에서 부분(part) 수준 특징을 쓰는 방법들이 clean과 오염 양쪽에서 성적이 좋다고 관찰한다. 기본 PCB는 clean에서 뛰어난 일부 방법보다 오염 테스트에서 오히려 앞선다. 저자들은 이를 국소 특징 학습이 오염 이미지에서도 중요하다는 근거로 해석한다.

기존 ReID에도 잡음에 강한 모델을 목표로 한 방법들이 있다. VPM은 심한 가림, Pyramid는 검출 오류로 부정확해진 bounding box, BDB는 조명 변화, DG-Net은 스타일 변화, F-LGPR은 적대적 섭동을 다룬다. 그러나 Table 10 Market-1501에서 이들의 오염 mAP는 VPM 10.15, Pyramid 12.75, BDB 10.95, DG-Net 9.96, F-LGPR 9.08로 특별히 높지 않다. 논문은 이를 근거로 오염 불변 ReID가 기존 noise-robust ReID와 상보적인 별도 문제라고 본다.

비교할 때 주의할 점이 하나 있다. 같은 방법이라도 표마다 수치가 다르다. Market-1501 clean mAP는 AGW가 Table 4에서 86.51, Table 10에서 88.10이고, BoT가 Table 4에서 85.06, Table 10에서 83.90이다. 세부 학습 설정은 공개 저장소에 있으므로, 방법 간 비교는 같은 표 안에서 하는 편이 안전하다.

## 오염 강건성과 Market-1501→MSMT17 전이 성능의 상관 ρ = 0.97

기존 오염 강건성 연구에서는 강건한 모델이 다른 데이터셋으로 얼마나 일반화되는지가 분명하지 않았다. 영상 분류에서 Taori et al.은 합성 분포 이동에 대한 강건성 지표가 자연 분포 이동에 대한 강건성을 기껏해야 약하게 예측한다고 보고했다(p.6). 이 논문은 ReID에서 반대 방향의 관찰을 내놓는다.

데이터셋 간 일반화는 Market-1501에서 학습한 모델을 다른 데이터셋(CUHK-03, MSMT17 등)에서 그대로 시험한 성능으로 정의한다. 그림 3에서 막대는 clean Market-1501 mAP이고 왼쪽 y축을 쓴다. 두 선은 오른쪽 y축을 쓰며, 빨간 선은 query·gallery를 모두 오염시킨 Market-1501-C의 mAP, 초록 선은 MSMT17로 그대로 옮겼을 때의 mAP다. 논문 본문과 캡션은 Market-1501-C 선을 파란 선이라고 적지만, 그림의 범례와 선 색은 빨간색이다.

왼쪽 패널의 여러 방법에서 데이터셋 간 일반화는 오염 강건성과 함께 오르며, 상관계수는 ρ = 0.97이다. 같은 일반화 성능과 clean 성능의 상관계수는 ρ = 0.22다. 오른쪽 패널은 같은 모델에서 증강만 바꾼 결과다. 논문은 이 패널까지 포함해 데이터셋 간 일반화가 오염 강건성과 함께 오른다고 정리한다.

![오염 강건성과 데이터셋 간 일반화 성능의 동반 추세](/assets/img/posts/benchmarks-for-corruption-invariant-person-re-id/figure4.png){: w="800" }
_그림 3. 막대는 clean Market-1501 mAP(왼쪽 축), 빨간 선은 Market-1501-C mAP, 초록 선은 MSMT17로 직접 옮겼을 때의 mAP다(두 선은 오른쪽 축). 왼쪽은 방법별 결과다. 오른쪽은 같은 모델에서 지우기 확률(x축)을 바꾼 결과로, 왼쪽 절반이 random erasing, 오른쪽 절반이 soft random erasing이다._

논문은 이 결과를 오염 강건성과 데이터셋 간 일반화의 관계를 처음 드러낸 발견으로 제시한다. 수치로 제시된 근거는 Market-1501에서 학습한 모델들 사이의 상관계수다. 오른쪽 패널은 증강이라는 같은 변경에 두 지표가 함께 반응한다는 관찰이다. 따라서 이 결과는 오염 강건성 자체가 전이 성능을 올린다는 인과를 보인 것은 아니다.

## ViT·DeiT와 IBN 백본의 오염 성능을 MACs와 함께 본 Table 2

논문은 TransReID의 강건성을 더 분석하기 위해 CNN 계열과 트랜스포머 계열 백본을 비교한다. Table 2의 모든 모델은 256×128 입력으로 학습했고, MACs와 파라미터 수가 함께 보고된다. 아래는 그 일부 행이며, 오염 열은 query·gallery를 모두 오염시킨 설정이다.

| Network | MACs (G) | Params (M) | Clean mAP | 오염 mINP | 오염 mAP | 오염 R-1 |
|---|---|---|---|---|---|---|
| ResNet-50 | 4.06 | 23.51 | 85.06 | 0.21 | 8.50 | 27.30 |
| ResNet-50-ibn | 4.06 | 23.51 | 86.55 | 0.33 | 13.90 | 37.75 |
| SE-ResNet-101-ibn | 6.50 | 47.25 | 89.08 | 0.69 | 16.99 | 43.14 |
| ResNeXt-101-ibn | 6.51 | 42.13 | 89.05 | 1.34 | 21.65 | 48.25 |
| DeiT-S | 2.78 | 22.31 | 83.90 | 1.07 | 19.30 | 44.38 |
| ViT-S | 6.16 | 47.81 | 82.42 | 1.02 | 18.06 | 42.47 |
| ViT-S + SIE | 6.16 | 47.81 | 83.70 | 0.82 | 16.88 | 40.26 |
| ViT-S + JPM | 6.94 | 53.72 | 83.40 | 1.10 | 19.33 | 43.62 |
| Trans-ViT-S | 11.33 | 53.72 | 84.46 | 1.02 | 18.23 | 42.57 |
| ViT-B | 11.03 | 85.61 | 87.11 | 1.82 | 25.84 | 51.31 |
| Trans-ViT-B | 19.55 | 92.70 | 88.97 | 1.93 | 27.10 | 52.77 |

표에서 계산량과 파라미터 수가 가장 작은 DeiT-S(2.78 GMACs, 22.31M)는 clean mAP가 83.90으로 ResNet-50의 85.06보다 낮다. 그러나 오염 mAP는 19.30으로 ResNet-50의 8.50보다 높다. 논문은 오염 설정에서 ViT-S와 DeiT-S가 ResNeXt-101-ibn을 제외한 모든 CNN 계열보다 낫다고 정리한다. 원문 Table 2 전체에서 이 서술은 mAP와 mINP에서는 성립하지만, Rank-1에서는 ViT-S(42.47)가 SE-ResNet-101-ibn(43.14)보다 낮다.

ResNet-50에 IBN 모듈을 넣은 ResNet-50-ibn은 MACs와 파라미터 수가 ResNet-50과 같은 4.06G, 23.51M이다. 그런데도 오염 mAP는 8.50에서 13.90으로 오른다. 논문은 이 결과가 instance normalization(IN)이 색·스타일 같은 외형 변화에 불변인 특징을 배운다는 IBN-Net의 관찰과 일치한다고 해석한다. Table 2 캡션은 ViT 계열이 대체로 CNN 계열보다 오염에 강하다고 쓰면서도, 주의(attention) 메커니즘을 갖춘 CNN 대비 ViT의 이점은 뚜렷하지 않다고 덧붙인다. 4.3절은 주의 모듈과 IN을 적절히 쓰면 오염 강건성이 크게 높아진다고 결론짓는다.

Table 2 캡션에 따르면 Trans- 접두어는 TransReID 방식을 뜻하고, TransReID는 원래 ViT에 SIE와 JPM 모듈을 더한 구조다. ViT-S 계열의 오염 mAP는 ViT-S 18.06, SIE만 더한 ViT-S + SIE 16.88, JPM만 더한 ViT-S + JPM 19.33, Trans-ViT-S 18.23이고, MACs는 각각 6.16G, 6.16G, 6.94G, 11.33G다. 모듈에 따라 오염 mAP가 오르기도 내리기도 하며, Trans-ViT-S는 ViT-S와 비슷한 오염 mAP에 MACs가 더 크다. B 규모에서는 ViT-B가 25.84(11.03G), Trans-ViT-B가 27.10(19.55G)이다. 반면 ViT-S에서 ViT-B로 백본을 키우면 오염 mAP가 18.06에서 25.84로 오른다. Table 2의 범위에서는 TransReID의 오염 강건성이 추가 모듈보다 ViT 백본과 그 규모에 더 크게 좌우된다고 읽을 수 있다. 논문도 TransReID가 다른 모델보다 성능이 좋지만 메모리와 계산 시간을 더 요구한다고 지적하고, 계산 비용을 고려해도 ViT 구조가 오염 강건성에서 앞선다고 정리한다.

## Random Erasing 확률과 패치 붙이기가 지우는 국소 정보

Random erasing은 이미지에서 직사각형 영역을 무작위로 골라 그 픽셀을 무작위 값으로 지우는 증강이다. 깨끗한 ReID 데이터셋에서는 꾸준히 성능을 올린다. 그러나 그림 3 오른쪽 패널에서는 지우기 확률을 높일수록 오염 테스트 성능이 떨어진다. 논문은 RandomPatch도 오염 강건성을 떨어뜨린다고 보고한다. RandomPatch는 무작위로 잘라 낸 이미지 패치로 패치 풀을 만든 뒤, 그 풀의 패치 하나를 입력 이미지의 무작위 위치에 붙인다.

저자들은 두 증강이 이미지를 심하게 가리고 추가 섭동 정보를 들여온다고 본다. 그 결과 오염 이미지 검색에 필요한 두드러진 국소 정보를 찾는 능력이 손상된다는 것이 저자들의 가설이다. 이 가설에 따라 두 가지 대안을 만든다.

- Soft random erasing(S-REA): 지운 영역을 무작위 픽셀로 완전히 바꾸지 않고, 원래 픽셀의 일정 비율을 남긴다.
- Self patch mixing(SelfPatch, S-PATCH): 원본 이미지에서 블록 하나를 무작위로 잘라 같은 이미지의 다른 무작위 위치에 다시 섞는다. RandomPatch와 달리, 붙이는 내용이 입력 이미지 자신에서 나온다.

남기는 픽셀 비율이나 블록 크기 같은 구현 값은 공개 저장소의 설정을 확인해야 한다.

![네 가지 국소 증강 예시와 증강별 활성화 맵](/assets/img/posts/benchmarks-for-corruption-invariant-person-re-id/figure2.jpg){: w="800" }
_그림 4. (a) 네 가지 국소 증강의 예시. (b) 위는 clean 입력, 아래는 오염 입력이다. 각 줄은 왼쪽부터 입력 이미지, 그리고 standard, AugMix, random erasing, soft random erasing, random patch mixing, self patch mixing으로 학습한 모델의 활성화 맵이다._

논문은 (a)에서 random erasing과 random patch mixing이 제안한 두 증강보다 심한 가림을 만든다고 설명한다. 또 (b)에서는 제안한 증강으로 학습한 모델이 더 변별적인 부위를 잡는다고 설명한다. 이는 정성적 근거다. 정량 비교는 Table 3이다. Table 3의 위쪽은 전역 증강(무작위 아핀 변환 R-Affine, AutoAugment, AugMix)을 비교하고, 아래쪽은 AugMix에 국소 증강을 하나씩 더해 비교한다.

| Augmentation | Clean mINP | Clean mAP | Clean R-1 | 오염 mINP | 오염 mAP | 오염 R-1 |
|---|---|---|---|---|---|---|
| Standard | 45.70 | 77.76 | 91.69 | 0.43 | 14.31 | 37.31 |
| R-Affine | 59.34 | 85.69 | 93.88 | 0.27 | 8.01 | 27.46 |
| AutoAug | 46.39 | 80.18 | 92.34 | 0.37 | 10.55 | 30.40 |
| AugMix | 45.92 | 77.16 | 91.03 | 1.05 | 22.47 | 48.06 |
| + REA | 57.10 | 83.40 | 93.08 | 1.49 | 24.32 | 49.80 |
| + S-REA | 57.34 | 83.48 | 92.99 | 2.19 | 26.66 | 52.60 |
| + R-PATCH | 47.37 | 77.78 | 90.97 | 1.00 | 22.05 | 47.49 |
| + S-PATCH | 54.30 | 81.86 | 92.55 | 1.17 | 22.72 | 47.99 |

전역 증강 중에서 Standard의 오염 mAP 14.31을 끌어올린 것은 AugMix뿐이다(22.47). R-Affine은 위쪽 네 행 가운데 clean mAP가 85.69로 가장 높지만, 오염 mAP는 8.01로 Standard보다 낮다. AutoAug도 clean mAP 80.18, 오염 mAP 10.55다. clean 성능을 올리는 증강이 오염 강건성은 낮출 수 있다는 예다. 논문은 AugMix가 다른 증강보다 효과적이라는 결과가 기존 연구와 일치한다고 정리한다.

AugMix에 국소 증강을 더한 경우를 보면, S-REA의 오염 mAP는 26.66으로 REA의 24.32보다 높고 clean mAP는 83.48과 83.40으로 비슷하다. S-PATCH는 clean mAP(81.86 대 77.78)와 오염 mAP(22.72 대 22.05) 모두에서 R-PATCH보다 높다. R-PATCH의 오염 mAP는 AugMix 단독의 22.47보다도 낮다.

REA를 AugMix에 더하면 오염 mAP가 22.47에서 24.32로 오른다는 점도 함께 읽어야 한다. 논문이 지적하는 것은 지우기 확률을 높일수록 오염 성능이 떨어진다는 점이다(그림 3 오른쪽). random erasing을 쓰기만 하면 오염 성능이 나빠진다는 결과는 아니다. 논문은 S-REA가 random erasing보다 오염 강건성 향상에 더 효과적이고 지우기 확률 조정에 덜 민감하다고 보고하며, 확률별 비교는 그림 3 오른쪽 패널에 있다.

## 원본과 증강본 두 개의 예측을 평균 분포로 묶는 consistent ID loss

기존 ID 손실은 identity 분류의 교차 엔트로피다.

$$
\mathcal{L}_{id} = -\frac{1}{n} \sum_{i=1}^{n} \log\big(p(y_i \mid x_i)\big) \tag{2}
$$

$x_i$는 입력 이미지, $y_i$는 그 identity 레이블, $p(y_i \mid x_i)$는 softmax로 얻은 예측 확률, $n$은 배치 안의 학습 샘플 수다. 분류기의 출력 차원은 학습 집합의 identity 수 $N$이다. 이 손실은 이미지 하나당 증강 샘플 하나의 손실만 계산한다. 따라서 같은 이미지의 서로 다른 증강본에 대해 모델 응답이 일관되도록 강제하는 항이 없다.

논문은 AugMix에서 쓰인 Jensen-Shannon 발산을 가져와 이 공백을 메운다. 원본 $x_{orig}$와 증강본 $x_{aug1}$, $x_{aug2}$의 사후분포를 각각 $p_{orig} = \hat{p}(y \mid x_{orig})$, $p_{aug1} = \hat{p}(y \mid x_{aug1})$, $p_{aug2} = \hat{p}(y \mid x_{aug2})$로 둔다. 세 분포의 평균 $M = (p_{orig} + p_{aug1} + p_{aug2})/3$을 만든 뒤, 각 분포와 $M$ 사이의 KL 발산을 평균한다.

$$
\mathcal{L}_{cid}(p_{orig}; p_{aug1}; p_{aug2}) = \frac{1}{3}\Big(\mathrm{KL}[p_{orig}\,\|\,M] + \mathrm{KL}[p_{aug1}\,\|\,M] + \mathrm{KL}[p_{aug2}\,\|\,M]\Big) \tag{3}
$$

각 KL 항은 한 입력의 예측이 세 예측의 평균에서 얼마나 벗어났는지를 잰다. KL 발산은 0 이상이고 두 분포가 같을 때만 0이다. 따라서 식 (3)은 세 분포가 모두 $M$과 같을 때, 즉 세 예측이 일치할 때만 0이 된다.

식 (3)을 엔트로피 $H(p) = -\sum_y p(y)\log p(y)$로 전개하면 이 항이 무엇에 벌점을 주는지 분명해진다. $k \in \{orig, aug1, aug2\}$에 대해 $\mathrm{KL}[p_k\|M] = -H(p_k) - \sum_y p_k(y)\log M(y)$다. 또 $M$의 정의에 따라 $\frac{1}{3}\sum_k \sum_y p_k(y)\log M(y) = \sum_y M(y)\log M(y) = -H(M)$이다. 두 식을 합치면 다음을 얻는다.

$$
\mathcal{L}_{cid} = H(M) - \frac{1}{3}\sum_{k} H(p_k)
$$

세 예측이 각각 확신에 차 있어도 서로 다른 identity를 가리키면, 평균 분포 $M$이 퍼져 $H(M)$이 커지고 손실도 커진다. 세 예측이 같으면 $H(M)$이 각 $H(p_k)$와 같아져 손실이 0이 된다. 즉 이 항은 예측의 불확실성 자체가 아니라 증강본 사이의 불일치에 벌점을 준다. 식 (3)에는 레이블 $y_i$가 등장하지 않으므로, 이 항만으로는 예측을 올바른 identity로 이끌 수 없고 레이블 정보는 식 (2) 같은 분류 손실이 제공해야 한다. 계산 순서는 다음과 같다.

```text
# x: 학습 이미지 한 장
# f: 백본 + 분류기, 출력 길이 N (학습 집합 identity 수)
x_orig, x_aug1, x_aug2 ← x의 원본과 증강본 두 개
p_orig ← softmax(f(x_orig))
p_aug1 ← softmax(f(x_aug1))
p_aug2 ← softmax(f(x_aug2))
M ← (p_orig + p_aug1 + p_aug2) / 3
KL(p ‖ q) = Σ_y p(y) · (log p(y) − log q(y))
L_cid ← ( KL(p_orig ‖ M) + KL(p_aug1 ‖ M) + KL(p_aug2 ‖ M) ) / 3
```

정의에서 바로 따라 나오는 구현 조건이 몇 가지 있다. 첫째, 식 (3)은 이미지 한 장마다 세 입력의 사후분포를 요구하므로, 학습할 때 이미지당 분류기 forward가 세 번 필요하다. 둘째, $M(y) \ge p_k(y)/3$이므로 $p_k(y) > 0$인 곳에서는 $\log M(y)$가 정의되고, 각 KL 항은 유한하다. 셋째, 식 (2)와 (3)을 학습 손실에서 어떻게 결합하고 어떤 가중치를 주는지, 증강본을 어떤 증강으로 만드는지는 공개 저장소의 설정을 확인해야 한다. 논문은 AugMix 같은 전역 증강과 함께 쓸 때 이 손실의 이득이 분명하다고 설명한다.

## BNNeck 앞 특징으로 검색하기와 CIL 구성요소 누적 ablation

BNNeck은 triplet 손실에 쓰는 특징 뒤, 그리고 분류기 완전연결층 앞에 놓는 [배치 정규화](/posts/batch-normalization-accelerating-deep-network-tr/)(batch normalization, BN) 층이다. 특징이 초구(hypersphere) 표면 근처에 가우시안처럼 분포하게 만들어 ID 손실이 쉽게 수렴하도록 하는 장치로 소개된다. 논문은 BNNeck 뒤의 특징으로 검색하면 오염 강건성이 떨어진다는 것을 발견했다. 그 이유로는 하나의 가능한 설명을 든다. BN 층이 학습 집합의 통계를 기억하는데, 오염된 테스트 집합의 통계는 깨끗한 학습 집합과 크게 다르다는 것이다. 그래서 CIL은 추론할 때 BNNeck 이전의 특징을 검색에 쓴다.

CIL의 이름은 세 구성요소에서 왔다. Consistent identity loss, Inference before BNNeck, Local-based augmentation이다. 각 요소의 기여는 Table 6에서 확인한다. 출발점인 Standard ResNet-50은 AGW 기준선에서 non-local 블록을 빼고 SBS 기준선의 손실 함수를 더한 모델이다. 표의 마지막 행이 Table 4의 Market-1501 CIL 행과 같으므로, 각 행은 앞 행에 구성요소를 하나씩 더한 누적 결과이고 데이터셋은 Market-1501로 읽힌다.

| Component | Clean mINP | Clean mAP | Clean R-1 | 오염 mINP | 오염 mAP | 오염 R-1 |
|---|---|---|---|---|---|---|
| Standard ResNet-50 | 60.57 | 85.52 | 94.48 | 0.55 | 15.26 | 39.87 |
| + infer. before BNNeck | 47.39 | 79.58 | 91.66 | 0.89 | 18.16 | 42.41 |
| + soft random erasing | 59.57 | 84.74 | 93.26 | 1.37 | 25.98 | 53.89 |
| + self patch mixing | 55.96 | 82.93 | 93.05 | 1.78 | 27.59 | 57.37 |
| + consistent ID loss | 57.90 | 84.04 | 93.38 | 1.76 | 28.03 | 55.57 |

BNNeck 이전 특징으로 바꾸면 오염 mAP는 15.26에서 18.16으로 오른다. 하지만 clean mAP는 85.52에서 79.58로, clean mINP는 60.57에서 47.39로 떨어지고, gallery만 오염시킨 설정의 Rank-1도 83.50에서 82.23으로 내려간다. 이 단계는 clean 성능을 대가로 오염 성능을 얻는 셈이다.

이어서 soft random erasing을 더하면 오염 mAP가 25.98로 오르고 clean mAP도 84.74로 회복된다. self patch mixing은 오염 mAP를 27.59로 올리지만 clean mAP를 82.93으로 낮춘다. 마지막으로 consistent ID loss를 더하면 clean mAP가 84.04로 오르고 오염 mAP는 28.03이다. consistent ID loss가 오염 강건성을 유지하면서 clean 성능을 끌어올린다는 논문의 정리는 mAP 기준으로 이 변화와 맞는다. Rank-1은 이 단계에서 오히려 내려가, 오염 Rank-1은 57.37에서 55.57로, query만 오염시킨 설정의 Rank-1은 64.08에서 62.29로 바뀐다. Standard ResNet-50에서 CIL까지 전체로 보면 clean mAP는 85.52에서 84.04로, 오염 mAP는 15.26에서 28.03으로 바뀐다.

## 단일 모달리티 3종과 가시광-적외선 2종에서 본 CIL

단일 모달리티 데이터셋에서는 CIL을 BoT, AGW, 그리고 BoT 위에 만든 더 강한 기준선인 SBS와 비교한다. 아래는 Table 4의 일부 열이며, 오염 열은 query·gallery를 모두 오염시킨 설정이다.

| 데이터셋 | 방법 | Clean mINP | Clean mAP | Clean R-1 | 오염 mINP | 오염 mAP | 오염 R-1 |
|---|---|---|---|---|---|---|---|
| Market-1501 | BoT | 59.30 | 85.06 | 93.38 | 0.20 | 8.42 | 27.05 |
| | AGW | 64.03 | 86.51 | 94.00 | 0.35 | 12.13 | 31.90 |
| | SBS | 60.03 | 88.33 | 95.90 | 0.29 | 11.54 | 34.13 |
| | CIL | 57.90 | 84.04 | 93.38 | 1.76 | 28.03 | 55.57 |
| MSMT17 | BoT | 9.91 | 48.34 | 73.53 | 0.07 | 5.28 | 20.20 |
| | AGW | 12.38 | 51.84 | 75.21 | 0.08 | 6.53 | 22.77 |
| | SBS | 10.26 | 56.62 | 82.02 | 0.05 | 7.89 | 28.77 |
| | CIL | 12.45 | 52.40 | 76.10 | 0.32 | 15.33 | 39.79 |
| CUHK03 | AGW | 49.97 | 62.25 | 64.64 | 0.46 | 3.45 | 5.90 |
| | CIL | 53.87 | 65.16 | 67.29 | 4.25 | 16.33 | 22.96 |

Market-1501과 MSMT17에서 CIL의 clean mAP는 SBS보다 낮다(Market-1501에서 SBS 88.33 대 CIL 84.04, MSMT17에서 SBS 56.62 대 CIL 52.40). 반면 오염 mAP는 SBS의 11.54와 7.89에 비해 CIL이 28.03과 15.33이다. CUHK03에서는 AGW만 비교 대상인데, CIL이 clean mAP(AGW 62.25, CIL 65.16)와 오염 mAP(AGW 3.45, CIL 16.33) 모두에서 높다. 논문은 CIL이 clean 테스트에서 경쟁력 있는 성능을, 세 오염 설정에서 뛰어난 결과를 낸다고 정리한다. 이 정리에는 예외가 있다. MSMT17에서 gallery만 오염시킨 설정의 Rank-1(SBS 70.65, CIL 68.31)과 Rank-5(SBS 83.95, CIL 82.87)는 SBS가 높다.

교차 모달리티 과제에서는 CIL을 two-stream 구조로 구성해 AGW와 비교한다. SYSU-MM01의 Mode A는 실내·실외 카메라를 모두 쓰는 all-search, Mode B는 indoor-search다. RegDB의 Mode A는 visible-to-thermal, Mode B는 thermal-to-visible이다. 아래는 Table 5의 일부 열이다.

| 데이터셋 | 모드 | 방법 | Clean mAP | Clean R-1 | 오염 mINP | 오염 mAP | 오염 R-1 |
|---|---|---|---|---|---|---|---|
| SYSU-MM01 | A | AGW | 47.65 | 47.50 | 14.73 | 29.99 | 34.42 |
| | A | CIL | 47.64 | 45.41 | 22.48 | 35.92 | 36.95 |
| | B | AGW | 62.97 | 54.17 | 35.39 | 40.98 | 33.80 |
| | B | CIL | 60.45 | 50.98 | 43.11 | 48.65 | 40.73 |
| RegDB | A | AGW | 68.82 | 75.78 | 32.88 | 43.09 | 45.44 |
| | A | CIL | 69.75 | 74.96 | 38.66 | 49.76 | 52.25 |
| | B | AGW | 68.15 | 75.29 | 6.00 | 41.37 | 67.54 |
| | B | CIL | 69.21 | 74.95 | 11.94 | 47.90 | 67.17 |

네 설정 모두에서 오염 mAP는 CIL이 높다. clean mAP는 SYSU-MM01 두 모드에서 AGW가 높고(Mode A 47.65 대 47.64, Mode B 62.97 대 60.45), RegDB 두 모드에서는 CIL이 조금 높다. clean Rank-1은 네 설정 모두 AGW가 높고, 오염 Rank-1은 RegDB Mode B에서만 AGW(67.54)가 CIL(67.17)보다 약간 높다. 논문은 CIL이 clean 성능을 거의 해치지 않으면서 오염 강건성을 크게 높인다고 정리한다.

부록 Table 11은 같은 두 데이터셋에서 DGTL과 HCTL을 추가로 평가하며, 여기의 AGW 행은 Table 5와 같은 값이다. RegDB Mode A에서 HCTL의 오염 mAP는 55.83으로 Table 5의 CIL 49.76보다 높고, clean mAP도 82.46으로 높다. SYSU-MM01 Mode A의 오염 mAP는 DGTL 35.59, HCTL 33.15, CIL 35.92다. 따라서 Table 5가 보여주는 개선은 AGW 대비이며, 교차 모달리티에서 CIL이 평가된 모든 방법보다 오염에 강한 것은 아니다.

## 채도·대비·안개 오염과 강도 5에서 크게 떨어지는 CIL 성능

부록 Table 8은 오염 강도별 결과다. level-0 값(mINP 57.90, mAP 84.04, Rank-1 93.38)이 Table 4의 Market-1501 CIL clean 행과 같다. mAP는 level-1에서 57.05, level-3에서 30.33, level-5에서 9.60으로 내려간다. mINP는 level-1에서 이미 15.74이고 level-5에서는 0.35다. Rank-1은 level-5에서도 30.10이다. 가장 약한 강도에서도 mINP가 57.90에서 15.74로 떨어진다는 점은, mINP가 마지막 정답의 위치에 민감하다는 식 (1)의 성질과 맞물린다.

그림 5와 부록 Table 9는 오염 종류별 결과다. mAP가 가장 낮은 세 종류는 saturate(18.43), contrast(19.29), fog(24.78)이고, 가장 높은 쪽은 zoom blur(71.79)와 pixel(66.00)이다. 논문은 모델이 색 간섭이 큰 saturate, contrast, fog에 더 취약하다고 정리한다. saturate는 Rank-1이 55.58로 contrast(45.10)나 fog(48.97)보다 높지만, mINP는 0.48로 가장 낮다. 맨 앞 결과는 유지되더라도 정답 일부가 순위표 뒤로 밀리는 유형으로 보인다. Noise 범주에서는 Gaussian(31.40)과 shot(31.15)의 mAP가 낮다.

![CIL의 오염 종류별 mAP](/assets/img/posts/benchmarks-for-corruption-invariant-person-re-id/figure5.png){: w="800" }
_그림 5. query와 gallery를 모두 오염시킨 설정에서 측정한 CIL의 오염 종류별 mAP. noise, blur, weather, digital 네 범주의 20종을 비교한다._

## CIL의 clean 성능 손실과 합성 오염 벤치마크의 적용 범위

저자들이 밝힌 한계는 두 가지다. CIL의 clean 성능이 다른 기준선보다 약간 낮다는 점, 그리고 ReID에서 오염 강건성과 clean 성능 사이의 명확한 관계를 세우지 못했다는 점이다. 긍정적 영향으로는 합성 오염 강건성이 자연 분포 이동에서의 성능에 기여한다는 점을 든다. 이를 근거로 합성 오염 데이터셋이 유용한 대리 평가 수단이 될 수 있고, 대량의 보행자 데이터를 수집할 때의 윤리적 부담을 줄일 수 있다고 본다.

사회적 영향 절은 ReID가 감시 시스템에 쓰일 때의 사생활 침해를 다룬다. 논문은 ReID 시스템이 대개(전부는 아니지만) 허가받지 않은 감시 데이터, 즉 피촬영자 모두가 촬영 사실을 알지는 못한 데이터에 의존하므로 엄격한 규제가 필요하다고 쓴다. 데이터 수집 제한 위반으로 공개가 중단된 DukeMTMC는 벤치마크에서 제외했다고 밝힌다. 또 데이터셋의 인구 구성이 전체 인구를 반영하지 못해 정확도와 공정성이 위협받을 수 있다는 점도 지적한다.

실험에서 직접 따라 나오는 범위도 구분해 둘 필요가 있다. 논문은 결과에 세 가지 설명을 붙인다. 트랜스포머가 구조화된 패턴을 풍부하게 뽑는다는 설명, random erasing이 두드러진 국소 정보 탐색을 방해한다는 설명, BN이 학습 집합 통계를 기억한다는 설명이다. 세 설명 모두 성능 변화와 양립하는 해석이다. 이 중 random erasing에 대한 설명에는 활성화 맵(그림 4)이라는 정성적 근거가 더해진다. 나머지 두 설명에 대해 논문이 제시한 근거는 구성을 바꿨을 때의 성능 차이다. 오염 강건성과 데이터셋 간 일반화의 관계 역시 앞에서 보았듯 상관계수로 제시된 결과다.
