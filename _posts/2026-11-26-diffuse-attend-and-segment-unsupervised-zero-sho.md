---
title: "Diffuse, Attend, and Segment: Unsupervised Zero-Shot Segmentation using Stable Diffusion"
seo_title: "DiffSeg 논문 리뷰: Stable Diffusion으로 제로샷 이미지 분할"
date: 2026-11-26 04:26:37 +0900
permalink: /posts/diffuse-attend-and-segment-unsupervised-zero-sho/
categories:
  - AI
  - Paper Review
tags: [paper-review, stable-diffusion, self-attention, image-segmentation, zero-shot]
description: "DiffSeg는 사전학습된 Stable Diffusion의 자기 어텐션을 여러 해상도에서 집계하고, 비슷한 맵을 병합해 분할 마스크를 만든다. 대상 데이터에 추가 학습을 하지 않는 조건에서 COCO-Stuff-27과 Cityscapes의 결과를 살펴본다."
related: [ldm, exploring-cross-attention-maps-in-multi-modal-di, open-vocabulary-object-segmentation-with-diffusi, diffumask-synthesizing-images-with-pixel-level-a, Emerging Properties in Self-Supervised Vision Transformers]
paper:
  authors: "Junjiao Tian, Lavisha Aggarwal, Andrea Colaco, Zsolt Kira, Mar Gonzalez-Franco"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Georgia Institute of Technology", "Google"]
---

## 대상 이미지 한 장에서 픽셀 그룹 찾기

DiffSeg는 사전학습된 Stable Diffusion의 자기 어텐션(self-attention)을 이용해 이미지의 픽셀을 영역별로 묶는다. 서로 다른 해상도의 어텐션 맵을 같은 공간 격자에 맞추고, 비슷한 위치에 반응하는 맵을 병합해 분할 마스크를 얻는다. 분할을 위한 추가 학습 없이 대상 이미지 한 장으로 실행하며, 픽셀마다 영역 번호를 출력한다. [DiffSeg 프로젝트 페이지](https://sites.google.com/view/diffseg/home)

![Stable Diffusion에서 추출한 어텐션의 집계, 병합, 마스크 변환 흐름](/assets/img/posts/diffuse-attend-and-segment-unsupervised-zero-sho/figure1.png){: w="700" }
_그림 1. 균등 격자에서 고른 앵커를 기준으로 집계된 어텐션 맵을 병합하고, 영역 제안에서 분할 마스크를 만든다._

비지도 분할은 픽셀별 주석 없이 학습할 수 있지만, 많은 방법이 대상 데이터셋에서 비지도 적응(unsupervised adaptation)을 거친다. SAM은 11억 개의 분할 마스크로 학습해 제로샷 전이(zero-shot transfer)를 보여 주었다. ReCo는 비지도 시각 백본과 검색을 결합해 대상 데이터셋에서의 적응 없이 전이한다. 추론에는 찾을 개념과 검색할 보조 이미지 모음이 필요하다.

DiffuMask는 확산 모델의 교차 어텐션(cross-attention)을 이용해 생성 이미지에서 텍스트 프롬프트가 가리키는 주요 전경 물체를 찾는다. DiffSeg는 자기 어텐션에 나타나는 이미지 내부 위치 사이의 관계를 활용한다. 사용자가 객체나 배경 영역의 이름을 지정하지 않아도 기존 이미지에서 픽셀 그룹을 찾을 수 있다.

## U-Net의 자기 어텐션에서 위치별 분포 읽기

실험에서는 Stable Diffusion V1.4의 인코더로 기존 이미지를 잠재 공간에 옮긴 뒤, 비조건부 텍스트 임베딩을 사용해 U-Net을 한 번 통과시킨다. 시간 변수 $t$는 그 한 번의 통과에 전달하는 시점을 지정한다. 어텐션 맵의 집계와 병합은 U-Net 통과 이후에 수행한다.

식 (1)에서 레이어 $k=1,\ldots,16$의 자기 어텐션 텐서는 $\mathcal{A}_k\in\mathbb{R}^{h_k\times w_k\times h_k\times w_k}$다. 레이어마다 여덟 헤드의 출력을 헤드 축으로 평균한 결과다. 앞의 두 축 $(I,J)$는 기준 위치이고, 뒤의 두 축은 그 위치에서 어텐션을 보내는 대상 위치다. 따라서 $\mathcal{A}_k[I,J,:,:]$는 $h_k\times w_k$ 맵이며, 그 맵의 원소 합은 1이다. 실험 모델의 공간 해상도는 $8\times8$, $16\times16$, $32\times32$, $64\times64$ 네 가지다.

**맵 내부 유사성(intra-attention similarity)**은 한 기준 위치의 맵이 같은 객체 그룹에 속한 위치에 강하게 반응하는 경향이다. **맵 사이 유사성(inter-attention similarity)**은 같은 그룹에 속한 두 기준 위치에서 얻은 맵의 활성화 패턴이 비슷한 경향이다. 전자는 한 맵의 응답을 영역 단서로 쓸 근거가 되고, 후자는 어떤 맵을 함께 병합할지 정하는 단서가 된다.

그룹은 개별 인스턴스보다 클 수 있다. 그림 2에서는 두 사람이 한 그룹으로 묶이며, $8\times8$ 맵은 그룹의 넓은 부분에 반응하고 $16\times16$ 맵은 더 작은 부분에 반응한다. 논문은 이 차이를 원본 이미지에서 각 위치가 담당하는 수용 영역(receptive field)의 크기와 연결한다.

![8×8 및 16×16 자기 어텐션 맵의 기준 위치별 응답](/assets/img/posts/diffuse-attend-and-segment-unsupervised-zero-sho/figure2.jpg){: w="800" }
_그림 2. 왼쪽은 입력에 분할을 겹친 결과다. 오른쪽은 두 해상도의 어텐션 텐서와 각 텐서에서 빨간색으로 표시한 위치의 어텐션 맵이다._

## 대상 위치의 보간과 기준 격자의 대응

집계하려는 것은 같은 이미지 위치를 기준으로 삼은 맵이다. 식 (2)는 각 레이어에서 **대상 위치에 해당하는 뒤 두 축**을 이중선형 보간(bilinear interpolation)으로 $64\times64$에 맞춘다. 이 단계에서 기준 위치의 격자 크기 $h_k\times w_k$는 유지된다.

$$
\widetilde{\mathcal{A}}_k
=\operatorname{BilinearUpsample}(\mathcal{A}_k)
\in\mathbb{R}^{h_k\times w_k\times64\times64}.
$$

식 (3)은 최종 격자의 기준 위치 $(I,J)\in\{0,\ldots,63\}^2$를 각 레이어의 기준 격자에 대응시킨다. $\delta_k=64/w_k$는 두 격자의 너비 비율이며, 기준 좌표를 이 값으로 나눈 뒤 내림한다.

$$
\mathcal{A}_f[I,J,:,:]
=
\sum_{k=1}^{16}
R_k\,
\widetilde{\mathcal{A}}_k
\left[
\left\lfloor I/\delta_k\right\rfloor,
\left\lfloor J/\delta_k\right\rfloor,
:,: \right].
$$

이 좌표 대응으로 고해상도 격자의 여러 기준 위치가 같은 저해상도 맵을 참조한다. 논문의 $8\times8$과 $16\times16$ 예에서는 저해상도 기준 위치 $(0,0)$의 맵을 보간한 뒤 고해상도 기준 위치 $(0,0)$, $(0,1)$, $(1,0)$, $(1,1)$의 맵에 각각 더한다. 비례 집계(proportional aggregation)는 맵의 너비가 큰 레이어에 더 큰 가중치를 준다. 원문의 조건 $R_k\propto w_k$와 $\sum_k R_k=1$을 결합하면 레이어별 가중치는 $R_k=w_k/\sum_{\ell=1}^{16}w_\ell$이다.

가중합을 계산한 뒤에는 각 기준 위치의 $64\times64$ 맵을 그 맵의 원소 합으로 나눈다. $R_k$의 합을 1로 맞추는 연산은 레이어 사이의 상대적 가중치를 정한다. 집계 후의 정규화는 보간을 거친 공간 맵마다 원소 합을 1로 맞춰 확률분포로 만든다. 최종 텐서 $\mathcal{A}_f$의 네 축은 모두 길이 64다.

## 균등 격자 앵커와 양방향 KL 병합

식 (4)는 $1\le M\le64$인 균등 격자 $\mathcal{M}$에서 $M^2$개의 기준 위치를 뽑아 초기 앵커 맵을 구성한다.

$$
\mathcal{L}_a
=
\left\{\mathcal{A}_f[i_m,j_m,:,:]\in\mathbb{R}^{64\times64}
\mid (i_m,j_m)\in\mathcal{M}\right\}.
$$

두 맵을 확률분포로 보고 쿨백–라이블러 발산(Kullback–Leibler divergence, KL)으로 유사도를 계산한다. KL 발산은 방향에 따라 값이 달라지므로 논문은 순방향과 역방향을 모두 사용한다. 같은 그룹의 맵을 평균하면 공통 응답이 유지되고, 그룹 안의 서로 다른 부분에 반응하는 맵이 모이면 응답 영역이 넓어질 수 있다. 원소 합이 1인 맵들의 산술평균도 원소 합이 1이므로 다음 반복에서 확률분포로 비교할 수 있다.

첫 반복은 앵커마다 제안 하나를 만들어 $M^2$개를 유지한다. 후속 반복에서는 한 번 묶인 제안을 같은 반복에서 다시 쓰지 않으므로 제안 수가 줄어들 수 있다. 논문은 DiffSeg를 결정적 절차로 설명한다. 후속 병합에서 후보가 겹칠 때는 기준 제안의 처리 순서가 묶음에 영향을 줄 수 있다. 다음 의사코드에서는 앵커와 제안 목록의 순서를 고정하고, 양의 KL 임곗값 $\tau$를 사용해 총 $N$회 병합한다.

```text
전체 맵 ← 통합 텐서의 각 기준 위치에서 읽은 맵
제안 목록 ← 고정된 순서의 각 앵커에 대해,
             전체 맵 중 해당 앵커와의 거리가 τ 미만인 맵의 평균

두 번째 반복부터 N번째 반복까지:
    남은 제안 ← 직전 반복의 제안 목록
    새 제안 목록 ← 빈 목록
    남은 제안이 있는 동안:
        기준 제안 ← 남은 목록의 첫 항목
        묶음 ← 남은 제안 중 기준 제안과의 거리가 τ 미만인 제안들
        새 제안 목록에 묶음의 평균을 추가
        남은 목록에서 묶음을 제거
    제안 목록 ← 새 제안 목록
```

통합 텐서는 원소 $64^4$개를 담으며 기준 위치마다 $64^2$개 원소로 된 맵을 제공한다. 첫 반복은 앵커 $M^2$개를 각각 전체 $64^2$개 맵과 비교하므로, 비교할 맵 쌍은 $M^2\cdot64^2$개다. 두 벤치마크에 사용한 $16\times16$ 앵커 격자에서는 1,048,576쌍에 해당한다. 이후 반복의 비교 범위는 남아 있는 제안 수에 따라 달라진다.

## 제안 맵을 보간한 뒤 픽셀별 영역 번호 배정

병합을 마치면 $N_p$개의 제안 맵을 쌓은 텐서 $\mathcal{L}_p\in\mathbb{R}^{N_p\times64\times64}$를 얻는다. 논문이 비최대 억제(non-maximum suppression, NMS)라고 부르는 마지막 단계에서는 각 제안의 활성화 맵을 출력 해상도로 보간하고, 픽셀마다 제안 축에서 최댓값을 낸 인덱스를 영역 번호로 배정한다. 식 (6)은 $512\times512$ 출력의 경우를 나타낸다.

$$
\begin{aligned}
\overline{\mathcal{L}}_p
&=\operatorname{BilinearUpsample}(\mathcal{L}_p)
\in\mathbb{R}^{N_p\times512\times512},\\
\mathcal{S}[i,j]
&=\arg\max\overline{\mathcal{L}}_p[:,i,j],
\qquad i,j\in\{0,\ldots,511\}.
\end{aligned}
$$

영역 번호에 의미 범주 이름을 붙이는 절차는 논문에서 별도 확장으로 제안한다.

## COCO-Stuff-27에서 같은 어텐션을 쓰는 병합 방식 비교

저자들은 기존 연구가 구성한 COCO-Stuff-27 검증 분할과 Cityscapes 공식 검증 분할을 사용했다. COCO-Stuff-27은 COCO-Stuff의 객체(things) 80개 범주와 배경 재질·영역(stuff) 91개 범주를 27개 중간 수준 범주로 묶는다. DiffSeg는 두 데이터셋에서 $320\times320$과 $512\times512$ 입력으로 평가했다.

평가에서는 헝가리안 매칭(Hungarian matching)으로 예측 마스크와 정답 마스크를 대응시킨다. 픽셀 정확도(ACC)는 평가 대상 픽셀 가운데 정답과 일치하는 비율이고, mIoU(mean intersection over union)는 예측 영역과 정답 영역의 교집합을 합집합으로 나눈 값의 평균이다. 예측 마스크 수가 정답 마스크 수보다 많을 때는 대응되지 않은 예측을 거짓 음성(false negative)으로 처리했다고 논문은 기술한다.

표 1과 표 2에서 LD는 텍스트 입력, AX는 별도의 참조 또는 합성 이미지, UA는 대상 데이터셋에서의 비지도 적응이 필요한지를 뜻한다. DiffSeg의 기본 분할은 세 조건을 모두 요구하지 않는다.

_표 1. COCO-Stuff-27의 주요 비교 결과._

| 모델 | LD | AX | UA | ACC (%) | mIoU (%) |
|---|:---:|:---:|:---:|---:|---:|
| STEGO | 없음 | 없음 | 필요 | 56.9 | 28.2 |
| MaskCLIP | 필요 | 없음 | 없음 | 32.2 | 19.6 |
| ReCo | 필요 | 필요 | 없음 | 46.1 | 26.3 |
| K-Means-C (512) | 없음 | 없음 | 없음 | 58.9 | 33.7 |
| K-Means-S (512) | 없음 | 없음 | 없음 | 62.6 | 34.7 |
| DBSCAN (512) | 없음 | 없음 | 없음 | 57.7 | 27.2 |
| DinoSeg (224) | 없음 | 없음 | 없음 | 68.2 | 39.1 |
| DiffSeg (320) | 없음 | 없음 | 없음 | 72.5 | 43.0 |
| DiffSeg (512) | 없음 | 없음 | 없음 | 72.5 | 43.6 |

표 1의 두 K-Means 변형은 DiffSeg와 같은 통합 어텐션 텐서에서 출발한다. K-Means-C는 평가 이미지의 평균 객체 수를 기준으로 클러스터 수를 6으로 고정하고, K-Means-S는 이미지마다 정답의 객체 수를 클러스터 수로 사용한다. K-Means-S의 두 지표가 K-Means-C보다 높았으며, DiffSeg는 같은 $512\times512$ 입력에서 두 변형을 웃돌았다.

클러스터 수를 정한 뒤에도 K-Means의 결과는 초기화에 따라 달라질 수 있다. DiffSeg에서 최종 제안 수는 격자에서 뽑은 어텐션 맵을 임곗값으로 병합한 결과로 정해진다. 클러스터 수를 입력받지 않는 DBSCAN도 이 실험에서는 DiffSeg보다 두 지표가 낮았다. 저자들은 공간에 고르게 배치한 앵커가 DBSCAN과의 차이에 기여했을 가능성을 제시한다.

ReCo 대비 DiffSeg의 픽셀 정확도는 두 해상도에서 모두 26.4%p 높고, mIoU는 320에서 16.7%p, 512에서 17.3%p 높다. DINO를 백본으로 쓴 DinoSeg의 점수는 DiffSeg보다 낮았다. 표의 두 모델은 백본과 입력 해상도가 함께 다른 조건이다. 저자들은 DinoSeg의 더 작은 어텐션 맵과 사전학습 데이터셋을 점수 차이의 가능한 설명으로 든다.

## Cityscapes에서 입력 해상도에 따라 달라진 순위

_표 2. Cityscapes의 주요 비교 결과._

| 모델 | LD | AX | UA | ACC (%) | mIoU (%) |
|---|:---:|:---:|:---:|---:|---:|
| PiCLE | 없음 | 없음 | 필요 | 65.5 | 12.3 |
| STEGO | 없음 | 없음 | 필요 | 73.2 | 21.0 |
| MaskCLIP | 필요 | 없음 | 없음 | 35.9 | 10.0 |
| ReCo | 필요 | 필요 | 없음 | 74.6 | 19.3 |
| DiffSeg (320) | 없음 | 없음 | 없음 | 67.3 | 15.2 |
| DiffSeg (512) | 없음 | 없음 | 없음 | 76.0 | 21.2 |

Cityscapes에서 DiffSeg는 320 입력일 때 두 지표 모두 STEGO와 ReCo보다 낮고, 512 입력일 때 두 지표 모두 논문 표 2의 비교 방법 가운데 가장 높다. DiffSeg의 입력 해상도를 320에서 512로 높였을 때 mIoU는 Cityscapes에서 6.0%p, COCO-Stuff-27에서 0.6%p 올랐다. 저자들은 Cityscapes에 가로등 기둥과 교통 표지판처럼 이미지에서 작게 나타나는 범주가 더 많다는 점을 해상도 민감도와 연결한다.

## 비례 집계에 따른 영역의 연속성과 경계 표현

_표 3. COCO-Stuff-27과 Cityscapes 주 실험에서 사용한 DiffSeg 설정._

| 설정 | COCO-Stuff-27 | Cityscapes |
|---|---:|---:|
| 집계 가중치 ($R$) | 비례 집계 | 비례 집계 |
| 시간 변수 ($t$) | 300 | 300 |
| 앵커 수 ($M^2$) | 256 | 256 |
| 병합 반복 횟수 ($N$) | 3 | 3 |
| KL 임곗값 ($\tau$) | 1.1 | 0.9 |

그림 4의 가중치 비교는 $t=100$, 앵커 256개, 병합 3회, KL 임곗값 $\tau=1.0$을 고정했다. $64\times64$ 맵만 쓰면 배의 세부 구조가 드러나면서 한 영역이 여러 조각으로 나뉜다. $32\times32$ 맵만 쓰면 영역이 더 이어지지만 경계 부근의 세부가 과분할되기도 한다. 그림 4(d)의 저해상도 설정에서는 이미지 전체가 한 영역으로 합쳐졌다. 비례 집계는 이 예에서 배와 주변 영역의 연속성을 유지하면서 경계의 세부를 일부 살린다.

![비례 집계와 해상도를 제한한 어텐션 집계의 분할 결과](/assets/img/posts/diffuse-attend-and-segment-unsupervised-zero-sho/figure4.jpg){: w="800" }
_그림 4. (a)는 비례 집계, (b)~(d)는 사용한 맵의 해상도를 제한한 결과이며 (e)는 입력 이미지다._

## 스케치·회화와 실제 이미지의 분할 사례

논문은 정량 벤치마크 외에도 DomainNet의 스케치와 회화, 스마트폰 촬영 이미지, 위성 영상과 뇌종양 영상, Stable Diffusion 생성 이미지의 분할 결과를 정성 사례로 제시한다. 그림 5의 자전거 스케치에서 마스크는 주요 윤곽을 따라가면서 바퀴살 같은 내부 선을 하나의 영역으로 묶는다.

![DomainNet 스케치의 입력과 DiffSeg 분할 결과](/assets/img/posts/diffuse-attend-and-segment-unsupervised-zero-sho/figure5.jpg){: w="700" }
_그림 5. 왼쪽부터 분할을 겹친 이미지, 입력 스케치, 분할 마스크다._
