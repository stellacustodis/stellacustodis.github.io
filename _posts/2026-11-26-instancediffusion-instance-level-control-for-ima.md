---
title: "InstanceDiffusion: Instance-level Control for Image Generation"
seo_title: "InstanceDiffusion 논문 리뷰: 객체마다 위치와 속성을 제어하는 생성"
date: 2026-11-26 01:19:07 +0900
permalink: /posts/instancediffusion-instance-level-control-for-ima/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-generation, spatial-conditioning, attribute-binding]
description: "InstanceDiffusion은 점, 스크리블, 상자, 마스크를 객체별 설명과 결합해 이미지 생성의 위치와 속성을 제어한다. UniFusion, ScaleU, Multi-instance Sampler가 조건을 반영하는 방식과 COCO·LVIS 평가를 살펴본다."
related: [migc-multi-instance-generation-controller-for-te, migc-advanced-multi-instance-generation-controll, ldm, ms-diffusion-multi-subject-zero-shot-image-perso, multidiffusion]
paper:
  authors: "Xudong Wang, Trevor Darrell, Sai Saketh Rambhatla, Rohit Girdhar, Ishan Misra"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Meta", "UC Berkeley"]
  notable_authors: ["Trevor Darrell", "Ishan Misra"]
  code: "https://github.com/frank-xwang/InstanceDiffusion/"
---

## 고정된 U-Net에 객체별 캡션과 위치를 추가한다

전역 캡션은 장면 전체를 설명한다. 객체가 여러 개일 때는 전역 캡션만으로 각 객체의 위치와 속성을 개별적으로 지정하기 어렵다. GLIGEN은 상자와 객체 범주를 사용할 수 있고, ControlNet은 공간 조건으로 장면을 제어한다. 논문은 이들 접근에서 입력 형식마다 별도의 모델을 학습해야 하고, 상세한 객체별 설명을 활용하는 데 제약이 있다는 점에서 출발한다.

InstanceDiffusion의 입력은 장면 전체를 지정하는 캡션 $c_g$와 $n$개 인스턴스의 조건 $\{(c_i,l_i)\}_{i=1}^n$이다. $c_i$는 색이나 질감 등 인스턴스 $i$의 속성을 묘사하는 자유 형식 캡션이고, $l_i$는 점·스크리블·상자·마스크 중 하나 이상의 형식으로 지정한 위치다. 한 객체에 점을 주고 다른 객체에 마스크를 줄 수 있으며, 같은 객체에 여러 형식을 함께 지정할 수도 있다. 학습에서는 사전학습된 텍스트-이미지 U-Net의 파라미터를 고정하고, 추가한 UniFusion과 ScaleU를 학습한다.

![전역 캡션과 서로 다른 위치 형식을 가진 네 인스턴스 조건](/assets/img/posts/instancediffusion-instance-level-control-for-ima/figure2.png){: w="700" }
_그림 2. 전역 캡션은 고양이 두 마리와 개 두 마리가 나란히 앉은 장면을 지정한다. 각 인스턴스 캡션에는 점·마스크·상자·스크리블 중 하나를 연결한다._

## UniFusion은 네 가지 위치 형식을 어텐션 토큰으로 변환한다

UniFusion은 인스턴스 $i$의 위치를 형식별 2차원 점 집합 $\mathbf{p}_i$로 나타낸다. 단일 점은 좌표 하나를 사용하고, 상자는 §3.2의 위치 매개변수화에 따라 왼쪽 위와 오른쪽 아래 모서리의 좌표 두 개로 나타낸다. 스크리블(scribble)은 곡선을 따라 균일하게 점을 뽑고, 마스크는 내부와 경계 다각형에서 점을 뽑는다. 네 형식에 공통으로 좌표 인코딩을 적용하고, 토큰을 만드는 다층 퍼셉트론(MLP)은 형식별로 둔다.

식 (1)에서 $\tau_\theta$는 캡션을 임베딩으로 바꾸는 CLIP 텍스트 인코더이고, $\gamma$는 좌표의 푸리에 매핑(Fourier mapping)이다. $s\in[0,1]$은 위치 형식의 존재 여부를 나타낸다. 위치 형식을 제공하면 $s=1$이어서 좌표 임베딩이 들어가고, 해당 형식이 비어 있으면 $s=0$이어서 학습 가능한 위치 토큰 $\mathbf{e}_i$가 들어간다. MLP는 두 경우 모두 위치 쪽 임베딩과 캡션 임베딩을 연결한 벡터를 받아 해당 형식의 조건 토큰 $\mathbf{g}_i$를 만든다.

$$
\mathbf{g}_i = \operatorname{MLP}\!\left(
[\tau_\theta(\mathbf{c}_i),\,s\cdot\gamma(\mathbf{p}_i)+(1-s)\cdot\mathbf{e}_i]
\right)
\tag{1}
$$

마스크 경계를 더 충실하게 반영하기 위한 선택 경로도 있다. $N$개 인스턴스의 이진 마스크를 $N\times H\times W$로 쌓고, 각 마스크를 $512\times512$로 조정한 뒤 ConvNeXt-tiny로 $16\times16$ 공간 특징을 얻는다. 공간 위치를 토큰으로 펼쳐 기존 마스크 토큰에 연결하므로 같은 범주의 객체도 마스크가 인스턴스별로 유지된다. 저자들은 범주별 의미 분할(semantic segmentation) 마스크를 $64\times64$ 잠재 해상도로 줄여 입력 채널에 붙이는 선행 설계에서 겹치는 객체와 작은 객체의 성능이 특히 낮았다고 보고한다.

UniFusion은 백본의 자기 어텐션(self-attention)과 교차 어텐션(cross-attention) 사이에 들어간다. 식 (2)의 $\mathbf{V}$는 백본의 시각 토큰 $m$개를 모은 것이고, 각 $\mathbf{G}$는 해당 위치 형식의 조건 토큰을 모은 것이다. 기본 방식인 Format Aware에서는 시각 토큰과 네 종류의 조건 토큰을 이어 붙여 마스크 자기 어텐션 $\operatorname{SA}_{\mathrm{mask}}$에 넣는다. 이진 마스크에서 얻은 선택적 토큰을 제외하면 조건 토큰은 형식마다 $n$개다. 비교 방식인 Joint Format은 형식별 임베딩을 연결한 뒤 MLP로 인스턴스당 임베딩 하나를 만든다.

$$
\widetilde{\mathbf{V}} = \operatorname{SA}_{\mathrm{mask}}([\mathbf{V},\mathbf{G}^{\mathrm{mask}},\mathbf{G}^{\mathrm{scribble}},\mathbf{G}^{\mathrm{box}},\mathbf{G}^{\mathrm{point}}])
\tag{2}
$$

저자들은 인스턴스 조건과 시각 토큰을 마스크 없이 융합했을 때 한 인스턴스의 색이 다른 인스턴스에 섞이는 현상을 관찰했다. 식 (3)의 어텐션 마스크 $\mathbf{M}$은 시각 토큰 $\mathbf{v}_k$가 속한 인스턴스 ID $I_{\mathbf{v}_k}$를 사용한다. 여기서 인스턴스 영역은 상자 또는 인스턴스 마스크로 정의한다. 첫 줄은 서로 다른 ID의 시각 토큰 $\mathbf{v}_k,\mathbf{v}_j$ 사이의 내적에 적용하고, 둘째 줄은 시각 쿼리 $\mathbf{v}_k$의 ID와 조건 키 $\mathbf{g}_i$의 인스턴스 ID가 다를 때 그 내적에 적용한다. $m+i$는 후자의 항에 쓰인 원문 표기다.

$$
\begin{aligned}
\mathbf{M}_{k,j} &= -\infty && \text{if } I_{\mathbf{v}_k}\ne I_{\mathbf{v}_j},\\
\mathbf{M}_{k,m+i} &= -\infty && \text{if } I_{\mathbf{v}_k}\ne i.
\end{aligned}
\tag{3}
$$

유효한 키가 있는 쿼리에서는 $-\infty$로 가린 항의 소프트맥스 가중치가 0이 된다. 어텐션 출력 $\widetilde{\mathbf{V}}$ 중 앞의 $m$개는 입력의 시각 토큰에 대응한다. 식 (4)는 이 부분에 $\tanh(\omega)$를 곱해 백본의 시각 토큰에 더한다. 학습 가능한 게이트 $\omega$를 0으로 초기화하므로 학습 시작 시 이 잔차 경로의 기여도는 0이다.

$$
\mathbf{V} = \mathbf{V} + \tanh(\omega)\widetilde{\mathbf{V}}[:m]
\tag{4}
$$

## ScaleU는 주 경로와 스킵 연결의 저주파를 채널별로 조절한다

U-Net 디코더는 주 경로 특징 $F_b$와 스킵 연결(skip connection) 특징 $F_s$를 채널 방향으로 연결한다. FreeU는 주 경로가 디노이징에 중요하고 스킵 연결이 주로 고주파 특징을 전달한다는 관찰에 따라, 채널에 공통인 수동 조정 계수로 주 경로를 강화하고 스킵 특징의 저주파를 줄인다. ScaleU는 인스턴스 조건을 따르도록 두 경로의 스케일을 채널별로 학습한다.

두 특징의 채널 수가 각각 $C_b,C_s$이면 학습 벡터 $s_b,s_s$의 길이도 각각 $C_b,C_s$다. 주 경로에서는 채널마다 정한 계수를 해당 채널의 모든 공간 위치에 적용한다. 스킵 경로에서는 공간 푸리에 스펙트럼의 반경 $r$이 임계 반경 $r_{\mathrm{thresh}}$보다 작은 성분만 채널별로 조절한다. 스킵 채널 인덱스를 $c$라 두면 계산은 다음과 같다.

$$
\begin{aligned}
F_b' &= F_b\otimes\bigl(1+\tanh(s_b)\bigr),\\
F_s' &= \operatorname{IFFT}\!\left(\operatorname{FFT}(F_s)\odot\alpha\right),\\
\alpha_c(r) &=
\begin{cases}
1+\tanh(s_{s,c}), & r<r_{\mathrm{thresh}},\\
1, & r\ge r_{\mathrm{thresh}}.
\end{cases}
\end{aligned}
$$

$\otimes$는 채널별 스케일링, $\odot$는 스펙트럼과 주파수 마스크의 원소별 곱이다. FFT와 IFFT는 각각 고속 푸리에 변환과 그 역변환이다. 두 학습 벡터를 0으로 초기화하므로 처음에는 모든 계수가 1이다. 저자들이 모든 U-Net 디코더 블록에 ScaleU를 적용했을 때 이 모듈에 따른 전체 파라미터 증가는 0.01% 미만이었다.

## Multi-instance Sampler는 초반 잠재 경로를 나눈 뒤 평균한다

다중 인스턴스 샘플러(Multi-instance Sampler, MIS)는 여러 인스턴스 사이의 조건 누출을 줄이기 위해 추론에서 선택적으로 사용한다. 총 $T$단계 중 초반 $M$단계에서 인스턴스별 조건을 별도 경로로 처리한다. 논문의 방법 절인 §3.4는 이 분기 구간을 전체 단계의 10% 미만으로 기술한다. 각 인스턴스 경로의 잠재 표현 $L_I^i$와 전체 조건 경로의 잠재 표현 $L_G$를 같은 단계에서 평균한 뒤, 전체 조건으로 나머지 단계를 진행한다.

```text
L_G    = 전체 조건으로 초반 M단계 디노이징
L_I[i] = 각 인스턴스 i의 조건으로 초반 M단계 디노이징
L      = (L_G + sum(L_I[i] for i = 1 to n)) / (n + 1)
L      = L에서 시작해 전체 조건으로 나머지 T - M단계 디노이징
```

인스턴스 분기에서는 학습된 모델이 위치 토큰에 맞춰 객체를 배치하므로, 잠재 표현을 지정 영역으로 제한하는 별도 갱신 규칙은 필요하지 않다. 경로별 디노이징 갱신을 세면 전체 조건 경로의 $T$회에 각 인스턴스 분기에서 수행하는 총 $nM$회가 더해진다.

![초반 인스턴스별 경로와 전체 조건 경로를 합친 뒤 디노이징을 이어 가는 MIS](/assets/img/posts/instancediffusion-instance-level-control-for-ima/figure5.png){: w="700" }
_그림 5. 초반에는 인스턴스별 경로와 전체 조건 경로를 병행하고, 합류 지점 이후에는 전체 조건을 사용한다._

## 상자로 잘라낸 이미지에서 인스턴스 캡션을 만든다

학습에는 전역 텍스트가 짝지어진 내부 라이선스 자연 이미지 약 500만 장을 사용했다. RAM이 이미지 태그를 만들고, Grounded-SAM이 태그에 해당하는 상자와 마스크를 찾는다. 태그의 대상은 앵무새처럼 객체 전체일 수도 있고, 부리처럼 객체의 일부일 수도 있다. 상자로 잘라낸 이미지에 BLIP-V2를 적용해 인스턴스 설명을 얻는다.

스크리블 학습 조건은 마스크 내부의 점을 무작위로 뽑아 구성했다. 단일 점은 상자 중심에서 반경이 상자의 짧은 변 길이의 0.1배인 원 안에서 무작위로 뽑았다. 저자들은 배치 크기 512로 Adam을 사용해 10만 스텝을 학습했고, 첫 5,000스텝 동안 학습률을 0.0001까지 높였다.

## COCO와 LVIS에서 검출 결과를 입력 위치와 대조한다

평가 데이터에는 80개 클래스의 COCO 검증 세트와 1,200개가 넘는 클래스의 LVIS 검증 세트, 그리고 COCO 검증 세트에서 따로 선정한 250개 샘플이 포함된다. 이 부분집합에는 이미지당 약 2개의 객체가 있다. 저자들은 두 데이터셋의 학습 분할 정보를 제외한 제로샷(zero-shot) 설정에서 검증 샘플의 텍스트와 위치 조건으로 이미지를 생성했다. 실사진에 검출기를 적용해 얻은 점수는 비교 상한으로 제시했다.

COCO의 상자 평가는 YOLOv8m-Det이 생성 이미지에서 찾은 상자와 입력 상자를 대조한다. 마스크 평가는 YOLOv8m-Seg가 찾은 마스크와 입력 마스크를 대조한다. 평균 정밀도(AP)와 평균 재현율(AR)을 보고하며, $\mathrm{AP}_{50}$은 IoU 임계값 0.50에서의 AP다. IoU는 교집합을 합집합으로 나눈 값이다. 단일 점의 Points in Mask(PiM)는 입력점이 검출 마스크에 들어가면 1, 그 밖이면 0으로 두고 평균한다. 스크리블의 PiM은 입력에서 무작위로 뽑은 점이 검출 마스크에 포함되는 정도를 측정한다. 이미지 품질 지표 FID는 낮을수록 좋다.

Table 1의 InstanceDiffusion은 상자·마스크·점·스크리블 입력에 같은 모델 파라미터를 사용했다. 스크리블 비교에서 GLIGEN에는 입력 스크리블을 둘러싼 상자를 제공했다. 마스크 $\mathrm{AP}_{50}$ 비교에서 ControlNet은 범주별 의미 분할 마스크를 입력으로 받으며, 공식 마스크 조건 이미지-이미지 생성 파이프라인으로 평가했다.

| Table 1 COCO 위치 입력 | 비교 | 위치 정합 점수 | FID ↓ |
|---|---|---|---|
| 상자 | GLIGEN → InstanceDiffusion | $\mathrm{AP}_{50}^{\mathrm{box}}$ 35.0 → 55.4, $\mathrm{AR}^{\mathrm{box}}$ 30.7 → 52.9 | 27.0 → 23.9 |
| 마스크 | ControlNet → InstanceDiffusion | $\mathrm{AP}_{50}^{\mathrm{mask}}$ 13.8 → 50.0 | InstanceDiffusion 25.5 |
| 마스크 | DenseDiffusion → InstanceDiffusion | YOLOv8-Seg 기준 IoU 48.6 → 71.4 | InstanceDiffusion 25.5 |
| 점 | InstanceDiffusion | PiM 81.1 | 27.5 |
| 스크리블 | GLIGEN의 상자 변환 → InstanceDiffusion | PiM 30.2 → 72.4 | 32.4 → 27.3 |

Table 4는 같은 인스턴스의 점 조건에 상자와 마스크를 차례로 추가했을 때의 위치 정합을 보여 준다. Table 1에서는 상자 입력에 인스턴스 마스크를 추가한 하이브리드 설정도 평가했다. 이 비교에서 마스크를 추가하면 상자 정합 점수는 높아졌고, FID는 상자 단독의 23.9에서 25.5로 높아졌다.

| Table 4 위치 입력 | PiM | $\mathrm{AP}_{50}^{\mathrm{box}}$ | $\mathrm{AP}_{50}^{\mathrm{mask}}$ |
|---|---:|---:|---:|
| 점 | 81.1 | — | — |
| 점 + 상자 | 85.6 | 55.4 | — |
| 점 + 상자 + 마스크 | 86.0 | 59.6 | 50.0 |

이미지당 객체가 약 12개인 LVIS에서는 ViTDet-L로 상자 정합을 평가했다. Table 3에서 InstanceDiffusion은 GLIGEN 재현 결과보다 모든 크기 구간에서 AP가 높았으며, 상승폭은 중간·큰 객체에서 더 컸다. 이 수치는 검출기 기반 상자 정합을 나타낸다. 저자들은 결론에서 작은 객체와 큰 객체 사이의 생성 품질 격차도 한계로 꼽았다.

| Table 3 LVIS 상자 입력 | 전체 AP | 작은 객체 AP | 중간 객체 AP | 큰 객체 AP |
|---|---:|---:|---:|---:|
| GLIGEN 재현 | 9.9 | 1.6 | 10.5 | 31.1 |
| InstanceDiffusion | 17.9 | 5.5 | 24.2 | 45.0 |

## 잘라낸 객체에서 색과 질감의 결합을 평가한다

속성 결합(attribute binding) 평가는 YOLOv8-Det으로 검출한 객체를 잘라낸 뒤, CLIP이 예측한 속성을 인스턴스 캡션에 지정한 속성과 비교한다. 색과 질감 후보는 각각 8개다. Local CLIP-score는 잘라낸 객체와 인스턴스 캡션의 정합을 측정하고, 전역 CLIP-score는 전체 이미지와 전역 캡션의 정합을 측정한다.

사람 평가는 인스턴스 조건에 대한 충실도와 이미지의 전반적인 미감을 살펴보기 위해 마련됐다. 상자와 인스턴스 캡션이 주어진 250개 샘플에서 평가자에게 배치 조건과 인스턴스 캡션을 더 잘 반영한 결과를 고르도록 했다.

| Table 2 지표 | GLIGEN | InstanceDiffusion |
|---|---:|---:|
| 색 정확도 (%) | 19.2 | 54.4 |
| 색 평가의 Local CLIP-score | 0.206 | 0.250 |
| 질감 정확도 (%) | 16.6 | 26.8 |
| 질감 평가의 Local CLIP-score | 0.206 | 0.225 |
| 사람 평가 선택률 (%) | 19.7 | 80.3 |

두 모델 모두 질감 정확도가 색 정확도보다 낮았다. 저자들도 질감 결합을 남은 과제로 꼽았다. 정성 비교에서는 GLIGEN이 지정된 꽃 색을 다르게 생성하거나, 서로 다른 조건에 비슷한 객체를 중복해서 생성하는 사례가 나타났다.

![다중 상자와 객체별 프롬프트에서 InstanceDiffusion과 GLIGEN의 생성 비교](/assets/img/posts/instancediffusion-instance-level-control-for-ima/figure6.jpg){: w="800" }
_그림 6. 위는 InstanceDiffusion, 아래는 GLIGEN의 결과다. 왼쪽은 꽃마다 지정한 색을, 오른쪽은 고양이·새·개와 폭포가 각각 반영됐는지를 비교한다._

## 형식별 융합과 초기 디노이징 분기가 바꾸는 지표

COCO 검증 세트에서 인스턴스마다 마스크·상자·점을 제공하고 구성 요소를 하나씩 바꾸는 소거 실험(ablation)을 했다.

| Table 5 설정 | $\mathrm{AP}_{50}^{\mathrm{mask}}$ ↑ | 색 정확도 (%) ↑ | FID ↓ |
|---|---:|---:|---:|
| 기본 구성 | 50.0 | 55.4 | 25.5 |
| Format Aware를 Joint Format으로 교체 | 45.5 | 49.4 | 25.8 |
| 인스턴스 어텐션 마스크 제거 | 49.3 | 53.1 | 25.7 |
| ScaleU 제거 | 47.7 | 52.2 | 25.7 |
| 인스턴스 캡션 제거 | 47.8 | 38.2 | 25.6 |
| MIS 제거 | 49.8 | 49.5 | 28.6 |

형식별 토큰을 하나로 합친 설정에서 $\mathrm{AP}_{50}^{\mathrm{mask}}$가 가장 크게 낮아졌고, 색 정확도는 인스턴스 캡션을 제거했을 때 가장 크게 낮아졌다. MIS를 제거했을 때 $\mathrm{AP}_{50}^{\mathrm{mask}}$는 0.2점 낮아졌고 FID는 3.1 높아졌다.

| Table 6 변경 조건 | 지표 | 비교 결과 |
|---|---|---|
| FreeU → ScaleU | $\mathrm{AP}_{50}^{\mathrm{box}}$ | 52.2 → 55.4 |
| 이진 마스크의 추가 토큰 사용 | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | 46.7 → 50.0 |
| 경계 다각형의 점에 내부 점 추가 | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | 47.5 → 50.0 |
| 마스크당 점 수 | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | 64개 45.7, 128개 48.5, 256개 50.0, 512개 50.0 |

Table 6(d)에 표시된 기본 설정은 마스크당 256개다. 점을 512개로 늘려도 이 실험의 마스크 $\mathrm{AP}_{50}$은 같았다.

Table 7은 인스턴스 마스크를 입력으로 주고 초반 분기 비율 $M/T$를 바꾼 별도 실험이다. 시험한 비율 중 FID는 40%에서 가장 낮았고, $\mathrm{AP}_{50}^{\mathrm{mask}}$는 36%에서 가장 높았다. 분기를 50%까지 늘렸을 때는 두 지표 모두 각 지표의 최고 성능을 기록한 설정보다 악화됐다.

| Table 7 분기 비율 | 0% | 10% | 20% | 30% | 36% | 40% | 50% |
|---|---:|---:|---:|---:|---:|---:|---:|
| FID ↓ | 28.6 | 27.8 | 27.4 | 25.8 | 25.5 | 25.0 | 27.0 |
| $\mathrm{AP}_{50}^{\mathrm{mask}}$ ↑ | 49.8 | 49.8 | 49.4 | 49.4 | 50.0 | 49.2 | 48.3 |

별도로 MIS를 GLIGEN에도 적용해 색 정확도를 비교했다.

| Table 8 모델 | MIS 미적용 색 정확도 (%) | MIS 적용 색 정확도 (%) |
|---|---:|---:|
| GLIGEN | 19.2 | 29.7 |
| InstanceDiffusion | 49.5 | 55.4 |

## 같은 초기 노이즈에서 인스턴스를 단계적으로 추가한다

반복 생성 시연에서는 초기 노이즈와 전역 캡션을 고정한 채, 찻잔과 과일이 놓인 장면에 꽃다발의 위치와 설명을 추가하고 이어서 촛불의 조건을 추가했다. 이 시연에서는 새 객체가 들어가는 동안 기존 객체와 장면의 변화가 작았다.

![같은 초기 노이즈와 전역 캡션에서 꽃다발과 촛불을 순서대로 추가한 결과](/assets/img/posts/instancediffusion-instance-level-control-for-ima/figure8.jpg){: w="700" }
_그림 8. 첫째 행은 기본 장면, 둘째 행은 꽃다발을 추가한 장면, 셋째 행은 촛불까지 추가한 장면이다._
