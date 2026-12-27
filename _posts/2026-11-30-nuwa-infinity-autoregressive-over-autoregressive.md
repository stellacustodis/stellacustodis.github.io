---
title: "NUWA-Infinity: Autoregressive over Autoregressive Generation for Infinite Visual Synthesis"
seo_title: "NUWA-Infinity 논문 리뷰: 끝없이 큰 이미지와 긴 영상 생성"
date: 2026-11-30 00:42:42 +0900
permalink: /posts/nuwa-infinity-autoregressive-over-autoregressive/
categories:
  - AI
  - Paper Review
tags: [paper-review, autoregressive, image-synthesis, video-prediction, outpainting]
description: "NUWA-Infinity는 앞선 패치의 은닉 상태를 문맥으로 전달해 큰 이미지와 긴 영상을 패치 단위로 생성한다. 패치 순회 방향, 문맥 조회 범위, 렌더러 선택이 생성 품질과 비용에 미치는 영향을 살펴본다."
related: [vqgan, maskgit-masked-generative-image-transformer]
paper:
  authors: "Jian Liang, Chenfei Wu, Xiaowei Hu, Zhe Gan, Jianfeng Wang, Lijuan Wang, Zicheng Liu, Yuejian Fang, Nan Duan"
  venue: "NeurIPS 2022"
  presentation: "Poster"
  institutions: ["Peking University", "Microsoft Research Asia", "Microsoft Azure AI"]
  url: "https://nuwa-infinity.microsoft.com"
---

## 패치 조건부 예측을 연결해 큰 이미지와 영상을 학습한다

NUWA-Infinity는 큰 이미지나 긴 영상을 겹치지 않는 패치(patch)로 나누고, 앞서 렌더링한 패치의 은닉 상태(hidden state)를 읽어 다음 패치를 생성한다. 학습에서는 패치마다 손실을 계산해 렌더러를 갱신하고, 갱신된 파라미터로 다음 패치를 처리한다. 패치 내부까지 자기회귀(autoregressive, AR)로 생성하는 구성에서는 패치 사이의 순차 생성과 패치 안의 토큰 순차 생성이 중첩된다.

논문에서 비교한 기존 패치 기반 접근은 학습 시 패치를 독립적으로 다루고 추론 시 슬라이딩 윈도로 앞서 생성한 영역을 참조한다. NUWA-Infinity는 정렬된 패치 시퀀스 전체를 한 학습 사례로 사용한다. 패치 수를 $N$, 현재 패치를 $p_n$, 그보다 앞선 패치들을 $p_{<n}$이라 두면, 문맥 구성 항 $P(c_n\mid p_{<n})$은 이전 패치에서 얻는 문맥 $c_n$을 나타낸다. 렌더러 항 $P(p_n\mid c_n,y)$은 이 문맥과 선택적 텍스트 프롬프트 $y$를 조건으로 고정 크기 패치 하나를 생성한다. 논문은 식 (1)에서 이 두 항을 패치 순번에 따라 묶어 이미지나 영상 전체의 분포를 암묵적으로 모델링한다.

$$
\prod_{n=1}^{N} P(p_n\mid c_n,y)\,P(c_n\mid p_{<n})
$$

![패치 렌더링과 손실 갱신, 은닉 상태 전달을 묶은 학습 흐름](/assets/img/posts/nuwa-infinity-autoregressive-over-autoregressive/figure2.jpg){: w="800" }
_그림 2. 렌더러는 앞선 패치의 문맥과 프롬프트를 받아 13번 패치를 예측한다. 패치 손실로 렌더러를 갱신하고 은닉 상태를 후속 패치의 문맥으로 보낸다._

## 네 가지 패치 순회로 이미지 확장 방향을 바꾼다

[VQGAN](/posts/vqgan/)은 픽셀을 이산 시각 토큰으로 바꾼다. 토큰 격자의 높이·너비·프레임 수를 $(h,w,f)$, 패치 하나의 토큰 격자 크기를 $(h^p,w^p,f^p)$라 두면, 균등 분할로 얻는 패치 격자의 크기는 $(H,W,F)=(h/h^p,w/w^p,f/f^p)$다. 패치 수는 $N=HWF$이고, 이미지는 $f=1$인 영상으로 다룬다.

고정 순서로 학습한 AR 모델에서는 주어진 영역을 새 패치보다 먼저 처리할 수 있는 방향으로 이미지 확장이 제한된다. NUWA-Infinity는 패치 좌표를 고정한 채 생성 순번을 바꿔 이 제약에 대응한다. 높이·너비·시간축의 패치 좌표를 $u=(i,j,k)$라 하면, $T(u,r)$는 방향 $r$에서 좌표 $u$의 생성 순번을 반환하고 $T^{-1}(n,r)$는 순번 $n$의 패치 좌표를 반환한다. 논문은 Down-Right-Forward, Down-Left-Forward, Right-Up-Forward, Right-Down-Forward의 네 순서를 정의한다. 학습 배치마다 방향을 뽑으면 같은 위치에서도 순회에 따라 선행 이웃이 달라진다. 이미지 외삽(outpainting)에서는 주어진 영역이 새 패치의 선행 문맥이 되도록 확장 방향에 맞춰 순회를 선택할 수 있다.

패치 사이 위치는 상대 오프셋으로 부호화한다. 높이·너비·시간축의 조회 반경을 각각 $e^h,e^w,e^f$라 두면, 각 축에서 가능한 정수 오프셋은 해당 반경의 음수 값부터 양수 값까지다. 축별 오프셋 수를 곱하면 상대 위치 바이어스가 구분해야 할 조합은 $(2e^h+1)(2e^w+1)(2e^f+1)$개다. 전체 격자의 크기를 늘려도 조회 반경을 유지하면 같은 상대 위치 코드를 재사용할 수 있다.

![시각 토큰 격자, 패치 생성 순서, 패치 사이의 상대 위치](/assets/img/posts/nuwa-infinity-autoregressive-over-autoregressive/figure3.jpg){: w="800" }
_그림 3. (a)는 VQGAN이 픽셀을 변환해 얻은 이산 시각 토큰, (b)는 여러 토큰을 묶은 패치와 패치에 적힌 생성 순번, (c)는 패치 단위의 상대 위치 범위를 보여 준다._

## 근접 문맥 풀의 조회와 만료

근접 문맥 풀(nearby context pool) $q$는 렌더링을 마친 패치의 층별 은닉 상태를 저장한다. 식 (2)의 조회 조건은 후보 패치가 각 축의 반경 안에 있고 현재 패치보다 생성 순번이 앞서는 것이다. 조회에서 시간축 거리를 제한하는 반경은 식 (2)에서 $e^t$, 반경 정의와 만료식에서는 $e^f$로 표기된다. 식 (3)은 위치 $(i,j,k)$에서 얻은 은닉 상태 $m^{(i,j,k)}$를 풀에 등록하는 연산이다.

$$
q := q\cup\{m^{(i,j,k)}\}
$$

저장되는 상태 역시 이전 문맥을 읽어 만들어지므로, 직접 조회 범위 밖의 정보도 여러 패치를 거쳐 전달될 수 있다. 식 (4)의 만료 판정을 좌표 계산과 순번 비교로 나누면, Down-Right-Forward에서 과거 패치 $u'=(i',j',k')$를 참조할 수 있는 마지막 후보 좌표는 다음과 같다.

$$
u^+ =
\bigl(
\min(i'+e^h,H),\,
\min(j'+e^w,W),\,
\min(k'+e^f,F)
\bigr).
$$

각 축에서 조회 반경만큼 이동하고 격자 끝에서 자른 위치다. 현재 패치 $u$의 렌더링을 마친 뒤 $T(u^+,r)\leq T(u,r)$이면 $u'$의 상태를 제거한다. 조회와 렌더링이 만료 처리보다 먼저 이루어지므로 마지막으로 참조할 수 있는 패치도 해당 상태를 읽는다. 다른 순회에서는 해당 방향의 생성 순서에 따라 마지막 참조 시점을 정한다.

알고리즘 1과 2는 렌더링을 패치 단위 연산으로 나타낸다. 추론에서는 목표 크기에 이를 때까지 패치마다 이 연산을 호출한다. 패치 안에서 토큰을 병렬 생성하는 렌더러도 다음 패치에 필요한 은닉 상태는 앞선 렌더링에서 얻는다.

```text
학습
  문맥 풀을 비우고 입력을 겹치지 않는 패치 격자로 나눈다
  학습 배치의 순회 방향 r을 뽑는다
  생성 순번 n = 1, …, N을 따라 반복한다
    u ← T⁻¹(n, r)
    context ← 위치 u의 선행 이웃에서 선택한 은닉 상태
    loss, state ← 정답 패치와 context, 선택적 텍스트를 사용하는 패치 렌더링
    state를 저장하고 만료된 상태를 제거한다
    loss로 렌더러의 파라미터를 갱신한다

추론
  문맥 풀과 출력 패치 목록을 비운다
  n ← 1
  목표 크기에 도달할 때까지 반복한다
    context ← 순번 n의 선행 이웃에서 선택한 은닉 상태
    patch, state ← context와 선택적 텍스트를 사용하는 패치 렌더링
    state를 저장하고 만료된 상태를 제거한다
    patch를 출력 목록에 추가한다
    n ← n + 1
  생성한 패치들을 합친다
```

## 상대 위치를 더한 어텐션 키와 세 가지 토큰 예측 방식

식 (5)에서 $z^{l-1}$은 현재 패치의 이전 층 표현이고, $c^{l-1}$은 근접 문맥 풀에서 읽어 온 같은 층의 표현이다. $b^{l-1}$은 패치 사이의 학습 가능한 상대 위치 바이어스이며, $y^l$은 텍스트 특징이다. 식의 $q,k,v$는 각각 어텐션의 쿼리(query), 키(key), 값(value)이다. $SA$와 $CA$는 각각 셀프 어텐션과 교차 어텐션이며, $LN$은 층 정규화다.

$$
\begin{aligned}
z_{\mathrm{self}}^{l}
&= SA\bigl(LN(q\leftarrow z^{l-1},\,
k\leftarrow[z^{l-1},c^{l-1}]+b^{l-1},\,
v\leftarrow[z^{l-1},c^{l-1}])\bigr)+z^{l-1},\\
z_{\mathrm{cross}}^{l}
&= CA\bigl(LN(q\leftarrow z_{\mathrm{self}}^{l},\,
k\leftarrow y^l,\ v\leftarrow y^l)\bigr)+z_{\mathrm{self}}^{l},\\
z^l
&= MLP\bigl(LN(z_{\mathrm{cross}}^{l})\bigr)+z_{\mathrm{cross}}^{l}.
\end{aligned}
$$

현재 패치가 쿼리를 만들고, 현재 패치와 근접 문맥을 이어 붙인 표현이 키와 값에 들어간다. 논문의 Pre-RPE(pre-perceived relative position embedding)는 셀프 어텐션의 키에 $b^{l-1}$을 더해 어텐션 맵을 계산할 때 패치 사이의 상대 위치를 반영한다. 비교 대상인 Post-RPE는 계산된 어텐션 맵을 조정한다. 교차 어텐션은 문맥을 읽은 시각 특징에 텍스트 정보를 결합한다. 마지막 변환 $MLP$까지 각 단계는 해당 입력 표현을 잔차로 더하며, 층별 출력 $z^l$은 후속 패치가 읽을 은닉 상태로 저장된다.

세 렌더러는 같은 패치 수준 순회를 사용하며, 패치 안의 토큰 예측 방식이 다르다. 패치의 토큰 수를 $L=h^p w^p f^p$, 패치 안의 위치 $t$에 놓인 토큰을 $s_t$, 그 앞의 토큰들을 $s_{<t}$라 둔다. $\theta$는 렌더러의 파라미터이고 $c$는 현재 패치의 문맥이다.

**AR**은 시작 토큰(BOS)과 학습 가능한 축별 절대 위치 인코딩을 사용한다. 식 (6)은 앞선 토큰과 문맥, 텍스트가 주어졌을 때 정답 토큰의 음의 로그 확률을 패치 내 위치에 대해 평균한다.

$$
\mathcal L_{\mathrm{patch}}^{\mathrm{ar}}
=
-\mathbb E_{t\in[1,L]}
\left[\log P_\theta(s_t\mid s_{<t},c,y)\right].
$$

샘플링에서는 앞에서 생성한 토큰이 다음 위치의 조건으로 들어가므로 패치 안에서도 순차 실행이 필요하다.

**비자기회귀(non-autoregressive, NAR)** 렌더러는 위치 인코딩이 들어간 초기 시퀀스로 각 위치의 토큰을 병렬 예측한다. 식 (7)의 조건을 논문 본문의 설명에 따라 문맥과 텍스트로 쓰면 다음과 같다.

$$
\mathcal L_{\mathrm{patch}}^{\mathrm{nar}}
=
-\mathbb E_{t\in[1,L]}
\left[\log P_\theta(s_t\mid c,y)\right].
$$

NAR 학습에서 정답 토큰은 손실 계산에 사용한다. 논문은 첫 번째 모델 실행을 이 손실로 렌더러를 최적화하는 데 사용하고, 두 번째 실행에서 문맥 풀에 저장할 층별 출력을 얻는다고 설명한다.

**점진적 비자기회귀(progressive non-autoregressive, P-NAR)** 렌더러는 모든 위치를 마스킹한 상태에서 첫 예측을 병렬로 만든다. 이후 확률 점수가 낮은 위치 일부를 다시 가리고, 남겨 둔 토큰과 문맥, 텍스트를 이용해 재예측하는 과정을 정해진 횟수만큼 반복한다. 학습에서는 [MaskGIT](/posts/maskgit-masked-generative-image-transformer/)의 코사인 마스크 스케줄을 따른다. 식 (8)에서 $\mathcal D$는 마스킹된 위치의 집합이고, $s_{\overline m}$은 가리지 않은 조건 토큰이다. 손실은 마스킹된 위치의 정답 토큰 $s_m$에 대해서만 계산한다.

$$
\mathcal L_{\mathrm{patch}}^{\mathrm{p\text{-}nar}}
=
-\mathbb E_{m\in\mathcal D}
\left[\log P_\theta(s_m\mid s_{\overline m},c,y)\right].
$$

## 자연 풍경 학습과 이미지·영상 생성 평가

무조건 이미지 생성에는 고해상도 자연 풍경 약 9만 장으로 구성된 LHQ를 사용했다. 텍스트 조건 생성에는 LHQ 이미지에 캡션을 붙인 LHQC를 사용해 8만 5천 장으로 학습하고 5천 장을 테스트에 사용했다. 영상용 LHQ-V는 Pexels에서 수집한 고해상도 영상 12만 개에 사전 학습된 Mask R-CNN을 적용해, 물체가 들어 있을 가능성이 높은 영상을 걸러낸 뒤 남긴 약 4만 개의 영상이다.

학습용 이미지는 $1024\times1024$로 잘랐고, 영상은 5 fps에서 $1024\times1024$의 5프레임 클립으로 구성했다. VQGAN의 압축률은 16, 코드북 크기는 16,384다. 세 렌더러의 공간 렌더링 크기는 $256\times256$이며, 축별 문맥 반경은 이미지에서 $(2,2,0)$, 영상에서 $(1,1,3)$이다. 학습에는 Adam을 사용했다. 학습률은 $10^{-4}$, 배치 크기는 256이며 총 50에폭의 5%를 워밍업에 썼다.

### $1024\times4096$ 텍스트 조건 이미지

블록 FID(Block-FID)는 큰 이미지를 블록으로 나누어 프레셰 인셉션 거리(Fréchet Inception Distance, FID)를 계산한다. 이 실험의 평가 블록은 $256\times256$이다. 저자들은 렌더링 창과 평가 블록이 겹칠 수 있어 NUWA-Infinity를 평가할 때 더 큰 이미지를 생성하고 평가 블록을 크기의 절반만큼 이동했다. 인셉션 점수(Inception Score, IS)는 표본 다양성 비교에, CLIP 유사도(CLIP-SIM)는 텍스트와 이미지의 의미 일치도 비교에 사용했다.

| 모델 | Block-FID ↓, $1024\times1024$ | Block-FID ↓, $1024\times4096$ | IS ↑, $1024\times1024$ | CLIP-SIM ↑, $1024\times1024$ |
| --- | ---: | ---: | ---: | ---: |
| Taming | 38.89 | 46.37 | 4.58 | 0.2662 |
| MaskGIT | 24.33 | 45.76 | 4.61 | 0.2754 |
| NUWA-Infinity (AR) | 9.71 | 15.65 | 4.98 | 0.2807 |

표 1에서 NUWA-Infinity의 Block-FID는 출력 너비를 네 배로 늘렸을 때 9.71에서 15.65로 높아졌다. 늘어난 너비에서도 세 모델 가운데 가장 낮은 Block-FID를 기록했다.

![두 출력 해상도에서 비교한 텍스트 조건 이미지 생성 예시](/assets/img/posts/nuwa-infinity-autoregressive-over-autoregressive/figure4.jpg){: w="700" }
_그림 4. 왼쪽은 학습 이미지와 같은 크기인 $1024\times1024$, 오른쪽은 너비를 늘린 $1024\times4096$ 생성 예시다._

### 8프레임 정량 비교와 60프레임 생성 예시

영상 예측은 LHQ-V에서 $1024\times1024$ 크기의 8프레임 표본을 대상으로 프레셰 영상 거리(Fréchet Video Distance, FVD)를 비교했다.

| 모델 | FVD ↓ |
| --- | ---: |
| StyleGAN-V | 143.76 |
| NUWA-Infinity (NAR) | 368.16 |
| NUWA-Infinity (P-NAR) | 165.39 |
| NUWA-Infinity (AR) | 62.57 |

표 2에서 P-NAR는 NAR보다 낮은 FVD를 기록했다. 세 NUWA-Infinity 렌더러 가운데 StyleGAN-V보다 낮은 FVD를 얻은 구성은 AR이었다.

![한 프레임을 조건으로 생성한 영상의 렌더러별 예측 시점](/assets/img/posts/nuwa-infinity-autoregressive-over-autoregressive/figure5.jpg){: w="800" }
_그림 5. 세 렌더러가 각각 한 프레임을 조건으로 60프레임을 생성한 정성 예시다. 결과는 10프레임 간격으로 표시한다._

### 확장 방향에 따라 달라지는 프롬프트의 효과

이미지 외삽 실험에서는 새로 확장한 영역과 LHQC 테스트 이미지의 대응 영역 사이의 Block-FID를 계산했다. 표 3에서 Taming과 MaskGIT는 텍스트 프롬프트를 사용한다.

| 모델 | 오른쪽 ↓ | 왼쪽 ↓ | 아래 ↓ | 위 ↓ |
| --- | ---: | ---: | ---: | ---: |
| Taming | 22.53 | N/A | 26.38 | N/A |
| MaskGIT | 14.68 | 14.81 | 25.57 | 25.38 |
| InfinityGAN, 텍스트 없음 | 17.93 | 19.76 | 24.62 | 23.59 |
| NUWA-Infinity (AR), 텍스트 없음 | 6.43 | 6.71 | 11.47 | 8.03 |
| NUWA-Infinity (AR), 텍스트 사용 | 6.45 | 6.72 | 9.84 | 7.43 |

NUWA-Infinity에 프롬프트를 추가했을 때 아래·위 방향의 Block-FID는 낮아졌고, 오른쪽·왼쪽 방향에서는 소폭 높아졌다. 저자들은 위아래 확장에서 주어진 영역이 제공하는 시각 단서가 상대적으로 적을 가능성을 제시했다.

![1024×512 입력 이미지의 방향별 외삽 예시](/assets/img/posts/nuwa-infinity-autoregressive-over-autoregressive/figure6.jpg){: w="700" }
_그림 6. 주어진 $1024\times512$ 영역에서 오른쪽, 왼쪽, 아래, 위로 확장한 예시다. 첫 행의 회색 영역이 새로 생성할 위치다._

## 렌더러 속도, 상태 전달, 문맥 반경의 절충

표 4의 제거 실험(ablation)은 LHQC의 텍스트 조건 생성을 평가했다. 모델 크기를 비교한 (b) 외에는 깊이 16, 특징 차원 768의 기본 모델을 사용했다.

_표 4(a). AR을 기준으로 한 렌더러별 추론 속도와 품질._

| 렌더러 | Block-FID ↓, $1024\times1024$ | Block-FID ↓, $1024\times4096$ | CLIP-SIM ↑ | 상대 추론 속도 ↑ |
| --- | ---: | ---: | ---: | ---: |
| NAR | 92.34 | 98.67 | 0.2451 | $95\times$ |
| P-NAR | 19.86 | 38.59 | 0.2726 | $15\times$ |
| AR | 10.05 | 17.78 | 0.2753 | $1\times$ |

P-NAR는 NAR의 병렬 예측에 반복 수정을 더해 두 해상도에서 Block-FID를 낮추면서 AR보다 빠른 속도를 유지했다. 가장 낮은 Block-FID는 두 해상도 모두 AR에서 나왔다.

_표 4(b). 모델 크기에 따른 기본 해상도 성능._

| 파라미터 수 | 깊이 | 특징 차원 | Block-FID ↓ |
| --- | ---: | ---: | ---: |
| 202M (Base) | 16 | 768 | 10.05 |
| 809M (Large) | 24 | 1280 | 9.71 |

_표 4(c). 상대 위치 임베딩 비교._

| 상대 위치 임베딩 | Block-FID ↓, $1024\times1024$ | Block-FID ↓, $1024\times4096$ |
| --- | ---: | ---: |
| Pre-RPE | 10.05 | 17.78 |
| Post-RPE | 10.47 | 18.89 |

표 4(d)는 캐시가 해당 패치 자체의 정보만 담는 구성과, 이전 문맥을 읽고 계산한 상태를 전달하는 구성을 비교했다. 상태를 전달했을 때 Block-FID가 낮아졌으며, 너비를 네 배로 늘린 조건에서 점수 차이가 더 컸다.

| 캐시의 문맥 전달 | Block-FID ↓, $1024\times1024$ | Block-FID ↓, $1024\times4096$ |
| --- | ---: | ---: |
| 전달 없음 | 15.8 | 38.32 |
| 전달 사용 | 10.21 | 23.62 |

표 4(e)에서 패치마다 갱신한 구성은 이미지 전체의 그래디언트를 모아 갱신한 구성보다 적은 에폭에 수렴했고 Block-FID도 낮았다. 두 방식의 갱신 주기가 다르므로 이 비교는 에폭 기준으로 읽어야 한다.

| 손실을 모으는 범위 | Block-FID ↓ | 수렴 에폭 ↓ |
| --- | ---: | ---: |
| 패치 | 10.05 | 50 |
| 전체 이미지 | 11.62 | 70 |

그림 7(a)에서 렌더링 패치 한 변을 64픽셀에서 256픽셀로 늘리자 $1024\times4096$ 출력의 Block-FID가 24.21에서 17.78로 낮아졌다. 패치 한 변이 512픽셀일 때 기본 해상도의 Block-FID는 10.12였다. 저자들은 패치 한 변을 256픽셀보다 크게 잡을 때 메모리 부족 위험을 지적한다.

그림 7(b)에서 기본 해상도의 Block-FID는 공간 반경을 0에서 1로 늘릴 때 가장 크게 개선됐고, 너비를 네 배로 늘린 조건은 반경 2까지 확대했을 때도 개선 폭이 컸다. 각 해상도에서 반경 0을 기준으로 삼으면, 기본 해상도의 반경 3에서 FLOPs는 $4.2\times$, 너비 네 배 조건의 반경 1에서는 $4.1\times$였다. 그림 7(c)의 8프레임 영상 예측에서 시간 반경을 3에서 4로 늘리자 FVD는 69.91에서 69.86으로 소폭 낮아졌고, 반경 0 기준 FLOPs는 $2.61\times$에서 $3.05\times$로 늘었다.

## 블록 분포 평가와 단일 작품의 초대형 생성

Block-FID는 생성 이미지와 평가 이미지의 블록 분포가 얼마나 가까운지 보여 준다. 멀리 떨어진 영역 사이의 일관성을 판단하려면 화면 전체를 대상으로 한 평가가 필요하다. 앞선 정량 비교의 범위는 LHQC의 자연 풍경 이미지와 LHQ-V의 영상이다. 논문 체크리스트에는 반복 실행의 오차 막대 보고 여부가 ‘아니요’로 표시되어 있다. 그림 1은 별도의 정성 사례로, 원본 그림 한 점으로 처음부터 학습한 모델의 출력을 보여 준다.

![원본 그림으로 학습한 NUWA-Infinity의 파노라마 생성과 세부 확대](/assets/img/posts/nuwa-infinity-autoregressive-over-autoregressive/figure1.jpg){: w="800" }
_그림 1. $2048\times38912$ 생성 결과와 일부 영역을 확대한 모습이다._
