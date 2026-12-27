---
title: "Towards Stabilized and Efficient Diffusion Transformers through Long-Skip-Connections with Spectral Constraints"
seo_title: "Skip-DiT 논문 리뷰: 긴 스킵 연결로 DiT 안정화와 가속하기"
date: 2026-11-25 17:37:27 +0900
permalink: /posts/stabilized-and-efficient-diffusion-transformers/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-transformer, feature-caching, long-skip-connections, spectral-norm]
description: "Skip-DiT는 긴 스킵 연결로 현재 스텝의 얕은 특징과 저장된 깊은 특징을 결합한다. 야코비안 분석의 가정과 이미지·비디오 실험에서 나타난 가속률과 출력 유사도의 관계를 살펴본다."
related: [dit, deepcache]
paper:
  authors: "Guanjie Chen, Xinyu Zhao, Yucheng Zhou, Xiaoye Qu, Tianlong Chen, Yu Cheng"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["Shanghai Jiao Tong University", "Shanghai AI Laboratory", "The University of North Carolina at Chapel Hill", "University of Macau", "Huazhong University of Science and Technology", "The Chinese University of Hong Kong"]
  code: "https://github.com/OpenSparseLLMs/Skip-DiT"
---

## 파라미터 섭동과 캐시가 드러낸 DiT 특징의 민감도

확산 트랜스포머(diffusion transformer, DiT)의 중간 특징을 여러 디노이징 스텝에서 재사용하면 블록 계산을 줄일 수 있다. 저장한 특징이 현재 스텝에서 계산할 특징과 크게 다르면 그 차이는 뒤쪽 블록과 이후 디노이징 스텝에 전달될 수 있다. Skip-DiT는 얕은 블록과 깊은 블록을 긴 스킵 연결(long skip connection, LSC)로 잇고, 캐시 스텝마다 현재 입력에서 계산한 얕은 특징과 저장해 둔 깊은 특징을 마지막 블록에 전달한다.

U-Net 계열의 [DeepCache](/posts/deepcache/)와 Faster Diffusion은 시간적으로 가까운 특징을 재사용한다. DiT에서도 FORA처럼 이전 스텝의 특징으로 계산을 줄이거나 AdaCache와 TeaCache처럼 입력에 따라 캐시 시점을 조절할 수 있다. 같은 간격으로 캐시해도 특징이 변하는 정도는 샘플마다 다르다. 저자들은 이 편차가 캐시 간격을 늘릴 때 문제가 된다고 보고, 네트워크 안에서 특징을 전달하는 경로를 살폈다.

파라미터 섭동(perturbation) 실험에서는 모델 $f$에 같은 입력 $x$를 주고 파라미터만 바꾼다. 원래 파라미터는 $\theta\in\mathbb R^d$, 무작위 섭동 방향은 $\delta,\eta\in\mathbb R^d$다. 두 방향의 노름을 $\|\delta\|=\|\eta\|=\epsilon\|\theta\|$로 맞춘다. 정규화 계수는 $0<\epsilon<1$이며, 실수 계수 $\alpha,\beta$를 바꿔 $\theta'=\theta+\alpha\delta+\beta\eta$를 만든다. 식 (3)은 원래 출력과 섭동 후 출력의 코사인 유사도(cosine similarity)를 측정한다.

$$
L(\alpha,\beta)=\operatorname{CosineSimilarity}\bigl(f(x;\theta),f(x;\theta')\bigr)
$$

그림 2의 위쪽은 클래스 조건 이미지 생성에 쓰인 DiT-XL, 아래쪽은 텍스트 조건 비디오 생성에 쓰인 Latte다. 섭동 정규화 계수 $\epsilon$은 각각 $10^{-3}$과 $2\times10^{-2}$다. 같은 백본을 나타내는 좌우 패널을 비교하면, 두 과제 모두 LSC를 넣은 모델이 표시된 섭동 범위에서 대체로 높은 유사도를 유지한다.

![DiT-XL과 Latte에서 LSC 유무에 따른 파라미터 섭동 유사도 지형](/assets/img/posts/stabilized-and-efficient-diffusion-transformers/figure2.png){: w="700" }
_그림 2. 왼쪽은 LSC를 추가한 모델, 오른쪽은 기본 모델이다._

별도의 캐시 실험에서는 파라미터를 유지하고 중간 특징을 캐시 값으로 바꾼다. 저자들은 디노이징 시점마다 전체 계산과 캐시 계산의 블록 출력 사이에서 코사인 유사도를 측정했다. DiT-XL과 Latte에서 Skip-DiT는 기본 모델에 캐시를 적용했을 때보다 전반적으로 높은 유사도와 작은 샘플 간 편차를 보였다. 논문은 파라미터 섭동과 캐시 재사용에 대한 기본 DiT의 민감도를 동적 특징 불안정성(dynamic feature instability, DFI)이라 부르고, 야코비안의 스펙트럴 노름(spectral norm)이 커지면 섭동이 증폭될 수 있다고 설명한다.

![DiT-XL과 Latte에서 캐시 사용 전후 특징 유사도의 평균과 표준편차](/assets/img/posts/stabilized-and-efficient-diffusion-transformers/figure3.png){: w="700" }
_그림 3. 왼쪽은 DiT-XL, 오른쪽은 Latte다. 전체 계산과 캐시 계산의 특징 유사도를 시점별 평균과 샘플 간 표준편차로 표시했다._

## 얕은 특징을 이어 붙여 깊은 블록의 입력을 만든다

$L$개 DiT 블록에서 $x'_j$를 $j$번째 블록의 출력이라 하자. $i$번째 스킵 분기는 얕은 블록 $i$를 깊은 블록 $l=L+1-i$에 연결한다. 여기서 $i=1,\ldots,\lfloor L/2\rfloor$다. 식 (4)의 $\oplus$는 얕은 특징 $x'_i$와 깊은 블록 직전의 특징 $x'_{l-1}$을 이어 붙이는 연산(concatenation)이다. 합친 특징에 층 정규화(layer normalization)를 적용하고, 완전연결층으로 기존 DiT 블록의 입력 차원에 맞춰 $x_l$을 만든다.

$$
x_l
=\mathcal F^i_{\mathrm{skip}}(x'_i,x'_{l-1})
=\operatorname{Linear}\bigl(\operatorname{Norm}(x'_i\oplus x'_{l-1})\bigr)
$$

가장 바깥쪽 분기는 첫 블록과 마지막 블록을 잇는다. 중간 블록의 계산을 생략하는 스텝에도 이 경로를 통해 현재 입력의 얕은 특징을 마지막 블록까지 전달할 수 있다.

![기본 DiT에 긴 스킵 연결을 추가한 구조와 캐시에서 건너뛰는 경로](/assets/img/posts/stabilized-and-efficient-diffusion-transformers/figure1.png){: w="800" }
_그림 1. 가운데 도식의 점선은 캐시 스텝에서 생략할 수 있는 블록 경로를 나타낸다._

Hunyuan-DiT와 U-DiT에도 LSC가 쓰인다. 논문이 비교하는 U-DiT는 토큰과 특징을 다운샘플링해 연산 복잡도를 줄인다. Skip-DiT는 기존 블록 구조와 블록 입력 차원을 유지하므로, 사전학습된 Latte에 연결을 추가하고 이어서 학습할 수 있다.

## 블록 야코비안의 수축과 재사용 오차의 상계

정리 1은 동일한 트랜스포머 블록 $L$개로 이루어진 이상적인 디노이징 모델 $M$에서 출발한다. 식 (5)는 각 블록 $\mathcal T_l$의 입력 특징 $h$에 대한 야코비안의 최대 특잇값이 $\gamma_l<1$이라는 가정이다. 이 값은 작은 입력 섭동의 국소적인 증폭률을 제한한다. 순차 경로의 상계를 구하는 데에는 블록별 노름이 공통값 $0<\gamma<1$로 제한된다는 조건을 쓴다. 연쇄법칙과 노름의 곱 부등식을 적용하면 전체 입력 야코비안의 노름은 $\gamma^L$ 이하이다. 식 (6)처럼 등호가 성립하려면 각 블록의 최대 특잇값을 실현하는 방향이 연쇄적으로 맞아야 한다.

정리 1은 $L/2<l\le L$에서 뒤쪽 블록의 변환 $\mathcal T(h_l)$에 $1-\alpha$를, 앞쪽 특징 $h_{L-l}$에 $\alpha$를 곱해 더하는 이상화된 결합을 사용한다. 여기서 $0<\alpha<1$이며, 섭동 실험의 $\alpha$와 별개다. 증명은 두 경로의 미분에 삼각부등식을 적용하고, 앞쪽 특징의 미분에 $\gamma^{2l-L}$이라는 상계를 사용한다. 이 상계를 받아들이면 $0<\gamma<1$과 $2l-L>1$에서 $(1-\alpha)\gamma+\alpha\gamma^{2l-L}$가 $\gamma$보다 작다. 지수가 1이면 이 식의 값은 $\gamma$다.

논문은 이 계산을 바탕으로 식 (7)에서 Skip-DiT의 전체 야코비안 노름이 기본 DiT보다 작다고 결론 내린다. 상계 비교로 그 순서를 보이려면 스킵 경로의 상계보다 큰 기본 DiT 노름의 하계가 추가로 필요하다. 기본 DiT의 실제 노름도 $\gamma^L$보다 작을 수 있기 때문이다. 증명에 등장하는 $\partial h_{L-l}/\partial h_l$의 상계에도 순방향 블록의 수축률 외에 추가 근거가 필요하다. 실제 Skip-DiT를 분석하려면 두 경로의 미분을 공통 입력에서 추적하고, 식 (4)의 정규화와 선형층이 결합의 야코비안에 미치는 영향도 포함해야 한다. 학습 수렴 속도는 ImageNet 실험에서 별도로 비교한다.

정리 2에서 저자들은 같은 허용 오차 $\epsilon_{\max}$에서 Skip-DiT의 최대 재사용 간격이 기본 DiT보다 엄격히 길다고 결론 내린다. 증명은 연속 시점에서 재사용 특징의 차이를 $\|h_{t+1}-h_t\|$로 두고, 이를 재귀 부등식으로 제한한다. 오차 인덱스를 $j$로 쓰면 $\epsilon_{j+1}\le\lambda\epsilon_j+\delta$다. 여기서 $\lambda=\operatorname{Lip}(M)$은 모델 $M$의 립시츠 상수(Lipschitz constant)이고, $\delta$는 스텝당 추가 섭동의 상계다.

초기 오차를 $\epsilon_0=0$으로 두고 재귀식을 전개하면, 각 스텝에서 추가된 섭동에 이후 스텝을 거칠 때마다 $\lambda$가 한 번씩 곱해진다.

$$
\epsilon_m\le\delta\sum_{j=0}^{m-1}\lambda^j.
$$

$\lambda\ne1$이면 우변은 식 (8)의 $\delta(\lambda^m-1)/(\lambda-1)$이고, $\lambda=1$이면 $m\delta$다. Skip-DiT의 $\lambda$와 $\delta$가 모두 작다는 조건에서 같은 재사용 횟수의 오차 상계도 작아진다. 이 비교를 적용하려면 관심 입력 범위에 걸쳐 립시츠 상수를 제한할 수 있어야 하며, 스텝당 섭동의 상계도 따로 뒷받침해야 한다. 상계를 기준으로 간격을 정할 때 허용되는 범위는 오차 상계가 $\epsilon_{\max}$ 미만인 정수 간격이다. 두 상계가 처음으로 같은 정수 간격에서 $\epsilon_{\max}$ 이상이 되면, 이 계산으로 보장되는 최대 간격은 같다.

## 캐시 스텝에서는 첫 블록과 마지막 블록을 실행한다

알고리즘 1은 전체 계산 시점에 블록 $L-1$의 출력을 저장한다. 캐시 시점에는 현재 입력으로 첫 블록을 다시 계산하고, 저장해 둔 특징을 식 (4)의 첫 번째 스킵 분기에 함께 넘긴다. 블록 계산 경로를 풀어 쓰면 다음과 같다.

```text
first ← 현재 입력을 블록 1에 전달한 출력

if 전체 계산 시점:
    cache ← first에서 중간 스킵 결합을 포함해 블록 L−1까지 계산한 출력

last_input ← 첫 번째 스킵 분기에서 first와 cache를 결합한 결과
block_output ← last_input을 블록 L에 전달한 출력
```

캐시 간격 $N$은 한 번의 전체 계산 뒤 최대 $N-1$회의 재사용을 허용한다. 실험 표의 $n$은 이 간격을 가리킨다. 저자들은 과거 예측 오차를 평균해 시점별 기록 $\mathcal R$을 미리 만든다. 재사용 시점 $t-k$마다 $\mathcal R(t-k)$를 누적하고, 다음 시점 $t-k-1$이 특징 변화 분석으로 정한 중단 구간 $\mathcal P$에 속하거나 누적값이 임계값을 넘으면 누적값을 0으로 되돌린 뒤 재사용을 중단한다.

## Latte의 디노이징 구간별 캐시 충실도

LSC를 넣은 Latte에서도 디노이징 초반에는 같은 블록의 특징이 시점에 따라 크게 변했다. 저자들은 총 1,000개 시점에서 캐시를 허용하는 범위를 바꿔 그 영향을 비교했다.

![LSC를 넣은 Latte에서 시점과 블록에 따른 특징 변화](/assets/img/posts/stabilized-and-efficient-diffusion-transformers/figure5.png){: w="700" }
_그림 5. 같은 블록의 특징을 디노이징 시점 사이에서 비교한 히트맵이다._

표 5의 VBench는 생성 품질을 여러 측면에서 평가한다. 캐시를 끈 출력과의 유사도는 최대 신호대잡음비(PSNR), 지각 특징 거리(LPIPS), 구조적 유사도(SSIM)로 비교한다.

| 캐시 허용 시점 | VBench (%) ↑ | PSNR ↑ | LPIPS ↓ | SSIM ↑ |
|---|---:|---:|---:|---:|
| 700 → 50 | 75.51 | 29.52 | 0.06 | 0.89 |
| 950 → 300 | 75.48 | 20.58 | 0.23 | 0.73 |
| 800 → 50 | 75.36 | 26.02 | 0.10 | 0.84 |
| 900 → 50 | 75.24 | 22.13 | 0.19 | 0.76 |

처리량이 같은 $700\to50$과 $950\to300$은 VBench가 비슷했고, 후기 구간인 $700\to50$이 무캐시 출력과의 유사도에서 앞섰다. 종료점이 50인 세 설정에서는 캐시 허용 범위가 디노이징 초반으로 넓어질수록 PSNR과 SSIM이 낮아지고 LPIPS가 높아졌다.

## ImageNet에서 앞당겨진 FID 도달 시점

저자들은 $256\times256$ ImageNet에서 기본 DiT-XL과 LSC를 추가한 모델을 같은 설정으로 처음부터 학습했다. 분류기 없는 가이던스(classifier-free guidance)를 적용하지 않은 조건(`cfg=1`)에서 생성 이미지 5만 장으로 프레셰 인셉션 거리(Fréchet Inception Distance, FID)를 평가했다. Skip-DiT는 160만 학습 스텝에서 FID 9.07을 기록했고, 기본 DiT-XL은 700만 스텝에서 9.49를 기록했다. 논문이 제시한 약 $4.4\times$는 이 두 학습 스텝 수의 비율이다.

![ImageNet에서 Skip-DiT와 DiT-XL의 학습 스텝별 FID-50K](/assets/img/posts/stabilized-and-efficient-diffusion-transformers/figure4.png){: w="700" }
_그림 4. 동일한 평가 설정에서 측정한 두 모델의 학습 스텝별 FID-50K다._

추론 비교에는 290만 스텝까지 학습한 Skip-DiT를 사용했다. 표 4의 가속률은 H100 한 장, 샘플 배치 크기 8에서 각 백본의 무캐시 실행을 기준으로 측정했다.

| 모델과 캐시 | FID ↓ | sFID ↓ | IS ↑ | 가속률 |
|---|---:|---:|---:|---:|
| DiT-XL, 캐시 없음 | 2.30 | 4.71 | 276.26 | 1.00× |
| DiT-XL, FORA | 2.45 | 5.44 | 265.94 | 1.57× |
| Skip-DiT, 캐시 없음 | 2.29 | 4.58 | 281.81 | 1.00× |
| Skip-DiT, $n=2$ | 2.31 | 4.76 | 277.51 | 1.46× |
| Skip-DiT, $n=3$ | 2.40 | 4.98 | 272.05 | 1.73× |
| Skip-DiT, $n=4$ | 2.54 | 5.31 | 267.34 | 1.93× |

$n=3$은 FORA보다 높은 가속률을 보이면서 FID와 sFID도 낮았다. $n=4$에서는 가속률이 더 높아졌고, FID는 FORA보다 높아졌다.

## 클래스 조건 비디오의 데이터셋별 FVD와 FID

저자들은 클래스 조건 생성에 쓰는 Latte 기반 Skip-DiT를 FaceForensics, SkyTimelapse, UCF101, Taichi-HD에서 각각 처음부터 학습했다. 영상은 16프레임 클립으로 잘라 각 프레임을 $256\times256$으로 맞췄다. 표 1에서 UCF101에는 50스텝 DDIM을, 나머지 데이터셋에는 250스텝 DDPM을 사용했다. 각 데이터셋 열은 프레셰 비디오 거리(Fréchet Video Distance, FVD)와 FID 순서이며, 둘 다 낮을수록 좋다. 지연시간은 A100 한 장에서 측정했고, 가속률은 각 백본의 무캐시 지연시간을 기준으로 계산했다.

| 모델과 캐시 | UCF101 FVD / FID | FaceForensics FVD / FID | SkyTimelapse FVD / FID | Taichi-HD FVD / FID | 지연시간 (초) | 가속률 |
|---|---:|---:|---:|---:|---:|---:|
| Latte, 캐시 없음 | 155.22 / 22.97 | 28.88 / 5.36 | 49.46 / 11.51 | 166.84 / 11.57 | 9.90 | 1.00× |
| Latte, Δ-DiT | 161.62 / 25.33 | 25.80 / 4.46 | 51.70 / 11.67 | 188.39 / 12.09 | 8.09 | 1.22× |
| Skip-DiT, 캐시 없음 | 141.30 / 23.78 | 20.62 / 4.32 | 49.21 / 11.92 | 163.03 / 13.55 | 10.02 | 1.00× |
| Skip-DiT, $n=2$ | 141.42 / 21.46 | 23.55 / 4.49 | 51.13 / 12.66 | 167.54 / 13.89 | 6.40 | 1.56× |
| Skip-DiT, $n=6$ | 151.77 / 18.78 | 42.41 / 6.42 | 68.96 / 15.16 | 208.04 / 15.78 | 4.12 | 2.43× |

캐시를 끈 상태에서 Skip-DiT는 네 데이터셋 모두 Latte보다 FVD가 낮았고, FID는 FaceForensics에서 더 낮았다. 캐시를 켜면 Skip-DiT의 $n=2$ 설정은 Latte에 Δ-DiT를 적용한 것보다 지연시간이 짧고 네 데이터셋 모두에서 FVD가 낮았다. FID는 UCF101에서 Skip-DiT가 앞섰고, 나머지 세 데이터셋에서는 Δ-DiT가 앞섰다.

Skip-DiT에서 간격을 $n=6$까지 늘리면 지연시간은 4.12초로 줄었다. 이때 무캐시 Skip-DiT에 비해 UCF101의 FID는 낮아지고 FVD는 높아졌다. 나머지 세 데이터셋에서는 두 거리 지표가 모두 높아졌다.

## Latte 텍스트 조건 영상의 지연시간과 출력 유사도

텍스트 조건 비디오용 Skip-DiT는 사전학습된 Latte에서 시작했다. 저자들은 Vimeo에서 뽑은 약 33만 개의 텍스트·영상 쌍을 사용해 $512\times512$, 16프레임 조건으로 학습했다. 먼저 H100 8장에서 무작위 초기화한 LSC만 하루 동안 학습했다. 이어 전체 파라미터를 학습하자 이틀 이내에 생성 능력이 회복됐고, 저자들은 사흘을 더 학습해 기본 Latte에 가까운 결과를 얻었다고 보고했다.

표 2는 VBench 프롬프트로 생성한 영상의 평가 결과다. PSNR·LPIPS·SSIM의 비교 기준은 각 백본의 무캐시 출력이다. FLOPs와 지연시간은 A100 한 장에서 평가했고, 가속률은 모델별 무캐시 지연시간을 기준으로 계산했다.

| 모델과 캐시 | VBench (%) ↑ | PSNR ↑ | LPIPS ↓ | SSIM ↑ | FLOPs (T) | 지연시간 (초) | 가속률 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Latte, 캐시 없음 | 76.14 | — | — | — | 1587.25 | 27.11 | 1.00× |
| Latte, TeaCache | 76.03 | 23.05 | 0.17 | 0.80 | 862.52 | 15.75 | 1.72× |
| Skip-DiT, 캐시 없음 | 75.60 | — | — | — | 1648.13 | 28.72 | 1.00× |
| Skip-DiT, $700\to50$, $n=3$ | 75.26 | 27.46 | 0.09 | 0.85 | 974.80 | 16.67 | 1.72× |
| Skip-DiT, $700\to50$, $n=4$ | 74.73 | 25.97 | 0.13 | 0.81 | 882.98 | 15.12 | 1.90× |
| Skip-DiT, $800\to50$, $n=4$ | 74.43 | 22.08 | 0.22 | 0.73 | 760.56 | 13.03 | 2.20× |

TeaCache와 Skip-DiT의 $700\to50$, $n=3$ 설정은 가속률이 1.72×로 같고, 지연시간은 TeaCache가 더 짧다. 같은 구간에서 $n=4$로 늘리면 Skip-DiT의 지연시간이 TeaCache보다 짧아지고, 각자의 무캐시 출력과의 유사도도 세 지표에서 앞선다. 이때 VBench는 TeaCache가 더 높다. $n=4$에서 허용 범위를 $800\to50$까지 넓히면 지연시간은 13.03초로 줄고, 무캐시 출력과의 유사도는 세 지표 모두 TeaCache에 뒤처진다.

저자들은 기존 캐시도 Skip-DiT에 적용했다. 표 2와 표 6의 $\mathrm{PAB}_{235}$에서 각 백본의 무캐시 점수 대비 VBench 하락 폭은 Latte가 2.37%p, Skip-DiT가 1.81%p다. Skip-DiT는 PSNR과 SSIM에서도 앞섰고, LPIPS는 Latte의 0.27에서 Skip-DiT의 0.29로 높아졌다.

## Hunyuan-DiT의 기존 스킵 연결을 재사용한 캐시

저자들은 Hunyuan-DiT에 이미 있는 LSC에 캐시 경로를 적용했다. MS-COCO 검증 세트의 프롬프트로 이미지 3만 장을 생성해 제로샷(zero-shot) FID를 평가했다. 표 3의 지연시간과 가속률은 A100 한 장에서 측정했다.

| Hunyuan-DiT 캐시 설정 | FID ↓ | CLIP ↑ | PSNR ↑ | LPIPS ↓ | SSIM ↑ | 지연시간 (초) | 가속률 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 캐시 없음 | 32.64 | 30.51 | — | — | — | 18.69 | 1.00× |
| FORA | 31.21 | 30.53 | 19.58 | 0.14 | 0.75 | 13.20 | 1.42× |
| Skip-DiT 캐시, $n=2$ | 31.30 | 30.52 | 22.09 | 0.10 | 0.84 | 12.76 | 1.46× |
| Skip-DiT 캐시, $n=5$ | 28.37 | 30.56 | 19.94 | 0.14 | 0.76 | 9.51 | 1.96× |
| Skip-DiT 캐시, $n=6$ | 27.21 | 30.71 | 19.18 | 0.18 | 0.70 | 8.96 | 2.09× |

$n=6$의 지연시간은 8.96초로 가장 짧았고, 무캐시 기준보다 FID가 낮고 CLIP 점수가 높았다. 저자들은 제로샷 평가와 평가 전 $1024\to256$ 리사이즈를 FID 변동 요인으로 들고, CLIP 점수 차이도 평가에서 나타나는 변동 범위 안에 있다고 설명한다. 무캐시 출력과의 비교에서는 $n=6$이 $n=2$와 FORA에 세 유사도 지표 모두 뒤처졌다.
