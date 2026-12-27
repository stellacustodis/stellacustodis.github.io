---
title: "SANA-Video: Efficient Video Generation with Block Linear Diffusion Transformer"
seo_title: "SANA-Video 논문 리뷰: 선형 어텐션으로 줄인 영상 생성 비용"
date: 2026-12-27 10:00:00 +0900
permalink: /posts/sana-video-efficient-video-generation-with-block/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-generation, diffusion, linear-attention, autoregressive, quantization]
description: "선형 어텐션의 누적합 성질로 고정 크기 KV 캐시를 만들고 고압축 영상 VAE를 결합한 2B 영상 확산 모델 SANA-Video의 구조와 학습, 속도·품질 측정 조건을 정리한다."
related: [sana-efficient-high-resolution-text-to-image-syn, self-forcing-bridging-the-train-test-gap-in-auto, from-slow-bidirectional-to-fast-autoregressive-v, roformer-enhanced-transformer-with-rotary-positi]
paper:
  authors: "Junsong Chen, Yuyang Zhao, Jincheng Yu, Ruihang Chu, Junyu Chen, Shuai Yang, Xianbang Wang, Yicheng Pan, Daquan Zhou, Huan Ling, Haozhe Liu, Hongwei Yi, Hao Zhang, Muyang Li, Yukang Chen, Han Cai, Sanja Fidler, Ping Luo, Song Han, Enze Xie"
  venue: "ICLR 2026"
  presentation: "Oral"
  institutions: ["NVIDIA", "The University of Hong Kong", "MIT", "Tsinghua University", "Peking University", "KAUST"]
  notable_authors: ["Sanja Fidler", "Song Han"]
  url: "https://nvlabs.github.io/Sana/Video"
  arxiv: "https://arxiv.org/abs/2509.24695"
---

SANA-Video는 텍스트나 이미지 조건을 받아 최대 720×1280 해상도, 분 단위 길이의 영상을 만드는 2B 규모의 확산 모델이다. 이미지 생성 모델 [SANA](/posts/sana-efficient-high-resolution-text-to-image-syn/)의 선형 어텐션(linear attention) 블록을 영상으로 확장해 어텐션 비용을 토큰 수에 비례하는 수준으로 낮추고, 같은 연산의 누적합 성질을 이용해 긴 영상용 KV 캐시를 고정 크기로 만든다. 논문은 H100에서 5초 720p 영상을 36초에 생성하고, H100 64장으로 약 12일간 학습했다고 보고한다.

## 5초 720p에 75,000 토큰, 길이를 늘리면 커지는 KV 캐시

영상 생성은 토큰 수가 많다. 논문에 따르면 Wan 14B로 5초 길이의 720p 영상 하나를 만들 때 75,000개가 넘는 토큰을 처리하며, H100에서 32분이 걸린다. 일반 셀프 어텐션의 계산량은 토큰 수 $N$에 대해 $O(N^2)$이므로 해상도와 길이를 함께 늘리기 어렵다.

10초를 넘는 영상에서는 전체 시퀀스를 한 번에 처리하는 구조도 걸림돌이 된다. 이를 피하는 방법이 블록 단위 자기회귀 확산이다. 영상을 블록 $x_1,\ldots,x_N$으로 나누고(이 식에서만 $N$은 블록 수다) 연쇄 법칙으로 분해한 뒤, 각 조건부 분포를 확산 모델로 근사한다.

$$
p(x_{1:N})=\prod_{i=1}^{N}p(x_i\mid x_{j<i})
$$

새 블록이 이전 블록을 참조하려면 key와 value를 캐시에 보관해야 한다. 일반 어텐션에서는 이 캐시와 토큰당 계산량이 문맥 길이에 비례해 커진다. 논문은 MAGI-1, SkyReels-V2, [Self-Forcing](/posts/self-forcing-bridging-the-train-test-gap-in-auto/) 같은 방법이 긴 영상에서 어텐션 창을 지역 범위로 제한해 비용을 고정하는 대신 전역 문맥을 잃는다고 지적한다. SANA-Video의 설계는 어텐션의 $O(N^2)$ 계산과 길이에 비례하는 캐시를 모두 선형 어텐션으로 해결하려는 시도다.

## RoPE는 ReLU 뒤에 적용하고 분모에서는 뺀다

선형 어텐션은 softmax 대신 비음수 커널 $\varphi=\mathrm{ReLU}$를 쓴다. query·key 유사도 행렬을 만들지 않고 $\varphi(K)^{\top}V$를 먼저 계산하면 중간 결과가 $D\times D$ 크기로 고정되고, 토큰 수에 대한 비용은 $O(N)$이 된다. 여기서 $D$는 토큰 차원이고 $Q_i,K_i,V_i\in\mathbb{R}^{1\times D}$는 $i$번째 토큰의 query, key, value다. 전치는 뒤에 나오는 프레임 수 $T$와 구분하기 위해 $\top$로 적는다.

이 구조를 영상에 그대로 쓰면 어텐션이 지나치게 넓게 퍼진다. 논문이 Wan2.1의 softmax 어텐션 맵과 비교한 결과, 위치 정보가 없는 선형 어텐션은 훨씬 조밀하고 지역적인 세부에 덜 집중했다. SANA-Video는 이를 보완하려고 3D RoPE(Rotary Position Embedding)를 넣는데, 적용 순서와 정규화 방식이 문제가 된다.

**적용 순서.** SANA-Video는 $\varphi(\mathrm{RoPE}(x))$가 아니라 $\mathrm{RoPE}(\varphi(x))$를 쓴다. RoPE를 먼저 적용하면 뒤따르는 ReLU가 음수 성분을 0으로 만들면서 RoPE가 넣은 위치 정보까지 걸러 낸다. ReLU를 먼저 적용하면 위치 정보가 내적까지 남으며, 어텐션 맵도 더 희소하고 지역적인 형태가 된다.

**정규화.** ReLU 뒤에 RoPE를 적용하면 출력이 더 이상 비음수라는 보장이 없다. 그 상태로 분모를 계산하면 양수와 음수가 상쇄되어 0에 가까워질 수 있다. 식 (2)는 분자의 RoPE를 유지하고 분모의 RoPE를 제거한다.

$$
O_i=
\frac{\mathrm{RoPE}(\varphi(Q_i))\left(\sum_{j=1}^{N}\mathrm{RoPE}(\varphi(K_j))^{\top}V_j\right)}
{\mathrm{RoPE}(\varphi(Q_i))\left(\sum_{j=1}^{N}\mathrm{RoPE}(\varphi(K_j))^{\top}\right)}
\;\Longrightarrow\;
\frac{\mathrm{RoPE}(\varphi(Q_i))\left(\sum_{j=1}^{N}\mathrm{RoPE}(\varphi(K_j))^{\top}V_j\right)}
{\varphi(Q_i)\left(\sum_{j=1}^{N}\varphi(K_j)^{\top}\right)}
\tag{2}
$$

분자는 위치에 따라 value를 섞는 역할을, 분모는 출력의 크기를 맞추는 역할을 한다. 수정된 분모는 비음수 벡터끼리의 내적을 더한 값이므로 음수가 될 수 없다. 대신 분자와 분모가 서로 다른 유사도를 쓰기 때문에, 분자의 가중치를 분모로 나눈 값의 합이 1이라는 성질은 일반적으로 성립하지 않는다.

구현할 때 확인할 점이 두 가지 있다. 논문의 본문 설명은 분모에서 key와 query 중 하나의 RoPE를 뺀다고 쓰지만, 식 (2)의 오른쪽 분모에는 양쪽 모두 RoPE가 없다. 위의 비음수 논증은 식의 형태일 때 성립한다. 또한 식에서 보장되는 것은 0 이상이라는 조건까지다. $\varphi(Q_i)$와 모든 $\varphi(K_j)$의 활성 차원이 겹치지 않으면 분모가 0이 되므로, 0으로 나누는 경우의 처리는 별도로 확인해야 한다.

![RoPE 적용 순서에 따른 어텐션 맵과 분모 계산 방식에 따른 학습 손실 비교](/assets/img/posts/sana-video-efficient-video-generation-with-block/figure3.jpg){: w="800" }
_그림 3. (a)는 ReLU 뒤에 RoPE를 적용했을 때 어텐션이 지역적으로 모이는 모습을, (b)는 분모에서 RoPE를 뺐을 때 학습이 안정되는 모습을 보여 준다._

## 이미지 모델 SANA에 시간축을 더하는 학습 순서

RoPE만으로 부족한 지역성은 Mix-FFN의 합성곱이 보완한다. SANA의 Mix-FFN은 1×1 합성곱 사이에 공간 방향 3×3 합성곱을 둔다. SANA-Video는 그 끝에 커널 크기 3의 1D 시간축 합성곱을 스킵 연결과 함께 추가한다. 새로 넣은 층은 0으로 초기화하므로 학습 초기에는 사전학습된 이미지 모델의 동작을 거의 건드리지 않는다. 최종 모델은 폭 2240, 깊이 20, FFN 차원 6720, 헤드 20개로 파라미터가 2,056M이다. 3D RoPE를 수용하기 위해 헤드 차원은 SANA의 32에서 112로 키웠다.

![SANA-Video의 블록 단위 자기회귀 학습, 전체 파이프라인, 선형 DiT 모듈](/assets/img/posts/sana-video-efficient-video-generation-with-block/figure2.jpg){: w="700" }
_그림 2. (c)에서 3D RoPE가 ReLU 뒤에 놓이는 위치와 Mix-FFN 끝에 추가된 시간축 합성곱을 확인할 수 있다._

학습은 세 단계로 진행된다.

1. **VAE 적응.** 텍스트-이미지(T2I) 모델을 새 영상용 VAE의 잠재 공간에 맞춘다. 논문은 5~10k 스텝 안에 수렴한다고 보고한다.
2. **영상 사전학습.** 1단계 모델에 시간축 모듈을 더하고 192P 2.5초 같은 저해상도 짧은 영상에서 480P 5초 같은 긴 영상으로 옮겨 간다. 초기에는 많은 데이터로 움직임을 배우고, 이후에는 더 적지만 품질이 높은 데이터로 세부를 다듬는다.
3. **자기회귀 블록 학습.** 5초 모델을 이어서 학습해 긴 영상용 변형인 LongSANA를 만든다.

목적함수는 SNR 샘플러를 쓰는 Rectified Flow의 속도 예측 회귀다. 이미지-영상 변환(I2V)은 첫 프레임의 노이즈를 0으로 두는 방식으로 처리하므로 구조를 바꾸지 않고 T2I, T2V, I2V를 한 모델에서 함께 학습한다.

데이터는 단일 장면 클립으로 자른 뒤 광학 흐름(Unimatch)과 픽셀 차이(VMAF)로 움직임을, DOVER로 미적 품질을, HSV의 S 채널 평균으로 과포화를 걸러 낸다. 소스마다 움직임의 규모가 달라 허용 범위도 소스별로 정한다. 평균 광학 흐름 값은 `Motion score: {값}` 형태로 프롬프트에 붙여 추론 시 움직임의 크기를 조절하는 데도 쓴다. 마지막 SFT에는 사람이 고른 약 5,000개의 영상을 사용한다.

RoPE와 시간축 합성곱을 각각 넣었을 때 학습 손실이 뚜렷하게 낮아졌다. 다만 이 ablation의 근거는 학습 손실 곡선이며, 각 모듈이 VBench 점수를 얼마나 바꾸는지는 논문에서 확인되지 않는다. 선형 어텐션을 일반 어텐션과 비교한 지연 시간 실험에서는 480P에서 2배, 720P에서 4배의 가속을 보고한다.

![3D RoPE, 시간축 합성곱, 어텐션 종류, 타임스텝 샘플링에 대한 ablation](/assets/img/posts/sana-video-efficient-video-generation-with-block/figure6.jpg){: w="800" }
_그림 6. (a)와 (b)는 학습 손실, (c)는 해상도별 지연 시간, (d)는 자기회귀 학습의 타임스텝 샘플링에 따른 생성 결과를 비교한다._

## 지난 토큰 전체를 D×D 누적합으로 접는 캐시

선형 어텐션의 분자와 분모는 모두 토큰별 항의 합이다. 인과적(causal) 설정에서 합의 범위를 $j\le i$로 제한하면 이전 토큰의 기여와 현재 토큰의 기여가 분리된다. 논문의 식 (3)은 표기를 줄이려고 RoPE를 생략한 형태다.

$$
O_i=
\frac{\varphi(Q_i)\left(\sum_{j=1}^{i}\varphi(K_j)^{\top}V_j\right)}
{\varphi(Q_i)\left(\sum_{j=1}^{i}\varphi(K_j)^{\top}\right)}
=
\frac{\varphi(Q_i)\left(\sum_{j=1}^{i-1}S_j+S_i\right)}
{\varphi(Q_i)\left(\sum_{j=1}^{i-1}\varphi(K_j)^{\top}+\varphi(K_i)^{\top}\right)},
\qquad S_j=\varphi(K_j)^{\top}V_j
\tag{3}
$$

$S_j\in\mathbb{R}^{D\times D}$는 $j$번째 토큰의 어텐션 상태다. 새 토큰을 처리할 때 필요한 과거 정보는 $\sum S_j\in\mathbb{R}^{D\times D}$와 $\sum\varphi(K_j)^{\top}\in\mathbb{R}^{D\times 1}$뿐이다. 과거 토큰이 몇 개든 두 누적합의 크기는 변하지 않는다. softmax 어텐션에서는 query와 key의 내적을 지수 함수에 넣은 뒤 query마다 정규화하므로 이처럼 query를 합 밖으로 묶어 낼 수 없다.

| 항목 | Causal Full | Causal Local | Causal Linear |
|---|---:|---:|---:|
| 메모리 | $O(N\times D)$ | $O(W\times D)$ | $O(D^2)$ |
| $N$번째 토큰의 계산 | $O(N\times D)$ | $O(W\times D)$ | $O(D^2)$ |
| 토큰 $N$개의 계산 | $O(N^2\times D)$ | $O(N\times W\times D)$ | $O(N\times D^2)$ |

여기서 $W$는 지역 어텐션의 창 크기다. 선형 방식의 이점은 항상 성립하는 것이 아니라 논문이 전제한 $N>W\gg D$에서 나온다. 토큰 수가 $D$보다 작으면 $D\times D$ 상태가 일반 KV 캐시보다 클 수 있다. 영상은 토큰이 많아 이 조건에 잘 맞는다. 그림 1(c)에서 480×832 영상을 생성할 때 블록 선형 어텐션의 VRAM은 1초부터 65초까지 7.2GB로 일정하다. 반면 causal full attention은 1초 15GB에서 60초 76GB로 늘고 65초에서는 OOM에 이른다.

![SANA-Video 생성 결과와 지연 시간, 영상 길이에 따른 VRAM 비교](/assets/img/posts/sana-video-efficient-video-generation-with-block/figure1.jpg){: w="700" }
_그림 1. (b)는 720×1280×81 영상의 지연 시간을, (c)는 영상이 길어질 때 고정 크기 누적 상태와 일반 KV 캐시의 메모리 차이를 보여 준다. 지연 시간은 디노이징 50스텝 기준이다._

식 (2)와 식 (3)을 합치면 RoPE가 있어도 같은 캐시를 쓸 수 있음을 확인할 수 있다. 분자에 들어가는 $\mathrm{RoPE}(\varphi(K_j))^{\top}V_j$는 토큰 $j$의 값과 위치만으로 정해지므로 그대로 누적된다. $n$번째 블록의 토큰 집합을 $\mathcal{B}_n$이라 하고 블록 안의 토큰이 서로를 모두 참조한다고 두면 다음과 같다.

$$
\begin{aligned}
A_n&=A_{n-1}+\sum_{j\in\mathcal{B}_n}\mathrm{RoPE}(\varphi(K_j))^{\top}V_j, &
b_n&=b_{n-1}+\sum_{j\in\mathcal{B}_n}\varphi(K_j)^{\top},\\
O_i&=\frac{\mathrm{RoPE}(\varphi(Q_i))\,A_n}{\varphi(Q_i)\,b_n}, & i&\in\mathcal{B}_n
\end{aligned}
$$

$A_n$에는 RoPE가 적용된 key가, $b_n$에는 적용되지 않은 key가 들어간다. 같은 key라도 두 버전을 구분해 누적해야 한다. 단일 헤드 기준으로 코드에 옮기면 다음과 같다.

```python
# q, k, v: (n, D)  현재 블록의 토큰 n개
# A_prev: (D, D), b_prev: (D, 1)  이전 블록까지의 누적합. 첫 블록에서는 0
# 분모가 0인 경우의 처리는 생략했다
def block_linear_attention(q, k, v, A_prev, b_prev):
    q_pos, k_pos = relu(q), relu(k)
    q_rot, k_rot = rope(q_pos), rope(k_pos)         # ReLU 다음에 RoPE

    A = A_prev + k_rot.T @ v                        # (D, D)
    b = b_prev + k_pos.T.sum(axis=1, keepdims=True) # (D, 1), RoPE 없음

    numerator = q_rot @ A                           # (n, D)
    denominator = q_pos @ b                         # (n, 1)
    return numerator / denominator, A, b            # A, b는 블록이 완성된 뒤에만 캐시에 저장
```

논문이 말하는 전역 문맥은 모든 과거 토큰이 누적합에 기여한다는 뜻이다. 합산한 뒤에는 토큰별 항이 따로 남지 않으므로, 특정 과거 토큰의 기여만 빼거나 다시 계산하려면 해당 $S_j$를 별도로 보관해야 한다. 고정 메모리는 과거를 $D\times D$ 행렬로 압축한 대가로 얻은 것이라고 해석할 수 있다.

## 블록 경계의 합성곱 캐시와 깨끗한 블록으로 하는 갱신

시간축 합성곱도 인과적으로 동작해야 한다. 블록 하나의 크기는 $T\times HW\times D$이고, 커널 크기 3의 합성곱은 앞뒤 프레임을 한 장씩 참조하므로 블록의 양 끝에서 이웃 블록의 프레임이 필요해진다. SANA-Video는 블록 끝에 $1\times HW\times D$ 크기의 0 토큰을 붙여 다음 블록의 정보가 새지 않게 하고, 블록 앞에는 캐시에 저장해 둔 이전 블록의 마지막 프레임 토큰을 같은 크기로 붙인다.

이렇게 만든 $T+2$ 프레임에 추가 패딩 없이 커널 3을 적용하면 출력은 다시 $T$ 프레임이 된다. 블록의 마지막 프레임은 항상 미래 자리에 0을 받는다. 논문은 이 처리를 학습과 추론에 모두 적용한다. 학습에서만 다음 블록의 실제 프레임을 참조하면 추론 때와 입력 조건이 달라진다.

![일반, 선형, 인과적 선형 어텐션의 계산 구조와 블록 인과 Mix-FFN](/assets/img/posts/sana-video-efficient-video-generation-with-block/figure4.png){: w="800" }
_그림 4. (a)는 누적 상태를 재사용하는 인과적 선형 어텐션을, (b)는 이전 블록의 마지막 토큰과 0 패딩을 붙이는 Mix-FFN의 경계 처리를 나타낸다._

따라서 캐시는 어텐션 상태의 누적합, key의 누적합, 합성곱 캐시 $f$로 구성된다. 앞의 둘은 블록마다 더하고, $f$는 새 블록의 마지막 프레임으로 교체한다. 알고리즘 1의 실행 순서는 다음과 같다. 여기서 `T`는 프레임 수가 아니라 디노이징 스텝 수다.

```python
output, cache = [], [None, None, None]     # 상태 누적합, key 누적합, 합성곱 캐시
for i in range(M):                         # 블록 M개
    x = sample_noise()
    for j in range(T, 0, -1):
        x0_hat = G(x, t[j], cache)         # 디노이징 중에는 캐시를 읽기만 한다
        if j == 1:
            output.append(x0_hat)
            cache = G_kv(x0_hat, 0, cache) # 타임스텝 0으로 다시 통과시켜 갱신
        else:
            x = Psi(x0_hat, sample_noise(), t[j - 1])
```

> 디노이징 중간 스텝에서 계산한 상태를 누적합에 저장하면 안 된다. 알고리즘 1은 블록이 완성된 뒤 $\hat{x}^i_0$를 타임스텝 0으로 한 번 더 통과시켜 캐시를 갱신한다. 중간 상태를 더하면 노이즈가 섞인 항이 이후 모든 블록의 문맥에 남는다.
{: .prompt-warning }

이 순서를 그대로 세면 블록마다 디노이징 $T$회에 캐시 갱신용 모델 호출 1회가 추가된다. 스텝 수를 크게 줄인 모델일수록 이 고정 호출의 비중이 커진다.

## 뒤 블록일수록 큰 노이즈, 5초를 넘는 자기 생성 문맥

LongSANA의 첫 번째 학습 단계는 블록마다 다른 타임스텝을 주되 뒤 블록이 앞 블록보다 큰 타임스텝을 갖게 한다. 임의의 블록 하나를 골라 SNR 샘플러로 타임스텝을 뽑고, 나머지는 단조 증가 조건을 만족하도록 전파 확률(propagated probability)로 샘플링한다. 논문은 두 가지 이점을 든다. 단조 증가 조합은 무작위 타임스텝보다 샘플링 공간이 훨씬 작아 수렴이 빠르고, SNR 샘플러를 적용할 블록을 무작위로 고르므로 모든 블록이 충분한 정보로 학습된다. 그림 6(d)는 무작위 샘플링보다 품질과 블록 간 일관성이 좋다는 정성적 비교를 제시한다.

두 번째 단계는 노출 편향(exposure bias)을 다룬다. 학습에서는 정답 블록이 조건으로 들어가지만 추론에서는 모델이 만든 블록이 들어가므로 오차가 쌓인다. Self-Forcing은 학습 중에도 모델이 생성한 결과를 조건으로 사용해 이 차이를 줄인다. 그러나 일반 어텐션의 VRAM 증가 때문에 지역 창을 쓰고, 자기 생성 길이도 사전학습 모델과 같은 5초로 둔다. LongLive는 1분 영상으로 학습 길이를 늘렸지만 지역 어텐션과 sink를 사용한다.

LongSANA는 고정 크기 캐시를 이용해 LongLive 방식을 전역 어텐션으로 확장하고, 1분처럼 긴 자기 생성 문맥에서 학습한다. 캐시 설계가 추론 메모리뿐 아니라 학습에서 만들 수 있는 조건의 길이에도 영향을 주는 셈이다. 4스텝 LongSANA는 H100에서 1분 길이의 16 FPS 480P 영상을 35초 안에 생성하며, 논문은 이를 27 FPS의 생성 속도로 보고한다.

## 복원 점수가 가장 높지 않은 DCAE-V를 720P에 쓰는 근거

선형 어텐션을 써도 Wan-VAE를 유지한 채 480P에서 720P로 올리면 생성이 2.3배 느려진다. SANA-Video는 720P에서 토큰 수 자체를 줄이기 위해 DCAE를 영상용으로 미세조정한 DCAE-V를 쓴다. 공간 축소 배율 $F=32$, 시간 축소 배율 $T=4$, 잠재 채널 $C=32$이며, 논문 표 3의 압축 비율은 128이다. 이 비율은 $F^2T/C$로 계산한 값과 일치한다.

Wan2.2-5B도 공간 배율 16인 VAE와 배율 2인 패치 임베딩을 조합해 32배 공간 압축을 얻는다. 이때 48채널 잠재가 2×2 패치로 묶여 모델이 예측할 차원은 192가 된다. DCAE-V에서는 32다. 논문은 작은 확산 모델이 192차원을 예측하기 어렵고, 32채널이 사전학습된 T2I 모델의 잠재 채널 수와 같아 적응도 빠르다고 설명한다.

저자들은 교란된 잠재를 잘 복원하는 VAE가 작은 확산 모델에 더 맞는다는 가설을 세운다. 추론 시 확산 모델의 출력은 VAE가 학습한 깨끗한 잠재 분포에서 조금 벗어날 수 있기 때문이다. 이를 확인하기 위해 잠재에 가우시안 노이즈를 더한 $x'_t=x_t+\epsilon z$, $z\sim\mathcal{N}(0,I)$를 복원하는 실험을 했다. 아래는 Panda-70M 샘플 1,000개에서 측정한 PSNR/LPIPS다.

| VAE | 잠재 크기 (C, T, H, W) | $\epsilon=0$ | $\epsilon=0.1$ | $\epsilon=0.2$ |
|---|---|---:|---:|---:|
| Wan2.1-VAE | 16, T/4, H/8, W/8 | 34.41 / 0.01 | 28.61 / 0.06 | 24.25 / 0.16 |
| Wan2.2-VAE | 48, T/4, H/16, W/16 | 35.61 / 0.01 | 30.12 / 0.04 | 25.94 / 0.10 |
| DCAE-V | 32, T/4, H/32, W/32 | 33.25 / 0.03 | 31.91 / 0.04 | 29.34 / 0.05 |

노이즈가 없으면 DCAE-V의 PSNR이 셋 중 가장 낮다. $\epsilon=0.1$에서는 PSNR이 가장 높아지고 LPIPS는 Wan2.2-VAE와 같은 0.04이며, $\epsilon=0.2$에서는 두 지표 모두 가장 좋다. 이 결과는 잠재가 흔들릴 때 DCAE-V의 복원이 덜 나빠진다는 근거다. 실제 확산 모델의 출력 오차가 이 가우시안 노이즈와 얼마나 비슷한지는 별개의 문제다. 압축률이 높은 VAE가 언제나 유리한 것도 아니다. 논문은 480P에서 고압축 VAE가 전체 성능을 제한한다고 보고 Wan-VAE를 사용한다.

## Semantic은 가장 높고 Quality는 뒤지는 VBench 결과

다음은 480×832×81 영상의 T2V 비교다. H100 한 장, BF16, 배치 크기 1에서 각 모델의 기본 추론 스텝 수로 측정했다.

| 모델 | 파라미터 | 지연 시간(초) | Total | Quality | Semantic |
|---|---:|---:|---:|---:|---:|
| MAGI-1 | 4.5B | 435 | 79.18 | 82.04 | 67.74 |
| Step-Video | 30B | 246 | 81.83 | 84.46 | 71.28 |
| CogVideoX1.5 | 5B | 111 | 82.17 | 82.78 | 79.76 |
| SkyReels-V2 | 1.3B | 132 | 82.67 | 84.70 | 74.53 |
| Open-Sora-2.0 | 14B | 465 | 84.34 | 85.4 | 80.12 |
| Wan2.1-14B | 14B | 484 | 83.69 | 85.59 | 76.11 |
| Wan2.1-1.3B | 1.3B | 103 | 83.31 | 85.23 | 75.65 |
| SANA-Video | 2B | 60 | 83.71 | 84.35 | 81.35 |

SANA-Video는 가장 빠르고 Total은 Open-Sora-2.0 다음이다. 항목을 나눠 보면 Semantic은 가장 높지만 Quality는 Wan2.1의 두 모델과 Open-Sora-2.0, SkyReels-V2, Step-Video보다 낮다. Total만 보고 Quality까지 Wan2.1과 같거나 낫다고 읽으면 안 된다.

H100에서 측정한 720×1280×81 비교에서도 같은 양상이 나타난다.

| 모델 | 지연 시간(초) | Total | Quality | Semantic |
|---|---:|---:|---:|---:|
| Wan-2.1-14B | 1897 | 83.73 | 85.77 | 75.58 |
| Wan-2.1-1.3B | 400 | 83.38 | 85.67 | 74.22 |
| Wan-2.2-5B | 116 | 83.28 | 85.03 | 76.28 |
| SANA-Video-2B | 36 | 84.05 | 84.63 | 81.73 |

SANA-Video의 Total과 Semantic은 네 모델 중 가장 높고 Quality는 가장 낮다. 480P I2V에서는 Total 88.02로 Wan2.1-14B의 86.86을 앞서지만 MAGI-1의 89.28과 Step-Video-TI2V의 88.36보다는 낮다. I2V 점수는 96.40으로 비교 모델 중 가장 높고, Quality는 79.65로 Wan2.1-14B의 80.82에 못 미친다.

## 480P 60초와 720P 36초, VAE가 다른 두 속도 수치

SANA-Video의 지연 시간은 480P에서 60초인데, 픽셀이 더 많은 720P에서는 36초다. 두 측정은 VAE가 다르다. 480P는 압축 비율이 16인 Wan-VAE를, 720P는 128인 DCAE-V를 쓴다. 앞에서 본 대로 Wan-VAE를 유지하면 720P가 오히려 더 느리므로, 720P의 속도에는 선형 어텐션과 고압축 VAE의 효과가 함께 들어 있다. 두 값만으로 각 요인의 기여를 나눌 수는 없으며, 어텐션만 바꾼 비교에서 논문이 보고한 가속은 720P 4배다.

비교 대상에 따라 배율도 크게 달라진다. 480P에서 Wan2.1-1.3B의 103초와 SANA-Video의 60초를 비교하면 약 1.7배 빠르다. 720P에서는 400초와 36초로 약 11.1배다. 초록의 16배는 그림 1(b)에서 SkyReels-V2 1.3B의 568초와 SANA-Video의 36초를 비교한 값이다. 본문의 53배는 Wan2.1-14B의 1897초와 36초를 비교한 값이다. 서론은 720p에서 Wan2.1 대비 13배 이상이라고 적지만 모델 크기를 밝히지 않으며, 1.3B의 측정값으로 계산한 배율과는 맞지 않는다. 배율을 인용할 때는 비교 모델과 해상도, 지연 시간을 함께 밝히는 편이 안전하다.

RTX 5090 배포에는 SVDQuant 기반 NVFP4 4비트 양자화를 쓴다. 정밀도를 낮출 층은 다음과 같이 나눈다.

| NVFP4로 양자화 | 높은 정밀도 유지 |
|---|---|
| 셀프 어텐션의 QKV·출력 투영 | 정규화 층 |
| 크로스 어텐션의 query·출력 투영 | 크로스 어텐션의 key·value 투영 |
| FFN의 1×1 합성곱 | 시간축 합성곱 |

논문은 오른쪽 층을 남긴 이유로 의미 품질의 보존과 오차 누적 방지를 든다. 디노이징 50스텝 기준으로 480×832×81 영상의 생성 시간은 120초에서 50초로, 720×1280×81 영상은 71초에서 29초로 줄어 두 해상도 모두 2.4배 빨라졌다. 저자들은 품질이 BF16과 구별되지 않는다고 쓰지만, 이를 뒷받침하는 정량 점수는 논문에서 확인되지 않는다.

학습 비용은 H100 64장으로 약 12일이며, 논문은 이를 MovieGen의 1%, Open-Sora의 10% 수준으로 비교한다. 비용을 낮춘 요인으로는 사전학습된 T2I 모델, 데이터 필터링, 학습 전략을 꼽는다. 이미 학습된 SANA 모델에서 출발한 수치이고 DCAE-V 미세조정과 LongSANA 추가 학습이 12일에 포함되는지도 명시되어 있지 않으므로, 처음부터 재현하는 데 드는 총비용으로 보기는 어렵다.

## 1분 영상에서 아직 수치로 확인되지 않은 부분

긴 영상 생성에서 분명한 근거가 있는 쪽은 비용이다. 누적 상태의 크기가 고정된다는 점은 식 (3)에서 바로 나오고, 메모리 측정도 이를 뒷받침한다. 품질의 근거는 이보다 제한적이다. 자기회귀 방법끼리 비교한 VBench 결과는 다음과 같다.

| 모델 | Total | Quality | Semantic |
|---|---:|---:|---:|
| CausVid | 81.20 | 84.05 | 69.80 |
| SkyReels-V2 | 82.67 | 84.70 | 74.53 |
| Self-Forcing | 84.31 | 85.07 | 81.28 |
| SANA-Video | 83.70 | 84.43 | 80.78 |

SANA-Video는 Total에서 CausVid와 SkyReels-V2를 앞서지만 세 항목 모두 Self-Forcing보다 낮다. 논문은 Self-Forcing과 비슷한 성능이라고 평가한다. 이 비교에 쓴 영상 길이는 논문에 명시되어 있지 않고, SkyReels-V2의 세 점수는 앞의 480×832×81 비교표에 실린 값과 같다. 따라서 이 표의 점수를 1분 영상의 품질로 읽을 수는 없다. 1분 생성 결과는 북극여우 영상의 프레임으로 제시된다.

전역 문맥의 효과도 따로 분리되어 있지 않다. 같은 모델에서 지역 창과 전역 누적 상태를 바꾸거나, 자기 생성 길이를 5초와 1분으로 달리해 장기 일관성을 측정한 정량 비교는 논문에서 확인되지 않는다. 고정 크기 상태가 오래된 장면의 세부를 얼마나 보존하는지, 1분보다 긴 생성에서 오차가 어떻게 쌓이는지도 추가 검증이 필요하다. 로봇, 자율주행, Minecraft 데이터로 미세조정한 월드 모델 응용 역시 생성 예시로 제시되어 있어 해당 과제에서의 성능을 판단할 근거로는 부족하다.
