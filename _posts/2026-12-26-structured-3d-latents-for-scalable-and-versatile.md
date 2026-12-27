---
title: "Structured 3D Latents for Scalable and Versatile 3D Generation"
seo_title: "TRELLIS 논문 리뷰: 구조화된 잠재로 만드는 3D 에셋"
date: 2026-12-26 09:00:00 +0900
permalink: /posts/structured-3d-latents-for-scalable-and-versatile/
categories:
  - AI
  - Paper Review
tags: [paper-review, 3d-generation, rectified-flow, latent-representation, gaussian-splatting]
description: "활성 복셀에 국소 잠재를 붙인 SLAT 표현과 2단계 정류 흐름 트랜스포머로 3D 에셋을 생성하고, 같은 잠재를 3D 가우시안·방사장·메시로 디코딩하는 TRELLIS를 정리한다."
related: [native-and-compact-structured-latents-for-3d-gen, 3d-gaussian-splatting-for-real-time-radiance-fie, rectified-flow, flow-matching, dinov2-learning-robust-visual-features-without-s, dit, xcube-large-scale-3d-generative-modeling-using-s]
paper:
  authors: "Jianfeng Xiang, Zelong Lv, Sicheng Xu, Yu Deng, Ruicheng Wang, Bowen Zhang, Dong Chen, Xin Tong, Jiaolong Yang"
  venue: "CVPR 2025"
  presentation: "Highlight"
  institutions: ["Tsinghua University", "University of Science and Technology of China", "Microsoft Research"]
  url: "https://trellis3d.github.io"
---

TRELLIS는 텍스트나 이미지 프롬프트를 조건으로 3D 에셋을 생성하고, 같은 잠재 표현을 3D 가우시안(3D Gaussian), 방사장(Radiance Field), 메시로 각각 디코딩하는 모델이다. 중심에는 물체 표면과 만나는 복셀에만 국소 잠재 벡터를 붙인 SLAT(Structured LATent)가 있다. 생성은 복셀의 위치를 먼저 정하고 그 위치에 놓일 잠재를 나중에 만드는 두 단계로 나뉘며, 두 단계 모두 정류 흐름(rectified flow) 트랜스포머를 쓴다.

## 표현 형식마다 갈라진 3D 생성과 공용 잠재 공간

2D 이미지 생성은 하나의 잠재 공간에서 생성 모델을 학습하는 방식으로 수렴했지만 3D에는 그런 공통 기반이 없었다. 논문은 그 원인을 표현 형식의 분화에서 찾는다.

- 메시나 음함수장(implicit field) 기반 모델은 형상을 잘 다루지만 세밀한 외관 표현이 약하다. 형상만 생성하는 방법은 텍스처 단계를 따로 두는 경우가 많다.
- 방사장이나 3D 가우시안 기반 모델은 외관 렌더링에 강하지만 그럴듯한 형상을 추출하기 어렵다.
- 2D 확산 모델로 다시점 이미지를 만든 뒤 3D로 복원하는 방법은 시점 사이의 불일치가 형상 품질을 떨어뜨린다.
- 형상과 외관을 함께 잠재 프리미티브로 인코딩한 3DTopia-XL은 3D 데이터를 특정 표현에 미리 맞추는 사전 피팅(pre-fitting)이 필요하며, 논문은 이 과정이 비싸고 손실이 있다고 지적한다.

정형·비정형이 섞인 표현들은 하나의 네트워크 구조로 처리하기도 까다롭다. TRELLIS는 특정 출력 형식을 생성 대상으로 삼지 않고, 여러 형식으로 디코딩할 수 있는 잠재를 생성 대상으로 삼는다. 이를 위해 희소한 3D 구조를 잠재에 명시적으로 넣고, 세부 정보는 사전학습된 비전 모델 [DINOv2](/posts/dinov2-learning-robust-visual-features-without-s/)의 특징에서 가져온다.

## 활성 복셀에 국소 잠재를 붙인 SLAT

3D 에셋 $\mathcal{O}$의 구조화된 잠재는 다음과 같이 정의된다.

$$
\boldsymbol{z} = \{(\boldsymbol{z}_i, \boldsymbol{p}_i)\}_{i=1}^{L}, \quad \boldsymbol{z}_i \in \mathbb{R}^C, \ \boldsymbol{p}_i \in \{0, 1, \ldots, N-1\}^3 \tag{1}
$$

$\boldsymbol{p}_i$는 물체 표면과 교차하는 활성 복셀(active voxel)의 격자 인덱스이고, $\boldsymbol{z}_i$는 그 복셀에 붙은 $C$차원 잠재다. $N$은 격자 한 변의 길이, $L$은 활성 복셀의 수다.

두 성분은 맡는 정보가 다르다. $\boldsymbol{p}_i$의 집합은 거친 윤곽을 정하고 $\boldsymbol{z}_i$는 그 주변의 세부 형상과 외관을 담는다. $\boldsymbol{p}_i$가 없으면 잠재가 공간의 어디를 설명하는지 알 수 없고, $\boldsymbol{z}_i$가 없으면 점유 여부만 남는다.

해상도를 높일 수 있는 근거는 희소성이다. 기본값 $N=64$에서 활성 복셀은 평균 20K개로 전체 칸 수 $N^3$보다 훨씬 적다. 토큰 수가 $N^3$이 아닌 $L$에 비례하므로 빈 공간에 계산을 쓰지 않는다. 대신 $L$이 에셋마다 달라지므로, 구현에서는 가변 길이 시퀀스를 배치로 묶는 처리가 필요하다.

![SLAT의 인코딩·디코딩과 2단계 생성 과정](/assets/img/posts/structured-3d-latents-for-scalable-and-versatile/figure2.jpg){: w="800" }
_그림 1. SLAT를 학습하는 인코딩·디코딩 경로와, 구조와 잠재를 차례로 만드는 생성 경로 (논문 Figure 2)_

## DINOv2 특징의 복셀 평균과 가우시안으로 학습한 인코더

인코딩은 에셋을 복셀 특징 $\boldsymbol{f} = \lbrace(\boldsymbol{f}_i, \boldsymbol{p}_i)\rbrace_{i=1}^{L}$로 바꾸는 데서 시작한다. 구면 위에서 무작위로 고른 카메라로 에셋을 렌더링하고, 각 이미지에서 DINOv2 특징 맵을 뽑는다. 그다음 활성 복셀을 각 특징 맵에 투영해 대응 위치의 특징을 읽고, 그 평균을 $\boldsymbol{f}_i$로 쓴다. $\boldsymbol{f}$의 해상도는 SLAT와 같은 $64^3$이다.

이 방식에서는 전용 3D 인코더로 원본 형상을 직접 읽거나, 에셋마다 가우시안이나 트라이플레인을 미리 최적화할 필요가 없다. 필요한 전처리는 활성 복셀 추출, 다시점 렌더링, 특징 추출이다.

희소 VAE는 이 특징을 $\boldsymbol{z}$로 압축한다. 활성 복셀의 특징을 직렬화하고 복셀 위치에 따른 사인파 위치 인코딩을 더해 길이 $L$의 토큰열을 만든 뒤 트랜스포머 블록에 넣는다. 어텐션은 3D 시프트 윈도우(shifted window) 방식이다. 잠재가 국소적이라는 성질에 맞춰 이웃 간 상호작용을 강화하고, 전체 어텐션보다 효율도 높인다. 학습 손실은 디코딩 결과와 정답 사이의 재구성 손실에 $\boldsymbol{z}_i$에 대한 KL 페널티를 더한 것이다. KL 항은 잠재 분포를 정규분포 쪽으로 규제한다.

인코더의 종단간 학습에는 가우시안 디코더만 쓴다. 논문은 충실도와 효율을 이유로 든다. 방사장과 메시 디코더는 학습된 인코더를 고정한 채 처음부터 따로 학습한다. 따라서 새 출력 형식을 추가할 때 기존 잠재 공간을 바꾸지 않아도 되지만, 그 형식의 손실이 인코더에 전달되지는 않는다. 다른 형식에 필요한 정보가 잠재에 남아 있는지는 뒤에서 볼 방사장과 메시의 재구성 수치로 판단해야 한다.

## 같은 잠재를 가우시안·방사장·메시로 푸는 세 디코더

세 디코더는 출력층을 제외하면 구조가 같고, 활성 복셀마다 국소적인 3D 요소를 출력한다.

**3D 가우시안.** 잠재 하나가 $K$개의 [3D 가우시안](/posts/3d-gaussian-splatting-for-real-time-radiance-fie/)으로 풀린다.

$$
\boldsymbol{\mathcal{D}}_{\mathrm{GS}} : \{(\boldsymbol{z}_i, \boldsymbol{p}_i)\}_{i=1}^{L} \rightarrow \{\{(\boldsymbol{o}_i^k, \boldsymbol{c}_i^k, \boldsymbol{s}_i^k, \alpha_i^k, \boldsymbol{r}_i^k)\}_{k=1}^{K}\}_{i=1}^{L} \tag{2}
$$

각 항은 위치 오프셋, 색, 스케일, 불투명도, 회전이다. 최종 위치는 $\boldsymbol{x}_i^k = \boldsymbol{p}_i + \tanh(\boldsymbol{o}_i^k)$로 제한된다. $\tanh$의 치역이 $(-1, 1)$이므로 복셀 인덱스 단위에서 각 가우시안의 중심은 축마다 $\boldsymbol{p}_i$에서 한 칸 이내에 머문다. 이 제약이 없으면 $\boldsymbol{z}_i$가 멀리 떨어진 영역의 가우시안을 만들 수 있어 잠재의 위치와 출력의 위치가 어긋난다. 재구성 손실은 렌더링 이미지에 대한 L1, D-SSIM, LPIPS다.

**방사장.** 복셀마다 $8^3$ 해상도의 국소 방사 볼륨을 CP 분해(CP-decomposition) 형태로 출력한다.

$$
\boldsymbol{\mathcal{D}}_{\mathrm{RF}} : \{(\boldsymbol{z}_i, \boldsymbol{p}_i)\}_{i=1}^{L} \rightarrow \{(\boldsymbol{v}_i^{\mathrm{x}}, \boldsymbol{v}_i^{\mathrm{y}}, \boldsymbol{v}_i^{\mathrm{z}}, \boldsymbol{v}_i^{\mathrm{c}})\}_{i=1}^{L} \tag{3}
$$

$\boldsymbol{v}_i^{\mathrm{x}}, \boldsymbol{v}_i^{\mathrm{y}}, \boldsymbol{v}_i^{\mathrm{z}} \in \mathbb{R}^{16 \times 8}$이고 $\boldsymbol{v}_i^{\mathrm{c}} \in \mathbb{R}^{16 \times 4}$다. 아래는 이 차원을 CP 분해의 정의에 대입해 국소 볼륨의 한 원소를 풀어쓴 보충 식이다.

$$
V_i[a, b, c, m] = \sum_{r=1}^{16} \boldsymbol{v}_i^{\mathrm{x}}[r, a]\, \boldsymbol{v}_i^{\mathrm{y}}[r, b]\, \boldsymbol{v}_i^{\mathrm{z}}[r, c]\, \boldsymbol{v}_i^{\mathrm{c}}[r, m]
$$

$a, b, c$는 길이 8인 공간축, $m$은 길이 4인 채널축의 인덱스이고, 16은 합의 항 수인 랭크다. 볼륨의 모든 칸을 직접 출력하지 않고 축별 벡터만 예측하므로 출력 차원이 줄어드는 대신, 표현할 수 있는 볼륨은 랭크 16 이하로 제한된다. 손실은 가우시안과 유사하다.

**메시.** 복셀마다 64개의 세부 격자에 대한 값을 출력한다.

$$
\boldsymbol{\mathcal{D}}_{\mathrm{M}} : \{(\boldsymbol{z}_i, \boldsymbol{p}_i)\}_{i=1}^{L} \rightarrow \{\{(\boldsymbol{w}_i^j, d_i^j)\}_{j=1}^{64}\}_{i=1}^{L} \tag{4}
$$

$\boldsymbol{w}_i^j \in \mathbb{R}^{24}$는 FlexiCubes의 유연 파라미터이고 $d_i^j \in \mathbb{R}$은 부호 거리(signed distance)다. 트랜스포머 뒤에 합성곱 업샘플링 블록 두 개를 붙여 잠재 하나가 $4^3$ 격자를 맡게 하고, 전체 출력 해상도를 $256^3$으로 높인다. 메시는 부호 거리의 0 등위면에서 추출하며, 렌더링한 깊이 맵과 법선 맵에 L1 손실을 건다.

> 위치 제약은 가우시안이 놓이는 좌표에 걸린다. 디코더는 시프트 윈도우 어텐션으로 이웃 토큰을 섞으므로, $\boldsymbol{z}_i$ 하나를 바꾼 영향이 정확히 그 복셀에서 끊긴다고 가정하면 안 된다. 또한 $\boldsymbol{p}_i$는 정수 인덱스이므로 월드 좌표로 렌더링할 때는 오프셋과 인덱스를 같은 배율로 변환해야 한다.
{: .prompt-warning }

## 점유 격자를 먼저, 복셀 잠재를 나중에 생성하는 flow 트랜스포머

두 생성 모델은 같은 목적함수를 쓴다. [정류 흐름](/posts/rectified-flow/)의 순방향 과정은 데이터 $\boldsymbol{x}_0$와 노이즈 $\boldsymbol{\epsilon}$의 선형 보간 $\boldsymbol{x}(t) = (1-t)\boldsymbol{x}_0 + t\boldsymbol{\epsilon}$이다. 이를 $t$로 미분하면 $\boldsymbol{\epsilon} - \boldsymbol{x}_0$가 되고, 이것이 조건부 흐름 매칭(conditional flow matching) 손실의 회귀 목표다.

$$
\mathcal{L}_{CFM}(\theta) = \mathbb{E}_{t, \boldsymbol{x}_0, \boldsymbol{\epsilon}} \lVert\boldsymbol{v}_\theta(\boldsymbol{x}, t) - (\boldsymbol{\epsilon} - \boldsymbol{x}_0)\rVert_2^2 \tag{5}
$$

한 쌍 $(\boldsymbol{x}_0, \boldsymbol{\epsilon})$이 정해지면 목표 속도는 $t$와 무관한 상수다. 네트워크는 $\boldsymbol{x}_0$를 모른 채 $\boldsymbol{x}(t)$만 보므로, 제곱오차를 최소화하는 해는 조건부 평균 $\mathbb{E}[\boldsymbol{\epsilon} - \boldsymbol{x}_0 \mid \boldsymbol{x}(t) = \boldsymbol{x}]$가 된다. 이 정의에서는 $t=1$이 노이즈, $t=0$이 데이터다. 속도가 노이즈 방향을 가리키므로 샘플링은 $t$를 1에서 0으로 줄이며 적분해야 하고, 부호를 반대로 구현하면 데이터에서 멀어진다.

### 1단계: 활성 복셀의 위치

희소한 활성 복셀 집합은 텐서 기반 신경망으로 다룰 수 있도록 먼저 밀집 이진 격자 $\boldsymbol{O} \in \lbrace 0, 1 \rbrace^{N \times N \times N}$로 바꾼다. 이 격자를 직접 생성하면 비용이 크기 때문에, 3D 합성곱 VAE로 저해상도 특징 격자 $\boldsymbol{S} \in \mathbb{R}^{D \times D \times D \times C_{\mathrm{S}}}$로 압축한다. 논문에 따르면 $\boldsymbol{O}$는 거친 형상만 담고 있어 압축 손실이 거의 없다. 이 압축은 이산값을 연속 특징으로 바꾸는 역할도 하므로, 연속 보간을 전제로 하는 정류 흐름 학습에 맞는다.

트랜스포머 $\boldsymbol{\mathcal{G}}_{\mathrm{S}}$는 노이즈가 섞인 밀집 격자를 직렬화해 처리한다. 시간 정보는 adaLN(adaptive layer normalization)과 게이팅으로, 조건은 교차 어텐션의 키와 값으로 들어간다. 텍스트 조건에는 CLIP 특징, 이미지 조건에는 DINOv2 특징을 쓴다. 생성된 $\boldsymbol{S}$는 다시 $\boldsymbol{O}$로 디코딩되고 활성 복셀 좌표로 변환된다.

### 2단계: 각 위치의 잠재

위치가 정해졌으므로 $\boldsymbol{\mathcal{G}}_{\mathrm{L}}$은 활성 복셀만 처리한다. 희소 합성곱 다운샘플링 블록이 $2^3$ 영역의 잠재를 하나로 묶어 시퀀스를 줄이고, 시간 조건을 받는 트랜스포머 블록을 거친 뒤 합성곱 업샘플링 블록이 원래 해상도로 되돌린다. 다운샘플링과 업샘플링 블록 사이에는 스킵 연결이 있어 공간 정보를 전달한다. 시간과 조건의 주입 방식은 1단계와 같다.

![희소 VAE와 두 flow 트랜스포머의 블록 구조](/assets/img/posts/structured-3d-latents-for-scalable-and-versatile/figure3.png){: w="500" }
_그림 2. (a) 희소 VAE, (b) 밀집 격자를 다루는 구조 생성기, (c) 희소 합성곱으로 토큰을 묶는 잠재 생성기 (논문 Figure 3)_

두 모델은 식 (5)로 따로 학습하고 추론에서만 순서대로 연결한다. 전체 흐름을 의사코드로 옮기면 다음과 같다.

```python
# N = 64, C = 8. L은 에셋마다 달라진다.

def encode(asset):
    p = active_voxels(asset, N)                 # [L, 3], 정수 인덱스
    feats = []
    for image, camera in render_sphere_views(asset):
        fmap = dinov2(image)
        feats.append(sample(fmap, project(p, camera)))
    f = mean(feats)                             # 복셀별 다시점 평균
    z = sparse_vae_encoder(f, p)                # [L, C]
    return z, p

def generate(cond, output_format):
    # 1단계: 밀집 저해상도 격자에서 구조 생성
    S = noise(D, D, D, C_S)
    S = integrate(G_S, S, cond, t_start=1, t_end=0)
    O = structure_vae_decoder(S)                # [N, N, N], 이진 격자
    p = nonzero_coords(O)                       # [L, 3]

    # 2단계: 고정된 위치 위에서 잠재 생성
    z = noise(len(p), C)
    z = integrate(G_L, z, cond, positions=p, t_start=1, t_end=0)

    return decoders[output_format](z, p)        # GS, RF, mesh
```

2단계는 주어진 $\boldsymbol{p}_i$에 잠재를 채울 뿐 새 복셀을 만들지 않는다. 구조상 1단계에서 빠진 영역은 2단계가 복구할 수 없으므로, 결과가 잘못됐을 때는 점유 격자를 먼저 확인하는 편이 원인을 좁히기 쉽다.

## 구조를 고정하거나 상자 안만 다시 생성하는 편집

위치와 잠재를 분리한 설계는 추가 학습 없는 두 가지 편집으로 이어진다.

**세부 변형(detail variation)** 은 기존 에셋의 $\boldsymbol{p}_i$를 유지하고 2단계만 다른 텍스트 프롬프트로 다시 실행한다. 거친 형상은 그대로 두고 재질과 세부 형상을 바꾸는 방식이다.

**영역 편집(region-specific editing)** 은 편집할 복셀을 경계 상자로 지정하고, Repaint를 두 단계에 맞게 변형해 적용한다. 바뀌지 않는 영역과 프롬프트를 조건으로 샘플링 과정을 수정하며, 1단계가 상자 안의 새 구조를, 2단계가 그에 맞는 세부를 만든다. 경계 상자는 복셀 좌표로 주어지지만 1단계의 흐름은 압축된 $D^3$ 격자에서 계산되므로, 구현할 때는 상자를 저해상도 격자에 대응시키는 규칙이 필요하다.

![구조를 유지한 변형과 영역별 제거·추가·교체](/assets/img/posts/structured-3d-latents-for-scalable-and-versatile/figure7.jpg){: w="600" }
_그림 3. 위는 같은 거친 구조에서 프롬프트만 바꾼 변형, 아래는 왼쪽부터 입력, 팔 제거, 무기 추가, 다리를 궤도(track)로 교체한 결과 (논문 Figure 7)_

논문이 제시한 편집 결과는 정성적 예시다. 편집하지 않은 영역이 얼마나 보존되는지, 경계가 얼마나 자연스러운지에 대한 정량 비교는 논문 본문에 제시되지 않는다.

## 재구성에서 채널 수보다 크게 작용한 64³ 해상도

재구성 실험은 SLAT가 생성 이전에 정보를 얼마나 보존하는지를 측정하며, 정량 평가 데이터는 Toys4k다. 외관은 렌더링 이미지의 PSNR과 LPIPS로, 형상은 Chamfer Distance(CD)와 F-score, 법선 맵의 PSNR-N과 LPIPS-N으로 평가한다. 별도 표시가 없으면 TRELLIS의 외관은 가우시안, 형상은 메시로 잰 값이다.

| 방법 | PSNR↑ | LPIPS↓ | CD↓ | F-score↑ | PSNR-N↑ | LPIPS-N↓ |
|---|---:|---:|---:|---:|---:|---:|
| LN3Diff | 26.44 | 0.076 | 0.0299 | 0.9649 | 27.10 | 0.094 |
| 3DTopia-XL | 25.34† | 0.074† | 0.0128 | 0.9939 | 31.87 | 0.080 |
| CLAY | – | – | 0.0124 | 0.9976 | 35.35 | 0.035 |
| TRELLIS (가우시안·메시) | 32.74 | 0.025 | 0.0083 | 0.9999 | 36.11 | 0.024 |
| TRELLIS (방사장) | 32.19 | 0.029 | – | – | – | – |

†는 알베도 색으로 평가한 값이라 3DTopia-XL의 외관 수치는 다른 행과 조건이 다르다. 형상 전용 표현인 CLAY와 비교해도 TRELLIS의 형상 지표가 모두 앞선다. 인코더를 학습시킨 가우시안의 PSNR은 32.74, 고정된 인코더 위에서 따로 학습한 방사장은 32.19로 0.55 낮다. 형식을 바꾸면서 생기는 손실이 있지만 LN3Diff의 26.44보다는 높다.

잠재의 크기를 정한 ablation은 해상도와 채널 수를 바꿔 비교한다.

| 해상도 | 채널 | PSNR↑ | LPIPS↓ |
|---:|---:|---:|---:|
| 32 | 16 | 31.64 | 0.0297 |
| 32 | 32 | 31.80 | 0.0289 |
| 32 | 64 | 31.85 | 0.0283 |
| 64 | 8 | 32.74 | 0.0250 |

$32^3$에서는 채널을 늘려도 PSNR이 31.64, 31.80, 31.85로 정체한다. 반면 $64^3$은 채널이 8개뿐인데도 32.74에 도달한다. 복셀 하나에 더 많은 정보를 넣는 것보다 잠재를 공간적으로 촘촘히 두는 편이 재구성에 유리했다는 결과다. 저자들은 효율보다 품질을 우선해 $64^3$을 기본값으로 택했다고 밝힌다. 활성 복셀이 늘어나는 만큼 2단계의 토큰 수도 늘기 때문에, $2^3$ 묶음 처리가 이 선택의 비용을 줄이는 장치가 된다.

## Toys4k 비교와 이미지 조건에서 비어 있는 XL

학습에는 Objaverse(XL), ABO, 3D-FUTURE, HSSD에서 모은 약 50만 개 에셋을 쓴다. 에셋당 150장을 렌더링하고 GPT-4o로 캡션을 달았다. 텍스트는 여러 길이로 요약하고 이미지는 여러 시야각(FoV)으로 렌더링해 증강한다. 조건 드롭 비율은 0.1, 옵티마이저는 AdamW, 학습률은 1e-4다. 추론에는 classifier-free guidance(CFG) 강도 3과 샘플링 50스텝을 쓴다.

평가 데이터 Toys4k는 TRELLIS와 비교 방법의 학습 세트에 포함되지 않는다. 아래 표는 프롬프트 일치도를 재는 CLIP 점수와 세 가지 특징 추출기로 계산한 Fréchet distance(FD)다.

| 방법 | 텍스트 CLIP↑ | 텍스트 FD incep↓ | 텍스트 FD dinov2↓ | 텍스트 FD point↓ | 이미지 CLIP↑ | 이미지 FD incep↓ | 이미지 FD dinov2↓ | 이미지 FD point↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shap-E | 25.04 | 37.93 | 497.17 | 6.58 | 82.11 | 34.72 | 465.74 | 8.20 |
| LGM | 24.83 | 36.18 | 507.47 | 24.73 | 83.97 | 26.31 | 322.71 | 15.90 |
| InstantMesh | 25.56 | 36.73 | 478.92 | 10.79 | 84.43 | 20.22 | 264.36 | 9.63 |
| 3DTopia-XL | 22.48† | 53.46† | 756.37† | 13.72 | 78.45† | 37.68† | 437.37† | 18.21 |
| LN3Diff | 18.69 | 71.79 | 976.40 | 19.40 | 82.74 | 26.61 | 357.93 | 7.86 |
| GaussianCube | 24.91 | 27.35 | 460.07 | 29.95 | – | – | – | – |
| TRELLIS L | 26.60 | 20.54 | 238.60 | 5.24 | 85.77 | 9.35 | 67.21 | 2.03 |
| TRELLIS XL | 26.70 | 20.48 | 237.48 | 5.21 | – | – | – | – |

†는 PBR 메시를 셰이딩한 이미지로 평가한 값이다. FD incep, FD dinov2, FD point는 각각 Inception-v3, DINOv2, PointNet++ 특징을 쓴다. 표에 싣지 않은 kernel distance(KD)에서도 TRELLIS가 가장 낮다.

외관과 형상 지표를 나눠 보면 방법별 약점이 드러난다. 텍스트 조건에서 GaussianCube는 FD incep이 27.35로 비교 방법 중 가장 낮지만 FD point는 29.95로 가장 높다. 가우시안 기반 방법이 그럴듯한 형상을 내지 못한다는 논문의 설명과 맞는 결과다. Shap-E는 반대로 FD point가 6.58로 TRELLIS에 가장 가깝지만 FD incep은 37.93이다.

이미지 조건의 TRELLIS 수치는 L 모델의 것이고 XL 행은 비어 있다. 따라서 이 표로 20억 파라미터 모델의 이미지 조건 성능을 말할 수는 없다. 또한 DINOv2는 SLAT의 입력 특징, 이미지 조건, 평가 지표에 모두 쓰인다. DINOv2 기반 지표가 TRELLIS에 유리하게 작용할 여지가 있다고 해석할 수 있으므로, Inception-v3와 PointNet++ 지표를 함께 읽는 편이 안전하다. 비교 방법끼리의 순서는 지표마다 달라지지만, 이 두 지표에서도 FD가 가장 낮은 방법은 TRELLIS다.

![텍스트·이미지 조건에서 기존 방법과의 시각 비교](/assets/img/posts/structured-3d-latents-for-scalable-and-versatile/figure5.jpg){: w="800" }
_그림 4. AI로 생성한 프롬프트에 대한 방법별 결과. 위 두 행은 텍스트 조건으로 왼쪽부터 Shap-E, LN3Diff, InstantMesh, 3DTopia-XL, GaussianCube, TRELLIS이고, 아래 두 행은 이미지 조건으로 GaussianCube 자리에 LGM이 놓인다 (논문 Figure 5)_

사용자 평가에는 100명이 넘는 참가자가 참여했다. 텍스트 프롬프트 68개와 이미지 프롬프트 67개로 방법마다 에셋을 만들고, 결과를 따로 선별하지 않은 채 비교했다. TRELLIS의 선호 비율은 텍스트 조건에서 67.1%, 이미지 조건에서 94.5%로 두 조건 모두 가장 높다. CLAY는 저자들이 생성 모델을 사용할 수 없어 생성 비교에서 빠졌고 재구성 비교에만 포함된다.

## 확산을 정류 흐름으로 바꾼 효과와 모델 크기

정류 흐름의 효과는 텍스트 조건에서 단계별로 확인했다. 한 단계의 생성 방식을 L 크기 모델로 바꿔 비교하고, 나머지 단계는 XL 모델로 고정한다.

| 바꾼 단계 | 생성 방식 | 학습 세트 CLIP↑ | 학습 세트 FD dinov2↓ | Toys4k CLIP↑ | Toys4k FD dinov2↓ |
|---|---|---:|---:|---:|---:|
| 1단계 | 확산 | 25.09 | 132.71 | 25.86 | 295.90 |
| 1단계 | 정류 흐름 | 25.40 | 113.42 | 26.37 | 269.56 |
| 2단계 | 확산 | 25.58 | 100.88 | 26.45 | 244.08 |
| 2단계 | 정류 흐름 | 25.65 | 95.97 | 26.61 | 240.20 |

어느 단계든 정류 흐름이 낫지만 폭은 1단계에서 더 크다. Toys4k의 FD dinov2는 1단계에서 295.90에서 269.56으로, 2단계에서는 244.08에서 240.20으로 내려간다. 이 비교에서는 생성 방식의 선택이 잠재 생성보다 구조 생성에서 더 크게 작용했다고 해석할 수 있다.

| 모델 | 파라미터 | 학습 세트 CLIP↑ | 학습 세트 FD dinov2↓ | Toys4k CLIP↑ | Toys4k FD dinov2↓ |
|---|---:|---:|---:|---:|---:|
| B | 342M | 25.41 | 121.45 | 26.47 | 265.26 |
| L | 1.1B | 25.62 | 99.92 | 26.60 | 238.60 |
| XL | 2B | 25.71 | 93.96 | 26.70 | 237.48 |

모델을 키우면 모든 지표가 개선되지만 개선 폭은 지표와 데이터에 따라 다르다. Toys4k의 CLIP 점수는 26.47, 26.60, 26.70으로 꾸준히 오른다. 반면 Toys4k의 FD dinov2는 B에서 L로 갈 때 265.26에서 238.60으로 내려간 뒤, L에서 XL로는 238.60에서 237.48로 거의 움직이지 않는다. 학습 세트의 FD dinov2는 같은 구간에서 99.92에서 93.96으로 개선이 이어진다. 학습 세트 밖의 FD만 기준으로 하면 L이 비용 대비 합리적인 선택일 수 있다.

두 표의 절대값은 직접 비교하지 않는 편이 좋다. 1단계에 L, 2단계에 XL을 쓴 정류 흐름 조합의 Toys4k FD dinov2는 269.56인데, 크기 비교 표에서는 L이 238.60, 더 작은 B도 265.26이다. 논문 본문은 두 표의 평가 설정이 같은지 설명하지 않으므로, 각 표 안의 차이만 읽는 것이 안전하다.

## 약 10초 생성에 붙는 조건과 검증되지 않은 범위

논문은 생성에 약 10초가 걸린다고 적지만, 해당 설명에는 하드웨어와 모델 크기가 함께 적혀 있지 않다. 서비스 지연을 추정하려면 샘플링 50스텝 설정에서 두 단계의 흐름 모델을 적분하는 비용과 출력 형식별 디코딩 비용을 대상 장비에서 따로 재야 한다. 학습 비용은 XL 모델 기준으로 40GB A100 64장, 배치 크기 256, 400K 스텝이다.

공용 잠재 덕분에 생성 모델은 출력 형식마다 다시 학습하지 않아도 되지만, 잠재 공간 자체는 가우시안 재구성으로 학습됐다. 가우시안 렌더링에 드러나지 않는 속성까지 잠재에 보존된다는 보장은 없으며, 논문의 재구성 결과가 뒷받침하는 범위는 가우시안, 방사장, 메시 세 형식이다.

표면과 교차하는 복셀만 저장하는 정의도 적용 대상을 정한다. 실험은 개별 3D 에셋을 대상으로 하며, 활성 복셀이 훨씬 많아지는 대규모 장면에서 $64^3$ 격자와 현재의 토큰 압축으로 충분한지는 이 실험에서 확인되지 않는다.
