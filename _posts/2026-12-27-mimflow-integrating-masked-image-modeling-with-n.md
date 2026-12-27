---
title: "MIMFlow: Integrating Masked Image Modeling with Normalizing Flows for End-to-End Image Generation"
seo_title: "MIMFlow 논문 리뷰: 마스크 모델링과 정규화 흐름의 결합"
date: 2026-12-27 10:00:00 +0900
permalink: /posts/mimflow-integrating-masked-image-modeling-with-n/
categories:
  - AI
  - Paper Review
tags: [paper-review, normalizing-flow, masked-image-modeling, image-generation, vae]
description: "MIMFlow는 가린 이미지를 입력으로 받는 VAE와 정규화 흐름을 함께 학습해, 흐름 모델이 128개 토큰으로 압축된 잠재 분포만 맡게 한다. ImageNet 256×256에서 482M 흐름 모델에 가이던스를 적용해 FID 2.50을 보고했다."
related: [density-estimation-using-real-nvp, glow-generative-flow-with-invertible-1x1-convolu, variational-inference-with-normalizing-flows, masked-autoencoders-are-scalable-vision-learners, diffusion-transformers-with-representation-autoe]
paper:
  authors: "Yang Chen, Xiaowei Xu, Shuai Wang, Xinwen Zhang, Qiushi Guo, Tiezheng Ge, Limin Wang"
  venue: "ECCV 2026"
  presentation: "Oral"
  institutions: ["Nanjing University", "Alibaba Group", "Shanghai AI Laboratory"]
  arxiv: "https://arxiv.org/abs/2606.26016"
  code: "https://github.com/MCG-NJU/MIMFlow"
---

MIMFlow는 VAE 인코더, 정규화 흐름(Normalizing Flow, NF), 픽셀 디코더를 한 번에 학습하면서 인코더에 일부를 가린 이미지만 보여주는 이미지 생성 프레임워크다. 가려진 문맥을 추론해야 하는 인코더가 128개 토큰에 전역 구조를 우선 담게 하고, 흐름 모델은 그 압축된 잠재 분포를, 디코더는 세부 질감의 합성을 맡도록 역할을 나눈다. ImageNet 256×256 클래스 조건 생성에서 482M 파라미터 흐름 모델에 분류기 없는 가이던스(classifier-free guidance, CFG)를 적용해 FID 2.50을 보고했다.

## 픽셀 세부를 버리지 못하는 가역 흐름과 따로 학습되던 MIM

NF는 가역 변환을 쌓아 데이터 분포를 단순한 사전분포로 옮긴다. 한 네트워크로 정확한 밀도 계산과 샘플링을 모두 할 수 있지만, 가역성 때문에 입력의 어떤 정보도 버릴 수 없다. 논문은 이 제약이 모델 용량을 저수준 픽셀 세부에 소모시켜 고수준 의미 구조의 학습을 방해한다고 본다.

입력 쪽에서 정보를 줄여 주는 것이 자연스러운 대응이고, 마스크 이미지 모델링(Masked Image Modeling, MIM)이 그 후보다. 다만 생성 모델에서 MIM의 효과는 분명하지 않았다. 표현 모델을 VAE 인코더로 쓰는 RAE 계열에서는 MAE가 DINO보다 뒤처졌고, 논문은 높은 비율의 마스크 복원과 연속 분포 모델링 사이의 불일치를 원인으로 추정한다. MAETok과 DeTok은 마스킹을 토크나이저 학습에 넣었지만, 토크나이저를 먼저 학습하고 생성 모델을 나중에 붙이는 2단계 구조였다.

다른 한편에서는 SimFlow가 VAE와 NF를 처음부터 함께 학습하는 길을 열었다. MIMFlow는 이 공동 학습에 마스킹 병목을 넣는다.

![MIM을 자기지도학습, 생성용 토크나이저, 공동 학습에 쓰는 세 방식의 비교](/assets/img/posts/mimflow-integrating-masked-image-modeling-with-n/fig1.png){: w="700" }
_그림 1. (b)는 토크나이저와 생성 모델의 학습이 분리되어 있고, (c) MIMFlow는 재구성과 생성 손실을 함께 최적화한다. (c)에 표시된 GAN 손실은 공동 학습 뒤의 디코더 미세조정에서 쓴다._

## 마스크 위치와 무관하게 128개로 고정한 잠재 토큰

기존 MIM 백본의 출력을 NF에 그대로 넣으면 밀도 추정의 대상이 흔들린다. MAE는 보이는 패치만 처리하므로 시퀀스 길이와 위치 문맥이 마스크 패턴에 따라 달라진다. SimMIM은 마스크 토큰으로 길이를 고정하지만, 토큰마다 가려졌는지 여부에 따라 정보 밀도가 크게 다르다.

MIMFlow는 학습 가능한 질의 토큰을 병목으로 둔다. 마스크 토큰을 포함한 $N$개 패치 토큰에 $K$개 질의 토큰을 이어 붙여 양방향 트랜스포머로 처리하고, 출력에서 질의 토큰 $K$개만 잠재 표현으로 꺼낸다. 어느 패치가 가려졌든 NF는 길이가 $K$로 고정된 시퀀스를 받는다.

| 기호 | 의미 | 기본 설정 |
|---|---|---|
| $N$ | 이미지 패치 수 | 256 (256×256 이미지, 16×16 패치) |
| $K$ | 질의(잠재) 토큰 수, $K<N$ | 128 |
| $D$ | 잠재 토큰의 차원 | 64 |
| $\mathbf{m}$ | 이진 마스크, 1이 가린 위치 | 비율 0.4–0.6 |
| $\tilde{\mathbf{x}}$ | 가린 이미지 $\mathbf{x}\odot(1-\mathbf{m})$ | – |
| $\mathbf{z}$ | 잠재 표현, $\mathbf{z}\in\mathbb{R}^{K\times D}$ | – |
| $E_\phi,\ f_\theta,\ D_\psi$ | 인코더, 흐름, 디코더 | ViT-B, 개선한 STARFlow-L, ViT-B |

학습 중에는 잠재 표현에 분산이 고정된 가우시안 잡음을 더한다.

$$
\hat{\mathbf{z}} = \mathbf{z} + \sigma\epsilon,\quad \epsilon\sim\mathcal{N}(0,\mathbf{I}) \tag{1}
$$

$\hat{\mathbf{z}}$는 두 곳으로 간다. NF에는 1차원 시퀀스로 들어가 우도 계산의 대상이 되고, 디코더에서는 학습 가능한 이미지 임베딩 $e$와 결합되어 픽셀 복원에 쓰인다. 디코더가 학습 때부터 잡음이 섞인 잠재 표현을 받으므로, 잡음이 섞인 분포를 학습한 NF의 표본도 별도의 잡음 제거 없이 디코더에 넣을 수 있다.

![MIMFlow의 마스크 인코더, 정규화 흐름, 생성 디코더 구조](/assets/img/posts/mimflow-integrating-masked-image-modeling-with-n/fig2.jpg){: w="700" }
_그림 2. 패치 토큰 N개와 질의 토큰 K개가 인코더에 함께 들어가고, 질의 토큰만 잡음을 더해 NF와 디코더로 전달된다._

## 가우시안 사전분포 자리에 들어간 흐름 모델과 공동 손실

MIMFlow의 확률 모형은 표준 가우시안 사전분포를 NF로 바꾸고, 인코더 입력을 가린 이미지로 바꾼 VAE다. 근사 사후분포 $q_\phi(\mathbf{z}\mid\tilde{\mathbf{x}})$를 도입하면 증거 하한(ELBO)은 다음과 같다.

$$
\log p(\mathbf{x}\mid\mathbf{m}) \ge
\mathbb{E}_{q_\phi(\mathbf{z}\mid\tilde{\mathbf{x}})}\left[\log p_\psi(\mathbf{x}\mid\mathbf{z})\right]
- D_{\mathrm{KL}}\left(q_\phi(\mathbf{z}\mid\tilde{\mathbf{x}})\parallel p_\theta(\mathbf{z})\right)
= \mathcal{L}_{\mathrm{ELBO}} \tag{2}
$$

첫 항은 가려진 부분까지 포함한 원본 $\mathbf{x}$의 복원을, 둘째 항은 인코더가 만든 분포와 NF 사전분포의 일치를 요구한다. 마스크에 의존하는 것은 $q_\phi$뿐이고 우변의 $p_\psi(\mathbf{x}\mid\mathbf{z})$와 $p_\theta(\mathbf{z})$에는 $\mathbf{m}$이 없다. 그래서 샘플링할 때는 마스크를 지정하지 않는다.

$q_\phi$는 중심이 $E_\phi(\tilde{\mathbf{x}})$이고 분산이 $\sigma^2$로 고정된 가우시안이다. 엔트로피가 파라미터와 무관한 상수이므로 KL 항에는 교차 엔트로피만 남는다.

$$
D_{\mathrm{KL}}\left(q_\phi(\mathbf{z}\mid\tilde{\mathbf{x}})\parallel p_\theta(\mathbf{z})\right)
\propto -\mathbb{E}_{q_\phi(\mathbf{z}\mid\tilde{\mathbf{x}})}\left[\log p_\theta(\mathbf{z})\right] + C \tag{3}
$$

$\log p_\theta(\mathbf{z})$는 변수 변환 공식으로 정확히 계산된다.

$$
\log p_\theta(\mathbf{z}) = \log p_\epsilon\left(f_\theta(\mathbf{z})\right)
+ \log\left|\det\frac{\partial f_\theta(\mathbf{z})}{\partial\mathbf{z}}\right| \tag{4}
$$

첫 항은 변환 결과를 가우시안의 밀도가 높은 원점 쪽으로 끌어당긴다. 이 항만 있으면 모든 입력을 원점 근처로 압축하는 변환이 유리해지는데, 둘째 항인 야코비안 로그 행렬식이 부피 축소에 벌점을 주어 이를 막는다. 정확한 밀도가 나오는 대상은 잠재 변수 $\mathbf{z}$이고, 이미지 $\mathbf{x}$에 대해서는 식 (2)의 하한만 주어진다는 점은 구분해야 한다.

### 고정된 σ가 흐름 손실에 만드는 하한

논문이 상수로 묶어 생략한 엔트로피 $H(q_\phi)$를 식 (3)에 되살려 전개하면, 인코더와 NF를 함께 학습할 때 잡음이 하는 역할을 볼 수 있다.

$$
\mathbb{E}_{q_\phi}\left[-\log p_\theta(\mathbf{z})\right]
= D_{\mathrm{KL}}\left(q_\phi\parallel p_\theta\right) + H(q_\phi)
\ge \frac{KD}{2}\log\left(2\pi e\sigma^2\right)
$$

KL은 음수가 될 수 없으므로 흐름 손실의 기댓값은 $\sigma$가 정하는 값 아래로 내려가지 않는다. $\sigma$가 0으로 가면 이 하한은 음의 무한대가 된다. 그러면 인코더가 잠재 표현을 좁은 영역에 모으고 NF가 그곳의 밀도를 끝없이 높이는 방향으로도 손실을 줄일 수 있다. 논문의 잡음 세기 비교에서는 $\sigma=0.3$이 가장 좋았다.

### 재구성, 흐름, 보조 특징 손실의 결합

재구성 항은 픽셀 단위 $\ell_2$ 손실과 지각 손실 LPIPS의 합으로 구현한다.

$$
\mathcal{L}_{\mathrm{rec}} = \left\|\mathbf{x}-D_\psi(\mathbf{z})\right\|_2^2
+ \lambda_{\mathrm{perc}}\mathcal{L}_{\mathrm{LPIPS}}\left(\mathbf{x},D_\psi(\mathbf{z})\right) \tag{5}
$$

여기서 $\mathbf{z}\sim q_\phi(\mathbf{z}\mid\tilde{\mathbf{x}})$이므로 식 (1)의 표기로는 잡음을 더한 $\hat{\mathbf{z}}$에 해당한다. 디코더는 잡음 제거와 가려진 영역의 복원을 동시에 해야 한다. 여기에 흐름의 음의 로그우도 $\mathcal{L}_{\mathrm{NF}}=-\log p_\theta(\mathbf{z})$를 더한다.

$$
\mathcal{L}_{\mathrm{prob}} = \mathcal{L}_{\mathrm{rec}} + \beta\mathcal{L}_{\mathrm{NF}} \tag{6}
$$

$\mathcal{L}_{\mathrm{NF}}$의 기울기는 인코더까지 전달된다. 인코더는 디코더가 복원할 수 있을 만큼 정보를 남기면서 NF가 모델링하기 쉬운 분포를 만들도록 학습되고, 마스킹과 $K<N$ 병목이 그 정보량을 제한한다.

마지막으로 MAETok을 따라, 가벼운 MLP 기반 디코더 $D_{\mathrm{aux}}$가 잠재 표현에서 DINO나 CLIP 같은 사전학습 모델의 특징을 예측하게 한다.

$$
\mathcal{L}_{\mathrm{aux}} = \left\|D_{\mathrm{aux}}(\mathbf{z})-\mathrm{sg}\left(\mathbf{F}_{\mathrm{target}}(\mathbf{x})\right)\right\|_2^2 \tag{7}
$$

$\mathrm{sg}$는 목표 특징으로 기울기가 흐르지 않게 하는 연산이다. 공동 학습의 전체 손실은 $\mathcal{L}=\mathcal{L}_{\mathrm{rec}}+\beta\mathcal{L}_{\mathrm{NF}}+\gamma\mathcal{L}_{\mathrm{aux}}$다.

## 90 에폭 공동 학습 뒤 디코더만 2 에폭 다듬기

공동 학습만으로는 복원 이미지에 고주파 세부가 부족한 경우가 많다. 그래서 2단계에서 패치 기반 판별자 $\mathcal{D}$를 붙여 픽셀 디코더를 미세조정한다.

$$
\mathcal{L}_{\mathrm{FT}} = \mathcal{L}_{\mathrm{rec}} + \alpha\mathcal{L}_{\mathrm{GAN}}(D_\psi,\mathcal{D}) \tag{8}
$$

두 학습 단계와 샘플링을 의사코드로 옮기면 다음과 같다.

```python
# B: 배치, N=256, K=128, D=64. 함수 이름은 설명용이다.
def encode_masked(x):
    m = random_patch_mask(N, ratio_range=(0.4, 0.6))  # 1 = 가린 패치
    tokens = patch_tokens_with_mask(x, m)             # [B, N, 768]
    h = encoder(concat(tokens, query_tokens))         # [B, N+K, 768]
    z = project(take_query_tokens(h))                 # [B, K, D]
    z_hat = z + 0.3 * randn_like(z)                   # 식 (1)
    return z_hat, m

def reconstruction_loss(x, x_rec):                    # 이미지 전체, 식 (5)
    return mse(x, x_rec) + 1.1 * lpips(x, x_rec)

def joint_step(x, c):                                 # 1단계: 90 에폭
    z_hat, m = encode_masked(x)
    l_rec = reconstruction_loss(x, decoder(z_hat, image_embed))
    u, logdet = flow(z_hat, c)
    l_nf = -(standard_normal_logprob(u) + logdet)     # 식 (4)의 음수
    target = stop_gradient(pretrained_features(x))
    l_aux = feature_loss(aux_decoder(z_hat), target, m)  # 가린 패치만, 식 (7)
    return l_rec + 1.0 * l_nf + gamma * l_aux

def decoder_finetune_step(x):                         # 2단계: 2 에폭
    z_hat, _ = encode_masked(x)                       # 마스킹을 유지
    x_rec = decoder(z_hat, image_embed)               # 디코더와 판별자를 갱신
    return reconstruction_loss(x, x_rec) + 0.05 * gan_loss(x_rec, discriminator)

def sample(c):
    u = randn(B, K, D)
    z = flow_inverse(u, c)                            # CFG는 마지막 깊은 블록에만
    return decoder(z, image_embed)
```

구현에서 어긋나기 쉬운 지점은 다음과 같다.

- **2단계에서도 인코더 입력을 가린다.** 여기서 전체 이미지를 넣으면 디코더가 보는 잠재 분포가 NF가 학습한 분포와 달라진다.
- **손실마다 계산 영역이 다르다.** 픽셀 MSE는 이미지 전체에서, 보조 특징 손실은 가린 패치에서만 계산한다. 식 (5)와 (7)에는 이 차이가 표시되지 않고 부록 A에 적혀 있다.
- **보조 디코더에 넣을 잠재 표현을 정해야 한다.** 식 (7)은 입력을 $\mathbf{z}$로만 적어 잡음을 더하기 전인지 후인지 구분하지 않는다. 의사코드는 같은 표기를 쓰는 식 (5)에 맞춰 잡음을 더한 쪽을 넣었다.
- **흐름 손실의 축약 방식을 확인해야 한다.** 논문 표 7은 $\beta=1.0$, $\ell_2$ 가중치 1.0, LPIPS 가중치 1.1, $\alpha=0.05$를 제시하지만 $\gamma$와 흐름 손실의 축약 방식은 싣지 않았다. 합으로 두는지 차원별 평균으로 두는지에 따라 같은 $\beta$라도 상대적 세기가 달라진다.
- **판별자를 늦게 켜지 않는다.** 디코더와 판별자는 미세조정 시작부터 동시에 최적화한다.

흐름 모델은 2층 블록 일곱 개와 20층 블록 하나로 구성되고 은닉 차원은 1024다. 두 단계 모두 AdamW, 학습률 $1\times10^{-4}$, 전체 배치 256, EMA 0.9999를 쓴다.

## gFID 18.71을 10.14로 낮춘 0.4–0.6 마스킹

비교의 출발점은 저자들이 다시 구성한 기준 모델이다. 고정된 VAE 잠재 공간에서 학습한 STARFlow-L에서 스케일 항의 softplus를 제거하고 게이트 어텐션(gated attention)을 넣은 뒤 GAN 손실을 포함한 공동 학습으로 바꿨다. 아래에서 gFID는 생성 표본으로, rFID는 ImageNet 검증 세트의 재구성 이미지로 계산한 FID를 가리킨다. 표본 10K개, CFG를 쓰지 않은 조건에서 gFID는 50.22, 48.24, 47.44, 11.24 순으로 내려갔다. 가장 큰 변화는 마지막의 공동 학습 전환에서 나왔다.

부록 표 8은 이 기준 모델에 MIMFlow의 구성 요소를 차례로 더한다.

| 구성 (10K 표본, CFG 없음) | rFID↓ | gFID↓ | IS↑ | Prec.↑ | Rec.↑ |
|---|---:|---:|---:|---:|---:|
| 기준 모델 (공동 학습, SD-VAE, 256토큰, GAN) | 2.74 | 11.24 | 86.0 | 0.68 | 0.63 |
| + 학습 가능한 토큰, − GAN 손실 | 4.15 | 19.52 | 63.1 | 0.52 | 0.66 |
| + 보조 손실 (DINO+CLIP) | 14.75 | 18.71 | 91.0 | 0.65 | 0.62 |
| + 마스킹 (0.4–0.6) | 3.81 | 10.14 | 105.2 | 0.64 | 0.66 |
| + GAN 미세조정 (전체 MIMFlow) | 1.47 | 6.15 | 130.0 | 0.77 | 0.71 |

보조 손실은 IS를 크게 올렸지만 gFID는 19.52에서 18.71로 조금 낮추는 데 그쳤고, rFID는 4.15에서 14.75로 나빠졌다. 마스킹을 더하자 gFID가 18.71에서 10.14로 약 46% 줄어 GAN으로 학습한 기준 모델의 11.24보다 낮아졌다. 입력 정보를 줄였는데도 rFID까지 14.75에서 3.81로 회복됐다. 저자들은 이를 보조 감독보다 마스킹이 주된 구조적 제약이라는 근거로 든다. 다만 마스킹은 보조 손실이 있는 상태에서 추가되었으므로, 이 표만으로 보조 손실 없는 마스킹의 단독 효과를 분리할 수는 없다.

마스킹 비율을 바꾼 실험(논문 표 5a, 50 에폭 학습, 10K 표본)은 효과가 비율에 민감함을 보여준다. Acc.는 투영층 이전 인코더 표현의 선형 프로빙(linear probing) 정확도다.

| 마스킹 비율 | rFID↓ | gFID↓ | IS↑ | Acc.↑ (%) |
|---|---:|---:|---:|---:|
| 없음 | 23.5 | 29.0 | 65.5 | 56.6 |
| 0.2–0.4 | 8.66 | 24.47 | 60.1 | 54.2 |
| **0.4–0.6** | 3.40 | 12.82 | 88.6 | 71.3 |
| 0.6–0.8 | 5.26 | 15.92 | 79.8 | 65.9 |
| 혼합 | 6.58 | 26.98 | 51.9 | 45.7 |

혼합은 마스킹 없음과 0.4–0.6을 절반씩 섞은 설정이다. 마스킹이 없을 때 gFID가 가장 나쁘지만, 모든 마스킹이 의미 표현을 개선하지는 않았다. 0.2–0.4와 혼합 설정은 선형 프로빙 정확도와 IS가 마스킹 없는 모델보다 낮다. 저자들은 일관되고 충분히 큰 정보 병목이 필요하다고 해석한다.

마스킹된 영역의 재구성 손실을 더 강조하는 것도 도움이 되지 않았다. 가린 영역의 가중치를 1, 5, 10으로 올리면 gFID가 12.46, 13.33, 26.19로 나빠졌다(논문 표 9). MAE는 가린 패치에서만 재구성 손실을 계산하지만, 여기서는 가린 영역에 가중치를 더 줄수록 불리했고 최종 설정은 두 영역의 가중치를 같게 둔다.

## 토큰 192개와 HOG 감독에서 드러난 설정 민감도

토큰 수, 보조 감독, 잡음 세기도 같은 50 에폭·10K 표본 조건에서 비교했다. 기본 설정의 수치가 하위 표마다 조금씩 다르므로(표 5a·5d는 gFID 12.82, 표 5b·5c는 12.46) 비교는 각 표 안에서만 하는 편이 안전하다.

| 변경 항목 | 설정 | rFID↓ | gFID↓ | IS↑ |
|---|---|---:|---:|---:|
| 토큰 수 $K$ (표 5c) | 64 | 5.61 | 12.78 | 91.8 |
| | **128** | 3.60 | 12.46 | 92.3 |
| | 192 | 24.59 | 30.42 | 68.0 |
| 보조 목표 (표 5b) | DINO | 4.00 | 12.89 | 91.0 |
| | DINO+HOG | 학습 붕괴 | – | – |
| | **DINO+CLIP** | 3.60 | 12.46 | 92.3 |
| | CLIP+HOG | 4.18 | 20.77 | 56.0 |
| | 셋 모두 | 3.64 | 12.82 | 88.6 |
| 잡음 $\sigma$ (표 5d) | 0.2 | 3.93 | 14.30 | 81.5 |
| | **0.3** | 3.40 | 12.82 | 88.6 |
| | 0.5 | 6.95 | 17.69 | 75.6 |

논문은 $K=128$이 적절한 이유를 정보량으로 설명한다. 패치 256개 중 약 50%를 가리므로 남은 정보를 128개 토큰으로 표현할 수 있다는 논리다. 생성 지표만 보면 64개도 gFID 12.78로 128개의 12.46과 가깝고, 차이는 rFID에서 더 뚜렷하다.

192개에서는 생성과 재구성이 함께 무너졌다. 저자들은 큰 잠재 공간으로 고주파 잡음이 새어 들어가 NF의 전역 구조 모델링을 방해한다고 해석한다. 그런데 세부 정보가 더 많이 통과했다면 재구성은 쉬워질 여지가 있는데도 rFID가 24.59까지 올랐다. 공동 최적화의 불안정성 같은 다른 요인이 함께 작용했을 가능성은 이 표만으로 배제되지 않는다.

저수준 기울기 특징인 HOG는 DINO와 결합하면 학습이 붕괴했고 CLIP과 결합하면 gFID가 20.77에 머물렀다. 셋을 모두 쓰면 12.82로 회복되므로 HOG의 영향은 함께 쓰는 목표에 따라 달라진다.

## 482M 흐름 모델의 FID 2.50이 놓인 자리

논문 표 3에서 비교에 필요한 행만 옮겼다. 평가 표본은 50K개다.

| 모델 | 토큰 | 파라미터 | gFID↓ (가이던스 없음) | gFID↓ (가이던스) | IS↑ (가이던스) |
|---|---:|---:|---:|---:|---:|
| SimFlow-L | 256 | 475M | 33.53 | 3.72 | – |
| 기준 모델 (저자 구성) | 256 | 482M | – | 3.70 | – |
| **MIMFlow-L** | 128 | 482M | 3.64 | 2.50 | 233.5 |
| FAE-NF-XXL | 256 | 1.4B | – | 2.67 | – |
| STARFlow-XXL | 1024 | 1.4B | – | 2.40 | – |
| SimFlow-XXL | 256 | 1.4B | 10.13 | 1.91 | 284.4 |
| DiT | 256 | 675M | 9.62 | 2.27 | 278.2 |
| RAE | 256 | 839M | 1.51 | 1.13 | 262.6 |
| REPA-E | 256 | 675M | 1.69 | 1.12 | 302.9 |

비슷한 규모의 SimFlow-L과 비교하면 가이던스를 적용한 gFID가 3.72에서 2.50으로 약 32.8% 낮아졌고 토큰 수는 256개에서 128개로 절반이다. 저자들의 설명에 따르면 기준 모델은 SimFlow-L에서 흐름 백본만 바꾼 구성인데, gFID가 3.70으로 SimFlow-L과 거의 같다. 따라서 가이던스를 적용한 조건의 개선을 백본 교체의 효과로 돌리기는 어렵다. 1.4B 규모의 FAE-NF-XXL보다 낮고 STARFlow-XXL에 근접하지만, SimFlow-XXL의 1.91과 잠재 확산 모델들의 수치에는 미치지 못한다.

가이던스 없는 gFID는 SimFlow-XXL의 10.13보다 낮은 3.64다. 저자들은 잠재 공간이 더 구조화되어 외부 가이던스에 덜 의존한다고 해석한다. 이 조건에서 SimFlow-L의 33.53과 벌어진 차이를 모두 마스킹의 효과로 읽기는 어렵다. 마스킹이 없는 기준 모델도 10K 표본 평가에서 이미 gFID 11.24를 기록했기 때문이다. 표본 수가 달라 직접 비교할 수는 없지만, 가이던스가 없을 때는 흐름 백본의 변화도 성능에 영향을 준 것으로 보인다.

### 토큰 절반이 줄인 메모리와 지연 시간

논문 표 4는 8×H800에서 보조 감독 없이 측정한 비용이다. GPU당 배치는 학습 16, 추론 256이다.

| 모델 | 토큰 | 학습 메모리 | 학습 속도 | 이미지당 샘플링 |
|---|---:|---:|---:|---:|
| SimFlow-L | 256 | 52.3GB | 2.83 it/s | 0.020s |
| MIMFlow-L | 128 | 37.6GB | 3.11 it/s | 0.011s |

메모리는 52.3GB에서 37.6GB로 약 28% 줄고, 처리량은 2.83에서 3.11 it/s로 약 10% 늘었다. 보조 특징을 계산하는 사전학습 모델의 비용은 빠져 있으므로 DINO와 CLIP을 쓰는 전체 레시피의 학습 비용으로 읽으면 안 된다.

부록 표 10은 개선한 STARFlow 백본에서 토큰 수의 영향만 분리해 H20 GPU로 측정한 결과다. 토큰을 1024개에서 128개로 줄였을 때 배치 32의 학습 지연은 반복당 1515ms에서 183ms로 약 8.3배 빨라졌고, 표본당 추론 시간은 25.3초에서 1.60초로 약 15.8배 빨라졌다. 표 4와는 하드웨어와 측정 조건이 달라 절대 시간을 섞어 비교할 수 없다.

오토인코더에는 다른 교환이 있다. SD-VAE를 MAETok 구조로 바꾸면 파라미터는 83.7M에서 172.0M으로 늘지만 FLOPs는 446.21G에서 71.25G로 줄어든다. 표 3의 482M은 흐름 모델의 크기이므로 전체 시스템의 파라미터를 따질 때는 오토인코더를 별도로 더해야 한다.

## 야코비안 조건수와 흐름 깊이에 따른 선형 프로빙

저자들은 학습된 NF의 수치 안정성과 가역성을 평가하기 위해 야코비안 $J=\partial f_\theta/\partial\mathbf{z}$의 특이값을 분석했다. 전체 행렬을 만들기에는 차원이 크므로 야코비안-벡터 곱(JVP)과 벡터-야코비안 곱(VJP)만으로 극단 특이값을 추정한다. 최대 특이값은 $J^TJ$에 대한 거듭제곱 반복으로 구하며, 수렴한 $\mathbf{v}$에서 $\sigma_{\max}(J)=\lVert J\mathbf{v}\rVert$를 얻는다.

$$
\mathbf{v}_{k+1} = \frac{J^T(J\mathbf{v}_k)}{\left\|J^T(J\mathbf{v}_k)\right\|} \tag{9}
$$

최소 특이값은 $(J^TJ+\alpha I)\mathbf{w}=\mathbf{v}_k$를 켤레 기울기법으로 푸는 역반복으로 추정한다. 이때 $\alpha$는 수치 안정성을 위한 작은 양수로, 식 (8)의 GAN 가중치와는 다른 값이다. 이동된 행렬의 고윳값은 $J^TJ$의 고윳값보다 $\alpha$만큼 크므로 마지막에 다시 뺀다.

$$
\sigma_{\min}(J)=\sqrt{\max(\lambda_{\min}-\alpha,\,0)} \tag{11}
$$

조건수 $\kappa(J)=\sigma_{\max}(J)/\sigma_{\min}(J)$는 방향에 따라 변환이 늘리고 줄이는 정도의 격차를 나타낸다. 그림 5에서 두 모델의 $\sigma_{\max}$ 분포는 크게 겹치는 반면, MIMFlow의 $\sigma_{\min}$은 STARFlow보다 큰 쪽으로 옮겨 가 있고 로그 조건수는 더 낮은 쪽에 좁게 모인다. 변환이 특이점에서 멀고 수치 섭동에 덜 민감하다는 뜻이다. 논문은 $\sigma_{\min}$이 더 안정적이라고도 표현하지만, 그림에서 분명한 것은 크기의 차이이고 분포의 폭은 MIMFlow 쪽이 더 넓다.

저자들은 NF가 픽셀 세부를 담는 부담을 덜면서 공간을 덜 극단적으로 왜곡하는 매끄러운 흐름을 학습했다고 해석한다. 비교 대상이 마스킹만 끈 MIMFlow가 아니라 STARFlow이므로, 이 차이에서 마스킹의 몫만 떼어낼 수는 없다.

![STARFlow와 MIMFlow의 최대·최소 특이값 및 로그 조건수 분포](/assets/img/posts/mimflow-integrating-masked-image-modeling-with-n/fig5.png){: w="700" }
_그림 5. 왼쪽부터 최대 특이값, 최소 특이값, 로그 조건수의 분포. 가운데와 오른쪽 패널에서 두 모델의 차이가 드러난다._

의미 정보를 인코더에 맡기는 설계는 흐름의 깊이별 선형 프로빙으로도 점검한다. 저자들은 인코더의 잠재 공간에서 높았던 분류 정확도가 NF를 지나며 올라가지 않고, 정체하거나 약간 떨어진다고 요약한다. 이를 바탕으로 NF는 분포를 변형하는 데 뛰어나지만 계층적으로 특징을 추상화하는 능력은 없다고 해석하며, 의미 모델링을 인코더에 위임할 근거로 삼는다.

그림 6의 곡선은 이 요약보다 굴곡이 크다. 기본 설정인 0.4–0.6에서는 정확도가 잠재 공간의 약 0.71에서 첫 블록의 약 0.38로 크게 떨어졌다가, 마지막 블록에서 0.67 안팎까지 돌아온다. 잠재 공간의 값을 넘지 못한다는 점은 저자들의 설명과 맞는다. 마스킹이 없는 모델은 마지막 블록의 앞부분에서 0.1 아래까지 내려간다. 반면 0.2–0.4에서는 약 0.35에서 출발해 B4 블록에서 약 0.54까지 오르므로, 깊이에 따라 정확도가 오르지 않는다는 설명이 모든 비율에 들어맞지는 않는다. 이 비율의 잠재 공간 값은 표 5a에 적힌 54.2%와도 차이가 난다.

![마스킹 비율별로 흐름 깊이에 따른 선형 프로빙 정확도](/assets/img/posts/mimflow-integrating-masked-image-modeling-with-n/fig6.png){: w="700" }
_그림 6. 0.4–0.6과 0.6–0.8은 마지막 블록까지 높은 정확도를 유지하지만, 마스킹이 없거나 약한 모델은 후반 블록에서 크게 낮아진다._

## ImageNet 클래스 조건 생성 밖에서 확인되지 않은 것

저자들은 결과의 범위를 잠재 NF에 넣은 마스킹 병목으로 한정한다. 확산이나 자기회귀 모델에서도 MIM이 같은 효과를 낸다는 주장은 아니며, 프롬프트 정렬과 구성적 의미가 중요한 텍스트-이미지 생성은 후속 과제로 남겼다. FID, IS, 정밀도·재현율, 선형 프로빙 외에 Representation Fréchet Loss 같은 새로운 지표로 보완할 여지도 언급한다.

저주파 의미는 NF가, 고주파 질감은 디코더가 맡는다는 역할 분담은 주로 간접 증거로 뒷받침된다. 논문이 제시한 근거는 생성 지표, 선형 프로빙, UMAP 시각화, 야코비안 스펙트럼이며, 잠재 표현의 주파수 성분을 직접 측정한 표나 그림은 포함되어 있지 않다. 71.3%라는 선형 프로빙 정확도도 NF에 들어가는 64차원 토큰이 아니라 투영층 이전의 인코더 표현에서 측정한 값이다.

마스킹 비율 0.4–0.6과 토큰 128개라는 기본값도 ImageNet 256×256에서 한 항목씩 바꿔 비교한 결과에 기대고 있다. 비율을 0.2–0.4로 낮추면 gFID가 12.82에서 24.47로, 토큰을 192개로 늘리면 12.46에서 30.42로 나빠졌지만, 두 값을 동시에 바꾼 실험이나 다른 데이터·해상도에서의 결과는 제시되지 않았다. 저자들이 128개의 우위를 패치 수와 마스킹 비율로 설명한다는 점에서, 해상도나 비율이 달라지면 적절한 토큰 수도 달라질 수 있다고 추론할 수 있다. 이는 절제 실험에서 끌어낸 해석이며 논문이 검증한 내용은 아니다.
