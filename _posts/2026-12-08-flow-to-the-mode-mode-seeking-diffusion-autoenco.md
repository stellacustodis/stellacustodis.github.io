---
title: "Flow to the Mode: Mode-Seeking Diffusion Autoencoders for State-of-the-Art Image Tokenization"
seo_title: "FlowMo 논문 리뷰: 확산 오토인코더로 만드는 이미지 토크나이저"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/flow-to-the-mode-mode-seeking-diffusion-autoenco/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-tokenization, diffusion-autoencoder, rectified-flow, post-training]
description: "FlowMo는 MMDiT 기반 확산 오토인코더로 이미지를 1차원 이진 토큰으로 압축하고, 모드 매칭 사전학습과 샘플링 사슬을 역전파하는 모드 탐색 사후학습으로 ImageNet-1K 0.07·0.22 BPP 재구성에서 비교 대상보다 낮은 rFID와 높은 PSNR·SSIM을 보고한다. LPIPS와 0.07 BPP MaskGiT 생성의 FID에서는 비교 대상에 뒤진다."
related: [image-is-worth-32-tokens-for-reconstruction-and, language-model-beats-diffusion-tokenizer-is-key, autoregressive-model-beats-diffusion-llama-for-s, maskgit-masked-generative-image-transformer, analyzing-and-improving-the-training-dynamics-of]
paper:
  authors: "Kyle Sargent, Kyle Hsu, Justin Johnson, Li Fei-Fei, Jiajun Wu"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["Stanford University", "University of Michigan"]
  notable_authors: ["Jiajun Wu"]
  code: "https://kylesargent.github.io/flowmo"
---

FlowMo(Flow to the Mode)는 트랜스포머 기반 확산 오토인코더(diffusion autoencoder) 토크나이저다. 이미지를 ±1로 이진화한 1차원 토큰 열로 압축하고, 그 토큰을 조건으로 받는 rectified flow 디코더로 복원한다. 합성곱(convolution), 적대 손실(adversarial loss), 공간 정렬된 2차원 잠재 코드, 기존 토크나이저로부터의 증류는 쓰지 않는다. 학습은 두 단계다. 모드 매칭(mode-matching) 사전학습은 복원 분포 전체를 맞추고, 모드 탐색(mode-seeking) 사후학습은 샘플링 사슬을 역전파해 원본과 지각적으로 가깝지 않은 모드를 선택적으로 버리도록 디코더를 학습한다. ImageNet-1K 256×256 재구성에서 FlowMo는 0.07 BPP와 0.22 BPP 두 구간 모두 같은 구간의 비교 대상보다 낮은 rFID와 높은 PSNR·SSIM을 보고한다. LPIPS는 두 구간 모두 비교 대상보다 높고, 0.07 BPP에서만 수행한 MaskGiT 생성 비교에서는 FID가 OpenMagViT-V2 쪽보다 나쁘다.

## 적대 손실·CNN·증류에 기대 온 이산 토크나이저 레시피

최신 시각 생성 시스템은 대부분 두 단계로 이뤄진다. 토크나이저(tokenizer)가 픽셀을 더 작은 이산 또는 연속 잠재 공간으로 압축하고, 생성 모델은 그 잠재 공간 위에서 학습된다. VQGAN 이후 이산 토크나이저의 주류는 합성곱 오토인코더 구조였다. 이미지를 공간 정렬된 2차원 잠재 코드로 다운샘플링한 뒤, MSE·지각 손실(perceptual loss)·적대 손실로 정규화한 복원을 학습한다. 변형도 있었다. [TiTok](/posts/image-is-worth-32-tokens-for-reconstruction-and/)은 트랜스포머와 1차원 잠재 코드를 썼지만 초기 증류 단계에서 CNN 기반 토크나이저에 의존하고, ViT-VQGAN은 인코더와 디코더를 트랜스포머로 구성했다. 그래도 기본 틀은 유지되었다.

저자들이 짚는 부담은 세 가지다.

- **적대 손실의 불안정성**: 적대 손실은 불안정하고 조정하기 어렵다. 그래서 적응형 기울기 스케일 계산, LeCam 정규화, 세심한 손실 가중치 조정 같은 장치가 필요하다.
- **CNN 의존**: 거의 모든 방법이 적어도 한 학습 단계에서 CNN을 쓴다. 이 때문에 트랜스포머의 하드웨어 효율과 잘 알려진 스케일링 거동을 활용하기 어렵다.
- **기존 모델에 대한 의존**: 최고 성능을 내려고 기존 토크나이저에서 증류하는 경우가 많다. 동시기 연구인 FlexTok은 지각·적대·재구성 손실로 학습한 연속 VAE의 잠재 공간 위에 확산 토크나이저를 올린다.

논문은 기존 이산 토크나이저에서 적대 손실이 하던 일을 "복원 분포의 그럴듯한 모드(mode) 하나를 샘플링하는 것"으로 정리한다. 양자화된 코드 $c$가 담는 정보는 제한되어 있다. 따라서 $c$가 주어졌을 때 복원 이미지의 분포 $p(x\mid c)$는 여러 모드를 가질 수밖에 없다. FlowMo는 이 다봉 분포를 확산 디코더로 모델링하며, 근거로 확산 모델이 단순하고 다봉 모델링에 적합하며 대규모에서 안정적이라는 점을 든다.

확산 디코더를 끝단 간(end-to-end)으로 함께 학습하는 확산 오토인코더는 표현 학습과 지각 지향 압축에서 이미 연구되었다. 그러나 ImageNet-1K 재구성에서는 CNN·GAN 기반 토크나이저가 여전히 앞서 있었다. 저자들의 핵심 주장은 지각적 재구성에서는 $p(x\mid c)$의 모든 모드를 맞추기보다 원본과 지각적으로 가까운 모드를 샘플링하는 편이 낫다는 것이다. 이를 위해 두 장치를 쓴다. 모드 탐색 사후학습(post-training)과 이동된(shifted) 샘플러가 $p(x\mid c)$를 그런 모드 쪽으로 치우치게 한다.

## MMDiT 인코더·디코더와 ±1로 이진화한 1차원 잠재 토큰

FlowMo는 인코더 $e_\theta$와 디코더 $d_\theta$로 이루어진다. 둘 다 Flux에서 가져온 MMDiT(multimodal diffusion image transformer) 블록을 쓴다. 인코더 입력은 두 가지다. 하나는 패치화한 이미지 $x\in\mathbb{R}^n$이고, 다른 하나는 모든 성분이 0인 초기 잠재 코드 $c_0\in\mathbb{R}^d$다. 인코더는 두 열을 이어 붙여 셀프 어텐션으로 상호작용시키되, 모달리티별 스트림은 분리해 유지한다.

$$\hat c = e_\theta(x, c_0) \tag{1}$$

$c_0$는 상수다. 따라서 잠재 토큰 열 $\hat c$에 담기는 입력 정보는 어텐션을 거쳐 이미지 토큰에서 온다. 양자화는 [LFQ](/posts/language-model-beats-diffusion-tokenizer-is-key/)(lookup-free quantization)를 따라 성분별 이진화로 처리한다.

$$c = q(\hat c) = 2\cdot \mathbb{1}[\hat c \ge 0] - 1 \tag{2}$$

각 성분은 $\{-1, 1\}$ 중 하나가 되고, 코드북 조회는 없다. 다만 지시함수의 기울기는 거의 모든 곳에서 0이어서, 식 (2)를 그대로 미분하면 디코더 쪽 손실이 인코더에 닿지 않는다. 논문 본문은 LFQ를 따른다고만 적고 이 기울기 경로의 처리를 식으로 보이지 않으므로, 재현할 때는 참조하는 LFQ 구현에서 이 부분을 확인해야 한다.

디코더는 노이즈 수준 $t$에서의 rectified flow 속도장을 출력한다.

$$v = d_\theta(x_t, c, t) \tag{3}$$

디코더는 노이즈가 섞인 이미지 $x_t$와 코드 $c$를 받는다. 처리 방식은 인코더가 $(x, c_0)$를 처리하는 방식과 같다. 시간(노이즈 수준) $t$는 각 MMDiT 블록에 AdaLN 변조로 넣는다. 인코더와 디코더는 구조가 대칭이지만 디코더가 훨씬 크고 깊다. 모든 모델은 µP 파라미터화를 쓴다. 덕분에 탐색용 소형 설정에서 찾은 하이퍼파라미터를 확대 설정으로 옮길 수 있다.

![FlowMo 구조: 인코더가 패치화한 이미지로부터 잠재 ĉ를 만들고, 양자화된 c와 노이즈 수준 t, 노이즈 이미지 x_t를 받은 디코더가 속도 v를 출력한다](/assets/img/posts/flow-to-the-mode-mode-seeking-diffusion-autoenco/figure3.png){: w="800" }
_그림 1. FlowMo 구조(원문 Figure 3). 이미지는 2차원 격자가 아닌 1차원 잠재 토큰 열로 압축되고, 디코더는 그 코드를 조건으로 속도를 예측한다._

잠재 코드의 정보량은 BPP(bits per pixel)로 잰다. 잠재 토큰 열 길이를 $S$, 토큰 어휘 크기를 $V$라 하면 256×256 이미지의 BPP는 $S\log_2 V / 256^2$이다. 비트가 많을수록 복원 성능은 오른다. 그래서 BPP가 다른 토크나이저끼리는 직접 비교할 수 없다.

저자들은 비교 대상의 BPP에 맞춰 두 모델을 만든다. FlowMo-Lo는 OpenMagViT-V2에 맞춘 0.0703 BPP이고, 표 1 기준 이미지당 256개 토큰과 $2^{18}$ 어휘를 쓴다. FlowMo-Hi는 [LlamaGen-32](/posts/autoregressive-model-beats-diffusion-llama-for-s/)에 맞춘 0.219 BPP이고, 1024개 토큰과 $2^{14}$ 어휘를 쓴다. 두 모델의 구조는 같고 토큰 수나 어휘 크기만 다르다.

## Stage 1A: 노이즈에서 데이터로 가는 속도를 회귀하는 모드 매칭

첫 단계의 목표는 두 가지다. 첫째, 양자화된 $c$가 $x$에 대해 최대한 많은 정보를 담게 한다. 둘째, 모델 분포 $p_\theta(x\mid c)$가 참 조건부 분포 $p(x\mid c)$와 같아지게 한다. 인코더와 디코더는 끝단 간으로 함께 학습한다. 이론적 근거로는 선행 확산 오토인코더 연구를 든다. 그 연구에 따르면 끝단 간 확산 목적함수는 비가우시안 디코더 $p(x\mid c)$를 가진 수정된 변분 하한에 해당한다.

노이즈 $z\sim\mathcal N(0, I)$, 데이터 $x\sim p_x$, 시간 $t\sim p_t$, $t\in[0,1]$에 대해 보간 경로를 다음처럼 둔다.

$$x_t = t z + (1-t)x \tag{4}$$

$t=0$이 데이터, $t=1$이 순수 노이즈다. 디코더는 아래 flow matching 목적함수로 학습한다.

$$\mathcal L_{\text{flow}} = \mathbb E\left[\left\lVert x - z - d_\theta\big(x_t, q(e_\theta(x)), t\big)\right\rVert_2^2\right] \tag{5}$$

식 (4)를 $t$로 미분하면 $\mathrm{d}x_t/\mathrm{d}t = z - x$다. 따라서 식 (5)의 회귀 대상 $x - z$는 $t$가 줄어드는 방향, 즉 노이즈에서 데이터로 가는 속도다. 조건 자리에 $q(e_\theta(x))$가 들어 있어 이 손실 하나로 디코더와 인코더가 함께 학습된다. 이 단계를 모드 매칭이라 부르는 이유는 목표가 $p_\theta(x\mid c)$를 $p(x\mid c)$ 전체에 맞추는 데 있기 때문이다.

지각 손실은 디코더의 1-스텝 복원 예측에 건다.

$$\mathcal L_{\text{perc}} = \mathbb E\left[d_{\text{perc}}\big(x,\; x_t + t\, d_\theta(x_t, q(e_\theta(x)), t)\big)\right] \tag{6}$$

두 번째 인자가 왜 복원 예측인지는 식 (4)·(5)에서 확인된다. $d_\theta$가 회귀 대상 $x - z$와 같다고 두고 계산하면 다음과 같다.

$$x_t + t(x - z) = tz + (1-t)x + tx - tz = x$$

즉 $x_t + t\,d_\theta$는 현재 속도 예측이 함의하는 깨끗한 이미지 추정치다. 식 (6)은 샘플링된 노이즈 수준 전반에서 이 추정치에 학습된 지각 거리를 건다. 그 결과 속도 회귀의 L2 오차만으로는 들어오지 않는 지각적 감독이 디코더에 전달되고, 끝단 간 학습을 통해 인코더도 이 감독을 받는다. Stage 1A의 지각 네트워크는 LPIPS-VGG다.

잠재 코드에는 LFQ의 엔트로피 손실과 commitment 손실을 건다.

$$\mathcal L_{\text{ent}} = \mathbb E\big[H(q(\hat c))\big] - H\big(\mathbb E[q(\hat c)]\big) \tag{7}$$

$$\mathcal L_{\text{commit}} = \mathbb E\left[\lVert \hat c - q(\hat c)\rVert_2^2\right] \tag{8}$$

식 (7)을 최소화하면 두 방향으로 작용한다. 표본별 코드 분포의 엔트로피는 낮아지고, 평균 분포의 엔트로피는 높아진다. 개별 입력에는 확정적인 코드를 주면서 전체적으로는 코드를 고르게 쓰게 하는 항으로 읽을 수 있다. 엔트로피 $H$의 구체적인 계산은 LFQ의 정의를 따른다. 식 (8)은 양자화 전 값 $\hat c$가 $\pm1$에서 멀어지지 않게 묶어 양자화 오차를 줄인다. 저자들은 두 손실을 FSQ로 대체할 수도 있지만 LFQ가 조금 더 낫다고 보고한다. Stage 1A의 전체 손실은 다음과 같다.

$$\mathcal L_{\text{flow}} + \lambda_{\text{perc}}\mathcal L_{\text{perc}} + \lambda_{\text{commit}}\mathcal L_{\text{commit}} + \lambda_{\text{ent}}\mathcal L_{\text{ent}} \tag{9}$$

가중치 값은 보충자료에 있다. 그 밖의 학습 조건은 다음과 같다.

- **입력 스케일**: 이미지는 $[-1, 1]$로 스케일한다.
- **노이즈 수준 분포**: Stable Diffusion 3를 따른 logit-normal 분포에서 뽑되 꼬리를 두껍게 만든다. 10%의 경우는 $[0, 1]$ 균등분포에서 $t$를 뽑는다.
- **가이던스용 드롭아웃**: 토크나이저 학습 중 10% 확률로 코드 $c$를 드롭아웃한다. 추론 때 classifier-free guidance를 쓰기 위한 준비다. 클래스 정보는 토크나이저에 넣지 않는다.

![Stage 1A 학습 흐름: 인코더와 디코더가 함께 학습되며 출력에는 L_perc와 L_flow, 잠재 코드에는 L_commit과 L_ent가 걸린다](/assets/img/posts/flow-to-the-mode-mode-seeking-diffusion-autoenco/figure4.png){: w="600" }
_그림 2. Stage 1A(원문 Figure 4). 식 (5)·(6)은 디코더 출력에, 식 (7)·(8)은 잠재 코드에 걸린다._

## Stage 1B: 샘플링 사슬을 역전파해 지각적으로 가까운 모드 남기기

Stage 1A는 $p_\theta(x\mid c)$를 $p(x\mid c)$의 모든 모드에 맞추는 단계였다. Stage 1B는 디코더 분포가 원본과 지각적 유사도가 높은 모드를 찾도록 바꾼다. 인코더는 고정하고, 디코더를 $\mathcal L_{\text{flow}}$와 사후학습 목적함수 $\mathcal L_{\text{sample}}$로 함께 학습한다. 한 스텝의 flow 샘플 갱신 함수는 다음과 같다.

$$d_{t_i}(x_t) = x_t + (t_{i+1} - t_i)\, d_\theta(x_t, c, t_i) \tag{10}$$

$\mathcal L_{\text{sample}}$은 노이즈 $z$에서 출발해 $n$번 갱신한 샘플과 원본 사이의 지각 거리다. Stage 1B의 전체 손실은 식 (12)다.

$$\mathcal L_{\text{sample}} = \mathbb E\left[d_{\text{perc}}\big(x,\; d_{t_n}\circ d_{t_{n-1}}\circ\cdots\circ d_{t_1}(z)\big)\right] \tag{11}$$

$$\mathcal L_{\text{flow}} + \lambda_{\text{sample}}\mathcal L_{\text{sample}} \tag{12}$$

$\mathcal L_{\text{sample}}$은 확률 흐름 ODE를 적분한 결과를 미분한다. 따라서 $n$번의 디코더 호출을 모두 역전파해야 한다. 저자들은 다음과 같이 처리한다.

- **메모리**: 사슬 역전파의 메모리는 gradient checkpointing으로 감당한다.
- **시간 격자**: 학습 중 적분 시간 $t_1,\dots,t_n$을 무작위로 뽑는다. 테스트 때 다른 시간 격자를 실험할 수 있게 하기 위해서다.
- **스텝 수**: 학습에는 $n=8$을 쓴다. 샘플링 때 다른 $n$으로도 잘 일반화된다고 보고한다.

저자들은 이 단계가 샘플링 사슬 전체를 역전파하므로 계산 비용이 크다고 밝힌다. 최종 모델의 사후학습은 약 1 에폭이다.

저자들은 $\lambda_{\text{sample}}$을 특히 중요한 값으로 꼽고 0.01을 쓴다. 값이 너무 작으면 네트워크가 Stage 1A에서 얻은 지각적 특징을 잊어 rFID가 나빠진다. 너무 크면 디코더가 $d_{\text{perc}}$에 과적합하는 보상 해킹(reward hacking)이 생기거나 학습이 발산한다. 앞쪽 실패는 식 (12)의 구성으로도 읽을 수 있다. 식 (12)에는 $\mathcal L_{\text{perc}}$가 없으므로, $\lambda_{\text{sample}}$을 줄이면 목적함수가 지각 감독 없이 $\mathcal L_{\text{flow}}$ 위주로 남는다.

지각 네트워크도 단계마다 다르다. Stage 1A는 LPIPS-VGG, Stage 1B는 MaskBiT를 따라 ResNet을 쓴다. 저자들은 보충자료의 ablation을 근거로 든다. ResNet을 $\mathcal L_{\text{perc}}$처럼 1-스텝 예측에만 적용하면 효과가 없고, 사슬 전체를 거치는 사후학습이 필요하다는 것이다.

샘플링 사슬을 통한 역전파는 확산 모델 사후학습 계열에서 온 기법이다. 이 계열에서 DDPO·DPOK는 강화학습 목적함수로, DRAFT·AlignProp는 샘플링 사슬 역전파로 미적 품질 같은 속성을 주입했다. FlowMo는 후자의 역전파 방식을 rectified flow의 연속 노이즈 스케줄과 이미지 토큰화 설정에 맞췄다. 여기서 보상 역할은 원본 이미지와의 지각 거리가 맡는다.

식 (10)을 구현할 때는 시간 방향의 부호를 식 (4)에 맞춰야 한다. 식 (11)은 노이즈 $z$에 $d_{t_1}$부터 적용하므로 $t_1$이 노이즈 끝이고 격자는 감소한다. 식 (4)에서 격자점 $t_i$에서 $t_{i+1}$로 정확히 이동하면 다음과 같다.

$$x_{t_{i+1}} - x_{t_i} = (t_{i+1} - t_i)(z - x) = (t_i - t_{i+1})(x - z)$$

식 (5)에 따라 $d_\theta$는 $x - z$를 예측하므로, 이와 일관된 오일러 갱신은 $x_{t_i} + (t_i - t_{i+1})\,d_\theta(x_{t_i}, c, t_i)$이고 감소 격자에서 이 계수는 양수다. 식 (10)에 적힌 계수 $(t_{i+1} - t_i)$는 감소 격자에서 음수이므로, 문자 그대로 계산하면 갱신이 위 유도와 반대 방향을 향한다. 아래 의사코드는 식 (4)·(5)에 맞춘 부호를 쓰고, 마지막 갱신 $d_{t_n}$에 필요한 $t_{n+1}$은 0으로 두어 사슬이 식 (4)의 데이터 끝점에 닿게 한다.

```python
def euler_step(decoder, x, c, t_cur, t_next):
    # 식 (4) 기준의 부호: t_cur > t_next 이므로 계수 (t_cur - t_next) > 0
    return x + (t_cur - t_next) * decoder(x, c, t_cur)   # decoder는 x - z 방향을 예측

def stage1b_loss(x, z, encoder, decoder, flow_loss, d_perc, n=8, lam_sample=0.01):
    c = q(encoder(x))                     # 인코더는 고정하고 디코더만 갱신한다
    ts = random_decreasing_times(n + 1)   # t_1 = 1 > ... > t_{n+1} = 0, 내부 점은 무작위
    x_hat = z                             # z ~ N(0, I)
    for i in range(n):                    # n번의 디코더 호출을 모두 역전파한다
        x_hat = euler_step(decoder, x_hat, c, ts[i], ts[i + 1])
    L_sample = d_perc(x, x_hat)           # 식 (11): Stage 1B의 지각 네트워크는 ResNet
    return flow_loss(decoder, x, c) + lam_sample * L_sample   # 식 (12)
```

`random_decreasing_times`, `q`, `flow_loss`는 자리표시다. 학습용 무작위 격자의 분포와 끝점 처리는 논문 본문에 나오지 않으며, 의사코드의 $t_1=1$, $t_{n+1}=0$은 $z$에서 출발하는 사슬을 식 (4)의 양 끝점에 맞추기 위한 가정이다. `flow_loss`는 Stage 1A와 같은 식 (5)를 고정된 인코더의 코드로 계산한다.

![Stage 1B 학습 흐름: 고정된 인코더가 만든 c를 조건으로 디코더를 t_1부터 t_n까지 반복 적용하고, 최종 샘플과 원본 사이의 지각 거리 L_sample을 사슬 전체로 역전파한다](/assets/img/posts/flow-to-the-mode-mode-seeking-diffusion-autoenco/figure5.png){: w="600" }
_그림 3. Stage 1B(원문 Figure 5). 인코더는 고정되고, 디코더는 샘플링 사슬 전체를 거친 역전파와 L_flow로 함께 학습된다._

## ρ = 4 이동 시간 격자와 제한 구간 가이던스를 쓰는 샘플러

추론은 $x_1\sim\mathcal N(0, I)$에서 시작한다. 확률 흐름 ODE를 풀어 $p(x\mid c)$에서 샘플링한다.

$$dx_t = v(x_t, t) = d_\theta(x_t, c, t) \tag{13}$$

앞 절과 같은 이유로, 식 (13)은 $t$가 감소하는 방향의 변화량으로 읽어야 식 (4)·(5)와 부호가 맞는다. 시간 격자는 이동(shift) 하이퍼파라미터 $\rho$로 정한다.

$$(t_1,\dots,t_n) = \left(\left(\tfrac{n}{n}\right)^\rho, \left(\tfrac{n-1}{n}\right)^\rho, \dots, \left(\tfrac{1}{n}\right)^\rho\right) \tag{14}$$

$\rho$ 값에 따라 격자는 다음과 같이 달라진다.

- **$\rho=1$**: 균등 간격의 일반 rectified flow 샘플러다.
- **$\rho>1$**: $0<k/n<1$에 $\rho>1$ 거듭제곱을 취하면 값이 작아진다. 그래서 격자점은 $t=0$ 쪽으로 몰린다. 첫 구간 $1 - ((n-1)/n)^\rho$는 균등 간격 $1/n$보다 넓어진다.
- **$\rho\to\infty$**: $t_1 = 1$을 뺀 모든 격자점이 0으로 간다. $t=1$에서 큰 한 스텝을 밟는 것과 같고, 저자들은 이를 $c$로부터 $x$를 회귀하는 것에 대응시킨다.

이 대응은 식 (6)과 직접 연결된다. $t=1$에서는 $x_1 = z$다. 따라서 $t=1$에서 0까지 한 번에 가는 오일러 스텝은 $z + d_\theta(z, c, 1)$이다. 이는 식 (6)이 $t=1$에서 지각 손실을 거는 1-스텝 예측 $x_t + t\,d_\theta$와 같은 식이다. 앞 절의 부호를 맞췄는지 점검할 때도 이 일치를 쓸 수 있다.

FlowMo는 $\rho=4$를 쓴다. 저자들의 설명은 두 가지다. $t=1$ 근처에서 큰 스텝을 밟아 샘플을 $p(x\mid c)$의 평균 쪽으로 모은다. 동시에 낮은 노이즈 구간에도 샘플링 연산을 상당히 남기는데, 선행 연구가 이 구간이 rFID에 중요하다고 보였다. 저자들은 이 샘플러가 rFID와 PSNR을 모두 크게 개선한다고 보고한다. 사후학습이 원본과 가까운 모드를 학습으로 고른다면, 이 샘플러는 추론 시점에 같은 방향으로 분포를 치우치게 한다.

저자들은 GAN 토크나이저와 달리 classifier-free guidance와, 제한된 시간 구간에만 가이던스를 거는 guidance interval을 활용할 수 있다는 점을 FlowMo의 이점으로 든다. FlowMo는 classifier-free guidance를 제한된 구간에서 적용하며, 이를 위해 앞서 학습 때 10% 확률로 $c$를 드롭아웃해 두었다. 아래 복원 루프는 가이던스를 생략하고 시간 격자와 갱신만 보인다. 논문은 복원에 $n=25$ 스텝을 쓴다.

```python
def shifted_grid(n, rho):
    # 식 (14): t_1 = 1(순수 노이즈)에서 감소해 t_n = (1/n)**rho
    return [((n - k) / n) ** rho for k in range(n)]

def reconstruct(decoder, c, z, n=25, rho=4.0):
    ts = shifted_grid(n, rho) + [0.0]     # t_{n+1} = 0: 식 (4)의 데이터 끝점
    x = z                                 # x_1 ~ N(0, I)
    for i in range(n):
        x = euler_step(decoder, x, c, ts[i], ts[i + 1])   # 가이던스 적용은 생략
    return x
```

## 0.07·0.22 BPP에서의 ImageNet-1K 재구성 비교

모든 토크나이저는 ImageNet-1K로 학습한다. 평가는 검증 세트를 256×256에서 인코딩·복원해 rFID, PSNR, SSIM, LPIPS로 잰다.

탐색 실험과 뒤의 Stage 1A ablation(표 3)은 패치 크기 8, hidden 차원 768 설정을 썼다. 최종 FlowMo-Lo·Hi는 8×H100 노드 한 대에서 확대 설정으로 학습했다. 패치 크기는 4로 줄이고 디코더의 hidden 차원만 1152로 키웠으며, 나머지 하이퍼파라미터는 µP로 그대로 옮겼다. 사전학습은 FlowMo-Lo 130 에폭, FlowMo-Hi 80 에폭이고, 사후학습은 둘 다 약 1 에폭이다. 배치 크기는 128, 학습률은 $10^{-4}$다.

학습 안정화 설정은 다음과 같다.

- **가중치 정규화**: [EDM2](/posts/analyzing-and-improving-the-training-dynamics-of/)를 따라 인코더·디코더 MLP 블록의 가중치 행렬을 매 스텝 강제로 정규화한다. 활성값과 가중치 행렬이 폭주하는 것을 막기 위해서다.
- **정밀도와 옵티마이저**: bfloat16 정밀도에서 Adam $(\beta_1,\beta_2) = (0.9, 0.95)$를 쓴다. 더 높은 $\beta_2$는 불안정했고, 저자들은 bfloat16 정밀도나 긴 트랜스포머 시퀀스 길이를 원인의 가능성으로 든다.
- **인코더 학습률**: 200,000 스텝 이후 0으로 둔다.
- **EMA**: 가중치 지수이동평균(EMA) 비율은 0.9999다.

| BPP | 모델 | 이미지당 토큰 | 어휘 크기 | rFID↓ | PSNR↑ | SSIM↑ | LPIPS↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.006 | TiTok-L-32 | 32 | $2^{12}$ | 2.21 | 15.60 | 0.359 | 0.322 |
| 0.012 | TiTok-B-64 | 64 | $2^{12}$ | 1.70 | 16.80 | 0.407 | 0.252 |
| 0.023 | TiTok-S-128 | 128 | $2^{12}$ | 1.71 | 17.52 | 0.437 | 0.210 |
| 0.055 | LlamaGen-16 | 256 | $2^{14}$ | 2.19 | 20.67 | 0.589 | 0.132 |
|  | MaskBiT† | 256 | $2^{14}$ | 1.37 | 21.5 | 0.56 | - |
| 0.062 | Cosmos DI-16x16 | 256 | $\approx 2^{16}$ | 4.40 | 19.98 | 0.536 | 0.153 |
| 0.070 | OpenMagViT-V2 | 256 | $2^{18}$ | 1.17 | 21.63 | 0.640 | 0.111 |
|  | **FlowMo-Lo** | 256 | $2^{18}$ | 0.95 | 22.07 | 0.649 | 0.113 |
| 0.203 | ViT-VQGAN† | 1024 | $2^{13}$ | 1.28 | - | - | - |
| 0.219 | LlamaGen-32 | 1024 | $2^{14}$ | 0.59 | 24.44 | 0.768 | 0.064 |
|  | **FlowMo-Hi** | 1024 | $2^{14}$ | 0.56 | 24.93 | 0.785 | 0.073 |
| 0.249 | Cosmos DI-8x8 | 1024 | $\approx 2^{16}$ | 0.87 | 24.82 | 0.763 | 0.072 |

_표 1. ImageNet-1K 검증 세트 256×256 재구성 결과(원문 Table 1). BPP 칸이 빈 행은 바로 위 행과 같은 BPP 그룹이다. †는 원 논문에서 가져온 수치다._

이 표는 같은 BPP 그룹 안에서 읽어야 한다.

- **0.070 그룹**: FlowMo-Lo는 OpenMagViT-V2와 토큰 수·어휘 크기가 같다. rFID는 1.17에서 0.95로 낮고, PSNR은 21.63에서 22.07로, SSIM은 0.640에서 0.649로 높다.
- **0.219 그룹**: FlowMo-Hi는 LlamaGen-32와 비교해 rFID가 0.59에서 0.56으로 낮다. PSNR은 24.44에서 24.93으로, SSIM은 0.768에서 0.785로 높다.
- **예외인 LPIPS**: FlowMo-Lo의 LPIPS는 0.113으로 OpenMagViT-V2의 0.111보다 높다. FlowMo-Hi도 0.073으로 LlamaGen-32의 0.064보다 높다. 저자들도 LPIPS에서는 FlowMo가 여전히 뒤처지는 경향이 있다고 인정한다.

![BPP 대비 rFID 비교: 이산 토크나이저들을 압축률(가로축)과 재구성 rFID(세로축)로 배치하고, FlowMo-Lo와 FlowMo-Hi를 각 BPP 구간의 기준선과 함께 표시한 그래프](/assets/img/posts/flow-to-the-mode-mode-seeking-diffusion-autoenco/figure1.png){: w="560" }
_그림 4. 이산 토크나이저의 BPP-rFID 비교(원문 Figure 1). 가로축은 BPP, 세로축은 rFID이며, 세로축은 4.15 위에서 끊어 Cosmos 16x16을 표시한다. rFID는 압축률과 맞바꾸는 관계이므로 같은 BPP 부근끼리 비교한다._

동시기 연구 DiTo는 연속 잠재 공간의 확산 오토인코더 토크나이저를 다룬다. 이 비교만을 위해 저자들은 연속 잠재 공간 버전의 FlowMo를 따로 학습했다. 인코더 마지막 층에 LayerNorm을 두고 DiTo가 제안한 "noise sync" 증강을 썼다. 전체 잠재 크기는 256개 토큰, 토큰 차원 16으로 맞췄다.

| 모델 | rFID↓ | PSNR↑ | SSIM↑ | LPIPS↓ |
|---|---:|---:|---:|---:|
| DiTo† | 0.78 | 24.10 | 0.706 | 0.102 |
| FlowMo(연속 잠재) | 0.65 | 26.61 | 0.791 | 0.054 |

_표 2. DiTo와의 비교(원문 Table 3). †는 원 논문 수치다._

DiTo 수치는 원 논문에서 가져온 값이고, 이 FlowMo는 표 1의 이산 토큰 모델과 별도로 학습한 연속 잠재 모델이다. 이 조건에서 네 지표 모두 FlowMo 쪽이 낫다.

## Stage 1A·1B ablation에서 rFID와 PSNR이 갈리는 설계 선택

Stage 1A ablation은 µP 폭을 줄인 설정(패치 크기 8, hidden 768)에서 수행했다. 따라서 절대 수치는 표 1과 비교할 수 없고, 같은 표 안의 기준 행과 비교해야 한다.

| 설정 | rFID↓ | PSNR↑ | LPIPS↓ |
|---|---:|---:|---:|
| FlowMo (축소 설정, 기준) | 2.87 | 20.71 | 0.15 |
| 패치 크기 두 배 | 6.39 | 19.94 | 0.17 |
| MSE로 학습한 인코더 | 3.82 | 21.40 | 0.15 |
| 지각 손실 제거 | 13.86 | 22.11 | 0.21 |
| FSQ 양자화 | 3.14 | 21.31 | 0.14 |
| 일반 logit-normal 스케줄 | 4.08 | 16.45 | 0.21 |
| 이동 샘플러 제거 | 3.42 | 20.25 | 0.16 |
| 가이던스 제거 | 3.28 | 20.67 | 0.16 |

_표 3. Stage 1A ablation(원문 Table 4). 모든 변형이 기준 행보다 rFID가 나쁘다._

이 표에서 가장 큰 변화는 지각 손실을 뺀 행이다. rFID는 2.87에서 13.86으로 나빠지지만 PSNR은 20.71에서 22.11로 표 안에서 가장 높다. 다른 두 행도 rFID와 PSNR이 반대로 움직인다.

- **MSE로 학습한 인코더**: 선행 확산 오토인코더들이 탐색한 방식에 해당하는 행이다. 먼저 MSE나 LPIPS 회귀로 오토인코더를 학습하고, 고정된 특징을 확산 디코더의 조건으로 쓴다. PSNR은 21.40으로 기준보다 높지만 rFID는 3.82로 나쁘다. 저자들은 최고 rFID를 위해서는 전체 시스템을 모든 노이즈 수준에서 끝단 간으로 학습해야 한다고 설명한다. 그래야 잠재 코드가 모든 노이즈 수준의 속도 추정에 도움이 되는 특징을 담는다는 것이다.
- **FSQ 양자화**: 최종 학습 손실과 쌍별(pairwise) 지표는 조금 더 좋다. 그러나 가장 중요하게 보는 rFID는 3.14로 나쁘다. 저자들은 다른 양자화 기법도 시도했지만 LFQ가 가장 좋았다고 적는다.

즉 기준 설정은 PSNR이 가장 높은 설정이 아니다. 지각 손실 제거(22.11), MSE 인코더(21.40), FSQ(21.31) 행이 모두 기준(20.71)보다 PSNR이 높다. 저자들은 원문 Table 4 캡션에서 지각 품질과의 상관을 이유로 rFID를 우선한다고 밝힌다.

노이즈 스케줄을 일반 logit-normal로 바꾸면 rFID는 4.08, PSNR은 16.45로 함께 나빠지고, 이 PSNR은 표에서 가장 낮다. 복원 이미지의 색도 바랜다. 저자들의 설명은 이렇다. logit-normal은 양 끝점 $t\in\{0,1\}$에 확률 질량을 주지 않는다. 그런데 FlowMo는 조건 신호가 매우 강하므로 순수 노이즈 지점 $t=1$에서의 속도 추정이 결정적이다. 식 (14)의 격자는 항상 $t_1 = 1$에서 첫 평가를 하고 $\rho=4$에서는 첫 스텝이 넓다. 따라서 이 지점의 추정 오차가 복원 전체에 크게 반영된다고 해석할 수 있다.

![noise schedule ablation: 원본 이미지와, 일반 logit-normal 스케줄로 학습한 모델의 색이 바랜 복원 결과](/assets/img/posts/flow-to-the-mode-mode-seeking-diffusion-autoenco/figure7.jpg){: w="560" }
_그림 5. 일반 logit-normal 스케줄로 학습했을 때의 변색(원문 Figure 7). 10% 균등 샘플링으로 꼬리를 두껍게 하지 않으면 이런 복원이 나온다._

패치 크기, 이동 샘플러, 가이던스 행도 rFID와 PSNR이 함께 나빠진다. 패치 크기를 두 배로 키우면 rFID 6.39, PSNR 19.94, LPIPS 0.17로 세 지표가 모두 기준보다 나쁘다. 픽셀 공간 확산 트랜스포머에서 작은 패치가 중요하다는 선행 관찰과 맞고, 최종 모델은 탐색 설정의 8보다 작은 4를 쓴다. 이동 샘플러를 빼고 균등 간격 격자로 적분하면 rFID는 2.87에서 3.42로, PSNR은 20.71에서 20.25로 나빠진다. 앞 절에서 이 샘플러가 rFID와 PSNR을 모두 개선한다고 한 서술이 이 행과 대응한다. 제한된 구간의 가이던스를 빼면 rFID는 2.87에서 3.28로 나빠지고, PSNR은 20.71에서 20.67이다. 두 행 모두 LPIPS는 0.15에서 0.16이 된다. 이 두 행의 rFID 3.42와 3.28은 rFID 열세 때문에 채택되지 않은 FSQ 행의 3.14보다도 나쁘다. 이 축소 설정의 ablation에서는 샘플러와 가이던스 설정이 양자화 방식 못지않게 rFID를 움직였다.

Stage 1B의 효과는 표 4가 보인다.

| 모델 | rFID↓ | PSNR↑ | LPIPS↓ |
|---|---:|---:|---:|
| FlowMo-Lo | 1.10 | 21.38 | 0.134 |
| FlowMo-Lo (사후학습) | 0.95 | 22.07 | 0.113 |
| FlowMo-Hi | 0.73 | 24.02 | 0.086 |
| FlowMo-Hi (사후학습) | 0.56 | 24.93 | 0.073 |

_표 4. Stage 1B ablation(원문 Table 5)._

사후학습으로 두 모델 모두 세 지표가 개선된다. 추가된 목적함수가 지각 손실인데도 PSNR까지 오른다는 점을 저자들도 짚는다.

사후학습 행의 수치는 표 1의 FlowMo-Lo·Hi 수치와 같다. 따라서 사후학습 전 행은 같은 최종 모델의 Stage 1A 직후 값으로 읽을 수 있고, 표 1의 비교 대상과 나란히 놓을 수 있다. 사후학습 전 FlowMo-Lo는 rFID 1.10으로 OpenMagViT-V2의 1.17보다 이미 낮지만, PSNR 21.38은 21.63보다 낮다. 사후학습 전 FlowMo-Hi는 rFID 0.73으로 LlamaGen-32의 0.59보다 높고, PSNR 24.02도 24.44보다 낮다. 두 BPP 모두에서 rFID와 PSNR을 함께 앞서는 결과는 사후학습을 거친 뒤의 수치다.

![다봉 복원: 원본 이미지, 복원 결과, 복원 분산 히트맵. 분산이 주로 배경에 몰려 있다](/assets/img/posts/flow-to-the-mode-mode-seeking-diffusion-autoenco/figure8.jpg){: w="700" }
_그림 6. 사후학습 후의 다봉 복원(원문 Figure 8). 원본, 복원, 분산 히트맵을 함께 보인다._

그림 6은 모드 탐색이 디코더를 결정적 회귀기로 만들지 않았음을 보여 준다. 복원의 분산이 새가 아닌 배경에 몰려 있다. 저자들은 이를 사후학습 후에도 복원이 다봉 분포로 남되, 지각적으로 중요한 세부를 보존하는 쪽으로 치우친 결과로 설명한다.

## MaskGiT 생성에서 FID로 이어지지 않은 재구성 우위

저자들은 토크나이저가 2단계 생성 모델을 학습하는 데 쓰일 수 있는지도 확인한다. 같은 BPP인 OpenMagViT-V2와 FlowMo-Lo의 토큰 열 위에 각각 [MaskGiT](/posts/maskgit-masked-generative-image-transformer/)을 학습했다. 생성된 토큰은 각 토크나이저로 디코딩해 ImageNet-1K에서 평가했다. MaskGiT 설정은 대부분 MaskGiT와 TiTok에서 가져왔다. 모델 크기, 배치 크기, 학습 길이는 토크나이저 외에 모두 같다. 두 경우 모두 300 에폭, 배치 128, 학습률 $1\times10^{-4}$다.

| 토크나이저 | FID↓ | IS↑ | sFID↓ | Precision↑ | Recall↑ |
|---|---:|---:|---:|---:|---:|
| OpenMagViT-V2 | 3.73 | 241 | 10.66 | 0.80 | 0.51 |
| FlowMo-Lo | 4.30 | 274 | 10.31 | 0.86 | 0.47 |

_표 5. MaskGiT 생성 결과(원문 Table 2). 같은 BPP의 두 토크나이저 위에 같은 설정으로 학습했다._

FlowMo-Lo는 IS·sFID·Precision에서 앞서고 FID와 Recall에서 뒤진다. 저자들은 이 결과를 "일부 생성 지표만 개선된다"고 정리하고, 토크나이저 품질과 생성 품질 사이에 복잡한 상호작용이 있다고 적는다. 기여 목록에서도 기존 토크나이저 기반 생성 모델과 "맞먹지만 넘어서지는 못한다"고 쓴다. Precision이 오르고 Recall이 내려간 양상이 Stage 1B의 모드 선택과 관련되는지는 본문에서 다루지 않는다.

이 비교의 학습 예산은 최신 생성 모델보다 작다. 저자들에 따르면 최신 생성 모델은 배치 1,024~2,048로 1,000~1,080 에폭 학습한다. 저자들은 그만한 자원이 없다고 밝히고, 이 실험의 목적은 생성 최고 성능이 아니라 두 잠재 공간을 공정하게 비교하는 데 있다고 설명한다.

![MaskGiT 생성 예시: 위는 OpenMagViT-V2, 아래는 FlowMo-Lo 토크나이저 위에서 학습한 MaskGiT의 생성 이미지](/assets/img/posts/flow-to-the-mode-mode-seeking-diffusion-autoenco/figure6.jpg){: w="800" }
_그림 7. 두 토크나이저 위의 MaskGiT 생성 예시(원문 Figure 6, CFG=10.0). 위아래 두 묶음에서 같은 위치의 이미지는 클래스 인덱스가 같다._

## 25회 디코더 순전파와 256×256 단일 벤치마크라는 범위

저자들이 꼽는 가장 큰 한계는 추론 시간이다. 양자화된 코드 하나에서 복원 이미지를 얻으려면 디코더를 여러 번 순전파해야 하고, 논문은 $n=25$ 스텝을 쓴다. 게다가 이 디코더는 인코더보다 훨씬 크고 깊은 쪽이다. 학습에서는 Stage 1B의 사슬 역전파가 비용을 더한다. FlowMo는 적대 손실의 조정 부담을 덜어낸 대신, 복원마다 드는 다회 디코딩 비용과 사후학습 가중치 $\lambda_{\text{sample}}$에 대한 민감도를 떠안은 구조로 볼 수 있다. 학습 길이에 대해 저자들은 사전학습 동안 rFID가 포화되지 않았다고 적는다. 더 길게 학습하면 자원이 더 들지만 성능이 더 좋아질 가능성이 크다고 본다.

적용 범위도 함께 읽어야 한다. 본문에 보고된 재구성·생성 실험은 모두 ImageNet-1K 256×256에서 이뤄졌다. 이산 토큰 설정은 0.07과 0.22 BPP 두 구간이고, 생성 비교는 축소된 학습 예산의 MaskGiT 하나다. 다른 해상도나 모달리티로의 확장은 본문에 보고된 실험에 포함되어 있지 않다. 1차원 잠재 코드를 쓰는 트랜스포머 토크나이저가 큰 데이터·모델 규모에서 효율과 유연성을 줄 것이라는 전망도 저자들의 기대로 제시된다. 이 논문의 실험으로 확인된 것은 아니다.
