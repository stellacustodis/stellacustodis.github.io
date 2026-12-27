---
title: "Diffusion Transformers with Representation Autoencoders"
seo_title: "RAE 논문 리뷰: 표현 오토인코더 잠재에서 DiT 학습하기"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/diffusion-transformers-with-representation-autoe/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-transformer, representation-autoencoder, latent-diffusion, flow-matching]
description: "사전학습 표현 인코더를 고정하고 ViT 디코더만 학습한 표현 오토인코더(RAE) 잠재에서 DiT를 학습시키기 위한 폭·노이즈 스케줄·디코더 처방을 정리한다. 얕고 넓은 DDT 헤드를 붙인 DiTDH는 ImageNet 256×256에서 가이던스 없이 FID 1.51, AutoGuidance로 1.13을 기록한다."
related: [dit, repa, ldm, sd3, dinov2-learning-robust-visual-features-without-s, masked-autoencoders-are-scalable-vision-learners, flow-matching]
paper:
  authors: "Boyang Zheng, Nanye Ma, Shengbang Tong, Saining Xie"
  venue: "ICLR 2026"
  presentation: "Poster"
  institutions: ["New York University"]
  notable_authors: ["Saining Xie"]
---

Diffusion Transformers with Representation Autoencoders는 잠재 확산(latent diffusion)에서 거의 바뀌지 않던 오토인코더를 교체한다. 새 오토인코더는 표현 오토인코더(Representation Autoencoder, RAE)다. [DINOv2](/posts/dinov2-learning-robust-visual-features-without-s/)·SigLIP2·[MAE](/posts/masked-autoencoders-are-scalable-vision-learners/) 같은 사전학습 표현 인코더를 고정하고 ViT 디코더만 학습하며, 그 결과 잠재 토큰은 384~1024차원이 된다. 논문은 이 고차원 잠재에서 표준 [DiT](/posts/dit/)가 제대로 학습되지 않는 원인을 모델 폭, 노이즈 스케줄, 디코더 강건성으로 나눠 처방한다. 얕고 넓은 헤드를 붙인 $\text{DiT}^{\text{DH}}$는 보조 정렬 손실 없이 ImageNet 256×256에서 가이던스 없이 FID 1.51을 기록한다. AutoGuidance를 쓰면 256×256과 512×512 모두 1.13이다.

## 4채널 SD-VAE 잠재를 압축 없는 표현 토큰으로 바꾸는 RAE

SD-VAE는 256² 이미지를 32²×4 잠재로 압축한다. 초록과 서론이 꼽는 이 설계의 한계는 세 가지다.

- 오래된 합성곱 백본이 구조의 단순성을 해치고, 연산 면에서도 비효율적이다.
- 채널 방향으로 강하게 압축한 저차원 잠재는 담을 수 있는 정보량이 적다.
- 재구성 목적만으로 학습한 잠재는 국소 외형은 담지만, 확산 모델의 일반화와 생성 성능에 필요한 전역 의미 구조가 부족하다.

잠재 품질을 높이려는 최근 시도는 [REPA](/posts/repa/)처럼 외부 표현 인코더와의 정렬을 덧붙이는 간접 방식이었다. 그만큼 학습 단계와 보조 손실, 튜닝 부담이 늘었다.

| 접근 | 표현 인코더를 쓰는 방식 | 잠재 공간 |
|---|---|---|
| VA-VAE | VAE 잠재를 사전학습 표현 인코더에 정렬 | 압축된 VAE 잠재 |
| REPA | DiT 중간 특징을 표현 인코더 특징에 정렬 | VAE 잠재 |
| DDT | DiT를 인코더–디코더로 나누고 REPA식 지도 추가 | VAE 잠재 |
| ReDi | VAE 잠재와 DINOv2 특징의 PCA 성분을 함께 생성 | VAE 잠재 + PCA 성분 |
| VFMTok, DiGIT | 표현 인코더 특징을 벡터 양자화해 AR 토크나이저로 사용 | 이산 토큰 |
| UniLIP | InternViT를 대규모로 추가 미세조정하고 1스텝 합성곱 디코더 부착 | 미세조정된 표현 |
| RAE | 인코더 고정, ViT 디코더만 학습, 정렬 손실 없음 | 압축 없는 표현 토큰 |

표현 인코더를 잠재 공간 자체로 쓰지 않은 배경에는 두 통념이 있다. 첫째, 의미를 학습한 인코더는 고수준 정보에 치우쳐 픽셀 수준 재구성에 맞지 않는다. 둘째, 확산 모델은 고차원 잠재에서 잘 학습되지 않는다. 논문은 재구성 실험과 DiT 설계 수정으로 두 통념이 틀릴 수 있음을 보인다.

입력 $\mathbf{x}\in\mathbb{R}^{3\times H\times W}$를 패치 크기 $p_e$, 은닉 차원 $d$인 고정 인코더 $E$에 넣으면 채널 $d$짜리 토큰이 $N=HW/p_e^2$개 나온다. 패치 크기 $p_d$인 ViT 디코더 $D$는 이 토큰을 $3\times H\frac{p_d}{p_e}\times W\frac{p_d}{p_e}$ 크기 이미지로 되돌린다. 기본값 $p_d=p_e$에서는 입력 해상도가 그대로 복원된다. 256×256 실험에서 인코더는 256개 토큰을 내는데, 이는 SD-VAE 잠재를 쓰는 기존 DiT 계열 대부분과 같은 토큰 수다.

인코더 후보는 세 가지다.

- 자기증류(self-distillation) 기반 자기지도 모델 DINOv2-B($p_e=14$, $d=768$)
- 언어 지도 모델 SigLIP2-B($p_e=16$, $d=768$)
- 마스크 오토인코더 MAE-B($p_e=16$, $d=768$)

DINOv2는 S·B·L($d$ = 384, 768, 1024) 크기를 함께 비교한다. 이 절의 $d$는 인코더 채널 수다. 원문 3절부터는 같은 글자 $d$가 DiT 폭을 가리키고, 토큰 차원은 $n$으로 쓴다.

디코더는 VAE 학습 관행대로 L1, LPIPS, 적대 손실을 섞어 학습한다.

$$
\mathbf{z}=E(\mathbf{x}),\quad \hat{\mathbf{x}}=D(\mathbf{z}),\qquad
\mathcal{L}_{rec}(\mathbf{x})=\omega_L\,\mathrm{LPIPS}(\hat{\mathbf{x}},\mathbf{x})+\mathrm{L1}(\hat{\mathbf{x}},\mathbf{x})+\omega_G\,\lambda\,\mathrm{GAN}(\hat{\mathbf{x}},\mathbf{x})
$$

$\omega_L=1$, $\omega_G=0.75$다. $\lambda$는 재구성 손실과 적대 손실의 크기를 맞추는 적응 가중치이며, 부록 C.2는 다음과 같이 정의한다.

$$
\lambda=\frac{\lVert\nabla_{\hat{\mathbf{x}}}\mathcal{L}_{rec}\rVert}{\lVert\nabla_{\hat{\mathbf{x}}}\mathrm{GAN}(\hat{\mathbf{x}},\mathbf{x})\rVert+\epsilon}
$$

분자의 $\mathcal{L}_{rec}$는 $\lambda$를 포함하는 전체 손실과 같은 기호로 적혀 있다. 따라서 분자에 GAN 항이 들어가는지는 식만으로 정해지지 않으며, 구현할 때 확인해야 한다.

결과를 좌우하는 구현 세부는 부록 C에 있다.

- **인코더 출력 정규화**: [CLS]·[REG] 토큰을 버리고 패치 토큰만 남긴다. 그다음 토큰마다 채널 방향 평균 0·분산 1이 되도록 레이어 정규화를 적용한다. 사용한 인코더는 모두 마지막 블록 뒤에 레이어 정규화를 둔 표준 ViT다. 따라서 실제로는 그 정규화의 아핀(affine) 파라미터만 걷어내면 된다. 저자들은 이 조작이 선형 변환이라 표현 품질에 영향을 주지 않는다고 설명한다.
- **DINOv2의 패치 크기 불일치**: DINOv2(레지스터 포함 버전)는 $p_e=14$ 변형만 제공한다. 그래서 입력을 224×224로 보간하고 $p_d=16$으로 둔다. 위 출력 크기 식에 따라 이 조합은 256개 토큰에서 256×256 이미지를 복원한다. 기본 인코더인 DINOv2에서는 기본값 $p_d=p_e$가 성립하지 않는다는 뜻이다.
- **디코더**: ImageNet-1K로 학습하며, 입력 이미지를 384×384로 리사이즈한 뒤 256×256으로 무작위 크롭한다. MAE를 따라 학습 가능한 [CLS] 토큰을 디코더 입력 앞에 붙이고, 디코딩 후 버린다.
- **판별기**: StyleGAN-T 설계를 대부분 따르되 Dino-S/16 대신 고정된 Dino-S/8을 쓴다. 저자들은 이 선택이 학습을 안정시키고 디코더가 적대적 패치를 만드는 것을 막았다고 보고한다. 가상 배치 정규화 대신 표준 배치 정규화를 쓴다. 판별기에 넣기 전 입력을 224×224로 보간하고, Zhao et al. (2020)의 미분 가능한 증강을 기본 하이퍼파라미터로 적용한다.
- **최적화 설정과 손실 투입 시점(Table 12)**: 디코더와 판별기 모두 다음 설정을 쓴다.
  - Adam(betas (0.5, 0.9), weight decay 0)
  - 학습률 $2\times10^{-4}$에서 $2\times10^{-5}$로 코사인 감소
  - 배치 512, 워밍업 1 에폭

  손실은 단계적으로 켜진다. LPIPS는 0 에폭부터, 판별기 학습은 6 에폭부터, 디코더의 적대 손실은 8 에폭부터 적용된다. 디코더는 16 에폭, 판별기는 10 에폭 학습한다.

연산량도 줄어든다. 디코더 ViT-XL은 106.7 GFLOPs로, 310.4 GFLOPs인 SD-VAE 디코더보다 가볍다(Table 1b). 확산 쪽 비용은 거의 늘지 않는다. RAE에는 패치 크기 1을 써서 시퀀스 길이가 256이 되고, 이는 VAE(패치 2)·픽셀(패치 16) 입력과 같은 길이다. 따라서 DiT 본체의 연산량은 세 입력에서 동일하다. 채널 수 차이는 첫 층의 선형 사영이 흡수하며, 패치화 단계는 전체 GFLOPs의 1% 미만이다(부록 D).

![SD-VAE와 RAE(DINOv2-B)의 인코더·디코더 구조와 GFLOPs 비교](/assets/img/posts/diffusion-transformers-with-representation-autoe/figure2.png){: w="800" }
_그림 1. SD-VAE와 RAE(DINOv2-B) 비교(원문 Figure 2). 왼쪽 붉은 블록이 SD-VAE, 오른쪽 푸른 블록이 RAE다. SD-VAE는 합성곱 백본으로 강하게 다운·업샘플링하고, RAE는 압축 없는 ViT 구조다. 256×256 이미지 한 장 기준으로 SD-VAE는 인코더에서 약 6배, 디코더에서 약 3배 많은 GFLOPs를 쓴다._

## 재구성 rFID와 생성 gFID가 갈라지는 인코더 선택

세 가지 품질을 따로 잰다. 재구성 품질은 ImageNet 검증셋을 복원한 이미지로 계산한 FID(rFID)다. 표현 품질은 ImageNet-1K 선형 탐침(linear probing) 정확도다. 생성 품질(gFID)은 이 잠재 위에서 학습한 확산 모델의 FID다. 아래 표의 RAE 행은 모두 ViT-XL 디코더를 쓴다.

gFID 열의 DINOv2-B 값 4.81 / 4.28은 DiT-XL에 뒤에서 다룰 차원 의존 노이즈 스케줄 시프트를 적용한 Table 4·5의 값과 같다. 논문은 별도 언급이 없으면 80 에폭 학습을 기본으로 하고, 시프트도 3.2절 이후 모든 실험의 기본값으로 둔다. 따라서 표준 레시피 그대로의 DiT-XL이 낸 23.08(Table 2)과는 조건이 다르다.

| 잠재 | rFID ↓ (Table 1a) | 선형 탐침 Top-1 % (Table 1d) | gFID ↓ 노이즈 증강 전 / 후 (Table 15a) |
|---|---|---|---|
| RAE, DINOv2-B | 0.49 | 84.5 | 4.81 / 4.28 |
| RAE, SigLIP2-B | 0.53 | 79.1 | 6.69 / 4.93 |
| RAE, MAE-B | 0.16 | 68.0 | 16.14 / 8.38 |
| SD-VAE | 0.62 | 8.0 | - |

세 RAE 모두 rFID에서 SD-VAE를 앞서고, MAE-B가 0.16으로 가장 낮다. 디코더를 키우면 rFID가 ViT-B 0.58, ViT-L 0.50, ViT-XL 0.49로 좋아진다. 논문은 ViT-B가 이미 SD-VAE보다 rFID가 낮으면서 GFLOPs는 14배 적고, ViT-XL도 SD-VAE의 3분의 1 비용이라고 정리한다(Table 1b).

반면 인코더 크기는 rFID에 거의 영향이 없다. DINOv2-S·B·L의 rFID는 각각 0.52, 0.49, 0.52다(Table 1c). 논문은 이를 작은 표현 인코더도 디코딩에 필요한 저수준 정보를 충분히 보존한다는 근거로 본다. 인코더를 고정하므로 선형 탐침 정확도는 원래 인코더의 값을 그대로 물려받는다. SD-VAE는 8.0%에 그친다.

![입력 이미지와 RAE(DINOv2-B, SigLIP2-B, MAE-B), SD-VAE의 재구성 예시](/assets/img/posts/diffusion-transformers-with-representation-autoe/figure8.jpg){: w="700" }
_그림 2. 재구성 예시(원문 Figure 8). 왼쪽부터 입력, RAE(DINOv2-B), RAE(SigLIP2-B), RAE(MAE-B), SD-VAE다. 부록 C.3은 세 RAE 모두 만족스러운 재구성 충실도를 보인다고 설명한다._

생성 쪽에서는 순위가 뒤집힌다. rFID가 가장 낮은 MAE-B는 노이즈 증강 전 gFID가 16.14로 가장 나쁘고, DINOv2-B가 가장 좋다. 저자들은 이를 근거로 낮은 rFID가 반드시 좋은 이미지 토크나이저를 뜻하지는 않는다고 결론짓고, DINOv2-B를 기본 인코더로 정한다.

부록 M은 이 차이를 tSNE로 들여다본다. ImageNet 검증셋 100개 클래스(클래스당 50장)를 시각화했다. 특징은 MAE·DINOv2에서는 [CLS] 토큰으로, SigLIP2·SD-VAE에서는 패치 토큰 전역 풀링으로 뽑았다. 클래스 분리도는 SD-VAE < MAE < SigLIP2 < DINOv2 순이다. 저자들은 이 분리도와 학습 난이도의 연결을 직관으로 제시한다. 클래스 군집이 잘 나뉠수록 클래스 조건부 속도장이 클래스 안에서는 일관되고 클래스 사이에서는 구별되어 확산 학습이 쉬워진다는 것이다.

![SD-VAE, MAE, SigLIP2, DINOv2 특징의 tSNE 시각화](/assets/img/posts/diffusion-transformers-with-representation-autoe/figure10.jpg){: w="700" }
_그림 3. 인코더별 특징의 tSNE(원문 Figure 10). 왼쪽부터 SD-VAE, MAE-B, SigLIP2-B, DINOv2-B다. rFID와 gFID 순위가 갈라지는 현상에 대해 논문이 제시하는 정성적 근거다._

## 표준 DiT가 RAE 잠재에서 실패하는 세 갈래 가설

생성 모델은 선형 보간 flow matching으로 학습한다. 데이터(여기서는 RAE 잠재) $\mathbf{x}\sim p(\mathbf{x})$, $\boldsymbol\varepsilon\sim\mathcal{N}(0,\mathbf{I}_n)$, $t\in[0,1]$에 대해 다음을 정의한다.

$$
\mathbf{x}_t=(1-t)\mathbf{x}+t\boldsymbol\varepsilon,\qquad v(\mathbf{x}_t,t)=\mathbb{E}[\boldsymbol\varepsilon-\mathbf{x}\mid\mathbf{x}_t]
$$

모델 $v_\theta$는 아래 손실을 최소화한다(부록 J).

$$
\mathcal{L}_{\text{velocity}}(\theta)=\int_0^1\mathbb{E}_{\mathbf{x},\boldsymbol\varepsilon}\Big[\big\lVert v_\theta(\mathbf{x}_t,t)-(\boldsymbol\varepsilon-\mathbf{x})\big\rVert^2\Big]\,dt
$$

회귀 대상 $\boldsymbol\varepsilon-\mathbf{x}$는 $\mathbf{x}_t$의 시간 미분이고, 그 조건부 기댓값이 최적 속도장이다. $t=0$이 데이터, $t=1$이 순수 노이즈다. 따라서 생성은 $t=1$에서 시작해 ODE $d\mathbf{x}_t=v(\mathbf{x}_t,t)\,dt$를 $t=0$까지 적분한다. 구현에서 맞춰야 할 점은 두 가지다. 하나는 Euler 갱신의 시간 간격이 음수라는 점이다. 다른 하나는 뒤의 노이즈 스케줄 시프트 식도 이 규약 위에서 해석해야 한다는 점이다.

백본 설정은 다음과 같다.

- 백본은 LightningDiT이고 패치 크기는 1이다.
- 시점 입력은 $[0,1]$의 실수이며, 가우시안 푸리에 임베딩으로 넣는다.
- RoPE에 절대 위치 임베딩(APE)을 더했지만, APE 유무에 따른 성능 차이는 크지 않았다고 한다.

별도 언급이 없으면 ImageNet 256×256에서 80 에폭 학습한다. gFID는 Euler 50스텝으로 뽑은 5만 장 샘플로 계산한다.

| gFID ↓ | RAE | SD-VAE |
|---|---|---|
| DiT-S | 215.76 | 51.74 |
| DiT-XL | 23.08 | 7.13 |

표준 레시피를 그대로 쓰면 RAE 위에서 DiT-S는 사실상 학습되지 않고, DiT-XL도 SD-VAE 대비 크게 뒤처진다(Table 2). 저자들은 원인을 세 가설로 나누고, 이후 절에서 하나씩 처방한다.

- **DiT 설계**: 저차원 VAE 토큰에 맞춘 표준 DiT 설계가 고차원 RAE 토큰에서는 최적이 아닐 수 있다.
- **노이즈 스케줄**: 기존 스케줄 시프트와 손실 재가중 기법은 픽셀·VAE 입력에서 도출되었다. 고차원 의미 토큰에 그대로 옮겨지는지는 불분명하다.
- **디코더 강건성**: VAE 디코더는 노이즈 섞인 잠재로부터 재구성하도록 학습되어 확산 출력의 작은 오차에 관대하다. RAE 디코더는 깨끗한 잠재만 본다.

## 폭이 토큰 차원보다 좁으면 이미지 한 장도 외우지 못한다

원인을 분리하기 위해 저자들은 ImageNet 전체 대신 이미지 한 장을 RAE로 인코딩하고, 확산 모델이 그 한 점을 재현할 수 있는지 본다. 부록 F의 설정은 다음과 같다.

- 대상 이미지 세 장 각각에서 세 번 독립 실행해 평균을 낸다. 이미지는 256×256으로 맞추고 증강은 쓰지 않는다.
- 배치 32, 고정 학습률 $2\times10^{-4}$, AdamW(β = (0.9, 0.95))로 1200스텝 학습한다. EMA는 쓰지 않는다.
- 샘플링은 Euler 25스텝이다.

깊이를 고정하고 폭 $d$를 384부터 늘리면 결과가 갈린다. $d$가 토큰 차원 $n=768$보다 작을 때는 샘플 품질이 나쁘고 손실도 수렴하지 않는다. $d\ge n$이 되면 입력을 거의 그대로 재현한다.

이 개선이 단순한 용량 증가 때문인지 확인하려고, 폭을 384로 고정하고 깊이를 12에서 24로 두 배 늘려 본다. 그래도 샘플에는 아티팩트가 남고, 손실은 $d=768$ 수준까지 내려가지 않는다.

원문 Figure 3은 두 실험을 나란히 그린다. 왼쪽은 깊이를 고정하고 폭을 384, 512, 640, 768, 896으로 바꾼 결과로, 관측 손실이 뒤에서 유도할 이론 하한을 따라 내려가고 $d\ge n$에서 0 근처에 이른다. 오른쪽은 폭 384에서 깊이를 4, 12, 16, 24로 바꾼 결과로, 손실이 이론값 부근에서 거의 움직이지 않는다.

저자들은 이 결과가 "데이터 매니폴드의 내재 차원은 낮다"는 통념과 어긋나 보인다는 점을 먼저 짚는다. 그들의 설명은 이렇다. 학습 내내 데이터에 가우시안 노이즈를 직접 섞으면 데이터 분포의 지지집합이 전체 공간으로 퍼져 매니폴드가 full-rank가 된다. 따라서 전체 데이터 차원만큼의 모델 용량이 필요하다. 정리 1은 이 주장을 형식화한다.

정리 1의 설정은 앞 절과 같다($\mathbf{x}\in\mathbb{R}^n$, $\mathbf{x}_t=(1-t)\mathbf{x}+t\boldsymbol\varepsilon$). 폭 $d<n$인 DiT는 세 요소의 합성으로 모델링한다. 입력 사영 $\mathbf{A}$, 폭 $d$의 임의의 블록 스택 $f$, 출력 사영 $\mathbf{B}$다.

$$
\mathcal{G}_d=\{\,g(\mathbf{x}_t,t)=\mathbf{B}f(\mathbf{A}\mathbf{x}_t,t)\;:\;\mathbf{A}\in\mathbb{R}^{d\times n},\ \mathbf{B}\in\mathbb{R}^{n\times d},\ f:[0,1]\times\mathbb{R}^d\to\mathbb{R}^d\,\}\tag{1}
$$

이때 모든 $g\in\mathcal{G}_d$에 대해 다음이 성립한다.

$$
\mathcal{L}(g,\theta)=\int_0^1\mathbb{E}_{\mathbf{x}\sim p(\mathbf{x}),\,\boldsymbol\varepsilon\sim\mathcal{N}(0,\mathbf{I}_n)}\Big[\big\lVert g(\mathbf{x}_t,t)-(\boldsymbol\varepsilon-\mathbf{x})\big\rVert^2\Big]\,dt\;\ge\;\sum_{i=d+1}^{n}\lambda_i\tag{2}
$$

좌변은 앞 절의 속도 손실과 같은 형태다. $\lambda_i$는 $\mathbf{W}=\boldsymbol\varepsilon-\mathbf{x}$의 공분산 고윳값이다. 증명의 Ky Fan 단계가 성립하려면 큰 순서로 정렬된 것으로 읽어야 한다. $d\ge n$이면 $\mathcal{G}_d$가 손실의 유일한 최소화자를 포함한다.

증명(부록 B.1)은 네 단계로 따라갈 수 있다.

1. **출력이 갇히는 부분공간.** $f$가 어떤 함수든 $g(\mathbf{x}_t,t)=\mathbf{B}f(\cdot)$는 $\mathbf{B}$의 열공간 $\mathrm{Im}(\mathbf{B})$ 안에 있고, $\mathrm{rank}(\mathbf{B})\le d<n$이다. 입력과 시점이 바뀌어도 이 부분공간은 고정이다.
2. **정사영 정리.** 회귀 대상 $\mathbf{y}=\boldsymbol\varepsilon-\mathbf{x}$와 출력 사이의 거리는 $\mathbf{y}$에서 그 부분공간까지의 거리보다 작을 수 없다(식 (3)). 여기에 기댓값을 취하고, 하한을 차원 $d$ 이하인 모든 부분공간 $S$로 넓힌다. 그러면 식 (4)의 $\inf_S\mathbb{E}[\lVert\mathbf{y}\rVert^2-\lVert\mathbf{P}_S\mathbf{y}\rVert^2]$가 남는다. $\mathbf{P}_S$는 $S$로의 정사영 행렬이다.
3. **공분산으로 바꾸기.** $\mathbb{E}[\mathbf{x}]=0$을 가정하면 $\mathbb{E}[\mathbf{y}]=0$이므로 두 이차 모멘트가 공분산의 대각합이 된다. 각주에 따르면 평균 $\boldsymbol\mu$가 0이 아닐 때 하한에 $\lVert\boldsymbol\mu\rVert^2-\lVert\mathbf{P}_S\boldsymbol\mu\rVert^2$가 더해진다. 이 항은 0 이상이므로 생략해도 부등식 방향은 유지된다.
4. **Ky Fan 최대 원리.** 차원 $d$ 부분공간이 담을 수 있는 분산의 최댓값은 큰 쪽부터 $d$개 고윳값의 합이다. 남는 부분이 하한이 된다(식 (5)).

식 (4)–(5)를 이어 쓰면 다음과 같다.

$$
\inf_{g\in\mathcal{G}_d}\mathbb{E}\big[\lVert g(\mathbf{x}_t,t)-\mathbf{y}\rVert^2\big]\;\ge\;\mathrm{Tr}(\mathrm{Cov}(\mathbf{y}))-\sup_{S:\,\dim S\le d}\mathrm{Tr}(\mathrm{Cov}(\mathbf{P}_S\mathbf{y}))\;\ge\;\sum_{i=1}^{n}\lambda_i-\sum_{i=1}^{d}\lambda_i=\sum_{i=d+1}^{n}\lambda_i
$$

$\mathbf{y}=\boldsymbol\varepsilon-\mathbf{x}$는 $t$에 의존하지 않으므로 이 하한도 $t$와 무관하다. 그래서 $[0,1]$에서 적분해도 그대로 식 (2)가 된다. 이 하한에는 $f$가 전혀 등장하지 않는다. 깊이를 늘리는 것은 $f$만 바꾸므로 하한을 낮출 수 없고, 원문 Figure 3 오른쪽의 깊이 실험이 이와 맞는다.

"저차원 매니폴드" 반론에 대한 답은 $\lambda_i$에 있다. 증명은 $\mathbf{x}$와 $\boldsymbol\varepsilon$이 독립이라고 가정한다. 같은 가정 아래에서 공분산을 전개하면 다음을 얻는다.

$$
\mathrm{Cov}(\mathbf{y})=\mathrm{Cov}(\boldsymbol\varepsilon)+\mathrm{Cov}(\mathbf{x})=\mathbf{I}_n+\mathrm{Cov}(\mathbf{x})
$$

$\mathrm{Cov}(\mathbf{x})$는 양의 준정부호이므로 모든 $\lambda_i\ge1$이다. 따라서 데이터가 낮은 차원에 몰려 있어도 식 (2)의 하한은 적어도 $n-d$다. 회귀 대상에 들어 있는 등방 가우시안 노이즈 성분이 모든 방향에 분산을 1 이상 깔기 때문이다. 저자들의 "매니폴드가 full-rank로 확산된다"는 서술을 정량적으로 쓰면 이 형태로 읽을 수 있다.

단일 이미지 실험은 $p(\mathbf{x})=\delta(\mathbf{x}-\mathbf{x}_0)$인 경우다. $\mathrm{Cov}(\mathbf{x})=0$이므로 $\lambda_i\ge1$의 등호가 성립해 모든 $\lambda_i=1$이 되고, 하한이 가장 작은 경우가 된다. 차원당 평균 손실의 하한은 다음과 같다.

$$
\frac{1}{n}\sum_{i=d+1}^{n}1=\frac{n-d}{n}
$$

원문 Figure 3 왼쪽의 이론선 $\max(1-d/768,0)$은 $n=768$에서 이 값을 폭 $d$의 함수로 그린 것이고, 오른쪽의 이론값 0.5는 $n=768$, $d=384$를 대입한 값이다.

| 인코더(토큰 차원) / DiT(폭) | DiT-S (384) | DiT-B (768) | DiT-L (1024) |
|---|---|---|---|
| DINOv2-S (384) | 3.6e−2 ✓ | 1.0e−3 ✓ | 9.7e−4 ✓ |
| DINOv2-B (768) | 5.2e−1 ✗ | 2.4e−2 ✓ | 1.3e−3 ✓ |
| DINOv2-L (1024) | 6.5e−1 ✗ | 2.7e−1 ✗ | 2.2e−2 ✓ |

Table 3은 같은 과적합 실험을 모델 폭과 토큰 차원의 조합으로 넓힌 결과다. 괄호 안 폭은 Table 13, 토큰 차원은 원문 2절의 값이다. 수렴(✓)은 폭이 토큰 차원 이상인 대각선과 그 위쪽에서만 일어난다. 폭이 좁은 아래쪽 칸(✗)은 손실이 1e−1 단위에 머문다. 이 결과에 따라 이후 실험은 DINOv2-B RAE를 폭 1152인 DiT-XL과 짝짓는다.

부록 B.2의 정리 2는 같은 논리를 샘플링 오차로 옮긴다. 같은 초기 노이즈 $\mathbf{x}_1$에서 $g$와 최적 속도장 $f^*$를 각각 $1\to0$으로 적분한 끝점을 $\mathbf{x}_0$, $\mathbf{x}_0^*$라 하자. 정리 2는 $f^*$가 상수 $L$로 립시츠(Lipschitz) 연속이면 다음이 성립한다고 주장한다.

$$
\lVert\mathbf{x}_0^*-\mathbf{x}_0\rVert\ge\frac{1-e^{-L}}{L}\sum_{i=d+1}^{n}\lambda_i\tag{6}
$$

증명은 시간을 뒤집은 두 ODE의 차이에 삼각부등식과 립시츠 조건을 적용해 식 (7)을 얻고, Grönwall 부등식으로 적분한다(식 (8)). 이를 정량 하한으로 쓰려면 두 단계가 보강되어야 한다.

- 식 (7) 첫 줄은 오차 노름의 시간 미분을 오차 미분의 노름과 등호로 놓는다. 일반적으로는 Cauchy–Schwarz에 의해 전자가 후자 이하일 뿐이다. 두 벡터의 방향이 일치한다는 조건 없이는 이 단계가 하한을 보장하지 않는다.
- 식 (8)은 정리 1에 기대어 근사 오차 $\lVert\Delta\rVert\ge\sum_{i=d+1}^{n}\lambda_i$를 쓴다. 그러나 정리 1의 좌변은 시점과 데이터에 대해 적분한 제곱 오차이고, 궤적 위 각 시점의 노름이 아니다.

## 토큰 수 × 토큰 차원으로 옮겨 가는 노이즈 스케줄 시프트

선행 연구들은 입력 $\mathbf{z}\in\mathbb{R}^{C\times H\times W}$의 공간 해상도 $H\times W$가 커지면 같은 노이즈 수준에서 정보가 덜 훼손되어 확산 학습이 나빠진다고 관찰했다. 그래서 해상도에 따라 스케줄을 옮겼다. 저자들은 이 관찰이 채널이 적은(예: $C\le16$) 픽셀·VAE 입력에서 나왔다는 점을 짚는다. 가우시안 노이즈는 공간 축과 채널 축 모두에 더해지므로, 채널이 늘면 토큰 하나의 유효 "해상도"도 커지고 훼손은 더 줄어든다. 그래서 시프트 기준을 해상도 대신 유효 데이터 차원, 즉 토큰 수 × 토큰 차원으로 바꾼다.

시프트 식은 [Esser et al. (2024)](/posts/sd3/)의 것을 그대로 쓴다. 스케줄 $t_n\in[0,1]$과 두 입력 차원 $n$, $m$에 대해 다음과 같다.

$$
t_m=\frac{\alpha t_n}{1+(\alpha-1)t_n},\qquad \alpha=\sqrt{m/n}
$$

여기서 $n$은 정리 1의 토큰 차원이 아니라 기준 차원으로, Esser et al.을 따라 4096을 쓴다. $m$은 RAE의 유효 데이터 차원이다. 256×256 DINOv2-B라면 $m=256\times768$로 4096보다 훨씬 크므로 $\alpha>1$이다. 위 식을 $t_n$ 기준으로 정리하면 다음을 얻는다.

$$
t_m-t_n=\frac{(\alpha-1)\,t_n(1-t_n)}{1+(\alpha-1)t_n}
$$

$\alpha>1$이면 끝점 $t_n=0,1$은 고정된 채 내부의 모든 시점이 큰 쪽으로 밀린다. 이 논문에서는 $t=1$이 순수 노이즈다. 따라서 유효 차원이 큰 RAE 잠재에서는 같은 스케줄 위치가 더 시끄러운 시점에 대응하게 된다.

DiT-XL·DINOv2-B에서 시프트를 넣으면 gFID가 23.08에서 4.81로 내려간다(Table 4). 시프트 없는 값 23.08은 Table 2에서 DiT-XL이 RAE 위에서 기록한 값과 같다. 원문 3.2절은 시프트를 "노이즈 스케줄"에 적용한다고 서술할 뿐, 학습 시 시점 샘플링과 추론 시 적분 격자를 구분해 적지 않는다. 구현할 때 적용 위치를 명시적으로 결정해야 한다.

## 깨끗한 잠재만 본 디코더에 가우시안 노이즈를 섞는 이유

VAE 인코더는 잠재를 연속 분포 $\mathcal{N}(\boldsymbol\mu,\sigma^2\mathbf{I})$로 내므로, VAE 디코더는 연속 분포 위에서 학습된다. RAE 디코더는 고정 인코더가 학습 이미지에서 만든 잠재 $\{\mathbf{z}_i\}$에만 질량이 있는 이산 분포에서 학습한다. 그런데 확산 모델이 생성한 잠재는 불완전한 학습과 샘플링 때문에 노이즈를 띠거나 학습 분포에서 조금 벗어날 수 있다. 이런 잠재는 디코더에 분포 밖(out-of-distribution) 입력이 되어 샘플 품질을 떨어뜨린다.

처방은 정규화 흐름(normalizing flow) 연구에서 가져왔다. 깨끗한 잠재 분포 $p(\mathbf{z})$ 대신 가우시안으로 평활화한 분포에서 디코더를 학습한다.

$$
p_{\mathbf{n}}(\mathbf{z})=\int p(\mathbf{z}-\mathbf{n})\,\mathcal{N}(0,\sigma^2\mathbf{I})(\mathbf{n})\,d\mathbf{n},\qquad \sigma\sim\lvert\mathcal{N}(0,\tau^2)\rvert
$$

$\mathbf{n}$은 더하는 노이즈 벡터다. 이 합성곱 꼴은 깨끗한 잠재에 노이즈 $\mathbf{n}$을 더한 표본으로 학습하는 것과 같다. 노이즈 세기 $\sigma$도 반정규분포에서 뽑는데, 저자들은 이 무작위성이 학습을 정규화하고 강건성을 높인다고 설명한다.

```python
# RAE 디코더 학습 한 스텝 (인코더 E는 고정)
z = rae_encode(img)                       # (B, 256, 768): DINOv2-B는 224 보간 후 인코딩, 아핀 없는 레이어 정규화
sigma = abs(normal(0.0, tau))             # σ ~ |N(0, τ²)|, 기본 τ = 0.8 (Table 15c). 뽑는 단위는 3.3절에 명시되지 않음
z_in = z + sigma * randn_like(z)          # p_n(z)의 표본
img_hat = D(z_in)                         # p_d = 16 → (B, 3, 256, 256)
loss = l1(img_hat, img) + omega_L * lpips(img_hat, img)      # ω_L = 1
if epoch >= 8:                                               # Table 12: 적대 손실 시작 에폭
    loss = loss + omega_G * lam * gan(img_hat, img)          # ω_G = 0.75, lam은 적응 가중치
```

DiT-XL·DINOv2-B에서 노이즈 증강은 gFID를 4.81에서 4.28로 낮추지만, rFID는 0.49에서 0.57로 높인다(Table 5). 저자들은 이를 예상된 트레이드오프로 설명한다. 평활화는 디코더의 분포 밖 문제를 줄이지만, 동시에 미세한 세부를 지워 재구성 정확도를 떨어뜨린다.

| τ (DINOv2-B) | gFID ↓ | rFID ↓ |
|---|---|---|
| 0.0 | 4.81 | 0.49 |
| 0.5 | 4.39 | 0.54 |
| 0.8 | 4.28 | 0.57 |
| 1.0 | 4.20 | 0.60 |

Table 15c에서 τ = 0.0 행은 노이즈가 없는 경우이고, τ = 0.8 행은 Table 5의 $p_{\mathbf{n}}(\mathbf{z})$ 행과 같은 수치다. 시험한 0~1 범위에서 rFID는 τ = 0일 때 가장 좋고, gFID는 τ가 클수록 좋다. 이 범위에서 디코더 설정을 재구성 지표로 고르면 생성에 불리한 쪽을 택하게 된다는 뜻이다.

이 효과는 인코더 종류와 크기에 걸쳐 유지된다. 인코더 선택 절의 비교 표에 옮긴 Table 15a에서 SigLIP2-B는 6.69에서 4.93으로, MAE-B는 16.14에서 8.38로 좋아진다. 저자들은 약한 인코더일수록 효과가 크다고 정리한다. DINOv2-S·B·L도 모두 gFID가 낮아지고 rFID는 소폭 나빠진다(Table 15b).

부록 A에 따르면 l-DeTok은 디노이징 손실이 인코더와 디코더를 함께 학습할 때만 도움이 된다고 보고했다. 이 논문은 인코더를 고정한 채로도 생성 품질이 크게 오른다는 점을 대비로 든다.

## 2층·폭 2048 DDT 헤드로 폭 요구를 본체에서 떼어내기

세 처방을 모두 적용한 DiT-XL은 DINOv2-B RAE 위에서 80 에폭에 gFID 4.28, 720 에폭에 2.39에 도달한다. 논문은 같은 모델 크기에서의 학습 가속을 두 기준으로 보고한다. VAE 잠재 위 SiT-XL 대비 47배, 표현 정렬을 쓰는 REPA-XL 대비 16배다.

![학습 에폭에 따른 SiT-XL, REPA-XL, RAE 위 DiT-XL의 FID](/assets/img/posts/diffusion-transformers-with-representation-autoe/figure4.png){: w="600" }
_그림 4. RAE 위 DiT-XL의 수렴(원문 Figure 4). 폭·시프트·노이즈 증강 디코더를 모두 적용한 상태다. 점선 화살표는 SiT-XL과 REPA-XL의 마지막 지점 FID(8.26, 5.90)에 RAE 위 DiT-XL이 도달하는 에폭을 잇는다._

남는 문제는 비용이다. 표준 DiT에서 폭 조건을 맞추려면 백본 전체를 넓혀야 하고, 연산량이 빠르게 늘어난다. $\text{DiT}^{\text{DH}}$는 이 요구를 DDT에서 착안한 얕고 넓은 디노이징 헤드로 옮긴다. 저자들은 표준 DiT에 이 헤드를 붙이면 FLOPs가 제곱으로 늘지 않으면서 모델 폭을 넓힐 수 있다고 설명한다. 구조는 기본 DiT $M$과 헤드 $H$로 이루어지며, 노이즈 입력 $\mathbf{x}_t$, 시점 $t$, 선택적 클래스 레이블 $y$를 받아 속도를 예측한다.

$$
\mathbf{z}_t=M(\mathbf{x}_t\mid t,y),\qquad \mathbf{v}_t=H(\mathbf{x}_t\mid\mathbf{z}_t,t)
$$

헤드는 $\mathbf{x}_t$를 다시 입력으로 받고, 본체 출력 $\mathbf{z}_t$를 조건으로 쓴다. 저자들은 이 구조가 원문 3절의 폭 요구를 헤드에서 채우면서 본체 특징은 간결하게 유지한다고 설명한다. 기본 헤드의 폭 2048은 DINOv2-B의 토큰 차원 768보다 크다.

부록 D의 세부는 다음과 같다. 본체와 헤드의 폭이 다르면 선형층으로 본체 출력을 헤드 폭에 맞춘다. 헤드 입력에는 APE를 다시 더하지 않는다. 기본 헤드는 2층·폭 2048이다. $\mathbf{z}_t$를 헤드에 주입하는 구체적 연산은 원문 4절의 식과 부록 D에 따로 기술되어 있지 않으므로, 구현에서 정해야 한다.

```python
# 기호: B는 배치 크기. 256×256, DINOv2-B 기준 RAE 잠재는 (B, 256, 768)
# 학습 한 스텝
x = rae_encode(img)                  # 고정 인코더 + 아핀 없는 레이어 정규화
eps = randn_like(x)
t = sample_timestep(B)               # [0, 1] 연속 시간 (차원 의존 시프트의 적용 위치는 시프트 절 참고)
x_t = (1 - t) * x + t * eps          # t = 1이 순수 노이즈
z_t = M(x_t, t, y)                   # DiT 본체(예: DiT-XL, 폭 1152)
v_t = H(x_t, proj(z_t), t)           # 2층·폭 2048 헤드, proj는 폭이 다를 때의 선형층
loss = mean((v_t - (eps - x)) ** 2)

# 샘플링: t = 1 → 0, Euler 50스텝
x_t = randn(B, 256, 768)
for t_cur, t_next in steps(50):      # t_cur > t_next
    v_t = H(x_t, proj(M(x_t, t_cur, y)), t_cur)
    x_t = x_t + (t_next - t_cur) * v_t
img = rae_decode(x_t)                # 노이즈 증강으로 학습한 디코더
```

> DiT에는 LightningDiT 레시피를 그대로 쓴다. AdamW, 고정 학습률 $2.0\times10^{-4}$, 배치 1024, EMA 0.9999이며, 이 설정에서 불안정성은 관찰되지 않았다. 같은 레시피를 $\text{DiT}^{\text{DH}}$에 쓰면 후반 에폭의 손실 스파이크와 초반의 느린 EMA 수렴이 나타났다. 그래서 $\text{DiT}^{\text{DH}}$에는 별도 설정을 쓴다. 40 에폭 고정 워밍업 뒤 $2.0\times10^{-4}$에서 $2.0\times10^{-5}$로 선형 감소하고, EMA는 0.9995, gradient clipping은 1.0이다. 보고 수치는 모두 EMA 모델 기준이다.
{: .prompt-warning }

![학습 연산량과 모델 크기에 따른 DiT와 DiT-DH의 FID 비교](/assets/img/posts/diffusion-transformers-with-representation-autoe/figure6.png){: w="700" }
_그림 5. $\text{DiT}^{\text{DH}}$의 확장성(원문 Figure 6). (a)는 RAE 위 DiT-XL과의 연산 효율, (b)는 VAE 기반 방법과의 수렴, (c)는 모델 크기별 FID 비교이며 (c)의 거품 면적은 모델의 FLOPs다._

Figure 6(a)에서 $\text{DiT}^{\text{DH}}$-B는 학습 FLOPs의 약 40%만 쓰고도 DiT-XL보다 FID가 크게 낮다. 비슷한 학습 예산의 $\text{DiT}^{\text{DH}}$-XL은 FID 2.16으로, DiT-XL의 4.28의 절반에 가깝다. 80 에폭 기준 FID는 크기에 따라 $\text{DiT}^{\text{DH}}$-S 6.07, B 3.38, XL 2.16으로 낮아진다.

논문은 S부터 이미 훨씬 큰 REPA-XL을 앞선다고 쓴다. 이 비교가 성립하는 것은 Table 8의 80 에폭 REPA(7.90)와 견줄 때다. 800 에폭까지 학습한 REPA는 5.78로 S의 6.07보다 낮다.

Figure 6(b)는 $\text{DiT}^{\text{DH}}$-XL의 학습 연산량별 FID와 기준 모델들이 보고한 성능 지점을 함께 그린다. 논문에 따르면 $\text{DiT}^{\text{DH}}$-XL은 약 $5\times10^{10}$ GFLOPs에서 REPA-XL, MDTv2-XL, SiT-XL을 넘고, $5\times10^{11}$ GFLOPs에서는 전체 최저 FID에 도달한다. 논문은 이를 40배 넘게 적은 연산이라고 표현한다. 부록 H는 모델이 클수록 학습 손실이 더 빨리, 더 낮게 내려간다고 보고한다.

| gFID ↓ | DINOv2-S | DINOv2-B | DINOv2-L |
|---|---|---|---|
| DiT-XL | 3.50 | 4.28 | 6.09 |
| $\text{DiT}^{\text{DH}}$-XL | 2.42 | 2.16 | 2.73 |

Table 6에서 DiT-XL은 인코더가 커질수록 나빠지는 반면, $\text{DiT}^{\text{DH}}$-XL은 B에서 가장 좋다. DINOv2-L에서는 6.09가 2.73으로 줄어든다. 정리 1은 $d<n$일 때의 하한만 주므로, $d\ge n$은 필요조건일 뿐 충분조건이 아니다. 실제로 DiT-XL(폭 1152)은 DINOv2-L(토큰 차원 1024)에서도 폭 조건을 만족하지만 이 행에서 가장 나쁘다.

저자들은 $\text{DiT}^{\text{DH}}$의 견고함을 DDT 헤드 덕으로 본다. 큰 인코더일수록 DiT의 폭 병목이 커지고, 헤드가 이 요구를 채운다는 해석이다. 헤드가 고차원 잠재에 많아지는 노이즈성 정보를 걸러낸다는 부분은 원문 4절에 별도 측정이 없는 저자들의 해석이다.

헤드 설계는 부록 G.3에서 두 축으로 검증한다. 먼저 깊이와 폭이다.

| 헤드 깊이 | 헤드 폭 | GFLOPs | FID ↓ |
|---|---|---|---|
| 6 | 1152 (XL) | 25.65 | 2.36 |
| 4 | 2048 (G) | 53.14 | 2.31 |
| 2 | 2048 (G) | 26.78 | 2.16 |

2층·2048 헤드는 GFLOPs가 비슷한 6층·1152 헤드보다 FID가 낮다. GFLOPs가 두 배인 4층·2048 헤드도 2층보다 나아지지 않는다(Table 16). 저자들은 디노이징 헤드는 넓고 얕아야 한다고 결론짓는다.

다음은 헤드 폭과 인코더 크기의 관계다(본체 DiT-XL, 가이던스 없는 gFID).

| gFID ↓ | 2-768 | 2-1536 | 2-2048 | 2-2688 |
|---|---|---|---|---|
| DINOv2-S | 2.66 | 2.47 | 2.42 | 2.43 |
| DINOv2-B | 2.49 | 2.24 | 2.16 | 2.22 |
| DINOv2-L | N/A | 2.95 | 2.73 | 2.64 |

S와 B는 폭 2048에서 성능이 포화되고, L은 2688에서도 계속 좋아진다(Table 17). 인코더가 클수록 더 넓은 헤드가 필요하다는 근거다. 표는 DINOv2-L·폭 768 칸을 N/A로 두며 이유를 적지 않는다. 이 조합은 헤드 폭이 토큰 차원 1024보다 작아, 원문 3.1절 조건에 어긋나는 유일한 칸이다.

헤드는 파라미터 비용도 더한다. Table 8에서 $\text{DiT}^{\text{DH}}$-XL은 839M으로, DiT-XL(DINOv2-S)의 676M과 VAE 기반 XL 모델들의 675M보다 크다.

## ImageNet 256·512 결과와 클래스 균형 샘플링이 바꾸는 순위

Table 8에서 비교에 필요한 행만 발췌했다(ImageNet 256×256 클래스 조건부).

| 방법 | 에폭 | 파라미터 | gFID ↓ (가이던스 없음) | IS ↑ | gFID ↓ (가이던스) | IS ↑ | Rec. ↑ (가이던스) |
|---|---|---|---|---|---|---|---|
| VAR | 350 | 2.0B | 1.92 | 323.1 | 1.73 | 350.2 | 0.60 |
| MAR | 800 | 943M | 2.35 | 227.8 | 1.55 | 303.7 | 0.62 |
| xAR | 800 | 1.1B | - | - | 1.24 | 301.6 | 0.64 |
| SiD2 (픽셀 확산) | 1280 | - | - | - | 1.38 | - | - |
| DiT | 1400 | 675M | 9.62 | 121.5 | 2.27 | 278.2 | 0.57 |
| SiT | 1400 | 675M | 8.61 | 131.7 | 2.06 | 270.3 | 0.59 |
| VA-VAE | 800 | 675M | 2.17 | 205.6 | 1.35 | 295.3 | 0.65 |
| REPA | 80 | 675M | 7.90 | 122.6 | - | - | - |
| REPA | 800 | 675M | 5.78 | 158.3 | 1.29 | 306.3 | 0.64 |
| DDT | 400 | 675M | 6.27 | 154.7 | 1.26 | 310.6 | 0.65 |
| REPA-E | 80 | 675M | 3.46 | 159.8 | 1.67 | 266.3 | 0.63 |
| REPA-E | 800 | 675M | 1.70 | 217.3 | 1.15 | 304.0 | 0.66 |
| DiT-XL (RAE, DINOv2-S) | 800 | 676M | 1.87 | 209.7 | 1.41 | 309.4 | 0.63 |
| $\text{DiT}^{\text{DH}}$-XL (RAE, DINOv2-B) | 20 | 839M | 3.71 | 198.7 | – | – | – |
| $\text{DiT}^{\text{DH}}$-XL (RAE, DINOv2-B) | 80 | 839M | 2.16 | 214.8 | – | – | – |
| $\text{DiT}^{\text{DH}}$-XL (RAE, DINOv2-B) | 800 | 839M | 1.51 | 242.9 | 1.13 | 262.6 | 0.67 |

**가이던스 없는 결과.** 800 에폭 $\text{DiT}^{\text{DH}}$-XL의 1.51이 표에서 가장 낮다. REPA-E 800 에폭이 1.70, 헤드 없는 DiT-XL(DINOv2-S)이 1.87로 뒤를 잇는다. 발췌한 행 중 같은 80 에폭끼리 보면 $\text{DiT}^{\text{DH}}$-XL은 2.16, REPA-E는 3.46, REPA는 7.90이며, 파라미터 수는 839M과 675M으로 다르다.

**가이던스 결과.** 1.13이 가장 낮고, REPA-E 1.15, xAR 1.24, DDT 1.26이 뒤따른다. IS 262.6은 REPA의 306.3, DDT의 310.6보다 낮다. 반면 Recall 0.67은 원문 Table 8의 가이던스 Rec. 열 전체에서 가장 높다.

가이던스는 주로 AutoGuidance를 쓴다. 약한 확산 모델로 강한 모델을 이끄는 방식으로, 원리는 classifier-free guidance(CFG)와 유사하다. 안내 모델로는 가장 작은 $\text{DiT}^{\text{DH}}$-S의 초기 체크포인트를 쓴다. 저자들은 더 약한 모델과 더 이른 체크포인트일수록 가이던스 효과가 강했다고 관찰한다. 기본값은 스케일 1.5, 20 에폭 체크포인트다. 256×256 최고 기록 1.13은 스케일 1.42와 14 에폭 체크포인트를 쓴 결과다. 이 안내 모델의 학습 비용은 800 에폭 $\text{DiT}^{\text{DH}}$-XL 학습의 약 0.05%다.

CFG에 대한 관찰도 있다. 구간 제한 없는 CFG는 FID를 개선하지 않았고, 첫 스텝부터 적용하면 오히려 FID가 올랐다. 가이던스 구간(guidance interval)을 쓴 CFG는 스케일과 구간을 격자 탐색하면 경쟁력이 있지만, 최종 모델에서는 AutoGuidance보다 못했다. Table 8의 DiT-XL(DINOv2-S) 가이던스 결과만 구간 제한 CFG로 얻은 값이다.

| 방법 (512×512, 가이던스) | gFID ↓ | IS ↑ |
|---|---|---|
| StyleGAN-XL | 2.41 | 267.8 |
| REPA | 2.08 | 274.6 |
| MAGVIT-v2 | 1.91 | 324.3 |
| XAR | 1.70 | 281.5 |
| SiD2 | 1.50 | - |
| DDT | 1.28 | 305.1 |
| EDM2 | 1.25 | - |
| $\text{DiT}^{\text{DH}}$-XL (DINOv2-B), 400 에폭 | 1.13 | 259.6 |

512×512에서는 400 에폭 $\text{DiT}^{\text{DH}}$-XL이 1.13으로, 이전 최고치인 EDM2의 1.25보다 낮다(Table 7 발췌).

![512×512 AutoGuidance 샘플](/assets/img/posts/diffusion-transformers-with-representation-autoe/figure7.jpg){: w="700" }
_그림 6. 512×512 해상도로 학습한 모델이 AutoGuidance로 생성한 샘플(원문 Figure 7). 열마다 한 클래스(코카투, 바다거북, 등대, 햄버거)의 서로 다른 샘플을 모았다._

FID 수치를 읽을 때는 평가 프로토콜을 함께 봐야 한다. 조건부 FID용 5만 장을 만드는 방식은 연구마다 다르다. DDT·VAR·MAR·xAR은 클래스당 정확히 50장을 쓰고, 다른 연구들은 1000개 레이블을 균등 무작위로 뽑는다. 무작위 추출은 점근적으로 균형 추출에 수렴한다. 그런데도 저자들은 균형 추출이 일관되게 약 0.1 낮은 FID를 낸다고 관찰했다. 그래서 체크포인트가 공개된 일부 방법을 균형 추출로 다시 평가했다. 참조 통계는 ImageNet 전체에 대해 미리 계산된 ADM 통계다.

| 방법 | 에폭 | 가이던스 없음 Random | 가이던스 없음 Balanced | 가이던스 Random | 가이던스 Balanced |
|---|---|---|---|---|---|
| SiT | 1400 | 8.61 | 8.54 | 2.06 | 1.95 |
| REPA | 800 | 5.90 | 5.78 | 1.42 | 1.29 |
| DDT | 400 | - | 6.27 | 1.40 | 1.26 |
| REPA-E | 800 | 1.83 | 1.70 | 1.26 | 1.15 |
| $\text{DiT}^{\text{DH}}$-XL (DINOv2-B) | 800 | 1.60 | 1.51 | 1.28 | 1.13 |

Table 14에서 모든 방법의 gFID가 Balanced 쪽에서 낮다. 가이던스 256×256의 1위도 Balanced 열 기준이다. Random 열에서는 REPA-E가 1.26, $\text{DiT}^{\text{DH}}$-XL이 1.28이다. 가이던스 없는 결과는 두 열 모두에서 $\text{DiT}^{\text{DH}}$-XL이 가장 낮다. 또 Table 8의 SiT 행(8.61, 2.06)은 Table 14의 Random 값과 같고, Balanced 재평가 값(8.54, 1.95)과는 다르다.

부록 E는 이 차이의 배경을 설명한다. ImageNet 학습셋의 클래스 크기는 약 732장에서 1,300장까지 다양하지만, 895개 클래스가 정확히 1,300장이다. 저자들은 이 부분적 균형 때문에 균형 추출이 실제 레이블 분포에 더 가깝다는 해석을 제시한다. 아울러 FID가 낮은 구간으로 갈수록 이런 세부의 영향이 커지고 FID 절대값의 의미는 약해진다고 덧붙인다.

무조건 생성에서도 결과를 보고한다(부록 L). RCG를 따라 학습과 생성 모두 null 레이블을 쓴다. 이 설정에는 CFG를 적용할 수 없지만 AutoGuidance는 쓸 수 있다. 200 에폭 학습하고 AutoGuidance를 적용한 $\text{DiT}^{\text{DH}}$-XL(DINOv2-B)은 gFID 4.96, IS 123.12다. VAE 위 DiT-XL의 30.68, 32.73보다 크게 낫다. 무조건 생성 전용 2단계 방법인 RCG + DiT-XL은 4.89, 143.2다. 저자들은 2단계 생성 없이 이에 근접한 결과라는 점을 내세운다(Table 18).

## 업샘플 디코더, SD-VAE, 픽셀 입력으로 확인한 적용 범위

고해상도에서는 한 변을 두 배로 키우면 토큰이 대략 네 배로 늘어난다. 저자들은 디코더 패치 크기를 $p_d=2p_e$로 두어, 256×256과 같은 토큰으로 512×512를 복원하게 한다. 디코더가 인코더와 확산 과정 모두에서 분리되어 있으므로, 256×256에서 학습한 확산 모델을 재학습 없이 그대로 쓰고 디코더만 바꾸면 된다.

| ImageNet 512×512 (400 에폭) | 토큰 수 | gFID ↓ | rFID ↓ |
|---|---|---|---|
| 512에서 직접 학습 | 1024 | 1.13 | 0.53 |
| 디코더 업샘플 | 256 | 1.61 | 0.97 |

업샘플 디코더는 rFID가 0.53에서 0.97로, gFID가 1.13에서 1.61로 나빠진다(Table 9). 논문은 토큰 수를 네 배로 늘리는 방식보다 4배 효율적이면서 경쟁력 있는 gFID라고 평가한다. 부록 C.2와 D는 디코더 업샘플을 쓰지 않는 512 해상도 합성에서 디코더와 확산 모델을 모두 512×512 이미지로 직접 학습한다고 밝힌다. 직접 학습 행의 1.13은 Table 7의 512×512 가이던스 결과와 같은 값이므로, Table 7의 수치는 이 직접 학습 쪽의 결과로 읽힌다.

RAE 잠재와 DDT 헤드 중 어느 쪽이 성능을 만드는지는 입력을 바꿔 가른다. 두 실험 모두 80 에폭, 가이던스 없는 gFID로 비교한다.

| gFID ↓ | SD-VAE (패치 2) | 픽셀 (패치 16) | RAE DINOv2-B |
|---|---|---|---|
| DiT-XL | 7.13 | 51.09 | 4.28 |
| $\text{DiT}^{\text{DH}}$-XL | 11.70 | 30.56 | 2.16 |

- **SD-VAE 입력(Table 10)**: 헤드의 추가 연산에도 불구하고 $\text{DiT}^{\text{DH}}$-XL이 DiT-XL보다 나쁘다. 저자들은 DDT 헤드가 저차원 잠재에서는 거의 이득이 없고, RAE가 만드는 고차원 확산 문제에서 강점이 생긴다고 결론짓는다. 4채널 잠재를 패치 2로 묶은 토큰에서는 애초에 폭 병목이 생기지 않는다. 이 점에서 정리 1의 관점과도 어긋나지 않는 결과로 해석할 수 있다.
- **픽셀 입력(Table 11)**: 256×256 이미지를 패치 16으로 자르면 토큰 차원이 16×16×3 = 768로 DINOv2-B와 같다. 따라서 폭 조건은 같고, 구조화된 표현인지 여부만 다르다. 헤드는 픽셀에서도 FID를 낮추지만, 두 모델 모두 RAE 결과에 크게 못 미친다. 저자들은 고차원성만으로는 부족하고 RAE가 제공하는 구조화된 표현이 성능의 핵심이라고 정리한다.

이 결과들이 성립하는 범위도 함께 봐야 한다.

- **데이터와 과제**: 보고된 생성 실험은 ImageNet-1K 256×256·512×512의 클래스 조건부 생성과 무조건 생성이다. 텍스트 조건 생성이나 다른 데이터셋에서 같은 처방이 유지되는지는 이 논문의 실험 범위 밖이다. 저자들이 내세우는 "RAE가 DiT 학습의 새 기본값이 되어야 한다"는 주장도 이 범위의 근거 위에 있다.
- **인코더 구조**: 인코더 정규화 절차는 마지막 블록 뒤에 레이어 정규화를 둔 표준 ViT 인코더를 전제로 설명된다.
- **구현 환경**: 부록 D에 따르면 RAE 기반 모델은 TPU에서 PyTorch/XLA로, VAE 기반 기준 모델은 내부 JAX 코드베이스로 학습했다. 이 서술대로라면 Table 2·10의 RAE 대 SD-VAE 비교는 서로 다른 코드베이스의 결과를 맞댄 것으로 읽힌다.
