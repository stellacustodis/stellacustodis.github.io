---
title: "FlashWorld: High-quality 3D Scene Generation within Seconds"
seo_title: "FlashWorld 논문 리뷰: 9초 만에 만드는 3D 장면"
date: 2026-12-27 10:00:00 +0900
permalink: /posts/flashworld-high-quality-3d-scene-generation-with/
categories:
  - AI
  - Paper Review
tags: [paper-review, 3d-scene-generation, gaussian-splatting, diffusion, distillation]
description: "다중 뷰 생성 모드를 교사로, 3D 가우시안을 직접 출력하는 모드를 학생으로 두고 분포 정합 증류를 수행해 이미지나 텍스트에서 3D 장면을 9초에 생성하는 FlashWorld를 정리한다."
related: [bolt3d-generating-3d-scenes-in-seconds, one-step-diffusion-with-distribution-matching-di, improved-distribution-matching-distillation-for, 3d-gaussian-splatting-for-real-time-radiance-fie, wonderworld-interactive-3d-scene-generation-from, wonderjourney-going-from-anywhere-to-everywhere]
paper:
  authors: "Xinyang Li, Tengfei Wang, Zixiao Gu, Shengchuan Zhang, Chunchao Guo, Liujuan Cao"
  venue: "ICLR 2026"
  presentation: "Oral"
  institutions: ["Xiamen University", "Tencent", "Fudan University"]
  url: "https://imlixinyang.github.io/FlashWorld-Project-Page/"
  arxiv: "https://arxiv.org/abs/2510.13678"
---

FlashWorld는 이미지 한 장이나 텍스트 프롬프트에서 [3D 가우시안 스플래팅(3D Gaussian Splatting, 3DGS)](/posts/3d-gaussian-splatting-for-real-time-radiance-fie/) 장면을 4스텝으로 생성하는 모델이다. 다중 뷰 이미지를 만드는 모드와 3D 가우시안을 직접 출력하는 모드를 한 네트워크에 사전학습한 뒤, 앞의 모드를 교사로, 뒤의 모드를 학생으로 두고 분포 정합 증류를 수행한다. 화질은 교사의 score에서 얻고, 뷰 사이의 일관성은 학생의 출력 표현에서 얻는 구성이다.

## 뷰를 먼저 만들면 어긋나고 3D를 먼저 만들면 흐려진다

데이터 기반 3D 장면 생성의 주류는 2단계 파이프라인이다. 확산 모델이 여러 시점의 이미지를 만들고, 별도의 재구성 단계가 이를 3D로 바꾼다. 논문은 이를 다중 뷰 지향(MV-oriented) 방식이라 부르며 CAT3D, [Bolt3D](/posts/bolt3d-generating-3d-scenes-in-seconds/), Wonderland 등을 여기에 넣는다. 뷰를 합성하는 동안 명시적인 3D 제약이 없어 뷰끼리 기하와 의미가 어긋나고, 그 불일치가 재구성된 장면에서 노이즈 섞인 텍스처로 나타난다.

반대편의 3D 지향(3D-oriented) 방식은 미분 가능한 렌더링을 디노이징 과정 안에 넣는다. DMV3D, Dual3D, Director3D, DiffusionGS, Cycle3D가 이 계열이다. 모델이 3D 표현을 직접 출력하므로 별도의 재구성 단계가 필요 없지만, 결과가 흐려지기 쉬워 추가 정제 단계를 붙이는 경우가 많고 그만큼 느려진다.

증류로 스텝 수를 줄이는 것만으로는 이 문제가 풀리지 않는다. 논문은 증류를 각 방식에 그대로 적용하면 고유한 약점이 커진다고 지적하며, MV 지향 모델을 증류했을 때 다중 뷰 불일치가 심해지는 경우를 예로 든다. 저자들이 만든 변형끼리의 비교에서도 MV 모드로 증류한 모델은 3D 재구성에 노이즈가 끼고, 증류하지 않은 3D 모드 확산 모델은 결과가 흐리다.

## 하나의 DiT에서 나오는 latent 추정과 3D 가우시안

사전학습의 입력은 다중 뷰 이미지 $\mathcal{X}$, 카메라 $\mathcal{C}$, 조건 $y$(텍스트 또는 단일 뷰 이미지)다. 이미지는 인코더 $E$를 거쳐 다중 뷰 latent $\mathcal{Z}=E(\mathcal{X})$가 되고, 순방향 확산으로 $\mathcal{Z}_t=\alpha_t\mathcal{Z}+\sigma_t\epsilon$이 된다. 카메라는 Reference-Point Plücker Coordinates 레이맵으로 표현하며, 디노이저는 3D 어텐션(attention) 블록을 추가한 Diffusion Transformer(DiT)다.

글자가 겹치는 기호가 많아 먼저 구분해 둔다.

| 기호 | 의미 |
|---|---|
| $\alpha_t$, $\sigma_t$ | 시각 $t$의 신호·노이즈 계수 |
| $\alpha$ (첨자 없음) | 가우시안의 불투명도 |
| $s(x_t,t)$ | 로그 밀도의 기울기(score) |
| $\boldsymbol{s}$ (굵은 글씨) | 가우시안의 스케일 |
| $\mu_{\mathrm{real}}$, $\mu_{\mathrm{fake}}$ | 교사·가짜 score 네트워크의 디노이징 추정 |
| $\boldsymbol{\mu}$ (굵은 글씨) | 가우시안의 중심 위치 |
| $R(\mathcal{G},\mathcal{C})$ | 가우시안 집합 $\mathcal{G}$를 카메라 $\mathcal{C}$로 렌더링한 이미지 |

DiT는 두 가지를 출력한다. 하나는 깨끗한 latent의 추정 $\hat{\mathcal{Z}}_{\mathrm{MV}}$이고, MV 모드는 이 값을 정답 $\mathcal{Z}$에 회귀시킨다.

$$
\mathcal{L}_{\mathrm{MV}}=\mathbb{E}_{\mathcal{X},t,\epsilon,y,\mathcal{C}}\left[\left\|\mathcal{Z}-\hat{\mathcal{Z}}_{\mathrm{MV}}\right\|^2\right]
\tag{4}
$$

다른 하나는 채널 차원 1024의 보조 다중 뷰 특징 $\mathcal{F}$다. 3D 모드는 이 특징을 3DGS 디코더에 넣어 픽셀마다 깊이 $\tau$, 회전 쿼터니언 $\boldsymbol{q}$, 스케일 $\boldsymbol{s}$, 불투명도 $\alpha$, 구면 조화 계수 $\boldsymbol{c}$를 얻는다. 디코더는 원래 latent 디코더의 가중치로 초기화하되, 입출력 채널이 달라지는 첫 합성곱 층과 마지막 합성곱 층만 새로 초기화한다.

깊이는 카메라 원점 $\boldsymbol{o}$와 광선 방향 $\boldsymbol{d}$를 써서 $\boldsymbol{\mu}=\boldsymbol{o}+\tau\boldsymbol{d}$로 가우시안 중심이 된다. 3D 모드의 손실은 새 시점에서 잰 렌더링 오차다.

$$
\mathcal{L}_{3\mathrm{D}}
=
\mathbb{E}_{\mathcal{X},t,\epsilon,y,\mathcal{C}}
\left[
\left\|
\mathcal{X}_{\mathrm{novel}}-R(\mathcal{G},\mathcal{C}_{\mathrm{novel}})
\right\|^2
\right]
\tag{5}
$$

새 시점에서 오차를 재는 효과는 $\boldsymbol{\mu}=\boldsymbol{o}+\tau\boldsymbol{d}$에서 읽을 수 있다. $\tau$를 바꾸면 중심은 자기 광선 위에서만 움직이므로, 그 가우시안을 만든 카메라에서 보면 투영 위치가 그대로다. 중심의 깊이가 틀렸다는 신호는 다른 카메라에서 렌더링했을 때 위치 오차로 나타난다. FlashWorld는 깊이 지도를 감독 신호로 쓰지 않으므로 기하 학습이 이 경로에 의존한다고 해석할 수 있다.

두 모드는 같은 latent 공간에서 만난다. 3D 모드로 디노이징할 때는 가우시안을 입력 카메라로 렌더링하고 다시 인코딩해 $\hat{\mathcal{Z}}_{3\mathrm{D}}=E(R(\mathcal{G},\mathcal{C}))$를 얻는다. 이 값은 $\hat{\mathcal{Z}}_{\mathrm{MV}}$와 같은 자리에 쓸 수 있으며, 뒤의 교차 모드 증류는 이 호환성 위에서 성립한다.

이중 모드 구조 자체는 선행 연구인 Dual3D에도 있다. Dual3D가 이미지 확산 모델에서 출발한 것과 달리 FlashWorld는 비디오 확산 모델 WAN2.2-5B-IT2V로 초기화한다. 저자들은 이 초기화가 더 빨리 수렴했고, 압축률이 높은 VAE 덕분에 24개 뷰와 480P 해상도를 다룰 수 있었다고 보고한다. 이미지 공간에서 latent 공간으로의 공간 다운샘플링 배율은 16이다.

![이중 모드 사전학습과 교차 모드 사후학습의 구조](/assets/img/posts/flashworld-high-quality-3d-scene-generation-with/figure3.jpg){: w="800" }
_그림 1. 왼쪽은 두 모드를 함께 학습하는 사전학습이다. 오른쪽 사후학습에서는 MV 모드 출력(파랑), 입력 뷰 렌더링(초록), 새 뷰 렌더링(노랑) 가운데 하나에 노이즈를 더하고 real score와 fake score의 차이로 학생을 갱신한다 (원문 Figure 3)_

## MV 모드의 score로 3D 모드 학생을 당기는 증류

사후학습의 뼈대는 [분포 정합 증류(Distribution Matching Distillation, DMD)](/posts/one-step-diffusion-with-distribution-matching-di/)다. 디노이저의 추정 $\mu(x_t,t)$는 노이즈가 섞인 분포의 score로 바꿀 수 있다.

$$
s(x_t,t)
=
\nabla_{x_t}\log p_t(x_t)
=
-\frac{x_t-\alpha_t\mu(x_t,t)}{\sigma_t^2}
\tag{2}
$$

DMD는 생성기 $G_\theta$의 출력 분포와 교사 분포 사이의 역방향 KL을 줄인다. $F(x,t)=\alpha_t x+\sigma_t\epsilon$을 순방향 확산이라 하면 기울기는 다음과 같다.

$$
\nabla\mathcal{L}_{\mathrm{DMD}}
=
-\mathbb{E}_{t}
\left(
\int
\left(
s_{\mathrm{real}}\bigl(F(G_{\theta}(z),t),t\bigr)
-
s_{\mathrm{fake}}\bigl(F(G_{\theta}(z),t),t\bigr)
\right)
\frac{dG_{\theta}(z)}{d\theta}
\,dz
\right)
\tag{3}
$$

식 (2)를 두 네트워크에 적용해 같은 $x_t$에서 빼면 $x_t$ 항이 소거된다.

$$
s_{\mathrm{real}}(x_t,t)-s_{\mathrm{fake}}(x_t,t)
=
\frac{\alpha_t}{\sigma_t^2}
\bigl(\mu_{\mathrm{real}}(x_t,t)-\mu_{\mathrm{fake}}(x_t,t)\bigr)
$$

경사 하강은 생성기 출력을 $\mu_{\mathrm{real}}-\mu_{\mathrm{fake}}$ 방향으로 옮긴다. $s_{\mathrm{real}}$은 교사 밀도가 높은 쪽으로 표본을 당기고, $s_{\mathrm{fake}}$는 학생 표본이 이미 몰려 있는 곳에서 밀어내는 역할을 한다. 두 추정이 같아지면 이 항의 기울기는 0이 된다. 이 균형은 $\mu_{\mathrm{fake}}$가 현재 학생의 분포를 제대로 추적할 때만 의미가 있다. 부록의 설정에서는 생성기를 한 번 갱신할 때마다 fake score 네트워크를 4번 갱신한다.

FlashWorld는 사전학습한 모델의 MV 모드를 고정해 교사 $\mu_{\mathrm{real}}$로 쓰고, 같은 모델의 다른 복사본을 $\mu_{\mathrm{fake}}$로 두어 학생의 출력으로 계속 갱신한다. 학생 $G_\theta$는 3D 모드로 초기화한 few-step 생성기다. 교사의 다중 뷰 표본에는 불일치가 섞여 있지만, 학생이 내놓는 뷰는 모두 가우시안 집합 하나를 렌더링한 결과다. 뷰마다 다른 장면을 따로 그릴 수 없으므로, 교사 분포에 가까워지는 과정이 하나의 3D 표현으로 설명되는 출력 안에서 진행된다고 해석할 수 있다. 학생을 사전학습된 3D 모드에서 시작하는 데에는 안정성 문제도 걸려 있다. 논문은 충분한 사전 지식 없이 시작하면 학습이 붕괴하기 쉽다고 설명한다.

실제 목적함수는 [DMD2](/posts/improved-distribution-matching-distillation-for/)를 따라 non-saturating GAN 손실을 더한다. 판별기 logit은 fake score 네트워크 끝에 합성곱 분류 분기를 붙여 얻고, 추정 R1 정규화로 학습을 안정시킨다. GAN 손실의 가중치는 생성기와 판별기 모두 $5\times10^{-3}$이다. DMD와 GAN 손실은 입력 뷰와 새 뷰 양쪽에 적용한다.

## 렌더링과 재인코딩을 끼워 넣은 4스텝 샘플링

학생은 디노이징과 노이즈 주입을 번갈아 수행한다. 시각 스케줄은 1000, 900, 750, 500 순이고, 앞 절의 정의를 실행 순서로 쓰면 다음과 같다.

```python
# 의사코드: student_3d = DiT + 3DGS 디코더
timesteps = [1000, 900, 750, 500]

def generate(y, C):
    Z = sample_normal()                       # 다중 뷰 latent 크기의 노이즈
    for i, t in enumerate(timesteps):
        gaussians = student_3d(Z, t, y, C)    # 가우시안 집합 G
        if i == len(timesteps) - 1:
            return gaussians                  # 마지막 스텝은 가우시안을 그대로 반환
        Z_hat = encode(render(gaussians, C))  # 입력 카메라로 렌더링 후 재인코딩
        t_next = timesteps[i + 1]
        Z = alpha[t_next] * Z_hat + sigma[t_next] * sample_normal()
```

매 스텝의 latent 추정이 렌더링에서 나오므로 다음 스텝의 입력도 하나의 3D 장면에서 유래한다. 마지막 스텝의 산출물은 가우시안이며 별도 재구성 단계가 없다.

이 구조의 대가는 학습 기울기의 경로에 있다. 식 (3)의 생성기 출력 자리에 $\hat{\mathcal{Z}}_{3\mathrm{D}}=E(R(\mathcal{G},\mathcal{C}))$를 넣고 연쇄 법칙으로 풀면 다음과 같다.

$$
\frac{d\hat{\mathcal{Z}}_{3\mathrm{D}}}{d\theta}
=
\frac{\partial E}{\partial R}\,
\frac{\partial R}{\partial \mathcal{G}}\,
\frac{d\mathcal{G}}{d\theta}
$$

score 차이가 네트워크 파라미터에 닿으려면 인코더와 래스터화를 모두 거꾸로 통과해야 한다. 추론에서는 순전파만 필요하지만, 학습에서는 렌더러와 인코더가 모두 미분 가능해야 하고 그 활성값도 메모리를 차지한다.

## 공유 백본의 MV 학생으로 부유 아티팩트를 누르는 손실

저자들은 위 증류만 쓰면 장면에 불안정한 부유 아티팩트(floating artifact)가 생길 수 있다고 보고하며, 렌더링과 latent 인코딩을 거친 기울기의 노이즈를 원인으로 추정한다. 대응책은 같은 DiT 백본을 공유하는 MV 모드 학생을 더 낮은 빈도로 함께 갱신하고, 두 모드의 출력을 맞추는 교차 모드 일관성(cross-mode consistency, CMC) 손실이다.

$$
\mathcal{L}_{\mathrm{CMC}}
=
\mathbb{E}_{z,t,\epsilon,y,\mathcal{C},i}
\left[
\left\|
E\bigl(R(G_{\theta,3\mathrm{D}}(\mathcal{Z}_{t_i},t_i,y,\mathcal{C}),\mathcal{C})\bigr)
-
G_{\theta,\mathrm{MV}}(\mathcal{Z}_{t_i},t_i,y,\mathcal{C})
\right\|^2
\right]
\tag{6}
$$

두 항은 같은 노이즈 latent $\mathcal{Z}_{t_i}$, 같은 시각, 같은 조건에서 계산한다. 첫 항은 3D 모드의 가우시안을 렌더링하고 다시 인코딩한 latent이고, 둘째 항은 렌더링과 인코딩을 거치지 않은 MV 모드의 예측이다. 논문은 MV 모드의 예측이 렌더링 기울기의 불안정성에 덜 영향받으므로 이 손실이 3D 모드를 안정시킨다고 설명한다. 가중치 $\lambda$는 0.1이다. $\lambda$는 식 (6) 안에 나타나지 않으므로 전체 목적함수에서 이 손실에 곱하는 계수로 읽는 것이 자연스럽다.

> 부록에 따르면 MV 모드의 예측은 실제로는 v-prediction이고 스케줄은 flow matching이다. 식 (6)의 $G_{\theta,\mathrm{MV}}$가 네트워크 출력 그대로인지 깨끗한 latent로 변환한 값인지는 명시되어 있지 않다. 첫 항이 latent이므로 둘째 항도 깨끗한 latent 추정으로 바꿔 비교한다고 읽을 수 있지만, 이는 식의 형태에서 끌어낸 해석이며 재구현할 때 확인해야 한다.
{: .prompt-warning }

학습 과제는 MV 모드, 3D 모드의 입력 뷰, 3D 모드의 새 뷰를 1:3:1의 확률 비로 뽑는다. 둘째 항으로 기울기를 흘릴지, 끊고 고정 목표로 쓸지도 식 (6)만으로는 정해지지 않는다.

## 정답 뷰 없이 이미지와 카메라 궤적만으로 학습하는 구간

고품질 다중 뷰 데이터는 양과 다양성이 제한적이다. 이미지와 비디오를 섞는 일반적인 사전학습은 DiT 백본에는 도움이 되지만 3DGS 디코더를 최적화하지 못하므로, 디코더가 처리할 수 있는 입력 범위가 좁게 남을 수 있다.

사후학습의 손실은 이 제약을 피할 여지를 준다. 식 (5)는 정답 새 뷰 $\mathcal{X}_{\mathrm{novel}}$을 요구하지만, 식 (3)은 노이즈 $z$에서 만든 학생의 출력과 두 score 네트워크만으로 계산된다. 조건 $y$와 카메라 $\mathcal{C}$만 있으면 정답 다중 뷰 없이도 3DGS 디코더까지 기울기가 전달된다. FlashWorld는 이 단계에서 이미지 데이터셋에서 뽑은 이미지·텍스트 조건에 무작위 카메라 궤적을 짝지어 분포 밖(out-of-distribution, OOD) 데이터로 쓴다. GAN 손실은 분포 불일치를 막기 위해 이 구간에서 제외한다. 다중 뷰 데이터와 OOD 데이터의 표집 비율은 2:1이다.

| 구분 | 데이터 | 성격 | 해상도 |
|---|---|---|---|
| 다중 뷰 | MVImgNet | 객체 중심 | 480×704 |
| 다중 뷰 | RealEstate10K | 실내 장면 | 704×480 |
| 다중 뷰 | DL3DV10K | 범용 장면 | 704×480 |
| OOD | 비공개 비디오 데이터셋의 이미지·텍스트 + RealEstate10K·WorldScore 궤적 | 범용 | 704×480 |
| OOD | Echo4O 이미지 + WildRGBD 궤적 | 양식화된 객체 중심 | 480×704 |

## Text-to-3D 600개 프롬프트에서 갈린 화질과 미학 점수

텍스트 입력의 정량 비교는 T3Bench, DL3DV, WorldScore에서 뽑은 600개 프롬프트로 이뤄졌다. 비교 대상이 모두 3DGS를 출력하므로 카메라 제어와 3D 일관성 지표는 제외하고 렌더링 품질과 텍스트 정렬만 쟀다. 모든 지표는 높을수록 좋다.

| 데이터 | 방법 | Q-Align IQA | Q-Align IAA | CLIP IQA+ | CLIP Aesthetic | CLIP Score |
|---|---|---:|---:|---:|---:|---:|
| T3Bench | Director3D | 3.24 | 1.95 | 0.43 | 4.70 | **27.84** |
| T3Bench | Prometheus | 2.34 | 1.92 | 0.34 | **4.76** | 24.85 |
| T3Bench | FlashWorld | **4.12** | **2.26** | **0.54** | 4.49 | 27.68 |
| DL3DV | Director3D | 2.51 | 1.78 | 0.34 | 4.55 | 26.12 |
| DL3DV | Prometheus | 2.07 | 1.99 | 0.35 | 4.69 | 23.49 |
| DL3DV | FlashWorld | **3.96** | **2.27** | **0.50** | **4.77** | **27.63** |
| WorldScore | Director3D | 2.55 | 2.47 | 0.35 | 5.32 | 29.05 |
| WorldScore | Prometheus | 2.45 | **2.94** | 0.37 | **5.65** | 28.07 |
| WorldScore | FlashWorld | **3.76** | 2.55 | **0.49** | 5.08 | **29.13** |

화질 지표인 Q-Align IQA와 CLIP IQA+는 세 데이터 모두에서 FlashWorld가 가장 높다. 미학 계열에서는 결과가 갈린다. CLIP Aesthetic은 T3Bench와 WorldScore에서 세 방법 중 가장 낮고, WorldScore의 Q-Align IAA는 Prometheus가 앞선다. 저자들은 CLIP Aesthetic이 매끄러운 출력에 더 높은 점수를 줄 때가 있다고 설명한다. CLIP Score는 T3Bench에서 Director3D보다 낮고 나머지 두 데이터에서 가장 높다.

같은 과제의 정성 비교에는 위 표에 없는 SplatFlow와 VideoRFSplat도 들어 있다. 논문은 두 방법의 결과에 흐린 아티팩트가 있고 바닥이나 잔디 같은 세부를 재현하기 어려워한다고 지적한다. Director3D에서는 장면별 정제가 흐림과 물결 모양 아티팩트를 자주 만들고, 정제를 쓰지 않는 Prometheus에서는 MV 지향 파이프라인의 불일치 때문에 장면이 흐려지거나 의자 다리 같은 물체의 기하가 틀어진다고 설명한다. SplatFlow와 VideoRFSplat에 대한 평가는 지표 없이 제시된 예시를 근거로 한다.

이미지 입력에서 CAT3D, Bolt3D, Wonderland와 비교한 결과도 정성 비교다. 세 방법이 오픈소스로 공개되지 않아 각 프로젝트 페이지의 비디오를 사용했고, 카메라 자세와 내부 파라미터는 ViPE로 추정했다. 논문은 잎, 철제 울타리, 촉수 같은 세부 구조의 복원을 FlashWorld의 장점으로 든다.

## WorldScore 평균 68.72점과 3위에 머문 3D Consistency

WorldScore의 정적 부분집합은 입력 이미지, 텍스트 프롬프트, 카메라 궤적을 함께 주는 2,000개 예제로 구성된다. 비교 대상은 [WonderJourney](/posts/wonderjourney-going-from-anywhere-to-everywhere/), LucidDreamer, [WonderWorld](/posts/wonderworld-interactive-3d-scene-generation-from/)다.

| 방법 | 3D Consistency | Photometric Consistency | Object Control | Content Alignment | Style Consistency | Subjective Quality | 평균 |
|---|---:|---:|---:|---:|---:|---:|---:|
| WonderJourney | 80.60 | 79.03 | 34.81 | 38.37 | 67.52 | **61.49** | 60.30 |
| LucidDreamer | **90.37** | **90.20** | 43.48 | **59.41** | 66.41 | 48.02 | 66.32 |
| WonderWorld | 86.91 | 85.56 | **52.09** | 56.82 | 75.92 | 41.28 | 66.43 |
| FlashWorld | 85.87 | 86.72 | 49.61 | 53.96 | **81.52** | 54.63 | **68.72** |

FlashWorld는 평균이 가장 높지만, 단독 1위 항목은 Style Consistency 하나이고 Photometric Consistency, Object Control, Subjective Quality는 2위다. 평균 우위는 여러 항목에서 고르게 상위권에 든 결과다.

3D 일관성을 내세운 방법이 3D Consistency에서 3위인 점은 구분해서 읽어야 한다. 모든 뷰가 같은 가우시안에서 렌더링된다는 성질은 표현 차원의 일관성이며, 그 기하가 정확하다는 보장은 아니다. 논문은 비교 방법들이 평가 프로토콜과 가까운 단안 깊이 추정 모델을 쓰는 반면 FlashWorld는 RGB 감독에만 의존한다는 점을 원인으로 든다. Content Alignment가 3위인 데 대해서는 앵커 프레임의 내용을 직접 조작하지 않기 때문이라고 설명한다.

평가 조건에도 확인할 점이 있다. 원래 WorldScore는 대부분의 지표를 앵커 프레임에서만 재는데, 저자들은 이를 일정 구간에서 무작위로 뽑은 프레임으로 다시 계산했고 Camera Control 항목을 뺐다. 따라서 위 수치를 원 프로토콜로 잰 점수와 바로 비교하기 어렵다. 또한 OOD 학습 데이터에 WorldScore 카메라 궤적이 들어 있으므로, 적어도 궤적 분포는 학습에서 접하지 못한 조건이라고 보기 어렵다.

![WorldScore 벤치마크에서 FlashWorld와 세 기준 방법의 생성 장면](/assets/img/posts/flashworld-high-quality-3d-scene-generation-with/figure6.jpg){: w="700" }
_그림 2. 논문이 점수에 충분히 반영되지 않을 수 있다고 지적한 부자연스러운 전환, 끊긴 내용, 구멍을 기준 방법의 결과에서 확인하는 비교다. 왼쪽이 FlashWorld, 오른쪽이 위에서부터 WonderWorld, LucidDreamer, WonderJourney다 (원문 Figure 6)_

## 9초와 비교된 시간들의 GPU 조건

| 비교 | 기준 방법 | FlashWorld |
|---|---|---|
| Image-to-3D | CAT3D 77분, Wonderland 5분, Bolt3D 15초 (A100) | 9초 (H20) |
| Text-to-3D | Director3D 7분, Prometheus 15초 (H20) | 9초 (H20) |
| WorldScore | WonderJourney 6분, LucidDreamer 6분, WonderWorld 10초 (H100) | 9초 (H20) |
| 자체 변형 | MV 확산 1분, 3D 확산 1분, MV 증류 7초 (H20) | 9초 (H20) |

초록은 기존 연구보다 10~100배 빠르다고 요약하지만, 이 배율이 표의 모든 비교에 적용되지는 않는다. Bolt3D와 Prometheus는 15초, WonderWorld는 10초로 이미 초 단위에 있다. GPU가 통일된 비교는 Text-to-3D와 자체 변형뿐이므로 나머지 행의 시간 차이에는 하드웨어 차이가 섞여 있다. Text-to-3D에서도 출력 조건은 같지 않은데, 논문은 FlashWorld가 더 높은 해상도와 더 많은 프레임을 생성하면서 이 시간을 유지한다고 설명한다.

자체 변형끼리 비교하면 속도 향상의 대부분은 증류에서 나온다. 확산 모델 변형은 모드와 무관하게 1분이고, 증류한 변형은 7초와 9초다. MV 증류보다 최종 모델이 느린 것은 스텝 사이에 렌더링과 재인코딩이 들어가는 구조와 방향이 맞는다.

## CMC 손실을 빼면 화질 점수는 대체로 오르고 부유물이 생긴다

절제 실험은 Text-to-3D의 같은 세 데이터에서 수행했다. 아래는 다섯 지표 가운데 화질(Q-Align IQA)과 텍스트 정렬(CLIP Score)을 옮긴 것이다.

| 변형 | T3Bench IQA | T3Bench CLIP | DL3DV IQA | DL3DV CLIP | WorldScore IQA | WorldScore CLIP |
|---|---:|---:|---:|---:|---:|---:|
| A. MV 확산 | 3.11 | 25.34 | 2.64 | 24.49 | 2.48 | 27.40 |
| B. 3D 확산 | 2.61 | 22.92 | 2.71 | 22.71 | 2.74 | 26.11 |
| C. MV 증류 | 3.46 | 26.95 | 2.99 | 26.41 | 3.06 | 28.71 |
| D. CMC 제외 | **4.12** | 27.59 | **4.02** | **27.90** | **3.90** | 29.09 |
| E. OOD 제외 | 3.98 | 27.04 | 3.89 | 27.45 | 3.66 | 28.76 |
| F. 전체 모델 | **4.12** | **27.68** | 3.96 | 27.63 | 3.76 | **29.13** |

학생의 모드를 바꾼 효과는 C를 D·E·F와 비교할 때 드러난다. 모두 증류 모델이지만 3D 모드를 학생으로 둔 D·E·F가 여섯 칸 모두에서 C보다 높다. CMC 손실이나 OOD 데이터 중 하나를 빼도 순서가 유지되므로, 이 차이를 둘 중 한 요소의 효과로 돌리기는 어렵다. 증류 전의 3D 확산 모델 B는 CLIP Score가 세 데이터 모두에서 가장 낮고 IQA도 D·E·F에 못 미친다. 3D 모드의 품질은 사전학습만으로 확보되지 않고 교차 모드 증류를 거치며 올라간 것이다.

CMC 손실의 효과는 이 지표들로 뒷받침되지 않는다. CMC를 뺀 D는 DL3DV에서 다섯 지표 모두 전체 모델보다 높고, WorldScore에서도 CLIP Score를 제외한 네 지표가 더 높다. T3Bench에서는 IQA가 같고 나머지 지표의 우열이 엇갈린다. 논문이 CMC의 근거로 제시하는 것은 정성 관찰, 즉 D에서 부유하거나 중복된 아티팩트가 생기기 쉽다는 점이다. 사용한 지표는 렌더링 이미지의 화질과 텍스트 정렬을 재며 부유물을 직접 측정하지 않는다. CMC의 이득을 재현 실험에서 확인하려면 기하 오류를 따로 재는 지표가 필요하다.

OOD 데이터의 효과는 텍스트 정렬에서 나타난다. E와 F를 비교하면 CLIP Score가 T3Bench에서 27.04 대 27.68, WorldScore에서 28.76 대 29.13으로 전체 모델이 높다. 다중 뷰 학습 데이터와 같은 계열인 DL3DV에서는 27.45 대 27.63으로 간격이 더 좁다. 반면 Q-Align IAA는 T3Bench에서 E가 2.50, F가 2.26으로 OOD를 뺀 쪽이 높아, 모든 지표가 함께 개선되지는 않았다.

![절제 변형별 벽시계와 해바라기 프롬프트의 생성 결과](/assets/img/posts/flashworld-high-quality-3d-scene-generation-with/figure7.jpg){: w="800" }
_그림 3. 왼쪽부터 MV 확산, 3D 확산, MV 증류, CMC 제외, OOD 제외, 전체 모델이다. CMC 제외 모델의 부유·중복 아티팩트와, OOD 제외 모델이 해바라기 프롬프트의 "field"를 놓치는 의미 불일치를 보기 위한 비교다 (원문 Figure 7)_

## 64장의 H20과 RGB 감독이 정하는 적용 범위

추론은 단일 GPU에서 9초지만 학습에는 두 단계 모두 H20 64장이 들어간다.

| 항목 | 사전학습 | 사후학습 |
|---|---|---|
| 학습률 | DiT·3DGS 디코더 $2\times10^{-6}$ | 생성기 $1\times10^{-6}$, 판별기 $5\times10^{-7}$ |
| 전체 스텝 | 20,000 | 10,000 |
| 워밍업 | 1,000 | 1,000 |
| 소요 시간 | 약 3일 | 약 2일 |

공통 설정은 배치 크기 64, bf16 정밀도, Adam($\beta_1=0.9$, $\beta_2=0.95$), weight decay $1\times10^{-6}$이며, 학습 효율과 메모리 활용을 위해 FSDP와 activation checkpointing을 쓴다. OOD 학습에 쓴 이미지와 텍스트 일부는 비공개 비디오 데이터셋에서 왔으므로, 설정을 그대로 따르더라도 같은 일반화 성능이 재현되는지는 별도로 확인해야 한다.

저자들이 밝힌 한계는 두 가지다. 뷰 수를 늘렸어도 생성 장면의 다양성과 규모는 기존 데이터셋의 범위에 묶여 있다. 또한 세밀한 기하, 거울 반사, 관절이 있는 물체를 정확하게 생성하기 어렵다. 논문은 깊이 사전 지식과 3D 구조 정보를 넣으면 완화될 수 있다고 본다. 부록은 깊이 감독 없이도 의미 있는 깊이 지도를 렌더링할 수 있음을 정성 결과로 보이지만, 이는 깊이의 정확도를 잰 실험은 아니다.

이 실험들이 가장 직접 뒷받침하는 용도는 빠르게 볼 수 있는 고화질 렌더링이다. 충돌 판정이나 로봇 시뮬레이션처럼 기하 정확도가 필요한 용도에서는 WorldScore의 3D Consistency 결과와 저자들이 밝힌 세밀한 기하의 한계를 먼저 고려해야 한다. 자기회귀 생성과 동적 4D 장면으로의 확장은 후속 과제로 남아 있다.
