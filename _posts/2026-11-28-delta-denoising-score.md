---
title: "Delta Denoising Score"
seo_title: "Delta Denoising Score 논문 리뷰: 원본을 지키는 텍스트 이미지 편집"
date: 2026-11-28 11:24:02 +0900
permalink: /posts/delta-denoising-score/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-editing, score-distillation, image-translation]
description: "Delta Denoising Score가 목표와 참조 이미지의 노이즈 예측 차이로 원본의 디테일 손실을 줄이는 방법과, 이 신호로 학습한 이미지 변환 모델의 실험을 살펴본다."
related: [diffedit, instructpix2pix, dreambooth]
paper:
  authors: "Amir Hertz, Kfir Aberman, Daniel Cohen-Or"
  venue: "ICCV 2023"
  presentation: "Poster"
  institutions: ["Google Research", "Tel Aviv University"]
  notable_authors: ["Daniel Cohen-Or"]
---

## 원본 프롬프트에서도 이미지를 흐리는 SDS

DreamFusion의 점수 증류 샘플링(Score Distillation Sampling, SDS)은 2D 확산 모델의 생성 사전분포를 이용해 미분 가능한 생성기를 최적화한다. 기존 이미지를 편집할 때는 생성기 출력을 원본으로 초기화하고 목표 캡션으로 SDS 갱신을 반복할 수 있다. 논문의 스노보드 예시에서는 판다가 다람쥐로 바뀌는 동안 주변 디테일도 흐려졌다. 판다를 생성할 때 쓴 캡션을 그대로 넣어도 이미지가 흐려졌다. 캡션을 바꾸기 전부터 원본을 움직이는 갱신이 발생한다는 관찰이 DDS의 출발점이다.

SDEdit은 입력에 노이즈를 더하고 정해진 시점부터 목표 텍스트를 조건으로 역확산한다. [DiffEdit](/posts/diffedit/)은 DDIM 역변환(inversion)과 자동 생성 마스크를 이용해 배경을 보존한다. Delta Denoising Score(DDS)는 현재 이미지와 목표 캡션에서 얻은 노이즈 예측에서 원본 이미지와 원본 캡션으로 얻은 예측을 빼고, 이 차이로 마스크 없이 이미지를 갱신한다. 논문은 같은 신호로 짝지어진 정답 이미지 없이 이미지 변환 네트워크도 학습한다.

## 같은 노이즈를 넣고 참조 예측을 빼는 DDS

$z=g_\theta(\cdot)$는 최적화 중인 이미지의 잠재 표현(latent representation), $y$는 목표 캡션의 임베딩이다. $\hat z$와 $\hat y$는 각각 고정된 원본 잠재 표현과 그 내용을 설명하는 캡션의 임베딩이다. 논문의 실험은 Stable Diffusion의 잠재 공간에서 이루어진다. 순방향 노이징(forward noising)은 시점 $t\sim\mathcal U(0,1)$와 가우시안 노이즈 $\epsilon\sim\mathcal N(0,I)$를 샘플링해 다음과 같이 $z_t$를 만든다.

$$
z_t=\sqrt{\alpha_t}\,z+\sqrt{1-\alpha_t}\,\epsilon.
$$

스케줄 $\alpha_t$가 시점별 신호와 노이즈의 비중을 정한다. 파라미터가 $\phi$인 예측기 $\epsilon_\phi$의 확산 손실은 예측 노이즈와 주입 노이즈의 제곱 오차에 시점별 가중치 $w(t)$를 적용한다.

$$
\mathcal L_{\mathrm{Diff}}(\phi,z,y,\epsilon,t)
=
w(t)\left\|\epsilon_\phi(z_t,y,t)-\epsilon\right\|_2^2.
$$

논문은 이후 점수 설명에서 $w(t)$를 생략한다. 편집에 쓰는 분류기 없는 가이던스(classifier-free guidance, CFG)는 같은 $z_t$에서 얻은 조건부 예측과 무조건부 예측을 결합한다.

$$
\epsilon_\phi^\omega(z_t,y,t)
=
(1+\omega)\epsilon_\phi(z_t,y,t)
-
\omega\epsilon_\phi(z_t,t).
$$

가이던스 스케일 $\omega$가 커질수록 캡션을 조건으로 넣었을 때 생기는 예측 차이가 증폭된다. 식 (1) 직전 확산 손실 도함수의 U-Net 야코비안은 노이즈가 섞인 입력 $z_t$에 대한 미분 항이다. SDS는 이 야코비안을 생략하고, CFG 예측에서 주입 노이즈를 뺀 잔차를 $\partial z_t/\partial\theta$를 통해 생성기 쪽으로 전달한다. 위 노이징 식에서 $t$와 $\epsilon$을 고정하면 이 항은 $\sqrt{\alpha_t}\,\partial z/\partial\theta$로 전개된다. 논문은 식 (2)에서 SDS 갱신을 텍스트에 맞추는 방향 $\delta_{\mathrm{text}}$와 디테일 손실에 관여하는 편향 성분 $\delta_{\mathrm{bias}}$로 나눈다. 두 성분은 현재 이미지, 캡션, 노이즈, 시점에 따라 달라진다.

DDS는 각 갱신에서 같은 $t$와 $\epsilon$으로 $z_t$와 $\hat z_t$를 만든다. 델타 노이징 손실은 목표 가지와 참조 가지의 CFG 예측 차이를 제곱 노름으로 잰다. 실제 DDS 갱신에는 확산 모델의 입력 야코비안을 생략한 식 (3)을 쓴다.

$$
\nabla_\theta\mathcal L_{\mathrm{DDS}}
=
\left(
\epsilon_\phi^\omega(z_t,y,t)
-
\epsilon_\phi^\omega(\hat z_t,\hat y,t)
\right)
\frac{\partial z}{\partial\theta}.
\tag{3}
$$

괄호 안의 예측 차이는 잠재 공간의 갱신 신호다. 식 (3)의 출력 야코비안 $\partial z/\partial\theta$를 통해 이 신호가 $\theta$로 전달된다. 한 장을 직접 편집할 때는 $z=\theta$로 두므로 예측 차이가 잠재 표현에 직접 전달된다.

![목표 가지와 고정 참조 가지에서 노이즈를 예측하는 SDS와 DDS의 비교](/assets/img/posts/delta-denoising-score/figure1.jpg){: w="700" }
_그림 1. 거북이와 연을 유지하면서 석양을 추가하는 편집을 SDS와 DDS로 비교한다._

식 (4)의 SDS 차감은 두 가지의 노이즈 예측을 $a$, $b$로 놓으면 잠재 공간의 잔차 수준에서 다음과 같이 전개된다.

$$
(a-\epsilon)-(b-\epsilon)=a-b.
$$

같은 $\epsilon$을 공유하면 잔차에 직접 들어간 주입 노이즈 항이 상쇄된다. 두 예측은 각각 노이즈가 섞인 잠재 표현을 입력받는다. 식 (5)는 이미지와 캡션이 정렬된 참조 쌍에서 얻은 SDS 점수를 참조 편향 $\hat\delta_{\mathrm{bias}}$의 추정값으로 사용한다. 정렬된 쌍에서는 텍스트에 맞추기 위해 이미지를 움직이는 평균 갱신이 작다는 가정이다. 식 (2)의 분해를 적용하면 차감 뒤에는 텍스트 방향과 편향 차이 $\delta_{\mathrm{bias}}-\hat\delta_{\mathrm{bias}}$가 남는다. 두 편향이 비슷하면 그 차이가 작아져 갱신 방향은 $\nabla_\theta\mathcal L_{\mathrm{DDS}}\approx\delta_{\mathrm{text}}$로 근사된다.

한 번의 갱신에서 참조 점수는 고정된 원본으로 평가하고, 차감 결과는 현재 출력 $z$를 만든 경로로 전달한다.

```text
t, noise ← 시점과 노이즈를 한 번 샘플링
z_t      ← forward_noise(z, t, noise)
ref_t    ← forward_noise(ref, t, noise)

target    ← predict_cfg(z_t, target_caption, t, guidance)
reference ← predict_cfg(ref_t, source_caption, t, guidance)
delta     ← target - reference

grad_theta ← delta를 고정하고 z의 파라미터 경로로 전달
theta      ← grad_theta를 사용해 옵티마이저로 갱신
```

## 정렬된 쌍의 SDS 노름과 대응 이미지의 방향 유사도

저자들은 COCO 검증 세트의 캡션 100개로 Stable Diffusion 이미지를 생성했다. 각 시점에서 이미지와 캡션 한 쌍당 노이즈를 바꿔 SDS 그래디언트의 $L_2$ 노름을 200회 측정하고, 쌍별 평균을 다시 100쌍에 걸쳐 평균했다. 같은 이미지에 캡션을 뒤섞은 100쌍을 대조군으로 두었다. 이미지와 캡션이 일치하는 경우에도 평균 노름이 상당했다. 이 통계량은 표본마다 발생하는 갱신의 크기를 보여준다.

저자들은 [InstructPix2Pix](/posts/instructpix2pix/)의 합성 이미지 쌍 10,000개를 사용해 편향 방향이 유사하다는 가정을 평가했다. 각 이미지에 해당 캡션을 연결한 채 두 SDS 그래디언트의 코사인 유사도(cosine similarity)를 시점별로 비교했다. 대조군에서도 각 이미지와 캡션의 정렬을 유지하고 이미지 사이의 대응만 바꿨다. 서로 대응하는 이미지 쌍에서 유사도가 높았다는 결과는 두 SDS 갱신이 비슷한 방향 성분을 공유한다는 근거다. 차감 뒤 남는 편향의 크기는 두 편향의 방향과 크기에 함께 좌우된다.

![시점별 SDS 그래디언트 노름과 두 SDS 방향의 코사인 유사도](/assets/img/posts/delta-denoising-score/figure8.png){: w="700" }
_그림 8. 왼쪽은 이미지와 캡션의 정렬 여부에 따른 평균 SDS 노름, 오른쪽은 이미지 사이의 대응 여부에 따른 SDS 방향의 코사인 유사도다._

## 직접 편집에서 CFG를 높일 때의 원본 충실도

직접 편집 비교에는 InstructPix2Pix 학습 데이터의 원본·목표 프롬프트 1,000쌍을 사용했다. 데이터셋에 들어 있는 Prompt-to-Prompt 결과 쌍에서는 원본 이미지를 가져와 편집을 시작했다. 목표 텍스트와 편집 결과의 대응은 CLIP 점수로, 원본과 편집 결과의 지각적 거리는 LPIPS로 측정했다. 높은 CLIP 점수는 목표 텍스트와의 높은 대응을, 낮은 LPIPS는 원본과의 작은 지각적 거리를 뜻한다.

도시의 플라밍고를 청동 조각으로 바꾸는 예시에서는 CFG 스케일 $\omega$를 3, 15, 30으로 바꿨다. 낮은 스케일에서는 수렴이 느리고 목표 캡션의 반영이 약했으며, 높은 스케일에서는 원본 충실도가 떨어졌다. 1,000개 예시를 집계한 그림 9에서는 DDS의 CFG를 7.5에서 15로 높였을 때 CLIP 점수가 거의 그대로인 채 LPIPS가 크게 올랐다.

![DDS의 CFG 스케일별 CLIP 점수와 LPIPS 및 SDEdit·PnP 비교](/assets/img/posts/delta-denoising-score/figure9.png){: w="700" }
_그림 9. 녹색 DDS 곡선의 CFG 스케일은 3, 5, 7.5, 15다. 보라색 SDEdit 곡선의 설정 표식은 45%, 60%, 75%, 90%이며, PnP는 청록색 점 하나로 표시된다._

사용자 평가에서는 100명이 목표 문장 반영, 원본 충실도, 전체 품질을 기준으로 두 편집 결과 중 하나를 골랐다. 총 2,400개 응답을 모았으며, 표 1은 비교 방법별 800개 응답에서 DDS가 선택된 비율이다.

| PnP | SDEdit | Text2LIVE |
|---:|---:|---:|
| 70.9% | 72.1% | 75.5% |

## 작업 임베딩을 조건으로 쓰는 이미지 변환 네트워크

직접 DDS 최적화는 이미지마다 원본·목표 캡션을 요구하고, 논문에서 편집당 약 20초가 걸렸다. 실제 사진의 직접 편집 품질은 합성 이미지보다 낮았다. 학습형 변환은 이미지별 최적화를 여러 입력에 재사용할 수 있는 네트워크 $g_\theta$의 학습으로 옮긴다. 원본 이미지 집합과 원본·목표 분포를 설명하는 캡션으로 학습 신호를 만들기 때문에, 원본마다 편집 정답을 마련할 필요가 없다.

다중 작업 모델은 한 학습 반복에서 원본 이미지 $\hat z_i$와 그 캡션 $\hat y_i$, 작업 임베딩 $k_j$와 대응하는 목표 캡션 $y_j$를 뽑는다. 출력 $z=g_\theta(\hat z_i\mid k_j)$를 목표 가지에, $\hat z_i$를 참조 가지에 넣어 DDS로 네트워크를 갱신한다. 초반에 출력이 입력에 가깝도록 항등 정규화(identity regularization)도 더한다.

$$
\mathcal L_{\mathrm{ID}}
=
\lambda_{\mathrm{id}}(t)
\left\|g_\theta(\hat z_i\mid k_j)-\hat z_i\right\|_2^2.
$$

이 식의 $t$는 학습 반복 번호다. 가중치 $\lambda_{\mathrm{id}}(t)$는 초반에 원본 보존에 더 큰 비중을 주고, 학습이 진행되면서 코사인 감쇠(cosine decay)로 그 제약을 완화한다.

![원본 이미지와 작업 임베딩으로 예측한 출력을 DDS로 학습하는 구조](/assets/img/posts/delta-denoising-score/figure6.jpg){: w="700" }
_그림 6. 작업 임베딩은 변환 네트워크의 입력이고, 대응하는 목표 캡션은 학습 시 DDS 점수를 계산하는 데 쓰인다._

실험에서는 학습 설정마다 직접 작성한 캡션 5~20개로 Stable Diffusion 합성 이미지 5,000장을 만들었다. 변환 네트워크는 사전 학습된 Stable Diffusion에서 출발해 노이즈 잠재 입력을 원본 이미지의 잠재 표현으로 바꿨다. 텍스트 조건 자리에는 작업을 설명하는 문구의 임베딩으로 초기화한 학습 가능 작업 임베딩을 넣어 교차 어텐션(cross-attention)으로 주입했다. 시점 조건 자리에는 $t=0.5$의 위치 임베딩으로 초기화한 별도의 작업별 임베딩을 넣고, 적응형 그룹 정규화(adaptive group normalization)로 주입했다. 추론 시에는 입력 이미지와 작업을 받아 한 번의 순전파(feed-forward pass)로 결과를 낸다.

## 고양이의 자세를 잃는 모드 붕괴와 CFG 워밍업

고양이를 사자로 바꾸는 단일 작업에서 CFG 워밍업(warmup)을 제거한 결과는 논문 그림 7의 세 번째 열이다. 입력 고양이의 자세와 구도가 달라도 비슷한 사자가 비슷한 위치에 나타나는 모드 붕괴(mode collapse)가 관찰됐다. 저자들은 네트워크가 고정된 영역에서 목표 캡션을 만족시키고 나머지 영역에서는 원본과의 유사도를 확보하는 국소해에 이르렀다고 해석했다. 전체 설정은 낮은 CFG에서 시작해 스케일을 점차 높인다. 학습이 진행되면서 네트워크가 원본에 가하는 변화의 폭을 넓히는 방식이다.

항등 정규화와 워밍업을 유지하고 DDS를 기본 SDS로 바꾼 설정에서는 모드 붕괴를 피했지만, 사자로의 변환 품질과 입력의 고주파 디테일 보존이 떨어졌다. 보라색 털모자의 무늬가 그 차이를 보여준다.

## 합성 고양이로 학습한 모델의 실사진 변환

다중 작업 모델은 합성 고양이 사진으로 학습한 뒤 ILSVRC와 COCO의 고양이 사진 500장을 평가했다. 각 사진을 개, 사자, 곰, 다람쥐로 바꾸어 총 2,000개의 변환 결과를 비교했다. 표 2에서 DDS는 원본과의 지각적 거리를 나타내는 LPIPS가 가장 낮았다. 목표 캡션과의 대응을 나타내는 CLIP 점수는 DiffusionCLIP이 가장 높았다.

| 방법 | CLIP 점수 ↑ | LPIPS ↓ |
|---|---:|---:|
| DiffusionClip | **0.251 ± 0.022** | 0.572 ± 0.0594 |
| PnP | 0.221 ± 0.036 | 0.31 ± 0.075 |
| InstructPix2Pix | 0.2190 ± 0.037 | 0.322 ± 0.215 |
| DDS | 0.225 ± 0.031 | **0.104 ± 0.061** |

논문 그림 11에서는 같은 고양이를 네 동물로 바꾼 결과를 비교했다. DDS 결과에서는 동물의 위치와 가방을 비롯한 주변 구도가 대체로 유지됐다.

저자들은 한 번의 순전파로 수행한 이 모델의 추론이 샘플마다 반복 확산을 수행하는 비교 방법보다 50배 빠르다고 보고했다. 이 가속은 평가에 사용한 변환 작업을 사전에 학습한 모델의 추론에서 얻었다.

## 자세를 크게 바꿀 때의 개체 정체성 보존

저자들은 DDS가 큰 자세 변화나 물체의 위치 이동에 어려움을 보인다고 보고했다. 그림 12에서 서 있는 개를 뛰는 개로 바꾸자 원본 개의 정체성이 약해졌다. 같은 예시에서 [DreamBooth](/posts/dreambooth/)로 확산 모델을 개인화 미세조정한 뒤 DDS를 적용하자 정체성 보존이 개선됐다. 더 다양한 편집 작업에서의 일반화와 3D 형상, 비디오, 모션으로의 확장은 후속 과제로 제시했다.
