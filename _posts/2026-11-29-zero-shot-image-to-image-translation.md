---
title: "Zero-shot Image-to-Image Translation"
seo_title: "pix2pix-zero 논문 리뷰: 학습 없이 하는 이미지 변환"
date: 2026-11-29 22:13:14 +0900
permalink: /posts/zero-shot-image-to-image-translation/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-editing, diffusion, cross-attention, ddim]
description: "pix2pix-zero는 출발·목표 문장의 CLIP 임베딩 차이로 편집 방향을 구하고, 교차 어텐션 가이던스로 입력 이미지의 구조를 보존하도록 유도한다. DDIM 역변환과 편집 절차를 살펴보고 네 과제에서 편집 적중률과 구조 보존이 어떻게 달라지는지 비교한다."
related: [ddim, ldm, instructpix2pix]
paper:
  authors: "Gaurav Parmar, Krishna Kumar Singh, Richard Zhang, Yijun Li, Jingwan Lu, and Jun-Yan Zhu"
  venue: "SIGGRAPH ’23 Conference Proceedings"
  url: "https://doi.org/10.1145/3588432.3591513"
---

고양이를 개로 바꾸면서 원본의 자세와 배경을 살리려면 편집할 내용과 보존할 구조를 함께 지정해야 한다. pix2pix-zero는 사용자가 출발·목표 도메인을 지정하면 두 도메인의 문장 임베딩에서 편집 방향을 구하고, 원본을 재구성할 때 얻은 교차 어텐션(cross-attention) 지도로 편집 중의 공간 구조를 유도한다. 이미지별 설명은 자동으로 만들며, 사전학습한 확산 모델을 과제별 추가 학습 없이 사용한다.

## 단어 교체로 지정하기 어려운 원본 구조

텍스트 조건 이미지 생성 모델에서 `cat`을 `dog`로 바꾸면 생성할 대상은 정해진다. 원본에서 물체가 있던 위치와 자세, 주변 배경을 보존하는 조건은 이 단어 교체에 들어 있지 않다. 입력 이미지를 노이즈가 있는 상태로 옮긴 뒤 새 텍스트 조건으로 잡음을 제거하는 SDEdit나 [DDIM](/posts/ddim/) 기반 편집에서도 원본 구조가 달라질 수 있다.

기존 조건부 생성적 적대 신경망(conditional GAN)은 흔히 과제별 학습을 거친다. 사전학습 GAN의 잠재 공간에서 편집하는 계열은 입력을 잠재 코드로 역변환(inversion)한 뒤 속성 방향으로 이동시킨다. 논문은 단일 범주로 정제된 데이터셋에 비해 복잡한 이미지에서 역변환 품질을 확보하기 어렵다고 설명한다. 확산 모델을 쓰는 Imagic은 이미지별 미세조정을 거치고, Prompt-to-Prompt는 원본 교차 어텐션 지도를 편집 과정에 재사용한다. pix2pix-zero는 편집 방향을 텍스트 조건에 더하고, 원본 어텐션 지도를 기준으로 편집 중의 잠재 코드를 조정한다.

## DDIM 역변환으로 재구성의 출발점 찾기

실험에서 Stable Diffusion은 입력 이미지 \(\tilde{x}\in\mathbb{R}^{512\times512\times3}\)를 잠재 코드 \(x_0\in\mathbb{R}^{64\times64\times4}\)로 인코딩한다. 앞의 두 축은 공간이고 마지막 축은 채널이다. BLIP으로 입력 이미지의 설명을 생성하고, CLIP 텍스트 인코더로 이를 조건 \(c\)로 바꾼다. 이후 역변환과 편집은 잠재 공간에서 진행된다.

역변환의 목표는 샘플링을 다시 시작할 때 입력 잠재 코드를 재구성할 수 있는 \(x_{\mathrm{inv}}\)를 찾는 것이다. 논문은 이 과정에 결정적 DDIM 전이를 사용한다. \(x_t\)는 시점 \(t\)의 잠재 코드, \(\bar{\alpha}_t\)는 DDIM의 시점별 스케일 계수, \(\epsilon_\theta(x_t,t,c)\)는 U-Net이 예측한 노이즈다. 식 (2)는 현재 잠재 코드에서 예측 노이즈의 기여를 빼고 신호 스케일로 나눠, 잡음 제거가 끝났을 때의 잠재 코드 \(f_\theta(x_t,t,c)\)를 추정한다.

$$
f_\theta(x_t,t,c)
=
\frac{x_t-\sqrt{1-\bar{\alpha}_t}\,\epsilon_\theta(x_t,t,c)}
{\sqrt{\bar{\alpha}_t}}.
$$

식 (2)를 \(x_t\)에 대해 정리하면 현재 상태는 \(\sqrt{\bar{\alpha}_t}\,f_\theta(x_t,t,c)+\sqrt{1-\bar{\alpha}_t}\,\epsilon_\theta(x_t,t,c)\)로 쓸 수 있다. 식 (1)은 이 두 예측을 그대로 두고 시점 \(t+1\)의 스케일로 다시 결합한다.

$$
x_{t+1}
=
\sqrt{\bar{\alpha}_{t+1}}\,f_\theta(x_t,t,c)
+
\sqrt{1-\bar{\alpha}_{t+1}}\,\epsilon_\theta(x_t,t,c).
$$

역변환은 \(x_0\)에서 노이즈를 늘리는 방향으로 진행한다. 마지막 잠재 코드 \(x_T\)가 \(x_{\mathrm{inv}}\)이며, 재구성과 편집은 모두 이 코드에서 샘플링을 시작한다.

### 여러 해상도에서 예측 노이즈의 자기상관 규제

저자들은 DDIM 역변환 중 예측한 노이즈가 가우시안 백색 잡음(Gaussian white noise)의 성질에서 벗어나면 편집이 어려워지는 현상을 관찰했다. 각 단계에서 U-Net이 **예측한 노이즈**에 두 손실을 적용해 위치 간 상관을 줄이고 평균과 분산이 각각 0과 1에 가까워지도록 한다.

$$
\mathcal L_{\mathrm{auto}}
=
\mathcal L_{\mathrm{pair}}
+
\lambda\mathcal L_{\mathrm{KL}}.
$$

\(\mathcal L_{\mathrm{pair}}\)는 같은 채널 안에서 원래 위치와 가로·세로로 이동한 위치의 자기상관(autocorrelation)을 규제한다. 모든 위치 쌍을 조밀하게 검사하는 비용을 줄이기 위해 \(64\times64\) 예측 노이즈에서 \(8\times8\)까지 네 해상도의 피라미드를 만든다. 저자들은 반복마다 이동량을 0과 해당 맵의 한 변 길이의 절반 사이에서 무작위로 뽑으며, 이동한 좌표는 순환 인덱싱(circular indexing)으로 처리한다고 설명한다.

피라미드의 다음 해상도는 \(2\times2\) 평균 풀링 결과에 2를 곱해 얻는다. 비상관·단위분산인 입력을 가정하면 네 값의 평균은 분산이 \(1/4\)이다. 평균에 2를 곱하면 분산이 4배가 되어 다시 1이 된다.

저자들은 평균을 0, 분산을 1로 강제 정규화했을 때 잡음 제거 과정이 발산했다고 보고한다. \(\mathcal L_{\mathrm{KL}}\)은 이 두 통계량을 목표값에 가깝게 유도하며, \(\lambda\)로 자기상관 규제와의 균형을 조절한다.

## 출발 문장과 목표 문장의 CLIP 평균 차이

`cat → dog`라는 편집을 지정하면 GPT-3 같은 문장 생성기나 미리 정의한 프롬프트로 양쪽 개념을 담은 문장 묶음을 만든다. 각 묶음의 CLIP 텍스트 임베딩을 평균하고 목표 평균에서 출발 평균을 빼면 편집 방향이 된다. 출발 문장 \(s_1,\ldots,s_{n_s}\), 목표 문장 \(u_1,\ldots,u_{n_u}\), 문장 \(v\)의 임베딩 \(e(v)\)로 이 계산을 풀어쓰면 다음과 같다.

$$
\Delta c_{\mathrm{edit}}
=
\frac{1}{n_u}\sum_{j=1}^{n_u} e(u_j)
-
\frac{1}{n_s}\sum_{i=1}^{n_s} e(s_i),
\qquad
c_{\mathrm{edit}}=c+\Delta c_{\mathrm{edit}}.
$$

입력 이미지마다 BLIP 설명에서 얻은 조건 \(c\)에 같은 방향을 더하므로, 도메인 쌍이 같으면 편집 방향을 재사용할 수 있다. 논문이 보고한 사전 계산 시간은 편집 방향당 약 5초다.

![출발·목표 도메인의 문장 묶음을 임베딩한 뒤 평균 차이를 계산하는 과정](/assets/img/posts/zero-shot-image-to-image-translation/figure2.png){: w="700" }
_그림 2. `cat`과 `dog`를 각각 여러 동작과 상황을 담은 문장으로 확장한다._

## 같은 역변환 코드에서 기준 지도와 편집 지도 계산

편집 조건 \(c_{\mathrm{edit}}\)만 사용해 샘플링하면 대상이 바뀌면서 자세나 배경도 달라질 수 있다. pix2pix-zero는 원본을 재구성하는 경로에서 시점별 어텐션 지도를 구하고, 편집 경로에서 같은 시점의 지도를 비교한다.

식 (4)에서 질의(query) \(Q=W_Q\varphi(x_t)\)는 U-Net의 중간 공간 특징 \(\varphi(x_t)\)에서 만든다. 키(key) \(K=W_Kc\)와 값(value) \(V=W_Vc\)는 텍스트 조건을 투영한 결과다. 공간 위치 \(N\)개와 텍스트 토큰 \(L\)개를 각각 행으로 배치하면, 질의와 키의 투영 차원 \(d\)를 기준으로 \(Q\)는 \(N\times d\), \(K\)는 \(L\times d\)다. 따라서 \(QK^\top\)의 크기는 \(N\times L\)이다.

$$
M=\operatorname{Softmax}\!\left(\frac{QK^\top}{\sqrt d}\right),
\qquad
\operatorname{Attention}(Q,K,V)=MV.
$$

\(QK^\top\)는 공간 위치와 텍스트 토큰 쌍의 점수다. \(\sqrt d\)로 스케일을 조절한 뒤 각 위치에서 토큰에 대한 가중치를 구한다. \(M_{i,j}\)는 \(i\)번째 공간 위치에서 \(j\)번째 토큰의 값 벡터에 부여하는 가중치이고, \(MV\)는 그 가중치로 섞은 텍스트 정보를 공간 위치별로 전달한다. 같은 텍스트를 써도 \(x_t\)가 바뀌면 질의가 달라지므로 기준 지도는 시점별로 보관한다.

![원본 재구성 경로의 어텐션 지도를 편집 경로의 손실에 사용하는 과정](/assets/img/posts/zero-shot-image-to-image-translation/figure3.jpg){: w="800" }
_그림 3. 위에서부터 원본 재구성, 교차 어텐션 가이던스를 적용한 편집, 편집 조건만 사용한 결과다._

식 (5)는 편집 지도 \(M_t^{\mathrm{edit}}\)와 재구성 지도 \(M_t^{\mathrm{ref}}\)의 차이에 대한 \(L_2\) 노름이다.

$$
\mathcal L_{\mathrm{xa}}
=
\left\lVert M_t^{\mathrm{edit}}-M_t^{\mathrm{ref}}\right\rVert_2.
$$

이 손실은 편집 경로의 잠재 코드 \(x_t\)로 미분한다. 원본 지도가 손실의 기준이 되고, 편집 텍스트 조건은 계속 U-Net에 들어간다. \(\lambda_{\mathrm{xa}}\)는 손실을 줄이는 방향으로 잠재 코드를 움직이는 크기를 조절한다. 편집 지도는 기준 지도에 가까워지도록 유도되면서 새 텍스트에 맞춰 달라질 여지를 유지한다.

Algorithm 1에서는 \(x_t-\lambda_{\mathrm{xa}}\nabla_{x_t}\mathcal L_{\mathrm{xa}}\)에서 노이즈를 다시 예측한다. `Update`에는 현재 상태 \(x_t\)와 이 새 노이즈 예측을 전달한다. 의사코드에서 `denoiser`는 노이즈 예측과 교차 어텐션 지도를 반환하고, `Update`는 받은 상태와 노이즈 예측으로 DDIM의 \(t-1\) 시점 상태를 계산한다.

```text
x = x_inv
for t = T, ..., 1:
    noise_ref, reference[t] = denoiser(x, t, c)
    x = Update(x, noise_ref, t)

x = x_inv
c_edit = c + edit_direction
for t = T, ..., 1:
    _, edit_map = denoiser(x, t, c_edit)
    loss = L2_norm(edit_map - reference[t])
    latent_gradient = gradient(loss, x)
    noise_edit, _ = denoiser(x - lambda_xa * latent_gradient, t, c_edit)
    x = Update(x, noise_edit, t)

return x
```

역변환 이후 Algorithm 1에 적힌 호출을 세면 시점마다 기준 경로에서 U-Net을 한 번, 편집 경로에서 두 번 평가한다. 편집 경로에는 잠재 코드에 대한 미분도 한 번 들어간다.

## 얼룩말 편집에서 갈린 적중률과 보존 지표

정량 실험은 LAION 5B에서 가져온 이미지로 고양이→개, 말→얼룩말, 고양이에 안경 추가, 스케치→오일 파스텔을 평가했다. 비교 방법에는 같은 Stable Diffusion v1.4, 같은 샘플링 단계 수, 같은 분류기 없는 가이던스(classifier-free guidance) 설정을 적용했다.

- **CLIP-Acc**는 편집 이미지가 출발 텍스트보다 목표 텍스트와 더 높은 CLIP 유사도를 얻은 사례의 비율이다.
- **Structure Dist**는 입력과 편집 이미지의 구조 차이를 측정한다. 낮을수록 구조 보존이 좋다.
- **BG LPIPS**는 Detic으로 식별한 배경 영역에서 입력과 편집 이미지의 LPIPS 거리를 측정한다. 낮을수록 배경 차이가 작다. 표에서는 전경 대상을 교체하는 두 과제에만 이 지표를 보고한다.

| 과제 | 지표 | SDEdit + 단어 교체 | DDIM + 단어 교체 | Prompt-to-Prompt | pix2pix-zero |
|---|---|---:|---:|---:|---:|
| 고양이→개 | CLIP-Acc ↑ | 71.2% | 72.0% | 66.0% | **92.4%** |
| 고양이→개 | BG LPIPS ↓ | 0.327 | 0.279 | 0.269 | **0.182** |
| 고양이→개 | Structure Dist ↓ | 0.081 | 0.087 | 0.080 | **0.044** |
| 말→얼룩말 | CLIP-Acc ↑ | 92.2% | **94.0%** | 18.4% | 75.2% |
| 말→얼룩말 | BG LPIPS ↓ | 0.314 | 0.283 | 0.261 | **0.194** |
| 말→얼룩말 | Structure Dist ↓ | 0.105 | 0.123 | 0.095 | **0.066** |
| 고양이에 안경 추가 | CLIP-Acc ↑ | 34.0% | 37.6% | 69.6% | **71.2%** |
| 고양이에 안경 추가 | Structure Dist ↓ | 0.082 | 0.085 | 0.081 | **0.028** |
| 스케치→오일 파스텔 | CLIP-Acc ↑ | 21.2% | 32.4% | 10.8% | **75.2%** |
| 스케치→오일 파스텔 | Structure Dist ↓ | 0.085 | 0.082 | 0.079 | **0.052** |

_표 1. Stable Diffusion v1.4에서 네 편집 과제의 성능을 비교한 결과._

pix2pix-zero는 네 과제 모두에서 Structure Dist가 가장 낮고, 배경을 따로 측정한 두 과제에서도 BG LPIPS가 가장 낮다. 말→얼룩말의 CLIP-Acc는 DDIM과 SDEdit의 단어 교체가 pix2pix-zero보다 높다. 이 비교에서 원본 교차 어텐션 지도를 고정한 Prompt-to-Prompt는 말→얼룩말에서 두 단어 교체 기준선보다 구조와 배경 거리가 작았고, CLIP-Acc는 18.4%였다.

정성 결과에서는 실제 이미지와 합성 이미지에 객체 교체, 속성 변경, 전역 스타일 변환을 적용했다. 말→염소처럼 대상을 바꾸는 편집 외에도 고양이를 하품하게 하거나 사진을 그림으로 바꾸는 사례가 포함된다.

## 안경 추가에서 갈린 문장 방향과 교차 어텐션 가이던스의 효과

구성 요소 비교는 설정을 하나씩 바꾼다. A는 확률적 DDPM 노이징과 단어 교체를 사용한다. B는 역변환을 결정적 DDIM으로 바꾸고, C는 DDIM에 노이즈 규제를 추가한다. D는 단어 교체를 문장 기반 방향으로 바꾸며, E는 여기에 교차 어텐션 가이던스를 더한 최종 방법이다.

| 과제 | 지표 | A. DDPM·단어 교체 | C. 규제 DDIM·단어 교체 | D. 규제 DDIM·문장 방향 |
|---|---|---:|---:|---:|
| 고양이→개 | CLIP-Acc ↑ | 71.6% | 72.4% | 100.0% |
| 고양이→개 | BG LPIPS ↓ | 0.392 | 0.283 | 0.274 |
| 고양이→개 | Structure Dist ↓ | 0.126 | 0.089 | 0.095 |
| 말→얼룩말 | CLIP-Acc ↑ | 93.2% | 94.0% | 97.6% |
| 말→얼룩말 | BG LPIPS ↓ | 0.389 | 0.281 | 0.290 |
| 말→얼룩말 | Structure Dist ↓ | 0.167 | 0.122 | 0.130 |
| 고양이에 안경 추가 | CLIP-Acc ↑ | 35.2% | 38.0% | 20.8% |
| 고양이에 안경 추가 | Structure Dist ↓ | 0.122 | 0.087 | 0.103 |
| 스케치→오일 파스텔 | CLIP-Acc ↑ | 55.2% | 35.2% | 88.4% |
| 스케치→오일 파스텔 | Structure Dist ↓ | 0.114 | 0.082 | 0.087 |

_표 2. 구성 요소 비교의 A·C·D 설정. B와 E의 수치는 표 1의 `DDIM + 단어 교체`와 `pix2pix-zero` 열에 각각 있다._

A에서 B로 바꾸면 네 과제의 Structure Dist와 두 전경 교체 과제의 BG LPIPS가 모두 낮아진다. 스케치→오일 파스텔의 CLIP-Acc는 55.2%에서 32.4%로 떨어진다. B에서 C로 노이즈 규제를 추가하면 CLIP-Acc는 세 과제에서 소폭 오르고 말→얼룩말에서는 유지된다. 구조와 배경 지표의 변화 방향은 과제마다 다르다.

C에서 D로 단어 교체를 문장 방향으로 바꾸면 객체 교체 두 과제와 스케치 변환의 CLIP-Acc가 오른다. 고양이에 안경을 추가하는 과제에서는 38.0%에서 20.8%로 떨어진다. 같은 규제 DDIM과 문장 방향을 유지한 채 D에서 E로 가이던스만 추가하면 네 과제의 Structure Dist와 두 과제의 BG LPIPS가 모두 낮아진다. 안경 추가의 CLIP-Acc는 71.2%로 오르고, 나머지 세 과제의 CLIP-Acc는 D보다 낮아진다. 그림 4 오른쪽 위에서 가이던스를 끄면 단일 고양이 조각상이 풀밭의 개 조각상 두 개로 바뀐다.

![실제 이미지와 합성 이미지에서 교차 어텐션 가이던스를 켠 편집과 끈 편집의 비교](/assets/img/posts/zero-shot-image-to-image-translation/figure4.jpg){: w="800" }
_그림 4. 왼쪽은 실제 이미지, 오른쪽은 합성 이미지에서 가이던스 적용 여부를 비교한다._

## 반복 샘플링을 조건부 GAN으로 옮긴 두 나무 편집

확산 기반 편집은 역변환과 샘플링에 여러 단계가 필요하다. 빠른 실행을 위해 논문은 pix2pix-zero로 만든 입력·편집 이미지 쌍으로 이미지 조건부 GAN을 학습해 편집을 증류(distillation)한다. 이 경로에는 Co-Mod-GAN의 별도 학습이 들어간다.

NVIDIA A100에서 PyTorch로 측정한 증류 모델의 추론 시간은 이미지당 0.018초였고, 저자들은 확산 방식 대비 약 3,800배의 속도 향상을 보고했다. 이 수치는 학습용 이미지 쌍을 생성하고 GAN을 학습한 뒤의 추론 시간에 해당한다. 결과의 유사성은 나무를 가을과 겨울 모습으로 바꾸는 두 편집에서 정성적으로 비교했다.

![나무의 계절을 바꾸는 두 과제에서 조건부 GAN과 확산 편집의 결과 비교](/assets/img/posts/zero-shot-image-to-image-translation/figure5.jpg){: w="700" }
_그림 5. 각 계절 편집에서 확산 모델의 출력과 증류한 조건부 GAN의 출력을 나란히 비교한다._

## 얼룩말의 다리와 꼬리에서 드러난 공간 해상도 한계

논문은 Stable Diffusion의 \(64\times64\) 교차 어텐션 공간 해상도를 세밀한 구조 보존의 제약으로 지목한다. 말→얼룩말 실패 사례에서 출력은 다리와 꼬리의 위치를 세밀하게 따라가지 못했다. 저자들은 더 높은 해상도의 기반 모델이 더 정밀한 구조 제어에 도움이 될 가능성을 제시한다.

비전형적인 자세의 고양이도 실패 사례에 포함된다. 목표가 자세를 정확한 각도만큼 바꾸는 것이라면 문장 기반 편집 방향에도 제약이 있다. 저자들은 이런 정밀한 자세 변화가 텍스트 임베딩에 충분히 표현되기 어려울 수 있다고 설명한다.

![비전형적인 고양이 자세와 얼룩말의 다리·꼬리 위치에서 나타난 실패 사례](/assets/img/posts/zero-shot-image-to-image-translation/figure6.png){: w="700" }
_그림 6. 비전형적인 자세에서의 편집 실패와 원본의 세부 위치가 어긋난 사례._
