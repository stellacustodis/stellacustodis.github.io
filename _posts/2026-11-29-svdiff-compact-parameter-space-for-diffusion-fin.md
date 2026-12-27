---
title: "SVDiff: Compact Parameter Space for Diffusion Fine-Tuning"
seo_title: "SVDiff 논문 리뷰: 특잇값만 학습하는 확산 모델 미세조정"
date: 2026-11-29 21:24:54 +0900
permalink: /posts/svdiff-compact-parameter-space-for-diffusion-fin/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-models, parameter-efficient-fine-tuning, personalization, singular-value-decomposition]
description: "SVDiff는 사전학습 가중치의 특이벡터를 고정하고 특잇값 이동량을 학습해 확산 모델 개인화에 필요한 저장량을 줄인다. 논문은 다중 대상 생성에 Cut-Mix-Unmix를, 단일 이미지 편집에 프롬프트 변경과 선택적 DDIM 역변환을 적용한다."
related: [dreambooth, ddim]
paper:
  authors: "Ligong Han, Yinxiao Li, Han Zhang, Peyman Milanfar, Dimitris Metaxas, Feng Yang"
  venue: "ICCV 2023"
  presentation: "Poster"
  institutions: ["Rutgers University", "Google Research"]
  notable_authors: ["Dimitris N. Metaxas"]
---

## 특잇값 이동으로 제한하는 가중치 업데이트

사전학습된 텍스트-이미지 확산 모델을 몇 장의 사진으로 미세조정하면 특정 대상을 새 장면에 넣을 수 있다. 전체 가중치를 조정하면 학습 이미지에 과적합해 새 프롬프트에 반응하는 능력이 떨어질 수 있다. 여러 대상을 한 모델에서 번갈아 학습시키면 비슷한 대상을 함께 생성할 때 외형이 섞일 수 있다. 대상별로 따로 학습한 이동량을 합친 모델에서도 한 장면에 요청한 유사 대상의 외형이 섞인 사례가 있었다. SVDiff는 특잇값에 더하는 이동량을 학습해 가중치 업데이트의 자유도를 줄이고, Cut-Mix-Unmix는 두 대상을 함께 배치한 합성 이미지와 프롬프트로 각 대상의 외형을 구분하도록 학습시킨다.

Textual Inversion은 텍스트 임베딩을, [DreamBooth](/posts/dreambooth/)는 모델 전체 가중치를, Custom Diffusion은 교차 어텐션(cross-attention) 층을 조정한다. SVDiff의 출발점은 생성적 적대 신경망(GAN)을 소수 예제로 적응시키는 데 특잇값 분해(singular value decomposition, SVD)를 사용한 FSGAN이다. SVDiff는 이 아이디어를 Stable Diffusion에 적용해 학습 대상 행렬마다 사전학습 가중치의 특이벡터를 고정하고 각 방향의 크기를 조정한다.

합성곱 커널 $W_{\mathrm{tensor}}$의 형태가 $c_{\mathrm{out}}\times c_{\mathrm{in}}\times h\times w$라면, 입력 채널과 두 공간 축을 펼쳐 $W\in\mathbb{R}^{c_{\mathrm{out}}\times(c_{\mathrm{in}}hw)}$를 만든다. 같은 순서로 입력 패치 $\mathbf f_{\mathrm{in}}$을 길이 $c_{\mathrm{in}}hw$인 열벡터로 펼치면 활성화 전 출력은 $\mathbf f_{\mathrm{out}}=W\mathbf f_{\mathrm{in}}$이다. 출력의 각 성분은 하나의 출력 채널에 대응한다.

![합성곱 커널을 행렬로 펼쳐 특잇값 분해하는 과정](/assets/img/posts/svdiff-compact-parameter-space-for-diffusion-fin/figure2.png){: w="700" }
_그림 2. 합성곱 커널의 재배열, 패치 단위 행렬곱, 가중치 행렬의 특잇값 분해._

$M\times N$ 행렬 $W$에서 $r=\min(M,N)$으로 두면 $W=U\operatorname{diag}(\boldsymbol{\sigma})V^\top$로 쓸 수 있다. $U$와 $V$는 각각 $M$차원과 $N$차원의 직교정규 특이벡터를 $r$개씩 열로 갖는다. $\boldsymbol{\sigma}\in\mathbb{R}^r$는 내림차순으로 정렬된 원래 특잇값이다. SVDiff가 학습하는 스펙트럼 이동량(spectral shift) $\boldsymbol{\delta}\in\mathbb{R}^r$는 각 특잇값에 더하는 값이다. 식 (2)는 합에 원소별 ReLU를 적용해 재조립에 쓰는 계수를 음이 아닌 값으로 만든다.

$$
W_{\boldsymbol{\delta}}=U\Sigma_{\boldsymbol{\delta}}V^\top,
\qquad
\Sigma_{\boldsymbol{\delta}}
=\operatorname{diag}\!\left(
\operatorname{ReLU}(\boldsymbol{\sigma}+\boldsymbol{\delta})
\right).
\tag{2}
$$

식 (2)를 전개하면 $u_i,v_i$를 대응하는 특이벡터, $s_i=\max(\sigma_i+\delta_i,0)$를 재조립 계수로 두었을 때 가중치 변화량은 다음과 같다.

$$
W_{\boldsymbol{\delta}}-W
=\sum_{i=1}^{r}(s_i-\sigma_i)u_iv_i^\top.
$$

각 항은 입력 방향 $v_i$에서 출력 방향 $u_i$로 전달되는 성분의 크기를 조절한다. 행렬당 학습하는 이동량은 $r$개다. $U$와 $V$의 열이 직교정규이므로 재조립 행렬의 랭크는 양수인 $s_i$의 개수이며, 모든 $s_i>0$이면 랭크는 $r$이다. 구현에서는 이동량의 인덱스를 최초 분해의 특이벡터 쌍에 맞춰야 한다. 갱신된 계수만 재정렬하면 계수와 특이벡터 쌍의 대응이 바뀔 수 있다. $\sigma_i+\delta_i<0$인 구간에서는 재조립 가중치를 거쳐 해당 이동량으로 전달되는 기울기가 0이다.

Stable Diffusion에 적용한 예에서 저자들이 보고한 SVDiff 이동량 체크포인트는 1.7 MB이고, 전체 가중치 체크포인트는 3.66 GB다. 학습 파라미터 수는 바닐라 DreamBooth의 약 $1/2{,}200$이다. 저장한 이동량을 적용하려면 학습에 사용한 사전학습 가중치의 분해가 필요하다.

이 절에 쓰인 식의 유도는 [특잇값 분해와 저랭크 근사](/posts/math-svd-low-rank/)에서 다룬다.

## 잠재 잡음 예측 손실과 사전 보존

Stable Diffusion은 인코더 $\mathcal E$로 이미지 $\mathbf x$를 잠재 표현(latent representation) $\mathbf z=\mathcal E(\mathbf x)$로 변환한다. $\mathbf c$는 텍스트 임베딩, $t$는 $1$부터 $T$까지 균등하게 뽑는 확산 시점, $\boldsymbol{\epsilon}\sim\mathcal N(\mathbf 0,\mathbf I)$는 잡음이다. 식 (1)의 모델은 잡음이 더해진 잠재 표현 $\mathbf z_t$와 조건 $\mathbf c$, 시점 $t$를 받아 주입한 잡음을 예측한다.

$$
\mathbb E_{\mathbf z,\mathbf c,\boldsymbol{\epsilon},t}
\left[
\left\|
\hat{\boldsymbol{\epsilon}}_{\theta}(\mathbf z_t\mid\mathbf c,t)
-\boldsymbol{\epsilon}
\right\|_2^2
\right].
\tag{1}
$$

식 (3)은 같은 잡음 예측 오차를 두 데이터에 적용한다. 첫 항은 개인화할 대상의 잠재 표현과 텍스트 조건 쌍 $(\mathbf z^*,\mathbf c^*)$를 사용한다. 사전 보존(prior preservation) 항 $\mathcal L_{pr}$은 사전학습 모델이 생성한 쌍 $(\mathbf z^{pr},\mathbf c^{pr})$을 사용한다. $\theta_{\boldsymbol{\delta}}$는 이동량을 반영한 모델 파라미터다. 식의 표기에서는 예측기의 인자에서 $t$를 생략하고 두 기댓값에는 $t$를 포함한다.

$$
\begin{aligned}
\mathcal L(\boldsymbol{\delta})
&=
\mathbb E_{\mathbf z^*,\mathbf c^*,\boldsymbol{\epsilon},t}
\left[
\left\|
\hat{\boldsymbol{\epsilon}}_{\theta_{\boldsymbol{\delta}}}
(\mathbf z_t^*\mid\mathbf c^*)
-\boldsymbol{\epsilon}
\right\|_2^2
\right]
+\lambda\mathcal L_{pr}(\boldsymbol{\delta}),\\
\mathcal L_{pr}(\boldsymbol{\delta})
&=
\mathbb E_{\mathbf z^{pr},\mathbf c^{pr},\boldsymbol{\epsilon},t}
\left[
\left\|
\hat{\boldsymbol{\epsilon}}_{\theta_{\boldsymbol{\delta}}}
(\mathbf z_t^{pr}\mid\mathbf c^{pr})
-\boldsymbol{\epsilon}
\right\|_2^2
\right].
\end{aligned}
\tag{3}
$$

$\lambda$가 사전 보존 항의 비중을 결정하며, 단일 이미지 편집에서는 $\lambda=0$으로 설정한다. 합성곱 커널에 식 (2)와 (3)을 적용할 때는 최초 분해를 캐시해 각 학습 스텝에서 재사용할 수 있다.

```text
준비 단계
    학습 대상 커널을 [c_out, c_in * h * w]로 펼친다.
    커널별 SVD를 한 번 수행해 U, sigma, V의 전치를 캐시한다.

학습 스텝
    각 커널에서 sigma + delta에 원소별 ReLU를 적용한다.
    그 결과로 대각행렬을 만들고 왼쪽에 U, 오른쪽에 V의 전치를 곱한다.
    재조립한 행렬을 [c_out, c_in, h, w]로 되돌려 모델에 사용한다.
    식 (3)의 손실로 delta를 갱신한다.
```

## 단일 대상 생성과 UNet 가중치 범위별 정체성 보존

단일 대상 생성 실험에서는 대상당 이미지 3–5장으로 Stable Diffusion을 미세조정하고, 학습 때와 다른 프롬프트에서 대상의 외형이 유지되는지 확인했다. 비교 기준 모델은 500 또는 1,000스텝을 학습한 뒤 가장 좋은 모델을 선택했다. 배치 크기는 기본 1이며 Custom Diffusion은 기본값인 2를 썼다. 생성에는 별도 표기가 없는 한 $\eta=0$인 [DDIM](/posts/ddim/) 샘플러를 사용했다.

저자들은 그림 5의 다섯 사례와 그림 9(b)의 정렬도 비교에서 SVDiff가 전체 가중치를 조정한 DreamBooth와 비슷한 결과를 보였다고 보고했다. 그림 9(b)의 가로축은 생성 이미지와 대상 이미지 사이의 LPIPS를 $1$에서 뺀 이미지 정렬도이고, 세로축은 생성 이미지와 프롬프트 사이의 CLIP 코사인 점수로 측정한 텍스트 정렬도다. Custom Diffusion은 그림 5의 2, 3, 5행에서 대상의 외형을 상대적으로 덜 보존했고, 그림 9(b)에서도 이미지 정렬도가 낮은 쪽에 놓였다.

![대상별 스펙트럼 이동량의 유사도와 단일 대상 생성의 텍스트·이미지 정렬도](/assets/img/posts/svdiff-compact-parameter-space-for-diffusion-fin/figure9.png){: w="700" }
_그림 9. (a)의 각 칸은 두 대상의 이동량을 비교한 층별 코사인 유사도의 평균이다. 대각선은 같은 대상에 서로 다른 학습률을 사용한 두 실행의 비교다. (b)의 두 정렬도는 값이 높을수록 생성 이미지가 각각의 기준에 더 가깝다._

UNet 안에서도 어떤 가중치를 조정하느냐에 따라 저장량과 대상 보존이 달라졌다. 저자들은 다섯 대상에서 12개 부분집합을 비교했다.

| 부분집합 | 조정 범위 | 이동량 저장량 |
|---|---|---:|
| UNet | UNet 전체 층 | 1404 KB |
| **UNet-CA** | 모든 교차 어텐션 층 | 194 KB |
| UNet-CA-KV | 교차 어텐션의 키·값 투영 $W^K,W^V$ | 84.8 KB |
| UNet-1D | 모든 1차원 가중치 | 430 KB |
| **UNet-2D** | 모든 2차원 가중치 | 617 KB |
| UNet-4D | 모든 4차원 가중치 | 355 KB |
| Up-Blocks | 업 블록 | 789 KB |
| Down-Blocks | 다운 블록 | 469 KB |
| Mid-Block | 중간 블록 | 135 KB |
| Up-CA | 업 블록의 교차 어텐션 | 106 KB |
| Down-CA | 다운 블록의 교차 어텐션 | 70.4 KB |
| Mid-CA | 중간 블록의 교차 어텐션 | 17.7 KB |

_표 1. UNet에서 미세조정하는 부분집합별 SVDiff 저장량._

교차 어텐션 전체를 조정했을 때 키·값 투영만 조정했을 때보다 대상 정체성이 대체로 잘 유지됐다. UNet-2D는 UNet-CA보다 대상 정체성을 잘 유지했고 저장량은 더 컸다. 업·다운·중간 블록을 각각 단독으로 조정한 설정은 모두 정체성 보존이 충분하지 않았고, 그중 업 블록이 가장 잘 보존하는 경향을 보였다.

## 두 대상을 한 이미지에서 구분해 학습하는 Cut-Mix-Unmix

한 모델에 여러 대상을 학습시키면서 데이터를 뽑을 때마다 대상 하나를 무작위로 고르면, 비슷한 범주의 두 대상을 함께 생성할 때 외형이 섞일 수 있다. Cut-Mix-Unmix는 두 대상의 이미지를 잘라 붙이고 각 대상을 해당 특수 토큰으로 지칭하는 프롬프트를 짝짓는다. 예를 들어 `[V1]` 개와 `[V2]` 조각상을 `and`로 연결하거나 두 대상의 좌우 위치까지 명시할 수 있다. 사전 보존용 이미지와 프롬프트도 같은 방식으로 구성한다.

![두 대상의 이미지를 합성하고 각각의 토큰을 프롬프트에 붙이는 학습 절차](/assets/img/posts/svdiff-compact-parameter-space-for-diffusion-fin/figure3.jpg){: w="700" }
_그림 3. 추론 프롬프트에서는 개가 조각상 옆에 앉아 있는 장면처럼 두 대상 사이의 새로운 관계를 요청한다._

실험에서는 데이터를 뽑을 때마다 확률 0.6으로 증강을 적용하고, 합성에 쓸 두 대상을 중복 없이 무작위로 선택했다. 나머지 샘플링에서는 개별 대상을 학습한다. 저자들은 합성 샘플만 쓰면 대상을 구별하기 어려워질 수 있다고 설명한다. 세 대상을 동시에 학습할 때도 한 합성 샘플에는 두 대상만 뽑았다.

그림 6은 같은 프롬프트에서 증강 확률 0.6과 0을 비교한다. 전체 가중치를 미세조정한 경우와 SVDiff 모두 증강의 이점을 보였다. 세 대상을 학습한 실험에서 개와 건물처럼 의미상 구분이 뚜렷한 조합은 증강 없이도 원하는 결과를 낸 경우가 있었다. 그림 6(g)는 개(`[V1]`), 판다 조각상(`[V2]`), 건물(`[V3]`)을 한 장면에 요청한 사례다. 증강을 끈 SVDiff와 전체 가중치 모델 모두 개와 판다 조각상의 외형이 섞인 결과를 보였다. 저자들은 함께 학습할 대상이 더 늘어나면 증강 효과가 떨어진다고 밝혔다.

![두 대상 및 세 대상 학습에서 Cut-Mix-Unmix 적용 유무에 따른 생성 비교](/assets/img/posts/svdiff-compact-parameter-space-for-diffusion-fin/figure6.jpg){: w="700" }
_그림 6. (a)–(d)는 두 대상, (e)–(g)는 세 대상을 학습한 결과다. 같은 행에서 증강 유무와 업데이트 범위를 비교할 수 있다._

Amazon Mechanical Turk 평가에서는 증강을 적용한 SVDiff와 전체 가중치 모델을 비교했다. 두 모델이 같은 시드로 생성한 이미지 400쌍을 제시하고, 각 쌍을 서로 다른 평가자 10명이 판단했다. 평가 기준은 입력의 두 물체가 일관된 배경 안에 함께 나타나는지였다. 이 기준에서 SVDiff가 선호된 비율은 60.9%였으며, 논문이 보고한 표준편차는 6.9%였다.

합성 이미지에 과적합하면 추론 프롬프트를 바꿔도 잘라 붙인 경계가 남을 수 있다. 네거티브 프롬프트(negative prompt)는 일부 사례에서 이 흔적을 줄였다. 저자들은 개의 특수 토큰이 판다 영역에도 강하게 반응하는 것을 관찰하고, 각 토큰에 대응하지 않는 영역의 교차 어텐션 맵에 평균제곱오차(MSE)를 적용하는 정규화를 제안했다. 이 확장을 적용한 결과에서도 접합 흔적이 줄었다고 보고했다.

## 한 장으로 학습한 모델의 프롬프트 편집과 DDIM 역변환

단일 이미지 편집에서는 입력 이미지 한 장과 그 이미지를 묘사하는 프롬프트로 이동량을 학습한다. 학습 프롬프트에는 개인화용 특수 토큰을 넣지 않는다. 한 장에 과적합하면 새 프롬프트에 반응하는 능력이 떨어지는 언어 드리프트(language drift)가 나타날 수 있다. 저자들은 원본 재구성의 충실도와 편집 가능성 사이의 절충에서 편집 가능성에 무게를 두고, 미세조정 범위를 스펙트럼 이동량으로 제한했다. 예를 들어 파란 다이아몬드와 황금 독수리가 달린 왕관을 묘사해 학습한 뒤, 추론에서는 파란 다이아몬드만 달린 왕관을 요청한다.

![입력 이미지 한 장을 학습하고 프롬프트를 바꿔 편집하는 과정과 선택적 DDIM 역변환](/assets/img/posts/svdiff-compact-parameter-space-for-diffusion-fin/figure4.jpg){: w="700" }
_그림 4. 단일 이미지 편집의 학습 단계와 추론 경로. DDIM 역변환은 추론 단계에서 선택적으로 적용한다._

구조를 크게 바꾸지 않는 편집에서는 DDIM 역변환(DDIM inversion)을 적용할 수 있다. 식 (6)의 $\mathbf z^*$는 입력 이미지의 잠재 표현, $\mathbf c$는 편집 후의 목표 프롬프트 조건, $\theta'$는 미세조정된 모델 파라미터다. 분류기 없는 가이던스(classifier-free guidance) 스케일 1로 역변환해 얻은 $\mathbf z_T$를 생성의 시작점으로 사용한다.

$$
\mathbf z_T
=\operatorname{DDIMInvert}(\mathbf z^*,\mathbf c;\theta').
\tag{6}
$$

구조를 더 크게 바꿔야 할 때 저자들은 DDIM의 $\eta$를 양수로 설정하거나 초기 잠재 표현 $\mathbf z_T$를 교란하는 두 방법을 제시한다. 두 번째 방법은 $\boldsymbol{\epsilon}\sim\mathcal N(\mathbf 0,\mathbf I)$를 뽑아 $\mathbf z_T$와 구면 선형 보간(spherical linear interpolation)을 적용한다. 식 (7)의 $\phi=\arccos\!\big(\cos(\mathbf z_T,\boldsymbol{\epsilon})\big)$에서 $\cos(\mathbf z_T,\boldsymbol{\epsilon})$는 두 벡터의 코사인 유사도다.

$$
\tilde{\mathbf z}_T
=\operatorname{slerp}(\alpha,\mathbf z_T,\boldsymbol{\epsilon})
=
\frac{\sin((1-\alpha)\phi)}{\sin\phi}\mathbf z_T
+
\frac{\sin(\alpha\phi)}{\sin\phi}\boldsymbol{\epsilon}.
\tag{7}
$$

코사인 유사도가 정의되고 $\sin\phi\ne 0$일 때, 보간 계수에 $\alpha=0$과 $\alpha=1$을 대입하면 각각 역변환한 잠재 표현과 새로 뽑은 잡음을 얻는다.

그림 7에서는 SVDiff가 벽의 액자 제거, 개의 자세 변경, 자유의 여신상 확대 요청을 반영한 사례에서 전체 가중치 모델은 요청을 충족하지 못했다. SVDiff도 역변환을 생략하면 원본에서 변경되는 부분이 커지는 사례가 있었다. 구조 변화가 작은 편집에서는 역변환이 SVDiff 결과와 입력 이미지의 정렬을 개선했고, 전체 가중치를 조정한 모델에서는 결과가 악화될 수 있었다. 입력의 배경이 달라질 수 있다는 점은 저자들이 밝힌 한계다.

![스펙트럼 이동량과 전체 가중치 미세조정을 비교한 단일 이미지 편집 결과](/assets/img/posts/svdiff-compact-parameter-space-for-diffusion-fin/figure7.jpg){: w="800" }
_그림 7. SVDiff의 (a), (c), (e) 전체와 (d)의 첫 번째 편집은 DDIM 역변환을 사용했다._

단일 이미지 편집에서 저랭크 적응(low-rank adaptation, LoRA)은 과소적합하는 경향을 보였고, 저자들은 SVDiff가 편집 결과의 충실도와 사실감 사이에서 균형을 보였다고 평가했다. 이 비교에서 SVDiff의 변화량 체크포인트는 LoRA의 약 3분의 1에서 2분의 1 크기였다. $M\times N$ 행렬 하나를 기준으로 랭크 1 LoRA는 길이 $M$과 $N$인 두 인자에 $M+N$개의 실수를 저장하고, SVDiff는 $\min(M,N)$개의 이동량을 저장한다. 식 (2)의 보충 전개에서 $s_i-\sigma_i$가 0이 아닌 좌표가 여러 개면 SVDiff의 가중치 변화 행렬은 랭크 1을 넘을 수 있다. 저자들은 더 큰 폭의 가중치 적응이나 새 개념 학습이 필요한 경우 LoRA가 랭크를 조절할 수 있다는 점이 유리할 수 있다고 설명한다.

## 독립적으로 학습한 이동량의 합산과 보간

층마다 동일한 사전학습 가중치의 분해 $U,\boldsymbol{\sigma},V$를 공유하면, 두 대상을 따로 학습한 이동량 $\boldsymbol{\delta}_1,\boldsymbol{\delta}_2$가 같은 특이벡터 좌표에 놓인다. 식 (4)는 두 이동량을 더한 뒤 원래 특잇값과의 합에 ReLU를 한 번 적용한다.

$$
\Sigma_{\boldsymbol{\delta}'}
=\operatorname{diag}\!\left(
\operatorname{ReLU}(\boldsymbol{\sigma}
+\boldsymbol{\delta}_1+\boldsymbol{\delta}_2)
\right).
\tag{4}
$$

그림 8에서는 이 결합을 전체 가중치 변화량의 합 $W'=W+\Delta W_1+\Delta W_2$와 비교했다. 두 방식 모두 개별 대상의 특징을 남길 수 있었고, 비슷한 개념을 함께 요청한 (e)에서는 외형이 섞였다. 조각상과 건물을 함께 생성한 (j)에서는 전체 가중치 변화량을 합친 결과가 건물의 특징을 더 뚜렷하게 보존했다. 저자들은 대상마다 동일한 특이벡터 방향을 쓰는 제약이 합산 시 간섭을 키울 수 있다고 해석했다.

스타일 혼합(style mixing) 실험에서는 확장 텍스트 역전(Extended Textual Inversion, XTI)의 층 구분을 사용했다. 저자들은 UNet-2D에서 대상별 이동량을 학습했다. 형태에는 그림 10에서 `(16, down’, 1) - (8, down’, 0)`으로 표시된 층의 이동량을 한 대상에서 가져오고, 외형에는 나머지 층의 이동량을 다른 대상에서 가져왔다.

![UNet 층별 스펙트럼 이동량을 두 대상에서 가져와 형태와 외형을 조합한 결과](/assets/img/posts/svdiff-compact-parameter-space-for-diffusion-fin/figure10.jpg){: w="700" }
_그림 10. 왼쪽 열은 형태를 가져온 대상이고 위쪽 행은 외형을 가져온 대상이다._

식 (5)에서는 $0\le\alpha\le1$로 두 이동량의 비중을 정한다.

$$
\Sigma_{\boldsymbol{\delta}'}
=\operatorname{diag}\!\left(
\operatorname{ReLU}(\boldsymbol{\sigma}
+\alpha\boldsymbol{\delta}_1+(1-\alpha)\boldsymbol{\delta}_2)
\right).
\tag{5}
$$

$\sigma_i+\delta_{1,i}$와 $\sigma_i+\delta_{2,i}$가 모두 음이 아닌 좌표에서는 식 (5)의 결과가 재조립한 두 모델의 해당 계수를 가중평균한 값과 같다. 한쪽이 0 아래로 내려가는 좌표에서는 ReLU를 적용하는 순서에 따라 결과가 달라질 수 있다. 그림 11의 전체 가중치 비교에서는 $\alpha W_1+(1-\alpha)W_2$로 직접 보간했다. 첫 두 행에서는 개와 조각상을 같은 범주 단어 `thing`으로 따로 학습하고 보간했으며, 각 행 안에서 시드와 DDIM의 $\eta=0$ 설정을 고정했다. 두 보간 방식 모두 원래 두 범주 사이의 중간 형태를 생성했다.
