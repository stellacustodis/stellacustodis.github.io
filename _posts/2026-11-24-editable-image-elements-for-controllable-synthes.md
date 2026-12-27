---
title: "Editable Image Elements for Controllable Synthesis"
seo_title: "Editable Image Elements 논문 리뷰: 이미지 조각을 옮기고 지우는 편집"
date: 2026-11-24 00:15:33 +0900
permalink: /posts/editable-image-elements-for-controllable-synthes/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-editing, representation-learning, stable-diffusion]
description: "이미지 패치의 외형과 공간 속성을 분리해 이동·크기 변경·삭제를 제어하는 방법을 살펴본다. 확산 디코더의 복원 성능과 공간 편집 선호도를 비교한다."
related: [ldm, ddim, instructpix2pix]
paper:
  authors: "Jiteng Mu, Michaël Gharbi, Richard Zhang, Eli Shechtman, Nuno Vasconcelos, Xiaolong Wang, Taesung Park"
  venue: "ECCV 2024"
  presentation: "Poster"
  institutions: ["UC San Diego", "Adobe Research"]
  notable_authors: ["Eli Shechtman"]
  url: "https://jitengmu.github.io/Editable_Image_Elements/"
---

## 외형 벡터와 연속 좌표로 표현하는 이미지 요소

사진 속 물체를 옮기려면 물체의 외형을 유지하면서 원래 자리에 생긴 빈 영역도 채워야 한다. 이 논문은 이미지를 물체나 배경의 일부에 해당하는 요소(image element)로 나누고, 각 요소의 외형 벡터에 중심 좌표와 크기를 붙인다. 사용자가 배치를 바꾸면 확산 디코더(diffusion decoder)가 편집된 요소와 장면 설명을 바탕으로 이미지를 합성한다.

확산 모델에서 실제 사진을 편집하는 한 가지 방법은 사진을 노이즈 공간으로 역변환(inversion)하는 것이다. 원본을 충실히 복원하는 노이즈를 얻는 일과 편집 후에도 모델이 학습한 분포에 맞는 노이즈를 유지하는 일은 충돌할 수 있다. 에지맵을 조건으로 쓰는 ControlNet은 경계를 따를 수 있지만, 에지맵에 담기지 않은 외형까지 보존하기는 어렵다. BlobGAN처럼 위치와 크기를 직접 조절하는 레이아웃 표현으로 실제 사진을 복원하려면 배경을 포함한 입력의 세부 내용도 담을 수 있어야 한다.

제안 방식은 VQGAN이나 [잠재 확산 모델](/posts/ldm/)의 오토인코더처럼 원본 복원을 학습 목표로 삼는다. 위치가 고정된 잠재 격자에서 코드를 다른 칸으로 옮기면 원래 칸에 어떤 코드를 넣을지 정해야 한다. 각 패치에 연속 좌표를 부여한 요소 집합에서는 좌표를 수정하거나 요소를 조건에서 제거할 수 있다.

## SAM 친화도와 거리 벌점으로 만드는 슈퍼픽셀

Segment Anything Model(SAM)의 최종 마스크는 질의점에 따라 크기와 모양이 크게 달라진다. 저자들은 비슷한 크기의 편집 단위를 얻기 위해 슈퍼픽셀(superpixel) 알고리즘인 SLIC의 거리 벌점을 SAM 친화도에 적용한다. $512\times512$ 이미지에 $16\times16$ 격자로 질의점 $N=256$개를 둔다. 픽셀 $m$과 질의점 $n$ 사이의 SAM 친화도를 $s(m,n)\in[0,1]$, 두 위치의 유클리드 거리를 $d(m,n)$으로 두면, 식 (1)은 픽셀마다 하나의 요소 번호 $g(m)$을 고른다.

$$
g(m)=\arg\max_{n\in\{1,\ldots,N\}}
\bigl[s(m,n)-\beta\,d(m,n)\bigr].
\tag{1}
$$

친화도 항은 의미상 가까운 영역으로 픽셀을 모으고, 거리 항은 친화도가 높은 질의점에 멀리 있는 픽셀까지 배정되는 것을 억제한다. 부록에서는 $\beta$ 값으로 4, 16, 64, 256을 비교했다. 값이 작을수록 더 많은 픽셀이 탈락하는 경향이 있었고, 값이 크면 슈퍼픽셀이 물체 경계를 덜 정확하게 따랐다. 저자들은 복원과 편집 사이의 균형을 기준으로 $\beta=64$를 선택했다. 좌표의 단위를 바꾸면 같은 $\beta$에서도 친화도 대비 거리 벌점의 비중이 달라진다.

부록 알고리즘 2는 SAM의 초기 할당으로 구한 중심 $C_i$가 의미상 비슷한 영역에 몰리는 현상을 줄이기 위해 원래 질의 격자 $Q$ 쪽으로 중심을 당긴다. 보정식은 $\tilde C_i=\beta_c C_i+(1-\beta_c)Q$이고, 실험에서는 $\beta_c=0.2$를 사용한다. 보정한 중심과 격자는 거리 벌점을 적용하는 재할당 단계에 들어간다. 논문은 분할 반복 횟수를 1회로 보고한다. 최종 분할에서는 형태학적 연산과 연결 성분 처리로 작은 영역을 정리한다. 각 패치에서 가장 큰 연결 성분을 남기는 과정에서 전체 픽셀의 약 0.1%가 탈락했다.

![코끼리 이미지에 대한 SAM 할당, 거리 정규화, 중심 보정과 최종 분할](/assets/img/posts/editable-image-elements-for-controllable-synthes/fig14.jpg){: w="800" }
_그림 14. 왼쪽부터 SAM 초기 할당, 거리 벌점 적용, 중심 보정, 작은 영역을 정리한 최종 분할이다._

부록의 편집 예시에서 픽셀 공간 SLIC가 만든 경계는 물체 윤곽을 덜 잘 따랐다. 격자 분할로 학습한 변형은 물체 이동과 크기 변경을 따르지 못했다. 격자 분할에서는 위치와 크기가 모든 이미지에서 일정하므로 학습 중 디코더가 이 두 속성의 변화를 경험하지 않는다.

## 32차원 외형 벡터를 만드는 복원 학습

각 요소는 원본 이미지에서 마스크를 씌워 잘라낸 RGB 패치 $\mathbf a_n$에서 시작한다. 패치를 $32\times32$로 리사이즈하고 합성곱 인코더 $\mathcal E$에 개별적으로 넣으면 패치마다 32차원 외형 벡터가 나온다. 원본 이미지에서 측정한 패치 중심 $(x_n,y_n)$과 경계 상자의 너비·높이 $(w_n,h_n)$는 별도의 벡터 $\mathbf p_n=(x_n,y_n,w_n,h_n)$에 기록한다. 이렇게 하면 인코더는 공통 크기로 맞춘 패치를 처리하고, 디코더는 원본에서의 위치와 크기를 $\mathbf p_n$으로 받는다.

첫 학습 단계에서는 외형 인코더와 경량 디코더 $\mathcal D_{\mathrm{light}}$를 함께 최적화한다. 식 (2)에서 $\mathbf S$는 외형 벡터와 공간 속성으로 이루어진 요소 집합이다. 학습에서는 원본 RGB 이미지 $\mathbf x$와 복원 이미지 사이의 손실 $\ell_2$로 평균제곱오차(mean squared error, MSE)를 사용한다.

$$
\begin{aligned}
\mathbf S
  &=\{(\mathcal E(\mathbf a_n),\mathbf p_n)\}_n,\\
\mathcal E^*
  &=\arg\min_{\mathcal E}\min_{\mathcal D_{\mathrm{light}}}
    \ell_2\!\left(\mathbf x,\mathcal D_{\mathrm{light}}(\mathbf S)\right).
\end{aligned}
\tag{2}
$$

경량 트랜스포머 디코더는 $32\times32\times2$ 좌표 격자를 임베딩해 쿼리(query)를 만든다. 교차 어텐션(cross-attention)의 키(key)는 외형과 공간 속성을 담은 요소에서 얻고, 값(value)은 외형 특징에서 얻는다. 좌표 쿼리는 어느 요소의 외형을 참고할지 정하고, 이미지 전체의 복원 오차는 인코더가 각 패치의 내용을 벡터에 담도록 학습 신호를 준다. 첫 단계에서는 자기 어텐션(self-attention) 8개와 교차 어텐션 4개를 갖춘 이 디코더에 모든 요소를 제공한다.

저자들은 경량 디코더의 복원이 흐릿하고, 요소를 편집하면 사실성이 더 떨어지는 사례를 관찰했다. 두 번째 단계에서는 요소가 지정하지 않은 영역까지 합성할 수 있도록 사전학습된 Stable Diffusion v1.5를 바탕으로 확산 디코더를 학습한다.

## 텍스트와 이미지 요소를 병렬로 읽는 U-Net

Stable Diffusion은 변분 오토인코더(variational autoencoder, VAE)로 이미지를 깨끗한 잠재 변수 $\mathbf z_0$에 매핑한다. 논문은 미리 정한 계수 $\alpha_1,\ldots,\alpha_t$의 누적곱을 $\bar\alpha_t$로 둔다. 이 계수가 원본 잠재 성분과 가우시안 노이즈 성분에 곱할 크기를 정한다. 식 (3)을 시점 $t$의 잠재 변수 표본을 생성하는 형태로 쓰면 다음과 같다.

$$
\mathbf z_t
=\sqrt{\bar\alpha_t}\,\mathbf z_0
+\sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon,\qquad
\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I).
\tag{3}
$$

기존 학습 목표인 식 (4)는 $\mathbf z_t$, 시점 $t$, 텍스트 임베딩 $\mathbf C$를 받은 U-Net $\mathcal U$가 실제로 더한 노이즈 $\boldsymbol\epsilon$을 예측하도록 제곱오차를 최소화한다. 식 (5)는 같은 노이즈 예측 목표에 이미지 요소 집합 $\mathbf S$를 조건으로 추가한다. $\theta_{\mathcal U}$는 사전학습 모델에서 가져온 파라미터이고, $\theta_{\mathcal S}$는 무작위로 초기화한 이미지 요소 교차 어텐션의 파라미터다. 확산 디코더를 학습하는 동안 텍스트 인코더와 외형 인코더는 고정한다. 기댓값의 아래첨자를 생략해 식 (5)의 목표를 쓰면 다음과 같다.

$$
\mathcal L_{\mathrm{SD}}^{\mathrm{new}}
=\mathbb E\!\left[
\left\|
\boldsymbol\epsilon
-\mathcal U(\mathbf z_t,t,\mathbf C,\mathbf S;
            \theta_{\mathcal U},\theta_{\mathcal S})
\right\|_2^2
\right].
\tag{5}
$$

이미지 요소 토큰은 중심 좌표와 크기의 위치 임베딩(positional embedding)을 외형 벡터에 이어 붙여 만든다. 두 조건이 모두 주어지면 각 교차 어텐션은 자기 어텐션 뒤의 같은 잔차 특징을 별도로 정규화해 쿼리로 사용한다. 알고리즘 1의 이 경로를 계산 순서대로 쓰면 다음과 같다.

```text
h ← input + self_attention(norm_self(input))
text_features ← cross_attention_text(norm_text(h), text_context)
element_features ← cross_attention_image(norm_image(h), image_context)
h ← h + text_features + element_features
output ← h + feedforward(norm_feedforward(h))
```

추론은 표준 가우시안 노이즈에서 시작한다. 분류기 없는 가이던스(classifier-free guidance, CFG)는 같은 잠재 변수와 시점에서 텍스트와 요소를 모두 제공한 예측 $\hat{\boldsymbol\epsilon}_{\mathrm{cond}}$와 두 조건을 모두 비운 예측 $\hat{\boldsymbol\epsilon}_{\mathrm{empty}}$를 계산한다. 논문의 가이던스 식에서 두 예측을 구분해 쓰면, 샘플러에 전달하는 예측은 다음과 같다.

$$
\hat{\boldsymbol\epsilon}_{\mathrm{guided}}
=\hat{\boldsymbol\epsilon}_{\mathrm{empty}}
+w\bigl(\hat{\boldsymbol\epsilon}_{\mathrm{cond}}
        -\hat{\boldsymbol\epsilon}_{\mathrm{empty}}\bigr).
$$

논문의 생성 예시는 두 조건의 공동 효과에 $w=3.0$을 적용하고 [DDIM](/posts/ddim/)으로 50스텝을 샘플링한 결과다. $T=1000$은 학습에 쓰는 노이즈 스케줄의 시간축이다. CFG 학습에서는 텍스트만 비운 예제 30%, 요소 조건만 비운 예제 10%, 두 조건을 모두 비운 예제 10%를 사용한다.

## 다른 이미지의 분할을 쓰는 요소 드롭아웃

편집하지 않은 요소를 모두 주고 확산 디코더를 학습하면, 모델은 이동이나 삭제로 생기는 빈 영역을 채우는 상황을 학습 중에 만나기 어렵다. 이를 보완하기 위해 저자들은 Semantic SAM으로 얻은 객체 마스크를 입력 이미지에 겹쳐 놓고, 마스크와 겹치는 요소를 드롭아웃(dropout)했다. 원본 이미지에서 얻은 요소 경계는 물체 윤곽을 따라가는 경향이 있다. 저자들은 이 경계에 맞춰 요소를 빼면 인페인팅(inpainting)이 빠진 물체의 윤곽을 다시 만드는 사례를 관찰했다.

무작위 분할(random partition)은 다른 이미지에서 얻은 분할을 현재 이미지에 적용해 요소를 추출한다. 분할 경계와 현재 이미지의 물체 윤곽 사이의 상관을 줄여, 삭제된 영역의 경계가 채워야 할 내용에 대한 단서가 되는 정도를 낮추려는 설계다.

## 요소의 이동·크기 변경과 충돌 처리

이동과 크기 변경은 선택한 요소의 $\mathbf p_n$을 수정한다. 변환된 요소와 충돌하는 기존 요소는 자동으로 삭제한다. 삭제할 때는 외형 벡터와 위치 임베딩의 출력을 모두 0으로 만들어 학습 중 입력 길이를 유지한다. 좌표만 0으로 바꾸면 외형 벡터가 여전히 디코더에 전달된다.

물체를 지울 때는 해당 요소를 삭제하고 배경을 묘사하는 텍스트를 준다. 물체의 변형을 만들 때는 일부 요소를 외형의 단서로 남기고, 지운 부분을 텍스트와 나머지 요소에 맞춰 다시 생성한다. 이미지 합성에서는 다른 이미지의 요소를 삽입하고 그 위치와 겹치는 원래 요소를 삭제한다. 물체를 옮기거나 줄여 드러난 영역도 남은 조건을 바탕으로 합성한다.

![개구리와 탑 등을 옮긴 예시의 입력 이미지, 선택 요소, 편집 목표, 생성 결과](/assets/img/posts/editable-image-elements-for-controllable-synthes/fig4.jpg){: w="700" }
_그림 4. 첫 행에서는 개구리의 요소를 옮긴 뒤 입력에서 가려져 있던 머리 부분을 생성한다. 열은 왼쪽부터 입력, 선택한 이미지 요소, 편집 목표, 생성 결과다._

## 공간 편집 실험의 비교 조건과 2AFC 선호도

저자들은 미적 점수 6.25 초과, 텍스트·이미지 정합 점수 0.25 초과로 필터링한 LAION 이미지 300만 장 중 290만 장으로 학습하고 10만 장을 평가용으로 남겼다. 외형 인코더와 경량 디코더는 MSE로 30에폭을 학습했고, Stable Diffusion v1.5 기반 디코더는 약 18만 번의 학습 반복 뒤 결과를 보고했다. 두 단계 모두 GPU 8개를 사용했으며 전체 배치 크기는 각각 128과 64였다. 새 입력 사진에서 요소를 분할하고 인코딩하는 과정에는 이미지별 최적화 루프가 없으며, 편집 결과를 생성할 때는 확산 샘플링을 실행한다.

공간 편집 비교에서 Self-Guidance는 공개된 SDXL로 실행했고, 테스트 이미지 전체에 같은 설정을 사용했다. 저자들은 가이던스가 약하면 편집이 잘 반영되지 않고, 강하면 사실성이 저하되는 사례를 보고했다. Paint-by-Example은 배경 예시로 원래 자리를 채운 뒤 원본에서 잘라낸 물체를 참조해 대상 위치를 채웠다. 적절한 배경 참조를 찾기 어렵거나 원본 패치의 해상도가 낮거나 물체 일부만 담긴 경우에 이 과정이 어려웠다. [InstructPix2Pix](/posts/instructpix2pix/)에서는 공간 지시가 반영되지 않거나 이미지 전반의 질감만 바뀌는 사례가 있었다.

![바위 아치, 오두막, 등대, 산의 공간 편집 결과를 네 방법으로 비교한 그림](/assets/img/posts/editable-image-elements-for-controllable-synthes/fig6.jpg){: w="800" }
_그림 6. 왼쪽부터 입력 이미지, 선택한 이미지 요소, 편집 목표, 제안 방식, Self-Guidance, Paint-by-Example, InstructPix2Pix의 결과다._

두 대안 강제 선택(two-alternative forced choice, 2AFC) 평가에서는 편집 지시와 결과 두 장을 제시하고, 지시 충실도와 이미지 품질을 함께 고려해 한 장을 고르게 했다. 세 비교에서 900건 넘는 판단을 모았다. 그림 9에서 제안 방식의 선호율은 Self-Guidance와의 비교에서 88.6%, Paint-by-Example과의 비교에서 87.2%, InstructPix2Pix와의 비교에서 92.7%였다.

부록에서는 같은 이미지 분할을 사용해 픽셀 패치를 직접 복사하는 방식도 평가했다. 직접 복사하면 원래 위치에도 물체가 남아 중복될 수 있다. 원래 위치를 비운 뒤 Stable Diffusion v1.5로 SDEdit을 적용한 실험에서는 시간 설정 0.5, 0.7, 0.9를 비교했다. 저자들은 모든 이미지와 편집에 통하는 공통 설정을 고르기 어려웠다고 보고했다. SD-Inpaint는 마스크 안의 빈 자리를 합성하므로 마스크 밖에 배치된 확대 패치의 품질을 개선하기 어려웠다. 그림 11에서 제안 방식은 다섯 비교 모두에서 더 자주 선택됐다. 선호율은 SD-Inpaint를 결합한 픽셀 편집과의 비교에서 59.9%로 가장 낮았고, SDEdit 0.5를 결합한 픽셀 편집과의 비교에서 75.6%로 가장 높았다.

![픽셀 편집 단독, SDEdit 결합 세 설정, SD-Inpaint 결합과 각각 비교한 제안 방식의 선호율](/assets/img/posts/editable-image-elements-for-controllable-synthes/fig11.png){: w="500" }
_그림 11. 각 막대의 색이 채워진 부분은 해당 비교에서 제안 방식이 선택된 비율이다._

## 인코더 고정과 무작위 분할의 복원·편집 결과

표 1의 복원 평가는 모든 이미지 요소를 입력하고 DDIM을 50스텝 실행한 결과다. 마지막 열은 같은 편집에서 기본 모델과 비교했을 때 해당 변형을 선호한 비율이다.

| 단계별 학습 | 외형 인코더 고정 | 무작위 분할 | MSE ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | 변형 선호율 ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 사용 | 사용 | 사용 | 0.0069 | 22.98 | 0.6354 | 0.3376 | 10.82 | — |
| 미사용 | 미사용 | 사용 | 0.0138 | 19.74 | 0.5208 | 0.3697 | 11.91 | 34.2% |
| 사용 | 미사용 | 사용 | 0.0097 | 21.35 | 0.5962 | 0.3238 | 10.48 | 37.1% |
| 사용 | 사용 | 미사용 | 0.0066 | 23.15 | 0.6389 | 0.3262 | 9.75 | 27.3% |

외형 인코더를 고정하지 않은 두 설정을 비교하면, 경량 디코더로 먼저 학습한 모델이 처음부터 확산 디코더와 공동 학습한 모델보다 다섯 복원 지표에서 모두 앞섰다. 단계별 학습을 유지한 채 인코더 고정만 해제하면 LPIPS와 FID는 개선됐다. MSE·PSNR·SSIM과 편집 선호에서는 기본 모델이 앞섰다. 무작위 분할을 뺀 변형은 기본 모델보다 다섯 복원 지표가 모두 개선됐으며, 편집 선호율은 변형 중 가장 낮았다. 저자들은 이 변형이 물체를 제거한 자리에서 삭제된 요소의 경계를 따라 물체 윤곽을 다시 그린 사례를 보고했다.

부록 표 2는 $512\times512$ 이미지 5,000장의 복원을 비교한다. 표에 제시된 $16\times16\times32$와 $256\times32$의 병목(bottleneck)은 원소 수가 같다. 제안 방식의 병목 표기는 요소별 외형 벡터에 해당하며, 위치와 크기는 별도 속성으로 전달한다. 제안 방식의 복원에는 모든 요소를 제공하고 DDIM을 50스텝 실행했다.

| 모델 | 학습 손실 표기 | 병목 | MSE ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| VAE-KL-Adv | L1 + LPIPS + Adv | $16\times16\times32$ | 0.0052 | 24.56 | 0.6701 | 0.2180 | 5.96 |
| VAE-KL | L2 | $16\times16\times32$ | 0.0037 | 25.47 | 0.6754 | 0.4617 | 62.46 |
| AE | L2 | $16\times16\times32$ | 0.0027 | 27.55 | 0.7503 | 0.3759 | 55.65 |
| 제안 방식 + DDIM | L2 | $256\times32$ | 0.0069 | 22.98 | 0.6354 | 0.3376 | 10.82 |

제안 방식은 L2로 학습한 AE와 VAE-KL보다 LPIPS와 FID가 낮았다. MSE는 두 모델보다 높고 PSNR과 SSIM은 낮았다. 적대적 손실을 사용한 VAE-KL-Adv는 제안 방식보다 다섯 복원 지표 모두에서 앞섰다.

## 고해상도 복원과 스타일 편집에 남는 제약

저자들은 복원 오차 때문에 사용자가 제공한 고해상도 이미지를 편집하기 어렵다고 밝힌다. 위치와 크기는 수치로 직접 조절할 수 있지만, 외형 벡터를 수정해 이미지의 스타일을 바꾸는 일은 여전히 어렵다. 저자들은 요소 자체를 생성하는 사전 모델(prior model)을 학습해 편집과 신규 합성에 같은 표현을 쓰는 방식을 후속 방향으로 제안한다.
