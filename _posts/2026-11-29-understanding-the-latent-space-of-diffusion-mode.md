---
title: "Understanding the Latent Space of Diffusion Models through the Lens of Riemannian Geometry"
seo_title: "확산 잠재 공간 논문 리뷰: 리만 기하로 이해하는 이미지 편집"
date: 2026-11-29 00:00:00 +0900
permalink: /posts/understanding-the-latent-space-of-diffusion-mode/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion-model, riemannian-geometry, image-editing, latent-space]
description: "U-Net 병목 특징의 야코비안에서 확산 모델의 국소 잠재 기저를 구해 DDIM 경로의 한 시점에서 이미지를 편집한다. 논문은 샘플과 역확산 시점, 프롬프트에 따라 특징 접공간이 어떻게 달라지는지도 비교한다."
related: [ddim, latent-space-of-stochastic-diffusion-models-for]
paper:
  authors: "Yong-Hyun Park, Mingi Kwon, Jaewoong Choi, Junghyo Jo, Youngjung Uh"
  venue: "NeurIPS 2023"
  presentation: "Poster"
  institutions: ["Seoul National University", "Yonsei University", "Korea Institute for Advanced Study"]
  code: "https://github.com/enkeejunior1/Diffusion-Pullback"
---

## U-Net 병목의 변화량으로 $x_t$의 방향에 순위를 매긴다

확산 모델(diffusion model)은 시점 $t$의 상태 $x_t$를 받아 잡음을 예측한다. 중간 상태에도 잡음이 남아 있으므로, 입력 좌표에서 이동량을 알아도 최종 이미지의 어떤 속성이 바뀔지 짐작하기 어렵다. Kwon 등은 U-Net 병목의 국소 선형성을 관찰하고 병목 특징 공간에서 의미 있는 편집 방향을 찾았다. 이 논문은 VAE와 GAN의 잠재 기하 분석에 쓰였던 당김 계량(pullback metric)을 확산 모델에 적용해, 병목 특징이 크게 반응하는 입력 방향을 $x_t$의 국소 기저로 삼는다.

시점 $t$를 고정하고, 텍스트 조건이 있는 모델에서는 프롬프트도 고정한다. $\mathcal X$는 확산 상태가 놓인 공간이고, $\mathcal H$는 U-Net 병목 특징 공간이다. $x=x_t$에서 병목까지의 미분 가능한 사상을 $f:\mathcal X\to\mathcal H$, 병목 출력을 $h=f(x)$로 쓴다. 야코비안(Jacobian) $J_x=\nabla_x h$는 입력 접공간의 방향 $v\in T_x$를 특징 접공간의 변화 $u=J_xv\in T_h$로 보낸다. 논문은 $\mathcal H$에 국소적으로 유클리드 내적을 가정하고, $u$의 제곱 길이로 입력 방향 $v$의 당김 길이 제곱을 정의한다.

$$
\lVert v\rVert_{\mathrm{pb}}^2
\triangleq \langle u,u\rangle_h
= v^{\mathsf T}J_x^{\mathsf T}J_xv.
\tag{1}
$$

식 (1)에 특잇값 분해(singular value decomposition, SVD) $J_x=U\Lambda V^{\mathsf T}$를 대입한다. 영공간 방향까지 포함한 정규직교 기저에서 유클리드 길이가 1인 입력 방향 $v$의 좌표를 $a=V^{\mathsf T}v$로 쓰면 $\lVert v\rVert_{\mathrm{pb}}^2=\sum_i\lambda_i^2a_i^2$가 된다. $\lambda_i$는 특잇값이며, 영공간 방향의 기여는 0이다. $\sum_i a_i^2=1$이므로 이 가중합은 가장 큰 $\lambda_i^2$에 대응하는 방향에서 최대가 된다. 이미 선택한 방향과 직교한다는 조건을 차례로 적용하면 다음 순위의 우특이벡터를 얻는다.

논문은 상위 $n$개의 우특이벡터 $v_i$와 좌특이벡터 $u_i$로 두 부분공간을 정의한다.

$$
\mathcal T_x \triangleq \operatorname{span}\{v_1,\ldots,v_n\}.
\tag{2}
$$

$$
\mathcal T_h \triangleq \operatorname{span}\{u_1,\ldots,u_n\}.
\tag{3}
$$

$J_xv_i=\lambda_i u_i$이므로 $v_i$는 입력에서 움직일 방향, $u_i$는 그 방향이 유도하는 병목 특징의 방향, $\lambda_i$는 국소 반응 크기다. 이후 논문에서 비교하는 특징 접공간은 식 (3)의 저랭크 근사이며, 본문은 $n=50$을 예로 든다. 전체 야코비안을 직접 다루는 계산 부담 때문에 상위 특이 방향은 거듭제곱법(power method)으로 근사한다.

## 한 시점의 잡음 예측 차이로 DDIM 경로를 수정한다

단위 기저 벡터 $v$를 골라 $x+\gamma v$로 이동하는 직접 가산은 때때로 잡음이 섞인 결과를 냈다. 논문의 $x$-공간 가이던스(x-space guidance)는 같은 시점에 원래 상태와 기저 방향으로 이동한 상태의 잡음 예측을 각각 구하고, 그 차이로 현재 상태를 수정한다.

$$
\widetilde{x}_{\mathrm{XG}}
= x+\gamma\big[\epsilon_\theta(x+v)-\epsilon_\theta(x)\big].
\tag{4}
$$

$\epsilon_\theta$는 해당 시점의 확산 모델 잡음 예측이고, $\gamma$는 두 예측의 차이를 상태에 얼마나 반영할지 정하는 편집 강도다. 논문은 직접 가산과 비교해 편집 결과가 정성적으로 유사하고 이미지 충실도는 더 높았다고 보고한다.

실제 이미지에서는 [DDIM](/posts/ddim/) 역변환으로 초기 잡음 상태를 구한 뒤 역확산 경로의 한 지점에 식 (4)를 적용한다.

```text
x_T ← 실제 이미지에 DDIM 역변환을 적용해 초기 잡음 상태를 구한다
x_t ← x_T에서 편집 시점 t까지 DDIM 생성을 진행한다
v   ← x_t에서 병목 사상의 야코비안으로 구한 국소 기저에서 방향을 하나 고른다
x̃_t ← 시점 t에서 식 (4)를 한 번 적용한다
x̃_0 ← x̃_t에서 DDIM 생성을 완료한다
```

Stable Diffusion 실험에서는 DDIM 역변환과 생성에 비조건부 설정을 사용한다. 텍스트로 편집 방향을 정하는 경우에는 $x_t$에서 기저를 구할 때 프롬프트를 준다. 편집에는 추가 학습이 필요하지 않으며, 주요 연산은 DDIM 역변환과 생성, 선택한 시점의 기저 근사, 식 (4)의 두 잡음 예측이다.

![DDIM 역변환으로 얻은 경로의 한 시점에서 국소 기저로 상태를 수정하는 과정과 편집 결과](/assets/img/posts/understanding-the-latent-space-of-diffusion-mode/figure2.jpg){: w="800" }
_그림 2. (a)는 수정한 중간 상태에서 DDIM 생성을 이어가는 절차, (b)는 프롬프트 조건을 달리해 구한 기저 방향으로 말을 편집한 예시다._

## 역확산 시점에 따라 달라지는 편집 속성

역확산은 $T$에서 시작해 0으로 향한다. 그림 3의 FFHQ, Flowers, AFHQ, LSUN-Church 모델은 $T$, $0.8T$, $0.6T$에서 편집했고, Stable Diffusion에서는 빈 문자열 프롬프트를 사용해 $0.7T$와 $0.6T$에서 편집했다. 비조건부 모델의 사례에서는 $T$에서 얼굴의 나이나 개의 품종처럼 대상의 인상을 크게 바꾸는 편집이 나타났고, $0.6T$에서는 코 색이나 눈을 찡긋하는 표정처럼 세부적인 변화가 나타났다. 그림의 속성 이름은 편집 결과를 보고 사람이 붙였다.

![여러 데이터셋과 편집 시점에서 얻은 국소 기저 편집 예시](/assets/img/posts/understanding-the-latent-space-of-diffusion-mode/figure3.jpg){: w="700" }
_그림 3. 각 편집 시점에서 구한 국소 방향을 따라 이동했을 때 나타난 변화다._

## 샘플 간 특징 접공간 거리와 편집 방향의 전이

서로 다른 샘플이 비슷한 국소 반응 방향을 갖는지 알아보기 위해 논문은 기저 벡터들이 생성하는 부분공간을 비교한다. 같은 $n$차원으로 근사한 두 특징 부분공간 $\mathcal T^{(1)}$과 $\mathcal T^{(2)}$ 사이의 $k$번째 주각(principal angle)을 $\theta_k$로 쓴다. 이 $n$개 각도의 제곱합에 제곱근을 취하면 그래스만 다양체(Grassmannian manifold)에서의 측지 거리(geodesic distance)를 얻는다.

$$
D_{\mathrm{geo}}\big(\mathcal T^{(1)}, \mathcal T^{(2)}\big)
= \sqrt{\sum_k\theta_k^2}.
\tag{5}
$$

그림 7은 같은 시점의 샘플 15개에서 얻은 쌍별 측지 거리를 시점마다 평균한다. 샘플 간 거리는 $T$에서 가장 작았고, 역확산이 진행되는 동안 전반적으로 커졌다.

한 이미지에서 고른 편집 방향을 다른 이미지에 재사용할 때 논문은 평행이동(parallel transport)을 적용한다. 원본 $x$의 $v_i$에 대응하는 특징 방향 $u_i$를 구하고, $\mathcal H$의 유클리드 기하를 가정해 이 방향을 대상 $x'$의 병목 표현 $h'=f(x')$에 대응하는 부분공간 $\mathcal T_{h'}$에 곧바로 정사영한다. 그 결과를 대상의 잠재 부분공간 $\mathcal T_{x'}$에 있는 방향으로 옮긴다. 식 (3)의 정규직교 기저로 정사영을 풀어 쓰면 대상 기저 $u'_j$의 계수는 $\langle u'_j,u_i\rangle$이다. 원본 특징 방향이 대상 접공간과 거의 직교하면 투영에 남는 성분도 작다.

그림 8에서 $T$에 옮긴 방향은 다른 얼굴에서도 의도한 속성 변화를 만들었다. 저자들은 $0.6T$에서 입술 색 방향을 옮긴 사례의 편집 결과를 상대적으로 덜 만족스럽다고 평가했다. 사람이 고른 방향을 다른 이미지에 재사용할 때는 개입 시점의 특징 접공간 유사도를 참고할 수 있다.

![초기와 중간 시점에서 다른 얼굴 이미지로 편집 방향을 옮긴 결과](/assets/img/posts/understanding-the-latent-space-of-diffusion-mode/figure8.jpg){: w="800" }
_그림 8. 첫 행은 각 방향을 찾은 이미지의 편집 결과이고, 아래 행은 그 방향을 다른 이미지로 옮긴 결과다._

## CelebA-HQ와 ImageNet의 시점 간 접공간 거리

그림 9는 서로 다른 시점에서 얻은 특징 접공간을 비교한다. 시점 쌍의 거리 행렬에서 CelebA-HQ로 학습한 모델의 특징 접공간은 ImageNet으로 학습한 모델보다 여러 시점에 걸쳐 비슷했다. 시점 간격이 같은 쌍끼리 거리를 평균한 비교에서도, 논문이 상대적으로 단순하다고 본 데이터셋으로 학습한 모델에서 더 작은 거리가 나타나는 경향이 있었다.

![CelebA-HQ와 ImageNet의 시점 간 접공간 거리 및 여러 데이터셋의 간격별 비교](/assets/img/posts/understanding-the-latent-space-of-diffusion-mode/figure9.png){: w="800" }
_그림 9. (a)는 CelebA-HQ와 ImageNet의 시점 쌍별 거리 행렬이고, (b)는 데이터셋별로 시점 간격에 따른 평균 거리를 보여준다._

## 프롬프트 간 특징 접공간 거리는 역확산 후반에 줄어든다

Stable Diffusion에서는 프롬프트가 병목 특징 사상에 들어가므로 $J_x$와 국소 기저에도 영향을 준다. 그림 4에서 `Lion`을 조건으로 주자 $0.7T$와 $0.6T$에서 모두 상위 세 기저 방향에 사자와 관련된 편집이 나타났다. 그림 5에서는 동물 종류를 바꾸거나 텍스트가 지정한 자세와 동작을 반영한 사례를 보여준다.

![동물 종류와 자세를 지정한 프롬프트로 얻은 Stable Diffusion 편집 결과](/assets/img/posts/understanding-the-latent-space-of-diffusion-mode/figure5.jpg){: w="800" }
_그림 5. 종류를 바꾸는 세 열은 `Tiger`, `Bear`, `Lion`을 각각 기저 계산의 조건으로 사용한다. 오른쪽 두 열에서 개는 `Running dog`와 `Sitting dog`, 고양이는 `Running cat`과 `Standing cat`을 각각 사용한다._

저자들은 MS-COCO에서 캡션 50개를 무작위로 뽑아 텍스트 조건으로 사용했다. 두 프롬프트의 CLIP 유사도가 높을수록 대응하는 특징 접공간 사이의 측지 거리가 작은 경향을 보였다. 이 관계에 맞춘 선형 회귀의 결정계수 $R^2$는 생성 초반에 높았고, 생성이 진행되면서 전반적으로 낮아졌다. 서로 다른 프롬프트가 만든 특징 접공간 사이의 거리도 $t$가 약 $0.7T$보다 작아지면서 줄었다. 저자들은 이 거리 감소를 역확산 후반에 특징 접기저를 따라 움직일 때 나타나는 변화가 텍스트 조건에 덜 의존한다는 단서로 해석했다.

![프롬프트의 CLIP 유사도와 특징 접공간 거리의 시점별 관계](/assets/img/posts/understanding-the-latent-space-of-diffusion-mode/figure10.png){: w="800" }
_그림 10. (a)는 프롬프트 유사도와 접공간 거리의 관계, (b)는 선형 회귀의 결정계수, (c)는 서로 다른 프롬프트가 만든 접공간 사이 거리의 시점별 분포를 보여준다._

## 직교하는 기저에서도 이미지 속성은 함께 바뀔 수 있다

식 (2)의 기저 벡터는 입력 좌표에서 서로 직교한다. 각 방향이 이미지에서 어떤 속성을 함께 제어하는지는 편집 결과로 확인해야 한다. 수염을 추가하는 방향이 얼굴의 성별 표현까지 바꾼 사례가 있었고, 저자들은 이를 데이터셋의 속성 편향과 연결해 해석했다. Stable Diffusion에서는 기저를 따라 이동할 때 결과가 간혹 급격히 바뀌었다. 다른 아키텍처에 적용하려면 식 (1)의 출발점인 특징 공간의 유클리드 계량 가정을 확인해야 한다. 논문은 트랜스포머 계열의 특징 공간을 후속 검증 대상으로 제시한다.

![수염과 얼굴의 성별 표현이 함께 바뀐 편집 및 Stable Diffusion의 급격한 변화 사례](/assets/img/posts/understanding-the-latent-space-of-diffusion-mode/figure11.jpg){: w="800" }
_그림 11. (a)는 수염 편집 방향을 다른 얼굴로 옮겼을 때 나타난 속성 얽힘, (b)는 Stable Diffusion에서 기저 방향을 따라 이동할 때 편집 결과가 급변한 사례다._
