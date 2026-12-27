---
title: "Text2LIVE: Text-Driven Layered Image and Video Editing"
seo_title: "Text2LIVE 논문 리뷰: 텍스트로 이미지와 영상에 레이어 편집하기"
date: 2026-11-30 02:04:49 +0900
permalink: /posts/text2live-text-driven-layered-image-and-video-ed/
categories:
  - AI
  - Paper Review
tags: [paper-review, clip, image-editing, video-editing, internal-learning]
description: "Text2LIVE는 입력 하나에서 학습한 RGBA 레이어로 이미지의 질감을 바꾸거나 반투명 효과를 더한다. 영상에서는 공유 아틀라스에 편집 레이어를 두고 프레임으로 옮겨 시간 일관성을 유지한다."
related: [transferable-visual-models-from-natural-language, prompt-to-prompt-image-editing-with-cross-attent, text-driven-image-editing-via-learnable-regions, diffusionclip]
paper:
  authors: "Omer Bar-Tal, Dolev Ofri-Amar, Rafail Fridman, Yoni Kasten, and Tali Dekel"
  venue: "ECCV 2022"
  institutions: ["Weizmann Institute of Science", "NVIDIA"]
  url: "https://text2live.github.io/"
---

## 원본 위에 합성하는 RGBA 편집 레이어

케이크의 질감을 바꾸거나 곰의 입에 불꽃을 더하려면, 텍스트에 맞는 내용을 만들면서 원본의 어느 부분을 유지할지 결정해야 한다. Text2LIVE는 이 결정을 색상과 불투명도를 담은 RGBA 편집 레이어(edit layer)로 표현한다. 사용자가 편집 마스크를 그릴 필요 없이 관심 영역을 나타내는 텍스트에서 관련도 맵을 얻어 불투명도를 초기화한다. 사전 학습된 CLIP은 고정한 채 손실을 계산하고, 편집 레이어를 출력하는 생성기는 입력마다 학습한다. 영상에서는 여러 프레임이 공유하는 2차원 아틀라스(atlas)에 편집을 배치한다.

스타일 전이(style transfer)는 참조 이미지의 외관을 입력 전체에 입히는 설정에서 발전했다. StyleCLIP처럼 사전 학습된 생성적 적대 신경망(GAN)을 쓰는 방법은 실제 사진을 편집하려면 먼저 입력에 대응하는 잠재 코드를 찾아야 하고, 생성기의 학습 도메인이 편집 범위를 제한한다. 확산 모델 기반 인페인팅(inpainting)은 마스크 안을 다시 생성해 영역을 제어한다. CLIPDraw와 CLIPStyler는 CLIP을 이용한 입력별 최적화로 각각 텍스트에 맞는 그림을 만들고 이미지 전체의 스타일을 바꾼다. Text2LIVE는 기존 대상의 형태를 유지하면서 재질을 바꾸거나 반투명 효과를 더하는 과제에 집중한다. 편집의 내용과 범위를 제어할 수 있도록 출력에 색상과 불투명도를 함께 둔다.

이미지 편집에서 생성기 $G_\theta$는 원본 이미지 $I_s$를 입력받아 편집 레이어 $\mathcal E=\{C,\alpha\}$를 출력한다. $C$는 편집 색상을 담은 RGB 이미지이고, $\alpha$는 픽셀별 불투명도 맵이다. 각 위치의 불투명도 하나를 해당 픽셀의 RGB 세 채널에 공통으로 적용해 최종 이미지 $I_o$를 얻는다.

$$
I_o = \alpha\cdot C + (1-\alpha)\cdot I_s.
\tag{1}
$$

식 (1)을 정리하면 원본에서 달라지는 양은 $I_o-I_s=\alpha\cdot(C-I_s)$이다. $\alpha=0$인 픽셀은 원본 값이 그대로 남고, $\alpha=1$이면 편집 색상으로 대체된다. 중간값에서는 원본과 편집 색상이 함께 남으므로 연기나 불꽃처럼 배경이 비치는 효과도 같은 식으로 합성할 수 있다.

곰의 예에서 최종 합성 목표 $T$는 `fire out of the bear’s mouth`, 레이어에 담을 효과를 표현하는 스크린 프롬프트 $T_{\mathsf{screen}}$은 `fire over a green screen`, 관심 영역 프롬프트 $T_{\mathsf{ROI}}$는 `mouth`다. 세 프롬프트는 각각 최종 장면, 레이어에 담을 내용, 불투명도를 초기화할 위치를 지정한다.

![원본과 RGBA 편집 레이어, 최종 합성 결과의 비교](/assets/img/posts/text2live-text-driven-layered-image-and-video-ed/fig2.jpg){: w="700" }
_그림 2. 대상의 질감을 바꾸는 편집과 장면에 반투명 효과를 더하는 편집을 같은 레이어 표현으로 합성한다._

## 합성 결과와 그린스크린에서 같은 레이어 평가하기

최종 이미지와 목표 텍스트가 CLIP 공간에서 가깝다는 조건은 여러 편집으로 만족시킬 수 있다. 합성 결과의 유사도만으로는 색상이 바뀐 위치나 객체의 형태를 제어하기 어렵다. Text2LIVE의 목적함수는 합성 이미지, 편집 레이어의 내용, 원본 구조, 편집 범위에 각각 제약을 건다.

$$
\mathcal L_{\mathsf{Text2LIVE}}
=
\mathcal L_{\mathsf{comp}}
+\lambda_g\mathcal L_{\mathsf{screen}}
+\lambda_s\mathcal L_{\mathsf{structure}}
+\lambda_r\mathcal L_{\mathsf{reg}}.
\tag{2}
$$

$\lambda_g,\lambda_s,\lambda_r$는 세 보조 항의 상대적 비중을 조절한다. 논문은 모든 실험에서 이 가중치들을 고정했다.

**합성 손실(composition loss).** $\mathcal L_{\mathsf{cos}}(I,U)$는 고정된 CLIP의 이미지 인코더가 얻은 $E_{\mathrm{im}}(I)$와 텍스트 인코더가 얻은 $E_{\mathrm{txt}}(U)$ 사이의 코사인 거리 $D_{\mathrm{cos}}$다. 합성 손실은 완성된 이미지가 목표 텍스트에 얼마나 가까운지와 편집 전후의 변화 방향이 텍스트에서 지정한 방향과 얼마나 가까운지를 함께 평가한다.

$$
\mathcal L_{\mathsf{comp}}
=
\mathcal L_{\mathsf{cos}}(I_o,T)
+
\mathcal L_{\mathsf{dir}}(I_s,I_o,T_{\mathsf{ROI}},T).
\tag{3}
$$

방향 손실(directional loss)은 이미지와 텍스트 양쪽에서 목표 임베딩에서 출발점 임베딩을 뺀 결과를 비교한다. 이미지의 출발점은 원본 $I_s$이고, 텍스트의 출발점은 관심 영역 프롬프트 $T_{\mathsf{ROI}}$다.

$$
\mathcal L_{\mathsf{dir}}
=
D_{\mathrm{cos}}\!\left(
E_{\mathrm{im}}(I_o)-E_{\mathrm{im}}(I_s),\,
E_{\mathrm{txt}}(T)-E_{\mathrm{txt}}(T_{\mathsf{ROI}})
\right).
$$

**스크린 손실(screen loss).** 식 (1)의 원본을 단색 녹색 배경 $I_{\mathrm{green}}$으로 바꾸면, 같은 $C$와 $\alpha$로 $I_{\mathsf{screen}}=\alpha\cdot C+(1-\alpha)\cdot I_{\mathrm{green}}$을 얻는다. CLIP은 이 합성에서 편집 레이어가 표현하는 효과를 평가한다. 기본 설정에서는 `{ } over a green screen`의 빈자리에 $T$를 넣는다. 곰의 예처럼 레이어에 담을 효과만 표현할 때는 `fire over a green screen`처럼 따로 지정할 수 있다.

$$
\mathcal L_{\mathsf{screen}}
=
\mathcal L_{\mathsf{cos}}(I_{\mathsf{screen}},T_{\mathsf{screen}}).
\tag{4}
$$

**구조 손실(structure loss).** 논문은 색상이나 재질이 바뀌어도 객체의 공간 배치와 형태를 유지하도록 CLIP의 비전 트랜스포머(Vision Transformer) 마지막 층에서 공간 토큰 $K$개를 추출한다. 이미지 $I$의 $i$번째 토큰 $\mathbf t^i(I)$는 $\mathbb R^{768}$의 벡터다. 모든 위치 쌍 $i,j\in\{1,\ldots,K\}$의 코사인 유사도를 계산하면 $K\times K$ 자기유사도(self-similarity) 행렬 $S(I)$를 얻는다.

$$
S(I)_{ij}
=
1-D_{\mathrm{cos}}\!\left(\mathbf t^i(I),\mathbf t^j(I)\right).
\tag{5}
$$

$$
\mathcal L_{\mathsf{structure}}=\left\|S(I_s)-S(I_o)\right\|_F.
\tag{6}
$$

식 (6)은 원본과 합성 이미지에서 대응하는 토큰 쌍의 유사도 차이를 프로베니우스 노름(Frobenius norm)으로 모은다. 두 이미지에서 위치 사이의 관계가 비슷하게 유지되도록 제약하므로, 재질을 바꿀 여지를 두면서 객체의 형태를 보존하는 데 쓰인다.

**희소성 정규화(sparsity regularization).** $\|\alpha\|_1$은 불투명도의 크기에 비용을 부과한다. $\Psi_0$의 원소별 함수는 $x=0$에서 0이고 양의 $x$에서는 양수다. 이 함수는 편집이 적용되는 위치에 비용을 부과하는 매끄러운 $\ell_0$ 근사로 쓰인다. $\gamma$는 $\ell_1$ 항의 비중을 정하며, 논문은 모든 실험에서 이 값을 고정했다.

$$
\mathcal L_{\mathsf{reg}}=\gamma\|\alpha\|_1+\Psi_0(\alpha),
\qquad
\Psi_0(x)=2\,\operatorname{Sigmoid}(5x)-1.
\tag{7}
$$

## 관련도 맵에서 시작해 입력 증강으로 편집 경계 다듬기

희소성 항이 편집 범위를 줄이는 동안, 관련도 맵(relevancy map)은 편집을 시작할 위치를 알려 준다. Text2LIVE는 $T_{\mathsf{ROI}}$와 관련된 영역을 대략 표시하는 $R(I_s)\in[0,1]^{224\times224}$을 구하고, 초기 불투명도가 이 맵에 가까워지도록 평균제곱오차(mean squared error)를 최소화한다.

$$
\mathcal L_{\mathsf{init}}=\operatorname{MSE}\!\left(R(I_s),\alpha\right).
\tag{8}
$$

관련도를 계산할 때 원본 이미지를 $224\times224$로 조정하고, 식 (8)을 적용할 때 불투명도 맵도 같은 해상도로 맞춘다. 관련도 맵의 경계는 거칠고 잡음이 있으므로 학습이 진행될수록 초기화 손실의 가중치를 낮춘다. 식 (2)의 손실은 이 초기 위치를 바탕으로 편집의 내용과 범위를 다듬는다.

생성기는 입력 이미지와 목표 텍스트 한 쌍마다 처음부터 학습한다. 원본 이미지에는 전역 크롭(global crop), 색상 지터링(color jittering), 뒤집기를 적용하고, 텍스트에는 `a photo of { }` 같은 템플릿을 적용해 내부 데이터셋(internal dataset)을 구성한다. 생성기는 증강된 이미지를 입력받고, 증강된 텍스트는 CLIP 손실의 목표로 쓰인다. 여러 변형에서 같은 $G_\theta$가 타당한 레이어를 출력해야 한다는 조건이 학습을 정규화한다.

CLIP에 넣을 이미지에는 학습 예제를 만드는 증강에 더해 별도의 증강을 적용한다. 레이어를 생성하고 합성한 뒤 평가할 이미지에서 여러 뷰를 얻어 뷰마다 CLIP 기반 손실을 계산한다. 학습을 마치면 원본을 생성기에 넣고 식 (1)로 출력 레이어를 합성한다.

![입력과 텍스트를 증강해 학습하고 두 종류의 합성에 CLIP 손실을 적용하는 이미지 파이프라인](/assets/img/posts/text2live-text-driven-layered-image-and-video-ed/fig3.png){: w="800" }
_그림 3. 왼쪽의 입력 증강으로 하나의 생성기를 학습한다. 오른쪽에서는 같은 편집 레이어를 원본과 그린스크린에 각각 합성해 평가한다._

## 아틀라스에 편집을 저장하고 프레임에서 손실 계산하기

프레임을 개별 이미지로 편집하면 같은 객체의 질감이 프레임마다 달라져 영상이 흔들릴 수 있다. 신경 레이어 아틀라스(Neural Layered Atlases, NLA)는 영상 전체의 전경과 배경을 각각 공유 2차원 좌표계로 표현한다. 영상의 위치 $p=(x,y,t)$에서 $x,y$는 프레임 내 위치이고 $t$는 프레임 인덱스다. 두 매핑 네트워크가 $p$에 대응하는 배경과 전경의 UV 좌표를 계산한다.

$$
\mathbb M_b(p)=(u_b^p,v_b^p),
\qquad
\mathbb M_f(p)=(u_f^p,v_f^p).
\tag{9}
$$

NLA는 각 UV에서 RGB를 얻고, 별도 네트워크가 예측한 위치별 전경 불투명도로 두 색상을 섞어 원본 영상을 재구성한다. Text2LIVE는 해당 영상에 대해 이미 학습된 NLA를 고정한다. 생성기 $G_\theta$는 이산화한 전경 또는 배경 아틀라스 $I_A$를 입력받아 아틀라스 편집 레이어 $\mathcal E_A=\{C_A,\alpha_A\}$를 만든다. 선택한 아틀라스의 매핑을 $\mathbb M$이라고 하면, 프레임 $t$의 픽셀 위치에 대응하는 UV 집합 $\mathcal S=\{\mathbb M(x,y,t)\mid (x,y)\text{는 프레임 }t\text{의 픽셀 위치}\}$로 편집 레이어를 양선형 샘플링(bilinear sampling)해 프레임 편집 레이어 $\mathcal E_t$를 얻는다.

$$
\mathcal E_t=\operatorname{Sampler}(\mathcal E_A,\mathcal S).
\tag{10}
$$

서로 다른 프레임의 위치가 같은 아틀라스 UV에 대응하면 같은 편집 색상과 불투명도를 읽는다. 원본 프레임에 합성할 때 편집 레이어의 불투명도는 각 픽셀에서 편집 색상이 섞이는 정도를 정한다. 이 합성에는 NLA의 전경 불투명도도 사용해 편집한 전경 또는 배경이 해당 위치에 기여하는 정도를 반영한다.

![공유 아틀라스에서 RGBA 편집을 생성하고 UV 매핑으로 원본 프레임에 합성하는 영상 파이프라인](/assets/img/posts/text2live-text-driven-layered-image-and-video-ed/fig4.jpg){: w="800" }
_그림 4. 자동차에 녹슨 질감을 입힌 편집 레이어를 고정된 UV 매핑으로 프레임마다 읽어 원본 영상에 합성한다._

아틀라스에서는 물체의 형태가 위치에 따라 다르게 왜곡될 수 있다. 프레임에는 여러 시점에서 본 물체와 비강체 변형이 담겨 있어 학습에 자연스러운 변형을 제공한다. 영상 학습은 공유 아틀라스에서 레이어를 만든 뒤, 잘라낸 영상 구간의 프레임 좌표계에서 편집을 평가한다.

1. 영상에서 공간과 시간을 따라 임의의 구간을 자른다.
2. 잘라낸 구간의 UV 대응을 사용해 아틀라스 크롭을 얻는다.
3. 아틀라스 크롭을 증강해 생성기에 넣고 RGBA 편집 크롭을 만든다.
4. 각 프레임 크롭의 UV에서 아틀라스 크롭과 편집 크롭을 각각 양선형 샘플링한다. 이때 재구성한 전경 또는 배경 크롭을 $I_t$, 프레임 편집 레이어를 $\mathcal E_t$로 둔다.
5. 식 (2)에 $I_s=I_t$, $\mathcal E=\mathcal E_t$를 넣어 손실을 계산한다. 구조 보존의 기준도 재구성한 $I_t$다.

추론에서는 편집을 전체 프레임으로 매핑해 원본 영상에 합성한다. `car-turn` 예제에서는 전경의 자동차와 배경을 별도 텍스트로 순차 편집했다. 전체 영상 예제는 프로젝트 페이지의 보충자료에서 볼 수 있다. [Text2LIVE 프로젝트 페이지](https://text2live.github.io/)

![DAVIS 영상의 대표 프레임과 전경·배경 아틀라스 편집 결과](/assets/img/posts/text2live-text-driven-layered-image-and-video-ed/fig6.jpg){: w="700" }
_그림 6. 아래의 car-turn 예제는 자동차와 주변 풍경에 서로 다른 편집을 적용한 결과를 보여 준다._

## 질감 편집과 영상 일관성에 대한 AMT 비교

논문은 웹에서 수집한 이미지 35장과 DAVIS 영상 7편에 재질 변경과 장면 효과를 적용했다. 이미지에서는 일부가 가려진 대상이나 여러 객체가 있는 장면에서도 편집을 국소화한 사례를 보고했다.

![같은 이미지의 객체나 장면에 서로 다른 재질과 효과를 적용한 결과](/assets/img/posts/text2live-text-driven-layered-image-and-video-ed/fig5.jpg){: w="700" }
_그림 5. 왼쪽 열은 원본 이미지이며, 오른쪽 네 열은 각 프롬프트로 생성한 편집 레이어를 합성한 결과다._

케이크와 새를 사용한 정성 비교에서 GLIDE와 Blended-Diffusion에는 수작업 마스크를 제공했다. 두 방법은 마스크 영역에 새 내용을 생성했고, CLIPStyler는 두 사례에서 배경까지 스타일을 바꿨다. Diffusion+CLIP에서는 목표 텍스트 부합도나 입력 보존이 떨어지는 사례가 나타났고, VQ-GAN+CLIP 결과에서는 원본 충실도와 사실감이 떨어졌다.

![케이크와 새 이미지의 편집 마스크와 비교 방법별 편집 결과](/assets/img/posts/text2live-text-driven-layered-image-and-video-ed/fig7.jpg){: w="800" }
_그림 7. 케이크와 새 이미지에서 편집 마스크(a)를 사용하는 방법(b, c)과 자동 편집 방법(d~f)의 결과를 비교했다._

정량 비교는 Amazon Mechanical Turk(AMT)의 양자택일 평가(two-alternative forced choice)로 진행했다. 이미지 평가에서는 원본과 목표 텍스트를 제시하고, 마스크를 요구하지 않는 비교 방법과 Text2LIVE 중 어느 결과가 원본의 객체를 텍스트에 맞게 더 잘 편집했는지 물었다. 이미지–텍스트 쌍 82개에서 판단 12,450건을 수집했다. 영상 평가에서는 프롬프트와 두 편집 영상을 제시해 품질과 텍스트 부합도를 함께 판단하게 했다. 영상–텍스트 조합 19개에서 판단 2,400건을 수집했다. 표 1은 각 비교에서 Text2LIVE가 선택된 비율을 0–1 척도의 평균과 표준편차로 표시한다.

| 평가 | 비교 방법 | Text2LIVE 선택 비율 (평균 ± 표준편차) |
|---|---|---:|
| 이미지 | CLIPStyler | 0.85 ± 0.12 |
| 이미지 | VQ-GAN+CLIP | 0.86 ± 0.14 |
| 이미지 | Diffusion+CLIP | 0.82 ± 0.11 |
| 영상 | Atlas baseline | 0.73 ± 0.14 |
| 영상 | Frames baseline | 0.74 ± 0.15 |

다섯 비교에서 Text2LIVE의 평균 선택 비율은 모두 절반을 넘었다. **Atlas baseline**은 2차원 아틀라스를 단일 이미지로 편집한 뒤 같은 렌더링 경로로 프레임에 옮겼다. 편집의 시간 일관성은 유지됐고, 질감이 흐려지는 사례가 있었다. **Frames baseline**은 모든 프레임을 하나의 내부 데이터셋으로 삼아 생성기 하나를 학습하고, 추론할 때 프레임마다 독립적으로 적용했다. 이 경우 편집 결과가 시간에 따라 달라졌다. 아틀라스 비교는 프레임 좌표에서 손실을 계산하는 설계를, 프레임 비교는 공유 아틀라스에 편집을 두는 설계를 뒷받침한다.

## 빨간 모자와 금색 망고의 제거 실험

그림 8의 `red hat` 예제에서는 관련도 기반 초기화를 빼자 색이 모자 바깥으로 번졌다. `hat`으로 얻은 관련도 맵은 초기 위치를 대략 잡았고, 초기화를 적용해 학습한 알파 매트(alpha matte)는 모자의 경계를 더 정교하게 따라갔다.

`golden mango` 예제에서는 전체 목적함수로 학습한 결과와 각 요소를 뺀 결과를 비교했다. 희소성 항을 빼자 망고 주변의 색까지 바뀌었다. 구조 항을 빼자 목표 외관은 나타났지만 망고의 형태가 달라졌다. 스크린 항을 빼자 망고 바깥에 색이 번지고 질감의 품질이 떨어졌다. 내부 데이터셋을 쓰지 않고 매 학습 스텝에 같은 입력을 넣었을 때도 편집 품질이 낮아졌다.

![빨간 모자와 금색 망고에서 초기화와 손실 항을 바꿔 얻은 결과](/assets/img/posts/text2live-text-driven-layered-image-and-video-ed/fig8.jpg){: w="800" }
_그림 8. 위는 빨간 모자의 관련도 기반 초기화 효과, 아래는 금색 망고의 손실 항과 입력 증강 효과를 보여 준다._

## 촛불을 새로 그릴 때와 아틀라스가 어긋날 때

Text2LIVE는 기존 형태에 질감을 입히거나 효과를 더하는 데 맞춰져 있어 원래 배치를 크게 바꾸거나 새 객체를 만드는 편집에는 제약이 있다. 생일 케이크 예제에서 저자들은 `birthday cake`에 원본에 없던 촛불이 등장한 이유로 CLIP의 강한 연관성을 들었다. 새 객체 생성에 제약이 있는 편집 방식은 이 촛불을 사실적으로 표현하기 어려웠다. 원하는 모양을 프롬프트에 명시하면 결과를 유도할 수 있다. 논문의 달 예제에서는 `moon`이 초승달을, `a bright full moon`이 보름달을 유도했다. 저자들은 비슷한 개념을 표현하는 문구 사이에서도 작은 표현 차이에 따라 편집 결과가 달라질 수 있다고 보고했다.

![달 프롬프트 두 가지와 케이크 프롬프트 두 가지의 편집 결과](/assets/img/posts/text2live-text-driven-layered-image-and-video-ed/fig9.jpg){: w="800" }
_그림 9. 왼쪽은 농구공을 달로 바꾼 결과이며, 오른쪽은 같은 케이크를 `chess cake`와 `birthday cake`로 편집한 결과다._

영상 편집은 입력별 생성기 학습에 더해 해당 영상에 대해 사전 학습된 NLA가 필요하다. 아틀라스 표현의 오류가 편집 영상까지 전달될 수 있으므로 적용 범위는 NLA가 장면을 잘 표현하는 영상에 달려 있다. 저자들은 NLA와 편집 생성기를 함께 미세조정(fine-tuning)하는 방향을 후속 과제로 제안했다.
