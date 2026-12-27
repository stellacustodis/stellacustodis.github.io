---
title: "Exploring Cross-Attention Maps in Multi-modal Diffusion Transformers for Training-Free Semantic Segmentation"
seo_title: "MM-DiT 교차 어텐션 논문 리뷰: 학습 없이 하는 의미 분할"
date: 2026-11-24 05:11:33 +0900
permalink: /posts/exploring-cross-attention-maps-in-multi-modal-di/
categories:
  - AI
  - Paper Review
tags: [paper-review, semantic-segmentation, diffusion-transformer, cross-attention, stable-diffusion]
description: "Stable Diffusion 3의 결합 어텐션에서 클래스별 분할 마스크를 만드는 방법과 레이어 및 시간 단계에 따른 성능을 살펴본다."
related: [sd3, diffuse-attend-and-segment-unsupervised-zero-sho, open-vocabulary-object-segmentation-with-diffusi, diffumask-synthesizing-images-with-pixel-level-a, exploring-multimodal-diffusion-transformers-for]
paper:
  authors: "Rento Yamaguchi and Keiji Yanai"
  venue: "ACCV 2024 Workshop"
  institutions: ["The University of Electro-Communications"]
---

## MM-DiT의 결합 어텐션을 이용한 의미 분할

AttenSeg-MMDiT는 Stable Diffusion 3의 멀티모달 확산 트랜스포머(Multi-modal Diffusion Transformer, MM-DiT)에서 클래스 이름과 이미지 위치 사이의 교차 어텐션(cross-attention)을 읽어 의미 분할(semantic segmentation) 마스크를 만든다. 분할 전용 학습 없이 지정한 시간 단계(timestep)에서 MM-DiT를 한 번 실행하고, 그 호출에서 선택한 여러 레이어의 맵을 모은다.

사전학습 모델을 분할에 활용하는 선행 방법으로는 MaskCLIP과 StableSeg가 있다. MaskCLIP은 CLIP을 사용하고, StableSeg는 Stable Diffusion의 U-Net에서 자기 어텐션(self-attention)과 교차 어텐션을 읽는다. Stable Diffusion 3의 결합 어텐션(joint attention)은 이미지와 텍스트를 한 행렬에서 처리한다. 따라서 클래스 이름마다 대응하는 텍스트 위치를 만들고, 그 위치와 이미지 토큰이 만나는 두 교차 블록을 행렬에서 꺼내야 한다.

## 세 인코더에서 클래스 임베딩 만들기

분할할 후보를 $c_0,\ldots,c_{k-1}$로 두고, 각 클래스 이름 앞에 `a photo of`와 같은 접두어를 붙인다. 접두어와 클래스 이름을 합친 프롬프트 $p'_i$를 CLIP/L-14, CLIP/G-14, T5-XXL에 각각 입력한다. 클래스 벡터는 이 출력에서 클래스 이름에 해당하는 토큰 벡터를 합산해 만든다.

식 (1)–(3)의 합산을 토큰 위치 집합으로 나타낼 수 있다. $H_{e,i}[u]$는 인코더 $e$가 프롬프트 $p'_i$에서 만든 $u$번째 토큰 벡터이고, $\mathcal T_{e,i}$는 클래스 이름에 해당하는 토큰 위치의 집합이다.

$$
\mathcal E_{e,i} = \sum_{u\in\mathcal T_{e,i}} H_{e,i}[u].
$$

각 인코더에서 접두어의 토큰 수를 $n_i$로 세면, 두 CLIP의 클래스 토큰 슬라이스는 $n_i+1$에서, T5의 슬라이스는 $n_i$에서 시작한다. 세 슬라이스 모두 끝 인덱스 `-1`을 포함하지 않는다. 그림 3의 CLIP 예에서는 `aerop`과 `lane`에 해당하는 벡터를 더해 `aeroplane`의 클래스 벡터를 만든다.

![접두어를 붙인 프롬프트에서 클래스 이름에 대응하는 토큰 벡터를 합치는 과정](/assets/img/posts/exploring-cross-attention-maps-in-multi-modal-di/fig3.png){: w="700" }
_그림 3. 프롬프트 인코딩과 클래스 벡터 추출._

클래스 벡터를 배치하고 남은 시퀀스 위치에는 패드 토큰 임베딩을 넣는다. 두 CLIP 시퀀스를 임베딩 축에서 이어 붙인 뒤 패딩으로 T5와 임베딩 차원을 맞춘다. 이어서 결합된 CLIP 시퀀스와 T5 시퀀스를 토큰 축에서 연결해 최종 텍스트 임베딩 $\mathcal E'$를 만든다.

![두 CLIP 임베딩을 결합한 뒤 T5 시퀀스와 이어 붙이는 과정](/assets/img/posts/exploring-cross-attention-maps-in-multi-modal-di/fig4.png){: w="700" }
_그림 4. 두 CLIP 시퀀스의 임베딩 축 결합과 T5 시퀀스의 토큰 축 연결._

## 결합 어텐션의 두 교차 블록에서 클래스 점수 만들기

$1024\times1024$ 입력에 대해 Stable Diffusion 3의 VAE 인코더는 16채널 잠재 표현 $z$를 만든다. 이를 패치로 나누고 위치 임베딩을 더해 이미지 토큰 $x$를 구성한다. 논문은 입력 이미지가 지정된 시점 $t$에 해당하는 노이즈를 포함한다고 가정하고, 이 조건에서 MM-DiT를 실행해 어텐션 맵을 얻는다.

식 (4)–(6)에서 $l_{IQ}, l_{IK}, l_{IV}$는 이미지 쪽 선형 변환이고, $l_{TQ}, l_{TK}, l_{TV}$는 텍스트 쪽 선형 변환이다. 각 변환의 결과를 토큰 축에서 이미지, 텍스트 순으로 연결한다.

$$
\begin{aligned}
Q &= \operatorname{Concat}\bigl(l_{IQ}(x), l_{TQ}(\mathcal E')\bigr),\\
K &= \operatorname{Concat}\bigl(l_{IK}(x), l_{TK}(\mathcal E')\bigr),\\
V &= \operatorname{Concat}\bigl(l_{IV}(x), l_{TV}(\mathcal E')\bigr).
\end{aligned}
$$

결합 어텐션 맵(Joint-Attention Map, JAMap)은 식 (7)처럼 $Q$와 $K$에서 계산한다. $d_k$는 키 벡터의 차원이다.

$$
J = \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right).
$$

이미지 토큰 수를 $N_I$, 텍스트 토큰 수를 $N_T$로 두면, 헤드 하나에서 $J$의 쿼리 축과 키 축 길이는 각각 $N_I+N_T$다. 그림 5에서는 두 축 모두 이미지 토큰 4,096개와 텍스트 토큰 154개를 순서대로 배치한다. 한 쿼리의 소프트맥스(softmax) 분모에는 이미지 키와 텍스트 키에 대한 점수가 함께 들어간다. 이렇게 계산한 $J$에서 이미지 쿼리·텍스트 키 블록 $J^{IT}$와 텍스트 쿼리·이미지 키 블록 $J^{TI}$를 꺼낸다.

![쿼리와 키의 모달리티에 따라 네 블록으로 나뉜 결합 어텐션 맵](/assets/img/posts/exploring-cross-attention-maps-in-multi-modal-di/fig5.png){: w="700" }
_그림 5. 자기 어텐션과 교차 어텐션에 해당하는 결합 어텐션의 네 구획._

식 (8)을 블록 단위로 풀어쓰면, $N_I\times N_T$인 $J^{IT}$의 두 토큰 축을 전치해 $N_T\times N_I$인 $J^{TI}$에 맞춘다. 두 항을 평균하면 텍스트 토큰을 행, 이미지 위치를 열로 하는 헤드별 교차 어텐션 맵(Cross-Attention Map, CAMap)이 된다.

$$
\operatorname{CAMap} = \frac{J^{TI}+(J^{IT})^\top}{2}.
$$

전치한 뒤 같은 칸에 놓이는 값은 같은 텍스트·이미지 토큰 쌍의 양방향 가중치다. 레이어마다 24개 헤드에 걸쳐 CAMap을 평균하고, CLIP 묶음과 T5 묶음에서 각 후보 클래스에 대응하는 맵을 꺼낸다. 두 CLIP 인코더가 결합된 경로와 T5 경로에서 같은 클래스의 맵을 평균하면 식 (11)의 교차 어텐션 확률 맵(Cross Attention Probability Map, CAPM)이 된다.

$$
\operatorname{CAPM}_{\ell}
  = \frac{\operatorname{CAMap}_{\mathrm{CLIP},\ell}
          + \operatorname{CAMap}_{\mathrm{T5},\ell}}{2}.
$$

식 (12)의 설명에서는 전체 레이어를 1–24번으로 표기한다. 여기서 선택 레이어 집합을 $\mathcal L$, 클래스 축을 $C$로 쓰면 최종 마스크 $M$은 다음과 같다.

$$
M = \operatorname{argmax}_{C}
    \left(\sum_{\ell\in\mathcal L}\operatorname{CAPM}_{\ell}\right).
$$

이미지 위치마다 선택한 레이어들의 클래스 점수를 먼저 합산한 뒤 가장 높은 점수의 클래스를 고른다.

## PASCAL VOC에서 mIoU가 가장 높았던 9–14번 레이어

실험은 Hugging Face Diffusers의 `stabilityai/stable-diffusion-3-medium-diffusers` 체크포인트를 사용했다. 별도 조건이 명시되지 않은 입력은 $1024\times1024$로 맞췄다. 후보 클래스 목록이 주어진 상태에서 PASCAL VOC와 Cityscapes의 평균 교집합 대 합집합 비율(mean Intersection over Union, mIoU)을 평가했다.

MM-DiT의 24개 레이어를 정성적으로 비교했을 때, 처음과 끝에 가까운 맵은 텍스트에 대응하는 영역의 반응이 약하고 잡음이 많아 보였다. 가운데 레이어의 맵은 텍스트가 가리키는 이미지 위치에서 더 강하게 반응했다.

![입력 이미지와 클래스 표현별 MM-DiT 교차 어텐션 히트맵](/assets/img/posts/exploring-cross-attention-maps-in-multi-modal-di/fig6.jpg){: w="800" }
_그림 6. 금문교와 코기 예시의 레이어별 교차 어텐션 맵._

저자들은 PASCAL VOC에서 11·12번 레이어부터 시작해 10–13번, 9–14번으로 범위를 넓혔다. 비교한 조합 중 9–14번을 집계했을 때 mIoU가 가장 높았고, 후속 평가에도 이 조합을 사용했다. 레이어 번호는 그림 7의 실험 표기를 따른다.

![MM-DiT 레이어 선택에 따른 PASCAL VOC mIoU 비교](/assets/img/posts/exploring-cross-attention-maps-in-multi-modal-di/fig7.png){: w="700" }
_그림 7. 집계할 레이어 범위에 따른 PASCAL VOC mIoU._

## 단일 시점 $t\approx150$에서의 분할 성능

저자들은 이미지 생성에 쓰이는 1,000개 시간 단계 중 하나를 지정해 분할을 수행하고, 지정한 값을 바꿔가며 PASCAL VOC와 Cityscapes의 mIoU를 비교했다. 제안 방법의 점수는 $t\approx150$에서 가장 높았다. 저자들은 이 부근에서 모델이 텍스트가 가리키는 객체를 더 강하게 반영할 수 있다는 가설을 제시했다.

![PASCAL VOC와 Cityscapes의 시간 단계별 mIoU 비교](/assets/img/posts/exploring-cross-attention-maps-in-multi-modal-di/fig8.png){: w="800" }
_그림 8. PASCAL VOC와 Cityscapes에서 지정한 시간 단계에 따른 mIoU._

표 1은 앞서 선택한 레이어와 시점에서 제안 방법을 평가한 결과를 MaskCLIP 및 StableSeg와 비교한다. 이 비교에서 StableSeg는 Stable Diffusion v1의 교차 어텐션 맵만 사용했다.

| 방법 | PASCAL VOC mIoU | Cityscapes mIoU |
|---|---:|---:|
| AttenSeg-MMDiT | 0.452 | 0.137 |
| MaskCLIP | 0.447 | 0.216 |
| StableSeg | 0.472 | 0.127 |

PASCAL VOC에서는 제안 방법이 MaskCLIP보다 높고 StableSeg보다 낮았다. Cityscapes에서는 StableSeg보다 높았고, 가장 높은 MaskCLIP과는 mIoU가 0.079 차이 났다.

## 여러 전경 물체에서의 실패와 자유 형식 라벨

PASCAL VOC에서 인코더별 맵을 비교한 정성 실험에서는 전경 물체가 하나인 이미지에서 전경을 잘 추출한 사례가 있었다. 여러 전경 물체가 함께 있는 장면에서는 분할 품질이 떨어지는 사례가 관찰됐고, 그림 10의 마지막 예에서는 고양이의 위치와 분할 영역이 어긋났다.

![텍스트 인코더별 분할 결과와 고양이 위치가 어긋난 사례](/assets/img/posts/exploring-cross-attention-maps-in-multi-modal-di/fig10.jpg){: w="700" }
_그림 10. PASCAL VOC의 인코더별 분할 결과._

클래스마다 텍스트 표현을 입력하는 구조는 개방 어휘 분할(open-vocabulary segmentation)에도 쓰인다. 표 1의 mIoU는 벤치마크가 정한 클래스 목록에서 측정했다. 그림 11은 자유 형식 라벨을 사용한 정성 결과로, 형용사나 고유명사가 포함된 표현으로 영역을 지정한 예를 보여준다.

![고유명사 등이 포함된 후보 라벨을 사용한 개방 어휘 분할 예시](/assets/img/posts/exploring-cross-attention-maps-in-multi-modal-di/fig11.jpg){: w="800" }
_그림 11. 자유 형식 라벨에 대응하는 분할 마스크._
