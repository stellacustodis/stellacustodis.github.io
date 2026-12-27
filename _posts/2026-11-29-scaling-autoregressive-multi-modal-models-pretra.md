---
title: "Scaling Autoregressive Multi-Modal Models: Pretraining and Instruction Tuning"
seo_title: "CM3Leon 논문 리뷰: 자기회귀 멀티모달 사전학습과 지시 튜닝"
date: 2026-11-29 20:06:50 +0900
permalink: /posts/scaling-autoregressive-multi-modal-models-pretra/
categories:
  - AI
  - Paper Review
tags: [paper-review, multimodal, autoregressive, retrieval-augmentation, instruction-tuning]
description: "CM3Leon이 이미지와 텍스트를 하나의 토큰 시퀀스로 학습하는 방법을 살펴본다. 검색 증강과 디코딩이 이미지 생성 평가에 쓰인 조건, 지도 미세조정으로 학습한 이미지 편집과 시각 질의응답을 다룬다."
related: [chameleon-mixed-modal-early-fusion-foundation-mo, scaling-autoregressive-models-for-content-rich-t, cfg, make-a-scene-scene-based-text-to-image-generatio, transfusion-predict-the-next-token-and-diffuse-i]
paper:
  authors: "Lili Yu, Bowen Shi, Ramakanth Pasunuru, Benjamin Muller, Olga Golovneva, Tianlu Wang, Arun Babu, Binh Tang, Brian Karrer, Shelly Sheynin, Candace Ross, Adam Polyak, Russell Howes, Vasu Sharma, Puxin Xu, Hovhannes Tamoyan, Oron Ashual, Uriel Singer, Shang-Wen Li, Susan Zhang, Richard James, Gargi Ghosh, Yaniv Taigman, Maryam Fazel-Zarandi, Asli Celikyilmaz, Luke Zettlemoyer, Armen Aghajanyan"
  venue: "arXiv 2023"
  institutions: ["Facebook AI Research", "YerevaNN"]
  notable_authors: ["Luke Zettlemoyer"]
  arxiv: "https://arxiv.org/abs/2309.02591v1"
---

CM3Leon은 텍스트와 이미지를 토큰 시퀀스로 받아 다음 토큰을 예측하는 디코더 전용 멀티모달 모델이다. 사전학습에서는 관련 이미지와 캡션을 검색해 문맥에 붙이고, 지도 미세조정(supervised fine-tuning, SFT)에서는 같은 학습 목적함수로 이미지 편집과 시각 질의응답 같은 작업을 학습한다. 제로샷 MS-COCO 이미지 생성에서 보고한 FID 4.88은 7B 모델에 추론 시 검색 문서 두 개를 제공하고, 프롬프트당 생성 후보 여덟 개를 CLIP으로 재순위화한 결과다.

## 마스킹한 구간을 시퀀스 끝에서 채우는 CM3

DALL-E와 PARTI는 이미지를 이산 토큰으로 바꿔 텍스트에서 이미지로 이어지는 시퀀스를 자기회귀적으로 생성한다. 이미지 토큰을 하나씩 예측하는 과정은 디코딩 비용을 늘릴 수 있다. CM3Leon은 같은 토큰화 접근 위에 텍스트와 이미지 양쪽의 빈칸 채우기(infilling)를 지원하는 CM3 목적함수를 사용한다.

이미지 토크나이저는 $256\times256$ 이미지를 8,192개 항목의 어휘에서 가져온 1,024개 토큰으로 인코딩한다. 텍스트 토크나이저의 어휘 크기는 56,320이고, `<break>`는 모달리티 전환을 표시한다. 이미지 생성에서는 캡션과 `<break>` 뒤에 이미지 토큰을 이어 쓴다. 이미지로부터 캡션을 만들 때는 캡션이 들어갈 자리를 `<mask>`로 표시한 뒤 이미지와 `<infill>`을 제공한다.

학습할 때는 가린 구간을 원래 위치에서 떼어 시퀀스 끝으로 옮긴다. 이 배치에서는 왼쪽 문맥만 읽는 디코더도 원래 빈칸의 양쪽에 있던 내용을 본 상태에서 빈칸을 생성할 수 있다. 논문은 이렇게 재배열한 시퀀스 $x_{\mathrm{input}}$에 다음 토큰 예측 손실 $-\log p(x_{\mathrm{input}})$을 적용한다. 재배열된 시퀀스의 토큰 수를 $n$으로 두고 이 손실을 위치별로 전개하면 다음과 같다.

$$
-\log p(x_{\mathrm{input}})
= -\sum_{j=1}^{n}\log p(x_j\mid x_{<j}).
$$

$x_j$는 재배열된 시퀀스의 $j$번째 토큰이고, $x_{<j}$는 그 앞의 모든 토큰이다. 끝으로 옮긴 구간도 앞에 놓인 문맥과 이미 복원한 토큰에 조건을 걸어 예측한다. CM3Leon은 마스킹 구간을 `<break>` 경계 안으로 제한한다. 저자들은 모달리티 경계를 걸쳐 가리면 이미지 토큰열의 임의 지점에서 생성을 시작하는 학습 예제가 생길 수 있다고 설명한다.

## CLIP 검색 문서 세 개를 질의 쌍 앞에 붙이는 사전학습

RA-CM3는 학습 예제 앞에 관련 멀티모달 문서를 배치했다. CM3Leon은 이 방식을 라이선스를 받은 Shutterstock 이미지·텍스트 데이터로 확장했다. 검색기는 가중치를 고정한 CLIP ViT-B-32의 텍스트 인코더와 이미지 인코더로 문서의 두 부분을 각각 임베딩한다. 두 임베딩을 정규화한 뒤 평균을 내 문서 벡터를 만들고, 최대 내적 탐색(maximum inner product search, MIPS)으로 질의와의 관련도에 따라 후보를 정렬한다.

질의와 지나치게 유사한 문서를 걸러내기 위해 관련도 점수가 0.9 이하인 후보를 사용하며, 이미 선택한 문서는 건너뛴다. 학습용 검색에서는 질의 토큰의 20%를 제거하는 질의 드롭아웃(query dropout)도 적용한다. 이미지와 텍스트를 각각 질의로 써 문서를 두 개씩 찾고, 검색 결과 중 세 개를 무작위로 골라 원래 캡션·이미지 쌍 앞에 붙인다. 논문은 이 구성으로 사전학습에 활용할 수 있는 토큰량이 약 네 배가 된다고 설명한다.

![검색한 캡션·이미지 쌍 세 개와 질의 쌍을 배치한 학습 시퀀스](/assets/img/posts/scaling-autoregressive-multi-modal-models-pretra/figure9.png){: w="800" }
_그림 9. 검색한 문서를 앞에 배치하고 마지막에 질의의 캡션·이미지 쌍을 둔다._

RA-CM3는 마지막 질의 쌍의 손실에 더 큰 가중치를 주어 모델이 검색 문맥을 활용하도록 유도했다. CM3Leon의 저자들은 검색 문서 없이 `<eos> 텍스트 <break>` 뒤에 이미지를 생성하는 설정에서 이 가중치가 불리하다고 보고해 이를 제거했다.

디코더의 시퀀스 길이는 4,096이다. 350M, 760M, 7B 모델은 각각 1.4조, 1.9조, 2.4조 토큰을 처리했다. 그림 3에서 세 모델의 검증 퍼플렉서티(perplexity, PPL)는 학습이 진행되는 동안 전반적으로 하락한다. 760M과 7B의 학습을 한 에포크 뒤 재개한 지점에서는 PPL이 잠시 상승했다. 저자들은 재개 시 학습률을 올린 결과로 설명한다.

## 텍스트를 가린 분기로 CFG와 CD-K를 계산하기

분류기 없는 가이던스(classifier-free guidance, CFG)는 같은 트랜스포머에 텍스트를 준 경우와 가린 경우의 출력을 사용한다. $T$는 트랜스포머, $t_x$는 입력 텍스트 토큰, $t_y$는 출력 토큰이다. $\langle\mathrm{mask}\rangle$는 비조건부 분기에서 텍스트를 대체하는 `<mask>` 토큰이다. CM3 사전학습에서 사용한 토큰을 그대로 활용해 별도의 CFG용 미세조정 없이 두 분기의 로짓을 계산한다.

$$
\mathrm{logits}_{\mathrm{cond}}=T(t_y\mid t_x),\qquad
\mathrm{logits}_{\mathrm{uncond}}=T(t_y\mid \langle\mathrm{mask}\rangle).
\tag{1}
$$

$$
\mathrm{logits}_{\mathrm{cf}}
= \mathrm{logits}_{\mathrm{uncond}}
+ \alpha_c \bigl(\mathrm{logits}_{\mathrm{cond}}
- \mathrm{logits}_{\mathrm{uncond}}\bigr).
\tag{2}
$$

다음 토큰을 생성할 위치에서 두 로짓 벡터의 같은 어휘 인덱스끼리 차를 구한다. 가이던스 가중치 $\alpha_c$가 1이면 조건부 로짓이 그대로 남고, 1보다 크면 비조건부 로짓에서 조건부 로짓으로 이동한 차이를 확대한다. 논문은 소프트맥스 온도로 분포를 조절하는 온도 샘플링과, 확률이 높은 순서로 누적 확률이 임계값을 넘는 최소 집합을 만든 뒤 그 안에서 뽑는 TopP 샘플링을 각각 CFG와 조합했다.

대조 디코딩(contrastive decoding, CD)은 두 분포의 로그 확률 차이로 토큰에 점수를 매긴다. $t_{y_i}$는 위치 $i$의 후보 토큰이고, $t_{y_{<i}}$는 이미 생성한 접두사다. 기존 CD의 강한 모델과 약한 모델에 해당하는 $p_{\mathrm{EXP}}$와 $p_{\mathrm{AMA}}$를 CM3Leon에서는 각각 같은 모델의 텍스트 조건부 분포와 비조건부 분포로 둔다. $\mathcal{V}(t_{y_{<i}})$는 현재 위치에서 비교할 후보 집합이다.

$$
\mathrm{CD}(t_{y_i};t_{y_{<i}})
=
\begin{cases}
\displaystyle \log
\frac{p_{\mathrm{EXP}}(t_{y_i}\mid t_{y_{<i}})}
     {p_{\mathrm{AMA}}(t_{y_i}\mid t_{y_{<i}})},
& t_{y_i}\in \mathcal{V}(t_{y_{<i}}),\\[6pt]
-\infty, & \text{그 외}.
\end{cases}
$$

로그 비율은 텍스트를 조건으로 줬을 때 상대적으로 더 그럴듯해진 토큰에 높은 점수를 준다. 비조건부 확률이 매우 작으면 조건부 확률도 낮은 토큰의 비율이 커질 수 있으므로 후보의 조건부 확률에 하한을 둔다. 기존 CD는 조건부 최대 확률에 $\alpha$를 곱해 하한을 정한다. 저자들은 이 기준에서 후보가 지나치게 줄어 탐욕적 디코딩(greedy decoding)처럼 동작하는 경우를 관찰했다. CD-K는 하한을 정할 때 $k$번째로 큰 확률을 사용한다.

$$
\mathcal{V}(t_{y_{<i}})
=
\left\{
t_{y_i}\in \mathcal{V}:
p_{\mathrm{EXP}}(t_{y_i}\mid t_{y_{<i}})
\ge
\alpha\cdot \operatorname{kmax}_{k,w}
\left(p_{\mathrm{EXP}}(w\mid t_{y_{<i}})\right)
\right\}.
\tag{3}
$$

$\mathcal{V}$는 토큰 어휘이고, $\operatorname{kmax}_{k,w}$는 어휘의 후보 $w$에 대한 확률 중 $k$번째로 큰 값이다. 같은 비음수 $\alpha$를 쓰면 $k$번째 확률을 기준으로 한 하한은 최대 확률을 기준으로 한 하한 이하가 된다. 후보 수는 이 하한 이상의 확률을 가진 토큰 수로 정해진다.

그림 4의 왼쪽은 홀드아웃 MS-COCO 8천 건에서 시험한 CFG 가중치 가운데 세 모델 모두 가중치 4에서 FID가 가장 낮았음을 보여준다. 오른쪽은 프롬프트당 후보 수를 바꾼 뒤 CLIP으로 재순위화한 비교다. TopP와 CD-K의 단독 FID는 후보 수가 늘면서 비슷한 수준에서 평탄해졌고, 두 방식에서 생성한 후보를 절반씩 섞은 설정은 후보 수가 16개에서 32개로 늘어날 때도 FID가 내려갔다.

![CFG 가중치와 후보 생성 방식에 따른 FID 비교](/assets/img/posts/scaling-autoregressive-multi-modal-models-pretra/figure4.png){: w="800" }
_그림 4. 왼쪽은 모델 크기별 CFG 가중치와 FID다. 오른쪽은 CLIP 재순위화 전 생성 후보 수와 디코딩 방식에 따른 FID다._

## MS-COCO FID 4.88에 들어간 검색과 재순위화

표 1은 제로샷 MS-COCO 3만 건에서 프레셰 인셉션 거리(Fréchet Inception Distance, FID)를 비교한다. FID는 생성 이미지와 실제 이미지의 특징 분포 사이 거리를 재는 지표로, 낮을수록 두 분포가 가깝다. CM3Leon의 각 행에서는 질의마다 후보 이미지를 여덟 개 생성한 뒤 CLIP으로 한 장을 선택했다.

| 모델 | 학습 시 검색 | 추론 시 검색 문서 수 | 데이터셋 규모 | 모델 규모 | FID-30K ↓ |
|---|:---:|---:|---:|---:|---:|
| RA-CM3 | 예 | 2 | 150M | 2.7B | 15.70 |
| StableDiffusion | 아니요 | — | 400M | 800M | 12.60 |
| KNN-Diffusion | 예 | 10 | 70M | 400M | 12.50 |
| MUSE | 아니요 | — | 500M | 3B | 7.88 |
| PARTI | 아니요 | — | 5B | 20B | 7.23 |
| RE-IMAGEN | 예 | 2 | 450M | 3.6B | 5.25 |
| CM3Leon-7B | 예 | 0 | 340M | 7B | 10.82 |
| CM3Leon-7B | 예 | 1 | 340M | 7B | 5.78 |
| CM3Leon-350M | 예 | 2 | 340M | 350M | 14.20 |
| CM3Leon-760M | 예 | 2 | 340M | 760M | 6.61 |
| CM3Leon-7B | 예 | 2 | 340M | 7B | **4.88** |

같은 7B 모델의 세 설정에서 FID 하락 폭은 첫 번째 검색 문서를 추가했을 때 가장 컸다. 두 번째 문서까지 붙인 설정은 표의 RE-IMAGEN보다 낮은 FID를 기록했다. 검색 문서 수를 두 개로 고정한 CM3Leon의 세 행에서도 규모가 큰 모델일수록 FID가 낮았다. 논문의 그림 1에 실린 손, 숫자가 적힌 표지판, 아르메니아 석조 십자가 사례는 추론 검색 없이 생성한 예시다.

저자들은 초록에서 비교 가능한 방법 대비 약 5분의 1의 학습 연산량으로 이 이미지 생성 성능을 얻었다고 보고한다. 그림 2는 각 모델의 등가 A100 GPU 학습 시간과 로그 눈금의 FID를 함께 보여준다. 표 1에서 모델별 학습 데이터 규모와 추론 검색 조건이 다르며, CM3Leon의 평가에는 후보 생성과 재순위화에 드는 추론 연산도 수반된다.

![등가 A100 학습 시간에 따른 이미지 생성 모델의 FID](/assets/img/posts/scaling-autoregressive-multi-modal-models-pretra/figure2.png){: w="700" }
_그림 2. CM3Leon의 세 모델 크기를 DALL-E, Stable Diffusion, PARTI의 학습 시간과 FID에 견준다._

## 편집할 이미지와 구조 조건을 작업 지시 뒤에 배치하기

CM3Leon의 SFT는 작업 지시, 입력, 출력을 하나의 시퀀스로 연결한 뒤 사전학습에 쓰던 CM3 목적함수를 적용한다. 편집 시퀀스의 한 예는 `편집 작업 지시 <break> 원본 이미지 <break> 변경 지시 <break> 편집 결과 이미지`다. 구조 조건을 따르는 생성에서는 윤곽선, 분할 맵, 스케치, 자세 등의 조건 이미지와 텍스트 설명을 함께 제공한다. 위치를 지정하는 작업은 물체와 위치를 프롬프트에 넣고, 글자 그리기 작업은 표지판이나 로고에 들어갈 문구를 조건으로 준다.

부록 표 4의 SFT 설정에서 760M과 7B는 길이 4,096의 시퀀스로 학습했으며, 모델마다 약 300억 토큰을 처리했다. 80GB A100은 각각 64개와 128개를 사용했다.

논문은 텍스트 지시 편집과 구조 조건 이미지 생성에 작업별 접두사를 붙였다. 편집 예시에서는 원본 이미지 조건에 CFG 1.5, 변경 지시에 CFG 7.5를 따로 적용했다. 자세 조건 생성 예시에서는 CFG를 3으로 두고 같은 OpenPose 입력에 서로 다른 텍스트를 제공했다. 생성 결과는 입력의 자세를 유지하면서 텍스트에 따라 장면이 달라졌다.

## 이미지에서 텍스트를 만들 때 갈리는 VizWiz와 OKVQA 성능

이미지 조건부 텍스트 생성 학습에는 MS-COCO, Flickr30k, Image Paragraph, Localized Narratives, VQA2, VizWiz, OKVQA, ScienceQA를 사용했다. 같은 과제에도 여러 지시문 형식을 두었다. 예를 들어 VQA2의 질문과 답은 답변 앞에 레이블을 붙이거나 줄을 바꾸는 식으로 배치했고, ScienceQA는 정답을 바로 내는 형식과 설명을 거쳐 정답을 내는 형식을 모두 사용했다.

표 2의 세 모델은 모두 0-shot으로 표기돼 있다. MS-COCO 캡션, VQA2, VizWiz, OKVQA, Image Paragraph는 CM3Leon의 SFT 과제에도 포함된다. CM3Leon이 사전학습에 사용한 Shutterstock 텍스트는 약 30억 토큰이며, 논문이 비교에 제시한 Flamingo와 OpenFlamingo의 텍스트 규모는 각각 1,000억, 400억 토큰이다.

| 모델 | MS-COCO CIDEr (test) | VQA2 정확도 (test-dev) | VizWiz 정확도 (test-dev) | OKVQA 정확도 (val) | Image Paragraph CIDEr (test) | VisDial NDCG (val) |
|---|---:|---:|---:|---:|---:|---:|
| OpenFlamingo-9B† | 65.5 | 43.5 | — | — | — | — |
| Flamingo-9B | 79.4 | 51.8 | 28.8 | 44.7 | — | 48.4 |
| SFT-CM3Leon-7B | 61.6 | 47.6 | **37.6** | 23.8 | 10.5 | 22.6 |

† OpenFlamingo의 MS-COCO와 VQA2 수치는 모두 검증 세트에서 보고됐다.

SFT-CM3Leon은 VizWiz에서 Flamingo-9B보다 높은 정확도를 기록했고, OKVQA와 VisDial에서는 Flamingo-9B가 더 높은 점수를 기록했다. 그림 7의 선택형 질문에서 CM3Leon은 정답인 ‘짠맛’을 골랐으며, 선택 근거를 설명하면서 그림 속 감자튀김을 프레첼로 잘못 지칭했다.

![선택형 질문에 대한 근거 설명과 거리 사진의 상세 묘사 예시](/assets/img/posts/scaling-autoregressive-multi-modal-models-pretra/figure7.jpg){: w="800" }
_그림 7. 위는 선택지와 그 근거를 생성한 응답이고, 아래는 거리 사진의 물체를 상세히 묘사한 응답이다._
