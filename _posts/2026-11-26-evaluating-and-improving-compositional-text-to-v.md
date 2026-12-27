---
title: "Evaluating and Improving Compositional Text-to-Visual Generation"
seo_title: "GenAI-Bench 논문 리뷰: 텍스트-이미지·영상 정합성 평가와 VQAScore"
date: 2026-11-26 05:24:08 +0900
permalink: /posts/evaluating-and-improving-compositional-text-to-v/
categories:
  - AI
  - Paper Review
tags: [paper-review, compositional-generation, text-to-image, text-to-video, evaluation, vqa]
description: "GenAI-Bench의 사람 평점을 바탕으로 이미지·영상의 프롬프트 정합성 지표를 비교한다. VQAScore로 DALL-E 3와 SD-XL의 이미지 후보를 재순위화했을 때의 개선 폭과 실패 사례를 살펴본다."
related: [aligning-text-to-image-in-diffusion-models-is, adapting-diffusion-models-for-improved-prompt-co]
paper:
  authors: "Baiqi Li, Zhiqiu Lin, Deepak Pathak, Jiayao Li, Yixin Fei, Kewen Wu, Xide Xia, Pengchuan Zhang, Graham Neubig, Deva Ramanan"
  venue: "CVPR 2024 Workshop"
  institutions: ["Carnegie Mellon University", "Meta"]
  notable_authors: ["Deva Ramanan"]
---

## 파란 호수 위를 날아가는 갈매기에서 무엇을 세는가

사진처럼 자연스러운 이미지도 프롬프트가 요구한 물체의 개수나 관계를 틀릴 수 있다. 이 논문은 GenAI-Bench에서 이미지·영상 생성 모델이 여러 조건을 담은 프롬프트를 얼마나 잘 따르는지 사람 평점으로 측정하고, 어떤 자동 지표가 그 판단에 가장 가까운지 비교한다. 이어 시각 질의응답 모델의 긍정 응답 확률을 점수로 써서 DALL-E 3와 SD-XL이 생성한 여러 이미지 중 프롬프트에 더 잘 맞는 후보를 고른다.

“파란 호수 위를 날아가는 흰 갈매기 세 마리”라는 프롬프트에서 세어야 하는 것은 흰색이면서 파란 호수 위를 날고 있는 갈매기다. 개수 조건은 이렇게 속성과 관계가 결합된 대상에 적용될 수 있다.

COCO 캡션을 활용한 초기 벤치마크는 주로 단순한 객체·속성·장면을 다뤘다. DrawBench, PartiPrompt, T2I-CompBench는 속성과 객체의 결합, 객체 간 관계에 초점을 맞췄다. GenAI-Bench는 장면·속성·공간 관계·동작 관계·부분 관계를 기본 조건으로 두고, 개수·비교·구별·부정·보편 조건을 더한 프롬프트도 평가한다.

![GenAI-Bench의 기본 및 고급 조합 조건 예시](/assets/img/posts/evaluating-and-improving-compositional-text-to-v/figure1.jpg){: w="800" }
_그림 1. 프롬프트에 햇빛이 드는 장면, 숟가락과 포크의 색, 갈매기 수 등을 구체적으로 지정하는 예._

GenAI-Bench는 텍스트로 이미지를 생성하는 도구를 일상적으로 사용하는 디자이너에게서 프롬프트 1,600개를 수집했다. 디자이너는 프롬프트 변형을 구상하고 문법을 교정하는 데 ChatGPT도 사용했다. 약 절반은 기본 조건만 담고, 나머지는 기본 조건과 고급 조건을 함께 담는다. 프롬프트마다 평가 대상인 조건을 모두 태그로 붙였으며, 사람이 검증한 태그는 5,000개를 넘는다. 여러 조건을 한 문장에 담아도 어느 조건에서 모델이 자주 어긋나는지 태그별로 살필 수 있다.

원논문 표 1에서 발췌한 아래 벤치마크는 모두 장면·속성·관계를 다룬다. GenAI-Bench는 비교·구별·보편 조건을 포함하며, 이미지와 영상 양쪽에 사람 평가를 제공한다.

| 벤치마크 | 다루는 고급 조건 | 프롬프트 태그 | 사람 평가 주석 범위 |
|---|---|---|---|
| PartiPrompt | 개수, 부정 | 2개 | 없음 |
| TIFAv1 | 개수 | 평가 조건 전체 | 이미지 |
| T2I-CompBench | 개수 | 1개 | 미공개 |
| EvalCrafter | 개수 | 없음 | 영상 |
| GenAI-Bench | 개수, 부정, 보편, 비교, 구별 | 평가 조건 전체 | 이미지·영상 |

## 고급 프롬프트에서 낮아진 사람 평점

사람 평가는 이미지 모델 6종과 영상 모델 4종을 대상으로 했다. 이미지 모델은 SD v2.1, SD-XL, SD-XL Turbo, DeepFloyd-IF, Midjourney v6, DALL-E 3이며, 영상 모델은 ModelScope, Floor33, Pika v1, Gen2다. 평가자 3명이 생성 결과와 프롬프트 사이의 정합성을 1~5점 리커트 척도(Likert scale)로 평가해 총 38,400건의 평점을 남겼다. 1점은 전혀 일치하지 않는 결과, 2점은 큰 불일치가 있는 결과, 3점과 4점은 작은 불일치가 각각 여러 곳과 몇 곳 있는 결과, 5점은 정확히 일치하는 결과다. 평가자 간 일치도를 나타내는 크리펜도르프 알파(Krippendorff’s alpha)는 이미지에서 0.72, 영상에서 0.70이었다.

원논문 그림 3에서 평가 대상 모델 10종 모두 고급 프롬프트의 평균 평점이 기본 프롬프트보다 낮았다. 이미지 모델 중 전체 평균이 가장 높았던 DALL-E 3도 기본 프롬프트에서는 4.3점, 고급 프롬프트에서는 3.4점을 받았다. 텍스트 임베딩이나 캡션 설계가 다른 DeepFloyd-IF와 DALL-E 3는 SD-XL보다 전체 평균이 높았다. 저자들은 평가 대상에서 비공개 모델이 공개 모델보다, 이미지 모델이 영상 모델보다 높은 평점을 받는 경향을 보고했다.

![이미지와 영상 모델의 기본, 고급, 전체 프롬프트에 대한 평균 사람 평점](/assets/img/posts/evaluating-and-improving-compositional-text-to-v/figure3-human-ratings.png){: w="800" }
_그림 3. GenAI-Bench에서 사람이 매긴 프롬프트 정합성 평균 평점. 위는 이미지 모델, 아래는 영상 모델이다._

## 프롬프트 전체를 묻는 질문과 ‘Yes’의 확률

CLIPScore는 이미지 임베딩과 텍스트 임베딩의 코사인 유사도로 정합성을 측정한다. 논문이 지적하는 약점은 개체와 속성에 해당하는 단어가 모두 들어 있어도, 어떤 속성이 어느 개체에 붙고 개체끼리 어떤 관계를 맺는지 점수에 안정적으로 반영하기 어렵다는 점이다. PickScore와 ImageReward는 사람의 피드백으로 평가 모델을 학습시키는 계열이다. Davidsonian Scene Graph는 프롬프트를 여러 질의응답 쌍으로 분해한 뒤 시각 질의응답(visual question answering, VQA) 모델의 답이 맞는 비율을 집계한다. 이 방식에서는 복합 조건을 질문에 얼마나 잘 옮겼는지도 평가 결과에 영향을 준다.

VQAScore는 프롬프트 전체를 한 질문에 넣는다. 식 (1)에서 $\mathtt{image}$는 평가할 이미지이고, $\mathtt{question}$은 `Does this figure show ‘{text}’? Please answer yes or no.`의 `{text}`에 프롬프트를 넣은 질문이다. 점수는 이미지와 질문이 주어졌을 때 VQA 모델이 “Yes”라고 답할 조건부 확률이다.

$$
P(\text{“Yes”}\mid \mathtt{image}, \mathtt{question})
\tag{1}
$$

같은 질문에 두 이미지 모두 “Yes”라는 답을 얻더라도 그 확률이 다르면 두 후보의 순위를 정할 수 있다. 논문은 공개 VQA 데이터 66만 5천 건으로 학습된 CLIP-FlanT5를 사용한다. 이 모델의 양방향 인코더에서는 이미지와 질문의 임베딩이 어텐션(attention)으로 서로를 참조한다.

영상 점수는 같은 질문으로 전체 프레임을 각각 평가한 뒤 평균을 낸다. 영상 $v$의 프레임이 $I_1,\ldots,I_T$이고 $q$가 영상 전체에 적용할 질문이라면, 식 (1)과 논문의 평균 규칙을 풀어쓴 계산은 다음과 같다.

$$
S(v,q)=\frac{1}{T}\sum_{t=1}^{T}P(\text{“Yes”}\mid I_t,q)
$$

$T$는 프레임 수이며 각 프레임은 같은 가중치를 받는다. 같은 프레임을 재배열해도 합이 같으므로, 이 점수는 프레임의 순서에만 차이가 있는 두 영상에서 같은 값을 낸다.

## 사람 평점의 순서와 동점을 얼마나 재현하는가

논문은 피어슨(Pearson) 선형 상관과 켄달(Kendall) 순위 상관에 더해 쌍별 정확도(pairwise accuracy)를 보고한다. 데이터셋의 두 항목에 대해 자동 점수와 사람 평점이 같은 순서를 매겼거나 양쪽 모두 동점으로 판단한 쌍의 비율이다. 1~5점 척도에서는 동점이 흔하므로, 저자들은 지표별로 동점을 판정할 점수 차이의 임계값을 보정했다.

원논문 표 2에서 쌍별 정확도는 백분율이며, 아래 Pearson과 Kendall 열은 원표의 수치 표기를 따른다. VQAScore는 이미지와 영상에서 세 지표 모두 가장 높았다. 이미지에서는 PickScore가, 영상에서는 ImageReward가 세 지표 모두 차순위였다. 같은 CLIP-FlanT5를 사용한 질문 분해 방식인 VQ2와 Davidsonian도 비교에 포함됐다.

| 자동 지표 | 이미지 쌍별 정확도 (%) | 이미지 Pearson | 이미지 Kendall | 영상 쌍별 정확도 (%) | 영상 Pearson | 영상 Kendall |
|---|---:|---:|---:|---:|---:|---:|
| CLIPScore | 51.9 | 19.3 | 13.5 | 53.6 | 25.3 | 18.0 |
| BLIPv2Score | 55.1 | 25.0 | 20.7 | 54.6 | 25.3 | 20.1 |
| ImageReward | 57.4 | 36.3 | 25.2 | 60.0 | 42.9 | 31.4 |
| PickScore | 57.7 | 36.6 | 25.9 | 56.8 | 34.6 | 24.8 |
| HPSv2 | 50.1 | 15.1 | 10.3 | 50.6 | 17.5 | 12.1 |
| VQ2 | 52.5 | 16.2 | 14.8 | 52.8 | 18.0 | 15.5 |
| Davidsonian | 54.2 | 32.5 | 23.1 | 55.9 | 32.3 | 23.5 |
| **VQAScore** | **63.1** | **46.0** | **37.1** | **63.2** | **50.6** | **38.2** |

저자들은 TIFA160과 Winoground를 포함한 다른 정합성 벤치마크 7개에서도 VQAScore가 최고 성능을 기록했다고 보고한다.

## 후보 3장과 9장에서 달라진 재순위화 효과

같은 프롬프트로 생성한 이미지들도 세부 조건을 충족하는 정도가 다르다. 재순위화(reranking)에서는 생성이 끝난 뒤 별도의 VQA 평가 모델이 후보 선택을 맡는다. 따라서 이미지 생성 API만 제공되는 블랙박스 생성기에도 미세조정 없이 적용할 수 있다.

```text
같은 프롬프트로 후보 이미지 N장을 생성한다.
프롬프트 전체를 질문 템플릿의 {text}에 넣는다.
각 후보에 대해 식 (1)의 ‘Yes’ 확률을 구한다.
‘Yes’ 확률이 가장 높은 후보 한 장을 반환한다.
```

![DALL-E 3가 생성한 후보의 VQAScore, 사람 평점, CLIPScore 비교](/assets/img/posts/evaluating-and-improving-compositional-text-to-v/figure7.jpg){: w="800" }
_그림 7. 은색 숟가락이 금색 포크 왼쪽에 놓인 예시에서 VQAScore와 사람 평점은 같은 후보에 최고점을 줬다. CLIPScore의 표기값은 나머지 두 후보가 공동 최고였다._

재순위화 실험에서는 GenAI-Bench에서 프롬프트 800개를 무작위로 골랐다. DALL-E 3와 SD-XL이 각각 프롬프트마다 이미지 9장을 생성했고, 평가자 3명이 이미지 14,400장에 대해 43,200건의 정합성 평점을 남겼다. 아래는 원논문 표 3의 일부다. 각 칸의 화살표는 후보가 3장일 때와 9장일 때 선택된 이미지의 평균 사람 평점(1~5점)을 잇는다. Random은 무작위 선택이고, Human Oracle은 사람 평점이 가장 높은 후보를 고르는 참조 기준이다.

| 생성 모델 | 선택 기준 | 기본 3장 → 9장 | 고급 3장 → 9장 | 전체 3장 → 9장 |
|---|---|---:|---:|---:|
| DALL-E 3 | Random | 4.62 → 4.62 | 3.82 → 3.82 | 4.11 → 4.11 |
| DALL-E 3 | CLIPScore | 4.64 → 4.64 | 3.84 → 3.78 | 4.13 → 4.09 |
| DALL-E 3 | ImageReward | 4.66 → 4.60 | 3.88 → 3.90 | 4.16 → 4.15 |
| DALL-E 3 | PickScore | 4.68 → 4.71 | 3.87 → 3.87 | 4.16 → 4.17 |
| DALL-E 3 | Davidsonian | 4.67 → 4.71 | 3.88 → 3.89 | 4.16 → 4.18 |
| DALL-E 3 | VQAScore | 4.68 → 4.71 | 3.98 → 4.12 | 4.23 → 4.33 |
| DALL-E 3 | Human Oracle | 4.85 → 4.94 | 4.25 → 4.53 | 4.46 → 4.68 |
| SD-XL | Random | 4.05 → 4.05 | 3.17 → 3.17 | 3.48 → 3.48 |
| SD-XL | CLIPScore | 4.11 → 4.17 | 3.21 → 3.21 | 3.53 → 3.55 |
| SD-XL | ImageReward | 4.19 → 4.21 | 3.25 → 3.29 | 3.59 → 3.62 |
| SD-XL | PickScore | 4.18 → 4.24 | 3.28 → 3.31 | 3.60 → 3.64 |
| SD-XL | Davidsonian | 4.10 → 4.15 | 3.21 → 3.26 | 3.53 → 3.58 |
| SD-XL | VQAScore | 4.19 → 4.32 | 3.30 → 3.44 | 3.62 → 3.75 |
| SD-XL | Human Oracle | 4.41 → 4.62 | 3.53 → 3.84 | 3.84 → 4.12 |

고급 프롬프트에서 9장 중 VQAScore가 가장 높은 이미지를 고르면 무작위 선택보다 사람 평점이 DALL-E 3에서 0.30점, SD-XL에서 0.27점 올랐다. DALL-E 3의 같은 고급 프롬프트에서 CLIPScore로 고른 이미지의 평균 평점은 후보를 3장에서 9장으로 늘리자 3.84점에서 3.78점으로 떨어졌다. 9장 조건의 무작위 선택보다도 0.04점 낮았다. DALL-E 3의 기본 프롬프트에서는 후보 9장 조건에서 VQAScore, PickScore, Davidsonian이 표기값 4.71점으로 동률이었다.

후보를 매번 새로 생성하고 각각 한 번씩 채점한다면, 3장 대신 9장을 쓸 때 한 장을 반환하기 위해 생성하고 평가하는 이미지 수가 각각 세 배가 된다. 두 모델 모두 후보 9장에서도 Human Oracle의 평균 평점이 VQAScore보다 높았다. 저자들은 추론 효율을 높이는 후속 연구 방향으로 생성 모델 내부를 조정하는 화이트박스 미세조정을 제시한다.

## VQAScore가 놓치는 수량·세부 묘사·방향 기준

저자들은 VQAScore와 사람 평점이 어긋난 사례를 살펴 세 가지 실패 유형을 찾았다. 물체가 많으면 개수를 틀리고, 화면의 작은 영역을 차지하는 물체나 세부 묘사를 놓치며, 모호한 표현을 다르게 해석할 수 있다. 저자들은 신발 두 짝을 두 켤레로 읽거나 관찰자 기준의 왼쪽을 백조 기준의 왼쪽으로 읽는 경우를 모호성의 예로 든다.

![수량, 시각적 세부 묘사, 모호한 표현에서 사람 평가와 VQAScore가 다른 사례](/assets/img/posts/evaluating-and-improving-compositional-text-to-v/figure8.jpg){: w="700" }
_그림 8. 각 예시에서 사람은 두 이미지 중 첫 번째에 더 높은 평점을 줬고, VQAScore는 두 번째에 더 높은 점수를 줬다._

저자들은 이 불일치를 굿하트의 법칙(Goodhart’s law)과 연결한다. 자동 지표가 전체 항목에서 사람 평점의 순서를 잘 재현하더라도, 한 프롬프트의 후보 중 사람이 낮게 평가한 이미지에 최고점을 주면 재순위화는 그 이미지를 반환한다. 저자들은 더 높은 입력 해상도의 VQA 모델과 더 강한 언어 모델을 개선 방향으로 제시한다. 재순위화에서 측정한 이득은 두 이미지 생성기의 프롬프트 정합성에 해당한다. 독성, 편향, 미적 품질, 영상 움직임은 GenAI-Bench의 평가 범위 밖에 있다.
