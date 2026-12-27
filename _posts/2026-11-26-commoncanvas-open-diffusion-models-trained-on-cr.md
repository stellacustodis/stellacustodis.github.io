---
title: "CommonCanvas: Open Diffusion Models Trained on Creative-Commons Images"
seo_title: "CommonCanvas 논문 리뷰: CC 라이선스 이미지로 학습한 확산 모델"
date: 2026-11-26 03:50:22 +0900
permalink: /posts/commoncanvas-open-diffusion-models-trained-on-cr/
categories:
  - AI
  - Paper Review
tags: [paper-review, latent-diffusion, synthetic-captions, creative-commons, training-efficiency]
description: "CommonCanvas는 크리에이티브 커먼즈 이미지에 BLIP-2 합성 캡션을 붙여 학습한 잠재 확산 모델이다. 논문은 학습 데이터의 규모와 캡션에 따른 평가 결과를 살피고, 더 큰 U-Net을 쓴 모델을 Stable Diffusion 2와 쌍대 선호도 평가에서 비교한다."
related: [ldm]
paper:
  authors: "Aaron Gokaslan, A. Feder Cooper, Jasmine Collins, Landan Seguin, Austin Jacobson, Mihir Patel, Jonathan Frankle, Cory Stephenson, Volodymyr Kuleshov"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Cornell University", "The GenLaw Center", "Mosaic Research Databricks"]
  code: "https://github.com/mosaicml/diffusion/blob/main/assets/common-canvas.md"
---

## Flickr 원본에서 다시 구성한 CommonCatalog

텍스트-이미지 생성(text-to-image, T2I) 모델을 크리에이티브 커먼즈(Creative Commons, CC) 이미지로 학습하려면 두 가지 문제가 생긴다. 출처와 이용 조건을 확인할 수 있는 고해상도 이미지가 상대적으로 적고, 수집한 이미지에도 장면을 묘사하는 캡션이 드물다. CommonCanvas 연구는 약 6,700만 장 규모의 CommonCatalog에 BLIP-2로 합성한 캡션을 붙이고, 이 데이터로 학습한 잠재 확산 모델(latent diffusion model, [LDM](/posts/ldm/))을 Stable Diffusion 2(SD2)와 비교한다.

논문에서 다룬 LAION 데이터셋은 이미지 URL과 대체 텍스트(alt text)를 묶어 제공하는 형태다. 데이터셋의 배포 라이선스와 URL이 가리키는 개별 이미지의 이용 조건은 각각 확인해야 한다. 같은 데이터셋을 다시 구성할 때도 링크 소실(link rot)로 원래 샘플을 받지 못할 수 있다. CommonCatalog는 출처와 이용 조건을 확인한 이미지 자체를 보관하고 배포하는 방식으로 이 문제에 접근한다.

저자들은 YFCC100M 메타데이터에 있는 Flickr ID로 고해상도 이미지를 다시 수집하고, 변경금지(NoDerivatives, ND) 조건이 붙은 이미지를 학습 데이터에서 제외했다. CommonCatalog-C에는 상업적 이용을 허용하는 이미지가 들어간다. CommonCatalog-NC는 C 전체에 비상업적 이용으로 제한된 이미지를 더한 집합이다. 두 집합의 이미지는 출처를 표시하고 각 라이선스의 조건을 지키는 범위에서 이용하고 변형할 수 있다.

| 데이터셋 | 이미지 수 | 대체 텍스트가 있는 이미지 비율 |
| --- | ---: | ---: |
| CommonCatalog-C | 26,232,417 | 30.76% |
| CommonCatalog-NC | 67,015,331 | 31.22% |

_CommonCatalog의 이미지 수와 대체 텍스트 보유율 (원문 그림 4)._

대체 텍스트가 있어도 이미지의 제목이나 URL만 담은 경우가 있어, 그대로는 장면을 설명하는 캡션을 확보하기 어렵다. 논문은 두 데이터셋의 이미지·합성 캡션·데이터 카드와 함께 학습된 CommonCanvas 모델과 코드를 공개 대상으로 제시한다. 학습에서 제외한 ND 이미지의 합성 캡션은 별도 평가 자료로 제공한다. [CommonCanvas 공개 자료](https://github.com/mosaicml/diffusion/blob/main/assets/common-canvas.md)

## BLIP-2로 생성한 캡션과 CC 이미지의 학습 쌍

BLIP-2의 고정된 시각 인코더가 이미지 임베딩을 만들면, 학습된 트랜스포머가 이를 언어 모델에 전달할 프롬프트로 변환한다. 고정된 대규모 언어 모델(large language model, LLM)은 이 프롬프트에서 짧은 캡션을 생성한다. CommonCanvas는 그 캡션을 원래 CC 이미지에 붙인 쌍으로 학습한다.

논문은 이런 전이학습(transfer learning)을 *telephoning*이라 부른다. 그림 3에서 스누피 이미지는 검은 귀를 가진 흑백 만화 개라는 설명으로 바뀐다. 캡션에는 색과 귀 같은 특징만 남는다. CommonCanvas에 같은 캡션을 입력하면, 그 특징을 반영한 다른 개 이미지가 나온다.

![CC 이미지와 BLIP-2 합성 캡션으로 CommonCanvas의 학습 쌍을 구성하는 과정](/assets/img/posts/commoncanvas-open-diffusion-models-trained-on-cr/figure3.png){: w="700" }
_그림 3. BLIP-2가 생성한 캡션을 원래 이미지와 짝지어 학습에 사용하고, 같은 캡션을 CommonCanvas의 생성 프롬프트로 사용한 예시._

기존 캡션을 더 자세하게 쓰거나 품질이 낮은 캡션을 교체하는 선행 연구에서도 생성 모델을 데이터 준비에 썼다. CommonCatalog는 캡션이 드문 이미지 집합에 이 방식을 적용한다. 논문이 인용한 선행 연구에서는 BLIP-2 캡션이 CLIP-Score를 높이는 동시에 캡션의 다양성을 줄였다. 합성 캡션을 쓸 때는 이미지와의 정렬뿐 아니라 학습에 쓰이는 표현의 다양성도 고려해야 한다.

저자들은 캡션 생성 비용을 줄이기 위해 이미지를 중앙에서 잘라 최대 512×512 픽셀로 조정했다. 캡션 생성에 약 1,120 A100 GPU·시간이 들었고, CommonCanvas 학습에는 고해상도 이미지를 사용했다. CC 조건은 CommonCanvas의 학습 이미지에 적용된다. 캡션을 만든 BLIP-2는 LAION-400M으로 사전학습됐고, SD2와의 비교를 위해 채택한 OpenCLIP 텍스트 인코더도 LAION 캡션으로 학습됐다.

## 잠재 표현 사전 계산과 샤딩으로 줄인 SD2 학습 비용

저자들은 데이터 규모를 바꿔 SD2를 여러 번 학습하기 위해 먼저 학습 파이프라인을 최적화했다. 변분 오토인코더(variational autoencoder, [VAE](/posts/auto-encoding-variational-bayes/))가 만든 이미지 잠재 표현과 텍스트 인코더 출력을 전체 학습 데이터셋에 대해 미리 계산해 인코더 실행 비용을 학습 전 단계로 옮겼다. 논문에서는 사전 계산의 이득이 저해상도에서 가장 컸다. 학습 중에 계산할 출력을 저장값으로 대체하려면 사전 계산에도 같은 인코더와 입력 전처리 조건을 적용해야 한다.

플래시 어텐션([FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/))은 xFormers로 적용했고, 그룹 정규화(GroupNorm)와 층 정규화(LayerNorm)는 `float16`으로 계산했다. 메모리 사용량을 줄여 더 큰 마이크로배치(microbatch)를 사용할 수 있었고, 그림 6의 누적 비교에는 마이크로배치 크기를 4에서 8로, 이후 16으로 늘린 단계가 포함된다. 완전 샤딩 데이터 병렬화(fully sharded data parallelism, FSDP)는 특히 규모가 큰 실행에서 이득을 보였다. §5.1에 기술된 학습에서는 가중치의 지수이동평균(exponential moving average, EMA)을 마지막 3.5% 구간에만 유지했다. 저자들은 자체 SD2 기준 구현 대비 A100 사용 시간 기준으로 2.71배의 속도 향상을 보고한다.

![A100 128개에서 측정한 SD2 파이프라인의 최적화 단계별 처리량](/assets/img/posts/commoncanvas-open-diffusion-models-trained-on-cr/figure6.png){: w="700" }
_그림 6. A100 128개에서 측정한 누적 처리량 비교. 마지막 `+no EMA` 조건과 기준 막대 사이의 증가 폭은 2.71배로 표시된다._

## LAION을 1천만 장으로 줄였을 때의 MS COCO 결과

LAION-2B는 약 20억 장 규모로 소개되며, 저자들이 링크를 통해 실제로 확보한 이미지는 약 11억 장이었다. 저자들은 확보한 데이터 전체와 무작위로 뽑은 9천만, 1천만, 100만 장 규모의 부분집합으로 SD2를 학습했다. MS COCO의 FID와 KID에서 1천만 장과 9천만 장 모델은 전체 데이터로 학습한 모델과 비슷했고, 100만 장 규모에서는 성능 저하가 나타났다. 저자들은 SD2의 모델 용량이 데이터 확대의 이득을 제한했을 가능성을 제시한다.

그림 7은 MS COCO 표본 3만 개에서 텍스트 가이던스 강도를 1부터 8까지 바꾼 비교다. 값이 클수록 생성 과정에서 텍스트 조건을 더 강하게 반영한다. FID·KID·CLIP-FID는 값이 낮을수록 생성 이미지의 분포가 참조 이미지의 분포에 가깝다고 해석하며, CLIP-Score는 높을수록 이미지와 텍스트가 잘 맞는다고 본다. 원래 캡션으로 학습한 1천만 장과 9천만 장 모델의 FID·KID 곡선은 비슷한 경향을 보였다. 1천만 장에 BLIP-2 캡션을 다시 붙인 조건은 원래 캡션을 쓴 1천만 장 조건과 FID·KID가 비슷했고, CLIP-FID에서는 소폭 개선을 보였다.

![MS COCO에서 가이던스 강도를 바꿔 얻은 CLIP-Score와 FID·KID·CLIP-FID의 관계](/assets/img/posts/commoncanvas-open-diffusion-models-trained-on-cr/figure7.png){: w="800" }
_그림 7. 원래 캡션을 사용한 1천만·9천만 장 조건과 BLIP-2로 재캡션한 1천만 장 조건의 비교._

## MS COCO와 Conceptual Captions의 재캡션 평가

그림 8에는 원래 캡션을 사용한 LAION 9천만 장 조건과 BLIP-2로 재캡션한 LAION 9천만 장 조건이 포함된다. 사람이 작성한 MS COCO 캡션으로 평가했을 때는 재캡션 조건의 CLIP-FID가 원래 캡션 조건과 비슷했다. 웹에서 수집한 Conceptual Captions로 평가했을 때는 재캡션 조건의 CLIP-FID가 높아졌다.

같은 그림에서 소형 모델인 CommonCanvas-S-C와 CommonCanvas-S-NC는 MS COCO에서 낮은 CLIP-FID를 보였고, Conceptual Captions의 사진·회화·인물·얼굴 범주에서는 원래 LAION 캡션으로 학습한 SD2 모델보다 CLIP-FID가 높았다. 저자들은 [CLIP](/posts/transferable-visual-models-from-natural-language/)이 LAION과 비슷한 문체의 텍스트로 학습돼 이 지표가 SD2 계열에 유리할 가능성을 제기한다.

![MS COCO와 Conceptual Captions의 범주별 CLIP-FID 비교](/assets/img/posts/commoncanvas-open-diffusion-models-trained-on-cr/figure8.png){: w="700" }
_그림 8. 256 해상도에서 평가 데이터셋과 범주별로 측정한 CLIP-FID. 범례에서 소형 CommonCanvas 모델의 학습 규모는 C가 30M, NC가 70M으로 반올림되어 있다._

## SDXL의 U-Net을 쓴 CommonCanvas-L-NC의 사람 평가

저자들은 LAION 부분집합과 재캡션 실험을 바탕으로 CommonCatalog에서도 SD2에 견줄 만한 모델을 학습할 수 있는지 살폈다. 소형 모델인 S-C와 S-NC는 각각 CommonCatalog-C와 NC로 학습했다. L-NC는 NC를 사용하면서 SD2의 U-Net을 더 큰 [SDXL](/posts/sdxl-improving-latent-diffusion-models-for-high/) U-Net 구조로 교체했다.

자동 지표가 사람의 선호를 얼마나 대변하는지에는 한계가 있어, 저자들은 쌍대 비교로 선호도를 직접 측정했다. 평가자에게 PartiPrompts에서 무작위로 뽑은 프롬프트와 기준 SD2 및 CommonCanvas 한 변형이 생성한 512×512 이미지 한 장씩을 보여 줬다. 두 이미지의 제시 순서도 무작위로 정했다.

CommonCanvas 이미지가 선택된 비율은 S-C가 37%, S-NC가 38%였다. L-NC와 SD2 사이에서는 통계적으로 유의한 선호도 차이가 검출되지 않았다. 논문은 평가 절차에서 비교군을 `public SD2`로, 소형 모델의 결과를 설명할 때는 `SD2-90M`으로 표기한다. 원문 그림 12의 캡션에는 기준 모델이 `SD2`로만 적혀 있어 비교군의 세부 버전은 확정하기 어렵다.

![PartiPrompts 쌍대 비교에서 CommonCanvas 세 변형의 사람 선호율](/assets/img/posts/commoncanvas-open-diffusion-models-trained-on-cr/figure12.png){: w="700" }
_그림 12. CommonCanvas 변형별 선택 비율. 0.5의 굵은 수평선은 두 모델의 이미지가 같은 비율로 선택되는 기준이다._

## 캐릭터·유명인 생성과 Flickr 이미지의 시의성

디즈니 캐릭터를 직접 지목한 원문 그림 2에서 CommonCanvas-S-C는 SD2보다 해당 캐릭터와 덜 닮은 이미지를 생성했다. 원문 그림 10의 CommonCanvas-S-NC 출력에도 엘사나 해리 포터를 연상시키는 특징이 일부 나타났다. 유명인 생성에서 S-NC는 SD2보다 특정 인물을 묘사하는 데 어려움을 보였고, 일부 인물의 특징은 생성했다. 이 비교는 제시된 프롬프트와 출력에 대한 정성적 관찰이다.

YFCC100M 이미지는 연구 시점에 약 10년이 지난 자료로, LAION-2B의 이미지보다 오래됐다. 저자들은 다른 출처의 CC 이미지로 CommonCatalog를 보강하고, 더 큰 모델과 LLaVA 같은 캡션 모델을 시험하는 방향을 제시한다.
