---
title: "Visual Autoregressive Modeling for Instruction-Guided Image Editing"
seo_title: "VAREdit 논문 리뷰: 시각 자기회귀 모델로 지시문 기반 이미지 편집"
date: 2026-11-25 18:28:15 +0900
permalink: /posts/visual-autoregressive-modeling-for-instruction-g/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-editing, visual-autoregressive, next-scale-prediction, attention]
description: "VAREdit은 원본 이미지와 편집 지시를 조건으로 타깃 잔차를 스케일별로 생성한다. 첫 자기 어텐션 층에서 원본 특징을 타깃 격자에 맞추는 SAR의 설계와 두 벤치마크의 편집 품질 및 추론 시간을 살펴본다."
related: [visual-autoregressive-modeling, instructpix2pix, binary-spherical-quantization]
paper:
  authors: "Qingyang Mao, Qi Cai, Yehao Li, Yingwei Pan, Mingyue Cheng, Ting Yao, Qi Liu, Tao Mei"
  venue: "ICLR 2026"
  presentation: "Poster"
  institutions: ["University of Science and Technology of China", "HiDream.ai"]
  notable_authors: ["Tao Mei"]
  arxiv: "https://arxiv.org/abs/2508.15772v1"
  code: "https://github.com/HiDream-ai/VAREdit"
---

## 토큰 단위 편집에서 스케일 단위 편집으로

기둥 위 시계만 지우라는 지시를 받았다면, 시계를 없애면서 기둥과 주변 배경을 보존해야 한다. [InstructPix2Pix](/posts/instructpix2pix/)는 원본과 타깃 이미지 표현을 채널 방향으로 이어 붙여 확산 모델(diffusion model)에 편집 조건을 준다. VAREdit의 저자들은 이미지 전반에 걸친 반복적 디노이징(denoising) 과정에서 변경이 요청 범위 밖으로 번질 수 있고, 반복 샘플링에도 시간이 든다고 지적한다. [EditAR](/posts/editar-unified-conditional-generation-with-autor/)은 타깃 토큰을 하나씩 예측하는 자기회귀(autoregressive, AR) 편집을 도입했다. 저자들은 EditAR의 기반 모델이 이미지의 공간 의존성을 다루는 데 한계가 있다고 본다.

[시각 자기회귀 모델링(visual autoregressive modeling, VAR)](/posts/visual-autoregressive-modeling/)의 다음 스케일 예측(next-scale prediction)은 한 스케일의 잔차 맵을 예측 단위로 삼는다. 후속 스케일은 앞에서 만든 표현을 바탕으로 해상도를 높이며 세부 정보를 채운다. VAREdit은 사전학습된 Infinity를 원본 이미지와 자연어 지시를 함께 받는 편집 모델로 미세조정한다. 거친 구조를 잡는 단계와 세부를 채우는 단계에 각각 어떤 원본 특징을 제공할지가 이 모델의 설계 문제다.

## 누적 잔차로 다음 격자의 입력 만들기

VAR의 이미지 인코더 $E$는 이미지 $I$를 연속 특징 $F=E(I)\in\mathbb{R}^{h\times w\times d}$로 바꾼다. $h,w$는 잠재 특징 격자의 높이와 너비이고, $d$는 특징 차원이다. 양자화기 $Q$는 이 특징을 $K$개의 이산 잔차 맵으로 분해한다. 스케일 $k$의 잔차 맵 $R_k$의 공간 크기는 $(h_k,w_k)$이며, $k$가 커질수록 격자가 미세해진다. 기본 VAR의 식 (1)은 전체 잔차 맵의 결합확률을 $k=1$부터 $K$까지 앞선 잔차 $R_{1:k-1}$에 조건을 둔 $R_k$의 확률을 곱해 구한다.

다음 잔차 $R_{k+1}$를 예측하려면 먼저 스케일 $k$까지의 잔차를 누적한다. 식 (2)의 $\mathrm{Lookup}$은 학습된 코드북 $C$에서 잔차 맵 $R_i$의 임베딩을 조회한다. $\mathrm{Up}$은 공간 크기가 다른 임베딩을 더할 수 있도록 각각을 공통 격자 $(h,w)$로 업샘플링한다.

$$
F_k=\sum_{i=1}^{k}\mathrm{Up}\!\left(\mathrm{Lookup}(R_i,C),(h,w)\right).
\tag{2}
$$

누적 특징 $F_k$를 다음 격자 $(h_{k+1},w_{k+1})$로 다운샘플링하면 다음 예측의 입력이 된다. 추론에서 마지막 스케일까지 예측하면 디코더 $D$가 최종 누적 특징을 이미지로 변환한다.

VAREdit은 스케일별 예측에 원본 이미지 $I^{(\mathrm{src})}$와 편집 지시 $t$를 함께 조건으로 넣는다. 식 (3)에서 현재 타깃 잔차 $R_k^{(\mathrm{tgt})}$는 이 두 조건과 앞선 타깃 잔차 $R_{1:k-1}^{(\mathrm{tgt})}$에 의존한다.

$$
p\!\left(R_{1:K}^{(\mathrm{tgt})}\mid I^{(\mathrm{src})},t\right)
=\prod_{k=1}^{K}p\!\left(R_k^{(\mathrm{tgt})}\mid R_{1:k-1}^{(\mathrm{tgt})},I^{(\mathrm{src})},t\right).
\tag{3}
$$

텍스트 인코더의 토큰 임베딩을 풀링한 표현이 첫 타깃 스케일의 입력이 된다. 토큰별 임베딩은 교차 어텐션(cross-attention)의 키와 값에도 쓰여 후속 스케일의 예측에 편집 지시를 전달한다. 학습에서는 앞선 스케일의 정답 잔차로 타깃 누적 특징을 만들고, 현재 스케일의 정답 잔차로 트랜스포머의 비트 단위 분류기(bitwise classifier)를 감독한다. 추론에서는 모델이 앞선 스케일에서 예측한 잔차를 누적해 다음 입력을 만든다.

## 첫 자기 어텐션에만 스케일을 맞춘 원본 참조

Full과 Finest는 식 (3)의 스케일별 확률 분해에서 원본 이미지가 제공하는 조건을 다르게 구성한다. 식 (4)의 Full은 각 타깃 스케일의 원본 조건으로 모든 원본 스케일의 특징 $F_{1:K}^{(\mathrm{src})}$을 사용한다. 모든 원본 토큰을 타깃 시퀀스 앞에 붙이면 각 타깃 스케일이 여러 원본 스케일을 참조할 수 있다. 밀집 자기 어텐션에서 토큰 쌍을 비교하는 비용은 시퀀스 길이의 제곱에 비례한다. 식 (5)의 Finest는 각 타깃 스케일의 원본 조건으로 최미세 특징 $F_K^{(\mathrm{src})}$만 사용한다. 이 특징의 토큰만 앞에 붙이면 시퀀스가 짧아지지만, 거친 타깃 격자의 구조를 예측할 때는 원본의 국소 세부 정보와 타깃의 스케일이 어긋난다.

저자들은 Full 조건으로 학습한 모델의 한 편집 예시에서 층별 어텐션을 비교했다. 첫 층의 타깃 토큰은 대응하는 원본 스케일과 그보다 거친 스케일을 넓게 참조했다. 깊은 층에서는 대각선 구조가 뚜렷했고, 저자들은 이를 공간적으로 가까운 토큰에 집중하는 패턴으로 해석했다. 이 관찰을 바탕으로 원본 조건을 층마다 다르게 주도록 설계했다.

![Full 조건 모델의 1·2·4·8·16·24·32층 자기 어텐션 히트맵](/assets/img/posts/visual-autoregressive-modeling-for-instruction-g/figure3.jpg){: w="800" }
_그림 3. Full 조건으로 학습한 모델의 한 편집 사례에서 기록한 층별 자기 어텐션 점수._

스케일 정렬 참조(Scale-Aligned Reference, SAR)는 첫 자기 어텐션 층에 쓸 원본 참조를 현재 타깃 격자 크기에 맞춰 만든다. 식 (6)의 $\mathrm{Down}$은 원본의 최미세 특징을 공간 크기 $(h_k,w_k)$로 다운샘플링하며, $F_k^{(\mathrm{ref})}$는 타깃 스케일 $k$가 참조할 원본 특징이다.

$$
F_k^{(\mathrm{ref})}=\mathrm{Down}\!\left(F_K^{(\mathrm{src})},(h_k,w_k)\right).
\tag{6}
$$

첫 층은 현재 타깃 스케일에서 쿼리를 만든다. 그 쿼리로 스케일을 맞춘 원본 참조와 타깃의 인과적 문맥에서 얻은 키·값에 어텐션을 적용한다. 후속 자기 어텐션 층은 원본 조건으로 최미세 특징을 사용한다. 이렇게 하면 거친 타깃 격자에 맞는 원본 정보를 첫 층에서 제공하면서 후속 층의 원본 시퀀스를 짧게 유지할 수 있다.

## Infinity의 토큰 격자와 원본 좌표 오프셋

VAREdit은 Infinity의 2.2B·8.4B 체크포인트를 각각 전체 미세조정한다. 사전학습된 다중 스케일 토크나이저(tokenizer)는 [이진 구면 양자화(binary spherical quantization)](/posts/binary-spherical-quantization/)를 사용한다. 논문이 보고한 코드북 차원은 2.2B에서 32, 8.4B에서 56이다. $256\times256$ 학습의 7개 격자는 식 (9)의 $(1,1)$, $(2,2)$, $(4,4)$, $(6,6)$, $(8,8)$, $(12,12)$, $(16,16)$이다. $512\times512$ 학습에서는 $(20,20)$, $(24,24)$, $(32,32)$를 더해 10개 스케일을 사용한다.

원본과 타깃 토큰을 구분하기 위해 2차원 회전 위치 임베딩(2D rotary position embedding, 2D-RoPE)의 좌표에 차이를 둔다. 스케일 $k$의 격자 위치 $(i,j)$에 있는 타깃 토큰은 식 (10)의 좌표를 쓴다. 격자 축별 비율에 내림을 먼저 적용한 뒤 위치 인덱스를 곱한다.

$$
(x,y)=\left(i\left\lfloor h/h_k\right\rfloor,\ j\left\lfloor w/w_k\right\rfloor\right).
\tag{10}
$$

원본 토큰의 좌표에는 식 (11)처럼 두 축에 각각 64를 더한다. 사전학습된 스케일 위치 임베딩은 서로 다른 스케일을 구분하는 데 함께 쓰인다.

$$
(x,y)=\left(i\left\lfloor h/h_k\right\rfloor+64,\ j\left\lfloor w/w_k\right\rfloor+64\right).
\tag{11}
$$

학습 데이터는 SEED-Data-Edit과 ImgEdit에서 모은 392만 개 편집 쌍이다. 저자들은 SEED-Data-Edit의 단일 턴 샘플을 모으고 다중 턴 대화도 단일 턴 편집 쌍으로 나눴다. Kimi-VL-A3B-Thinking으로 지시와 실제 변화의 일치 여부, 이미지 흐림과 비정상적 왜곡을 판정해 SEED-Data-Edit에서 약 100만 개를 제외했다. ImgEdit에서는 단일 턴 샘플을 추가했다.

| 모델과 학습 단계 | 이미지 해상도 | 반복 횟수 | 배치 크기 | 학습률 |
| --- | --- | ---: | ---: | ---: |
| 2.2B 초기 학습 | $256\times256$ | 8,000 | 1,536 | $6\times10^{-5}$ |
| 2.2B 후속 미세조정 | $512\times512$ | 7,000 | 960 | $1.875\times10^{-5}$ |
| 8.4B 학습 | $512\times512$ | 26,000 | 1,536 | $6\times10^{-5}$ |

추론에는 분류기 없는 가이던스(classifier-free guidance, CFG) 강도 $\eta=4$와 로짓 온도(logits temperature) $\tau=0.5$를 사용한다.

## GPT-Balance로 지시 수행과 원본 보존을 함께 평가하기

평가에는 8개 편집 유형의 3,589개 샘플을 담은 EMU-Edit과 10개 유형의 700개 샘플을 담은 PIE-Bench를 사용한다. EMU-Edit의 CLIP 지표는 결과와 캡션의 유사도(Out.)와 이미지·텍스트 변화 방향의 유사도(Dir.)를 측정한다. PIE-Bench는 전체 이미지(Whole)와 편집 영역(Edit)의 유사도를 각각 측정한다. 저자들은 이러한 유사도만으로는 지시를 일부 빠뜨렸거나 다른 영역까지 수정한 결과를 구별하기 어렵다고 보고, OmniEdit의 GPT-4o 평가 절차를 추가했다.

GPT-Success(Suc.)는 지시가 얼마나 잘 수행됐는지, GPT-Overedit(Over.)는 변경할 필요가 없는 내용이 얼마나 잘 보존됐는지 평가한다. 두 점수 모두 0~10점이며 높을수록 좋다. 평가 샘플 $e$의 두 점수를 각각 $S(e)$와 $O(e)$로 쓰면, 식 (8)의 GPT-Balance(Bal.)는 두 점수의 조화평균이다.

$$
\mathrm{GPT\text{-}Bal.}(e)=\frac{2S(e)O(e)}{S(e)+O(e)}.
\tag{8}
$$

논문은 어느 한 점수라도 0이면 Bal.을 0으로 처리한다. 원본을 그대로 출력해 높은 보존 점수를 받아도 지시 수행이 0점이면 종합 점수는 0점이다. 데이터셋 점수는 지표마다 샘플별 점수를 산술평균해 구한다. 따라서 표에 적힌 평균 Suc.와 평균 Over.의 조화평균은 보고된 Bal.과 다를 수 있다.

## EMU-Edit와 PIE-Bench의 편집 점수와 지연 시간

저자들은 비교 모델의 공식 공개 코드와 기본 설정을 사용했으며, UltraEdit은 공개된 SD v3 변형을 사용했다. 표 1에서 Out.·Dir.·Whole·Edit는 CLIP 지표이고, Suc.·Over.·Bal.은 GPT 지표다.

| 모델 | 파라미터 | EMU Out. | EMU Dir. | EMU Suc. | EMU Over. | EMU Bal. | PIE Whole | PIE Edit | PIE Suc. | PIE Over. | PIE Bal. | 시간(초) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| InstructPix2Pix | 1.1B | 0.268 | 0.083 | 3.358 | 6.299 | 2.923 | 0.236 | 0.217 | 4.794 | 6.534 | 4.034 | 3.5 |
| UltraEdit | 7.7B | **0.278** | 0.095 | 4.881 | 7.704 | 4.541 | 0.247 | 0.220 | 5.831 | 8.350 | 5.580 | 2.6 |
| OmniGen | 3.8B | 0.274 | 0.082 | 4.728 | **8.829** | 4.674 | 0.240 | 0.212 | 3.444 | **9.014** | 3.492 | 16.5 |
| AnySD | 2.9B | 0.268 | 0.059 | 3.098 | 8.590 | 3.129 | 0.227 | 0.206 | 3.456 | 7.806 | 3.326 | 3.4 |
| EditAR | 0.8B | 0.273 | 0.064 | 3.582 | 7.260 | 3.305 | 0.242 | 0.216 | 5.070 | 8.116 | 4.707 | 45.5 |
| ACE++ | 16.9B | 0.258 | 0.058 | 2.375 | 5.979 | 2.076 | 0.234 | 0.205 | 2.743 | 8.093 | 2.574 | 5.7 |
| ICEdit | 17.0B | 0.271 | 0.095 | 5.027 | 7.591 | 4.785 | 0.234 | 0.215 | 5.321 | 7.593 | 4.933 | 8.4 |
| VAREdit ($256\times256$) | 2.2B | 0.268 | 0.091 | 6.072 | 7.058 | 5.565 | 0.256 | 0.224 | 7.234 | 7.804 | 6.684 | 0.5 |
| VAREdit ($512\times512$) | 2.2B | 0.271 | 0.099 | 6.210 | 7.055 | 5.662 | **0.260** | **0.225** | 7.530 | 8.083 | 6.996 | 0.7 |
| VAREdit ($512\times512$) | 8.4B | 0.276 | **0.115** | **7.512** | 7.519 | **6.773** | 0.255 | 0.224 | **8.156** | 7.490 | **7.298** | 1.2 |

VAREdit-8.4B의 GPT-Balance는 EMU-Edit에서 ICEdit보다 41.5%, PIE-Bench에서 UltraEdit보다 30.8% 높았다. 두 비교에서 8.4B의 지시 수행 점수는 더 높았고 보존 점수는 더 낮았다. OmniGen은 두 벤치마크에서 보존 점수가 가장 높았고, 지시 수행 점수는 VAREdit의 모든 행보다 낮았다. CLIP 지표에서는 UltraEdit이 EMU-Edit의 Out.에서, $512\times512$ VAREdit-2.2B가 PIE-Bench의 Whole과 Edit에서 가장 높은 점수를 받았다.

$512\times512$ 편집에서 8.4B는 한 장에 1.2초가 걸렸다. 논문이 보고한 UltraEdit과 ICEdit의 시간은 각각 이 값의 약 2.2배와 7배였다. 저자들은 이러한 시간 차이를 스케일마다 한 번씩 예측하는 생성 과정과 연결한다.

원문 그림 5의 시계 제거 예시에서 InstructPix2Pix는 바닥 색까지 바꿨고 ICEdit은 기둥을 제거했다. EditAR은 시계를 그대로 남겼고, VAREdit-8.4B는 기둥을 보존하면서 시계를 지웠다. 이 예시의 Suc./Over./Bal.은 EditAR이 0/10/0, VAREdit-8.4B가 10/10/10이었다.

## 256×256에서 비교한 Full·Finest·SAR

표 2는 $256\times256$ 해상도의 2.2B 모델에서 원본 조건을 바꾼 비교 실험(ablation)이다.

| 데이터셋 | 원본 조건 | GPT-Suc. | GPT-Over. | GPT-Bal. |
| --- | --- | ---: | ---: | ---: |
| EMU-Edit | Full | 5.775 | 5.892 | 4.967 |
| EMU-Edit | Finest | 5.819 | 6.480 | 5.248 |
| EMU-Edit | SAR | **6.072** | **7.058** | **5.565** |
| PIE-Bench | Full | 7.184 | 7.170 | 6.423 |
| PIE-Bench | Finest | **7.291** | 7.501 | 6.588 |
| PIE-Bench | SAR | 7.234 | **7.804** | **6.684** |

Full은 두 데이터셋에서 보존 점수와 종합 점수가 가장 낮았다. 그림 6에 표시된 편집 시간은 Full이 0.8초로, 각각 0.5초인 Finest와 SAR보다 60% 길었다. 저자들은 Full의 편집 시간이 더 긴 이유로 원본 토큰 시퀀스의 길이를 든다. PIE-Bench에서 Finest에 SAR을 적용하면 지시 수행 점수는 7.291에서 7.234로 내려가고, 보존 점수는 7.501에서 7.804로 올라 종합 점수가 개선됐다.

그림 6의 장미 색 변경 예시에서 Suc./Over./Bal.은 Full과 Finest가 각각 10/9/9.47, SAR이 10/10/10이었다. 스테인드글라스 스타일 예시에서 Full과 Finest의 결과에는 원본 인물의 회화적 표현이 남아 있고, SAR의 결과에서는 인물까지 유리 조각으로 표현된다.

## 8.4B에서 개선된 텍스트 편집과 남은 전역 편집 격차

저자들은 2.2B에서 전역 편집과 이미지 속 텍스트 편집이 특히 어렵다고 지적한다. EMU-Edit의 텍스트 유형에서 2.2B에서 8.4B로 바뀌면 GPT-Success는 2.708에서 6.275로, GPT-Balance는 2.887에서 6.234로 오른다. 전역 편집의 GPT-Balance도 4.279에서 4.766으로 올랐으며, UltraEdit은 같은 유형에서 6.020을 기록했다. PIE-Bench의 스타일 유형에서 8.4B는 2.2B보다 높은 지시 수행 점수를 받았고, 종합 점수는 7.348에서 7.191로 낮아졌다.

크기별 결과에는 파라미터 수와 학습 일정의 차이가 함께 반영돼 있다. 벤치마크는 개별 지시마다 원본과 결과 한 쌍을 평가한다. 같은 이미지에 여러 차례 편집을 누적했을 때 앞서 바꾼 부분을 얼마나 보존하는지는 별도의 평가가 필요한 문제다.
