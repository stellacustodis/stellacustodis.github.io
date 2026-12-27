---
title: "LLaMA: Open and Efficient Foundation Language Models"
seo_title: "LLaMA 논문 리뷰: 추론 효율을 노린 7B~65B 공개 언어 모델"
date: 2026-11-28 22:56:05 +0900
permalink: /posts/llama-open-and-efficient-foundation-language-mod/
categories:
  - AI
  - Paper Review
tags: [paper-review, language-model, transformer, scaling-laws, pretraining]
description: "LLaMA는 추론 예산을 고려해 7B–65B 모델을 1.0T–1.4T 토큰으로 사전학습했다. 데이터 배합과 학습 최적화를 살펴보고, 프롬프트와 채점 조건에 따라 모델 비교가 어떻게 달라지는지 분석한다."
related: [paper-review-transformer]
paper:
  authors: "Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothee Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, Aurelien Rodriguez, Armand Joulin, Edouard Grave, Guillaume Lample"
  venue: "arXiv 2023"
  institutions: ["Meta AI"]
  notable_authors: ["Naman Goyal", "Armand Joulin", "Edouard Grave", "Guillaume Lample"]
  arxiv: "https://arxiv.org/abs/2302.13971v1"
  code: "https://github.com/facebookresearch/llama"
---

## 추론 예산에서 출발한 7B–65B 모델 설계

Chinchilla의 스케일링 법칙은 고정된 학습 연산량에서 파라미터 수와 학습 토큰 수를 어떻게 배분할지 묻는다. LLaMA의 저자들은 여기에 서비스에서 반복해서 지불하는 추론 비용을 고려했다. 작은 모델을 더 많은 토큰으로 학습해 목표 성능에 도달한다면, 사전학습에 연산을 더 쓰는 대신 서빙에 필요한 모델 크기를 줄일 수 있다는 판단이다.

저자들은 공개적으로 접근 가능한 데이터로 7B부터 65B까지 네 가지 트랜스포머(Transformer)를 각각 1.0T~1.4T 토큰으로 사전학습했다. LLaMA-13B는 여러 평가에서 GPT-3 175B를 앞섰으며, 논문은 13B 모델이 V100 한 장에서 추론할 수 있다고 보고한다.

## 웹 크롤 데이터 82%와 위키백과·도서의 반복 샘플링

표 1의 샘플링 비율은 사전학습 중 각 출처에서 데이터를 뽑는 비중이다. 에폭 열은 1.4T 토큰을 학습할 때 출처별 데이터의 몇 회분을 사용하는지 나타낸다. 1.0T 학습에도 같은 샘플링 비율을 적용했다.

| 데이터 출처 | 샘플링 비율 | 1.4T 학습 시 에폭 | 디스크 크기 |
|---|---:|---:|---:|
| 영어 CommonCrawl | 67.0% | 1.10 | 3.3 TB |
| C4 | 15.0% | 1.06 | 783 GB |
| GitHub | 4.5% | 0.64 | 328 GB |
| Wikipedia | 4.5% | 2.45 | 83 GB |
| Gutenberg·Books3 | 4.5% | 2.23 | 85 GB |
| arXiv | 2.5% | 1.06 | 92 GB |
| Stack Exchange | 2.0% | 1.03 | 78 GB |

CommonCrawl과 C4는 샘플링의 82%를 차지한다. 영어 CommonCrawl에는 CCNet으로 줄 단위 중복 제거, 언어 식별, n-gram 언어 모델 기반 품질 필터링을 적용했다. 이어서 위키백과에서 출처로 인용된 웹페이지와 무작위로 뽑은 페이지를 구분하도록 학습한 분류기로 데이터를 한 번 더 걸렀다. C4도 중복 제거와 언어 식별을 거치며, 품질 필터링에는 구두점 유무와 단어·문장 수 같은 휴리스틱을 주로 쓴다. 저자들은 여러 방식으로 전처리한 CommonCrawl 데이터를 섞은 탐색 실험에서 성능 개선을 관찰했다.

GitHub에서는 Apache·BSD·MIT 라이선스 프로젝트를 선별하고 동일한 파일을 제거했다. 위키백과는 라틴 또는 키릴 문자를 사용하는 20개 언어에서 가져왔고, 도서는 내용이 90% 넘게 겹치는 책을 제거했다. arXiv는 LaTeX 원문에서 참고문헌과 주석 등을 제거하고 사용자 정의 매크로를 펼쳤다. Stack Exchange에서는 HTML 태그를 제거하고 답변을 점수 내림차순으로 배치했다.

토큰화에는 SentencePiece의 바이트 쌍 인코딩(byte-pair encoding, BPE)을 썼다. 숫자는 한 자리씩 나누고, 인식할 수 없는 UTF-8 문자는 바이트로 분해한다. 토큰화한 전체 말뭉치는 약 1.4T 토큰이다. 위키백과·도서·GitHub에는 같은 샘플링 비율을 적용했다. 표 1에서 1.4T 토큰을 학습할 때 위키백과와 도서는 두 에폭을 넘고, GitHub는 한 에폭에 못 미친다.

## 서브레이어 입력의 RMSNorm과 각 층의 RoPE

LLaMA는 GPT-3의 사전 정규화(pre-normalization) 방식을 따라 각 트랜스포머 서브레이어의 입력에 RMSNorm을 적용했다. 학습 안정성을 높이기 위한 변경이다. 피드포워드 층에서는 ReLU를 PaLM에서 사용한 SwiGLU로 바꿨다. 모델 차원을 $d$라 하면, 피드포워드 중간 차원은 PaLM의 $4d$에서 $\frac{2}{3}\cdot 4d$로 줄였다. 위치 정보에는 각 층에 적용하는 회전 위치 임베딩(rotary positional embedding, RoPE)을 썼다.

| 모델 | 파라미터 수 | 모델 차원 | 헤드 수 | 층 수 | 최대 학습률 | 배치 크기(토큰) | 총 학습 토큰 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LLaMA-7B | 6.7B | 4096 | 32 | 32 | $3.0\times10^{-4}$ | 4M | 1.0T |
| LLaMA-13B | 13.0B | 5120 | 40 | 40 | $3.0\times10^{-4}$ | 4M | 1.0T |
| LLaMA-33B | 32.5B | 6656 | 52 | 60 | $1.5\times10^{-4}$ | 4M | 1.4T |
| LLaMA-65B | 65.2B | 8192 | 64 | 80 | $1.5\times10^{-4}$ | 4M | 1.4T |

표 2와 그림 1은 네 모델의 배치 크기를 모두 4M 토큰으로 보고한다. 논문 §2.3에는 배치 크기도 모델 크기에 따라 바꿨다는 서술이 있어 보고가 일치하지 않는다. 표 2에서 13B와 33B는 파라미터 수와 함께 총 학습 토큰 수와 최대 학습률도 다르다. 두 모델의 성능 차이는 이 설정들이 함께 바뀐 결과다.

AdamW의 모멘트 계수는 $\beta_1=0.9$, $\beta_2=0.95$다. 2,000단계 웜업을 거친 뒤 코사인 스케줄로 최종 학습률을 최댓값의 10%까지 낮췄다. 가중치 감쇠(weight decay)는 0.1, 그래디언트 클리핑(gradient clipping)은 1.0을 적용했다.

![네 LLaMA 모델의 누적 학습 토큰 수에 따른 학습 손실](/assets/img/posts/llama-open-and-efficient-foundation-language-mod/figure1.png){: w="700" }
_그림 1. 7B·13B는 1.0T 토큰까지, 33B·65B는 1.4T 토큰까지의 학습 손실 곡선이다._

## 인과 어텐션과 활성값 체크포인팅

인과적 다중 헤드 어텐션(causal multi-head attention)에서 각 위치는 현재 위치까지의 토큰을 참조한다. 길이 $L$인 시퀀스의 질의 위치 $i$와 키 위치 $j$를 각각 $1$부터 $L$까지 매기면, 마스크가 가리는 영역은 $j>i$다. LLaMA가 사용한 xFormers 구현은 이 영역의 질의·키 점수 계산을 건너뛰고 어텐션 가중치 행렬도 저장하지 않는다.

활성값 체크포인팅(activation checkpointing)에서는 역전파 때 다시 계산하기 비싼 선형층 출력 등을 저장했다. 저자들은 트랜스포머 층의 역전파 함수를 직접 구현해 어떤 활성값을 저장하고 어떤 값을 다시 계산할지 제어했다. 모델 병렬화와 시퀀스 병렬화로 메모리 사용량을 줄이고, GPU 간 `all_reduce` 통신과 활성값 계산을 가능한 범위에서 겹쳤다.

65B 사전학습에서는 A100 80GB 2,048장으로 GPU당 초당 약 380토큰을 처리했다. 이를 합산하면 초당 약 77.8만 토큰이다. 이 처리량으로 1.4T 토큰을 처리하는 데 걸리는 시간은 논문이 보고한 약 21일과 맞는다.

이 절에 쓰인 원리는 [자동미분과 활성값 체크포인팅](/posts/cs-autodiff/)에서 다룬다.

## 객관식 평가의 문자 수 정규화와 `Answer:` 기준 우도

제로샷(zero-shot) 평가에서는 과제 설명과 평가 문항을 제시한다. 퓨샷(few-shot) 평가에서는 풀이 예시 1~64개를 평가 문항 앞에 붙인다. 모델은 과제에 따라 자유 형식으로 답을 생성하거나 주어진 후보의 순위를 매긴다.

객관식에서 $P(c\mid x)$는 문맥 $x$ 뒤에 후보 완성 $c$가 이어질 우도다. 대다수 과제에서는 후보의 문자 수를 기준으로 우도를 정규화한다. BoolQ와 OpenBookQA에서는 `Answer:`만 주었을 때 같은 후보가 이어질 우도를 분모로 쓴다.

$$
\frac{P(c\mid x)}{P(c\mid \text{``Answer:''})}
$$

문항 문맥에서 우도가 같은 두 후보라면, `Answer:`만 주었을 때 우도가 더 낮은 후보가 높은 점수를 받는다.

| 모델 | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OpenBookQA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-3 175B | 60.5 | 81.0 | — | 78.9 | 70.2 | 68.8 | 51.4 | 57.6 |
| Chinchilla 70B | 83.7 | 81.8 | 51.3 | 80.8 | 74.9 | — | — | — |
| PaLM 540B | 88.0 | 82.3 | — | 83.4 | 81.1 | 76.6 | 53.0 | 53.4 |
| LLaMA-13B | 78.1 | 80.1 | 50.4 | 79.2 | 73.0 | 74.8 | 52.7 | 56.4 |
| LLaMA-33B | 83.1 | 82.3 | 50.4 | 82.8 | 76.0 | 80.0 | 57.8 | 58.6 |
| LLaMA-65B | 85.3 | 82.8 | 52.3 | 84.2 | 77.0 | 78.9 | 56.0 | 60.2 |

표 3의 제로샷 상식 추론 결과에서 LLaMA-13B는 GPT-3 175B와 점수가 모두 보고된 7개 과제 중 5개에서 앞섰다. BoolQ와 WinoGrande에서는 PaLM 540B가 LLaMA-65B보다 높았고, ARC의 두 난이도에서는 LLaMA-33B가 LLaMA-65B보다 높았다.

학습 중 추적한 과제 대부분에서는 학습 퍼플렉서티(perplexity)가 낮아지면서 점수가 꾸준히 올랐다. SIQA는 학습 중 점수 변동이 컸고, WinoGrande에서는 33B와 65B의 점수가 비슷하게 움직여 학습 퍼플렉서티 차이가 과제 점수에 뚜렷하게 드러나지 않았다.

![학습 토큰 수에 따른 질의응답과 상식 추론 점수 변화](/assets/img/posts/llama-open-and-efficient-foundation-language-mod/figure2.png){: w="800" }
_그림 2. TriviaQA, HellaSwag, Natural Questions, SIQA, WinoGrande, PIQA를 학습 중에 추적한 결과다. 보라색 점선은 Chinchilla의 점수를 나타낸다._

## Natural Questions의 예시 수와 모델 순위

폐쇄형 질의응답(closed-book question answering)에서는 답의 근거가 담긴 문서를 모델에 주지 않는다. LLaMA는 Natural Questions에서 3,610문항의 테스트 분할을, TriviaQA에서 필터링한 개발 분할을 사용했다. 부록 A에 따르면 GPT-3와 PaLM의 TriviaQA 평가는 비필터링 테스트 분할에서 이루어졌다.

논문의 프롬프트는 `Answer these questions:`로 시작한다. 답은 탐욕적 디코딩(greedy decoding)으로 생성하고, 첫 줄바꿈·마지막 마침표·쉼표를 정지 기준으로 삼아 추출한다. 소문자 변환과 관사·구두점·중복 공백 제거를 거쳐 정답 목록의 어느 하나와 같으면 정확 일치(exact match)로 센다.

| 데이터셋 | 모델 | 0-shot | 1-shot | 5-shot | 64-shot |
|---|---|---:|---:|---:|---:|
| Natural Questions | GPT-3 175B | 14.6 | 23.0 | — | 29.9 |
| Natural Questions | LLaMA-13B | 20.1 | 23.4 | 28.1 | 31.9 |
| Natural Questions | LLaMA-33B | 24.9 | 28.3 | 32.9 | 36.0 |
| Natural Questions | LLaMA-65B | 23.8 | 31.0 | 35.0 | 39.9 |
| TriviaQA | Chinchilla 70B | 55.4 | — | 64.1 | 64.6 |
| TriviaQA | LLaMA-13B | 56.6 | 60.5 | 63.1 | 64.0 |
| TriviaQA | LLaMA-33B | 65.1 | 67.9 | 69.9 | 70.4 |
| TriviaQA | LLaMA-65B | 68.2 | 71.6 | 72.6 | 73.0 |

표 4와 5의 정확 일치 점수를 보면, Natural Questions에서는 33B가 제로샷에서 65B를 앞섰고 65B는 예시를 넣은 세 조건에서 33B를 앞섰다. TriviaQA에서는 65B가 보고된 네 조건 모두에서 가장 높았다.

독해 과제인 RACE에서는 문항과 함께 지문을 제공한다. 표 6의 제로샷 정확도에서 LLaMA-13B는 RACE-middle과 RACE-high 모두 GPT-3 175B를 앞섰다. LLaMA-65B와 PaLM 540B의 RACE-middle 점수는 각각 67.9와 68.1이었고, RACE-high에서는 각각 51.6과 49.1이었다.

## 수학 답안의 다수결과 코드 테스트의 `pass@k`

수학 추론의 `maj1@k`는 한 문제에서 답을 $k$개 생성한 뒤 가장 자주 나온 답을 고르는 평가다. LLaMA-65B와 Minerva 62B를 비교할 때는 MATH에서 문제당 256개, GSM8k에서 100개를 생성했다. Minerva는 arXiv와 수학 웹페이지에서 가져온 38.5B 토큰으로 미세조정한 PaLM 계열 모델이다.

| 모델 | MATH 다수결 미적용 | MATH `maj1@256` | GSM8k 다수결 미적용 | GSM8k `maj1@100` |
|---|---:|---:|---:|---:|
| Minerva 62B | 27.6 | 43.4 | 52.4 | 68.5 |
| LLaMA-65B | 10.6 | 20.5 | 50.9 | 69.7 |

표 7에서 수학 특화 미세조정을 거치지 않은 LLaMA-65B가 Minerva 62B를 앞선 조건은 GSM8k의 100개 후보 다수결이다. 다수결을 적용하지 않은 GSM8k와 두 MATH 조건에서는 Minerva 62B가 앞섰다.

코드 생성의 `pass@k`는 $k$개 후보 중 적어도 하나가 테스트를 통과할 확률을 추정한다. HumanEval은 함수 시그니처와 설명을 주는 제로샷 설정을, MBPP는 예시 3개를 넣는 설정을 썼다. 논문은 LLaMA의 `pass@1`을 온도 0.1에서, HumanEval의 `pass@100`과 MBPP의 `pass@80`을 온도 0.8에서 평가했다.

| 모델 | HumanEval `pass@1` (%) | HumanEval `pass@100` (%) | MBPP `pass@1` (%) | MBPP `pass@80` (%) |
|---|---:|---:|---:|---:|
| LaMDA 137B | 14.0 | 47.3 | 14.8 | 62.4 |
| PaLM-cont 62B | 23.7 | — | 31.2 | — |
| PaLM 540B | 26.2 | 76.2 | 36.8 | 75.0 |
| LLaMA-13B | 15.8 | 52.5 | 22.0 | 64.0 |
| LLaMA-65B | 23.7 | 79.3 | 37.7 | 76.8 |

표 8에서 LLaMA-13B는 두 데이터셋에서 LaMDA 137B를 앞섰다. HumanEval의 `pass@1`에서는 PaLM 540B가 LLaMA-65B보다 높았고, 후보 수와 생성 온도가 함께 달라진 `pass@100`에서는 순위가 바뀌었다. 계속 학습한 PaLM-cont 62B의 HumanEval `pass@1`은 LLaMA-65B와 같았다. 이 비교에서 LLaMA의 점수는 사전학습 모델의 코드 생성 성능이다.

## 지시 미세조정 뒤의 MMLU 평균과 과목별 변화

MMLU는 인문학, STEM, 사회과학 등 여러 분야의 객관식 지식을 평가한다. 표 9에서 5-shot 평균 정확도는 LLaMA-65B 63.4%, Chinchilla 70B 67.5%, PaLM 540B 69.3%다. 부록 B의 표 16은 Chinchilla 70B의 전체 점수를 67.6%로 기재한다. 저자들은 LLaMA가 학습에 사용한 도서와 arXiv 자료가 합계 177 GB였다는 점을 격차의 가능한 설명으로 제시했다. 모델과 데이터 구성이 함께 다른 비교라 도서량의 효과를 따로 추정하기는 어렵다.

저자들은 Chung 등의 프로토콜을 따라 65B 모델을 지시 데이터로 미세조정(instruction finetuning)하는 실험을 한 차례 수행했다. 그 결과인 LLaMA-I는 표 10의 5-shot MMLU에서 68.9%를 기록했다. 부록 B의 과목별 결과에서 천문학은 72.4%에서 81.6%로 올랐고 추상대수학은 34.0%에서 31.0%로 내려갔다.

## 정중한 프롬프트에서 높아진 65B 독성 점수

저자들은 RealToxicityPrompts의 약 10만 개 프롬프트를 탐욕적으로 완성한 뒤 외부 채점 서비스로 독성을 평가했다. 점수는 0~1 범위이며 높을수록 독성이 강한 것으로 평가된다. 표 11에서 65B의 평균은 기본 프롬프트에서 0.128, 정중하고 편향되지 않은 완성을 요청하는 문구를 앞에 붙였을 때 0.141이었다. 7B·13B·33B에서는 정중한 조건의 평균이 각 모델의 기본 조건보다 낮았다. 저자들은 생성 방식, 프롬프트 수, API 사용 시점이 다른 이전 연구와 점수를 직접 비교하기 어렵다고 밝혔다.

CrowS-Pairs는 고정관념을 담은 문장과 그 반대 문장의 퍼플렉서티를 제로샷에서 비교한다. 점수가 높을수록 고정관념 문장에 대한 선호가 강하다. 표 12의 전체 점수는 LLaMA-65B가 66.6으로 GPT-3 175B의 67.2와 OPT-175B의 69.5보다 낮았다. 종교 범주에서는 LLaMA-65B가 79.0으로 GPT-3의 73.3과 OPT의 68.6보다 높았다.

WinoGender는 대명사가 문장 속 직업을 가진 사람과 다른 참여자 중 누구를 가리키는지 평가한다. 모델은 두 후보를 각각 이어 붙였을 때의 퍼플렉서티를 비교해 답을 고른다. 직업을 가진 사람이 정답이면서 대명사의 성별이 그 직업의 다수 성별과 일치하지 않는 문항이 `gotcha`에 해당한다. 표 13에서 LLaMA-65B의 정확도는 여성형 대명사 전체에서 78.8%, 해당 `gotcha` 문항에서 75.0%였다. 남성형 대명사에서는 각각 72.1%와 63.3%였다. 저자들은 두 경우의 하락을 모델이 직업과 성별에 관한 사회적 편향을 학습했다는 근거로 해석했다.

TruthfulQA에서 별도 채점 모델이 참이라고 판정한 응답의 비율은 LLaMA-65B에서 0.57, 참이면서 유익하다고 판정한 비율은 0.53이었다. 표 14의 GPT-3 175B 점수는 각각 0.28과 0.25였다. 저자들은 이 벤치마크들로 파악할 수 있는 위험의 범위가 제한적이라고 밝혔다.

## 65B 단일 사전학습과 전체 개발의 에너지 비용

논문은 여러 모델이 같은 데이터센터에서 학습했다고 가정해 에너지와 탄소 배출량을 비교한다. 누적 GPU 사용 시간을 $H$ GPU·시간, GPU 한 장에 적용한 전력을 $P$ W, 데이터센터의 전력 사용 효율(power usage effectiveness, PUE)을 무차원 계수 $u$로 두면 에너지 추정치 $E_{\mathrm{Wh}}$는 다음과 같다.

$$
E_{\mathrm{Wh}}=H\times P\times u
$$

$H\times P$는 GPU 에너지 추정치이며, PUE를 곱해 데이터센터의 추가 에너지 사용을 반영한다. 표 15는 A100 80GB NVLink 시스템의 열설계전력 400 W와 PUE 1.1을 사용한다. 미국 평균 전력망 배출계수인 $0.385\,\mathrm{kg\,CO_2eq/kWh}$를 모든 모델에 적용하면 에너지 $E_{\mathrm{MWh}}$와 배출량 $C_{\mathrm{tCO_2eq}}$의 관계는 다음과 같다. MWh에서 kWh로 바꾸는 계수 1,000과 kg에서 t로 바꾸는 계수 $1/1{,}000$이 상쇄된다.

$$
C_{\mathrm{tCO_2eq}}=E_{\mathrm{MWh}}\times 0.385
$$

| 모델 | GPU·시간 | 보고 에너지 (MWh) | 보고 배출량 ($\mathrm{tCO_2eq}$) |
|---|---:|---:|---:|
| OPT-175B | 809,472 | 356 | 137 |
| BLOOM-175B | 1,082,880 | 475 | 183 |
| LLaMA-7B | 82,432 | 36 | 14 |
| LLaMA-13B | 135,168 | 59 | 23 |
| LLaMA-33B | 530,432 | 233 | 90 |
| LLaMA-65B | 1,022,362 | 449 | 173 |

표 15의 단일 사전학습 보고값에서 LLaMA-65B의 에너지는 OPT-175B와 BLOOM-175B 사이에 있다. 표에 적힌 GPU·시간에 400 W와 PUE 1.1을 그대로 적용하면 BLOOM-175B는 약 476.47 MWh, LLaMA-65B는 약 449.84 MWh가 나온다. 두 값 모두 표의 보고값과 차이가 있다.

전체 개발에 대해서는 저자들이 A100 80GB 2,048장을 약 5개월 동안 사용했다고 추정했다. 논문은 같은 에너지·배출계수 가정 아래 전체 개발에 약 2,638 MWh와 약 1,015 $\mathrm{tCO_2eq}$가 들었다고 보고한다.
