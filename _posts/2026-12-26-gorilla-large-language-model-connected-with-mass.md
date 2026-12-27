---
title: "Gorilla: Large Language Model Connected with Massive APIs"
seo_title: "Gorilla 논문 리뷰: API 호출에 맞춰 미세조정한 LLM"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/gorilla-large-language-model-connected-with-mass/
categories:
  - AI
  - Paper Review
tags: [paper-review, llm, tool-use, retrieval, fine-tuning, hallucination]
description: "LLaMA-7B를 API 호출 생성에 맞춰 미세조정한 Gorilla와 검색 문서를 학습에 넣는 RAT, AST 매칭으로 환각을 재는 APIBench를 정리하고, 검색기 유무에 따라 결과가 어떻게 달라지는지 살펴본다."
related: [llama-open-and-efficient-foundation-language-mod, rag-survey, toolturns-benchmarking-llm-agents-in-multi-turn, beyond-prompts-measuring-and-optimizing-llm-tool]
paper:
  authors: "Shishir G. Patil, Tianjun Zhang, Xin Wang, Joseph E. Gonzalez"
  venue: "NeurIPS 2024"
  presentation: "Poster"
  institutions: ["UC Berkeley", "Microsoft Research"]
  notable_authors: ["Joseph E. Gonzalez"]
  code: "https://github.com/ShishirPatil/gorilla"
---

Gorilla는 자연어 요청을 받아 머신러닝 API 호출 코드를 생성하도록 [LLaMA](/posts/llama-open-and-efficient-foundation-language-mod/)-7B를 미세조정한 모델이다. 논문은 검색된 API 문서를 학습 프롬프트에 함께 넣는 RAT(Retriever-Aware Training)와, 생성된 호출을 추상 구문 트리(Abstract Syntax Tree, AST)로 채점하는 벤치마크 APIBench를 함께 제안한다. 검색기 없이 비교하면 Gorilla가 GPT-4와 GPT-3.5보다 정확하고 환각도 적지만, 검색기를 붙이면 결과가 검색 품질과 학습 때의 입력 형식에 크게 좌우된다.

## 존재하지 않는 인자와 잘못 고른 라이브러리

LLM에 API 호출을 맡길 때 어려운 점은 API의 수가 많고, 기능이 서로 겹치며, 문서가 자주 바뀐다는 것이다. 논문의 Figure 1은 Torch Hub로 음성을 텍스트로 바꾸는 API를 요청한 예를 보여준다. GPT-4는 `torch.hub.load`라는 올바른 함수를 쓰면서 존재하지 않는 모델 이름을 인자로 넣었고, Claude는 Torch Hub가 아닌 `torchaudio`를 골랐다. 앞의 실패는 존재하지 않는 호출을 만든 것이고, 뒤의 실패는 요청에 맞지 않는 라이브러리를 고른 것이다. Gorilla의 평가 지표는 이 두 종류의 실패를 따로 세도록 설계되어 있다.

Toolformer를 비롯한 선행 도구 사용 연구는 웹 브라우저, 계산기, 번역기처럼 정해진 도구를 주로 다뤘다. 문서를 검색해 코드를 생성하는 DocPrompting은 문제 설정이 더 가깝다. 논문은 DocPrompting과의 차이로 세 가지를 든다. 파라미터와 성능 같은 세부 정보를 데이터에 포함하고, AST 서브트리 매칭으로 환각을 측정하며, 사용자와 대화하는 명령어 튜닝(instruction tuning) 방식을 쓴다는 점이다.

## 모델 카드 1,645개에서 만든 명령–API 쌍 16,450개

APIBench의 원재료는 세 모델 허브의 모델 카드다. HuggingFace에는 약 203,681개 모델이 있지만 문서가 부실한 것이 많아, 도메인별 상위 20개를 고르는 방식으로 추려 925개를 남겼다고 논문은 설명한다. TensorFlow Hub는 v2의 801개 가운데 정보가 거의 없는 카드를 제외하고 626개를 남겼고, Torch Hub는 전수를 수집했다. Figure 3은 전체 1,645개를 Torch Hub 94개, TensorFlow Hub 626개, HuggingFace 925개로 나눈다. 다만 본문은 Torch Hub를 95개로, 부록은 TensorFlow Hub를 696개로 적어 논문 안에서도 집계가 일치하지 않는다.

각 모델 카드는 `domain`, `framework`, `functionality`, `api_name`, `api_call`, `api_arguments`, `environment_requirements`, `example_code`, `performance`, `description` 필드를 가진 JSON으로 변환된다. 논문은 “파라미터 10M 미만, ImageNet 정확도 70% 이상”처럼 수치 제약이 붙은 명령도 학습 데이터에 포함했다. 이런 요청에 답하려면 기능 설명만으로는 부족하고, `performance` 필드에 담긴 성능 정보가 필요하다.

사용자 명령은 self-instruct 방식으로 GPT-4가 생성한다. 사람이 직접 만든 데이터는 허브마다 6개씩, 모두 18개의 명령–API 예시뿐이다. GPT-4에는 해당 허브의 예시 6개 가운데 3개를 맥락 내 예시로 주고 참조 API 문서를 함께 제공하며, 명령에 API 이름이나 힌트를 쓰지 말라고 지시한다. 이름이 명령에 드러나면 모델이 기능에서 API를 추론하는 대신 문자열을 옮겨 적을 수 있으므로, 이 조건은 과제의 난도를 유지하는 역할을 한다고 해석할 수 있다. API 하나당 10개씩 생성해 16,450쌍을 얻는다.

![모델 카드 수집, self-instruct 데이터 생성, 학습, 두 가지 추론 모드로 이어지는 Gorilla의 전체 구성](/assets/img/posts/gorilla-large-language-model-connected-with-mass/figure3.png){: w="700" }
_그림 1. 위쪽은 데이터 구축과 학습, 아래쪽은 추론이다. 추론은 검색 문서를 붙이는 경로와 붙이지 않는 경로로 나뉜다 (논문 Figure 3)_

## 검색 문서를 학습 프롬프트에 넣는 RAT

명령–API 쌍은 사용자와 에이전트가 한 번씩 말하는 1라운드 대화로 바뀌고, LLaMA-7B는 이 대화로 일반적인 명령어 미세조정을 받는다. RAT가 바꾸는 부분은 사용자 프롬프트다. 명령 뒤에 고정 문구와 검색된 API 문서 JSON을 이어 붙인다.

```text
[학습: 검색기 포함 설정]
for (instruction, answer) in train_pairs:
    doc    = API 문서 JSON
    prompt = instruction
             + "Use this API documentation for reference: " + doc
    finetune(user=prompt, assistant=answer)

[추론: zero-shot]
    prompt = query

[추론: retrieval]
    doc    = retriever가 고른 top-1 API 문서
    prompt = query
             + "Use this API documentation for reference: " + doc
```

논문이 설명하는 RAT의 원리는 다음과 같다. 검색기는 틀린 문서를 가져올 수 있다. 프롬프트에는 부정확할 수 있는 문서를 넣고 응답에는 항상 정답을 두면, 모델은 문서가 요청과 관련 있을 때는 활용하고 관련 없을 때는 무시한 채 학습한 지식으로 답하는 법을 배운다. 논문은 이를 검색기를 ‘판단’하도록 가르치는 것이라고 표현한다. 그런데 뒤에서 볼 검색 결합 실험은 정답 문서를 주는 오라클(oracle) 검색기로 학습한 결과이므로, 이 설명과 실험 설정은 구분해서 읽어야 한다.

추론에 쓰는 검색기는 세 가지다. BM25와 GPT-Index는 API 하나를 문서 하나로 색인하고 가장 관련 있는 1개만 가져온다. GPT-Index는 OpenAI의 `text-embedding-ada-002-v2` 임베딩(1,536차원)을 사용한다. 오라클은 정답 문서를 주는 상한선이며, 사용할 API는 이미 알지만 호출 방법을 모르는 사용자의 상황에도 대응한다.

학습은 40GB 메모리의 A100 8장에서 5 에폭 진행했다. 학습률은 2e-5에 코사인 감쇠를 적용했고, 배치 크기는 64, warmup 비율은 0.03, weight decay는 0, 최대 시퀀스 길이는 2048이다. 검색 모드에서는 문서 JSON이 프롬프트에 그대로 들어가므로 명령, 문서, 응답이 모두 이 길이 안에 들어와야 한다. 논문은 LLaMA 대신 MPT와 Falcon을 써도 정확도가 몇 %p 이내로 수렴한다고 보고하는데, 해당 그래프(Figure 13)가 측정한 조건은 HuggingFace zero-shot이다.

## AST 서브트리 매칭으로 환각과 오선택 나누기

API 호출은 단위 테스트로 채점하기 어렵다. 이미지 분류에 쓸 수 있는 모델만 40개가 넘고 densenet 계열 안에도 네 가지 구성이 있어, 실행 결과만으로는 어떤 호출이 참조 API와 기능적으로 같은지 가리기 힘들다. 논문은 생성된 호출을 트리로 만들고, 데이터베이스에 있는 API의 서브트리인지 검사한다.

이 매칭에서 세 가지 판정이 나온다. 데이터베이스의 어떤 API와도 서브트리로 맞지 않으면 환각(hallucination)이고, 존재하는 API이지만 잘못 고른 경우는 오류(error)다. 나머지가 정확한 호출이므로 $\text{accuracy} + \text{hallucination} + \text{error} = 1$이 성립한다. 같은 정의를 판정 순서로 풀어쓰면 아래와 같다. 함수 이름은 개념을 나타내기 위한 것이다.

```python
def judge(generated_call, reference_api, api_db):
    tree = build_api_tree(generated_call)

    # API마다 지정해 둔 인자만 비교하고 선택 인자는 무시한다
    matched = [
        api for api in api_db
        if is_subtree(tree, api, keys=args_to_check(api))
    ]

    if not matched:
        return "hallucination"   # DB의 어떤 API에도 대응하지 않음
    if any(is_equivalent(api, reference_api) for api in matched):
        return "correct"
    return "error"               # 실재하지만 잘못 고른 API
```

구현에서 결과를 좌우하는 것은 `args_to_check`다. Torch Hub는 `torch.hub.load`의 `repo_or_dir`와 `model`을 검사하고, `pretrained=True`는 선택 인자라 비교하지 않는다. TensorFlow Hub는 `hub.KerasLayer`와 `hub.load`의 `handle`을 본다. HuggingFace는 `pretrained_model_name_or_path`를 요구하되, 태스크만 지정해도 모델이 자동 선택되는 `pipeline`은 예외로 둔다. 검사 인자를 너무 적게 잡으면 틀린 호출이 통과하고, 선택 인자까지 넣으면 올바른 호출이 탈락한다. `is_equivalent`에 해당하는 기준도 확인이 필요하다. 논문은 수집한 데이터셋으로 기능적 동등성을 비교한다고 설명하므로, 같은 기능의 다른 모델을 어디까지 정답으로 인정할지는 재현할 때 공개 코드와 대조해야 한다.

![생성된 torch.hub.load 호출을 트리로 바꾸고 API 데이터베이스의 서브트리와 비교하는 과정](/assets/img/posts/gorilla-large-language-model-connected-with-mass/figure4.png){: w="700" }
_그림 2. `torch.hub.load`, `pytorch/vision`, `densenet121` 노드가 맞으면 올바른 호출로 본다. `pretrained`는 선택 인자라 일치 여부를 따지지 않는다 (논문 Figure 4)_

환각의 정의는 데이터베이스의 완전성에 기댄다. 실제로 존재하는 API라도 데이터베이스에 없으면 정의상 환각으로 분류된다. Torch Hub와 TensorFlow Hub v2는 전수 수집을 내세우지만 HuggingFace는 일부만 담았기 때문에, 이 허브에서는 뒤에서 설명할 별도의 채점 기준이 쓰인다.

지표의 타당성은 Gorilla 생성 결과 100개를 무작위로 뽑아 확인했다. AST 매칭 정확도와 사람이 판정한 정확도는 모두 78%였고, 틀렸다고 표시한 항목도 서로 같았다. 생성된 코드를 끝까지 실행했을 때의 성공률은 72%로, 78%보다 6%p 낮다. 논문은 이 차이가 API 호출이 아닌 주변 코드에서 생겼다고 설명한다. 예로 든 감성 분석 코드는 모델을 올바르게 불러왔지만, 실수 하나인 `scores`를 `zip()`에 넘겨 실행에 실패했다. AST 점수는 올바른 API를 골랐는지를 재며, 코드 전체의 실행 가능성까지 재지는 않는다.

## 검색기 없이 비교한 Gorilla와 GPT 계열

아래는 논문 Table 1의 zero-shot 결과다. 여기서 zero-shot은 검색기 없이 사용자 프롬프트만 넣는 설정을 뜻한다. 비교 대상은 `gpt-4-0314`, `gpt-3.5-turbo-0301`, `claude-v1`, LLaMA-7B다.

| 모델 (0-shot) | Torch Hub 정확도 | Torch Hub 환각 | HuggingFace 정확도 | HuggingFace 환각 | TensorFlow Hub 정확도 | TensorFlow Hub 환각 |
|---|---:|---:|---:|---:|---:|---:|
| LLaMA | 0 | 100 | 0.00 | 97.57 | 0 | 100 |
| GPT-3.5 | 48.38 | 18.81 | 16.81 | 35.73 | 41.75 | 47.88 |
| GPT-4 | 38.70 | 36.55 | 19.80 | 37.16 | 18.20 | 78.65 |
| Claude | 18.81 | 65.59 | 6.19 | 77.65 | 9.19 | 88.46 |
| Gorilla | 59.13 | 6.98 | 71.68 | 10.95 | 83.79 | 5.40 |

단위는 모두 %다. Torch Hub에서 Gorilla의 정확도 59.13%는 GPT-4의 38.70%보다 20.43%p, GPT-3.5의 48.38%보다 10.75%p 높다. 미세조정 전의 LLaMA는 세 허브 모두 정확도가 0이므로, 이 조건에서 Gorilla가 얻은 점수는 미세조정의 효과로 볼 수 있다.

GPT-4가 GPT-3.5보다 환각이 많다는 점도 표에서 확인된다. 논문은 이 경향이 검색 설정에서도 유지된다고 쓰고 RLHF가 영향을 주었을 가능성을 언급한다. 하지만 Torch Hub에서는 GPT-Index를 쓸 때 GPT-3.5가 1.61%, GPT-4가 1.07%이고, 오라클을 쓸 때도 1.60%와 0.53%로 순서가 뒤집힌다. RLHF의 영향을 따로 떼어 검증한 실험은 아니므로 가설로 읽는 편이 안전하다.

프롬프트에 예시를 넣는 것만으로 충분한지는 Table 5에서 비교한다. 이 표의 zero-shot 값 일부는 Table 1과 다르므로 표 안에서만 비교해야 한다.

| 설정 | HuggingFace 정확도 | HuggingFace 환각 | Torch Hub 정확도 | Torch Hub 환각 | TensorFlow Hub 정확도 | TensorFlow Hub 환각 |
|---|---:|---:|---:|---:|---:|---:|
| GPT-4 (0-shot) | 19.80 | 37.16 | 54.30 | 34.40 | 18.20 | 78.65 |
| GPT-4 (3-shot) | 26.32 | 35.84 | 75.80 | 13.44 | 77.37 | 11.97 |
| Gorilla (0-shot) | 58.05 | 28.32 | 75.80 | 16.12 | 83.79 | 5.40 |

예시 3개를 넣은 GPT-4는 Torch Hub에서 Gorilla와 정확도가 같고 환각은 더 적다. TensorFlow Hub에서도 격차가 크게 줄어든다. 호출 형식이 정형화된 허브에서는 몇 개의 예시로 형식을 맞추는 효과가 크다고 해석할 수 있다. 반면 HuggingFace에서는 예시를 넣어도 26.32%에 머물러 58.05%인 Gorilla와 차이가 남는다.

부록에서는 DocPrompting과도 비교한다. HuggingFace 데이터에서 7B 모델을 같은 에폭과 학습률로 학습했을 때 정확도는 DocPrompting 61.72%, Gorilla 71.68%이고 환각은 각각 17.36%와 10.95%다.

## 오라클 문서로 학습한 Gorilla는 문서가 없으면 0%로 떨어진다

Table 2는 학습할 때 문서를 넣었는지와 추론할 때 어떤 검색기를 붙였는지를 교차해 정확도(%)를 비교한다.

| 학습 설정 | 추론 시 검색기 | Torch Hub | HuggingFace | TensorFlow Hub |
|---|---|---:|---:|---:|
| 검색기 없이 학습 | 없음 (zero-shot) | 59.13 | 71.68 | 83.79 |
| 검색기 없이 학습 | BM25 | 37.63 | 11.28 | 34.30 |
| 검색기 없이 학습 | GPT-Index | 60.21 | 28.10 | 52.40 |
| 검색기 없이 학습 | Oracle | 54.83 | 45.58 | 82.91 |
| 오라클 문서로 학습 | 없음 (zero-shot) | 0 | 0 | 0 |
| 오라클 문서로 학습 | BM25 | 40.32 | 17.04 | 41.89 |
| 오라클 문서로 학습 | GPT-Index | 61.82 | 47.46 | 64.96 |
| 오라클 문서로 학습 | Oracle | 67.20 | 91.26 | 94.16 |

문서 없이 학습한 모델은 정답 문서를 받아도 HuggingFace 정확도가 71.68%에서 45.58%로 떨어진다. 같은 조건에서 환각은 10.95%에서 52.77%로 늘어난다. 학습 때 본 적 없는 입력 형식에서는 옳은 정보도 방해가 될 수 있다고 해석할 수 있다.

반대로 오라클 문서로 학습한 모델은 문서가 없으면 세 허브 모두 정확도가 0이고, 환각은 Torch Hub와 TensorFlow Hub에서 100%, HuggingFace에서 99.67%다. 항상 정답 문서가 붙은 입력으로만 학습해 문서에 의존하게 되었다는 설명과 양립하지만, 논문이 원인을 따로 분리해 검증하지는 않았다.

> Table 1의 Gorilla 행은 한 모델의 결과가 아니다. 0-shot 값은 검색기 없이 학습한 모델의 값과 같고, 검색기를 붙인 값은 오라클 문서로 학습한 모델의 값과 대응한다. 문서가 있을 때와 없을 때를 한 모델로 처리하려면 두 입력을 모두 다루는 학습이 필요하며, 그런 혼합 학습의 결과는 논문의 표에 없다.
{: .prompt-warning }

오라클 조건에서 RAT의 이득은 분명하다. Torch Hub 정확도는 검색기 없이 학습한 모델의 54.83%에서 67.20%로 12.37%p 오른다. 논문은 HuggingFace의 개선 폭을 23.46%로 적지만, Table 2에서 같은 조건의 두 값은 45.58%와 91.26%여서 이 수치와 맞지 않는다.

실제 검색기로 바꾸면 이득이 줄어든다. TensorFlow Hub에서 오라클의 94.16%는 GPT-Index를 쓰면 64.96%로 29.20%p, BM25를 쓰면 41.89%로 52.27%p 낮아진다. GPT-Index를 붙인 RAT 모델이 검색기 없이 학습한 모델의 zero-shot보다 나은 곳은 Torch Hub뿐이다. HuggingFace는 47.46%와 71.68%, TensorFlow Hub는 64.96%와 83.79%로 zero-shot 쪽이 높다. 논문은 효과적인 검색을 결합한 미세조정이 zero-shot 미세조정보다 낫다고 결론짓는데, 표에 비추어 보면 이 결론은 검색기가 정답 문서를 충분히 잘 찾는다는 조건에 달려 있다.

같은 검색기를 다른 모델에 붙였을 때의 정확도(%)는 다음과 같다.

| 허브 | 검색기 | GPT-3.5 | GPT-4 | Claude | Gorilla |
|---|---|---:|---:|---:|---:|
| Torch Hub | BM25 | 38.17 | 35.48 | 39.78 | 40.32 |
| Torch Hub | GPT-Index | 60.21 | 59.13 | 60.21 | 61.82 |
| Torch Hub | Oracle | 66.31 | 66.12 | 63.44 | 67.20 |
| HuggingFace | BM25 | 17.26 | 16.48 | 14.60 | 17.03 |
| HuggingFace | GPT-Index | 29.08 | 44.58 | 41.37 | 47.46 |
| HuggingFace | Oracle | 89.71 | 85.07 | 77.21 | 91.26 |
| TensorFlow Hub | BM25 | 54.16 | 34.01 | 35.18 | 41.89 |
| TensorFlow Hub | GPT-Index | 65.59 | 43.94 | 55.62 | 64.96 |
| TensorFlow Hub | Oracle | 95.03 | 55.91 | 74.74 | 94.16 |

문서를 함께 주면 네 모델 간 격차가 zero-shot 때보다 작아지고, TensorFlow Hub의 세 조건과 HuggingFace의 BM25 조건에서는 GPT-3.5가 Gorilla보다 높다. HuggingFace에서 GPT-Index를 쓴 GPT-3.5의 값은 주의해서 읽어야 한다. Table 1은 29.08%, Figure 5는 47.34%로 적고 있다. Table 1의 값은 환각 7.85%, 오류 44.80%와 더해도 100%에 크게 못 미치지만, Figure 5의 값을 넣으면 세 비율의 합이 정의와 맞는다. Figure 5를 기준으로 하면 GPT-3.5와 Gorilla는 이 조건에서 거의 같은 성능이다.

## ResNet-101은 따르고 ResNet-60은 무시하는 문서 변경 대응

API 문서는 모델을 재학습하는 주기보다 자주 바뀐다. RAT 모델은 추론 때 받은 문서를 따를 수 있으므로, 재학습하지 않고 문서 데이터베이스만 갱신해도 새 호출을 생성할 여지가 생긴다. Figure 6의 예에서 배경 제거 요청에 대한 기본 응답은 `pytorch/vision`의 `fcn_resnet50`이다. 검색 문서의 백본이 ResNet-101로 바뀌면 `fcn_resnet101`을, 저장소가 `NVIDIA/DeepLearningExamples:torchhub`로 바뀌면 그 저장소의 호출을 출력한다.

![검색 문서의 모델이나 저장소가 바뀔 때 Gorilla가 출력하는 API 호출의 변화](/assets/img/posts/gorilla-large-language-model-connected-with-mass/figure6.png){: w="700" }
_그림 3. 같은 요청에서 검색 문서만 바뀐 세 경우다. 백본 변경과 저장소 변경이 모두 호출에 반영된다 (논문 Figure 6)_

문서를 언제나 따르지는 않는다. 논문의 설명에 따르면 FCN과 ResNet-101의 조합은 학습 때 없었지만, ResNet-101을 다른 아키텍처의 백본으로 본 적이 있어 관련 문서로 받아들인다. 반면 접한 적 없는 ResNet-60 백본을 제시하면 문서의 신뢰도를 낮게 보고 ResNet-50으로 돌아간다.

이런 선별은 잘못 검색된 문서를 거르는 데 유리하지만, 실제로 새로 나온 구성 요소의 이름도 낯설다는 이유로 거부될 수 있다고 해석할 수 있다. 이 절의 근거는 사례이며, 문서 변경 전후의 정확도를 비교한 표는 제시되지 않는다. 운영 환경에 적용하려면 새 이름이 들어간 문서를 모델이 얼마나 수용하는지 따로 측정할 필요가 있다.

## 정확도 제약을 건 Torch Hub 요청

실제 API 선택에는 기능 외의 조건이 붙는다. ImageNet top-1 정확도 80% 이상을 요구하는 이미지 분류 요청이라면, 71.88%인 MobileNetV2가 아니라 84.2%인 ResNeXt-101 32x16d를 골라야 한다. 논문은 모델 카드에 정확도 지표가 하나 이상 있는 Torch Hub 항목만 남겨 이 능력을 평가했다. 남은 데이터는 Table 1에 쓴 Torch Hub 데이터의 65.26%다. 아래는 Table 4에서 정확도 제약에 관한 행(Accuracy const, %)이다.

| 모델 | 0-shot | BM25 | GPT-Index | Oracle |
|---|---:|---:|---:|---:|
| LLaMA | 0 | 6.33 | 3.52 | 17.60 |
| GPT-3.5 | 43.66 | 33.80 | 33.09 | 69.01 |
| GPT-4 | 43.66 | 29.57 | 29.57 | 59.15 |
| Claude | 17.25 | 29.57 | 31.69 | 69.71 |
| Gorilla | 47.88 | 30.28 | 26.76 | 67.60 |

Gorilla는 zero-shot에서 가장 높다. 논문은 BM25와 GPT-Index를 쓸 때도 Gorilla가 GPT-3.5와 대등하다고 평가하지만, 표에서는 두 조건 모두 GPT-3.5가 높고 GPT-Index에서는 GPT-4와 Claude도 Gorilla를 앞선다. LLaMA와 Claude를 제외한 세 모델은 zero-shot보다 BM25나 GPT-Index를 붙였을 때 점수가 낮다. 요청과 가장 비슷한 문서 하나를 가져오는 top-1 검색은 수치 조건의 충족 여부를 직접 따지지 않으므로, 제약이 중요한 용도라면 `performance` 필드로 후보를 거르는 단계를 검색과 별도로 두는 설계를 고려할 수 있다.

## APIBench 점수가 보장하지 않는 것

HuggingFace 열은 모델마다 채점 기준이 다르다. 허브 전체를 담을 수 없다는 이유로 Gorilla를 제외한 모델은 올바른 도메인 이름을 제시했는지만 확인했다. 비교 모델에 더 느슨한 기준이므로 Gorilla에 유리하게 작용했다고 보기는 어렵지만, 같은 척도로 잰 점수도 아니다.

학습·평가 분할은 HuggingFace가 90%와 10%, 나머지 두 허브가 80%와 20%다. 논문은 명령–API 쌍을 나누어 평가셋을 만들었다고 설명한다. API마다 명령이 10개씩 있으므로 쌍 단위로 나누면 같은 API가 양쪽에 들어갈 수 있다. 이 경우 zero-shot 점수는 처음 보는 API에 대한 일반화보다, 학습한 API를 새로운 표현의 요청에서 떠올리는 능력을 주로 반영한다.

표 사이의 수치도 섞어 쓰기 어렵다. Gorilla의 zero-shot 정확도는 Table 1에서 Torch Hub 59.13%, HuggingFace 71.68%지만 Table 5에서는 75.80%와 58.05%다. GPT-4의 Torch Hub zero-shot 정확도도 Table 1은 38.70%, Table 5는 54.30%로 적고 있다. Table 5의 Torch Hub에서 GPT-3.5 3-shot은 정확도 73.11%, 환각 72.58%로 적혀 있어, 두 비율의 합이 100%를 넘지 않아야 한다는 지표 정의와도 어긋난다. LLM 실험은 GPU 비용 때문에 한 번씩만 수행했고 오차 막대가 없으므로 작은 차이를 우열로 해석하지 않는 편이 좋다.

평가 범위는 단일 API 호출로 한정된다. 저자들은 생성된 API를 실행하는 시스템도 구현했지만 논문의 초점이 아니라고 밝히고, 데이터셋의 예제 코드는 실행 결과를 검증하지 않아 후속 과제로 남겼다. 여러 API를 이어 쓰거나 실행 오류를 보고 호출을 고치는 에이전트의 성능은 이 점수로 판단할 수 없다.
