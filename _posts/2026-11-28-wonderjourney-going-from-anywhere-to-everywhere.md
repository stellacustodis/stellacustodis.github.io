---
title: "WonderJourney: Going from Anywhere to Everywhere"
seo_title: "WonderJourney 논문 리뷰: 카메라를 따라 이어지는 3D 장면 생성"
date: 2026-11-28 08:06:48 +0900
permalink: /posts/wonderjourney-going-from-anywhere-to-everywhere/
categories:
  - AI
  - Paper Review
tags: [paper-review, 3d-generation, point-cloud, outpainting, vision-language-model]
description: "WonderJourney는 이미지 한 장이나 텍스트 설명에서 출발해 카메라 궤적을 따라 이어지는 3D 장면을 생성한다. 장면 설명과 점군을 연결하는 이미지 확장, 깊이 정렬, 가림 보정의 작동 방식을 살펴본다."
related: [ldm]
paper:
  authors: "Hong-Xing Yu, Haoyi Duan, Junhwa Hur, Kyle Sargent, Michael Rubinstein, William T. Freeman, Forrester Cole, Deqing Sun, Noah Snavely, Jiajun Wu, Charles Herrmann"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Stanford University", "Google Research"]
  notable_authors: ["William T. Freeman", "Jiajun Wu"]
---

## 하나의 카메라 궤적으로 서로 다른 3D 장소 잇기

WonderJourney는 이미지 한 장이나 텍스트 설명에서 출발해 하나의 카메라 궤적을 따라 서로 다른 3D 장면을 생성한다. 대규모 언어 모델(large language model, LLM)이 다음 장소에 등장할 개체와 배경을 제안하면, 시각 생성 모듈은 기존 장면을 새 시점에서 렌더링하고 비어 있는 영역을 채워 색상 점군(colored point cloud)을 확장한다. 완성된 점군을 궤적을 따라 렌더링하면 카메라가 여러 장소를 통과하는 영상을 얻을 수 있다.

Infinite Nature와 InfiniteNature-Zero가 다룬 연속 시점 생성(perpetual view generation)은 현재 시점에서 다음 시점을 반복해 만들어 자연 풍경을 확장한다. 텍스트로 구동되는 SceneScape는 텍스처 메시(textured mesh)를 점진적으로 늘려 하나의 긴 장면을 구성한다. TaleCrafter처럼 LLM이 만든 이야기에 따라 장면별 영상을 생성하는 방법은 서로 다른 장소를 클립 사이의 컷으로 연결한다.

WonderJourney의 과제는 카메라가 이동하면서 장소와 개체가 달라져도 장면이 자연스럽게 이어지도록 만드는 것이다. 다음 장소에 어울리는 개체를 선택하려면 장면의 의미가 필요하고, 카메라가 움직일 때 무엇이 가려지고 드러나는지를 계산하려면 기존 장면의 기하가 필요하다. 장면 설명은 새로 등장할 내용을 지정하고, 현재 장면의 점군은 새 시점에도 남아 있을 구조를 제공한다.

## 스타일을 유지하며 다음 장소를 제안하는 장면 기억

입력이 텍스트면 텍스트-이미지 모델로 시작 이미지를 만들고, 입력이 이미지면 시각 언어 모델(vision-language model, VLM)로 시작 장면의 설명을 얻는다. 실험에서는 텍스트로부터 시작 이미지를 만드는 데 DALL-E 3를 사용했다. 이렇게 얻은 이미지와 설명을 바탕으로 장면 설명 생성, 시각 생성, 시각 검증을 반복한다.

![입력 짝짓기, 장면 설명 생성, 시각 생성, 시각 검증의 연결 구조](/assets/img/posts/wonderjourney-going-from-anywhere-to-everywhere/figure2.jpg){: w="800" }
_그림 2. 마을 이미지와 다음 장면의 설명으로 눈 덮인 마을을 생성한다. VLM이 생성 이미지에서 사전에 지정한 효과를 감지하면 후보를 다시 생성한다._

시작 장면의 인덱스를 $0$으로 두고, 장면 $i$의 설명을 $\mathcal S_i=\{S,O_i,B_i\}$로 쓴다. $S$는 여정 전체에서 유지하는 스타일이고, $O_i$와 $B_i$는 각각 해당 장면의 개체와 짧은 배경 설명이다. LLM으로 구현한 $g_{\text{description}}$은 다음 장면에 등장할 법한 개체 세 가지와 짧은 배경을 요청하는 지시 $\mathcal J$, 그리고 현재까지의 설명 모음 $\mathcal M_i=\{\mathcal S_0,\ldots,\mathcal S_i\}$를 받는다.

$$
\mathcal S_{i+1}
= g_{\text{description}}(\mathcal J,\mathcal M_i).
\tag{1}
$$

새로운 설명 $\mathcal S_{i+1}$을 기억에 추가하면 이후 단계에서도 앞서 등장한 장소와 개체를 조건으로 쓸 수 있다.

$$
\mathcal M_{i+1}
= \mathcal M_i \cup \{\mathcal S_{i+1}\}.
\tag{2}
$$

저자들은 LLM의 자연어 응답에서 품사 필터로 개체를 나타내는 명사와 속성을 나타내는 형용사를 남겼다. 처음부터 구조화된 설명을 출력하도록 요청했을 때보다 자연어 응답을 후처리했을 때 장면이 더 자연스럽게 이어졌다고 보고한다.

## 단안 깊이에서 새 카메라의 빈 영역까지

$I_i$를 현재 장면 이미지, $\mathcal P_{i+1}$을 다음 장면의 색상 점군이라 두면 시각 생성 모듈은 식 (3)으로 표현된다. $g_{\text{visual}}$은 $I_i$에서 기존 구조를 만들고, $\mathcal S_{i+1}$을 새로 채울 영역의 내용과 스타일을 지정하는 조건으로 사용한다.

$$
\mathcal P_{i+1}
= g_{\text{visual}}(I_i,\mathcal S_{i+1}).
\tag{3}
$$

![깊이 추정과 보정, 부분 렌더링, 이미지 확장, 가림 보정을 거쳐 다음 점군을 만드는 과정](/assets/img/posts/wonderjourney-going-from-anywhere-to-everywhere/figure3.jpg){: w="800" }
_그림 3. 위쪽은 현재 장면을 점군으로 옮겨 새 시점의 부분 이미지를 만드는 과정이다. 아래쪽은 빈 영역을 채운 이미지에서 깊이와 가림 순서를 보정하고 중간 시점의 점을 더해 다음 장면의 점군을 만드는 과정이다._

실험에서는 MiDaS v3.1로 한 장의 이미지에서 단안 깊이(monocular depth)를 추정한다. 물체 경계에서는 깊이가 지나치게 완만하게 이어지고, 하늘은 실제보다 가까운 깊이로 추정되는 경향이 있다. WonderJourney는 물체 경계와 하늘의 깊이를 보정한 뒤 핀홀 카메라 모델로 픽셀을 역투영(unprojection)해 점군을 만든다.

높이 $H$, 너비 $W$인 이미지의 깊이 맵 $\texttt{depth}\in\mathbb R_+^{H\times W}$를 단안 깊이 추정값으로 초기화한다. SAM이 만든 $N_s$개의 이진 마스크 $\texttt{seg}_j\in\{0,1\}^{H\times W}$를 면적 내림차순으로 정렬하고 $j=1,\ldots,N_s$ 순서로 처리한다. $\Delta D_j$는 마스크 안에서 깊이의 역수인 시차(disparity)의 최댓값에서 최솟값을 뺀 값이고, $T$는 시차 범위의 임계값이다.

$$
\texttt{depth}[\texttt{seg}_j] \leftarrow
\begin{cases}
\operatorname{median}\bigl(\texttt{depth}[\texttt{seg}_j]\bigr),
& \Delta D_j < T,\\
\texttt{depth}[\texttt{seg}_j],
& \text{그 외}.
\end{cases}
\tag{4}
$$

시차 범위가 임계값보다 작은 마스크에는 깊이 중앙값을 일괄 적용해 카메라를 정면으로 향하는 평면으로 근사한다. 도로처럼 시차 범위가 임계값 이상인 마스크는 해당 단계의 깊이값을 유지한다. 마스크가 겹치면 앞선 마스크에서 바뀐 깊이값이 뒤 마스크의 중앙값 계산에 포함될 수 있다. 3D Ken Burns 연구는 일부 의미 클래스에 정면 평면 모델링을 적용했고, WonderJourney는 다양한 장면과 스타일에 적용할 수 있도록 마스크 내부의 시차 범위를 기준으로 사용한다.

하늘은 OneFormer로 분할해 큰 깊이값을 배정한다. 하늘 경계의 분할 오차가 후속 장면에 누적될 수 있어 경계에 해당하는 점을 제거한다. 멀리 있는 픽셀의 깊이 추정도 불안정하다는 관찰에 따라, 깊이 $F$에 원거리 배경 평면을 두어 그보다 먼 깊이를 제한한다.

현재 카메라 $C_i$에서 간격을 두고 다음 카메라 $C_{i+1}$을 배치한다. 기존 점군을 이 시점에서 렌더링하면 기존 점이 투영된 픽셀과 채워야 할 픽셀이 나뉜 부분 이미지 $\hat I_{i+1}$을 얻는다. 실험에서는 Stable Diffusion으로 구현한 $g_{\text{outpaint}}$를 사용해 다음 장면 설명에 맞춰 빈 영역을 확장(outpainting)한다.

$$
I_{i+1}
= g_{\text{outpaint}}(\hat I_{i+1},\mathcal S_{i+1}).
\tag{5}
$$

부분 이미지에 빈 영역이 작으면 생성기가 기존 이미지를 단순히 연장하고 설명에 포함된 새 개체를 잘 생성하지 않는 경향이 있다. 저자들은 기존 장면의 일부가 새 시점에 남으면서도 새 내용을 그릴 공간이 충분히 생기도록 카메라를 배치했다.

새 이미지 $I_{i+1}$을 생성하면 VLM으로 사진 테두리, 그림 액자, 초점이 맞지 않아 흐릿한 물체처럼 사전에 지정한 효과를 검사한다. 하나라도 검출되면 새 장면 설명을 사용하거나 난수 시드를 바꿔 후보를 다시 생성한다.

## 깊이 정렬과 재렌더링으로 이전 시점의 가림 보존하기

검증을 통과한 이미지의 깊이를 추정하고 보정한 뒤, 새로 채운 픽셀을 역투영해 추가 점군 $\mathcal P'_{i+1}$을 얻는다. 기존 점군 $\mathcal P_i$와 합친 중간 결과는 $\hat{\mathcal P}_{i+1}=\mathcal P_i\cup\mathcal P'_{i+1}$이다. 새 이미지의 추정 깊이를 기존 장면의 기하에 맞추기 위해 깊이 추정기에 정렬 손실을 적용한다.

식 (6)에서 $\mathcal D^*_{\text{bg}}$는 기존 장면 이미지 $I_i$의 배경 픽셀에 대해 기하로 계산한 기준 깊이고, $\mathcal D^*_{\text{fg}}$는 그 외 가시 픽셀의 기준 깊이다. $\mathcal D'_{\text{bg}}$와 $\mathcal D'_{\text{fg}}$는 각각 그 픽셀에 대응하는 추정 깊이다.

$$
\mathcal L_{\text{depth}}
=
\max\bigl(0,\mathcal D^*_{\text{bg}}-\mathcal D'_{\text{bg}}\bigr)
+
\bigl\lVert\mathcal D^*_{\text{fg}}-\mathcal D'_{\text{fg}}\bigr\rVert.
\tag{6}
$$

배경 항은 추정 깊이가 기준보다 작아 배경이 기존 기하보다 가까워졌을 때만 양수가 된다. 그 외 가시 픽셀에는 깊이 차이의 노름을 적용하므로 기준보다 가깝거나 멀어진 오차가 모두 반영된다.

깊이를 정렬한 뒤에도 $C_{i+1}$에서 새로 드러난 영역(disocclusion)의 점이 이전 카메라 $C_i$에서 기존 표면보다 가깝게 투영될 수 있다. 이를 보정하려고 합친 점군을 $C_i$에서 다시 렌더링해 가림 순서가 어긋난 픽셀을 찾는다. 각 픽셀에 투영된 추가 점과 기존 점의 깊이를 같은 시점에서 비교해, 기존 점보다 가까운 추가 점을 모두 가림 표면 뒤로 옮긴다.

최종 점군 $\mathcal P_{i+1}$을 만들 때는 두 장면을 잇는 궤적에도 카메라를 배치한다. 중간 시점에서 부분 이미지를 렌더링하고, 빈 영역을 확장해 얻은 점을 추가하는 과정을 반복해 전환 구간을 보완한다. 다음 생성 단계에 점군을 직접 넘기면 누적된 3D 표현을 보존할 수 있다. 긴 고해상도 궤적에서는 누적된 점이 GPU 메모리를 많이 차지하므로, 논문의 실험에서는 식 (3)처럼 시각 생성 모듈에 현재 장면 이미지를 넘기는 구성을 택했다.

## 서로 다른 출발 장면과 같은 이미지에서 갈라지는 여정

같은 시작 이미지를 사용한 실행에서도 후속 장소와 목적지가 달라졌다. 논문은 30장면까지 이어지는 여정과 시나 하이쿠처럼 사용자가 제공한 전체 텍스트로 여정을 안내하는 사례를 부록에서 소개한다. [WonderJourney 프로젝트 페이지](https://kovenyu.com/WonderJourney/)

![안뜰 사진과 블록풍 마을 이미지에서 각각 여러 경로로 이어지는 생성 결과](/assets/img/posts/wonderjourney-going-from-anywhere-to-everywhere/figure4.jpg){: w="700" }
_그림 4. 왼쪽의 출발 이미지마다 오른쪽에 여러 여정을 행으로 배치했다._

서로 다른 입력을 사용한 예시에서는 도시를 그린 그림이 수변과 실내로 이어지고, 저택을 묘사한 텍스트에서는 응접실과 서재가 이어진다.

![사진, 그림, 텍스트를 출발점으로 생성한 장면 시퀀스](/assets/img/posts/wonderjourney-going-from-anywhere-to-everywhere/figure5.jpg){: w="700" }
_그림 5. 서로 다른 입력에서 생성한 여정의 렌더링이다. 위 두 행은 실제 사진에서 출발한다._

## 자연 사진과 텍스트 기반 비교에서의 영상 선호도

평가에는 저자들이 촬영한 사진, 온라인에서 구한 저작권 제약 없는 사진, 생성 예시를 사용했다. 자연 사진으로 학습한 InfiniteNature-Zero와는 실사풍 자연 이미지만 사용해 비교했고, 텍스트 기반 SceneScape와는 스타일이 다른 예시 3개를 사용했다. 영상은 각 방법의 카메라 궤적 설정을 따랐다.

참가자는 총 400명으로 비교 대상별로 200명씩 참여했다. 나란히 제시된 두 영상의 좌우 위치를 무작위로 정하고, 한 번에 한 평가 항목에 대해 둘 중 하나를 고르게 했다. 참가자 한 명당 질문은 12개였다. 표 1의 각 셀은 해당 비교와 평가 항목에서 WonderJourney 영상이 선택된 비율이다.

| 비교 대상 | 여정 내 장면 다양성 | 시각 품질 | 장면 복잡도 | 전반적 흥미도 |
|---|---:|---:|---:|---:|
| InfiniteNature-Zero | 92.7% | 94.9% | 91.5% | 88.6% |
| SceneScape | 88.8% | 83.4% | 80.0% | 90.3% |

WonderJourney는 두 비교 모두 네 항목에서 더 자주 선택됐다. 이 선호도에는 각 방법이 만든 장면의 구성과 영상에 담긴 카메라 이동 경로가 함께 반영된다.

그림 6의 자연 풍경 예시에서 WonderJourney는 산과 물이 있는 출발 장면을 집이 모인 마을과 등산객이 있는 산길로 확장한다. 우키요에풍 마을 예시에서 SceneScape는 뒤쪽 시점으로 갈수록 처음 장면이 벽면의 그림처럼 보이는 동굴형 공간을 만들고, WonderJourney는 마을에서 꽃이 핀 물가로 이어지는 장면을 생성한다.

![실사풍 자연 이미지와 우키요에풍 마을 텍스트를 사용한 방법별 생성 결과](/assets/img/posts/wonderjourney-going-from-anywhere-to-everywhere/figure6.jpg){: w="700" }
_그림 6. 위쪽은 실사풍 자연 이미지로 InfiniteNature-Zero와 비교한 결과이고, 아래쪽은 우키요에풍 마을을 묘사한 텍스트로 SceneScape와 비교한 결과다._
