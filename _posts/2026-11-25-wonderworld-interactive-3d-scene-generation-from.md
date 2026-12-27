---
title: "WonderWorld: Interactive 3D Scene Generation from a Single Image"
seo_title: "WonderWorld 논문 리뷰: 사진 한 장에서 시작하는 대화형 3D 장면"
date: 2026-11-25 21:06:34 +0900
permalink: /posts/wonderworld-interactive-3d-scene-generation-from/
categories:
  - AI
  - Paper Review
tags: [paper-review, 3d-scene-generation, gaussian-splatting, depth-diffusion, novel-view-synthesis]
description: "WonderWorld는 이미지 한 장에서 시작해 카메라 이동과 텍스트 입력으로 연결된 3D 장면을 생성한다. 단일 뷰의 가우시안 표면 요소와 기존 장면의 부분 깊이 안내로 생성 비용과 장면 경계의 왜곡을 줄인다."
related: [ldm]
paper:
  authors: "Hong-Xing Yu, Haoyi Duan, Charles Herrmann, William T. Freeman, Jiajun Wu"
  venue: "CVPR 2025"
  presentation: "Highlight"
  institutions: ["Stanford University", "MIT"]
  notable_authors: ["William T. Freeman", "Jiajun Wu"]
  code: "https://kovenyu.com/WonderWorld/"
---

## 카메라 위치에서 새 장면을 이어 붙이는 생성 루프

WonderWorld는 이미지 한 장으로 시작해 사용자가 카메라를 옮기고 텍스트로 내용을 지정하면 3D 장면을 추가한다. 장면마다 전경·배경·하늘을 분리해 가려진 영역을 채우고, 각 유효 픽셀에 이미지에서 추정한 기하를 바탕으로 가우시안 표면 요소를 배치한다. 새 장면의 깊이를 추정할 때는 기존 장면이 보이는 픽셀의 렌더링 깊이를 조건으로 써서 깊이 정합을 유도하고 장면 사이의 이음새를 완화한다.

![입력 이미지와 카메라 경로에 따라 이어서 생성한 3D 장면](/assets/img/posts/wonderworld-interactive-3d-scene-generation-from/figure1.jpg){: w="700" }
_그림 1. 사용자가 텍스트로 장면의 내용을 정하고, 파노라마형 경로나 산책 경로처럼 카메라를 움직여 장면을 배치한다._

[WonderJourney](/posts/wonderjourney-going-from-anywhere-to-everywhere/)는 기존 장면과 새 장면 사이의 빈 곳을 메우려고 여러 시점의 이미지를 합성한다. LucidDreamer는 여러 시점을 생성하고 깊이를 정렬한 뒤 그 뷰에 맞춰 3D 표현을 최적화한다. WonderWorld는 단일 뷰의 각 레이어에서 가려진 부분을 채우고 픽셀에 정렬된 기하 추정값으로 3D 표현을 초기화해 이 비용을 줄인다.

시스템은 입력 이미지 $I_0$에서 첫 장면을 만든다. 기존 장면을 확장할 때는 사용자가 정한 카메라 위치에서 기존 장면의 색과 깊이를 렌더링한다. 텍스트 조건 외부 채우기(outpainting) 모델은 렌더링에서 비어 있는 영역을 채워 새 장면 이미지 $I_{\mathrm{scene}}$를 만든다. 시스템은 이 이미지를 레이어로 나누고 3D 표현으로 바꾼다. 나중에 연결할 독립 장면도 생성할 수 있다. 저자들은 탐색 중인 장면을 실시간으로 렌더링하면서 새 장면을 생성하는 두 작업을 단일 GPU에서 함께 지원한다고 보고한다.

식 (4)에서 대규모 언어 모델(LLM)은 지시 프롬프트 $\mathcal J$와 사용자 입력 $\mathcal U$를 받아 전경 객체 설명 $\mathcal F$, 배경 설명 $\mathcal B$, 스타일 설명 $\mathcal S$로 이루어진 장면 설명을 만든다. 시스템은 이 설명을 외부 채우기의 텍스트 조건으로 사용한다. 구현은 Stable Diffusion Inpaint를 외부 채우기, 배경·하늘의 내부 채우기(inpainting), 텍스트 기반 이미지 생성에 사용한다.

![초기 장면 생성부터 카메라 이동과 깊이 안내를 거쳐 새 장면을 추가하는 흐름](/assets/img/posts/wonderworld-interactive-3d-scene-generation-from/figure2.jpg){: w="800" }
_그림 2. 새 카메라에서 렌더링한 색은 이미지 확장의 입력이 되고, 렌더링한 깊이는 새 장면의 깊이 추정을 안내한다._

## 깊이 경계로 전경을 고르고 그 뒤의 배경을 채운다

장면 이미지는 $I_{\mathrm{scene}}\in[0,1]^{3\times H\times W}$인 RGB 이미지다. 전경·배경·하늘 이미지 $I_{\mathrm{fg}}, I_{\mathrm{bg}}, I_{\mathrm{sky}}$도 같은 크기이며, 각 레이어의 유효 픽셀은 $H\times W$ 이진 마스크로 표시한다. Fast LAyered Gaussian Surfels(FLAGS)는 이 유효 픽셀로 레이어마다 가우시안 표면 요소(surfel)를 만든다. 렌더링할 때는 식 (3)처럼 세 레이어의 표면 요소를 합친다.

깊이 지도 $D$에서 공간 그래디언트의 크기 $\lVert\nabla D_{h,w}\rVert_2$가 임계값 $T$를 넘는 픽셀을 깊이 경계 마스크 $\mathbf E$에 표시한다. OneFormer가 분할한 객체 마스크 집합을 $\{O_k\}$라 하면, 식 (5)는 $\lVert O_k\odot\mathbf E\rVert>0$인 객체 마스크를 모두 합쳐 전경 마스크 $M_{\mathrm{fg}}$를 만든다. $\odot$는 원소별 곱이다. 깊이 경계와 겹친 객체의 **전체 마스크**가 선택되므로 전경 이미지 $I_{\mathrm{fg}}=I_{\mathrm{scene}}\odot M_{\mathrm{fg}}$에는 객체 내부의 색도 남는다.

| 레이어 | 유효 마스크 | 가려진 부분을 채우는 방식 |
|---|---|---|
| 배경 | $M_{\mathrm{bg}}=1-M_{\mathrm{vis}}$. $M_{\mathrm{vis}}$는 OneFormer가 찾은 가시 하늘 영역이다. | 장면 이미지의 $M_{\mathrm{fg}}$ 위치를 배경·스타일 프롬프트 $\{\mathcal B,\mathcal S\}$로 채운 뒤 $M_{\mathrm{bg}}$를 적용한다. |
| 하늘 | $M_{\mathrm{sky}}=1$. 하늘 기하는 장면을 둘러싼 돔이다. | 장면 이미지의 $1-M_{\mathrm{vis}}$ 위치를 하늘·스타일 프롬프트로 채운다. |

생성 시점에 전경 뒤에 가려져 있던 부분도 별도의 3D 배경 레이어에 들어가므로, 카메라를 옮겨 가림이 풀리면 해당 배경을 렌더링할 수 있다.

## 픽셀 깊이와 법선으로 가우시안을 표면에 놓는다

FLAGS의 표면 요소 하나는 중심 $\mathbf p\in\mathbb R^3$, 방향 쿼터니언 $\mathbf q$, 접평면의 두 스케일 $s_x,s_y$, 불투명도 $o$, 시점에 무관한 RGB 색 $\mathbf c$를 가진다. $\mathbf q$에 대응하는 회전 행렬을 $\mathbf Q\in\mathbb R^{3\times3}$라 하면, 3D 위치 $\mathbf x$에서의 커널과 공분산은 식 (1), (2)와 같다.

$$
G(\mathbf x)
=\exp\left(-\tfrac12(\mathbf x-\mathbf p)^\top
\mathbf\Sigma^{-1}(\mathbf x-\mathbf p)\right),
\qquad
\mathbf\Sigma
=\mathbf Q\,\operatorname{diag}(s_x^2,s_y^2,\epsilon^2)\,\mathbf Q^\top.
$$

식 (1)에 식 (2)를 대입하고 $\mathbf a=\mathbf Q^\top(\mathbf x-\mathbf p)$로 쓰면 지수부는 $-\tfrac12[(a_x/s_x)^2+(a_y/s_y)^2+(a_z/\epsilon)^2]$가 된다. $s_x,s_y$는 표면을 따라 커널이 퍼지는 범위를 조절한다. $\epsilon\ll\min(s_x,s_y)$로 두면 법선 방향으로 이동할수록 커널이 빠르게 작아지면서도 두께가 조금 남는다. 렌더링에는 [3D Gaussian Splatting](/posts/3d-gaussian-splatting-for-real-time-radiance-fie/)(3DGS)과 같은 미분 가능한 3D→2D 투영과 알파 블렌딩을 쓴다.

각 레이어의 유효 픽셀에 표면 요소를 하나씩 배치하고 해당 픽셀의 RGB로 색을 초기화한다. 픽셀 좌표를 $(u,v)$, 단안 추정 깊이를 $d$, 카메라 내부 행렬을 $\mathbf K$, 현재 카메라의 회전과 이동을 각각 $\mathbf R,\mathbf T$라 하면 식 (6)이 월드 좌표의 중심을 정한다.

$$
\mathbf p=\mathbf R^{-1}\left(d\,\mathbf K^{-1}[u,v,1]^\top-\mathbf T\right).
$$

식 (6)을 정리하면 $\mathbf R\mathbf p+\mathbf T=d\,\mathbf K^{-1}[u,v,1]^\top$이다. 오른쪽은 픽셀을 깊이 $d$로 역투영한 카메라 좌표이며, 왼쪽은 월드 좌표를 카메라 좌표로 옮기는 변환이다. 이 방향에 맞춰 Marigold Normal로 추정한 카메라 좌표계 법선 $\mathbf n_{\mathrm{cam}}$도 $\mathbf n=\mathbf R^{-1}\mathbf n_{\mathrm{cam}}$으로 월드 좌표계에 옮긴다.

식 (7)은 단위 법선 $\mathbf n$을 표면 요소의 세 번째 축에 놓고, 위쪽 단위 벡터 $\mathbf u=[0,1,0]^\top$와의 외적으로 접평면의 두 축을 잡는다.

$$
\mathbf Q_z=\mathbf n,\qquad
\mathbf Q_x=\frac{\mathbf u\times\mathbf n}{\lVert\mathbf u\times\mathbf n\rVert},
\qquad
\mathbf Q_y=\frac{\mathbf n\times\mathbf Q_x}{\lVert\mathbf n\times\mathbf Q_x\rVert}.
$$

$\mathbf n$이 $\mathbf u$와 평행하면 식 (7)의 첫 외적이 0이 되어 $\mathbf Q_x$를 정규화할 수 없다.

크기 초기화는 인접 픽셀이 3D 표면에서 얼마나 떨어져 있는지에 맞춘다. 이미지의 픽셀 간격을 1로 두면 논문의 표면 샘플링 간격은 $T_N=d/(f\cos\theta)$다. $f$는 초점 거리이고, $\theta$는 표면 법선과 이미지 평면 법선 사이의 각도다. 논문은 가우시안의 유효 주파수 $1/(2ks_x)$를 나이퀴스트 한계 $1/(2T_N)$에 맞춘다. 두 값을 같게 두면 $s_x=T_N/k$가 되고, 식 (8)은 이를 축별 초점 거리와 각도로 표현한다.

$$
s_x=\frac{d}{kf_x\cos\theta_x},\qquad
s_y=\frac{d}{kf_y\cos\theta_y},\qquad k=\sqrt{2}.
$$

$\cos\theta_x$는 같은 좌표계의 두 법선을 XoZ 평면에 투영한 뒤 구한 코사인이다. 양의 코사인이 0에 가까워질수록 초기 스케일이 커진다. 스케일이 너무 작으면 시점을 옮길 때 표면 요소 사이에 구멍이 나타나고, 너무 크면 화면 공간의 겹침이 늘어 최적화가 느려진다. 가우시안 꼬리가 겹치는 상태에서 매개변수를 미세 조정할 그래디언트를 확보하도록 불투명도는 $o=0.1$로 초기화한다.

![평행한 표면과 경사진 표면에서의 샘플링 간격](/assets/img/posts/wonderworld-interactive-3d-scene-generation-from/figure3.png){: w="500" }
_그림 3. 같은 픽셀 간격이라도 표면의 깊이와 기울기에 따라 표면 위의 샘플링 간격이 달라진다._

하늘은 $I_{\mathrm{sky}}$를 목표로 먼저 최적화한다. 논문은 이 단계에서 픽셀 오차와 구조적 비유사도를 반영하는 마스크 광도 손실 $0.8L_1+0.2L_{\mathrm{D\text{-}SSIM}}$을 사용한다. 하늘을 고정한 뒤 배경을 최적화할 때는 합성 이미지 $M_{\mathrm{bg}}\odot I_{\mathrm{bg}}+M_{\mathrm{vis}}\odot I_{\mathrm{sky}}$가 목표다. 마지막으로 하늘과 배경을 고정하고 $I_{\mathrm{scene}}$에 맞춰 전경을 최적화한다.

논문은 Adam 100회 반복을 보고한다. 갱신 대상은 불투명도·방향·스케일이다. 색과 중심 위치는 초기값에 고정되고 밀도화(densification)도 생략한다. 따라서 초기 깊이에서 생긴 중심 위치 오차는 이 최적화 단계 이후에도 남는다.

## 겹치는 픽셀의 깊이 오차로 잠재 확산을 안내한다

이미지를 자연스럽게 이어 채워도, 새 이미지에서 추정한 깊이가 기존 장면과 겹치는 영역에서 달라지면 렌더링에 이음새가 생긴다. 새 카메라에서 렌더링한 기존 기하의 깊이를 $D_{\mathrm{guide}}\in\mathbb R^{H\times W}$, 기존 기하가 보이는 픽셀을 표시한 마스크를 $M_{\mathrm{guide}}\in\{0,1\}^{H\times W}$라 하자. WonderWorld는 새 이미지 $I_{\mathrm{scene}}$과 이 부분 깊이를 함께 조건으로 삼아 $p(D_{\mathrm{scene}}\mid I_{\mathrm{scene}},D_{\mathrm{guide}},M_{\mathrm{guide}})$에서 깊이를 얻는 문제로 다룬다.

기반 모델인 Marigold Depth는 무작위 잠재 깊이 $\mathbf d_T$에서 시작한다. 시간 단계 $t$마다 이미지 조건부 U-Net이 노이즈를 예측하고, 노이즈 제거를 반복한 뒤 [VAE](/posts/auto-encoding-variational-bayes/) 디코더가 최종 잠재값 $\mathbf d_0$을 깊이 지도로 바꾼다. 깊이 안내는 재학습 없이 이 추론 과정에 기존 기하와의 오차를 반영한다.

식 (11)에서 $D_{t-1}$은 해당 단계에서 미리 디코딩한 깊이 지도(pre-decoded depth map)이고, $\mathbf d_t$는 현재 잠재 깊이다. 오차는 픽셀 공간에서 계산하고, 그래디언트는 현재 잠재값에 대해 구한다.

$$
\mathbf g_t=\nabla_{\mathbf d_t}
\left\lVert
D_{t-1}\odot M_{\mathrm{guide}}
-D_{\mathrm{guide}}\odot M_{\mathrm{guide}}
\right\rVert^2.
$$

오차를 직접 계산하는 범위는 마스크로 지정한 가시 영역이다. 안내 가중치 $s_t$를 곱한 그래디언트 $\mathbf g_t$로 U-Net의 노이즈 예측을 보정한다.

$$
\hat{\boldsymbol\epsilon}_t=\operatorname{UNet}(\mathbf d_t,I_{\mathrm{scene}},t)-s_t\mathbf g_t.\tag{10}
$$

보정된 예측 $\hat{\boldsymbol\epsilon}_t$를 노이즈 제거 루틴에 넣어 다음 잠재 깊이를 구한다.

$$
\mathbf d_{t-1}=\operatorname{Denoise}(\mathbf d_t,t,\hat{\boldsymbol\epsilon}_t).\tag{9}
$$

마스크 밖의 깊이도 새 이미지에 조건화한 같은 확산 과정에서 추정한다. 논문은 깊이 안내를 초기 장면의 지면 깊이 보정에도 사용한다.

![잠재 깊이 노이즈 제거에 기존 기하와의 깊이 오차를 추가하는 과정](/assets/img/posts/wonderworld-interactive-3d-scene-generation-from/figure4.jpg){: w="700" }
_그림 4. 안내 깊이 확산은 픽셀 공간에서 비교한 깊이 오차를 잠재 공간의 노이즈 제거에 반영한다._

## 단일 A6000에서 비교한 장면 생성 시간과 새 시점 품질

논문은 도시·캠퍼스·자연·판타지에 걸친 실제 및 합성 이미지 예제 4개에서 각각 장면 7개를 생성해 총 28개 장면을 비교했다. 각 방법에 같은 시작 이미지와 프롬프트를 주고 고정 파노라마 경로를 사용했다. 먼 시점에서 기준선의 왜곡이 크게 나타나 기준선에 한해 카메라 거리를 조금 줄였으며, 실행에는 각 기준선의 공식 코드를 사용했다.

_표 1. 단일 A6000 GPU에서 새 장면 하나를 생성하는 데 걸린 시간._

| 방법 | 장면 생성 시간(초) |
|---|---:|
| WonderJourney | 749.5 |
| LucidDreamer | 798.1 |
| Text2Room | 766.9 |
| WonderWorld | 9.5 |

저자들은 FLAGS 단일 레이어의 최적화가 1초 미만이라고 보고한다. 장면 생성에서 가장 많은 시간을 차지하는 부분은 외부 채우기, 레이어 내부 채우기, 깊이·법선 추정에 쓰이는 확산 모델의 추론이다.

새 시점 평가는 장면마다 격자 형태로 배치한 시점 9곳의 렌더링을 사용했다. [CLIP](/posts/transferable-visual-models-from-natural-language/) 점수(CS)는 장면 프롬프트와 렌더링의 의미 정합도를, CLIP 일관성(CC)은 각 뷰와 중앙 뷰의 이미지 임베딩 간 코사인 유사도를 측정한다. CLIP-IQA+와 Q-Align은 이미지 품질, CLIP Aesthetic은 미적 품질 지표다.

_표 2. 고정 파노라마 경로에서 생성한 장면의 새 시점 렌더링 평가._

| 방법 | CS ↑ | CC ↑ | CLIP-IQA+ ↑ | Q-Align ↑ | CLIP Aesthetic ↑ |
|---|---:|---:|---:|---:|---:|
| WonderJourney | 27.34 | 0.9544 | 0.6443 | 2.7170 | 5.6007 |
| LucidDreamer | 26.72 | 0.8972 | 0.5260 | 2.7355 | 5.2935 |
| Text2Room | 24.50 | 0.9035 | 0.5620 | 2.6495 | 5.5244 |
| WonderWorld | 29.47 | 0.9948 | 0.6512 | 3.6411 | 5.9543 |

조감 렌더링을 쌍으로 제시한 두 대안 강제 선택(two-alternative forced choice, 2AFC) 평가에서는 총 204건의 응답을 수집했다.

_표 3. 각 기준선과의 조감 렌더링 비교에서 WonderWorld를 선택한 비율._

| 비교 대상 | WonderWorld 선호율 |
|---|---:|
| WonderJourney | 98.5% |
| LucidDreamer | 98.6% |
| Text2Room | 98.0% |

정성 비교에서는 LucidDreamer가 사전에 정해진 장면 범위 밖으로 확장하는 데 제약을 보였고, 생성 경계에서 기하가 크게 왜곡됐다. 실내 장면으로 학습한 깊이 내부 채우기 모델을 쓰는 Text2Room은 실외 예제에서 어려움을 보였다. WonderWorld의 데모에서는 파노라마형 경로와 산책 경로를 모두 사용했으며, 같은 시작 이미지에서 프롬프트를 바꿔 장면 내용과 스타일을 달리했다. [코드와 인터랙티브 데모](https://kovenyu.com/WonderWorld/)

![고정 파노라마 경로에서 비교한 WonderWorld와 세 기준선의 렌더링](/assets/img/posts/wonderworld-interactive-3d-scene-generation-from/figure5.jpg){: w="800" }
_그림 5. 같은 시작 이미지에서 확장한 장면의 공간 배치와 경계 왜곡을 비교한 결과다. 삽입 이미지는 시작 이미지다._

## FLAGS의 초기화·레이어와 깊이 안내를 바꾼 제거 실험

제거 실험(ablation)은 기준선 비교와 같은 평가 절차를 따른다.

_표 4. 세 변형과 전체 모델의 새 시점 렌더링 평가._

| 변형 | CS ↑ | CC ↑ | CLIP-IQA+ ↑ | Q-Align ↑ | CLIP Aesthetic ↑ |
|---|---:|---:|---:|---:|---:|
| 기하 기반 초기화·표면 요소 설계 교체 | 27.23 | 0.9836 | 0.6153 | 3.5236 | 5.7284 |
| 단일 레이어 사용 | 27.32 | 0.9922 | 0.6298 | 3.5288 | 5.7139 |
| 깊이 안내 제거 | 26.89 | 0.9936 | 0.6327 | 3.6011 | 5.7854 |
| WonderWorld | 29.47 | 0.9948 | 0.6512 | 3.6411 | 5.9543 |

첫 변형은 같은 추정 깊이에서 출발해 FLAGS의 표면 요소 설계와 기하 기반 초기화를 MipSplatting을 적용한 3DGS로 대체한다. 최적화 반복을 늘려 생성 시점의 PSNR을 전체 모델과 맞췄는데도 새 시점에는 앨리어싱이 남았다. 원문 그림 6에서는 잔디와 보도가 맞닿는 부분에 이 차이가 드러난다.

단일 레이어 변형은 전경 뒤에 가려진 내용을 별도 레이어로 채우는 경로를 잃는다. 논문은 세 레이어를 사용했을 때 새 시점 지표와 사람의 선호 평가가 모두 개선됐다고 보고한다.

![단일 레이어와 세 레이어를 사용한 새 시점 렌더링 비교](/assets/img/posts/wonderworld-interactive-3d-scene-generation-from/figure6.jpg){: w="700" }
_그림 7. 단일 레이어를 사용한 왼쪽 결과에서는 지붕선과 석상 뒤쪽에 빈 영역이 드러난다._

깊이 안내를 제거한 변형은 CLIP 일관성 점수가 전체 모델에 가까웠지만 연결 경계에 뚜렷한 이음새가 생겼다. 중앙 뷰와의 이미지 임베딩 유사도가 높아도 장면이 맞닿는 위치의 기하는 어긋날 수 있음을 보여 주는 사례다.

![깊이 안내를 제거한 새 시점과 전체 모델의 경계 비교](/assets/img/posts/wonderworld-interactive-3d-scene-generation-from/figure7.jpg){: w="700" }
_그림 8. 깊이 안내를 제거한 왼쪽 결과에서는 건물 사이의 연결부에 세로로 긴 틈이 나타난다._

## 물체 뒷면과 세부 기하가 제한하는 시점 범위

각 장면은 생성 카메라를 향하는 표면으로 구성된다. 물체의 뒷면이 빠져 있어 새 시점을 합성할 수 있는 범위는 생성 카메라 주변으로 제한된다. 나무처럼 세부 구조가 복잡한 객체는 시점을 옮기면 구멍이나 공중에 뜬 조각이 나타날 수 있다. 저자들은 이 범위에서 WonderWorld를 3D 월드의 대략적인 구조를 빠르게 잡는 대화형 프로토타이핑 도구로 제시한다. 개별 객체의 형상을 완성하거나 세부를 보강하는 작업에는 별도의 3D 객체 생성이나 더 느린 고충실도 모델을 후속 방향으로 제안한다.
