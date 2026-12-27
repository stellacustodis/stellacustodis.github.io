---
title: "InstaScene: Towards Complete 3D Instance Decomposition and Reconstruction from Cluttered Scenes"
seo_title: "InstaScene 논문 리뷰: 복잡한 장면에서 3D 물체 분리·복원하기"
date: 2026-11-24 17:25:50 +0900
permalink: /posts/instascene-towards-complete-3d-instance-decompos/
categories:
  - AI
  - Paper Review
tags: [paper-review, gaussian-splatting, instance-segmentation, 3d-reconstruction, diffusion]
description: "InstaScene은 가우시안 래스터화를 추적해 복잡한 장면에서 개별 물체를 분리한다. 분리된 물체의 렌더링과 깊이로 확산 모델을 유도하고, 생성 뷰와 원래 관측으로 물체의 기하와 외관을 함께 정제한다."
related: [difix3d-improving-3d-reconstructions-with-single, genpc-zero-shot-point-cloud-completion-via-3d-ge]
paper:
  authors: "Zesong Yang, Bangbang Yang, Wenqi Dong, Chenxuan Cao, Liyuan Cui, Yuewen Ma, Zhaopeng Cui, Hujun Bao"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["Zhejiang University", "ByteDance"]
  url: "https://zju3dv.github.io/instascene/"
---

## 색을 합성한 가중치로 인스턴스 특징을 렌더링한다

복잡한 장면에서 물체 하나를 분리하면 촬영 때 가려졌던 표면이 비어 있을 수 있다. InstaScene은 2D 가우시안 스플래팅(2D Gaussian Splatting, 2DGS)의 렌더링 경로를 추적해 물체를 분리한다. 분리된 물체의 렌더링과 깊이로 확산 모델을 유도하고, 생성한 뷰와 원래 관측을 함께 사용해 장면에 다시 배치할 수 있도록 물체의 기하와 외관을 보완한다.

비전·언어 모델의 의미 특징은 같은 종류의 물체가 반복될 때 개별 인스턴스를 혼동할 수 있다. 이미지 간 마스크를 영상 추적으로 연결하는 방식도 가림이 심해 물체가 여러 프레임에서 끊겨 보이면 감독 신호가 불안정해진다. InstaScene은 카메라 자세가 주어진 RGB 이미지들로 2DGS 장면을 먼저 복원하고, 여러 뷰의 렌더링에 공통으로 기여하는 가우시안을 마스크 대응의 근거로 삼는다.

2DGS의 가우시안은 3D 공간에 놓인 평면 원반이다. 식 (1)에서 $\mathbf p_k$는 원반의 중심, $\mathbf t_u,\mathbf t_v$는 접평면의 두 축, $\mathbf s_u,\mathbf s_v$는 축별 스케일이다. 로컬 좌표 $\mathbf u=(u,v)$의 3D 위치 $P(u,v)$와 그 좌표에서의 가우시안 응답 $\mathcal G(\mathbf u)$는 각각 식 (1), (2)로 주어진다.

$$
P(u,v)=\mathbf p_k+\mathbf s_u\mathbf t_u u+\mathbf s_v\mathbf t_v v,
\qquad
\mathcal G(\mathbf u)=\exp\left(-\frac{u^2+v^2}{2}\right).
$$

식 (3), (4)는 픽셀 $\mathbf x$의 광선과 만나는 가우시안을 깊이순으로 합성한다. 두 식의 공통 가중치를 $w_i(\mathbf x)$로 묶을 수 있다. $\alpha_i$는 $i$번째 가우시안의 불투명도이며, $\mathcal G_i(\mathbf u(\mathbf x))$는 광선이 해당 원반과 만나는 로컬 위치에서의 응답이다.

$$
w_i(\mathbf x)=\alpha_i\mathcal G_i(\mathbf u(\mathbf x))
\prod_{j=1}^{i-1}\left(1-\alpha_j\mathcal G_j(\mathbf u(\mathbf x))\right).
$$

앞의 두 인자는 해당 가우시안의 불투명도와 위치별 응답을 결합한다. 뒤의 곱은 앞쪽 가우시안을 통과하고 남은 투과율(transmittance)이다. 식 (3)은 이 가중치를 뷰에 따른 색 $\mathbf c_i$에 곱해 합산하고, 식 (4)는 같은 방식으로 인스턴스 특징 $\mathbf f_i^{3d}$를 합산한다. 특징장을 학습할 때는 가우시안마다 16차원 특징을 무작위로 초기화하고 나머지 가우시안 속성을 고정한다. 픽셀 특징에도 색을 렌더링할 때와 같은 깊이 순서와 가림 관계가 반영된다.

## 마스크의 래스터화에 기여한 가우시안으로 뷰 간 합의를 계산한다

EntitySeg가 각 프레임에서 범주에 구애받지 않는 2D 인스턴스 마스크를 만든다. 프레임 $I_i$의 마스크 $m_{i,j}$에 대해, InstaScene은 마스크 안 픽셀의 래스터화(rasterization)에 기여하면서 투과율이 $0.5$를 넘는 가우시안을 모아 공간 트래커(spatial tracker) $P_{i,j}$를 구성한다. 이 투과율은 $w_i$에 들어가는 누적 곱에 해당한다.

한 트래커가 다른 프레임에서 보이는지는 그 점의 30%가 해당 프레임의 래스터화에 기여하는지를 기준으로 판단한다. 포함 조건은 트래커 점의 80%가 비교 프레임의 한 트래커 안에 나타나는 것이다. 식 (5)의 뷰 합의율(view consensus rate)은 두 트래커가 모두 포함 조건을 만족한 프레임 수 $N_{\mathrm{contain}}$을 두 트래커가 모두 가시성 조건을 만족한 프레임 수 $N_{\mathrm{vis}}$로 나눈 값이다.

$$
\mathcal C(P_{i,j},P_{k,l})=
\frac{N_{\mathrm{contain}}(P_{i,j},P_{k,l})}
{N_{\mathrm{vis}}(P_{i,j},P_{k,l})}.
$$

공동 가시 프레임이 있는 쌍에서 이 비율이 $0.9$를 넘으면 두 마스크를 같은 인스턴스로 묶을 수 있다. 한 트래커가 비교 프레임 하나의 여러 트래커와 동시에 교차하고 가시 프레임들에서 일관되게 나타나면, 원래 마스크를 여러 물체가 합쳐진 과소분할(under-segmentation)로 판정해 제거한다. 이렇게 묶고 걸러낸 2D 마스크는 인스턴스별 뷰 간 감독에 사용한다. 같은 인스턴스의 트래커 점을 합친 뒤에는 DBSCAN으로 부유점(floaters)을 걸러 전역 3D 마스크를 만든다.

## 성긴 3D 마스크와 조밀한 2D 마스크로 같은 특징장을 학습한다

DBSCAN은 부유점과 함께 물체에 속하는 일부 가우시안도 제거할 수 있다. 전역 3D 마스크는 여러 뷰에서 인스턴스를 구분하는 기준을 제공하고, 필터링된 2D 마스크는 전역 마스크에서 빠진 영역에 픽셀 단위 감독을 제공한다. 식 (4)가 가우시안 특징을 픽셀 특징으로 합성하므로, 픽셀에서 계산한 손실도 가우시안 특징 학습에 반영된다.

![원시 2D 마스크와 전역 3D 마스크, 두 감독 신호를 결합한 결과 비교](/assets/img/posts/instascene-towards-complete-3d-instance-decompos/figure2.jpg){: w="700" }
_그림 2. 왼쪽 원시 2D 마스크의 감독 결과에서는 이웃 물체의 특징이 섞이고, 가운데 전역 3D 마스크의 감독 결과에서는 물체 일부가 빠진다. 오른쪽은 두 감독 신호를 결합한 결과다._

식 (6)에서 $\mathcal F$는 인스턴스 레이블이 붙은 특징 표본의 모음이다. $N$은 인스턴스 수, $S_i$는 인스턴스 $i$의 표본 집합, $f_i^j$는 그 $j$번째 표본이다. $\bar f_k$는 인스턴스 $k$의 평균 특징, $\phi_k$는 그 인스턴스의 온도(temperature)다.

$$
\mathcal L_{CF}(\mathcal F)=
-\frac{1}{N}
\sum_{i=1}^{N}\sum_{j=1}^{|S_i|}
\log
\frac{\exp(f_i^j\cdot\bar f_i/\phi_i)}
{\sum_{k=1}^{N}\exp(f_i^j\cdot\bar f_k/\phi_k)}.
$$

각 표본은 모든 인스턴스의 평균 특징과 내적한다. 후보별 온도로 내적 점수의 스케일을 조정한 뒤, 정답 인스턴스의 지수 점수를 모든 후보의 지수 점수 합으로 나눈다. 이 비율의 음의 로그를 줄이면 정답 인스턴스의 상대 점수가 높아진다. 내부 합에는 표본별 손실이 하나씩 들어가고, 바깥에서는 전체 합을 인스턴스 수 $N$으로 나눈다.

식 (7)은 이 손실을 세 입력에 적용한다. $\mathbf F_i$는 단일 뷰의 렌더링 특징, $\bar{\mathbf F}_i$는 뷰 간 레이블이 정렬된 인접 프레임의 렌더링 특징 모음, $\mathbf f_i^{3d}$는 프레임 $I_i$에서 보이는 가우시안들의 특징이다. 각 입력의 마스크가 특징 표본의 인스턴스 레이블을 정하고, $\lambda_1,\lambda_2,\lambda_3$가 감독 신호별 비중을 정한다.

$$
\mathcal L_{\mathcal F}=
\lambda_1\mathcal L_{CF}(\mathbf F_i)
+\lambda_2\mathcal L_{CF}(\bar{\mathbf F}_i)
+\lambda_3\mathcal L_{CF}(\mathbf f_i^{3d}).
$$

학습 후에는 전역 3D 마스크 안의 가우시안 특징을 평균해 인스턴스 기준 벡터를 만든다. 각 가우시안의 특징과 이 벡터의 코사인 유사도(cosine similarity)에 $\tau_{\mathrm{seg}}=0.9$를 적용해 인스턴스를 분할한다. 앞서 본 뷰 합의율의 $0.9$는 학습에 사용할 마스크를 군집화하는 기준이다.

## 가림이 적은 조건 뷰로 타깃별 노이즈를 예측한다

분리한 물체의 가려진 표면을 생성하려면 물체의 모습이 잘 드러나는 조건 뷰가 필요하다. InstaScene은 물체를 중심으로 16개 후보 카메라 뷰를 두고, 장면에 의한 가림이 가장 적은 뷰들을 조건으로 고른다. 나머지는 생성으로 보완할 타깃 뷰로 둔다. 선택한 뷰에서 물체를 다시 렌더링하고, 렌더링된 특징에서 얻은 2D 인스턴스 마스크로 배경을 제거한다.

조건 뷰 $k$의 렌더링은 $y^k$, 렌더링 깊이는 $d^k$, 조건 뷰와 타깃 뷰 $n$ 사이의 상대 자세는 $\hat\pi_n^k$다. $x_t^n$은 확산 스텝 $t$에서 타깃 뷰 $n$의 노이즈가 섞인 상태다. 노이즈 예측기 $\epsilon_\theta^n$은 이 상태에 조건 뷰와 상대 자세를 받아 해당 타깃의 노이즈를 예측한다. 식 (8)은 같은 타깃의 $N_k$개 조건별 예측을 평균해 $\bar\epsilon_\theta^n$을 얻고, 확산 스텝별 계수 $\alpha_t,\bar\alpha_t,\beta_t$로 현재 상태와 평균 노이즈의 스케일을 조정해 다음 디노이징 상태를 구한다.

$$
\begin{aligned}
x_{t-1}^n
&=\frac{1}{\sqrt{\alpha_t}}x_t^n
-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\bar\epsilon_\theta^n,\\
\bar\epsilon_\theta^n
&=\frac{1}{N_k}\sum_{k=1}^{N_k}
\epsilon_\theta^n(x_t^n,y^k,\hat\pi_n^k).
\end{aligned}
$$

한 타깃을 한 스텝 갱신할 때 조건 뷰 수만큼 노이즈 예측 항이 들어간다. 여러 방향의 외관 단서가 평균에 반영되며, 관측된 표면의 위치는 깊이 기반 특징 워핑으로 타깃 뷰에 전달한다.

## 렌더링 깊이로 관측된 표면의 잠재 특징을 옮긴다

매 확산 반복에서 조건 뷰의 잠재 특징에 해당 스텝의 노이즈를 더하고, 렌더링 깊이 $d^k$를 사용해 타깃 뷰의 가시 픽셀로 투영한다. 2DGS에서 융합한 메시와 시선 광선이 만나는 지점의 법선을 검사해 뒷면을 가리키는 투영을 버린다. 타깃에서 관측으로 채울 수 없는 부분은 무작위 노이즈에서 시작해 조건 뷰와 워핑된 특징의 영향을 받으며 디노이징된다.

그림 9의 구성 요소 제거 실험에서 단일 뷰 조건은 생성된 의자의 형상이 뷰마다 달라지는 결과를 냈다. 추가 뷰를 번갈아 조건으로 쓰자 비현실적인 형상이 줄었고, 부유점과 뷰 간 불일치는 남았다. 깊이를 이용해 관측 특징을 워핑한 구성에서는 팔걸이와 다리 등 의자의 구조가 생성 뷰 사이에서 더 일관되게 유지됐다.

![의자 생성에서 단일 뷰, 추가 조건 뷰, 기하 기반 특징 워핑 비교](/assets/img/posts/instascene-towards-complete-3d-instance-decompos/figure9.jpg){: w="700" }
_그림 9. 위에서부터 단일 뷰 조건, 추가 뷰를 번갈아 사용한 조건, 기하 기반 특징 워핑까지 적용한 결과다._

생성이 끝나면 원래 관측과 생성 뷰를 함께 사용해 물체의 2DGS를 정제한다. 원래 관측은 이미 보였던 표면과 외관을 유지하도록 제약하고, 생성 뷰는 가려졌던 부분의 감독을 제공한다. 동시 연구인 DP-Recon은 기하를 보완한 뒤 텍스처를 다듬는 순서로 진행한다. InstaScene에서는 두 종류의 뷰를 사용해 기하와 외관을 공동 정제한다.

## LERF-Mask에서 전역 3D 감독에 2D 마스크를 추가한 효과

LERF-Mask 실험은 `figurines`, `teatime`, `waldo-kitchen` 세 장면을 대상으로 한다. 저자들은 각 장면의 인스턴스 정답 마스크를 수작업으로 다시 주석했다. 기준 뷰에서 인스턴스 특징을 추출하고, 타깃 뷰에서 코사인 유사도로 얻은 마스크를 정답과 비교해 평균 교집합 대 합집합 비율(mean Intersection over Union, mIoU)을 계산한다. 비교 방법은 같은 사전 학습 가우시안 장면과 같은 EntitySeg 마스크를 사용했다.

**표 1. LERF-Mask 인스턴스 분할 mIoU (%)**

| 방법 | Figurines | Teatime | Kitchen | 평균 |
| --- | ---: | ---: | ---: | ---: |
| LangSplat | 58.1 | 73.0 | 50.7 | 60.6 |
| GSGrouping | 59.0 | 72.3 | 43.1 | 58.1 |
| InstaScene | **85.7** | **93.7** | **77.3** | **85.6** |

Kitchen에서는 LangSplat이 비슷한 병을 개별 인스턴스로 구분하는 데 어려움을 보였다. GSGrouping의 마스크에는 부유점과 누락된 부분이 관찰됐다. ZipNeRF의 정성 비교에서도 InstaScene은 `nyc`의 선반처럼 물체가 가까이 놓이고 서로 가리는 장면에서 개별 물체를 구분했다.

![LERF-Mask 세 장면의 특징 시각화와 예측 마스크 비교](/assets/img/posts/instascene-towards-complete-3d-instance-decompos/figure5.jpg){: w="800" }
_그림 5. 왼쪽부터 기준 RGB, GSGrouping, LangSplat, InstaScene, 정답 마스크다. 각 방법의 두 열은 주성분 분석으로 시각화한 특징과 예측 마스크다._

**표 2. 공간 대조 학습의 감독 신호별 mIoU (%)**

| 감독 신호 | Figurines | Teatime | Kitchen | 평균 |
| --- | ---: | ---: | ---: | ---: |
| 원시 2D 마스크 | 80.3 | 90.1 | 71.2 | 80.5 |
| 전역 3D 마스크 | 81.5 | 88.5 | 67.0 | 79.0 |
| 전역 3D + 필터링된 단일 뷰 2D | 83.9 | 91.4 | 75.4 | 83.6 |
| 전역 3D + 필터링된 단일 뷰 2D + 뷰 간 2D | **85.7** | **93.7** | **77.3** | **85.6** |

원시 2D 마스크에서 전역 3D 마스크 단독 구성으로 바꾸면 Figurines의 점수는 오르고 Teatime과 Kitchen의 점수는 내려간다. 전역 3D 마스크에 필터링된 단일 뷰 마스크를 더하면 세 장면 모두 원시 2D 마스크 구성보다 높은 점수를 얻는다. 뷰 간 2D 감독을 추가하면 세 장면의 점수가 다시 오른다. Kitchen에서 전역 3D 마스크가 놓친 영역을 2D 감독으로 보완하는 효과가 특히 크게 나타난다.

## Replica-CAD에서 비교한 외관 보완과 형상 정렬

Replica-CAD는 스캔 물체를 바탕으로 제작한 합성 데이터셋이다. 단일 뷰 방식인 MVDFusion과 InstantMesh에는 InstaScene이 선별한 후보 가운데 가림이 가장 적고 물체가 가장 넓게 보이는 렌더링 뷰를 입력했다. 다중 뷰 방식인 SpaRP에는 InstaScene과 동일한 조건 뷰를 사용했다. 외관 지표인 PSNR, SSIM, LPIPS는 뷰 선택 단계의 조건 뷰(Known)와 생성 대상 뷰(Unknown)에 대해 각각 계산했다. 기하는 복원 형상과 정답 형상 사이의 챔퍼 거리(Chamfer Distance, CD), F1, 체적 IoU로 비교했다.

**표 3. Replica-CAD 인스턴스 복원 비교**

| 구분 | 방법 | PSNR ↑ Known | PSNR ↑ Unknown | SSIM ↑ Known | SSIM ↑ Unknown | LPIPS ↓ Known | LPIPS ↓ Unknown | CD ↓ | F1 ↑ | 체적 IoU ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 원래 복원 | 2DGS | 31.67 | 27.44 | 0.976 | 0.918 | 0.034 | 0.093 | 0.028 | 0.734 | 0.361 |
| 단일 뷰 | MVDFusion | 17.19 | 17.46 | 0.797 | 0.787 | 0.232 | 0.251 | 0.081 | 0.150 | 0.531 |
| 단일 뷰 | InstantMesh | 23.05 | 22.83 | 0.853 | 0.862 | 0.129 | 0.139 | 0.045 | 0.382 | 0.570 |
| 다중 뷰 | SpaRP | 25.09 | 23.03 | 0.881 | 0.868 | 0.112 | 0.129 | 0.037 | 0.406 | 0.590 |
| 다중 뷰 | InstaScene | **32.57** | **29.02** | **0.979** | **0.944** | **0.028** | **0.066** | **0.016** | **0.767** | **0.716** |

원래 2DGS는 세 생성 기준선보다 조건 뷰 PSNR과 형상 F1이 높았고, 체적 IoU는 비교 방법 중 가장 낮았다. InstaScene은 원래 2DGS와 비교해 조건 뷰 PSNR을 높였고, 생성 대상 뷰의 LPIPS를 0.093에서 0.066으로 낮췄다. 복원 형상의 체적 IoU도 0.361에서 0.716으로 올랐다.

실제 장면인 ZipNeRF에서는 물체별 정성 비교를 제시한다. 가죽 스툴의 원래 렌더링에 나타난 광택은 InstaScene 결과에서 일관되게 유지됐다. 찻주전자에서는 다중 뷰를 입력한 SpaRP도 형상을 복원하는 데 어려움을 보였다. 유모차의 비교 결과에는 구멍이나 정렬 오차가 나타났고, InstaScene의 결과에서는 기존에 보였던 외관을 유지하면서 가려진 영역이 보완됐다.

어느 조건 뷰에서도 보이지 않는 표면은 생성 사전분포(generative prior)의 추정에 의존한다. Replica-CAD에서는 복원한 물체를 정답 형상과 비교했고, ZipNeRF에서는 실제 장면의 관측과 생성 결과가 이어지는 모습을 정성적으로 평가했다. 저자들은 움직이는 물체, 투명한 물체, 반사가 강한 물체를 분해할 수 없다고 밝힌다. 시간축을 포함하는 4D 표현과 물리 기반 표현을 이러한 경우에 적용하는 방향을 제안한다.
