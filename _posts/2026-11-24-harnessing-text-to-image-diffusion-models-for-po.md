---
title: "Harnessing Text-to-Image Diffusion Models for Point Cloud Self-Supervised Learning"
seo_title: "PointSD 논문 리뷰: Stable Diffusion으로 점군 백본 사전학습하기"
date: 2026-11-24 00:07:09 +0900
permalink: /posts/harnessing-text-to-image-diffusion-models-for-po/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, self-supervised-learning, stable-diffusion, cross-modal-learning]
description: "PointSD는 포인트 클라우드로 Stable Diffusion에 조건을 주고, 렌더링에서 추출한 특성에 3D 백본을 정렬해 사전학습한다."
related: [ldm, ddpm]
paper:
  authors: "Yiyang Chen, Shanshan Zhao, Lunhao Duan, Changxing Ding, Dacheng Tao"
  venue: "ICCV 2025"
  presentation: "Poster"
  institutions: ["South China University of Technology", "Alibaba International Digital Commerce Group", "Pazhou Lab", "Nanyang Technological University"]
  code: "https://github.com/wdttt/PointSD"
---

## 3D 점 복원에서 렌더링 이미지의 잡음 예측으로

PointSD는 텍스트-이미지 확산 모델(text-to-image diffusion model)인 Stable Diffusion(SD)의 시각 표현을 포인트 클라우드(point cloud) 백본으로 옮기는 자기지도 학습(self-supervised learning) 방법이다. 먼저 포인트 클라우드에서 얻은 토큰을 조건으로 같은 객체의 렌더링 이미지에 추가한 잡음을 예측하도록 SD의 조건 경로를 학습한다. 다음으로 잡음을 추가하지 않은 렌더링에서 SD 특성을 추출하고, 별도의 3D 백본이 이 특성에 맞춰 객체를 표현하도록 학습한다.

Point-BERT와 Point-MAE는 가려진 정보를 복원하는 과제로 포인트 클라우드 표현을 학습한다. PointDif는 3D 특성을 조건으로 점을 복원하는 확산 모델을 사용한다. PointSD의 저자들은 사용 가능한 3D 데이터의 규모가 확산 모델의 학습을 제약한다고 보고, 대규모 이미지 데이터로 사전학습한 SD를 활용한다. ULIP 계열은 CLIP을 통해 점·이미지·텍스트 표현을 정렬한다. PointSD는 포인트 클라우드와 같은 객체의 렌더링을 짝지어 모달리티를 연결하며, 사전학습에 객체의 클래스 레이블을 사용하지 않는다.

이미지의 잡음을 예측하는 과정에서는 형상뿐 아니라 질감에 관한 정보도 학습 신호에 들어온다. 그림 1은 낮은 확산 스텝에서는 주로 질감을, 높은 스텝에서는 형상까지 복원하는 예를 보여 준다.

![낮은 확산 스텝과 높은 확산 스텝에서 복원되는 이미지 정보의 차이](/assets/img/posts/harnessing-text-to-image-diffusion-models-for-po/figure1.jpg){: w="700" }
_그림 1. 순방향 과정에서 잡음이 늘어나면 질감이 먼저 흐려지고 이후 형상도 흐려진다._

## 포인트 토큰이 U-Net의 키와 값을 바꾸는 경로

포인트 클라우드를 $P$, 같은 객체의 원본 렌더링을 $X_0$이라 하자. $X_t$는 확산 스텝 $t\in[0,T]$에서 얻은 잡음 입력이고, $\epsilon$은 추가한 가우시안 잡음이다. 잡음 예측기 $\epsilon_\theta$는 $X_t$, 스텝 $t$, 조건 $c$를 받아 잡음을 추정한다. 식 (1)은 실제 잡음과 예측값 차이의 L2 노름을 제곱하고 그 기댓값을 손실로 삼는다.

$$
L_{\mathrm{denoising}}
=
\mathbb{E}_{X_0,\,\epsilon\sim\mathcal{N}(0,1),\,t,\,c}
\left\|\epsilon-\epsilon_\theta(X_t,t,c)\right\|_2^2.
$$

PointSD는 식 (3)의 3D 인코더 $g$로 조건 토큰열 $H=g(P)$를 만든다. 기존 SD에서는 CLIP 텍스트 인코더의 출력이 조건 $c$에 들어간다. PointSD는 이 자리에 $H$를 넣어 이미지 경로가 포인트 클라우드를 참조하게 한다. 교차 어텐션(cross-attention)을 정의한 식 (4)에서 $z$는 U-Net의 중간 표현이고, $W_q$, $W_k$, $W_v$는 각각 쿼리·키·값의 투영 행렬이다.

$$
\begin{aligned}
\operatorname{Attention}(Q,K,V)
&=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt d}\right)V,\\
Q&=zW_q,\qquad K=cW_k,\qquad V=cW_v.
\end{aligned}
$$

식 (4)에 $c=H$를 대입하면 쿼리 $Q$는 이미지 경로에서, 키 $K=HW_k$와 값 $V=HW_v$는 포인트 조건에서 온다. $Q$와 $K$의 특성 차원이 같고 이미지 쿼리가 $n_z$개, 조건 토큰이 $n_H$개라면 내적 행렬 $QK^\top$의 크기는 $n_z\times n_H$다. 점수를 스케일링 인자 $\sqrt d$로 나눈 뒤 조건 토큰 축으로 소프트맥스(softmax)를 적용하면, 이미지 위치마다 포인트 토큰의 값 벡터를 가중합할 수 있다.

1단계에서는 $g$와 교차 어텐션의 $W_k$, $W_v$를 학습하고 $W_q$를 포함한 나머지 U-Net 파라미터는 고정한다. 잡음 예측 오차를 통해 포인트 토큰과 키·값 투영을 기존 이미지 경로에 맞춘다.

## 잡음을 추가하지 않은 렌더링에서 얻는 정렬 목표

VPD는 잡음을 추가하지 않은 이미지와 클래스 텍스트를 SD에 넣고 U-Net의 업샘플링 특성을 2D 인식 과제에 활용한다. PointSD의 2단계에서는 잡음을 추가하지 않은 렌더링 $X$를 입력으로 쓰고, 같은 객체의 포인트 토큰 $H=g(P)$를 조건으로 전달한다. 논문의 방법 절은 이때 SD의 마지막 다운샘플링 층에서 얻는 표현을 정렬 목표 $R_X$로 정의한다.

식 (2)의 $R_P=f(P)$는 3D 백본 $f$가 만든 표현이다. 투영기(projector) $s$가 이를 $R_X$와 같은 특성 공간으로 옮기면, 식 (5)에서 두 표현 사이의 제곱 거리를 계산할 수 있다.

$$
L_{\mathrm{alignment}}=\left\|s(R_P)-R_X\right\|_2^2.
$$

2단계에서는 1단계에서 학습한 키·값 투영을 포함해 SD와 $g$를 고정하고 $f$와 $s$를 학습한다. $f$는 1단계 인코더 $g$와 같은 구조를 쓰며, 가중치는 2단계에서 처음부터 학습한다.

![포인트 조건을 학습하는 1단계와 SD 특성에 3D 백본을 정렬하는 2단계](/assets/img/posts/harnessing-text-to-image-diffusion-models-for-po/figure2.jpg){: w="800" }
_그림 2. PointSD의 두 단계 사전학습. 분홍색은 학습 대상, 파란색은 고정된 경로를 나타낸다._

## 포인트 패치를 섞을 때 렌더링도 함께 잇는다

두 포인트 클라우드 $P$, $P'$와 각각에 대응하는 렌더링 $X$, $X'$를 짝으로 준비한다. 식 (6)에서 이진 마스크 $M$은 어느 샘플의 점을 취할지 정하고, $\odot$는 원소별 곱을 뜻한다. 구현에서는 점을 패치로 묶은 뒤 패치 단위로 섞는다. 식 (7)의 $\cup$는 두 렌더링을 너비 방향으로 이어 붙이는 연산이다.

$$
\begin{aligned}
\tilde P &= M\odot P+(1-M)\odot P',\\
\tilde X &= X\cup X'.
\end{aligned}
$$

두 단계 모두 균등분포 $U(0,1)$에서 $\alpha$를 뽑는다. 식 (8)과 식 (9)는 $\alpha>0.5$일 때 증강 쌍 $(\tilde P,\tilde X)$을, $\alpha\leq0.5$일 때 원본 쌍 $(P,X)$을 사용한다. 증강 쌍의 조건 토큰 $\tilde H=g(\tilde P)$는 혼합 포인트 클라우드에서 얻는다. 포인트 클라우드와 렌더링을 한 쌍으로 선택하면 섞인 포인트 클라우드에 원본 렌더링 하나를 대응시켜 두 입력의 객체 구성이 어긋나는 경우를 피할 수 있다.

```text
선택한 포인트 클라우드에서 g로 조건 토큰을 만든다.

1단계
  선택한 렌더링에 스텝 t의 잡음을 더한다.
  잡음이 들어간 렌더링과 조건 토큰으로 잡음을 예측해 식 (1)의 오차를 계산한다.

2단계
  선택한 렌더링을 잡음 추가 없이 조건 토큰과 함께 SD에 전달해 목표 특성을 얻는다.
  선택한 포인트 클라우드를 f와 s에 통과시켜 식 (5)의 오차를 계산한다.
```

## ShapeNet 사전학습과 ScanObjectNN 분류 비용

사전학습에는 55개 범주의 약 52,470개 객체를 담은 ShapeNet을 사용한다. 객체마다 1,024점을 샘플링하고 최근접 이웃(k-nearest neighbors, KNN)으로 32점씩 모은 그룹 64개를 구성한다. 이미지는 ULIP에서 제공한 객체당 30장의 RGB 렌더링을 사용하며 시점 간격은 12도다. $g$와 $f$는 임베딩 차원 384, 블록 12개, 어텐션 헤드 6개의 Transformer다. 투영기 $s$는 임베딩 차원 768, 블록 3개, 헤드 12개를 사용한다.

SD v1.5를 사용했으며, 두 단계 모두 AdamW와 코사인 학습률 스케줄을 적용했다. 초기 학습률은 0.000125, 전체 배치 크기는 128, 최대 학습 에폭은 300이며 처음 10에폭은 워밍업에 사용했다. 기본 설정에서 1단계의 $t$는 $[500,1000]$에서 무작위로 뽑는다. 논문은 사전학습에 장당 메모리 24GB인 NVIDIA RTX 4090 두 장을 사용했고 약 18시간이 걸렸다고 보고한다.

다운스트림 과제에서는 사전학습한 3D 백본에 예측 헤드를 붙이고 두 모듈을 함께 미세조정한다.

ScanObjectNN의 OBJ-ONLY는 객체만 포함하고, OBJ-BG에는 배경도 들어간다. PB-T50-RS는 바운딩 박스에 50% 이동과 회전·스케일 변환을 적용한 설정이다. 저자들은 ScanObjectNN 분류에서 2,048점을 샘플링하고 학습에 회전 증강을 사용했다. ModelNet40 분류에서는 입력을 1,024점으로 고정했다.

표 1은 ScanObjectNN의 세 설정과 ModelNet40의 분류 정확도(%)를 비교한다. 미세조정 시간은 단일 RTX 4090에서 PB-T50-RS를 학습한 시간이다. 표 1과 표 2의 †는 사전학습에 클래스 레이블을 사용한 방법을 뜻한다.

| 방법 | 파라미터 (M) | FLOPs (G) | 미세조정 시간 (h) | OBJ-BG | OBJ-ONLY | PB-T50-RS | ModelNet40 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Transformer, 지도학습 | 22.1 | — | — | 79.9 | 80.6 | 77.2 | 91.4 |
| Point-BERT | 22.1 | 4.8 | 2.0 | 87.43 | 88.12 | 83.07 | 92.7 |
| Point-MAE | 22.1 | 4.8 | 2.0 | 90.02 | 88.29 | 85.18 | 93.2 |
| PointDif | 22.1 | 4.8 | 2.0 | 93.29 | 91.91 | 87.61 | — |
| Point-FEMAE | 27.4 | 14.2 | 3.1 | 95.18 | 93.29 | 90.22 | 94.0 |
| ReCon† | 43.6 | 5.3 | 7.0 | 95.18 | 93.63 | 90.63 | 94.1 |
| PointSD | 22.1 | 4.8 | 2.0 | 95.18 | 93.63 | 90.08 | 93.7 |

PointSD는 PointDif와 표에 보고된 파라미터 수, FLOPs, 미세조정 시간이 같으며 ScanObjectNN 세 설정에서 정확도가 높다. PB-T50-RS에서 차이는 2.47퍼센트포인트다. PointSD는 ReCon의 약 절반에 해당하는 파라미터로 OBJ-BG와 OBJ-ONLY에서 같은 정확도를 기록했다. PB-T50-RS와 ModelNet40에서는 ReCon과 Point-FEMAE의 정확도가 더 높았다.

## 소수 예제 분류와 실내 검출로 옮긴 객체 표현

ModelNet40 소수 예제 학습(few-shot learning)에서는 5개 또는 10개의 클래스를 고르고, 클래스당 10개 또는 20개의 샘플로 학습한다. 테스트에는 클래스마다 학습에 쓰지 않은 샘플 20개를 사용한다. 표 2의 값은 독립 실험 10회의 정확도 평균 ± 표준편차다.

| 방법 | 5-way 10-shot (%) | 5-way 20-shot (%) | 10-way 10-shot (%) | 10-way 20-shot (%) |
|---|---:|---:|---:|---:|
| Point-FEMAE | 97.2 ± 1.9 | 98.6 ± 1.3 | 94.0 ± 3.3 | 95.8 ± 2.8 |
| ReCon† | 97.3 ± 1.9 | 98.9 ± 1.2 | 93.3 ± 3.9 | 95.8 ± 3.0 |
| PointSD | 97.7 ± 1.8 | 99.0 ± 0.9 | 93.8 ± 3.6 | 95.9 ± 2.6 |

PointSD는 논문에서 비교한 네 설정 중 세 곳에서 가장 높은 평균 정확도를 기록했다. 10-way 10-shot에서는 Point-FEMAE의 평균이 가장 높았다.

PointSD의 실내 객체 검출 실험에서는 3DETR 백본을 ShapeNet에서 사전학습한 뒤 ScanNetV2에서 미세조정했다. 표 4의 $AP_{0.5}$는 IoU 임계값 0.5에서의 평균 정밀도다.

| 방법 | 사전학습 데이터셋 | $AP_{0.5}$ |
|---|---|---:|
| 3DETR | — | 37.9 |
| Point-BERT | ScanNet-Medium | 38.3 |
| MaskPoint | ScanNet-Medium | 40.6 |
| TAP | ShapeNet | 41.4 |
| PointSD | ShapeNet | 42.4 |

ShapeNet으로 사전학습한 두 방법 중 PointSD가 TAP보다 높은 값을 기록했다. Point-BERT와 MaskPoint는 평가 데이터셋인 ScanNetV2의 부분집합인 ScanNet-Medium에서 사전학습했다.

## 객체 단위 정렬이 ShapeNetPart에서 남긴 격차

ShapeNetPart 부품 분할은 객체마다 2,048점을 샘플링해 평가했다. 표 3은 클래스 평균 IoU와 인스턴스 평균 IoU를 각각 보고한다.

| 방법 | 클래스 평균 IoU (%) | 인스턴스 평균 IoU (%) |
|---|---:|---:|
| Transformer, 지도학습 | 83.4 | 84.7 |
| Joint-MAE | 85.4 | 86.3 |
| I2P-MAE | 85.2 | 86.8 |
| PointSD | 84.5 | 86.1 |

PointSD는 지도학습 Transformer 기준선보다 클래스 평균에서 1.1퍼센트포인트, 인스턴스 평균에서 1.4퍼센트포인트 높았다. 클래스 평균에서는 Joint-MAE, 인스턴스 평균에서는 I2P-MAE가 앞섰다. 저자들은 이 격차의 가능한 이유로 감독 신호의 공간 단위를 든다. PointSD가 객체 단위 표현을 정렬하는 데 비해, 패치 단위 복원은 부품 분할에서 요구하는 점별 예측에 국소 학습 신호를 더 직접적으로 줄 수 있다는 해석이다.

## 포인트 조건과 특성 정렬이 PB-T50-RS에 준 변화

제거 실험은 ScanObjectNN의 PB-T50-RS 분류 정확도를 비교한다. 표 5에서는 2단계에서 사용하는 SD 조건을 바꿨다.

| 2단계 SD 조건 | 정확도 (%) |
|---|---:|
| 조건 없음 (`zero`) | 89.31 |
| 클래스 텍스트 (`cls`) | 89.42 |
| 포인트 클라우드 (`pc`) | 90.08 |

클래스 텍스트를 추가했을 때보다 1단계에서 학습한 포인트 조건을 썼을 때 정확도가 더 높았다. 저자들은 클래스 단위 텍스트가 개별 객체의 렌더링과 충분히 대응하지 않을 수 있다고 해석한다.

표 6에서 포인트 패치 혼합에 이미지 결합을 더했을 때의 개선 폭은 포인트 패치만 섞었을 때보다 컸다. 두 모달리티의 입력을 함께 증강하는 설계를 뒷받침하는 결과다.

| 증강 방식 | 정확도 (%) |
|---|---:|
| 증강 없음 | 88.86 |
| 포인트 패치 혼합 | 89.07 |
| 포인트 패치 혼합과 이미지 결합 | 90.08 |

표 8은 사전학습에 사용한 2D 특성 추출 모델을 바꾼 결과다. CLIP은 이미지 인코더만 사용했다.

| 특성 추출 모델 | 정확도 (%) |
|---|---:|
| DINO-ViT-B/8 | 89.38 |
| MAE-ViT-L/16 | 88.72 |
| CLIP-ViT-B 이미지 인코더 | 89.35 |
| SD v1.5 | 90.08 |

SD v1.5를 사용한 구성이 이 비교에서 가장 높은 정확도를 얻었다. 저자들은 ShapeNet 일부 범주의 t-SNE 시각화에서 포인트 조건을 넣은 SD v1.5의 특성이 클래스별로 더 잘 구분됐다고 보고한다.

표 9는 1단계의 확산 스텝 범위와 2단계 정렬의 유무를 함께 비교한다.

| 1단계에서 $t$를 뽑는 범위 | 1단계만 적용 (%) | 2단계 정렬까지 적용 (%) |
|---|---:|---:|
| $[0,500]$ | 87.30 | 88.58 |
| $[0,1000]$ | 88.06 | 89.31 |
| $[500,1000]$ | 88.45 | 90.08 |

높은 스텝 구간은 정렬 유무에 관계없이 세 구간 중 가장 높은 정확도를 기록했다. 2단계 정렬을 추가하면 세 구간에서 모두 정확도가 올라갔다.

저자들은 당시 최신 사전학습 방법과 비슷한 수준에 머문 성능을 한계로 들고, 모델 구조, 마스킹, 모달리티 간 결합에서 발전한 기법을 PointSD에 접목하는 방향을 제안한다.
