---
title: "ConsistNet: Enforcing 3D Consistency for Multi-view Images Diffusion"
seo_title: "ConsistNet 논문 리뷰: 다중 시점 이미지 생성의 3D 일관성"
date: 2026-11-25 22:56:59 +0900
permalink: /posts/consistnet-enforcing-3d-consistency-for-multi-vi/
categories:
  - AI
  - Paper Review
tags: [paper-review, latent-diffusion, multi-view-generation, novel-view-synthesis, 3d-consistency]
description: "ConsistNet은 동결된 Zero123-XL의 시점별 디코더 특징을 월드 복셀에 정렬하고, 광선을 따라 다시 모아 여러 시점의 이미지 생성을 연결한다. Google Scanned Objects에서 고도별 품질과 실행 시간, 삽입 위치와 생성 시점 수에 따른 차이를 살펴본다."
related: [ldm, ddim]
paper:
  authors: "Jiayu Yang, Ziang Cheng, Yunfei Duan, Pan Ji, Hongdong Li"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Tencent", "Australian National University"]
  code: "https://github.com/JiayuYANG/ConsistNet"
---

## 독립 시점 생성에서 생기는 표면 불일치

Zero123-XL은 참조 이미지의 [CLIP](/posts/transferable-visual-models-from-natural-language/) 임베딩과 목표 시점의 상대 카메라 자세를 조건으로 받아 새 시점의 이미지(novel view)를 합성한다. 각 생성 경로가 같은 참조 이미지를 사용하면 물체의 종류와 외관을 유지하는 데 도움이 된다. 각 경로가 독립적으로 동작하면 한 시점에서 형성된 표면 특징이 다른 시점의 디노이징에 전달되지 않아, 같은 물체를 그린 이미지들에서도 표면 구조가 어긋날 수 있다.

다중 시점 확산 모델들은 서로 다른 방식으로 시점 간 정보를 공유한다. MVDream은 고정된 시점 집합에서 시점 축 어텐션(attention)을 적용한다. MVDiffusion은 알려진 장면 기하를 바탕으로 카메라 투영을 이용한다. SyncDreamer는 여러 시점의 잠재 이미지를 U-Net 외부에서 3D 볼륨으로 모아 디노이징에 사용한다. ConsistNet은 동결된 Zero123-XL의 디코더에서 중간 특징을 공통 월드 복셀에 정렬해 정보를 교환하고, 그 결과를 각 카메라의 광선을 따라 2D 특징으로 돌려보낸다. 이 과정은 카메라 파라미터를 사용하며, 명시적인 픽셀 대응이나 표면 깊이 예측 없이 동작한다.

## 시점마다 노이즈를 더하고 디코더에서 특징을 교환한다

잠재 확산 모델(latent diffusion model, [LDM](/posts/ldm/))은 변분 오토인코더(variational autoencoder, [VAE](/posts/auto-encoding-variational-bayes/))로 이미지를 잠재 공간 $\mathcal Z$에 압축한다. $\mathbf{x}_0\in\mathcal Z$를 깨끗한 잠재, $\mathbf{x}_t$를 확산 스텝 $t$에서 노이즈가 섞인 잠재라 하자. 논문의 식 (1)은 정방향 과정의 사후분포 $q(\mathbf{x}_{t-1}\mid\mathbf{x}_0,\mathbf{x}_t)$에서 학습된 역전이 $p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t)$로의 KL 발산에 각 스텝마다 $q$에 대한 기댓값 $\mathbb E_q$를 취한 뒤, $t=2$부터 마지막 스텝 $T$까지 더한다. 사후분포는 깨끗한 잠재를 알고 있을 때 한 스텝을 되돌리는 기준을 제공하고, 학습된 역전이는 현재 잠재로 이를 근사한다.

논문은 이 최적화를 스텝별 노이즈 예측으로 구현한다. 식 (2)는 정방향 과정에서 더한 노이즈 $\epsilon$과 U-Net의 예측 $\epsilon_\theta(\mathbf{x}_t,t)$ 사이의 제곱 오차를 최소화한다.

$$
L=\mathbb E_{\mathbf{x}_0,\epsilon,t}
\left\|\epsilon-\epsilon_\theta(\mathbf{x}_t,t)\right\|_2^2.
$$

다중 시점 학습에서는 각 카메라 시점의 잠재에 독립적인 노이즈를 더한다. 디노이징 중에는 디코더의 중간 특징을 교환하므로 각 시점의 노이즈 예측은 같은 스텝에 처리하는 다른 시점들의 특징에도 의존한다. 식 (3)의 다중 시점 손실은 이렇게 얻은 예측을 실제로 더한 노이즈와 비교한다. 저자들은 Zero123-XL을 동결한 채 이 손실로 ConsistNet 블록을 종단 간 학습한다.

식 (4)의 $x_t^i$는 확산 스텝 $t$에서 카메라 시점 $i$에 대응하는 디코더의 중간 특징 맵이다. $N$은 생성할 카메라 시점의 수다. ConsistNet 블록 $\mathcal M$은 같은 확산 스텝과 디코더 위치에서 모은 $N$개 특징을 받아 각 시점의 맵에 더할 잔차를 계산한다.

$$
x_t^i \leftarrow x_t^i+
\mathcal M\bigl(i,\{x_t^j\mid j=1,\ldots,N\}\bigr).
$$

이 갱신을 구현할 때는 갱신 전 특징 집합으로 모든 시점의 잔차를 계산한 뒤, 각 잔차를 대응하는 특징에 더한다. 시점을 순회하며 갱신된 특징을 다음 잔차 계산에 사용하면 식 (4)의 우변에 들어가는 입력 집합이 순회 순서에 따라 달라진다.

Zero123-XL은 각 디노이징 스텝에서 참조 이미지의 잠재와 목표 시점의 노이즈 잠재를 이어 붙여 U-Net에 넣는다. 논문의 최종 구성은 ConsistNet을 디코더 블록 뒤에 삽입해, 디코더가 낮은 해상도에서 높은 해상도로 진행하는 동안 시점 간 정보를 교환한다.

## 같은 월드 복셀에서 시점별 특징을 비교한다

한 ConsistNet 블록 안에서는 확산 스텝 표기를 생략해 카메라 시점 $i$의 2D 특징 맵을 $x^i$라 하자. 시점 집계(view aggregation)는 모든 카메라에 공통인 월드 좌표계에서 복셀(voxel)마다 특징을 모은다. 복셀 $P$를 카메라 $i$의 이미지 평면에 투영하고, 해당 위치에서 $x^i$를 이중선형 보간(bilinear interpolation)으로 읽는다. 같은 광선 위의 여러 복셀이 하나의 이미지 좌표에 투영되므로, 이 정렬은 각 카메라에서 특징을 읽을 위치를 정하는 데 쓰인다. 실제 표면의 점유와 가시성을 판단하려면 투영 좌표 이상의 정보가 필요하다.

식 (5)에서 $\Pi_i^{-1}$는 이 역투영 연산이다. $v_{\mathrm{cam}}^i$는 카메라 $i$를 기준으로 각 복셀의 관측 방향과 투영 깊이를 담은 고정 볼륨이다. 이를 사인·코사인 위치 인코딩으로 바꾼 뒤, 역투영한 특징과 채널 방향으로 이어 붙여 시점별 볼륨 $v^i$를 만든다. $\oplus$는 특징 연결을 뜻한다.

$$
v^i=\Pi_i^{-1}(x^i)\oplus\operatorname{PosEncode}(v_{\mathrm{cam}}^i).
$$

같은 복셀 $P$에 정렬된 $N$개 시점의 특징을 토큰으로 삼아 다중 헤드 자기 어텐션(multi-head self-attention)을 적용한다. 식 (6)을 시점별 입출력이 드러나도록 다시 쓰면 다음과 같다.

$$
\bigl(\bar v^1[P],\ldots,\bar v^N[P]\bigr)
=
\operatorname{Attention}_{\mathrm{view}}
\bigl(v^1[P],\ldots,v^N[P]\bigr).
$$

뒤따르는 3D 합성곱은 각 출력 볼륨에서 공간적으로 이웃한 복셀의 정보를 처리한다.

## 카메라 광선의 깊이 후보를 2D 잔차로 모은다

광선 집계(ray aggregation)는 시점 집계와 3D 합성곱을 거친 월드 볼륨을 각 카메라의 절두체(camera frustum)로 옮긴다. 카메라 $i$의 각 픽셀에 대응하는 광선을 따라 가까운 깊이 $d_{\mathrm{near}}$와 먼 깊이 $d_{\mathrm{far}}$ 사이를 균일하게 샘플링하고, 각 위치의 볼륨 특징을 삼중선형 보간(trilinear interpolation)으로 읽는다. 식 (7)의 $\operatorname{Warp}_i$가 이 연산을 나타낸다. 여기에 카메라 깊이 $d_{\mathrm{cam}}^i$의 위치 인코딩을 결합한 뒤 광선별 깊이 축에서 어텐션을 적용한다.

$$
\tilde v^i=
\operatorname{Attention}\bigl(
  \operatorname{Warp}_i(\bar v^i)
  \oplus\operatorname{PosEncode}(d_{\mathrm{cam}}^i)
\bigr).
$$

식 (8)의 교차 어텐션(CrossAttention)은 원래 2D 특징 맵 $x^i$를 질의로 사용해, 각 광선에서 $d_{\mathrm{near}}$부터 $d_{\mathrm{far}}$까지 샘플링한 깊이별 특징 $\tilde v^i[d]$를 픽셀당 하나의 특징으로 집계한다. 이 연산으로 월드 복셀에서 교환한 정보가 카메라별 2D 특징 맵으로 돌아간다.

마지막으로 픽셀별 다층 퍼셉트론(multilayer perceptron, MLP)을 거쳐 식 (4)의 잔차를 만든다. 저자들은 ControlNet을 따라 잔차층의 가중치를 0으로 초기화한다. 학습되는 구성 요소는 시점 집계망, 광선 집계망, 마지막 MLP다.

## Google Scanned Objects의 고도별 품질과 실행 시간

저자들은 Objaverse로 학습과 검증을 진행했다. 장면의 바운딩 박스 수를 기준으로 여러 물체가 담긴 샘플을 걸러내고, 물체마다 주변에 균일하게 배치된 시점에서 $256\times256$ 이미지 16장을 렌더링했다. 각 물체의 모든 뷰에는 최대 30° 범위에서 무작위로 고른 하나의 양의 고도각을 적용했다. 동결된 Zero123-XL에 블록을 붙여 AdamW와 학습률 $3\times10^{-5}$로 85,000회 학습했으며, A100 40GB 8장에서 46시간이 걸렸다.

평가에서는 추가 미세조정 없이 Google Scanned Objects 전체에 같은 체크포인트를 적용했다. 물체별로 렌더링 이미지 한 장을 참조로 사용해 주변의 16개 시점을 생성하고, 고도 0°, 15°, 30°에서 비교했다. ConsistNet의 추론은 A100 40GB 한 장에서 [DDIM](/posts/ddim/) 50스텝으로 수행했다. 비교군은 독립적으로 시점을 생성하는 Zero123-XL, Zero123-XL의 유도 신호로 점수 증류 샘플링(Score Distillation Sampling, SDS) 손실을 적용해 신경 방사장([NeRF](/posts/nerf-representing-scenes-as-neural-radiance-fiel/))을 최적화하는 [DreamFusion](/posts/dreamfusion-text-to-3d-using-2d-diffusion/), 그리고 공식 추론 코드와 체크포인트를 사용한 SyncDreamer다.

표 1의 LPIPS_Alex와 LPIPS_VGG는 각각 AlexNet과 VGG의 특징을 사용해 생성 이미지와 정답 렌더 사이의 지각적 거리를 잰다. SSIM과 MS-SSIM은 구조적 유사도를, PSNR은 최대 신호 대 잡음비를 나타낸다.

| 고도 | 모델 | LPIPS_Alex ↓ | LPIPS_VGG ↓ | SSIM ↑ | MS-SSIM ↑ | PSNR ↑ | 실행 시간 ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0° | Zero123-XL | 0.19 | 0.14 | 0.85 | 0.72 | 18.25 | 5초 |
| 0° | DreamFusion + Zero123-XL | 0.22 | 0.16 | 0.87 | 0.72 | 18.53 | 18분 |
| 0° | SyncDreamer | 0.24 | 0.17 | 0.85 | 0.66 | 17.41 | 2분 |
| 0° | ConsistNet + Zero123-XL | 0.15 | 0.11 | 0.89 | 0.82 | 22.75 | 11초 |
| 15° | Zero123-XL | 0.23 | 0.17 | 0.83 | 0.65 | 16.59 | 5초 |
| 15° | DreamFusion + Zero123-XL | 0.23 | 0.16 | 0.85 | 0.69 | 17.76 | 18분 |
| 15° | SyncDreamer | 0.17 | 0.14 | 0.86 | 0.76 | 18.93 | 2분 |
| 15° | ConsistNet + Zero123-XL | 0.12 | 0.09 | 0.90 | 0.86 | 23.93 | 11초 |
| 30° | Zero123-XL | 0.27 | 0.18 | 0.83 | 0.61 | 16.10 | 5초 |
| 30° | DreamFusion + Zero123-XL | 0.14 | 0.12 | 0.88 | 0.84 | 21.53 | 18분 |
| 30° | SyncDreamer | 0.10 | 0.09 | 0.90 | 0.88 | 23.81 | 2분 |
| 30° | ConsistNet + Zero123-XL | 0.11 | 0.09 | 0.90 | 0.86 | 23.67 | 11초 |

ConsistNet은 0°와 15°에서 다섯 이미지 품질 지표 모두 비교군보다 좋은 값을 기록했다. 30°에서는 SyncDreamer가 LPIPS_Alex, MS-SSIM, PSNR에서 앞섰고, LPIPS_VGG와 SSIM은 표의 표시 정밀도에서 같았다. 이 고도에서 실행 시간은 ConsistNet 11초, SyncDreamer 2분이었다. Zero123-XL 단독 실행과 비교하면 세 고도 모두 품질 지표가 개선됐고 실행 시간은 5초에서 11초로 늘었다.

저자들은 Google Scanned Objects의 정성 비교에서 ConsistNet을 붙인 모델이 Zero123-XL 단독 출력보다 시점 간 3D 일관성을 개선했다고 보고했다. 그림 6에서 Zero123-XL은 일부 시점에서 초록색 받침이 파란 원통을 감싸는 형태를 생성한다. ConsistNet을 붙인 결과는 여러 시점에서 받침과 원통이 분리된 배치를 더 잘 유지한다.

![복잡한 형태와 색을 가진 물체의 정답 및 모델별 생성 시점 비교](/assets/img/posts/consistnet-enforcing-3d-consistency-for-multi-vi/figure6.jpg){: w="800" }
_그림 6. Google Scanned Objects의 참조 이미지, 모델별 출력, 정답 렌더._

저자들은 인터넷 이미지와 텍스트-이미지 모델의 출력에서도 새 시점을 생성하는 사례를 제시했다.

![렌더링 평가 세트 밖의 입력으로 생성한 여러 시점](/assets/img/posts/consistnet-enforcing-3d-consistency-for-multi-vi/figure7.jpg){: w="800" }
_그림 7. 각 패널의 첫 열은 참조 이미지이고 나머지 열은 ConsistNet이 생성한 시점이다._

## 디코더 블록 뒤에 삽입했을 때의 품질과 실행 시간

표 2는 Google Scanned Objects에서 ConsistNet을 삽입할 U-Net 경로와 블록 전후 위치를 비교한다.

| 삽입 위치 | LPIPS_Alex ↓ | SSIM ↑ | PSNR ↑ | 실행 시간 ↓ |
|---|---:|---:|---:|---:|
| 인코더만 | 0.14 | 0.87 | 23.14 | 11초 |
| 인코더와 디코더 | 0.11 | 0.91 | 23.69 | 19초 |
| 디코더만 | 0.11 | 0.90 | 23.67 | 11초 |
| 블록 전 | 0.12 | 0.88 | 23.56 | 11초 |
| 블록 후 | 0.11 | 0.90 | 23.67 | 11초 |

디코더에만 삽입한 구성은 인코더에만 삽입한 구성과 실행 시간이 같으면서 세 품질 지표에서 모두 앞섰다. 인코더까지 확장하면 SSIM과 PSNR이 소폭 올랐고 실행 시간은 8초 늘었다. 블록 전후 비교에서는 실행 시간이 같을 때 블록 뒤에 삽입한 쪽의 세 품질 지표가 더 좋았다. 저자들은 이 품질과 실행 시간의 차이를 바탕으로 디코더 블록 뒤를 선택했다.

표 3은 ConsistNet의 백본으로 Zero123과 Zero123-XL을 각각 사용한 결과다.

| 백본 | LPIPS_Alex ↓ | SSIM ↑ | PSNR ↑ | 실행 시간 ↓ |
|---|---:|---:|---:|---:|
| Zero123 | 0.14 | 0.81 | 21.88 | 11초 |
| Zero123-XL | 0.11 | 0.90 | 23.67 | 11초 |

## 생성 시점 수와 디노이징 스텝에 따른 품질 변화

표 4는 Google Scanned Objects에서 생성 시점 수와 디노이징 스텝 수를 바꿔 각각의 영향을 측정한다.

| 변경 항목 | 설정 | LPIPS_Alex ↓ | SSIM ↑ | PSNR ↑ | 실행 시간 ↓ |
|---|---:|---:|---:|---:|---:|
| 시점 수 | 4 | 0.13 | 0.88 | 23.39 | 6초 |
| 시점 수 | 8 | 0.11 | 0.90 | 23.51 | 8초 |
| 시점 수 | 16 | 0.11 | 0.90 | 23.67 | 11초 |
| 디노이징 스텝 | 50 | 0.11 | 0.90 | 23.67 | 11초 |
| 디노이징 스텝 | 100 | 0.11 | 0.91 | 23.68 | 21초 |
| 디노이징 스텝 | 200 | 0.11 | 0.91 | 23.68 | 40초 |

16개에서 8개 시점으로 줄이면 실행 시간은 11초에서 8초로 줄어든다. 표의 표시 정밀도에서 LPIPS_Alex와 SSIM은 같고 PSNR은 소폭 하락한다. 4개에서는 세 품질 지표가 모두 떨어진다. 저자들은 이 결과를 시점 사이에 겹치는 영역이 줄어드는 문제와 연결한다.

디노이징을 50스텝에서 100스텝으로 늘리면 SSIM과 PSNR이 소폭 오르고 실행 시간은 11초에서 21초로 늘어난다. 200스텝에서는 100스텝과 같은 품질 점수가 보고됐으며 실행 시간은 40초였다. 이 실험에서는 50스텝 이후 실행 시간이 늘어나는 데 비해 품질 지표의 변화가 작았다.

## 한 장에서 가려진 표면은 여러 형태로 완성될 수 있다

논문의 그림 8은 포장된 장난감의 옆모습을 참조로 삼아 얻은 두 생성 결과를 정답 렌더와 비교한다. 두 결과는 옆에서 잘 보이지 않는 포장 판의 색과 무늬를 다르게 채운다. 각 결과의 표면이 생성된 시점들 사이에서 일관되더라도, 정답 렌더의 표면과 다르면 이미지 단위 점수는 달라질 수 있다. 저자들은 단일 정답 뷰 집합과의 비교로는 한 장의 참조에 부합하는 여러 완성을 충분히 평가하기 어렵다고 지적하며, 더 적합한 지표 설계를 후속 과제로 남긴다.
