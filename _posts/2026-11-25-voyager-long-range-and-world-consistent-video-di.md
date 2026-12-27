---
title: "Voyager: Long-Range and World-Consistent Video Diffusion for Explorable 3D Scene Generation"
seo_title: "Voyager 논문 리뷰: 일관된 RGB-D 영상으로 탐험 가능한 3D 장면"
date: 2026-11-25 20:59:58 +0900
permalink: /posts/voyager-long-range-and-world-consistent-video-di/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-diffusion, 3d-generation, rgb-d, camera-control]
description: "Voyager는 한 장의 이미지와 카메라 궤적에서 RGB-D 영상을 생성한다. 생성한 장면을 3D 점군으로 보관해 다음 클립의 조건으로 사용하고, 시야 밖으로 나갔던 구조가 다시 나타날 때 그 배치를 이어 간다."
related: [dit, improved-video-vae-for-latent-video-diffusion]
paper:
  authors: "Tianyu Huang, Wangguandong Zheng, Tengfei Wang, Yuhao Liu, Zhenwei Wang, Junta Wu, Jie Jiang, Hui Li, Rynson W.H. Lau, Wangmeng Zuo, and Chunchao Guo"
  venue: "ACM TOG 2025"
  institutions: ["Harbin Institute of Technology", "Tencent", "City University of Hong Kong"]
  url: "https://doi.org/10.1145/3763330"
  code: "https://github.com/Tencent-Hunyuan/HunyuanWorld-Voyager"
---

## 새 시점의 가려짐을 드러내는 부분 깊이

카메라가 처음 보는 영역을 채우는 일과 시야에서 사라졌던 물체를 같은 위치에 다시 보여 주는 일에는 서로 다른 정보가 필요하다. Voyager는 한 장의 이미지와 사용자 지정 카메라 궤적을 받아, 이전에 생성한 장면을 3D 점군(point cloud)으로 보관하고 다음 시점에서 보이는 부분을 비디오 확산 모델의 조건으로 사용한다. 모델은 색상과 깊이가 정렬된 RGB-D 영상을 생성하며, 새로 드러난 영역을 다시 점군에 추가해 장면을 확장한다.

다중 시점 재구성에 기반한 새 시점 합성(novel view synthesis)은 여러 방향에서 관찰한 장면을 활용한다. 한 장의 이미지에서 출발하는 카메라 제어 모델은 관측이 부족한 영역도 생성해야 한다. SEVA처럼 카메라 파라미터를 임베딩으로 주입하면 모델이 카메라의 움직임과 이미지 속 구조의 배치를 함께 학습해야 한다. ViewCrafter와 FlexWorld 등은 입력 시점에서 만든 점군을 목표 시점으로 렌더링해 이 부담을 줄인다. 이렇게 얻은 부분 RGB 이미지에는 빈 영역이 생기며, 복잡한 가려짐(occlusion)에서는 렌더링된 색이 표면의 앞뒤 관계를 잘못 보여 줄 수 있다.

Voyager는 부분 RGB 이미지와 같은 픽셀에 정렬된 부분 깊이 지도를 조건으로 사용한다. 학습 영상의 $k$번째 RGB 프레임을 $I_k$, 깊이 지도를 $D_k$, 카메라 파라미터를 $c_k$라고 하자. 첫 프레임의 깊이 $D_0$를 $c_0$로 역투영하고 $I_0$의 색을 붙이면 초기 점군 $p_0$를 얻는다. 이를 $k$번째 카메라에서 렌더링해 가시성 마스크 $M_k=\operatorname{render}(p_0,c_k)$를 만든다. 학습에서는 이 마스크를 $I_k$와 $D_k$에 적용해 첫 시점의 점군으로 뒷받침되는 영역만 부분 조건 $\hat I_k$와 $\hat D_k$에 남긴다. 추론에서는 초기 점군이나 이미 확장된 월드 캐시를 목표 카메라에서 직접 렌더링해 부분 RGB-D 조건을 얻는다.

![입력 시점과 두 새 시점의 부분 RGB·깊이 지도, RGB 및 RGB-D 조건의 생성 결과](/assets/img/posts/voyager-long-range-and-world-consistent-video-di/fig2.jpg){: w="700" }
_그림 2. 부분 깊이는 의자가 겹쳐 보이는 영역에서 표면의 앞뒤 관계를 드러낸다. 오른쪽은 RGB 조건과 RGB-D 조건으로 생성한 결과다._

## RGB와 깊이를 높이 축에 배치하는 DiT

Voyager의 기반 모델인 Hunyuan-Video는 $T$개 RGB 프레임을 $T\times 3\times H\times W$ 텐서로 다룬다. $H$와 $W$는 프레임의 높이와 너비다. 3D 변분 오토인코더(VAE)가 시간축과 공간축을 압축해 비디오 잠재 표현을 만든다. 프레임 인덱스 $k$와 구별해 확산 시간을 $t$, 그 시점의 노이즈가 섞인 잠재를 $\mathbf z_t$라고 쓰면, 모델은 속도 $\mathbf u_t=d\mathbf z_t/dt$를 예측한다. 학습에서는 예측 속도와 목표 속도의 평균제곱오차(MSE)를 줄이고, 샘플링에서는 1차 오일러 방법으로 잠재를 복원한 뒤 VAE 디코더로 영상을 얻는다.

부분 깊이를 조건으로 넣으면 RGB 프레임의 빈 영역을 채우는 데 기하 정보를 쓸 수 있다. Voyager는 완성된 RGB와 깊이를 함께 생성하도록 학습한다. 프레임마다 $[I_k,\Phi,D_k]_h$를 만들어 위에서부터 RGB, 구분 행 $\Phi$, 깊이를 놓는다. 아래첨자 $h$는 높이 축 결합을 뜻한다. 부분 조건 $[\hat I_k,\Phi,\hat D_k]_h$와 마스크 $[M_k,\Phi,M_k]_h$도 같은 배치를 따른다. 이 배열을 패치로 처리하면 DiT(diffusion transformer)의 전체 어텐션(full attention)에서 RGB와 깊이 영역의 토큰이 서로 참조할 수 있다.

공간축에서 RGB와 깊이를 배치한 뒤, 다음 네 입력은 **채널 축**으로 연결한다.

$$
\mathbf z'_{t,0}
=
f_{\mathrm{emb}}\bigl(
\operatorname{concat}(\mathbf z_t,\hat{\mathbf z}_i,\hat{\mathbf z}_0,m)
\bigr).
$$

$\mathbf z_t$는 생성 대상의 노이즈 잠재다. $\hat{\mathbf z}_i$는 첫 RGB-D 프레임을 인코딩하고 이후 프레임에 해당하는 잠재를 0으로 채운 이미지 조건이다. $\hat{\mathbf z}_0$는 목표 시점마다 구성한 부분 RGB-D 조건의 잠재이며, $m$은 같은 배치의 마스크를 최대 풀링(max pooling)으로 축소한 맵이다. 패치 임베딩 $f_{\mathrm{emb}}$가 결합 결과를 트랜스포머의 입력 차원으로 투영한다.

식 (1)의 이중 스트림(dual stream) 블록 $f_D^i$는 비디오와 텍스트의 상태를 각각 갱신한다. $\mathbf z'_{y,i}$는 $i$번째 블록 뒤의 텍스트 잠재이며, $N_D$와 $N_S$는 각각 이중 스트림과 단일 스트림의 블록 수다. 이중 스트림의 마지막 비디오·텍스트 상태를 이어 붙여 단일 스트림(single stream)의 초기 상태를 만들고, 식 (2)의 $f_S^i$가 결합 상태를 갱신한다.

$$
\mathbf z'_{t,i},\mathbf z'_{y,i}
= f_D^i(\mathbf z'_{t,i-1},\mathbf z'_{y,i-1},t),
\qquad i=1,\ldots,N_D.
\tag{1}
$$

$$
\mathbf z''_{t,i}
= f_S^i(\mathbf z''_{t,i-1},t),
\qquad i=1,\ldots,N_S.
\tag{2}
$$

입력에서 한 번 넣은 기하 조건만으로는 큰 빈 영역을 채울 때 생성 프레임을 관측과 정렬하기 어렵다. Voyager는 각 스트림의 첫 블록을 복제해 제어 블록 $\hat f_D$와 $\hat f_S$를 만든다. 식 (3)은 초기 입력에서 두 단계의 제어 특징을 계산한다. 식 (4)는 해당 특징을 선형층 $l_D$, $l_S$에 통과시켜 각 스트림의 블록 상태에 잔차로 더하는 갱신을 나타낸다.

$$
\mathbf z_D=\hat f_D(\mathbf z'_{t,0}),
\qquad
\mathbf z_S=\hat f_S(\mathbf z_D).
\tag{3}
$$

$$
\mathbf z'_{t,i}=\mathbf z'_{t,i}+l_D(\mathbf z_D),
\qquad
\mathbf z''_{t,i}=\mathbf z''_{t,i}+l_S(\mathbf z_S).
\tag{4}
$$

두 선형층을 0으로 초기화하면 제어 분기를 붙이는 시점에 더해지는 잔차는 0이다. 학습을 거치면서 초기 입력에서 얻은 공간 문맥이 이 잔차를 통해 각 블록의 갱신에 반영된다.

![RGB와 깊이를 배치하고 두 스트림에 제어 특징을 주입하는 Voyager 구조](/assets/img/posts/voyager-long-range-and-world-consistent-video-di/fig4.png){: w="700" }
_그림 4. 부분 RGB-D와 가시성 마스크는 DiT 입력에 들어가고, 제어 분기는 초기 입력의 특징을 두 스트림에 다시 공급한다._

## 다시 방문할 시야를 점군에 남기는 월드 캐시

최근 프레임 몇 장만 조건으로 쓰는 자기회귀(autoregressive) 생성에서는 시야 밖으로 나간 장면을 다시 불러오기 어렵다. Voyager의 월드 캐시는 이전 클립에서 얻은 표면을 월드 좌표에 남긴다. 다음 카메라가 그 표면을 다시 볼 때 캐시를 렌더링하면 과거 프레임의 정보가 새 클립의 조건으로 돌아온다.

알고리즘 1은 빈 캐시에서 시작해 프레임 순서대로 갱신한다. 현재 프레임의 깊이를 역투영해 $H\times W\times 3$ 좌표 맵을 만들고, RGB와 점에서 추정한 표면 법선(surface normal)을 새 점에 연결한다. 저장 여부를 판단할 때는 **새 점을 추가하기 전의 캐시**를 현재 카메라에서 렌더링한다. 기존 점이 보이지 않는 위치인 $M=0$에는 새 점을 추가한다. 기존 점이 렌더링된 위치에서도 그 점의 법선과 현재 시선 방향 사이의 각도 $\theta$가 $\pi/2$를 초과하면 새 점을 추가한다. 후자는 투영 위치에 기존 점이 있어도 그 점이 현재 시점에서 보이는 표면을 대표할 수 없는 경우를 처리한다.

그림 10 위쪽의 비교에서 모든 점을 저장하면 여러 프레임의 점을 합치면서 잡음이 생겼고, 기존 점이 보이지 않는 영역에만 점을 추가하면 표면을 충분히 보존하기 어려웠다. 저자들은 법선 검사까지 적용했을 때 전체 점을 저장한 경우와 비슷한 시각적 결과를 얻으면서 저장 점 수를 약 40% 줄였다고 보고한다.

## 클립 경계의 색 차이를 줄이는 잠재 중첩

같은 점군을 조건으로 사용해도 각 클립에서 생성된 색은 달라질 수 있다. Voyager는 인접 클립을 한 구간 길이의 절반만큼 겹치고, 이전 클립의 잠재로 다음 클립의 중첩 영역을 초기화한다. 이어 두 클립의 중첩 잠재를 평균내고 추가 디노이징으로 경계를 다듬는다.

알고리즘 2는 중첩 길이 `N`을 영상 프레임 수로 소개하고, 계산에서는 `N`을 VAE 잠재의 시간축을 자르는 데 사용한다. VAE가 시간축을 압축하므로 구현에서는 중첩 프레임에 대응하는 잠재 인덱스가 필요하다. 아래 의사코드의 `N`은 잠재 시간축에서 자르는 길이다.

```text
previous_latent = encode(previous_clip)
previous_overlap = previous_latent[-N:]

initial_latent = concatenate_in_time(previous_overlap, noise)
next_latent = denoise(initial_latent, steps=50)

next_latent[:N] = (next_latent[:N] + previous_overlap) * 0.5
next_latent = denoise(next_latent, steps=5)
next_clip = decode(next_latent)
```

그림 10 아래쪽은 중첩 샘플링의 적용 여부에 따른 인접 클립을 비교한다. 장거리 시연에서는 서로 다른 카메라 궤적을 따르는 세 클립을 연결했다. 그림 8(a)에서는 세 번째 클립에서 입력 이미지의 산이 다시 보이고, 그림 8(d)에서는 첫 번째 클립에서 시야를 벗어난 파란 의자가 이후 시점에 다시 나타난다. 캐시가 클립 경계를 넘어 이전 장면의 배치를 전달하는 사례다.

![입력 이미지와 세 클립에서 장면 구조와 카메라 궤적을 비교한 여섯 사례](/assets/img/posts/voyager-long-range-and-world-consistent-video-di/fig8.jpg){: w="800" }
_그림 8. 카메라가 다른 방향을 거쳐 돌아왔을 때 입력 시점의 구조가 다시 나타나는 장거리 생성 사례다._

## 카메라 포즈에 맞는 깊이를 실제 거리 스케일로 정렬하기

학습에는 카메라 포즈와 프레임별 깊이가 함께 필요하다. 저자들은 RealEstate의 74,766개 클립을 사용하고, DL3DV에서 선별한 영상 3,000개를 약 18,000개 클립으로 나눴다. Unreal Engine(UE) 장면 모델 1,500개에서 렌더링한 영상 샘플 10,000개 초과분을 더해 전체 클립 수는 100,000개를 넘었다.

실제 촬영 영상의 주석은 세 단계로 만든다. 먼저 VGGT로 카메라 파라미터와 그 포즈에 정렬된 깊이를 추정한다. 이어서 MoGE의 깊이 예측과 VGGT의 깊이를 최소제곱법(least squares)으로 정렬한다. 마지막에는 Metric3D로 장면의 실제 거리 기준 깊이(metric depth) 범위를 추정하고 앞에서 얻은 깊이를 그 범위로 재조정한다. UE 데이터는 실제 거리 스케일의 정답 깊이를 제공한다.

학습은 RGB 모델, RGB-D 모델, 제어 블록을 추가한 모델의 순서로 진행한다. 첫 단계에는 세 데이터 출처를 모두 사용한다. 두 번째 단계에서는 카메라 움직임이 빠른 DL3DV를 깊이 학습에서 제외한다. 세 번째 단계에서는 DiT 본체를 고정하고 정답 깊이가 있는 UE 데이터로만 제어 블록을 학습한다. 학습 중에는 프레임 추출 간격을 무작위로 선택해 서로 다른 시간 간격의 카메라 이동을 모델에 보여 준다. 단일 이미지에서 추론을 시작할 때는 MoGE로 입력 깊이를 추정한다.

## RealEstate10K와 Tanks and Temples에서의 새 시점 합성

저자들은 RealEstate10K 테스트 클립 150개와 학습 도메인 밖의 Tanks and Temples 영상 50개에서 이미지 기반 비디오 생성을 평가했다. 평가에 필요한 카메라 파라미터와 깊이는 학습 데이터에 적용한 것과 같은 파이프라인으로 추정했다. 표 1은 생성 프레임과 실제 프레임 사이의 유사도를 비교한다.

| 데이터셋 | 방법 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| RealEstate10K | SEVA | 16.648 | 0.613 | 0.349 |
| RealEstate10K | ViewCrafter | 16.512 | 0.636 | 0.332 |
| RealEstate10K | See3D | 18.189 | 0.694 | 0.290 |
| RealEstate10K | FlexWorld | 18.278 | 0.693 | 0.281 |
| RealEstate10K | Voyager | **18.751** | **0.715** | **0.277** |
| Tanks and Temples | SEVA | 10.946 | 0.461 | 0.603 |
| Tanks and Temples | ViewCrafter | 12.205 | 0.406 | 0.544 |
| Tanks and Temples | See3D | 12.241 | 0.456 | 0.602 |
| Tanks and Temples | FlexWorld | 12.494 | 0.451 | 0.541 |
| Tanks and Temples | Voyager | **12.684** | **0.482** | **0.539** |

Voyager는 두 평가 데이터셋 모두에서 비교 모델 중 세 지표가 가장 좋았다. Tanks and Temples에서 FlexWorld와의 LPIPS 차이는 0.002였다. 그림 6의 정성 비교에서는 시점 이동이 큰 사례에서 일부 기준 모델에 아티팩트가 생겼고, 욕실 장면에서는 Voyager가 입력 이미지에 있던 제품의 세부를 유지했다.

## 생성 깊이로 3D Gaussian Splatting을 초기화하기

저자들은 RealEstate10K에서 생성한 영상으로 3D 가우시안 스플래팅(3D Gaussian Splatting, 3DGS) 재구성을 비교했다. 표 2의 공통 경로에서는 VGGT가 생성 RGB 영상에서 카메라를 추정하고 초기 점군을 구성한다. Voyager에는 생성 깊이를 입력 카메라 파라미터로 역투영해 초기 점군을 얻는 경로도 있다.

| 방법 | 3DGS 초기화 경로 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| SEVA | VGGT | 15.581 | 0.602 | 0.452 |
| ViewCrafter | VGGT | 16.161 | 0.628 | 0.440 |
| See3D | VGGT | 16.764 | 0.633 | 0.440 |
| FlexWorld | VGGT | 17.623 | 0.659 | 0.425 |
| Voyager | VGGT | 17.742 | 0.712 | 0.404 |
| Voyager | 생성 깊이와 입력 카메라 | **18.035** | **0.714** | **0.381** |

VGGT로 초기화 조건을 맞췄을 때 Voyager의 재구성 점수는 네 비교 모델을 앞섰다. 같은 Voyager 영상에서 생성 깊이와 입력 카메라를 함께 사용해 VGGT 후처리를 생략한 경로는 세 지표가 더 좋았다. 두 경로 모두 초기 점군으로 3DGS 재구성을 수행한다. 그림 7의 마지막 행에서 Voyager의 재구성은 샹들리에의 여러 팔과 장식 형태를 보여 준다.

![RealEstate10K에서 생성 영상을 바탕으로 구축한 3D Gaussian Splatting 재구성 비교](/assets/img/posts/voyager-long-range-and-world-consistent-video-di/fig7.jpg){: w="800" }
_그림 7. 욕실, 주방, 수영장, 샹들리에 사례에서 생성 영상으로 재구성한 3D 장면의 렌더링을 비교한다._

## WorldScore의 평균과 항목별 성능

WorldScore 정적 벤치마크는 입력 이미지와 카메라 궤적이 주어진 2,000개 사례로 구성된다. 실내외 장면과 사진풍·스타일화된 장면을 포함한다. 저자들은 벤치마크의 깊이 스케일이 Voyager의 설정과 달라 추론 중 여러 스케일을 샘플링했다. 아래는 표 3에서 평균과 카메라 제어·일관성·품질 항목을 발췌한 결과다.

| 방법 | WorldScore 평균 | 카메라 제어 | 3D 일관성 | 스타일 일관성 | 주관적 품질 |
|---|---:|---:|---:|---:|---:|
| WonderJourney | 63.75 | 84.60 | 80.60 | 62.82 | 66.56 |
| LucidDreamer | 70.40 | 88.93 | **90.37** | 48.10 | 58.99 |
| WonderWorld | 72.69 | **92.98** | 86.87 | 70.57 | 49.81 |
| EasyAnimate | 52.85 | 26.72 | 67.29 | 73.05 | 50.31 |
| Allegro | 55.31 | 24.84 | 70.50 | 65.60 | 47.41 |
| Gen-3 | 60.71 | 29.47 | 68.31 | 62.82 | 63.85 |
| CogVideoX-I2V | 62.15 | 38.27 | 86.21 | 83.22 | 62.44 |
| Voyager | **77.62** | 85.95 | 81.56 | **84.89** | **71.09** |

Voyager는 평균과 스타일 일관성, 주관적 품질에서 가장 높은 점수를 기록했다. 카메라 제어는 WonderWorld가, 3D 일관성은 LucidDreamer가 앞섰다.

## RGB-D 학습과 제어 블록을 단계별로 비교하기

표 4는 RGB 모델, RGB-D 모델, 제어 블록을 포함한 최종 모델을 평가한다. 아래에 발췌한 RealEstate10K의 LPIPS는 실제 프레임과의 시각적 유사도를, WorldScore의 세 항목은 카메라와 콘텐츠 조건을 따르는 정도 및 3D 일관성을 비교하는 데 쓰인다.

| 학습 구성 | RealEstate10K LPIPS ↓ | WorldScore 카메라 제어 | WorldScore 콘텐츠 정렬 | WorldScore 3D 일관성 |
|---|---:|---:|---:|---:|
| RGB | 0.303 | 74.98 | 48.92 | 68.86 |
| RGB-D | 0.279 | 85.04 | 65.72 | 78.58 |
| RGB-D + 제어 블록 | **0.277** | **85.95** | **68.92** | **81.56** |

네 지표 모두 RGB에서 RGB-D로 넘어갈 때 개선 폭이 더 컸고, 제어 블록을 학습한 최종 단계에서도 개선이 이어졌다. 그림 9에서는 RGB 모델이 처음 보는 영역에 일관되지 않은 내용을 만들던 사례에서 RGB-D 모델이 입력의 배치를 더 잘 유지했으며, 일부 아티팩트는 최종 구성에서 줄었다. 각 단계의 점수 차에는 입력·출력 표현과 제어 구조의 변화에 더해 학습 데이터 구성의 변화도 포함된다.

## 깊이 조건을 유지한 영상 변환과 점군 선호도

RGB-D를 함께 다루면 영상의 외관을 바꾸면서 원래 깊이를 조건으로 유지할 수 있다. 저자들은 참조 이미지를 교체해 주간 장면을 야간으로 바꾸면서 원래 영상의 공간 배치를 유지하는 사례를 제시했다. 한 장의 이미지에서 물체 주변을 도는 궤적을 생성하는 실험에서는 차량과 텐트가 함께 있는 장면을 여러 방향에서 보여 주었다.

생성 영상에는 정답 깊이가 없으므로 저자들은 깊이를 3D로 투영한 점군의 시각적 개연성을 평가했다. RealEstate10K에서 실내 10개와 실외 10개 장면을 무작위로 골라 참가자 10명에게 VGGT와 Voyager의 투영 결과 중 더 자연스러운 쪽을 선택하게 했다. 표 5의 차이는 Voyager 선택 비율에서 VGGT 선택 비율을 뺀 값이다. 깊이 범위가 더 넓은 실외 사례에서 선호도 차이가 더 컸다.

| 장면 | VGGT 선택 비율 | Voyager 선택 비율 | 차이(%p) |
|---|---:|---:|---:|
| 실내 | 47% | 53% | +6 |
| 실외 | 32% | 68% | +36 |

## 캐시가 커질 때의 비용과 정적 장면의 범위

논문에서 보고한 단일 패스의 생성 길이는 49프레임이다. 단일 GPU 추론의 최대 GPU 메모리 사용량은 약 60 GB였으며, GPU 4개로 병렬 실행했을 때 한 구간의 전체 생성에 약 4분이 걸렸다.

좌표를 `float32` 세 개, 색을 `uint8` 세 개로 저장하면 좌표와 색에 점당 $3\times4+3\times1=15$바이트가 필요하다. 100만 점이면 이론상 15 MB다. 알고리즘 1은 가시성 판단에 사용하는 법선도 저장한다. 클립을 추가하면서 점 수가 늘면 캐시를 렌더링하고 필요한 점을 조회하는 비용도 커질 수 있다.

Voyager는 정적 장면을 대상으로 한다. 흐르는 물이나 흔들리는 식생의 작은 움직임은 처리할 수 있으며, 사람이나 차량처럼 움직임이 크거나 복잡한 물체의 생성에는 어려움이 있다.
