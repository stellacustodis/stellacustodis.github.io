---
title: "2D Gaussian Splatting for Geometrically Accurate Radiance Fields"
seo_title: "2D Gaussian Splatting 논문 리뷰: 평면 가우시안으로 표면 복원하기"
date: 2026-11-26 02:02:49 +0900
permalink: /posts/2d-gaussian-splatting-for-geometrically-accurate/
categories:
  - AI
  - Paper Review
tags: [paper-review, gaussian-splatting, radiance-fields, surface-reconstruction, rasterization]
description: "2D Gaussian Splatting은 3차원 장면을 평면 가우시안 원판으로 표현하고 픽셀 광선의 교점에서 가우시안을 평가한다. 깊이와 법선 정규화가 표면 복원에 미치는 효과를 메시 추출 절차와 실험 결과로 살펴본다."
related: [difix3d-improving-3d-reconstructions-with-single]
paper:
  authors: "Binbin Huang, Zehao Yu, Anpei Chen, Andreas Geiger, and Shenghua Gao"
  venue: "SIGGRAPH 2024"
  institutions: ["ShanghaiTech University", "University of Tübingen"]
  notable_authors: ["Andreas Geiger"]
  url: "https://doi.org/10.1145/3641519.3657428"
---

## 체적 가우시안과 평면 원판의 표면 표현

3D Gaussian Splatting(3DGS)은 위치와 공분산을 가진 3차원 가우시안을 장면에 배치하고, 화면에 투영한 뒤 알파 합성(alpha blending)으로 실시간 렌더링한다. 이 논문의 식 (3)에서 $k$번째 가우시안의 색 기여에는 앞선 가우시안들의 투과율을 곱한다. 투과율 항은 $\prod_{j=1}^{k-1}(1-\alpha_j\mathcal G_j^{2D}(\mathbf x))$이며, $\mathcal G_j^{2D}(\mathbf x)$는 픽셀 $\mathbf x$에서 평가한 투영 가우시안, $\alpha_j$는 해당 가우시안의 불투명도다.

표면 복원에서는 체적을 차지하는 가우시안으로 얇은 표면을 맞추기 어렵고, 3DGS의 기본 요소에는 표면 법선이 내재하지 않는다. 투영에도 근사 오차가 있다. 식 (2)에 나오는 국소 아핀 변환은 가우시안 중심 부근의 원근 투영을 근사하므로 중심에서 멀어질수록 오차가 커진다. 가우시안 값을 평가하는 평면도 시점에 따라 달라져, 여러 시점에서 얻은 깊이를 같은 표면에 맞추기 어렵다.

2D Gaussian Splatting(2DGS)은 표면의 작은 영역을 근사하는 표면 요소(surfel)를 두께가 없는 타원형 가우시안 원판으로 모델링한다. 두 접선 방향으로 평면과 법선이 정해지고, 각 카메라의 픽셀 광선은 이 원판의 평면과 교차한다.

![3DGS와 2DGS에서 사용하는 시점별 평가 평면](/assets/img/posts/2d-gaussian-splatting-for-geometrically-accurate/figure2.png){: w="700" }
_그림 2. 왼쪽은 3DGS가 시점마다 사용하는 평가 평면이다. 오른쪽에서는 두 시점의 광선이 같은 2D 가우시안 평면과 교차한다._

논문에서 비교한 초기 표면 스플래팅 연구들은 조밀한 점군이나 정답 법선, 알려진 조명 등의 추가 입력이나 제약을 사용했다. 2DGS는 희소 보정 점군과 카메라 자세가 주어진 RGB 영상으로 원판의 기하와 외관을 함께 최적화한다. 학습한 원판으로 새 시점 영상을 실시간 렌더링할 수 있으며, 메시를 추출할 때는 여러 학습 시점에서 렌더링한 깊이 맵을 융합한다. [논문](https://doi.org/10.1145/3641519.3657428) · [프로젝트 페이지](https://surfsplatting.github.io)

동시기 방법 중 SuGaR는 3차원 가우시안으로 평면 요소를 근사한다. NeuSG는 3차원 가우시안과 암시적 부호 거리 함수(signed distance function, SDF)를 함께 최적화한 뒤 SDF에서 표면을 추출한다.

## 원판의 접선 좌표와 픽셀 광선의 교점

원판 $k$의 중심 $\mathbf p_k$는 월드 공간의 3차원 점이다. 서로 직교하는 단위 접선 $\mathbf t_u,\mathbf t_v$가 원판의 방향을 정하고, $s_u,s_v$가 두 축의 폭을 조절한다. 세 번째 축의 스케일은 0이며 법선은 $\mathbf t_u\times\mathbf t_v$로 정해진다. 원판의 국소 좌표 $(u,v)\in\mathbb R^2$에 대해 식 (4)의 월드 위치와 식 (6)의 가우시안 값은 다음과 같다.

$$
P(u,v)=\mathbf p_k+s_u\mathbf t_u u+s_v\mathbf t_v v,
\qquad
\mathcal G(u,v)=\exp\left(-\frac{u^2+v^2}{2}\right).
$$

두 식에서 등위선을 구하면, $r>0$이고 두 축의 스케일이 모두 0이 아닐 때 국소 좌표 $u^2+v^2=r^2$는 월드 공간에서 반축 길이가 $r|s_u|$, $r|s_v|$인 타원을 이룬다. 여러 카메라의 광선이 같은 원판의 같은 점에 닿으면 동일한 $(u,v)$에서 기본 가우시안 값을 얻는다. 각 원판은 불투명도와 구면 조화 함수(spherical harmonics)로 표현한 시점 의존 색도 갖는다.

![원판의 두 접선 축과 이미지에 투영된 타원](/assets/img/posts/2d-gaussian-splatting-for-geometrically-accurate/figure3.png){: w="700" }
_그림 3. 왼쪽은 원판의 접선 좌표계, 오른쪽은 이미지 좌표계다. 두 접선과 각 축의 스케일이 원판의 모양을 정한다._

픽셀 $(x,y)$의 광선은 두 평면의 교선으로 표현할 수 있다. 논문은 두 평면 조건을 원판의 국소 좌표로 옮겨 교점을 구한다. $\mathbf q=(u,v,1,1)^\top$를 원판 위 점의 국소 동차 좌표, $\mathbf h_x,\mathbf h_y$를 광선을 이루는 두 평면의 4성분 계수 벡터로 둔다. 국소 좌표에서 월드 좌표로 보내는 $\mathbf H$와 월드 공간에서 화면 공간으로 보내는 $\mathbf W$는 모두 $4\times4$ 행렬이다.

화면 공간 평면의 조건 $\mathbf h^\top(\mathbf W\mathbf H)\mathbf q=0$은 $((\mathbf W\mathbf H)^\top\mathbf h)^\top\mathbf q=0$으로 쓸 수 있다. 이 관계에서 식 (8)의 $\mathbf h_u=(\mathbf W\mathbf H)^\top\mathbf h_x$와 $\mathbf h_v=(\mathbf W\mathbf H)^\top\mathbf h_y$가 나온다. $\mathbf H$의 세 번째 열이 0이므로 $\mathbf h_u$와 $\mathbf h_v$의 세 번째 성분도 0이다. 따라서 식 (9)의 두 평면 조건은 $u,v$에 대한 연립 일차방정식이 된다. 식 (10)에서 $h_u^a$와 $h_v^a$의 위첨자 $a$는 벡터의 성분 번호다.

$$
D=h_u^1h_v^2-h_u^2h_v^1,
\qquad
u=\frac{h_u^2h_v^4-h_u^4h_v^2}{D},
\qquad
v=\frac{h_u^4h_v^1-h_u^1h_v^4}{D}.
$$

$D$는 두 평면 조건의 $u,v$ 계수로 만든 행렬식이다. $D\ne 0$이면 위 식으로 교점의 국소 좌표를 구하고, 식 (7)의 변환 $\mathbf W\mathbf H\mathbf q$에서 교점 깊이 $z$를 얻는다. $D=0$이면 이 연립방정식에서 유일한 해를 구할 수 없다. 원판을 옆에서 보면 화면에서 선분처럼 가늘어져 래스터화 과정에서 누락될 수 있다. 식 (11)은 교점의 국소 좌표 $\mathbf u(\mathbf x)$에서 평가한 값에 화면 공간 가우시안으로 하한을 둔다.

$$
\hat{\mathcal G}(\mathbf x)=\max\left\{\mathcal G(\mathbf u(\mathbf x)),\mathcal G\left(\frac{\mathbf x-\mathbf c}{\sigma}\right)\right\}.
$$

$\mathbf c$는 원판 중심의 화면상 투영점이다. 저자는 화면 공간 필터의 스케일을 $\sigma=\sqrt{2}/2$로 두었다.

## 타일 래스터화와 깊이·법선 정규화

저자는 3DGS의 타일 기반 구조 위에 전용 CUDA 커널로 2DGS 렌더러를 구현했다. 렌더러는 색 외에 정규화에 사용할 깊이, 법선, 깊이 왜곡 맵도 출력한다. 원판의 중심 깊이는 타일 안에서 처리 순서를 정하는 데 쓰이고, 교점 깊이는 픽셀 광선이 원판을 만나는 위치를 나타낸다. 다음은 픽셀 광선과 원판의 교점이 정의되는 경우의 흐름이다.

```text
각 원판의 화면 경계 상자를 계산한다.
중심 깊이로 원판을 정렬하고 경계 상자에 따라 타일에 배치한다.
각 픽셀에서 타일의 후보 원판을 앞에서 뒤로 처리한다.
    광선 교점에서 가우시안을 평가하고 화면 공간 필터를 적용한다.
    원판의 불투명도와 필터 적용값을 곱해 픽셀별 알파를 구한다.
    픽셀별 알파와 남은 투과율을 반영해 색을 누적한다.
    누적 불투명도가 포화하면 이 픽셀의 합성을 끝낸다.
```

픽셀 $\mathbf x$에서 원판 $i$의 알파를 $a_i=\alpha_i\hat{\mathcal G}_i(\mathbf x)$로 쓰자. $\alpha_i$는 원판 자체의 불투명도이고, $\hat{\mathcal G}_i(\mathbf x)$는 식 (11)의 필터 적용값이다. 식 (12)의 색 합성을 이 표기로 쓰면 다음과 같다.

$$
\mathbf c(\mathbf x)=\sum_i\mathbf c_i\omega_i,
\qquad
\omega_i=a_i\prod_{j=1}^{i-1}(1-a_j).
$$

색 $\mathbf c_i$에 곱하는 합성 가중치 $\omega_i$는 현재 원판의 픽셀별 알파에 앞선 원판들을 통과하고 남은 투과율을 곱한 값이다. 앞쪽 원판들의 누적 불투명도가 높을수록 뒤쪽 원판의 색 기여가 작아진다.

색 합성에는 교점 사이의 깊이 간격이 직접 들어가지 않는다. 원판들이 광선 방향으로 떨어져 있어도 순서와 합성 가중치가 비슷하면 비슷한 픽셀 색을 얻을 수 있다. 깊이 왜곡 손실(depth distortion loss)은 한 픽셀의 광선이 만난 원판의 교점 쌍에 거리 비용을 부과한다. $i,j$는 해당 광선의 교점 인덱스, $z_i$는 교점 깊이, $\omega_i$는 색 합성에 사용한 가중치다.

$$
\mathcal L_d=\sum_{i,j}\omega_i\omega_j|z_i-z_j|.
$$

식 (13)에서는 두 교점이 모두 픽셀에 크게 기여할수록 깊이 차이에 더 큰 비용이 붙는다. 이 항은 Mip-NeRF 360의 왜곡 손실에서 착안했다. 원판의 위치와 방향을 최적화할 때 교점 깊이도 바뀌므로, 손실을 줄이는 방향으로 학습하면 기여도가 큰 교점들을 광선 위의 좁은 깊이 범위에 모을 수 있다.

깊이가 모여도 원판의 방향은 서로 어긋날 수 있다. 법선 일관성(normal consistency)을 계산할 때는 각 픽셀에서 누적 불투명도가 $0.5$에 도달하는 중앙 깊이(median depth)의 3차원 점을 $\mathbf p_s$로 잡는다. 이웃 픽셀의 $\mathbf p_s$를 사용해 화면의 $x,y$축을 따른 유한 차분을 구하고, 두 차분 벡터의 외적을 정규화한다. 식 (15)로 얻은 법선 $\mathbf N$을 식 (14)의 기준으로 사용한다.

$$
\mathbf N(x,y)=
\frac{\nabla_x\mathbf p_s\times\nabla_y\mathbf p_s}
{\left\lVert\nabla_x\mathbf p_s\times\nabla_y\mathbf p_s\right\rVert},
\qquad
\mathcal L_n=\sum_i\omega_i(1-\mathbf n_i^\top\mathbf N).
$$

$\mathbf n_i$는 카메라 쪽을 향하게 한 원판의 단위 법선이다. 두 법선의 방향이 같으면 해당 항은 0이고, 방향 차이가 커질수록 비용이 커진다. 식 (15)의 정규화는 두 차분 벡터의 외적이 0이 아닌 곳에서 정의된다. 외적 순서를 바꾸면 $\mathbf N$과 식 (14)의 내적 부호가 뒤집히므로, 구현에서는 픽셀 축 순서와 법선 방향 규약을 함께 맞춰야 한다.

최종 목적함수는 식 (16)이다.

$$
\mathcal L=\mathcal L_c+\alpha\mathcal L_d+\beta\mathcal L_n.
$$

$\mathcal L_c$는 L1과 D-SSIM을 합친 RGB 재구성 손실이다. 저자는 깊이 왜곡 손실의 계수 $\alpha$를 유계 장면(bounded scene)에서 $1000$, 비유계 장면(unbounded scene)에서 $100$으로 설정했다. 법선 일관성의 계수 $\beta$는 모든 장면에서 $0.05$였다.

이 절에 쓰인 식의 유도는 [핀홀 카메라와 볼륨 렌더링](/posts/math-volume-rendering/)에서 다룬다.

## 중앙 깊이에서 TSDF 메시까지

저자 구현은 3DGS의 적응형 밀도 제어를 사용해 학습 중 원판을 늘린다. 밀도 제어에 필요한 화면 공간 기울기는 3차원 중심 위치의 기울기를 화면에 투영해 근사한다. 기울기 임곗값은 $0.0002$이며, 3,000스텝마다 불투명도가 $0.05$ 미만인 원판을 제거한다. 저자는 RTX 3090 한 장에서 실험했다.

메시를 만들 때는 학습 시점들의 중앙 깊이 맵을 렌더링한 뒤, Open3D로 절단 부호 거리 함수(truncated signed distance function, TSDF) 융합을 수행한다. 논문에서 사용한 복셀 크기는 $0.004$, 절단 임곗값은 $0.02$다. 비교용 3DGS에도 깊이 출력을 추가해 같은 융합 방식으로 메시를 얻었다.

표 5는 DTU에서 15k회 반복을 기준으로 정규화와 메시 추출 방식을 바꿨을 때의 복원 오차를 비교한다. 전체 모델은 두 정규화 항을 사용하고 중앙 깊이로 TSDF를 융합한다.

| DTU 15k 설정 | Accuracy ↓ | Completion ↓ | Average ↓ |
|---|---:|---:|---:|
| 법선 일관성 제거 | 1.35 | 1.13 | 1.24 |
| 깊이 왜곡 손실 제거 | 0.89 | 0.87 | 0.88 |
| 기대 깊이로 TSDF 융합 | 0.88 | 1.01 | 0.94 |
| Screened Poisson 표면 재구성(SPSR) | 1.25 | 0.89 | 1.07 |
| 전체 모델 | 0.79 | 0.86 | 0.83 |

전체 모델 대비 평균 오차가 가장 크게 증가한 설정은 법선 일관성을 제거한 경우다. 그림 6에서도 이 설정의 표면 법선 방향이 불안정하게 나타난다. 깊이 왜곡을 제거한 경우에는 법선 맵이 흐려진다. 기대 깊이(expected depth)는 멀리 떨어진 이상치 교점의 영향을 받을 수 있으며, 이 실험에서는 중앙 깊이보다 Completion 오차가 컸다. SPSR 비교에서는 원판의 중심과 법선을 입력으로 썼다. TSDF에 넣는 중앙 깊이에는 원판의 크기와 불투명도가 렌더링을 통해 반영된다.

![법선 일관성과 깊이 왜곡을 각각 제거한 경우의 법선 맵](/assets/img/posts/2d-gaussian-splatting-for-geometrically-accurate/figure6.jpg){: w="700" }
_그림 6. 입력 영상, 법선 일관성 제거, 깊이 왜곡 제거, 두 항을 모두 사용한 모델을 왼쪽부터 비교한다._

## DTU와 Tanks and Temples에서 달라지는 복원 순위

DTU 실험은 15개 장면의 원본 $1600\times1200$ 영상을 $800\times600$으로 줄이고, 장면별 희소 점군을 COLMAP으로 생성했다. 표 1과 3의 평균 챔퍼 거리(Chamfer distance, CD)는 낮을수록 복원 표면이 기준 기하에 가깝다. 표 3의 PSNR은 학습에 사용한 카메라 시점에서 측정했다.

| DTU 모델 | 평균 CD ↓ | 학습 시점 PSNR ↑ | 복원 시간 ↓ | 저장 용량 ↓ |
|---|---:|---:|---:|---:|
| NeRF | 1.49 | — | 12시간 초과 | — |
| VolSDF | 0.86 | — | 12시간 초과 | — |
| NeuS | 0.84 | — | 12시간 초과 | — |
| 3DGS | 1.96 | 35.76 | 11.2분 | 113 MB |
| SuGaR | 1.33 | 34.57 | 약 1시간 | 1247 MB |
| 2DGS-15k | 0.83 | 33.42 | 5.5분 | 52 MB |
| 2DGS-30k | 0.80 | 34.52 | 18.8분 | 52 MB |

두 2DGS 설정의 평균 CD는 비교한 기준 모델보다 낮았다. 장면별 순위는 달랐다. 예를 들어 스캔 65의 CD는 NeuS가 $0.65$, 2DGS의 두 설정이 모두 $0.83$이었다. 2DGS의 반복 횟수를 15k에서 30k로 늘렸을 때 평균 CD는 $0.03$ 줄었고, 저장 용량은 같았으며, 복원 시간은 세 배 이상으로 늘었다. 학습 시점 PSNR은 3DGS가 두 2DGS 설정보다 높았다.

![DTU 스캔 24와 105에서 복원한 표면 비교](/assets/img/posts/2d-gaussian-splatting-for-geometrically-accurate/figure5.jpg){: w="700" }
_그림 5. DTU 스캔 24의 건물과 스캔 105의 인형에서 3DGS·SuGaR·2DGS의 복원 표면을 정성적으로 비교한다._

Tanks and Temples에서 평가한 6개 장면의 결과는 표 4의 평균 F1과 학습 시간으로 비교할 수 있다. 2DGS는 3DGS와 SuGaR보다 평균 F1이 높았으며 학습 시간은 두 방법 사이였다. 표의 암시적 복원 방법 세 가지는 평균 F1에서 2DGS를 앞섰고 학습 시간은 더 길었다. 평균 F1이 가장 높았던 Neuralangelo와 2DGS의 차이는 $0.20$이었다.

| Tanks and Temples 모델 | 평균 F1 ↑ | 학습 시간 ↓ |
|---|---:|---:|
| NeuS | 0.38 | 24시간 초과 |
| Geo-Neus | 0.35 | 24시간 초과 |
| Neuralangelo | 0.50 | 24시간 초과 |
| SuGaR | 0.19 | 1시간 초과 |
| 3DGS | 0.09 | 14.3분 |
| 2DGS | 0.30 | 34.2분 |

## Mip-NeRF 360의 새 시점 영상 품질

Mip-NeRF 360에는 정답 기하가 제공되지 않아 표 2의 정량 비교는 새 시점 영상 품질을 대상으로 한다. 3DGS, SuGaR, 2DGS의 점수는 모두 30k회 반복한 결과이며, 저자는 가능한 경우 해당 방법의 논문에서 기준 점수를 가져왔다.

| 모델 | 실외 PSNR ↑ | 실외 SSIM ↑ | 실외 LIPPS ↓ | 실내 PSNR ↑ | 실내 SSIM ↑ | 실내 LIPPS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Mip-NeRF 360 | 24.47 | 0.691 | 0.283 | 31.72 | 0.917 | 0.180 |
| SuGaR | 22.93 | 0.629 | 0.356 | 29.43 | 0.906 | 0.225 |
| 3DGS | 24.64 | 0.731 | 0.234 | 30.41 | 0.920 | 0.189 |
| 2DGS | 24.34 | 0.717 | 0.246 | 30.40 | 0.916 | 0.195 |

같은 반복 횟수에서 2DGS는 실내외 모두 SuGaR보다 세 지표에서 앞섰고, 3DGS는 2DGS보다 세 지표에서 앞섰다. 3DGS와 2DGS의 PSNR 차이는 실내에서 $0.01$, 실외에서 $0.30$이었다. 그림 4의 법선 영상과 표면 복원은 정성 비교다.

![Mip-NeRF 360 테스트 시점의 RGB 영상과 표면 복원 비교](/assets/img/posts/2d-gaussian-splatting-for-geometrically-accurate/figure4.jpg){: w="800" }
_그림 4. 왼쪽부터 테스트 시점의 실제 RGB 영상, 2DGS의 색·법선 렌더링, 2DGS·3DGS·SuGaR의 복원 메시를 비교한다._

## 반투명 표면과 고휘도 영역의 복원 한계

깊이 맵을 융합해 메시를 만드는 과정은 표면이 불투명하다는 가정에 의존한다. 유리처럼 빛을 투과하는 표면에서는 정확한 깊이를 얻기 어렵다. 논문은 밝기가 높은 영역에서 메시가 비는 사례도 보여준다.

![반투명 유리와 밝기가 높은 영역에서 나타난 복원 오류](/assets/img/posts/2d-gaussian-splatting-for-geometrically-accurate/figure10.jpg){: w="800" }
_그림 10. 왼쪽은 반투명 용기의 복원 오류, 오른쪽은 밝은 빛이 비친 과일 표면의 메시 구멍이다._

저자는 현재의 밀도 증가 방식이 기하 변화가 큰 영역보다 텍스처가 풍부한 영역을 우선하는 경향을 한계로 든다. 텍스처가 약한 영역에서는 세밀한 형상이 충분히 표현되지 않을 수 있다. 기하 정규화는 일부 영역에서 표면을 과도하게 평활화할 수 있어 이미지 품질과 기하 정확도 사이에 절충이 생긴다.
