---
title: "FSC: Few-point Shape Completion"
seo_title: "FSC 논문 리뷰: 점 64개로도 하는 3D 형상 완성"
date: 2026-11-26 05:51:49 +0900
permalink: /posts/fsc-few-point-shape-completion/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud, shape-completion, attention, wgan]
description: "FSC는 이중 분기 인코더와 두 단계의 WGAN 보정으로 희소한 3D 점군을 완성한다. ShapeNet의 64점 입력에서 학습 범주와 미학습 범주 모두 비교 모델보다 낮은 평균 복원 오차를 기록했다."
related: [comprehensive-review-of-deep-learning-based-3d-p, revisiting-point-cloud-completion-are-we-ready-f, pcdreamer-point-cloud-completion-through-multi-v, pointnet-deep-learning-on-point-sets-for-3d-clas]
paper:
  authors: "Xianzu Wu, Xianfeng Wu, Tianyu Luan, Yajing Bai, Zhongyuan Lai, Junsong Yuan"
  venue: "CVPR 2024"
  presentation: "Poster"
  institutions: ["Jianghan University", "University at Buffalo", "Yangtze University"]
  code: "https://github.com/xianzuwu/FSC"
---

## 희소 점군에 남는 형상 정보와 FPFH 엔트로피

부분 점군(point cloud)이 수십 점으로 줄면 물체의 국소 표면과 전체 윤곽을 함께 놓치기 쉽다. 논문의 64점 사례에서 복셀(voxel) 기반 GRNet의 결과에는 구멍이 생겼고, 점을 직접 처리하는 PCN의 결과는 전체 형상이 크게 변형됐다. FSC는 PCN 계열 인코더를 바탕으로 점별 특징을 모으는 분기와 점 사이의 관계를 반영하는 분기를 함께 쓰고, 전역 특징과 거친 점군을 차례로 보정한다.

저자들은 ShapeNet에서 입력 점을 무작위로 줄이고, 고속 점 특징 히스토그램(Fast Point Feature Histograms, FPFH)의 섀넌 엔트로피를 계산했다. 식 (1)에서 $\mathrm{FPFH}_i$는 정규화한 히스토그램의 $i$번째 빈 값이다.

$$
S=-\sum_i \mathrm{FPFH}_i\log(\mathrm{FPFH}_i).
$$

복셀 크기를 점군 전체 크기의 약 2%, 반경을 1 cm, 빈 개수를 36으로 설정했을 때, 64점 입력의 엔트로피는 16,384점 정답 점군의 45.51%였다. 입력을 32점과 16점으로 더 줄이자 엔트로피가 가파르게 떨어졌다. 저자들은 이 관찰을 바탕으로 주요 복원 실험의 최소 입력 크기를 64점으로 정했다. 논문 §5.2는 64점 입력을 완성한 결과가 이 분석에서 형상 정보의 약 60%를 회복했다고 보고한다. FPFH 엔트로피는 형상 특징이 히스토그램의 빈에 얼마나 고르게 분포하는지를 요약하며, 완성 점군과 정답의 좌표 배치는 별도의 점군 거리로 비교한다.

![ShapeNet에서 입력 점 수에 따른 입력과 완성 점군의 FPFH 엔트로피](/assets/img/posts/fsc-few-point-shape-completion/figure3.png){: w="700" }
_그림 3. 파란색은 입력 점군, 주황색은 해당 입력으로 완성한 점군의 FPFH 엔트로피다._

## PCN의 점별 인코더에 현저성 분기를 더한 구조

입력 점군 $X\in\mathbb R^{n\times 3}$과 출력 점군 $Y\in\mathbb R^{m\times 3}$의 각 행은 점 하나의 3차원 좌표다. $n$과 $m$은 각각 입력과 출력의 점 개수이며, 식 (2)는 전체 완성 과정을 $Y=F(X)$로 정의한다. 인코더 $F_{\mathrm{ext}}$가 만드는 거친 전역 특징은 식 (3)의 $f_{\mathrm{coarse}}=F_{\mathrm{ext}}(X)$다.

전체 특징 분기(extensive branch)는 PCN처럼 점을 개별적으로 처리한 뒤 두 차례 전역 특징을 모은다. 첫 번째 공유 다층 퍼셉트론(multilayer perceptron, MLP)은 입력 점마다 특징을 생성해 $F_1^1$의 각 행에 놓는다. 점 축으로 최대 풀링하면 채널별 최댓값을 담은 전역 벡터 $f_1^1$이 나온다. 두 번째 층은 $f_1^1$을 $F_1^1$의 모든 행에 결합해 $\tilde F_1^1$을 만들고, 여기에 MLP 두 개와 최대 풀링을 차례로 적용해 $f_2^1$을 얻는다. 두 번째 집계에는 각 점의 특징과 첫 번째 집계에서 얻은 전역 정보가 함께 들어간다. 두 전역 벡터를 결합하면 이 분기의 출력 $f^1$이 된다.

현저성 분기(salient branch)는 같은 두 층 구조에 어텐션을 넣어 입력에 따라 점들의 상대적 중요도를 반영한다. 첫 번째 층에서는 MLP 뒤에 오프셋 어텐션(offset attention)을 넣고, 두 번째 층에서는 두 MLP 사이에 2층 연쇄 어텐션(cascaded attention)을 넣는다. 논문 §4.2는 두 분기의 출력 $f^1$과 $f^2$를 이어 붙여 $f_{\mathrm{coarse}}$를 얻는다고 설명한다. 그림 2에는 두 분기 출력과 $f_{\mathrm{coarse}}$ 사이에 MLP 블록이 그려져 있다.

## 잠재 특징과 거친 점군을 차례로 보정하는 WGAN

두 보정기 사이에서 표현은 전역 특징 벡터에서 좌표 집합으로 바뀐다. 식 (4)의 계산 순서를 풀어쓰면 다음과 같다.

```text
f_fine   ← F_rf(f_coarse)      # 전역 특징 보정
Y_coarse ← MLP(f_fine)        # 거친 점군 생성
Y_fine   ← F_rp(Y_coarse)     # 점 개수를 유지하며 점군 보정
```

두 보정 단계는 바서슈타인 생성적 적대 신경망(Wasserstein GAN, WGAN) 구조를 사용한다. 첫 단계는 완전한 정답 점군에서 추출한 전역 특징을 기준으로 삼는다. 7층 완전연결 생성기가 여러 층의 특징을 결합해 $f_{\mathrm{coarse}}$를 보정하고, 어텐션을 포함한 4층 판별기가 특징 채널 간 관계를 반영한다. 두 번째 단계에서는 3층 생성기가 거친 점군의 좌표를 보정한다. 이 단계의 적대적 학습에서 4층 판별기는 보정된 점군과 다운샘플링한 정답 점군을 평가한다.

식 (5)는 상세 생성을 $Y_{\mathrm{detail}}=F_{\mathrm{gd}}(Y_{\mathrm{fine}})$로 요약한다. 그림 2의 디코더에는 $Y_{\mathrm{fine}}$과 그 점별 특징, 앞서 보정한 전역 특징 $f_{\mathrm{fine}}$이 함께 쓰인다. PointNet++와 다중 헤드 외부 어텐션(multi-head external attention)이 국소·전역 표현을 결합하고, FoldingNet이 2차원 격자를 변형해 상세 점군을 생성한다.

![두 특징 분기와 보정기, 상세 점군 디코더를 연결한 FSC 구조](/assets/img/posts/fsc-few-point-shape-completion/figure2.png){: w="800" }
_그림 2. 이중 분기 인코더에서 전역 특징 보정, 거친 점군 보정, 상세 생성으로 이어지는 FSC의 구조._

## 거친 출력에는 전단사 매칭, 상세 출력에는 양방향 최근접 거리

식 (6)의 재구성 손실은 거친 출력과 상세 출력의 거리 항을 더한다. 가중치 $\alpha$는 상세 거리 $d_2$에만 곱한다.

$$
L(Y_{\mathrm{coarse}},Y_{\mathrm{detail}},Y_{\mathrm{gt}})
=
d_1(Y_{\mathrm{coarse}},\tilde Y_{\mathrm{gt}})
+
\alpha d_2(Y_{\mathrm{detail}},Y_{\mathrm{gt}}).
$$

거친 단계의 어스 무버 거리(Earth Mover’s Distance, EMD)는 점군 보정 전의 $Y_{\mathrm{coarse}}$와 다운샘플링한 정답 $\tilde Y_{\mathrm{gt}}$를 비교한다. 식 (7)은 두 점군 사이의 전단사 $\phi$ 가운데 대응점 사이의 평균 유클리드 거리를 최소화하는 것을 찾는다.

$$
d_1(Y_{\mathrm{coarse}},\tilde Y_{\mathrm{gt}})
=\min_{\phi:Y_{\mathrm{coarse}}\to\tilde Y_{\mathrm{gt}}}
\frac{1}{|Y_{\mathrm{coarse}}|}
\sum_{p\in Y_{\mathrm{coarse}}}\|p-\phi(p)\|_2.
$$

일대일 대응을 구하므로 두 집합의 점 개수가 같아야 한다. 상세 단계의 챔퍼 거리(Chamfer Distance, CD)는 $Y_{\mathrm{detail}}$과 전체 정답 점군 $Y_{\mathrm{gt}}$를 양방향으로 비교한다. 식 (8)은 출력의 각 점에서 가장 가까운 정답점까지의 거리와, 정답의 각 점에서 가장 가까운 출력점까지의 거리를 각각 합산한다. 각 합을 출발 집합의 점 개수로 나눈 뒤 두 평균을 더하며, 두 방향 모두 제곱하지 않은 $L_2$ 노름을 쓴다. 논문은 일대일 대응으로 밀도 분포를 맞추는 EMD를 점이 적은 거친 단계에, 계산 부담이 상대적으로 낮은 CD를 점이 많은 상세 단계에 배치했다.

## 64점에서 달라진 ShapeNet 범주별 순위

ShapeNet 실험은 메시 표면에서 정답 16,384점을 균일하게 뽑는다. 부분 입력은 2.5D 깊이 영상을 3D로 역투영해 만든 2,048점 점군에서 시작해 1,024·512·256·128·64점으로 줄인다. 논문이 보고한 데이터 분할은 학습 28,974개, 검증 800개, 테스트 1,200개다. 16개 범주 가운데 8개를 학습과 테스트에 쓰고, 나머지 8개로 미학습 범주에서의 일반화를 평가했다.

ShapeNet의 평가 지표 CD-$\ell_1$은 $L_1$ 노름으로 각 방향의 최근접 거리를 구하고, 출발 집합별로 평균을 낸 뒤 두 평균을 더한다. 논문은 이 값에 1,000을 곱해 보고했다. ShapeNet에 기반한 별도 벤치마크인 Completion3D는 두 방향 모두 $L_2$ 노름의 제곱을 사용해 최근접 거리의 평균을 구하고 더하는 CD-$\ell_2$로 평가했다.

| 원문 표 | 평가 조건 | 보고 지표 ↓ | FSC | 비교군 최저값 |
|---|---|---|---:|---|
| 표 1 | ShapeNet 학습 범주 8개, 64점 | 평균 CD-$\ell_1$ | **7.89** | SVDFormer 11.22 |
| 표 2 | ShapeNet 학습 범주 8개, 2,048점 | 평균 CD-$\ell_1$ | **7.02** | SnowFlake 7.21 |
| 표 3 | Completion3D, 2,048점 | 평균 CD-$\ell_2$ | **6.66** | ASFM-Net 6.68 |
| 표 5 | ShapeNet 미학습 범주 8개, 64점 | 평균 CD-$\ell_1$ | **12.90** | SVDFormer 13.60 |

64점 입력에서 FSC는 학습 범주 8개 중 6개에서 최저 오차를 기록했다. 의자에서는 PCN이 6.90으로 FSC의 10.12보다 낮았고, 램프에서는 SVDFormer가 10.02로 FSC의 10.31보다 낮았다. 미학습 범주 8개 중 FSC가 최저 오차를 기록한 범주는 버스(7.94), 책장(12.98), 벤치(9.59)였다. 침대에서는 PoinTr가 20.44로 FSC의 22.60보다 낮았고, 기타에서는 SVDFormer가 8.00으로 FSC의 9.77보다 낮았다. 2,048점 입력에서는 ShapeNet의 자동차와 소파에서 SnowFlake가 범주별 최저값을 기록했다. Completion3D에서 FSC와 ASFM-Net의 보고값 차이는 0.02였다.

![64점 입력에서 학습 범주와 미학습 범주의 ShapeNet 복원 결과](/assets/img/posts/fsc-few-point-shape-completion/figure6-seen-unseen.jpg){: w="800" }
_그림 6. 위 네 행은 학습 범주, 아래 네 행은 미학습 범주다. FSC의 복원 사례에도 변형과 잡음이 남아 있다._

그림 4는 FSC, PCN, GRNet, PoinTr의 비교를 2,048점부터 16점까지 넓혀 입력이 더 희소해질 때의 복원 오차를 보여 준다.

![ShapeNet에서 16점부터 2,048점까지 입력 점 수에 따른 모델별 복원 오차](/assets/img/posts/fsc-few-point-shape-completion/figure4.png){: w="700" }
_그림 4. 비교한 모든 입력 크기에서 FSC의 평균 CD-$\ell_1$이 가장 낮았다. 64점 미만에서는 네 모델 모두 오차가 가파르게 증가했다._

## KITTI 복원 점군을 ShapeNet 자동차와 비교하는 MMD

저자들은 ShapeNet에서 학습한 모델을 입력이 1점에서 2,048점까지인 KITTI 라이다(LiDAR) 스캔에 그대로 적용했다. 최소 매칭 거리(Minimum Matching Distance, MMD)는 복원 점군 $\hat P$와 ShapeNet 자동차 범주 $\mathbf C$의 각 후보 $P$ 사이의 CD-$\ell_2$ 중 최솟값이다.

$$
\mathrm{MMD}(\hat P,\mathbf C)=\min_{P\in\mathbf C}\mathrm{CD}\text{-}\ell_2(\hat P,P).
$$

따라서 표 4의 점수는 복원 결과가 ShapeNet의 자동차 형상에 얼마나 가까운지를 나타낸다. 아래는 입력 점 수를 구분하지 않은 전체 비교에서 FSC와 비교군 최저 모델의 MMD다. 논문은 거리에 1,000을 곱해 보고했다.

| 표 4의 모델 | 전체 MMD ↓ |
|---|---:|
| AdaPoinTr | 0.392 |
| FSC | **0.239** |

원문 그림 5에서 입력 점 수를 구간별로 나눴을 때도 FSC는 PoinTr와 AdaPoinTr보다 모든 표시 구간에서 낮은 MMD를 기록했다. 세 모델 모두 입력 점 수가 가장 적은 0–64점 구간에서 오차가 크게 증가했다.

## 분기와 보정기 조합에 따른 64점 복원 오차

표 6은 여섯 입력 크기에서 특징 분기, 보정기, 디코더 구성 요소를 바꿔 비교한다. 기본 디코더는 모든 행에 포함된다. 아래는 본문에서 비교하는 구성의 양 끝 입력 크기에서 보고한 오차다.

| 원문 행 | 특징 분기 | 추가 구성 | 2,048점 ↓ | 64점 ↓ |
|---|---|---|---:|---:|
| a | 전체 특징 | — | 9.64 | 12.11 |
| b | 현저성 | — | 8.66 | 10.53 |
| c | 둘 다 | — | 8.31 | 9.78 |
| d | 전체 특징 | 특징 보정 | 8.33 | 10 |
| e | 전체 특징 | 점군 보정 | 9.01 | 11.35 |
| f | 전체 특징 | 두 보정기 | 8.01 | 9.14 |
| h | 전체 특징 | Transformer | 8.91 | 11.02 |
| i | 전체 특징 | PointNet++와 Transformer | 8.50 | 11.24 |
| j | 전체 특징 | 두 보정기, PointNet++, Transformer | 7.97 | 9.46 |
| k | 현저성 | 두 보정기, PointNet++, Transformer | 7.35 | 8.42 |
| Ours | 둘 다 | 두 보정기, PointNet++, Transformer | **7.02** | **7.89** |

특징 분기만 바꾼 a~c에서 현저성 분기 하나를 쓴 결과가 전체 특징 분기 하나를 쓴 결과보다 오차가 낮았다. 두 분기를 결합한 c는 세 구성 가운데 여섯 입력 크기 모두에서 오차가 가장 낮았다. 두 보정기와 디코더 구성을 맞춘 j·k·Ours에서도 어느 한 분기를 빼면 오차가 커졌다. 64점에서는 현저성 분기를 뺀 j의 오차 증가 폭이 더 컸다.

전체 특징 분기를 고정한 a·d·e·f에서는 특징 보정과 점군 보정이 각각 기본 구성의 오차를 줄였고, 두 보정기를 함께 쓴 f의 오차가 가장 낮았다. 디코더 쪽에서는 h에 PointNet++를 더한 i의 오차가 2,048점에서 8.91에서 8.50으로 줄었고, 64점에서는 11.02에서 11.24로 올랐다.
