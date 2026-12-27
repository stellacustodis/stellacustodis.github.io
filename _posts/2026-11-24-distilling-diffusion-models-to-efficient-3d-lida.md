---
title: "Distilling Diffusion Models to Efficient 3D LiDAR Scene Completion"
seo_title: "ScoreLiDAR 논문 리뷰: 증류로 빨라진 3D LiDAR 장면 완성"
date: 2026-11-24 03:58:53 +0900
permalink: /posts/distilling-diffusion-models-to-efficient-3d-lida/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, distillation, lidar, point-cloud]
description: "ScoreLiDAR는 LiDiff를 적은 샘플링 스텝으로 증류하고, 정답점과 핵심점 쌍의 거리로 장면의 기하 구조를 제약한다. SemanticKITTI와 KITTI-360에서 처리 시간과 복원 품질을 비교한다."
related: [diffssc-semantic-lidar-scan-completion-using-den, scpnet-semantic-scene-completion-on-point-cloud, codi-conditional-diffusion-distillation-for-high, superpc-a-single-diffusion-model-for-point-cloud]
paper:
  authors: "Shengyuan Zhang, An Zhao, Ling Yang, Zejian Li, Chenye Meng, Haoran Xu, Tianrun Chen, AnYang Wei, Perry Pengyun GU, Lingyun Sun"
  venue: "ICCV 2025"
  presentation: "Oral"
  institutions: ["Zhejiang University", "Peking University", "Zhejiang Green Zhixing Technology"]
  code: "https://github.com/happyw1nd/ScoreLiDAR"
---

## 희소 스캔을 복제하고 교란해 만드는 확산의 시작점

희소한 LiDAR 스캔에서 가려진 물체와 표면을 복원하려면 관측된 점을 바탕으로 조밀한 장면을 생성해야 한다. 확산 모델은 이 작업을 여러 번의 잡음 제거로 수행하므로 프레임당 처리 시간이 길어진다. ScoreLiDAR는 다단계 모델 LiDiff를 교사로 삼아 적은 스텝으로 샘플링하는 학생을 학습한다. 정답점까지의 거리와 핵심점 사이의 거리를 학습에 사용해, 증류 과정에서 손실될 수 있는 장면의 기하 구조를 직접 제약한다.

깊이 완성(depth completion) 계열은 희소한 깊이 측정값에서 조밀한 깊이 맵을 복원한다. 부호 거리장(signed distance field, SDF) 계열은 장면을 복셀 격자로 표현하므로 보존할 수 있는 세부 구조가 복셀 해상도에 제약을 받는다. LiDiff는 장면 전체의 좌표 범위를 정규화할 때 세부 구조가 압축되는 문제에 대응해 점마다 국소 잡음 오프셋을 더한다. 정답 장면 $G$의 점 $p_m$에 대한 순방향 교란은 식 (6)과 같다.

$$
p_m^t = p_m + \sqrt{1-\bar{\alpha}^{t}}\,\epsilon^t
$$

$\epsilon^t$는 점 좌표에 더하는 잡음이고, $\sqrt{1-\bar{\alpha}^{t}}$는 시점별 교란 크기를 정한다. 추론에서는 $N$개의 3차원 점으로 이루어진 희소 스캔 $P=\{p_1,\dots,p_N\}$의 각 점을 같은 횟수만큼 복제해 $M$개의 점으로 이루어진 의사 조밀 스캔 $P^*$를 만든다. 각 복제점에 시점 $T$의 잡음을 더한 $P^T$가 잡음 제거의 시작점이다. 식 (6)에서 잡음을 더한 뒤에도 $p_m$ 항이 남으므로, 시작점의 좌표에는 관측 스캔의 위치가 반영된다.

LiDiff의 잡음 예측 학습에서는 정답 장면을 교란한 $G^t$와 관측 조건인 희소 스캔 $P$를 모델에 함께 넣는다. 식 (5)는 주입한 잡음 $\epsilon$과 예측값 사이의 제곱 오차를 줄인다.

$$
L_{\mathrm{DM}}
=
\mathbb E_{t,\epsilon}
\left[
\left\|\epsilon-\epsilon_\theta(G^t,P,t)\right\|^2
\right]
$$

ScoreLiDAR의 보조 확산 모델도 같은 잡음 예측 목표를 사용한다. 이때 교란의 출발점은 현재 학생이 완성한 장면이다.

## 교사와 보조 모델의 점수 차이를 이용한 분포 증류

학생의 파라미터를 $\eta$, 학생이 희소 스캔 $P$를 조건으로 한 스텝에서 생성한 장면을 $G^0$, 그 분포를 $p_G^0$로 둔다. 교사 $\epsilon_\theta$의 다단계 생성 분포는 정답 장면의 분포 $q^0$를 근사한다. 식 (7)은 학생 분포를 첫 번째 인수로 둔 쿨백–라이블러 발산(Kullback–Leibler divergence) $D_{\mathrm{KL}}(p_G^0\|q^0)$을 최소화하는 목표다. 잡음을 더하기 전의 데이터 공간에서는 $q^0$의 밀도가 높은 영역이 드물어 이 목적을 직접 최적화하기 어렵다. 논문은 ProlificDreamer의 정리 1을 인용해 여러 잡음 수준에서 분포를 맞추는 식 (8)을 사용한다.

$$
L_{\mathrm{KL}}
=
\mathbb E_{t,\epsilon}
\left[
D_{\mathrm{KL}}(p_G^t\|q^t)
\right]
$$

$p_G^t$와 $q^t$는 각각 교란된 학생 장면과 교란된 정답 장면의 분포다. 식 (9)에서 학생 갱신에 필요한 신호는 교란된 학생 장면 $G^t$에서 평가한 두 점수(score)의 차 $s_p-s_q$다. 점수는 장면 좌표에 대한 로그 밀도의 기울기다. 정답 쪽 점수를 $s_q=\nabla_{G^t}\log q^t(G^t)$, 학생 쪽 점수를 $s_p=\nabla_{G^t}\log p_G^t(G^t)$로 두면, 교사 $\epsilon_\theta(G^t,P,t)$는 $-\sqrt{1-\bar{\alpha}^{t}}\,s_q$를 근사한다. 보조 모델 $\epsilon_\phi(G^t,P,t)$는 $-\sqrt{1-\bar{\alpha}^{t}}\,s_p$를 근사한다. 보조 모델은 현재 학생의 출력으로 잡음 예측을 학습하므로, 학생이 바뀌면 추적하는 분포도 바뀐다.

두 관계를 빼면 잡음 스케일이 양수인 시점에서 $s_p-s_q$는 $(\epsilon_\theta-\epsilon_\phi)/\sqrt{1-\bar{\alpha}^{t}}$로 근사된다. 식 (10)은 두 잡음 예측 차이의 제곱 노름을 평균한 값으로 KL 항을 근사한다. 학생 갱신을 나타내는 식 (11)은 분자인 $\epsilon_\theta-\epsilon_\phi$ 자체를 사용해 $G^t$를 $\eta$에 대해 미분하는 경로로 신호를 전달한다. 같은 시점에서 잡음 예측 차이와 점수 차이의 방향은 같으며, 식 (11)에서는 점수 차이의 크기를 복원하는 역스케일 계수가 생략되어 있다.

![학생이 만든 장면을 교란한 뒤 교사와 보조 모델에 같은 입력을 주는 ScoreLiDAR 학습 구조](/assets/img/posts/distilling-diffusion-models-to-efficient-3d-lida/figure3.png){: w="800" }
_그림 3. 교란된 학생 장면은 점수 비교에 쓰이고, 교란 전 학생 장면은 정답과의 구조 손실 계산에 쓰인다._

## 정답점까지의 거리와 핵심점의 상대 배치

학습 초기에 학생이 만든 장면은 잡음을 조금 더한 뒤에도 교사의 학습 분포를 벗어날 수 있다. 논문은 작은 $t$에서 증류 기울기의 신뢰도가 떨어지는 이유를 여기에서 찾는다. 장면 단위 손실(scene-wise loss)은 이때도 정답 좌표에서 직접 학습 신호를 얻는다. 식 (12)는 생성점마다 가장 가까운 정답점을 찾아 제곱 거리를 평균한다.

$$
L_{\mathrm{scene}}
=
\frac{1}{|G^0|}
\sum_{p_i^0\in G^0}
\min_{p\in G}\|p_i^0-p\|^2
$$

합의 범위가 생성점이므로, 생성점 모두가 정답 장면의 일부 영역에만 겹쳐도 이 손실은 0이 될 수 있다. 점 단위 손실(point-wise loss)은 정답에서 고른 핵심점들이 생성 장면에서 어떤 상대 배치를 이루는지 추가로 평가한다.

핵심점 선택에는 이웃의 곡률 추정치가 쓰인다. 식 (13)과 (14)의 계산을 임의의 점 $u_i$와 그 $K$개 최근접 이웃 집합 $\mathcal K_i$에 대해 쓰면, 이웃의 중심 $\bar u_i$와 공분산 $C_i$는 다음과 같다.

$$
\bar u_i = \frac{1}{K}\sum_{u_j\in\mathcal K_i}u_j,
\qquad
C_i = \frac{1}{K}
\sum_{u_j\in\mathcal K_i}
(u_j-\bar u_i)(u_j-\bar u_i)^\top
$$

3차원 좌표 차이의 외적을 평균하므로 $C_i$는 $3\times3$ 행렬이다. 식 (15)의 곡률 추정치 $\kappa_i$는 가장 작은 고윳값 $\lambda_1$을 세 고윳값의 합으로 나눈 값이다. 이 비율이 크면 가장 적게 퍼진 방향도 전체 좌표 변동에서 더 큰 비중을 차지한다. 논문은 모서리, 경계, 끝점 등 국소 형상 변화가 큰 위치를 찾는 데 이 값을 사용한다. 이웃 좌표가 전부 같으면 $C_i=0$이므로 이 비율은 정의되지 않는다.

거리 행렬은 정답 $G$에서 고른 $n$개의 핵심점으로 구성한다. 각 정답 핵심점에 가장 가까운 $G^0$의 점을 대응점으로 배치한다. 정답점 쌍의 유클리드 거리를 담은 행렬 $D$와 생성점 쌍의 거리를 담은 행렬 $D_G$는 모두 $n\times n$이다. 두 행렬에서 같은 인덱스는 같은 핵심점 쌍을 가리킨다. 식 (16)은 행렬 차이에 제곱 노름을 적용한다.

$$
L_{\mathrm{point}}
=
\mathbb E_{t,\epsilon}\left[\|D-D_G\|_2^2\right]
$$

대응을 고정한 상태에서 생성점들을 같은 벡터만큼 평행이동하면 점 쌍의 좌표 차에서 그 벡터가 상쇄된다. 따라서 거리 행렬은 핵심점의 상대 배치를 평가하고, 장면 항은 정답 좌표까지의 직접적인 오차를 평가한다.

식 (17)과 (18)은 두 기하 제약을 증류 항과 결합한다.

$$
L_{\mathrm{structural}}
=
\lambda_{\mathrm{scene}}L_{\mathrm{scene}}
+
\lambda_{\mathrm{point}}L_{\mathrm{point}},
\qquad
L_{\mathrm{stu}}
=
L_{\mathrm{KL}}+L_{\mathrm{structural}}
$$

기본 가중치는 $\lambda_{\mathrm{scene}}=0.5$, $\lambda_{\mathrm{point}}=0.01$이다. 학습에서는 전체 점의 $1/30$을 핵심점으로 사용한다. $n=M/30$이면 거리 행렬의 원소 수가 $M^2$에서 $n^2$로 줄어 전체 점을 쓸 때의 $1/900$이 된다. 이 비율은 거리 행렬의 원소 수에 한정된다.

학생과 보조 모델은 교사 가중치로 초기화한 뒤 교대로 최적화한다. 교사는 고정한다.

```text
학생 갱신
    학생 출력 G0를 교란해 Gt를 만들고 교사와 보조 모델에 (Gt, P, t)를 입력한다.
    식 (11)의 증류 기울기와 정답 G로 계산한 구조 손실의 기울기로 학생을 갱신한다.

보조 모델 갱신
    학생 출력 G0를 잡음 예측 학습의 원본 장면으로 사용한다.
    식 (5)에 따라 주입한 잡음을 예측하도록 보조 모델을 갱신한다.
```

## 같은 LiDiff 아키텍처와 후처리에서 비교한 프레임당 시간

논문은 SemanticKITTI와 KITTI-360에서 LiDiff를 교사로 사용한다. 학생은 교사와 같은 네트워크 아키텍처를 쓰며, `Refined` 설정은 LiDiff의 정제 네트워크로 완성 장면을 후처리한다. 표 1과 2의 시간은 공식 코드와 제공된 체크포인트를 바탕으로 추정한 프레임당 초다. 챔퍼 거리(Chamfer Distance, CD), 젠슨–섀넌 발산(Jensen–Shannon Divergence, JSD), 지구 이동 거리(Earth Mover’s Distance, EMD)는 낮을수록 정답에 가깝다. `—`는 수치가 보고되지 않은 칸이다.

**표 1. SemanticKITTI 장면 완성 결과**

| 모델 | CD ↓ | JSD ↓ | EMD ↓ | 시간(초/프레임) ↓ |
|---|---:|---:|---:|---:|
| LMSCNet | 0.641 | 0.431 | — | 0.40 |
| LODE | 1.029 | 0.451 | — | 1.76 |
| MID | 0.503 | 0.470 | — | 6.42 |
| PVD | 1.256 | 0.498 | — | 262.54 |
| LiDiff | 0.434 | 0.444 | 22.15 | 30.38 |
| LiDiff (Refined) | 0.375 | 0.416 | 23.16 | 30.55 |
| ScoreLiDAR | 0.406 | 0.425 | 23.14 | 5.16 |
| ScoreLiDAR (Refined) | 0.342 | 0.399 | 23.26† | 5.37 |

**표 2. KITTI-360 장면 완성 결과**

| 모델 | CD ↓ | JSD ↓ | EMD ↓ | 시간(초/프레임) ↓ |
|---|---:|---:|---:|---:|
| LMSCNet | 0.979 | 0.496 | — | 0.38 |
| LODE | 1.565 | 0.483 | — | 1.64 |
| MID | 0.637 | 0.476 | — | 6.23 |
| LiDiff | 0.564 | 0.459 | 21.98 | 29.18 |
| LiDiff (Refined) | 0.517 | 0.446 | 22.96 | 29.43 |
| ScoreLiDAR | 0.472 | 0.444 | 22.80 | 4.98 |
| ScoreLiDAR (Refined) | 0.452 | 0.437 | 23.02 | 5.14 |

표 1·2에서 양쪽에 후처리를 적용하면 ScoreLiDAR의 프레임당 시간은 두 데이터셋 모두 LiDiff의 5분의 1 이하로 줄고 CD와 JSD도 낮아진다. 두 표에서 ScoreLiDAR의 EMD는 후처리 전과 후 모두 LiDiff보다 높다. LMSCNet은 두 데이터셋에서 ScoreLiDAR보다 빠르며 CD는 더 높다.

## 구조 손실을 제거한 결과와 4스텝 아래에서 커지는 CD

표 3은 후처리를 적용한 ScoreLiDAR에서 장면 항과 점 항을 합친 구조 손실 전체를 제거한 비교다. 구조 손실을 제거한 행은 두 데이터셋 모두 CD, JSD, EMD의 보고값이 높다. CD는 SemanticKITTI에서 $0.342\to0.419$, KITTI-360에서 $0.452\to0.549$로 증가한다.

**표 3. 구조 손실 제거 실험**

| 데이터셋 | 모델 | CD ↓ | JSD ↓ | EMD ↓ |
|---|---|---:|---:|---:|
| SemanticKITTI | ScoreLiDAR (Refined) | 0.342 | 0.399 | 23.26† |
| SemanticKITTI | 구조 손실 제거 (Refined) | 0.419 | 0.430 | 24.61 |
| KITTI-360 | ScoreLiDAR (Refined) | 0.452 | 0.437 | 23.02 |
| KITTI-360 | 구조 손실 제거 (Refined) | 0.549 | 0.445 | 24.56 |

표 4는 SemanticKITTI에서 샘플링 스텝을 바꾼 결과다. 같은 후처리 조건의 행을 보면, LiDiff를 50스텝에서 8스텝으로 줄였을 때 처리 시간과 JSD는 낮아지고 CD와 EMD는 높아진다. 후처리를 적용한 8스텝끼리 비교하면 ScoreLiDAR의 시간, CD, JSD가 LiDiff보다 낮다.

**표 4. SemanticKITTI 샘플링 스텝 비교**

| 모델 | 스텝 | CD ↓ | JSD ↓ | EMD ↓ | 시간(초/프레임) ↓ |
|---|---:|---:|---:|---:|---:|
| LiDiff | 50 | 0.434 | 0.444 | 22.15 | 30.38 |
| LiDiff (Refined) | 50 | 0.375 | 0.416 | 23.16 | 30.55 |
| LiDiff | 8 | 0.447 | 0.432 | 24.90 | 5.69 |
| LiDiff (Refined) | 8 | 0.411 | 0.406 | 25.74 | 5.92 |
| ScoreLiDAR (Refined) | 8 | 0.342 | 0.399 | 23.14† | 5.37 |
| ScoreLiDAR (Refined) | 4 | 0.326 | 0.386 | 23.98 | 3.23 |
| ScoreLiDAR (Refined) | 2 | 0.403 | 0.379 | — | 1.85 |
| ScoreLiDAR (Refined) | 1 | 0.548 | 0.384 | — | 1.10 |

_† SemanticKITTI에서 정제한 ScoreLiDAR의 EMD는 표 1·3에서 23.26, 표 4의 8스텝 행에서 23.14로 보고됐다._

ScoreLiDAR의 스텝을 줄이면 처리 시간은 짧아지고, 품질 지표의 변화는 지표마다 다르다. 표 4에서 4스텝은 CD가 가장 낮고, 2스텝은 JSD가 가장 낮다. 1스텝은 1.10초에 장면을 완성하며, 같은 후처리를 적용한 50스텝 LiDiff보다 CD는 높고 JSD는 낮다. 1·2스텝의 EMD는 미보고다.

## 차량 복원 사례와 36개 핵심점의 상대 배치

KITTI-360의 그림 4에는 정답 장면 왼쪽에 차량 두 대가 있는 사례가 나온다. LiDiff의 50스텝 결과에서는 같은 영역에 한 대가 나타나고, ScoreLiDAR의 8스텝 결과에서는 두 대가 나타난다. 두 결과 모두 후처리를 적용한 설정이다.

![KITTI-360의 희소 입력, 정답, 50스텝 LiDiff와 8스텝 ScoreLiDAR 결과](/assets/img/posts/distilling-diffusion-models-to-efficient-3d-lida/figure4.jpg){: w="800" }
_그림 4. 입력과 정답을 기준으로 왼쪽 차량 영역을 비교한 사례._

그림 5에서는 정답점과 생성점 사이의 거리 분포를 비교하고, 별도로 36개 핵심점의 대응을 잡아 거리 행렬 차이를 시각화한다. 두 데이터셋에서 관찰된 행렬 차이는 LiDiff, 구조 손실을 제거한 ScoreLiDAR, 구조 손실을 포함한 ScoreLiDAR 순으로 작아졌다. 같은 입력에 대한 두 모델의 결과 중 정답에 더 가깝다고 생각하는 장면을 고르게 한 사용자 평가에서 ScoreLiDAR의 선호 비율은 65%였다.

![두 데이터셋에서 대응점 거리 분포와 핵심점 거리 행렬의 차이를 비교한 시각화](/assets/img/posts/distilling-diffusion-models-to-efficient-3d-lida/figure5.jpg){: w="800" }
_그림 5. 막대그래프는 대응점 간 거리의 분포, 히트맵은 핵심점 쌍 사이 거리의 오차를 보여준다._

주요 정량 결과의 적용 범위는 LiDiff를 교사로 사용한 두 데이터셋의 기하 장면 완성이다. 저자들은 학생 모델의 성능이 교사의 성능에 의존한다고 밝힌다. 의미론적 장면 완성(semantic scene completion)은 보충자료의 예비 실험에서 다뤘으며, 저자들은 더 폭넓은 검증이 필요하다고 본다.
