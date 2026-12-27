---
title: "COMPC: COMPLETING A 3D POINT CLOUD WITH 2D DIFFUSION PRIORS"
seo_title: "ComPC 논문 리뷰: 2D 확산 모델로 3D 점군 완성하기"
date: 2026-11-26 03:58:29 +0900
permalink: /posts/compc-completing-a-3d-point-cloud-with-2d-diffus/
categories:
  - AI
  - Paper Review
tags: [paper-review, point-cloud-completion, gaussian-splatting, diffusion-models, signed-distance-field]
description: "ComPC는 부분 점군에서 렌더링한 기준 영상과 사전 학습된 2D 확산 모델로 누락된 형상을 복원한다. 입력별로 최적화한 3D 가우시안에서 표면점을 골라 점 밀도를 고르게 재표본화한다."
related: [genpc-zero-shot-point-cloud-completion-via-3d-ge, pcdreamer-point-cloud-completion-through-multi-v, 2d-gaussian-splatting-for-geometrically-accurate]
paper:
  authors: "Tianxin Huang, Zhiwen Yan, Yuyang Zhao, Gim Hee Lee"
  venue: "ICLR 2025"
  presentation: "Poster"
  institutions: ["National University of Singapore"]
  url: "https://tianxinhuang.github.io/projects/ComPC/"
---

## 입력 점군을 렌더링해 확산 모델의 조건 만들기

물체를 한쪽에서 스캔하면 가려진 표면은 점군(point cloud)에 남지 않는다. ComPC는 입력 점군의 3D 좌표에서 기준 영상을 만들고, 사전 학습된 2D 확산 모델 Zero 1-to-3의 시점별 신호로 가려진 형상을 복원한다. 점군 완성용 지도학습 데이터셋을 따로 구축할 필요 없이 각 입력에 대해 3D 가우시안을 최적화한다. [논문 프로젝트 페이지](https://tianxinhuang.github.io/projects/ComPC/)

PCN 계열의 지도학습 방식은 부분 점군과 완성 점군의 쌍에서 복원을 학습한다. 이 방식은 물체 범주나 스캔 데이터가 학습 조건과 달라지면 성능이 떨어질 수 있다. SDS-Complete는 테스트 시점에 신경 표면을 최적화한다. 입력점에서 부호 거리 함수(signed distance field, SDF)의 값이 0이 되도록 표면을 제약하고, 사람이 작성한 텍스트를 조건으로 받는 Stable Diffusion의 점수 증류 샘플링(score distillation sampling, SDS)으로 가려진 부분을 채운다.

ComPC는 PFNet의 프랙털 완성(fractal completion) 전략을 따라 관측된 형상을 고정하고 누락 영역을 채운다. 3D 표현에는 Kerbl 등의 3D 가우시안 스플래팅(3D Gaussian Splatting, GS)을 쓰고, 최적화에는 Zero 1-to-3의 SDS 신호를 가우시안에 전달하는 DreamGaussian의 방식을 참고한다. Zero 1-to-3는 기준 영상과 카메라 변환을 조건으로 받으므로 부분 점군을 렌더링한 영상을 복원의 조건으로 쓸 수 있다.

![신경망 기반 완성, SDS-Complete, ComPC의 입력과 3D 표현 비교](/assets/img/posts/compc-completing-a-3d-point-cloud-with-2d-diffus/figure1.png){: w="800" }
_그림 1. SDS-Complete는 텍스트를 조건으로 신경 표면을 최적화하고, ComPC는 부분 점군에서 렌더링한 영상을 조건으로 3D 가우시안을 최적화한다._

## 앞쪽에서 보이는 점과 평균 깊이로 기준 시점 고르기

자기 가림(self-occlusion)으로 일부가 빠진 점군도 적어도 한 시점에서는 물체의 형상이 거의 온전하게 보이는 경우가 많다. 부분 가우시안 초기화(Partial Gaussian Initialization, PGI)는 이 특성을 이용해 후보 시점 중 입력 형상을 가장 잘 드러내는 자세를 고르고, 그 자세에서 기준 영상 $I_{\mathrm{in}}$을 렌더링한다.

$P_{\mathrm{in}}$은 입력 3D 점군, $G_{\mathrm{in}}$은 각 입력점을 중심으로 둔 가우시안 집합이다. 필터 $h(G_{\mathrm{in}},V_n)$는 후보 카메라 자세 $V_n$에서 맨 앞에 보이는 가우시안의 인덱스를 반환한다. 식 (1)은 이 인덱스로 고른 입력점과 전체 입력점을 비교해 기준 자세 $V_p$를 정한다.

$$
V_p=\arg\min_{V_n}\left[
\mathrm{CD}\bigl(P_{\mathrm{in}}[h(G_{\mathrm{in}},V_n)],P_{\mathrm{in}}\bigr)
+w_0\,\mathrm{Depth}(P_{\mathrm{in}},V_n)
\right].
$$

챔퍼 거리(Chamfer distance, CD) 항은 가시점으로 이루어진 부분집합이 입력 형상을 얼마나 잘 대표하는지 측정한다. 깊이 항은 후보 자세에서 입력점의 평균 깊이를 계산해 가까운 관측을 선호하게 한다. 논문은 점군 주변에 균등하게 배치한 카메라 위치 5,000개를 평가하며, 깊이 항의 가중치 $w_0$는 $10^{-3}$이다.

기준 영상을 만들 때 입력 가우시안의 불투명도(opacity)는 1로 고정한다. 색상은 Open3D로 추정한 표면 법선 벡터의 각 성분 $n$에 $(1+n)/2$를 적용해 $[-1,1]$에서 $[0,1]$로 옮긴 값이다. 이 법선 지도(normal map)에서 색은 표면의 방향을 나타낸다. 렌더링한 $I_{\mathrm{in}}$은 확산 모델의 조건이 되고, $G_{\mathrm{in}}$은 복원 과정에서 입력 형상을 보존하도록 고정한다.

![기준 영상 생성, 누락 형상 최적화, 표면점 추출로 이어지는 ComPC 파이프라인](/assets/img/posts/compc-completing-a-3d-point-cloud-with-2d-diffus/figure2.png){: w="800" }
_그림 2. 부분 가우시안 초기화에서 만든 기준 영상과 입력 가우시안을 누락 영역 복원에 사용한다. 복원 뒤에는 가우시안 중심에서 표면점을 추출하고 격자 풀링으로 재표본화한다._

## 가우시안 크기를 공유하고 렌더링에서 불투명도를 이산화하기

제로샷 프랙털 완성(Zero-shot Fractal Completion, ZFC)은 입력점에 표준편차 $\sigma_n=0.05$인 가우시안 잡음을 더한 점군 $P_N$으로 보완용 가우시안 $G_m$을 초기화한다. 잡음은 초기 중심을 관측점 주변으로 퍼뜨린다. $G_m$은 하나의 스칼라 크기 $G_m^s$를 공유한다. 초기값은 $P_N$에서 각 점의 최근접 이웃까지의 거리를 평균한 값이다. 식 (4)의 정규화 항은 최적화 중 공유 크기가 커지는 데 비용을 부과한다. 논문에서 가중치 $w_1$은 $10^3$이다.

$$
L_{\mathrm{mreg}}=w_1\lvert G_m^s\rvert.
$$

연속 불투명도를 쓰면 표면 주변에 흩어진 가우시안도 중간 불투명도로 영상에 기여한다. 이 경우 렌더링한 영상에서 표면이 드러나도 중심 좌표는 표면 주변에 퍼져 있을 수 있다. 식 (2)의 입력 불투명도를 $a$, 렌더링에 쓰는 값을 $a_{\mathrm{render}}$, 원문의 불투명도 양자화 연산을 $q$로 표기하면 다음과 같다.

$$
a_{\mathrm{render}}=f_{\mathrm{stop}}\bigl(q(a)-a\bigr)+a,
\qquad
q(a)=\begin{cases}
1 & a>0.5,\\
\delta & a\leq 0.5.
\end{cases}
$$

논문의 설정은 $\delta=0.01$이다. 순전파에서는 $-a$와 $+a$가 상쇄되어 $q(a)$가 렌더러에 전달된다. 역전파에서는 $f_{\mathrm{stop}}$이 괄호 안의 기울기를 차단하므로 마지막 $+a$ 경로를 통해 이산화 연산의 국소 기울기 1이 전달된다. 저자들은 낮은 불투명도를 0에 더 가깝게 두면 해당 가우시안을 최적화하기 어려워질 수 있다고 설명한다.

![연속 불투명도와 이산 불투명도에서 가우시안 중심이 분포하는 차이](/assets/img/posts/compc-completing-a-3d-point-cloud-with-2d-diffus/figure3.png){: w="700" }
_그림 3. 불투명도를 이산화하면 렌더링에 거의 기여하지 않는 가우시안을 표면 추출 단계에서 걸러낼 수 있다._

## 새 시점의 SDS 기울기와 기준 시점의 보존 제약

고정된 $G_{\mathrm{in}}$과 최적화할 $G_m$을 합쳐 $G_{\mathrm{all}}$을 구성한다. 임의로 고른 카메라 자세 $V_i$에서 $G_{\mathrm{all}}$을 렌더링한 영상이 $I_i$다. $f_Z$는 Zero 1-to-3의 확산 모델이고, $t$는 확산 시간 단계, $\epsilon$은 표준 잡음이다. 식 (3)은 모델의 잡음 예측값과 $\epsilon$의 차이를 렌더러의 미분을 통해 가우시안 파라미터로 전달한다.

$$
\nabla_{G_{\mathrm{all}}}L_{\mathrm{SDS}}
=\mathbb{E}_{t,\epsilon}\!\left[
\bigl(\epsilon_{f_Z}(I_i;I_{\mathrm{in}},V_i,t)-\epsilon\bigr)
\frac{\partial I_i}{\partial G_{\mathrm{all}}}
\right].
$$

$I_{\mathrm{in}}$과 $V_i$는 잡음 예측에 기준 영상의 형상과 현재 시점 정보를 제공한다. 두 가우시안 집합이 모두 영상에 기여하며, 최적화는 $G_m$에만 적용한다.

고정된 입력 가우시안도 기준 시점에서 새 가우시안에 가려질 수 있다. 보존 제약(Preservation Constraint)은 이때 앞쪽에 보이는 중심 집합이 입력 형상에서 벗어나는 정도를 줄인다. $P_G$를 $G_{\mathrm{all}}$의 중심 좌표 배열로 두면, 식 (5)는 기준 자세 $V_p$에서 보이는 중심 $P_{\mathrm{pre}}=P_G[h(G_{\mathrm{all}},V_p)]$를 입력점과 비교한다. 가중치 $w_2$는 $10^2$다.

$$
L_p=w_2\,\mathrm{CD}(P_{\mathrm{pre}},P_{\mathrm{in}}).
$$

## 여러 시점의 가시 중심을 모아 격자에서 다시 샘플링하기

최적화된 가우시안의 중심에는 표면 아래의 점도 섞여 있다. 점군 추출(Point Cloud Extraction, PCE)의 첫 단계는 불투명도와 다중 시점 가시성으로 표면 후보를 고른다. 논문의 알고리즘 1을 계산 순서로 풀면 다음과 같다.

```text
유효 가우시안 = G_all에서 불투명도가 0.5보다 큰 항목
유효 중심 = P_G에 같은 불투명도 마스크를 적용한 좌표
가시 인덱스 = 빈 목록

균등하게 배치한 카메라 자세 500개 각각에 대해
    h(유효 가우시안, 카메라 자세)가 반환한 인덱스를 목록에 추가

P_surf = 유효 중심에서 중복을 제거한 가시 인덱스에 해당하는 좌표
```

필터 $h$가 반환하는 인덱스는 불투명도 마스크를 적용한 뒤의 배열을 기준으로 한다. 따라서 중심 배열에도 같은 마스크를 적용한 뒤 인덱스로 접근해야 한다. 이렇게 여러 시점 중 한 곳에서라도 맨 앞에 보인 중심을 모아도 입력 영역과 새로 채운 영역의 점 밀도 차이는 남을 수 있다.

ZFC 안에서 점 밀도를 높이면 최적화 비용이 커진다. 격자 풀링(Grid Pulling)은 표면점을 추출한 뒤 연속 표면을 맞추고, 그 표면에서 점을 다시 샘플링한다. NeuralPull에서 가져온 연산은 3D 좌표 $p$를 받아 스칼라 부호 거리를 반환하는 다층 퍼셉트론(multilayer perceptron, MLP) 기반 SDF $g(p)$를 쓴다. 샘플 점군 $P_{\mathrm{sam}}$의 각 점을 $g$의 값과 공간 기울기에 따라 표면 쪽으로 이동시켜 $P_{\mathrm{pull}}$을 얻는다. 식 (6)은 이동한 점군과 기준 표면 점군 $P_{\mathrm{gt}}$의 거리를 잰다.

$$
L_{\mathrm{pull}}(P_{\mathrm{sam}},P_{\mathrm{gt}})
=\mathrm{CD}(P_{\mathrm{pull}},P_{\mathrm{gt}}).
$$

ComPC에서 기준 표면 점군은 앞서 추출한 $P_{\mathrm{surf}}$다. $P_{\mathrm{far}}$는 $P_{\mathrm{surf}}$의 3D 경계 상자 안에서 무작위로 뽑고, $P_{\mathrm{near}}$는 $P_{\mathrm{surf}}$에 표준편차 $\sigma_0=0.005$인 가우시안 잡음을 더해 만든다. 두 풀링 손실 $L_{\mathrm{far}}$와 $L_{\mathrm{near}}$는 같은 표면 점군을 기준으로 삼는다. 원거리 샘플은 경계 상자 안의 넓은 영역을 다루고, 근거리 샘플은 추출한 표면 주변을 조밀하게 다룬다.

이동한 점 $x$마다 입력 점군의 최근접점 $p_{\mathrm{in}}(x)$와 그 거리 $d(x)$를 구한다. 식 (7)의 병합 층 $g_m$을 점 하나에 대한 보간으로 쓰면 다음과 같다.

$$
g_m(x,P_{\mathrm{in}})
=e^{-d(x)/\sigma}\,p_{\mathrm{in}}(x)
+\bigl(1-e^{-d(x)/\sigma}\bigr)x.
$$

$\sigma>0$인 범위에서 최근접 거리가 짧을수록 관측점의 가중치가 커진다. 같은 양의 거리에서는 $\sigma$가 클수록 관측점의 영향이 커진다. 병합 손실 $L_{\mathrm{mer}}$는 병합된 점군과 $P_{\mathrm{surf}}$를 풀링 손실에 넣고, 학습되는 $\sigma$에 정규화 항 $w_3\lVert\sigma\rVert_2$를 더한다. 논문의 가중치 $w_3$는 $0.1$이며, 식 (8)은 세 손실을 합친다.

$$
L_g=L_{\mathrm{far}}+L_{\mathrm{near}}+L_{\mathrm{mer}}.
$$

SDF를 맞춘 뒤에는 $P_{\mathrm{surf}}$의 경계 상자에 $128^3$ 크기의 3D 격자 $\mathcal{G}$를 놓는다. 단위 격자 셀의 대각선 길이가 $r$일 때 후보 점군은 $P_s=\{p\in\mathcal{G}\mid g(p)<0.5r\}$이다. 선택한 점을 표면 쪽으로 이동시키고 입력 점군과 병합하면 최종 점군 $P_{\mathrm{out}}$이 된다. 평가 때는 이 조밀한 출력에서 비교에 필요한 수만큼 점을 샘플링한다.

![학습한 SDF로 격자점을 표면에 당긴 뒤 입력점과 병합하는 과정](/assets/img/posts/compc-completing-a-3d-point-cloud-with-2d-diffus/figure4.png){: w="800" }
_그림 4. 격자가 초기 샘플의 간격을 정하고, 풀링과 병합이 샘플을 복원 표면과 원래 관측점 쪽으로 이동시킨다._

## 합성 점군과 Redwood 스캔에서의 거리 비교

합성 실험은 완전한 물체 모델 10개를 여러 시점에서 샘플링해 부분 입력을 만들었다. Redwood에서는 단일 스캔을 입력으로, 여러 스캔을 합친 점군을 정답으로 사용했다. Redwood의 범주 내·외는 비교 대상인 지도학습 완성 네트워크의 학습 범주를 기준으로 구분했다.

두 실험은 점군을 표준화하고 16,384개 점에서 L1 챔퍼 거리(CD)와 어스 무버 거리(Earth Mover’s Distance, EMD)를 비교했다. 두 지표 모두 낮을수록 좋다. 표의 수치는 원 지표에 $10^2$를 곱한 값이며, 합성·Redwood의 ComPC 결과는 세 번 반복한 실험의 평균이다. SDS-Complete와의 비교는 Redwood에서 진행했다. 논문은 SDS-Complete의 결과를 다시 최적화하고 좌표 범위를 $[-0.5,0.5]$에 맞췄다.

| 평가 대상 | ComPC 평균 CD / EMD | 비교군 최저 평균 CD | 비교군 최저 평균 EMD |
| --- | ---: | ---: | ---: |
| 합성 물체 10개 | 1.43 / 1.88 | 3.68 (ShapeFormer) | 4.44 (ShapeFormer) |
| Redwood 범주 내 | 1.35 / 2.03 | 2.15 (SDS-Complete) | 3.16 (SDS-Complete) |
| Redwood 범주 외 | 2.57 / 3.17 | 3.09 (SeedFormer) | 4.69 (SDS-Complete) |

그림 5에서 ComPC는 부분 입력에서 보이지 않던 찻주전자의 손잡이를 복원했다. Redwood의 테이블 스캔(`Table`)에서는 SDS-Complete의 CD와 EMD가 각각 1.35와 2.30으로 ComPC의 1.67과 3.11보다 낮았다. 삼륜차(`Tricycle`)에서는 PointAttN의 CD 1.72가 ComPC의 2.42보다 낮았고, ComPC의 EMD 1.94가 PointAttN의 3.59보다 낮았다.

![합성 물체의 부분 입력, 완성 결과, 정답 점군 비교](/assets/img/posts/compc-completing-a-3d-point-cloud-with-2d-diffus/figure5.jpg){: w="800" }
_그림 5. 합성 점군의 정성 비교에는 가려진 찻주전자 손잡이를 복원한 사례가 포함된다._

![Redwood 실제 스캔에서 지도학습 방식과 테스트 시점 완성 방식의 결과 비교](/assets/img/posts/compc-completing-a-3d-point-cloud-with-2d-diffus/figure6.jpg){: w="800" }
_그림 6. Redwood에서는 단일 관측에서 복원한 점군을 여러 스캔을 합친 정답과 비교한다._

## 법선 색상과 표면 재샘플링이 CD·EMD에 미친 영향

기준 영상의 색상 전략을 바꾼 표 3은 Redwood의 범주 내·외 지표를 평균해 비교한다. 법선으로 색을 지정한 경우 두 거리가 가장 낮았다. 저자들은 법선 색상이 표면 방향의 변화를 더 뚜렷하게 드러낸다고 해석한다.

| 기준 영상의 색상 전략 | CD | EMD |
| --- | ---: | ---: |
| 깊이 | 2.25 | 2.88 |
| 정규화 좌표 | 2.01 | 2.64 |
| 법선 | 1.96 | 2.60 |

표 4는 시점별 가이던스에 각 구성을 순차로 추가한 결과를 보여준다.

| 누적 구성 | Redwood CD | Redwood EMD | 합성 CD | 합성 EMD |
| --- | ---: | ---: | ---: | ---: |
| 시점별 가이던스 | 1.98 | 3.20 | 3.35 | 6.01 |
| + 보존 제약 | 1.97 | 3.07 | 2.55 | 4.41 |
| + 가우시안 표면 추출 | 1.50 | 3.38 | 1.17 | 3.74 |
| + 격자 풀링 | 1.96 | 2.60 | 1.43 | 1.88 |

보존 제약을 추가하면 두 데이터의 거리 지표가 모두 내려간다. 표면 추출을 적용하면 두 데이터에서 CD가 낮아지고, EMD는 합성 데이터에서 낮아지며 Redwood에서 높아진다. 격자 풀링까지 적용하면 두 데이터에서 EMD가 낮아지는 동시에 CD는 높아진다. 저자들은 재샘플링으로 점 밀도가 고르게 바뀌며, 이 과정의 표면 변형이 위치 정밀도를 떨어뜨릴 수 있다고 설명한다.

![보존 제약과 표면 추출, 격자 풀링을 순서대로 추가한 점군 비교](/assets/img/posts/compc-completing-a-3d-point-cloud-with-2d-diffus/figure8.jpg){: w="800" }
_그림 8. 가우시안 표면 추출은 흩어진 중심 중 표면점을 고르고, 격자 풀링은 선택된 표면의 점 분포를 고르게 만든다._

부록의 Redwood 실험은 각 단계 안의 설계도 비교했다.

- **가우시안 표현.** 부록 A.2에서 저자들은 가우시안 중심에서 직접 추출한 중간 점군 $P_{\mathrm{surf}}$를 바탕으로 표현을 비교했다고 설명한다. 같은 절의 표 7에서 연속 불투명도와 개별 크기를 쓰는 구성은 CD/EMD 6.35/10.48이었다. 불투명도를 이산화하면 2.50/3.58, 공유 스칼라 크기까지 쓰면 1.96/2.60이었다. 정성 비교에서는 이산 불투명도를 적용한 표면점에서 잡음이 줄고, 크기를 공유한 결과에서 윤곽이 더 뚜렷해졌다.
- **고정된 입력 형상.** $G_{\mathrm{in}}$ 없이 $G_m$으로 전체 형상을 최적화했을 때 CD/EMD는 2.00/2.69였다. 입력 가우시안을 고정해 결합하면 1.96/2.60이었으며, 정성 비교에서는 관측된 세부 형상이 더 잘 남았다.
- **격자 풀링의 샘플과 병합.** 원거리 샘플만 쓴 구성은 3.11/3.11, 근거리 샘플을 추가한 구성은 2.04/2.64였다. 병합 층까지 추가하면 1.96/2.60이었고, 저자들이 제시한 예에서는 매끄러워진 표면에 입력 점군의 국소 형상이 더 잘 남았다.

## ShapeNet의 학습 범주와 KITTI LiDAR에서의 복원

ShapeNet 실험은 네 범주의 모델 16개를 비교했다. 지도학습 비교군의 학습 범주에 포함된 Chair와 Table에서 ComPC의 CD는 각각 1.38과 1.08이었고, 두 범주 모두 더 낮은 CD를 낸 비교군이 있었다. EMD는 ComPC가 각각 1.94와 1.56으로 가장 낮았다. 비교군의 학습 범주 밖인 Pistol과 Tower에서는 ComPC의 CD/EMD가 각각 1.09/1.63과 1.41/1.82로, 두 지표 모두 표에 나온 비교군보다 낮았다.

정답 점군이 없는 KITTI LiDAR 사례에서는 보행자, 자전거 이용자, 승용차, 트럭의 복원 결과를 정성적으로 비교했다. 부록은 격자 풀링에서 학습한 SDF에 마칭 큐브(Marching Cubes)를 적용해 메시(mesh)를 추출한 사례도 제시한다.

## 입력 잡음·결손 수준과 반복 복원의 변동

합성 입력에 넣은 잡음의 표준편차가 0에서 0.01로 증가했을 때 ComPC의 CD/EMD는 1.43/1.88에서 3.18/4.07로 높아졌다. 표준편차 0.01에서도 두 지표는 비교군보다 낮았고, 논문이 제시한 사례에서는 전체 윤곽을 복원했다. 결손 수준을 비교한 실험에서는 방위각을 15°씩 옮기며 얻은 연속 깊이 지도 1장, 3장, 7장으로 세 종류의 부분 입력을 만들었다. 세 조건에서 ComPC의 CD/EMD는 1.86/2.01, 1.76/2.04, 1.48/1.87이었다. 1장에서 3장으로 늘렸을 때는 CD가 내려가고 EMD는 소폭 올라갔다. 7장을 합쳤을 때 두 지표가 모두 가장 낮았다.

Redwood 범주 내 객체마다 ComPC와 SDS-Complete를 각각 네 번 최적화했다. ComPC의 평균 UHD와 MMD는 8.47과 1.30으로, SDS-Complete의 11.75와 1.73보다 낮았다. 반복 결과의 다양성이 클수록 높아지는 TMD는 ComPC가 0.54, SDS-Complete가 1.35였다. 이 실험에서 ComPC의 복원 결과는 반복 간에 서로 더 비슷했다.

## 가려진 얇은 표면의 복원 실패와 입력별 최적화 시간

논문은 가려진 얇은 표면이 실제보다 두껍게 복원된 사례를 보고한다. 가려진 영역에서는 2D 확산 모델이 추정한 그럴듯한 형상과 실제 물체의 세부 형상이 다를 수 있다.

최적화 비용은 점군마다 발생한다. 부록의 설정은 ZFC 1,000회와 PCE 5,000회이며, 저자들이 보고한 Redwood 점군 한 개의 처리 시간은 RTX A6000에서 약 15분이다. 논문이 인용한 SDS-Complete의 최대 1,950분은 선행 연구 보충자료에 보고된 최적화 시간이다. 입력마다 드는 최적화 비용을 고려해 저자들은 주 실험에 사용할 합성 객체와 Redwood 스캔을 선별했다.
