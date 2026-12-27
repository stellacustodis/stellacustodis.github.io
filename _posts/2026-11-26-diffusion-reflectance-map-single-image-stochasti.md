---
title: "Diffusion Reflectance Map: Single-Image Stochastic Inverse Rendering of Illumination and Reflectance"
seo_title: "DRMNet 논문 리뷰: 사진 한 장으로 조명과 재질 추정하기"
date: 2026-11-26 00:16:54 +0900
permalink: /posts/diffusion-reflectance-map-single-image-stochasti/
categories:
  - AI
  - Paper Review
tags: [paper-review, inverse-rendering, diffusion, reflectance-map, illumination-estimation]
description: "DRMNet은 표면 법선이 주어진 균질 재질 물체의 사진 한 장에서 주변 조명과 재질을 함께 추정한다. 재질이 조명의 세부를 감쇠시키는 과정을 반사 맵 공간에서 모델링하고, 역방향으로 완전 거울에 해당하는 조명 후보를 생성한다."
related: [ddpm, diffusion-posterior-sampling]
paper:
  authors: "Yuto Enyo, Ko Nishino"
  venue: "CVPR 2024"
  presentation: "Highlight"
  institutions: ["Kyoto University"]
---

## 표면 반사가 감쇠시키는 조명 주파수

물체 사진 한 장에서 조명과 재질을 함께 추정하는 역렌더링(inverse rendering)에서는 형상을 알아도 여러 조명과 재질의 조합이 비슷한 외관을 만들 수 있다. 이 논문은 재질이 균질하고 표면 법선이 주어진 물체를 대상으로, 영상을 희소 반사 맵(reflectance map)으로 옮긴 뒤 ObsNet으로 그 맵을 완성한다. Diffusion Reflectance Map Network(DRMNet)는 완성된 관측 맵을 받아 물체의 재질에서 완전 거울로 향하는 경로를 따라 조명 후보를 생성하면서 원래 물체의 재질 추정치를 갱신한다.

표면점 $\mathbf x$에서 관측 방향으로 나가는 복사휘도 $L_r$는 입사 방향별 조명 $L_i$에 재질의 양방향 반사 분포 함수(bidirectional reflectance distribution function, BRDF) $f_r$와 입사각의 코사인을 곱해 적분한 값이다. 식 (1)에서 $\omega'_i$와 $\omega'_o$는 표면의 국소 좌표계에서 각각 입사 방향과 출사 방향이고, $\Omega'$는 그 표면의 위쪽 반구다. $\mathbf n(\mathbf x)$는 표면 법선이다.

$$
L_r(\mathbf x,\omega'_o)
=
\int_{\Omega'}f_r(\omega'_i,\omega'_o)L_i(\omega'_i)
\bigl(\omega'_i\cdot\mathbf n(\mathbf x)\bigr)\,d\omega'_i.
$$

BRDF는 각 방향에서 들어온 빛이 관측 방향에 얼마나 기여하는지 정한다. 경계가 뚜렷한 광원이 있어도 반사 응답이 넓으면 여러 방향의 빛이 섞여 그 경계가 흐려진다. 색도 같은 곱 안에 들어가므로 녹색 외관은 녹색 조명으로도, 녹색 재질로도 설명할 수 있다. 법선을 알아도 적분 과정에서 감쇠된 조명 성분이 유일하게 결정되지는 않는다.

LIME은 확산 음영과 거울 반사를 이용해 조명을 추정한다. 저차 구면조화함수는 저주파를 표현하고 거울 반사는 희소한 고주파 정보를 제공한다. iBRDF는 미분 가능 렌더링을 이용해 조명과 반사 특성을 최적화하고, 동시기 연구인 DPI는 베이지안 역렌더링에서 조명의 확산 사전분포를 사용해 여러 조명 후보를 샘플링한다. DRMNet은 재질이 조명의 세부를 감쇠시키는 과정을 확산의 정방향 과정에 넣는다. 감쇠를 일으키는 재질도 미지수이므로 조명과 열화 연산자를 함께 추정하는 블라인드 역문제(blind inverse problem)다.

## 법선으로 옮긴 관측 맵과 ObsNet의 보완

논문은 표면 전체의 재질이 균질하다고 가정하고 국소 방향을 공통 좌표계로 회전시킨다. 법선 $\mathbf n$으로 표면점 $\mathbf x$를 유일하게 결정할 수 있으면, 고정된 관측 방향 $\omega_o$에서 본 복사휘도를 법선의 함수로 나타낼 수 있다. 식 (2)는 국소 적분 영역을 관측 방향 중심의 반구 $\Omega$로 근사한 반사 맵이다. $\omega_i(\mathbf n)$은 법선에 따라 달라지는 입사 방향의 좌표 변환을 나타낸다.

$$
L_r(\mathbf n)
=
\int_{\Omega}
f_r\bigl(\omega_i(\mathbf n),\omega_o\bigr)
L_i\bigl(\omega_i(\mathbf n)\bigr)
\bigl(\omega_i(\mathbf n)\cdot\mathbf n\bigr)\,d\omega_i.
$$

완전 거울의 반사 맵에서는 각 법선에 해당하는 거울 반사 방향으로부터 주변 조명 $L_i$를 읽을 수 있다. 물체의 외관과 복원할 조명을 같은 반사 맵 공간에서 다루므로, 조명과 재질을 추정하는 동안 영상과 3D 표면을 연결하는 복잡한 미분 가능 렌더링을 생략할 수 있다.

직교 투영에서는 카메라 좌표계의 관측 방향이 모든 픽셀에서 $[0,0,-1]$로 같으므로 각 픽셀의 복사휘도 $L_p$를 그 픽셀의 법선 $\boldsymbol n_p$에 대응시킨다. 실제 물체에서는 같은 법선에 여러 표면점이 대응할 수 있고, 자체 그림자나 상호 반사 때문에 그 복사휘도가 달라진다. 식 (13)은 이 영향을 줄이기 위해 목표 법선 $\boldsymbol n$과의 각도가 임계값 $\epsilon$보다 작은 픽셀을 모아 복사휘도의 중앙값을 취한다.

$$
\boldsymbol r(\boldsymbol n)
=
\operatorname{median}
\left\{
L_p \,\middle|\,
\theta_p:=\cos^{-1}(\boldsymbol n_p\cdot\boldsymbol n)<\epsilon
\right\}.
$$

관측된 법선이 덮지 않는 방향은 비어 있고, 중앙값을 취한 방향에도 그림자와 상호 반사의 영향이 남을 수 있다. 별도의 확산 모델인 ObsNet은 이 희소 맵에 조건화해 빈 영역을 채우고 관측값이 있는 영역도 다시 생성한다. 학습할 때는 여러 조명과 재질로 렌더링한 합성 반사 맵을 무작위로 선택한 물체의 법선 분포로 마스킹한다. 이렇게 완성한 관측 맵이 DRMNet의 입력 $L_r^{(K)}$다.

## Disney 재질 경로와 가우시안 관측 잡음

DRMNet은 Disney의 원칙 기반 BSDF(principled BSDF)에서 확산색 $\boldsymbol\rho_d$, 정반사 강도 $\rho_s$, 거칠기 $\alpha$, 금속성 $\gamma$를 사용한다. 이 파라미터 묶음을 $\Psi$로 쓰며 각 성분의 범위는 $[0,1]$이다. 식 (3)의 첫 항에서 $\boldsymbol\rho_d/\pi$는 확산 반사와 역반사 성분의 색과 크기를 정하고, $(1-\gamma)$는 금속성이 커질수록 이 묶음의 기여를 낮춘다. 정반사 항에는 네 파라미터가 모두 들어간다.

$$
\begin{aligned}
f_r(\boldsymbol{\omega}'_{\mathrm i},\boldsymbol{\omega}'_{\mathrm o};\Psi)
&=(1-\gamma)\frac{\boldsymbol\rho_d}{\pi}
\bigl(
f_{\mathrm{diff}}(\boldsymbol{\omega}'_{\mathrm i},\boldsymbol{\omega}'_{\mathrm o})
+f_{\mathrm{retro}}(\omega'_{\mathrm i},\omega'_{\mathrm o};\alpha)
\bigr)\\
&\quad+
f_{\mathrm{spec}}(\boldsymbol{\omega}'_{\mathrm i},\boldsymbol{\omega}'_{\mathrm o};
\boldsymbol\rho_d,\rho_s,\alpha,\gamma).
\end{aligned}
$$

$\Psi_0=[1,1,1,1,0,1]$은 거칠기가 0인 완전 거울의 파라미터 벡터다. 관측 물체의 재질을 $\Psi^{(K)}$라 하면, 역방향의 한 단계는 식 (4)처럼 현재 재질과 거울 사이의 차이를 $\eta\in(0,1)$배로 줄인다. 이를 $s=K-k$번 적용한 결과가 식 (5)다.

$$
\begin{aligned}
\Psi^{(k-1)}-\Psi_0 &= \eta\bigl(\Psi^{(k)}-\Psi_0\bigr),\\
\Psi^{(k)} &= \Psi_0+\eta^{K-k}\bigl(\Psi^{(K)}-\Psi_0\bigr).
\end{aligned}
$$

식 (4)를 거칠기 성분에 적용하면 $\alpha^{(k-1)}=\eta\alpha^{(k)}$이고, 한 단계의 거칠기 감소량은 $(1-\eta)\alpha^{(k)}$다. 거울에 가까워져 더 높은 조명 주파수가 반사 맵에 드러나는 구간일수록 거칠기 간격이 작아진다. 논문은 이 구간을 촘촘하게 거치는 것이 조명 복원에 도움이 된다고 설명한다.

정방향에서는 조명 $L_i$를 고정하고 완전 거울의 맵에서 관측 물체의 재질에 해당하는 맵으로 향한다. $f_r^{(k)}$는 식 (5)로 정한 $\Psi^{(k)}$의 BRDF다. 식 (8)은 이 재질로 렌더링한 반사 맵을 평균으로 삼고, 평균이 0이고 표준편차가 $\sigma$인 가우시안 관측 잡음을 더한다. $\mathbf I$는 반사 맵 성분 공간의 항등행렬이다.

$$
q\bigl(L_r^{(k)}\mid L_r^{(0)},f_r^{(K)}\bigr)
=
\mathcal N\!\left(
L_r^{(k)}
\,\middle|\,
L_r(\mathbf n;L_i,f_r^{(k)}),\sigma^2\mathbf I
\right).
$$

식 (6)은 같은 조명과 관측 물체의 재질에 조건화된 단계별 분포를 곱해 전체 정방향 경로를 표현한다. 각 단계는 그 단계의 재질로 직접 렌더링한 뒤 잡음을 더해 얻는다. 재질이 조명의 고주파를 감쇠시키고, 관측 잡음은 약하게 남은 성분을 구분하기 어렵게 만든다.

![재질에 따른 반사 맵 변화와 가우시안 관측 잡음을 나타낸 확산 경로](/assets/img/posts/diffusion-reflectance-map-single-image-stochasti/figure3.png){: w="700" }
_그림 3. 파란 경로는 서로 다른 조명과 재질의 조합이 비슷한 관측으로 이어지는 정방향을, 붉은 경로는 관측에서 가능한 조명을 생성하는 역방향을 나타낸다._

## IllNet과 RefNet의 역전이와 종료 조건

역방향의 각 단계에는 관측 맵 $L_r^{(K)}$와 현재 맵 $L_r^{(k)}$가 함께 들어간다. 다층 퍼셉트론(MLP)인 RefNet은 두 맵과 지금까지 진행한 단계 수 $s=K-k$를 받아 **원래 물체의 재질** $\Psi_\phi^{(K)}$를 추정한다. 현재 맵에 대응하는 재질 $\Psi_\phi^{(k)}$는 그 추정치를 식 (5)에 넣어 구한다. 잡음이 있는 현재 맵에서 점차 작아지는 재질 변화를 직접 회귀하는 부담을 줄이기 위해, 단계별 이동량은 경로식이 정하고 RefNet은 경로의 출발점 추정치를 갱신한다.

U-Net인 IllNet은 두 맵과 현재 재질 $\Psi_\phi^{(k)}$로 가우시안 역전이의 평균을 계산한다. 평균은 현재 맵에 IllNet이 예측한 잔차 $\varepsilon_\theta$를 더한 값이다. 식 (9)는 공분산을 $\delta^2\mathbf I$로 고정한 가우시안에서 다음 맵 $L_r^{(k-1)}$을 샘플링한다. 식 (7)의 역과정은 이 전이를 반복한다. $\theta$와 $\phi$는 각각 IllNet과 RefNet의 학습 파라미터다.

![관측 맵과 현재 맵에 조건화된 IllNet과 RefNet의 구조](/assets/img/posts/diffusion-reflectance-map-single-image-stochasti/figure2.png){: w="700" }
_그림 2. 위쪽은 관측 맵에서 거울 반사 맵으로 향하는 반복 과정이다. 아래쪽은 한 단계에서 RefNet이 추정한 재질이 IllNet의 입력에 합류하는 지점을 보여 준다._

추론에서는 $K$를 미리 정할 필요 없이 현재 재질과 완전 거울 사이의 유클리드 거리가 종료 허용오차보다 작아질 때까지 반복한다. 식 (5)에서 출발 재질과 거울 사이의 거리에 $\eta^s$가 곱해진다. 출발 재질 추정치가 반복마다 바뀌더라도 그 추정치가 유계이면 거울까지 거리의 상한은 $\eta^s$에 비례해 줄어든다. 이 추론 절차를 의사코드로 나타내면 다음과 같다.

```text
observed = ObsNet(raw_map)
current = observed
steps = 0

repeat:
    object_material = RefNet(current, observed, steps)
    current_material = mirror + eta^steps * (object_material - mirror)

    if norm_l2(current_material - mirror) < tolerance:
        return current, object_material

    residual = IllNet(current, observed, current_material)
    current = sample_gaussian(current + residual, reverse_covariance)
    steps = steps + 1
```

반환하는 두 값은 거울에 가까운 반사 맵으로 표현한 조명 후보와 입력 물체의 재질 추정치다. 관측에서 감쇠된 조명 세부는 역전이에서 샘플링하므로, 같은 관측에 조건화해도 다른 조명 후보가 나올 수 있다.

## 반사 맵과 재질 경로의 학습 손실

학습에서는 환경 맵, 관측 물체의 재질 파라미터, 정수 시간 단계 $k\in[1,K]$를 각각 균등하게 뽑는다. $K$는 식 (5)의 경로가 거울 파라미터의 종료 허용오차 안에 들도록 정한다. 논문은 관측 맵에 조건화한 최종 맵의 로그우도에 대한 변분 하한(evidence lower bound, ELBO)을 최대화하도록 학습 문제를 구성한다. 식 (10)의 조명 손실 $\mathcal L_i$는 역전이의 예측 평균과 단계 $k$의 재질로 렌더링한 무잡음 반사 맵 $L_r(\mathbf n;L_i,f_r^{(k)})$ 사이의 제곱오차다.

재질 손실은 현재 재질과 관측 물체의 재질에 대한 두 제곱 유클리드 오차를 더한다. 식 (11)의 $\Psi^{(k)}$와 $\Psi^{(K)}$는 정방향에서 사용한 파라미터이고, $\Psi_\phi^{(k)}$와 $\Psi_\phi^{(K)}$는 RefNet에 기반한 추정치다.

$$
\mathcal L_r
=
\mathbb E_{L_i,f_r,k}\left[
\left|\Psi_\phi^{(k)}-\Psi^{(k)}\right|_2^2
+
\left|\Psi_\phi^{(K)}-\Psi^{(K)}\right|_2^2
\right].
$$

식 (5)를 참값과 추정치에 적용해 차를 취하면 현재 단계의 재질 오차 벡터는 관측 물체의 재질 오차 벡터에 $\eta^s$를 곱한 값이다. 따라서 식 (11)의 첫 항은 두 번째 항에 $\eta^{2s}$를 곱한 값이 된다. 거울에 가까운 단계에서는 첫 항의 가중 효과가 줄어들고, 두 번째 항은 원래 물체의 재질에 대한 직접 감독을 유지한다. 최종 손실은 $\mathcal L=\lambda_i\mathcal L_i+\lambda_r\mathcal L_r$이며, 두 가중치는 조명과 재질 손실의 비중을 정한다.

## iBRDF 합성 구에서 검증한 조명과 재질

저자들은 Laval Indoor Dataset과 Poly Haven의 환경 맵을 조명으로 사용하고 Mitsuba3로 합성 반사 맵을 렌더링해 DRMNet과 ObsNet을 학습했다. 합성 평가는 측정 BRDF와 고동적 범위(HDR) 환경 맵으로 렌더링한 iBRDF 데이터셋의 구 이미지 중 일부를 사용했다. 재질 참값이 주어지는 데이터이므로 추정 BRDF를 직접 평가할 수 있다.

조명 지표는 $128\times256$ 해상도에서 계산한다. 스케일 불변 로그 RMSE는 노출이나 조명 전체 밝기에 따른 스케일 차이를 흡수하고, PSNR·SSIM·LPIPS는 HDR 조명을 톤 매핑(tone mapping)한 저동적 범위(LDR) 영상에서 계산한다. 재질의 로그 RMSE는 각 방법의 BRDF를 비모수 MERL 표현으로 평가하므로 모델의 파라미터 체계가 달라도 비교할 수 있다. 표 1에서 DRMNet은 조명 지표 네 개와 재질 로그 RMSE에서 가장 좋은 값을 기록했다.

| 방법 | 조명 logRMSE ↓ | 조명 PSNR ↑ | 조명 SSIM ↑ | 조명 LPIPS ↓ | 재질 logRMSE ↓ |
|---|---:|---:|---:|---:|---:|
| LIME | 5.74 | 8.7 | 0.24 | 0.70 | 1.88 |
| iBRDF | 3.20 | 11.5 | 0.34 | 0.67 | 1.01 |
| DPI | 4.22 | 10.8 | 0.25 | 0.68 | 2.03 |
| DRMNet | 2.62 | 14.4 | 0.59 | 0.59 | 0.66 |

![iBRDF 합성 데이터의 조명 파노라마와 추정 재질을 렌더링한 구 비교](/assets/img/posts/diffusion-reflectance-map-single-image-stochasti/figure5.jpg){: w="800" }
_그림 5. 입력마다 위 행은 조명의 구면 파노라마를, 아래 행은 재질을 점광원 아래에서 구에 적용한 결과를 보여 준다. 마지막 열은 참값이다._

## nLMVS-Real의 조명 정확도와 추정 시간

nLMVS-Real은 다섯 형상과 네 재질로 구성된 물체 20개를 여섯 조명 환경에서 촬영한 데이터셋이다. 물체 형상과 HDR 환경 맵의 참값이 주어지며, 저자들은 환경마다 한 시점의 영상으로 평가했다. 표 2에서 ALP는 알려진 조명 아래 찍은 다중 시점 영상으로 사전에 추정한 재질을 입력받는다. DRMNet은 주어진 형상을 사용해 단일 영상에서 조명과 재질을 함께 추정했다.

| 방법 | 조명 logRMSE ↓ | 조명 PSNR ↑ | 조명 SSIM ↑ | 조명 LPIPS ↓ | 추정 시간(초) ↓ |
|---|---:|---:|---:|---:|---:|
| LIME | 7.05 | 8.11 | 0.14 | 0.71 | 1.1 |
| iBRDF | 2.13 | 10.6 | 0.17 | 0.70 | 5048 |
| DPI | 3.57 | 12.6 | 0.27 | 0.65 | 1143 |
| ALP | 0.95 | 15.3 | 0.39 | 0.66 | 267 |
| DRMNet | 1.18 | 14.6 | 0.33 | 0.60 | 14.3 |

ALP는 logRMSE·PSNR·SSIM에서 앞섰고 DRMNet은 LPIPS가 가장 낮았다. 표에 보고된 추정 시간 기준으로 ALP는 DRMNet의 약 18.7배가 걸렸다. LIME은 추정 시간이 가장 짧았고 조명 지표 네 개에서 가장 불리한 값을 기록했다.

## 회전 재조명과 물체 교체

nLMVS-Real에서는 재질 참값을 알 수 없어 재조명(relighting)으로 재질 추정치를 평가했다. 입력 영상에서 추정한 재질에 다른 조명을 적용하고, 형상은 참조 영상에 맞게 회전시킨다. 물체 교체에서는 추정한 조명 아래에서 다른 물체를 렌더링한다. 조명 추정에 사용한 물체보다 고주파를 더 많이 반사하는 재질로 교체하면, 추정 조명이 그 재질의 외관을 만드는 데 필요한 방향별 세부를 담고 있는지 살펴볼 수 있다.

![nLMVS-Real에서 추정한 재질로 입력 물체를 다른 조명 아래 렌더링한 결과](/assets/img/posts/diffusion-reflectance-map-single-image-stochasti/figure7.jpg){: w="700" }
_그림 7. 형상을 참조 영상에 맞춰 회전시킨 뒤 추정 재질이 다른 조명에서 보이는 외관을 비교한다._

![nLMVS-Real에서 추정한 조명으로 다른 물체를 렌더링한 결과](/assets/img/posts/diffusion-reflectance-map-single-image-stochasti/figure8.jpg){: w="700" }
_그림 8. 교체한 물체의 외관에서 추정 조명의 방향별 세부를 비교한다._

표 4에서 각 점수는 logRMSE↓ / PSNR↑ / SSIM↑ / LPIPS↓ 순서다. ALP는 사전 취득한 재질을 필요로 하므로 입력 영상에서 추정한 재질을 검증하는 재조명 비교에서 제외됐다. DRMNet은 두 과제에서 모두 logRMSE·PSNR·LPIPS가 가장 좋았다. 표에 표시된 SSIM은 재조명에서 iBRDF와, 물체 교체에서 ALP와 공동 최고였다.

| 방법 | 회전 재조명 | 물체 교체 |
|---|---:|---:|
| LIME | 1.73 / 18.6 / 0.81 / 0.40 | 1.67 / 14.0 / 0.73 / 0.25 |
| iBRDF | 1.69 / 19.9 / 0.83 / 0.35 | 0.58 / 19.2 / 0.80 / 0.22 |
| DPI | 1.75 / 17.7 / 0.73 / 0.44 | 0.49 / 21.0 / 0.83 / 0.21 |
| ALP (사전 취득 재질) | — | 0.39 / 22.2 / 0.86 / 0.19 |
| DRMNet | 1.68 / 20.6 / 0.83 / 0.34 | 0.35 / 23.3 / 0.86 / 0.17 |

## DeLight-Net 실물 구에서 엇갈린 재조명 지표

DeLight-Net 실물 구 데이터셋은 추정 조명을 거울 구에 반사시킨 결과로 조명을 비교한다. 비교 방법인 DeLightNet은 반사 맵에서 이 조명을 직접 회귀하며, 직접 추정하는 성분은 조명에 한정된다. 표 3에서 DRMNet은 조명의 두 지표와 재조명 logRMSE에서 가장 낮았고, 재조명 DSSIM은 iBRDF가 가장 낮았다.

| 방법 | 조명 logRMSE ↓ | 조명 DSSIM ↓ | 재조명 logRMSE ↓ | 재조명 DSSIM ↓ |
|---|---:|---:|---:|---:|
| DeLightNet | 0.933 | 0.365 | 1.110 | 0.186 |
| iBRDF | 0.864 | 0.329 | 1.027 | 0.077 |
| DRMNet | 0.694 | 0.308 | 0.414 | 0.107 |

현재 모델은 물체 하나에 균질한 Disney 재질을 가정한다. 저자들은 위치에 따라 BRDF가 달라지는 표면을 다루는 기존 방식으로 재질별 영역 분할과 소프트 할당(soft assignment)을 예로 들고, 이러한 방식을 추후 검토하겠다고 밝혔다. 재질 표현을 확장하기 위한 후속 과제로는 iBRDF와 같은 학습형 BRDF의 도입을 제안했다.
