---
title: "Canadian Adverse Driving Conditions Dataset"
seo_title: "CADC 논문 리뷰: 캐나다 겨울 자율주행 데이터셋"
date: 2026-11-30 03:02:46 +0900
permalink: /posts/canadian-adverse-driving-conditions-dataset/
categories:
  - AI
  - Paper Review
tags: [paper-review, autonomous-driving, lidar, sensor-fusion, object-tracking]
description: "캐나다 워털루의 겨울 주행을 기록한 CADC는 동기화된 카메라 영상과 라이다 점군, 3D 객체 주석을 제공한다. 주행별 강설 등급은 라이다 스캔에서 제거한 점 개수에 기반한다."
related: [libre-the-multiple-3d-lidar-dataset, survey-on-lidar-perception-in-adverse-weather-co, seeing-through-fog-without-seeing-fog-deep-multi, benchmark-for-lidar-sensors-in-fog-is-detection, smart-degradation-a-dataset-for-lidar-degradatio]
paper:
  authors: "Matthew Pitropov, Danson Garcia, Jason Rebello, Michael Smart, Carlos Wang, Krzysztof Czarnecki and Steven Waslander"
  venue: "IJRR 2021"
  institutions: ["University of Waterloo", "University of Toronto"]
  arxiv: "https://arxiv.org/abs/2001.10117"
---

## 눈길에서 수집한 360° 영상과 3D 객체 라벨

눈이 내리면 라이다(lidar)는 눈 입자에서 반사된 신호를 받아들인다. 노면과 센서 광학부에 쌓인 눈도 주행 환경의 관측을 바꾼다. Canadian Adverse Driving Conditions(CADC)는 캐나다 워털루 지역에서 이런 겨울 주행 조건을 기록한 데이터셋이다. 카메라 8대의 영상과 360° 라이다 점군(point cloud)을 차량의 위치·자세 기록과 맞추고, 일부 프레임에는 3D 상자와 트랙 식별자를 제공한다.

저자들이 2019년 12월을 기준으로 비교한 데이터셋 가운데 nuScenes, Argoverse, Waymo Open Dataset은 카메라로 360° 시야를 확보했으며, 당시 이 세 데이터셋에는 강설 중에 수집한 시퀀스가 없었다. 위치추정과 지도 작성을 중심으로 구성된 Oxford RobotCar는 강설 중에 기록한 주행을 한 차례 포함했고 2D·3D 객체 주석을 제공하지 않았다. KITTI는 맑은 날에 수집했고 객체 주석 범위가 전방에 한정됐다.

수집에는 개조한 Lincoln MKZ 기반의 Autonomoose를 사용했다. 2018년 3월과 2019년 2월에 걸친 3일 동안 교통량과 강설 수준이 다른 75개 주행 시퀀스를 기록했다. Ximea MQ013CG-E2 카메라 8대는 각각 1280×1024 영상을 10 Hz로 취득하며, 전체 배치가 수평 360°를 덮는다. Velodyne VLP-32C는 32개 빔으로 수평 360°를 10 Hz로 스캔한다. Novatel OEM638을 사용하는 위성항법·관성항법 시스템은 차량의 위치와 자세를 제공한다. 센서별 시간 기록과 보정값도 함께 배포한다.

## 라이다가 정면을 지나는 순간에 카메라를 맞추는 방법

Autonomoose는 위성항법 수신기의 초당 펄스(pulse per second, PPS)에 동기화된 10 Hz 가변 주파수(variable frequency, VARF) 신호로 카메라 8대의 촬영을 시작한다. 라이다 센서 배열이 차량 정면의 위상 고정 각도(phase lock angle)를 지나는 때도 이 신호의 상승 에지에 맞춘다. 라이다 프레임의 타임스탬프는 이 정면 통과 시각을 가리킨다.

한 라이다 스캔은 차량 뒤쪽의 180° 절단 각도에서 시작해 시계 방향으로 회전한다. 왼쪽 반구의 점은 정면 통과 전에, 오른쪽 반구의 점은 정면 통과 후에 취득된다. 운동 보정(motion correction)은 후처리한 GPS/IMU 데이터에서 차량 운동을 구해 왼쪽 점을 더 늦은 시각으로, 오른쪽 점을 더 이른 시각으로 변환한다. 두 반구의 점을 카메라 촬영과 같은 기준 시각에 놓는 과정이다. 원시 배포본에는 보정 전후의 점군이 모두 들어 있다.

![차량 위에서 본 라이다 스캔과 카메라 촬영 기준각](/assets/img/posts/canadian-adverse-driving-conditions-dataset/fig4.png){: w="500" }
_그림 4. 차량 후방의 스캔 시작 각도와 차량 정면의 운동 보정 기준각._

카메라에 내부 시계가 없어 ROS(Robot Operating System)가 영상을 취득할 때 컴퓨터 시계로 타임스탬프를 붙인다. 정상 동작에서 영상 취득에 걸리는 시간이 VARF 주기인 0.1초보다 충분히 짧다는 전제 아래, 이 타임스탬프를 0.1초 단위로 절삭해 카메라의 촬영 시각을 근사한다. 차량 제어 메시지는 ROS의 CAN 드라이버가 수신했을 때 컴퓨터 시계로 기록한다. Xsens 관성측정장치(inertial measurement unit, IMU)는 GPS PPS와 컴퓨터 타임스탬프를 함께 사용하므로 컴퓨터 시계의 오차가 전달될 수 있다.

## 외부 보정 행렬로 라이다 점을 카메라에 옮기기

차체 기준 좌표계(`base_link`)의 원점은 후륜 차축 중앙이며, $x$는 전방, $y$는 왼쪽, $z$는 위쪽을 향한다. 라이다 좌표계는 축의 방향이 같고 원점은 라이다의 광학 중심에 있다. 카메라 좌표계의 원점은 각 카메라의 광학 중심이다. 카메라의 $x$는 오른쪽, $y$는 아래쪽, $z$는 영상면 방향을 향한다. 장착 과정에서 생긴 작은 축 오차까지 반영하려면 수집 날짜에 해당하는 `extrinsics.yaml`의 변환을 사용한다.

카메라 내부 보정(intrinsic calibration)은 `00.yaml`부터 `07.yaml`까지 카메라별로 제공한다. 식 (1)의 $f_x,f_y$는 각 영상축 방향의 초점거리로, 픽셀 단위다. $c_x,c_y$는 주점(principal point)의 픽셀 좌표이며, $s$는 영상축 사이의 스큐(skew)로 전단을 나타낸다.

$$
K =
\begin{bmatrix}
f_x & s & c_x \\
0 & f_y & c_y \\
0 & 0 & 1
\end{bmatrix}
\tag{1}
$$

렌즈 왜곡에는 Brown–Conrady 모델을 사용한다. 식 (2)의 $k_1,k_2,k_3$는 각각 2차·4차·6차 방사 왜곡 계수이며, $p_1,p_2$는 접선 왜곡 계수다. 파일의 계수 벡터에서 세 번째 방사 계수 $k_3$는 두 접선 계수 뒤에 온다.

$$
k_c =
\begin{bmatrix}
k_1 & k_2 & p_1 & p_2 & k_3
\end{bmatrix}
\tag{2}
$$

외부 보정(extrinsic calibration)은 좌표계 사이의 $4\times4$ 동차 변환 행렬을 제공한다. 식 (3)의 $G$는 GPS/IMU, $L$은 라이다를 뜻한다. $R_{LG}\in\mathbb{R}^{3\times3}$는 $G$에서 $L$로 향하는 회전이고, $t_{LG}\in\mathbb{R}^{3\times1}$은 같은 변환의 평행이동 벡터다. 아래 행의 $0$은 $1\times3$ 영벡터다.

$$
T_{LG} =
\begin{bmatrix}
R_{LG} & t_{LG} \\
0 & 1
\end{bmatrix}
\tag{3}
$$

GPS/IMU 좌표의 점 $p_G$에 $1$을 붙여 동차 좌표로 표현하고 $T_{LG}$를 곱하면, 앞의 세 성분이 라이다 좌표의 점 $p_L=R_{LG}p_G+t_{LG}$가 된다. 같은 표기법으로 카메라 좌표의 점 $p_C$를 라이다 좌표로 옮기면 $p_L=R_{LC}p_C+t_{LC}$다. 라이다 점을 영상에 투영할 때는 이 관계를 $p_C$에 대해 푼다. 회전행렬의 역행렬은 전치행렬이므로 평행이동을 먼저 뺀 뒤 회전을 되돌린다.

$$
p_C=R_{LC}^{\mathsf T}(p_L-t_{LC})
$$

개발 키트의 라이다 시각화 예제는 서로 대응하는 영상과 점군을 불러와 보정값으로 점을 영상에 투영한다. 라벨링 배포본에는 렌즈 왜곡을 제거한 영상이 들어 있으므로 투영할 때 그 영상의 픽셀 좌표계에 맞춘다.

![전방 카메라 이미지에 투영한 라이다 점군](/assets/img/posts/canadian-adverse-driving-conditions-dataset/fig17.jpg){: w="700" }
_그림 17. 주행 0027의 전방 영상에 라이다 점을 투영한 결과. 점의 색은 깊이를 나타낸다._

## 300 ms마다 고른 라벨 프레임과 배포 용량

원시 배포본인 `raw.zip`은 센서별 원래 샘플링 주기를 유지한다. `labeled.zip`은 원시 데이터에서 300 ms마다 한 프레임을 고른 부분집합으로, 주행당 약 15~30초에 해당하는 50~100프레임을 담는다. 센서 데이터는 가장 가까운 GPS/IMU 타임스탬프에 맞춘다. 라벨링 배포본의 각 프레임에는 왜곡을 제거한 카메라 영상, 운동을 보정한 라이다 점군, 기준국 데이터로 후처리한 RTK(real-time kinematic) 위치·자세가 들어 있다. 3D 주석은 주행별 `3d_ann.json`에 별도로 제공한다.

| 배포본 | 라이다 점군 수 | 카메라 이미지 수 | 주행 거리 (km) | 압축 크기 (GB) | 압축 해제 크기 (GB) |
|---|---:|---:|---:|---:|---:|
| Raw | 32,887 | 263,637 | 20.33 | 472.7 | 514.73 |
| Labeled | 7,000 | 56,000 | 12.94 | 92.76 | 97.79 |

규모와 주행 거리는 논문의 Table IV, 저장 용량은 Table V의 값이다. 각 배포본의 압축 전후 크기 차이가 작은 이유는 용량 비중이 가장 큰 영상이 이미 무손실 압축된 PNG로 저장돼 있기 때문이다.

원시 시퀀스에서 센서 스트림을 맞출 때는 센서별 `timestamps.txt`를 기준으로 대응 프레임을 찾는다. 2019년 2월 27일의 시퀀스 0066에는 카메라 00 영상 15장이 빠져 있으며, 해당 구간은 라벨링 데이터에서 제외됐다.

## 3D 상자의 좌표와 트랙별 집계

한 프레임의 주석은 3D 상자(cuboid) 목록이다. 상자의 중심 위치는 라이다 좌표로 기록한다. 상자의 방향각(yaw)은 라이다의 양의 $x$ 방향을 향할 때 $0$, 양의 $y$ 방향을 향할 때 $\pi/2$다. 물체 자체의 축은 $x$가 전방, $y$가 왼쪽, $z$가 위쪽이다. 치수 필드는 `dimensions.x`에 좌우 너비, `dimensions.y`에 앞뒤 길이, `dimensions.z`에 높이를 기록한다. 상자를 구성할 때는 앞뒤 길이를 물체의 전방 축에, 좌우 너비를 측면 축에 대응시킨다.

`uuid`는 같은 주행 시퀀스 안에서 여러 프레임에 걸쳐 상자를 식별한다. `stationary`는 시퀀스 전체에서 물체가 정지해 있었는지를 나타내며, 차량 클래스의 `Parked`, `Stopped`, `Moving`은 각 프레임에 붙는 상태 속성이다. `camera_used`는 상자에 주석을 달 때 사용한 카메라의 인덱스이며, `points_count`는 현재 프레임에서 상자 안에 들어 있는 라이다 점 개수다. 논문의 Figure 11은 내부에 라이다 점이 하나 이상 있는 상자만 세어서 프레임별 주석 개수의 분포를 보여준다.

Figure 12의 위쪽 그래프는 클래스별 고유 객체를 UUID 기준으로 세고, 아래쪽 그래프는 같은 객체가 여러 프레임에 나타날 때 프레임마다 인스턴스를 센다. 훈련 데이터에는 `Horse and Buggy`로 분류한 마차가 한 대 있으며, Table VI에서 이 클래스의 상자 인스턴스는 75개다. 프레임 단위로 데이터를 나누면 같은 트랙의 관측이 여러 분할에 들어갈 수 있다. 주행 시퀀스를 통째로 한 분할에 배정하면 주행 내 트랙이 분할 경계를 넘는 일을 막을 수 있다.

Table VI에서 `Car` 상자 인스턴스 281,941개 중 193,246개가 `Parked`다. 자전거는 탑승자가 있는 인스턴스가 모두 `Moving`, 탑승자가 없는 인스턴스가 모두 `Parked`로 기록됐다. 이 표본에서 탑승 여부별 결과를 비교하면 이동 상태의 차이도 함께 반영된다. Table III에서 `Pedestrian`과 `Pedestrian_With_Object`에 공통으로 적용되는 `age`의 값은 `Adult`와 `Child`다. Table VII의 `Pedestrian` 인스턴스 62,851개 중 `Child`는 1,187개다. 클래스 단위 평가 결과를 해석할 때는 이런 상태와 하위 속성의 표본 분포도 함께 봐야 한다. 저자들은 `Car`가 승용차, SUV, 밴처럼 차체 크기가 다른 차량을 한 클래스로 묶는 점을 라벨 설계의 한계로 들었다.

## 눈 반사점 수를 바탕으로 정한 주행별 강설 등급

저자들은 라이다 좌표계에서 $x$와 $y$가 각각 $-4$부터 $4$까지, $z$가 $-3$부터 $10$까지인 영역을 잘라낸 뒤 동적 반경 이상점 제거(Dynamic Radius Outlier Removal, DROR)를 적용했다. 제거된 점의 개수는 해당 스캔에 들어온 눈 반사점 수의 근사치다. 논문은 이 제거 점 개수를 기준으로 네 구간을 정의하고, 주행 시퀀스마다 강설 등급을 하나씩 부여했다.

| 강설 등급 | 제거된 점 개수 구간 |
|---|---:|
| Light | 25–249 |
| Medium | 250–499 |
| Heavy | 500–749 |
| Extreme | 750–1,500 |

노면 적설 여부는 별도 항목으로 제공한다. 노면이 드러난 시퀀스는 18개, 눈이 노면을 덮은 시퀀스는 57개다. 조건별 성능을 비교할 때는 라이다 제거 점 개수를 바탕으로 한 강설 등급과 노면 피복 상태를 각각 기준으로 삼을 수 있다.

![네 강설 등급에서 관측한 라이다 점군과 전방 카메라 영상](/assets/img/posts/canadian-adverse-driving-conditions-dataset/fig15.jpg){: w="800" }
_그림 15. 위쪽 왼쪽부터 Light와 Medium, 아래쪽 왼쪽부터 Heavy와 Extreme의 라이다 평면도와 전방 영상 쌍._

저자들은 동기화·보정된 센서 기록을 활용해 겨울철 객체 검출과 위치추정·지도 작성 기법을 시험할 수 있다고 설명한다. 조건별 결과를 해석할 때는 워털루 지역에서 3일간 수집한 주행 조건과 Autonomoose의 센서 구성을 고려해야 한다. 논문은 잘림(truncation)과 가림(occlusion)을 포함하는 영상별 2D 주석과 3D 객체 검출 벤치마크를 후속 과제로 제시했다. [CADC 데이터셋](https://cadcd.uwaterloo.ca)
