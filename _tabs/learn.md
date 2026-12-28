---
layout: page
title: 학습 로드맵
description: "논문 리뷰, CS 기초, SKALA 실습, 개발 기록을 주제별로 읽고 진행률을 확인하는 학습 로드맵."
icon: fas fa-route
order: 3
permalink: /learn/
---

<link rel="stylesheet" href="{{ '/assets/css/learn.css' | relative_url }}">

<div id="learn-roadmap" data-post-path="{{ '/posts/' | relative_url }}" markdown="1">

<div id="learn-progress"></div>

관심 있는 트랙을 골라 순서대로 읽고, 읽은 글에 체크해 진행률을 기록할 수 있습니다.



<section class="learn-track" data-group="paper" data-short="비전 표현학습" markdown="1">

## 생성형 AI·딥러닝 기초와 비전 표현학습
{: #learn-vision}

### CNN에서 Vision Transformer까지

- [딥러닝 모델·기법 로드맵: 정규화, CNN, ViT, Swin Transformer, MAE]({{ '/posts/dl-foundational-roadmap/' | relative_url }})
- [AlexNet: ImageNet 분류와 심층 CNN]({{ '/posts/alexnet/' | relative_url }})
- [ResNet: 잔차 학습으로 깊은 CNN 훈련하기]({{ '/posts/deep-residual-learning/' | relative_url }})
- [DINO: 자기지도학습에서 나타나는 ViT의 특성]({{ '/posts/Emerging%20Properties%20in%20Self-Supervised%20Vision%20Transformers/' | relative_url }})

### 잠재 표현과 재구성

- [Autoencoders: 입력을 잠재 표현으로 압축하고 복원하기]({{ '/posts/autoencoders/' | relative_url }})
- [Auto-Encoding Variational Bayes (VAE)]({{ '/posts/auto-encoding-variational-bayes/' | relative_url }})

</section>

<section class="learn-track" data-group="paper" data-short="Transformer와 SSM" markdown="1">

## Transformer·Linear Attention·SSM
{: #learn-sequence}

### 언어 모델 표현학습과 사전학습

- [NLP 표현학습: Word2Vec에서 Attention까지]({{ '/posts/paper-review-nlp-foundations/' | relative_url }})
- [Transformer와 사전학습: Attention에서 GPT-3까지]({{ '/posts/paper-review-transformer/' | relative_url }})
- [Transformer 아키텍처 변형 9편]({{ '/posts/paper-review-transformer-variants/' | relative_url }})
- [정렬과 스케일링: RLHF, DPO, Scaling Law]({{ '/posts/paper-review-alignment-scaling/' | relative_url }})
- [모델 효율화와 평가: Distillation, MoE, 벤치마크]({{ '/posts/paper-review-efficiency-eval/' | relative_url }})

### 선형 시퀀스 모델링

- [Linear Transformer와 Fast Weight Programmer]({{ '/posts/fast-weight-programmers/' | relative_url }})
- [DeltaNet: Delta Rule을 시퀀스 길이 방향으로 병렬화]({{ '/posts/deltanet/' | relative_url }})
- [Kimi Linear: 효율적인 Attention 아키텍처]({{ '/posts/kimi-linear/' | relative_url }})
- [Mamba: Selective State Space로 시퀀스 모델링]({{ '/posts/mamba/' | relative_url }})
- [DiM: Mamba를 적용한 고해상도 이미지 생성]({{ '/posts/dim-mamba/' | relative_url }})

### 추론 메모리와 KV Cache

- [RDKV: KV Cache 제거와 양자화의 공동 비트 할당]({{ '/posts/rdkv/' | relative_url }})
- [Photonic-CXL: LLM 추론용 KV Cache 메모리 장치]({{ '/posts/photonic-cxl-memory-appliance/' | relative_url }})

</section>

<section class="learn-track" data-group="paper" data-short="생성 모델" markdown="1">

## Diffusion·Flow Matching과 생성 모델 효율화
{: #learn-generation}

### Diffusion 학습과 샘플링

- [DDPM: 잡음 제거를 학습하는 확률 모델]({{ '/posts/ddpm/' | relative_url }})
- [Improved DDPM: 역과정 분산 학습과 샘플링]({{ '/posts/improved-ddpm/' | relative_url }})
- [DDIM: 결정론적 샘플링 경로]({{ '/posts/ddim/' | relative_url }})
- [Diffusion Models Beat GANs: Classifier Guidance와 이미지 생성]({{ '/posts/diffusion-models-beat-gans/' | relative_url }})
- [Classifier-Free Guidance: 분류기 없이 조건 강도 조절]({{ '/posts/cfg/' | relative_url }})
- [Diffusion의 노이즈 스케줄과 샘플 스텝]({{ '/posts/common-diffusion-noise-schedules/' | relative_url }})
- [DPM-Solver: ODE 기반 소수 스텝 샘플링]({{ '/posts/dpm-solver/' | relative_url }})
- [DeepCache: 특징 재사용으로 샘플링 가속]({{ '/posts/deepcache/' | relative_url }})

### Score Matching과 연속 시간 모델

- [Sliced Score Matching: 방향 투영으로 점수 함수 추정]({{ '/posts/sliced-score-matching/' | relative_url }})
- [NCSN: 데이터 분포의 Score 추정]({{ '/posts/ncsn/' | relative_url }})
- [NCSNv2: 고해상도 생성을 위한 Score 모델 학습]({{ '/posts/ncsnv2/' | relative_url }})
- [Score-SDE: 확률미분방정식으로 Score 기반 생성 모델 읽기]({{ '/posts/score-sde/' | relative_url }})
- [Variational Diffusion Models: 연속 시간 손실과 학습 가능한 스케줄]({{ '/posts/variational-diffusion-models/' | relative_url }})
- [EDM: Diffusion 모델의 설계 선택 분해]({{ '/posts/edm/' | relative_url }})

### Neural ODE에서 Flow Matching까지

- [Neural Ordinary Differential Equations]({{ '/posts/neural-ordinary-differential-equations/' | relative_url }})
- [Flow Matching: 확률 경로의 벡터장 학습]({{ '/posts/flow-matching/' | relative_url }})
- [Rectified Flow: 데이터 사이의 수송 경로 펴기]({{ '/posts/rectified-flow/' | relative_url }})
- [Self-Flow: 멀티모달 생성용 자기지도 Flow Matching]({{ '/posts/Self-Flow/' | relative_url }})

### 고해상도 이미지와 표현 정렬

- [LDM: 잠재 공간의 고해상도 이미지 생성]({{ '/posts/ldm/' | relative_url }})
- [DiT: Diffusion 모델의 Transformer 백본]({{ '/posts/dit/' | relative_url }})
- [U-ViT: 이미지·시간·조건 입력의 토큰화]({{ '/posts/u-vit/' | relative_url }})
- [PixArt-α: 텍스트-이미지 Diffusion Transformer 학습]({{ '/posts/pixart-alpha/' | relative_url }})
- [Stable Diffusion 3: Rectified Flow와 멀티모달 Transformer]({{ '/posts/sd3/' | relative_url }})
- [PixelDiT: 픽셀 공간의 Diffusion Transformer]({{ '/posts/PixelDiT/' | relative_url }})
- [REPA: 표현 정렬로 Diffusion Transformer 학습 보조]({{ '/posts/repa/' | relative_url }})
- [Simple Diffusion: 고해상도 종단 간 Diffusion]({{ '/posts/simple-diffusion/' | relative_url }})
- [Diffusion 모델에서 텍스트와 이미지의 표현 정렬]({{ '/posts/aligning-text-to-image-in-diffusion-models-is/' | relative_url }})

### 토큰화·양자화와 자기회귀 생성

- [Variational Lossy Autoencoder]({{ '/posts/variational-lossy-autoencoder/' | relative_url }})
- [SurVAE Flows: Surjection으로 VAE와 Flow 연결]({{ '/posts/survae-flows/' | relative_url }})
- [VQGAN: 양자화 잠재 표현과 Transformer]({{ '/posts/vqgan/' | relative_url }})
- [RQ-VAE: Residual Quantization을 활용한 자기회귀 이미지 생성]({{ '/posts/rq-vae/' | relative_url }})
- [BSQ: 이미지·비디오의 Binary Spherical Quantization]({{ '/posts/binary-spherical-quantization/' | relative_url }})
- [VAR: 다음 해상도를 예측하는 자기회귀 이미지 생성]({{ '/posts/visual-autoregressive-modeling/' | relative_url }})
- [HMAR: 계층적 마스크 자기회귀 이미지 생성]({{ '/posts/hmar/' | relative_url }})

### 비디오 압축과 움직임

- [Improved Video VAE for Latent Video Diffusion Model]({{ '/posts/improved-video-vae-for-latent-video-diffusion/' | relative_url }})
- [VideoVAE+: 큰 움직임을 다루는 Cross-modal Video VAE]({{ '/posts/videovae-plus/' | relative_url }})
- [Generative Image Dynamics: 정지 이미지에서 움직임 모델링]({{ '/posts/generative-image-dynamics/' | relative_url }})

### Diffusion 언어 모델

- [LLaDA: 마스크 복원으로 학습하는 언어 모델]({{ '/posts/llada/' | relative_url }})
- [The Flexibility Trap: 임의 순서 생성과 JustGRPO]({{ '/posts/flexibility-trap/' | relative_url }})

</section>

<section class="learn-track" data-group="paper" data-short="이미지 편집과 3D" markdown="1">

## Image Editing·3D Generation
{: #learn-editing}

### 이미지 역산과 복원

- [DiffusionCLIP: Text-Guided Diffusion Models for Robust Image Manipulation]({{ '/posts/diffusionclip/' | relative_url }})
- [Null-text Inversion for Editing Real Images using Guided Diffusion Models]({{ '/posts/null-text-inversion/' | relative_url }})
- [EDICT: Exact Diffusion Inversion via Coupled Transformations]({{ '/posts/edict/' | relative_url }})
- [DiffEdit: Diffusion-based Semantic Image Editing with Mask Guidance]({{ '/posts/diffedit/' | relative_url }})
- [Diffusion Posterior Sampling: 잡음이 있는 역문제]({{ '/posts/diffusion-posterior-sampling/' | relative_url }})

### 프롬프트·영역·위치로 이미지 제어

- [InstructPix2Pix: Learning to Follow Image Editing Instructions]({{ '/posts/instructpix2pix/' | relative_url }})
- [Plug-and-Play Diffusion Features for Text-Driven Image-to-Image Translation]({{ '/posts/plug-and-play-diffusion-features/' | relative_url }})
- [MasaCtrl: Tuning-Free Mutual Self-Attention Control for Consistent Image Synthesis and Editing]({{ '/posts/masactrl/' | relative_url }})
- [LEDITS++: Limitless Image Editing using Text-to-Image Models]({{ '/posts/ledits-plus-plus/' | relative_url }})
- [Inversion-Free Image Editing with Language-Guided Diffusion Models]({{ '/posts/inversion-free-image-editing/' | relative_url }})
- [Drag Your Noise: Interactive Point-based Editing via Diffusion Semantic Propagation]({{ '/posts/drag-your-noise/' | relative_url }})
- [DreamBooth: 특정 피사체를 학습해 이미지 생성]({{ '/posts/dreambooth/' | relative_url }})
- [MultiDiffusion: 영역별 Diffusion 경로 결합]({{ '/posts/multidiffusion/' | relative_url }})

### 3D 점군의 표현과 생성

- [SetVAE: 집합 구조 데이터의 계층적 생성]({{ '/posts/setvae/' | relative_url }})
- [DiT-3D: Diffusion Transformer로 3D 형상 생성]({{ '/posts/DiT-3D/' | relative_url }})
- [FoldDiff: PointNet++로 특징을 추출해 점군 구조화]({{ '/posts/folddiff/' | relative_url }})

</section>

<section class="learn-track" data-group="paper" data-short="RAG와 벡터 DB" markdown="1">

## RAG·Prompting·Vector Database
{: #learn-retrieval}

### 검색과 생성의 결합

- [RAG Survey: 검색 증강 생성의 구성과 평가]({{ '/posts/rag-survey/' | relative_url }})
- [Modular RAG: 조립 가능한 검색 증강 파이프라인]({{ '/posts/modular-rag/' | relative_url }})
- [Self-RAG: 검색 여부와 응답 품질을 모델이 판단]({{ '/posts/self-rag/' | relative_url }})
- [Agentic RAG Survey: 에이전트가 검색과 생성을 조율하는 구조]({{ '/posts/agentic-rag-survey/' | relative_url }})

### 프롬프트·긴 문맥·응답 평가

- [Lost in the Middle: 긴 입력에서 근거가 놓인 위치의 영향]({{ '/posts/lost-in-the-middle/' | relative_url }})
- [Larger Language Models Do In-Context Learning Differently]({{ '/posts/larger-language-models-icl/' | relative_url }})
- [Chain of Density: 개체를 추가해 요약의 밀도 높이기]({{ '/posts/chain-of-density/' | relative_url }})
- [Self-Consistency: 여러 추론 경로에서 답 선택하기]({{ '/posts/self-consistency/' | relative_url }})
- [Step-Back Prompting: 추상화로 추론에 필요한 원리 찾기]({{ '/posts/step-back-prompting/' | relative_url }})
- [SemScore: 의미 유사도로 지시 수행 응답 평가]({{ '/posts/semscore/' | relative_url }})

### 벡터 저장·검색·운영

- [Vector Database Survey: 저장·검색 기법과 과제]({{ '/posts/comprehensive-survey-vector-database/' | relative_url }})
- [LLMs Meet Vector Databases: LLM과 벡터 DB의 결합]({{ '/posts/llms-meet-vector-databases/' | relative_url }})
- [TigerVector: 그래프 데이터베이스에서 벡터 검색]({{ '/posts/tigervector/' | relative_url }})
- [Vector Database Scaling Paradox: 멀티코어 확장의 병목]({{ '/posts/vector-database-scaling-paradox/' | relative_url }})

</section>

<section class="learn-track" data-group="paper" data-short="3D 생성·Gaussian Splatting" markdown="1">

## 3D 생성·Gaussian Splatting
{: #learn-3d}

### 장면 표현과 렌더링

- [NeRF: 신경망으로 장면을 표현하고 새 시점 합성하기]({{ '/posts/nerf-representing-scenes-as-neural-radiance-fiel/' | relative_url }})
- [3D Gaussian Splatting: 실시간 장면 렌더링의 원리]({{ '/posts/3d-gaussian-splatting-for-real-time-radiance-fie/' | relative_url }})
- [2D Gaussian Splatting: 평면 가우시안으로 표면 복원하기]({{ '/posts/2d-gaussian-splatting-for-geometrically-accurate/' | relative_url }})

### 확산 모델로 만드는 3D 장면과 새 시점

- [DreamFusion: 2D 확산 모델로 텍스트에서 3D 만들기]({{ '/posts/dreamfusion-text-to-3d-using-2d-diffusion/' | relative_url }})
- [Text2NeRF: 텍스트로 NeRF 3D 장면 만들기]({{ '/posts/text2nerf-text-driven-3d-scene-generation-with-n/' | relative_url }})
- [RealmDreamer: 텍스트로 3D 가우시안 장면 만들기]({{ '/posts/realmdreamer-text-driven-3d-scene-generation-wit/' | relative_url }})
- [DreamScene360: 텍스트로 360° 3D 장면 만들기]({{ '/posts/dreamscene360-unconstrained-text-to-3d-scene-gen/' | relative_url }})
- [WonderJourney: 카메라를 따라 이어지는 3D 장면 생성]({{ '/posts/wonderjourney-going-from-anywhere-to-everywhere/' | relative_url }})
- [WonderWorld: 사진 한 장에서 시작하는 대화형 3D 장면]({{ '/posts/wonderworld-interactive-3d-scene-generation-from/' | relative_url }})
- [3D 인식 확산 모델: 일관된 새 시점 이미지 합성]({{ '/posts/generative-novel-view-synthesis-with-3d-aware-di/' | relative_url }})
- [DIFIX3D+: 단일 스텝 확산으로 3D 복원 보정하기]({{ '/posts/difix3d-improving-3d-reconstructions-with-single/' | relative_url }})
- [Bolt3D: 몇 초 만에 3D 가우시안 장면 만들기]({{ '/posts/bolt3d-generating-3d-scenes-in-seconds/' | relative_url }})

### 점군 분석의 기본 구조

- [PointNet: 점군을 직접 처리하는 3D 분류와 분할]({{ '/posts/pointnet-deep-learning-on-point-sets-for-3d-clas/' | relative_url }})
- [PointNet++: 지역 구조를 배우는 계층적 점군 학습]({{ '/posts/pointnet-deep-hierarchical-feature-learning-on-p/' | relative_url }})
- [DGCNN: EdgeConv로 점군의 그래프를 매층 다시 그리기]({{ '/posts/dynamic-graph-cnn-for-learning-on-point-clouds/' | relative_url }})
- [Point Transformer: 벡터 어텐션으로 3D 점군 처리]({{ '/posts/point-transformer/' | relative_url }})
- [Point Transformer V3: 점군 직렬화로 단순하고 빠르게]({{ '/posts/point-transformer-v3-simpler-faster-stronger/' | relative_url }})

### 3D 형상과 점군 생성

- [PointFlow: 연속 정규화 흐름으로 3D 점군 생성하기]({{ '/posts/pointflow-3d-point-cloud-generation-with-continu/' | relative_url }})
- [Point-Voxel Diffusion: 3D 형상 생성과 완성]({{ '/posts/3d-shape-generation-and-completion-through-point/' | relative_url }})
- [LION: 잠재 점 확산으로 3D 형상 생성하기]({{ '/posts/lion-latent-point-diffusion-models-for-3d-shape/' | relative_url }})
- [Point·E: 텍스트에서 3D 점군 빠르게 만들기]({{ '/posts/point-e-a-system-for-generating-3d-point-clouds/' | relative_url }})
- [XCube: 희소 복셀 계층으로 큰 3D 장면 생성하기]({{ '/posts/xcube-large-scale-3d-generative-modeling-using-s/' | relative_url }})
- [TopoDiT-3D: 위상 정보를 넣은 3D 점군 생성]({{ '/posts/topodit-3d-topology-aware-diffusion-transformer/' | relative_url }})

### 점군 완성

- [3D 점군 완성 서베이: 딥러닝 방법과 평가 지표 비교]({{ '/posts/comprehensive-review-of-deep-learning-based-3d-p/' | relative_url }})
- [PCDreamer: 다중 시점 확산으로 점군 완성하기]({{ '/posts/pcdreamer-point-cloud-completion-through-multi-v/' | relative_url }})
- [ComPC: 2D 확산 모델로 3D 점군 완성하기]({{ '/posts/compc-completing-a-3d-point-cloud-with-2d-diffus/' | relative_url }})
- [SuperPC: 점군 완성·업샘플링·노이즈 제거를 한 모델로]({{ '/posts/superpc-a-single-diffusion-model-for-point-cloud/' | relative_url }})

</section>

<section class="learn-track" data-group="paper" data-short="이미지 편집·Inversion" markdown="1">

## 이미지 편집·Inversion 심화
{: #learn-inversion}

### 전체 지형 잡기

- [확산 모델 이미지 편집 서베이: 방법 분류와 EditEval]({{ '/posts/diffusion-model-based-image-editing-a-survey/' | relative_url }})
- [이미지 역변환 서베이: GAN부터 확산 모델까지]({{ '/posts/image-inversion-a-survey-from-gans-to-diffusion/' | relative_url }})
- [GAN 역변환 서베이: 실제 이미지를 잠재 코드로 옮기기]({{ '/posts/gan-inversion-a-survey/' | relative_url }})

### 실제 이미지를 잠재 공간으로 되돌리기

- [Edit Friendly DDPM: 편집하기 좋은 노이즈 공간 역변환]({{ '/posts/edit-friendly-ddpm-noise-space-inversion-and-man/' | relative_url }})
- [PnP Inversion: 코드 세 줄로 개선하는 확산 편집]({{ '/posts/pnp-inversion-boosting-diffusion-based-editing-w/' | relative_url }})
- [GNRI: 고정점 잔차로 푸는 텍스트-이미지 확산 역변환]({{ '/posts/fixed-point-inversion-for-text-to-image-diffusio/' | relative_url }})
- [Noise Map Guidance: 공간 문맥을 살린 이미지 역변환]({{ '/posts/noise-map-guidance-inversion-with-spatial-contex/' | relative_url }})
- [ProxNPI·ProxMasaCtrl: 튜닝 없는 실제 이미지 편집]({{ '/posts/improving-tuning-free-real-image-editing-with-pr/' | relative_url }})
- [RF-Inversion: Flux로 이미지 역변환과 편집하기]({{ '/posts/semantic-image-inversion-and-editing-using-recti/' | relative_url }})

### 어텐션과 점수 증류로 편집하기

- [Prompt-to-Prompt: 교차 어텐션 제어로 이미지 편집]({{ '/posts/prompt-to-prompt-image-editing-with-cross-attent/' | relative_url }})
- [pix2pix-zero: 학습 없이 하는 이미지 변환]({{ '/posts/zero-shot-image-to-image-translation/' | relative_url }})
- [Delta Denoising Score: 원본을 지키는 텍스트 이미지 편집]({{ '/posts/delta-denoising-score/' | relative_url }})
- [Contrastive Denoising Score: 구조를 지키는 텍스트 편집]({{ '/posts/contrastive-denoising-score-for-text-guided-late/' | relative_url }})

### 드래그와 영역 단위 편집

- [DragGAN: 점을 끌어서 이미지 편집하기]({{ '/posts/drag-your-gan-interactive-point-based-manipulati/' | relative_url }})
- [DragonDiffusion: 확산 모델에서 드래그로 이미지 편집]({{ '/posts/dragondiffusion-enabling-drag-style-manipulation/' | relative_url }})
- [Click2Mask: 클릭 한 번으로 하는 국소 이미지 편집]({{ '/posts/click2mask-local-editing-with-dynamic-mask-gener/' | relative_url }})
- [LoMOE: 여러 객체를 한 번에 바꾸는 확산 편집]({{ '/posts/lomoe-localized-multi-object-editing-via-multi-d/' | relative_url }})

### 개인화

- [Textual Inversion: 사진 몇 장을 단어 하나로 학습하기]({{ '/posts/image-is-worth-one-word-personalizing-text-to-im/' | relative_url }})
- [Custom Diffusion: 여러 개념을 함께 개인화하기]({{ '/posts/multi-concept-customization-of-text-to-image-dif/' | relative_url }})
- [Break-A-Scene: 사진 한 장에서 여러 개념 학습하기]({{ '/posts/break-a-scene-extracting-multiple-concepts-from/' | relative_url }})
- [MS-Diffusion: 여러 피사체를 배치하는 제로샷 개인화]({{ '/posts/ms-diffusion-multi-subject-zero-shot-image-perso/' | relative_url }})

### DiT와 자기회귀 모델에서의 편집

- [DiT4Edit: 확산 트랜스포머로 이미지 편집하기]({{ '/posts/dit4edit-diffusion-transformer-for-image-editing/' | relative_url }})
- [MM-DiT 이미지 편집: 어텐션 네 블록의 역할 분석]({{ '/posts/exploring-multimodal-diffusion-transformers-for/' | relative_url }})
- [VAREdit: 시각 자기회귀 모델로 지시문 기반 이미지 편집]({{ '/posts/visual-autoregressive-modeling-for-instruction-g/' | relative_url }})
- [AREdit: 시각 자기회귀 모델로 학습 없이 이미지 편집]({{ '/posts/training-free-text-guided-image-editing-with-vis/' | relative_url }})

</section>

<section class="learn-track" data-group="paper" data-short="자율주행·악천후 LiDAR" markdown="1">

## 자율주행·악천후·LiDAR
{: #learn-driving}

### 악천후가 LiDAR에 주는 영향

- [LiDAR 악천후 인지 서베이: 비·안개·눈 대응 연구]({{ '/posts/survey-on-lidar-perception-in-adverse-weather-co/' | relative_url }})
- [안개 속 LiDAR 벤치마크: 센서 인식 거리는 얼마나 줄까]({{ '/posts/benchmark-for-lidar-sensors-in-fog-is-detection/' | relative_url }})
- [LiDAR 날씨 분류: 안개와 비가 점군에 주는 영향]({{ '/posts/weather-influence-and-classification-with-automo/' | relative_url }})
- [Seeing Through Fog: 악천후를 위한 다중 센서 융합 검출]({{ '/posts/seeing-through-fog-without-seeing-fog-deep-multi/' | relative_url }})

### 안개·눈·비 시뮬레이션

- [LiDAR 안개 시뮬레이션: 악천후 3D 객체 검출 개선]({{ '/posts/fog-simulation-ona-real-lidar-point-clouds-for-3/' | relative_url }})
- [LiDAR 강설 시뮬레이션: 눈 오는 날 3D 객체 검출 개선]({{ '/posts/lidar-snowfall-simulation-for-robust-3d-object-d/' | relative_url }})
- [LISA: 물리 기반 LiDAR 비·눈·안개 증강]({{ '/posts/lidar-light-scattering-augmentation-lisa-physics/' | relative_url }})
- [안개 입자 분포: 악천후 LiDAR 3D 객체 검출 영향]({{ '/posts/effect-of-fog-particle-size-distribution-on-3d-o/' | relative_url }})
- [LiDAR 도로 비산수: 젖은 도로 물보라 시뮬레이션]({{ '/posts/simulating-road-spray-effects-in-automotive-lida/' | relative_url }})
- [CARLA LiDAR 강우 시뮬레이션: 물보라와 반사 강도 재현]({{ '/posts/realistic-rainy-weather-simulation-for-lidars-in/' | relative_url }})

### 강건한 3D 객체 검출과 점군 복원

- [CenterPoint: 중심점으로 하는 3D 객체 검출과 추적]({{ '/posts/center-based-3d-object-detection-and-tracking/' | relative_url }})
- [PV-RCNN++: 점과 복셀을 결합한 3D 객체 검출]({{ '/posts/pv-rcnn-point-voxel-feature-set-abstraction-with/' | relative_url }})
- [강우 3D 객체 검출: LiDAR 물보라 잡음 걸러내기]({{ '/posts/robust-3d-object-detection-in-rainy-conditions/' | relative_url }})
- [DRET·SRKD: 비 오는 날에도 강한 LiDAR 3D 검출]({{ '/posts/sunshine-to-rainstorm-cross-weather-knowledge-di/' | relative_url }})
- [TripleMixer: 악천후 LiDAR 점군의 날씨 잡음 제거]({{ '/posts/triplemixer-a-3d-point-cloud-denoising-model-for/' | relative_url }})

### 데이터셋

- [LIBRE: 3D LiDAR 10종 비교 데이터셋]({{ '/posts/libre-the-multiple-3d-lidar-dataset/' | relative_url }})
- [CADC: 캐나다 겨울 자율주행 데이터셋]({{ '/posts/canadian-adverse-driving-conditions-dataset/' | relative_url }})
- [SMART-Degradation: 비 오는 날 LiDAR 성능 저하 데이터셋]({{ '/posts/smart-degradation-a-dataset-for-lidar-degradatio/' | relative_url }})

### 3D 의미 장면 완성

- [SCPNet: LiDAR 한 프레임으로 의미 장면 완성]({{ '/posts/scpnet-semantic-scene-completion-on-point-cloud/' | relative_url }})
- [DiffSSC: 확산 모델로 LiDAR 의미 장면 완성하기]({{ '/posts/diffssc-semantic-lidar-scan-completion-using-den/' | relative_url }})
- [DISC: 개체와 장면을 나눈 3D 의미 장면 완성]({{ '/posts/disentangling-instance-and-scene-contexts-for-3d/' | relative_url }})
- [SOAP: 가려진 영역을 보정하는 3D 의미 장면 완성]({{ '/posts/soap-vision-centric-3d-semantic-scene-completion/' | relative_url }})
- [VLScene: 시각언어 지식 증류로 3D 의미 장면 완성]({{ '/posts/vlscene-vision-language-guidance-distillation-fo/' | relative_url }})

</section>

<section class="learn-track" data-group="paper" data-short="멀티모달·VLM" markdown="1">

## 멀티모달·VLM
{: #learn-multimodal}

### 이미지와 텍스트를 잇는 표현

- [CLIP: 제로샷 분류와 프롬프트 앙상블, 강건성 실험]({{ '/posts/transferable-visual-models-from-natural-language/' | relative_url }})
- [ViT: 이미지를 패치로 나눠 Transformer로 분류하기]({{ '/posts/image-is-worth-16x16-words-transformers-for-imag/' | relative_url }})
- [De-Diffusion: 이미지를 텍스트로 압축해 모델 연결하기]({{ '/posts/de-diffusion-makes-text-a-strong-cross-modal-int/' | relative_url }})

### 이미지 토큰으로 생성하는 자기회귀 모델

- [DALL·E: 제로샷 텍스트-이미지 생성의 원리]({{ '/posts/zero-shot-text-to-image-generation/' | relative_url }})
- [Parti: 20B 자기회귀 모델로 텍스트에서 이미지 생성]({{ '/posts/scaling-autoregressive-models-for-content-rich-t/' | relative_url }})
- [LlamaGen: 자기회귀 Llama로 이미지 생성하기]({{ '/posts/autoregressive-model-beats-diffusion-llama-for-s/' | relative_url }})
- [Infinity: 비트 단위 자기회귀로 고해상도 이미지 생성]({{ '/posts/infinity-scaling-bitwise-autoregressive-modeling/' | relative_url }})
- [Fluid: 연속 토큰으로 키우는 자기회귀 이미지 생성]({{ '/posts/fluid-scaling-autoregressive-text-to-image-gener/' | relative_url }})

### 이해와 생성을 함께 다루는 통합 모델

- [Unified-IO: 비전과 언어 과제를 한 모델로 풀기]({{ '/posts/unified-io-a-unified-model-for-vision-language-a/' | relative_url }})
- [Unified-IO 2: 이미지·언어·오디오·행동 통합 모델]({{ '/posts/unified-io-2-scaling-autoregressive-multimodal-m/' | relative_url }})
- [Chameleon: 이미지와 텍스트를 한 토큰 시퀀스로 학습]({{ '/posts/chameleon-mixed-modal-early-fusion-foundation-mo/' | relative_url }})
- [Emu3: 다음 토큰 예측으로 이미지·영상·텍스트 통합]({{ '/posts/emu3-next-token-prediction-is-all-you-need/' | relative_url }})
- [Transfusion: 텍스트 예측과 이미지 확산을 한 모델로]({{ '/posts/transfusion-predict-the-next-token-and-diffuse-i/' | relative_url }})
- [Show-o: 이해와 생성을 하나로 합친 Transformer]({{ '/posts/show-o-one-single-transformer-to-unify-multimoda/' | relative_url }})
- [Janus: 이미지 이해와 생성의 인코딩을 나눈 통합 모델]({{ '/posts/janus-decoupling-visual-encoding-for-unified-mul/' | relative_url }})
- [SEED-X: 여러 해상도로 이해하고 생성하는 멀티모달 모델]({{ '/posts/seed-x-multimodal-models-with-unified-multi-gran/' | relative_url }})

### 멀티모달 LLM으로 이미지 편집하기

- [MGIE: 멀티모달 LLM으로 이미지 편집 지시 구체화하기]({{ '/posts/guiding-instruction-based-image-editing-via-mult/' | relative_url }})
- [SmartEdit: 멀티모달 LLM으로 복잡한 편집 지시 이해하기]({{ '/posts/smartedit-exploring-complex-instruction-based-im/' | relative_url }})

### 로봇과 행동으로의 확장

- [로봇 파운데이션 모델 서베이: 지각·계획·제어의 활용과 과제]({{ '/posts/foundation-models-in-robotics-applications-chall/' | relative_url }})
- [RDT-1B: 양팔 로봇 조작을 위한 확산 기반 모델]({{ '/posts/rdt-1b-a-diffusion-foundation-model-for-bimanual/' | relative_url }})
- [3D Diffuser Actor: 3D 장면으로 로봇 궤적 생성하기]({{ '/posts/3d-diffuser-actor-policy-diffusion-with-3d-scene/' | relative_url }})

</section>

<section class="learn-track" data-group="paper" data-short="LLM 추론·프롬프팅" markdown="1">

## LLM 추론·프롬프팅
{: #learn-reasoning}

### 언어 모델의 확장

- [Attention Is All You Need: Transformer 구조와 수식]({{ '/posts/attention-is-all-you-need/' | relative_url }})
- [BERT: 양방향 Transformer 사전학습과 미세조정]({{ '/posts/bert-pre-training-of-deep-bidirectional-transfor/' | relative_url }})
- [GPT-3: 퓨샷 학습과 모델 크기의 효과]({{ '/posts/language-models-are-few-shot-learners/' | relative_url }})
- [Scaling Law: 언어 모델 크기·데이터·연산량의 법칙]({{ '/posts/scaling-laws-for-neural-language-models/' | relative_url }})
- [PaLM: Pathways로 학습한 540B 언어 모델]({{ '/posts/palm-scaling-language-modeling-with-pathways/' | relative_url }})
- [LLaMA: 추론 효율을 노린 7B~65B 공개 언어 모델]({{ '/posts/llama-open-and-efficient-foundation-language-mod/' | relative_url }})
- [Llama 2: 사전학습부터 Chat 모델의 RLHF까지]({{ '/posts/llama-2-open-foundation-and-fine-tuned-chat-mode/' | relative_url }})

### 문맥 내 학습과 지시 튜닝

- [인컨텍스트 학습: 예시의 정답 레이블은 얼마나 중요한가]({{ '/posts/rethinking-the-role-of-demonstrations/' | relative_url }})
- [Flan: 지시 파인튜닝을 과제·모델·CoT로 확장하기]({{ '/posts/scaling-instruction-finetuned-language-models/' | relative_url }})

### 추론을 끌어내는 프롬프트

- [Chain-of-Thought: 중간 추론 예시로 LLM 추론 끌어내기]({{ '/posts/chain-of-thought/' | relative_url }})
- [프롬프트 엔지니어링 서베이: 기법별 원리와 추론 비용]({{ '/posts/systematic-survey-of-prompt-engineering-in/' | relative_url }})
- [프롬프트 엔지니어링: 기법 15종 비교와 SWOT 분석]({{ '/posts/exploring-prompt-engineering/' | relative_url }})
- [EmotionPrompt: 감정적 문구가 LLM 답변을 바꿀까]({{ '/posts/large-language-models-understand-and-can-be/' | relative_url }})
- [프롬프트 공손도: 영어·중국어·일본어 LLM 성능 비교]({{ '/posts/should-we-respect-llms-a-cross-lingual-study-on/' | relative_url }})

### 샘플링 온도와 출력의 변화

- [LLM 온도: 샘플링 온도가 문제 풀이 정답률에 주는 영향]({{ '/posts/effect-of-sampling-temperature-on-problem/' | relative_url }})
- [LLM 온도와 창의성: 온도를 높이면 더 창의적일까]({{ '/posts/is-temperature-the-creativity-parameter-of/' | relative_url }})

### 어텐션 효율과 사후학습

- [FlashAttention: GPU 메모리 접근을 줄인 빠른 어텐션]({{ '/posts/flashattention-fast-and-memory-efficient-exact-a/' | relative_url }})
- [ALiBi: 짧게 학습하고 길게 쓰는 위치 인코딩]({{ '/posts/train-short-test-long-attention-with-linear-bias/' | relative_url }})
- [MoH: 토큰마다 필요한 어텐션 헤드만 쓰기]({{ '/posts/moh/' | relative_url }})
- [Deletion Tuning: 가중치를 지워서 하는 LLM 사후학습]({{ '/posts/deleting-weights/' | relative_url }})

</section>

<section class="learn-track" data-group="math" data-short="논문을 위한 수학" markdown="1">

## 논문을 읽기 위한 수학
{: #learn-math}

### 읽는 순서

- [논문 리뷰를 읽기 위한 수학 로드맵]({{ '/posts/math-roadmap/' | relative_url }})

### 확률·정보

- [가우시안의 합, 곱, 조건부 분포]({{ '/posts/math-gaussian/' | relative_url }})
- [엔트로피와 KL 발산, 옌센 부등식]({{ '/posts/math-kl-divergence/' | relative_url }})
- [소프트맥스와 온도, 교차 엔트로피의 기울기]({{ '/posts/math-softmax-temperature/' | relative_url }})
- [몬테카를로 추정과 중요도 표집, 재매개변수화 기울기]({{ '/posts/math-monte-carlo-gradient/' | relative_url }})
- [ELBO: 주변우도의 하한과 두 가지 유도]({{ '/posts/math-elbo/' | relative_url }})

### 선형대수

- [특잇값 분해와 저랭크 근사]({{ '/posts/math-svd-low-rank/' | relative_url }})
- [야코비안과 변수변환, Hutchinson 대각합 추정]({{ '/posts/math-change-of-variables/' | relative_url }})
- [립시츠 상수와 스펙트럼 노름]({{ '/posts/math-lipschitz/' | relative_url }})

### 확률과정·생성 모델

- [브라운 운동과 이토 공식]({{ '/posts/math-ito-calculus/' | relative_url }})
- [연속방정식과 Fokker-Planck 방정식]({{ '/posts/math-fokker-planck/' | relative_url }})
- [스코어 함수와 Tweedie 공식, 디노이징 스코어 매칭]({{ '/posts/math-score-matching/' | relative_url }})
- [랑주뱅 동역학과 MCMC]({{ '/posts/math-langevin/' | relative_url }})
- [역시간 SDE와 확률 흐름 ODE]({{ '/posts/math-reverse-sde/' | relative_url }})
- [Euler, Heun, 지수 적분기로 푸는 샘플링 ODE]({{ '/posts/math-ode-solvers/' | relative_url }})
- [플로우 매칭과 조건부 기댓값]({{ '/posts/math-flow-matching/' | relative_url }})
- [이산 확산과 연속시간 마르코프 연쇄]({{ '/posts/math-discrete-diffusion/' | relative_url }})

### 최적수송·최적화

- [Wasserstein 거리와 Sinkhorn 알고리즘]({{ '/posts/math-optimal-transport/' | relative_url }})
- [라그랑주 쌍대와 KKT 조건]({{ '/posts/math-convex-duality/' | relative_url }})
- [SGD와 Adam의 모멘트, 수렴 분석]({{ '/posts/math-adam-convergence/' | relative_url }})
- [헤시안과 자연경사, Muon의 직교화]({{ '/posts/math-second-order/' | relative_url }})

### 기하·3D

- [SO(3)와 SE(3), 쿼터니언]({{ '/posts/math-rotations/' | relative_url }})
- [측지선과 지수사상, 리만 계량]({{ '/posts/math-riemannian/' | relative_url }})
- [등변성과 구면조화]({{ '/posts/math-equivariance/' | relative_url }})
- [핀홀 카메라와 볼륨 렌더링]({{ '/posts/math-volume-rendering/' | relative_url }})

### 강화학습

- [강화학습의 문제 설정: 에이전트와 보상, MDP]({{ '/posts/math-rl-mdp/' | relative_url }})
- [가치함수와 벨만 방정식, 정책 반복과 가치 반복]({{ '/posts/math-rl-dynamic-programming/' | relative_url }})
- [몬테카를로와 TD: 표본으로 가치 추정하기]({{ '/posts/math-rl-monte-carlo-td/' | relative_url }})
- [탐험과 이용, SARSA와 Q-learning]({{ '/posts/math-rl-q-learning/' | relative_url }})
- [함수 근사와 DQN: 부트스트랩이 발산하는 조건]({{ '/posts/math-rl-dqn/' | relative_url }})
- [벨만 방정식에서 정책 경사, PPO, DPO까지]({{ '/posts/math-policy-gradient/' | relative_url }})
- [성능 차이 보조정리에서 TRPO와 PPO까지]({{ '/posts/math-rl-trust-region/' | relative_url }})
- [보상 모델과 RLHF: 선호에서 보상을 배우기]({{ '/posts/math-rl-reward-model/' | relative_url }})
- [추론 모델과 확산 모델의 강화학습: GRPO에서 Flow-GRPO까지]({{ '/posts/math-rl-generative/' | relative_url }})
- [최대 엔트로피 강화학습과 SAC, 결정론적 정책 경사]({{ '/posts/math-rl-max-entropy/' | relative_url }})
- [오프라인 강화학습과 모방학습: 분포 이동]({{ '/posts/math-rl-offline-imitation/' | relative_url }})
- [월드 모델과 상상 속 학습: RSSM과 λ-수익]({{ '/posts/math-rl-world-models/' | relative_url }})
- [밴딧과 UCB, 몬테카를로 트리 탐색]({{ '/posts/math-rl-bandit-mcts/' | relative_url }})

</section>

<section class="learn-track" data-group="cs" data-short="컴퓨터·OS·네트워크" markdown="1">

## 컴퓨터구조·운영체제·네트워크
{: #learn-cs-systems}

### 읽는 순서

- [AI 엔지니어를 위한 CS 로드맵]({{ '/posts/cs-roadmap/' | relative_url }})

### 컴퓨터구조

- [메모리 계층과 지역성]({{ '/posts/cs-memory-hierarchy/' | relative_url }})
- [부동소수점과 양자화]({{ '/posts/cs-floating-point/' | relative_url }})
- [파이프라인과 분기 예측, SIMD]({{ '/posts/cs-pipeline-simd/' | relative_url }})
- [GPU 실행 모델과 메모리 대역폭]({{ '/posts/cs-gpu-execution/' | relative_url }})

### 운영체제

- [프로세스와 스레드, 컨텍스트 스위치]({{ '/posts/cs-process-thread/' | relative_url }})
- [동기화와 교착상태]({{ '/posts/cs-synchronization/' | relative_url }})
- [가상 메모리와 페이징]({{ '/posts/cs-virtual-memory/' | relative_url }})
- [스케줄링과 대기열]({{ '/posts/cs-scheduling/' | relative_url }})
- [페이지 캐시와 비동기 I/O]({{ '/posts/cs-io-async/' | relative_url }})

### 네트워크

- [TCP의 신뢰성과 혼잡 제어]({{ '/posts/cs-tcp/' | relative_url }})
- [HTTP와 TLS의 연결 비용, 토큰 스트리밍]({{ '/posts/cs-http-tls/' | relative_url }})

</section>

<section class="learn-track" data-group="cs" data-short="알고리즘·분산·AI 시스템" markdown="1">

## 알고리즘·데이터베이스·AI 시스템
{: #learn-cs-algorithms}

### 자료구조와 알고리즘

- [복잡도와 분할 상환 분석]({{ '/posts/cs-complexity/' | relative_url }})
- [해시 테이블과 블룸 필터, LSH]({{ '/posts/cs-hash-table/' | relative_url }})
- [균형 트리와 트라이, 래딕스 트리]({{ '/posts/cs-tree-trie/' | relative_url }})
- [힙과 top-k 선택]({{ '/posts/cs-heap-topk/' | relative_url }})
- [그래프 탐색: BFS, 다익스트라, A*, MCTS]({{ '/posts/cs-graph-search/' | relative_url }})
- [동적 계획법과 빔 서치]({{ '/posts/cs-dynamic-programming/' | relative_url }})

### 데이터베이스와 분산시스템

- [B+Tree와 LSM 트리]({{ '/posts/cs-storage-index/' | relative_url }})
- [트랜잭션 격리 수준과 MVCC]({{ '/posts/cs-transaction-mvcc/' | relative_url }})
- [샤딩과 복제, 일관성]({{ '/posts/cs-replication-sharding/' | relative_url }})
- [분산 합의와 Raft]({{ '/posts/cs-consensus-raft/' | relative_url }})

### AI 시스템

- [자동미분과 활성값 체크포인팅]({{ '/posts/cs-autodiff/' | relative_url }})
- [집합통신과 분산학습]({{ '/posts/cs-collective-communication/' | relative_url }})
- [근사 최근접 탐색: HNSW, IVF, PQ]({{ '/posts/cs-ann-search/' | relative_url }})

</section>

<section class="learn-track" data-group="practice" data-short="데이터·머신러닝" markdown="1">

## SKALA 데이터·머신러닝
{: #learn-data}

### 기초통계와 가설검정

- [데이터 분석과 기초통계 2일 로드맵]({{ '/posts/skala-statistics-roadmap/' | relative_url }})
- [기술통계, 추론통계, 가설검정]({{ '/posts/skala-statistics-day1/' | relative_url }})
- [상관분석과 회귀분석]({{ '/posts/skala-statistics-day2/' | relative_url }})

### 데이터 분석 Python

- [데이터 분석 Python 2일 로드맵]({{ '/posts/skala-python-roadmap/' | relative_url }})
- [실행 구조와 비동기 수집 파이프라인]({{ '/posts/skala-python-day1/' | relative_url }})
- [Pandas·Polars·DuckDB 분석 파이프라인]({{ '/posts/skala-python-day2/' | relative_url }})

### 관계형 데이터베이스와 SQL

- [스마트 데이터 이해 및 활용 4일 로드맵]({{ '/posts/skala-smart-data-roadmap/' | relative_url }})
- [관계형 데이터베이스와 모델링]({{ '/posts/skala-smart-data-day1/' | relative_url }})
- [JOIN과 Window Function]({{ '/posts/skala-smart-data-day2/' | relative_url }})
- [인덱스, 실행 계획과 락]({{ '/posts/skala-smart-data-day3/' | relative_url }})
- [Stored Procedure와 Cloud DB 운영]({{ '/posts/skala-smart-data-day4/' | relative_url }})

### 머신러닝과 딥러닝 실험

- [머신러닝·딥러닝 3일 로드맵]({{ '/posts/skala-ml-dl-roadmap/' | relative_url }})
- [문제 정의와 머신러닝 평가]({{ '/posts/skala-ml-dl-day1/' | relative_url }})
- [손실·최적화와 신경망 구조]({{ '/posts/skala-ml-dl-day2/' | relative_url }})
- [Fashion-MNIST CNN 가설 검증]({{ '/posts/skala-ml-dl-day3/' | relative_url }})
- [Ames Housing으로 살펴보는 Feature Engineering]({{ '/posts/skala-feature-engineering/' | relative_url }})

### 모델 최적화와 AIOps

- [모델 개발 및 최적화 2일 로드맵]({{ '/posts/skala-model-optimization-roadmap/' | relative_url }})
- [데이터 분할과 평가 기준]({{ '/posts/skala-model-optimization-day1/' | relative_url }})
- [경량화와 모델 저장]({{ '/posts/skala-model-optimization-day2/' | relative_url }})
- [모델 서빙 및 AIOps 3일 로드맵]({{ '/posts/skala-model-serving-aiops-roadmap/' | relative_url }})
- [FastAPI와 예측 입력의 계약]({{ '/posts/skala-model-serving-aiops-day1/' | relative_url }})
- [MLflow와 배포 단위]({{ '/posts/skala-model-serving-aiops-day2/' | relative_url }})
- [품질 감시와 재학습 판단]({{ '/posts/skala-model-serving-aiops-day3/' | relative_url }})
- [재학습 자동화와 지속 학습의 차이]({{ '/posts/skala-model-serving-aiops-review/' | relative_url }})
- [고객 이탈 예측에서 전력 ESS까지]({{ '/posts/skala-model-optimization-aiops-weekly-practice/' | relative_url }})

</section>

<section class="learn-track" data-group="practice" data-short="프런트엔드·백엔드" markdown="1">

## SKALA 프런트엔드·백엔드 설계
{: #learn-web}

### HTML·CSS·JavaScript

- [HTML·CSS·JavaScript 2일 로드맵]({{ '/posts/skala-frontend-roadmap/' | relative_url }})
- [웹 동작 원리와 HTML]({{ '/posts/skala-frontend-day1/' | relative_url }})
- [CSS 레이아웃과 JavaScript]({{ '/posts/skala-frontend-day2/' | relative_url }})

### Vue.js와 웹 프로젝트

- [Vue.js 4일 로드맵]({{ '/posts/skala-vue-roadmap/' | relative_url }})
- [SPA와 선언적 렌더링]({{ '/posts/skala-vue-day1/' | relative_url }})
- [이벤트, 폼 바인딩과 Composition API]({{ '/posts/skala-vue-day2/' | relative_url }})
- [Component와 Vue Router]({{ '/posts/skala-vue-day3/' | relative_url }})
- [Pinia, Axios와 Element Plus]({{ '/posts/skala-vue-day4/' | relative_url }})
- [Modern JavaScript, ESLint와 Vite로 빌드·배포]({{ '/posts/skala-vue-day5/' | relative_url }})
- [Vue.js 실시간 날씨 대시보드]({{ '/posts/skala-vue-project/' | relative_url }})
- [줄쟁이 톤레시피: 기타 톤 웹 서비스 설계와 데모]({{ '/posts/skala-web-mini-project-day3/' | relative_url }})

### Java·Spring Boot·REST API

- [Java·Spring Boot·REST API 5일 로드맵]({{ '/posts/skala-java-springboot-roadmap/' | relative_url }})
- [JVM에서 객체의 캡슐화까지]({{ '/posts/skala-java-springboot-day1/' | relative_url }})
- [호출부를 지키는 추상화와 데이터 파이프라인]({{ '/posts/skala-java-springboot-day2/' | relative_url }})
- [객체 설계에서 REST API 서버까지]({{ '/posts/skala-java-springboot-day3/' | relative_url }})
- [IoC·AOP·검증·비동기]({{ '/posts/skala-java-springboot-day4/' | relative_url }})
- [데이터 저장과 서비스 운영]({{ '/posts/skala-java-springboot-day5/' | relative_url }})

### 애자일·소프트웨어 공학

- [애자일 방법론과 MSA 개발 2일 로드맵]({{ '/posts/skala-agile-msa-roadmap/' | relative_url }})
- [Scrum과 Sprint Backlog 설계]({{ '/posts/skala-agile-msa-day1/' | relative_url }})
- [서비스 경계와 통합 흐름]({{ '/posts/skala-agile-msa-day2/' | relative_url }})
- [AI 프로젝트 방법론]({{ '/posts/skala-ai-project-methodology/' | relative_url }})

</section>

<section class="learn-track" data-group="practice" data-short="LLM·Spring AI" markdown="1">

## SKALA LLM·Spring AI·RAG 실습
{: #learn-ai-apps}

### 프롬프트·Transformer·Fine-Tuning

- [프롬프트 설계와 Context Engineering]({{ '/posts/skala-prompt-engineering/' | relative_url }})
- [LLM과 Transformer 아키텍처 2일 로드맵]({{ '/posts/skala-transformer-roadmap/' | relative_url }})
- [NLP 표현학습의 계보와 Transformer 정독]({{ '/posts/skala-transformer-day1/' | relative_url }})
- [Modern LLM: RLHF, Scaling Law, Distillation, MoE]({{ '/posts/skala-transformer-day2/' | relative_url }})
- [sLLM 구현과 Fine-Tuning 2일 로드맵]({{ '/posts/skala-sllm-finetuning-roadmap/' | relative_url }})
- [SFT 데이터와 LoRA 학습 구조]({{ '/posts/skala-sllm-finetuning-day1/' | relative_url }})
- [Base·SFT 비교와 실패 사례]({{ '/posts/skala-sllm-finetuning-day2/' | relative_url }})

### Spring AI 애플리케이션

- [Spring AI 3일 로드맵]({{ '/posts/skala-springai-roadmap/' | relative_url }})
- [AI 애플리케이션의 계층]({{ '/posts/skala-springai-day1-layers/' | relative_url }})
- [Spring AI 추상화와 공급자 독립성]({{ '/posts/skala-springai-day1-architecture/' | relative_url }})
- [ChatClient로 모델 호출]({{ '/posts/skala-springai-day1-chatclient/' | relative_url }})
- [모델에 전달할 프롬프트 설계]({{ '/posts/skala-springai-day2-prompt/' | relative_url }})
- [구조화 출력과 응답 검증]({{ '/posts/skala-springai-day2-structured/' | relative_url }})
- [모델 호출을 나누는 워크플로]({{ '/posts/skala-springai-day2-workflow/' | relative_url }})
- [문서를 근거로 답하는 기본 RAG]({{ '/posts/skala-springai-day2-rag/' | relative_url }})
- [질의 확장과 검색 결과 재선별]({{ '/posts/skala-springai-day2-rag-advanced/' | relative_url }})
- [모델의 Tool Calling과 애플리케이션 실행]({{ '/posts/skala-springai-day3-tools/' | relative_url }})
- [되돌릴 수 있는 범위에 따른 도구 권한]({{ '/posts/skala-springai-day3-tool-safety/' | relative_url }})
- [Advisor의 적용 순서]({{ '/posts/skala-springai-day3-advisors/' | relative_url }})
- [HelpDesk AI 실습]({{ '/posts/skala-springai-day3-helpdesk/' | relative_url }})

### 문서 RAG와 에이전트 프로젝트

- [RAG 파이프라인 설계 및 구축 3일 로드맵]({{ '/posts/skala-rag-pipeline-roadmap/' | relative_url }})
- [RAG 구조와 문서 전처리]({{ '/posts/skala-rag-pipeline-day1/' | relative_url }})
- [검색·생성·평가 파이프라인]({{ '/posts/skala-rag-pipeline-day2/' | relative_url }})
- [Agentic RAG 실습: KV Cache 다중 관점 평가 프로젝트]({{ '/posts/skala-rag-pipeline-day3/' | relative_url }})
- [LangChain 3일 로드맵]({{ '/posts/skala-langchain-roadmap/' | relative_url }})
- [체인에서 에이전트로]({{ '/posts/skala-langchain-day1/' | relative_url }})
- [에이전트에 정책과 기억 더하기]({{ '/posts/skala-langchain-day2/' | relative_url }})
- [명탐정 피카츄: LangChain Agent로 만든 텍스트 추리 게임]({{ '/posts/skala-langchain-day3/' | relative_url }})
- [Vector DB의 유사도 검색과 조건 필터링]({{ '/posts/skala-vectordb/' | relative_url }})

### AI Agent 설계와 평가

- [AI Agent 설계 및 구축 2일 로드맵]({{ '/posts/skala-ai-agent-roadmap/' | relative_url }})
- [에이전트·도구·컨텍스트의 실행 구조]({{ '/posts/skala-ai-agent-foundations/' | relative_url }})
- [MCP와 A2A가 연결하는 경계]({{ '/posts/skala-ai-agent-protocols/' | relative_url }})
- [목표·상태·협업·종료 조건]({{ '/posts/skala-ai-agent-workflow/' | relative_url }})
- [미들웨어와 사람의 승인]({{ '/posts/skala-ai-agent-middleware/' | relative_url }})
- [LangGraph 상태와 병렬 실행]({{ '/posts/skala-ai-agent-state-parallel/' | relative_url }})
- [평가 결과를 실행 게이트로 연결하기]({{ '/posts/skala-ai-agent-evaluation-harness/' | relative_url }})
- [MCP 도구를 쓰는 운영 지원 에이전트 Capstone]({{ '/posts/skala-agent-capstone-mcp/' | relative_url }})
- [비용 상한과 평가를 갖춘 보고서 에이전트]({{ '/posts/skala-ai-service-mini-project/' | relative_url }})

</section>

<section class="learn-track" data-group="practice" data-short="컨테이너·Kubernetes" markdown="1">

## SKALA 컨테이너·Kubernetes
{: #learn-infra}

### Docker: 이미지부터 여러 컨테이너 배포까지

- [컨테이너와 애플리케이션 컨테이너화 2일 로드맵]({{ '/posts/skala-container-roadmap/' | relative_url }})
- [가상화와 컨테이너]({{ '/posts/skala-container-day1-virtualization/' | relative_url }})
- [이미지 레이어와 레지스트리]({{ '/posts/skala-container-day1-image-registry/' | relative_url }})
- [Dockerfile의 레이어와 설정]({{ '/posts/skala-container-day1-dockerfile/' | relative_url }})
- [볼륨과 PID 1의 종료 신호]({{ '/posts/skala-container-day1-volume-signal/' | relative_url }})
- [세 컨테이너로 웹 서비스 구성]({{ '/posts/skala-container-day1-webservice/' | relative_url }})
- [tar에서 컨테이너 이미지 내부 읽기]({{ '/posts/skala-container-day2-image-anatomy/' | relative_url }})
- [컨테이너 격리를 만드는 커널 기능]({{ '/posts/skala-container-day2-kernel/' | relative_url }})
- [dockerd에서 runc까지]({{ '/posts/skala-container-day2-runtime-runc/' | relative_url }})
- [Docker 네트워크와 이름 해석]({{ '/posts/skala-container-day2-network/' | relative_url }})
- [Docker Compose의 서비스 의존성과 경계]({{ '/posts/skala-container-day2-compose/' | relative_url }})

### Kubernetes: 선언형 구성과 클러스터 내부

- [Kubernetes 애플리케이션 배포 2일·13장 로드맵]({{ '/posts/skala-kubernetes-roadmap/' | relative_url }})
- [1장 · 선언형 운영과 핵심 리소스]({{ '/posts/skala-kubernetes-ch01-why-kubernetes/' | relative_url }})
- [2장 · 컨테이너 이미지와 재현 가능한 빌드]({{ '/posts/skala-kubernetes-ch02-container-image/' | relative_url }})
- [3장 · 컨트롤 플레인, 워커 노드와 네트워크]({{ '/posts/skala-kubernetes-ch03-architecture/' | relative_url }})
- [4장 · API 요청부터 컨테이너 실행까지]({{ '/posts/skala-kubernetes-ch04-cluster-internals/' | relative_url }})
- [5장 · EKS 접속과 kubectl 기본 진단]({{ '/posts/skala-kubernetes-ch05-environment-kubectl/' | relative_url }})
- [6장 · kubectl 운영·디버깅 도구]({{ '/posts/skala-kubernetes-ch06-kubectl-operations/' | relative_url }})
- [7장 · Pod 생명주기와 프로브]({{ '/posts/skala-kubernetes-ch07-pod/' | relative_url }})

### Kubernetes: 배포·네트워크·스토리지

- [8장 · Deployment와 무중단 롤아웃]({{ '/posts/skala-kubernetes-ch08-deployment-rollout/' | relative_url }})
- [9장 · Service와 클러스터 네트워킹]({{ '/posts/skala-kubernetes-ch09-service-networking/' | relative_url }})
- [10장 · 외부 요청의 호출 흐름]({{ '/posts/skala-kubernetes-ch10-request-flow/' | relative_url }})
- [11장 · Ingress와 외부 노출]({{ '/posts/skala-kubernetes-ch11-ingress/' | relative_url }})
- [12장 · ConfigMap, Secret과 스토리지]({{ '/posts/skala-kubernetes-ch12-config-storage/' | relative_url }})
- [13장 · 리소스 설계와 운영 배포 점검]({{ '/posts/skala-kubernetes-ch13-resource-deployment/' | relative_url }})
- [쿠버네티스 실무 심화 3일 로드맵]({{ '/posts/skala-kubernetes-advanced-roadmap/' | relative_url }})
- [심화 1편 · 권한과 Pod의 내부 구조]({{ '/posts/skala-kubernetes-advanced-part1/' | relative_url }})
- [심화 2편 · 상태를 가진 워크로드와 끝이 있는 작업]({{ '/posts/skala-kubernetes-advanced-part2/' | relative_url }})
- [심화 3편 · 점진 배포, 종료, 격리와 축출]({{ '/posts/skala-kubernetes-advanced-part3/' | relative_url }})

### DevOps: 빌드와 배포 자동화

- [이미지 빌드와 배포 설정 관리]({{ '/posts/skala-devops-day1/' | relative_url }})
- [Jenkins CI와 Argo CD로 연결하는 배포]({{ '/posts/skala-devops-day2/' | relative_url }})

</section>

<section class="learn-track" data-group="practice" data-short="개발·학습 기록" markdown="1">

## 개발 환경·코딩테스트·학습 기록
{: #learn-notes}

### GPU 개발 환경과 실험 재현성

- [NVIDIA GPU 상태 확인과 관리 도구]({{ '/posts/nvidia-graphic-card-useful-tools/' | relative_url }})
- [CUDA Toolkit 여러 버전 설치와 선택]({{ '/posts/cuda-version-%EC%97%AC%EB%9F%AC-%EA%B0%9C-%EC%82%AC%EC%9A%A9%ED%95%98%EA%B8%B0/' | relative_url }})
- [딥러닝 실험의 시드 고정]({{ '/posts/seed-fixing-1/' | relative_url }})
- [PyTorch state_dict 이해하기]({{ '/posts/pytorch-state-dict/' | relative_url }})

### Python과 코딩테스트 연습

- [Python 객체의 가변성과 참조 공유]({{ '/posts/python-mutable-immutable/' | relative_url }})
- [코드트리 갭체크로 코딩테스트 준비 시작하기]({{ '/posts/%EC%BD%94%EB%93%9C%ED%8A%B8%EB%A6%AC-%ED%9B%84%EA%B8%B0-%EC%BD%94%EB%94%A9%ED%85%8C%EC%8A%A4%ED%8A%B8-%EC%A4%80%EB%B9%84-%EA%B0%AD%EC%B2%B4%ED%81%AC%EB%B6%80%ED%84%B0-%EC%8B%9C%EC%9E%91%ED%95%98%EA%B8%B0/' | relative_url }})
- [코드트리 시뮬레이션 유형 공부]({{ '/posts/%EC%BD%94%EB%93%9C%ED%8A%B8%EB%A6%AC-%ED%9B%84%EA%B8%B0-%EC%8B%9C%EB%AE%AC%EB%A0%88%EC%9D%B4%EC%85%98%EC%9C%A0%ED%98%95-%EA%B3%B5%EB%B6%80/' | relative_url }})
- [코드트리와 GitHub 연동]({{ '/posts/%EC%BD%94%EB%93%9C%ED%8A%B8%EB%A6%AC-%EA%B9%83%ED%97%88%EB%B8%8C%EC%97%B0%EB%8F%99/' | relative_url }})
- [코드트리 북카트로 백트래킹 복습하기]({{ '/posts/%EC%BD%94%EB%93%9C%ED%8A%B8%EB%A6%AC-%ED%9B%84%EA%B8%B0-%EB%B6%81%EC%B9%B4%ED%8A%B8%EB%A1%9C-%EB%82%98%EB%A7%8C%EC%9D%98-%EB%B3%B5%EC%8A%B5-%EB%A3%A8%ED%8B%B4-%EB%A7%8C%EB%93%A4/' | relative_url }})
- [코드트리 갭체크 한 달 후기]({{ '/posts/%EC%BD%94%ED%85%8C-%EC%A4%91%EA%B0%84-%EC%A0%90%EA%B2%80-%EC%BD%94%EB%93%9C%ED%8A%B8%EB%A6%AC-%EA%B0%AD%EC%B2%B4%ED%81%AC-%ED%95%9C%EB%8B%AC-%ED%9B%84%EA%B8%B0/' | relative_url }})

### 블로그·취업 준비·부트캠프 회고

- [블로그를 시작하며]({{ '/posts/start/' | relative_url }})
- [대학원 이후 취업 준비와 부트캠프에 이르기까지]({{ '/posts/job-hunt-log-1/' | relative_url }})
- [SKALA 판교캠퍼스 4기 입과 한 달 후기]({{ '/posts/skala-1month-review/' | relative_url }})
- [SKALA 수료 후기: 계획에 없던 다섯 달]({{ '/posts/skala-graduation-review/' | relative_url }})

</section>

</div>

<script src="{{ '/assets/js/learn.js' | relative_url }}" defer></script>
