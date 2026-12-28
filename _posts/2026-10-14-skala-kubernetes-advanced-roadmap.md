---
title: "[SKALA] 쿠버네티스 실무 심화 — 3일 학습 로드맵"
date: 2026-10-14 08:00:00 +0900
permalink: /posts/skala-kubernetes-advanced-roadmap/
categories:
  - SKALA
  - Infra
tags: [skala, kubernetes, rbac, statefulset, canary, security]
description: "기초 과정에서 배포한 애플리케이션에 권한, 상태, 점진 배포, 격리와 우선순위를 더하는 쿠버네티스 심화 과정의 학습 흐름을 정리한다."
related: [skala-kubernetes-roadmap]
---

## 기초 과정 다음에 남는 질문

[쿠버네티스 기초 과정](/posts/skala-kubernetes-roadmap/)에서는 이미지를 Deployment로 실행하고 Service와 Ingress로 노출했다. 요청을 받는 서버 하나를 띄우는 데는 그 정도로 충분하다. 운영을 시작하면 다른 종류의 질문이 나온다.

- 이 Pod는 클러스터 API에 무엇을 요청할 수 있는가?
- 복제본마다 데이터가 다르면 Pod를 어떻게 구별하는가?
- 새 버전을 일부 사용자에게만 먼저 보낼 수 있는가?
- 노드의 메모리가 모자랄 때 누가 먼저 내려가는가?

심화 과정은 이 질문에 답하는 리소스를 다룬다. 새 이름을 외우기보다, 기본 Deployment의 어떤 가정이 깨졌을 때 각 리소스가 필요한지를 기준으로 정리했다.

## 세 편의 흐름

| 글 | 다루는 내용 | 읽고 나서 답할 질문 |
|---|---|---|
| 1편 | admission, ServiceAccount, RBAC, 실행 인자, init container와 sidecar | 누가 무엇을 할 수 있고, Pod 안의 컨테이너는 어떤 순서로 움직이는가 |
| 2편 | 동적 프로비저닝, StatefulSet, headless Service, Job과 CronJob | 교체할 수 없는 Pod와 끝이 있는 작업을 어떻게 선언하는가 |
| 3편 | 인증서, blue-green과 canary, 종료 순서, securityContext, 축출 | 변경과 장애의 영향을 어디까지 제한할 수 있는가 |

```text
요청이 허용되는가      → 인증 · RBAC · admission
어떤 모양으로 실행되는가 → 실행 인자 · init · sidecar
무엇을 기억해야 하는가  → PVC · StatefulSet · Job
어떻게 바꾸는가        → blue-green · canary · 종료 순서
어디까지 막는가        → securityContext · requests · priority
```

세 편은 수업에서 다룬 순서를 그대로 옮긴 것이 아니라 위의 질문에 맞춰 다시 묶은 것이다.

## 기초 과정과 겹치는 내용

Pod, Deployment, Service, ConfigMap, probe의 기본 동작은 다시 설명하지 않는다. 필요한 곳에서 아래 글로 연결한다.

- 롤링 업데이트와 롤백: [8장 — Deployment와 롤아웃](/posts/skala-kubernetes-ch08-deployment-rollout/)
- Service 유형과 DNS: [9장 — Service와 네트워크](/posts/skala-kubernetes-ch09-service-networking/)
- ConfigMap, Secret, PVC의 역할: [12장 — 설정과 스토리지](/posts/skala-kubernetes-ch12-config-storage/)
- requests, limits, probe 설정: [13장 — 리소스와 배포](/posts/skala-kubernetes-ch13-resource-deployment/)

## 실습 환경과 예제

수업 실습은 EKS 클러스터의 반별 namespace에서 진행하는 구성이었다. 글의 매니페스트는 `demo` namespace와 `shop-api`라는 가상의 서비스로 새로 작성했다. 스토리지, Ingress Controller, cert-manager가 필요한 예제는 클러스터 구성에 따라 이름과 지원 범위가 달라진다.

---

다음 글: [1편 — 권한과 Pod의 내부 구조](/posts/skala-kubernetes-advanced-part1/)
