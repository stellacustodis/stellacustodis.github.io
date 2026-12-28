---
title: "[SKALA] 쿠버네티스 실무 심화 3편 — 점진 배포, 종료, 격리와 축출"
date: 2026-10-16 12:00:00 +0900
permalink: /posts/skala-kubernetes-advanced-part3/
categories:
  - SKALA
  - Infra
tags: [skala, kubernetes, blue-green, canary, cert-manager, security-context, eviction]
description: "cert-manager의 인증서 발급, blue-green과 canary의 차이, Pod 종료 순서, securityContext, 노드 자원이 부족할 때의 축출 기준을 정리한다."
related: [skala-kubernetes-advanced-roadmap, skala-kubernetes-ch11-ingress, skala-kubernetes-ch13-resource-deployment]
---

## 변경의 영향을 받는 범위

운영에서 새 버전을 올리는 일, 인증서를 갱신하는 일, 노드가 압박을 받는 일은 서로 다른 사건처럼 보인다. 셋 모두 "이 변화가 누구에게까지 미치는가"를 미리 정해 두어야 한다는 점이 같다. 이 글은 그 범위를 정하는 설정을 모았다.

## 인증서 발급을 리소스로 만들기

HTTPS로 노출하려면 개인 키와, 인증 기관(CA)이 서명한 인증서가 필요하다. TLS 연결 과정 자체는 [HTTP와 TLS](/posts/cs-http-tls/)에서 다뤘다. 쿠버네티스에서는 두 값을 `kubernetes.io/tls` 유형의 Secret에 담고 Ingress가 그 이름을 참조한다.

만료 전에 사람이 갱신하는 방식은 잊기 쉽다. cert-manager는 이 일을 컨트롤러로 바꾼다.

```text
Certificate(도메인, Secret 이름)
   ↓ 개인 키 생성, 서명 요청(CSR)
Issuer / ClusterIssuer(어느 CA에 어떤 방식으로)
   ↓ 도메인 소유 확인
CA가 인증서 발급
   ↓
TLS Secret 저장 → Ingress가 사용 → 만료 전에 반복
```

`Issuer`는 자기 namespace에서만, `ClusterIssuer`는 클러스터 전체에서 쓸 수 있다. 개인 키는 cert-manager가 만들고 CA에는 공개 키와 도메인이 담긴 서명 요청만 보낸다.

CA는 도메인을 실제로 제어하는지 확인한 뒤 발급한다. Let's Encrypt에서 주로 쓰는 두 방식은 필요한 조건이 다르다.

| | HTTP-01 | DNS-01 |
|---|---|---|
| 증명 방법 | 지정된 경로에서 토큰 응답 | `_acme-challenge` TXT 레코드 |
| 필요한 것 | 외부에서 80 포트로 접근 | DNS를 고칠 권한 |
| 와일드카드 | 불가 | 가능 |
| 맞는 환경 | 공개 서비스 하나 | 사설망, 하위 도메인이 많은 환경 |

DNS-01은 편리하지만 DNS 변경 권한을 클러스터에 준다. 전체 영역이 아니라 필요한 영역만 고칠 수 있게 제한한다. 발급 시험은 CA의 staging 서버로 먼저 한다. 운영 서버에는 발급 횟수 제한이 있어서 설정 오류로 반복 요청하면 한동안 인증서를 받지 못한다.

발급이 멈추면 `Certificate → CertificateRequest → Order → Challenge` 순서로 `kubectl describe`를 따라가면 어느 단계에서 기다리는지 나온다.

## blue-green은 한 번에, canary는 조금씩

롤링 업데이트는 서비스를 끊지 않지만, 진행되는 동안 어느 사용자가 새 버전을 받는지는 고르지 못한다. 전환 방식을 직접 정하려면 두 버전을 별도의 Deployment로 띄운다.

| | 롤링 업데이트 | blue-green | canary |
|---|---|---|---|
| 전환 단위 | Pod 하나씩 | 전체 | 비율 또는 조건 |
| 추가 자원 | `maxSurge`만큼 | 거의 두 배 | canary 복제본만큼 |
| 되돌리기 | 이전 버전으로 다시 롤아웃 | selector를 되돌림 | 비율을 0으로 |
| 문제가 생겼을 때의 범위 | 교체된 만큼 | 전환 직후 전체 | 정한 비율 |

### Service selector로 바꾸는 blue-green

두 Deployment에 같은 `app`과 다른 `version` label을 붙이고, Service가 `version`으로 하나를 고르게 한다.

```yaml
apiVersion: v1
kind: Service
metadata:
  name: shop-api
  namespace: demo
spec:
  selector:
    app: shop-api
    version: blue
  ports:
    - name: http
      port: 80
      targetPort: 8080
```

```bash
kubectl -n demo rollout status deployment/shop-api-green
kubectl -n demo patch service shop-api \
  -p '{"spec":{"selector":{"app":"shop-api","version":"green"}}}'
```

green이 모두 Ready인지 확인한 뒤 selector를 바꾼다. 바꾸는 즉시 새 연결은 green으로 가지만, **이미 열려 있는 연결은 blue에 남을 수 있다**. keep-alive나 WebSocket을 쓰는 서비스라면 blue를 바로 지우지 않고 연결이 빠질 시간을 둔다.

selector에서 `version`을 빼면 두 버전이 함께 요청을 받는다. 복제본이 blue 9개, green 1개면 대략 10%가 green으로 간다. 별도 도구가 필요 없는 canary지만 1%를 만들려면 Pod가 100개 있어야 하고, 특정 사용자를 고를 수 없다.

### 요청을 보고 나누는 canary

비율이나 헤더로 나누려면 HTTP를 이해하는 계층이 필요하다. 실습에서는 ingress-nginx의 annotation을 썼다. 같은 host와 path를 가진 두 번째 Ingress에 다음 값을 붙이는 방식이다.

| annotation | 기준 |
|---|---|
| `canary-by-header`, `canary-by-header-value` | 특정 헤더 값 |
| `canary-by-cookie` | cookie 값이 `always`면 새 버전, `never`면 기존 버전 |
| `canary-weight` | 요청 비율 |

셋을 함께 쓰면 헤더, cookie, 비율 순으로 우선한다. 내부 사용자가 헤더로 먼저 확인하고, 그다음 비율을 올리는 순서로 쓸 수 있다. 비율은 요청마다 적용되므로 같은 사용자가 두 버전을 오갈 수 있다. 화면 구성이 바뀌는 배포라면 cookie로 고정하는 편이 낫다.

이 annotation은 표준 Ingress가 아니라 그 컨트롤러의 기능이다. 게다가 ingress-nginx는 2026년 3월에 유지보수가 끝나 이후 보안 수정이 나오지 않는다. 이미 설치된 것은 계속 동작하지만 쿠버네티스 프로젝트는 Gateway API나 다른 컨트롤러로 옮길 것을 권한다. [공식 안내](https://kubernetes.io/blog/2025/11/11/ingress-nginx-retirement/)

Gateway API는 비율 분배를 표준 필드로 갖고 있다.

```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: shop-api
  namespace: demo
spec:
  parentRefs:
    - name: public
  hostnames: ["shop.example.com"]
  rules:
    - matches:
        - headers:
            - name: x-preview
              value: "on"
      backendRefs:
        - name: shop-api-green
          port: 80
    - backendRefs:
        - name: shop-api-blue
          port: 80
          weight: 95
        - name: shop-api-green
          port: 80
          weight: 5
```

### 배포 방식이 해결하지 못하는 것

두 버전이 동시에 떠 있으면 같은 데이터베이스를 함께 쓴다. 새 버전이 컬럼을 지우면 selector를 되돌려도 이전 버전은 동작하지 않는다. 컬럼을 먼저 더하고, 두 버전이 모두 읽을 수 있게 한 다음, 이전 버전이 사라진 뒤에 지우는 순서가 필요하다.

canary는 비교할 지표가 있어야 의미가 있다. 오류율과 지연을 버전별로 나눠 보지 않으면 5%에서 생긴 오류가 전체 평균에 묻힌다. 비율을 올릴 조건과 되돌릴 조건을 배포 전에 숫자로 정한다.

## 종료할 때 두 갈래가 동시에 움직인다

Pod를 지우면 다음 두 일이 **함께** 시작된다.

```text
             ┌─ 요청 경로: EndpointSlice에서 제외 → kube-proxy·로드밸런서 반영
Pod 삭제 요청 ┤
             └─ 프로세스: preStop 실행 → SIGTERM → (유예 시간 초과 시) SIGKILL
```

두 갈래는 서로를 기다리지 않는다. 프로세스가 먼저 끝나면, 아직 목록이 갱신되지 않은 프록시가 사라진 Pod로 요청을 보낸다. 배포할 때마다 짧게 `502`가 생긴다면 이 틈을 의심한다.

preStop에서 몇 초 기다리면 경로가 먼저 정리될 시간을 번다.

```yaml
spec:
  terminationGracePeriodSeconds: 45
  containers:
    - name: app
      image: registry.example.com/shop-api:3.0.0
      lifecycle:
        preStop:
          sleep:
            seconds: 10
```

`sleep` 동작은 비교적 최근 버전에서 지원한다. 쓸 수 없다면 `exec`로 `sleep` 명령을 실행하는데, 이미지에 그 명령이 들어 있어야 한다.

유예 시간은 preStop과 애플리케이션 종료를 **합친** 시간이다. preStop에 10초, 진행 중인 요청을 마치는 데 25초가 필요하면 기본값 30초로는 모자란다. 유예 시간이 끝나면 SIGKILL이 오고, 이 신호는 프로세스가 처리할 수 없다.

postStart는 컨테이너의 본 프로세스와 순서가 보장되지 않는다. 시작 전에 반드시 끝나야 하는 일은 init container에 둔다. probe 세 가지의 구분은 [7장 — Pod](/posts/skala-kubernetes-ch07-pod/)에 정리했다.

## 컨테이너의 권한을 필요한 만큼만

컨테이너는 노드의 커널을 함께 쓴다. securityContext는 그 안의 프로세스가 어떤 사용자와 권한으로 실행될지 정한다.

```yaml
spec:
  securityContext:
    runAsNonRoot: true
    runAsUser: 10001
    runAsGroup: 10001
    fsGroup: 10001
    seccompProfile:
      type: RuntimeDefault
  containers:
    - name: app
      image: registry.example.com/shop-api:3.0.0
      securityContext:
        allowPrivilegeEscalation: false
        readOnlyRootFilesystem: true
        capabilities:
          drop: ["ALL"]
      volumeMounts:
        - name: tmp
          mountPath: /tmp
  volumes:
    - name: tmp
      emptyDir: {}
```

`runAsNonRoot`는 사용자를 바꾸는 설정이 아니라 **root면 시작을 막는** 검사다. 실행할 사용자는 `runAsUser`나 이미지의 `USER`가 정한다. 루트 파일 시스템을 읽기 전용으로 만들면 임시 파일을 쓰는 프레임워크가 실패하므로 `/tmp` 같은 경로를 `emptyDir`로 내준다.

capability는 root의 권한을 잘게 나눈 것이다. 모두 버리고 필요한 것만 더하는 순서가 안전하다. 1024보다 작은 포트를 열어야 해서 `NET_BIND_SERVICE`를 더하기 전에, 애플리케이션은 8080을 쓰고 Service가 80을 받게 할 수 있는지 먼저 본다. `SYS_ADMIN`처럼 범위가 넓은 것은 이름이 하나여도 root에 가깝다.

다음 설정은 컨테이너와 노드 사이의 격리를 약하게 만든다.

| 설정 | 열리는 것 |
|---|---|
| `privileged: true` | 노드의 장치와 거의 모든 커널 권한 |
| `hostNetwork: true` | 노드의 네트워크 인터페이스와 포트 |
| `hostPID: true` | 노드에서 실행 중인 프로세스 |
| `hostPath` 볼륨 | 노드의 파일 |

CNI나 노드 모니터링처럼 노드를 다루는 구성 요소에는 필요하지만 일반 애플리케이션에서 쓸 일은 드물다. 실습에서 권한을 준 Pod로 노드의 프로세스와 방화벽 규칙을 볼 수 있다는 것은, 그런 Pod를 만들 권한을 가진 사람이 노드 전체를 볼 수 있다는 뜻이다. namespace에 Pod Security Admission의 `baseline`이나 `restricted` 수준을 적용하면 매니페스트마다 검토하지 않아도 막을 수 있다.

## 자원이 모자랄 때 누가 먼저 내려가는가

두 상황을 구분해야 한다.

**새 Pod를 놓을 자리가 없을 때**는 스케줄러가 판단한다. PriorityClass 값이 큰 Pod가 대기 중이면, 값이 작은 Pod를 내보내고 자리를 만든다. 이것이 선점(preemption)이다.

**노드의 메모리나 디스크가 바닥날 때**는 그 노드의 kubelet이 판단한다. 다음 순서로 비교해 축출한다. [공식 문서](https://kubernetes.io/docs/concepts/scheduling-eviction/node-pressure-eviction/)

1. 사용량이 `requests`를 넘었는가
2. Pod의 priority가 낮은가
3. `requests`를 얼마나 많이 넘었는가

QoS 등급은 이 순서에 직접 들어가지 않는다. 다만 `BestEffort`는 requests가 없어 쓰는 만큼 모두 초과분이 되고, `Guaranteed`는 limit이 request와 같아 메모리를 초과해 쓸 수 없다. 그래서 결과가 QoS 순서와 비슷하게 보인다. 등급의 이름보다 **실제 사용량에 맞는 requests**가 보호 수단이라는 뜻이다.

priority만 높이고 requests를 비워 두면 1번 비교에서 먼저 걸린다. 반대로 모든 서비스에 높은 priority를 주면 아무것도 구분하지 못한다.

```yaml
apiVersion: scheduling.k8s.io/v1
kind: PriorityClass
metadata:
  name: customer-facing
value: 100000
globalDefault: false
preemptionPolicy: PreemptLowerPriority
description: "사용자 요청을 직접 처리하는 서비스"
```

정해 두지 않은 Pod의 priority는 0이다. 배치 작업에 음수 값을 주면 기존 매니페스트를 고치지 않고도 먼저 양보하게 만들 수 있다.

kubelet의 축출은 PodDisruptionBudget을 따르지 않는다. PDB는 노드 비우기처럼 계획된 작업에서 복제본 수를 지키는 장치다. 자원 압박에는 requests와 여러 노드에 나눈 복제본으로 대비해야 한다.

## 배포 전에 정할 것

- 새 버전을 받을 대상과 비율, 되돌릴 기준이 되는 지표
- 이전 버전과 새 버전이 함께 읽을 수 있는 데이터 형식
- preStop과 요청 처리 시간을 더한 유예 시간
- root 여부, 쓰기 경로, 필요한 capability
- 실제 사용량에서 정한 requests와, 먼저 양보할 작업

---

이전 글: [2편 — 상태를 가진 워크로드와 끝이 있는 작업](/posts/skala-kubernetes-advanced-part2/)

시리즈 안내: [쿠버네티스 실무 심화 — 3일 학습 로드맵](/posts/skala-kubernetes-advanced-roadmap/)
