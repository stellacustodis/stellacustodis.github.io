---
title: "[SKALA] 쿠버네티스 실무 심화 1편 — 권한과 Pod의 내부 구조"
date: 2026-10-14 12:00:00 +0900
permalink: /posts/skala-kubernetes-advanced-part1/
categories:
  - SKALA
  - Infra
tags: [skala, kubernetes, rbac, serviceaccount, sidecar, init-container]
description: "API 요청이 인증·인가·admission을 통과하는 순서와 ServiceAccount·RBAC 설계, 컨테이너 실행 인자, init container와 sidecar의 차이를 정리한다."
related: [skala-kubernetes-advanced-roadmap, skala-kubernetes-ch04-cluster-internals, skala-kubernetes-ch07-pod]
---

## apply가 저장되기 전에 거치는 문

`kubectl apply`로 보낸 매니페스트는 곧바로 저장되지 않는다. API 서버는 다음 순서로 요청을 검사하고, 모두 통과한 객체만 etcd에 기록한다.

| 단계 | 확인하는 것 | 실패했을 때 보이는 모습 |
|---|---|---|
| 인증 | 요청자가 누구인가 | `401 Unauthorized` |
| 인가 | 그 요청자가 이 동작을 할 수 있는가 | `403 Forbidden` |
| mutating admission | 빠진 값을 채우거나 객체를 고칠 것이 있는가 | 저장된 객체가 보낸 것과 다름 |
| 스키마 검증 | 필드 이름과 형식이 맞는가 | 필드 오류 |
| validating admission | 정책을 지키는가 | 정책 이름이 적힌 거부 메시지 |

mutating 단계가 검증보다 앞에 있으므로, 적용한 YAML과 저장된 객체가 다를 수 있다. ServiceAccount를 적지 않은 Pod에 `default`가 채워지거나, service mesh가 proxy 컨테이너를 끼워 넣는 일이 여기서 일어난다. 예상하지 않은 컨테이너가 보이면 파일이 아니라 `kubectl get pod -o yaml`의 결과를 먼저 본다.

`403`은 RBAC에서만 나오지 않는다. admission webhook의 거부나 ResourceQuota 초과도 `Forbidden`으로 표시될 수 있다. 메시지에 `cannot get resource`처럼 동작과 리소스가 적혀 있으면 권한을, 정책이나 quota 이름이 적혀 있으면 admission을 본다.

## ServiceAccount는 Pod의 신원이다

사람은 kubeconfig의 자격 증명으로 API를 부르고, Pod 안의 프로세스는 ServiceAccount로 부른다. ServiceAccount는 namespace에 속하며 API 서버에는 다음 이름으로 나타난다.

```text
system:serviceaccount:<namespace>:<name>
```

지금의 쿠버네티스는 Pod마다 만료 시간이 있는 토큰을 발급해 볼륨으로 넣고, kubelet이 만료 전에 갱신한다. ServiceAccount를 만들면 만료되지 않는 토큰 Secret이 함께 생기던 방식은 1.24부터 기본 동작이 아니다. 외부 도구에 토큰이 필요하면 `kubectl create token`으로 유효 기간을 정해 발급하는 편이 영구 토큰을 저장하는 것보다 낫다.

API를 부를 일이 없는 애플리케이션도 많다. 그런 Pod에는 토큰을 넣지 않는다.

```yaml
apiVersion: v1
kind: ServiceAccount
metadata:
  name: shop-api
  namespace: demo
automountServiceAccountToken: false
```

컨테이너가 침해되었을 때 읽어 갈 자격 증명을 하나 줄이는 설정이다.

## RBAC은 권한과 대상을 따로 적는다

RBAC은 "무엇을 할 수 있는가"와 "누구에게 주는가"를 다른 객체로 나눈다.

| | namespace 범위 | 클러스터 범위 |
|---|---|---|
| 권한 묶음 | Role | ClusterRole |
| 대상과 연결 | RoleBinding | ClusterRoleBinding |

여기서 자주 쓰는 조합은 **ClusterRole을 RoleBinding으로 연결하는 것**이다. 권한 묶음은 한 번만 정의하고, 효력은 RoleBinding이 있는 namespace 안으로 제한한다. 같은 ClusterRole을 ClusterRoleBinding으로 연결하면 모든 namespace에 적용된다. 권한의 넓이는 Role의 종류가 아니라 Binding의 종류가 정한다.

아래는 배포 상태를 읽기만 하는 대시보드용 권한이다.

```yaml
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: rollout-viewer
  namespace: demo
rules:
  - apiGroups: ["apps"]
    resources: ["deployments", "replicasets"]
    verbs: ["get", "list", "watch"]
  - apiGroups: [""]
    resources: ["pods"]
    verbs: ["get", "list", "watch"]
  - apiGroups: [""]
    resources: ["pods/log"]
    verbs: ["get"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: rollout-viewer
  namespace: demo
subjects:
  - kind: ServiceAccount
    name: dashboard
    namespace: demo
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: Role
  name: rollout-viewer
```

규칙을 쓸 때 확인할 점은 네 가지다.

- `apiGroups`는 리소스가 속한 그룹이다. Pod, Service, Secret은 핵심 그룹이라 빈 문자열이고 Deployment는 `apps`다.
- `pods/log`, `pods/exec`는 하위 리소스여서 `pods` 권한에 포함되지 않는다.
- RBAC에는 거부 규칙이 없다. 여러 Binding의 권한은 더해지기만 하므로, 한 곳에서 좁혀도 다른 Binding이 넓게 열어 두면 소용이 없다.
- `roleRef`는 만든 뒤 바꿀 수 없다. 다른 Role로 바꾸려면 Binding을 지우고 다시 만든다.

Pod를 만들 수 있는 권한은 생각보다 넓다. 같은 namespace의 어떤 ServiceAccount든 지정하고 Secret을 마운트한 Pod를 만들 수 있기 때문이다. Secret 읽기 권한을 주지 않았더라도 Pod 생성 권한이 있으면 사실상 읽을 수 있다고 보고 설계한다.

적용한 뒤에는 그 신원으로 직접 물어본다.

```bash
kubectl auth can-i list pods -n demo \
  --as=system:serviceaccount:demo:dashboard
kubectl auth can-i delete deployments -n demo \
  --as=system:serviceaccount:demo:dashboard
```

허용되어야 할 동작과 막혀야 할 동작을 둘 다 확인해야 한다. 첫 명령만 실행하면 권한이 지나치게 넓어도 알아차리지 못한다. `--as`를 쓰려면 실행하는 사용자에게 impersonate 권한이 있어야 한다.

## command와 args가 이미지의 설정을 바꾸는 방식

| 매니페스트 | 이미지에서 대체하는 것 |
|---|---|
| `command` | `ENTRYPOINT` |
| `args` | `CMD` |

`args`만 적으면 이미지의 `ENTRYPOINT`는 그대로 쓰고 옵션만 바뀐다. `command`만 적으면 이미지의 `CMD`는 붙지 않는다. 실행 파일은 이미지에 맡기고 환경별 옵션만 매니페스트에서 바꾸는 편이 다루기 쉽다.

환경 변수를 인자에 넣을 때 반드시 shell이 필요한 것은 아니다. 컨테이너의 `env`에 정의한 값은 `$(NAME)` 형식으로 쓰면 쿠버네티스가 치환한다.

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: shop-worker
  namespace: demo
spec:
  containers:
    - name: worker
      image: registry.example.com/shop-worker:1.4.0
      env:
        - name: QUEUE
          value: orders
      args: ["--queue", "$(QUEUE)", "--concurrency", "4"]
```

파이프나 조건문이 필요할 때만 `sh -c`를 쓰고, 마지막 명령 앞에는 `exec`를 붙인다. `exec`가 없으면 PID 1이 shell로 남아 SIGTERM이 애플리케이션에 전달되지 않을 수 있다. 신호가 끊기는 과정은 [컨테이너 과정의 PID 1 실습](/posts/skala-container-day1-volume-signal/)에서 확인했다.

## init container는 끝나야 하고 sidecar는 남아야 한다

두 방식 모두 한 Pod에 컨테이너를 더하지만 수명이 다르다.

| | 일반 init container | sidecar |
|---|---|---|
| 실행 시점 | 본 컨테이너보다 먼저 | 본 컨테이너와 함께 |
| 성공 조건 | 종료 코드 0 | 계속 실행 |
| 용도 | 설정 생성, 권한 조정, 스키마 확인 | proxy, 로그 수집, 인증서 갱신 |
| 실패하면 | 다음 단계로 넘어가지 못함 | 재시작 |

init container는 여러 개면 적힌 순서대로 하나씩 실행된다. 그중 하나가 끝나지 않으면 Pod는 `Init:0/2` 같은 상태에 머문다. 이때 본 컨테이너의 로그는 비어 있으므로 `kubectl logs <pod> -c <init 이름>`으로 봐야 한다.

외부 서비스가 뜰 때까지 기다리는 용도로 쓸 때는 주의한다. init container의 검사는 시작할 때 한 번이다. 실행 중에 데이터베이스가 끊기는 상황은 막지 못하므로 애플리케이션의 재연결 처리를 대신하지 않는다.

### sidecar를 containers에 넣었을 때의 문제

예전부터 쓰던 방법은 보조 컨테이너를 `containers`에 나란히 적는 것이다. 같은 Pod의 컨테이너는 네트워크 namespace를 공유하므로 proxy가 `127.0.0.1`로 애플리케이션을 부를 수 있다. 하지만 쿠버네티스는 어느 쪽이 주이고 어느 쪽이 보조인지 모른다.

- 시작 순서가 보장되지 않아 proxy보다 먼저 뜬 애플리케이션의 첫 요청이 실패할 수 있다.
- Job에서는 본 작업이 끝나도 보조 컨테이너가 남아 Pod가 완료되지 않는다.
- 종료할 때 proxy가 먼저 내려가면 처리 중이던 요청이 끊긴다.

쿠버네티스 1.33에서 안정화된 sidecar는 `initContainers`에 `restartPolicy: Always`를 적어 선언한다. 본 컨테이너보다 먼저 시작하고, 계속 실행되며, 본 컨테이너가 모두 끝난 뒤에 종료된다. sidecar가 여러 개면 적힌 순서의 역순으로 내려간다. [공식 문서](https://kubernetes.io/docs/concepts/workloads/pods/sidecar-containers/)

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: shop-api
  namespace: demo
  labels:
    app: shop-api
spec:
  initContainers:
    - name: render-config
      image: registry.example.com/config-render:2.1.0
      args: ["--out", "/work/app.yaml"]
      volumeMounts:
        - name: work
          mountPath: /work
    - name: proxy
      image: nginx:1.27-alpine
      restartPolicy: Always
      ports:
        - name: http
          containerPort: 80
      startupProbe:
        tcpSocket:
          port: 80
        periodSeconds: 1
        failureThreshold: 30
      volumeMounts:
        - name: proxy-config
          mountPath: /etc/nginx/conf.d
  containers:
    - name: app
      image: registry.example.com/shop-api:3.0.0
      volumeMounts:
        - name: work
          mountPath: /etc/shop
          readOnly: true
  volumes:
    - name: work
      emptyDir: {}
    - name: proxy-config
      configMap:
        name: shop-proxy
```

`render-config`가 끝나야 `proxy`가 시작하고, `proxy`의 startup probe가 성공해야 `app`이 시작한다. probe가 없으면 proxy 프로세스가 시작된 것만 확인하고 넘어가므로, 요청을 받을 준비까지 보장하려면 probe를 함께 둔다.

공용 기능이라고 모두 sidecar로 만들 필요는 없다. 복제본이 100개면 sidecar도 100개다. 노드마다 하나면 되는 로그 수집기는 DaemonSet이 자원을 덜 쓴다. Pod마다 독립된 설정이나 트래픽 가로채기가 필요할 때 sidecar를 고른다.

## 먼저 볼 곳

| 증상 | 확인할 것 |
|---|---|
| `Forbidden` 메시지 | 동작·리소스 이름이면 RBAC, 정책 이름이면 admission |
| Pod에 모르는 컨테이너가 있음 | mutating webhook, namespace label |
| `Init:0/N`에서 멈춤 | 해당 init container의 로그 |
| 옵션이 적용되지 않음 | `command`가 이미지의 `CMD`를 지웠는지 |
| 종료가 매번 30초 걸림 | PID 1이 shell인지, SIGTERM을 처리하는지 |

---

시리즈 안내: [쿠버네티스 실무 심화 — 3일 학습 로드맵](/posts/skala-kubernetes-advanced-roadmap/)

다음 글: [2편 — 상태를 가진 워크로드와 끝이 있는 작업](/posts/skala-kubernetes-advanced-part2/)
