---
title: "[SKALA] 쿠버네티스 실무 심화 2편 — 상태를 가진 워크로드와 끝이 있는 작업"
date: 2026-10-15 12:00:00 +0900
permalink: /posts/skala-kubernetes-advanced-part2/
categories:
  - SKALA
  - Infra
tags: [skala, kubernetes, statefulset, storageclass, cronjob, headless-service]
description: "StorageClass의 동적 프로비저닝, StatefulSet과 headless Service가 유지하는 신원, Job과 CronJob의 재시도·중복 실행 조건을 정리한다."
related: [skala-kubernetes-advanced-roadmap, skala-kubernetes-ch12-config-storage]
---

## Deployment가 가정하는 것

Deployment의 Pod는 서로 바꿔도 된다. 이름은 매번 달라지고, 어느 Pod가 요청을 받아도 결과가 같다고 본다. 또 프로세스는 계속 실행되어야 하며 종료는 장애로 취급한다.

데이터베이스 복제본은 첫 번째 가정을, 하루 한 번 도는 집계 작업은 두 번째 가정을 깬다. StatefulSet과 Job은 각각 그 경우를 위한 컨트롤러다.

## PVC 하나가 디스크가 되기까지

PersistentVolumeClaim(PVC)은 "이만큼의 공간이 필요하다"는 요청이고, PersistentVolume(PV)은 실제 저장소를 가리키는 객체다. PV를 누가 만드는지에 따라 두 방식이 갈린다.

| | 정적 프로비저닝 | 동적 프로비저닝 |
|---|---|---|
| PV를 만드는 주체 | 운영자 | CSI 드라이버 |
| 필요한 선언 | PV와 PVC | StorageClass와 PVC |
| 맞는 경우 | 이미 있는 디스크나 파일 시스템 연결 | Pod마다 새 볼륨 할당 |

StorageClass는 어떤 드라이버로, 어떤 조건으로 저장소를 만들지 적은 틀이다.

```yaml
apiVersion: storage.k8s.io/v1
kind: StorageClass
metadata:
  name: fast-ssd
provisioner: ebs.csi.aws.com
parameters:
  type: gp3
volumeBindingMode: WaitForFirstConsumer
reclaimPolicy: Retain
allowVolumeExpansion: true
```

`volumeBindingMode`는 디스크를 언제 만들지 정한다. EBS 볼륨은 한 가용 영역(AZ)에 속하므로, PVC를 만들자마자 디스크를 생성하면 Pod가 배치될 수 없는 AZ에 생길 수 있다. `WaitForFirstConsumer`는 Pod가 배치될 노드를 정한 뒤 그 AZ에 디스크를 만든다. PVC가 `Pending`인데 아직 그 PVC를 쓰는 Pod가 없다면 고장이 아니라 기다리는 상태다.

`reclaimPolicy`는 PVC를 지웠을 때 저장소를 어떻게 할지 정한다. 동적 프로비저닝의 기본값은 `Delete`여서 PVC를 지우면 디스크도 사라진다. 지우면 안 되는 데이터에는 `Retain`을 쓰고, 남은 디스크를 정리하는 절차를 따로 둔다.

접근 모드는 이름이 오해를 부른다.

| 모드 | 의미 |
|---|---|
| `ReadWriteOnce` | **한 노드**에서 읽고 쓸 수 있다 |
| `ReadWriteOncePod` | 클러스터 전체에서 **한 Pod**만 쓸 수 있다 |
| `ReadOnlyMany` | 여러 노드에서 읽을 수 있다 |
| `ReadWriteMany` | 여러 노드에서 읽고 쓸 수 있다 |

`ReadWriteOnce`는 같은 노드에 있는 Pod 두 개가 함께 쓰는 것을 막지 않는다. 정확히 하나만 써야 하면 `ReadWriteOncePod`를 쓴다. EFS 같은 파일 저장소는 `ReadWriteMany`를 지원하지만, 여러 Pod가 같은 파일을 고칠 때의 잠금은 애플리케이션이 맡아야 한다.

## StatefulSet이 고정하는 세 가지

StatefulSet은 복제본에 0부터 번호를 붙이고, 번호마다 다음을 유지한다.

1. **이름**: `ledger-0`, `ledger-1`처럼 재생성해도 같다.
2. **저장소**: `volumeClaimTemplates`로 번호마다 PVC를 만들고, 같은 번호의 Pod에 다시 연결한다.
3. **네트워크 이름**: headless Service를 통해 번호마다 DNS 이름을 갖는다.

IP는 고정하지 않는다. Pod가 다시 만들어지면 IP는 바뀌므로 다른 구성원의 주소는 IP가 아니라 DNS 이름으로 적어야 한다.

```yaml
apiVersion: v1
kind: Service
metadata:
  name: ledger
  namespace: demo
spec:
  clusterIP: None
  selector:
    app: ledger
  ports:
    - name: tcp
      port: 7000
---
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: ledger
  namespace: demo
spec:
  serviceName: ledger
  replicas: 3
  selector:
    matchLabels:
      app: ledger
  template:
    metadata:
      labels:
        app: ledger
    spec:
      containers:
        - name: ledger
          image: registry.example.com/ledger:1.2.0
          ports:
            - name: tcp
              containerPort: 7000
          readinessProbe:
            tcpSocket:
              port: 7000
          volumeMounts:
            - name: data
              mountPath: /var/lib/ledger
  volumeClaimTemplates:
    - metadata:
        name: data
      spec:
        accessModes: ["ReadWriteOnce"]
        storageClassName: fast-ssd
        resources:
          requests:
            storage: 10Gi
```

PVC 이름은 `<템플릿 이름>-<Pod 이름>`이라 위 예에서는 `data-ledger-0`부터 `data-ledger-2`까지 생긴다.

### headless Service가 돌려주는 것

일반 Service의 이름을 조회하면 가상 IP 하나가 나오고, 연결할 Pod는 커널 규칙이 고른다. `clusterIP: None`인 Service는 가상 IP가 없어서 **Ready 상태인 Pod들의 IP 목록**이 나온다. Pod 하나를 지정할 때는 다음 이름을 쓴다.

```text
ledger-0.ledger.demo.svc.cluster.local
```

쓰기는 0번으로, 읽기는 나머지로 보내야 하는 구조에서 이 이름이 필요하다. 구성원끼리 서로를 찾아야 Ready가 되는 시스템이라면 준비 전 주소도 알아야 한다. 그때는 Service에 `publishNotReadyAddresses: true`를 둔다.

### 순서와 그 대가

기본 설정(`OrderedReady`)에서는 0번이 Ready가 된 뒤 1번을 만들고, 줄일 때는 가장 큰 번호부터 내린다. 롤링 업데이트도 큰 번호부터 하나씩 진행한다. 같은 이름의 Pod가 둘이 될 수 없으므로 **기존 Pod를 지운 다음 새 Pod를 만든다**. Deployment의 `maxSurge`처럼 먼저 늘려 놓고 바꾸는 방식이 아니어서 교체하는 동안 복제본 하나가 빠진다. 세 대로 과반수를 유지하는 시스템이라면 업데이트 중에는 추가 장애를 견딜 여유가 없다.

새 버전을 일부에만 먼저 적용하려면 `partition`을 쓴다.

```yaml
updateStrategy:
  type: RollingUpdate
  rollingUpdate:
    partition: 2
```

번호가 2 이상인 Pod만 바뀐다. `ledger-2`를 확인한 뒤 값을 1, 0으로 내린다.

### 줄여도 남는 디스크, 돌아오지 않는 Pod

복제본을 3에서 1로 줄여도 PVC는 기본적으로 남는다. 다시 늘리면 예전 데이터를 그대로 붙인다. 데이터 보호에는 유리하지만 비용이 계속 나가고, 오래된 복제본이 옛 데이터를 들고 돌아올 수 있다. `persistentVolumeClaimRetentionPolicy`로 바꿀 수 있다.

노드가 응답하지 않으면 StatefulSet은 새 Pod를 바로 만들지 않는다. 네트워크만 끊기고 프로세스는 살아 있을 수 있기 때문이다. 이때 같은 번호의 Pod를 하나 더 띄우면 두 프로세스가 같은 신원으로 데이터를 쓴다. `kubectl delete pod --force`는 프로세스가 멈췄다는 확인 없이 객체만 지우는 명령이다. **노드가 실제로 꺼졌는지 확인한 다음** 써야 한다.

StatefulSet은 이름과 디스크와 순서를 유지할 뿐, 복제와 승격과 백업은 하지 않는다. 데이터베이스를 직접 운영한다면 그 부분은 Operator나 별도 절차가 맡는다. 관리형 서비스를 쓸 수 있는지도 먼저 비교한다.

## Job은 성공 횟수를 채운다

Job은 정해진 수의 Pod가 성공적으로 끝날 때까지 실행한다.

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: reindex-20261015
  namespace: demo
spec:
  completions: 6
  parallelism: 2
  completionMode: Indexed
  backoffLimit: 3
  activeDeadlineSeconds: 1800
  ttlSecondsAfterFinished: 86400
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: reindex
          image: registry.example.com/reindex:1.0.3
          args: ["--shard", "$(JOB_COMPLETION_INDEX)", "--shards", "6"]
```

`Indexed` 모드는 각 Pod에 0부터 5까지 번호를 준다. 번호로 데이터를 나누면 두 개씩 병렬로 처리해도 같은 구간을 중복해서 맡지 않는다. 번호가 없는 기본 모드에서는 작업 큐처럼 일을 나눠 줄 다른 장치가 필요하다.

- `backoffLimit`은 실패를 몇 번까지 허용할지 정한다. 적지 않으면 6이다.
- `activeDeadlineSeconds`는 전체 실행 시간의 상한이다. 멈춘 채 끝나지 않는 작업은 재시도 횟수로는 끊을 수 없다.
- `restartPolicy`가 `Never`면 실패할 때마다 새 Pod가 생겨 로그가 남고, `OnFailure`면 같은 Pod에서 컨테이너만 다시 시작한다.
- `ttlSecondsAfterFinished`가 없으면 끝난 Job과 Pod가 계속 쌓인다.

## CronJob은 정확히 한 번을 약속하지 않는다

CronJob은 시각이 되면 Job을 만드는 컨트롤러다. `CronJob → Job → Pod`로 이어지므로 실패 원인은 마지막 Pod까지 내려가서 확인한다.

```yaml
apiVersion: batch/v1
kind: CronJob
metadata:
  name: daily-settlement
  namespace: demo
spec:
  schedule: "10 2 * * *"
  timeZone: "Asia/Seoul"
  concurrencyPolicy: Forbid
  startingDeadlineSeconds: 600
  successfulJobsHistoryLimit: 3
  failedJobsHistoryLimit: 3
  jobTemplate:
    spec:
      backoffLimit: 2
      activeDeadlineSeconds: 3600
      template:
        spec:
          restartPolicy: Never
          containers:
            - name: settle
              image: registry.example.com/settle:2.0.1
```

`timeZone`을 적지 않으면 컨트롤러가 실행되는 환경의 시간대를 따른다. 많은 관리형 클러스터가 UTC라서 새벽 2시로 적은 작업이 한국 시각 오전 11시에 돌 수 있다.

`concurrencyPolicy`는 앞선 실행이 끝나지 않았을 때의 처리다.

| 값 | 동작 | 맞는 작업 |
|---|---|---|
| `Allow` | 겹쳐서 실행 | 실행끼리 독립적인 작업 |
| `Forbid` | 이번 실행을 건너뜀 | 같은 데이터를 고치는 집계 |
| `Replace` | 이전 실행을 끝내고 새로 시작 | 최신 결과만 필요한 갱신 |

컨트롤러 장애나 노드 문제로 실행이 빠지거나 드물게 두 번 만들어질 수 있다. `Forbid`도 이런 경우까지 막는 잠금은 아니다. 그래서 작업 자체가 **여러 번 실행해도 결과가 같아야** 한다. 정산이라면 대상 날짜를 키로 삼아 이미 처리한 날짜는 덮어쓰거나 건너뛴다. 실행 시각을 기준으로 "어제"를 계산하면 재시도가 자정을 넘길 때 다른 날짜를 처리하므로, 대상 날짜를 인자로 넘기는 편이 안전하다.

## 리소스를 고르는 기준

| 질문 | 선택 |
|---|---|
| Pod를 서로 바꿔도 되고 계속 실행되는가 | Deployment |
| 번호마다 이름과 디스크가 이어져야 하는가 | StatefulSet |
| 노드마다 하나씩 필요한가 | DaemonSet |
| 정해진 양을 끝내면 되는가 | Job |
| 그 일을 주기적으로 시작해야 하는가 | CronJob |

볼륨이 필요하다고 해서 곧바로 StatefulSet이 되는 것은 아니다. 모든 복제본이 같은 파일을 읽기만 한다면 Deployment와 공유 볼륨으로 충분하다. 판단 기준은 저장소의 유무가 아니라 **복제본마다 다른 것을 기억하는가**다.

---

이전 글: [1편 — 권한과 Pod의 내부 구조](/posts/skala-kubernetes-advanced-part1/)

시리즈 안내: [쿠버네티스 실무 심화 — 3일 학습 로드맵](/posts/skala-kubernetes-advanced-roadmap/)

다음 글: [3편 — 점진 배포, 종료, 격리와 축출](/posts/skala-kubernetes-advanced-part3/)
