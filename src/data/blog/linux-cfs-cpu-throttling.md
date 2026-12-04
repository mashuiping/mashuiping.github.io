---
title: Linux 容器的 CFS CPU 限流
description: 结合 APISIX AI 网关压测中遇到的 CFS 限流问题，从 2C 配额推导到 Linux v6.6 内核实现，梳理配额记账、周期刷新、定时器漂移、CPU Burst 与线上排查方法。
pubDate: 2026-12-04
category: k8s
tags:
  - Linux
  - Kubernetes
  - CFS
  - cgroup
  - 性能排查
draft: false
---

最近在 Kubernetes 上压测基于 APISIX 的 AI 网关时，同时碰上了 CFS Throttling 和 CPU Steal。两者的外在表现很像：监控里的 CPU 使用率看着不高，请求的 P99 尾延迟却明显拉高，线程明明有活干却拿不到 CPU。

它们卡在不同的层。CPU Steal 发生在虚拟化层，虚拟机的 vCPU 准备好了，宿主机 Hypervisor 没把物理核分给它。CFS Throttling 发生在客户机 Linux 内核的 cgroup 带宽控制层，容器配额已经耗尽，节点上就算还有空闲核，内核也会暂停它的调度资格。

![CPU Steal 和 CFS Throttling 在虚拟化与容器层的位置](/images/posts/linux-cfs-cpu-throttling/01-steal-vs-throttling.svg)

下面先拿一个 2C 容器把 CFS Throttling 从配额参数一路拆到 Linux v6.6 内核源码，例子里的数字都按理想情况假设，最后结合这次 APISIX 压测的具体配置和调整结果收尾。

## 2C 配额与多核并行

Kubernetes 给容器配 2C 的 CPU Limit，落到 Linux cgroup 里是一份时间预算，不限制进程能同时占几个核。kubelet 默认的配额周期是 100ms，2C 换算成每个周期 200ms 的 CPU time。在 cgroup v1 里对应这两个参数：

```text
cpu.cfs_period_us = 100000
cpu.cfs_quota_us  = 200000
```

在 cgroup v2 里合并成一行：`cpu.max = 200000 100000`。

只要容器没有绑核，宿主机上又有 4 个空闲逻辑 CPU，里面的 4 个纯计算线程完全可以同时跑满 4 个核。跑满 50ms 墙钟时间，4 个线程合计已经用掉 200ms CPU time，本周期的配额归零。接下来剩下的 50ms，不管节点多空闲，内核都不会再调度它们，这就是 CFS Throttling。

![2 个线程和 4 个线程在同一配额周期内的执行与限流对比](/images/posts/linux-cfs-cpu-throttling/02-parallel-quota.svg)

同样是 2C 配额，换成 2 个计算线程刚好能连续跑满整个 100ms 周期；换成 8 个线程，25ms 就把预算烧穿，剩下 75ms 全在干等。

## 低平均利用率下的尾延迟

把负载换成突发型，监控上的平均利用率就会失真。还是上面那 4 个线程，改为每秒来一次计算任务，总计算量 240ms CPU time。没有配额限制时，4 个核一起跑，60ms 就能完成。加上 2C Limit 后，前 50ms 耗尽第一个周期的 200ms，接着被限流等 50ms，进入下个周期再跑 10ms 结束，单次耗时拉长到 110ms。

摊平到 1 秒里看，容器总共只消耗了 240ms CPU time，平均使用率 0.24C，才占 2C 上限的 12%。

![1 秒内 CPU 瞬时峰值、平均利用率和前 150ms 执行时间线](/images/posts/linux-cfs-cpu-throttling/03-spike-and-average.svg)

在监控面板上看峰值也照样容易漏掉。如果 Prometheus 每 15 秒抓取一次，这 15 秒里只发生一次这样的突发，整段采样间隔的平均速率只有 0.016C。Grafana 对采样点取 `max`，拿到的仍是 15 秒窗口内的平均速率极值，还原不出几十毫秒内的真实并行度。

吞吐和延迟在限流下的表现不同。假设单个请求吃 10ms CPU time，2C 容器的理论吞吐上限锁死在 200 QPS。纯计算服务把工作线程从 2 个加到 8 个，换不来 800 QPS，只会把同样的 200ms 预算压缩到每个周期的前 25ms 用完。I/O 密集型服务则略有不同，线程阻塞在 I/O 上时不扣这部分 CPU 预算，提高并发确实有助于把空闲配额用起来。

尾延迟主要恶化在配额耗尽后的空窗期。4 个线程在第 50ms 吃光预算，第 60ms 新进来一个只需要 5ms CPU time 的轻请求，即便节点有空核，它也得等到第 100ms 刷新配额后才能执行，5ms 的活硬生生变成至少 45ms。撞上空窗期的请求一多，P99 立刻顶上去。

## 全局配额池与 Per-CPU 记账

4 个线程分散在 4 个 CPU 上同时跑，如果每个 CPU 每次调度都去抢一把全局锁来扣减总余额，核数一多，锁竞争很快就会拖垮调度器。

[Linux v6.6 的 fair.c](https://github.com/torvalds/linux/blob/v6.6/kernel/sched/fair.c) 把配额拆成两级：`cfs_bandwidth` 和 `cfs_rq`。每个 task group 持有一个全局的 `cfs_bandwidth`，同时在每个逻辑 CPU 上挂一个本地运行队列 `cfs_rq`，后者各自维护一份 `runtime_remaining`。

全局池里的 200ms 不会逐线程划分，而是按固定批次拨给各个 CPU 上的 `cfs_rq`。默认批次大小是 5ms，由内核参数控制：

```bash
cat /proc/sys/kernel/sched_cfs_bandwidth_slice_us
# 5000
```

![cgroup 全局 CPU 配额池按 5ms 批量分配到各逻辑 CPU 本地运行队列](/images/posts/linux-cfs-cpu-throttling/04-per-cpu-quota.svg)

这 5ms 归整个 cgroup 在该 CPU 上的运行队列共用，与单个线程的调度时间片无关。比如 CPU0 上同属该容器的线程 A 跑了 3ms，切到线程 B 又跑了 2ms，这批 5ms 就耗尽了。

具体的运行时间记账发生在 `update_curr()`，v6.6 里的核心路径可以简化成这几行：

```c
delta_exec = now - curr->exec_start;
curr->exec_start = now;
curr->sum_exec_runtime += delta_exec;

account_cfs_rq_runtime(cfs_rq, delta_exec);
```

`now` 取自调度器的 task clock，`delta_exec` 是距离上次记账实际执行掉的时间。往下走到 `__account_cfs_rq_runtime()`，先扣本地 `runtime_remaining`，扣穿后再调用 `assign_cfs_rq_runtime()` 去全局池续一批：

```c
// 简化后的逻辑
cfs_rq->runtime_remaining -= delta_exec;
if (cfs_rq->runtime_remaining > 0)
    return;

if (!assign_cfs_rq_runtime(cfs_rq))
    resched_curr(rq_of(cfs_rq));
```

全局池也拿不到额度时，内核标记需要重新调度，随后在调度路径里调用 `throttle_cfs_rq()`，直接把这个 group 的 `cfs_rq` 从可调度的层级结构中摘出去，无需逐个暂停容器里的线程。

按这套批处理方式回头看 4 核的例子：起步时 4 个 CPU 各领走 5ms，全局池立刻只剩 180ms。跑到第 45ms 时全局池可能已经见底，但 4 个本地队列手里还各攥着 5ms，还能接着跑 5ms 才真正触发限流。因此单看全局池余额判不出当下会不会停。

线上实际触发和解除限流的时刻也未必严格卡在 50ms 和 100ms。内核还要校验父级 cgroup 的配额，同时本地 `cfs_rq` 在队列变空时会把多余的 runtime 退回全局池。按照 [CFS Bandwidth Control 文档](https://docs.kernel.org/scheduler/sched-bwc.html) 的说明，退还时本地队列通常会保留大约 1ms 的余量，这部分本地余量在周期边界也不会强制清零。

## 配额周期边界与跨周期抖动

配额的刷新按固定周期走，限流的判定却在调度过程中随时发生。

`update_curr()` 会在 scheduler tick、任务切换等调度事件里触发。以 `CONFIG_HZ=1000` 为例，常规时钟滴答每 1ms 来一次，再加上其他入队出队路径，本地预算只要耗尽就会立刻请求重调度，不会等到 100ms 周期结束才算账。

负责定时补货的是 `cfs_bandwidth` 里的 `period_timer`，它是一个基于 `CLOCK_MONOTONIC` 的高精度定时器（`hrtimer`）。周期边界完全跟着这个定时器的到期点走，与请求到达时刻、线程启动时刻都无关，按固定周期切分，没有滑动窗口的概念。不同 cgroup 的定时器相位彼此独立，cgroup 空闲时定时器还会停下来以减少唤醒。

固定边界会让计算量完全相同的请求出现明显的延迟差异。假设定时器正在运行，边界落在 0、100、200ms，还是前面那批需要 240ms CPU time 的 4 线程计算任务：

![请求到达时刻与配额周期边界对任务延迟的影响](/images/posts/linux-cfs-cpu-throttling/05-period-boundary.svg)

假定此前没有其他任务消耗配额，0ms 到达的请求 A 跑 50ms 就撞墙，等 50ms 再跑 10ms，总耗时 110ms；75ms 到达的请求 B 先在旧周期跑 25ms，紧接着跨过 100ms 边界拿到新配额，再跑 35ms 直接结束，全程只花 60ms。计算量一模一样，仅因为跨过了周期边界，延迟差了将近一倍。

## 定时器延迟、漂移与中断记账

前面的推演默认 100ms 一到，配额就能准点刷新。在标准 Linux 上，这件事没法严格保证。

非 PREEMPT_RT 内核里，`hrtimer` 回调默认跑在 hard IRQ 上下文（PREEMPT_RT 下视具体配置而定），普通用户态线程抢不走它。但它仍会被同核上正在执行的其他中断、关本地 IRQ 的内核临界区、NMI、固件 SMI、锁竞争挡住；放到虚拟化环境里，宿主机只要把对应 vCPU 暂停，定时器一样会晚点。

容器在第 50ms 被限流，原定 100ms 触发的回调如果拖到 110ms 才执行，等待时间就从 50ms 拉长到 60ms。回调把 `cfs_rq` 重新挂回调度树后，线程真正上核之前还要再经历一次调度延迟。

回调晚了 10ms，后续的周期边界并不会整体跟着往后漂 10ms。`sched_cfs_period_timer()` 推进下一次到期时间用的是这句：

```c
overrun = hrtimer_forward_now(timer, cfs_b->period);
```

看函数名很容易把 `hrtimer_forward_now()` 误读成 `now + period`。翻到 [hrtimer.c](https://github.com/torvalds/linux/blob/v6.6/kernel/time/hrtimer.c) 的实现，它实际上是以原先的 expiry 为基准，向前累加整数倍的 `period`，直到新的 expiry 落在当前时间之后。

![错误相对定时器与 Linux hrtimer 的周期推进方式](/images/posts/linux-cfs-cpu-throttling/06-timer-drift.svg)

原定 100ms 的回调如果一路拖到 350ms 才执行，`overrun` 会记录跨过的周期数，下一次到期点仍然对齐到 400ms，内核也不会凭空补发三倍常规配额。v6.6 里还有一段保护逻辑：一旦发现回调反复追不上周期，内核会按相同比例同时放大 period 和 quota，在维持带宽占比的前提下减轻定时器压力。

硬中断带来的另一层影响落在时间记账本身。如果线程 A 运行期间被硬中断打断，顺着 `rq_clock_task()` 追到 [sched/core.c](https://github.com/torvalds/linux/blob/v6.6/kernel/sched/core.c) 的 `update_rq_clock_task()`，在启用相应时间记账支持时，内核会从运行队列的时间增量里扣掉可独立统计的 IRQ time 和 steal time。10ms 墙钟时间里夹着 3ms 硬中断，算到线程 A 头上的 `delta_exec` 是 7ms。

![线程执行时间和硬中断时间的记账区别](/images/posts/linux-cfs-cpu-throttling/07-irq-accounting.svg)

这里的 steal time 对应虚拟机里 `top` 看到的 `%st`，常见诱因是宿主机 CPU 超分或其他 VM 争抢。只要客户机支持并开启了 steal time 记账，被宿主机拿走的时间会从 task clock 中扣除，不会消耗客户机内部的 cgroup quota。两种原因都会拖慢网关请求，但分属不同调度层，排查时需要拆开确认。

内核内部用纳秒记账，cgroup 接口用微秒配置，这些只代表时间表示和统计的粒度。标准 Linux 既不能保证在配额归零的那一纳秒停下线程，也不能保证周期定时器准点执行。

## CPU Burst 机制

Linux 提供了 CPU Burst，允许容器把空闲周期没花完的配额攒下来应付突发。同样以 2C 容器为例，每 100ms 常规配额 200ms，再额外配置 100ms 的 burst 上限：

```text
# cgroup v1
cpu.cfs_burst_us = 100000

# cgroup v2
cpu.max.burst = 100000
```

前面周期没用完的配额经过周期补充，最多可以积攒 100ms 的额外储备。那批需要 240ms CPU time 的突发任务再进来时，当期总预算达到 300ms，4 个线程 60ms 就能直接跑完，不用在 50ms 停顿。

![CPU Burst 关闭和开启时三个配额周期的对比](/images/posts/linux-cfs-cpu-throttling/08-cpu-burst.svg)

如果每个周期都要消耗 300ms，储备很快就会见底，长期平均算力仍然封顶在 2C。CPU Burst 适合平均负载低、偶尔有尖峰毛刺的服务，对持续满载的纯计算任务帮不上忙。它和前面 per-CPU `cfs_rq` 保留的约 1ms 本地余量属于两套机制。显式 burst 默认关闭，Kubernetes 配置 CPU Limit 不会自动启用，实际可用性取决于内核版本、容器运行时和父级 cgroup 的配置。

## 监控指标与现场定位

排查这类尾延迟抖动，只看 CPU usage 容易误判，需要把限流周期比例和累计限流时间放在一起看。cAdvisor 提供了现成的指标：

```text
# CPU usage，单位 core
rate(container_cpu_usage_seconds_total[5m])

# 短窗口速率峰值，假设 scrape interval 为 15s
max_over_time(irate(container_cpu_usage_seconds_total[1m])[5m:15s])

# Throttling ratio（%）
100 * rate(container_cpu_cfs_throttled_periods_total[5m])
    / rate(container_cpu_cfs_periods_total[5m])

# 每秒新增累计限流时间
rate(container_cpu_cfs_throttled_seconds_total[5m])
```

查询时要限定到具体的业务容器，并注意分母 `container_cpu_cfs_periods_total` 为 0 的静默时段。解读指标时容易踩两个口径坑：40% 的 throttling ratio 只表示有 40% 的周期发生过限流，不代表容器有 40% 的时间完全停摆，也不对应 40% 的请求被限流；`throttled_seconds` 会累加多个 CPU 上的队列限流时长，速率超过 1 秒/秒是正常现象。

要核对宿主机原始数据，先通过 `/proc/<pid>/cgroup` 找到进程所属的 cgroup 路径，直接读目录下的 `cpu.stat`：关注 `nr_periods`、`nr_throttled`，以及 cgroup v1 的 `throttled_time`（纳秒）或 v2 的 `throttled_usec`（微秒）；开启了 burst 的容器再一并看 `nr_bursts` 及其对应时间项。顺手检查父级 cgroup 的配额，排除上层限制。

如果 `cpu.stat` 里的限流计数很低，怀疑抖动来自虚拟化层或宿主机中断，到节点上用 `mpstat -P ALL 1` 看 `%steal`、`%irq` 和 `%soft`，配合 `rtla timerlat top` 分别观察 timer IRQ latency 和线程调度延迟。`timerlat` 测的是通用定时器路径，要定位具体的 CFS 周期定时器，还需要直接 trace `sched_cfs_period_timer` 回调；`rtla osnoise`、ftrace 的 `irqsoff` 和 `perf sched` 也可以拿来缩小范围。

## 这次 APISIX 压测里的限流定位

这次压测的 AI 网关用 APISIX 跑在 32 核虚拟机节点上，Pod 的 CPU Limit 配的是 4C。流量一打上去，监控里 CFS throttling 基本顶到 100%，P99 尾延迟非常高。

进容器看了一眼进程数，根因就在并发度上。APISIX 默认不感知 Pod 的 cgroup CPU Limit，会直接按虚拟机可见的整体核数来起 worker。宿主机虚拟机有 32 核，4C 的 Pod 里就直接起了 32 个 worker 进程。

按前面的配额模型算一遍就能对上：4C Limit 对应每个 100ms 周期 400ms 的 CPU time。32 个 worker 分散在多个逻辑核上同时接请求，按默认每核 5ms 的 slice 从全局池领配额，铺开后瞬间就会划走一大块额度；高并发下理论上十几毫秒（`400ms / 32 = 12.5ms`）就能把整整一个周期的 400ms 配额全耗光，剩下八十多毫秒整个 Pod 都在被限流干等，几乎每个 100ms 周期都会触发 throttling。

把 APISIX 的 worker 数显式从 32 改到 4，跟 Pod 的 4C Limit 对齐之后重测，CFS throttling 直接消失，P99 尾延迟随之大幅下降。

如果手里是 Nginx/OpenResty 这类默认按宿主机核数起进程的服务，或者没开 cgroup 感知的线程池，碰到 CFS 限流时先把并发进程/线程数核对到和 CPU Limit 匹配。并发度对齐后配额如果依然不够，再考虑提高 Limit、水平扩容或开启 CPU Burst；独占 CPU 和绑核只能减少核间竞争，绕不开 quota 限制，而直接去掉 Limit 则要兼顾节点混部隔离和父级 cgroup 的约束。

## 参考

- [Linux: CFS Bandwidth Control](https://docs.kernel.org/scheduler/sched-bwc.html)
- [Linux: cgroup v2 CPU controller](https://docs.kernel.org/admin-guide/cgroup-v2.html)
- [Linux v6.6: fair.c](https://github.com/torvalds/linux/blob/v6.6/kernel/sched/fair.c)、[core.c](https://github.com/torvalds/linux/blob/v6.6/kernel/sched/core.c)、[hrtimer.c](https://github.com/torvalds/linux/blob/v6.6/kernel/time/hrtimer.c)
- [rtla timerlat](https://docs.kernel.org/tools/rtla/rtla-timerlat-top.html)
- [cAdvisor Prometheus metrics](https://github.com/google/cadvisor/blob/master/docs/storage/prometheus.md)
