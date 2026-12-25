---
title: AI 网关流式性能优化实践（一）：高并发 SSE 压测体系建设
description: 围绕大模型流式推理网关的性能评估难点，系统介绍流式链路耗时拆解、物理隔离压测拓扑、发压工具选型、自研 Go 双端（loadgen 与 mock-llm）低开销改造及实验数据校验机制。
pubDate: 2026-12-25
category: ai-infra
tags:
  - AI Gateway
  - SSE
  - 性能压测
  - Golang
  - Kubernetes
draft: false
---

> 本文是「AI 网关流式性能优化实践」系列的第 1 篇。全系列共 4 篇，依次覆盖高并发 SSE 压测体系建设、分词服务 GC 瓶颈分析与 Rust 重构、APISIX 流式数据面火焰图剖析与优化，以及多模态负载特征与 Kubernetes 扩容规律。

在大模型 MaaS（Model-as-a-Service）平台中，AI 网关位于客户端与后端推理集群之间，承担鉴权准入、Prompt 分词、长短上下文路由、多级配额限流以及 SSE（Server-Sent Events）流式响应透传等核心职责。随着线上并发规模增长，网关自身的排队延迟与帧间转发抖动，会直接影响用户的首字响应体验与吐字流畅度。

对流式 AI 网关做性能压测与容量评估，比传统短连接 HTTP 接口复杂得多。常规 API 请求通常在几十毫秒内结束，而一条大模型 SSE 流往往持续数秒至数十秒，同等吞吐下并发在途连接数会被放大数十倍；同时，压测工具自身在高频收发帧过程中的内存分配、GC 停顿或定时器漂移，都会在不知不觉中改变流量形态，甚至将工具侧的抖动误判为网关的性能瓶颈。

在正式推进网关代码优化前，我们首先搭建并打磨了一套面向高并发 SSE 场景的压测与观测体系。本文将按照工程落地的先后顺序，依次介绍流式链路的耗时边界定义、压测环境与工具选型、发压端 `loadgen` 与模拟上游 `mock-llm` 的核心调优，以及保障多轮实验数据可信的校验机制。

## 一、业务背景与流式网关耗时模型

### 1.1 MaaS 流式推理全链路拆解

大模型流式交互的客户端体验主要由两项指标衡量：**首字延迟（TTFT, Time To First Token）** 与 **逐字生成间隔（ITL, Inter-Token Latency）**。为了明确网关在端到端耗时中的职责边界，我们先将客户端到私有化推理集群的完整调用路径拆解如下：

![MaaS 端到端流式推理链路：TTFT 与 ITL 耗时拆解](/images/posts/ai-gateway-sse-benchmark-harness/01-maas-e2e-ttft-itl.svg)

*图 1：MaaS 端到端流式推理耗时拆解。左半区为 AI 网关接入侧的首包准入与流式透传路径，右半区为推理集群调度 Router 与推理引擎执行路径。*

整条链路按职责划分为前后串联的两个部分：

- **AI 网关接入侧（本文压测与优化域）**：首包返回前，请求在 `access` 阶段依次经过接入负载均衡（$T_1$）、APISIX 插件链鉴权与配额选模（$T_2$）、同步调用外部 Tokenizer 服务计算输入 Token 数（$T_3$）以及可选输入安全围栏（$T_4^*$）；进入流式响应后，在 `body_filter` 阶段持续读取上游数据块，完成 SSE 切帧、首尾计量并通过 `ngx.flush` 刷盘透传给客户端（$L_3$ 及可选流式围栏 $L_4^*$）。
- **私有化推理集群侧**：请求经接入层进入推理调度 Router（$T_5$），执行 Prefix Cache 亲和路由与实例编排，后端通常采用 **PD 分离架构**（Prefill 实例排队与前向计算 $T_6 + T_7$、Decode 实例拉取 KV Cache 与首步合批 $T_8^*$、连续批处理解码循环 $L_1$ 与逐帧回传 $L_2$）或 **单实例混部架构**（Chunked Prefill 与 Decode 同批混合执行）。

### 1.2 网关耗时构成与核心验收指标

当一次流式请求生成 $N$ 帧输出时，网关在首包阶段与流式阶段对端到端延迟的影响机制并不相同。

在首包阶段，网关入口耗时 $T_{\text{GW}}$、推理侧首包耗时 $T_{\text{Infer}}$ 与首字回传耗时 $T_{\text{ret}}$ 严格串行叠加：

$$
\text{TTFT} = \underbrace{(T_1 + T_2 + T_3 + T_4^*)}_{T_{\text{GW}}} + \underbrace{(T_5 + T_6 + T_7 + T_8^*)}_{T_{\text{Infer}}} + T_{\text{ret}}
$$

进入流式生成阶段后，上游推理引擎生成第 $k+1$ 帧与网关透传第 $k$ 帧呈**异步流水线并行**关系。记第 $k$ 帧穿过网关的转发开销为 $L_{\text{GW}}^{(k)} = L_3^{(k)} + L_4^{*(k)}$，在网关未饱和时，相邻两帧的客户端到达间隔与整条流的总耗时满足：

$$
\text{ITL}_k = \underbrace{(L_1 + L_2)}_{L_{\text{Infer}}} + \bigl(L_{\text{GW}}^{(k)} - L_{\text{GW}}^{(k-1)}\bigr)
$$

$$
\text{E2E} = \text{TTFT} + (N - 1) \times L_{\text{Infer}} + \bigl(L_{\text{GW}}^{(N)} - L_{\text{GW}}^{(1)}\bigr)
$$

从上述关系可以推导出两条关键的压测设计结论：

1. **入口阻塞直接推高 TTFT 与 E2E**：网关在 `access` 阶段的鉴权、分词、Redis 配额查询及排队耗时全部串行计入 `TTFT`，一旦入口出现排队，首字延迟与总耗时都会等量增加。
2. **流式阶段的平均 ITL 会掩盖单帧卡顿**：在未触发 TCP 反压前，将各帧的 $\text{ITL}_k$ 累加后，网关逐帧透传差值会前后抵消，仅剩首尾两帧之差，因此平均 `ITL` 几乎无法反映网关的转发抖动。但只要某一帧遇上 OpenResty 单线程事件循环阻塞或容器 CPU 限流，导致单帧 $L_{\text{GW}}^{(k)}$ 突增，客户端就会立刻感知到吐字卡顿，且同一 Worker 进程内挂载的数百条并发流会同时受阻。

因此，评估流式网关不能仅看 `TTFT` 和平均 `ITL`，还需要引入**单流相邻两帧最大间隔（`max_event_gap`，下文简称 `Gap`）**，将 `TTFT P99` 与 `Gap P99` 共同作为核心验收指标。

### 1.3 生产基准路由的插件链路

压测必须贴近真实生产负载。我们在基准路由 `POST /v1/chat/completions` 上保持现网常规配置（默认关闭安全围栏，其余 **10 个核心插件**全部开启），按请求生命周期分为三个阶段：

| 生命周期阶段 | 核心插件（按执行顺序） | 主要职责与外部依赖 |
| --- | --- | --- |
| 接入与上下文提取（`access` 前段） | `jwt-auth`、`ctx-injector`、`ai-all-models-context`、`ai-chat-request-context` | 校验 JWT 签名并注入租户身份；加载候选模型元数据；解析请求 JSON 提取对话文本、多模态图片与模型标识。 |
| 同步分词与配额选模（`access` 后段） | `ai-content-length-type`、`ai-model-quota`、`ai-model-selector`、`ai-tokens-process` | 同步 HTTP 调用外部 Tokenizer 服务计算输入 Token 数以区分长短上下文池；访问 Redis 核验账期额度、执行 Lua 脚本原子预扣并发在途 Token 并完成选模；校验最大输入长度。 |
| 流式透传与流末记账（`body_filter` / `log`） | `ai-gateway-proxy`（`openai-base.lua` + `sse.lua`）、`prometheus`、`http-logger` | 复用上游连接读取 chunked SSE 流，逐块执行 SSE 切帧、首尾指标采集与 `ngx.flush` 刷盘；流结束时向 Redis 归还在途额度并扣减实际用量。 |

## 二、压测拓扑设计与发压工具选型

### 2.1 四组件物理隔离拓扑与单次请求校验流程

为避免发压工具、被测网关与外部依赖在同节点争抢 CPU 或网络带宽，单实例压测环境在 `Kunpeng-920`（`arm64`，32 vCPU / 64 GB，Linux `5.10.0-136`）集群上采用四节点物理隔离部署：

![四组件物理节点隔离拓扑与全链路可观测闭环](/images/posts/ai-gateway-sse-benchmark-harness/02-physical-isolation-topology.svg)

*图 2：单实例压测的四组件物理隔离拓扑。虚线为旁路直连标定路径，实线为经过网关完整插件链与外部依赖的压测路径。*

其中，APISIX 网关独占节点并启用 `hostNetwork` 直通 32 队列网卡，容器 cgroup 硬限 `4.0C`；独立分词服务独占 `4.0C Guaranteed` 容器；自研发压端 `loadgen` 与模拟上游服务 `mock-llm` 分别部署在独立节点上。

单实例主测负载采用标准中英混排对话规格：`8 KiB` Prompt 输入、首包延迟 `200 ms`、流式输出 `256` 个内容帧（每帧 `16 B`、帧间隔 `20 ms`，单条流总时长约 `5.3 s`）。在该规格下，一次压测请求依次完成三步闭环：

1. **发压端开环发送**：`loadgen` 按预设到达率在计划时刻直接发出请求，不等待前序请求完成，并记录发压调度滞后 `lag`（实际发出时刻与计划时刻之差）。请求体为标准 OpenAI Chat Completions JSON（开启 `stream: true` 与 `stream_options.include_usage: true`），Prompt 头部写入 `<seed>:<shard>:<id>:` 唯一标识防止命中缓存。
2. **模拟上游定时回放**：`mock-llm` 解析请求 JSON 提取模型名、`stream` 标志与 Prompt 解码字节数（按字节数除以 4 折算为 `prompt_tokens`）。直连模式下按 `X-Mock-*` 请求头读取分档参数；经过网关时，由于 APISIX 会根据模型配置重建上游请求头，不再透传自定义 `X-Mock-*` 头，`mock-llm` 改为按上游模型名后缀（如 `mock-w2`）匹配相同的响应参数。到达 `200 ms` 首包时刻后，一次性写出响应头、`role` 帧与第 1 个内容帧；后续内容帧按 `20 ms` 步长定时写出；流末尾写出 `finish_reason: "stop"`、`usage` 与 `[DONE]`。
3. **响应流逐帧校验**：`loadgen` 首先校验 `HTTP 200` 状态码与 `text/event-stream` 响应头，随后逐帧核对 `delta.content` 长度与约定占位文本（16 个 `'x'`）完全一致，并采集首帧 TTFT 与流内最大帧间隔 `Gap`；流结束时核对 `256` 个内容帧、`finish_reason`、`[DONE]` 结束符及 `usage` 统计全部完整。凡是出现“HTTP 200 但中途断流或缺失尾帧”的响应，一律计为错误。

### 2.2 旁路直连底噪标定与达标标准

在对网关施压之前，我们先旁路网关直连测试 `loadgen → mock-llm`，标定操作系统定时器与物理网络的基础底噪（每档采集 60 秒稳态数据）：

| 直连到达率 | 稳态请求数 / 错误数 | 直连 TTFT P50 / P99 (ms) | 直连 E2E P99 (ms) | 直连 Gap P50 / P99 (ms) | 发压滞后 `lag_p99` (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 200 RPS | 12,000 / 0 | 201.2 / 202.9 | 5302.9 | 22.7 / 31.9 | 1.12 |
| 300 RPS | 18,000 / 0 | 201.1 / 203.0 | 5303.0 | 27.9 / 38.1 | 1.12 |
| 400 RPS | 24,000 / 0 | 201.2 / 204.7 | 5304.0 | 36.3 / 48.2 | 1.08 |

可以看到，即使不经过网关，受内核高精度定时器唤醒与网络收发调度影响，单流最大帧间隔 `Gap P99` 本身就存在 `31.9 ~ 48.2 ms` 的物理底噪。在此基础上，我们将单实例 `4C` 网关的容量达标标准设定为：

- **零错误率**：错误率 `0%`，所有请求必须收满 256 帧、正文无篡改且包含合法 `usage` 与 `[DONE]`；
- **首字延迟**：常规负载 `TTFT P99 ≤ 800 ms`（`128 KB` 长上下文场景为 `≤ 1000 ms`）；
- **流式平顺度**：单流最大帧间隔 `Gap P99 ≤ 120 ms`；
- **压测有效性**：发压端零超时丢弃、单轮最大调度滞后 `lag_ms_max ≤ 25 ms`，且容量结果均取关闭性能剖析探针的纯净运行轮次（Clean Run）。

### 2.3 高并发长连接规模与开源压测工具实测对比

大模型 SSE 压测对发压工具的资源效率要求很高。根据利特尔法则（Little's Law）：

$$
L = \lambda \times W
$$

稳态系统中的平均并发在途流数 $L$ 等于请求到达率 $\lambda$ 乘以单流平均驻留时间 $W$。在后续集群级慢速长流（单流约 `25.8 s`）压测中，`1,600 RPS` 下的全局平均在途连接数实测达到 **41,282 条**。按发压侧预留 2 倍安全余量、分摊至 5~6 台发压机计算，单机需要稳定维持 `1.4 万 ~ 1.66 万` 条长连接、每秒执行数十万帧内容校验，同时保持微秒级开环（Open-Loop）恒定发包节拍——如果使用闭环（Closed-Loop）工具，服务端变慢时发压端会因等待响应而被动降速，导致排队延迟被掩盖（即 Coordinated Omission 问题）。

我们在同一台 `arm64` 测试机和上述 `5.3 s` 标准流负载下，对比测试了 `k6 v2.4.0 + xk6-sse`、`AIPerf 0.13.0`、`GuideLLM 0.8.1` 以及自研 Go 发压器 `loadgen`（Go 1.27.4 编译，开启 Green Tea GC）：

![四款发压工具在 150 与 400 RPS 下的峰值内存、累计 CPU 耗时与 k6 内存三层拆解](/images/posts/ai-gateway-sse-benchmark-harness/03-loadgen-selection-vs-k6.png)

*图 3：四款发压工具在 150 RPS 与 400 RPS 标准流负载下的峰值 RSS 内存（左轴柱）与累计 CPU 耗时（右轴折线）。其中 AIPerf 为多子进程内存之和，GuideLLM 含启动阶段数据准备耗时。*

从实测结果来看，三款开源工具在长流高并发场景下各有局限：

- **协议完整性与发包节拍问题**：`AIPerf` 默认未强制校验流尾结束符，当上游在 `HTTP 200` 后中途断流、缺失 `usage / [DONE]` 时仍会判定为 100% 成功；`GuideLLM` 在冷启动首秒将 150 个请求集中在 `50 ms` 内突发发出（`lag P99 = 1.15 s`），破坏了恒定到达率假设。
- **`k6` 的跨运行时内存与 CPU 开销**：在 `400 RPS`（约 `2,120` 条在途流、每秒 `10.2 万` 帧）下，`loadgen` 峰值内存为 `178 MB`、累计 CPU `17.07 s`（平均约 `1.5` 核），而同样以 Go 编写底座的 `k6` 峰值内存达到 `888 MB`（约为 `loadgen` 的 5 倍）、累计 CPU `30.18 s`（约 `2.7` 核）。

为了确认 `k6` 内存开销的具体来源，我们对其做了三步拆解测试：

1. **每条长流独占一套 JS 虚拟机**：在 `k6` 中，一条持续 `5.3 s` 的 SSE 流会全程占用一个虚拟用户（VU），而 `k6` 为每个 VU 独立实例化一套 Sobek JS Runtime。实测仅加载 `xk6-sse` 启动 `2,300` 个空转 VU、不发送任何请求，常驻内存就达到 `303 MB`，堆快照中 `Runner.newVU` 一项即占约 `218 MiB`。
2. **高频跨运行时反射构造**：接入真实 SSE 流但不做 JSON 解析时，内存增加 `435 MB`（升至 `738 MB`），主要来自 `xk6-sse` 每秒十万次调用 `Runtime.toValue` 将 Go 数据反射为 JS 对象，以及每连接独立创建 `http.Client`。
3. **JS 层逐帧解析**：在脚本中开启逐帧 `JSON.parse` 后，内存再增加 `150 MB`，最终达到 `888 MB`。

相比之下，自研 `loadgen` 全程运行在原生 Go 协程与共享 `http.Transport` 连接池上，省去了跨语言运行时开销。这也是我们选择自研压测双端的基础。

## 三、发压端 loadgen 低开销与节拍保真改造

### 3.1 高并发下的堆内存膨胀与 GC 根因分析

虽然原生 Go 架构避开了 JS 虚拟机开销，但初版 `loadgen` 在向单进程 `3,000 RPS`（约 `1.75 万` 条并发在途流）加压时，依然出现了严重的性能退化：堆内存峰值冲到 **`7.15 GiB`**，容器每秒产生 `0.93 s` 的 CFS CPU 限流，因调度滞后超过 `100 ms` 丢弃了 `27,241` 个请求。

结合 Go 运行时的垃圾回收机制（默认 `GOGC = 100`，每次回收后按当前存活堆 `Live Heap` 的 2 倍设定下一次触发水位 `Heap Goal`），如果程序只是静态持有大块只读内存而不再分配新对象，堆大小不会触碰触发线，GC 也不会频繁执行。初版 `loadgen` 之所以引发高频 GC 与限流，是因为**高常驻存活内存**与**高每秒分配速率**同时叠加：

- **常驻内存垫高存活基数**：初版 `http.Transport` 为每条连接配置了 `64 + 64 = 128 KiB` 的读写缓冲，`1.75 万` 条活跃连接仅缓冲区就占去约 `2.2 GiB`，再加上全量请求结果以 `map[string]any` 保存在内存切片中，存活堆逼近容器内存上限，留给新分配的缓冲空间被大幅压缩。
- **收发流热路径高速制造短命对象**：发包侧每秒 3,000 次重新拼接 `8 KB ~ 128 KB` 请求 JSON；收流侧每秒处理 `76.8 万` 帧 SSE，逐行通过 `scanner.Text()` 分配新 `string`。极高的分配速率在几秒内就会撞穿 `Heap Goal`，而每次 GC 又必须扫描数百万个在途连接与统计对象指针。当后台并发标记速度赶不上分配速度时，Go 运行时触发 **Mark Assist（标记辅助）**，强行借调业务发压协程参与垃圾扫描，直接打满容器 CPU 配额并触发 CFS 限流。

定位清楚这一机制后，我们从请求构造、连接与扫描缓冲、发压调度三个层面进行了改造。

### 3.2 请求体模板池化与定长前缀覆写

同一轮压测中，成千上万个请求的模型名、`stream` 参数以及数千字节的 Prompt 正文完全一致，唯一变化的是写在 Prompt 最开头的唯一请求编号（如 `99:0:1:`）。

为此，我们在 `loadgen/protocol.go` 中设计了定长模板复用机制：程序启动时预先序列化好一份完整的 JSON 字节切片 `proto`，记录 `"content":"` 后首个正文字符的偏移下标 `promptOffset`，并在正文起始处划出固定的 **64 字节前缀区**（`promptPrefixBytes = 64`）。每次发请求时从 `sync.Pool` 取出同尺寸缓冲区 `p.buf`，先用模板将这 64 字节恢复为原始底字，再通过栈上固定数组拼出当前编号并原地覆写到起始位置。无论请求编号是几位数，整块 JSON 的总字节长度始终不变，请求体构造阶段的堆内存分配降为 **`0 B/op`**：

![请求体模板池化与 64 字节前缀区原地覆写示意图](/images/posts/ai-gateway-sse-benchmark-harness/04-loadgen-body-pool.svg)

*图 4：请求体构造优化前后对比。优化后通过 `sync.Pool` 循环复用固定长度字节数组，仅原地改写 64 字节前缀区。*

```go
// loadgen/protocol.go：复用完整 JSON 模板，原地覆写 64 字节前缀区
func (t *bodyTemplate) acquire(seed int64, shardIndex int, id int64) *pooledPayload {
	p := t.pool.Get().(*pooledPayload)

	// 先将 64 字节前缀区恢复为模板底字，确保不同长度 id 覆写后总字节数恒定
	restore := min(promptPrefixBytes, t.promptLen) // promptPrefixBytes = 64
	dst := p.buf[t.promptOffset : t.promptOffset+restore]
	copy(dst, t.proto[t.promptOffset:t.promptOffset+restore])

	// 使用栈上数组拼接 "seed:shard:id:"，避免堆分配
	var scratch [promptPrefixBytes]byte
	hdr := strconv.AppendInt(scratch[:0], seed, 10)
	hdr = append(hdr, ':')
	hdr = strconv.AppendInt(hdr, int64(shardIndex), 10)
	hdr = append(hdr, ':')
	hdr = strconv.AppendInt(hdr, id, 10)
	hdr = append(hdr, ':')
	copy(dst, hdr)

	p.reader.Reset(p.buf)
	return p
}
```

### 3.3 连接读写缓冲收紧与 SSE 字节切片扫描

针对常驻内存与收流分配问题，我们做了三项调整：

1. **收紧单连接读写缓冲**：SSE 单帧报文通常只有两三百字节，将 `http.Transport` 的 `ReadBufferSize` 与 `WriteBufferSize` 从 `64 + 64 KiB` 下调至 `8 + 8 = 16 KiB` 后，`1.75 万` 条并发连接直接节省约 `1.9 GiB` 常驻内存。
2. **结果记录流式落盘**：去掉全窗口 `map[string]any` 内存切片，改为紧凑结构体实时汇总并将明细流式写入 `requests.jsonl`。
3. **扫描层 `[]byte` 池化切帧**：在 `parseSSEBytes` 中通过 `sync.Pool` 复用 `4 KiB` 扫描缓冲，直接使用 `scanner.Bytes()` 返回的底层字节视图切出 `data:` 负载并传入校验回调，省去逐行 `string` 拷贝，使 SSE 扫描层堆分配下降 `62%`。若偶遇超大帧导致缓冲区发生过扩容（`cap(buf) != 4096`），则在请求结束时直接丢弃不归还池中，防止异常大缓冲长期驻留。同时，回调层依然保留强类型结构体的 `json.Unmarshal` 校验，确保网关截断或改写任意中间帧时都能被准确捕获。

### 3.4 追赶突发抑制与多机分片错峰

在开环压测中，还有一类不会体现在丢包计数里的隐蔽失真——**追赶微突发（Catch-up Burst）**。以单分片 `600 RPS`（计划每 `1.67 ms` 发送 1 个请求）为例，如果发压协程因偶发 GC 暂停了 `80 ms`，由于尚未达到 `100 ms` 的超时丢弃阈值，汇总统计仍会显示 `dropped = 0`；但在协程恢复运行的瞬间，积压的 **48 个已过点请求**会在几微秒内连续发出，在网关入口人为制造一波流量尖峰，导致测出的 `TTFT P99` 虚高。此外，多台发压机并发冲刺高吞吐时，若各节点在同一毫秒对齐起跑，也会形成周期性的多机同步脉冲。

为此，我们在 `loadgen/runner.go` 与离线校验脚本中补齐了调度与验收控制：

- **常驻协程池与单定时器复用**：按稳态并发上限预先拉起常驻 Worker 协程池，主节拍器仅维护单个 `time.Timer`（通过 `Reset` 复用）向无缓冲通道非阻塞派发任务；
- **多分片相位错峰**：多机协同发压时统一对齐启动时间戳 `START_AT_UNIX_MS`。恒定速率模式下将第 `i` 个分片的首包静态推迟 `i / (share * shardCount)` 秒（均匀错开 `1/N` 个发包周期）；泊松到达模式下通过 `SplitMix64` 将分片编号混入随机种子，使多机流量自然交织；
- **滑窗突发度校验**：跑后除了要求单轮最大调度滞后 `lag_ms_max ≤ 25 ms`，还会扫描 `requests.jsonl` 的实际发送时间戳，校验任意 `1 ms / 10 ms` 滑动窗口内的最大请求数是否符合开环理论分布，一旦检测到微突发即判定该轮数据无效。

![消除追赶微突发与多机分片齐射的设计对比](/images/posts/ai-gateway-sse-benchmark-harness/05-loadgen-catchup-burst.svg)

*图 5：追赶微突发成因与多机分片相位错峰、滑窗突发校验机制。*

完成上述改造后，单分片压测 `3,000 RPS` 的内存峰值由 `7.15 GiB` 降至 **`~300 MiB`（下降 95.8%）**，容器 CFS 限流与超时丢弃均降为 `0`；扩展至 6 分片直连 `8,000 RPS`（累计 48 万请求）时，全局发压滞后 `lag P99` 仅为 **`0.52 ms`**，GC CPU 占比压至 `0.45%`：

![发压端 loadgen 改造前后集群高压实测与热路径微基准对比](/images/posts/ai-gateway-sse-benchmark-harness/06-loadgen-before-after.png)

*图 6：发压端 `loadgen` 改造前后对比。左图（a）为集群高压实测指标对比；右图（b）为四项核心热路径微基准的单次 CPU 耗时与堆内存分配量对比。*

## 四、模拟上游 mock-llm 零分配与时序对齐改造

在双节点 `8,000 RPS` 直连规模下，模拟上游 `mock-llm` 需要同时维持约 `4.24 万` 条活跃长连接，每秒定时写出 **`204.8 万` 帧** SSE 数据。为避免靶机自身产生 GC 毛刺或发帧时间漂移，我们利用模拟服务“无需执行真实推理计算、帧内容与发帧时刻在请求入口即可确定”的特点，对入向解析与出向流式回放做了针对性优化。

### 4.1 入向请求原地字节扫描解析

在 `mock-llm` 的业务逻辑中，解析客户端或网关发来的请求体只需要提取三项信息：`Model` 名称、`Stream` 布尔标志，以及所有消息正文解码后的总字节数 `PromptBytes`（仅用于按 `PromptBytes / 4` 生成返回尾帧中的 `usage.prompt_tokens`），并不需要保存或使用 Prompt 文本内容本身。

如果直接使用标准库 `json.Unmarshal` 反序列化到包含 `Content string` 的结构体，在 `128 KB` 长上下文请求下，标准库必须在堆上分配新内存并将整段文本反转义拷贝为不可变的 Go `string`，业务层调用一次 `len()` 后整块内存便成为垃圾。叠加读取缓冲扩容，单次请求会产生 `775 KiB` 堆分配、耗时 `931.9 µs`。

我们在 `mock-llm/chat_json.go` 中实现了原地字节扫描器 `parseChatBytes`：从 `sync.Pool` 借用缓冲区读入请求体后，仅用一个整数下标 `i` 单趟扫描原字节切片：

- 解析 `"model"` 字段时，通过 `switch string(raw)` 匹配并返回编译期常量字符串（利用 Go 编译器对 `switch string([]byte)` 的免分配优化）；
- 遇到无关字段时，调用 `skipJSONValue` 校验括号与引号闭合后直接跳过；
- 扫描 `"content"` 字符串时，在校验 UTF-8 编码合法性的同时直接通过下标相减累加字节长度；遇到 `\n`、`\u4e2d` 等 JSON 转义序列时，按协议规则直接累加解码后的字节数（如 `\n` 计 `+1`、`\u4e2d` 计 `+3`），无需拼接反转义字符串。

![标准库反序列化与 parseChatBytes 原地滑指针零分配解析对比](/images/posts/ai-gateway-sse-benchmark-harness/07-mock-llm-parse-chat.svg)

*图 7：`mock-llm` 入向 JSON 解析优化对比。128 KB 请求单次解析耗时由 931.9 µs 降至 103.6 µs（提速 9.0 倍），堆内存分配由 775 KiB 降至 0 B/op。*

```go
// mock-llm/chat_json.go：原地扫描校验 JSON 字符串并精确累计解码后字节数（0 B/op）
func scanJSONStringDecodedLen(b []byte, i int, countBytes bool) (int, int, error) {
	i++ // 跳过起始双引号 '"'
	decoded, segStart := 0, i
	for i < len(b) {
		c := b[i]
		if c == '"' {
			if !utf8.Valid(b[segStart:i]) {
				return 0, 0, errInvalidJSON
			}
			if countBytes {
				decoded += i - segStart
			}
			return decoded, i + 1, nil
		}
		if c == '\\' {
			if !utf8.Valid(b[segStart:i]) {
				return 0, 0, errInvalidJSON
			}
			if countBytes {
				decoded += i - segStart
			}
			next, escBytes, err := scanJSONEscape(b, i)
			if err != nil {
				return 0, 0, err
			}
			if countBytes {
				decoded += escBytes
			}
			i, segStart = next, next
			continue
		}
		if c < 0x20 {
			return 0, 0, errInvalidJSON
		}
		i++
	}
	return 0, 0, errInvalidJSON
}
```

### 4.2 出向连续内存复用与绝对时刻定时发帧

在出向 SSE 回放链路上，早期实现存在两处开销与精度问题：一是在 255 次发帧循环内逐帧拼接 JSON 并调用 `time.NewTimer(20ms)`，每秒两百多万次对象分配容易引起 GC 抖动；二是采用相对睡眠 `Sleep(20ms)`，每次写网卡与 `Flush` 消耗的零点几毫秒会逐帧正向累加，导致整条流越往后越慢。

由于模拟流中间 255 个增量内容帧的报文完全相同，我们在 `mock-llm/stream.go` 中改为从 `sync.Pool` 获取一块约 `1 KiB` 的连续字节切片，在流开始时一次性顺序拼入三段内容：`[role 帧 | 1 份标准 content 帧 | finish + usage + DONE]`，并记录三个分界下标 `roleEnd`、`initialEnd` 与 `tailEnd`。在发帧阶段：

- 以请求进入时刻 `origin := time.Now()` 作为整条流唯一的时间基准点，全程只按需创建 1 个 `time.Timer` 并通过 `Reset` 复用；
- 第 `i` 个内容帧严格对齐绝对截止时刻 `origin + TTFT + i * Interval`，自动扣除前序系统调用耗时，消除累积漂移；
- 循环体内 255 次发送只是反复写出同一段只读切片 `slab[roleEnd:initialEnd]`，无需任何新分配，也不必在内存中展开 256 份重复数据。

![mock-llm 出向单块连续内存预拼装与绝对时刻发帧机制](/images/posts/ai-gateway-sse-benchmark-harness/08-mock-llm-slab-and-tick.svg)

*图 8：`mock-llm` 出向改造示意图。通过单块连续字节切片复用单份内容帧，并锚定流起点 `origin` 推进发帧时刻。*

### 4.3 首包响应头对齐与异常断流注入

除了吞吐与定时精度，模拟上游还需要保证协议时序和异常行为与真实推理引擎（如 vLLM）一致：

- **首包 `HTTP 200` 响应头时序对齐**：真实推理引擎需要等 Prefill 计算完成产出首个 Token 时，才连同 HTTP 响应头一并返回。早期版本在收到请求的第 `0 ms` 就提前刷出 `200 OK` 响应头、随后再睡眠 `200 ms` 发送首帧数据，这不仅会导致客户端首字节计时失真，还会使网关层的首包超时与失败重试逻辑失效。改造后统一等到 `origin + TTFT` 到期时，再调用 `w.WriteHeader(http.StatusOK)` 并将 `role` 帧与第 1 帧正文（`slab[:initialEnd]`）合并为单次 `Write + Flush` 发出；流末三帧（`slab[initialEnd:tailEnd]`）同样合并刷出，每条流减少 4 次系统调用。
- **裸 TCP 连接掐断模拟真实崩溃**：在验证网关的连接池回收与熔断器逻辑时，如果模拟上游在发出一半帧后直接从 HTTP Handler 返回，Go `net/http` 框架会自动补发 HTTP chunked 终止块 `0\r\n\r\n`，网关会将其视为正常读完的流。为此，故障注入路径改为通过 `http.NewResponseController(w).Hijack()` 直接接管底层裸 TCP 连接并调用 `Close()`，跳过终止块，真实复现上游进程崩溃引发的 `UnexpectedEOF` 半途断流。

```go
// mock-llm/stream.go：TTFT 到期合并写出首包，中间帧锚定绝对时刻循环写出同一切片
origin := time.Now()
var timer *time.Timer
if err := waitUntil(ctx, &timer, origin.Add(profile.TTFT)); err != nil {
	return err
}
w.WriteHeader(http.StatusOK)
if err := writeRaw(w, flusher, slab[:initialEnd]); err != nil {
	return err
}

contentFrame := slab[roleEnd:initialEnd]
for i := 1; i < profile.Events; i++ {
	frameDeadline := origin.Add(profile.TTFT + time.Duration(i)*profile.Interval)
	if err := waitUntil(ctx, &timer, frameDeadline); err != nil {
		return err
	}
	if err := writeRaw(w, flusher, contentFrame); err != nil {
		return err
	}
}
return writeRaw(w, flusher, slab[initialEnd:tailEnd])
```

在预热后的稳态微基准测试中（关闭等待时间、写入模拟 Writer），`mock-llm` 的请求解析、SSE 写出与完整 Handler 等六项核心路径均达到 **`0 B/op` 零堆分配**，`8 KB` 与 `128 KB` 全链路 Handler CPU 耗时分别缩短至改造前的 `1/7.0` 与 `1/8.6`：

![上游靶机 mock-llm 改造前后 CPU 耗时与堆内存分配对比](/images/posts/ai-gateway-sse-benchmark-harness/09-mock-llm-zero-alloc.png)

*图 9：`mock-llm` 六类核心路径改造前后的单次 CPU 耗时（左轴对数坐标，µs/op）与单次堆分配量（右轴，KiB/op）对比。*

## 五、全链路可观测与实验数据校验机制

压测工具自身稳定后，实验结果仍可能受到底层虚拟化环境波动、配置未生效或采样窗口错位的影响。为此，我们将全链路监控与自动化校验脚本整合进了标准压测流程。

### 5.1 统一监控看板与底层调度干扰隔离

我们将四组件的运行指标汇总到同一套 Grafana 监控看板（共 10 个专题栏、94 个面板），按排障路径覆盖四个层级：

1. **业务与 AI 流量层**：请求吞吐、并发在途连接数（`llm_active_connections`）、输入/输出 Token 速率，以及按响应来源（`response_source`）区分的网关自拒、上游超时与模型报错；
2. **网关内部耗时层**：串联请求总耗时、模型响应耗时、TTFT、各插件分阶段耗时（`plugin + phase`）与外部依赖耗时（`tokenizer`）；
3. **宿主机与容器配额层**：宿主机虚拟化 `CPU steal`、`softnet` 软中断丢包、TCP 队列溢出，以及各容器的实耗核数与 **CFS 限流周期占比 / 限流时长**；
4. **压测双端运行时自检层**：实时采集 `mock-llm` 首帧调度延迟超过 `20 ms` 的秒级计数，以及双端通过 Go `runtime/metrics` 导出的协程调度等待 P95、GC STW 暂停 P99 与 Heap Goal。

看板计算分位数时统一先聚合各副本原始 `_bucket` 再执行 `histogram_quantile`，避免分位数二次平均失真；缺测时段统一显示无数据而不补零。

依靠宿主机与容器两层指标的同屏对照，我们在压测环境校准阶段排除了两类典型的底层调度干扰：一类是某台宿主机在容器零限流、整机利用率不足 45% 时出现峰值 `15.7%` 的虚拟化层 `%steal`（随后我们将宿主机持续 `CPU steal ≤ 0.1C` 设为压测节点准入条件）；另一类是 APISIX 默认按宿主机 32 核拉起 32 个 Worker 进程，在 `4C` 容器配额下跨核并发瞬间耗尽单周期 `400 ms` 时间预算引发高频 CFS 限流。这两类底层调度机制的内核源码分析与排查方法，可参考此前整理的专文 [Linux 容器的 CFS CPU 限流](/blog/linux-cfs-cpu-throttling/)。

### 5.2 开压前探路校验与同窗交替对照

在多轮迭代优化过程中，我们还针对两类容易误导结论的实验盲区制定了自动化校验规程（封装于编排框架 `deploy/bench.py`）：

- **盲区一：客户端返回 `HTTP 200`，但内部静默走入兜底分支**。例如网关传给分词服务的模型标识带有平台实例前缀时，旧分词服务匹配不到原生词表并不会报错，而是静默回退到极快的 `tiktoken ÷ 1.5` 估算逻辑。此时客户端依然能收到完整的 256 帧响应，单纯校验客户端状态码会将“回退路径的高吞吐”误认为原生词表性能。
- **盲区二：跨时段顺序压测受到环境背景漂移干扰**。在云集群中，宿主机邻居负载存在阶段性起伏。我们曾连续背靠背运行 13 轮完全相同的代码与负载，`Gap P99` 出现了 `40 ms` 以上的自然台阶式变化。如果采用“先跑 3 轮旧版本 `AAA`、隔段时间再跑 3 轮新版本 `BBB`”的顺序对比，很容易把环境空闲误判为代码优化收益。

![开压前 50ms 探路校验与同一时间窗 A/B 交替反转验证示意图](/images/posts/ai-gateway-sse-benchmark-harness/10-canary-and-aba.svg)

*图 10：实验防失真机制。左图为利用隔离环境零背景流量窗口执行的三重探路校验；右图为 250 RPS 下连续 18 分钟内新旧版本往返切换 6 轮的 `Gap P99` 实测轨迹。*

对应的工程措施包括三部分：

1. **开压前 50 ms 因果探路校验（Canary）**：每轮正式发压前先执行 16 项环境预检（核对节点隔离、容器配额与代码补丁哈希）；随后利用隔离集群开压前**背景业务流量严格为 0** 的条件，发送 **1 条**固定输入的探路请求，必须同时满足三项校验才允许启动压测：
   - 响应体收满 `256` 帧与 `[DONE]`，且响应头 `X-Prompt-Token-Count` 精确落在目标原生词表真值（如 Qwen3 原生词表为 `1004`，若出现回退估算值 `667` 则立即中止报错）；
   - APISIX Prometheus 指标中 `dependency_latency_count{dependency="tokenizer"}` 差值精确 `+1`；
   - 分词服务指标中 `tokenizer_engine_hits_total{engine="fast_bpe"}` 差值精确 `+1`。

```python
# deploy/benchlib/canary.py：开压前发送单条探路请求，校验响应真值与双端内部计数器精确 +1
ap_before = sum_dep_count(scrape_apisix_metrics(ns, gw_pods), dependency="tokenizer")
tk_before = extract_tokenizer_engine_hits(scrape_tokenizer_metrics(tok_ns, tok_pods))

headers, body = send_single_canary_request(...)
sse_stats = parse_sse_stream_stats(body)

assert sse_stats["content_events"] == 256 and sse_stats["has_done"] is True
assert expected_min <= int(headers["x-prompt-token-count"]) <= expected_max

ap_after = sum_dep_count(scrape_apisix_metrics(ns, gw_pods), dependency="tokenizer")
tk_after = extract_tokenizer_engine_hits(scrape_tokenizer_metrics(tok_ns, tok_pods))
assert (ap_after - ap_before) >= 1 and (tk_after[expected_engine] - tk_before[expected_engine]) >= 1
```

2. **跑后稳态窗口截取与三态自动裁决**：每轮压测包含充足预热（`15 s`，接近单流时长的 3 倍），跑后脚本仅截取动态平衡期的中间稳态窗口，自动核验 Pod 零重启、发压零丢弃、`lag_ms_max ≤ 25 ms`、滑窗无微突发、双侧 cgroup 采样窗口对齐及宿主机 `CPU steal ≤ 0.1C`，输出 `PASS`（有效达标）、`SLO_BREACH`（环境干净的真实容量上界）或 `INVALID`（环境污染作废）。
3. **同窗交错 A/B/A 对照与探针隔离**：由于采集火焰图本身会引入额外开销，剖析诊断轮（Profile Run）与容量验收轮（Clean Run）严格分开执行；评估关键单变量优化时，在同一 15~20 分钟时间窗内按 `旧版本 A → 新版本 B → 旧版本 A → 新版本 B` 交替往返运行 6 轮，只有每次切到 B 均达标、切回 A 均复现退化，才确认该项优化的真实收益。

## 六、小结

通过本阶段的体系建设与双端改造，我们为后续网关性能优化打下了稳定的度量基础：

- **压测双端零抖动**：发压端 `loadgen` 在 `3,000 RPS` 单分片高压下内存由 `7.15 GiB` 降至 `~300 MiB`，较 `k6` 节省 `80%` 内存与 `43%` 以上 CPU，6 分片直连 `8,000 RPS` 下发压调度滞后 `lag P99` 仅 `0.52 ms`；模拟上游 `mock-llm` 核心热路径实现稳态 `0 B/op` 零堆分配，跨三日全量压测期间首帧调度延迟超 `20 ms` 次数恒为 `0`。
- **实验数据可重复、可验真**：在后续归档的 **457 轮**单实例受控实验（累计 **561.3 万**条全流校验请求）与 **49 组**多机集群实验中，跑前探路与跑后门禁实时拦截并作废了 **60 轮**受环境波动或窗口偏移污染的无效实验，保证了所有容量归因数据的干净可靠。

这套探路校验刚投入使用时，对准现网默认配置发出的第 1 条请求就触发了拦截：响应头返回的 Token 数是 `667` 而非 Qwen3 原生词表的 `1004`。顺着这一异常排查并修复词表匹配缺陷后，原本在回退估算路径下能跑到 `120 RPS` 的网关链路，单实例达标容量反而骤降到了 **`30 RPS`**。

下一篇我们将围绕这一现象展开，深入剖析原有 Go 分词服务在 `31 RPS` 临界点发生 GC 雪崩的源码根因，以及如何通过独立 Rust 原生分词微服务将单请求耗时从百毫秒级压降至 `1.22 ms`、恢复 100% 原生词表精度。
