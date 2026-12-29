---
title: AI 网关流式性能优化实践（三）：APISIX 流式数据面火焰图剖析与优化
description: 针对 OpenResty 单线程事件循环模型建立三层旁路采样与红蓝差分火焰图体系，系统拆解 APISIX 流式热路径减负、三项实测劣化的反例、生产上线前的正确性加固以及容器进程调度收敛过程。
pubDate: 2026-12-26T22:00:00+08:00
category: ai-infra
tags:
  - AI Gateway
  - APISIX
  - OpenResty
  - LuaJIT
  - 火焰图
  - 性能优化
draft: false
---

> 本文是「AI 网关流式性能优化实践」系列的第 3 篇。前两篇分别介绍了 [高并发 SSE 压测体系建设](/blog/ai-gateway-sse-benchmark-harness/) 与 [分词服务 GC 瓶颈分析与 Rust 重构](/blog/ai-gateway-tokenizer-go-gc-to-rust/)。当外部分词开销被压平后，系统的主导瓶颈完全回到 APISIX 网关自身的 4 核流式数据面；本文将介绍从性能剖析、热路径改造、反例复盘到生产边界加固的完整过程。

在上一篇将外部分词服务替换为独立 Rust 微服务后，常规 `8 KB` 对话请求在分词容器侧的核耗降至 `1.22 ms/req`，与零计算 HTTP 空桩拉平。此时全链路在 `4C arm64` 网关配置下的稳态达标上限停在了 **`180 RPS`**（`3.56C`），继续加压便会出现流式帧间卡顿（`Gap P99` 超出 `120 ms` 红线）。

进入 APISIX / OpenResty 内部做性能优化，面临两项与常规多线程服务不同的技术难点：第一，OpenResty 采用单线程事件循环与非抢占式 Lua 协程模型，传统的单一 CPU 火焰图既看不见网络 I/O 等待（Off-CPU），又容易因进业务容器跑 `perf` 而偷占网关自身的 `4C` 配额；第二，每条流式连接包含 `256` 个 SSE 数据块，任何微小的单帧同步计算或内存分配都会在 `body_filter` 阶段被放大 256 倍，而若干看似符合常规“批处理减负”直觉的改动在单线程流式代理中反而会恶化尾延迟。

本文将按照剖析方法论、四大热路径改造与差分验真、反直觉劣化方案与生产边界加固、以及容器 Worker 数收敛与容量归因的顺序逐层展开。

## 一、OpenResty 单线程事件循环与三层性能剖析体系

### 1.1 单线程协程调度：On-CPU 计算与 Off-CPU 等待的差异

APISIX 基于 OpenResty（Nginx + LuaJIT）构建，每个 Nginx Worker 进程由**单个操作系统线程驱动的 `epoll` 事件循环与独立 LuaJIT 虚拟机**组成。在 `250 RPS × 5.3 s` 流长下，网关容器内同时驻留 `1,300 ~ 1,400` 条活跃长连接，平均每个单线程 Worker 同时托管约 **`350` 个协作式非抢占 Lua 协程**。

![APISIX 单线程事件循环、协程切换时序与三层互补性能剖析矩阵](/images/posts/ai-gateway-apisix-streaming-flamegraph/01-apisix-eventloop-and-profiling.svg)

*图 1：APISIX Master-Worker 单线程事件循环模型、非阻塞网络 I/O 与同步计算 / CFS 冻结的时序对比，以及 L1/L2/L3 三层旁路剖析体系。*

在这一执行模型下，网关内部耗时呈现两类截然不同的物理表现：

| 耗时形态 | 运行时机制 | 对同 Worker 其余 ~350 条并发流的影响 | CPU 火焰图表现与定位方式 |
| --- | --- | --- | --- |
| **非阻塞网络 I/O（Off-CPU 挂起）** | 协程通过 `cosocket` 访问 Tokenizer、Redis 或等待上游流；套接字未就绪时立即注册 `epoll` 并主动 `yield` 让出线程 | **无队头阻塞**：挂起协程占 `0%` CPU，Worker 立即切去转发其余就绪流的 SSE 数据块 | **在 CPU 火焰图上采样宽度为 0%（完全不可见）**，需依靠 L1 阶段墙钟直方图捕获 |
| **同步计算与配额冻结（On-CPU / 调度停顿）** | 协程执行不可 `yield` 的同步计算（如 PCRE 正则、逐帧 `cjson.decode`）、触发增量 GC，或容器遭遇 CFS 周期限流 | **全局队头阻塞**：单线程事件循环停转，同核挂载的数百条流同步卡顿，直接拉高 `Gap P99` | 同步计算在 L2 Lua / L3 C 火焰图呈宽顶热点；配额冻结通过 L1 cgroup `nr_throttled` 捕获 |

这一机制解释了流式网关中两个常见现象：外部服务即使慢到几十毫秒，只要走非阻塞 `cosocket`，在网关 CPU 火焰图上也完全看不到栈宽；反过来，单帧不到 1 毫秒的纯 CPU 正则或 JSON 反序列化，乘以每秒数万帧后就会占满事件循环，让几百条在途流同时产生吐字顿挫。

### 1.2 三层无盲区旁路采样架构

为了在不污染容量测量结果的前提下看清 Lua 行级代码、底层 C 动态库与内核软中断，我们将**容量验收轮（Clean Run）与剖析诊断轮（Profile Run）严格分离**，并在诊断轮构建了 `L1 ~ L3` 三层旁路采集手段（见图 1 下栏）：

1. **L1 墙钟与调度累加器快照（零运行时开销，定位 Off-CPU 与限流）**：利用 Prometheus 阶段耗时直方图、Redis `INFO commandstats` 与容器 cgroup `cpu.stat` 均为单调递增累加器的特性，仅在 40 秒稳态窗口的起止时刻各抓一次快照做差值，零采样扰动核算单请求核耗 `ms/req` 与 CFS 限流次数。
2. **L2 LuaJIT 虚拟机栈采样（定位 Lua 行级热点与 NYI 编译退化）**：Linux `perf` 只能看到 LuaJIT 解释器字节码分发函数（如 `lj_BC_*`）或无 ELF 符号的 JIT 动态机器码地址，无法还原 `.lua` 文件名与行号。我们通过仅监听容器本地回环口 `127.0.0.1` 的 Control API 按需触发内置 `jit.p`（`2 ms` 间隔栈采样）与 `jit.v`（追踪触发 **NYI**——Not Yet Implemented，即 LuaJIT 无法编译为机器码、被迫打回解释器执行的原语），平时不挂载任何请求阶段钩子，空闲开销为 `0`。
3. **L3 同节点独立容器 `perf`（定位 C 库、分配器与内核软中断）**：如果直接 `kubectl exec` 进入网关容器执行 `perf record`，采样进程写盘与栈回溯消耗的 `0.3 ~ 0.8C` CPU 会记在网关自身的 `4C` cgroup 配额账上，人为制造额外 CFS 限流。为此，编排脚本在同节点按需拉起一个拥有独立 `1C` cgroup 且开启 `hostPID: true` 的临时诊断容器，通过 `/proc/<pid>/root` 跨命名空间读取符号表对目标 Nginx Worker 采样，**零抢占被测网关的 CPU 配额**，向下穿透 `libpcre2`、`lua-cjson`、LuaJIT 分配器（`lj_str_new` / `lj_tab_new`）及内核 `softirq`。

### 1.3 120 RPS 基线火焰图与红蓝差分验真规程

在接入 Rust 分词服务后，我们固定在 `120 RPS` **未饱和稳态锚点**（零排队、零 CFS 限流）采集了 40 秒的 APISIX 基线 L2 Lua CPU 火焰图：

![120 RPS 未饱和稳态锚点下的 APISIX 基线 L2 Lua CPU 火焰图](/images/posts/ai-gateway-apisix-streaming-flamegraph/02-flamegraph-baseline-l2-lua.png)

*图 2：120 RPS 稳态锚点下的 APISIX 基线 L2 Lua CPU 火焰图（8 KB 中英混排、Rust 原生词表、10 插件全开；[点击打开交互式 SVG 原图](/images/posts/ai-gateway-apisix-streaming-flamegraph/02-flamegraph-baseline-l2-lua.svg)）。*

按采样占比排序，流式数据面的五项主要 On-CPU 开销分别为：

1. **上游 Chunked 响应读取**（`resty/http.lua:455/474/483`，占 `26.3%`）：每读取一个 HTTP chunk 涉及三次 `cosocket` 读取调用；
2. **下游流式同步刷盘**（`apisix/plugin.lua:1428`，占 `16.7%`）：每转发一帧执行 `ngx.flush(true)`；
3. **流式逐帧全量 JSON 反序列化**（`openai-base.lua:249`，占 `7.1%`）：每条流 256 帧无条件调用 `cjson.decode`；
4. **SSE 帧 PCRE 正则切分与双拆**（`sse.lua` + `ngx/re.lua`，占 `6.0%`）：高频跨 FFI 正则切分与 NYI `string.match`；
5. **阶段计时逐帧建表与日志空跑**（`phase_latency.lua:81` 等，占 `6.3%`）：每数据块新建计时表及未开启响应体采集时的日志函数空转。

在验证后续代码优化时，如果直接并排对比优化前后的两张普通火焰图，很容易产生误判：单张火焰图的总宽度恒被归一化为 `100%`，砍掉某处热点后，其余未改动函数的相对宽度会被动膨胀，而被彻底消除的调用栈则会直接从图上消失。因此，以下每项数据面改动统一采用 **红蓝差分火焰图** 规程验真：

- **固定恒定吞吐工作量**：统一在 `120 RPS × 40 s`（共 4,800 条完整流）未饱和窗口采样并关闭总量归一化，使栈采样差值与单请求真实 CPU 增减严格成正比；
- **行号平移与 JIT 符号对齐**：修改源码插入新行会导致下游函数行号偏移，差分前通过映射规则将平移后的外层函数对齐到同一逻辑名，并将 L3 每次重启变化的 `[perf-<pid>.map]` 统一归并为 `[luajit-jit-trace]`，消除伪差分噪声；
- **锁定优化前基线宽度**（`difffolded.pl post pre | flamegraph.pl --negate`）：以优化前栈宽为横轴基准，被 100% 消除的旧热点依然保留原宽度并呈**深蓝色**，若别处引入新开销则呈**红色**，未变化部分呈**白色**。

## 二、流式数据面四大热路径优化与差分验真

### 2.1 容量度量口径：未饱和单请求核耗与配额饱和假象

在逐项拆解代码优化前，需要先明确单请求 CPU 核耗 $c$（单位：`ms/req`）的测量边界。当网关 CPU 是主导瓶颈时，容器最大达标吞吐满足容量预算关系：

$$
\mathrm{RPS}_{\max} \approx \frac{1000 \times C \times U}{c}
$$

其中 $C = 4$ 为容器配额核数（每秒提供 `4,000 ms` CPU 时间）；$U$ 为满足尾延迟 SLO 时可用的最大配额利用率（4 Worker 配置在 `3.4 ~ 3.6C` 附近触及 `Gap P99 ≤ 120 ms` 红线，对应 $U \approx 0.88$，即每秒可用预算约 `3,520 ms`）；$c = 1000 \times \text{平均实耗核数} / \text{实际发送 RPS}$ 为单请求核耗。

需要特别避开的是**配额饱和区的记账假象**。下表展示了同一份代码（6 Worker 配置）在不同到达率下的实测折算核耗：

| 请求到达率 | 容器平均实耗 CPU | 每轮 CFS 限流次数 | 实测折算核耗（`ms/req`） | 算术上界 $4000 / \text{RPS}$ |
| ---: | ---: | ---: | ---: | ---: |
| `120 RPS` | `2.37C` | `0` | **`19.72`** | — |
| `180 RPS` | `3.56C` | `9` | **`19.75`** | — |
| `210 RPS` | `4.00C` | `394` | `19.03` | `19.05` |
| `230 RPS` | `4.01C` | `399` | `17.42` | `17.39` |
| `253 RPS` | `4.00C` | `403` | `15.81` | `15.81` |

可以看到，在未饱和的 `120 ~ 180 RPS` 区间，真实单请求核耗稳定在 `19.72 ~ 19.75 ms/req`；而一旦越过 `210 RPS` 顶满 `4.00C` 配额墙，容器每秒最多只能拿到 `4,000 ms` 配额，折算值随 RPS 升高从 `19.03` 一路“下降”到 `15.81`，实质只是 $4000 / \text{RPS}$ 的算术恒等式，代码效率并未变快。因此，**所有跨版本的单请求核耗对比必须固定在未饱和、无持续限流的同一负载档位（`@120` 与 `@180 RPS`）读取**。

### 2.2 框架层减负：全局规则请求级缓存与空阶段短路

在进入具体 AI 插件前，APISIX 通用插件调度框架（`apisix/plugin.lua`）在每条流的 `256` 次 `body_filter` 回调中存在两处高频重复开销：一是每收到一个数据块都要重新遍历过滤全局规则（并通过 `config_util.iterate_values` 调用 `setmetatable` 创建临时迭代表）；二是路由挂载的 10 个插件中绝大多数（如 `jwt-auth`、分词、配额预扣、选模）仅在 `access` 阶段工作，并未定义 `body_filter` 钩子，框架仍逐帧空扫整条插件链。

利用“同一条流式连接在生命周期内插件集合恒定”的条件，我们将全局规则过滤结果缓存在请求上下文 `api_ctx` 中（改用内联 `while` 循环消除 `setmetatable`），并对首次扫描确认无回调函数的阶段记录空链短路标记；同时为早期 `sse.lua` 中的 `ngx.re.split` 补齐 `"jo"` 正则编译缓存选项与 `\r` 快速路径判断。

该步落地后，L2 采样中 `body_filter_by_lua` 占比从 `24.72%` 降至 **`9.73%`（`-60.7%`）**；同为 `w=4` 配置下，`@180 RPS` 单请求核耗从 `19.77` 降至 **`17.72 ms/req`（`-10.4%`）**，按容量模型折算上限从 `178` 升至 `199 RPS`，实测 `200 RPS` 稳态达标（`3.42C`，`Gap P99 = 83.4 ms`）。

### 2.3 SSE 解析重构：消除二次重拆、PCRE 正则与 LuaJIT NYI

接下来定位 `apisix/plugins/ai-drivers/sse.lua`。由于底层 TCP `cosocket` 每次读取的网络数据块（`chunk`）与 SSE 事件边界（`"\n\n"`）并不对齐，该模块由外层增量缓冲器 `_M.new_decoder()` 与内层帧解析器 `_M.decode()` 配合工作。对比优化前后的源码实现（图 3 左半部分为数据流示意）：

![APISIX 流式数据面 SSE 纯字节解析与按需 JSON 解码优化前后对比](/images/posts/ai-gateway-apisix-streaming-flamegraph/03-sse-and-json-opt.svg)

*图 3：流式数据面两项核心热路径（SSE 切帧解析与中间帧按需跳过 JSON 反序列化）的优化前后流程对比。*

```lua
-- ==================== 优化前（apisix/plugins/ai-drivers/sse.lua） ====================
function _M.new_decoder()
    local fragments, size, tail = {}, 0, ""
    return function(chunk)
        chunk = tail .. chunk; tail = ""
        -- 问题 1：常态流不含 \r，仍每块执行两次 NYI 全串正则替换
        chunk = chunk:gsub("\r\n", "\n"):gsub("\r", "\n")
        local frames, pos = {}, 1
        while pos <= #chunk do
            local delimiter = chunk:find("\n\n", pos, true) -- 此处已找到 "\n\n" 切出完整单帧
            local last = delimiter and (delimiter - 1) or #chunk
            fragments[#fragments + 1] = chunk:sub(pos, last)
            if not delimiter then break end
            frames[#frames + 1] = table.concat(fragments)
            fragments, size, pos = {}, 0, delimiter + 2
        end
        if #frames == 0 then return {} end
        -- 问题 2：将已切好的单帧数组重新用 "\n\n" 拼回大字符串，传给 _M.decode 二次重拆
        return _M.decode(table.concat(frames, "\n\n"))
    end
end

function _M.decode(chunk)
    local events = {}
    -- 问题 3：跨 FFI 调用两次 C 层 PCRE 正则引擎切分固定换行符
    local raw_events = ngx_re.split(chunk, "\n\n", "jo")
    for _, raw_event in ipairs(raw_events) do
        local event = { type = "message", data = {} }
        local lines = ngx_re.split(raw_event, "\n", "jo")
        for _, line in ipairs(lines) do
            -- 问题 4：string.match 属于 LuaJIT NYI 原语，每流 256 次打断 JIT trace 退回解释器
            local name, value = line:match("^([^:]+): ?(.+)$")
            if name and name:lower() == "data" then table.insert(event.data, value) end
            -- ... 处理 event / id / retry ...
        end
        event.data = table.concat(event.data, "\n")
        table.insert(events, event)
    end
    return events
end
```

可以看到，SSE 协议的所有分隔符都是固定字面常量（双换行 `"\n\n"`、单换行 `"\n"`、首个冒号 `":"` 及可选单个空格），完全不需要动用 PCRE 状态机或模式匹配。我们在保持外部接口与 20 组边界语义（跨块 `\r\n` 断帧、`:ping` 注释行、多行 `data:`、单空格值、正文内含 `[DONE]` 字面量及 `1 MiB` 帧上限保护）严格等价的前提下，将其重写为单帧直调与纯字节扫描：

```lua
-- ==================== 优化后（apisix/plugins/ai-drivers/sse.lua） ====================
local function parse_line(line, event)
    -- string.find 第 4 参数设为 true（plain 字节查找），可 100% 由 LuaJIT 编译为原生机器码
    local colon = line:find(":", 1, true)
    if not colon or colon == 1 then return end
    local name = line:sub(1, colon - 1):lower()
    local value = line:sub(colon + 1)
    if value == "" then return end
    if #value > 1 and value:byte(1) == 32 then value = value:sub(2) end
    if name == "data" then event.data[#event.data + 1] = value
    elseif name == "event" then event.type = value
    elseif name == "id" then event.id = value
    elseif name == "retry" then event.retry = tonumber(value) end
end

local function decode_frame(raw_event)
    local event = { type = "message", data = {} }
    local pos, len = 1, #raw_event
    while pos <= len do
        local nl = raw_event:find("\n", pos, true) -- 纯字节切行替代 ngx_re.split("\n")
        if nl then
            parse_line(raw_event:sub(pos, nl - 1), event)
            pos = nl + 1
        else
            parse_line(raw_event:sub(pos), event)
            pos = len + 1
        end
    end
    event.data = table.concat(event.data, "\n")
    if event.type == "message" and event.data == "[DONE]" then
        event.type, event.data = "done", "[DONE]\n\n"
    end
    return event
end

function _M.new_decoder()
    local fragments, size, tail = {}, 0, ""
    return function(chunk)
        chunk = tail .. chunk; tail = ""
        if chunk:sub(-1) == "\r" then tail = "\r"; chunk = chunk:sub(1, -2) end
        if chunk:find("\r", 1, true) then chunk = chunk:gsub("\r\n?", "\n") end
        local events, pos = {}, 1
        while pos <= #chunk do
            local delimiter = chunk:find("\n\n", pos, true)
            local last = delimiter and (delimiter - 1) or #chunk
            if not delimiter and chunk:sub(-1) == "\n" then tail = "\n" .. tail; last = last - 1 end
            local len = last - pos + 1
            size = size + len
            if size > MAX_EVENT_BYTES then return nil, "SSE event exceeds 1 MiB" end
            if len > 0 then fragments[#fragments + 1] = chunk:sub(pos, last) end
            if not delimiter then break end
            -- 识别出完整单帧后直接调用 decode_frame，消除“拼回大串再重拆”
            if size > 0 then events[#events + 1] = decode_frame(table.concat(fragments)) end
            fragments, size, pos = {}, 0, delimiter + 2
        end
        return events
    end
end
```

固定 `120 RPS` 采集的 L2 Lua 与 L3 宿主机 C/LuaJIT 红蓝差分火焰图直观验证了优化效果：

![SSE 纯字节扫描优化前后 L2 Lua CPU 红蓝差分火焰图](/images/posts/ai-gateway-apisix-streaming-flamegraph/04-flamegraph-diff-l2-sse-bytescan.png)

*图 4：SSE 纯字节扫描优化前后 L2 Lua 红蓝差分火焰图（120 RPS；[点击打开交互式 SVG 原图](/images/posts/ai-gateway-apisix-streaming-flamegraph/04-flamegraph-diff-l2-sse-bytescan.svg)）。原 `sse.lua` 与 `ngx/re.lua` 正则栈整片呈深蓝色消除，JIT trace abort 减少 25%，闭包新建字节码 `FNEW` 减少 75%。*

![SSE 纯字节扫描优化前后 L3 宿主机 C 与 LuaJIT 红蓝差分火焰图](/images/posts/ai-gateway-apisix-streaming-flamegraph/05-flamegraph-diff-l3-sse-c-cpu.png)

*图 5：SSE 纯字节扫描优化前后 L3 宿主机 `perf` C/LuaJIT 红蓝差分火焰图（120 RPS；[点击打开交互式 SVG 原图](/images/posts/ai-gateway-apisix-streaming-flamegraph/05-flamegraph-diff-l3-sse-c-cpu.svg)）。C 与内核总机器周期下降 5.9%，LuaJIT 表分配 `lj_tab_new` 下降 39%，字符串分配 `lj_str_new` 下降 15%。*

在压测表现上，未饱和单请求核耗进一步下降 **`6.2%`**（`w=6` `@180 RPS`：`19.75 → 18.52 ms/req`）。在终态代码上执行**留一消融（Leave-One-Out）**单独回退该文件，`230 RPS` 下的 `TTFT P99 / Gap P99` 立刻从 `338.5 / 117.0 ms`（达标）恶化至 `503.0 / 162.9 ms`（破线），证实了其独立收益。

### 2.4 流式中间帧按需跳过 JSON 反序列化与排障复盘

消除正则开销后，L2 火焰图上最突出的纯计算热点是 `apisix/plugins/ai-drivers/openai-base.lua` 对每条流 256 个事件逐帧调用 `core.json.decode(event.data)`，每次调用都会在 Lua 堆内构建 4 层嵌套 Table。

梳理网关在流式阶段的真实数据消费关系可以发现：在未挂载流式响应内容安全审核或全文日志的常规路由上，网关仅需要解析**第 1 个有效内容帧**（打点记录 `TTFT`）以及**流末包含 `usage`、非空 `finish_reason` 或 `error` 的控制帧**（提取真实 Token 用量结算配额、映射上游状态码）；中间第 `2 ~ 255` 个普通增量文本帧（占 `99.2%`）除了把原始 `chunk` 原封不动刷给客户端外，反序列化出的 Lua 表没有任何下游插件读取，转瞬即成为 GC 垃圾。

因此，优化思路是在确认当前路由无需消费完整响应文本、且首个有效输出帧已完成 `TTFT` 打点后，对中间普通增量文本帧直接跳过 `core.json.decode`。

值得记录的是，该补丁的前三个开发版本在真机压测中均未产生效果，排查过程暴露了三处容易踩中的剖析与定制分支陷阱：

1. **LuaJIT C 函数调用的行号归属偏移**：`jit.p` 会把 `cjson.decode` 的采样记在调用语句的下一行；插入守门代码导致原行号下移后，如果只盯着旧行号看采样归零，会误以为优化已经生效。
2. **多进程跨轮次总样本数波动**：两版同样未生效的代码在独立采样轮中的总样本数相差 `7%`，证明不能跨文件直接相减总样本数，必须依靠固定吞吐下的红蓝差分火焰图核验目标调用栈本身是否变蓝。
3. **定制分支的路由挂载字段差异**：红蓝差分图显示 `cjson.decode` 栈完全没有变蓝（保持白色）。顺着守门条件打印日志才发现，该定制分支将匹配路由保存在 `ctx.matched_route` 而非标准字段 `ctx.route` 上，`ctx.route` 恒为 `nil`，导致安全兜底分支每次都退回了全量 JSON 解码。

修正路由读取路径后，再次采集 `120 RPS` L2 红蓝差分火焰图，`cjson.decode` 调用栈整块变为深蓝，采样数从 **`1,257` 骤降至 `37`（削减 `97%`）**：

![流式中间帧按需 JSON 解码生效前后 L2 Lua 红蓝差分火焰图](/images/posts/ai-gateway-apisix-streaming-flamegraph/06-flamegraph-diff-l2-ondemand-json.png)

*图 6：按需跳过中间帧 JSON 反序列化生效前后的 L2 Lua 红蓝差分火焰图（120 RPS；[点击打开交互式 SVG 原图](/images/posts/ai-gateway-apisix-streaming-flamegraph/06-flamegraph-diff-l2-ondemand-json.svg)）。左侧 `openai-base.lua` 的 `cjson.decode` 热点栈减少 97%。*

为了在高压边界严格隔离宿主机背景波动，我们在 `250 RPS`（`w=6`）连续 18 分钟窗口内对“全量解码对照组 A”与“按需解码生效组 B”执行了 `A → B → A → B → A → B` 共 **6 轮同窗交错测试**：

| 评估指标（`@250 RPS` 同窗交错 6 轮，均值 ± 1σ） | 全量 `cjson.decode` 对照组 A | 按需跳过 `cjson.decode` 生效组 B | 净变化 Δ |
| --- | ---: | ---: | ---: |
| **首字延迟 TTFT P50 / P99** | `265.0 ± 4.2 / 477.3 ± 51.6 ms` | `237.7 ± 1.7 / 371.1 ± 13.7 ms` | **`-10.3% / -22.3%`** |
| **单流最大帧间隔 Gap P99** | `173.7 ± 31.7 ms`（`151 ~ 210 ms`） | `107.5 ± 7.9 ms`（`102 ~ 117 ms`） | **`-66.2 ms（-38.1%）`** |
| **单轮达标率（`Gap P99 ≤ 120 ms`）** | **`0 / 3`** | **`3 / 3`** | 每次切换均立即翻转 |

### 2.5 阶段计时对象池化与 Redis 配额链路减负

围绕火焰图剩余的辅助开销与外部 Redis 配额交互，我们同步落地了三项清理：

- **阶段计时表帧内池化**（`apisix/utils/phase_latency.lua`）：`body_filter` 每帧的插件阶段计时原本每次新建临时 Lua 表，改为在请求内池化复用（`begin` 借出、`finish` 立即归还），配合 `http-logger` 在未开启 `include_resp_body` 时直接短路返回，使 `phase_latency` 采样下降 `26%` 且无跨流对象滞留；
- **模型标识归一化有界缓存**（`apisix/plugins/ai-content-length-type.lua`）：对模型标签归一化结果建立有界缓存，消除每请求在热路径上调用 NYI `string.gsub`；
- **Redis 脚本 `EVALSHA` 化、账期本地缓存与 Pipeline 合并**：将约 `1.5 KB` 的并发在途 Token 预留脚本改为 `EVALSHA` 调用（单次网关侧耗时从 `169.3 µs` 降至 `142.5 µs`，`-15.2%`），为账期标识 `active_period` 增加 `5 s` 短 TTL 本地 LRU 缓存省去每请求重复 `GET`，并将入口与流末的多条独立 Redis 计数更新合并为单次 Pipeline 往返。同时评估了“本地配额租约”方案：实测在 `230 RPS` 下即使完全关闭配额插件，`TTFT P50` 仅缩短 `4.6 ms`（`-2.2%`），说明非阻塞 Redis 网络往返并非瓶颈，无需引入存在多副本超卖风险的本地租约。

按需 JSON 解码、计时对象池化与 Redis 链路优化合入后，未饱和单请求核耗进一步从 `18.52` 降至 **`16.80 ms/req`（`-9.3%`）**。

## 三、三项反直觉劣化方案与生产落地边界加固

### 3.1 三项实测劣化的批处理方案复盘

在继续尝试压缩图 2 基线火焰图中占比最高的上游读取（`26.3%`）与下游 `ngx.flush`（`16.7%`）时，有**三项完全符合常规“减少调用次数 / 批处理”直觉的改动，在高压实测中均导致尾延迟显著恶化**，最终全部回退：

1. **阶段耗时表“流末延迟聚合” → 37 万张跨流存活表拖慢增量 GC**：最初为了省去 `phase_latency` 每帧汇总，尝试将每帧的计时记录追加到请求级数组、延后至 `log` 阶段一次性聚合。结果在 `260 RPS`（约 `1,400` 条并发流 × 256 帧）下，`Gap P99` 从 `~164 ms` 暴涨至 **`304 ms`（`+86%`）**。原因是延后释放让约 **37 万张**原本“创建即死”的短命表变成了驻留 5.3 秒的跨流活跃对象，严重拉长了 LuaJIT 增量 GC 的标记步进耗时。改为**单帧内即借即还**的对象池后才真正消除了 GC 压力。
2. **中间帧异步刷盘 `ngx.flush(false)` → 失去协程 `yield` 背压**：尝试将中间 254 帧的同步等待刷盘 `ngx.flush(true)` 改为异步 `ngx.flush(false)`。结果在 `280 RPS` 留一对照中，`TTFT P99` 从同步版的 `544.3 ms` 恶化至 **`722.0 ms`（`+178 ms`）**。在单线程流式代理中，`ngx.flush(true)` 触发的协程 `yield` 恰恰是耦合上下游流速的自然背压机制；取消挂起后，单个快流协程会连续循环读取上游块并堆积在 Nginx 输出缓冲链中，拉长单次事件循环占用，反而饿死了等待首包准入的新请求。
3. **上游 `sock:receiveany(64K)` 批量读 → 破坏帧间到达均匀度**：尝试一次读空内核接收缓冲在 Lua 层切帧，虽然 `TTFT P50` 缩短了 `11 ms`，但 `250 RPS` 同窗测试中 `Gap P99` 从 `93 ~ 114 ms`（达标）升至 **`136 ~ 149 ms`（破线）**——高压下多帧被攒成一团集中刷出，等待下一批数据排上事件循环的帧间空窗期反而被拉长。

### 3.2 从压测补丁到生产代码：四项正确性边界加固

压测阶段拿到极限吞吐后，在合入生产发布分支前的多轮严格 Code Review 与单测覆盖中，我们进一步排查并加固了四处容易在复杂生产场景下引发边缘故障的正确性细节：

1. **Global Rule 缓存的动态失效校验**：压测期最初仅按规则下标缓存插件链；但在生产环境中，Consumer 级插件合并可能中途替换 `api_ctx.matched_route`（影响 `prefer_route` 策略插件），长流驻留期间管理员也可能热更新全局规则。生产版将 `matched_route` 引用与全局规则的 `modifiedIndex` 版本号一并纳入缓存命中校验，每帧仅多两次指针/整数比对（`< 0.5 µs/流`），兼顾性能与动态配置一致性。
2. **安全插件白名单与单趟 RFC-8259 严格字节校验**：两方面加固了按需跳过 JSON 解码逻辑：
   - **默认保守白名单**：改为显式审计路由、Consumer 与全局规则上已启用的全部插件（包括 `http-logger` 的 `match` / `include_resp_body_expr`、插件 `_meta.filter` 及 Prometheus `extra_labels` 是否引用 `$llm_response_text`），一旦发现任何未知自定义插件或响应文本依赖，立即回退全量解码，杜绝第三方审计插件读到残缺文本；
   - **单趟 RFC-8259 语法校验替代宽泛子串匹配**：早期用 `string.find` 查找 `"usage"` / `"error"` 在面对嵌套扩展字段、畸形 JSON 或多 `choices` 时不够严谨，且跳过帧未更新最后输出时间戳会影响 `TPOT` 指标。生产版改写为 `string.byte` 驱动的**零分配单趟 RFC-8259 严格扫描器 `can_skip_delta_decode`**（校验完整 JSON 闭合、仅在顶层无非空 `usage/error`、单 `choice` 的直接 `delta` 含非空文本且 `finish_reason: null` 时才允许跳过，并同步调用 `latency.record_output(ctx)` 更新尾帧时间戳）。本机 LuaJIT 2.1（`-jv`）实测 `184 B` 标准帧 × 254 帧显示，由于省去了多遍 `string.find` 重复扫串与 `string.sub` 切片，新单趟严格扫描反而从 `645.6 ns/帧`（`0.164 ms/流`）降至 **`385.4 ns/帧`（`0.098 ms/流`）**，全程编译为原生机器码且无任何 NYI 中断。
3. **Redis 连接池多维隔离与 `EVALSHA` 安全回退**：`EVALSHA` 遇到 Redis 重启冷启动返回 `NOSCRIPT` 时，仅对该命令原子回退执行一次 `EVAL`（而对超时等结果未知的错误绝不重放，防止重复预扣配额）；同时为底层直连与 Sentinel 连接池补齐涵盖 `host:port:database:auth_digest:tls:sni`（及 Sentinel 主从切换重算连接池名）的隔离键，并将 `active_period` 本地缓存显式开启 `invalid_stale = true` 按实例隔离，消除多 DB 复用串库与过期账期续期风险。
4. **流末结算的一致性取舍（`100 ms` 异步批量 vs 同步合并 Pipeline）**：压测探索期曾将流末配额与并发计数结算放入 Worker 后台 `100 ms` 定时器批量聚合（使流末 `body_filter` 降为纯内存操作、写命令减少约三成）；但审查发现，若 Worker 优雅退出或瞬时断连，内存待提交批次存在丢账窗口，且 `100 ms` 的并发槽位释放延迟在极紧配额下可能造成后续请求误报 `429`。因此在生产分支中，我们将流末结算收敛为**同步合并单次 Pipeline + 单键原子 Lua 脚本（`INCRBY` 成功后同脚本原子更新 `EXPIRE`，遇到 `WRONGTYPE` 绝不污染原键 TTL）**。相比异步版每条流仅在流结束后增加 1~2 次复用连接上的 Pipeline 往返（约回吐 `+0.3 ~ +0.6 ms/req` 核耗，占总预算约 `2% ~ 4%`，不影响首字 `TTFT`），换取了生产账目与准入控制的严格一致。

```lua
-- apisix/plugins/ai-drivers/openai-base.lua（生产版热循环节选）：白名单缓存 + 单趟 RFC-8259 严格快速路径
local need_content = ctx.ai_need_content
if need_content == nil then
    need_content = resolve_needs_response_text(ctx) -- 每条流仅在首包检查 1 次并缓存
    ctx.ai_need_content = need_content
end

for ei = 1, #events do
    local event = events[ei]
    if event.type == "message" and event.data ~= "" then
        -- 已记录首字 TTFT、无响应文本消费插件且通过单趟 RFC-8259 严格校验时，免除 cjson.decode
        if not need_content and ctx.llm_first_token_ms ~= nil
            and can_skip_delta_decode(event.data)
        then
            latency.record_output(ctx) -- 保持最后输出时间戳精确更新，保障 TPOT 指标不失真
            goto CONTINUE
        end

        local data, err = core.json.decode(event.data)
        -- ... 首帧、尾帧 usage、finish_reason 与异常帧完整解析逻辑 ...
    end
    ::CONTINUE::
end
```

## 四、容器进程调度收敛、容量归因总账与长稳验证

### 4.1 Worker 数量反转：高压区 `w=6` 与 `w=4` 的取舍

在前期开发中，为了压榨 `4C` 容器最后的空闲时间片，曾采用 `w=6`（6 个 Nginx Worker 共享 `4.0C` 配额）。当上述全部数据面优化合入后，我们在同日同批节点上对同一套终态代码做了一次 `w=6` 与 `w=4`（`1 核 : 1 Worker`）的高压区对照，观察到了明显的**性能反转现象**：

![终态代码下 w=6 与 w=4 在 230 至 260 RPS 高压区的 Gap P99 与 CFS 限流次数对照](/images/posts/ai-gateway-apisix-streaming-flamegraph/07-cfs-worker-reversal.png)

*图 7：终态代码下 `w=6` 与 `w=4` 在高压区的流式帧间隔 `Gap P99`（左轴折线与散点）及每轮容器 CFS 周期限流次数（右轴柱）对比。*

| 请求到达率 | `w=6` 达标轮次 | `w=6` Gap P99 中位 | `w=6` 容器 CPU / 限流次数 | `w=4` 达标轮次 | `w=4` Gap P99 中位 | `w=4` 容器 CPU / 限流次数 |
| ---: | :---: | ---: | :---: | :---: | ---: | :---: |
| `230 RPS` | `6 / 6` | `64.7 ms` | `3.94C / 236` | `3 / 3` | `78.0 ms` | `3.25C / 0` |
| `240 RPS` | `5 / 6` | `103.2 ms` | `3.99C / 398` | `5 / 5` | **`82.4 ms`** | `3.41C / 0` |
| `250 RPS` | `4 / 6` | `115.3 ms` | `4.00C / 404` | **`5 / 5`** | **`88.5 ms`** | **`3.48C / 0`** |
| `260 RPS` | `0 / 3` | `137.8 ms` | `4.00C / 402` | `2 / 3` | **`118.7 ms`** | `3.64C / 0` |

对照数据呈现出清晰的分水岭：

- **`230 RPS` 时 `w=6` 帧间隔略低，但 CPU 成本高出 `21%`**：`w=4` 在该档位单请求核耗仅 **`14.11 ms/req`**，而 `w=6` 因跨进程上下文切换与缓存争用升至 `17.10 ms/req`。
- **`240 ~ 260 RPS` 高压区 `w=4` 全面反超且高度稳定**：`w=6` 跨 6 个逻辑核并发跑满 `4.00C`，在每个 `100 ms` CFS 周期的前段就提前耗尽 `400 ms` 配额，每轮触发约 `400` 次整容器冻结（单跑峰值窜至 `180.5 ms`，见 [CFS 限流机制专文](/blog/linux-cfs-cpu-throttling/)）；而 **`w=4` 全程保持 `0` 次 CFS 限流**，在 `250 RPS` 下仅消耗 `3.48C`（保留约 `13%` 安全余量），`Gap P99` 中位数压至 **`88.5 ms`（降低 `23%`）**，连续 **`5 / 5` 轮全部稳定达标**。同期核查宿主机 32 队列网卡 `/proc/net/softnet_stat`，单轮收发 `1,421 万` 数据包期间 `dropped = 0, time_squeeze = 0`。因此生产配置正式定为 **`1 核 : 1 Worker`（`w=4`，不绑核）**。

### 4.2 各阶段核耗与容量归因汇总

将阶段 ④（原版 APISIX + Rust 原生词表）至阶段 ⑤（全栈优化终态）各版本的容器 CPU 随到达率变化曲线画在同一坐标系下，可以看到单请求核耗斜率的逐级下降：

![各版本 APISIX 容器实耗 CPU 随请求到达率的变化曲线与达标边界](/images/posts/ai-gateway-apisix-streaming-flamegraph/08-cpu-capacity-model.png)

*图 8：各演进版本 APISIX 容器实耗 CPU 随到达率的变化（实线为 `w=4`，虚线为 `w=6`；实心点表示 ≥2/3 轮次达标，空心点为未达标）。*

按照 2.1 节的 `w=4` 容量预算公式 $\mathrm{RPS}_{\max} \approx 3520 / c$，从阶段 ④ 到阶段 ⑤ 的单请求核耗由 `19.77 ms/req` 降至 `≈ 14.0 ms/req`（累计降低 **`29%`**），模型理论上限从 `178 RPS` 推升至 `251 RPS`，与实测稳态达标档 **`180 RPS (2/3) → 250 RPS (5/5)`** 吻合：

| 数据面演进步骤 | 核心改动内容 | 未饱和单请求核耗变化 | `w=4` 模型上限 | 容量增量 | 实测与消融验证依据 |
| --- | --- | --- | ---: | ---: | --- |
| **起点（阶段 ④）** | 原版 APISIX（`w=4`）+ Rust 原生词表 | `19.77 ms/req`（`@180, w=4`） | `178 RPS` | — | 实测 `180 RPS` `2/3` 达标（`3.56C`） |
| **1. 框架层减负** | `plugin.lua` 全局规则缓存、空阶段短路与正则缓存 | **`-10.4%`**（`@180, w=4`：`19.77 → 17.72`） | `199 RPS` | `+21 RPS` | L2 `body_filter` `-60.7%`；实测 `200 RPS` 达标 |
| **2. SSE 字节扫描** | `sse.lua` 单帧直调 + 纯字节扫描替代 PCRE 与 NYI | **`-6.2%`**（`@180, w=6`：`19.75 → 18.52`） | `212 RPS` | `+13 RPS` | `230 RPS` 留一回退即破线；L3 `lj_tab_new -39%` |
| **3. 按需 JSON + 池化 + Redis** | 中间 254 帧免 `cjson.decode`、帧内池化与 Redis 减负 | **`-9.3%`**（`@180, w=6`：`18.52 → 16.80`） | `234 RPS` | `+22 RPS` | `cjson` 采样 `-97%`；`@250` 同窗 A/B 交替 `0/3 → 3/3` |
| **4. 切回 `w=4` 与高载摊薄** | 收敛至 `1 核 : 1 Worker` 消除跨进程争用与 CFS 限流 | 约 **`-7%`**（收拢至终态 `≈ 14.0`） | `251 RPS` | `+17 RPS` | `@230` 同日对照 `w=4` 较 `w=6` 核耗低 `17.5%` |
| **终态（阶段 ⑤）** | 全部正向优化 + `w=4` | **`≈ 14.0 ms/req`（累计 `-29%`）** | **`251 RPS`** | **累计 `+73 RPS`** | **`250 RPS` `5/5` 零限流达标**（较阶段 ① `30 RPS` 提升 **`8.3×`**） |

*注：上表第 4 步的 `17 RPS` 为跨 `w=6 / w=4` 测量档位的合并差额（既包含减少超配 Worker 省下的调度争用，也包含 `230 ~ 260 RPS` 较 `180 RPS` 约 `3.5%` 的固定开销摊薄）；若采用 3.2 节将流末结算收敛为同步合并 Pipeline 的生产加固版，单请求核耗预计小幅回吐约 `+0.3 ~ +0.6 ms/req`，仍落在 `w=4` 的无 CFS 限流余量区间内。*

### 4.3 30 分钟长稳浸泡与生产探针验证

在敲定终态配置后，我们执行了长稳与生产规格验收：

- **30 分钟连续满载浸泡（`230 RPS × 1,800 s`）**：单实例累计转发 **`41.4 万` 条完整流式请求（超 `1 亿` 帧 SSE 事件），0 错误、0 丢弃**；全程 `TTFT P99 = 235.2 ms`、`Gap P99 = 44.8 ms`，与 60 秒短窗口结果完全一致。停压触发 GC 后，LuaJIT 堆内存稳定在 `86.0 ~ 88.7 MB`，文件描述符（`184`）与活跃定时器（`78`）前后完全持平，无任何内存或连接泄漏。
- **`4C / 4Gi` 生产规格与健康探针验证**：开启每 `10 s` 执行一次 `apisix status` 的存活与就绪探针，压测全程容器物理内存峰值仅 **`466 MB`（占 4Gi 配额的 `11.4%`）**，周期性探针未引入任何尾延迟毛刺。

## 五、小结

至此，单实例 `4C` AI 网关在标准 `8 KB` 流式对话与 10 个核心插件全开下的达标容量已从正确性基线的 `30 RPS` 提升至 **`250 RPS`（8.3×）**，在 `@180 RPS` 推荐生产水位下的 `TTFT P99` 与 `Gap P99` 较仅换用 Rust 分词后又分别下降了 **`40.2%`** 与 **`69.3%`**（`Gap P99` 压至 `33.8 ms`，已贴近无网关直连物理底噪 `31.9 ms`）。

完成了单实例标准文本的攻关后，面向真实生产集群容量规划还需要回答最后一组工程问题：经过全插件网关究竟给不同负载增加了多少绝对毫秒延迟；输入变成 `128 KB` 超长上下文或 `2 MB` 多模态大图、输出变成慢速长流或高频大块流时瓶颈如何迁移；以及集群扩容时垂直扩核（`4C → 8C`）与水平扩副本（`1×4C → 6×4C`）、`arm64` 与 `amd64` 架构的真实折损率分别是多少。本系列最后一篇将给出完整的多维负载规律与集群扩容实测结论。
