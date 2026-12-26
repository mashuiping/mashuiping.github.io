---
title: AI 网关流式性能优化实践（二）：分词服务 GC 瓶颈分析与 Rust 重构
description: 围绕压测探路校验暴露的原生词表未命中与 Go 分词服务 31 RPS GC 雪崩问题，从文本训练向分词库的对象分配机制与多模态图像全像素解压两方面拆解根因，并介绍独立 Rust 无锁分词微服务的设计与实测效果。
pubDate: 2026-12-26
category: ai-infra
tags:
  - AI Gateway
  - Tokenizer
  - Golang
  - Rust
  - 性能优化
draft: false
---

> 本文是「AI 网关流式性能优化实践」系列的第 2 篇。上一篇 [AI 网关流式性能优化实践（一）：高并发 SSE 压测体系建设](/blog/ai-gateway-sse-benchmark-harness/) 介绍了流式压测拓扑、双端低开销改造与开压前探路校验机制；本文将聚焦探路校验抓出的第一处核心瓶颈——外部 Tokenizer 分词服务的计量失真与高并发 GC 雪崩治理。

在 AI 网关的请求入口（`access` 阶段），准确计算用户输入 Prompt 与多模态图片的 Token 数量是后续多项路由与风控策略的前提：网关需要依据输入长度将请求分发至短上下文池或长上下文专池，按照预估 Token 数在 Redis 中原子预扣并发在途额度（`processing_tokens`），并在超限时提前拦截。

在上一篇搭建好隔离压测环境与开压前 50 ms 探路校验（Canary）后，我们对准现网默认配置发出的第一条测试请求就触发了数值告警：一段标准中英混排 Prompt 在 Qwen3 官方词表下的真实长度为 `1004` Token，而网关响应头返回的却是 `667` Token。更反常的是，当我们顺着这条线索修好模型词表匹配逻辑、让原有 Go 分词服务真正加载原生词表后，单实例 `4C` 网关链路的达标吞吐不仅没有提升，反而从原先的 `120 RPS` 骤降到了 **`30 RPS`**。

本文将还原这一“修好缺陷后容量暴跌”的完整排查链条，分别从**文本分词路径**与**多模态图片路径**拆解原有 Go 服务的性能瓶颈，并介绍独立 Rust 原生分词微服务的架构取舍、无锁仅计数实现与对照验证结果。

## 一、演进全局：从“有损快路径”与“30 RPS 正确性基线”说起

为了看清分词服务在整个网关性能优化过程中的位置，我们先给出统一 `4C arm64` 网关、`8 KB` 标准中英混排流式对话（256 帧输出）、10 个核心插件全开口径下的五步演进总览：

![单实例 4C 网关五步演进总览：达标容量上限、词表精度与 180 RPS 尾延迟对比](/images/posts/ai-gateway-tokenizer-go-gc-to-rust/01-five-stage-progression.png)

*图 1：单实例 4C arm64 网关五步演进总览。左轴柱高为稳态达标上限（实心柱代表 100% 原生词表，斜纹柱代表 tiktoken 估算回退）；右轴对数折线为统一在 180 RPS 下的 TTFT P99 与 Gap P99 中位数。*

对照图 1 中的前四个阶段，可以清晰看到初期压测遇到的两个叠加问题：

| 演进阶段（`4C arm64` 网关） | 网关 Worker 与分词配置 | 词表精度 | 稳态达标上限 | `@180 RPS` TTFT / Gap P99 | 核心瓶颈说明 |
| --- | --- | --- | ---: | ---: | --- |
| **① 正确性基线** | 原版网关（`4w`）+ Go 原生词表 | **100% 准确** | `30 RPS` | `5381.8 / 140.4 ms`（破线） | `31 → 35 RPS` 延迟跳升至 `5.2 s`，受制于 Go 分词分配与 GC |
| **② 初始线上状态** | 原版网关（`32w`）+ Go `tiktoken` 回退 | **约 40% 误差** | `120 RPS` | `12200 / 8490 ms`（雪崩） | 词表未命中走极快估算分支；32 Worker 争抢 4C 触发高频 CFS 限流 |
| **③ 进程模型收敛** | 原版网关（`4w`）+ Go `tiktoken` 回退 | **约 40% 误差** | `180 RPS` | `433.4 / 114.8 ms` | Worker 数收敛至 4 消除容器 CFS 限流（详见 [CFS 限流专文](/blog/linux-cfs-cpu-throttling/)），但计量仍失真 |
| **④ 分词引擎重构** | 原版网关（`4w`）+ **Rust 原生词表** | **100% 准确** | `180 RPS` | `368.4 / 110.0 ms` | 彻底消除外部分词瓶颈并恢复精确计量；瓶颈转移至 APISIX 自身 Lua 数据面 |

初始线上状态（阶段 ②）之所以能跑出 `120 RPS`（将网关 Worker 从 32 调为 4 后在阶段 ③ 达到 `180 RPS`），完全是因为词表匹配失败后意外退回到了计算开销极低的估算分支。一旦修复匹配缺陷回到阶段 ① 的真实正确性基线，原有 Go 分词服务在 `30 RPS` 之上就会成为整条链路的绝对瓶颈。因此，必须在恢复 100% 原生词表精度的前提下彻底解决分词服务的算力开销，才能推进到阶段 ④ 及后续的网关数据面优化（阶段 ⑤，`250 RPS`）。

## 二、现网隐性缺陷：命名空间错位与双向计量误差

### 2.1 模型标识错位导致的 100% 静默回退

联合排查 APISIX 分词插件 `ai-content-length-type.lua` 与后端 Go 分词服务的调用协议后，我们定位到了 `1004` 变成 `667` 的直接原因：

```lua
-- apisix/plugins/ai-content-length-type.lua：提取候选模型标识发往分词服务
local function collect_matching_model_ids(ctx, model_code)
    local ids, seen = {}, {}
    if not ctx.ai_models then return ids end
    for _, model_list in pairs(ctx.ai_models) do
        for _, model in ipairs(model_list) do
            if model_has_code(model, model_code) and model.model_id and not seen[model.model_id] then
                seen[model.model_id] = true
                -- 提取的是控制面下发的内部实例主键（形如 inst--9f8a...），而非标准模型名
                core.table.insert(ids, model.model_id)
            end
        end
    end
    return ids
end
```

客户端请求体填写的是标准模型编码 `model_code`（如 `Qwen3-235B-A22B`），但网关插件从候选模型上下文 `ctx.ai_models` 中提取的是平台内部生成的**实例主键** `model.model_id`（形如 `inst--9f8a...` 的随机哈希标识）发送给分词服务，并要求响应按该主键对齐回填；而后端 Go 分词服务在启动时全部按纯模型名（如 `qwen3-235b-a22b`）注册词表，查找时仅做小写精确匹配。

两边命名空间不一致，导致现网所有开源大模型的原生词表查找 **100% 未命中**。旧服务在查找失败时不会返回错误，而是静默回退到一套早期经验公式：使用 OpenAI `cl100k_base`（`tiktoken-go`）计算 Token 数后固定除以 `1.5`。

### 2.2 跨语料双向误差实测与网关风控影响

`cl100k_base` 与近年来国产开源大模型（Qwen3、DeepSeek-V3/V4、GLM-5 等）的 BPE（Byte-Pair Encoding）子词合并表差异很大。为了量化这套回退公式在真实流量下的偏差，我们拉取了 **9 个主流开源模型**的官方 `tokenizer.json`，在 **7 类生产语料（共 288 组样本）** 上实测了回退估算值相对官方词表真值的误差分布：

![tiktoken 除以 1.5 回退公式在 7 类语料上相对 9 个官方开源词表的双向计量误差分布](/images/posts/ai-gateway-tokenizer-go-gc-to-rust/02-tokenizer-fallback-error.png)

*图 2：`tiktoken / 1.5` 回退算法相对 9 个官方词表的计量误差分布（左轴，灰柱为 288 组单样本极值区间）及切回原生词表后的并发预占水位倍率（右轴）。*

实测结果显示，该回退公式产生了**无法通过调整单一系数修复的双向系统性偏差**——简体中文普遍高估 **`+30.1% ~ +49.2%`**（单样本最高达 `+80.0%`），而纯英文、代码与 Agent 工具调用 JSON 则普遍低估 **`-33.2% ~ -38.0%`**。这一偏差直接传导至网关的四项核心控制逻辑：

1. **长短上下文分池错配**：中文短对话因高估近半被提前误判为长文本（`long`），挤占昂贵的长上下文专池（若该模型未部署长文本专池，候选列表过滤为空会直接返回 `404`）；相反，长篇代码与 JSON 请求因低估近四成被误放入短上下文池，引发后端推理引擎上下文超限报错。
2. **并发在途 Token（`processing_tokens`）限流失准**：中文流量未达真实负载即提前触发 `429` 限流；而英文、代码与 Agent 流量仅按真实值的约 `62%` 预扣在途额度，相当于向后端推理实例漏放了 **1.5 ~ 1.6 倍**的并发长请求，容易打爆显存 KV Cache。
3. **最大输入长度（`max_input_tokens`）门禁偏移**：合法的中文长输入被提前误拒 `400`，超限的代码或 JSON 输入则穿透网关准入控制。
4. **无 `usage` 接口计费与观测头失真**：Embedding、Rerank 等上游不返回 `usage` 字段的接口直接依赖网关入口分词数进行配额扣减（标准 Chat 流的事后账期扣减取上游真实返回 `usage`，不受入口预估影响），同时全量观测头 `X-Prompt-Token-Count` 失真。

## 三、四组分词对照实验与 Go 服务性能瓶颈归因

### 3.1 四组单变量替换实验

将上述模型 ID 映射关系对齐、让原有 Go 分词服务真正加载 `Qwen3` 官方 `tokenizer.json` 后，整条链路的达标吞吐立刻卡在了 `31 RPS`——请求率从 `31 RPS` 增加到 `35 RPS` 时，全链路首字延迟 `TTFT P99` 直接从 `276 ms` 跳升至 **`5,200 ms`**。

为了剥离网关远程调用框架与分词引擎自身的开销，我们固定同一版已完成框架层基础减负的网关（`w=6`）与 `8 KB` 标准对话负载，仅替换分词后端做了四组单变量对照实验：

![四组分词配置下的达标容量边界、TTFT P99 曲线、4C 分词容器核耗与 Go pprof CPU 构成](/images/posts/ai-gateway-tokenizer-go-gc-to-rust/03-tokenizer-phase-cliff.png)

*图 3：8 KB 中英混排负载下四组分词配置的达标容量边界（竖虚线）、全链路 TTFT P99 曲线（左轴对数实线）、4C 分词容器实耗 CPU 核数（右轴虚线）及 Go 服务在 31 RPS 临界点的 CPU pprof 占比（内嵌条）。*

四组对照将开销边界拆解得非常清楚：

1. **关闭外部分词（达标上限 `230 RPS`）** vs **零计算 HTTP 空桩（达标上限 `210 RPS`）**：空桩收到请求后不做分词直接返回固定 JSON，Keep-Alive 连接池下网关侧外部调用耗时仅 `0.77 ms`，说明 OpenResty 非阻塞 HTTP 调用框架本身仅折损约 `20 RPS` 容量。
2. **自研 Rust 原生词表服务（达标上限 `210 RPS`）**：加载完整 `Qwen3` 官方词表真实计算后，网关侧调用耗时 `1.63 ms`，全链路达标容量与零计算 HTTP 空桩完全相同（同为 **`210 RPS`**）；单次请求在分词容器侧仅消耗 **`1.22 ms/req`**（`DeepSeek-V3` 词表为 `1.12 ms/req`），即便网关推至 `250 RPS` 满载，4 核分词容器也仅使用 **`0.31C`（7.8%）**。
3. **原有 Go 原生词表服务（达标上限 `31 RPS`）**：同样加载 `Qwen3` 官方词表，单请求核耗高达 **`101.2 ~ 126.2 ms/req`**，在 `31 RPS` 时即将 `4.0C` 容器配额彻底吃满，比 Rust 组低了 `179 RPS`（`-85.2%`）。

下面分别从**文本分词路径**和**多模态图片路径**深入源码看原有 Go 服务的算力究竟花在了哪里。

### 3.2 文本分词路径：训练向分词库的全量 Encoding 分配与 GC 雪崩

在 `31 RPS` 临界点对 Go 分词容器采集 40 秒 CPU `pprof`（见图 3 中间内嵌条），结果非常集中：**垃圾回收并发标记（`runtime.gcDrain`，占 `45.4%`）与堆内存分配（`runtime.mallocgc`，占 `31.1%`）两项合计吞掉了 `76.5%` 的 CPU 时间**，真正用于 BPE 查表合并的业务代码占比不足四分之一。

追进源码依赖树可以看到，该服务底层使用的是社区移植自 HuggingFace 的通用分词库 `sugarme/tokenizer`（在 `go.mod` 中替换为 `nanmu42/go-tokenizer` 分支），调用入口为 `EncodeSingle(text, true)`，最后仅读取 `len(encoding.Ids)` 返回给网关。

这里的核心错配在于：**这类通用分词库主要是面向深度学习模型训练与推理前的数据集张量预处理设计的，而网关准入控制只需要“Token 总数”这一个整数。**

在训练和推理预处理场景中，下游模型除了需要 Token ID 序列外，往往还需要做命名实体对齐、段落截断、Batch Padding 和多段拼接。因此 `EncodeSingle(text, true)` 没有提供“仅计数（Count-Only）”开关，每次调用都会在堆上完整构建并返回一整套 `Encoding` 对象，其中包含：

- **`Ids` 与 `TypeIds`**：切分后的全部 Token 整数编号切片与句子分段类型数组；
- **`Tokens`**：每个 Token 对应的子词字符串切片（涉及大量短字符串堆拷贝）；
- **`Offsets`**：每一个 Token 对应回原始输入文本的起止字节/字符偏移矩阵 `[][]uint`（用于训练标注对齐）；
- **`AttentionMask`、`SpecialTokensMask` 与 `Overflowing`**：注意力掩码数组、特殊符号掩码及截断溢出结构。

虽然该库在 `Dropout == nil` 时默认启用了容量为 `10,000` 的 BPE 词片缓存，命中缓存可以跳过重复的字节对合并循环，但后续的 `WordToTokens` 仍会将缓存词片逐个展开为堆上的 Token 结构体切片，`IntoEncoding` 也会照常分配并填充上述偏移矩阵、子词字符串与各类掩码切片。

这就导致在网关高并发计数场景下产生了三重连锁反应：

1. **海量短命小指针对象触发 GC Mark Assist**：单次 `8 KB` 文本分词就会在堆上分配 **`27 ~ 41 MB`** 内存、制造 **38 万 ~ 58 万个**带指针的小对象，而业务层调完 `len(encoding.Ids)` 拿到一个整数后，这几十万个对象立刻全部作废；再叠加服务内部 `HTTP → grpc-gateway → Loopback gRPC` 的双跳序列化拷贝，到达率刚过 `31 RPS`（每秒新分配超 `1 GB`、上千万个小对象），后台 GC 标记线程就彻底追不上分配速度。Go 运行时随即触发 **Mark Assist（标记辅助）**，强行暂停正在处理分词请求的业务协程去协助扫描垃圾指针，引发秒级排队雪崩。
2. **128 KB 超长文本下的 $O(L^2)$ 偏移换算退化与 OOM**：在处理 `128 KB` 长上下文请求时，该库在维护 UTF-8 字符与字节偏移映射的过程中存在 $O(L^2)$ 复杂度退化，单次请求耗时超过 `1 s`，在仅 `10 RPS` 的低并发下就连续 **5 次触发容器 `OOMKilled`**。

### 3.3 多模态图片路径：全量像素解压的无效算力消耗

除了纯文本对话，多模态图文请求（例如 `8 KB` 文本附带一张 `1.5 MB` PNG 原图，Base64 编码后请求体约 `2.0 MB`）在旧 Go 分词服务上存在另一条独立的性能瓶颈。

先看视觉大模型（VLM，如 Qwen-VL / Qwen2.5-VL / Qwen3-VL、InternVL、DeepSeek-VL2、GLM-4V 等）计算一张图片占多少输入 Token 的物理规则：模型前端的视觉编码器（ViT）会将图像按固定步长（如 `14×14`、`28×28` 或 `32×32` 像素）做动态缩放并切分为若干 Patch 网格，**最终生成的视觉 Token 数量只由图像的“宽度（Width）”和“高度（Height）”两个整数决定，与图像内部每个像素具体是什么颜色完全无关**。

然而，原有 Go 分词服务在处理 Base64 图片时，直接调用了标准库 `image.Decode`：

1. 将数 MB 的 PNG 或 JPEG 压缩流在内存中做完整的 DEFLATE / 哈夫曼解压缩与滤波还原，在堆上分配并渲染出**几百万个像素的完整 RGBA 位图缓冲区**；
2. 对解压后的 `image.Image` 对象仅仅调用一次 `img.Bounds()` 取出宽高两个整数代入公式；
3. 随即丢弃整块数千万字节的像素缓冲区。

在压测多模态图文负载时，这套“为了读宽高而解压整张图”的实现在 `20 RPS` 下就让 4 核分词容器触发了 **`47%` 的周期 CFS 限流**，多模态全链路稳定达标上限被卡死在 **`15 RPS`**。

## 四、独立 Rust 原生分词微服务设计与实现

针对上述词表错位、文本路径 GC 开销与图片路径像素解压三项根因，我们使用 Rust 重构了独立的原生分词微服务（保持相同的 `4C Guaranteed` 容器配额）。整体重构前后的架构与数据流对比如下：

![原有 Go 分词服务与重构后独立 Rust 分词服务的文本及图片处理链路对比](/images/posts/ai-gateway-tokenizer-go-gc-to-rust/04-tokenizer-go-vs-rust.svg)

*图 4：分词服务重构前后对比。涵盖查找/回传标识解耦、文本无锁仅计数 BPE、多模态头部尺寸提取以及独立进程架构取舍。*

### 4.1 架构形态取舍：独立微服务而非 LuaJIT FFI 内嵌

在讨论用 Rust 重写分词逻辑时，一个常见的备选方案是编译成 `.so` 动态库，通过 LuaJIT FFI 直接嵌进 APISIX 的 Nginx Worker 进程内调用，省去一次本地网络往返。我们评估后明确排除了 FFI 内嵌方案，保留独立微服务形态，原因有两点：

1. **避免同步计算阻塞单线程事件循环**：OpenResty 每个 Nginx Worker 是单线程事件循环，在 `250 RPS` 下每个 Worker 同时托管约 `350` 条活跃 SSE 长流。即便用 Rust 实现，一段 `128 KB` 长文本的精确 BPE 分词仍需要数毫秒至十余毫秒的纯 CPU 同步计算；如果通过 FFI 在 Worker 线程内同步执行，这十余毫秒内该核上的数百条在途 SSE 流都会被卡住无法收发帧，直接推高流式 `Gap P99`。而采用独立微服务配合 OpenResty 非阻塞 `cosocket` 长连接池，当前请求等待分词返回时会立刻 `yield` 让出 CPU，Worker 可以无缝切去转发其他在途流的 SSE 数据块，网络等待开销在 Keep-Alive 下仅约 `0.77 ms`。
2. **避免多进程词表内存成倍膨胀**：平台需要同时加载十余种主流开源大模型的 `tokenizer.json`。独立微服务在单进程内只存一份只读词表（压测全程常驻内存稳定在 **`107 MB`**）；若嵌进网关进程，每个 Nginx Worker 都会独立加载或映射整套词表结构，随 Worker 扩容造成不必要的内存浪费。

### 4.2 接口零侵入：内部查找标识与外部回填标识解耦

为了在不改动网关 Lua 插件协议、保证平滑灰度的前提下彻底修复 `inst--xxx` 词表未命中缺陷，Rust 服务在入口层将“用什么名字查词表”和“用什么名字回填响应”拆开处理：

- **多级词表路由查找**：收到网关传来的 `raw_model_id` 后，依次按“提取规范模型名 → 别名映射表（`TOKENIZER_ALIASES` / `models.json`）→ 平台实例主键映射”多级检索内存词表注册表，准确命中对应的官方原生词表（如 `qwen3-235b-a22b`）；
- **原样回填响应主键**：完成计数后，将网关请求时传入的原始 `raw_model_id` 字符串原封不动写回响应体的 `modelId` 字段，使网关侧 `ai-content-length-type.lua` 零代码改动即可精确对齐候选模型。

```rust
// rust-tokenizer/src/engine.rs（核心逻辑节选）：解耦词表查找标识与响应回填标识
let snap = self.registry.load(); // ArcSwap 无锁读取当前只读词表快照

for raw_model_id in &req.model_ids {
    let effective_id = if raw_model_id.is_empty() { "auto" } else { raw_model_id.as_str() };

    // 内部通过规范名与别名映射表将平台实例主键解析至真实官方词表
    let final_model_name = extract_final_model_id(effective_id);
    if let Some(open_tok) = self.resolve_open_source(&snap, effective_id, final_model_name) {
        let count = open_tok.count_tokens(&req.model_prompt)?;
        // 响应原样填回 effective_id，保持对网关现有插件协议 100% 兼容
        token_stats.push(ModelTokenStat {
            model_id: effective_id.to_string(),
            token_count: count,
            ..
        });
    }
}
```

### 4.3 文本分词路径：`ArcSwap` 无锁共享与 `FastByteLevelBpe` 仅计数引擎

在文本路径上，如果只是简单调用 HuggingFace 官方 Rust `tokenizers` 库的 `Tokenizer::encode_fast(text, true).len()`，在 `arm64` 多核高并发压测（尤其是 `128 KB` 长文本）下仍然会遇到两处明显瓶颈：

1. **全局读写锁竞争**：官方 `tokenizers` 库的 `BPE::cache` 使用单把全局 `std::sync::RwLock<AHashMap<String, Word>>` 保护词片缓存。一段 `128 KB` 文本预分词后会产生约 3 万个词片，单次请求就要对同一把全局读写锁执行约 3 万次加锁与释放，多核并发时引发严重的原子引用计数缓存行争用（实测 4 核并行加速比仅约 `1.7×`）。
2. **完整的 `Encoding` 中间分配**：`encode_fast` 依然会构造 `NormalizedString`、与输入等长的偏移跟踪数组 `Vec<(Offsets, bool)>`（128 KB 输入单次即占约 `3.1 MB`）以及完整的 `Encoding` 结构，而我们只需要最终的整数长度。

为此，我们在 `rust-tokenizer/src/fast_bpe.rs` 中针对 Qwen2/Qwen3、DeepSeek-V3/V4、Llama-3 等主流 ByteLevel BPE 词表实现了专门的 **`FastByteLevelBpe` 无锁仅计数引擎**：

- **只读词表无锁共享**：词表字典、合并优先级表与特殊符号 Aho-Corasick 自动机在加载后封装为不可变结构，外层通过 `ArcSwap` 管理快照，工作线程查表全程 **0 锁竞争**，且支持后台热更新词表；
- **线程本地 `word → u32` 数量缓存与缓冲复用**：每个 Rayon 工作线程各自维护有界容量的线程本地（`thread_local!`）词片计数缓存与 BPE 合并工作区缓冲区。预分词切出的片段命中线程本地缓存时，直接加上对应的 `u32` Token 个数；未命中时在复用的工作缓冲上完成字节对合并，只把最终产出的整数个数写入缓存并累加，**全程不构造 `Encoding`、不生成偏移矩阵或子词字符串切片**；
- **预分词正则线性 DFA 特化**：Qwen 与 DeepSeek 的预分词正则末尾包含前瞻断言 `\s+(?!\S)|\s+`，通用正则引擎会退化到带回溯的 `fancy-regex`。我们针对该固定模式将其等价改写为纯线性 `regex::Regex` DFA 扫描加末尾空白延迟切分（`DfaWhitespaceTail`），消除了长文本回溯开销；
- **严格等价校验与分片兜底**：词表加载时会校验模型特征，对于非标准 ByteLevel BPE 的其他原生词表，自动回退至按工作线程槽位独立实例化的分片 `HfSharded(Vec<Tokenizer>)`（每个工作线程独占一份 `Tokenizer` 实例以消除跨核 `RwLock` 争用），确保所有官方词表 100% 计数等价。

### 4.4 多模态图片路径：跳过全图渲染的头部尺寸提取

在多模态图片路径（`rust-tokenizer/src/image_tokens.rs`）上，我们将图像尺寸获取与视觉公式计算彻底轻量化：

- **分块 SIMD Base64 解码与头部元数据提取**：PNG 格式在文件起始的 `IHDR` 块（前 24 字节内）、JPEG 格式在 `SOF` 帧头段中均明文记录了图像的 `(width, height)`。对于合法的 PNG / JPEG / WebP 图像，直接从文件头结构解析宽高并校验像素上限预算（`MAX_IMAGE_PIXELS`）与帧结构合法性，省去旧版 Go `image.Decode` 将整张数百万像素渲染为完整位图矩阵的无效内存分配；
- **对齐 11 类主流 VLM 官方计算公式**：内置 Qwen-VL / Qwen2.5-VL / Qwen3-VL、InternVL2/3、DeepSeek-VL2、GLM-4V、MiniCPM-V、LLaVA 等 11 类视觉模型族的官方动态分辨率缩放（`smart_resize`）与 Patch 网格计数公式，输入 `(height, width)` 即可通过纯整数运算得出精确的视觉 Token 数，并对同一请求携带多个候选同族模型的情况做尺寸级去重复用。

```rust
// rust-tokenizer/src/image_tokens.rs（核心计算逻辑节选）：仅依据图像宽高与模型族规则计算视觉 Token
fn compute_image_counts(
    family: VlmFamily,
    height: i64,
    width: i64,
    min_pixels: Option<i64>,
    max_pixels: Option<i64>,
) -> Result<(i64, i64, i64, i64)> {
    let config = family.config();
    let (resized_h, resized_w) = if !config.is_dynamic {
        config.fixed_size
    } else {
        let min_pix = min_pixels.unwrap_or(config.min_pixels);
        let max_pix = max_pixels.unwrap_or(config.max_pixels);
        smart_resize(height, width, config.factor, min_pix, max_pix)
    };

    // 按各视觉模型官方 Patch 步长（14 / 28 / 32）整除相乘并加上特殊起始结束 Token
    let content_tokens = (resized_h / config.factor)
        .checked_mul(resized_w / config.factor)
        .ok_or_else(|| anyhow!("image token count overflow"))?;
    let total_tokens = content_tokens + config.special_tokens;
    Ok((resized_h, resized_w, content_tokens, total_tokens))
}
```

此外，服务入口配备了基于 `Semaphore` 的有界计算队列与 HTTP 客户端断连即时取消机制：当超长文本突发流量超过单实例队列上限时快速失败或按策略降级，避免无效排队拖垮上游网关协程。

## 五、多模态全场景验证与归因边界说明

将独立 Rust 分词服务替换上线后（保持相同的 `4C` 容器配额与 100% 官方原生词表），我们在三类典型生产输入负载下对比了重构前后的实测表现：

| 输入负载规格 | 旧版 Go 原生词表表现 | 重构后 Rust 原生词表表现 | 核心指标变化与瓶颈转移情况 |
| --- | --- | --- | --- |
| **常规对话**（`8 KB` 中英混排） | 达标上限 **`30 ~ 31 RPS`**；单请求核耗 `101.2 ~ 126.2 ms/req`，`35 RPS` 跳升至 `5.2 s` | 达标上限与零计算空桩持平（同网关下 **`210 RPS`**，全栈终态 **`250 RPS`**）；单请求核耗 **`1.22 ms/req`** | 单请求核耗降低约 **98 倍**；`@250 RPS` 满载仅占 `0.31C`（7.8%），常驻内存恒定 `107 MB` |
| **超长上下文**（`128 KB` 混合长文，约 32K Token） | $O(L^2)$ 偏移退化，单次超 `1 s`；**`10 RPS` 连续 5 次 `OOMKilled`** | 常态未饱和（`≤90 RPS`）核耗 **`13.2 ~ 14.2 ms/req`**，网关净增 TTFT 仅 `+22 ~ 24 ms`；端到端延迟达标档达 **`172 RPS`** | 彻底消除长文 OOM；重度长文本场景下 `4C` 分词器与 `4C` 网关核耗接近 `1 : 1` |
| **多模态图文**（`8 KB` 文本 + `1.5 MB` PNG / `2.0 MB` Base64） | `image.Decode` 全像素解压，`20 RPS` 触发 `47%` CFS 限流，达标上限 **`15 RPS`** | 达标上限提升至 **`80 RPS`（5.3×）**；分词单请求核耗仅 **`6.92 ms/req`** | 发生显著**瓶颈反转**：`@100 RPS` 破线时分词器仅用 `0.70C`（`<18%`），瓶颈转为 APISIX 接收与解析 `2 MB` JSON（占 `3.96C`） |

在实验归因上需要客观说明一点：本次从旧 Go 服务切换到自研 Rust 服务，同时改变了三项变量——**计算路径**（从构造含偏移矩阵的完整训练向 `Encoding` 改为仅累加整数计数，图片从全量像素解压改为头部尺寸解析）、**并发缓存结构**（线程本地无锁计数缓存 + 消除内部 HTTP→gRPC 双跳序列化）以及**语言运行时**（零 GC 内存模型）。实验中未单独开发一套“专门在 Go 语言内重写无偏移仅计数 BPE 与图片头解析”的中间对照组，因此 `31 → 210 RPS` 衡量的是整套分词服务重构的端到端工程收益，不能简单等价为纯粹的语言运行时差距。

## 六、小结

通过重构独立的 Rust 原生分词微服务，我们在网关侧零代码改动的前提下完成了两项关键目标：

1. **恢复 100% 官方原生词表计量精度**：消除了 `tiktoken / 1.5` 静默回退在中文（高估 `+30% ~ +49%`）与代码/英文（低估 `-33% ~ -38%`）上的双向偏差，使长短上下文分池、并发在途 Token 限流与长度准入回到准确水位。
2. **彻底解除外部分词算力瓶颈**：常规 `8 KB` 请求的分词核耗从百毫秒级压降至 `1.22 ms/req`，`250 RPS` 下仅消耗 `0.31` 核，长文本 `128 KB` 告别 OOM，多模态图文容量提升 `5.3 倍`。

当外部分词服务的耗时与零计算空桩拉平后，全链路的稳态上限停在了 `180 ~ 210 RPS`（图 1 阶段 ④），此时 `4C` APISIX 网关容器自身的 CPU 成为了新的主导瓶颈。下一篇我们将进入 APISIX / OpenResty 内部，介绍如何在不干扰容器配额的前提下构建三层无盲区性能剖析与红蓝差分火焰图体系，并将单线程流式数据面一路推进至 `250 RPS`。
