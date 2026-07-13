+++
title = "SGLang"
date = "2026-06-25"
+++

# 创新点
sglang 推理引擎很大的一个创新点就是引入了 radix tree，这个结构相比 prefix hash table 的好处是：
1. 更细粒度的匹配。因为 radix tree 按照 token 粒度索引，因此在匹配时可以做到尽可能地最大匹配。这相对于类似于 paged attention 成 block 的设计来说，可以做到更大程度复用 kvcache。
2. 拥有了树结构之后，父子节点，共同祖先的关系就显而易见，那这样连续的共同祖先节点就可以压缩成一个节点存储，对多轮请求的 fork 也可以天然支持，因为这等价于一个节点的分裂操作。
3. 有利于指导淘汰策略，比如每次都是在所有叶子节点中考虑淘汰谁，这样可以使得公共祖先尽可能地被保留，确保 kvcache 被最大程度复用。
4. 有利于指导调度策略，比如那些拥有最长公共前缀的请求可以被优先调度。当然如何防止那些最长公共前缀短的请求，也是 future work。

# 进程架构
sglang 对外呈现的是 http server，基于 FastAPI Web 框架实现。启动的 http server 主进程，其中有个 TokenizerManager 的角色，负责响应请求以及 tokenization，之后会把请求通过 ZMQ 传递给 Scheduler 进程，这是核心推理逻辑运行的模块。Scheduler 会根据配置的并行度，比如 tp_size, dp_size 和 pp_size 来 fork 多个子进程，tp 通常是绑定到不同的 GPU 上，pp 是模型层次之间的划分，通过流水线来实现并发，dp 等于多个 replica，每个 dp worker 有一份完整的模型权重，当 dp_size > 1 时，首先会 fork 出一个 DataParallelController 子进程，然后再由 DataParallelController fork 出多个 dp worker。当推理任务执行完后，结果会由 DeTokenizerManager 由 token-id 转为实际的 text。最后，统一交给 TokenizerManager 所在主进程响应用户请求。

```mermaid
sequenceDiagram
  participant Client as HTTP client
  participant HTTP as HTTP server process
  participant Scheduler as Scheduler process(es)
  participant Detok as Detokenizer process

  Client->>HTTP: request
  HTTP->>HTTP: FastAPI / OpenAI adapter / TokenizerManager
  HTTP->>HTTP: tokenize, maintain rid_to_state
  HTTP->>Scheduler: ZMQ PUSH TokenizedGenerateReqInput
  Scheduler->>Scheduler: Scheduler -> TpModelWorker -> ModelRunner
  Scheduler->>Scheduler: model.forward + attention + sampler
  Scheduler->>Detok: ZMQ PUSH BatchTokenIDOutput
  Detok->>Detok: token ids -> text
  Detok->>HTTP: ZMQ PUSH BatchStrOutput
  HTTP->>HTTP: handle_loop wakes HTTP coroutine
  HTTP-->>Client: streaming chunk or JSON
```

## Scheduler
sglang 调度粒度是以 batch 进行的，batch 的大小是通过 max_running_requests 参数设置的，也就是每一轮允许同时处理的最大请求数量。

batch 的概念分为两种一个是 ScheduleBatch，一个是 ForwardBatch。ScheduleBatch 主要负责调度相关的信息，如用户请求状态，kvcache 管理，采样配置？logprobs?。ForwardBatch 主要负责模型推理相关的信息，如模型输入，模型输出，attention，sampler。ForwardBatch 通过 ScheduleBatch 中提供的信息进行初始化。Prefill 阶段每个请求的 input_ids 长度不尽相同，运算时会 flatten 成一个长序列，attention 运算时会 mask 掉请求边界之外的输入。Decode 阶段 running batch 中每个请求 token by token 产出，尽管每个请求 forward 计算时所需求的 kvcache 数量和上下文长度不同。

todo:
forward 计算时，不同请求 batch 怎么排布，如何跟 GPU 交互，这些需要再学习一下。

## KVCache
```mermaid
flowchart TD
    Req["Req / Scheduler"] --> Match["Radix match_prefix()"]
    Match --> Node["TreeNode / UnifiedTreeNode"]

    subgraph Tree["Radix Tree Metadata"]
        Node
        K["key: RadixKey<br/>压缩边上的 token_ids + extra_key"]
        V["value<br/>L1 GPU KV slot indices"]
        HV["host_value<br/>L2 host KV slot indices"]
        H["hash_value<br/>L3 per-page storage keys"]
        Ref["lock_ref / host_ref_counter<br/>hit_count / priority / timestamp"]
        Node --> K
        Node --> V
        Node --> HV
        Node --> H
        Node --> Ref
    end

    subgraph L1["L1: GPU memory"]
        GPUAlloc["TokenToKVPoolAllocator"]
        GPUPool["MHATokenToKVPool / MLATokenToKVPool / DSA"]
    end

    subgraph L2["L2: CPU host memory"]
        HostPool["HostKVCache<br/>MHATokenToKVPoolHost / MLATokenToKVPoolHost"]
    end

    subgraph L3["L3: storage backend"]
        Store["HiCacheStorage<br/>file / hf3fs / mooncake / nixl / eic / simm / aibrix"]
    end

    Node -- "value" --> GPUPool
    Node -- "host_value" --> HostPool
    Node -- "hash_value / prefix_keys" --> Store

    Ctrl["HiCacheController / HybridCacheController"]

    Ctrl -- "write(): D2H backup" --> HostPool
    GPUPool -- "backup_from_device_all_layer()" --> HostPool

    Ctrl -- "load(): H2D loadback" --> GPUPool
    HostPool -- "load_to_device_per_layer()" --> GPUPool

    Ctrl -- "write_storage(): H2L3 backup" --> Store
    HostPool -- "batch_set / batch_set_v1/v2" --> Store

    Ctrl -- "prefetch(): L3->H" --> HostPool
    Store -- "batch_exists + batch_get / v1/v2" --> HostPool

    Req --> Ctrl
```

### 分层模型
HiRadixCache 将不同分层的 KVCache 抽象成一棵 radix tree 统一管理。其中 TreeNode 中的 value 对应 GPU KV pool 里的 slot indices，host_value 对应 CPU host KV pool 里的 slot indices。hash_value 会统一映射到 L3 存储介质，L3 可以是任何实现了 HiCacheStorage 接口的存储系统，如本地磁盘、远端内存池等。KVCache 的相关操作由 HiCacheController 负责。

分层存储备份的策略主要有三种：
1. write through: 写 L1 的同时写 L2
2. write through selective: 命中次数达到阈值之后再备份到 L2
3. write back: 不主动备份，当 L1 满后卸载到 L2

```mermaid
classDiagram
direction LR

class TreeNode {
  +RadixKey key
  +Tensor value_gpu_indices
  +Tensor host_value_cpu_indices
  +List hash_value_storage_keys
  +int lock_ref
  +int host_ref_counter
  +int hit_count
  +float last_access_time
}

class RadixKey {
  +token_ids
  +extra_key
  +hash_page()
}

class HiRadixCache {
  +match_prefix()
  +insert()
  +evict()
  +write_backup()
  +init_load_back()
  +prefetch_from_storage()
  +check_prefetch_progress()
}

class HiCacheController {
  +write()
  +load()
  +start_loading()
  +write_storage()
  +prefetch()
  +terminate_prefetch()
  +evict_device()
  +evict_host()
}

class DeviceKVPool {
  +get_key_buffer()
  +get_value_buffer()
  +set_kv_buffer()
}

class TokenToKVPoolAllocator {
  +alloc()
  +free()
}

class HostKVCache {
  +alloc()
  +free()
  +backup_from_device_all_layer()
  +load_to_device_per_layer()
  +get_data_page()
  +set_from_flat_data_page()
}

class HiCacheStorage {
  +batch_exists()
  +batch_get()
  +batch_set()
}

TreeNode --> RadixKey : key
TreeNode --> DeviceKVPool : value
TreeNode --> HostKVCache : host_value
TreeNode --> HiCacheStorage : hash_value
HiRadixCache --> TreeNode : manages
HiRadixCache --> HiCacheController : delegates_transfer
HiCacheController --> TokenToKVPoolAllocator : allocate_l1
HiCacheController --> DeviceKVPool : l1_gpu
HiCacheController --> HostKVCache : l2_host
HiCacheController --> HiCacheStorage : l3_storage
```

### Radix Tree Node 存什么

| 字段 | 含义 |
| --- | --- |
| `key: RadixKey` | 压缩 radix 边上的 token 片段，不是完整 prefix |
| `value` | GPU KV pool 里的 slot indices，也就是 L1 索引 |
| `host_value` | CPU host KV pool 里的 slot indices，也就是 L2 索引 |
| `hash_value` | 每个 page 的 storage hash key，用来访问 L3 |
| `children` / `parent` | radix tree 结构 |
| `lock_ref` / `host_ref_counter` | 防止被 GPU/host eviction |
| `last_access_time` / `hit_count` / `priority` | eviction、write-through/selective 策略用 |
| `write_through_pending_id` | 异步 D2H/H2L3 写入时保护节点 |

一个很重要的点：value 和 host_value 都不是 KV tensor 本体，只是 KV pool 的位置索引。KV 本体分别在 GPU pool 和 host pool 中。

如果是 hybrid/unified cache，比如 full attention + SWA + Mamba，节点变成 UnifiedTreeNode，见 python/sglang/srt/mem_cache/unified_radix_cache.py:78。它把不同组件的数据放到 component_data 里，每个组件有 value/
host_value/lock_ref/host_lock_ref，定义在 python/sglang/srt/mem_cache/unified_cache_components/tree_component.py:61。FULL/SWA/MAMBA 会各自构造 PoolTransfer，但整体 L1/L2/L3 抽象不变。

### 请求命中路径
```mermaid
sequenceDiagram
    participant S as Scheduler / Req
    participant T as HiRadixCache
    participant C as HiCacheController
    participant G as L1 GPU KV
    participant H as L2 Host KV
    participant D as L3 Storage

    S->>T: match_prefix(RadixKey)
    T-->>S: device_indices + host_hit_length + last_node

    alt prefix already in L1
        S->>G: reuse prefix_indices directly
    else suffix exists only in L2
        S->>T: init_load_back(best_match_node, host_hit_length)
        T->>C: load(host_indices)
        C->>H: read host pages/layers
        C->>G: load_to_device_per_layer()
        T-->>S: append new GPU indices
    else suffix may exist in L3
        S->>T: prefetch_from_storage(req_id, last_host_node, new_tokens)
        T->>C: prefetch(host_indices, hash keys)
        C->>D: batch_exists + batch_get
        D-->>H: fill host KV pages
        T->>T: insert host-only nodes
        S->>T: later match sees L2 hit
    end
```

### 淘汰流程
L1: 淘汰时，如果 host_value 为空且不是 write_back policy，对应整个结点直接淘汰；如果 host_value 为空但 policy 是 write_back，device value 置空，缓存卸载 L2。如果 host_value 不为空，只淘汰 device 对应的 value，并保留 host_value 供后续 loadback。

L2: 淘汰时通常要找到 device value 也为空的节点，然后直接删除 radix tree 对应的整个节点。

L3: radix tree 不主动“管理”L3 的生命周期；它只保存能访问 L3 的 hash_value。真正往 L3 写 KV 的时机，是某个 node 已经完成 L1 GPU -> L2 host backup 之后，如果 storage backend 开启，就异步把 host 上的 KV page 写入 L3。

#### L1 GPU Eviction 流程
```mermaid
graph TD
  A["Cache miss or L2 loadback needs GPU KV slots"] --> B["Try allocate L1 GPU KV slots"]
  B -->|"success"| C["Continue with compute or loadback"]
  B -->|"fail"| D["HiRadixCache.evict(num_tokens)"]

  D --> E["Build heap from evictable_leaves"]
  E --> F["Pick lowest priority leaf node"]
  F --> G{"lock_ref > 0"}
  G -->|"yes"| F
  G -->|"no"| H{"host_value exists"}

  H -->|"yes"| I["L1 demotion: free GPU value"]
  I --> I2["node.value = None"]
  I2 --> I3["keep node.host_value"]

  H -->|"no"| J{"write_policy is write_back"}
  J -->|"yes"| K["write_backup: GPU to host"]
  K --> K2["set node.host_value"]
  K2 --> I

  J -->|"no"| L["regular eviction"]
  L --> L2["free node.value"]
  L2 --> L3["delete radix leaf"]

  I3 --> M{"enough tokens evicted"}
  L3 --> M
  M -->|"no"| F
  M -->|"yes"| N["Retry allocation or loadback"]
```

#### L2 Host Eviction 流程
```mermaid
graph TD
  A["Need L2 host KV slots"] --> B["Try allocate host slots"]
  B -->|"success"| C["Backup or prefetch continues"]
  B -->|"fail"| D["HiRadixCache.evict_host(num_tokens)"]

  D --> E["Build heap from evictable_host_leaves"]
  E --> F["Pick lowest priority host leaf"]
  F --> G{"node.value is None"}
  G -->|"no"| F
  G -->|"yes"| H{"host_ref_counter > 0"}
  H -->|"yes"| F
  H -->|"no"| I["free node.host_value"]
  I --> J["remove leaf from radix tree"]
  J --> K{"enough host tokens evicted"}
  K -->|"no"| F
  K -->|"yes"| L["Retry host allocation"]
```
