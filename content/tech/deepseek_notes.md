+++
title = "DeepSeekV4 Notes"
date = "2026-06-30"
math = true
+++

## Attention 类型
首先要说明的，Deepseek 采用的是 Shared Key-Value Multi-Query Attention，即 K V 共享一个状态。它有三种 attention 种类：
- CSA (Compressed Sparse Attention)：压缩稀疏 Attention，在注意力计算时，仅选取 topk 个 KV 参与运算。topk 的选取依赖于模型训练的 csa indexer，这也是它稀疏的含义所在。该层 compress_ratio = 4, 以每 4 个token 压缩成一个候选的 kv cache entry。
- HCA (Highly Compressed Attention)：相比 CSA，只是压缩程度更高, compress_ratio = 128，attention 计算时仍然 attend 到全量的 kv。
- SWA (Sliding-Window Attention)：attention 计算时只 attend 一个固定窗口大小的 kv，而且对应的是 dense kv，不压缩。CSA, HCA 都会保留最近 window size 的 uncompressed token，作为压缩信息的补偿。

## KVCache 种类
Deepseek 因为它特殊的 attention 机制，有七种 kvcache 种类。这七种 kvcache 可以分为两大类，一类是 full，一类是 SWA。full 类型则类似于经典的 full attention，query 对应之前所有的上下文的 kvcache 都会存储下来。SWA 则只保留固定窗口大小的 kvcache。
- CSA KV：每 4 个 token 压缩出来的 kv cache
- HCA KV：每 128 个 token 压缩出来的 kv cache
- CSA State：计算 CSA KV 的临时数据，主要是 kv raw + score raw + ape. CSA State 的计算不仅依赖于当前 4 个 raw kv，还依赖前 4 个 raw kv，也就是 overlap = 1 的概念。因此 CSA State 是有复用价值的。
- HCA State：类似于 CSA State, 用于计算 HCA KV。HCA State 通常只存在 GPU 中，不会卸载出来供后续复用。因为它没有 overlap，计算时也只需要当前 128 个 raw kv。之后继续计算时可以从上一个完整的 128 block 开始重新计算。
- Indexer KV：用于 csa topk 选取的 kv cache
- Indexer State：indexer 内部也有压缩，因此也会存储 state
- SWA KV：SWA 层的 kv cache，固定窗口大小，计算时不需要所有上下文。

## Attention 计算详解
### CSA
$
H \in \mathbb{R}^{n \times d},
W^{aKV} \in \mathbb{R}^{d \times c},
W^{bKV} \in \mathbb{R}^{d \times c},
W^{aZ} \in \mathbb{R}^{d \times c},
W^{bZ} \in \mathbb{R}^{d \times c}
$,

where $n$ is the number of input tokens, $d$ is the hidden size, $c$ is the head demention.

$$
C^{a} = H \cdot W^{aKV},
C^{b} = H \cdot W^{bKV}
$$

$$
Z^{a} = H \cdot W^{aZ},
Z^{b} = H \cdot W^{bZ}
$$

$C$ is the uncompressed KV entries, $Z$ is the compression weights. The score of each uncompressed KV entries are computed as follows:

$$
[S^{a}_{mi:m(i+1)-1}; S^{b}_{m(i-1):mi-1}] =
\mathrm{Softmax_{row}}([Z^{a}_{mi:m(i+1)-1} + B^{a}; Z^{b}_{m(i-1):mi-1} + B^{b}])
$$

Where $B^a, B^b \in \mathbb{R}^{m \times c}$ are the bias of compression weights, $S^{a}, S^{b} \in \mathbb{R}^{c}$ are the scores of each entry. The final compressed KV entries are calculated as follows:

$$
C^{Comp}_i = \sum_{j=mi}^{m(i+1)-1} C^{a}_j \odot S^{a}_j + \sum_{j=m(i-1)}^{mi-1}C^{b}_j \odot S^{b}_j
$$

Where $C^{Comp}_i \in \mathbb{R}^{c}$. Hence for $n$ tokens, we will get $\frac{n}{m}$ compressed KV entries.

### Lightning Indexer
The Indexer is situated at the same layer with CSA, and it actually help find the topk compressed KV entries. Moreover, it uses a similar structure with CSA to calculate the score of each compressed KV entry. The scores are computed as follows:

$$
K^I_a = H \cdot W^I_{aKV},
K^I_b = H \cdot W^I_{bKV}
$$

$$
Z^I_{a} = H \cdot W^I_{aZ},
Z^I_{b} = H \cdot W^I_{bZ}
$$

where
$
W^I_{aKV} \in \mathbb{R}^{d \times c^I},
W^I_{bKV} \in \mathbb{R}^{d \times c^I},
W^I_{aZ} \in \mathbb{R}^{d \times c^I},
W^I_{bZ} \in \mathbb{R}^{d \times c^I}
$
, $c^I$ is the output dimension of indexer.

Therefore the Indexer compressed KV entries $ K^{IComp}_i \in \mathbb{R}^{c^I} $ are calculated as follows:

$$
[S^I_{a, mi:m(i+1)-1}; S^I_{b, m(i-1):mi-1}] =
\mathrm{Softmax_{row}}([Z^{I}_{a, mi:m(i+1)-1} + B^I_{a}; Z^{I}_{b, m(i-1):mi-1} + B^I_{b}])
$$

$$
K^{IComp}_i = \sum_{j=mi}^{m(i+1)-1} C^I_{a,j} \odot S^{I}_{a, j} + \sum_{j = m(i-1)}^{mi-1}C^I_{b, j} \odot S^{I}_{b, j}
$$

Indexer uses a projection layer to lower the dimension of hidden states and get the specific latent states, and then uses the latent states to get multiple queries for each token:

$$
\textbf{c}^Q_t = \textbf{h}_t \cdot W^{DQ}
$$

$$
[\textbf{q}^I_{t, 1}; \textbf{q}^I_{t, 2}; ...; \textbf{q}^I_{t, n^I_h}] = \textbf{q}^I_t = \textbf{c}^Q_t \cdot W^{IUQ}
$$

where
$
\textbf{c}^Q_t \in \mathbb{R}^{d_c},
W^{DQ} \in \mathbb{R}^{d \times d_c},
W^{IUQ} \in \mathbb{R}^{d_c \times c^In^I_h}
$
, $d_c$ is the dimension of latent states, $n^I_h$ is the number of queries. Based on all the results above, the score of block $s$ at the position of token $t$ will be:

$$
[w^I_{t,1}; w^I_{t,2}; ...; w^I_{t,n^I_h}] = \textbf{w}^I_t = \textbf{h}_t \cdot W^w
$$

$$
I_{t, s} = \sum_{i=1}^{n^I_h} w^I_{t, i} \cdot \mathrm{ReLU}(  \textbf{q}^I_{t, i} \cdot K^{IComp}_s )
$$

Therefore, the final KV entries used for attention calculation of token $t$ is selected by the topK $I_{t,s}$ 's:

$$
C^{SprsComp}_t = \{ C^{Comp}_s | I_{t,s} \in \text{Top-k}(I_{t,:}) \}
$$

### CSA's Shared KV MQA
DeepseekV4 uses the same key and value.

$$
[q_{t,1}; q_{t,2};...; q_{t,n_h}] = \textbf{q}_t = \textbf{c}^Q_t W^{UQ}
$$

$$
\textbf{o}_{t,i} = \text{CoreAttn}(\text{query} = q_{t, i}, \text{key} = C^{SprsComp}_t, \text{value} = C^{SprsComp}_t)
$$

where $ W^{UQ} \in \mathbb{R}^{d_c \times cn_h} $. To prevent the output of CoreAttn from being two large, deepseek v4 uses Grouped Output Project to down-grade the output dimension. What's more, it uses Attension Sink as well.

### HCA
HCA is a simpler version of CSA: there is no top-k indexer and it only compresses the current $m'$ tokens. For

$
W^{KV} \in \mathbb{R}^{d \times c},
W^{Z} \in \mathbb{R}^{d \times c}
$

$$
C = H W^{KV}, Z = H W^Z
$$

$$
S_{m'i:m'(i+1)-1} = \mathrm{Softmax_{row}}(Z_{m'i:m'(i+1)-1} + B)
$$

$$
C^{HComp}_i = \sum_{j=m'i}^{m'(i+1)-1} C_j \odot S_{j}
$$

Where $C^{Comp}_i \in \mathbb{R}^{c}$

### HCA's Shared KV MQA
Almost the same as the CSA's.

$$
\textbf{c}^Q_t = \textbf{h}_t W^{DQ}
$$

$$
[q_{t,1}; q_{t,2};...; q_{t,n_h}] = \textbf{q}_t = \textbf{c}^Q_t W^{UQ}
$$

$$
\textbf{o}_{t,i} = \text{CoreAttn}(\text{query} = q_{t, i}, \text{key} = C^{Comp}_t, \text{value} = C^{Comp}_t)
$$

### SWA
For the current input $h_t \in \mathbb{R}^{d}$, the uncompressed KV entries are calculated as follows:

$$
U_i = \mathrm{RMSNorm}( h_i W^{SWA}_{KV} ) \in \mathbb{R}^{c}
$$

The last 64 dimensions of $U_i$ goes with RoPE. Then we need a window-size number of compressed KV entries, for query tokne $t$:

$$
\mathcal{W}_t = \{ U_i | max(0, t-127) \leq i \leq t \}
$$

Then $\mathcal{W}_t$ will go with each layer's compressed KV entries to calculate the final attention score.

for CSA:

$$
\mathcal{A}^{CSA}_t = \mathcal{W}_t \cup C^{SprsComp}_t
$$

for HCA:

$$
\mathcal{A}^{HCA}_t = \mathcal{W}_t \cup C^{HComp}_t
$$

And the MQA calculation:

$$
\textbf{o}_{t,i} = \text{CoreAttn}(\text{query} = q_{t, i}, \text{key} = \mathcal{A}_t, \text{value} = \mathcal{A}_t)
$$

## Trained Parameters And KV Cache/States

这里需要区分三类对象：

- **Trained parameters** 是训练后固定、被所有请求共享的模型参数；
- **KV cache** 保存已经形成的 KV entry，可在后续 token 的 attention 中直接复用；
- **State** 是每条序列独有的增量压缩状态，只保留尚未完成压缩的 tail，以及 CSA overlap 所需的上一块数据。

### 不进入 KV cache 的计算路径

- **Common query & output path**：包含 $W^{DQ}, W^{UQ}$、query RMSNorm scale、grouped output projection weights 和 attention sink。CSA、HCA 和纯 SWA 层都会使用这些参数，但 query 与 attention output 都只是当前 forward 的临时 activation。
- **Lightning Indexer query & score**：包含 $W^{IUQ}, W^w$，并复用 common query path 的 $W^{DQ}$ 和 query RMSNorm scale。它产生当前 query 的 $q^I_{t,h}$、$w^I_{t,h}$、$I_{t,s}$ 与 top-k indices；这些都是临时 activation 或 selection result，不属于 KV cache。

RoPE 频率同样不会进入 KV cache，而且不是 trained parameter。

### 七类 KV cache / State

| 模块 / 运行时存储 | 相关 trained parameters | 实际保存或产生的内容 | 生命周期与说明 |
| --- | --- | --- | --- |
| CSA main KV | $W^{aKV}, W^{bKV}, W^{aZ}, W^{bZ}, B^a, B^b$；compressed-KV RMSNorm scale | 所有已完成压缩块的 $C^{Comp}_i$ | 属于可增长的主 KV cache。实现中实际缓存的是经过 RMSNorm、partial RoPE 和量化后的 entry。$C^{SprsComp}_t$ 只是按当前 query 的 top-k index 从该 cache gather 出来的结果，不是一份独立 cache。 |
| CSA compressor state | 无新增参数；复用上一行的 compressor parameters | 上一完整块与当前未完成 tail 中、下一次压缩仍需要的 $C^a,C^b$ 及 $Z^a+B^a,Z^b+B^b$ | 属于 fixed-size per-sequence state。由于 overlap，需要保留上一块；当前块凑满 $m$ 个 token 后生成一个 $C^{Comp}_i$，并滚动更新 state。 |
| CSA indexer KV | $W^I_{aKV}, W^I_{bKV}, W^I_{aZ}, W^I_{bZ}, B^I_a, B^I_b$；indexer-KV RMSNorm scale | 所有已完成压缩块的 $K^{IComp}_i$ | 与 CSA main KV 一一对应，供 Lightning Indexer 打分。实现中还会做 partial RoPE、Hadamard rotation 和低精度量化。 |
| CSA indexer state | 无新增参数；复用上一行的 indexer compressor parameters | 上一完整块与当前未完成 tail 中的 $K^I_a,K^I_b$ 及 $Z^I_a+B^I_a,Z^I_b+B^I_b$ | 与 CSA compressor state 一样有 overlap，也是 fixed-size per-sequence state。原式中的原始 indexer entry 应记作 $K^I$，不是 $C^I$。 |
| HCA KV | $W^{KV}, W^Z, B$；compressed-KV RMSNorm scale | 所有已完成压缩块的 $C^{HComp}_i$ | 属于可增长的主 KV cache；每 $m'$ 个 token 产生一个 entry，不使用 indexer。实现中同样缓存经过 RMSNorm、partial RoPE 和量化后的 entry。 |
| HCA compressor state | 无新增参数；复用上一行的 compressor parameters | 当前未完成 tail 的 $C$ 与 $Z+B$ | HCA 没有 overlap，因此最多只需保留 $m'-1$ 个尚未压缩的 token state；凑满 $m'$ 后即可生成 $C^{HComp}_i$ 并清空 tail。 |
| SWA KV | $W^{SWA}_{KV}$；SWA-KV RMSNorm scale | 最近 $n_{win}$ 个 uncompressed KV entries，即 $\mathcal{W}_t$ | 属于 fixed-size per-sequence state，通常以 ring buffer 更新。它既存在于纯 SWA 层，也作为 CSA/HCA 层的 local branch。 |

因此，按运行时存储种类计数仍然是七类：CSA main KV、CSA state、CSA indexer KV、CSA indexer state、HCA KV、HCA state 和 SWA KV。$B^a,B^b,B^I_a,B^I_b,B$ 都是 learnable positional biases，应归入 trained parameters，而不是 State。

参考：[DeepSeek-V4 Technical Report](https://arxiv.org/abs/2606.19348) §2.3、§3.5.1，以及 [官方 inference implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/model.py)。
