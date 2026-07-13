+++
title = "DeepSeek Notes"
date = "2026-06-30"
math = true
+++

# DeepSeek Notes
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

## Trained Weights And KV Cache/States
Deepseek 的注意力机制要比经典的 MHA/GQA/MQA 更加复杂。其中还涉及到压缩和 topk indexer，这些结构都有单独的被训练出来的参数。以下便是对所有训练出的参数种类的梳理。（下述符号均参考 deepseek v4 原文中的写法，[dpskv4 link](https://arxiv.org/html/2606.19348v1)）

1. Attention Queries: $W_Q$
2. Uncompressed KV: $W^{aKV}, W^{bKV}$，deepseek v4 使用的是 shared kv 向量，这里的 a, b 是分别计算当前窗口和上一个窗口两个 KV 向量的权重。计算结果为 $C^a, C^b$
3. CSA Compressor: $W^{aZ}, W^{bZ}$ 用于计算压缩权重 $Z^a, Z^b$，相关参数还有 bias 参数：$B^a, B^b$。
4. CSA Indexer Compressor: 多头 Queries 相关权重：$W^{DQ}, W^{IUQ}$，一个计算 queries 权重，一个为多头 queries 的 projection 权重；$W^w$ 为 indexer 参数，用于和 hidden states 计算出 indexer 的权重，进而计算出每个 token 对应的分数。计算出的分数为：$I_{t,s}$
5. CSA Indexer KV:
6. CSA KV: 3 计算出的结果会经过 $Softmax_{row}$ 计算出 logits 然后经过和 2 中结果的 Hadamard product（逐元素相乘）得到压缩后的 KV $C^{Comp}_i$。再通过 4 中得到的分数选出的 topk $C^{SprsComp}_i$ 即为 CSA 对应的 KV Cache
7. HCA Compressor:
8. HCA KV:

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
\newline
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
C^{Comp}_i = \sum_{mi}^{m(i+1)-1} C^{a} \odot S^{a}_i + \sum_{m(i-1)}^{mi-1}C^{b} \odot S^{b}_i
$$

Where $C^{Comp}_i \in \mathbb{R}^{c}$. Hence for $n$ tokens, we will get $\frac{n}{m}$ compressed KV entries.