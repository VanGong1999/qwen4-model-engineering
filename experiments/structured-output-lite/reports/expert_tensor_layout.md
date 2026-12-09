# GGUF 专家张量布局

架构 `qwen4exp`。文件中的专家总宽度 256，Top-K 8。
含专家张量的层号共 41 层。量化类型、真实偏移与字节请查阅 `tensor_inventory.csv`。

| 分片 | 张量对齐 | 数据起点 | 逻辑文件字节 |
| --- | ---: | ---: | ---: |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 32 | 11,006,560 | 24,719,106,144 |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 32 | 192 | 11,520,258,240 |

| 区域 | Tensor payload (bytes) | 元素数 |
| --- | ---: | ---: |
| attention | 1,570,015,744 | 1,485,098,112 |
| other | 929,203,200 | 1,221,989,120 |
| ple | 11,562,364,928 | 20,501,487,616 |
| routed | 22,030,581,760 | 33,039,056,896 |
| shared | 136,192,000 | 129,058,816 |

独立 PLE 表 `per_layer_token_embd.weight` 采用 IQ4_NL，形状为 `128x160003584`，张量负载为 11,520,258,048 字节。

量化栈采用 GGML 最外侧专家维度。Router、Gate、Up 与 Down 使用统一保留集合。共享专家、Attention、PLE 和其他张量的量化负载按原始字节保留。

Router 的 GGML 形状为 `[2048,256]`，Gate 与 Up 为 `[2048,512,256]`，Down 为 `[512,2048,256]`。共享专家投影宽度为 512，使用单独的 sigmoid 门控。

| 层 | Attention | Router | Routed Gate / Up / Down | Shared Gate / Up / Down | Routed Bias / Scale |
| ---: | --- | --- | --- | --- | --- |
| 0 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 1 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 2 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 3 | Qwen Sparse Attention | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 4 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 5 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 6 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 7 | Qwen Sparse Attention | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 8 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 9 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 10 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 11 | Qwen Sparse Attention | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 12 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 13 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 14 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 15 | Qwen Sparse Attention | F32 | Q4_K / Q4_K / Q5_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 16 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 17 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 18 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 19 | Qwen Sparse Attention | F32 | Q4_K / Q4_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 20 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 21 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 22 | Gated DeltaNet | F32 | Q4_K / Q4_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 23 | Qwen Sparse Attention | F32 | Q4_K / Q4_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 24 | Gated DeltaNet | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 25 | Gated DeltaNet | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 26 | Gated DeltaNet | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 27 | Qwen Sparse Attention | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 28 | Gated DeltaNet | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 29 | Gated DeltaNet | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 30 | Gated DeltaNet | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 31 | Qwen Sparse Attention | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 32 | Gated DeltaNet | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 33 | Gated DeltaNet | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 34 | Gated DeltaNet | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 35 | Qwen Sparse Attention | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 36 | Gated DeltaNet | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 37 | Gated DeltaNet | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 38 | Gated DeltaNet | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 39 | Qwen Sparse Attention | F32 | Q5_K / Q5_K / Q6_K | Q8_0 / Q8_0 / Q8_0 | 无 |
| 40 | Qwen Sparse Attention（MTP） | F32 | Q5_K / Q5_K / Q5_K | Q5_K / Q5_K / Q5_K | 无 |
