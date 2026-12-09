# 下载加速记录

2026-12-09 在指定 4090 服务器对同一固定模型做分段测试。

| 路线 | 实测 |
| --- | --- |
| 远端 ModelScope 三路额外 Range 请求 | 约 3.3 MB/s |
| 同时运行中的原两路续传 | 约 2.9 MB/s |
| 合计 | 约 6.2 MB/s |
| Mac ModelScope | 5.3 MB/s，16 MiB 测试 |
| Mac Hugging Face 官方 CDN | 3.3 MB/s，16 MiB 测试 |
| Mac HF-Mirror | 2.4 MB/s，16 MiB 测试 |
| Mac 到服务器经 SSH | 1.46 MB/s，40.5 MB 测试 |
| 服务器到 Mac 经 SSH | 4.21 MB/s，40.5 MB 测试 |

官方 SDK 的 region 探测返回空值。该节点继续使用 ModelScope 公网下载。六路 Range 下载在 11:44:22 启动，继承第一片 4,024,528,896 字节、第二片 4,031,787,008 字节。每个 64 MiB 范围校验 HTTP 响应区间，并在写入后记录日志。两个完整文件校验 SHA-256。下载多个分片时共享链路带宽，第二片完成后剩余连接继续下载第一片。

[ModelScope 官方 SDK](https://github.com/modelscope/modelscope_hub)

后续低比特对照优先从相同的 GGUF 发布者选取，直接复用 SHA-256 完全一致的 PLE 分片，可节约约 11.52 GB 下载量。模型权重上传需等 192E 候选的实际推理和校验通过。账号已通过官方 API 的只读认证。

官方上传 SDK 有全局 LFS 内容复用逻辑。如果目标仓库的服务端确认 PLE 的现有 SHA-256 可复用，主文件之外约 11.52 GB 的 PLE 数据无需再次传输。正式上传后检查仓库可见性、逐文件字节和两个 GGUF 的服务端 SHA-256。

[官方 SDK 上传实现](https://github.com/modelscope/modelscope_hub/blob/main/src/modelscope_hub/_upload.py)
