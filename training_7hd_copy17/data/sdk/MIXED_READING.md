> 2026-12-02: New default async policy is `pfs_backed`: decoded BOS only, PFS fallback, finite quotas and early completion. See [PFS_BACKED_BOS.md](PFS_BACKED_BOS.md). The fixed-quota async results below describe the older policy. Both production enable switches remain false.

# 可选 PFS + BOS 混合读取

指定 launcher `scripts/train/train_giga_exp_stage_1_5b_qwen35_9b_tar.sh` 默认使用 `configs/stage_1_5b_qwen35_9b_tar.yaml`。新增 `dataset.bos_dataset.enabled: false`；未配置和 false 均选择原 `TarParquetDataset`，不读取 BOS 清单/凭证、不请求网络、不改索引指纹。现有 PFS、giga_dataset、synthetic_text_dataset 与 bucket 权重不变。

## 已配置的数据

- `center_taisu`：12 TAR / 1,192 张。
- `center_taisu_cap9b_history`：23 TAR / 92,300 张。

这是用户提供的两组 Taisu 路径，不代表已添加其他大数据源。清单包含 byte offset、size、图片 SHA256、caption 和原始尺寸，放在用户 PFS 的 `exp/giga_exp_image/bos_manifests/taisu_20261201/`，以内容哈希命名；YAML 记录清单 SHA256，运行时拒绝不一致。凭证仅配置私有文件路径，不写入仓库。

打开后，把 BOS 样本追加进现有 bucket pool，按有效样本数量混合；**不是固定 25% 或 50% BOS**。继续沿用原来 5% 放大上限、bucket batch、TAR 聚簇采样以及 ready-first 预取。PFS 图片仍走原读取函数。

## 同步缓存模式（async关闭）的容错边界

- 同 TAR 的相邻样本最多 128 张 / 16 MiB 合并 Range；单张大图例外，硬上限 64 MiB。
- 同节点共享本地 `/tmp` 块缓存（默认 2 GiB），原子发布、条带锁去重、有界淘汰；每次切片均核对图片 SHA256。损坏缓存清理后重新下载；远端内容哈希错误不用于训练。
- 每节点最多 8 个下载，重试带随机退避；默认最多 4 次，socket 超时 8 秒，恢复预算 40 秒，父进程隔离读取硬截止 45 秒。
- 对 408/429/500/502/503/504、连接断开、读取超时和截断重试。401/403/404/416、证书/路由不匹配、数据哈希错误快速失败。
- 不静默替换成 PFS，不无声丢弃 BOS 样本。超出恢复预算后走现有多 rank fatal 同步，在 backward 前协调停止；长时间断网不会无限挂住。从最后已保存 checkpoint 恢复，不会自动保存失败步。
- BOS 重试由 BOS 层独立管理；不会再由旧 persistent decoder 额外重放整次请求。关闭 BOS 时原解码器的 timeout/fallback 路径保持原样。
- `cache_dir/events.jsonl` 记录下载耗时、字节、peer、重试和缓存损坏事件，日志上限约 8 MiB。事件不包含签名 URL 或密钥。

## 启用与恢复

本次保持 false，未重启正式训练。实际启用请创建新的数据运行（独立 output、从所选模型权重初始化、明确数据从头的策略）。不要在正在恢复旧数据游标的配置中只翻转开关。

BOS 打开时，sampler signature 加入整个混合索引的 fingerprint；同一清单可按现有 ready-first cursor 精确续读。BOS/PFS 清单、桶设置或卡数变化导致游标不兼容时，拒绝按旧 step 猜测位置。关闭 BOS 的签名和原有恢复策略保持不变。

内网仍使用 `connection` 中的 endpoint/route/connect_ip/tcp_mss/path_style；公网默认 HTTPS。支持 RFC1918、链路本地以及平台的 100.64.0.0/10 CGNAT 私网地址。没有自动公网/内网回退；私网性能须在目标环境另验收。

## 验证命令

```bash
python -m unittest discover -s data/sdk/tests -v
python -m unittest discover -s tests -p 'test_bos*.py' -v
python -m pytest -q tests/test_frozen_tar_signature.py tests/test_persistent_tar_reader.py \
  tests/test_tar_io_gate.py tests/test_tar_locality.py tests/test_tar_locality_resume.py \
  tests/test_ready_data_stream.py tests/test_data_cursor_start.py
```

已覆盖关闭开关的类/构造参数、索引与采样序列一致性；真实 Dataset + DataLoader + 隔离子进程读取 16 张图片；真实本机 HTTP 503/403/损坏/挂起故障；两个 Gloo rank 在 backward 前同步停止；BOS 清单变化时拒绝不精确续读。

## 256 卡需求测试

实际 YAML 各桶每卡 batch 8，累积 2。以 3 秒/更新为目标：`256 × 8 × 2 / 3 = 1365.33 张/s`。

`python -m data.sdk.benchmark_mixed --runtime <非密钥runtime.json> --output <共享结果目录> --nodes 32 --workers 8 --samples 256 --batch 8 --accum 2 --step-seconds 3`

以 32 CPU 副本 × 8 进程模拟 256 路；RANK 是平台注入的副本编号。使用相同 BOS 容错、共享块缓存与真实解码，32 样本有界预取。正常/注入故障两轮使用独立空缓存，样本在逻辑 rank 间不重复；故障轮注入 503、超时和延迟。消费节拍不允许在 I/O 等待后加速追赶。该测试没有 GPU 前后向或梯度通信，物理节点数须以平台 pod placement 为准，不能将 32 副本称为 32 台机器。

正式验收还需要真实 32 节点、生产混合大图/长稳窗口与全局 step 同步。短测零错误只能证明本轮恢复成功，不能保证公网长期可用。

## 2026-12-02 压测结果与结论

最终有效测试均使用生产 YAML 相同的 2 GiB 节点缓存，各轮从独立空缓存开始。32 副本实际被调度到 **3 台物理机**；没有 GPU 训练。

| BOS 供数占比假设 | 轮次 | 成功图片 | 未恢复错误 | 需求 图片/s | 按最慢消费窗口折算 图片/s | 最坏累计读等待/路 |
|---|---|---:|---:|---:|---:|---:|
| 100% | 正常 | 65,536 | 0 | 1,365.3 | 1,249.1 | 4.63 s |
| 100% | 故障注入 | 65,536 | 0 | 1,365.3 | 1,251.1 | 4.55 s |
| 25% | 正常 | 32,768 | 0 | 341.3 | 323.8 | 5.94 s |
| 25% | 故障注入 | 32,768 | 0 | 341.3 | 306.2 | 11.77 s |

每个故障轮注入 32 次 503、32 次超时、32 次 1 秒延迟，均恢复。100% 组各轮消费约 52.4 秒；25% 组约 101.2/107.0 秒。吞吐列不含预热，但包含消费过程的 I/O 等待；不是 GPU 实际 samples/s，也不是线路峰值。各轮冷启动预取最慢约 17.2、37.9、43.3、46.0 秒。消费节拍不允许在停顿后加速追赶；未模拟梯度通信和逐 step 全局同步，因此真实全局 straggler 代价仍可能更大。

**结论：功能与故障恢复通过；稳定 256 卡 × 每卡8 × 累积2 / 3秒 的性能验收未通过，继续默认关闭。** 25% 是额外的供数负载假设，YAML 没有设置固定 25% 混合权重；这组也没有同时压测剩余 PFS 数据。当前清单的 BOS 图片平均约45KB，不能外推至所有大图。

有效任务：
- `bos-mixed-supply256-20261202-000852`
- `bos-mixed25-supply256-20261202-001628`

结果在 `/home/jovyan/pfs/users/zhanqian.wu/exp/giga_exp_image/<任务名>/summary.json`、`results/`。首轮结束屏障不完整、另一轮32MiB缓存与生产配置不一致，均不作为最终验收依据。

后续应在真实32节点验证共享公网出口，优先评估对“已确定将消费的块”做更深的原始字节预取或中心专线，不能仅凭带宽扩容、平均吞吐和零失败就启用全量BOS。

## 2026-12-02：PFS 优先的异步 BOS 本地缓存

本次新增模式仍默认关闭：

```yaml
dataset:
  bos_dataset:
    enabled: false
    # connection / sources / credentials_file / retry options remain above
    cache_dir: /tmp/giga-bos-mixed-cache
    cache_bytes: 2147483648
    concurrency_per_node: 8
    async_prefetch:
      enabled: false
      lookahead_batches: 128
      ready_queue_batches: 4
      max_pfs_streak: 8
      max_download_rounds: 3
      retry_cooldown_seconds: 2
training:
  ready_data_pipeline: true
  num_workers: 2
```

启用时需要同时打开两个 enabled。`bos_dataset.enabled=false` 时不构造 BOS 数据集、不读取清单/凭证、不运行预取进程，原 PFS 路径保持原样。BOS 开、async 关时仍走已有同步缓存模式。

### 数据流和公平性

原 BucketBatchSampler → 带 `(epoch, original_batch_id)` 的固定请求 → 最多128批元数据前瞻 → PFS优先队列 / 独立BOS下载进程 → 仅READY请求进入解码worker → 有界RAM预取 → 训练。

- 每个 rank 保留原采样器分给它的**整个批次与样本集合**，包括借图目标桶。只改变批次到达顺序，不按网络速度增删 BOS 配额，也不额外抽 PFS 填空。
- PFS优先限于前瞻窗口，不扫描并保存整轮巨大的计划。连续派发8个PFS批次后，若有已就绪BOS批次就派发一个，避免BOS饿死；BOS未就绪时继续PFS。
- 窗口内没有PFS且BOS未就绪时会等待；PFS配额耗尽同样等待。提高窗口能覆盖更深尾部，但不能消除持续供给不足。
- 沿用原 weighted sampler 的配额和尾批策略。它原本可能有wrap/borrow重复，异步调度保证**不新增重复或超配额**，不宣称改变后每张图恰好一次。
- 当前按已有128图/16MiB范围块预取，不强制下载可能数GiB的整个TAR。一个下载进程/rank，节点下载锁仍限制8并发；请求超时由父调度器强制终止下载进程，PFS解码worker不会被网络占用。

### 缓存容量和消费状态

每个rank在cache_dir下创建独立临时缓存，容量为cache_bytes / LOCAL_WORLD_SIZE。8卡节点默认每rank256MiB，避免别的rank淘汰尚在使用的READY块。整批所需块一次性预留容量，防止半批各占一部分缓存后互相等待；单批超过预算会明确报错。相同rank的多个请求共享块引用计数。此上限针对本任务的块缓存，其他任务或原同步缓存不计入其中。

状态分为“计划内 → 下载中 → READY → 解码派发 → 已解码 → 训练已领取 → checkpoint确认”。其中前六项可能仍需要在恢复时重放：

- 只有训练线程调用next_batch才推进原ready-first cursor；网络预取和解码不推进。
- checkpoint沿用每rank的原请求ID、已消费前缀和离散区间；pending validation/text lookahead会从保存状态中撤回。
- 缓存引用持续到**全部引用该块的已派发解码结果回到主进程**。这时图片张量已在RAM，原始字节块可删；尚未训练的RAM批次仍不算已消费。
- 崩溃后从最后checkpoint重放未确认请求，必要时重新下载。下载完毕绝不等同于已经训练，删除缓存也绝不使游标前移。
- 缓存目录由所有者文件锁保护，启动时只回收本功能遗留且无人持锁的目录。只删本地临时缓存，不删除PFS或BOS原始TAR。

为保证固定配额，**开启async时PFS和BOS都不做坏图随机替代**。403、404、远端哈希不符、缓存异常、解码失败和超出后台恢复上限均按fatal传播，由现有训练collective在backward前协调停止。临时网络故障允许后台重试，未耗尽配额不会被悄悄标为完成。

### 监控与检查

训练日志打印`bos_async step=...`，SwanLab通过现有monitor通路记录`data/bos_async_*_rank0`：

- pending_batches、ready_blocks、reserved_bytes：当前窗口积压和原始字节缓存状态。
- pfs_batches、bos_batches、planned_batches：本epoch累计派发/计划计数；派发不是checkpoint消费。
- retry_rounds、downloaded_blocks、evicted_blocks、peak_reserved_bytes：后台恢复和缓存生命周期。

这些是明确标注的rank0指标，不是全局最慢rank指标。全rank消费状态仍保存在checkpoint。事件日志位于临时rank缓存内，关闭时清理；训练日志中的汇总持续保留。

测试命令：`python -m unittest discover -s tests -p 'test_bos*.py' -v`。新测试包含慢BOS下PFS先行、有限配额、跨epoch、checkpoint/pending重放、四rank原请求逐项对照、失败不替代、后台重试、硬截止、缓存引用与崩溃回收。另以实际WallpaperCrawl PFS和中心BOS各8张通过完整BosReadyDataStream及原图像变换路径，未进行模型更新。

下载子进程使用独立SDK入口，不重新导入训练主程序；意外退出与网络硬截止分别报告。训练父进程崩溃时，解码worker检查真实所有者PID并终止自己的解码子进程，不在孤儿队列上无限等待，避免缓存所有权锁遗留。

### 异步最终供数对照

任务 `bos-async-v3-mixed256-20261202-013809`，已Succeeded。32 CPU容器、256路消费者，实际3台物理机。每路512张，固定384 PFS +128 BOS；每轮131,072张，三轮共393,216张，全部完成配额且无未恢复错误。PFS为Pexels 40个TAR，BOS为上述Taisu清单。统一解码到256²，只模拟供数与1.5秒/microbatch消费，不含GPU或逐step全局同步。

| 方案 | 最慢消费窗口 | 按最慢路折算总图片/s | 最慢预热 | 最坏一路累计读等待 | 含预热/屏障端到端最长 |
|---|---:|---:|---:|---:|---:|
| 同步缓存＋故障 | 117.18s | 1118.5 | 52.51s | 21.1737s | 171.72s |
| 异步正常 | 96.02s | 1365.0 | 0.96s | 0.0061s | 99.13s |
| 异步＋故障 | 124.02s | 1056.9 | 0.97s | 28.0092s | 127.10s |

需求为1365.3张/s。正常异步轮接近该节拍；异步故障轮的消费速度仍未达标，且低于本轮同步故障对照，不能据此宣称所有场景都更快。异步启动更早，端到端最长时间较短，但这一短测没有GPU训练，PFS/OS页缓存未清理，不将差值作为生产提速承诺。

同步故障轮注入32次503、32次超时、32次8秒延迟；异步故障轮为32、32、34次，额外两次来自下载进程重建后的测试注入。异步rank峰值预留缓存约25.8MiB，低于配置256MiB。测试采取固定配额，因此PFS用尽后会等待BOS尾部；未通过增加PFS次数掩盖等待。

14项异步专项与89项原PFS/SDK回归通过，BOS全套与实际图片集成读取通过；launcher GIGA_CHECK_ONLY预检通过。生产BOS和async开关继续保持false，未启动或重启GPU训练。

排除记录：`bos-async-mixed256-20261202-012041` 的短测正常异步轮有1路未完成且缺少详细失败码，不作性能验收通过；`bos-async-v2-mixed256-20261202-013120` 存在压测工具故障字段和测试worker模块名问题，整轮作废。最终v3修正了测试入口并核对了实际注入计数。
