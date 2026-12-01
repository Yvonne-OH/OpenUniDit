# 可选 PFS + BOS 混合读取

指定 launcher `scripts/train/train_giga_exp_stage_1_5b_qwen35_9b_tar.sh` 默认使用 `configs/stage_1_5b_qwen35_9b_tar.yaml`。新增 `dataset.bos_dataset.enabled: false`；未配置和 false 均选择原 `TarParquetDataset`，不读取 BOS 清单/凭证、不请求网络、不改索引指纹。现有 PFS、giga_dataset、synthetic_text_dataset 与 bucket 权重不变。

## 已配置的数据

- `center_taisu`：12 TAR / 1,192 张。
- `center_taisu_cap9b_history`：23 TAR / 92,300 张。

这是用户提供的两组 Taisu 路径，不代表已添加其他大数据源。清单包含 byte offset、size、图片 SHA256、caption 和原始尺寸，放在用户 PFS 的 `exp/giga_exp_image/bos_manifests/taisu_20261201/`，以内容哈希命名；YAML 记录清单 SHA256，运行时拒绝不一致。凭证仅配置私有文件路径，不写入仓库。

打开后，把 BOS 样本追加进现有 bucket pool，按有效样本数量混合；**不是固定 25% 或 50% BOS**。继续沿用原来 5% 放大上限、bucket batch、TAR 聚簇采样以及 ready-first 预取。PFS 图片仍走原读取函数。

## 容错边界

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
