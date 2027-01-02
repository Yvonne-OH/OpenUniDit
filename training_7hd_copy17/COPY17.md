# copy17 主训交接

从仓库根目录使用 scripts/train/ib_guard_7hd_copy17.py，保留既有 thirdparty 和 configs/zero2_qwen35_9b_dense_160.json。每个节点从受保护的现场配置或环境取得 SwanLab 凭据，沿用原项目与 output 下 swanlab/run.json。仅支持 32×8 卡、ZeRO-2 BF16、完整 state 严格续训。禁止 init、纯权重恢复和降级数据游标。

后续版本见 [copy32 复盘与恢复检查](../docs/copy32_training_recovery.md)。出现连续替代链后必须保留兼容读取器，不可直接回退旧版。

## 两个独立开关

在 configs/stage_1_5b_qwen35_9b_tar_7hd_copy17.yaml 的 training 中设置布尔值，copy32 的公开模板分别为 false 和 true。下次用完整 state 启动时生效。

- overlap_second_micro_cpu_plan 仅在两微批更新的最后一个微批预取下一步时，让 CPU 分词和排序与当前前向重叠。主线程保留取数和 CFG 抽样，Qwen 派发前等待结果。设 false 恢复原前台预取。
- async_snapshot_export 在同步完成 DS、游标、FP32 EMA 分片和清单后发布 state/latest。rank 0 使用独立 CPU 子进程从已保存快照生成模型和 EMA，单执行方、单线程计算、地址空间上限 48 GiB。下一个保存点反压，末尾等待，单轮等待预算 1800 秒，超时杀子进程并限时回收。失败见 EXPORT_FAILED、EXPORT_TIMEOUT 或 EXPORT_EXIT，末尾重试一次，仍失败会显式报错。设 false 恢复同步导出。

## 迁移与回退

- 检查 checkpoints/state/step-N/export-v1.json 与 export.done 的 generation。未完成代会保留，开启异步后启动及保存时扫描 PFS 和 NFS 补导。关闭开关期间不补导。旧同步 state 无此清单，仍按原策略清理。
- weights 与 ema 中的 step 文件是相对软链。两条链安装后通过一次目录重命名发布 checkpoints/.pairs/<generation>。读取前检查两文件可读。迁移应连同隐藏目录 .pairs 一起保持相对路径，或将两个链接解引用为普通文件。另保留 weights/latest.pt 与 latest.json。恢复训练还需要对应的 state、TAR 记录及原计划路径。
- 回到 copy16 前先确认所有异步代已完成。旧版清理逻辑不认识未完成导出的保护标记。不要删除失败代，不要覆盖同名 step。copy17 同名重跑拒绝覆盖，原代清单可重试。
- 回归入口为 test185.py、双进程 Gloo 的 test_cpu_plan16.py 和 tests/test_snapshot_export.py。后者可设置 BASELINE 指向脱敏 training_7hd_copy16 做旧版比对。最初交接时已完成 CPU 和真实断点只读格式检查，当时未验证 256 卡实际训练、整模导出耗时和峰值内存、真实 NFS 故障与锁语义、SwanLab 在线连接。

## 双源热备的部署依赖

在启动前将以下两个现场文件放回本目录下的对应位置。它们不随源码分发。恢复已有训练时须沿用原计划、备用映射、双源清单和分配账本，不能重新编号。

- `data/datasets/standby-1024_square.npy` 保存旧池追加的 406 组映射。加载器校验文件摘要，原有 519 组的编号保持不变。
- `optimizations/dual185.lock.json` 保存现场根目录 `root` 和两份清单的 SHA-256 摘要 `bos`、`pfs`。各源目录下需要原 `manifest.json` 及其引用的桶索引。所有训练节点必须能读取相同文件。

需要替换时按最新有效账本代回放，失败可追加同桶接替记录。新替换优先选择同桶、全卡解码就绪的 BOS 组，PFS 按需加载。核验时分别看 `DUAL185 snapshot` 的余量和就绪数，以及 `DUAL185 hit` 记录的实际替换。

SwanLab 凭据由现场私有配置或环境提供。含凭据的配置留在现场并限制为仅所有者可读写。恢复时沿用原 run。
