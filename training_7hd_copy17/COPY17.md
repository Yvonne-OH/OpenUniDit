# copy17 主训交接

从仓库根目录使用 scripts/train/ib_guard_7hd_copy17.py，保留既有 thirdparty 和 configs/zero2_qwen35_9b_dense_160.json。每个节点通过环境注入 SWANLAB_API_KEY，沿用原项目与 output 下 swanlab/run.json。仅支持 32×8 卡、ZeRO-2 BF16、完整 state 严格续训。禁止 init、纯权重恢复和降级数据游标。

## 两个独立开关

在 configs/stage_1_5b_qwen35_9b_tar_7hd_copy17.yaml 的 training 中设置布尔值，均默认 true。下次用完整 state 启动时生效。

- overlap_second_micro_cpu_plan 仅在两微批更新的最后一个微批预取下一步时，让 CPU 分词和排序与当前前向重叠。主线程保留取数和 CFG 抽样，Qwen 派发前等待结果。设 false 恢复原前台预取。
- async_snapshot_export 在同步完成 DS、游标、FP32 EMA 分片和清单后发布 state/latest。rank 0 使用独立 CPU 子进程从已保存快照生成模型和 EMA，单执行方、单线程计算、地址空间上限 48 GiB。下一个保存点反压，末尾等待，单轮等待预算 1800 秒，超时杀子进程并限时回收。失败见 EXPORT_FAILED、EXPORT_TIMEOUT 或 EXPORT_EXIT，末尾重试一次，仍失败会显式报错。设 false 恢复同步导出。

## 迁移与回退

- 检查 checkpoints/state/step-N/export-v1.json 与 export.done 的 generation。未完成代会保留，开启异步后启动及保存时扫描 PFS 和 NFS 补导。关闭开关期间不补导。旧同步 state 无此清单，仍按原策略清理。
- weights 与 ema 中的 step 文件是相对软链。两条链安装后通过一次目录重命名发布 checkpoints/.pairs/<generation>。读取前检查两文件可读。迁移应连同隐藏目录 .pairs 一起保持相对路径，或将两个链接解引用为普通文件。另保留 weights/latest.pt 与 latest.json。恢复训练还需要对应的 state、TAR 记录及原计划路径。
- 回到 copy16 前先确认所有异步代已完成。旧版清理逻辑不认识未完成导出的保护标记。不要删除失败代，不要覆盖同名 step。copy17 同名重跑拒绝覆盖，原代清单可重试。
- 回归入口为 test185.py、双进程 Gloo 的 test_cpu_plan16.py 和 tests/test_snapshot_export.py。后者可设置 BASELINE 指向脱敏 training_7hd_copy16 做旧版比对。已完成 CPU 和真实断点只读格式检查。未验证 256 卡实际训练、整模导出耗时和峰值内存、真实 NFS 故障与锁语义、SwanLab 在线连接。
