# BF16 高分辨率训练回放基线 · #185

三份配置和实测参数见[交接指南](HANDOFF.md)。

2026-12-29 的隔离实验快照。源树为 OpenUniDit 1a0668ffae77dbb0eb176132201ae5db86f18179。此目录不进入默认训练入口，不含集群提交、停止、容错或认证工具。

| 回放 | 用途 | 分辨率 | 同轮原始图/s | 双向长窗合并图/s | 审计 |
| --- | --- | --- | ---: | ---: | --- |
| r10 | FFN 降维缓存 | 1280×720 | 36.60328 | 41.92542 | audit10，31 窗 1404 更新 |
| r10 | FFN 降维缓存 | 1024² | 33.24698 | 36.04027 | 同上 |
| r13 | QK mode3 对照 | 1920×1088 | 15.3777 | 17.56081 | audit19，21 窗 948 更新 |
| r13 | QK 向量化 | 2048² | 6.33885 | 7.19729 | 同上 |
| r14 | mode3 加对齐完整回收 | 1920×1088 | 15.44775 | 17.60753 | audit24，21 窗 948 更新 |

每个长窗预热 12 次、计时 48 次。每窗取 16 个 rank 的最大总用时，合并同臂两窗用时后计算吞吐。R14 该档同轮自然回收为 17.52857 图/s，两个方向增幅为 0.233% 和 0.668%。原始基线是 24 次计时的短窗，仅作参考。仅统计成功尝试，R14 的 2048² 对齐回收未通过双向复测，沿用 R13。各臂在线计算 Qwen 和 VAE，保留 BF16、ZeRO-2、FP32 主权重及 EMA，全局 batch 64。使用同序离线回放和随机量，优化器在窗间持续更新。结果不代表实时 BOS 或 256 卡。

## 恢复隔离目录

使用本提交的干净工作树，在仓库根目录执行。目标目录必须尚不存在。脚本只复制源文件和静态配置，不会申请 GPU。

```sh
python -B experiments/bf16_185/materialize.py r14 ../replay185-r14
cd ../replay185-r14
python -B check_consensus185.py
python -B check_reduce185.py
python -B check_parity10.py
python -B check_switch10.py
python -B check19.py
python -B check_gc24_candidate.py
python -B check_host24.py
python -B check_io_steps24.py
```

可改选 r10 或 r13。恢复时依次复制源树的 models、data 和 optimizations、公共文件 common、指定轮次的差异文件。模型目录的差异限于回放所需的注意力缓存调用包装。训练入口是恢复目录中的 scripts/train/res.py，配置 test.yaml 覆盖 DeepSpeed 模板，anchors.json 固化该轮参考选择。prior5_185.py 只留审计所需的尺寸与检查函数。

CPU 检查使用实验环境的 PyTorch、Triton 和 DeepSpeed 0.19.2。它们不能代替 GPU 训练验证。原始 96 条 path、prompt 记录组成的 rows.json、图像、权重、外部 FA3 依赖、平台启动器及运行产物均不随代码分发。复现实验需要在独立目录恢复这些输入，匹配 test.yaml 的本地 weights 路径、thirdparty、双机各八卡的分布式环境和 GIGA_NODE_RANK。此归档不授权重新提交旧轮。

历史审计可将相应单次尝试的 16 份 result-*.jsonl 放入恢复目录的 logs 下，运行 python -B summary.py 和 python -B diagnostic/audit24.py。r10、r13 分别使用 audit10.py、audit19.py。完整结束后才加 --complete。不同尝试的数据不得混合。
