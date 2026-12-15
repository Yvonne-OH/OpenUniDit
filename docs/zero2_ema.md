# ZeRO-2 模型 EMA

`scripts/train/train_giga_exp.py` 读取顶层 `ema`。未配置时关闭。仅支持全局数据并行的 DeepSpeed ZeRO-2、无卸载、FP32 主权重。与 `model.packed_dit` 开关独立。

```yaml
ema:
  enabled: true
  decay: 0.9999
  update_every: 1
  dtype: float32
  sharded: true
```

训练开始时复制各自的 FP32 主权重分片。每个累积窗口结束后，根据 DeepSpeed 的 `was_step_applied()` 决定是否执行一次原地更新。溢出跳步不计入 EMA。冻结的文本编码器、VAE 不参与。训练、在线验证、原始权重导出仍用当前模型。

## 保存和续训

- `checkpoints/state/step-N/ema-rank-XXXXX.safetensors` 保存各 rank 的 FP32 分片，随对应 ZeRO 状态清理。完整恢复时校验步数、分组、分片布局、卡数、保存批次与衰减系数。
- `checkpoints/ema/step-0000000N.safetensors` 是独立的 BF16 推理权重。存盘时 rank 0 从共享盘逐个读取分片，在 CPU 上组装，训练过程中无需为 EMA 做额外的每步通信。原始 `checkpoints/weights` 文件保持独立。
- 要接续 EMA，使用相同的输出目录和并行布局，设 `training.resume_mode: state`，去掉外部 `init_from`。启动前确认完整 state 已经存在。旧版本无 EMA 的 checkpoint 会从恢复后的主权重开始平均。已有 EMA 标记但分片缺失或不兼容时，所有 rank 会报错。启用 EMA 时完整恢复失败不会自动降级到纯权重。
- `none`、`auto`、指定纯权重路径不会加载历史 EMA。切勿直接用新训配置重跑已有输出目录。
- 58.33 亿参数下，每次完整保存额外写入约 21.73 GiB FP32 分片和 10.86 GiB BF16 权重。rank 0 还要读回分片，需预留 CPU 内存与共享盘带宽。常驻显存按卡数均摊，160 卡约 139 MiB/卡，8 卡约 2.72 GiB/卡。

## 两进程回归

在有项目第三方依赖的训练环境执行。使用临时目录和小模型，不读写主训目录。

```bash
CUDA_VISIBLE_DEVICES='' DS_ACCELERATOR=cpu OMP_NUM_THREADS=1 \
  python -m torch.distributed.run --standalone --nproc-per-node=2 tests/test_zero2_ema.py --bf16 --production
```

去掉 `--production` 可覆盖不同的参数组顺序、分片跨张量边界及尾部填充。仅在两张空闲 GPU 上运行 CUDA 测试时，清除上述 CPU 环境设置并追加 `--cuda`。
