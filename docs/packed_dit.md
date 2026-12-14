# 5B Dense DiT 的有效 token 打包

在主训 `configs/stage_1_5b_qwen35_9b_tar.yaml` 或混训 `configs/stage_1_5b_qwen35_9b_t2i_ref2i_tar.yaml` 中设置 `model.packed_dit: true`，重新启动训练即可启用。两份配置默认都是 `false`。回退时将同一个键改回 `false` 后重启，可继续使用原权重。配置经 `build_diffusion_model` 传入模型；无新增参数、持久 buffer 或 checkpoint 元数据。

入口按真实文本 mask 收集行，保留每个有效 token 的原始四轴 RoPE 坐标。每个样本在 FA3 的累积长度表中有独立区间，区间内依次为目标图、有序参考图和文本。文本投影、两层 Text Refiner、36 个主块的 QKV、输出投影、FFN、norm 和残差只处理有效行。Basis AdaLN 对每样本的 timestep 求系数，各图像段和文本段通过广播复用；最终层仅对目标图做注意力后的投影与 FFN。当前采用 PyTorch 分段广播，保留 FA3 varlen 和逐样本 SDPA 回退。索引、长度和 RoPE 在每个 forward 构造一次。收集变长索引和读取段长涉及设备同步。

冻结的 Qwen 仍接收矩形 token batch，返回矩形 hidden states。请求 `feature_layers` 时走原完整特征路径，以保留包括 padding 位在内的特征接口。主 DiT 的共享 AdaLN、MoE 和 mHC 沿用各自的执行路径。本开关适用于 Dense dual/basis。参考图预算仍用原来的矩形上界，图像 loss 仍按目标样本归一化。

## 2026-12-14 的 H800 实测

基线为 `de179e3d142ae1509639ba2be9559604e740bc88`。开发机为 H800 80 GB，训练环境为 PyTorch 2.10.0+cu128、CUDA 12.8、驱动 570.172.08 和训练目录的 FA3。主训模型有 5,832,520,496 个参数，混训模型另有 3,840 个参考图参数。两者均为 36 层、宽 3840、FFN 11520、30 头、Basis 秩 64、激活重算比例 0.65。主训读取 step 156000，混训读取 step 1400。两份权重的 464 / 465 个键和形状全部匹配。

**单节点 8 卡完整更新。** 512×512 主训每卡 8 样本、累积 2，每次更新共 128 样本、152,400 有效 token。两组从 step 156000 相同权重及新建优化器状态开始，重放相同的固定 CPU 像素和 caption，经 tokenizer、Qwen、Wan VAE、5B 前后向、ZeRO-2 通信、梯度裁剪及真实训练 AdamW 更新。每组执行 8 次更新，前 2 次预热，后 6 次按最慢 rank 的整步时延计时，显存取各 rank 最大值。两组跑在同一节点，先 dense 后 packed。

| 路径 | P50 秒 | P95 秒 | 实测整步范围（秒） | 样本/s | 有效 token/s | 峰值 GiB |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 4.404 | 5.217 | 4.016–5.357 | 29.06 | 34,601 | 75.00 |
| Packed | 2.642 | 3.049 | 2.638–3.084 | 48.44 | 57,675 | 69.78 |

8 个对应更新的全局 loss 最大绝对差 4.43e-6；最后一次为 0.241520 和 0.241523。此处沿用训练的每样本归一化和分桶 microbatch，加载器/BOS、线上数据等待、跨节点通信和 checkpoint I/O 均在计时范围之外。Dense 的整步耗时波动较大，这次顺序测试的 40.0% P50 降幅只对应此节点和窗口。

**单卡从 CPU 像素、caption 到反向。** 使用固定合成像素和文本、真实 tokenizer、Qwen3.5-9B、Wan2.2 VAE 及训练 checkpoint。两种路径共享输入、权重、噪声、timestep，预热各 2 次，交替顺序各计时 8 次。P50/P95 是整个累积窗口的秒数，峰值是 PyTorch 已分配显存。有效 token 含目标、参考和有效文本。此表止于反向，不含数据源读取、优化器或集群通信。

| 窗口 | P50 秒 dense → packed | P95 秒 dense → packed | 有效 token/s dense → packed | 峰值 GiB dense → packed |
|---|---:|---:|---:|---:|
| 主训 512×512，8×2 | 2.769 → 2.418 | 2.960 → 2.598 | 6,880 → 7,880 | 63.51 → 58.29 |
| 主训 512×384，8×2 | 2.315 → 2.051 | 2.466 → 2.260 | 6,459 → 7,293 | 58.90 → 53.99 |
| 混训 512×384，4 次累积 | 1.797 → 1.616 | 1.802 → 1.846 | 5,528 → 6,147 | 48.44 → 46.00 |

主训实际 tokenizer 长度为 13、16、63、128、186、257、317、353。混训重放从游标零开始的四个 microbatch，顺序为 T2I 4、Ref2I 1、Ref2I 1、T2I 4，编辑样本各有两张有序参考图。该窗口含 10 个样本中的 2 个编辑样本，长期比例由原训练加载器决定。混训单卡 P95 增加 44 ms，P50 减少 181 ms。

**Linear hook 实测。** 单个主训 microbatch 的文本投影和 refiner QKV 从 2,824 行减少到 1,333 行。普通主块 QKV、输出投影和 FFN 在方图从 11,016 行减少到 9,525 行，横图从 8,968 行减少到 7,477 行。最终层目标图 FFN 分别为 8,192 和 6,144 行。混训 T2I 主块从 4,484 行减少到 3,745 行；单样本 Ref2I 无文本填充，两者均为 1,221 行。

**单卡纯 DiT。** 固定合成 latent 和文本 hidden states，实际批次尺寸，文本均值 165、补齐 353，以同一随机初始化做预热和 8 轮测试。P50/P95、有效 token/s 和峰值显存如下。

| 窗口 | P50 秒 dense → packed | P95 秒 dense → packed | 有效 token/s dense → packed | 峰值 GiB dense → packed |
|---|---:|---:|---:|---:|
| 主训 512×512 | 2.275 → 1.930 | 2.279 → 2.052 | 8,362 → 9,857 | 47.38 → 42.14 |
| 主训 512×384 | 1.842 → 1.582 | 1.845 → 1.603 | 8,102 → 9,437 | 42.77 → 37.84 |
| 混训 512×384 | 1.353 → 1.148 | 1.410 → 1.210 | 7,320 → 8,628 | 32.33 → 29.86 |

**数值对照。** 小模型 CPU FP32 全部参数逐项比对覆盖空 mask、长度 1 对 63、mask 内部空位、无 padding、双参考、重算开关、末层目标图优化开关、特征和跨样本隔离。另在 H800 BF16/FA3 跑相同回归。CPU FP32 六组对照的输出、loss、参数梯度、SGD 后权重最大绝对差分别为 3.58e-7、0、5.96e-8、2.98e-8。直接从基线提交读取原实现，使用右填充、双参考和重算，用相同权重与关闭开关的模型核对，CPU 输出和全部参数梯度逐位一致。真实 checkpoint 下，对三个完整 5B 累积窗口逐个比较全部梯度，并对每个参数以同一 FP32 master 权重、空初始动量及训练配置的 AdamW 超参数做一步更新。

| 实际 checkpoint / 合成 latent | 输出相对 RMS | loss 最大绝对差 | 全参数梯度相对 RMS | 一步更新量相对 RMS |
|---|---:|---:|---:|---:|
| 主训 512×512 | 0.449% | 1.57e-5 | 0.259% | 9.44% |
| 主训 512×384 | 0.501% | 4.18e-5 | 0.281% | 9.67% |
| 混训 512×384 | 0.427% | 2.16e-5 | 0.467% | 4.03% |

更新量误差的分母为 dense 的参数步长范数。三个窗口中更新后权重的最大绝对差为 1.60e-4。前向/反向路径涉及 BF16 GEMM 的行数变化，Text Refiner 的注意力也从 SDPA 切换为 FA3 varlen；开启开关后训练轨迹可产生差异。此处没有重放生产优化器的历史动量或评估长期收敛。带真实编码器的三个窗口，输出相对 RMS 为 0.250%、0.254%、0.320%，loss 最大绝对差分别为 2.88e-6、9.24e-6、4.73e-6。

## 复跑

在独立工作树使用训练环境。若 FA3 安装在原共享目录的 `thirdparty` 下，将该目录加入 `PYTHONPATH`。单卡命令在已分配的空闲 H800 上执行。下面的 `WEIGHTS` 指向相应主训或混训的 safetensors；`CASE` 为 `square`、`landscape` 或 `mixed`。

```bash
source /home/jovyan/pfs/users/zhanqian.wu/code/env/gwp.sh
export PYTHONPATH=".:/home/jovyan/pfs/users/zhanqian.wu/code/model_exp/thirdparty:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -p test_packed_dit.py
PACKED_TEST_DEVICE=cuda PACKED_TEST_METRICS=1 python -m unittest discover -s tests -p test_packed_dit.py
python scripts/train/bench_packed_dit.py --device cuda:0 --case "$CASE" --warmup 2 --rounds 8
python scripts/train/bench_packed_dit.py --device cuda:0 --case "$CASE" --weights "$WEIGHTS" --verify-update --warmup 1 --rounds 2
python scripts/train/bench_packed_dit.py --device cuda:0 --case "$CASE" --weights "$WEIGHTS" --include-encoders --warmup 2 --rounds 8

# 独占 8 张开发卡，WEIGHTS 指向主训 checkpoint。
for mode in dense packed; do
  python -m torch.distributed.run --standalone --nproc-per-node=8 scripts/train/bench_packed_dit.py --device cuda --case square --weights "$WEIGHTS" --include-encoders --zero2 "$mode" --warmup 2 --rounds 6
done
```
