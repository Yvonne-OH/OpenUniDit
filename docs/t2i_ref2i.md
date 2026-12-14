# T2I 与有序参考图混合训练

## 样本协议

一条样本有一个 prompt、一份 target 和一份有序 references 列表。T2I 的列表为空。图像编辑使用 edit_prompt，列表保存输入图，target 是编辑后的图。例如“把参考图一的人放到参考图二的背景里”，列表第一项必须是人物图，第二项必须是背景图。文件名、图像尺寸和读取完成时间都不能改变这个顺序。

```text
prompt      = "把参考图一的人放到参考图二的背景里"
references  = [{modality: image, id: person}, {modality: image, id: background}]
target      = composite
```

索引从人类可读的 1 开始。当前图像适配器在每个条目中附上 pixels，先确定目标图宽高，再将每张参考独立等比缩入目标框，并按 VAE 网格取整。参考宽、高分别不超过目标宽、高，同时遵守配置的长边上限。例如输出 256×512 时，1024×512 的横向参考缩为 256×128。训练与固定验证使用目标图预处理后的尺寸，推理使用 --width 和 --height。编辑 microbatch 每卡一条，因此同一条样本内允许不同宽高。参考图同时参加有条件与空文本 CFG 分支。

## 模型如何识别参考

| 输入 | 内容表示 | 四轴 RoPE 坐标 |
|---|---|---|
| 目标视觉 patch | 加噪目标的 patch 投影 | (t, h, w, 0) |
| 第 i 份视觉参考的 patch | 干净参考的 patch 投影 + 共享可学习 e_ref | (t, h, w, −i) |
| 第 j 个文本 token | Qwen 隐状态的文本投影 | (0, 0, 0, j)，j 从 1 开始 |

e_ref 为 3,840 维，首次从纯 T2I 权重启动时置零。交换两份参考会交换其位置编码。每个目标 query 能看到全部有效参考和文本。最后只还原目标网格，计算 flow matching 的目标速度 ε − z_target。参考用 Wan VAE 后验 mode，目标训练沿用后验采样。

默认 model.max_conditioned_tokens 为本配置选定的 8,192，计入目标、全部参考以及本批 padding 后的文本。超过预算会报出所需长度。按当前空间压缩 16 和 patch 1×1，一张 512×512 图占 1,024 个 token，512×384 占 768 个。一个 512 方形目标、六张 512 方形参考和 640 个文本 token 共 7,808；七张参考时共 8,832。这个阈值是输入上限，显存及吞吐须按实际形状测量。要保留所有被指令点名的参考，可以降低输入分辨率。序号能编码十份参考，不代表只用单参考数据就学会按十个编号执行指令。

## 数据、采样和恢复

编辑根目录为 /mnt/nfs/data/zhanqian.wu/unified_edit_images_tar。仅启用 YAML 的七个 edit_sources。读取各源 parquet/ 下的原始记录，按 images 列表顺序收集成员 img_before 或带数字后缀的 img_before，要求恰好一个 img_after。每个成员使用自己的 shard、off 和 size。适配器对无法识别的角色、空 prompt 和坏图记录错误并有限重试。另一个数据源如果使用 inputs/outputs 等不同字段，需要显式映射角色。

普通 T2I 使用原有 PFS/BOS 数据流，编辑数据另走 TAR 读取。70% T2I、30% Ref2I 是全局有效样本的累计目标，短窗口的比例会波动。编辑样本在各源的原始记录上按打乱的 64 行块遍历。每次保存同时记录现有 T2I 游标、已消费编辑样本数、编辑索引签名和混采配置。全局样本累计占比见 train/ref2i_sample_fraction，分任务样本数和 loss 按 optimizer step 上报。

配置使用独立输出目录 stage_1_5b_qwen35_9b_t2i_ref2i_v1。首次从纯 T2I 的 step-00088000 模型权重启动，严格检查其余所有键和形状。默认 resume_mode 为 auto，重启时优先使用本分支最新纯权重、step 和数据进度，优化器按基础训练器的 auto 语义重建。需要恢复优化器时，在相同 world size 下使用完整 state checkpoint 和 resume_mode: state。

## 固定编辑验证

在 YAML 的 `validation.fixed.edit_cases` 中逐条配置样本。每项保存来源、Parquet 文件、行号、样本 ID、原始编辑指令和固定 seed。七个源各选一条，训练索引排除这七个物理行。调整验证留出行会改变编辑采样签名，请在新数据分支中调整。

每 2,000 步和固定 T2I 题一起采样。查看 `validation_fixed/step-XXXXXXXX/preview/index.html`。图像编辑卡片按原顺序展示所有参考图、目标图和生成图，附原始指令与 seed。例如 GPT-UltraEdit 案例要求在沙发周围添加小灯串。不同 step 复用同一组输入与噪声种子，可直接比较修改是否完成以及原场景是否保留。

## 运行

在 yisu_image_dev 的 /home/jovyan/pfs/users/zhanqian.wu/code/model_exp 下执行。现有 launcher 使用 gwp 环境，读取平台 rank，单机默认八卡。

```bash
GIGA_DRY_RUN=1 bash scripts/train/train_giga_exp_stage_1_5b_qwen35_9b_t2i_ref2i_tar.sh
bash scripts/train/train_giga_exp_stage_1_5b_qwen35_9b_t2i_ref2i_tar.sh
```

对混训分支保存的权重做推理。重复传 --reference-image，顺序就是参考一、参考二；省略该参数即为 T2I。一个命令里的多个 prompt 共享同一份参考列表。

```bash
/home/jovyan/pfs/users/zhanqian.wu/env/gwp/bin/python scripts/infer/infer_giga_exp.py \
  --config configs/stage_1_5b_qwen35_9b_t2i_ref2i_tar.yaml \
  --prompt '把参考图一的人放到参考图二的背景里' \
  --reference-image person.png --reference-image background.png \
  --width 512 --height 512 --steps 20 --seed 42
```

## 视频和音频的扩展约定

输入顺序跨模态统一。例如输入为人物图、动作视频、音乐，三份参考的第四轴分别为 −1、−2、−3。一段视频的所有帧共享 −2，帧间区别由 t 表示。视觉参考可复用视觉 VAE 和 patch 投影。视频数据接入仍需实现解码、采帧、时长预算和训练/推理批处理。音频接入需要音频编码器、映射到 DiT 隐层的投影和音频模态向量。对口型或卡点任务，还需要用时间戳对齐音频 token 与视频帧。

本配置和命令支持图像参考。多参考指令遵循应另外在真实多参考训练集和留出的组合任务上评测，例如固定 prompt 与 seed，交换人物图和背景图，再分别替换每份输入，检查人物、背景是否按指令发生对应变化。

## 已执行的检查

- 七个源共索引 7,414,481 条原始 Parquet 记录。每源各用当前 reader 回读一条 before/after 图像和指令。行数是元数据统计，未逐行验证全部图像。
- step-00088000 的 464 个张量通过启动器校验。以正式 5B 权重、Qwen3.5-9B 文本特征和 Wan VAE，在一条 SEED-Data-Edit 的 512×512 样本上执行前向和反向，loss 为 0.34750，e_ref 梯度范数为 0.05280。
- 小模型回归覆盖空参考输出逐位对齐、交换两张参考后的输出差异、两路参考和 e_ref 的梯度，以及 checkpoint 回读。单条真实 GPT-UltraEdit 样本的固定噪声小模型过拟合，目标 latent MSE 在 160 次更新中从 1.73 降到 6.75×10⁻⁸。
- 用临时 T2I 与双参考夹具、真实 Qwen3.5-9B 和 Wan VAE，通过同一个 shell 入口训练小 DiT，从 step 3 恢复到 step 6。最后 checkpoint 有 12 个有效样本，其中 4 个是编辑样本。验证保存了两张有序参考预览；独立推理 CLI 生成了 PNG 并记录输入路径顺序。
- 以上为单卡接通和数值验证。正式多机训练的吞吐、显存，以及训练后多参考语义遵循效果仍需实测。
