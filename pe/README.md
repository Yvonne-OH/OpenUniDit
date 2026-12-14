# Giga 文生图提示词扩写

从服务器的 `/home/jovyan/pfs/users/zhanqian.wu/code/model_exp` 运行。

```bash
CUDA_VISIBLE_DEVICES=0,1 ./pe/run.sh --prompt 'a photo of a chair.' --prompt 'A blue poster reading “春日书市”.'
```

也可在 gwp 环境中使用 `from pe import expand_prompts`，传入按顺序排列的字符串列表。CLI 每条输入输出一行 JSON；日志写入 stderr。`--adapter /路径/adapters/step-001031` 可固定 checkpoint，默认取训练目录 `state/latest`。PE worker 使用 `code/env/gwp.sh` 配置环境并调用 `env/qwen4-pe/bin/python`。

## 完整长 caption

`sft_format.py` 随推理包保留了该 adapter 的训练前缀。system 说明任务，user 消息只含原始英文画面描述。adapter 以训练时的 `reasoning_effort=off` 生成完整 caption。中文场景先翻译成英文，指定的画面字样保留原语言。

`config.yaml` 默认给完整回答 512 个生成 token。本次配对训练数据中，30,720 条 BOS 长目标的英文空白分词 P10/P50/P90 为 151/221/296。以 150 词作为初稿触发修订的参考下限；允许细节有限的画面更短。独立基座以 thinking 模式审核整段的主体、数量、关系、镜头范围、排版及字样。对过短、截断或未通过复核的草稿，基座只看规范化原文，最多重新写一次完整 caption，再次核验。失败时返回原始英文或仅英译的提示词。`draft`、`candidate`、`expanded` 分别保存初稿、最后候选和最终文本；`expansion_source` 标明 adapter、base、base_repair 或 original。

## 与生图脚本配合

```bash
env -u PE_REUSE_DIR USE_PE=1 CHECKPOINT=/完整路径/step-00096000.safetensors \
  bash scripts/infer/infer_giga_exp_5b_qwen35_9b.sh
```

`PE_DRAFT_MODE=base` 可做关闭 adapter 的对照。每次开启 PE 默认新建输出目录；`pe/short.txt`、`pe/mid.txt`、`pe/long.txt` 是实际送入生图模型的文本，`pe/manifest.json` 可逐条核对来源、回退和模型版本。跨生图 checkpoint 复用时设 `PE_REUSE_DIR=/上次输出目录/pe`。入口校验 `sft-caption-v1` 格式、分组、顺序和文本；旧版追加短句的缓存需要重新生成。
