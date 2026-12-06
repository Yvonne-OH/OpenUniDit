# 英文文生图提示词扩写

从 `model_exp` 根目录运行。输入英文提示词，需要显示在画面中的其他语言文字可以用引号指定。标准输出为每条输入一行 JSON，含原文、实际送入图像模型的提示词、选定的 adapter、草稿、候选短语及保留原文的原因。加载进度写入标准错误。

```bash
cd /home/jovyan/pfs/users/zhanqian.wu/code/model_exp
CUDA_VISIBLE_DEVICES=0,1 ./pe/run.sh --prompt 'A blue shop sign reads “月光书店” above a closed door.'
```

可重复传 `--prompt`，每次运行只加载一次模型。用 `--adapter /完整路径/adapters/step-000800` 固定版本。默认从训练输出的 `state/latest` 读取已提交的 checkpoint，在本次调用内固定使用该版本。`pe/config.yaml` 配置基座、训练输出、batch size 和草稿最大生成长度。

在已激活 gwp 的 Python 里批量调用：

```python
from pe import expand_prompts

prompts = [
    'A blue shop sign reads “月光书店” above a closed door.',
    'A red bicycle stands behind a low stone wall at dusk.',
]
expanded = expand_prompts(prompts)
```

每次函数调用启动一个独立推理进程，按输入顺序返回扩写。调用方可以先导入其自己的 Transformers。推理进程继承 `CUDA_VISIBLE_DEVICES`；未设置时使用 0、1。启动脚本使用 `code/env/gwp.sh` 配置 CUDA 环境，再调用基于 gwp 的 `env/qwen4-pe/bin/python` 加载 Qwen4。推理时用 BF16，将冻结的 PLE 大表保留在 CPU，并把解码层分到可见 GPU 上。

## 在 5B 图像推理脚本里开启 PE

```bash
cd /home/jovyan/pfs/users/zhanqian.wu/code/model_exp
USE_PE=1 CHECKPOINT=/home/jovyan/pfs/users/zhanqian.wu/exp/giga_exp_image/stage_1_5b_qwen35_9b_tar_bos_fixed4096_text20m_20261203/checkpoints/weights/step-00022000.safetensors \
  bash scripts/infer/infer_giga_exp_5b_qwen35_9b.sh
```

PE 默认在草稿、编辑（含重试）和语义复核三个阶段使用 Qwen4 原生 thinking。`pe/config.yaml` 的 `reasoning_effort: high` 控制聊天模板，`reasoning_max_tokens: 512` 是每个阶段单次思考的上限。思考结束后单独解码最终回答。每条记录用 `draft_reasoning_tokens`、`editor_reasoning_tokens` 和 `review_reasoning_tokens` 记录对应阶段的思考长度，阶段未执行时该字段缺省。图像编码器只接收 `effective_prompt`。

每次草稿、编辑和重写的 user 消息都明确要求扩写用户的简略提示词并保持原意，原文放在独立的 `brief_user_prompt` 字段。输入说明记录在清单的 `user_instruction` 字段。

`pe/system_prompt.txt` 定义扩写编辑规则。微调 adapter 生成草稿，基座从中挑选有画面作用的处理方式，生成一到两句补充，并对候选与原文的一致性做 A/B 判定。短、中、长输入都可参与。原文始终完整保留；指定画面文字的输入优先沿用原文。编辑器用一到两句英文描述实际场景。普通物体照片以连续的物理空间组织主体，用户明确指定分格时保留该构图。新增词数的硬上限在 `pe/config.yaml` 的 `refinement.max_added_words` 中。脚本在采样前扩写 short、mid、long 三组输入，同一条扩写用于所有 CFG 和 shift。每次启用 PE 默认新建结果目录；其 `pe/manifest.json` 保存 system prompt、adapter、原文、模型输出以及实际送入图像编码器的文本。若候选引入原文没有的光向、阴影、雾效等整幅画面的变化，或没有形成符合长度要求的完整短语，则将具体原因交给编辑模型重写一次，通过规则和语义复核后才采用。对于简短的物体照片请求，两次都未通过时改用整幅取景的补充语，明确主体完整可见、同框或可数，并在清单中记录 expansion_source 和 rejected_reason。对明确指定特写或遮挡的输入保留用户的取景。

可用 `PE_ADAPTER` 固定权重，`PE_GPUS=0,1` 指定扩写卡。设置 `INFER_LENGTH_GPUS=2,3,4` 时，三种原提示词长度各用一张卡并行出图。

设置 `PE_DRAFT_MODE=base` 可只在草稿阶段关闭 LoRA，复用相同的编辑和复核流程。带指定文字的输入继续保留原文。若触发重写，`pe/manifest.json` 的 `first_attempt` 记录第一次候选及其被拒原因。

### 上一版局部细节扩写在 step 22000 的同种子对照

此版本作为显式开启的实验选项，图像脚本默认关闭 PE。Seed 42、CFG 6 下，按用户原文用 PickScore 对照 60 个样例。当时的局部细节版相对原文有 21 例得分更高、6 例持平、33 例更低。短提示词组为 4 / 1 / 15。评测器截断了 20 条长输入，图像编码器对全部 60 条输入都保留全文。

`pe/evaluate_images.py` 接受 `--baseline`、`--previous`、`--revised`、`--base-draft` 四个出图目录及 `--model` 本地 PickScore 目录。结果保存到新版目录的 `pickscore-cfg6.json`，含逐例分数，可对照实际构图检查。
