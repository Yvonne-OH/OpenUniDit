---
name: giga-pe-bench
description: 用 Giga 自训 PE 做 GenEval、DPG-Bench、OneIG-Bench 英文或中文、CVTG-2K、LongText-Bench 的提示词扩写、语义审核和同题验证。
---

# Giga PE benchmark 扩写

在服务器 model_exp 根目录调用本技能的 [run.sh](scripts/run.sh)。先按数据集选 profile。每批只送同一 profile 的原始 prompt 字符串，保留样本 ID 与顺序用于回填。基准的评测问题、答案、检测标签只供事后计分。需要对照训练格式时参见已有的 giga-t2i-pe。

| 测试 | 参数 | 逐图复核 |
|---|---|---|
| GenEval | geneval | 按类别数实例，逐物核对颜色，逐对核对左右和上下。两物同框时留意局部特写、格子和背景复制品。 |
| DPG-Bench | dpg | 先核实主体存在，再沿同一主体检查部件、属性、动作、位置。记录哪一个父条件失败影响了后续问题。 |
| OneIG-Bench 英文 | oneig-en | 核对主体、复杂动作、常识、风格和文字。倒钩动作应画出球员和球；自行车会改变原意。 |
| OneIG-Bench 中文 | oneig-zh | 对照中文原文复核规范化英文中的文化指代、方位、数量和动作施受者。明确要求显示的文字保留原语言。 |
| CVTG-2K | cvtg-2k | 逐个检查完整词串、大小写、空格以及与载体的对应。Style 子集同时复核字形和表现方式。 |
| LongText-Bench 英中 | longtext | 按版面逐块核正文案、角色、阅读顺序、字号与位置。单独统计英文词命中与中文字符命中，并目视检查错行、漏块及额外字样。 |

## 调用

```bash
cd /home/jovyan/pfs/users/zhanqian.wu/code/model_exp
CUDA_VISIBLE_DEVICES=7 bash pe/skills/giga-pe-bench/scripts/run.sh \
  --bench longtext \
  --adapter /home/jovyan/pfs/users/zhanqian.wu/ckpt/Qwen4-35B-A3B-PE-T2I-English-8GPU-v1-cloud/adapters/step-001031 \
  --prompt '一张幻灯片，上方标题为“赋能、激励与实现”，底部写着“2023年国际青年领导力会议”。'
```

按现场显存选择设备。批量用相同命令，把 `--prompt ...` 替换成 `--stdin < prompts.json > results.jsonl`，输入为 JSON 字符串数组。将结果的 `expanded` 作为最终生图输入，一次扩写后直接复用。保存 profile、adapter、原文、规范化英文、实际生图文本、来源和回退原因。更新规则后使用新缓存目录。

## 规则在哪里生效

[expand.py](scripts/expand.py) 在独立进程内为语义审核和整段修订的 system message 加入对应规则。adapter 草稿沿用当前训练模板和关闭 thinking 的设置。审核接受时保留完整草稿，拒绝时由底模按原文修订一次；仍不满足时使用生产流程的规范化原文回退。输出中的 `expansion_source` 区分 adapter、base_repair 和 original。中文场景沿用生产翻译与字样保护；图中需显示的字串在输入、扩写及最终图中分别核对。

## 比较规则效果

对同题至少保留旧 PE 和新 profile 两组；衡量扩写净收益时加原始 prompt。中文扩写净收益使用同一规范化英文作基线，另外标记原始中文直出的结果。固定生图 checkpoint、seed、尺寸、步数、shift、CFG 和负面词。检查生图编码器实际截断位置，分开报告直接采用草稿、修订及回退的数量。字符缺失、人物数量和朝向以原题和成图核实。按各 bench 自身协议计分，抽样结果标注样本数、版本与种子；使用 OCR 或其他代理时标明方法。只修改规则或跑通格式验证时，报告验证范围。

构图版沿用 adapter 的训练前缀。审核和修订先保护题目给定的主体、关系与完整字串，再用前两句话确定视觉焦点。摄影题从场景已有元素确定机位、光源与层次，平面设计题用字号、留白、颜色和字形组织版面。题目明确要求的正面构图、空场和均匀照明应当保留。内容充足时仍以约 230–290 个英文词作参考。

常规生图可设置 `USE_PE=1 PE_BACKEND=adapter PE_PROFILE=composition`。已知题组可将 `PE_PROFILE` 设为表中对应参数。新缓存记录 profile 和规则文件摘要；复用时需匹配。

构图审核会核对原题是否明确要求扁平或无阴影表现。修订若改变了指定字串或重复引用同一字串，按原题的字串及出现次数再生成一次，仍由原有格式和语义检查决定是否接纳。

文字准确率优先时可明确选择 `PE_PROFILE=cvtg-2k-detail` 或 `PE_PROFILE=longtext-detail`，对应上一轮实测的详细版审核和修订文案。
