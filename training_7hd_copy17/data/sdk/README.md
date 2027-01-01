# BOS 训练供数 SDK

只读 BOS reader、TAR 合并 Range 压力测试和完整模型训练冒烟。默认公网 HTTPS + 连接复用，预留客户端独立的内网连接配置。**没有改变生产 dataset 后端或训练 YAML。**

## 安装与调用

在仓库根目录、目标开发机/任务容器中运行：

```bash
python -m pip install -r data/sdk/requirements.txt
python -m unittest discover -s data/sdk/tests -v
```

```python
from data.sdk import BosConfig, BosReader

# 凭证仅从私有 JSON 读取，支持 ak/sk 或 accesskey/secretkey 和 session token。
# 建议凭证目录 700、文件 600；不要提交或打印凭证。
with BosReader('/private/center.json', BosConfig()) as reader:
    size = reader.size('giga-video-pretrain-dataset', 'your/object.tar')
    payload = reader.read_range('giga-video-pretrain-dataset', 'your/object.tar', 512, 4096)
    print(reader.evidence())  # 实际 peer、端口、MSS，不包含签名 URL
```

每个 worker/thread 单独创建 reader，在 fork 后创建，不跨进程共享 session。range 长度默认上限 64 MiB；签名 URL 仅在内存中，缓存最多 128 个，55 分钟刷新。网络异常只暴露类型/状态，不输出可能含签名的原始异常。禁止重定向、环境代理及自动重试；生产重试应由上层样本/分片逻辑管理。timeout 是 socket 不活动超时，不是整次请求墙钟截止时间。

## 公网与后续内网接口

通过 `BosConfig` 或 `--bos-config` JSON 配置（不放凭证）：

| 配置示例 | 用途 |
|---|---|
| `public.example.json` | 中心公网 HTTPS，实际 peer 必须是公网 |
| `private.example.json` | 中心专线，连接 10.40.0.3，MSS 1360，保留桶域名签名与 TLS |
| `dongguan.example.json` | 东莞本地 169.254.169.244，path style，使用东莞独立凭证 |

若 hosts 将域名映射到专线，但想测公网，在公网 JSON 中显式设置已核验公网 `connect_ip`。pin 只修改该客户端建连目标，不改系统 hosts、全局 DNS、签名 Host、TLS SNI 或证书校验。内网模式要求私网/链路本地 peer；配置 connect_ip 时必须精确匹配，失败不回退公网。私网路由和 MSS 的回归测试不等于当前专线现场验收；启用前须在目标任务容器验证 `evidence()` 和真实 Range 读取。

## 真实 TAR 供数测试

`shards.tsv` 自行提供，每行第一列为 `bos://bucket/path.tar`。目前 prepare 适配本次 Taisu `.idx + .meta.jsonl` 格式：校验 id/offset/size，有 caption、SHA256，最多放大 5%。这不是所有 BOS 数据源的通用元数据转换器。

```bash
python -m data.sdk.benchmark prepare \
  --credentials /private/center.json --bos-config data/sdk/public.example.json \
  --shards /path/shards.tsv --manifest /tmp/bos-manifest.json

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m data.sdk.benchmark bench \
  --credentials /private/center.json --manifest /tmp/bos-manifest.json \
  --mode block128 --concurrency 8 --seconds 60 --max-gib 4 \
  --output /tmp/bos-result.json
```

`image` 为逐图 GET；`block128` 为同 TAR 内顺序 offset 合并读取，每次最多 128 图、约 16 MiB（单张大图例外，仍受 reader 硬上限约束）。只改变读取分组，不实现生产的采样配额、跨 rank 分配、断点恢复。worker 内做 SHA256、RGB 解码、cover resize、归一化；图片无磁盘缓存，元数据仅准备一次。无法保证 BOS 服务端冷缓存。

时间和字节双上限；计时包含在途请求排空，不包含启动和 warmup。输出吞吐、失败率、成功请求 P50/P90/P95/P99、peer、形状、读放大率。失败请求不计入成功吞吐/延迟分位数。warmup 失败直接停止。单机测试不能替代多节点共享出口验收。

## 完整模型训练冒烟（显式运行才使用 GPU）

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  --module data.sdk.train_smoke \
  --credentials /private/center.json --manifest /tmp/bos-manifest.json \
  --config configs/stage_1_5b_qwen35_9b_tar.yaml \
  --checkpoint /path/to/weights.safetensors --output /tmp/train-smoke.json
```

8 GPU、每卡 batch 2、累积 2、两次更新；真实 Qwen/VAE/完整 DiT/ZeRO2。需要已有模型与 gwp 环境；不保存 checkpoint，不修改生产配置。仅验证功能，不用于宣称收敛或长期稳定性。

## 2026-12-01 先前公网测试参考

35 个 Taisu TAR，平均图片约 45 KB。H800 合并读取 8/32 并发约 1178/2214 张/s；5090 约 915/930 张/s，32 并发出现一次超时、P95 从 1.1s 上升至 9.9s。测试窗口约 20–42 秒（时间/2 GiB 双限），不是线路极限或长期吞吐。原脚本完整模型 8 卡 64 张图片两次更新通过；SDK 重构另做单元测试和真实公网读数回归。正式接入仍需要混合大图、多节点、预取与故障恢复测试。
