# 训练监控

页面从 `data/metrics.json` 读取训练快照。采集器只读日志和验证目录，生成的数据、验证图和探针历史保留在本机。实验根目录应包含 `logs/multi_pretrain-*master-0_23456/train.log`、对应节点日志和可选的 `validation_fixed/`、`validation/`。

## 本地查看

使用 Python 3，生成验证图还需要 Pillow。在仓库根目录执行以下命令。将实验路径替换成实际绝对路径。

```sh
export MONITOR_EXP_ROOT=/absolute/path/to/experiment
python3 monitor/update.py
python3 -m http.server 18080 --bind 127.0.0.1 --directory monitor
```

在浏览器打开 [训练监控](http://127.0.0.1:18080/monitor.html)。页面每 60 秒刷新。要持续重算快照，可在 Linux 上用 `bash monitor/start-server.sh` 代替上面的手动启动方式。现有部署的 `watchdog.sh` 可在前台检查本地服务和采集循环。

## 部署参数

- `MONITOR_CONFIG` 指向训练配置，`MONITOR_SWANLAB_URL` 指向项目页。
- 集群探针可选。通过 `MONITOR_AIHC_SCRIPT` 指定本地 aihc.py，通过 `MONITOR_AIHC_CRED` 指定已有凭据文件的绝对路径。
- `MONITOR_STATE_DIR` 存放进程号与日志，默认为 `$HOME/.local/state/train-monitor`。
- 隧道默认关闭。仅在明确需要开放访问且已配置访问控制时设置 `MONITOR_TUNNEL_CONFIG` 和 `MONITOR_TUNNEL_NAME`。配置文件、密钥、实验目录及运行状态都应放在服务目录之外。快照可能包含内部主机信息、路径、提示词和训练样本。

## 统计口径

全局吞吐和两路供图速度取同一窗口。最近 100 个 step 最多形成 99 个相邻间隔，保留大于 0.2 秒且不超过 30 秒的间隔，以每段终点记录的消费张数除以累计有效秒数。队列取最新快照，BOS 记录已解码批数和容量，PFS 记录 worker 队列估值。管道中的 MiB/s 取日志逻辑读取值。

Loss 用实际步距进行高斯核局部常数回归，带宽 100 步，截断于前后各 300 步，按批次分段并在边界归一化。验证图索引保留最近 4 个固定批次和 2 个随机验证批次。时间线中的历史事件属于原实验。

两路逻辑读取速度取最后一步。实测网速来自 node_exporter 的 bond0 和 bond_stor 主接口，使用每台宿主两次字节计数的差值与实际采样间隔换算 Gbps 后求和，包含其他流量。首次采集、计数回退、接口或节点变化以及过期样本不参与汇总。
