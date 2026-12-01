# FINAL v4 终态指标独立审计

**审计日期：** 2026-12-01  
**运行：** FINAL3 v4，rack65，BF16/BF16 对照 MXFP4   
**窗口：** training steps 2–3；step 1 作为 warmup 排除  
**范围：** 仅审计已落盘聚合结果；未运行 GPU、SSH、collector 或训练，也未改生产文件。

## 结论

稳态两步的三个吞吐口径结果方向相反：MXFP4 的 raw completed-output rate 是 BF16 的 **2.436×**；按训练过滤后记录的 retained-token rate 是 **0.305×**；按目标组数封顶后的 effective-group rate 是 **0.0250×**。因此 2.436× 只能描述这两次运行实际生成的自然工作量，不能作为固定工作量下 MXFP4 实现快 2.436× 的证据。

这不是一组成对通过的性能验收结果：两臂 sampled-token KL 都超过冻结的 `1e-3` 阈值（MXFP4 三步均超过）；MXFP4 terminal lifecycle receipt 也为 `failed_or_no_go`。Frozen comparator 的 raw speed 子门虽记录通过，完整 acceptance 和 performance-candidate acceptance 均未通过。两臂 workload 差异很大，且没有重复实验，下面的质量统计是描述性重建，没有置信区间。

## 独立吞吐重算

| 口径（steps 2–3） | BF16/BF16 | MXFP4 | MXFP4 / BF16 |
|---|---:|---:|---:|
| Raw completed output tokens/s | 7,556.30 | 18,405.88 | **2.43583×** |
| Retained logged tokens/s（按 generation time 加权） | 2,481.59 | 757.99 | **0.30545×** |
| Effective target-capped groups/s | 0.176701 | 0.00442369 | **0.02503×** |

重算采用训练日志中 step 2、3 的 callback 字段：

- **Raw rate** = 两步 `raw_rollout_window.output_tokens` 之和 / 两步 `timing/gen_s` 之和。BF16 为 2,736,845 tokens / 362.194 s；MXFP4 为 266,287,984 tokens / 14,467.55 s。
- **Retained logged rate** = `Σ(throughput/gen_tok_per_s × timing/gen_s) / Σ(timing/gen_s)`。这是 callback 中已四舍五入的 logged rate 的时间加权值，不是从保留样本重新数出的精确 token 总量。
- **Effective group rate** = `Σ min(retained_prompt_groups, target_groups) / Σ(timing/gen_s)`。两臂每一步 target 均为 32；steps 2–3 合计均按 64 个 effective groups 计算。MXFP4 step 2 虽记录保留 33 组，超出的 1 组不计入 effective workload。

这些数值与 frozen comparison 中的 raw-rate 结果交叉核对一致；另从 terminal aggregate 的四个 callback 独立重算 retained 与 effective 两项。step2-only 报告中的比率（raw 2.778×、retained 0.306×、effective 0.0246×）当时标记 step 3 未完成，不应取代这里的双步终态数据。

## 实际生成工作量和回答质量

两臂生成请求数并不相等。steps 2–3 中，BF16 完成 3,072 个请求；MXFP4 完成 21,504 个请求，是其 7 倍。MXFP4 的过滤器为补足目标组数尝试了更多候选轮次。并且，MXFP4 有 10,717/21,504 个请求以 `max_tokens` 结束（49.84%），BF16 为 1/3,072（0.033%）；MXFP4 raw 输出 token 中 82.42% 来自 `max_tokens` 结束请求。自然生成长度及结束原因因此明显不同。

| Arm / step | Requests | Raw output tokens | `max_tokens` 结束 | Reconstructed correct | Reconstructed invalid | Accuracy | Invalid fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 step 2 | 1,536 | 1,388,513 | 1 | 143 | 242 | 9.31% | 15.76% |
| BF16 step 3 | 1,536 | 1,348,332 | 0 | 125 | 309 | 8.14% | 20.12% |
| **BF16 steps 2–3** | **3,072** | **2,736,845** | **1** | **268** | **551** | **8.72%** | **17.94%** |
| MXFP4 step 2 | 12,288 | 157,062,362 | 6,339 | 35 | 10,525 | 0.285% | 85.65% |
| MXFP4 step 3 | 9,216 | 109,225,622 | 4,378 | 38 | 7,736 | 0.412% | 83.94% |
| **MXFP4 steps 2–3** | **21,504** | **266,287,984** | **10,717** | **73** | **18,261** | **0.339%** | **84.92%** |

`correct` 与 `invalid` 是两个分别汇总的聚合指标；此表不据此推定两类互斥。`max_tokens` 是单独的结束原因统计，也不与 correct/invalid 相加。correct 计数由 round-level 日志中舍入的 binary accuracy 和 mean reward 区间唯一反推；invalid 和结束原因计数直接来自日志中的整数统计。没有转移或重新判读原始回答标签。round-quality 终态重建覆盖 MXFP4 21 个已记录轮次；上表只汇总与稳态 step 2–3 对应的 14 轮。统计为描述性汇总，**没有置信区间**，不应解释成采样误差已知的总体差异。

## 冻结验收和终态门

| 检查项 | 观察结果 | 审计判断 |
|---|---|---|
| Identity / 配置对齐 | 冻结比较为 pass；38 项 canonical hashes；两臂配置验证 receipt 通过。允许的元数据差异为 precision 和 timeout 字段。 | 对齐证明通过；语义验证使用已绑定的 host validator receipt，未另做本地语义复跑。 |
| Graph proof | 两臂均 pass，8 个 worker，selected key `[64, 0]`。 | graph proof 通过。 |
| Sampled-token KL，限值 `|KL| ≤ 0.001` | BF16 step 2 = 0.00101793，失败；MXFP4 steps 1–3 = 0.0244785、0.0241012、0.0245455，均失败。 | 两臂均未过 KL 门。仅 sampled-token signed KL；full-vocabulary KL 未测。 |
| Frozen raw speed 子门 | MXFP4/BF16 = 2.43583×，冻结比较的 1.2× raw-speed 子门为 pass。 | 只说明自然工作量的 raw-rate 比值达到该门槛；不构成完整性能验收或固定工作量 speedup。 |
| MXFP4 terminal lifecycle | `runner_exit_code=0`、`kfd_exit_code=0`、`owned_cleanup_exit_code=0`；但 `post_idle_exit_code=21`、`wrapper_exit_code=92`，状态 `failed_or_no_go`。 | lifecycle 门失败；保留失败状态。 |
| 总体验收 | `overall_accepted=false`、`performance_candidate_accepted=false`。 | 不接受。 |

事后资源证据显示，3 次原始 after-workload aggregate idle 样本均通过，8 张 GPU utilization 均为 0%，显存约 297.8 MB/GPU；另一次 aggregate-only 查询也显示 utilization 为 0%，两个 owned container ID 均已不存在，且没有做共享进程枚举。这些证据表明采样时未见活动 workload，但不能更改原有的非零 lifecycle exit codes。后续资源诊断遇到 Docker 对已不存在 CID 返回 `no such object`；这解释了资源探针报告中的 owned-CID 检查错误，但现有记录没有证明它就是原始 `post_idle_exit_code=21` 的唯一原因。因此 lifecycle 仍记录为 fail/no-go，原因未完全定位。

本机 MXFP4 launcher receipt 另记录 SSH `exit_code=255`，stderr 为 `client_loop: send disconnect: Connection reset`。这与训练 aggregate 中 `runner_exit_code=0` 并列保留；已有证据不足以将 SSH 断开与 `wrapper_exit_code=92` 建立直接因果关系。

## 证据文件

- `outputs/final3-v4-terminal-aggregate-20261201.json` — 终态 arm callbacks、raw output、filter groups、graph、KL、terminal receipt。
- `outputs/final3-frozen-analysis-compare-20261201T003907Z.json` — 冻结 identity / graph / lifecycle / sampled-KL / raw speed 比较及 acceptance 状态。
- `outputs/final3-round-quality-reconstructed-terminal-20261201.json` — round-level质量计数重建；来源 `outputs/final3-round-quality-20261201T004435Z.json`，派生说明和源 hash 见文件头。
- `outputs/final3-aggregate-pair-v2-mxfp4.launcher-terminal.json` 与 `outputs/final3-aggregate-pair-v2-mxfp4.launcher.txt` — SSH 255 与断连尾部。
- `outputs/final3-v4-original-post-idle-detail-20261201.json` — 原始三次 after-workload idle 样本（嵌于 `stdout` JSON）。
- `outputs/final3-v4-terminal-resource-diagnostic-20261201.json` — 后续 aggregate-only GPU 查询及 owned CID 状态。

**可支持的表述：** 在各自实际运行、不同自然生成工作量下，MXFP4 的 raw completed-output rate 是 BF16 的 2.436×；同时其 logged retained-token rate 和有效训练组速率较低，重建的回答 accuracy 更低、invalid fraction 更高，且 sampled-token KL 与 lifecycle 门失败。该比较不证明固定 workload 下的 MXFP4 实现加速，也不满足性能或精度验收。
