# RMSNorm＋MXFP4 quant 融合：模型数值通过，ABBA 无加速证据

2026-12-01 在 rack65 完成真实模型数值验证及 A1–B1–B2–A2。保持 32×32 权重量化、仅 lm_head BF16；固定 B64、context 2048、输出 256 token、ignore_eos。计时四臂均关闭数值观测器，每臂一次预热、三次计时。

**数值验证通过，性能不晋级。** 在真实 ReqGraph B64 replay 中，36 层的 activation payload、scales、norm、residual 与 gate-up GEMM 输出全部 byte-equal（180 项检查）；AITER public fused producer 和现有 GEMM consumer 派发齐全。

| 臂 | 配置 | wall 中位数（ms） |
| --- | --- | ---: |
| A1 | 默认 MXFP4 | 3381.495 |
| B1 | RMSNorm＋quant 融合 | 3502.022 |
| B2 | RMSNorm＋quant 融合 | 3417.166 |
| A2 | 默认 MXFP4 | 3491.069 |

两次 A 中位数平均为 3436.282 ms，两次 B 为 3459.594 ms，A/B 为 **0.993262×**，候选 wall 描述性增加 0.678%。配对 A1/B1=0.965584×、A2/B2=1.021627×，方向不一致。默认 A 的重复中位数差约3.19%，候选 B 约2.45%，均大于总体差异。

四个计时臂输出 token hashes 全部一致，verify 与四个计时臂的运行、精确自有容器清理、post-idle 均通过。CPU 预检与 GPU 安装回执分离修复已真正生效。只包含一个 ABBA block，未完成独立时钟审计及预注册 A/A 稳定性资格，不能断言微小性能退化或收益；不自动重跑以追求通过。

此结果是两个 MXFP4 实现的固定工作量比较，不是对 graph BF16 的自然 EOS FINAL 验收，也不证明生成质量恢复。此次优化没有显示模型吞吐收益。原始证据保留在 [campaign-summary.json](campaign-summary.json)、[parent-audit.json](parent-audit.json) 和 [fusion-correctness.json](verify-numeric/fusion-correctness.json)。
