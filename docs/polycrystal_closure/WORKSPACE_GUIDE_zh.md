# 多晶工作区索引

## 建议阅读顺序

1. [方法与边界报告](polycrystal_methods_boundary_report_zh.md)：最终方法、结果、边界和局限。
2. [W19匹配静默计时](../polycrystal_w19/w19_matched_silent_timing_zh.md)：实际W16拉伸专家、旧H32与非静默诊断三种口径的校正，以及四对反平衡结果。
3. [任务追踪表](../polycrystal_task_tracker.csv)：各任务状态、证据与待签角色。
4. [W16优化交付](../polycrystal_w16/w16_optimization_delivery_zh.md)：路径专家、安全门控、真实Newton和交替计时；旧静默记录已标明为W9 H32历史证据。
5. [W16之后修订安排](../polycrystal_post_w16_revised_plan_zh.md)：为什么默认收口为边界报告、成本表述如何校正及何时重开正向前沿。
6. [发布候选清单](../../results/polycrystal_closure/release_candidate_manifest.json)：脱敏发布候选包及其哈希。

## 目录职责

| 目录/文件 | 内容 |
|---|---|
| `docs/polycrystal_*.md` 与 `docs/polycrystal_w*/` | 逐周范围、方法、交付与状态；以 `docs/polycrystal_closure/` 为最终汇总 |
| `src_polycrystal/` | RVE、路径输入、在线捕获/预测、训练、评价、图表和manifest生成代码 |
| `tests/` | 项目自有自动测试 |
| `configs/polycrystal_*.json` | 冻结的RVE、路径、验证和协议配置 |
| `experiments/polycrystal_*` | 输入deck和派生源码；受许可的第三方源码/二进制不进入公开包 |
| `data_polycrystal_w*/` | 真实接受状态HDF5与train-only归一化器 |
| `models/` | 训练后的PyTorch权重；具体哈希见对应manifest |
| `results/polycrystal_w*/` | 逐周数值结果、日志、静默计数、原始JSON和manifest |
| `results/polycrystal_w19/` | 关闭W18后追加的实际W16拉伸专家四对匹配静默计时及逐轮证据 |
| `results/polycrystal_closure/` | 最终claim ledger、统计边界、成本分解、图、源数据、报告发布候选 |
| `manuscript/` | 用户原有手稿工作区；本轮收口没有改写其中文件 |
| `_cleanup_quarantine_20261227/` | 本次整理移出的临时构建目录和明文大日志；可回退 |

## 证据与可复现性

- 各周`*_artifact_manifest.json`/发布候选ZIP记录文件大小与SHA-256；原始大日志通常已被确定性gzip或派生摘要替代。
- 最终报告中的scope以`results/polycrystal_closure/statistical_scope.json`为准：独立单位是整RVE；模型种子、积分点、UMAT调用和同一RVE路径条件不是额外独立RVE。
- 最终分类是“方法与局部效用正向、工程端到端边界”。没有新最终RVE结果，也不宣称在线净加速。

## 隔离区

`_cleanup_quarantine_20261227/quarantine_manifest.json`记录24个被移动项的原始路径、隔离路径、大小；明文日志另含SHA-256。没有删除文件。

回退某一项时，将其从隔离区移回`original_path`。确认不再需要隔离区后，可由用户显式执行`Remove-Item -LiteralPath '_cleanup_quarantine_20261227' -Recurse -Force`永久释放约5.05 GB；在用户确认前保留该目录。
