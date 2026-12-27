# M06/W5 启动：独立 RVE 池的种子预留

**状态：** W5 只建立防碰撞的独立 RVE 身份/种子预留台账，尚未生成这些 RVE 的力学结果、轨迹或最终 split；D03 冻结实际 split、D07 决定样本量。机器文件 `results/polycrystal_w45/m06_pool_seed_reservations.json/.csv`，生成器 `src_polycrystal/pool_reservations.py`。

按角色预留每织构的最大容量：development 8、train 32、calibration 16、final 32；两种 scope 织构候选 `A_uniform_reference` 与 `B_weak_cube_sensitivity` 各有同样容量，共176个 RVE 标识。每个记录有 split_role、texture、slot、独立 morphology_seed 与 orientation_seed；种子由带命名空间字符串的 SHA-256 派生，截取后映射到 `[1,2×10^9]`。审计确认176个 RVE ID 唯一、352个种子的全局集合也唯一（形态与取向命名空间亦不重叠）。

全部记录当前 `selected_for_run=false`、`data_generated=false`。这些是**预留槽位**，不是已经创建176个训练样本，也不是功效分析后的最终块数。后续在 D01/D03/D04/D05/D07 中只引用具体 RVE ID；任何已用于开发/早停/门控选择的 RVE 不得移入 calibration/final，最终独立池必须在 E01 前冻结。W5 的预留让后续数据从一开始就带有不可混淆的轨迹/样本键，避免同 RVE 跨集合泄漏。

当前没有为预留槽生成取向/形貌数据，更没有任何性能、迁移或统计显著性结论；M06 到 W6 仍需在 M05 结果和 R3 审阅后完成实际池清单。

