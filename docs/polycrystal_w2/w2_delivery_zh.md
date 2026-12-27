# 多晶扩展 W2 实施与复核说明

**实施日期：** 2026-12-27  
**口径：** 按 18 周主计划执行 W2：收口 M02 的 W1–W2 建库阶段，启动 M03（W2–W5），交付 S02（W2–W3）的可执行参考语义和 S03（W2–W6）的自有 Fortran 稀疏账本烟雾原型。W2 不把尚需 R2 力学签字或后续周实测的条目标成最终验收。

## 1. 本周产出

| ID | W2 产出 | 已得到的证据 | 尚未完成 |
|---|---|---|---|
| M02 | W1 两套可重建候选、生成器、图件和 Abaqus datacheck 已归档到总跟踪表 | 11 项 W1 测试继续通过；W2 又有 18 项测试通过 | R2 审阅；最终织构/粒数选择依赖后续力学结果 |
| M03 | 30/60/100 粒 × coarse/medium/fine 九候选设计、确定性形貌/取向记录、九份 model-only 输入、自由度/存储/耗时估算 | 九份输入逐份回读；570 条逐粒统计闭合；图件与哈希 manifest | W3–W5 的真实边界、载荷、实测耗时和收敛筛选 |
| S02 | 令牌化状态生命周期的可执行参考机、状态图、12 项自动测试、综合事件轨迹 | 接受/拒绝/切回/重置/重启/隔离全部通过 | W3 R2 机械语义签字；生产 Fortran 等价实现 |
| S03 | 自有无锁外部状态的动态稀疏键账本 Fortran 模块与测试程序 | Intel ifort 实际编译返回 0；5 组运行检查返回 0 | 完整 required-key/restart/日志/并发、UMAT 接入、真实 GRU 数值与性能 |

M02 的 W1 交付物仍见 `docs/polycrystal_w1/w1_delivery_zh.md`；W2 没有改写 W1 的纯最近站点 Voronoi 记录。主跟踪表 `docs/polycrystal_task_tracker.csv` 已改为当前状态/证据列。

## 2. M03：九候选矩阵

设计配置为 `configs/polycrystal_w2_m03_candidates.json`，说明为 `docs/polycrystal_w2/m03_candidate_matrix_zh.md`。N=12/18/24 对应：

| 指标 | coarse N12 | medium N18 | fine N24 |
|---|---:|---:|---:|
| C3D8 单元 | 1,728 | 5,832 | 13,824 |
| 节点 | 2,197 | 6,859 | 15,625 |
| 全自由位移 DOF 估计 | 6,591 | 20,577 | 46,875 |
| 全积分点 | 13,824 | 46,656 | 110,592 |

每粒数和每网格组合各有一份输入，共九份，在 `experiments/polycrystal_w2/candidates/PC-W2-RVE*.inp`，合计约 9.78 MB。它们均为确定性的、含周期面连通修复的单位体素形貌，带 Haar 均匀参考取向后处理材料表，并沿用中性输入检查步；没有载荷或边界条件。W1 的 Abaqus datacheck 已验证同一导出器的 30 粒参考/敏感性两份输入；W2 的九份只进行生成器内网格检查和独立文本回读，没有声称已做九次 Abaqus 运行。

形貌主种子统一为 `20261227`。30 粒和 60 粒站点确为更大粒数样本的前缀，同一粒数在三级网格复用完全相同站点。原始 Voronoi 的孤立体素小块按面邻居多数确定转移；各候选改变的唯一点数为 0–8，最终每个晶粒都恰有一个周期面连通体且非空。100 粒粗网格最小粒仅 4 体素，是后续筛选应审查的预期边界。取向仍只用 scope 中的 Haar 参考候选，不把 W1 弱立方敏感性混入矩阵。

W1 历史基准给出 1000 单元全拉伸 CPU 24 s、墙钟 26 s；W2 只按单元数线性外推为 41.472/139.968/331.776 CPU s 和 44.928/151.632/359.424 墙钟 s。**这些不是九候选实测值**，无误差条，第一条 W3/W4 实测产生后必须重标定。存储同样按 W1 审计的稠密数组线性外推：普通 GRU 约 14.75/49.45/117.00 MiB，门控约 16.07/53.90/127.55 MiB，稀疏参考约 2.91/9.80/23.21 MiB；Oxford 启动表本身约 1.08 GB，实际进程峰值与 ODB 磁盘尚未测。九候选都超过旧 `ce=1000`，必须在后续动态实现后才能做神经在线运行。

结果：`results/polycrystal_w2/m03_candidate_matrix.json/.csv`、`m03_grain_voxel_statistics.csv`、`m03_nucleation_sites.csv`、`m03_orientations_uniform_reference.csv`、`fig_w2_m03_candidate_matrix.png/.pdf`。

## 3. S02：明确事务语义

说明为 `docs/polycrystal_w2/state_machine_s02_zh.md`，参考实现是 `src_polycrystal/state_machine.py`。每个积分点以 `(trajectory, element, ip)` 稀疏三元键标识，每次增量尝试有永不复用的正整数令牌；调用只读旧 committed，把候选写在 staged 的带修订记录里。同一键同尝试重复调用覆盖上一修订，只有最终接受才可发布；拒步/切回按旧令牌整体放弃，新尝试从同一旧 committed 重算。

W2 选定的安全规则是：同一尝试较晚一次调用无效时替换较早有效候选；接受时该键隔离而不写入无效载荷，其他健康键照常提交，之后必须显式单键重置才能再预测。缺失任一 `required_keys` 时整次接受抛错且不改变任何状态，候选保留到补齐。重复接受/迟到调用被拒。单键重置只撤销该键及其开放候选；全局重置同时撤销开放令牌和全部历史。重启快照只含已提交键、Epoch、隔离集合和单调令牌，带模型指纹与 SHA-256 校验，开放尝试不得导出；损坏/错模型快照拒绝。

对递推 GRU，只要在一个最终接受增量内完成有效前向，就推进隐状态，即使该次初值被门控弃用；这表示模型观察了已接受应变历史。若门控在调用网络前合法跳过整个网络，就没有隐藏载荷推进，不伪造候选。该口径与“最新无效调用隔离整键”需要 R2/R1 在 W3 确认。

12 项 Python 测试通过，覆盖三键隔离、延迟提交、重复调用修订、切回、最新无效覆盖、NaN、缺失键原子性、封闭令牌、单键/全局重置、快照往返与篡改、无递推空载荷以及非法参数。`state_machine_walkthrough.json` 记录一条综合事件流：3 次尝试开始、2 次接受、1 次放弃、6 次调用、5 个有效候选、1 个无效候选、1 次替换、最终 2 个健康 committed 键和 1 个隔离键。

## 4. S03：自编 Fortran 稀疏账本原型

说明为 `docs/polycrystal_w2/s03_sparse_ledger_w2_zh.md`。新源码位于 `experiments/polycrystal_w2/state_ledger/`，全部为项目自编，不含供应方源码。`ledger_t` 用灵活数组保存键、已提交/候选隐藏向量、令牌、修订与隔离标志；提示容量只给 1 时，四个不连续键使实际容量自动增到 4。测试使用两个元素和每元素两个不同 IP，并进一步覆盖同键重复调用、拒步、隔离/重置、NaN 和非有限检查。

实际验证命令由 Intel oneAPI 的 `ifort` 执行，编译参数 `/standard-semantics /Od /traceback /check:all /libs:dll`，编译和测试程序均返回 0，输出为：

```text
PASS sparse_growth_keys=4 capacity=4 committed=0
PASS repeated_call_from_committed_base revision=2
PASS cutback_rollback_and_fresh_token_retry
PASS invalid_latest_call_quarantine_reset_and_nonfinite_guard
PASS global_reset_invalidates_open_token_and_history
ALL_TESTS_PASSED case_groups=5
```

该证据在 `results/polycrystal_w2/state_map_fortran_smoke.json/.txt`。原型尚未实现完整 required-key 覆盖、重启持久化、日志计时、哈希索引或线程锁，也没有接入 Oxford UMAT、没有替换真实 GRU 隐状态；它只证明项目可以正常编译并运行一个按任意整数键隔离、动态扩容、按令牌提交/放弃的核心账本。并发安全、峰值内存和真实预测器数值一致性留待 S04–S06。

## 5. 复现与验证

仓库根目录：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src_polycrystal.build_w2
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -p "test_polycrystal_w2*.py" -v
```

`build_w2` 会生成九候选、图、参考状态轨迹并调用本机 ifort 重新编译运行烟雾测试；不需要 Abaqus。W2 自动测试共 **18 项**：`test_polycrystal_w2_state_machine.py` 12 项与 `test_polycrystal_w2_matrix.py` 6 项；W1 的 11 项回归也继续运行。W2 证据清单为 `results/polycrystal_w2/w2_artifact_manifest.json`，包含冻结配置、源码、九份输入及结果文件哈希。

W2 后仍未做：M04 边界/载荷、M05 真实网格与代表性比较、D01–D02 多晶 live 轨迹或零样本推理、生产版 S03/S05/S06。R2 需审阅状态语义、晶粒连通修复和候选矩阵；R3 需确认矩阵仅用于力学设计、不进入训练/最终统计。审阅意见应书面加入后再更新状态。

