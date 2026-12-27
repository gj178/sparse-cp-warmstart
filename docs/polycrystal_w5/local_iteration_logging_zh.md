# W5：真实多晶塑性运行的逐 UMAT 调用局部 Newton 日志

## 1. 接入方式与可追溯边界

项目自有 logger 为 `experiments/polycrystal_w5/instrumentation/w5_iter_logger.inc`。`src_polycrystal/build_instrumented_source.py` 把许可源复制到本地 ignored `temp_w5_instrumented/src`，在派生副本的 UMAT/CP_Dunne 只增加以下钩子：

- `set_call_context` 后、`solve` 前：`w5_iter_begin(NOEL,NPT,KINC,JSTEP(1))`；
- 原有三处局部迭代贡献出口（Dunne 内循环两处、Hardie 反演一处）同步调用 `w5_iter_add(it)`；
- `solve` 返回后：`w5_iter_end(PNEWDT)` 写一条CSV并刷新。

没有改动残差、应力、切线、硬化、状态更新或切回逻辑；供应方原目录未改，派生副本和原始ODB留在忽略临时区。`CP_W5_ITER_LOG` 指定日志路径；未设置或求解器以离线库运行时 logger不写I/O。日志字段：

`call_id,kstep,kinc,element,integration_point,local_iterations_sum,iteration_segments,pnewdt`

`local_iterations_sum` 是一次 UMAT 调用内所有现有 innerloop 计数贡献之和，`iteration_segments` 是贡献次数。每行由调用号与 `(step,increment,element,IP)` 唯一标识；原始 CSV 连同每增量/每键聚合均可逐行追溯。

## 2. 实测运行

对 `W5_UNIAXIAL_TENSION` 的 N=12、30粒、1728 C3D8/13824 IP 输入用派生源码在 Abaqus 2024 中实际编译并完整求解。无日志离线对照使用相同输入/物理模型。运行结果：

- 25完成增量、1次自动切回、0错误、26接受帧；派生UMAT编译/运行成功。
- 原始日志 `w5_iter_log.csv`：857,088行调用，41.0 MB，`call_id` 从1连续到857088且唯一；`kinc` 覆盖1…25；恰好覆盖1728×8=13,824个唯一 element/IP 键。
- 857088/13824=62：每个键全程恰好被调用62次，与25个增量的多轮全局平衡更新一致。
- 原始CSV SHA-256：`b71ae49e0150a36f0e1a8f2730049c1be81100352051b7080de661450efcd967`；确定性gzip存档 `w5_iter_log.csv.gz` 约4.48 MB，摘要记录其哈希。大CSV只在本地，由gzip和派生聚合保存。

局部工作量汇总：

| 指标 | 数值 |
|---|---:|
| 所有调用局部Newton迭代总和 | 4,383,306 |
| 正迭代调用 | 843,264 |
| 零迭代调用 | 13,824（首批弹性调用） |
| 正迭代调用均值 | 5.1980 |
| 单次调用最大值 | 15 |
| 有一个迭代计数段的调用 | 843,264 |
| 零段调用 | 13,824 |

逐 `kinc` 的调用行数、迭代和、最大单call等见 `w5_iter_log_by_increment.csv`；逐 `(element,IP)` 总调用、总迭代、最大单call等见 `w5_iter_log_by_key.csv`（13,824行）。检查表明逐键总调用均62，总局部迭代范围/均值记录在 `w5_iter_log_summary.json`。

## 3. 物理等价性与计时污染

派生源码运行产生的整个26帧：

- 最终平均六个Cauchy应力分量、平均Mises、最大|SDV|与离线对照逐位相同；
- 全部帧的九个宏参考位移历史、九个参考反力历史、体积平均应力历史逐位相同。

因此本机这次日志钩子没有改变物理输出或增量轨迹。开启日志的CPU42 s/墙钟45 s，离线无日志CPU24 s/墙钟27 s；每call flush与41MB写入显著增加约18 s墙钟。这只说明诊断路径有成本，不能作为logger开销精确估计或性能基准；正式计时必须关闭日志并另行验证同源无日志输出一致。

## 4. 语义限制

日志覆盖每次 UMAT 调用，包括同一增量的多轮全局Newton、最后的接受迭代以及切回前的试验调用。总局部迭代4,383,306是**到接受为止的总尝试局部工作**。当前`pnewdt`记录的是UMAT入口原值`1e36`，并没有携带切回请求或接受/拒绝标签；因此不能仅凭CSV把每行标成accepted/rejected，也不能把某增长量的全部迭代直接称为最终接受路径工作量。后续需由外部Abaqus事件/尝试令牌关联接受状态。

本日志尚未包含门控激活、预测是否被采用、每call推理耗时或网络分支耗时；目前解决的是“真实多晶UMAT每element/IP/increment都有局部Newton计数并可溯源”，为S05后续activation/timing与S06压力测试提供基础。

