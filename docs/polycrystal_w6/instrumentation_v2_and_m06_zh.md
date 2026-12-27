# W6：logger v2 接受事件/逐调用计时与 M06 候选池清单

## 1. logger v2

项目自有 `experiments/polycrystal_w6/instrumentation/w6_iter_logger.inc`，由 `build_instrumented_source_w6.py` 挂到 ignored 的12周派生副本。在 W5 local iteration计数上增加：

- 每次 `w6_iter_begin`/`end` 的 Fortran `system_clock` 时长，列 `wall_us`；
- `w6_iter_gate(checked,active,used)` API及三列，供后续神经预测器/门控集成；
- `UEXTERNALDB(LOP=2)` 写独立事件文件 `ACCEPT_INCREMENT,kstep,kinc,total_time,clock_count`。

未改本构方程、残差、切线或状态更新。原始源码目录与W5 logger保持不变。实际 v2 运行任务 `w6ux` 使用相同新单轴拉伸输入，Abaqus完成25增量、1切回、0错误、t=1；CPU44 s/墙钟48 s（离线无日志24/27 s）。26帧的平均Cauchy应力、Mises、SDV、宏位移、反力及平均应力历史均与离线对照逐位相同。

### 日志/事件结果

- `w6_iter_log_v2.csv` 857,088行，43.6 MB，字段12列；`call_id`连续唯一。
- 每次完整 sweep 恰好13,824行，覆盖1728×8且元素顺序从1到1728；共 **62 sweeps**。每个sweep内kinc唯一。
- `w6_accept_events.csv` 25条 `ACCEPT_INCREMENT`，kinc1…25，证明接受事件由UEXTERNALDB实际产生。
- 后处理规则：对每个kinc，最后一条完整sweep位于其accept事件之前，标为 `accepted_final_sweep`；更早完整sweep标为 `nonfinal_or_rejected_trial_sweep`。这是由外部接受事件+调用顺序得到的确定性标签，不是Abaqus原生逐call bitset。

| 状态 | sweeps | calls | local Newton iterations | wall_us总和（1ms时钟分辨率） |
|---|---:|---:|---:|---:|
| accepted_final_sweep | 25 | 345,600 | 1,717,023 | 6,280,000 |
| nonfinal_or_rejected_trial_sweep | 37 | 511,488 | 2,666,283 | 9,543,000 |
| 合计 | 62 | 857,088 | 4,383,306 | 15,823,000 |

因此只有约39.17%局部迭代属于各增量的最后完整接受sweep；其余60.83%发生在全局平衡更新/非最终/被拒尝试。不能再用总4,383,306把所有工作都说成接受路径成本。该划分仍把每增量最后完整sweep近似为最终接受迭代；Abaqus若在最后sweep后又做无UMAT调用切回，需要更细原生事件，当前轨迹无此情况。

逐调用 `system_clock` 在Windows观测分辨率约1000us：841,274 calls得0、15,805 calls得1000us、9 calls得2000us，总计15.823s，与总CPU44s中其余求解开销分开。0值表示低于时钟tick，不代表零成本；每call flush主导I/O，故这些时长不能作推理/本征求解微基准。`w6_iter_by_increment_status.csv`逐kinc/sweep给calls、迭代、maxcall、计时。

### 门控激活的边界

`wall_us`与gate三列已存在，`w6_iter_gate` hook可被预测器调用；但离线本构运行没有神经网络/Gate，因此本次真实日志的 `gate_checked/gate_active/prediction_used` 全为0。没有伪造激活事件。真正神经门控激活统计须在D02/在线预测器接入后重跑同一logger；因此S05仅部分完成：逐call local iteration、接受事件、计时已实测，真实神经activation/推理耗时仍待。

## 2. M06 候选池

`w6_design.py` 将W45的176个预留槽选出60个候选：development4（每织构2）、train16（每织构8）、calibration20（每织构10）、final20（每织构10）。`m06_candidate_pool_manifest.json/.csv`记录唯一60个RVE ID、60个形态种子、60个取向种子（共120种子全局唯一），没有跨角色重复。角色规划：train用于拟合，development用于早期开发/预试，calibration给门控/选择，final独立锁定评价。

当前全部 `data_generated=false, final_split_frozen=false`：这是M06候选池/预留分配，不是D03最终split manifest，也无任何实际轨迹数据。D03/W8仍需在未见最终结果前按RVE/织构分层冻结实际subset与哈希；D07再按功效确定最终块数。不得把60个ID写成60个观测或训练样本。

