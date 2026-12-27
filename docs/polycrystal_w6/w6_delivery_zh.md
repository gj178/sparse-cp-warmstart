# 多晶扩展 W6 实施与复核说明

**实施日期：** 2026-12-27  
**口径：** W6 完成新宏应力自由单轴路径的 N=12/18/24 三级与三个额外独立 RVE；完成 R3试点方差/样本量提案；完成 logger v2 接受事件和逐call计时；形成 R2新路径门槛复核包；把 M06预留槽收敛为60个互不重叠候选池。人类签字仍未伪造。

## 1. 新单轴路径多网格/多 RVE

详见 [单轴验证、R3/R2说明](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w6/uniaxial_validation_r3_r2_zh.md) 与 `uniaxial_validation_analysis.json`。三级与I1/I2/I3全部25完成增量、1切回、0错误、26帧、t=1，有限且自由宏反力为0。

- medium相对fine：最终反力`+1.118%`、平均Mises`+1.398%`、p95`+1.228%`、p99`+0.785%`、最大Mises`−4.558%`、最大SDV`−10.314%`；coarse对应`+2.668/+3.078/+2.709/+0.935/−8.323/−24.342%`。九项误差medium全部小于coarse，但极值随加密增大仍不收敛。
- 新路径全局误差远大于旧固定收缩路径：旧medium反力误差仅0.092%、新为1.118%。因此旧门槛只属于旧路径，不能静默复用。
- 四个独立实现（R0/I1/I2/I3，N12）的轴向反力CV`3.743%`、平均Mises CV`3.361%`、p99 CV`1.903%`，中心量实现间离散大于R0的medium–fine网格差；网格收敛只针对固定实现，不证明RVE代表性。

## 2. R3提案与R2复核包

R3 `r3_pilot_variance_design.json`明确统计单位为整RVE，4个独立实现只有3自由度；按t近似，相对半宽3%对轴向反力约需9个RVE，对平均Mises约8个，p95/p99约4个。工程规划提议每最终 grain-count×texture×path 分层至少10个独立RVE，最终配对功效仍待D07真实方法差值。R3签名pending。

旧W5阈值与新路径不兼容。`r2_uniaxial_gate_review_packet.json`是新路径的post-observation草案：若原样签字，medium九项全部过，coarse仅p99过、八项失败。R2签名pending；需同时考虑实现间CV与极值统计。

## 3. logger v2 与 M06

详见 [logger v2与M06说明](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w6/instrumentation_v2_and_m06_zh.md)。

- v2真实单轴运行产生857,088 calls、62完整sweeps、25条 `ACCEPT_INCREMENT`。按最后完整sweep规则：接受sweep25个/345,600 calls/1,717,023迭代；更早非最终或拒绝试验sweep37个/511,488 calls/2,666,283迭代。总4,383,306迭代中60.83%发生在非最终sweep，不能全算接受路径成本。
- `wall_us`逐call实测，但Windows时钟约1ms分辨率、841,274 calls为0 tick、15,814 calls为1/2ms；总15.823s只说明logger可见的整毫秒段，flush主导，不是推理微基准。
- 物理输出与离线全程逐位相同。Gate三列/hook已存在，但离线运行无神经预测器，三列全0，没有伪造activation；真实门控激活与推理耗时仍待在线预测器。
- M06从预留槽选60候选：dev4、train16、calibration20、final20；60 ID/120 seeds唯一、无跨角色重复，全部`data_generated=false, final_split_frozen=false`，只是D03前的候选池。

## 4. 验证与剩余

`python -m src_polycrystal.build_w6`重建输入/清单；`analyze_w6_instrumentation.py`、`analyze_w6_validation.py`、`w6_design.py`、`evaluate_w6_gate.py`量化证据。W6自动测试7项；W1–W6共60项。W6 manifest固定新输入、紧凑gzip日志及36个脚本/配置/结果；原始ODB、41.6MB明文v2 CSV、派生UMAT在本地忽略区。

W6仍未完成：R2/R3人工签字；实际多RVE功效与最终split D03/D07；门控激活/推理耗时接入；S04 PyTorch/Fortran/Abaqus在线数值一致性；生产状态账本哈希索引/重启/线程；D01 live数据捕获。W6结果使研究进入可冻结协议前的证据阶段，但尚未回答神经热启动在多晶是否有效。

