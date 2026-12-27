# W8：冻结独立划分、多晶专用训练与真实 Newton 评价

## 1. D03：先冻结，再生成结果

[冻结划分](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w8/d03_frozen_split.json)保留 M06 的60个预留槽和120个唯一随机种子，并在新RVE结果产生前启用5个全新RVE：2个训练、1个验证早停、1个校准、1个最终。验证RVE只能由原预留train槽晋升，不能由final或calibration降格；`DEV-R0-UNIAXIAL`不参与拟合、早停或阈值选择。所有角色RVE不同，激活的10个种子唯一。

本次实际生成的是单一路径 `W5_UNIAXIAL_TENSION`、30粒、12³ C3D8、1728单元×8积分点的五RVE工程试点；其余55个槽仍冻结但未生成。5个RVE不是完整confirmatory样本，不用于声称最终RVE统计功效。

| 角色 | RVE | 接受调用行数 | HDF5 |
|---|---|---:|---:|
| train | PC-RVE-TRAIN-A-001 | 345,600 | 68.1 MB |
| train | PC-RVE-TRAIN-A-002 | 345,600 | 68.1 MB |
| validation | PC-RVE-TRAIN-A-003 | 345,600 | 68.1 MB |
| calibration | PC-RVE-CALIBRATION-A-001 | 345,600 | 68.1 MB |
| final | PC-RVE-FINAL-A-001 | 345,600 | 68.1 MB |

每个RVE均由真实Abaqus 2024运行到t=1并正常完成25个接受增量。每份数据含25×1728×8条element/IP/增量状态；`input_raw`为演化晶格系前一应力、`0.5 log(FF^T)`工程Hencky应变、真实DSTRAN、12个有符号SDV，`target_raw`为晶格系接受应力增量。所有值有限，捕获的前一应力与下一接受真值最大差为0。原始574 MB捕获CSV在哈希与转换后删除，紧凑HDF5及摘要保留；见 [捕获摘要](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w8/capture)。

运行中确认本机Abaqus ODB路径解析器会在中文用户名临时路径下崩溃；捕获驱动现固定使用工程内ASCII `tmp`，并用同一冻结输入复现25增量完成。此问题属于运行环境，不是材料模型失败。

## 2. 多晶专用归一化与五种子GRU

归一化器只流式统计两个train RVE的691,200个状态，均值和总体标准差均来自train；不含验证、校准、最终或开发RVE。与继承单胞归一化相比，多晶应力目标均值明显非零（最大绝对值2.489 MPa），目标尺度约为旧尺度的0.49–0.66倍，证实直接沿用单胞归一化不合适。见 [train-only normalizer](https://github.com/gj178/sparse-cp-warmstart/blob/main/data_polycrystal_w8/normalizer_d03_train_only_v1.json)。

五个种子使用相同状态字典结构和 `30→64→6` GRU、相同train数据与train-only归一化，仅改变初始化/批次随机性；单独validation RVE只用于逐epoch选择和早停。每个种子训练116–129秒，最佳epoch 78–80。

| 种子 | 最佳epoch | validation分量RMSE MPa |
|---:|---:|---:|
| 20261224 | 78 | 1.026 |
| 20261225 | 79 | 1.022 |
| 20261226 | 80 | 1.030 |
| 20261227 | 80 | 1.026 |
| 20261228 | 80 | 1.034 |

五模型直接平均的开放环增量评价如下。目标单位均为MPa；分量RMSE是模型预测接受应力增量相对捕获接受增量的误差，不是把每个积分点当作独立RVE的统计结论。

| RVE角色 | 多晶五GRU集成 | 继承单胞五模型 | 零增量持久基线 | 相对继承模型RMSE下降 |
|---|---:|---:|---:|---:|
| validation | 0.979 | 1.647 | 4.823 | 40.5% |
| calibration | 0.969 | 1.672 | 5.040 | 42.1% |
| final（未用于选择） | **0.986** | **1.634** | **4.796** | **39.6%** |

最终RVE上多晶集成MAE为0.449 MPa、P95绝对分量误差2.299 MPa、P99为4.329 MPa、最大分量误差16.10 MPa，增量Mises误差RMS为3.552 MPa。均值RMSE显著改善，但尾部和最大误差仍大，不能把约1 MPa的总体RMSE解释为每个状态都可靠。详细数值及每种子结果见 [增量评价](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w8/evaluation/increment_metrics.json)。

## 3. 稀疏MLP与校准门控

稀疏对照是一个24隐单元tanh单隐层直接增量MLP，仅894个参数，无历史状态、无数据增强，使用相同30特征与poly train-only归一化，validation早停。其validation/final分量RMSE为2.970/2.965 MPa，虽优于零增量基线，却明显差于GRU和继承单胞集成；说明历史状态和专用归一化共同重要，不能只换归一化而不处理点态信息缺口。本次只训练固定种子20261226的一个MLP架构作为筛选对照，尚不等于原计划D05的五MLP种子与完整架构敏感性结论。

门控只使用校准RVE：冷却record日志给出五模型预测的逐状态最大分量标准差 `stdmax`，预先取校准中位数0.276672 MPa，接受 `stdmax≤阈值`。它覆盖172,801/345,600条（50.0003%），被接受状态的calibration分量RMSE由全量0.977降至0.527 MPa。阈值在打开final Newton结果前写入 [门控选择](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w8/gate_selection_calibration.json)，final不重调，实际覆盖170,605条（49.365%）。

导出的五模型Fortran权重与train-only归一化先通过真实Abaqus record日志对Python五模型集成的独立复核：calibration/final各345,600行，最大分量差5.33e-5/5.07e-5 MPa，均低于1e-4 MPa。见 [多晶Fortran parity](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w8/fortran_poly_parity.json)。这把“权重/归一化/旋转ABI正确”与后续Newton效果分开。

## 4. 真实Newton：局部工作下降，端到端仍无净收益

每个RVE比较三种求解语义：`off`为预编译solver不运行预测器；`record`真实运行五GRU并记录但不改变初值；`hybrid`把接受预测仅作为Oxford晶粒内部 `CP_Dunne` Newton初值，本构、残差、容差和全局平衡算法未改。MLP只运行其真实hybrid。每次均正常完成25增量、1次自动切回、0错误，接受终态应力与原始捕获最大差：off/record为5.68e-14 MPa，多晶GRU hybrid为3.81e-6 MPa，MLP为3.81e-6 MPa（cal）和2.38e-7 MPa（final）。因此解一致到受收敛容差影响的微小数值差，但并非逐位相同。

| RVE | 方法 | 使用预测的状态 | 全局Newton迭代 | Abaqus分析CPU s | 晶内局部Newton工作总和 | 相对同RVE record局部工作变化 |
|---|---|---:|---:|---:|---:|---:|
| calibration | off | 0% | 42 | 26 | — | — |
| calibration | GRU record（冷） | 0% | 42 | 97 | 4,646,879 | 基线 |
| calibration | GRU 无条件 hybrid | 100% | 42 | 98 | 3,743,632 | **−19.44%** |
| calibration | 校准标准差门控 hybrid | 50.00% | 42 | 99 | 4,296,861 | −7.53% |
| calibration | MLP hybrid | 100% | 42 | 34 | 5,120,622 | **+10.19%** |
| final | off | 0% | 40 | 26 | — | — |
| final | GRU record（冷） | 0% | 40 | 102 | 4,509,059 | 基线 |
| final | GRU 无条件 hybrid | 100% | 40 | 100 | 3,635,793 | **−19.37%** |
| final | 校准标准差门控 hybrid | 49.36% | 40 | 101 | 4,191,502 | −7.04% |
| final | MLP hybrid | 100% | 40 | 34 | 4,849,045 | **+7.54%** |

局部工作总和来自真实Fortran每次UMAT call累计的 `CP_Dunne`迭代次数；全局迭代、切回、CPU取自Abaqus `.msg`分析摘要。五个final任务并发运行，故墙钟受共享CPU影响，不把墙钟差当作生产加速结论；使用每进程分析CPU时间。

核心结果在calibration与未参与阈值选择的final上一致：

1. 多晶五GRU初值把晶内Newton工作降低约19%，门控只对约一半低分歧状态使用预测，仍降低约7%；两者没有减少Abaqus全局平衡迭代或切回。
2. CPU推理代价远大于节省的晶内Newton：off为26 s，五GRU record已需97–102 s，hybrid仍约98–100 s；门控也约99–101 s。与真正关闭预测器相比端到端分析CPU为约3.7–3.9倍，当前实现没有净速度或成本收益，不得部署为加速器。
3. 稀疏MLP推理较轻（34 s），但不准确初值反而增加cal/final晶内Newton工作10.2%/7.5%，且仍比off慢约31%，应淘汰当前直接点态方案。

上述证据支持“多晶专用归一化、五GRU和预测一致性有效；当前CPU在线推理过重，Newton局部收益不足以抵消推理成本”。下一步优化应优先做推理部署效率（小模型/蒸馏/批量化/C++或更低开销实现）和门控成本，或先证明跨更多路径、多独立RVE的尾部门控效用；在端到端收益出现前不建议继续堆叠邻域特征或更大模型。

## 5. 完成边界与仍未关闭的问题

- D03：60槽角色层级已冻结，实际只生成五RVE、单一路径试点；RVE代表性、统计功效和R2/R3签署仍未完成。
- D04：五个配对种子多晶专用训练与严格RVE-disjoint验证已完成，但仅单一路径；反向、剪切、非比例、变幅和压缩的泛化尚未验证。
- D05：完成一个894参数稀疏MLP筛选对照，未完成原计划的五MLP种子/架构敏感性；现有负结果不支持继续扩大该直接点态MLP。
- D06：校准RVE选择了门控阈值并在final固定使用；门控只针对一个路径和一种推理实现，不能外推为通用门槛。
- 端到端：局部Newton下降是真实的中间指标收益，但CPU推理成本使净分析时间明显增加；尚无可报告的wall/CPU加速、生产网格或并行扩展收益。
- S06：线程安全、原子拒绝/回滚、异常中止与重启压力测试仍未关闭；本次成功运行不替代这些软件可靠性验证。

所有数值、真实求解日志和文件哈希由 [W8 manifest](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w8/w8_artifact_manifest.json)固定；可复现入口为 `src_polycrystal/w8_*.py` 与 `tests/test_polycrystal_w8.py`。
