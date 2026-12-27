# R01：W4–W5 数据字典增补

本增补挂在 `polycrystal_data_dictionary_v1` 后，不改变 W1–W3 字段含义。新增对象及角色如下；后续若形成 v2 应合并本页并升版。

| 对象/字段 | 定义 |
|---|---|
| periodic macro node `W45_MACRO_X/Y/Z` | 每个周期模型 Part 中3个不连接单元的参考节点；ID=`常规节点数+1/+2/+3`，用于承载 `H L` 的三列 |
| periodic forest edge | 边界节点周期等价图上生成树的一条有向无环边；字段 child_id,parent_id,sign,axis,macro_node_id |
| periodic equation | 树边每个位移分量的 Abaqus 方程 `u_child_i-u_parent_i-sign*U_macro_axis_i=0` |
| macro generalized reaction | 宏参考节点反力；轴向拉伸取 `RF1(W45_MACRO_X)`，剪切取 `RF1(W45_MACRO_Y)`，只与所用面积/应变定义联合解释 |
| `W45_PBC_*` | W4–W5 周期宏应变路径前缀，区别于 W3 `W3_*` 齐次位移探针；二者不可混用为同一协议 |
| ODB `pbc_*_odb.json` | 单次周期运行摘要：源 ODB 哈希、帧/时间、有限性、宏位移误差、周期方程残差、全局历史、最终局部统计 |
| local mean/std/p95/p99/max Mises | 最终帧全部积分点等权描述统计；p99适合初步尾部比较，max为极值诊断，不能把积分点当独立RVE样本 |
| macro-strain control | 九个宏位移分量全 prescribed；横向收缩比0.3是载荷规定，不代表单轴零围压实验 |
| M05 relative difference | `(coarse_or_medium - fine)/|fine|`；原始差报告，不预设通过阈值 |
| `selected_for_run`/`data_generated` | M06预留台账状态；当前均false，表示尚未生成实际RVE数据 |
| W5 reserved seed | SHA-256命名空间派生的形态/取向PCG64种子；只是身份预留，不是观测数据或最终split |

证据版本：`w45_artifact_manifest.json` 固定配置、周期/网格输入、提取摘要、脚本和测试。原始 ODB 与临时日志在本地 ignored `temp_w45_abaqus/`，哈希见 `abaqus_w45_run_summary.json`；私有/公开边界沿用 W3 R01 文档。后续 D01 的 HDF5/manifest 字段尚未定义，不能用本增补推断已有 live 数据。

## W5 后续字段（同属 R01 维护）

| 字段 | 定义 |
|---|---|
| `free_macro_dofs` | 周期参考节点中不外加载、不 prescribing 位移的宏分量；平衡给出其值并驱动共轭广义反力为零 |
| `W5_UNIAXIAL_*` | 单轴宏应力路径；五个自由分量含侧向正应变和上三角对称剪应变，其余正则化分量固定 |
| `W5_PBC_ELASTIC_PATCH` | 30粒统一立方取向的小变形解析patch；评估平均应力、空间均匀性、SDV零 |
| `call_id` | instrumented UMAT逐调用单调唯一号；与step,kinc,element,ip构成trace key |
| `local_iterations_sum` | 单次UMAT调用内现有innerloop迭代计数之和，不等于最终接受路径迭代，包含所有已发生调用 |
| `iteration_segments/pnewdt` | 该call计数贡献段数及入口原值；当前pnewdt不充当接受/拒绝标签 |
| `W5_ITER_LOG` | 紧凑gzip原始逐call日志；41MB明文CSV在本地，哈希固定在summary |
| pending gate proposal | 看过W45数据后提出的R2可执行阈值；`official_status`在签字前不得写pass |
| GC/IND cases | GC为同主种子嵌套粒数扫描；IND为脱离此前种子与预留槽的独立形貌/取向实现，只作单个对照 |

## W6 增补字段

| 字段 | 定义 |
|---|---|
| `wall_us` | logger v2对单次UMAT调用的`system_clock`差值，Windows观测tick约1000us；0表示低于分辨率 |
| `gate_checked/gate_active/prediction_used` | 预测器可调`w6_iter_gate`写入的0/1标志；离线无神经运行全0 |
| `ACCEPT_INCREMENT` | UEXTERNALDB LOP=2事件文件记录，字段kstep,kinc,total_time,clock_count |
| `sweep_id/sweep_tag` | 每13,824调用为完整有序sweep；每kinc最后完整sweep标accepted_final_sweep，其余nonfinal_or_rejected_trial_sweep，属确定性后处理标签 |
| `IND-I1/I2/I3` | W6新单轴路径的独立RVE实现；I1沿用20269901/02，I2用20269903/04，I3用20269905/06 |
| R3 independent unit | 整独立RVE；调用/增量/IP/晶粒/RVE内重复路径不作独立样本 |
| M06 candidate pool | reservation选出的60个角色候选（dev4/train16/cal20/final20）；不是D03最终split或已生成数据 |

