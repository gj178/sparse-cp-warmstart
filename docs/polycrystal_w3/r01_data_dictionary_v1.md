# 多晶 CPFE 扩展数据字典 v1（W3 起）

**维护任务：** R01；**版本：** `polycrystal_data_dictionary_v1`；**建立日期：** 2026-12-27。  
本字典定义 W1–W3 已产生的多晶对象、字段、单位、状态和来源。后续数据新增或字段改名必须先更新本字典和 schema 版本；W1/W2/W3 的已发布 manifest 不原地改语义。机器可读环境见 `results/polycrystal_w3/environment_lock.json`，输入角色/哈希见 `w3_input_manifest.json`。

## 1. 命名空间与通用约定

| 名称 | 约定 |
|---|---|
| scope ID | `PC-CU-W1-M01`；材料、温度、织构假设和科学问题由其冻结 |
| 候选 ID | `PC-W1-RVE30-001`（W1 首个纯 Voronoi 候选）；`PC-W2-RVE{粒数:03d}-{C|M|F}{N}`（W2 九矩阵）；W3 deck 文件名再带路径名 |
| 工作流 ID | M01–R04 沿用 `docs/polycrystal_task_tracker.csv`；当前状态与证据列优先于计划起始状态 |
| numeric encoding | 所有文本表 UTF-8；Abaqus deck 为 ASCII；浮点新表以完整双精度序列化；哈希 SHA-256 小写十六进制 |
| time | Abaqus step time，单位 s；W3 探针路径周期为 1 s；不是物理加载时间标定 |
| length/stress | 长度归一化单位立方体；应力在 MPa（与 material id 11 弹性常数一致）；力为 Abaqus 模型力单位；应变为无量纲对数/工程应变，按分量注明 |
| orientation | Bunge ZXZ `phi1, Phi, phi2`，度；与 Oxford `utilities.f::Euler2ori` 公式一致 |
| material | 商业纯铜 FCC，Oxford 原生材料 11；每粒一个 Abaqus 材料名但 PROPS(5) 恒 11；W1–W3 参数不是新批次实验标定 |
| missing values | JSON `null` 表示未定义；不以 0 代替缺失；失败的 W3 路径必须保存为失败状态而非删除 |

## 2. 材料、温度与本构字段

| 逻辑字段 | 数值/范围 | 单位 | 来源与说明 |
|---|---:|---|---|
| `phase` | single-phase FCC | – | W1 scope |
| `native_material_id` | 11 | – | Oxford UMAT PROPS(5)，落在 1–12 原生编号范围 |
| `slip_system_count` | 12 | – | `{111}<110>` FCC 八面体滑移，cubic slip=0 |
| `C11,C12,C44` | 170000,124000,75000 | MPa | id11 上游铜起点 |
| `gamma_dot_0,n,gf` | 0.001,20,0.2 | s⁻¹, –, – | power-law slip |
| `tau_c0,b` | 1.0,2.56e-4 | MPa, μm | 初始 CRSS/Burgers 矢量 |
| `hardening_model` | 5 | – | Kocks–Mecking 总位错密度 |
| `k1,k2,q1,q2` | 0.06,35,1.35,1.2 | 上游代码单位 | 未重新标定 |
| `rho0_code` | 14.98 | Oxford 代码内部单位 | 初始 SSD；不在字典中改写为实验密度 |
| `temperature` | 298 | K | `constanttemperature=1`，热膨胀为零 |
| disabled models | creep/GND/backstress/irradiation=0 | – | scope 排除项 |
| `STATEV/SDV1…12` | 每滑移系累计滑移 | 无量纲有符号量 | 当前 UMAT 输出映射；PE/PEEQ 不由其填充 |
| internal `statev_*` | stress/Fp/gammadot/tauc 等 | 按物理量 | 当前不由 ODB SDV 全量暴露；训练捕获需正式诊断输出 |

## 3. RVE 形貌与网格字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `rve_id/candidate_id` | string | 唯一候选标识；不得把不同 seed/resolution 当同一 ID |
| `grain_count` | int ≥1 | 期望晶粒数；每个最终标签必须出现 |
| `resolution` | int 或 `[Nx,Ny,Nz]` | 每轴单位体素数；W1–W3 为同一 N 的 cubic voxel |
| `master_pcg64_seed` / `seed` | int | NumPy `Generator(PCG64(seed))`；W1 纯 Voronoi 与 W2 修复源分别有自己的声明 |
| `sites/grain_id/site_x,y,z` | int,float | 周期单位立方体中的均匀站点；实际值以 CSV 为准 |
| `raw_labels` | int voxel grid | 最近周期站点 Voronoi 原始晶粒号（0-based 内部，CSV 1-based） |
| `labels/final_voxels` | int grid/count | 最终晶粒归属；每粒非空、周期面连通 |
| `elements,nodes` | int | C3D8 voxel 网格数：`N³` 与 `(N+1)³` |
| `displacement_dofs` | int | 未施加边界时按每节点 3 自由度估计；实际方程数由 BC 决定 |
| `integration_points` | int | 全积分 C3D8：8×elements |
| `periodic_boundary_face_fraction` | [0,1] | 三方向周期异种相邻体素面对/全部面对；体素网格统计，不是连续晶界面积测量 |
| `raw_extra_components` | int | W2 修复前，各晶粒额外周期面连通分量总数 |
| `relocation_events` | int | W2 小块整体转移次数；等于需要移除的额外分量数 |
| `moved_voxels_cumulative` | int | 各次转移涉及体素的累计计数；一个体素可多次换标 |
| `unique_voxels_changed` | int | 最终与原始标签不同的唯一体素数 |
| `voxels_min/max/std_population` | int/float | 最终逐粒体素数范围与总体标准差 |

W1 形貌算法为不接受断块的纯 Voronoi；W2 M03 为确定性面连通修复版本。两种算法不得混写为同一版本。Morphology 中“周期”只指体素归属/连通与站点距离的周期延续，不表示 W3 机械边界已是周期涨落条件。

## 4. 取向字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `phi1_deg,Phi_deg,phi2_deg` | float | Bunge ZXZ 角；`Phi∈[0,180]`，`phi1/phi2∈[0,360)` |
| `orientation_set_id` | string | W1 `A_uniform30`、`B_weak_cube30`；W2 `A_uniform_reference` |
| `cube_component` | bool/int | W1 B 是否由立方近邻混合分量产生；不是每个随机取向的物相标签 |
| `cube_fraction/sigma_rad` | float | W1 B：名义0.30、轴角高斯σ0.20 rad；实现7/30 |
| `misorientation_to_cube_*` | deg | 对24个立方对称取最邻近角度后的样本统计 |
| W2 nested rule | – | 站点跨粒数可嵌套；完整取向集不宣称为嵌套前缀 |

每粒对应一行取向。不同粒数/网格是否复用取向由具体 config 明示，不能仅凭 seed 相同假定流前缀。

## 5. Abaqus 输入与 W3 路径字段

| 字段/概念 | 定义 |
|---|---|
| `base_deck_sha256` | W3 路径派生时固定 W2 geometry deck 的内容哈希；材料/网格段不得静默改变 |
| `normalized_domain` | `[0,1]³`；W3 位移 `0.02` 即名义应变 0.02 |
| node set `W3_XMIN/XMAX/YMIN/YMAX/ZMIN/ZMAX` | 按解析坐标选出的面节点；N=12 时各有169节点 |
| `path_id/family` | `W3_TENSION/tension`、`W3_COMPRESSION/compression`、`W3_SHEAR/shear`、`W3_NONPROP_CYCLE/nonproportional_cyclic` |
| `prescription(set,dof,value,amplitude)` | 该面该自由度位移 = `value × amplitude(t)`；`amplitude=null` 为常量 |
| `W3_RAMP` | 0→1 线性表幅值，11点；拉伸 +0.02、压缩 −0.02、剪切 +0.02 |
| `W3_AX_COS` | `1−cos(2πt)`，0→2→0；乘0.006 得轴向位移0→0.012→0 |
| `W3_LAT_SIN` | `sin(2πt)`，0→+1→0→−1→0；乘0.008 得横向位移 |
| `nlgeom` | W3 当前为 YES；大变形运动学 |
| `initial/min/max increment` | `*Static` 三个控制量；单调路径 0.01/1e-8/0.05，非比例 0.005/1e-8/0.025 |
| `accepted frame` | ODB 中 Abaqus 接受并输出的帧；初始帧 t=0 计入帧数但不计完成增量 |
| `cutback` | Abaqus 自动增量中一次未接受尝试后的减步；必须与错误、完成率分开统计 |
| `RF/U/S/LE/SDV` | 节点反力/位移、积分点应力/对数应变/累计滑移；W3 提取检查有限性和边界路径 |
| `rigid_body_rank` | 约束方向投影到6刚体模态的秩；W3四路径均为6 |
| `W3 provisional` | 实现验证阶段载荷，未冻结为最终科研协议；不得据此宣称材料响应结论 |

## 6. 状态生命周期字段（S02/S03）

| 字段/枚举 | 定义 |
|---|---|
| `StateKey(trajectory_id, element_id, integration_point_id)` | 稀疏状态键；trajectory 非空，后两 ID 正整数，可不连续 |
| `model_fingerprint` | 与该状态流兼容的模型/架构指纹；重启时错配即拒绝 |
| `initial_payload` | 第一次有效观察前的隐藏向量，GRU 通常为全零；可为空元组表示无递推载荷 |
| `attempt_token` | 每次增量尝试单调递增、永不复用；全局迭代同令牌，切回重试新令牌 |
| `revision` | 同令牌同键的调用序号；最新修订替换较早修订 |
| `committed` | 最新一次已接受增量发布的不可变载荷与 `Epoch(step,increment,token,accepted_generation)` |
| `staged` | 当前开放令牌的候选，VALID 带有限载荷，INVALID 只带原因；不参与正常读取 |
| `QUARANTINED` | 接受帧中该键最新候选无效；旧 committed 仅取证，继续预测被拒，需显式 reset |
| `accepted_generation` | 已接受并发布状态的成功增量计数；拒绝/切回不增加；全局重置回零 |
| `abandon/rollback` | 丢弃开放令牌全部 staged，committed/代次不变 |
| `reset_key/reset_all` | 单键或全部遗忘历史；reset_all 同时撤销开放令牌；令牌计数不回退 |
| `restart snapshot` | Python 参考机仅导出已提交、隔离、代次、令牌和指纹并附 SHA-256；staged 不持久化 |
| Fortran `ledger_t` | W2/W3 自编稀疏原型；W3 新增强制 required-key 覆盖前置条件，非完整生产 UMAT 状态 |
| `delta` in prototype | W2/W3 测试用的合成隐藏增量；不是 GRU 输出或科学标签 |

## 7. 产物角色与版本

| 角色 | 路径模式 | 版本规则 |
|---|---|---|
| 冻结配置 | `configs/polycrystal_w{1,2,3}_*.json` | 变更需新 schema/version 或记录原因；哈希进入 manifest |
| 自编代码 | `src_polycrystal/`、自有测试 | 不得包含供应方源码；生成器/图/状态机分别可定位 |
| W1/W2 证据 | `results/polycrystal_w{1,2}/` | 各自 manifest 固定字节；W3 不就地重写 W2 |
| W3 机械输入 | `experiments/polycrystal_w3/displacement/*.inp` | 由 W2 base deck+W3 config 确定；manifest 记录哈希 |
| W3 实算证据 | `results/polycrystal_w3/*smoke*.json` | 单条实现烟雾；原 ODB 仅在本地忽略目录，摘要含哈希/有限性检查 |
| 外部求解器 | 本机 Abaqus 2024 / Oxford 库 | 不在 Git/公开包中；只保存输入、日志哈希和统计摘要 |

失败运行必须新增记录并保留原因、路径、输入哈希和尝试号；不得用成功运行覆盖失败行。科学终点的样本单位是 RVE×路径块或声明的聚类单位，不是积分点行数。W3 尚未建立 D01 原始 HDF5、训练/校准/最终划分或正式结果表，相关字段待后续 schema 定义。

