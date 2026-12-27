# 多晶扩展 W4–W5 实施与复核说明

**实施日期：** 2026-12-27  
**口径：** 两周完成 M04 的周期涨落边界与四路径粗网格全解，启动并交付 M05 的 30 粒三级网格初步比较，推进 S03/S05 至全粗网格13,824个状态键的规模烟雾与调用计数，并按 W5 计划预留 M06 独立 RVE 池种子。W6 的最终收敛门槛、RVE代表性、生产状态机和正式评价仍未完成。

## 1. 核心结果

**M04 周期边界。** [周期路径说明](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w45/m04_periodic_paths_zh.md) 定义 `u=HX+w` 周期分解：3个宏参考节点规定9个宏观位移跳量，边界节点周期轨道用生成树写独立 `*Equation`，角点固定三向平移。N=12时866边界的397轨道用469条树边形成1407个方程；N=18为1946/919/1027/3081；N=24为3458/1657/1801/5403。拓扑、文本回读和 Abaqus datacheck/实算均通过。

四条 `W45_PBC_*` 周期宏应变路径在30粒 N=12粗网格均完整 t=1、0错误、1次自动切回，全部帧/全部场有限：

| 路径 | 接受帧/完成增量 | CPU/墙钟 s | 最终广义反力 | 最终平均/最大 Mises MPa | 最大\|SDV\| |
|---|---:|---:|---|---:|---:|
| 拉伸 | 26 / 25 | 21 / 25 | X1 +1177.364 | 195.651 / 309.368 | 0.04804 |
| 压缩 | 26 / 25 | 23 / 26 | X1 −1276.141 | 196.386 / 308.707 | 0.04821 |
| 剪切 | 26 / 25 | 23 / 26 | Y1 +81.6345 | 168.192 / 299.990 | 0.04710 |
| 非比例循环 | 46 / 45 | 50 / 59 | X1 −93.716, Y2 +113.548 | 208.085 / 344.451 | 0.005246 |

周期宏位移最大误差约 `1.42×10^-9`，周期方程残差最大 `0.87–1.80×10^-9`。拉伸/压缩规定横向收缩比0.3，是宏应变控制而非单轴零围压物理试验；所有数值用于实现筛查，不作材料或性能结论。原始 ODB 留在本地 ignored `temp_w45_abaqus/`，摘要与哈希进入证据包。

**M05 三级网格。** [初步网格比较](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w45/m05_initial_mesh_comparison_zh.md) 固定30粒/同站点/同周期拉伸协议，完整求解 N=12/18/24：

| 指标 | coarse N12 | medium N18 | fine N24 |
|---|---:|---:|---:|
| C3D8 / 积分点 | 1728 / 13824 | 5832 / 46656 | 13824 / 110592 |
| CPU / 墙钟 s | 21 / 25 | 71 / 99 | 173 / 309 |
| 最终轴向广义反力 | 1177.364 | 1175.895 | 1174.818 |
| 平均逐点 Mises MPa | 195.651 | 192.691 | 190.271 |
| p95 / p99 Mises MPa | 255.314 / 273.835 | 252.512 / 273.203 | 249.450 / 272.910 |
| 最大 Mises MPa | 309.368 | 328.748 | 348.211 |
| 平均 / 最大 \|SDV\| | .0036487 / .048043 | .0036194 / .054506 | .0035979 / .061897 |

相对fine：最终轴向反力 coarse +0.2167%、medium +0.09162%；全曲线归一化RMSE 0.1482%/0.06266%；平均Mises +2.827%/+1.271%；p95 +2.351%/+1.228%；p99 +0.3388%/+0.1074%。八项预列指标中medium的绝对相对差全部小于coarse（8/8改善），四个符号指标在三级全为正。另一方面，单点最大Mises和最大SDV在fine更高，粗网格相对fine分别−11.16%/−5.59%与−22.38%/−11.94%，说明极值统计未稳定；不能凭平均/中位趋势掩盖尾部极值敏感性。没有预设通过阈值，也不宣称局部已收敛。

离线库不输出局部Newton总次数；三级仅能确认均25完成增量、1切回0错误及原始CPU/墙钟。时间是一次运行观察，不是交替重复基准。M05继续到W6：R2据原始差异设门槛、增加晶粒数/RVE、接入S05局部迭代日志。

## 2. S03/S05、M06 与 R01

**S03/S05 规模烟雾。** [账本规模说明](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w45/s03_state_ledger_scale_smoke_zh.md)：Fortran账本从容量1动态增至16384，覆盖30粒 N=12全部 `1728×8=13824` 个唯一 element/IP 键。全体提交代次1、全量回读无串写；全体13,824候选随拒步放弃后committed不变；新令牌从旧committed重算并接受至代次2。测试同时人工计数41,472次stage调用、27,648次接受键提交、13,824个被放弃候选，作为W5仪器化起步。它仍是线性查找、Debug/check正确性证据，不是性能、线程或生产GRU结果；哈希索引、重启、正式逐调用日志、并发和真实UMAT接入留W6/S04–S06。

**M06/W5预留。** [池预留说明](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w45/m06_pool_seed_reservations_zh.md)：按development8/train32/calibration16/final32容量×两种织构预留176个唯一RVE ID与352个互不冲突的形态/取向种子。当前全部 `selected_for_run=false, data_generated=false`，只是防泄漏预留，不是最终样本量、split或已生成数据；D03/D07后续冻结。

**R01。** [W45字典增补](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w45/r01_data_dictionary_addendum_w45.md) 定义宏参考节点/树边、广义反力、W45路径前缀、ODB摘要、差值口径与预留状态。沿用W3私有/公开边界；原始ODB、许可库及日志不打包。

## 3. 复现与证据

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src_polycrystal.build_w45
.\.venv\Scripts\python.exe -X utf8 -m src_polycrystal.summarize_w45_runs
.\.venv\Scripts\python.exe -X utf8 -m src_polycrystal.analyze_w45_mesh
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -p "test_polycrystal_w45.py" -v
```

`build_w45`生成周期/三级输入、运行自有Fortran规模烟雾、写M06预留与manifest；`summarize_w45_runs`读取本地Abaqus原始日志/ODB哈希生成运行总表；`analyze_w45_mesh`从三个ODB摘要生成相对差与图。没有本地原始ODB时不能重跑后两步，但冻结的摘要/哈希和图仍在证据包。W45自动测试10项，连同W1–W3的37项共47项回归通过。W45 [manifest](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w45/w45_artifact_manifest.json) 的SHA-256在交付回执给出。

R2应审阅周期宏应变横向条件、非比例路径幅值、p99与极值分歧及收敛门槛；R3确认M06预留未当样本、不泄漏；R04/R02在W6决定是否补网格/晶粒池。未进行多RVE功效分析、最终协议锁定、零样本/重训练或端到端计时。

