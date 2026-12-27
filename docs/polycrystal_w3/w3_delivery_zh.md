# 多晶扩展 W3 实施与复核说明

**实施日期：** 2026-12-27  
**口径：** W3 启动 M04（W3–W5）并提交四条位移加载路径、运动学检查和 Abaqus 实测；推进 S02/S03 的 Fortran 事务契约；按 R01 建立数据字典、环境锁、输入 manifest 和私有/公开边界。周期 MPC、其他三条完整求解、最终协议与科研结论均不在 W3 虚报完成。

## 1. 本周交付总览

| 任务 | W3 产物 | 已执行的验证 | 仍待后续 |
|---|---|---|---|
| M04 | 30 粒 N=12 粗候选上的 tension/compression/shear/nonproportional cyclic 四份位移控制输入、解析幅值、终止规则、路径图 | 初值/端点/秩6/文本回读；四份 datacheck；tension 完整实算+ODB 提取 | periodic MPC、其余三路径实算、最终幅值/协议冻结 |
| S02/S03 | W3 扩展在 W2 自编 Fortran 账本上实现 required-key 原子覆盖前置条件 | ifort 实际编译/运行 5 组；缺失必需键不改变代次、提交、候选或令牌 | 重启序列化、哈希索引、日志/计时、线程、UMAT 接入 |
| R01 | [数据字典 v1](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w3/r01_data_dictionary_v1.md)、[私有/公开边界](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w3/r01_private_public_boundary_zh.md)、`environment_lock.json`、`w3_input_manifest.json` | 包版本/requirements 哈希/Git 现状；输入角色与字节哈希 | 公开 release、脱敏打包、后续数据 schema |

R01 的 v1 字典覆盖材料、形貌、取向、Abaqus 路径、状态生命周期和产物角色；后续改字段须升版，不能改 W1/W2/W3 已发布 manifest 的含义。

## 2. M04：四条可复核位移路径

详细定义见 [M04 位移路径说明](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w3/m04_displacement_paths_zh.md)，冻结输入为 `configs/polycrystal_w3_m04_displacement_paths.json`，生成器为 `src_polycrystal/w3_displacement.py`。派生自 W2 `PC-W2-RVE030-C12`：30 粒、1728 C3D8、2197 节点、13824 积分点、`nlgeom=YES`。几何/材料段哈希固定为 `6817c817…9192b1b`，W3 只增加面节点集合、幅值、边界、步和输出请求。

| 路径 | 控制方式 | 终点/循环范围 |
|---|---|---|
| `W3_TENSION` | x=1 面 U1=+0.02·ramp；x/y/z 低坐标面法向对称 | 单调 +0.02 位移 |
| `W3_COMPRESSION` | 同上，加载为负 | 单调 −0.02 位移 |
| `W3_SHEAR` | y=0 固定三向；y=1 U2=U3=0，U1=+0.02·ramp | 简单剪切 γ=+0.02 |
| `W3_NONPROP_CYCLE` | x 面 `0.006(1−cos2πt)`；y 面 `0.008 sin2πt`；z=0 对称，z=1 自由 | 单闭合双轴回路；εx 0…+0.012，εy −0.008…+0.008 |

四条路径 t=0 位移均零，终点与解析值一致；把所有约束投影到六个三维刚体模态后的矩阵秩均为6。四份输入独立回读边界规定数4/4/6/5、每面169节点、解析幅值21点（单调ramp为11点），全部通过。

Abaqus/Standard 2024 用预编译离线 Oxford 库 `abaqus/compiled_oracle/standardU.dll` 和 `cpus=1`：四份输入均通过 datacheck，报告1728单元、2197节点、6591模型变量。对拉伸完整求解到 t=1：

- 25 个完成增量、26 个 ODB 接受帧（含初始）、1 次自动切回、0 个错误；Abaqus 报总 CPU 23 s、墙钟 25 s。
- 1728×8 积分点的 S、LE、12 个 SDV 与节点 U/RF 全部有限；加载面位移路径最大误差 `1.42×10^-9`，低坐标对称面误差 `1.39×10^-36`。
- 最终加载面平均 U1=`0.01999999955`，总 RF1=`+162.043`；平均逐点 Mises=`196.09 MPa`，最大=`338.53 MPa`；SDV 最大绝对值=`0.07447`，确认离线晶体塑性产生了滑移响应。

这些只是单条实现烟雾。压缩/剪切/非比例目前只通过 datacheck，不能报告其响应/收敛；拉伸结果不用于网格或 RVE 代表性结论。实测23s比W2线性估算41.472s低，也说明估算只可作排产锚点，后续仍须逐级实测。证据为 `abaqus_w3_solver_summary.json` 和 `tension_smoke_odb_summary.json`，原始 ODB 留在本地忽略目录。

## 3. S02/S03：required-key 原子接受进入 Fortran

W3 新模块 `experiments/polycrystal_w3/state_ledger_contract/ip_state_ledger_w3.f90` 在不改动 W2 原型源码的前提下，使用 W2 `ledger_t` 增加 `ledger_accept_required`。它先对全部必需三元键做只读覆盖检查；任一不存在或 `stage_token` 不是当前活动令牌，立即返回失败，代次、committed、staged、隔离与开放令牌均不变。补齐后可在同一开放尝试重试。最新候选存在但无效不算“缺失”：接受时照常只隔离该键。

Intel `ifort` 使用 `/standard-semantics /Od /traceback /check:all /libs:dll` 同时编译 W2 账本、W3 扩展和测试，编译器/运行返回码均为0，五组实际通过：初始 required accept；缺失键原子失败并可重试；同尝试补齐后两键从旧 committed 提交；旧/非活动令牌不改变状态；无效必需键被隔离而健康键独立提交。证据见 [S03 W3 契约说明](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w3/s03_required_key_contract_zh.md) 与 `state_contract_fortran_smoke.json/.txt`。

这仍不是生产 UMAT 状态机：线性键扫描、重启文件、哈希索引、日志、计时、线程安全、真实 GRU 替换及 S04 数值一致性均保留到 W4–W6/S04–S06。S02 的机制/统计签字仍待 R2/R1。

## 4. R01：锁定与清单

`environment_lock.json` 记录 Python 3.12.10、NumPy2.1.3、SciPy1.14.1、Pandas2.2.3、Matplotlib3.9.2、h5py3.12.1、Torch2.5.1+cu121、requirements_frozen 哈希、Git HEAD及当时脏工作区状态；外部求解器记录为 Abaqus2024/Intel Fortran Classic2021.13.1，不打包任何许可文件。`w3_input_manifest.json` 对 scope、W1/W2/W3 配置、W2基底deck、四份W3输入和生成的路径摘要分配角色并记哈希。`w3_artifact_manifest.json` 是完整W3证据包清单。

私有/公开边界明确：自编 Python/Fortran、配置、ASCII输入和摘要可进入私有仓库及未来脱敏快照；许可 Oxford 源、Abaqus二进制/库、原始ODB与含本地路径日志只在本地。当前根仓库仍为私有研究历史，W3 没有创建公开发布或扫描宣称 release 已就绪。既有两份手稿脏修改不属于多晶扩展产物。

## 5. 复现与最终验证

根目录：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src_polycrystal.build_w3
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -p "test_polycrystal_w3.py" -v
```

`build_w3` 生成四输入/图/清单/环境锁，并调用 ifort 重新编译运行 required-key 契约；不自动重新求解 Abaqus，实算证据由本地原始日志/ODB哈希锚定。W3 自动测试8项；连同 W1 11项、W2 18项共37项回归通过。`w3_artifact_manifest.json` SHA-256 在交付回执中给出。

进入 W4 前需 R2 审阅四条路径边界含义、非比例回路幅值和张力实算仅作烟雾的边界，R1/R2 审阅 S02 接受/隔离口径；R3/R4 继续审阅候选与资源。W4–W6 按计划进行周期边界、其余路径/网格实算和状态机生产化。

