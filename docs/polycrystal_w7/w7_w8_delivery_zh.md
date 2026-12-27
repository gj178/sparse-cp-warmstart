# W7–W8：真实多晶 live 捕获、零样本评价与在线一致性审计

## 1. D01 开发 RVE 捕获

仅在本地 ignored 派生捕获副本中把 `online_capture.f` 的 `cap_el` 从1000扩大到2000；原源码未改。对 `W5_UNIAXIAL_TENSION` 的30粒、1728单元开发RVE运行Abaqus捕获，25完成增量、1切回、0错误、t=1，CPU36s/墙钟40s。共345,600行=25×1728×8，每行70列精确实时输入。原始CSV574MB留本地ignored，哈希在摘要。

转换后的 [HDF5](https://github.com/gj178/sparse-cp-warmstart/blob/main/data_polycrystal_w7/development/DEV-R0-UNIAXIAL-accepted-v1.h5) 68MB，trajectory ID `DEV-R0-UNIAXIAL` 固定为development角色。数据集：

- `input_raw [25,1728,8,30]`：演化晶格坐标下前一收敛应力6、Hencky工程应变6、真实DSTRAN6、有符号SDV12；
- `target_raw [25,1728,8,6]`：同一演化晶格坐标下接受的全局应力增量6；
- `G [25,1728,8,3,3]` 与 `truth_stress_global [26,1728,8,6]`。

捕获的前一应力与下一接受真值最大误差为0，字段全有限。域比较对单胞训练归一化器：最大标准化均值偏移为前一应力2的0.468个训练尺度，随后为应力1的0.373、应力3的0.269；多个多晶特征标准差只有单胞训练尺度的0.23–0.88。域差异温和但真实存在。详见 [捕获摘要](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w7/d01_capture_summary.json) 与 `w7_poly_capture.py`。

## 2. D02 冻结GRU零样本评价

五个在单胞数据上训练的 cubic GRU v3种子（20261224…28）不改权重、不校校准，直接在开发RVE的13,824条 element/IP序列×25增量上逐序列从零隐状态推理。PyTorch GPU只用于评价。结果：

| 模型 | 分量RMSE MPa | 增量Mises误差RMS MPa | 最大分量误差 MPa |
|---|---:|---:|---:|
| seed20261224 | 1.803 | 6.387 | 19.62 |
| seed20261225 | 1.747 | 6.241 | 16.67 |
| seed20261226 | 1.713 | 6.059 | 16.92 |
| seed20261227 | 1.807 | 6.274 | 16.70 |
| seed20261228 | 1.679 | 5.964 | 16.45 |
| 五模型均值 | 1.632 | 5.810 | 16.52 |
| 持久零增量 | 4.839 | 13.762 | 47.05 |

冻结模型均显著优于“应力增量为零”的持久基线，集成降低单模型离散；这是单开发RVE上的零样本精度描述，不是热启动迭代/加速收益，也未用poly数据调参。门控gain阈值/事件稀疏MLP尚未在该数据上完成协议化零样本评价，D02只完成五GRU子集。

## 3. S04 PyTorch–Fortran–Abaqus 在线一致性：逐层定位后通过

首次对照发现最大分量差0.8025 MPa、RMSE0.08117 MPa，相关0.99987，未过预设1e-4 MPa门槛。没有直接放宽容差：在ignored派生在线预测器中记录首call实际归一化输入 `x`，与Python转换器逐通道比较，发现只有Hencky应变通道约2倍。根因是 `w7_poly_capture.py::hessian` 少了Fortran在线预测器使用的 `0.5` 因子；Fortran准确定义为 `0.5 log(F F^T)`，不是模型权重、旋转或浮点归约错误。

修复该诊断预处理并重新转换HDF5、重跑五模型零样本评价和S04后，同一Abaqus record日志与CPU PyTorch逐点对照：

- 345,600行、2,073,600分量全部有限，Pearson相关0.9999999999987；
- 最大分量绝对差6.7089e-5 MPa，RMSE7.9692e-6 MPa，MAE5.9581e-6 MPa；
- 最大差低于预设1e-4 MPa约33%，`passes_1e_minus_4_MPa=true`。

这验证了同一冻结权重在Abaqus编译Fortran online record输出与CPU PyTorch replay之间的数值一致性，是部署新权重的必要检查，不是预测精度、Newton迭代数或墙钟速度收益。证据 [S04 parity](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w7/s04_online_parity.json)，压缩Fortran日志 `fortran_zeroshot_record.csv.gz`；旧失败结果被本次严格复验替代，修复与验收已写入自动测试。

## 4. W7–W8 完成边界

W7完成D01开发捕获、D02五GRU零样本评价和S04严格对照；S04最终通过。W8另见 [D03–D06交付](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w8/w8_d03_d06_delivery_zh.md)，明确区分已完成实验与仍待R2/R3评审范围。S06线程安全、拒绝/重启压力不因record或hybrid成功而自动关闭。

W7 [manifest](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w7/w7_artifact_manifest.json)固定HDF5、五模型哈希、预测/指标与压缩日志。原始574MB捕获与54MB Fortran明文CSV在本地忽略区，HDF5/紧凑gzip是复核入口。

