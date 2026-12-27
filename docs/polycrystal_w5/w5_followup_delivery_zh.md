# W5 补强实施：patch、单轴宏应力、局部迭代日志、门槛提案与独立 RVE

**状态：** 上次审查指出的四项均已落到可执行输入、真实 Abaqus 运行和机器可读证据；R2/R3 的人工签字仍不能由程序替代。

## 1. 均匀弹性周期 patch test：通过

30粒几何全部使用立方取向 `(0,0,0)`，施加小变形 `Hxx=1e-5,Hxy=2e-5`。解析 `S11/S22/S33/S12=1.700/1.240/1.240/1.500 MPa`、Mises `2.638484 MPa`；实测均值 `1.70001495/1.23996305/1.23999071/1.49998784 MPa`、Mises `2.63847031 MPa`，最大分量差 `3.69e-5 MPa`，积分点最大空间偏差 `1.65e-11 MPa`，SDV≈`1e-38`。周期宏位移误差`5.05e-13`、方程残差`1.36e-12`。配置、证据见 [patch与单轴说明](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w5/patch_and_uniaxial_macro_stress_zh.md)。

## 2. 单轴宏应力：侧向正应力与剪应力均已释放

只规定轴向 `Hxx=±0.02t` 及三个正则化剪切参考；`Y1=Hxy,Y2=Hyy,Z1=Hxz,Z2=Hyz,Z3=Hzz` 留作零外载宏未知量。拉伸/压缩均完整25增量、1切回、0错误，26帧有限：

- 拉伸解出 `Hyy=-.0081725,Hzz=-.0111167,Hxy=-.0014747,Hxz=+.0011717,Hyz=+.0050754`；轴向平均S11=`+168.741 MPa`，五个横向/剪切平均应力绝对值均≤`.01 MPa`，五个自由宏反力严格为0。
- 压缩解出 `Hyy=+.0085723,Hzz=+.0113382,Hxy=+.0015232,Hxz=-.0011689,Hyz=-.0053936`；轴向S11=`-170.098 MPa`，其余平均分量≤`.01 MPa`，自由宏反力为0。

这修正了W45固定0.3横向收缩导致约1GPa人工静水应力的问题。它仍是单个粗RVE的实现结果，不是材料标定或最终协议。

## 3. 真实 UMAT 局部 Newton 日志已接入

项目自有 `w5_iter_logger.inc` 通过构建脚本挂到本地ignored的派生UMAT，在原有三处innerloop计数出口记录，不改本构方程。对单轴拉伸实际编译并运行：

- 857,088条call记录，`call_id`连续唯一，覆盖25增量、13,824个唯一element/IP键，每键62次调用；总计 **4,383,306** 次局部Newton迭代，843,264次正迭代调用，13,824次零迭代弹性调用，单call最大15。
- 派生运行整个26帧的应力、SDV、宏位移、反力历史与离线无日志运行逐位相同；日志CSV原始哈希由摘要锁定，并保存4.48MB确定性gzip与每增量/每键聚合。
- 日志开启CPU42s/墙钟45s，离线对照24s/27s，说明每call flush有成本；不是性能基准。`pnewdt`原值未提供接受/拒绝标签，因此总迭代是到接受为止包含试验调用的总尝试工作量。门控激活/每call计时尚未实现。

详见 [局部迭代日志说明](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w5/local_iteration_logging_zh.md)、`w5_iter_log_summary.json`。

## 4. R2 可执行门槛提案与独立 RVE/晶粒数扫描

[门槛提案及扫描说明](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w5/convergence_gate_and_rve_sweep_zh.md)：8个阈值是可执行配置，但明确标记“看过W45数据后拟定、R2待签”，官方结果保持pending。若原样签认，medium通过8项，coarse失败5项。

新增三次完整运行（60粒、100粒、独立30粒）加原30粒参考：全部25增量、1切回、0错误。嵌套30/60/100的最终轴向反力仅变约0.25%、平均Mises约0.88%；但独立30粒的最终反力−0.619%、平均Mises−6.095%、平均SDV−5.344%、最大SDV+12.212%。独立实现间差异已大于本次粒数扫描均值差异，说明W6必须以多个独立RVE为统计单位，不能凭单RVE三级结果宣布代表性或把事后阈值当正式通过。

## 5. 复现/证据与剩余

构建输入与manifest：`python -m src_polycrystal.build_w5`；patch/单轴/扫描用Abaqus离线库运行，patch解析、日志与扫描由 `analyze_w5_patch.py`、`analyze_w5_iter_log.py`、`analyze_w5_sweep.py`量化。W5 [manifest](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w5/w5_artifact_manifest.json) 固定输入、脚本、紧凑日志和摘要；原始ODB与41MB明文CSV留在本地ignored区。

仍需人工/后续：R2签署或修改门槛；R3设计多RVE重复数；把logger关联Abaqus接受/拒绝事件令牌并加入activation/计时；生产Fortran账本接入真实预测器；对最终单轴宏应力协议再做多网格/多RVE验证。

