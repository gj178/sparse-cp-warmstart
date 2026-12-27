# W10–W11：证据边界、五学生种子、S06 状态安全与多路径起步

## 1. M07 证据复核

[M07复核包](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w10/m07_evidence_review_packet.json)和 [复核说明](https://github.com/gj178/sparse-cp-warmstart/blob/main/docs/polycrystal_w10/m07_evidence_review_zh.md)已生成。内部复核关闭证据清点，但R2/R3/R4签名保持pending。已明确支持的是W8/W9单轴试点中的精度改善、晶内局部Newton下降和推理开销大部分消除；尚不支持多路径普适性、稳健端到端加速或生产线程/重启安全。FINAL-A001/A002不再作为新的未使用确认RVE。

## 2. D08：五个紧凑GRU32学生种子

五个种子使用同一蒸馏教师集成、train-only归一化、loss、早停验证RVE和110 epoch固定预算。它们都只读D03训练/验证数据，未打开FINAL-A002。

| 学生种子 | 最佳epoch | 验证分量RMSE MPa | 相对seed20261224 |
|---:|---:|---:|---:|
| 20261224 | 108 | 1.01779 | 0 |
| 20261225 | 110 | 1.05227 | +0.03448 |
| 20261226 | 110 | 1.04652 | +0.02873 |
| 20261227 | 110 | 1.04354 | +0.02574 |
| 20261228 | 110 | 1.04603 | +0.02824 |
| **五种子统计** | — | **均值1.04123，样本SD 0.01349** | 范围1.01779–1.05227 |

W9所选的seed20261224恰好是五个中的最小值，单报它把典型学生误差低估约0.023 MPa；这不是作弊证据，但说明W9优化数值带有种子选择乐观性。后续W12–W13多路径再训练和报告必须保留五个种子，学生种子本身仍不是独立RVE重复。四个种子最佳epoch为110，说明固定预算末端仍在轻微改善，未来若要比较容量应使用更长预算或统一收敛判据，不能据当前五个值宣布最优epoch结论。

## 3. S06：索引化状态、固定计数与真实串并行

W9的快速向量依赖模块共享的 `cached_dstran/curkinc/cur_el/cur_ip` 和全局统计量。W10生成并运行了新的 [生产安全派生实现](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w10/s06_generated/online_predict.f)：

- UMAT入口把 `KINC,DSTRAN` 写入 `(noel,npt)` 自己的槽；`online_predict_call` 只读本槽。
- `CP_Dunne` 和 `online_add_iter` 显式接收 `noel,npt`，晶内迭代累加直接写相应IP，不再先写全局 `cur_el/cur_ip`。
- hidden/cache/trial/accepted状态均按 `(noel,npt)` 索引；权重和常数在初始化后只读。移除了跨线程累加的全局cache命中变量。
- commit只累加本接受增量的状态和局部工作量，并输出一行固定格式 `ONLINE_FIXED_FINAL`。不需要逐状态预测CSV。

在calibration RVE上实际Abaqus比较：

| 配置 | 增量/切回/错误 | 全局Newton | 报告CPU s | 报告墙钟 s | 固定计数 |
|---|---|---:|---:|---:|---|
| cpus=1 | 25 / 1 / 0 | 42 | 27 | 31 | accepted states 345,600；工作3,846,334；hits552,960；misses345,600；calls898,560 |
| cpus=2 | 25 / 1 / 0 | 42 | 29 | 19 | 同上，逐项完全一致 |

两者终态应力相对原始捕获最大差均为3.8147e-6 MPa，固定计数与W9非静默局部工作3,846,334完全闭合。cpus=2墙钟相对cpus=1下降约39%，同时CPU增加2 s；这只是状态正确性和并行有效性的功能检查，不是最终生产计时，因为尚未在冻结生产网格上交替重复。它证明当前结构在真实Abaqus两CPU调用和一个自动切回下未出现跨IP污染。

边界：尚未做进程重启恢复、强制异常终止、同IP人为并发及更大线程数/内存压力矩阵，因此S06仍需R2审核，不能宣称生产签署完成。输出中固定计数器比W9静默约增加1 s串行开销，后续E04需单独报告其成本。

## 4. S07：限时内核优化关闭

[S07决策](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w10/s07_timebox_decision.json)为no-go。W9已经覆盖单模型、缓存提前返回和静默输出；W10数据表明剩余CPU约26–27 s，对关闭预测器25–26 s只有约1 s差距，处于Abaqus整数CPU分辨率内。再改float32/量化内核需要重新验数值一致性，预期收益又不足以先证明净加速，因此不在W11继续。只有E04重复生产测量显示推理仍占实质CPU，且优化不破坏冻结容差时才重开。

## 5. D09：首个非拉伸路径

在 `PC-RVE-TRAIN-A-001` 上由同一冻结几何重新渲染 `W5_UNIAXIAL_COMPRESSION`，原始Oxford UMAT完成25增量并捕获345,600接受状态。转换后的 [压缩HDF5](https://github.com/gj178/sparse-cp-warmstart/blob/main/data_polycrystal_w10/multipath/PC-RVE-TRAIN-A-001__W5_UNIAXIAL_COMPRESSION-accepted-v1.h5) 约68.1 MB，全部有限，捕获前一应力对下一接受真值最大差0；压缩目标分量RMS与拉伸量级相当且符号由加载路径确定。见 [捕获摘要](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w10/d09/capture/capture_summary.json)。

这只是D09启动：完成1个训练RVE的压缩路径；剪切、非比例循环、validation/calibration角色、归一化和多路径训练均属于W12–W13。不能用这一个压缩文件宣称跨路径泛化已证明。

## 6. D07：功效与最终样本池缺口

[D07报告](https://github.com/gj178/sparse-cp-warmstart/blob/main/results/polycrystal_w10/d07_power_report.json)保持R3 pending，但给出了下一版设计的硬约束：

- 独立单位仍是整RVE；四个载荷路径是同一RVE内配对固定条件，不是把RVE×路径块当40个独立抽样，更不是把IP、增量或学生种子当样本。
- 同方法五GRU64在calibration/final001的局部工作变化为−19.44%/−19.37%，方向一致；但只有两个独立RVE，不能据此批准最终样本量。紧凑GRU32固定计数给出−17.23%的单校准试点。
- 继续保守采用每个最终织构/路径层至少10个独立RVE的规划目标，主要作用是容忍有限试点低估方差。CPU工程终点目前点估计为+1 s且只有一次配对，不能按正效应做功效；最终必须报告配对区间，区间不排除零就写近平价/边界。
- M06预留10个A-uniform final中A001/A002已打开，剩8个，若目标10还缺2个。须在看结果前注册/R3签署至少两个新A-uniform种子；不得回收A001/A002。B弱立方织构未进入训练和确认范围，除非另立范围与功效。

## 7. W10–W11完成边界

完成：M07内部复核、D08五学生、S06串并行/切回/固定计数原型、S07 no-go、D09首个压缩捕获、D07试点功效与缺口。

W12优先事项：完成剪切/非比例及所需角色数据，重新拟合仅train多路径归一化；R3决定新增2个final RVE种子；把S06缺口（重启/失败注入）和W13五学生多路径训练前置。目前没有新的端到端加速主张。
