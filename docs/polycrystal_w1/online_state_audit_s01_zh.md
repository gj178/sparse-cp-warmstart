# S01：在线 Fortran 容量、隐状态与线程安全审计

**审计编号：** `polycrystal_s01_source_audit_v1`  
**范围：** 当前仓库磁盘上的五份自编 `online_predict` 模块，以及 `experiments/corrected_online_v2/` 中获许可使用的 Oxford/Abaqus 接口与核心状态实现。只读审计，没有修改第三方源码。  
**证据：** 逐变量结果在 `results/polycrystal_w1/online_state_audit.json`，扁平风险表在 `results/polycrystal_w1/online_state_risk_register.csv`。字节数是编译器对齐前的载荷，`real(8)=8`、`integer/logical=4`，不含堆管理、栈临时量和编译器的结构填充。

## 1. 结论先行

W1 的 30 晶粒、`10×10×10` 全积分 C3D8 网格为 1000 单元、8000 个积分点。它恰好达到全部自编预测器的编译期上限 `ce=1000, ci=8`，没有余量；任一方格加密到 `12×12×12=1728` 个单元，预测器就已越界。更严重的是，越界目前不是显式失败：预测函数静默返回，而迭代计数函数会把越界点的局部迭代加到上一个合法积分点上。所有隐状态和当前调用上下文又都是无锁的模块 `SAVE` 变量，因此当前代码不能用于多晶生产或并行结论。

Oxford 主体物理状态与自编预测器不同：主体状态数组均为按实际 `(numel,numpt)` 分配的 allocatable 数组，没有写死 1000/8；但其初始化会先固定保留 `ip_count(10,000,000,27)`，约 **1.08 GB**，且 `maxnmaterial=12` 是原生材料编号上限，绝不能把 30 个晶粒分别编号成原生材料 1–30。

## 2. 自编预测器的固定容量与载荷

| 审计模块 | `(nm,ce,ci,nh,nin)` | 模块级 SAVE 载荷 | 其中 GRU `hcommit+htrial` | 其他按单元/IP索引的状态 |
|---|---:|---:|---:|---:|
| `corrected_online_v2/online_predict.f` | `(1,1000,8,64,30)` | 9,016,760 B = 8.599 MiB | 8,192,000 B | 672,000 B |
| `online_consistent_v3/online_model/online_predict.f` | `(1,1000,8,64,30)` | 9,016,760 B = 8.599 MiB | 8,192,000 B | 672,000 B |
| `online_consistent_v3/online_gated_model/online_predict.f` | `(1,1000,8,64,30)` | 9,816,760 B = 9.362 MiB | 8,192,000 B | 1,472,000 B |
| `sparse_residual_2026/sparse_model/online_predict.f` | `(nm无,1000,8,24,30)` | 1,768,100 B = 1.686 MiB | 0（无 GRU） | 1,760,000 B |
| `sparse_residual_2026/profile_model/online_predict.f` | `(nm无,1000,8,24,30)` | 2,024,100 B = 1.930 MiB | 0（无 GRU） | 2,016,000 B |

五份模块的第 5 行或第 13 行均把 `ce=1000, ci=8` 写成 `integer, parameter`。两个 GRU 族当前 `nh=64, nm=1`，各有一份已提交隐状态 `hcommit(nh,ce,ci,nm)` 和一份候选 `htrial(...)`；每个 double 各占 `64×1000×8×8 = 4,096,000 B`，合计 7.8125 MiB。门控 GRU 另有 `lastdst/trialdst(ce,ci,6)` 等逐点状态。稀疏 MLP 虽然不递推 GRU 隐状态，仍保存上次/尝试应变增量、逐点门控与计时量；这不是“没有状态”的实现。

内存不是主要瓶颈：规模增长按积分点数线性上升，且必须同时计入其他逐点数组。若仅保留当前两套 64 维 GRU 工作向量，`hcommit+htrial` 的净增量为每积分点 1024 B：

| 单元数 × 每单元 IP | 总积分点 | GRU 两套隐状态 |
|---:|---:|---:|
| 1000 × 8 | 8,000 | 8,192,000 B = 7.8125 MiB |
| 1728 × 8 | 13,824 | 14,155,776 B = 13.5 MiB |
| 4096 × 8 | 32,768 | 33,554,432 B = 32 MiB |
| 8000 × 8 | 64,000 | 65,536,000 B = 62.5 MiB |

这些数字只用于容量预算，不代表已经通过内存压力测试。W1 未运行 1000 单元 Abaqus 力学计算，也不以本表代替 S06。

## 3. 逐项风险与改造点

**S01-R01/R02｜编译期单元和 IP 上限。** 所有模块在 `online_predict_call` 开头以 `noel>ce .or. npt>ci` 判断，提交循环仅扫描 `do i=1,ce; do j=1,ci`。`C3D8` 全积分恰为 8 IP。影响是精化候选直接落到预测器之外，任何其他单元类型或减缩积分也不能直接复用。改造应在 S03 从网格/调用登记推导维度，并用真实活动键分配稀疏槽位。

**S01-R03｜静默越界并把迭代记到错误 IP。** 证据为 `corrected_online_v2/online_predict.f:131-132,207`，v3 普通模型 `:126-127,200`，v3 门控模型 `:129-130,219`，稀疏模型 `:182-184,296-299`，带计时的稀疏模型 `:185-188,314-317`。调用入口在越界时先返回，`cur_el/cur_ip` 保持上一个合法点；随后 `online_add_iter(it)` 只检查 `omode`，直接做 `iteracc(cur_el,cur_ip)=...+it`。结果是一个点的 Newton 次数污染另一个点，而越界点自身没有预测、激活或日志。S03 必须显式拒绝或计入独立 overflow 计数，不能继续用全局“最近一次调用”游标。

**S01-R04｜共享 `SAVE` 状态不具备线程安全证据。** `omode, curkinc, cur_el, cur_ip, cached_dstran` 以及权重、归一化、隐状态、候选状态、门控、迭代累计均为模块 `SAVE`。`set_call_context` 写当前上下文，`online_predict_call` 和 `online_add_iter` 再读它；线程切换可在三步之间覆盖上下文。对 5 个预测器和 5 个核心 Oxford 源文件的扫描没有得到任何 OpenMP 指令、`threadprivate`、OpenMP runtime 调用或锁结构。因此只能下结论“未实现同步，线程安全性未成立”，不能因当前串行运行曾成功就推定安全。S03/S06 需要每线程/每状态显式上下文、串行或事务式提交，再用强制竞争测试证明。

**S01-R05｜尝试/提交缺少事务代次。** GRU 预测读 `hcommit`、写 `htrial`；增量结束的 `UEXTERNALDB(LOP=2)` 调用 `online_commit`，把每个 `tvalid=.true.` 点的 `htrial` 复制到 `hcommit`，随后清除标志。普通拒绝步不调用提交，所以不会直接覆盖 `hcommit`；但 `tvalid` 没有保存 KINC/KSTEP 或尝试代次，提交也不验证它是否来自最终接受的那一轮。若某点在失败尝试中被标记却在接受步未被刷新，现有代码没有机制阻止旧候选被提交。稀疏模块的 `lastdst/trialdst` 采用同一模式。源码没有显式 rollback/reset API；新进程/重启在 `online_init` 把循环状态清零，没有从 Abaqus restart 恢复隐状态。S02 应把接受、拒绝、切回、作业重启和重置画成状态机，再决定 fail-closed 或持久化策略。

**S01-R06｜Oxford 启动时固定保留约 1.08 GB。** `userinputs.f:219` 为 `maxnumel=10000000`，`:223` 为 `maxnumpt=27`，`initializations.f:70` 执行 `allocate(ip_count(maxnumel,maxnumpt))`。整数载荷为 `10,000,000×27×4=1,080,000,000 B=1029.968 MiB`，与网格实有 1000 单元无关。之后 Oxford 才由 `NOEL/NPT` 探测实际最大编号并分配主体字段，例如 `initializations.f:951-1166` 的 `Euler/featureid/materialid/ip_init/.../statev_*`。所以不能笼统说 Oxford 主体只支持 1000/8；真正的自编硬限制在预测器，Oxford 的早期固定成本在启动表。是否在 S03 改供应方表属于后续实现决策，W1 保持获许可代码不变。

**S01-R07｜原生材料编号只允许 1–12，晶粒号另有字段。** `userinputs.f:136 maxnmaterial=12` 用作许多属性表的首维；`OXFORD-UMAT.f:499` 取 `matid=int(PROPS(5))`，`initializations.f:345-351` 将 `PROPS(5)` 存为 `materialid`、`PROPS(4)` 存为 `featureid`。30 个晶粒继续每粒一个 Abaqus 材料名，是为了让各粒获得不同 Euler 角，但每个材料的第五常数仍为 `11.0`，第四常数为 1…30。W1 导出器已按此实现并由独立读回测试检查；若错误地把第五常数写成晶粒号，13 以后即越过原生材料表。

**S01-R08｜状态提交与日志 I/O 绑定。** 非 silent 的 `online_commit` 在逐点复制隐状态的同一循环里执行格式化写文件；silent 仍扫描整个 `ce×ci` 矩形。带计时的稀疏版本还常驻微秒数组。S05 应把状态提交和可选缓冲日志拆开，并证明 silent/log 两版物理预测一致后才做正式计时。

## 4. 其他已核对的上游边界

| 常量/位置 | 值 | 含义 |
|---|---:|---|
| `userinputs.f:136 maxnmaterial` | 12 | 原生材料属性表编号上限，不是晶粒数上限 |
| `userinputs.f:209 maxnslip` | 12 | 固定滑移/位错数组容量，恰覆盖 FCC 12 滑移系 |
| `userinputs.f:215 maxnloop` | 3 | 辐照缺陷环参数；本研究关闭辐照 |
| `userinputs.f:219 maxnumel` | 10,000,000 | 仅用于启动 `ip_count` 表首维 |
| `userinputs.f:223 maxnumpt` | 27 | 启动表次维；覆盖 C3D8 的 8 IP，但不构成自编预测器容量 |

本报告完成的是 S01 的源码风险识别、定量内存底账和改造边界，不实现 S02 状态机或 S03 动态索引。风险关闭需要独立力学/软件审阅以及后续线程、拒绝步、重启与内存测试；不能把“已列完限制”写成“已修复”。

