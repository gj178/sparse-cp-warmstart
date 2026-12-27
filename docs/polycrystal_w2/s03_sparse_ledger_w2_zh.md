# S03/W2：动态稀疏 element/IP 状态账本原型

**状态：** W2 最小原型已由 Intel Fortran 实际编译并运行通过；S03 持续到 W6，本文件只声明动态键控账本核心的烟雾证据，不声明生产 UMAT 接入、任意积分点全功能或线程安全已经完成。源码为 `experiments/polycrystal_w2/state_ledger/ip_state_ledger.f90` 与 `test_state_ledger.f90`，输出为 `results/polycrystal_w2/state_map_fortran_smoke.json` 和 `.txt`。

## 1. 原型实现

`ledger_t` 不按 `(1000,8)` 开矩形数组，而是按首次出现的三元键 `(trajectory, element, ip)` 建立一个槽位。初始容量只是提示，槽位满时容量翻倍并对键、已提交载荷、候选载荷、修订号、令牌和状态标志一起重分配。键编号可跳跃：测试直接使用元素 2 与 1001、积分点 1/8/17，初始容量只给 1，接受四个唯一键后实际容量为 4。

每个键保存：

- 不可变语义下的 `committed(:,slot)`、是否有已提交值、接受时的全局代次与令牌；
- 独立 `staged(:,slot)`、产生它的 `stage_token`、该令牌内修订号、有效/无效状态；
- `quarantined(slot)` 隔离标志。

`ledger_stage_add(token, trajectory, element, ip, delta)` 是用于验证生命周期的合成状态更新：它把候选写成“旧已提交载荷 + delta”，第一次调用则从零开始。它不冒充 GRU；目的只是给每个键可区分的数值，以检出串写。真实预测器以后只需把同一接口的合成增量换成网络输出。

## 2. 已实现的转换

| 操作 | 原型行为 |
|---|---|
| `ledger_begin_attempt` | 只允许一个开放令牌；令牌号单调增加，重置后也不回头复用 |
| `ledger_stage_add` | 校验活动令牌与隐藏维数；只读 committed，写 staged；同键同令牌 revision 加一并替换旧候选 |
| `ledger_stage_invalid` | 把该令牌该键最新修订改成无效，丢弃较早有效候选；绝不写 committed |
| `ledger_abandon_attempt` | 按令牌清空全部 staged；committed 与代次不变；旧令牌随后不可调用 |
| `ledger_accept_attempt` | 最新有效候选复制到 committed 并写新代次；最新无效候选只隔离该键；健康键照常提交 |
| 非有限检查 | `ieee_is_finite` 在写入前检查整个候选增量；NaN/Inf 作为无效修订并返回原因码 |
| `ledger_reset_key` | 清空该键 committed、staged、隔离与代次；其他键不变 |
| `ledger_reset_all` | 清空所有键、历史和开放令牌，接受代次回零；下一令牌继续增加 |

有效载荷在进入账本前经过有限性检查；无效载荷不保留数值。隔离键的旧 committed 仅保留给取证，`ledger_get_state` 返回 `valid=false, quarantined=true`，`ledger_stage_add` 返回 `reason_quarantined`，直到显式单键重置。

## 3. 实际编译与运行证据

W2 在 Windows x64、Intel oneAPI 环境下使用 Fortran Classic `ifort`，以 `/standard-semantics /Od /traceback /check:all /libs:dll` 编译两个 `.f90`；编译器返回码 0，运行返回码 0。`/libs:dll` 是本机 oneAPI/Windows 运行库的链接配置，不影响测试语义。运行输出五组通过：

1. `sparse_growth_keys=4 capacity=4 committed=0`：两个不连续元素、每元素两个不同 IP，四键完全隔离；接受前候选不可见，接受后各自投影到正确载荷。
2. 同键同令牌两次调用都从旧 committed 计算；第二次修订替换第一次，接受后得到基于旧 committed 的新值，而不是把第一次候选当输入。
3. 两个键的候选随拒步/切回全部丢弃，旧 committed 不动；新令牌重新从旧 committed 增加；revision 从 1 重新计。
4. 先有效后无效覆盖旧候选；接受时只隔离该键，另一键提交并进入新代次；隔离键继续调用被拒，NaN 增量被拒，显式重置后从零恢复。
5. 全局重置清除开放令牌与全部历史；尝试用旧令牌放弃/调用失败；新令牌号仍更大，接受代次从 1 重新起算。

这些测试是带边界检查的 Debug 型烟雾测试，不测速度、峰值内存、百万键规模或并发，也不把测试通过解释为性能结果。

## 4. 与完整 S02/W6 目标之间的差距

W2 原型故意限定范围，尚未等价于完整生产实现：

- 当前查找为活动槽位的线性扫描，适合 4 键语义验证；生产规模需哈希/有序稀疏索引并测复杂度。
- 只实现核心令牌、暂存、提交、放弃、隔离、重置；完整 `required_keys` 覆盖检查与事务回滚目前由 Python 参考状态机定义和验证，Fortran 版本尚未接入。
- 尚未持久化重启快照、模型指纹、每键逐调用日志或计时；这些进入后续 S03/S05。
- 账本使用模块外显式 `ledger_t`，没有模块全局 `SAVE` 或“最近调用”游标；但这只是去除一类共享状态，未提供并发锁或每线程实例，不能声称线程安全。
- 没有接入 Oxford UMAT，没有替换 `hcommit/htrial`，没有实现 GRU、门控或稀疏 MLP 的数值一致性；S04 的五类对照仍待后续。
- `committed` 更新在单线程循环内完成，失败检查在循环前已完成；生产版本还需处理分配失败和异常中止的 fail-closed 行为。

因此 W2 的退出证据是“独立 Fortran 账本可编译、动态增长正确、四键隔离与主要生命周期语义通过”；不是“S03 已可用于多晶 Abaqus”。后续 W3–W6 应把 Python 契约逐条映射到 Fortran，扩展所需键覆盖和重启，再接入一个不改变物理结果的影子预测器。

