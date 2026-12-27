# S03/W3：Fortran 所需键覆盖与原子接受契约

**状态：** W3 在 W2 自编稀疏账本上增加 `required_keys` 事务前置条件，并由 Intel Fortran 实际编译运行通过。W2 原型源码保持不变，W3 新模块是 `experiments/polycrystal_w3/state_ledger_contract/ip_state_ledger_w3.f90`，测试为同目录 `test_state_ledger_w3.f90`。证据为 `results/polycrystal_w3/state_contract_fortran_smoke.json/.txt`。

## 1. 新增语义

W2 Fortran 账本已能动态增长、隔离键、按令牌提交/放弃和重置，但 `ledger_accept_attempt` 会直接提交当前已有候选，没有检查“所有必须逐增量推进的键是否都在本次令牌留下了候选”。S02 参考状态机规定缺失任一 `required_keys` 时整个接受操作必须原子失败且可补齐后重试；W3 把这一条接到 Fortran。

`ledger_accept_required(ledger, token, required_trajectory, required_element, required_ip, ok, n_committed, n_quarantined)` 先做只读覆盖检查：

1. 活动令牌必须等于传入 token，且三个必需键数组长度相同；
2. 对每个要求的三元键查找槽位，槽位必须存在且 `stage_token(slot)==token`；
3. 任一要求不满足直接返回 `ok=false`、提交数/隔离数 0；此时 `accepted_generation`、committed、staged、隔离集合和开放令牌均未修改；
4. 全部覆盖后调用已验证的 W2 `ledger_accept_attempt`，有效最新候选发布、无效最新候选隔离、健康键提交。

“已覆盖”只要求本次令牌有 staged 记录，不要求记录一定有效：最新无效候选仍表示该键已经尝试且被观察到，接受时按 S02 规则隔离该键，而不是当作缺失键回滚整个接受。这个区别由专门测试锁定。

模块复用 W2 的 `ledger_t` 和公开子例程，不复制或改写供应商代码。W3 新模块只增加事务前置条件，不改变普通 `ledger_accept_attempt` 的行为，因此 W2 五组回归仍成立。

## 2. W3 实际编译与运行

使用 Intel Fortran Classic `ifort`，参数 `/standard-semantics /Od /traceback /check:all /libs:dll`，同时编译 W2 账本模块、W3 扩展和 W3 测试。编译器返回码与运行返回码均为 0，输出：

```text
PASS required_keys_initial_accept_and_generation=1
PASS missing_required_key_is_atomic_and_retryable
PASS completed_required_keys_accept_in_same_attempt
PASS wrong_or_closed_required_accept_does_not_mutate
PASS required_key_present_but_invalid_is_quarantined_atomically
ALL_W3_TESTS_PASSED case_groups=5
```

测试先提交两个不在连续编号上的键 `(traj=9,elem=12,ip=1/2)`。下一令牌只 stage 键 A，要求 A+B 时接受失败，代次仍为 1、旧 committed 不变、开放令牌仍为 2、A 的 staged 修订仍在；在同一开放尝试补 stage B 后重试成功，两键都从旧 committed 计算并进入代次 2。旧令牌和非活动令牌均失败且不改变状态。最后一组让必需键 A 先有效后无效、B 健康，覆盖检查通过，接受后代次增到 3，A 隔离且旧值只留取证，B 独立提交。

## 3. 仍未完成的 S03/S02 生产项

W3 证据是真实 Fortran 契约扩展，不是完整生产实现：

- 槽位仍是活动键线性查找，没有 W4–W6 的哈希/有序索引和规模压力测试。
- 尚无重启快照的 Fortran 序列化/恢复；该语义目前只在 Python 参考机验证。生产接入需同时持久化 committed、Epoch、隔离集合、模型指纹与单调令牌，并拒绝损坏/错模型快照。
- 没有逐调用日志、激活/计时、线程实例或锁；`ledger_t` 仍是显式对象，不能声称并发安全。
- 没有接入 Oxford UMAT 或真实 GRU，未把 W2/W3 合成 `delta` 替换为网络隐状态，也未做数值一致性。
- 没有在百万键、任意错误恢复/分配失败或最大网格上做内存/性能测试。

W3 的进度是“完整所需键前置条件已进入可编译 Fortran 并有原子性证据”；W4–W6 继续索引、持久化、UMAT 影子接入与 S04–S06。

