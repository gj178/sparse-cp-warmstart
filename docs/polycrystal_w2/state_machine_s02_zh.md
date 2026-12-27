# S02：UMAT 预测状态生命周期与提交语义

**状态：** W2 可执行参考语义已完成并通过自动测试；S02 排期延续到 W3，仍需 R2 力学审阅确认后签字。机器可读实现为 `src_polycrystal/state_machine.py`，12 项测试为 `tests/test_polycrystal_w2_state_machine.py`，一条带事件的综合轨迹为 `results/polycrystal_w2/state_machine_walkthrough.json`。

## 1. 为什么需要显式令牌

UMAT 在 Abaqus 一个增量的一次平衡迭代中会被调用多次，同一积分点可能在全局 Newton 过程中重复装配；失败迭代或不收敛的尝试会切回时间步，随后用新步长重算；作业还可能从中断处重启。旧实现用 `tvalid(noel,npt)`、`hcommit/htrial` 和“最近一次调用”的全局 `cur_el/cur_ip` 表示这些事件，无法证明一次接受对应的到底是哪次尝试，也把越界点的迭代记到了错误的 IP。

S02 把三件事分开：

1. **物理尝试令牌 `attempt_token`**：每次可能被接受或拒绝的增量尝试只有一个单调递增、永不复用的正整数令牌。全局迭代、失败平衡更新和切回重算都发生在同一个尚未接受的尝试内；切回后重试必须开新令牌，不能复用旧令牌。
2. **不可变已提交载荷 `committed[key].payload`**：只有增量接受事件能发布它。调用、全局迭代、拒步和切回都只读它或写独立的候选区。
3. **带修订号的候选 `staged[token][key]`**：记录当前尝试中该键最近一次调用的有效或无效结果。同一键同一令牌的第二次调用增加 `revision` 并替换候选，绝不以较早候选作为第二次调用的输入。

键是三元组 `(trajectory_id, element_id, integration_point_id)`，三个分量都不要求连续或从 1 开始；容量来自实际活动键集合，不再有 `ce=1000, ci=8` 矩形数组。`trajectory_id` 可以是作业/载荷路径/模型的不可混淆标识。

## 2. 宏观状态机

每个轨迹同一时刻最多有一个开放尝试；并发 UMAT 调用必须由集成层串行送入同一逻辑事件流，或先绑定到独立的每线程上下文再按令牌顺序归并。参考实现用可重入锁保护事件边界，这不等于 Fortran 已经线程安全。

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> OPEN: begin_attempt(step,kinc) -> token T
    OPEN --> OPEN: evaluate(T,key) / 写 staged[T,key] revision++
    OPEN --> OPEN: accept 缺少 required_keys / 抛错且不改变任何状态
    OPEN --> IDLE: abandon_attempt(T,reason) / 丢弃 T 全部候选，committed 不变
    OPEN --> IDLE: accept_attempt(T) / 有效候选原子发布，无效键隔离
    IDLE --> IDLE: reset_key(key) / 删除该键历史
    OPEN --> OPEN: reset_key(key) / 删除该键历史并撤销其当前候选，令牌仍开放
    OPEN --> IDLE: reset_all(reason) / 清除全部，旧 T 永久失效
    IDLE --> IDLE: reset_all(reason)
```

`accept_attempt` 先检查所有 `required_keys` 都有本次令牌的候选；只要缺一个就抛 `MissingPredictionError`，全局接受代次、已提交区和候选区全部保持原样，允许调用方补齐后在同一开放尝试重试。检查通过后先增加一次全局 `accepted_generation`，再遍历候选：

- 最新候选有效：把候选载荷复制到该键的 `committed`，记录 `Epoch(step, increment, attempt_token, accepted_generation)`。
- 最新候选无效：不发布无效载荷，把该键放入隔离集合。旧 `committed` 仅保留作取证/重启审计，任何正常读取继续预测都被拒绝。
- 键未在本次尝试出现且不在 `required_keys`：保持原已提交态。对需要逐接受增量递推的全网格 GRU，集成层必须把全部活动键列入 `required_keys`；对无递推的稀疏 MLP 不要求未调用键。

接受或放弃一次后令牌进入封闭集。重复接受、迟到调用、放弃后再用旧令牌均抛 `InvalidTransitionError`，不改变载荷或代次。

## 3. 每个键的状态与事件

```mermaid
stateDiagram-v2
    state "未提交：下一次从 initial_payload 起算" as UNSEEN
    state "READY：有有效 committed" as READY
    state "本次 token 的有效候选" as VALID
    state "本次 token 的无效候选" as INVALID
    state "QUARANTINED：拒绝继续预测" as Q
    [*] --> UNSEEN
    UNSEEN --> VALID: evaluate 有效
    UNSEEN --> INVALID: evaluate 异常/非有限
    READY --> VALID: evaluate 有效，仅读旧 committed
    READY --> INVALID: evaluate 异常/非有限
    VALID --> VALID: 同 token 再次有效，revision+1 并替换
    VALID --> INVALID: 同 token 后续调用无效，revision+1 并替换
    INVALID --> VALID: 同 token 后续调用重新有效，revision+1 并替换
    VALID --> READY: accept
    INVALID --> Q: accept
    Q --> UNSEEN: reset_key 显式重置
    READY --> UNSEEN: reset_key
    VALID --> UNSEEN: reset_key（撤销开放候选）
```

`evaluate(token,key,compute)` 把旧的已提交载荷（若无则为 `initial_payload`，GRU 通常为零向量）传给纯函数 `compute`。返回长度必须等于隐藏维数且全部有限。回调抛错、长度不符、NaN 或 Inf 都记成该令牌该键的最新无效修订，并返回 `EvaluationReceipt(valid=False, reason=...)`；调用方本轮使用经典初值或持久初值继续物理求解。若同一尝试较早一次调用有效而较晚一次调用失败，较早候选已经被替换，不会被提交。`stage_invalid` 用于模型外部门控/数值检查已判定无有效载荷的情形。

**门控与递推的口径。** GRU 只要在一个最终被接受的增量里完成了有效前向，就提交其下一隐状态，即使本次预测因风险门控未被采用为应力初值；这是递推模型对已接受应变历史的观测更新。若集成层在调用网络之前就合法跳过了整个网络（例如事件稀疏 MLP 的闭门），则没有隐藏载荷需要推进，不产生一个伪造的候选。一个键一旦隔离，必须先显式 `reset_key`，不能把后续有效输出悄悄接到旧历史。

## 4. 接受、拒绝、切回、重启和重置

| 事件 | 预测器候选 | 已提交隐藏态 | 迭代/激活计数 |
|---|---|---|---|
| 同一尝试重复 UMAT 调用 | 从旧 committed 重算并替换最新修订 | 不变 | 每次调用单独计入该令牌/键，不记到别的键 |
| 全局平衡迭代未收敛或尝试被拒绝 | 仍在 staged，不发布 | 不变 | 随尝试保留，不进入已接受隐藏历史 |
| Abaqus 切回后用较小增量重试 | `abandon_attempt(old, cutback)` 丢弃旧令牌候选；新令牌重新从同一 committed 计算 | 不变 | 拒绝尝试完整保留在日志/指标，新尝试从零调用计数 |
| 增量接受 | `accept_attempt` 发布所有最新有效候选 | 有效键更新并得到新 Epoch；无效键隔离 | 全局接受代次 +1，记录提交键、隔离键 |
| 单键显式重置 | 若尝试开放，撤销该键在本次尝试的候选 | 删除该键载荷和隔离 | 只影响该键，其他键可继续提交 |
| 全局重置/新轨迹 | 清空全部候选并撤销开放令牌 | 清空全部、代次回零 | 旧令牌永久失效，新令牌继续单调增加 |
| 作业重启 | 候选区不持久化；重启后必须先开新尝试 | 校验和与模型指纹通过的 committed 可恢复 | 重复/损坏/错模型快照拒绝加载 |

重启快照包含格式版本、模型指纹、初态、接受代次、下一尝试令牌、已提交键/载荷/Epoch 和隔离集合。快照以 canonical JSON 的 SHA-256 校验；开放尝试禁止导出快照。参考实现 `restore` 返回独立对象，不共享原对象可变状态。生产 Fortran 还需把这套语义接到 Abaqus 生命周期；W2 没有声称已经完成该接入。

## 5. W2 自动验证与待审点

12 项 Python 测试覆盖：三键隔离且接受前不可见；同尝试两次调用都读旧 committed 且只提交第二次；拒步/切回后新令牌从旧 committed 重试；有效→无效最新修订隔离且同增量另一健康键仍提交；NaN 输出；缺失 required key 的整次接受原子性；重复/封闭令牌；全局重置撤销开放令牌；单键重置只撤销该键候选；重启快照往返、篡改与指纹错配拒绝；空载荷的无递推模型；非法键/维数/指纹输入。综合轨迹的计数为 3 个开始尝试、2 个接受、1 个放弃、6 次调用、5 次有效候选、1 次无效候选、1 次替换。

请 R2/R1 在 W3 审阅三个口径：最新无效调用隔离整键、有效但未被门控采用时仍推进递推状态、接受要求全活动键覆盖。若任一机械语义需要改动，应先改参考状态机和测试，再移植到 Fortran；不得只在生产代码里暗改。

