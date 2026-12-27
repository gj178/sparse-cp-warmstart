# S03/W4–W5：全 30 粒粗网格积分点键集的稀疏账本烟雾

**状态：** W4–W5 在 W2/W3 项目自编账本上把测试规模从4键扩到 30 粒 N=12 候选的全部 `1728×8=13,824` 个积分点键；Intel Fortran 实际编译运行通过。源码 `experiments/polycrystal_w45/state_ledger_scale/test_ledger_scale_w45.f90`，证据 `results/polycrystal_w45/state_ledger_scale_smoke.json/.txt`。

测试用 `trajectory=45`、元素1…1728、每个元素 IP1…8 组成13,824个任意三元键；初始容量仅1，动态增长到16,384。每键期望载荷为 `(1000×element+ip, −同值)`，所有键一次令牌暂存后经 `ledger_accept_required` 提交。随后全量回读确认13,824键状态有效、Epoch=1、载荷精确且无跨键混写。

第二个令牌对全部13,824键写入“旧 committed+0.5”的候选，然后整体放弃；全量回读确认所有键仍为代次1的原始载荷。第三个新令牌从旧 committed 加 `(1,−1)`，再次经 required-key 接受进入代次2；全量回读精确匹配。输出：

```text
PASS populated_sparse_keys=13824 capacity=16384
PASS committed_and_verified_all_keys=13824 generation=1
PASS rejected_attempt_rollback_preserved_keys=13824 generation=1
PASS full_retry_commit_generation=2 isolated_keys=13824
ALL_W45_SCALE_TESTS_PASSED keys=13824 capacity=16384
COUNTERS stage_calls=41472 accepted_key_commits=27648 abandoned_candidates=13824
```

编译用 ifort `/standard-semantics /O2 /traceback /check:all /libs:dll`；ifort 因运行时检查自动禁用 O2 并给出提示，因此运行约12秒（含编译）仅是 Debug/check 模式的正确性观察，不是优化性能或内存峰值测量。13,824键 × (committed+staged 2×double + 多组整数/logical状态) 的容量与索引开销未单独测 RSS。

计数行是 S05/W5 的仪器化起步：3轮共41,472次 stage 调用、27,648次已接受键提交、13,824个随放弃尝试丢弃的候选，人工计数与测试循环一致。它是测试执行的调用/提交/放弃计数，不是生产在线日志或墙钟计时。该测试显著推进 S03 的小网格验收：全部实际粗候选积分点可被动态稀疏账本覆盖，拒步不污染任一键，下一次接受从旧 committed 递推。但当前键查找仍为线性扫描；没有哈希/O(log n)索引、重启文件、并发锁、生产级逐调用 local-iteration/activation 日志或真实 GRU 数值接入。W6及S04–S06继续，不把本烟雾称为生产就绪。

