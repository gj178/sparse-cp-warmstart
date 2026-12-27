# R01/W3：私有研究区、公开快照与许可边界

**适用范围：** 多晶扩展 W1–W3 起的新增代码、输入、证据和后续数据。现有单胞研究的公开版本规则继续有效，不因本文件追溯改写。

## 1. 可以进入私有研究仓库和后续脱敏公开包

- `src_polycrystal/` 下全部自编 Python：RVE/取向生成、Abaqus 输入导出、路径与边界检查、S02 参考状态机、W3 提取脚本、构建/审计工具。
- `experiments/polycrystal_w2/state_ledger/` 与 `experiments/polycrystal_w3/state_ledger_contract/` 的项目自有 Fortran 原型与测试；不含 Oxford 代码，不链接供应商源文本。
- `configs/polycrystal_w*.json`、`docs/polycrystal_w*/`、自编 `tests/test_polycrystal_w*.py`。
- `experiments/polycrystal_w*/` 中由自编代码写出的 ASCII `.inp`；它们只包含网格、节点集合、自写材料表/常数、步/幅值与输出请求。
- `results/polycrystal_w*/` 的 JSON/CSV/TXT/PNG/PDF 摘要与清单；摘要可包含供应方库产生的物理统计，但不包含源实现。
- `requirements_frozen.txt`、环境锁定 JSON 与输入 manifest；环境 JSON 记录本地路径/脏工作区状态，仅作本机复现证据。公开打包前应把本机用户名/绝对路径替换为相对路径或做明确脱敏。

## 2. 留在本机、不得提交或公开的内容

- `experiments/**` 中许可副本附带的 `OXFORD-UMAT.f`、`cpsolver.f`、`globalvariables.f`、`userinputs.f`、`userfunctions` 等供应商/二次分发受限源文件；`.gitignore` 已列名，项目自有预测器文件也不与这些副本批量打包。
- `abaqus/` 输出、`abaqus/compiled_oracle/standardU.dll`、任何 `.obj/.exe` 可执行/目标文件、许可证和 site 配置。
- W3 实算在 `temp_w3_abaqus/` 中的 `.odb/.sim/.stt/.mdl/.sta/.msg/.dat/.com/.prt/.023/.cax` 原始求解输出和临时目录。它们是本机原始证据，已由 `abaqus_w3_solver_summary.json`、ODB 摘要与哈希锚定；上传公开包前不携带。
- 后续 D01 原始 live 捕获若含求解器调试符号、供应方输出或未脱敏作业标识，先进入私有 staging，经字段白名单与哈希审计后再决定公开子集。
- 任何许可证文件、账户信息、机器标识或含绝对用户目录的日志原文。

## 3. 当前审计结果

W1–W3 新源码均为本项目编写；`src_polycrystal/` 和自编 Fortran 目录没有 Oxford 文件。W1/W2/W3 manifest 只列项目代码、配置、自编 deck 和摘要/图件，不列供应方源码或原始 ODB。`.gitignore` 还忽略自有 Fortran 原型的 `.mod/.pdb` 编译器附带产物；可执行与目标文件沿用全局忽略。根仓库是私有研究历史，即使自编文件可进入未来公开快照，也不把根 Git 直接推送公开。

公开前需另做一次从干净快照出发的 manifest/hash 审计、供应商源码关键词/路径扫描、许可证审查以及个人路径脱敏；W3 只建立边界和输入清单，不宣称已生成公开 release。Git 状态中的两份既有手稿修改属于用户原有工作，不是多晶 R01 产物；任何提交/打包不得把它们误并入本扩展包。

