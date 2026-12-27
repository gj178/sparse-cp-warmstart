# 三阶段综合稿投稿审阅说明

## 当前文件

- `warmstart_boundary_triptych_paper_en.md`：英文主稿源文件。
- `warmstart_boundary_triptych_paper_en.docx`：可编辑 Word 稿。
- `warmstart_boundary_triptych_paper_en.pdf`：由 Word 稿导出的30页审阅版。
- `warmstart_boundary_triptych_supplementary_information.md/.docx/.pdf`：2页补充材料，保留从主文移出的两张纯开发选择表（Table S1/S2）、选择理由及其与主文最终评估的关系。
- `warmstart_boundary_triptych_highlights.txt`：5条Elsevier格式Highlights，最长75个字符。
- `graphical_abstract_triptych.png/.pdf`：覆盖单胞递推、事件驱动稀疏残差和多晶路径专家的三阶段图形摘要。
- `warmstart_boundary_triptych_claim_map.csv`：11条核心主张及其本地证据路径、允许解释和主要限制。

## 稿件定位

建议继续按**计算方法、受控基准与负结果边界论文**定位，首选仍可考虑 *Journal of Computational Science*；投稿前应以期刊当日作者指南重新核对篇幅、参考文献样式、数据政策和生成式AI披露要求。论文的新贡献是多尺度闭环，不是通用加速算法：

1. 单胞中，更准确的递推预测仍可能增加局部Newton工作；写入门控与强经典外推器相比没有显示统计优势。
2. 事件驱动稀疏残差把学习计算限制在少量状态，但相对强经典基线的增量收益区间跨零。
3. 三维多晶中，路径专用紧凑专家在命名calibration RVE上把晶内Newton工作降低7.10%–9.95%，非比例安全回退降低0.87%，全局迭代和切回不变。
4. 对实际W16拉伸专家的四对匹配静默计时仍显示约+1.50 s CPU和+1.25 s墙钟总净差；非静默日志成本不能再被表述成纯推理成本。

论文明确不主张：四路径总体显著、自主路径识别已经可用、生产网格或并行加速、外部预注册最终确认、普适材料推广。

## 投稿前必须由责任作者完成

- 补全真实作者、单位、通讯作者、顺序、CRediT、资助、利益冲突和致谢；不得由生成工具代填。
- 逐条复核摘要、图表、表格和参考文献；当前参考文献元数据沿用2026-12-26本地核查结果，投稿前仍需出版社格式与在线记录复验。
- 根据目标期刊要求确认生成式AI使用披露。
- 将W16/W19多晶代码、资产、紧凑证据和发布候选升版为新的公开归档，取得持久DOI，并改写当前“Stage I–II已公开、Stage III仍为本地审阅包”的数据可用性语句。
- 若追求更强的正向方法论文，应先完成多RVE外部确认、全路径同一实际候选的静默计时，以及网络计算、特征、缓存与固定计数消融；仅继续增加同配方种子不足以支撑工程加速主张。

## 机械审计

运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 src_model\audit_triptych_submission.py
```

审计检查摘要不超过250词、7个关键词、5条Highlights、10张主表、2张补充表、10幅正文图、图形摘要尺寸、关键多晶数值与冻结JSON一致、11条主张的证据路径存在，以及Word中的图片与Markdown引用图片字节一致。该审计证明文档与证据绑定一致，不代替责任作者批准或期刊同行评审。
