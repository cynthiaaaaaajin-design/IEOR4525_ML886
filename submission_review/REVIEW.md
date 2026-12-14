# 提交前审阅（2026-12-13）

审阅对象：Downloads 中 17:29 下载的 `IEOR4525_ML886_Final_Report (10).pdf`，23 页；课程要求 `nyc_cars_project.pdf`（4 页）；更新后的 main（3bca9dc）与 Section 5A 分支（9e8178a）。已在第二轮切换到 `columbia.edu` Chrome profile，直接核查线上 main/models/section5/discussion/appendix/forecast_case/references 源码及23页编译预览。此前 Restricted 来自错误的 Chrome profile，并非该账号没有权限。包内仍保留17:29本地PDF快照，线上文件未修改。

## 结论

主要要求已覆盖，可以进入提交收尾。建议合入 PR #1 的 Section 5A：正文 Table 8、9 和 Appendix A 已使用该分支的对齐结果；只交 main 会缺少对应证据。已在本地 `codex/submission-review` 无冲突合入，并通过全部 41 项测试；GitHub main 和 PR 状态未修改。

## 应在提交前改掉

1. **Section 4，p.7：补充 boosting 参数含义和实验结果。** 老师明确要求解释 learning rate、minimum child weight、行/列采样、L1/L2 叶权重正则化。目前正文解释了 learning rate，但后三类基本只列出参数名和最终值。尤其不能把 XGBoost 的 `min_child_weight` 与 RF 的 `min_samples_leaf` 直接当作同一个参数。建议加入 `report_patch.tex` 的短段落，并从 `all_candidate_fold_metrics.csv` / `trials.csv` 引用各参数变化对应的实测结果；不要把非单变量候选比较写成因果结论。参考官方参数文档：https://xgboost.readthedocs.io/en/release_2.1.0/parameter.html 。线上 references.bib 已有 `chen2016` 条目，但 models.tex 正文未引用；在 XGBoost 首段加 `\citep{chen2016}` 即可，无需重复添加 BibTeX。

2. **复现证据与报告保持一致。** Table 17/18 和 tracemalloc 来自本地补充检查，原 main 没有对应 CSV/脚本。这次已将 `a6_peak_memory.csv`、`a6_ols_training_amount.csv` 和生成脚本收录到 `section2_results/supplementary/`，并核对 Table 18 的 50%/100% MAE、fit time。脚本是当时的实现快照，默认写到 `results/claude_audit/`；它会拟合多个补充检查，不是单独的 Table 18 快速命令。

3. **报告附录 C，p.19：明确历史图的身份。** 正文已正确说明 Appendix C 保留 untuned RF。Figure 15 的 “subsequently reproduced the reported scores” 容易使读者误以为当前 tuned RF 完全复现旧图。实际 tuned RF replay 与原 tuned RF snapshot 也有小差别。建议直接删除附录 C（Figures 15–17，旧诊断已被新版覆盖），或按 `report_patch.tex` 改说明。保留历史图本身不是方法错误。

4. **RF 定义，p.5：改准 minimum leaf size。** 当前 “below which a node is not split” 容易与 min_samples_split 混淆。改为 “the minimum number of training observations required in each terminal leaf”。

5. **评分公式，p.2：拆成两行。** 线上编译日志为 Errors 0、Warnings 0，但有6条排版 Info，其中 models.tex:167 的评分公式 Overfull hbox 13.1218pt。可将 MAE/RMSE 放第一行，MASE 放第二行。其余5条是数据源表的 Underfull hbox，可酌情优化列宽。

**撤回之前的链接问题：** discussion.tex 已经用 `\href` 链接到 GitHub，PDF 提取为纯文字时未显示 URL。无需再补相同链接。复现说明仍应区分2023共享archive和2024扩展特征。

## 应保留的限制说明

- **Memory 与训练量要求是部分覆盖。** 已有 XGBoost 40 次独立进程 peak RSS、训练量/训练窗口多种实验，Section 2 另有 Python allocation peak 和单 seed OLS 检查；没有所有五模型统一口径的 RSS/训练量曲线。老师原文允许尽量完成，不必为此现在重跑全模型。不要把 tracemalloc、model size、RSS 混成同一种内存测量。
- **RF 数值与编码。** Section 3 的原 tuned snapshot（Yellow MAE 2.4567）和 Section 5 的 replay（2.4600）不同；正文已经披露，保留该披露。编码变化与调参一起发生，不能将全部加速归因于单一设置；4 核/10 核比较也不是严格同硬件 benchmark。
- **2024 数据完整性。** 8234/8784 = 93.74% 是 calendar-hour coverage，99.24% 是 MASE scale coverage；二者不同。Table 4 和 Section 5.4 已正确区分。报告结论应继续限定 retained hours，不能称完整全年无遗漏。
- **Lasso 下边界选择。** MAE 选择 1e-6 合理，保留“best tested / near OLS / 无明显稀疏收益”说明；不应根据 2024 重新选 alpha。
- **忙时定义。** 有全局 q95、zone q95 和 Manhattan weekday intersection，满足 unusually busy 的实证方向。不是外部事件识别；OR 的 17–19 时与 Section 5 的 16–19 时不同，正文已披露。

## 与老师要求逐项对照

| 要求 | 证据 | 判断 |
|---|---|---|
| 下一小时 log(1+pickups) | Sec1/2/4；预测转回 count 评分 | 已覆盖 |
| 全部指定 feature groups、解释 rolling/recent | Table 3、固定 3/24/168h；四周同小时均值 | 已覆盖 |
| HM → OLS → Lasso → RF → XGBoost | Sec2–4、Table 8/12 | 已覆盖 |
| one-hot / regularization effect | Sec2、Fig3、完整 Table16 | 已覆盖 |
| boosting 参数研究与解释 | Sec4、Table7、trial CSV | 实验已做，解释需补 |
| 五个 expanding folds，不 shuffle | Fig2/Table4、实现 | 已覆盖 |
| 后续整年 test，严格历史特征 | 2024 holdout，覆盖12月；排除质量问题小时 | 已覆盖但非全部日历小时 |
| MAE、RMSE、seasonal MASE | Table8/12；zero-scale coverage | 已覆盖 |
| borough/hour/demand/busy | Sec5.2、Appendix A、final group CSV | 已覆盖 |
| fit / predict / memory / training amount | Sec2/5、Table11/17/18 | 有实证，跨模型口径有限 |
| own vs cross service，两方向 | Sec5.3 matched-row ablations | 已覆盖，不要求每模型重做 |
| 可选 OR、改进预测是否改善决策 | Sec6、3 policies、2 penalties | 已覆盖且边界明确 |

## 版面与可读性

第一轮已将本地23页渲染并检查缩略图；第二轮检查线上编译预览与日志，发现上述13.1218pt公式溢出，未见整页裁切或空图。附录 C 历史图含旧 alignment 字样，信息重复，建议删去可减少两页。其他属于内容精简建议，不是格式不合格。Table 11 和附录图的文字较小，可在最终 PDF 100% 缩放再确认。

## 仓库处理与交付

- 已 pull main，保留用户原有 notebook/analysis 修改，修正其中过时的“尚未2024测试”等组内状态说明。
- 已本地合入 PR #1，未 push、未关闭 PR、未更改 Overleaf。
- 提交包按五名成员组织。负责关系依据报告、分支与 git 作者记录推定，联合数据/特征实现保留共同贡献说明；文件位置不代表独占作者权。
- 包内 `prepare_workspace.py` 根据 manifest 恢复原目录后运行，避免移动 Python/结果目录破坏 imports、相对路径和 notebook。包内代码和 CSV 有 SHA-256 清单。
- 单元测试 41/41 通过；重新汇总现有 2024 tables 做一致性审计，不重新拟合、不触发 test 调参。测试不是“在另一台机器重新下载全数据复现”的证明。


## 老师最新 review 安排（线上已核查）

Daniel Bienstock 于12月7日发布的 [Project review format](https://courseworks2.columbia.edu/courses/252689/discussion_topics/1718475) 明确要求在 review 前：

1. 将报告上传 Gradescope。
2. 将报告邮件发给老师和TAs。
3. 提供代码下载链接。

Review 共30分钟；每位成员约5分钟解释自己的贡献并回答相关问题。按成员组织代码有帮助，但文件夹命名本身不是老师规定的格式。本次仅核查通知，没有代为上传或发送邮件。

附加措辞建议：models.tex 仍留有“确认排除其他服务理由”的源码注释。若没有可靠证据支持 Green 低量/其他FHV reporting不完整的理由，直接写本研究聚焦Yellow和FHVHV更稳妥。3/24/168h窗口也可用一句话说明其分别体现近期、日周期、周周期信息；这属于解释完善，不是要求重新调参。
