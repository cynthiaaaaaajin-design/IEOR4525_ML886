# RF 调参过程记录

更新日期：2026-12-07。用于过程汇报；结果依据 `results/rf_tuning/` 中保存的实验文件。

## 统一实验规则

- Yellow 和 FHVHV 分别训练，使用各自的 29 个预测变量及有效性标记。
- 预测目标为 log1p(pickups)。预测转回订单数量后计算 MAE、RMSE、MASE。
- 主要按 MAE 选参数，同时考虑其他误差和训练时间。固定随机种子 42、并行数 4。
- 初筛使用 2023 年 1–6 月训练、7 月验证；完整验证使用全组统一的 7–11 月五折时间划分。
- 2024 年保留为最终测试集，本轮调参不使用。

## 第 1 轮：树深度与叶节点样本数初筛（已完成）

**目的：** 用少量配置判断模型复杂度与误差、耗时的关系。

固定 50 棵树、max_features=1.0。比较 max_depth=12/16 与 min_samples_leaf=1/10，共两种服务 × 四组参数＝8 次训练。

| 最大深度 | 叶节点最小样本数 | Yellow MAE | FHVHV MAE |
|---|---|---|---|
| 12 | 1 | 2.4696 | 12.0543 |
| 12 | 10 | 2.4602 | 12.0101 |
| 16 | 1 | 2.4015 | 11.6603 |
| 16 | 10 | **2.3973** | **11.6212** |

**总结：** 在本次 7 月验证中，深度 16 的 MAE 低于深度 12。叶节点最少 10 条的 MAE 略低于 1 条，训练也更快。深度 16 下，Yellow 训练时间约从 24.0 降至 16.6 分钟，FHVHV 从 35.4 降至 26.6 分钟。

**决定：** 后续先固定 max_depth=16、min_samples_leaf=10，比较特征采样比例。这里按 MAE 选择；叶节点为 1 的 RMSE 略低，不能说叶节点为 10 在所有指标上都最优。

证据：`results/rf_tuning/screen/summary.csv`。

## 第 2 轮：特征采样比例比较（已完成）

**目的：** 判断减少每次分裂考虑的特征，能否兼顾精度和速度。

固定深度 16、叶节点最少 10 条、50 棵树，比较 max_features=1.0/0.5。1.0 的锚点配置在本轮重新运行，以保留完整的成对比较。比例按独热编码后的输入列计算。

| 服务 | 特征比例 | MAE | RMSE | MASE | 训练时间（分钟） |
|---|---|---|---|---|---|
| Yellow | 1.0 | 2.3973 | 7.9818 | 0.8641 | 16.3 |
| Yellow | 0.5 | **2.3721** | **7.8455** | **0.8632** | **7.8** |
| FHVHV | 1.0 | 11.6212 | 22.0129 | 0.7453 | 25.2 |
| FHVHV | 0.5 | **11.5248** | **21.8961** | **0.7379** | **14.5** |

**总结：** 在同一 7 月验证集上，0.5 的三个误差指标均较低，训练时间也更短。因此将其作为候选配置进入完整验证。尚不能据此认定它在其他月份同样最佳。

证据：`results/rf_tuning/refine/summary.csv`。

## 第 3 轮：100 棵树、完整五折验证（已启动，结果待补）

**目的：** 检查候选配置是否能在多个验证月份保持表现，并与原始基准比较。

两种服务均计划评估以下三组配置，每组使用 100 棵树：

| 配置 | 最大深度 | 叶节点最小样本数 | 特征比例 |
|---|---|---|---|
| 原始基准 | 16 | 1 | 1.0 |
| 初筛候选 | 16 | 10 | 1.0 |
| 特征采样候选 | 16 | 10 | 0.5 |

共计划 2 种服务 × 3 个配置 × 5 折＝30 次训练。每种服务按五折 MAE 的等权平均选择配置。记录时尚无已完成折的结果。

**待补：** 最佳参数、逐折稳定性、相对基准的误差变化、训练成本和特征重要性。结果将保存到 `results/rf_tuning/final/`。

## 汇报时需要说明

- 目前结论来自验证集。7 月被用于初筛和完整验证，五折结果也参与最终选择，因此不能当作独立测试成绩。
- 本次只搜索有限配置，不声称找到全局最优参数。50→100 棵树发生在不同阶段，不能直接归因于树数量；如需单独分析树数量，应固定其他参数和评估月份。
- 训练时间来自当前机器。脚本记录输入表内存，但未测量进程峰值内存。
- 特征重要性是按原始变量汇总的树不纯度重要性。相关特征可能分摊重要性，不能作因果解释。
- 每轮后续记录沿用“目的 → 改动 → 结果 → 总结与下一步”的格式，保留未改善的实验。

## 第 3 轮方案精简（2026-12-07，替代上面的原30次计划）

**原因：** 原计划重复训练已有基准，并对两个候选各做五折，计算成本过高。用户中断后，改为只验证每种服务的7月最佳候选。

**新计划：** 两种服务均固定深度16、叶节点最少10条、特征比例0.5、100棵树。保留原来的五折划分，共10次训练。已完成的Yellow 7月候选复用，剩9次。原始基准引用已有记录，不再训练；不声称旧记录与当前文件逐字节一致。

**已保存的直接比较（同一7月、同为100棵树）：** Yellow原始基准MAE=2.3944、训练46.1分钟；候选MAE=2.3662、训练17.3分钟。候选MAE降低约1.18%，训练时间减少约62.5%。这只是一折证据，不代表五折或测试集改善。

**保留与续跑：** 原始实验完整保留在`results/rf_tuning/`。精简版写入`results/rf_tuning_efficient/`，其中迁移了前两轮记录和已完成的候选折，`migration_receipt.json`记录来源及哈希。未完成的单次训练从头重跑。

**限制：** 后续只有一个候选做五折，是对7月选出的设置进行跨月份验证；不能描述成三个配置完整五折比较后的最优选择。2024仍不使用。

## 第 4 轮：提速改版（2026-12-07 起，替代上面未跑完的五折计划）

**为什么慢：** 前三轮把 zone/borough/小时/星期做了 one-hot，29 个特征变成约 325 列稀疏矩阵。树模型不需要 one-hot，稀疏矩阵上分裂更慢，而且 `max_features` 大多抽到无用的哑变量；每棵树还用全部 100–175 万行，只用 4 核，两种服务各调一遍。7 月一折比较 6 组参数就用了 4 个多小时。

**改动（`rf_search_fast.py`、notebook 09，输出到 `results/rf_tuning_fast/`；旧脚本和旧结果不动）：**
1. 类别变量改为整数编码，29 列稠密 float32。
2. 每棵树抽 25% 的行（`max_samples=0.25`），用全部 CPU 核。
3. 只在 FHVHV 上调参，最佳配置直接用于 Yellow 五折。
4. 树的数量用一个 300 棵树的森林画曲线，不再重复训练。
5. 每次拟合自动在本文件追加一行结果。

**流程：** bench（与旧结果对比提速与误差）→ screen（12 组随机配置，7 月）→ final（前 2 名五折，100 棵树）→ trees（树数量曲线）。

**注意：** 新旧编码下 `max_features` 含义不同，第 4 轮结果不与前三轮混合排名；7 月同时用于筛选和验证，五折分数仍是调参分数，不是测试成绩。

### 第 4 轮运行记录（自动追加）

**12-07 21:54 · bench 开始**（FHVHV 7 月一折、50 棵树：整数编码（全量行 / 抽样行）对比旧的 one-hot 结果；待拟合 2/2 次，n_jobs=-1，CPU 10 核）
- fhvhv · val_2023_07 · `d16_leaf10_f0.5_sall_n50` · MAE 11.3479 · RMSE 21.654 · MASE 0.7303 · 拟合 0.6 分钟
- fhvhv · val_2023_07 · `d16_leaf10_f0.5_s0.25_n50` · MAE 11.4739 · RMSE 22.021 · MASE 0.7337 · 拟合 0.2 分钟
**bench 小结**（本次运行 0.9 分钟）：
旧 one-hot：MAE 11.5248，拟合 14.5 分钟（4 核）。
整数编码 `d16_leaf10_f0.5_sall_n50`：MAE 11.3479，拟合 0.6 分钟。
整数编码 `d16_leaf10_f0.5_s0.25_n50`：MAE 11.4739，拟合 0.2 分钟。
注意：特征比例 0.5 在两种编码下含义不同（旧：约 325 列取一半；新：29 列取一半）。
详细结果：`[local project]/results/rf_tuning_fast/bench/summary.csv`
**bench 结论：** 整数编码（全量行）拟合 0.6 分钟、MAE 11.348，比旧 one-hot（14.5 分钟、11.525）快约 23 倍且更准；主要提速来自去掉 one-hot。25% 行抽样再快约 3 倍，但 MAE 升到 11.474（+1.1%）。全量行已经足够快，**后续阶段改为 `MAX_SAMPLES = None`（不抽样）**。

**12-07 22:08 · screen 开始**（FHVHV 7 月一折、50 棵树：随机抽取深度 / 叶节点 / 特征比例组合；待拟合 12/12 次，n_jobs=-1，CPU 10 核）
- fhvhv · val_2023_07 · `d16_leaf10_f0.5_s0.25_n50` · MAE 11.4739 · RMSE 22.021 · MASE 0.7337 · 拟合 0.2 分钟
- fhvhv · val_2023_07 · `d16_leaf20_f0.7_s0.25_n50` · MAE 11.5624 · RMSE 22.229 · MASE 0.7392 · 拟合 0.3 分钟
- fhvhv · val_2023_07 · `d16_leaf5_f0.5_s0.25_n50` · MAE 11.4344 · RMSE 21.883 · MASE 0.7333 · 拟合 0.2 分钟
- fhvhv · val_2023_07 · `d20_leaf20_f0.33_s0.25_n50` · MAE 11.5473 · RMSE 22.374 · MASE 0.7370 · 拟合 0.1 分钟
- fhvhv · val_2023_07 · `d20_leaf10_f0.5_s0.25_n50` · MAE 11.4251 · RMSE 21.950 · MASE 0.7317 · 拟合 0.2 分钟
- fhvhv · val_2023_07 · `dNone_leaf50_f0.7_s0.25_n50` · MAE 11.7872 · RMSE 22.804 · MASE 0.7485 · 拟合 0.3 分钟
- fhvhv · val_2023_07 · `d16_leaf10_f0.7_s0.25_n50` · MAE 11.4688 · RMSE 21.945 · MASE 0.7354 · 拟合 0.3 分钟
- fhvhv · val_2023_07 · `dNone_leaf5_f0.33_s0.25_n50` · MAE 11.3287 · RMSE 21.733 · MASE 0.7293 · 拟合 0.2 分钟
- fhvhv · val_2023_07 · `d16_leaf10_f0.33_s0.25_n50` · MAE 11.4459 · RMSE 22.000 · MASE 0.7333 · 拟合 0.1 分钟
- fhvhv · val_2023_07 · `d20_leaf50_f0.5_s0.25_n50` · MAE 11.8079 · RMSE 22.889 · MASE 0.7484 · 拟合 0.2 分钟
- fhvhv · val_2023_07 · `dNone_leaf10_f0.7_s0.25_n50` · MAE 11.4019 · RMSE 21.894 · MASE 0.7316 · 拟合 0.4 分钟
- fhvhv · val_2023_07 · `dNone_leaf50_f0.33_s0.25_n50` · MAE 11.8149 · RMSE 22.964 · MASE 0.7482 · 拟合 0.1 分钟
**screen 小结**（本次运行 2.8 分钟）：
fhvhv 最佳 `dNone_leaf5_f0.33_s0.25_n50`：MAE 11.3287，RMSE 21.733，MASE 0.7293（1 折平均）。
详细结果：`[local project]/results/rf_tuning_fast/screen/summary.csv`

**12-07 22:11 · final 开始**（前几名配置在 FHVHV 五折验证（100 棵树），最佳配置直接用于 Yellow 五折；待拟合 15/15 次，n_jobs=-1，CPU 10 核）
- fhvhv · val_2023_07 · `dNone_leaf5_f0.33_s0.25_n100` · MAE 11.2738 · RMSE 21.659 · MASE 0.7260 · 拟合 0.4 分钟
- fhvhv · val_2023_07 · `dNone_leaf10_f0.7_s0.25_n100` · MAE 11.3706 · RMSE 21.840 · MASE 0.7302 · 拟合 0.8 分钟
- fhvhv · val_2023_08 · `dNone_leaf5_f0.33_s0.25_n100` · MAE 9.7467 · RMSE 18.273 · MASE 0.6289 · 拟合 0.5 分钟
- fhvhv · val_2023_08 · `dNone_leaf10_f0.7_s0.25_n100` · MAE 9.8449 · RMSE 18.507 · MASE 0.6332 · 拟合 1.0 分钟
- fhvhv · val_2023_09 · `dNone_leaf5_f0.33_s0.25_n100` · MAE 12.8925 · RMSE 25.174 · MASE 0.8077 · 拟合 0.6 分钟
- fhvhv · val_2023_09 · `dNone_leaf10_f0.7_s0.25_n100` · MAE 12.9857 · RMSE 25.376 · MASE 0.8118 · 拟合 1.2 分钟
- fhvhv · val_2023_10 · `dNone_leaf5_f0.33_s0.25_n100` · MAE 10.8960 · RMSE 21.400 · MASE 0.6800 · 拟合 0.7 分钟
- fhvhv · val_2023_10 · `dNone_leaf10_f0.7_s0.25_n100` · MAE 10.9950 · RMSE 21.765 · MASE 0.6838 · 拟合 1.5 分钟
- fhvhv · val_2023_11 · `dNone_leaf5_f0.33_s0.25_n100` · MAE 11.8511 · RMSE 23.103 · MASE 0.7346 · 拟合 0.8 分钟
- fhvhv · val_2023_11 · `dNone_leaf10_f0.7_s0.25_n100` · MAE 11.8524 · RMSE 23.168 · MASE 0.7344 · 拟合 1.8 分钟
- yellow · val_2023_07 · `dNone_leaf5_f0.33_s0.25_n100` · MAE 2.3549 · RMSE 7.816 · MASE 0.9508 · 拟合 0.3 分钟
- yellow · val_2023_08 · `dNone_leaf5_f0.33_s0.25_n100` · MAE 2.1143 · RMSE 6.777 · MASE 0.9270 · 拟合 0.4 分钟
- yellow · val_2023_09 · `dNone_leaf5_f0.33_s0.25_n100` · MAE 3.0837 · RMSE 10.706 · MASE 1.0458 · 拟合 0.5 分钟
- yellow · val_2023_10 · `dNone_leaf5_f0.33_s0.25_n100` · MAE 2.3848 · RMSE 7.936 · MASE 0.9748 · 拟合 0.5 分钟
- yellow · val_2023_11 · `dNone_leaf5_f0.33_s0.25_n100` · MAE 2.7144 · RMSE 9.202 · MASE 0.9211 · 拟合 0.6 分钟
**final 小结**（本次运行 11.9 分钟）：
fhvhv 最佳 `dNone_leaf5_f0.33_s0.25_n100`：MAE 11.3320，RMSE 21.922，MASE 0.7155（5 折平均）。
yellow（沿用 fhvhv 最佳配置） `dNone_leaf5_f0.33_s0.25_n100`：MAE 2.5304，RMSE 8.488，MASE 0.9639（5 折平均）。
详细结果：`[local project]/results/rf_tuning_fast/final/summary.csv`

**12-07 22:23 · trees 开始**（最佳配置一次训练 300 棵树，用前 k 棵树的平均画误差曲线；待拟合 1/1 次，n_jobs=-1，CPU 10 核）
- fhvhv · val_2023_07 · `dNone_leaf5_f0.33_s0.25_n300` · MAE 11.2425 · RMSE 21.619 · MASE 0.7245 · 拟合 1.4 分钟
**trees 小结**（本次运行 1.5 分钟）：
树数 → MAE：10: 11.6662，25: 11.4174，50: 11.3287，75: 11.2914，100: 11.2738，150: 11.2553，200: 11.2462，250: 11.2438，300: 11.2425
详细结果：`[local project]/results/rf_tuning_fast/trees/summary.csv`

**第 4 轮结论（22:40 整理）：**
- 注意：screen / final / trees 实际都在 `max_samples=0.25` 下运行（设置格只在改为 None 之前运行过一次，之后没有重新运行；run_config.json 和结果名中的 `s0.25` 可证实）。结论在本轮内部可比。
- screen：叶节点越小、树越深越好；叶节点 50 明显变差（MAE 约 +4%）；特征比例 0.33 已足够。
- final（五折、100 棵树）：FHVHV 最佳 `dNone_leaf5_f0.33`，MAE 11.332、MASE 0.716，比未调参 RF（11.656）低 2.8%；五折总拟合约 3 分钟（原来约 8 小时）。同配置用于 Yellow：MAE 2.530、MASE 0.964（9 月 MASE > 1）。
- trees：100 棵 → 200 棵 MAE 只降 0.25%，150 棵后基本持平，100 棵足够。
- 对比已调参 XGBoost（五折）：FHVHV MAE 10.610 / MASE 0.679，Yellow 2.382 / 0.875。RF 仍差约 6–7%。

## 第 5 轮：全量行细化（notebook 09 末尾的第 5 轮部分，输出 `results/rf_tuning_round5/`）

**目的：** 用全量行（`max_samples=None`）在第 4 轮最佳配置附近细化，然后结束 RF 调参。
**改动：** 深度不限；叶节点 {3, 5, 8} × 特征比例 {0.25, 0.33, 0.5}，FHVHV 7 月 9 次拟合；最佳 1 个配置跑五折（100 棵树），同一配置用于 Yellow。日志新增每个森林的模型大小（内存）。
**预期：** 与 XGBoost 的差距不太可能消除，这一轮后 RF 调参即可定稿。

### 第 5 轮运行记录（自动追加）

**12-07 22:49 · screen 开始**（第 5 轮：全量行，细化叶节点和特征比例；待拟合 9/9 次，max_samples=None，n_jobs=-1，CPU 10 核）
- fhvhv · val_2023_07 · `dNone_leaf3_f0.25_sall_n50` · MAE 11.0912 · RMSE 21.175 · MASE 0.7222 · 拟合 0.6 分钟 · 模型约 1,325 MB
- fhvhv · val_2023_07 · `dNone_leaf3_f0.33_sall_n50` · MAE 11.1194 · RMSE 21.207 · MASE 0.7252 · 拟合 0.8 分钟 · 模型约 1,324 MB
- fhvhv · val_2023_07 · `dNone_leaf3_f0.5_sall_n50` · MAE 11.1707 · RMSE 21.236 · MASE 0.7282 · 拟合 1.1 分钟 · 模型约 1,323 MB
- fhvhv · val_2023_07 · `dNone_leaf5_f0.25_sall_n50` · MAE 11.1071 · RMSE 21.270 · MASE 0.7217 · 拟合 0.6 分钟 · 模型约 770 MB
- fhvhv · val_2023_07 · `dNone_leaf5_f0.33_sall_n50` · MAE 11.1337 · RMSE 21.259 · MASE 0.7230 · 拟合 0.7 分钟 · 模型约 769 MB
- fhvhv · val_2023_07 · `dNone_leaf5_f0.5_sall_n50` · MAE 11.1835 · RMSE 21.317 · MASE 0.7266 · 拟合 1.2 分钟 · 模型约 769 MB
- fhvhv · val_2023_07 · `dNone_leaf8_f0.25_sall_n50` · MAE 11.1600 · RMSE 21.401 · MASE 0.7216 · 拟合 0.6 分钟 · 模型约 473 MB
- fhvhv · val_2023_07 · `dNone_leaf8_f0.33_sall_n50` · MAE 11.1705 · RMSE 21.438 · MASE 0.7229 · 拟合 0.8 分钟 · 模型约 473 MB
- fhvhv · val_2023_07 · `dNone_leaf8_f0.5_sall_n50` · MAE 11.2074 · RMSE 21.415 · MASE 0.7257 · 拟合 1.3 分钟 · 模型约 472 MB
**screen 小结**（本次运行 7.7 分钟）：
fhvhv 最佳 `dNone_leaf3_f0.25_sall_n50`：MAE 11.0912，RMSE 21.175，MASE 0.7222（1 折平均）。
详细结果：`[local project]/results/rf_tuning_round5/screen/summary.csv`

**12-07 22:56 · final 开始**（第 5 轮：最佳配置五折验证（全量行、100 棵树），同一配置用于 Yellow；待拟合 10/10 次，max_samples=None，n_jobs=-1，CPU 10 核）
- fhvhv · val_2023_07 · `dNone_leaf3_f0.25_sall_n100` · MAE 11.0331 · RMSE 21.067 · MASE 0.7183 · 拟合 1.5 分钟 · 模型约 2,651 MB
- fhvhv · val_2023_08 · `dNone_leaf3_f0.25_sall_n100` · MAE 9.6353 · RMSE 17.957 · MASE 0.6251 · 拟合 1.9 分钟 · 模型约 3,128 MB
- fhvhv · val_2023_09 · `dNone_leaf3_f0.25_sall_n100` · MAE 12.6155 · RMSE 24.491 · MASE 0.7993 · 拟合 2.1 分钟 · 模型约 3,602 MB
- fhvhv · val_2023_10 · `dNone_leaf3_f0.25_sall_n100` · MAE 10.6780 · RMSE 20.738 · MASE 0.6719 · 拟合 2.4 分钟 · 模型约 4,064 MB
- fhvhv · val_2023_11 · `dNone_leaf3_f0.25_sall_n100` · MAE 11.5450 · RMSE 22.404 · MASE 0.7203 · 拟合 2.7 分钟 · 模型约 4,532 MB
- yellow · val_2023_07 · `dNone_leaf3_f0.25_sall_n100` · MAE 2.2978 · RMSE 7.562 · MASE 0.9629 · 拟合 1.0 分钟 · 模型约 1,577 MB
- yellow · val_2023_08 · `dNone_leaf3_f0.25_sall_n100` · MAE 2.0881 · RMSE 6.648 · MASE 0.9338 · 拟合 1.2 分钟 · 模型约 1,857 MB
- yellow · val_2023_09 · `dNone_leaf3_f0.25_sall_n100` · MAE 3.0160 · RMSE 10.431 · MASE 1.0662 · 拟合 1.4 分钟 · 模型约 2,142 MB
- yellow · val_2023_10 · `dNone_leaf3_f0.25_sall_n100` · MAE 2.3384 · RMSE 7.704 · MASE 0.9847 · 拟合 1.6 分钟 · 模型约 2,334 MB
- yellow · val_2023_11 · `dNone_leaf3_f0.25_sall_n100` · MAE 2.6466 · RMSE 8.932 · MASE 0.9353 · 拟合 1.5 分钟 · 模型约 2,519 MB
**final 小结**（本次运行 17.5 分钟）：
fhvhv 最佳 `dNone_leaf3_f0.25_sall_n100`：MAE 11.1014，RMSE 21.331，MASE 0.7070（5 折平均）。
yellow（沿用 fhvhv 最佳配置） `dNone_leaf3_f0.25_sall_n100`：MAE 2.4774，RMSE 8.255，MASE 0.9766（5 折平均）。
详细结果：`[local project]/results/rf_tuning_round5/final/summary.csv`

**第 5 轮结论（12-08 00:05 整理）：**
- screen（7 月）：叶节点 3 且特征比例 0.25 时 MAE 最低（11.091），但 9 组之间只差约 1%，前几名之间只差 0.1–0.2%；按 MASE 排名，叶节点 8 反而略好。误差曲面很平。
- FHVHV 五折（全量行、100 棵树）：MAE 11.101、MASE 0.707，比第 4 轮（11.332 / 0.716）低 2.0%，五折每一折都更好；比未调参 RF（11.656）低 4.8%。与已调参 XGBoost（10.610 / 0.679）相比仍差约 4.6%。
- 成本：每折拟合 1.5–2.7 分钟；森林大小随训练集增大，从 2.7 GB 增至 4.5 GB（叶节点 3）。同样 50 棵树，叶节点 5 的模型只有叶节点 3 的 58%，MAE 只差 0.14%。
- Yellow 沿用 FHVHV 配置：MAE 2.477（比第 4 轮的 2.530 低），但 MASE 0.977，比第 4 轮（0.964）和未调参（0.933）都差；9 月 MASE 1.066。很小的叶节点在低需求区域上过拟合。
- **决定：** FHVHV 的 RF 调参定稿（`dNone_leaf3_f0.25`、100 棵树）。最佳值落在搜索边界（叶节点 3、特征比例 0.25），但曲面很平，再往外收益很小；叶节点再小会让模型超过 5 GB，所以不再缩小叶节点。特征比例的边界检查（0.15、0.2）作为可选项。

## 第 6 轮：Yellow 单独调参（notebook 09 末尾，输出 `results/rf_tuning_yellow/`）

**目的：** Yellow 噪声大、大量为 0，需要更大的叶节点。
**做法：** Yellow 7 月、全量行、50 棵树：深度不限，叶节点 {5, 10, 20, 50} × 特征比例 {0.25, 0.33, 0.5}，共 12 次；按 MAE 选出最佳（团队规则），同时列出 MASE；最佳配置跑五折（100 棵树）。

### 第 6 轮运行记录（自动追加）

**12-08 00:03 · screen 开始**（第 6 轮：Yellow 单独调参，较大的叶节点；待拟合 12/12 次，max_samples=None，n_jobs=-1，CPU 10 核）
- yellow · val_2023_07 · `dNone_leaf5_f0.25_sall_n50` · MAE 2.3095 · RMSE 7.622 · MASE 0.9402 · 拟合 0.3 分钟 · 模型约 511 MB
- yellow · val_2023_07 · `dNone_leaf5_f0.33_sall_n50` · MAE 2.3109 · RMSE 7.610 · MASE 0.9365 · 拟合 0.4 分钟 · 模型约 504 MB
- yellow · val_2023_07 · `dNone_leaf5_f0.5_sall_n50` · MAE 2.3369 · RMSE 7.716 · MASE 0.9575 · 拟合 0.6 分钟 · 模型约 492 MB
- yellow · val_2023_07 · `dNone_leaf10_f0.25_sall_n50` · MAE 2.3183 · RMSE 7.670 · MASE 0.9058 · 拟合 0.3 分钟 · 模型约 283 MB
- yellow · val_2023_07 · `dNone_leaf10_f0.33_sall_n50` · MAE 2.3255 · RMSE 7.694 · MASE 0.9137 · 拟合 0.3 分钟 · 模型约 280 MB
- yellow · val_2023_07 · `dNone_leaf10_f0.5_sall_n50` · MAE 2.3469 · RMSE 7.769 · MASE 0.9249 · 拟合 0.5 分钟 · 模型约 274 MB
- yellow · val_2023_07 · `dNone_leaf20_f0.25_sall_n50` · MAE 2.3493 · RMSE 7.817 · MASE 0.8859 · 拟合 0.3 分钟 · 模型约 154 MB
- yellow · val_2023_07 · `dNone_leaf20_f0.33_sall_n50` · MAE 2.3614 · RMSE 7.850 · MASE 0.8973 · 拟合 0.3 分钟 · 模型约 153 MB
- yellow · val_2023_07 · `dNone_leaf20_f0.5_sall_n50` · MAE 2.3787 · RMSE 7.922 · MASE 0.8940 · 拟合 0.5 分钟 · 模型约 151 MB
- yellow · val_2023_07 · `dNone_leaf50_f0.25_sall_n50` · MAE 2.4019 · RMSE 8.042 · MASE 0.8812 · 拟合 0.2 分钟 · 模型约 67 MB
- yellow · val_2023_07 · `dNone_leaf50_f0.33_sall_n50` · MAE 2.4181 · RMSE 8.096 · MASE 0.8781 · 拟合 0.3 分钟 · 模型约 67 MB
- yellow · val_2023_07 · `dNone_leaf50_f0.5_sall_n50` · MAE 2.4330 · RMSE 8.162 · MASE 0.8783 · 拟合 0.5 分钟 · 模型约 66 MB
**screen 小结**（本次运行 4.5 分钟）：
yellow 最佳 `dNone_leaf5_f0.25_sall_n50`：MAE 2.3095，RMSE 7.622，MASE 0.9402（1 折平均）。
详细结果：`[local project]/results/rf_tuning_yellow/screen/summary.csv`

**12-08 00:08 · final 开始**（第 6 轮：Yellow 最佳配置五折验证（全量行、100 棵树）；待拟合 5/5 次，max_samples=None，n_jobs=-1，CPU 10 核）
- yellow · val_2023_07 · `dNone_leaf5_f0.25_sall_n100` · MAE 2.2973 · RMSE 7.573 · MASE 0.9405 · 拟合 0.6 分钟 · 模型约 1,022 MB
- yellow · val_2023_08 · `dNone_leaf5_f0.25_sall_n100` · MAE 2.0840 · RMSE 6.633 · MASE 0.9247 · 拟合 0.8 分钟 · 模型约 1,204 MB
- yellow · val_2023_09 · `dNone_leaf5_f0.25_sall_n100` · MAE 3.0031 · RMSE 10.360 · MASE 1.0422 · 拟合 1.1 分钟 · 模型约 1,389 MB
- yellow · val_2023_10 · `dNone_leaf5_f0.25_sall_n100` · MAE 2.3436 · RMSE 7.738 · MASE 0.9775 · 拟合 1.1 分钟 · 模型约 1,513 MB
- yellow · val_2023_11 · `dNone_leaf5_f0.25_sall_n100` · MAE 2.6442 · RMSE 8.942 · MASE 0.9191 · 拟合 1.2 分钟 · 模型约 1,631 MB
**final 小结**（本次运行 5.0 分钟）：
yellow 最佳 `dNone_leaf5_f0.25_sall_n100`：MAE 2.4744，RMSE 8.249，MASE 0.9608（5 折平均）。
详细结果：`[local project]/results/rf_tuning_yellow/final/summary.csv`

**第 6 轮结论（12-08 00:20 整理）：**
- Yellow 7 月出现明显的 MAE–MASE 取舍：叶节点越小 MAE 越低（叶节点 5：2.310），叶节点越大 MASE 越低（叶节点 50：0.878，但 MAE +4.7%）。MAE 由高需求区域主导；MASE 按区域的季节基线缩放，低需求区域的误差影响更大，小叶节点在这些区域过拟合。
- 按 MAE（团队规则）选出 `dNone_leaf5_f0.25`，五折 MAE 2.474、MASE 0.961，比第 5 轮沿用 FHVHV 配置（2.477 / 0.977）两项都略好；MASE 仍差于未调参 RF（0.933）和已调参 XGBoost（2.382 / 0.875）。9 月 MASE 1.042。
- 叶节点 10 是折中：7 月 MAE 只高 0.4%，MASE 低 3.7%（0.906）。

## 第 7 轮：Yellow 叶节点 10 五折复核（notebook 09，输出 `results/rf_tuning_yellow_leaf10/`）

**目的：** 给出 MAE 最优与 MASE 较优两种 Yellow 配置的五折对比，作为报告中的敏感性分析。选参规则不变（MAE），不因此更换最终配置，除非两者 MAE 几乎相同。之后 RF 调参结束。

### 第 7 轮运行记录（自动追加）

## 第 8 轮：自动续调（`rf_autotune.py`，notebook 09 末尾，输出 `results/rf_autotune/`）

**为什么：** 两种服务的 7 月最佳都落在最小的特征比例 0.25 上，只剩"每次分裂用更少的特征"这个方向没试过（不再缩小叶节点：FHVHV 森林已约 4.5 GB）。
**规则：** 用当前最佳叶节点及下一档更大的叶节点，试特征比例 0.2、0.15（之后 0.1、0.05）；7 月 MAE 提升 ≥ 0.3% 才做五折验证；五折 MAE 也提升 ≥ 0.3% 才继续；否则停止；每种服务最多 3 次迭代。决定和结果自动写在下面。

**12-08 00:22 · screen 开始**（第 7 轮：Yellow 叶节点 10（MAE–MASE 折中）7 月复核；待拟合 1/1 次，max_samples=None，n_jobs=-1，CPU 10 核）
- yellow · val_2023_07 · `dNone_leaf10_f0.25_sall_n50` · MAE 2.3183 · RMSE 7.670 · MASE 0.9058 · 拟合 0.3 分钟 · 模型约 283 MB
**screen 小结**（本次运行 0.3 分钟）：
yellow 最佳 `dNone_leaf10_f0.25_sall_n50`：MAE 2.3183，RMSE 7.670，MASE 0.9058（1 折平均）。
详细结果：`[local project]/results/rf_tuning_yellow_leaf10/screen/summary.csv`

**12-08 00:22 · final 开始**（第 7 轮：Yellow 叶节点 10 五折验证（全量行、100 棵树）；待拟合 5/5 次，max_samples=None，n_jobs=-1，CPU 10 核）
- yellow · val_2023_07 · `dNone_leaf10_f0.25_sall_n100` · MAE 2.3132 · RMSE 7.643 · MASE 0.9083 · 拟合 0.5 分钟 · 模型约 566 MB
- yellow · val_2023_08 · `dNone_leaf10_f0.25_sall_n100` · MAE 2.0929 · RMSE 6.686 · MASE 0.9165 · 拟合 0.6 分钟 · 模型约 667 MB
- yellow · val_2023_09 · `dNone_leaf10_f0.25_sall_n100` · MAE 3.0352 · RMSE 10.552 · MASE 1.0254 · 拟合 0.8 分钟 · 模型约 769 MB
- yellow · val_2023_10 · `dNone_leaf10_f0.25_sall_n100` · MAE 2.3558 · RMSE 7.798 · MASE 0.9661 · 拟合 0.9 分钟 · 模型约 837 MB
- yellow · val_2023_11 · `dNone_leaf10_f0.25_sall_n100` · MAE 2.6758 · RMSE 9.067 · MASE 0.9096 · 拟合 1.1 分钟 · 模型约 902 MB
**final 小结**（本次运行 4.1 分钟）：
yellow 最佳 `dNone_leaf10_f0.25_sall_n100`：MAE 2.4946，RMSE 8.349，MASE 0.9452（5 折平均）。
详细结果：`[local project]/results/rf_tuning_yellow_leaf10/final/summary.csv`

**自动调参 · fhvhv：** 起点 叶节点 3、特征比例 0.25，7 月 MAE 11.0912，五折 MAE 11.1014；停止条件：7 月 MAE 提升 < 0.3% 或 3 次迭代。

**12-08 00:26 · screen 开始**（自动调参 fhvhv 第 1 次：叶节点 (3, 5) × 特征比例 [0.2, 0.15]；待拟合 4/4 次，max_samples=None，n_jobs=-1，CPU 10 核）
- fhvhv · val_2023_07 · `dNone_leaf3_f0.2_sall_n50` · MAE 11.0517 · RMSE 21.129 · MASE 0.7194 · 拟合 0.5 分钟 · 模型约 1,325 MB
- fhvhv · val_2023_07 · `dNone_leaf3_f0.15_sall_n50` · MAE 11.0792 · RMSE 21.241 · MASE 0.7197 · 拟合 0.4 分钟 · 模型约 1,323 MB
- fhvhv · val_2023_07 · `dNone_leaf5_f0.2_sall_n50` · MAE 11.1042 · RMSE 21.318 · MASE 0.7195 · 拟合 0.4 分钟 · 模型约 770 MB
- fhvhv · val_2023_07 · `dNone_leaf5_f0.15_sall_n50` · MAE 11.0843 · RMSE 21.371 · MASE 0.7178 · 拟合 0.3 分钟 · 模型约 768 MB
**screen 小结**（本次运行 1.6 分钟）：
fhvhv 最佳 `dNone_leaf3_f0.2_sall_n50`：MAE 11.0517，RMSE 21.129，MASE 0.7194（1 折平均）。
详细结果：`[local project]/results/rf_autotune/fhvhv/iter1/screen/summary.csv`
- fhvhv 第 1 次：`dNone_leaf3_f0.2_sall_n50` 7 月 MAE 11.0517，提升 +0.36%，进入五折验证。

**12-08 00:28 · final 开始**（自动调参 fhvhv 第 1 次：五折验证；待拟合 5/5 次，max_samples=None，n_jobs=-1，CPU 10 核）
- fhvhv · val_2023_07 · `dNone_leaf3_f0.2_sall_n100` · MAE 10.9978 · RMSE 21.070 · MASE 0.7166 · 拟合 0.9 分钟 · 模型约 2,651 MB
- fhvhv · val_2023_08 · `dNone_leaf3_f0.2_sall_n100` · MAE 9.5907 · RMSE 17.917 · MASE 0.6234 · 拟合 1.1 分钟 · 模型约 3,129 MB
- fhvhv · val_2023_09 · `dNone_leaf3_f0.2_sall_n100` · MAE 12.5794 · RMSE 24.475 · MASE 0.7945 · 拟合 1.3 分钟 · 模型约 3,602 MB
- fhvhv · val_2023_10 · `dNone_leaf3_f0.2_sall_n100` · MAE 10.6586 · RMSE 20.690 · MASE 0.6700 · 拟合 1.5 分钟 · 模型约 4,065 MB
- fhvhv · val_2023_11 · `dNone_leaf3_f0.2_sall_n100` · MAE 11.5435 · RMSE 22.382 · MASE 0.7214 · 拟合 1.7 分钟 · 模型约 4,533 MB
**final 小结**（本次运行 6.7 分钟）：
fhvhv 最佳 `dNone_leaf3_f0.2_sall_n100`：MAE 11.0740，RMSE 21.307，MASE 0.7052（5 折平均）。
详细结果：`[local project]/results/rf_autotune/fhvhv/iter1/final/summary.csv`
- fhvhv 第 1 次五折 MAE 11.0740，相对之前五折 11.1014 提升不足 0.3%，**停止**（7 月的提升没有在五折上延续）。
**自动调参 · fhvhv 结束：** 最终配置 叶节点 3、特征比例 0.25，五折 MAE 11.1014。

**自动调参 · yellow：** 起点 叶节点 5、特征比例 0.25，7 月 MAE 2.3095，五折 MAE 2.4744；停止条件：7 月 MAE 提升 < 0.3% 或 3 次迭代。

**12-08 00:34 · screen 开始**（自动调参 yellow 第 1 次：叶节点 (5, 10) × 特征比例 [0.2, 0.15]；待拟合 4/4 次，max_samples=None，n_jobs=-1，CPU 10 核）
- yellow · val_2023_07 · `dNone_leaf5_f0.2_sall_n50` · MAE 2.2919 · RMSE 7.563 · MASE 0.9299 · 拟合 0.3 分钟 · 模型约 520 MB
- yellow · val_2023_07 · `dNone_leaf5_f0.15_sall_n50` · MAE 2.2936 · RMSE 7.581 · MASE 0.9405 · 拟合 0.2 分钟 · 模型约 522 MB
- yellow · val_2023_07 · `dNone_leaf10_f0.2_sall_n50` · MAE 2.3136 · RMSE 7.681 · MASE 0.9086 · 拟合 0.3 分钟 · 模型约 286 MB
- yellow · val_2023_07 · `dNone_leaf10_f0.15_sall_n50` · MAE 2.3133 · RMSE 7.680 · MASE 0.9138 · 拟合 0.2 分钟 · 模型约 285 MB
**screen 小结**（本次运行 1.1 分钟）：
yellow 最佳 `dNone_leaf5_f0.2_sall_n50`：MAE 2.2919，RMSE 7.563，MASE 0.9299（1 折平均）。
详细结果：`[local project]/results/rf_autotune/yellow/iter1/screen/summary.csv`
- yellow 第 1 次：`dNone_leaf5_f0.2_sall_n50` 7 月 MAE 2.2919，提升 +0.76%，进入五折验证。

**12-08 00:35 · final 开始**（自动调参 yellow 第 1 次：五折验证；待拟合 5/5 次，max_samples=None，n_jobs=-1，CPU 10 核）
- yellow · val_2023_07 · `dNone_leaf5_f0.2_sall_n100` · MAE 2.2850 · RMSE 7.538 · MASE 0.9293 · 拟合 0.6 分钟 · 模型约 1,040 MB
- yellow · val_2023_08 · `dNone_leaf5_f0.2_sall_n100` · MAE 2.0798 · RMSE 6.619 · MASE 0.9271 · 拟合 0.7 分钟 · 模型约 1,224 MB
- yellow · val_2023_09 · `dNone_leaf5_f0.2_sall_n100` · MAE 2.9422 · RMSE 10.097 · MASE 1.0383 · 拟合 0.8 分钟 · 模型约 1,411 MB
- yellow · val_2023_10 · `dNone_leaf5_f0.2_sall_n100` · MAE 2.3367 · RMSE 7.709 · MASE 0.9760 · 拟合 0.9 分钟 · 模型约 1,537 MB
- yellow · val_2023_11 · `dNone_leaf5_f0.2_sall_n100` · MAE 2.6399 · RMSE 8.955 · MASE 0.9210 · 拟合 1.0 分钟 · 模型约 1,658 MB
**final 小结**（本次运行 4.2 分钟）：
yellow 最佳 `dNone_leaf5_f0.2_sall_n100`：MAE 2.4567，RMSE 8.184，MASE 0.9583（5 折平均）。
详细结果：`[local project]/results/rf_autotune/yellow/iter1/final/summary.csv`
- yellow 第 1 次五折 MAE 2.4567（之前 2.4744），确认提升，继续。

**12-08 00:40 · screen 开始**（自动调参 yellow 第 2 次：叶节点 (5, 10) × 特征比例 [0.15, 0.1]；待拟合 4/4 次，max_samples=None，n_jobs=-1，CPU 10 核）
- yellow · val_2023_07 · `dNone_leaf5_f0.15_sall_n50` · MAE 2.2936 · RMSE 7.581 · MASE 0.9405 · 拟合 0.3 分钟 · 模型约 522 MB
- yellow · val_2023_07 · `dNone_leaf5_f0.1_sall_n50` · MAE 2.3465 · RMSE 7.946 · MASE 0.9537 · 拟合 0.1 分钟 · 模型约 482 MB
- yellow · val_2023_07 · `dNone_leaf10_f0.15_sall_n50` · MAE 2.3133 · RMSE 7.680 · MASE 0.9138 · 拟合 0.2 分钟 · 模型约 285 MB
- yellow · val_2023_07 · `dNone_leaf10_f0.1_sall_n50` · MAE 2.3954 · RMSE 8.197 · MASE 0.9549 · 拟合 0.1 分钟 · 模型约 253 MB
**screen 小结**（本次运行 0.8 分钟）：
yellow 最佳 `dNone_leaf5_f0.15_sall_n50`：MAE 2.2936，RMSE 7.581，MASE 0.9405（1 折平均）。
详细结果：`[local project]/results/rf_autotune/yellow/iter2/screen/summary.csv`
- yellow 第 2 次：最佳 `dNone_leaf5_f0.15_sall_n50` 7 月 MAE 2.2936，相对当前最佳 2.2919 提升 -0.07%，低于 0.3%，**停止**。
**自动调参 · yellow 结束：** 最终配置 叶节点 5、特征比例 0.2，五折 MAE 2.4567。

**第 7–8 轮结论与 RF 定稿（12-08 00:55 整理）：**
- 第 7 轮（Yellow 叶节点 10，五折）：MAE 2.495、MASE 0.945。对比叶节点 5（特征比例 0.25）的 2.474 / 0.961：MAE +0.8%，MASE −1.6%。7 月看到的取舍（+0.4% / −3.7%）在五折上变小了，因此继续按 MAE 选叶节点 5。
- 第 8 轮 FHVHV：特征比例 0.2 在 7 月提升 0.36%，五折 MAE 11.074（之前 11.101，−0.25%），未达到 0.3% 的继续门槛，自动停止。不过 0.2 在五折的每一折都略好，MASE 也略低（0.705 vs 0.707），拟合成本相同。按"五折 MAE 最低"的选参规则，**最终采用特征比例 0.2**（停止规则只决定是否继续搜索，不改变在已验证配置中按 MAE 选择）。
- 第 8 轮 Yellow：特征比例 0.2 在 7 月提升 0.76%，五折 MAE 2.457（之前 2.474，−0.7%）确认；再降到 0.15 / 0.1 变差，自动停止。
- 搜索在两种服务上都已到达"提升 < 0.3%"的区域，RF 调参结束。

**最终 RF 配置（全量行、深度不限、100 棵树、整数编码，五折验证分数，不是测试成绩）：**

| 服务 | 叶节点最小样本 | 特征比例 | MAE | RMSE | MASE | 每折拟合 | 森林大小 |
|---|---|---|---|---|---|---|---|
| FHVHV | 3 | 0.2 | 11.074 | 21.307 | 0.705 | 0.9–1.7 分钟 | 2.7–4.5 GB |
| Yellow | 5 | 0.2 | 2.457 | 8.184 | 0.958 | 0.6–1.0 分钟 | 1.0–1.7 GB |

结果目录：FHVHV `results/rf_autotune/fhvhv/iter1/final/`，Yellow `results/rf_autotune/yellow/iter1/final/`（每折 `predictions.parquet`、`feature_importance.csv`）。

**与其他版本对比（五折 MAE / MASE）：**
- FHVHV：未调参 RF 11.656 / 0.748 → 最终 11.074 / 0.705（MAE −5.0%）；已调参 XGBoost 10.610 / 0.679（RF 高 4.4%）。
- Yellow：未调参 RF 2.586 / 0.933 → 最终 2.457 / 0.958（MAE −5.0%，MASE +2.7%）；已调参 XGBoost 2.382 / 0.875（RF 高 3.1%）。Yellow 的 MASE 没有改善：按 MAE 调参会偏向高需求区域。
- 计算成本：原 one-hot 版本五折约 8 小时；整数编码后 FHVHV 五折约 6.5 分钟（同一台 10 核电脑），且误差更低。
