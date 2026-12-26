# 用 72 项特征预测 A 股下月收益

沿用 Gu、Kelly 与 Xiu（2020）[Empirical Asset Pricing via Machine Learning](https://doi.org/10.1093/rfs/hhaa009) 的年度扩展训练、横截面秩变换和置零分析思路。原文使用美股超额收益、920 列输入和训练样本重要度。本项目使用 A 股月度复权收益、72 项输入及样本外重要度。LightGBM 使用平方损失，与原文含 Huber 损失的提升树存在差异。

## 离线演示

在 Python 3.11 环境安装 numpy 和 pandas 后运行 `python 04_backtest_and_plot.py --demo`。五个脚本的 `--demo` 均直接运行同一个离线示例，无需凭证。示例为 2025 年 12 个持仓月，每月从当期股票池随机抽取 100 只，保留匿名编号、五个主实验模型在子样本中的预测秩和四舍五入后的下月收益。各月编号独立，按预测秩选前 10% 等权计算未扣费月末净值，收益缺失时对可观测股票取均值。示例不含收费因子原值，不训练或调用撮合引擎。

## 完整复现

在 [QuantZone 官网](https://quantzonetech.com) 注册，根据[接入文档](https://quantzonetech.com/docs)配置正式站凭证、数据权限和本地撮合包。将 `.env.example` 复制为 `.env` 并填入凭证，或通过 `GKX_ENV` 指向已有文件。请勿公开凭证或行情、因子缓存。

建议使用 Python 3.11、Noto Sans CJK 字体。若本地尚无撮合包，请先按 SDK 文档准备并核对日期覆盖范围。使用单独环境执行以下命令。

```bash
python -m pip install -r requirements.txt
python 01_fetch_data.py
python 02_build_panel.py
python 03_train_models.py
python 04_backtest_and_plot.py
```

默认输出至本目录的 `work/cache` 和 `work/results`，可设置 `GKX_WORK` 指向独立工作目录。拉取按季度缓存四个日频字段、按年缓存三条指数、按月末每次不超过 15 个因子下载特征。重新运行第一步可续传，缓存仅适用于本版特征与日期。请单独使用账户以便记录流量。配额差实测 1,164,791,688 字节，已复用本地撮合包，未计首次准备撮合包的流量。预计消耗超过 3.5 GB 或任一特征全期平均覆盖率低于 40% 时程序退出。

## 样本外实测

|模型|零基准 R²|月均 RankIC|D10 等权扣费年化|D10 流通市值加权扣费年化|等权事后最佳组|
|---|---:|---:|---:|---:|---:|
| OLS | -0.266% | 0.0897 | 6.41% | 6.88% | D9 |
| Ridge | -0.091% | 0.0972 | 6.12% | 6.79% | D10 |
| Lasso | -0.127% | 0.0927 | 7.24% | 7.05% | D10 |
| LightGBM | -0.740% | 0.0237 | 0.21% | -1.54% | D7 |
| NN3 | 0.020% | 0.0953 | 7.03% | 8.70% | D9 |

完整复现后在 `results/gkx_report_tables.md` 查看逐项覆盖、十分组、费用、重要度及消融结果。`expected_output/expected_metrics.json` 记录参考值，行情版本、浮点计算和硬件可能影响结果。历史数据仅用于方法检验。

## LightGBM 标签与损失对照

完成主实验后，在相同的 `GKX_WORK` 下依次运行以下命令。配额检查与本地撮合使用 SDK 环境。复用 192 个月的面板、基线预测和撮合结果，请保留主实验缓存。

```bash
python 05_lgbm_ablation.py --stage quota
python 05_lgbm_ablation.py --stage train
python 05_lgbm_ablation.py --stage backtest
python 05_lgbm_ablation.py --stage report
```

保持 72 项输入、年度窗口和 12 组参数不变。去均值标签按当月有效个股收益减去截面均值计算，训练集随后按月缩尾。验证集使用相同标签定义且不缩尾。L2 按 MSE 选参和早停，Huber 按固定阈值 0.1 的 Huber 损失选参和早停。收益均值仅用于构造标签和评估。四组 R²_ex 统一比较逐月去均值后的预测与实际收益，分母为去均值实际收益的平方和。

|标签与损失|月均 RankIC|仅选 1 轮的年数|D10 等权扣费年化|流通市值加权扣费年化|事后最佳等权组|
|---|---:|---:|---:|---:|---:|
|原始 + L2|0.0237|4|0.21%|−1.54%|D7|
|原始 + Huber|0.0438|0|1.20%|1.57%|D9|
|去均值 + L2|0.0941|0|5.83%|6.77%|D9|
|去均值 + Huber|0.1111|0|5.77%|2.08%|D9|

在 L2 和 Huber 下，去均值分别提高 RankIC 0.0704 和 0.0672。去均值后改用 Huber，RankIC 再提高 0.0170，市值加权年化却下降 4.69 个百分点。三组对照的 D10 均落后于 D9。

本次追加实验的配额差为 0 字节。完整结果见 `results/lgbm_ablation_report.md`。联合模型逐项置零后，按 119 个月平均 RankIC 的正降幅归一化计算特征占比。换手流动性占 53.79%，其中 5 日换手率均线占全部特征的 23.57%。

## 数据与时点

- G2 使用免费日行情 post_close、Close、amount、rq_is_suspended 和沪深 300、中证 800、中证全指价格指数。G4 K 线量价、G5 均线通道在 T 日 21:00 更新。G6 财务估值与资本结构、G7 盈利与现金流、G8 成长与改善三包采用 PIT 口径，T+1 日 09:30 前更新。按 T 日月末截面计算，次月首个交易日取得数据后输入权重，再下一交易日撮合。
- 每月保留两种收盘价均为正、交易标记等于 1、从 2009 年 12 月起累计有效复权收盘价至少 180 天的股票。总市值为正且最近 20 个交易日成交额完整的股票构成分位数样本。总市值严格高于 30% 分位且日均成交额严格高于 20% 分位才入池。无逐日历史 ST 标记，未以当前名称回溯过滤。
- 四条动态前复权均线使用未复权 Close 除以当日均线再减 1。动量采用复权收盘价，12−1 动量为 21 日前对 252 日前的收益。波动率为日收益样本标准差，Beta 以沪深 300 为参照，至少 120 对日收益。成交额取近 20 日日均值的自然对数。每月各特征按非缺失样本平均秩映射到 [-1, 1]，缺失或无法排名填 0。
- 月末到下月末复权收益为标签。2017 年首次训练使用 2010-12 至 2014-11 信号，验证使用 2014-12 至 2016-11 信号。每年训练集扩展一年，验证集滚动 24 个月。训练标签按月缩尾至 1% 和 99% 分位数，验证与样本外评估使用原始收益。下月末价格缺失的个股不计入拟合和评估，入池和回测选择仅依据当期数据。
- OLS 只用训练集。Ridge、Lasso 各选 13 档惩罚系数。LightGBM 验证 12 种组合，最多 600 棵树，30 轮早停。NN3 采用 32、16、8 个隐藏单元、批归一化、ReLU、20% Dropout 和 AdamW，最多 100 轮，8 轮早停。两档权重衰减各训练 5 个固定种子，按验证集均方误差选择等权预测组合。所有模型均不在验证集上重新拟合。
- 2017-01 至 2026-11 共 119 个完整收益月用于预测指标和重要度。零基准 R² 为 1 减预测误差平方和除以真实收益平方和，参照刊发版式（19）。逐月 RankIC 为 Spearman 相关，ICIR 未年化。逐项置零计算 R² 和 RankIC 降幅，正 R² 降幅归一化，各模型按有符号降幅排名后取平均名次。
- 120 个月末信号含 2026-11-30。十分组从低到高，分数相同按股票代码升序，D10 为最高预测组。流通市值权重剔除无效权重后归一。初始资金一亿元，2017-01-03 净值为 1，次日建仓，2026-12-23 截止。月内每日保持目标权重，按 current_equity 逐日撮合，双边佣金万一、卖出印花税万五。无交易费对照保留红利税。日均双边目标换手不含首次建仓与价格漂移。净值按日复利，CAGR 按实际自然日计算，最大回撤含初始净值，夏普按 252 日年化。

若原始或置零后的预测在当月截面完全相同，RankIC 记为 0，保留该月。原始预测的逐月标记见 `constant_months.csv`，置零后各模型与特征的常数月数见 `feature_importance.csv`，逐年 LightGBM 最佳迭代轮次见 `iterations.csv`。年度预测、选参和置零结果均按年缓存。更换数据、模型参数或计算环境后请指定新的 `GKX_WORK`。

若原始预测为常数，该月组合仍按代码升序分组，不能将其收益解释为有效选股。分组收益来自历史模拟撮合，未验证真实成交。

## 特征清单

raw 表示直接取值后排名，close_ratio 表示均线乖离，derived 表示由免费行情计算。

|包|变量|特征族|含义|处理|
|---|---|---|---|---|
| G2 | mom_1m | 动量反转 | 近21日复权收益率（短期反转） | derived |
| G2 | mom_3m | 动量反转 | 近63日复权收益率 | derived |
| G2 | mom_6m | 动量反转 | 近126日复权收益率 | derived |
| G2 | mom_12m_1m | 动量反转 | 近252日剔除近21日动量（12-1动量） | derived |
| G4 | feat_dtpv_19 | 动量反转 | 20日日均收益率 | raw |
| G4 | feat_dtpv_34 | 动量反转 | 20日上涨力量占比 | raw |
| G4 | feat_dtpv_51 | 动量反转 | 20日高低价相对位置 | raw |
| G4 | feat_dtpv_22 | 动量反转 | 20日阳线天数占比 | raw |
| G4 | feat_dtpv_49 | 动量反转 | 20日最长连阳占比 | raw |
| G4 | feat_dtpv_01 | 动量反转 | 20日向上跳空频率 | raw |
| G4 | feat_tios_02 | 动量反转 | 随机指标 KDJ_K | raw |
| G4 | feat_tios_26 | 动量反转 | 10日相对强弱 RSI10 | raw |
| G4 | feat_tios_40 | 动量反转 | 20日乖离率 BIAS20 | raw |
| G5 | feat_tima_51 | 动量反转 | 收盘价相对20日动态均线偏离 | close_ratio |
| G5 | feat_tima_57 | 动量反转 | 收盘价相对60日动态均线偏离 | close_ratio |
| G5 | feat_tima_50 | 动量反转 | 收盘价相对120日动态均线偏离 | close_ratio |
| G5 | feat_tima_52 | 动量反转 | 收盘价相对250日动态均线偏离 | close_ratio |
| G5 | feat_tima_64 | 动量反转 | 三重指数平滑变化率 TRIX | raw |
| G2 | vol_1m | 波动风险 | 近21日收益波动率 | derived |
| G2 | vol_3m | 波动风险 | 近63日收益波动率 | derived |
| G2 | beta_252 | 波动风险 | 相对沪深300的252日滚动Beta | derived |
| G4 | feat_dtpv_05 | 波动风险 | 当日振幅 | raw |
| G4 | feat_dtpv_32 | 波动风险 | 10日平均振幅 | raw |
| G4 | feat_dtpv_58 | 波动风险 | 20日平均振幅 | raw |
| G4 | feat_dtpv_02 | 波动风险 | 60日平均振幅 | raw |
| G4 | feat_dtpv_04 | 波动风险 | 20日最大单日真实波幅比 | raw |
| G4 | feat_dtpv_46 | 波动风险 | 20日窄幅整理频率 | raw |
| G4 | feat_tios_56 | 波动风险 | 20日最大回撤 MDD20 | raw |
| G4 | feat_tios_79 | 波动风险 | 60日最大回撤 MDD60 | raw |
| G4 | feat_tios_42 | 波动风险 | 平均趋向指标 ADX | raw |
| G4 | feat_tios_47 | 波动风险 | 梅斯线 MASS | raw |
| G2 | log_amt_20 | 换手流动性 | 20日日均成交额对数 | derived |
| G4 | feat_dtpv_06 | 换手流动性 | 5日/20日复权量比 | raw |
| G4 | feat_dtpv_12 | 换手流动性 | 20日异常放量频率 | raw |
| G4 | feat_dtpv_52 | 换手流动性 | 20日均量/最大量 | raw |
| G4 | feat_dtpv_08 | 换手流动性 | 20日均价下方成交占比 | raw |
| G4 | feat_dtpv_15 | 换手流动性 | 20日量价相关性 | raw |
| G4 | feat_dtpv_35 | 换手流动性 | 20日阴阳线成交量比 | raw |
| G4 | feat_dtpv_45 | 换手流动性 | 20日单位成交额价格冲击（Amihud） | raw |
| G4 | feat_tios_45 | 换手流动性 | 成交量比率 VR | raw |
| G5 | feat_tima_80 | 换手流动性 | 5日换手率均线 VOL5 | raw |
| G5 | feat_tima_76 | 换手流动性 | 20日换手率均线 VOL20 | raw |
| G5 | feat_tima_82 | 换手流动性 | 60日换手率均线 VOL60 | raw |
| G5 | feat_tima_75 | 换手流动性 | 120日换手率均线 VOL120 | raw |
| G5 | feat_tima_20 | 换手流动性 | 5日相对换手率均线 DAVOL5 | raw |
| G5 | feat_tima_19 | 换手流动性 | 20日相对换手率均线 DAVOL20 | raw |
| G6 | feat_fval_29 | 基本面 | 总市值 | raw |
| G6 | feat_fval_31 | 基本面 | 流通A股市值 | raw |
| G6 | feat_fval_18 | 基本面 | 账面市值比 BP（TTM） | raw |
| G6 | feat_fval_04 | 基本面 | 盈市率 EP（TTM） | raw |
| G6 | feat_fval_26 | 基本面 | 销售收益率 SP（TTM） | raw |
| G6 | feat_fval_10 | 基本面 | 现金收益率 CFP（TTM） | raw |
| G6 | feat_fval_20 | 基本面 | 股息率（TTM） | raw |
| G6 | feat_fval_39 | 基本面 | 企业倍数 EV/EBITDA（TTM） | raw |
| G6 | feat_fbal_14 | 基本面 | 资产负债率（TTM） | raw |
| G6 | feat_fbal_44 | 基本面 | 速动比率（TTM） | raw |
| G7 | feat_fopr_24 | 基本面 | 净资产收益率 ROE（TTM） | raw |
| G7 | feat_fopr_34 | 基本面 | 总资产净利率 ROA（TTM） | raw |
| G7 | feat_fopr_36 | 基本面 | 投入资本回报率 ROIC（TTM） | raw |
| G7 | feat_fopr_40 | 基本面 | 销售毛利率（TTM） | raw |
| G7 | feat_fopr_38 | 基本面 | 销售净利率（TTM） | raw |
| G7 | feat_fopr_78 | 基本面 | 总资产周转率（TTM） | raw |
| G7 | feat_fcfl_14 | 基本面 | 经营现金流/负债合计（TTM） | raw |
| G7 | feat_fcfl_16 | 基本面 | 盈余现金保障倍数（TTM） | raw |
| G8 | feat_fyoy_17 | 基本面 | 营业收入同比（TTM） | raw |
| G8 | feat_fyoy_25 | 基本面 | 归母净利同比（TTM） | raw |
| G8 | feat_fyoy_15 | 基本面 | 毛利润同比（TTM） | raw |
| G8 | feat_fyoy_29 | 基本面 | 经营现金流同比（TTM） | raw |
| G8 | feat_fimp_04 | 基本面 | 扣非摊薄ROE季度环比改善 | raw |
| G8 | feat_fimp_13 | 基本面 | 总资产报酬率年度变化 | raw |
| G8 | feat_fgro_54 | 基本面 | ROE增速多窗口合成 | raw |
| G8 | feat_fgro_59 | 基本面 | 归母净利润波动调整增速多窗口合成 | raw |

代码按 MIT 许可发布。该许可不涵盖论文、第三方数据或 SDK。
