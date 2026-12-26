import pandas as pd
from gkx import MODELS, OUT


def table(df):
    def fmt(value):
        return f"{value:.6f}" if isinstance(value, float) else str(value)
    rows = [["项目", *map(str, df.columns)], ["---"] + ["---:"]*len(df.columns)]
    rows.extend([str(k), *map(fmt, row)] for k, row in df.iterrows())
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def write_report(s, pool, coverage, images):
    def frame(key):
        return pd.DataFrame.from_dict(s[key], orient="index")
    fees, comp = frame("fees"), frame("comparison")
    contrasts = []
    for tag, label in [("_D10", "等权"), ("_VW", "流通市值加权")]:
        for m in MODELS[3:]:
            for other in MODELS[:3]:
                delta = fees.loc[m+tag] - fees.loc[other+tag]
                contrasts.append(dict(pair=f"{label} {m} − {other}", turnover=delta.turnover,
                                      gross_pp=delta.gross*100, net_pp=delta.net*100,
                                      change_pp=(delta.net-delta.gross)*100))
    pairs = pd.DataFrame(contrasts).set_index("pair")
    reversal = pairs[(pairs.gross_pp > 0) & (pairs.net_pp <= 0)]
    narrowed = pairs[(pairs.gross_pp > 0) & (pairs.change_pp < 0)]
    constants = frame("vip_constant_months")
    affected = constants.loc[constants.any(axis=1)]
    const_table = table(affected) if len(affected) else "全部置零情形的常数截面月数均为 0。"
    top = frame("top15")
    vip = pd.read_csv(OUT / "feature_importance.csv", index_col=0)
    strongest = vip.LightGBM.idxmax()
    body = f"""# GKX 方法在 A 股的样本外检验

2017 年 1 月至 2026 年 11 月共 119 个完整收益月用于预测评价和重要度。2017-01-03 组合净值为 1，2017-01-04 首次建仓。撮合包含 2026-11-30 信号，末期截至 2026-12-23，共 {s['days']} 个日收益。无逐日历史 ST 标记，未按当前名称回溯排除。

QuantZone 0.13.0 可用配额由 {s['before']:,} 降至 {s['after']:,} 字节，消耗 {s['used']:,} 字节。撮合包使用本地已有版本。

样本外月均入池 {s['oos_pool_mean']:.1f} 只，共预测 {s['predictions']:,} 个股月。其中 {s['evaluated']:,} 个股月有完整可用的下月收益，末月 {pool.pool.iloc[-1]:,} 个股月仅用于组合撮合。前 119 个月另有 {int((pool.pool-pool.labels).iloc[-120:-1].sum())} 个股月缺失下月收盘价。

## 预测与最高预测组

初始训练信号为 2010-12 至 2014-11。每年扩展 12 个月，验证信号为前两年对应的 24 个月，截止测试年前一年的 11 月末。只对训练标签逐月按 1% 和 99% 缩尾。缺少下月复权收盘价的股票只从相应的监督学习和预测评价样本中去除，组合买入范围保留当期入池股票。前 191 期有 {int((pool.pool-pool.labels).iloc[:-1].sum())} 个股月缺少标签。最后一期不构造标签。

零基准 R² 采用刊发版式（19），使用月末至次月末个股复权收益。R2_mean 分母改为逐月截面去均值后的平方和。RankIC 为逐月 Spearman 相关系数的算术均值，ICIR 为均值除以样本标准差，未年化。win 为正相关月份占比。EW 为等权，VW 为流通市值加权。收益和回撤使用小数。

{table(comp.loc[MODELS])}

## 常数截面与早停

某月若预测值完全相同，RankIC 计为 0，该月保留在均值、ICIR 与胜率分母中。constant_months 为原始预测的常数月数，含消融模型的结果见下文。[逐月标记](constant_months.csv) 中 1 表示常数。下表列出逐项置零后至少一个模型出现常数截面的特征，未列出的特征均为 0。各列为 119 个月内的次数。

{const_table}

组合分组仍沿用代码升序打破并列的规则。原始预测为常数的月份，分组收益仅反映代码顺序与持仓约束，不能归因于模型的排序能力。

LightGBM 按验证误差选出的最佳迭代轮次如下。PV 仅含量价，FIN 仅含财务。早停等待期为 30 轮。

{table(frame("iterations"))}

## 十分组与理论多空

预测由低到高分为 D1 至 D10，分数并列按代码升序排列。D10 为最高预测组，best 为按全期扣费 CAGR 选出的事后最佳等权组。monotonicity 为组序与年化收益的秩相关，increasing 为九对相邻组中收益递增的对数。LS 将 D10 与 D1 扣费日收益之差复利年化，未计融资融券成本。月度 t 值先对两腿分别复利再取差，包含最后一个部分月。均值相对零的双侧单样本检验未调整自相关。

{table(frame("groups"))}

{table(frame("metrics"))}

初始资金一亿元，月末更新，下月首个交易日起每天输入目标权重，按 current_equity、T+1 撮合。双边佣金万一、卖出印花税万五。收益按日复利，CAGR 按实际自然日数和每年 365.25 天计算，回撤包含初始净值，零利率夏普按 252 日年化。指数为价格指数。年度表按实际覆盖期间复利。

## 费用拖累与换手

无费组保留红利税。total_pp 和 annual_pp 分别为无交易费组减扣费组的累计收益与年化收益差，单位为百分点。turnover 是相邻目标权重绝对变化求和除以收益日数，排除首次建仓与月内价格漂移。

{table(fees)}

两种权重下，非线性模型相对线性模型的年化优势在扣费后缩小的有 {len(narrowed)} 对，其中由领先转为持平或落后的有 {len(reversal)} 对。下表给出日均双边目标换手差、无费和扣费年化差及年化差的变化。换手与费用的共同变化不能单独证明因果关系。

{table(pairs)}

## 特征重要度与消融

在已完结测试月固定模型参数，将单项特征置零。以原模型减置零后模型计算 R² 和 RankIC 降幅。每个模型的正 R² 降幅归一化为 100%，原始有符号降幅见 [72 项完整表](feature_importance.csv)。按有符号 R² 降幅从高到低排名，再取三模型名次均值。

{table(top[["label", "Ridge", "LightGBM", "NN3", "mean_rank", "mean_share"]])}

{table(frame("families"))}

四类占比按模型等权平均。LightGBM 的正向 R² 降幅中，{vip.at[strongest, 'label']}（{strongest}）一项占 {vip.at[strongest, 'LightGBM']:.2%}。特征族占比受单个模型集中度影响，需结合各模型分列和消融结果解读。

PV 为量价 46 项，FIN 为基本面 26 项，各自独立选参。下表及差值按同一股票池、回测区间和成本计算。

{table(comp.drop(index=["OLS", "Lasso", "NN3"]))}

全集减各子集的差值如下。

{table(frame("ablation_gain"))}

## 股票池与覆盖率

当月末复权与未复权收盘价为正、交易标记为 1、累计有效复权收盘价至少 180 天，总市值为正且近 20 日成交额完整。在此截面上同时严格超过总市值 30% 分位及 20 日均成交额 20% 分位。平均每月入池 {pool.pool.mean():.1f} 只。流通市值加权排除缺失或非正权重并重新归一。入池后逐月按平均秩线性映射至 [-1, 1]，缺失特征填零。下表为填补前覆盖率的 192 个月等权均值。

{table(coverage.to_frame("coverage"))}

[逐月股票池](pool_monthly.csv) · [逐月覆盖率](coverage_monthly.csv) · [训练与验证区间](training.csv) · [逐月 RankIC](rankic.csv) · [每日净值](nav.csv)

## 分年度收益

{table(frame("annual").T)}

## 图表

"""
    body += "\n\n".join(f"![{p.stem}](figures/{p.name})" for p in images)
    (OUT / "gkx_report_tables.md").write_text(body+"\n", encoding="utf-8")
