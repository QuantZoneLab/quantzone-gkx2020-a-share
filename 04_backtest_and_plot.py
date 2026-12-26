import argparse
import json

import numpy as np
import pandas as pd

from gkx import CACHE, END, INDICES, MODELS, OUT, START, VIP, connect


def targets(pred):
    for model in pred.columns[2:]:
        groups = {}
        for day, sample in pred.groupby(level=0):
            frame = sample.droplevel(0).sort_index().sort_values(model, kind="stable")
            n = len(frame)
            for i in range(10 if model in MODELS else 1):
                j = i if model in MODELS else 9
                group = frame.iloc[n*j//10:n*(j+1)//10]
                groups.setdefault(f"{model}_D{j+1}", {})[day] = pd.Series(1/len(group), index=group.index)
                if j == 9:
                    cap = group.float_cap[group.float_cap > 0]
                    if cap.empty:
                        raise ValueError((model, day))
                    groups.setdefault(model+"_VW", {})[day] = cap / cap.sum()
        for key, rows in groups.items():
            weights = pd.DataFrame(rows).T.fillna(0.)
            yield key, weights, False
            if model in MODELS and key in (model+"_D10", model+"_VW"):
                yield key+"_free", weights, True


def backtest():
    qz = connect()
    bt = qz.load_backtest_data()
    prices = bt.data["close_price"].loc[START:END]
    days = prices.index
    if list(days[:2]) != [START, "20170104"] or days[-1] != END:
        raise ValueError("撮合区间异常")
    periods = pd.to_datetime(days).to_period("M")
    pred = pd.read_parquet(CACHE / "predictions.parquet")
    result = pd.DataFrame(index=days[1:])
    turnover = {}
    for key, monthly, free in targets(pred):
        missing = monthly.columns.difference(prices.columns)
        if len(missing):
            raise ValueError(f"{key} 撮合数据缺少股票 {missing.tolist()}")
        if not np.allclose(monthly.sum(axis=1), 1) or (monthly < 0).any().any():
            raise ValueError(key)
        if monthly.index[0] != "20161230" or not (pd.to_datetime(monthly.index).to_period("M")+1).equals(periods.unique()):
            raise ValueError("信号月份不连续")
        # 扣费和无费对照共用月末信号，转换持仓月时保留原索引。
        monthly = monthly.set_axis(periods.unique())
        w = monthly.reindex(periods).set_axis(days)
        res = qz.backtest_strategy(w, bt, START, END, output_dir=OUT, plot_filename=key,
                                   benchmark="000300", total_money=1e8, plot=None,
                                   sizing_mode="current_equity", fee=0 if free else .0001,
                                   rule_fee=0 if free else .0005)
        dr = res.daily_return
        if not days[1:].equals(dr.index) or not np.isfinite(dr).all():
            raise ValueError(f"{key} 收益日期或数值异常")
        result[key] = dr
        turnover[key] = float(monthly.diff().abs().sum().sum()/len(dr))
        print(key, "净值", round((1+dr).prod(), 6), "日均双边目标换手", turnover[key], flush=True)
    if len(result.columns) != 73:
        raise ValueError(result.shape)
    result.to_csv(OUT / "sdk_daily.csv", index_label="date")
    (OUT / "turnover.json").write_text(json.dumps(turnover, allow_nan=False, indent=2))


def stats(r, nav):
    years = (pd.Timestamp(END)-pd.Timestamp(START)).days/365.25
    return dict(total=nav.iloc[-1]-1, cagr=nav.iloc[-1]**(1/years)-1,
                mdd=(nav/nav.cummax()-1).min(), sharpe=r.mean()/r.std()*np.sqrt(252))


def t_stat(x):
    return x.mean()/x.std()*np.sqrt(len(x))


def report():
    from figures import charts
    from tables import write_report

    r = pd.read_csv(OUT / "sdk_daily.csv", index_col=0, float_precision="round_trip")
    r.index = r.index.astype(str)
    index = pd.read_parquet(CACHE / "index.parquet").loc[START:END, INDICES]
    if not index.index.equals(r.index.insert(0, START)) or index.isna().any().any():
        raise ValueError("指数与撮合日期不同")
    r = r.join(index.pct_change(fill_method=None).iloc[1:])
    monthly = (1+r).groupby(r.index.str[:6]).prod()-1
    for m in MODELS:
        r[m+"_LS"] = r[m+"_D10"] - r[m+"_D1"]
    nav = (1+r).cumprod()
    nav.loc[START] = 1.
    nav.sort_index(inplace=True)
    annual = (1+r).groupby(r.index.str[:4]).prod()-1
    metrics = pd.DataFrame({k: stats(r[k], nav[k]) for k in r}).T
    turns = json.loads((OUT / "turnover.json").read_text())
    costs, groups = {}, {}
    for m in MODELS:
        for key in (m+"_D10", m+"_VW"):
            drag = metrics.loc[key+"_free"] - metrics.loc[key]
            costs[key] = dict(total_pp=100*drag.total, annual_pp=100*drag.cagr,
                              turnover=turns[key], gross=metrics.loc[key+"_free", "cagr"],
                              net=metrics.loc[key, "cagr"])
        rates = metrics.loc[[f"{m}_D{i}" for i in range(1, 11)], "cagr"]
        best = rates.idxmax()
        groups[m] = dict(D10=rates.iloc[-1], best=best.split("_")[-1], best_cagr=rates.max(),
                         monotonicity=np.corrcoef(np.arange(10), rates.rank())[0, 1],
                         increasing=int((rates.diff() > 0).sum()), LS=metrics.loc[m+"_LS", "cagr"],
                         sharpe=metrics.loc[m+"_LS", "sharpe"], daily_t=t_stat(r[m+"_LS"]),
                         monthly_t=t_stat(monthly[m+"_D10"] - monthly[m+"_D1"]))
    costs = pd.DataFrame(costs).T
    groups = pd.DataFrame(groups).T.infer_objects()
    prediction = pd.read_csv(OUT / "prediction_metrics.csv", index_col=0)
    vip = pd.read_csv(OUT / "feature_importance.csv", index_col=0)
    constants = vip[[m+"_constant_months" for m in VIP]].set_axis(VIP, axis=1)
    iterations = pd.read_csv(OUT / "iterations.csv", index_col=0)
    families = pd.read_csv(OUT / "families.csv", index_col=0)
    comparison = prediction.copy()
    for tag, suffix in (("EW", "_D10"), ("VW", "_VW")):
        for metric in ("cagr", "mdd", "sharpe"):
            comparison[tag+"_"+metric] = [metrics.loc[m+suffix, metric] for m in prediction.index]
    ablation = {}
    for m in VIP[:2]:
        for subset in ("PV", "FIN"):
            ablation[m+"_minus_"+subset] = (comparison.loc[m]-comparison.loc[m+"_"+subset]).drop("constant_months")
    differences = pd.DataFrame(ablation).T
    frames = dict(nav=nav, annual=annual, daily=r, metrics=metrics, fees=costs, deciles=groups,
                  comparison=comparison, ablation_gain=differences)
    for name, df in frames.items():
        if not np.isfinite(df.select_dtypes(include="number")).all().all() or df.isna().any().any():
            raise ValueError(name)
        df.to_csv(OUT / (name+".csv"), index_label="date" if name in ("nav", "annual", "daily") else "strategy")
    quota = [json.loads(line) for line in (CACHE / "quota.jsonl").read_text().splitlines()]
    pool = pd.read_csv(OUT / "pool_monthly.csv", index_col=0)
    sample = pool.iloc[-120:]
    cov = pd.read_csv(OUT / "coverage.csv", index_col=0).iloc[:, 0]
    summary = dict(start=START, end=END, first_return=r.index[0], days=len(r), complete_months=119,
                   before=quota[0]["available_bytes"], after=quota[-1]["available_bytes"], used=quota[-1]["used"],
                   pool=pool.mean().to_dict(), coverage=cov.to_dict(), turnover=turns,
                   oos_pool_mean=sample.pool.mean(), predictions=int(sample.pool.sum()),
                   evaluated=int(sample.labels.sum()))
    for name, df in dict(metrics=metrics, fees=costs, groups=groups, comparison=comparison,
                         vip_constant_months=constants, iterations=iterations,
                         annual=annual, ablation_gain=differences, top15=vip.head(15), families=families).items():
        summary[name] = df.to_dict("index")
    (OUT / "gkx_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False))
    images = charts(nav, costs, vip, families, comparison)
    write_report(summary, pool, cov, images)
    print(comparison.to_string(), costs.to_string(), groups.to_string(), sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.demo:
        from demo import run
        run()
    else:
        if not args.report_only:
            backtest()
        report()
