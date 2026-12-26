import argparse
import json
from importlib import import_module
from itertools import product

import numpy as np
import pandas as pd

from gkx import CACHE, END, FEATURES, OUT, SPECS, START, connect

base = import_module("03_train_models")
bt = import_module("04_backtest_and_plot")
names = ["LightGBM", "LightGBM_Huber", "LightGBM_ExRet_L2", "LightGBM_ExRet_Huber"]
years = range(2017, 2027)


def path(suffix):
    return OUT / ("lgbm_ablation_" + suffix)


def dump(suffix, data):
    path(suffix).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def fit(x, y, vx, vy, huber):
    import lightgbm as lgb
    metric = "huber" if huber else "l2"
    best = np.inf
    for depth, leaves, rate in product((2, 3, 4), (7, 15), (.02, .05)):
        params = dict(max_depth=depth, num_leaves=leaves, learning_rate=rate)
        model = lgb.LGBMRegressor(**params, objective=metric, metric=metric, alpha=.1,
                                  n_estimators=600, subsample=.8, subsample_freq=1,
                                  colsample_bytree=.7, min_child_samples=100, random_state=17,
                                  deterministic=True, force_col_wise=True, n_jobs=8, verbosity=-1)
        model.fit(x, y, eval_set=[(vx, vy)], callbacks=[lgb.early_stopping(30, verbose=False)])
        loss = model.best_score_["valid_0"][metric]
        if loss < best:
            best = loss
            winner = model.booster_, dict(params, iterations=model.best_iteration_, loss=loss)
    return winner


def train():
    panel = pd.read_parquet(CACHE / "panel.parquet").sort_index()
    assert panel.index.is_unique and panel.index.levels[0].size == 192
    relative = panel[["y"]].copy()
    relative["y"] -= panel.groupby(level=0).y.transform("mean")
    for year in years:
        train, valid, test, bounds = base.split(panel, year)
        ex, ev, _, _ = base.split(relative, year)
        assert train.index.equals(ex.index) and valid.index.equals(ev.index)
        x, vx, tx = [np.ascontiguousarray(p[FEATURES], dtype="float32") for p in (train, valid, test)]
        assert all(np.isfinite(a).all() for a in (x, vx, tx))
        pred = test[["float_cap", "y"]].copy()
        info = dict(bounds=bounds)
        for name in names[1:]:
            t, v = (ex, ev) if "ExRet" in name else (train, valid)
            model, info[name] = fit(x, t.y.to_numpy(), vx, v.y.to_numpy(), name.endswith("Huber"))
            pred[name] = model.predict(tx, num_threads=8)
            print(year, name, info[name], flush=True)
        assert np.isfinite(pred[names[1:]]).all().all()
        realized = test.y.notna()
        z = tx[realized].copy()
        ps = [pred.loc[realized, names[-1]].to_numpy()]
        for j in range(len(FEATURES)):
            col = z[:, j].copy()
            z[:, j] = 0
            ps.append(model.predict(z, num_threads=8))
            z[:, j] = col
        _, ic, _ = base.evaluate(test.loc[realized], np.column_stack(ps))
        info["vip"] = (ic[:, :1]-ic[:, 1:]).sum(0).tolist()
        dump(f"{year}.json", info)
        pred.to_parquet(path(f"{year}.parquet"))


def predictions():
    pred = pd.concat(pd.read_parquet(path(f"{y}.parquet")) for y in years)
    main = pd.read_parquet(CACHE / "predictions.parquet")
    pd.testing.assert_frame_equal(pred[["float_cap", "y"]], main[["float_cap", "y"]])
    return pred.assign(LightGBM=main.LightGBM)


def read(suffix):
    return json.loads(path(suffix).read_text())


def backtest():
    before = read("quota.json")
    pred = predictions()
    qz = connect()
    data = qz.load_backtest_data()
    prices = data.data["close_price"].loc[START:END]
    days = prices.index
    periods = pd.to_datetime(days).to_period("M")
    assert days[0] == START and days[-1] == END and len(periods.unique()) == 120
    daily = pd.DataFrame(index=days[1:])
    turnover = {}
    bt.MODELS = names[1:]
    for key, monthly, free in bt.targets(pred[["float_cap", "y", *names[1:]]]):
        assert monthly.columns.isin(prices.columns).all() and monthly.min().min() >= 0
        assert np.allclose(monthly.sum(axis=1), 1)
        assert (pd.to_datetime(monthly.index).to_period("M")+1).equals(periods.unique())
        w = monthly.set_axis(periods.unique()).reindex(periods).set_axis(days)
        res = qz.backtest_strategy(w, data, START, END, output_dir=OUT,
                                   plot_filename="lgbm_ablation_"+key, benchmark="000300",
                                   total_money=1e8, plot=None, sizing_mode="current_equity",
                                   fee=0 if free else .0001, rule_fee=0 if free else .0005)
        dr = res.daily_return
        assert days[1:].equals(dr.index) and np.isfinite(dr).all()
        daily[key] = dr
        turnover[key] = monthly.diff().abs().sum().sum()/len(dr)
        print(key, (1+dr).prod(), flush=True)
    assert daily.shape[1] == 39
    daily.to_csv(path("daily.csv"), index_label="date")
    after = int(qz.get_quota()["available_bytes"])
    print("配额差", before-after)
    dump("sdk.json", dict(before=before, after=after, turnover=turnover))
    assert before == after


def report():
    main = json.loads((OUT / "gkx_summary.json").read_text())
    sdk = read("sdk.json")
    assert sdk["before"] == sdk["after"]
    info = {y: read(f"{y}.json") for y in years}
    vip = pd.DataFrame(SPECS).set_index("name")[["label", "category"]]
    vip["drop"] = np.sum([v.pop("vip") for v in info.values()], axis=0)/119
    positive = vip["drop"].clip(lower=0)
    vip["share"] = positive/positive.sum()
    vip.sort_values("drop", ascending=False, inplace=True)
    families = vip.groupby("category").share.sum().to_dict()
    p = predictions().dropna(subset=["y"])
    months = pd.PeriodIndex(p.index.get_level_values(0).unique(), freq="M")+1
    assert months.equals(pd.period_range("201701", "202611", freq="M"))
    assert len(p) == main["evaluated"]
    _, ic, const = base.evaluate(p, p[names].to_numpy(dtype=float))
    centered = p[["y", *names]] - p.groupby(level=0)[["y", *names]].transform("mean")
    r2 = 1-centered[names].sub(centered.y, axis=0).pow(2).sum()/centered.y.pow(2).sum()
    r = pd.read_csv(path("daily.csv"), index_col=0, float_precision="round_trip")
    old = pd.read_csv(OUT / "sdk_daily.csv", index_col=0, float_precision="round_trip")
    assert r.index.equals(old.index) and len(r) == main["days"]
    r = r.join(old.filter(regex="^LightGBM_D|^LightGBM_VW|^(NN3|Lasso)_VW$"))
    r.index = r.index.astype(str)
    monthly = (1+r).groupby(r.index.str[:6]).prod()-1
    for m in names:
        r[m+"_LS"] = r[m+"_D10"]-r[m+"_D1"]
    nav = (1+r).cumprod()
    nav.loc[START] = 1.
    nav.sort_index(inplace=True)
    assert np.isfinite(nav).all().all()
    nav.to_csv(path("nav.csv"), index_label="date")
    metrics = {k: bt.stats(r[k], nav[k]) for k in r}
    turns = {**main["turnover"], **sdk["turnover"]}
    comparison, groups, costs, iterations = {}, {}, {}, {}
    for j, m in enumerate(names):
        it = [main["iterations"][str(y)][m] if not j else info[y][m]["iterations"] for y in years]
        iterations[m] = it
        row = comparison[m] = dict(RankIC=ic[:, j].mean(), ICIR=ic[:, j].mean()/ic[:, j].std(ddof=1),
                                    win=(ic[:, j]>0).mean(), constant_months=int(const[:, j].sum()),
                                    R2_ex=r2[m], one_round=it.count(1))
        for label, suffix in [("EW", "_D10"), ("VW", "_VW")]:
            key = m+suffix
            net, free = metrics[key], metrics[key+"_free"]
            row.update({label+"_"+k: net[k] for k in ("cagr", "mdd", "sharpe")})
            costs[key] = dict(gross=free["cagr"], net=net["cagr"], turnover=turns[key],
                              annual_pp=100*(free["cagr"]-net["cagr"]), total_pp=100*(free["total"]-net["total"]))
        rates = pd.Series({f"D{i}": metrics[f"{m}_D{i}"]["cagr"] for i in range(1, 11)})
        ls = m+"_LS"
        groups[m] = dict(D10=rates.iloc[-1], best=rates.idxmax(), best_cagr=rates.max(),
                         monotonicity=np.corrcoef(np.arange(10), rates.rank())[0, 1],
                         increasing=int((rates.diff()>0).sum()), LS=metrics[ls]["cagr"],
                         sharpe=metrics[ls]["sharpe"], daily_t=bt.t_stat(r[ls]),
                         monthly_t=bt.t_stat(monthly[m+"_D10"]-monthly[m+"_D1"]))
    for key, value in comparison[names[0]].items():
        if key in main["comparison"][names[0]]:
            np.testing.assert_allclose(value, main["comparison"][names[0]][key], atol=1e-12)
    summary = dict(start=START, end=END, days=len(r), complete_months=len(months), evaluated=len(p),
                   before=sdk["before"], after=sdk["after"], used=0, alpha=.1, training=info,
                   comparison=comparison, iterations=iterations, groups=groups, fees=costs,
                   metrics=metrics, top10=vip.head(10).to_dict("index"), families=families)
    dump("summary.json", summary)
    chart(nav, pd.DataFrame(comparison).T)
    markdown(summary)


def chart(nav, table):
    from figures import canvas, plt, PercentFormatter
    from cjk_plot_helper import save_figure_verified
    fig, (a, b), prop = canvas("LightGBM 的标签与损失函数对照",
                              "左图为最高预测组扣费年化与完整月排序表现    /    右图为前 10% 流通市值加权扣费净值")
    x = np.arange(4)
    for offset, key, label, color in [(-.18, "EW", "等权", "#3167a1"), (.18, "VW", "流通市值加权", "#00877c")]:
        bars = a.bar(x+offset, table[key+"_cagr"], .34, color=color, label=label)
        a.bar_label(bars, labels=[f"{v:.2%}" for v in table[key+"_cagr"]], padding=4, fontsize=9)
    a.set_xticks(x, [f"{s}\nRankIC {v:.4f}" for s, v in zip(
        ["原始 + L2", "原始 + Huber", "去均值 + L2", "去均值 + Huber"], table.RankIC)])
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.margins(y=.22)
    a.axhline(0, color="#8095a7", lw=.8)
    a.legend(ncol=2, loc="upper left")
    for m, label, color in zip([names[0], names[-1], "NN3", "Lasso"],
                               ["LightGBM_L2", names[-1], "NN3", "Lasso"],
                               ["#7f8b95", "#00877c", "#3167a1", "#cb6041"]):
        b.plot(pd.to_datetime(nav.index), nav[m+"_VW"], label=label, color=color, lw=1.5)
    b.legend(loc="upper left")
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)
    save_figure_verified(fig, OUT/"figures"/"fig5_lgbm_rescue_ablation.png", prop, dpi=260)
    plt.close(fig)


def markdown(summary):
    lines = ["# LightGBM 标签与损失对照", "",
             f"配额前后均为 {summary['before']:,} 字节。复用主实验面板和基线，新增因子流量为 0 字节。",
             "2017-01 至 2026-11 共 119 个完整月，312,679 个有效股月。72 项特征缺失填零，沿用主实验市值和成交额筛选。",
             "训练逐年扩展，验证 24 个月，测试 12 个月。相对标签先减当月可观测收益均值，训练再逐月缩尾至 1% 和 99%。",
             "验证不缩尾，L2 用 MSE，Huber 阈值固定为 0.1，按相应损失早停和选参。当月收益均值不进入预测。",
             "R²_ex = 1 − Σ[(y − 月均 y) − (预测 − 月均预测)]² / Σ(y − 月均 y)²。常数月 RankIC 记零，ICIR 未年化。",
             "2017-01-03 初始净值为 1，2017-01-04 至 2026-12-23 计入收益。按 current_equity 撮合，双边佣金万一、卖出印花税万五，无费组仍计红利税。",
             "按代码升序打破并列，D10 为最高预测组，事后最佳按等权年化选取。EW 为等权，VW 为流通市值加权。",
             "", "![四组对照](figures/fig5_lgbm_rescue_ablation.png)"]

    def table(title, data):
        lines.extend(["", "## "+title, "", "|名称|"+"|".join(map(str, data.columns))+"|",
                      "|---|"+"---:|"*len(data.columns)])
        for name, row in data.iterrows():
            cells = [v if isinstance(v, str) else f"{v:.6f}".rstrip("0").rstrip(".") for v in row]
            lines.append(f"|{name}|"+"|".join(cells)+"|")

    c = pd.DataFrame(summary["comparison"]).T
    table("预测指标与停在一轮的年数", c.iloc[:, :6])
    table("扣费年化、最大回撤与夏普（收益和回撤为小数）", c.iloc[:, 6:])
    changes = pd.DataFrame([c.iloc[i]-c.iloc[j] for i, j in [(1,0),(3,2),(2,0),(3,1)]],
                           index=["原始标签改用 Huber", "去均值后改用 Huber", "L2 下去均值", "Huber 下去均值"])
    table("固定另一条件后的变化", changes[["RankIC","EW_cagr","VW_cagr","EW_sharpe","VW_sharpe"]])
    table("最佳迭代轮次", pd.DataFrame(summary["iterations"], index=years))
    table("分组与理论多空", pd.DataFrame(summary["groups"]).T)
    lines.extend(["", "单调性为组号与年化的秩相关，increasing 为相邻上升次数。LS 将每日 D10−D1 复利年化，夏普按 252 日折算。日、月 t 值分别取对应频率的组收益差，未计融券约束。"])
    table("费用拖累（百分点）及日均双边目标换手（不含首次建仓）", pd.DataFrame(summary["fees"]).T)
    table("联合模型置零重要度前十（按月均 RankIC 降幅，正降幅归一化）", pd.DataFrame(summary["top10"]).T)
    table("全部 72 项的特征族占比", pd.DataFrame({"占比": summary["families"]}))
    path("report.md").write_text("\n".join(lines)+"\n")
    print(c.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--stage", choices=["quota", "train", "backtest", "report"])
    args = parser.parse_args()
    if args.demo:
        from demo import run
        run()
    elif args.stage == "train":
        train()
    elif args.stage == "quota":
        dump("quota.json", int(connect().get_quota()["available_bytes"]))
    elif args.stage == "backtest":
        backtest()
    elif args.stage == "report":
        report()
    else:
        parser.error("请指定 --stage 或 --demo")
