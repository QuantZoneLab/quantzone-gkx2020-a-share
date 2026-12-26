import argparse
import json
from copy import deepcopy
from importlib import import_module
from itertools import product

import numpy as np
import pandas as pd

from gkx import CACHE, END, FEATURES, HERE, INDICES, MODELS, OUT, START, WORK, connect

base = import_module("03_train_models")
bt = import_module("04_backtest_and_plot")
ROOT = WORK / "p0_results"
YEARS = range(2017, 2027)
TREES = ["ExRet_L2", "ExRet_Huber"]
NETS = [f"NN{i}" for i in range(1, 6)]
NEW = ["OLS3_H", "RF", "NN1", "NN2", "NN4", "NN5"]
ALL = ["OLS", "OLS3_H", "Ridge", "Lasso", "RF", "LightGBM", *TREES, *NETS]
KEYS = ["float_cap", "y"]
SMALL = ["feat_fval_29", "feat_fval_18", "mom_12m_1m"]


def path(suffix):
    return ROOT / ("p0_" + suffix)


def dump(suffix, data):
    path(suffix).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def quota(qz, start=False):
    file = path("quota.json")
    prior = json.loads(file.read_text()) if file.exists() else {}
    if prior.get("used", 0) != 0:
        raise SystemExit("配额已变化，停止")
    if not start and not prior:
        raise SystemExit("请先运行 quota")
    now = int(qz.get_quota()["available_bytes"])
    before = prior.get("before", now)
    used = before - now
    dump("quota.json", dict(before=before, after=now, used=used))
    print("配额差（字节）", used, flush=True)
    if used != 0:
        raise SystemExit("配额变化，停止")


def finite(values, key):
    if not np.isfinite(np.asarray(values)).all():
        raise FloatingPointError(f"{key} 出现 NaN/Inf")


def check_months(frame, first, last):
    signals = frame.index.get_level_values(0).unique()
    if not frame.index.is_unique or not pd.PeriodIndex(signals, freq="M").equals(
            pd.period_range(first, last, freq="M")):
        raise ValueError(f"{first} 至 {last} 索引异常")


def old_predictions():
    main = pd.read_parquet(CACHE / "predictions.parquet", columns=KEYS + MODELS)
    tree = pd.concat(pd.read_parquet(OUT / f"lgbm_ablation_{y}.parquet") for y in YEARS)
    pd.testing.assert_frame_equal(main[KEYS], tree[KEYS], check_exact=True)
    check_months(main, "201612", "202611")
    for name in TREES:
        main[name] = tree["LightGBM_" + name]
    finite(main.drop(columns="y"), "既有预测")
    finite(main.y.dropna(), "已实现收益")
    return main


def neural(depth, x, y, vx, vy):
    from models import SEEDS, torch, nn, mse

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensor(z):
        return torch.as_tensor(z, device=device, dtype=torch.float32)

    train_x, target, valid, truth = map(tensor, (x, y, vx, vy))
    widths = (32, 16, 8, 4, 2)[:depth]

    def fit_seed(seed, decay):
        torch.manual_seed(seed)
        layers, columns = [], x.shape[1]
        for units in widths:
            layers.extend([nn.Linear(columns, units), nn.BatchNorm1d(units), nn.ReLU(), nn.Dropout(.2)])
            columns = units
        model = nn.Sequential(*layers, nn.Linear(columns, 1)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=decay)
        best = np.inf
        for epoch in range(1, 101):
            model.train()
            order = torch.randperm(len(x), device=device)
            for idx in order.chunk((len(x)+4095)//4096):
                opt.zero_grad(set_to_none=True)
                loss = (model(train_x[idx]).ravel()-target[idx]).square().mean()
                if not torch.isfinite(loss).item():
                    raise FloatingPointError((depth, seed, decay, epoch, "训练损失"))
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                score = (model(valid).ravel()-truth).square().mean().item()
            finite(score, (depth, seed, decay, epoch))
            if score < best:
                best, when, state = score, epoch, deepcopy(model.state_dict())
            elif epoch - when >= 8:
                break
        model.load_state_dict(state)
        return model, when

    @torch.no_grad()
    def predict(z, members):
        values = tensor(z)
        return torch.stack([m(values).ravel() for m in members]).mean(0).cpu().numpy()

    choices = []
    for decay in (.001, .01):
        nets, epochs = zip(*(fit_seed(s, decay) for s in SEEDS))
        score = mse(vy, predict(vx, nets))
        finite(score, (depth, decay))
        choices.append((score, lambda z, nets=nets: predict(z, nets),
                        dict(widths=widths, weight_decay=decay, epochs=epochs)))
    return min(choices, key=lambda r: r[0])


def fit(name, x, y, vx, vy):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import HuberRegressor

    if name.startswith("NN"):
        return neural(int(name[-1]), x, y, vx, vy)
    if name == "OLS3_H":
        grid = [HuberRegressor(epsilon=1.35, alpha=a, max_iter=2000)
                for a in (0., .0001, .01, 1., 100.)]
    else:
        grid = [RandomForestRegressor(n_estimators=300, max_depth=d, max_features=mf,
                                      min_samples_leaf=200, random_state=17, n_jobs=8)
                for d, mf in product((3, 5), (.2, .4))]
    best = None
    for estimator in grid:
        estimator.fit(x, y)
        score = float(np.mean((vy-estimator.predict(vx))**2))
        finite(score, name)
        if best is None or score < best[0]:
            params = (dict(alpha=estimator.alpha, iterations=int(estimator.n_iter_))
                      if name == "OLS3_H" else dict(max_depth=estimator.max_depth,
                      max_features=estimator.max_features, n_estimators=estimator.n_estimators))
            best = score, estimator.predict, params
    return best


def train():
    from threadpoolctl import threadpool_limits

    panel = pd.read_parquet(CACHE / "panel.parquet").sort_index()
    check_months(panel, "201012", "202611")
    main = old_predictions()
    pd.testing.assert_frame_equal(main[KEYS], panel.loc["20161230":, KEYS], check_exact=True)
    pred = main[KEYS].copy()
    scores = []
    with threadpool_limits(limits=1, user_api="blas"):
        for year in YEARS:
            t, v, test, bounds = base.split(panel, year)
            y, vy = t.y.to_numpy(), v.y.to_numpy()
            for columns, names, dtype in [(SMALL, NEW[:1], "float64"), (FEATURES, NEW[1:], "float32")]:
                x, vx, tx = [np.ascontiguousarray(p[columns], dtype=dtype) for p in (t, v, test)]
                for a in (x, vx, tx, y, vy):
                    finite(a, (year, columns[0]))
                for name in names:
                    loss, predict, params = fit(name, x, y, vx, vy)
                    values = predict(tx)
                    finite(values, (year, name))
                    pred.loc[test.index, name] = values
                    scores.append(dict(year=year, model=name, validation_mse=loss,
                                       params=json.dumps(params), train_start=bounds[0], train_end=bounds[1],
                                       valid_start=bounds[2], valid_end=bounds[3],
                                       test_start=bounds[4], test_end=bounds[5]))
                    print(year, name, loss, params, flush=True)
    finite(pred[NEW], "新增预测")
    pred.to_parquet(path("predictions.parquet"))
    pd.DataFrame(scores).to_csv(path("training.csv"), index=False)


def predictions():
    main = old_predictions()
    new = pd.read_parquet(path("predictions.parquet"))
    pd.testing.assert_frame_equal(main[KEYS], new[KEYS], check_exact=True)
    finite(new[NEW], "新增预测")
    return main.join(new[NEW])[KEYS + ALL]


def read_daily(file):
    frame = pd.read_csv(file, index_col=0, float_precision="round_trip")
    frame.index = frame.index.astype(str)
    finite(frame, file.name)
    return frame


def targets(pred, name):
    groups = {}
    vw = range(1, 11) if name in TREES else ([1] if name in MODELS else [1, 10])
    for day, sample in pred[["float_cap", name]].groupby(level=0):
        ordered = sample.droplevel(0).sort_index().sort_values(name, kind="stable")
        n = len(ordered)
        for i in range(1, 11):
            group = ordered.iloc[n*(i-1)//10:n*i//10]
            if name not in MODELS:
                groups.setdefault(f"EW_D{i}", {})[day] = pd.Series(1/len(group), index=group.index)
            if i in vw:
                cap = group.float_cap[group.float_cap > 0]
                if cap.empty:
                    raise ValueError((day, name, i))
                groups.setdefault(f"VW_D{i}", {})[day] = cap/cap.sum()
    for label, rows in groups.items():
        monthly = pd.DataFrame(rows).T.fillna(0.)
        yield label, monthly, False
        if label in ("EW_D10", "VW_D1", "VW_D10"):
            yield label + "_free", monthly, True


def backtest():
    qz = connect()
    quota(qz)
    pred = predictions()
    data = qz.load_backtest_data()
    quota(qz)
    prices = data.data["close_price"].loc[START:END]
    days = prices.index
    periods = pd.to_datetime(days).to_period("M")
    old = read_daily(OUT / "sdk_daily.csv")
    tree = read_daily(OUT / "lgbm_ablation_daily.csv")
    index = pd.read_parquet(CACHE / "index.parquet").loc[START:END].index
    if not (days.equals(index) and days[1:].equals(old.index) and old.index.equals(tree.index)
            and days.is_unique and days.is_monotonic_increasing and days[0] == START and days[-1] == END):
        raise ValueError("撮合、指数或既有收益日期不同")
    turns = json.loads((OUT / "gkx_summary.json").read_text())["turnover"]
    daily, turnover = {}, {}
    legacy = {f"EW_D{i}": f"D{i}" for i in range(1, 11)}
    legacy.update(EW_D10_free="D10_free", VW_D10="VW", VW_D10_free="VW_free")
    for name in ALL:
        if name in MODELS:
            for label, suffix in legacy.items():
                key = name + "_" + label
                daily[key] = old[name + "_" + suffix]
                turnover[key] = turns[name + "_" + suffix]
        for label, monthly, free in targets(pred, name):
            key = name + "_" + label
            finite(monthly, key)
            if (not monthly.columns.isin(prices.columns).all() or monthly.min().min() < 0
                    or not np.allclose(monthly.sum(axis=1), 1)):
                raise ValueError(key)
            signal_months = pd.to_datetime(monthly.index).to_period("M")+1
            if not signal_months.equals(periods.unique()) or len(monthly) != 120:
                raise ValueError(f"{key} 信号日期不匹配")
            w = monthly.set_axis(signal_months).reindex(periods).set_axis(days)
            finite(w, key)
            res = qz.backtest_strategy(w, data, START, END, output_dir=ROOT, plot_filename=key,
                                       benchmark="000300", total_money=1e8, plot=None,
                                       sizing_mode="current_equity", fee=0 if free else .0001,
                                       rule_fee=0 if free else .0005)
            dr = res.daily_return
            if not dr.index.equals(days[1:]):
                raise ValueError(f"{key} 撮合日期不匹配")
            finite(dr, key)
            if name in TREES and label in legacy:
                cached = tree[f"LightGBM_{name}_{legacy[label]}"]
                np.testing.assert_allclose(dr, cached, atol=1e-12, rtol=0, err_msg=key)
                dr = cached
            daily[key] = dr
            turnover[key] = float(monthly.diff().abs().sum().sum()/len(dr))
            print(key, (1+dr).prod(), flush=True)
        quota(qz)
    if len(daily) != 13*15 + 2*8:
        raise ValueError(len(daily))
    pd.DataFrame(daily).to_csv(path("sdk_daily.csv"), index_label="date")
    dump("turnover.json", turnover)


def stratified(pred, valid):
    rows = []
    for day, realized in valid.groupby(level=0):
        sample = pred.loc[day].sort_index()
        pct = sample.float_cap.rank(pct=True).to_numpy()
        valid_day = realized.droplevel(0).sort_index()
        values = valid_day[ALL].to_numpy(dtype=float)
        y = valid_day.y.to_numpy()
        n = len(y)
        by_size = np.argsort(valid_day.float_cap.to_numpy(), kind="stable")
        size_ic = {}
        for label, lo, hi in [("top30", 7, 10), ("mid40", 3, 7), ("bot30", 0, 3),
                              ("top50", 5, 10), ("bot50", 0, 5)]:
            idx = by_size[n*lo//10:n*hi//10]
            size_ic["cap_"+label] = base.correlations(y[idx], values[idx])[0]
        for j, name in enumerate(ALL):
            result = {k: arr[j] for k, arr in size_ic.items()}
            by_score = np.argsort(values[:, j], kind="stable")
            for label, lo, hi in [("top50", 5, 10), ("bot50", 0, 5),
                                  ("top20", 8, 10), ("bot20", 0, 2)]:
                idx = by_score[n*lo//10:n*hi//10]
                result["pred_"+label] = base.correlations(y[idx], values[idx, j:j+1])[0][0]
            # 持仓按信号日全池形成，不用事后标签筛选股票。
            order = np.argsort(sample[name].to_numpy(), kind="stable")
            for i in range(1, 11):
                group = order[len(order)*(i-1)//10:len(order)*i//10]
                result[f"d{i}_cap_pct"] = pct[group].mean()
            top = sample.iloc[group].sort_values("float_cap", ascending=False)
            weights = top.float_cap/top.float_cap.sum()
            result["vw_top10_weight"] = weights.iloc[:10].sum()
            result["effective_holdings"] = 1/(weights**2).sum()
            rows.append(dict(model=name, signal=day, **result))
    monthly = pd.DataFrame(rows).set_index(["model", "signal"])
    finite(monthly, "分层")
    monthly.to_csv(path("stratified_monthly.csv"))
    return monthly.groupby(level=0).mean().loc[ALL]


def summarize(pred, daily, turns):
    valid = pred.dropna(subset=["y"])
    check_months(valid, "201612", "202610")
    main = json.loads((OUT / "gkx_summary.json").read_text())
    tree = json.loads((OUT / "lgbm_ablation_summary.json").read_text())
    if len(valid) != main["evaluated"] or len(daily) != main["days"]:
        raise ValueError("样本量变化")
    r2, ic, constant = base.evaluate(valid, valid[ALL].to_numpy(dtype=float))
    strat = stratified(pred, valid)
    index = pd.read_parquet(CACHE / "index.parquet").loc[START:END, INDICES[0]]
    if not index.index.equals(daily.index.insert(0, START)):
        raise ValueError("指数与撮合日期不一致")
    monthly = (1+daily).groupby(daily.index.str[:6]).prod()-1
    legs = {"EW_LS_net": ("EW_D10", "EW_D1"), "VW_LS_net": ("VW_D10", "VW_D1"),
            "VW_LS_gross": ("VW_D10_free", "VW_D1_free")}
    spreads = {m+"_"+label: daily[m+"_"+long]-daily[m+"_"+short]
               for m in ALL for label, (long, short) in legs.items()}
    returns = daily.join(pd.DataFrame(spreads)).join(index.pct_change(fill_method=None).iloc[1:])
    nav = (1+returns).cumprod()
    nav.loc[START] = 1.
    nav.sort_index(inplace=True)
    finite(nav, "净值")
    cached = read_daily(OUT / "nav.csv")
    pd.testing.assert_index_equal(nav.index, cached.index, check_names=False)
    metrics = {k: bt.stats(returns[k], nav[k]) for k in returns}
    comparison, deciles = {}, []
    for j, m in enumerate(ALL):
        prefix = m + "_"
        row = comparison[m] = dict(R2=r2[j], RankIC=ic[:, j].mean(),
                                   ICIR=ic[:, j].mean()/ic[:, j].std(ddof=1),
                                   win=(ic[:, j]>0).mean(), constant_months=int(constant[:, j].sum()))
        for label in ("EW_D10", "VW_D10"):
            key = prefix+label
            net, free = metrics[key], metrics[key+"_free"]
            row.update({label+"_"+k: net[k] for k in ("cagr", "mdd", "sharpe")})
            row[label+"_turnover"] = turns[key]
            row[label+"_total_pp"] = 100*(free["total"]-net["total"])
            row[label+"_annual_pp"] = 100*(free["cagr"]-net["cagr"])
        for label, (long, short) in legs.items():
            key = prefix + label
            row.update({label+"_"+k: metrics[key][k] for k in ("cagr", "sharpe")})
            row[label+"_daily_t"] = bt.t_stat(returns[key])
            row[label+"_monthly_t"] = bt.t_stat(monthly[prefix+long]-monthly[prefix+short])
        rates = pd.Series({f"D{i}": metrics[f"{m}_EW_D{i}"]["cagr"] for i in range(1, 11)})
        row.update(best_ew_group=rates.idxmax(), best_ew_cagr=rates.max(),
                   monotonicity=np.corrcoef(np.arange(10), rates.rank())[0, 1],
                   increasing=int((rates.diff()>0).sum()))
        if m in TREES:
            for i, rate in enumerate(rates, 1):
                deciles.append(dict(model=m, group=f"D{i}", EW_cagr=rate,
                                    VW_cagr=metrics[f"{m}_VW_D{i}"]["cagr"],
                                    cap_pct=strat.loc[m, f"d{i}_cap_pct"]))
        if m in MODELS:
            np.testing.assert_allclose(nav[prefix+"VW_D10"], cached[prefix+"VW"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(row["R2"], main["comparison"][m]["R2"], atol=1e-12, rtol=0)
        if m in MODELS + TREES:
            ref = main["comparison"][m] if m in MODELS else tree["comparison"]["LightGBM_"+m]
            np.testing.assert_allclose([row["RankIC"], row["EW_D10_cagr"], row["VW_D10_cagr"]],
                                       [ref["RankIC"], ref["EW_cagr"], ref["VW_cagr"]], atol=1e-12, rtol=0)
    table = pd.DataFrame.from_dict(comparison, orient="index")
    finite(table.drop(columns="best_ew_group"), "模型指标")
    nav.to_csv(path("nav.csv"), index_label="date")
    table.to_csv(path("model_summary.csv"), index_label="model")
    strat.to_csv(path("stratified.csv"), index_label="model")
    groups = pd.DataFrame(deciles)
    groups.to_csv(path("lgbm_deciles_ew_vs_vw.csv"), index=False)
    return table, strat, groups, nav, metrics


def charts(table, strat, groups, nav):
    from figures import canvas, plt, PercentFormatter
    from cjk_plot_helper import save_figure_verified
    from matplotlib.ticker import MaxNLocator

    blue, teal, orange = "#1764a7", "#007e7a", "#c35b27"
    colors = [blue, orange, teal, "#7656ad", "#a27a07", "#426279", "#89939f"]
    images = HERE / "docs" / "images"

    def finish(fig, prop, name):
        for ax in fig.axes:
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d4e5f3", lw=.8)
            ax.tick_params(colors="#35516b", length=0, pad=7)
        print("中文字体", prop.get_file())
        save_figure_verified(fig, images / name, prop, dpi=300, facecolor="#eef7ff")
        plt.close(fig)

    fig, axes, prop = canvas("网络深度与基准模型表现",
                             "左列为流通市值加权 D10 − D1 无交易费夏普，右列为 D10 流通市值加权扣费年化收益率",
                             rows=2, cols=2)
    fig.subplots_adjust(left=.105, wspace=.34, hspace=.39)
    peers = ["OLS3_H", "OLS", "Ridge", "Lasso", "RF", "ExRet_L2"]
    for col, (field, color, fmt) in enumerate([("VW_LS_gross_sharpe", blue, ".2f"),
                                               ("VW_D10_cagr", teal, ".2%")]):
        a, b = axes[:, col]
        vals = table.loc[NETS, field]
        a.plot(NETS, vals, lw=2.5, marker="o", color=color, ms=8)
        a.margins(x=.1, y=.32)
        for i, v in enumerate(vals):
            offset = {0: (-12, 13), 3: (0, -23)}.get(i, (0, 10)) if col else (0, 10)
            a.annotate(format(v, fmt), (i, v), xytext=offset, textcoords="offset points",
                       ha="center", weight="bold", color=color)
        vals = table.loc[peers, field]
        bars = b.barh(peers, vals, color=color, height=.58)
        labels = [format(v, fmt) for v in vals]
        if not col:
            from decimal import Decimal, ROUND_HALF_UP
            labels[0] = str(Decimal(f"{vals.iloc[0]:.3f}").quantize(Decimal(".01"), rounding=ROUND_HALF_UP))
        b.bar_label(bars, labels=labels, padding=6, fontsize=10)
        b.invert_yaxis()
        b.margins(x=.22)
        a.yaxis.set_major_locator(MaxNLocator(5))
        b.axvline(0, lw=.7, color="#7091a9")
        if col:
            a.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            b.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    finish(fig, prop, "fig_a_shallow_learning.png")

    fig, ax, prop = canvas("最高预测组的扣费净值", "按流通市值加权，每月选取预测最高的 10%    /    沪深 300 为价格指数    /    期初净值 1", cols=1)
    fig.subplots_adjust(top=.765)
    for i, name in enumerate(["NN2", "NN3", *TREES, "Lasso", "RF", "沪深 300"]):
        key = INDICES[0] if name == "沪深 300" else name + "_VW_D10"
        ax.plot(pd.to_datetime(nav.index), nav[key], color=colors[i], label=name,
                lw=1.6 if i < 3 else 1.2, ls="--" if name == "沪深 300" else "-")
    ax.legend(ncol=7, loc="lower center", bbox_to_anchor=(.5, 1.01), fontsize=10)
    ax.margins(x=.01)
    finish(fig, prop, "fig_b_models_nav.png")

    fig, axes, prop = canvas("分层排序能力与十分组扣费年化收益率",
                             "上图为 119 个完整月的平均 RankIC，下图为 120 次月度选股的模拟撮合结果    /    D10 为最高预测组",
                             rows=2, cols=2)
    fig.subplots_adjust(hspace=.58, wspace=.22, left=.075)
    for ax, title, fields, labels in [
        (axes[0, 0], "按流通市值分层", ["cap_bot30", "cap_mid40", "cap_top30"],
         ["小盘 30%", "中盘 40%", "大盘 30%"]),
        (axes[0, 1], "按预测值分层", ["pred_bot20", "pred_bot50", "pred_top50", "pred_top20"],
         ["最低 20%", "最低 50%", "最高 50%", "最高 20%"])]:
        for j, m in enumerate(TREES+["NN3"]):
            ax.bar(np.arange(len(fields))+(j-1)*.24, strat.loc[m, fields], .225, color=colors[j], label=m)
        ax.axhline(0, color="#7091a9", lw=.8)
        ax.set_xticks(np.arange(len(fields)), labels)
        ax.set_title(title, loc="left", pad=12, size=12)
        ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1.02, 1.01), fontsize=9,
                  handlelength=1, columnspacing=1)
    for ax, m in zip(axes[1], TREES):
        g = groups.loc[groups.model == m]
        for j, (key, label) in enumerate([("EW_cagr", "等权"), ("VW_cagr", "流通市值加权")]):
            ax.bar(np.arange(10)+(j-.5)*.4, g[key], .38, color=colors[j], label=label)
        ax.axhline(0, color="#7091a9", lw=.8)
        ax.set_xticks(np.arange(10), g.group)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(m, loc="left", pad=12, size=12)
        ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1.01, 1.01), fontsize=10)
    limits = [ax.get_ylim() for ax in axes[1]]
    for ax in axes[1]:
        ax.set_ylim(min(v[0] for v in limits), max(v[1] for v in limits))
    finish(fig, prop, "fig_c_stratified_diagnosis.png")


CORE = ["R2", "RankIC", "EW_D10_cagr", "VW_D10_cagr",
        "VW_LS_gross_sharpe", "VW_LS_net_sharpe", "EW_LS_net_sharpe"]


def markdown(table, strat, groups):
    nets = table.loc[NETS]
    sharp = nets.VW_LS_gross_sharpe
    a, b = (table.loc[m] for m in TREES)
    l, h = (strat.loc[m] for m in TREES)
    lines = ["# 网络深度、十分组收益与市值分层", "",
             "复用 192 个月面板和本地撮合数据，SDK 配额差为 0 字节。特征缺失填零。"
             "按总市值高于 30% 分位、近 20 日日均成交额高于 20% 分位等主实验规则选股。",
             "预测指标使用 2017-01 至 2026-11 的 119 个完整月，剔除缺少下月收益的股月。"
             "零基准 R² 的分母为原始收益平方和，ExRet 预测也直接与原始收益比较。常数月 RankIC 记零，ICIR 未年化。",
             "2017-01-03 初始净值为 1，收益从 2017-01-04 至 2026-12-23，含末月已实现部分。"
             "按股票代码升序打破并列，最高预测组为 D10。流通市值加权记 VW，等权记 EW。",
             "双边佣金万一，卖出印花税万五。无交易费组保留红利税。多空为两组日收益直接相减，"
             "净值按日复利，夏普按 252 日年化。月度 t 值用两组各自月复利收益之差。"
             "扣费多空的两腿均为扣费多头模拟，未计融券成本与可借券限制。",
             "", f"网络中 VW 无交易费多空夏普最高为 {sharp.idxmax()}（{sharp.max():.3f}），"
             f"NN5 与 NN4 相差 {sharp.NN5-sharp.NN4:+.3f}。"
             f"VW 扣费 D10 年化最高为 {nets.VW_D10_cagr.idxmax()}（{nets.VW_D10_cagr.max():.2%}）。",
             "", f"去均值目标下，Huber 比 L2 的全池 RankIC 高 {b.RankIC-a.RankIC:.4f}。"
             f"小、中、大盘分层的差分别为 {h.cap_bot30-l.cap_bot30:+.4f}、"
             f"{h.cap_mid40-l.cap_mid40:+.4f}、{h.cap_top30-l.cap_top30:+.4f}，"
             f"最低和最高两档分别相差 {h.pred_bot20-l.pred_bot20:+.4f} 和 {h.pred_top20-l.pred_top20:+.4f}。",
             f"Huber 相对 L2 的 D10 等权年化变化为 {(b.EW_D10_cagr-a.EW_D10_cagr)*100:+.2f} 个百分点，"
             f"改用市值加权后变化为 {(b.VW_D10_cagr-a.VW_D10_cagr)*100:+.2f} 个百分点。"
             f"D10 前十权重由 {l.vw_top10_weight:.2%} 变为 {h.vw_top10_weight:.2%}，"
             f"有效持股数由 {l.effective_holdings:.1f} 变为 {h.effective_holdings:.1f}。"
             "全池排序给每只股票相同权重，市值加权组合只取最高一档且权重不均。分层差异仅作样本描述。",
             f"两模型从等权切换为流通市值加权，L2 的 D10 年化变化为 {(a.VW_D10_cagr-a.EW_D10_cagr)*100:+.2f} 个百分点，"
             f"Huber 变化为 {(b.VW_D10_cagr-b.EW_D10_cagr)*100:+.2f} 个百分点。"
             f"两者加权效应之差为 {100*((b.VW_D10_cagr-b.EW_D10_cagr)-(a.VW_D10_cagr-a.EW_D10_cagr)):+.2f} 个百分点。"]
    for m in TREES:
        g = groups[groups.model == m].set_index("group")
        lines.append(f"{m} 的 VW 扣费年化在 {g.VW_cagr.idxmax()} 最高（{g.VW_cagr.max():.2%}），"
                     f"D1 为 {g.loc['D1', 'VW_cagr']:.2%}，D10 为 {g.loc['D10', 'VW_cagr']:.2%}。")

    def section(title, frame):
        lines.extend(["", "## "+title, "", "|模型|"+"|".join(frame.columns)+"|",
                      "|---|"+"---:|"*len(frame.columns)])
        for name, row in frame.iterrows():
            cells = [s if isinstance(s, str) else f"{s:.6f}" for s in row]
            lines.append(f"|{name}|"+"|".join(cells)+"|")

    section("模型对照（收益、R²、回撤为小数）", table[CORE])
    section("命中率、常数月与等权事后最佳组", table[["ICIR", "win", "constant_months",
                                      "best_ew_group", "best_ew_cagr", "monotonicity", "increasing"]])
    for leg in ("EW_D10", "VW_D10"):
        section(leg+" 年化、回撤、夏普、日均双边目标换手和费用拖累（百分点）", table.filter(like=leg))
    for leg in ("EW_LS_net", "VW_LS_net", "VW_LS_gross"):
        section(leg+" 年化、夏普与 t 值", table.filter(like=leg))
    section("月均分层 RankIC", strat.filter(regex="^(cap|pred)_"))
    section("信号日持仓市值分位、前十权重及有效持股数", strat[[
        "d1_cap_pct", "d10_cap_pct", "vw_top10_weight", "effective_holdings"]])
    section("两组树模型逐档扣费年化及持仓市值分位", groups.set_index("model"))
    path("report.md").write_text("\n".join(lines)+"\n")


def report():
    account = json.loads(path("quota.json").read_text())
    if account["used"] != 0 or account["before"] != account["after"]:
        raise SystemExit("配额变化，停止")
    daily = read_daily(path("sdk_daily.csv"))
    pred = predictions()
    turns = json.loads(path("turnover.json").read_text())
    table, strat, groups, nav, metrics = summarize(pred, daily, turns)
    summary = dict(start=START, end=END, first_return=daily.index[0], days=len(daily),
                   predictions=len(pred), evaluated=int(pred.y.count()), complete_months=119,
                   signals=120, comparison=table.to_dict("index"), stratified=strat.to_dict("index"),
                   deciles=groups.to_dict("records"), metrics=metrics, turnover=turns, **account)
    dump("summary.json", summary)
    markdown(table, strat, groups)
    charts(table, strat, groups, nav)
    print(table[CORE].to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--stage", choices=["quota", "train", "backtest", "report"])
    args = parser.parse_args()
    if args.demo:
        from demo import run
        run()
    elif args.stage:
        ROOT.mkdir(parents=True, exist_ok=True)
        if args.stage == "quota":
            quota(connect(), start=True)
        elif args.stage == "train":
            train()
        elif args.stage == "backtest":
            backtest()
        else:
            report()
    else:
        parser.error("请指定 --stage 或 --demo")
