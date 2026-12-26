import argparse
import json

import numpy as np
import pandas as pd

from gkx import CACHE, FEATURES, FIN, MODELS, OUT, PV, SPECS, VIP


def correlations(y, predictions):
    from scipy.stats import rankdata

    actual = rankdata(y)
    ranks = rankdata(predictions, axis=0)
    centered = ranks - ranks.mean(axis=0)
    actual -= actual.mean()
    scale = np.linalg.norm(actual) * np.linalg.norm(centered, axis=0)
    if not np.any(actual):
        raise ValueError("收益截面为常数")
    return np.divide(actual @ centered, scale, out=np.zeros_like(scale), where=scale > 0), scale == 0


def evaluate(frame, predictions):
    y = frame.y.to_numpy()
    sums = np.square(y[:, None]-predictions).sum(axis=0)
    result = 1 - sums / (y @ y)
    ic, constant = zip(*(correlations(y[idx], predictions[idx])
                         for idx in frame.groupby(level=0, sort=True).indices.values()))
    return result, np.stack(ic), np.stack(constant)


def split(panel, year):
    signals = panel.index.get_level_values(0)
    months = signals.unique()
    i = 12 * (year-2011)
    train = panel.loc[signals < months[i-24]].dropna(subset=["y"]).copy()
    valid = panel.loc[(signals >= months[i-24]) & (signals < months[i])].dropna(subset=["y"])
    test = panel.loc[(signals >= months[i]) & (signals <= months[i+11])]
    bounds = []
    for part, n in [(train, i-24), (valid, 24), (test, 12)]:
        dates = part.index.get_level_values(0).unique()
        if len(dates) != n:
            raise ValueError(f"{year} 月数不符")
        bounds += [dates[0], dates[-1]]
    if [s[:6] for s in bounds] != ["201012", f"{year-3}11", f"{year-3}12",
                                     f"{year-1}11", f"{year-1}12", f"{year}11"]:
        raise ValueError(bounds)
    labels = train.groupby(level=0).y
    train["y"] = train.y.clip(labels.transform("quantile", q=.01), labels.transform("quantile", q=.99))
    return train, valid, test, bounds


def run_year(panel, year):
    from models import fit
    train, valid, test, bounds = split(panel, year)
    path = CACHE / f"pred_{year}.parquet"
    cached = path.exists()
    pred = pd.read_parquet(path) if cached else test[["float_cap", "y"]].copy()
    if cached:
        pd.testing.assert_frame_equal(pred[["float_cap", "y"]], test[["float_cap", "y"]])
    score_path = CACHE / f"scores_{year}.csv"
    delta_path = CACHE / f"vip_{year}.csv"
    if cached and score_path.exists() and delta_path.exists():
        return pred, pd.read_csv(delta_path, index_col=0), pd.read_csv(score_path)
    previous = pd.read_csv(score_path).set_index("model") if cached and score_path.exists() else None
    realized = test.y.notna().to_numpy()
    scores, deltas = [], {}
    for suffix, names, methods in [("", FEATURES, MODELS), ("_PV", PV, VIP[:2]), ("_FIN", FIN, VIP[:2])]:
        x, vx, tx = [np.ascontiguousarray(part[names], dtype="float32") for part in (train, valid, test)]
        for model in methods:
            key = model + suffix
            if previous is not None and key not in VIP:
                scores.append(dict(model=key, **previous.loc[key].to_dict()))
                continue
            loss, predict, params = fit(model, x, train.y.to_numpy(), vx, valid.y.to_numpy())
            if cached:
                np.testing.assert_allclose(pred[key], predict(tx), rtol=1e-6, atol=1e-8)
            else:
                pred[key] = predict(tx)
            scores.append(dict(year=year, model=key, validation_mse=loss, params=json.dumps(params),
                               train_start=bounds[0], train_end=bounds[1], valid_start=bounds[2],
                               valid_end=bounds[3], test_start=bounds[4], test_end=bounds[5]))
            print(year, key, loss, params, flush=True)
            if key in VIP:
                # 最后一个未完结持仓月仅生成组合预测。
                z = tx[realized].copy()
                actual = test.loc[realized, ["y"]]
                predictions = [pred.loc[realized, key].to_numpy()]
                for j in range(len(names)):
                    col = z[:, j].copy()
                    z[:, j] = 0.
                    predictions.append(predict(z))
                    z[:, j] = col
                matrix = np.column_stack(predictions).astype(float)
                square_error = ((actual.y.to_numpy()[:, None] - matrix)**2).sum(axis=0)
                _, ic, constant = evaluate(actual, matrix)
                deltas[key+"_constant_months"] = constant[:, 1:].sum(0)
                deltas[key+"_sse"] = square_error[1:]-square_error[0]
                deltas[key+"_ic"] = (ic[:, :1]-ic[:, 1:]).sum(axis=0)
    if not np.isfinite(pred.iloc[:, 2:]).all().all():
        raise ValueError("预测异常")
    delta = pd.DataFrame(deltas, index=FEATURES)
    scores = pd.DataFrame(scores)
    if not cached:
        pred.to_parquet(path)
    scores.to_csv(score_path, index=False)
    delta.to_csv(delta_path, index_label="feature")
    return pred, delta, scores


def report(pred, delta):
    pred.to_parquet(CACHE / "predictions.parquet")
    valid = pred.dropna(subset=["y"])
    keys = pred.columns[2:]
    months = valid.index.get_level_values(0).unique()
    dates = pd.PeriodIndex(months, freq="M") + 1
    if not dates.equals(pd.period_range("201701", "202611", freq="M")):
        raise ValueError("持仓月不完整")
    p = valid[keys].to_numpy(dtype=float)
    r2, ic, constant = evaluate(valid, p)
    pd.DataFrame(constant.astype(int), index=dates, columns=keys).to_csv(OUT / "constant_months.csv", index_label="month")
    y = valid.y.to_numpy()
    mse_base = ((valid.y - valid.groupby(level=0).y.transform("mean"))**2).sum()
    metrics = pd.DataFrame(dict(R2=r2, R2_mean=1-((y[:, None]-p)**2).sum(axis=0)/mse_base,
                                RankIC=ic.mean(0), ICIR=ic.mean(0)/ic.std(0, ddof=1),
                                win=(ic > 0).mean(0), constant_months=constant.sum(0)), index=keys)
    metrics.to_csv(OUT / "prediction_metrics.csv", index_label="model")
    pd.DataFrame(ic, index=dates, columns=keys).to_csv(OUT / "rankic.csv", index_label="month")
    table = pd.DataFrame(SPECS).set_index("name")[["label", "pack", "category"]]
    for model in VIP:
        table[model+"_constant_months"] = delta[model+"_constant_months"]
        table[model+"_R2_drop"] = delta[model+"_sse"] / (y @ y)
        table[model+"_IC_drop"] = delta[model+"_ic"] / len(ic)
        positive = table[model+"_R2_drop"].clip(lower=0)
        table[model] = positive / positive.sum()
        table[model+"_rank"] = table[model+"_R2_drop"].rank(ascending=False)
    table["mean_rank"] = table[[m+"_rank" for m in VIP]].mean(axis=1)
    table["mean_share"] = table[VIP].mean(axis=1)
    table.sort_values(["mean_rank", "mean_share"], ascending=[True, False], inplace=True)
    families = table.groupby("category")[VIP+["mean_share"]].sum()
    if not np.isfinite(table.iloc[:, 3:]).all().all() or not np.isfinite(metrics).all().all():
        raise ValueError("预测统计异常")
    table.to_csv(OUT / "feature_importance.csv")
    table.head(15).to_csv(OUT / "top15.csv")
    families.to_csv(OUT / "families.csv")
    print(metrics.to_string(), table.head(15).to_string(), families.to_string(), sep="\n")


def train():
    from threadpoolctl import threadpool_limits
    panel = pd.read_parquet(CACHE / "panel.parquet").sort_index()
    results = []
    with threadpool_limits(limits=1, user_api="blas"):
        for year in range(2017, 2027):
            result = run_year(panel, year)
            results.append(result)
    pred, delta, scores = zip(*results)
    training = pd.concat(scores)
    training.to_csv(OUT / "training.csv", index=False)
    trees = training[training.model.str.startswith("LightGBM")].copy()
    trees["iterations"] = trees.params.map(lambda p: json.loads(p)["iterations"])
    trees.pivot(index="year", columns="model", values="iterations").to_csv(OUT / "iterations.csv")
    report(pd.concat(pred), sum(delta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    if parser.parse_args().demo:
        from demo import run
        run()
    else:
        train()
