import argparse

import numpy as np
import pandas as pd

from gkx import CACHE, CAP, END, FEATURES, FLOAT, INDICES, MARKET, ONLINE, OUT, SPECS


def derived(history, benchmark, turnover):
    close = history.iloc[-1]
    returns = history.pct_change(fill_method=None).iloc[1:]
    market = benchmark.reindex(history.index).pct_change(fill_method=None).iloc[1:]
    if len(returns) != 252 or not np.isfinite(market).all():
        raise ValueError("沪深 300 窗口不完整")
    # 每只股票仅以配对的日收益计算协方差和市场方差。
    paired = returns.notna().mul(market, axis=0).where(returns.notna())
    centered = paired - paired.mean()
    denom = (centered**2).sum()
    beta = (centered * returns).sum() / denom.where(denom > 0)
    return dict(mom_1m=close/history.iloc[-22]-1, mom_3m=close/history.iloc[-64]-1,
                mom_6m=close/history.iloc[-127]-1, mom_12m_1m=history.iloc[-22]/history.iloc[0]-1,
                vol_1m=returns.tail(21).std(skipna=False), vol_3m=returns.tail(63).std(skipna=False),
                beta_252=beta.where(returns.count() >= 120), log_amt_20=np.log(turnover.where(turnover > 0)))


def snapshots():
    calendar = pd.read_csv(CACHE / "calendar.csv", dtype=str).date
    benchmark = pd.read_parquet(CACHE / "index.parquet")[INDICES[0]]
    history, volume = pd.DataFrame(), pd.DataFrame()
    age = pd.Series(dtype=float)
    for q, days in calendar.groupby(pd.to_datetime(calendar).dt.to_period("Q")):
        daily = pd.read_parquet(CACHE / f"market_{q}.parquet").replace([np.inf, -np.inf], np.nan)
        post, close, amount, normal = [daily[k].unstack() for k in MARKET]
        post = post.where(post > 0)
        if list(post.index) != days.tolist():
            raise ValueError(f"行情日期缺失 {q}")
        for month, current in post.groupby(post.index.str[:6]):
            day = current.index[-1]
            age = age.add(current.count(), fill_value=0)
            history = pd.concat([history, current]).tail(253)
            volume = pd.concat([volume, amount.loc[current.index]]).tail(20)
            if not "201012" <= month < END[:6]:
                continue
            raw = pd.concat([pd.read_parquet(CACHE / f"f_{day}_{i}.parquet").loc[day]
                             for i in range(0, len(ONLINE), 15)], axis=1)[ONLINE]
            raw = raw.replace([np.inf, -np.inf], np.nan)
            price = close.loc[day]
            traded = current.loc[day].notna() & price.gt(0) & normal.loc[day].eq(1)
            seasoned = traded & age.reindex(price.index).ge(180)
            cap = raw[CAP].reindex(price.index)
            avg = volume.mean(skipna=False).reindex(price.index)
            valid = seasoned & cap.gt(0) & avg.notna()
            pool = valid & cap.gt(cap[valid].quantile(.30)) & avg.gt(avg[valid].quantile(.20))
            ids = pool[pool].index
            if len(ids) < 10:
                raise ValueError(f"{day} 股票池异常")
            data = raw.reindex(ids).copy()
            for spec in SPECS:
                if spec["mode"] == "close_ratio":
                    k = spec["name"]
                    data[k] = price.loc[ids] / data[k].where(data[k] > 0) - 1
            for k, v in derived(history[ids], benchmark, avg[ids]).items():
                data[k] = v
            data = data[FEATURES].replace([np.inf, -np.inf], np.nan)
            coverage = data.notna().mean()
            ranked = 2*(data.rank(method="average")-1)/(data.count()-1).replace(0, np.nan)-1
            features = ranked.fillna(0.).astype("float32")
            features["float_cap"] = data[FLOAT]
            counts = dict(trading=traded.sum(), seasoned=seasoned.sum(), valid=valid.sum(),
                          pool=len(ids), invalid_float=(~data[FLOAT].gt(0)).sum())
            yield day, features, coverage, counts, current.loc[day]


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    coverage, counts, frames = {}, {}, {}
    prev_day = None
    for day, x, cov, stats, price in snapshots():
        coverage[day], counts[day] = cov, stats
        if prev_day:
            prev = frames[prev_day]
            prev["y"] = price.reindex(prev.index)/prev_price - 1
            counts[prev_day]["labels"] = prev.y.count()
        prev_price = price.reindex(x.index)
        frames[day] = x
        prev_day = day
    if len(frames) != 192 or prev_day != "20261130":
        raise ValueError("信号月数或末日异常")
    counts[prev_day]["labels"] = 0
    pd.DataFrame(counts).T.to_csv(OUT / "pool_monthly.csv", index_label="signal")
    monthly = pd.DataFrame(coverage).T
    monthly.to_csv(OUT / "coverage_monthly.csv", index_label="signal")
    mean = monthly.mean()
    mean.to_csv(OUT / "coverage.csv", index_label="feature")
    print("平均股票数", np.mean([len(x) for x in frames.values()]), "最低覆盖率", mean.idxmin(), mean.min())
    if mean.isna().any() or mean.min() < .4:
        raise SystemExit(f"停下待确认 {mean[~mean.ge(.4)].to_dict()}")
    panel = pd.concat(frames, names=["signal", "ukey"])
    if not panel.index.is_unique or not panel[FEATURES].abs().le(1).all().all():
        raise ValueError("股票月份重复或特征越界")
    panel.to_parquet(CACHE / "panel.parquet")
    print(panel.shape, "已实现标签数", panel.y.count())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    if parser.parse_args().demo:
        from demo import run
        run()
    else:
        build()
