import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
from gkx import CACHE, END, INDICES, MARKET, ONLINE, connect

LIMIT = 3_500_000_000
LOG = CACHE / "quota.jsonl"


def request(fn, *args, **kwargs):
    for attempt in range(6):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            if attempt == 5 or code in (400, 401, 402, 403, 404, 422):
                raise SystemExit(f"{fn.__name__} {type(exc).__name__} HTTP {code}") from None
            print(fn.__name__, type(exc).__name__, "重试", attempt + 1, flush=True)
            time.sleep(2**attempt)


def checkpoint(label):
    data = request(qz.get_quota)
    now = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    row = {k: int(v) for k, v in data.items() if k.endswith("_bytes")}
    used = 0
    if LOG.exists():
        prev = json.loads(LOG.read_text().splitlines()[-1])
        used = prev["used"] + prev["available_bytes"] - row["available_bytes"]
        if now[:10] != prev["time"][:10]:
            used += row["daily_quota_bytes"] if label != "start" else prev["daily_used_bytes"]
    row.update(time=now, label=label, used=used)
    with LOG.open("a") as stream:
        print(json.dumps(row), file=stream)
    print(label, "可用", row["available_bytes"], "累计字节", used, flush=True)
    check(used)
    return used


def check(estimate):
    if estimate > LIMIT:
        raise SystemExit(f"停下待确认，预计累计 {estimate:.0f} 字节")


def save(frame, path):
    temp = path.with_suffix(".part")
    frame.to_parquet(temp)
    temp.replace(path)


def dates(frame):
    return pd.to_datetime(frame.date.astype(str)).dt.strftime("%Y%m%d")


def fetch_job(job):
    path, days, names = job
    if path.exists():
        return
    if not 1 <= len(names) <= 15:
        raise ValueError(names)
    df = request(qz.get_factors, factor=names, start_date=days[0], end_date=days[-1])
    df["date"] = dates(df)
    df["ukey"] = df.ukey.astype(str).str[:6].str.zfill(6)
    if set(df.date) != set(days) or not set(df.factor).issubset(names):
        raise ValueError(f"{path.name} 日期或因子名异常 {set(df.factor)} {set(days)-set(df.date)}")
    wide = df.pivot(index=["date", "ukey"], columns="factor", values="value").reindex(columns=names)
    save(wide, path)
    print(path.name, len(wide), flush=True)


def index_year(item):
    year, days = item
    path = CACHE / f"index_{year}.parquet"
    if not path.exists():
        df = request(qz.get_index_daily, INDICES, fields=["close"],
                     start_date=days.iloc[0], end_date=days.iloc[-1])
        df["date"] = dates(df)
        wide = df.pivot(index="date", columns="ukey", values="close")
        save(wide, path)
    return pd.read_parquet(path)


def fetch(pool):
    path = CACHE / "calendar.csv"
    if not path.exists():
        cal = request(qz.get_trading_dates, "20091201", END)
        pd.Series(pd.to_datetime(cal).strftime("%Y%m%d"), name="date").to_csv(path, index=False)
    days = pd.read_csv(path, dtype=str).date
    months = days[~days.str[:6].duplicated(keep="last") & days.between("20101201", "20261130")]
    if (not days.is_monotonic_increasing or not days.is_unique or days.iloc[-1] != END or
            not pd.PeriodIndex(months, freq="M").equals(pd.period_range("201012", "202611", freq="M"))):
        raise ValueError("交易日历异常")
    market = [(CACHE / f"market_{q}.parquet", g.tolist(), MARKET)
              for q, g in days.groupby(pd.to_datetime(days).dt.to_period("Q"))]
    factors = [(CACHE / f"f_{d}_{i}.parquet", [d], ONLINE[i:i+15])
               for d in months for i in range(0, len(ONLINE), 15)]
    # 用最近的完整季度和月末实测各类请求的配额消耗。
    for label, batch, count in [("quarter", market[-2:-1], len(market)), ("month", factors[-5:], len(months))]:
        if not all(p.exists() for p, *_ in batch):
            before = checkpoint(label + "_before")
            list(pool.map(fetch_job, batch))
            after = checkpoint(label)
            rate = max(0, after - before)
            with (CACHE / "rates.jsonl").open("a") as stream:
                print(json.dumps({label: rate}), file=stream)
            check(after + rate * (count - 1))
    rates = {}
    for line in (CACHE / "rates.jsonl").read_text().splitlines():
        rates.update(json.loads(line))
    jobs = [j for j in market + factors if not j[0].exists()]
    def forecast(used):
        n = sum(j[2] == MARKET for j in jobs)
        estimate = used + rates["quarter"] * n + rates["month"] * (len(jobs)-n) / 5
        print("预计总字节", round(estimate), flush=True)
        check(estimate)
    forecast(checkpoint("pilot"))
    indices = pd.concat(pool.map(index_year, days.groupby(days.str[:4]))).reindex(index=days, columns=INDICES)
    needed = indices.loc["20170103":].isna().any(axis=1)
    for day in needed[needed].index:
        data = request(qz.get_index_daily, INDICES, fields=["close"], start_date=day, end_date=day)
        if not dates(data).eq(day).all():
            raise ValueError(day)
        indices.loc[day] = data.set_index("ukey").close.reindex(INDICES)
    if indices.loc["20170103":].isna().any().any() or indices[INDICES[0]].isna().any():
        raise ValueError("指数缺失")
    save(indices, CACHE / "index.parquet")
    while jobs:
        batch, jobs = jobs[:40], jobs[40:]
        list(pool.map(fetch_job, batch))
        forecast(checkpoint("batch"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    if parser.parse_args().demo:
        from demo import run
        run()
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        qz = connect()
        checkpoint("start")
        try:
            with ThreadPoolExecutor(max_workers=5) as pool:
                fetch(pool)
        finally:
            checkpoint("end")
