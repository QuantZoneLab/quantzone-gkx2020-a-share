import numpy as np
import pandas as pd
from gkx import HERE, MODELS


def run():
    data = pd.read_csv(HERE / "demo_data" / "monthly.csv.gz", dtype={"signal": str})
    rows = []
    for day, group in data.groupby("signal"):
        row = {}
        for model in MODELS:
            ordered = group.sort_values(["rank_"+model, "code"])
            top = ordered.iloc[9*len(ordered)//10:]
            row[model] = top["next_return"].mean()
            if not np.isfinite(row[model]):
                raise ValueError((day, model))
        rows.append(row)
    if len(rows) != 12:
        raise ValueError("演示月份不完整")
    nav = (1 + pd.DataFrame(rows)).cumprod()
    nav.index = pd.PeriodIndex(data.signal.unique(), freq="M")+1
    print("脱敏子样本内最高预测组等权净值（未扣费，按月末收盘价）")
    print(nav.round(5).to_string())
    return nav


if __name__ == "__main__":
    run()
