import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.getenv("GKX_WORK", HERE / "work")).resolve()
CACHE, OUT = WORK / "cache", WORK / "results"
START, END = "20170103", "20261223"
SPECS = json.loads((HERE / "selected_features.json").read_text(encoding="utf-8"))
FEATURES = [s["name"] for s in SPECS]
ONLINE = [s["name"] for s in SPECS if s["mode"] != "derived"]
PV = [s["name"] for s in SPECS if s["pack"] in ("G2", "G4", "G5")]
FIN = [k for k in FEATURES if k not in PV]
MARKET = ["post_close", "Close", "amount", "rq_is_suspended"]
INDICES = ["000300.XSHG", "000906.XSHG", "000985.XSHG"]
MODELS = ["OLS", "Ridge", "Lasso", "LightGBM", "NN3"]
VIP = ["Ridge", "LightGBM", "NN3"]
CAP, FLOAT = "feat_fval_29", "feat_fval_31"
if (len(set(FEATURES)), len(ONLINE), len(PV), len(FIN)) != (72, 64, 46, 26):
    raise ValueError("特征映射表不完整")


def connect():
    import logging
    import quantzone as qz
    from dotenv import dotenv_values
    logging.disable(logging.CRITICAL)
    env = {**dotenv_values(Path(os.getenv("GKX_ENV", HERE / ".env"))), **os.environ}
    url = "https://api.quantzonetech.com"
    if env.get("QUANT_BASE_URL", url).rstrip("/") != url:
        raise SystemExit("仅支持 QuantZone 正式站")
    try:
        qz.init(env["QUANT_ACCESS_KEY"], env["QUANT_SIGN_SECRET"], base_url=url)
    except Exception as exc:
        raise SystemExit(f"SDK 初始化失败 {type(exc).__name__}") from None
    return qz
