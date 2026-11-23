"""Part 7, Stage 3: the three test statistics recomputed with separate code (dense arrays, no use of breadth_stage3 or breadth.account)."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("WRDS_WORK_DIR", Path(os.environ["WRDS_DATA_DIR"]) / "work"))
CACHE = WORK / "stage3_inputs"
OUT = ROOT / "reports" / "breadth"

names = np.load(CACHE / "names.npy")
weekly, costs = np.load(CACHE / "weekly.npy"), np.load(CACHE / "costs.npy")
sched = pd.read_parquet(CACHE / "schedule.parquet")
groups = pd.read_parquet(CACHE / "groups.parquet").query("group == 'big'")[["week", "permno"]]
big = set(zip(groups["week"].to_numpy().tolist(), groups["permno"].to_numpy().tolist()))
del groups


def rank_matrix(file):
    p = pd.read_parquet(WORK / f"pred_{file}.parquet")["pred"].reset_index()
    p = p[[k in big for k in zip(p["week"].to_numpy().tolist(), p["asset"].to_numpy().tolist())]]
    p = p.sort_values(["week", "pred", "asset"], kind="stable")
    n = p.groupby("week")["asset"].transform("size").to_numpy()
    position = p.groupby("week").cumcount().to_numpy() + 1
    first, last = int(p["week"].min()), int(p["week"].max())
    out = np.full((last - first + 1, len(names)), np.nan)
    out[p["week"].to_numpy() - first, np.searchsorted(names, p["asset"].to_numpy())] = (position - 0.5) / n
    return first, out


def net_returns(first, signal, buy, hold):
    h = np.zeros(len(names))
    in_long, in_short = np.zeros(len(names), bool), np.zeros(len(names), bool)
    net = np.zeros(len(signal))
    for t in range(len(signal)):
        ok = np.flatnonzero(~np.isnan(signal[t]))
        n = len(ok)
        w = np.zeros(len(names))
        if n >= 2:
            sorted_ok = ok[np.lexsort((names[ok], signal[t, ok]))]
            k_buy, k_hold = max(1, round(buy * n)), int(np.floor(hold * n + 1e-9))
            top, bottom = np.zeros(len(names), bool), np.zeros(len(names), bool)
            top[sorted_ok[n - k_hold:] if k_hold else []] = True
            bottom[sorted_ok[:k_hold]] = True
            in_long &= top
            in_short &= bottom
            in_long[sorted_ok[n - k_buy:]] = True
            in_short[sorted_ok[:k_buy]] = True
            w[in_long], w[in_short] = 1.0 / in_long.sum(), -1.0 / in_short.sum()
        else:
            in_long[:], in_short[:] = False, False
        r = np.nan_to_num(weekly[first + t], nan=0.0)
        spread = np.abs(w - h) @ (costs[first + t] / 1e4)
        gross = w @ r
        net[t] = gross - spread + w[w < 0].sum() * 50.0 / 1e4 / 52
        h = w * (1.0 + r) / (1.0 + gross) if 1.0 + gross > 0 else w * 0.0
    return net


def sharpe(x):
    return x.mean() / x.std(ddof=1) * np.sqrt(52)


def four_week(a):
    out = np.full_like(a, np.nan)
    out[3:] = (a[:-3] + a[1:-2] + a[2:-1] + a[3:]) / 4.0
    return out


start = {}
books = {}
for key, file in (("ridge", "stocks_ridge"), ("lgbm", "stocks_lgbm"), ("momentum", "momentum")):
    first, ranks = rank_matrix(file)
    start[key] = first
    books[f"{key}_primary"] = net_returns(first, four_week(ranks), 0.10, 0.50)
    if key != "momentum":
        books[f"{key}_base"] = net_returns(first, ranks, 0.20, 0.20)
dates = pd.DatetimeIndex(sched["signal"])[start["ridge"]:start["ridge"] + len(books["ridge_primary"])]
main = dates >= pd.Timestamp("2001-01-01")
s = {k: sharpe(v[main]) for k, v in books.items()}
mine = {"T1": ((s["ridge_primary"] - s["ridge_base"]) + (s["lgbm_primary"] - s["lgbm_base"])) / 2,
        "T2": (s["ridge_primary"] + s["lgbm_primary"]) / 2}
mine["T3"] = mine["T2"] - s["momentum_primary"]
reported = pd.read_csv(OUT / "stage3_tests.csv")["stat"].to_numpy()
gaps = {k: abs(mine[k] - reported[i]) for i, k in enumerate(("T1", "T2", "T3"))}
result = {"weeks": int(main.sum()), "recomputed": mine, "reported_to_5_decimals": dict(zip(("T1", "T2", "T3"), reported.tolist())),
          "largest_gap": float(max(gaps.values())), "agrees_to_stored_precision": bool(max(gaps.values()) <= 5.1e-6)}
(OUT / "stage3_recompute.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
