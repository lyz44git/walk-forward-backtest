"""Part 7, Stage 1 (design/breadth_plan.md): the breadth curve across published predictors.

Input (not redistributed, licence CC BY 4.0): data/raw/osap, the October 2026 release of Open Source Asset Pricing
(Chen and Zimmermann): PredictorLSretWide.parquet and SignalDoc.csv.
Usage: python3 scripts/21_breadth_factors.py --step0    counts only, no return statistic
       python3 scripts/21_breadth_factors.py            S1, S2, S3
Outputs (reports/breadth/): step0.json, s1_curve.csv, s1_slope.csv, s2_weights.csv, s3_decay.csv
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import multiprocessing
import os
import sys
import urllib.request

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import breadth_factors as bf  # noqa: E402
from qmb.rebalance.optimizer import ledoit_wolf  # noqa: E402

RAW = ROOT / "data" / "raw" / "osap"
OUT = ROOT / "reports" / "breadth"
BASE = "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/Data-Release-2026.10/"
FILES = {"PredictorLSretWide.parquet": "Portfolios/Full%20Sets%20OP/PredictorLSretWide.parquet", "SignalDoc.csv": "SignalDoc.csv"}
KS = (1, 2, 4, 8, 16, 32, 64)
SLOPE_KS = (1, 2, 4, 8, 16, 32)
DRAWS, BOOT = 1000, 2000
_paths = None


def load():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        if not (RAW / name).exists():
            (RAW / name).write_bytes(urllib.request.urlopen(BASE + remote, timeout=120).read())
    doc = pd.read_csv(RAW / "SignalDoc.csv")
    clear = doc[(doc["Cat.Signal"] == "Predictor") & (doc["Predictability in OP"] == "1_clear")].set_index("Acronym")
    wide = pd.read_parquet(RAW / "PredictorLSretWide.parquet")
    wide.index = pd.PeriodIndex(pd.to_datetime(wide.pop("date")), freq="M")
    wide = wide.sort_index()[clear.index.tolist()].astype(float)
    return wide, clear["Year"].astype(int), doc


def step0():
    returns, year, doc = load()
    eligible = bf.eligibility(returns, year)
    start = bf.first_month(eligible)
    counts = eligible.loc[start:].sum(axis=1)
    last = returns.dropna(how="all").index[-1]
    info = {"release": "2026.10", "predictors_all": int((doc["Cat.Signal"] == "Predictor").sum()), "predictors_clear": len(year),
            "publication_years": [int(year.min()), int(year.max())], "first_return_month": str(returns.dropna(how="all").index[0]),
            "last_return_month": str(last), "sample_start": str(start), "months": int(len(returns.loc[start:last])),
            "ever_eligible": int(eligible.any().sum()), "eligible_at_start": int(counts.iloc[0]),
            "eligible_min": int(counts.loc[:last].min()), "eligible_max": int(counts.loc[:last].max()),
            "eligible_at_end": int(counts.loc[last])}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step0.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))
    return returns.loc[:last], year, eligible.loc[:last], start


def _boot(chunk):
    """Median Sharpe across draws for each k, on a chunk of bootstrap paths; slope of each."""
    out = np.empty(len(chunk))
    for i, path in enumerate(chunk):
        medians = [np.median(bf.annual_sharpe(_paths[k][path], axis=0)) for k in SLOPE_KS]
        out[i] = bf.log_slope(SLOPE_KS, medians)
    return out


def s1(returns, eligible, start):
    global _paths
    r, e = returns.loc[start:].to_numpy(), eligible.loc[start:].to_numpy()
    _paths = {k: bf.random_portfolios(r, e, k, DRAWS, seed=k) for k in KS}
    every = bf.random_portfolios(r, e, r.shape[1], 1, seed=0)[:, 0]
    rows = []
    for k in KS:
        sharpes = bf.annual_sharpe(_paths[k], axis=0)
        rows.append({"k": k, "median_sharpe": np.median(sharpes), "p10": np.quantile(sharpes, 0.1), "p90": np.quantile(sharpes, 0.9),
                     "mean_held": float(np.minimum(e.sum(axis=1), k).mean())})
    rows.append({"k": "all", "median_sharpe": bf.annual_sharpe(every), "p10": bf.annual_sharpe(every), "p90": bf.annual_sharpe(every),
                 "mean_held": float(e.sum(axis=1).mean())})
    curve = pd.DataFrame(rows)
    curve.to_csv(OUT / "s1_curve.csv", index=False)
    point = bf.log_slope(SLOPE_KS, curve["median_sharpe"].iloc[:len(SLOPE_KS)].astype(float))
    paths = bf.bootstrap_indices(len(r), BOOT)
    with ProcessPoolExecutor(max_workers=12, mp_context=multiprocessing.get_context("fork")) as pool:
        slopes = np.concatenate(list(pool.map(_boot, np.array_split(paths, 48))))
    valid = np.isfinite(slopes)
    low, high = np.quantile(slopes[valid], [0.025, 0.975])
    reading = "consistent with 0.5" if low <= 0.5 <= high else ("below 0.5" if high < 0.5 else "above 0.5")
    pd.DataFrame([{"slope": point, "ci_low": low, "ci_high": high, "valid_draws": int(valid.sum()), "months": len(r),
                   "reading": reading}]).to_csv(OUT / "s1_slope.csv", index=False)
    return every


def s2(returns, eligible, start, equal_weight):
    r, e = returns.to_numpy(), eligible.to_numpy()
    first = returns.index.get_loc(start)
    learned, held, fallback = [], [], 0
    for t in range(first, len(r)):
        kept, begin = bf.estimation_window(r, t, e[t])
        window = r[begin:t][:, kept]
        cov, _ = ledoit_wolf(window)
        w = bf.tangency_long_only(window.mean(axis=0), cov)
        if w is None:
            fallback += 1
            w = np.full(len(kept), 1 / len(kept))
        learned.append(float(w @ r[t, kept]))
        held.append(float((w > 1e-4).sum()))
    learned = np.array(learned)
    gap = bf.annual_sharpe(learned) - bf.annual_sharpe(equal_weight)
    idx = bf.bootstrap_indices(len(learned), BOOT)
    draws = bf.annual_sharpe(learned[idx], axis=1) - bf.annual_sharpe(equal_weight[idx], axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    pd.DataFrame([{"months": len(learned), "equal_weight_sharpe": bf.annual_sharpe(equal_weight), "learned_sharpe": bf.annual_sharpe(learned),
                   "difference": gap, "ci_low": low, "ci_high": high, "share_above_zero": float((draws > 0).mean()),
                   "mean_predictors_held": float(np.mean(held)), "months_without_positive_mean": fallback}]).to_csv(OUT / "s2_weights.csv", index=False)


def s3(returns, year):
    table = bf.decay_table(returns, year)
    usable = table[table["mean_before"] > 0]
    pd.DataFrame([{"predictors": len(table), "predictors_positive_before": len(usable), "mean_before": table["mean_before"].mean(),
                   "mean_after": table["mean_after"].mean(), "ratio_of_averages": table["mean_after"].mean() / table["mean_before"].mean(),
                   "median_ratio": float((usable["mean_after"] / usable["mean_before"]).median())}]).to_csv(OUT / "s3_decay.csv", index=False)


def main():
    returns, year, eligible, start = step0()
    if "--step0" in sys.argv:
        return
    every = s1(returns, eligible, start)
    s2(returns, eligible, start, every)
    s3(returns, year)
    pd.set_option("display.width", 200)
    for name in ("s1_curve", "s1_slope", "s2_weights", "s3_decay"):
        print(pd.read_csv(OUT / f"{name}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
