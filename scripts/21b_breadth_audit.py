"""Part 7, Stage 1: audit of the learned-weight result (S2), added after it was seen. Descriptive, not a test.

Asks whether the high Sharpe ratio comes from look-ahead (weights made older), from where the weight sits (equal-weighted
portfolios of stocks), or from concentration. Output: reports/breadth/s2_audit.csv.
"""
from pathlib import Path
import importlib.util
import os
import sys

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import breadth_factors as bf  # noqa: E402
from qmb.rebalance.optimizer import ledoit_wolf  # noqa: E402

spec = importlib.util.spec_from_file_location("stage1", ROOT / "scripts" / "21_breadth_factors.py")
stage1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage1)

returns, year, doc = stage1.load()
eligible = bf.eligibility(returns, year)
start = bf.first_month(eligible)
last = returns.dropna(how="all").index[-1]
returns, eligible = returns.loc[:last], eligible.loc[:last]
r, e = returns.to_numpy(), eligible.to_numpy()
first = returns.index.get_loc(start)
weighting = doc.set_index("Acronym").reindex(returns.columns)["Stock Weight"].astype(str).str.upper().to_numpy()


def learned(mask):
    out = []
    for t in range(first, len(r)):
        kept, begin = bf.estimation_window(r, t, e[t] & mask)
        if len(kept) < 5:
            continue
        window = r[begin:t][:, kept]
        w = bf.tangency_long_only(window.mean(axis=0), ledoit_wolf(window)[0])
        out.append((t, kept, w))
    return out


rows = []
full = learned(np.ones(r.shape[1], bool))
W = np.zeros((len(r) - first, r.shape[1]))
for t, kept, w in full:
    W[t - first, kept] = w
held = np.nan_to_num(r[first:])
base = (W * held).sum(axis=1)
equal = np.nanmean(np.where(e[first:], r[first:], np.nan), axis=1)
rows += [{"item": "learned_sharpe", "value": bf.annual_sharpe(base)}, {"item": "equal_weight_sharpe", "value": bf.annual_sharpe(equal)}]
for lag in (1, 3, 6, 12):
    weights = W[:-lag] * e[first + lag:]
    total = weights.sum(axis=1)
    rows.append({"item": f"learned_sharpe_weights_{lag}_months_older",
                 "value": bf.annual_sharpe((weights * held[lag:]).sum(axis=1) / np.where(total > 0, total, 1))})
rows.append({"item": "average_weight_in_equal_weighted_predictors", "value": float(W[:, weighting == "EW"].sum(axis=1).mean())})
rows.append({"item": "share_of_predictors_equal_weighted", "value": float((weighting == "EW").mean())})
rows.append({"item": "effective_number_of_predictors", "value": float(np.mean(1 / (W ** 2).sum(axis=1)))})
vw = learned(weighting == "VW")
x = np.array([float(w @ r[t, kept]) for t, kept, w in vw])
y = np.array([float(r[t, kept].mean()) for t, kept, _ in vw])
rows += [{"item": "value_weighted_only_months", "value": len(x)}, {"item": "value_weighted_only_predictors", "value": int((weighting == "VW").sum())},
         {"item": "value_weighted_only_learned_sharpe", "value": bf.annual_sharpe(x)},
         {"item": "value_weighted_only_equal_weight_sharpe", "value": bf.annual_sharpe(y)}]
out = pd.DataFrame(rows)
out.to_csv(ROOT / "reports" / "breadth" / "s2_audit.csv", index=False)
print(out.round(3).to_string(index=False))
