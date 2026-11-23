"""Part 7, Stage 3: design/breadth_stage3_plan.md.

--check  builds the inputs from the Stage 2 data and reproduces Stage 2. No Stage 3 statistic is computed.
--run    needs a passed check and computes the tests and every reported table, once.

Licensed data and stock-level files stay in WRDS_DATA_DIR/work. reports/breadth/ receives aggregates only.
"""
import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd

from qmb import breadth, breadth_stage2 as s2, breadth_stage3 as s3, engine, native, stats

DATA = Path(os.environ["WRDS_DATA_DIR"])
WORK = Path(os.environ.get("WRDS_WORK_DIR", DATA / "work"))
CACHE = WORK / "stage3_inputs"
OUT = ROOT / "reports" / "breadth"
PUBLIC = ROOT / "data" / "raw" / "french_public"
PLAN = ROOT / "design" / "breadth_stage3_plan.md"
PLAN_SHA = "c7523c7c6708a4ab386166ef00a38a7038475bd9cfe7199625028e22fa4f5e54"
ARRAYS = ("weekly", "weekly_mid", "weekly_delay", "costs", "source", "entry_half", "adv")
PRIMARY, BASE = ("big", 4, 0.10, 0.50), ("big", 1, 0.20, 0.20)
STAGE2_RULE = ("stage2", 1, 0.20, 0.20)
MODELS = ("ridge", "lgbm")
FILES = {"ridge": "stocks_ridge", "lgbm": "stocks_lgbm", "momentum": "momentum",
         "accounting_ridge": "accounting_ridge", "accounting_lgbm": "accounting_lgbm"}
BOOT_DRAWS = 50_000
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
G = {}


def prepare():
    if (CACHE / "done.json").exists():
        return
    CACHE.mkdir(exist_ok=True)
    panel = s2.load_daily(DATA)
    panel, _ = s2.attach_delisting(panel, s2.delisting_events(DATA))
    days = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    sched = engine.weekly_schedule(days)
    signal = pd.DatetimeIndex(sched["signal"])
    groups = s2.signal_groups(panel, sched)
    names = np.sort(groups["permno"].unique())
    log("groups", len(groups), "names", len(names))
    fields = {c: s2.wide(panel, c, days, names) for c in ("tret", "bid", "ask", "high", "low", "close", "vol", "prc")}
    del panel
    live, carried = s2.total_return_index(fields["tret"])
    weekly = s2.weekly_returns(live, carried, sched).to_numpy()

    positive = {c: fields[c].where(fields[c] > 0) for c in ("high", "low", "close")}
    quoted = breadth.quoted_spread(fields["bid"], fields["ask"]).reindex(signal).to_numpy()
    estimate = breadth.abdi_ranaldo(positive["high"], positive["low"], positive["close"]).reindex(signal).to_numpy()
    costs = breadth.one_way_cost_bps(np.where(np.isnan(quoted), estimate, quoted))
    source = np.select([~np.isnan(quoted), ~np.isnan(estimate)], [0, 1], 2).astype(np.int8)

    bid, ask, prc = fields["bid"], fields["ask"], fields["prc"]
    relative = (ask - bid) / ((ask + bid) / 2.0)
    valid = (bid > 0) & (ask > bid) & (relative < 0.5)
    entry_half = (relative.where(valid) * 1e4 / 2.0).reindex(pd.DatetimeIndex(sched["entry"])).to_numpy()
    entry_half = np.where(np.isnan(entry_half), np.nan, np.clip(entry_half, breadth.COST_FLOOR_BPS, breadth.COST_CAP_BPS))
    ratio = ((bid + ask) / 2.0 / prc.abs()).where(valid & (prc.abs() > 0))
    at_entry = ratio.reindex(pd.DatetimeIndex(sched["entry"])).to_numpy()
    at_exit = ratio.reindex(pd.DatetimeIndex(sched["exit"])).to_numpy()
    weekly_mid = (1.0 + weekly) * np.nan_to_num(at_exit, nan=1.0) / np.nan_to_num(at_entry, nan=1.0) - 1.0

    position = lambda col: days.get_indexer(pd.DatetimeIndex(sched[col])) + 1
    entry_at, exit_at = position("entry"), position("exit")
    usable = (entry_at < len(days)) & (exit_at < len(days))
    delayed = pd.DataFrame({"entry": days[np.minimum(entry_at, len(days) - 1)], "exit": days[np.minimum(exit_at, len(days) - 1)]})
    weekly_delay = s2.weekly_returns(live, carried, delayed).to_numpy()
    weekly_delay[~usable] = np.nan

    dollar = (fields["vol"] * prc.abs()).where(fields["vol"] > 0)
    adv = dollar.rolling(20, min_periods=10).mean().reindex(signal).to_numpy()

    for name, a in zip(ARRAYS, (weekly, weekly_mid, weekly_delay, costs, source, entry_half, adv)):
        np.save(CACHE / f"{name}.npy", a)
    np.save(CACHE / "names.npy", names)
    groups[["week", "permno", "group"]].to_parquet(CACHE / "groups.parquet")
    sched.to_parquet(CACHE / "schedule.parquet")
    (CACHE / "done.json").write_text(json.dumps({"names": int(len(names)), "weeks": int(len(sched))}))
    log("inputs saved")


def load_inputs(arms):
    names = np.load(CACHE / "names.npy")
    sched = pd.read_parquet(CACHE / "schedule.parquet")
    index = range(len(sched))
    for name in ("weekly", "weekly_mid", "weekly_delay", "costs"):
        G[name] = pd.DataFrame(np.load(CACHE / f"{name}.npy"), index=index, columns=names)
    G["names"], G["sched"] = names, sched
    G["signal"] = pd.DatetimeIndex(sched["signal"])
    groups = pd.read_parquet(CACHE / "groups.parquet")
    key = pd.MultiIndex.from_arrays([groups["week"], groups["permno"]], names=["week", "asset"])
    label = pd.Series(groups["group"].to_numpy(), index=key).sort_index()
    forecasts = {}
    for arm in arms:
        if arm == "reversal":
            continue
        forecasts[arm] = pd.read_parquet(WORK / f"pred_{FILES[arm]}.parquet")["pred"]
    base_index = forecasts[next(iter(forecasts))].index
    if "reversal" in arms:
        forecasts["reversal"] = -pd.read_parquet(WORK / "stocks_X.parquet", columns=["ret_5d"])["ret_5d"].reindex(base_index)
    G["weeks"] = np.arange(base_index.get_level_values(0).min(), base_index.get_level_values(0).max() + 1)
    is_big = label.reindex(base_index).to_numpy() == "big"
    G["forecasts"], G["signals"] = forecasts, {}
    for arm, f in forecasts.items():
        G["signals"][(arm, "stage2", 1)] = s3.percentile_ranks(f)
        G["signals"][(arm, "big", 1)] = s3.percentile_ranks(f[is_big])
    log("forecasts ranked", list(forecasts))


def signal_for(arm, universe, weeks):
    key = (arm, universe, weeks)
    if key not in G["signals"]:
        G["signals"][key] = s3.smoothed_signal(G["signals"][(arm, universe, 1)], weeks)
    return G["signals"][key]


def run_book(task):
    arm, (universe, weeks, buy, hold), kind = task
    targets = s3.band_targets(signal_for(arm, universe, weeks), buy, hold, G["weeks"])
    returns = {"close": G["weekly"], "mid": G["weekly_mid"], "delay": G["weekly_delay"]}[kind]
    return task, breadth.account(targets, returns.loc[G["weeks"]], G["costs"].loc[G["weeks"]])


def run_log(task):
    arm, (universe, weeks, buy, hold) = task
    targets = s3.band_targets(signal_for(arm, universe, weeks), buy, hold, G["weeks"])
    trades = s3.classify_trades(s3.trade_log(targets, G["weekly"].loc[G["weeks"]], G["costs"].loc[G["weeks"]]))
    legs = pd.DataFrame([{"week": w, "n_long": int((t > 0).sum()), "n_short": int((t < 0).sum()),
                          "max_weight": float(t.abs().max()) if len(t) else np.nan} for w, t in targets.items()]).set_index("week")
    return task, trades, legs


def pool_map(fn, tasks, workers=16):
    with mp.get_context("fork").Pool(workers) as pool:
        return list(pool.imap_unordered(fn, tasks, chunksize=1))


# ------------------------------------------------------------------ mechanical checks
def check():
    if hashlib.sha256(PLAN.read_bytes()).hexdigest() != PLAN_SHA:
        raise SystemExit("the plan file does not match its hash")
    prepare()
    arms = ("ridge", "lgbm", "momentum")
    load_inputs(arms)
    stage2 = pd.read_parquet(WORK / "weekly_books.parquet")
    size_table = pd.read_csv(OUT / "stage2_by_size.csv").set_index(["arm", "size_group"])
    names = {"ridge": "stocks_ridge", "lgbm": "stocks_lgbm", "momentum": "momentum"}
    tasks = [(a, STAGE2_RULE, "close") for a in arms] + [(a, BASE, "close") for a in arms]
    books = dict(pool_map(run_book, tasks, 6))
    result = {"check_1_stage2_weekly": {}, "check_2_big_group_table": {}}
    passed = True
    for arm in arms:
        b = books[(arm, STAGE2_RULE, "close")]
        old = stage2[names[arm]]
        common = old.index
        worst = {c: float((b[c].loc[common] - old[c]).abs().max()) for c in ("gross", "cost", "borrow", "net", "turnover", "names")}
        ok = bool(len(b.loc[common]) == len(old) and max(worst.values()) <= 1e-12)
        result["check_1_stage2_weekly"][arm] = {"largest_difference": worst, "passed": ok}
        passed &= ok
        b = books[(arm, BASE, "close")]
        row = size_table.loc[(names[arm], "big")]
        mine = {"gross_sharpe": stats.sharpe(b["gross"]), "net_sharpe": stats.sharpe(b["net"]), "cost_year": b["cost"].mean() * 52,
                "turnover_year": b["turnover"].mean() * 52, "median_positions": float(b["names"].median())}
        gaps = {k: abs(v - float(row[k])) for k, v in mine.items()}
        ok = bool(max(gaps.values()) <= 5.1e-5)
        result["check_2_big_group_table"][arm] = {"largest_difference": float(max(gaps.values())), "passed": ok}
        passed &= ok
    result["passed"] = bool(passed)
    result["plan_sha256"] = PLAN_SHA
    (OUT / "stage3_checks.json").write_text(json.dumps(result, indent=1))
    log(json.dumps(result, indent=1))
    if not passed:
        raise SystemExit("mechanical check failed")


# ------------------------------------------------------------------ results
def sharpe_draws(x, idx):
    s = x[idx]
    return s.mean(axis=1) / s.std(axis=1, ddof=1) * np.sqrt(52)


def nw_alpha(y, X, lags=4):
    A = np.column_stack([np.ones(len(y)), X])
    inv = np.linalg.inv(A.T @ A)
    b = inv @ A.T @ y
    u = (y - A @ b)[:, None] * A
    S = u.T @ u
    for L in range(1, lags + 1):
        H = u[L:].T @ u[:-L]
        S += (1 - L / (lags + 1)) * (H + H.T)
    return b[0] * 52, b[0] / np.sqrt((inv @ S @ inv)[0, 0])


def summary(b, name=None):
    return {"gross_sharpe": stats.sharpe(b["gross"]), "net_sharpe": stats.sharpe(b["net"]),
            "gross_bps_week": b["gross"].mean() * 1e4, "spread_bps_week": b["cost"].mean() * 1e4,
            "borrow_bps_week": b["borrow"].mean() * 1e4, "net_bps_week": b["net"].mean() * 1e4,
            "net_vol_year": b["net"].std() * np.sqrt(52), "turnover_year": b["turnover"].mean() * 52,
            "cost_year": b["cost"].mean() * 52, "median_names": float(b["names"].median())}


def intervals(draws):
    return {"ci95_low": float(np.quantile(draws, 0.025)), "ci95_high": float(np.quantile(draws, 0.975)),
            "ci98_33_low": float(np.quantile(draws, 0.05 / 6)), "ci98_33_high": float(np.quantile(draws, 1 - 0.05 / 6))}


def run():
    checks = json.loads((OUT / "stage3_checks.json").read_text())
    if not checks.get("passed") or hashlib.sha256(PLAN.read_bytes()).hexdigest() != PLAN_SHA:
        raise SystemExit("run --check first; the plan hash and the check must both pass")
    if (OUT / "stage3_tests.csv").exists():
        raise SystemExit("Stage 3 has already been run")
    arms = ("ridge", "lgbm", "momentum", "reversal", "accounting_ridge", "accounting_lgbm")
    load_inputs(arms)
    for arm in arms:
        for universe in ("big", "stage2"):
            for w in (4, 13):
                signal_for(arm, universe, w)
    log("signals built")

    grid = [(u, w, b, h) for u in ("big", "stage2") for w in (1, 4, 13) for b in (0.10, 0.20) for h in (0.20, 0.30, 0.50)]
    tasks = {(a, spec, "close") for a in ("ridge", "lgbm", "momentum") for spec in grid}
    tasks |= {(a, spec, "close") for a in arms for spec in (PRIMARY, BASE)}
    tasks |= {(a, spec, kind) for a in ("ridge", "lgbm", "momentum", "reversal") for spec in (PRIMARY, BASE) for kind in ("mid", "delay")}
    books = dict(pool_map(run_book, sorted(tasks, key=str)))
    log("books", len(books))
    logs = {t: (tr, lg) for t, tr, lg in pool_map(run_log, [(m, s) for m in MODELS for s in (PRIMARY, BASE)], 4)}
    log("trade logs")

    signal = G["signal"]
    weeks_all = pd.Index(G["weeks"])
    main = weeks_all[signal[weeks_all] >= pd.Timestamp("2001-01-01")]
    early = weeks_all[signal[weeks_all] < pd.Timestamp("2001-01-01")]
    from1993 = weeks_all[signal[weeks_all] >= pd.Timestamp("1993-01-01")]
    book = lambda arm, spec=PRIMARY, kind="close": books[(arm, spec, kind)]

    # ---- identity of the decomposition, week by week
    worst_identity = 0.0
    for m in MODELS:
        p, b = book(m).loc[main], book(m, BASE).loc[main]
        gap = (p["net"] - b["net"]) - ((p["gross"] - b["gross"]) + (b["cost"] - p["cost"]) + (b["borrow"] - p["borrow"]))
        worst_identity = max(worst_identity, float(gap.abs().max()))
        tr, _ = logs[(m, PRIMARY)]
        turnover = tr.groupby("week")["traded"].sum().reindex(weeks_all, fill_value=0.0)
        worst_identity = max(worst_identity, float((turnover - book(m)["turnover"]).abs().max()))

    # ---- tests
    series = {"p_ridge": book("ridge").loc[main, "net"].to_numpy(), "p_lgbm": book("lgbm").loc[main, "net"].to_numpy(),
              "b_ridge": book("ridge", BASE).loc[main, "net"].to_numpy(), "b_lgbm": book("lgbm", BASE).loc[main, "net"].to_numpy(),
              "mom": book("momentum").loc[main, "net"].to_numpy()}
    pt = {k: float(v.mean() / v.std(ddof=1) * np.sqrt(52)) for k, v in series.items()}
    stat = {"T1": ((pt["p_ridge"] - pt["b_ridge"]) + (pt["p_lgbm"] - pt["b_lgbm"])) / 2,
            "T2": (pt["p_ridge"] + pt["p_lgbm"]) / 2}
    stat["T3"] = stat["T2"] - pt["mom"]
    labels = {"T1": "T1 rule: primary minus 20/20 weekly, net Sharpe, mean of two models",
              "T2": "T2 left: net Sharpe under the primary rule, mean of two models",
              "T3": "T3 momentum: T2 minus 12-1 momentum under the same rule"}
    rows, block_rows, detail = [], [], []
    for block in (8, 4, 16):
        idx = native.bootstrap_indices(len(main), block, BOOT_DRAWS, 0)
        d = {k: sharpe_draws(v, idx) for k, v in series.items()}
        draws = {"T1": ((d["p_ridge"] - d["b_ridge"]) + (d["p_lgbm"] - d["b_lgbm"])) / 2, "T2": (d["p_ridge"] + d["p_lgbm"]) / 2}
        draws["T3"] = draws["T2"] - d["mom"]
        for t in ("T1", "T2", "T3"):
            iv = intervals(draws[t])
            row = {"test": labels[t], "stat": stat[t], **iv}
            if block == 8:
                row["reading"] = s3.reading(iv["ci98_33_low"], iv["ci98_33_high"])
                rows.append(row)
            block_rows.append({"mean_block": block, **row})
        if block == 8:
            for k, name in (("p_ridge", "ridge primary"), ("p_lgbm", "lgbm primary"), ("b_ridge", "ridge 20/20"),
                            ("b_lgbm", "lgbm 20/20"), ("mom", "momentum primary")):
                detail.append({"book": name, "net_sharpe": pt[k], **intervals(d[k])})
        del idx, d, draws
    pd.DataFrame(rows).to_csv(OUT / "stage3_tests.csv", index=False, float_format="%.5f")
    pd.DataFrame(block_rows).to_csv(OUT / "stage3_block_sensitivity.csv", index=False, float_format="%.5f")
    pd.DataFrame(detail).to_csv(OUT / "stage3_book_intervals.csv", index=False, float_format="%.5f")
    log("tests done")

    # ---- decomposition and the fixed path
    out = []
    for m in MODELS:
        for name, spec in (("20/20 weekly", BASE), ("primary", PRIMARY)):
            _, legs = logs[(m, spec)]
            legs = legs.loc[main]
            out.append({"model": m, "rule": name, **summary(book(m, spec).loc[main]), "mean_long_names": legs["n_long"].mean(),
                        "mean_short_names": legs["n_short"].mean(), "largest_weight": legs["max_weight"].max()})
    pd.DataFrame(out).to_csv(OUT / "stage3_decomposition.csv", index=False, float_format="%.4f")
    out = []
    for m in MODELS:
        for name, spec in (("1-week 20/20", BASE), ("1-week 10/50", ("big", 1, 0.10, 0.50)), ("4-week 10/50", PRIMARY)):
            out.append({"model": m, "step": name, **summary(book(m, spec).loc[main])})
    pd.DataFrame(out).to_csv(OUT / "stage3_path.csv", index=False, float_format="%.4f")

    # ---- benchmarks, eras, accounting forecasts
    out = []
    for arm in arms:
        for name, spec in (("20/20 weekly", BASE), ("primary", PRIMARY)):
            for era, ix in (("2001-2025", main), ("1975-2000", early)):
                out.append({"arm": arm, "rule": name, "period": era, **summary(book(arm, spec).loc[ix])})
    pd.DataFrame(out).to_csv(OUT / "stage3_books.csv", index=False, float_format="%.4f")

    # ---- grid, every cell
    out = []
    for a in ("ridge", "lgbm", "momentum"):
        for spec in grid:
            u, w, b, h = spec
            out.append({"arm": a, "universe": "NYSE 50% breakpoint" if u == "big" else "NYSE 20% breakpoint", "signal_weeks": w, "buy": b, "hold": h,
                        **summary(book(a, spec).loc[main])})
    pd.DataFrame(out).to_csv(OUT / "stage3_grid.csv", index=False, float_format="%.4f")

    # ---- costs
    out = []
    for arm in ("ridge", "lgbm", "momentum", "reversal"):
        for name, spec in (("20/20 weekly", BASE), ("primary", PRIMARY)):
            b = book(arm, spec).loc[main]
            out.append({"arm": arm, "rule": name, "break_even_spread_multiple": s3.break_even_multiple(b["gross"], b["cost"], b["borrow"]),
                        "net_sharpe": stats.sharpe(b["net"]),
                        "net_sharpe_spread_x0.5": stats.sharpe(b["gross"] - 0.5 * b["cost"] - b["borrow"]),
                        "net_sharpe_spread_x2": stats.sharpe(b["gross"] - 2 * b["cost"] - b["borrow"]),
                        "net_sharpe_borrow_200bps": stats.sharpe(b["gross"] - b["cost"] - 4 * b["borrow"])})
    pd.DataFrame(out).to_csv(OUT / "stage3_cost_scenarios.csv", index=False, float_format="%.4f")

    source = np.load(CACHE / "source.npy", mmap_mode="r")
    entry_half = np.load(CACHE / "entry_half.npy", mmap_mode="r")
    adv = np.load(CACHE / "adv.npy", mmap_mode="r")
    names = G["names"]
    src_rows, exec_rows = [], []
    for m in MODELS:
        tr, _ = logs[(m, PRIMARY)]
        j = np.searchsorted(names, tr["asset"].to_numpy())
        w = tr["week"].to_numpy()
        src = np.asarray(source[w, j])
        decade = signal[w].year // 10 * 10
        for leg, col in (("long", "traded_long"), ("short", "traded_short")):
            frame = pd.DataFrame({"decade": decade, "weight": tr[col].to_numpy(), "src": src, "cost": tr["cost_bps"].to_numpy()})
            for d, g in frame.groupby("decade"):
                total = g["weight"].sum()
                src_rows.append({"model": m, "decade": int(d), "leg": leg,
                                 "share_quotes": g.loc[g.src == 0, "weight"].sum() / total, "share_range_estimate": g.loc[g.src == 1, "weight"].sum() / total,
                                 "share_no_estimate": g.loc[g.src == 2, "weight"].sum() / total,
                                 "share_at_floor": g.loc[g.cost <= breadth.COST_FLOOR_BPS, "weight"].sum() / total,
                                 "share_at_cap": g.loc[g.cost >= breadth.COST_CAP_BPS, "weight"].sum() / total})
        in_main = signal[w] >= pd.Timestamp("2001-01-01")
        t = tr[in_main]
        je, we = j[in_main], w[in_main]
        half = np.asarray(entry_half[we, je])
        have = np.isfinite(half)
        weight = t["traded"].to_numpy()
        order_share = weight * 1e8 / np.asarray(adv[we, je])
        have_adv = np.isfinite(order_share)
        exec_rows.append({"model": m, "share_of_traded_weight_with_entry_quote": weight[have].sum() / weight.sum(),
                          "mean_signal_day_charge_bps": np.average(t["cost_bps"].to_numpy()[have], weights=weight[have]),
                          "mean_entry_day_half_spread_bps": np.average(half[have], weights=weight[have]),
                          "share_traded_enter_exit": weight[t["enter_exit"].to_numpy()].sum() / weight.sum(),
                          "share_traded_reweight": weight[~t["enter_exit"].to_numpy()].sum() / weight.sum(),
                          "order_share_of_adv_median_at_100m_per_leg": float(np.median(order_share[have_adv])),
                          "order_share_of_adv_p95_at_100m_per_leg": float(np.quantile(order_share[have_adv], 0.95)),
                          "orders_without_adv": float(1 - have_adv.mean())})
    pd.DataFrame(src_rows).to_csv(OUT / "stage3_cost_sources.csv", index=False, float_format="%.4f")
    pd.DataFrame(exec_rows).to_csv(OUT / "stage3_execution.csv", index=False, float_format="%.4f")

    # ---- midpoints and one-day delay
    out = []
    for arm in ("ridge", "lgbm", "momentum", "reversal"):
        for name, spec in (("20/20 weekly", BASE), ("primary", PRIMARY)):
            for label, ix in (("1993-2025", from1993), ("2001-2025", main)):
                c, q = book(arm, spec).loc[ix], book(arm, spec, "mid").loc[ix]
                out.append({"arm": arm, "rule": name, "check": "quote midpoints", "period": label, "gross_sharpe_close": stats.sharpe(c["gross"]),
                            "gross_sharpe_check": stats.sharpe(q["gross"]), "net_sharpe_close": stats.sharpe(c["net"]), "net_sharpe_check": stats.sharpe(q["net"])})
            for label, ix in (("1975-2000", early), ("2001-2025", main)):
                c, q = book(arm, spec).loc[ix], book(arm, spec, "delay").loc[ix]
                out.append({"arm": arm, "rule": name, "check": "one trading day later", "period": label, "gross_sharpe_close": stats.sharpe(c["gross"]),
                            "gross_sharpe_check": stats.sharpe(q["gross"]), "net_sharpe_close": stats.sharpe(c["net"]), "net_sharpe_check": stats.sharpe(q["net"])})
    pd.DataFrame(out).to_csv(OUT / "stage3_price_checks.csv", index=False, float_format="%.4f")

    # ---- rank IC in the big universe
    realized = pd.read_parquet(WORK / "stocks_y.parquet", columns=["ret"])["ret"]
    out = []
    for m in MODELS:
        for w in (1, 4):
            s = signal_for(m, "big", w)
            s = s[signal[s.index.get_level_values(0)] >= pd.Timestamp("2001-01-01")]
            ic = stats.weekly_ic(s, realized)
            out.append({"model": m, "signal_weeks": w, "mean_rank_ic": float(ic.mean()), "weeks": int(len(ic))})
    pd.DataFrame(out).to_csv(OUT / "stage3_ic.csv", index=False, float_format="%.5f")

    # ---- alpha
    ff = pd.read_parquet(ROOT / "data" / "clean" / "ff_daily.parquet")[["mkt_rf", "smb", "hml"]]
    text = zipfile.ZipFile(PUBLIC / "F-F_Momentum_Factor_daily_CSV.zip").read("F-F_Momentum_Factor_daily.csv").decode("latin-1")
    lines = [l for l in text.splitlines() if l[:8].isdigit()]
    umd = pd.read_csv(io.StringIO("\n".join(lines)), header=None, names=["date", "umd"])
    umd.index = pd.to_datetime(umd["date"].astype(str), format="%Y%m%d")
    factors = ff.join(umd["umd"].where(umd["umd"] > -99) / 100.0, how="inner")
    sched = G["sched"]
    day_index = pd.DatetimeIndex(sorted(set(factors.index) | set(sched["entry"]) | set(sched["exit"])))
    factors = factors.reindex(day_index)
    level = (1.0 + factors.fillna(0.0)).cumprod()
    fw = pd.DataFrame(level.reindex(pd.DatetimeIndex(sched["exit"])).to_numpy() / level.reindex(pd.DatetimeIndex(sched["entry"])).to_numpy() - 1,
                      columns=factors.columns, index=range(len(sched))).loc[main]
    ok = pd.DatetimeIndex(sched.loc[main, "exit"]) <= factors.dropna().index.max()
    out = []
    for arm in ("ridge", "lgbm", "momentum", "reversal"):
        for col in ("gross", "net"):
            a, tv = nw_alpha(book(arm).loc[main, col].to_numpy()[ok], fw.to_numpy()[ok])
            out.append({"arm": arm, "series": col, "alpha_year": a, "alpha_t": tv, "weeks": int(ok.sum())})
    pd.DataFrame(out).to_csv(OUT / "stage3_alpha.csv", index=False, float_format="%.4f")

    meta = {"plan_sha256": PLAN_SHA, "weeks": int(len(main)), "first_signal": str(signal[main[0]].date()), "last_signal": str(signal[main[-1]].date()),
            "bootstrap_draws": BOOT_DRAWS, "largest_weekly_identity_error": worst_identity, "seconds": round(time.time() - t0)}
    (OUT / "stage3_meta.json").write_text(json.dumps(meta, indent=1))
    log(json.dumps(meta, indent=1))
    log(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    if args.run:
        run()
