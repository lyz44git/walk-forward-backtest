"""Part 8 (design/market_making_plan.md): the simulated order on ITCH streams built by hand."""
import importlib.util
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("itch_helpers", ROOT / "tests" / "test_itch.py")
it = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(it)
NS, OPEN = it.NS, it.OPEN


def t(seconds):
    return OPEN + int(round(seconds * NS))


@pytest.fixture(scope="module")
def binary():
    spec = importlib.util.spec_from_file_location("qmb_native_build", ROOT / "native" / "build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    try:
        return build.build_mm()
    except (OSError, subprocess.CalledProcessError) as error:
        if os.environ.get("QMB_REQUIRE_NATIVE") == "1":
            raise
        pytest.skip(f"no C++ compiler: {error}")


def run(binary, messages, tmp_path):
    stream = b"".join(struct.pack(">H", len(m)) + m for m in [it.directory(1, "SPY")] + messages)
    prefix = tmp_path / "day"
    done = subprocess.run([str(binary), "--symbols", "SPY", "--out", str(prefix)], input=stream, capture_output=True)
    assert done.returncode == 0, done.stderr
    fills = pd.read_csv(f"{prefix}_fills.csv")
    strategy = pd.read_csv(f"{prefix}_strategy.csv").set_index("scenario")
    blocks = pd.read_csv(f"{prefix}_blocks.csv")
    return fills, strategy, blocks


def a(ts, ref, side, shares, price):
    return it.add(1, t(ts), ref, side, shares, "SPY", price)


def opening():
    return [a(1, 1, "B", 100, 99.99), a(1, 2, "S", 100, 100.01)]


def only(fills, scenario, kind="F"):
    return fills[(fills.scenario == scenario) & (fills.kind == kind)].reset_index(drop=True)


def test_orders_ahead_never_fill_us_and_orders_behind_do(binary, tmp_path):
    messages = opening() + [a(300, 3, "B", 100, 99.99), a(301, 4, "B", 100, 99.99),
                            it.execute(1, t(302), 1, 100), it.cancel(1, t(303), 3, 100), it.execute(1, t(304), 4, 40)]
    fills, strategy, _ = run(binary, messages, tmp_path)
    got = only(fills, "latency_0")
    assert got[["ts_ns", "side", "price_e4", "shares"]].values.tolist() == [[t(304), "B", 999900, 40]]
    closing = only(fills, "latency_0", "C")
    assert closing[["side", "price_e4", "shares"]].values.tolist() == [["S", 999900, 40]]
    assert strategy.loc["latency_0", "final_position"] == 0 and strategy.loc["latency_0", "cash_e4"] == 0


def test_partial_fills_add_up_to_the_order(binary, tmp_path):
    messages = opening() + [a(300, 3, "B", 1000, 99.99), a(301, 4, "B", 1000, 99.99), it.execute(1, t(302), 1, 100),
                            it.execute(1, t(303), 3, 1000), it.execute(1, t(304), 4, 30), it.execute(1, t(305), 4, 500)]
    fills, _, _ = run(binary, messages, tmp_path)
    assert only(fills, "latency_0")["shares"].tolist()[:2] == [30, 70]


def test_a_replaced_order_loses_its_place(binary, tmp_path):
    messages = opening() + [a(300, 3, "B", 100, 99.99), it.replace(1, t(301), 3, 5, 100, 99.99),
                            it.execute(1, t(302), 1, 100), it.execute(1, t(303), 5, 100)]
    fills, _, _ = run(binary, messages, tmp_path)
    assert only(fills, "latency_0")["ts_ns"].tolist() == [t(303)]


def test_an_execution_through_our_price_fills_us(binary, tmp_path):
    messages = opening() + [a(300, 3, "B", 100, 99.98), it.execute(1, t(301), 1, 100), it.execute(1, t(301.005), 3, 100)]
    fills, _, _ = run(binary, messages, tmp_path)
    assert only(fills, "latency_10ms")[["ts_ns", "price_e4"]].values.tolist() == [[t(301.005), 999900]]   # cancel in flight
    assert only(fills, "latency_0").empty                    # already moved to the back at 99.98, behind order 3


def test_a_better_price_moves_the_order_to_the_back_there(binary, tmp_path):
    messages = opening() + [a(300, 3, "B", 100, 99.99), a(301, 4, "B", 100, 100.00), a(302, 6, "B", 100, 100.00),
                            it.execute(1, t(303), 4, 100), it.execute(1, t(304), 6, 100)]
    fills, _, _ = run(binary, messages, tmp_path)
    got = only(fills, "latency_0")
    assert got[["ts_ns", "price_e4"]].values.tolist() == [[t(304), 1000000]]


def test_latency_decides_who_is_ahead(binary, tmp_path):
    messages = opening() + [a(300, 3, "B", 100, 99.99), a(300.0005, 4, "B", 100, 99.99), a(300.5, 7, "B", 100, 99.99),
                            it.execute(1, t(301), 1, 100), it.execute(1, t(301.1), 3, 100), it.execute(1, t(301.2), 4, 100)]
    fills, _, _ = run(binary, messages, tmp_path)
    assert len(only(fills, "latency_0")) == 1                # order 4 arrived after ours
    assert only(fills, "base").empty                         # with 1 ms of latency, order 4 is ahead of ours


def test_position_limit_holds(binary, tmp_path):
    messages = opening() + [a(300, 3, "B", 100, 99.99)]
    ref, clock = 10, 301.0
    for _ in range(10):
        messages += [a(clock, ref, "B", 100, 99.99), it.execute(1, t(clock + 0.1), ref, 100)]
        ref, clock = ref + 1, clock + 1
    fills, strategy, _ = run(binary, messages, tmp_path)
    assert only(fills, "latency_0")["shares"].sum() == 500
    assert strategy.loc["latency_0", "close_shares"] == 500


def test_hidden_executions_fill_only_the_lenient_bound(binary, tmp_path):
    messages = opening() + [a(300, 3, "B", 100, 99.99), it.hidden_trade(1, t(301), 60, "SPY", 99.99)]
    fills, _, _ = run(binary, messages, tmp_path)
    assert only(fills, "latency_0").empty
    assert only(fills, "latency_0_lenient")["shares"].tolist() == [60]


def test_shading_quotes_one_tick_behind_on_the_adding_side(binary, tmp_path):
    messages = opening() + [a(300, 3, "B", 100, 99.99), a(301, 4, "B", 100, 99.99), it.execute(1, t(302), 1, 100),
                            it.execute(1, t(303), 3, 100), it.execute(1, t(304), 4, 100),
                            a(305, 8, "B", 100, 99.98), a(306, 9, "B", 100, 99.99), a(306.5, 10, "B", 100, 99.99),
                            it.execute(1, t(307), 9, 100), it.execute(1, t(307.1), 10, 100)]
    fills, _, _ = run(binary, messages, tmp_path)
    assert only(fills, "base")["shares"].sum() >= 200        # unshaded keeps buying at the best bid
    assert only(fills, "shaded")["shares"].sum() == 100      # shaded rests at 99.98 and is not reached


def test_measures_use_the_later_midpoint(binary, tmp_path):
    messages = opening() + [a(2, 30, "B", 100, 99.97), a(300, 3, "B", 100, 99.99), a(301, 4, "B", 100, 99.99),
                            it.execute(1, t(302), 1, 100), it.execute(1, t(303), 3, 100), it.execute(1, t(304), 4, 100),
                            it.add(1, t(304.5), 20, "S", 100, "SPY", 100.00)]
    _, _, blocks = run(binary, messages, tmp_path)
    row = blocks[(blocks.scenario == "latency_0")].iloc[0]
    mid, price = 100.00, 99.99
    assert np.isclose(row.earned / row.shares, (mid - price) / mid * 1e4, atol=1e-6)
    later = (99.97 + 100.00) / 2                             # best bid 99.97 and best ask 100.00 at the 1 s horizon
    assert np.isclose(row.move_1s / row.w_1s, (mid - later) / mid * 1e4, atol=1e-6)
    assert np.isclose(row.realized_1s / row.w_1s, (mid - price) / mid * 1e4 - (mid - later) / mid * 1e4, atol=1e-6)


def test_part_8_numbers_quoted_in_the_readme():
    out = ROOT / "reports" / "market_making"
    row = pd.read_csv(out / "test_primary.csv").set_index("sample").loc["pooled"]
    assert row.etfs == 29 and row.blocks == 39
    assert np.isclose(row.difference_bps, 0.042, atol=1e-3) and np.isclose(row.ci_low, -0.026, atol=1e-3) and np.isclose(row.ci_high, 0.109, atol=1e-3)
    assert np.isclose(row.fills_realized_bps, -0.326, atol=1e-3) and np.isclose(row.market_realized_bps, -0.368, atol=1e-3)
    strategy = pd.read_csv(out / "test_strategy.csv").set_index("scenario")
    assert strategy.loc["base", "fills"] == 815148 and (strategy["result_usd"] < 0).all() and (strategy["result_after_fees_usd"] < 0).all()
    shade = pd.read_csv(out / "shading.csv").set_index("scenario")
    assert np.isclose(1 - shade.loc["shaded", "mean_abs_position"] / shade.loc["base", "mean_abs_position"], 0.80, atol=0.01)
    assert np.isclose(1 - shade.loc["shaded", "half_hour_sd_usd"] / shade.loc["base", "half_hour_sd_usd"], 0.32, atol=0.01)
    assert np.isclose(1 - shade.loc["shaded", "fill_shares"] / shade.loc["base", "fill_shares"], 0.39, atol=0.01)
    assert (pd.read_csv(out / "test_ledger.csv").drop(columns=["day", "rows"]).to_numpy() == 0).all()
