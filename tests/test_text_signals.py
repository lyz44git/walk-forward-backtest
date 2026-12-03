"""Part 10 (design/text_signal_plan.md): year-earlier pairing and hashed cosine, on synthetic data."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ts", ROOT / "scripts" / "27_text_signals.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)


def test_year_earlier_picks_closest_to_a_year_within_window():
    d = np.array(["2014-03-01", "2014-05-10", "2015-02-20", "2015-03-05", "2016-08-01"], dtype="datetime64[D]")
    got = ts.year_earlier(d)
    assert (2, 0, 356) in got            # Feb 2015 against Mar 2014 (closest of the two inside 300-430 days)
    assert (3, 0, 369) in got
    assert all(i != 4 for i, _, _ in got)  # Aug 2016: nothing 300-430 days earlier


def test_hashed_cosine_matches_exact_cosine_without_collisions():
    from sklearn.feature_extraction.text import HashingVectorizer
    hv = HashingVectorizer(n_features=ts.N_FEATURES, alternate_sign=False, norm="l2", token_pattern=ts.TOKEN,
                           stop_words="english")
    a, b = "revenue grew and margins grew in 2024", "revenue fell and margins fell"
    X = hv.transform([a, b])
    got = float(X[0].multiply(X[1]).sum())
    va = {"revenue": 1, "grew": 2, "margins": 1}
    vb = {"revenue": 1, "fell": 2, "margins": 1}
    dot = sum(va[k] * vb.get(k, 0) for k in va)
    exact = dot / np.sqrt(sum(v * v for v in va.values())) / np.sqrt(sum(v * v for v in vb.values()))
    assert abs(got - exact) < 1e-6
