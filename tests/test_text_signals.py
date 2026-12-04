"""Part 10 (design/text_signal_plan.md): year-earlier pairing, hashed cosine and tone change, on synthetic data."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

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


def test_negative_list_and_tone_counts(tmp_path):
    lm = tmp_path / "lm.csv"
    pd.DataFrame({"Word": ["LOSS", "IMPAIRMENT", "CHANGED", "GROWTH"], "Negative": [2009, 2009, -2020, 0]}).to_csv(lm, index=False)
    neg = ts.negative_words(lm)
    assert neg == {"loss", "impairment"}                 # a removed word (negative year) is not on the list
    # "a" (one letter) and numbers are not words; no stop list, so "the" and "and" count
    assert ts.tone_counts("The Loss and 2024 impairment, a LOSS.", neg) == (5, 3)


def test_signals_tone_change_is_current_minus_year_earlier(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "DATA", tmp_path)
    rows = pd.DataFrame({"accession": ["a", "b"], "cik": [1, 1], "form": ["10-K", "10-K"], "group": ["annual"] * 2,
                         "date_filed": pd.to_datetime(["2015-03-01", "2016-03-01"]),
                         "public": pd.to_datetime(["2015-03-02", "2016-03-02"])})
    rows.to_parquet(tmp_path / "tf_rows.parquet", index=False)
    pd.DataFrame({"row": [1], "prior_row": [0], "gap_days": [366], "sim_word": [0.9]}).to_parquet(
        tmp_path / "pairs.parquet", index=False)
    pd.DataFrame({"accession": ["b", "a"], "words": [100, 200], "negative": [3, 2],
                  "negative_share": [0.03, 0.01]}).to_parquet(tmp_path / "tone_rows.parquet", index=False)
    ts.signals()
    out = pd.read_parquet(tmp_path / "signals.parquet")
    assert out.accession.tolist() == ["b"] and out.prior_accession.tolist() == ["a"]
    assert abs(out.tone_change.iloc[0] - 0.02) < 1e-12


def test_filings_table_drops_folder_listings_and_stubs_and_reads_midnight_as_no_time(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "DATA", tmp_path)
    base = {"cik": 1, "form": "10-Q", "status": "ok", "chars": 60000}
    lines = [
        {**base, "accession": "dir", "date_filed": "1997-05-01", "accepted": "1997-05-01 00:00:00",
         "url": "https://www.sec.gov/Archives/edgar/data/1/", "chars": 1405},
        {**base, "accession": "stub", "date_filed": "2004-05-03", "accepted": "2004-05-03 10:00:00", "url": "x.htm",
         "chars": 27},
        {**base, "accession": "old", "date_filed": "1998-05-01", "accepted": "1998-05-01 00:00:00", "url": "a.txt"},
        {**base, "accession": "new", "date_filed": "2015-05-01", "accepted": "2015-05-01 15:59:00", "url": "b.htm"},
        {**base, "accession": "late", "date_filed": "2016-05-02", "accepted": "2016-05-02 16:01:00", "url": "c.htm"},
        {**base, "accession": "fix", "date_filed": "1996-05-01", "accepted": "1996-05-01 00:00:00",
         "url": "https://www.sec.gov/Archives/edgar/data/1/", "chars": 1405},
        {**base, "accession": "fix", "date_filed": "1996-05-01", "accepted": "1996-05-01 00:00:00", "url": "f.txt"},
        {**base, "accession": "gone", "date_filed": "1999-05-03", "accepted": "1999-05-03 00:00:00",
         "url": "https://www.sec.gov/Archives/edgar/data/1/", "chars": 1405},
        {**base, "accession": "gone", "date_filed": "1999-05-03", "accepted": "1999-05-03 00:00:00",
         "status": "no_document", "url": "g.txt"},
        {"accession": "noindex", "cik": 1, "form": "10-Q", "date_filed": "2001-05-01", "status": "no_index_page"},
    ]
    (tmp_path / "manifest.jsonl").write_text("".join(pd.Series(lines).map(lambda d: __import__("json").dumps(d) + "\n")))
    f = ts.filings_table().set_index("accession")
    assert sorted(f.index) == ["fix", "late", "new", "old"]
    assert f.public["old"] == pd.Timestamp("1998-05-02")      # midnight: after the close, so the next day
    assert f.public["new"] == pd.Timestamp("2015-05-01") and f.public["late"] == pd.Timestamp("2016-05-03")
