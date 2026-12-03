"""Part 10 (design/text_signal_plan.md; choices in design/deviations.md, items 39 to 43): text signals of each filing.

Reads the cleaned filings in EDGAR_DATA_DIR (scripts/26_edgar_download.py) and writes, outside the repository:
  tf_hashed.npz, tf_rows.parquet   L2-normalized hashed term counts of every filing
  encoder.npy, encoder_rows.parquet   mean MiniLM embedding of each filing needed for 2015-2025 signals
  signals.parquet                  one row per filing with a year-earlier filing: word-count and encoder similarity
No return is read here.

Usage: python3 scripts/27_text_signals.py vectors | pairs | encode | signals
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

DATA = Path(os.environ.get("EDGAR_DATA_DIR", "/Volumes/LaCie 3/edgar_data"))
ANNUAL = {"10-K", "10-K405", "10-KSB"}
N_FEATURES = 2 ** 20
TOKEN = r"(?u)\b[a-z][a-z]+\b"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CHUNK = 256
FIRST_SIGNAL, LAST_SIGNAL = pd.Timestamp("2015-01-01"), pd.Timestamp("2025-12-31")


def text_of(cik: int, accession: str) -> str:
    return gzip.decompress((DATA / "text" / str(cik) / f"{accession}.txt.gz").read_bytes()).decode("utf-8")


def filings_table() -> pd.DataFrame:
    """Filings downloaded with their main document, with the time each became public (deviations item 42)."""
    rows = [json.loads(line) for line in (DATA / "manifest.jsonl").read_text().splitlines() if line.strip()]
    m = pd.DataFrame(rows)
    m = m[m.status == "ok"].drop_duplicates("accession", keep="last")
    accepted = pd.to_datetime(m.accepted, errors="coerce")
    filed = pd.to_datetime(m.date_filed)
    accepted = accepted.fillna(filed + pd.Timedelta(hours=17))  # no acceptance time: treated as after the close
    public = accepted.dt.normalize() + pd.to_timedelta((accepted.dt.hour >= 16).astype(int), unit="D")
    out = m.assign(date_filed=filed, accepted=accepted, public=public,
                   group=np.where(m.form.isin(ANNUAL), "annual", "quarterly"))
    return out.sort_values(["cik", "group", "date_filed"]).reset_index(drop=True)


def _hash_chunk(args):
    from sklearn.feature_extraction.text import HashingVectorizer
    keys = args
    hv = HashingVectorizer(n_features=N_FEATURES, alternate_sign=False, norm="l2", lowercase=True,
                           token_pattern=TOKEN, stop_words="english", dtype=np.float32)
    return hv.transform(text_of(c, a) for c, a in keys)


def vectors() -> None:
    f = filings_table()
    keys = list(zip(f.cik.astype(int), f.accession))
    chunks = [keys[i:i + 2000] for i in range(0, len(keys), 2000)]
    with ProcessPoolExecutor(max_workers=28) as pool:
        parts = list(pool.map(_hash_chunk, chunks))
    X = sparse.vstack(parts).tocsr()
    sparse.save_npz(DATA / "tf_hashed.npz", X)
    f[["accession", "cik", "form", "group", "date_filed", "accepted", "public", "chars"]].to_parquet(
        DATA / "tf_rows.parquet", index=False)
    print("filings", X.shape[0], "nonzeros", X.nnz)


def year_earlier(dates: np.ndarray) -> list[tuple[int, int, int]]:
    """For filings of one firm and kind sorted by date: (index, index of the year-earlier filing, gap in days)."""
    d = np.asarray(dates, dtype="datetime64[D]")
    out = []
    for i in range(len(d)):
        gap = (d[i] - d[:i]).astype(int)
        ok = np.flatnonzero((gap >= 300) & (gap <= 430))
        if ok.size:
            j = ok[np.argmin(np.abs(gap[ok] - 365))]
            out.append((i, int(j), int(gap[j])))
    return out


def pairs() -> pd.DataFrame:
    """Each filing with its year-earlier filing of the same firm and kind (deviations item 41) and their cosine."""
    rows = pd.read_parquet(DATA / "tf_rows.parquet").reset_index().rename(columns={"index": "row"})
    out = []
    for (_, _), g in rows.groupby(["cik", "group"], sort=False):
        r = g.row.to_numpy()
        out += [(r[i], r[j], gap) for i, j, gap in year_earlier(g.date_filed.to_numpy())]
    p = pd.DataFrame(out, columns=["row", "prior_row", "gap_days"])
    X = sparse.load_npz(DATA / "tf_hashed.npz")
    p["sim_word"] = np.asarray(X[p.row.to_numpy()].multiply(X[p.prior_row.to_numpy()]).sum(axis=1)).ravel()
    p.to_parquet(DATA / "pairs.parquet", index=False)
    print("pairs", len(p))
    return p


def encode() -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    rows = pd.read_parquet(DATA / "tf_rows.parquet")
    p = pd.read_parquet(DATA / "pairs.parquet")
    current = rows.loc[p.row, "public"].to_numpy()
    # a filing can set a signal in 2015-2025 if it became public within 100 days before 1 January 2015 or later
    keep = (current >= np.datetime64(FIRST_SIGNAL - pd.Timedelta(days=100))) & (current <= np.datetime64(LAST_SIGNAL))
    need = np.union1d(p.row.to_numpy()[keep], p.prior_row.to_numpy()[keep])
    model = SentenceTransformer(ENCODER, revision=REVISION, device="mps" if torch.backends.mps.is_available() else "cpu")
    model.max_seq_length = CHUNK
    tok = model.tokenizer
    done_path = DATA / "encoder_partial.npz"
    done = dict(np.load(done_path, allow_pickle=True)) if done_path.exists() else {}
    vecs = {int(k): v for k, v in done.get("vecs", np.empty(0, dtype=object)).item().items()} if done else {}
    for n, r in enumerate(need):
        if int(r) in vecs:
            continue
        ids = tok(text_of(int(rows.cik.iat[r]), rows.accession.iat[r]), add_special_tokens=False)["input_ids"]
        pieces = [tok.decode(ids[i:i + CHUNK - 2]) for i in range(0, max(len(ids), 1), CHUNK - 2)]
        emb = model.encode(pieces, batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
        vecs[int(r)] = emb.mean(axis=0).astype(np.float32)
        if n % 2000 == 0:
            np.savez(done_path, vecs=np.array(vecs, dtype=object))
            print(f"encoded {len(vecs)}/{len(need)}", flush=True)
    keys = np.array(sorted(vecs))
    np.save(DATA / "encoder.npy", np.stack([vecs[k] for k in keys]))
    pd.DataFrame({"row": keys}).to_parquet(DATA / "encoder_rows.parquet", index=False)
    print("encoded", len(keys))


def signals() -> None:
    rows = pd.read_parquet(DATA / "tf_rows.parquet")
    p = pd.read_parquet(DATA / "pairs.parquet")
    enc_rows = DATA / "encoder_rows.parquet"
    if enc_rows.exists():
        E = np.load(DATA / "encoder.npy")
        pos = pd.Series(np.arange(len(E)), index=pd.read_parquet(enc_rows).row)
        a, b = pos.reindex(p.row).to_numpy(), pos.reindex(p.prior_row).to_numpy()
        ok = ~(np.isnan(a) | np.isnan(b))
        sim = np.full(len(p), np.nan)
        ea, eb = E[a[ok].astype(int)], E[b[ok].astype(int)]
        sim[ok] = (ea * eb).sum(1) / np.linalg.norm(ea, axis=1) / np.linalg.norm(eb, axis=1)
        p["sim_enc"] = sim
    cur = rows.loc[p.row].reset_index(drop=True)
    out = pd.concat([cur[["accession", "cik", "form", "group", "date_filed", "public"]],
                     p[["gap_days", "sim_word"] + (["sim_enc"] if "sim_enc" in p else [])].reset_index(drop=True)], axis=1)
    out["prior_accession"] = rows.accession.to_numpy()[p.prior_row.to_numpy()]
    out["row"], out["prior_row"] = p.row.to_numpy(), p.prior_row.to_numpy()
    out.to_parquet(DATA / "signals.parquet", index=False)
    print("signals", len(out))


if __name__ == "__main__":
    {"vectors": vectors, "pairs": pairs, "encode": encode, "signals": signals}[sys.argv[1]]()
