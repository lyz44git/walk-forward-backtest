"""Part 10 (design/text_signal_plan.md; choices in design/deviations.md, items 39 to 43 and 50): text signals of each filing.

Reads the cleaned filings in EDGAR_DATA_DIR (scripts/26_edgar_download.py) and writes, outside the repository:
  tf_hashed.npz, tf_rows.parquet   L2-normalized hashed term counts of every filing
  tone_rows.parquet                words and Loughran-McDonald negative words in every filing
  encoder_parts/*.parquet          mean MiniLM embedding of each filing needed for 2015-2025 signals
  signals.parquet                  one row per filing with a year-earlier filing: word-count and encoder similarity
                                   and the change in the negative-word share
No return is read here. The Loughran-McDonald dictionary (free for academic research) is read from LM_DICTIONARY and
is not part of the repository.

Usage: python3 scripts/27_text_signals.py vectors | tone | pairs | encode | signals
"""
from __future__ import annotations

import gzip
import json
import os
import re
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
MIN_CHARS = 5000  # deviations item 51
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CHUNK = 256
FIRST_SIGNAL, LAST_SIGNAL = pd.Timestamp("2015-01-01"), pd.Timestamp("2025-12-31")
LM_DICTIONARY = Path(os.environ.get("LM_DICTIONARY",
                                    DATA / "lm_dictionary" / "Loughran-McDonald_MasterDictionary_1993-2025.csv"))


def text_of(cik: int, accession: str) -> str:
    return gzip.decompress((DATA / "text" / str(cik) / f"{accession}.txt.gz").read_bytes()).decode("utf-8")


def filings_table() -> pd.DataFrame:
    """Filings downloaded with their main document, with the time each became public (deviations item 42)."""
    rows = [json.loads(line) for line in (DATA / "manifest.jsonl").read_text().splitlines() if line.strip()]
    m = pd.DataFrame(rows)
    m = m.drop_duplicates("accession", keep="last")
    # deviations item 51: a folder listing saved in place of a filing, and a main document under MIN_CHARS characters
    # of prose (a cover page, a paper-filing notice, or a document laid out entirely as tables), are not used
    m = m[(m.status == "ok") & ~m.url.fillna("").str.endswith("/") & (m.chars >= MIN_CHARS)]
    accepted = pd.to_datetime(m.accepted, errors="coerce")
    filed = pd.to_datetime(m.date_filed)
    accepted = accepted.mask(accepted == accepted.dt.normalize())  # midnight is a date without a time (item 51)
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


def negative_words(path: Path = LM_DICTIONARY) -> frozenset[str]:
    """Words on the current Loughran-McDonald negative list: a positive year in the Negative column (a negative year
    marks a word since removed). Lower case, to match the token pattern."""
    d = pd.read_csv(path, usecols=["Word", "Negative"], keep_default_na=False)
    return frozenset(d.Word[d.Negative.astype(int) > 0].str.lower())


def tone_counts(text: str, negative: frozenset[str]) -> tuple[int, int]:
    """(words, negative words) with the word-count token pattern on the lower-cased text, no stop list."""
    tokens = re.findall(TOKEN, text.lower())
    return len(tokens), sum(t in negative for t in tokens)


def _tone_chunk(keys):
    negative = negative_words()
    return [tone_counts(text_of(c, a), negative) for c, a in keys]


def tone() -> None:
    rows = pd.read_parquet(DATA / "tf_rows.parquet")
    keys = list(zip(rows.cik.astype(int), rows.accession))
    chunks = [keys[i:i + 2000] for i in range(0, len(keys), 2000)]
    with ProcessPoolExecutor(max_workers=28) as pool:
        counts = [c for part in pool.map(_tone_chunk, chunks) for c in part]
    out = pd.DataFrame(counts, columns=["words", "negative"])
    out.insert(0, "accession", rows.accession.to_numpy())
    out["negative_share"] = out.negative / out.words.where(out.words > 0)
    out.to_parquet(DATA / "tone_rows.parquet", index=False)
    print("tone", len(out), "median negative share", float(out.negative_share.median()))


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
    """Mean of the L2-normalized MiniLM embeddings of a filing's consecutive 254-token pieces (256 with the two
    special tokens), mean pooling as in the sentence-transformers model. Token ids go straight to the model, without
    decoding and re-tokenizing. Saved by accession in parts, so an interrupted run resumes."""
    import torch
    from sentence_transformers import SentenceTransformer

    f = filings_table()
    need = set()
    for (_, _), g in f.groupby(["cik", "group"], sort=False):
        pub, acc = g.public.to_numpy(), g.accession.to_numpy()
        for i, j, _ in year_earlier(g.date_filed.to_numpy()):
            # a filing can set a signal in 2015-2025 if it became public within 100 days before 1 January 2015 or later
            if FIRST_SIGNAL - pd.Timedelta(days=100) <= pub[i] <= LAST_SIGNAL:
                need.update((acc[i], acc[j]))
    parts = DATA / "encoder_parts"
    parts.mkdir(exist_ok=True)
    done = set()
    for q in parts.glob("[0-9]*.parquet"):
        done.update(pd.read_parquet(q, columns=["accession"]).accession)
    todo = f[f.accession.isin(need - done)]
    print(f"encoder: {len(need)} filings needed, {len(done)} done, {len(todo)} to do", flush=True)
    model = SentenceTransformer(ENCODER, revision=REVISION, device="cpu")
    tok = model.tokenizer
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = model[0].auto_model.to(dev).eval()
    L, B = CHUNK - 2, 512
    start = len(list(parts.glob("[0-9]*.parquet")))
    for k, s in enumerate(range(0, len(todo), 500)):
        block = todo.iloc[s:s + 500]
        ids = tok([text_of(int(c), a) for c, a in zip(block.cik, block.accession)], add_special_tokens=False)["input_ids"]
        chunks, owner = [], []
        for n, x in enumerate(ids):
            for i in range(0, max(len(x), 1), L):
                chunks.append(x[i:i + L])
                owner.append(n)
        sums = np.zeros((len(block), net.config.hidden_size), np.float64)
        with torch.no_grad():
            for b in range(0, len(chunks), B):
                batch = chunks[b:b + B]
                width = max(len(c) for c in batch) + 2
                arr = np.full((len(batch), width), tok.pad_token_id, np.int64)
                mask = np.zeros((len(batch), width), np.int64)
                for j, c in enumerate(batch):
                    seq = [tok.cls_token_id] + list(c) + [tok.sep_token_id]
                    arr[j, :len(seq)], mask[j, :len(seq)] = seq, 1
                I, M = torch.from_numpy(arr).to(dev), torch.from_numpy(mask).to(dev)
                h = net(input_ids=I, attention_mask=M).last_hidden_state
                e = torch.nn.functional.normalize((h * M[..., None]).sum(1) / M.sum(1, keepdim=True), dim=1)
                np.add.at(sums, np.asarray(owner[b:b + B]), e.cpu().numpy())
        counts = np.bincount(owner, minlength=len(block))[:, None]
        vec = (sums / np.maximum(counts, 1)).astype(np.float32)
        pd.DataFrame({"accession": block.accession.to_numpy(), "chunks": counts.ravel(),
                      "vec": list(vec)}).to_parquet(parts / f"{start + k:05d}.parquet", index=False)
        print(f"encoded {len(done) + s + len(block)}/{len(need)}", flush=True)


def signals() -> None:
    rows = pd.read_parquet(DATA / "tf_rows.parquet")
    p = pd.read_parquet(DATA / "pairs.parquet")
    enc_parts = sorted((DATA / "encoder_parts").glob("[0-9]*.parquet"))
    if enc_parts:
        enc = pd.concat([pd.read_parquet(q) for q in enc_parts]).drop_duplicates("accession")
        E = np.stack(enc.vec.to_numpy())
        pos = pd.Series(np.arange(len(E)), index=enc.accession.to_numpy())
        acc = rows.accession.to_numpy()
        a = pos.reindex(acc[p.row.to_numpy()]).to_numpy()
        b = pos.reindex(acc[p.prior_row.to_numpy()]).to_numpy()
        ok = ~(np.isnan(a) | np.isnan(b))
        sim = np.full(len(p), np.nan)
        ea, eb = E[a[ok].astype(int)], E[b[ok].astype(int)]
        sim[ok] = (ea * eb).sum(1) / np.linalg.norm(ea, axis=1) / np.linalg.norm(eb, axis=1)
        p["sim_enc"] = sim
    if (DATA / "tone_rows.parquet").exists():
        share = pd.read_parquet(DATA / "tone_rows.parquet").set_index("accession").negative_share
        share = share.reindex(rows.accession).to_numpy()
        p["tone_change"] = share[p.row.to_numpy()] - share[p.prior_row.to_numpy()]
    extra = [c for c in ("sim_enc", "tone_change") if c in p]
    cur = rows.loc[p.row].reset_index(drop=True)
    out = pd.concat([cur[["accession", "cik", "form", "group", "date_filed", "public"]],
                     p[["gap_days", "sim_word"] + extra].reset_index(drop=True)], axis=1)
    out["prior_accession"] = rows.accession.to_numpy()[p.prior_row.to_numpy()]
    out["row"], out["prior_row"] = p.row.to_numpy(), p.prior_row.to_numpy()
    out.to_parquet(DATA / "signals.parquet", index=False)
    print("signals", len(out))


if __name__ == "__main__":
    {"vectors": vectors, "tone": tone, "pairs": pairs, "encode": encode, "signals": signals}[sys.argv[1]]()
