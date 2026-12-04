"""Part 10 (design/text_signal_plan.md): download the main document of each 10-K and 10-Q of the universe's firms.

Filings come from SEC EDGAR within its fair-access limits (at most 9 requests a second, below SEC's 10) with a declared
contact. The contact is read from SEC_CONTACT, which the user sets; the request header states academic, non-commercial
research use. Raw files are not kept. The cleaned prose of each main document is written, compressed, to EDGAR_DATA_DIR
(outside the repository) and one manifest line per filing records what was done, so an interrupted run resumes.

Usage:
  python3 scripts/26_edgar_download.py index      # the quarterly form.idx files, 1995 to 2025
  <WRDS python> scripts/26_edgar_download.py links   # CIKs linked to the universe (reads the WRDS files)
  python3 scripts/26_edgar_download.py list       # filings of firms linked to the universe; counts only
  python3 scripts/26_edgar_download.py fetch      # the filings themselves
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import filings  # noqa: E402

DATA = Path(os.environ.get("EDGAR_DATA_DIR", "/Volumes/LaCie 3/edgar_data"))
WRDS = Path(os.environ.get("WRDS_DATA_DIR", "/Volumes/LaCie 3/wrds_data"))
BASE = "https://www.sec.gov/Archives/"
YEARS = range(1995, 2026)
RATE = 9.0


def session():
    import requests

    contact = os.environ.get("SEC_CONTACT", "").strip()
    if not contact:
        raise SystemExit("Set SEC_CONTACT (a contact address for SEC's fair-access policy) before running.")
    s = requests.Session()
    s.headers.update({"User-Agent": f"Academic research, non-commercial {contact}", "Accept-Encoding": "gzip, deflate"})
    return s


class Limiter:
    def __init__(self, rate: float):
        self.gap, self.lock, self.next = 1.0 / rate, threading.Lock(), time.monotonic()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = self.next - now
            self.next = max(now, self.next) + self.gap
        if delay > 0:
            time.sleep(delay)


LIMIT = Limiter(RATE)


def get(s, url: str):
    import requests

    for attempt in range(6):
        LIMIT.wait()
        try:
            r = s.get(url, timeout=60)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 404:
            return None
        time.sleep(min(60, 2 ** attempt * (10 if r.status_code in (403, 429) else 1)))
    return None


def index() -> None:
    s = session()
    out = DATA / "index"
    out.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        for q in range(1, 5):
            f = out / f"{year}Q{q}.idx.gz"
            if f.exists():
                continue
            r = get(s, f"{BASE}edgar/full-index/{year}/QTR{q}/form.idx")
            if r is None:
                raise SystemExit(f"index {year}Q{q} failed")
            f.write_bytes(gzip.compress(r.content))
            print(year, q, len(r.content), flush=True)


def linked_ciks() -> pd.DataFrame:
    """CIKs of firms linked, through Compustat and the CRSP-Compustat link, to a stock of the Stage 2 universe."""
    company = pd.read_parquet(WRDS / "company_cik.parquet")
    company["cik"] = pd.to_numeric(company["cik"], errors="coerce")
    links = pd.read_parquet(WRDS / "ccm_links.parquet")
    links = links[links.linktype.isin(["LC", "LU", "LS"]) & links.linkprim.isin(["P", "C"])]
    members = pd.read_parquet(WRDS / "work" / "members.parquet", columns=["permno"]).drop_duplicates()
    links = links.assign(permno=links.permno.astype("Int64"), gvkey=links.gvkey.astype(str))
    members = members.assign(permno=members.permno.astype("Int64"))
    company = company.assign(gvkey=company.gvkey.astype(str).str.zfill(6))
    m = company.dropna(subset=["cik"]).merge(links, on="gvkey").merge(members, on="permno")
    return m[["cik", "gvkey", "permno", "linkdt", "linkenddt"]].drop_duplicates()


def links() -> None:
    """Run with the WRDS environment, which reads the WRDS files. Writes, per CIK, the months in which a stock linked
    to it (link valid that month) was in the universe of the plan, which is the Stage 2 universe."""
    linked = linked_ciks()
    members = pd.read_parquet(WRDS / "work" / "members.parquet", columns=["week", "permno"])
    schedule = pd.read_parquet(WRDS / "work" / "schedule.parquet")
    members["month"] = schedule.signal.dt.to_period("M").astype(str).to_numpy()[members.week.to_numpy()]
    members = members[["permno", "month"]].drop_duplicates().assign(permno=lambda d: d.permno.astype("Int64"))
    m = linked.merge(members, on="permno")
    start = pd.to_datetime(m.linkdt).dt.to_period("M").astype(str)
    end = pd.to_datetime(m.linkenddt.fillna("2099-12-31").replace("E", "2099-12-31"), errors="coerce").fillna(
        pd.Timestamp("2099-12-31")).dt.to_period("M").astype(str)
    m = m[(m.month >= start) & (m.month <= end)]
    m[["cik", "month"]].drop_duplicates().to_csv(DATA / "eligible_months.csv", index=False)
    linked.to_csv(DATA / "linked_ciks.csv", index=False)
    print("CIK-months in the universe", len(m[["cik", "month"]].drop_duplicates()), "CIKs", m.cik.nunique())


def filing_list() -> pd.DataFrame:
    rows = []
    for f in sorted((DATA / "index").glob("[0-9]*.idx.gz")):  # skips macOS "._" companion files on the drive
        rows += filings.parse_form_index(gzip.decompress(f.read_bytes()).decode("latin-1"))
    df = pd.DataFrame(rows)
    # A filing is needed if its firm is in the universe in a month from its filing to 15 months later: it is then a
    # current filing for a signal, or the year-earlier filing it is compared with.
    eligible = pd.read_csv(DATA / "eligible_months.csv")
    months = pd.PeriodIndex(eligible.month, freq="M")
    keys = set(zip(eligible.cik.astype(int), months.astype(int)))
    df = df.drop_duplicates("accession")
    filed = pd.PeriodIndex(df.date_filed.str[:7], freq="M").astype(int)
    need = [any((c, f + k) in keys for k in range(16)) for c, f in zip(df.cik.to_numpy(), filed)]
    df = df[need].sort_values(["date_filed", "cik"], ascending=[False, True]).reset_index(drop=True)
    return df  # newest first, so the filings of the primary test period arrive first


def listing() -> None:
    df = filing_list()
    df.to_parquet(DATA / "filing_list.parquet", index=False)
    print("filings", len(df), "firms", df.cik.nunique())
    print(df.groupby([df.date_filed.str[:4], "form"]).size().unstack(fill_value=0).to_string())


def fetch_one(s, row: dict) -> dict:
    acc, cik, form = row["accession"], row["cik"], row["form"]
    folder = f"{BASE}edgar/data/{cik}/{acc.replace('-', '')}/"
    rec = {"accession": acc, "cik": cik, "form": form, "date_filed": row["date_filed"]}
    page = get(s, f"{folder}{acc}-index.htm")
    if page is None:
        return {**rec, "status": "no_index_page"}
    accepted, main = filings.parse_index_page(page.text, form)
    rec["accepted"] = accepted
    url = f"https://www.sec.gov{main}" if main and main.startswith("/") else (f"{folder}{main}" if main else None)
    if url is None:
        url = f"{BASE}{row['path']}"  # no typed main document: the full submission
    doc = get(s, url)
    if doc is None:
        return {**rec, "status": "no_document", "url": url}
    text = filings.clean_document(doc.content.decode("utf-8", errors="ignore"), form)
    out = DATA / "text" / str(cik) / f"{acc}.txt.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(text.encode("utf-8")))
    return {**rec, "status": "ok", "url": url, "chars": len(text)}


def fetch() -> None:
    todo = pd.read_parquet(DATA / "filing_list.parquet")
    manifest = DATA / "manifest.jsonl"
    done = set()
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "ok":
                done.add(r["accession"])
    todo = todo[~todo.accession.isin(done)]
    print(f"to fetch: {len(todo)} (already done: {len(done)})", flush=True)
    s = session()
    lock, n, t0 = threading.Lock(), 0, time.time()
    with manifest.open("a") as log, ThreadPoolExecutor(max_workers=8) as pool:
        for rec in pool.map(lambda r: fetch_one(s, r), todo.to_dict("records")):
            with lock:
                log.write(json.dumps(rec) + "\n")
                n += 1
                if n % 500 == 0:
                    log.flush()
                    rate = n / (time.time() - t0)
                    print(f"{n}/{len(todo)} filings, {rate:.2f}/s, about {(len(todo) - n) / rate / 3600:.1f} h left",
                          flush=True)


def repair() -> None:
    """Step 0 found that pre-2001 index pages link the form to the firm's folder, so the folder listing was saved in
    place of the filing (design/deviations.md, item 51). Those filings are fetched again from the full submission; the
    acceptance time already recorded is kept. A new manifest line supersedes the old one, so a stopped run resumes.
    Optional argument: the number of filings to repair (a trial)."""
    manifest = DATA / "manifest.jsonl"
    m = pd.DataFrame([json.loads(x) for x in manifest.read_text().splitlines() if x.strip()])
    m = m.drop_duplicates("accession", keep="last")
    bad = m[(m.status == "ok") & m.url.fillna("").str.endswith("/")]
    paths = pd.read_parquet(DATA / "filing_list.parquet").set_index("accession").path
    todo = bad.assign(path=paths.reindex(bad.accession).to_numpy())
    if len(sys.argv) > 2:
        todo = todo.head(int(sys.argv[2]))
    print(f"to repair: {len(todo)}", flush=True)
    s = session()

    def one(r: dict) -> dict:
        rec = {k: r[k] for k in ("accession", "cik", "form", "date_filed", "accepted")}
        url = f"{BASE}{r['path']}"
        doc = get(s, url)
        if doc is None:
            return {**rec, "status": "no_document", "url": url}
        text = filings.clean_document(doc.content.decode("utf-8", errors="ignore"), r["form"])
        (DATA / "text" / str(r["cik"]) / f"{r['accession']}.txt.gz").write_bytes(gzip.compress(text.encode("utf-8")))
        return {**rec, "status": "ok", "url": url, "chars": len(text)}

    lock, n, t0 = threading.Lock(), 0, time.time()
    with manifest.open("a") as log, ThreadPoolExecutor(max_workers=8) as pool:
        for rec in pool.map(one, todo.to_dict("records")):
            with lock:
                log.write(json.dumps(rec) + "\n")
                n += 1
                if n % 500 == 0 or n == len(todo):
                    log.flush()
                    rate = n / (time.time() - t0)
                    print(f"{n}/{len(todo)} repaired, {rate:.2f}/s, about {(len(todo) - n) / rate / 3600:.1f} h left",
                          flush=True)


if __name__ == "__main__":
    {"index": index, "links": links, "list": listing, "fetch": fetch, "repair": repair}[sys.argv[1]]()
