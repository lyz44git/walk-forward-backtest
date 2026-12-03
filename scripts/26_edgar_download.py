"""Part 10 (design/text_signal_plan.md): download the main document of each 10-K and 10-Q of the universe's firms.

Filings come from SEC EDGAR within its fair-access limits (at most 8 requests a second, below SEC's 10) with a declared
contact. The contact is read from SEC_CONTACT, which the user sets; the request header states academic, non-commercial
research use. Raw files are not kept. The cleaned prose of each main document is written, compressed, to EDGAR_DATA_DIR
(outside the repository) and one manifest line per filing records what was done, so an interrupted run resumes.

Usage:
  python3 scripts/26_edgar_download.py index      # the quarterly form.idx files, 1995 to 2025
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
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import filings  # noqa: E402

DATA = Path(os.environ.get("EDGAR_DATA_DIR", "/Volumes/LaCie 3/edgar_data"))
WRDS = Path(os.environ.get("WRDS_DATA_DIR", "/Volumes/LaCie 3/wrds_data"))
BASE = "https://www.sec.gov/Archives/"
YEARS = range(1995, 2026)
RATE = 8.0


def session() -> requests.Session:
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


def get(s: requests.Session, url: str) -> requests.Response | None:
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
    m = company.dropna(subset=["cik"]).merge(links, on="gvkey").merge(members, on="permno")
    return m[["cik", "gvkey", "permno", "linkdt", "linkenddt"]].drop_duplicates()


def filing_list() -> pd.DataFrame:
    rows = []
    for f in sorted((DATA / "index").glob("*.idx.gz")):
        rows += filings.parse_form_index(gzip.decompress(f.read_bytes()).decode("latin-1"))
    df = pd.DataFrame(rows)
    ciks = set(linked_ciks().cik.astype(int))
    df = df[df.cik.isin(ciks)].drop_duplicates("accession").sort_values(["date_filed", "cik"]).reset_index(drop=True)
    return df


def listing() -> None:
    df = filing_list()
    df.to_parquet(DATA / "filing_list.parquet", index=False)
    print("filings", len(df), "firms", df.cik.nunique())
    print(df.groupby([df.date_filed.str[:4], "form"]).size().unstack(fill_value=0).to_string())


def fetch_one(s: requests.Session, row: dict) -> dict:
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
    text = filings.clean_document(doc.content.decode("utf-8", errors="ignore"))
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


if __name__ == "__main__":
    {"index": index, "list": listing, "fetch": fetch}[sys.argv[1]]()
