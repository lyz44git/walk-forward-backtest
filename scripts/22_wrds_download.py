"""Part 7, Stage 2: download CRSP and Compustat from WRDS for academic research (design/breadth_plan.md).

Licensed data never enter this repository. They are written to WRDS_DATA_DIR, outside it. The WRDS login comes from the
user's own ~/.pgpass and WRDS_USERNAME. Each file is written once and checked against a row count from the server, so an
interrupted run resumes where it stopped.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import wrds

OUT = Path(os.environ["WRDS_DATA_DIR"])
FIRST_YEAR, LAST_YEAR = 1969, 2025

DAILY = """permno, dlycaldt as date, dlyret, dlyretx, dlyprc, dlyclose, dlyhigh, dlylow, dlybid, dlyask, dlyvol, shrout,
dlycap, dlycumfacpr, dlycumfacshr, siccd, primaryexch, sharetype, securitytype, securitysubtype, usincflg, issuertype,
conditionaltype, tradingstatusflg"""
DAILY_WHERE = "securitytype = 'EQTY' and primaryexch in ('N', 'A', 'Q')"

ANNUAL = """gvkey, datadate, fyear, fyr, at, ceq, seq, txditc, txdb, itcb, pstk, pstkrv, pstkl, lt, mib, sale, revt, cogs,
xsga, xint, xrd, ib, ibc, ni, oancf, dp, act, lct, che, dlc, txp, csho, ajex, epspx, sstk, prstkc, dvc"""
ANNUAL_WHERE = "indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C' and datadate >= '1965-01-01'"
QUARTERLY = """gvkey, datadate, fyearq, fqtr, fyr, rdq, atq, ceqq, seqq, ltq, saleq, revtq, cogsq, xsgaq, xintq, ibq, niq,
oancfy, dpq, actq, lctq, cheq, dlcq, txpq, cshoq, ajexq"""

TABLES = {
    "stkdelists": ("select * from crsp.stkdelists", "select count(*) n from crsp.stkdelists"),
    "dsedelist": ("select permno, dlstdt, dlstcd, dlret from crsp.dsedelist",
                  "select count(*) n from crsp.dsedelist"),
    "ccm_links": ("select gvkey, lpermno as permno, linktype, linkprim, linkdt, linkenddt from crsp.ccmxpf_lnkhist "
                  "where lpermno is not null",
                  "select count(*) n from crsp.ccmxpf_lnkhist where lpermno is not null"),
    "funda": (f"select {ANNUAL} from comp.funda where {ANNUAL_WHERE}",
              f"select count(*) n from comp.funda where {ANNUAL_WHERE}"),
    "fundq": (f"select {QUARTERLY} from comp.fundq where {ANNUAL_WHERE}",
              f"select count(*) n from comp.fundq where {ANNUAL_WHERE}"),
}


def fetch(db, query: str, count_query: str, path: Path, manifest: dict) -> None:
    key = str(path.relative_to(OUT))
    if path.exists() and key in manifest:
        return
    expected = int(db.raw_sql(count_query)["n"].iloc[0])
    frame = db.raw_sql(query)
    if len(frame) != expected:
        raise RuntimeError(f"{key}: {len(frame)} rows received, {expected} on the server")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    frame.to_parquet(partial, compression="zstd", index=False)
    os.replace(partial, path)
    manifest[key] = {"rows": expected, "bytes": path.stat().st_size}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(key, expected, f"{path.stat().st_size / 1e6:.1f} MB", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    db = wrds.Connection(wrds_username=os.environ["WRDS_USERNAME"])
    for name, (query, count_query) in TABLES.items():
        fetch(db, query, count_query, OUT / f"{name}.parquet", manifest)
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        span = f"dlycaldt between '{year}-01-01' and '{year}-12-31'"
        fetch(db, f"select {DAILY} from crsp.dsf_v2 where {DAILY_WHERE} and {span}",
              f"select count(*) n from crsp.dsf_v2 where {DAILY_WHERE} and {span}",
              OUT / "crsp_daily" / f"y{year}.parquet", manifest)
    db.close()
    total_rows = sum(v["rows"] for k, v in manifest.items() if k.startswith("crsp_daily"))
    total_gb = sum(v["bytes"] for v in manifest.values()) / 1e9
    print(f"DONE daily rows {total_rows}, all files {total_gb:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
