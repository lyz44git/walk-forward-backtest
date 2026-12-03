"""Parts 10 and 6b: two small WRDS tables, written to WRDS_DATA_DIR outside the repository.

- company_cik.parquet: Compustat gvkey to SEC CIK (comp.company), for linking EDGAR filings to CRSP (design/text_signal_plan.md).
- stock_tickers.parquet: CRSP ticker histories, for the 100 large stocks of Part 6b (design/tick_costs_extension_plan.md).

The WRDS login comes from the user's own ~/.pgpass and WRDS_USERNAME, as in scripts/22_wrds_download.py.
"""
from __future__ import annotations

import os
from pathlib import Path

import wrds

OUT = Path(os.environ["WRDS_DATA_DIR"])


def main() -> None:
    db = wrds.Connection(wrds_username=os.environ["WRDS_USERNAME"])
    company = db.raw_sql("select gvkey, cik, conm from comp.company where cik is not null")
    company.to_parquet(OUT / "company_cik.parquet", index=False)
    print("company_cik", len(company))
    try:
        names = db.raw_sql("select permno, ticker, secinfostartdt as start, secinfoenddt as end "
                           "from crsp.stksecurityinfohist where ticker is not null")
    except Exception:
        names = db.raw_sql("select permno, ticker, namedt as start, nameenddt as end from crsp.stocknames "
                           "where ticker is not null")
    names.to_parquet(OUT / "stock_tickers.parquet", index=False)
    print("stock_tickers", len(names))
    db.close()


if __name__ == "__main__":
    main()
