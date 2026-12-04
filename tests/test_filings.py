"""Part 10 (design/text_signal_plan.md): index parsing and document cleaning, on synthetic text only."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qmb import filings  # noqa: E402

INDEX = """Form Type   Company Name                                                  CIK         Date Filed  File Name
---------------------------------------------------------------------------------------------------------------------------------------------
10-K        ACME WIDGETS INC                                              1234567     2015-03-02  edgar/data/1234567/0001234567-15-000004.txt
10-K/A      ACME WIDGETS INC                                              1234567     2015-04-02  edgar/data/1234567/0001234567-15-000009.txt
10-Q        BETA  HOLDINGS  CORP                                          765         2015-05-08  edgar/data/765/0000765000-15-000021.txt
8-K         ACME WIDGETS INC                                              1234567     2015-05-09  edgar/data/1234567/0001234567-15-000011.txt
"""

PAGE = """<div class="infoHead">Accepted</div>
<div class="info">2015-03-02 16:05:11</div>
<table class="tableFile" summary="Document Format Files">
<tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
<tr><td>1</td><td>10-K</td><td><a href="/ix?doc=/Archives/edgar/data/1234567/000123456715000004/acme-10k.htm">acme-10k.htm</a></td><td>10-K</td><td>1 MB</td></tr>
<tr><td>2</td><td>EX-21</td><td><a href="/Archives/edgar/data/1234567/000123456715000004/ex21.htm">ex21.htm</a></td><td>EX-21</td><td>9 kB</td></tr>
</table>"""


def test_index_keeps_listed_forms_only():
    rows = filings.parse_form_index(INDEX)
    assert [r["form"] for r in rows] == ["10-K", "10-Q"]
    assert rows[0]["accession"] == "0001234567-15-000004"
    assert rows[1]["cik"] == 765 and rows[1]["date_filed"] == "2015-05-08"


def test_index_page_gives_acceptance_and_main_document():
    accepted, main = filings.parse_index_page(PAGE, "10-K")
    assert accepted == "2015-03-02 16:05:11"
    assert main == "/Archives/edgar/data/1234567/000123456715000004/acme-10k.htm"
    assert filings.parse_index_page(PAGE, "10-Q") == ("2015-03-02 16:05:11", None)


def test_cleaning_removes_tables_and_hidden_xbrl():
    raw = ("<html><body><div style='display:none'><ix:header>dei:Hidden 123</ix:header></div>"
           "<p>Risk&nbsp;factors &amp; outlook.</p><table><tr><td>Revenue</td><td>1,000</td></tr></table>"
           "<p>We expect growth.</p></body></html>")
    text = filings.clean_document(raw)
    assert "Risk factors & outlook." in text and "We expect growth." in text
    assert "Revenue" not in text and "Hidden" not in text


def test_cleaning_full_submission_keeps_first_document():
    raw = ("<SEC-DOCUMENT><DOCUMENT><TYPE>10-K<TEXT>Annual report prose.<TABLE>1 2 3</TABLE></TEXT></DOCUMENT>"
           "<DOCUMENT><TYPE>EX-27<TEXT>Exhibit text</TEXT></DOCUMENT></SEC-DOCUMENT>")
    text = filings.clean_document(raw)
    assert text == "Annual report prose."


OLD_PAGE = """<div class="infoHead">Accepted</div>
<div class="info">1997-12-31 00:00:00</div>
<table class="tableFile" summary="Document Format Files">
<tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
<tr><td>1</td><td></td><td><a href="/Archives/edgar/data/825410/"></a></td><td>10-K</td><td>&nbsp;</td></tr>
<tr><td>&nbsp;</td><td>Complete submission text file</td><td><a href="/Archives/edgar/data/825410/0000825410-97-000006.txt">0000825410-97-000006.txt</a></td><td>&nbsp;</td><td>97 kB</td></tr>
</table>"""


def test_pre_2001_index_page_link_to_folder_is_not_a_document():
    assert filings.parse_index_page(OLD_PAGE, "10-K") == ("1997-12-31 00:00:00", None)


def test_cleaning_full_submission_picks_the_document_of_the_form():
    raw = ("<SEC-DOCUMENT><DOCUMENT><TYPE>CORRESP\n<TEXT>Cover letter.</TEXT></DOCUMENT>"
           "<DOCUMENT><TYPE>10-K405\n<SEQUENCE>2\n<TEXT>Annual report prose.</TEXT></DOCUMENT></SEC-DOCUMENT>")
    assert filings.clean_document(raw, "10-K405") == "Annual report prose."
    assert filings.clean_document(raw) == "Cover letter."
    assert filings.clean_document(raw, "10-Q") == "Cover letter."
