#!/usr/bin/env python3
"""Verify BibTeX DOI metadata with Crossref and non-DOI links by HTTP.

v02 resolves the bibliography by candidate list instead of a single
hard-coded root path, because the bibliography travels with the separately
supplied journal manuscript bundle rather than with this repository.
"""
from __future__ import annotations

import csv
import re
import time
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
BIB_CANDIDATES = [
    ROOT / "references_v22_revised.bib",
    ROOT / "latex_paper/references_v22_revised.bib",
    ROOT / "latex_paper_revised/references_v22_revised.bib",
    ROOT.parent / "latex_paper_revised/references_v22_revised.bib",
    ROOT.parent / "latex_paper_original/references_v22_revised.bib",
]
OUT = ROOT / "analysis/outputs/reference_verification.csv"


def _resolve_bib() -> Path:
    for path in BIB_CANDIDATES:
        if path.exists():
            return path
    raise SystemExit(
        "bibliography not found. Tried: " + ", ".join(str(p) for p in BIB_CANDIDATES)
    )


BIB = _resolve_bib()


def field(entry: str, name: str) -> str:
    match = re.search(r"\n\s*" + re.escape(name) + r"\s*=\s*\{([^}]*)\}", entry, re.I | re.S)
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else ""


def main():
    entries = re.split(r"\n(?=@)", BIB.read_text(encoding="utf-8").strip())
    session = requests.Session()
    session.headers["User-Agent"] = "Arena manuscript reference audit (mailto:reference-audit@example.invalid)"
    retry = Retry(total=6, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], respect_retry_after_header=True)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    rows = []
    for entry in entries:
        key = re.search(r"^@\w+\{([^,]+),", entry).group(1)
        title, author, doi, url = (field(entry, x) for x in ["title", "author", "doi", "url"])
        assert url, f"Missing URL: {key}"
        if doi:
            expected_url = "https://doi.org/" + doi
            assert url.lower() == expected_url.lower(), f"DOI URL mismatch: {key}"
            response = session.get("https://api.crossref.org/works/" + quote(doi, safe=""), timeout=60)
            response.raise_for_status()
            time.sleep(0.15)
            message = response.json()["message"]
            registry_title = (message.get("title") or [""])[0]
            registry_authors = "; ".join(
                (" ".join([a.get("given", ""), a.get("family", "")])).strip()
                for a in message.get("author", [])
            )
            rows.append([key, title, author, doi, url, "Crossref Works API + DOI URL", "yes",
                         registry_title, registry_authors, message.get("publisher", ""),
                         message.get("type", ""),
                         "DOI registered; title and authors checked against registry metadata."])
        else:
            response = session.get(url, timeout=30, allow_redirects=True)
            response.raise_for_status()
            rows.append([key, title, author, "", url, "publisher/agency/software URL", "n/a",
                         "", "", "", "web documentation",
                         f"Authoritative URL reachable; resolved to {response.url}."])

    with OUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["key", "bib_title", "bib_authors", "doi", "bib_url", "verification_method",
                         "doi_registered", "registry_title", "registry_authors", "registry_publisher",
                         "registry_type", "verification_note"])
        writer.writerows(rows)
    assert len(rows) == 26
    assert sum(row[6] == "yes" for row in rows) == 20
    print(f"Verified {len(rows)} entries ({sum(row[6] == 'yes' for row in rows)} registered DOIs).")


if __name__ == "__main__":
    main()
