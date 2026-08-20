"""
Harvest physics publication records for North Rhine-Westphalia research
institutions from the OpenAlex API.

Data source: OpenAlex (https://openalex.org), operated by OurResearch.
The OpenAlex corpus is released under CC0. This script only reads the public
REST API and reduces each record to the small set of fields the analysis needs.

Written by Jeel Swami for the NRW Physics Bibliometrics project.
Run:  python3 scripts/harvest_openalex.py
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# OpenAlex asks API users to identify themselves with a contact address. Doing
# so puts requests in the "polite pool", which is faster and more reliable.
# See https://docs.openalex.org/how-to-use-the-api/rate-limits-and-authentication
MAILTO = "jeel.swami@outlook.com"
API = "https://api.openalex.org/works"

YEAR_FROM, YEAR_TO = 2015, 2025

# Field 31 in the OpenAlex topic hierarchy is "Physics and Astronomy".
PHYSICS_FIELD = "fields/31"

# The 12 North Rhine-Westphalia universities that run a physics department,
# plus Forschungszentrum Juelich as a non-university comparator. Every entry
# was checked against the ROR registry: all are active and located in NRW.
INSTITUTIONS = {
    "RWTH Aachen":      {"openalex": "I887968799",  "ror": "04xfq0f34", "city": "Aachen",     "kind": "university"},
    "Bonn":             {"openalex": "I135140700",  "ror": "041nas322", "city": "Bonn",       "kind": "university"},
    "Bochum":           {"openalex": "I904495901",  "ror": "04tsk2644", "city": "Bochum",     "kind": "university"},
    "Dortmund":         {"openalex": "I200332995",  "ror": "01k97gp34", "city": "Dortmund",   "kind": "university"},
    "Duisburg-Essen":   {"openalex": "I62318514",   "ror": "04mz5ra38", "city": "Duisburg/Essen", "kind": "university"},
    "Duesseldorf":      {"openalex": "I44260953",   "ror": "024z2rq82", "city": "Duesseldorf","kind": "university"},
    "Koeln":            {"openalex": "I180923762",  "ror": "00rcxh774", "city": "Cologne",    "kind": "university"},
    "Muenster":         {"openalex": "I22465464",   "ror": "00pd74e08", "city": "Muenster",   "kind": "university"},
    "Siegen":           {"openalex": "I206895457",  "ror": "02azyry73", "city": "Siegen",     "kind": "university"},
    "Wuppertal":        {"openalex": "I167360494",  "ror": "00613ak93", "city": "Wuppertal",  "kind": "university"},
    "Paderborn":        {"openalex": "I206945453",  "ror": "058kzsd48", "city": "Paderborn",  "kind": "university"},
    "Bielefeld":        {"openalex": "I20121455",   "ror": "02hpadn98", "city": "Bielefeld",  "kind": "university"},
    "FZ Juelich":       {"openalex": "I171892758",  "ror": "02nv7yv05", "city": "Juelich",    "kind": "research centre"},
}

OA_TO_KEY = {v["openalex"]: k for k, v in INSTITUTIONS.items()}

SELECT = ",".join([
    "id", "doi", "publication_year", "publication_date", "type",
    "cited_by_count", "fwci", "citation_normalized_percentile",
    "countries_distinct_count", "institutions_distinct_count",
    "open_access", "primary_topic", "primary_location", "authorships",
    "is_retracted", "language",
])

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": f"nrw-physics-bibliometrics/1.0 (+https://github.com/JeelSwami; mailto:{MAILTO})",
        "Accept": "application/json",
    })
    return s


def get_json(s: requests.Session, params: dict, tries: int = 5) -> dict:
    """GET with a simple backoff. OpenAlex is generous but not infinite."""
    params = dict(params, mailto=MAILTO)
    for attempt in range(tries):
        try:
            r = s.get(API, params=params, timeout=120)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("request failed after retries")


def reduce_work(w: dict) -> dict:
    """Keep only what the analysis uses. Full records average ~66 kB each,
    almost all of it repeated affiliation objects, so this cuts the corpus
    down by roughly two orders of magnitude."""
    nrw, countries, ext_inst = set(), set(), set()
    for a in w.get("authorships") or []:
        for c in a.get("countries") or []:
            countries.add(c)
        for inst in a.get("institutions") or []:
            iid = (inst.get("id") or "").rsplit("/", 1)[-1]
            cc = inst.get("country_code")
            if cc:
                countries.add(cc)
            # lineage lets a sub-unit (a clinic, an institute) count towards
            # its parent university, which is how the query selected the work.
            lineage = [x.rsplit("/", 1)[-1] for x in (inst.get("lineage") or [])] or [iid]
            hit = [OA_TO_KEY[x] for x in lineage if x in OA_TO_KEY]
            if hit:
                nrw.update(hit)
            elif iid:
                ext_inst.add(iid)

    auths = w.get("authorships") or []
    cnp = w.get("citation_normalized_percentile") or {}
    oa = w.get("open_access") or {}
    topic = w.get("primary_topic") or {}
    loc = w.get("primary_location") or {}
    src = (loc.get("source") or {}) if isinstance(loc, dict) else {}

    return {
        "id": (w.get("id") or "").rsplit("/", 1)[-1],
        "doi": (w.get("doi") or "").replace("https://doi.org/", "") or None,
        "year": w.get("publication_year"),
        "date": w.get("publication_date"),
        "type": w.get("type"),
        "cited_by_count": w.get("cited_by_count"),
        "fwci": w.get("fwci"),
        "pct": cnp.get("value"),
        "top10": bool(cnp.get("is_in_top_10_percent")),
        "top1": bool(cnp.get("is_in_top_1_percent")),
        "n_countries": w.get("countries_distinct_count"),
        "n_institutions": w.get("institutions_distinct_count"),
        # The API returns at most 100 authorship entries per work, so this is a
        # floor on the true author count, not the count itself.
        "n_authors_listed": len(auths),
        "authors_capped": len(auths) >= 100,
        "is_oa": bool(oa.get("is_oa")),
        "oa_status": oa.get("oa_status"),
        "subfield": ((topic.get("subfield") or {}).get("display_name")),
        "subfield_id": ((topic.get("subfield") or {}).get("id") or "").rsplit("/", 1)[-1] or None,
        "topic": topic.get("display_name"),
        "source": src.get("display_name"),
        "source_id": (src.get("id") or "").rsplit("/", 1)[-1] or None,
        "is_retracted": bool(w.get("is_retracted")),
        "language": w.get("language"),
        "nrw": sorted(nrw),
        "countries": sorted(countries),
        "ext_inst": sorted(ext_inst),
    }


def harvest() -> None:
    s = session()
    ids = "|".join(v["openalex"] for v in INSTITUTIONS.values())
    filt = (
        f"authorships.institutions.lineage:{ids},"
        f"primary_topic.field.id:{PHYSICS_FIELD},"
        f"publication_year:{YEAR_FROM}-{YEAR_TO},"
        f"type:article"
    )

    head = get_json(s, {"filter": filt, "per-page": 1})
    total = head["meta"]["count"]
    print(f"{total} works match the query", flush=True)

    DATA.mkdir(exist_ok=True)
    out = DATA / "works_reduced.jsonl.gz"
    cursor, seen, t0 = "*", 0, time.time()
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        while cursor:
            page = get_json(s, {
                "filter": filt, "select": SELECT, "per-page": 200, "cursor": cursor,
            })
            rows = page["results"]
            if not rows:
                break
            for w in rows:
                fh.write(json.dumps(reduce_work(w), ensure_ascii=False) + "\n")
            seen += len(rows)
            cursor = page["meta"].get("next_cursor")
            print(f"  {seen}/{total}  ({time.time() - t0:.0f}s)", end="\r", flush=True)
            time.sleep(0.12)

    print(f"\nwrote {seen} records to {out} ({out.stat().st_size / 1e6:.1f} MB)")

    meta = {
        "harvested_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "api": "https://api.openalex.org",
        "filter": filt,
        "select": SELECT,
        "records": seen,
        "reported_count": total,
        "institutions": INSTITUTIONS,
        "note": (
            "OpenAlex is a living database. Re-running this script on a later "
            "date will return slightly different counts as records are added, "
            "merged and reclassified."
        ),
    }
    (DATA / "harvest_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("wrote data/harvest_metadata.json")


if __name__ == "__main__":
    sys.exit(harvest())
