"""
Second harvesting pass: authoritative institution membership and
co-authorship aggregates from the OpenAlex API.

Why a second pass is needed
---------------------------
The OpenAlex list endpoint returns at most 100 authorship entries per work.
Physics is full of papers with several hundred authors, so for those works the
returned author list is a truncated view. Checked against individual work
records, NRW affiliations turn up at author positions 130, 442 and 523 in
Planck and Gaia papers, none of which are visible in the list response.

The *filter* itself is not affected. OpenAlex indexes the complete author list,
so filtering on an institution returns every matching work. Only the array we
get back is shortened. This script therefore asks OpenAlex one question per
institution and takes the answer from the index rather than reconstructing it
from truncated arrays. For RWTH Aachen the difference is 4941 works against the
3662 that were visible in pass one, an undercount of about 26 percent.

Data source: OpenAlex (https://openalex.org), OurResearch. Corpus is CC0.

Written by Jeel Swami for the NRW Physics Bibliometrics project.
Run:  python3 scripts/harvest_aggregates.py   (after harvest_openalex.py)
"""

from __future__ import annotations

import csv
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from harvest_openalex import (
    API, INSTITUTIONS, MAILTO, PHYSICS_FIELD, YEAR_FROM, YEAR_TO, get_json, session,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

BASE = f"primary_topic.field.id:{PHYSICS_FIELD},publication_year:{YEAR_FROM}-{YEAR_TO},type:article"


def inst_filter(oa_id: str, extra: str = "") -> str:
    f = f"authorships.institutions.lineage:{oa_id},{BASE}"
    return f + ("," + extra if extra else "")


def membership(s: requests.Session) -> dict[str, list[str]]:
    """One authoritative list of work ids per institution."""
    out = {}
    for key, meta in INSTITUTIONS.items():
        ids, cursor = [], "*"
        while cursor:
            page = get_json(s, {
                "filter": inst_filter(meta["openalex"]),
                "select": "id", "per-page": 200, "cursor": cursor,
            })
            rows = page["results"]
            if not rows:
                break
            ids += [r["id"].rsplit("/", 1)[-1] for r in rows]
            cursor = page["meta"].get("next_cursor")
            time.sleep(0.1)
        out[key] = ids
        print(f"  {key:<16} {len(ids):>6} works", flush=True)
    return out


def country_matrix(s: requests.Session) -> list[dict]:
    """Institution by year by partner country, counted on full author lists."""
    rows = []
    for key, meta in INSTITUTIONS.items():
        for year in range(YEAR_FROM, YEAR_TO + 1):
            page = get_json(s, {
                "filter": inst_filter(meta["openalex"], f"publication_year:{year}"),
                "group_by": "authorships.institutions.country_code",
            })
            for g in page["group_by"]:
                if not g["key"] or g["key"] == "unknown":
                    continue
                # group keys come back as full OpenAlex URLs, e.g.
                # https://openalex.org/countries/DE -> DE
                rows.append({
                    "institution": key, "year": year,
                    "country_code": g["key"].rsplit("/", 1)[-1],
                    "country": g["key_display_name"],
                    "works": g["count"],
                })
            time.sleep(0.1)
        print(f"  {key:<16} countries done", flush=True)
    return rows


def partner_institutions(s: requests.Session) -> list[dict]:
    """Top co-authoring institutions per NRW institution.

    Grouping on lineage rolls a sub-unit up into its parent, which is what you
    want when asking 'which organisations do we publish with'. It also means
    umbrella bodies such as the Helmholtz Association and the Max Planck
    Society appear in their own right, as parents of their member centres.
    OpenAlex returns the 200 largest groups.
    """
    rows = []
    for key, meta in INSTITUTIONS.items():
        page = get_json(s, {
            "filter": inst_filter(meta["openalex"]),
            "group_by": "authorships.institutions.lineage",
        })
        for g in page["group_by"]:
            pid = g["key"].rsplit("/", 1)[-1]
            if pid == meta["openalex"]:
                continue
            rows.append({
                "institution": key, "partner_id": pid,
                "partner": g["key_display_name"], "works": g["count"],
            })
        print(f"  {key:<16} {len(page['group_by'])} partner groups", flush=True)
        time.sleep(0.1)
    return rows


def partner_meta(s: requests.Session, ids: list[str]) -> dict[str, dict]:
    """Country and type for each partner organisation, 50 at a time."""
    out = {}
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        r = s.get("https://api.openalex.org/institutions", params={
            "filter": "openalex_id:" + "|".join(chunk),
            "select": "id,display_name,country_code,type,ror",
            "per-page": 50, "mailto": MAILTO,
        }, timeout=90)
        r.raise_for_status()
        for it in r.json()["results"]:
            out[it["id"].rsplit("/", 1)[-1]] = {
                "country_code": it.get("country_code"),
                "type": it.get("type"),
                "ror": (it.get("ror") or "").rsplit("/", 1)[-1],
            }
        time.sleep(0.1)
    return out


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


def main() -> None:
    s = session()

    print("membership (authoritative institution to work mapping)")
    mem = membership(s)
    with gzip.open(DATA / "institution_membership.csv.gz", "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["institution", "work_id"])
        for k, ids in mem.items():
            w.writerows([[k, i] for i in ids])
    print(f"wrote data/institution_membership.csv.gz ({sum(len(v) for v in mem.values())} rows)")

    print("country co-authorship matrix")
    cm = country_matrix(s)
    write_csv(DATA / "country_collaboration.csv", cm,
              ["institution", "year", "country_code", "country", "works"])

    print("partner institutions")
    pi = partner_institutions(s)
    pmeta = partner_meta(s, sorted({r["partner_id"] for r in pi}))
    for r in pi:
        m = pmeta.get(r["partner_id"], {})
        r["partner_country"] = m.get("country_code")
        r["partner_type"] = m.get("type")
        r["partner_ror"] = m.get("ror")
    write_csv(DATA / "partner_institutions.csv", pi,
              ["institution", "partner_id", "partner", "partner_country",
               "partner_type", "partner_ror", "works"])

    # The 200-group ceiling bites hard for the collaboration-heavy institutions,
    # so record where each list was actually cut. Anyone reusing the file needs
    # to know that a partner missing from an institution's list is not absent,
    # it is merely below that institution's cut-off.
    floors = {}
    for key in INSTITUTIONS:
        rows_k = [r["works"] for r in pi if r["institution"] == key]
        floors[key] = {"groups": len(rows_k), "smallest_partner_kept": min(rows_k) if rows_k else 0}
    print("  partner list cut-offs:",
          ", ".join(f"{k} {v['smallest_partner_kept']}" for k, v in floors.items()))

    meta = json.loads((DATA / "harvest_metadata.json").read_text(encoding="utf-8"))
    meta["aggregates_harvested_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta["membership_counts"] = {k: len(v) for k, v in mem.items()}
    meta["partner_list_truncation"] = {
        "reason": "OpenAlex group_by returns at most the 200 largest groups.",
        "per_institution": floors,
    }
    meta["truncation_note"] = (
        "Institution membership comes from per-institution OpenAlex queries, not "
        "from the authorship arrays in pass one, because those arrays stop at 100 "
        "entries per work."
    )
    (DATA / "harvest_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("updated data/harvest_metadata.json")


if __name__ == "__main__":
    main()
