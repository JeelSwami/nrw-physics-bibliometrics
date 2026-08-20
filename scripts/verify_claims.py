"""
Recompute every published claim from the raw harvest and check it against the
numbers the site and the notebook actually show.

This exists because the analysis, the figures, the README and the web page were
written at different times, and a number that drifts between them is the easiest
mistake to make and the hardest to spot. Each check below recomputes its value
from data/ alone, without reusing anything the notebook exported, then compares.

Run:  python3 scripts/verify_claims.py
Exit status is non-zero if any check fails.
"""

from __future__ import annotations

import gzip
import itertools
import json
import re
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

works = pd.DataFrame(
    [json.loads(l) for l in gzip.open(DATA / "works_reduced.jsonl.gz", "rt")]
).set_index("id")
membership = pd.read_csv(DATA / "institution_membership.csv.gz")
site = json.loads((ROOT / "docs" / "data" / "analysis.json").read_text(encoding="utf-8"))
page = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
readme = (ROOT / "README.md").read_text(encoding="utf-8")

mem = membership.join(
    works[["year", "fwci", "top10", "is_oa", "n_countries", "n_institutions"]], on="work_id")
mem["mega"] = mem.n_institutions >= 50

results: list[tuple[bool, str, str]] = []


def check(name: str, got, want, tol: float = 0.0) -> None:
    if isinstance(got, (int, float)) and isinstance(want, (int, float)):
        ok = abs(got - want) <= tol
    else:
        ok = got == want
    results.append((ok, name, f"computed {got!r} vs published {want!r}"))


# --- corpus ---------------------------------------------------------------
check("article count", len(works), site["meta"]["n_works"])
# The page renders these two from the embedded JSON at load time rather than
# carrying them as literal text, so check the payload the page actually reads.
embedded = json.loads(re.search(
    r'<script id="analysis-data" type="application/json">(.*?)</script>',
    page, re.S).group(1).replace("<\\/", "</"))
check("article count in the page payload", embedded["meta"]["n_works"], len(works))
check("institution count", membership.institution.nunique(), len(site["institutions"]))
check("no duplicate works", works.index.is_unique, True)
check("every membership id is in the corpus",
      set(membership.work_id).issubset(set(works.index)), True)
check("years covered", [int(works.year.min()), int(works.year.max())], site["meta"]["years"])

# --- the truncation trap ---------------------------------------------------
no_nrw = int(works.nrw.map(len).eq(0).sum())
check("articles with no visible NRW affiliation", no_nrw, site["stats"]["no_nrw_visible"])
check("that figure is the one the page reads", embedded["stats"]["no_nrw_visible"], no_nrw)
check("all of them are truncated records",
      bool(works[works.nrw.map(len) == 0].authors_capped.all()), True)

visible = pd.Series([k for lst in works.nrw for k in lst]).value_counts()
authoritative = membership.institution.value_counts()
undercount = round((1 - visible["RWTH Aachen"] / authoritative["RWTH Aachen"]) * 100)
check("RWTH Aachen undercount, percent", undercount, 26)
check("undercount quoted in README", "26 percent" in readme, True)

# --- headline shares -------------------------------------------------------
check("international share", round((works.n_countries > 1).mean() * 100, 1),
      site["stats"]["intl_pct"])
check("open access share", round(works.is_oa.mean() * 100, 1), site["stats"]["oa_pct"])
check("top decile share", round(works.top10.mean() * 100, 1), site["stats"]["top10_pct"])
check("median FWCI", round(works.fwci.median(), 2), site["stats"]["median_fwci"])
check("median institutions per article", int(works.n_institutions.median()),
      site["stats"]["median_institutions"])
check("large collaboration share", round((works.n_institutions >= 50).mean() * 100, 1),
      site["stats"]["mega_pct"])

# --- the central result ----------------------------------------------------
rows = {}
for name, g in mem.groupby("institution"):
    s = g[~g.mega]
    rows[name] = (g.top10.mean() * 100, s.top10.mean() * 100)
impact = pd.DataFrame(rows, index=["all", "small"]).T
rho, p = stats.spearmanr(impact["all"], impact["small"])
check("Spearman rho", round(float(rho), 3), site["stats"]["spearman_top10"])
check("Spearman p", round(float(p), 4), site["stats"]["spearman_top10_p"])

rank_all = impact["all"].rank(ascending=False)
rank_small = impact["small"].rank(ascending=False)
check("Dortmund moves third to tenth",
      (int(rank_all["Dortmund"]), int(rank_small["Dortmund"])), (3, 10))
check("Bielefeld moves tenth to fourth",
      (int(rank_all["Bielefeld"]), int(rank_small["Bielefeld"])), (10, 4))
for key in site["institutions"]:
    check(f"top decile, {key['key']}", round(rows[key["key"]][0], 1), key["top10_all"], 0.05)
    check(f"top decile small teams, {key['key']}", round(rows[key["key"]][1], 1),
          key["top10_small"], 0.05)

# --- the regional network --------------------------------------------------
sets = {k: set(g.work_id) for k, g in membership.groupby("institution")}
small_ids = set(works.index[works.n_institutions < 50])
pairs = {}
for a, b in itertools.combinations(sorted(sets), 2):
    shared = sets[a] & sets[b]
    if shared:
        pairs[(a, b)] = (len(shared), len(shared & small_ids))
check("connected pairs", len(pairs), site["stats"]["pairs_connected"])
check("connected pairs of 78", len(pairs), 74)
check("Bonn and Dortmund, all shared", pairs[("Bonn", "Dortmund")][0], 1163)
check("Bonn and Dortmund, small teams", pairs[("Bonn", "Dortmund")][1], 39)
check("Juelich and RWTH Aachen, all shared", pairs[("FZ Juelich", "RWTH Aachen")][0], 850)
check("Juelich and RWTH Aachen, small teams", pairs[("FZ Juelich", "RWTH Aachen")][1], 708)
check("Juelich and Aachen top the small team ranking",
      max(pairs, key=lambda k: pairs[k][1]), ("FZ Juelich", "RWTH Aachen"))

# --- output trend ----------------------------------------------------------
by_year = works.groupby("year").size()
check("articles in 2015", int(by_year[2015]), 2416)
check("articles in 2025", int(by_year[2025]), 2570)
per = mem.pivot_table(index="institution", columns="year", values="work_id", aggfunc="count")
check("RWTH Aachen growth, percent", round((per.loc["RWTH Aachen", 2025] / per.loc["RWTH Aachen", 2015] - 1) * 100), 60)
check("Muenster growth, percent", round((per.loc["Muenster", 2025] / per.loc["Muenster", 2015] - 1) * 100), 51)

# --- open access -----------------------------------------------------------
oa = works.groupby("year").is_oa.mean() * 100
check("open access 2015, percent", round(float(oa[2015]), 1), 76.6)
check("open access 2025, percent", round(float(oa[2025]), 1), site["oa_by_year"]["2025"])
status = pd.crosstab(works.year, works.oa_status, normalize="index") * 100
for name, year, want in [("bronze", 2015, 25.0), ("bronze", 2025, 3.2),
                         ("hybrid", 2015, 8.2), ("hybrid", 2025, 34.9),
                         ("diamond", 2015, 14.4), ("diamond", 2025, 23.6),
                         ("green", 2015, 25.6), ("green", 2025, 12.9)]:
    check(f"{name} {year}, percent", round(float(status.loc[year, name]), 1), want)

# --- subfield profile claims ----------------------------------------------
prof = pd.crosstab(mem.institution,
                   membership.join(works[["subfield"]], on="work_id").subfield,
                   normalize="index") * 100
check("Siegen nuclear and high energy, percent",
      round(float(prof.loc["Siegen", "Nuclear and High Energy Physics"]), 1), 79.9)
check("Wuppertal nuclear and high energy, percent",
      round(float(prof.loc["Wuppertal", "Nuclear and High Energy Physics"]), 1), 80.0)
check("Paderborn atomic molecular and optical, percent",
      round(float(prof.loc["Paderborn", "Atomic and Molecular Physics, and Optics"]), 1), 69.0)
check("Cologne is the most astronomy heavy",
      prof["Astronomy and Astrophysics"].idxmax(), "Koeln")

# --- baselines quoted from the API ----------------------------------------
b = {r["scope"]: r for r in site["baselines"]["table"]}
check("NRW share of German physics output, percent",
      round(len(works) / b["Germany physics articles"]["articles"] * 100, 1), 19.0, 0.1)
check("NRW share of world physics output, percent",
      round(len(works) / b["world physics articles"]["articles"] * 100, 1), 1.9, 0.05)
check("world top decile flag rate, percent", b["world physics articles"]["top decile %"], 18.0)
check("German physics top decile, percent used on the dumbbell",
      b["Germany physics articles"]["top decile %"], 36.7)
check("36.7 appears on the page", "36.7" in page, True)

# --- threshold labels match the filters that produced them -----------------
# OpenAlex range filters are exclusive, so "institutions_distinct_count:>199"
# means at least 200, not more than 200. Mislabelling these once already put
# the wrong wording on the site, so the labels are checked rather than trusted.
mega_labels = [r["threshold"] for r in site["baselines"]["mega"]]
check("threshold labels say 'at least'",
      all(l.startswith("at least ") for l in mega_labels), True)
check("no 'more than N institutions' wording survives on the page",
      re.search(r"more than (\d+|one hundred|two hundred) institutions", page) is None, True)
check("NRW at-least-200 count", site["baselines"]["mega"][2]["NRW set"], 1345)
check("NRW share at that threshold, percent",
      round(1345 / 1598 * 100), 84)

# --- integrity of the published files -------------------------------------
check("page carries no non-ascii bytes",
      max((ROOT / "docs" / "index.html").read_bytes()) < 128, True)
EM, EN = "\u2014", "\u2013"
check("page has no em dash or en dash", (EM in page or EN in page), False)
check("README has no em dash or en dash",
      (EM in readme or EN in readme), False)
check("every DOI cited on the page is well formed",
      all(re.match(r"10\.\d{4,9}/\S+$", d) for d in re.findall(r"doi\.org/(10\.\S+?)\"", page)), True)

# --- optional: re-query the API for the hardcoded baselines ----------------
# The world and Germany figures are literals in the notebook, so they age
# silently. Run with --live to confirm they still match OpenAlex.
if "--live" in sys.argv:
    import requests

    MAILTO = "jeel.swami@outlook.com"
    S = requests.Session()
    S.headers.update({"User-Agent": f"nrw-verify/1.0 (mailto:{MAILTO})"})

    def count(filt: str) -> int:
        r = S.get("https://api.openalex.org/works",
                  params={"filter": filt, "per-page": 1, "mailto": MAILTO}, timeout=60)
        r.raise_for_status()
        return r.json()["meta"]["count"]

    B = "primary_topic.field.id:fields/31,publication_year:2015-2025,type:article"
    DE = B + ",authorships.institutions.country_code:DE"
    ids = "|".join(i["openalex"] for i in site["institutions"])
    NRW = B + f",authorships.institutions.lineage:{ids}"
    bt = {r["scope"]: r for r in site["baselines"]["table"]}
    mg = {r["threshold"]: r for r in site["baselines"]["mega"]}

    check("live: world articles", count(B), bt["world physics articles"]["articles"])
    check("live: world top decile flag",
          count(B + ",citation_normalized_percentile.is_in_top_10_percent:true"), 256_697)
    check("live: Germany articles", count(DE), bt["Germany physics articles"]["articles"])
    check("live: Germany top decile flag",
          count(DE + ",citation_normalized_percentile.is_in_top_10_percent:true"), 51_444)
    for label, thr in [("at least 50 institutions", 49),
                       ("at least 100 institutions", 99),
                       ("at least 200 institutions", 199)]:
        q = f",institutions_distinct_count:>{thr}"
        check(f"live: world, {label}", count(B + q), mg[label]["world"])
        check(f"live: NRW, {label}", count(NRW + q), mg[label]["NRW set"])
    # The corpus itself drifts as OpenAlex adds and merges records.
    drift = count(NRW) - len(works)
    print(f"note: live NRW count differs from the harvest by {drift:+d} "
          f"({drift / len(works) * 100:+.3f}%), which is normal database movement.")

# --- report ----------------------------------------------------------------
failed = [r for r in results if not r[0]]
for ok, name, detail in results:
    if not ok:
        print(f"FAIL  {name}: {detail}")
print(f"\n{len(results) - len(failed)} of {len(results)} checks passed.")
if failed:
    sys.exit(1)
print("Every published claim matches the harvested data.")
