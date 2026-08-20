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

# --- integrity of the published files -------------------------------------
check("page carries no non-ascii bytes",
      max((ROOT / "docs" / "index.html").read_bytes()) < 128, True)
check("page has no em dash or en dash", ("—" in page or "–" in page), False)
check("README has no em dash or en dash",
      ("—" in readme or "–" in readme), False)
check("every DOI cited on the page is well formed",
      all(re.match(r"10\.\d{4,9}/\S+$", d) for d in re.findall(r"doi\.org/(10\.\S+?)\"", page)), True)

# --- report ----------------------------------------------------------------
failed = [r for r in results if not r[0]]
for ok, name, detail in results:
    if not ok:
        print(f"FAIL  {name}: {detail}")
print(f"\n{len(results) - len(failed)} of {len(results)} checks passed.")
if failed:
    sys.exit(1)
print("Every published claim matches the harvested data.")
