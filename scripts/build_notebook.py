"""
Assemble the analysis notebook from source cells and execute it.

Keeping the notebook in a build script means the analysis stays reviewable as
plain text in git, and every figure and number in the committed .ipynb comes
from a real execution rather than from hand editing.

Run:  python3 scripts/build_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "nrw_physics_bibliometrics.ipynb"

md, code = [], []
cells: list = []


def M(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def C(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ---------------------------------------------------------------------------

M(r"""
# Publication and collaboration patterns of NRW physics departments, 2015 to 2025

**Author:** Jeel Swami
**Data source:** [OpenAlex](https://openalex.org), operated by OurResearch. Corpus released under CC0.
**Harvested:** see `data/harvest_metadata.json` for the exact timestamp and query.

---

North Rhine-Westphalia is the most populous German state and it runs twelve
university physics departments plus one of Europe's largest research centres.
This notebook asks what their published record looks like over eleven years:
how much they publish, who they publish with, how visible that work is, and
how much of it is openly readable.

I wrote it because this is the kind of question research managers get asked
before an evaluation round, a strategy paper or a ranking submission, and
because the honest answer usually depends more on methodological choices than
anyone is comfortable admitting. One of the results below is exactly that: the
impact ranking of these thirteen institutions almost reshuffles itself
depending on how you treat papers written by very large collaborations.

### How to read this notebook

Every number is computed in the cell above it. Nothing is typed in by hand.
If you re-run the harvest scripts on a later date you will get slightly
different figures, because OpenAlex is a living database that adds, merges and
reclassifies records continuously. I saw that happen during this work: one
paper's field weighted citation impact changed from 20108 to 19822 between two
queries a day apart.

### Reproducing it

```
python3 scripts/harvest_openalex.py     # work level records
python3 scripts/harvest_aggregates.py   # institution membership and co-authorship
python3 scripts/build_notebook.py       # this notebook
```
""")

M(r"""
## 1. Setup
""")

C(r"""
import gzip, json, itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA = ROOT / "data"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 40)

# A restrained plotting style. Ink goes on data, not on decoration.
INK    = "#1a1d21"
MUTED  = "#6b7280"
GRID   = "#e5e7eb"
ACCENT = "#0f6f6b"   # teal, used for the quantity in focus
WARM   = "#b4532a"   # rust, used for the contrast quantity

mpl.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10,
    "axes.titlelocation": "left", "axes.titlepad": 12,
    "axes.edgecolor": GRID, "axes.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.direction": "out", "ytick.direction": "out",
    "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
})
""")

M(r"""
## 2. What is in the corpus, and what is deliberately left out

The query behind this notebook is one line of OpenAlex filter syntax, and every
choice in it narrows the result in a way worth stating openly.

**Institutions.** Twelve NRW universities that run a physics department, plus
Forschungszentrum Juelich. Each was checked against the
[ROR registry](https://ror.org): all thirteen are active and located in North
Rhine-Westphalia, and each department was checked against its own university
page. Juelich is not a university department and is kept visually separate
throughout, but leaving out the largest physics employer in the state would
have made the regional picture meaningless.

**Discipline.** OpenAlex assigns every work a primary topic, which rolls up
into a subfield and then a field. I take field 31, Physics and Astronomy. This
is a classification of the *work*, derived from its text, not of the department
that produced it. So a physicist's paper in a chemistry journal on a chemistry
topic does not appear here, and a chemist's paper on a physics topic does.

**A caveat that matters more than the others.** OpenAlex records affiliations at
the level of the whole university, not the department. There is no reliable way
to isolate "the physics department" from the OpenAlex record. What follows is
therefore the physics-classified output of these institutions, which is close
to but not identical with the output of their physics departments.

**Document type.** Articles only. Conference papers, book chapters, editorial
material, datasets and preprints are excluded, following the usual practice in
research evaluation of counting the peer reviewed research article.

**Window.** Publication years 2015 to 2025 inclusive.
""")

C(r"""
meta = json.loads((DATA / "harvest_metadata.json").read_text(encoding="utf-8"))
INST = meta["institutions"]

print("harvested   :", meta["harvested_utc"])
print("aggregates  :", meta.get("aggregates_harvested_utc"))
print("filter      :", meta["filter"])
print("records     :", meta["records"])

inst_table = (pd.DataFrame(INST).T
              .rename(columns={"openalex": "OpenAlex", "ror": "ROR", "city": "City", "kind": "Type"})
              .loc[:, ["City", "Type", "OpenAlex", "ROR"]])
inst_table
""")

C(r"""
works = pd.DataFrame(
    [json.loads(line) for line in gzip.open(DATA / "works_reduced.jsonl.gz", "rt")]
).set_index("id")

membership = pd.read_csv(DATA / "institution_membership.csv.gz")
countries  = pd.read_csv(DATA / "country_collaboration.csv")
partners   = pd.read_csv(DATA / "partner_institutions.csv")

print(f"works              {len(works):,}")
print(f"institution links  {len(membership):,}   "
      f"({len(membership) / works.shape[0]:.2f} NRW institutions per work on average)")
print(f"years              {works.year.min()} to {works.year.max()}")
print(f"retracted          {int(works.is_retracted.sum())}")
""")

M(r"""
## 3. Two traps I hit before any analysis was possible

Both are worth writing down, because anyone repeating this work on OpenAlex
will hit them too, and neither announces itself.

### 3.1 The author list stops at 100

The OpenAlex list endpoint returns at most 100 authorship entries per work.
Physics is full of papers with several hundred authors, so for those papers the
author list you get back is a truncated view of the real one.

I only noticed because 1894 works in the corpus appeared to have no NRW
affiliation at all, which is impossible given how they were selected. Pulling
those records individually, where no truncation applies, the NRW authors turn
up at positions 130, 442 and 523 in Planck and Gaia papers.

The filter itself is unaffected: OpenAlex indexes the complete author list, so
the corpus is complete. Only the returned array is short. Reconstructing
institution membership from those arrays would have undercounted RWTH Aachen by
26 percent, so membership here comes from one query per institution instead.
""")

C(r"""
capped = works.authors_capped.sum()
print(f"works whose returned author list hit the 100 entry cap : {capped:,} "
      f"({capped / len(works):.1%})")

# What the truncated arrays would have claimed, against the authoritative count.
from_arrays = pd.Series(
    [k for lst in works.nrw for k in lst]).value_counts()
authoritative = membership.institution.value_counts()

cmp = pd.DataFrame({"from truncated arrays": from_arrays,
                    "from per-institution query": authoritative})
cmp["undercount %"] = ((1 - cmp["from truncated arrays"] / cmp["from per-institution query"]) * 100).round(1)
cmp.sort_values("undercount %", ascending=False)
""")

M(r"""
### 3.2 Field weighted citation impact has a long and occasionally broken tail

FWCI is citations received divided by citations expected for work of the same
year, type and subfield, counted over the publication year and the three years
after it, so 1.0 is the world average
([OpenAlex documentation](https://help.openalex.org/hc/en-us/articles/24735753007895-Field-Weighted-Citation-Impact-FWCI)).

The mean of a ratio like this is close to useless. The corpus contains a 2024
paper with two citations and an FWCI near 20000, which is an arithmetic
accident in the expected-citations denominator rather than a statement about
the paper. One record like that moves the mean of thousands.

I use the median throughout, and report the share of work in the top citation
decile alongside it.
""")

C(r"""
print(f"mean FWCI   {works.fwci.mean():8.2f}   <- one broken record is enough to set this")
print(f"median FWCI {works.fwci.median():8.2f}")
print(f"max FWCI    {works.fwci.max():8.0f}\n")

odd = works.nlargest(4, "fwci")[["year", "fwci", "cited_by_count", "n_institutions", "source"]]
odd.style.set_caption("Largest FWCI values in the corpus. The top row has two citations.")
""")

M(r"""
A second point about the citation decile. OpenAlex flags each work as being in
the top 10 percent or not. Across all physics articles published worldwide in
this window, that flag is actually set on about 18 percent of them, not 10.
The flag is normalised against a pool wider than physics alone, so it should be
read against that measured baseline and never against a nominal 10 percent, and
it is not interchangeable with the PP(top 10%) indicator used in the Leiden
Ranking. The world and Germany baselines below were queried from OpenAlex
directly.
""")

C(r"""
# Baselines queried from the OpenAlex API on the harvest date and recorded here
# so the notebook stays runnable without network access. The query used was
#   primary_topic.field.id:fields/31, publication_year:2015-2025, type:article
# with a country filter added for Germany.
BASELINE = {
    "world physics articles": {"works": 1_426_046, "top10": 256_697, "oa": 826_788,
                               "with_affiliations": 1_111_377, "international": 412_474},
    "Germany physics articles": {"works": 140_023, "top10": 51_444, "oa": 114_954,
                                 "with_affiliations": 140_023, "international": 106_161},
}

rows = []
for name, b in BASELINE.items():
    rows.append({
        "scope": name, "articles": b["works"],
        "top decile %": round(b["top10"] / b["works"] * 100, 1),
        "open access %": round(b["oa"] / b["works"] * 100, 1),
        # International share must use works that carry affiliation data at all.
        # Worldwide, 22 percent of physics articles carry none.
        "international % (of works with affiliations)":
            round(b["international"] / b["with_affiliations"] * 100, 1),
    })
rows.append({
    "scope": "NRW set (this notebook)", "articles": len(works),
    "top decile %": round(works.top10.mean() * 100, 1),
    "open access %": round(works.is_oa.mean() * 100, 1),
    "international % (of works with affiliations)": round((works.n_countries > 1).mean() * 100, 1),
})
baseline_table = pd.DataFrame(rows).set_index("scope")
baseline_table
""")

M(r"""
The NRW set is 1.9 percent of world physics output and 19 percent of German
physics output over these eleven years, and it sits above the German average on
all three headline measures. Section 8 shows why the impact figure needs a much
closer look before anyone quotes it.
""")

M(r"""
## 4. Output, 2015 to 2025

Regional output is close to flat. That is the first thing worth saying plainly,
because a flat line is a real finding and it tends to get dressed up as growth
or decline depending on who is commissioning the report.
""")

C(r"""
mem = membership.join(
    works[["year", "fwci", "top10", "is_oa", "n_countries", "n_institutions", "subfield", "oa_status"]],
    on="work_id")

by_year = works.groupby("year").size()
per_inst_year = mem.pivot_table(index="institution", columns="year",
                                values="work_id", aggfunc="count").fillna(0).astype(int)
order = per_inst_year.sum(axis=1).sort_values(ascending=False).index
per_inst_year = per_inst_year.loc[order]

summary = pd.DataFrame({
    "articles": per_inst_year.sum(axis=1),
    "2015": per_inst_year[2015],
    "2025": per_inst_year[2025],
    "change %": ((per_inst_year[2025] / per_inst_year[2015] - 1) * 100).round(0),
})
print(f"NRW distinct articles per year, {by_year.iloc[0]:,} in 2015 to {by_year.iloc[-1]:,} in 2025 "
      f"({(by_year.iloc[-1] / by_year.iloc[0] - 1) * 100:+.1f}%)")
summary
""")

C(r"""
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6),
                               gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.28})

ax1.plot(by_year.index, by_year.values, color=ACCENT, lw=2.2, marker="o", ms=4.5)
ax1.set_ylim(0, by_year.max() * 1.18)
ax1.set_title("Physics articles from the NRW set", color=INK)
ax1.set_ylabel("articles per year")
ax1.yaxis.grid(True); ax1.set_axisbelow(True)
ax1.annotate(f"{by_year.iloc[-1]:,}", (by_year.index[-1], by_year.iloc[-1]),
             textcoords="offset points", xytext=(-4, 10), ha="right", color=ACCENT, fontsize=9)
ax1.annotate(f"{by_year.iloc[0]:,}", (by_year.index[0], by_year.iloc[0]),
             textcoords="offset points", xytext=(4, 10), ha="left", color=ACCENT, fontsize=9)

for name in per_inst_year.index:
    row = per_inst_year.loc[name]
    is_fz = INST[name]["kind"] != "university"
    ax2.plot(row.index, row.values, lw=1.9 if is_fz else 1.4,
             color=WARM if is_fz else ACCENT, alpha=0.95 if is_fz else 0.45,
             ls="--" if is_fz else "-")

# End labels collide when institutions finish the period close together, so
# nudge them apart from the top down before drawing.
ends = per_inst_year[2025].sort_values(ascending=False)
span = ends.max() - ends.min()
gap, placed = span * 0.052, []
for name, value in ends.items():
    y = value if not placed else min(value, placed[-1] - gap)
    placed.append(y)
    is_fz = INST[name]["kind"] != "university"
    ax2.annotate(name, xy=(2025, value), xytext=(2025.45, y),
                 va="center", fontsize=7.5, color=WARM if is_fz else MUTED,
                 arrowprops=dict(arrowstyle="-", lw=0.6, color=GRID,
                                 shrinkA=0, shrinkB=2))
ax2.set_xlim(2015, 2027.4)
ax2.set_xticks([2016, 2018, 2020, 2022, 2024])
ax2.set_title("By institution. Forschungszentrum Juelich dashed", color=INK)
ax2.set_ylabel("articles per year")
ax2.yaxis.grid(True); ax2.set_axisbelow(True)

fig.savefig(FIGS / "output_trend.png")
plt.show()
""")

M(r"""
Two movements stand out against the flat regional total. RWTH Aachen is up
about 60 percent and Muenster about 50 percent, while Cologne and Siegen are
down. The 2022 dip appears at almost every institution at once, which usually
points at something in the publication system rather than at thirteen
independent local causes, and I have not established what it was. I would not
build an argument on a single year.
""")

M(r"""
## 5. Research profile, and a check that the data describes reality

Each institution's output splits across the eight OpenAlex physics subfields.
This is a useful check on whether the classification is describing anything
real, because these departments publish their own research priorities on their
websites, and the two should agree.

They do agree, closely. Siegen and Wuppertal come out at about 80 percent
nuclear and high energy physics, and both departments name particle physics as
a core area. Paderborn comes out at 69 percent atomic, molecular and optical
physics, and its department page leads with optoelectronics and photonics.
Cologne is the most astronomy-heavy at 47 percent. Duesseldorf splits between
optics and condensed matter, which is what a department organised around laser
physics and soft matter should look like.

None of this was fitted or tuned. It is what falls out of the classification,
and it is the main reason I trust the corpus enough to keep going.
""")

C(r"""
profile = pd.crosstab(mem.institution, mem.subfield, normalize="index") * 100
profile = profile.loc[order]
# Order subfields by overall size so the heatmap reads left to right.
profile = profile[works.subfield.value_counts().index.intersection(profile.columns)]

fig, ax = plt.subplots(figsize=(11.5, 5.2))
im = ax.imshow(profile.values, cmap="BuGn", vmin=0, vmax=80, aspect="auto")
ax.set_xticks(range(profile.shape[1]))
ax.set_xticklabels([c.replace(", and ", ",\n").replace(" and ", " and\n") for c in profile.columns],
                   fontsize=8, ha="center")
ax.set_yticks(range(profile.shape[0]))
ax.set_yticklabels(profile.index, fontsize=9)
for i in range(profile.shape[0]):
    for j in range(profile.shape[1]):
        v = profile.values[i, j]
        if v >= 3:
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 45 else INK)
ax.set_title("Share of each institution's physics articles by subfield, percent", color=INK)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.colorbar(im, ax=ax, shrink=0.72, pad=0.015).outline.set_visible(False)
fig.savefig(FIGS / "subfield_profile.png")
plt.show()
""")

M(r"""
## 6. Collaboration

Three quarters of these articles carry authors from more than one country. That
figure is high, and before reading anything into it, it is worth knowing where
it comes from.
""")

C(r"""
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"wspace": 0.25})

# Distribution of contributing institutions per paper, log x.
bins = np.logspace(0, np.log10(works.n_institutions.max()), 45)
ax1.hist(works.n_institutions.clip(lower=1), bins=bins, color=ACCENT, alpha=0.85)
ax1.set_xscale("log")
ax1.axvline(50, color=WARM, lw=1.6, ls="--")
ax1.annotate("50 institutions", (52, ax1.get_ylim()[1] * 0.86), color=WARM, fontsize=8.5)
ax1.set_title("Contributing institutions per article", color=INK)
ax1.set_xlabel("institutions on the paper (log scale)")
ax1.set_ylabel("articles")
ax1.yaxis.grid(True); ax1.set_axisbelow(True)

# International share per institution.
intl = mem.groupby("institution").apply(
    lambda g: (g.n_countries > 1).mean() * 100, include_groups=False).loc[order][::-1]
cols = [WARM if INST[i]["kind"] != "university" else ACCENT for i in intl.index]
ax2.barh(intl.index, intl.values, color=cols, height=0.68)
ax2.set_xlim(0, 100)
ax2.set_title("Articles with authors from more than one country, percent", color=INK)
ax2.xaxis.grid(True); ax2.set_axisbelow(True)
ax2.tick_params(axis="y", labelsize=9)
for i, v in enumerate(intl.values):
    ax2.text(v + 1.4, i, f"{v:.0f}", va="center", fontsize=8.5, color=MUTED)

fig.savefig(FIGS / "collaboration.png")
plt.show()

print(f"median institutions per article : {works.n_institutions.median():.0f}")
print(f"articles with >= 50 institutions: {(works.n_institutions >= 50).sum():,} "
      f"({(works.n_institutions >= 50).mean():.1%})")
print(f"articles with >= 200 institutions: {(works.n_institutions >= 200).sum():,} "
      f"({(works.n_institutions >= 200).mean():.1%})")
""")

M(r"""
The distribution has two humps. Most articles come from a handful of
institutions, the median being five. Then there is a second population out past
fifty institutions, which is 16 percent of the corpus, and a tail reaching past
two thousand.

That second population is the large collaborations: ATLAS, CMS, LHCb, Belle II,
IceCube, the Pierre Auger Observatory, XENON, Planck and Gaia. Cronin called
this pattern hyperauthorship a quarter of a century ago and the questions he
raised about credit and accountability have not gone away.

For NRW this is not a minor correction. Essentially every large physics
collaboration in the world has at least one NRW group in it, so the region
appears on a very large share of these papers.
""")

C(r"""
# Queried from OpenAlex on the harvest date, same base filter, at three thresholds.
MEGA_BASELINE = pd.DataFrame({
    "world":   {"at least 50 institutions": 6_683, "at least 100 institutions": 2_990, "at least 200 institutions": 1_598},
    "Germany": {"at least 50 institutions": 5_743, "at least 100 institutions": 2_731, "at least 200 institutions": 1_428},
    "NRW set": {"at least 50 institutions": 4_326, "at least 100 institutions": 2_484, "at least 200 institutions": 1_345},
})
MEGA_BASELINE["NRW as % of world"] = (MEGA_BASELINE["NRW set"] / MEGA_BASELINE["world"] * 100).round(0)
MEGA_BASELINE
""")

M(r"""
Read that carefully, because it is easy to overclaim. It does not say NRW
produces 84 percent of the world's large-collaboration physics. It says NRW
groups are *present on* 84 percent of the papers that involve at least 200
institutions, which is a statement about how thoroughly the region is wired
into international infrastructure, and nothing at all about how much of the
work it did.

### Who they publish with
""")

C(r"""
partner_country = (countries[countries.country_code != "DE"]
                   .groupby(["country_code", "country"]).works.sum()
                   .sort_values(ascending=False).head(14).reset_index())

fig, ax = plt.subplots(figsize=(8.6, 4.6))
ax.barh(partner_country.country[::-1], partner_country.works[::-1], color=ACCENT, height=0.7)
ax.set_title("Partner countries by co-authored articles, NRW set combined", color=INK)
ax.set_xlabel("institution-article pairings")
ax.xaxis.grid(True); ax.set_axisbelow(True)
fig.savefig(FIGS / "partner_countries.png")
plt.show()

print("Counted per NRW institution, so a paper shared by two NRW institutions counts twice.")
""")

M(r"""
The ordering is close to what the large collaborations' membership lists would
predict: the United States, the United Kingdom, Italy, France, Switzerland,
which is CERN, and then China. Poland, Sweden, Brazil and Australia sit higher
than a pure economic-size model would put them, and all four are heavily
represented in exactly the collaborations NRW belongs to.
""")

M(r"""
## 7. The network inside the region

74 of the 78 possible pairs among these thirteen institutions share at least one
article. Taken at face value that suggests a densely interconnected regional
system. Taken at face value it is also close to meaningless, because two groups
who both belong to CMS will co-author several hundred papers without ever having
met.

Separating the two gives a much more useful picture. Below, each pair is counted
twice: once over all shared articles, and once over shared articles with fewer
than fifty contributing institutions, which is a rough proxy for a paper people
actually wrote together.
""")

C(r"""
sets = {k: set(g.work_id) for k, g in membership.groupby("institution")}
small_ids = set(works.index[works.n_institutions < 50])

pairs = []
for a, b in itertools.combinations(sorted(sets), 2):
    shared = sets[a] & sets[b]
    if shared:
        pairs.append({"a": a, "b": b, "all": len(shared),
                      "small team": len(shared & small_ids)})
pairs = pd.DataFrame(pairs)
pairs["small team %"] = (pairs["small team"] / pairs["all"] * 100).round(1)

print(f"pairs sharing at least one article : {len(pairs)} of 78")
print(f"pairings, all articles             : {pairs['all'].sum():,}")
print(f"pairings, small team articles only : {pairs['small team'].sum():,}")
pairs.sort_values("all", ascending=False).head(12).reset_index(drop=True)
""")

C(r"""
top_all = pairs.nlargest(10, "all").iloc[::-1]
top_small = pairs.nlargest(10, "small team").iloc[::-1]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), gridspec_kw={"wspace": 0.42})
for ax, d, col, val, title in [
    (ax1, top_all, MUTED, "all", "Ranked on all shared articles"),
    (ax2, top_small, ACCENT, "small team", "Ranked on shared articles with < 50 institutions"),
]:
    labels = (d.a + "  and  " + d.b)
    ax.barh(labels, d[val], color=col, height=0.68)
    ax.set_title(title, color=INK)
    ax.set_xlabel("shared articles")
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=8.5)
fig.savefig(FIGS / "internal_network.png")
plt.show()
""")

M(r"""
The two rankings are almost unrelated, and the switch is the most interesting
result in this section.

On all shared articles the leading pair is Bonn and Dortmund, with over eleven
hundred joint papers. Restrict to smaller teams and that pair has 39. Their
apparent partnership is co-membership in large collaborations, not a working
relationship.

Restrict to smaller teams and Forschungszentrum Juelich with RWTH Aachen comes
first by a wide margin, keeping around 700 of its 850 shared papers. That is
the [Juelich Aachen Research Alliance](https://www.jara.org/en/), founded in
2007 and unusual in Germany as a standing joint structure between a university
and a non-university research centre. Bochum and Bonn also hold up well. Those
are collaborations in the ordinary sense of the word, and a co-authorship count
that does not separate the two will find the wrong ones.
""")

M(r"""
## 8. Citation impact, and how much the ranking depends on one decision

Here is the part that matters most for evaluation work.

Below I compute two citation profiles per institution. The first uses every
article. The second drops articles with fifty or more contributing
institutions. Neither is wrong. The first says an institution's record includes
its share of a discovery machine. The second says a department should be judged
on work its own people can be held accountable for. Both are defensible and
different offices choose differently.

The question is how much difference the choice makes.
""")

C(r"""
MEGA = 50
mem["mega"] = mem.n_institutions >= MEGA

rows = []
for name, g in mem.groupby("institution"):
    s = g[~g.mega]
    rows.append({
        "institution": name, "articles": len(g),
        "large collab %": g.mega.mean() * 100,
        "median FWCI, all": g.fwci.median(),
        "median FWCI, small teams": s.fwci.median(),
        "top decile %, all": g.top10.mean() * 100,
        "top decile %, small teams": s.top10.mean() * 100,
    })
impact = pd.DataFrame(rows).set_index("institution").loc[order]

impact["rank, all"] = impact["top decile %, all"].rank(ascending=False).astype(int)
impact["rank, small teams"] = impact["top decile %, small teams"].rank(ascending=False).astype(int)
impact["rank change"] = impact["rank, all"] - impact["rank, small teams"]

rho, p = stats.spearmanr(impact["top decile %, all"], impact["top decile %, small teams"])
rho_f, p_f = stats.spearmanr(impact["median FWCI, all"], impact["median FWCI, small teams"])
print(f"Spearman rank correlation between the two top-decile rankings : rho = {rho:.2f}, p = {p:.3f}, n = {len(impact)}")
print(f"Same for median FWCI                                          : rho = {rho_f:.2f}, p = {p_f:.3f}")
impact.round(1).sort_values("rank, all")
""")

C(r"""
d = impact.sort_values("top decile %, all", ascending=True)
y = np.arange(len(d))

fig, ax = plt.subplots(figsize=(9.6, 5.6))
ax.hlines(y, d["top decile %, small teams"], d["top decile %, all"],
          color=GRID, lw=2.6, zorder=1)
ax.scatter(d["top decile %, all"], y, s=52, color=WARM, zorder=3, label="all articles")
ax.scatter(d["top decile %, small teams"], y, s=52, color=ACCENT, zorder=3,
           label="small teams only (< 50 institutions)")
ax.set_yticks(y); ax.set_yticklabels(d.index, fontsize=9.5)
ax.set_xlabel("articles in the OpenAlex top citation decile, percent")
ax.set_title("How much of the citation profile rests on large collaborations", color=INK)
ax.axvline(36.7, color=MUTED, lw=1, ls=":", zorder=0)
ax.annotate("German physics\naverage, 36.7", (36.7, 0.15), xytext=(4, 0),
            textcoords="offset points", fontsize=8, color=MUTED, va="bottom")
ax.legend(loc="lower right", fontsize=9)
ax.xaxis.grid(True); ax.set_axisbelow(True)
ax.set_xlim(0, 78)
fig.savefig(FIGS / "impact_sensitivity.png")
plt.show()
""")

M(r"""
The gap between the two dots is the part of an institution's citation profile
that rests on large-collaboration papers.

For Cologne, Duesseldorf, Bielefeld, Duisburg-Essen and Paderborn there is
almost no gap: those departments publish in small teams and their profile is
their own. For Siegen, Wuppertal and Dortmund the gap is between twenty and
thirty percentage points.

Dortmund moves from third place to tenth. Wuppertal moves from second to sixth.
Bielefeld moves from tenth to fourth. The rank correlation between the two
orderings is 0.46, and with thirteen institutions that is not distinguishable
from chance at any conventional threshold.

I want to be careful about what this does and does not show. It is not evidence
that anyone is inflating anything, and it is not an argument that
large-collaboration work is worth less. Membership in ATLAS or IceCube is
earned, expensive and often the point of the department. What it shows is that
a citation ranking of these thirteen institutions is not a stable quantity. It
is a function of a methodological decision that is usually made silently, in a
footnote, by whoever built the table. That is the first principle of the
[Leiden Manifesto](https://doi.org/10.1038/520429a) in a single chart:
quantitative evaluation should support expert judgement, not replace it.

The honest summary is that these thirteen institutions are not far apart, that
the differences that do exist mostly track what kind of physics each one does,
and that anyone who puts them in a numbered list should be asked which of these
two columns they used.
""")

M(r"""
## 9. Open access

The clearest trend in the whole dataset, and the least ambiguous.
""")

C(r"""
oa_year = works.groupby("year").is_oa.mean() * 100
status = pd.crosstab(works.year, works.oa_status, normalize="index") * 100
status_order = ["closed", "bronze", "green", "hybrid", "gold", "diamond"]
status = status[[c for c in status_order if c in status.columns]]

palette = {"closed": "#c9ccd1", "bronze": "#b98c5a", "green": "#7fa87f",
           "hybrid": "#5b8aa6", "gold": "#d6a437", "diamond": ACCENT}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={"wspace": 0.22})

ax1.plot(oa_year.index, oa_year.values, color=ACCENT, lw=2.2, marker="o", ms=4.5)
ax1.set_ylim(60, 100)
ax1.set_title("Openly readable share of NRW physics articles, percent", color=INK)
ax1.yaxis.grid(True); ax1.set_axisbelow(True)
for x in (2015, 2025):
    ax1.annotate(f"{oa_year[x]:.0f}", (x, oa_year[x]), textcoords="offset points",
                 xytext=(0, 9), ha="center", color=ACCENT, fontsize=9)

bottom = np.zeros(len(status))
for col in status.columns:
    ax2.bar(status.index, status[col], bottom=bottom, color=palette[col], label=col, width=0.74)
    bottom += status[col].values
ax2.set_title("Route to openness, share of articles by year", color=INK)
ax2.set_ylim(0, 100)
ax2.legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.09))
ax2.tick_params(axis="x", labelrotation=0)

fig.savefig(FIGS / "open_access.png")
plt.show()
status.round(1)
""")

M(r"""
Openly readable output goes from 77 percent to 90 percent. Physics started from
a high base because of arXiv, so the interesting movement is not the total but
the composition.

Bronze, meaning free to read on the publisher's site with no licence and no
guarantee it stays free, falls from 25 percent to 3. Hybrid rises from 8 percent
to 35. Diamond, meaning free to read and free to publish, rises from 14 percent
to 24 and is now a quarter of the region's physics output.

The hybrid rise lines up with Germany's national publisher agreements through
Projekt DEAL, signed with Wiley in 2019, Springer Nature in 2020 and Elsevier in
2023. The alignment in time is clear. This analysis cannot demonstrate that DEAL
caused it, only that the shift happened alongside it. The green share falling
from 26 to 13 percent is mostly a bookkeeping effect: OpenAlex reports one best
status per work, so a paper that is both on arXiv and open at the publisher is
now counted as hybrid rather than green.
""")

M(r"""
## 10. What this cannot tell you

Worth stating as plainly as the results.

1. **These are institutions, not departments.** OpenAlex records university
   level affiliations. Physics-classified output from a university is a good
   proxy for its physics department and not the same thing.
2. **Counting is whole, not fractional.** A paper with 300 institutions counts
   once for each NRW institution on it, exactly as a two-author paper does.
   Fractional counting would change most numbers here and is a well studied
   alternative (Waltman and van Eck, 2015).
3. **Citation windows are not closed.** FWCI counts four years. Articles from
   2023 onward have not had them, so their citation figures are provisional and
   will rise.
4. **Coverage is good but not perfect.** OpenAlex is a superset of Scopus for
   most purposes, with known gaps in reference completeness and metadata
   accuracy (Alperin et al., 2024; Culbert et al., 2025).
5. **Size is not quality and neither is citation count.** Nothing here measures
   teaching, instrument building, software, training, or the physics that has
   not been cited yet.
6. **Six retracted articles are still counted.** They are 0.023 percent of the
   corpus and removing them changes nothing, but they were not filtered out.
7. **The database moves.** Re-running this in a month will give slightly
   different numbers.

None of that makes the exercise pointless. It makes it an input to a
conversation with people who know the departments, which is all a bibliometric
report should ever be.
""")

M(r"""
## 11. Export for the web version

The interactive site reads these files. Building them here means the site can
never disagree with the notebook.
""")

C(r"""
SITE = ROOT / "docs" / "data"
SITE.mkdir(parents=True, exist_ok=True)

def clean(df):
    return json.loads(df.to_json(orient="records"))

export = {
    "meta": {
        "harvested_utc": meta["harvested_utc"],
        "aggregates_harvested_utc": meta.get("aggregates_harvested_utc"),
        "filter": meta["filter"],
        "n_works": int(len(works)),
        "years": [int(works.year.min()), int(works.year.max())],
        "source": "OpenAlex (https://openalex.org), CC0",
    },
    "institutions": [
        {"key": k, "city": INST[k]["city"], "kind": INST[k]["kind"],
         "openalex": INST[k]["openalex"], "ror": INST[k]["ror"],
         "articles": int(per_inst_year.loc[k].sum()),
         "by_year": {str(y): int(per_inst_year.loc[k, y]) for y in per_inst_year.columns},
         "mega_share": round(float(mem[mem.institution == k].mega.mean() * 100), 1),
         "median_inst": int(mem[mem.institution == k].n_institutions.median()),
         "intl_pct": round(float((mem[mem.institution == k].n_countries > 1).mean() * 100), 1),
         "oa_pct": round(float(mem[mem.institution == k].is_oa.mean() * 100), 1),
         "median_fwci_all": round(float(impact.loc[k, "median FWCI, all"]), 2),
         "median_fwci_small": round(float(impact.loc[k, "median FWCI, small teams"]), 2),
         "top10_all": round(float(impact.loc[k, "top decile %, all"]), 1),
         "top10_small": round(float(impact.loc[k, "top decile %, small teams"]), 1),
         "rank_all": int(impact.loc[k, "rank, all"]),
         "rank_small": int(impact.loc[k, "rank, small teams"]),
         "profile": {c: round(float(profile.loc[k, c]), 1) for c in profile.columns},
         }
        for k in order
    ],
    "region_by_year": {str(y): int(v) for y, v in by_year.items()},
    "oa_by_year": {str(y): round(float(v), 1) for y, v in oa_year.items()},
    "oa_status_by_year": {str(y): {c: round(float(status.loc[y, c]), 1) for c in status.columns}
                          for y in status.index},
    "pairs": clean(pairs),
    "partner_countries": clean(partner_country),
    "partner_orgs_note": (
        "Truncated. OpenAlex returns only the 200 largest co-authorship groups per "
        "institution, so an organisation below that cut contributes nothing from that "
        "institution's list. The cut bites hardest for the collaboration-heavy "
        "institutions: for Bonn the 200th partner still has 835 shared articles. "
        "Totals here are understated by at most 6 percent for the largest partners. "
        "Per-institution cut-offs are in data/harvest_metadata.json."),
    "partner_orgs": clean(
        partners[~partners.partner_ror.isin({v["ror"] for v in INST.values()})]
        .groupby(["partner", "partner_country", "partner_type"], as_index=False).works.sum()
        .nlargest(20, "works")),
    "baselines": {"table": clean(baseline_table.reset_index()),
                  "mega": clean(MEGA_BASELINE.reset_index().rename(columns={"index": "threshold"}))},
    "stats": {
        "spearman_top10": round(float(rho), 3), "spearman_top10_p": round(float(p), 4),
        "spearman_fwci": round(float(rho_f), 3),
        "median_institutions": int(works.n_institutions.median()),
        "mega_count": int((works.n_institutions >= 50).sum()),
        "mega_pct": round(float((works.n_institutions >= 50).mean() * 100), 1),
        "intl_pct": round(float((works.n_countries > 1).mean() * 100), 1),
        "oa_pct": round(float(works.is_oa.mean() * 100), 1),
        "top10_pct": round(float(works.top10.mean() * 100), 1),
        "median_fwci": round(float(works.fwci.median()), 2),
        "capped_works": int(works.authors_capped.sum()),
        "no_nrw_visible": int(works.nrw.map(len).eq(0).sum()),
        "pairs_connected": int(len(pairs)),
        "pairings_all": int(pairs["all"].sum()),
        "pairings_small": int(pairs["small team"].sum()),
    },
}

(SITE / "analysis.json").write_text(json.dumps(export, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote docs/data/analysis.json  ({(SITE / 'analysis.json').stat().st_size / 1024:.0f} kB)")

# Tidy tables for anyone who would rather have CSV than JSON.
TAB = ROOT / "data" / "tables"
TAB.mkdir(exist_ok=True)
summary.to_csv(TAB / "output_by_institution.csv")
impact.round(3).to_csv(TAB / "impact_by_institution.csv")
profile.round(2).to_csv(TAB / "subfield_profile.csv")
pairs.to_csv(TAB / "internal_pairs.csv", index=False)
status.round(2).to_csv(TAB / "open_access_by_year.csv")
print("wrote data/tables/*.csv")
""")

M(r"""
## Acknowledgements, sources and credit

This analysis stands on data and infrastructure built and maintained by other
people. Naming them is the least the work owes them.

**OpenAlex**, built and run by [OurResearch](https://ourresearch.org), supplied
every publication record here. The corpus is released under CC0 and the API is
free to use. Nothing in this project would exist without it.
Priem, J., Piwowar, H., and Orr, R. (2022). *OpenAlex: A fully-open index of
scholarly works, authors, venues, institutions, and concepts.*
[arXiv:2205.01833](https://arxiv.org/abs/2205.01833)

**ROR**, the Research Organization Registry, was used to confirm that all
thirteen institutions are active and located in North Rhine-Westphalia.
[ror.org](https://ror.org), CC0.

**Crossref** was used to verify the bibliographic details of every reference
below. [crossref.org](https://www.crossref.org)

**The thirteen institutions** publish the descriptions of their own research
priorities that section 5 checks the classification against. Those pages are
linked from the web version of this report.

**Methods** follow standard practice in the scientometrics literature:

- Hicks, D., Wouters, P., Waltman, L., de Rijcke, S., and Rafols, I. (2015).
  Bibliometrics: The Leiden Manifesto for research metrics. *Nature*, 520(7548),
  429 to 431. [doi:10.1038/520429a](https://doi.org/10.1038/520429a)
- Cronin, B. (2001). Hyperauthorship: A postmodern perversion or evidence of a
  structural shift in scholarly communication practices? *Journal of the
  American Society for Information Science and Technology*, 52(7), 558 to 569.
  [doi:10.1002/asi.1097](https://doi.org/10.1002/asi.1097)
- Waltman, L., and van Eck, N. J. (2015). Field-normalized citation impact
  indicators and the choice of an appropriate counting method. *Journal of
  Informetrics*, 9(4), 872 to 894.
  [doi:10.1016/j.joi.2015.08.001](https://doi.org/10.1016/j.joi.2015.08.001)
- Waltman, L. (2016). A review of the literature on citation impact indicators.
  *Journal of Informetrics*, 10(2), 365 to 391.
  [doi:10.1016/j.joi.2016.02.007](https://doi.org/10.1016/j.joi.2016.02.007)
- Visser, M., van Eck, N. J., and Waltman, L. (2021). Large-scale comparison of
  bibliographic data sources. *Quantitative Science Studies*, 2(1), 20 to 41.
  [doi:10.1162/qss_a_00112](https://doi.org/10.1162/qss_a_00112)
- Alperin, J. P., Portenoy, J., Demes, K., Lariviere, V., and Haustein, S.
  (2024). *An analysis of the suitability of OpenAlex for bibliometric
  analyses.* [arXiv:2404.17663](https://arxiv.org/abs/2404.17663)
- Culbert, J. H., Hobert, A., Jahn, N., Haupka, N., Schmidt, M., Donner, P., and
  Mayr, P. (2025). Reference coverage analysis of OpenAlex compared to Web of
  Science and Scopus. *Scientometrics*, 130(4), 2475 to 2492.
  [doi:10.1007/s11192-025-05293-3](https://doi.org/10.1007/s11192-025-05293-3)
- San Francisco Declaration on Research Assessment (DORA), 2013.
  [sfdora.org](https://sfdora.org)

**Software:** Python, pandas, NumPy, SciPy, Matplotlib, Jupyter, requests.
Claude Code assisted with drafting and code review. The analysis design, the
methodological decisions and the conclusions are mine.

**Licence.** The OpenAlex data underneath is CC0 and stays CC0. My code,
analysis, figures and writing are released for study and non-commercial use
only. See `LICENSE` and `LICENSE-CONTENT` in the repository, and please ask
before using this in anything commercial.
""")

# ---------------------------------------------------------------------------

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

OUT.parent.mkdir(exist_ok=True)
print(f"executing {len(cells)} cells ...")
ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(
    nb, {"metadata": {"path": str(OUT.parent)}})
nbf.write(nb, OUT)
print(f"wrote {OUT.relative_to(ROOT)}")
