# Publication and collaboration patterns of NRW physics departments, 2015 to 2025

A bibliometric analysis of the physics-classified output of twelve North
Rhine-Westphalia universities and Forschungszentrum Jülich, built from the
OpenAlex API. It
covers 26,548 physics articles published between 2015 and 2025.

- Interactive report: https://jeelswami.github.io/nrw-physics-bibliometrics/
- Notebook: [`notebooks/nrw_physics_bibliometrics.ipynb`](notebooks/nrw_physics_bibliometrics.ipynb)

## The finding

Rank these thirteen institutions by citation impact and you get one order.
Set aside articles written by collaborations of fifty institutions or more and
you get a different order, with a rank correlation of 0.46 between them. Dortmund
moves from third to tenth. Bielefeld moves from tenth to fourth. Nothing changed
in either department.

Both ways of counting are defensible. Counting everything says an institution's
record properly includes its share of a discovery machine. Counting only smaller
teams says a department should be judged on work its own people can be held
accountable for. Different evaluation offices choose differently, and the choice
usually sits in a footnote if it is stated at all.

That is the point of the project. A citation ranking of these institutions
depends on a methodological decision, and anyone publishing such a ranking
should be asked which column they used.

## What else is in there

- Output is flat. 2,416 articles in 2015, 2,570 in 2025, with a lower regional
  total from 2022 to 2024. The 2022 drop appears at ten of the thirteen
  institutions. RWTH Aachen is up about 60 percent over the period and Münster
  about 50 percent, while Cologne (-14 percent), Siegen (-13 percent), Bielefeld
  (-9 percent) and Duisburg-Essen (-2 percent) are down.
- The subfield profiles match what the departments say about themselves.
  Siegen and Wuppertal come out near 80 percent nuclear and high energy physics.
  Paderborn comes out at 69 percent atomic, molecular and optical physics.
  Nothing was fitted to produce that, which is the main reason to trust the corpus.
- Most of the regional network is an artefact. 74 of 78 possible institution
  pairs share at least one article, but Bonn and Dortmund's 1,163 joint papers
  drop to 39 once large collaborations are excluded. Jülich and RWTH Aachen keep
  about 700 of 850, which is the Jülich Aachen Research Alliance showing up in
  the data as a real working relationship.
- Open access rose from 77 to 90 percent, and the composition changed more
  than the total. Bronze fell from 25 percent to 3, hybrid rose from 8 to 35,
  diamond rose from 14 to 24.

## Three traps worth knowing about before you use OpenAlex

The first two cost me time and neither announces itself.

### Author lists stop at 100

The list endpoint returns at most 100 authorship
entries per work. It surfaced here because 1,894 articles appeared to carry no
NRW affiliation at all, which cannot be true of records selected by NRW
affiliation. Pulling those records individually shows the NRW authors at
positions 130, 442 and 523 in Planck and Gaia papers. The filter reads the full
list, so the corpus is complete, but rebuilding institution membership from the
returned arrays would have undercounted RWTH Aachen by 26 percent and Siegen by 51 percent.
`scripts/harvest_aggregates.py` works around it with one query per institution.

### FWCI has a broken tail

The corpus contains a 2024 paper with two citations
and an FWCI near 20,000. Medians only.

### The top-decile flag is normalised against a wider pool

OpenAlex flags each work as being in the top citation decile. Across all world
physics articles in this window that flag is set on about 18 percent of them,
where 10 would be expected, because it is normalised against a pool wider than
physics. It is not interchangeable with the Leiden Ranking's
PP(top 10%).

## Reproducing it

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
python3 scripts/harvest_openalex.py     # work level records, about 12 minutes
python3 scripts/harvest_aggregates.py   # institution membership and co-authorship
python3 scripts/build_notebook.py       # runs the analysis, writes figures and docs/data
python3 scripts/build_site.py           # inlines the data into docs/index.html
python3 scripts/verify_claims.py        # recomputes the published numbers from data/ and compares them
```

OpenAlex is a living database, so a later harvest returns slightly different
numbers. During this work one paper's FWCI changed between two queries a day
apart. The exact query and harvest timestamp are recorded in
`data/harvest_metadata.json`.

To point the pipeline at a different region or discipline, edit the
`INSTITUTIONS` dictionary and `PHYSICS_FIELD` in `scripts/harvest_openalex.py`.
The first two traps above will bite you in any field that has large collaborations.

## Layout

```
data/            harvested records, aggregates and derived tables
  works_reduced.jsonl.gz        one row per article, reduced to the fields used
  institution_membership.csv.gz authoritative institution to article mapping
  country_collaboration.csv     institution by year by partner country
  partner_institutions.csv      top co-authoring organisations, truncated (see below)
  tables/                       tidy CSVs of every table in the notebook
  harvest_metadata.json         query, timestamps, institution identifiers
docs/            the published site, self-contained, served by GitHub Pages
figures/         figures from the notebook, PNG at 200 dpi
notebooks/       the analysis, executed
scripts/         harvest and build pipeline
```

One file needs a warning label. `data/partner_institutions.csv` comes from an
OpenAlex `group_by`, which returns at most the 200 largest groups per query. For
the collaboration-heavy institutions that ceiling is nowhere near high enough:
Bonn's last listed partner, the 199th, still has 835 shared articles, so its real partner list runs
much longer. An organisation missing from one institution's list may still be a
partner below that institution's cut-off. Totals built by summing across institutions
are understated by up to 6 percent for the largest partners. The exact cut-off per
institution is recorded in `data/harvest_metadata.json`. Nothing in the notebook or
on the site depends on that file; the partner-country figures come from
`country_collaboration.csv`, which is unaffected because the query runs per
institution and year, and no such query returns more than 90 countries.

## What this cannot tell you

OpenAlex records affiliations at university level, never department level, so
this is the physics-classified output of these institutions rather than the
output of their physics departments. Counting is whole rather than fractional.
Citation windows for articles from 2023 onward are still open. Nothing here
measures teaching, supervision, instrument building, software or training. The
notebook states all of this at more length, and the limits are worth reading
before quoting any number.

## Credit

OpenAlex, built and run by [OurResearch](https://ourresearch.org), supplied
every publication record. The corpus is CC0 and the API is free to use. ROR
confirmed the institutional records and Crossref verified every reference. The thirteen institutions publish the
research descriptions that the subfield profiles were checked against.

Method follows the scientometrics literature, in particular the Leiden Manifesto
(Hicks et al., 2015), Cronin on hyperauthorship (2001), and Waltman and van Eck
on counting methods (2015). Full reference list with DOIs is in the notebook and
on the site.

Built with Python, pandas, NumPy, SciPy, Matplotlib and Jupyter. Claude Code
assisted with drafting and code review. The analysis design and the
conclusions are mine.

## Licence

My work here, meaning the analysis, code, figures and writing, is CC BY-NC 4.0:
free for study, teaching and research with credit, and commercial use needs my
permission first. Please [open an issue](https://github.com/JeelSwami/nrw-physics-bibliometrics/issues)
to ask.

The OpenAlex data underneath is CC0 and stays CC0. I cannot restrict it and I do
not try to. Credit for that data belongs to OurResearch and to the institutions
whose records make it up. See [LICENSE](LICENSE) for the full terms.

Jeel Swami, 2026.
