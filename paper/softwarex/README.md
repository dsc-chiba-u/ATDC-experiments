# SoftwareX manuscript

`atdc_softwarex.tex` follows the journal's LaTeX template (SoftwareX article
template, version 6, March 2026; requirements in
[`../../docs/softwarex_requirements.md`](../../docs/softwarex_requirements.md)).

Nothing in it is typed by hand that a script can produce:

| File | Written by | From |
|---|---|---|
| `numbers.tex`, `numbers.md` | `make_numbers.py` | `results/raw/36–41*.csv` |
| `figures/fig1_architecture`, `fig2_example` | `make_figures.py` (Python of ATDC-py) | the installed package |
| `figures/fig3_structures`, `fig4_columns`, `fig5_cost` | `make_figures.py` | `results/summary/S_*.csv` |

```sh
PY=../../.conda-env/bin/python
$PY ../../benchmarks/40_report_S.py                  # tables (run from benchmarks/)
$PY make_numbers.py
../../../ATDC-py/.venv/bin/python make_figures.py
latexmk -pdf atdc_softwarex.tex
python3 count_words.py atdc_softwarex.tex            # limit: 4000 words for abstract, sections 1-5, captions
```

Authors, affiliation, support address (metadata C8), funding, the
declaration of competing interest and the declaration on generative AI were
entered on 10 December 2026 from the manuscripts of fbrglm and sharedimp
(same group), as the user asked; the authors confirm them before submission
(in particular that the grants apply to this work and that the text has
been reviewed, as the AI declaration states). Final check of 15 December
2026 (request of the director; record in `docs/softwarex_progress_ja.md`):
the statement on argument names now names the one difference (`random_state`
in Python, `seed` in R; all defaults were compared and are equal), metadata
C2 gives the R package by version and commit (`bb8116f`, reference `atdcr`)
because no release tag and no archived version of it exist yet, and the AI
declaration names the tool and the model as recorded in the commits (Claude
Code, Claude Fable 5.2) with the closing sentence of Elsevier's template;
section 2.1 says in two sentences that the code was written with that tool
and how its correctness is checked, because Elsevier's policy (as updated in
December 2026) asks for AI-assisted coding to be described in the methods
"or another relevant section".
Still open: the release tag
and DOI of the R package in metadata C2 (decision of the corresponding
author, 15 December 2026: issued as soon as CRAN has accepted the package and
entered then; no archive under another tag before that), a
further release of this repository at submission (the data availability
statement cites the DOI of all versions, 10.5281/zenodo.25033077, which then
resolves to that release), the CRediT statement (submission system), and the points
listed under "Consequences for this project" in the requirements note (two
repositories for one article, name of the licence file).

References whose details were checked against the publishers' pages in
December 2026: Chazal et al. 2013, d'Errico et al. 2021, Ding et al. 2016,
Campello et al. 2013, Jang & Jiang 2019 (PMLR 97:3019–3029), Chaudhuri &
Dasgupta 2010 (NIPS 23, 343–351), Minka 2000 (NIPS 13, 598–604), Levina &
Bickel (NIPS 17, 777–784; the conference was held in December 2004, the
volume is dated 2005), Tibshirani et al. 2001, Hennig 2007. The remaining
entries are standard references entered from memory of their well-known
bibliographic data and should be checked once more when the proofs are read.
