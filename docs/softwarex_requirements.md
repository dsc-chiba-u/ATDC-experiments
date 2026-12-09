# SoftwareX: what the journal asks for (as read on 9 December 2026)

Source: the journal's Word template for original software articles,
"SoftwareX article template Version 6 (March 2026)", downloaded from
`https://legacyfileshare.elsevier.com/promis_misc/softwarex-osp-template.docx`.
The Guide for Authors on ScienceDirect refuses automated access and was not
read; **the guide must be read by a person before submission** (pre-approved
licences, software sharing criteria, required declarations).

The Guide for Authors itself was read once before, on 19 November 2026
(`phaseA_software_survey.md`, section 6). It agreed with the template and
added: the word count excludes title, authors, affiliations, references and
metadata tables and **includes the abstract, running text, captions and
footnotes**; the repository should contain `README.md`, `LICENSE.txt` and the
source under `src`; accepted code is copied to the journal's GitHub
organisation; the code must be open source under a recognised licence.

## Form

* Only manuscripts written in the journal's template (Word or LaTeX) are
  considered; a submission that deviates widely risks desk rejection.
* Five main sections are required, in this order:
  1. Motivation and significance
  2. Software description — Software architecture; Software functionalities;
     Sample code snippets analysis (optional)
  3. Illustrative examples
  4. Impact ("the main section of the article and reviewers will weight it
     appropriately")
  5. Conclusions
  followed by Acknowledgements (optional) and References.
* Sections 1–5: at most **4 000 words** and six pages (metadata, tables,
  figures and references excluded; the word limit has priority over the page
  count).
* At most **six figures**.
* Abstract of about 100 words; at most six keywords.
* References numbered in order of citation, `[1]` style; a reference for the
  software itself if the repository has a DOI.

## Code metadata table (required)

| Nr | Code metadata description |
|---|---|
| C1 | Current code version |
| C2 | Permanent link to code/repository used for this code version — "a GitHub repository is mandatory" |
| C3 | Legal code license (one of the pre-approved licences of the Guide for Authors, "such as Apache License, GNU General Public License (GPL) or MIT License") |
| C4 | Code versioning system used |
| C5 | Software code languages, tools and services used |
| C6 | Compilation requirements, operating environments and dependencies |
| C7 | If available, link to developer documentation/manual |
| C8 | Support email for questions |

## Repository

* Only GitHub repositories are accepted in the metadata table (the journal
  forks the repository after publication).
* The repository must have "a well-documented README.md file, and a
  Licence.txt file"; supporting information belongs in the README rather
  than in the paper.

## What the sections must contain (from the template's instructions)

* Motivation and significance: scientific background and motivation; the
  problem solved; how the software contributes to discovery; how a user uses
  it; related work (algorithms used, other software).
* Software description: enough detail to understand the impact; an overview
  of the architecture, with a picture where possible; the major
  functionalities.
* Illustrative examples: at least one example that demonstrates the major
  functions.
* Impact: new research questions that can be pursued; how the software
  improves the pursuit of existing ones; changes in the daily practice of
  users; how widespread the use is; commercial use. The first two "are best
  demonstrated by references to citable publications".
* Conclusions: a summary based on the sections above.

## Consequences for this project

* The outline in the development plan (with separate "Benchmark and
  validation" and "Limitations" sections) is mapped onto the five required
  sections: the benchmarks go into "Illustrative examples", the limits into
  "Software description" and "Impact".
* The software consists of **two GitHub repositories** (ATDC-py, ATDC-r);
  the table has one row for the repository. Both are listed; whether the
  journal accepts two repositories for one article is a question for the
  editorial office (softwarex@elsevier.com) before submission.
* The licence files are named `LICENSE` (and `LICENSE.md` in the R package,
  as CRAN requires); the template speaks of "Licence.txt" and the guide of
  `LICENSE.txt`. The guide also asks for the source under `src`: the Python
  package has `src/atdc`, an R package keeps its R code in `R/` (in R, `src`
  is the directory of compiled code, which this package does not have).
  Both points are to be settled with the editorial office before
  submission.
* The package is new: there are no users, downloads or citing publications
  to report under "Impact". The section can state what the software makes
  possible and for whom; it must not claim use that does not exist.
