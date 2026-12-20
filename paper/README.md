# Paper

`main.tex` (with `figures/`) is the arXiv / student-conference version of the honest-evaluation report; `main.pdf`
is the compiled copy. Rebuild the figures with `python tools/paper_figures.py`, then run `pdflatex main.tex` twice.

To submit to arXiv, upload `main.tex` and the `figures/` folder (category cs.CV, cross-list eess.IV). Fill in the
author line and affiliation first. Every number comes from `models/*.json`; re-run the tools in the main README if
the models change.
