# IEEE conference paper draft

Files:
- `main.tex` — IEEE conference LaTeX draft tailored to this repository
- `refs.bib` — BibTeX references used by the draft
- `reproduce_metrics.py` — script to recompute the metrics table from `ddos-system/artifacts/`

## How to compile

From the `paper/` folder (or via Overleaf):

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## How to update authors

Edit the `\author{...}` block in `main.tex` to match your names, department, university, and emails.

## How to regenerate results

From the repository root:

```bash
python paper/reproduce_metrics.py --data cicddos2019_dataset.csv --artifacts ddos-system/artifacts
```

If the computed numbers differ from the ones in the paper, update Tables 1–3 in `main.tex`.
