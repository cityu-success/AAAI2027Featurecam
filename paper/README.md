# Paper sources (anonymous)

LaTeX sources for the FeatureCam AAAI 2027 submission.

## Files

| File | Description |
|------|-------------|
| `main.tex` | Main paper |
| `supplement.tex` | Supplementary material |
| `bib.bib` | Bibliography |
| `aaai2027.sty` / `aaai2027.bst` | AAAI 2027 style |
| `ReproducibilityChecklist.tex` | Conference checklist |
| `figure/figure1.png` | Method overview |
| `figure/figure2.png` | Teaser / results figure |

## Compile

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Authors are anonymized (`Anonymous Submission`). Do not add identifying metadata before the review period ends.
