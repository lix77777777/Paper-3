# Overparameterization Can Destabilize Parallel Alternating Least Squares

Author: Xiang Li (Hanyang University ERICA)

In a third-order CP decomposition, parallel alternating least squares computes three one-factor proposals from the same iterate. This repository holds the paper, its supplementary information and the code and data behind the experiments.

## Contents

| Path | What it is |
| --- | --- |
| `manuscript/article.pdf` | The article (23 pages including references). |
| `manuscript/supplement.pdf` | Supplementary information (21 pages): proofs, exact certificates, experimental protocols and prediction records. `ESM_1.pdf` is an identical copy; the article links to it by that name, so keep both PDFs in one directory. |
| `manuscript/` | LaTeX sources (`article.tex`, `supplement.tex`, `refs.bib`, class and bibliography style). Build with `./compile.sh`; see `BUILD.md`. |
| `online_resource_2/` | CPU scripts, data and figure generators for every experiment. Its README maps each table and figure to files. |
| `Paper-3/code/`, `paper/`, `fig/` | Earlier materials from a previous version of the paper, kept for reference. Superseded by `manuscript/` and `online_resource_2/`. |

## Citation

The preprint is archived on Zenodo: DOI [10.5281/zenodo.24769608](https://doi.org/10.5281/zenodo.24769608) (concept DOI; it always resolves to the latest version).
