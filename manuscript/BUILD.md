# Building the article and Supplementary Information

Run this command in the source directory with Tectonic and Poppler installed.

~~~sh
./compile.sh
~~~

The script compiles supplement, article, supplement, article, each with the command below. It keeps both auxiliary files so each manuscript can resolve its peer's labels. The first invocation in a clean tree creates the supplement's preliminary label file.

~~~sh
tectonic -X compile --keep-logs --keep-intermediates document.tex
~~~

Replace document.tex with the indicated file at each pass. The final logs and BibTeX outputs are in this directory. The script checks both final TeX logs and extracted PDFs, then copies the finished PDFs to the parent directory. ESM_1.pdf is an exact copy of supplement.pdf and the delivery name used by article.pdf in cross-file hyperlinks. Some PDF viewers restrict opening another file. All references are also printed with their numbers.

## Inputs

- article.tex and supplement.tex each contain their own preamble and author block.
- The local Springer Nature template archive identifies the package as v3.1, December 2024, on the first line of sn-article.tex. The class and numbered bibliography style in this directory match the corresponding files in that archive byte for byte. The class has its own version identifier, 2019/11/18 v0.1. sn-mathphys-num.bst supplies the numbered mathematical bibliography style. Both TeX files use the pdflatex,sn-mathphys-num options and build here with Tectonic's XeTeX engine.
- refs.bib supplies the two local bibliographies. Cross-document imports include labels only.
- residual_history.pdf and rate_window.pdf are vector figures with scripts and original data in Online Resource 2.

The article has 23 pages including references. Section 7 begins on page 20 and ends on page 21. The supplementary information notice and Statements and Declarations follow on that page. The references run from page 22 to page 23. Online Resource 1 has 21 pages.

The final TeX logs contain no undefined references or citations, multiply defined labels or overfull boxes. All 39 links from the article to ESM_1.pdf and all 60 links back to article.pdf resolve to named destinations. A second build from the source inputs alone reproduced both auxiliary files, bibliographies, bookmarks and the text of both PDFs. Tectonic 0.15.0 reported underfull boxes and reached its internal six-pass bibliography rerun limit. The checks above use the final logs and files.
