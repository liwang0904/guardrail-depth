# Build the final report (ACM acmsmall template) from the committed results.
#
#   make            tables + figures from ../results, then the PDF (main.pdf)
#   make assets     only regenerate tables/ and figures/ (python, ~10 s on a laptop CPU)
#   make pdf        only run LaTeX (pdflatex + bibtex)
#   make clean
#
# PYTHON defaults to the project environment's interpreter if it is active.
PYTHON ?= python
LATEX  := pdflatex -interaction=nonstopmode -halt-on-error

all: assets pdf

assets:
	$(PYTHON) make_assets.py all

pdf:
	# The first pass runs before the .aux/.bbl exist; only the last pass must be error-free.
	-pdflatex -interaction=nonstopmode main >/dev/null
	bibtex main >/dev/null
	-pdflatex -interaction=nonstopmode main >/dev/null
	$(LATEX) main >/dev/null || (grep -n -A3 '^!' main.log; exit 1)
	@grep -q "Rerun to get" main.log && $(LATEX) main >/dev/null || true
	@echo "main.pdf: $$(grep -o 'Output written on main.pdf ([0-9]* page' main.log | grep -o '[0-9]* page[s]*')"

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.fls main.fdb_latexmk main.toc

.PHONY: all assets pdf clean
