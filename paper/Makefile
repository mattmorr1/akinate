PY ?= ../.venv/bin/python

.PHONY: all plots clean
all: main.pdf

main.pdf: main.tex refs.bib $(wildcard sections/*.tex) $(wildcard figures/*.tex)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

plots:
	cd .. && $(PY) paper/figures/make_plots.py

clean:
	latexmk -C main.tex
