# Build the report:  make        (requires latexmk + pdflatex, or upload report/ to Overleaf)
# Clean artifacts:   make clean
MAIN = main

all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(MAIN).tex

clean:
	latexmk -C $(MAIN).tex

.PHONY: all clean
