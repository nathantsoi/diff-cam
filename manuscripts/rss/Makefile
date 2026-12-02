TECTONIC ?= /usr/lib/chatgpt/resources/tectonic/tectonic

SRC  := main.tex
PDF  := main.pdf
DEPS := $(SRC) IEEEtran.cls references.bib $(wildcard figures/*.pdf)

.PHONY: all clean check-bib

all: $(PDF)

$(PDF): $(DEPS)
	$(TECTONIC) -X compile $(SRC) --reruns 2

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.fls *.fdb_latexmk *.synctex.gz

check-bib:
	@echo "Citations in $(SRC):"
	@grep -oE '\\cite[a-zA-Z]*\{[^}]+\}' $(SRC) | sort -u
