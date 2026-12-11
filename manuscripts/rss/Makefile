LATEXMK ?= latexmk

SRC  := main.tex
PDF  := main.pdf
DEPS := $(SRC) IEEEtran.cls references.bib $(wildcard figures/*.pdf)

.PHONY: all clean check-bib watch

all: $(PDF)

$(PDF): $(DEPS)
	@if [ -f $(PDF) ]; then cp -p $(PDF) .$(PDF).bak; fi
	@$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error $(SRC) || { \
		if [ -f .$(PDF).bak ]; then mv .$(PDF).bak $(PDF); fi; \
		exit 1; \
	}
	@rm -f .$(PDF).bak

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.fls *.fdb_latexmk *.synctex.gz .$(PDF).bak

check-bib:
	@echo "Citations in $(SRC):"
	@grep -oE '\\cite[a-zA-Z]*\{[^}]+\}' $(SRC) | sort -u

watch:
	@echo "Watching $(DEPS) for changes (Ctrl-C to stop)..."
	@$(MAKE) $(PDF) || true
	@trap 'exit 0' INT TERM; \
	prev=$$(stat -c '%n:%Y' $(DEPS) figures/*.pdf 2>/dev/null | sort -u); \
	while true; do \
		sleep 1; \
		curr=$$(stat -c '%n:%Y' $(DEPS) figures/*.pdf 2>/dev/null | sort -u); \
		if [ "$$curr" != "$$prev" ]; then \
			echo "Change detected, rebuilding $(PDF)..."; \
			$(MAKE) $(PDF) || true; \
			prev="$$curr"; \
		fi; \
	done
