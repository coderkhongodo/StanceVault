PYTHON ?= python

.PHONY: check reproduce primary-plan primary-train supplementary-plan test smoke

check:
	$(PYTHON) scripts/reproduce.py check

reproduce:
	$(PYTHON) scripts/reproduce.py all

primary-plan:
	$(PYTHON) scripts/run_primary.py

primary-train:
	$(PYTHON) scripts/run_primary.py --execute --skip-completed

supplementary-plan:
	$(PYTHON) -m explore.run --tier all

test:
	$(PYTHON) -m pytest tests explore/tests -q

smoke:
	$(PYTHON) -m explore.smoke
