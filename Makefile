# PYTHON: interpreter with requirements.txt installed (e.g. make test PYTHON=.venv/bin/python)
PYTHON ?= python3

.PHONY: test test-fast figures checks results

# Full test suite (about 2 min; tests marked needs_terrain are skipped without terrain_data/N50E019.hgt)
test:
	$(PYTHON) -m pytest -q

# Without the tests marked slow
test-fast:
	$(PYTHON) -m pytest -q -m "not slow"

# Paper figures, tables and text checks (see paper/README.md)
figures:
	$(MAKE) -C paper figures PYTHON="$(PYTHON)"

checks:
	$(MAKE) -C paper checks PYTHON="$(PYTHON)"

results:
	$(MAKE) -C paper results PYTHON="$(PYTHON)"
