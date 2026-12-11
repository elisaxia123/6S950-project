PYTHON ?= python3
.PHONY: reproduce figures check fetch-data prepare-data test
reproduce:
	$(PYTHON) scripts/reproduce.py
figures:
	$(PYTHON) scripts/reproduce.py --figures-only
check:
	$(PYTHON) scripts/check_project.py
fetch-data:
	bash scripts/fetch_af_data.sh
prepare-data:
	$(PYTHON) experiments/fine_tuning/prepare_report_data.py

test:
	$(PYTHON) -m unittest discover -s tests -v
