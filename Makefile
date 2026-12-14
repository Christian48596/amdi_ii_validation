.PHONY: all train smoke test verify validation section5 figures figures-four-region reproduce manifest

PYTHON ?= python
DEVICE ?= cpu
OUTDIR ?= runs/figures

all:
	$(PYTHON) run_study.py all --device $(DEVICE)

train:
	$(PYTHON) run_study.py train --device $(DEVICE)

smoke:
	$(PYTHON) run_study.py smoke

test:
	$(PYTHON) -m pytest -q

verify:
	$(PYTHON) verify_release.py

validation:
	$(PYTHON) run_study.py experiment 01 --config configs/publication.json
	$(PYTHON) run_study.py experiment 02 --config configs/publication.json
	$(PYTHON) run_study.py experiment 03 --config configs/publication.json

section5:
	$(PYTHON) run_study.py experiment 11 --device $(DEVICE) --include-transfer
	$(PYTHON) run_study.py experiment 12 --device $(DEVICE) --include-transfer

figures:
	$(PYTHON) run_study.py figures --device $(DEVICE) --output $(OUTDIR)

figures-four-region:
	$(PYTHON) make_four_region_figures.py --checkpoint checkpoints/selected/best_policy.pt --device $(DEVICE) --outdir $(OUTDIR)

reproduce:
	$(PYTHON) reproduce_final_results.py --device $(DEVICE) --outdir runs/reproduced_results

manifest:
	$(PYTHON) tools/generate_manifest.py
