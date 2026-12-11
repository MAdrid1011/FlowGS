PYTHON ?= python3
DATA_ROOT ?= ./data

.PHONY: build kick-the-tires reproduce scale-gauss overhead export-csv clean

build:
	$(PYTHON) -c "from csrc.build_ext import get_ext; get_ext(); print('FlowGS CUDA extension ready')"

kick-the-tires:
	FLOWGS_PYTHON=$(PYTHON) FLOWGS_DATA_ROOT=$(DATA_ROOT) bash scripts/kick_the_tires.sh

reproduce:
	FLOWGS_PYTHON=$(PYTHON) FLOWGS_DATA_ROOT=$(DATA_ROOT) bash scripts/reproduce_all.sh

scale-gauss:
	$(PYTHON) benchmarks/run_scale_gauss.py --data_root $(DATA_ROOT) --out results/scale_gauss.json

overhead:
	$(PYTHON) benchmarks/run_overhead_scaling.py --data_root $(DATA_ROOT) --out results/overhead_scaling.json

export-csv:
	$(PYTHON) benchmarks/export_golden_csvs.py
	$(PYTHON) benchmarks/export_sens_scale_csvs.py

clean:
	rm -rf csrc/__pycache__ flowgs/__pycache__ benchmarks/__pycache__ build
