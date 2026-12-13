PYTHON ?= python3
FLOWGS_RESULTS_DIR ?= results/distributed-v2
DATA_ROOT ?= ./data
NNODES ?= 16
NODE_RANK ?= 0
MASTER_ADDR ?= 127.0.0.1
MASTER_PORT ?= 29500

TORCHRUN = torchrun --nnodes=$(NNODES) --nproc_per_node=1 --node_rank=$(NODE_RANK) \
	--master_addr=$(MASTER_ADDR) --master_port=$(MASTER_PORT)

.PHONY: test-cpu build kick-the-tires reproduce cluster-run cluster-smoke scale-gauss overhead export-csv clean

test-cpu:
	$(PYTHON) tests/test_distributed_runtime.py -v

build:
	$(PYTHON) -c "from csrc.build_ext import load_flowgs_ext; load_flowgs_ext(); print('FlowGS CUDA extension ready')"

kick-the-tires:
	FLOWGS_DATA_ROOT=$(DATA_ROOT) bash scripts/kick_the_tires.sh

cluster-smoke:
	torchrun --standalone --nproc_per_node=2 \
		benchmarks/run_cluster_distributed.py --data_root $(DATA_ROOT) \
		--scenes bicycle --max_views 2 --trials 2 \
		--out results/cluster_smoke.json

cluster-run:
	$(TORCHRUN) benchmarks/run_cluster_distributed.py \
		--data_root $(DATA_ROOT) --ablation \
		--out results/cluster_distributed.json

reproduce:
	NNODES=$(NNODES) NODE_RANK=$(NODE_RANK) MASTER_ADDR=$(MASTER_ADDR) MASTER_PORT=$(MASTER_PORT) \
		FLOWGS_RESULTS_DIR="$(FLOWGS_RESULTS_DIR)" FLOWGS_PYTHON=$(PYTHON) FLOWGS_DATA_ROOT=$(DATA_ROOT) bash scripts/reproduce_all.sh

scale-gauss:
	$(TORCHRUN) benchmarks/run_scale_gauss.py \
		--data_root $(DATA_ROOT) --out "$(FLOWGS_RESULTS_DIR)/scale_gauss.json"

overhead:
	$(TORCHRUN) benchmarks/run_overhead_scaling.py \
		--data_root $(DATA_ROOT) --out "$(FLOWGS_RESULTS_DIR)/overhead_scaling.json"

export-csv:
	$(PYTHON) benchmarks/export_golden_csvs.py --input "$(FLOWGS_RESULTS_DIR)/e2e_and_ablation.json"
	FLOWGS_RESULTS_DIR="$(FLOWGS_RESULTS_DIR)" $(PYTHON) benchmarks/export_sens_scale_csvs.py

clean:
	rm -rf csrc/__pycache__ flowgs/__pycache__ benchmarks/__pycache__ build
