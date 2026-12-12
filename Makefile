PYTHON ?= python3
DATA_ROOT ?= ./data
NNODES ?= 16
NODE_RANK ?= 0
MASTER_ADDR ?= 127.0.0.1
MASTER_PORT ?= 29500

.PHONY: build kick-the-tires reproduce reproduce-single-node cluster-run cluster-smoke hetero-deploy scale-gauss overhead export-csv clean

build:
	$(PYTHON) -c "from csrc.build_ext import load_flowgs_ext; load_flowgs_ext(); print('FlowGS CUDA extension ready')"

kick-the-tires:
	FLOWGS_PYTHON=$(PYTHON) FLOWGS_DATA_ROOT=$(DATA_ROOT) bash scripts/kick_the_tires.sh

reproduce:
	NNODES=$(NNODES) NODE_RANK=$(NODE_RANK) MASTER_ADDR=$(MASTER_ADDR) MASTER_PORT=$(MASTER_PORT) \
		FLOWGS_PYTHON=$(PYTHON) FLOWGS_DATA_ROOT=$(DATA_ROOT) bash scripts/reproduce_all.sh

reproduce-single-node:
	NNODES=1 FLOWGS_PYTHON=$(PYTHON) FLOWGS_DATA_ROOT=$(DATA_ROOT) bash scripts/reproduce_all.sh

cluster-run:
	torchrun --nnodes=$(NNODES) --nproc_per_node=1 --node_rank=$(NODE_RANK) \
		--master_addr=$(MASTER_ADDR) --master_port=$(MASTER_PORT) \
		benchmarks/run_cluster_distributed.py --data_root $(DATA_ROOT) \
		--out results/cluster_distributed.json

cluster-smoke:
	torchrun --standalone --nproc_per_node=2 \
		benchmarks/run_cluster_distributed.py --data_root $(DATA_ROOT) \
		--scenes bicycle --max_views 2 --trials 3 \
		--out results/cluster_smoke.json

hetero-deploy:
	FLOWGS_DATA_ROOT=$(DATA_ROOT) bash scripts/launch_hetero_cluster.sh

scale-gauss:
	$(PYTHON) benchmarks/run_scale_gauss.py --data_root $(DATA_ROOT) --out results/scale_gauss.json

overhead:
	$(PYTHON) benchmarks/run_overhead_scaling.py --data_root $(DATA_ROOT) --out results/overhead_scaling.json

export-csv:
	$(PYTHON) benchmarks/export_golden_csvs.py
	$(PYTHON) benchmarks/export_sens_scale_csvs.py

clean:
	rm -rf csrc/__pycache__ flowgs/__pycache__ benchmarks/__pycache__ build
