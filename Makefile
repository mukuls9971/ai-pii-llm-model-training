LOG_DIR = logs
PROFILE ?= configs/presets/deberta-on-ai4privacy.yaml

TIMESTAMP = $(shell date -u +%Y%m%d_%H%M%S)
LOG_FILE = $(LOG_DIR)/$(TIMESTAMP)_$@.log

.PHONY: install lint train evaluate benchmark compare report analyze clean dvc-setup \
	test-train-smoke remote-status remote-start remote-stop \
	remote-switch remote-sync remote-train remote-pull remote-ssh remote-bootstrap-ssh \
	generate-indian-address generate-address-benchmark \
	hf-publish-indian-address hf-publish-address-benchmark hf-publish-model-space

install: lint
	uv sync

lint:
	@mkdir -p $(LOG_DIR)
	(uv run ruff format . && uv run ruff check --fix .) 2>&1 | tee -a $(LOG_FILE)

train:
	@mkdir -p $(LOG_DIR)
	(uv run python main.py train --profile $(PROFILE) $(EXTRA_ARGS)) 2>&1 | tee -a $(LOG_FILE)

evaluate:
	@mkdir -p $(LOG_DIR)
	(uv run python main.py evaluate --profile $(PROFILE) $(EXTRA_ARGS)) 2>&1 | tee -a $(LOG_FILE)

benchmark:
	@mkdir -p $(LOG_DIR)
	(uv run python main.py benchmark --profile $(PROFILE) $(EXTRA_ARGS)) 2>&1 | tee -a $(LOG_FILE)

compare:
	@mkdir -p $(LOG_DIR)
	(uv run python main.py compare $(RUN_DIRS)) 2>&1 | tee -a $(LOG_FILE)

report:
	@mkdir -p $(LOG_DIR)
	(uv run python main.py report $(RUN_DIR)) 2>&1 | tee -a $(LOG_FILE)

generate-indian-address:
	@mkdir -p $(LOG_DIR)
	(uv run python -m pii_model.core.augmentation.indian_address \
		--output-dir data/generated/indian_address_v1 \
		$(EXTRA_ARGS)) 2>&1 | tee -a $(LOG_FILE)

generate-address-benchmark:
	@mkdir -p $(LOG_DIR)
	(uv run python -m pii_model.core.augmentation.address_benchmark_dataset \
		--output-dir data/generated/address_benchmark_v1 \
		$(EXTRA_ARGS)) 2>&1 | tee -a $(LOG_FILE)

hf-publish-indian-address:
	@mkdir -p $(LOG_DIR)
	(uv run python -m pii_model.hf_publish dataset \
		--dataset-key indian-address-v1 \
		--source-dir data/generated/indian_address_v1 \
		$(EXTRA_ARGS)) 2>&1 | tee -a $(LOG_FILE)

hf-publish-address-benchmark:
	@mkdir -p $(LOG_DIR)
	(uv run python -m pii_model.hf_publish dataset \
		--dataset-key address-benchmark-v1 \
		--source-dir data/generated/address_benchmark_v1 \
		$(EXTRA_ARGS)) 2>&1 | tee -a $(LOG_FILE)

hf-publish-model-space:
	@mkdir -p $(LOG_DIR)
	(bash hf_deploy/upload.sh) 2>&1 | tee -a $(LOG_FILE)

test-train-smoke:
	@mkdir -p $(LOG_DIR)
	(uv run python -m unittest tests.test_train_smoke) 2>&1 | tee -a $(LOG_FILE)

TRAINING_DIR ?= runs/
analyze:
	@if [ -z "$(TRAINING_DIR)" ]; then echo "Usage: make analyze TRAINING_DIR=<path>"; exit 1; fi
	@mkdir -p $(LOG_DIR)
	(uv run python main.py analyze $(TRAINING_DIR)) 2>&1 | tee -a $(LOG_FILE)

remote-status:
	@mkdir -p $(LOG_DIR)
	@uv run python -m pii_model.remote --profile $(PROFILE) status 2>&1 | tee -a $(LOG_FILE)

remote-start:
	@mkdir -p $(LOG_DIR)
	@uv run python -m pii_model.remote --profile $(PROFILE) start $(if $(MACHINE),--machine $(MACHINE)) 2>&1 | tee -a $(LOG_FILE)

remote-stop:
	@mkdir -p $(LOG_DIR)
	@uv run python -m pii_model.remote --profile $(PROFILE) stop 2>&1 | tee -a $(LOG_FILE)

remote-switch:
	@mkdir -p $(LOG_DIR)
	@uv run python -m pii_model.remote --profile $(PROFILE) switch --machine $(MACHINE) 2>&1 | tee -a $(LOG_FILE)

remote-sync:
	@mkdir -p $(LOG_DIR)
	@uv run python -m pii_model.remote --profile $(PROFILE) sync 2>&1 | tee -a $(LOG_FILE)

remote-train: remote-start remote-sync
	@mkdir -p $(LOG_DIR)
	@uv run python -m pii_model.remote --profile $(PROFILE) train $(if $(DETACHED),--detached) 2>&1 | tee -a $(LOG_FILE)

remote-pull:
	@mkdir -p $(LOG_DIR)
	@uv run python -m pii_model.remote --profile $(PROFILE) pull --run-id $(RUN_ID) 2>&1 | tee -a $(LOG_FILE)

remote-ssh:
	@mkdir -p $(LOG_DIR)
	@uv run python -m pii_model.remote --profile $(PROFILE) ssh --cmd '$(CMD)' 2>&1 | tee -a $(LOG_FILE)

remote-bootstrap-ssh:
	@uv run python -m pii_model.remote --profile $(PROFILE) bootstrap-ssh

dvc-setup:
	dvc init --subdir
	dvc config core.analytics false

clean:
	rm -rf runs reports/comparisons __pycache__ $(LOG_DIR) data/generated
