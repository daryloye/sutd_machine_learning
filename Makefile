# One command per pipeline stage. `make all` reproduces every number and figure.
CONFIG ?= configs/config.yaml
SCIENCE ?= configs/science_2025.yaml
COMMON ?= configs/common_2025.yaml
PY ?= python

.PHONY: all data data-2025 demo-data validate prepare train evaluate figures external \
        science common serve batch test clean

## Main project: maths, trained on PISA 2022, then tested out of time on PISA 2025
all: validate prepare train evaluate external

data:            ## extract Singapore rows from the PISA 2022 files (needs data/raw/*.sav)
	$(PY) -m src.data.extract --config $(CONFIG)

data-2025:       ## extract Singapore rows from the PISA 2025 files (needs data/raw/2025/*.sav)
	$(PY) -m src.data.extract --config $(CONFIG) --external

demo-data:       ## SYNTHETIC stand-ins for both cycles, for smoke tests only
	$(PY) -m src.data.make_synthetic --config $(CONFIG)
	$(PY) -m src.data.make_synthetic --config $(CONFIG) --external

validate:
	$(PY) -m src.data.validate --config $(CONFIG)

prepare:
	$(PY) -m src.data.prepare --config $(CONFIG)

train:
	$(PY) -m src.models.train --config $(CONFIG)

evaluate figures: ## metrics, bias audit and every figure in reports/figures
	$(PY) -m src.models.evaluate --config $(CONFIG)

external:        ## frozen 2022 models scored on PISA 2025 Singapore -> reports/external_2025
	$(PY) -m src.models.external_test --config $(CONFIG)

## Fair 2025 test: a 2022 model trained only on questions asked in both cycles
common:
	$(PY) -m src.data.prepare --config $(COMMON)
	$(PY) -m src.models.train --config $(COMMON)
	$(PY) -m src.models.evaluate --config $(COMMON)
	$(PY) -m src.models.external_test --config $(COMMON)

## Science track: the same pipeline on PISA 2025, where science was the focus subject
science:
	$(PY) -m src.data.validate --config $(SCIENCE)
	$(PY) -m src.data.prepare --config $(SCIENCE)
	$(PY) -m src.models.train --config $(SCIENCE)
	$(PY) -m src.models.evaluate --config $(SCIENCE)

serve:           ## maths model; MODELS_DIR=models/science_2025 serves the science model
	uvicorn src.serve.app:app --host 0.0.0.0 --port 8000

batch:
	$(PY) -m src.serve.batch_predict --input data/processed/test.parquet --output reports/ranked_students.csv

test:
	$(PY) -m pytest -q

clean:
	rm -rf data/processed models/*.joblib models/manifest.json models/science_2025 \
	       reports/*.csv reports/*.json reports/figures/*.png reports/external_2025 reports/science_2025 \
	       models/common reports/common reports/external_2025_common
