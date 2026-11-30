# One command per pipeline stage. `make all` reproduces every number and figure.
CONFIG ?= configs/config.yaml
SCIENCE ?= configs/science_2025.yaml
COMMON ?= configs/common_2025.yaml
MONITOR ?= configs/monitoring.yaml
MONITOR_PAGE_PORT ?= 8002
PY ?= python

.PHONY: all data data-2025 demo-data validate prepare train evaluate figures external \
        science common monitor intervene monitor-page monitor-ui serve batch test clean bundle docker-build docker-run docker-test docker-smoke \
        aws-push aws-deploy aws-artifacts aws-teardown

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

## Evidently monitoring of the 2025-ready model (run `make common` first). See configs/monitoring.yaml.
monitor:         ## retrospective: 2022 test vs all PISA 2025 -> reports/monitoring_common + Evidently workspace
	$(PY) -m src.monitoring.monitor --config $(MONITOR)

intervene:       ## prospective: flag PISA 2025 students from survey answers only -> reports/intervention_2025
	$(PY) -m src.monitoring.intervene --config $(MONITOR)

monitor-page:    ## serve the companion page on http://localhost:$(MONITOR_PAGE_PORT)/monitoring_dashboard.html
	$(PY) -m http.server $(MONITOR_PAGE_PORT) --bind 127.0.0.1 --directory reports/monitoring_common

monitor-ui:      ## Evidently UI on http://localhost:8001 (the API uses 8000)
	evidently ui --workspace monitoring/workspace --port 8001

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

## Docker. `make bundle` copies only the deployed models into dist/models.
IMAGE ?= student-support
TRACK ?= maths

bundle:
	$(PY) -m src.serve.bundle

docker-build: bundle  ## serve image for one track: make docker-build TRACK=common
	docker build --build-arg MODEL_TRACK=$(TRACK) -t $(IMAGE):$(TRACK) .

docker-run:
	docker run --rm -p 8000:8000 $(IMAGE):$(TRACK)

docker-test:     ## the 15 tests inside the pipeline image
	docker build --target pipeline -t $(IMAGE)-pipeline .
	docker run --rm $(IMAGE)-pipeline

docker-smoke:    ## start the serve image, call /health and /predict, stop it
	docker run -d --rm --name sps-smoke -p 8000:8000 $(IMAGE):$(TRACK)
	sleep 5
	curl -fsS localhost:8000/health && echo
	curl -fsS -X POST localhost:8000/predict -H 'Content-Type: application/json' \
	     -d '{"features": {"ESCS": -1.2, "MATHEFF": -0.5, "ANXMAT": 0.8}}' && echo
	docker stop sps-smoke

## AWS (see deploy/aws/README.md). TRACK=common etc. is passed through.
aws-push:        ## build the serve image and push it to ECR
	TRACK=$(TRACK) bash deploy/aws/1_push_image.sh

aws-deploy:      ## one EC2 instance running the image on port 80
	TRACK=$(TRACK) bash deploy/aws/2_deploy_ec2.sh

aws-artifacts:   ## models, reports and configs to a private S3 bucket
	bash deploy/aws/3_upload_artifacts.sh

aws-teardown:    ## terminate the instance (PURGE=1 also deletes the ECR repo)
	bash deploy/aws/4_teardown.sh

clean:
	rm -rf data/processed models/*.joblib models/manifest.json models/science_2025 \
	       reports/*.csv reports/*.json reports/figures/*.png reports/external_2025 reports/science_2025 \
	       models/common reports/common reports/external_2025_common reports/monitoring_common reports/intervention_2025 dist
