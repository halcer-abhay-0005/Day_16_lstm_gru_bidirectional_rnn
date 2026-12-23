PY ?= .venv/bin/python

.PHONY: setup data train evaluate align tagger bias api smoke test all clean

setup:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) scripts/prepare_corpus.py

train:
	mkdir -p results models
	$(PY) scripts/train_lm.py --epochs 100 --patience 12 2>&1 | tee results/train_log.txt

evaluate:
	$(PY) scripts/evaluate_lm.py

align:
	$(PY) scripts/check_alignment.py

tagger:
	$(PY) scripts/train_tagger.py 2>&1 | tee results/tagging_train.log

bias:
	$(PY) scripts/forget_bias_experiment.py

api:
	$(PY) scripts/serve.py --port 8016

# Starts the API, records real requests (including 422 bodies), stops it again.
smoke:
	@$(PY) scripts/serve.py --port 8016 > /tmp/day16_uvicorn.log 2>&1 & \
	pid=$$!; sleep 3; \
	$(PY) scripts/api_smoke.py --base http://127.0.0.1:8016; \
	kill $$pid

test:
	$(PY) -m pytest

all: data train evaluate align tagger bias test

clean:
	rm -rf .pytest_cache results models
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
