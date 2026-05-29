.PHONY: up up-gpu down logs collector anomaly venv clean help

up:            ## start full stack (simulator)
	docker compose up --build

up-gpu:        ## start full stack against a real NVIDIA GPU
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build

down:          ## stop and remove containers
	docker compose down

logs:          ## follow logs
	docker compose logs -f

venv:          ## create a local venv with all deps
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

collector:     ## run the collector locally (simulator) on :9400
	python3 collector/gpu_collector.py --backend simulate --port 9400

anomaly:       ## run the anomaly detector locally on :9500 (needs Prometheus on :9090)
	python3 anomaly/anomaly_detector.py --prometheus-url http://localhost:9090 --port 9500

clean:         ## remove local data/logs and downloaded binaries
	rm -rf tsdb logs prometheus-* grafana-* bin *.tgz

help:          ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n", $$1, $$2}'
