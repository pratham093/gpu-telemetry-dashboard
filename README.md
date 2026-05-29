# GPU Telemetry Dashboard

End-to-end GPU monitoring: collect live telemetry from a GPU, store it in a
time-series database, visualize it in **Grafana**, and run **anomaly detection**
on the stream — all reproducible from one repo.

```
 ┌──────────────┐   /metrics   ┌────────────┐   PromQL    ┌──────────┐
 │  collector   │ ───:9400───▶ │ Prometheus │ ◀──query─── │ Grafana  │
 │ pynvml /     │              │  (TSDB)    │             │ dashboard│
 │ nvidia-smi / │              │   :9090    │             │  :3000   │
 │ simulator    │              └─────┬──────┘             └──────────┘
 └──────────────┘                    │  ▲
                                PromQL│  │ scrape anomaly scores :9500
                                  read│  │
                              ┌───────▼──┴────────┐
                              │ anomaly detector  │  z-score · EWMA · IsolationForest
                              └───────────────────┘
```

The anomaly detector **reads raw metrics back out of Prometheus**, scores them,
and **re-exposes the scores as Prometheus metrics** — so the dashboard plots the
ML output alongside the raw telemetry, and Prometheus alerting fires on it.

---

## Two ways to run

| | Best for | GPU | Grafana access |
|---|---|---|---|
| **A. Colab notebook** | a truly *free* GPU demo | free T4 | public Cloudflare tunnel URL |
| **B. Docker Compose** | any Linux GPU VM (Vast.ai / Lambda / your box) or a no-GPU laptop demo | real or simulated | `http://localhost:3000` |

> **Free-tier note:** Of the usual suspects, only **Google Colab** (and Kaggle)
> give a genuinely *free* GPU. **Lambda Labs** and **Vast.ai** are cheap-but-paid
> rentals (~$0.10–0.50/hr), not free tiers. Pick A for free, B for a real VM.

---

## A. Google Colab (free T4)  ⭐ recommended for a free run

1. Push this repo to GitHub (so the notebook can clone it).
2. Open [`colab_gpu_telemetry.ipynb`](colab_gpu_telemetry.ipynb) in Colab.
3. `Runtime → Change runtime type → T4 GPU`.
4. Edit the `REPO_URL` cell to point at your repo.
5. `Runtime → Run all`.
6. Open the printed `https://*.trycloudflare.com` URL → dashboard
   **GPU → GPU Telemetry & Anomaly Detection** (anonymous Admin, no login).

Colab has no Docker, so the notebook runs Prometheus + Grafana as downloaded
binaries and the two Python services as background processes. The collector
auto-detects the real T4 via `pynvml`; sessions are ephemeral (~12 h, idle ~90 min).

## B. Docker Compose (Linux VM or laptop)

```bash
# Works on ANY host — collector simulates 2 GPUs so the whole pipeline runs
docker compose up --build

# On a host with real NVIDIA GPU(s) + the NVIDIA Container Toolkit:
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Then open Grafana at **http://localhost:3000** (`admin` / `admin`), Prometheus at
**http://localhost:9090**. `make help` lists shortcuts.

### No Docker, no GPU? Run the Python pieces directly

```bash
make venv                 # or: pip install -r requirements.txt
make collector            # simulator on :9400  -> curl localhost:9400/metrics
# (point a Prometheus at :9400, then)
make anomaly              # scores on :9500
```

---

## What gets collected

Per GPU (labelled `gpu`, `uuid`, `name`), refreshed every ~2 s:

| Metric | Meaning |
|---|---|
| `gpu_utilization_percent` | SM (core) utilization |
| `gpu_memory_used_bytes` / `gpu_memory_total_bytes` / `gpu_memory_utilization_percent` | frame-buffer memory |
| `gpu_temperature_celsius` | core temperature |
| `gpu_power_watts` / `gpu_power_limit_watts` | board power draw vs enforced limit |
| `gpu_fan_speed_percent`, `gpu_clock_sm_mhz`, `gpu_clock_mem_mhz` | fan & clocks |
| `gpu_up`, `gpu_collector_*_total` | collector health |

**Collector backends** (auto-selected, override with `--backend`):
`pynvml` → `nvidia-smi` → `simulate`. The simulator produces physically-coupled
signals (temperature/power lag utilization, memory drifts with load) and
**injects faults** — thermal runaway, power spikes, a memory leak, a hung-but-hot
card — so the detector has something to catch with no real GPU.

## Anomaly detection

Three complementary detectors run per GPU; a small **voting rule** (≥2 agree)
raises `gpu_anomaly_flag` to suppress false positives:

- **Robust z-score (median/MAD)** — point outliers, resistant to the very spikes
  it's detecting (unlike mean/stddev, which they poison).
- **EWMA residual** — level shifts & drift (slow memory leak, temperature step).
- **IsolationForest (multivariate)** — *joint* anomalies invisible on any single
  axis (e.g. high temp at low utilization = a hung card). Optional: skipped
  cleanly if scikit-learn is unavailable.

Exposed metrics: `gpu_anomaly_score` (0–1), `gpu_anomaly_flag` (0/1),
`gpu_metric_robust_zscore`, `gpu_metric_ewma_residual`, `gpu_anomaly_iforest_score`.

## Alerting

[`prometheus/alerts.yml`](prometheus/alerts.yml) fires on both hard thresholds
(temp > 85 °C / 95 °C, power over limit, memory > 95 %, targets down) **and** the
ML verdict (`gpu_anomaly_flag == 1`). View under Prometheus → Alerts.

---

## Layout

```
collector/   gpu_collector.py      backends + Prometheus exporter (:9400)
anomaly/     anomaly_detector.py   reads Prometheus, scores, re-exports (:9500)
prometheus/  prometheus.yml        scrape config (Docker targets)
             alerts.yml            threshold + ML alert rules
grafana/provisioning/              auto datasource + dashboard JSON
docker-compose.yml                 full stack (simulator by default)
docker-compose.gpu.yml             override: expose real NVIDIA GPU(s)
colab_gpu_telemetry.ipynb          free-T4 runner (binaries + tunnel)
```

See [`docs/DEPLOY.md`](docs/DEPLOY.md) for per-platform deployment (Vast.ai,
Lambda, Colab) and troubleshooting.
