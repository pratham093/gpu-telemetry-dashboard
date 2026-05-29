# Deployment guide

Per-platform notes for running the stack on a real GPU. The application is
identical everywhere — only *how you get a GPU and reach Grafana* changes.

## Cost reality check

| Platform | Free GPU? | Docker? | Notes |
|---|---|---|---|
| **Google Colab** | ✅ free T4 | ❌ no | ephemeral (~12 h, idle ~90 min); use the notebook + tunnel |
| **Kaggle** | ✅ free T4/P100 (30 h/wk) | ❌ no | same approach as Colab |
| **Vast.ai** | ❌ ~$0.10–0.40/hr | ✅ yes | cheapest real VM; `docker compose ... gpu.yml` just works |
| **Lambda Labs** | ❌ ~$0.50–1.50/hr | ✅ yes | clean Ubuntu + drivers preinstalled |
| **Your own box** | — | ✅ yes | needs NVIDIA driver + Container Toolkit |

There is **no truly free Lambda or Vast tier** — they're low-cost rentals. Colab
and Kaggle are the only free GPUs here.

---

## Google Colab / Kaggle (free)

Use [`../colab_gpu_telemetry.ipynb`](../colab_gpu_telemetry.ipynb). Summary:

1. Select a GPU runtime (Colab: `Runtime → Change runtime type → T4`).
2. Set `REPO_URL` to your pushed repo.
3. Run all cells. The notebook installs deps, downloads Prometheus/Grafana/
   cloudflared binaries, launches everything, and prints a public Grafana URL.

Caveats: no Docker (we use binaries), no persistence across sessions, and the
tunnel URL changes each run. Keep the tab active to avoid idle disconnects.

---

## Vast.ai / Lambda / any Linux GPU VM (Docker)

Prereqs on the host: NVIDIA driver + the **NVIDIA Container Toolkit**.

```bash
# verify the toolkit (should print the GPU table):
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi

git clone <your-repo> && cd gpu-telemetry
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
```

Reach Grafana on the VM's public IP at `:3000`. If the provider firewalls ports,
either open `3000`/`9090` in their dashboard or tunnel from your laptop:

```bash
ssh -N -L 3000:localhost:3000 -L 9090:localhost:9090 user@VM_IP
```

On **Vast.ai**, when creating the instance either map the ports or run a
`cloudflared tunnel --url http://localhost:3000` inside the container the same
way the Colab notebook does.

### Installing the NVIDIA Container Toolkit (if missing)

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
```

---

## Verifying it works

```bash
# collector is exporting
curl -s localhost:9400/metrics | grep gpu_utilization_percent
# prometheus has the series
curl -s 'localhost:9090/api/v1/query?query=gpu_temperature_celsius'
# anomaly detector is scoring
curl -s 'localhost:9090/api/v1/query?query=gpu_anomaly_score'
```

In Grafana the dashboard is **GPU → GPU Telemetry & Anomaly Detection**. To force
an anomaly on a real GPU, run a load (e.g. `gpu-burn` or a training job) and watch
the score climb; the simulator injects faults automatically.

## Tuning the detector

Environment / flags on the anomaly service:

| Flag / env | Default | Effect |
|---|---|---|
| `--window` / `ANOMALY_WINDOW` | 120 | rolling history length per metric |
| `--zscore-threshold` | 3.5 | robust-z magnitude that casts a vote |
| `--ewma-threshold` | 4.0 | EWMA residual (in stddevs) that casts a vote |
| `--votes` | 2 | detectors that must agree to set the flag |
| `--warmup` | 30 | samples before a metric is trusted |
| `--refit-every` | 30 | cycles between IsolationForest refits |

Raise `--votes` or the thresholds to reduce false positives; lower them to catch
subtler drift.
