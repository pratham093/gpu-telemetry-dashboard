#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import math
import os
import signal
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass

import requests
from prometheus_client import CollectorRegistry, Gauge, Counter, start_http_server

try:
    import numpy as np
    from sklearn.ensemble import IsolationForest

    _HAVE_SKLEARN = True
except Exception:
    np = None  # type: ignore
    IsolationForest = None  # type: ignore
    _HAVE_SKLEARN = False

log = logging.getLogger("anomaly")

WATCHED_METRICS = [
    "gpu_utilization_percent",
    "gpu_memory_utilization_percent",
    "gpu_temperature_celsius",
    "gpu_power_watts",
]
FEATURE_METRICS = WATCHED_METRICS


@dataclass
class Thresholds:
    zscore: float = 3.5
    ewma_resid: float = 4.0
    votes_to_flag: int = 2
    warmup: int = 30


class RollingStats:
    def __init__(self, window: int, alpha: float) -> None:
        self.window = window
        self.alpha = alpha
        self.buf: dict[tuple[str, str], deque[float]] = defaultdict(
            lambda: deque(maxlen=window)
        )
        self.ewma: dict[tuple[str, str], float] = {}
        self.ewmvar: dict[tuple[str, str], float] = {}

    def update(self, gpu: str, metric: str, value: float) -> None:
        self.buf[(gpu, metric)].append(value)
        key = (gpu, metric)
        if key not in self.ewma:
            self.ewma[key] = value
            self.ewmvar[key] = 0.0
        else:
            prev = self.ewma[key]
            self.ewma[key] = self.alpha * value + (1 - self.alpha) * prev
            diff = value - prev
            self.ewmvar[key] = (1 - self.alpha) * (
                self.ewmvar[key] + self.alpha * diff * diff
            )

    def robust_z(self, gpu: str, metric: str, value: float) -> float:
        data = self.buf[(gpu, metric)]
        if len(data) < 5:
            return 0.0
        s = sorted(data)
        med = _median(s)
        mad = _median(sorted(abs(x - med) for x in s))
        if mad < 1e-9:
            mean = sum(data) / len(data)
            var = sum((x - mean) ** 2 for x in data) / len(data)
            sd = math.sqrt(var)
            return 0.0 if sd < 1e-9 else (value - mean) / sd
        return 0.6745 * (value - med) / mad

    def ewma_resid(self, gpu: str, metric: str, value: float) -> float:
        key = (gpu, metric)
        if key not in self.ewma:
            return 0.0
        sd = math.sqrt(max(self.ewmvar[key], 1e-9))
        return (value - self.ewma[key]) / sd

    def count(self, gpu: str, metric: str) -> int:
        return len(self.buf[(gpu, metric)])

    def matrix(self, gpu: str, metrics: list[str]) -> "np.ndarray | None":
        if not _HAVE_SKLEARN:
            return None
        cols = [list(self.buf[(gpu, m)]) for m in metrics]
        n = min((len(c) for c in cols), default=0)
        if n < 5:
            return None
        return np.array([[c[-n + i] for c in cols] for i in range(n)], dtype=float)


class IForestPool:
    def __init__(self, refit_every: int = 30) -> None:
        self.refit_every = refit_every
        self.models: dict[str, IsolationForest] = {}
        self.seen: dict[str, int] = defaultdict(int)

    def score(self, gpu: str, stats: RollingStats, point: list[float]) -> float:
        if not _HAVE_SKLEARN:
            return 0.0
        self.seen[gpu] += 1
        if gpu not in self.models or self.seen[gpu] % self.refit_every == 0:
            X = stats.matrix(gpu, FEATURE_METRICS)
            if X is None or len(X) < 20:
                return 0.0
            model = IsolationForest(
                n_estimators=100, contamination="auto", random_state=0
            )
            model.fit(X)
            self.models[gpu] = model
        model = self.models.get(gpu)
        if model is None:
            return 0.0
        raw = float(model.decision_function(np.array([point]))[0])
        return _clamp(0.5 - raw, 0.0, 1.0)


class Metrics:
    def __init__(self, registry: CollectorRegistry) -> None:
        self.up = Gauge(
            "anomaly_detector_up", "1 while the detector loop is healthy",
            registry=registry,
        )
        self.zscore = Gauge(
            "gpu_metric_robust_zscore", "Robust (median/MAD) z-score per metric",
            ["gpu", "metric"], registry=registry,
        )
        self.ewma = Gauge(
            "gpu_metric_ewma_residual", "EWMA residual in running-stddev units",
            ["gpu", "metric"], registry=registry,
        )
        self.iforest = Gauge(
            "gpu_anomaly_iforest_score", "IsolationForest multivariate score, 0-1",
            ["gpu"], registry=registry,
        )
        self.score = Gauge(
            "gpu_anomaly_score", "Combined anomaly score, 0-1",
            ["gpu"], registry=registry,
        )
        self.flag = Gauge(
            "gpu_anomaly_flag", "1 if the GPU is flagged anomalous, else 0",
            ["gpu"], registry=registry,
        )
        self.cycles = Counter(
            "anomaly_detector_cycles_total", "Completed detection cycles",
            registry=registry,
        )
        self.errors = Counter(
            "anomaly_detector_errors_total", "Failed detection cycles",
            registry=registry,
        )


class PrometheusClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def latest(self, metric: str) -> dict[str, float]:
        r = self.session.get(
            f"{self.base_url}/api/v1/query", params={"query": metric}, timeout=10
        )
        r.raise_for_status()
        payload = r.json()
        if payload.get("status") != "success":
            raise RuntimeError(f"prometheus query failed: {payload}")
        out: dict[str, float] = {}
        for series in payload["data"]["result"]:
            gpu = series["metric"].get("gpu", "?")
            out[gpu] = float(series["value"][1])
        return out


def detect_cycle(
    prom: PrometheusClient,
    stats: RollingStats,
    iforest: IForestPool,
    metrics: Metrics,
    th: Thresholds,
) -> None:
    snapshot: dict[str, dict[str, float]] = defaultdict(dict)
    for m in WATCHED_METRICS:
        for gpu, value in prom.latest(m).items():
            snapshot[gpu][m] = value

    for gpu, values in snapshot.items():
        votes = 0
        combined = 0.0

        for m in WATCHED_METRICS:
            if m not in values:
                continue
            v = values[m]
            stats.update(gpu, m, v)
            if stats.count(gpu, m) < th.warmup:
                continue
            z = stats.robust_z(gpu, m, v)
            e = stats.ewma_resid(gpu, m, v)
            metrics.zscore.labels(gpu, m).set(z)
            metrics.ewma.labels(gpu, m).set(e)
            if abs(z) >= th.zscore:
                votes += 1
            if abs(e) >= th.ewma_resid:
                votes += 1
            combined = max(
                combined,
                _norm(abs(z), th.zscore),
                _norm(abs(e), th.ewma_resid),
            )

        if all(m in values for m in FEATURE_METRICS):
            point = [values[m] for m in FEATURE_METRICS]
            iscore = iforest.score(gpu, stats, point)
            metrics.iforest.labels(gpu).set(iscore)
            if iscore >= 0.6:
                votes += 1
            combined = max(combined, iscore)

        metrics.score.labels(gpu).set(round(combined, 4))
        flagged = votes >= th.votes_to_flag
        metrics.flag.labels(gpu).set(1 if flagged else 0)
        if flagged:
            log.warning(
                "GPU %s flagged anomalous (votes=%d, score=%.2f) values=%s",
                gpu, votes, combined,
                {k: round(v, 1) for k, v in values.items()},
            )


def run(args: argparse.Namespace) -> None:
    registry = CollectorRegistry()
    metrics = Metrics(registry)
    prom = PrometheusClient(args.prometheus_url)
    stats = RollingStats(window=args.window, alpha=args.ewma_alpha)
    iforest = IForestPool(refit_every=args.refit_every)
    th = Thresholds(
        zscore=args.zscore_threshold,
        ewma_resid=args.ewma_threshold,
        votes_to_flag=args.votes,
        warmup=args.warmup,
    )

    start_http_server(args.port, registry=registry)
    log.info(
        "anomaly detector on :%d/metrics, reading %s (sklearn=%s)",
        args.port, args.prometheus_url, _HAVE_SKLEARN,
    )
    if not _HAVE_SKLEARN:
        log.warning("scikit-learn not available -- IsolationForest disabled")

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    while not stop.is_set():
        try:
            detect_cycle(prom, stats, iforest, metrics, th)
            metrics.up.set(1)
            metrics.cycles.inc()
        except Exception as e:
            metrics.up.set(0)
            metrics.errors.inc()
            log.error("detection cycle failed: %s", e)
        stop.wait(args.interval)

    log.info("anomaly detector stopped")


def _median(sorted_vals: list[float]) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return sorted_vals[mid]
    return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _norm(deviation: float, threshold: float) -> float:
    if threshold <= 0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-3.0 * (deviation / threshold - 1.0)))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPU telemetry anomaly detector")
    p.add_argument(
        "--prometheus-url",
        default=os.getenv("PROMETHEUS_URL", "http://localhost:9090"),
    )
    p.add_argument("--port", type=int, default=int(os.getenv("ANOMALY_PORT", "9500")))
    p.add_argument("--interval", type=float, default=float(os.getenv("ANOMALY_INTERVAL", "5")))
    p.add_argument("--window", type=int, default=int(os.getenv("ANOMALY_WINDOW", "120")))
    p.add_argument("--ewma-alpha", type=float, default=0.2)
    p.add_argument("--zscore-threshold", type=float, default=3.5)
    p.add_argument("--ewma-threshold", type=float, default=4.0)
    p.add_argument("--votes", type=int, default=2)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--refit-every", type=int, default=30)
    return p.parse_args(argv)


def main() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    run(parse_args())


if __name__ == "__main__":
    main()
