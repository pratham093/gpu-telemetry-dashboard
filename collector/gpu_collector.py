#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import math
import os
import random
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field

from prometheus_client import (
    CollectorRegistry,
    Gauge,
    Counter,
    Info,
    start_http_server,
)

log = logging.getLogger("gpu_collector")

_LABELS = ["gpu", "uuid", "name"]


@dataclass
class Metrics:
    registry: CollectorRegistry

    def __post_init__(self) -> None:
        g = lambda n, d: Gauge(n, d, _LABELS, registry=self.registry)  # noqa: E731
        self.up = g("gpu_up", "1 if the GPU is reachable, else 0")
        self.utilization = g("gpu_utilization_percent", "GPU core (SM) utilization, 0-100")
        self.mem_used = g("gpu_memory_used_bytes", "Frame buffer memory in use")
        self.mem_total = g("gpu_memory_total_bytes", "Total frame buffer memory")
        self.mem_util = g("gpu_memory_utilization_percent", "Memory used / total, 0-100")
        self.temperature = g("gpu_temperature_celsius", "Core temperature")
        self.power = g("gpu_power_watts", "Board power draw")
        self.power_limit = g("gpu_power_limit_watts", "Enforced board power limit")
        self.fan = g("gpu_fan_speed_percent", "Fan speed, 0-100 (0 if N/A)")
        self.clock_sm = g("gpu_clock_sm_mhz", "SM clock")
        self.clock_mem = g("gpu_clock_mem_mhz", "Memory clock")
        self.scrape_errors = Counter(
            "gpu_collector_scrape_errors_total",
            "Number of failed metric refresh cycles",
            registry=self.registry,
        )
        self.collections = Counter(
            "gpu_collector_collections_total",
            "Number of successful metric refresh cycles",
            registry=self.registry,
        )
        self.info = Info(
            "gpu_collector_build", "Static info about the running collector",
            registry=self.registry,
        )

    def publish(self, s: "GpuSample") -> None:
        labels = (str(s.index), s.uuid, s.name)
        self.up.labels(*labels).set(1)
        self.utilization.labels(*labels).set(s.utilization)
        self.mem_used.labels(*labels).set(s.mem_used)
        self.mem_total.labels(*labels).set(s.mem_total)
        self.mem_util.labels(*labels).set(
            100.0 * s.mem_used / s.mem_total if s.mem_total else 0.0
        )
        self.temperature.labels(*labels).set(s.temperature)
        self.power.labels(*labels).set(s.power)
        self.power_limit.labels(*labels).set(s.power_limit)
        self.fan.labels(*labels).set(s.fan)
        self.clock_sm.labels(*labels).set(s.clock_sm)
        self.clock_mem.labels(*labels).set(s.clock_mem)


@dataclass
class GpuSample:
    index: int
    uuid: str
    name: str
    utilization: float = 0.0
    mem_used: float = 0.0
    mem_total: float = 0.0
    temperature: float = 0.0
    power: float = 0.0
    power_limit: float = 0.0
    fan: float = 0.0
    clock_sm: float = 0.0
    clock_mem: float = 0.0


class Backend:
    name = "base"

    def sample(self) -> list[GpuSample]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class PynvmlBackend(Backend):
    name = "pynvml"

    def __init__(self) -> None:
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        self.count = pynvml.nvmlDeviceGetCount()
        log.info("pynvml initialised, %d GPU(s) found", self.count)

    def sample(self) -> list[GpuSample]:
        n = self.nvml
        out: list[GpuSample] = []
        for i in range(self.count):
            h = n.nvmlDeviceGetHandleByIndex(i)
            mem = n.nvmlDeviceGetMemoryInfo(h)
            util = n.nvmlDeviceGetUtilizationRates(h)
            s = GpuSample(
                index=i,
                uuid=_decode(n.nvmlDeviceGetUUID(h)),
                name=_decode(n.nvmlDeviceGetName(h)),
                utilization=float(util.gpu),
                mem_used=float(mem.used),
                mem_total=float(mem.total),
            )
            s.temperature = float(
                _safe(n.nvmlDeviceGetTemperature, h, n.NVML_TEMPERATURE_GPU)
            )
            s.power = _safe(n.nvmlDeviceGetPowerUsage, h, default=0) / 1000.0
            s.power_limit = _safe(n.nvmlDeviceGetEnforcedPowerLimit, h, default=0) / 1000.0
            s.fan = float(_safe(n.nvmlDeviceGetFanSpeed, h, default=0))
            s.clock_sm = float(_safe(n.nvmlDeviceGetClockInfo, h, n.NVML_CLOCK_SM, default=0))
            s.clock_mem = float(_safe(n.nvmlDeviceGetClockInfo, h, n.NVML_CLOCK_MEM, default=0))
            out.append(s)
        return out

    def close(self) -> None:
        try:
            self.nvml.nvmlShutdown()
        except Exception:
            pass


_SMI_QUERY = ",".join(
    [
        "index", "uuid", "name", "utilization.gpu", "memory.used", "memory.total",
        "temperature.gpu", "power.draw", "power.limit", "fan.speed",
        "clocks.sm", "clocks.mem",
    ]
)


class NvidiaSmiBackend(Backend):
    name = "nvidia-smi"

    def __init__(self) -> None:
        self.bin = shutil.which("nvidia-smi")
        if not self.bin:
            raise RuntimeError("nvidia-smi not found on PATH")
        self.sample()
        log.info("nvidia-smi backend ready (%s)", self.bin)

    def sample(self) -> list[GpuSample]:
        proc = subprocess.run(
            [self.bin, f"--query-gpu={_SMI_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        out: list[GpuSample] = []
        for line in proc.stdout.strip().splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) < 12:
                continue
            out.append(
                GpuSample(
                    index=int(_num(cols[0])),
                    uuid=cols[1],
                    name=cols[2],
                    utilization=_num(cols[3]),
                    mem_used=_num(cols[4]) * 1024 * 1024,
                    mem_total=_num(cols[5]) * 1024 * 1024,
                    temperature=_num(cols[6]),
                    power=_num(cols[7]),
                    power_limit=_num(cols[8]),
                    fan=_num(cols[9]),
                    clock_sm=_num(cols[10]),
                    clock_mem=_num(cols[11]),
                )
            )
        return out


@dataclass
class _SimGpu:
    index: int
    uuid: str
    name: str
    mem_total: float
    power_limit: float
    base_util: float
    util: float = 30.0
    mem_used: float = 0.0
    temp: float = 40.0
    phase: float = field(default_factory=lambda: random.uniform(0, math.tau))


class SimulatorBackend(Backend):
    name = "simulate"

    def __init__(self, num_gpus: int = 1, inject: bool = True) -> None:
        self.inject = inject
        self.t0 = time.monotonic()
        names = ["NVIDIA A100-SXM4-40GB", "Tesla T4", "NVIDIA L4", "RTX 4090"]
        self.gpus = [
            _SimGpu(
                index=i,
                uuid=f"GPU-SIM-{i:04d}-{random.randint(0, 0xffff):04x}",
                name=names[i % len(names)],
                mem_total=40 * 1024**3,
                power_limit=400.0,
                base_util=random.uniform(20, 60),
            )
            for i in range(num_gpus)
        ]
        self._fault: tuple[int, str, float] | None = None
        log.info(
            "simulator backend: %d GPU(s), anomaly injection %s",
            num_gpus, "ON" if inject else "OFF",
        )

    def _maybe_inject(self, now: float) -> None:
        if not self.inject:
            return
        if self._fault and now >= self._fault[2]:
            log.info("simulated fault '%s' cleared", self._fault[1])
            self._fault = None
        if self._fault is None and random.random() < 0.01:
            kind = random.choice(
                ["thermal_runaway", "power_spike", "memory_leak", "hung_hot"]
            )
            g = random.randrange(len(self.gpus))
            self._fault = (g, kind, now + random.uniform(20, 60))
            log.info("injecting simulated fault '%s' on gpu %d", kind, g)

    def sample(self) -> list[GpuSample]:
        now = time.monotonic()
        t = now - self.t0
        self._maybe_inject(now)
        fault_gpu, fault_kind = (-1, "")
        if self._fault:
            fault_gpu, fault_kind, _ = self._fault

        out: list[GpuSample] = []
        for g in self.gpus:
            wave = 25 * math.sin(0.02 * t + g.phase)
            burst = 35 if random.random() < 0.05 else 0
            target = g.base_util + wave + burst + random.gauss(0, 4)
            g.util += 0.3 * (target - g.util)
            g.util = _clamp(g.util, 0, 100)

            mem_target = (0.2 + 0.6 * g.util / 100) * g.mem_total
            g.mem_used += 0.1 * (mem_target - g.mem_used)

            temp_target = 35 + 0.55 * g.util + random.gauss(0, 1)
            g.temp += 0.15 * (temp_target - g.temp)
            power = 40 + (g.power_limit - 60) * (g.util / 100) ** 1.2
            power += random.gauss(0, 5)

            if g.index == fault_gpu:
                if fault_kind == "thermal_runaway":
                    g.temp += 45
                elif fault_kind == "power_spike":
                    power = g.power_limit * random.uniform(1.05, 1.2)
                elif fault_kind == "memory_leak":
                    g.mem_used = min(g.mem_total, g.mem_used + 0.05 * g.mem_total)
                elif fault_kind == "hung_hot":
                    g.util = 100
                    g.temp += 25

            out.append(
                GpuSample(
                    index=g.index,
                    uuid=g.uuid,
                    name=g.name,
                    utilization=round(g.util, 1),
                    mem_used=round(_clamp(g.mem_used, 0, g.mem_total)),
                    mem_total=g.mem_total,
                    temperature=round(_clamp(g.temp, 20, 110), 1),
                    power=round(_clamp(power, 0, g.power_limit * 1.3), 1),
                    power_limit=g.power_limit,
                    fan=round(_clamp(0.8 * g.util + 20, 0, 100), 1),
                    clock_sm=round(210 + 12 * g.util / 100 * 100),
                    clock_mem=1215,
                )
            )
        return out


def _decode(v: object) -> str:
    return v.decode() if isinstance(v, (bytes, bytearray)) else str(v)


def _num(s: str) -> float:
    s = s.strip()
    if not s or s.startswith("[") or s.lower() in ("n/a", "not supported"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _safe(fn, *args, default=0):
    try:
        return fn(*args)
    except Exception:
        return default


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def select_backend(name: str, num_gpus: int, inject: bool) -> Backend:
    order = [name] if name != "auto" else ["pynvml", "nvidia-smi", "simulate"]
    last_err: Exception | None = None
    for choice in order:
        try:
            if choice == "pynvml":
                return PynvmlBackend()
            if choice == "nvidia-smi":
                return NvidiaSmiBackend()
            if choice == "simulate":
                return SimulatorBackend(num_gpus=num_gpus, inject=inject)
            raise ValueError(f"unknown backend '{choice}'")
        except Exception as e:
            last_err = e
            log.warning("backend '%s' unavailable: %s", choice, e)
    raise SystemExit(f"no usable backend (last error: {last_err})")


def run(args: argparse.Namespace) -> None:
    registry = CollectorRegistry()
    metrics = Metrics(registry)

    backend = select_backend(args.backend, args.num_gpus, not args.no_inject)
    metrics.info.info({"backend": backend.name, "interval_s": str(args.interval)})

    start_http_server(args.port, registry=registry)
    log.info("serving metrics on :%d/metrics (backend=%s)", args.port, backend.name)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    while not stop.is_set():
        try:
            for s in backend.sample():
                metrics.publish(s)
            metrics.collections.inc()
        except Exception as e:
            metrics.scrape_errors.inc()
            log.error("metric refresh failed: %s", e)
        stop.wait(args.interval)

    backend.close()
    log.info("collector stopped")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPU telemetry collector for Prometheus")
    p.add_argument(
        "--backend",
        default=os.getenv("GPU_BACKEND", "auto"),
        choices=["auto", "pynvml", "nvidia-smi", "simulate"],
    )
    p.add_argument("--port", type=int, default=int(os.getenv("GPU_METRICS_PORT", "9400")))
    p.add_argument("--interval", type=float, default=float(os.getenv("GPU_SCRAPE_INTERVAL", "2")))
    p.add_argument("--num-gpus", type=int, default=int(os.getenv("GPU_SIM_COUNT", "2")))
    p.add_argument(
        "--no-inject",
        action="store_true",
        default=os.getenv("GPU_SIM_INJECT", "1") == "0",
    )
    return p.parse_args(argv)


def main() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    run(parse_args())


if __name__ == "__main__":
    main()
