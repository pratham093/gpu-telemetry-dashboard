import subprocess
import threading
import time

import numpy as np
import matplotlib.pyplot as plt


def gpu_load(stop):
    try:
        import torch
        if not torch.cuda.is_available():
            return
        a = torch.randn(4096, 4096, device="cuda")
        b = torch.randn(4096, 4096, device="cuda")
        while not stop.is_set():
            (a @ b).sum().item()
    except Exception as e:
        print("load skipped:", e)


def sample():
    q = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    v = r.stdout.strip().splitlines()[0].split(",")
    return float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4])


def collect(duration=60):
    ts, util, mem, temp, power = [], [], [], [], []
    stop = threading.Event()

    def load_window():
        time.sleep(duration / 3)
        s = threading.Event()
        t = threading.Thread(target=gpu_load, args=(s,))
        t.start()
        time.sleep(duration / 3)
        s.set()

    threading.Thread(target=load_window, daemon=True).start()

    t0 = time.time()
    while time.time() - t0 < duration:
        try:
            u, mu, mt, te, po = sample()
        except Exception:
            u, mu, mt, te, po = 0, 0, 1, 0, 0
        ts.append(time.time() - t0)
        util.append(u)
        mem.append(100 * mu / mt if mt else 0)
        temp.append(te)
        power.append(po)
        time.sleep(1)
    return ts, util, mem, temp, power


def score(series, thr=3.5, win=15):
    out = []
    for i, x in enumerate(series):
        w = series[max(0, i - win):i]
        if len(w) < 8:
            out.append(0.0)
            continue
        med = np.median(w)
        mad = np.median(np.abs(np.array(w) - med)) or 1e-9
        z = abs(0.6745 * (x - med) / mad)
        out.append(1 / (1 + np.exp(-3 * (z / thr - 1))))
    return np.array(out)


def plot(ts, util, mem, temp, power, save=None):
    anom = np.maximum.reduce([score(util), score(temp), score(power), score(mem)])
    flag = anom > 0.5

    fig, ax = plt.subplots(5, 1, figsize=(11, 12), sharex=True)
    panels = [
        ("GPU utilization (%)", util, "tab:blue"),
        ("Memory used (%)", mem, "tab:purple"),
        ("Temperature (C)", temp, "tab:red"),
        ("Power (W)", power, "tab:orange"),
    ]
    for a, (title, y, c) in zip(ax, panels):
        a.plot(ts, y, color=c)
        a.set_ylabel(title)
        a.grid(alpha=0.3)
        for i in np.where(flag)[0]:
            a.axvspan(ts[i] - 0.5, ts[i] + 0.5, color="red", alpha=0.12)
    ax[4].plot(ts, anom, color="black")
    ax[4].axhline(0.5, ls="--", color="red")
    ax[4].set_ylabel("Anomaly score")
    ax[4].set_ylim(0, 1)
    ax[4].grid(alpha=0.3)
    ax[4].set_xlabel("seconds")
    fig.suptitle("GPU Telemetry + Anomaly Detection", fontsize=14)
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=120)
        print("saved", save)
    plt.show()


if __name__ == "__main__":
    data = collect(60)
    plot(*data, save="gpu_telemetry.png")
