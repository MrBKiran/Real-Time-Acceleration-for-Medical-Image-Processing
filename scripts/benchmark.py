"""Latency / throughput benchmarks for every stage.

    python -m scripts.benchmark --out docs/results/simulated/benchmark.json

Run it from the project folder. It times beamforming, enhancement and AI inference one at a time
on made-up (random) data, so it needs no recordings and no trained model. It is a measuring tool
beside the pipeline, not a part of it. The result file is overwritten, so give --out a different
name to compare runs, for example once normally and once with --device cpu.

Words: a *benchmark* is a speed test; *latency* = time for one job; *throughput* = jobs finished
per second; *CPU* = the ordinary processor; *GPU* = graphics processor (very many simple workers
doing the same sum at once).
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from scripts.common import grid, simulate_sequence
from src.ai.model import ARCHS, build_model, n_params
from src.beamforming.compound import coherent_compound
from src.beamforming.geometry import element_positions
from src.beamforming.torch_das import TorchDAS, get_device
from src.enhancement import filters as F
from src.metrics import Timer

# Options: output file, which processor to use, and how many times to repeat each measurement.
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="docs/results/simulated/benchmark.json")
ap.add_argument("--device", default="auto")
ap.add_argument("--reps", type=int, default=15)
a = ap.parse_args()
dev = get_device(a.device)
# The GPU works in the background; sync waits for it, so the stopwatch covers the whole job.
sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else None


# Time one job, fn. First run it a few times without timing (warm-up, because first runs include
# one-off set-up), then time it reps times. Returns the mean, p95 (95 out of 100 runs were at least
# this fast) and fastest time, in milliseconds (ms).
def bench(fn, reps=a.reps, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        with Timer(sync) as t:
            fn()
        ts.append(t.dt * 1e3)
    return dict(mean_ms=float(np.mean(ts)), p95_ms=float(np.percentile(ts, 95)), min_ms=float(np.min(ts)))


# Record which machine and software the numbers came from.
res = dict(device=str(dev), torch=torch.__version__, cpu=platform.processor() or platform.machine(),
           threads=torch.get_num_threads(), cuda=torch.cuda.get_device_name(0) if dev.type == "cuda" else None)
ex = element_positions()          # positions of the probe's elements (tiny speaker-microphones)
fs, c = 31.25e6, 1540.0           # sampling frequency (per second), speed of sound (m/s)

# --- beamforming: NumPy reference vs torch, by angles and grid size ---
# Beamforming = turning raw echo recordings (RF data) into a picture. NumPy reference = the slow,
# easy-to-read version; torch (PyTorch) = the fast version that can use the GPU.
# It is tried with 1, 5 and 11 steering angles (plane-wave shots, whose pictures are averaged:
# "compounding") and two picture sizes (grid = rows x columns of pixels).
bf = {}
rng = np.random.default_rng(0)    # random numbers with a fixed start, so runs are repeatable
for na in (1, 5, 11):
    # Angles spread from -10 to +10 degrees (just straight down if there is only one).
    ang = np.linspace(-10, 10, na) if na > 1 else np.array([0.0])
    # Random noise stands in for a recording: (angles, elements, samples). That is fine for timing.
    rf = rng.normal(size=(na, 128, 2400)).astype(np.float32)
    for (nz, nx) in ((256, 128), (512, 256)):
        X, Z = grid(nx, nz)
        das = TorchDAS(ex, X, Z, ang, fs, c, 0.0, device=a.device)   # delay-and-sum beamformer
        r = bench(lambda: das(rf))
        key = f"torch_{na}ang_{nz}x{nx}"
        bf[key] = r
        # The slow NumPy version is timed only on the small cases, 2 runs each. "speedup" = how many
        # times faster torch was. The two do not do identical sums (torch first strips off the fast
        # wiggle, "IQ demodulation"; NumPy does not), so read it as a rough comparison.
        if (nz, nx) == (256, 128) and na <= 5:
            n = bench(lambda: coherent_compound(rf, X, Z, ex, ang, fs, c, 0.0), reps=2, warm=1)
            bf[f"numpy_ref_{na}ang_{nz}x{nx}"] = n
            bf[f"speedup_{na}ang_{nz}x{nx}"] = n["mean_ms"] / r["mean_ms"]
        print(key, r)
res["beamforming"] = bf

# --- enhancement ---
# Enhancement = reducing speckle (grain) in the picture. Each filter is timed on a random
# 256 x 128 picture: the torch version (on the chosen processor) and the CPU reference version.
# Median, Wiener and bilateral are three ways of smoothing; CLAHE boosts local contrast.
img_t = torch.rand(256, 128, device=dev)      # tensor: an array that can live on the GPU
img_n = img_t.cpu().numpy()                   # the same picture as a NumPy array
enh = {}
for name, tf, cf in (("median3", lambda: F.median_t(img_t, 3), lambda: F.median_cpu(img_n, 3)),
                     ("wiener5", lambda: F.wiener_t(img_t, 5), lambda: F.wiener_cpu(img_n, 5)),
                     ("bilateral5", lambda: F.bilateral_t(img_t, 5), lambda: F.bilateral_cpu(img_n, 5))):
    enh[name] = dict(torch=bench(tf), cpu_ref=bench(cf))
# CLAHE has only a CPU version. Then time the default filter chain, and the chain with CLAHE.
enh["clahe_cpu"] = bench(lambda: F.clahe_cpu(img_n))
enh["chain_median_bilateral"] = bench(lambda: F.Enhancer()(img_t))
enh["chain_median_bilateral_clahe"] = bench(lambda: F.Enhancer(["median", "bilateral", "clahe"])(img_t))
res["enhancement"] = enh

# --- inference (every architecture) ---
# Inference = running the AI model on a picture. Both designs are timed: the U-Net (CNN) and the small
# transformer. Their weights (adjustable numbers) are untrained here, which is fine for measuring
# speed. The U-Net's width is read from the trained model, so the size timed is the size really used.
base = torch.load("models/tinyunet.pt", map_location="cpu", weights_only=True).get("base", 8)
inf = {}
x = torch.rand(1, 1, 256, 128, device=dev)    # (pictures, grey layers, rows, columns)
# A batch is several pictures processed together; throughput = pictures per second.
xb = torch.rand(8, 1, 256, 128, device=dev)
for arch in ARCHS:
    m = build_model(arch, base=base).to(dev).eval()   # eval = "use the model, do not train it" mode
    with torch.no_grad():                             # skip the bookkeeping needed only for training
        r = {"params": n_params(m), "batch1": bench(lambda: m(x))}
        r8 = bench(lambda: m(xb))
        r["batch8"] = r8
        r["throughput_fps_batch8"] = 8 / (r8["mean_ms"] / 1e3)
        # On a GPU also try FP16: 16-bit numbers instead of 32-bit.
        if dev.type == "cuda":
            mh = build_model(arch, base=base).to(dev).eval().half()
            r["batch1_fp16"] = bench(lambda: mh(x.half()))
    inf[arch] = r
res["inference"] = inf
# Save the results (JSON, a plain-text format for named values) and show them on screen.
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
