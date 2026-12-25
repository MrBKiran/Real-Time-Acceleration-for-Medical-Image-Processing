"""One command for the GPU / real-data steps.

    python -m scripts.run_local_suite --workers 6

Runs, in order (each step's full output is saved; a failing step is reported and the
suite continues with the next one):
  1. environment check (torch, CUDA, GPU name)
  2. simulated RF sequence (only if data/processed/sim_sequence.npz is missing)
  3. streaming pipeline on the GPU (per-stage latency)          -> docs/results/simulated/
  4. stage benchmarks                                           -> docs/results/simulated/benchmark.json
  5. BUSI + synthetic training with the classification head     -> models/tinyunet_busi.pt
     (starts from models/tinyunet.pt, which is kept unchanged)
  6. cross-simulator evaluation of both checkpoints
  7. CNN vs transformer comparison on this device (if models/tinysegformer.pt exists)
  8. optional: your real Zenodo files -> converter -> pipeline

Results: docs/results/local_run/summary.json and summary.md (paste-ready).

In plain words: a "do everything" button. It runs the other scripts one after another and writes one
summary. A "checkpoint" is a saved trained model; a "benchmark" is a speed test; BUSI is the public
set of real breast ultrasound pictures with hand-drawn answers.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]         # the project folder
OUT = ROOT / "docs" / "results" / "local_run"      # where this script writes its logs and summary
SIM = "data/processed/sim_sequence.npz"


# Run one step as a separate Python program, save everything it printed to <name>.log, and note in
# `log` whether it worked and how long it took.
def run(name, args, log):
    print(f"\n=== {name} ===\n  {' '.join(args)}", flush=True)
    t = time.time()
    p = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    (OUT / f"{name}.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr, encoding="utf-8")
    ok = p.returncode == 0                          # 0 means the program ended without an error
    tail = "\n".join((p.stdout.strip().splitlines() or [""])[-12:])     # its last 12 lines
    print(tail if ok else f"FAILED (exit {p.returncode}) - see {OUT / (name + '.log')}\n" + p.stderr[-2000:], flush=True)
    log[name] = dict(ok=ok, seconds=round(time.time() - t, 1), returncode=p.returncode)
    return ok


# Read a results file (JSON) if it exists, else None.
def jload(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--busi-root", default="data/raw/busi")
    ap.add_argument("--epochs", type=int, default=30)          # how many passes over the training pictures
    ap.add_argument("--workers", type=int, default=0)          # helper programs that prepare pictures
    ap.add_argument("--no-classify", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--zenodo-glob", default=None,
                    help='e.g. "data/raw/zenodo_7986407/CIRS073_RUMC/**/USDATA_*.mat"')
    ap.add_argument("--zenodo-header", default=None,
                    help='e.g. "data/raw/zenodo_7986407/CIRS073_RUMC/USHEADER_20210624112712S.mat"')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log, summary = {}, {}

    # 1. Which computer is this? CUDA = NVIDIA's way of running calculations on the graphics card.
    import torch
    env = dict(python=sys.version.split()[0], torch=torch.__version__, cuda_available=torch.cuda.is_available(),
               cuda_build=torch.version.cuda,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    summary["environment"] = env
    print("environment:", env)
    if not env["cuda_available"]:
        print("WARNING: CUDA not available - timings will be CPU timings. See README for installing the CUDA build of torch.")

    # 2-4. Simulated recording, live pipeline, speed test.
    if not (ROOT / SIM).exists():
        run("simulate", ["-m", "scripts.simulate_dataset", "--out", SIM, "--frames", "12"], log)
    if run("pipeline", ["-m", "scripts.run_pipeline", "--data", SIM, "--frames", "36"], log):
        pr = jload("docs/results/simulated/pipeline_results.json")
        summary["pipeline"] = dict(device=pr["device"], n_angles=pr["n_angles"],
                                   per_stage_ms={k: round(v["mean_ms"], 2) for k, v in pr["serial"]["latency"].items()},
                                   end_to_end_p95_ms=round(pr["serial"]["latency"]["end_to_end"]["p95_ms"], 1),
                                   pipelined_fps=round(pr["pipelined"]["fps"], 2), motion=pr.get("motion"),
                                   quality=pr.get("quality_frame0"))
    if run("benchmark", ["-m", "scripts.benchmark"], log):
        summary["benchmark"] = jload("docs/results/simulated/benchmark.json")

    # 5. Train the model that also says benign / malignant / normal.
    busi = (ROOT / a.busi_root) if not Path(a.busi_root).is_absolute() else Path(a.busi_root)
    ck = "models/tinyunet_busi.pt"
    if a.skip_train:
        print("\n(skipping training)")
    elif not (busi / "benign").is_dir():
        print(f"\nBUSI not found at {busi} (needs benign/malignant/normal sub-folders) - skipping training")
        log["train_busi"] = dict(ok=False, skipped="BUSI not found")
    else:
        args = ["-m", "src.ai.train", "--data", "all", "--busi-root", str(busi), "--epochs", str(a.epochs),
                "--init", "models/tinyunet.pt", "--out", ck, "--workers", str(a.workers)]
        if not a.no_classify:
            args.append("--classify")
        if run("train_busi", args, log):
            st = torch.load(ROOT / ck, map_location="cpu", weights_only=True)
            best = st["history"][st["best_epoch"] - 1]
            summary["busi_training"] = dict(best_epoch=st["best_epoch"], epochs=len(st["history"]),
                                            **{k: v for k, v in best.items() if k.startswith("busi_") or k.startswith("synthetic_")})
            summary["busi_test"] = st.get("test")          # scores on pictures never used in training

    # 6-7. Grade both saved models on a different simulator, then compare the two model designs.
    for name, c in (("eval_segmentation_model", "models/tinyunet.pt"), ("eval_busi_model", ck)):
        if (ROOT / c).exists() and run(name, ["-m", "scripts.evaluate_ai", "--ckpt", c,
                                              "--out", f"docs/results/local_run/{name}.json"], log):
            summary[name] = jload(f"docs/results/local_run/{name}.json")
    if (ROOT / "models" / "tinysegformer.pt").exists() and run("compare_models", ["-m", "scripts.compare_models"], log):
        summary["model_comparison"] = jload("docs/results/simulated/model_comparison.json")

    # 8. Real recordings, written to their own files so the main results are not overwritten.
    if a.zenodo_glob and a.zenodo_header:
        if run("convert_zenodo", ["-m", "scripts.convert_zenodo_mat", "--glob", a.zenodo_glob, "--header", a.zenodo_header,
                                  "--n-angles", "5", "--out", "data/processed/zenodo_suite.npz"], log):
            summary["zenodo_conversion"] = jload("data/processed/zenodo_suite_conversion.json")
            if run("pipeline_zenodo", ["-m", "scripts.run_pipeline", "--data", "data/processed/zenodo_suite.npz",
                                       "--frames", "30", "--out", "docs/results/local_run/zenodo"], log):
                pz = jload("docs/results/local_run/zenodo/pipeline_results.json")
                summary["pipeline_zenodo"] = dict(per_stage_ms={k: round(v["mean_ms"], 2) for k, v in pz["serial"]["latency"].items()},
                                                  pipelined_fps=round(pz["pipelined"]["fps"], 2))

    summary["steps"] = log
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (OUT / "summary.md").write_text(to_markdown(summary), encoding="utf-8")
    print(f"\nDone. {sum(v.get('ok', False) for v in log.values())}/{len(log)} steps OK. "
          f"Results: {OUT / 'summary.md'} and summary.json")


# Turn the collected numbers into a readable page (Markdown: plain text with simple formatting marks).
def to_markdown(s):
    L = ["# Local run summary", ""]
    e = s["environment"]
    L.append(f"- torch {e['torch']} (CUDA build {e['cuda_build']}), CUDA available: {e['cuda_available']}, GPU: {e['gpu']}")
    if "pipeline" in s:
        p = s["pipeline"]
        L += ["", f"## Pipeline ({p['device']}, {p['n_angles']} angles, 256x128)", "", "| stage | mean ms |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in p["per_stage_ms"].items()]
        L += ["", f"End-to-end p95 {p['end_to_end_p95_ms']} ms; pipelined throughput {p['pipelined_fps']} fps."]
        if p.get("motion"):
            L.append(f"Motion: {p['motion']['est_lateral_mean']:.4f} mm/frame (true {p['motion']['true_lateral_mm_per_frame']}).")
    if "busi_training" in s:
        b = s["busi_training"]
        L += ["", f"## BUSI training (best epoch {b['best_epoch']}/{b['epochs']}), validation pictures", ""]
        for k in ("busi_dice", "busi_iou", "busi_acc", "busi_balanced_acc", "synthetic_dice"):
            if k in b:
                L.append(f"- {k}: {b[k]:.3f}")
    if s.get("busi_test"):
        L += ["", "## Test pictures (never used in training)", "", "```", json.dumps(s["busi_test"], indent=1), "```"]
    for k in ("eval_segmentation_model", "eval_busi_model"):
        if k in s:
            L.append(f"- {k}: cross-simulator Dice (enhanced) {s[k]['enhanced']['dice']:.3f}, "
                     f"detections/frame {s[k]['mean_detections_per_frame']:.2f}")
    if "model_comparison" in s:
        L += ["", "## CNN vs transformer", "", "| model | params | in-dist Dice | cross-sim Dice | ms/frame |", "|---|---|---|---|---|"]
        for k, r in s["model_comparison"].items():
            L.append(f"| {k} | {r['params']:,} | {r['in_distribution_dice']:.3f} | {r['cross_simulator_dice_enhanced']:.3f} | {r['latency_ms_batch1']:.2f} |")
    L += ["", "## Steps", ""] + [f"- {k}: {'OK' if v.get('ok') else 'FAILED/SKIPPED'} ({v.get('seconds', '-')} s)" for k, v in s["steps"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
