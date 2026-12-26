# Handover: moving to the new laptop

> **Status 2026-12-25: this note has been carried out. Keep it only as history.** The set-up and the
> GPU / real-data work were done on the new laptop. Folders have moved since it was written, and the
> Zenodo converter no longer uses `--t0 auto` when the header stores firing delays. For current
> commands use [PROJECT_GUIDE.md](PROJECT_GUIDE.md), section 9.

Status as of 2026-12-24. Everything in this project is committed and pushed to branch
**`claude/admiring-knuth-azfhcf`** of `mrbkiran/real-time-acceleration-for-medical-image-processing`.
Nothing is left uncommitted.

## 1. Set up the new laptop

### 1.1 Get the code

```bash
git clone https://github.com/mrbkiran/real-time-acceleration-for-medical-image-processing.git "Real-Time Acceleration for Medical Image Processing"
```

```bash
cd "Real-Time Acceleration for Medical Image Processing"
```

```bash
git checkout claude/admiring-knuth-azfhcf
```

### 1.2 Copy the data (not in git)

Git does not hold the datasets. Copy these from the old laptop (USB drive, cloud drive, etc.) into the project folder:

| What | Where it goes | Needed for |
|---|---|---|
| `Dataset_BUSI_with_GT/` (folders `benign`, `malignant`, `normal`) | project root | BUSI training |
| Zenodo 7986407 `.mat` files (`USDATA_*.mat`, `USHEADER_*.mat`) | anywhere, e.g. `7986407/` in the project root | real-data pipeline run |

Do **not** copy `models/tinyunet.pt` from the old laptop. A failed fp16 run there may have overwritten it with NaN weights. The good copy comes from git.

### 1.3 Install Python packages

Use Python 3.10–3.12. Install the CUDA build of PyTorch **first**:

1. Run `nvidia-smi` and note the "CUDA Version" in the top right.
2. Go to https://pytorch.org/get-started/locally/ and pick Stable, Windows, Pip, Python, and the highest CUDA option that is not above your driver's version. Run the command it shows (it looks like `pip install torch --index-url https://download.pytorch.org/whl/cu126`).
3. Install the rest:

```bash
pip install numpy scipy h5py matplotlib opencv-python-headless pytest
```

Optional: `pip install onnx onnxscript onnxruntime` for ONNX export.

Do not run `pip install -r requirements.txt` before step 2. On Windows it installs the CPU-only torch.

### 1.4 Check it works

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

You want `True` and your GPU's name.

```bash
python -m pytest -q tests
```

Expect 21 passed. The Zenodo converter test takes about a minute.

## 2. What to run next (the GPU / real-data work)

One command does all of it and saves every step's log:

```bash
python -m scripts.run_local_suite --busi-root Dataset_BUSI_with_GT
```

With your real Zenodo data as well (adjust the paths to where you put the files):

```bash
python -m scripts.run_local_suite --busi-root Dataset_BUSI_with_GT --zenodo-glob "7986407/CIRS073_RUMC/**/USDATA_*.mat" --zenodo-header "7986407/CIRS040GSE/CIRS040GSE/USHEADER_*.mat"
```

It runs, in order:

1. Environment check (torch, CUDA, GPU name).
2. Simulated RF sequence, only if `data/sim_sequence.npz` is missing.
3. Streaming pipeline on the GPU, with the per-stage latency table.
4. Stage benchmarks → `docs/results/benchmark.json`.
5. BUSI + synthetic training with the benign/malignant/normal head → `models/tinyunet_busi.pt` (the synthetic `models/tinyunet.pt` is kept). Roughly 30–60 min on a GPU.
6. Cross-simulator evaluation of both checkpoints.
7. CNN vs transformer comparison → `docs/results/model_comparison.json`.
8. Optional: Zenodo files → converter (`--t0 auto`) → pipeline.

A failing step is reported and the suite moves on. Results land in `docs/results/local_run/summary.md` (paste-ready) and `summary.json`; per-step logs are `docs/results/local_run/*.log`.

Note: `run_local_suite.py` and `compare_models.py` were written in the cloud but **have not been run yet**. If a step fails, the log in `docs/results/local_run/` says why.

Use `--skip-train` to rerun everything except training, `--epochs N` to change the training length, `--no-classify` to train segmentation only.

## 3. After the run

1. Read `docs/results/local_run/summary.md`.
2. Update `README.md` with:
   - GPU model and per-stage CUDA latency (replaces the "user's CUDA run" numbers: 95 ms, 10.4 fps).
   - BUSI validation Dice, balanced accuracy and confusion matrix. Note that BUSI has no patient IDs, so validation is optimistic.
   - CNN vs transformer table.
   - Zenodo results, if run: estimated t0 and convention, and a look at the images.
   - Sections still missing from the README: t0 autofocus and the Zenodo converter, the model comparison, the local suite command, the CI workflow. Test count is 21.
3. Commit and push to `claude/admiring-knuth-azfhcf`. Check `models/tinyunet_busi.pt` is included: `*.pt` is in `.gitignore`, so add it with `git add -f models/tinyunet_busi.pt`.

To hand all of this to Claude Code on the new laptop, open a Claude Code session in the project folder and tell it: "Read HANDOVER.md and do sections 2 and 3."

## 4. Where things stand

### Done and validated (simulated data, CPU)

- **Beamforming:** PyTorch IQ delay-and-sum with precomputed look-up tables (`src/beamforming/torch_das.py`), about 4× the original NumPy version on the same CPU. Point targets within 50 µm lateral / 30 µm axial.
- **t0 autofocus** (`src/beamforming/autofocus.py`): estimates the time of sample 0 and the transmit-timing convention from the data, to about 100–200 ns (under one pixel).
- **Zenodo converter** (`scripts/convert_zenodo_mat.py`): tested end to end on fake files in the Zenodo layout; never run on the real files.
- **Enhancement:** median + bilateral by default; cyst CNR 2.17 → 4.20, gCNR 0.87 → 0.97. CLAHE lowers CNR, so it's optional.
- **Motion:** optical flow, 0.1494 ± 0.0023 mm/frame measured against 0.150 true.
- **AI:** TinyUNet (121k params), Dice 0.959 on simulated channel-data frames. TinySegFormer transformer (189k params), validation Dice 0.968 on synthetic phantoms; not yet compared head to head.
- **Pipeline:** threaded streaming runtime with per-stage timing; demo video `docs/results/demo.mp4`.
- **Old laptop GPU run:** 95 ms/frame end to end (5 angles), 10.4 fps pipelined, same image quality as CPU.

### Not done / not validated

- Training on real BUSI (needs the GPU laptop; section 2).
- The classification head has only been checked on fake data (0.89 balanced accuracy there).
- Real Zenodo data through the pipeline.
- Holoscan app (`src/pipeline/holoscan_app.py`) has never been run; needs the NVIDIA Holoscan SDK.
- MathWorks submission itself: registration, the form and your own demo recording.

### Known gotchas (from the old laptop)

- **NaN loss with `--amp`:** mixed precision is now off by default. Only add `--amp` if you want to try it; if loss goes `nan`, drop it.
- **Windows error 1455** (shared file mapping) with DataLoader workers: workers now default to 0 on Windows. Increasing virtual memory (page file) would allow `--workers 2`.
- `--busi-root` must be the folder that directly contains `benign`, `malignant`, `normal`.
- Run every `python -m ...` command from the project root.

## 5. Key files

| Path | What |
|---|---|
| `README.md` | full write-up, results, mapping to the MathWorks brief |
| `scripts/run_local_suite.py` | one-command GPU / real-data run |
| `scripts/run_pipeline.py` | streaming pipeline, per-stage timing, demo video |
| `scripts/compare_models.py` | CNN vs transformer |
| `scripts/convert_zenodo_mat.py` | Zenodo `.mat` → pipeline `.npz` with t0 autofocus |
| `src/ai/train.py` | training (`--data synthetic|busi|all`, `--arch unet|transformer`, `--classify`) |
| `models/tinyunet.pt`, `models/tinysegformer.pt` | synthetic-trained checkpoints |
| `.github/workflows/tests.yml` | CI: CPU torch + pytest on every push |
