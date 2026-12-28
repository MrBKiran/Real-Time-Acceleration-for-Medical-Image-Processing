# Real-time ultrasound processing with AI lesion marking

Raw ultrasound echo recordings go in; a cleaned-up picture with suspected breast lumps marked comes
out, fast enough for a live view. Built with free tools (Python, PyTorch, OpenCV) for project 259 of
the [MathWorks Challenge Project Hub](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub/tree/main/projects/Real-Time%20Acceleration%20for%20Medical%20Image%20Processing),
as an open-source alternative to its MATLAB + GPU Coder route.

**A student prototype, not a medical device. Nothing here may be used to diagnose.**

![pipeline](docs/results/real/pipeline_diagram.png)

![one real frame: beamformed, enhanced, AI probability](docs/results/real/frame0_panels.png)

Video made from real recordings: [`docs/results/real/demo.mp4`](docs/results/real/demo.mp4)

## Where to start reading

| If you want | Read |
|---|---|
| The ideas and words, from zero | [docs/CONCEPTS.md](docs/CONCEPTS.md) |
| Goal, design, diagrams, how to run, results, limits | [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) |
| What was wrong and how it was fixed, step by step | [docs/PHASE_LOG.md](docs/PHASE_LOG.md) |

## What it does, against the project brief

| Step in the brief | MATLAB tool named there | What this repository uses |
|---|---|---|
| Make a picture from raw recordings | Phased Array System Toolbox | Delay-and-sum: a simple NumPy version and a fast PyTorch one |
| Run it on the graphics card | GPU Coder | The PyTorch version runs on CUDA as it is |
| Clean the picture | `medfilt2`, `wiener2`, `imbilatfilt`, `adapthisteq` | Median, Wiener, bilateral, CLAHE |
| Find and classify lumps with AI | Deep Learning Toolbox | A small U-Net, with an optional benign / malignant / normal output |
| Track movement (advanced) | optical flow or a recurrent network | Optical flow between pictures |
| Stream it | Holoscan SDK | Own small streaming runtime; a Holoscan version is written but **never run** |
| Measure | latency, throughput, visual quality | `scripts/benchmark.py` and the `evaluate_*.py` scripts |

## Status in one paragraph

The whole chain runs on a laptop GPU (RTX 5050), on simulated and on real raw recordings, and keeps
up with 30 pictures per second (11 angles): each real picture is ready about 60 ms after recording,
or 30 ms with movement tracking switched off. Pictures from the real recordings are clear. **The AI is
still the weak part:** on the breast phantom recordings it finds 24 of 40 outlined lumps and marks
something in 3 of 14 pictures that have none. On a second test block it raises few false alarms (5 of
40 pictures) but misses most of the faint targets. The outlines were drawn by eye by an AI assistant,
not by an expert. On unseen breast images (BUSI) it
scores Dice 0.56. A second model that names
benign / malignant / normal missed 10 of 30 cancers in testing. No Analog Devices hardware was used. See
[results and limits](docs/PROJECT_GUIDE.md#10-results).

## Quick start (PowerShell)

Set-up and all commands are in [section 9 of the guide](docs/PROJECT_GUIDE.md#9-how-to-run-it). Once
set up:

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.run_pipeline --data data/processed/sim_sequence.npz
```

## Layout

```
src/          the pipeline, one folder per stage (io, beamforming, signal, motion, enhancement, ai, pipeline)
scripts/      the commands you run
tests/        automatic checks (GitHub runs them on every push)
notebooks/    exploration
data/         datasets and files made from them (not in Git)
models/       trained AI weights
docs/         documents and measured results (simulated/ and real/)
```

## Data and credit

Raw recordings: [Zenodo 7986407](https://zenodo.org/records/7986407). Breast images with expert
masks: BUSI (Al-Dhabyani et al., *Data in Brief*, 2020). Project brief: MathWorks project 259.
