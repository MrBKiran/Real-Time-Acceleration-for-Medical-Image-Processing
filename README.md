# Real-time ultrasound processing with AI lesion marking

Raw ultrasound echo recordings go in; a cleaned-up picture with suspected breast lumps marked comes
out, fast enough for a live view. Built with free tools (Python, PyTorch, OpenCV) for project 259 of
the [MathWorks Challenge Project Hub](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub/tree/main/projects/Real-Time%20Acceleration%20for%20Medical%20Image%20Processing).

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

## Status in one paragraph

The whole chain runs on a laptop GPU (RTX 5050), on both simulated and real raw recordings, and
keeps up with 30 pictures per second (30 ms from recording to result, 11 angles). Pictures from the
real recordings are clear. **The AI is the weak part:** it scores Dice 0.58 on unseen breast images
(BUSI), but on our real phantom recordings most of its marks are in the wrong place. See
[results and limits](docs/PROJECT_GUIDE.md#10-results). The NVIDIA Holoscan version is written but
has never been run.

## Quick start (PowerShell)

Set-up and all commands are in [section 9 of the guide](docs/PROJECT_GUIDE.md#9-how-to-run-it). Once
set up:

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.run_pipeline --data data/processed/sim_sequence.npz
```

## Layout

```
src/          the pipeline, one folder per stage (io, beamforming, signal, enhancement, ai, pipeline)
scripts/      the commands you run
tests/        automatic checks
notebooks/    exploration
data/         datasets and files made from them (not in Git)
models/       trained AI weights
docs/         documents and measured results (simulated/ and real/)
```

## Data and credit

Raw recordings: [Zenodo 7986407](https://zenodo.org/records/7986407). Breast images with expert
masks: BUSI (Al-Dhabyani et al., *Data in Brief*, 2020). Project brief: MathWorks project 259.
