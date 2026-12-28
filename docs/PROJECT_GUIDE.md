# Project guide

New to the words used here? Read [CONCEPTS.md](CONCEPTS.md) first.
For what was done and when, see [PHASE_LOG.md](PHASE_LOG.md). Measured numbers are in section 10.

## 1. Objective

Build a program that takes the **raw echo recordings** of an ultrasound scanner and, fast enough for
a live view, turns them into a picture, cleans it up, and has a small AI mark a suspected breast
lump. This is project 259 of the
[MathWorks Challenge Project Hub](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub/tree/main/projects/Real-Time%20Acceleration%20for%20Medical%20Image%20Processing),
run with Analog Devices.

## 2. Why do it

* Portable scanners must process a lot of data on small hardware while a person is being scanned.
* A picture that arrives late is hard to use: the hand moves, the view lags.
* Automatic marking of a suspicious area could help a less experienced operator, faster.
* For you: it covers signal processing, image processing, AI and GPU programming in one system.

It is a **student/research prototype**, not a medical device. Nothing here may be used to diagnose.

## 3. What is special about this version (and what is not)

Special:

* The whole chain, from raw recordings to AI overlay, runs on one laptop GPU with free tools.
* Every stage has a simple readable version or reference next to the fast one, so it can be checked.
* It runs on **real** raw recordings (a tissue-like phantom), not only on simulations.
* The AI is scored on images it never saw during training or model choice. (BUSI does not say
  which patient each picture is from, so one patient may be on both sides and the score may be a
  little too high.)

Not special: delay-and-sum beamforming, these filters and U-Net are all standard, well-known
methods. This is good engineering, not new science. Say so if you present it.

## 4. What it costs

| Cost | This project | The route named in the brief |
|---|---|---|
| Software | Free: Python, PyTorch, OpenCV, NumPy | MATLAB, GPU Coder and several toolboxes (paid licences; student licences exist) |
| Data | Free public datasets (BUSI, Zenodo 7986407) | Same |
| Computer | The laptop you have (RTX 5050 GPU) | GPU edge device |
| Signal hardware | None: recorded and simulated data | Analog Devices high-speed ADC board |
| Operating system | Windows for everything except Holoscan | Linux (Holoscan) |

The running cost in time and memory is measured in section 10.

## 5. How we arrive at the solution

| Problem | Options | Choice and reason |
|---|---|---|
| Which tool? | MATLAB + GPU Coder, or Python + PyTorch | PyTorch: free, and the same code runs on CPU or CUDA. |
| Which picture method? | Delay-and-sum, or adaptive/learned beamformers | DAS: standard, predictable, fast on a GPU. |
| Sharp **and** fast? | 1 angle (fast, blurry) to 75 angles (sharp, slow) | A few evenly spaced angles, chosen by measurement. |
| Coarse grid without errors? | Beamform the raw wiggle, or IQ | IQ demodulation first. |
| When did each recording start? | Read the header's firing delays, or guess (autofocus) | Header delays. On the real recordings the guess failed (cyst contrast 0.18 against 3.19). |
| Has the tissue moved? | Optical flow, or a recurrent network | Optical flow: needs no training. |
| Speckle? | Median, Wiener, bilateral, CLAHE | Median + bilateral: best lump contrast in the simulated test. |
| Which AI? | Large network, or small U-Net | Small U-Net: quick enough to run on every frame. |
| No labels for the raw data? | Label by hand, or train elsewhere | Train on BUSI (expert masks) + synthetic pictures; use the raw data to test. |
| Deployment? | Holoscan now, or a like-for-like runtime | Own small runtime with the same operator shape; Holoscan file ready for Linux. |

The working method each time: **measure → find the weakest point → change one thing → measure again.**

## 6. Architecture

### While running (every frame)

```mermaid
flowchart LR
    subgraph Input
        Z[(Zenodo raw recordings)] --> CV[convert: start time per angle]
        S[(Simulator)] --> N[(.npz file)]
        CV --> N
    end
    N --> SRC[RFSource<br/>plays frames like a scanner]
    SRC -- "RF: angles × 128 × samples" --> BF[BeamformOp<br/>IQ + delay-and-sum + log compress]
    BF -- "picture 256 × 128" --> MO[MotionOp<br/>optical flow]
    MO -- "picture + movement" --> EN[EnhanceOp<br/>median + bilateral]
    EN -- "clean picture" --> AI[InferOp<br/>TinyUNet]
    AI -- "lump probability" --> SINK[CollectSink<br/>pictures and video]
```

Each box is an **operator** running in its own thread (a separate worker inside the program, so
the boxes work at the same time), joined by small queues. While the AI works on frame 5, the
beamformer is already on frame 7.

### Before running (training the AI, done once)

```mermaid
flowchart LR
    B[(BUSI images + expert masks)] --> SPLIT{split}
    SPLIT --> TR[train 70%]
    SPLIT --> VA[validation 15%]
    SPLIT --> TE[test 15%]
    SY[synthetic speckle pictures] --> LOOP
    TR --> LOOP[training loop]
    VA --> LOOP
    LOOP --> CK[(models/tinyunet.pt<br/>best validation epoch)]
    CK --> SCORE[final score]
    TE --> SCORE
```

## 7. Methodology

### 7.1 Image formation

```mermaid
flowchart TD
    A[raw samples from 128 elements] --> B[IQ demodulation: remove the 7.8 MHz wiggle]
    B --> C[for each pixel: look up each element's arrival time]
    C --> D[pick and interpolate that sample, fix its phase]
    D --> E[weight by apodisation and sum over elements]
    E --> F[average over steering angles]
    F --> G[envelope = size of the complex number]
    G --> T[TGC: boost deep echoes, real data only]
    T --> H[log compress to 60 dB → grey picture 0..1]
```

The arrival times never change between frames, so they are computed once (the look-up table).

### 7.2 Timing the real recordings

The scanner starts its clock before a tilted wave reaches the middle of the probe, by a different
amount for every angle. The header stores a firing delay per element, counted over the whole
256-element probe (only the middle 128 are recorded). The beamformer counts time from the middle,
so each angle gets its own start time (**t0**), worked out from its delays
(`scripts/convert_zenodo_mat.py`).

For a header without delays, the converter falls back to **autofocus**
(`src/beamforming/autofocus.py`). Do not trust it on these recordings: it assumes the delays are
counted over the recorded elements only, and it gave smeared pictures.

The real material also absorbs sound, so deep echoes are weak. The beamformer boosts them by depth
(**TGC**): 0.5 dB per cm per MHz, down and back up.

### 7.3 Enhancement

Median filter (removes specks) → bilateral filter (smooths while keeping edges). Judged by CNR and
gCNR between the inside of a lump and the ring around it.

### 7.4 AI

* Network: U-Net with three shrink and three grow levels, about 482,000 weights.
* Loss: binary cross-entropy (per pixel) + Dice loss (overlap).
* Each epoch mixes real BUSI images with synthetic pictures, with flips, zooms, crops and
  brightness changes.
* The best epoch is chosen on **validation** images; the **test** images are scored once, at the end.
* `--classify` adds a second small output that says benign, malignant or normal
  (`models/tinyunet_busi.pt`). The live pipeline uses `models/tinyunet.pt`, which only marks lumps.
* `--arch transformer` builds a second design (TinySegFormer) to compare with the U-Net.

### 7.5 Movement

Optical flow compares each picture with the previous one and reports the middle movement in
millimetres (`src/motion/flow.py`). `--no-motion` switches it off.

## 8. Modules

| Folder / file | What it does |
|---|---|
| `src/config.py` | Physical constants of the probe and scanner |
| `src/io/` | Open the raw `.mat` recordings and their headers |
| `src/beamforming/` | Element positions, pixel grid, simple DAS, fast GPU DAS, start-time guessing |
| `src/motion/` | Movement between pictures (optical flow) |
| `src/signal/` | Envelope and log compression |
| `src/enhancement/` | Median, Wiener, bilateral, CLAHE |
| `src/ai/` | Network, data loading, training, using the trained model |
| `src/pipeline/` | Operators, the streaming runtime, the Holoscan version |
| `src/simulation/` | Makes fake recordings and fake speckle pictures with known answers |
| `src/metrics.py`, `src/visualization.py` | Scores, timing, figures and video |
| `scripts/` | The commands you run |
| `tests/` | Automatic checks |
| `notebooks/` | Your exploration work |
| `data/raw/` | Downloaded datasets (never changed, not in Git) |
| `data/processed/` | Files made from them |
| `models/` | Trained weights |
| `docs/results/` | Measurements: `simulated/` and `real/` |

## 9. How to run it

All commands are for PowerShell, from the project folder.

First download two datasets (both are already in place on this PC):

* **BUSI** (Al-Dhabyani et al., 2020): real breast ultrasound pictures with lumps outlined by
  experts, used to train the AI. Put its `benign`, `malignant` and `normal` folders in
  `data/raw/busi/`.
* **Zenodo 7986407** (<https://zenodo.org/records/7986407>, a free research-data site): raw
  recordings of test blocks, used to test the pipeline. Put `CIRS073_RUMC` (the block with fake
  lumps, the "lesion phantom") and `CIRS040GSE` (the "wire phantom", which also has a round cyst)
  in `data/raw/zenodo_7986407/`.

Set up once:

```powershell
py -3.11 -m venv .venv-gpu
```

```powershell
.\.venv-gpu\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

```powershell
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements.txt onnx onnxscript onnxruntime ipykernel
```

Check everything works:

```powershell
.\.venv-gpu\Scripts\python.exe -m pytest -q tests
```

Make the simulated recordings (only needed once):

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.simulate_dataset
```

Convert the real recordings (the lesion phantom, then the wire phantom):

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.convert_zenodo_mat --glob "data/raw/zenodo_7986407/CIRS073_RUMC/**/USDATA_*.mat" --header data/raw/zenodo_7986407/CIRS073_RUMC/USHEADER_20210624112712S.mat --n-angles 11 --max-files 60 --out data/processed/zenodo.npz
```

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.convert_zenodo_mat --glob "data/raw/zenodo_7986407/CIRS040GSE/low_attenuation/USDATA_*.mat" --header data/raw/zenodo_7986407/CIRS040GSE/USHEADER_20220330104510.mat --n-angles 75 --max-files 4 --z-lim 0.005 0.045 --out data/processed/zenodo_wires.npz
```

And the second test block, used only for testing the AI (two commands):

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.convert_zenodo_mat --glob "data/raw/zenodo_7986407/CIRS040GSE/low_attenuation/USDATA_*.mat" --header data/raw/zenodo_7986407/CIRS040GSE/USHEADER_20220330104510.mat --n-angles 11 --max-files 30 --out data/processed/zenodo_cirs040_low.npz
```

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.convert_zenodo_mat --glob "data/raw/zenodo_7986407/CIRS040GSE/high_attenuation/USDATA_*.mat" --header data/raw/zenodo_7986407/CIRS040GSE/USHEADER_20220330105548.mat --n-angles 11 --max-files 30 --out data/processed/zenodo_cirs040_high.npz
```

Train the AI (about 17 minutes on the RTX 5050). This replaces `models/tinyunet.pt`:

```powershell
.\.venv-gpu\Scripts\python.exe -m src.ai.train --data all --epochs 60 --workers 6
```

Then continue training with a mix of the plain fake pictures and ones that look more like our
recordings (about 5 minutes). Skipping this step gives a model that misses most lumps on the real
breast phantom:

```powershell
.\.venv-gpu\Scripts\python.exe -m src.ai.train --data all --init models/tinyunet.pt --style mix --lr 1e-3 --epochs 25 --workers 4
```

Run the live pipeline on the real recordings (writes the video, a figure and timings):

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.run_pipeline --data data/processed/zenodo.npz --frames 60 --out docs/results/real
```

Measure quality and speed:

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.evaluate_real
```

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.evaluate_unseen
```

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.evaluate_quality
```

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.evaluate_ai
```

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.benchmark
```

One command for the speed test, the classification training and the model comparison (writes
`docs/results/local_run/summary.md`):

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.run_local_suite --workers 6
```

Save the model in the ONNX format (optional):

```powershell
.\.venv-gpu\Scripts\python.exe -m scripts.export_onnx
```

## 10. Results

Measured on the RTX 5050 laptop. Pictures are 256 × 128 pixels.

### Speed

Real recordings, 11 angles:

| How it was run | Time from recording to result | Pictures per second |
|---|---|---|
| Fed at a live rate of 30 per second, movement tracking on | 62 ms (95 of 100 within 64 ms) | 29.4 |
| Fed at a live rate of 30 per second, `--no-motion` | 29 ms (95 of 100 within 31 ms) | 29.5 |
| Fed as fast as possible, movement tracking on | 162 ms (pictures wait in line) | 37 |

So it keeps up with a 30-per-second scanner. Feeding it faster than it can work only makes a queue.
Movement tracking runs on the CPU and about doubles the delay at a live rate. Each row is one run of
60 pictures.

Simulated recordings, fewer angles (one picture at a time, without movement tracking, which adds
about 10 ms):

| Angles | Time per picture | Contrast of the cyst (CNR) after cleaning |
|---|---|---|
| 1 | 7.5 ms | 3.5 |
| 3 | 13 ms | 4.2 |
| 5 | 16 ms | 4.2 |

Three angles give almost all the quality of five.

Stage by stage: beamforming 3 ms (1 angle), 10 ms (5), 24 ms (11); cleaning 1 ms; AI 3.5 ms.
The fast beamformer is about 135 times quicker than the simple NumPy one at 5 angles (a rough
comparison: the fast one also uses IQ). Full numbers:
[`benchmark.json`](results/simulated/benchmark.json).

### Movement

On simulated data, where the tissue moves a known 0.150 mm sideways per picture, the tracker reads
0.149 mm. On real recordings there is no known answer, so it is **not checked** there.

### Picture quality

Contrast of the round cyst in the real wire phantom (higher is better):

| Angles | CNR before cleaning | CNR after | gCNR after (0 to 1) |
|---|---|---|---|
| 1 | 2.8 | 5.9 | 1.00 |
| 5 | 2.7 | 6.2 | 1.00 |
| 11 | 3.2 | 6.9 | 1.00 |
| 75 | 3.9 | 6.0 | 1.00 |

This is one recording with the cyst's position picked by eye, so read it as "cleaning clearly
helps", not as a fine ranking of angle counts.

Cleaning filters, simulated data (CNR of three lumps: cyst / darker / brighter):

| Filter | CNR |
|---|---|
| none | 2.2 / 1.4 / 1.0 |
| median | 3.5 / 2.5 / 1.9 |
| Wiener | 3.7 / 3.1 / 2.4 |
| bilateral | 2.9 / 1.9 / 1.4 |
| **median + bilateral** (used) | **4.2 / 3.4 / 2.7** |
| median + bilateral + CLAHE | 3.2 / 3.1 / 2.6 |

### AI

| Tested on | Result |
|---|---|
| 117 real breast images (BUSI) never used in training | Dice **0.56** (0.63 on the 99 with a lump) |
| Simulated recordings | Dice 0.95, about 3 marks per picture for 3 real lumps (0.78 if the cleaning step is skipped, so keep it on) |
| Real breast phantom | Finds **24 of 40** lumps (below) |
| Second test block, not used in designing the pictures | Few false alarms, misses most faint targets (below) |

**On the real phantom**, marks are judged by *where* they are, against outlines drawn by eye on 40
pictures (6 more had no lump clear enough to outline). The outlines were drawn by an AI assistant,
not an expert: [`real_outlines.json`](../scripts/real_outlines.json).

| | First model | **Now** (half old, half new fake pictures) | New fake pictures only |
|---|---|---|---|
| Lumps found (of 40) | 4 | **24** | 34 |
| Overlap with the outline (Dice) | 0.07 | **0.47** | 0.65 |
| False marks per picture | 0.80 | **0.22** | 0.39 |
| Lump-free pictures left clean (of 14) | 13 | **11** | 6 |
| BUSI Dice (all / with lump) | 0.58 / 0.61 | **0.56 / 0.63** | 0.56 / 0.63 |
| Simulated recordings Dice | 0.97 | **0.95** | 0.96 |

"Now" is the model in use. The model trained on the new pictures only finds more lumps here and was
used for a short while, until the second block below showed how many false alarms it raises.

**Read these scores as optimistic.** The new fake training pictures were designed after looking at
these recordings, and the choice between the models was made on test results.

![what the AI marks (red) against the outlines drawn by eye (yellow)](results/real/lesion_examples.png)

The network has about 482,000 weights (chosen over a 121,000 one on validation images).

#### The check on a block it was not designed around

The dataset has a second test block (CIRS040GSE: round targets in even grey material). It played no
part in designing the practice pictures. All 40 recordings were outlined before any model saw them
([`phantom040_outlines.json`](../scripts/phantom040_outlines.json)).

| Second test block | First model | **Now** | New fake pictures only |
|---|---|---|---|
| Dark holes found (of 38) | 26 | **25** | 27 |
| Faint shaded discs found (of 69) | 45 | **23** | 27 |
| False marks per picture | 0.20 | **0.12** | 0.80 |
| Pictures with a false mark (of 40) | 7 | **5** | 23 |

**Why the half-and-half model is in use.** With the new pictures only, the gain on the breast block
did not carry over: false alarms in more than half of these pictures. The half-and-half model raises
the fewest on this block. **Its price:** it finds about half as many faint discs as the first model.
Each model does best on pictures that look like its practice pictures: the first practised on even
grey with ovals, which is what this block looks like. Because the model was chosen with these results
in view, this block is no longer an untouched test.

![marks (red) against outlines (yellow) on the second block](results/real/unseen_examples.png)

### Benign, malignant or normal

A second model (`models/tinyunet_busi.pt`, 30 training rounds) also names the type: **benign** (not
cancer), **malignant** (cancer) or **normal**. On the same 117 unseen BUSI images it was right 77
times in 100 (balanced accuracy 0.78), and its lump outlines scored Dice 0.60.

| Truly ↓ / it said → | benign | malignant | normal |
|---|---|---|---|
| benign (69 images) | 54 | 11 | 4 |
| malignant (30 images) | 7 | 20 | 3 |
| normal (18 images) | 0 | 2 | 16 |

**10 of the 30 cancers were called benign or normal.** That is far too many for any real use. Its
training was also jumpy: the score on made-up pictures collapsed in several rounds before
recovering. It was not scored on the phantom recordings. The live pipeline does not use it unless
you add `--ckpt models/tinyunet_busi.pt`.

### U-Net against transformer

Both were trained the same way on made-up pictures only:

| Design | Weights | Dice, made-up pictures | Dice, simulated recordings | Time per picture |
|---|---|---|---|---|
| U-Net (`tinyunet_synthetic.pt`) | 121,000 | 0.975 | 0.959 | 2.4 ms |
| Transformer (`tinysegformer.pt`) | 189,000 | 0.968 | 0.957 | 3.1 ms |

Practically equal, and the U-Net is smaller and faster. This says nothing about real pictures.

## 11. Limits and what is left

**Most important:** the AI's marks on real recordings still cannot be trusted. It misses many lumps,
especially faint ones, and still raises some false alarms. Both recordings are of test blocks, not
people, and the outlines are not an expert's. Real progress needs many labelled recordings of
different objects, some kept purely for testing.

Other limits:

* The benign / malignant / normal answer missed 10 of 30 cancers in testing.
* The real recordings have no expert masks, so they cannot be scored properly.
* BUSI has no patient IDs, so its test score may be a little too high.
* The depth boost (TGC) is one fixed number, not measured for this material. It also raises noise
  in the deepest part of the picture.
* A small delay from the pulse and the probe's lens is not corrected, so depths may be off by a
  few tenths of a millimetre.
* Pictures of 512 × 256 pixels with 5 or more angles need more memory for the stored delays than
  the program allows itself, so it recomputes them every time and is slow (144 ms).
* The Holoscan version has **never been run**: it needs Linux.
* MATLAB, GPU Coder and Analog Devices hardware were not used, so there is no live signal from an ADC.
* The autofocus that guesses a recording's start time does not work on these recordings. It is only
  used when a header has no firing delays.
* Known small issues, not fixed: the smallest group of elements is twice as wide as its setting
  says; very shallow pixels are slightly dim; one unused setting in the AI detector.
