# Phase log

What was wrong at each step, what was done, and how. Words are explained in [CONCEPTS.md](CONCEPTS.md).

## Phase 1: taking stock

**Problem.** The work had stopped part-way, and it was unclear where.

**Found.**

| Challenge step | State when picked up |
|---|---|
| 1. Picture from raw recordings | Worked on simulated data only; your 14 GB of real recordings had never been through it |
| 2. Enhancement | Done, measured on simulated data only |
| 3. AI detection | A working model trained on synthetic pictures (in Git). Your later training on real images had failed |
| 4. CUDA code | PyTorch used in place of MATLAB GPU Coder (no MATLAB on this PC) |
| 5. Holoscan | Written, never run |
| 6. Evaluation | Numbers from a CPU, then partly from a GTX 1650 using the failed model |

The failed model: its training loss was `NaN` ("not a number": the maths blew up) after one epoch.
Its scores (0.15 on real, 0.38 on synthetic) are what you get by answering "no lump" every time.
The likely cause is the GTX 1650, which is known to produce `NaN` with 16-bit training. Not proven.

## Phase 2: tidying the folders

**Problem.** Two datasets at the top level with doubled folder names, a loose `test.ipynb`, an empty
folder, simulated and real results mixed, and paths pointing at `D:\` on another PC.

**Solved.**

| Before | After |
|---|---|
| `7986407/X/X/` | `data/raw/zenodo_7986407/X/` |
| `Dataset_BUSI_with_GT/` | `data/raw/busi/` |
| `data/sim_sequence.npz` | `data/processed/sim_sequence.npz` |
| `test.ipynb` | `notebooks/02_first_beamforming.ipynb` |
| `docs/results/*` | `docs/results/simulated/` |

**How.** Folders were moved, not copied; file counts before and after match (272 recordings, 1578
images). Scripts and notebooks were updated to the new paths. Your uncommitted results and model
were copied to `data/previous_run/` first. The code folders under `src/` were already grouped by
stage and were left alone.

## Phase 3: setting up the GPU

**Problem.** The two Python environments in the folder pointed at another computer's Python, and
nothing installed here could use the GPU.

**Solved.** A new environment, `.venv-gpu`, with PyTorch built for CUDA 12.8. It sees the RTX 5050
and all the tests run.

**How.** `python -m venv`, then PyTorch from its CUDA download page, then `requirements.txt`. The two
old folders (`.venv`, `venv`) were left in place.

## Phase 4: the real recordings

**Problem 1: the pictures were smeared.** The converter assumed every tilted wave started at the
same moment. It does not: the header stores a firing delay for every element, counted over the whole
256-element probe (the recordings use its middle 128). At the widest tilt the wave reaches the
middle 4.5 millionths of a second late, which is about 3.4 mm of depth.

**Solved.** Each angle is shifted by its own delay. How well the 11 angles agree (1 = perfectly)
went from 0.09, no better than unrelated pictures, to 0.29, and a lump that had been smeared away
appeared.

**A dead end.** A score of my own suggested a further correction, and even a different speed of
sound. The wire phantom showed the score was wrong: the header's values give a round cyst and even
speckle, the "better" values give streaks. Nothing extra was applied. Lesson: look at the picture.

**Problem 2: the pictures faded to black with depth**, and the AI marked most of each picture as
"lump". Tissue absorbs sound, and the pipeline had no TGC.

**Solved.** A depth boost in the beamformer (0.5 dB per cm per MHz), switched on for real data only.
The cyst and speckle are now even from top to bottom.

**Also fixed on the way**, found while adding comments to the code:

| Problem | Fix |
|---|---|
| One failing station froze the whole pipeline | The error is now passed on and reported |
| A dropped frame crashed the one-at-a-time mode | It is now skipped |
| The frame-rate limiter ran slower than asked | It now keeps to the requested rhythm |
| The probe frequency stored with the data was ignored | It is now used |
| Two calculations broke on a completely flat picture | Both handle it |
| A broken (`NaN`) training run could overwrite a good model | Training now stops with a message |
| Asking for one steering angle picked the most tilted one | It now takes the straight-ahead one |

## Phase 5: making the code and project readable

**Problem.** You could not tell from the code what each part was for, and had no way into the words.

**Solved.** Plain-words comments through all the Python files, a from-zero [concept guide](CONCEPTS.md),
the [project guide](PROJECT_GUIDE.md), and a [page explaining your notebooks](../notebooks/README.md).

**How.** After commenting, an automatic comparison of every Python file confirmed that only comments
had changed. A second, independent read of the documents "as a beginner" found eight problems, among
them a wrong probe size and missing download instructions; they were fixed.

## Phase 6: training the AI on the GPU

**Problem.** There was no good model: your training on real images had produced `NaN`, and the
saved model had only ever seen simulated pictures. On your real recordings it "found" a lump in
every picture, including the ones with none.

**Solved, partly.** A model trained on BUSI + synthetic pictures, scoring Dice 0.58 on 117 real
breast images it never saw. On your phantom recordings it is still **poor**.

**How.** The images were split into train, validation and test groups. A small network was trained
first; then a wider one with random zooming added, kept because it scored a little higher on
validation (0.603 against 0.583). That margin is small.

**A trap worth remembering.** With the wider network, "pictures with a detection" on the phantom
jumped from 6 to 27 of 46. It looked like a big win. Drawing the marks on the pictures showed most
were in the wrong place. A count is not accuracy: always look at where the marks are.

## Phase 7: making it fast enough

**Problem.** With your 11-angle recordings the pipeline managed about 10 pictures per second.

**Solved.** 36 per second, and 30 ms from recording to result when fed at 30 per second.

**How.** Timing each step inside the beamformer showed that one step, fetching the right echo
sample for every pixel (a "gather"), took almost all the time. Fetching the two neighbouring
samples one at a time instead of as a pair was about 18 times faster in PyTorch. Beamforming with
5 angles went from 43.7 ms to 10.2 ms. The pictures are the same to 7 decimal places, checked on
simulated and real data, on GPU and CPU.

## Phase 8: final checks

**Checked.** All 20 automatic tests pass, every link in these documents leads to a file, and the
exported ONNX model gives the same answers as the trained one. A separate code review found no
faults in the main changes; the small ones it found were fixed.

**Not checked.** The Holoscan version (needs Linux). Where the AI marks on the real phantom was
judged by eye on one picture per recording, not measured.

**Where things stand** is in [sections 10 and 11 of the guide](PROJECT_GUIDE.md#10-results).

## Phase 9: combining with the work already on GitHub

**Problem.** Six commits from a cloud session were already on the GitHub branch. GitHub was not
checked before the work above started, so they were missed, and phases 1–8 were done without them.
They add movement tracking, a second AI design (a transformer), a benign / malignant / normal
output, an autofocus for the recording start time, and a [handover note](HANDOVER.md). The two sets
of work clashed in 19 files.

**Solved.** Both are now one. Nothing on GitHub was overwritten.

**The one real disagreement: when did each recording start?** Both answers were tried on the same
real recordings. The score is how clearly the round cyst stands out (higher is better):

| Method | 11 angles | 75 angles |
|---|---|---|
| Firing delays from the header | **3.19** | **3.88** |
| Autofocus, as written | 0.18 | 0.36 |
| Autofocus, with the tilt direction corrected | 0.18 | 0.04 |

The pictures agree: the header gives a clean round cyst, the autofocus gives smears. The autofocus
assumes the firing delays are counted over the recorded elements only; this scanner counts them over
the whole probe, so no value it can try is right for every tilt. The header method is used, and the
autofocus only when a header has no delays.

**Also changed while combining.** Each angle now carries its own start time, where the recordings
used to be shifted beforehand (the picture is the same). The one-command script pointed at the old
folders and forced the autofocus; both fixed.

**A cost worth knowing.** Movement tracking runs on the CPU. Fed at a live rate, each picture is now
ready after 62 ms; without it, 29 ms.

**The GPU work the handover note left.** Run with one command (`scripts.run_local_suite`, all 8
steps passed):

* A model that names benign / malignant / normal was trained on BUSI. On 117 unseen images it was
  right 77 times in 100, but **missed 10 of 30 cancers**.
* The U-Net and the transformer were compared: practically equal on simulated pictures.

**Checked.** All 25 automatic tests pass and every link in the documents leads to a file. **Not
checked:** Holoscan, movement tracking on real recordings, and the classifier on anything but BUSI.

## Phase 10: making the AI look in the right place

**Problem.** On your real recordings the AI marked the wrong places. The count used so far ("something
reported in 27 of 46 lump pictures") hid how bad it was: judged by *where* it pointed, it found
**4 of 40** lumps.

**Solved, partly.** It now finds **34 of 40**, with outlines that overlap much better (Dice 0.07 →
0.65). It also raises an alarm on 8 of 14 pictures that have no lump (before: 1).

**How.**

1. *A fair score first.* Each lump was outlined by eye, picture by picture, because the probe moved.
   A mark now counts only if it sits on the lump.
2. *Why it failed.* It had learned from fake pictures of plain speckle with ovals. Yours have a bright
   skin line, sideways layers, and small lumps near the top.
3. *Better fake pictures.* A second generator (`layered_phantom`) draws those features. Training
   continued on it, mixed half and half with real breast images (BUSI) so that skill was kept. About
   5 minutes on your GPU.
4. *Two versions compared.* The one trained only on the new fake pictures finds more lumps (34 against
   24) and raises more false alarms (8 lump-free pictures against 3). The first was put in use at
   this stage; phase 11 explains why that changed.

**A warning about these numbers.** The fake pictures were designed after looking at your recordings,
and the version was picked using them. So the scores are optimistic.

**Checked.** All 27 automatic tests pass. **Not checked:** any other test object, or outlines from an
expert.

## Phase 11: the test on a block it had never been near

**Problem.** Phase 10's scores were measured on the same block the practice pictures were copied
from. That cannot show whether the AI had learned to find lumps, or only to find *those* lumps.

**Found.** It had partly only learned those. On the dataset's second test block, the new model put a
false mark in **23 of 40** pictures (the previous model: 7) and found 27 of 69 faint discs (previous:
45). On dark holes the two are level.

**How.** The 40 recordings were converted, and every round target was outlined **before** any model
was run on them. Then the previous model, the new one and the half-and-half one were scored
(`scripts.evaluate_unseen`). The table is in [section 10 of the guide](PROJECT_GUIDE.md#10-results).

**The lesson.** A test is only honest if the model had no way to prepare for it. Always keep some
data aside that plays no part in any decision.

**Decided.** The half-and-half model is now the default. It raises the fewest false alarms on both
blocks: 3 of 14 lump-free breast pictures and 5 of 40 pictures of the second block. The price: 24 of
40 breast lumps instead of 34, and 23 of 69 faint discs against the first model's 45.

**Checked.** All 28 automatic tests pass.
