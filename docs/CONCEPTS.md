# Concepts from zero

This page assumes you know nothing about ultrasound, signals or AI. Read it in order: each part
uses only words explained earlier. Every part ends with **Search:** phrases you can look up, and
**Code:** the file where that idea lives.

Companion pages: [PROJECT_GUIDE.md](PROJECT_GUIDE.md) (why and how it is built) and
[PHASE_LOG.md](PHASE_LOG.md) (what was done, step by step).

---

## 1. The big picture

A bat finds an insect in the dark by shouting and listening for the echo. The later the echo
returns, the further away the insect is. An ultrasound scanner does the same thing inside the
body, thousands of times a second, with 128 tiny "ears" side by side.

```mermaid
flowchart LR
    A[Send a sound ping] --> B[Record the echoes<br/>RF data]
    B --> C[Work out where each echo<br/>came from: beamforming]
    C --> D[Clean the picture:<br/>enhancement]
    D --> E[AI marks a suspected lump:<br/>segmentation]
    E --> F[Show it on screen]
```

"Real-time" means all of this finishes before the next picture is due, so the doctor sees a live
view and not a slideshow.

## 2. Sound and ultrasound

| Term | Plain meaning |
|---|---|
| **Sound wave** | A pressure wiggle travelling through a material. |
| **Frequency** | Wiggles per second, in hertz (Hz). 1 MHz = one million per second. |
| **Ultrasound** | Sound too high to hear (above 20 kHz). This project uses 7.8 MHz. |
| **Speed of sound** | About **1540 m/s** in soft tissue. Written `c` in the code. |
| **Wavelength** | Length of one wiggle: `c / frequency` = 1540 / 7,800,000 ≈ **0.2 mm**. It limits how fine a detail can be seen. |
| **Echo / reflection** | Part of the wave bounces back wherever the material changes. |
| **Attenuation** | The wave gets weaker the deeper it goes. |
| **Echogenicity** | How strongly something echoes. **Anechoic** = no echo (black, e.g. a fluid cyst). **Hypoechoic** = weak (dark grey). **Hyperechoic** = strong (bright). |
| **Phantom** | A block of material made to behave like tissue, with objects at known places. Used to test scanners without patients. |

**The one formula to remember:** an echo travels down and back, so
`depth = speed × time / 2`. An echo arriving after 39 µs came from 30 mm deep.

**Search:** "ultrasound physics basics", "acoustic impedance", "pulse-echo principle".

## 3. The probe

| Term | Plain meaning |
|---|---|
| **Transducer / probe** | The hand-held part. It turns electricity into sound and back. |
| **Element** | One tiny speaker-and-microphone inside the probe. The real probe has 256 in a straight line; the recordings use the middle **128**, and so does this project. |
| **Pitch** | Distance between neighbouring elements: **0.195 mm**, so those 128 span about 25 mm (the whole probe about 50 mm). |
| **Channel** | The recording from one element. |
| **Plane wave** | All elements fire so that one flat wavefront moves down and lights up the whole area at once. Very fast, but each picture is blurry. |
| **Steering angle** | Fire the elements one slightly after another and the flat wave tilts. We have **75 angles from −16° to +16°**. |
| **Compounding** | Make one picture per angle and average them. Sharper and less noisy, but costs more time. This speed-versus-quality trade is central to the project. |

```
 elements:  o o o o o o o o o o            o o o o o o o o o o
            ----------------- wave                        ____----- tilted wave
                    |                              ____---
                    v   (0 degrees)        ____----          (steered)
```

**Search:** "linear array transducer", "plane wave ultrasound imaging", "coherent plane wave compounding Montaldo 2009".

**Code:** `src/config.py` (all the numbers), `src/beamforming/geometry.py` (where the elements are).

## 4. From sound to numbers

| Term | Plain meaning |
|---|---|
| **ADC** (analog-to-digital converter) | The chip that measures a voltage many times per second and writes down numbers. The challenge suggests Analog Devices hardware for this. |
| **Sample** | One of those numbers. |
| **Sampling frequency** (`fs`) | Samples per second: **31.25 MHz**, about 4 samples per wiggle. |
| **RF data** ("radio frequency") | The raw, unprocessed echo recordings. It looks like noise; it is not a picture yet. |
| **int16** | A whole number stored in 16 bits (−32768 to 32767). |

One of your recordings has the **shape** `(75, 1, 128, 2944)`:

| 75 | 1 | 128 | 2944 |
|---|---|---|---|
| angles fired | (unused) | elements listening | samples per element |

2944 samples ÷ 31.25 MHz = 94 µs of listening, which reaches about 72 mm deep.
One recording is 75 × 128 × 2944 × 2 bytes ≈ **57 MB**.
One recording makes one picture; either one is called a **frame**.

**Search:** "sampling theorem Nyquist", "analog to digital converter", "numpy array shape".

**Code:** `src/io/loader.py` (opens the files), notebook `notebooks/01_explore_dataset.ipynb`.

## 5. Making a picture: beamforming

The picture is a **grid** of points called **pixels** (ours: 256 rows deep × 128 columns wide).
For each pixel we ask: *if something were here, when would each element hear its echo?*

Worked example, pixel 30 mm straight below the middle of the probe, wave fired straight down:

| Element | Path (down + back) | Arrives after | Sample number |
|---|---|---|---|
| middle | 30.0 + 30.0 mm | 39.0 µs | ≈ 1218 |
| 6 mm to the side | 30.0 + 30.6 mm | 39.3 µs | ≈ 1230 |

Pick that sample from every element (the fast code only from those near the pixel, see f-number)
and **add them up**. If something really is at that pixel, all
the picked values line up and the sum is large. If nothing is there, they cancel out. This is
**delay-and-sum (DAS) beamforming**, the heart of the project.

| Term | Plain meaning |
|---|---|
| **Delay** | The arrival time worked out above. |
| **Apodisation** | Trusting some elements more than others when adding, to reduce false echoes. The fast code trusts those straight above the pixel most; the slow code trusts the probe's middle most. |
| **f-number** | `depth / width of elements used`. We use 1.5: shallow pixels use few elements, deep pixels use more. |
| **Interpolation** | The arrival time usually falls between two samples, so we blend them. |
| **LUT** (look-up table) | Delays depend only on geometry, not on the patient, so we compute them once and reuse them for every frame. |
| **t0** | The moment a recording started, counted from when the wave crossed the middle of the probe. Different for every tilt. Get it wrong and the picture smears. |
| **Autofocus** | Guessing t0 by trying many values and keeping the one where pictures from different tilts agree best. It worked on simulated data and failed on our real recordings, so the values stored in the header are used. |
| **IQ demodulation** | A trick that strips off the fast 7.8 MHz wiggle and keeps only the slowly changing strength and timing. It lets us use a coarser grid, so it is much cheaper. Each value is then a pair of numbers (a **complex number**): the pair's size is the echo strength, its angle (the **phase**) is the timing within a wiggle. Before adding elements the right phase is put back, so true echoes line up. |

**Search:** "delay and sum beamforming explained", "receive apodization f-number", "IQ demodulation".

**Code:** `src/beamforming/delay_and_sum.py` (slow, easy to read, **start here**), then
`src/beamforming/torch_das.py` (the fast GPU version of the same idea).

## 6. Turning beamformed numbers into grey levels

| Term | Plain meaning |
|---|---|
| **Envelope** | The strength of the echo, ignoring the wiggle: the outline drawn over the peaks. |
| **Hilbert transform** | A maths tool that computes that outline, used by the slow code. The live pipeline just takes the size of the complex number. |
| **Decibel (dB)** | A ratio on a logarithmic scale: −20 dB is one tenth, −60 dB is one thousandth. |
| **Log compression** | Echoes differ by a factor of thousands. Taking the logarithm lets faint and strong both be visible. |
| **Dynamic range** | How wide a span of echo strengths is shown: we keep 60 dB. |
| **B-mode** | "Brightness mode": the familiar grey ultrasound picture. |
| **TGC** (time-gain compensation) | Turning up the volume for deep echoes to undo attenuation. The pipeline applies it to the real recordings; simulated data has no attenuation, so none is applied there. |

**Search:** "B-mode image formation", "envelope detection Hilbert", "log compression ultrasound".

**Code:** `src/signal/envelope.py` and `src/signal/torch_ops.py`.

## 7. Cleaning the picture: enhancement

**Speckle** is the grainy texture of ultrasound. It is not random electrical noise: it comes from
echoes of countless tiny objects interfering with each other. It hides faint lumps.

| Filter | What it does to each pixel | MATLAB name in the brief |
|---|---|---|
| **Median** | Takes the middle value of its 3×3 neighbourhood: removes specks, keeps edges. | `medfilt2` |
| **Wiener** | Smooths a lot where the area is flat, little where it changes. | `wiener2` |
| **Bilateral** | Averages neighbours that are close **and** similar in brightness, so edges survive. | `imbilatfilt` |
| **CLAHE** | Boosts contrast separately in small tiles. | `adapthisteq` |

How do we know it helped? Compare a region **inside** a lump with the ring **around** it:

| Metric | Meaning | Better |
|---|---|---|
| **CNR** (contrast-to-noise ratio) | Difference in average brightness divided by how much the brightness jitters. | higher |
| **gCNR** | How little the two sets of brightness values overlap, from 0 to 1. | closer to 1 |

**Search:** "speckle noise ultrasound", "median vs wiener vs bilateral filter", "generalized contrast-to-noise ratio".

**Code:** `src/enhancement/filters.py`, `src/metrics.py`.

### Following movement between pictures

The hand holding the probe moves, and so does the body. Because the speckle grain moves along with
the tissue, we can measure that movement by finding where each small patch of one picture went in
the next one.

| Term | Plain meaning |
|---|---|
| **Motion estimation** | Working out how far things moved from one picture to the next. |
| **Optical flow** | A method that gives a small arrow (direction and distance) for every pixel. |
| **Speckle tracking** | Optical flow that follows the ultrasound grain. |
| **Lateral / axial** | Sideways / in depth. |
| **Median** | The middle value. The middle arrow is the overall movement, and a few wild arrows do not disturb it. |

**Search:** "optical flow Farneback", "ultrasound speckle tracking".

**Code:** `src/motion/flow.py`.

## 8. Teaching a computer to find lumps: AI

| Term | Plain meaning |
|---|---|
| **Model / neural network** | A function with many adjustable numbers (**weights** or **parameters**). |
| **CNN** (convolutional neural network) | A network that slides small windows over an image looking for patterns. |
| **Classification / detection / segmentation** | "Is there a lump?" / "Draw a box round it." / "Mark every pixel of it." We do segmentation. |
| **U-Net** | A CNN shaped like a U: it shrinks the image to understand the context, then grows it back to mark exact pixels. Ours is small (**TinyUNet**, about 482,000 weights). |
| **Mask** | The answer sheet: a black image with the lump painted white, drawn by an expert. |
| **Training** | Show an image, compare the model's guess with the mask, nudge the weights. Repeat thousands of times. |
| **Loss** | One number saying how wrong the guess was. Training lowers it. |
| **Batch / epoch** | A handful of images processed together / one pass through the training images. |
| **Learning rate** | How big each nudge is. |
| **Inference** | Using the trained model on a new image. |
| **Checkpoint** | The saved weights (`models/tinyunet.pt`). |
| **Training / validation / test set** | Images to learn from / images to choose the best version with / images looked at once at the end for an honest score. |
| **Overfitting** | Memorising the training images instead of learning the idea. |
| **Augmentation** | Flipping, zooming and brightening training images to create variety. |
| **Domain gap** | A model trained on one kind of picture doing badly on another kind. |
| **Domain randomisation** | Training on wildly varied fake pictures so real ones look like just another variation. |
| **Synthetic data / simulation** | Pictures made by a program, so the correct answer is known exactly. |
| **Dice score** | `2 × overlap / (size of guess + size of truth)`. 1 = perfect, 0 = no overlap. **IoU** is a stricter cousin: overlap ÷ total area covered. |
| **Sensitivity and false alarms** | Sensitivity: of the lumps that are there, how many are found. False alarm: a mark where there is nothing. Making a model catch more often makes it cry wolf more, so report both. |
| **Held-out test / generalisation** | Data that played no part in building or choosing the model. Doing well on it means the model *generalises*: it learned the idea, not just the examples. |
| **Ground truth** | The answer you score against. It is only as good as whoever drew it: ours, on the real recordings, was outlined by eye. |

| **Head** | A small extra part on a network that answers one more question. Ours can also say **benign** (not cancer), **malignant** (cancer) or **normal**. |
| **Balanced accuracy** | The share of correct answers, worked out per group and then averaged, so a large group cannot hide failure on a small one. |
| **Confusion matrix** | A table of true group against guessed group: shows which ones get mixed up. |
| **Transformer** | A second network design that can relate far-apart parts of a picture. Ours is **TinySegFormer**, compared against the U-Net. |

**Search:** "convolutional neural network visual explanation", "U-Net paper Ronneberger 2015",
"train validation test split", "Dice coefficient", "confusion matrix balanced accuracy",
"SegFormer".

**Code:** `src/ai/model.py` (the network), `src/ai/data.py` (the examples), `src/ai/train.py`
(the learning loop), `src/ai/infer.py` (using it).

## 9. Making it fast

| Term | Plain meaning |
|---|---|
| **CPU** | The general-purpose processor: a few very capable workers. |
| **GPU** | The graphics processor: thousands of simple workers doing the same sum at once. Beamforming is exactly that kind of job. |
| **CUDA** | NVIDIA's way of programming its GPUs. |
| **PyTorch / tensor** | The Python library we use; a tensor is an array that can live on the GPU. |
| **FP16** | Using 16-bit numbers instead of 32-bit: less memory, sometimes faster. |
| **Latency** | Time from data in to picture out, for one frame. |
| **Throughput / fps** | Finished frames per second. |
| **p95** | 95 out of 100 frames were at least this fast: shows the slow cases. |
| **Pipeline** | Stages in a row, like a factory line, each working on a different frame at once. |
| **Operator** | One station on that line. |
| **Queue** | The small waiting tray between stations. |
| **Holoscan** | NVIDIA's software kit for such live sensor pipelines. It runs on Linux only. |
| **MATLAB / GPU Coder** | The paid tools the challenge names; GPU Coder turns MATLAB code into CUDA code. We use free Python tools instead. |

**Search:** "CPU vs GPU parallelism", "CUDA for beginners", "latency vs throughput", "NVIDIA Holoscan operators".

**Code:** `src/pipeline/operators.py`, `src/pipeline/runtime.py`, `scripts/benchmark.py`.

## 10. The programming tools around it

| Term | Plain meaning |
|---|---|
| **Python** | The programming language used here. |
| **Package / pip** | Ready-made code you install / the installer. |
| **Virtual environment** (`.venv-gpu`) | A private folder of packages for one project. It remembers where it was created, so it breaks if copied to another PC (which happened here). |
| **Git / commit** | A history of the code / one saved step in it. |
| **`.mat`, `.npz`** | File formats holding arrays (MATLAB / NumPy). |
| **Notebook** (`.ipynb`) | Code and pictures in one page, run cell by cell. |
| **Test** | Code that checks other code still does what it should. |
| **CI** (continuous integration) | A computer at GitHub that runs the tests every time new code is uploaded (`.github/workflows/tests.yml`). |
| **Branch / merge / pull request** | A separate line of work / joining two lines / asking for your line to be joined to the main one, so it can be reviewed first. |
| **ONNX** | A common file format for moving a trained model between tools. |

## 11. A study path: learn it as if you built it

Do one step at a time. Run the commands in PowerShell, from the project folder.

1. **See the raw data.** Read parts 1–4. Open `notebooks/01_explore_dataset.ipynb` and run it.
   *Check yourself:* why does the raw plot not look like a picture?
2. **Do the delay sum by hand.** Read part 5 and redo the table for a pixel 20 mm deep.
   *Answer:* middle element ≈ sample 812, the element 6 mm to the side ≈ sample 830.
3. **Read the slow beamformer.** `src/beamforming/delay_and_sum.py` is short and follows the same
   steps as the table. Then run `notebooks/02_first_beamforming.ipynb`
   ([what its cells do](../notebooks/README.md)).
4. **Watch compounding help.** After converting the real data and training, run
   `.\.venv-gpu\Scripts\python.exe -m scripts.evaluate_real` and open
   `docs/results/real/wires_angles.png`: 1, 5 and 75 angles side by side. For timings run
   `scripts.benchmark`.
5. **Clean the picture.** Read parts 6–7, then run
   `.\.venv-gpu\Scripts\python.exe -m scripts.evaluate_quality` and compare the CNR of each filter
   combination. To try your own, add it to `chains` in `scripts/evaluate_quality.py`.
6. **Train the model.** Read part 8. Start a short run and watch the loss fall and Dice rise:
   `.\.venv-gpu\Scripts\python.exe -m src.ai.train --data synthetic --epochs 3 --out models\practice.pt`
7. **Time it.** Read part 9 and run `scripts.benchmark`, once on GPU and once with `--device cpu`
   (give each its own `--out` file).

**Questions you should be able to answer at the end** (likely to be asked in a viva or review):
Why compound angles? Why is beamforming the slow part? Why demodulate to IQ? Why log compression?
Why can a model that scores high on fake images fail on real ones? Why is a separate test set needed?
