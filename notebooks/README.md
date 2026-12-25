# What your notebooks do

Your exploration work, unchanged. This page explains it cell by cell (counted from the top).

## 01_explore_dataset.ipynb: looking at the raw data

| Cells | What they do |
|---|---|
| 1 | Move to the project's top folder so the code and data are found. |
| 2 | Open one real recording and print its shape: (75 angles, 1, 128 channels, 2944 samples). |
| 3 to 7 | Plot the raw echoes: one channel as a wiggly line, all channels as a picture, some numbers about them, then a few channels on top of each other. This is **RF data**, not yet an image. |
| 8 to 11 | Open the **header** (the scanner settings) and print every field: speed of sound, sampling rate, angles, firing delays. |
| 12 | Check which array axis is which. |

## 02_first_beamforming.ipynb: your first pictures

| Cells | What they do |
|---|---|
| 1 to 10 | Set-up checks: which Python is running, can the project's code be imported, one test load. |
| 11, 12 | Build the two things beamforming needs: where the 128 elements are, and the grid of pixels. |
| 13 to 16 | Load a recording and take out one angle. |
| 17 | **Beamform** all 75 angles with the simple (slow) method and add them up. |
| 18 to 20 | Take the envelope, log-compress, and show the grey picture. |
| 21 to 28 | Unfinished experiments, see below. |

## Things that will not work, and why

* The cell containing only `header = ` is an unfinished line and stops with an error.
* The later cells use a variable called `image` that no cell creates, so they fail if you run the
  notebook from top to bottom.
* The 75-angle picture comes out smeared. Each angle needs its own time shift first (the firing
  delays in the header). `scripts/convert_zenodo_mat.py` now does this; see "Phase 4" in
  [the phase log](../docs/PHASE_LOG.md). Comparing the two pictures is a good exercise.
