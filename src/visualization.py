"""Plotting + video helpers.

In plain words: turns results into things a person can look at: rows of pictures, a diagram of the
pipeline and a demo video.
Where it sits: the last stage ("show it on screen"), used by the scripts after the processing is done.

Words used here:
  * B-mode: the familiar grey ultrasound picture. Here it is an array of shape (rows, columns) with
    values from 0 (black) to 1 (white).
  * Enhanced: B-mode after the cleaning filters.
  * Segmentation: the AI marking every pixel (dot) that belongs to a lump (lesion).
  * Mask: a picture that is 1 on the marked pixels and 0 elsewhere.
matplotlib is the library that draws figures; OpenCV (cv2) handles images and video.
"""
from __future__ import annotations

import cv2
import matplotlib
# "Agg": draw straight into files, without opening a window (also works with no screen).
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Saves several pictures side by side in one image file.
#   images: list of (rows, columns) arrays with values 0..1;  titles: one per picture;  path: output file
#   extent: (left, right, bottom, top) edges of the picture in mm, so the axes show real distances
#   overlay: optional mask or probability map, drawn as a red outline on every picture
#   figsize_per: (width, height) of each panel in inches
def show_panels(images, titles, path, extent=None, cmap="gray", overlay=None, figsize_per=(3.2, 5.2)):
    n = len(images)
    # One row of n drawing areas.
    fig, ax = plt.subplots(1, n, figsize=(figsize_per[0] * n, figsize_per[1]))
    # np.atleast_1d lets the loop also work when there is only one picture.
    for a, im, t in zip(np.atleast_1d(ax), images, titles):
        a.imshow(im, cmap=cmap, vmin=0, vmax=1, extent=extent, aspect="equal")
        if overlay is not None:
            # Draw the line where the overlay crosses 0.5. The first two arguments give the sideways
            # position of each column and the depth position of each row (rows run from top to bottom).
            a.contour(np.linspace(extent[0], extent[1], overlay.shape[1]) if extent else np.arange(overlay.shape[1]),
                      np.linspace(extent[3], extent[2], overlay.shape[0]) if extent else np.arange(overlay.shape[0]),
                      overlay, levels=[0.5], colors="r", linewidths=0.8)
        a.set_title(t, fontsize=9)
        a.set_xlabel("x (mm)" if extent else "px")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def pipeline_diagram(path, stage_ms=None):
    """Draw the operator-flow diagram (optionally annotated with measured ms).

    An "operator" is one station on the pipeline's factory line. stage_ms: station name -> time taken
    in milliseconds.
    """
    # One (text, box colour) pair per station. The texts are fixed labels: they do not check which
    # filters or processor were actually used.
    stages = [("RF source\n(ADC / dataset /\nsimulator)", "#dfe8f5"),
              ("Beamform\nDAS plane-wave\ncompounding\n(CUDA via PyTorch)", "#d5ecd4"),
              ("Envelope +\nlog compress", "#d5ecd4"),
              ("Enhance\nmedian +\nbilateral", "#d5ecd4"),
              ("Inference\nTinyUNet lesion\nsegmentation", "#fde7c8"),
              ("Sink\noverlay / video /\nHoloviz", "#ecdcf0")]
    # The name of each box's timing in stage_ms. The envelope box has none, because its time is
    # measured as part of "beamform".
    keys = ["rf_source", "beamform", None, "enhance", "inference", "sink"]
    if stage_ms and "motion" in stage_ms:        # the movement station only when it ran
        stages.insert(3, ("Motion\noptical flow\n(CPU)", "#d5ecd4"))
        keys.insert(3, "motion")
    fig, ax = plt.subplots(figsize=(2.15 * len(stages), 2.6))
    ax.axis("off")
    w, g = 1.7, 0.45                # box width and gap between boxes (drawing units)
    for i, ((txt, col), k) in enumerate(zip(stages, keys)):
        x = i * (w + g)             # left edge of this box
        ax.add_patch(plt.Rectangle((x, 0), w, 1.6, fc=col, ec="#444", lw=1.2))
        ax.text(x + w / 2, 0.95, txt, ha="center", va="center", fontsize=8.5)
        # The measured time in red at the bottom of the box, if there is one.
        if stage_ms and k in stage_ms:
            ax.text(x + w / 2, 0.15, f"{stage_ms[k]:.1f} ms", ha="center", fontsize=9, weight="bold", color="#a02020")
        # An arrow to the next box.
        if i < len(stages) - 1:
            ax.annotate("", (x + w + g, 0.8), (x + w, 0.8), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_xlim(-0.1, len(stages) * (w + g)); ax.set_ylim(-0.1, 1.8)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# Prepares one video panel: values 0..1 -> whole numbers 0..255, enlarged to size = (width, height),
# then given 3 colour channels (OpenCV's order is blue, green, red) so coloured marks can be added.
def _tile(img, size, color=False):
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    u8 = cv2.resize(u8, size, interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def write_demo_video(frames, path, fps=10, scale=3, text=None):
    """frames: list of dict(bmode_raw, bmode, prob). Side-by-side: raw | enhanced | enhanced+AI.

    bmode_raw = B-mode before cleaning, bmode = after, prob = the AI's probability (0..1) per pixel that
    it belongs to a lump. fps = pictures per second; scale = enlargement; text = optional function
    that makes a caption for a frame.
    """
    H, W = frames[0]["bmode"].shape
    size = (W * scale, H * scale)                    # one panel, (width, height) in screen pixels
    # Open an mp4 video file, three panels wide plus a 28-pixel strip for the titles.
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size[0] * 3, size[1] + 28))
    for f in frames:
        # Three panels: before cleaning, after cleaning, and a second "after" one to draw on.
        a = _tile(f["bmode_raw"], size)
        b = _tile(f["bmode"], size)
        c = _tile(f["bmode"], size)
        if "prob" in f:
            # Probability above 0.5 = lump: make a 0/1 mask at panel size and find its outlines.
            m = cv2.resize((f["prob"] > 0.5).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # Tint the lump pixels red (half picture, half red), then trace the outline in yellow.
            tint = c.copy(); tint[m > 0] = (0.5 * tint[m > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
            c = tint
            cv2.drawContours(c, cnts, -1, (0, 255, 255), 1)
        # Put the panels side by side and make a black strip with one title under each.
        row = np.hstack([a, b, c])
        bar = np.zeros((28, row.shape[1], 3), np.uint8)
        for i, t in enumerate(["Beamformed B-mode", "Enhanced", "AI lesion segmentation"]):
            cv2.putText(bar, t, (i * size[0] + 8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        # Optional caption in green, top left.
        if text:
            cv2.putText(row, text(f), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        # Stack the title strip below the pictures and add the result to the video.
        vw.write(np.vstack([row, bar]))
    vw.release()                                     # finish and close the file
