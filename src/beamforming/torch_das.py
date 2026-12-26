"""GPU-ready delay-and-sum plane-wave compounding (PyTorch).

Open-source stand-in for "MATLAB function -> GPU Coder -> CUDA".  The expensive,
frame-independent geometry (receive delays, f-number apodisation, interpolation
indices) is precomputed once into look-up tables, so each frame is only a
gather + multiply-accumulate - the same structure a hand-written CUDA kernel
would have.  Runs unchanged on CPU or CUDA.

In plain words
--------------
Where it sits in the pipeline: the main step. RF data (raw echo recordings) goes in, a picture comes out.
This is the fast version of delay_and_sum.py: read that file first, it is the same idea written slowly.

The idea (delay-and-sum beamforming): for every pixel (picture point), work out when each element (tiny
speaker-and-microphone in the probe) would hear an echo from there, pick that moment's value from its
recording, and add all the picked values. Real objects line up and give a large sum.

Words used below:
* GPU = graphics processor, thousands of simple workers doing the same sum at once; CPU = the ordinary
  processor; CUDA = NVIDIA's way of programming its GPUs; PyTorch ("torch") = the library used here,
  whose arrays are called tensors.
* plane wave = one flat sound wave sent by the whole probe; steering angle = how much it is tilted.
  Compounding = making one picture per angle and averaging them.
* channel = the recording of one element; sample = one recorded number; fs = samples per second.
* delay = the travel time of the wave down to a pixel plus the echo's travel back to an element.
* apodisation = trusting elements near the pixel's own column more than far-off ones;
  f-number = depth / width of the group of elements used.
* interpolation = blending the two samples around a moment that falls between them.
* LUT (look-up table) = answers computed once and reused, because they depend only on geometry.
* gather = fetch many values from an array at once, using an array of positions (indices).

Letters used for array shapes: na = number of angles, nch = number of channels (elements),
ns = samples per channel, nz = pixel rows (depth), nx = pixel columns (sideways).
"""
from __future__ import annotations

import numpy as np
import torch

from src.beamforming.geometry import transmit_delay_plane_wave


def get_device(prefer="auto"):
    # Decide where the numbers get processed: "auto" means the GPU if there is one, otherwise the CPU.
    if prefer == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(prefer)


class TorchDAS:
    """mode="iq" (default): demodulate channel data to baseband, beamform complex
    samples with phase correction -> complex image; |.| is the envelope.  This
    allows a coarse (cheap) image grid and needs no Hilbert transform.
    mode="rf": classic real RF beamforming (needs dz << lambda/2).

    In plain words:
    * IQ demodulation strips off the fast wiggle of the sound wave (the "carrier", at frequency fc) and
      keeps only its slowly changing strength and timing ("baseband"). Each value becomes a complex
      number (a number with two parts): its size is the strength, its angle ("phase") is the timing.
    * The envelope is the echo strength ignoring the wiggle. In iq mode it is simply |.|, the size of
      each complex pixel.
    * "dz << lambda/2": in rf mode the pixel spacing in depth (dz) must be much smaller than half a
      wavelength (lambda = length of one wiggle, about 0.2 mm here), or the wiggle is badly drawn.
    """

    def __init__(self, element_x, X, Z, angles_deg, fs, c=1540.0, t0=0.0,
                 f_number=1.5, min_aperture_elems=16, device="auto",
                 lut_budget_bytes=1.5e9, mode="iq", fc=7.813e6, lp_taps=33, tgc=0.0):
        # One-time setup, before any frame arrives (a frame = the recordings that make one picture).
        #   element_x        sideways position of each element (m), shape (nch,)
        #   X, Z             position of every pixel (m), each (nz, nx)
        #   angles_deg       steering angles in degrees, shape (na,)
        #   fs, c            samples per second, speed of sound (m/s)
        #   t0               time of the first sample (s); time 0 = wave crosses the probe's middle
        #   f_number, min_aperture_elems   control how many elements each pixel uses
        #   lut_budget_bytes memory allowed for the look-up tables
        #   fc, lp_taps      centre frequency of the sound (Hz), length of the smoothing filter
        assert mode in ("iq", "rf")
        self.mode, self.fc = mode, float(fc)
        self.device = get_device(device)
        self.fs, self.c = float(fs), float(c)
        self.angles = np.asarray(angles_deg, float)                 # (na,)
        # t0 = time (s) of the first recorded sample, counted from the moment the flat wave crosses the
        # middle of the probe. Either one number for all angles, or one number per angle (real
        # recordings start at a different moment for each tilt).
        self.t0s = np.broadcast_to(np.asarray(t0, float), self.angles.shape).copy()     # (na,)
        self.t0 = float(self.t0s.mean())
        self.nz, self.nx = X.shape
        ex = np.asarray(element_x, np.float64)                      # (nch,)
        self.nch = ex.size
        dev = self.device
        # Copy the positions into tensors on the chosen device, as 32-bit decimal numbers (float32).
        Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)     # (nz,nx)
        Zt = torch.as_tensor(Z, dtype=torch.float32, device=dev)     # (nz,nx)
        # TGC (time gain compensation): echoes from deeper down are weaker because tissue absorbs
        # sound, so every pixel is boosted according to its depth. tgc is in dB per cm; 0 = no boost.
        self.gain = 10.0 ** (tgc * (Zt * 100.0) / 20.0) if tgc else None     # (nz,nx)
        ext =torch.as_tensor(ex, dtype=torch.float32, device=dev)   # (nch,)

        # --- Receive side: the echo's trip from each pixel back up to each element ---
        # dxe = sideways distance from element to pixel. "[..., None]" adds an axis, so that every pixel
        # is paired with every element.
        dxe = Xt[..., None] - ext                                   # (nz,nx,nch)
        # Straight-line distance / c = travel time in seconds; times fs = the same time counted in samples.
        self.rx_samples = torch.sqrt(dxe ** 2 + Zt[..., None] ** 2) / c * fs      # (nz,nx,nch)

        # --- Apodisation: how much to trust each element for each pixel ---
        # Only elements within "half" metres to either side of the pixel are used. It grows with depth
        # following the f-number (total width = depth / f_number) and never goes below
        # min_aperture_elems element spacings on each side.
        half = torch.clamp(Zt / (2 * f_number), min=min_aperture_elems * float(ex[1] - ex[0]))[..., None]
        inside = dxe.abs() < half                                   # (nz,nx,nch) True/False
        # Hann window, a smooth hump: weight 1 straight above the pixel, fading to 0 at the edge of the
        # used group. Elements outside the group get 0.
        self.w = torch.where(inside, 0.5 * (1 + torch.cos(np.pi * dxe / half)), torch.zeros_like(dxe))
        # 1 / (sum of the weights) for each pixel. Multiplying by it later turns the weighted sum into a
        # weighted average. clamp_min stops a division by zero.
        self.inv_wsum = 1.0 / self.w.sum(-1).clamp_min(1e-6)         # (nz,nx)

        # --- Transmit side: when the plane wave reaches each pixel, one table per angle ---
        # Subtracting t0 and multiplying by fs turns a time into a position (sample number) in the
        # recording. Result: a list of na tensors, each (nz,nx).
        self.tx_samples = [
            ((torch.as_tensor(transmit_delay_plane_wave(X, Z, a, c), dtype=torch.float32, device=dev) - ta) * fs)
            for a, ta in zip(self.angles, self.t0s)
        ]
        if mode == "iq":
            # Design a low-pass filter (lets slow changes through, blocks fast ones) for _demod to use.
            # firwin returns lp_taps numbers; filtering = a sliding weighted sum with those numbers.
            # The cut-off frequency is 0.6 * fc. Stored as (1, 1, lp_taps), the shape conv1d expects.
            from scipy.signal import firwin
            h = firwin(lp_taps, 0.6 * fc, fs=fs, window="hamming")
            self._lp = torch.as_tensor(h, dtype=torch.float32, device=dev).view(1, 1, -1)
        self._lut = None          # the look-up tables; built on the first frame (see _build_lut)
        self._ns = None           # record length (samples) the tables were built for
        # Rough size of the full tables: about 24 bytes per angle, pixel and element (in iq mode: one
        # 8-byte position and two 8-byte complex weights). If that is over the budget (e.g. many angles),
        # the values are recomputed for every frame instead: slower, but uses less memory.
        est = len(self.angles) * self.nz * self.nx * self.nch * 24
        self._use_lut = est <= lut_budget_bytes

    def _prep(self, ia, ns):
        """Per-angle gather indices, interpolation fraction and complex/real weights."""
        # For angle number ia and recordings ns samples long, answers for every pixel and element:
        # WHICH stored numbers to fetch, and WHAT to multiply them by. Nothing here depends on the echoes.

        # Total delay = transmit time + receive time, in samples. It is usually not a whole number.
        s = self.tx_samples[ia][..., None] + self.rx_samples         # (nz,nx,nch)
        # Interpolation: the echo arrives between samples i0 and i0+1; frac (0 to 1) says how far along.
        i0 = torch.floor(s)
        frac = s - i0
        i0 = i0.long()                                               # whole numbers, usable as positions
        # Usable only if both sample i0 and sample i0+1 exist in the recording.
        valid = (i0 >= 0) & (i0 < ns - 1)
        # Gather indices. The recordings of one angle are stored as one long row, ordered by sample first:
        # all channels of sample 0, then all channels of sample 1, and so on. So sample i0 of channel ch
        # sits at position i0 * nch + ch (ch_off is simply 0 .. nch-1).
        # [sample, channel] layout: neighbouring channels are adjacent in memory.
        # Unusable entries point at position 0; their weight is zero, so what they fetch does not matter.
        idx = torch.where(valid, i0 * self.nch + self.ch_off, torch.zeros_like(i0))   # (nz,nx,nch)
        wv = self.w * valid                                          # apodisation weight, 0 if unusable
        if self.mode == "iq":
            # Phase correction. Demodulation removed the carrier wiggle, so before adding the elements
            # together, the wiggle's angle at each arrival time has to be put back; otherwise echoes from
            # the same point would not line up.
            # s / fs + t0 = the delay in seconds again; times fc = how many wiggles that is. Only the
            # fraction of the last wiggle matters. double() = 64-bit numbers, for accuracy.
            cycles = self.fc * (s.double() / self.fs + self.t0s[ia])  # absolute time -> carrier phase
            ph = 2 * np.pi * (cycles - torch.floor(cycles))           # as an angle in radians, 0 to 2 pi
            # polar() builds a complex number from a size (the weight) and an angle (the phase).
            # In the formula on the right, j marks the second part of a complex number, tau is the delay.
            wv = torch.polar(wv, ph.float())                          # w * exp(+j 2 pi fc tau)
        # Two weights for each pixel-element pair: (1 - frac) for sample i0 and frac for sample i0+1.
        # One multiplication then does the blending, apodisation and phase correction together.
        w2 = torch.stack([wv * (1 - frac), wv * frac], -1)           # (nz,nx,nch,2)
        return idx, w2

    def _build_lut(self, ns):
        # Runs when the first frame arrives, and again if the recording length changes.
        self._ns = ns
        self.ch_off = torch.arange(self.nch, device=self.device)     # [0, 1, ..., nch-1]
        # One (idx, w2) pair per angle, kept in memory; None if that would exceed the memory budget.
        self._lut = [self._prep(ia, ns) for ia in range(len(self.angles))] if self._use_lut else None

    def _demod(self, rf):
        """(A,nch,ns) real -> complex baseband with absolute-time reference."""
        # IQ demodulation in three steps (A in the line above is the number of angles, na):
        #   1. multiply the recording by a cosine wave and a sine wave of frequency fc ("mixing"). This
        #      moves the useful information down to slow changes, and also makes a fast copy near 2 x fc;
        #   2. low-pass filter both results to throw the fast copy away;
        #   3. join them as the two parts of a complex number: I (cosine part) and Q (sine part).
        ns = rf.shape[-1]
        # Time of every sample in seconds, on the same clock as the delays. Each angle has its own start
        # time t0, so this is one row of times per angle: (na,1,ns).
        t0 = torch.as_tensor(self.t0s, dtype=torch.float64, device=self.device).view(-1, 1, 1)
        t = torch.arange(ns, device=self.device, dtype=torch.float64).view(1, 1, -1) / self.fs + t0
        # Angle of the reference wave at each of those times (whole turns are dropped for accuracy).
        cyc = self.fc * t
        ph = (2 * np.pi * (cyc - torch.floor(cyc))).float()                                   # (na,1,ns)
        # Mix, then treat every channel of every angle as its own one-line signal, the form conv1d wants.
        mix_re = (rf * torch.cos(ph)).reshape(-1, 1, ns)              # (na*nch, 1, ns)
        mix_im = (-rf * torch.sin(ph)).reshape(-1, 1, ns)
        # Extend both ends by repeating the edge value, so that filtering does not shorten the signal.
        pad = self._lp.shape[-1] // 2
        F_ = torch.nn.functional
        # conv1d slides the filter along each signal. re = cosine (I) part, im = sine (Q) part.
        re = F_.conv1d(F_.pad(mix_re, (pad, pad), mode="replicate"), self._lp)
        im = F_.conv1d(F_.pad(mix_im, (pad, pad), mode="replicate"), self._lp)
        # Mixing halves the strength, so multiply by 2. Then back to (na,nch,ns), now complex numbers.
        return (2 * torch.complex(re, im)).reshape(rf.shape)

    @torch.no_grad()
    def __call__(self, rf):
        """rf: (n_angles, nch, ns) -> RF image (mode rf, real) or complex baseband image (mode iq)."""
        # Turns one frame of recordings into one picture of shape (nz,nx). __call__ lets the object be
        # used like a function: das(rf). no_grad: we are not training an AI here, so PyTorch does not
        # keep a record of the steps (saves time and memory).
        rf = torch.as_tensor(rf, dtype=torch.float32, device=self.device)     # copy to the CPU/GPU
        # Data may come as (na, 1, nch, ns); drop the unused second axis.
        if rf.ndim == 4:
            rf = rf[:, 0]
        na, nch, ns = rf.shape
        assert na == len(self.angles) and nch == self.nch, "rf shape does not match geometry"
        # Build the tables on the first frame, and again only if the recording length changes.
        if self._ns != ns:
            self._build_lut(ns)
        data = self._demod(rf) if self.mode == "iq" else rf     # (na,nch,ns), complex in iq mode
        out = torch.zeros(self.nz, self.nx, device=self.device, dtype=data.dtype)    # running total
        for ia in range(na):
            # Lay this angle's recordings out as one long row, (ns*nch,). ".T" first swaps the axes to
            # (ns, nch) so the order is the one described in _prep; contiguous() stores it that way.
            flat = data[ia].T.contiguous().reshape(-1)               # [sample, channel] layout
            # Use the stored tables, or compute them now if they were too big to keep.
            idx, w2 = self._lut[ia] if self._lut is not None else self._prep(ia, ns)
            # Gather, for every pixel and element, the two samples either side of the arrival time:
            # sample i0, and the next one on the same channel, nch places further along. Two fetches of
            # single values are about 18 times faster on the GPU than one fetch of a pair per entry.
            s0 = torch.take(flat, idx)                               # (nz,nx,nch)
            s1 = torch.take(flat, idx + self.nch)                    # "valid" keeps this inside flat
            # Apply interpolation, apodisation and (iq mode) phase correction (w2), add up over the
            # elements, then turn that sum into a weighted average (inv_wsum) -> (nz,nx).
            out += (s0 * w2[..., 0] + s1 * w2[..., 1]).sum(-1) * self.inv_wsum
        # Compounding: average over the angles.
        return out / na

    @torch.no_grad()
    def angle_images(self, rf):
        """Per-angle (uncompounded) images, shape (n_angles, nz, nx); used by the t0 autofocus."""
        # The same steps as __call__, but the pictures of the separate angles are kept side by side
        # instead of being averaged, so that the autofocus can check how well they agree.
        rf = torch.as_tensor(rf, dtype=torch.float32, device=self.device)
        if rf.ndim == 4:
            rf = rf[:, 0]
        na, nch, ns = rf.shape
        if self._ns != ns:
            self._build_lut(ns)
        data = self._demod(rf) if self.mode == "iq" else rf
        out = []
        for ia in range(na):
            flat = data[ia].T.contiguous().reshape(-1)
            idx, w2 = self._lut[ia] if self._lut is not None else self._prep(ia, ns)
            s0, s1 = torch.take(flat, idx), torch.take(flat, idx + self.nch)
            out.append((s0 * w2[..., 0] + s1 * w2[..., 1]).sum(-1) * self.inv_wsum)
        return torch.stack(out)

    def envelope(self, rf):
        """Envelope image regardless of mode (Hilbert along z for rf mode)."""
        # The envelope (echo strength without the wiggle) is what becomes the grey picture. "Hilbert" =
        # Hilbert transform, the maths tool that finds that outline; z = depth.
        from src.signal.torch_ops import envelope
        img = self(rf)
        # iq mode: the size of each complex pixel. rf mode: Hilbert transform down the rows (axis 0).
        env = img.abs() if self.mode == "iq" else envelope(img, 0)
        return env if self.gain is None else env * self.gain

    def sync(self):
        # A GPU works in the background: the program can run ahead while it is still busy. This waits
        # until it has finished, for example so that a stopwatch reading is honest. Does nothing on a CPU.
        if self.device.type == "cuda":
            torch.cuda.synchronize()
