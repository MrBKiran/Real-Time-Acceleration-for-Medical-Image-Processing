"""Ultrasound simulators used when the public datasets are not available.

Two levels of fidelity are provided:

* :func:`simulate_plane_wave_rf` - point-scatterer channel-data simulator
  (linear interpolation of echo arrival times, Gaussian-modulated pulse).
  Produces ``(n_angles, n_channels, n_samples)`` RF data that goes through the
  *real* beamforming code, so it validates geometry and timing end to end.
* :func:`fast_bmode_phantom` - a fast fully-developed-speckle model that makes
  an envelope image plus ground-truth lesion mask directly.  Used to generate
  thousands of labelled training frames for the AI stage.

In plain words: this file makes fake ("synthetic") ultrasound data with a program, so the correct answer
is known exactly. It sits before the pipeline, standing in for the scanner.

The fake tissue is made of "scatterers": very many tiny points that each send back a weak echo. Their
echoes mix into "speckle", the grainy texture of ultrasound. A "lesion" is a lump; a "mask" is the answer
sheet marking which pixels (picture points) are lump; a "phantom" is a stand-in object with things at
known places. Echogenicity = how strongly something echoes: anechoic = not at all (black),
hypoechoic = weakly (dark grey), hyperechoic = strongly (bright).

Other words used: RF data / channel data = raw echo recordings; channel = the recording of one element
(tiny speaker-and-microphone in the probe); sample = one recorded number; plane wave = one flat sound
wave sent by the whole probe; beamforming = working out where each echo came from; envelope = echo
strength ignoring its wiggle; Gaussian = shaped like a bell curve.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from src.beamforming.geometry import transmit_delay_plane_wave


def gaussian_pulse(fs, fc, bandwidth_frac=0.6):
    """Gaussian-modulated sinusoid (pulse-echo), peak at the centre sample."""
    # The short "ping" that comes back from one point: a wiggle of frequency fc (times per second, Hz)
    # that swells and fades along a bell curve. fs = samples per second. A bigger bandwidth_frac (a wider
    # mix of frequencies) gives a shorter ping.
    sigma_t = 1.0 / (np.pi * bandwidth_frac * fc)  # bell width (s); meant as -6 dB fractional bandwidth
    half = int(np.ceil(4 * sigma_t * fs))          # samples each side: 4 widths, where the bell is near 0
    t = np.arange(-half, half + 1) / fs            # times in seconds, shape (2*half+1,), 0 in the middle
    # Bell curve times cosine wave, same shape as t, as 32-bit numbers.
    return (np.exp(-0.5 * (t / sigma_t) ** 2) * np.cos(2 * np.pi * fc * t)).astype(np.float32)


def default_t0(element_x, angles_deg, c=1540.0, pad=1.0e-6):
    """Time (s) of sample 0 so that the earliest wavefront is inside the record."""
    # Time 0 is when the wave crosses the middle of the probe. A tilted wave reaches one end of the probe
    # before that (a negative time), so the recording has to start before 0.
    xe = np.asarray(element_x)
    # Earliest time the wave is at any element position (depth z = 0), over all angles.
    earliest = min(
        transmit_delay_plane_wave(xe, np.zeros_like(xe), a, c).min() for a in angles_deg
    )
    return float(earliest - pad)      # start a little earlier still (pad = 1 microsecond by default)


def simulate_plane_wave_rf(
    scat_x, scat_z, scat_amp, element_x, angles_deg,
    fs=31.25e6, fc=7.813e6, c=1540.0, n_samples=2944, t0=None,
    bandwidth_frac=0.6, chunk=20000, noise_db=None, seed=0,
):
    """Simulate unfocused plane-wave RF channel data from point scatterers."""
    # Pretends to be the scanner: for every steering angle (tilt of the wave), every scatterer sends an
    # echo to every element, and all echoes are added into that element's recording.
    #   scat_x, scat_z   scatterer positions (m), scat_amp their echo strengths; each (n_points,)
    #   n_samples        length of each recording; t0 = time (s) of its first sample
    #   chunk            how many points are handled at a time (limits memory use)
    #   noise_db         added random noise, relative to the signal, in decibels (dB, a logarithmic
    #                    ratio); None = no noise. seed makes the noise repeatable.
    # Returns rf of shape (n_angles, nch, n_samples), and t0.
    scat_x = np.asarray(scat_x, np.float32)
    scat_z = np.asarray(scat_z, np.float32)
    scat_amp = np.asarray(scat_amp, np.float32)
    ex = np.asarray(element_x, np.float32)
    nch = ex.size                                  # number of channels (elements)
    if t0 is None:
        t0 = default_t0(ex, angles_deg, c)
    rf = np.zeros((len(angles_deg), nch, n_samples), np.float32)     # (n_angles, nch, n_samples)
    pulse = gaussian_pulse(fs, fc, bandwidth_frac)
    for ia, ang in enumerate(angles_deg):
        # All channels laid end to end in one long row: channel 0's samples, then channel 1's, and so on.
        acc = np.zeros(nch * n_samples, np.float64)
        for s in range(0, scat_x.size, chunk):
            # The next group of k points as a column, shape (k, 1), to pair each with every element.
            x = scat_x[s:s + chunk, None]
            z = scat_z[s:s + chunk, None]
            a = scat_amp[s:s + chunk, None]
            # Delay = time for the wave to reach the point + time for its echo to reach each element.
            tau = transmit_delay_plane_wave(x, z, ang, c) + np.sqrt((x - ex) ** 2 + z ** 2) / c   # (k, nch)
            # element obliquity (cosine directivity) on receive
            # = an element hears an echo from straight ahead better than one arriving from the side.
            obliq = z / np.sqrt((x - ex) ** 2 + z ** 2)     # (k, nch): 1 = straight below, smaller sideways
            samp = (tau - t0) * fs                          # arrival time as a (fractional) sample number
            i0 = np.floor(samp).astype(np.int64)            # the sample just before it
            w = (samp - i0).astype(np.float32)              # how far towards the next sample (0 to 1)
            amp = a * obliq                                 # (k, nch): echo strength as heard
            ch = np.broadcast_to(np.arange(nch), i0.shape) * n_samples    # where each channel starts
            # Interpolation: share each echo between the two samples around it; the nearer one gets more.
            for off, wt in ((0, 1 - w), (1, w)):
                idx = i0 + off
                ok = (idx >= 0) & (idx < n_samples)         # drop echoes outside the recording
                # bincount adds up all echoes that land on the same position.
                acc += np.bincount((ch + idx)[ok], (amp * wt)[ok], minlength=acc.size)
        # So far each echo is a bare spike. Convolution (stamping a copy of the pulse onto every spike)
        # gives it the real ping shape. Done along time, after reshaping to (nch, n_samples).
        rf[ia] = fftconvolve(acc.reshape(nch, n_samples), pulse[None], mode="same", axes=1)
    if noise_db is not None:
        # Add random noise, like real electronics. E.g. -30 dB = about 1/32 of the signal's typical size.
        rng = np.random.default_rng(seed)
        rf += rng.normal(0, rf.std() * 10 ** (noise_db / 20), rf.shape).astype(np.float32)
    return rf, float(t0)


def make_scatterers(x_lim, z_lim, density_per_mm2=40.0, lesions=(), points=(), seed=0):
    """Random speckle scatterers + optional lesions (ellipses) / bright points.

    lesions: iterable of dict(cx, cz, rx, rz, gain) in metres; gain<1 hypoechoic,
    gain>1 hyperechoic, 0 = anechoic cyst.  points: iterable of (x, z, amp).
    """
    # Builds fake tissue: many randomly placed scatterers with random strengths (this produces speckle).
    # x_lim, z_lim = (min, max) of the region in metres (x sideways, z depth); density_per_mm2 = points
    # per square millimetre; seed = the same number gives the same tissue again.
    # Returns x, z, a: positions and strengths, three arrays of shape (n_points,).
    rng = np.random.default_rng(seed)
    area_mm2 = (x_lim[1] - x_lim[0]) * (z_lim[1] - z_lim[0]) * 1e6      # square metres -> square mm
    n = int(area_mm2 * density_per_mm2)
    x = rng.uniform(*x_lim, n).astype(np.float32)     # (n,)
    z = rng.uniform(*z_lim, n).astype(np.float32)     # (n,)
    a = rng.normal(0, 1, n).astype(np.float32)        # (n,): random strengths around 0, plus or minus
    for l in lesions:
        # Oval (ellipse) test: centre (cx, cz), half-widths (rx, rz). True for points inside the lump.
        inside = ((x - l["cx"]) / l["rx"]) ** 2 + ((z - l["cz"]) / l["rz"]) ** 2 < 1
        a[inside] *= l["gain"]                        # make the lump echo less or more than around it
    if len(points):
        # Split the (x, z, strength) triples into three arrays and append them to the random points.
        px, pz, pa = (np.array(v, np.float32) for v in zip(*points))
        x, z, a = np.r_[x, px], np.r_[z, pz], np.r_[a, pa]
    return x, z, a


def fast_bmode_phantom(nz=256, nx=128, n_lesions=None, rng=None,
                       speckle_sigma=None, allow_hyper=True, randomize=True):
    """Fast speckle phantom.  Returns (log-compressed image in [0,1], mask uint8, env).

    Fully developed speckle = |complex Gaussian noise (x) PSF|.  Lesions modulate
    the underlying scatterer amplitude, giving realistic CNR behaviour.

    ``randomize`` applies domain randomisation (speckle size, depth-gain curve,
    noise floor, global brightness, lesion contrast) so a model trained on these
    frames is not tied to one simulator's absolute levels.
    """
    # Words in the text above: B-mode = the familiar grey ultrasound picture; PSF (point spread function)
    # = the small blur that one point turns into; "(x)" = every noise value is smeared by that blur
    # (convolution); CNR = contrast-to-noise ratio, how clearly a lump stands out; domain randomisation =
    # varying the fake pictures a lot, so that real ones look like just one more variation.
    # This skips echo recordings and beamforming, so it is quick. nz, nx = picture rows and columns.
    # Returns img and env of shape (nz,nx), and mask (nz,nx) with 1 = lump, 0 = not.
    rng = rng or np.random.default_rng()          # random number generator
    amp = np.ones((nz, nx), np.float32)           # (nz,nx): echo strength of the tissue, 1 = normal
    mask = np.zeros((nz, nx), np.uint8)           # (nz,nx): the answer sheet, filled in below
    zz, xx = np.mgrid[0:nz, 0:nx]                 # (nz,nx) each: row and column number of every pixel
    n = rng.integers(0, 3) if n_lesions is None else n_lesions    # 0, 1 or 2 lumps if not specified
    for _ in range(n):
        # A random oval: centre (cz, cx) and half-sizes (rz, rx) in pixels, and a random tilt (radians).
        cz, cx = rng.uniform(0.2 * nz, 0.85 * nz), rng.uniform(0.2 * nx, 0.8 * nx)
        rz, rx = rng.uniform(0.05 * nz, 0.14 * nz), rng.uniform(0.07 * nx, 0.2 * nx)
        ang = rng.uniform(0, np.pi)
        # Turn each pixel's offset from the centre by the tilt, then test whether it lies in the oval.
        dz, dx = zz - cz, xx - cx
        u = (dx * np.cos(ang) + dz * np.sin(ang)) / rx
        v = (-dx * np.sin(ang) + dz * np.cos(ang)) / rz
        inside = u ** 2 + v ** 2 < 1
        if allow_hyper and rng.random() < 0.35:               # about one lump in three is bright
            gain = rng.uniform(2.0, 5.0)                      # hyperechoic
        else:
            gain = rng.choice([0.0, 0.05, 0.12, 0.2])         # anechoic .. hypoechoic
        amp[inside] = max(gain, 0.01)                         # never exactly zero
        mask[inside] = 1
    # slow attenuation / TGC residual (random smooth depth-gain curve)
    # Attenuation = echoes get weaker with depth. TGC (time-gain compensation) = the scanner turning up
    # deep echoes to undo that. This imitates what is left after an imperfect correction.
    amp *= np.exp(-np.linspace(0, rng.uniform(0.0, 0.6), nz))[:, None]    # [:, None]: one factor per row
    if randomize:
        # 5 random values spread over the depth, joined by straight lines.
        knots = rng.normal(0, 0.25, 5)                        # +-~2 dB wobble over depth
        amp *= np.exp(np.interp(np.linspace(0, 4, nz), np.arange(5), knots))[:, None]
    if speckle_sigma is None:
        # Size of the speckle grain: blur width in pixels as (rows, columns).
        speckle_sigma = (rng.uniform(0.9, 1.4), rng.uniform(1.2, 2.2)) if randomize else (1.1, 1.5)
    # Two random fields (the two parts of a complex number), scaled by the tissue strength, then blurred.
    noise = rng.normal(size=(2, nz, nx)).astype(np.float32) * amp     # (2,nz,nx)
    re = gaussian_filter(noise[0], speckle_sigma)
    im = gaussian_filter(noise[1], speckle_sigma)
    env = np.hypot(re, im)                        # (nz,nx): size of each complex number = envelope
    if randomize:                                              # electronic noise floor
        # A faint random background mixed in everywhere, like the noise of real electronics.
        env = np.hypot(env, rng.uniform(0.0, 0.05) * env.mean() * rng.rayleigh(1.0, env.shape))
    # (log_compress is imported here but not used: the same steps are written out just below.)
    from src.signal.envelope import log_compress
    # Log compression: a logarithm, so that faint and strong echoes are both visible. ref = the strength
    # that becomes white; randomising it changes the overall brightness of the picture.
    ref = env.max() * 10 ** (rng.uniform(-2.0, 12.0) / 20) if randomize else env.max()   # global brightness
    img = np.clip(20 * np.log10(env / ref + 1e-12), -60, 0)   # in dB: 0 = white, -60 and below = black
    return ((img + 60) / 60).astype(np.float32), mask, env.astype(np.float32)    # img rescaled to 0..1


def layered_phantom(nz=256, nx=128, n_lesions=None, rng=None):
    """A fake picture that looks more like the real recordings. Returns (img, mask, env) like
    :func:`fast_bmode_phantom`.

    What it adds: a bright "skin line" with an even layer above it, sideways streaks of tissue that
    fade with depth, and lumps that are mostly shallow, uneven at the edge, only mildly brighter or
    much darker than what surrounds them (sometimes with a bright patch underneath).
    shortcut: shaped on one test phantom, revisit when there are labelled scans of other objects.
    """
    rng = rng or np.random.default_rng()
    zz, xx = np.mgrid[0:nz, 0:nx]                 # row and column number of every pixel

    def pattern(rows, cols):
        """Random blotches about rows x cols pixels in size, average 0, typical size 1."""
        f = gaussian_filter(rng.normal(size=(nz, nx)), (rows, cols))
        return f / (f.std() + 1e-9)

    # Echo strength of the tissue in dB (0 = normal tissue near the top).
    db = -rng.uniform(5, 25) * zz / nz                                   # weaker with depth
    db += rng.uniform(3, 7) * pattern(rng.uniform(1, 3), rng.uniform(5, 14))     # thin streaks
    db += rng.uniform(1, 4) * pattern(rng.uniform(6, 14), rng.uniform(8, 20))    # large patches
    if rng.random() < 0.8:
        top = rng.uniform(0.04, 0.18) * nz + rng.uniform(-0.06, 0.06) * xx       # skin line, slightly tilted
        db[zz < top] = rng.uniform(2, 8)
        db[np.abs(zz - top) < rng.uniform(1, 2.5)] = rng.uniform(14, 22)
    if rng.random() < 0.3:          # an even region deep down, ending in a bright floor with dark below
        floor = rng.uniform(0.82, 0.95) * nz + rng.uniform(-0.1, 0.1) * xx
        db[zz > rng.uniform(0.55, 0.75) * nz] = rng.uniform(-18, -8)
        db[np.abs(zz - floor) < rng.uniform(3, 7)] = rng.uniform(-6, 6)
        db[zz > floor + 7] -= rng.uniform(10, 25)

    mask = np.zeros((nz, nx), np.uint8)
    n = rng.choice(3, p=[0.25, 0.55, 0.2]) if n_lesions is None else n_lesions
    for _ in range(n):
        rz, rx = rng.uniform(6, 26) * nz / 256, rng.uniform(9, 32) * nx / 128    # half height, half width
        cz = nz * (0.1 + 0.75 * rng.beta(1.2, 2.0))                              # mostly in the upper half
        cx = rng.uniform(0.1, 0.9) * nx
        r = np.hypot((xx - cx) / rx, (zz - cz) / rz) * (1 + 0.1 * pattern(5, 5))  # 1 = the uneven edge
        inside = r < 1
        around = (r >= 1) & (r < 1.6)
        if not inside.any() or not around.any():
            continue
        local = np.median(db[around])             # judged against the neighbourhood, not the whole picture
        if rng.random() < 0.45:                                                  # brighter lump
            db[inside] = local + rng.uniform(4, 10) + rng.uniform(0, 1.5) * pattern(2, 3)[inside]
        else:                                                                    # darker lump
            db[inside] = local - rng.uniform(8, 30) + pattern(2, 3)[inside]
            if rng.random() < 0.5:                # sound passes easily: brighter underneath
                under = (np.abs(xx - cx) < rx) & (zz > cz + rz) & (zz < cz + 2.5 * rz) & (mask == 0)
                db[under] += rng.uniform(4, 9)
            if rng.random() < 0.2:                # a thin bright line across the inside
                db[inside & (np.abs(zz - cz) < 1)] = local
        mask[inside] = 1

    # Speckle: two random fields scaled by the echo strength, blurred, then combined (as above).
    grain = (rng.uniform(0.8, 1.4), rng.uniform(1.0, 2.2))
    noise = rng.normal(size=(2, nz, nx)) * 10 ** (db / 20)
    env = np.hypot(gaussian_filter(noise[0], grain), gaussian_filter(noise[1], grain))
    env = np.hypot(env, rng.uniform(0.0, 0.02) * env.mean() * rng.rayleigh(1.0, env.shape))  # noise floor
    ref = np.percentile(env, 99.5) * 10 ** (rng.uniform(-4.0, 6.0) / 20)         # overall brightness
    img = np.clip(20 * np.log10(env / ref + 1e-12), -60, 0)
    return ((img + 60) / 60).astype(np.float32), mask, env.astype(np.float32)
