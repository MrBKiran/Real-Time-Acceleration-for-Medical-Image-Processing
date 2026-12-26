"""Envelope detection + log compression on the torch device (GPU friendly).

Where it sits in the pipeline: right after beamforming (working out where each echo came from).
PyTorch ("torch") is the library used; a "tensor" is its kind of array. It can live on the GPU (graphics
processor: does the same sum on many numbers at once) or on the CPU (ordinary processor).
The envelope is the strength of an echo ignoring its wiggle.
"""
import torch


def envelope(rf_img: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """|analytic signal| along ``dim`` via FFT Hilbert transform."""
    # The Hilbert transform is the maths tool that finds the envelope. Here it is done with the FFT (fast
    # Fourier transform), which rewrites a signal as a mix of pure wiggles of different frequencies.
    # dim = the direction the wiggle runs in; 0 = down the rows (depth). Output shape = input shape.
    n = rf_img.shape[dim]                       # number of points along that direction
    spec = torch.fft.fft(rf_img, dim=dim)       # complex numbers, same shape: one entry per frequency
    # One multiplier per frequency: keep the zero frequency, double the positive ones, remove the negative
    # ones (left at 0). This produces the "analytic signal", whose size is the envelope.
    h = torch.zeros(n, device=rf_img.device)    # shape (n,)
    if n % 2 == 0:
        h[0] = h[n // 2] = 1                    # even length: the zero and highest frequency stay as is
        h[1:n // 2] = 2
    else:
        h[0] = 1
        h[1:(n + 1) // 2] = 2
    # Reshape h, e.g. to (n, 1), so that it multiplies along the chosen direction.
    shape = [1] * rf_img.ndim
    shape[dim] = n
    # Go back from frequencies to a signal (ifft) and take the size of each complex number (abs).
    return torch.fft.ifft(spec * h.view(shape), dim=dim).abs()


def log_compress(env: torch.Tensor, dynamic_range: float = 60.0, ref: float | None = None) -> torch.Tensor:
    # Squeeze the huge range of echo strengths into grey levels from 0 to 1, using a logarithm so that
    # faint and strong echoes are both visible. dB (decibel) is that logarithmic ratio: -20 dB = one tenth.
    # ref = the strength that becomes white; if not given, the strongest value in this image.
    ref = env.max().clamp_min(1e-12) if ref is None else ref
    db = 20 * torch.log10(env / ref + 1e-12)    # 1e-12 avoids the logarithm of zero
    # Cut to the shown span (dynamic_range dB below ref, up to 0), then stretch to 0 (black) .. 1 (white).
    return (db.clamp(-dynamic_range, 0) + dynamic_range) / dynamic_range
