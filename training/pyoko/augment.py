"""Online telephony/HPF audio augmentation and device-side VTLP/SpecAugment spectral perturbations."""

import math

import numpy as np
import torch
from scipy.fft import dct
from scipy.signal import butter, sosfiltfilt

from pyoko.audio import BANDS, CEPSTRAL, RATE


def dct_matrix() -> np.ndarray:
    return dct(np.eye(BANDS), type=2, norm="ortho", axis=0)[1 : CEPSTRAL + 1].astype(np.float32)


def band_augment_audio(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply zero-phase mic/telephony HPF or bandpass shaping without shifting phoneme boundaries."""
    if rng.random() < 0.5:
        hp = float(rng.uniform(140.0, 290.0))
        sos = butter(2, hp / (RATE * 0.5), btype="highpass", output="sos")
    else:
        lo = float(rng.uniform(180.0, 320.0))
        hi = float(rng.uniform(3400.0, 5200.0))
        sos = butter(2, [lo / (RATE * 0.5), hi / (RATE * 0.5)], btype="bandpass", output="sos")
    return np.clip(sosfiltfilt(sos, audio), -1.0, 1.0).astype(np.float32)


def mix_noise_audio(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix background noise into speech at target SNR (dB) without altering speech timing."""
    if len(noise) == 0 or len(speech) == 0:
        return speech.astype(np.float32, copy=False)
    if len(noise) < len(speech):
        reps = (len(speech) + len(noise) - 1) // len(noise)
        noise = np.tile(noise, reps)
    noise_seg = noise[: len(speech)].astype(np.float32, copy=False)
    speech_rms = float(np.sqrt(np.mean(np.square(speech, dtype=np.float64))))
    noise_rms = float(np.sqrt(np.mean(np.square(noise_seg, dtype=np.float64))))
    if speech_rms < 1e-6 or noise_rms < 1e-6:
        return speech.astype(np.float32, copy=False)
    gain = speech_rms / (noise_rms * (10.0 ** (snr_db / 20.0)))
    return np.clip(speech + gain * noise_seg, -1.0, 1.0).astype(np.float32)


def vtlp_constants(device):
    mel_min = 2595.0 * math.log10(1.0 + 60.0 / 700.0)
    mel_max = 2595.0 * math.log10(1.0 + 7600.0 / 700.0)
    step = (mel_max - mel_min) / (BANDS + 1)
    centers_mel = np.linspace(mel_min, mel_max, BANDS + 2, dtype=np.float32)[1:-1]
    centers_hz = 700.0 * (10.0 ** (centers_mel / 2595.0) - 1.0)
    low_taper = np.exp(-np.arange(BANDS, dtype=np.float32) / 2.2)
    return (
        torch.from_numpy(centers_hz).to(device).view(1, 1, BANDS),
        float(centers_mel[0]),
        float(step),
        torch.from_numpy(low_taper).to(device).view(1, 1, BANDS),
    )


def augment_batch(ms, dct_t, mel_ramp, vtlp_hz, vtlp_c0, vtlp_step, low_taper, band_idx, time_idx):
    """Apply VTLP (+/-5.5%), SpecAugment, mic low-band rolloff, EQ tilt, and spectral noise."""
    b, t_steps, _ = ms.shape
    mel = ms[:, :, :BANDS]
    scalars = ms[:, :, BANDS:]

    do_warp = (torch.rand((b, 1, 1), device=ms.device) < 0.85).to(ms.dtype)
    warp = 1.0 + do_warp * (torch.rand((b, 1, 1), device=ms.device) - 0.5) * 0.11
    warped_mel = 2595.0 * torch.log10(1.0 + (vtlp_hz * warp) / 700.0)
    u = ((warped_mel - vtlp_c0) / vtlp_step).clamp(0.0, float(BANDS - 1))
    lo = u.floor().to(torch.long).expand(-1, t_steps, -1)
    hi = (lo + 1).clamp_max(BANDS - 1)
    frac = u - u.floor()
    mel = mel.gather(2, lo) * (1.0 - frac) + mel.gather(2, hi) * frac

    roll_mask = (torch.rand((b, 1, 1), device=ms.device) < 0.20).to(ms.dtype)
    roll = roll_mask * (-0.45 * torch.rand((b, 1, 1), device=ms.device)) * low_taper
    slope = (torch.rand((b, 1, 1), device=ms.device) - 0.5) * 0.65
    noise = torch.randn_like(mel) * 0.065
    mel = torch.clamp(mel + roll + slope * mel_ramp + noise, -4.0, 4.0)

    # Soft spectral attenuation (2 bands) + mild 20 ms attenuation without hard zeroing DCT edges.
    f0 = torch.randint(0, BANDS - 2, (b, 1, 1), device=ms.device)
    do_f = torch.rand((b, 1, 1), device=ms.device) < 0.25
    f_mask = do_f & (band_idx >= f0) & (band_idx < f0 + 2)
    mel = mel * (1.0 - 0.65 * f_mask.to(ms.dtype))
    t0 = torch.randint(0, max(1, t_steps - 3), (b, 1, 1), device=ms.device)
    do_t = torch.rand((b, 1, 1), device=ms.device) < 0.10
    t_slice = time_idx[:, :t_steps]
    t_mask = do_t & (t_slice >= t0) & (t_slice < t0 + 2)
    mel = mel * (1.0 - 0.50 * t_mask.to(ms.dtype))

    cep = mel @ dct_t
    prev2 = torch.cat((cep[:, :1, :], cep[:, :1, :], cep[:, :-2, :]), dim=1)
    dcep = 0.5 * (cep - prev2)
    return torch.cat((mel, cep, dcep, scalars), dim=-1)
