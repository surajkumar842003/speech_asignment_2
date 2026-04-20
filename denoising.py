"""
Task 1.3 – Denoising & Normalization
Spectral Subtraction + Wiener filtering for classroom noise/reverb removal.
All processing done in PyTorch.
"""
import torch
import torchaudio
import numpy as np
from audio_io import load_audio, save_audio
from config import (
    DEVICE, SAMPLE_RATE,
    DENOISE_N_FFT, DENOISE_HOP_LENGTH, DENOISE_WIN_LENGTH,
    DENOISE_NOISE_FRAMES
)


class SpectralSubtractor:
    """
    Spectral subtraction denoiser.
    Estimates noise PSD from the first N frames (assumed silence/noise-only),
    then subtracts it from each frame with spectral flooring.
    """

    def __init__(
        self,
        n_fft: int = DENOISE_N_FFT,
        hop_length: int = DENOISE_HOP_LENGTH,
        win_length: int = DENOISE_WIN_LENGTH,
        noise_frames: int = DENOISE_NOISE_FRAMES,
        oversubtraction: float = 1.0,
        spectral_floor: float = 0.002,
    ):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.noise_frames = noise_frames
        self.oversubtraction = oversubtraction
        self.spectral_floor = spectral_floor
        self.window = torch.hann_window(win_length).to(DEVICE)

    def _stft(self, waveform: torch.Tensor) -> torch.Tensor:
        """Compute complex STFT."""
        return torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
        )

    def _istft(self, spec: torch.Tensor, length: int) -> torch.Tensor:
        """Inverse STFT."""
        return torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            length=length,
        )

    def estimate_noise(self, stft_complex: torch.Tensor) -> torch.Tensor:
        """Estimate noise power spectrum from initial frames."""
        noise_spec = stft_complex[:, :self.noise_frames]  # (freq, noise_frames)
        noise_power = (noise_spec.abs() ** 2).mean(dim=1)  # (freq,)
        return noise_power

    def subtract(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Apply spectral subtraction to a 1-D waveform tensor.
        Returns denoised waveform.
        """
        waveform = waveform.to(DEVICE)
        original_length = waveform.shape[-1]

        # STFT
        stft_complex = self._stft(waveform)   # (freq_bins, time_frames)
        magnitude = stft_complex.abs()
        phase = stft_complex.angle()

        # Noise estimation
        noise_power = self.estimate_noise(stft_complex)

        # Spectral subtraction with flooring
        signal_power = magnitude ** 2
        clean_power = signal_power - self.oversubtraction * noise_power.unsqueeze(1)
        floor = self.spectral_floor * noise_power.unsqueeze(1)
        clean_power = torch.max(clean_power, floor)

        clean_magnitude = torch.sqrt(clean_power)

        # Reconstruct with original phase
        clean_stft = clean_magnitude * torch.exp(1j * phase)

        # Inverse STFT
        clean_waveform = self._istft(clean_stft, original_length)
        return clean_waveform


class WienerFilter:
    """
    Wiener filter for additional noise suppression after spectral subtraction.
    H(f) = |S(f)|^2 / (|S(f)|^2 + |N(f)|^2)
    """

    def __init__(
        self,
        n_fft: int = DENOISE_N_FFT,
        hop_length: int = DENOISE_HOP_LENGTH,
        win_length: int = DENOISE_WIN_LENGTH,
        noise_frames: int = DENOISE_NOISE_FRAMES,
    ):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.noise_frames = noise_frames
        self.window = torch.hann_window(win_length).to(DEVICE)

    def apply(self, waveform: torch.Tensor) -> torch.Tensor:
        waveform = waveform.to(DEVICE)
        original_length = waveform.shape[-1]

        stft_complex = torch.stft(
            waveform, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.win_length, window=self.window, return_complex=True
        )

        magnitude = stft_complex.abs()
        phase = stft_complex.angle()

        # Noise PSD
        noise_power = (magnitude[:, :self.noise_frames] ** 2).mean(dim=1)
        signal_power = magnitude ** 2

        # Wiener gain
        gain = signal_power / (signal_power + noise_power.unsqueeze(1) + 1e-10)
        gain = torch.clamp(gain, min=0.0, max=1.0)

        clean_magnitude = magnitude * gain
        clean_stft = clean_magnitude * torch.exp(1j * phase)

        clean_waveform = torch.istft(
            clean_stft, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.win_length, window=self.window, length=original_length
        )
        return clean_waveform


def denoise_audio(
    input_path: str,
    output_path: str,
    use_wiener: bool = True,
) -> torch.Tensor:
    """
    Full denoising pipeline: load → spectral subtraction → Wiener → normalize → save.
    """
    # Load audio
    waveform, sr = load_audio(input_path)
    if sr != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE).to(DEVICE)
        waveform = resampler(waveform.to(DEVICE))
    waveform = waveform.mean(dim=0)  # mono

    # Stage 1: Spectral subtraction
    subtractor = SpectralSubtractor()
    clean = subtractor.subtract(waveform)

    # Stage 2: Wiener filter (optional second pass)
    if use_wiener:
        wiener = WienerFilter()
        clean = wiener.apply(clean)

    # Normalize to [-1, 1]
    clean = clean / (clean.abs().max() + 1e-8)

    # Save
    save_audio(output_path, clean.unsqueeze(0).cpu(), SAMPLE_RATE)
    print(f"[Denoising] Saved denoised audio to {output_path}")
    return clean


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python denoising.py <input.wav> <output.wav>")
    else:
        denoise_audio(sys.argv[1], sys.argv[2])
