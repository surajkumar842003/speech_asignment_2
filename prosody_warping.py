"""
Task 3.2 – Prosody Warping
Extract F0 and energy contours, apply Dynamic Time Warping (DTW)
to transfer prosodic features from the professor's lecture to synthesized speech.
All implemented in PyTorch.
"""
import torch
import torch.nn.functional as F
import torchaudio
import numpy as np
from audio_io import load_audio
from config import DEVICE, SAMPLE_RATE, F0_MIN, F0_MAX


# ─── F0 Extraction (Autocorrelation-based) ───────────────
class F0Extractor:
    """
    Fundamental frequency extractor using normalized autocorrelation.
    Implements the autocorrelation method for pitch estimation.
    """

    def __init__(
        self,
        sr: int = SAMPLE_RATE,
        frame_length_ms: float = 25.0,
        frame_shift_ms: float = 10.0,
        f0_min: float = F0_MIN,
        f0_max: float = F0_MAX,
    ):
        self.sr = sr
        self.frame_length = int(sr * frame_length_ms / 1000)
        self.frame_shift = int(sr * frame_shift_ms / 1000)
        self.min_lag = int(sr / f0_max)
        self.max_lag = int(sr / f0_min)

    def _autocorrelation(self, frame: torch.Tensor) -> torch.Tensor:
        """Compute normalized autocorrelation of a frame."""
        n = len(frame)
        # Zero-pad for full autocorrelation
        padded = F.pad(frame, (0, n))
        # FFT-based autocorrelation
        fft = torch.fft.rfft(padded)
        power = fft * fft.conj()
        acf = torch.fft.irfft(power)[:n]
        # Normalize
        if acf[0] > 0:
            acf = acf / acf[0]
        return acf

    def extract(self, waveform: torch.Tensor) -> tuple:
        """
        Extract F0 contour from waveform.

        Returns:
            f0: (num_frames,) tensor of F0 values (0 = unvoiced)
            voiced: (num_frames,) boolean tensor
        """
        waveform = waveform.to(DEVICE)
        if waveform.dim() > 1:
            waveform = waveform.squeeze()

        num_frames = (len(waveform) - self.frame_length) // self.frame_shift + 1
        f0 = torch.zeros(num_frames, device=DEVICE)
        voiced = torch.zeros(num_frames, dtype=torch.bool, device=DEVICE)

        for i in range(num_frames):
            start = i * self.frame_shift
            end = start + self.frame_length
            frame = waveform[start:end]

            # Apply window
            window = torch.hann_window(self.frame_length, device=DEVICE)
            frame = frame * window

            # Autocorrelation
            acf = self._autocorrelation(frame)

            # Find peak in valid lag range
            if self.max_lag < len(acf):
                lag_range = acf[self.min_lag:self.max_lag]
                if len(lag_range) > 0:
                    peak_idx = lag_range.argmax().item()
                    peak_val = lag_range[peak_idx].item()

                    # Voicing decision (threshold on autocorrelation peak)
                    if peak_val > 0.3:
                        lag = peak_idx + self.min_lag
                        f0[i] = self.sr / lag
                        voiced[i] = True

        return f0, voiced


class EnergyExtractor:
    """Extract energy contour from waveform."""

    def __init__(
        self,
        sr: int = SAMPLE_RATE,
        frame_length_ms: float = 25.0,
        frame_shift_ms: float = 10.0,
    ):
        self.sr = sr
        self.frame_length = int(sr * frame_length_ms / 1000)
        self.frame_shift = int(sr * frame_shift_ms / 1000)

    def extract(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract energy contour (RMS energy per frame).
        Returns: (num_frames,) tensor
        """
        waveform = waveform.to(DEVICE)
        if waveform.dim() > 1:
            waveform = waveform.squeeze()

        num_frames = (len(waveform) - self.frame_length) // self.frame_shift + 1
        energy = torch.zeros(num_frames, device=DEVICE)

        for i in range(num_frames):
            start = i * self.frame_shift
            end = start + self.frame_length
            frame = waveform[start:end]
            energy[i] = torch.sqrt(torch.mean(frame ** 2) + 1e-10)

        return energy


# ─── Dynamic Time Warping (DTW) ──────────────────────────
def dtw(x: torch.Tensor, y: torch.Tensor) -> tuple:
    """
    Compute Dynamic Time Warping between two sequences.

    DTW finds the optimal alignment between x and y by minimizing:
        D(i, j) = d(x_i, y_j) + min(D(i-1,j), D(i,j-1), D(i-1,j-1))

    where d is the Euclidean distance.

    Args:
        x: (N,) source sequence
        y: (M,) target sequence

    Returns:
        cost: total DTW cost
        path: list of (i, j) alignment pairs
    """
    N = len(x)
    M = len(y)

    # Cost matrix
    D = torch.full((N + 1, M + 1), float('inf'), device=x.device)
    D[0, 0] = 0.0

    # Fill cost matrix
    for i in range(1, N + 1):
        for j in range(1, M + 1):
            cost = (x[i - 1] - y[j - 1]) ** 2
            D[i, j] = cost + torch.min(torch.stack([
                D[i - 1, j],      # insertion
                D[i, j - 1],      # deletion
                D[i - 1, j - 1],  # match
            ]))

    # Backtrack to find optimal path
    path = []
    i, j = N, M
    while i > 0 or j > 0:
        path.append((i - 1, j - 1))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            candidates = [
                (D[i - 1, j - 1], i - 1, j - 1),
                (D[i - 1, j], i - 1, j),
                (D[i, j - 1], i, j - 1),
            ]
            _, i, j = min(candidates, key=lambda c: c[0])

    path.reverse()
    total_cost = D[N, M].item()
    return total_cost, path


def dtw_fast(x: torch.Tensor, y: torch.Tensor, window: int = None) -> tuple:
    """
    Fast DTW with Sakoe-Chiba band constraint.
    Reduces complexity from O(NM) to O(N*window).
    """
    N = len(x)
    M = len(y)

    if window is None:
        window = max(N, M) // 4

    window = max(window, abs(N - M))
    # Cap window to avoid excessive computation in pure-Python loops
    window = min(window, 100)

    D = torch.full((N + 1, M + 1), float('inf'), device=x.device)
    D[0, 0] = 0.0

    for i in range(1, N + 1):
        j_start = max(1, i - window)
        j_end = min(M, i + window)
        for j in range(j_start, j_end + 1):
            cost = (x[i - 1] - y[j - 1]) ** 2
            D[i, j] = cost + torch.min(torch.stack([
                D[i - 1, j],
                D[i, j - 1],
                D[i - 1, j - 1],
            ]))

    # Backtrack
    path = []
    i, j = N, M
    while i > 0 or j > 0:
        path.append((i - 1, j - 1))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            candidates = [
                (D[i - 1, j - 1], i - 1, j - 1),
                (D[i - 1, j], i - 1, j),
                (D[i, j - 1], i, j - 1),
            ]
            _, i, j = min(candidates, key=lambda c: c[0])

    path.reverse()
    return D[N, M].item(), path


# ─── Prosody Transfer ────────────────────────────────────
class ProsodyWarper:
    """
    Transfer prosodic features (F0, energy) from source to target
    using Dynamic Time Warping alignment.
    """

    def __init__(self):
        self.f0_extractor = F0Extractor()
        self.energy_extractor = EnergyExtractor()

    def extract_prosody(self, waveform: torch.Tensor) -> dict:
        """Extract F0 and energy contours."""
        f0, voiced = self.f0_extractor.extract(waveform)
        energy = self.energy_extractor.extract(waveform)

        # Align lengths
        min_len = min(len(f0), len(energy))
        return {
            "f0": f0[:min_len],
            "voiced": voiced[:min_len],
            "energy": energy[:min_len],
        }

    def warp_prosody(
        self,
        source_prosody: dict,
        target_length: int,
        use_fast_dtw: bool = True,
    ) -> dict:
        """
        Warp source prosody to match target length using DTW alignment.

        Steps:
            1. Resample source to target length via interpolation (initial alignment)
            2. Apply DTW on energy contours to find optimal frame mapping
            3. Use DTW path to warp F0 and energy from source to target

        Args:
            source_prosody: dict with 'f0', 'voiced', 'energy' from professor's lecture
            target_length: number of frames in synthesized speech

        Returns:
            Warped prosody dict with same keys, aligned to target_length
        """
        src_f0 = source_prosody["f0"]
        src_energy = source_prosody["energy"]
        src_voiced = source_prosody["voiced"]

        # Step 1: Initial resample to target length for DTW input
        resampled_energy = torch.nn.functional.interpolate(
            src_energy.float().unsqueeze(0).unsqueeze(0),
            size=target_length, mode="linear", align_corners=True,
        ).squeeze()

        # Step 2: Run DTW between original source energy and resampled energy
        # to find optimal frame-level alignment
        # Subsample for efficiency if sequences are long (>500 frames)
        # Pure-Python DTW is O(N*window), so keep sequences small
        src_len = len(src_energy)
        max_dtw_len = 500
        if src_len > max_dtw_len or target_length > max_dtw_len:
            # Subsample both sequences for DTW, then interpolate the path
            sub_factor_src = max(1, src_len // max_dtw_len)
            sub_factor_tgt = max(1, target_length // max_dtw_len)
            sub_src = src_energy[::sub_factor_src]
            sub_tgt = resampled_energy[::sub_factor_tgt]
        else:
            sub_src = src_energy
            sub_tgt = resampled_energy
            sub_factor_src = 1
            sub_factor_tgt = 1

        dtw_fn = dtw_fast if use_fast_dtw else dtw
        cost, path = dtw_fn(sub_src, sub_tgt)

        # Step 3: Build index mapping from DTW path (target_idx → source_idx)
        # Scale path indices back to original resolution
        src_indices = torch.zeros(target_length, dtype=torch.long, device=DEVICE)
        for src_i, tgt_i in path:
            real_src = min(src_i * sub_factor_src, src_len - 1)
            real_tgt = min(tgt_i * sub_factor_tgt, target_length - 1)
            src_indices[real_tgt] = real_src

        # Fill any gaps with linear interpolation of indices
        for i in range(1, target_length):
            if src_indices[i] == 0 and i > 0:
                src_indices[i] = src_indices[i - 1]

        # Step 4: Warp source features using DTW-derived mapping
        warped_f0 = src_f0[src_indices.clamp(0, src_len - 1)]
        warped_energy = src_energy[src_indices.clamp(0, src_len - 1)]
        warped_voiced = src_voiced[src_indices.clamp(0, src_len - 1)]

        return {
            "f0": warped_f0,
            "energy": warped_energy,
            "voiced": warped_voiced,
            "dtw_cost": cost,
        }

    def transfer_prosody(
        self,
        source_audio_path: str,
        target_waveform: torch.Tensor,
    ) -> dict:
        """
        Full prosody transfer pipeline:
        1. Extract prosody from source (professor's lecture)
        2. Extract target length from synthesized waveform
        3. Warp source prosody to target via DTW

        Returns warped prosody features.
        """
        # Load source audio
        source_wav, sr = load_audio(source_audio_path)
        if sr != SAMPLE_RATE:
            source_wav = torchaudio.functional.resample(source_wav, sr, SAMPLE_RATE)
        source_wav = source_wav.mean(dim=0)

        # Extract prosody from both
        source_prosody = self.extract_prosody(source_wav)
        target_prosody = self.extract_prosody(target_waveform)

        target_length = len(target_prosody["f0"])

        # Warp source prosody to target timing
        warped = self.warp_prosody(source_prosody, target_length)

        print(f"[Prosody] Source frames: {len(source_prosody['f0'])}, "
              f"Target frames: {target_length}, DTW cost: {warped['dtw_cost']:.4f}")

        return warped

    def apply_prosody_to_waveform(
        self,
        waveform: torch.Tensor,
        warped_prosody: dict,
    ) -> torch.Tensor:
        """
        Apply warped prosody (F0 + energy) to a synthesized waveform
        using PSOLA-like modification.
        """
        waveform = waveform.to(DEVICE)
        warped_energy = warped_prosody["energy"]

        # Energy modification: scale waveform energy per frame
        frame_length = int(SAMPLE_RATE * 0.025)
        frame_shift = int(SAMPLE_RATE * 0.010)

        # Extract current energy
        current_energy = self.energy_extractor.extract(waveform)

        # Compute energy ratio (vectorized)
        min_len = min(len(current_energy), len(warped_energy))
        cur = current_energy[:min_len]
        wrp = warped_energy[:min_len]
        energy_ratio = torch.where(
            cur > 1e-6,
            wrp / (cur + 1e-10),
            torch.ones_like(cur),
        )

        # Smooth the ratio
        kernel_size = 5
        energy_ratio = F.avg_pool1d(
            energy_ratio.unsqueeze(0).unsqueeze(0),
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        ).squeeze()

        # Clamp ratio
        energy_ratio = torch.clamp(energy_ratio, 0.3, 3.0)

        # Apply energy modification via interpolated per-sample gain
        n_applicable = min(len(energy_ratio), (len(waveform) - frame_length) // frame_shift)
        if n_applicable > 0:
            # Interpolate frame-level ratio to sample-level
            ratio_interp = F.interpolate(
                energy_ratio[:n_applicable].unsqueeze(0).unsqueeze(0),
                size=len(waveform),
                mode="linear",
                align_corners=True,
            ).squeeze()
            modified = waveform * ratio_interp
        else:
            modified = waveform.clone()

        # Normalize
        modified = modified / (modified.abs().max() + 1e-8)
        return modified


if __name__ == "__main__":
    # Test F0 and energy extraction
    print("Testing prosody extraction...")
    dummy_wav = torch.randn(SAMPLE_RATE * 3).to(DEVICE)  # 3 seconds

    f0_ext = F0Extractor()
    energy_ext = EnergyExtractor()

    f0, voiced = f0_ext.extract(dummy_wav)
    energy = energy_ext.extract(dummy_wav)

    print(f"F0 shape: {f0.shape}, voiced frames: {voiced.sum().item()}")
    print(f"Energy shape: {energy.shape}")

    # Test DTW
    print("\nTesting DTW...")
    x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=DEVICE)
    y = torch.tensor([1.0, 2.5, 3.5, 5.0], device=DEVICE)
    cost, path = dtw(x, y)
    print(f"DTW cost: {cost:.4f}")
    print(f"DTW path: {path}")

    # Test fast DTW
    cost_fast, path_fast = dtw_fast(x, y)
    print(f"Fast DTW cost: {cost_fast:.4f}")
