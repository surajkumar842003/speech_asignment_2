"""
Task 4.1 – Anti-Spoofing Classifier (Countermeasure)
LFCC-based CNN classifier for detecting spoofed/synthetic speech.
Classifies audio as 'Bona Fide' (real human) or 'Spoof' (synthetic).
Evaluated using Equal Error Rate (EER).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve
from audio_io import load_audio
from config import (
    DEVICE, SAMPLE_RATE, LFCC_N_FILTERS, LFCC_N_COEFFS,
    CM_HIDDEN_DIM, CM_EPOCHS, CM_LR, MODELS_DIR
)
import os


# ─── LFCC Feature Extraction ────────────────────────────
class LFCCExtractor:
    """
    Linear Frequency Cepstral Coefficients (LFCC) extractor.
    Unlike MFCC (which uses mel-scale), LFCC uses linearly-spaced filterbanks,
    which captures high-frequency artifacts typical of synthetic speech.
    """

    def __init__(
        self,
        sr: int = SAMPLE_RATE,
        n_fft: int = 512,
        hop_length: int = 160,
        n_filters: int = LFCC_N_FILTERS,
        n_coeffs: int = LFCC_N_COEFFS,
    ):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_filters = n_filters
        self.n_coeffs = n_coeffs

        # Build linear filterbank
        self.filterbank = self._build_linear_filterbank().to(DEVICE)

    def _build_linear_filterbank(self) -> torch.Tensor:
        """
        Build linearly-spaced triangular filterbank.
        Returns: (n_filters, n_fft//2 + 1) tensor
        """
        n_freqs = self.n_fft // 2 + 1
        freqs = torch.linspace(0, self.sr / 2, n_freqs)

        # Linear spacing of filter center frequencies
        f_min = 0
        f_max = self.sr / 2
        centers = torch.linspace(f_min, f_max, self.n_filters + 2)

        filterbank = torch.zeros(self.n_filters, n_freqs)

        for i in range(self.n_filters):
            f_left = centers[i]
            f_center = centers[i + 1]
            f_right = centers[i + 2]

            # Rising slope
            mask_rise = (freqs >= f_left) & (freqs <= f_center)
            if f_center > f_left:
                filterbank[i][mask_rise] = (freqs[mask_rise] - f_left) / (f_center - f_left)

            # Falling slope
            mask_fall = (freqs > f_center) & (freqs <= f_right)
            if f_right > f_center:
                filterbank[i][mask_fall] = (f_right - freqs[mask_fall]) / (f_right - f_center)

        return filterbank

    def extract(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract LFCC features from waveform.

        Input:  waveform (T,) or (1, T)
        Output: lfcc (n_coeffs, num_frames)
        """
        waveform = waveform.to(DEVICE)
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)

        # STFT
        window = torch.hann_window(self.n_fft).to(DEVICE)
        stft = torch.stft(
            waveform, n_fft=self.n_fft, hop_length=self.hop_length,
            window=window, return_complex=True
        )
        power = stft.abs() ** 2  # (n_fft//2+1, T)

        # Apply linear filterbank
        filter_energies = torch.matmul(self.filterbank, power)  # (n_filters, T)
        log_energies = torch.log(filter_energies + 1e-10)

        # DCT (using manual computation since torch doesn't have dct)
        lfcc = self._dct(log_energies)[:self.n_coeffs]

        # Add deltas and double deltas
        delta = self._compute_delta(lfcc)
        delta_delta = self._compute_delta(delta)

        # Stack: (3 * n_coeffs, T)
        features = torch.cat([lfcc, delta, delta_delta], dim=0)
        return features

    def _dct(self, x: torch.Tensor) -> torch.Tensor:
        """Discrete Cosine Transform (Type-II)."""
        N = x.shape[0]
        n = torch.arange(N, dtype=torch.float, device=x.device)
        k = torch.arange(N, dtype=torch.float, device=x.device)
        # DCT-II matrix
        dct_matrix = torch.cos(
            np.pi * k.unsqueeze(1) * (2 * n.unsqueeze(0) + 1) / (2 * N)
        )
        return torch.matmul(dct_matrix, x)

    def _compute_delta(self, features: torch.Tensor, N: int = 2) -> torch.Tensor:
        """Compute delta (first derivative) features."""
        T = features.shape[1]
        padded = F.pad(features, (N, N), mode='replicate')
        delta = torch.zeros_like(features)
        denom = 2 * sum(n**2 for n in range(1, N+1))
        for n in range(1, N+1):
            delta += n * (padded[:, N+n:N+n+T] - padded[:, N-n:N-n+T])
        return delta / denom


# ─── CQCC Feature Extraction ────────────────────────────
class CQCCExtractor:
    """
    Constant-Q Cepstral Coefficients (CQCC) extractor.
    Uses constant-Q transform instead of STFT for better frequency resolution
    at low frequencies, useful for detecting synthetic speech artifacts.
    """

    def __init__(
        self,
        sr: int = SAMPLE_RATE,
        hop_length: int = 512,
        n_bins: int = 96,
        bins_per_octave: int = 12,
        n_coeffs: int = LFCC_N_COEFFS,
    ):
        self.sr = sr
        self.hop_length = hop_length
        self.n_bins = n_bins
        self.bins_per_octave = bins_per_octave
        self.n_coeffs = n_coeffs

    def extract(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract CQCC features.
        Uses approximate CQT via filterbank approach.
        """
        waveform = waveform.to(DEVICE)
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)

        # Compute STFT as basis
        n_fft = 2048
        window = torch.hann_window(n_fft).to(DEVICE)
        stft = torch.stft(
            waveform, n_fft=n_fft, hop_length=self.hop_length,
            window=window, return_complex=True
        )
        power = stft.abs() ** 2

        # Build CQ-like filterbank (geometric spacing)
        fmin = 32.7  # C1
        n_freqs = power.shape[0]
        freqs = torch.linspace(0, self.sr / 2, n_freqs, device=DEVICE)

        cq_fb = torch.zeros(self.n_bins, n_freqs, device=DEVICE)
        for k in range(self.n_bins):
            f_center = fmin * (2.0 ** (k / self.bins_per_octave))
            bandwidth = f_center * (2.0 ** (1.0 / self.bins_per_octave) - 1)
            # Gaussian window in frequency domain
            cq_fb[k] = torch.exp(-0.5 * ((freqs - f_center) / (bandwidth / 2 + 1e-6)) ** 2)

        # Apply CQ filterbank
        cq_spec = torch.matmul(cq_fb, power)
        log_cq = torch.log(cq_spec + 1e-10)

        # Uniform resampling (CQ bins → linear spacing)
        resampled = F.interpolate(
            log_cq.unsqueeze(0), size=log_cq.shape[1], mode='linear', align_corners=True
        ).squeeze(0)

        # DCT
        N = resampled.shape[0]
        n = torch.arange(N, dtype=torch.float, device=DEVICE)
        k = torch.arange(min(self.n_coeffs, N), dtype=torch.float, device=DEVICE)
        dct_matrix = torch.cos(
            np.pi * k.unsqueeze(1) * (2 * n.unsqueeze(0) + 1) / (2 * N)
        )
        cqcc = torch.matmul(dct_matrix, resampled)

        return cqcc


# ─── Anti-Spoofing CNN Classifier ────────────────────────
class AntiSpoofingCNN(nn.Module):
    """
    CNN-based countermeasure classifier for anti-spoofing.
    Takes LFCC features as input and predicts bona fide vs spoof.
    """

    def __init__(self, input_channels=60, hidden_dim=CM_HIDDEN_DIM):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=(5, 5), padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),  # Binary: bona fide (0) vs spoof (1)
        )

    def forward(self, lfcc: torch.Tensor) -> torch.Tensor:
        """
        Input: lfcc (batch, channels, freq, time) or (batch, freq, time)
        Output: logits (batch, 1)
        """
        if lfcc.dim() == 3:
            lfcc = lfcc.unsqueeze(1)  # Add channel dim
        x = self.features(lfcc)
        logits = self.classifier(x)
        return logits

    def predict(self, lfcc: torch.Tensor) -> tuple:
        """Returns (prediction, score)."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(lfcc)
            scores = torch.sigmoid(logits).squeeze()
            preds = (scores > 0.5).long()
        return preds, scores


# ─── Dataset ─────────────────────────────────────────────
class SpoofDataset(Dataset):
    """
    Dataset for anti-spoofing training.
    Each item: (audio_path, label) where label=0 for bona fide, 1 for spoof.
    """

    def __init__(self, audio_paths, labels, max_length=64000):
        self.audio_paths = audio_paths
        self.labels = labels
        self.max_length = max_length
        self.lfcc_extractor = LFCCExtractor()

    def __len__(self):
        return len(self.audio_paths)

    def __getitem__(self, idx):
        waveform, sr = load_audio(self.audio_paths[idx])
        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
        waveform = waveform.mean(dim=0)

        # Truncate/pad
        if len(waveform) > self.max_length:
            start = np.random.randint(0, len(waveform) - self.max_length)
            waveform = waveform[start:start + self.max_length]
        elif len(waveform) < self.max_length:
            waveform = F.pad(waveform, (0, self.max_length - len(waveform)))

        lfcc = self.lfcc_extractor.extract(waveform)
        label = self.labels[idx]
        return lfcc, torch.tensor(label, dtype=torch.float)


# ─── Training & Evaluation ──────────────────────────────
def compute_eer(labels: np.ndarray, scores: np.ndarray) -> tuple:
    """
    Compute Equal Error Rate (EER).

    EER is the point where FAR == FRR on the ROC curve.

    Returns: (eer, threshold)
    """
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr

    # Find the threshold where FPR ≈ FNR
    abs_diff = np.abs(fpr - fnr)
    min_idx = np.argmin(abs_diff)

    eer = (fpr[min_idx] + fnr[min_idx]) / 2
    threshold = thresholds[min_idx]

    return eer, threshold


def train_anti_spoofing(
    train_loader: DataLoader,
    val_loader: DataLoader = None,
    epochs: int = CM_EPOCHS,
    lr: float = CM_LR,
) -> AntiSpoofingCNN:
    """Train the anti-spoofing classifier."""
    model = AntiSpoofingCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    best_eer = 1.0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for lfcc, labels in train_loader:
            lfcc = lfcc.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(lfcc).squeeze()
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Evaluate
        if val_loader is not None:
            eer, threshold = evaluate_anti_spoofing(model, val_loader)
            print(
                f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | "
                f"EER: {eer:.4f} | Threshold: {threshold:.4f}"
            )
            if eer < best_eer:
                best_eer = eer
                torch.save(
                    model.state_dict(),
                    os.path.join(MODELS_DIR, "anti_spoofing_best.pt"),
                )
        else:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f}")

    return model


def evaluate_anti_spoofing(
    model: AntiSpoofingCNN, loader: DataLoader
) -> tuple:
    """Evaluate anti-spoofing model and return EER."""
    model.eval()
    all_labels = []
    all_scores = []

    with torch.no_grad():
        for lfcc, labels in loader:
            lfcc = lfcc.to(DEVICE)
            logits = model(lfcc).squeeze()
            scores = torch.sigmoid(logits).cpu().numpy()
            all_scores.extend(scores.flatten())
            all_labels.extend(labels.numpy().flatten())

    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)

    eer, threshold = compute_eer(all_labels, all_scores)
    return eer, threshold


if __name__ == "__main__":
    # Test LFCC extraction
    print("Testing LFCC extraction...")
    extractor = LFCCExtractor()
    dummy_wav = torch.randn(SAMPLE_RATE * 3).to(DEVICE)
    lfcc = extractor.extract(dummy_wav)
    print(f"LFCC shape: {lfcc.shape}")  # (60, T) = (3*20, T)

    # Test CQCC extraction
    print("\nTesting CQCC extraction...")
    cqcc_ext = CQCCExtractor()
    cqcc = cqcc_ext.extract(dummy_wav)
    print(f"CQCC shape: {cqcc.shape}")

    # Test classifier
    print("\nTesting anti-spoofing classifier...")
    model = AntiSpoofingCNN().to(DEVICE)
    dummy_lfcc = torch.randn(2, 60, 300).to(DEVICE)
    out = model(dummy_lfcc)
    print(f"Classifier output shape: {out.shape}")
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Test EER computation
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.3, 0.4, 0.6, 0.8, 0.9])
    eer, thr = compute_eer(labels, scores)
    print(f"\nEER: {eer:.4f}, Threshold: {thr:.4f}")
