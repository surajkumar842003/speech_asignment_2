"""
Task 1.1 – Multi-Head Language Identification (LID)
Frame-level CNN + Multi-Head Attention classifier for English vs Hindi.
Operates on mel-spectrogram frames. Target F1 ≥ 0.85.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from audio_io import load_audio
from config import (
    DEVICE, SAMPLE_RATE, LID_N_MELS, LID_FRAME_LENGTH, LID_FRAME_SHIFT,
    LID_NUM_CLASSES, LID_HIDDEN_DIM, LID_NUM_HEADS, LID_NUM_LAYERS,
    LID_EPOCHS, LID_BATCH_SIZE, LID_LR, LID_LABELS, MODELS_DIR
)
import os


# ─── Feature Extraction ─────────────────────────────────
class MelFeatureExtractor:
    """Extract mel-spectrogram features for LID."""

    def __init__(self, sr=SAMPLE_RATE, n_mels=LID_N_MELS, n_fft=512, hop_length=160):
        self.sr = sr
        self.n_mels = n_mels
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        ).to(DEVICE)

    def extract(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract log-mel spectrogram.
        Input:  waveform (T,)
        Output: features (n_mels, num_frames)
        """
        waveform = waveform.to(DEVICE)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        mel = self.mel_transform(waveform)
        log_mel = torch.log(mel + 1e-9)
        return log_mel.squeeze(0)  # (n_mels, num_frames)


# ─── Model ───────────────────────────────────────────────
class ConvBlock(nn.Module):
    """Convolutional block with BatchNorm and ReLU."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride, padding)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class MultiHeadLIDModel(nn.Module):
    """
    Multi-Head Language Identification Model.
    Architecture:
        1. CNN encoder: extracts local spectral patterns
        2. Multi-head self-attention: captures temporal dependencies
        3. Frame-level classifier: per-frame language prediction
    """

    def __init__(
        self,
        n_mels=LID_N_MELS,
        hidden_dim=LID_HIDDEN_DIM,
        num_heads=LID_NUM_HEADS,
        num_layers=LID_NUM_LAYERS,
        num_classes=LID_NUM_CLASSES,
        dropout=0.1,
    ):
        super().__init__()

        # CNN encoder
        self.cnn = nn.Sequential(
            ConvBlock(n_mels, 128, kernel_size=5, padding=2),
            ConvBlock(128, 128, kernel_size=3, padding=1),
            ConvBlock(128, hidden_dim, kernel_size=3, padding=1),
            nn.Dropout(dropout),
        )

        # Positional encoding
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout)

        # Multi-head self-attention layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Frame-level classifier head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, mel_features: torch.Tensor) -> torch.Tensor:
        """
        Input:  mel_features (batch, n_mels, num_frames)
        Output: logits (batch, num_frames, num_classes)
        """
        # CNN: (batch, n_mels, T) → (batch, hidden_dim, T)
        x = self.cnn(mel_features)

        # Transpose for transformer: (batch, T, hidden_dim)
        x = x.transpose(1, 2)

        # Positional encoding + Multi-head attention
        x = self.pos_encoder(x)
        x = self.transformer(x)

        # Frame-level classification
        logits = self.classifier(x)  # (batch, T, num_classes)
        return logits

    def predict_frames(self, waveform: torch.Tensor) -> torch.Tensor:
        """Predict language labels per frame from raw waveform."""
        self.eval()
        extractor = MelFeatureExtractor()
        with torch.no_grad():
            mel = extractor.extract(waveform)  # (n_mels, T)
            mel = mel.unsqueeze(0)  # (1, n_mels, T)
            logits = self.forward(mel)  # (1, T, 2)
            preds = logits.argmax(dim=-1).squeeze(0)  # (T,)
        return preds


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 100000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        pe = self._make_pe(max_len, d_model)
        self.register_buffer("pe", pe)

    @staticmethod
    def _make_pe(max_len: int, d_model: int) -> torch.Tensor:
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            self.pe = self._make_pe(seq_len + 1000, self.d_model).to(x.device)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


# ─── Dataset ─────────────────────────────────────────────
class LIDDataset(Dataset):
    """
    Dataset for LID training.
    Expects a list of (waveform_path, frame_labels_path) tuples.
    frame_labels: numpy array of shape (num_frames,) with 0=English, 1=Hindi.
    """

    def __init__(self, audio_paths, label_paths, max_frames=500):
        self.audio_paths = audio_paths
        self.label_paths = label_paths
        self.max_frames = max_frames
        self.extractor = MelFeatureExtractor()

    def __len__(self):
        return len(self.audio_paths)

    def __getitem__(self, idx):
        waveform, sr = load_audio(self.audio_paths[idx])
        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
        waveform = waveform.mean(dim=0)

        mel = self.extractor.extract(waveform)  # (n_mels, T)
        labels = np.load(self.label_paths[idx])
        labels = torch.from_numpy(labels).long()

        # Truncate or pad to max_frames
        T = mel.shape[1]
        if T > self.max_frames:
            mel = mel[:, :self.max_frames]
            labels = labels[:self.max_frames]
        elif T < self.max_frames:
            pad_len = self.max_frames - T
            mel = F.pad(mel, (0, pad_len))
            labels = F.pad(labels, (0, pad_len), value=-1)  # -1 = ignore

        return mel, labels


class SyntheticLIDDataset(Dataset):
    """
    Generate synthetic LID training data by concatenating
    segments of English and Hindi audio with random switching.
    """

    def __init__(self, english_wavs, hindi_wavs, num_samples=1000, max_frames=500):
        self.english_wavs = english_wavs
        self.hindi_wavs = hindi_wavs
        self.num_samples = num_samples
        self.max_frames = max_frames
        self.extractor = MelFeatureExtractor()

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        rng = np.random.RandomState(idx)
        segments = []
        labels = []
        total_frames = 0

        while total_frames < self.max_frames:
            lang = rng.randint(0, 2)  # 0=English, 1=Hindi
            wavs = self.english_wavs if lang == 0 else self.hindi_wavs

            if len(wavs) == 0:
                break

            wav_idx = rng.randint(0, len(wavs))
            waveform, sr = load_audio(wavs[wav_idx])
            if sr != SAMPLE_RATE:
                waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
            waveform = waveform.mean(dim=0)

            # Random segment length (0.5s to 3s)
            seg_len = int(rng.uniform(0.5, 3.0) * SAMPLE_RATE)
            if len(waveform) > seg_len:
                start = rng.randint(0, len(waveform) - seg_len)
                waveform = waveform[start:start + seg_len]

            mel = self.extractor.extract(waveform)  # (n_mels, T)
            n_frames = mel.shape[1]
            segments.append(mel)
            labels.extend([lang] * n_frames)
            total_frames += n_frames

        if len(segments) == 0:
            mel = torch.zeros(LID_N_MELS, self.max_frames).to(DEVICE)
            lab = torch.zeros(self.max_frames).long().to(DEVICE)
            return mel, lab

        mel = torch.cat(segments, dim=1)[:, :self.max_frames]
        lab = torch.tensor(labels[:self.max_frames]).long()

        # Pad if needed
        if mel.shape[1] < self.max_frames:
            pad_len = self.max_frames - mel.shape[1]
            mel = F.pad(mel, (0, pad_len))
            lab = F.pad(lab, (0, pad_len), value=-1)

        return mel, lab


# ─── Training ────────────────────────────────────────────
def train_lid_model(
    train_loader: DataLoader,
    val_loader: DataLoader = None,
    epochs: int = LID_EPOCHS,
    lr: float = LID_LR,
) -> MultiHeadLIDModel:
    """Train the LID model."""
    model = MultiHeadLIDModel().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)

    best_f1 = 0.0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        all_preds, all_labels = [], []

        for mel, labels in train_loader:
            mel = mel.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(mel)  # (B, T, C)
            logits_flat = logits.reshape(-1, LID_NUM_CLASSES)
            labels_flat = labels.reshape(-1)

            loss = criterion(logits_flat, labels_flat)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

            mask = labels_flat != -1
            preds = logits_flat.argmax(dim=-1)[mask].cpu().numpy()
            labs = labels_flat[mask].cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labs)

        scheduler.step()
        train_f1 = f1_score(all_labels, all_preds, average="macro")

        # Validation
        val_f1 = 0.0
        if val_loader is not None:
            val_f1 = evaluate_lid(model, val_loader)

        print(
            f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | "
            f"Train F1: {train_f1:.4f} | Val F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            save_path = os.path.join(MODELS_DIR, "lid_model_best.pt")
            torch.save(model.state_dict(), save_path)
            print(f"  → Saved best model (F1={best_f1:.4f})")

    return model


def evaluate_lid(model: MultiHeadLIDModel, loader: DataLoader) -> float:
    """Evaluate LID model and return macro F1 score."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for mel, labels in loader:
            mel = mel.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(mel)
            labels_flat = labels.reshape(-1)
            preds_flat = logits.reshape(-1, LID_NUM_CLASSES).argmax(dim=-1)

            mask = labels_flat != -1
            all_preds.extend(preds_flat[mask].cpu().numpy())
            all_labels.extend(labels_flat[mask].cpu().numpy())

    f1 = f1_score(all_labels, all_preds, average="macro")
    print(classification_report(
        all_labels, all_preds,
        target_names=["English", "Hindi"]
    ))
    return f1


def get_switching_timestamps(
    frame_preds: torch.Tensor, hop_length: int = 160, sr: int = SAMPLE_RATE
) -> list:
    """
    Extract language switching timestamps from frame predictions.
    Returns list of (time_sec, from_lang, to_lang) tuples.
    """
    switches = []
    frame_duration = hop_length / sr

    # Move to CPU to avoid per-element CUDA sync
    preds_cpu = frame_preds.cpu().numpy()

    for i in range(1, len(preds_cpu)):
        if preds_cpu[i] != preds_cpu[i - 1]:
            time_sec = i * frame_duration
            from_lang = LID_LABELS[int(preds_cpu[i - 1])]
            to_lang = LID_LABELS[int(preds_cpu[i])]
            switches.append((time_sec, from_lang, to_lang))

    return switches


def load_lid_model(checkpoint_path: str = None) -> MultiHeadLIDModel:
    """Load a trained LID model."""
    if checkpoint_path is None:
        checkpoint_path = os.path.join(MODELS_DIR, "lid_model_best.pt")
    model = MultiHeadLIDModel().to(DEVICE)
    if os.path.exists(checkpoint_path):
        state = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
        # Remove positional encoding buffer from checkpoint (will be recomputed)
        state.pop("pos_encoder.pe", None)
        model.load_state_dict(state, strict=False)
        print(f"[LID] Loaded model from {checkpoint_path}")
    else:
        print(f"[LID] No checkpoint found at {checkpoint_path}, using random init")
    return model


if __name__ == "__main__":
    # Demo: create model and test with random input
    model = MultiHeadLIDModel().to(DEVICE)
    dummy_mel = torch.randn(2, LID_N_MELS, 200).to(DEVICE)
    out = model(dummy_mel)
    print(f"Input shape: {dummy_mel.shape}")
    print(f"Output shape: {out.shape}")  # (2, 200, 2)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
