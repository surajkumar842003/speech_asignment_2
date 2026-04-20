"""
Task 3.1 – Voice Embedding Extraction
Extract speaker embeddings (x-vector / d-vector) from a 60-second
voice reference using a PyTorch model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import numpy as np
from audio_io import load_audio
from config import DEVICE, SAMPLE_RATE, XVECTOR_DIM, LID_N_MELS, MODELS_DIR
import os


class TDNN(nn.Module):
    """Time-Delay Neural Network (TDNN) layer."""

    def __init__(self, in_dim, out_dim, context_size, dilation=1):
        super().__init__()
        self.context_size = context_size
        self.dilation = dilation
        self.conv = nn.Conv1d(
            in_dim, out_dim,
            kernel_size=context_size,
            dilation=dilation,
            padding=(context_size - 1) * dilation // 2,
        )
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x):
        # x: (batch, channels, time)
        return F.relu(self.bn(self.conv(x)))


class XVectorExtractor(nn.Module):
    """
    X-vector speaker embedding extractor.
    Architecture follows the Snyder et al. (2018) TDNN-based x-vector system.

    Frame-level TDNN layers → Statistics pooling → Segment-level layers → Embedding
    """

    def __init__(self, n_mels=LID_N_MELS, embedding_dim=XVECTOR_DIM):
        super().__init__()

        # Frame-level TDNN layers
        self.frame_layers = nn.Sequential(
            TDNN(n_mels, 512, context_size=5, dilation=1),
            TDNN(512, 512, context_size=3, dilation=2),
            TDNN(512, 512, context_size=3, dilation=3),
            TDNN(512, 512, context_size=1, dilation=1),
            TDNN(512, 1500, context_size=1, dilation=1),
        )

        # Segment-level layers (after statistics pooling)
        # Stats pooling gives mean + std → 2 * 1500 = 3000
        self.segment_layers = nn.Sequential(
            nn.Linear(3000, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def statistics_pooling(self, x):
        """
        Statistics pooling: compute mean and standard deviation across time.
        Input:  (batch, channels, time)
        Output: (batch, 2 * channels)
        """
        mean = x.mean(dim=2)
        std = x.std(dim=2)
        return torch.cat([mean, std], dim=1)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Extract x-vector embedding from mel spectrogram.
        Input:  mel (batch, n_mels, time)
        Output: embedding (batch, embedding_dim)
        """
        # Frame-level
        x = self.frame_layers(mel)

        # Statistics pooling
        x = self.statistics_pooling(x)

        # Segment-level embedding
        embedding = self.segment_layers(x)

        # L2 normalize
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding


class DVectorExtractor(nn.Module):
    """
    D-vector speaker embedding extractor.
    Uses LSTM-based architecture following Wan et al. (2018).
    """

    def __init__(self, n_mels=LID_N_MELS, hidden_dim=256, num_layers=3, embedding_dim=256):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_mels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1,
        )
        self.projection = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Extract d-vector from mel spectrogram.
        Input:  mel (batch, n_mels, time) or (batch, time, n_mels)
        Output: embedding (batch, embedding_dim)
        """
        # Transpose if needed: (batch, time, n_mels)
        if mel.shape[1] == LID_N_MELS:
            mel = mel.transpose(1, 2)

        # LSTM
        output, (hidden, _) = self.lstm(mel)

        # Use last hidden state from final layer
        embedding = self.projection(hidden[-1])

        # L2 normalize
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding


def extract_speaker_embedding(
    audio_path: str,
    method: str = "xvector",
    model: nn.Module = None,
) -> torch.Tensor:
    """
    Extract speaker embedding from audio file.

    Args:
        audio_path: Path to the 60-second voice reference
        method: 'xvector' or 'dvector'
        model: Pre-trained model (if None, creates new one)

    Returns:
        Speaker embedding tensor
    """
    # Load audio
    waveform, sr = load_audio(audio_path)
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
    waveform = waveform.mean(dim=0).to(DEVICE)

    # Extract mel features
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=512,
        hop_length=160,
        n_mels=LID_N_MELS,
    ).to(DEVICE)

    mel = mel_transform(waveform.unsqueeze(0))
    mel = torch.log(mel + 1e-9)  # (1, n_mels, T)

    # Extract embedding
    if model is None:
        if method == "xvector":
            model = XVectorExtractor().to(DEVICE)
        else:
            model = DVectorExtractor().to(DEVICE)
        model.eval()

    with torch.no_grad():
        embedding = model(mel)

    print(f"[VoiceEmbed] Extracted {method} embedding: shape={embedding.shape}")
    return embedding.squeeze(0)


def compute_speaker_similarity(emb1: torch.Tensor, emb2: torch.Tensor) -> float:
    """Compute cosine similarity between two speaker embeddings."""
    return F.cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0)).item()


def save_embedding(embedding: torch.Tensor, path: str):
    """Save speaker embedding to disk."""
    torch.save(embedding, path)
    print(f"[VoiceEmbed] Saved embedding to {path}")


def load_embedding(path: str) -> torch.Tensor:
    """Load speaker embedding from disk."""
    return torch.load(path, map_location=DEVICE, weights_only=True)


if __name__ == "__main__":
    # Test with random input
    model_x = XVectorExtractor().to(DEVICE)
    model_d = DVectorExtractor().to(DEVICE)

    dummy_mel = torch.randn(1, LID_N_MELS, 1000).to(DEVICE)

    with torch.no_grad():
        xvec = model_x(dummy_mel)
        dvec = model_d(dummy_mel)

    print(f"X-vector shape: {xvec.shape}")  # (1, 512)
    print(f"D-vector shape: {dvec.shape}")  # (1, 256)
    print(f"X-vector params: {sum(p.numel() for p in model_x.parameters()):,}")
    print(f"D-vector params: {sum(p.numel() for p in model_d.parameters()):,}")
