"""
Audio I/O utilities using soundfile (replaces torchaudio.load/save
which requires torchcodec + FFmpeg in torchaudio >= 2.9).
Supports WAV, FLAC, OGG natively and MP3 via ffmpeg subprocess.
"""
import os
import subprocess
import tempfile
import torch
import soundfile as sf
import numpy as np

# Try to find ffmpeg (bundled or system)
_FFMPEG = None
_bundled = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ffmpeg-7.0.2-amd64-static", "ffmpeg")
if os.path.isfile(_bundled) and os.access(_bundled, os.X_OK):
    _FFMPEG = _bundled
else:
    import shutil
    _FFMPEG = shutil.which("ffmpeg")


def _decode_with_ffmpeg(path: str) -> tuple:
    """Decode any audio file to PCM via ffmpeg → read as WAV."""
    if _FFMPEG is None:
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg or place the static binary "
            "in ffmpeg-7.0.2-amd64-static/."
        )
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    try:
        subprocess.run(
            [_FFMPEG, "-y", "-i", path, "-ar", "16000", "-ac", "1",
             "-f", "wav", tmp.name],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        data, sr = sf.read(tmp.name, dtype="float32")
    finally:
        os.unlink(tmp.name)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    else:
        data = data.T
    return torch.from_numpy(data), sr


def load_audio(path: str):
    """Load audio file → (waveform: Tensor [1, T], sample_rate: int).

    Supports WAV/FLAC/OGG via soundfile, and MP3/AAC/M4A/etc. via ffmpeg.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in (".mp3", ".m4a", ".aac", ".ogg", ".opus", ".mp4", ".webm"):
        return _decode_with_ffmpeg(path)
    try:
        data, sr = sf.read(path, dtype="float32")
    except Exception:
        # Fallback to ffmpeg for unknown formats
        return _decode_with_ffmpeg(path)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    else:
        data = data.T  # (channels, samples)
    return torch.from_numpy(data), sr


def save_audio(path: str, waveform: torch.Tensor, sample_rate: int):
    """Save waveform tensor to WAV. Accepts (C, T) or (T,)."""
    wav = waveform.detach().cpu()
    if wav.ndim == 2:
        wav = wav.squeeze(0)
    wav_np = wav.numpy().astype(np.float32)
    sf.write(path, wav_np, sample_rate)
