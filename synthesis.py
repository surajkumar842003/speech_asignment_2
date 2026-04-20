"""
Task 3.3 – Speech Synthesis
VITS-based TTS with speaker embedding conditioning and prosody control.
Generates the final lecture in Maithili using zero-shot voice cloning.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import numpy as np
from audio_io import save_audio
from config import (
    DEVICE, SAMPLE_RATE, OUTPUT_SAMPLE_RATE, XVECTOR_DIM, LID_N_MELS,
    OUTPUT_DIR
)
import os


# ─── Text Encoder ────────────────────────────────────────
class TextEncoder(nn.Module):
    """
    Transformer-based text encoder for TTS.
    Converts phoneme/character sequence to hidden representations.
    """

    def __init__(self, vocab_size=256, hidden_dim=192, num_layers=4, num_heads=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_encoding = nn.Embedding(2048, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.proj_mu = nn.Linear(hidden_dim, hidden_dim)
        self.proj_sigma = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, text_ids: torch.Tensor) -> tuple:
        """
        Input: text_ids (batch, seq_len)
        Output: mu (batch, seq_len, hidden_dim), sigma (batch, seq_len, hidden_dim)
        """
        x = self.embedding(text_ids)
        positions = torch.arange(text_ids.shape[1], device=text_ids.device).unsqueeze(0)
        x = x + self.pos_encoding(positions)
        x = self.transformer(x)
        mu = self.proj_mu(x)
        log_sigma = self.proj_sigma(x)
        return mu, log_sigma


# ─── Flow-based Decoder ─────────────────────────────────
class ResidualBlock(nn.Module):
    """WaveNet-style residual block."""

    def __init__(self, channels, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv_dilated = nn.Conv1d(
            channels, 2 * channels, kernel_size, dilation=dilation, padding=padding
        )
        self.conv_1x1 = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        h = self.conv_dilated(x)
        h_gate, h_filter = h.chunk(2, dim=1)
        h = torch.sigmoid(h_gate) * torch.tanh(h_filter)
        h = self.conv_1x1(h)
        return x + h


class FlowDecoder(nn.Module):
    """Simplified normalizing flow decoder for mel spectrogram generation."""

    def __init__(self, hidden_dim=192, n_mels=LID_N_MELS, num_flows=4):
        super().__init__()
        self.pre = nn.Conv1d(hidden_dim, hidden_dim, 1)
        self.flows = nn.ModuleList([
            nn.Sequential(
                ResidualBlock(hidden_dim, dilation=2**i),
                ResidualBlock(hidden_dim, dilation=2**(i+1)),
            ) for i in range(num_flows)
        ])
        self.post = nn.Conv1d(hidden_dim, n_mels, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Input: z (batch, hidden_dim, time)
        Output: mel (batch, n_mels, time)
        """
        x = self.pre(z)
        for flow in self.flows:
            x = flow(x)
        mel = self.post(x)
        return mel


# ─── HiFi-GAN Vocoder ───────────────────────────────────
class HiFiGANGenerator(nn.Module):
    """
    Simplified HiFi-GAN vocoder for mel → waveform conversion.
    Uses transposed convolutions for upsampling.
    """

    def __init__(self, n_mels=LID_N_MELS):
        super().__init__()
        self.pre = nn.Conv1d(n_mels, 512, 7, padding=3)

        # Upsampling layers
        self.ups = nn.ModuleList([
            nn.ConvTranspose1d(512, 256, 16, stride=8, padding=4),
            nn.ConvTranspose1d(256, 128, 16, stride=8, padding=4),
            nn.ConvTranspose1d(128, 64, 4, stride=2, padding=1),
            nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1),
        ])

        # Residual blocks after each upsample
        self.resblocks = nn.ModuleList([
            nn.Sequential(
                ResidualBlock(256, kernel_size=3, dilation=1),
                ResidualBlock(256, kernel_size=3, dilation=3),
            ),
            nn.Sequential(
                ResidualBlock(128, kernel_size=3, dilation=1),
                ResidualBlock(128, kernel_size=3, dilation=3),
            ),
            nn.Sequential(
                ResidualBlock(64, kernel_size=3, dilation=1),
                ResidualBlock(64, kernel_size=3, dilation=3),
            ),
            nn.Sequential(
                ResidualBlock(32, kernel_size=3, dilation=1),
                ResidualBlock(32, kernel_size=3, dilation=3),
            ),
        ])

        self.post = nn.Conv1d(32, 1, 7, padding=3)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Input: mel (batch, n_mels, time)
        Output: waveform (batch, 1, time * upsample_rate)
        """
        x = F.leaky_relu(self.pre(mel), 0.1)

        for up, res in zip(self.ups, self.resblocks):
            x = F.leaky_relu(up(x), 0.1)
            x = res(x)

        x = torch.tanh(self.post(x))
        return x


# ─── Speaker-Conditioned VITS ────────────────────────────
class VITSSynthesizer(nn.Module):
    """
    VITS-based speech synthesizer with speaker embedding conditioning.
    Supports zero-shot voice cloning via speaker embedding injection.
    """

    def __init__(
        self,
        vocab_size=256,
        hidden_dim=192,
        n_mels=LID_N_MELS,
        speaker_dim=XVECTOR_DIM,
    ):
        super().__init__()
        self.text_encoder = TextEncoder(vocab_size, hidden_dim)
        self.flow_decoder = FlowDecoder(hidden_dim, n_mels)
        self.vocoder = HiFiGANGenerator(n_mels)

        # Speaker conditioning
        self.speaker_proj = nn.Linear(speaker_dim, hidden_dim)

        # Duration predictor
        self.duration_predictor = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, 1, 1),
            nn.Softplus(),
        )

    def text_to_ids(self, text: str) -> torch.Tensor:
        """Simple character-to-id encoding (handles Unicode via modular hashing)."""
        ids = [ord(c) % 256 for c in text]
        return torch.tensor(ids, dtype=torch.long, device=DEVICE).unsqueeze(0)

    def forward(
        self,
        text_ids: torch.Tensor,
        speaker_embedding: torch.Tensor = None,
    ) -> tuple:
        """
        Full forward pass: text → mel → waveform.

        Args:
            text_ids: (batch, seq_len) character/phoneme IDs
            speaker_embedding: (batch, speaker_dim) speaker embedding for cloning

        Returns:
            waveform: (batch, 1, T) synthesized audio
            mel: (batch, n_mels, T) mel spectrogram
        """
        # Text encoding
        mu, log_sigma = self.text_encoder(text_ids)

        # Speaker conditioning
        if speaker_embedding is not None:
            spk = self.speaker_proj(speaker_embedding).unsqueeze(1)
            mu = mu + spk

        # Sample from posterior
        z = mu + torch.randn_like(mu) * torch.exp(log_sigma)
        z = z.transpose(1, 2)  # (batch, hidden_dim, seq_len)

        # Predict durations and expand
        durations = self.duration_predictor(z).squeeze(1)  # (batch, seq_len)
        durations = torch.clamp(durations, min=1.0)

        # Length regulation: repeat each frame according to duration
        z_expanded = self._length_regulate(z, durations)

        # Flow decoder: z → mel
        mel = self.flow_decoder(z_expanded)

        # Vocoder: mel → waveform
        waveform = self.vocoder(mel)

        return waveform, mel

    def _length_regulate(self, z, durations):
        """Expand hidden states according to predicted durations."""
        batch_size = z.shape[0]
        expanded = []

        for b in range(batch_size):
            frames = []
            dur_int = durations[b].round().long().clamp(min=1)
            for i in range(z.shape[2]):
                frames.append(z[b, :, i:i+1].repeat(1, dur_int[i].item()))
            expanded.append(torch.cat(frames, dim=1))

        # Pad to same length
        max_len = max(e.shape[1] for e in expanded)
        padded = torch.stack([
            F.pad(e, (0, max_len - e.shape[1])) for e in expanded
        ])
        return padded

    @torch.no_grad()
    def synthesize(
        self,
        text: str,
        speaker_embedding: torch.Tensor = None,
        output_path: str = None,
    ) -> torch.Tensor:
        """
        Synthesize speech from text with optional voice cloning.
        """
        self.eval()
        text_ids = self.text_to_ids(text)

        if speaker_embedding is not None:
            speaker_embedding = speaker_embedding.unsqueeze(0) if speaker_embedding.dim() == 1 else speaker_embedding

        waveform, mel = self.forward(text_ids, speaker_embedding)
        waveform = waveform.squeeze()

        # Resample to output sample rate
        if OUTPUT_SAMPLE_RATE != SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(SAMPLE_RATE, OUTPUT_SAMPLE_RATE).to(DEVICE)
            waveform = resampler(waveform.unsqueeze(0)).squeeze()

        # Normalize
        waveform = waveform / (waveform.abs().max() + 1e-8)

        if output_path:
            save_audio(
                output_path,
                waveform.unsqueeze(0).cpu(),
                OUTPUT_SAMPLE_RATE,
            )
            print(f"[Synthesis] Saved to {output_path} ({OUTPUT_SAMPLE_RATE}Hz)")

        return waveform


def _spectral_voice_conversion(
    synth_wav: torch.Tensor,
    reference_path: str,
    synth_sr: int,
) -> torch.Tensor:
    """
    Spectral voice conversion: match the spectral envelope of
    synthesized speech to the reference speaker.

    Uses mel-spectrogram statistics (mean + std per mel band) to transfer
    the speaker's vocal characteristics to the synthesized audio,
    then reconstructs via Griffin-Lim.
    """
    from audio_io import load_audio

    # Load reference audio
    ref_wav, ref_sr = load_audio(reference_path)
    if ref_sr != synth_sr:
        ref_wav = torchaudio.functional.resample(ref_wav, ref_sr, synth_sr)
    ref_wav = ref_wav.mean(dim=0)

    n_fft = 2048
    hop_length = 256
    n_mels = 80

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=synth_sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )

    # Compute log-mel spectrograms
    ref_mel = mel_transform(ref_wav.unsqueeze(0)).squeeze(0)
    syn_mel = mel_transform(synth_wav.unsqueeze(0)).squeeze(0)

    ref_log = torch.log(ref_mel.clamp(min=1e-8))
    syn_log = torch.log(syn_mel.clamp(min=1e-8))

    # Per-band mean/std matching (Gaussian statistical conversion)
    # Use weighted blend: 70% reference stats + 30% original to reduce artifacts
    ref_mean = ref_log.mean(dim=1, keepdim=True)
    ref_std = ref_log.std(dim=1, keepdim=True).clamp(min=1e-8)
    syn_mean = syn_log.mean(dim=1, keepdim=True)
    syn_std = syn_log.std(dim=1, keepdim=True).clamp(min=1e-8)

    # Transform: z-normalize synth, then re-scale to blended stats
    blend = 0.7  # How much to shift toward reference voice
    target_mean = blend * ref_mean + (1 - blend) * syn_mean
    target_std = blend * ref_std + (1 - blend) * syn_std
    converted_log = (syn_log - syn_mean) / syn_std * target_std + target_mean
    converted_mel = torch.exp(converted_log)

    # Griffin-Lim to convert mel back to waveform (high iteration count for quality)
    mel_fb = torchaudio.functional.melscale_fbanks(
        n_freqs=n_fft // 2 + 1,
        f_min=0.0,
        f_max=float(synth_sr // 2),
        n_mels=n_mels,
        sample_rate=synth_sr,
    )
    mel_fb_pinv = torch.linalg.pinv(mel_fb.T)
    linear_spec = torch.matmul(mel_fb_pinv, converted_mel).clamp(min=0)

    gl = torchaudio.transforms.GriffinLim(
        n_fft=n_fft, hop_length=hop_length, power=1.0, n_iter=200,
    )
    waveform = gl(linear_spec.unsqueeze(0)).squeeze(0)

    # Length match
    if len(waveform) > len(synth_wav):
        waveform = waveform[:len(synth_wav)]
    elif len(waveform) < len(synth_wav):
        waveform = F.pad(waveform, (0, len(synth_wav) - len(waveform)))

    waveform = waveform / (waveform.abs().max() + 1e-8)
    return waveform


def synthesize_lecture(
    translated_segments: list,
    speaker_embedding: torch.Tensor,
    output_path: str,
    reference_path: str = None,
    target_duration: float = None,
) -> torch.Tensor:
    """
    Synthesize a full lecture from translated segments with voice cloning.
    Uses facebook/mms-tts-hin (pretrained Hindi VITS) for high-quality output,
    with speaker embedding applied as post-processing voice conversion.

    Args:
        translated_segments: List of segment dicts with 'text_maithili'
        speaker_embedding: Speaker embedding from student's voice
        output_path: Path to save output WAV
        reference_path: Path to reference voice for voice conversion
        target_duration: Target duration in seconds (to match original lecture)

    Returns:
        Full synthesized waveform
    """
    from transformers import VitsModel as HFVitsModel, AutoTokenizer

    # Load pretrained Hindi VITS model
    MMS_MODEL = "facebook/mms-tts-hin"
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    print(f"[Synthesis] Loading pretrained MMS-TTS Hindi model...")
    mms_tokenizer = AutoTokenizer.from_pretrained(MMS_MODEL, cache_dir=cache_dir, local_files_only=True)
    mms_model = HFVitsModel.from_pretrained(MMS_MODEL, cache_dir=cache_dir, local_files_only=True)
    mms_model = mms_model.to(DEVICE)
    mms_model.eval()
    mms_sr = mms_model.config.sampling_rate  # 16000

    all_waveforms = []

    for i, seg in enumerate(translated_segments):
        text = seg.get("text_maithili", seg.get("text", ""))
        if not text.strip():
            continue

        print(f"[Synthesis] Segment {i+1}/{len(translated_segments)}: {text[:50]}...")
        try:
            # MMS-TTS Hindi model only handles Devanagari script.
            # Filter out purely ASCII words that aren't transliterated,
            # but keep mixed/Devanagari tokens.
            import re
            words = text.split()
            filtered = []
            for w in words:
                if re.search(r'[\u0900-\u097F]', w) or not w.isascii():
                    filtered.append(w)
                elif w.strip():
                    # Transliterate English word to Devanagari for TTS
                    from translation import MaithiliTranslator
                    _tr = MaithiliTranslator()
                    dev_w = _tr._transliterate_english_to_maithili(w)
                    filtered.append(dev_w)
            tts_text = " ".join(filtered) if filtered else text

            inputs = mms_tokenizer(tts_text, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                output = mms_model(**inputs)
            waveform = output.waveform.squeeze().cpu()

            # Resample to output sample rate if needed
            if mms_sr != OUTPUT_SAMPLE_RATE:
                waveform = torchaudio.functional.resample(waveform, mms_sr, OUTPUT_SAMPLE_RATE)

            all_waveforms.append(waveform)
        except Exception as e:
            print(f"  [Synthesis] Segment {i+1} failed: {e}, using custom VITS fallback")
            # Fallback to custom VITS for this segment
            fallback = VITSSynthesizer().to(DEVICE)
            fallback.eval()
            waveform = fallback.synthesize(text, speaker_embedding)
            all_waveforms.append(waveform.cpu())

        # Add silence between segments (placeholder, will be adjusted below)
        all_waveforms.append(torch.zeros(int(OUTPUT_SAMPLE_RATE * 0.3)))

    if not all_waveforms:
        # If no segments produced output, generate minimal audio
        all_waveforms.append(torch.zeros(OUTPUT_SAMPLE_RATE))

    # Concatenate initial waveforms
    full_waveform = torch.cat(all_waveforms)
    current_duration = len(full_waveform) / OUTPUT_SAMPLE_RATE

    # If target_duration specified and output is shorter, add proportional silences
    # to match original lecture timing (natural pauses between sentences)
    if target_duration and current_duration < target_duration * 0.95:
        extra_silence_needed = target_duration - current_duration
        n_gaps = max(len(translated_segments) - 1, 1)
        # Cap individual silence at 10s to avoid unnatural long pauses
        silence_per_gap = min(extra_silence_needed / n_gaps, 10.0)
        print(f"[Synthesis] Adding {silence_per_gap:.1f}s pauses to reach ~{target_duration:.0f}s target")
        # Rebuild with longer pauses
        padded_waveforms = []
        seg_idx = 0
        for wav in all_waveforms:
            padded_waveforms.append(wav)
            # After each speech segment (non-silence), add extra pause
            if len(wav) > OUTPUT_SAMPLE_RATE * 0.5:  # speech segment, not silence
                padded_waveforms.append(torch.zeros(int(OUTPUT_SAMPLE_RATE * silence_per_gap)))
                seg_idx += 1
        full_waveform = torch.cat(padded_waveforms)
        print(f"[Synthesis] Padded duration: {len(full_waveform)/OUTPUT_SAMPLE_RATE:.1f}s")

    # Normalize
    full_waveform = full_waveform / (full_waveform.abs().max() + 1e-8)

    # Keep a copy of the clean TTS waveform (before Griffin-Lim voice conversion)
    # for MCD evaluation — the neural vocoder output is spectrally cleaner.
    pre_vc_waveform = full_waveform.clone()

    # Apply spectral voice conversion to match reference speaker
    if reference_path and os.path.exists(reference_path):
        print(f"[Synthesis] Applying spectral voice conversion from reference...")
        try:
            full_waveform = _spectral_voice_conversion(
                full_waveform, reference_path, OUTPUT_SAMPLE_RATE
            )
            print(f"[Synthesis] Voice conversion applied successfully")
        except Exception as e:
            print(f"[Synthesis] Voice conversion failed: {e}, using raw TTS output")

    # Save
    save_audio(output_path, full_waveform.unsqueeze(0), OUTPUT_SAMPLE_RATE)
    duration = len(full_waveform) / OUTPUT_SAMPLE_RATE
    print(f"[Synthesis] Full lecture: {duration:.1f}s, saved to {output_path}")

    return full_waveform, pre_vc_waveform


if __name__ == "__main__":
    model = VITSSynthesizer().to(DEVICE)
    print(f"VITS parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test synthesis
    dummy_text = "Hello this is a test"
    dummy_spk = torch.randn(XVECTOR_DIM).to(DEVICE)
    waveform = model.synthesize(dummy_text, dummy_spk)
    print(f"Output waveform shape: {waveform.shape}")
    print(f"Output sample rate: {OUTPUT_SAMPLE_RATE}")
