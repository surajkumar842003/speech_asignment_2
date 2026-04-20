# Speech Understanding – Programming Assignment 2

## Code-Switched Lecture Transcription, Translation & Zero-Shot Voice Cloning

**Target LRL**: Maithili  
**Framework**: Python + PyTorch

---

## Project Structure

```
speech/
├── pipeline.py            # Main orchestrator (run this)
├── config.py              # All configuration & hyperparameters
├── denoising.py           # Task 1.3: Spectral subtraction + Wiener filter
├── lid_model.py           # Task 1.1: Multi-Head LID (CNN + Transformer)
├── ngram_lm.py            # Task 1.2: N-gram LM for logit biasing
├── transcription.py       # Task 1.2: Whisper constrained decoding
├── ipa_converter.py       # Task 2.1: Hinglish → IPA mapping
├── parallel_corpus.py     # Task 2.2: 500+ word EN-HI-Maithili corpus
├── translation.py         # Task 2.2: Translation to Maithili
├── voice_embedding.py     # Task 3.1: X-vector / D-vector extraction
├── prosody_warping.py     # Task 3.2: F0/energy extraction + DTW
├── synthesis.py           # Task 3.3: VITS-based TTS with voice cloning
├── anti_spoofing.py       # Task 4.1: LFCC/CQCC anti-spoofing classifier
├── adversarial.py         # Task 4.2: FGSM adversarial attacks on LID
├── evaluation.py          # Metrics: WER, MCD, EER, LID switching accuracy
├── audio_io.py            # Audio I/O (WAV, MP3 via ffmpeg)
├── requirements.txt       # Dependencies
└── README.md              # This file

data/
├── original_segment.mp3   # Modi 10-min Hindi speech
└── student_voice_ref.wav  # Student 60s reference (Hindi+English)
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Full Pipeline
```bash
# With real audio (MP3 and WAV supported)
python3 pipeline.py --lecture data/original_segment.mp3 --reference data/student_voice_ref.wav

# Default (auto-detects files in data/)
python3 pipeline.py

# Demo mode (generates synthetic test data)
python3 pipeline.py --demo

# Run specific parts
python3 pipeline.py --parts 1,2
```

### Individual Modules
```bash
# Denoising
python denoising.py input.wav output_clean.wav

# LID Model test
python lid_model.py

# N-gram LM
python ngram_lm.py

# IPA Conversion
python ipa_converter.py

# Translation
python translation.py

# Adversarial attack
python adversarial.py
```

## Architecture Details

### Part I: Code-Switched Transcription

**Task 1.1 – Multi-Head LID**
- CNN encoder (3 conv blocks) → Multi-head self-attention (4 heads, 3 layers) → Frame-level classifier
- Input: 80-dim log-mel spectrogram
- Output: per-frame English/Hindi predictions
- Target: F1 ≥ 0.85

**Task 1.2 – Constrained Decoding**
- Whisper-small (`openai/whisper-small`) with custom `LogitsProcessor`
- N-gram LM (order=4) trained on course syllabus
- Logit bias formula: `logits'(t) = logits(t) + α · B(t)`
  - `B(t)[v] = term_boost(token_v)` (static boost for speech-processing vocabulary tokens)

**Task 1.3 – Denoising**
- Two-stage: Spectral subtraction → Wiener filter
- Noise PSD estimated from initial silence frames
- Spectral flooring prevents musical noise

### Part II: Phonetic Mapping & Translation

**Task 2.1 – IPA Converter**
- Language-aware G2P: detects Devanagari vs Latin script
- Custom mappings for Hinglish romanization
- Handles code-switching boundaries

**Task 2.2 – Maithili Translation**
- 500+ word parallel corpus (English–Hindi–Maithili)
- Dictionary lookup → Rule-based Hindi→Maithili transliteration → Phonetic fallback
- Systematic verb/postposition/pronoun conversion rules

### Part III: Zero-Shot Voice Cloning

**Task 3.1 – Speaker Embeddings**
- X-vector: TDNN (5 layers) → Statistics pooling → 512-dim embedding
- D-vector: 3-layer LSTM → 256-dim embedding

**Task 3.2 – Prosody Warping**
- F0 extraction via autocorrelation
- Energy: RMS per frame
- DTW alignment with Sakoe-Chiba band constraint
- Prosody transfer via energy ratio modification

**Task 3.3 – VITS Synthesizer**
- Text encoder (Transformer) → Flow decoder (WaveNet residual blocks) → HiFi-GAN vocoder
- Speaker conditioning via embedding projection
- Duration predictor for length regulation
- Output: 22.05kHz

### Part IV: Adversarial Robustness

**Task 4.1 – Anti-Spoofing**
- LFCC features (linear filterbank + DCT + deltas)
- CQCC features (constant-Q transform)
- CNN classifier (3 conv blocks + FC)
- Metric: Equal Error Rate (EER)

**Task 4.2 – FGSM Attack**
- Differentiable mel extraction for gradient computation
- `x_adv = x + ε · sign(∇_x L(θ, x, y_target))`
- Constraint: SNR > 40dB (inaudible)
- Also implements PGD (iterative variant)

## Evaluation Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| WER (English) | < 15% | Word Error Rate for English segments |
| WER (Hindi) | < 25% | Word Error Rate for Hindi segments |
| MCD | < 8.0 | Mel-Cepstral Distortion vs reference voice |
| LID Switch | < 200ms | Timestamp precision for language switches |
| EER | < 10% | Equal Error Rate for anti-spoofing |
| Adversarial | Report ε | Minimum perturbation for LID flip |

## Audio Manifest

- `data/original_segment.mp3` – Source lecture snippet (~10 min, Hindi-only, Modi speech)
- `data/student_voice_ref.wav` – Student 60s voice reference (Hindi+English code-switched)
- `output/output_LRL_cloned.wav` – Synthesized Maithili lecture (generated by pipeline)

## References

1. Snyder et al., "X-vectors: Robust DNN Embeddings for Speaker Recognition", ICASSP 2018
2. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper), 2022
3. Kim et al., "Conditional Variational Autoencoder with Adversarial Learning for End-to-End TTS" (VITS), ICML 2021
4. Sakoe & Chiba, "Dynamic Programming Algorithm Optimization for Spoken Word Recognition", IEEE 1978
5. Todisco et al., "Constant Q Cepstral Coefficients: A Spoofing Countermeasure for ASV", CSL 2017
6. Goodfellow et al., "Explaining and Harnessing Adversarial Examples" (FGSM), ICLR 2015
7. Wan et al., "Generalized End-to-End Loss for Speaker Verification" (d-vector), ICASSP 2018
