"""
Configuration for Speech Understanding PA-2 Pipeline.
Target LRL: Maithili
"""
import os
import torch

# ─── Paths ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODELS_DIR = os.path.join(BASE_DIR, "models")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")

for d in [DATA_DIR, OUTPUT_DIR, MODELS_DIR, AUDIO_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Audio ───────────────────────────────────────────────
SAMPLE_RATE = 16000          # Input processing SR
OUTPUT_SAMPLE_RATE = 22050   # Output synthesis SR (≥22.05kHz requirement)
SEGMENT_DURATION = 600       # 10-minute lecture segment (seconds)
REFERENCE_DURATION = 60      # 60s student voice reference

# ─── Device ──────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Denoising (Task 1.3) ────────────────────────────────
DENOISE_N_FFT = 2048
DENOISE_HOP_LENGTH = 512
DENOISE_WIN_LENGTH = 2048
DENOISE_NOISE_FRAMES = 30    # frames for noise estimation

# ─── LID (Task 1.1) ─────────────────────────────────────
LID_N_MELS = 80
LID_FRAME_LENGTH = 0.025     # 25ms frames
LID_FRAME_SHIFT = 0.010      # 10ms shift
LID_NUM_CLASSES = 2           # English, Hindi
LID_HIDDEN_DIM = 256
LID_NUM_HEADS = 4
LID_NUM_LAYERS = 3
LID_EPOCHS = 50
LID_BATCH_SIZE = 32
LID_LR = 1e-3
LID_LABELS = {0: "english", 1: "hindi"}

# ─── N-gram LM (Task 1.2) ───────────────────────────────
NGRAM_ORDER = 4
NGRAM_SMOOTHING = 0.01
LOGIT_BIAS_WEIGHT = 0.5      # Strength of N-gram bias during decoding

# ─── Whisper (Task 1.2) ─────────────────────────────────
WHISPER_MODEL = "openai/whisper-small"
WHISPER_BEAM_SIZE = 5
WHISPER_LANGUAGE = "hi"       # Primary decoding language (Hindi-dominant lecture)
WHISPER_TASK = "transcribe"   # "transcribe" keeps original language; "translate" → English

# ─── IPA (Task 2.1) ─────────────────────────────────────
IPA_LANG_EN = "eng-Latn"
IPA_LANG_HI = "hin-Deva"

# ─── Translation (Task 2.2) ─────────────────────────────
TARGET_LRL = "maithili"
TARGET_LRL_CODE = "mai"

# ─── Voice Cloning (Task 3) ─────────────────────────────
XVECTOR_DIM = 512
DVECTOR_DIM = 256
F0_MIN = 50
F0_MAX = 500

# ─── Anti-Spoofing (Task 4.1) ───────────────────────────
LFCC_N_FILTERS = 20
LFCC_N_COEFFS = 20
CM_HIDDEN_DIM = 128
CM_EPOCHS = 30
CM_LR = 1e-3

# ─── Adversarial (Task 4.2) ─────────────────────────────
FGSM_EPSILON_RANGE = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05]
MIN_SNR_DB = 40.0

# ─── Speech Course Syllabus (for N-gram LM training) ────
SYLLABUS_TERMS = [
    "stochastic", "cepstrum", "cepstral", "mel", "frequency",
    "spectrogram", "spectral", "formant", "phoneme", "phonetic",
    "prosody", "pitch", "fundamental", "harmonic", "resonance",
    "articulation", "vocal", "tract", "glottal", "voiced",
    "unvoiced", "fricative", "plosive", "nasal", "approximant",
    "vowel", "consonant", "diphthong", "monophthong", "syllable",
    "coarticulation", "assimilation", "acoustic", "waveform",
    "amplitude", "sampling", "quantization", "aliasing", "nyquist",
    "fourier", "transform", "convolution", "filter", "impulse",
    "response", "transfer", "function", "linear", "prediction",
    "coefficient", "autocorrelation", "cross-correlation", "power",
    "spectrum", "periodogram", "window", "hamming", "hanning",
    "gaussian", "rectangular", "overlap", "synthesis", "analysis",
    "filterbank", "triangular", "logarithmic", "discrete", "cosine",
    "mfcc", "plp", "rasta", "delta", "acceleration", "feature",
    "extraction", "normalization", "mean", "variance", "cepstral",
    "liftering", "energy", "zero-crossing", "rate", "endpoint",
    "detection", "voice", "activity", "silence", "speech",
    "recognition", "hidden", "markov", "model", "hmm", "gmm",
    "gaussian", "mixture", "expectation", "maximization", "viterbi",
    "forward", "backward", "baum-welch", "training", "decoding",
    "language", "model", "bigram", "trigram", "unigram", "perplexity",
    "backoff", "smoothing", "kneser-ney", "interpolation",
    "neural", "network", "deep", "learning", "recurrent", "lstm",
    "gru", "attention", "transformer", "encoder", "decoder",
    "sequence", "connectionist", "temporal", "classification", "ctc",
    "beam", "search", "greedy", "loss", "cross-entropy", "softmax",
    "embedding", "representation", "bottleneck", "autoencoder",
    "variational", "generative", "adversarial", "discriminator",
    "generator", "waveNet", "waveglow", "tacotron", "fastspeech",
    "vocoder", "griffin-lim", "phase", "magnitude", "reconstruction",
    "speaker", "verification", "identification", "diarization",
    "enrollment", "impostor", "threshold", "equal", "error",
    "false", "acceptance", "rejection", "det", "roc", "auc",
    "i-vector", "x-vector", "d-vector", "plda", "cosine", "similarity",
    "noise", "robust", "enhancement", "suppression", "separation",
    "beamforming", "microphone", "array", "reverberation", "echo",
    "cancellation", "adaptive", "wiener", "spectral", "subtraction",
    "signal", "ratio", "snr", "pesq", "stoi", "intelligibility",
    "emotion", "sentiment", "valence", "arousal", "dominance",
    "paralinguistic", "prosodic", "intonation", "stress", "rhythm",
    "duration", "jitter", "shimmer", "breathiness", "creaky",
    "code-switching", "multilingual", "bilingual", "transliteration",
    "grapheme", "phoneme", "pronunciation", "lexicon", "dictionary",
    "alignment", "forced", "segmentation", "annotation", "corpus",
    "dataset", "augmentation", "perturbation", "adversarial",
    "robustness", "spoofing", "deepfake", "countermeasure",
    "anti-spoofing", "replay", "synthetic", "converted", "cloned",
]

SYLLABUS_TEXT = """
Speech Understanding Course Syllabus covers topics including speech production
and perception, acoustic phonetics, digital signal processing fundamentals,
short-time Fourier analysis, spectral analysis using filterbanks, cepstral
analysis including MFCC and PLP features, linear predictive coding, speech
recognition with HMM and GMM, neural network approaches with RNN LSTM and
Transformer architectures, CTC loss and attention-based sequence to sequence
models, language modeling with n-grams and neural language models, speaker
recognition and verification using i-vectors x-vectors and d-vectors,
speech synthesis and text to speech with Tacotron WaveNet and VITS,
voice conversion and cloning, speech enhancement and noise robustness
including spectral subtraction and Wiener filtering, emotion recognition
from speech, multilingual and code-switched speech processing, adversarial
attacks on speech systems, and anti-spoofing countermeasures for detecting
synthetic and cloned speech.
"""
