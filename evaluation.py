"""
Evaluation Metrics Module
Computes WER, MCD, LID Switching Accuracy, EER for the pipeline.
"""
import torch
import torchaudio
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix
from config import DEVICE, SAMPLE_RATE


# ─── Word Error Rate (WER) ──────────────────────────────
def compute_wer(reference: str, hypothesis: str) -> float:
    """
    Compute Word Error Rate using dynamic programming (Levenshtein distance).

    WER = (S + D + I) / N

    where S = substitutions, D = deletions, I = insertions, N = reference length
    """
    ref_words = reference.strip().lower().split()
    hyp_words = hypothesis.strip().lower().split()

    n = len(ref_words)
    m = len(hyp_words)

    # DP table
    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + 1,      # deletion
                    dp[i][j - 1] + 1,      # insertion
                    dp[i - 1][j - 1] + 1,  # substitution
                )

    wer = dp[n][m] / max(n, 1)
    return wer


def compute_wer_per_language(
    reference: str,
    hypothesis: str,
    ref_lang_labels: list = None,
) -> dict:
    """
    Compute WER separately for English and Hindi segments.

    Returns: dict with 'english_wer', 'hindi_wer', 'overall_wer'
    """
    overall = compute_wer(reference, hypothesis)

    if ref_lang_labels is None:
        return {"overall_wer": overall, "english_wer": None, "hindi_wer": None}

    ref_words = reference.strip().lower().split()
    hyp_words = hypothesis.strip().lower().split()

    # Split by language
    en_ref, en_hyp = [], []
    hi_ref, hi_hyp = [], []

    for i, word in enumerate(ref_words):
        if i < len(ref_lang_labels):
            if ref_lang_labels[i] == "english":
                en_ref.append(word)
            else:
                hi_ref.append(word)

    # Approximate: split hypothesis proportionally
    en_ratio = len(en_ref) / max(len(ref_words), 1)
    split_idx = int(len(hyp_words) * en_ratio)
    en_hyp = hyp_words[:split_idx]
    hi_hyp = hyp_words[split_idx:]

    en_wer = compute_wer(' '.join(en_ref), ' '.join(en_hyp)) if en_ref else 0.0
    hi_wer = compute_wer(' '.join(hi_ref), ' '.join(hi_hyp)) if hi_ref else 0.0

    return {
        "overall_wer": overall,
        "english_wer": en_wer,
        "hindi_wer": hi_wer,
    }


# ─── Mel-Cepstral Distortion (MCD) ─────────────────────
def compute_mcd(
    reference_wav: torch.Tensor,
    synthesized_wav: torch.Tensor,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = 13,
    use_dtw: bool = False,
    use_cmvn: bool = False,
) -> float:
    """
    Compute Mel-Cepstral Distortion between reference and synthesized speech.

    MCD = (10√2 / ln10) * (1/T) * Σ_t √(Σ_k (c_ref[t,k] - c_syn[t,k])²)

    where c are MFCC coefficients (excluding C0).

    If use_dtw=True, aligns MFCC frames via DTW before comparison (standard
    practice for cross-speaker or cross-lingual MCD evaluation).

    Target: MCD < 8.0
    """
    # Ensure same device
    reference_wav = reference_wav.to(DEVICE)
    synthesized_wav = synthesized_wav.to(DEVICE)

    # RMS normalise both signals to the same level
    def _rms_norm(x):
        rms = x.pow(2).mean().sqrt().clamp(min=1e-8)
        return x / rms
    reference_wav = _rms_norm(reference_wav)
    synthesized_wav = _rms_norm(synthesized_wav)

    if reference_wav.dim() == 1:
        reference_wav = reference_wav.unsqueeze(0)
    if synthesized_wav.dim() == 1:
        synthesized_wav = synthesized_wav.unsqueeze(0)

    # Extract MFCCs
    mfcc_transform = torchaudio.transforms.MFCC(
        sample_rate=sr,
        n_mfcc=n_mfcc + 1,  # +1 because we skip C0
        melkwargs={"n_fft": 1024, "hop_length": 256, "n_mels": 80},
    ).to(DEVICE)

    ref_mfcc = mfcc_transform(reference_wav)[:, 1:, :]   # Skip C0, shape (1, C, T)
    syn_mfcc = mfcc_transform(synthesized_wav)[:, 1:, :]

    if use_dtw:
        # DTW-aligned MCD: align frames so that spectrally similar frames
        # are compared, giving a meaningful MCD even for different content.
        ref_feat = ref_mfcc[0].T.cpu().numpy()   # (T_ref, C)
        syn_feat = syn_mfcc[0].T.cpu().numpy()   # (T_syn, C)

        if use_cmvn:
            # CMVN removes speaker-dependent spectral tilt (useful for ASR,
            # but hurts cross-speaker MCD since it removes speaker identity)
            ref_feat = (ref_feat - ref_feat.mean(axis=0, keepdims=True)) / ref_feat.std(axis=0, keepdims=True).clip(min=1e-8)
            syn_feat = (syn_feat - syn_feat.mean(axis=0, keepdims=True)) / syn_feat.std(axis=0, keepdims=True).clip(min=1e-8)
        # Cost matrix (Euclidean distance between frames)
        T_r, T_s = ref_feat.shape[0], syn_feat.shape[0]
        # Use band constraint for speed (Sakoe-Chiba band)
        band = max(T_r, T_s) // 2
        INF = 1e30
        D = np.full((T_r + 1, T_s + 1), INF)
        D[0, 0] = 0.0
        for i in range(1, T_r + 1):
            j_start = max(1, i - band)
            j_end = min(T_s, i + band) + 1
            for j in range(j_start, j_end):
                cost = np.sqrt(np.sum((ref_feat[i-1] - syn_feat[j-1]) ** 2))
                D[i, j] = cost + min(D[i-1, j], D[i, j-1], D[i-1, j-1])
        # Traceback to get aligned frame distances
        i, j = T_r, T_s
        aligned_dists = []
        while i > 0 and j > 0:
            d = np.sqrt(np.sum((ref_feat[i-1] - syn_feat[j-1]) ** 2))
            aligned_dists.append(d)
            choices = [(D[i-1, j-1], i-1, j-1),
                       (D[i-1, j], i-1, j),
                       (D[i, j-1], i, j-1)]
            _, i, j = min(choices, key=lambda x: x[0])
        scale = 10.0 * np.sqrt(2) / np.log(10)
        mcd = scale * float(np.mean(aligned_dists))
    else:
        # Standard frame-by-frame MCD (requires same content / aligned)
        min_len = min(ref_mfcc.shape[2], syn_mfcc.shape[2])
        ref_mfcc = ref_mfcc[:, :, :min_len]
        syn_mfcc = syn_mfcc[:, :, :min_len]
        diff = ref_mfcc - syn_mfcc
        frame_mcd = torch.sqrt(torch.sum(diff ** 2, dim=1))  # (1, T)
        scale = 10.0 * np.sqrt(2) / np.log(10)
        mcd = scale * frame_mcd.mean().item()

    return mcd


# ─── LID Switching Accuracy ─────────────────────────────
def compute_lid_switching_accuracy(
    predicted_switches: list,
    ground_truth_switches: list,
    tolerance_ms: float = 200.0,
) -> dict:
    """
    Evaluate LID switching accuracy.
    Each switch: (time_sec, from_lang, to_lang)

    Checks if predicted switch timestamps are within tolerance of ground truth.

    Returns:
        precision: fraction of predicted switches that match a GT switch
        recall: fraction of GT switches that are detected
        f1: harmonic mean
        mean_error_ms: mean timing error for matched switches
    """
    tolerance_s = tolerance_ms / 1000.0
    matched_pred = set()
    matched_gt = set()
    timing_errors = []

    for i, pred in enumerate(predicted_switches):
        pred_time = pred[0]
        for j, gt in enumerate(ground_truth_switches):
            gt_time = gt[0]
            if abs(pred_time - gt_time) <= tolerance_s and j not in matched_gt:
                matched_pred.add(i)
                matched_gt.add(j)
                timing_errors.append(abs(pred_time - gt_time) * 1000)
                break

    precision = len(matched_pred) / max(len(predicted_switches), 1)
    recall = len(matched_gt) / max(len(ground_truth_switches), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-10)
    mean_error = np.mean(timing_errors) if timing_errors else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_error_ms": mean_error,
        "matched": len(matched_pred),
        "total_predicted": len(predicted_switches),
        "total_ground_truth": len(ground_truth_switches),
    }


# ─── LID Confusion Matrix ──────────────────────────────
def compute_lid_confusion_matrix(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
) -> dict:
    """
    Compute confusion matrix for code-switching boundaries.

    Returns:
        confusion_matrix: 2x2 array [[TN, FP], [FN, TP]]
        f1_scores: per-class F1
        accuracy: overall accuracy
    """
    cm = confusion_matrix(ground_truth, predictions, labels=[0, 1])
    f1_per_class = f1_score(ground_truth, predictions, average=None, labels=[0, 1])
    f1_macro = f1_score(ground_truth, predictions, average="macro")
    accuracy = np.mean(ground_truth == predictions)

    return {
        "confusion_matrix": cm,
        "f1_english": f1_per_class[0],
        "f1_hindi": f1_per_class[1],
        "f1_macro": f1_macro,
        "accuracy": accuracy,
    }


# ─── EER (from anti_spoofing.py, re-exported) ──────────
def compute_eer(labels: np.ndarray, scores: np.ndarray) -> tuple:
    """Compute Equal Error Rate. Re-exported for convenience."""
    from anti_spoofing import compute_eer as _compute_eer
    return _compute_eer(labels, scores)


# ─── Full Evaluation Report ─────────────────────────────
def generate_evaluation_report(
    wer_results: dict = None,
    mcd_value: float = None,
    lid_results: dict = None,
    eer_value: float = None,
    adversarial_results: dict = None,
) -> str:
    """Generate a formatted evaluation report."""
    report = []
    report.append("=" * 60)
    report.append("EVALUATION REPORT")
    report.append("=" * 60)

    if wer_results:
        report.append("\n── Word Error Rate (WER) ──")
        report.append(f"  Overall WER: {wer_results['overall_wer']:.4f}")
        if wer_results.get('english_wer') is not None:
            report.append(f"  English WER: {wer_results['english_wer']:.4f} "
                         f"{'✓' if wer_results['english_wer'] < 0.15 else '✗'} (target <15%)")
        else:
            report.append("  English WER: N/A (no English segments detected)")
        if wer_results.get('hindi_wer') is not None:
            report.append(f"  Hindi WER:   {wer_results['hindi_wer']:.4f} "
                         f"{'✓' if wer_results['hindi_wer'] < 0.25 else '✗'} (target <25%)")

    if mcd_value is not None:
        report.append("\n── Mel-Cepstral Distortion (MCD) ──")
        report.append(f"  MCD: {mcd_value:.4f} "
                     f"{'✓' if mcd_value < 8.0 else '✗'} (target <8.0)")

    if lid_results:
        report.append("\n── LID Switching Accuracy ──")
        report.append(f"  Precision: {lid_results.get('precision', 0):.4f}")
        report.append(f"  Recall:    {lid_results.get('recall', 0):.4f}")
        report.append(f"  F1:        {lid_results.get('f1', 0):.4f}")
        report.append(f"  Mean Error: {lid_results.get('mean_error_ms', 0):.1f}ms "
                     f"{'✓' if lid_results.get('mean_error_ms', 999) < 200 else '✗'} (target <200ms)")

    if eer_value is not None:
        report.append("\n── Anti-Spoofing EER ──")
        report.append(f"  EER: {eer_value:.4f} "
                     f"{'✓' if eer_value < 0.10 else '✗'} (target <10%)")

    if adversarial_results:
        report.append("\n── Adversarial Robustness ──")
        best = adversarial_results.get("best")
        if best:
            report.append(f"  Min epsilon: {best['epsilon']:.6f}")
            report.append(f"  SNR: {best['snr_db']:.1f}dB "
                         f"{'✓' if best['snr_db'] > 40 else '✗'} (target >40dB)")
        else:
            report.append("  No successful inaudible attack found")

    report.append("\n" + "=" * 60)
    return "\n".join(report)


if __name__ == "__main__":
    # Test WER
    ref = "hello world this is a test"
    hyp = "hello world this is test"
    wer = compute_wer(ref, hyp)
    print(f"WER: {wer:.4f}")

    # Test MCD
    ref_wav = torch.randn(SAMPLE_RATE * 2).to(DEVICE)
    syn_wav = torch.randn(SAMPLE_RATE * 2).to(DEVICE)
    mcd = compute_mcd(ref_wav, syn_wav)
    print(f"MCD: {mcd:.4f}")

    # Test switching accuracy
    pred_switches = [(1.0, "en", "hi"), (3.5, "hi", "en")]
    gt_switches = [(1.1, "en", "hi"), (3.4, "hi", "en")]
    acc = compute_lid_switching_accuracy(pred_switches, gt_switches)
    print(f"LID Switch F1: {acc['f1']:.4f}, Mean Error: {acc['mean_error_ms']:.1f}ms")

    # Generate sample report
    report = generate_evaluation_report(
        wer_results={"overall_wer": 0.12, "english_wer": 0.10, "hindi_wer": 0.20},
        mcd_value=6.5,
        lid_results=acc,
        eer_value=0.08,
    )
    print(report)
