"""
Task 4.2 – Adversarial Noise Injection
FGSM (Fast Gradient Sign Method) adversarial attack on the LID system.
Goal: Find inaudible perturbation (SNR > 40dB) that flips LID prediction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import numpy as np
from audio_io import load_audio
from config import (
    DEVICE, SAMPLE_RATE, FGSM_EPSILON_RANGE, MIN_SNR_DB, LID_N_MELS
)
from lid_model import MultiHeadLIDModel, MelFeatureExtractor, load_lid_model


def compute_snr(original: torch.Tensor, noise: torch.Tensor) -> float:
    """
    Compute Signal-to-Noise Ratio in dB.
    SNR = 10 * log10(||signal||^2 / ||noise||^2)
    """
    signal_power = torch.sum(original ** 2)
    noise_power = torch.sum(noise ** 2)
    if noise_power < 1e-10:
        return float('inf')
    snr = 10 * torch.log10(signal_power / (noise_power + 1e-10))
    return snr.item()


class FGSMAttacker:
    """
    Fast Gradient Sign Method (FGSM) adversarial attack on the LID system.

    FGSM computes:
        x_adv = x + ε * sign(∇_x L(θ, x, y_target))

    where:
        x: input mel spectrogram
        ε: perturbation magnitude
        L: cross-entropy loss
        y_target: target (wrong) class

    The attack is applied in the waveform domain by backpropagating
    through the mel spectrogram extraction.
    """

    def __init__(self, lid_model: MultiHeadLIDModel = None):
        if lid_model is None:
            lid_model = load_lid_model()
        self.model = lid_model
        self.model.eval()
        self.mel_extractor = MelFeatureExtractor()
        self.criterion = nn.CrossEntropyLoss()

    def fgsm_attack_waveform(
        self,
        waveform: torch.Tensor,
        target_class: int,
        epsilon: float,
    ) -> tuple:
        """
        Apply FGSM attack in the waveform domain.

        Args:
            waveform: (T,) input waveform
            target_class: target label to fool LID into predicting
            epsilon: perturbation magnitude

        Returns:
            adversarial_waveform: (T,) perturbed waveform
            noise: (T,) the perturbation
            success: whether the attack flipped the prediction
            snr_db: SNR of the perturbation
        """
        waveform = waveform.to(DEVICE).clone().detach()
        waveform.requires_grad_(True)

        # Forward pass through differentiable mel extraction + LID
        mel = self._differentiable_mel(waveform)
        mel = mel.unsqueeze(0)  # (1, n_mels, T)

        logits = self.model(mel)  # (1, T, 2)

        # Create target labels (all frames → target class)
        T = logits.shape[1]
        target = torch.full((1, T), target_class, dtype=torch.long, device=DEVICE)

        # Targeted loss: minimize loss w.r.t. target class
        # (equivalent to maximizing probability of target class)
        logits_flat = logits.reshape(-1, logits.shape[-1])
        target_flat = target.reshape(-1)
        loss = self.criterion(logits_flat, target_flat)

        # Backward
        self.model.zero_grad()
        loss.backward()

        # FGSM: perturbation = epsilon * sign(gradient)
        grad = waveform.grad.data
        perturbation = epsilon * grad.sign()

        # Apply perturbation
        adversarial = waveform.detach() + perturbation
        adversarial = torch.clamp(adversarial, -1.0, 1.0)

        # Compute SNR
        noise = perturbation.detach()
        snr_db = compute_snr(waveform.detach(), noise)

        # Check if attack succeeded
        with torch.no_grad():
            adv_mel = self._differentiable_mel(adversarial)
            adv_logits = self.model(adv_mel.unsqueeze(0))
            adv_preds = adv_logits.argmax(dim=-1).squeeze()
            # Success if majority of frames predict target class
            success_rate = (adv_preds == target_class).float().mean().item()
            success = success_rate > 0.5

        return adversarial.detach(), noise, success, snr_db

    def _differentiable_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Compute mel spectrogram in a differentiable way.
        """
        # Manual STFT that preserves gradients
        n_fft = 512
        hop_length = 160
        window = torch.hann_window(n_fft).to(DEVICE)

        stft = torch.stft(
            waveform, n_fft=n_fft, hop_length=hop_length,
            window=window, return_complex=True
        )
        power = stft.abs() ** 2  # (n_fft//2+1, T)

        # Mel filterbank (pre-computed)
        mel_fb = torchaudio.functional.melscale_fbanks(
            n_freqs=n_fft // 2 + 1,
            f_min=0,
            f_max=SAMPLE_RATE / 2,
            n_mels=LID_N_MELS,
            sample_rate=SAMPLE_RATE,
        ).to(DEVICE)

        mel = torch.matmul(mel_fb.T, power)  # (n_mels, T)
        log_mel = torch.log(mel + 1e-9)
        return log_mel

    def find_minimum_epsilon(
        self,
        waveform: torch.Tensor,
        target_class: int,
        epsilon_range: list = None,
        min_snr: float = MIN_SNR_DB,
    ) -> dict:
        """
        Find the minimum epsilon that successfully fools LID
        while maintaining SNR > min_snr dB.

        Returns dict with results for each epsilon.
        """
        if epsilon_range is None:
            epsilon_range = FGSM_EPSILON_RANGE

        results = []
        best_result = None

        for eps in epsilon_range:
            adv_wav, noise, success, snr_db = self.fgsm_attack_waveform(
                waveform, target_class, eps
            )

            result = {
                "epsilon": eps,
                "success": success,
                "snr_db": snr_db,
                "inaudible": snr_db > min_snr,
                "adversarial": adv_wav,
                "noise": noise,
            }
            results.append(result)

            print(
                f"  ε={eps:.6f} | SNR={snr_db:.1f}dB | "
                f"Success={success} | Inaudible={snr_db > min_snr}"
            )

            if success and snr_db > min_snr:
                if best_result is None or eps < best_result["epsilon"]:
                    best_result = result

        return {
            "results": results,
            "best": best_result,
            "target_class": target_class,
        }


class PGDAttacker:
    """
    Projected Gradient Descent (PGD) attack – stronger iterative variant of FGSM.
    Useful when FGSM fails to find adversarial examples.
    """

    def __init__(self, lid_model: MultiHeadLIDModel = None):
        if lid_model is None:
            lid_model = load_lid_model()
        self.model = lid_model
        self.model.eval()
        self.criterion = nn.CrossEntropyLoss()

    def pgd_attack(
        self,
        waveform: torch.Tensor,
        target_class: int,
        epsilon: float,
        alpha: float = None,
        num_steps: int = 10,
    ) -> tuple:
        """
        PGD attack with projected gradient descent.

        x_{t+1} = Proj_{ε}(x_t + α * sign(∇_x L))
        """
        if alpha is None:
            alpha = epsilon / num_steps * 2

        waveform = waveform.to(DEVICE).clone().detach()
        original = waveform.clone()

        # Random start
        adv = waveform + torch.empty_like(waveform).uniform_(-epsilon, epsilon)
        adv = torch.clamp(adv, -1.0, 1.0)

        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=512, hop_length=160, n_mels=LID_N_MELS
        ).to(DEVICE)

        for step in range(num_steps):
            adv = adv.clone().detach().requires_grad_(True)

            mel = mel_transform(adv.unsqueeze(0))
            log_mel = torch.log(mel + 1e-9)

            logits = self.model(log_mel)
            T = logits.shape[1]
            target = torch.full((1, T), target_class, dtype=torch.long, device=DEVICE)

            logits_flat = logits.reshape(-1, logits.shape[-1])
            target_flat = target.reshape(-1)
            loss = self.criterion(logits_flat, target_flat)

            loss.backward()
            grad = adv.grad.data

            # Update
            adv = adv.detach() + alpha * grad.sign()

            # Project back to epsilon-ball
            perturbation = adv - original
            perturbation = torch.clamp(perturbation, -epsilon, epsilon)
            adv = original + perturbation
            adv = torch.clamp(adv, -1.0, 1.0)

        noise = adv - original
        snr_db = compute_snr(original, noise)

        # Check success
        with torch.no_grad():
            mel = mel_transform(adv.unsqueeze(0))
            log_mel = torch.log(mel + 1e-9)
            logits = self.model(log_mel)
            preds = logits.argmax(dim=-1).squeeze()
            success = (preds == target_class).float().mean().item() > 0.5

        return adv.detach(), noise.detach(), success, snr_db


def run_adversarial_experiment(
    audio_path: str,
    segment_duration: float = 5.0,
    lid_model: MultiHeadLIDModel = None,
) -> dict:
    """
    Run the full adversarial experiment:
    1. Load 5-second segment
    2. Get original LID predictions
    3. Run FGSM with various epsilon values
    4. Report minimum epsilon for successful attack with SNR > 40dB
    """
    # Load audio
    waveform, sr = load_audio(audio_path)
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
    waveform = waveform.mean(dim=0)

    # Take 5-second segment
    max_samples = int(segment_duration * SAMPLE_RATE)
    if len(waveform) > max_samples:
        waveform = waveform[:max_samples]

    # Get original predictions
    if lid_model is None:
        lid_model = load_lid_model()

    extractor = MelFeatureExtractor()
    mel = extractor.extract(waveform)
    with torch.no_grad():
        logits = lid_model(mel.unsqueeze(0))
        orig_preds = logits.argmax(dim=-1).squeeze()

    # Determine majority class and target class
    hindi_ratio = (orig_preds == 1).float().mean().item()
    majority_class = 1 if hindi_ratio > 0.5 else 0
    target_class = 1 - majority_class

    print(f"[Adversarial] Original majority: {'Hindi' if majority_class == 1 else 'English'}")
    print(f"[Adversarial] Target: {'Hindi' if target_class == 1 else 'English'}")

    # FGSM attack
    print("\n[FGSM Attack]")
    fgsm = FGSMAttacker(lid_model)
    fgsm_results = fgsm.find_minimum_epsilon(waveform, target_class)

    # PGD attack (if FGSM fails)
    pgd_result = None
    if fgsm_results["best"] is None:
        print("\n[PGD Attack] (FGSM failed, trying PGD)")
        pgd = PGDAttacker(lid_model)
        for eps in FGSM_EPSILON_RANGE:
            adv, noise, success, snr_db = pgd.pgd_attack(waveform, target_class, eps)
            if success and snr_db > MIN_SNR_DB:
                pgd_result = {"epsilon": eps, "snr_db": snr_db}
                print(f"  PGD success: ε={eps}, SNR={snr_db:.1f}dB")
                break

    return {
        "fgsm_results": fgsm_results,
        "pgd_result": pgd_result,
        "majority_class": majority_class,
        "target_class": target_class,
    }


if __name__ == "__main__":
    print("Testing FGSM attack...")
    model = MultiHeadLIDModel().to(DEVICE)
    model.eval()

    # Test with random waveform
    dummy_wav = torch.randn(SAMPLE_RATE * 5).to(DEVICE)

    fgsm = FGSMAttacker(model)
    adv, noise, success, snr = fgsm.fgsm_attack_waveform(dummy_wav, 1, 0.01)
    print(f"Attack success: {success}, SNR: {snr:.1f}dB")

    # Test epsilon search
    print("\nSearching for minimum epsilon...")
    results = fgsm.find_minimum_epsilon(dummy_wav, 1)
    if results["best"]:
        print(f"Best epsilon: {results['best']['epsilon']}")
    else:
        print("No successful inaudible attack found")
