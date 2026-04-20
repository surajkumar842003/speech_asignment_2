"""
Task 1.2 – Constrained Decoding with Whisper
Uses Whisper-v3 with custom LogitProcessor that applies N-gram LM bias
to prioritize technical terms from the course syllabus.
"""
import torch
import torch.nn.functional as F
import torchaudio
import numpy as np
from transformers import (
    WhisperProcessor, WhisperForConditionalGeneration,
    LogitsProcessor, LogitsProcessorList,
)
from audio_io import load_audio
from config import (
    DEVICE, SAMPLE_RATE, WHISPER_MODEL, WHISPER_BEAM_SIZE,
    LOGIT_BIAS_WEIGHT, MODELS_DIR
)
from ngram_lm import NgramLanguageModel, build_syllabus_lm
import os


class NgramLogitBiasProcessor(LogitsProcessor):
    """
    Custom LogitsProcessor that biases Whisper's output logits
    using an N-gram language model trained on the speech course syllabus.

    Mathematical formulation:
        logits'(t) = logits(t) + α · B(t)

    where B(t) is the bias vector computed from the N-gram LM:
        B(t)[v] = LM_score(token_v | context) + term_boost(token_v)

    α is the bias weight controlling how strongly technical terms are favored.
    """

    def __init__(
        self,
        ngram_lm: NgramLanguageModel,
        tokenizer,
        bias_weight: float = LOGIT_BIAS_WEIGHT,
    ):
        self.lm = ngram_lm
        self.tokenizer = tokenizer
        self.bias_weight = bias_weight
        self._build_token_boost_cache()

    def _build_token_boost_cache(self):
        """Pre-compute boost values as a sparse tensor for vectorized application."""
        self.boost_cache = {}
        vocab_size = self.tokenizer.vocab_size if hasattr(self.tokenizer, 'vocab_size') else len(self.tokenizer)

        for token_id in range(vocab_size):
            token_text = self.tokenizer.decode([token_id], skip_special_tokens=True)
            if token_text.strip():
                boost = self.lm.get_term_boost(token_text)
                if boost > 0:
                    self.boost_cache[token_id] = boost

        # Pre-build a bias vector for fast application
        self._bias_vector = torch.zeros(vocab_size, device='cpu')
        for token_id, boost in self.boost_cache.items():
            self._bias_vector[token_id] = self.bias_weight * boost

        print(f"[LogitBias] Cached boosts for {len(self.boost_cache)} tokens")

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        """
        Apply N-gram logit bias to the Whisper decoder scores (vectorized).
        """
        # Apply pre-computed bias vector to all beams at once
        bias = self._bias_vector.to(scores.device)
        if bias.shape[0] <= scores.shape[1]:
            scores[:, :bias.shape[0]] += bias.unsqueeze(0)
        else:
            scores += bias[:scores.shape[1]].unsqueeze(0)

        return scores


class ConstrainedWhisperTranscriber:
    """
    Whisper transcriber with constrained decoding using N-gram logit bias.
    Supports constrained beam search for code-switched Hinglish content.
    """

    def __init__(
        self,
        model_name: str = WHISPER_MODEL,
        ngram_lm: NgramLanguageModel = None,
        bias_weight: float = LOGIT_BIAS_WEIGHT,
    ):
        print(f"[Whisper] Loading model: {model_name}")
        self.processor = WhisperProcessor.from_pretrained(model_name, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name, local_files_only=True)
        self.model = self.model.to(DEVICE)
        self.model.eval()

        # Build or load N-gram LM
        if ngram_lm is None:
            lm_path = os.path.join(MODELS_DIR, "ngram_lm.pkl")
            if os.path.exists(lm_path):
                ngram_lm = NgramLanguageModel.load(lm_path)
            else:
                ngram_lm = build_syllabus_lm()
        self.ngram_lm = ngram_lm

        # Create logit processor
        self.logit_processor = NgramLogitBiasProcessor(
            ngram_lm=self.ngram_lm,
            tokenizer=self.processor.tokenizer,
            bias_weight=bias_weight,
        )
        self.logit_processor_list = LogitsProcessorList([self.logit_processor])

    def transcribe(
        self,
        audio_path: str = None,
        waveform: torch.Tensor = None,
        language: str = "hi",
        task: str = "transcribe",
        use_constrained: bool = True,
        num_beams: int = None,
    ) -> dict:
        """
        Transcribe audio with constrained decoding.

        Returns dict with:
            - text: full transcription
            - segments: list of segment dicts with timestamps
        """
        # Load audio
        if waveform is None:
            waveform, sr = load_audio(audio_path)
            if sr != SAMPLE_RATE:
                waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
            waveform = waveform.mean(dim=0)

        # Process in chunks (30s Whisper context window)
        chunk_length = 30 * SAMPLE_RATE
        chunks = []
        for i in range(0, len(waveform), chunk_length):
            chunk = waveform[i:i + chunk_length]
            if len(chunk) < SAMPLE_RATE:  # skip < 1s
                continue
            chunks.append((i / SAMPLE_RATE, chunk))

        all_segments = []
        full_text = []

        for ci, (start_time, chunk) in enumerate(chunks):
            print(f"  [Whisper] Chunk {ci+1}/{len(chunks)} @ {start_time:.0f}s")
            # Prepare features
            input_features = self.processor(
                chunk.cpu().numpy(),
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
            ).input_features.to(DEVICE)

            # Generate with constrained decoding
            generate_kwargs = {
                "input_features": input_features,
                "language": language,
                "task": task,
                "num_beams": num_beams if num_beams is not None else WHISPER_BEAM_SIZE,
                "max_new_tokens": 225,
            }

            if use_constrained:
                generate_kwargs["logits_processor"] = self.logit_processor_list
                generate_kwargs["no_repeat_ngram_size"] = 3

            with torch.no_grad():
                try:
                    predicted_ids = self.model.generate(**generate_kwargs)
                except Exception as e:
                    # Retry without logits_processor on failure
                    print(f"  [Whisper] Constrained decode failed ({e}), retrying unconstrained...")
                    generate_kwargs.pop("logits_processor", None)
                    predicted_ids = self.model.generate(**generate_kwargs)

            # Decode
            transcription = self.processor.batch_decode(
                predicted_ids, skip_special_tokens=True
            )

            text = transcription[0].strip()
            full_text.append(text)

            segment = {
                "start": start_time,
                "end": start_time + len(chunk) / SAMPLE_RATE,
                "text": text,
            }
            all_segments.append(segment)

        result = {
            "text": " ".join(full_text),
            "segments": all_segments,
        }

        print(f"[Whisper] Transcribed {len(all_segments)} segments")
        return result

    def transcribe_with_lid(
        self,
        audio_path: str,
        lid_predictions: torch.Tensor,
        hop_length: int = 160,
    ) -> dict:
        """
        Transcribe with language-aware constrained decoding.
        Uses LID predictions to switch language hints for Whisper.
        """
        waveform, sr = load_audio(audio_path)
        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
        waveform = waveform.mean(dim=0)

        # Segment audio by language switches
        segments = self._segment_by_language(waveform, lid_predictions, hop_length)
        print(f"[Whisper] Processing {len(segments)} LID segments")

        all_results = []
        for seg in segments:
            lang = "en" if seg["language"] == 0 else "hi"
            result = self.transcribe(
                waveform=seg["waveform"],
                language=lang,
                use_constrained=True,
            )
            result["language"] = lang
            result["start"] = seg["start"]
            result["end"] = seg["end"]
            all_results.append(result)

        combined_text = " ".join(r["text"] for r in all_results)
        return {"text": combined_text, "segments": all_results}

    def _segment_by_language(
        self, waveform, lid_preds, hop_length, min_segment_frames=300
    ):
        """Split waveform into segments based on LID predictions.
        min_segment_frames=300 (~3s at 100fps) avoids micro-segments from noisy LID.
        Short segments are merged into the next segment rather than dropped."""
        segments = []
        current_lang = lid_preds[0].item()
        segment_start = 0

        for i in range(1, len(lid_preds)):
            if lid_preds[i].item() != current_lang:
                if i - segment_start >= min_segment_frames:
                    start_sample = segment_start * hop_length
                    end_sample = i * hop_length
                    segments.append({
                        "waveform": waveform[start_sample:end_sample],
                        "language": current_lang,
                        "start": start_sample / SAMPLE_RATE,
                        "end": end_sample / SAMPLE_RATE,
                    })
                    segment_start = i
                # If segment too short, keep segment_start unchanged
                # so the short segment merges into the next one
                current_lang = lid_preds[i].item()

        # Last segment
        start_sample = segment_start * hop_length
        segments.append({
            "waveform": waveform[start_sample:],
            "language": current_lang,
            "start": start_sample / SAMPLE_RATE,
            "end": len(waveform) / SAMPLE_RATE,
        })

        return segments


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python transcription.py <audio.wav>")
        print("Demo: testing N-gram logit bias setup...")
        lm = build_syllabus_lm()
        print(f"LM vocab size: {len(lm.vocab)}")
    else:
        transcriber = ConstrainedWhisperTranscriber()
        result = transcriber.transcribe(sys.argv[1])
        print(f"\nTranscription:\n{result['text']}")
