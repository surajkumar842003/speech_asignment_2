"""
N-gram Language Model for logit biasing during Whisper decoding.
Trained on the Speech Course Syllabus to prioritize technical terms.
"""
import torch
import numpy as np
from collections import defaultdict
import pickle
import os
import re
from config import NGRAM_ORDER, NGRAM_SMOOTHING, SYLLABUS_TERMS, SYLLABUS_TEXT, MODELS_DIR


class NgramLanguageModel:
    """
    Character-level and word-level N-gram LM.
    Used to bias Whisper's logits toward technical terms from the syllabus.
    """

    def __init__(self, order: int = NGRAM_ORDER, smoothing: float = NGRAM_SMOOTHING):
        self.order = order
        self.smoothing = smoothing
        self.char_ngrams = defaultdict(lambda: defaultdict(float))
        self.char_totals = defaultdict(float)
        self.word_ngrams = defaultdict(lambda: defaultdict(float))
        self.word_totals = defaultdict(float)
        self.vocab = set()
        self.char_vocab = set()

    def _tokenize(self, text: str) -> list:
        """Simple whitespace tokenizer with lowercasing."""
        return re.findall(r'\b\w+\b', text.lower())

    def train_on_text(self, text: str):
        """Train both character-level and word-level n-grams."""
        self._train_char_ngrams(text.lower())
        words = self._tokenize(text)
        self._train_word_ngrams(words)

    def train_on_terms(self, terms: list):
        """Train on a list of technical terms."""
        for term in terms:
            term = term.lower()
            self._train_char_ngrams(term)
            self.vocab.add(term)

        # Also train word bigrams from terms list
        for i in range(len(terms) - 1):
            context = terms[i].lower()
            word = terms[i + 1].lower()
            self.word_ngrams[(context,)][word] += 1.0
            self.word_totals[(context,)] += 1.0

    def _train_char_ngrams(self, text: str):
        """Build character n-gram counts."""
        text = "^" * (self.order - 1) + text + "$"
        for ch in text:
            self.char_vocab.add(ch)

        for n in range(1, self.order + 1):
            for i in range(len(text) - n):
                context = text[i:i + n - 1] if n > 1 else ""
                char = text[i + n - 1]
                self.char_ngrams[context][char] += 1.0
                self.char_totals[context] += 1.0

    def _train_word_ngrams(self, words: list):
        """Build word n-gram counts."""
        for w in words:
            self.vocab.add(w)

        padded = ["<s>"] * (self.order - 1) + words + ["</s>"]
        for n in range(1, min(self.order, 3) + 1):
            for i in range(len(padded) - n):
                context = tuple(padded[i:i + n - 1]) if n > 1 else ()
                word = padded[i + n - 1]
                self.word_ngrams[context][word] += 1.0
                self.word_totals[context] += 1.0

    def char_log_prob(self, context: str, char: str) -> float:
        """Get log probability of a character given context (with smoothing)."""
        vocab_size = max(len(self.char_vocab), 1)

        # Backoff through shorter contexts
        for n in range(min(len(context), self.order - 1), -1, -1):
            ctx = context[-n:] if n > 0 else ""
            if ctx in self.char_ngrams:
                count = self.char_ngrams[ctx].get(char, 0.0)
                total = self.char_totals[ctx]
                prob = (count + self.smoothing) / (total + self.smoothing * vocab_size)
                return np.log(prob + 1e-10)

        return np.log(1.0 / vocab_size)

    def word_log_prob(self, context: tuple, word: str) -> float:
        """Get log probability of a word given context."""
        vocab_size = max(len(self.vocab), 1)

        for n in range(min(len(context), self.order - 1), -1, -1):
            ctx = context[-n:] if n > 0 else ()
            if ctx in self.word_ngrams:
                count = self.word_ngrams[ctx].get(word, 0.0)
                total = self.word_totals[ctx]
                prob = (count + self.smoothing) / (total + self.smoothing * vocab_size)
                return np.log(prob + 1e-10)

        return np.log(1.0 / vocab_size)

    def score_token(self, token_text: str, context_text: str = "") -> float:
        """
        Score a token (word/subword) given preceding context.
        Returns a combined log probability from char and word n-grams.
        """
        # Character-level score
        char_score = 0.0
        char_ctx = context_text[-self.order:] if context_text else ""
        for ch in token_text:
            char_score += self.char_log_prob(char_ctx, ch)
            char_ctx = (char_ctx + ch)[-(self.order - 1):]

        # Word-level score (if token is a complete word)
        word_score = 0.0
        token_lower = token_text.strip().lower()
        if token_lower in self.vocab:
            # Boost for technical terms
            word_score = 2.0

        ctx_words = self._tokenize(context_text)
        ctx_tuple = tuple(ctx_words[-(self.order - 1):]) if ctx_words else ()
        word_score += self.word_log_prob(ctx_tuple, token_lower)

        return char_score + word_score

    def get_term_boost(self, token_text: str) -> float:
        """
        Return a boost value if the token is (part of) a technical term.
        Used for logit biasing in Whisper decoding.
        """
        token_lower = token_text.strip().lower()
        if not token_lower:
            return 0.0

        # Exact match
        if token_lower in self.vocab:
            return 3.0

        # Prefix/substring match (only for tokens >= 3 chars)
        if len(token_lower) >= 3:
            for term in self.vocab:
                if term.startswith(token_lower):
                    return 1.5
                if len(token_lower) >= 4 and token_lower in term:
                    return 1.0

        return 0.0

    def save(self, path: str):
        """Save model to disk."""
        data = {
            "order": self.order,
            "smoothing": self.smoothing,
            "char_ngrams": dict(self.char_ngrams),
            "char_totals": dict(self.char_totals),
            "word_ngrams": dict(self.word_ngrams),
            "word_totals": dict(self.word_totals),
            "vocab": self.vocab,
            "char_vocab": self.char_vocab,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"[N-gram LM] Saved to {path}")

    @classmethod
    def load(cls, path: str) -> "NgramLanguageModel":
        """Load model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        lm = cls(order=data["order"], smoothing=data["smoothing"])
        lm.char_ngrams = defaultdict(lambda: defaultdict(float), data["char_ngrams"])
        lm.char_totals = defaultdict(float, data["char_totals"])
        lm.word_ngrams = defaultdict(lambda: defaultdict(float), data["word_ngrams"])
        lm.word_totals = defaultdict(float, data["word_totals"])
        lm.vocab = data["vocab"]
        lm.char_vocab = data["char_vocab"]
        return lm


def build_syllabus_lm() -> NgramLanguageModel:
    """Build and save N-gram LM from course syllabus."""
    lm = NgramLanguageModel()
    lm.train_on_text(SYLLABUS_TEXT)
    lm.train_on_terms(SYLLABUS_TERMS)

    # Save
    save_path = os.path.join(MODELS_DIR, "ngram_lm.pkl")
    lm.save(save_path)
    print(f"[N-gram LM] Vocabulary size: {len(lm.vocab)}")
    print(f"[N-gram LM] Character vocab: {len(lm.char_vocab)}")
    return lm


if __name__ == "__main__":
    lm = build_syllabus_lm()

    # Test scoring
    test_tokens = ["stochastic", "cepstrum", "hello", "the", "spectrogram"]
    for t in test_tokens:
        score = lm.score_token(t)
        boost = lm.get_term_boost(t)
        print(f"  '{t}': score={score:.3f}, boost={boost:.1f}")
