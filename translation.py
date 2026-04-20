"""
Task 2.2 – Semantic Translation
Translate code-switched transcript (English-Hindi) to Maithili (LRL).
Uses the parallel corpus + rule-based transliteration for uncovered words.
"""
import re
from parallel_corpus import (
    get_en_to_maithili_dict,
    get_hi_to_maithili_dict,
    get_en_to_hindi_dict,
)
from ipa_converter import HinglishIPAConverter


# ─── Hindi to Maithili Transliteration Rules ─────────────
# Systematic phonological correspondences between Hindi and Maithili
HINDI_TO_MAITHILI_RULES = [
    # Verb endings
    (r'करना$', 'करब'), (r'होना$', 'होएब'), (r'जाना$', 'जाएब'),
    (r'आना$', 'आएब'), (r'देना$', 'देब'), (r'लेना$', 'लेब'),
    (r'सुनना$', 'सुनब'), (r'बोलना$', 'बाजब'), (r'देखना$', 'देखब'),
    (r'लिखना$', 'लिखब'), (r'पढ़ना$', 'पढ़ब'), (r'समझना$', 'बुझब'),
    (r'रहना$', 'रहब'), (r'चलना$', 'चलब'), (r'खाना$', 'खाएब'),
    (r'पीना$', 'पीब'), (r'सोना$', 'सुतब'), (r'उठना$', 'उठब'),
    (r'बैठना$', 'बैसब'), (r'करता$', 'करैत'), (r'करते$', 'करैत'),
    (r'होता$', 'होइत'), (r'होते$', 'होइत'),
    # Postpositions
    (r'में$', 'मे'), (r'से$', 'सँ'), (r'को$', 'केँ'),
    (r'का$', 'के'), (r'की$', 'के'), (r'के$', 'के'),
    (r'पर$', 'पर'), (r'तक$', 'तक'), (r'साथ$', 'संग'),
    # Pronouns
    (r'^मैं$', 'हम'), (r'^तुम$', 'अहाँ'), (r'^वह$', 'ओ'),
    (r'^यह$', 'ई'), (r'^हम$', 'हमसब'), (r'^वे$', 'ओसब'),
    (r'^ये$', 'ईसब'), (r'^मेरा$', 'हमर'), (r'^तेरा$', 'अहाँक'),
    (r'^उसका$', 'ओकर'), (r'^इसका$', 'एकर'),
    # Common words
    (r'^और$', 'आ'), (r'^लेकिन$', 'मुदा'), (r'^क्योंकि$', 'किएक तँ'),
    (r'^इसलिए$', 'तें'), (r'^अब$', 'एखन'), (r'^यहाँ$', 'एतय'),
    (r'^वहाँ$', 'ओतय'), (r'^कब$', 'कखन'), (r'^कहाँ$', 'कतय'),
    (r'^कैसे$', 'कोना'), (r'^क्या$', 'की'), (r'^कौन$', 'के'),
    (r'^क्यों$', 'किएक'), (r'^बहुत$', 'बहुत'), (r'^अच्छा$', 'नीक'),
    (r'^भी$', 'सेहो'), (r'^नहीं$', 'नहि'),
    # Generic verb form conversion: -ना → -ब
    (r'ना$', 'ब'),
    # -ता/ते → -ैत (habitual)
    (r'ता$', 'ैत'), (r'ते$', 'ैत'),
]


class MaithiliTranslator:
    """
    Translate code-switched English-Hindi text to Maithili.
    Strategy:
    1. Dictionary lookup from parallel corpus
    2. Rule-based transliteration for Hindi words
    3. Phonetic transliteration for uncovered English words
    4. Keep technical terms as-is when no Maithili equivalent exists
    """

    def __init__(self):
        self.en_to_mai = get_en_to_maithili_dict()
        self.hi_to_mai = get_hi_to_maithili_dict()
        self.en_to_hi = get_en_to_hindi_dict()
        self.ipa_converter = HinglishIPAConverter()
        self.rules = [(re.compile(pat), repl) for pat, repl in HINDI_TO_MAITHILI_RULES]

    def _is_devanagari(self, text: str) -> bool:
        return bool(re.search(r'[\u0900-\u097F]', text))

    def _transliterate_hindi_to_maithili(self, word: str) -> str:
        """Apply rule-based transliteration for Hindi → Maithili."""
        result = word
        for pattern, replacement in self.rules:
            result = pattern.sub(replacement, result)
        return result

    def _transliterate_english_to_maithili(self, word: str) -> str:
        """Transliterate English word to Devanagari (for Maithili)."""
        # Simple English-to-Devanagari phonetic transliteration
        en_to_dev = {
            'a': 'अ', 'b': 'ब', 'c': 'क', 'd': 'ड', 'e': 'ए',
            'f': 'फ', 'g': 'ग', 'h': 'ह', 'i': 'इ', 'j': 'ज',
            'k': 'क', 'l': 'ल', 'm': 'म', 'n': 'न', 'o': 'ओ',
            'p': 'प', 'q': 'क', 'r': 'र', 's': 'स', 't': 'ट',
            'u': 'उ', 'v': 'व', 'w': 'व', 'x': 'क्स', 'y': 'य',
            'z': 'ज़',
            'th': 'थ', 'sh': 'श', 'ch': 'च', 'ph': 'फ',
        }
        result = []
        word_lower = word.lower()
        i = 0
        while i < len(word_lower):
            if i + 1 < len(word_lower):
                bigram = word_lower[i:i+2]
                if bigram in en_to_dev:
                    result.append(en_to_dev[bigram])
                    i += 2
                    continue
            ch = word_lower[i]
            if ch in en_to_dev:
                result.append(en_to_dev[ch])
            else:
                result.append(ch)
            i += 1
        return ''.join(result)

    def translate_word(self, word: str, language: str = None) -> str:
        """
        Translate a single word to Maithili.
        language: 'english', 'hindi', or None (auto-detect)
        """
        word_stripped = word.strip()
        if not word_stripped:
            return word

        # Preserve punctuation
        punct = ''
        clean = word_stripped
        if clean and clean[-1] in '.,;:!?।':
            punct = clean[-1]
            clean = clean[:-1]

        # 1. Dictionary lookup (English)
        if clean.lower() in self.en_to_mai:
            return self.en_to_mai[clean.lower()] + punct

        # 2. Dictionary lookup (Hindi)
        if clean in self.hi_to_mai:
            return self.hi_to_mai[clean] + punct

        # 3. Auto-detect and transliterate
        if language is None:
            if self._is_devanagari(clean):
                language = 'hindi'
            else:
                language = 'english'

        if language == 'hindi':
            return self._transliterate_hindi_to_maithili(clean) + punct
        else:
            # For technical English terms, keep as-is (common in Maithili academic context)
            if len(clean) <= 3 or clean.isupper():
                return clean + punct  # Acronyms stay
            return clean + punct  # Keep English technical terms

    def translate_text(self, text: str, word_languages: list = None) -> str:
        """
        Translate full text to Maithili.

        Args:
            text: Input code-switched text
            word_languages: Optional list of language tags per word
        """
        words = text.split()
        translated = []

        for i, word in enumerate(words):
            lang = word_languages[i] if word_languages and i < len(word_languages) else None
            translated.append(self.translate_word(word, lang))

        return ' '.join(translated)

    def translate_segments(self, segments: list) -> list:
        """
        Translate a list of transcription segments to Maithili.
        Each segment: {"text": str, "language": str, ...}
        """
        translated_segments = []
        for seg in segments:
            lang = seg.get("language", None)
            # Build per-word language list from segment language tag
            word_langs = [lang] * len(seg["text"].split()) if lang else None
            translated_text = self.translate_text(seg["text"], word_langs)
            translated_seg = {**seg, "text_maithili": translated_text}
            translated_segments.append(translated_seg)
        return translated_segments


def translate_to_maithili(text: str, word_languages: list = None) -> str:
    """Convenience function for translation."""
    translator = MaithiliTranslator()
    return translator.translate_text(text, word_languages)


if __name__ == "__main__":
    translator = MaithiliTranslator()

    test_texts = [
        "Hello students, aaj hum speech recognition ke baare mein padhenge",
        "The stochastic process is very important",
        "यह एक example है speech processing का",
        "Cepstral analysis mein hum frequency domain mein kaam karte hain",
    ]

    for text in test_texts:
        translated = translator.translate_text(text)
        print(f"Source:    {text}")
        print(f"Maithili: {translated}")
        print()
