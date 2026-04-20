"""
Task 2.1 – IPA Unified Representation
Custom Hinglish-to-IPA mapping that handles code-switched text.
Standard G2P tools fail on code-switching; this module implements
a language-aware G2P pipeline with a custom mapping layer.
"""
import re


# ─── Hindi (Devanagari) to IPA Mapping ───────────────────
HINDI_TO_IPA = {
    # Vowels
    'अ': 'ə', 'आ': 'aː', 'इ': 'ɪ', 'ई': 'iː', 'उ': 'ʊ', 'ऊ': 'uː',
    'ए': 'eː', 'ऐ': 'æː', 'ओ': 'oː', 'औ': 'ɔː', 'ऋ': 'r̩',
    # Vowel matras
    'ा': 'aː', 'ि': 'ɪ', 'ी': 'iː', 'ु': 'ʊ', 'ू': 'uː',
    'े': 'eː', 'ै': 'æː', 'ो': 'oː', 'ौ': 'ɔː', 'ृ': 'r̩',
    # Consonants
    'क': 'k', 'ख': 'kʰ', 'ग': 'ɡ', 'घ': 'ɡʱ', 'ङ': 'ŋ',
    'च': 'tʃ', 'छ': 'tʃʰ', 'ज': 'dʒ', 'झ': 'dʒʱ', 'ञ': 'ɲ',
    'ट': 'ʈ', 'ठ': 'ʈʰ', 'ड': 'ɖ', 'ढ': 'ɖʱ', 'ण': 'ɳ',
    'त': 't̪', 'थ': 't̪ʰ', 'द': 'd̪', 'ध': 'd̪ʱ', 'न': 'n',
    'प': 'p', 'फ': 'pʰ', 'ब': 'b', 'भ': 'bʱ', 'म': 'm',
    'य': 'j', 'र': 'r', 'ल': 'l', 'व': 'ʋ',
    'श': 'ʃ', 'ष': 'ʂ', 'स': 's', 'ह': 'ɦ',
    # Nukta consonants
    'क़': 'q', 'ख़': 'x', 'ग़': 'ɣ', 'ज़': 'z', 'फ़': 'f', 'ड़': 'ɽ', 'ढ़': 'ɽʱ',
    # Special
    '्': '', 'ं': 'ŋ', 'ँ': '̃', 'ः': 'ɦ', 'ऽ': '',
    '।': '.', '॥': '.',
}

# ─── Romanized Hindi (Hinglish) to IPA ───────────────────
HINGLISH_TO_IPA = {
    # Common Hinglish romanizations → IPA
    'aa': 'aː', 'ee': 'iː', 'oo': 'uː', 'ai': 'æː', 'au': 'ɔː',
    'ei': 'eː', 'ou': 'oː',
    'sh': 'ʃ', 'ch': 'tʃ', 'chh': 'tʃʰ', 'th': 't̪ʰ', 'dh': 'd̪ʱ',
    'ph': 'pʰ', 'bh': 'bʱ', 'gh': 'ɡʱ', 'kh': 'kʰ', 'jh': 'dʒʱ',
    'ng': 'ŋ', 'ny': 'ɲ', 'nh': 'ɲ',
    'tr': 'ʈr', 'dr': 'ɖr',
    # Retroflex
    'tt': 'ʈ', 'dd': 'ɖ', 'nn': 'ɳ',
    # Single consonants
    'k': 'k', 'g': 'ɡ', 'c': 'tʃ', 'j': 'dʒ', 't': 't̪', 'd': 'd̪',
    'n': 'n', 'p': 'p', 'b': 'b', 'm': 'm', 'y': 'j', 'r': 'r',
    'l': 'l', 'v': 'ʋ', 'w': 'ʋ', 's': 's', 'h': 'ɦ', 'f': 'f',
    'z': 'z', 'q': 'q', 'x': 'x',
    # Vowels
    'a': 'ə', 'e': 'eː', 'i': 'ɪ', 'o': 'oː', 'u': 'ʊ',
}

# ─── English (CMU-style) to IPA ──────────────────────────
ENGLISH_PHONEME_TO_IPA = {
    'AA': 'ɑː', 'AE': 'æ', 'AH': 'ʌ', 'AO': 'ɔː', 'AW': 'aʊ',
    'AY': 'aɪ', 'B': 'b', 'CH': 'tʃ', 'D': 'd', 'DH': 'ð',
    'EH': 'ɛ', 'ER': 'ɝ', 'EY': 'eɪ', 'F': 'f', 'G': 'ɡ',
    'HH': 'h', 'IH': 'ɪ', 'IY': 'iː', 'JH': 'dʒ', 'K': 'k',
    'L': 'l', 'M': 'm', 'N': 'n', 'NG': 'ŋ', 'OW': 'oʊ',
    'OY': 'ɔɪ', 'P': 'p', 'R': 'ɹ', 'S': 's', 'SH': 'ʃ',
    'T': 't', 'TH': 'θ', 'UH': 'ʊ', 'UW': 'uː', 'V': 'v',
    'W': 'w', 'Y': 'j', 'Z': 'z', 'ZH': 'ʒ',
}

# ─── English letter-to-IPA rules ─────────────────────────
ENGLISH_RULES = [
    # Multi-character rules (order matters: longer first)
    (r'tion', 'ʃən'), (r'sion', 'ʒən'), (r'ough', 'ʌf'),
    (r'ight', 'aɪt'), (r'ious', 'iəs'), (r'eous', 'iəs'),
    (r'ture', 'tʃɚ'), (r'ment', 'mənt'), (r'ness', 'nəs'),
    (r'able', 'əbəl'), (r'ible', 'ɪbəl'),
    (r'th', 'θ'), (r'sh', 'ʃ'), (r'ch', 'tʃ'), (r'ph', 'f'),
    (r'wh', 'w'), (r'ck', 'k'), (r'ng', 'ŋ'), (r'qu', 'kw'),
    (r'gh', ''), (r'wr', 'ɹ'), (r'kn', 'n'),
    (r'ee', 'iː'), (r'oo', 'uː'), (r'ea', 'iː'), (r'ou', 'aʊ'),
    (r'ow', 'oʊ'), (r'oi', 'ɔɪ'), (r'oy', 'ɔɪ'), (r'ai', 'eɪ'),
    (r'ay', 'eɪ'), (r'au', 'ɔː'), (r'aw', 'ɔː'),
    # Single letters
    (r'a', 'æ'), (r'b', 'b'), (r'c', 'k'), (r'd', 'd'),
    (r'e', 'ɛ'), (r'f', 'f'), (r'g', 'ɡ'), (r'h', 'h'),
    (r'i', 'ɪ'), (r'j', 'dʒ'), (r'k', 'k'), (r'l', 'l'),
    (r'm', 'm'), (r'n', 'n'), (r'o', 'ɒ'), (r'p', 'p'),
    (r'r', 'ɹ'), (r's', 's'), (r't', 't'), (r'u', 'ʌ'),
    (r'v', 'v'), (r'w', 'w'), (r'x', 'ks'), (r'y', 'j'),
    (r'z', 'z'),
]


class HinglishIPAConverter:
    """
    Convert code-switched Hinglish text to unified IPA representation.
    Handles:
    - Devanagari Hindi text → IPA
    - Romanized Hindi (Hinglish) → IPA
    - English text → IPA
    - Mixed code-switched text with language tags
    """

    def __init__(self):
        # Compile English rules as regex patterns
        self.english_rules = [(re.compile(pat), repl) for pat, repl in ENGLISH_RULES]

    def is_devanagari(self, text: str) -> bool:
        """Check if text contains Devanagari characters."""
        return bool(re.search(r'[\u0900-\u097F]', text))

    def is_english(self, word: str) -> bool:
        """Heuristic: word is English if it's purely ASCII and looks English."""
        if not word.isascii():
            return False
        # Common English function words and patterns
        english_patterns = [
            r'^(the|a|an|is|are|was|were|be|been|being|have|has|had)$',
            r'^(do|does|did|will|would|shall|should|may|might|can|could)$',
            r'^(in|on|at|to|for|of|with|by|from|up|about|into|over)$',
            r'^(and|or|but|not|no|if|then|else|so|yet|both|either|neither)$',
            r'^(this|that|these|those|it|its|they|them|their|we|our|you|your)$',
            r'(tion|sion|ment|ness|ful|less|ing|ous|ive|able|ible|ly)$',
            r'^[A-Z][a-z]+$',  # Capitalized words likely English
        ]
        word_lower = word.lower()
        return any(re.search(p, word_lower) for p in english_patterns)

    def devanagari_to_ipa(self, text: str) -> str:
        """Convert Devanagari text to IPA."""
        ipa = []
        i = 0
        chars = list(text)

        while i < len(chars):
            # Try two-char combinations first
            if i + 1 < len(chars):
                bigram = chars[i] + chars[i + 1]
                if bigram in HINDI_TO_IPA:
                    ipa.append(HINDI_TO_IPA[bigram])
                    i += 2
                    continue

            # Single character
            ch = chars[i]
            if ch in HINDI_TO_IPA:
                ipa.append(HINDI_TO_IPA[ch])
            elif ch == ' ':
                ipa.append(' ')
            elif ch.isascii():
                ipa.append(ch)
            # Skip unknown Devanagari
            i += 1

        return ''.join(ipa)

    def hinglish_to_ipa(self, word: str) -> str:
        """Convert romanized Hindi word to IPA."""
        word_lower = word.lower()
        ipa = []
        i = 0

        while i < len(word_lower):
            matched = False
            # Try longest match first (up to 3 chars)
            for length in [3, 2, 1]:
                substr = word_lower[i:i + length]
                if substr in HINGLISH_TO_IPA:
                    ipa.append(HINGLISH_TO_IPA[substr])
                    i += length
                    matched = True
                    break
            if not matched:
                ipa.append(word_lower[i])
                i += 1

        return ''.join(ipa)

    def english_to_ipa(self, word: str) -> str:
        """Convert English word to approximate IPA using rules."""
        word_lower = word.lower()
        ipa = word_lower

        # Apply rules in order
        result = []
        i = 0
        while i < len(word_lower):
            matched = False
            for pattern, replacement in self.english_rules:
                m = pattern.match(word_lower, i)
                if m:
                    result.append(replacement)
                    i = m.end()
                    matched = True
                    break
            if not matched:
                result.append(word_lower[i])
                i += 1

        return ''.join(result)

    def convert_word(self, word: str, language: str = None) -> str:
        """
        Convert a single word to IPA, with optional language hint.
        language: 'english', 'hindi', or None (auto-detect)
        """
        word = word.strip()
        if not word:
            return ''

        # Auto-detect language if not specified
        if language is None:
            if self.is_devanagari(word):
                language = 'hindi'
            elif self.is_english(word):
                language = 'english'
            else:
                language = 'hinglish'  # Default to Hinglish romanization

        if language == 'hindi':
            return self.devanagari_to_ipa(word)
        elif language == 'english':
            return self.english_to_ipa(word)
        else:
            return self.hinglish_to_ipa(word)

    def convert_text(self, text: str, word_languages: dict = None) -> str:
        """
        Convert full code-switched text to unified IPA string.

        Args:
            text: Input text (may contain Devanagari and Latin script)
            word_languages: Optional dict mapping word index → language tag
                           (from LID predictions)

        Returns:
            Unified IPA string
        """
        words = text.split()
        ipa_words = []

        for i, word in enumerate(words):
            # Check for language tag
            lang = None
            if word_languages and i in word_languages:
                lang = word_languages[i]

            # Remove punctuation for conversion
            punct = ''
            clean_word = word
            if word and word[-1] in '.,;:!?':
                punct = word[-1]
                clean_word = word[:-1]

            ipa = self.convert_word(clean_word, lang)

            # Re-attach punctuation in IPA
            if punct:
                ipa_punct = {'.' : '.', ',': ',', ';': ';', ':': ':',
                             '!': '!', '?': '?'}.get(punct, '')
                ipa += ipa_punct

            ipa_words.append(ipa)

        return ' '.join(ipa_words)

    def convert_with_lid(self, text: str, lid_labels: list) -> str:
        """
        Convert text to IPA using LID labels for each word.
        lid_labels: list of 'english' or 'hindi' per word.
        """
        word_languages = {i: lang for i, lang in enumerate(lid_labels)}
        return self.convert_text(text, word_languages)


def text_to_ipa(text: str, word_languages: dict = None) -> str:
    """Convenience function for IPA conversion."""
    converter = HinglishIPAConverter()
    return converter.convert_text(text, word_languages)


if __name__ == "__main__":
    converter = HinglishIPAConverter()

    test_texts = [
        "Hello students, aaj hum speech recognition ke baare mein padhenge",
        "The stochastic process yahan important hai",
        "Cepstral analysis mein hum frequency domain mein kaam karte hain",
        "यह एक example है speech processing का",
    ]

    for text in test_texts:
        ipa = converter.convert_text(text)
        print(f"Text: {text}")
        print(f"IPA:  {ipa}")
        print()
