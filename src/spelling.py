"""Restore missing Turkish letters and fix small typos before the model reads a complaint."""
import re
from collections import Counter, defaultdict

from label_rules import turkish_lower

TURKISH_LETTERS = "çğıöşü"
TO_PLAIN = str.maketrans(TURKISH_LETTERS + "âîû", "cgiosuaiu")
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
MIN_COUNT = 5        # Şikayetlerde daha seyrek geçen kelime, harf hatası düzeltmesinde hedef olamaz
MAX_PIECES = 2       # BERTurk kelimeyi en çok iki parçada tanıyorsa kelime geçerli sayılır: "burs" + "u"
MIN_LENGTH = 5       # Kısa kelimede tek harf anlamı değiştirir, dokunma
# Konuşma dilindeki ekler: "alinmio" -> "alinmiyor", "korkuyoz" -> "korkuyoruz"
SPOKEN_ENDINGS = [(re.compile(r"([iu])y?o$"), r"\1yor"), (re.compile(r"([iu])y?oz$"), r"\1yoruz"),
                  (re.compile(r"([iu])y?om$"), r"\1yorum"), (re.compile(r"([iu])y?olar$"), r"\1yorlar")]


class SpellingFixer:
    def __init__(self, texts, tokenizer):
        """Learn spellings from the training texts and from the vocabulary of BERTurk."""
        self.tokenizer = tokenizer
        # "copler" yazımının altında, şikayetlerde görülen "çöpler" ve kaç kez geçtiği durur
        self.spellings = defaultdict(Counter)
        for text in texts:
            for word in re.findall(r"[^\W\d_]+", turkish_lower(text)):
                self.spellings[word.translate(TO_PLAIN)][word] += 1
        for word in tokenizer.get_vocab():
            if word.isalpha() and word == turkish_lower(word) and len(word) > 2:
                self.spellings[word.translate(TO_PLAIN)][word] += 1

    def fix(self, text: str) -> str:
        # Hiç Türkçe harf yoksa kişi hızlı yazıyordur: harf hatalarını da ara.
        # Türkçe harf kullanan kişinin düzgün kelimelerine dokunmuyoruz.
        careless = not any(letter in TURKISH_LETTERS + "ÇĞİÖŞÜ" for letter in text)
        text = turkish_lower(text)
        if careless:
            text = text.translate(TO_PLAIN)   # Büyük "I" küçülünce "ı" olmuştu, geri al
        return re.sub(r"[^\W\d_]+", lambda match: self._fix_word(match[0], careless), text)

    def _fix_word(self, word: str, careless: bool) -> str:
        if word != word.translate(TO_PLAIN):
            return word                       # Türkçe harfi zaten var, "ölmüş" "olmuş" olmasın
        restored = self._most_common([word])
        if restored:
            # "ol" ve "öl" gibi iki yazım da geçerliyse ancak açık fark varsa değiştir
            seen = self.spellings[word]
            return restored if seen[restored] >= 3 * seen[word] else word
        if not careless or len(word) < MIN_LENGTH:
            return word
        for ending, full_form in SPOKEN_ENDINGS:
            if ending.search(word):
                spoken = self._most_common([ending.sub(full_form, word)])
                if spoken:
                    return spoken
        if len(self.tokenizer.tokenize(word)) <= MAX_PIECES:
            return word                       # Geçerli kelime: "bursu" "kursu" olmasın
        return self._most_common(self._one_letter_away(word), MIN_COUNT) or word

    def _most_common(self, plain_words, minimum: int = 1) -> str | None:
        options = {word: count for plain in plain_words if plain in self.spellings
                   for word, count in self.spellings[plain].items() if count >= minimum}
        return max(options, key=options.get) if options else None

    @staticmethod
    def _one_letter_away(word: str) -> set[str]:
        """Every string reached by deleting, swapping, changing or adding one letter."""
        cuts = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        deleted = {a + b[1:] for a, b in cuts if b}
        swapped = {a + b[1] + b[0] + b[2:] for a, b in cuts if len(b) > 1}
        changed = {a + c + b[1:] for a, b in cuts if b for c in ALPHABET}
        added = {a + c + b for a, b in cuts for c in ALPHABET}
        return deleted | swapped | changed | added
