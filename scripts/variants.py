"""Spelling variants of Hassaniya text: the same audio is trained with many ways of writing it,
so the model still reads correctly when the test text is spelled differently.

Rules are applied per word with probability p (whole-word lists first, then character rules).
`variant(text, rng, p)` returns one random variant; `fixed_alt(text)` returns one deterministic
"everything-switched" spelling used as a robustness test.
"""
import random, re

# whole-word alternatives (each list = interchangeable spellings of one word)
WORDS = [
    ["اللي", "الي", "إللي"], ["ذالك", "ذلك"], ["هذي", "هاذي", "هاذ"], ["ماهو", "ما هو", "ماه"],
    ["الاستقلال", "لستقلال", "الإستقلال", "استقلال"], ["والاستقلال", "ولستقلال", "و الاستقلال"],
    ["استقلالنا", "ستقلالنا", "إستقلالنا"], ["اللا", "الا", "إلا"], ["وذوك", "و ذوك"],
    ["امللي", "ملي"], ["اياك", "ياك", "إياك"], ["أفهم", "افهم", "إفهم"], ["ظرك", "ضرك", "ذرك"],
    ["فظتنا", "فضتنا"], ["لوگية", "لوقية", "اوقية", "أوگية"], ["گدينا", "قدينا", "كدينا"], ["يگد", "يقد", "يكد"],
    ["يالله", "يالل", "يا الله"], ["بألسنتنا", "بالسنتنا", "بلسنتنا"], ["الاخرى", "الأخرى", "لخرى"],
    ["باطلاقه", "بإطلاقه", "بطلاقه"], ["كافي", "كافى"],
]
ALT = {w: lst for lst in WORDS for w in lst}
CHAR_RULES = [("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي")]


def _word_variant(w, rng, p):
    if w in ALT and rng.random() < p:
        return rng.choice(ALT[w])
    for a, b in CHAR_RULES:
        if a in w and rng.random() < p * 0.5:
            w = w.replace(a, b)
    if w.endswith("ة") and rng.random() < p * 0.5:
        w = w[:-1] + "ه"
    return w


def variant(text, rng=random, p=0.5):
    return re.sub(r"\s+", " ", " ".join(_word_variant(w, rng, p) for w in text.split())).strip()


def fixed_alt(text):
    """Deterministic alternative spelling: for every listed word, the next spelling in its list."""
    out = []
    for w in text.split():
        if w in ALT:
            lst = ALT[w]; w = lst[(lst.index(w) + 1) % len(lst)]
        for a, b in CHAR_RULES:
            w = w.replace(a, b)
        out.append(w)
    return " ".join(out)


if __name__ == "__main__":
    import sys
    rng = random.Random(0)
    for line in open(sys.argv[1], encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            sid, span, text = [x.strip() for x in line.split("|", 2)]
            print(f"{sid} | {span} | {fixed_alt(text)}")
