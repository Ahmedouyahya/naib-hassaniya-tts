"""Any Hassaniya text -> transcripts our synthesizers can read.

People write Hassaniya in many ways: with or without diacritics (tashkeel), with quotes and dashes, in one
long paragraph. The models were trained on plain, undiacritized, short passages. This front end:

  1. cuts the text into chunks of at most ~MAX characters, at punctuation (. ، ؟ ! — newline), then at spaces
  2. normalizes each chunk: strips diacritics, tatweel and quote marks, and turns dashes into commas
  3. gives every chunk a target duration from the original speaker's rate (10.7 characters/s)

It writes three transcripts in our usual "id | start-end | text" format, with the same chunks and timing:
  OUT_norm.txt  normalized text (what we synthesize)
  OUT_raw.txt   the chunks exactly as written (to test the models on raw input)
  OUT_ref.txt   normalized, punctuation removed (the reference for ASR scoring)

usage: textnorm.py IN.txt OUT_PREFIX [--max 110] [--rate 10.68]
"""
import argparse, re

MARKS = re.compile("[ً-ْٰـ]")          # harakat, shadda, sukun, dagger alef, tatweel
PUNCT = re.compile(r"[،.؟!?:;,«»\"“”—–\-]")


def normalize(t):
    t = MARKS.sub("", t)
    t = re.sub("[«»\"“”]", "", t)
    t = re.sub(r"\s*[—–]\s*", "، ", t)
    t = re.sub(r"\s*([،.؟!])\s*", r"\1 ", t)
    return re.sub(r"\s+", " ", t).strip()


def plain(t):
    return re.sub(r"\s+", " ", PUNCT.sub(" ", normalize(t))).strip()


def chunks(text, mx):
    # phrases end at punctuation or newline; the punctuation stays with its phrase
    phrases = [p.strip() for p in re.findall(r"[^،.؟!—\n]+[،.؟!—]?", text) if p.strip(" ،.؟!—")]
    out, cur = [], ""
    for p in phrases:
        if len(plain(p)) > mx:                         # very long phrase: split at spaces
            words, p_parts, w_cur = p.split(), [], ""
            for w in words:
                if w_cur and len(plain(w_cur + " " + w)) > mx:
                    p_parts.append(w_cur); w_cur = w
                else:
                    w_cur = (w_cur + " " + w).strip()
            p_parts.append(w_cur)
        else:
            p_parts = [p]
        for q in p_parts:
            if cur and len(plain(cur + " " + q)) > mx:
                out.append(cur); cur = q
            else:
                cur = (cur + " " + q).strip()
    if cur: out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--max", type=int, default=110); ap.add_argument("--rate", type=float, default=10.68)
    a = ap.parse_args()
    raw = open(a.inp, encoding="utf-8").read()
    cs = chunks(raw, a.max)
    files = {k: open(f"{a.out}_{k}.txt", "w", encoding="utf-8") for k in ("norm", "raw", "ref")}
    for i, c in enumerate(cs):
        dur = len(plain(c)) / a.rate + 0.15 * len(re.findall("[،.؟!—]", c))   # short pause per punctuation mark
        span = f"0.00-{dur:.2f}"
        for k, txt in (("norm", normalize(c)), ("raw", re.sub(r"\s+", " ", c).strip()), ("ref", plain(c))):
            files[k].write(f"t{i:02d} | {span} | {txt}\n")
        print(f"t{i:02d} {dur:5.2f}s  {plain(c)}")
    print(f"{len(cs)} chunks, {sum(len(plain(c)) for c in cs) / a.rate:.0f} s of speech")


if __name__ == "__main__":
    main()
