"""Forced alignment of each clean block (MMS_FA + uroman) -> per-character durations in mel frames.

Words are romanized with uroman and aligned with torchaudio's MMS_FA (wav2vec2, 20 ms frames).
Each word's span is spread evenly over its Arabic characters; the gap before a word goes to
the space token; leading / trailing silence goes to the ^ / $ tokens. Frames are counted at the
Vocos mel rate (24 kHz, hop 256), so the durations sum exactly to the block's mel length.

usage: align.py TRANSCRIPT SEGDIR OUT.json
"""
import json, re, sys
import numpy as np, soundfile as sf, librosa, torch, torchaudio
import uroman as ur

SR, HOP = 24000, 256
tr, segdir, outp = sys.argv[1:4]
bundle = torchaudio.pipelines.MMS_FA
model = bundle.get_model(); model.eval()
labels = bundle.get_dict()
rom = ur.Uroman()

blocks = []
for line in open(tr, encoding="utf-8"):
    if not line.strip() or line.startswith("#"):
        continue
    sid, _, text = [p.strip() for p in line.split("|", 2)]
    text = re.sub(r"\s+", " ", text)
    y, sr = sf.read(f"{segdir}/{sid}.wav"); y = y.astype(np.float32)
    n_mel = len(y) // HOP + 1                       # vocos center=True frame count
    y16 = torch.from_numpy(librosa.resample(y, orig_sr=sr, target_sr=16000)).unsqueeze(0)
    words = text.split(" ")
    romw = []
    for w in words:
        r = "".join(c for c in rom.romanize_string(w).lower() if c in labels and c != "-")
        romw.append(r or "a")
    tokens = [labels[c] for r in romw for c in r]
    with torch.inference_mode():
        em, _ = model(y16)
        em = torch.log_softmax(em, dim=-1)
    ali, scores = torchaudio.functional.forced_align(em, torch.tensor([tokens], dtype=torch.int32), blank=0)
    spans = torchaudio.functional.merge_tokens(ali[0], scores[0].exp())
    ratio = (len(y) / sr) / em.shape[1]             # seconds per emission frame
    # group token spans into words
    k, wspans = 0, []
    for r in romw:
        sp = spans[k:k + len(r)]; k += len(r)
        wspans.append((sp[0].start * ratio, sp[-1].end * ratio))
    to_f = lambda t: int(round(t * SR / HOP))
    chars, durs = ["^"], [to_f(wspans[0][0])]
    prev_end = wspans[0][0]
    for i, (w, (a, b)) in enumerate(zip(words, wspans)):
        if i > 0:
            chars.append(" "); durs.append(max(0, to_f(a) - to_f(prev_end)))
        fa, fb = to_f(a), to_f(b)
        n = len(w); edges = np.linspace(fa, fb, n + 1).round().astype(int)
        chars += list(w); durs += list(np.diff(edges))
        prev_end = b
    chars.append("$"); durs.append(max(0, n_mel - sum(durs)))
    assert sum(durs) == n_mel, (sid, sum(durs), n_mel)
    blocks.append({"id": sid, "text": text, "chars": chars, "durs": [int(d) for d in durs], "n_mel": n_mel,
                   "words": [{"w": w, "start": round(a, 2), "end": round(b, 2)} for w, (a, b) in zip(words, wspans)]})
    print(sid, " ".join(f"{x['w']}[{x['start']}-{x['end']}]" for x in blocks[-1]["words"]), flush=True)
json.dump(blocks, open(outp, "w"), ensure_ascii=False, indent=1)
