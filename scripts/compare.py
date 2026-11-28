"""Score every system and write compare.html (all versions on one page).

Per system: CER of soup-w1 ASR (our Hassaniya Whisper) against the text the system was asked
to say, noise floor (10th percentile of 50 ms frame RMS of FULL.wav, dB), duration.
The cleaned original is scored the same way as the anchor.

usage: compare.py   (run from the project root; reads out/*, writes out/compare.json + compare.html)
"""
import json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf, librosa, torch
import torch.distributed.tensor  # noqa: F401  (peft expects it loaded)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "lib"))
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import asr_lora, jiwer

ROOT = Path(".").resolve()
BASE = "DesertMindAI/ASR-hassaniya-whisper-medium-v1"
ADAPTER = __import__("os").environ.get("NAIB_ASR_ADAPTER", "soup-w1")   # LoRA adapter of our Hassaniya Whisper
torch.set_num_threads(8)


def read_tr(p):
    return [[x.strip() for x in l.split("|", 2)] for l in Path(p).read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


CLEAN = read_tr("transcript_clean.txt")
OLD = read_tr("transcript.txt")
ALT = read_tr("transcript_alt.txt")
key = lambda n: -1 if n in ("step0", "pretrained_only") else int(n.split("_")[-1])

# (group, name, folder with <id>.wav + FULL.wav, transcript, note)
systems = [("anchor", "original, cleaned", "work/segs_df", CLEAN, "real recording: Demucs vocals + DeepFilterNet, applause removed")]
for grp, d, tr, note in [("run 1 (noisy)", "out/run1/synth", OLD, "12 noisy segments incl. applause, 600 steps lr 1e-5"),
                         ("run 2 (vocals)", "out/run2/synth", CLEAN, "8 speech-only blocks (Demucs), 800 steps lr 2e-5"),
                         ("final (vocals+DF)", "out/final/synth", CLEAN, "8 blocks, Demucs + DeepFilterNet, final text, 1000 steps lr 2e-5"),
                         ("variants", "out/variants/synth", CLEAN, "as final + trained on random re-spellings (p=0.5)"),
                         ("ALT spelling test: variants", "out/variants/synth_alt", ALT, "variants model reading a DIFFERENTLY spelled text"),
                         ("NAIB-Tiny-HS", "out/tiny_hs/synth", CLEAN, "small model from scratch: pretrained 2.8 h Hassaniya, then overfit on the speech (6 spellings)"),
                         ("ALT spelling test: Tiny-HS", "out/tiny_hs/synth_alt", ALT, "Tiny-HS reading a DIFFERENTLY spelled text")]:
    if Path(d).exists():
        for r in sorted([x.name for x in Path(d).iterdir() if x.is_dir()], key=key):
            if grp.startswith("run 1") and r not in ("step0", "model_600"):
                continue
            systems.append((grp, r, f"{d}/{r}", tr, note))
for name, d, note in [("run1 model_600, clean prompts", "out/run1_resynth/synth/run1_model_600_clean", "run 1 weights, re-synthesized with clean prompts + final text"),
                      ("NAIB-Tiny (from scratch)", "out/tiny/synth", "2.36M params trained from scratch on 45 s + pretrained Vocos vocoder"),
                      ("NAIB-Tiny-variants", "out/tiny_var/synth", "tiny model trained on 6 spellings of the text")]:
    if Path(d).exists():
        systems.append(("other", name, d, CLEAN, note))
for name, d, note in [("ALT test: NAIB-Tiny", "out/tiny/synth_alt", "tiny (one spelling) reading a differently spelled text"),
                      ("ALT test: NAIB-Tiny-variants", "out/tiny_var/synth_alt", "tiny-variants reading a differently spelled text")]:
    if Path(d).exists():
        systems.append(("ALT spelling test", name, d, ALT, note))

proc = WhisperProcessor.from_pretrained(BASE)
asr, _ = asr_lora.load_adapter(WhisperForConditionalGeneration.from_pretrained(BASE), ADAPTER); asr.eval()
norm = lambda s: re.sub(r"\s+", " ", re.sub("گ", "ق", re.sub("[أإآ]", "ا", s))).strip()


def transcribe(path):
    y, sr = sf.read(path); y = y.astype(np.float32)
    if y.ndim > 1: y = y.mean(1)
    if sr != 16000: y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f = proc(y, sampling_rate=16000, return_tensors="pt").input_features
    with torch.inference_mode():
        ids = asr.generate(input_features=f, num_beams=1, max_new_tokens=200)
    return proc.batch_decode(ids, skip_special_tokens=True)[0]


cache_p = ROOT / "out" / "compare.json"
cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
rows = []
for grp, name, d, tr, note in systems:
    ck = f"{d}"
    if ck not in cache:
        refs, hyps = [], []
        for sid, _, text in tr:
            p = Path(d) / f"{sid}.wav"
            if p.exists():
                refs.append(norm(text)); hyps.append(norm(transcribe(str(p))))
        full = Path(d) / "FULL.wav"
        if full.exists():
            y, sr = sf.read(full)
        else:   # anchor has no FULL.wav: concatenate blocks
            y = np.concatenate([sf.read(Path(d) / f"{sid}.wav")[0] for sid, _, _ in tr]); sr = 24000
        fr = int(0.05 * sr); rms = np.sqrt(np.array([np.mean(y[i:i + fr] ** 2) for i in range(0, len(y) - fr, fr)]) + 1e-12)
        cache[ck] = {"cer": round(100 * jiwer.cer(refs, hyps), 1), "noise_db": round(float(20 * np.log10(np.percentile(rms, 10))), 1),
                     "dur": round(len(y) / sr, 1), "hyps": hyps}
        cache_p.write_text(json.dumps(cache, ensure_ascii=False, indent=1))
        print(f"{grp:18s} {name:32s} CER {cache[ck]['cer']:5.1f}  noise {cache[ck]['noise_db']:6.1f} dB  {cache[ck]['dur']} s", flush=True)
    rows.append((grp, name, d, tr, note, cache[ck]))

au = lambda p: f"<audio controls preload=none src='{p}'></audio>"
h = ["<!doctype html><meta charset=utf-8><title>NAIB: compare all</title><style>body{font-family:sans-serif;margin:20px}"
     "table{border-collapse:collapse}td,th{padding:5px 8px;border-bottom:1px solid #ccc;text-align:left}.best{background:#e6f4e6}</style>",
     "<h1>NAIB: every version, one page</h1><p>CER = character error of our soup-w1 Hassaniya ASR against the intended text "
     "(lower = more intelligible; the cleaned original is the anchor). Noise = quietest 10% of 50 ms frames (lower = cleaner).</p>",
     "<p>Original with applause: " + au("work/audio/orig_24k.wav") + "</p>",
     "<table><tr><th>group</th><th>version</th><th>full speech</th><th>CER %</th><th>noise dB</th><th>sec</th><th>what it is</th></tr>"]
best = min((r[5]["cer"] for r in rows if r[0] != "anchor"), default=None)
for grp, name, d, tr, note, s in rows:
    full = f"{d}/FULL.wav" if Path(d, "FULL.wav").exists() else "work/audio/vocals_df_24k.wav"
    cls = " class=best" if s["cer"] == best else ""
    h.append(f"<tr{cls}><td>{grp}</td><td><b>{name}</b></td><td>{au(full)}</td><td>{s['cer']}</td><td>{s['noise_db']}</td><td>{s['dur']}</td><td>{note}</td></tr>")
h.append("</table><h2>Block by block (clean-text systems)</h2><table><tr><th>block</th>")
clean_rows = [r for r in rows if r[3] is CLEAN]
h.append("".join(f"<th>{r[0]}<br>{r[1]}</th>" for r in clean_rows) + "</tr>")
for sid, _, text in CLEAN:
    h.append(f"<tr><td dir=rtl style='min-width:260px'>{sid}: {text}</td>" + "".join(f"<td>{au(f'{r[2]}/{sid}.wav')}</td>" for r in clean_rows) + "</tr>")
Path("compare.html").write_text("".join(h) + "</table>", encoding="utf-8")
print("wrote compare.html")
