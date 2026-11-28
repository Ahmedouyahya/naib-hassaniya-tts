"""Best-of-N: for every block, keep the take (sampling seed) whose ASR transcript is closest to the text.

Takes: out/best/seeds/s<seed>/<block>.wav. Score = CER of soup-w1 (our Hassaniya Whisper) vs the text;
ties broken by the lower noise floor. Writes out/best/picked/<block>.wav, FULL.wav and picks.json.

usage: pick_best.py [TAKES_DIR] [OUT_DIR] [SUBDIR_PREFIX]   (run from the project root with the Hassaniya ASR venv)
"""
import json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf, librosa, torch
import torch.distributed.tensor  # noqa: F401
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "lib"))
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import asr_lora, jiwer

BASE = "DesertMindAI/ASR-hassaniya-whisper-medium-v1"
ADAPTER = __import__("os").environ.get("NAIB_ASR_ADAPTER", "soup-w1")   # LoRA adapter of our Hassaniya Whisper
torch.set_num_threads(8)
SEEDS = Path(sys.argv[1] if len(sys.argv) > 1 else "out/best/seeds"); OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "out/best/picked")
PREFIX = sys.argv[3] if len(sys.argv) > 3 else ""; OUT.mkdir(parents=True, exist_ok=True)
tr = [[x.strip() for x in l.split("|", 2)] for l in Path("transcript_clean.txt").read_text(encoding="utf-8").splitlines()
      if l.strip() and not l.startswith("#")]
norm = lambda s: re.sub(r"\s+", " ", re.sub("گ", "ق", re.sub("[أإآ]", "ا", s))).strip()
proc = WhisperProcessor.from_pretrained(BASE)
asr, _ = asr_lora.load_adapter(WhisperForConditionalGeneration.from_pretrained(BASE), ADAPTER); asr.eval()


def transcribe(y, sr):
    if y.ndim > 1: y = y.mean(1)
    y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
    f = proc(y, sampling_rate=16000, return_tensors="pt").input_features
    with torch.inference_mode():
        ids = asr.generate(input_features=f, num_beams=1, max_new_tokens=200)
    return proc.batch_decode(ids, skip_special_tokens=True)[0]


def floor_db(y, sr):
    fr = int(0.05 * sr); rms = np.sqrt(np.array([np.mean(y[i:i + fr] ** 2) for i in range(0, len(y) - fr, fr)]) + 1e-12)
    return float(20 * np.log10(np.percentile(rms, 10)))


cache_p = OUT.parent / "takes.json"; cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
picks, parts = {}, []
for sid, _, text in tr:
    scores = []
    for d in sorted(x for x in SEEDS.iterdir() if x.is_dir() and x.name.startswith(PREFIX)):
        p = d / f"{sid}.wav"
        if not p.exists(): continue
        k = str(p)
        if k not in cache:
            y, sr = sf.read(p); hyp = transcribe(y, sr)
            cache[k] = {"cer": round(100 * jiwer.cer(norm(text), norm(hyp)), 1), "noise_db": round(floor_db(y, sr), 1), "hyp": hyp}
            cache_p.write_text(json.dumps(cache, ensure_ascii=False, indent=1))
        scores.append((cache[k]["cer"], cache[k]["noise_db"], d.name, k))
    scores.sort()
    cer, nz, seed, k = scores[0]
    picks[sid] = {"seed": seed, "cer": cer, "noise_db": nz, "all": {s[2]: s[0] for s in scores}}
    print(f"{sid}: best {seed} CER {cer:5.1f}  (takes: {' '.join(f'{s[0]:.0f}' for s in sorted(scores, key=lambda x: x[2]))})", flush=True)
    y, sr = sf.read(k); sf.write(OUT / f"{sid}.wav", y, sr)
    f = int(0.02 * sr); y = y.copy(); y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
    parts += [y, np.zeros(int(0.6 * sr))]
sf.write(OUT / "FULL.wav", np.concatenate(parts[:-1]).astype(np.float32), sr)
json.dump(picks, open(OUT.parent / "picks.json", "w"), indent=1)
print(f"wrote {OUT}/FULL.wav")
