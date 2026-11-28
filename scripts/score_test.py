"""Score systems that read a NEW text: CER of soup-w1 (our Hassaniya Whisper) per chunk vs the reference
(diacritics and punctuation removed by textnorm.py), corpus-level over all chunks.

usage: score_test.py REF_TRANSCRIPT DIR [DIR ...]   (each DIR holds t00.wav, t01.wav, ...)
"""
import json, os, re, sys
from pathlib import Path
import numpy as np, soundfile as sf, librosa, torch, jiwer
import torch.distributed.tensor  # noqa: F401
sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import asr_lora

BASE = "DesertMindAI/ASR-hassaniya-whisper-medium-v1"
ADAPTER = os.environ.get("NAIB_ASR_ADAPTER", "soup-w1")
torch.set_num_threads(8)
proc = WhisperProcessor.from_pretrained(BASE)
asr, _ = asr_lora.load_adapter(WhisperForConditionalGeneration.from_pretrained(BASE), ADAPTER); asr.eval()
norm = lambda s: re.sub(r"\s+", " ", re.sub("[گڭ]", "ق", re.sub("[أإآٱ]", "ا", re.sub("[ً-ْٰـ]", "", s)))).strip()
ref = [[x.strip() for x in l.split("|", 2)] for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
cache_p = Path("out/test/scores.json"); cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
for d in sys.argv[2:]:
    for sid, _, t in ref:
        k = f"{d}/{sid}.wav"
        if k not in cache:
            y, sr = sf.read(k); y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
            f = proc(y, sampling_rate=16000, return_tensors="pt").input_features
            with torch.inference_mode():
                ids = asr.generate(input_features=f, num_beams=1, max_new_tokens=225)
            h = proc.batch_decode(ids, skip_special_tokens=True)[0]
            cache[k] = {"hyp": h, "cer": round(100 * jiwer.cer(norm(t), norm(h)), 1)}
            cache_p.write_text(json.dumps(cache, ensure_ascii=False, indent=1))
    R = [norm(t) for _, _, t in ref]; H = [norm(cache[f"{d}/{sid}.wav"]["hyp"]) for sid, _, _ in ref]
    print(f"{d:45s} CER {100 * jiwer.cer(R, H):5.1f}   per chunk: {' '.join(f'{cache[chr(0)*0 + d + "/" + sid + ".wav"]["cer"]:.0f}' for sid, _, _ in ref)}", flush=True)
