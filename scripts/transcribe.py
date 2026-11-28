"""Draft transcript per segment: DesertMindAI Whisper-medium + our Hassaniya LoRA (CPU)."""
import json, sys
import numpy as np, soundfile as sf, torch
import torch.distributed.tensor  # peft expects the submodule to be loaded
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "lib"))
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import asr_lora

wav, segs_path, adapter, out = sys.argv[1:5]
BASE = "DesertMindAI/ASR-hassaniya-whisper-medium-v1"
torch.set_num_threads(8)
proc = WhisperProcessor.from_pretrained(BASE)
model = WhisperForConditionalGeneration.from_pretrained(BASE)
model, _ = asr_lora.load_adapter(model, adapter)
model.eval()
y, sr = sf.read(wav); assert sr == 16000
segs = json.load(open(segs_path))
for s in segs:
    x = y[int(s["start"] * sr):int(s["end"] * sr)].astype(np.float32)
    feats = proc(x, sampling_rate=sr, return_tensors="pt").input_features
    with torch.inference_mode():
        ids = model.generate(input_features=feats, num_beams=5, max_new_tokens=200)
    s["asr"] = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
    print(s["id"], s["start"], s["end"], s["asr"], flush=True)
json.dump(segs, open(out, "w"), ensure_ascii=False, indent=1)
