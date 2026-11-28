import sys, numpy as np, soundfile as sf, torch
import torch.distributed.tensor
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "lib"))
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import asr_lora
BASE = "DesertMindAI/ASR-hassaniya-whisper-medium-v1"
proc = WhisperProcessor.from_pretrained(BASE)
m, _ = asr_lora.load_adapter(WhisperForConditionalGeneration.from_pretrained(BASE), sys.argv[2]); m.eval()
y, sr = sf.read(sys.argv[1])
for span in sys.argv[3:]:
    a, b = map(float, span.split("-"))
    f = proc(y[int(a*sr):int(b*sr)].astype(np.float32), sampling_rate=sr, return_tensors="pt").input_features
    with torch.inference_mode(): ids = m.generate(input_features=f, num_beams=5, max_new_tokens=200, language="ar", task="transcribe")
    print(span, proc.batch_decode(ids, skip_special_tokens=True)[0])
