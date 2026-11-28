"""DeepFilterNet3 speech enhancement (removes applause/crowd/hiss residue). usage: denoise.py IN.wav OUT.wav [atten_db]"""
import sys, numpy as np, soundfile as sf, librosa, torch
from df.enhance import enhance, init_df
model, state, _ = init_df()
y, sr = sf.read(sys.argv[1]); y = y.mean(1) if y.ndim > 1 else y
y48 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=state.sr())
atten = float(sys.argv[3]) if len(sys.argv) > 3 else None   # None = full suppression
out = enhance(model, state, torch.from_numpy(y48).unsqueeze(0), atten_lim_db=atten).squeeze(0).numpy()
sf.write(sys.argv[2], librosa.resample(out, orig_sr=state.sr(), target_sr=sr), sr)
