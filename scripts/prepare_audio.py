"""Data preparation: from the challenge video to clean, speech-only training blocks.

  1. extract    video -> 44.1 kHz stereo WAV (Demucs input) and 24 kHz mono WAV
  2. separate   Demucs htdemucs, two stems -> vocals (removes the music)
  3. vad        Silero VAD on the vocals -> speech regions (vad.json); the gaps are the applause
  4. denoise    DeepFilterNet3 on the vocals -> residual crowd noise removed (vocals_df_24k.wav)
  5. cut        cut the blocks listed in SEGMENTS.json from the denoised vocals -> segs/<id>.wav (24 kHz mono)

The VAD gives speech regions. Neighbouring regions closer than --merge seconds are proposed as one block,
and the final block list (data/segments_clean.json) was then checked by ear against the transcript.

usage: prepare_audio.py VIDEO WORKDIR [--segments data/segments_clean.json] [--threshold 0.5] [--merge 0.7]
needs: ffmpeg, demucs, silero-vad, deepfilternet, librosa, soundfile
"""
import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np, soundfile as sf, librosa, torch

SR = 24000


def run(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("work")
    ap.add_argument("--segments", default=str(Path(__file__).resolve().parent.parent / "data" / "segments_clean.json"))
    ap.add_argument("--threshold", type=float, default=0.5); ap.add_argument("--merge", type=float, default=0.7)
    a = ap.parse_args()
    w = Path(a.work); (w / "segs").mkdir(parents=True, exist_ok=True)

    # 1. extract
    run(["ffmpeg", "-loglevel", "error", "-y", "-i", a.video, "-vn", "-ac", "2", "-ar", "44100", w / "orig_44k_st.wav"])
    run(["ffmpeg", "-loglevel", "error", "-y", "-i", a.video, "-vn", "-ac", "1", "-ar", str(SR), w / "orig_24k.wav"])

    # 2. separate vocals from music
    run([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs", "-o", w / "demucs", w / "orig_44k_st.wav"])
    voc, sr = sf.read(w / "demucs" / "htdemucs" / "orig_44k_st" / "vocals.wav")
    voc = librosa.resample(voc.mean(1).astype(np.float32), orig_sr=sr, target_sr=SR)
    sf.write(w / "vocals_24k.wav", voc, SR)

    # 3. speech regions (the gaps between them are the applause)
    from silero_vad import load_silero_vad, get_speech_timestamps
    v16 = torch.from_numpy(librosa.resample(voc, orig_sr=SR, target_sr=16000))
    ts = get_speech_timestamps(v16, load_silero_vad(), threshold=a.threshold, sampling_rate=16000, return_seconds=True)
    regions = [{"start": round(t["start"], 1), "end": round(t["end"], 1)} for t in ts]
    json.dump(regions, open(w / "vad.json", "w"), indent=1)
    blocks = []
    for r in regions:
        if blocks and r["start"] - blocks[-1]["end"] < a.merge:
            blocks[-1]["end"] = r["end"]
        else:
            blocks.append(dict(r))
    print("speech regions:", len(regions), "-> proposed blocks:", [(b["start"], b["end"]) for b in blocks], flush=True)

    # 4. remove residual crowd noise
    from df.enhance import enhance, init_df
    model, state, _ = init_df()
    y48 = librosa.resample(voc, orig_sr=SR, target_sr=state.sr())
    den = enhance(model, state, torch.from_numpy(y48).unsqueeze(0)).squeeze(0).numpy()
    den = librosa.resample(den, orig_sr=state.sr(), target_sr=SR)
    sf.write(w / "vocals_df_24k.wav", den, SR)

    # 5. cut the final blocks
    for s in json.load(open(a.segments)):
        sf.write(w / "segs" / f"{s['id']}.wav", den[int(s["start"] * SR):int(s["end"] * SR)], SR)
        print(f"{s['id']}: {s['start']:.1f}-{s['end']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
