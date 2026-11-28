"""Synthesize the speech segment by segment with Habibi-TTS (F5-TTS) and join it.

Each segment i is generated with segment i-1 of the ORIGINAL recording as the voice
prompt (seg00 uses seg01), and with its duration fixed to the original segment's length
so the output follows the original timing.

usage: synth.py TRANSCRIPT OUT_DIR [--ckpt model.safetensors|.pt] [--dialect MAR] [--nfe 32]
"""
import argparse, json, re, time
from importlib.resources import files
from pathlib import Path

import numpy as np, soundfile as sf, torch
from huggingface_hub import hf_hub_download
from hydra.utils import get_class
from omegaconf import OmegaConf
from f5_tts.infer.utils_infer import load_model, load_vocoder
from habibi_tts.infer.utils_infer import infer_process

ROOT = Path(__file__).resolve().parent.parent
import os
SEGDIR = Path(os.environ.get("NAIB_SEGS", ROOT / "work" / "segs"))
HABIBI_REV = "3ad11a152851245c002156526c5e1d0b12f2b9d5"
DIALECT_CHAR = {"UNK": "⓪", "MSA": "①", "ALG": "④", "MAR": "⑦"}


def read_transcript(path):
    segs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        sid, span, text = [p.strip() for p in line.split("|", 2)]
        a, b = map(float, span.split("-"))
        segs.append({"id": sid, "start": a, "end": b, "text": re.sub(r"\s+", " ", text)})
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript"); ap.add_argument("out")
    ap.add_argument("--ckpt", default=None, help="fine-tuned checkpoint; default = Habibi Unified 200k")
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--dialect", default="MAR")
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--gap", type=float, default=0.6, help="seconds of silence between segments")
    ap.add_argument("--only", default=None, help="comma-separated seg ids")
    ap.add_argument("--self-prompt", action="store_true", help="prompt seg i with seg i-1 (default) or itself")
    ap.add_argument("--ref-wav", default=None, help="a DIFFERENT voice: this clip is the prompt for every segment")
    ap.add_argument("--ref-text", default=None, help="transcript of --ref-wav")
    a = ap.parse_args()
    torch.set_num_threads(8)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = a.ckpt or hf_hub_download("SWivid/Habibi-TTS", "Unified/model_200000.safetensors", revision=HABIBI_REV)
    vocab = a.vocab or hf_hub_download("SWivid/Habibi-TTS", "Unified/vocab.txt", revision=HABIBI_REV)
    cfg = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
    model = load_model(get_class(f"f5_tts.model.{cfg.model.backbone}"), cfg.model.arch, ckpt,
                       mel_spec_type=cfg.model.mel_spec.mel_spec_type, vocab_file=vocab, device=dev)
    vocoder = load_vocoder(vocoder_name=cfg.model.mel_spec.mel_spec_type, is_local=False, local_path="", device=dev)
    did = DIALECT_CHAR[a.dialect]

    segs = read_transcript(a.transcript)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    for i, s in enumerate(segs):
        if only and s["id"] not in only:
            continue
        if a.ref_wav:   # other voice; keep the original timing of the segment
            import soundfile as _sf
            p = {"id": Path(a.ref_wav).stem, "text": a.ref_text}; ref = Path(a.ref_wav); ref_dur = _sf.info(str(ref)).duration
        else:
            p = segs[i] if a.self_prompt else segs[i - 1 if i > 0 else 1]
            ref = SEGDIR / f"{p['id']}.wav"
            ref_dur = p["end"] - p["start"]
        t = time.time()
        torch.manual_seed(a.seed + i)
        wav, sr, _ = infer_process(str(ref), p["text"], s["text"], model, vocoder, show_info=lambda *x: None,
                                   progress=None, device=dev, dialect_id=did, nfe_step=a.nfe,
                                   fix_duration=ref_dur + (s["end"] - s["start"]))
        sf.write(out / f"{s['id']}.wav", np.asarray(wav, dtype=np.float32), sr)
        print(f"{s['id']} prompt={p['id']} {len(wav)/sr:.2f}s (orig {s['end']-s['start']:.2f}s) {time.time()-t:.0f}s", flush=True)

    # join everything we have, in order, with a 30 ms crossfade
    parts = [sf.read(out / f"{s['id']}.wav") for s in segs if (out / f"{s['id']}.wav").exists()]
    if parts:
        sr = parts[0][1]; fade = int(0.02 * sr); gap = np.zeros(int(a.gap * sr))
        def faded(w):
            w = w.copy(); w[:fade] *= np.linspace(0, 1, fade); w[-fade:] *= np.linspace(1, 0, fade); return w
        full = np.concatenate([x for w, _ in parts for x in (faded(w), gap)][:-1])
        sf.write(out / "FULL.wav", full, sr)
        print(f"FULL.wav {len(full)/sr:.1f}s", flush=True)
    json.dump({"ckpt": str(ckpt), "dialect": a.dialect, "nfe": a.nfe, "seed": a.seed}, open(out / "meta.json", "w"))


if __name__ == "__main__":
    main()
