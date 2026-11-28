"""Overfit Habibi-TTS Unified (F5-TTS, 336M) on the original speech, segment by segment.

The text we must speak at the end IS the training text, so memorising the speaker's
voice, accent and rhythm on these exact sentences is the goal, not a bug.

Training examples: every single segment plus every pair of consecutive segments
(longer context, so the model also learns the joins). Text is wrapped as Habibi
does at inference: f"{dialect_char}〈{text}〉".

usage: overfit.py --data DIR (holds transcript.txt and segs/segXX.wav) --out DIR
                  [--steps 400] [--lr 1e-5] [--batch 4] [--save-every 100]
"""
import argparse, json, random, re, time
from importlib.resources import files
from pathlib import Path

import torch, torchaudio
from huggingface_hub import hf_hub_download
from hydra.utils import get_class
from omegaconf import OmegaConf
from safetensors.torch import save_file
from f5_tts.infer.utils_infer import load_model
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent)); from variants import variant

HABIBI_REV = "3ad11a152851245c002156526c5e1d0b12f2b9d5"
SR = 24000


def read_transcript(path):
    segs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            sid, _, text = [p.strip() for p in line.split("|", 2)]
            segs.append((sid, re.sub(r"\s+", " ", text)))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--dialect-char", default="⑦"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", type=float, default=0.0, help="prob. of re-spelling each word (0 = canonical text only)")
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    ckpt = hf_hub_download("SWivid/Habibi-TTS", "Unified/model_200000.safetensors", revision=HABIBI_REV)
    vocab = hf_hub_download("SWivid/Habibi-TTS", "Unified/vocab.txt", revision=HABIBI_REV)
    cfg = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
    model = load_model(get_class(f"f5_tts.model.{cfg.model.backbone}"), cfg.model.arch, ckpt,
                       mel_spec_type=cfg.model.mel_spec.mel_spec_type, vocab_file=vocab, device=dev)
    model = model.float().train()
    vocab_set = set(Path(vocab).read_text(encoding="utf-8").split("\n"))

    segs = read_transcript(Path(a.data) / "transcript.txt")
    waves = {}
    for sid, text in segs:
        w, sr = torchaudio.load(str(Path(a.data) / "segs" / f"{sid}.wav"))
        w = w.mean(0)
        if sr != SR: w = torchaudio.functional.resample(w, sr, SR)
        rms = w.pow(2).mean().sqrt()
        waves[sid] = w * (0.1 / rms) if rms < 0.1 else w   # same loudness rule as inference
        oov = sorted({c for c in text if c not in vocab_set})
        if oov: print(f"WARNING {sid}: characters not in vocab (mapped to 0): {oov}", flush=True)
    examples = [([s], t) for s, t in segs]
    examples += [([segs[i][0], segs[i + 1][0]], segs[i][1] + " " + segs[i + 1][1]) for i in range(len(segs) - 1)]
    print(f"{len(examples)} examples, device {dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20))
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    log = []
    t0 = time.time()
    for step in range(1, a.steps + 1):
        batch = random.sample(examples, min(a.batch, len(examples)))
        ws = [torch.cat([waves[s] for s in ids]) for ids, _ in batch]
        mels = [model.mel_spec(w.unsqueeze(0).to(dev)).squeeze(0).T for w in ws]   # (n, 100)
        lens = torch.tensor([m.shape[0] for m in mels], device=dev)
        mel = torch.nn.utils.rnn.pad_sequence(mels, batch_first=True)
        texts = [f"{a.dialect_char}〈{variant(t, random, a.variants) if a.variants > 0 else t}〉" for _, t in batch]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            loss, _, _ = model(mel, text=texts, lens=lens)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        log.append({"step": step, "loss": float(loss), "t": round(time.time() - t0, 1)})
        if step % 10 == 0:
            recent = sum(x["loss"] for x in log[-10:]) / 10
            print(f"step {step} loss(avg10) {recent:.4f} {time.time() - t0:.0f}s", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            sd = {k: v.detach().half().cpu().contiguous() for k, v in model.state_dict().items()}
            save_file({f"ema_model.{k}": v for k, v in sd.items()}, str(out / f"model_{step}.safetensors"))
            json.dump(log, open(out / "train_log.json", "w"))
            print(f"saved model_{step}.safetensors", flush=True)


if __name__ == "__main__":
    main()
