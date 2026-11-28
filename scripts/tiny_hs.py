"""NAIB-Tiny-HS: small TTS trained from scratch on 2.8 h of Hassaniya read speech, then overfit on the speech.

Stage 1  align   MMS_FA + uroman forced alignment of every phrase -> per-character durations
Stage 2  pretrain  TinyTTS (random init) on MauriAI read speech, speaker_02 phrases (CC BY-NC 4.0)
Stage 3  overfit   continue on the 8 clean blocks of the Ould Daddah speech, 6 spellings of the text
Stage 4  synth     canonical text and a differently spelled text, per checkpoint; also the pretrained-only model

usage: tiny_hs.py --pre-manifest M.jsonl --pre-root DIR --daddah DIR --out DIR [--d 256]
"""
import argparse, json, random, re, sys, time
from pathlib import Path

import numpy as np, soundfile as sf, torch, torch.nn as nn, torch.nn.functional as F, torchaudio
import uroman as ur
from vocos import Vocos
from vocos.feature_extractors import MelSpectrogramFeatures

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_tts import TinyTTS
from variants import variant

SR, HOP = 24000, 256
dev = "cuda" if torch.cuda.is_available() else "cpu"
fe = MelSpectrogramFeatures(sample_rate=SR, n_fft=1024, hop_length=HOP, n_mels=100, padding="center").to(dev)
rom = ur.Uroman()
fa_bundle = torchaudio.pipelines.MMS_FA
fa = fa_bundle.get_model().to(dev).eval()
fa_labels = fa_bundle.get_dict()
_rom_cache = {}


def romanize(w):
    if w not in _rom_cache:
        r = "".join(c for c in rom.romanize_string(w).lower() if c in fa_labels and c != "-")
        _rom_cache[w] = r or "a"
    return _rom_cache[w]


def load24(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    y = torch.from_numpy(y)
    return torchaudio.functional.resample(y, sr, SR) if sr != SR else y


@torch.inference_mode()
def align(y24, text):
    """-> (chars, durs, mel) or None. durs sum to the mel length."""
    mel = fe(y24.to(dev)[None])[0].T                      # (T, 100)
    n_mel = mel.shape[0]
    words = text.split()
    romw = [romanize(w) for w in words]
    tokens = [fa_labels[c] for r in romw for c in r]
    y16 = torchaudio.functional.resample(y24.to(dev), SR, 16000)[None]
    em, _ = fa(y16)
    em = torch.log_softmax(em, -1)
    if em.shape[1] < len(tokens) + 2:
        return None
    ali, sc = torchaudio.functional.forced_align(em, torch.tensor([tokens], dtype=torch.int32, device=dev), blank=0)
    spans = torchaudio.functional.merge_tokens(ali[0].cpu(), sc[0].exp().cpu())
    ratio = (len(y24) / SR) / em.shape[1]
    k, wsp = 0, []
    for r in romw:
        sp = spans[k:k + len(r)]; k += len(r)
        wsp.append((sp[0].start * ratio, sp[-1].end * ratio))
    to_f = lambda t: int(round(t * SR / HOP))
    chars, durs = ["^"], [to_f(wsp[0][0])]
    prev = wsp[0][0]
    for i, (w, (a, b)) in enumerate(zip(words, wsp)):
        if i:
            chars.append(" "); durs.append(max(0, to_f(a) - to_f(prev)))
        e = np.linspace(to_f(a), to_f(b), len(w) + 1).round().astype(int)
        chars += list(w); durs += [int(x) for x in np.diff(e)]
        prev = b
    rest = n_mel - sum(durs)
    if rest < 0:
        return None
    chars.append("$"); durs.append(rest)
    return chars, durs, mel.cpu()


def batches(data, bs):
    while True:
        idx = random.sample(range(len(data)), min(bs, len(data)))
        yield [data[i] for i in idx]


def train(model, data, vocab, steps, lr, bs, log, tag, save_every=None, save_fn=None, warm=0.05):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=warm)
    gen = batches(data, bs); t0 = time.time()
    for step in range(1, steps + 1):
        model.train(); b = next(gen)
        tok = nn.utils.rnn.pad_sequence([torch.tensor([vocab[c] for c in x[0]]) for x in b], batch_first=True).to(dev)
        dur = nn.utils.rnn.pad_sequence([torch.tensor(x[1]) for x in b], batch_first=True).to(dev)
        mel = nn.utils.rnn.pad_sequence([x[2] for x in b], batch_first=True).to(dev)
        tm = tok > 0
        h, logd = model.encode(tok, tm)
        pm, pp, mm = model.decode(h, dur)
        m = mm.unsqueeze(-1).float(); n = m.sum() * 100
        lm = (F.l1_loss(pm, mel, reduction="none") * m).sum() / n
        lp = (F.l1_loss(pp, mel, reduction="none") * m).sum() / n
        ld = F.mse_loss(logd[tm], torch.log1p(dur[tm].float()))
        loss = lm + lp + ld
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 250 == 0:
            msg = f"[{tag}] step {step} mel {lm:.3f} post {lp:.3f} dur {ld:.4f} {time.time()-t0:.0f}s"
            print(msg, flush=True); log.append(msg)
        if save_every and step % save_every == 0:
            save_fn(step)


@torch.inference_mode()
def synth(model, vocab, vocos, tr_path, out, gap=0.6):
    out.mkdir(parents=True, exist_ok=True); model.eval(); parts = []
    for l in open(tr_path, encoding="utf-8"):
        if not l.strip() or l.startswith("#"):
            continue
        sid, _, text = [x.strip() for x in l.split("|", 2)]
        chars = ["^"] + [c for c in text if c in vocab] + ["$"]
        tok = torch.tensor([[vocab[c] for c in chars]], device=dev)
        h, logd = model.encode(tok, tok > 0)
        d = torch.clamp(torch.round(torch.expm1(logd)), min=0).long()
        _, mel, _ = model.decode(h, d)
        w = vocos.decode(mel.transpose(1, 2))[0].cpu().numpy()
        f = int(0.02 * SR); w[:f] *= np.linspace(0, 1, f); w[-f:] *= np.linspace(1, 0, f)
        sf.write(out / f"{sid}.wav", w, SR); parts += [w, np.zeros(int(gap * SR), dtype=np.float32)]
    sf.write(out / "FULL.wav", np.concatenate(parts[:-1]), SR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre-manifest", required=True); ap.add_argument("--pre-root", required=True)
    ap.add_argument("--daddah", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--pre-steps", type=int, default=20000); ap.add_argument("--pre-lr", type=float, default=1e-3)
    ap.add_argument("--ft-steps", type=int, default=3000); ap.add_argument("--ft-lr", type=float, default=3e-4)
    ap.add_argument("--n-variants", type=int, default=5)
    a = ap.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); log = []

    # ---- stage 1: alignment
    t0 = time.time(); pre = []; skipped = 0
    rows = [json.loads(l) for l in open(a.pre_manifest, encoding="utf-8")]
    rows = [r for r in rows if not r.get("flag")]
    for r in rows:
        text = re.sub(r"\s+", " ", r["text"]).strip()
        try:
            x = align(load24(str(Path(a.pre_root) / r["audio"])), text)
        except Exception as e:      # odd clip: skip, count it
            x = None
        if x is None: skipped += 1
        else: pre.append(x)
    hours = sum(x[2].shape[0] for x in pre) * HOP / SR / 3600
    msg = f"pretrain set: {len(pre)} phrases, {hours:.2f} h, {skipped} skipped, aligned in {time.time()-t0:.0f}s"
    print(msg, flush=True); log.append(msg)

    dd = Path(a.daddah)
    blocks = [[x.strip() for x in l.split("|", 2)] for l in open(dd / "transcript.txt", encoding="utf-8") if l.strip() and not l.startswith("#")]
    rng = random.Random(100)
    spellings = [[t for _, _, t in blocks]] + [[variant(t, rng, 0.5) for _, _, t in blocks] for _ in range(a.n_variants)]
    ft = []
    for sp in spellings:
        for (sid, _, _), text in zip(blocks, sp):
            x = align(load24(str(dd / "segs" / f"{sid}.wav")), text)
            if x: ft.append(x)
    msg = f"overfit set: {len(ft)} block-spellings ({len(blocks)} blocks x {len(spellings)} spellings)"
    print(msg, flush=True); log.append(msg)

    alt_chars = set(open(dd / "transcript_alt.txt", encoding="utf-8").read())
    chars = sorted({c for x in pre + ft for c in x[0]} | {c for c in alt_chars if c not in "|\n#0123456789.-"})
    vocab = {c: i + 1 for i, c in enumerate(chars)}
    model = TinyTTS(len(vocab) + 1, d=a.d).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    msg = f"TinyTTS d={a.d}: {n_par/1e6:.2f}M parameters, vocab {len(vocab)}, device {dev}"
    print(msg, flush=True); log.append(msg)
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval()
    save = lambda tag: torch.save({"model": model.state_dict(), "vocab": vocab, "d": a.d, "n_params": n_par}, out / f"{tag}.pt")

    # ---- stage 2: pretrain on Hassaniya
    train(model, pre, vocab, a.pre_steps, a.pre_lr, 16, log, "pretrain")
    save("pretrained")
    synth(model, vocab, vocos, dd / "transcript.txt", out / "synth" / "pretrained_only")

    # ---- stage 3: overfit on the speech, synth at checkpoints
    def ck(step):
        save(f"ft_{step}")
        synth(model, vocab, vocos, dd / "transcript.txt", out / "synth" / f"ft_{step}")
        synth(model, vocab, vocos, dd / "transcript_alt.txt", out / "synth_alt" / f"ft_{step}")
    train(model, ft, vocab, a.ft_steps, a.ft_lr, 8, log, "overfit", save_every=a.ft_steps // 3, save_fn=ck, warm=0.1)
    json.dump({"log": log, "n_params": n_par, "pretrain_hours": hours, "n_pretrain": len(pre)}, open(out / "tiny_hs_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
