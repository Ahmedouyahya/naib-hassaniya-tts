"""NAIB-Tiny: a ~1.5M-parameter FastSpeech-style TTS trained FROM SCRATCH on the 44 s of the speech.

characters -> conv+transformer encoder -> duration predictor -> length regulator
           -> transformer+conv decoder -> 100-bin log-mel (Vocos 24 kHz config) -> pretrained Vocos vocoder

Durations for training come from forced alignment (scripts/align.py). Nothing in the acoustic
model is pretrained; only the vocoder (mel -> waveform) is the public charactr/vocos-mel-24khz.

usage: tiny_tts.py train ALIGN.json SEGDIR OUT_DIR [--steps 6000]
       tiny_tts.py synth ALIGN.json OUT_DIR/model.pt WAV_OUT_DIR [--gap 0.6]
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np, soundfile as sf, torch, torch.nn as nn, torch.nn.functional as F
from vocos import Vocos
from vocos.feature_extractors import MelSpectrogramFeatures

SR, HOP = 24000, 256
torch.set_num_threads(4)
torch.set_flush_denormal(True)


class PosEnc(nn.Module):
    def __init__(self, d, n=4000):
        super().__init__()
        pe = torch.zeros(n, d); pos = torch.arange(n).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
    def forward(self, x): return x + self.pe[: x.shape[1]]


class ConvBlock(nn.Module):
    def __init__(self, d, k=5, p=0.1):
        super().__init__()
        self.c = nn.Conv1d(d, d, k, padding=k // 2); self.n = nn.LayerNorm(d); self.p = nn.Dropout(p)
    def forward(self, x):  # (B, T, d)
        return x + self.p(F.gelu(self.n(self.c(x.transpose(1, 2)).transpose(1, 2))))


class TinyTTS(nn.Module):
    def __init__(self, n_vocab, d=160, n_mels=100):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, d)
        self.enc_conv = nn.Sequential(*[ConvBlock(d) for _ in range(3)])
        self.pos = PosEnc(d)
        self.enc_tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 2, 2 * d, 0.1, batch_first=True, norm_first=True), 2)
        self.dur = nn.Sequential(nn.Conv1d(d, d, 3, padding=1), nn.ReLU(), nn.Conv1d(d, d, 3, padding=1), nn.ReLU(), nn.Conv1d(d, 1, 1))
        self.dec_tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 2, 2 * d, 0.1, batch_first=True, norm_first=True), 2)
        self.dec_conv = nn.Sequential(*[ConvBlock(d) for _ in range(3)])
        self.out = nn.Linear(d, n_mels)
        self.post = nn.Sequential(nn.Conv1d(n_mels, 256, 5, padding=2), nn.Tanh(), nn.Conv1d(256, 256, 5, padding=2), nn.Tanh(), nn.Conv1d(256, n_mels, 5, padding=2))

    def encode(self, tok, tmask):
        h = self.enc_conv(self.emb(tok))
        h = self.enc_tf(self.pos(h), src_key_padding_mask=~tmask)
        logd = self.dur(h.transpose(1, 2)).squeeze(1)
        return h, logd

    def decode(self, h, durs):
        # length regulator: repeat each token state durs[i] times
        rows = [torch.repeat_interleave(h[b], durs[b], dim=0) for b in range(h.shape[0])]
        lens = torch.tensor([r.shape[0] for r in rows], device=h.device)
        x = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        mmask = torch.arange(x.shape[1], device=x.device)[None] < lens[:, None]
        x = self.dec_conv(self.dec_tf(self.pos(x), src_key_padding_mask=~mmask))
        mel = self.out(x)
        mel_post = mel + self.post(mel.transpose(1, 2)).transpose(1, 2)
        return mel, mel_post, mmask


def load(align_path):
    blocks = [b for ap_ in align_path.split(",") for b in json.load(open(ap_, encoding="utf-8"))]   # several spellings
    vocab = sorted({c for b in blocks for c in b["chars"]})
    return blocks, {c: i + 1 for i, c in enumerate(vocab)}   # 0 = pad


def train(a):
    blocks, vocab = load(a.align)
    fe = MelSpectrogramFeatures(sample_rate=SR, n_fft=1024, hop_length=HOP, n_mels=100, padding="center")
    data = []
    for b in blocks:
        y, sr = sf.read(f"{a.segdir}/{b['id']}.wav"); assert sr == SR
        mel = fe(torch.from_numpy(y.astype(np.float32))[None])[0].T   # (T, 100)
        assert mel.shape[0] == b["n_mel"], (b["id"], mel.shape, b["n_mel"])
        data.append((torch.tensor([vocab[c] for c in b["chars"]]), torch.tensor(b["durs"]), mel))
    model = TinyTTS(len(vocab) + 1)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"TinyTTS {n_par/1e6:.2f}M parameters, vocab {len(vocab)}, {sum(d[2].shape[0] for d in data)*HOP/SR:.1f}s audio", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); log = []
    for step in range(1, a.steps + 1):
        model.train()
        idx = np.random.choice(len(data), a.batch, replace=False)
        tok = nn.utils.rnn.pad_sequence([data[i][0] for i in idx], batch_first=True)
        dur = nn.utils.rnn.pad_sequence([data[i][1] for i in idx], batch_first=True)
        mel = nn.utils.rnn.pad_sequence([data[i][2] for i in idx], batch_first=True)
        tmask = tok > 0
        h, logd = model.encode(tok, tmask)
        p_mel, p_post, mmask = model.decode(h, dur)
        m = mmask.unsqueeze(-1).float()
        l_mel = (F.l1_loss(p_mel, mel, reduction="none") * m).sum() / (m.sum() * 100)
        l_post = (F.l1_loss(p_post, mel, reduction="none") * m).sum() / (m.sum() * 100)
        l_dur = F.mse_loss(logd[tmask], torch.log1p(dur[tmask].float()))
        loss = l_mel + l_post + l_dur
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        log.append([step, float(l_mel), float(l_post), float(l_dur)])
        if step % a.log_every == 0:
            print(f"step {step} mel {l_mel:.3f} post {l_post:.3f} dur {l_dur:.3f} {time.time()-t0:.0f}s", flush=True)
    torch.save({"model": model.state_dict(), "vocab": vocab, "n_params": n_par}, out / "model.pt")
    json.dump(log, open(out / "train_log.json", "w"))


def synth(a):
    # a.align: a transcript .txt (any spelling) or an alignment .json
    if a.align.endswith(".txt"):
        blocks = [{"id": x[0], "chars": ["^"] + list(x[2]) + ["$"]} for x in
                  ([p.strip() for p in l.split("|", 2)] for l in open(a.align, encoding="utf-8") if l.strip() and not l.startswith("#"))]
    else:
        blocks, _ = load(a.align)
    ck = torch.load(a.ckpt, weights_only=True, map_location="cpu"); vocab = ck["vocab"]
    model = TinyTTS(len(vocab) + 1, d=ck.get("d", 160)); model.load_state_dict(ck["model"]); model.eval()
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").eval()
    out = Path(a.wav_out); out.mkdir(parents=True, exist_ok=True)
    gap = np.zeros(int(a.gap * SR), dtype=np.float32); parts = []
    with torch.inference_mode():
        for b in blocks:
            # letters the model never saw -> closest letter it knows (spelling robustness); marks/punctuation dropped
            fb = {"إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "گ": "ق", "ڭ": "ق", "ؤ": "و", "ئ": "ي", "،": " ", ".": " "}
            b["chars"] = [c if c in vocab else fb.get(c, c) for c in b["chars"]]
            unk = sorted({c for c in b["chars"] if c not in vocab})
            if unk: print(f"  {b['id']}: unseen characters skipped: {unk}", flush=True)
            tok = torch.tensor([[vocab[c] for c in b["chars"] if c in vocab]])
            h, logd = model.encode(tok, tok > 0)
            dur = torch.clamp(torch.round(torch.expm1(logd) * a.pace), min=0).long()
            _, mel, _ = model.decode(h, dur)
            w = vocos.decode(mel.transpose(1, 2))[0].numpy()
            f = int(0.02 * SR); w[:f] *= np.linspace(0, 1, f); w[-f:] *= np.linspace(1, 0, f)
            sf.write(out / f"{b['id']}.wav", w, SR); parts += [w, gap]
            print(b["id"], f"{len(w)/SR:.2f}s", flush=True)
    full = np.concatenate(parts[:-1]); sf.write(out / "FULL.wav", full, SR); print(f"FULL.wav {len(full)/SR:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("align"); t.add_argument("segdir"); t.add_argument("out")
    t.add_argument("--steps", type=int, default=6000); t.add_argument("--lr", type=float, default=2e-3); t.add_argument("--batch", type=int, default=4); t.add_argument("--log-every", type=int, default=200)
    s = sub.add_parser("synth"); s.add_argument("align"); s.add_argument("ckpt"); s.add_argument("wav_out")
    s.add_argument("--gap", type=float, default=0.6); s.add_argument("--pace", type=float, default=1.0)
    a = ap.parse_args(); torch.manual_seed(0); np.random.seed(0)
    train(a) if a.cmd == "train" else synth(a)
