# Data preparation, step by step

Everything the models learned from the speech comes from **45.4 seconds** of audio. Each step below says what it
does, why it is there, and what it changed. The source recording is not redistributed. Run the pipeline on your
own copy of the challenge video.

```
challenge video (70.2 s, still photo, speech + music + applause)
  │ 1  extract audio                      ffmpeg
  │ 2  separate vocals from music         Demucs htdemucs (two stems)
  │ 3  find speech, drop applause         Silero VAD → speech regions → blocks
  │ 4  remove residual crowd noise        DeepFilterNet3
  │ 5  cut 8 speech-only blocks           data/segments_clean.json
  │ 6  transcribe + correct by ear        Hassaniya Whisper drafts → native speaker
  │ 7  spelling variants                  scripts/variants.py
  │ 8  forced alignment (small model)     MMS_FA + uroman → character durations
  ▼
8 blocks × (canonical text + random re-spellings)  →  training
```

Steps 1–5 are one command:

```bash
python scripts/prepare_audio.py President.mp4 work/
# -> work/vocals_24k.wav, work/vad.json, work/vocals_df_24k.wav, work/segs/c00..c07.wav
```

## 1. Extract audio

The audio track is extracted twice: at 44.1 kHz stereo, the input Demucs expects, and at 24 kHz mono, the rate of
both TTS models (Vocos mel: 24 kHz, hop 256, 100 bins).

## 2. Separate the voice from the music

The speech has music underneath. **Demucs htdemucs** with `--two-stems vocals` splits the track into vocals and
everything else.

**Why it matters:** our first fine-tune used the raw audio, and its output reproduced the music and the applause. A
voice-cloning TTS copies its acoustic prompt, noise included, and fine-tuning makes it permanent.

## 3. Find the speech, drop the applause

The crowd applauds five times (around 3–7 s, 14–18 s, 22–26 s, 34–40 s and 52–54 s) and at the end. **Silero
VAD** (threshold 0.5) on the vocals gives the speech regions. Regions less than 0.7 s apart are merged into one
block. This proposes the final blocks automatically, except one: the last passage (54.4–65.0 s) was split by
hand into `c06` and `c07`, so that each block matches a sentence of the transcript.

| Block | Span (s) | Duration | Text (start) |
|---|---|---|---|
| c00 | 0.0–3.2 | 3.2 | ليهي نكلمكم بالحسانية … |
| c01 | 6.6–14.0 | 7.4 | ثم بعد ذالك امللي … |
| c02 | 18.0–22.5 | 4.5 | اياك يساو الشعب … |
| c03 | 25.5–34.1 | 8.6 | أفهم هذي المسألة … |
| c04 | 39.7–45.3 | 5.6 | الاستقلال السياسي … |
| c05 | 46.0–51.7 | 5.7 | والاستقلال الاقتصادي … |
| c06 | 54.4–60.8 | 6.4 | اللي ما گدينا … |
| c07 | 61.0–65.0 | 4.0 | يعود يگد … |

Total 45.4 s. The timings are in `data/segments_clean.json`.

## 4. Remove the residual crowd noise

Demucs leaves some crowd noise in the vocals. **DeepFilterNet3** (full suppression) removes it.

| Audio | Noise floor* |
|---|---|
| Cleaned real recording (vocals + DeepFilterNet) | −70 dB |
| Final generated speech | about −93 dB |

\*10th percentile of the RMS of 50 ms frames.

## 5. Cut the blocks

The blocks are cut from the denoised vocals at the timings of step 3, as 24 kHz mono WAV. These eight files
are both the **training data** and the **voice prompts** at synthesis time.

**Effect of steps 2–5:** the ASR error of the generated speech roughly halved, from 20–25 % CER with raw audio
to 6–10 % with the cleaned blocks, and the applause disappeared from the outputs.

## 6. Transcript

- **Drafts.** Several of our Hassaniya Whisper models (LoRA adapters on
  `DesertMindAI/ASR-hassaniya-whisper-medium-v1`) transcribed each block (`scripts/transcribe.py`,
  `scripts/transcribe_span.py`). The adapters come from our ongoing Hassaniya project and are not part of this
  repository.
- **Correction.** A native speaker corrected the drafts. The corrections restore the Hassaniya **گ**
  (/g/): `لوگية`, `گدينا`, `يگد`. The ASR writes this sound as ق or ك.
- **Result.** `data/transcript.txt`: 485 characters, a speaking rate of **10.7 characters per second**. The rate
  is reused to time any new text (`scripts/textnorm.py`).

## 7. Spelling variants

Hassaniya has no standard spelling, and a model trained on one spelling memorises it (see the report).
`scripts/variants.py` holds:

- **Word alternatives** for 22 words, for example `اللي/الي/إللي`, `ظرك/ضرك/ذرك`,
  `لوگية/لوقية/اوقية/أوگية`, `گدينا/قدينا/كدينا`, `الاستقلال/لستقلال/الإستقلال`.
- **Character rules** `أ إ آ → ا`, `ى → ي`, `ة → ه`.
- **Exclusions.** Alternatives that change the meaning, such as `لله → الله`, are left out on purpose.

Training re-spells each word with probability 0.5 at every step. `data/transcript_alt.txt` is a fixed spelling
in which every listed word is switched. It is never trained on and serves as the robustness test.

## 8. Forced alignment (small model only)

The small model needs a duration for every character. `scripts/align.py` (and the same code in
`scripts/tiny_hs.py`) works in four steps:

1. Romanise each word with **uroman** (`گ → g`).
2. Align the romanised text to the audio with **torchaudio MMS_FA**, which gives word spans.
3. Spread each word span evenly over its letters. Spaces get the gap between words.
4. Model the silence before and after the speech with two boundary tokens, `^` and `$`.

Durations are in Vocos mel frames (10.7 ms), and each block's durations add up exactly to its mel length.

## 9. Pretraining data for the small model

NAIB-Tiny-HS is pretrained on the **MauriAI Hassaniya read-speech corpus**, speaker_02 (CC BY-NC 4.0), cut into
phrases: **3,211 phrases, 2.68 h**, all aligned with step 8 and none skipped. The phrase split comes from our
earlier Hassaniya work and is not redistributed here; the original corpus is available from MauriAI. Its
held-out (dev) split provides the eight test sentences in `data/test_text/heldout.txt`.

## 10. Test texts

| File | What |
|---|---|
| `data/transcript_alt.txt` | The speech, every variable word switched to another spelling |
| `data/test_text/user_text.txt` | A new text of about 900 characters from a native speaker: full diacritics, other spellings, other words, quotes, a dash |
| `data/test_text/user_norm.txt`, `user_ref.txt` | The same text after `textnorm.py`: what the models read, and the reference for scoring |
| `data/test_text/heldout.txt` | 8 MauriAI dev sentences that no model was trained on |
