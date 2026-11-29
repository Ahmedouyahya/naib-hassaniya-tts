# NAIB Hassaniya TTS: Mokhtar Ould Daddah's speech, read again by AI

Our entry to the **NAIB Independence Day challenge** (28 Nov 2026): a small open-source model that reads
President Mokhtar Ould Daddah's speech **in Hassaniya**, smoothly and with correct pronunciation. It won 1st place.

We submit **two models** and compare them with every other system we built along the way.

| | Main: Habibi + spelling variants | Small: NAIB-Tiny-HS |
|---|---|---|
| What | Habibi-TTS (F5-TTS, flow matching), fine-tuned 200 steps on the cleaned speech, with the text randomly re-spelled each step | Our own FastSpeech-style model, **trained from scratch**: 2.7 h of Hassaniya, then the speech |
| Size | 336M | **5.1M** |
| Submission | [`submission/naib_habibi_main.mp3`](submission/naib_habibi_main.mp3) (+ `.mp4`) | [`submission/naib_tiny_hs_5M.mp3`](submission/naib_tiny_hs_5M.mp3) |
| CER on the speech, our ASR / independent ASR | **4.1** / 6.0 (see note) | 10.3 / 15.3 |
| CER on a new, differently written text | **4.0** | 27.7, and it sounds worse than that (see below) |
| Weights | [HF: `habibi_variants_step200.safetensors`](https://huggingface.co/Ahmedouyahye/naib-hassaniya-tts) | [HF: `naib_tiny_hs_ft3000.pt`](https://huggingface.co/Ahmedouyahye/naib-hassaniya-tts) |

CER is the character error rate of a Hassaniya speech-recognition model on the generated audio. Lower means
easier to understand. The real recording, after cleaning, scores **9.9** with our ASR and **16.3** with the
independent one.

**Note on the final transcript:** a last correction changed `السراكولية` to `السرغلاوية` in passage c01.
That passage was regenerated with the same model (best of 3 takes) and the submission rebuilt. The submitted
file scores 4.1 with our ASR (4.5 before the fix). The independent-ASR figure (6.0) was measured before the fix.

📄 **Full technical report: [`rapport/rapport.pdf`](rapport/rapport.pdf)**. It covers the whole process, what
worked and what did not, the comparison between all models, and the limitations.

## Listen

| File | What |
|---|---|
| `submission/naib_habibi_main.mp3` | Main entry: the full speech (49.5 s), best of 8 takes per passage |
| `submission/naib_tiny_hs_5M.mp3` | Small-model entry: 5.1M parameters, from scratch |
| `samples/voices/*.mp3` | The same main model with 4 other voices (the voice is free under the challenge's added rule) |
| `samples/new_text/habibi_best_of_4.mp3` | Main model reading a **new text** written with diacritics and other spellings (72 s) |

## Results at a glance

**On the speech** (CER %, our ASR, lower is better):

| System | Params | Our spelling | Different spelling |
|---|---|---|---|
| Real recording (cleaned) | - | 9.9 | - |
| Habibi, no fine-tune | 336M | 12.0 | 12.8 |
| Run 1: fine-tuned on raw audio (applause leaked in) | 336M | 24.5 | - |
| Fine-tuned on clean audio, step 600 | 336M | 6.6 | not tested |
| **+ spelling variants, step 200 (main)** | 336M | 9.1 → **4.1 best of N** | **9.6** |
| + spelling variants, step 1000 | 336M | 9.3 | 14.9 |
| NAIB-Tiny: from scratch on 45 s only | 2.4M | 12.2 | 43.0 |
| NAIB-Tiny + 6 spellings | 2.4M | 11.1 | 27.7 |
| **NAIB-Tiny-HS: from scratch, Hassaniya-pretrained (small)** | 5.1M | **10.3** | 20.2 |

**On a new text** written with diacritics, other spellings and other words. This is about 900 characters
supplied by a native speaker (`data/test_text/user_text.txt`):

| System | Raw text | After `textnorm.py` |
|---|---|---|
| Habibi, no fine-tune | 32.2 | 7.4 |
| **Main model** | 33.2 | 6.1 → **4.0 best of 4** |
| NAIB-Tiny-HS, 3k / 2k fine-tune steps | 27.7 / 24.1 | 27.7 / 24.1 (ignores diacritics either way) |
| NAIB-Tiny (45 s only) | - | 53.2 |

Diacritics break the Habibi models. Our text normaliser fixes this, so **always read text through
`textnorm.py`**.

**On 8 Hassaniya sentences no model was trained on** (MauriAI dev split, `data/test_text/heldout.txt`):

| System | CER |
|---|---|
| Real recordings | 14.5 |
| NAIB-Tiny-HS, pretrained only | **24.5** |
| NAIB-Tiny-HS, after training on the speech (2k / 3k steps) | 50.5 / 52.7 |

**The small model forgets.** Training on 45 s of one speech doubles its error on other sentences. It is good
for the speech (10.3) and poor on open text. For any other text, use the pretrained-only checkpoint, or the
main model.

## What we learned

- **Clean the data first.** Demucs, then VAD, then DeepFilterNet halved the error rate. Without it, the model
  learned the applause.
- **Fine-tune briefly.** At 200 steps the model is as clear as at 600, and robust to other spellings. Longer
  runs memorise one spelling: 9.6 → 14.9 on the different spelling.
- **Re-spell the text during training.** Hassaniya has no standard spelling, and the judges' text may differ
  from ours.
- **Best-of-N works.** An ASR that did not pick the takes confirms it: 8.2 → 6.0.
- **A small model needs Hassaniya pretraining, and then forgets it.** Trained from scratch on the 45 s alone,
  it collapses on other spellings (43). With 2.7 h of pretraining it gets close to the real recording on the
  speech (10.3), but training on the speech doubles its error on unseen sentences (24.5 → 50.5).

## Repository layout

```
scripts/         all code
  denoise.py       DeepFilterNet cleanup         align.py      MMS forced alignment -> durations
  transcribe*.py   Hassaniya Whisper drafts      variants.py   spelling variants of Hassaniya words
  overfit.py       Habibi fine-tune              synth.py      Habibi synthesis (prompt chaining / any voice)
  tiny_tts.py      NAIB-Tiny model, train/synth  tiny_hs.py    Tiny-HS: align, pretrain, fine-tune, synth
  textnorm.py      any text -> chunks to read    pick_best.py  best-of-N by ASR
  compare.py       scores every system           score_test.py scores systems on a new text
docs/DATA.md     step-by-step data preparation
data/            transcripts (canonical + alternative spelling), block timings, test texts, voice prompts list
submission/      the two entries
samples/         other voices, new text, held-out sentences
rapport/         LaTeX report + PDF
results/         raw scores (JSON) behind every table
MODEL_CARD.md    the Hugging Face model card
```

## Reproduce

```bash
# Habibi fine-tune. DATA holds transcript.txt and segs/c00..c07.wav (cleaned blocks)
uv venv -p 3.11 && uv pip install habibi-tts==0.1.1 torch==2.8.0 torchaudio==2.8.0 soundfile
python scripts/overfit.py --data DATA --out ckpt --steps 200 --save-every 200 --batch 4 --lr 2e-5 --variants 0.5

# read the speech, 8 takes, keep the best per passage
for s in 1000 2000 3000 4000 5000 6000 7000 8000; do
  NAIB_SEGS=DATA/segs python scripts/synth.py DATA/transcript.txt out/seeds/s$s --ckpt ckpt/model_200.safetensors --seed $s
done
NAIB_ASR_ADAPTER=path/to/soup-w1 python scripts/pick_best.py out/seeds out/picked

# read ANY Hassaniya text (diacritics, other spellings...) in any voice
python scripts/textnorm.py my_text.txt my
python scripts/synth.py my_norm.txt out/my --ckpt ckpt/model_200.safetensors --ref-wav voice.wav --ref-text "transcript of voice.wav"

# small model
python scripts/tiny_hs.py --pre-manifest MANIFEST.jsonl --pre-root AUDIO_ROOT --daddah DATA --out out/tiny_hs
python scripts/tiny_tts.py synth my_norm.txt out/tiny_hs/ft_3000.pt out/my_tiny
```

## Limitations

- **CER measures intelligibility to a machine, not naturalness.** The final choices were made by a native
  speaker listening.
- **Small test sets** (600–900 characters), so differences of a few points are noise.
- **No Hassaniya tag in Habibi.** We use the Maghrebi tag.
- **The small model learned from a single speaker** (2.7 h). It is not a general Hassaniya TTS.

See the report for the full discussion.

## Previous work

This builds on our ongoing Hassaniya project: Hassaniya ASR (Whisper LoRA adapters and a weight-space soup),
spelling normalisation, machine translation and corpus building. It is not finished or published yet, so this
repo includes only what the entry needed.

## Licence and credits

- **Code:** MIT.
- **Weights:** the Habibi fine-tune inherits **CC BY-NC-SA 4.0** from Habibi-TTS. NAIB-Tiny-HS is
  **CC BY-NC 4.0**, from the MauriAI data. **Non-commercial use only.** Do not use these models to put words
  in a real person's mouth. The published video is captioned "AI-generated voice".
- **Built on:** Habibi-TTS / F5-TTS (SWivid), Vocos (charactr), Demucs, Silero VAD, DeepFilterNet, torchaudio
  MMS_FA, uroman, DesertMindAI Hassaniya Whisper, and MauriAI Hassaniya read speech.
- **Not included:** the source recording, which belongs to its owners.
