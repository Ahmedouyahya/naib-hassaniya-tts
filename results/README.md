Raw scores behind every table in the report. CER in %, computed by soup-w1 (greedy) unless stated otherwise.

- `speech_all_systems.json`: every system reading the speech (key = output folder): CER, noise floor (dB), duration, ASR hypotheses
- `best_of_8_takes.json` / `best_of_8_picks.json`: per-take scores of the main model (8 seeds) and the take kept per block
- `voice_<voice>_takes.json`: the main model with other voice prompts, 3 takes per block
- `new_text_and_heldout_scores.json`: the new-text test (raw vs normalised) and the held-out MauriAI sentences, per chunk
- `new_text_best_of_4_picks.json`: the take kept per chunk on the new text
