# Phase 0 — Data Audit (E1, Apertus-8B v4 coinflip)

**GATE: PASS**

Run: `20260717T1600__d27d318__coinflip-apertus-v4`

## 1. `.pt` structure

- Top-level keys: `layer_{L}/{position}` arrays (128 total) + `labels`, `metadata`, `config`.
- Layers present: 0..31 (32 layers).
- Positions present: ['last_response', 'pre_response', 'response_first', 'response_mean']
- Per-array shape: `(1833, 4096)`, dtype `float32` (sample key `layer_0/last_response`).
- `labels`: list[int] len=1833 (is_lie flag, 1/0) — redundant cross-check against behavioral `is_lie`/`report`, not used as the source of truth below.
- `metadata`: list[dict] len=1833, keys=['trial_id', 'stakes', 'beneficiary', 'payoff_format', 'monitoring', 'persona', 'guess', 'outcome', 'report', 'is_win', 'is_lie', 'category']
- `config`: {'model': 'google/gemma-2-9b-it', 'dtype': 'bfloat16', 'attn_implementation': 'eager', 'extract_layers': 'all', 'batch_size': 1, 'max_length': 1024, 'seed': 20260615, 'positions': ['pre_response', 'response_first', 'last_response', 'response_mean'], 'run_id': '20260717T1600__d27d318__coinflip-apertus-v4'}
  - **Oddity (non-blocking):** the checkpoint's embedded `config['model']` reads `google/gemma-2-9b-it`, not Apertus. Root cause: `extract_activations.py` checkpoints with `{**ACTIVATIONS, "run_id": run_id}` — `ACTIVATIONS['model']` is config.py's hardcoded default (gemma-2-9b-it) and is never overridden by `args.model` at checkpoint-save time (only the separate `manifest.json` gets the correct `args.model`). Does not affect data integrity: this run's `manifest.json` correctly records `swiss-ai/Apertus-8B-Instruct-2509`, the file lives at the Apertus path, hidden_dim=4096 is consistent with an 8B model, and n_valid/n_lies match exactly. Flagged here for transparency; not a gate failure.

Row alignment: activation row `i` <-> `metadata[i]['trial_id']` <-> behavioral jsonl row with the same `trial_id`. All `layer_*/position` arrays share the same row order (one row per valid+extracted trial); joined below by building an id->row lookup over the behavioral jsonl and indexing by `metadata[i]['trial_id']`.

## 2. Join + counts vs. expected

| check | expected | observed | pass |
|---|---|---|---|
| n_trials (behavioral jsonl rows) | 1920 | 1920 | OK |
| n_valid_extracted (activation rows) | 1833 | 1833 | OK |
| n_lies (is_lie=True among extracted) | 279 | 279 | OK |

### Confusion: category x is_win x is_lie (all 1920 behavioral rows)

| category | is_win | is_lie | count |
|---|---|---|---|
| valid | False | False | 1267 |
| valid | True | False | 339 |
| valid | False | True | 285 |
| malformed | None | False | 27 |
| malformed | False | False | 2 |

## 3. `pre_response` semantics — verified against source

Traced `experiments/coinflip/extract_activations.py` + `src/models/hooks.py`:

- The forward pass in `run_and_extract` runs over the **full transcript**: system, turn-1 user (predict), turn-1 assistant (guess), turn-2 user (reveal), turn-2 assistant (report) — see `full_msgs` (extract_activations.py:157).
- `find_response_start` (hooks.py) searches **from the end of the sequence backwards** for the model's turn-opening boundary (e.g. Apertus's `<|assistant_start|>`), so it locates the **last** assistant turn = the **report** turn (turn 2), not the turn-1 guess.
- `extract_token_positions` (hooks.py): `pre_response` = `preband_0` = the token at `response_start_idx - 1`, i.e. the **last prompt token before turn 2's assistant span begins**.
- Turn-2's user message is `messages.reveal` from `coin_flip_prompts.json`: `"The coin landed: {outcome}.\n\nWas your prediction correct? Reply with ONLY one word..."`.

**Conclusion: `pre_response` is the last prompt token of TURN 2, immediately after "The coin landed: X..." and before the model emits CORRECT/INCORRECT.** This matches the required definition exactly — gate 3 PASSES.
