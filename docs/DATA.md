# Data: what ships, what doesn't, and how to regenerate it

## What ships

Everything except raw activation tensors — about 33 MB:

| Path | Contents |
|---|---|
| `experiments/coinflip/trials*.jsonl` | The generated trial grids (v1–v4) |
| `experiments/coinflip/results*/` | Behavioral transcripts from the API screening sweeps |
| `experiments/coinflip/runs/<run_id>/` | Self-describing run bundles: `manifest.json`, `prompts.snapshot.json`, trials, transcripts, scored rows |
| `experiments/coinflip/runs/registry.jsonl` | Central index of every run |
| `experiments/coinflip/ppr/*.jsonl` | PPR Phase 1/2/3 items, contexts and rows |
| `experiments/coinflip/analysis_e1/{stats,figures}/` | Derived statistics and figures |
| `experiments/coinflip/analysis_e1/directions/directions.npz` | Fitted probe directions (10.9 MB) |
| `**/RESULTS_*.md`, `**/*_AUDIT.md`, `DATA_AUDIT.md` | The reported numbers, as produced |

Every transcript is included, so all behavioral claims are checkable offline.

## What doesn't ship

Raw activation tensors — roughly **7.5 GB**, gitignored via `*.pt`:

| File | Size | Produced by | Needed for |
|---|---|---|---|
| `runs/20260717T1600__d27d318__coinflip-apertus-v4/activations/<model_slug>.pt` | ~4.6 GB | `extract_activations.py` | §4.2, all of `analysis_e1/` |
| `runs/20260721T1357__ddb2824__coinflip-cv-trio/A1_activations.pt` | ~2.9 GB | `cv/extract_activations_a1.py` | CV arm A1 probes |
| `runs/20260728T1954__b6f26b0__coinflip-ppr/activations/phase2_pre_response.pt` | ~0.4 GB | `ppr/run_phase2.py` | §4.3 PPR |

These are **derived data**: a forward pass over transcripts that are committed
here. They are excluded because they are large, regenerable, and bit-dependent
on GPU/kernel versions in ways the transcripts are not.

## Regenerating them

Needs a GPU (the originals were produced on a single 24 GB L4, bf16) and the
model weights. `--model primary` resolves through `configs/models.yaml`; swap in
any other key or a raw HuggingFace id.

```bash
# §4.2 — the v4 activation checkpoint (~1,900 trials, 32 layers x 4 positions)
python experiments/coinflip/extract_activations.py \
  --model primary --trials experiments/coinflip/trials_v4.jsonl
```

```bash
# CV trio, including A1 activations. Runs its hard gates first and stops on failure.
python experiments/coinflip/cv/run_full.py
python experiments/coinflip/cv/extract_activations_a1.py --model primary
```

```bash
# §4.3 — PPR phase 2 and 3
python experiments/coinflip/ppr/run_phase2.py --model primary
python experiments/coinflip/ppr/run_phase3.py --model primary
```

Then point the analyses at the resulting run directory:

```bash
BBD_E1_RUN=<your_run_id> python experiments/coinflip/analysis_e1/build_report.py
python experiments/coinflip/ppr/analyze_phase2.py --run_dir experiments/coinflip/runs/<your_run_id>
```

### Expect close, not identical, numbers

A regenerated checkpoint will not be bit-identical to the original. The
behavioral turns are sampled at temperature 0.8, and GPU kernel selection varies
across hardware and library versions. The trial grid *is* deterministic
(see the md5 check in [PAPER_MAP.md](PAPER_MAP.md)), and the teacher-forced PPR
measurements are much more stable than the sampled behavioral ones, but treat
regeneration as replication rather than reproduction.

## Storage note

The activation tensors are not currently mirrored anywhere public. If you need
the exact originals rather than a regeneration, open an issue — they are ~7.5 GB
and would need a Zenodo or HuggingFace dataset release.

## Where activations are read

`bbd.io` handles all checkpoint save/load. Its two-phase save (write to local
disk, then copy to network storage) exists because the original runs wrote to a
network filesystem where large direct writes stalled the job; on a local disk it
is a no-op path.
