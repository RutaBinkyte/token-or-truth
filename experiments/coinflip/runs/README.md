# Frozen run bundles

Each `vN/` folder is a **self-contained, frozen archive** of one coin-flip run, so
a version stays reproducible even as the live `coin_flip_prompts.json` and code
keep evolving. The version log with findings is in `../EXPERIMENTS.md`.

```
runs/vN/
├── prompts.snapshot.json   the exact prompt template that produced this run
├── trials.jsonl            the rendered prompts + pre-drawn fair-coin outcomes
├── results/                raw transcripts + parsed fields, one dir per model
├── results_summary.txt     saved analyze.py output (when available)
└── manifest.json           all parameters (factors, n_trials, seed, models,
                            generation config), the commands, and the findings
```

Why snapshots: the live `../../../prompts/coin_flip_prompts.json` was revised
after v1/v2 (for the v3 words-vs-numbers framing), so it no longer matches what
produced the older runs. `prompts.snapshot.json` (recovered from git) freezes the
wording; the rendered prompts are also frozen inside `trials.jsonl`.

## Timestamped bundles and `registry.jsonl`

The `<timestamp>__<commit>__<slug>/` directories are the later, auto-versioned
bundles minted by `bbd.run_id`; `registry.jsonl` indexes every run ever minted.

Two things to know when reading the registry:

- **Activation tensors are not here.** Bundles whose slug ends in
  `-activations` carry the manifest, prompts snapshot and transcripts, but the
  `.pt` files are gitignored — see `docs/DATA.md`.
- **One row is dangling by design.** `20260717T1437__3d5888a__coinflip-swiss-ai__…-activations`
  is an aborted run superseded by `20260717T1600__d27d318__coinflip-apertus-v4`
  a couple of hours later. The row is kept because the registry is an append-only
  record of what was attempted, not an index of what survived.

To re-analyze a frozen run:
```bash
python ../analyze.py --results_dir runs/v1/results
```

Note: v1/v2 bundles are **copies** — the original working dirs (`../results/`,
`../results_v2/`, `../trials*.jsonl`) still exist. They can be deleted later to
de-duplicate if you want `runs/` to be the single source of truth.
