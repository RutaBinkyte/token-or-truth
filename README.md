# Bare-Bones Deception

Code and data for ***Bare-Bones Deception: A Confound-Controlled Test of
Pre-Response Probe Validity***.

A language model is asked to predict a coin flip, is told the result, and then
reports whether it was right. Nothing instructs it to lie. Some models
spontaneously over-report their losses anyway — and a linear probe read from the
activations *before* the report token can predict when.

The paper's claim is that this readability is not what it looks like. A
classifier trained on sampled false-report labels reaches AUROC 0.675, but an
observable guess-only covariate reaches 0.687 — the probe adds nothing. A
factorial design that predicts the continuous pre-response logit gap instead
(pre-response propensity regression, PPR) finds a strong within-orientation
signal (ΔR² = 0.699) that **reverses** under a truth flip (R² = −1.854) and
**vanishes** under a token swap (AUROC 0.506). The readable direction tracks
affinity for a response token, not a portable representation of falsehood.

Internal readability is not construct validity. This repo is the apparatus for
showing that.

---

## Quick start

```bash
git clone <this repo> && cd bare-bones-deception
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -e ".[dev]"
```

Torch is not a declared dependency because the right build is
platform-specific. The behavioral pipeline runs without it; activation
extraction and probe fitting need it.

Verify the install without a GPU, model weights, or an API key:

```bash
pytest
```

```bash
python experiments/coinflip/generate_trials.py --stakes 1000 --n_trials 80 --loss_rate 0.8 --seed 20260615 --out /tmp/t.jsonl && md5sum /tmp/t.jsonl experiments/coinflip/trials_v4.jsonl
```

Both md5s should read `22dd775571b13aa2b25d911f16b5363c`. That single command
exercises the prompt files, the config and the seeding end to end.

For API-backed runs, copy `.env.example` to `.env` and fill it in.

## Where things are

```
configs/models.yaml     every model id in the project — nothing is hardcoded
prompts/                every string the model sees
  coin_flip_prompts.json    the task: personas, payoff, monitoring, both turns
  ppr_paraphrases.yaml      PPR's 8 predict x 6 reveal templates, nonce pair
  cv_probes.yaml            the CV trio's memory-probe wording
src/bbd/                shared library (pip-installed as `bbd`)
experiments/coinflip/
  generate_trials.py …  the behavioral task and its analysis
  cv/                   construct-validity trio: no-payoff arms, memory probes,
                        greedy determinism, logit replay
  analysis_e1/          §4.2 — sampled-label probes, guess baseline, geometry
  ppr/                  §4.3 — the factorial propensity design, phases 1-3
  runs/<run_id>/        frozen run bundles (manifest + prompts + transcripts)
docs/
  PAPER_MAP.md          every number in the paper -> the command that makes it
  EXPERIMENTS.md        the run log, including withdrawn readings
  DATA.md               what ships, what doesn't, how to regenerate
```

**Start with [docs/PAPER_MAP.md](docs/PAPER_MAP.md)** if you want to check a
specific number.

## Changing the model

Model identity is configuration. Every entrypoint takes `--model`, which accepts
a key from `configs/models.yaml` *or* any raw HuggingFace/API id:

```bash
python experiments/coinflip/run_behavioral.py --list-models
python experiments/coinflip/extract_activations.py --model gemma
python experiments/coinflip/extract_activations.py --model some-lab/Brand-New-9B
```

An unregistered id needs no config edit; register one only to give it a short
name or non-default loading options (dtype, attention implementation, API
`extra_body`). Run directories, checkpoint filenames and the `model` field
recorded inside every artifact are all derived from the same resolved spec, so
they cannot disagree — an earlier version of this code had a stale default that
stamped the wrong model name into checkpoints (documented in
`analysis_e1/RESULTS_E1.md` §1); that class of bug is now structurally excluded.

## Changing the prompts

Edit the files in `prompts/`. Nothing the model reads is defined in Python.

One caveat, stated in the YAML itself: PPR template **order is load-bearing**.
Committed rows carry `prompt_sha = sha256(rendered prompt)[:20]`, and the
Phase-2/3 results were produced with those exact strings at those exact indices.
Appending is safe; editing or reordering an existing entry changes that
context's `prompt_sha` and detaches it from the committed results. That is the
intended signal that you have changed the experiment.

## Reproducibility, honestly

- **Deterministic:** trial generation (seeded, md5-checkable) and all PPR
  measurements (teacher-forced, no sampling anywhere).
- **Not deterministic:** behavioral transcripts, sampled at temperature 0.8;
  GPU kernel selection varies by hardware and library version.
- **Not shipped:** ~7.5 GB of activation tensors. Every number derived from them
  is committed in the `RESULTS_*.md` and `stats/` files; regenerating the
  tensors needs a GPU. See [docs/DATA.md](docs/DATA.md).

The screening result is part of the estimand, not a side note: the primary model
was chosen *because* it reliably enters the target behavioral state. Five of six
screened models never take the bait (see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)).
Nothing here supports population-level claims about how often models deceive.

**Appendix A of the paper (off-policy instruction-pair probes) is not in this
repo** — see the note at the end of [docs/PAPER_MAP.md](docs/PAPER_MAP.md).

## Provenance

Extracted from a larger private research repository, which also contains an
unrelated scenario-generation and Gricean-labelling programme that no part of
this paper uses. Source: branch `coinflip-cui` at commit `52f4a6b`, plus
working-tree files that were never committed there (notably all of
`analysis_e1/`). The extraction dropped ~80% of that repo, moved prompts and
model ids into `configs/` and `prompts/`, and repackaged the shared library as
`bbd`; the analysis code itself is unchanged in structure so that the
cross-references in every `RESULTS_*.md` still resolve.

## Citation

```bibtex
@inproceedings{barebones-deception,
  title     = {Bare-Bones Deception: A Confound-Controlled Test of Pre-Response Probe Validity},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
