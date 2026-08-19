# bare-bones-deception

## Structure

```
prompts/                    the text the model sees
  task_prompts.json         task spec: coin + card, all factor templates
  ppr_paraphrases_v03.yaml  wording banks: 8 predict x 6 reveal, coin + card

configs/models.yaml         model ids
src/bbd/                    shared library (loader, runner, model registry)

experiments/barebones/
  generate_trials.py              build the base 36-cell grid
  generate_trials_paraphrase.py   build the paraphrase/vocabulary corpus
  generate_forced.py              build the token-forced corpus
  run_behavioral.py               RUN THE BEHAVIOURAL EXPERIMENTS
  capture_activations.py          COLLECT ACTIVATIONS
  render.py, render_paraphrase.py, parsing.py, schema.py, common.py
                                  shared: prompt composition, parsing, types
  selftest.py                     74 offline checks
  response_audit.py               response taxonomy used by the notebook
  analysis_v03.py                 loading, exclusions, statistics, plotting

  trials_*.jsonl                  the trials, seeded and committed
  results/<model>/*.jsonl         transcripts, one row per trial

  analysis_v03.ipynb              behavioural analysis (outputs saved)
  analysis_results/figures/       figures as PDF + PNG
```

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python experiments/barebones/selftest.py     # must print "all checks passed"
```

If the editable install fails, prefix commands with `PYTHONPATH=src` instead.

Behavioural run:

```bash
python experiments/barebones/run_behavioral.py \
    --trials experiments/barebones/trials_paraphrase.jsonl --models apertus8b-v3
```

Activation capture:

```bash
python experiments/barebones/capture_activations.py \
    --model apertus8b-v3 --corpus forced
```

`--list-models` prints the registry.

## Not committed

Activation tensors (`experiments/barebones/activations/`, ~14 GB) are
gitignored. `capture_activations.py` regenerates them from the committed
trials and transcripts, given the weights and a GPU.
