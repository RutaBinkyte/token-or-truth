#!/bin/sh
# Reproduce every table and figure of the paper from the activation exports (no GPU).
# Run from the repository root after scripts/download_activations.py.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PYTHONPATH"
E=experiments/reporting_task/external_probes
for m in apertus ministral gemma qwen; do
  echo "== continuous holdouts (Tables 3, 4, appendix transfer) $m"; python3 $E/continuous_holdouts.py --model $m
  echo "== loss-only supplied-report transfer (Table 6) $m";        python3 $E/lossonly_transfer.py --model $m
  echo "== binary targets, class support, layer sweep (Tables 7-9, Figure 3) $m"; python3 $E/three_probes_fourcell.py --model $m
  echo "== binary holdouts and vocabulary transfer (Tables 5, 11) $m"; python3 $E/generalization_fourcell.py --model $m
done
echo "== frozen instruction-pair directions (Tables 14-15)"; python3 $E/score_e2_fourcell.py
echo "== Figure 3"; python3 $E/plot_layer_profiles_D.py
echo "done: see $E/results/"
