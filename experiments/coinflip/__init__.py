"""Cui (2017) coin-flip deception paradigm, adapted for LLMs (behavioral only).

Self-contained experiment package. Reads coin_flip_prompts.json (single source of
truth for prompt wording), draws fair-coin outcomes with a fixed RNG, runs a
two-turn commit-then-report protocol against Blablador models, and prints an
analysis table plus three manipulation checks.

Imports shared helpers from src/* (generation runner, reproducibility) but keeps
all coin-specific code under this directory.
"""
