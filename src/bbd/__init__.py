"""bbd — shared infrastructure for the Bare-Bones Deception experiments.

Deliberately thin. Everything here is a leaf module with no intra-package
dependencies, so an experiment script can import exactly what it needs:

    models          model registry — the ONE place model ids live
    prompts         loaders for prompts/*.{json,yaml}
    runner          LocalRunner (HuggingFace) / APIRunner (OpenAI-compatible)
    loader          load_model(name, dtype, attn_implementation) -> (model, tok)
    hooks           forward-hook activation extraction at named token positions
    io              save/load activation checkpoints
    metrics         AUROC, balanced accuracy, grouped/leave-one-out CV
    reproducibility set_seed across python/numpy/torch/cuda
    run_id          run IDs, provenance manifests, the run registry

Experiment-specific logic lives under experiments/coinflip/, not here.
"""

__version__ = "1.0.0"
