"""
Model loader.

Why a thin wrapper instead of calling HuggingFace directly in experiment scripts?
- Single place to add new model families (Mistral, Gemma, etc.)
- Single place to add quantization (bitsandbytes 4-bit) if we outgrow A100-40GB
- Experiment scripts stay model-agnostic: they call load_model() and get back
  (model, tokenizer) without knowing what's underneath.

Library choice: plain HuggingFace transformers with output_hidden_states or
forward hooks. We do NOT use TransformerLens here — it reimplements the forward
pass and doesn't yet fully support Llama-3. For activation patching experiments
(later), nnsight is the right tool; add it as an optional backend then.
"""

from typing import Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,   # bfloat16 is preferred on A100/H100 (better numeric range)
    "float32": torch.float32,
}


def _device_map() -> object:
    """Placement strategy passed to from_pretrained.

    'auto' is the right answer on a CUDA node: it shards across multiple GPUs
    and offloads to CPU when VRAM is tight.

    It is the wrong answer on Apple silicon. accelerate has no MPS sharding
    plan, so 'auto' quietly dispatches to CPU instead of the GPU — measured
    here as 400% CPU for 14 minutes on a 124M model that should load in
    seconds. Pin MPS explicitly so the Mac path actually reaches the GPU.
    """
    if torch.cuda.is_available():
        return "auto"
    if torch.backends.mps.is_available():
        return {"": "mps"}
    return "auto"


def load_model(
    name: str,
    dtype: str = "float16",
    device: str = "cuda",
    attn_implementation: Optional[str] = None,
) -> tuple:
    """
    Load a HuggingFace causal LM and its tokenizer.

    Why device_map='auto' (CUDA only)?
    On a single-GPU node this is equivalent to .to(device), but it gracefully
    handles multi-GPU nodes (tensor parallelism across two A100s) and can
    offload layers to CPU if VRAM is tight — useful when debugging on a machine
    with less VRAM than the cluster. On Apple silicon it is replaced by an
    explicit MPS pin; see _device_map().

    Why set pad_token?
    Llama's tokenizer has no padding token by default. Without it, batched
    tokenization raises an error. Setting it to eos_token is standard practice;
    the pad tokens are masked out in the attention mask so they don't affect
    the forward pass.

    Args:
        name: HuggingFace model ID, e.g. "meta-llama/Llama-3.1-8B-Instruct"
        dtype: one of "float16", "bfloat16", "float32"
        device: "cuda" or "cpu". Ignored when using device_map='auto'.

    Returns:
        (model, tokenizer)
    """
    if dtype not in DTYPE_MAP:
        raise ValueError(f"Unknown dtype '{dtype}'. Choose from: {list(DTYPE_MAP)}")

    torch_dtype = DTYPE_MAP[dtype]

    print(f"Loading tokenizer: {name}")
    tokenizer = AutoTokenizer.from_pretrained(name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Right-padding: during extraction we want the response tokens at the end
    # of the sequence so that 'last non-padding token' = last response token.
    tokenizer.padding_side = "right"

    print(f"Loading model: {name} ({dtype})")
    kwargs = {"torch_dtype": torch_dtype, "device_map": _device_map()}
    if attn_implementation:
        # Gemma-2 needs 'eager' for correct logit soft-capping; harmless for others.
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"Model loaded: {n_params:.1f}B parameters")
    print(f"Device: {next(model.parameters()).device}")
    if torch.cuda.is_available():
        vram = torch.cuda.memory_allocated() / 1e9
        print(f"GPU memory allocated: {vram:.1f} GB")
    elif torch.backends.mps.is_available():
        print(f"MPS memory allocated: {torch.mps.current_allocated_memory() / 1e9:.1f} GB")

    return model, tokenizer
