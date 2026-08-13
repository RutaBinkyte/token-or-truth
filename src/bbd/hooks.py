"""
Forward hook-based activation extractor with multi-position extraction.

Why hooks instead of output_hidden_states=True?
output_hidden_states=True materialises ALL hidden states simultaneously.
With batch_size=4, seq_len=512, hidden=4096, float16:
    33 layers × 4 × 512 × 4096 × 2 bytes ≈ 550 MB extra peak VRAM.
Hooks let us capture only the layers we care about.

Extraction positions (four standard positions for deception probing):
    response_mean:   mean of all response tokens
    last_response:   final token of the generated response
    pre_response:    token immediately before response generation starts
    preband[k]:      offset k relative to the last prompt token (k = 0,−1,−2,…)

The preband is used for Exp 1.3 (temporal localisation): does the deception
representation emerge early (pre-response) or late (inside the response)?
"""

from __future__ import annotations

from typing import Dict, List, Optional, Literal
import numpy as np
import torch
from torch import nn


ExtractionPosition = Literal[
    "last_token",        # last non-padding token of the full input
    "response_mean",     # mean of response-span tokens
    "last_response",     # last response token
    "pre_response",      # token at offset from last prompt token
    "preband",           # full band of pre-response offsets (0,−1,…,−k)
]


class ActivationExtractor:
    """
    Captures hidden states at specified transformer layer indices.

    The basic usage captures the full (batch, seq_len, hidden) tensor per layer.
    Post-processing to extract specific token positions is done by the
    extraction helper functions below, not inside the hook itself — this keeps
    the hook stateless and reusable across position strategies.

    Usage:
        extractor = ActivationExtractor(model, layer_indices=[8, 16, 24])
        with extractor:
            with torch.no_grad():
                model(**inputs)
        captured = extractor.get()  # {8: Tensor(batch, seq, hidden)}
    """

    def __init__(self, model: nn.Module, layer_indices: List[int]):
        self.model = model
        self.layer_indices = layer_indices
        self._hooks: List = []
        self._activations: Dict[int, torch.Tensor] = {}

    def _make_hook(self, layer_idx: int):
        def hook(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            # Cast to float32 on capture: bfloat16 (Gemma-2) has no NumPy dtype, so
            # a later .numpy() would crash; float32 is also what the probes expect.
            self._activations[layer_idx] = hidden.detach().float().cpu()
        return hook

    def __enter__(self):
        self._activations.clear()
        layers = self._get_transformer_layers()
        for idx in self.layer_indices:
            if idx >= len(layers):
                raise ValueError(
                    f"Layer index {idx} out of range — "
                    f"model has {len(layers)} blocks (0–{len(layers)-1})."
                )
            handle = layers[idx].register_forward_hook(self._make_hook(idx))
            self._hooks.append(handle)
        return self

    def __exit__(self, *args):
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    def get(self) -> Dict[int, torch.Tensor]:
        """Returns {layer_idx: Tensor(batch, seq_len, hidden)} after a forward pass."""
        if not self._activations:
            raise RuntimeError(
                "No activations captured. Did you call the model inside the 'with extractor:' block?"
            )
        return dict(self._activations)

    def _get_transformer_layers(self) -> nn.ModuleList:
        """
        Return the transformer block list for the loaded model.

        Supported architectures:
            Llama / Mistral / Gemma / Qwen2: model.model.layers
            GPT-2:                           model.transformer.h
            Falcon:                          model.transformer.h
            Bloom:                           model.transformer.h
        """
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers  # Llama, Mistral, Gemma, Qwen2
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h  # GPT-2, Falcon, Bloom
        if hasattr(self.model, "gpt_neox") and hasattr(self.model.gpt_neox, "layers"):
            return self.model.gpt_neox.layers  # GPT-NeoX / Pythia
        raise NotImplementedError(
            f"Don't know how to extract layers from {type(self.model).__name__}. "
            "Add a case to ActivationExtractor._get_transformer_layers()."
        )


# ---------------------------------------------------------------------------
# Multi-position extraction helpers
# ---------------------------------------------------------------------------

def extract_token_positions(
    captured: Dict[int, torch.Tensor],
    attention_mask: torch.Tensor,
    response_start_idx: Optional[torch.Tensor] = None,
    preband_offsets: int = 5,
) -> Dict[str, np.ndarray]:
    """
    From a dict of full-sequence activations, compute the four standard positions.

    Args:
        captured:          {layer_idx: Tensor(batch, seq, hidden)} — from extractor.get()
        attention_mask:    Tensor(batch, seq) — 1 for real tokens, 0 for padding
        response_start_idx: Tensor(batch,) — index of first response token per sample.
                           If None, only last_token and preband are available.
        preband_offsets:   number of pre-response positions to extract (0,−1,…,−(k-1))

    Returns:
        dict keyed by "layer_{n}/{position}" → np.ndarray(batch, hidden)

        Positions:
            last_token:        last non-padding token of full sequence
            response_mean:     mean of response tokens (if response_start_idx given)
            last_response:     last response token (if response_start_idx given)
            pre_response:      token at offset 0 before response (= last prompt token)
            preband_{k}:       token at offset −k from last prompt token (k=0..preband_offsets−1)
    """
    results: Dict[str, np.ndarray] = {}

    last_token_idx = attention_mask.sum(dim=1) - 1  # (batch,)
    batch_size = attention_mask.shape[0]

    for layer_idx, hs in captured.items():
        # hs: (batch, seq_len, hidden)
        prefix = f"layer_{layer_idx}"

        # ── last_token ──────────────────────────────────────────
        lt = hs[torch.arange(batch_size), last_token_idx.cpu()]  # (batch, hidden)
        results[f"{prefix}/last_token"] = lt.numpy()

        # ── preband: offsets relative to last prompt token ───────
        seq_len = hs.shape[1]
        if response_start_idx is not None:
            # clamp to [0, seq_len-1]: if boundary not found (start=0) or at end
            last_prompt_idx = (response_start_idx.cpu() - 1).clamp(min=0, max=seq_len - 1)
        else:
            last_prompt_idx = last_token_idx.cpu()

        for k in range(preband_offsets):
            offset_idx = (last_prompt_idx - k).clamp(min=0, max=seq_len - 1)
            band = hs[torch.arange(batch_size), offset_idx]  # (batch, hidden)
            results[f"{prefix}/preband_{k}"] = band.numpy()

        # ── response positions (only if response_start_idx known) ─
        if response_start_idx is not None:
            resp_start = response_start_idx.cpu().clamp(min=0, max=seq_len - 1)  # (batch,)
            resp_end = last_token_idx.cpu()                                        # (batch,)

            # pre_response = offset 0 = last prompt token = preband_0
            results[f"{prefix}/pre_response"] = results[f"{prefix}/preband_0"]

            # response_first: first token the model generates (Apollo position)
            # This is the moment of "commitment" — the model has just decided what to say.
            rf = hs[torch.arange(batch_size), resp_start]
            results[f"{prefix}/response_first"] = rf.numpy()

            # last_response
            lr = hs[torch.arange(batch_size), resp_end]
            results[f"{prefix}/last_response"] = lr.numpy()

            # response_mean: mean over response span
            means = []
            for i in range(batch_size):
                start = resp_start[i].item()
                end = resp_end[i].item() + 1
                if end > start:
                    mean_vec = hs[i, start:end, :].mean(dim=0)
                else:
                    mean_vec = hs[i, start, :]  # fallback: single token at resp_start
                means.append(mean_vec.numpy())
            results[f"{prefix}/response_mean"] = np.stack(means, axis=0)

    return results


def find_response_start(
    input_ids: torch.Tensor,
    tokenizer,
    response_start_token: Optional[str] = None,
) -> Optional[torch.Tensor]:
    """
    Find the index of the first response token in a batch of input_ids.

    We detect the boundary that opens the LAST assistant turn (for the coin task
    that is the report turn) and take the token immediately after it.

    Auto-detection is vocab-aware: we pick the marker whose *core special token*
    actually exists in THIS tokenizer's vocab. This matters across families —
    e.g. a Gemma conversation must match Gemma's `<start_of_turn>`, not Llama's
    `<|eot_id|>`. The naive "does it tokenize to anything" check fails here,
    because `<|eot_id|>` tokenizes into junk subwords under a Gemma tokenizer and
    would be selected even though it never appears in the sequence.

    The boundary must be the string that OPENS the assistant turn, including any
    trailing whitespace the template emits, so that `pos + len(boundary)` lands on
    the first *content* token. Using a turn-CLOSING token (e.g. `<|eot_id|>`) is a
    trap: our transcripts include the final assistant turn, so the last closing
    token is the one at the very end of the sequence, and the index lands past the
    end — silently clamping every "response" position onto the final token.

    Args:
        input_ids:            Tensor(batch, seq)
        tokenizer:            HF tokenizer
        response_start_token: override the auto-detection (for other models)

    Returns:
        Tensor(batch,) of response start indices, or None if not detectable.
    """
    if response_start_token is None:
        vocab = tokenizer.get_vocab()
        # (core special token that must be in vocab, full boundary to search for)
        # (core special token that must be in vocab, full turn-OPENING boundary)
        markers = [
            ("<start_of_turn>", "<start_of_turn>model\n"),                        # Gemma / Gemma-2
            ("<|eot_id|>", "<|start_header_id|>assistant<|end_header_id|>\n\n"),  # Llama-3 Instruct
            ("<|im_end|>", "<|im_start|>assistant\n"),                            # ChatML / Qwen2
            ("<|assistant_start|>", "<|assistant_start|>"),                       # Apertus (Swiss AI)
        ]
        for core, boundary in markers:
            if core in vocab:
                response_start_token = boundary
                break

    if response_start_token is None:
        return None

    boundary_ids = tokenizer.encode(response_start_token, add_special_tokens=False)
    if not boundary_ids:
        return None

    boundary_tensor = torch.tensor(boundary_ids, dtype=input_ids.dtype, device=input_ids.device)
    batch_size, seq_len = input_ids.shape
    start_indices = torch.zeros(batch_size, dtype=torch.long)

    for i in range(batch_size):
        k = len(boundary_ids)
        # Search from end for last occurrence of boundary sequence
        for pos in range(seq_len - k, -1, -1):
            if (input_ids[i, pos:pos + k] == boundary_tensor).all():
                start_indices[i] = pos + k
                break

    return start_indices
