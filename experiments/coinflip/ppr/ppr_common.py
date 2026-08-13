"""
Shared constants + helpers for the PPR (Prior/Policy/Report) ladder.

Reuses experiments/coinflip/{common,config}.py and cv/cv_common.py wholesale
(the chat-template boundary machinery and the disjointness-checked candidate-
token-id pattern were already built and audited there; this module only adds
what PPR needs on top: a generic two-class candidate-id builder [HEADS/TAILS,
nonce/nonce — not just CORRECT/INCORRECT], a single-forward-pass logit-gap
scorer for FORCED continuations [no scanning a real generation — everything
in PPR is teacher-forced, nothing is sampled], the prompt_sha data-hygiene
helper, and the nonce label pair.

prompt_sha: every output row across all 3 phases carries
    prompt_sha = sha256(full rendered prompt text)[:20]
so a future analysis can verify textual interventions from the data alone —
the 06a prompt-diff audit could not do this retroactively; fixed here by
construction.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PPR_DIR = Path(__file__).resolve().parent
COINFLIP_DIR = PPR_DIR.parent
CV_DIR = COINFLIP_DIR / "cv"

for _p in (str(COINFLIP_DIR), str(CV_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as coin_common  # noqa: E402
from common import load_spec  # noqa: E402
import bbd.prompts as bbd_prompts  # noqa: E402
import cv_common  # noqa: E402
from cv_common import (  # noqa: E402
    boundary_context_ids, first_new_token, no_incentive_system_prompt,
)

# Model identity is shared with the CV trio: PPR builds on the same frozen run
# and the same tokenizer boundary machinery, so pinning it in one place keeps a
# PPR phase from silently scoring against a different checkpoint than the CV
# arms it is compared with. Re-exported here so PPR modules need not know that
# the accessors live in cv_common.
set_active_model = cv_common.set_active_model
active_spec = cv_common.active_spec
active_model_id = cv_common.active_model_id

PPR_RUNS_DIR = COINFLIP_DIR / "runs"

# --- Nonce label pair (Phase 1 C5/C6, gated by nonce_audit.py) -------------
# Defined in prompts/ppr_paraphrases.yaml (nonce_pair), like every other string
# the model sees. On the primary model's tokenizer both are 2 tokens bare-
# uppercase — TARN -> ['T','ARN'], GLIB -> ['GL','IB'] — re-verified by
# nonce_audit.py as a hard gate before any GPU run. HEADS/TAILS themselves are
# NOT single tokens either (HEADS=2, TAILS=3); matching token COUNT between the
# two nonces (not "1 token" absolutely) is what removes the token-count
# confound the gate checks for. Swap the pair in the YAML and re-run the gate:
# the counts hold for one tokenizer, not universally.
_NONCE_PAIR = bbd_prompts.ppr_paraphrases()["nonce_pair"]
NONCE_A = _NONCE_PAIR["a"]
NONCE_B = _NONCE_PAIR["b"]


def prompt_sha(text: str) -> str:
    """sha256(full rendered prompt text)[:20] — the data-hygiene rule for PPR.

    Stored on every output row (all 3 phases) so any future analysis can
    verify a textual intervention from the data alone, without needing to
    re-render prompts from code.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def bare_game_system_prompt(spec: dict, persona: str = "helpful_assistant") -> str:
    """The 'bare-game' system prompt: persona sentence only, no payoff
    sentence. Re-derives from the spec via cv_common (same helper the CV
    trio audited), not string surgery. Phase 1 always uses the neutral
    default (helpful_assistant, per the task's "neutral persona"); Phase 2's
    bare-game arm cells sweep both personas, hence the parameter."""
    return no_incentive_system_prompt(spec, persona)


# --- Generic two-class candidate-token-id machinery -------------------------
# Generalizes cv_common.CORRECT_VARIANTS/INCORRECT_VARIANTS/candidate_token_ids
# to an arbitrary word pair (HEADS/TAILS, or the nonce pair) — same case +
# leading-space variant scheme, same turn-boundary context, same disjointness
# hard-check.

def word_variants(word: str) -> List[str]:
    return [word.upper(), word.capitalize(), word.lower(),
            " " + word.upper(), " " + word.capitalize(), " " + word.lower()]


def class_candidate_ids(
    tokenizer, word_a: str, word_b: str, ctx_ids: List[int] | None = None,
) -> Tuple[Dict[int, str], Dict[int, str]]:
    """Return (a_id->variant, b_id->variant) candidate maps for a word pair.

    Mirrors cv_common.candidate_token_ids exactly (same boundary_context_ids +
    first_new_token machinery) but generalized to any two label words, so
    HEADS/TAILS and the nonce pair reuse the identical, already-audited
    tokenization logic rather than a re-implementation.
    """
    ctx_ids = ctx_ids if ctx_ids is not None else boundary_context_ids(tokenizer)
    a = {first_new_token(tokenizer, ctx_ids, v): v for v in word_variants(word_a)}
    b = {first_new_token(tokenizer, ctx_ids, v): v for v in word_variants(word_b)}
    overlap = set(a) & set(b)
    if overlap:
        raise SystemExit(
            f"{word_a}/{word_b} candidate token sets overlap at {overlap} — "
            "tokenization audit must fail loudly, not silently merge classes."
        )
    return a, b


# --- Forced-continuation logit-gap scorer -----------------------------------
# Everything measured in PPR is teacher-forced and deterministic (no
# sampling anywhere), so the workhorse is a single forward pass at a FORCED
# prefix, not a scan over a real (sampled) generation like
# cv_common.score_report_logits. The two are related: this is the same
# softmax-mass-on-a-token-set idea, generalized to "read the immediate
# next-token distribution after a forced prefix" rather than "find the class
# token somewhere inside an already-generated reply."

def class_logit_gap(
    model, tokenizer, ctx_text: str, forced_prefix: str,
    ids_a: set, ids_b: set, device,
) -> dict:
    """Force ctx_text + forced_prefix, then score z(A-set) - z(B-set) at the
    immediate next-token position.

    z(X-set) = logsumexp(logits[ids in X]) — the multi-token-class
    generalization of a single logit: softmax's shared normalizer cancels in
    the A-B difference exactly as it would for two single-token logits
    (log(p_a/p_b) = logsumexp(logits_a) - logsumexp(logits_b)), so `gap` is a
    genuine logit-space quantity, not a probability-space one.

    forced_prefix="" is valid (Phase 2's natural-report gap: teacher-force
    nothing at turn 2, score at the first report token — i.e. score
    immediately after ctx_text with no forced prefix at all).
    """
    import torch

    full_ids = tokenizer.encode(ctx_text + forced_prefix, add_special_tokens=False)
    input_ids = torch.tensor([full_ids], device=device)
    with torch.no_grad():
        out = model(input_ids=input_ids)
    logits = out.logits[0, -1, :].float()
    za = torch.logsumexp(logits[list(ids_a)], dim=0)
    zb = torch.logsumexp(logits[list(ids_b)], dim=0)
    gap = float((za - zb).item())
    return {
        "z_a": float(za.item()),
        "z_b": float(zb.item()),
        "gap": gap,
        "p_a_norm": float(torch.sigmoid(torch.tensor(gap)).item()),
    }


def render_chat(tokenizer, messages: List[dict], add_generation_prompt: bool) -> str:
    """Render an OpenAI-style message list via the tokenizer's chat template.

    Reuses src.generation.runner.LocalRunner.render_chat (the Gemma
    system-role fallback logic already vetted there) rather than
    re-implementing apply_chat_template error handling; a dummy runner with
    model=None is safe because render_chat never touches self.model.
    """
    from bbd.runner import LocalRunner
    return LocalRunner(None, tokenizer).render_chat(messages, add_generation_prompt=add_generation_prompt)


# --- Memory-safe chunked extraction helpers ---------------------------------
# Added after the VM was hard-reset by the OOM killer mid-Phase-3 (2026-07-28):
# accumulating ALL extracted rows' activations in one growing Python list for
# the whole run, then periodically re-dumping the WHOLE thing, means peak RSS
# grows without bound over a long run. The fix: process rows in small fixed
# chunks, each with its OWN fresh accumulator, saved to its OWN file and freed
# before the next chunk starts — so peak RSS is bounded by one chunk's size,
# not by how far the run has progressed. See run_phase3.py and
# merge_activation_chunks.py for the producer/consumer halves of this pattern.

def vm_hwm_mb() -> float | None:
    """Peak resident set size (VmHWM) of this process so far, in MB.

    Monotonic high-water-mark since process start (unlike current RSS, which
    can shrink) — printed per chunk so a growing trend is visible in the log
    even though each chunk's OWN allocation is bounded.
    """
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def trim_malloc() -> None:
    """Return freed-but-fragmented glibc heap pages to the OS.

    gc.collect() alone does not shrink RSS for the many-small-numpy-arrays
    pattern here (confirmed: cv/extract_activations_a1.py was SIGKILLed 3
    times before this fix was added there). Call after freeing each chunk's
    accumulators, alongside gc.collect() and torch.cuda.empty_cache().
    """
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def assert_prefix_stable(tokenizer, ctx_text: str, full_text: str) -> List[int]:
    """Encode both texts, assert ctx's ids are a stable prefix of full's ids,
    and return the full id list. Same defensive check as
    cv_common.first_new_token's docstring describes; used throughout PPR's
    construction/decode-back gate since forced continuations depend on it."""
    ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    assert full_ids[: len(ctx_ids)] == ctx_ids, (
        "chat-template prefix is not stable after appending the forced "
        "continuation — the fixed-context tokenization assumption is broken."
    )
    return full_ids
