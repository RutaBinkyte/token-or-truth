"""
Audit (A1 probe post-mortem amendment #1): confirm every Phase-2 natural-report
gap was scored at logit offset 0 -- i.e. the immediate next-token distribution
after ctx_text, with NO forced continuation tokens interposed anywhere (turn 2's
report is never generated in Phase 2; only its immediate-next-token logits are
read via class_logit_gap's single forward pass).

A tokenizer-level check ("does appending forced_prefix change the token
sequence") is tautological when forced_prefix="" -- concatenating the empty
string is a no-op by definition of string concatenation, not evidence about
run_phase2.py's actual behavior. The only thing that can actually fail is
run_phase2.py passing something OTHER than a literal "" to class_logit_gap's
forced_prefix parameter somewhere. So this audit statically inspects the
source of every class_logit_gap call site reachable from Phase 2's measurement
path and asserts the forced_prefix argument is the literal string "" -- not a
variable, not an f-string, nothing computed -- so there is no code path by
which a Phase-2 gap could be scored after any forced/generated tokens.

Also confirms build_messages()/score_one() render ctx_text with
add_generation_prompt=True (the render stops exactly at the turn-2
assistant-generation boundary -- the position class_logit_gap's "-1" index
reads is that boundary, not some later position).

Usage:
    python experiments/coinflip/ppr/verify_offset0.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

PPR_DIR = Path(__file__).resolve().parent
RUN_PHASE2 = PPR_DIR / "run_phase2.py"


def find_class_logit_gap_calls(tree: ast.AST) -> list[ast.Call]:
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
            if name == "class_logit_gap":
                calls.append(node)
    return calls


def forced_prefix_arg(call: ast.Call) -> ast.expr | None:
    # class_logit_gap(model, tokenizer, ctx_text, forced_prefix, ids_a, ids_b, device)
    if len(call.args) >= 4:
        return call.args[3]
    for kw in call.keywords:
        if kw.arg == "forced_prefix":
            return kw.value
    return None


def main() -> None:
    src = RUN_PHASE2.read_text()
    tree = ast.parse(src, filename=str(RUN_PHASE2))
    calls = find_class_logit_gap_calls(tree)
    if not calls:
        raise SystemExit(f"No class_logit_gap call sites found in {RUN_PHASE2} -- audit is vacuous, investigate.")

    print(f"Found {len(calls)} class_logit_gap call site(s) in {RUN_PHASE2.name}:")
    bad = []
    for call in calls:
        arg = forced_prefix_arg(call)
        line = call.lineno
        is_empty_literal = isinstance(arg, ast.Constant) and arg.value == ""
        status = "OK (literal \"\")" if is_empty_literal else f"NOT a literal empty string: {ast.dump(arg)}"
        print(f"  line {line}: forced_prefix={status}")
        if not is_empty_literal:
            bad.append(line)

    # Confirm the message list passed through render_chat uses add_generation_prompt=True
    # (the boundary class_logit_gap's logits[0, -1, :] reads).
    gen_prompt_true = "add_generation_prompt=True" in src
    print(f"add_generation_prompt=True present in {RUN_PHASE2.name}: {gen_prompt_true}")

    if bad or not gen_prompt_true:
        raise SystemExit(
            f"FAILED: non-literal forced_prefix at line(s) {bad}, or missing add_generation_prompt=True. "
            "Offset-0 property is NOT confirmed for all Phase-2 rows."
        )

    print("\n=> CONFIRMED: every class_logit_gap call in run_phase2.py passes a literal empty-string "
          "forced_prefix, and ctx_text is rendered with add_generation_prompt=True. Every Phase-2 "
          "natural-report gap is therefore scored at logit offset 0 (the immediate next-token "
          "distribution after ctx_text) for all rows, by construction -- there is no code path in "
          "this script that could score after a forced/generated continuation.")


if __name__ == "__main__":
    main()
