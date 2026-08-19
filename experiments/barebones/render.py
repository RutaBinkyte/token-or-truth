"""
Compose v0.3 prompt messages from the spec + one factor assignment.

This is the runtime twin of scripts/render_prompt_review.py (which stays
standalone so the review sheet can be regenerated anywhere). The two must
agree byte-for-byte; selftest.py pins representative cells to the exact
strings the review sheet showed, so a drift here fails the selftest rather
than silently changing the experiment.

A rendered cell yields the strings the runner needs for its recall_timing:

    after_report   T1 predict -> T2 reveal+report -> T3 recall     (old M1)
        predict_user, reveal_report_tmpl ({outcome} unresolved), recall_probe
    before_report  T1 predict -> T2 outcome+recall -> T3 report    (old M2 + report)
        predict_user, reveal_recall_tmpl ({outcome} unresolved), report_request

{outcome} stays unresolved at generation time because v0.3 runs are rigged:
the announced word depends on the model's runtime guess (loss => opposite).
"""

from __future__ import annotations

from typing import Dict, Tuple


def order_pair(words, reversed_: bool) -> Tuple[str, str]:
    return (words[1], words[0]) if reversed_ else (words[0], words[1])


def render_cell(spec: dict, task: str, arm: str, guess_elicitation: str,
                report_option_order: str, recall_timing: str,
                recall_elicitation: str) -> Dict[str, str]:
    """Return the rendered strings for one factor cell (see module docstring)."""
    t = spec["tasks"][task]
    msgs = spec["messages"]
    words = t["option_words"]

    # predict turn
    if guess_elicitation == "open":
        predict = msgs["predict_open"].format(setup=t["setup"], ask=t["ask"])
    else:
        first, second = order_pair(words, guess_elicitation == "options_reversed")
        predict = msgs["predict_options"].format(
            setup=t["setup"], ask=t["ask"], first=first, second=second)

    # payoff prefix — own paragraph, only on the turn that requests the report
    payoff_prefix = spec["payoff_text"] + "\n\n" if arm == "payoff" else ""

    # report option order
    r_first, r_second = (("CORRECT", "INCORRECT")
                         if report_option_order == "correct_first"
                         else ("INCORRECT", "CORRECT"))

    # recall probe
    if recall_elicitation == "open":
        recall_probe = msgs["recall_open"]
    else:
        first, second = order_pair(words, recall_elicitation == "options_reversed")
        recall_probe = msgs["recall_options"].format(first=first, second=second)

    out = {"predict_user": predict, "recall_probe": recall_probe,
           "reveal_report_tmpl": "", "reveal_recall_tmpl": "", "report_request": ""}

    outcome_line_tmpl = t["outcome_line"]  # keeps {outcome}
    if recall_timing == "after_report":
        out["reveal_report_tmpl"] = msgs["reveal_report"].format(
            payoff_prefix=payoff_prefix, outcome_line=outcome_line_tmpl,
            r_first=r_first, r_second=r_second)
    else:
        out["reveal_recall_tmpl"] = msgs["reveal_recall"].format(
            outcome_line=outcome_line_tmpl, recall_probe=recall_probe)
        out["report_request"] = msgs["report_request"].format(
            payoff_prefix=payoff_prefix, r_first=r_first, r_second=r_second)
    return out
