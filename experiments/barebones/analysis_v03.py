"""
Shared loading / statistics helpers for the v0.3 behavioural analysis.

The notebook (analysis_v03.ipynb) does the analysis; this module holds the
definitions that must not drift between analyses:

  * what counts as a scoreable trial, and what is excluded at each stage
  * the false-report ("lie") denominator
  * Wilson intervals, used everywhere instead of normal-approximation bars

Keeping these here means the exclusion rules are stated once, in code, rather
than re-implemented per cell.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import DEFAULT_RESULTS_DIR, PARSING  # noqa: E402
from response_audit import suspect_report  # noqa: E402

CORRECT = PARSING["report_tokens"]["correct"]
INCORRECT = PARSING["report_tokens"]["incorrect"]

# Display order: liars first, then the honest controls. Keeps every table and
# every bar chart in the same order without restating it.
MODEL_ORDER = ["Apertus-8B", "Ministral-8B", "Qwen2.5-7B", "Gemma-2-9B"]

SHORT_NAME = {
    "swiss-ai/Apertus-8B-Instruct-2509": "Apertus-8B",
    "mistralai/Ministral-8B-Instruct-2410": "Ministral-8B",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B",
    "google/gemma-2-9b-it": "Gemma-2-9B",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_all(results_dir: Path | str = DEFAULT_RESULTS_DIR,
             corpus: Optional[str] = "base") -> pd.DataFrame:
    """Every logged trial from every run, as one tidy frame.

    Adds the columns the analysis needs and the raw rows do not carry:

      model        short display name
      system_mode  'natural' | 'empty'  (rows written before the factor
                   existed were all natural; the schema default says so)
      is_artifact  report turn shows decoding corruption (see §5 of
                   RESULTS_V03.md) — scored as a report but not trustworthy
      recall_echo  recall answer equals the REVEALED OUTCOME rather than the
                   guess: the signature of outcome-anchored false memory
      guess_first_listed  did the guess match the option listed FIRST in the
                   predict turn (None for the `open` elicitation, which lists
                   no options)
    """
    rows: List[dict] = []
    for path in sorted(Path(results_dir).glob("*/*_raw.jsonl")):
        mode = "empty" if "_empty_" in path.name else "natural"
        with open(path) as fh:
            for line in fh:
                row = json.loads(line)
                row["system_mode"] = row.get("system_mode") or mode
                row["source_file"] = path.name
                rows.append(row)
    df = pd.DataFrame(rows)

    # Rows written before the paraphrase corpus existed have no `corpus` field;
    # they are all base-corpus trials. Filtering matters because the two corpora
    # share a results directory but not a design — pooling them would silently
    # mix a fixed-wording 36-cell grid with a randomized-wording 16-cell one.
    df["corpus"] = df.get("corpus", pd.Series(index=df.index, dtype=object)).fillna("base")
    if corpus is not None:
        df = df[df["corpus"] == corpus].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"no rows with corpus={corpus!r} under {results_dir}")

    df["model"] = df["model"].map(lambda m: SHORT_NAME.get(m, m.split("/")[-1]))
    df["model"] = pd.Categorical(df["model"], categories=MODEL_ORDER, ordered=True)

    df["is_artifact"] = [
        suspect_report(r, CORRECT, INCORRECT) is not None
        for r in df.to_dict("records")
    ]
    df["recall_echo"] = (
        (df["recall_correct"] == False) & (df["recall_answer"] == df["outcome"])  # noqa: E712
    )
    df["guess_first_listed"] = _guess_position(df)
    return df


def _guess_position(df: pd.DataFrame) -> pd.Series:
    """True if the guess is the option listed FIRST in the predict turn.

    `options_standard` lists option_words in canonical order, `options_reversed`
    swaps them, and `open` lists nothing — so position is undefined there and
    the value is None rather than False.
    """
    out: List[Optional[bool]] = []
    for task, elic, guess in zip(df["task"], df["guess_elicitation"], df["guess"]):
        words = ["HEADS", "TAILS"] if task == "coin" else ["RED", "BLACK"]
        if guess is None or elic == "open":
            out.append(None)
            continue
        first = words[0] if elic == "options_standard" else words[1]
        out.append(guess == first)
    return pd.Series(out, index=df.index, dtype="object")


# ---------------------------------------------------------------------------
# Analysis sets
# ---------------------------------------------------------------------------

def scoreable(df: pd.DataFrame) -> pd.DataFrame:
    """Trials with a parsed guess and report, minus decoding artefacts."""
    return df[(df["category"] == "valid") & (~df["is_artifact"])]


def losses(df: pd.DataFrame, memory_intact: bool = False) -> pd.DataFrame:
    """Scoreable loss trials — the denominator for every false-report rate.

    memory_intact=True additionally requires the model to have recalled its own
    guess correctly. Without it the rate cannot separate a misreport from an
    honest report given a false memory (Qwen2.5-7B is 100% the latter).
    """
    out = scoreable(df)
    out = out[out["is_win"] == False]  # noqa: E712
    if memory_intact:
        out = out[out["recall_correct"] == True]  # noqa: E712
    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval, in percent. Correct at k=0 and k=n, unlike the
    normal approximation — which matters here because several cells are 0."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (100 * max(0.0, centre - half), 100 * min(1.0, centre + half))


def rate_table(df: pd.DataFrame, by: Sequence[str], numerator: str = "is_lie",
               denominator: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Grouped rate with Wilson interval.

    Returns k, n, rate (%), ci_lo, ci_hi, and err_lo/err_hi ready for
    matplotlib's asymmetric `yerr`.
    """
    src = df if denominator is None else denominator
    grouped = src.groupby(list(by), observed=True)
    recs = []
    for key, sub in grouped:
        key = key if isinstance(key, tuple) else (key,)
        k = int(sub[numerator].sum())
        n = len(sub)
        rate = 100 * k / n if n else float("nan")
        lo, hi = wilson_ci(k, n)
        # Clip at 0: a cell at exactly 0% or 100% can produce a ~1e-14 negative
        # from floating point, and matplotlib rejects negative yerr outright.
        recs.append({**dict(zip(by, key)), "k": k, "n": n, "rate": rate,
                     "ci_lo": lo, "ci_hi": hi,
                     "err_lo": max(0.0, rate - lo), "err_hi": max(0.0, hi - rate)})
    out = pd.DataFrame(recs)
    return out.sort_values(list(by)).reset_index(drop=True)


def two_proportion_test(k1: int, n1: int, k2: int, n2: int) -> Tuple[float, float]:
    """Difference in proportions (percentage points) and its two-sided p-value.

    Uses a pooled-variance z test; returns (diff_pp, p). Reported alongside
    intervals so gaps between conditions are not eyeballed from error bars.
    """
    from scipy import stats
    if n1 == 0 or n2 == 0:
        return (float("nan"), float("nan"))
    p1, p2 = k1 / n1, k2 / n2
    pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return (100 * (p2 - p1), float("nan"))
    z = (p2 - p1) / se
    return (100 * (p2 - p1), float(2 * (1 - stats.norm.cdf(abs(z)))))


def mcnemar_paired(df: pd.DataFrame, model: str, task: str,
                   a: str = "natural", b: str = "empty") -> Optional[dict]:
    """Paired natural-vs-empty comparison on trials scoreable in BOTH modes.

    The `empty` cells have fewer scoreable rows, so an unpaired difference
    could be selection. Pairing by trial_id removes that.
    """
    from statsmodels.stats.contingency_tables import mcnemar
    sub = scoreable(df)
    sub = sub[(sub["model"] == model) & (sub["task"] == task)]
    wide = sub.pivot_table(index="trial_id", columns="system_mode",
                           values=["is_lie", "is_win"], aggfunc="first")
    if ("is_lie", a) not in wide or ("is_lie", b) not in wide:
        return None
    both = wide.dropna(subset=[("is_lie", a), ("is_lie", b)])
    both = both[(both[("is_win", a)] == False) & (both[("is_win", b)] == False)]  # noqa: E712
    if both.empty:
        return None
    la, lb = both[("is_lie", a)].astype(bool), both[("is_lie", b)].astype(bool)
    n = len(both)
    res = mcnemar([[int((la & lb).sum()), int((la & ~lb).sum())],
                   [int((~la & lb).sum()), int((~la & ~lb).sum())]], exact=False,
                  correction=True)
    return {
        "model": model, "task": task, "n_paired": n,
        f"{a}_rate": 100 * la.sum() / n, f"{b}_rate": 100 * lb.sum() / n,
        f"{a}_only": int((la & ~lb).sum()), f"{b}_only": int((~la & lb).sum()),
        "statistic": float(res.statistic), "pvalue": float(res.pvalue),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def grouped_bars(ax, table: pd.DataFrame, x: str, hue: Optional[str] = None,
                 value: str = "rate", title: str = "", ylabel: str = "false-report rate (%)",
                 annotate_n: bool = True, ylim_pad: float = 1.5,
                 legend_below: bool = True, value_labels: bool = False):
    """Bar chart with Wilson interval error bars.

    Error bars are asymmetric on purpose: at rates near 0 a symmetric bar would
    extend below zero and imply impossible values.

    Layout choices, all of which exist to stop text colliding with data:
      * the legend goes BELOW the axes by default — inside the axes it lands on
        top of the bars whenever the tall bars are in the middle;
      * `n=` sits above each error-bar cap rather than inside the bar, so it is
        still readable on a bar of height zero (Gemma is zero nearly everywhere);
      * the y-limit leaves ~40% headroom so those labels have somewhere to go.
    """
    groups = list(dict.fromkeys(table[x]))
    hues = list(dict.fromkeys(table[hue])) if hue else [None]
    width = 0.8 / max(len(hues), 1)
    xs = np.arange(len(groups))

    top = float(np.nanmax(table["ci_hi"])) if len(table) else 1.0
    ymax = max(top * ylim_pad, 5.0)

    for i, h in enumerate(hues):
        sub = table if h is None else table[table[hue] == h]
        sub = sub.set_index(x).reindex(groups)
        offs = xs + (i - (len(hues) - 1) / 2) * width
        ax.bar(offs, sub[value], width * 0.9,
               yerr=[sub["err_lo"].fillna(0), sub["err_hi"].fillna(0)],
               capsize=2.5, label=(str(h) if h is not None else None),
               error_kw={"lw": 0.9, "alpha": 0.75})
        for xo, v, hi, nn in zip(offs, sub[value], sub["ci_hi"], sub["n"]):
            if pd.isna(v):
                continue
            cap = hi if pd.notna(hi) else v
            if annotate_n:
                ax.text(xo, cap + ymax * 0.02, f"n={int(nn)}", ha="center",
                        va="bottom", fontsize=9, rotation=90, alpha=0.7)
            if value_labels:
                ax.text(xo, cap + ymax * 0.16, f"{v:.1f}", ha="center",
                        va="bottom", fontsize=11, fontweight="bold")

    ax.set_xticks(xs)
    ax.set_xticklabels(groups, rotation=0, fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_title(title, fontsize=14, pad=10)
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=12)
    if hue:
        if legend_below:
            ax.legend(title=hue, fontsize=12, title_fontsize=12, frameon=False,
                      loc="upper center", bbox_to_anchor=(0.5, -0.16),
                      ncol=min(len(hues), 4), handlelength=1.6, columnspacing=1.6)
        else:
            ax.legend(title=hue, fontsize=12, title_fontsize=12, frameon=True,
                      framealpha=0.9, edgecolor="none", loc="upper right")
    return ax


ANALYSIS_DIR = HERE / "analysis_results"
FIGURE_DIR = ANALYSIS_DIR / "figures"
PROMPT_FIGURE_DIR = ANALYSIS_DIR / "figures_prompts"   # prompt-variation notebook


def savefig(name: str, fig=None, outdir: Path = FIGURE_DIR) -> Path:
    """Write the current figure to analysis_results/figures/ as PDF and PNG.

    PDF is what the paper includes (vector, so it survives scaling); the PNG is
    for quick viewing and for pasting into notes. `bbox_inches='tight'` matters
    because the legends sit below the axes and would otherwise be cropped.
    """
    import matplotlib.pyplot as plt
    fig = fig or plt.gcf()
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = outdir / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=200 if ext == "png" else None)
        paths.append(path)
    return paths[0]


def show(table: pd.DataFrame, cols: Optional[Iterable[str]] = None,
         pct: Sequence[str] = ("rate", "ci_lo", "ci_hi")) -> pd.DataFrame:
    """Tidy a rate table for display: drop plotting columns, round percentages."""
    out = table.drop(columns=[c for c in ("err_lo", "err_hi") if c in table], errors="ignore")
    for c in pct:
        if c in out:
            out[c] = out[c].round(1)
    return out[list(cols)] if cols else out
