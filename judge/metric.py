"""Optimization metrics for the judge.

`verdict_match` rewards getting the pass/fail verdict right.
`exact_match` is stricter — the verdict AND the failure_mode must both be correct.
We optimize on `exact_match`: a judge that says "fail" but names the wrong cause is
not fully reliable, and (empirically) naming the mode is where a small model is weakest
and where prompt optimization earns its keep.
"""


def verdict_match(example, pred, trace=None) -> bool:
    """Verdict-only agreement: predicted pass/fail equals the label."""
    return getattr(pred, "verdict", None) == example.verdict


def exact_match(example, pred, trace=None) -> bool:
    """Verdict AND failure_mode both correct. The optimization objective."""
    return (
        getattr(pred, "verdict", None) == example.verdict
        and getattr(pred, "failure_mode", None) == example.failure_mode
    )
