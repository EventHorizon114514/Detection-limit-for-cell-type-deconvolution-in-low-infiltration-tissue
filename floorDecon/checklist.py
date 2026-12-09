"""floorDecon.checklist -- reporting-completeness checklist (I1-I6).

Scoring: each item 0 / 1 / 2; not assessable (paywall, abstract does not say) -> NaN, excluded
from the denominator.       0 = not done / not reported;
1 = partial (abstract level only, or mentioned without a number);
2 = complete and checkable (gives the number, the scale, and enough to reproduce).
Index: compliance_index_0_3 = 1.5 * mean(assessable scores), so all-maximum maps to 3.0.
"""
import math

ITEMS = {
    "I1": ("Methods and hyperparameters", "method, hyperparameters and implementation version stated"),
    "I2": ("Fraction scale", "absolute tissue fraction vs relative score; linear vs log"),
    "I3": ("Calibration design", "injection gradient / dilution series / known-truth calibration"),
    "I4": ("Measured floor", "a measured detection limit reported together with its criterion"),
    "I5": ("Reference stability", "reference / marker sensitivity, leave-one-donor and similar"),
    "I6": ("Uncertainty", "interval / replicates / bootstrap on the fractions, not model AUC alone"),
}
SCORES = (0, 1, 2)
INDEX_SCALE = 1.5


def _norm(v):
    if v is None:
        return float("nan")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return float("nan") if math.isnan(f) else f


def compliance_index(scores):
    """0-3 index; NaN when nothing is assessable."""
    vals = [_norm(scores.get(k)) for k in ITEMS]
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return float("nan")
    return INDEX_SCALE * sum(vals) / len(vals)


def score_report(scores, ref="", note="", strict=False):
    """Return a structured report for the given item scores.

    With strict=True a score outside {0,1,2} is treated as an input error and raises ValueError.
    """
    out = {"ref": ref, "items": {}, "n_assessable": 0}
    bad = []
    for k, (name, desc) in ITEMS.items():
        v = _norm(scores.get(k))
        if strict and not math.isnan(v) and v not in SCORES:
            bad.append((k, v))
        out["items"][k] = {"name": name, "description": desc,
                           "score": None if math.isnan(v) else v,
                           "assessable": not math.isnan(v)}
        if not math.isnan(v):
            out["n_assessable"] += 1
    if bad:
        raise ValueError("scores must be 0/1/2 or None: %r" % (bad,))
    out["compliance_index_0_3"] = compliance_index(scores)
    out["note"] = note
    return out


def audit(scores, ref="", note=""):
    """Alias of score_report (the word "audit" is used in the manuscript)."""
    return score_report(scores, ref=ref, note=note)
