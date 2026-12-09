# -*- coding: utf-8 -*-
"""Generate the cross-language parity fixture for the R port.

Writes ``parity_data.json`` next to this file: inputs plus the values the Python
implementation produces. ``test-parity.R`` recomputes them in R and compares.

中文对应：生成 R 端对拍用的固定夹具（输入 + Python 端期望值）。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))   # toolkit root

from floorDecon import criteria, inject, checklist   # noqa: E402

LEVELS = [0.0, 0.1, 0.3, 1.0, 3.0, 5.0, 7.0, 10.0, 20.0, 40.0]
EST = {
    0.0: [0.004, 0.006, 0.003, 0.005, 0.007],
    0.1: [0.0004, 0.0005, 0.0006],
    0.3: [0.0028, 0.0032, 0.0030],
    1.0: [0.0096, 0.0104, 0.0100],
    3.0: [0.0295, 0.0305, 0.0300],
    5.0: [0.0495, 0.0505, 0.0500],
    7.0: [0.0695, 0.0705, 0.0700],
    10.0: [0.0995, 0.1005, 0.1000],
    20.0: [0.199, 0.203, 0.201],
    40.0: [0.398, 0.402, 0.401],
}

rng = np.random.default_rng(20261206)
S = rng.random((4, 40)) * 100.0
bg = S.mean(0)
L = np.linspace(200.0, 8000.0, 40)
MASK = np.array([(i % 7) == 0 for i in range(40)])
PAIRS = {2: 1, 3: 2}                # TYPE row j <- row i (0-based; R gets +1)
MASS = np.array([1.0, 2.0, 0.5, 1.5])
PHI, KAPPA, EPS = 0.10, 0.072, 0.01

thr = criteria.null_threshold(EST[0.0])
POS_LEVELS = [lv for lv in LEVELS if 0 < lv <= 3.0]          # 0.1, 0.3, 1.0, 3.0
b = criteria.fit_b([np.mean(EST[lv]) for lv in POS_LEVELS],   # estimates at those levels
                   [lv / 100.0 for lv in POS_LEVELS])         # truth as fractions
se0 = float(np.std(EST[0.0], ddof=1))
ps = criteria.pstar(se0, b, len(EST[0.0]))
means = {float(lv): float(np.mean(EST[lv])) for lv in LEVELS}   # float keys: the API expects them
floor = criteria.sustained_floor(means, thr, levels=LEVELS)

S_amb, i_amb = inject.ambient_contamination(S, EPS, bg)
S_sz, i_sz = inject.cell_size_equalize(S, MASS)
S_len, i_len = inject.length_bias(S, L, kappa=KAPPA, reference="median")
S_mix, i_mix = inject.annotation_column_mix(S, PHI, pairs=PAIRS)
S_drp, i_drp = inject.gene_dropout(S, mask=MASK, mode="zero")

SCORES = {"I1": 2, "I2": 1, "I3": 0, "I4": 0, "I5": 0, "I6": None}

out = {
    "levels": LEVELS,
    "est": {str(k): v for k, v in EST.items()},
    "se0": se0, "b": b, "thr": thr, "pstar": ps, "floor": floor,
    "level_means": means,
    "pos_levels": POS_LEVELS,
    "ceiling_cases": [[1.0, 1.0], [1.5, 3.0], [0.05, 0.1], [100.0, 40.0]],
    "S": S.tolist(), "background": bg.tolist(), "lengths": L.tolist(),
    "mask": [bool(x) for x in MASK], "pairs_tgt0": [k for k in PAIRS],
    "pairs_src0": [PAIRS[k] for k in PAIRS],
    "mass": MASS.tolist(), "phi": PHI, "kappa": KAPPA, "epsilon": EPS,
    "expected": {
        "ambient": {"S": S_amb.tolist(), "diagnosis": {k: i_amb[k] for k in
                    ("col_cos_median", "col_cos_min", "frac_genes_changed", "max_abs_rel_change")}},
        "size": {"S": S_sz.tolist(), "diagnosis": {k: i_sz[k] for k in
                 ("col_cos_median", "col_cos_min", "frac_genes_changed", "max_abs_rel_change")}},
        "length": {"S": S_len.tolist(), "diagnosis": {k: i_len[k] for k in
                   ("col_cos_median", "col_cos_min", "frac_genes_changed", "max_abs_rel_change")}},
        "annot": {"S": S_mix.tolist(), "diagnosis": {k: i_mix[k] for k in
                  ("col_cos_median", "col_cos_min", "frac_genes_changed", "max_abs_rel_change")}},
        "dropout": {"S": S_drp.tolist(), "diagnosis": {k: i_drp[k] for k in
                    ("col_cos_median", "col_cos_min", "frac_genes_changed", "max_abs_rel_change")}},
    },
    "checklist": {"scores": SCORES, "compliance_index": checklist.compliance_index(SCORES),
                  "n_assessable": checklist.score_report(SCORES)["n_assessable"]},
}

def sanitize(o):
    """NaN/Inf are not valid JSON; emit null instead. 中文：NaN/Inf 不是合法 JSON，写 null。"""
    if isinstance(o, dict):
        return {k: sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


out = sanitize(out)
path = os.path.join(HERE, "parity_data.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(out, f, allow_nan=False)
print("wrote", path, os.path.getsize(path), "bytes")
print("thr=%.12f b=%.12f p*=%.12f floor=%s" % (thr, b, ps, floor))
