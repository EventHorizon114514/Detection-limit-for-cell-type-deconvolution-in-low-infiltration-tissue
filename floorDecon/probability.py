"""Probability-based detection and quantification in unit fractions.

Calibration and evaluation are distinct. A rank cutoff applies to exchangeable
units (mixtures or donors, as selected). Donor rank-max uses one maximum across
the same number of blank draws per calibration donor. The resulting bound is
marginal for an exchangeable new donor maximum, conditional on the fixed reference.
"""
import numpy as np
import pandas as pd
from scipy.stats import beta, norm


def rank_cutoff(values, alpha=0.05):
    """One-sided finite-sample rank cutoff; return +inf if the rank is unavailable."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all():
        raise ValueError("provide a nonempty finite vector")
    index = int(np.ceil((len(v) + 1) * (1 - alpha))) - 1
    return float(np.sort(v)[index]) if index < len(v) else float("inf")


def sustained_probability_boundary(level, probability, power=0.90):
    """First positive tested level meeting the target at all higher tested levels."""
    level = np.asarray(level, dtype=float)
    probability = np.asarray(probability, dtype=float)
    if not 0 < power < 1:
        raise ValueError("power must be between zero and one")
    if (level.ndim != 1 or probability.shape != level.shape or not len(level)
            or not np.isfinite(level).all() or not np.isfinite(probability).all()
            or np.any(np.diff(level) <= 0) or np.any(level < 0) or np.any(level > 1)
            or np.any((probability < 0) | (probability > 1))):
        raise ValueError("levels must be strictly increasing unit fractions with probabilities in [0,1]")
    for i, p in enumerate(level):
        if p > 0 and np.all(probability[i:] >= power):
            return float(p)
    return float("nan")


def few_point_boundary(tau, mean0, low_sd, slope, power=0.90):
    """Local normal-response approximation, in the same truth units as slope."""
    if not 0 < power < 1:
        raise ValueError("power must be between zero and one")
    if not np.isfinite([tau, mean0, low_sd, slope]).all() or slope <= 0 or low_sd < 0:
        return float("nan")
    return float(max(0, (tau - mean0 + norm.ppf(power) * low_sd) / slope))


def evaluate_detection(calibration, validation, *, alpha=0.05, power=0.90,
                       abs_tol=0.001, rel_tol=0.25, policy="pooled",
                       bootstrap=500, seed=0):
    """Evaluate one tissue/target/method/design with columns donor, fold, level, estimate.

    Inputs contain unit fractions; rows at level 0 are known target-absent.
    The evaluation equal-weights donors. The calibration and validation donor
    sets must be disjoint within each reference fold. Each calibration and validation
    donor must have a blank; validation donors must share a full grid. A donor may be evaluated
    in only one fold. Results are candidate LoD/LoQ unless FPR and validation
    evidence are adequate. Bootstrap intervals resample validation donors, not
    synthetic mixture rows. A zero bootstrap FPR interval may be uninformative
    with few donors; a binomial donor-any-positive upper bound is also reported.
    Its population interpretation requires independent test donors and a fixed rule;
    cross-fold reference reuse can make this a descriptive bound.
    """
    if not 0 < alpha < 1 or not 0 < power < 1 or abs_tol < 0 or rel_tol < 0 or bootstrap < 0:
        raise ValueError("invalid alpha, power, tolerance or bootstrap count")
    if policy not in ("pooled", "donor_rank_max"):
        raise ValueError("unknown calibration policy")
    needed = {"donor", "fold", "level", "estimate"}
    cal, val = calibration.copy(), validation.copy()
    for data in (cal, val):
        if data.empty or not needed <= set(data.columns) or data[list(needed)].isna().any().any():
            raise ValueError("nonempty complete donor/fold/level/estimate data required")
        if not np.isfinite(data[["level", "estimate"]].to_numpy(float)).all():
            raise ValueError("nonfinite level or estimate")
        if not data.level.between(0,1).all() or not data.estimate.between(0,1).all():
            raise ValueError("levels and estimates must be unit fractions")
    if val.groupby("donor").fold.nunique().max() > 1:
        raise ValueError("validation donor used in multiple folds")
    if set(cal.fold) != set(val.fold):
        raise ValueError("calibration and validation fold sets differ")
    frames, thresholds = [], []
    for fold, test in val.groupby("fold"):
        train = cal[cal.fold == fold]
        if set(train.donor) & set(test.donor):
            raise ValueError("calibration/validation donor leakage within fold")
        null = train[train.level == 0]
        if null.empty or not (test.level == 0).any():
            raise ValueError("empty calibration or validation null")
        if set(null.donor) != set(train.donor):
            raise ValueError("each calibration donor must have a known target-absent observation")
        if set(test.loc[test.level == 0, "donor"]) != set(test.donor):
            raise ValueError("each validation donor must have a known target-absent observation")
        expected_levels = set(val.level)
        if any(set(g.level) != expected_levels for _, g in test.groupby("donor")):
            raise ValueError("validation donors must share a complete concentration grid")
        if policy == "donor_rank_max":
            n_by = null.groupby("donor").size()
            if n_by.nunique() != 1 or test[test.level==0].groupby("donor").size().max() > n_by.iloc[0]:
                raise ValueError("rank-max needs equal calibration repeats and <= calibration repeats per test donor")
            values = null.groupby("donor").estimate.max().to_numpy()
        else:
            values = null.estimate.to_numpy()
        tau = rank_cutoff(values, alpha)
        thresholds.append(dict(fold=fold, threshold=tau, calibration_units=len(values)))
        if not np.isfinite(tau):
            continue
        test = test.copy()
        test["detected"] = test.estimate > tau
        test["quantified"] = test.detected & (abs(test.estimate-test.level) <= np.maximum(abs_tol,rel_tol*test.level))
        frames.append(test)
    threshold_table=pd.DataFrame(thresholds)
    if not np.isfinite(threshold_table.threshold).all():
        return dict(status="insufficient_calibration_units", candidate_lod=np.nan, candidate_loq=np.nan,
                    fpr=np.nan, thresholds=threshold_table, curves=pd.DataFrame())
    d=pd.concat(frames,ignore_index=True)
    means=d.groupby(["donor","level"])[["detected","quantified"]].mean()
    curve=means.groupby("level").mean().reset_index()
    if curve.level.iloc[0] != 0 or not (curve.level>0).any():
        raise ValueError("evaluation requires blank and positive levels")
    fpr=float(curve.detected.iloc[0])
    lod=sustained_probability_boundary(curve.level,curve.detected,power)
    loq=sustained_probability_boundary(curve.level,curve.quantified,power)
    blank=d[d.level==0].groupby("donor").detected
    any_positive=blank.max().astype(int)
    n=len(any_positive); count=int(any_positive.sum())
    upper=1.0 if count==n else float(beta.ppf(0.95,count+1,n-count))
    result=dict(status="fpr_failed" if fpr>alpha else "not_attained" if not np.isfinite(lod) else "point_criteria_met",
                candidate_lod=lod,candidate_loq=loq,fpr=fpr,donors=n,donor_any_positive=count,
                donor_any_positive_upper95=upper,thresholds=threshold_table,curves=curve)
    if bootstrap:
        rng=np.random.default_rng(seed)
        pivot=means.unstack()
        donors=pivot.index.to_numpy()
        sampled_lod=[];sampled_loq=[];sampled_fpr=[]
        for _ in range(bootstrap):
            sample=pivot.loc[rng.choice(donors,len(donors),replace=True)]
            det=sample.detected.mean().reindex(curve.level).to_numpy()
            quant=sample.quantified.mean().reindex(curve.level).to_numpy()
            if not np.isfinite(det).all() or not np.isfinite(quant).all():continue
            sampled_lod.append(sustained_probability_boundary(curve.level,det,power))
            sampled_loq.append(sustained_probability_boundary(curve.level,quant,power))
            sampled_fpr.append(det[0])
        def limits(values):
            if not len(values):return np.nan,np.nan,np.nan
            v=np.where(np.isfinite(values),values,np.inf);v.sort()
            return v[int(.025*(len(v)-1))],v[int(.975*(len(v)-1))],float(np.isinf(v).mean())
        result["lod_interval_lo"], result["lod_interval_hi"], result["lod_bootstrap_not_attained"]=limits(sampled_lod)
        result["loq_interval_lo"], result["loq_interval_hi"], result["loq_bootstrap_not_attained"]=limits(sampled_loq)
        result["bootstrap_valid"]=len(sampled_fpr)
        result["fpr_bootstrap_lo"],result["fpr_bootstrap_hi"]=np.quantile(sampled_fpr,[.025,.975]) if sampled_fpr else [np.nan,np.nan]
    return result
