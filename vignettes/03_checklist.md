# 3. Scoring a paper against the reporting checklist

This is a reading task. The package scores and applies the rules; it does not decide whether a paper
actually stated something.

## The six items

| key | item | 2 = complete and checkable | 1 = partial | 0 = absent |
|---|---|---|---|---|
| `I1` | methods and hyperparameters | method, hyperparameters, implementation version | method name only | not stated |
| `I2` | fraction scale | absolute tissue fraction vs relative score, linear vs log | inferable | not stated |
| `I3` | calibration design | injection gradient, dilution series, or known truth | mentioned, no design | none |
| `I4` | measured floor | reports a measured detection limit with its criterion | a number without a criterion | none |
| `I5` | reference stability | reference / marker sensitivity, leave-one-donor, similar | partial | none |
| `I6` | uncertainty | interval, replicates or bootstrap on the fractions | standard deviation only | none |

`I2` and `I3` are different questions: `I2` asks what the fraction is relative to, `I3` asks whether
there is a known-truth calibration. A paper can state its scale clearly and still have `I3 = 0`.

## Scoring

```python
from floorDecon import checklist

scores = {"I1": 2, "I2": 1, "I3": 0, "I4": 0, "I5": 0, "I6": None}
rep = checklist.score_report(scores, ref="Example et al. 2026", strict=True)
print(rep["n_assessable"], checklist.compliance_index(scores))
```

The index is `1.5 * mean(assessable scores)`, so all-maximum maps to 3.0. The example above gives
0.90.

## Three rules

1. **`None` is not 0.** Use it when the item cannot be judged (paywall, abstract only). Counting
   unassessable items as 0 systematically deflates scores.
2. **`strict=True` only tightens the input check** to `{0, 1, 2}`; it does not change the criteria.
3. **A low score is not a low-quality study.** The two lowest scores in the manuscript (0.30) come
   from full-text items — they are low because the evidence was checkable, not because the work was
   worse. Always report the evidence basis alongside the score (full text, abstract, page count).

## Reference distribution

Across the 11 applications scored in the manuscript: compliance index median 0.500 (range
0.300-1.200); median 0.600 for the six papers with four or more assessable items; **0/11 report a
measured floor, 0/11 report reference stability, 1/11 report a tissue fraction rather than a
relative score.** That distribution, not any single score, is the argument for the checklist.
