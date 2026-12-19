import numpy as np,pandas as pd,pytest
from floorDecon.probability import rank_cutoff,sustained_probability_boundary,few_point_boundary,evaluate_detection

def test_rank_cutoff():
    assert np.isinf(rank_cutoff([0,.1]))
    assert rank_cutoff(np.zeros(19))==0
    assert rank_cutoff(np.arange(19))==18
def test_sustained():
    assert sustained_probability_boundary([0,.01,.02,.03],[0,.95,.8,.95])==.03
    assert np.isnan(sustained_probability_boundary([0,.01,.02],[0,.95,.6]))
def test_few_point():
    assert np.isnan(few_point_boundary(.01,0,.01,0))
    assert few_point_boundary(.02,.01,.005,1)>.01
def example():
    c=pd.DataFrame({"donor":[f"c{i}" for i in range(19)],"fold":0,"level":0.,"estimate":0.})
    v=pd.DataFrame([dict(donor=f"t{i}",fold=0,level=p,estimate=p) for i in range(5) for p in [0,.01,.02]])
    return c,v
def test_eval_and_failure():
    c,v=example()
    result=evaluate_detection(c,v,policy="donor_rank_max",bootstrap=10)
    assert result["candidate_lod"]==.01 and result["fpr"]==0
    assert result["candidate_loq"]==.01 and result["donor_any_positive_upper95"]>.4
    v.loc[v.level==0,"estimate"]=.001
    assert evaluate_detection(c,v,bootstrap=0)["status"]=="fpr_failed"
    assert evaluate_detection(c.iloc[:2],v,bootstrap=0)["status"]=="insufficient_calibration_units"
def test_leakage():
    c,v=example()
    v.loc[v.donor=="t0","donor"]="c0"
    with pytest.raises(ValueError):evaluate_detection(c,v)


def test_incomplete_calibration_and_validation_blanks():
    c, v = example()
    extra = c.iloc[[0]].copy().assign(donor="new", level=.01, estimate=.01)
    with pytest.raises(ValueError, match="each calibration donor"):
        evaluate_detection(pd.concat([c,extra]),v,bootstrap=0)
    with pytest.raises(ValueError, match="each validation donor"):
        evaluate_detection(c,v[~((v.donor=="t0")&(v.level==0))],bootstrap=0)

def test_incomplete_validation_grid():
    c,v=example()
    incomplete=v[~((v.donor=="t0")&(v.level==.02))]
    with pytest.raises(ValueError, match="complete concentration grid"):
        evaluate_detection(c,incomplete,bootstrap=0)
