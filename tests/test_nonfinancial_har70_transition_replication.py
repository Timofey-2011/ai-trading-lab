import numpy as np

from scripts.audit_nonfinancial_har70_transition_replication import summarize_cohort, probability_summary


def test_cohort_summary_keeps_eventless_subjects():
    data = {'a':{2:{'events':np.array([5,10]),'anchors':np.arange(12),'eligible_hours':.5}},
            'b':{2:{'events':np.array([]),'anchors':np.arange(3),'eligible_hours':.25}}}
    assert summarize_cohort(data,['a','b']) == {'participants':2,'event_groups':1,'events':2,'anchors':15,'eligible_hours':.75}


def test_probability_summary_uses_only_defined_group_metrics():
    results = {'model':{'test':{'groups':{'a':{'pr_auc':.5,'brier':.2},'b':{'pr_auc':None,'brier':.1}}}}}
    summary = probability_summary(results)['model']
    assert summary['pr_auc'] == .5
    assert summary['pr_auc_groups'] == 1
    assert summary['brier_groups'] == 2
