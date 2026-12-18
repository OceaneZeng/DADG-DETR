import pytest

from tools.owod.diagnostics.trace_m_task1_layer_coverage import STAGES, last_coverage, size_bucket, verify_trace


def row(area, **ious):
    best = dict.fromkeys(STAGES, 0.)
    best.update(ious)
    return dict(image_id=11, size=size_bucket(area), best_iou=best, last_coverage=last_coverage(best))


def test_coverage_tracks_recovery_and_loss_at_the_threshold():
    rows = {
        1: row(31**2, dense=.6, decoder1=.5, decoder4=.7),
        2: row(32**2, dense=.8, shortlist=.7, selected=.5),
        3: row(96**2, dense=.49),
        4: row(100**2, final=.5),
        5: row(110**2, decoder3=.9, final=.7),
    }
    misses = {str(i): dict(image_id=11, cause='no_candidate') for i in (1, 2, 3)}
    misses['4'] = dict(image_id=11, cause='low_rank')
    summary = verify_trace(rows, misses, {5})
    subset = summary['no_candidate']
    assert subset['all']['last_coverage'] == {'intermediate_decoder': 1, 'selected': 1, 'never': 1}
    assert subset['small']['covered']['decoder1'] == 1
    assert subset['medium']['covered']['selected'] == 1
    assert subset['large']['count'] == 1
    assert summary['misses']['all']['covered']['final'] == 1
    assert summary['all_unknown']['all']['covered']['final'] == 2


def test_requires_exact_archived_no_candidate_membership():
    rows = {1: row(500, final=.5), 2: row(100, dense=.65)}
    misses = {'1': dict(image_id=11, cause='no_candidate'), '2': dict(image_id=11, cause='low_rank')}
    with pytest.raises(ValueError, match='membership'):
        verify_trace(rows, misses, set())


def test_separates_shortlist_and_selection_gaps():
    assert row(100, dense=.5)['last_coverage'] == 'dense'
    assert row(100, dense=.6, shortlist=.55)['last_coverage'] == 'shortlist'
