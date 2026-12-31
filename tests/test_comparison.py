import pandas as pd
import pytest

from gstripe.comparison import compare_stripe_sets, compare_striping_domain_sets


@pytest.fixture
def stripes():
    return pd.DataFrame({
        'dataset': ['a','a','b','b'], 'cell': ['GM']*4, 'chromosome': ['chr22']*4,
        'direction': ['R']*4, 'start': [1,6,2,20], 'end': [10,15,12,24],
        'anchor_start': [1,6,2,20], 'anchor_end': [5,8,7,23], 'stripe_id': [1,2,1,2]
    }).set_index(['cell','dataset','stripe_id','chromosome','direction'])


@pytest.mark.parametrize('domains', [False, True])
def test_comparison(stripes, domains):
    from gstripe import stats
    fn = stats.compare_striping_domains_single if domains else stats.compare_stripes_single
    pairs, counts, table, axes = fn(stripes, by='dataset', on='cell')
    row = counts.loc[('GM','a','GM','b')]
    assert row.m_A == row.n_A == (1 if domains else 2)
    assert row.p_A == 1 and row.p_B == .5
    assert row.m_B == 1 and row.n_B == 2
    assert table.loc[('GM','a'), 'b'] == row.m_A
    assert counts.loc[('GM','b','GM','a')].p_A == .5
    assert len(pairs.query("dataset_A == 'a' and dataset_B == 'b'")) == row.m_A


def test_independent_sets(stripes):
    a = stripes.iloc[:2]
    b = stripes.iloc[2:].reset_index().rename(columns={'dataset':'sample', 'cell':'tissue'})
    r = compare_stripe_sets(a, b, by_A='dataset', by_B='sample', on_A='cell', on_B='tissue')
    assert list(r.pairs.stripe_id_A) == [1, 2]
    assert list(r.pairs.stripe_id_B) == [1, 1]
    assert r.unmatched_A.empty and list(r.unmatched_B.stripe_id) == [2]
    assert r.counts.m_B.item() == 1
    assert compare_stripe_sets(b, a).counts.p_B.item() == 1
    assert compare_striping_domain_sets(a, b).pairs.overlap.item() == 10


def test_boundaries_and_empty(stripes):
    a = stripes.iloc[:1].reset_index()
    b = a.assign(anchor_start=5, anchor_end=8)
    assert compare_stripe_sets(a,b).pairs.empty
    assert compare_stripe_sets(a,b,tolerance=1).pairs.overlap.item() == 0
    assert compare_stripe_sets(a,a.assign(direction='L')).pairs.empty
    assert compare_stripe_sets(a,a.assign(chromosome='chr1')).pairs.empty
    assert compare_stripe_sets(a,a.assign(direction='L'),inner_on='chromosome').counts.p_A.item() == 1
    assert compare_stripe_sets(a,a.iloc[:0]).counts.m_A.item() == 0
    assert len(compare_stripe_sets(a,a.assign(cell='other'),on_A='cell').unmatched_A) == 1
    assert compare_stripe_sets(pd.concat([a,a]),a).counts.n_A.item() == 1
    with pytest.raises(ValueError):
        compare_stripe_sets(a.assign(anchor_end=1))


def test_domains_separate_direction_chromosome_and_touching(stripes):
    a = stripes.iloc[:1].reset_index()
    b = pd.concat([a, a.assign(start=10, end=12), a.assign(direction='L'),
                   a.assign(chromosome='chr1'), a.assign(start=3, end=6)])
    result = compare_striping_domain_sets(a, b)
    assert result.counts.n_B.item() == 4
    assert result.counts.m_B.item() == 1
    assert len(result.unmatched_B) == 3
    assert compare_striping_domain_sets(a, b, inner_on='chromosome').counts.n_B.item() == 3
