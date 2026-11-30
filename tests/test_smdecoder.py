"""pytest entry points.  quick: the built-in self-check and two deterministic slices of the stored results."""
import json, os, sys
import numpy as np
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import smdecoder as s

REF = json.load(open(os.path.join(ROOT, 'results', 'lemma.json')))
FRAG = json.load(open(os.path.join(ROOT, 'results', 'fragments.json')))


@pytest.mark.quick
def test_self_check():
    s.check()            # isometry, table == rule function, decoder == reference, orbits are chains, bounds


@pytest.mark.quick
@pytest.mark.parametrize('u', ['1', '0'])
def test_lemma_slice_matches_reference(u):
    key = f'1bit_u{u}_alpha0.1_gamma0.1'
    got = s.run(out=None, only={key})[key]
    np.testing.assert_allclose(got['A_mean'], REF[key]['A_mean'], rtol=1e-9, atol=1e-12)
    assert got['halt_fraction'] == REF[key]['halt_fraction']


@pytest.mark.quick
def test_local_dimensions():
    m = s.Machine(s.TM2_1BIT)
    assert m.isometry_check()['local_dim'] == 9387 and m.closure()[2] == 2262
    assert len(s.TM1_STATES) == 56 and len(s.tm1_table()) == 111


@pytest.mark.slow
def test_fragment_slice_matches_reference():
    got = s.run_fragments(Ls=(8,), out=None, ensembles=('full', 'reach'))
    for k, v in got.items():
        for q in ('le4', 'mean', 'between_n'):
            np.testing.assert_allclose(v[q], FRAG[k][q], rtol=1e-9)


@pytest.mark.slow
def test_universal_machine():
    if not s.URTM_RULES: pytest.skip('data/urtm24-4.txt missing: run python scripts/fetch_morita_table.py')
    s.check_universal()   # Morita's 24-state, 4-symbol machine in the place of TM2: table, isometry, dimensions, runs
