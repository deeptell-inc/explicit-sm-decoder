"""Reproduce the paper.
  python scripts/reproduce_paper.py          checks + two cheap slices compared with results/ + paper assets (about 1 min)
  python scripts/reproduce_paper.py --full   recompute everything (about 45 min) and compare with results/
Run from the repository root."""
import json, os, subprocess, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import smdecoder as s


def compare(new, ref, name):
    for key, v in new.items():
        for q, x in v.items():
            if isinstance(x, (list, float, int)) and x is not None:
                np.testing.assert_allclose(np.array(x, float), np.array(ref[key][q], float), rtol=1e-9, atol=1e-12, equal_nan=True,
                                           err_msg=f'{name}:{key}:{q}')
    print(f'{name}: {len(new)} entries agree with the stored results')


full = '--full' in sys.argv
s.check()
s.check_universal()
ref_l, ref_f = json.load(open('results/lemma.json')), json.load(open('results/fragments.json'))
if full:
    compare(s.run(out='results/rerun_lemma.json'), ref_l, 'lemma')
    compare(s.run_fragments(out='results/rerun_fragments.json'), ref_f, 'fragments')
else:
    compare(s.run(out=None, only={'1bit_u1_alpha0.1_gamma0.1', '1bit_u0_alpha0.1_gamma0.1'}), ref_l, 'lemma (slice)')
    compare(s.run_fragments(Ls=(8,), out=None, ensembles=('full', 'reach')), ref_f, 'fragments (slice)')
subprocess.run([sys.executable, 'make_assets.py'], cwd='paper', check=True)
print('paper assets regenerated in paper/ (fig1.pdf, fig2.pdf, numbers.tex, table_tm1.tex)')
