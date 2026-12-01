"""Builds every number, figure and table of the paper from the results files and the code.
usage (from this directory):  python make_assets.py   -> fig1.pdf fig2.pdf numbers.tex table_tm1.tex"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '..')
import smdecoder as s

R = json.load(open('../results/lemma.json')); F = json.load(open('../results/fragments.json'))
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 8,
                     'axes.linewidth': 0.6, 'lines.linewidth': 1.0, 'legend.frameon': False, 'pdf.fonttype': 42})
N = {}                                                                   # macro name -> text

# ---- Fig. 1: long-time average versus ring size
fig, ax = plt.subplots(figsize=(3.4, 2.5))
cols = {0.1: '#1b9e77', 0.03: '#d95f02', 0.01: '#7570b3'}
for g, c in cols.items():
    for u, ls, mk in (('1', '-', 'o'), ('0', '--', 's')):
        d = R[f'1bit_u{u}_alpha0.1_gamma{g}']
        ax.errorbar(d['Ls'], d['A_mean'], d['A_std'], color=c, ls=ls, marker=mk, ms=3, capsize=1.5,
                    label=(rf'$\gamma={g}$' if u == '1' else None), mfc=(c if u == '1' else 'w'))
    ax.axhline(0.45 * s.halt_probability_1bit(2 / 3, g), color=c, lw=0.5, ls=':')
ax.axhline(0.25, color='k', lw=0.6); ax.text(8e8, 0.262, r'lemma: halting $\geq 1/4-\eta$', fontsize=7, ha='right')
ax.text(8e8, 0.04, r'non-halting input $u=0$', fontsize=7, ha='right'); ax.text(1.2e2, 0.455, r'halting input $u=1$', fontsize=7)
ax.set_xscale('log'); ax.set_xlabel('ring size $L$'); ax.set_ylabel(r'long-time average $\bar{\mathcal{A}}$'); ax.set_ylim(-0.02, 0.5)
ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.88), fontsize=7)
fig.tight_layout(pad=0.3); fig.savefig('fig1.pdf'); plt.close(fig)

# ---- Fig. 2: decoding failure, simulation versus exact, and the bound
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.4))
gs = np.logspace(-2.3, -0.7, 40)
for u, beta, c, lab in (('1', 2 / 3, '#d95f02', r'$u=1$: decoded as 0 or nothing'), ('0', 1 / 6, '#1b9e77', r'$u=0$: decoded as 1')):
    ex = [(1 - s.halt_probability_1bit(beta, g)) if u == '1' else s.halt_probability_1bit(beta, g) for g in gs]
    a.plot(gs, ex, color=c, label=lab)
    for g in (0.1, 0.03, 0.01):
        d = R[f'1bit_u{u}_alpha0.1_gamma{g}']; n = d['seeds'] * d['samples_per_seed']
        p = (1 - d['halt_fraction']) if u == '1' else d['halt_fraction']
        a.errorbar([g], [p], [np.sqrt(max(p, 0.5 / n) * (1 - p) / n)], color=c, marker='o', ms=3.5, capsize=2)
a.set_xscale('log'); a.set_xlabel(r'third-layer density $\gamma$'); a.set_ylabel('probability'); a.legend(fontsize=7)
a.text(0.02, 0.93, '(a)', transform=a.transAxes)
gs = np.logspace(-6, -1, 60)
for u, c in (('1', '#d95f02'), ('10', '#7570b3'), ('101', '#e7298a')):
    b.plot(gs, [1 - s.prefix_probability({int(u, 2)}, len(u), s.beta_of(u), g, Kmax=45) for g in gs], color=c, label=rf'$u={u}$')
    b.plot(gs, [min(1, s.failure_bound(len(u), g)) for g in gs], color=c, ls='--', lw=0.7)
b.set_xscale('log'); b.set_yscale('log'); b.set_ylim(1e-6, 2); b.set_xlabel(r'third-layer density $\gamma$')
b.set_ylabel('failure probability'); b.legend(fontsize=7, loc='lower right'); b.text(0.02, 0.93, '(b)', transform=b.transAxes)
fig.tight_layout(pad=0.3); fig.savefig('fig2.pdf'); plt.close(fig)

# ---- numbers
m1, mx = s.Machine(s.TM2_1BIT), s.Machine(s.TM2_XOR)
i1, ix = m1.isometry_check(), mx.isometry_check()
c1, cx = m1.closure(), mx.closure()
N.update(dimRawOne=f"{i1['local_dim']:,}", dimRawXor=f"{ix['local_dim']:,}", dimClosedOne=f"{c1[2]:,}", dimClosedXor=f"{cx[2]:,}",
         nCellsOne=f"{i1['n_cells']:,}", nRewrite=f"{i1['n_rewrite_rules']:,}", nSwap=f"{i1['n_swap_rules']:,}",
         nStatesDecoder=str(len(s.TM1_STATES)), nRows=str(len(s.tm1_table())), nStatesOne=str(i1['n_states']))
ctx = m1.closed_dimension()[0]; assert ctx == mx.closed_dimension()[0]
closed = lambda nq2, nt: 2 * (57 + nq2) + ctx * nt + 32
assert closed(2, 6) == c1[2] and closed(4, 12) == cx[2]
N.update(nContexts=str(ctx), dimSMdoubled=str(2 * (24 + 50) + 1 + 44))
per_t = 8 * 2 * 3 * 2 * 2 * 2 * 4                                         # M-cell states per tape symbol
assert i1['n_cells'] == 6 * per_t + 50 + 2 and i1['local_dim'] == 2 * 59 + 1 + i1['n_cells']
N.update(perT=f"{per_t:,}")
d = R['1bit_u1_alpha0.1_gamma0.01']; e = R['1bit_u0_alpha0.1_gamma0.01']
N.update(haltLimit=f"{d['A_mean'][-1]:.3f}", haltLimitStd=f"{d['A_std'][-1]:.3f}", haltLsix=f"{d['A_mean'][d['Ls'].index(10**6)]:.3f}",
         haltLseven=f"{d['A_mean'][d['Ls'].index(10**7)]:.3f}", ThMedian=f"{d['T_h_median']:.1e}".replace('e+0', r'\times 10^'),
         nohaltA=f"{R['1bit_u0_alpha0.1_gamma0.1']['A_mean'][-1]:.3f}", nohaltB=f"{R['1bit_u0_alpha0.1_gamma0.03']['A_mean'][-1]:.3f}",
         nohaltC=f"{e['A_mean'][-1]:.3f}", exactOkOne=f"{s.halt_probability_1bit(2/3, 0.01):.3f}", exactBadZero=f"{s.halt_probability_1bit(1/6, 0.01):.4f}",
         obsOkOne=f"{d['halt_fraction']:.3f}",
         xorA=f"{R['xor_u01_alpha0.3_gamma0.004']['A_mean'][-1]:.2f}", xorAstd=f"{R['xor_u01_alpha0.3_gamma0.004']['A_std'][-1]:.2f}",
         xorB=f"{R['xor_u10_alpha0.3_gamma0.004']['A_mean'][-1]:.2f}", xorBstd=f"{R['xor_u10_alpha0.3_gamma0.004']['A_std'][-1]:.2f}",
         nBranch=str(d['seeds'] * d['samples_per_seed']), nBranchXor=str(R['xor_u01_alpha0.3_gamma0.004']['seeds'] * R['xor_u01_alpha0.3_gamma0.004']['samples_per_seed']))
assert R['xor_u00_alpha0.3_gamma0.004']['halt_fraction'] == 0 and R['xor_u11_alpha0.3_gamma0.004']['halt_fraction'] == 0
for ens, tag in (('full', 'Full'), ('reach', 'Reach')):
    v = [F[f'{ens}_L{L}'] for L in (8, 16, 32, 64)]
    N.update({f'frag{tag}MeanLo': f"{min(x['mean'][0] for x in v):.1f}", f'frag{tag}MeanHi': f"{max(x['mean'][0] for x in v):.1f}"})
    if ens == 'full':
        N.update(fragFullLeFour=f"{100 * min(x['le4'][0] for x in v):.0f}", fragFullMax=f"{max(x['max_all_samples'] for x in v):,}",
                 fragFullBtwLo=f"{v[0]['between_n'][0]:.3f}", fragFullBtwHi=f"{v[-1]['between_n'][0]:.3f}")
    assert all(x['median'][0] == 2 and x['capped'][0] == 0 for x in v)
    assert max(x['max_all_samples'] for x in v) < 1000
v = [F[f'clean_L{L}'] for L in (8, 16, 32, 64)]                           # cells restricted to A-cells and untouched M-cells
assert all(0.49 < x['le4'][0] < 0.51 and x['capped'][0] == 0 for x in v)
N.update(fragCleanLeFour=f"{100 * np.mean([x['le4'][0] for x in v]):.0f}", fragCleanMeanLo=f"{v[0]['mean'][0]:.0f}",
         fragCleanMeanHi=f"{v[-1]['mean'][0]:,.0f}")
N['fragSamples'] = f"{4 * 5 * 4000:,}"                                    # sizes x seeds x samples of run_fragments
mu = s.Machine(s.TM2_MORITA); iu = mu.isometry_check(); cu = mu.closure()
tu_all = (iu['n_cells'] - 52) // per_t; tu_reach = len({c[s.T] for c in cu[1] if c[0] == 'M'})
assert iu['local_dim'] == 2 * (57 + 29) + 1 + per_t * tu_all + 52 and cu[2] == closed(29, tu_reach)
ta, tb = s.tm1_table(), s.tm1_table(True)
N.update(uniStates=str(iu['n_states']), uniCells=f"{iu['n_cells']:,}", uniRewrite=f"{iu['n_rewrite_rules']:,}", uniSwap=f"{iu['n_swap_rules']:,}",
         dimAllUni=f"{iu['local_dim']:,}", dimClosedUni=f"{cu[2]:,}", uniTAll=str(tu_all), uniTReach=str(tu_reach),
         nRowsPairs=str(len(tb)), nRowsDiff=str(len([r for r in tb if r not in ta])), nRowsOut=str(len([r for r in ta if r not in tb])), nQuint=str(len(s.URTM_RULES)))
open('numbers.tex', 'w').write(''.join(f"\\newcommand{{\\{k}}}{{{v.replace(',', '{,}')}}}\n" for k, v in N.items()))

# ---- Table: the decoder, row by row, straight from tm1_table()
def st(q):
    if q is None: return r'$q^{(2)}_0$'
    return r'\textsf{%s}' % q[0] + ('$_{%s}$' % ','.join(str(x) for x in q[1:]) if len(q) > 1 else '')
def val(v):
    if v is None: return r'\varnothing'
    if v == 'digit': return r'\{0,1\}'
    if isinstance(v, tuple) and v[0] == 'not': return r'\neq ' + val(v[1])
    if isinstance(v, tuple): return r'\{' + ','.join(val(x) for x in v) + r'\}'
    if v in ('b', 'y', 'n', 's', 'd0', 'd1'): return {'b': r'\mathrm{b}', 'y': r'\mathrm{y}', 'n': r'\mathrm{n}', 's': '{*}', 'd0': r'\delta_0', 'd1': r'\delta_1'}[v]
    return {'_': r'\sqcup', 'yp': "y'", 'B': r'\mathrm{B}', 'X': r'\mathrm{X}', 'Y': r'\mathrm{Y}', 'E0': r'\mathrm{E}_0', 'E1': r'\mathrm{E}_1'}.get(v, str(v))
nm = dict(t='t', c='c', n='n', fr='f', p='p', o='o', b2='b_2', b3='b_3', j='j', ts=r'\sigma', w='w')
def spec(d):
    return '$' + ',\\,'.join(f"{nm[k]}{'' if isinstance(v, tuple) and v[0] == 'not' else '='}{val(v)}" for k, v in d.items()) + '$' if d else '--'
rows = [f"{st(q)} & {'$\\Box$' if kind == 'O' else 'M'} & {spec(rd)} & {st(q2)} & {spec(wr)} \\\\" for q, kind, rd, q2, wr in s.tm1_table()]
k = -(-len(rows) // 2)
head = r"\begin{tabular}[t]{@{}lclll@{}}\toprule state & cell & read & new state & write \\ \midrule" + '\n'
open('table_tm1.tex', 'w').write(head + '\n'.join(rows[:k]) + '\n\\bottomrule\\end{tabular}\\qquad\n'
                                 + head + '\n'.join(rows[k:]) + '\n\\bottomrule\\end{tabular}\n')
fmt = lambda r: f"{st(r[0])} & {'$\\Box$' if r[1] == 'O' else 'M'} & {spec(r[2])} & {st(r[3])} & {spec(r[4])} \\\\"
open('table_tm1_pairs.tex', 'w').write(head.replace('[t]', '') + '\n'.join(fmt(r) for r in tb if r not in ta) + '\n\\bottomrule\\end{tabular}\n')
print(len(rows), 'table rows;', len(N), 'macros'); print(N)
