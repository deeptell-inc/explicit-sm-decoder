r"""Shiraishi-Matsumoto construction, following the Supplementary Note of Nat. Commun. 12, 5084 (2021)
(= arXiv:2012.13889 / 2012.13890), Secs. 7-10.

WHAT THE SUPPLEMENT FIXES (implemented literally here)
  * generalized machine M_G: control states Q_m x Q_u (Q_m = {m0, m1}) plus r; the control sits in the
    line of cells and reads the cell on its right; sub-step m0 = rewrite, m1 = move (Q+ right, Q- left);
  * first step: (m0,q0) turns the cell on its right into the end marker (box on an M-cell, box' on an A-cell);
  * TM1/TM2 pass A-cells transparently, stop when they read the end marker in a Q+ state;
  * TM3 (state r): A-cell a1 -> a2 and move right; M-cell: move right; A-cell a2: stop        (Sec. 7.6);
  * cells: M-cell = first layer x Gamma_A x two input bits (2nd, 3rd layer); A-cell = (s1, a_k, psi0);
  * H = sum_i (U_i + U_i^dagger), U_i = the two-site partial isometries of the rules          (S.37)-(S.40);
  * initial state |e0> (x) (V|e1>)^(L-1): every cell is an A-cell with prob. 1-alpha, else an M-cell whose
    2nd/3rd-layer bits are 1 with prob. beta / gamma                                           (S.56)-(S.57).

WHAT THE SUPPLEMENT DOES NOT FIX (my own choices, flagged "OURS")
  * TM1 has no transition table in the paper (Sec. 10.5: "we do not evaluate ... for TM1").  OURS: a
    reversible decoder with 56 states.  It scans M-cells until the count C of scanned cells is a power of
    two 2^K AND a 3rd-layer 1 has been seen, counting the 2nd-layer ones N in binary; then it copies the
    top n' digits of N/2^K (truncated) to the TM2 tape.  n' = 0 (K=0), else max(1, ceil((K-1)/4)).
    The paper's rule is n' = ceil(log2(m')/4) digits of N1/m' with m' = position of the first 3rd-layer 1.
  * TM2 is "an arbitrary URTM" (Morita's 24-state machine is cited, not listed).  Here TM2 is any table
    {(state, symbol): (state', symbol') | 'HALT'} with unique-direction states; two small ones are given.
  * the hand-off q_f -> r is one sentence in the paper.  OURS: a halting pair (q, s) is the two-site rule
    [(m0,q), cell(s)] -> [cell(h_{q,s}), r], and TM3 also stops at an h-cell.  (A one-site |r><q_f| would
    give [M-cell, r] two predecessors, so U would not be a partial isometry.)
  * the paper puts q0 in Q+, so its swap term U^{1+} as written also maps [(m1,q0), cell] -> [cell, (m0,q0)]
    and the initial configuration x_1 would have a predecessor, against (S.42).  OURS: no swap rule for q0.
  * an all-ones sample (N = 2^K) overflows the K digits and decodes as 0...0.
  * the code u -> beta: the paper takes "binary expansion of beta equals u", recovered by rounding the
    frequency to the nearest n'-digit number.  This decoder truncates (no reversible addition), so beta is
    placed inside the digit interval: beta = 0.u0101..., i.e. (int(u) + 1/3) / 2^len(u), and TM2 must read
    a self-delimiting prefix.

usage:  python smdecoder.py check
        python smdecoder.py run        -> results/lemma.json      (about 40 min)
        python smdecoder.py fragments  -> results/fragments.json  (about 4 min)
"""
import itertools, json, os, re, sys
import numpy as np

# ---------------------------------------------------------------- cells
# M-cell : ('M', t, c, n, fr, p, o, a, b2, b3)   first layer = tracks (t, c, n, fr, p, o)
#          t  TM2 tape symbol ('B' blank)      c  counter C / budget marks      n  bit of counter N
#          fr frontier (None,'X','Y')          p  first 3rd-layer-1 cell        o  first cell after the origin
#          a  Gamma_A part (1 or 2, inert on M-cells)       b2, b3  2nd / 3rd layer bits
# A-cell : ('A', a)
# origin : ('O', j, a, lay)   end marker; lay = (b2, b3) if it was an M-cell (box), None if an A-cell (box')
T, C, N, FR, P, O_, A_, B2, B3 = range(1, 10)
C_SYMS = ('_', '0', '1', 'E0', 'E1', 'x', 'y', 'yp')
FRESH = ('B', '_', 0, None, 0, 0)


def rep(x, **kw):
    x = list(x)
    for k, v in kw.items():
        x[{'t': T, 'c': C, 'n': N, 'fr': FR, 'p': P, 'o': O_}[k]] = v
    return tuple(x)


# t-track in "pairs" mode: a tape symbol of TM2 plus a marker w (0 none, 1 = cell being filled, 2/3 = leftover
# half digit 0/1 discarded).  Canonical blank 'B' = ('b', 0); every other value is ('t', sym, w).
CODE = {(0, 1): 'b', (0, 0): 's', (1, 0): 'y', (1, 1): 'n'}      # two decoded digits -> one symbol; padding 01 = blank


def tsym(t):
    return ('b', 0) if t == 'B' else (t[1], t[2]) if isinstance(t, tuple) and t[0] == 't' else None


def mk(sym, w):
    return 'B' if (sym, w) == ('b', 0) else ('t', sym, w)


# ---------------------------------------------------------------- TM1 (OURS): reversible decoder
DIR = dict(q0=1, I0=1, Lo=-1, Nup=1, Ln=-1, Cup=1, Pk=1, Lc1=-1, Lc=-1, Rf=1, R2=1, Ex1=-1, Ex=-1,
           F=1, Ap=1, Bk=-1, S=-1, W=1, Y1=1, Z=-1, X1=-1)
TM1_STATES = ([('I0',), ('Ex1',), ('Ex',), ('Ap',), ('Bk',), ('Y1',), ('Z',), ('X1',)]
              + [(k, t, b) for k in ('Lo', 'Cup', 'Lc1', 'Lc', 'Rf') for t in 'XY' for b in (0, 1)]
              + [(k, t) for k in ('Nup', 'Ln', 'R2') for t in 'XY']
              + [('Pk', e, t, b) for e in (0, 1) for t in 'XY' for b in (0, 1)]
              + [('F', i) for i in (1, 2)] + [('W', b) for b in (0, 1)]
              + [('S', j, b) for j in ('S', 3, 2, 1, 0) for b in (0, 1)])
S_CODE = {'S': 1, 3: 2, 2: 3, 1: 4, 0: 0}


def tm1(q, x, start2, pairs=False):
    """(state, cell read) -> (state', cell') or None.  Phase 1: count; phase 2: copy digits; then start TM2.
    pairs=False: digits are written one per cell.  pairs=True: two digits are combined into one symbol of a
    4-symbol tape alphabet (CODE), with the cell being filled marked on the t-track."""
    k, M, Og = q[0], x[0] == 'M', x[0] == 'O'
    # --- phase 1: frontier moves one M-cell per round; C += 1, N += b2; exit when seen-a-1 and C = 2^K
    if k in ('I0', 'R2'):
        if not (M and x[FR] is None and x[P] == 0 and x[O_] == 0): return None
        seen = k == 'R2' and q[1] == 'Y'
        t = 'Y' if (seen or x[B3]) else 'X'
        y = rep(x, fr=t, p=int(x[B3] and not seen), o=int(k == 'I0'))
        if pairs and k == 'I0':
            if x[T] != 'B': return None
            y = rep(y, t=mk('b', 1))                           # the first cell is the first to be filled
        return ('Lo', t, x[B2]), y
    if k == 'Lo':
        if M and x[FR] is None: return q, x
        if Og and x[1] == 0: return (('Nup', q[1]) if q[2] else ('Cup', q[1], 0)), x
    if k == 'Nup' and M:
        return (q, rep(x, n=0)) if x[N] else (('Ln', q[1]), rep(x, n=1))
    if k == 'Ln':
        if M and x[N] == 0: return q, x
        if Og and x[1] == 0: return ('Cup', q[1], 1), x
    if k == 'Cup' and M:
        if x[C] == '1': return q, rep(x, c='0')
        if x[C] in ('0', '_'): return ('Pk', int(x[C] == '_'), q[1], q[2]), rep(x, c='1')
    if k == 'Pk' and M:
        e, t, b = q[1:]
        if e == 0 and x[C] in ('0', '1'): return ('Lc1', t, b), x
        if e == 1 and x[C] == '_':
            return (('Lc1', t, b), x) if t == 'X' else (('Ex1',), rep(x, c='E%d' % b))
    if k == 'Lc1' and M and x[C] == '1': return ('Lc',) + q[1:], x
    if k == 'Lc':
        if M and x[C] == '0': return q, x
        if Og and x[1] == 0: return ('Rf',) + q[1:], x
    if k == 'Rf' and M:
        if x[FR] is None: return q, x
        if x[FR] == q[1] and x[B2] == q[2]: return ('R2', q[1]), rep(x, fr=None)
    if k == 'Ex1' and M and x[C] == '1': return ('Ex',), x
    if k == 'Ex':
        if M and x[C] == '0': return q, x
        if Og and x[1] == 0: return ('F', 1), x
    # --- phase 2: one digit per round, source = c-track cell just below the y-region, 4 zeros of budget
    if k == 'F' and M and x[O_] == 1 and (not pairs or tsym(x[T]) is not None):
        first = (tsym(x[T]) == ('b', 1)) if pairs else (x[T] == 'B')
        if first == (q[1] == 1): return (('Ap',) if x[C] == '0' else ('X1',)), x
    if k == 'Ap' and M:
        if x[C] in ('0', 'x') and x[O_] == 0: return q, x
        if x[C] in ('y', 'yp', '1'): return ('Bk',), x
    if k == 'Bk' and M and x[C] in ('0', 'x'):
        return ('S', 'S', x[N]), rep(x, c='yp' if x[C] == '0' else 'y')
    if k == 'S':
        j, b = q[1:]
        if Og and x[1] == 0: return ('W', b), ('O', S_CODE[j]) + x[2:]
        if M and j == 'S' and x[C] == 'x': return q, x
        if M and j == 0 and x[C] == '0': return q, x
        if M and j != 0 and x[C] == '0': return ('S', 3 if j == 'S' else j - 1, b), rep(x, c='x')
    if k == 'W' and M and pairs:
        sw = tsym(x[T])
        if sw is None: return None
        if sw[1] == 0: return q, x
        if sw == ('b', 1): return ('Z',), rep(x, t=mk('d%d' % q[1], 1))                       # first digit of a pair
        if sw[1] == 1 and sw[0] in ('d0', 'd1'): return ('Y1',), rep(x, t=mk(CODE[(int(sw[0][1]), q[1])], 0))
        return None
    if k == 'W' and M:
        return (q, x) if x[T] in ('0', '1') else ((('Y1',), rep(x, t=str(q[1]))) if x[T] == 'B' else None)
    if k == 'Y1' and M and pairs: return (('Z',), rep(x, t=mk('b', 1))) if x[T] == 'B' else None
    if k == 'Y1' and M and x[T] == 'B': return ('Z',), x
    if k == 'Z':
        if M and (tsym(x[T]) is not None and tsym(x[T])[1] == 0 if pairs else x[T] in ('0', '1')): return q, x
        if Og: return ('F', 2), x
    if k == 'X1' and Og: return start2, x
    return None


# ---- the same decoder as an explicit table (printed in the paper; check() proves table == tm1)
def tm1_table(pairs=False):
    """rows (state, kind, read, state', write).  read/write: {track: value}; a tuple is a set of allowed
    values, ('not', v) excludes v, 'digit' means t in {0,1}; tracks not listed are arbitrary / unchanged.
    For origin cells the only track is j (the variant).  state' None = the start state of TM2.
    pairs=True gives the variant that writes one 4-ary symbol per two digits; there the t-track is addressed
    through its two components ts (symbol) and w (marker), see tsym()/mk()."""
    R, XY, B = [], 'XY', (0, 1)
    for k, seen in ((('I0',), 0), (('R2', 'X'), 0), (('R2', 'Y'), 1)):
        for b2 in B:
            for b3 in B:
                t = 'Y' if (seen or b3) else 'X'
                first = pairs and k == ('I0',)
                R.append((k, 'M', dict(fr=None, p=0, o=0, b2=b2, b3=b3, **(dict(t='B') if first else {})), ('Lo', t, b2),
                          dict(fr=t, p=int(b3 and not seen), o=int(k == ('I0',)), **(dict(w=1) if first else {}))))
    for t in XY:
        R += [(('Nup', t), 'M', dict(n=1), ('Nup', t), dict(n=0)), (('Nup', t), 'M', dict(n=0), ('Ln', t), dict(n=1)),
              (('Ln', t), 'M', dict(n=0), ('Ln', t), {}), (('Ln', t), 'O', dict(j=0), ('Cup', t, 1), {})]
        for b in B:
            R += [(('Lo', t, b), 'M', dict(fr=None), ('Lo', t, b), {}),
                  (('Lo', t, b), 'O', dict(j=0), ('Nup', t) if b else ('Cup', t, 0), {}),
                  (('Cup', t, b), 'M', dict(c='1'), ('Cup', t, b), dict(c='0')),
                  (('Cup', t, b), 'M', dict(c='0'), ('Pk', 0, t, b), dict(c='1')),
                  (('Cup', t, b), 'M', dict(c='_'), ('Pk', 1, t, b), dict(c='1')),
                  (('Pk', 0, t, b), 'M', dict(c=('0', '1')), ('Lc1', t, b), {}),
                  (('Pk', 1, t, b), 'M', dict(c='_'), ('Lc1', t, b) if t == 'X' else ('Ex1',), {} if t == 'X' else dict(c='E%d' % b)),
                  (('Lc1', t, b), 'M', dict(c='1'), ('Lc', t, b), {}),
                  (('Lc', t, b), 'M', dict(c='0'), ('Lc', t, b), {}), (('Lc', t, b), 'O', dict(j=0), ('Rf', t, b), {}),
                  (('Rf', t, b), 'M', dict(fr=None), ('Rf', t, b), {}),
                  (('Rf', t, b), 'M', dict(fr=t, b2=b), ('R2', t), dict(fr=None))]
    R += [(('Ex1',), 'M', dict(c='1'), ('Ex',), {}), (('Ex',), 'M', dict(c='0'), ('Ex',), {}), (('Ex',), 'O', dict(j=0), ('F', 1), {})]
    conds = ([(1, dict(ts='b', w=1)), (2, dict(w=('not', 1))), (2, dict(w=1, ts=('not', 'b')))] if pairs
             else [(1, dict(t='B')), (2, dict(t=('not', 'B')))])
    for i, tc in conds:
        R += [(('F', i), 'M', dict(o=1, c='0', **tc), ('Ap',), {}), (('F', i), 'M', dict(o=1, c=('not', '0'), **tc), ('X1',), {})]
    R += [(('Ap',), 'M', dict(c=('0', 'x'), o=0), ('Ap',), {}), (('Ap',), 'M', dict(c=('y', 'yp', '1')), ('Bk',), {})]
    for b in B:
        R += [(('Bk',), 'M', dict(c='0', n=b), ('S', 'S', b), dict(c='yp')), (('Bk',), 'M', dict(c='x', n=b), ('S', 'S', b), dict(c='y')),
              (('S', 'S', b), 'M', dict(c='x'), ('S', 'S', b), {}), (('S', 0, b), 'M', dict(c='0'), ('S', 0, b), {}),
              ]
        R += ([(('W', b), 'M', dict(w=0), ('W', b), {}), (('W', b), 'M', dict(w=1, ts='b'), ('Z',), dict(ts='d%d' % b))]
              + [(('W', b), 'M', dict(w=1, ts='d%d' % x), ('Y1',), dict(ts=CODE[(x, b)], w=0)) for x in (0, 1)] if pairs else
              [(('W', b), 'M', dict(t='digit'), ('W', b), {}), (('W', b), 'M', dict(t='B'), ('Y1',), dict(t=str(b)))])
        for j in ('S', 3, 2, 1, 0):
            R.append((('S', j, b), 'O', dict(j=0), ('W', b), dict(j=S_CODE[j])))
            if j != 0: R.append((('S', j, b), 'M', dict(c='0'), ('S', 3 if j == 'S' else j - 1, b), dict(c='x')))
    R += ([(('Y1',), 'M', dict(t='B'), ('Z',), dict(w=1)), (('Z',), 'M', dict(w=0), ('Z',), {})] if pairs else
          [(('Y1',), 'M', dict(t='B'), ('Z',), {}), (('Z',), 'M', dict(t='digit'), ('Z',), {})])
    R += [(('Z',), 'O', {}, ('F', 2), {}), (('X1',), 'O', {}, None, {})]
    return R


_IDX = dict(t=T, c=C, n=N, fr=FR, p=P, o=O_, b2=B2, b3=B3, j=1)


def table_apply(rows, q, x, start2):
    """interpret the table; returns (result, number of matching rows).  rows may be a list or the index
    {(state, kind): rows} built by table_index()."""
    cand = rows.get((q, x[0]), ()) if isinstance(rows, dict) else [r for r in rows if r[0] == q and r[1] == x[0]]
    hit = []
    for q1, kind, read, q2, write in cand:
        ok, sw = True, None
        for f, v in read.items():
            if f in ('ts', 'w'):
                sw = tsym(x[T])
                if sw is None: ok = False; break
                a = sw[0] if f == 'ts' else sw[1]
            else: a = x[_IDX[f]]
            ok &= (a in ('0', '1')) if v == 'digit' else (a != v[1]) if isinstance(v, tuple) and v[0] == 'not' else (a in v) if isinstance(v, tuple) else (a == v)
        if ok:
            y = list(x)
            if 'ts' in write or 'w' in write:
                sy, w = tsym(x[T]); y[T] = mk(write.get('ts', sy), write.get('w', w))
            for f, v in write.items():
                if f not in ('ts', 'w'): y[_IDX[f]] = v
            hit.append((start2 if q2 is None else q2, tuple(y)))
    return (hit[0] if hit else None), len(hit)


def table_index(rows):
    d = {}
    for r in rows: d.setdefault((r[0], r[1]), []).append(r)
    return d


# ---------------------------------------------------------------- TM2 examples (any reversible table works)
# rules: (state, t) -> (state', t') or 'HALT';  sink = states known never to halt (pure pass loops)
TM2_1BIT = dict(start=('T0',), dirs={'T0': 1, 'Trun': 1}, sink={'Trun'},        # halts iff first digit is 1
                rules={(('T0',), '1'): 'HALT', (('T0',), '0'): (('Trun',), 'z0'), (('T0',), 'B'): (('Trun',), 'zB'),
                       **{(('Trun',), s): (('Trun',), s) for s in 'B01'}})
TM2_XOR = dict(start=('T0',), dirs={'T0': 1, 'T1': 1, 'Trun': 1}, sink={'Trun'},  # halts iff first two digits differ
               rules={(('T0',), '0'): (('T1', 0), 'z0'), (('T0',), '1'): (('T1', 1), 'z1'), (('T0',), 'B'): (('Trun',), 'zB'),
                      (('T1', 0), '1'): 'HALT', (('T1', 1), '0'): 'HALT',
                      (('T1', 0), '0'): (('Trun',), 'w0'), (('T1', 1), '1'): (('Trun',), 'w1'),
                      (('T1', 0), 'B'): (('Trun',), 'wB0'), (('T1', 1), 'B'): (('Trun',), 'wB1'),
                      **{(('Trun',), s): (('Trun',), s) for s in 'B01'}})


# ---- the 24-state, 4-symbol universal reversible Turing machine of Morita (Fundam. Inform. 138, 17 (2015);
# Theory of Reversible Computing, Table 7.5).  Its 84 quintuples (82 rules + 2 halting rules) and the four test
# runs recorded with them are read from Morita's description file urtm24-4.txt, which is not redistributed
# with this code: scripts/fetch_morita_table.py extracts it from the PDF of K. Morita, "Constructing small
# universal reversible Turing machines" (Hiroshima University Institutional Repository, record 2000034) after
# checking the SHA-256 of the PDF.  Symbols: b y n s (s = *).  The machine simulates cyclic tag systems with
# halting condition (CTSH); check_universal() compares it with ctsh_run.
URTM_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'urtm24-4.txt')


def load_urtm(path=URTM_FILE):
    """(quintuples, test runs) from Morita's description file; ({}, []) if the file has not been fetched.
    A test run is (initial tape, head position, number of steps, outcome), with (None, None) for 'does not halt'."""
    if not os.path.exists(path): return {}, []
    src = open(path, newline='').read().replace('\r', '')
    def nm(q):
        q = q.rstrip('_')
        for a, b in (('case_y_', 'cy'), ('case_n_', 'cn'), ('copy_start', 'cs'), ('copy_y_', 'cpy'), ('copy_n_', 'cpn'),
                     ('copy_end_', 'ce'), ('cycle_end', 'cyc')):
            if q.startswith(a): return b + q[len(a):]
        return {'begin': 'begin', 'halt': 'HALT', 'null': 'NULL'}[q]
    sy = lambda a: 's' if a == '*' else a
    rules = {(nm(p), sy(a)): (sy(w), {'-': 'L', '+': 'R', '0': 'Z'}[d], nm(q))
             for p, a, w, d, q in re.findall(r'^\s*\[(\w+),([\w*]),([\w*]),([-+0]),(\w+)\]\.', src, flags=re.M)}
    runs = []
    for h, tape, note in re.findall(r'initial_conf\(\[begin_,(\d+),\[([^\]]*)\]\]\)\.\s*\n%% *(.*)', src):
        m = re.match(r'(\d+) (\w+)', note)                       # "467 yny", "293 null" or "It does not halt"
        runs.append((' '.join(sy(x) for x in tape.split(',')), int(h), int(m[1]) if m else None,
                     ('NULL' if m[2] == 'null' else 'HALT') if m else None))
    return rules, runs


def require_urtm():
    if not URTM_RULES:
        raise SystemExit(f"{URTM_FILE} not found: run  python scripts/fetch_morita_table.py  first (see README)")


URTM_RULES, MORITA_TEST_RUNS = load_urtm()
URTM_DIR = {q: (1 if d == 'R' else -1) for (_, _), (_, d, q) in URTM_RULES.items() if d != 'Z'}


def ctsh_run(C, v, fuel=10 ** 4):
    """cyclic tag system with halting condition, C = [w_1..w_{k-1}] over 'Y','N' (Morita, Def. 7.5).
    Returns 'HALT' ((Y v, 0) reached), 'NULL' (empty string) or None (fuel exhausted)."""
    m, k = 0, len(C) + 1
    for _ in range(fuel):
        if not v: return 'NULL'
        if v[0] == 'Y':
            if m == 0: return 'HALT'
            v = v[1:] + C[m - 1]
        else: v = v[1:]
        m = (m + 1) % k
    return None


def urtm_tape(C, v):
    """initial tape of the machine for (C, v): b w_{k-1}^R * ... w_1^R * b b v, head on the first symbol of v."""
    t = ['b']
    for w in reversed(C): t += [c.lower() for c in w[::-1]] + ['s']
    return t + ['b', 'b'] + [c.lower() for c in v]


def urtm_standalone(C, v, fuel=10 ** 6):
    """the quintuple machine on its own two-way tape; returns the pseudo-state reached or None."""
    t = urtm_tape(C, v); h, q = len(t) - len(v), 'begin'
    for _ in range(fuel):
        if h == len(t): t.append('b')
        assert h >= 0                                           # never moves left of the leading b
        r = URTM_RULES.get((q, t[h]))
        if r is None: return ('stuck', q, t[h])
        t[h] = r[0]
        if r[1] == 'Z': return r[2]
        q, h = r[2], h + (1 if r[1] == 'R' else -1)
    return None


def _tm2_morita(q, x):
    """TM2 = a five-state prelude followed by Morita's machine, acting on the t-track in pairs mode.
    Prelude: Pw walks to the marked cell and discards a leftover half digit, Pl returns to the origin,
    P1-P3 walk over the program to the two blanks that precede the string and start the machine there."""
    if x[0] == 'O':
        return (('P1',), x) if q == ('Pl',) else None
    sw = tsym(x[T])
    if sw is None: return None
    sym, w = sw; k = q[0]
    if k == 'Pw':
        if w == 0: return q, x
        if w == 1 and sym == 'b': return ('Pl',), x
        if w == 1 and sym in ('d0', 'd1'): return ('Pl',), rep(x, t=mk('b', 2 + int(sym[1])))
    if k == 'Pl' and w == 0: return q, x
    if k == 'P1' and x[O_] == 1 and sym == 'b': return ('P2',), x
    if k == 'P2' and x[O_] == 0:
        if sym in ('y', 'n', 's'): return q, x
        if sym == 'b': return ('P3',), x
    if k == 'P3' and x[O_] == 0 and sym == 'b': return ('U', 'begin'), x
    if k == 'U' and (q[1], sym) in URTM_RULES:
        wr, d, q2 = URTM_RULES[(q[1], sym)]
        return None if d == 'Z' else (('U', q2), rep(x, t=mk(wr, w)))
    return None


TM2_MORITA = dict(start=('Pw',), pairs=True, fn=_tm2_morita, sink=set(),
                  dirs={'Pw': 1, 'Pl': -1, 'P1': 1, 'P2': 1, 'P3': 1, 'U': None},
                  states=[('Pw',), ('Pl',), ('P1',), ('P2',), ('P3',)] + [('U', q) for q in sorted({p for p, _ in URTM_RULES})],
                  tsyms=['B'] + [('t', sy, w) for sy in ('b', 'y', 'n', 's', 'd0', 'd1') for w in range(4) if (sy, w) != ('b', 0)],
                  halts=lambda q, t: q[0] == 'U' and tsym(t) is not None and URTM_RULES.get((q[1], tsym(t)[0]), ('', ''))[1] == 'Z')


# ---------------------------------------------------------------- M_G (Secs. 7.3-7.6)
class Machine:
    def __init__(self, tm2):
        if tm2 is TM2_MORITA: require_urtm()
        self.tm2, self.cache, self.pairs = tm2, {}, tm2.get('pairs', False)
        self.dir = {**DIR, **tm2['dirs']}
        self.halt = {k for k, v in tm2.get('rules', {}).items() if v == 'HALT'}

    def is_halt(self, q, t):
        return self.tm2['halts'](q, t) if 'halts' in self.tm2 else (q, t) in self.halt

    def direction(self, q):
        return URTM_DIR[q[1]] if q[0] == 'U' else self.dir[q[0]]

    def delta(self, q, x):
        """generalized transition for control (m0, q) reading cell x (not a halting pair)."""
        key = (q, x)
        if key not in self.cache: self.cache[key] = self._delta(q, x)
        return self.cache[key]

    def _delta(self, q, x):
        if True:
            if q == ('q0',):                                    # first step: end marker (Sec. 7.4)
                r = ((('I0',), ('O', 0, x[1], None)) if x[0] == 'A' else
                     (('I0',), ('O', 0, x[A_], (x[B2], x[B3]))) if x[0] == 'M' and x[1:7] == FRESH else None)
            elif x[0] == 'A':                                   # A-cells are transparent (Sec. 7.5)
                r = (q, x)
            elif q[0] in DIR:
                r = tm1(q, x, self.tm2['start'], self.pairs)
            elif 'fn' in self.tm2:
                r = self.tm2['fn'](q, x)
            else:                                               # TM2 acts on the t-track only
                v = self.tm2['rules'].get((q, x[T] if x[0] == 'M' else 'box'))
                r = None if v is None or v == 'HALT' else (v[0], rep(x, t=v[1]) if x[0] == 'M' else x)
            return r

    def step(self, ctrl, cells, k):
        """one application of U.  The control sits just left of cells[k].  Returns (ctrl', k') (k' not
        wrapped) or None if the configuration has no successor.  Mutates cells."""
        if ctrl == 'r':                                          # TM3 (Sec. 7.6)
            x = cells[k]
            if x[0] == 'A':
                if x[1] == 2: return None
                cells[k] = ('A', 2)
            elif x[0] == 'M' and x[T][0] == 'h': return None
            return 'r', k + 1
        m, q = ctrl
        if m == 1: return None if q == ('q0',) else ((0, q), k + self.direction(q))   # no swap rule for q0 (OURS)
        x = cells[k]
        if x[0] == 'M' and self.is_halt(q, x[T]):                # hand-off to TM3 (OURS)
            cells[k] = rep(x, t=('h', q, x[T])); return 'r', k + 1
        r = self.delta(q, x)
        if r is None: return None
        cells[k] = r[1]; return (1, r[0]), k

    # ---- exhaustive check that U is a partial isometry on the whole one-control space
    def all_cells(self):
        if 'tsyms' in self.tm2:
            ts = self.tm2['tsyms'] + [('h', q, t) for q in self.tm2['states'] for t in self.tm2['tsyms'] if self.is_halt(q, t)]
        else:
            ts = sorted({'B', '0', '1'} | {v[1] for v in self.tm2['rules'].values() if v != 'HALT'}) + [('h',) + k for k in self.halt]
        ms = [('M', t, c, n, fr, p, o, a, b2, b3) for t in ts for c in C_SYMS for n in (0, 1) for fr in (None, 'X', 'Y')
              for p in (0, 1) for o in (0, 1) for a in (1, 2) for b2 in (0, 1) for b3 in (0, 1)]
        os_ = [('O', j, a, lay) for j in range(5) for a in (1, 2) for lay in [None] + list(itertools.product((0, 1), repeat=2))]
        return ms + os_ + [('A', 1), ('A', 2)]

    def states(self):
        if 'states' in self.tm2: return [('q0',)] + TM1_STATES + self.tm2['states']
        return [('q0',)] + TM1_STATES + sorted({k[0] for k in self.tm2['rules']} | {v[0] for v in self.tm2['rules'].values() if v != 'HALT'})

    def isometry_check(self):
        """Predecessors are separated by the control state: (m1,q) <- rewrite rule only; (m0,q) <- the swap
        fixed by the direction class of q; r <- hand-off or TM3 pass, both leaving the control on the right.
        So U is a partial isometry iff the rewrite map and the (hand-off + TM3) map are injective."""
        cells, inv0, inv3, n_rules = self.all_cells(), {}, {}, 0
        for q in self.states():
            for x in cells:
                if x[0] == 'M' and self.is_halt(q, x[T]):
                    y = rep(x, t=('h', q, x[T])); assert y not in inv3; inv3[y] = ((0, q), x); n_rules += 1; continue
                r = self._delta(q, x)
                if r is not None:
                    assert r not in inv0, (q, x, r, inv0[r]); inv0[r] = (q, x); n_rules += 1
                    assert self.direction(r[0]) in (1, -1)       # every reachable state has a direction
        for x in cells:                                          # TM3
            y = ('A', 2) if x == ('A', 1) else None if (x == ('A', 2) or (x[0] == 'M' and x[T][0] == 'h')) else x
            if y is not None:
                assert y not in inv3; inv3[y] = ('r', x); n_rules += 1
        nq = len(self.states())
        swaps = sum(1 for q in self.states() if q != ('q0',)) * len(cells)
        return dict(n_states=nq, n_cells=len(cells), local_dim=2 * nq + 1 + len(cells), n_rewrite_rules=n_rules,
                    n_swap_rules=swaps, inv0=inv0, inv3=inv3)

    def closure(self):
        """control states and cell states that the rules can produce from the uniform initial state
        (cells: A a1 or untouched M with Gamma_A = a1).  Closed under all rules, so H restricted to these
        local states is a valid Hamiltonian that contains every legal orbit."""
        Q, Cs = {('q0',)}, {('A', 1)} | {('M',) + FRESH + (1, b2, b3) for b2 in (0, 1) for b3 in (0, 1)}
        halted = False
        while True:
            nq, nc = set(Q), set(Cs)
            for q in Q:
                for x in Cs:
                    if x[0] == 'M' and self.is_halt(q, x[T]):
                        nc.add(rep(x, t=('h', q, x[T]))); halted = True
                    else:
                        r = self.delta(q, x)
                        if r is not None: nq.add(r[0]); nc.add(r[1])
            if halted: nc.add(('A', 2))
            if (nq, nc) == (Q, Cs): break
            Q, Cs = nq, nc
        return sorted(Q, key=str), sorted(Cs, key=str), 2 * len(Q) - 1 + int(halted) + len(Cs)   # no (m1, q0)

    def closed_dimension(self):
        """rule-closed local dimension from the counts of TM2 alone.  The decoder never reads more of the
        t-track than blank / digit / other, and TM2 changes nothing else, so the reachable M-cell states are
        (reachable contexts of the other tracks) x (tape symbols of TM2 + halting labels).  Returns
        (contexts, formula value); check() asserts that the value equals closure() for both machines, and
        the same formula is an upper bound for any TM2 with the given numbers of states and symbols."""
        Q, Cs, d = self.closure()
        ctx = len({c[:1] + c[2:] for c in Cs if c[0] == 'M'}); n_o = sum(1 for c in Cs if c[0] == 'O')
        nq2 = len(self.states()) - 57
        nt = len({'B', '0', '1'} | {v[1] for v in self.tm2['rules'].values() if v != 'HALT'}) + len(self.halt)
        return ctx, 2 * (57 + nq2) + ctx * nt + n_o + 2

    def preds(self, ctrl, cells, k, inv0, inv3):
        """all predecessors of a configuration under U (list of (ctrl, cells, k)); used as an integration test."""
        n, out = len(cells), []
        if ctrl == 'r':
            y = cells[(k - 1) % n]
            if y in inv3:
                c2 = list(cells); c2[(k - 1) % n] = inv3[y][1]; out.append((inv3[y][0], c2, (k - 1) % n))
        elif ctrl[0] == 1:
            if (ctrl[1], cells[k]) in inv0:
                q, x = inv0[(ctrl[1], cells[k])]; c2 = list(cells); c2[k] = x; out.append(((0, q), c2, k))
        elif ctrl[1] != ('q0',):
            out.append(((1, ctrl[1]), list(cells), (k - self.direction(ctrl[1])) % n))
        return out


# ---------------------------------------------------------------- initial states and runs
def sample_cell(rng, alpha, beta, gamma):
    if rng.random() >= alpha: return ('A', 1)
    return ('M',) + FRESH + (1, int(rng.random() < beta), int(rng.random() < gamma))


def weights_average(f):
    """long-time average of a configuration-diagonal quantity along a chain x_1..x_J started at x_1 (S.46)."""
    J = len(f)
    return (1.5 * (f[0] + f[-1]) + sum(f[1:-1])) / (J + 1)


def literal_run(mach, cells, record=False):
    """full ring of len(cells)+1 sites, every step taken literally.  Returns (A-bar, J[, orbit])."""
    cells, ctrl, k, n = list(cells), (0, ('q0',)), 0, len(cells)
    f, orbit = [0], [((0, ('q0',)), list(cells), 0)] if record else None
    while True:
        r = mach.step(ctrl, cells, k)
        if r is None: break
        ctrl, k = r[0], r[1] % n
        f.append(sum(1 for c in cells if c == ('A', 2)))
        if record: orbit.append((ctrl, list(cells), k))
    val = weights_average(f) / (n + 1)
    return (val, len(f), orbit) if record else (val, len(f))


def prefix_run(mach, gen, max_steps=10 ** 9):
    """run on an unbounded lazily generated tape until TM2 halts (hand-off), gets stuck, or enters a sink
    state.  Returns dict(halt, T_h, k_h, cells, digits, K)."""
    cells, ctrl, k, steps, digits, K = [], (0, ('q0',)), 0, 0, None, None
    start, sink = (0, mach.tm2['start']), mach.tm2['sink']
    sink = {(s,) if isinstance(s, str) else s for s in sink}
    while steps < max_steps:
        if k == len(cells): cells.append(gen())
        if ctrl == start and digits is None:                    # TM1 has finished: read what it decoded
            ms = [c for c in cells[1:] if c[0] == 'M']
            digits = ''.join(c[T] for c in ms if c[T] in ('0', '1')) if not mach.pairs else ''.join(
                tsym(c[T])[0] for c in ms[:next(i for i, c in enumerate(ms) if tsym(c[T])[1] != 0)])
            K = next(i for i, c in enumerate(ms) if c[C] == '1')
        r = mach.step(ctrl, cells, k)
        if r is None or (r[0] != 'r' and r[0][1][:1] in sink):
            return dict(halt=False, cells=cells, digits=digits, K=K)
        steps += 1; ctrl, k = r
        assert k >= 0
        if ctrl == 'r':
            return dict(halt=True, T_h=steps, k_h=k - 1, cells=cells, digits=digits, K=K)
    raise RuntimeError('max_steps')


def ring_value(run, L, rest_isA, chunk=10 ** 6):
    """A-bar (A = |e2><e2|, exact for this branch) and the time-averaged fraction of cells TM3 has passed,
    on a ring of L sites, from a prefix run.  rest_isA(m) -> boolean array for the m cells never generated,
    or a float p = P(A-cell): then those cells are averaged over exactly (they are i.i.d. and untouched)."""
    n = L - 1
    if not run['halt'] or len(run['cells']) > n: return 0.0, 0.0     # no flip / the machine runs out of tape
    kinds = np.array([c[0] == 'A' for c in run['cells']]); kh = run['k_h']
    count = tot = passed = 0                                         # f after s passes, sum_{s=1}^{n-2} f_s
    def feed(seg, last):
        nonlocal count, tot, passed
        cs = count + np.cumsum(seg, dtype=np.int64)
        tot += cs.sum() - (cs[-1] if last and len(cs) else 0)
        count = cs[-1] if len(cs) else count; passed += len(seg)
    feed(kinds[kh + 1:], False)
    m = n - len(kinds)
    if isinstance(rest_isA, float):                                  # exact mean over the never-generated cells
        tot += m * count + rest_isA * m * (m + 1) / 2; count += rest_isA * m; passed += m; m = 0
    while m > 0:
        feed(rest_isA(min(m, chunk)), False); m -= min(m, chunk)
    feed(kinds[:kh], True)
    assert passed == n - 1
    J = run['T_h'] + n
    a = (1.5 * count + tot) / ((J + 1) * L)
    p = (1.5 * (n - 1) + (n - 2) * (n - 1) / 2) / ((J + 1) * L)
    return a, p


def reference_decode(bits):
    """plain-Python statement of what TM1 computes; bits = [(b2, b3)] of the M-cells after the origin."""
    m1 = next(i for i, b in enumerate(bits) if b[1]) + 1
    K = (m1 - 1).bit_length()                                       # smallest K with 2^K >= m'
    Ncount = sum(b[0] for b in bits[:2 ** K])
    nd = 0 if K == 0 else max(1, -(-(K - 1) // 4))
    return K, ''.join(str((Ncount >> (K - d)) & 1) for d in range(1, nd + 1))


def halt_probability_1bit(beta, gamma, Kmax=40):
    """exact P(first decoded digit = 1) for i.i.d. layers: m' ~ Geometric(gamma), N ~ Binomial(2^K, beta),
    digit = 1 iff 2^(K-1) <= N < 2^K (K >= 1).  Independent of the simulator."""
    from scipy.stats import binom
    tot = 0.0
    for K in range(1, Kmax):
        pK = (1 - gamma) ** (2 ** (K - 1)) - (1 - gamma) ** (2 ** K)
        tot += pK * (binom.cdf(2 ** K - 1, 2 ** K, beta) - binom.cdf(2 ** (K - 1) - 1, 2 ** K, beta))
    return tot


def prefix_probability(accept, ell, beta, gamma, Kmax=40):
    """exact P(TM1 outputs at least ell digits and the first ell, read as an integer, lie in `accept`)."""
    from scipy.stats import binom
    tot = 0.0
    for K in range(1, Kmax):
        if max(1, -(-(K - 1) // 4)) < ell: continue
        pK = (1 - gamma) ** (2 ** (K - 1)) - (1 - gamma) ** (2 ** K)
        w = 2 ** (K - ell)                                           # N in [v w, (v+1) w) <=> first ell digits = v
        tot += pK * sum(binom.cdf((v + 1) * w - 1, 2 ** K, beta) - binom.cdf(v * w - 1, 2 ** K, beta) for v in accept)
    return tot


def failure_bound(ell, gamma):
    """the bound of the paper's Proposition: P(first ell digits wrong or missing) <= min over K0."""
    Kmin = 1 if ell == 1 else 4 * ell - 2                            # smallest K with n'(K) >= ell
    return min(gamma * 2 ** (K0 - 1) + 2 * np.exp(-(2 / 9) * 2 ** ((K0 - 3) / 2)) for K0 in range(Kmin, 80))


def beta_of(u):
    return (int(u, 2) + 1 / 3) / 2 ** len(u)


# ---------------------------------------------------------------- fragment sizes (no diagonalisation)
def counts(c):
    """two configuration-diagonal extensive quantities: # of a2 A-cells, # of M-cells with n-track bit 1."""
    return np.array([sum(1 for x in c if x == ('A', 2)), sum(1 for x in c if x[0] == 'M' and x[N] == 1)], float)


def fragment(mach, inv, ctrl, cells, k, cap=20000):
    """the connected component of H containing a one-control configuration: walk U forwards and U^dagger
    backwards (unique by the isometry check).  cells/k describe the configuration up to translation; when
    the walk returns to the same description the true ring is longer by the number of laps.  Returns
    (size, kind, mean of counts() over the fragment); kind = 'chain', 'ring' or 'capped' (more than cap
    configurations in one direction)."""
    n = len(cells)
    c, q, j, tot, size, disp = list(cells), ctrl, k, counts(cells), 1, 0
    while size <= cap:                                          # forwards
        r = mach.step(q, c, j)
        if r is None: break
        disp += r[1] - j; q, j = r[0], r[1] % n
        if q == ctrl and j == k and c == list(cells):           # same up to a shift by `disp` sites (mod n+1):
            return size * ((n + 1) // int(np.gcd(disp, n + 1))), 'ring', tot / size   # closes after that many laps
        tot += counts(c); size += 1
    else:
        return size, 'capped', tot / size
    q, c, j, back = ctrl, list(cells), k, 0
    while back <= cap:                                          # backwards
        pr = mach.preds(q, c, j, inv['inv0'], inv['inv3'])
        if not pr: return size, 'chain', tot / size
        assert len(pr) == 1
        q, c, j = pr[0]; tot += counts(c); size += 1; back += 1
    return size, 'capped', tot / size


def fragment_scan(tm2, ensemble, L, samples, seed, cap=20000):
    """configurations drawn uniformly from (a) 'full': the whole one-control space, (b) 'clean': any control
    state, cells from {A a1, A a2, untouched M-cells}.  Uniform over configurations = fragments weighted by
    size = the weight they carry in the spectrum.  (c) 'reach': the rule-closed sub-alphabet of
    Machine.closure().  'full' and 'reach' are closed under the dynamics, so there
    Var(fragment mean)/Var(value) is a true variance decomposition; 'clean' is not closed."""
    mach = Machine(tm2); inv = mach.isometry_check(); rng = np.random.default_rng([seed, L, ('full', 'clean', 'reach').index(ensemble)])
    ctrls = ['r'] + [(m, q) for m in (0, 1) for q in mach.states()]
    if ensemble == 'reach':
        Q, pool, _ = mach.closure(); ctrls = ['r', (0, ('q0',))] + [(m, q) for m in (0, 1) for q in Q if q != ('q0',)]
    else: pool = mach.all_cells() if ensemble == 'full' else (
        [('A', 1), ('A', 2)] + [('M',) + FRESH + (a, b2, b3) for a in (1, 2) for b2 in (0, 1) for b3 in (0, 1)])
    out = []
    for _ in range(samples):
        cells = [pool[i] for i in rng.integers(len(pool), size=L - 1)]
        size, kind, mean = fragment(mach, inv, ctrls[rng.integers(len(ctrls))], cells, 0, cap)
        out.append((size, kind, counts(cells), mean))
    return out


def run_fragments(Ls=(8, 16, 32, 64), seeds=5, samples=4000, out='results/fragments.json', ensembles=('full', 'clean', 'reach')):
    res = {}
    for ens in ensembles:
        for L in Ls:
            rows, biggest = [], 0
            for s in range(seeds):
                o = fragment_scan(TM2_1BIT, ens, L, samples, s)
                size = np.array([x[0] for x in o]); v = np.array([x[2] for x in o]); m = np.array([x[3] for x in o])
                biggest = max(biggest, int(size.max()))
                with np.errstate(invalid='ignore', divide='ignore'):
                    btw = np.var(m, axis=0) / np.var(v, axis=0)
                rows.append(dict(frozen=np.mean(size == 1), le4=np.mean(size <= 4), median=np.median(size), mean=size.mean(),
                                 ring=np.mean([x[1] == 'ring' for x in o]), capped=np.mean([x[1] == 'capped' for x in o]),
                                 between_a2=btw[0], between_n=btw[1]))
            res[f"{ens}_L{L}"] = {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in rows[0]}
            res[f"{ens}_L{L}"]['max_all_samples'] = biggest
            print(ens, L, {k: (round(v[0], 4) if isinstance(v, list) else v) for k, v in res[f"{ens}_L{L}"].items()}, flush=True)
            if out: json.dump(res, open(out, 'w'), indent=1)
    return res


# ---------------------------------------------------------------- checks
def check():
    rng = np.random.default_rng(0)
    # (S.46) weights against an explicit diagonalisation of the chain Hamiltonian (S.42)
    for J in (3, 4, 9, 30):
        f = rng.random(J); E, V = np.linalg.eigh(np.eye(J, k=1) + np.eye(J, k=-1))
        assert len(np.unique(np.round(E, 9))) == J
        assert abs(sum(V[0, i] ** 2 * (V[:, i] ** 2 @ f) for i in range(J)) - weights_average(list(f))) < 1e-12
    for name, tm2 in (('1bit', TM2_1BIT), ('xor', TM2_XOR)):
        mach = Machine(tm2); info = mach.isometry_check()             # U is a partial isometry (exhaustive)
        print(name, {k: v for k, v in info.items() if k[:3] != 'inv'})
    mach = Machine(TM2_1BIT); info = mach.isometry_check()
    # TM1 against the plain-Python decoder, and TM2's verdict, on random tapes
    seenK = set()
    for trial in range(400):
        al, be, ga = rng.choice([0.3, 0.6, 1.0]), rng.choice([0.2, 0.5, 0.8]), rng.choice([0.03, 0.1, 0.3, 0.6])
        run = prefix_run(mach, lambda: sample_cell(rng, al, be, ga))
        bits = [(c[B2], c[B3]) for c in run['cells'][1:] if c[0] == 'M']
        K, dig = reference_decode(bits)
        assert (run['K'], run['digits']) == (K, dig), (trial, K, dig, run['K'], run['digits'])
        assert run['halt'] == dig.startswith('1')
        seenK.add(K)
    assert seenK >= set(range(7)), seenK
    mx = Machine(TM2_XOR)
    for trial in range(60):
        run = prefix_run(mx, lambda: sample_cell(rng, 0.7, 0.5, 0.02))
        assert run['halt'] == (len(run['digits']) >= 2 and run['digits'][0] != run['digits'][1])
    # literal ring runs: orbit = chain with unique predecessors; fast evaluation = literal evaluation
    n_halt = n_wrap = 0
    for trial in range(60):
        L = int(rng.choice([8, 20, 60, 150]))
        cells = [sample_cell(rng, 0.5, 0.7, 0.3) for _ in range(L - 1)]
        val, J, orbit = literal_run(mach, cells, record=True)
        assert mach.preds(*orbit[0], info['inv0'], info['inv3']) == []          # x_1 has no predecessor
        for a, b in zip(orbit[:-1], orbit[1:]):
            assert mach.preds(*b, info['inv0'], info['inv3']) == [a]             # exactly one predecessor
        assert len({(c, tuple(x), k) for c, x, k in orbit}) == J                   # no configuration repeats
        it = iter(cells)
        try:
            run = prefix_run(mach, lambda: next(it))
        except StopIteration:                                                    # needs more tape than the ring has
            assert val == 0; n_wrap += 1; continue
        used = len(run['cells'])
        fast = ring_value(run, L, lambda m: np.array([c[0] == 'A' for c in cells[used:used + m]]))[0]
        assert abs(fast - val) < 1e-12, (trial, fast, val)
        n_halt += run['halt'] and val > 0
    assert n_halt >= 5 and n_wrap >= 5, (n_halt, n_wrap)
    # fragment(): started anywhere on a legal orbit it returns that orbit (size J, same mean)
    cells = [sample_cell(rng, 0.5, 0.7, 0.3) for _ in range(40)]
    val, J, orbit = literal_run(mach, cells, record=True)
    for j in (0, J // 3, J - 1):
        size, kind, mean = fragment(mach, info, *orbit[j], cap=10 ** 6)
        assert (size, kind) == (J, 'chain') and abs(mean[0] - np.mean([sum(x == ('A', 2) for x in c) for _, c, _ in orbit])) < 1e-9
    for Lr in (5, 6, 9):                                         # r over M-cells only: one lap = L-1 passes, L laps
        assert fragment(mach, info, 'r', [('M',) + FRESH + (1, 0, 0)] * (Lr - 1), 0)[:2] == (Lr * (Lr - 1), 'ring')
    run = next(r for r in iter(lambda: prefix_run(mach, lambda: sample_cell(rng, 0.5, 0.7, 0.3)), None) if r['halt'])
    mc = np.mean([ring_value(run, 3000, lambda m: rng.random(m) >= 0.5)[0] for _ in range(400)])
    assert abs(mc - ring_value(run, 3000, 0.5)[0]) < 2e-3            # exact mean over outside cells vs sampling
    # decode rate of the simulator against the exact formula (3000 branches, 4 sigma)
    for u in ('1', '0'):
        ph = halt_probability_1bit(beta_of(u), 0.1)
        obs = np.mean([prefix_run(mach, lambda: sample_cell(rng, 0.5, beta_of(u), 0.1))['halt'] for _ in range(3000)])
        assert abs(obs - ph) < 4 * np.sqrt(ph * (1 - ph) / 3000), (u, obs, ph)
    # the printed table is the decoder: exactly one row matches wherever tm1 is defined, none elsewhere
    rows, st2 = tm1_table(), mach.tm2['start']
    for q in TM1_STATES:
        for x in mach.all_cells():
            if x[0] == 'A': continue
            got, nhit = table_apply(rows, q, x, st2)
            assert nhit <= 1 and got == tm1(q, x, st2), (q, x, got, tm1(q, x, st2))
    # exact prefix probability: reduces to the 1-bit formula, and obeys the bound of the Proposition
    for g in (0.1, 0.01, 1e-3, 1e-4):
        assert abs(prefix_probability({1}, 1, 2 / 3, g) - halt_probability_1bit(2 / 3, g)) < 1e-12
        for u in ('1', '0', '01', '10', '101', '0111'):
            fail = 1 - prefix_probability({int(u, 2)}, len(u), beta_of(u), g)
            assert fail <= failure_bound(len(u), g) + 1e-9, (u, g, fail, failure_bound(len(u), g))
    Qc, Cc, dc = mach.closure()
    assert all(mach.delta(q, x) is None or (mach.delta(q, x)[0] in Qc and mach.delta(q, x)[1] in Cc) for q in Qc for x in Cc
               if not (x[0] == 'M' and (q, x[T]) in mach.halt))
    for mm in (mach, mx):                                         # closed-form count == closure, 352 contexts
        assert mm.closed_dimension() == (352, mm.closure()[2])
    # the closed-form count bounds any TM2 of the same size: a synthetic 24-state, 4-symbol table that
    # mixes all states and symbols (not reversible, used for reachability only) stays within the formula
    syms = ['B', '0', '1', 'x']
    synth = dict(start=('V', 0), dirs={'V': 1}, sink=set(),
                 rules={(('V', i), sy): ((('V', (i + 1) % 24), syms[(k + 1) % 4]) if (i, sy) != (23, 'x') else 'HALT')
                        for i in range(24) for k, sy in enumerate(syms)})
    ms = Machine(synth); ctx_s, bound_s = ms.closed_dimension()
    assert (ctx_s, bound_s) == (352, 1954) and ms.closure()[2] <= bound_s, (ctx_s, bound_s, ms.closure()[2])
    print('synthetic 24-state 4-symbol machine: closed dimension', ms.closure()[2], '<= bound', bound_s)
    print('closure: states', len(Qc), 'cells', len(Cc), 'local dimension', dc, '| table rows', len(rows))
    print('all checks passed')


def post_decoder_tape(C, v, L, alpha, rng, half=None):
    """a ring as the pair-writing decoder leaves it for the tag system (C, v): symbols on the t-track, the
    next cell marked (optionally holding a leftover half digit), A-cells interleaved.  Other tracks untouched."""
    syms, cells, i = urtm_tape(C, v), [('O', 0, 1, (0, 0))], 0
    while len(cells) < L - 1:
        if rng.random() < alpha:
            t = mk(syms[i], 0) if i < len(syms) else mk('b' if half is None else 'd%d' % half, 1) if i == len(syms) else 'B'
            cells.append(('M', t, '_', 0, None, 0, int(i == 0), 1, 0, 0)); i += 1
        else: cells.append(('A', 1))
    return cells if i > len(syms) else None


def check_universal():
    """the rule set with Morita's 24-state, 4-symbol universal reversible machine in the place of TM2."""
    require_urtm()
    rng = np.random.default_rng(7)
    word = lambda lo, hi: ''.join(rng.choice(['Y', 'N']) for _ in range(rng.integers(lo, hi + 1)))
    # the table of the description file: 24 states, 4 symbols, reversible in Morita's sense, and it simulates tag systems
    assert len(URTM_RULES) == 84 and len({p for p, _ in URTM_RULES}) == 24 and {a for _, a in URTM_RULES} == set('byns')
    into = {}
    for (p_, a), (w, d, q) in URTM_RULES.items(): into.setdefault(q, []).append((w, d))
    assert all(len({d for _, d in v}) == 1 and len({w for w, _ in v}) == len(v) for v in into.values())
    assert len(MORITA_TEST_RUNS) == 4 and sum(r[3] is None for r in MORITA_TEST_RUNS) == 1
    for tape, h, steps, outcome in MORITA_TEST_RUNS:             # the test runs recorded in Morita's file
        t, q, got = tape.split(), 'begin', (None, None)
        for n in range(1, 10 ** 5):
            assert h >= 0
            if h == len(t): t.append('b')
            r = URTM_RULES[(q, t[h])]; t[h] = r[0]
            if r[1] == 'Z': got = (n, r[2]); break
            q, h = r[2], h + (1 if r[1] == 'R' else -1)
        assert got == (steps, outcome), (tape, got)
    seen = set()
    for _ in range(200):
        C, v = [word(0, 3) for _ in range(rng.integers(0, 4))], word(0, 5)
        want = ctsh_run(C, v, 300); assert urtm_standalone(C, v, 2 * 10 ** 5) == want; seen.add(want)
    assert ctsh_run(['NY'], 'NY', 10 ** 4) is None and urtm_standalone(['NY'], 'NY', 10 ** 4) is None   # a non-halting one
    assert seen >= {'HALT', 'NULL'}
    # the complete rule set is a partial isometry; local dimensions
    mach = Machine(TM2_MORITA); info = mach.isometry_check(); Q, Cs, dclosed = mach.closure()
    rows = table_index(tm1_table(pairs=True))                    # the pair-writing table == the rule function
    for q in TM1_STATES:
        for x in mach.all_cells():
            if x[0] != 'A':
                got, nhit = table_apply(rows, q, x, ('Pw',))
                assert nhit <= 1 and got == tm1(q, x, ('Pw',), True), (q, x, got)
    assert (info['n_states'], info['local_dim'], dclosed) == (86, 49377, 9356), (info['n_states'], info['local_dim'], dclosed)
    # inside the architecture, from the tape the decoder leaves: hand-off to TM3 iff the tag system halts
    n_halt = n_nonhalt = 0
    for trial in range(40):
        C, v = ([word(0, 2) for _ in range(rng.integers(0, 3))], word(0, 4)) if trial else (['NY'], 'NY')
        cells = post_decoder_tape(C, v, int(rng.choice([80, 300])) if trial else 300, 0.6, rng, half=[None, 0, 1][trial % 3])
        if cells is None: assert trial; continue
        want, ctrl, k, c, prev, steps, halted = ctsh_run(C, v, 300), (0, ('X1',)), 0, list(cells), None, 0, False
        prev = (ctrl, list(c), k)
        while True:
            r = mach.step(ctrl, c, k)
            if r is None: break
            ctrl, k = r[0], r[1] % len(c); steps += 1; halted |= ctrl == 'r'
            assert mach.preds(ctrl, c, k, info['inv0'], info['inv3']) == [prev]
            prev = (ctrl, list(c), k); assert steps < 10 ** 6
        assert halted == (want is not None), (C, v, want, halted)
        n_nonhalt += not halted
        if halted: assert sum(x == ('A', 2) for x in c) == sum(x[0] == 'A' for x in cells); n_halt += 1
    assert n_halt >= 10 and n_nonhalt >= 1                       # the non-halting system (trial 0) did run
    # the pair-writing decoder against the plain-Python reference: symbols = reference digits taken two by two
    seenK = set()
    for trial in range(150):
        al, be, ga = rng.choice([0.4, 1.0]), rng.choice([0.2, 0.5, 0.8]), rng.choice([0.02, 0.05, 0.2])
        try: run = prefix_run(mach, lambda: sample_cell(rng, al, be, ga), max_steps=3 * 10 ** 6)
        except RuntimeError: continue
        K, dig = reference_decode([(c[B2], c[B3]) for c in run['cells'][1:] if c[0] == 'M'])
        want = ''.join(CODE[(int(dig[2 * i]), int(dig[2 * i + 1]))] for i in range(len(dig) // 2))
        if run['digits'] is not None:                            # None if the decoder itself ran out of rules
            assert (run['K'], run['digits']) == (K, want), (trial, K, dig, run['K'], run['digits']); seenK.add(K)
    assert seenK >= {2, 5, 6, 7}, seenK
    # from the uniform-state branches themselves: frequency -> digits -> symbols -> machine.  The second-layer
    # frequency 21/64 = 0.010101 decodes to the blank tape, on which the machine stops at once (empty string);
    # 43/64 = 0.101011 decodes to a symbol that is not a valid tape, and no hand-off occurs.
    def branch(first_one, ones, alpha=0.5):
        i = [0]
        def gen():
            if rng.random() >= alpha: return ('A', 1)
            i[0] += 1; j = i[0] - 1                             # j = index among M-cells after the origin
            return ('M',) + FRESH + (1, int(1 <= j <= ones), int(j == first_one))
        return gen
    for first_one, ones, want_halt, want_syms in ((40, 21, True, 'b'), (40, 43, False, 'y'), (600, 341, True, 'b')):
        run = prefix_run(mach, branch(first_one, ones))
        assert run['K'] == (first_one - 1).bit_length() and run['digits'] == want_syms and run['halt'] == want_halt, (first_one, run['K'], run['digits'], run['halt'])
    print('universal machine: 86 states, local dimension', info['local_dim'], '(all),', dclosed, '(rule-closed); all checks passed')


# ---------------------------------------------------------------- the lemma with the uniform initial state
def lemma_scan(tm2, u, alpha, gamma, Ls, seeds=5, samples=40):
    """E over branches of the exact chain average.  mean +- std over seeds."""
    mach, beta, per_seed, diag = Machine(tm2), beta_of(u), [], []
    for s in range(seeds):
        rng = np.random.default_rng([s, int(1e6 * alpha), int(1e6 * gamma), int(u, 2), len(u)])
        acc = np.zeros((len(Ls), 2))
        for _ in range(samples):
            run = prefix_run(mach, lambda: sample_cell(rng, alpha, beta, gamma))
            diag.append((run['halt'], run['K'], run.get('T_h', 0), len(run['cells'])))
            for i, L in enumerate(Ls):
                acc[i] += ring_value(run, L, 1.0 - alpha)
        per_seed.append(acc / samples)
    per_seed = np.array(per_seed); d = np.array(diag, float)
    return dict(u=u, beta=beta, alpha=alpha, gamma=gamma, Ls=list(Ls), samples_per_seed=samples, seeds=seeds,
                A_mean=per_seed[:, :, 0].mean(0).tolist(), A_std=per_seed[:, :, 0].std(0).tolist(),
                passed_mean=per_seed[:, :, 1].mean(0).tolist(),
                halt_fraction=float(d[:, 0].mean()), K_mean=float(d[:, 1].mean()), K_max=int(d[:, 1].max()),
                T_h_median=float(np.median(d[d[:, 0] == 1, 2])) if d[:, 0].any() else None,
                cells_used_median=float(np.median(d[:, 3])))


def run(out='results/lemma.json', only=None):
    res, Ls = {}, [10 ** k for k in range(2, 10)]
    for alpha, gamma in ((0.1, 0.1), (0.1, 0.03), (0.1, 0.01), (0.02, 0.03)):
        for u in ('1', '0'):
            key = f"1bit_u{u}_alpha{alpha}_gamma{gamma}"
            if only and key not in only: continue
            res[key] = lemma_scan(TM2_1BIT, u, alpha, gamma, Ls)
            print(key, 'halt', round(res[key]['halt_fraction'], 3), 'K', round(res[key]['K_mean'], 2), res[key]['K_max'],
                  'A', [round(v, 4) for v in res[key]['A_mean']], flush=True)
            if out: json.dump(res, open(out, 'w'), indent=1)
    for u in ('00', '01', '10', '11'):
        key = f"xor_u{u}_alpha0.3_gamma0.004"
        if only and key not in only: continue
        res[key] = lemma_scan(TM2_XOR, u, 0.3, 0.004, Ls, seeds=5, samples=12)
        print(key, 'halt', round(res[key]['halt_fraction'], 3), 'K', round(res[key]['K_mean'], 2), res[key]['K_max'],
              'A', [round(v, 4) for v in res[key]['A_mean']], flush=True)
        if out: json.dump(res, open(out, 'w'), indent=1)

    return res

if __name__ == '__main__':
    {'run': run, 'fragments': run_fragments, 'universal': check_universal}.get((sys.argv[1:2] or ['check'])[0], check)()
