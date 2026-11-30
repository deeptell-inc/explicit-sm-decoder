# explicit-sm-decoder

Repository: https://github.com/deeptell-inc/explicit-sm-decoder

Code and data for the paper

> H. Wakaura, *Explicit reversible decoder and local dimension for Hamiltonians with undecidable thermalization*.

The paper gives an explicit reversible decoding machine (TM1) for the Hamiltonians of
Shiraishi and Matsumoto, *Undecidability in quantum thermalization*, Nat. Commun. **12**, 5084 (2021),
and verifies the complete rule set by computer. This repository contains the rule set, the checks,
the stored results, and the script that regenerates every number, figure and table of the paper.

## What is here

| path | content |
|---|---|
| `smdecoder.py` | the rule set (architecture of the Supplementary Note, the decoder, and in the place of TM2 two small test machines and Morita's 24-state, 4-symbol universal reversible machine), the checks, and the runs |
| `tests/` | pytest entry points |
| `scripts/reproduce_paper.py` | reproduction driver |
| `scripts/fetch_morita_table.py` | fetches Morita's description file of the universal machine (see below) |
| `results/lemma.json` | long-time averages from the uniform initial state |
| `results/fragments.json` | fragment-size statistics |
| `paper/` | `make_assets.py`, which builds `fig1.pdf`, `fig2.pdf`, `numbers.tex` and `table_tm1.tex` from the results and the code, and those outputs; the manuscript itself is not included yet |

## Requirements

Python 3.9 or later with `numpy`, `scipy`, `matplotlib` and `pytest`, and `pymupdf` for the fetch script:

```bash
pip install -r requirements.txt
```

## Morita's universal machine

The transition table of Morita's 24-state, 4-symbol universal reversible Turing machine is not
redistributed here. It is read from Morita's description file `urtm24-4.txt`, an attachment of the PDF of
K. Morita, *Constructing small universal reversible Turing machines* (Hiroshima University Institutional
Repository, record 2000034, https://hiroshima.repo.nii.ac.jp/records/2000034). Fetch it once (about 19 MB):

```bash
python scripts/fetch_morita_table.py
```

If you already have the PDF, pass its path as the argument instead. The script accepts the PDF only if its
SHA-256 is `e36b9edd31d80d52d6f4cdc7433510e4c1ff3d9cf0359386ae3d3bd63f4b9524` (the value also recorded by
https://github.com/yokoyama-lab/small-machine-zoo) and writes `data/urtm24-4.txt`, which git ignores.
Without that file the decoder checks, the long-time averages and the fragment statistics still run; the
`universal` check, the reproduction driver and `paper/make_assets.py` stop with a message, and the
corresponding test is skipped.

## Reproduce

Both need `data/urtm24-4.txt` (previous section). Quick reproduction (about one minute): runs all checks, recomputes two slices of the stored results and
compares them, and regenerates the paper assets.

```bash
python scripts/reproduce_paper.py
```

Full reproduction (about 45 minutes): recomputes all results into `results/rerun_*.json` and compares
them with the stored ones.

```bash
python scripts/reproduce_paper.py --full
```

All runs are seeded, so the comparison uses a relative tolerance of 1e-9.

## Tests

```bash
python -m pytest -m quick
```

```bash
python -m pytest -m slow
```

## What the checks establish

`python smdecoder.py check` verifies, among other things:

- the rewriting rules and the hand-off/TM3 rules are injective over every pair of machine state and
  cell state, so the rule set is a partial isometry on the whole one-control space;
- the transition table printed in the paper, interpreted row by row, equals the rule function on every
  pair of decoder state and cell state;
- the decoder output equals a plain-Python evaluation on random tapes;
- along explicit orbits the initial configuration has no predecessor, every later configuration has
  exactly one, and no configuration repeats;
- the fast evaluation of the long-time average equals step-by-step evolution;
- the exact decoding probability obeys the bound of the paper's Proposition.

`python smdecoder.py universal` (about one minute) checks the rule set with Morita's 24-state, 4-symbol
universal reversible Turing machine in the place of TM2: the table read from the description file (24 states, 4 symbols,
reversible, reproduces the four test computations recorded in that file, agrees with direct evaluation of cyclic tag
systems), the partial-isometry property of the
complete rule set, the local dimensions (49,377 over all track combinations, 9,356 rule-closed), runs inside
the architecture, and complete runs from branches of the uniform initial state for a trivial program.

## Scope

- The long-time averages are simulated with small test machines in the place of TM2; with the universal
  machine only a trivial program can be decoded from a frequency within numerical reach.
- The decoder is one design and is not optimized; the local dimensions reported are upper bounds.

## License

MIT, see `LICENSE`.
